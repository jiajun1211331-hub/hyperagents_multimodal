"""Joint HyperAgents archive search with the Verified400 Train and Val splits."""

from dataclasses import replace
import hashlib
from pathlib import Path
import random

from utils.gl_utils import load_archive_data, select_parent

from .benchmarks import atomically_write, case_fingerprint, evaluate
from .experiment import archive_attempt, base_sources, git, run_generation, source_fingerprint
from .meta_checkpoint import confirm, read
from .meta_greedy import record_workers
from .sandbox import API_BASE, MODEL, WORKER, InfrastructureError, encode
from .verified400_v2 import BASE_SHA, PACKAGE_SHA, SELECTION_SHA, verified_cases


def tree_cases(opts, run):
    if (opts.parent_selection != "score_child_prop" or not opts.skip_staged_eval
            or opts.optimize_option != "only_agent" or opts.eval_workers not in (4, 8)
            or opts.max_generation < 1 or opts.eval_samples or opts.office_smoke
            or opts.reset_meta_agent or opts.reset_task_agent or opts.greedy_from
            or opts.copy_root_dir or opts.agent_archive_path):
        raise ValueError("tree v2 requires full Train/Val, 4 or 8 workers and no imported agents")
    if not (run / "experiment.json").exists() and (opts.resume_from or
            (run.exists() and any(p.name != "run.lock" for p in run.iterdir()))):
        raise ValueError("cannot import a historical archive")
    dataset = verified_cases(Path(opts.office_selection), Path(opts.office_prepared))
    if opts.office_tree_check:
        if opts.max_generation != 1:
            raise ValueError("tree check runs exactly one proposal in a separate archive")
        dataset = {"train": dataset["train"][:8], "gate": dataset["train"][8:9]}
    return {k: [replace(case, worker_mode="task_v2") for case in dataset[k]] for k in ("train", "gate")}


def evaluate_split(opts, run, cases, sources, target, identity):
    """Keep completed answers and scores on a schedule change."""
    def lower(reason):
        record_workers(run, read(run / "experiment.json"), 4)
        opts.eval_workers = 4
        print(f"Reducing workers to 4: {reason}", flush=True)

    adaptive = opts.office_auto_reduce_workers and opts.eval_workers == 8 and not (target / "report.json").exists()
    try:
        report = evaluate(cases, sources, target, opts.eval_workers, identity)
    except InfrastructureError as exc:
        error = str(exc)
        if not (adaptive and error.startswith("model request failed") and
                any(x in error for x in ("429", "RateLimit", "Timeout", "502", "503", "504"))):
            raise
        lower("transport error")
        return evaluate(cases, sources, target, 4, identity)
    if adaptive and report["candidate_errors"] and any(
        "timed out" in (read(target / "tasks" / c.key / "result.json")["candidate_error"] or "") for c in cases
    ):
        lower("task timeout in completed batch")
    return report


def apply_parent_result(run, node):
    """Idempotent so a restart between appending and invalidation is safe."""
    if node == "initial":
        return
    report = read(run / f"gen_{node}/metadata.json")
    if not report["parent_agent_success"]:
        path = run / ("gen_" + str(report["parent_genid"])) / "metadata.json"
        parent = read(path)
        if parent["valid_parent"]:
            parent["valid_parent"] = False
            atomically_write(path, encode(parent))


def run_tree(opts, run, cases):
    initial = base_sources()
    if source_fingerprint(initial) != BASE_SHA or set(cases) != {"train", "gate"}:
        raise ValueError("expected original T0/M0 and only Train/Val")
    stamp = run / "experiment.json"
    workers = read(stamp)["eval_workers"] if stamp.exists() else opts.eval_workers
    config = dict(protocol="verified400-quota-v2/tree", live_check=opts.office_tree_check, run_id=run.name,
                  parent_selection="score_child_prop",
                  head=git("rev-parse", "HEAD").decode().strip(), seed=opts.seed,
                  max_generation=opts.max_generation, eval_workers=workers,
                  auto_reduce=opts.office_auto_reduce_workers, model=MODEL, api_base=API_BASE,
                  temperature=0, baseline=BASE_SHA, selection=SELECTION_SHA, package=PACKAGE_SHA,
                  worker_sha256=hashlib.sha256(WORKER).hexdigest(), test=False,
                  partitions={k: case_fingerprint(v) for k, v in cases.items()})
    confirm(stamp, config)
    limit = run / "worker-limit.json"
    if limit.exists() and config["auto_reduce"] and read(limit)["effective"] == 4:
        opts.eval_workers = 4
    record_workers(run, config, opts.eval_workers)
    print(f"Joint tree, score_child_prop, workers={opts.eval_workers}, Train/Val only", flush=True)
    archive_file = run / "archive.jsonl"
    archive = load_archive_data(archive_file)["archive"] if archive_file.exists() else []
    if not archive:
        run_generation(run, "initial", None, [], initial, cases, opts)
        archive_attempt(run, archive, "initial")
    if archive != ["initial", *range(1, len(archive))] or len(archive) > opts.max_generation + 1:
        raise ValueError("inconsistent tree archive")
    apply_parent_result(run, archive[-1])
    for node in range(len(archive), opts.max_generation + 1):
        random.seed(f"{opts.seed}:{node}")
        parent = select_parent(archive, run, ["spreadsheetbench"], method="score_child_prop")
        print(f"Gen {node} parent {parent}", flush=True)
        run_generation(run, node, parent, archive, initial, cases, opts)
        archive_attempt(run, archive, node)
        apply_parent_result(run, node)

    # Only record validation selection. This path cannot dispatch a held-out run.
    best = select_parent(archive, run, ["spreadsheetbench"], method="best")
    confirm(run / "best.json", dict(genid=best))
    confirm(run / "complete.json", dict(archive=archive, best=best, test=False))
    return best
