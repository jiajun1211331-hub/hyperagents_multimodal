"""Greedy selection of Meta versions by a single independent adaptation of T0."""

import hashlib
import json
import random
import uuid

from .benchmarks import atomically_write, case_fingerprint
from .experiment import ROOT, base_sources, git, read_snapshot, save_chain, source_fingerprint
from .greedy import GreedyChain
from .meta_checkpoint import confirm, edit_stage, read, selection
from .meta_evaluation import (
    EVIDENCE, adapt_initial, evaluation_dir, fixed_evidence, measure, train_files, train_result,
)
from .meta_mutation import implementation, propose
from .sandbox import (
    API_BASE, EDIT_BUDGET, MAX_CALLS, MODEL, OFFLINE, PHASES, WORKER, CandidateError, InfrastructureError, encode,
)
from .verified400_v2 import BASE_SHA, PACKAGE_SHA, PROTOCOL, SELECTION_SHA, image_id


def outer_evidence(run, train, archive, parent):
    """A positive allowlist. Do not copy metadata, scores from selection, or run directories."""
    files, index, scores = {}, [], {}
    for node in archive:
        folder = run / f"gen_{node}"
        entry = json.loads((folder / "metadata.json").read_bytes())
        prefix = EVIDENCE + f"gen_{node}/"
        row = dict(version=node, parent=entry["parent_genid"])
        for phase in ("meta", "task"):
            patch = folder / f"{phase}.diff"
            if patch.is_file():
                files[prefix + patch.name] = patch.read_bytes()
            calls = folder / f"{phase}_calls.json"
            if calls.is_file():
                files[prefix + phase + "_summary.txt"] = json.loads(calls.read_bytes())["summary"].encode()
        if "train" in entry:
            source = evaluation_dir(run, entry["task_sha256"], "train")
            records = [train_result(c, source) for c in train]
            files[prefix + "train.jsonl"] = b"".join(encode(record) + b"\n" for record in records)
            passed = scores[node] = {r["id"] for r in records if r["score"]}
            before = scores.get(entry["parent_genid"])
            if before is None:
                direct = evaluation_dir(run, entry["t0"], "train")
                before = {c.key for c in train if train_result(c, direct)["score"]}
            row.update(train_passed=len(passed), gained=sorted(passed - before), lost=sorted(before - passed))
            if node == parent:
                files.update(train_files(train, source, prefix + "train/"))
        else:
            row.update(train_passed=None)
        index.append(row)
    files[EVIDENCE + "index.json"] = encode(dict(parent=parent, attempts=index))
    files[EVIDENCE + "README.md"] = (
        b"Training history. index.json shows the current parent and changes in correct training "
        b"answers vs its parent (vs unedited Task for initial). See gen_<version>/train.jsonl, "
        b"meta.diff, task.diff and summaries when available. The current parent's train/ includes "
        b"instructions and paged traces. Each Task patch starts from the identical original Task.\n"
    )
    return files


def experiment_config(opts, cases, initial, run_id, workers):
    digest = source_fingerprint(initial)
    if digest != BASE_SHA:
        raise ValueError("expected the original M0 and T0 sources")
    runner = [ROOT / "generate_loop.py", *(ROOT / "integrations/office").glob("*.py")]
    return dict(protocol=PROTOCOL, run_id=run_id, parent_selection="meta_greedy",
                head=git("rev-parse", "HEAD").decode().strip(), baseline=digest,
                runner_sha256=source_fingerprint({p.name: p.read_bytes() for p in runner}),
                selection=SELECTION_SHA, package=PACKAGE_SHA, image_id=image_id(), api_base=API_BASE, model=MODEL,
                worker_sha256=hashlib.sha256(WORKER).hexdigest(),
                prompt_sha256=hashlib.sha256(encode([OFFLINE, PHASES, EDIT_BUDGET])).hexdigest(),
                max_calls=MAX_CALLS, max_tokens=16384, edit_timeout=3600, task_timeout=1200,
                temperature=0, seed=opts.seed, max_generation=opts.max_generation,
                eval_workers=workers,
                partitions={role: case_fingerprint(group) for role, group in cases.items()})


def experiment_key(opts, run, cases, initial):
    stamp = run / "experiment.json"
    original = read(stamp) if stamp.exists() else None
    run_id = original["run_id"] if original else uuid.uuid4().hex
    workers = original["eval_workers"] if original else opts.eval_workers
    if workers not in (4, 8) or opts.eval_workers not in (4, 8):
        raise ValueError("meta_greedy supports 4 or 8 workers")
    config = experiment_config(opts, cases, initial, run_id, workers)
    if original and "e0_origin" in original:
        from .recover_m0 import origin
        config["e0_origin"] = origin(run, config)
    confirm(stamp, config)

    record_workers(run, config, opts.eval_workers)
    return hashlib.sha256(encode(config)).hexdigest()


def record_workers(run, config, requested):
    """Scheduling changes never invalidate a saved model call or selection."""
    workers, run_id = config["eval_workers"], config["run_id"]
    limit = run / "worker-limit.json"
    state = read(limit) if limit.exists() else dict(run_id=run_id, original=workers, effective=workers)
    if (state["run_id"] != run_id or state["original"] != workers or state["effective"] not in (4, 8)):
        raise ValueError("worker history does not match this experiment")
    if state["effective"] != requested:
        history = state.setdefault("history", [workers])
        if history[-1] != state["effective"]:
            history.append(state["effective"])
        history.append(requested)
        state["effective"] = requested
        atomically_write(limit, encode(state))


def measure_stage(opts, run, experiment_id, cases, task, role):
    """Retry interrupted work from receipts. Keep completed candidate failures scored."""
    def reduce(reason):
        record_workers(run, read(run / "experiment.json"), 4)
        opts.eval_workers = 4
        print(f"Reducing evaluation workers from 8 to 4: {reason}", flush=True)

    folder = evaluation_dir(run, source_fingerprint(task), role)
    adaptive = (getattr(opts, "office_auto_reduce_workers", False) and opts.eval_workers == 8
                and not (folder / "report.json").exists())
    try:
        report = measure(run, experiment_id, cases, task, role, opts.eval_workers)
    except InfrastructureError as exc:
        message = str(exc)
        if not (adaptive and message.startswith("model request failed") and
                any(x in message for x in ("429", "RateLimit", "Timeout", "502", "503", "504"))):
            raise
        reduce("model request interrupted")
        return measure(run, experiment_id, cases, task, role, opts.eval_workers)
    if adaptive and report["candidate_errors"] and any(
        "timed out" in (read(folder / "tasks" / c.key / "result.json")["candidate_error"] or "")
        for c in cases[role]
    ):
        reduce("task timeout in completed batch")
    return report


def attempt(opts, run, experiment_id, cases, initial, evidence, archive, parent, node, seen):
    folder = run / f"gen_{node}"
    folder.mkdir(exist_ok=True)
    record = dict(current_genid=node, parent_genid=parent, valid_proposal=False, changed=[],
                  meta_changed=False, experiment=experiment_id,
                  t0=source_fingerprint(initial), evidence=source_fingerprint(evidence))
    try:
        before = None
        if parent is None:
            meta, details = edit_stage(folder, "proposal", record,
                lambda: (initial, dict(implementation=implementation(initial))), validate=False)
        else:
            before = read_snapshot(run / f"gen_{parent}/snapshot")
            feedback = outer_evidence(run, cases["train"], archive, parent)
            inputs = dict(record, parent_sha256=source_fingerprint(before),
                          history_sha256=source_fingerprint(feedback))
            meta, details = edit_stage(folder, "proposal", inputs,
                lambda: propose(before, feedback, folder, opts.max_generation - node, seen))
        if details["implementation"] != implementation(meta) or details["implementation"] in seen:
            raise ValueError("inconsistent or repeated Meta implementation")
        record.update(details, meta_changed=parent is not None, snapshot_sha256=source_fingerprint(meta))

        task, details = edit_stage(folder, "adaptation", record,
            lambda: adapt_initial(initial, meta, before, evidence, folder))
        record.update(task_sha256=source_fingerprint(task), adaptation=details)

        for role in ("train", "gate"):
            report = measure_stage(opts, run, experiment_id, cases, task, role)
            record[role] = report
            print(f"Meta {node} {role}: {report['passed']}/{report['total']}", flush=True)
            if report["candidate_errors"] == report["total"]:
                raise CandidateError(f"all {role} executions failed")
        record["valid_proposal"] = True
    except CandidateError as exc:
        record["candidate_error"] = str(exc)
        if parent is None:
            atomically_write(folder / "baseline_error.json", encode(record))
            raise RuntimeError("M0 failed to produce a measurable baseline; stopping before proposal 1") from exc
    return record


def run_meta_greedy(opts, run, cases):
    initial = base_sources()
    experiment_id = experiment_key(opts, run, cases, initial)
    print(f"meta_greedy using {opts.eval_workers} workers and {MODEL}", flush=True)
    config = read(run / "experiment.json")
    if "e0_origin" in config:
        from .recover_m0 import verified_feedback
        evidence = verified_feedback(run, cases, config["e0_origin"])
        print("Reusing verified T0 Train evidence", source_fingerprint(evidence), flush=True)
    else:
        evidence = fixed_evidence(run, experiment_id, cases, initial, opts.eval_workers)
    chain = GreedyChain(len(cases["gate"]))
    archive, seen = [], set()
    lines = []
    previous = run / "archive.jsonl"
    if previous.exists():
        for line in previous.read_bytes().splitlines():
            entry = json.loads(line)
            if not (run / f"gen_{entry['current_genid']}/metadata.json").exists():
                raise ValueError("archive refers to a missing decision")
    for node in ["initial", *range(1, opts.max_generation + 1)]:
        random.seed(f"{opts.seed}:{node}")
        record = attempt(opts, run, experiment_id, cases, initial, evidence, archive, chain.head, node, seen)
        if "implementation" in record:
            seen.add(record["implementation"])
        chain.consider(record, record.get("gate"))
        decision = chain.history[-1]
        record["greedy"] = decision
        confirm(run / f"gen_{node}/metadata.json", record)
        archive.append(node)
        lines.append(encode(dict(current_genid=node, archive=archive)) + b"\n")
        if not (run / f"gen_{len(archive)}/metadata.json").exists():
            atomically_write(previous, b"".join(lines))
            save_chain(run, chain)
        print(f"Meta {node} {decision['reason']}, incumbent {chain.head}", flush=True)

    # Freeze selection before any held-out evaluation. Never adapt again for Sealed.
    confirm(run / "best.json", selection(run, archive))
    sealed = {}
    for node in dict.fromkeys(["initial", chain.head]):
        task = read_snapshot(run / f"gen_{node}/adapted")
        sealed[str(node)] = measure_stage(opts, run, experiment_id, cases, task, "sealed")
    confirm(run / "complete.json", dict(archive=archive, best=chain.head, sealed=sealed))
    return chain.head
