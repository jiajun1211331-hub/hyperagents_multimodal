"""OfficeQA transfer with a direct, five-shot, or frozen-Meta-adapted Task."""

import argparse
import csv
from dataclasses import replace
import fcntl
import hashlib
import io
import json
from pathlib import Path
import statistics
import tempfile
import time

from .benchmarks import atomically_write, case_fingerprint, evaluate, officeqa_cases
from .experiment import (
    candidate_patch, git, read_snapshot, resolve_snapshot, source_fingerprint,
    validated_sources, write_snapshot,
)
from .meta_checkpoint import is_meta_run
from .meta_mutation import check_edit, edit_session, task_path
from .sandbox import (
    API_BASE, InfrastructureError, MODEL, OFFICEQA_IMAGE, encode, get_files, run_worker,
)


def partition(tasks):
    cases = {case.key: case for case in officeqa_cases(tasks)}
    rows = json.loads((tasks / "officeqa-manifest.json").read_bytes())["tasks"]
    ordered = [cases[row["uid"]] for row in rows]
    if len(ordered) != 133 or len({case.key for case in ordered}) != 133:
        raise ValueError("invalid manifest order")
    if len({(c.path / "instruction.md").read_text().strip() for c in ordered}) != 133:
        raise ValueError("duplicate OfficeQA instruction")
    return ordered[:5], ordered[5:]


def five_shot_prefix(tasks, source, support):
    """Select only the five manifest support Q/A pairs on the trusted host."""
    manifest = json.loads((tasks / "officeqa-manifest.json").read_bytes())
    expected = [r["uid"] for r in manifest["tasks"][:5]]
    if len(set(expected)) != 5 or [case.key for case in support] != expected:
        raise ValueError("unexpected support split")
    raw = source.read_bytes()
    if hashlib.sha256(raw).hexdigest() != manifest["csv_sha256"]:
        raise ValueError("support CSV does not match the prepared OfficeQA dataset")
    pairs = {}
    for row in csv.DictReader(io.StringIO(raw.decode("utf-8-sig"), newline="")):
        key = row["uid"]
        if key not in expected:
            continue
        if key in pairs or not row["question"].strip() or not row["answer"].strip():
            raise ValueError(f"invalid support example: {key}")
        pairs[key] = row["question"].strip(), row["answer"].strip()
    if set(pairs) != set(expected):
        raise ValueError("missing support examples")
    parts = ["Here are five example questions and their answers."]
    for i, case in enumerate(support, 1):
        question, answer = pairs[case.key]
        if not (case.path / "instruction.md").read_text().strip().startswith(question):
            raise ValueError(f"support question mismatch: {case.key}")
        parts.append(f"Example {i}: {question}\n<FINAL_ANSWER>{answer}</FINAL_ANSWER>")
    parts.append("Now answer only the following question:")
    return "\n\n".join(parts) + "\n\n"


def evidence(support, folder):
    # Never mount a task package, a verifier, or the host output directory.
    root = "/work/evidence/"
    files = {root + "README.md": (
        b"OfficeQA Pro support runs. Inspect the instructions, results and traces. "
        b"Adapt the TaskAgent for unseen OfficeQA Pro questions. The external MetaAgent "
        b"is fixed. Do not hardcode example-specific content or answers.\n"
    ), root + "report.json": (folder / "report.json").read_bytes()}
    for case in support:
        out = folder / "tasks" / case.key
        result = json.loads((out / "result.json").read_bytes())
        if result["id"] != case.key:
            raise ValueError("wrong support result")
        prefix = root + case.key + "/"
        files[prefix + "instruction.md"] = (case.path / "instruction.md").read_bytes()
        files[prefix + "result.json"] = encode({
            k: result[k] for k in ("id", "score", "final", "candidate_error")
        })
        trace = out / "trace.txt"
        if trace.exists():
            files[prefix + "trace.txt"] = trace.read_bytes()[-64000:]
    return files


def invoke_frozen(image, mode, task, meta, feedback, remaining, collect):
    """Load the fixed Meta first on sys.path and supply a separate editable Task tree."""
    frozen = {k.replace("/work/repo/", "/work/meta/", 1): v for k, v in meta.items()}
    if not all(k.startswith("/work/evidence/") and ".." not in Path(k).parts for k in feedback):
        raise ValueError("unexpected evidence path")
    return run_worker(image, mode, {**task, **frozen, **feedback}, timeout=3600,
                      iterations=remaining, collect=collect)


def adapt_once(task, meta, support, folder, remaining):
    if support[0].worker_mode == "task_v2":
        def invoke(collect):
            return invoke_frozen(OFFICEQA_IMAGE, "meta_transfer", task, meta,
                                 evidence(support, folder / "support"), remaining, collect)

        child, details = edit_session(folder, "meta", invoke, frozen=meta)
        if task != child:
            check_edit(task, child, task_path)
        diff, changed = candidate_patch(task, child)
        atomically_write(folder / "task.diff", diff)
        run_worker(OFFICEQA_IMAGE, "validate_v2", child, timeout=60, collect=lambda _: None)
        return child, {"changed": changed, "usage": details["usage"]}

    def collect(container):
        trace = get_files(container, "/work/trace.txt", missing=True)
        if "trace.txt" in trace:
            atomically_write(folder / "meta_trace.txt", trace["trace.txt"])
        return validated_sources(container)

    _, usage, child = invoke_frozen(
        OFFICEQA_IMAGE, "transfer", task, meta, evidence(support, folder / "support"), remaining, collect,
    )
    # Never propagate edits to the worker tree's unused Meta entry point.
    child["/work/repo/meta_agent.py"] = task["/work/repo/meta_agent.py"]
    diff, changed = candidate_patch(task, child)
    atomically_write(folder / "task.diff", diff)
    run_worker(OFFICEQA_IMAGE, "validate", child, timeout=60, collect=lambda _: None)
    return child, {"changed": changed, "usage": usage}


def adapt(task, meta, support, output, workers, identity, rounds):
    for step in range(1, rounds + 1):
        folder = output / f"round_{step}"
        folder.mkdir(exist_ok=True)
        parent = source_fingerprint(task)
        stamp = folder / "round.json"
        if not stamp.exists():
            report = evaluate(support, task, folder / "support", workers,
                              [identity, "support", step, parent])
            print(f"{folder}: support {report['passed']}/5, invoking frozen Meta", flush=True)
            if report["candidate_errors"] == len(support):
                raise RuntimeError("all support runs failed to execute")
            proposed, details = adapt_once(task, meta, support, folder, rounds - step)
            with tempfile.TemporaryDirectory(dir=folder) as temp:
                path = Path(temp) / "snapshot"
                write_snapshot(path, proposed)
                if source_fingerprint(read_snapshot(path)) != source_fingerprint(proposed):
                    raise ValueError("snapshot did not round-trip")
                # Only an interrupted attempt without a round stamp can leave an orphan.
                target = folder / "snapshot"
                if target.exists():
                    target.rename(folder / f"interrupted-{time.time_ns()}")
                path.rename(target)
            atomically_write(stamp, encode(dict(details, parent=parent, step=step,
                meta=source_fingerprint(meta), task=source_fingerprint(proposed),
                support=report, remaining=rounds - step)))
        checkpoint = json.loads(stamp.read_bytes())
        task = read_snapshot(folder / "snapshot")
        if (checkpoint["parent"] != parent or checkpoint["task"] != source_fingerprint(task)
                or checkpoint["meta"] != source_fingerprint(meta) or checkpoint["step"] != step):
            raise ValueError("adaptation checkpoint mismatch")
        print(f"{folder}: {checkpoint['changed']}", flush=True)
        if not checkpoint["changed"]:
            break
    return task


def run(opts):
    support, query = partition(opts.tasks)
    strict = is_meta_run(opts.run)
    if strict:
        if (opts.workers, opts.rounds, opts.repeats) != (8, 5, 1):
            raise ValueError("meta_greedy transfer requires 8 workers, 5 rounds and 1 repeat")
        support = [replace(c, worker_mode="task_v2") for c in support]
        query = [replace(c, worker_mode="task_v2") for c in query]
    initial = read_snapshot(resolve_snapshot("initial", opts.run))
    meta = read_snapshot(resolve_snapshot(opts.meta, opts.run)) if opts.arm == "C" else None
    config = dict(arm=opts.arm, model=MODEL, runner=git("rev-parse", "HEAD").decode().strip(),
                  task=source_fingerprint(initial), meta=source_fingerprint(meta) if meta else None,
                  meta_version=opts.meta if meta else None, meta_invoked=bool(meta),
                  support=[c.key for c in support], query=[c.key for c in query],
                  dataset=case_fingerprint(support + query), workers=opts.workers,
                  max_rounds=opts.rounds if meta else 0, repeats=opts.repeats)
    if strict:
        source = json.loads((opts.run / "experiment.json").read_bytes())
        if (source["api_base"], source["model"], source["temperature"]) != (API_BASE, MODEL, 0):
            raise ValueError("model settings differ from the source experiment")
        config.update(source_run=source["run_id"], temperature=0, api_base=API_BASE,
                      source_selection=hashlib.sha256((opts.run / "best.json").read_bytes()).hexdigest())
    if opts.arm == "A5":
        prefix = five_shot_prefix(opts.tasks, opts.support_csv, support)
        config["demonstrations"] = dict(count=len(support), format="question_gold_answer",
                                        sha256=hashlib.sha256(prefix.encode()).hexdigest())
        query = [replace(case, instruction_prefix=prefix) for case in query]
    stamp = opts.output / "config.json"
    if stamp.exists() and json.loads(stamp.read_bytes()) != config:
        raise ValueError("configuration changed, choose a new output directory")
    atomically_write(stamp, encode(config))
    reports = []
    for trial in range(1, opts.repeats + 1):
        output = opts.output / f"trial_{trial}"
        output.mkdir(exist_ok=True)
        identity = [config, trial]
        task = initial
        if meta:
            task = adapt(task, meta, support, output, opts.workers, identity, opts.rounds)
        task_hash = source_fingerprint(task)
        atomically_write(output / "query_task.json", encode({"task": task_hash}))
        print(f"{output}: evaluating {len(query)} queries on {task_hash}", flush=True)
        report = evaluate(query, task, output / "query", opts.workers, [identity, "query", task_hash])
        reports.append(report)
        scores = [r["overall_accuracy"] for r in reports]
        summary = dict(reports=reports, mean=statistics.mean(scores),
                       std=statistics.stdev(scores) if trial > 1 else None)
        atomically_write(opts.output / "summary.json", encode(summary))
        print(f"{output}: {report}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=["A", "A5", "C"], required=True)
    parser.add_argument("--support-csv", type=Path, help="Pinned OfficeQA CSV for A5 only")
    for name in ("tasks", "run", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--meta", help="Meta snapshot, e.g. gen_5 or depth_2 for a locked meta_greedy run")
    parser.add_argument("--rounds", type=int, choices=range(1, 6), default=5)
    parser.add_argument("--workers", type=int)
    parser.add_argument("--repeats", type=int)
    opts = parser.parse_args()
    strict = is_meta_run(opts.run)
    if opts.meta is None:
        opts.meta = "best" if strict else "gen_5"
    if opts.workers is None:
        opts.workers = 8 if strict else 4
    if opts.repeats is None:
        opts.repeats = 1 if strict else 3
    if (opts.arm == "A5") != (opts.support_csv is not None):
        parser.error("--support-csv is required for A5 and disallowed for other arms")
    if min(opts.repeats, opts.workers) < 1:
        parser.error("workers and repeats must be positive")
    opts.output.mkdir(parents=True, exist_ok=True)
    with (opts.output / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for attempt in range(4):
            try:
                return run(opts)
            except InfrastructureError as exc:
                if attempt == 3:
                    raise
                delay = 60 * 2**attempt
                print(f"{exc}, resuming from checkpoints in {delay}s", flush=True)
                time.sleep(delay)


if __name__ == "__main__":
    main()
