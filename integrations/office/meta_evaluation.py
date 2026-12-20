"""One frozen-Meta edit of T0, using the same Train-only evidence for every version."""

from dataclasses import replace
import json

from .benchmarks import atomically_write, evaluate
from .experiment import candidate_patch, source_fingerprint
from .meta_mutation import check_edit, check_execution, edit_session, task_path
from .sandbox import CandidateError, SPREADSHEET_IMAGE, encode, run_worker
from .transfer import invoke_frozen

EVIDENCE = "/work/evidence/"
PAGE = 6000  # characters, below the bash tool's 20,000-byte limit for typical traces


def evaluation_dir(run, digest, role):
    return run / "evaluations" / digest / role


def measure(run, experiment_id, cases, task, role, workers):
    """Deduplicate only within this run and only for byte-identical Task trees."""
    digest = source_fingerprint(task)
    dataset = [replace(case, worker_mode="task_v2") for case in cases[role]]
    folder = evaluation_dir(run, digest, role)
    report = evaluate(dataset, task, folder, workers, [experiment_id, digest, role])
    if report["total"] != len(dataset):
        raise ValueError(f"incomplete {role} evaluation")
    return report


def train_result(case, folder):
    result = json.loads((folder / "tasks" / case.key / "result.json").read_bytes())
    if result["id"] != case.key or result["score"] not in (0, 1):
        raise ValueError("invalid Train record")
    error = result["candidate_error"]
    category = ("timeout" if error and "timed out" in error else "execution" if error
                else "incorrect" if not result["score"] else None)
    return dict(id=case.key, score=result["score"], final=result["final"], error=category)


def train_files(train, folder, root=EVIDENCE):
    """Export an explicit projection, never an evaluation directory or verifier assets."""
    files, index = {}, []
    for case in train:
        result = train_result(case, folder)
        prefix = root + case.key + "/"
        files[prefix + "instruction.md"] = (case.path / "instruction.md").read_bytes()
        files[prefix + "result.json"] = encode(result)
        trace = folder / "tasks" / case.key / "trace.txt"
        text = trace.read_text(errors="replace") if trace.exists() else ""
        for offset in range(0, len(text), PAGE):
            files[prefix + f"trace/{offset // PAGE:04}.txt"] = text[offset:offset + PAGE].encode()
        index.append(dict(id=case.key, score=result["score"], error=result["error"],
                          pages=(len(text) + PAGE - 1) // PAGE))
    files[root + "index.json"] = encode(index)
    files[root + "README.md"] = (
        b"Training feedback. index.json lists each task, score, error type and trace page count. "
        b"Inspect <id>/instruction.md and <id>/result.json. Read traces in numbered pages "
        b"starting at <id>/trace/0000.txt. Do not copy example-specific content into the solution.\n"
    )
    return files


def fixed_evidence(run, experiment_id, cases, initial, workers):
    report = measure(run, experiment_id, cases, initial, "train", workers)
    if report["candidate_errors"] == len(cases["train"]):
        raise RuntimeError("all T0 training executions failed; cannot build E0")
    digest = source_fingerprint(initial)
    files = train_files(cases["train"], evaluation_dir(run, digest, "train"))
    stamp = run / "e0.json"
    record = dict(t0=digest, evidence=source_fingerprint(files), train=report)
    if stamp.exists() and json.loads(stamp.read_bytes()) != record:
        raise ValueError("fixed training evidence E0 changed")
    atomically_write(stamp, encode(record))
    return files


def adapt_initial(initial, meta, parent_meta, evidence, folder):
    """One forward call with no remaining rounds. Never start from a parent's adapted Task."""
    def invoke(collect):
        return invoke_frozen(SPREADSHEET_IMAGE, "meta_adapt", initial, meta, evidence, 0, collect)

    child, details = edit_session(folder, "task", invoke, frozen=meta)
    patch, _ = candidate_patch(initial, child)
    atomically_write(folder / "task.diff", patch)
    if parent_meta is not None:
        check_execution(parent_meta, meta, details["executed"])
    _, changed = check_edit(initial, child, task_path)
    run_worker(SPREADSHEET_IMAGE, "validate_v2", child, timeout=60, collect=lambda _: None)
    return child, dict(changed=changed, usage=details["usage"])
