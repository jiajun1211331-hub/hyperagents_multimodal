"""Offline migration of a rejected first edit. Never invoke a solver or a grader."""

import argparse
from dataclasses import replace
import fcntl
import hashlib
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from .benchmarks import case_fingerprint
from .experiment import base_sources, source_fingerprint
from .meta_checkpoint import confirm, read
from .meta_evaluation import evaluation_dir, train_files
from .sandbox import encode
from .verified400_v2 import ATTEMPTS, BASE_SHA, SELECTION, verified_cases

# The reviewed predecessor used identical task_v2 requests, code and limits.
# Only the editor policy and the host driver are being upgraded.
PREVIOUS = dict(
    head="78d0210e0c2a63c484f32d1c5a5c9e9d6bd4ac28",
    runner_sha256="924bfcf76f3327b8a765eab1ee93a1f980618c682dd6d05110143d6364e22b78",
    prompt_sha256="bac874ed5c71e19b479e44df66d909598f35afd22bb7d41c5f643117c24b71c6",
)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def origin(run, config):
    prior = read(run / "e0-experiment.json")
    if prior != {**config, **PREVIOUS}:
        raise ValueError("incompatible T0 experiment")
    return dict(experiment=digest(encode(prior)), stamp=digest((run / "e0.json").read_bytes()))


def verified_feedback(run, cases, source):
    """Validate the original identities without relabelling any predictions."""
    train = cases["train"]
    folder = evaluation_dir(run, BASE_SHA, "train")
    dataset = [replace(c, worker_mode="task_v2") for c in train]
    identity = digest(encode([[source["experiment"], BASE_SHA, "train"], case_fingerprint(dataset)]))
    rows = []
    for case in dataset:
        loc = folder / "tasks" / case.key
        row = read(loc / "result.json")
        payload = {k: v for k, v in row.items() if k != "checksum"}
        if (row["id"] != case.key or row["identity"] != identity or row["score"] not in (0, 1)
                or digest(encode(payload)) != row["checksum"]):
            raise ValueError(f"invalid T0 result: {case.key}")
        for name, sha in row["artifacts"].items():
            if name not in ("trace.txt", "output.xlsx") or digest((loc / name).read_bytes()) != sha:
                raise ValueError(f"changed T0 artifact: {case.key}")
        rows.append(row)
    passed = int(sum(r["score"] for r in rows))
    predictions = b"".join(encode(row) + b"\n" for row in rows)
    report = dict(identity=identity, passed=passed, total=len(rows), overall_accuracy=passed / len(rows),
                  predictions_sha256=digest(predictions),
                  candidate_errors=sum(row["candidate_error"] is not None for row in rows))
    files = train_files(train, folder)
    stamp = run / "e0.json"
    if (len(rows) != 50 or report != read(folder / "report.json")
            or predictions != (folder / "predictions.jsonl").read_bytes()
            or digest(stamp.read_bytes()) != source["stamp"]
            or read(stamp) != dict(t0=BASE_SHA, evidence=source_fingerprint(files), train=report)):
        raise ValueError("T0 evidence mismatch")
    return files


def recover(run, cases):
    from .meta_greedy import experiment_config

    archive = run.with_name(run.name + ".failed-m0")
    with (run / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        old = read(run / "experiment.json")
        first = run / "gen_initial"
        if (archive.exists() or "e0_origin" in old or (first / "metadata.json").exists()
                or any(p.name != "gen_initial" for p in run.glob("gen_*"))
                or any((run / f).exists() for f in ("archive.jsonl", "best.json", "complete.json"))
                or any(p.is_symlink() for p in run.rglob("*"))):
            raise ValueError("recovery requires an unselected, failed M0")
        failure = read(first / "baseline_error.json")
        error = read(first / "adaptation.json").get("error")
        if (not error or error != failure["candidate_error"] or failure["valid_proposal"]
                or failure["experiment"] != digest(encode(old))
                or failure["evidence"] != read(run / "e0.json")["evidence"]):
            raise ValueError("failure record does not match M0")
        opts = SimpleNamespace(seed=0, max_generation=ATTEMPTS)
        config = experiment_config(opts, cases, base_sources(), old["run_id"], old["eval_workers"])
        with TemporaryDirectory(dir=run.parent) as tmp:
            stage = Path(tmp) / run.name
            stage.mkdir()
            shutil.copyfile(run / "experiment.json", stage / "e0-experiment.json")
            shutil.copyfile(run / "e0.json", stage / "e0.json")
            config["e0_origin"] = origin(stage, config)
            shutil.copytree(evaluation_dir(run, BASE_SHA, "train"), evaluation_dir(stage, BASE_SHA, "train"))
            verified_feedback(stage, cases, config["e0_origin"])
            confirm(stage / "experiment.json", config)
            run.rename(archive)
            try:
                stage.rename(run)
            except BaseException:
                archive.rename(run)
                raise
    return archive


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--tasks", type=Path, required=True)
    args = parser.parse_args()
    print("Verified all 50 T0 records. Archived", recover(args.run.resolve(), verified_cases(SELECTION, args.tasks)))
