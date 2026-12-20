"""Commit stages independently and identify versions by attempt number or accepted depth."""

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import time

from .benchmarks import atomically_write
from .experiment import read_snapshot, source_fingerprint, write_snapshot
from .greedy import GreedyChain
from .sandbox import CandidateError, SPREADSHEET_IMAGE, encode, run_worker
from .verified400_v2 import BASE_SHA, PROTOCOL


def read(path):
    return json.loads(path.read_bytes())


def confirm(path, expected):
    if path.exists():
        if read(path) != expected:
            raise ValueError(f"checkpoint mismatch: {path}")
    else:
        atomically_write(path, encode(expected))


def snapshot(path, expected):
    files = read_snapshot(path)
    if source_fingerprint(files) != expected:
        raise ValueError(f"snapshot changed: {path}")
    return files


def publish(path, sources, digest):
    with TemporaryDirectory(dir=path.parent) as tmp:
        stage = Path(tmp) / "snapshot"
        write_snapshot(stage, sources)
        snapshot(stage, digest)
        if path.exists():
            path.rename(path.with_name(f"interrupted-{path.name}-{time.time_ns()}"))
        stage.rename(path)


def edit_stage(folder, stage, inputs, generate, *, validate=True):
    """Save the edit *before* validating it, so a Docker outage cannot repeat it."""
    path = folder / f"{stage}.json"
    target = folder / ("snapshot" if stage == "proposal" else "adapted")
    if path.exists():
        checkpoint = read(path)
        if checkpoint["inputs"] != inputs:
            raise ValueError(f"edit inputs changed: {path}")
        if "error" in checkpoint:
            raise CandidateError(checkpoint["error"])
        files = snapshot(target, checkpoint["sha256"])
    else:
        if (folder / "metadata.json").exists():
            raise ValueError(f"completed attempt lost {stage} checkpoint")
        try:
            files, details = generate()
        except CandidateError as exc:
            atomically_write(path, encode(dict(inputs=inputs, error=str(exc))))
            raise
        digest = source_fingerprint(files)
        publish(target, files, digest)
        checkpoint = dict(inputs=inputs, details=details, sha256=digest)
        atomically_write(path, encode(checkpoint))

    if validate:
        stamp = folder / f"{stage}_validation.json"
        if not stamp.exists():
            error = None
            try:
                run_worker(SPREADSHEET_IMAGE, "validate_v2", files, timeout=60, collect=lambda _: None)
            except CandidateError as exc:
                error = str(exc)
            atomically_write(stamp, encode(dict(sha256=checkpoint["sha256"], error=error)))
        validation = read(stamp)
        if validation["sha256"] != checkpoint["sha256"]:
            raise ValueError("validation does not match the edit")
        if validation["error"] is not None:
            raise CandidateError(validation["error"])
    return files, checkpoint["details"]


def is_meta_run(run):
    path = run / "experiment.json"
    config = read(path) if path.exists() else {}
    if config.get("protocol") == PROTOCOL:
        return True
    if config.get("parent_selection") == "meta_greedy" or (run / "e0.json").exists():
        raise ValueError("missing or incompatible meta_greedy protocol")
    return False


def selection(run, archive):
    """Lock the exact snapshots and replayed decision sequence before Sealed."""
    entries = [read(run / f"gen_{node}/metadata.json") for node in archive]
    chain = GreedyChain(25)
    for node, entry in zip(archive, entries):
        if entry["current_genid"] != node:
            raise ValueError("unexpected generation order")
        chain.consider(entry, entry.get("gate"))
        if chain.history[-1] != entry["greedy"]:
            raise ValueError("decision disagrees with saved metrics")
    return dict(genid=chain.head, lineage=chain.lineage,
                decisions_sha256=hashlib.sha256(encode(entries)).hexdigest())


def resolve_version(reference, run, *, task=False):
    """OfficeQA transfer starts at T0. Direct Task evaluation can request an adapted version."""
    config = read(run / "experiment.json")
    if config["baseline"] != BASE_SHA or not (run / "complete.json").exists():
        raise ValueError("need a completed, locked meta_greedy run starting at M0/T0")
    complete = read(run / "complete.json")
    archive = ["initial", *range(1, config["max_generation"] + 1)]
    locked = selection(run, archive)
    experiment_id = hashlib.sha256(encode(config)).hexdigest()
    if read(run / "gen_initial/metadata.json")["experiment"] != experiment_id:
        raise ValueError("source configuration changed")
    if (complete["archive"] != archive or complete["best"] != locked["genid"]
            or read(run / "best.json") != locked or read(run / "lineage.json")["lineage"] != locked["lineage"]):
        raise ValueError("source lineage changed")
    if reference in ("initial", "0", "gen_0"):
        path = run / "gen_initial/snapshot"
        snapshot(path, BASE_SHA)
        return path
    if reference == "best":
        node = locked["genid"]
    elif reference.startswith("depth_") and reference[6:].isdecimal():
        depth = int(reference[6:])
        if depth >= len(locked["lineage"]):
            raise ValueError("requested depth was never reached")
        node = locked["lineage"][depth]
    else:
        attempt = reference.removeprefix("gen_")
        if not attempt.isdecimal() or int(attempt) not in archive:
            raise ValueError("unknown proposal or snapshot path in meta_greedy run")
        node = int(attempt)
    folder = run / f"gen_{node}"
    record = read(folder / "metadata.json")
    if not record["valid_proposal"]:
        raise ValueError("cannot use an invalid proposal")
    path = folder / ("adapted" if task else "snapshot")
    snapshot(path, record["task_sha256" if task else "snapshot_sha256"])
    return path
