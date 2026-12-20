"""Greedy selection of Meta versions by a single independent adaptation of T0."""

import hashlib
import json
import uuid

from .benchmarks import atomically_write, case_fingerprint
from .experiment import (
    archive_attempt, base_sources, git, read_snapshot, save_chain, source_fingerprint, write_snapshot,
)
from .greedy import GreedyChain
from .meta_evaluation import (
    EVIDENCE, adapt_initial, evaluation_dir, fixed_evidence, measure, train_files, train_result,
)
from .meta_mutation import implementation, propose
from .sandbox import API_BASE, MODEL, CandidateError, encode
from .verified400_v2 import BASE_SHA, PROTOCOL, SELECTION_SHA, image_id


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


def new_experiment(opts, run, cases, initial):
    digest = source_fingerprint(initial)
    if digest != BASE_SHA:
        raise ValueError("expected the original M0 and T0 sources")
    stamp = run / "experiment.json"
    if stamp.exists():
        raise ValueError("use a fresh meta_greedy run directory")
    config = dict(protocol=PROTOCOL, run_id=uuid.uuid4().hex, parent_selection="meta_greedy",
                  head=git("rev-parse", "HEAD").decode().strip(), baseline=digest,
                  selection=SELECTION_SHA, image_id=image_id(), api_base=API_BASE, model=MODEL,
                  temperature=0, seed=opts.seed, max_generation=opts.max_generation,
                  eval_workers=opts.eval_workers,
                  partitions={role: case_fingerprint(group) for role, group in cases.items()})
    atomically_write(stamp, encode(config))
    return hashlib.sha256(encode(config)).hexdigest()


def attempt(opts, run, experiment_id, cases, initial, evidence, archive, parent, node, seen):
    folder = run / f"gen_{node}"
    folder.mkdir(exist_ok=True)
    record = dict(current_genid=node, parent_genid=parent, valid_proposal=False, changed=[],
                  meta_changed=False, t0=source_fingerprint(initial), evidence=source_fingerprint(evidence))
    try:
        before = None
        if parent is None:
            meta = initial
            record["implementation"] = implementation(meta)
        else:
            before = read_snapshot(run / f"gen_{parent}/snapshot")
            feedback = outer_evidence(run, cases["train"], archive, parent)
            meta, details = propose(before, feedback, folder, opts.max_generation - node, seen)
            record.update(details, meta_changed=True)
        record["snapshot_sha256"] = source_fingerprint(meta)
        write_snapshot(folder / "snapshot", meta)
        atomically_write(folder / "proposal.json", encode(record))

        task, details = adapt_initial(initial, meta, before, evidence, folder)
        record.update(task_sha256=source_fingerprint(task), adaptation=details)
        write_snapshot(folder / "adapted", task)
        atomically_write(folder / "adaptation.json", encode(record))

        for role in ("train", "gate"):
            report = measure(run, experiment_id, cases, task, role, opts.eval_workers)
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
    experiment_id = new_experiment(opts, run, cases, initial)
    evidence = fixed_evidence(run, experiment_id, cases, initial, opts.eval_workers)
    chain = GreedyChain(len(cases["gate"]))
    archive, seen = [], set()
    for node in ["initial", *range(1, opts.max_generation + 1)]:
        record = attempt(opts, run, experiment_id, cases, initial, evidence, archive, chain.head, node, seen)
        if "implementation" in record:
            seen.add(record["implementation"])
        chain.consider(record, record.get("gate"))
        decision = chain.history[-1]
        record["greedy"] = decision
        atomically_write(run / f"gen_{node}/metadata.json", encode(record))
        archive_attempt(run, archive, node)
        save_chain(run, chain)
        print(f"Meta {node} {decision['reason']}, parent for next attempt: {chain.head}", flush=True)

    # Freeze selection before any held-out evaluation. Never adapt again for Sealed.
    atomically_write(run / "best.json", encode(dict(genid=chain.head, lineage=chain.lineage)))
    sealed = {}
    for node in dict.fromkeys(["initial", chain.head]):
        task = read_snapshot(run / f"gen_{node}/adapted")
        sealed[str(node)] = measure(run, experiment_id, cases, task, "sealed", opts.eval_workers)
    atomically_write(run / "complete.json", encode(dict(archive=archive, best=chain.head, sealed=sealed)))
    return chain.head
