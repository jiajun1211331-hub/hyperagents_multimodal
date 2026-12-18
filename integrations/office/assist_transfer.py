"""Add workers to an active, single-trial A5 run without restarting its driver.

Run this file with the original pinned checkout on PYTHONPATH. The original
process owns config, locks, the forward queue, all retries and the final report.
"""

import argparse
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import replace
from datetime import datetime, timezone
import fcntl
import hashlib
import json
from pathlib import Path
import tempfile

from integrations.office import benchmarks as b, transfer as t


def active(output):
    with (output / "run.lock").open("r") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            return not (output / "summary.json").exists()
    return False


def prepare(output, run, tasks, support_csv):
    config = json.loads((output / "config.json").read_bytes())
    support, query = t.partition(tasks)
    prefix = t.five_shot_prefix(tasks, support_csv, support)
    task = t.read_snapshot(t.resolve_snapshot("initial", run))
    task_hash = t.source_fingerprint(task)
    trial = output / "trial_1"
    expected = dict(arm="A5", model=t.MODEL, runner=t.git("rev-parse", "HEAD").decode().strip(),
                    task=task_hash, meta=None, meta_version=None, meta_invoked=False,
                    support=[c.key for c in support], query=[c.key for c in query],
                    dataset=b.case_fingerprint(support + query), workers=config["workers"],
                    max_rounds=0, repeats=1, demonstrations=dict(count=5,
                    format="question_gold_answer", sha256=hashlib.sha256(prefix.encode()).hexdigest()))
    if config != expected or json.loads((trial / "query_task.json").read_bytes())["task"] != task_hash:
        raise ValueError("original runner, agent, model, demonstrations or split changed")
    query = [replace(c, instruction_prefix=prefix) for c in query]
    identity = hashlib.sha256(t.encode([[[config, 1], "query", task_hash],
                                       b.case_fingerprint(query)])).hexdigest()
    root = trial / "query/tasks"
    results = list(root.glob("*/result.json"))
    if not results or any(json.loads(p.read_bytes())["identity"] != identity for p in results):
        raise ValueError("need matching checkpoints from the active trial")
    return config, query, task, root, identity


def assist(output, config, query, task, root, identity, extra):
    # The original ThreadPoolExecutor dequeues from the front. Work backwards
    # and leave two waves to the original pool as the queues converge.
    gap = 2 * config["workers"]
    pending = {}
    with ThreadPoolExecutor(max_workers=extra) as pool:
        while True:
            free = [c for c in query if c.key not in pending.values() and not (root / c.key).exists()]
            while len(pending) < extra and len(free) > gap and active(output):
                case = free.pop()
                print("starting", case.key, flush=True)
                pending[pool.submit(publish, case, task, root, identity)] = case.key
            if not pending:
                break
            done, _ = wait(pending, return_when=FIRST_COMPLETED)
            for future in done:
                print(pending.pop(future), future.result(), flush=True)


def publish(case, task, root, identity):
    # A slow helper must never overwrite a case already started by the driver.
    dest = root / case.key
    with tempfile.TemporaryDirectory(dir=root.parent) as tmp:
        stage = Path(tmp) / case.key
        if dest.exists():
            return "driver owns case"
        result = b.score_case(case, task, stage, identity)
        if result["id"] != case.key or result["identity"] != identity:
            raise ValueError("mismatched result")
        if dest.exists():
            return "driver caught up"
        stage.rename(dest)
        return "published"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("output", "run", "tasks", "support-csv"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--extra-workers", type=int, required=True)
    args = parser.parse_args()
    output = args.output
    with (output / "assist.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        data = prepare(output, args.run, args.tasks, args.support_csv)
        if args.extra_workers < 1 or not active(output):
            raise ValueError("need a positive worker count and an active driver")
        record = dict(started=datetime.now(timezone.utc).isoformat(), original_workers=data[0]["workers"],
                      extra_workers=args.extra_workers, identity=data[-1],
                      helper_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
        log = output / "assist.json"
        b.atomically_write(log, t.encode(record))
        assist(output, *data, args.extra_workers)
        record["finished"] = datetime.now(timezone.utc).isoformat()
        b.atomically_write(log, t.encode(record))


if __name__ == "__main__":
    main()
