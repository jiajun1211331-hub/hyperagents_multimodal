"""Watch an existing SpreadsheetBench run and resume it on token quota exhaustion.

Copy this supervisor outside the pinned checkout. It uses that checkout's
original experiment driver, checkpoints, and selection logic. Credentials are
read from host-only files, and the switch is persisted separately from the
original experiment manifest.
"""

import argparse
import datetime
import fcntl
import json
import os
from pathlib import Path
import runpy
import stat
import subprocess
import sys
import threading
import time


BACKUP_BASE = "https://tokenhub.tencentmaas.com/plan/v3"
BACKUP_MODEL = "deepseek-v4.1-flash-1017"


def timestamp():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def quota_exhausted(error):
    if getattr(error, "status_code", None) != 429:
        return False
    detail = f"{error} {getattr(error, 'body', '')}".casefold()
    return any(marker in detail for marker in (
        "insufficient_quota", "allocated quota exceeded", "quota has been exhausted",
        "quota is exhausted", "quota exhausted",
        "额度已用尽", "额度用尽",
    ))


def read_backup_key(path):
    info = path.stat()
    if not stat.S_ISREG(info.st_mode) or info.st_mode & 0o077:
        raise ValueError("backup credential must be a private regular file")
    key = path.read_text().strip()
    if not key.startswith("sk-tp-"):
        raise ValueError("expected a Tencent Token Plan credential")
    return key


def write_state(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False) + "\n")
    tmp.replace(path)


class QuotaRouter:
    def __init__(self, call, primary_base, primary_model, backup_key_file, run):
        self.call = call
        self.primary_base = primary_base
        self.primary_model = primary_model
        self.backup_key_file = backup_key_file
        self.run = run
        self.route_file = run / "api-failover.json"
        self.on_backup = self.route_file.exists()
        if self.on_backup:
            state = json.loads(self.route_file.read_text())
            if state["api_base"] != BACKUP_BASE or state["model"] != BACKUP_MODEL:
                raise ValueError("unexpected persisted backup route")
        self.backup_exhausted = False
        self.lock = threading.Lock()
        self.local = threading.local()

    def switch(self):
        with self.lock:
            if self.on_backup:
                return
            read_backup_key(self.backup_key_file)
            archive = self.run / "archive.jsonl"
            completed = json.loads(archive.read_text().splitlines()[-1])["archive"]
            write_state(self.route_file, {
                "time_utc": timestamp(),
                "reason": "primary_token_plan_quota_exhausted",
                "previous_api_base": self.primary_base,
                "previous_model": self.primary_model,
                "api_base": BACKUP_BASE,
                "model": BACKUP_MODEL,
                "completed_generations": completed,
                "first_uncommitted_generation": completed[-1] + 1,
            })
            self.on_backup = True
            print(f"{timestamp()} quota exhausted; switched to Tencent {BACKUP_MODEL}", flush=True)

    def completion(self, **kwargs):
        if kwargs.get("api_base") != self.primary_base or kwargs.get("model") != self.primary_model:
            raise ValueError("unexpected model request route")
        if not self.on_backup:
            try:
                reply = self.call(**kwargs)
                self.local.provider = "aliyun"
                return reply
            except Exception as error:
                if quota_exhausted(error):
                    self.switch()
                elif not self.on_backup:
                    raise
        kwargs.update(api_base=BACKUP_BASE, model=f"openai/{BACKUP_MODEL}",
                      api_key=read_backup_key(self.backup_key_file))
        try:
            reply = self.call(**kwargs)
        except Exception as error:
            if quota_exhausted(error):
                self.backup_exhausted = True
            raise
        self.local.provider = "tencent"
        return reply


def watch_original(job):
    """Allow the original process to drain and release its existing run lock."""
    pid = int((job / "driver.pid").read_text())
    exit_file = job / "exit.status"
    print(f"{timestamp()} waiting for original driver {pid}", flush=True)
    while not exit_file.exists():
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            time.sleep(2)
            if not exit_file.exists():
                raise RuntimeError("original driver disappeared without an exit status")
        time.sleep(10)
    return int(exit_file.read_text().strip())


def is_model_failure(message):
    return "model request failed (" in message


def run_resume(args, run):
    """Use the original driver's own validation and resume entry point."""
    checkout = args.checkout.resolve()
    manifest = json.loads((run / "experiment.json").read_text())
    head = subprocess.check_output(["git", "-C", str(checkout), "rev-parse", "HEAD"], text=True).strip()
    if head != manifest["head"]:
        raise ValueError("resume checkout differs from the original experiment")
    if not manifest["greedy_from"] or manifest["parent_selection"] != "greedy":
        raise ValueError("expected an imported greedy experiment")
    os.chdir(checkout)
    sys.path.insert(0, str(checkout))
    from integrations.office import sandbox
    import litellm

    router = QuotaRouter(litellm.completion, sandbox.API_BASE, f"openai/{sandbox.MODEL}",
                         args.backup_key_file, run)
    litellm.completion = router.completion
    original_completion = sandbox.completion

    def recorded_completion(request, usage):
        result = original_completion(request, usage)
        result["usage"][f"{router.local.provider}_api_calls"] = 1
        return result

    sandbox.completion = recorded_completion
    driver = checkout / "generate_loop.py"
    command = [
        str(driver), "--domains", "spreadsheetbench",
        "--run_id", args.job.name, "--output_dir_parent", str(args.job),
        "--resume_from", str(run), "--parent_selection", "greedy",
        "--max_generation", str(manifest["max_generation"]), "--eval_workers", str(args.workers),
        "--seed", str(manifest["seed"]), "--skip_staged_eval",
        "--office_selection", str(args.selection), "--office_prepared", str(args.prepared),
        "--greedy_from", manifest["greedy_from"],
    ]
    for attempt in range(6):
        print(f"{timestamp()} resume attempt {attempt + 1}, route "
              f"{'Tencent' if router.on_backup else 'Aliyun'}", flush=True)
        sys.argv = command
        try:
            runpy.run_path(str(driver), run_name="__main__")
            break
        except SystemExit as error:
            if error.code not in (0, None):
                raise
            break
        except sandbox.InfrastructureError as error:
            if router.backup_exhausted or not is_model_failure(str(error)) or attempt == 5:
                raise
            delay = min(300, 60 * (attempt + 1))
            print(f"{timestamp()} model request failed; retrying checkpoints in {delay}s", flush=True)
            time.sleep(delay)
    if not (run / "complete.json").exists():
        raise RuntimeError("resume exited without a completion marker")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("job", "checkout", "selection", "prepared", "backup-key-file"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--workers", type=int, required=True)
    args = parser.parse_args()
    args.job = args.job.resolve()
    args.backup_key_file = args.backup_key_file.resolve()
    read_backup_key(args.backup_key_file)
    run = args.job / f"generate_{args.job.name}"
    with (args.job / "failover.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        status = watch_original(args.job)
        if (run / "complete.json").exists():
            print(f"{timestamp()} original experiment completed; backup not needed", flush=True)
            return
        if status != 1 or not is_model_failure((args.job / "driver.log").read_text()[-12000:]):
            raise RuntimeError(f"original driver exit {status}; no recoverable model failure detected")
        print(f"{timestamp()} original model failure; resuming with quota-aware transport", flush=True)
        run_resume(args, run)


if __name__ == "__main__":
    main()
