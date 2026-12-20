"""Fail closed on a different protocol, data split, grader or historical run."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess

from .benchmarks import case_fingerprint, spreadsheet_cases
from .sandbox import SPREADSHEET_IMAGE, encode

SELECTION = Path(__file__).parent / "splits/verified400-quota-v2/selection.json"
SELECTION_SHA = "f5dbf7c91a9c8d52367d767ec58b5d9aca3b291a3189d103f6780ccb865f1d3f"
CATALOG_SHA = "bcecaa89a005bd4e3bbe98da150a86e8062c27f262e575d5e47bd9861b3525e7"
BASE_SHA = "885e8884d580a301273e635036756bbee99e6368132b71ec3ec85fedd6fd87ac"
# Includes the full task payloads and the immutable jiajun_cpu image ID.
PACKAGE_SHA = "cc793f9cc1817554e98b048b4138fa91dcdb59daaa17c320fc4e73d5986075ce"
GRADER = {
    "prepare_dataset.py": "61394e76bae364fd59102715d73c8ec4e82a138be4a7c3e489d2337ade2eada1",
    "select_subset.py": "b32b95399391ccbbe60e2c0156c0cb9de94a954a89ff99907add6b7c73522217",
    "task_assets/test.sh": "8e8597c9cb2f2777998c5d0db480cc3d9513691fc1eba653468300d9cd332c87",
    "task_assets/verify.py": "1ebbbab4ea2aa1bbd0c5c73e7197f40726543c9c860cee6263ece80d8e185ef4",
}
PROTOCOL = "verified400-quota-v2/1B"
ATTEMPTS = 20
WORKERS = (8, 4)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def image_id():
    return subprocess.check_output(
        ["docker", "image", "inspect", "--format", "{{.Id}}", SPREADSHEET_IMAGE], text=True,
    ).strip()


def check_options(opts, run):
    if (opts.domains != ["spreadsheetbench"] or opts.max_generation != ATTEMPTS
            or opts.eval_workers not in WORKERS or opts.seed != 0 or not opts.skip_staged_eval):
        raise ValueError("meta_greedy requires spreadsheetbench, 20 attempts, 8 or 4 workers, seed 0, --skip_staged_eval")
    incompatible = ("greedy_from", "office_smoke", "reset_task_agent", "reset_meta_agent",
                    "copy_root_dir", "agent_archive_path", "eval_samples", "meta_patch_files",
                    "run_baseline", "eval_test", "edit_select_parent")
    if opts.optimize_option != "only_agent" or any(getattr(opts, k, None) for k in incompatible):
        raise ValueError("meta_greedy requires a cold start with the full v2 protocol")
    stamp = run / "experiment.json"
    if stamp.exists():
        if json.loads(stamp.read_bytes()).get("protocol") != PROTOCOL:
            raise ValueError("cannot resume a different protocol or historical archive")
    elif opts.resume_from or (run.exists() and any(p.name != "run.lock" for p in run.iterdir())):
        raise ValueError("cannot import a run without a meta_greedy manifest")


def package_manifest(tasks, cases):
    ids = {role: [case.key for case in group] for role, group in cases.items()}
    expected = {case.path.name for group in cases.values() for case in group}
    if {item.name for item in tasks.iterdir()} != expected:
        raise ValueError("unexpected v2 task directories")
    if any(p.is_symlink() for p in tasks.rglob("*")):
        raise ValueError("v2 packages must contain regular files only")
    files = {}
    for group in cases.values():
        for case in group:
            parts = {p.relative_to(case.path).as_posix(): sha(p)
                     for p in sorted(case.path.rglob("*")) if p.is_file()}
            if set(parts) != {"instruction.md", "task.toml", "environment/input.xlsx",
                              "environment/Dockerfile", "tests/metadata.json", "tests/golden.xlsx",
                              "tests/test.sh", "tests/verify.py"}:
                raise ValueError(f"unexpected v2 files for {case.key}")
            for name in ("test.sh", "verify.py"):
                if parts["tests/" + name] != GRADER["task_assets/" + name]:
                    raise ValueError(f"grader changed for {case.key}")
            files[case.key] = parts
    return dict(protocol=PROTOCOL, selection=SELECTION_SHA, catalog=CATALOG_SHA, grader=GRADER,
                image=SPREADSHEET_IMAGE, image_id=image_id(), ids=ids, files=files,
                partitions={k: case_fingerprint(v) for k, v in cases.items()})


def verified_cases(selection, tasks):
    if sha(selection) != SELECTION_SHA:
        raise ValueError("expected the pinned Verified400 quota v2 selection.json, including order")
    cases = spreadsheet_cases(selection, tasks)
    manifest = package_manifest(tasks, cases)
    if (hashlib.sha256(encode(manifest)).hexdigest() != PACKAGE_SHA
            or json.loads((tasks.parent / "manifest.json").read_bytes()) != manifest):
        raise ValueError("v2 package, image or data fingerprint mismatch")
    audit = json.loads((tasks.parent / "validation.json").read_bytes())
    if audit["package"] != PACKAGE_SHA:
        raise ValueError("verifier controls are from a different package")
    if (audit["ids"] != manifest["ids"] or set(audit["scores"]) != set(manifest["files"])
            or any(set(row) != {"golden", "input"} or any(v not in (0, 1) for v in row.values())
                   for row in audit["scores"].values())):
        raise ValueError("incomplete offline verifier controls")
    for key, row in audit["scores"].items():
        expected = dict(golden=int(key not in {"341-40", "39903"}), input=int(key in {"13-1", "73-45"}))
        if row != expected:
            raise ValueError(f"offline verifier result changed for {key}; inspect the control before running")
    return cases


def main():
    parser = argparse.ArgumentParser(description="Check a prepared package and initial sources without inference")
    parser.add_argument("--tasks", type=Path, required=True)
    args = parser.parse_args()
    from .experiment import base_sources, source_fingerprint

    if source_fingerprint(base_sources()) != BASE_SHA:
        raise ValueError("M0 or T0 differs from the pinned version")
    cases = verified_cases(SELECTION, args.tasks)
    scores = json.loads((args.tasks.parent / "validation.json").read_bytes())["scores"]
    for role, group in cases.items():
        golden = [c.key for c in group if not scores[c.key]["golden"]]
        unchanged = [c.key for c in group if scores[c.key]["input"]]
        print(f"{role} ({len(group)})  reference failures {golden}  unchanged passes {unchanged}")
    print(f"Verified M0/T0, grader, image and package {PACKAGE_SHA}")


if __name__ == "__main__":
    main()
