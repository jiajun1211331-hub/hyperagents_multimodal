"""Build and audit the pinned Verified400 package without running any agents."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from .benchmarks import atomically_write, spreadsheet_cases
from .sandbox import SPREADSHEET_IMAGE, encode, run_verifier
from .verified400_v2 import (
    CATALOG_SHA, GRADER, SELECTION, SELECTION_SHA, package_manifest, sha, verified_cases,
)


def materialize(source, grader, output):
    if sha(source / "dataset.json") != CATALOG_SHA or sha(SELECTION) != SELECTION_SHA:
        raise ValueError("unexpected dataset or selection")
    if {name: sha(grader / name) for name in GRADER} != GRADER:
        raise ValueError("RSIHub preparer or grader changed")
    sys.path.insert(0, str(grader))
    try:
        import prepare_dataset
        import select_subset
    finally:
        sys.path.pop(0)
    for module in (select_subset, prepare_dataset):
        if Path(module.__file__).resolve().parent != grader.resolve():
            raise ValueError("imported a different preparer")
    resolved = select_subset.resolve(source, SELECTION)
    catalog = {str(row["id"]): row for row in json.loads((source / "dataset.json").read_bytes())}
    if len(catalog) != 400 or resolved["selected_count"] != 100:
        raise ValueError("wrong Verified400 catalog size or task count")
    tasks = output / "tasks"
    with TemporaryDirectory(dir=output) as tmp:
        stage = Path(tmp) / "tasks"
        for name, files in resolved["samples"].items():
            row = catalog[files["source_id"]]
            prepare_dataset.write_task(stage / name, source, row, files, SPREADSHEET_IMAGE,
                                       [], None, prepare_dataset.OFFLINE_RULE)
            for label, target in (("input", "environment/input.xlsx"), ("golden", "tests/golden.xlsx")):
                if sha(stage / name / target) != sha(source / files[label]):
                    raise ValueError(f"{name}: {label} was modified")
        cases = spreadsheet_cases(SELECTION, stage)
        manifest = package_manifest(stage, cases)
        if tasks.exists():
            if package_manifest(tasks, spreadsheet_cases(SELECTION, tasks)) != manifest:
                raise ValueError("refusing to replace different task data")
        else:
            stage.rename(tasks)
    stamp = output / "manifest.json"
    if stamp.exists() and json.loads(stamp.read_bytes()) != manifest:
        raise ValueError("different data or image, use a new package directory")
    atomically_write(stamp, encode(manifest))
    return manifest


def compare_reference(reference, manifest):
    """Compare all overlapping grading inputs, and require all original Sealed IDs."""
    compared = []
    for key, parts in manifest["files"].items():
        folder = reference / f"verified400-{key}"
        if not folder.exists() and key not in manifest["ids"]["sealed"]:
            continue
        for name, digest in parts.items():
            if sha(folder / name) != digest:
                raise ValueError(f"original task differs for {key}: {name}")
        compared.append(key)
    return compared


def controls(output, manifest, workers, reference):
    package = hashlib.sha256(encode(manifest)).hexdigest()
    ids = manifest["ids"]
    compared = compare_reference(reference, manifest) if reference else []
    cache = output / "controls" / package
    cache.mkdir(parents=True, exist_ok=True)

    def score(key):
        folder = output / "tasks" / f"verified400-{key}"
        payload = {f"/tests/{p.name}": p.read_bytes() for p in (folder / "tests").iterdir()}
        payload["/logs/verifier/.keep"] = b""
        row = {}
        for label, path in (("golden", "tests/golden.xlsx"), ("input", "environment/input.xlsx")):
            stamp = cache / f"{key}-{label}.json"
            if not stamp.exists():
                payload["/logs/artifacts/output.xlsx"] = (folder / path).read_bytes()
                value = run_verifier(manifest["image_id"], payload)
                if value not in (0, 1):
                    raise ValueError(f"unexpected verifier score for {key}")
                atomically_write(stamp, encode(int(value)))
            row[label] = json.loads(stamp.read_bytes())
        print(f"{key}: {row}", flush=True)
        return key, row

    with ThreadPoolExecutor(max_workers=workers) as pool:
        scores = dict(pool.map(score, manifest["files"]))
    anomalies = {role: [k for k in keys if scores[k] != {"golden": 1, "input": 0}]
                 for role, keys in ids.items()}
    report = dict(package=package, ids=ids, compared=compared, scores=scores, anomalies=anomalies)
    atomically_write(output / "validation.json", encode(report))
    verified_cases(SELECTION, output / "tasks")
    print(f"Verified {len(scores)} packages, compared {len(compared)} historical tasks. "
          f"Control exceptions (unchanged scoring): {anomalies}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "grader-dir", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--reference-tasks", type=Path,
                        help="Original 50/25/25 packages for a byte-level Sealed check")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "prepare.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest = materialize(args.source, args.grader_dir, args.output)
        controls(args.output, manifest, args.workers, args.reference_tasks)


if __name__ == "__main__":
    main()
