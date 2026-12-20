"""Fixed task manifests and the existing SpreadsheetBench and OfficeQA scorers."""

from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import time
import tomllib

from .sandbox import (
    CandidateError, InfrastructureError, OFFICEQA_IMAGE, SPREADSHEET_IMAGE,
    encode, get_files, run_verifier, run_worker,
)


@dataclass(frozen=True)
class Case:
    key: str
    path: Path
    domain: str
    image: str
    timeout: int
    instruction_prefix: str = ""
    worker_mode: str = "task"


def spreadsheet_cases(selection, tasks):
    manifest = json.loads(selection.read_bytes())
    if set(manifest) != {"train", "gate", "sealed"}:
        raise ValueError("expected train, gate, sealed partitions")
    counts = {"train": 50, "gate": 25, "sealed": 25}
    if {name: len(ids) for name, ids in manifest.items()} != counts:
        raise ValueError("wrong partition sizes")
    if len({str(i) for ids in manifest.values() for i in ids}) != 100:
        raise ValueError("duplicate source ID")
    output = {}
    for name, ids in manifest.items():
        cases = []
        for key in ids:
            key = str(key)
            if not all(part.isdecimal() for part in key.split("-")):
                raise ValueError("invalid source ID")
            path = tasks / f"verified400-{key}"
            meta = json.loads((path / "tests/metadata.json").read_bytes())
            if str(meta["source_id"]) != key or not (path / "environment/input.xlsx").is_file():
                raise ValueError(f"task does not match selection: {key}")
            cases.append(Case(key, path, "spreadsheetbench", SPREADSHEET_IMAGE, 1200))
        output[name] = cases
    return output


def officeqa_cases(tasks, *, development=False):
    manifest = json.loads((tasks / "officeqa-manifest.json").read_bytes())
    if manifest["image"] != OFFICEQA_IMAGE:
        raise ValueError("unexpected OfficeQA corpus image")
    cases = []
    for path in sorted(tasks.glob("officeqa-*")):
        if path.is_dir():
            task = tomllib.loads((path / "task.toml").read_text())
            cases.append(Case(task["metadata"]["uid"], path, "officeqa_pro", OFFICEQA_IMAGE, 1800))
    expected = len(manifest["tasks"]) if development else 133
    if not expected or len(cases) != expected or len({case.key for case in cases}) != expected:
        raise ValueError(f"expected {expected} unique OfficeQA tasks")
    recorded = manifest["tasks"]
    if isinstance(recorded, dict):
        recorded = list(recorded.values())
    uids = {str(row["uid"]) for row in recorded if isinstance(row, dict) and "uid" in row}
    if uids and uids != {case.key for case in cases}:
        raise ValueError("OfficeQA directories differ from the manifest")
    return cases


def atomically_write(path, data):
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data)
    tmp.replace(path)


def solve_case(case, candidate, output, identity):
    started = time.monotonic()
    instruction = (case.path / "instruction.md").read_text().strip()
    inputs = {"domain": case.domain, "instruction": case.instruction_prefix + instruction}
    files = dict(candidate)
    if case.domain == "spreadsheetbench":
        files["/app/input.xlsx"] = (case.path / "environment/input.xlsx").read_bytes()
    else:
        inputs["answer_format"] = "Place the answer in <FINAL_ANSWER>...</FINAL_ANSWER> in the final response."
    files["/work/task.json"] = encode(inputs)

    def collect(container):
        paths = get_files(container, "/work/trace.txt", missing=True)
        if case.domain == "spreadsheetbench":
            paths.update(get_files(container, "/logs/artifacts/output.xlsx", missing=True))
        return paths

    try:
        result, usage, artifacts = run_worker(
            case.image, case.worker_mode, files, timeout=case.timeout, collect=collect
        )
        error = None
    except CandidateError as exc:
        result, usage, artifacts, error = {"final": ""}, getattr(exc, "usage", []), {}, str(exc)
    record = dict(id=case.key, identity=identity, final=result.get("final", ""),
                  candidate_error=error, usage=usage)
    for name, data in artifacts.items():
        if name in ("output.xlsx", "trace.txt"):
            atomically_write(output / name, data)
    if case.worker_mode == "task_v2":
        record.update(truncations=result.get("truncations", []), seconds=time.monotonic() - started,
                      artifacts={k: hashlib.sha256(v).hexdigest() for k, v in artifacts.items()})
        atomically_write(output / "answer.json", encode(record))
    return record, artifacts


def score_case(case, candidate, output, identity):
    output.mkdir(parents=True, exist_ok=True)
    result_path = output / "result.json"
    answer_path = output / "answer.json"
    if result_path.exists():
        result = json.loads(result_path.read_bytes())
        if result["identity"] != identity or result["id"] != case.key or result["score"] not in (0, 1):
            raise ValueError(f"resume identity mismatch for {case.key}")
        if case.worker_mode == "task_v2":
            checksum = result.pop("checksum")
            if hashlib.sha256(encode(result)).hexdigest() != checksum:
                raise ValueError(f"modified result for {case.key}")
            result["checksum"] = checksum
        return result

    if case.worker_mode == "task_v2" and answer_path.exists():
        # A grader failure must not spend another model call or count as a wrong answer.
        record = json.loads(answer_path.read_bytes())
        if record["identity"] != identity or record["id"] != case.key:
            raise ValueError(f"answer identity mismatch for {case.key}")
        artifacts = {}
        for name, sha in record["artifacts"].items():
            if name not in ("output.xlsx", "trace.txt"):
                raise ValueError("unexpected answer file")
            artifacts[name] = (output / name).read_bytes()
            if hashlib.sha256(artifacts[name]).hexdigest() != sha:
                raise ValueError(f"answer changed for {case.key}")
    else:
        record, artifacts = solve_case(case, candidate, output, identity)
    payload = {f"/tests/{path.name}": path.read_bytes() for path in (case.path / "tests").iterdir()
               if path.is_file()}
    payload["/logs/verifier/.keep"] = b""
    if case.domain == "spreadsheetbench":
        if "output.xlsx" in artifacts:
            payload["/logs/artifacts/output.xlsx"] = artifacts["output.xlsx"]
        score = run_verifier(case.image, payload) if "output.xlsx" in artifacts else 0.0
    else:
        payload["/logs/agent/codex.txt"] = encode(
            {"type": "item.completed", "item": {"type": "agent_message", "text": record["final"]}}
        )
        score = run_verifier(case.image, payload)
    if score not in (0, 1):
        raise InfrastructureError(f"unexpected reward on {case.key}")
    result = dict(record, score=score)
    if case.worker_mode == "task_v2":
        result["checksum"] = hashlib.sha256(encode(result)).hexdigest()
    atomically_write(result_path, encode(result))
    return result


def case_fingerprint(cases):
    digest = hashlib.sha256()
    for case in cases:
        digest.update(encode([case.domain, case.key, case.image]))
        if case.worker_mode != "task":
            digest.update(encode([case.worker_mode, case.timeout]))
        if case.instruction_prefix:
            digest.update(hashlib.sha256(case.instruction_prefix.encode()).digest())
        for entry in [case.path / "instruction.md", case.path / "task.toml",
                      *sorted((case.path / "tests").glob("*")),
                      case.path / "environment/input.xlsx"]:
            if entry.is_file():
                digest.update(encode(entry.relative_to(case.path).as_posix()))
                digest.update(hashlib.sha256(entry.read_bytes()).digest())
    return digest.hexdigest()


def evaluate(cases, candidate, output, workers, identity):
    output.mkdir(parents=True, exist_ok=True)
    run_identity = hashlib.sha256(encode([identity, case_fingerprint(cases)])).hexdigest()
    strict = cases[0].worker_mode == "task_v2"
    report_path = output / "report.json"
    if strict and report_path.exists():
        if any(not (output / "tasks" / case.key / "result.json").exists() for case in cases):
            raise ValueError("previously completed evaluation is missing results")
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = [
            executor.submit(score_case, case, candidate, output / "tasks" / case.key, run_identity)
            for case in cases
        ]
        if strict:
            try:
                for future in as_completed(futures):
                    future.result()
            except Exception:
                for future in futures:
                    future.cancel()
                raise
        records = [future.result() for future in futures]
    passed = int(sum(record["score"] for record in records))
    report = {"overall_accuracy": passed / len(cases), "passed": passed, "total": len(cases),
              "identity": run_identity, "candidate_errors": sum(x["candidate_error"] is not None for x in records)}
    predictions = b"".join(encode(r) + b"\n" for r in records)
    if strict:
        report["predictions_sha256"] = hashlib.sha256(predictions).hexdigest()
        if report_path.exists():
            if json.loads(report_path.read_bytes()) != report:
                raise ValueError("completed evaluation changed")
            return report
    atomically_write(output / "predictions.jsonl", predictions)
    atomically_write(report_path, encode(report))
    return report
