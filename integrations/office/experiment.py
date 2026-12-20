"""Run SpreadsheetBench with upstream HyperAgents selection and agent interfaces."""

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import tempfile

from utils.gl_utils import (
    get_readme_description, load_archive_data, select_parent, update_and_save_archive,
)
from .benchmarks import (
    atomically_write, case_fingerprint, evaluate, officeqa_cases, spreadsheet_cases,
)
from .greedy import GreedyChain
from .sandbox import (
    CandidateError, MODEL, OFFICEQA_IMAGE, SPREADSHEET_IMAGE, encode, get_files, run_worker,
)

ROOT = Path(__file__).resolve().parents[2]


def git(*args, cwd=ROOT):
    return subprocess.check_output(["git", "-C", str(cwd), *args])


def base_sources():
    tracked = git("ls-files", "-z").decode().split("\0")
    baseline = {f"/work/repo/{name}": (ROOT / name).read_bytes()
                for name in tracked if name and source_path(name)}
    baseline["/work/repo/README.md"] = get_readme_description().encode()
    return baseline


def source_path(name):
    path = Path(name)
    if any(part.startswith(".") or part == "__pycache__" for part in path.parts):
        return False
    if not path.suffix.lower() in {".py", ".md", ".txt", ".json", ".yaml", ".yml", ".toml", ".sh"}:
        return False
    protected = {"domains", "integrations", "analysis", "baselines", "outputs",
                 "generate_loop.py", "run_meta_agent.py", "run_task_agent.py",
                 "requirements.txt", "requirements_dev.txt", "select_next_parent.py", "setup_initial.sh"}
    return path.parts[0] not in protected


def source_fingerprint(sources):
    manifest = [(key, hashlib.sha256(data).hexdigest()) for key, data in sorted(sources.items())]
    return hashlib.sha256(encode(manifest)).hexdigest()


def read_snapshot(path):
    path = path.resolve(strict=True)
    sources = {"/work/repo/" + entry.relative_to(path).as_posix(): entry.read_bytes()
               for entry in path.rglob("*") if entry.is_file() and not entry.is_symlink()
               and source_path(entry.relative_to(path).as_posix())}
    if not all(f"/work/repo/{file}" in sources for file in ("meta_agent.py", "task_agent.py", "agent/llm.py")):
        raise ValueError(f"incomplete agent snapshot: {path}")
    return sources


def write_snapshot(path, sources):
    for name, data in sources.items():
        entry = path / name.removeprefix("/work/repo/")
        entry.parent.mkdir(parents=True, exist_ok=True)
        atomically_write(entry, data)


def candidate_patch(before, after):
    with tempfile.TemporaryDirectory() as sandbox:
        tree = Path(sandbox)
        git("init", "-q", cwd=tree)
        write_snapshot(tree, before)
        git("add", "--force", ".", cwd=tree)
        original = git("write-tree", cwd=tree).decode().strip()
        for key in before.keys() - after.keys():
            (tree / key.removeprefix("/work/repo/")).unlink()
        write_snapshot(tree, after)
        git("add", "--all", "--force", cwd=tree)
        changed = git("diff", "--cached", "--name-only", original, cwd=tree).decode().splitlines()
        return git("diff", "--cached", "--binary", original, cwd=tree), changed


def validated_sources(container):
    archived = get_files(container, "/work/repo")
    files = {f"/work/{path}": data for path, data in archived.items()
             if path.startswith("repo/") and source_path(path.removeprefix("repo/"))}
    if sum(map(len, files.values())) > 4 * 1024**2:
        raise CandidateError("candidate repository exceeds limit")
    for path, data in files.items():
        if path.endswith(".py"):
            try:
                compile(data, path, "exec")
            except SyntaxError as exc:
                raise CandidateError(f"invalid Python: {path}:{exc.lineno}") from None
    return files


def train_evidence(run, archive, parent):
    # Preserve the upstream archive interface while publishing Train evidence only.
    files = {"/work/evidence/archive.jsonl": encode({
        "current_genid": archive[-1], "archive": archive,
    }) + b"\n"}
    for node in archive:
        previous = run / f"gen_{node}"
        train = previous / "spreadsheetbench_eval"
        prefix = f"/work/evidence/gen_{node}"
        for name in ("report.json", "predictions.jsonl"):
            path = train / name
            if path.exists():
                files[f"{prefix}/spreadsheetbench_eval/{name}"] = path.read_bytes()
        metadata_path = previous / "metadata.json"
        if metadata_path.is_file():
            metadata = json.loads(metadata_path.read_bytes())
            allowed = ("current_genid", "parent_genid", "valid_parent", "run_full_eval", "run_eval")
            files[f"{prefix}/metadata.json"] = encode({
                key: metadata[key] for key in allowed if key in metadata
            })
        patch = previous / "agent_output/model_patch.diff"
        if patch.exists():
            files[f"{prefix}/model_patch.diff"] = patch.read_bytes()
    previous = run / f"gen_{parent}/spreadsheetbench_eval/tasks"
    # The full Train report is available for each evaluated generation. Preserve
    # traces for the selected parent where a solve failed.
    for result_path in sorted(previous.glob("*/result.json")):
        result = json.loads(result_path.read_bytes())
        trace = result_path.with_name("trace.txt")
        if result["score"] == 0 and trace.exists():
            target = f"/work/evidence/gen_{parent}/spreadsheetbench_eval/traces/{result['id']}.txt"
            files[target] = trace.read_bytes()[-64_000:]
    files["/work/evidence/README.md"] = (
        f"Selected parent: gen_{parent}. Training feedback from SpreadsheetBench.\n"
        "The separate validation and held-out assessments are private.\n"
    ).encode()
    return files


def run_generation(run, node, parent, archive, baseline, cases, opts):
    tree = getattr(opts, "office_tree_v2", False)
    folder = run / f"gen_{node}"
    folder.mkdir(parents=True, exist_ok=True)
    snapshot = folder / "snapshot"
    prepared = folder / "proposal.json"
    patchfile = folder / "agent_output/model_patch.diff"
    if prepared.exists():
        proposal = json.loads(prepared.read_bytes())
        if proposal["parent_genid"] != parent:
            raise ValueError(f"parent changed after proposal for gen_{node}")
        sources = read_snapshot(snapshot) if proposal["valid_proposal"] else None
        if sources and source_fingerprint(sources) != proposal["snapshot_sha256"]:
            raise ValueError(f"snapshot changed after proposal for gen_{node}")
    else:
        sources = baseline
        proposal = {"current_genid": node, "parent_genid": parent, "prev_patch_files": [],
                    "curr_patch_files": [], "model": MODEL, "valid_proposal": True,
                    "changed": [], "mutation_usage": []}
        if parent is not None:
            parent_folder = run / f"gen_{parent}"
            before = read_snapshot(parent_folder / "snapshot")
            parent_meta = json.loads((parent_folder / "metadata.json").read_bytes())
            if tree and source_fingerprint(before) != parent_meta["snapshot_sha256"]:
                raise ValueError("tree parent snapshot changed")
            proposal["prev_patch_files"] = parent_meta["prev_patch_files"] + parent_meta["curr_patch_files"]
            if tree:
                proposal["parent_agent_success"] = False

            def collect(container):
                # A successful Meta execution can still produce a bad or empty patch.
                if tree:
                    proposal["parent_agent_success"] = True
                    trace = get_files(container, "/work/trace.txt", missing=True)
                    if "trace.txt" in trace:
                        atomically_write(folder / "meta_trace.txt", trace["trace.txt"])
                return validated_sources(container)

            try:
                _, usage, sources = run_worker(
                    SPREADSHEET_IMAGE, "meta_tree" if tree else "meta",
                    {**before, **train_evidence(run, archive, parent)},
                    timeout=3600, iterations=opts.max_generation - int(node), collect=collect,
                )
                if tree:
                    proposal["parent_agent_success"] = True
                proposal["mutation_usage"] = usage
                if not sources:
                    raise CandidateError("empty repository")
                patch, changed = candidate_patch(before, sources)
                patchfile.parent.mkdir(exist_ok=True)
                atomically_write(patchfile, patch)
                if tree and not patch:
                    raise CandidateError("empty patch")
                proposal.update(curr_patch_files=[str(patchfile)], changed=changed)
                run_worker(SPREADSHEET_IMAGE, "validate_v2" if tree else "validate",
                           sources, timeout=60, collect=lambda _: None)
            except CandidateError as exc:
                if tree and not proposal["parent_agent_success"]:
                    proposal["mutation_usage"] = getattr(exc, "usage", [])
                proposal.update(valid_proposal=False, candidate_error=str(exc))
                if tree:
                    print(f"Gen {node}: invalid proposal, parent_agent_success={proposal['parent_agent_success']}",
                          flush=True)
                sources = None
        if sources is not None:
            write_snapshot(snapshot, sources)
            proposal["snapshot_sha256"] = source_fingerprint(sources)
        atomically_write(prepared, encode(proposal))

    report = dict(proposal)
    if sources is not None:
        for partition, label in (("train", ""), ("gate", "_val")):
            target = folder / f"spreadsheetbench_eval{label}"
            if tree:
                from .tree_v2 import evaluate_split

                metrics = evaluate_split(opts, run, cases[partition], sources, target, proposal["snapshot_sha256"])
            else:
                metrics = evaluate(cases[partition], sources, target, opts.eval_workers, proposal["snapshot_sha256"])
            print(f"Gen {node} {partition}: {metrics['passed']}/{metrics['total']}", flush=True)
    report.update(run_eval=sources is not None, run_full_eval=sources is not None, valid_parent=sources is not None)
    atomically_write(folder / "metadata.json", encode(report))
    return report


def check_experiment_revision(run, experiment, archive):
    manifest = run / "experiment.json"
    if not manifest.exists():
        atomically_write(manifest, encode(experiment))
        return
    previous = json.loads(manifest.read_bytes())
    head = experiment["head"]
    if {**previous, "head": head} != experiment:
        raise ValueError("experiment configuration has changed")
    revisions_file = run / "runner-revisions.json"
    revisions = json.loads(revisions_file.read_bytes()) if revisions_file.exists() else []
    active_head = revisions[-1]["head"] if revisions else previous["head"]
    if active_head == head:
        return
    if os.getenv("HYPERAGENTS_ACK_EVIDENCE_UPGRADE_FROM") != active_head:
        raise ValueError("experiment runner revision has changed")
    changed = set(git("diff", "--name-only", active_head, head).decode().splitlines())
    supported = {"integrations/office/experiment.py", "integrations/office/tests/test_train_evidence.py"}
    if not changed or not changed <= supported:
        raise ValueError("cannot resume an evidence-only change across these changed files")
    next_gen = len(archive)
    first_proposal = next_gen + (run / f"gen_{next_gen}/proposal.json").exists()
    revisions.append({
        "previous_head": active_head,
        "head": head,
        "archive_at_resume": archive,
        "first_generation_using_new_evidence": first_proposal,
        "change": "Restore the Train archive index and allowlisted generation metadata for Meta agents.",
    })
    atomically_write(revisions_file, encode(revisions))


def consider_generation(chain, run, node):
    folder = run / f"gen_{node}"
    proposal = json.loads((folder / "metadata.json").read_bytes())
    if proposal["current_genid"] != node:
        raise ValueError(f"generation mismatch in {folder}")
    gate = None
    if proposal["valid_proposal"]:
        gate = json.loads((folder / "spreadsheetbench_eval_val/report.json").read_bytes())
    chain.consider(proposal, gate)
    decision = chain.history[-1]
    if "greedy" in proposal:
        if proposal["greedy"] != decision:
            raise ValueError(f"stored greedy decision disagrees with Gate for {node}")
    else:
        # train_evidence only exposes allowlisted fields, never these Gate scores.
        proposal["greedy"] = decision
        atomically_write(folder / "metadata.json", encode(proposal))


def save_chain(run, chain):
    # These views are regenerated from committed attempts on every resume.
    atomically_write(run / "greedy_history.jsonl",
                     b"".join(encode(entry) + b"\n" for entry in chain.history))
    atomically_write(run / "lineage.json", encode({
        "lineage": chain.lineage, "incumbent": chain.head,
        "lineage_depth": len(chain.lineage) - 1, "meta_revision_count": chain.meta_revisions,
    }))


def archive_attempt(run, archive, node):
    # Keep the original archive schema. A torn last line would prevent recovery.
    path = run / "archive.jsonl"
    previous = path.read_bytes() if path.exists() else b""
    archive.append(node)
    entry = encode({"current_genid": node, "archive": archive})
    atomically_write(path, previous + entry + b"\n")


def import_lineage(run, source, experiment, cases):
    """Import only the selected ancestry, without mutating old runs or copying Sealed."""
    prior = source.parent
    previous = json.loads((prior / "experiment.json").read_bytes())
    for key in ("baseline", "model", "partitions", "seed"):
        if previous[key] != experiment[key]:
            raise ValueError(f"source experiment mismatch: {key}")
    ancestors = []
    while True:
        meta = json.loads((source / "metadata.json").read_bytes())
        node = meta["current_genid"]
        if source.name != f"gen_{node}" or not meta["valid_proposal"]:
            raise ValueError(f"invalid source snapshot: {source}")
        ancestors.append((source, meta))
        if len(ancestors) > experiment["max_generation"]:
            raise ValueError("ancestry exceeds generation budget")
        parent = meta["parent_genid"]
        if parent is None:
            break
        if parent != "initial" and not (type(parent) is int and 0 < parent < node):
            raise ValueError(f"invalid source parent: {parent}")
        source = prior / f"gen_{parent}"

    chain = GreedyChain(len(cases["gate"]), one_based=True)
    patches = []
    entries = []
    with tempfile.TemporaryDirectory(dir=run) as tmp:
        for i, (folder, meta) in enumerate(reversed(ancestors), 1):
            target = Path(tmp) / f"gen_{i}"
            target.mkdir()
            for name in ("snapshot", "spreadsheetbench_eval", "spreadsheetbench_eval_val"):
                shutil.copytree(folder / name, target / name)
            digest = source_fingerprint(read_snapshot(target / "snapshot"))
            if digest != meta["snapshot_sha256"] or (i == 1 and digest != previous["baseline"]):
                raise ValueError(f"source hash mismatch: {folder}")
            for split, suffix in (("train", ""), ("gate", "_val")):
                base = target / f"spreadsheetbench_eval{suffix}"
                report = json.loads((base / "report.json").read_bytes())
                results = [json.loads(line) for line in (base / "predictions.jsonl").read_bytes().splitlines()]
                if ([r["id"] for r in results] != [c.key for c in cases[split]]
                        or report["total"] != len(results)
                        or report["passed"] != sum(r["score"] for r in results)):
                    raise ValueError(f"source scores mismatch: {base}")
            current = []
            if i > 1:
                patch = Path("agent_output/model_patch.diff")
                (target / patch).parent.mkdir()
                shutil.copyfile(folder / patch, target / patch)
                current.append(str(run / target.name / patch))
            proposal = json.loads((folder / "proposal.json").read_bytes())
            for data in (proposal, meta):
                data.update(source_genid=meta.get("source_genid", meta["current_genid"]),
                            current_genid=i, parent_genid=chain.head,
                            prev_patch_files=list(patches), curr_patch_files=current)
                data.pop("greedy", None)
            patches.extend(current)
            atomically_write(target / "proposal.json", encode(proposal))
            atomically_write(target / "metadata.json", encode(meta))
            consider_generation(chain, Path(tmp), i)
            if chain.head != i:
                raise ValueError(f"source lineage does not strictly improve at {folder}")
            entries.append(encode({"current_genid": i, "archive": chain.lineage}) + b"\n")
        for i in chain.lineage:
            dest = run / f"gen_{i}"
            if dest.exists():
                # Recover only an identical partially published import.
                if (dest / "metadata.json").read_bytes() != (Path(tmp) / dest.name / "metadata.json").read_bytes():
                    raise ValueError(f"conflicting import: {dest}")
            else:
                (Path(tmp) / dest.name).rename(dest)
        atomically_write(run / "archive.jsonl", b"".join(entries))
    return chain.lineage.copy()


def run_locked(opts, run, cases):
    baseline = base_sources()
    experiment = {"head": git("rev-parse", "HEAD").decode().strip(), "seed": opts.seed,
                  "max_generation": opts.max_generation, "parent_selection": opts.parent_selection,
                  "model": MODEL, "baseline": source_fingerprint(baseline),
                  "partitions": {key: case_fingerprint(value) for key, value in cases.items()}}
    source = getattr(opts, "greedy_from", None)
    if source:
        source = Path(source).resolve()
        experiment["greedy_from"] = str(source)
    archive_file = run / "archive.jsonl"
    archive = load_archive_data(archive_file)["archive"] if archive_file.exists() else []
    check_experiment_revision(run, experiment, archive)
    greedy = opts.parent_selection == "greedy"
    record = archive_attempt if greedy else update_and_save_archive
    if source and not archive:
        archive = import_lineage(run, source, experiment, cases)
    if not archive:
        run_generation(run, "initial", None, archive, baseline, cases, opts)
        record(run, archive, "initial")
    chain = None
    if greedy:
        chain = GreedyChain(len(cases["gate"]), one_based=bool(source))
        for node in archive:
            consider_generation(chain, run, node)
        save_chain(run, chain)
    for node in range(len(archive) + int(bool(source)), opts.max_generation + 1):
        random.seed(f"{opts.seed}:{node}")
        parent = chain.head if chain else select_parent(
            archive, run, ["spreadsheetbench"], method=opts.parent_selection)
        print(f"Gen {node} parent {parent}", flush=True)
        run_generation(run, node, parent, archive, baseline, cases, opts)
        if chain:
            consider_generation(chain, run, node)
            print(f"Gen {node} {chain.history[-1]['reason']}, incumbent {chain.head}", flush=True)
        record(run, archive, node)
        if chain:
            save_chain(run, chain)
    best = chain.head if chain else select_parent(archive, run, ["spreadsheetbench"], method="best")
    atomically_write(run / "best.json", encode({"genid": best}))
    for node in dict.fromkeys([archive[0], best]):
        folder = run / f"gen_{node}"
        sources = read_snapshot(folder / "snapshot")
        metrics = evaluate(cases["sealed"], sources, folder / "spreadsheetbench_eval_test",
                           opts.eval_workers, source_fingerprint(sources))
        print(f"Gen {node} sealed: {metrics['passed']}/{metrics['total']}", flush=True)
    atomically_write(run / "complete.json", encode({"archive": archive, "best": best}))
    return best


def evolve(opts):
    if not opts.office_selection or not opts.office_prepared or not (opts.output_dir_parent or opts.resume_from):
        raise ValueError("spreadsheetbench requires --office_selection, --office_prepared and an output or resume path")
    if opts.eval_test or opts.meta_patch_files or opts.edit_select_parent or opts.run_baseline:
        raise ValueError("unsupported SpreadsheetBench evolution option")
    if not opts.resume_from and not opts.run_id:
        raise ValueError("provide a unique --run_id")
    run = Path(opts.resume_from or (Path(opts.output_dir_parent) / f"generate_{opts.run_id}")).resolve()
    tree = getattr(opts, "office_tree_v2", False)
    if tree:
        from .tree_v2 import tree_cases, run_tree

        cases = tree_cases(opts, run)
    elif opts.parent_selection == "meta_greedy":
        from .verified400_v2 import check_options, verified_cases

        check_options(opts, run)
        cases = verified_cases(Path(opts.office_selection), Path(opts.office_prepared))
    else:
        cases = spreadsheet_cases(Path(opts.office_selection), Path(opts.office_prepared))
    run.mkdir(parents=True, exist_ok=True)
    if opts.office_smoke:
        cases = {key: entries[:opts.office_smoke] for key, entries in cases.items()}
    with (run / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if tree:
            return run_tree(opts, run, cases)
        if opts.parent_selection == "meta_greedy":
            from .meta_greedy import run_meta_greedy

            return run_meta_greedy(opts, run, cases)
        return run_locked(opts, run, cases)


def resolve_snapshot(reference, run, *, task=False):
    from .meta_checkpoint import is_meta_run, resolve_version

    if is_meta_run(run):
        return resolve_version(reference, run, task=task)
    path = Path(reference)
    if path.is_dir():
        return path
    if reference == "best":
        reference = str(json.loads((run / "best.json").read_bytes())["genid"])
    if reference in ("initial", "0", "gen_0"):
        manifest = run / "experiment.json"
        if manifest.exists() and json.loads(manifest.read_bytes()).get("greedy_from"):
            return run / "gen_1/snapshot"
        return run / "gen_initial/snapshot"
    generation = reference.removeprefix("gen_")
    if not generation.isdecimal():
        raise ValueError(f"unknown snapshot reference: {reference}")
    return run / f"gen_{generation}/snapshot"


def evaluate_officeqa():
    parser = argparse.ArgumentParser(description="Evaluate a selected Task Agent on OfficeQA Pro")
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--meta", required=True)
    parser.add_argument("--task", required=True)
    parser.add_argument("--tasks", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--smoke", type=int, choices=[1, 2, 3])
    parser.add_argument("--adapt-tasks", type=Path,
                        help="Separate OfficeQA development assets for one frozen-Meta adaptation")
    opts = parser.parse_args()
    paths = {role: resolve_snapshot(getattr(opts, role), opts.run, task=role == "task")
             for role in ("meta", "task")}
    sources = {role: read_snapshot(path) for role, path in paths.items()}
    cases = officeqa_cases(opts.tasks)
    development = officeqa_cases(opts.adapt_tasks, development=True) if opts.adapt_tasks else []
    if development:
        development_ids = {case.key for case in development}
        holdout_ids = {case.key for case in cases}
        development_prompts = {(case.path / "instruction.md").read_text().strip() for case in development}
        holdout_prompts = {(case.path / "instruction.md").read_text().strip() for case in cases}
        if development_ids & holdout_ids or development_prompts & holdout_prompts:
            raise ValueError("development tasks overlap OfficeQA Pro")
    if opts.smoke:
        cases = cases[:opts.smoke]
    info = {role: {"path": str(path.resolve()), "sha256": source_fingerprint(sources[role])}
            for role, path in paths.items()}
    info.update(meta_invoked=bool(development), model=MODEL, total=len(cases),
                development=case_fingerprint(development) if development else None,
                runner=git("rev-parse", "HEAD").decode().strip())
    opts.output.mkdir(parents=True, exist_ok=True)
    with (opts.output / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        stamp = opts.output / "agents.json"
        if stamp.exists() and json.loads(stamp.read_bytes()) != info:
            raise ValueError("evaluation versions changed since the first attempt")
        atomically_write(stamp, encode(info))
        task_sources = sources["task"]
        if development:
            adapted = opts.output / "adapted"
            adaptation = opts.output / "adaptation.json"
            if adaptation.exists():
                task_sources = read_snapshot(adapted)
                if source_fingerprint(task_sources) != json.loads(adaptation.read_bytes())["sha256"]:
                    raise ValueError("adapted Task snapshot changed")
            else:
                evidence_dir = opts.output / "development"
                evaluate(development, task_sources, evidence_dir, opts.workers, info)
                meta_files = {name.replace("/work/repo/", "/work/meta/", 1): data
                              for name, data in sources["meta"].items()}
                evidence = {f"/work/evidence/{name}": (evidence_dir / name).read_bytes()
                            for name in ("predictions.jsonl", "report.json")}
                _, usage, amended = run_worker(
                    OFFICEQA_IMAGE, "adapt", {**task_sources, **meta_files, **evidence},
                    timeout=3600, iterations=0, collect=validated_sources,
                )
                patch, changed = candidate_patch(task_sources, amended)
                run_worker(OFFICEQA_IMAGE, "validate", amended, timeout=60, collect=lambda _: None)
                write_snapshot(adapted, amended)
                atomically_write(opts.output / "adaptation.diff", patch)
                atomically_write(adaptation, encode({"sha256": source_fingerprint(amended),
                                                      "changed": changed, "usage": usage}))
                task_sources = amended
        result = evaluate(cases, task_sources, opts.output, opts.workers,
                          [info, source_fingerprint(task_sources)])
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    evaluate_officeqa()
