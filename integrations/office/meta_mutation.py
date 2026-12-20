"""Host-side editing boundaries for the two different Meta Agent invocations."""

import ast
from difflib import SequenceMatcher
from pathlib import Path
import time

from .benchmarks import atomically_write
from .experiment import candidate_patch, source_fingerprint, source_path
from .sandbox import CandidateError, InfrastructureError, SPREADSHEET_IMAGE, encode, get_files, run_worker

REPO = "/work/repo/"


def meta_path(name):
    return name == "meta_agent.py" or (name.startswith("meta_utils/") and name.endswith(".py"))


def task_path(name):
    return name == "task_agent.py" or name.startswith(("task_utils/", "agent/tools/"))


def repository(container, root="repo"):
    """Check every exported file, including files the legacy collector silently drops."""
    raw = get_files(container, "/work/" + root, missing=True, regular_only=True)
    files = {}
    for path, data in raw.items():
        name = path.removeprefix(root + "/")
        if name.startswith(".git/") or "__pycache__" in Path(name).parts:
            continue
        if name == path or not source_path(name):
            raise CandidateError(f"unsupported file in {root}: {name}")
        files[REPO + name] = data
    if sum(map(len, files.values())) > 4 * 1024**2:
        raise CandidateError("candidate repository exceeds limit")
    return files


def syntax(data, name):
    try:
        compile(data, name, "exec")
        tree = ast.parse(data, filename=name)
        for node in ast.walk(tree):
            if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                if ast.get_docstring(node, clean=False) is not None:
                    node.body.pop(0)
        return tree
    except (SyntaxError, ValueError, RecursionError, TypeError) as exc:
        raise CandidateError(f"invalid Python: {name}") from exc


def implementation(files, allowed=meta_path):
    """A normalized digest also catches a rejected implementation proposed again."""
    normalized = {}
    for path, data in files.items():
        name = path.removeprefix(REPO)
        if allowed(name):
            if path.endswith(".py"):
                tree = syntax(data, name)
                if not tree.body:
                    continue
                data = ast.dump(tree).encode()
            normalized[name] = data
    return source_fingerprint(normalized)


def check_edit(before, after, allowed, seen=()):
    changed = sorted(path.removeprefix(REPO) for path in before.keys() | after.keys()
                     if before.get(path) != after.get(path))
    if not changed or any(not allowed(name) or not source_path(name) for name in changed):
        raise CandidateError(f"empty or out-of-scope edit: {changed[:5]}")
    if any(REPO + path not in after for path in ("meta_agent.py", "task_agent.py", "agent/llm.py")):
        raise CandidateError("missing required entry point")
    digest = implementation(after, allowed)
    if digest == implementation(before, allowed) or digest in seen:
        raise CandidateError("no implementation change or duplicate implementation")
    return digest, changed


def statements(data, name):
    # Compare statements independently of whitespace, line numbers and enclosing
    # function definitions. Importing a module does not execute its function bodies.
    items = []
    for node in ast.walk(syntax(data, name)):
        if not isinstance(node, ast.stmt) or isinstance(node, (
                ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Import, ast.ImportFrom, ast.Pass)):
            continue
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant):
            continue
        signature = tuple((k, ast.dump(v) if isinstance(v, ast.AST) else repr(v))
                          for k, v in ast.iter_fields(node) if not isinstance(v, list))
        items.append((node.lineno, (type(node).__name__, signature)))
    return sorted(items, key=lambda item: item[0])


def check_execution(parent, meta, executed):
    """Require a changed statement on the observed frozen-adaptation path."""
    for path, data in meta.items():
        name = path.removeprefix(REPO)
        lines = set(executed.get(name, ()))
        if not meta_path(name) or not lines or data == parent.get(path):
            continue
        old = statements(parent.get(path, b""), name)
        new = statements(data, name)
        matcher = SequenceMatcher(None, [s for _, s in old], [s for _, s in new], autojunk=False)
        for op, _, _, start, end in matcher.get_opcodes():
            if op != "equal" and any(line in lines for line, _ in new[start:end]):
                return
    raise CandidateError("no changed Meta statement ran during frozen adaptation")


def edit_session(folder, phase, invoke, frozen=None):
    """Persist raw diagnostics on the host. Only explicit training fields may be exported."""
    started = time.monotonic()

    def collect(container):
        trace = get_files(container, "/work/trace.txt", missing=True)
        if "trace.txt" in trace:
            atomically_write(folder / f"{phase}_trace.txt", trace["trace.txt"])
        if frozen is not None and repository(container, "meta") != frozen:
            raise CandidateError("frozen Meta tree was modified")
        return repository(container)

    try:
        result, usage, child = invoke(collect)
    except (CandidateError, InfrastructureError) as exc:
        details = dict(usage=getattr(exc, "usage", []), summary=getattr(exc, "last_response", ""),
                       error=type(exc).__name__, seconds=time.monotonic() - started)
        name = (f"{phase}_interrupted_{time.time_ns()}" if isinstance(exc, InfrastructureError)
                else f"{phase}_calls")
        atomically_write(folder / f"{name}.json", encode(details))
        raise
    details = dict(usage=usage, summary=result["last_response"], seconds=time.monotonic() - started,
                   truncations=result.get("truncations", []), executed=result.get("executed", {}))
    atomically_write(folder / f"{phase}_calls.json", encode(details))
    return child, details


def propose(before, evidence, folder, remaining, seen):
    def invoke(collect):
        return run_worker(SPREADSHEET_IMAGE, "meta_propose", {**before, **evidence},
                          timeout=3600, iterations=remaining, collect=collect)

    child, details = edit_session(folder, "meta", invoke)
    patch, _ = candidate_patch(before, child)
    atomically_write(folder / "meta.diff", patch)
    digest, changed = check_edit(before, child, meta_path, seen)
    return child, dict(implementation=digest, changed=changed, mutation_usage=details["usage"])
