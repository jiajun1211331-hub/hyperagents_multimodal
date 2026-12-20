"""Exercise the real Docker runtime with deterministic local replies and no model credentials."""

import json
import os
from pathlib import Path
import tempfile
from unittest.mock import patch

from integrations.office import sandbox
from integrations.office.benchmarks import Case
from integrations.office.experiment import base_sources, source_fingerprint
from integrations.office.meta_evaluation import adapt_initial
from integrations.office.meta_mutation import implementation, propose
from integrations.office.transfer import adapt_once
from integrations.office.verified400_v2 import BASE_SHA


def main():
    base = base_sources()
    assert source_fingerprint(base) == BASE_SHA
    guard = """
set -eu
test "$(wc -l </proc/net/route)" = 1
test ! -e /var/run/docker.sock
test ! -e /tests/golden.xlsx
test ! -e /work/repo/integrations
test ! -e /work/repo/outputs
test ! -e /work/evidence/gate
test ! -e /work/evidence/sealed
test -z "${HYPERAGENTS_API_KEY:-}"
test -z "${HYPERAGENTS_CREDENTIAL_FILE:-}"
test -z "${HYPERAGENTS_TENCENT_CREDENTIAL_FILE:-}"
"""
    outer = guard + """
test ! -d /work/meta
test "$(id -u)" != 0
if echo restricted >> task_agent.py; then exit 21; fi
if mv task_agent.py /tmp/task.py; then exit 22; fi
test -f /work/evidence/index.json
mkdir meta_utils
echo 'def message(): return "diagnose-first"' > meta_utils/check.py
sed -i '1i from meta_utils.check import message' meta_agent.py
sed -i 's/Modify any part/{message()} Modify any part/' meta_agent.py
"""
    inner = guard + """
test -f /work/meta/meta_agent.py
test "$(id -u)" != 0
if echo forbidden >> /work/meta/meta_agent.py; then exit 20; fi
if echo forbidden >> agent/llm_withtools.py; then exit 21; fi
if sed -i '1i forbidden' agent/llm_withtools.py; then exit 22; fi
if mv agent /tmp/agent; then exit 23; fi
test -w agent/tools/bash.py
git status --short
test -f /work/evidence/index.json
test ! -e /work/repo/meta_utils
! grep -q diagnose-first /work/repo/meta_agent.py
! grep -q edited_once task_agent.py
echo 'edited_once = True' >> task_agent.py
"""
    commands = iter([
        ("meta_adapt", inner), ("meta_propose", outer), ("meta_adapt", inner),
        ("meta_adapt", inner + "echo invalid > rogue.py\n"),
        ("meta_propose", guard + "echo invalid > rogue.py\n"),
        ("meta_transfer", guard + "test -f /work/evidence/demo/result.json\necho 'target = True' >> task_agent.py"),
    ])
    sessions = []

    def reply(request, usage):
        assert request["temperature"] == 0
        assert request["messages"][-1]["content"].endswith(
            sandbox.EDIT_BUDGET.format(remaining=40 - len(usage)))
        if not usage:
            phase, command = next(commands)
            assert request["messages"][0] == {"role": "system", "content": sandbox.OFFLINE + sandbox.PHASES[phase]}
            if sessions and phase in ("meta_adapt", "meta_transfer"):
                assert "diagnose-first" in request["messages"][-1]["content"]
            assert "Modify any part of the codebase" not in request["messages"][-1]["content"]
            sessions.append(phase)
            text = "<json>" + json.dumps({"tool_name": "bash", "tool_input": {"command": command}}) + "</json>"
        else:
            assert "Exit: 0" in request["messages"][-1]["content"], request["messages"][-1]["content"][-600:]
            text = "Completed local change."
        usage.append({"total_tokens": 1})
        return {"text": text}

    evidence = {"/work/evidence/index.json": b"[]"}
    with tempfile.TemporaryDirectory() as tmp, patch.object(sandbox, "completion", reply), \
            patch.dict(os.environ, HYPERAGENTS_API_KEY="host-fixture", HYPERAGENTS_CREDENTIAL_FILE="host-only"), \
            patch.object(sandbox, "read_token", side_effect=AssertionError("no credentials allowed")):
        root = Path(tmp)
        folders = [root / str(i) for i in range(6)]
        for path in folders:
            path.mkdir()
        baseline, _ = adapt_initial(base, base, None, evidence, folders[0])
        candidate, meta = propose(base, evidence, folders[1], 19, {implementation(base)})
        assert meta["changed"] == ["meta_agent.py", "meta_utils/check.py"]
        child, details = adapt_initial(base, candidate, base, evidence, folders[2])
        assert details["changed"] == ["task_agent.py"] and child == baseline
        calls = json.loads((folders[2] / "task_calls.json").read_bytes())
        assert "meta_utils/check.py" in calls["executed"]
        sandbox.run_worker(sandbox.SPREADSHEET_IMAGE, "validate_v2", child, timeout=60, collect=lambda _: None)
        for edit, reason in (
            (lambda: adapt_initial(base, candidate, base, evidence, folders[3]), "out-of-scope"),
            (lambda: propose(base, evidence, folders[4], 18, set()), "out-of-scope"),
        ):
            try:
                edit()
            except sandbox.CandidateError as exc:
                assert reason in str(exc), str(exc)
            else:
                raise AssertionError("out-of-scope edit escaped")
        support = folders[5] / "support"
        (support / "tasks/demo").mkdir(parents=True)
        (support / "report.json").write_text("{}")
        (support / "instruction.md").write_text("offline fixture")
        (support / "tasks/demo/result.json").write_text(json.dumps(
            dict(id="demo", score=0, final="offline", candidate_error=None)))
        cases = [Case("demo", support, "officeqa_pro", sandbox.OFFICEQA_IMAGE, 60, worker_mode="task_v2")]
        child, details = adapt_once(base, candidate, cases, folders[5], 4)
        assert details["changed"] == ["task_agent.py"] and b"target = True" in child["/work/repo/task_agent.py"]
        assert len(sessions) == 6

        def solve(request, usage):
            assert request["temperature"] == 0
            assert request["messages"][0]["content"] == sandbox.OFFLINE + sandbox.PHASES["task_v2"]
            assert "Remaining tool calls" not in request["messages"][-1]["content"]
            if not usage:
                command = guard + """
test ! -e /work/evidence
test ! -e /work/meta
test ! -e /tests/metadata.json
test -e /app/input.xlsx
"""
                text = ('<｜｜DSML｜｜ calls>\n<｜｜DSML｜｜ invoke name="bash">\n'
                        '<｜｜DSML｜｜ parameter name="command" string="true">' + command +
                        '</｜｜DSML｜｜ parameter>\n</｜｜DSML｜｜ invoke>\n</｜｜DSML｜｜ calls>')
            else:
                assert "Exit: 0" in request["messages"][-1]["content"]
                text = "fixture-answer"
            usage.append({"total_tokens": 1})
            return {"text": text}

        task = {**baseline, "/app/input.xlsx": b"fixture", "/work/task.json": sandbox.encode(
            {"domain": "spreadsheetbench", "instruction": "offline fixture"})}
        with patch.object(sandbox, "completion", solve):
            result, usage, _ = sandbox.run_worker(
                sandbox.SPREADSHEET_IMAGE, "task_v2", task, timeout=60, collect=lambda _: None)
            assert result["final"] == "fixture-answer" and len(usage) == 2
    print("PASS: isolated M0, Meta proposal, invoked helper, T0, forbidden edits, OfficeQA and task isolation")


if __name__ == "__main__":
    main()
