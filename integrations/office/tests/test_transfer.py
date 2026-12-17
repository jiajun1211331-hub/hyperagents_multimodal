"""Run on the experiment host with the source run and task directory as arguments."""
import json
from pathlib import Path
from types import SimpleNamespace
import sys
import tempfile
from unittest.mock import patch

from integrations.office import transfer as t


def main(run, tasks):
    support, query = t.partition(tasks)
    assert [c.key for c in support] == ["UID0001", "UID0003", "UID0004", "UID0005", "UID0007"]
    assert len(query) == 128
    calls, rounds = [], []

    def evaluate(cases, task, output, workers, identity):
        assert workers == 4
        calls.append(len(cases))
        output.mkdir(parents=True, exist_ok=True)
        if len(cases) == 5:
            for case in cases:
                folder = output / "tasks" / case.key
                folder.mkdir(parents=True, exist_ok=True)
                (folder / "result.json").write_bytes(t.encode(dict(
                    id=case.key, score=0, final="test", candidate_error=None)))
        else:
            assert cases == query
            assert task["/work/repo/task_agent.py"].count(b"# fixture") == (5 if opts.arm == "C" else 0)
        result = dict(overall_accuracy=0, passed=0, total=len(cases), candidate_errors=0)
        (output / "report.json").write_bytes(t.encode(result))
        return result

    real_worker = t.run_worker

    def worker(image, mode, files, **kwargs):
        if mode == "transfer":
            rounds.append(kwargs["iterations"])
            assert not any(c.key in path for c in query for path in files)
            assert not any("answer.json" in path for path in files)
            assert b"Keep the code runnable" in files["/work/meta/meta_agent.py"]
        return real_worker(image, mode, files, **kwargs)

    def model(request, usage):
        if not usage:
            msg = request["messages"][-1]["content"]
            assert "Keep the code runnable" in msg and "Remaining improvement iterations" in msg
            cmd = ("set -eu; test ! -e /var/run/docker.sock; test $(wc -l </proc/net/route) = 1; "
                   "test -f /work/evidence/UID0007/result.json; echo '# fixture' >> task_agent.py")
            result = "<json>" + json.dumps({"tool_name": "bash", "tool_input": {"command": cmd}}) + "</json>"
        else:
            result = "Done"
        usage.append({"total_tokens": 1})
        return {"text": result}

    with tempfile.TemporaryDirectory() as root, patch.object(t, "evaluate", evaluate), \
            patch.object(t, "run_worker", worker), patch("integrations.office.sandbox.completion", model):
        for arm in ("A", "C"):
            opts = SimpleNamespace(arm=arm, run=run, tasks=tasks, output=Path(root) / arm,
                                   meta="gen_5", workers=4, rounds=5, repeats=1)
            opts.output.mkdir()
            t.run(opts)
        assert calls == [128] + [5] * 5 + [128]
        t.run(opts)
        assert rounds == [4, 3, 2, 1, 0] and calls[-2:] == [128, 128]
        print("PASS: split, direct A, frozen Gen 5, five cumulative edits, isolation, resume")


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
