"""Run the actual driver with deterministic mutations and per-case scores."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from integrations.office import benchmarks as b, experiment as e


class TestGreedy(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.opts = SimpleNamespace(max_generation=6, seed=42, eval_workers=1, parent_selection="greedy")
        self.cases = {name: [b.Case(str(i), self.root, name, "image", 1) for i in range(4)]
                      for name in ("train", "gate", "sealed")}
        self.parents = []
        self.interrupt = False
        initial = {"/work/repo/" + f: b"# 0" for f in ("meta_agent.py", "task_agent.py", "agent/llm.py")}
        for mock in (patch.object(e, "base_sources", return_value=initial),
                     patch.object(e, "run_worker", self.worker),
                     patch.object(b, "score_case", self.score)):
            mock.start()
            self.addCleanup(mock.stop)

    def worker(self, image, mode, files, **kwargs):
        if mode == "validate":
            return
        self.assertEqual(mode, "meta")
        self.assertFalse(any("_eval_val" in path or "_eval_test" in path for path in files))
        self.assertFalse(any(b'candidate_score' in v for v in files.values()))
        node = self.opts.max_generation - kwargs["iterations"]
        repo = {k: v for k, v in files.items() if k.startswith("/work/repo/")}
        self.parents.append((node, repo["/work/repo/task_agent.py"], repo["/work/repo/meta_agent.py"]))
        if node == 4:
            raise e.CandidateError("broken candidate")
        repo["/work/repo/task_agent.py"] = f"# {node}".encode()
        if node != 5:
            repo["/work/repo/meta_agent.py"] = f"# {node}".encode()
        return None, [], repo

    def score(self, case, sources, folder, identity):
        n = int(sources["/work/repo/task_agent.py"].split()[-1])
        if case.domain == "gate" and n == 5 and self.interrupt:
            raise b.InfrastructureError("interrupted")
        passed = [1, 2, 1, 2, 0, 3, 1][n]
        if case.domain != "gate":
            passed = 4 - passed
        return dict(id=case.key, score=int(int(case.key) < passed), candidate_error=None)

    def test_resume_after_rejections(self):
        self.interrupt = True
        with self.assertRaises(b.InfrastructureError):
            e.run_locked(self.opts, self.root, self.cases)
        self.interrupt = False
        (self.root / "lineage.json").write_text("{}")
        self.assertEqual(e.run_locked(self.opts, self.root, self.cases), 5)
        self.assertEqual(self.parents, [(1, b"# 0", b"# 0"),
                                       *[(i, b"# 1", b"# 1") for i in range(2, 6)],
                                       (6, b"# 5", b"# 1")])
        lineage = json.loads((self.root / "lineage.json").read_bytes())
        self.assertEqual(lineage, dict(lineage=["initial", 1, 5], incumbent=5,
                                       lineage_depth=2, meta_revision_count=1))
        history = (self.root / "greedy_history.jsonl").read_bytes()
        self.assertEqual([json.loads(s)["reason"] for s in history.splitlines()],
                         ["initial", "improved", "regressed", "tie", "invalid", "improved", "regressed"])
        self.assertEqual(e.resolve_snapshot("best", self.root), self.root / "gen_5/snapshot")
        self.assertEqual(len(e.load_archive_data(self.root / "archive.jsonl")["archive"]), 7)
        fresh = self.root / "fresh"
        fresh.mkdir()
        e.run_locked(self.opts, fresh, self.cases)
        self.assertEqual(history, (fresh / "greedy_history.jsonl").read_bytes())
        self.opts.parent_selection = "best"
        with self.assertRaisesRegex(ValueError, "configuration"):
            e.run_locked(self.opts, self.root, self.cases)

    def test_import_only_ancestors_and_continue(self):
        e.run_locked(self.opts, self.root, self.cases)
        source = self.root / "gen_5"
        original = (source / "metadata.json").read_bytes()
        dest = self.root / "branch"
        dest.mkdir()
        self.opts.greedy_from = str(source)
        self.opts.max_generation = 5
        self.parents.clear()
        self.assertEqual(e.run_locked(self.opts, dest, self.cases), 3)
        self.assertEqual(self.parents, [(4, b"# 5", b"# 1"), (5, b"# 5", b"# 1")])
        self.assertEqual(e.resolve_snapshot("initial", dest), dest / "gen_1/snapshot")
        self.assertEqual(json.loads((dest / "gen_3/metadata.json").read_bytes())["source_genid"], 5)
        self.assertEqual(json.loads((dest / "lineage.json").read_bytes())["lineage"], [1, 2, 3])
        self.assertFalse((dest / "gen_2/spreadsheetbench_eval_test").exists())
        self.assertEqual(e.run_locked(self.opts, dest, self.cases), 3)
        self.assertEqual(len(self.parents), 2)
        self.assertEqual((source / "metadata.json").read_bytes(), original)
        self.opts.greedy_from = str(self.root / "gen_6")
        invalid = self.root / "bad"
        invalid.mkdir()
        with self.assertRaisesRegex(ValueError, "strictly improve"):
            e.run_locked(self.opts, invalid, self.cases)
        self.assertFalse((invalid / "archive.jsonl").exists())

    def test_tree_uses_original_selection(self):
        self.opts.parent_selection = "score_child_prop"
        self.opts.max_generation = 2
        with patch.object(e, "select_parent", wraps=e.select_parent) as select:
            e.run_locked(self.opts, self.root, self.cases)
        self.assertEqual([x.kwargs["method"] for x in select.call_args_list],
                         ["score_child_prop", "score_child_prop", "best"])
        self.assertFalse((self.root / "lineage.json").exists())

    def test_incomplete_gate(self):
        with self.assertRaisesRegex(ValueError, "incomplete Gate"):
            e.GreedyChain(4).consider(dict(current_genid="initial", parent_genid=None,
                                          valid_proposal=True, changed=[]), dict(total=3, passed=2))


if __name__ == "__main__":
    unittest.main()
