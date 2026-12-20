"""Exercise joint archive selection, private validation, and interrupted evaluations."""

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from integrations.office import benchmarks, experiment, sandbox, tree_v2 as tree
from integrations.office.meta_checkpoint import read
from integrations.office.worker import install_dsml_compat


class TreeTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.run = self.root / "generate_trial"
        self.opts = SimpleNamespace(
            office_tree_v2=True, parent_selection="score_child_prop", max_generation=50, seed=0,
            eval_workers=8, office_auto_reduce_workers=True, skip_staged_eval=True, optimize_option="only_agent",
            run_id="trial", output_dir_parent=str(self.root), office_selection="fixture", office_prepared=self.root,
            office_tree_check=False,
            **dict.fromkeys("office_smoke eval_test eval_samples reset_meta_agent reset_task_agent greedy_from "
                            "copy_root_dir agent_archive_path resume_from meta_patch_files edit_select_parent run_baseline".split()))
        self.data = {}
        for role in ("train", "gate", "sealed"):
            path = self.root / role
            (path / "tests").mkdir(parents=True)
            (path / "environment").mkdir()
            (path / "instruction.md").write_text(role)
            (path / "environment/input.xlsx").write_text(role)
            self.data[role] = [benchmarks.Case(role, path, "spreadsheetbench", "fixture", 1)]
        mock = patch.object(tree, "verified_cases", return_value=self.data)
        mock.start()
        self.addCleanup(mock.stop)

    def test_fifty_attempts_joint_inheritance_empty_and_failed_parent(self):
        seen = []
        evaluated = []
        task, meta = "/work/repo/task_agent.py", "/work/repo/meta_agent.py"

        def mutate(image, mode, files, **kw):
            if mode == "validate_v2":
                return
            self.assertEqual(mode, "meta_tree")
            i = 50 - kw["iterations"]
            seen.append(i)
            repo = {k: v for k, v in files.items() if k.startswith("/work/repo/")}
            evidence = {k: v for k, v in files.items() if k.startswith("/work/evidence/")}
            self.assertFalse(any("_eval_val" in k or "test/" in k for k in evidence))
            self.assertNotIn(b'"id": "gate"', b"".join(evidence.values()))
            if i == 1:
                repo[task] += b"\nchild_task = 1\n"
                repo[meta] += b"\nchild_meta = 1\n"
                repo["/work/repo/agent/llm_withtools.py"] += b"\nshared = 1\n"
            elif i == 2:
                self.assertIn(b"child_task", repo[task])
                self.assertIn(b"child_meta", repo[meta])
                self.assertIn(b"shared = 1", repo["/work/repo/agent/llm_withtools.py"])
                raise sandbox.CandidateError("parent failed")
            return {}, [], repo

        def score(case, sources, folder, identity):
            self.assertNotEqual(case.key, "sealed")
            evaluated.append(case.key)
            return dict(id=case.key, score=int(b"child_task" not in sources[task]), candidate_error=None)

        # Choose the newest eligible parent, including a lower-scoring child.
        with patch.object(experiment, "run_worker", mutate), patch.object(benchmarks, "score_case", score), \
                patch("utils.gl_utils.random.choices", side_effect=lambda choices, weights: [choices[-1]]), \
                patch.object(tree, "select_parent", wraps=tree.select_parent) as pick:
            self.assertEqual(experiment.evolve(self.opts), "initial")
            self.assertEqual([c.kwargs["method"] for c in pick.call_args_list], ["score_child_prop"] * 50 + ["best"])
            self.assertEqual(experiment.evolve(self.opts), "initial")
        self.assertEqual(seen, list(range(1, 51)))
        self.assertEqual(evaluated, ["train", "gate"] * 2)
        self.assertFalse(read(self.run / "gen_1/metadata.json")["valid_parent"])
        self.assertEqual(read(self.run / "gen_3/metadata.json")["candidate_error"], "empty patch")
        self.assertTrue(read(self.run / "gen_3/metadata.json")["parent_agent_success"])
        self.assertTrue(read(self.run / "gen_initial/metadata.json")["valid_parent"])
        self.assertFalse(read(self.run / "complete.json")["test"])
        self.assertFalse(list(self.run.glob("gen_*/spreadsheetbench_eval_test")))

    def test_real_receipts_fallback_and_resume(self):
        calls = []
        def solve(image, mode, files, **kw):
            key = files["/app/input.xlsx"].decode()
            calls.append(key)
            self.assertEqual(mode, "task_v2")
            if len(calls) == 2:
                raise sandbox.InfrastructureError("model request failed (RateLimitError, 429)")
            return {"final": "ok"}, [], {"output.xlsx": b"answer"}

        self.opts.max_generation = 1
        with patch.object(benchmarks, "run_worker", solve), patch.object(benchmarks, "run_verifier", return_value=1), \
                patch.object(experiment, "run_worker", side_effect=sandbox.InfrastructureError("interrupted")):
            with self.assertRaisesRegex(sandbox.InfrastructureError, "interrupted"):
                experiment.evolve(self.opts)
            self.opts.eval_workers = 8
            with self.assertRaisesRegex(sandbox.InfrastructureError, "interrupted"):
                experiment.evolve(self.opts)
        self.assertEqual(self.opts.eval_workers, 4)
        self.assertEqual(calls, ["train", "gate", "gate"])
        self.assertEqual(read(self.run / "worker-limit.json")["history"], [8, 4])
        self.assertTrue((self.run / "gen_initial/spreadsheetbench_eval/tasks/train/answer.json").exists())

    def test_no_import_or_hidden_scoring(self):
        for option, value in (("greedy_from", "old"), ("office_smoke", 1), ("parent_selection", "greedy"),
                              ("eval_test", True), ("skip_staged_eval", False)):
            with self.subTest(option=option), self.assertRaises(ValueError):
                experiment.evolve(SimpleNamespace(**{**vars(self.opts), option: value}))

    def test_unrestricted_prompt(self):
        msg = "Modify any part of the codebase at `/work/repo`."
        request = {"messages": [dict(role="user", content=msg)]}
        sandbox.prepare_phase_request(request, "meta_tree", 0)
        self.assertEqual(request["messages"][-1]["content"], msg)
        self.assertNotIn("meta_tree", sandbox.EDITORS)
        self.assertIn("Remaining tool calls in this editing session: 40.", request["messages"][0]["content"])
        request = {"messages": [dict(role="user", content=msg)]}
        sandbox.prepare_phase_request(request, "meta_tree", 40)
        self.assertIn("Remaining tool calls in this editing session: 0.", request["messages"][0]["content"])

    def test_tree_missing_invocation_is_not_a_final_answer(self):
        from agent import llm_withtools as tools

        with patch.object(tools, "deepseek_tool_uses", tools.deepseek_tool_uses), \
                patch.object(tools, "should_retry_tool_use", tools.should_retry_tool_use):
            install_dsml_compat(tools, tree=True)
            for tag in ("｜DSML｜", "｜｜DSML｜｜"):
                text = (f'<{tag} calls>\n<{tag} parameter name="command" string="true">'
                        f'ls</{tag} parameter>\n</{tag} calls>')
                self.assertIsNone(tools.check_for_tool_uses(text))
                self.assertTrue(tools.should_retry_tool_use(text, None))
                self.assertFalse(tools.should_retry_tool_use(text, [{"tool_name": "bash"}]))
            self.assertFalse(tools.should_retry_tool_use("Finished."))

    def test_live_check_uses_no_real_validation(self):
        self.opts.office_tree_check = True
        with self.assertRaisesRegex(ValueError, "one proposal"):
            tree.tree_cases(self.opts, self.run)
        self.opts.max_generation = 1
        self.data["train"] *= 9
        cases = tree.tree_cases(self.opts, self.run)
        self.assertEqual(len(cases["train"]), 8)
        self.assertEqual([x.key for x in cases["gate"]], ["train"])
