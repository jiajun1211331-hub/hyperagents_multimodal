"""End-to-end driver tests with in-memory model and verifier substitutes, no Docker or API."""

from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from integrations.office import (
    benchmarks, experiment, meta_checkpoint, meta_greedy, meta_mutation, recover_m0, sandbox, transfer, verified400_v2,
)
from integrations.office.meta_checkpoint import read
from integrations.office.sandbox import CandidateError, InfrastructureError, encode
from integrations.office.worker import bounded_history, install_dsml_compat

META = "/work/repo/meta_agent.py"
TASK = "/work/repo/task_agent.py"


def version(data):
    marker = re.search(rb"fixture=(\d+)", data)
    return int(marker[1]) if marker else 0


class TestEditBudget(unittest.TestCase):
    def test_truncated_history_cannot_reset_editor_budget(self):
        for mode in ("meta_adapt", "meta_propose", "meta_transfer"):
            for completed in (0, 1, 20, 39, 40):
                last = dict(role="user", content="tool output")
                request = dict(messages=[last], temperature=1)
                sandbox.prepare_phase_request(request, mode, completed)
                self.assertEqual(request["temperature"], 0)
                self.assertEqual(last["content"], "tool output")
                self.assertEqual(request["messages"][0]["content"], sandbox.OFFLINE + sandbox.PHASES[mode])
                self.assertTrue(request["messages"][-1]["content"].endswith(
                    sandbox.EDIT_BUDGET.format(remaining=40-completed)))
        solve = dict(messages=[dict(role="user", content="task")])
        sandbox.prepare_phase_request(solve, "task_v2", 39)
        self.assertEqual(solve["messages"], [
            dict(role="system", content=sandbox.OFFLINE + "Solve only the current task using the provided inputs."),
            dict(role="user", content="task"),
        ])

    def test_last_tool_slot_matches_upstream_agent(self):
        from agent import llm_withtools as tools

        notices, calls = [], []

        def simulate(msg, **kwargs):
            request = dict(messages=[dict(role="user", content=msg)])
            sandbox.prepare_phase_request(request, "meta_adapt", len(notices))
            text = request["messages"][-1]["content"]
            notices.append(text)
            if text.endswith(sandbox.EDIT_BUDGET.format(remaining=0)):
                return "done", [], {}
            command = "edit" if text.endswith(sandbox.EDIT_BUDGET.format(remaining=1)) else "inspect"
            tool = {"tool_name": "bash", "tool_input": {"command": command}}
            return "<json>" + json.dumps(tool) + "</json>", [], {}

        fixture = [dict(info={"name": "bash"}, function=lambda command: calls.append(command))]
        with patch.object(tools, "load_tools", return_value=fixture), \
                patch.object(tools, "get_response_from_llm", simulate):
            tools.chat_with_agent("fixture", logging=lambda _: None, tools_available="all")
        self.assertEqual(len(notices), sandbox.MAX_CALLS)
        self.assertEqual(calls, ["inspect"] * 39 + ["edit"])


class TestPinnedRoute(unittest.TestCase):
    def test_single_retry_layer_and_deadline(self):
        with patch.object(sandbox, "PROVIDER", "aliyun"):
            self.assertEqual(sandbox.transport_options(600), dict(timeout=100, num_retries=2))
        with patch.object(sandbox, "PROVIDER", "tencent"):
            for seconds, attempts in ((1200, 3), (500, 3), (350, 2), (240, 1), (15, 1)):
                opts = sandbox.transport_options(seconds)
                self.assertNotIn("num_retries", opts)
                self.assertEqual(opts["max_retries"] + 1, attempts)
                self.assertLessEqual(opts["timeout"] * attempts, min(seconds, 495))
            with self.assertRaises(CandidateError):
                sandbox.transport_options(0)
            request = {"messages": [{"role": "user", "content": "fixture"}], "_host_deadline": 25}
            def fail(**kwargs):
                self.assertEqual(kwargs["timeout"], 15)
                self.assertEqual(kwargs["max_retries"], 0)
                raise TimeoutError()
            with patch.dict(sys.modules, {"litellm": SimpleNamespace(completion=fail)}), \
                    patch.object(sandbox, "read_token", return_value="fixture"):
                with patch.object(sandbox.time, "monotonic", side_effect=[10, 20]), \
                        self.assertRaises(InfrastructureError):
                    sandbox.completion(request, [])
                with patch.object(sandbox.time, "monotonic", side_effect=[10, 25]), \
                        self.assertRaisesRegex(CandidateError, "candidate timed out"):
                    sandbox.completion(request, [])

    def test_dsml_delimiters_and_retry(self):
        from agent import llm_withtools as tools

        with patch.object(tools, "deepseek_tool_uses", tools.deepseek_tool_uses), \
                patch.object(tools, "should_retry_tool_use", tools.should_retry_tool_use):
            install_dsml_compat(tools)
            expected = [{"tool_name": "bash", "tool_input": {"command": "echo 1\necho 2"}}]
            for bar in ("｜", "｜｜", "|", "||"):
                tag = f"{bar}DSML{bar}"
                text = (f'<{tag} calls>\n<{tag} invoke name="bash">\n'
                        f'<{tag} parameter name="command" string="true">echo 1\necho 2'
                        f'</{tag} parameter>\n</{tag} invoke>\n</{tag} calls>')
                self.assertEqual(tools.check_for_tool_uses(text), expected)
                self.assertFalse(tools.should_retry_tool_use(text, expected))
                partial = text.split(f"</{tag} invoke>")[0]
                self.assertIsNone(tools.check_for_tool_uses(partial))
                self.assertTrue(tools.should_retry_tool_use(partial))
            self.assertEqual(tools.check_for_tool_uses("<json>" + json.dumps(expected[0]) + "</json>"), expected)
            self.assertFalse(tools.should_retry_tool_use('Done.'))

    def test_route_and_credential_isolation(self):
        self.assertEqual(sandbox.model_route("tencent"), (
            "deepseek-v4.1-flash-1017", "https://tokenhub.tencentmaas.com/plan/v3"))
        self.assertEqual(sandbox.model_route("aliyun")[0], "deepseek-v4.1-flash")
        with self.assertRaises(ValueError):
            sandbox.model_route("auto")
        with TemporaryDirectory() as directory, patch.dict(os.environ, {"HYPERAGENTS_API_KEY": "other"}, clear=True):
            key = Path(directory) / "credential"
            key.write_text("sk-tp-fixture\n")
            key.chmod(0o600)
            with patch.object(sandbox, "PROVIDER", "tencent"):
                with self.assertRaises(InfrastructureError):
                    sandbox.read_token()
                os.environ["HYPERAGENTS_TENCENT_CREDENTIAL_FILE"] = str(key)
                self.assertEqual(sandbox.read_token(), "sk-tp-fixture")
                key.chmod(0o644)
                with self.assertRaises(InfrastructureError):
                    sandbox.read_token()
            with patch.object(sandbox, "PROVIDER", "aliyun"):
                self.assertEqual(sandbox.read_token(), "other")


class TestMetaGreedy(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.run = self.root / "run"
        self.run.mkdir()
        self.initial = experiment.base_sources()
        self.cases = {}
        for role, size in (("train", 50), ("gate", 25), ("sealed", 25)):
            self.cases[role] = []
            for n in range(size):
                key = f"{role}-{n}"
                path = self.root / key
                (path / "environment").mkdir(parents=True)
                (path / "tests").mkdir()
                (path / "environment/input.xlsx").write_text(key)
                (path / "instruction.md").write_text(key)
                (path / "tests/private").write_text("HIDDEN-GRADER")
                self.cases[role].append(benchmarks.Case(key, path, "spreadsheetbench", "image", 10))
        self.opts = SimpleNamespace(seed=0, max_generation=20, eval_workers=8)
        self.parents = []
        self.versions = []
        self.evidence = set()
        self.answers = []
        self.fail_grader = True
        self.fail_validation = True
        for p in (patch.object(meta_greedy, "image_id", return_value="offline"),
                  patch.object(meta_mutation, "run_worker", self.worker),
                  patch.object(meta_checkpoint, "run_worker", self.worker),
                  patch.object(transfer, "run_worker", self.worker),
                  patch.object(benchmarks, "run_worker", self.worker),
                  patch.object(benchmarks, "run_verifier", self.grader)):
            p.start()
            self.addCleanup(p.stop)

    def worker(self, image, mode, files, **kwargs):
        if mode == "validate_v2":
            if self.fail_validation and version(files[TASK]) == 1:
                self.fail_validation = False
                raise InfrastructureError("validation interrupted")
            return
        if mode == "task_v2":
            key = files["/app/input.xlsx"].decode()
            node = version(files[TASK]) if files[TASK] != self.initial[TASK] else -1
            self.assertEqual(set(files) - self.initial.keys(), {"/work/task.json", "/app/input.xlsx"})
            self.assertEqual(files[META], self.initial[META])
            if key.startswith("sealed-"):
                self.assertTrue((self.run / "best.json").exists())
            self.answers.append((node, key))
            return dict(final=key), [], {"output.xlsx": encode([node, key]), "trace.txt": key.encode()}
        self.assertEqual(files[TASK], self.initial[TASK])
        ev = {k: v for k, v in files.items() if k.startswith("/work/evidence/")}
        for text in (b"gate-", b"sealed-", b"HIDDEN-GRADER", b"candidate_score", b"overall_accuracy"):
            self.assertNotIn(text, b"".join(ev.values()))
        child = {k: v for k, v in files.items() if k.startswith("/work/repo/")}
        result = dict(last_response="offline diagnosis, change and effect")
        if mode == "meta_propose":
            n = self.opts.max_generation - kwargs["iterations"]
            self.parents.append(version(child[META]))
            self.assertEqual(len(json.loads(ev["/work/evidence/index.json"])["attempts"]), n)
            if n >= 12:
                raise CandidateError("failed to execute")
            if n == 10:
                child[TASK] += b"\n# unauthorized"
            elif n == 11:
                child["/work/repo/meta_utils/dead.py"] = b"def unused(): return True\n"
            elif n != 4:
                tag = 2 if n == 9 else n
                child[META] = self.initial[META].replace(b"Modify any part", f"fixture={tag}".encode())
        else:
            self.assertEqual(mode, "meta_adapt")
            self.assertEqual(kwargs["iterations"], 0)
            self.assertEqual(child, self.initial)
            self.assertEqual(len(json.loads(ev["/work/evidence/index.json"])), 50)
            self.evidence.add(experiment.source_fingerprint(ev))
            frozen = files["/work/meta/meta_agent.py"]
            n = version(frozen)
            self.versions.append(n)
            lines = [i for i, line in enumerate(frozen.splitlines(), 1) if b"instruction =" in line]
            result["executed"] = {"meta_agent.py": [] if n == 8 else lines}
            if n != 6:
                child[TASK] += f"\nfixture={5 if n == 7 else n}\n".encode()
        return result, [{"total_tokens": 1}], child

    def grader(self, image, files):
        node, key = json.loads(files["/logs/artifacts/output.xlsx"])
        role, item = key.split("-")
        if node == 2 and key == "gate-1" and self.fail_grader:
            self.fail_grader = False
            raise InfrastructureError("verifier interrupted")
        passed = {0: 10, 1: 11, 2: 11, 3: 9, 5: 15}.get(node, 0) if role == "gate" else 7
        return int(int(item) < passed)

    def drive(self):
        return meta_greedy.run_meta_greedy(self.opts, self.run, self.cases)

    def test_all_attempts_interruptions_cache_and_transfer(self):
        with self.assertRaisesRegex(InfrastructureError, "validation interrupted"):
            self.drive()
        self.assertTrue((self.run / "gen_1/adaptation.json").exists())
        with self.assertRaisesRegex(InfrastructureError, "verifier interrupted"):
            self.drive()
        self.assertFalse((self.run / "best.json").exists())
        config = (self.run / "experiment.json").read_bytes()
        self.opts.eval_workers = 4
        self.assertEqual(self.drive(), 5)
        self.assertEqual((self.run / "experiment.json").read_bytes(), config)
        self.assertEqual(read(self.run / "worker-limit.json")["effective"], 4)
        self.opts.eval_workers = 8
        self.assertEqual(self.drive(), 5)
        self.assertEqual(read(self.run / "worker-limit.json")["history"], [8, 4, 8])
        self.assertEqual((self.run / "experiment.json").read_bytes(), config)
        self.opts.eval_workers = 4
        self.assertEqual(self.parents, [0, 1, 1, 1, 1] + [5] * 15)
        self.assertEqual(self.versions, [0, 1, 2, 3, 5, 6, 7, 8, 5])
        self.assertEqual(len(self.evidence), 1)
        self.assertEqual(len(self.answers), 50 + 5 * 75 + 50)
        self.assertEqual(len(set(self.answers)), len(self.answers))
        self.assertEqual(Counter(n for n, k in self.answers if k.startswith("sealed-")), {0: 25, 5: 25})
        lineage = read(self.run / "lineage.json")
        self.assertEqual(lineage["lineage"], ["initial", 1, 5])
        self.assertEqual(lineage["meta_revision_count"], 2)
        history = [json.loads(line) for line in (self.run / "greedy_history.jsonl").read_bytes().splitlines()]
        self.assertEqual([x["reason"] for x in history], [
            "initial", "improved", "tie", "regressed", "invalid", "improved", "invalid", "tie",
        ] + ["invalid"] * 13)
        with patch.object(benchmarks, "run_worker", side_effect=AssertionError("repeat inference")):
            self.assertEqual(self.drive(), 5)
        self.assertEqual(len(self.parents), 20)
        self.assertEqual(len(self.versions), 9)
        for ref in ("best", "depth_2", "gen_5"):
            self.assertEqual(experiment.resolve_snapshot(ref, self.run), self.run / "gen_5/snapshot")
        self.assertEqual(experiment.resolve_snapshot("depth_0", self.run, task=True),
                         self.run / "gen_initial/adapted")
        for ref in ("gen_4", "depth_3", str(self.root)):
            with self.assertRaises(ValueError):
                experiment.resolve_snapshot(ref, self.run)
        query = self.cases["train"][:1]
        opts = SimpleNamespace(run=self.run, output=self.root / "transfer", tasks=self.root,
                               repeats=1, workers=8, rounds=5, arm="C", meta="depth_1")
        opts.output.mkdir()
        with patch.object(transfer, "partition", return_value=(self.cases["train"][:5], query)), \
                patch.object(transfer, "adapt", return_value=self.initial) as adapt, \
                patch.object(transfer, "evaluate", return_value={"overall_accuracy": 0}):
            transfer.run(opts)
            args = adapt.call_args.args
            self.assertEqual(args[0], self.initial)
            self.assertEqual(version(args[1][META]), 1)
            self.assertEqual(args[-1], 5)
        self.opts.seed = 42
        with self.assertRaisesRegex(ValueError, "checkpoint mismatch"):
            self.drive()
        self.opts.seed = 0
        (self.run / "gen_5/snapshot/meta_agent.py").write_text("# tampered")
        with self.assertRaisesRegex(ValueError, "snapshot changed"):
            experiment.resolve_snapshot("best", self.run)

    def test_automatic_reduction_reuses_partial_results_and_keeps_timeouts(self):
        self.opts.office_auto_reduce_workers = True
        key = meta_greedy.experiment_key(self.opts, self.run, self.cases, self.initial)
        interrupted = False

        def flaky(image, mode, files, **kwargs):
            nonlocal interrupted
            if not interrupted and files["/app/input.xlsx"] == b"train-17":
                interrupted = True
                raise InfrastructureError("model request failed (RateLimitError, 429)")
            return self.worker(image, mode, files, **kwargs)

        def score(role):
            return meta_greedy.measure_stage(self.opts, self.run, key, self.cases, self.initial, role)

        with patch.object(benchmarks, "run_worker", flaky):
            self.assertEqual(score("train")["total"], 50)
        self.assertEqual(self.opts.eval_workers, 4)
        self.assertEqual(len(self.answers), 50)
        self.assertEqual(len(set(self.answers)), 50)
        self.opts.eval_workers = 8
        meta_greedy.experiment_key(self.opts, self.run, self.cases, self.initial)
        with patch.object(meta_greedy, "measure", side_effect=InfrastructureError("verifier failed")):
            with self.assertRaisesRegex(InfrastructureError, "verifier"):
                score("gate")
        self.assertEqual(self.opts.eval_workers, 8)
        with patch.object(benchmarks, "run_worker", side_effect=CandidateError("candidate timed out")):
            self.assertEqual(score("gate")["candidate_errors"], 25)
        self.assertEqual(self.opts.eval_workers, 4)
        self.assertEqual(read(self.run / "worker-limit.json")["history"], [8, 4, 8, 4])

    def test_recover_m0_keeps_all_evidence_and_all_twenty_attempts(self):
        self.opts.eval_workers = 4
        with patch.object(meta_greedy, "adapt_initial", side_effect=CandidateError("out-of-scope")):
            with self.assertRaisesRegex(RuntimeError, "M0 failed"):
                self.drive()
        original = read(self.run / "experiment.json")
        old_e0 = (self.run / "e0.json").read_bytes()
        self.assertEqual(len(self.answers), 50)
        with self.assertRaisesRegex(ValueError, "incompatible"):
            recover_m0.recover(self.run, self.cases)
        self.assertTrue((self.run / "gen_initial/baseline_error.json").is_file())
        old = {k: original[k] for k in recover_m0.PREVIOUS}
        with patch.dict(recover_m0.PREVIOUS, old):
            backup = recover_m0.recover(self.run, self.cases)
            self.assertTrue((backup / "gen_initial/baseline_error.json").is_file())
            self.assertFalse((self.run / "gen_initial").exists())
            self.assertEqual(old_e0, (self.run / "e0.json").read_bytes())
            with self.assertRaisesRegex(ValueError, "unselected"):
                recover_m0.recover(self.run, self.cases)
            self.opts.eval_workers = 8
            artifact = next(self.run.glob("evaluations/*/train/tasks/*/trace.txt"))
            saved = artifact.read_bytes()
            artifact.write_bytes(b"broken")
            with self.assertRaisesRegex(ValueError, "changed T0 artifact"):
                self.drive()
            artifact.write_bytes(saved)
            self.assertEqual(len(self.answers), 50)
            self.assertFalse(self.versions)
            with patch.object(meta_greedy, "propose", side_effect=CandidateError("invalid")):
                self.assertEqual(self.drive(), "initial")
            self.assertEqual(len(read(self.run / "complete.json")["archive"]), 21)
            self.opts.eval_workers = 4
            self.assertEqual(self.drive(), "initial")
            self.assertEqual(read(self.run / "worker-limit.json")["history"], [4, 8, 4])
            self.assertEqual(len(self.answers), 50 + 75 + 25)
            self.assertEqual(self.versions, [0])
            self.assertEqual(self.evidence, {json.loads(old_e0)["evidence"]})

    def test_failed_baseline_stops_and_no_improvement_scores_once(self):
        self.opts.max_generation = 2
        with patch.object(meta_greedy, "adapt_initial", side_effect=CandidateError("empty")):
            with self.assertRaisesRegex(RuntimeError, "M0 failed"):
                self.drive()
        self.assertFalse((self.run / "gen_1").exists())
        self.run = self.root / "fresh"
        self.run.mkdir()
        self.answers.clear()
        with patch.object(meta_greedy, "propose", side_effect=CandidateError("empty")):
            self.assertEqual(self.drive(), "initial")
        self.assertEqual(len(self.answers), 50 + 75 + 25)
        self.assertEqual(read(self.run / "best.json")["lineage"], ["initial"])
        (self.run / "evaluations" / verified400_v2.BASE_SHA / "train/tasks/train-0/trace.txt").write_text("edit")
        with self.assertRaisesRegex(ValueError, "E0 changed"):
            self.drive()


class TestBoundaries(unittest.TestCase):
    def test_package_controls_and_immutable_selection(self):
        v2 = verified400_v2
        self.assertEqual(v2.sha(v2.SELECTION), v2.SELECTION_SHA)
        ids = read(v2.SELECTION)
        self.assertEqual({k: len(v) for k, v in ids.items()}, {"train": 50, "gate": 25, "sealed": 25})
        self.assertEqual(len(set(sum(ids.values(), []))), 100)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = dict(ids=ids, files={k: {} for k in sum(ids.values(), [])})
            package = hashlib.sha256(encode(manifest)).hexdigest()
            scores = {k: dict(golden=1, input=0) for k in manifest["files"]}
            for key in ("341-40", "39903"):
                scores[key]["golden"] = 0
            for key in ("13-1", "73-45"):
                scores[key]["input"] = 1
            path = root / "validation.json"
            (root / "manifest.json").write_bytes(encode(manifest))
            audit = dict(package=package, ids=ids, scores=scores)
            path.write_bytes(encode(audit))
            with patch.object(v2, "PACKAGE_SHA", package), patch.object(v2, "spreadsheet_cases", return_value=ids), \
                    patch.object(v2, "package_manifest", return_value=manifest):
                self.assertEqual(v2.verified_cases(v2.SELECTION, root / "tasks"), ids)
                scores["73-45"]["input"] = 0
                path.write_bytes(encode(audit))
                with self.assertRaisesRegex(ValueError, "73-45"):
                    v2.verified_cases(v2.SELECTION, root / "tasks")
                (root / "manifest.json").write_text("{}")
                with self.assertRaisesRegex(ValueError, "fingerprint"):
                    v2.verified_cases(v2.SELECTION, root / "tasks")

    def test_entry_point_dispatches_only_the_opt_in_mode(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            opts = SimpleNamespace(domains=["spreadsheetbench"], max_generation=20, eval_workers=8, seed=0,
                                   skip_staged_eval=True, optimize_option="only_agent", resume_from=None,
                                   office_smoke=None, office_selection=str(verified400_v2.SELECTION),
                                   run_id="test", output_dir_parent=tmp, office_prepared=str(root / "tasks"),
                                   parent_selection="meta_greedy", eval_test=False, meta_patch_files=[],
                                   edit_select_parent=False, run_baseline=None)
            with patch.object(verified400_v2, "verified_cases", return_value={}) as check, \
                    patch.object(meta_greedy, "run_meta_greedy", return_value=7) as driver, \
                    patch.object(experiment, "run_locked", side_effect=AssertionError("legacy branch")):
                self.assertEqual(experiment.evolve(opts), 7)
                check.assert_called_once_with(verified400_v2.SELECTION, root / "tasks")
                driver.assert_called_once_with(opts, (root / "generate_test").resolve(), {})

    def test_options(self):
        opts = SimpleNamespace(domains=["spreadsheetbench"], max_generation=20, eval_workers=8, seed=0,
                               skip_staged_eval=True, optimize_option="only_agent", resume_from=None)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            verified400_v2.check_options(opts, root)
            verified400_v2.check_options(SimpleNamespace(**{**vars(opts), "eval_workers": 4}), root)
            for key, value in dict(greedy_from="/old", office_smoke=1, seed=2, eval_workers=2,
                                   max_generation=19, domains=["officeqa"], eval_samples=[1]).items():
                with self.subTest(key=key), self.assertRaises(ValueError):
                    verified400_v2.check_options(SimpleNamespace(**{**vars(opts), key: value}), root)
            path = root / "experiment.json"
            path.write_text("{}")
            with self.assertRaisesRegex(ValueError, "historical"):
                verified400_v2.check_options(opts, root)
            with self.assertRaisesRegex(ValueError, "selection"):
                verified400_v2.verified_cases(path, root)

    def test_helpers_duplicates_and_scope(self):
        base = experiment.base_sources()
        for code in (base[META] + b"\n# changed", b"'docstring'\n" + base[META]):
            with self.assertRaises(CandidateError):
                meta_mutation.check_edit(base, {**base, META: code}, meta_mutation.meta_path)
        helper = "/work/repo/meta_utils/a.py"
        changed = {**base, helper: b"def diagnose():\n    return 'check'\n"}
        digest, paths = meta_mutation.check_edit(base, changed, meta_mutation.meta_path)
        self.assertEqual(paths, ["meta_utils/a.py"])
        with self.assertRaises(CandidateError):
            meta_mutation.check_edit(base, changed, meta_mutation.meta_path, {digest})
        with self.assertRaises(CandidateError):
            meta_mutation.check_execution(base, changed, {"meta_utils/a.py": [1]})
        meta_mutation.check_execution(base, changed, {"meta_utils/a.py": [1, 2]})
        with self.assertRaises(CandidateError):
            meta_mutation.check_edit(base, changed, meta_mutation.task_path)
        with self.assertRaises(CandidateError):
            meta_mutation.check_edit(base, {**base, META: b"def bad("}, meta_mutation.meta_path)

    def test_context_keeps_instruction_and_latest(self):
        events = []
        history = [dict(role="user", content=f"{i}:" + "a" * 26000) for i in range(81)]
        clipped = bounded_history(history, events)
        self.assertLessEqual(sum(len(x["content"]) for x in clipped), 180000)
        self.assertTrue(clipped[0]["content"].startswith("0:"))
        self.assertTrue(clipped[-1]["content"].startswith("80:"))
        self.assertIn("dropped_messages", events[-1])


if __name__ == "__main__":
    unittest.main()
