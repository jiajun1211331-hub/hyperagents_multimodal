"""Check A5 prompt isolation and resume using a synthetic, locally scored split."""

import csv
import hashlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from integrations.office import benchmarks as b, transfer as t


class FiveShotTest(unittest.TestCase):
    def test_direct_and_five_shot(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cases = []
            source = root / "data.csv"
            with source.open("w", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(("uid", "question", "answer", "source_docs"))
                for i in range(7):
                    key = f"item{i}"
                    folder = root / key
                    (folder / "tests").mkdir(parents=True)
                    (folder / "instruction.md").write_text(f"Question {i}?\nInstructions")
                    writer.writerow((key, f"Question {i}?", f"value,{i}", "hidden-source"))
                    cases.append(b.Case(key, folder, "officeqa_pro", t.OFFICEQA_IMAGE, 10))
            support = list(reversed(cases[:5]))
            query = cases[5:]
            manifest = dict(csv_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                            tasks=[dict(uid=c.key) for c in support + query])
            (root / "officeqa-manifest.json").write_bytes(t.encode(manifest))
            task = {"/work/repo/task_agent.py": b"unchanged"}
            opts = SimpleNamespace(tasks=root, run=root, workers=1, repeats=1, support_csv=source)
            with patch.object(t, "partition", return_value=(support, query)), \
                    patch.object(t, "read_snapshot", return_value=task), \
                    patch.object(t, "adapt", side_effect=AssertionError("unexpected adaptation")), \
                    patch.object(b, "run_worker", return_value=({"final": "test"}, [], {})) as worker, \
                    patch.object(b, "run_verifier", return_value=1):
                for arm in ("A", "A5"):
                    opts.arm, opts.output = arm, root / arm
                    opts.output.mkdir()
                    t.run(opts)
                    t.run(opts)
                    self.assertEqual(worker.call_count, 2)
                    cfg = json.loads((opts.output / "config.json").read_text())
                    self.assertFalse(cfg["meta_invoked"])
                    self.assertEqual(cfg["task"], t.source_fingerprint(task))
                    self.assertEqual("demonstrations" in cfg, arm == "A5")
                    for request, case in zip(worker.call_args_list, query):
                        files = request.args[2]
                        self.assertEqual(set(files), set(task) | {"/work/task.json"})
                        prompt = json.loads(files["/work/task.json"])["instruction"]
                        self.assertTrue(prompt.endswith((case.path / "instruction.md").read_text()))
                        self.assertNotIn("hidden-source", prompt)
                        if arm == "A5":
                            self.assertEqual(prompt.count("<FINAL_ANSWER>"), 5)
                            self.assertLess(prompt.index("value,4"), prompt.index("value,0"))
                            self.assertNotIn("value,5", prompt)
                            self.assertNotIn("value,6", prompt)
                        else:
                            self.assertNotIn("value,", prompt)
                    worker.reset_mock()
                with self.assertRaisesRegex(ValueError, "support split"):
                    t.five_shot_prefix(root, source, cases[1:6])
                source.write_text("changed")
                with self.assertRaisesRegex(ValueError, "CSV"):
                    t.run(opts)


if __name__ == "__main__":
    unittest.main()
