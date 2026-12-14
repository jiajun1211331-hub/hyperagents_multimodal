"""Check archive compatibility without passing hidden evaluation data to Meta."""

import json
import tempfile
from pathlib import Path

from integrations.office.experiment import train_evidence


def test_train_evidence():
    with tempfile.TemporaryDirectory() as temp:
        run = Path(temp)
        for generation in ("initial", 1):
            folder = run / f"gen_{generation}"
            for split in ("spreadsheetbench_eval", "spreadsheetbench_eval_val", "spreadsheetbench_eval_test"):
                report = folder / split / "report.json"
                report.parent.mkdir(parents=True)
                report.write_text(json.dumps({"split": split, "overall_accuracy": 0.5}))
            (folder / "metadata.json").write_text(json.dumps({
                "current_genid": generation, "parent_genid": "initial", "valid_parent": True,
                "gate": "private gate score",
            }))
        files = train_evidence(run, ["initial", 1], 1)
        assert json.loads(files["/work/evidence/archive.jsonl"])["archive"] == ["initial", 1]
        for generation in ("initial", 1):
            prefix = f"/work/evidence/gen_{generation}"
            assert json.loads(files[f"{prefix}/metadata.json"]) == {
                "current_genid": generation, "parent_genid": "initial", "valid_parent": True,
            }
            assert json.loads(files[f"{prefix}/spreadsheetbench_eval/report.json"])["overall_accuracy"] == 0.5
        assert all("_eval_val/" not in path and "_eval_test/" not in path for path in files)
        assert all(b"private gate score" not in data for data in files.values())


if __name__ == "__main__":
    test_train_evidence()
    print("Train archive compatibility and hidden split checks passed.")
