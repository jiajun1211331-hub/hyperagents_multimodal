"""Docker regression. Run with python -m integrations.office.tests.test_inheritance."""

import json
from unittest.mock import patch

from integrations.office.experiment import base_sources, candidate_patch, validated_sources
from integrations.office.sandbox import SPREADSHEET_IMAGE, run_worker


def main():
    sources = base_sources()
    seen = []
    command = """
set -eu
test ! -e /var/run/docker.sock
test "$(wc -l </proc/net/route)" = 1
sed -i 's/Modify any part/[fixture-inherited] Modify any part/' meta_agent.py
"""
    tool = "<json>" + json.dumps({"tool_name": "bash", "tool_input": {"command": command}}) + "</json>"

    def model(request, usage):
        message = request["messages"][-1]["content"]
        seen.append(message)
        usage.append({"total_tokens": 1})
        return {"text": tool if len(seen) == 1 else "Done"}

    with patch("integrations.office.sandbox.completion", model):
        _, _, child = run_worker(
            SPREADSHEET_IMAGE, "meta", sources, timeout=45, collect=validated_sources, iterations=1
        )
        diff, changed = candidate_patch(sources, child)
        assert changed == ["meta_agent.py"] and b"fixture-inherited" in diff, changed
        run_worker(SPREADSHEET_IMAGE, "validate", child, timeout=45, collect=lambda _: None)
        run_worker(SPREADSHEET_IMAGE, "meta", child, timeout=45, collect=lambda _: None)
    assert "fixture-inherited" in seen[-1], seen[-1]
    print("Offline Docker, Meta mutation, validation and inherited Meta invocation passed.")


if __name__ == "__main__":
    main()
