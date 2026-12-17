"""Run an upstream AgentSystem inside an offline container."""

import json
import os
import subprocess
import sys
from pathlib import Path

REPO = Path("/work/repo")
RESULT = Path("/work/result.json")
MODEL = "openai/deepseek-v4.1-flash"
protocol = sys.stdout
protocol_input = sys.stdin
sys.stdout = sys.stderr


def complete(msg, model=MODEL, temperature=0.0, max_tokens=16384, msg_history=None, **kwargs):
    history = [dict(message) for message in msg_history or []]
    history.append({"role": "user", "text": msg})
    messages = [
        {"role": item["role"], "content": item.get("text", item.get("content", ""))}
        for item in history
    ]
    protocol.write("MODEL " + json.dumps({"messages": messages, "max_tokens": max_tokens,
                                          "temperature": temperature}) + "\n")
    protocol.flush()
    reply = json.loads(protocol_input.readline())
    if "text" not in reply:
        raise RuntimeError(reply.get("error", "model response missing"))
    history.append({"role": "assistant", "text": reply["text"]})
    return reply["text"], history, reply.get("usage", {})


def initialize_repo():
    subprocess.run(["git", "init", "-q", str(REPO)], check=True)
    subprocess.run(["git", "-C", str(REPO), "add", "--all"], check=True)
    subprocess.run(["git", "-C", str(REPO), "-c", "user.name=HyperAgents",
                    "-c", "user.email=1965484844@qq.com", "commit", "-qm", "Parent"], check=True)


def main():
    sys.path.insert(0, str(REPO))
    if sys.argv[1] in ("adapt", "transfer"):
        sys.path.insert(0, "/work/meta")

    # Use the original module constants and interfaces. The transport is supplied
    # by the launcher, which holds the actual model credentials.
    import agent.llm as llm
    llm.get_response_from_llm = complete

    from agent import llm_withtools
    llm_withtools.get_response_from_llm = complete
    original_chat = llm_withtools.chat_with_agent

    def offline_chat(msg, *args, **kwargs):
        if sys.argv[1] == "transfer":
            msg = (
                "Adapt only the worker in /work/repo for unseen OfficeQA Pro questions. "
                "The Meta Agent in /work/meta is frozen. Leave meta_agent.py unchanged. "
                "Use the support feedback in /work/evidence, without embedding example "
                "questions, identifiers or answers in code.\n\n" + msg
            )
        return original_chat(
            "Use only local tools and files. All network access is forbidden. "
            "Never fetch external data or benchmark answers.\n\n" + msg,
            *args, **kwargs,
        )

    llm_withtools.chat_with_agent = offline_chat
    if sys.argv[1] in ("meta", "adapt", "transfer"):
        from meta_agent import MetaAgent
        os.chdir(REPO)
        initialize_repo()
        agent = MetaAgent(model=MODEL, chat_history_file="/work/trace.txt")
        agent.forward(str(REPO), "/work/evidence", int(sys.argv[2]))
        result = {"completed": True}
    elif sys.argv[1] == "validate":
        from meta_agent import MetaAgent
        from task_agent import TaskAgent
        from agent.base_agent import AgentSystem
        assert issubclass(MetaAgent, AgentSystem) and issubclass(TaskAgent, AgentSystem)
        result = {"completed": True}
    else:
        from task_agent import TaskAgent
        os.chdir("/work")
        Path("/logs/artifacts").mkdir(parents=True, exist_ok=True)
        inputs = json.loads(Path("/work/task.json").read_text())
        agent = TaskAgent(model=MODEL, chat_history_file="/work/trace.txt")
        prediction, history = agent.forward(inputs)
        final = history[-1].get("text", history[-1].get("content", "")) if history else ""
        result = {"prediction": prediction, "final": final}
    RESULT.write_text(json.dumps(result, ensure_ascii=False, default=str))


if __name__ == "__main__":
    main()
