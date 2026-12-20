"""Run an upstream AgentSystem inside an offline container."""

import json
import os
import re
import subprocess
import sys
from pathlib import Path

REPO = Path("/work/repo")
RESULT = Path("/work/result.json")
MODEL = "openai/" + os.environ.get("HYPERAGENTS_WORKER_MODEL", "deepseek-v4.1-flash")
protocol = sys.stdout
protocol_input = sys.stdin
BOUNDED = {"meta_propose", "meta_adapt", "meta_transfer", "task_v2", "meta_tree"}
MAX_TURN = 24000
MAX_HISTORY = 180000
truncations = []


def install_dsml_compat(tools, *, tree=False):
    """Normalize DeepSeek's doubled delimiters only while parsing, retaining the raw trace."""
    parse = tools.deepseek_tool_uses
    retry = tools.should_retry_tool_use
    marker = re.compile(r"(<\/?)[｜|]{1,2}DSML[｜|]{1,2}(?=\s*(?:invoke|parameter)\b)")

    def normalize(response):
        return marker.sub(r"\1｜DSML｜", response)

    def parse_dsml(response):
        return parse(normalize(response))

    def retry_incomplete(response, tool_uses=None):
        # Tencent sometimes emits a calls block with parameters but no invoke.
        # Let the existing bounded retry loop request JSON. Never guess a tool.
        if tree and not tool_uses and re.match(r"\s*<[｜|]{1,2}DSML[｜|]{1,2}\s*(?:calls|parameter)\b", response):
            return True
        return retry(normalize(response), tool_uses)

    tools.deepseek_tool_uses = parse_dsml
    tools.should_retry_tool_use = retry_incomplete


def bounded_history(messages, events):
    """Keep the first instruction and the most recent complete tool exchanges."""
    clipped = []
    for index, message in enumerate(messages):
        text = message["content"]
        if len(text) > MAX_TURN:
            events.append({"index": index, "from_char": MAX_TURN, "original_chars": len(text)})
            text = text[:MAX_TURN] + "\n[truncated; inspect smaller ranges]"
        clipped.append({"role": message["role"], "content": text})
    size = sum(len(m["content"]) for m in clipped)
    offset = 1
    while size > MAX_HISTORY or len(clipped) - offset > 250:
        end = min(offset + 2, len(clipped) - 1)
        size -= sum(len(m["content"]) for m in clipped[offset:end])
        offset = end
    if offset > 1:
        events.append({"dropped_messages": [1, offset]})
        return clipped[:1] + clipped[offset:]
    return clipped


def complete(msg, model=MODEL, temperature=0.0, max_tokens=16384, msg_history=None, **kwargs):
    history = [dict(message) for message in msg_history or []]
    history.append({"role": "user", "text": msg})
    messages = [
        {"role": item["role"], "content": item.get("text", item.get("content", ""))}
        for item in history
    ]
    if sys.argv[1] in BOUNDED:
        before = len(truncations)
        messages = bounded_history(messages, truncations)
        for item in truncations[before:]:
            item["turn"] = len(history)
    protocol.write("MODEL " + json.dumps({"messages": messages, "max_tokens": max_tokens,
                                          "temperature": temperature}, ensure_ascii=False) + "\n")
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
    sys.stdout = sys.stderr
    mode = sys.argv[1]
    sys.path.insert(0, str(REPO))
    if mode in ("adapt", "transfer", "meta_adapt", "meta_transfer"):
        sys.path.insert(0, "/work/meta")

    # Use the original module constants and interfaces. The transport is supplied
    # by the launcher, which holds the actual model credentials.
    import agent.llm as llm
    llm.get_response_from_llm = complete

    from agent import llm_withtools
    if mode in BOUNDED and hasattr(llm_withtools, "deepseek_tool_uses") and hasattr(llm_withtools, "should_retry_tool_use"):
        install_dsml_compat(llm_withtools, tree=mode == "meta_tree")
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
    if mode in ("meta", "adapt", "transfer", "meta_propose", "meta_adapt", "meta_transfer", "meta_tree"):
        os.chdir(REPO)
        initialize_repo()
        executed = {}

        def trace(frame, event, arg):
            filename = frame.f_code.co_filename
            if not filename.startswith(("/work/meta/meta_agent.py", "/work/meta/meta_utils/")):
                return None
            if event == "line":
                executed.setdefault(filename.removeprefix("/work/meta/"), set()).add(frame.f_lineno)
            return trace

        if mode == "meta_adapt":
            sys.settrace(trace)
        from meta_agent import MetaAgent
        agent = MetaAgent(model=MODEL, chat_history_file="/work/trace.txt")
        agent.forward(str(REPO), "/work/evidence", int(sys.argv[2]))
        result = {"completed": True}
        if mode == "meta_adapt":
            sys.settrace(None)
            result["executed"] = {k: sorted(v) for k, v in executed.items()}
    elif mode in ("validate", "validate_v2"):
        from meta_agent import MetaAgent
        from task_agent import TaskAgent
        from agent.base_agent import AgentSystem
        assert issubclass(MetaAgent, AgentSystem) and issubclass(TaskAgent, AgentSystem)
        if mode == "validate_v2":
            import inspect
            inspect.signature(MetaAgent.forward).bind(None, "/work/repo", "/work/evidence", 0)
            inspect.signature(TaskAgent.forward).bind(None, {})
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
    if mode in BOUNDED:
        result["truncations"] = truncations
    RESULT.write_text(json.dumps(result, ensure_ascii=False, default=str))


if __name__ == "__main__":
    main()
