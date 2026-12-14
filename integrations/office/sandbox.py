"""Docker isolation and a bounded, host-side model transport."""

from contextlib import closing
import io
import json
import os
from pathlib import Path
import queue
import subprocess
import tarfile
from threading import Thread
import time

MODEL = "deepseek-v4.1-flash"
API_BASE = "https://token-plan.cn-beijing.maas.aliyuncs.com/compatible-mode/v1"
WORKER = Path(__file__).with_name("worker.py").read_bytes()
SPREADSHEET_IMAGE = "rsihub-verified400:codex0149"
OFFICEQA_IMAGE = "officeqa-pro:sha256-9bdc73905da7908b8d688f20ec2a12d0c5267730e1ea4716624f414a913ae4bc"
MAX_ARTIFACT = 48 * 1024**2


class InfrastructureError(RuntimeError):
    pass


class CandidateError(RuntimeError):
    pass


def encode(value):
    return json.dumps(value, ensure_ascii=False).encode()


def read_tar(blocks, limit=MAX_ARTIFACT):
    data = bytearray()
    for block in blocks:
        data.extend(block)
        if len(data) > limit:
            raise CandidateError("artifact exceeds size limit")
    result = {}
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:*") as archive:
        for member in archive:
            path = Path(member.name)
            if path.is_absolute() or ".." in path.parts:
                raise CandidateError("invalid artifact path")
            if member.isfile():
                result[path.as_posix()] = archive.extractfile(member).read()
    return result


def put_files(container, files):
    with io.BytesIO() as buffer:
        with tarfile.open(fileobj=buffer, mode="w") as archive:
            for path, data in files.items():
                item = tarfile.TarInfo(path.lstrip("/"))
                item.size = len(data)
                item.mode = 0o644
                archive.addfile(item, io.BytesIO(data))
        container.put_archive("/", buffer.getvalue())


def get_files(container, path, *, missing=False):
    from docker.errors import NotFound

    try:
        chunks, _ = container.get_archive(path)
        return read_tar(chunks)
    except NotFound:
        if missing:
            return {}
        raise


def read_token():
    token = os.getenv("HYPERAGENTS_API_KEY")
    if token:
        return token
    credential = os.environ.get("HYPERAGENTS_CREDENTIAL_FILE")
    if credential:
        values = dict(line.split("=", 1) for line in Path(credential).read_text().splitlines() if "=" in line)
        return values["RSIHUB_GATEWAY_TOKEN"].strip().strip('"').strip("'")
    raise InfrastructureError("Set HYPERAGENTS_CREDENTIAL_FILE or HYPERAGENTS_API_KEY")


def completion(request, usage):
    import litellm

    messages = request["messages"]
    if not isinstance(messages, list) or not messages or len(messages) > 256:
        raise CandidateError("invalid message list")
    if any(not isinstance(msg, dict) or msg.get("role") not in {"system", "assistant", "user"}
           or not isinstance(msg.get("content"), str) for msg in messages):
        raise CandidateError("invalid messages")
    if sum(len(msg["content"]) for msg in messages) > 580_000:
        raise CandidateError("model history exceeds limit")
    max_tokens = min(16384, max(1, int(request.get("max_tokens", 16384))))
    try:
        reply = litellm.completion(
            model=f"openai/{MODEL}", api_base=API_BASE, api_key=read_token(), messages=messages,
            temperature=float(request.get("temperature", 0)), max_tokens=max_tokens,
            timeout=100, num_retries=2,
        )
    except Exception as exc:
        status = getattr(exc, "status_code", None)
        if status == 400:
            raise CandidateError("model rejected the request (400)") from None
        raise InfrastructureError(f"model request failed ({type(exc).__name__}, {status})") from None
    content = reply.choices[0].message.content
    if not isinstance(content, str):
        raise CandidateError("model returned no text")
    counts = dict(reply.usage or {})
    usage.append({key: value for key, value in counts.items() if isinstance(value, int)})
    return {"text": content, "usage": usage[-1]}


def create_container(client, image, command):
    from docker.types import LogConfig, Ulimit

    return client.containers.create(
        image, entrypoint=command, network_disabled=True, network_mode="none",
        stdin_open=True, cap_drop=["ALL"], security_opt=["no-new-privileges"],
        mem_limit="4g", nano_cpus=2 * 10**9, pids_limit=128,
        ulimits=[Ulimit(name="fsize", soft=MAX_ARTIFACT, hard=MAX_ARTIFACT)],
        log_config=LogConfig(type="json-file", config={"max-size": "2m", "max-file": "1"}),
        environment={"HOME": "/work", "TMPDIR": "/tmp", "PYTHONDONTWRITEBYTECODE": "1",
                     "MPLCONFIGDIR": "/tmp/matplotlib", "PATH": "/usr/bin:/usr/local/bin:/bin"},
    )


def run_worker(image, mode, files, *, timeout, collect, iterations=0):
    import docker

    with closing(docker.from_env(timeout=180)) as client:
        container = create_container(
            client, image, ["/usr/bin/python3", "-B", "/office_worker.py", mode, str(iterations)]
        )
        child = None
        try:
            put_files(container, {"/office_worker.py": WORKER, **files})
            # Attach to the container's stdio. Model credentials and the Docker
            # socket stay in the launcher. The candidate has no network interface.
            child = subprocess.Popen(
                ["docker", "start", "-ai", container.id], stdin=subprocess.PIPE,
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            )
            lines = queue.Queue(maxsize=32)

            def drain_output():
                while line := child.stdout.readline(2 * 1024**2):
                    lines.put(line)
                lines.put(None)

            Thread(target=drain_output, daemon=True).start()
            usage = []
            diagnostics = bytearray()
            deadline = time.monotonic() + timeout
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise CandidateError("candidate timed out")
                try:
                    line = lines.get(timeout=remaining)
                except queue.Empty:
                    raise CandidateError("candidate timed out") from None
                if line is None:
                    break
                if not line.startswith(b"MODEL "):
                    diagnostics = (diagnostics + line)[-8192:]
                    continue
                if len(usage) >= 160:
                    raise CandidateError("model request budget exceeded")
                try:
                    response = completion(json.loads(line[6:]), usage)
                except (ValueError, TypeError, KeyError) as exc:
                    raise CandidateError("invalid model request frame") from exc
                child.stdin.write(encode(response) + b"\n")
                child.stdin.flush()
            if child.wait(timeout=10):
                raise CandidateError(diagnostics.decode(errors="replace")[-1000:] or "worker exited with an error")
            blobs = get_files(container, "/work/result.json", missing=True)
            if "result.json" not in blobs:
                raise CandidateError("worker did not produce result.json")
            return json.loads(blobs["result.json"]), usage, collect(container)
        finally:
            try:
                container.remove(force=True)
            finally:
                if child is not None:
                    child.kill()
                    child.wait()


def run_verifier(image, files):
    import docker

    with closing(docker.from_env(timeout=180)) as client:
        container = create_container(client, image, ["/bin/sh", "/tests/test.sh"])
        try:
            put_files(container, files)
            container.start()
            if container.wait(timeout=150)["StatusCode"]:
                raise InfrastructureError("verifier failed: " + container.logs(tail=6).decode(errors="replace")[-1200:])
            return float(get_files(container, "/logs/verifier/reward.txt")["reward.txt"])
        finally:
            container.remove(force=True)
