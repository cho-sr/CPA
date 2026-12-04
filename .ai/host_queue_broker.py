"""Minimal user-context broker for queueing to pinned, already-open Codex CLIs."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import time

from relay import ROOT, RelayError, relay_lock
from visible_bridge import (HOST_QUEUE, check_peer, deliver_claude_direct, process_identity,
                            read_json, write_json)


def pinned_peers(kind):
    visible = read_json(ROOT / ".ai/relay-runs/visible/peers.json", {})
    if kind == "claude":
        return [visible["CLAUDE"]] if visible.get("CLAUDE") else []
    peers = [visible["CODEX"]] if visible.get("CODEX") else []
    executor = read_json(ROOT / ".ai/relay-runs/executor/peer.json")
    return peers + ([executor] if executor else [])


def validate_request(request):
    if not isinstance(request, dict) or set(request) != {
            "id", "kind", "target", "message", "created_ms", "expires_ms"}:
        raise RelayError("Invalid host-queue request fields.")
    if request["kind"] not in {"codex", "claude"}:
        raise RelayError("Invalid host-queue transport kind.")
    target = request["target"]
    if not isinstance(request["message"], str) or not request["message"].strip():
        raise RelayError("Host-queue message is empty.")
    if len(request["message"].encode("utf-8")) > 128_000:
        raise RelayError("Host-queue message is too large.")
    if int(time.time() * 1000) > int(request["expires_ms"]):
        raise RelayError("Host-queue request expired.")
    expected = [peer for peer in pinned_peers(request["kind"])
                if all(target.get(key) == peer.get(key) for key in ("id", "pid", "started"))]
    if len(expected) != 1:
        raise RelayError("Target is not one uniquely pinned Codex peer.")
    check_peer(expected[0], request["kind"] + ".exe")
    return expected[0]


def process_request(path, executable):
    request = None
    receipt = {"id": path.stem,
               "state": "rejected", "finished_ms": int(time.time() * 1000)}
    try:
        request = read_json(path)
        receipt["id"] = request.get("id") if isinstance(request, dict) else path.stem
        peer = validate_request(request)
        if request["kind"] == "codex":
            result = subprocess.run(
                [str(executable), "queue", "--thread", peer["id"],
                 "--message", request["message"]],
                cwd=ROOT, capture_output=True, timeout=30,
                creationflags=subprocess.CREATE_NO_WINDOW,
            )
            receipt.update(stdout=result.stdout.decode("utf-8", errors="replace"),
                           stderr=result.stderr.decode("utf-8", errors="replace"),
                           exit_code=result.returncode)
            if result.returncode:
                raise RelayError(f"codex queue exited {result.returncode}: "
                                 f"{receipt['stderr'].strip()}")
        else:
            folder = HOST_QUEUE / "claude-deliveries" / request["id"]
            folder.mkdir(parents=True, exist_ok=True)
            delivery = deliver_claude_direct(peer, request["message"], folder)
            receipt.update(delivery=delivery, folder=str(folder), exit_code=0)
        receipt["state"] = "accepted"
    except (OSError, ValueError, KeyError, TypeError, RelayError,
            subprocess.TimeoutExpired) as error:
        receipt["error"] = str(error)
    finally:
        write_json(HOST_QUEUE / "receipts" / f"{path.stem}.json", receipt)
        archive = HOST_QUEUE / "processed"
        archive.mkdir(parents=True, exist_ok=True)
        path.replace(archive / path.name)


def main():
    executable = (Path(os.environ["LOCALAPPDATA"])
                  / "Programs/OpenAI/Codex/bin/codex.exe")
    if not executable.is_file():
        raise SystemExit(f"Codex CLI not found: {executable}")
    for folder in ("requests", "receipts", "processed"):
        (HOST_QUEUE / folder).mkdir(parents=True, exist_ok=True)
    with relay_lock(HOST_QUEUE / "broker.lock"):
        identity = process_identity(os.getpid())
        write_json(HOST_QUEUE / "broker.json", {
            "pid": os.getpid(), "started": identity["CreationDate"],
            "executable": identity["ExecutablePath"], "ready_ms": int(time.time() * 1000),
        })
        while not (HOST_QUEUE / "stop").exists():
            for path in sorted((HOST_QUEUE / "requests").glob("*.json")):
                process_request(path, executable)
            time.sleep(0.2)


if __name__ == "__main__":
    main()
