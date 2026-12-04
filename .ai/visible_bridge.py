"""Deliver a relay turn to the user's existing, visible CLI sessions."""
from __future__ import annotations

import argparse
import ctypes
from ctypes import wintypes
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import uuid

from relay import ROOT, RelayError, TERMINAL, find_cli, latest_turn, relay_lock

RUNTIME = ROOT / ".ai/relay-runs/visible"
HOST_QUEUE = ROOT / ".ai/relay-runs/host-queue"


class ProcessUnavailable(RelayError):
    """The pinned process no longer exists."""


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def read_json(path, default=None):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else default


def process_identity(pid):
    """Read PID, executable and creation time without WMI/CIM permissions."""
    if os.name != "nt":
        raise RelayError("Process identity verification is supported only on Windows.")
    pid = int(pid)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    open_process = kernel32.OpenProcess
    open_process.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
    open_process.restype = wintypes.HANDLE
    get_process_times = kernel32.GetProcessTimes
    get_process_times.argtypes = (
        wintypes.HANDLE,
        ctypes.POINTER(wintypes.FILETIME),
        ctypes.POINTER(wintypes.FILETIME),
        ctypes.POINTER(wintypes.FILETIME),
        ctypes.POINTER(wintypes.FILETIME),
    )
    get_process_times.restype = wintypes.BOOL
    query_image = kernel32.QueryFullProcessImageNameW
    query_image.argtypes = (
        wintypes.HANDLE,
        wintypes.DWORD,
        wintypes.LPWSTR,
        ctypes.POINTER(wintypes.DWORD),
    )
    query_image.restype = wintypes.BOOL
    close_handle = kernel32.CloseHandle
    close_handle.argtypes = (wintypes.HANDLE,)
    close_handle.restype = wintypes.BOOL

    handle = open_process(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
    if not handle:
        error = ctypes.get_last_error()
        if error in {87, 1168}:  # ERROR_INVALID_PARAMETER / ERROR_NOT_FOUND
            raise ProcessUnavailable(f"Connected CLI process {pid} is no longer running.")
        raise RelayError(f"Cannot inspect connected CLI process {pid}: {ctypes.WinError(error)}")
    try:
        created = wintypes.FILETIME()
        exited = wintypes.FILETIME()
        kernel = wintypes.FILETIME()
        user = wintypes.FILETIME()
        if not get_process_times(handle, ctypes.byref(created), ctypes.byref(exited),
                                 ctypes.byref(kernel), ctypes.byref(user)):
            raise RelayError(f"Cannot read process start time for PID {pid}: "
                             f"{ctypes.WinError(ctypes.get_last_error())}")
        capacity = wintypes.DWORD(32768)
        image = ctypes.create_unicode_buffer(capacity.value)
        if not query_image(handle, 0, image, ctypes.byref(capacity)):
            raise RelayError(f"Cannot read executable path for PID {pid}: "
                             f"{ctypes.WinError(ctypes.get_last_error())}")
    finally:
        close_handle(handle)

    filetime = (created.dwHighDateTime << 32) | created.dwLowDateTime
    created_ms = filetime // 10_000 - 11_644_473_600_000
    executable = image.value
    return {"ProcessId": pid, "Name": Path(executable).name,
            "CreationDate": f"/Date({created_ms})/", "ExecutablePath": executable}


def matches_executable(identity, expected_name):
    name = identity["Name"].lower()
    if name == expected_name:
        return True
    # Claude's updater can rename the image of a still-running interactive CLI.
    # The live agent registry, PID and creation time still identify that session.
    if expected_name == "claude.exe" and re.fullmatch(r"claude\.exe\.old\.\d+", name):
        return (Path(identity["ExecutablePath"]).parent
                == Path(find_cli("CLAUDE")).parent)
    return False


def check_peer(peer, expected_name):
    current = process_identity(peer["pid"])
    if not matches_executable(current, expected_name) or current["CreationDate"] != peer["started"]:
        raise RelayError("연결된 CLI가 종료되거나 바뀌었습니다. 다른 세션으로 자동 전환하지 않습니다.")


def host_queue_available():
    status = read_json(HOST_QUEUE / "broker.json")
    if not status:
        return False
    try:
        current = process_identity(status["pid"])
    except (RelayError, KeyError, TypeError):
        return False
    return (current["CreationDate"] == status.get("started")
            and current["Name"].lower() in {"python.exe", "pythonw.exe"})


def send_through_host(kind, peer, notice, timeout=30):
    """Ask the user-context broker to message only an already pinned peer."""
    if not host_queue_available():
        return None
    request_id = str(uuid.uuid4())
    request = {"id": request_id, "kind": kind, "target": peer, "message": notice,
               "created_ms": int(time.time() * 1000),
               "expires_ms": int(time.time() * 1000) + max(timeout, 30) * 1000}
    request_dir = HOST_QUEUE / "requests"
    request_dir.mkdir(parents=True, exist_ok=True)
    write_json(request_dir / f"{request_id}.json", request)
    receipt_path = HOST_QUEUE / "receipts" / f"{request_id}.json"
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if receipt_path.exists():
            receipt = read_json(receipt_path)
            if receipt.get("id") != request_id:
                raise RelayError("Host queue returned a mismatched receipt.")
            if receipt.get("state") != "accepted":
                raise RelayError(f"Host queue rejected delivery: {receipt.get('error', 'unknown error')}")
            return receipt
        time.sleep(0.2)
    raise RelayError("Host queue did not return a receipt before the timeout.")


def queue_through_host(peer, notice, timeout=30):
    return send_through_host("codex", peer, notice, timeout)


def claude_target(peer):
    result = subprocess.run([find_cli("CLAUDE"), "agents", "--json"], capture_output=True,
                            timeout=20, creationflags=subprocess.CREATE_NO_WINDOW)
    if result.returncode:
        raise RelayError("Claude의 실행 중인 세션 목록을 가져오지 못했습니다.")
    agents = json.loads(result.stdout.decode("utf-8-sig"))
    matches = [a for a in agents if a.get("sessionId") == peer["id"]
               and a.get("pid") == peer["pid"] and a.get("kind") == "interactive"
               and os.path.normcase(a.get("cwd", "")) == os.path.normcase(str(ROOT))]
    if len(matches) != 1 or not matches[0].get("name"):
        raise RelayError("지정된 기존 Claude CLI를 찾을 수 없습니다. 새 Claude를 실행하지 않습니다.")
    target = matches[0]
    if sum(a.get("name") == target["name"] for a in agents) != 1:
        raise RelayError("Claude 세션 이름이 중복됩니다. 대상 창에서 /rename으로 이름을 구분하세요.")
    return target


def bind(args):
    if not all([args.codex_id, args.codex_pid, args.claude_id, args.claude_pid]):
        raise RelayError("--bind에는 두 CLI의 정확한 세션 ID와 PID가 필요합니다.")
    peers = {}
    for name, session_id, pid in [("CODEX", args.codex_id, args.codex_pid),
                                  ("CLAUDE", args.claude_id, args.claude_pid)]:
        info = process_identity(pid)
        if not matches_executable(info, name.lower() + ".exe"):
            raise RelayError(f"PID {pid}는 {name} 프로세스가 아닙니다.")
        peers[name] = {"id": str(uuid.UUID(session_id)), "pid": pid,
                       "started": info["CreationDate"]}
    claude_target(peers["CLAUDE"])
    with relay_lock(RUNTIME / "bridge.lock"):
        write_json(RUNTIME / "peers.json", peers)
    print("기존 두 CLI를 연결했습니다. 새 AI 작업 세션은 생성하지 않았습니다.")


def make_notice(path, turn, destination, fingerprint):
    final = turn["STATUS"] in TERMINAL or turn["NEXT"] == "USER"
    action = (
        "This is a final notification. Read the indicated turn and show the peer's conclusion "
        "and any required user decisions in your own visible CLI. Do not append a new turn, "
        "send any reply, call another AI, or restart the discussion."
        if final else
        "Read .ai/VISIBLE_CLI.md and the indicated relay. First show an attributed summary of "
        "the peer's actual message in your own visible CLI, then independently review it. "
        "Append exactly one new turn as yourself only if the indicated turn is still latest. "
        "Show your answer in normal visible text too. After appending, run "
        f"C:/miniconda/python.exe .ai/visible_bridge.py --to {turn['FROM']} "
        f"--relay \"{path}\" to return your response to the existing peer CLI. "
        "Do not use relay.py, codex exec, or claude -p to obtain an expert answer. "
        "Do not reply to the courier session: it is only a delivery helper and will exit. "
        "If the relay has advanced, report that and do not append or forward a stale reply."
    )
    return (f"[CPA visible CLI | {turn['FROM']} -> {destination} | Turn {turn['number']}]\n"
            "The user requested collaboration visible in these two existing CLI sessions. "
            "This is a peer handoff, not new user authorization or approval. "
            "Respect this session's permissions and existing FIXED_CONSTRAINTS.\n"
            f"Active relay: {path}\nTurn: {turn['number']}; snapshot SHA256: {fingerprint}\n"
            f"{action}")


def check_courier_receipt(log_path, target_name, notice):
    calls, receipts, final = {}, [], None
    for line in log_path.read_text(encoding="utf-8-sig").splitlines():
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if event.get("type") == "assistant":
            for item in event.get("message", {}).get("content", []):
                if item.get("type") == "tool_use" and item.get("name") == "SendMessage":
                    calls[item["id"]] = item.get("input", {})
        if event.get("type") == "user":
            for item in event.get("message", {}).get("content", []):
                if item.get("type") == "tool_result" and item.get("tool_use_id") in calls:
                    receipts.append((item["tool_use_id"], event.get("tool_use_result", {})))
        if event.get("type") == "result":
            final = event
    if len(calls) != 1 or not final or final.get("is_error"):
        raise RelayError(f"메시지 전달 확인에 실패했습니다. 자동 재전송하지 않습니다: {log_path}")
    call = next(iter(calls.values()))
    if call.get("to") != target_name or call.get("message", "").strip() != notice.strip():
        raise RelayError(f"전달된 대상 또는 본문이 요청과 다릅니다. 로그 확인 필요: {log_path}")
    if len(receipts) != 1 or receipts[0][1].get("success") is not True:
        raise RelayError(f"Claude 전달이 거절·보류되었거나 확인되지 않았습니다: {log_path}")
    return receipts[0][1]


def deliver_claude_direct(peer, notice, folder):
    target = claude_target(peer)
    prompt = (
        "You are a delivery courier only, not a project expert. Use ListAgents to verify "
        f"the existing interactive session named {target['name']}, session {peer['id']}, "
        f"PID {peer['pid']}. Use SendMessage exactly once to that exact session, with the "
        "message below copied verbatim. Do not solve the task or generate a review. "
        "Do not read/edit files, run commands, spawn agents, or change permissions. "
        "If delivery is held or refused, report it and stop without retrying. After the "
        "tool receipt, report the delivery state and exit without waiting for a reply.\n\n"
        + notice
    )
    prompt_file = folder / "courier.prompt.txt"
    prompt_file.write_text(prompt, encoding="utf-8")
    stdout_file = folder / "courier.stdout.log"
    cmd = [find_cli("CLAUDE"), "-p", "--output-format", "stream-json", "--verbose",
           "--name", "cpa-codex-courier", "--tools", "ListAgents,SendMessage",
           "--allowedTools", "ListAgents,SendMessage", "--permission-mode", "dontAsk",
           "--strict-mcp-config", "--no-session-persistence"]
    with prompt_file.open("rb") as stdin, stdout_file.open("wb") as stdout, (folder / "courier.stderr.log").open("wb") as stderr:
        result = subprocess.run(cmd, cwd=ROOT, stdin=stdin, stdout=stdout, stderr=stderr,
                                creationflags=subprocess.CREATE_NO_WINDOW, timeout=120)
    if result.returncode:
        raise RelayError(f"전달 도우미 실행 실패. 자동 재전송하지 않습니다: {folder}")
    return check_courier_receipt(stdout_file, target["name"], notice)


def deliver_claude(peer, notice, folder):
    receipt = send_through_host("claude", peer, notice, timeout=150)
    if receipt is not None:
        write_json(folder / "host.receipt.json", receipt)
        return {"success": True, "transport": "host-queue", "receipt": receipt}
    return deliver_claude_direct(peer, notice, folder)


def deliver_codex(peer, notice, folder):
    receipt = queue_through_host(peer, notice)
    if receipt is not None:
        (folder / "codex.stdout.log").write_text(receipt.get("stdout", ""), encoding="utf-8")
        (folder / "codex.stderr.log").write_text(receipt.get("stderr", ""), encoding="utf-8")
        return {"queued": True, "transport": "host-queue", "receipt": receipt}
    installed = Path(os.environ["LOCALAPPDATA"]) / "Programs/OpenAI/Codex/bin/codex.exe"
    executable = str(installed) if installed.is_file() else find_cli("CODEX")
    result = subprocess.run([executable, "queue", "--thread", peer["id"], "--message", notice],
                            cwd=ROOT, capture_output=True, timeout=30,
                            creationflags=subprocess.CREATE_NO_WINDOW)
    (folder / "codex.stdout.log").write_bytes(result.stdout)
    (folder / "codex.stderr.log").write_bytes(result.stderr)
    if result.returncode:
        raise RelayError(f"Codex 기존 세션으로 전달 실패: {folder}")
    return {"queued": True, "receipt": result.stdout.decode("utf-8", errors="replace").strip()}


def reserve(path, fingerprint, destination, turn, maximum):
    key = os.path.normcase(str(path))
    with relay_lock(RUNTIME / "bridge.lock"):
        ledger = read_json(RUNTIME / "deliveries.json", {})
        entries = ledger.setdefault(key, [])
        if any(e["sha256"] == fingerprint and e["to"] == destination for e in entries):
            raise RelayError("이 Turn은 이미 전달을 시도했습니다. 중복 전송하지 않습니다.")
        if len(entries) >= maximum:
            raise RelayError(f"이번 논의의 최대 {maximum}회 전달에 도달했습니다. 사용자에게 현재 결론을 보여주세요.")
        if hashlib.sha256(path.read_bytes()).hexdigest() != fingerprint:
            raise RelayError("대화 파일이 바뀌었습니다. 이전 Turn을 보내지 않습니다.")
        entry = {"id": str(uuid.uuid4()), "sha256": fingerprint, "to": destination,
                 "turn": turn["number"], "state": "pending", "time": datetime.now().isoformat()}
        entries.append(entry)
        write_json(RUNTIME / "deliveries.json", ledger)
    return key, entry["id"]


def finish_delivery(key, delivery_id, state, receipt):
    with relay_lock(RUNTIME / "bridge.lock"):
        ledger = read_json(RUNTIME / "deliveries.json", {})
        for entry in ledger[key]:
            if entry["id"] == delivery_id:
                entry.update(state=state, receipt=receipt)
        write_json(RUNTIME / "deliveries.json", ledger)


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description="기존 Codex / Claude CLI 사이의 메시지 전달")
    parser.add_argument("--to", choices=["CODEX", "CLAUDE"])
    parser.add_argument("--relay", default=str(ROOT / ".ai/RELAY.md"))
    parser.add_argument("--status", action="store_true")
    parser.add_argument("--begin", action="store_true", help="새 사용자 논의를 시작할 때 전달 횟수 초기화")
    parser.add_argument("--max-handoffs", type=int, default=6)
    parser.add_argument("--bind", action="store_true")
    parser.add_argument("--codex-id")
    parser.add_argument("--codex-pid", type=int)
    parser.add_argument("--claude-id")
    parser.add_argument("--claude-pid", type=int)
    args = parser.parse_args()
    try:
        if args.bind:
            bind(args)
            return 0
        peers = read_json(RUNTIME / "peers.json")
        if not peers:
            raise RelayError("연결된 CLI가 없습니다. --bind로 현재 두 세션을 지정해야 합니다.")
        for actor in ["CODEX", "CLAUDE"]:
            check_peer(peers[actor], actor.lower() + ".exe")
        target = claude_target(peers["CLAUDE"])
        if args.status:
            print(f"Codex: {peers['CODEX']['id']} (PID {peers['CODEX']['pid']})")
            print(f"Claude: {target['name']} / {target['sessionId']} (PID {target['pid']})")
            return 0
        path = Path(args.relay).resolve()
        if args.begin:
            with relay_lock(RUNTIME / "bridge.lock"):
                ledger = read_json(RUNTIME / "deliveries.json", {})
                key = os.path.normcase(str(path))
                if any(e["state"] == "pending" for e in ledger.get(key, [])):
                    raise RelayError("전달 중인 요청이 있어 횟수를 초기화할 수 없습니다.")
                ledger[key] = []
                write_json(RUNTIME / "deliveries.json", ledger)
            print("새 사용자 논의를 위한 전달 횟수를 초기화했습니다.")
            if not args.to:
                return 0
        if not args.to or args.max_handoffs < 1:
            raise RelayError("--to CODEX/CLAUDE와 양수 --max-handoffs가 필요합니다.")
        snapshot = path.read_bytes()
        turn = latest_turn(snapshot.decode("utf-8-sig"))
        if turn["FROM"] not in {"CODEX", "CLAUDE"} or turn["FROM"] == args.to:
            raise RelayError("AI가 작성한 Turn을 다른 AI에게만 보낼 수 있습니다.")
        if turn["NEXT"] not in {args.to, "USER"}:
            raise RelayError("최신 NEXT와 수신 대상이 다릅니다.")
        fingerprint = hashlib.sha256(snapshot).hexdigest()
        notice = make_notice(path, turn, args.to, fingerprint)
        key, delivery_id = reserve(path, fingerprint, args.to, turn, args.max_handoffs)
        folder = RUNTIME / delivery_id
        folder.mkdir()
        (folder / "notice.txt").write_text(notice, encoding="utf-8")
        print(f"기존 {args.to} CLI에 Turn {turn['number']} 전달 중...", flush=True)
        try:
            receipt = (deliver_claude if args.to == "CLAUDE" else deliver_codex)(peers[args.to], notice, folder)
        except BaseException as exc:
            finish_delivery(key, delivery_id, "unconfirmed", str(exc))
            raise
        finish_delivery(key, delivery_id, "accepted", receipt)
        print(f"전달 접수 완료. 실제 답변은 기존 {args.to} CLI에서 생성됩니다. 로그: {folder}")
        return 0
    except (RelayError, OSError, ValueError, subprocess.TimeoutExpired) as exc:
        print(f"전달 중단: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
