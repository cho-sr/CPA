"""Wait for one existing Windows process, then notify an existing Executor once.

No model calls, progress polling, experiment commands, or retries while waiting.
"""
from __future__ import annotations

import argparse
import ctypes
from ctypes import wintypes as w
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import sys

from relay import ROOT, RelayError
from visible_bridge import check_peer, deliver_codex, read_json, write_json


def now():
    return datetime.now(timezone.utc).isoformat()


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wait-pid", required=True, type=int)
    parser.add_argument("--expected-created-ms", required=True, type=int)
    parser.add_argument("--task-id", required=True)
    parser.add_argument("--stage", required=True)
    parser.add_argument("--execution-record", required=True)
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.task_id + args.stage):
        raise ValueError("Invalid task/stage identifier")
    record_path = (ROOT / args.execution_record).resolve()
    if not record_path.is_relative_to(ROOT):
        raise ValueError("Execution record must be in this workspace")
    folder = ROOT / ".ai/relay-runs/completions" / args.task_id / args.stage
    folder.mkdir(parents=True, exist_ok=True)
    peer = read_json(ROOT / ".ai/relay-runs/executor/peer.json")
    if not peer or peer.get("role") != "CODEX_EXECUTOR":
        raise RelayError("Bind the existing Executor first")
    check_peer(peer, "codex.exe")
    k = ctypes.WinDLL("kernel32", use_last_error=True)
    k.OpenProcess.argtypes = [w.DWORD, w.BOOL, w.DWORD]
    k.OpenProcess.restype = w.HANDLE
    k.GetProcessTimes.argtypes = [w.HANDLE] + [ctypes.POINTER(w.FILETIME)] * 4
    k.GetProcessTimes.restype = w.BOOL
    k.WaitForSingleObject.argtypes = [w.HANDLE, w.DWORD]
    k.WaitForSingleObject.restype = w.DWORD
    k.GetExitCodeProcess.argtypes = [w.HANDLE, ctypes.POINTER(w.DWORD)]
    k.GetExitCodeProcess.restype = w.BOOL
    k.CloseHandle.argtypes = [w.HANDLE]
    handle = k.OpenProcess(0x00100000 | 0x1000, False, args.wait_pid)
    if not handle:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        times = [w.FILETIME() for _ in range(4)]
        if not k.GetProcessTimes(handle, *(ctypes.byref(t) for t in times)):
            raise ctypes.WinError(ctypes.get_last_error())
        creation = (times[0].dwHighDateTime << 32) | times[0].dwLowDateTime
        created_ms = creation // 10000 - 11644473600000
        if created_ms != args.expected_created_ms:
            raise RelayError("Process creation time differs; refusing a reused PID")
        state = {"task_id": args.task_id, "stage": args.stage, "wait_pid": args.wait_pid,
                 "process_created_ms": created_ms, "notification_thread": peer["id"],
                 "execution_record": str(record_path), "registered_at": now(),
                 "state": "WAITING_FOR_PROCESS_EXIT", "model_calls_while_waiting": 0}
        # Exclusive creation prevents two callbacks for the same job stage.
        with (folder / "reservation.json").open("x", encoding="utf-8") as stream:
            json.dump(state, stream, indent=2)
        write_json(folder / "status.json", state)
        print(json.dumps(state), flush=True)
        # This is a detached helper, not an LLM/tool turn. Wait on the kernel event.
        if k.WaitForSingleObject(handle, 0xFFFFFFFF) != 0:
            raise ctypes.WinError(ctypes.get_last_error())
        exit_code = w.DWORD()
        if not k.GetExitCodeProcess(handle, ctypes.byref(exit_code)):
            raise ctypes.WinError(ctypes.get_last_error())
        state.update(state="PROCESS_EXITED", process_exit_code=exit_code.value, ended_at=now())
        try:
            record = read_json(record_path, {})
            state["recorded_stage_status"] = record.get("status", "MISSING")
            state["recorded_exit_status"] = record.get("exit_status")
        except (ValueError, OSError) as error:
            state["record_read_error"] = str(error)
        write_json(folder / "status.json", state)
        notice = (
            "[CPA process completion | user-authorized one-time wakeup]\n"
            f"TASK_ID: {args.task_id}; stage: {args.stage}; process: {args.wait_pid}\n"
            f"Process exit code: {exit_code.value}\nExecution record: {record_path}\n"
            f"Notification evidence: {folder / 'status.json'}\n"
            "The user requested that high stop progress polling once an experiment is running, "
            "and hand off once it finishes. This callback waited on the OS process event with "
            "no model calls. Read .ai/WORK_MODE.md and verify that this is still your claimed "
            "task. This process ending is not proof the whole experiment succeeded. Check the "
            "actual stage exit status and artifacts, then complete only the previously approved "
            "remaining evaluation/final report if successful. Preserve completed stages; do not "
            "restart an arm, add experiments, or change scientific conditions. If failed, report "
            "the failure and existing artifacts for review. After final validation, record the "
            "true handoff status and send ONE completion/result message to the existing bound "
            "Astra ultra Planner (CODEX in .ai/relay-runs/visible/peers.json) using "
            ".ai/codex_peer_message.py --to planner. "
            "The user explicitly authorizes that one final result handoff. Ask Planner to show "
            "the result once and end its turn, without polling or starting new work. Then end "
            "your own turn. Do not wait for a reply or enter a monitoring loop."
        )
        (folder / "notice.txt").write_text(notice, encoding="utf-8")
        state["state"] = "NOTIFICATION_PENDING"
        write_json(folder / "status.json", state)
        try:
            check_peer(peer, "codex.exe")
            receipt = deliver_codex(peer, notice, folder)
            state.update(state="NOTIFICATION_QUEUED", receipt=receipt, notified_at=now())
        except Exception as error:
            state.update(state="NOTIFICATION_UNCONFIRMED", error=str(error))
        write_json(folder / "status.json", state)
        print(json.dumps(state), flush=True)
        return 0 if state["state"] == "NOTIFICATION_QUEUED" else 1
    finally:
        k.CloseHandle(handle)


if __name__ == "__main__":
    raise SystemExit(main())
