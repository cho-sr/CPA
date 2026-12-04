"""One OS-exit-triggered delivery of the user's lower-bit schedule.

Only scheduling/transport: no tensor loading, experiments, AI polling or new AI.
"""
from __future__ import annotations

import argparse
import ctypes
from ctypes import wintypes as w
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[4]
FOLDER = Path(__file__).resolve().parent
TASK = "CPA_SIGNED_BITS7654_SCREEN3_20260918"
PARENT = "CPA_SIGNED_INT8_SCREEN3_REPAIR_CONTINUE_20260918"
PLAN = ROOT / ".ai/execution-handoffs" / (TASK + "_v1.md")
SUMMARY = ROOT / ".ai/execution-results" / PARENT / "execution_summary.json"
THREAD = "01a0a799-f1ce-7b31-8c46-b4ddef40aeab"
EXEC_PID, EXEC_MS = 14236, 1789518279030
WAIT_PID, WAIT_MS = 9068, 1789663302825
EVENT = "Local\\CPA_BITS7654_20260918_REGISTERED"
PINS = {
    "CPA_SIGNED_INT8_RANDOMIZED8_SCREEN3_FIA_20260917_v1.md":
        "7a9b09314f77458e1526cd318d99bef427633567f042cac975c5dfea341b5c4b",
    "CPA_SIGNED_INT8_RANDOMIZED8_FIA_20260917_v1.md":
        "318a67e7e62a021ea73865cc2917e909c78810b1505509d131563f9bb0388092",
}
K = ctypes.WinDLL("kernel32", use_last_error=True)
K.OpenProcess.argtypes = [w.DWORD, w.BOOL, w.DWORD]
K.OpenProcess.restype = w.HANDLE
K.GetProcessTimes.argtypes = [w.HANDLE] + [ctypes.POINTER(w.FILETIME)] * 4
K.GetProcessTimes.restype = w.BOOL
K.QueryFullProcessImageNameW.argtypes = [w.HANDLE, w.DWORD, w.LPWSTR, ctypes.POINTER(w.DWORD)]
K.QueryFullProcessImageNameW.restype = w.BOOL
K.WaitForSingleObject.argtypes = [w.HANDLE, w.DWORD]
K.WaitForSingleObject.restype = w.DWORD
K.GetExitCodeProcess.argtypes = [w.HANDLE, ctypes.POINTER(w.DWORD)]
K.GetExitCodeProcess.restype = w.BOOL
K.CloseHandle.argtypes = [w.HANDLE]
K.CreateEventW.argtypes = [ctypes.c_void_p, w.BOOL, w.BOOL, w.LPCWSTR]
K.CreateEventW.restype = w.HANDLE
K.OpenEventW.argtypes = [w.DWORD, w.BOOL, w.LPCWSTR]
K.OpenEventW.restype = w.HANDLE
K.SetEvent.argtypes = [w.HANDLE]
K.SetEvent.restype = w.BOOL


def now():
    return datetime.now(timezone.utc).isoformat()


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_status(state):
    temporary = FOLDER / "status.json.tmp"
    temporary.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(FOLDER / "status.json")


def checked_handle(pid, started_ms, executable):
    handle = K.OpenProcess(0x00100000 | 0x1000, False, pid)
    if not handle:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        times = [w.FILETIME() for _ in range(4)]
        if not K.GetProcessTimes(handle, *(ctypes.byref(t) for t in times)):
            raise ctypes.WinError(ctypes.get_last_error())
        actual = ((times[0].dwHighDateTime << 32) | times[0].dwLowDateTime) // 10000 - 11644473600000
        buffer, size = ctypes.create_unicode_buffer(32768), w.DWORD(32768)
        if not K.QueryFullProcessImageNameW(handle, 0, buffer, ctypes.byref(size)):
            raise ctypes.WinError(ctypes.get_last_error())
        if actual != started_ms or Path(buffer.value).name.lower() != executable:
            raise RuntimeError("Pinned process identity mismatch")
        return handle
    except BaseException:
        K.CloseHandle(handle)
        raise


def verify_executor():
    handle = checked_handle(EXEC_PID, EXEC_MS, "codex.exe")
    try:
        if K.WaitForSingleObject(handle, 0) != 258:
            raise RuntimeError("Executor is no longer running")
    finally:
        K.CloseHandle(handle)
    base = Path(os.environ.get("CODEX_HOME", str(Path.home() / ".codex")))
    with sqlite3.connect((base / "state_5.sqlite").as_uri() + "?mode=ro", uri=True) as db:
        row = db.execute("SELECT cwd,model,reasoning_effort,rollout_path,source FROM threads WHERE id=?", (THREAD,)).fetchone()
    normalized = lambda p: os.path.normcase(os.path.abspath(str(p).removeprefix("\\\\?\\")))
    if (not row or normalized(row[0]) != normalized(ROOT) or row[1:3] != ("gpt-5.6-luna", "xhigh")
            or row[4] != "cli" or not Path(row[3]).is_file()):
        raise RuntimeError("Existing designated Executor runtime/session mismatch")
    active = (ROOT / ".ai/EXECUTION_HANDOFF.md").read_text(encoding="utf-8-sig")
    if "CLAIMED_BY: " + THREAD not in active:
        raise RuntimeError("Active task ownership does not match designated Executor")
    return {"thread": THREAD, "pid": EXEC_PID, "started_ms": EXEC_MS,
            "model": row[1], "effort": row[2], "cwd": row[0]}


def verify_plan():
    for name, sha in PINS.items():
        if digest(ROOT / ".ai/execution-handoffs" / name) != sha:
            raise RuntimeError("Inherited plan changed: " + name)
    text = PLAN.read_text(encoding="utf-8")
    if "TASK_ID: " + TASK not in text or "DEPENDS_ON: " + PARENT not in text:
        raise RuntimeError("Wrong scheduled plan")


def register():
    verify_plan()
    runtime = verify_executor()
    active = (ROOT / ".ai/EXECUTION_HANDOFF.md").read_text(encoding="utf-8-sig")
    summary = read(SUMMARY)
    if "TASK_ID: " + PARENT not in active or summary.get("task_id") != PARENT:
        raise RuntimeError("Current parent task changed; inspect before scheduling")
    handle = checked_handle(WAIT_PID, WAIT_MS, "python.exe")
    K.CloseHandle(handle)
    state = {"task_id": TASK, "state": "REGISTERING", "bits": [7, 6, 5, 4],
             "depends_on": PARENT, "wait_pid": WAIT_PID, "wait_started_ms": WAIT_MS,
             "plan": str(PLAN), "plan_sha256": digest(PLAN), "script_sha256": digest(Path(__file__)),
             "registered_at": now(), "executor": runtime, "model_calls_while_waiting": 0,
             "activation_gate": "successful parent completion and report, verified by designated Executor"}
    with (FOLDER / "reservation.json").open("x", encoding="utf-8") as stream:
        json.dump(state, stream, ensure_ascii=False, indent=2)
    write_status(state)
    event = K.CreateEventW(None, True, False, EVENT)
    if not event:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        with (FOLDER / "callback.stdout.log").open("xb") as out, (FOLDER / "callback.stderr.log").open("xb") as err:
            child = subprocess.Popen([sys.executable, "-B", str(Path(__file__).resolve()), "--wait"],
                cwd=ROOT, stdin=subprocess.DEVNULL, stdout=out, stderr=err, close_fds=True,
                creationflags=subprocess.CREATE_NO_WINDOW | subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP)
        if K.WaitForSingleObject(event, 10000) != 0:
            raise RuntimeError("No callback startup acknowledgement; do not automatically retry")
        state = read(FOLDER / "status.json")
        if state.get("state") not in {"WAITING_FOR_PROCESS_EXIT", "PROCESS_EXITED", "NOTIFICATION_PENDING", "NOTIFICATION_QUEUED"}:
            raise RuntimeError("Callback failed startup: " + json.dumps(state))
        print(json.dumps(state, ensure_ascii=False))
    finally:
        K.CloseHandle(event)


def wait_and_deliver():
    state = read(FOLDER / "reservation.json")
    handle = None
    try:
        verify_plan()
        if digest(PLAN) != state["plan_sha256"] or digest(Path(__file__)) != state["script_sha256"]:
            raise RuntimeError("Scheduled source/plan changed")
        verify_executor()
        handle = checked_handle(WAIT_PID, WAIT_MS, "python.exe")
        state.update(state="WAITING_FOR_PROCESS_EXIT", callback_pid=os.getpid(), ready_at=now())
        write_status(state)
        event = K.OpenEventW(0x0002, False, EVENT)
        if not event:
            raise ctypes.WinError(ctypes.get_last_error())
        try:
            if not K.SetEvent(event):
                raise ctypes.WinError(ctypes.get_last_error())
        finally:
            K.CloseHandle(event)
        # Detached non-model helper: one kernel wait, no status polling.
        if K.WaitForSingleObject(handle, 0xFFFFFFFF) != 0:
            raise ctypes.WinError(ctypes.get_last_error())
        code = w.DWORD()
        if not K.GetExitCodeProcess(handle, ctypes.byref(code)):
            raise ctypes.WinError(ctypes.get_last_error())
        state.update(state="PROCESS_EXITED", parent_exit_code=code.value, parent_exited_at=now())
        state["parent_recorded_status"] = read(SUMMARY).get("status")
        write_status(state)
        verify_plan()
        if digest(PLAN) != state["plan_sha256"]:
            raise RuntimeError("Scheduled plan changed before delivery")
        verify_executor()
        notice = f"""[User-authorized scheduled continuation: {TASK} v1]
User in thread 01a0a7ab-fa58-7d22-ac52-3247b1dd2255 said: 이거 다하면 7 6 5 4 비트도 실행 스케줄 걸어줘
This one-time callback waited for parent {PARENT}, PID {WAIT_PID}, start {WAIT_MS}.
Process exit: {code.value}; recorded status: {state['parent_recorded_status']}. Exit alone is not successful completion.
Full immutable schedule: {PLAN}
SHA256: {state['plan_sha256']}
Scheduling receipt: {FOLDER / 'status.json'}
You are the existing designated Luna/xhigh Executor {THREAD}. Finish/verify the current INT8 repair's authorized evaluation/reporting first. Check actual outputs and PUBLIC_GATE_PASSED; do not rely on COMPLETED handoff text alone. If parent completion is blocked, record BLOCKED_BY_PARENT for this schedule and stop dependent work. Preserve current successful artifacts and remaining original budget.
After successful parent completion, adopt this new authorized schedule only when no other active task owns execution. Implement/validate the isolated bit-generic integration and execute 7 -> 6 -> 5 -> 4 sequentially with the same eight-member ICA, FIA5000 public top3 -> TOTAL25000 and center control, fresh per-bit observations from the same archived raw update, same seeds/settings and 13-set final evaluation. Read the WHOLE schedule and inherited plans. No reapproval is needed for this explicit scope. No old INT8 top3/checkpoint carries across bits; no private feedback/tuning.
Use separate output roots, 12600-second real-work cap per bit, 12GiB CUDA, strict serial execution and stop on unrecoverable failures. Preserve originals and shared bindings. Register a persistent full four-bit wrapper with one non-model exit callback, verify startup once and END the model turn. Do not poll, spawn another model or restart completed optimizer stages. Finalize truthful reports and send one result to the existing Planner as specified. Duplicate completion notices must not duplicate this schedule; claim TASK_ID once and verify its status before action.
"""
        (FOLDER / "notice.txt").write_text(notice, encoding="utf-8")
        executable = Path(os.environ["LOCALAPPDATA"]) / "Programs/OpenAI/Codex/bin/codex.exe"
        if not executable.is_file():
            raise RuntimeError("Existing Codex executable is missing")
        state.update(state="NOTIFICATION_PENDING", queued_at=now())
        write_status(state)
        result = subprocess.run([str(executable), "queue", "--thread", THREAD, "--message", notice],
            cwd=ROOT, capture_output=True, timeout=30, creationflags=subprocess.CREATE_NO_WINDOW)
        (FOLDER / "queue.stdout.log").write_bytes(result.stdout)
        (FOLDER / "queue.stderr.log").write_bytes(result.stderr)
        state.update(state="NOTIFICATION_QUEUED" if result.returncode == 0 else "NOTIFICATION_FAILED",
            queue_exit_code=result.returncode, receipt=result.stdout.decode("utf-8", errors="replace").strip(),
            error=result.stderr.decode("utf-8", errors="replace").strip(), delivered_at=now())
        write_status(state)
    except BaseException as error:
        state.update(state="NOTIFICATION_UNCONFIRMED" if state.get("state") == "NOTIFICATION_PENDING" else "BLOCKED",
                     error=str(error), failed_at=now())
        write_status(state)
        raise
    finally:
        if handle:
            K.CloseHandle(handle)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--check", action="store_true")
    action.add_argument("--register", action="store_true")
    action.add_argument("--wait", action="store_true")
    args = parser.parse_args()
    if args.check:
        verify_plan()
        runtime = verify_executor()
        handle = checked_handle(WAIT_PID, WAIT_MS, "python.exe")
        K.CloseHandle(handle)
        print(json.dumps({"state": "VALIDATED", "executor": runtime, "plan_sha256": digest(PLAN)}, ensure_ascii=False))
    elif args.register:
        register()
    else:
        wait_and_deliver()
