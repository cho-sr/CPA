"""Deliver one same-scope recovery request to the verified existing Executor."""
from __future__ import annotations
import argparse
import ctypes
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

FOLDER = Path(__file__).resolve().parent
SCHEDULE_FOLDER = FOLDER.parent
ROOT = FOLDER.parents[4]
TASK = "CPA_SIGNED_BITS7654_RECOVERY_20260918"
PARENT = "CPA_SIGNED_BITS7654_SCREEN3_20260918"
PLAN = ROOT / ".ai/execution-handoffs" / (TASK + "_v1.md")
OLD_SUMMARY = ROOT / ".ai/execution-results" / PARENT / "execution_summary.json"
EXPECTED_SUMMARY = "5c43c9c5fc58af6280cd2f7b4563e71c267e87699a1c4b9527edc0b53031882e"
EXPECTED_HELPER = "d497f7f9372b4b78ad93e6438b59d8beac5b5dc402c6b392b6ea73ae9376401c"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


if sha(SCHEDULE_FOLDER / "schedule.py") != EXPECTED_HELPER:
    raise SystemExit("Scheduling helper changed; inspect before delivery")
sys.path.insert(0, str(SCHEDULE_FOLDER))
import schedule


def now():
    return datetime.now(timezone.utc).isoformat()


def save(entry):
    temporary = FOLDER / "delivery.json.tmp"
    temporary.write_text(json.dumps(entry, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(FOLDER / "delivery.json")


def validate():
    runtime = schedule.verify_executor()
    active = (ROOT / ".ai/EXECUTION_HANDOFF.md").read_text(encoding="utf-8-sig")
    if "TASK_ID: " + PARENT + "\n" not in active:
        raise RuntimeError("Active task changed; no duplicate recovery request")
    if sha(OLD_SUMMARY) != EXPECTED_SUMMARY:
        raise RuntimeError("Execution state changed; inspect before delivery")
    if "TASK_ID: " + TASK + "\n" not in PLAN.read_text(encoding="utf-8"):
        raise RuntimeError("Recovery plan identity mismatch")
    try:
        handle = schedule.checked_handle(26424, 1789668364080, "python.exe")
    except OSError as error:
        if error.winerror != 87:
            raise
    else:
        try:
            if schedule.K.WaitForSingleObject(handle, 0) != 0:
                raise RuntimeError("Old experiment wrapper is still running")
        finally:
            schedule.K.CloseHandle(handle)
    return runtime


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--send", action="store_true")
    args = parser.parse_args()
    runtime = validate()
    digest = sha(PLAN)
    if not args.send:
        print(json.dumps({"status": "VALIDATED", "runtime": runtime, "plan_sha256": digest}, ensure_ascii=False))
        return
    entry = {"task_id": TASK, "parent_task_id": PARENT, "state": "RESERVED", "runtime": runtime,
             "plan": str(PLAN), "plan_sha256": digest, "created_at": now()}
    with (FOLDER / "reservation.json").open("x", encoding="utf-8") as stream:
        json.dump(entry, stream, ensure_ascii=False, indent=2)
    save(entry)
    notice = f"""[User direction: automatically repair and finish the already authorized bit sweep]
Recipient: existing Luna/xhigh Executor {schedule.THREAD}, PID14236/start1789518279030.
User asked '오류가 났는데 왜 자동적으로 수정을 안해?' after the sweep stopped. Same-scope fixes and completion of7->6->5->4 were already authorized; act on this request without reapproval.
Recovery instruction: {PLAN}
SHA256: {digest}
Current parent task: {PARENT}; keep single ownership and preserve original failed evidence.
Verified root causes: signed_bits_screen3_runner.public_gate returns PUBLIC_GATE_PASSED without task_id, but main():411 indexes result['task_id'] while printing. Separately the callback died at startup because shared peer PID18272 is obsolete; current Executor is you at14236. Its launch receipt was not a real WAITING acknowledgement.
Read the full recovery document and parent plan. Preserve all125000 completed bit7 FIA updates, center and frozen top3[0,5,3]; authenticate thirteen candidate sets, finish gate/evaluation with ZERO new bit7 optimizer calls, then complete preregistered6,5,4 sequentially. Prefer a task-local gate adapter invoking the unchanged public_gate and formatting its result correctly, to avoid changing hashed research sources/registrations. Do not rerun _register_all or completed optimization. If any source changes are necessary, preserve strict revision provenance instead of bypassing hashes.
Fix stale failure/status reporting and prepare a resumable wrapper with original remaining budgets: bit7~1578.475s, aggregate~39375.646s;12600s per fresh bit,12GiB CUDA. Repair completion routing to the exact existing Executor using a task-local callback. Verify actual WAITING status and callback readiness/liveness before ending; do not trust a Popen PID alone. On either success/failure, notify once and autonomously repair ordinary same-scope defects using saved artifacts before continuing. Never restart completed trajectories, add methods/seeds/budgets, or request repeat approval. Report truly unrecoverable blockers honestly.
Finish focused actual CLI/resume/callback tests before expensive continuation. Launch hidden/persistent, verify startup/callback once, then END the model turn with no polling. On final exit finish reporting and send one truthful result to existing Planner, as the full instruction specifies. Do not spawn a new model or alter shared peer bindings.
"""
    (FOLDER / "notice.txt").write_text(notice, encoding="utf-8")
    try:
        validate()
        if sha(PLAN) != digest:
            raise RuntimeError("Recovery plan changed before delivery")
        executable = Path(os.environ["LOCALAPPDATA"]) / "Programs/OpenAI/Codex/bin/codex.exe"
        entry.update(state="DELIVERY_PENDING", attempted_at=now())
        save(entry)
        result = subprocess.run([str(executable), "queue", "--thread", schedule.THREAD, "--message", notice],
                                cwd=ROOT, capture_output=True, timeout=30, creationflags=subprocess.CREATE_NO_WINDOW)
        (FOLDER / "stdout.log").write_bytes(result.stdout)
        (FOLDER / "stderr.log").write_bytes(result.stderr)
        entry.update(state="QUEUED" if result.returncode == 0 else "FAILED", exit_code=result.returncode,
                     receipt=result.stdout.decode("utf-8", errors="replace").strip(),
                     error=result.stderr.decode("utf-8", errors="replace").strip(), finished_at=now())
    except BaseException as error:
        entry.update(state="DELIVERY_UNCONFIRMED" if entry["state"] == "DELIVERY_PENDING" else "NOT_SENT",
                     error=str(error), finished_at=now())
        save(entry)
        raise
    save(entry)
    print(json.dumps(entry, ensure_ascii=False))
    if entry["state"] != "QUEUED":
        raise SystemExit(1)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
