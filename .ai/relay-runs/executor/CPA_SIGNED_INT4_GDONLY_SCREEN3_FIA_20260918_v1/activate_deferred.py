"""One scoped delivery to the user's initialized, existing Luna Executor."""
from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import os
import re
import sqlite3
import subprocess
import sys

sys.stdout.reconfigure(encoding="utf-8")
root = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(root / ".ai"))
from executor_bridge import header
from relay import relay_lock
from visible_bridge import process_identity, read_json, write_json

task = "CPA_SIGNED_INT4_GDONLY_SCREEN3_FIA_20260918"
thread = "01a0a799-f1ce-7b31-8c46-b4ddef40aeab"
pid = 14236
started_ms = 1789518279030
expected_hash = "75acba8097331f0bf9b91d3f9f20eaa7a3c4f8a2f6c4f8015803d46da3cef7aa"
folder = Path(__file__).resolve().parent
runtime_root = folder.parent
active = root / ".ai/execution-handoffs" / f"{task}_v1.md"
archive_plan = root / ".ai/execution-handoffs" / f"{task}_v1.md"

def fail(message):
    raise SystemExit(message)

def normalized(path):
    return os.path.normcase(os.path.abspath(str(path).removeprefix("\\\\?\\")))

identity = process_identity(pid)
if identity["Name"].lower() != "codex.exe" or identity["CreationDate"] != f"/Date({started_ms})/":
    fail("Pinned Executor process identity changed; no delivery")
base = Path(os.environ.get("CODEX_HOME", str(Path.home() / ".codex")))
with sqlite3.connect((base / "state_5.sqlite").as_uri() + "?mode=ro", uri=True) as db:
    record = db.execute("SELECT cwd,model,reasoning_effort,rollout_path,source FROM threads WHERE id=?", (thread,)).fetchone()
if not record or normalized(record[0]) != normalized(root) or record[1:3] != ("gpt-5.6-luna", "xhigh") or record[4] != "cli":
    fail("Wrong/missing initialized CLI runtime; no delivery")
rollout = Path(record[3])
if not rollout.is_file():
    fail("Executor has no saved conversation; no delivery")
meta = context = None
role_instructions = []
for line in rollout.open(encoding="utf-8"):
    event = json.loads(line)
    payload = event.get("payload", {})
    if event.get("type") == "session_meta":
        meta = payload
    if event.get("type") == "turn_context":
        context = payload
    if event.get("type") == "response_item" and payload.get("role") == "user":
        for block in payload.get("content", []):
            text = block.get("text", "").strip()
            if text.startswith("SESSION_ROLE: CODEX_EXECUTOR") or text == "astra가 넘겨준 내용 코딩하면 돼 너":
                role_instructions.append(text)
if not meta or meta.get("id") != thread or normalized(meta.get("cwd", "")) != normalized(root):
    fail("Rollout session binding mismatch")
if not context or (context.get("model"), context.get("effort")) != ("gpt-5.6-luna", "xhigh") or not role_instructions:
    fail("Missing matching runtime or explicit execution-role instruction")
with sqlite3.connect((base / "logs_2.sqlite").as_uri() + "?mode=ro", uri=True) as db:
    log = db.execute("SELECT id,ts,feedback_log_body FROM logs WHERE thread_id=? AND process_uuid LIKE ? AND feedback_log_body LIKE '%run_sampling_request{%' ORDER BY id DESC LIMIT 1", (thread, f"pid:{pid}:%")).fetchone()
# Initial ThreadSettings has expired from the rolling log. Corroborate current
# state/rollout using the most recent actual sampling span of this exact PID.
# Parse trace metadata, not a quoted tool-call body or an old desired-model row.
trace = log[2].split("ToolCall:", 1)[0] if log else ""
sample_model = re.search(r'run_sampling_request\{[^}]*\bmodel=([\w.-]+)', trace)
sample_effort = re.search(r'codex.turn.reasoning_effort=(\w+)', trace)
if (not log or log[1] * 1000 < started_ms or not sample_model or not sample_effort
        or sample_model.group(1) != "gpt-5.6-luna" or sample_effort.group(1) != "xhigh"
        or f"thread.id={thread}" not in trace):
    fail("Live process settings do not match initialized Executor")
parent_fields = header((root / ".ai/EXECUTION_HANDOFF.md").read_bytes())
if parent_fields.get("TASK_ID") != "CPA_SIGNED_BITS7654_RECOVERY_20260918":
    fail("Active parent changed; no queue")
snapshot = active.read_bytes()
if hashlib.sha256(snapshot).hexdigest() != expected_hash or archive_plan.read_bytes() != snapshot:
    fail("Handoff changed since preparation; inspect before delivery")
fields = header(snapshot)
required = {"TASK_ID": task, "PLAN_VERSION": "1", "STATUS": "READY", "ASSIGNED_ROLE": "CODEX_EXECUTOR", "REQUIRED_MODEL": "gpt-5.6-luna", "REQUIRED_REASONING_EFFORT": "xhigh", "CLAIMED_BY": "NONE"}
if any(fields.get(k) != v for k, v in required.items()) or fields.get("USER_EXECUTION_AUTHORIZATION") != "EXPLICIT_USER_GD_ONLY_INT4_AFTER_CURRENT_EXPERIMENT_20260918":
    fail("Task/version/role/runtime/authorization/claim contract mismatch")
planner = read_json(root / ".ai/relay-runs/visible/peers.json", {}).get("CODEX", {})
if planner.get("id") == thread or planner.get("pid") == pid:
    fail("Executor must differ from Planner")


# This is a distinct activation event after the acknowledged deferred delivery;
# the original task, plan version, snapshot and delivery ledger are untouched.
if parent_fields.get("STATUS") != "COMPLETED":
    fail("Parent not completed; no activation")
original_delivery = read_json(folder / "delivery.json", {})
if (original_delivery.get("state") != "QUEUED" or original_delivery.get("sha256") != expected_hash
        or original_delivery.get("to") != thread or (folder / "handoff.md").read_bytes() != snapshot):
    fail("Original deferred delivery is not authenticated")
result_root = root / ".ai/execution-results" / task
pending_path = result_root / "pending_schedule.json"
pending = read_json(pending_path, {})
if (pending.get("status") != "PARENT_COMPLETED_READY_FOR_ACTIVATION_NO_LAUNCH"
        or pending.get("parent_success_verified") is not True
        or pending.get("launch") != "NOT_LAUNCHED"
        or pending.get("research_process_started") is not False
        or pending.get("plan_sha256") != expected_hash):
    fail("Deferred task is no longer eligible for activation; no duplicate launch")
parent_audit_path = root / ".ai/execution-results/CPA_SIGNED_BITS7654_RECOVERY_20260918/final_audit.json"
parent_audit_bytes = parent_audit_path.read_bytes()
parent_audit = json.loads(parent_audit_bytes)
if (parent_audit.get("status") != "COMPLETED_ARTIFACTS_VERIFIED"
        or parent_audit.get("wrapper_exit_code") != 0
        or parent_audit.get("public_gate_before_private_evaluation") is not True
        or parent_audit.get("parent_artifacts_preserved") is not True):
    fail("Parent completion evidence failed")
# A single read-only check, not a watcher.
process_check = subprocess.run(["powershell", "-NoProfile", "-Command",
    "Get-CimInstance Win32_Process | Where-Object { $_.Name -eq 'python.exe' -and "
    "($_.CommandLine -like '*qacpa*' -or $_.CommandLine -like '*recover_bits.py*' -or "
    "($_.CommandLine -like '*GDONLY*' -and $_.ProcessId -ne " + str(os.getpid()) + ")) } | "
    "Select-Object ProcessId,CommandLine | ConvertTo-Json -Compress"],
    capture_output=True, timeout=20, creationflags=subprocess.CREATE_NO_WINDOW)
if process_check.returncode != 0 or process_check.stdout.strip():
    fail("A research process may already own execution; no activation")
receipt_path = folder / "activation_delivery.json"
notice = f"""[CPA ACTIVATE EXISTING DEFERRED TASK | {task} v1]
Recipient: existing CODEX_EXECUTOR Luna/xhigh {thread}, PID {pid}.
This is the one activation event for your already-received deferred job, not a new task, duplicate plan delivery, or scientific rerun.
Immutable plan: {active}
Original snapshot: {folder / 'handoff.md'}
SHA256: {expected_hash}
The user previously authorized this4bit experiment after the current experiment and has since EXPLICITLY CONFIRMED the original CPA gradient-only25000 choice (not the GD4000 alternative). That authorization persists. The latest status inquiry exposed that the successor remained unlaunched after parent completion.
Your pending_schedule.json now says PARENT_COMPLETED_READY_FOR_ACTIVATION_NO_LAUNCH; parent_success_verified=true. Parent final_audit.json is COMPLETED_ARTIFACTS_VERIFIED, wrapper exit0, all7/6/5/4 saved public/evaluation/report stages authenticated. The active parent handoff is COMPLETED and the one-time process check found no running research process. The historical registration error is preserved and independently resolved by the final audit; do not rerun parent optimization or evaluation.
Activate the existing READY plan NOW as the designated owner: recheck identity/ownership and parent evidence, archive the completed handoff, adopt and claim the same task/version, implement its isolated adapter and focused synthetic validation, then register and run its single authorized real pipeline. No further user approval is required. The parent callback's instruction to end applied to that completed callback turn; this is the subsequent activation turn already contemplated by your activation_receipt.json.
Exact scope: original unchanged upstream_naive.run_upstream_cpa with signed_baseline.CPA_CONFIG, CUDA Adam lr0.00125000 iterations per9 center/randomized inputs, zero FastICA; same authenticated INT4 packet/noise seeds; center FIA25000,8 members FIA5000, new PUBLIC top3 to total25000;125000 FIA updates;12600s/12GiB. Preserve effective legacy loss behavior, frozen sources, input hashes, raw checkpoint/resume/export semantics and private boundary. Finish the preregistered17-set offline comparison and saved-matching baseline/slide PNGs in the immutable plan. Do not change scope, add experiments, or reuse earlier-method sources/images as new output.
Acknowledge activation in the existing schedule/claim records. A new launch must have an actual persistent wrapper PID/start and one model-free exit callback to this same Executor. Verify one startup receipt, then END WITHOUT MODEL POLLING. On completion send one final result to existing Planner01a0a799-d62c-7ab0-9c2a-628acf6d2c95. Originating user thread01a0a7ab-fa58-7d22-ac52-3247b1dd2255. No new AI session, model/binding changes, plan version increment, or original delivery-ledger alteration.
"""
entry = {"task_id": task, "plan_version": 1, "event": "ACTIVATE_EXISTING_DEFERRED_TASK",
         "state": "PENDING", "to": thread, "pid": pid, "started": identity["CreationDate"],
         "plan_sha256": expected_hash,
         "parent_audit_sha256": hashlib.sha256(parent_audit_bytes).hexdigest(),
         "original_delivery_receipt": original_delivery.get("receipt"),
         "authorization": "existing explicit user experiment request plus confirmed original CPA25000 choice",
         "research_process_started_by_planner": False, "original_delivery_unchanged": True,
         "time": datetime.now(timezone.utc).isoformat()}
with relay_lock(runtime_root / "bridge.lock"):
    if receipt_path.exists():
        fail("Activation event already reserved; do not resend")
    if active.read_bytes() != snapshot or read_json(pending_path, {}).get("status") != pending["status"]:
        fail("Plan or schedule changed before reservation")
    with receipt_path.open("x", encoding="utf-8") as handle:
        json.dump(entry, handle, ensure_ascii=False, indent=2)
    (folder / "activation_notice.txt").write_text(notice, encoding="utf-8")
executable = Path(os.environ["LOCALAPPDATA"]) / "Programs/OpenAI/Codex/bin/codex.exe"
try:
    if process_identity(pid) != identity or active.read_bytes() != snapshot:
        raise RuntimeError("Identity/handoff changed immediately before activation queue")
    result = subprocess.run([str(executable), "queue", "--thread", thread, "--message", notice],
                            cwd=root, capture_output=True, timeout=30,
                            creationflags=subprocess.CREATE_NO_WINDOW)
    (folder / "activation_stdout.log").write_bytes(result.stdout)
    (folder / "activation_stderr.log").write_bytes(result.stderr)
    entry.update(state="QUEUED" if result.returncode == 0 else "FAILED", exit_code=result.returncode,
                 receipt=result.stdout.decode("utf-8", errors="replace").strip(),
                 error=result.stderr.decode("utf-8", errors="replace").strip())
except Exception as exc:
    entry.update(state="DELIVERY_UNCONFIRMED", error=str(exc))
entry["finished_at"] = datetime.now(timezone.utc).isoformat()
write_json(receipt_path, entry)
print(json.dumps({k:entry.get(k) for k in ["task_id","event","state","receipt","error"]}, ensure_ascii=False))
if entry["state"] != "QUEUED":
    raise SystemExit(1)
