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

task = "CPA_SIGNED_E2E_H1_NOFIA_FINALIZE_20260916"
thread = "01a0a799-f1ce-7b31-8c46-b4ddef40aeab"
pid = 14236
started_ms = 1789518279030
expected_hash = "d955276431501e4d965d2cff609b5ffd5c67839e915e244eba0a86a06047ac1f"
folder = Path(__file__).resolve().parent
runtime_root = folder.parent
active = root / ".ai/EXECUTION_HANDOFF.md"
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
snapshot = active.read_bytes()
if hashlib.sha256(snapshot).hexdigest() != expected_hash or archive_plan.read_bytes() != snapshot:
    fail("Handoff changed since preparation; inspect before delivery")
fields = header(snapshot)
required = {"TASK_ID": task, "PLAN_VERSION": "1", "STATUS": "READY", "ASSIGNED_ROLE": "CODEX_EXECUTOR", "REQUIRED_MODEL": "gpt-5.6-luna", "REQUIRED_REASONING_EFFORT": "xhigh", "CLAIMED_BY": "NONE"}
if any(fields.get(k) != v for k, v in required.items()) or fields.get("USER_EXECUTION_AUTHORIZATION") != "EXPLICIT_PRIOR_USER_GO_H1_ABLATION_INCLUDES_REPAIR_AND_FINAL_EVALUATION_20260916":
    fail("Task/version/role/runtime/authorization/claim contract mismatch")
planner = read_json(root / ".ai/relay-runs/visible/peers.json", {}).get("CODEX", {})
if planner.get("id") == thread or planner.get("pid") == pid:
    fail("Executor must differ from Planner")

key = f"{task}:v1"
entry = {"task_id": task, "plan_version": 1, "to": thread, "pid": pid,
         "started": identity["CreationDate"], "sha256": expected_hash, "state": "PENDING",
         "time": datetime.now(timezone.utc).isoformat(), "folder": str(folder),
         "runtime": {"model": "gpt-5.6-luna", "reasoning_effort": "xhigh", "queue_ready": True,
                     "evidence": f"logs_2.sqlite row {log[0]}; exact state/rollout/explicit execution role and live PID/start"},
         "transport": "codex queue exact existing Luna; scoped model-aware dispatch matching prior Luna deliveries; no model/binding changes",
         "role_instruction": role_instructions[-1]}
with relay_lock(runtime_root / "bridge.lock"):
    ledger = read_json(runtime_root / "deliveries.json", {})
    if key in ledger or (folder / "handoff.md").exists():
        fail("Delivery already reserved; no automatic retry")
    if active.read_bytes() != snapshot:
        fail("Handoff changed before reservation")
    (folder / "handoff.md").write_bytes(snapshot)
    ledger[key] = entry
    write_json(runtime_root / "deliveries.json", ledger)
    write_json(folder / "delivery.json", entry)

notice = f"""[CPA authorized remaining-work handoff | {task} v1]
Recipient: existing user-initialized Luna/xhigh Executor {thread}, PID {pid}.
This is routine repair and final evaluation within the user's previously authorized H1 FIA-removal ablation, not a new experiment.
Active handoff: {active}
Immutable snapshot: {folder / 'handoff.md'}
SHA256 before claim: {expected_hash}
Read the WHOLE handoff, verify role/runtime/identity/hash/READY, then claim it.
Planner found the endpoint authentication bug: _endpoint_profile adds seven reporting keys, while _same_profile requires exact root keys against an older canonical profile lacking them. This inevitably fails before comparing any numbers. Validate the complete canonical schema, keep all required fields and exact integer/bool checks, and report actual numerical differences. Do not bypass authentication or weaken float bounds.
Both old registration.json and integrity.json parse correctly as UTF-8 JSON; replace unsupported raw-marker authentication with actual structured provenance checks. Align the final comparison figure with the already computed Hungarian metric correspondence.
The existing new candidate hash is 5a20b87bf69473bf7696e46d9054c0f3d04a4c02f98ffde6ee3969374bf4e525. Preserve it, the control, all100-step logs/states/results and original failure evidence. Zero new optimizer steps are authorized. Do not call the original wrapper/run_ablation/_run_arm or restart training.
Implement the bounded validator/reporting repairs with meaningful regression tests, then finalize from the three SAVED candidate sets: x0, B_H1_high, C_H1_high_noFIA. Recompute only lost endpoint diagnostics, authenticate the archived control, and complete the originally authorized offline image evaluation after the public gate passes. Preserve the parent failed wrapper receipt and document finalization separately. No private labels or true updates, retuning, new arm or follow-up experiment.
Current parent inputs (10), protected sources (13), shared sources (5), and candidate hash were verified unchanged by Planner. This does not replace your full completion audit. A true mismatch still stops private evaluation with a detailed report.
Prior user permission already includes routine repairs and final evaluation; do not request duplicate permission or stop at proposing this fix. Follow WORK_MODE: no model polling; use one process-exit callback if backgrounded, ensure report files exist, send ONE final result notice to verified Planner thread01a0a799-d62c-7ab0-9c2a-628acf6d2c95 (currently PID24972), then end.
"""
(folder / "notice.txt").write_text(notice, encoding="utf-8")
executable = Path(os.environ["LOCALAPPDATA"]) / "Programs/OpenAI/Codex/bin/codex.exe"
try:
    if process_identity(pid) != identity or active.read_bytes() != snapshot:
        raise RuntimeError("Identity/handoff changed immediately before queue")
    result = subprocess.run([str(executable), "queue", "--thread", thread, "--message", notice],
                            cwd=root, capture_output=True, timeout=30,
                            creationflags=subprocess.CREATE_NO_WINDOW)
    (folder / "stdout.log").write_bytes(result.stdout)
    (folder / "stderr.log").write_bytes(result.stderr)
    entry.update(state="QUEUED" if result.returncode == 0 else "FAILED", exit_code=result.returncode,
                 receipt=result.stdout.decode("utf-8", errors="replace").strip(),
                 error=result.stderr.decode("utf-8", errors="replace").strip())
except Exception as exc:
    entry.update(state="DELIVERY_UNCONFIRMED", error=str(exc))
entry["finished_at"] = datetime.now(timezone.utc).isoformat()
with relay_lock(runtime_root / "bridge.lock"):
    ledger = read_json(runtime_root / "deliveries.json", {})
    ledger[key] = entry
    write_json(runtime_root / "deliveries.json", ledger)
    write_json(folder / "delivery.json", entry)
print(json.dumps({k: entry.get(k) for k in ("task_id", "state", "to", "receipt", "error")}, ensure_ascii=False))
if entry["state"] != "QUEUED":
    raise SystemExit(1)
