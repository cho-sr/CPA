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

notice = f"""[CPA user-authorized DEFERRED INT4 original GD-only ICA | {task} v1]
Recipient: existing Luna/xhigh Executor {thread}, PID {pid}.
READY SIDECAR: {active}
Immutable snapshot: {folder / 'handoff.md'}
SHA256: {expected_hash}
The user explicitly requested the ORIGINAL gradient-only ICA method at4bit AFTER the current experiment completes. Read the full handoff. Planner interprets the original method as unchanged upstream_naive.run_upstream_cpa with signed_baseline.CPA_CONFIG: CUDA, identity initialization, Adam lr0.001,25000 iterations, original whitening/priors, ZERO FastICA. This is a whole-separator comparison, not a FastICA-initialization-only ablation. An optional clarification was offered; respect any later explicit user correction, never run both alternatives.
Keep the current CPA_SIGNED_BITS7654_RECOVERY_20260918 and its active4bit run intact. This new task is DEFERRED until that parent's public/evaluation/integrity/final-report completion. Persist its pending schedule and activation receipt now, use the already-registered parent exit callback or one necessary exact-identity OS exit notice, and END without model polling. Do not launch this research concurrently or overwrite the RUNNING handoff. Parent process exit alone does not establish success. Ordinary authorized parent repairs retain priority; unrecoverable parent failure blocks this successor.
After parent success, adopt the new plan and execute one isolated4bit condition: reuse the exact public packet and all9 center/randomized input hashes; original CPA GD25000 for each; same eight noise seeds/alignment; center FIA25000 plus eight member FIA5000, public score feature-distance+0.1TV, NEW top3 continuing20000 to total25000. Exactly125000 new FIA updates. No generator, cell replay, labels, extra seeds/arms, tuning or previous-method source/image reuse. Preserve the original implementation's effective zero negentropy and inactive feature-TV rather than silently fixing them.
Implement the isolated adapter/gate and focused synthetic validation as authorized, respecting all frozen sources. Preserve proven raw-checkpoint continuation/export repair semantics. Budget12600 seconds and12GiB. Finish one private-x-only canonical comparison of13 new frozen sets plus4 parent final controls, reproduce controls within2e-8, report the predeclared contrasts, and generate baseline-inclusive/contact and3840x2160 slide PNGs from stored matching. No private feedback enters selection or optimization.
This later explicit user request authorizes this successor despite the older parent's no-further-experiment closing instruction. It does not authorize any other work. Verify one launch/exit-callback receipt then END. On completion deliver one truthful final result to existing Planner01a0a799-d62c-7ab0-9c2a-628acf6d2c95. Originating user thread01a0a7ab-fa58-7d22-ac52-3247b1dd2255. Do not alter shared bindings or start an AI session.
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
