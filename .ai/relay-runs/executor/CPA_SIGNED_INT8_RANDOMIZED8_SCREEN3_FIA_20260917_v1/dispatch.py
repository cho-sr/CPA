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

task = "CPA_SIGNED_INT8_RANDOMIZED8_SCREEN3_FIA_20260917"
thread = "01a0a799-f1ce-7b31-8c46-b4ddef40aeab"
pid = 14236
started_ms = 1789518279030
expected_hash = "7a9b09314f77458e1526cd318d99bef427633567f042cac975c5dfea341b5c4b"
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
current_plan = header((root / ".ai/EXECUTION_HANDOFF.md").read_bytes())
if current_plan.get("TASK_ID") != "CPA_SIGNED_INT8_RANDOMIZED8_FIA_20260917":
    fail("Parent task changed before steering delivery; no queue")
if current_plan.get("CLAIMED_BY") not in (thread, "NONE"):
    fail("Parent has a different owner; no queue")
snapshot = active.read_bytes()
if hashlib.sha256(snapshot).hexdigest() != expected_hash or archive_plan.read_bytes() != snapshot:
    fail("Handoff changed since preparation; inspect before delivery")
fields = header(snapshot)
required = {"TASK_ID": task, "PLAN_VERSION": "1", "STATUS": "READY", "ASSIGNED_ROLE": "CODEX_EXECUTOR", "REQUIRED_MODEL": "gpt-5.6-luna", "REQUIRED_REASONING_EFFORT": "xhigh", "CLAIMED_BY": "NONE"}
if any(fields.get(k) != v for k, v in required.items()) or fields.get("USER_EXECUTION_AUTHORIZATION") != "EXPLICIT_USER_EIGHT_ICA_FIA5000_TOP3_TO25000_20260917":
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

notice = f"""[CPA USER STEERING: eight FIA5000 prefixes, public top3 to total25000 | {task} v1]
Recipient: existing user-designated Luna/xhigh Executor {thread}, PID {pid}.
NEW READY HANDOFF: {active}
Immutable delivery snapshot: {folder / 'handoff.md'}
SHA256: {expected_hash}
The user replaced feature averaging: "ICA? 8? ??? FIA?? 5?iter?? top3? 25k ??" and explicitly chose "?? ?? ?? + 0.1???? TV ??? ?? ?" for public top3 selection. This is NEW explicit user steering, not a request to repeat successful work or a question awaiting more approval. Read the WHOLE new handoff and inherited immutable parent plan.
Planner has NOT overwritten your claimed RUNNING .ai/EXECUTION_HANDOFF.md. You own the parent transition: verify actual process/state, preserve/archive parent handoff/evidence, correct its status truthfully and adopt this new READY plan into the active handoff before executing it. Serialize with any parent repair already underway; never launch competing wrappers. Reuse compatible completed observation/separation/center artifacts after authentication. Do NOT launch the superseded averaged-feature FIA.
At Planner's status check parent wrapper19124 had already exited1: sender CLI passed unexpected keyword 'command' to collect(), before collection or ICA/FIA. Preserve logs and repair isolated actual parser/main dispatch with focused coverage. New registration/output roots preserve failed-parent provenance. Do not treat this ordinary implementation failure as requiring duplicate user permission.
Exactly eight randomized members plus center use the same INT8 packet/cell sampler/seeds and unchanged FastICA->GD4000. Permutation/sign-align member sources to public center reference for common slot initialization, preserve native row magnitudes, no averaging. Run each member FIA5000, then freeze top3 by POST5000 full public FIA loss (feature cosine distance+.1 normalized TV), tie by member index. No private image metrics or oracle selection.
Construct the original Direct optimizer with a25000-step cosine horizon FROM STEP0. Save raw image+Adam+scheduler/RNG/config/target states at5000. Continue only top3 for20000 MORE steps to total25000. Never reset/reinitialize optimizer/schedule or resume from clamped pixels. Preserve all eight prefix checkpoints. Validate split-vs-continuous resume semantics with focused synthetic original-Direct integration before the real run.
Center baseline still reaches25000 and is excluded from the top3 race. Total FIA budget125000 updates including center. Save center5000/25000, all eight member5000, and three selected25000 outputs; private evaluation only after frozen selection and all public gates. Keep all selected outcomes, no private best-of3 or image averaging. Actual-image cell feasibility remains NOT_EVALUATED.
New cap210 minutes/3.5h real compute,12GiB CUDA allocated; prior rate suggests about3h, not a guarantee. New required tests/isolated adapters are authorized; protected core/FIA/model/input artifacts unchanged. Read exact stage/data/metric rules in the handoff.
Prepare one complete hidden persistent wrapper; one verified non-model process-exit callback; one startup receipt then END. No polling/new agents. Send ONE final result to existing Planner thread01a0a799-d62c-7ab0-9c2a-628acf6d2c95 (PID24972) after required outputs exist, then end.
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
