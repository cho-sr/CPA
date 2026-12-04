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

task = "CPA_SIGNED_INT8_RANDOMIZED8_FIA_20260917"
thread = "01a0a799-f1ce-7b31-8c46-b4ddef40aeab"
pid = 14236
started_ms = 1789518279030
expected_hash = "318a67e7e62a021ea73865cc2917e909c78810b1505509d131563f9bb0388092"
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
if any(fields.get(k) != v for k, v in required.items()) or fields.get("USER_EXECUTION_AUTHORIZATION") != "EXPLICIT_USER_INT8_RANDOMIZED_DEQUANTIZATION_20260917":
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

notice = f"""[CPA explicit INT8 randomized-dequantization experiment | {task} v1]
Recipient: existing user-designated Luna/xhigh Executor {thread}, PID {pid}.
Active handoff: {active}
Immutable snapshot: {folder / 'handoff.md'}
SHA256 before claim: {expected_hash}
The user requested trying randomized dequantization at INT8 and asked how many samples. Planner selected exactly eight sampled matrices for this first bounded comparison. Read the WHOLE handoff; verify role/runtime/identity/hash/READY and claim. The complete isolated implementation, focused synthetic validation and one registered real comparison are authorized. Do not ask for duplicate approval or stop at a proposal.
Use the SAME archived six-FC B16/T10 raw update only in a separate sender conversion process to create a NEW deterministic per-tensor signed INT8 packet [-127,127]. No new local training. Preserve all old INT4 artifacts and protected/shared sources. Attack receives only public q/s and model/settings; report sender true-update consumption separately and honestly.
Exactly nine unchanged FastICA->GD4000 separation calls: one center baseline and eight cell-sampled matrices with the registered independent noise generators and public-only scale-preserving anchor. Each matrix has its own whitening shared across its two ICA stages. Match member signed features to center baseline by absolute-cosine Hungarian, sign and row-norm matching; average all eight and THEN take exact abs. No source selection or private alignment. Exact boundary, anchor, sampler, seeds and validation rules are in the handoff; do not use hardcoded INT4 helpers as INT8.
Run exactly two unchanged Direct FIA25000 inversions with the same seed42 initialization: center target and averaged8 target. No member FIA, cell optimization, image-update replay, label search, generator, extra samples/arms/seeds, tuning or continuation. Actual-image cell feasibility is NOT_EVALUATED.
Freeze both 16-image candidates and pass all public/integrity gates before one canonical-runtime x-only offline comparison and aligned PNG. No private feedback enters attack. New INT8 baseline is the scientific control; old INT4 prefix/metric reproduction is not required.
Budget90 minutes real sender/separation/two FIA/evaluation,12GiB CUDA allocated; develop and run focused synthetic validation first. Historical timing suggests70-80 minutes, not a guarantee. Sequential hidden persistent wrapper; one verified non-model exit callback to existing Executor; one startup receipt and END turn. No polling/new agents. Avoid UTF8 BOM callback issue; do not rebind peers.
Write final report, execution summary and integrity under the task result folder, send one completion/partial result to existing Planner thread01a0a799-d62c-7ab0-9c2a-628acf6d2c95 (PID24972), and end. Preserve completed successful stages if ordinary reporting repairs are needed.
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
