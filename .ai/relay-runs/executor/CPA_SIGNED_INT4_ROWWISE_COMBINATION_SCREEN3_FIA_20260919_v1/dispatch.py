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

task = "CPA_SIGNED_INT4_ROWWISE_COMBINATION_SCREEN3_FIA_20260919"
thread = "01a0a799-f1ce-7b31-8c46-b4ddef40aeab"
pid = 14236
started_ms = 1789518279030
expected_hash = "5b8917927cc7520da4d31226d7113c9e37fe2258a205925bd948983835e38a59"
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
if (parent_fields.get("TASK_ID") != "CPA_SIGNED_INT4_GDONLY_SCREEN3_FIA_20260918"
        or parent_fields.get("STATUS") != "COMPLETED"):
    fail("Active parent changed; no queue")
snapshot = active.read_bytes()
if hashlib.sha256(snapshot).hexdigest() != expected_hash or archive_plan.read_bytes() != snapshot:
    fail("Handoff changed since preparation; inspect before delivery")
fields = header(snapshot)
required = {"TASK_ID": task, "PLAN_VERSION": "1", "STATUS": "READY", "ASSIGNED_ROLE": "CODEX_EXECUTOR", "REQUIRED_MODEL": "gpt-5.6-luna", "REQUIRED_REASONING_EFFORT": "xhigh", "CLAIMED_BY": "NONE"}
if any(fields.get(k) != v for k, v in required.items()) or fields.get("USER_EXECUTION_AUTHORIZATION") != "EXPLICIT_USER_INT4_ROWWISE_FASTICA_GDICA_EXPERIMENT_20260919":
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

notice = f"""[CPA user-authorized INT4 ROW-WISE FastICA+GD4000 experiment | {task} v1]
Recipient: existing CODEX_EXECUTOR Luna/xhigh {thread}, PID {pid}.
READY PLAN: {active}
Immutable snapshot: {folder / 'handoff.md'}
SHA256: {expected_hash}
The user explicitly requested a4bit row-wise experiment using FastICA followed by gradient-descent ICA. They asked the random sample count; Planner confirmed8 random members plus1 center, same screen3 FIA procedure. This is authorized for implementation, meaningful synthetic checks, real execution, offline comparison and slides. No new approval is needed.
The current GD-only task is COMPLETED. Archive its active handoff, adopt and claim this new READY plan, implement/validate and LAUNCH immediately when gates pass. This is not a deferred scheduling-only job. Recheck no duplicate/current research owner first. Do not stop after merely registering a pending schedule.
Read the full handoff. New signed deterministic nearest-even INT4 row-wise codec: q[-7,7], CPU FP32 s_r=max_j(abs(G[r,j]))/7 for each original FC weight row. All3 weight matrices use their axis0 rows; each bias VECTOR remains1 group, not1 scale per scalar. Zero rows q0/s1. Separate sender reuses the authenticated SAME archived raw six-FC delta, no new local training or requantization of old packets. Report36780 scale bytes versus24; physical int8 storage is not packed4 bandwidth. Attack sees only the new public q/scales.
Row sampler:8 unchanged member seeds, CPU FP64 uniform interpolation to exact FP32 code cells, finite row caps, ONE PUBLIC EXTREMAL ANCHOR PER NONZERO ROW, zero rows remain zero, chunk_rows32. Verify all fixed codes AND all row scales for every sampled matrix; exact batched bounds must match scalar reference. Center is exact plain q*s[:,None] in raw delta units. No row normalization/q-only ICA, no historical stochastic/affine packet substitution.
Use unchanged signed_combination_ica.separate_observation CPU FP32 threads1: FastICA max200 tol1e-6 then plain SGD4000 lr0.001 with the existing4 priors. This is NOT original CPA Adam25000.9 separations, native signed sources[16,25088], public permutation/sign-only alignment to the new center, exact abs targets. Same Direct FIA25000 cosine horizon from construction: center25000,8 member5000, NEW public top3 by feature-distance+0.1TV to total25000; exactly125000 new FIA updates. No averaging/generator/cell replay/labels/tuning/extra seeds.
Use new isolated codec/sampler/runner/gate/report files; preserve all existing shared/protected sources and old artifacts. Validate row broadcast/ties/caps/zero groups/packet bytes, CLI dispatch, raw resume/export, final registration transitions and real PNG HWC axes/baseline columns on small fixtures BEFORE real work. Reuse successful staged FIA repair behavior.12600seconds/12GiB real-work cap. Saved successful optimizer trajectories must never restart to fix reporting.
Compare13 new frozen sets plus4 archived TENSOR-SCALE FastICA+GD4000 final controls, canonical seed42/threads1 x-only evaluation after public gate, unchanged2e-8 control reproduction tolerance. Primary contrast row-wise center vs tensor-scale center; report secondary rank1 contrasts. Generate saved-matching contact sheets and five3840x2160 overview/detail PNGs+ZIP. No private feedback into the attack.
Prepare full persistent wrapper, launch hidden, verify actual PID/start and1 model-free exit callback to this SAME Executor, then END without polling/new agents. Finish authorized saved-artifact repairs on completion and deliver1 truthful final result to Planner01a0a799-d62c-7ab0-9c2a-628acf6d2c95, originating user thread01a0a7ab-fa58-7d22-ac52-3247b1dd2255. Preserve shared bindings/model settings and do not start follow-on experiments.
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
