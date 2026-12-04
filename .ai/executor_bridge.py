"""Send an approved handoff to one existing designated Executor CLI."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import sqlite3
import subprocess
import sys
import uuid

from relay import ROOT, RelayError, relay_lock
from visible_bridge import (ProcessUnavailable, check_peer, deliver_codex, process_identity,
                            read_json, write_json)

RUNTIME = ROOT / ".ai/relay-runs/executor"
HANDOFF = ROOT / ".ai/EXECUTION_HANDOFF.md"


def now():
    return datetime.now(timezone.utc).isoformat()


def header(data):
    result = {}
    for key, value in re.findall(r"^([A-Z][A-Z0-9_]*):[ \t]*(.*)$",
                                 data.decode("utf-8-sig").split("\n## ", 1)[0], re.M):
        if key in result:
            raise RelayError(f"Duplicate handoff field: {key}")
        result[key] = value.strip()
    return result


def required_runtime(fields):
    model = fields.get("REQUIRED_MODEL", "").strip()
    effort = fields.get("REQUIRED_REASONING_EFFORT", "").strip().lower()
    # Keep compatibility with older handoffs while preferring exact model slugs.
    model = {"Astra": "gpt-6-astra"}.get(model, model)
    if not re.fullmatch(r"[A-Za-z0-9._-]+", model):
        raise RelayError("The handoff must specify a concrete REQUIRED_MODEL.")
    if effort not in {"low", "medium", "high", "xhigh", "max", "ultra"}:
        raise RelayError("The handoff has an invalid REQUIRED_REASONING_EFFORT.")
    return model, effort


def parse_runtime_log(body):
    """Extract model/effort from old ThreadSettings and current turn logs."""
    patterns = (
        (r'settings: Settings \{ model: "([^"]+)".*?reasoning_effort: Some\((\w+)\)', re.S),
        (r'model=([A-Za-z0-9._-]+).*?codex\.turn\.reasoning_effort=([A-Za-z]+)', re.S),
        (r'model="([^"]+)".*?effort=Some\((\w+)\)', re.S),
    )
    for pattern, flags in patterns:
        match = re.search(pattern, body or "", flags)
        if match:
            return match.group(1), match.group(2).lower()
    return None


def managed_daemon_identity(peer):
    """Find the managed app server parented by this exact existing terminal."""
    command = (
        "[Console]::OutputEncoding=[System.Text.UTF8Encoding]::new($false); "
        f"Get-CimInstance Win32_Process -Filter 'ParentProcessId={int(peer['pid'])}' | "
        "Select-Object ProcessId,ParentProcessId,Name,CommandLine | ConvertTo-Json -Compress"
    )
    result = subprocess.run(
        ["powershell.exe", "-NoProfile", "-Command", command], capture_output=True,
        timeout=15, creationflags=subprocess.CREATE_NO_WINDOW,
    )
    if result.returncode:
        raise RelayError("Cannot verify the terminal's managed app-server process.")
    records = json.loads(result.stdout.decode("utf-8-sig").strip() or "[]")
    if isinstance(records, dict):
        records = [records]
    matches = [item for item in records
               if item.get("Name", "").lower() == "codex.exe"
               and item.get("ParentProcessId") == peer["pid"]
               and re.search(r"\bapp-server\s+--listen\s+unix://\s+--managed-daemon\b",
                             item.get("CommandLine") or "")]
    if len(matches) != 1:
        raise RelayError("Expected one managed app server owned by the pinned terminal.")
    identity = process_identity(matches[0]["ProcessId"])
    if identity["Name"].lower() != "codex.exe":
        raise RelayError("The terminal's app-server process identity changed.")
    return {"pid": identity["ProcessId"], "started": identity["CreationDate"]}


def runtime_process(peer, thread):
    """Accept daemon-backed TUIs only with persisted TUI and process evidence."""
    if not thread or thread[4] == "cli":
        return peer
    if thread[4] != "vscode":
        raise RelayError("The bound thread is not an interactive CLI in this workspace.")
    try:
        with Path(thread[3]).open(encoding="utf-8-sig") as stream:
            first = json.loads(stream.readline())
        meta = first.get("payload", {})
        cwd = os.path.normcase(os.path.abspath(meta.get("cwd", "").removeprefix("\\\\?\\")))
        valid = (first.get("type") == "session_meta" and meta.get("id") == peer["id"]
                 and meta.get("originator") == "codex-tui"
                 and cwd == os.path.normcase(str(ROOT)))
    except (OSError, ValueError, TypeError):
        valid = False
    if not valid:
        raise RelayError("Non-CLI thread lacks matching codex-tui session provenance.")
    daemon = managed_daemon_identity(peer)
    # A replacement daemon must never silently inherit an established binding.
    pinned = peer.get("runtime_process")
    if pinned and pinned != daemon:
        raise RelayError("The bound managed app-server process changed; re-verify the session.")
    return daemon


def runtime_settings(peer, expected_model=None, expected_effort=None):
    """Read local CLI evidence, including settings of a not-yet-persisted empty TUI."""
    check_peer(peer, "codex.exe")
    codex_dir = Path(os.environ.get("CODEX_HOME", str(Path.home() / ".codex")))
    with sqlite3.connect((codex_dir / "state_5.sqlite").as_uri() + "?mode=ro", uri=True) as connection:
        thread = connection.execute(
            "SELECT cwd, model, reasoning_effort, rollout_path, source FROM threads WHERE id=?",
            (peer["id"],),
        ).fetchone()
    if thread:
        cwd = os.path.normcase(os.path.abspath(thread[0].removeprefix("\\\\?\\")))
        if cwd != os.path.normcase(str(ROOT)):
            raise RelayError("The bound thread is not in this workspace.")
    runtime = runtime_process(peer, thread)
    db = codex_dir / "logs_2.sqlite"
    with sqlite3.connect(db.as_uri() + "?mode=ro", uri=True) as connection:
        rows = connection.execute(
            "SELECT id, ts, feedback_log_body FROM logs "
            "WHERE thread_id=? AND process_uuid LIKE ? "
            "AND feedback_log_body IS NOT NULL ORDER BY id DESC LIMIT 500",
            (peer["id"], f"pid:{runtime['pid']}:%"),
        ).fetchall()
    started_match = re.search(r"Date\((\d+)\)", runtime["started"])
    if not started_match:
        raise RelayError("The bound process has an invalid creation-time identity.")
    started_ms = int(started_match.group(1))
    for row in rows:
        if row[1] * 1000 < started_ms:
            continue
        parsed = parse_runtime_log(row[2])
        if not parsed:
            continue
        settings = {"model": parsed[0], "reasoning_effort": parsed[1],
                    "evidence": f"logs_2.sqlite row {row[0]}", "checked_at": now(),
                    "queue_ready": bool(thread and Path(thread[3]).is_file())}
        if runtime is not peer:
            settings.update(runtime_process=runtime, session_originator="codex-tui",
                            stored_source=thread[4])
        if thread and (thread[1], thread[2]) != (settings["model"],
                                                   settings["reasoning_effort"]):
            raise RelayError("Stored thread settings and runtime evidence differ; verify the active CLI.")
        if expected_model and settings["model"] != expected_model:
            raise RelayError(f"Executor model mismatch: expected {expected_model}; "
                             f"found {settings['model']}.")
        if expected_effort and settings["reasoning_effort"] != expected_effort:
            raise RelayError(f"Executor reasoning mismatch: expected {expected_effort}; "
                             f"found {settings['reasoning_effort']}.")
        return settings
    raise RelayError("Cannot verify the existing Executor CLI runtime. Do not guess or switch sessions.")


def bind(thread_id, pid):
    identity = process_identity(pid)
    if identity["Name"].lower() != "codex.exe":
        raise RelayError("The specified PID is not Codex.")
    peer = {"id": str(uuid.UUID(thread_id)), "pid": pid,
            "started": identity["CreationDate"], "role": "CODEX_EXECUTOR", "cwd": str(ROOT)}
    planner = read_json(ROOT / ".ai/relay-runs/visible/peers.json", {}).get("CODEX", {})
    if peer["id"] == planner.get("id") or peer["pid"] == planner.get("pid"):
        raise RelayError("This is the planner binding; it cannot be the executor.")
    expected_model, expected_effort = required_runtime(header(HANDOFF.read_bytes()))
    peer.update(runtime_settings(peer, expected_model, expected_effort))
    with relay_lock(RUNTIME / "bridge.lock"):
        old = read_json(RUNTIME / "peer.json")
        if old and old != peer and old.get("id") != peer["id"]:
            try:
                check_peer(old, "codex.exe")
            except ProcessUnavailable:
                history = read_json(RUNTIME / "binding_history.json", [])
                history.append({"time": now(), "previous": old, "replacement": peer,
                                "reason": "previous process no longer exists"})
                write_json(RUNTIME / "binding_history.json", history)
            else:
                raise RelayError("A different live executor is already bound; inspect it before replacing the binding.")
        write_json(RUNTIME / "peer.json", peer)
    return peer


def send(peer, task_id, version):
    snapshot = HANDOFF.read_bytes()
    fields = header(snapshot)
    expected_model, expected_effort = required_runtime(fields)
    settings = runtime_settings(peer, expected_model, expected_effort)
    if not settings["queue_ready"]:
        raise RelayError("The CLI has no saved first conversation yet. Enter its role message in that existing window first.")
    required = {"TASK_ID": task_id, "PLAN_VERSION": str(version), "STATUS": "READY",
                "ASSIGNED_ROLE": "CODEX_EXECUTOR", "CLAIMED_BY": "NONE"}
    for key, expected in required.items():
        if fields.get(key) != expected:
            raise RelayError(f"Expected {key}: {expected}; found {fields.get(key)}. No delivery.")
    if not fields.get("USER_EXECUTION_AUTHORIZATION", "").startswith("EXPLICIT_"):
        raise RelayError("The handoff must record explicit user authorization for this scope.")
    if not re.fullmatch(r"[A-Za-z0-9_-]+", task_id) or version < 1:
        raise RelayError("Invalid task ID or plan version.")
    key = f"{task_id}:v{version}"
    digest = hashlib.sha256(snapshot).hexdigest()
    folder = RUNTIME / f"{task_id}_v{version}"
    with relay_lock(RUNTIME / "bridge.lock"):
        ledger = read_json(RUNTIME / "deliveries.json", {})
        if key in ledger:
            raise RelayError(f"Delivery already attempted: {key}. Check the receipt; no automatic resend.")
        if HANDOFF.read_bytes() != snapshot:
            raise RelayError("Handoff changed during preparation; read the new version first.")
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "handoff.snapshot.md").write_bytes(snapshot)
        entry = {"task_id": task_id, "plan_version": version, "to": peer["id"],
                 "pid": peer["pid"], "sha256": digest, "state": "PENDING", "time": now(),
                 "runtime": settings, "folder": str(folder)}
        ledger[key] = entry
        write_json(RUNTIME / "deliveries.json", ledger)
    notice = (
        "[CPA execution handoff to the user's existing designated Executor CLI]\n"
        "SESSION_ROLE: CODEX_EXECUTOR\n"
        f"Recipient thread: {peer['id']}; PID: {peer['pid']}\n"
        f"Workspace: {ROOT}\nTASK_ID: {task_id}\nPLAN_VERSION: {version}\n"
        f"Handoff: {HANDOFF}\nSnapshot SHA256: {digest}\n"
        f"Runtime verification: {settings['evidence']} "
        f"({settings['model']} / {settings['reasoning_effort']}).\n"
        "The user requested repair of delivery to this already-open execution CLI. Read AGENTS.md "
        "and its required files, including .ai/THREE_CLI_ROLES.md and the FULL handoff. "
        "The handoff records the user's prior explicit scope authorization; this courier notice "
        "does not expand it. Earlier NO_TASK/manual-only statements describe old setup status; "
        "the current handoff is authoritative. Verify your identity, actual settings, task/version, "
        "the snapshot hash BEFORE editing, and that the job is READY/unclaimed. Then claim it "
        "with your thread ID, mark RUNNING and show acknowledgement in this existing visible CLI. "
        "Complete ONLY the authorized scope and record real results. Do not take NEXT: CODEX "
        "planner turns, create another AI session, or repeat an already claimed job. "
        "A utility-only handoff authorizes only its specified utility work; it does not "
        "authorize a full experiment. Respect every exclusion in the current handoff. "
        "If scope or identity does not match, report the mismatch instead of executing. "
        "Write claim/status/results to the handoff and its specified output directory; preserve "
        "the plan and FIXED_CONSTRAINTS. Do not ask again for authorization already recorded "
        "for the same scope. Queue acceptance alone is not proof you started."
    )
    (folder / "notice.txt").write_text(notice, encoding="utf-8")
    try:
        check_peer(peer, "codex.exe")
        receipt = deliver_codex(peer, notice, folder)
        entry.update(state="QUEUED", exit_code=0, receipt=receipt, error="")
    except (OSError, subprocess.TimeoutExpired, RelayError) as error:
        entry.update(state="DELIVERY_UNCONFIRMED", error=str(error))
    entry["finished_at"] = now()
    with relay_lock(RUNTIME / "bridge.lock"):
        ledger = read_json(RUNTIME / "deliveries.json", {})
        ledger[key] = entry
        write_json(RUNTIME / "deliveries.json", ledger)
    return entry


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--bind", action="store_true")
    action.add_argument("--status", action="store_true")
    action.add_argument("--send", action="store_true")
    parser.add_argument("--thread")
    parser.add_argument("--pid", type=int)
    parser.add_argument("--task-id")
    parser.add_argument("--plan-version", type=int)
    args = parser.parse_args()
    try:
        if args.bind:
            if not args.thread or not args.pid:
                raise RelayError("--bind requires the exact --thread and --pid verified for this workspace.")
            output = bind(args.thread, args.pid)
        else:
            peer = read_json(RUNTIME / "peer.json")
            if not peer:
                raise RelayError("No executor is bound. Verify the existing designated Executor CLI first.")
            if args.status:
                fields = header(HANDOFF.read_bytes())
                expected_model, expected_effort = required_runtime(fields)
                output = {"peer": peer,
                          "current_runtime": runtime_settings(peer, expected_model,
                                                              expected_effort),
                          "handoff": fields,
                          "deliveries": read_json(RUNTIME / "deliveries.json", {})}
            else:
                if not args.task_id or args.plan_version is None:
                    raise RelayError("--send requires --task-id and --plan-version.")
                output = send(peer, args.task_id, args.plan_version)
        print(json.dumps(output, ensure_ascii=False, indent=2))
        return 0 if output.get("state", "QUEUED") == "QUEUED" else 1
    except (RelayError, OSError, sqlite3.Error, ValueError) as error:
        print(f"Executor bridge: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
