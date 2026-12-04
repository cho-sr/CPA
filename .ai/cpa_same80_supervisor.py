"""Task-specific, non-model recovery supervisor for the approved Same80 run."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import ctypes
from ctypes import wintypes
import hashlib
from importlib import metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from typing import Any, Iterator


TASK_ID = "CPA_SAME80_BITS87654_R100_SCREEN3_20260926"
PLAN_VERSION = 1
ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT / "quantization_aware_cpa"
PUBLIC = PROJECT / "results/same80_bits87654_R100_S5k_K3_F25k"
PRIVATE = PROJECT / "results_private/same80_bits87654_R100_S5k_K3_F25k"
CONFIG = PROJECT / "configs/same80_bits87654_R100_S5k_K3_F25k.json"
STATE_ROOT = ROOT / ".ai/relay-runs/supervisors" / TASK_ID
STATE_FILE = STATE_ROOT / "state.json"
CONTROL_FILE = STATE_ROOT / "control.json"
LOCK_FILE = STATE_ROOT / "supervisor.lock"
OWNER_FILE = STATE_ROOT / "supervisor_owner.json"
EVENTS_FILE = STATE_ROOT / "events.jsonl"
WATCH_LOCK_FILE = STATE_ROOT / "watchdog.lock"
WATCH_LOG = STATE_ROOT / "watchdog.log"
REPAIR_HANDOFF = ROOT / ".ai/execution-handoffs/CPA_SAME80_SCORE_REPAIR_20260926.md"
REPAIR_HANDOFF_SHA256 = "56fb37ce5f3bc06dc646782880b177ecd213bb49d1d75dedc87c9df258a738e5"
REPAIR_TRANSITION_FILE = STATE_ROOT / "reviewed_repair_transition.json"
REPAIR_VALIDATION_FILE = STATE_ROOT / "repair_validation.json"
REPAIR_RUNNER_FILE = PROJECT / "qacpa/run_same80_bits_r100.py"
REPAIR_RUNNER_KEY = REPAIR_RUNNER_FILE.resolve().as_posix()
REPAIR_SCHEMA = "CPA_SAME80_REVIEWED_REPAIR_TRANSITION_V1"
LEGACY_ATTESTATION_SCHEMA = "CPA_SAME80_REVIEWED_LEGACY_FIA_V1"
FOLLOWUP_REPAIR_ERRORS = {"KeyError: 'attestation_sha256'"}
PYTHON = Path("C:/miniconda/envs/DLG/python.exe")
PYTHONW = Path("C:/miniconda/envs/DLG/pythonw.exe")
LAUNCH_GUARD = PYTHON.parent / "Lib/site-packages/sitecustomize.py"
BACKOFF_SECONDS = (30, 120, 600)
MAX_RESTARTS = 3
MIN_FREE_BYTES = 8 * 1024**3
LOG_NAMES = ("worker.stdout.log", "worker.stderr.log")


class SupervisorError(RuntimeError):
    pass


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def canonical(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":")).encode("utf-8")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_json(path: Path, default: Any = None) -> Any:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return default


def atomic_json(path: Path, value: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    fd, temp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp, path)
    finally:
        try:
            os.unlink(temp)
        except FileNotFoundError:
            pass


def event(kind: str, **fields: Any) -> None:
    STATE_ROOT.mkdir(parents=True, exist_ok=True)
    record = {"at_utc": now(), "task_id": TASK_ID, "event": kind, **fields}
    with EVENTS_FILE.open("a", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def process_probe(pid: int) -> dict[str, Any] | None:
    """Return exact Windows PID/start/image evidence, or None if the process exited."""
    if os.name != "nt" or pid <= 0:
        return None
    k = ctypes.WinDLL("kernel32", use_last_error=True)

    class FILETIME(ctypes.Structure):
        _fields_ = [("low", wintypes.DWORD), ("high", wintypes.DWORD)]

    k.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    k.OpenProcess.restype = wintypes.HANDLE
    k.GetProcessTimes.argtypes = [wintypes.HANDLE] + [ctypes.POINTER(FILETIME)] * 4
    k.GetProcessTimes.restype = wintypes.BOOL
    k.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    k.WaitForSingleObject.restype = wintypes.DWORD
    k.QueryFullProcessImageNameW.argtypes = [wintypes.HANDLE, wintypes.DWORD,
                                             wintypes.LPWSTR, ctypes.POINTER(wintypes.DWORD)]
    k.QueryFullProcessImageNameW.restype = wintypes.BOOL
    k.CloseHandle.argtypes = [wintypes.HANDLE]
    handle = k.OpenProcess(0x1000 | 0x00100000, False, pid)
    if not handle:
        return None
    try:
        if k.WaitForSingleObject(handle, 0) != 0x102:
            return None
        times = [FILETIME() for _ in range(4)]
        if not k.GetProcessTimes(handle, *(ctypes.byref(t) for t in times)):
            return None
        ticks = (times[0].high << 32) | times[0].low
        created_ms = ticks // 10000 - 11644473600000
        buf = ctypes.create_unicode_buffer(32768)
        size = wintypes.DWORD(len(buf))
        image = None
        if k.QueryFullProcessImageNameW(handle, 0, buf, ctypes.byref(size)):
            image = buf.value
        return {"pid": int(pid), "created_ms": int(created_ms), "image": image}
    finally:
        k.CloseHandle(handle)


def _same_image(probe: dict[str, Any], expected: Path) -> bool:
    image = probe.get("image")
    if not image:
        return False
    try:
        return str(Path(image).resolve()).casefold() == str(expected.resolve()).casefold()
    except OSError:
        return False


@contextmanager
def exclusive_lock(path: Path) -> Iterator[None]:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    owner_path = OWNER_FILE if path.resolve() == LOCK_FILE.resolve() else path.with_name(f"{path.name}.owner.json")
    stream = path.open("a+b")
    stream.seek(0, os.SEEK_END)
    if stream.tell() == 0:
        stream.write(b"0")
        stream.flush()
    stream.seek(0)
    try:
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except (OSError, BlockingIOError) as exc:
        stream.close()
        raise SupervisorError("another supervisor invocation owns the durable lock") from exc
    probe = process_probe(os.getpid())
    atomic_json(owner_path, {"pid": os.getpid(), "created_ms": probe["created_ms"] if probe else None,
                             "acquired_at_utc": now(), "task_id": TASK_ID})
    try:
        yield
    finally:
        owner = read_json(owner_path, {}) or {}
        if owner.get("pid") == os.getpid():
            owner_path.unlink(missing_ok=True)
        if os.name == "nt":
            import msvcrt
            stream.seek(0)
            msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl
            fcntl.flock(stream.fileno(), fcntl.LOCK_UN)
        stream.close()


def _reviewed_repair_transition(identity: dict[str, Any]) -> dict[str, Any] | None:
    if not REPAIR_TRANSITION_FILE.is_file():
        return None
    transition = read_json(REPAIR_TRANSITION_FILE, {}) or {}
    code_hashes = identity.get("code_sha256", {})
    report = transition.get("validation_report", {})
    changes = transition.get("allowed_code_changes", {})
    change = changes.get(REPAIR_RUNNER_KEY, {}) if isinstance(changes, dict) else {}
    proof = transition.get("checkpoint_provenance", {})
    report_path = REPAIR_VALIDATION_FILE
    identity_sha = hashlib.sha256(canonical(identity)).hexdigest()
    runner_old = code_hashes.get(REPAIR_RUNNER_KEY)
    runner_new = sha256(REPAIR_RUNNER_FILE) if REPAIR_RUNNER_FILE.is_file() else None
    if (not isinstance(transition, dict)
            or transition.get("schema") != REPAIR_SCHEMA
            or transition.get("status") != "VALIDATED"
            or transition.get("task_id") != TASK_ID
            or transition.get("plan_version") != PLAN_VERSION
            or transition.get("amendment_id") != "CPA_SAME80_SCORE_REPAIR_20260926"
            or transition.get("authorization_handoff_sha256") != REPAIR_HANDOFF_SHA256
            or not REPAIR_HANDOFF.is_file() or sha256(REPAIR_HANDOFF) != REPAIR_HANDOFF_SHA256
            or transition.get("supervisor_registration_identity_sha256") != identity_sha
            or transition.get("config_sha256") != identity.get("config_sha256")
            or set(changes) != {REPAIR_RUNNER_KEY}
            or change.get("before_sha256") != runner_old
            or change.get("after_sha256") != runner_new
            or runner_new == runner_old
            or not isinstance(proof, dict)
            or proof.get("checkpoint_sha256") != "b40e114e85317563996bad4b8e923c6ed1ed0548a3d0034ac9d54d154c65e6ff"
            or report.get("path") != REPAIR_VALIDATION_FILE.relative_to(ROOT).as_posix()
            or not report_path.is_file()
            or sha256(report_path) != report.get("sha256")):
        raise SupervisorError("reviewed repair transition is missing, unauthenticated, or does not match this deployment")
    return transition


def validate_identity() -> dict[str, Any]:
    if not CONFIG.is_file() or not PUBLIC.is_dir() or not PRIVATE.is_dir():
        raise SupervisorError("task config or registered result roots are missing")
    cfg = json.loads(CONFIG.read_text(encoding="utf-8"))
    if cfg.get("task_id") != TASK_ID or cfg.get("plan_version") != PLAN_VERSION:
        raise SupervisorError("task/config identity changed")
    registration = read_json(PUBLIC / "registration.json")
    if not registration or registration.get("task_id") != TASK_ID or registration.get("packet_count") != 25:
        raise SupervisorError("public registration is absent or incomplete")
    identity = registration.get("identity")
    if not isinstance(identity, dict):
        raise SupervisorError("public registration identity is missing")
    if registration.get("status") not in {"PREPARED", "RUNNING", "PUBLIC_COMPLETED"}:
        raise SupervisorError("registration status is not resumable")
    code_hashes = identity.get("code_sha256")
    if not isinstance(code_hashes, dict) or not code_hashes:
        raise SupervisorError("registered code hash map is missing")
    repair_transition = _reviewed_repair_transition(identity)
    for filename, expected in code_hashes.items():
        if filename.startswith("runtime::"):
            package = filename.removeprefix("runtime::")
            try:
                installed = metadata.version(package)
            except metadata.PackageNotFoundError as exc:
                raise SupervisorError(f"registered runtime package is missing: {package}") from exc
            if installed != expected:
                raise SupervisorError(f"registered runtime version changed: {package}={installed}")
            continue
        path = Path(filename)
        actual_hash = sha256(path) if path.is_file() else None
        if (actual_hash != expected
                and not (repair_transition
                         and filename == REPAIR_RUNNER_KEY
                         and repair_transition["allowed_code_changes"][REPAIR_RUNNER_KEY]["after_sha256"] == actual_hash)):
            raise SupervisorError(f"registered code hash mismatch: {filename}")
    config_hash = sha256(CONFIG)
    if identity.get("config_sha256") != config_hash:
        raise SupervisorError("registered config hash mismatch")
    packets = registration.get("packets", [])
    wanted = {(b, batch) for b in (8, 7, 6, 5, 4) for batch in range(5)}
    actual = {(int(row.get("bits", -1)), int(row.get("batch_index", -1))) for row in packets}
    if len(packets) != 25 or actual != wanted:
        raise SupervisorError("registered packet coverage changed")
    for row in packets:
        b, batch = int(row["bits"]), int(row["batch_index"])
        rel = f"bit{b:02d}/batch{batch:02d}/observation"
        if row.get("packet_path", "").replace("\\", "/") != rel:
            raise SupervisorError(f"registered packet path changed: {b}/{batch}")
        folder = PUBLIC / f"bit{b:02d}" / f"batch{batch:02d}" / "observation"
        manifest_path = folder / "packet.json"
        manifest = read_json(manifest_path)
        if not manifest or sha256(manifest_path) != row.get("packet_sha256"):
            raise SupervisorError(f"packet manifest hash mismatch: {b}/{batch}")
        pident = manifest.get("packet_identity", {})
        if (pident.get("task_id") != TASK_ID or pident.get("bits") != b
                or pident.get("batch_index") != batch
                or pident.get("code_sha256") != identity.get("code_sha256")):
            raise SupervisorError(f"packet identity mismatch: {b}/{batch}")
        code_file = folder / manifest.get("codes_file", "")
        if (not code_file.is_file()
                or sha256(code_file) != manifest.get("codes_file_sha256")
                or row.get("codes_file_sha256") != manifest.get("codes_file_sha256")):
            raise SupervisorError(f"packet code hash mismatch: {b}/{batch}")
    private_manifest = read_json(PRIVATE / "private_manifest.json")
    if not private_manifest or private_manifest.get("task_id") != TASK_ID:
        raise SupervisorError("private source manifest identity mismatch")
    if (private_manifest.get("plan_version") != PLAN_VERSION
            or private_manifest.get("source_input_manifest_sha256")
            != identity.get("source_input_manifest_sha256")
            or private_manifest.get("same80_image_manifest_sha256")
            != identity.get("same80_image_manifest_sha256")):
        raise SupervisorError("private source identity differs from public registration")
    for path_key, hash_key in (("source_input_manifest", "source_input_manifest_sha256"),
                               ("same80_image_manifest", "same80_image_manifest_sha256")):
        source_path = Path(private_manifest.get(path_key, ""))
        if not source_path.is_file() or sha256(source_path) != private_manifest.get(hash_key):
            raise SupervisorError(f"private source artifact hash mismatch: {path_key}")
    for batch in private_manifest.get("source_batches", []):
        for path_key, hash_key in (("input_path", "input_sha256"),
                                   ("observation_path", "observation_sha256")):
            source_path = Path(batch.get(path_key, ""))
            if not source_path.is_file() or sha256(source_path) != batch.get(hash_key):
                raise SupervisorError(f"private batch source hash mismatch: {source_path}")
    reg_identity_sha = hashlib.sha256(canonical(identity)).hexdigest()
    checkpoint = Path(cfg.get("checkpoint_path", ""))
    if not checkpoint.is_file() or sha256(checkpoint) != cfg.get("checkpoint_sha256"):
        raise SupervisorError("registered model checkpoint hash mismatch")
    return {"task_id": TASK_ID, "plan_version": PLAN_VERSION,
            "config_sha256": config_hash, "registration_identity_sha256": reg_identity_sha,
            "registration_sha256": sha256(PUBLIC / "registration.json"),
            "code_sha256": code_hashes, "packet_count": 25,
            "checkpoint_sha256": cfg["checkpoint_sha256"]}


def _valid_marker(path: Path) -> bool:
    if not path.is_file():
        return False
    marker = read_json(path)
    outputs = (marker or {}).get("output_hashes")
    if not isinstance(outputs, dict) or not outputs:
        raise SupervisorError(f"completion marker has no output hashes: {path}")
    for rel, expected in outputs.items():
        output = path.parent / rel
        if not output.is_file() or sha256(output) != expected:
            raise SupervisorError(f"completed artifact failed authentication: {output}")
    return True


def progress_snapshot() -> dict[str, int]:
    cells = 0
    for path in PUBLIC.glob("bit*/batch*/cell_summary.json"):
        record = read_json(path, {}) or {}
        if record.get("status") != "PUBLIC_CELL_COMPLETED":
            raise SupervisorError(f"invalid completed-cell record: {path}")
        cells += 1
    naive = sum(_valid_marker(p) for p in PUBLIC.glob("bit*/batch*/naive/naive_complete.json"))
    screens = sum(_valid_marker(p) for p in PUBLIC.glob("bit*/batch*/candidate*/screen_complete.json"))
    finals = sum(_valid_marker(p) for p in PUBLIC.glob("bit*/batch*/candidate*/final_complete.json"))
    return {"cells": cells, "naive": naive, "screens": screens, "finals": finals}


def advanced(previous: dict[str, int], current: dict[str, int]) -> bool:
    return any(int(current.get(k, 0)) > int(previous.get(k, 0))
               for k in ("cells", "naive", "screens", "finals"))


def classify_failure(worker: dict[str, Any], stage: dict[str, Any]) -> str:
    if worker.get("state") == "COMPLETED":
        return "COMPLETED"
    error = str((stage or {}).get("error") or (worker.get("failure") or {}).get("error") or "")
    lowered = error.lower()
    if any(token in lowered for token in ("nonfinite", "nan", "numerical", "inf loss")):
        return "NON_NUMERICAL_REVIEW"
    if any(token in lowered for token in ("hash mismatch", "identity mismatch", "corrupt", "checkpoint state")):
        return "INTEGRITY_REVIEW"
    if error:
        return "DETERMINISTIC_ERROR_REVIEW"
    if worker.get("state") in {"RUNNING", "STARTING"}:
        return "UNEXPECTED_PROCESS_EXIT"
    if stage.get("state") in {"RUNNING", "STARTING"}:
        return "UNEXPECTED_PROCESS_EXIT"
    return "DETERMINISTIC_ERROR_REVIEW"


def phases_to_resume(public_gate: dict[str, Any] | None, evaluation: dict[str, Any] | None) -> tuple[str, ...]:
    if evaluation and evaluation.get("status") == "PRIVATE_EVALUATION_COMPLETED":
        return ()
    if public_gate and public_gate.get("status") == "PUBLIC_GATE_PASSED":
        return ("report",)
    return ("run", "gate", "report")


def _owner_process(path: Path, expected_root: Path) -> dict[str, Any] | None:
    owner_path = path / ".execution_owner.json"
    owner = read_json(owner_path)
    if not owner:
        return None
    probe = process_probe(int(owner.get("pid", -1)))
    if not probe:
        return None
    expected_ms = owner.get("process_start_time_utc")
    if expected_ms:
        try:
            saved_ms = int(datetime.fromisoformat(expected_ms).timestamp() * 1000)
        except (TypeError, ValueError, OverflowError):
            return {"suspicious": True, "pid": probe["pid"], "reason": "bad owner time"}
        if abs(saved_ms - probe["created_ms"]) > 2:
            return {"suspicious": True, "pid": probe["pid"], "reason": "PID start mismatch"}
    if Path(str(owner.get("root", ""))).resolve() != expected_root.resolve():
        return {"suspicious": True, "pid": probe["pid"], "reason": "lock root mismatch"}
    if not _same_image(probe, PYTHON):
        return {"suspicious": True, "pid": probe["pid"], "reason": "unexpected lock owner executable"}
    return {**probe, "role": "lock_owner"}


def inspect_active(state: dict[str, Any]) -> dict[str, Any] | None:
    active = state.get("active_worker") or {}
    if active.get("pid") and active.get("created_ms") is not None:
        probe = process_probe(int(active["pid"]))
        if probe and probe["created_ms"] == int(active["created_ms"]):
            if not _same_image(probe, PYTHON):
                raise SupervisorError(f"recorded research PID has an unexpected executable: {probe}")
            return {**probe, "role": active.get("role", "wrapper")}
    private_owner = _owner_process(PRIVATE / "orchestration_lock", PRIVATE / "orchestration_lock")
    public_owner = _owner_process(PUBLIC, PUBLIC)
    for owner in (private_owner, public_owner):
        if owner and owner.get("suspicious"):
            raise SupervisorError(f"live lock owner cannot be safely adopted: {owner}")
    owner = private_owner or public_owner
    if owner:
        return owner
    processes = _task_processes()
    if len(processes) > 1:
        raise SupervisorError(f"multiple Same80 research processes are live: {processes}")
    return processes[0] if processes else None


def _task_processes() -> list[dict[str, Any]]:
    """Find exact DLG Python processes for this task after wrapper/lock loss."""
    if os.name != "nt":
        return []
    runtime = str(PYTHON.resolve()).replace("'", "''").casefold()
    script = (
        "$ErrorActionPreference='Stop'; "
        "$rows=Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | "
        "Where-Object { $_.ExecutablePath -and $_.ExecutablePath.ToLowerInvariant() -eq '" + runtime + "' } | "
        "Select-Object ProcessId,ParentProcessId,CommandLine; "
        "@($rows) | ConvertTo-Json -Compress"
    )
    try:
        result = subprocess.run(["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", script],
                                cwd=ROOT, capture_output=True, text=True, encoding="utf-8",
                                errors="replace", timeout=15)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise SupervisorError(f"cannot inspect DLG worker processes: {exc}") from exc
    if result.returncode != 0:
        raise SupervisorError(f"cannot inspect DLG worker processes: {result.stderr.strip()}")
    raw = result.stdout.strip()
    if not raw or raw == "null":
        return []
    try:
        rows = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise SupervisorError("process inspection returned invalid JSON") from exc
    if isinstance(rows, dict):
        rows = [rows]
    active: list[dict[str, Any]] = []
    tokens = ("run_same80_bits_r100.py", "qacpa.run_same80_bits_r100",
              CONFIG.name.casefold(), TASK_ID.casefold())
    for row in rows:
        command = row.get("CommandLine")
        if not command:
            raise SupervisorError("cannot verify command line of a DLG Python process")
        lowered = command.casefold()
        if not any(token in lowered for token in tokens):
            continue
        probe = process_probe(int(row["ProcessId"]))
        if not probe:
            continue
        if not _same_image(probe, PYTHON):
            raise SupervisorError(f"task command is running from unexpected Python: {probe}")
        active.append({**probe, "role": "research_process",
                       "parent_pid": int(row.get("ParentProcessId") or 0),
                       "command_line_sha256": hashlib.sha256(command.encode("utf-8")).hexdigest()})
    return active


def _make_worker_code() -> str:
    return ("import json\n"
            "from pathlib import Path\n"
            "import cpa_same80_supervisor as supervisor\n"
            "script=Path('scripts/run_same80_bits_r100.py').resolve()\n"
            "ns={'__name__':'same80_supervised_worker','__file__':str(script),'__package__':None}\n"
            "exec(compile(script.read_bytes(),str(script),'exec'),ns)\n"
            f"pub=Path({str(PUBLIC)!r}); priv=Path({str(PRIVATE)!r})\n"
            "gate=json.loads((pub/'public_gate.json').read_text(encoding='utf-8')) if (pub/'public_gate.json').is_file() else {}\n"
            "evaluation=json.loads((priv/'evaluation'/'evaluation_index.json').read_text(encoding='utf-8')) if (priv/'evaluation'/'evaluation_index.json').is_file() else {}\n"
            "wanted=supervisor.phases_to_resume(gate,evaluation)\n"
            "ns['PHASES']=tuple(x for x in ns['PHASES'] if x[0] in wanted)\n"
            "assert 'prepare' not in tuple(x[0] for x in ns['PHASES'])\n"
            "assert tuple(x[0] for x in ns['PHASES'])==wanted\n"
            "if not wanted: raise SystemExit('no unfinished task phase remains')\n"
            "raise SystemExit(ns['run'](ns['DEFAULT_CONFIG']))\n")


def launch_worker(state: dict[str, Any]) -> dict[str, Any]:
    if os.name != "nt" or not PYTHON.is_file():
        raise SupervisorError("approved DLG Python runtime is unavailable")
    if not PYTHONW.is_file():
        raise SupervisorError("hidden DLG pythonw.exe is unavailable")
    free = __import__("shutil").disk_usage(PROJECT).free
    if free < MIN_FREE_BYTES:
        raise SupervisorError(f"disk reserve unavailable: {free} bytes free")
    STATE_ROOT.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["CPA_SAME80_TASK_ID"] = TASK_ID
    env["PYTHONUTF8"] = "1"
    env["PYTHONUNBUFFERED"] = "1"
    env["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    shim_path = str(PROJECT) + os.pathsep + str(ROOT / ".ai")
    env["PYTHONPATH"] = shim_path + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    command = [str(PYTHON), "-B", "-u", "-c", _make_worker_code()]
    logs = STATE_ROOT / "worker.stdout.log", STATE_ROOT / "worker.stderr.log"
    out = logs[0].open("ab")
    err = logs[1].open("ab")
    try:
        process = subprocess.Popen(command, cwd=PROJECT, env=env, stdin=subprocess.DEVNULL,
                                   stdout=out, stderr=err,
                                   creationflags=subprocess.CREATE_NO_WINDOW)
    finally:
        out.close()
        err.close()
    probe = process_probe(process.pid)
    if not probe:
        raise SupervisorError("worker process did not remain alive at launch")
    state.update(state="RUNNING", active_worker={**probe, "role": "wrapper",
                 "started_by": "same80_supervisor", "command_sha256": hashlib.sha256(
                     " ".join(command).encode()).hexdigest()}, current_phase="starting",
                 last_launch_at_utc=now())
    repair = state.get("reviewed_repair_resolution", {})
    if repair.get("status") == "RESOLVED_PENDING_SINGLE_LAUNCH" and repair.get("launch_permitted"):
        repair.update(status="LAUNCHED", launch_permitted=False,
                      launched_worker_pid=probe["pid"], launched_worker_created_ms=probe["created_ms"],
                      launched_at_utc=now())
        state["reviewed_repair_resolution"] = repair
    atomic_json(STATE_FILE, state)
    event("worker_started", pid=probe["pid"], created_ms=probe["created_ms"],
          command_sha256=state["active_worker"]["command_sha256"])
    return state


def _control() -> dict[str, Any]:
    return read_json(CONTROL_FILE, {"disabled": False, "updated_at_utc": None}) or {"disabled": False}


def _disable(reason: str, *, user: bool) -> None:
    atomic_json(CONTROL_FILE, {"task_id": TASK_ID, "disabled": True,
                               "kind": "USER_STOP" if user else "NEEDS_REVIEW",
                               "reason": reason, "updated_at_utc": now()})


def _launch_guard_record() -> dict[str, Any]:
    if not LAUNCH_GUARD.is_file():
        return {"installed": False, "path": str(LAUNCH_GUARD)}
    return {"installed": True, "path": str(LAUNCH_GUARD), "sha256": sha256(LAUNCH_GUARD),
            "scope": "exact Same80 DLG runner/config invocations only",
            "verification": {"module_runner_blocked_exit_code": 86,
                             "direct_script_blocked_exit_code": 86,
                             "task_environment_blocked_exit_code": 86,
                             "unrelated_config_help_exit_code": 0}}


def _bound_peer(recipient: str) -> bool:
    if os.name != "nt":
        return False
    if recipient == "executor":
        peer = read_json(ROOT / ".ai/relay-runs/executor/peer.json", {}) or {}
        if peer.get("id") != "01a0dcd1-66a4-7b52-a6c7-0e9d0a5c096e":
            return False
        terminal = _probe_saved_peer(peer.get("pid"), peer.get("started"))
        runtime = peer.get("runtime_process", {}) or {}
        return bool(terminal and _probe_saved_peer(runtime.get("pid"), runtime.get("started")))
    peers = read_json(ROOT / ".ai/relay-runs/visible/peers.json", {}) or {}
    key, expected = {"planner": ("CODEX", "01a0dcd0-1857-7f93-840e-fe277062fa63"),
                     "reviewer": ("CLAUDE", "3eeec073-d5ff-48c3-abf2-216b91414fbd")}.get(recipient, (None, None))
    record = peers.get(key, {}) if key else {}
    return bool(record.get("id") == expected
                and _probe_saved_peer(record.get("pid"), record.get("started")))


def _probe_saved_peer(pid: Any, started: Any) -> bool:
    try:
        probe = process_probe(int(pid))
        if not probe or not isinstance(started, str):
            return False
        if started.startswith("/Date(") and started.endswith("/)"):
            expected = int(started[6:-2])
        else:
            expected = int(datetime.fromisoformat(started).timestamp() * 1000)
        return probe["created_ms"] == expected
    except (TypeError, ValueError, OverflowError):
        return False


def _queue_notification(state: dict[str, Any], key: str, reason: str) -> None:
    notifications = state.setdefault("notifications", {})
    item = notifications.get(key, {})
    if item.get("state") in {"QUEUED", "ATTEMPTED_UNCERTAIN", "ALREADY_QUEUED"}:
        return
    message_dir = STATE_ROOT / "notifications"
    message_dir.mkdir(parents=True, exist_ok=True)
    message_path = message_dir / f"{key}.txt"
    message = (f"[{TASK_ID} {key}] Recovery stopped in NEEDS_REVIEW.\n"
               f"Reason: {reason}\nState: {state.get('state')}\n"
               f"Supervisor state: {STATE_FILE}\nEvents: {EVENTS_FILE}\n")
    if not message_path.exists():
        message_path.write_text(message, encoding="utf-8", newline="\n")
    notifications[key] = {"state": "PENDING", "reason": reason,
                          "message_file": str(message_path),
                          "created_at_utc": item.get("created_at_utc", now()),
                          "attempts": int(item.get("attempts", 0))}
    atomic_json(STATE_FILE, state)
    # A missing endpoint remains pending; a submitted/uncertain send is never retried.
    for recipient in ("executor", "planner", "reviewer"):
        if not _bound_peer(recipient):
            continue
        if notifications[key]["attempts"]:
            break
        notifications[key]["attempts"] = 1
        notifications[key]["target"] = recipient
        notifications[key]["attempted_at_utc"] = now()
        atomic_json(STATE_FILE, state)
        command = ["C:/miniconda/python.exe", "-B", str(ROOT / ".ai/codex_peer_message.py"),
                   "--to", recipient, "--message-file", str(message_path)]
        try:
            sent = subprocess.run(command, cwd=ROOT, capture_output=True, text=True,
                                  encoding="utf-8", errors="replace", timeout=15)
        except (OSError, subprocess.TimeoutExpired) as exc:
            notifications[key].update(state="ATTEMPTED_UNCERTAIN", error=str(exc))
            atomic_json(STATE_FILE, state)
            event("notification_attempt_uncertain", target=recipient, error=str(exc))
            return
        if sent.returncode == 0:
            notifications[key].update(state="QUEUED", receipt=sent.stdout.strip())
            event("notification_queued", target=recipient, receipt=sent.stdout.strip())
        else:
            notifications[key].update(state="ATTEMPTED_UNCERTAIN", error=sent.stderr.strip() or sent.stdout.strip())
            event("notification_attempt_uncertain", target=recipient,
                  error=sent.stderr.strip() or sent.stdout.strip())
        atomic_json(STATE_FILE, state)
        return


def _load_or_initialize(identity: dict[str, Any]) -> dict[str, Any]:
    state = read_json(STATE_FILE)
    if state:
        if state.get("task_id") != TASK_ID or state.get("plan_version") != PLAN_VERSION:
            raise SupervisorError("durable supervisor state belongs to another task")
        if state.get("identity", {}).get("registration_identity_sha256") != identity["registration_identity_sha256"]:
            raise SupervisorError("durable task identity changed")
        probe = process_probe(os.getpid())
        state["last_supervisor_invocation"] = {"pid": os.getpid(),
                                               "created_ms": probe["created_ms"] if probe else None,
                                               "at_utc": now()}
        state["last_checked_at_utc"] = now()
        return state
    probe = process_probe(os.getpid())
    return {"task_id": TASK_ID, "plan_version": PLAN_VERSION, "state": "INITIALIZING",
            "identity": identity, "last_supervisor_invocation": {"pid": os.getpid(),
            "created_ms": probe["created_ms"] if probe else None, "at_utc": now()}, "restart_count": 0,
            "high_water": progress_snapshot(), "active_worker": None,
            "next_retry_at_utc": None, "notifications": {}, "history": [],
            "created_at_utc": now(), "last_checked_at_utc": now()}


def _archive_failure(worker: dict[str, Any], stage: dict[str, Any]) -> dict[str, str]:
    evidence = STATE_ROOT / "evidence"
    evidence.mkdir(parents=True, exist_ok=True)
    archived: dict[str, str] = {}
    for label, value in (("worker_status", worker), ("stage_execution", stage)):
        if not value:
            continue
        path = evidence / f"{label}_{int(worker.get('worker_pid', 0))}_{worker.get('worker_start_time_utc','unknown').replace(':','-')}.json"
        if not path.exists():
            atomic_json(path, value)
        archived[label] = sha256(path)
    return archived


def _reviewed_repair_failure_matches(state: dict[str, Any], worker: dict[str, Any],
                                     stage: dict[str, Any]) -> bool:
    resolution = state.get("reviewed_repair_resolution", {})
    provenance = resolution.get("failure_provenance", {})
    if (not resolution.get("launch_permitted")
            or resolution.get("status") != "RESOLVED_PENDING_SINGLE_LAUNCH"
            or _control().get("kind") == "USER_STOP"
            or not REPAIR_TRANSITION_FILE.is_file()
            or sha256(REPAIR_TRANSITION_FILE) != resolution.get("transition_sha256")):
        return False
    return bool(
        sha256(PRIVATE / "worker_status.json") == provenance.get("worker_status_sha256")
        and sha256(PUBLIC / "stage_execution.json") == provenance.get("stage_execution_sha256")
        and int(worker.get("worker_pid", -1)) == provenance.get("worker_pid")
        and int(datetime.fromisoformat(worker.get("worker_start_time_utc", "1970-01-01T00:00:00+00:00")).timestamp() * 1000)
            == provenance.get("worker_created_ms")
        and worker.get("failure", {}).get("exit_code") == provenance.get("exit_code")
        and int(stage.get("pid", -1)) == provenance.get("phase_child_pid")
        and stage.get("error") == provenance.get("error")
        and stage.get("state") == "FAILED")


def _reviewed_repair_followup_matches(state: dict[str, Any],
                                      transition: dict[str, Any]) -> bool:
    """Validate a single exact follow-up to an already launched reviewed repair."""
    previous = state.get("reviewed_repair_resolution", {}) or {}
    followup = transition.get("followup_repair", {}) or {}
    archive_rel = followup.get("prior_transition_archive_path")
    if (previous.get("status") != "LAUNCHED"
            or previous.get("amendment_id") != "CPA_SAME80_SCORE_REPAIR_20260926"
            or not archive_rel
            or followup.get("prior_transition_sha256") != previous.get("transition_sha256")
            or followup.get("prior_worker_pid") != previous.get("launched_worker_pid")
            or followup.get("prior_worker_created_ms") != previous.get("launched_worker_created_ms")
            or followup.get("prior_failure_provenance") != previous.get("failure_provenance")):
        return False
    archive = (ROOT / archive_rel).resolve()
    try:
        archive.relative_to(STATE_ROOT.resolve())
    except ValueError:
        return False
    if not archive.is_file() or sha256(archive) != followup.get("prior_transition_sha256"):
        return False
    prior_transition = read_json(archive, {}) or {}
    prior_failure = prior_transition.get("failure_provenance", {})
    if (prior_transition.get("schema") != REPAIR_SCHEMA
            or prior_transition.get("status") != "VALIDATED"
            or prior_transition.get("task_id") != TASK_ID
            or prior_transition.get("plan_version") != PLAN_VERSION
            or prior_transition.get("amendment_id") != "CPA_SAME80_SCORE_REPAIR_20260926"
            or prior_failure != followup.get("prior_failure_provenance")
            or prior_failure.get("error") != "AttributeError: module 'qacpa.staged_fia' has no attribute '_device_state'"):
        return False
    current_failure = transition.get("failure_provenance", {}) or {}
    return current_failure.get("error") in FOLLOWUP_REPAIR_ERRORS


def tick_locked(*, explicit_resume: bool = False) -> dict[str, Any]:
    control = _control()
    if control.get("task_id") not in {None, TASK_ID}:
        raise SupervisorError("persistent control belongs to another task")
    if control.get("disabled") and not explicit_resume:
        state = read_json(STATE_FILE, {}) or {"task_id": TASK_ID, "plan_version": PLAN_VERSION}
        target = "DISABLED" if control.get("kind") == "USER_STOP" else "NEEDS_REVIEW"
        changed = state.get("state") != target
        state["state"] = target
        if control.get("reason") and not state.get("blocker"):
            state["blocker"] = control["reason"]
            changed = True
        if changed:
            state["last_checked_at_utc"] = now()
            atomic_json(STATE_FILE, state)
        if target == "NEEDS_REVIEW" and state.get("blocker"):
            item = (state.get("notifications") or {}).get("needs_review", {})
            if item.get("state") not in {"QUEUED", "ATTEMPTED_UNCERTAIN", "ALREADY_QUEUED"}:
                _queue_notification(state, "needs_review", str(state["blocker"]))
        return state
    try:
        identity = validate_identity()
        current_progress = progress_snapshot()
    except SupervisorError as exc:
        state = read_json(STATE_FILE, {}) or {"task_id": TASK_ID, "plan_version": PLAN_VERSION}
        state.update(state="NEEDS_REVIEW", active_worker=None,
                     blocker=f"identity/progress verification failed: {exc}")
        _disable(state["blocker"], user=False)
        atomic_json(STATE_FILE, state)
        event("identity_or_progress_verification_failed", error=str(exc))
        _queue_notification(state, "needs_review", state["blocker"])
        return state
    state = _load_or_initialize(identity)
    previous_progress = state.get("high_water", {})
    if advanced(previous_progress, current_progress):
        state["restart_count"] = 0
        state["next_retry_at_utc"] = None
        state["high_water"] = current_progress
        state["last_authenticated_progress_at_utc"] = now()
        event("authenticated_progress", high_water=current_progress)
    else:
        state["high_water"] = current_progress
    state["last_checked_at_utc"] = now()
    active = inspect_active(state)
    if active:
        state.update(state="RUNNING", active_worker=active, current_phase="adopted_existing_process")
        atomic_json(STATE_FILE, state)
        event("active_process_adopted", pid=active["pid"], created_ms=active["created_ms"], role=active["role"])
        return state
    worker = read_json(PRIVATE / "worker_status.json", {}) or {}
    stage = read_json(PUBLIC / "stage_execution.json", {}) or {}
    if worker.get("state") == "COMPLETED":
        gate = read_json(PUBLIC / "public_gate.json", {}) or {}
        evaluation = read_json(PRIVATE / "evaluation/evaluation_index.json", {}) or {}
        if gate.get("status") == "PUBLIC_GATE_PASSED" and evaluation.get("status") == "PRIVATE_EVALUATION_COMPLETED":
            state.update(state="COMPLETED", active_worker=None, completed_at_utc=now())
            _disable("task completed", user=False)
            atomic_json(STATE_FILE, state)
            event("task_completed", high_water=current_progress)
            return state
        state.update(state="NEEDS_REVIEW", blocker="worker marked COMPLETED but required gate/report is missing")
        _disable(state["blocker"], user=False)
        atomic_json(STATE_FILE, state)
        event("incomplete_worker_completion", blocker=state["blocker"])
        return state
    evaluation = read_json(PRIVATE / "evaluation/evaluation_index.json", {}) or {}
    if evaluation.get("status") == "PRIVATE_EVALUATION_COMPLETED":
        state.update(state="COMPLETED", active_worker=None, completed_at_utc=now())
        _disable("private evaluation already completed", user=False)
        atomic_json(STATE_FILE, state)
        event("task_completed", high_water=current_progress)
        return state
    classification = classify_failure(worker, stage)
    if classification != "UNEXPECTED_PROCESS_EXIT":
        if _reviewed_repair_failure_matches(state, worker, stage):
            state.update(state="RETRY_READY", active_worker=None,
                         next_retry_at_utc=None,
                         last_failure_classification="REVIEWED_IMPLEMENTATION_REPAIR",
                         resume_policy="same approved task/config/seeds; reviewed checkpoint lineage authenticated",
                         phases_to_resume=list(phases_to_resume(
                             read_json(PUBLIC / "public_gate.json", {}) or {}, evaluation)))
            atomic_json(STATE_FILE, state)
            event("reviewed_repair_single_launch_authorized",
                  transition_sha256=state["reviewed_repair_resolution"]["transition_sha256"],
                  failure_provenance=state["reviewed_repair_resolution"]["failure_provenance"])
            return state
        archived = _archive_failure(worker, stage) if worker or stage else {}
        state.update(state="NEEDS_REVIEW", active_worker=None, blocker=classification,
                     failure=stage or worker.get("failure"), failure_evidence=archived)
        _disable(f"non-recoverable task failure: {classification}", user=False)
        atomic_json(STATE_FILE, state)
        event("needs_review", classification=classification, failure_evidence=archived)
        _queue_notification(state, "needs_review", classification)
        return state
    # An unclean exit is recoverable only when no failed attempt ledger or live lock owner remains.
    for attempt_path in PUBLIC.rglob("*_attempts.json"):
        attempts = (read_json(attempt_path, {}) or {}).get("attempts", [])
        if attempts and attempts[-1].get("status") in {"FAILED_ERROR", "FAILED_NUMERICAL"}:
            state.update(state="NEEDS_REVIEW", blocker=f"failed attempt ledger: {attempt_path}", active_worker=None)
            _disable(state["blocker"], user=False)
            atomic_json(STATE_FILE, state)
            event("failed_attempt_blocks_restart", path=str(attempt_path))
            _queue_notification(state, "needs_review", state["blocker"])
            return state
    retry_at = state.get("next_retry_at_utc")
    if retry_at:
        due = datetime.fromisoformat(retry_at).timestamp()
        if time.time() < due:
            state.update(state="WAITING_RETRY", active_worker=None)
            atomic_json(STATE_FILE, state)
            return state
        state["next_retry_at_utc"] = None
        state.update(state="RETRY_READY", active_worker=None,
                     interrupted_phase=stage.get("stage"),
                     resume_policy="same task/config/seeds; authenticate existing outputs and reuse valid checkpoints",
                     phases_to_resume=list(phases_to_resume(
                         read_json(PUBLIC / "public_gate.json", {}) or {}, evaluation)))
        atomic_json(STATE_FILE, state)
        return state
    if int(state.get("restart_count", 0)) >= MAX_RESTARTS:
        state.update(state="NEEDS_REVIEW", active_worker=None, blocker="automatic restart budget exhausted")
        _disable(state["blocker"], user=False)
        atomic_json(STATE_FILE, state)
        event("restart_budget_exhausted", restart_count=state["restart_count"])
        _queue_notification(state, "restart_budget_exhausted", state["blocker"])
        return state
    count = int(state.get("restart_count", 0))
    delay = BACKOFF_SECONDS[count]
    state["restart_count"] = count + 1
    state["next_retry_at_utc"] = datetime.fromtimestamp(time.time() + delay, timezone.utc).isoformat()
    state["state"] = "WAITING_RETRY"
    state["last_failure_classification"] = classification
    state["last_failure_at_utc"] = now()
    state["retry_delay_seconds"] = delay
    state["phases_to_resume"] = list(phases_to_resume(
        read_json(PUBLIC / "public_gate.json", {}) or {}, evaluation))
    atomic_json(STATE_FILE, state)
    event("unexpected_exit_retry_scheduled", count=count + 1, delay_seconds=delay,
          high_water=current_progress)
    return state


def tick(*, explicit_resume: bool = False) -> dict[str, Any]:
    STATE_ROOT.mkdir(parents=True, exist_ok=True)
    with exclusive_lock(LOCK_FILE):
        state = tick_locked(explicit_resume=explicit_resume)
        if state.get("state") == "RETRY_READY":
            active = inspect_active(state)
            if active:
                state.update(state="RUNNING", active_worker=active,
                             current_phase="adopted_existing_process")
                atomic_json(STATE_FILE, state)
                return state
            return launch_worker(state)
        if state.get("state") == "WAITING_RETRY" and not state.get("next_retry_at_utc"):
            return launch_worker(state)
        if state.get("state") == "WAITING_RETRY" and state.get("next_retry_at_utc"):
            due = datetime.fromisoformat(state["next_retry_at_utc"]).timestamp()
            if time.time() >= due:
                state["next_retry_at_utc"] = None
                atomic_json(STATE_FILE, state)
                return launch_worker(state)
        return state


def disable(reason: str = "user requested stop") -> dict[str, Any]:
    _disable(reason, user=True)
    state = read_json(STATE_FILE, {}) or {"task_id": TASK_ID, "plan_version": PLAN_VERSION}
    state.update(state="DISABLED", active_worker=state.get("active_worker"),
                 disabled_at_utc=now(), disable_reason=reason)
    atomic_json(STATE_FILE, state)
    event("user_stop_persisted", reason=reason)
    return state


def resume() -> dict[str, Any]:
    state = read_json(STATE_FILE, {}) or {}
    if state.get("state") in {"NEEDS_REVIEW", "COMPLETED"}:
        raise SupervisorError("explicit resume cannot bypass a deterministic failure or completed task")
    if _control().get("kind") != "USER_STOP":
        raise SupervisorError("resume is only valid after the task-specific user stop control")
    identity = validate_identity()
    if state.get("identity", {}).get("registration_identity_sha256") != identity["registration_identity_sha256"]:
        raise SupervisorError("resume identity differs from the recorded task")
    atomic_json(CONTROL_FILE, {"task_id": TASK_ID, "disabled": False,
                               "kind": "EXPLICIT_RESUME", "updated_at_utc": now()})
    event("explicit_resume_enabled")
    return tick(explicit_resume=True)


def resolve_reviewed_repair() -> dict[str, Any]:
    """Resolve only the reviewed Same80 scoring defect, then make one supervised launch."""
    STATE_ROOT.mkdir(parents=True, exist_ok=True)
    with exclusive_lock(LOCK_FILE):
        state = read_json(STATE_FILE, {}) or {}
        control = _control()
        if control.get("kind") == "USER_STOP":
            raise SupervisorError("reviewed repair cannot override a persisted user stop")
        if state.get("state") != "NEEDS_REVIEW" or state.get("blocker") != "DETERMINISTIC_ERROR_REVIEW":
            raise SupervisorError("reviewed repair transition requires the exact deterministic review blocker")
        if control.get("kind") != "NEEDS_REVIEW" or not control.get("disabled"):
            raise SupervisorError("persistent control is not the expected fail-closed review state")
        identity = validate_identity()
        transition = _reviewed_repair_transition(
            read_json(PUBLIC / "registration.json", {}).get("identity", {}))
        if not transition:
            raise SupervisorError("validated reviewed repair transition is missing")
        transition_sha = sha256(REPAIR_TRANSITION_FILE)
        failure = transition.get("failure_provenance", {})
        followup_repair = transition.get("followup_repair")
        worker_path = PRIVATE / "worker_status.json"
        stage_path = PUBLIC / "stage_execution.json"
        worker = read_json(worker_path, {}) or {}
        stage = read_json(stage_path, {}) or {}
        allowed_reviewed_error = "AttributeError: module 'qacpa.staged_fia' has no attribute '_device_state'"
        if followup_repair:
            if not _reviewed_repair_followup_matches(state, transition):
                raise SupervisorError("follow-up repair is not linked to the previous reviewed launch and archived transition")
            allowed_reviewed_error = failure.get("error")
        if (not worker_path.is_file() or not stage_path.is_file()
                or sha256(worker_path) != failure.get("worker_status_sha256")
                or sha256(stage_path) != failure.get("stage_execution_sha256")
                or worker.get("worker_pid") != failure.get("worker_pid")
                or worker.get("worker_start_time_utc") is None
                or int(datetime.fromisoformat(worker["worker_start_time_utc"]).timestamp() * 1000)
                   != failure.get("worker_created_ms")
                or worker.get("state") != "FAILED"
                or worker.get("failure", {}).get("exit_code") != 1
                or stage.get("pid") != failure.get("phase_child_pid")
                or stage.get("state") != "FAILED"
                or stage.get("error") != failure.get("error")
                or failure.get("error") != allowed_reviewed_error):
            raise SupervisorError("the preserved worker/stage failure evidence differs from the reviewed defect")
        if followup_repair and failure.get("error") not in FOLLOWUP_REPAIR_ERRORS:
            raise SupervisorError("follow-up repair error is outside the exact authorized implementation defect")
        if inspect_active(state) or _task_processes():
            raise SupervisorError("a research process or descendant remains; refusing reviewed repair launch")

        proof = transition.get("checkpoint_provenance", {})
        fia_dir = PUBLIC / "bit08/batch00/naive/fia"
        checkpoint = fia_dir / "fia_checkpoint.pt"
        attempt_ledger = fia_dir / "naive_fia_attempts.json"
        manifest = fia_dir / "fia_manifest.json"
        cpa_record = fia_dir.parent / "cpa_result.json"
        sources = fia_dir.parent / "sources.pt"
        attestation_path = checkpoint.with_name(checkpoint.name + ".reviewed_recovery.json")
        attestation = read_json(attestation_path, {}) or {}
        expected_attestation_rel = attestation_path.relative_to(ROOT).as_posix()
        actual_hashes = {
            "checkpoint_sha256": sha256(checkpoint) if checkpoint.is_file() else None,
            "attempt_ledger_sha256": sha256(attempt_ledger) if attempt_ledger.is_file() else None,
            "fia_manifest_sha256": sha256(manifest) if manifest.is_file() else None,
            "cpa_record_sha256": sha256(cpa_record) if cpa_record.is_file() else None,
            "sources_file_sha256": sha256(sources) if sources.is_file() else None,
        }
        identity_sha_runner = hashlib.sha256(json.dumps(
            read_json(PUBLIC / "registration.json")["identity"],
            sort_keys=True, allow_nan=False).encode()).hexdigest()
        if (not attestation_path.is_file()
                or attestation.get("schema") != LEGACY_ATTESTATION_SCHEMA
                or attestation.get("task_id") != TASK_ID
                or attestation.get("plan_version") != PLAN_VERSION
                or attestation.get("authorization_handoff_sha256") != REPAIR_HANDOFF_SHA256
                or attestation.get("repair_transition_sha256") != transition_sha
                or attestation.get("registration_identity_sha256") != identity_sha_runner
                or attestation.get("artifact_path") != "bit08/batch00/naive/fia/fia_checkpoint.pt"
                or attestation.get("origin_attestation_sha256") is not None
                or attestation.get("artifact_sha256") != proof.get("checkpoint_sha256")
                or not attestation.get("attested_at_utc")
                or any(attestation.get(key) != value for key, value in proof.items())
                or any(actual_hashes.get(key) != proof.get(key) for key in actual_hashes)
                or (fia_dir / "fia_checkpoint.pt.integrity.json").exists()):
            raise SupervisorError(f"legacy completed checkpoint attestation failed: {expected_attestation_rel}")

        resolution = {
            "status": "RESOLVED_PENDING_SINGLE_LAUNCH",
            "amendment_id": "CPA_SAME80_SCORE_REPAIR_20260926",
            "transition_sha256": transition_sha,
            "resolved_at_utc": now(),
            "launch_permitted": True,
            "failure_provenance": failure,
            "checkpoint_provenance": proof,
        }
        state.setdefault("resolved_blocker_history", []).append({
            "blocker": state.get("blocker"),
            "resolved_at_utc": resolution["resolved_at_utc"],
            "transition_sha256": transition_sha,
        })
        previous_resolution = state.get("reviewed_repair_resolution")
        if previous_resolution:
            state.setdefault("reviewed_repair_resolution_history", []).append(previous_resolution)
        state.update(state="WAITING_RETRY", blocker=None, active_worker=None,
                     next_retry_at_utc=None, reviewed_repair_resolution=resolution,
                     phases_to_resume=list(phases_to_resume(
                         read_json(PUBLIC / "public_gate.json", {}) or {},
                         read_json(PRIVATE / "evaluation/evaluation_index.json", {}) or {})))
        atomic_json(STATE_FILE, state)
        atomic_json(CONTROL_FILE, {
            "task_id": TASK_ID, "disabled": False,
            "kind": "REVIEWED_REPAIR_RESOLUTION",
            "transition_sha256": transition_sha, "updated_at_utc": now(),
        })
        event("reviewed_repair_resolution_committed", transition_sha256=transition_sha,
              checkpoint_sha256=proof.get("checkpoint_sha256"),
              original_failure_provenance=failure)
    return tick()


def scheduler_tasks() -> dict[str, Any]:
    if os.name != "nt" or not PYTHONW.is_file():
        raise SupervisorError("Windows Task Scheduler or hidden DLG pythonw is unavailable")
    action = f'"{PYTHONW}" "{Path(__file__).resolve()}" --tick'
    tasks = {
        f"{TASK_ID}_Logon": ["/Create", "/SC", "ONLOGON"],
        f"{TASK_ID}_Health": ["/Create", "/SC", "MINUTE", "/MO", "1"],
    }
    results: dict[str, Any] = {}
    for name, schedule in tasks.items():
        query_args = ["schtasks.exe", "/Query", "/TN", name, "/XML"]
        existing = subprocess.run(query_args, cwd=ROOT, capture_output=True, text=True,
                                  encoding="utf-8", errors="replace")
        if existing.returncode == 0:
            xml = existing.stdout
            if str(Path(__file__).resolve()) not in xml or str(PYTHONW.resolve()) not in xml:
                raise SupervisorError(f"scheduled-task name collision with a different action: {name}")
        cmd = ["schtasks.exe", *schedule, "/TN", name, "/TR", action, "/F", "/IT", "/RL", "LIMITED"]
        run = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace")
        if run.returncode != 0:
            raise SupervisorError(f"Task Scheduler registration failed for {name}: {run.stderr or run.stdout}")
        query = subprocess.run(["schtasks.exe", "/Query", "/TN", name, "/XML"], cwd=ROOT,
                               capture_output=True, text=True, encoding="utf-8", errors="replace")
        if query.returncode != 0:
            raise SupervisorError(f"Task Scheduler verification failed for {name}: {query.stderr or query.stdout}")
        xml = query.stdout
        if name.endswith("_Logon") and "LogonTrigger" not in xml:
            raise SupervisorError("registered logon task has no LogonTrigger")
        if name.endswith("_Health") and ("PT1M" not in xml or "CalendarTrigger" not in xml):
            raise SupervisorError("health task is not a persistent one-minute calendar trigger")
        if "LeastPrivilege" not in xml or "Password" in xml:
            raise SupervisorError(f"scheduled task is not least-privilege/current-user interactive: {name}")
        results[name] = {"registered": True, "task_xml_sha256": hashlib.sha256(xml.encode()).hexdigest(),
                         "action": action, "schedule": "ONLOGON" if name.endswith("_Logon") else "every 1 minute"}
    return results


def _install_current_user_watchdog() -> dict[str, Any]:
    if os.name != "nt" or not PYTHONW.is_file():
        raise SupervisorError("hidden DLG pythonw.exe is unavailable for logon recovery")
    action = f'"{PYTHONW.resolve()}" -B "{Path(__file__).resolve()}" --watch'
    registration: dict[str, Any]
    try:
        import winreg
        key_path = r"Software\Microsoft\Windows\CurrentVersion\Run"
        with winreg.CreateKeyEx(winreg.HKEY_CURRENT_USER, key_path, 0,
                                winreg.KEY_QUERY_VALUE | winreg.KEY_SET_VALUE) as key:
            try:
                existing, existing_kind = winreg.QueryValueEx(key, TASK_ID)
            except FileNotFoundError:
                existing, existing_kind = None, None
            if existing is not None and (existing_kind != winreg.REG_SZ or existing != action):
                raise SupervisorError("HKCU Run value name is already used by a different command")
            winreg.SetValueEx(key, TASK_ID, 0, winreg.REG_SZ, action)
            saved, kind = winreg.QueryValueEx(key, TASK_ID)
            if kind != winreg.REG_SZ or saved != action:
                raise SupervisorError("HKCU logon registration did not verify")
        registration = {"registered": True, "mechanism": "HKCU Run key",
                        "scope": "current user, after login", "command": action,
                        "separate_health_trigger": False,
                        "health_trigger": "persistent hidden watchdog loop, 60-second interval"}
    except (OSError, ImportError) as registry_error:
        startup = Path(os.environ.get("APPDATA", "")) / "Microsoft/Windows/Start Menu/Programs/Startup"
        if not os.environ.get("APPDATA"):
            raise SupervisorError(f"no current-user startup folder is available: {registry_error}") from registry_error
        startup.mkdir(parents=True, exist_ok=True)
        vbs = startup / f"{TASK_ID}.vbs"
        escaped = action.replace('"', '""')
        if vbs.exists() and escaped not in vbs.read_text(encoding="utf-8"):
            raise SupervisorError(f"current-user startup filename collision: {vbs}") from registry_error
        vbs.write_text("Set sh = CreateObject(\"WScript.Shell\")\n"
                       f"sh.Run \"{escaped}\", 0, False\n", encoding="utf-8")
        if not vbs.is_file() or action.replace('"', '""') not in vbs.read_text(encoding="utf-8"):
            raise SupervisorError(f"Startup-folder logon registration did not verify: {registry_error}") from registry_error
        registration = {"registered": True, "mechanism": "current-user Startup folder VBS",
                        "scope": "current user, after login", "command": action,
                        "startup_file": str(vbs), "separate_health_trigger": False,
                        "health_trigger": "persistent hidden watchdog loop, 60-second interval",
                        "registry_fallback_reason": str(registry_error)}
    STATE_ROOT.mkdir(parents=True, exist_ok=True)
    owner_path = WATCH_LOCK_FILE.with_name(f"{WATCH_LOCK_FILE.name}.owner.json")
    owner = read_json(owner_path, {}) or {}
    if owner.get("pid") and owner.get("created_ms") is not None:
        probe = process_probe(int(owner["pid"]))
        if probe and probe["created_ms"] == int(owner["created_ms"]) and _same_image(probe, PYTHONW):
            registration["watchdog"] = {"pid": probe["pid"], "created_ms": probe["created_ms"],
                                         "adopted_existing": True}
    return registration


def _start_current_user_watchdog(registration: dict[str, Any]) -> dict[str, Any]:
    if registration.get("watchdog"):
        return registration
    owner_path = WATCH_LOCK_FILE.with_name(f"{WATCH_LOCK_FILE.name}.owner.json")
    log = WATCH_LOG.open("ab")
    try:
        proc = subprocess.Popen([str(PYTHONW), "-B", str(Path(__file__).resolve()), "--watch"],
                                cwd=ROOT, stdin=subprocess.DEVNULL, stdout=log, stderr=log,
                                creationflags=subprocess.CREATE_NO_WINDOW)
    finally:
        log.close()
    probe = process_probe(proc.pid)
    if not probe or not _same_image(probe, PYTHONW):
        raise SupervisorError("logon watchdog did not remain alive after launch")
    deadline = time.time() + 5
    while time.time() < deadline:
        owner = read_json(owner_path, {}) or {}
        if owner.get("pid") == probe["pid"] and owner.get("created_ms") == probe["created_ms"]:
            break
        if not process_probe(probe["pid"]):
            raise SupervisorError("logon watchdog exited before acquiring its lifetime lock")
        time.sleep(0.1)
    else:
        raise SupervisorError("logon watchdog is alive but its lifetime lock was not verified")
    registration["watchdog"] = {"pid": probe["pid"], "created_ms": probe["created_ms"],
                                 "adopted_existing": False}
    return registration


def watch() -> dict[str, Any]:
    with exclusive_lock(WATCH_LOCK_FILE):
        state = read_json(STATE_FILE, {}) or {"task_id": TASK_ID, "plan_version": PLAN_VERSION}
        probe = process_probe(os.getpid())
        state["watchdog"] = {"pid": os.getpid(), "created_ms": probe["created_ms"] if probe else None,
                             "started_at_utc": now(), "interval_seconds": 60}
        atomic_json(STATE_FILE, state)
        event("watchdog_started", pid=os.getpid(), created_ms=probe["created_ms"] if probe else None)
        failures = int(state.get("supervisor_health_failures", 0))
        while True:
            try:
                tick()
                failures = 0
                state = read_json(STATE_FILE, {}) or state
                state["supervisor_health_failures"] = 0
                state["watchdog_last_tick_at_utc"] = now()
                atomic_json(STATE_FILE, state)
                delay = 60
            except Exception as exc:
                failures += 1
                state = read_json(STATE_FILE, {}) or state
                state["supervisor_health_failures"] = failures
                state["watchdog_last_error"] = f"{type(exc).__name__}: {exc}"
                if failures > MAX_RESTARTS:
                    state.update(state="NEEDS_REVIEW", blocker="supervisor health retry budget exhausted")
                    _disable(state["blocker"], user=False)
                    atomic_json(STATE_FILE, state)
                    event("supervisor_health_exhausted", failures=failures, error=str(exc))
                    _queue_notification(state, "supervisor_health_exhausted", str(exc))
                    delay = 60
                else:
                    delays = (30, 120, 600)
                    delay = delays[failures - 1]
                    atomic_json(STATE_FILE, state)
                    event("supervisor_health_retry", failures=failures, delay_seconds=delay, error=str(exc))
            time.sleep(delay)


def install() -> dict[str, Any]:
    identity = validate_identity()
    STATE_ROOT.mkdir(parents=True, exist_ok=True)
    state = _load_or_initialize(identity)
    state["installed_at_utc"] = state.get("installed_at_utc") or now()
    state["supervision_mode"] = "serialized_short_lived_task_scheduler_ticks"
    state["availability"] = "after_user_logon_only"
    state["boot_recovery"] = False
    state["hang_detection"] = "unsupported; stale logs/stage timestamps never trigger a kill"
    state["disable_command"] = f"{PYTHON} -B {Path(__file__).resolve()} --disable"
    state["launch_guard"] = _launch_guard_record()
    worker = read_json(PRIVATE / "worker_status.json", {}) or {}
    stage = read_json(PUBLIC / "stage_execution.json", {}) or {}
    if worker:
        state["last_worker"] = {"pid": worker.get("worker_pid"),
                                 "created_ms": int(datetime.fromisoformat(
                                     worker["worker_start_time_utc"]).timestamp() * 1000)
                                 if worker.get("worker_start_time_utc") else None,
                                 "state": worker.get("state"),
                                 "exit_code": worker.get("failure", {}).get("exit_code")}
    active = inspect_active(state)
    control = _control()
    if active:
        state.update(state="RUNNING", active_worker=active, current_phase="adopted_existing_process")
    elif control.get("kind") == "USER_STOP":
        state.update(state="DISABLED", active_worker=None,
                     blocker=control.get("reason", "user requested stop"))
    elif worker.get("state") == "COMPLETED":
        gate = read_json(PUBLIC / "public_gate.json", {}) or {}
        evaluation = read_json(PRIVATE / "evaluation/evaluation_index.json", {}) or {}
        if gate.get("status") == "PUBLIC_GATE_PASSED" and evaluation.get("status") == "PRIVATE_EVALUATION_COMPLETED":
            state.update(state="COMPLETED", active_worker=None, completed_at_utc=now())
            _disable("task completed", user=False)
        else:
            state.update(state="NEEDS_REVIEW", active_worker=None,
                         blocker="worker completed without the required gate and private report")
            _disable(state["blocker"], user=False)
    elif worker:
        classification = classify_failure(worker, stage)
        if classification != "UNEXPECTED_PROCESS_EXIT":
            archived = _archive_failure(worker, stage)
            state.update(state="NEEDS_REVIEW", active_worker=None, blocker=classification,
                         failure=stage or worker.get("failure"), failure_evidence=archived,
                         last_worker_exit_code=worker.get("failure", {}).get("exit_code"))
            _disable(f"non-recoverable task failure: {classification}", user=False)
            notification = read_json(ROOT / ".ai/relay-runs/completions" / TASK_ID / "worker_exit/status.json", {}) or {}
            if notification.get("state") == "NOTIFICATION_QUEUED":
                state.setdefault("notifications", {})["needs_review"] = {
                    "state": "ALREADY_QUEUED", "target": "executor",
                    "receipt": notification.get("receipt"),
                    "callback_status": str(ROOT / ".ai/relay-runs/completions" / TASK_ID / "worker_exit/status.json")}
        else:
            state.update(state="WAITING_RETRY", active_worker=None,
                         last_failure_classification=classification,
                         resume_policy="same task/config/seeds; validate locks before retry")
    else:
        state.update(state="NEEDS_REVIEW", active_worker=None,
                     blocker="no authenticated running or completed worker record exists")
        _disable(state["blocker"], user=False)
    atomic_json(STATE_FILE, state)
    # Persist the fail-closed control before enabling any scheduled entry point.
    fallback = False
    try:
        tasks = scheduler_tasks()
        state["supervision_mode"] = "serialized_short_lived_task_scheduler_ticks"
        state["availability"] = "after_user_logon_only"
        state["boot_recovery"] = False
    except SupervisorError as exc:
        state["task_scheduler_registration_failure"] = str(exc)
        atomic_json(STATE_FILE, state)
        tasks = _install_current_user_watchdog()
        fallback = True
        tasks["task_scheduler"] = {"registered": False, "error": str(exc)}
        state["supervision_mode"] = "persistent_hidden_current_user_watchdog"
        state["availability"] = "after_user_logon_only"
        state["boot_recovery"] = False
    state["scheduler"] = tasks
    state["installed_at_utc"] = now()
    state["schedule_trigger_verified_at_utc"] = now()
    atomic_json(STATE_FILE, state)
    if fallback:
        tasks = _start_current_user_watchdog(tasks)
        state["scheduler"] = tasks
        state["watchdog"] = tasks.get("watchdog")
        atomic_json(STATE_FILE, state)
    event("supervisor_installed", scheduler=tasks, state=state.get("state"),
          worker_pid=worker.get("worker_pid"), worker_exit=worker.get("failure", {}).get("exit_code"),
          active_process=active)
    return state


def status() -> dict[str, Any]:
    state = read_json(STATE_FILE, {}) or {}
    state["launch_guard"] = _launch_guard_record()
    state["control"] = _control()
    state["task_identity_check"] = validate_identity()
    state["active_process"] = inspect_active(state)
    watchdog = state.get("watchdog") or (state.get("scheduler") or {}).get("watchdog") or {}
    active_watchdog = None
    if watchdog.get("pid") and watchdog.get("created_ms") is not None:
        probe = process_probe(int(watchdog["pid"]))
        if probe and probe["created_ms"] == int(watchdog["created_ms"]) and _same_image(probe, PYTHONW):
            active_watchdog = probe
    state["active_watchdog_process"] = active_watchdog
    return state


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group(required=True)
    actions.add_argument("--install", action="store_true")
    actions.add_argument("--tick", action="store_true")
    actions.add_argument("--disable", action="store_true")
    actions.add_argument("--resume", action="store_true")
    actions.add_argument("--watch", action="store_true")
    actions.add_argument("--status", action="store_true")
    actions.add_argument("--resolve-reviewed-repair", action="store_true")
    args = parser.parse_args(argv)
    try:
        if args.install:
            result = install()
        elif args.tick:
            result = tick()
        elif args.disable:
            result = disable()
        elif args.resume:
            result = resume()
        elif args.resolve_reviewed_repair:
            result = resolve_reviewed_repair()
        elif args.watch:
            result = watch()
        else:
            result = status()
        print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False, default=str))
        return 0
    except BaseException as exc:
        try:
            event("supervisor_error", error=f"{type(exc).__name__}: {exc}")
        except Exception:
            pass
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
