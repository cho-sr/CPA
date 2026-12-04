"""Startup guard for manual Same80 task launches; it reads only durable controls."""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys


TASK_ID = "CPA_SAME80_BITS87654_R100_SCREEN3_20260926"
CONTROL = Path(__file__).resolve().parent / "relay-runs/supervisors" / TASK_ID / "control.json"


def enforce_if_disabled() -> None:
    command = " ".join(str(x) for x in (*getattr(sys, "orig_argv", ()), *sys.argv)).casefold()
    task_launch = (
        os.environ.get("CPA_SAME80_TASK_ID") == TASK_ID
        or "run_same80_bits_r100.py" in command
        or "qacpa.run_same80_bits_r100" in command
        or "same80_bits87654_r100_s5k_k3_f25k.json" in command
    )
    if not task_launch:
        return
    try:
        control = json.loads(CONTROL.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return
    except (OSError, json.JSONDecodeError) as exc:
        raise SystemExit(f"Same80 launch blocked: task recovery control is unreadable ({exc}).")
    if control.get("task_id") == TASK_ID and control.get("disabled"):
        raise SystemExit("Same80 launch blocked: automatic recovery is disabled for this task.")
