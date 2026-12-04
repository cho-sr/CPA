"""Send one explicit message to a pinned existing Planner, Executor or Reviewer."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import uuid

from relay import ROOT, RelayError
from visible_bridge import check_peer, deliver_claude, deliver_codex, read_json


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--to", choices=("planner", "executor", "reviewer"), required=True)
    content = parser.add_mutually_exclusive_group(required=True)
    content.add_argument("--message")
    content.add_argument("--message-file", type=Path)
    args = parser.parse_args()
    message = args.message_file.read_text(encoding="utf-8-sig") if args.message_file else args.message
    if not message.strip():
        raise RelayError("Message cannot be empty.")
    if args.to == "planner":
        peer = read_json(ROOT / ".ai/relay-runs/visible/peers.json", {}).get("CODEX")
    elif args.to == "executor":
        peer = read_json(ROOT / ".ai/relay-runs/executor/peer.json")
    else:
        peer = read_json(ROOT / ".ai/relay-runs/visible/peers.json", {}).get("CLAUDE")
    if not peer:
        raise RelayError(f"No pinned {args.to} Codex peer.")
    check_peer(peer, "claude.exe" if args.to == "reviewer" else "codex.exe")
    if args.to == "executor":
        from executor_bridge import HANDOFF, header, required_runtime, runtime_settings
        model, effort = required_runtime(header(HANDOFF.read_bytes()))
        runtime_settings(peer, model, effort)
    folder = ROOT / ".ai/relay-runs/direct" / str(uuid.uuid4())
    folder.mkdir(parents=True)
    (folder / "notice.txt").write_text(message, encoding="utf-8")
    deliver = deliver_claude if args.to == "reviewer" else deliver_codex
    receipt = deliver(peer, message, folder)
    print(json.dumps({"to": args.to, "peer": peer["id"], "receipt": receipt,
                      "folder": str(folder)}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (RelayError, OSError, ValueError) as error:
        print(f"Peer message failed: {error}", file=sys.stderr)
        raise SystemExit(1)
