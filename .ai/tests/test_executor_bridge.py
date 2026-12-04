from pathlib import Path
import json
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).parents[1]))
import executor_bridge as bridge


class ExecutorBridgeTests(unittest.TestCase):
    def setUp(self):
        self.peer = {"id": "test-thread", "pid": 3140, "started": "/Date(1000)/"}
        self.daemon = {"pid": 2588, "started": "/Date(2000)/"}

    def managed_thread(self, folder, **overrides):
        meta = {"id": self.peer["id"], "originator": "codex-tui", "cwd": str(bridge.ROOT)}
        meta.update(overrides)
        path = Path(folder) / "rollout.jsonl"
        path.write_text(json.dumps({"type": "session_meta", "payload": meta}), encoding="utf-8")
        return (str(bridge.ROOT), "gpt-6-luna", "xhigh", str(path), "vscode")

    def test_legacy_cli_uses_its_own_process(self):
        thread = (str(bridge.ROOT), "gpt-6-luna", "xhigh", "unused", "cli")
        self.assertIs(bridge.runtime_process(self.peer, thread), self.peer)

    def test_tui_with_vscode_source_uses_verified_daemon(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(
                bridge, "managed_daemon_identity", return_value=self.daemon):
            self.assertEqual(bridge.runtime_process(self.peer, self.managed_thread(folder)), self.daemon)

    def test_real_vscode_originator_is_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            thread = self.managed_thread(folder, originator="codex_vscode")
            with self.assertRaises(bridge.RelayError):
                bridge.runtime_process(self.peer, thread)

    def test_unrelated_thread_and_workspace_are_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            for change in ({"id": "different"}, {"cwd": str(Path(folder))}):
                with self.subTest(change=change), self.assertRaises(bridge.RelayError):
                    bridge.runtime_process(self.peer, self.managed_thread(folder, **change))

    def test_replaced_daemon_is_rejected(self):
        peer = dict(self.peer, runtime_process={"pid": 2588, "started": "/Date(1999)/"})
        with tempfile.TemporaryDirectory() as folder, patch.object(
                bridge, "managed_daemon_identity", return_value=self.daemon):
            with self.assertRaises(bridge.RelayError):
                bridge.runtime_process(peer, self.managed_thread(folder))

    def test_missing_rollout_is_rejected(self):
        thread = (str(bridge.ROOT), "gpt-6-luna", "xhigh", "missing-rollout", "vscode")
        with self.assertRaises(bridge.RelayError):
            bridge.runtime_process(self.peer, thread)

    def test_required_runtime_accepts_current_luna_handoff(self):
        self.assertEqual(
            bridge.required_runtime({
                "REQUIRED_MODEL": "gpt-5.6-luna",
                "REQUIRED_REASONING_EFFORT": "xhigh",
            }),
            ("gpt-5.6-luna", "xhigh"),
        )

    def test_required_runtime_keeps_legacy_astra_compatibility(self):
        self.assertEqual(
            bridge.required_runtime({
                "REQUIRED_MODEL": "Astra",
                "REQUIRED_REASONING_EFFORT": "high",
            }),
            ("gpt-6-astra", "high"),
        )

    def test_parse_current_turn_log(self):
        body = "turn{model=gpt-5.6-luna codex.turn.reasoning_effort=xhigh}"
        self.assertEqual(bridge.parse_runtime_log(body), ("gpt-5.6-luna", "xhigh"))

    def test_parse_legacy_thread_settings_log(self):
        body = ('op: ThreadSettings settings: Settings { model: "gpt-6-astra", '
                'reasoning_effort: Some(Ultra) }')
        self.assertEqual(bridge.parse_runtime_log(body), ("gpt-6-astra", "ultra"))

    def test_invalid_required_runtime_fails_closed(self):
        with self.assertRaises(bridge.RelayError):
            bridge.required_runtime({"REQUIRED_MODEL": "", "REQUIRED_REASONING_EFFORT": "xhigh"})


if __name__ == "__main__":
    unittest.main()
