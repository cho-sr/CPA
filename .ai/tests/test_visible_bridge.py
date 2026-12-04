import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).parents[1]))
import visible_bridge as bridge


def write_turn(path, text="proposal"):
    path.write_text("## Turn 1\n\nFROM: CODEX\nROLE: PROPOSER\nSTATUS: PROPOSAL\n"
                    f"NEXT: CLAUDE\n\n### Proposal\n{text}\n", encoding="utf-8")
    snapshot = path.read_bytes()
    return hashlib.sha256(snapshot).hexdigest(), bridge.latest_turn(snapshot.decode())


class VisibleBridgeTests(unittest.TestCase):
    def test_claude_updater_renamed_image_in_install_directory_is_accepted(self):
        installed = Path("install") / "claude.exe"
        identity = {"Name": "claude.exe.old.1790411063049",
                    "ExecutablePath": str(installed.with_name("claude.exe.old.1790411063049"))}
        with patch.object(bridge, "find_cli", return_value=str(installed)):
            self.assertTrue(bridge.matches_executable(identity, "claude.exe"))
            self.assertFalse(bridge.matches_executable(identity, "codex.exe"))
            identity["ExecutablePath"] = str(Path("elsewhere") / identity["Name"])
            self.assertFalse(bridge.matches_executable(identity, "claude.exe"))

    def test_arbitrary_executable_suffix_is_rejected(self):
        self.assertFalse(bridge.matches_executable({"Name": "claude.exe.old.invalid"}, "claude.exe"))

    @unittest.skipUnless(os.name == "nt", "Windows process APIs only")
    def test_process_identity_works_without_wmi(self):
        identity = bridge.process_identity(os.getpid())
        self.assertEqual(identity["ProcessId"], os.getpid())
        self.assertTrue(identity["Name"].lower().endswith("python.exe"))
        self.assertRegex(identity["CreationDate"], r"^/Date\(\d+\)/$")

    def test_duplicate_and_handoff_limit_fail_closed(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(bridge, "RUNTIME", Path(folder) / "runtime"):
            path = Path(folder) / "RELAY.md"
            digest, turn = write_turn(path)
            bridge.reserve(path, digest, "CLAUDE", turn, 1)
            with self.assertRaisesRegex(bridge.RelayError, "중복"):
                bridge.reserve(path, digest, "CLAUDE", turn, 1)
            digest, turn = write_turn(path, "a different proposal")
            with self.assertRaisesRegex(bridge.RelayError, "최대"):
                bridge.reserve(path, digest, "CLAUDE", turn, 1)

    def test_relay_changed_before_delivery_is_not_sent(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(bridge, "RUNTIME", Path(folder) / "runtime"):
            path = Path(folder) / "RELAY.md"
            digest, turn = write_turn(path)
            write_turn(path, "external change")
            with self.assertRaisesRegex(bridge.RelayError, "바뀌"):
                bridge.reserve(path, digest, "CLAUDE", turn, 6)

    def test_interleaved_reply_receipts_preserve_each_other(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(bridge, "RUNTIME", Path(folder) / "runtime"):
            path = Path(folder) / "RELAY.md"
            digest, turn = write_turn(path)
            key, first = bridge.reserve(path, digest, "CLAUDE", turn, 6)
            digest, turn = write_turn(path, "reply")
            _, second = bridge.reserve(path, digest, "CODEX", turn, 6)
            bridge.finish_delivery(key, second, "accepted", {"queued": True})
            bridge.finish_delivery(key, first, "accepted", {"success": True})
            records = bridge.read_json(bridge.RUNTIME / "deliveries.json")[key]
            self.assertEqual([e["state"] for e in records], ["accepted", "accepted"])

    def test_reused_pid_is_rejected(self):
        peer = {"pid": 1, "started": "old", "id": "unused"}
        with patch.object(bridge, "process_identity", return_value={"Name": "claude.exe", "CreationDate": "new"}):
            with self.assertRaises(bridge.RelayError):
                bridge.check_peer(peer, "claude.exe")

    def test_final_notice_does_not_trigger_another_reply(self):
        final = {"FROM": "CLAUDE", "number": 3, "NEXT": "USER", "STATUS": "CONSENSUS"}
        message = bridge.make_notice(Path("test.md"), final, "CODEX", "abc")
        self.assertIn("final notification", message)
        self.assertIn("Do not append a new turn", message)
        self.assertNotIn("visible_bridge.py --to", message)

    def test_normal_notice_returns_to_existing_peer(self):
        turn = {"FROM": "CODEX", "number": 2, "NEXT": "CLAUDE", "STATUS": "PROPOSAL"}
        message = bridge.make_notice(Path("한글 경로.md"), turn, "CLAUDE", "abc")
        self.assertIn("visible_bridge.py --to CODEX", message)
        self.assertIn("normal visible text", message)
        self.assertIn("courier session", message)

    def test_courier_must_prove_exact_message_and_target_delivery(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "output.jsonl"
            def emit(target="cpa-74", message="notice", success=True, extra=False):
                call = {"type": "assistant", "message": {"content": [
                    {"type": "tool_use", "name": "SendMessage", "id": "id1",
                     "input": {"to": target, "message": message}}]}}
                result = {"type": "user", "message": {"content": [
                    {"type": "tool_result", "tool_use_id": "id1"}]},
                    "tool_use_result": {"success": success, "msg_id": "receipt"}}
                events = [call, result, {"type": "result", "is_error": False}]
                if extra:
                    events[0]["message"]["content"].append(
                        {"type": "tool_use", "name": "SendMessage", "id": "id2", "input": {}})
                path.write_text("\n".join(json.dumps(e) for e in events), encoding="utf-8")
            emit()
            self.assertTrue(bridge.check_courier_receipt(path, "cpa-74", "notice")["success"])
            for kwargs in [{"target": "wrong"}, {"message": "changed"}, {"success": False}, {"extra": True}]:
                emit(**kwargs)
                with self.subTest(kwargs=kwargs), self.assertRaises(bridge.RelayError):
                    bridge.check_courier_receipt(path, "cpa-74", "notice")


if __name__ == "__main__":
    unittest.main()
