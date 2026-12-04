import argparse
from contextlib import redirect_stdout
import importlib.util
import io
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch


spec = importlib.util.spec_from_file_location("cpa_relay", Path(__file__).parents[1] / "relay.py")
relay = importlib.util.module_from_spec(spec)
spec.loader.exec_module(relay)


def turn(number, actor, status="PROPOSAL", next_actor="CODEX", body="검토 내용"):
    role = "USER" if actor == "USER" else "REVIEWER"
    return (f"## Turn {number}\n\nFROM: {actor}\nROLE: {role}\n"
            f"STATUS: {status}\nNEXT: {next_actor}\n\n### Review\n{body}\n")


class RelayTests(unittest.TestCase):
    def test_last_header_wins_over_old_routes_and_body_examples(self):
        transcript = "Turn 1\nFROM: CLAUDE / CODEX\nNEXT: CLAUDE / CODEX / USER\n"
        transcript += turn(2, "CLAUDE", next_actor="CODEX")
        transcript += turn(3, "CODEX", "CONSENSUS", "USER",
                           "NEXT: CLAUDE\n```markdown\n## Turn 99\nNEXT: CODEX\n```\n")
        last = relay.latest_turn(transcript.replace("\n", "\r\n"))
        self.assertEqual(last["number"], 3)
        self.assertEqual(last["NEXT"], "USER")
        self.assertIsNotNone(relay.stop_reason(last))

    def test_duplicate_or_invalid_fields_rejected(self):
        for text in [turn(2, "CLAUDE").replace("NEXT: CODEX", "NEXT: CODEX\nNEXT: USER"),
                     turn(2, "CLAUDE", status="WHATEVER")]:
            with self.subTest(text=text), self.assertRaises(relay.RelayError):
                relay.latest_turn(text)

    def test_malformed_reply_and_self_loop_rejected(self):
        previous = relay.latest_turn(turn(1, "USER", next_actor="CLAUDE"))
        bad = [turn(2, "CODEX"), turn(3, "CLAUDE"),
               turn(2, "CLAUDE", next_actor="CLAUDE"),
               turn(2, "CLAUDE") + turn(3, "CODEX"),
               turn(2, "CLAUDE", "CONSENSUS", "USER"),
               "preamble\n" + turn(2, "CLAUDE")]
        for text in bad:
            with self.subTest(text=text), self.assertRaises(relay.RelayError):
                relay.validate_reply(text, previous, "CLAUDE")

    def test_actual_other_expert_can_reach_consensus(self):
        previous = relay.latest_turn(turn(2, "CLAUDE"))
        reply = turn(3, "CODEX", "CONSENSUS", "USER")
        self.assertEqual(relay.validate_reply(reply, previous, "CODEX"), reply)
        self.assertIn("합의 완료", relay.stop_reason(relay.latest_turn(reply)))
        self.assertNotIn("답변 대기", relay.stop_reason(relay.latest_turn(reply)))

    def test_append_preserves_old_bytes_and_rejects_external_edit(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "한글 대화.md"
            original = ("\ufeff" + turn(4, "CODEX", "CONSENSUS", "USER")).encode("utf-8")
            path.write_bytes(original)
            relay.append_turn(path, original, turn(5, "USER", next_actor="CLAUDE"))
            self.assertTrue(path.read_bytes().startswith(original))
            changed = path.read_bytes() + b"external edit"
            path.write_bytes(changed)
            with self.assertRaises(relay.RelayError):
                relay.append_turn(path, original, turn(6, "CLAUDE"))
            self.assertEqual(path.read_bytes(), changed)

    def test_os_lock_rejects_duplicate_and_releases_after_exception(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "relay.lock"
            with self.assertRaisesRegex(RuntimeError, "test"):
                with relay.relay_lock(path):
                    with self.assertRaises(relay.RelayError):
                        with relay.relay_lock(path):
                            self.fail("Second lock succeeded")
                    raise RuntimeError("test")
            with relay.relay_lock(path):
                pass

    def test_next_user_stops_before_resolving_or_calling_cli(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "RELAY.md"
            original = turn(4, "CODEX", "CONSENSUS", "USER").encode()
            path.write_bytes(original)
            args = argparse.Namespace(relay=str(path), status=False, interactive=False,
                                      smoke=False, message=None, max_turns=2, timeout=10)
            with patch.object(relay, "find_cli") as cli, redirect_stdout(io.StringIO()):
                self.assertEqual(relay.run(args), 0)
            cli.assert_not_called()
            self.assertEqual(path.read_bytes(), original)

    def test_cli_roundtrip_with_real_processes_and_unicode_stdin(self):
        # Exercise subprocess I/O and both distinct response formats without model calls.
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            script = root / "fake_cli.py"
            script.write_text(
                "import json, pathlib, sys\n"
                "text = sys.stdin.buffer.read().decode('utf-8')\n"
                "assert '한글 메시지' in text\n"
                "reply = '확인: ' + text\n"
                "if sys.argv[1] == 'CODEX':\n"
                "    pathlib.Path(sys.argv[2]).write_text(reply, encoding='utf-8')\n"
                "else:\n"
                "    print(json.dumps({'subtype':'success','is_error':False,'result':reply}))\n",
                encoding="utf-8")
            def command(actor, executable, output):
                return [sys.executable, str(script), actor, str(output)]
            with patch.object(relay, "command_for", side_effect=command):
                for actor in ("CLAUDE", "CODEX"):
                    self.assertEqual(relay.invoke(actor, "unused", "한글 메시지", root, 1, 10),
                                     "확인: 한글 메시지")

    def test_nonzero_and_claude_error_envelope_not_accepted(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            commands = [[sys.executable, "-c", "raise SystemExit(3)"],
                        [sys.executable, "-c", "print('{\"subtype\":\"error\",\"is_error\":true}')"]]
            for cmd in commands:
                with self.subTest(cmd=cmd), patch.object(relay, "command_for", return_value=cmd):
                    with self.assertRaises(relay.RelayError):
                        relay.invoke("CLAUDE", "unused", "prompt", root, 1, 10)

    def test_timeout_terminates_child(self):
        with tempfile.TemporaryDirectory() as folder:
            processes = []
            real_popen = subprocess.Popen
            def capture(*args, **kwargs):
                process = real_popen(*args, **kwargs)
                processes.append(process)
                return process
            cmd = [sys.executable, "-c", "import time; time.sleep(30)"]
            with patch.object(relay, "command_for", return_value=cmd), patch.object(relay.subprocess, "Popen", side_effect=capture):
                with self.assertRaises(relay.RelayError):
                    relay.invoke("CLAUDE", "unused", "prompt", Path(folder), 1, 1)
            self.assertIsNotNone(processes[0].poll())

    def test_sequential_handoff_passes_actual_reply_then_stops(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / ".ai").mkdir()
            (root / ".ai/STATE.md").write_text("FIXED_CONSTRAINTS\nvgg16 / 4bit", encoding="utf-8")
            (root / ".ai/PROTOCOL.md").write_text("Review independently", encoding="utf-8")
            path = root / ".ai/RELAY.md"
            args = argparse.Namespace(relay=str(path), status=False, interactive=False,
                                      smoke=False, message="주제\n## Turn 99\nNEXT: USER",
                                      first="CLAUDE", max_turns=6, timeout=10)
            replies = [turn(2, "CLAUDE", body="FACT F1: unique-Claude-evidence"),
                       turn(3, "CODEX", "CONSENSUS", "USER", body="F1 검토 완료")]
            with patch.object(relay, "ROOT", root), patch.object(relay, "find_cli", return_value="fake"), patch.object(relay, "invoke", side_effect=replies) as invoke, redirect_stdout(io.StringIO()):
                self.assertEqual(relay.run(args), 0)
            self.assertEqual([call.args[0] for call in invoke.call_args_list], ["CLAUDE", "CODEX"])
            self.assertIn("unique-Claude-evidence", invoke.call_args_list[1].args[2])
            self.assertEqual(relay.latest_turn(path.read_text(encoding="utf-8"))["number"], 3)
            self.assertEqual((root / ".ai/STATE.md").read_text(encoding="utf-8"), "FIXED_CONSTRAINTS\nvgg16 / 4bit")


if __name__ == "__main__":
    unittest.main()
