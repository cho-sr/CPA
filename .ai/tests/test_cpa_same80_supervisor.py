from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cpa_same80_supervisor as supervisor
import cpa_same80_guard as guard


class SupervisorTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory(prefix="same80-supervisor-test-")
        self.root = Path(self.temp.name)
        self.public = self.root / "public"
        self.private = self.root / "private"
        self.state_root = self.root / "state"
        self.public.mkdir()
        self.private.mkdir()
        self.state_root.mkdir()
        self.paths = [
            mock.patch.object(supervisor, "ROOT", self.root),
            mock.patch.object(supervisor, "PROJECT", self.root),
            mock.patch.object(supervisor, "PUBLIC", self.public),
            mock.patch.object(supervisor, "PRIVATE", self.private),
            mock.patch.object(supervisor, "CONFIG", self.root / "config.json"),
            mock.patch.object(supervisor, "STATE_ROOT", self.state_root),
            mock.patch.object(supervisor, "STATE_FILE", self.state_root / "state.json"),
            mock.patch.object(supervisor, "CONTROL_FILE", self.state_root / "control.json"),
            mock.patch.object(supervisor, "LOCK_FILE", self.state_root / "supervisor.lock"),
            mock.patch.object(supervisor, "OWNER_FILE", self.state_root / "supervisor_owner.json"),
            mock.patch.object(supervisor, "EVENTS_FILE", self.state_root / "events.jsonl"),
            mock.patch.object(supervisor, "validate_identity", return_value={
                "task_id": supervisor.TASK_ID, "plan_version": 1,
                "registration_identity_sha256": "test-identity"}),
            mock.patch.object(supervisor, "progress_snapshot", return_value={
                "cells": 0, "naive": 0, "screens": 0, "finals": 0}),
            mock.patch.object(supervisor, "_owner_process", return_value=None),
            mock.patch.object(supervisor, "_task_processes", return_value=[]),
            mock.patch.object(supervisor, "_queue_notification"),
        ]
        for patcher in self.paths:
            patcher.start()
        self.addCleanup(self.cleanup_patches)
        self.write_worker("RUNNING")
        self.write_stage("RUNNING")

    def cleanup_patches(self) -> None:
        for patcher in reversed(self.paths):
            patcher.stop()
        self.temp.cleanup()

    def write_worker(self, state: str, error: str | None = None) -> None:
        value = {"task_id": supervisor.TASK_ID, "plan_version": 1, "state": state,
                 "worker_pid": 10, "worker_start_time_utc": "2026-09-26T10:00:00+00:00"}
        if error:
            value["failure"] = {"error": error, "exit_code": 1}
        supervisor.atomic_json(self.private / "worker_status.json", value)

    def write_stage(self, state: str, error: str | None = None) -> None:
        value = {"task_id": supervisor.TASK_ID, "plan_version": 1, "state": state,
                 "stage": "public_attack"}
        if error:
            value["error"] = error
        supervisor.atomic_json(self.public / "stage_execution.json", value)

    def test_failure_classes_fail_closed(self) -> None:
        self.assertEqual(supervisor.classify_failure({}, {"error": "loss became NaN"}),
                         "NON_NUMERICAL_REVIEW")
        self.assertEqual(supervisor.classify_failure({}, {"error": "checkpoint hash mismatch"}),
                         "INTEGRITY_REVIEW")
        self.assertEqual(supervisor.classify_failure({}, {"error": "AttributeError: missing method"}),
                         "DETERMINISTIC_ERROR_REVIEW")
        self.write_worker("FAILED", "AttributeError: module has no attribute")
        self.write_stage("FAILED", "AttributeError: module has no attribute")
        result = supervisor.tick_locked()
        self.assertEqual(result["state"], "NEEDS_REVIEW")
        self.assertEqual(result["restart_count"], 0)
        self.assertTrue(supervisor._control()["disabled"])

    def test_unexpected_exit_backoff_persists_and_launches_once_when_due(self) -> None:
        first = supervisor.tick_locked()
        self.assertEqual(first["state"], "WAITING_RETRY")
        self.assertEqual(first["restart_count"], 1)
        self.assertEqual(first["retry_delay_seconds"], 30)
        due = supervisor.datetime.fromisoformat(first["next_retry_at_utc"]).timestamp() + 1
        with mock.patch.object(supervisor.time, "time", return_value=due), \
             mock.patch.object(supervisor, "exclusive_lock"), \
             mock.patch.object(supervisor, "inspect_active", return_value=None), \
             mock.patch.object(supervisor, "launch_worker", side_effect=lambda state: state) as launch:
            result = supervisor.tick()
        self.assertEqual(result["state"], "RETRY_READY")
        launch.assert_called_once()
        # A later OS/supervisor invocation reads the durable counter rather than resetting it.
        self.write_worker("RUNNING")
        self.write_stage("RUNNING")
        second = supervisor.tick_locked()
        self.assertEqual(second["restart_count"], 2)
        self.assertEqual(second["retry_delay_seconds"], 120)

    def test_live_orphan_phase_child_is_adopted_not_duplicated(self) -> None:
        self.paths[-2].stop()  # Exercise the real Windows process scanner.
        marker_code = "marker='qacpa.run_same80_bits_r100'; import time; time.sleep(30)"
        child = subprocess.Popen([sys.executable, "-S", "-c", marker_code],
                                 cwd=Path(__file__).resolve().parents[2],
                                 stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                 stderr=subprocess.DEVNULL)
        try:
            with mock.patch.object(supervisor, "launch_worker") as launch:
                result = supervisor.tick_locked()
            self.assertEqual(result["state"], "RUNNING")
            self.assertEqual(result["active_worker"]["pid"], child.pid)
            self.assertEqual(result["active_worker"]["role"], "research_process")
            launch.assert_not_called()
        finally:
            child.terminate()
            child.wait(timeout=10)

    def test_retry_budget_exhaustion_persists_review(self) -> None:
        supervisor.atomic_json(supervisor.STATE_FILE, {
            "task_id": supervisor.TASK_ID, "plan_version": 1,
            "identity": {"registration_identity_sha256": "test-identity"},
            "restart_count": 3, "high_water": {"cells": 0, "naive": 0, "screens": 0, "finals": 0},
            "next_retry_at_utc": None, "active_worker": None,
        })
        result = supervisor.tick_locked()
        self.assertEqual(result["state"], "NEEDS_REVIEW")
        self.assertIn("budget exhausted", result["blocker"])
        self.assertTrue(supervisor._control()["disabled"])

    def test_user_stop_survives_ticks_until_explicit_resume(self) -> None:
        supervisor._disable("test stop", user=True)
        result = supervisor.tick_locked()
        self.assertEqual(result["state"], "DISABLED")
        self.assertEqual(result.get("restart_count", 0), 0)
        self.assertEqual(supervisor._control()["kind"], "USER_STOP")

    def test_completed_gate_resumes_report_only(self) -> None:
        self.assertEqual(supervisor.phases_to_resume({"status": "PUBLIC_GATE_PASSED"}, {}),
                         ("report",))
        self.assertEqual(supervisor.phases_to_resume({}, {}), ("run", "gate", "report"))
        self.assertEqual(supervisor.phases_to_resume({}, {
            "status": "PRIVATE_EVALUATION_COMPLETED"}), ())

    def test_generated_worker_wrapper_is_syntax_only_and_omits_prepare(self) -> None:
        code = supervisor._make_worker_code()
        compile(code, "<same80-supervised-worker>", "exec")
        self.assertIn("supervisor.phases_to_resume", code)
        self.assertIn("'prepare' not in", code)

    def test_unavailable_peer_leaves_one_durable_pending_notification(self) -> None:
        self.paths[-1].stop()
        with mock.patch.object(supervisor, "_bound_peer", return_value=False):
            state = {"state": "NEEDS_REVIEW", "notifications": {}}
            supervisor._queue_notification(state, "needs_review", "test blocker")
        item = state["notifications"]["needs_review"]
        self.assertEqual(item["state"], "PENDING")
        self.assertEqual(item["attempts"], 0)
        self.assertTrue(Path(item["message_file"]).is_file())

    def test_exclusive_lock_rejects_a_second_process(self) -> None:
        lock = self.state_root / "duplicate.lock"
        child = """import sys;sys.path.insert(0,'.ai');import cpa_same80_supervisor as s;from pathlib import Path
try:
 with s.exclusive_lock(Path(sys.argv[1])): print('ACQUIRED')
except s.SupervisorError: print('BLOCKED')
"""
        with supervisor.exclusive_lock(lock):
            result = subprocess.run([sys.executable, "-B", "-c", child, str(lock)],
                                    cwd=Path(__file__).resolve().parents[2], capture_output=True,
                                    text=True, encoding="utf-8", timeout=15)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), "BLOCKED")

    def test_reviewed_repair_transition_allows_only_the_named_runner_change(self) -> None:
        runner_file = self.root / "run_same80.py"
        runner_file.write_text("reviewed repaired runner", encoding="utf-8")
        runner_key = runner_file.resolve().as_posix()
        identity = {"task_id": supervisor.TASK_ID, "config_sha256": "config-hash",
                    "code_sha256": {runner_key: "a" * 64}}
        handoff = self.root / "repair.md"
        handoff.write_bytes(b"reviewed implementation authorization")
        report = self.state_root / "repair_validation.json"
        report.write_text('{"focused_tests":"passed"}\n', encoding="utf-8")
        transition_path = self.state_root / "reviewed_repair_transition.json"
        with mock.patch.object(supervisor, "ROOT", self.root), \
             mock.patch.object(supervisor, "REPAIR_HANDOFF", handoff), \
             mock.patch.object(supervisor, "REPAIR_HANDOFF_SHA256", supervisor.sha256(handoff)), \
             mock.patch.object(supervisor, "REPAIR_TRANSITION_FILE", transition_path), \
             mock.patch.object(supervisor, "REPAIR_VALIDATION_FILE", report), \
             mock.patch.object(supervisor, "REPAIR_RUNNER_FILE", runner_file), \
             mock.patch.object(supervisor, "REPAIR_RUNNER_KEY", runner_key):
            transition = {
                "schema": supervisor.REPAIR_SCHEMA,
                "status": "VALIDATED",
                "task_id": supervisor.TASK_ID,
                "plan_version": supervisor.PLAN_VERSION,
                "amendment_id": "CPA_SAME80_SCORE_REPAIR_20260926",
                "authorization_handoff_sha256": supervisor.sha256(handoff),
                "supervisor_registration_identity_sha256": supervisor.hashlib.sha256(
                    supervisor.canonical(identity)).hexdigest(),
                "config_sha256": "config-hash",
                "allowed_code_changes": {runner_key: {
                    "before_sha256": "a" * 64,
                    "after_sha256": supervisor.sha256(runner_file)}},
                "checkpoint_provenance": {
                    "checkpoint_sha256": "b40e114e85317563996bad4b8e923c6ed1ed0548a3d0034ac9d54d154c65e6ff"},
                "validation_report": {
                    "path": report.relative_to(self.root).as_posix(),
                    "sha256": supervisor.sha256(report)},
            }
            supervisor.atomic_json(transition_path, transition)
            self.assertEqual(supervisor._reviewed_repair_transition(identity), transition)
            transition["allowed_code_changes"]["unrelated.py"] = {
                "before_sha256": "c" * 64, "after_sha256": "d" * 64}
            supervisor.atomic_json(transition_path, transition)
            with self.assertRaisesRegex(supervisor.SupervisorError, "does not match this deployment"):
                supervisor._reviewed_repair_transition(identity)

    def test_reviewed_followup_failure_requires_prior_launch_and_archived_transition(self) -> None:
        original_failure = {
            "worker_pid": 14680,
            "error": "AttributeError: module 'qacpa.staged_fia' has no attribute '_device_state'",
        }
        prior_transition = {
            "schema": supervisor.REPAIR_SCHEMA,
            "status": "VALIDATED",
            "task_id": supervisor.TASK_ID,
            "plan_version": supervisor.PLAN_VERSION,
            "amendment_id": "CPA_SAME80_SCORE_REPAIR_20260926",
            "failure_provenance": original_failure,
        }
        archive = self.state_root / "reviewed_repair_transition_prior.json"
        supervisor.atomic_json(archive, prior_transition)
        prior_hash = supervisor.sha256(archive)
        resolution = {
            "status": "LAUNCHED",
            "amendment_id": "CPA_SAME80_SCORE_REPAIR_20260926",
            "transition_sha256": prior_hash,
            "launched_worker_pid": 11808,
            "launched_worker_created_ms": 1790429319044,
            "failure_provenance": original_failure,
        }
        transition = {
            "failure_provenance": {"error": "KeyError: 'attestation_sha256'"},
            "followup_repair": {
                "prior_transition_archive_path": archive.relative_to(self.root).as_posix(),
                "prior_transition_sha256": prior_hash,
                "prior_worker_pid": 11808,
                "prior_worker_created_ms": 1790429319044,
                "prior_failure_provenance": original_failure,
            },
        }
        self.assertTrue(supervisor._reviewed_repair_followup_matches(
            {"reviewed_repair_resolution": resolution}, transition))
        bad = json.loads(json.dumps(transition))
        bad["followup_repair"]["prior_worker_pid"] = 99999
        self.assertFalse(supervisor._reviewed_repair_followup_matches(
            {"reviewed_repair_resolution": resolution}, bad))
        bad = json.loads(json.dumps(transition))
        bad["failure_provenance"]["error"] = "ValueError: unrelated failure"
        self.assertFalse(supervisor._reviewed_repair_followup_matches(
            {"reviewed_repair_resolution": resolution}, bad))

    def test_task_guard_blocks_only_disabled_task_invocations(self) -> None:
        control = self.state_root / "guard-control.json"
        control.write_text(json.dumps({"task_id": supervisor.TASK_ID, "disabled": True}),
                           encoding="utf-8")
        with mock.patch.object(guard, "CONTROL", control), \
             mock.patch.object(sys, "argv", ["qacpa.run_same80_bits_r100", "--phase", "run"]), \
             mock.patch.dict(os.environ, {}, clear=False):
            with self.assertRaises(SystemExit):
                guard.enforce_if_disabled()
        with mock.patch.object(guard, "CONTROL", control), \
             mock.patch.object(sys, "argv", ["unrelated.py"]):
            guard.enforce_if_disabled()


if __name__ == "__main__":
    unittest.main()
