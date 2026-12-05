
import unittest

from unittest.mock import patch

import test_recovery_integration as integration

from workflow.resume import resume_research

from workflow.recovery import (
    recover_research_state,
    get_research_history,
    find_recovery_checkpoint
)


class ResumeTests(unittest.TestCase):

    def setUp(self):

        self.fixture = (
            integration.RecoveryIntegrationTests()
        )

        self.addCleanup(
            self.fixture.doCleanups
        )

        self.fixture.setUp()

    def create_failed_session(
        self,
        node="evaluator",
        **kwargs
    ):

        return self.fixture.execute_failed_research(
            node,
            **kwargs
        )

    def restore_agent(self, node):

        simulator = getattr(
            self.fixture,
            f"simulate_{node}"
        )

        self.fixture.agents[node].side_effect = (
            simulator
        )

    def resume_session(self, failed_state):

        return resume_research(
            thread_id=failed_state["thread_id"],
            db_path=self.fixture.db_path
        )

    def test_01_evaluator_resume(self):

        failed = self.create_failed_session()

        self.restore_agent("evaluator")

        result = self.resume_session(failed)

        self.assertEqual(
            result["status"],
            "completed"
        )

    def test_02_same_thread_id(self):

        failed = self.create_failed_session()

        self.restore_agent("evaluator")

        result = self.resume_session(failed)

        self.assertEqual(
            result["thread_id"],
            failed["thread_id"]
        )

    def test_03_no_repeated_planning(self):

        failed = self.create_failed_session()

        planner_calls = (
            self.fixture.agents["planner"].call_count
        )

        self.restore_agent("evaluator")

        self.resume_session(failed)

        self.assertEqual(
            self.fixture.agents["planner"].call_count,
            planner_calls
        )

    def test_04_no_repeated_research(self):

        failed = self.create_failed_session()

        researcher_calls = (
            self.fixture.agents["researcher"].call_count
        )

        self.restore_agent("evaluator")

        self.resume_session(failed)

        self.assertEqual(
            self.fixture.agents["researcher"].call_count,
            researcher_calls
        )

    def test_05_correct_resume_execution(self):

        failed = self.create_failed_session()

        self.restore_agent("evaluator")

        self.fixture.execution_history.clear()

        self.resume_session(failed)

        self.assertEqual(
            self.fixture.execution_history,
            ["evaluator", "writer"]
        )

    def test_06_evidence_preserved(self):

        failed = self.create_failed_session()

        self.restore_agent("evaluator")

        result = self.resume_session(failed)

        self.assertEqual(
            result["evidence"],
            failed["evidence"]
        )

    def test_07_iteration_preserved(self):

        failed = self.create_failed_session()

        self.restore_agent("evaluator")

        result = self.resume_session(failed)

        self.assertEqual(
            result["iteration"],
            failed["iteration"]
        )

    def test_08_failure_cleared(self):

        failed = self.create_failed_session()

        self.restore_agent("evaluator")

        result = self.resume_session(failed)

        self.assertIsNone(
            result["failure"]
        )

        self.assertEqual(
            result["stop_reason"],
            "evidence_sufficient"
        )

    def test_09_report_generated(self):

        failed = self.create_failed_session()

        self.restore_agent("evaluator")

        result = self.resume_session(failed)

        self.assertTrue(
            result["final_report"].startswith(
                "# Research Report"
            )
        )

        self.assertEqual(
            result["citations"],
            ["S1"]
        )

    def test_10_resumed_state_persisted(self):

        failed = self.create_failed_session()

        self.restore_agent("evaluator")

        result = self.resume_session(failed)

        saved = recover_research_state(
            thread_id=failed["thread_id"],
            db_path=self.fixture.db_path
        )

        self.assertEqual(saved, result)

    def test_11_original_failure_preserved(self):

        failed = self.create_failed_session()

        selection = find_recovery_checkpoint(
            thread_id=failed["thread_id"],
            db_path=self.fixture.db_path
        )

        self.restore_agent("evaluator")

        self.resume_session(failed)

        history = get_research_history(
            thread_id=failed["thread_id"],
            db_path=self.fixture.db_path
        )

        original = next(
            checkpoint
            for checkpoint in history
            if checkpoint["checkpoint_id"]
            == selection["failed_checkpoint_id"]
        )

        self.assertEqual(
            original["state"],
            failed
        )

    def test_12_permanent_failure_rejected(self):

        failed = self.create_failed_session(
            node="planner",
            permanent=True
        )

        with self.assertRaises(ValueError):

            self.resume_session(failed)

    def test_13_completed_session_rejected(self):

        result = self.fixture.execute_research()

        with self.assertRaises(ValueError):

            self.resume_session(result)

    def test_14_invalid_thread_id(self):

        with self.assertRaises(ValueError):

            resume_research(
                thread_id="invalid-id",
                db_path=self.fixture.db_path
            )

    def test_15_no_new_session_created(self):

        failed = self.create_failed_session()

        self.restore_agent("evaluator")

        with patch(
            "workflow.session.generate_thread_id",
            side_effect=AssertionError(
                "Resume must not create a new thread ID."
            )
        ):

            result = self.resume_session(failed)

        self.assertEqual(
            result["thread_id"],
            failed["thread_id"]
        )

        self.assertEqual(
            result["created_at"],
            failed["created_at"]
        )

    def test_16_resume_execution_summary(self):

        failed = self.create_failed_session()

        original_execution = list(
            self.fixture.execution_history
        )

        self.restore_agent("evaluator")

        self.fixture.execution_history.clear()

        result = self.resume_session(failed)

        print("\n" + "=" * 60)

        print("RESEARCH RESUME VALIDATION")

        print("=" * 60)

        print(
            "Thread ID:",
            result["thread_id"]
        )

        print(
            "Original execution:",
            " -> ".join(original_execution)
        )

        print(
            "Original status:",
            failed["status"]
        )

        print(
            "Resumed execution:",
            " -> ".join(
                self.fixture.execution_history
            )
        )

        print(
            "Final status:",
            result["status"]
        )

        print(
            "Evidence preserved:",
            len(result["evidence"])
        )

        print(
            "Research iterations:",
            result["iteration"]
        )

        self.assertEqual(
            result["status"],
            "completed"
        )

        self.assertEqual(
            self.fixture.execution_history,
            ["evaluator", "writer"]
        )

        print("Research resume: PASSED")

        print("=" * 60)


if __name__ == "__main__":

    unittest.main(verbosity=2)
