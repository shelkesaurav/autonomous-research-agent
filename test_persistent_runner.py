
import unittest

from pathlib import Path

from tempfile import TemporaryDirectory

from types import SimpleNamespace

from unittest.mock import patch, MagicMock

from workflow.persistent_runner import (
    run_persistent_research
)


class PersistentRunnerTests(unittest.TestCase):

    def setUp(self):

        self.temp_dir = TemporaryDirectory()

        self.addCleanup(self.temp_dir.cleanup)

        self.db_path = (
            Path(self.temp_dir.name)
            / "research_checkpoints.db"
        )

        self.question = "Compare ReAct and Reflexion."

        self.mock_graph = MagicMock()

        self.final_state = None

        self.mock_graph.invoke.side_effect = (
            self.simulate_success
        )

        self.mock_graph.get_state.side_effect = (
            self.get_saved_state
        )

    def simulate_success(
        self,
        initial_state,
        config,
        **kwargs
    ):

        self.final_state = {
            **initial_state,
            "status": "completed",
            "iteration": 1,
            "evaluated_iteration": 1,
            "is_sufficient": True,
            "evaluation_score": 0.95,
            "stop_reason": "evidence_sufficient",
            "final_report": "# Research Report"
        }

        return self.final_state

    def get_saved_state(self, config):

        return SimpleNamespace(
            values=self.final_state
        )

    def execute_runner(self, **kwargs):

        parameters = {
            "question": self.question,
            "research_mode": "hybrid",
            "max_iterations": 3,
            "db_path": self.db_path
        }

        parameters.update(kwargs)

        with patch(
            "workflow.persistent_runner.build_checkpointed_graph",
            return_value=self.mock_graph
        ):

            return run_persistent_research(
                **parameters
            )

    def test_01_successful_execution(self):

        result = self.execute_runner()

        self.assertEqual(
            result["status"],
            "completed"
        )

    def test_02_database_created(self):

        self.execute_runner()

        self.assertTrue(
            self.db_path.exists()
        )

    def test_03_session_metadata_present(self):

        result = self.execute_runner()

        self.assertIn("thread_id", result)

        self.assertIn("created_at", result)

    def test_04_thread_id_consistency(self):

        result = self.execute_runner()

        config = (
            self.mock_graph.invoke.call_args
            .kwargs["config"]
        )

        self.assertEqual(
            result["thread_id"],
            config["configurable"]["thread_id"]
        )

    def test_05_synchronous_durability(self):

        self.execute_runner()

        self.assertEqual(
            self.mock_graph.invoke.call_args
            .kwargs["durability"],
            "sync"
        )

    def test_06_iteration_configuration(self):

        result = self.execute_runner(
            max_iterations=5
        )

        config = (
            self.mock_graph.invoke.call_args
            .kwargs["config"]
        )

        self.assertEqual(
            result["max_iterations"],
            5
        )

        self.assertEqual(
            config["recursion_limit"],
            25
        )

    def test_07_independent_sessions(self):

        first = self.execute_runner()

        second = self.execute_runner()

        self.assertNotEqual(
            first["thread_id"],
            second["thread_id"]
        )

    def test_08_invalid_question(self):

        with self.assertRaises(ValueError):

            self.execute_runner(
                question=""
            )

        self.mock_graph.invoke.assert_not_called()

    def test_09_invalid_research_mode(self):

        with self.assertRaises(ValueError):

            self.execute_runner(
                research_mode="invalid"
            )

    def test_10_missing_checkpoint(self):

        self.mock_graph.get_state.side_effect = None

        self.mock_graph.get_state.return_value = (
            SimpleNamespace(values={})
        )

        with self.assertRaisesRegex(
            RuntimeError,
            "checkpoint was not saved"
        ):

            self.execute_runner()

    def test_11_checkpoint_thread_mismatch(self):

        def wrong_snapshot(config):

            return SimpleNamespace(
                values={
                    **self.final_state,
                    "thread_id": "incorrect-thread"
                }
            )

        self.mock_graph.get_state.side_effect = (
            wrong_snapshot
        )

        with self.assertRaisesRegex(
            RuntimeError,
            "thread ID does not match"
        ):

            self.execute_runner()

    def test_12_checkpoint_state_mismatch(self):

        def wrong_snapshot(config):

            return SimpleNamespace(
                values={
                    **self.final_state,
                    "iteration": 99
                }
            )

        self.mock_graph.get_state.side_effect = (
            wrong_snapshot
        )

        with self.assertRaisesRegex(
            RuntimeError,
            "does not match final research state"
        ):

            self.execute_runner()

    def test_13_api_failure_preserved(self):

        def simulate_failure(
            initial_state,
            config,
            **kwargs
        ):

            self.final_state = {
                **initial_state,
                "status": "api_failed",
                "stop_reason": "api_failure",
                "failure": {
                    "agent": "Evaluator Agent",
                    "failure_type": "temporary_api_error",
                    "status_code": 503,
                    "message": "Service unavailable.",
                    "retryable": True,
                    "iteration": 0
                }
            }

            return self.final_state

        self.mock_graph.invoke.side_effect = (
            simulate_failure
        )

        result = self.execute_runner()

        self.assertEqual(
            result["status"],
            "api_failed"
        )

        self.assertTrue(
            result["failure"]["retryable"]
        )

        self.assertEqual(
            result["final_report"],
            ""
        )

    def test_14_programming_error_propagation(self):

        self.mock_graph.invoke.side_effect = (
            RuntimeError("Unexpected programming error.")
        )

        with self.assertRaisesRegex(
            RuntimeError,
            "Unexpected programming error"
        ):

            self.execute_runner()


if __name__ == "__main__":

    unittest.main(verbosity=2)
