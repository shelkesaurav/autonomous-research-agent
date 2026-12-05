
import unittest

from copy import deepcopy

from utils.exceptions import (
    APIServiceUnavailableError,
    APIPermanentError
)

from utils.failure_handler import (
    is_evaluation_current,
    handle_api_failure,
    get_failure_message
)

from workflow.state import create_initial_state


class FailureHandlerTests(unittest.TestCase):

    def setUp(self):

        self.state = create_initial_state(
            question="Explain the ReAct framework",
            research_mode="document",
            max_iterations=3
        )

        self.state["iteration"] = 2
        self.state["evaluated_iteration"] = 1

        self.state["evaluation_score"] = 0.85

        self.state["evidence"] = [
            {
                "source_id": "S1",
                "task_id": "T1",
                "source_type": "document",
                "title": "ReAct",
                "content": "ReAct combines reasoning and acting.",
                "source": "page 1.pdf",
                "url": None,
                "page": 1,
                "chunk_id": 0
            }
        ]

        self.error = APIServiceUnavailableError(
            operation_name="Evaluator Agent",
            status_code=503
        )

    def test_01_initial_evaluation(self):

        state = create_initial_state("Explain RAG")

        self.assertFalse(
            is_evaluation_current(state)
        )

    def test_02_current_evaluation(self):

        self.state["evaluated_iteration"] = 2

        self.assertTrue(
            is_evaluation_current(self.state)
        )

    def test_03_stale_evaluation(self):

        self.assertFalse(
            is_evaluation_current(self.state)
        )

    def test_04_temporary_failure(self):

        result = handle_api_failure(
            self.state,
            self.error
        )

        self.assertEqual(
            result["failure"]["failure_type"],
            "temporary_api_error"
        )

        self.assertEqual(
            result["failure"]["status_code"],
            503
        )

        self.assertTrue(
            result["failure"]["retryable"]
        )

    def test_05_permanent_failure(self):

        error = APIPermanentError(
            operation_name="Planner Agent",
            status_code=401
        )

        result = handle_api_failure(
            self.state,
            error
        )

        self.assertEqual(
            result["failure"]["failure_type"],
            "permanent_api_error"
        )

        self.assertFalse(
            result["failure"]["retryable"]
        )

    def test_06_evidence_preservation(self):

        original_evidence = deepcopy(
            self.state["evidence"]
        )

        result = handle_api_failure(
            self.state,
            self.error
        )

        self.state.update(result)

        self.assertEqual(
            self.state["evidence"],
            original_evidence
        )

    def test_07_failure_status(self):

        result = handle_api_failure(
            self.state,
            self.error
        )

        self.assertEqual(
            result["status"],
            "api_failed"
        )

        self.assertEqual(
            result["stop_reason"],
            "api_failure"
        )

    def test_08_stale_evaluation_reset(self):

        self.state["is_sufficient"] = True
        self.state["useful_source_ids"] = ["S1"]

        result = handle_api_failure(
            self.state,
            self.error
        )

        self.assertEqual(
            result["evaluation_score"],
            0.0
        )

        self.assertFalse(
            result["is_sufficient"]
        )

        self.assertEqual(
            result["useful_source_ids"],
            []
        )

    def test_09_current_evaluation_preserved(self):

        self.state["evaluated_iteration"] = 2
        self.state["evaluation_score"] = 0.95
        self.state["is_sufficient"] = True

        error = APIServiceUnavailableError(
            operation_name="Writer Agent",
            status_code=503
        )

        result = handle_api_failure(
            self.state,
            error
        )

        self.state.update(result)

        self.assertEqual(
            self.state["evaluation_score"],
            0.95
        )

        self.assertTrue(
            self.state["is_sufficient"]
        )

        self.assertEqual(
            self.state["status"],
            "api_failed"
        )

    def test_10_original_state_unchanged(self):

        original = deepcopy(self.state)

        handle_api_failure(
            self.state,
            self.error
        )

        self.assertEqual(
            self.state,
            original
        )

    def test_11_report_protection(self):

        self.state["final_report"] = "Old report"
        self.state["citations"] = ["S1"]

        result = handle_api_failure(
            self.state,
            self.error
        )

        self.assertEqual(
            result["final_report"],
            ""
        )

        self.assertEqual(
            result["citations"],
            []
        )

    def test_12_user_friendly_messages(self):

        result = handle_api_failure(
            self.state,
            self.error
        )

        message = get_failure_message(
            result["failure"]
        )

        self.assertIn(
            "Evaluator Agent",
            message
        )

        self.assertIn("503", message)
        self.assertIn("temporary", message)

        permanent_error = APIPermanentError(
            operation_name="Planner Agent",
            status_code=401
        )

        result = handle_api_failure(
            self.state,
            permanent_error
        )

        message = get_failure_message(
            result["failure"]
        )

        self.assertIn("401", message)
        self.assertIn("non-retryable", message)


if __name__ == "__main__":

    unittest.main(verbosity=2)
