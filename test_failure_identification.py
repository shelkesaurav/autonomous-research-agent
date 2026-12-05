
import unittest

from copy import deepcopy
from unittest.mock import patch

from workflow.session import (
    create_research_session,
    create_session_state
)

from workflow.recovery import (
    identify_failed_agent,
    get_research_failure
)


class FailureIdentificationTests(unittest.TestCase):

    def setUp(self):

        session = create_research_session(
            question="Compare ReAct and Reflexion.",
            research_mode="document",
            max_iterations=3
        )

        self.state = create_session_state(session)

        self.state.update({
            "status": "api_failed",
            "stop_reason": "api_failure",
            "iteration": 1,
            "failure": {
                "agent": "Evaluator Agent",
                "failure_type": "temporary_api_error",
                "status_code": 503,
                "message": "API unavailable.",
                "retryable": True,
                "iteration": 1
            },
            "evidence": [
                {
                    "source_id": "S1",
                    "task_id": "T1",
                    "source_type": "document",
                    "title": "ReAct Paper",
                    "content": "Reasoning and acting.",
                    "source": "react.pdf",
                    "url": None,
                    "page": 1,
                    "chunk_id": 0
                }
            ]
        })

    def test_01_planner_identification(self):

        self.state["failure"]["agent"] = "Planner Agent"

        result = identify_failed_agent(self.state)

        self.assertEqual(result["node"], "planner")

    def test_02_researcher_identification(self):

        self.state["failure"]["agent"] = "Researcher Agent"

        result = identify_failed_agent(self.state)

        self.assertEqual(result["node"], "researcher")

    def test_03_evaluator_identification(self):

        result = identify_failed_agent(self.state)

        self.assertEqual(result["node"], "evaluator")

    def test_04_refiner_identification(self):

        self.state["failure"]["agent"] = "Refiner Agent"

        result = identify_failed_agent(self.state)

        self.assertEqual(result["node"], "refiner")

    def test_05_writer_identification(self):

        self.state["failure"]["agent"] = "Writer Agent"

        result = identify_failed_agent(self.state)

        self.assertEqual(result["node"], "writer")

    def test_06_temporary_failure_eligibility(self):

        result = identify_failed_agent(self.state)

        self.assertTrue(result["retryable"])

        self.assertTrue(
            result["eligible_for_recovery"]
        )

        self.assertEqual(result["status_code"], 503)

    def test_07_permanent_failure_protection(self):

        self.state["failure"].update({
            "failure_type": "permanent_api_error",
            "status_code": 401,
            "retryable": False
        })

        result = identify_failed_agent(self.state)

        self.assertFalse(result["retryable"])

        self.assertFalse(
            result["eligible_for_recovery"]
        )

    def test_08_preserved_evidence_count(self):

        result = identify_failed_agent(self.state)

        self.assertEqual(
            result["evidence_count"], 1
        )

    def test_09_current_evaluation(self):

        self.state["evaluated_iteration"] = 1

        result = identify_failed_agent(self.state)

        self.assertTrue(
            result["evaluation_current"]
        )

    def test_10_stale_evaluation(self):

        self.state["iteration"] = 2

        self.state["failure"]["iteration"] = 2

        self.state["evaluated_iteration"] = 1

        result = identify_failed_agent(self.state)

        self.assertFalse(
            result["evaluation_current"]
        )

    def test_11_completed_session_rejected(self):

        self.state["status"] = "completed"

        with self.assertRaises(ValueError):

            identify_failed_agent(self.state)

    def test_12_missing_failure_details(self):

        self.state["failure"] = None

        with self.assertRaises(ValueError):

            identify_failed_agent(self.state)

    def test_13_unknown_failed_agent(self):

        self.state["failure"]["agent"] = "Unknown Agent"

        with self.assertRaises(ValueError):

            identify_failed_agent(self.state)

    def test_14_inconsistent_failure_classification(self):

        self.state["failure"]["retryable"] = False

        with self.assertRaises(ValueError):

            identify_failed_agent(self.state)

    def test_15_failure_iteration_mismatch(self):

        self.state["failure"]["iteration"] = 2

        with self.assertRaises(ValueError):

            identify_failed_agent(self.state)

    def test_16_invalid_stop_reason(self):

        self.state["stop_reason"] = "evidence_sufficient"

        with self.assertRaises(ValueError):

            identify_failed_agent(self.state)

    def test_17_missing_failure_field(self):

        del self.state["failure"]["message"]

        with self.assertRaises(ValueError):

            identify_failed_agent(self.state)

    def test_18_state_preservation(self):

        original = deepcopy(self.state)

        identify_failed_agent(self.state)

        self.assertEqual(self.state, original)

    def test_19_saved_failure_retrieval(self):

        thread_id = self.state["thread_id"]

        with patch(
            "workflow.recovery.recover_research_state",
            return_value=self.state
        ) as mock_recover:

            result = get_research_failure(
                thread_id,
                "test_checkpoints.db"
            )

            mock_recover.assert_called_once_with(
                thread_id=thread_id,
                db_path="test_checkpoints.db"
            )

        self.assertEqual(result["node"], "evaluator")

        self.assertEqual(result["thread_id"], thread_id)

    def test_20_final_iteration_recovery(self):

        self.state["iteration"] = 3

        self.state["failure"]["iteration"] = 3

        result = identify_failed_agent(self.state)

        self.assertTrue(
            result["eligible_for_recovery"]
        )

        self.assertEqual(result["iteration"], 3)

        self.assertEqual(result["max_iterations"], 3)

    def test_21_invalid_thread_id(self):

        self.state["thread_id"] = "invalid-id"

        with self.assertRaises(ValueError):

            identify_failed_agent(self.state)

    def test_22_retryable_timeout(self):

        self.state["failure"]["status_code"] = None

        self.state["failure"]["message"] = (
            "API request timed out."
        )

        result = identify_failed_agent(self.state)

        self.assertIsNone(result["status_code"])

        self.assertTrue(
            result["eligible_for_recovery"]
        )


if __name__ == "__main__":

    unittest.main(verbosity=2)
