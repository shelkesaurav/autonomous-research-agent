
import unittest

from unittest.mock import patch

from agents.evaluator import (
    evaluator_agent,
    EvaluationResult
)

from workflow.state import (
    create_initial_state
)

from utils.failure_handler import (
    is_evaluation_current,
    handle_api_failure
)

from utils.exceptions import (
    APIServiceUnavailableError
)


class EvaluationTrackingTests(unittest.TestCase):

    def setUp(self):

        self.state = create_initial_state(
            question="Explain the ReAct framework.",
            research_mode="document",
            max_iterations=3
        )

        self.state["iteration"] = 1

        self.state["research_plan"] = [
            {
                "task_id": "T1",
                "question": "What is ReAct?",
                "search_query": "ReAct framework"
            }
        ]

        self.state["original_research_plan"] = [
            dict(task)
            for task in self.state["research_plan"]
        ]

        self.state["evidence"] = [
            {
                "source_id": "S1",
                "task_id": "T1",
                "source_type": "document",
                "title": "ReAct Research Paper",
                "content": (
                    "ReAct combines reasoning "
                    "and acting in language models."
                ),
                "source": "react.pdf",
                "url": None,
                "page": 1,
                "chunk_id": 1
            }
        ]

    def create_mock_evaluation(self):

        return EvaluationResult(
            relevance=0.95,
            coverage=0.95,
            source_credibility=0.95,
            evidence_quality=0.90,
            consistency=0.95,
            all_tasks_covered=True,
            critical_gaps=False,
            feedback="Evidence is sufficient.",
            missing_information=[],
            useful_source_ids=["S1"],
            weak_source_ids=[]
        )

    def test_01_initial_evaluation_tracking(self):

        self.assertIsNone(
            self.state["evaluated_iteration"]
        )

        self.assertFalse(
            is_evaluation_current(self.state)
        )

    @patch("agents.evaluator.get_llm")
    def test_02_empty_evidence_tracking(
        self,
        mock_get_llm
    ):

        self.state["evidence"] = []

        result = evaluator_agent(self.state)

        self.assertEqual(
            result["evaluated_iteration"],
            1
        )

        self.assertFalse(
            result["is_sufficient"]
        )

        mock_get_llm.assert_not_called()

    @patch("agents.evaluator.get_llm")
    @patch("agents.evaluator.invoke_with_retry")
    def test_03_successful_evaluation_tracking(
        self,
        mock_invoke,
        mock_get_llm
    ):

        mock_invoke.return_value = (
            self.create_mock_evaluation()
        )

        result = evaluator_agent(self.state)

        self.assertEqual(
            result["evaluated_iteration"],
            1
        )

        self.state.update(result)

        self.assertTrue(
            is_evaluation_current(self.state)
        )

    @patch("agents.evaluator.get_llm")
    @patch("agents.evaluator.invoke_with_retry")
    def test_04_second_iteration_tracking(
        self,
        mock_invoke,
        mock_get_llm
    ):

        self.state["iteration"] = 2

        self.state["evaluated_iteration"] = 1

        mock_invoke.return_value = (
            self.create_mock_evaluation()
        )

        result = evaluator_agent(self.state)

        self.assertEqual(
            result["evaluated_iteration"],
            2
        )

        self.state.update(result)

        self.assertTrue(
            is_evaluation_current(self.state)
        )

    def test_05_stale_evaluation_detection(self):

        self.state["iteration"] = 2

        self.state["evaluated_iteration"] = 1

        self.assertFalse(
            is_evaluation_current(self.state)
        )

    @patch("agents.evaluator.get_llm")
    @patch("agents.evaluator.invoke_with_retry")
    def test_06_failed_evaluation_not_recorded(
        self,
        mock_invoke,
        mock_get_llm
    ):

        self.state["iteration"] = 2

        self.state["evaluated_iteration"] = 1

        mock_invoke.side_effect = (
            APIServiceUnavailableError(
                operation_name="Evaluator Agent",
                status_code=503
            )
        )

        with self.assertRaises(
            APIServiceUnavailableError
        ):

            evaluator_agent(self.state)

        self.assertEqual(
            self.state["evaluated_iteration"],
            1
        )

        self.assertFalse(
            is_evaluation_current(self.state)
        )

    def test_07_stale_score_reset_after_failure(self):

        self.state["iteration"] = 2

        self.state["evaluated_iteration"] = 1

        self.state["evaluation_score"] = 0.85

        self.state["is_sufficient"] = True

        error = APIServiceUnavailableError(
            operation_name="Evaluator Agent",
            status_code=503
        )

        result = handle_api_failure(
            self.state,
            error
        )

        self.state.update(result)

        self.assertEqual(
            self.state["evaluation_score"],
            0.0
        )

        self.assertFalse(
            self.state["is_sufficient"]
        )

        self.assertEqual(
            self.state["evaluated_iteration"],
            1
        )

        self.assertEqual(
            len(self.state["evidence"]),
            1
        )

    def test_08_current_evaluation_preserved(self):

        self.state["iteration"] = 2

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

        self.assertTrue(
            is_evaluation_current(self.state)
        )

        self.assertEqual(
            self.state["status"],
            "api_failed"
        )

    @patch("agents.evaluator.get_llm")
    @patch("agents.evaluator.invoke_with_retry")
    def test_09_original_state_unchanged(
        self,
        mock_invoke,
        mock_get_llm
    ):

        mock_invoke.return_value = (
            self.create_mock_evaluation()
        )

        result = evaluator_agent(self.state)

        self.assertIsNone(
            self.state["evaluated_iteration"]
        )

        self.assertEqual(
            result["evaluated_iteration"],
            1
        )

    @patch("agents.evaluator.get_llm")
    @patch("agents.evaluator.invoke_with_retry")
    def test_10_multiple_iteration_tracking(
        self,
        mock_invoke,
        mock_get_llm
    ):

        mock_invoke.return_value = (
            self.create_mock_evaluation()
        )

        for iteration in range(1, 4):

            self.state["iteration"] = iteration

            self.assertFalse(
                is_evaluation_current(self.state)
            )

            result = evaluator_agent(self.state)

            self.state.update(result)

            self.assertEqual(
                self.state["evaluated_iteration"],
                iteration
            )

            self.assertTrue(
                is_evaluation_current(self.state)
            )

        self.assertEqual(
            mock_invoke.call_count,
            3
        )


if __name__ == "__main__":

    unittest.main(verbosity=2)
