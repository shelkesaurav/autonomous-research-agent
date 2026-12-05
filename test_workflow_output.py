
import unittest

from copy import deepcopy
from io import StringIO
from contextlib import redirect_stdout
from unittest.mock import patch

from workflow.graph import run_research

from workflow.state import create_initial_state

from utils.failure_handler import handle_api_failure

from utils.exceptions import (
    APIServiceUnavailableError,
    APIPermanentError
)


class WorkflowOutputTests(unittest.TestCase):

    def setUp(self):

        self.state = create_initial_state(
            question="Explain the ReAct framework.",
            research_mode="document",
            max_iterations=3
        )

        self.state.update({
            "iteration": 1,
            "evaluated_iteration": 1,
            "evaluation_score": 0.95,
            "is_sufficient": True,
            "stop_reason": "evidence_sufficient",
            "status": "completed",
            "final_report": "# ReAct Framework"
        })

        self.state["evidence"] = [
            {
                "source_id": "S1",
                "task_id": "T1",
                "source_type": "document",
                "title": "ReAct Paper",
                "content": "Reasoning and acting.",
                "source": "react.pdf",
                "url": None,
                "page": 1,
                "chunk_id": 1
            }
        ]

        self.state["useful_source_ids"] = ["S1"]

    def execute_with_state(self, state):

        output = StringIO()

        with patch(
            "workflow.graph.build_research_graph"
        ) as mock_build:

            mock_graph = mock_build.return_value

            mock_graph.invoke.return_value = state

            with redirect_stdout(output):

                result = run_research(
                    question="Explain the ReAct framework.",
                    research_mode="document",
                    max_iterations=3
                )

            mock_graph.invoke.assert_called_once()

        return result, output.getvalue()

    def create_failure_state(
        self,
        agent="Evaluator Agent",
        current_evaluation=False,
        permanent=False
    ):

        state = deepcopy(self.state)

        if not current_evaluation:

            state["iteration"] = 2
            state["evaluated_iteration"] = 1

        if permanent:

            error = APIPermanentError(
                operation_name=agent,
                status_code=401
            )

        else:

            error = APIServiceUnavailableError(
                operation_name=agent,
                status_code=503
            )

        with redirect_stdout(StringIO()):

            updates = handle_api_failure(
                state,
                error
            )

        state.update(updates)

        return state

    def test_01_successful_workflow_output(self):

        result, output = self.execute_with_state(
            self.state
        )

        self.assertEqual(
            result["status"],
            "completed"
        )

        self.assertIn(
            "Research workflow completed.",
            output
        )

        self.assertIn(
            "Evaluation score: 0.950",
            output
        )

    def test_02_completed_with_limitations(self):

        self.state.update({
            "status": "completed_with_limitations",
            "is_sufficient": False,
            "evaluation_score": 0.50,
            "stop_reason": "refinement_stalled"
        })

        result, output = self.execute_with_state(
            self.state
        )

        self.assertIn(
            "Research completed with limitations.",
            output
        )

    def test_03_report_unavailable(self):

        self.state.update({
            "status": "report_unavailable",
            "is_sufficient": False,
            "evaluation_score": 0.0,
            "stop_reason": "refinement_stalled",
            "evidence": [],
            "useful_source_ids": [],
            "final_report": "# Research unavailable"
        })

        result, output = self.execute_with_state(
            self.state
        )

        self.assertIn(
            "Research finished without a usable report.",
            output
        )

    def test_04_temporary_api_failure(self):

        state = self.create_failure_state()

        result, output = self.execute_with_state(
            state
        )

        self.assertEqual(
            result["status"],
            "api_failed"
        )

        self.assertIn(
            "RESEARCH INTERRUPTED",
            output
        )

        self.assertIn(
            "API status: 503",
            output
        )

        self.assertIn(
            "Retryable: True",
            output
        )

        self.assertIn(
            "Research workflow stopped safely.",
            output
        )

    def test_05_permanent_api_failure(self):

        state = self.create_failure_state(
            agent="Planner Agent",
            permanent=True
        )

        result, output = self.execute_with_state(
            state
        )

        self.assertIn(
            "API status: 401",
            output
        )

        self.assertIn(
            "Retryable: False",
            output
        )

        self.assertIn(
            "permanent_api_error",
            output
        )

    def test_06_stale_evaluation_hidden(self):

        state = self.create_failure_state()

        result, output = self.execute_with_state(
            state
        )

        self.assertIn(
            "Evaluation score: Unavailable",
            output
        )

        self.assertIn(
            "Evidence sufficient: Not evaluated",
            output
        )

        self.assertNotIn(
            "Evaluation score: 0.000",
            output
        )

    def test_07_current_evaluation_displayed(self):

        state = self.create_failure_state(
            agent="Writer Agent",
            current_evaluation=True
        )

        result, output = self.execute_with_state(
            state
        )

        self.assertIn(
            "Evaluation current: True",
            output
        )

        self.assertIn(
            "Evaluation score: 0.950",
            output
        )

        self.assertIn(
            "Evidence sufficient: True",
            output
        )

        self.assertEqual(
            result["status"],
            "api_failed"
        )

    def test_08_no_false_success_message(self):

        state = self.create_failure_state()

        result, output = self.execute_with_state(
            state
        )

        self.assertNotIn(
            "Research workflow completed.",
            output
        )

    def test_09_evidence_preservation(self):

        state = self.create_failure_state()

        result, output = self.execute_with_state(
            state
        )

        self.assertEqual(
            result["evidence"],
            self.state["evidence"]
        )

        self.assertIn(
            "Evidence preserved: 1",
            output
        )

    def test_10_failed_report_protection(self):

        state = self.create_failure_state()

        result, output = self.execute_with_state(
            state
        )

        self.assertEqual(
            result["final_report"],
            ""
        )

        self.assertEqual(
            result["citations"],
            []
        )

        self.assertIn(
            "Final report: Not generated",
            output
        )

    def test_11_missing_failure_details(self):

        self.state["status"] = "api_failed"

        self.state["failure"] = None

        with self.assertRaisesRegex(
            ValueError,
            "without failure details"
        ):

            self.execute_with_state(self.state)

    def test_12_unexpected_final_status(self):

        self.state["status"] = "unknown_status"

        with self.assertRaisesRegex(
            ValueError,
            "Unexpected final workflow status"
        ):

            self.execute_with_state(self.state)


if __name__ == "__main__":

    unittest.main(verbosity=2)
