
import unittest

from unittest.mock import MagicMock

from workflow.state import create_initial_state

from utils.agent_executor import safe_agent_execution

from utils.exceptions import (
    APIServiceUnavailableError,
    APIPermanentError
)


class AgentExecutorTests(unittest.TestCase):

    def setUp(self):

        self.state = create_initial_state(
            question="Explain the ReAct framework.",
            research_mode="document",
            max_iterations=3
        )

        self.state["iteration"] = 1

        self.state["evidence"] = [
            {
                "source_id": "S1",
                "task_id": "T1",
                "source_type": "document",
                "title": "ReAct Paper",
                "content": "ReAct combines reasoning and acting.",
                "source": "react.pdf",
                "url": None,
                "page": 1,
                "chunk_id": 1
            }
        ]

    def test_01_successful_execution(self):

        agent = MagicMock(
            return_value={
                "status": "planned"
            }
        )

        wrapped_agent = safe_agent_execution(agent)

        result = wrapped_agent(self.state)

        self.assertEqual(
            result,
            {"status": "planned"}
        )

        agent.assert_called_once_with(self.state)

    def test_02_temporary_api_failure(self):

        agent = MagicMock(
            side_effect=APIServiceUnavailableError(
                operation_name="Evaluator Agent",
                status_code=503
            )
        )

        wrapped_agent = safe_agent_execution(agent)

        result = wrapped_agent(self.state)

        self.assertEqual(
            result["status"],
            "api_failed"
        )

        self.assertEqual(
            result["stop_reason"],
            "api_failure"
        )

        self.assertEqual(
            result["failure"]["status_code"],
            503
        )

        self.assertTrue(
            result["failure"]["retryable"]
        )

    def test_03_permanent_api_failure(self):

        agent = MagicMock(
            side_effect=APIPermanentError(
                operation_name="Planner Agent",
                status_code=401
            )
        )

        wrapped_agent = safe_agent_execution(agent)

        result = wrapped_agent(self.state)

        self.assertEqual(
            result["status"],
            "api_failed"
        )

        self.assertFalse(
            result["failure"]["retryable"]
        )

        self.assertEqual(
            result["failure"]["failure_type"],
            "permanent_api_error"
        )

    def test_04_evidence_preservation(self):

        original_evidence = list(
            self.state["evidence"]
        )

        agent = MagicMock(
            side_effect=APIServiceUnavailableError(
                operation_name="Refiner Agent",
                status_code=503
            )
        )

        wrapped_agent = safe_agent_execution(agent)

        result = wrapped_agent(self.state)

        self.state.update(result)

        self.assertEqual(
            self.state["evidence"],
            original_evidence
        )

    def test_05_programming_error_propagation(self):

        original_error = ValueError(
            "Invalid research state"
        )

        agent = MagicMock(
            side_effect=original_error
        )

        wrapped_agent = safe_agent_execution(agent)

        with self.assertRaises(ValueError) as context:

            wrapped_agent(self.state)

        self.assertIs(
            context.exception,
            original_error
        )

    def test_06_invalid_return_type(self):

        def invalid_agent(state):

            return "Invalid response"

        wrapped_agent = safe_agent_execution(
            invalid_agent
        )

        with self.assertRaises(TypeError):

            wrapped_agent(self.state)

    def test_07_original_state_unchanged(self):

        agent = MagicMock(
            side_effect=APIServiceUnavailableError(
                operation_name="Writer Agent",
                status_code=503
            )
        )

        wrapped_agent = safe_agent_execution(agent)

        result = wrapped_agent(self.state)

        self.assertEqual(
            self.state["status"],
            "initialized"
        )

        self.assertIsNone(
            self.state["failure"]
        )

        self.assertEqual(
            result["status"],
            "api_failed"
        )

    def test_08_agent_metadata_preserved(self):

        def sample_agent(state):
            """Sample research agent."""

            return {"status": "planned"}

        wrapped_agent = safe_agent_execution(
            sample_agent
        )

        self.assertEqual(
            wrapped_agent.__name__,
            "sample_agent"
        )

        self.assertEqual(
            wrapped_agent.__doc__,
            sample_agent.__doc__
        )

    def test_09_no_duplicate_execution(self):

        agent = MagicMock(
            side_effect=APIServiceUnavailableError(
                operation_name="Evaluator Agent",
                status_code=503
            )
        )

        wrapped_agent = safe_agent_execution(agent)

        wrapped_agent(self.state)

        agent.assert_called_once_with(self.state)

    def test_10_failed_report_protection(self):

        self.state["final_report"] = "Old report"

        self.state["citations"] = ["S1"]

        agent = MagicMock(
            side_effect=APIServiceUnavailableError(
                operation_name="Writer Agent",
                status_code=503
            )
        )

        wrapped_agent = safe_agent_execution(agent)

        result = wrapped_agent(self.state)

        self.assertEqual(
            result["final_report"],
            ""
        )

        self.assertEqual(
            result["citations"],
            []
        )

    def test_11_all_agent_failure_identification(self):

        agent_names = [
            "Planner Agent",
            "Researcher Agent",
            "Evaluator Agent",
            "Refiner Agent",
            "Writer Agent"
        ]

        for agent_name in agent_names:

            with self.subTest(agent=agent_name):

                agent = MagicMock(
                    side_effect=APIServiceUnavailableError(
                        operation_name=agent_name,
                        status_code=503
                    )
                )

                wrapped_agent = safe_agent_execution(
                    agent
                )

                result = wrapped_agent(self.state)

                self.assertEqual(
                    result["failure"]["agent"],
                    agent_name
                )

    def test_12_current_evaluation_preservation(self):

        self.state["evaluated_iteration"] = 1

        self.state["evaluation_score"] = 0.95

        self.state["is_sufficient"] = True

        agent = MagicMock(
            side_effect=APIServiceUnavailableError(
                operation_name="Writer Agent",
                status_code=503
            )
        )

        wrapped_agent = safe_agent_execution(agent)

        result = wrapped_agent(self.state)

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


if __name__ == "__main__":

    unittest.main(verbosity=2)
