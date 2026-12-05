
import unittest

from unittest.mock import patch
from contextlib import ExitStack

import workflow.graph as graph_module

from workflow.state import create_initial_state

from utils.exceptions import (
    APIServiceUnavailableError,
    APIPermanentError
)


class GraphFailurePathTests(unittest.TestCase):

    def setUp(self):

        graph_module.build_research_graph.cache_clear()

        self.state = create_initial_state(
            question="Explain the ReAct framework.",
            research_mode="document",
            max_iterations=3
        )

        self.plan = [
            {
                "task_id": "T1",
                "question": "What is ReAct?",
                "search_query": "ReAct framework"
            }
        ]

        self.evidence = [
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

        self.calls = []

    def tearDown(self):

        graph_module.build_research_graph.cache_clear()

    def mock_planner(self, state):

        return {
            "research_plan": self.plan,
            "original_research_plan": self.plan,
            "query_history": ["ReAct framework"],
            "status": "planned"
        }

    def mock_researcher(self, state):

        return {
            "evidence": self.evidence,
            "iteration": state["iteration"] + 1,
            "status": "researched"
        }

    def mock_evaluator(self, state):

        return {
            "evaluation_score": 0.95,
            "is_sufficient": True,
            "feedback": "Evidence is sufficient.",
            "missing_information": [],
            "useful_source_ids": ["S1"],
            "weak_source_ids": [],
            "evaluated_iteration": state["iteration"],
            "status": "evaluated"
        }

    def mock_insufficient_evaluator(self, state):

        return {
            "evaluation_score": 0.50,
            "is_sufficient": False,
            "feedback": "Additional research required.",
            "missing_information": [
                "ReAct limitations"
            ],
            "useful_source_ids": ["S1"],
            "weak_source_ids": [],
            "evaluated_iteration": state["iteration"],
            "status": "evaluated"
        }

    def mock_refiner(self, state):

        return {
            "status": "refinement_stalled"
        }

    def mock_writer(self, state):

        return {
            "final_report": (
                "# ReAct Framework\n\n"
                "ReAct combines reasoning and acting [S1]."
            ),
            "citations": ["S1"],
            "status": (
                "completed"
                if state["is_sufficient"]
                else "completed_with_limitations"
            )
        }

    def execute_graph(
        self,
        failed_agent=None,
        insufficient=False,
        permanent=False,
        programming_error=False
    ):

        self.calls = []

        agents = {
            "planner": self.mock_planner,
            "researcher": self.mock_researcher,
            "evaluator": (
                self.mock_insufficient_evaluator
                if insufficient
                else self.mock_evaluator
            ),
            "refiner": self.mock_refiner,
            "writer": self.mock_writer
        }

        def create_mock_agent(name, function):

            def agent(state):

                self.calls.append(name)

                if name == failed_agent:

                    if programming_error:

                        raise ValueError(
                            "Unexpected programming error"
                        )

                    operation_name = (
                        f"{name.title()} Agent"
                    )

                    if permanent:

                        raise APIPermanentError(
                            operation_name=operation_name,
                            status_code=401
                        )

                    raise APIServiceUnavailableError(
                        operation_name=operation_name,
                        status_code=503
                    )

                return function(state)

            return agent

        with ExitStack() as stack:

            for name, function in agents.items():

                stack.enter_context(
                    patch.object(
                        graph_module,
                        f"{name}_agent",
                        create_mock_agent(
                            name,
                            function
                        )
                    )
                )

            graph_module.build_research_graph.cache_clear()

            graph = graph_module.build_research_graph()

            return graph.invoke(
                self.state,
                config={
                    "recursion_limit": 20
                }
            )

    def assert_api_failure(
        self,
        result,
        agent_name
    ):

        self.assertEqual(
            result["status"],
            "api_failed"
        )

        self.assertEqual(
            result["stop_reason"],
            "api_failure"
        )

        self.assertEqual(
            result["failure"]["agent"],
            agent_name
        )

        self.assertEqual(
            result["final_report"],
            ""
        )

        self.assertEqual(
            result["citations"],
            []
        )

    def test_01_normal_workflow(self):

        result = self.execute_graph()

        self.assertEqual(
            result["status"],
            "completed"
        )

        self.assertEqual(
            result["stop_reason"],
            "evidence_sufficient"
        )

        self.assertIsNone(
            result["failure"]
        )

        self.assertEqual(
            self.calls,
            [
                "planner",
                "researcher",
                "evaluator",
                "writer"
            ]
        )

    def test_02_planner_failure(self):

        result = self.execute_graph(
            failed_agent="planner"
        )

        self.assert_api_failure(
            result,
            "Planner Agent"
        )

        self.assertEqual(
            self.calls,
            ["planner"]
        )

        self.assertEqual(
            result["iteration"],
            0
        )

    def test_03_researcher_failure(self):

        result = self.execute_graph(
            failed_agent="researcher"
        )

        self.assert_api_failure(
            result,
            "Researcher Agent"
        )

        self.assertEqual(
            self.calls,
            ["planner", "researcher"]
        )

        self.assertEqual(
            result["research_plan"],
            self.plan
        )

    def test_04_evaluator_failure(self):

        result = self.execute_graph(
            failed_agent="evaluator"
        )

        self.assert_api_failure(
            result,
            "Evaluator Agent"
        )

        self.assertEqual(
            self.calls,
            [
                "planner",
                "researcher",
                "evaluator"
            ]
        )

        self.assertEqual(
            result["evidence"],
            self.evidence
        )

        self.assertEqual(
            result["evaluation_score"],
            0.0
        )

    def test_05_refiner_failure(self):

        result = self.execute_graph(
            failed_agent="refiner",
            insufficient=True
        )

        self.assert_api_failure(
            result,
            "Refiner Agent"
        )

        self.assertEqual(
            self.calls,
            [
                "planner",
                "researcher",
                "evaluator",
                "refiner"
            ]
        )

        self.assertEqual(
            result["evidence"],
            self.evidence
        )

        self.assertEqual(
            result["evaluation_score"],
            0.50
        )

    def test_06_writer_failure(self):

        result = self.execute_graph(
            failed_agent="writer"
        )

        self.assert_api_failure(
            result,
            "Writer Agent"
        )

        self.assertEqual(
            result["evidence"],
            self.evidence
        )

        self.assertEqual(
            result["evaluation_score"],
            0.95
        )

        self.assertTrue(
            result["is_sufficient"]
        )

        self.assertEqual(
            self.calls.count("writer"),
            1
        )

    def test_07_permanent_api_failure(self):

        result = self.execute_graph(
            failed_agent="planner",
            permanent=True
        )

        self.assert_api_failure(
            result,
            "Planner Agent"
        )

        self.assertFalse(
            result["failure"]["retryable"]
        )

        self.assertEqual(
            result["failure"]["status_code"],
            401
        )

    def test_08_programming_error_propagation(self):

        with self.assertRaisesRegex(
            ValueError,
            "Unexpected programming error"
        ):

            self.execute_graph(
                failed_agent="evaluator",
                programming_error=True
            )

    def test_09_normal_stalled_refinement(self):

        result = self.execute_graph(
            insufficient=True
        )

        self.assertEqual(
            result["status"],
            "completed_with_limitations"
        )

        self.assertEqual(
            result["stop_reason"],
            "refinement_stalled"
        )

        self.assertIsNone(
            result["failure"]
        )

        self.assertEqual(
            self.calls,
            [
                "planner",
                "researcher",
                "evaluator",
                "refiner",
                "writer"
            ]
        )

    def test_10_independent_graph_executions(self):

        failed_result = self.execute_graph(
            failed_agent="planner"
        )

        successful_result = self.execute_graph()

        self.assertEqual(
            failed_result["status"],
            "api_failed"
        )

        self.assertEqual(
            successful_result["status"],
            "completed"
        )

        self.assertIsNone(
            successful_result["failure"]
        )


if __name__ == "__main__":

    unittest.main(verbosity=2)
