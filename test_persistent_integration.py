
import unittest

from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch, Mock

from workflow import graph as graph_module

from workflow.persistent_runner import (
    run_persistent_research
)

from workflow.checkpoint import open_checkpointer

from workflow.graph import build_checkpointed_graph

from workflow.session import build_session_config

from utils.exceptions import (
    APIServiceUnavailableError,
    APIPermanentError
)


class PersistentIntegrationTests(unittest.TestCase):

    def setUp(self):

        self.temp_dir = TemporaryDirectory()

        self.addCleanup(self.temp_dir.cleanup)

        self.db_path = (
            Path(self.temp_dir.name)
            / "integration_checkpoints.db"
        )

        self.question = "Compare ReAct and Reflexion."

        self.execution_history = []

        self.plan = [
            {
                "task_id": "T1",
                "question": "Explain ReAct and Reflexion.",
                "search_query": "ReAct Reflexion architecture"
            }
        ]

        self.evidence = {
            "source_id": "S1",
            "task_id": "T1",
            "source_type": "document",
            "title": "Research Paper",
            "content": (
                "ReAct combines reasoning and acting. "
                "Reflexion uses verbal feedback."
            ),
            "source": "test_research.pdf",
            "url": None,
            "page": 1,
            "chunk_id": 0
        }

        self.planner = Mock(
            side_effect=self.simulate_planner
        )

        self.researcher = Mock(
            side_effect=self.simulate_researcher
        )

        self.evaluator = Mock(
            side_effect=self.simulate_evaluator
        )

        self.refiner = Mock(
            side_effect=self.simulate_refiner
        )

        self.writer = Mock(
            side_effect=self.simulate_writer
        )

        # Patch only agents, not LangGraph or SQLite.

        agents = {
            "planner_agent": self.planner,
            "researcher_agent": self.researcher,
            "evaluator_agent": self.evaluator,
            "refiner_agent": self.refiner,
            "writer_agent": self.writer
        }

        for name, agent in agents.items():

            patcher = patch.object(
                graph_module,
                name,
                agent
            )

            patcher.start()

            self.addCleanup(patcher.stop)

    # --------------------------------------------------
    # Simulated agents
    # --------------------------------------------------

    def simulate_planner(self, state):

        self.execution_history.append("planner")

        return {
            "research_plan": deepcopy(self.plan),
            "original_research_plan": deepcopy(self.plan),
            "query_history": [
                self.plan[0]["search_query"]
            ],
            "status": "planned"
        }

    def simulate_researcher(self, state):

        self.execution_history.append("researcher")

        evidence = deepcopy(state["evidence"])

        new_evidence = deepcopy(self.evidence)

        new_evidence["source_id"] = (
            f"S{len(evidence) + 1}"
        )

        new_evidence["task_id"] = (
            state["research_plan"][0]["task_id"]
        )

        evidence.append(new_evidence)

        return {
            "evidence": evidence,
            "iteration": state["iteration"] + 1,
            "status": "researched"
        }

    def simulate_evaluator(self, state):

        self.execution_history.append("evaluator")

        return {
            "evaluation_score": 0.95,
            "is_sufficient": True,
            "feedback": "Evidence is sufficient.",
            "missing_information": [],
            "useful_source_ids": [
                item["source_id"]
                for item in state["evidence"]
            ],
            "weak_source_ids": [],
            "evaluated_iteration": state["iteration"],
            "status": "evaluated"
        }

    def simulate_insufficient_evaluator(self, state):

        self.execution_history.append("evaluator")

        return {
            "evaluation_score": 0.50,
            "is_sufficient": False,
            "feedback": "More evidence is required.",
            "missing_information": [
                "Additional architectural details."
            ],
            "useful_source_ids": [
                item["source_id"]
                for item in state["evidence"]
            ],
            "weak_source_ids": [],
            "evaluated_iteration": state["iteration"],
            "status": "evaluated"
        }

    def simulate_refiner(self, state):

        self.execution_history.append("refiner")

        query = (
            f"Additional architecture details "
            f"iteration {state['iteration']}"
        )

        return {
            "research_plan": [
                {
                    "task_id": (
                        f"R{state['iteration'] + 1}_T1"
                    ),
                    "question": "Find architectural details.",
                    "search_query": query
                }
            ],
            "query_history": [
                *state["query_history"],
                query
            ],
            "status": "refined"
        }

    def simulate_writer(self, state):

        self.execution_history.append("writer")

        status = (
            "completed"
            if state["is_sufficient"]
            else "completed_with_limitations"
        )

        return {
            "final_report": (
                "# Research Report\n\n"
                "ReAct combines reasoning and acting [S1]."
            ),
            "citations": ["S1"],
            "status": status
        }

    # --------------------------------------------------
    # Helper functions
    # --------------------------------------------------

    def execute_research(self, **kwargs):

        parameters = {
            "question": self.question,
            "research_mode": "document",
            "max_iterations": 3,
            "db_path": self.db_path
        }

        parameters.update(kwargs)

        return run_persistent_research(
            **parameters
        )

    def read_saved_state(self, final_state):

        config = build_session_config(
            thread_id=final_state["thread_id"],
            max_iterations=final_state["max_iterations"]
        )

        # Open a new database connection.

        with open_checkpointer(self.db_path) as saver:

            graph = build_checkpointed_graph(saver)

            snapshot = graph.get_state(config)

            return snapshot.values

    def read_checkpoint_history(self, final_state):

        config = build_session_config(
            thread_id=final_state["thread_id"],
            max_iterations=final_state["max_iterations"]
        )

        with open_checkpointer(self.db_path) as saver:

            graph = build_checkpointed_graph(saver)

            return list(
                graph.get_state_history(config)
            )

    # --------------------------------------------------
    # Integration tests
    # --------------------------------------------------

    def test_01_successful_persistent_workflow(self):

        result = self.execute_research()

        self.assertEqual(
            result["status"],
            "completed"
        )

        self.assertEqual(
            result["stop_reason"],
            "evidence_sufficient"
        )

        self.assertEqual(
            self.execution_history,
            [
                "planner",
                "researcher",
                "evaluator",
                "writer"
            ]
        )

        self.assertTrue(self.db_path.exists())

    def test_02_session_metadata_persisted(self):

        result = self.execute_research()

        saved = self.read_saved_state(result)

        self.assertEqual(
            saved["thread_id"],
            result["thread_id"]
        )

        self.assertEqual(
            saved["created_at"],
            result["created_at"]
        )

        self.assertEqual(
            saved["question"],
            self.question
        )

    def test_03_evidence_persisted(self):

        result = self.execute_research()

        saved = self.read_saved_state(result)

        self.assertEqual(
            len(saved["evidence"]),
            1
        )

        self.assertEqual(
            saved["evidence"][0],
            self.evidence
        )

    def test_04_evaluation_persisted(self):

        result = self.execute_research()

        saved = self.read_saved_state(result)

        self.assertEqual(
            saved["evaluation_score"],
            0.95
        )

        self.assertTrue(saved["is_sufficient"])

        self.assertEqual(
            saved["evaluated_iteration"],
            1
        )

        self.assertEqual(
            saved["useful_source_ids"],
            ["S1"]
        )

    def test_05_report_persisted(self):

        result = self.execute_research()

        saved = self.read_saved_state(result)

        self.assertEqual(
            saved["final_report"],
            result["final_report"]
        )

        self.assertTrue(
            saved["final_report"].startswith(
                "# Research Report"
            )
        )

        self.assertEqual(
            saved["citations"],
            ["S1"]
        )

    def test_06_complete_state_after_reopening(self):

        result = self.execute_research()

        saved = self.read_saved_state(result)

        self.assertEqual(saved, result)

    def test_07_checkpoint_history(self):

        result = self.execute_research()

        history = self.read_checkpoint_history(
            result
        )

        self.assertGreaterEqual(
            len(history),
            6
        )

        self.assertEqual(
            history[0].values,
            result
        )

        self.assertEqual(
            history[0].next,
            ()
        )

        self.assertTrue(
            any(
                "researcher" in snapshot.next
                for snapshot in history
            )
        )

        self.assertTrue(
            any(
                "evaluator" in snapshot.next
                for snapshot in history
            )
        )

        self.assertTrue(
            any(
                "writer" in snapshot.next
                for snapshot in history
            )
        )

    def test_08_multiple_research_iterations(self):

        self.evaluator.side_effect = [
            {
                "evaluation_score": 0.50,
                "is_sufficient": False,
                "feedback": "More research needed.",
                "missing_information": [
                    "Architecture details."
                ],
                "useful_source_ids": ["S1"],
                "weak_source_ids": [],
                "evaluated_iteration": 1,
                "status": "evaluated"
            },
            {
                "evaluation_score": 0.95,
                "is_sufficient": True,
                "feedback": "Evidence sufficient.",
                "missing_information": [],
                "useful_source_ids": ["S1", "S2"],
                "weak_source_ids": [],
                "evaluated_iteration": 2,
                "status": "evaluated"
            }
        ]

        result = self.execute_research()

        saved = self.read_saved_state(result)

        self.assertEqual(saved["iteration"], 2)

        self.assertEqual(
            len(saved["evidence"]),
            2
        )

        self.assertEqual(
            len(saved["query_history"]),
            2
        )

        self.assertEqual(
            saved["original_research_plan"],
            self.plan
        )

        self.assertEqual(
            self.refiner.call_count,
            1
        )

        history = self.read_checkpoint_history(
            result
        )

        evidence_counts = [
            len(snapshot.values.get("evidence", []))
            for snapshot in history
        ]

        self.assertIn(1, evidence_counts)

        self.assertIn(2, evidence_counts)

    def test_09_iteration_limit_persisted(self):

        self.evaluator.side_effect = (
            self.simulate_insufficient_evaluator
        )

        result = self.execute_research(
            max_iterations=2
        )

        saved = self.read_saved_state(result)

        self.assertEqual(saved["iteration"], 2)

        self.assertEqual(
            saved["stop_reason"],
            "max_iterations_reached"
        )

        self.assertEqual(
            saved["status"],
            "completed_with_limitations"
        )

        self.assertFalse(saved["is_sufficient"])

    def test_10_temporary_api_failure_persisted(self):

        self.evaluator.side_effect = (
            APIServiceUnavailableError(
                operation_name="Evaluator Agent",
                status_code=503
            )
        )

        result = self.execute_research()

        saved = self.read_saved_state(result)

        self.assertEqual(
            saved["status"],
            "api_failed"
        )

        self.assertEqual(
            saved["stop_reason"],
            "api_failure"
        )

        self.assertEqual(
            saved["failure"]["status_code"],
            503
        )

        self.assertTrue(
            saved["failure"]["retryable"]
        )

        self.assertEqual(
            len(saved["evidence"]),
            1
        )

        self.assertEqual(
            saved["final_report"],
            ""
        )

        self.writer.assert_not_called()

    def test_11_permanent_api_failure_persisted(self):

        self.planner.side_effect = (
            APIPermanentError(
                operation_name="Planner Agent",
                status_code=401
            )
        )

        result = self.execute_research()

        saved = self.read_saved_state(result)

        self.assertEqual(
            saved["status"],
            "api_failed"
        )

        self.assertEqual(
            saved["failure"]["status_code"],
            401
        )

        self.assertFalse(
            saved["failure"]["retryable"]
        )

        self.assertEqual(saved["iteration"], 0)

        self.researcher.assert_not_called()

        self.writer.assert_not_called()

    def test_12_independent_persistent_sessions(self):

        first = self.execute_research(
            question="Explain ReAct."
        )

        second = self.execute_research(
            question="Explain Reflexion."
        )

        self.assertNotEqual(
            first["thread_id"],
            second["thread_id"]
        )

        first_saved = self.read_saved_state(first)

        second_saved = self.read_saved_state(second)

        self.assertEqual(
            first_saved["question"],
            "Explain ReAct."
        )

        self.assertEqual(
            second_saved["question"],
            "Explain Reflexion."
        )

        self.assertEqual(first_saved, first)

        self.assertEqual(second_saved, second)

    def test_13_writer_failure_preserves_evaluation(self):

        self.writer.side_effect = (
            APIServiceUnavailableError(
                operation_name="Writer Agent",
                status_code=503
            )
        )

        result = self.execute_research()

        saved = self.read_saved_state(result)

        self.assertEqual(
            saved["status"],
            "api_failed"
        )

        self.assertEqual(
            saved["failure"]["agent"],
            "Writer Agent"
        )

        self.assertEqual(
            saved["evaluation_score"],
            0.95
        )

        self.assertEqual(
            saved["evaluated_iteration"],
            saved["iteration"]
        )

        self.assertTrue(saved["is_sufficient"])

        self.assertEqual(
            len(saved["evidence"]),
            1
        )

        self.assertEqual(saved["final_report"], "")

        self.assertEqual(saved["citations"], [])

    def test_14_failed_agent_checkpoint_exists(self):

        self.evaluator.side_effect = (
            APIServiceUnavailableError(
                operation_name="Evaluator Agent",
                status_code=503
            )
        )

        result = self.execute_research()

        history = self.read_checkpoint_history(
            result
        )

        candidates = [
            snapshot
            for snapshot in history
            if "evaluator" in snapshot.next
        ]

        self.assertTrue(candidates)

        previous = candidates[0]

        self.assertEqual(
            previous.values["iteration"],
            1
        )

        self.assertEqual(
            len(previous.values["evidence"]),
            1
        )

        self.assertIsNone(
            previous.values["failure"]
        )

        self.assertEqual(
            previous.values["status"],
            "researched"
        )


if __name__ == "__main__":

    unittest.main(verbosity=2)
