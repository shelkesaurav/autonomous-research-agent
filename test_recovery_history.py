
import unittest

from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4
from unittest.mock import patch

from langgraph.graph import StateGraph, START, END

from workflow.state import ResearchState

from workflow.session import (
    create_research_session,
    create_session_state,
    build_session_config
)

from workflow.checkpoint import open_checkpointer

from workflow.recovery import (
    recover_research_state,
    get_research_history
)


class RecoveryHistoryTests(unittest.TestCase):

    def setUp(self):

        self.temp_dir = TemporaryDirectory()

        self.addCleanup(self.temp_dir.cleanup)

        self.db_path = (
            Path(self.temp_dir.name)
            / "history_checkpoints.db"
        )

        self.session = create_research_session(
            question="Compare ReAct and Reflexion.",
            research_mode="document",
            max_iterations=3
        )

        self.thread_id = self.session["thread_id"]

        self.initial_state = create_session_state(
            self.session
        )

        self.config = build_session_config(
            thread_id=self.thread_id,
            max_iterations=3
        )

        self.evidence = {
            "source_id": "S1",
            "task_id": "T1",
            "source_type": "document",
            "title": "ReAct Paper",
            "content": "ReAct combines reasoning and acting.",
            "source": "react.pdf",
            "url": None,
            "page": 1,
            "chunk_id": 0
        }

    # --------------------------------------------------
    # Create real SQLite checkpoints
    # --------------------------------------------------

    def save_test_workflow(
        self,
        failed=False,
        session=None
    ):

        if session is None:

            session = self.session

        initial_state = create_session_state(
            session
        )

        config = build_session_config(
            thread_id=session["thread_id"],
            max_iterations=session["max_iterations"]
        )

        def planner(state):

            plan = [
                {
                    "task_id": "T1",
                    "question": "Explain ReAct.",
                    "search_query": "ReAct architecture"
                }
            ]

            return {
                "research_plan": plan,
                "original_research_plan": plan,
                "query_history": [
                    "ReAct architecture"
                ],
                "status": "planned"
            }

        def researcher(state):

            return {
                "evidence": [self.evidence],
                "iteration": 1,
                "status": "researched"
            }

        def evaluator(state):

            if failed:

                return {
                    "status": "api_failed",
                    "stop_reason": "api_failure",
                    "failure": {
                        "agent": "Evaluator Agent",
                        "failure_type":
                            "temporary_api_error",
                        "status_code": 503,
                        "message": "API unavailable.",
                        "retryable": True,
                        "iteration": 1
                    }
                }

            return {
                "evaluation_score": 0.95,
                "evaluated_iteration": 1,
                "is_sufficient": True,
                "useful_source_ids": ["S1"],
                "status": "evaluated"
            }

        def writer(state):

            return {
                "final_report": (
                    "# Research Report\n\n"
                    "ReAct combines reasoning "
                    "and acting [S1]."
                ),
                "citations": ["S1"],
                "status": "completed",
                "stop_reason": "evidence_sufficient"
            }

        def route_after_evaluation(state):

            if state["status"] == "api_failed":

                return "end"

            return "writer"

        workflow = StateGraph(ResearchState)

        workflow.add_node("planner", planner)

        workflow.add_node("researcher", researcher)

        workflow.add_node("evaluator", evaluator)

        workflow.add_node("writer", writer)

        workflow.add_edge(START, "planner")

        workflow.add_edge("planner", "researcher")

        workflow.add_edge("researcher", "evaluator")

        workflow.add_conditional_edges(
            "evaluator",
            route_after_evaluation,
            {
                "end": END,
                "writer": "writer"
            }
        )

        workflow.add_edge("writer", END)

        with open_checkpointer(self.db_path) as saver:

            graph = workflow.compile(
                checkpointer=saver
            )

            return graph.invoke(
                initial_state,
                config=config,
                durability="sync"
            )

    def read_history(self):

        return get_research_history(
            self.thread_id,
            self.db_path
        )

    # --------------------------------------------------
    # History tests
    # --------------------------------------------------

    def test_01_history_retrieval(self):

        self.save_test_workflow()

        history = self.read_history()

        self.assertGreaterEqual(
            len(history),
            5
        )

    def test_02_latest_checkpoint_first(self):

        result = self.save_test_workflow()

        history = self.read_history()

        self.assertEqual(
            history[0]["state"],
            result
        )

        self.assertEqual(
            history[0]["status"],
            "completed"
        )

    def test_03_unique_checkpoint_ids(self):

        self.save_test_workflow()

        history = self.read_history()

        checkpoint_ids = [
            item["checkpoint_id"]
            for item in history
        ]

        self.assertEqual(
            len(checkpoint_ids),
            len(set(checkpoint_ids))
        )

        self.assertTrue(
            all(checkpoint_ids)
        )

    def test_04_thread_id_consistency(self):

        self.save_test_workflow()

        history = self.read_history()

        for checkpoint in history:

            self.assertEqual(
                checkpoint["thread_id"],
                self.thread_id
            )

    def test_05_checkpoint_configuration(self):

        self.save_test_workflow()

        history = self.read_history()

        for checkpoint in history:

            configurable = checkpoint[
                "config"
            ]["configurable"]

            self.assertEqual(
                configurable["thread_id"],
                self.thread_id
            )

            self.assertEqual(
                configurable["checkpoint_id"],
                checkpoint["checkpoint_id"]
            )

    def test_06_execution_step_order(self):

        self.save_test_workflow()

        history = self.read_history()

        steps = [
            checkpoint["step"]
            for checkpoint in history
            if checkpoint["step"] is not None
        ]

        self.assertTrue(steps)

        self.assertEqual(
            steps,
            sorted(steps, reverse=True)
        )

    def test_07_next_node_information(self):

        self.save_test_workflow()

        history = self.read_history()

        next_nodes = [
            node
            for checkpoint in history
            for node in checkpoint["next_nodes"]
        ]

        self.assertIn("planner", next_nodes)

        self.assertIn("researcher", next_nodes)

        self.assertIn("evaluator", next_nodes)

        self.assertIn("writer", next_nodes)

        self.assertEqual(
            history[0]["next_nodes"],
            []
        )

    def test_08_evidence_history(self):

        self.save_test_workflow()

        history = self.read_history()

        counts = [
            checkpoint["evidence_count"]
            for checkpoint in history
        ]

        self.assertIn(0, counts)

        self.assertIn(1, counts)

        self.assertEqual(
            history[0]["evidence_count"],
            1
        )

    def test_09_failed_session_history(self):

        self.save_test_workflow(
            failed=True
        )

        history = self.read_history()

        self.assertEqual(
            history[0]["status"],
            "api_failed"
        )

        self.assertEqual(
            history[0]["state"]["failure"]["status_code"],
            503
        )

    def test_10_pre_failure_checkpoint(self):

        self.save_test_workflow(
            failed=True
        )

        history = self.read_history()

        candidates = [
            checkpoint
            for checkpoint in history
            if "evaluator" in checkpoint["next_nodes"]
        ]

        self.assertTrue(candidates)

        candidate = candidates[0]

        self.assertEqual(
            candidate["status"],
            "researched"
        )

        self.assertEqual(
            candidate["iteration"],
            1
        )

        self.assertEqual(
            candidate["evidence_count"],
            1
        )

        self.assertIsNone(
            candidate["state"]["failure"]
        )

    def test_11_parent_checkpoint_relationship(self):

        self.save_test_workflow()

        history = self.read_history()

        for index in range(len(history) - 1):

            self.assertEqual(
                history[index]["parent_checkpoint_id"],
                history[index + 1]["checkpoint_id"]
            )

        self.assertIsNone(
            history[-1]["parent_checkpoint_id"]
        )

    def test_12_unknown_session(self):

        self.save_test_workflow()

        with self.assertRaises(LookupError):

            get_research_history(
                str(uuid4()),
                self.db_path
            )

    def test_13_invalid_thread_id(self):

        with self.assertRaises(ValueError):

            get_research_history(
                "invalid-thread-id",
                self.db_path
            )

    def test_14_missing_database(self):

        with self.assertRaises(FileNotFoundError):

            self.read_history()

        self.assertFalse(
            self.db_path.exists()
        )

    def test_15_no_agent_execution(self):

        self.save_test_workflow()

        with patch(
            "workflow.graph.planner_agent"
        ) as planner, patch(
            "workflow.graph.researcher_agent"
        ) as researcher, patch(
            "workflow.graph.evaluator_agent"
        ) as evaluator, patch(
            "workflow.graph.refiner_agent"
        ) as refiner, patch(
            "workflow.graph.writer_agent"
        ) as writer:

            self.read_history()

            planner.assert_not_called()

            researcher.assert_not_called()

            evaluator.assert_not_called()

            refiner.assert_not_called()

            writer.assert_not_called()

    def test_16_independent_sessions(self):

        self.save_test_workflow()

        second_session = create_research_session(
            question="Explain Reflexion.",
            research_mode="document"
        )

        self.save_test_workflow(
            session=second_session
        )

        first_history = self.read_history()

        second_history = get_research_history(
            second_session["thread_id"],
            self.db_path
        )

        self.assertEqual(
            first_history[0]["state"]["question"],
            "Compare ReAct and Reflexion."
        )

        self.assertEqual(
            second_history[0]["state"]["question"],
            "Explain Reflexion."
        )

        first_ids = {
            item["checkpoint_id"]
            for item in first_history
        }

        second_ids = {
            item["checkpoint_id"]
            for item in second_history
        }

        self.assertTrue(
            first_ids.isdisjoint(second_ids)
        )

    def test_17_history_does_not_modify_state(self):

        original = self.save_test_workflow()

        history = self.read_history()

        history[0]["state"]["evidence"].clear()

        history[0]["state"]["question"] = (
            "Modified question"
        )

        recovered = recover_research_state(
            self.thread_id,
            self.db_path
        )

        self.assertEqual(
            recovered,
            original
        )

    def test_18_checkpoint_timestamps(self):

        self.save_test_workflow()

        history = self.read_history()

        for checkpoint in history:

            self.assertIsInstance(
                checkpoint["created_at"],
                str
            )

            self.assertTrue(
                checkpoint["created_at"]
            )


if __name__ == "__main__":

    unittest.main(verbosity=2)
