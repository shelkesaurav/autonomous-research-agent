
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

from workflow.recovery import recover_research_state


class RecoveryTests(unittest.TestCase):

    def setUp(self):

        self.temp_dir = TemporaryDirectory()

        self.addCleanup(self.temp_dir.cleanup)

        self.db_path = (
            Path(self.temp_dir.name)
            / "recovery_checkpoints.db"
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
            "title": "ReAct Research Paper",
            "content": "ReAct combines reasoning and acting.",
            "source": "react.pdf",
            "url": None,
            "page": 1,
            "chunk_id": 0
        }

    def save_test_state(self, failed=False):

        def simulated_node(state):

            updates = {
                "iteration": 1,
                "evidence": [self.evidence],
                "evaluation_score": 0.95,
                "evaluated_iteration": 1,
                "is_sufficient": True,
                "useful_source_ids": ["S1"],
                "status": "completed",
                "stop_reason": "evidence_sufficient",
                "final_report": "# Research Report",
                "citations": ["S1"]
            }

            if failed:

                updates.update({
                    "status": "api_failed",
                    "stop_reason": "api_failure",
                    "final_report": "",
                    "citations": [],
                    "evaluation_score": 0.0,
                    "evaluated_iteration": None,
                    "is_sufficient": False,
                    "useful_source_ids": [],
                    "failure": {
                        "agent": "Evaluator Agent",
                        "failure_type": "temporary_api_error",
                        "status_code": 503,
                        "message": "API unavailable.",
                        "retryable": True,
                        "iteration": 1
                    },
                    "errors": [
                        "Evaluator Agent failed."
                    ]
                })

            return updates

        workflow = StateGraph(ResearchState)

        workflow.add_node(
            "simulated_node",
            simulated_node
        )

        workflow.add_edge(
            START,
            "simulated_node"
        )

        workflow.add_edge(
            "simulated_node",
            END
        )

        with open_checkpointer(self.db_path) as saver:

            graph = workflow.compile(
                checkpointer=saver
            )

            return graph.invoke(
                self.initial_state,
                config=self.config,
                durability="sync"
            )

    def test_01_recover_completed_session(self):

        original = self.save_test_state()

        recovered = recover_research_state(
            self.thread_id,
            self.db_path
        )

        self.assertEqual(recovered, original)

    def test_02_recover_thread_id(self):

        self.save_test_state()

        recovered = recover_research_state(
            self.thread_id,
            self.db_path
        )

        self.assertEqual(
            recovered["thread_id"],
            self.thread_id
        )

    def test_03_recover_question(self):

        self.save_test_state()

        recovered = recover_research_state(
            self.thread_id,
            self.db_path
        )

        self.assertEqual(
            recovered["question"],
            "Compare ReAct and Reflexion."
        )

    def test_04_recover_evidence(self):

        self.save_test_state()

        recovered = recover_research_state(
            self.thread_id,
            self.db_path
        )

        self.assertEqual(
            recovered["evidence"],
            [self.evidence]
        )

    def test_05_recover_evaluation(self):

        self.save_test_state()

        recovered = recover_research_state(
            self.thread_id,
            self.db_path
        )

        self.assertEqual(
            recovered["evaluation_score"],
            0.95
        )

        self.assertEqual(
            recovered["evaluated_iteration"],
            1
        )

    def test_06_recover_report(self):

        self.save_test_state()

        recovered = recover_research_state(
            self.thread_id,
            self.db_path
        )

        self.assertEqual(
            recovered["final_report"],
            "# Research Report"
        )

        self.assertEqual(
            recovered["citations"],
            ["S1"]
        )

    def test_07_recover_failed_session(self):

        original = self.save_test_state(
            failed=True
        )

        recovered = recover_research_state(
            self.thread_id,
            self.db_path
        )

        self.assertEqual(
            recovered["status"],
            "api_failed"
        )

        self.assertEqual(
            recovered["failure"]["status_code"],
            503
        )

        self.assertTrue(
            recovered["failure"]["retryable"]
        )

        self.assertEqual(recovered, original)

    def test_08_invalid_thread_id(self):

        with self.assertRaises(ValueError):

            recover_research_state(
                "invalid-thread-id",
                self.db_path
            )

    def test_09_unknown_session(self):

        self.save_test_state()

        with self.assertRaises(LookupError):

            recover_research_state(
                str(uuid4()),
                self.db_path
            )

    def test_10_missing_database(self):

        self.assertFalse(self.db_path.exists())

        with self.assertRaises(FileNotFoundError):

            recover_research_state(
                self.thread_id,
                self.db_path
            )

        self.assertFalse(self.db_path.exists())

    def test_11_recovery_does_not_execute_agents(self):

        self.save_test_state()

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

            recover_research_state(
                self.thread_id,
                self.db_path
            )

            planner.assert_not_called()
            researcher.assert_not_called()
            evaluator.assert_not_called()
            refiner.assert_not_called()
            writer.assert_not_called()

    def test_12_recovered_state_is_independent(self):

        self.save_test_state()

        recovered = recover_research_state(
            self.thread_id,
            self.db_path
        )

        recovered["evidence"].clear()

        recovered["question"] = "Modified question"

        fresh = recover_research_state(
            self.thread_id,
            self.db_path
        )

        self.assertEqual(
            len(fresh["evidence"]),
            1
        )

        self.assertEqual(
            fresh["question"],
            "Compare ReAct and Reflexion."
        )


if __name__ == "__main__":

    unittest.main(verbosity=2)
