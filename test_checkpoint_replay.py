
import unittest

from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

from langgraph.graph import StateGraph, START, END

from workflow.checkpoint import open_checkpointer
from workflow.session import generate_thread_id

from typing import TypedDict


class ReplayState(TypedDict):

    question: str
    evidence: list[str]
    iteration: int
    status: str
    report: str


class CheckpointReplayTests(unittest.TestCase):

    def setUp(self):

        self.temp_dir = TemporaryDirectory()

        self.addCleanup(self.temp_dir.cleanup)

        self.db_path = (
            Path(self.temp_dir.name)
            / "checkpoint_replay.db"
        )

        self.thread_id = generate_thread_id()

        self.execution_history = []

        self.fail_evaluator = True

        self.config = {
            "configurable": {
                "thread_id": self.thread_id
            },
            "recursion_limit": 20
        }

        self.initial_state = {
            "question": "Explain ReAct.",
            "evidence": [],
            "iteration": 0,
            "status": "initialized",
            "report": ""
        }

    def planner(self, state):

        self.execution_history.append("planner")

        return {
            "status": "planned"
        }

    def researcher(self, state):

        self.execution_history.append("researcher")

        return {
            "evidence": (
                state["evidence"]
                + ["ReAct combines reasoning and acting."]
            ),
            "iteration": state["iteration"] + 1,
            "status": "researched"
        }

    def evaluator(self, state):

        self.execution_history.append("evaluator")

        if self.fail_evaluator:

            return {
                "status": "api_failed"
            }

        return {
            "status": "evaluated"
        }

    def writer(self, state):

        self.execution_history.append("writer")

        return {
            "report": (
                "# Research Report\n\n"
                + "\n".join(state["evidence"])
            ),
            "status": "completed"
        }

    def route_after_evaluation(self, state):

        if state["status"] == "api_failed":

            return "end"

        return "writer"

    def build_graph(self, saver):

        workflow = StateGraph(ReplayState)

        workflow.add_node("planner", self.planner)

        workflow.add_node("researcher", self.researcher)

        workflow.add_node("evaluator", self.evaluator)

        workflow.add_node("writer", self.writer)

        workflow.add_edge(START, "planner")

        workflow.add_edge("planner", "researcher")

        workflow.add_edge("researcher", "evaluator")

        workflow.add_conditional_edges(
            "evaluator",
            self.route_after_evaluation,
            {
                "end": END,
                "writer": "writer"
            }
        )

        workflow.add_edge("writer", END)

        return workflow.compile(
            checkpointer=saver
        )

    def create_failed_session(self):

        with open_checkpointer(self.db_path) as saver:

            graph = self.build_graph(saver)

            failed_state = graph.invoke(
                deepcopy(self.initial_state),
                config=self.config,
                durability="sync"
            )

            failed_snapshot = graph.get_state(
                self.config
            )

            self.assertEqual(
                failed_state["status"],
                "api_failed"
            )

            self.assertEqual(
                failed_snapshot.next,
                ()
            )

            self.assertIsNotNone(
                failed_snapshot.parent_config
            )

            recovery_snapshot = graph.get_state(
                failed_snapshot.parent_config
            )

            self.assertEqual(
                recovery_snapshot.next,
                ("evaluator",)
            )

            replay_config = deepcopy(
                recovery_snapshot.config
            )

            replay_config["recursion_limit"] = 20

            return {
                "failed_state": deepcopy(failed_state),
                "failed_config": deepcopy(
                    failed_snapshot.config
                ),
                "recovery_state": deepcopy(
                    recovery_snapshot.values
                ),
                "replay_config": replay_config
            }

    def replay_session(self, session):

        self.fail_evaluator = False

        self.execution_history.clear()

        with open_checkpointer(self.db_path) as saver:

            graph = self.build_graph(saver)

            result = graph.invoke(
                None,
                config=session["replay_config"],
                durability="sync"
            )

        return result

    def test_01_failed_session_saved(self):

        session = self.create_failed_session()

        self.assertEqual(
            session["failed_state"]["status"],
            "api_failed"
        )

        self.assertEqual(
            self.execution_history,
            ["planner", "researcher", "evaluator"]
        )

    def test_02_pre_failure_checkpoint(self):

        session = self.create_failed_session()

        self.assertEqual(
            session["recovery_state"]["status"],
            "researched"
        )

        self.assertEqual(
            session["recovery_state"]["iteration"],
            1
        )

    def test_03_terminal_checkpoint_does_not_resume(self):

        session = self.create_failed_session()

        self.fail_evaluator = False

        self.execution_history.clear()

        with open_checkpointer(self.db_path) as saver:

            graph = self.build_graph(saver)

            result = graph.invoke(
                None,
                config=self.config,
                durability="sync"
            )

        self.assertEqual(
            result["status"],
            "api_failed"
        )

        self.assertEqual(
            self.execution_history,
            []
        )

    def test_04_historical_checkpoint_replay(self):

        session = self.create_failed_session()

        result = self.replay_session(session)

        self.assertEqual(
            result["status"],
            "completed"
        )

    def test_05_only_remaining_nodes_execute(self):

        session = self.create_failed_session()

        self.replay_session(session)

        self.assertEqual(
            self.execution_history,
            ["evaluator", "writer"]
        )

    def test_06_evidence_preservation(self):

        session = self.create_failed_session()

        result = self.replay_session(session)

        self.assertEqual(
            result["evidence"],
            session["failed_state"]["evidence"]
        )

        self.assertEqual(
            len(result["evidence"]),
            1
        )

    def test_07_iteration_preservation(self):

        session = self.create_failed_session()

        result = self.replay_session(session)

        self.assertEqual(
            result["iteration"],
            1
        )

    def test_08_report_generation(self):

        session = self.create_failed_session()

        result = self.replay_session(session)

        self.assertTrue(
            result["report"].startswith(
                "# Research Report"
            )
        )

        self.assertIn(
            "ReAct combines reasoning and acting.",
            result["report"]
        )

    def test_09_resumed_state_persisted(self):

        session = self.create_failed_session()

        result = self.replay_session(session)

        with open_checkpointer(self.db_path) as saver:

            graph = self.build_graph(saver)

            latest = graph.get_state(
                self.config
            )

            self.assertEqual(
                latest.values,
                result
            )

            self.assertEqual(
                latest.next,
                ()
            )

    def test_10_original_failure_preserved(self):

        session = self.create_failed_session()

        self.replay_session(session)

        with open_checkpointer(self.db_path) as saver:

            graph = self.build_graph(saver)

            original = graph.get_state(
                session["failed_config"]
            )

            self.assertEqual(
                original.values,
                session["failed_state"]
            )

    def test_11_recovery_checkpoint_preserved(self):

        session = self.create_failed_session()

        self.replay_session(session)

        with open_checkpointer(self.db_path) as saver:

            graph = self.build_graph(saver)

            original = graph.get_state(
                session["replay_config"]
            )

            self.assertEqual(
                original.values,
                session["recovery_state"]
            )

    def test_12_replay_execution_summary(self):

        session = self.create_failed_session()

        original_history = list(
            self.execution_history
        )

        result = self.replay_session(session)

        print("\n" + "=" * 60)

        print("CHECKPOINT REPLAY VALIDATION")

        print("=" * 60)

        print(
            "Thread ID:",
            self.thread_id
        )

        print(
            "Original execution:",
            " -> ".join(original_history)
        )

        print(
            "Original status:",
            session["failed_state"]["status"]
        )

        print(
            "Recovery status:",
            session["recovery_state"]["status"]
        )

        print(
            "Resumed execution:",
            " -> ".join(self.execution_history)
        )

        print(
            "Final status:",
            result["status"]
        )

        print(
            "Evidence preserved:",
            len(result["evidence"])
        )

        print(
            "Research iterations:",
            result["iteration"]
        )

        self.assertEqual(
            result["status"],
            "completed"
        )

        self.assertEqual(
            self.execution_history,
            ["evaluator", "writer"]
        )

        print("Checkpoint replay: PASSED")

        print("=" * 60)


if __name__ == "__main__":

    unittest.main(verbosity=2)
