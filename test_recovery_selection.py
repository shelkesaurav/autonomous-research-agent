
import unittest

from copy import deepcopy
from unittest.mock import patch

from workflow.session import (
    create_research_session,
    create_session_state
)

from workflow.recovery import (
    select_recovery_checkpoint,
    find_recovery_checkpoint
)


class RecoverySelectionTests(unittest.TestCase):

    def setUp(self):

        session = create_research_session(
            question="Compare ReAct and Reflexion.",
            research_mode="document",
            max_iterations=3
        )

        self.thread_id = session["thread_id"]

        self.state = create_session_state(session)

        self.state.update({
            "status": "researched",
            "iteration": 1,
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

        self.history = self.create_history(
            agent="Evaluator Agent",
            node="evaluator",
            status="researched"
        )

    def make_checkpoint(
        self,
        checkpoint_id,
        state,
        next_nodes,
        parent_id,
        step
    ):

        return {
            "checkpoint_id": checkpoint_id,
            "thread_id": self.thread_id,
            "created_at": state["created_at"],
            "step": step,
            "next_nodes": next_nodes,
            "status": state["status"],
            "iteration": state["iteration"],
            "evidence_count": len(state["evidence"]),
            "state": deepcopy(state),
            "config": {
                "configurable": {
                    "thread_id": self.thread_id,
                    "checkpoint_ns": "",
                    "checkpoint_id": checkpoint_id
                }
            },
            "parent_checkpoint_id": parent_id
        }

    def create_history(
        self,
        agent,
        node,
        status,
        stop_reason="not_stopped"
    ):

        before = deepcopy(self.state)

        before["status"] = status

        before["stop_reason"] = stop_reason

        if node == "planner":

            before["iteration"] = 0

            before["evidence"] = []

        failed = deepcopy(before)

        failed.update({
            "status": "api_failed",
            "stop_reason": "api_failure",
            "failure": {
                "agent": agent,
                "failure_type": "temporary_api_error",
                "status_code": 503,
                "message": "API unavailable.",
                "retryable": True,
                "iteration": before["iteration"]
            },
            "errors": ["API unavailable."]
        })

        return [
            self.make_checkpoint(
                "checkpoint-failed",
                failed,
                [],
                "checkpoint-recovery",
                4
            ),
            self.make_checkpoint(
                "checkpoint-recovery",
                before,
                [node],
                None,
                3
            )
        ]

    def test_01_evaluator_recovery(self):

        result = select_recovery_checkpoint(
            self.history
        )

        self.assertEqual(
            result["recovery_node"],
            "evaluator"
        )

    def test_02_planner_recovery(self):

        history = self.create_history(
            "Planner Agent",
            "planner",
            "initialized"
        )

        result = select_recovery_checkpoint(history)

        self.assertEqual(result["recovery_node"], "planner")

        self.assertEqual(result["iteration"], 0)

    def test_03_researcher_recovery(self):

        history = self.create_history(
            "Researcher Agent",
            "researcher",
            "planned"
        )

        result = select_recovery_checkpoint(history)

        self.assertEqual(
            result["recovery_node"],
            "researcher"
        )

    def test_04_refiner_recovery(self):

        history = self.create_history(
            "Refiner Agent",
            "refiner",
            "evaluated"
        )

        result = select_recovery_checkpoint(history)

        self.assertEqual(result["recovery_node"], "refiner")

    def test_05_writer_recovery(self):

        history = self.create_history(
            "Writer Agent",
            "writer",
            "evaluated",
            "evidence_sufficient"
        )

        result = select_recovery_checkpoint(history)

        self.assertEqual(result["recovery_node"], "writer")

        self.assertEqual(
            result["state"]["stop_reason"],
            "evidence_sufficient"
        )

    def test_06_correct_checkpoint_id(self):

        result = select_recovery_checkpoint(
            self.history
        )

        self.assertEqual(
            result["recovery_checkpoint_id"],
            "checkpoint-recovery"
        )

        self.assertEqual(
            result["failed_checkpoint_id"],
            "checkpoint-failed"
        )

    def test_07_evidence_preservation(self):

        result = select_recovery_checkpoint(
            self.history
        )

        self.assertEqual(result["evidence_count"], 1)

        self.assertEqual(
            result["state"]["evidence"],
            self.state["evidence"]
        )

    def test_08_failure_free_recovery_state(self):

        result = select_recovery_checkpoint(
            self.history
        )

        self.assertIsNone(result["state"]["failure"])

        self.assertEqual(
            result["state"]["status"],
            "researched"
        )

    def test_09_recovery_configuration(self):

        result = select_recovery_checkpoint(
            self.history
        )

        config = result["config"]

        self.assertEqual(
            config["configurable"]["thread_id"],
            self.thread_id
        )

        self.assertEqual(
            config["configurable"]["checkpoint_id"],
            "checkpoint-recovery"
        )

        self.assertEqual(
            config["recursion_limit"],
            19
        )

    def test_10_permanent_failure_rejected(self):

        self.history[0]["state"]["failure"].update({
            "failure_type": "permanent_api_error",
            "status_code": 401,
            "retryable": False
        })

        with self.assertRaises(ValueError):

            select_recovery_checkpoint(self.history)

    def test_11_empty_history(self):

        with self.assertRaises(LookupError):

            select_recovery_checkpoint([])

    def test_12_missing_parent(self):

        self.history[0]["parent_checkpoint_id"] = None

        with self.assertRaises(LookupError):

            select_recovery_checkpoint(self.history)

    def test_13_parent_not_found(self):

        self.history[0]["parent_checkpoint_id"] = (
            "unknown-checkpoint"
        )

        with self.assertRaises(LookupError):

            select_recovery_checkpoint(self.history)

    def test_14_wrong_next_node(self):

        self.history[1]["next_nodes"] = ["writer"]

        with self.assertRaises(RuntimeError):

            select_recovery_checkpoint(self.history)

    def test_15_iteration_mismatch(self):

        self.history[1]["state"]["iteration"] = 0

        with self.assertRaises(RuntimeError):

            select_recovery_checkpoint(self.history)

    def test_16_evidence_mismatch(self):

        self.history[1]["state"]["evidence"] = []

        with self.assertRaises(RuntimeError):

            select_recovery_checkpoint(self.history)

    def test_17_session_mismatch(self):

        self.history[1]["thread_id"] = "different-session"

        with self.assertRaises(RuntimeError):

            select_recovery_checkpoint(self.history)

    def test_18_failed_parent_rejected(self):

        self.history[1]["state"]["status"] = "api_failed"

        with self.assertRaises(RuntimeError):

            select_recovery_checkpoint(self.history)

    def test_19_configuration_mismatch(self):

        self.history[1]["config"]["configurable"][
            "checkpoint_id"
        ] = "wrong-checkpoint"

        with self.assertRaises(RuntimeError):

            select_recovery_checkpoint(self.history)

    def test_20_original_history_preserved(self):

        original = deepcopy(self.history)

        result = select_recovery_checkpoint(
            self.history
        )

        result["state"]["evidence"].clear()

        result["config"]["configurable"][
            "checkpoint_id"
        ] = "modified"

        self.assertEqual(self.history, original)

    def test_21_correct_parent_on_branched_history(self):

        unrelated = deepcopy(self.history[1])

        unrelated["checkpoint_id"] = "other-branch"

        unrelated["config"]["configurable"][
            "checkpoint_id"
        ] = "other-branch"

        self.history.insert(1, unrelated)

        result = select_recovery_checkpoint(
            self.history
        )

        self.assertEqual(
            result["recovery_checkpoint_id"],
            "checkpoint-recovery"
        )

    def test_22_duplicate_checkpoint_rejected(self):

        self.history.append(
            deepcopy(self.history[1])
        )

        with self.assertRaises(RuntimeError):

            select_recovery_checkpoint(self.history)

    def test_23_find_recovery_checkpoint(self):

        with patch(
            "workflow.recovery.get_research_history",
            return_value=self.history
        ) as mock_history:

            result = find_recovery_checkpoint(
                self.thread_id,
                "test_checkpoints.db"
            )

            mock_history.assert_called_once_with(
                thread_id=self.thread_id,
                db_path="test_checkpoints.db"
            )

        self.assertEqual(
            result["recovery_node"],
            "evaluator"
        )

    def test_24_final_iteration_recovery(self):

        self.history[0]["state"]["iteration"] = 3

        self.history[0]["state"]["failure"]["iteration"] = 3

        self.history[1]["state"]["iteration"] = 3

        result = select_recovery_checkpoint(
            self.history
        )

        self.assertEqual(result["iteration"], 3)

    def test_25_writer_stop_reason_validation(self):

        history = self.create_history(
            "Writer Agent",
            "writer",
            "evaluated"
        )

        with self.assertRaises(RuntimeError):

            select_recovery_checkpoint(history)

    def test_26_research_plan_mismatch(self):

        self.history[1]["state"]["research_plan"] = [
            {
                "task_id": "T2",
                "question": "Different question",
                "search_query": "Different query"
            }
        ]

        with self.assertRaises(RuntimeError):

            select_recovery_checkpoint(self.history)

    def test_27_nonterminal_failure_rejected(self):

        self.history[0]["next_nodes"] = ["writer"]

        with self.assertRaises(RuntimeError):

            select_recovery_checkpoint(self.history)

    def test_28_invalid_parent_status(self):

        self.history[1]["state"]["status"] = "completed"

        with self.assertRaises(RuntimeError):

            select_recovery_checkpoint(self.history)


if __name__ == "__main__":

    unittest.main(verbosity=2)
