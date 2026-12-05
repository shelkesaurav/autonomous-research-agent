
import unittest

from workflow.state import create_initial_state

from workflow.session import (
    create_research_session,
    create_session_state,
    build_session_config
)


class SessionMetadataTests(unittest.TestCase):

    def setUp(self):

        self.session = create_research_session(
            question="Compare ReAct and Reflexion.",
            research_mode="hybrid",
            max_iterations=3
        )

    def test_01_thread_id_preserved(self):

        state = create_session_state(self.session)

        self.assertEqual(
            state["thread_id"],
            self.session["thread_id"]
        )

    def test_02_timestamp_preserved(self):

        state = create_session_state(self.session)

        self.assertEqual(
            state["created_at"],
            self.session["created_at"]
        )

    def test_03_question_preserved(self):

        state = create_session_state(self.session)

        self.assertEqual(
            state["question"],
            self.session["question"]
        )

    def test_04_research_mode_preserved(self):

        state = create_session_state(self.session)

        self.assertEqual(
            state["research_mode"],
            "hybrid"
        )

    def test_05_iteration_limit_preserved(self):

        state = create_session_state(self.session)

        self.assertEqual(
            state["max_iterations"],
            3
        )

    def test_06_initial_state_defaults(self):

        state = create_session_state(self.session)

        self.assertEqual(state["iteration"], 0)

        self.assertEqual(state["evidence"], [])

        self.assertEqual(state["research_plan"], [])

        self.assertEqual(state["status"], "initialized")

        self.assertEqual(
            state["stop_reason"],
            "not_stopped"
        )

        self.assertIsNone(state["failure"])

    def test_07_standard_state_compatibility(self):

        state = create_initial_state(
            question="Test standard research."
        )

        self.assertNotIn("thread_id", state)

        self.assertNotIn("created_at", state)

        self.assertEqual(
            state["status"],
            "initialized"
        )

    def test_08_invalid_thread_id(self):

        session = dict(self.session)

        session["thread_id"] = "invalid-id"

        with self.assertRaises(ValueError):

            create_session_state(session)

    def test_09_invalid_timestamp(self):

        session = dict(self.session)

        session["created_at"] = "invalid-timestamp"

        with self.assertRaises(ValueError):

            create_session_state(session)

    def test_10_timestamp_without_timezone(self):

        session = dict(self.session)

        session["created_at"] = "2026-12-04T10:00:00"

        with self.assertRaises(ValueError):

            create_session_state(session)

    def test_11_independent_session_states(self):

        second_session = create_research_session(
            question="Explain Agentic RAG."
        )

        first_state = create_session_state(
            self.session
        )

        second_state = create_session_state(
            second_session
        )

        self.assertNotEqual(
            first_state["thread_id"],
            second_state["thread_id"]
        )

        first_state["query_history"].append(
            "ReAct architecture"
        )

        self.assertEqual(
            second_state["query_history"],
            []
        )

    def test_12_config_thread_id_consistency(self):

        state = create_session_state(self.session)

        config = build_session_config(
            thread_id=self.session["thread_id"],
            max_iterations=self.session["max_iterations"]
        )

        self.assertEqual(
            state["thread_id"],
            config["configurable"]["thread_id"]
        )


if __name__ == "__main__":

    unittest.main(verbosity=2)
