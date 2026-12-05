
import unittest

from uuid import UUID, uuid1
from datetime import datetime, timedelta

from workflow.session import (
    generate_thread_id,
    validate_thread_id,
    get_utc_timestamp,
    create_research_session,
    build_session_config
)


class ResearchSessionTests(unittest.TestCase):

    def test_01_valid_thread_id(self):

        thread_id = generate_thread_id()

        parsed_id = UUID(thread_id)

        self.assertEqual(
            parsed_id.version,
            4
        )

    def test_02_unique_thread_ids(self):

        thread_ids = {
            generate_thread_id()
            for _ in range(1000)
        }

        self.assertEqual(
            len(thread_ids),
            1000
        )

    def test_03_thread_id_validation(self):

        thread_id = generate_thread_id()

        self.assertEqual(
            validate_thread_id(thread_id),
            thread_id
        )

    def test_04_invalid_thread_ids(self):

        invalid_ids = [
            "",
            " ",
            "invalid-id",
            "12345",
            None,
            123,
            str(uuid1())
        ]

        for thread_id in invalid_ids:

            with self.subTest(thread_id=thread_id):

                with self.assertRaises(ValueError):

                    validate_thread_id(thread_id)

    def test_05_thread_id_normalization(self):

        thread_id = generate_thread_id()

        normalized = validate_thread_id(
            f"  {thread_id.upper()}  "
        )

        self.assertEqual(
            normalized,
            thread_id
        )

    def test_06_utc_timestamp(self):

        timestamp = get_utc_timestamp()

        parsed = datetime.fromisoformat(
            timestamp
        )

        self.assertIsNotNone(
            parsed.tzinfo
        )

        self.assertEqual(
            parsed.utcoffset(),
            timedelta(0)
        )

    def test_07_create_research_session(self):

        session = create_research_session(
            question="Compare ReAct and Reflexion.",
            research_mode="hybrid",
            max_iterations=3
        )

        self.assertEqual(
            session["question"],
            "Compare ReAct and Reflexion."
        )

        self.assertEqual(
            session["research_mode"],
            "hybrid"
        )

        self.assertEqual(
            session["max_iterations"],
            3
        )

        self.assertEqual(
            UUID(session["thread_id"]).version,
            4
        )

        self.assertIn(
            "created_at",
            session
        )

    def test_08_default_session_values(self):

        session = create_research_session(
            question="Explain RAG."
        )

        self.assertEqual(
            session["research_mode"],
            "hybrid"
        )

        self.assertEqual(
            session["max_iterations"],
            3
        )

    def test_09_question_validation(self):

        for question in ("", " ", None, 123):

            with self.subTest(question=question):

                with self.assertRaises(ValueError):

                    create_research_session(
                        question=question
                    )

    def test_10_question_normalization(self):

        session = create_research_session(
            question="  Explain RAG.  "
        )

        self.assertEqual(
            session["question"],
            "Explain RAG."
        )

    def test_11_research_mode_validation(self):

        for mode in (
            "document",
            "web",
            "hybrid"
        ):

            session = create_research_session(
                question="Explain RAG.",
                research_mode=mode
            )

            self.assertEqual(
                session["research_mode"],
                mode
            )

        with self.assertRaises(ValueError):

            create_research_session(
                question="Explain RAG.",
                research_mode="invalid"
            )

    def test_12_iteration_validation(self):

        invalid_values = [
            0,
            -1,
            2.5,
            True,
            "3",
            None
        ]

        for value in invalid_values:

            with self.subTest(value=value):

                with self.assertRaises(ValueError):

                    create_research_session(
                        question="Explain RAG.",
                        max_iterations=value
                    )

    def test_13_build_session_config(self):

        thread_id = generate_thread_id()

        config = build_session_config(
            thread_id=thread_id,
            max_iterations=3
        )

        self.assertEqual(
            config["configurable"]["thread_id"],
            thread_id
        )

        self.assertEqual(
            config["recursion_limit"],
            19
        )

    def test_14_recursion_limit_calculation(self):

        thread_id = generate_thread_id()

        for iterations in (1, 2, 3, 5, 10):

            with self.subTest(iterations=iterations):

                config = build_session_config(
                    thread_id=thread_id,
                    max_iterations=iterations
                )

                self.assertEqual(
                    config["recursion_limit"],
                    iterations * 3 + 10
                )

    def test_15_invalid_config_rejected(self):

        with self.assertRaises(ValueError):

            build_session_config(
                thread_id="invalid-id"
            )

        with self.assertRaises(ValueError):

            build_session_config(
                thread_id=generate_thread_id(),
                max_iterations=0
            )

    def test_16_independent_sessions(self):

        session_one = create_research_session(
            question="Explain ReAct.",
            research_mode="document"
        )

        session_two = create_research_session(
            question="Explain Reflexion.",
            research_mode="web"
        )

        self.assertNotEqual(
            session_one["thread_id"],
            session_two["thread_id"]
        )

        self.assertNotEqual(
            session_one["question"],
            session_two["question"]
        )

        config_one = build_session_config(
            session_one["thread_id"]
        )

        config_two = build_session_config(
            session_two["thread_id"]
        )

        self.assertNotEqual(
            config_one["configurable"]["thread_id"],
            config_two["configurable"]["thread_id"]
        )


if __name__ == "__main__":

    unittest.main(verbosity=2)
