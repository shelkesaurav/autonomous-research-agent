
import os
import unittest

from pathlib import Path
from tempfile import TemporaryDirectory
from io import StringIO
from contextlib import redirect_stdout
from unittest.mock import patch

import test_graph

from workflow.state import create_initial_state

from utils.exceptions import (
    APIServiceUnavailableError,
    APIPermanentError
)

from utils.failure_handler import handle_api_failure


class GracefulFailureTests(unittest.TestCase):

    def setUp(self):

        self.temp_dir = TemporaryDirectory()

        self.addCleanup(self.temp_dir.cleanup)

        self.original_directory = Path.cwd()

        self.addCleanup(
            os.chdir,
            self.original_directory
        )

        os.chdir(self.temp_dir.name)

        self.output_dir = Path("outputs")

        self.report_path = (
            self.output_dir /
            "langgraph_research_report.md"
        )

        self.graph_path = (
            self.output_dir /
            "workflow_graph.mmd"
        )

        self.original_report = (
            "# Existing Research Report\n\n"
            "Previously validated research content."
        )

        self.original_graph = (
            "graph TD\n"
            "planner --> researcher"
        )

        self.question = "Explain the ReAct framework."

    def create_existing_files(self):

        self.output_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        self.report_path.write_text(
            self.original_report,
            encoding="utf-8"
        )

        self.graph_path.write_text(
            self.original_graph,
            encoding="utf-8"
        )

    def create_failed_state(
        self,
        agent="Evaluator Agent",
        permanent=False
    ):

        state = create_initial_state(
            question=self.question,
            research_mode="document",
            max_iterations=3
        )

        if agent != "Planner Agent":

            state["iteration"] = 1

            state["evidence"] = [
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

        if agent in (
            "Refiner Agent",
            "Writer Agent"
        ):

            state["evaluated_iteration"] = 1

            state["evaluation_score"] = (
                0.95
                if agent == "Writer Agent"
                else 0.50
            )

            state["is_sufficient"] = (
                agent == "Writer Agent"
            )

            state["useful_source_ids"] = ["S1"]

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

    def execute_interactive_test(self, state):

        output = StringIO()

        with patch(
            "test_graph.build_research_graph"
        ) as mock_build, patch(
            "test_graph.run_research",
            return_value=state
        ) as mock_run, patch(
            "builtins.input",
            side_effect=[
                self.question,
                "document",
                "3"
            ]
        ):

            graph_view = (
                mock_build.return_value
                .get_graph.return_value
            )

            graph_view.nodes = {
                "planner": None,
                "researcher": None,
                "evaluator": None,
                "refiner": None,
                "record_stop_reason": None,
                "writer": None
            }

            graph_view.draw_mermaid.return_value = (
                "graph TD\n"
                "planner --> researcher"
            )

            with redirect_stdout(output):

                test_graph.main()

            mock_run.assert_called_once_with(
                question=self.question,
                research_mode="document",
                max_iterations=3
            )

        return output.getvalue()

    def test_01_existing_report_protected(self):

        self.create_existing_files()

        original_bytes = self.report_path.read_bytes()

        state = self.create_failed_state()

        self.execute_interactive_test(state)

        self.assertEqual(
            self.report_path.read_bytes(),
            original_bytes
        )

    def test_02_existing_graph_protected(self):

        self.create_existing_files()

        original_bytes = self.graph_path.read_bytes()

        state = self.create_failed_state()

        self.execute_interactive_test(state)

        self.assertEqual(
            self.graph_path.read_bytes(),
            original_bytes
        )

    def test_03_no_empty_report_created(self):

        state = self.create_failed_state()

        self.execute_interactive_test(state)

        self.assertFalse(
            self.report_path.exists()
        )

        self.assertFalse(
            self.graph_path.exists()
        )

    def test_04_failure_message_displayed(self):

        state = self.create_failed_state()

        output = self.execute_interactive_test(state)

        self.assertIn(
            "RESEARCH FAILURE SUMMARY",
            output
        )

        self.assertIn(
            "Failed agent: Evaluator Agent",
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

    def test_05_success_output_skipped(self):

        state = self.create_failed_state()

        output = self.execute_interactive_test(state)

        self.assertNotIn(
            "FINAL RESEARCH REPORT",
            output
        )

        self.assertNotIn(
            "LANGGRAPH WORKFLOW VALIDATION: PASSED",
            output
        )

        self.assertNotIn(
            "Report saved to:",
            output
        )

    def test_06_permanent_failure_handling(self):

        state = self.create_failed_state(
            agent="Planner Agent",
            permanent=True
        )

        output = self.execute_interactive_test(state)

        self.assertIn(
            "API status: 401",
            output
        )

        self.assertIn(
            "Retryable: False",
            output
        )

        self.assertFalse(
            self.report_path.exists()
        )

    def test_07_evidence_preservation(self):

        state = self.create_failed_state()

        output = self.execute_interactive_test(state)

        self.assertEqual(
            len(state["evidence"]),
            1
        )

        self.assertIn(
            "Evidence preserved: 1",
            output
        )

    def test_08_writer_failure_report_protection(self):

        self.create_existing_files()

        original_bytes = self.report_path.read_bytes()

        state = self.create_failed_state(
            agent="Writer Agent"
        )

        output = self.execute_interactive_test(state)

        self.assertTrue(
            state["is_sufficient"]
        )

        self.assertEqual(
            state["status"],
            "api_failed"
        )

        self.assertEqual(
            self.report_path.read_bytes(),
            original_bytes
        )

        self.assertIn(
            "Failed agent: Writer Agent",
            output
        )

    def test_09_all_agent_failure_paths(self):

        self.create_existing_files()

        original_bytes = self.report_path.read_bytes()

        agents = [
            "Planner Agent",
            "Researcher Agent",
            "Evaluator Agent",
            "Refiner Agent",
            "Writer Agent"
        ]

        for agent in agents:

            with self.subTest(agent=agent):

                state = self.create_failed_state(
                    agent=agent
                )

                output = self.execute_interactive_test(
                    state
                )

                self.assertIn(
                    f"Failed agent: {agent}",
                    output
                )

                self.assertEqual(
                    self.report_path.read_bytes(),
                    original_bytes
                )

    def test_10_invalid_failure_state_rejected(self):

        self.create_existing_files()

        original_bytes = self.report_path.read_bytes()

        state = self.create_failed_state()

        state["failure"] = None

        with self.assertRaises(AssertionError):

            self.execute_interactive_test(state)

        self.assertEqual(
            self.report_path.read_bytes(),
            original_bytes
        )


if __name__ == "__main__":

    unittest.main(verbosity=2)
