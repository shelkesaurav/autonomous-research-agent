
import unittest

from copy import deepcopy
from unittest.mock import patch, MagicMock

import workflow.graph as graph_module

from agents.writer import WriterOutput

from generation.report_generator import (
    validate_citations
)


# ==========================================================
# CONTROLLED AGENT RESPONSES
# ==========================================================

def mock_planner(state):
    """Generate a controlled initial research plan."""

    plan = [
        {
            "task_id": "T1",
            "question": "What is ReAct?",
            "search_query": "ReAct framework architecture"
        }
    ]

    return {
        "research_plan": plan,
        "original_research_plan": deepcopy(plan),
        "query_history": [
            task["search_query"]
            for task in plan
        ],
        "status": "planned"
    }


def mock_document_search(query, **kwargs):
    """Return unique controlled evidence for each query."""

    return [
        {
            "source_id": "S1",
            "source": "research.pdf",
            "page": 1,
            "chunk_id": 1,
            "content": (
                f"Controlled research evidence for {query}."
            )
        }
    ]


def mock_refiner(state):
    """Generate a unique follow-up research query."""

    next_iteration = state["iteration"] + 1

    query = (
        f"ReAct follow-up research iteration "
        f"{next_iteration}"
    )

    task = {
        "task_id": f"R{next_iteration}_T1",
        "question": (
            f"Investigate information gap "
            f"{next_iteration}"
        ),
        "search_query": query
    }

    return {
        "research_plan": [task],
        "query_history": [
            *state["query_history"],
            query
        ],
        "status": "refined"
    }


def mock_stalled_refiner(state):
    """Simulate failure to generate unique queries."""

    return {
        "status": "refinement_stalled"
    }


def create_evaluator(sufficient_after=None):
    """Create an evaluator with controlled stopping behavior."""

    def mock_evaluator(state):

        iteration = state["iteration"]

        sufficient = (
            sufficient_after is not None
            and iteration >= sufficient_after
        )

        source_ids = [
            item["source_id"]
            for item in state["evidence"]
        ]

        return {
            "evaluation_score": (
                0.95 if sufficient else 0.55
            ),
            "is_sufficient": sufficient,
            "feedback": (
                "Evidence is sufficient."
                if sufficient
                else "Additional evidence is required."
            ),
            "missing_information": (
                []
                if sufficient
                else ["Additional framework details"]
            ),
            "useful_source_ids": source_ids,
            "weak_source_ids": [],
            "status": "evaluated"
        }

    return mock_evaluator


# ==========================================================
# INTEGRATION TESTS
# ==========================================================

class WorkflowIntegrationTests(unittest.TestCase):

    def setUp(self):

        # Prevent reuse of previously compiled graphs

        graph_module.build_research_graph.cache_clear()

    def tearDown(self):

        # Prevent mocked nodes from remaining cached

        graph_module.build_research_graph.cache_clear()

    def run_controlled_workflow(
        self,
        sufficient_after=None,
        max_iterations=3,
        stalled=False
    ):
        """Execute the real graph with controlled dependencies."""

        evaluator = create_evaluator(
            sufficient_after
        )

        refiner = (
            mock_stalled_refiner
            if stalled
            else mock_refiner
        )

        execution_history = []

        def tracked_planner(state):

            execution_history.append("planner")

            return mock_planner(state)

        def tracked_researcher(state):

            execution_history.append("researcher")

            from agents.researcher import researcher_agent

            return researcher_agent(state)

        def tracked_evaluator(state):

            execution_history.append("evaluator")

            return evaluator(state)

        def tracked_refiner(state):

            execution_history.append("refiner")

            return refiner(state)

        def tracked_stop_reason(state):

            execution_history.append(
                "record_stop_reason"
            )

            from workflow.routing import record_stop_reason

            return record_stop_reason(state)

        def tracked_writer(state):

            execution_history.append("writer")

            from agents.writer import writer_agent

            # Generate controlled report with actual source IDs

            citations = ", ".join(
                item["source_id"]
                for item in state["evidence"]
            )

            report = (
                "# Controlled Research Report\n\n"
                "## Executive Summary\n\n"
                f"Controlled research findings [{citations}].\n\n"
                "## Conclusion\n\n"
                "Research workflow testing completed."
            )

            mock_llm = MagicMock()

            mock_llm.with_structured_output.return_value.invoke.return_value = (
                WriterOutput(report=report)
            )

            with patch(
                "agents.writer.get_llm",
                return_value=mock_llm
            ):

                return writer_agent(state)

        # Patch dependencies before compiling the graph

        with (
            patch.object(
                graph_module,
                "planner_agent",
                tracked_planner
            ),
            patch.object(
                graph_module,
                "researcher_agent",
                tracked_researcher
            ),
            patch.object(
                graph_module,
                "evaluator_agent",
                tracked_evaluator
            ),
            patch.object(
                graph_module,
                "refiner_agent",
                tracked_refiner
            ),
            patch.object(
                graph_module,
                "record_stop_reason",
                tracked_stop_reason
            ),
            patch.object(
                graph_module,
                "writer_agent",
                tracked_writer
            ),
            patch(
                "agents.researcher.search_documents",
                side_effect=mock_document_search
            ) as document_search,
            patch(
                "agents.researcher.search_web"
            ) as web_search
        ):

            graph_module.build_research_graph.cache_clear()

            try:

                final_state = graph_module.run_research(
                    question="Explain the ReAct framework",
                    research_mode="document",
                    max_iterations=max_iterations
                )

                self.assertEqual(
                    document_search.call_count,
                    final_state["iteration"]
                )

                web_search.assert_not_called()

            finally:

                graph_module.build_research_graph.cache_clear()

        print("\nExecution history:")

        print(" -> ".join(execution_history))

        print(
            f"Final stop reason: "
            f"{final_state['stop_reason']}"
        )

        return final_state, execution_history

    # ------------------------------------------------------
    # TEST 1: Early stopping
    # ------------------------------------------------------

    def test_01_early_stopping(self):

        state, history = self.run_controlled_workflow(
            sufficient_after=1
        )

        self.assertEqual(
            state["iteration"],
            1
        )

        self.assertEqual(
            state["stop_reason"],
            "evidence_sufficient"
        )

        self.assertEqual(
            state["status"],
            "completed"
        )

        self.assertEqual(
            history,
            [
                "planner",
                "researcher",
                "evaluator",
                "record_stop_reason",
                "writer"
            ]
        )

    # ------------------------------------------------------
    # TEST 2: Successful multi-iteration research
    # ------------------------------------------------------

    def test_02_successful_refinement(self):

        state, history = self.run_controlled_workflow(
            sufficient_after=2,
            max_iterations=3
        )

        self.assertEqual(
            state["iteration"],
            2
        )

        self.assertTrue(
            state["is_sufficient"]
        )

        self.assertEqual(
            state["stop_reason"],
            "evidence_sufficient"
        )

        self.assertEqual(
            state["status"],
            "completed"
        )

        self.assertEqual(
            history,
            [
                "planner",
                "researcher",
                "evaluator",
                "refiner",
                "researcher",
                "evaluator",
                "record_stop_reason",
                "writer"
            ]
        )

    # ------------------------------------------------------
    # TEST 3: Maximum iterations reached
    # ------------------------------------------------------

    def test_03_maximum_iterations(self):

        state, history = self.run_controlled_workflow(
            sufficient_after=None,
            max_iterations=3
        )

        self.assertEqual(
            state["iteration"],
            3
        )

        self.assertFalse(
            state["is_sufficient"]
        )

        self.assertEqual(
            state["stop_reason"],
            "max_iterations_reached"
        )

        self.assertEqual(
            state["status"],
            "completed_with_limitations"
        )

        self.assertEqual(
            history.count("researcher"),
            3
        )

        self.assertEqual(
            history.count("refiner"),
            2
        )

        self.assertIn(
            "Research limitation",
            state["final_report"]
        )

    # ------------------------------------------------------
    # TEST 4: Stalled refinement
    # ------------------------------------------------------

    def test_04_stalled_refinement(self):

        state, history = self.run_controlled_workflow(
            sufficient_after=None,
            stalled=True
        )

        self.assertEqual(
            state["iteration"],
            1
        )

        self.assertEqual(
            state["stop_reason"],
            "refinement_stalled"
        )

        self.assertEqual(
            state["status"],
            "completed_with_limitations"
        )

        self.assertEqual(
            history.count("researcher"),
            1
        )

        self.assertEqual(
            history.count("refiner"),
            1
        )

        self.assertIn(
            "no new unique",
            state["final_report"]
        )

    # ------------------------------------------------------
    # TEST 5: Evidence accumulation
    # ------------------------------------------------------

    def test_05_evidence_accumulation(self):

        state, history = self.run_controlled_workflow(
            sufficient_after=3
        )

        self.assertEqual(
            len(state["evidence"]),
            3
        )

        source_ids = [
            item["source_id"]
            for item in state["evidence"]
        ]

        self.assertEqual(
            source_ids,
            ["S1", "S2", "S3"]
        )

        self.assertEqual(
            len(set(source_ids)),
            3
        )

    # ------------------------------------------------------
    # TEST 6: Original research plan preservation
    # ------------------------------------------------------

    def test_06_original_plan_preservation(self):

        state, history = self.run_controlled_workflow(
            sufficient_after=3
        )

        original_plan = state[
            "original_research_plan"
        ]

        self.assertEqual(
            len(original_plan),
            1
        )

        self.assertEqual(
            original_plan[0]["task_id"],
            "T1"
        )

        self.assertEqual(
            original_plan[0]["search_query"],
            "ReAct framework architecture"
        )

        self.assertNotEqual(
            state["research_plan"],
            original_plan
        )

        self.assertEqual(
            history.count("planner"),
            1
        )

    # ------------------------------------------------------
    # TEST 7: Query history preservation
    # ------------------------------------------------------

    def test_07_query_history(self):

        state, history = self.run_controlled_workflow(
            sufficient_after=3
        )

        queries = state["query_history"]

        self.assertEqual(
            len(queries),
            3
        )

        self.assertEqual(
            len(set(queries)),
            3
        )

        self.assertEqual(
            queries[0],
            "ReAct framework architecture"
        )

        self.assertIn(
            "ReAct follow-up research iteration 2",
            queries
        )

        self.assertIn(
            "ReAct follow-up research iteration 3",
            queries
        )

    # ------------------------------------------------------
    # TEST 8: Final report validation
    # ------------------------------------------------------

    def test_08_final_report_validation(self):

        state, history = self.run_controlled_workflow(
            sufficient_after=2
        )

        report = state["final_report"]

        validation = validate_citations(
            report,
            state["evidence"]
        )

        self.assertTrue(
            validation["is_valid"]
        )

        self.assertEqual(
            state["citations"],
            ["S1", "S2"]
        )

        self.assertIn(
            "## Research Metadata",
            report
        )

        self.assertIn(
            "## References",
            report
        )

        self.assertIn(
            "evidence_sufficient",
            report
        )

        self.assertIn(
            "2 / 3",
            report
        )

    # ------------------------------------------------------
    # TEST 9: Single iteration budget
    # ------------------------------------------------------

    def test_09_single_iteration_budget(self):

        state, history = self.run_controlled_workflow(
            sufficient_after=None,
            max_iterations=1
        )

        self.assertEqual(
            state["iteration"],
            1
        )

        self.assertEqual(
            state["stop_reason"],
            "max_iterations_reached"
        )

        self.assertNotIn(
            "refiner",
            history
        )

    # ------------------------------------------------------
    # TEST 10: Sufficient evidence at final iteration
    # ------------------------------------------------------

    def test_10_sufficient_at_final_iteration(self):

        state, history = self.run_controlled_workflow(
            sufficient_after=3,
            max_iterations=3
        )

        self.assertEqual(
            state["iteration"],
            3
        )

        self.assertEqual(
            state["stop_reason"],
            "evidence_sufficient"
        )

        self.assertEqual(
            state["status"],
            "completed"
        )

    # ------------------------------------------------------
    # TEST 11: Writer executes only once
    # ------------------------------------------------------

    def test_11_single_writer_execution(self):

        state, history = self.run_controlled_workflow(
            sufficient_after=3
        )

        self.assertEqual(
            history.count("writer"),
            1
        )

        self.assertEqual(
            history.count("record_stop_reason"),
            1
        )

        self.assertEqual(
            history[-2:],
            ["record_stop_reason", "writer"]
        )

    # ------------------------------------------------------
    # TEST 12: Independent workflow executions
    # ------------------------------------------------------

    def test_12_independent_executions(self):

        first, _ = self.run_controlled_workflow(
            sufficient_after=3
        )

        second, _ = self.run_controlled_workflow(
            sufficient_after=1
        )

        self.assertEqual(
            first["iteration"],
            3
        )

        self.assertEqual(
            second["iteration"],
            1
        )

        self.assertEqual(
            len(first["evidence"]),
            3
        )

        self.assertEqual(
            len(second["evidence"]),
            1
        )

        self.assertEqual(
            second["evidence"][0]["source_id"],
            "S1"
        )

        self.assertEqual(
            first["errors"],
            []
        )

        self.assertEqual(
            second["errors"],
            []
        )


# ==========================================================
# EXECUTE TEST SUITE
# ==========================================================

if __name__ == "__main__":

    print("=" * 60)

    print("AUTONOMOUS AI RESEARCH AGENT")

    print("Stage 6.5.6: Workflow Integration Testing")

    print("=" * 60)

    suite = unittest.defaultTestLoader.loadTestsFromTestCase(
        WorkflowIntegrationTests
    )

    runner = unittest.TextTestRunner(
        verbosity=2
    )

    result = runner.run(suite)

    total = result.testsRun

    failed = (
        len(result.failures)
        + len(result.errors)
    )

    passed = total - failed

    success_rate = (
        passed / total * 100
        if total
        else 0
    )

    print("\n" + "=" * 60)

    print("WORKFLOW INTEGRATION TEST SUMMARY")

    print("=" * 60)

    print(f"Total tests: {total}")

    print(f"Passed: {passed}")

    print(f"Failed: {failed}")

    print(f"Success rate: {success_rate:.2f}%")

    if result.wasSuccessful():

        print("\nAll workflow integration tests passed!")

    else:

        print("\nSome workflow integration tests failed.")

    raise SystemExit(
        0 if result.wasSuccessful() else 1
    )
