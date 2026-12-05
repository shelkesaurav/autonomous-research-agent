
import json
import unittest

from copy import deepcopy
from unittest.mock import patch

from workflow.state import create_initial_state

from generation.evidence_filter import filter_evidence

from generation.report_generator import validate_citations

from agents.writer import (
    writer_agent,
    WriterOutput
)


# Create sample research state

def create_test_state():

    state = create_initial_state(
        question="Compare ReAct and Reflexion.",
        research_mode="document",
        max_iterations=3
    )

    contents = [
        "ReAct combines reasoning and acting.",
        "Reflexion uses verbal feedback.",
        "Chapter 3: Introduction",
        "Reflexion stores feedback in memory.",
        "Unsupported performance claims."
    ]

    evidence = []

    for index, content in enumerate(
        contents,
        start=1
    ):

        evidence.append({
            "source_id": f"S{index}",
            "task_id": "T1",
            "source_type": "document",
            "title": f"Sample Source {index}",
            "content": content,
            "source": "sample.pdf",
            "url": None,
            "page": index,
            "chunk_id": index
        })

    state.update({

        "research_plan": [{
            "task_id": "T1",
            "question": "Compare ReAct and Reflexion.",
            "search_query": "ReAct Reflexion comparison"
        }],

        "evidence": evidence,

        "useful_source_ids": [
            "S1", "S2", "S4"
        ],

        "weak_source_ids": [
            "S3", "S5"
        ],

        "evaluation_score": 0.90,

        "is_sufficient": True,

        "iteration": 1,

        "status": "evaluated"
    })

    return state


class EvidenceFilteringTests(unittest.TestCase):

    # TEST 1: Weak-source removal

    def test_01_weak_source_removal(self):

        state = create_test_state()

        filtered = filter_evidence(state)

        retained_ids = [
            item["source_id"]
            for item in filtered
        ]

        self.assertEqual(
            retained_ids,
            ["S1", "S2", "S4"]
        )

        print("Retained IDs:", retained_ids)


    # TEST 2: Original evidence preservation

    def test_02_original_evidence_preservation(self):

        state = create_test_state()

        original_state = deepcopy(state)

        filter_evidence(state)

        self.assertEqual(
            state,
            original_state
        )

        self.assertEqual(
            len(state["evidence"]),
            5
        )

        print("Original evidence preserved.")


    # TEST 3: No weak sources

    def test_03_no_weak_sources(self):

        state = create_test_state()

        state["weak_source_ids"] = []

        filtered = filter_evidence(state)

        self.assertEqual(
            len(filtered),
            5
        )

        print("All five sources retained.")


    # TEST 4: All sources are weak

    def test_04_all_sources_weak(self):

        state = create_test_state()

        state["useful_source_ids"] = []

        state["weak_source_ids"] = [
            "S1", "S2", "S3", "S4", "S5"
        ]

        state["is_sufficient"] = False

        filtered = filter_evidence(state)

        self.assertEqual(filtered, [])

        # Writer must not call Gemini

        with patch(
            "agents.writer.get_llm"
        ) as mock_llm:

            result = writer_agent(state)

            mock_llm.assert_not_called()

        self.assertEqual(
            result["status"],
            "report_unavailable"
        )

        self.assertEqual(
            result["citations"],
            []
        )

        print("No usable evidence handled correctly.")


    # TEST 5: Conflicting classifications

    def test_05_conflicting_classifications(self):

        state = create_test_state()

        state["useful_source_ids"].append("S3")

        filtered = filter_evidence(state)

        retained_ids = [
            item["source_id"]
            for item in filtered
        ]

        self.assertNotIn(
            "S3",
            retained_ids
        )

        self.assertEqual(
            retained_ids,
            ["S1", "S2", "S4"]
        )

        print("Weak classification takes priority.")


    # TEST 6: Invalid source IDs

    def test_06_invalid_source_ids(self):

        state = create_test_state()

        state["weak_source_ids"].append("S999")

        with self.assertRaisesRegex(
            ValueError,
            "Invalid evidence source IDs"
        ):

            filter_evidence(state)

        print("Invalid source ID rejected.")


    # TEST 7: Useful-source prioritization

    def test_07_useful_source_prioritization(self):

        state = create_test_state()

        state["useful_source_ids"] = ["S4"]

        state["weak_source_ids"] = [
            "S3", "S5"
        ]

        filtered = filter_evidence(state)

        retained_ids = [
            item["source_id"]
            for item in filtered
        ]

        self.assertEqual(
            retained_ids,
            ["S4", "S1", "S2"]
        )

        print("Prioritized evidence:", retained_ids)


    # TEST 8: Filtered citation validation

    def test_08_filtered_citation_validation(self):

        state = create_test_state()

        filtered = filter_evidence(state)

        valid_report = (
            "ReAct combines reasoning and acting [S1]. "
            "Reflexion uses verbal feedback [S2, S4]."
        )

        valid_result = validate_citations(
            valid_report,
            filtered
        )

        self.assertTrue(
            valid_result["is_valid"]
        )

        invalid_report = (
            "ReAct combines reasoning and acting [S1]. "
            "Additional claims [S3, S5]."
        )

        invalid_result = validate_citations(
            invalid_report,
            filtered
        )

        self.assertFalse(
            invalid_result["is_valid"]
        )

        self.assertEqual(
            set(invalid_result["invalid_citations"]),
            {"S3", "S5"}
        )

        print("Excluded citations rejected.")


    # TEST 9: Writer integration

    def test_09_writer_integration(self):

        state = create_test_state()

        original_state = deepcopy(state)

        mock_report = (
            "# ReAct and Reflexion\n\n"
            "ReAct combines reasoning and acting [S1].\n\n"
            "Reflexion uses verbal feedback [S2].\n\n"
            "Reflexion stores feedback in memory [S4]."
        )

        with patch(
            "agents.writer.get_llm"
        ) as mock_get_llm:

            mock_structured_llm = (
                mock_get_llm.return_value
                .with_structured_output.return_value
            )

            mock_structured_llm.invoke.return_value = (
                WriterOutput(report=mock_report)
            )

            result = writer_agent(state)

            # Inspect the actual input sent to Gemini

            messages = (
                mock_structured_llm.invoke
                .call_args.args[0]
            )

            writer_input = json.loads(
                messages[1].content
            )

            supplied_ids = [
                item["source_id"]
                for item in writer_input["evidence"]
            ]

            self.assertEqual(
                supplied_ids,
                ["S1", "S2", "S4"]
            )

            mock_structured_llm.invoke.assert_called_once()

        self.assertEqual(
            result["status"],
            "completed"
        )

        self.assertEqual(
            result["citations"],
            ["S1", "S2", "S4"]
        )

        self.assertNotIn(
            "[S3]",
            result["final_report"]
        )

        self.assertNotIn(
            "[S5]",
            result["final_report"]
        )

        self.assertIn(
            "## References",
            result["final_report"]
        )

        self.assertEqual(
            state,
            original_state
        )

        print("Writer received only retained evidence.")
        print("Writer citations:", result["citations"])


    # TEST 10: Writer rejects weak citations

    def test_10_writer_rejects_weak_citations(self):

        state = create_test_state()

        mock_report = (
            "# Invalid Research Report\n\n"
            "ReAct combines reasoning and acting [S1].\n\n"
            "Unsupported performance claims [S5]."
        )

        with patch(
            "agents.writer.get_llm"
        ) as mock_get_llm:

            mock_structured_llm = (
                mock_get_llm.return_value
                .with_structured_output.return_value
            )

            mock_structured_llm.invoke.return_value = (
                WriterOutput(report=mock_report)
            )

            with self.assertRaisesRegex(
                ValueError,
                "citation validation failed"
            ):

                writer_agent(state)

        print("Writer correctly rejected weak citation S5.")


# Test runner

def main():

    print("=" * 60)
    print("AUTONOMOUS AI RESEARCH AGENT")
    print("Stage 6.4: Evidence Filtering Testing")
    print("=" * 60)

    suite = (
        unittest.defaultTestLoader
        .loadTestsFromTestCase(
            EvidenceFilteringTests
        )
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

    passed = (
        total
        - failed
        - len(result.skipped)
    )

    success_rate = (
        passed / total * 100
        if total else 0
    )

    print("\n" + "=" * 60)
    print("EVIDENCE FILTERING TEST SUMMARY")
    print("=" * 60)

    print(f"Total tests: {total}")
    print(f"Passed: {passed}")
    print(f"Failed: {failed}")
    print(f"Success rate: {success_rate:.2f}%")

    if result.wasSuccessful():

        print("\nAll evidence filtering tests passed!")

    else:

        print("\nSome evidence filtering tests failed.")

        raise SystemExit(1)


if __name__ == "__main__":

    main()
