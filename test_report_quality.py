
import unittest

from unittest.mock import patch, MagicMock

from workflow.state import create_initial_state

from agents.writer import (
    WriterOutput,
    writer_agent,
    generate_limitation_notice
)

from generation.report_generator import (
    extract_citations,
    detect_malformed_citations,
    validate_citations,
    validate_report_structure,
    validate_generated_report,
    generate_references,
    build_final_report
)


def create_test_evidence():
    """Create controlled evidence for offline testing."""

    return [
        {
            "source_id": "S1",
            "task_id": "T1",
            "source_type": "document",
            "title": "ReAct Research Paper",
            "content": (
                "ReAct combines reasoning "
                "and acting."
            ),
            "source": "react.pdf",
            "url": None,
            "page": 2,
            "chunk_id": 10
        },
        {
            "source_id": "S2",
            "task_id": "T2",
            "source_type": "web",
            "title": "Reflexion Research Paper",
            "content": (
                "Reflexion uses verbal feedback "
                "to improve future attempts."
            ),
            "source": "https://arxiv.org/abs/2303.11366",
            "url": "https://arxiv.org/abs/2303.11366",
            "page": None,
            "chunk_id": None
        }
    ]


def create_test_state():
    """Create a controlled research state."""

    state = create_initial_state(
        question="Compare ReAct and Reflexion",
        research_mode="hybrid",
        max_iterations=3
    )

    state["evidence"] = create_test_evidence()

    state["iteration"] = 1

    state["evaluation_score"] = 0.90

    state["is_sufficient"] = True

    state["stop_reason"] = "evidence_sufficient"

    state["useful_source_ids"] = ["S1", "S2"]

    state["status"] = "evaluated"

    return state


class ReportQualityTests(unittest.TestCase):

    def setUp(self):

        self.evidence = create_test_evidence()

        self.valid_report = (
            "# ReAct and Reflexion\n\n"
            "## Executive Summary\n\n"
            "ReAct combines reasoning and acting [S1].\n\n"
            "Reflexion uses verbal feedback [S2].\n\n"
            "## Conclusion\n\n"
            "Both frameworks use different "
            "agentic strategies [S1, S2]."
        )

    def test_01_valid_report(self):

        result = validate_generated_report(
            self.valid_report,
            self.evidence
        )

        self.assertTrue(result["is_valid"])

        self.assertEqual(
            result["citations"],
            ["S1", "S2"]
        )

    def test_02_grouped_citations(self):

        citations = extract_citations(
            "Research [S1, S2]. "
            "Additional evidence [S2]."
        )

        self.assertEqual(
            citations,
            ["S1", "S2"]
        )

    def test_03_invalid_source_id(self):

        report = (
            "# Research Report\n\n"
            "Unsupported claim [S999]."
        )

        result = validate_citations(
            report,
            self.evidence
        )

        self.assertFalse(result["is_valid"])

        self.assertEqual(
            result["invalid_citations"],
            ["S999"]
        )

    def test_04_malformed_citations(self):

        report = (
            "Invalid formats "
            "[S1; S2], [S1-S2], [s1]."
        )

        malformed = detect_malformed_citations(
            report
        )

        self.assertEqual(
            malformed,
            ["[S1; S2]", "[S1-S2]", "[s1]"]
        )

    def test_05_missing_inline_citations(self):

        report = (
            "# Research Report\n\n"
            "Research without citations."
        )

        result = validate_generated_report(
            report,
            self.evidence
        )

        self.assertFalse(result["is_valid"])

    def test_06_references_not_inline_citations(self):

        report = (
            "# Research Report\n\n"
            "No inline citations.\n\n"
            "---\n\n"
            "## References\n"
            "- [S1] Research paper"
        )

        result = validate_citations(
            report,
            self.evidence
        )

        self.assertFalse(result["is_valid"])

        self.assertEqual(
            result["citations"],
            []
        )

    def test_07_missing_main_title(self):

        report = (
            "## Executive Summary\n\n"
            "Research findings [S1]."
        )

        result = validate_report_structure(
            report
        )

        self.assertFalse(result["is_valid"])

    def test_08_multiple_main_titles(self):

        report = (
            "# First Title\n\n"
            "# Second Title\n\n"
            "Research findings [S1]."
        )

        result = validate_report_structure(
            report
        )

        self.assertFalse(result["is_valid"])

        self.assertEqual(
            result["main_title_count"],
            2
        )

    def test_09_redundant_title_section(self):

        report = (
            "# Research Report\n\n"
            "## Research Title\n\n"
            "Research findings [S1]."
        )

        result = validate_report_structure(
            report
        )

        self.assertFalse(result["is_valid"])

    def test_10_reserved_sections(self):

        for heading in (
            "References",
            "Research Metadata"
        ):

            with self.subTest(heading=heading):

                report = (
                    self.valid_report
                    + f"\n\n## {heading}\n"
                    + "Model-generated section."
                )

                result = validate_generated_report(
                    report,
                    self.evidence
                )

                self.assertFalse(
                    result["is_valid"]
                )

    def test_11_reference_deduplication(self):

        references = generate_references(
            ["S1", "S1", "S2"],
            self.evidence
        )

        self.assertEqual(
            references.count("- [S1]"),
            1
        )

        self.assertEqual(
            references.count("- [S2]"),
            1
        )

    def test_12_invalid_reference_rejection(self):

        with self.assertRaises(ValueError):

            generate_references(
                ["S999"],
                self.evidence
            )

    def test_13_reference_metadata(self):

        references = generate_references(
            ["S1", "S2"],
            self.evidence
        )

        self.assertIn(
            "Page 2",
            references
        )

        self.assertIn(
            "Chunk 10",
            references
        )

        self.assertIn(
            "https://arxiv.org/abs/2303.11366",
            references
        )

    def test_14_reference_mismatch(self):

        with self.assertRaises(ValueError):

            build_final_report(
                self.valid_report,
                ["S1"],
                self.evidence
            )

    def test_15_final_report_assembly(self):

        report = build_final_report(
            self.valid_report,
            ["S1", "S2"],
            self.evidence
        )

        self.assertEqual(
            report.count("## References"),
            1
        )

        self.assertTrue(
            validate_citations(
                report,
                self.evidence
            )["is_valid"]
        )

    def test_16_empty_report(self):

        result = validate_generated_report(
            "",
            self.evidence
        )

        self.assertFalse(result["is_valid"])

    def test_17_writer_metadata_integration(self):

        state = create_test_state()

        with patch(
            "agents.writer.get_llm"
        ) as mock_get_llm:

            mock_llm = MagicMock()

            mock_get_llm.return_value = mock_llm

            mock_llm.with_structured_output.return_value.invoke.return_value = (
                WriterOutput(
                    report=self.valid_report
                )
            )

            result = writer_agent(state)

        report = result["final_report"]

        self.assertEqual(
            result["status"],
            "completed"
        )

        self.assertIn(
            "## Research Metadata",
            report
        )

        self.assertIn(
            "evidence_sufficient",
            report
        )

        self.assertIn(
            "1 / 3",
            report
        )

        self.assertIn(
            "0.900",
            report
        )

        self.assertIn(
            "## References",
            report
        )

        self.assertEqual(
            result["citations"],
            ["S1", "S2"]
        )

    def test_18_writer_rejects_invalid_structure(self):

        state = create_test_state()

        with patch(
            "agents.writer.get_llm"
        ) as mock_get_llm:

            mock_llm = MagicMock()

            mock_get_llm.return_value = mock_llm

            mock_llm.with_structured_output.return_value.invoke.return_value = (
                WriterOutput(
                    report=(
                        "# First Title\n\n"
                        "# Second Title\n\n"
                        "Research findings [S1]."
                    )
                )
            )

            with self.assertRaises(ValueError):

                writer_agent(state)

    def test_19_iteration_limit_notice(self):

        state = create_test_state()

        state["is_sufficient"] = False

        state["iteration"] = 3

        state["stop_reason"] = (
            "max_iterations_reached"
        )

        notice = generate_limitation_notice(
            state
        )

        self.assertIn(
            "Research limitation",
            notice
        )

        self.assertIn(
            "maximum research iteration",
            notice
        )

        self.assertIn(
            "preliminary",
            notice
        )

    def test_20_refinement_stalled_notice(self):

        state = create_test_state()

        state["is_sufficient"] = False

        state["stop_reason"] = (
            "refinement_stalled"
        )

        notice = generate_limitation_notice(
            state
        )

        self.assertIn(
            "no new unique",
            notice
        )

        self.assertIn(
            "preliminary",
            notice
        )

    def test_21_research_error_warning(self):

        state = create_test_state()

        state["errors"] = [
            "T1 web search failed: TimeoutError"
        ]

        notice = generate_limitation_notice(
            state
        )

        self.assertIn(
            "Research warning",
            notice
        )

    def test_22_unavailable_report(self):

        state = create_test_state()

        state["evidence"] = []

        state["useful_source_ids"] = []

        state["is_sufficient"] = False

        state["iteration"] = 3

        state["stop_reason"] = (
            "max_iterations_reached"
        )

        with patch(
            "agents.writer.get_llm"
        ) as mock_get_llm:

            result = writer_agent(state)

            mock_get_llm.assert_not_called()

        self.assertEqual(
            result["status"],
            "report_unavailable"
        )

        self.assertEqual(
            result["citations"],
            []
        )

        self.assertIn(
            "## Research Metadata",
            result["final_report"]
        )

        self.assertNotIn(
            "## References",
            result["final_report"]
        )


if __name__ == "__main__":

    print("=" * 60)

    print("AUTONOMOUS AI RESEARCH AGENT")

    print("Stage 6.5.5.3: Report Quality Testing")

    print("=" * 60)

    suite = unittest.defaultTestLoader.loadTestsFromTestCase(
        ReportQualityTests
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

    print("\n" + "=" * 60)

    print("REPORT QUALITY TEST SUMMARY")

    print("=" * 60)

    print(f"Total tests: {total}")

    print(f"Passed: {passed}")

    print(f"Failed: {failed}")

    success_rate = (
        passed / total * 100
        if total
        else 0
    )

    print(f"Success rate: {success_rate:.2f}%")

    if result.wasSuccessful():

        print("\nAll report quality tests passed!")

    else:

        print("\nSome report quality tests failed.")

    raise SystemExit(
        0 if result.wasSuccessful() else 1
    )
