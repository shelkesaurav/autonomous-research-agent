
import json
import time

from pathlib import Path
from unittest.mock import patch, MagicMock

from workflow.state import create_initial_state
from workflow.graph import run_research

from agents.evaluator import evaluator_agent
from agents.writer import writer_agent, WriterOutput

from generation.report_generator import (
    extract_citations,
    validate_citations
)


# Store test results

test_results = []


def run_test(name, test_function):
    """Execute an individual test and record its result."""

    print("\n" + "-" * 60)
    print(f"TEST: {name}")
    print("-" * 60)

    start_time = time.perf_counter()

    try:

        test_function()

        status = "PASSED"
        error = None

        print(f"[PASSED] {name}")

    except Exception as exc:

        status = "FAILED"
        error = str(exc) or type(exc).__name__

        print(f"[FAILED] {name}")
        print(f"Error: {error}")

    duration = round(
        time.perf_counter() - start_time,
        2
    )

    test_results.append({
        "test": name,
        "status": status,
        "duration_seconds": duration,
        "error": error
    })


# ==========================================
# LIVE INTEGRATION TESTS
# ==========================================

def test_research_mode(question, mode):
    """Execute the complete graph in a selected mode."""

    state = run_research(
        question=question,
        research_mode=mode,
        max_iterations=3
    )

    assert state["question"] == question
    assert state["research_mode"] == mode

    assert state["research_plan"]
    assert state["evidence"]
    assert state["final_report"].strip()
    assert state["citations"]

    assert state["iteration"] == 1

    assert state["status"] in (
        "completed",
        "completed_with_limitations"
    )

    assert not state["errors"], state["errors"]

    assert 0 <= state["evaluation_score"] <= 1

    source_types = {
        item["source_type"]
        for item in state["evidence"]
    }

    if mode == "document":

        assert source_types == {"document"}

    elif mode == "web":

        assert source_types == {"web"}

    elif mode == "hybrid":

        assert source_types == {
            "document",
            "web"
        }

    # Check unique source IDs

    source_ids = [
        item["source_id"]
        for item in state["evidence"]
    ]

    assert len(source_ids) == len(set(source_ids))

    # Validate report citations

    validation = validate_citations(
        state["final_report"],
        state["evidence"]
    )

    assert validation["is_valid"]

    assert (
        validation["citations"]
        == state["citations"]
    )

    # Save report

    output_dir = Path("outputs") / "testing"

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    report_path = (
        output_dir / f"{mode}_research_report.md"
    )

    report_path.write_text(
        state["final_report"],
        encoding="utf-8"
    )

    print(f"Research mode: {mode}")
    print(f"Tasks: {len(state['research_plan'])}")
    print(f"Evidence: {len(state['evidence'])}")
    print(f"Source types: {sorted(source_types)}")

    print(
        f"Evaluation score: "
        f"{state['evaluation_score']:.3f}"
    )

    print(
        f"Evidence sufficient: "
        f"{state['is_sufficient']}"
    )

    print(f"Citations: {len(state['citations'])}")
    print(f"Status: {state['status']}")
    print(f"Report saved: {report_path}")


# ==========================================
# OFFLINE UNIT TESTS
# ==========================================

def expect_value_error(function):
    """Verify that invalid input raises ValueError."""

    try:

        function()

    except ValueError:

        return

    raise AssertionError(
        "Expected ValueError was not raised."
    )


def test_empty_question():

    expect_value_error(
        lambda: create_initial_state(
            question="   "
        )
    )


def test_invalid_mode():

    expect_value_error(
        lambda: create_initial_state(
            question="What is RAG?",
            research_mode="invalid"
        )
    )


def test_invalid_iterations():

    expect_value_error(
        lambda: create_initial_state(
            question="What is RAG?",
            max_iterations=0
        )
    )


def test_empty_evidence():

    state = create_initial_state(
        question="What is Agentic AI?"
    )

    # Evaluator should not call Gemini

    with patch("agents.evaluator.get_llm") as mock_llm:

        evaluation = evaluator_agent(state)

        mock_llm.assert_not_called()

    assert evaluation["evaluation_score"] == 0.0

    assert evaluation["is_sufficient"] is False

    assert evaluation["missing_information"]

    state.update(evaluation)

    # Writer should not call Gemini

    with patch("agents.writer.get_llm") as mock_llm:

        result = writer_agent(state)

        mock_llm.assert_not_called()

    assert result["status"] == "report_unavailable"

    assert result["citations"] == []

    assert result["final_report"].strip()


def create_sample_evidence():
    """Create controlled evidence for offline testing."""

    return [{
        "source_id": "S1",
        "task_id": "T1",
        "source_type": "document",
        "title": "Sample Research Paper",
        "content": (
            "ReAct combines reasoning and acting "
            "in language model agents."
        ),
        "source": "sample.pdf",
        "url": None,
        "page": 1,
        "chunk_id": 0
    }]


def test_invalid_citations():

    evidence = create_sample_evidence()

    result = validate_citations(
        "Unsupported claim [S999].",
        evidence
    )

    assert result["is_valid"] is False

    assert result["invalid_citations"] == ["S999"]

    # Mixed valid and invalid citations

    result = validate_citations(
        "Claim [S1, S999].",
        evidence
    )

    assert result["is_valid"] is False

    # Missing citations

    result = validate_citations(
        "Claim without citations.",
        evidence
    )

    assert result["is_valid"] is False


def test_grouped_citations():

    citations = extract_citations(
        "Claim [S1, S2]. Another claim [S1, S3]."
    )

    assert citations == ["S1", "S2", "S3"]


def test_insufficient_evidence():

    state = create_initial_state(
        question="Compare ReAct and Reflexion"
    )

    state["evidence"] = create_sample_evidence()

    state["evaluation_score"] = 0.40

    state["is_sufficient"] = False

    state["missing_information"] = [
        "Information about Reflexion"
    ]

    state["feedback"] = (
        "The evidence covers only ReAct."
    )

    # Mock Gemini to avoid a real API call

    mock_model = MagicMock()

    mock_model.with_structured_output.return_value \
        .invoke.return_value = WriterOutput(
            report=(
                "# Preliminary Report\n\n"
                "ReAct combines reasoning and acting [S1].\n\n"
                "Insufficient evidence about Reflexion."
            )
        )

    with patch(
        "agents.writer.get_llm",
        return_value=mock_model
    ):

        result = writer_agent(state)

    assert (
        result["status"]
        == "completed_with_limitations"
    )

    assert "Research limitation" in result["final_report"]

    assert result["citations"] == ["S1"]

    assert "## References" in result["final_report"]


# ==========================================
# TEST SUMMARY
# ==========================================

def display_summary():

    passed = sum(
        result["status"] == "PASSED"
        for result in test_results
    )

    failed = sum(
        result["status"] == "FAILED"
        for result in test_results
    )

    total = len(test_results)

    duration = sum(
        result["duration_seconds"]
        for result in test_results
    )

    print("\n" + "=" * 60)
    print("MULTI-AGENT TEST SUMMARY")
    print("=" * 60)

    for result in test_results:

        print(
            f"{result['status']:7} | "
            f"{result['test']} | "
            f"{result['duration_seconds']} sec"
        )

    print("-" * 60)

    print(f"Total tests: {total}")
    print(f"Passed: {passed}")
    print(f"Failed: {failed}")
    print(f"Success rate: {(passed / total) * 100:.2f}%")
    print(f"Total execution time: {duration:.2f} seconds")

    output_dir = Path("outputs") / "testing"

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    summary_path = output_dir / "test_results.json"

    summary_path.write_text(
        json.dumps(
            test_results,
            indent=2,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

    print(f"\nTest results saved: {summary_path}")

    if failed:

        print("\nSome tests failed. Review the errors.")

    else:

        print("\nAll selected tests passed!")

    return failed


# ==========================================
# MAIN EXECUTION
# ==========================================

def main():

    print("=" * 60)
    print("AUTONOMOUS AI RESEARCH AGENT")
    print("Stage 5.8: Complete Multi-Agent Testing")
    print("=" * 60)

    print("\n1. Offline tests only")
    print("2. Live integration tests only")
    print("3. Run all tests")

    choice = input(
        "\nSelect testing mode [3]: "
    ).strip() or "3"

    if choice not in ("1", "2", "3"):

        raise ValueError("Invalid testing mode.")

    if choice in ("1", "3"):

        run_test(
            "Empty question",
            test_empty_question
        )

        run_test(
            "Invalid research mode",
            test_invalid_mode
        )

        run_test(
            "Invalid iteration limit",
            test_invalid_iterations
        )

        run_test(
            "Empty evidence handling",
            test_empty_evidence
        )

        run_test(
            "Invalid citation detection",
            test_invalid_citations
        )

        run_test(
            "Grouped citation extraction",
            test_grouped_citations
        )

        run_test(
            "Insufficient evidence handling",
            test_insufficient_evidence
        )

    if choice in ("2", "3"):

        run_test(
            "Document research",
            lambda: test_research_mode(
                "What is Retrieval Augmented Generation?",
                "document"
            )
        )

        run_test(
            "Web research",
            lambda: test_research_mode(
                "What is the LangGraph framework?",
                "web"
            )
        )

        run_test(
            "Hybrid research",
            lambda: test_research_mode(
                "Compare ReAct and Reflexion",
                "hybrid"
            )
        )

    failed = display_summary()

    if failed:

        raise SystemExit(1)


if __name__ == "__main__":
    main()
