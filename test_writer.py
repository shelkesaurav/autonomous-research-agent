
from pathlib import Path

from workflow.state import create_initial_state

from agents.planner import planner_agent
from agents.researcher import researcher_agent
from agents.evaluator import evaluator_agent
from agents.writer import writer_agent

from generation.report_generator import (
    extract_citations,
    validate_citations
)


def test_citation_parser():

    assert extract_citations(
        "Example claim [S1]."
    ) == ["S1"]

    assert extract_citations(
        "Example claim [S1, S2]."
    ) == ["S1", "S2"]

    assert extract_citations(
        "Claim [S1]. Another claim [S1, S3]."
    ) == ["S1", "S3"]

    assert extract_citations(
        "No citations available."
    ) == []

    print("Citation parser validation: PASSED")


def main():

    print("=" * 60)
    print("AUTONOMOUS AI RESEARCH AGENT")
    print("Stage 5.6: Writer Agent Testing")
    print("=" * 60)

    # Test citation extraction

    test_citation_parser()

    question = input(
        "\nEnter your research question: "
    ).strip()

    research_mode = input(
        "Enter research mode "
        "(document/web/hybrid) [hybrid]: "
    ).strip().lower()

    if not research_mode:
        research_mode = "hybrid"

    state = create_initial_state(
        question=question,
        research_mode=research_mode,
        max_iterations=3
    )

    # Step 1: Planner

    state.update(
        planner_agent(state)
    )

    # Step 2: Researcher

    state.update(
        researcher_agent(state)
    )

    # Step 3: Evaluator

    state.update(
        evaluator_agent(state)
    )

    # Step 4: Writer

    state.update(
        writer_agent(state)
    )

    # Display final research report

    print("\n" + "=" * 60)
    print("FINAL RESEARCH REPORT")
    print("=" * 60)

    print(state["final_report"])

    # Display research summary

    print("\n" + "=" * 60)
    print("RESEARCH SUMMARY")
    print("=" * 60)

    print(f"Question: {state['question']}")
    print(f"Research mode: {state['research_mode']}")
    print(f"Research tasks: {len(state['research_plan'])}")
    print(f"Total evidence: {len(state['evidence'])}")

    print(
        f"Evaluation score: "
        f"{state['evaluation_score']:.3f}"
    )

    print(
        f"Evidence sufficient: "
        f"{state['is_sufficient']}"
    )

    print(f"Cited sources: {len(state['citations'])}")
    print(f"Iteration: {state['iteration']}")
    print(f"Status: {state['status']}")
    print(f"Errors: {len(state['errors'])}")

    # Validate final report

    assert state["status"] in (
        "completed",
        "completed_with_limitations"
    )

    assert state["final_report"].strip()

    assert state["citations"]

    validation = validate_citations(
        state["final_report"],
        state["evidence"]
    )

    assert validation["is_valid"]

    assert "## References" in state["final_report"]

    assert not state["errors"]

    print("\nWriter validation: PASSED")

    # Test invalid citations

    invalid_result = validate_citations(
        "Unsupported claim [S99999].",
        state["evidence"]
    )

    assert invalid_result["is_valid"] is False

    print("Invalid citation validation: PASSED")

    # Test missing evidence

    empty_state = create_initial_state(
        question="What is Agentic AI?"
    )

    empty_result = writer_agent(empty_state)

    assert empty_result["status"] == "report_unavailable"
    assert empty_result["citations"] == []

    print("Empty evidence validation: PASSED")

    # Save final report

    output_dir = Path("outputs")

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    report_path = output_dir / "research_report.md"

    report_path.write_text(
        state["final_report"],
        encoding="utf-8"
    )

    print(f"\nReport saved to: {report_path.resolve()}")

    print("\nWriter Agent testing completed!")


if __name__ == "__main__":
    main()
