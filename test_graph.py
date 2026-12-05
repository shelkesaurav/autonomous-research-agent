
from pathlib import Path

from workflow.graph import (
    build_research_graph,
    run_research
)

from generation.report_generator import (
    validate_citations
)

from generation.evidence_filter import (
    filter_evidence
)


def main():

    print("=" * 60)
    print("AUTONOMOUS AI RESEARCH AGENT")
    print("Stage 6.5.4: Iterative LangGraph Workflow Testing")
    print("=" * 60)

    # Build and inspect graph

    graph = build_research_graph()

    print("\n" + "=" * 60)
    print("WORKFLOW ARCHITECTURE")
    print("=" * 60)

    mermaid_graph = (
        graph.get_graph().draw_mermaid()
    )

    print(mermaid_graph)

    # Validate registered graph nodes

    expected_nodes = {
        "planner",
        "researcher",
        "evaluator",
        "refiner",
        "record_stop_reason",
        "writer"
    }

    registered_nodes = set(
        graph.get_graph().nodes
    )

    assert expected_nodes.issubset(
        registered_nodes
    )

    print("\nGraph node validation: PASSED")

    # Get user input

    question = input(
        "\nEnter your research question: "
    ).strip()

    research_mode = input(
        "Enter research mode "
        "(document/web/hybrid) [hybrid]: "
    ).strip().lower()

    if not research_mode:
        research_mode = "hybrid"

    # Configure maximum research iterations

    iteration_input = input(
        "Enter maximum research iterations [3]: "
    ).strip()

    max_iterations = (
        int(iteration_input)
        if iteration_input
        else 3
    )

    
    # Execute complete LangGraph workflow

    final_state = run_research(
        question=question,
        research_mode=research_mode,
        max_iterations=max_iterations
    )

    # Stage 6.6.4A: Graceful API failure handling

    if final_state["status"] == "api_failed":

        print("\n" + "=" * 60)
        print("RESEARCH FAILURE SUMMARY")
        print("=" * 60)

        failure = final_state["failure"]

        assert failure is not None

        assert final_state["stop_reason"] == "api_failure"

        assert final_state["final_report"] == ""

        assert final_state["citations"] == []

        print(f"Failed agent: {failure['agent']}")
        print(f"API status: {failure['status_code']}")
        print(f"Retryable: {failure['retryable']}")

        print(
            f"Evidence preserved: "
            f"{len(final_state['evidence'])}"
        )

        print("\nFailure state validation: PASSED")

        print(
            "Existing research report was not overwritten."
        )

        print(
            "Research stopped safely due to an API failure."
        )

        return


    # Display generated report

    print("\n" + "=" * 60)
    print("FINAL RESEARCH REPORT")
    print("=" * 60)

    print(final_state["final_report"])

    # Display research summary

    print("\n" + "=" * 60)
    print("LANGGRAPH RESEARCH SUMMARY")
    print("=" * 60)

    print(f"Question: {final_state['question']}")

    print(
        f"Research mode: "
        f"{final_state['research_mode']}"
    )

    print(
        f"Original research tasks: "
        f"{len(final_state['original_research_plan'])}"
    )

    print(
        f"Current research tasks: "
        f"{len(final_state['research_plan'])}"
    )

    print(
        f"Unique search queries: "
        f"{len(final_state['query_history'])}"
    )

    print(
        f"Total accumulated evidence: "
        f"{len(final_state['evidence'])}"
    )

    print(
        f"Useful sources: "
        f"{len(final_state['useful_source_ids'])}"
    )

    print(
        f"Weak sources: "
        f"{len(final_state['weak_source_ids'])}"
    )

    print(
        f"Evaluation score: "
        f"{final_state['evaluation_score']:.3f}"
    )

    print(
        f"Evidence sufficient: "
        f"{final_state['is_sufficient']}"
    )

    print(
        f"Cited sources: "
        f"{len(final_state['citations'])}"
    )

    print(
        f"Iterations completed: "
        f"{final_state['iteration']}"
    )

    print(
        f"Maximum iterations: "
        f"{final_state['max_iterations']}"
    )

    print(
        f"Stop reason: "
        f"{final_state['stop_reason']}"
    )

    print(
        f"Status: "
        f"{final_state['status']}"
    )

    print(
        f"Errors: "
        f"{len(final_state['errors'])}"
    )

    # Display query history

    print("\n" + "=" * 60)
    print("RESEARCH QUERY HISTORY")
    print("=" * 60)

    for index, query in enumerate(
        final_state["query_history"],
        start=1
    ):

        print(f"{index}. {query}")

    # Display missing information

    print("\n" + "=" * 60)
    print("REMAINING INFORMATION GAPS")
    print("=" * 60)

    if final_state["missing_information"]:

        for item in final_state["missing_information"]:

            print(f"- {item}")

    else:

        print("No remaining information gaps reported.")

    # Validate graph execution

    print("\n" + "=" * 60)
    print("WORKFLOW VALIDATION")
    print("=" * 60)

    assert final_state["question"] == question

    assert final_state["research_mode"] == research_mode

    assert final_state["max_iterations"] == max_iterations

    assert final_state["research_plan"]

    print("[PASSED] Basic state validation")

    # Validate original research plan

    assert final_state["original_research_plan"]

    original_task_ids = [
        task["task_id"]
        for task in final_state["original_research_plan"]
    ]

    assert original_task_ids == [
        f"T{index}"
        for index in range(
            1,
            len(original_task_ids) + 1
        )
    ]

    print("[PASSED] Original research plan validation")

    # Validate query history

    assert final_state["query_history"]

    normalized_queries = [
        " ".join(query.lower().strip().split())
        for query in final_state["query_history"]
    ]

    assert len(normalized_queries) == len(
        set(normalized_queries)
    )

    # Ensure original queries remain in history

    original_queries = {
        " ".join(
            task["search_query"].lower().strip().split()
        )
        for task in final_state["original_research_plan"]
    }

    assert original_queries.issubset(
        set(normalized_queries)
    )

    # Ensure current queries exist in history

    current_queries = {
        " ".join(
            task["search_query"].lower().strip().split()
        )
        for task in final_state["research_plan"]
    }

    assert current_queries.issubset(
        set(normalized_queries)
    )

    print("[PASSED] Query history validation")

    # Validate research iterations

    assert (
        1 <= final_state["iteration"]
        <= final_state["max_iterations"]
    )

    print("[PASSED] Research iteration validation")

    # Validate evaluation score

    assert (
        0.0 <= final_state["evaluation_score"] <= 1.0
    )

    print("[PASSED] Evaluation score validation")

    # Validate stopping reason

    stop_reason = final_state["stop_reason"]

    assert stop_reason in (
        "evidence_sufficient",
        "max_iterations_reached",
        "refinement_stalled"
    )

    if stop_reason == "evidence_sufficient":

        assert final_state["is_sufficient"]

    elif stop_reason == "max_iterations_reached":

        assert not final_state["is_sufficient"]

        assert (
            final_state["iteration"]
            == final_state["max_iterations"]
        )

    elif stop_reason == "refinement_stalled":

        assert not final_state["is_sufficient"]

        assert (
            final_state["iteration"]
            < final_state["max_iterations"]
        )

    print("[PASSED] Stopping reason validation")

    # Validate evidence uniqueness

    evidence_ids = [
        item["source_id"]
        for item in final_state["evidence"]
    ]

    assert len(evidence_ids) == len(
        set(evidence_ids)
    )

    print("[PASSED] Evidence ID uniqueness validation")

    # Validate research mode

    if research_mode == "document":

        assert all(
            item["source_type"] == "document"
            for item in final_state["evidence"]
        )

    elif research_mode == "web":

        assert all(
            item["source_type"] == "web"
            for item in final_state["evidence"]
        )

    else:

        assert all(
            item["source_type"] in ("document", "web")
            for item in final_state["evidence"]
        )

    print("[PASSED] Research mode validation")

    # Validate source classifications

    valid_ids = set(evidence_ids)

    useful_ids = set(
        final_state["useful_source_ids"]
    )

    weak_ids = set(
        final_state["weak_source_ids"]
    )

    assert useful_ids.issubset(valid_ids)

    assert weak_ids.issubset(valid_ids)

    assert not useful_ids.intersection(weak_ids)

    print("[PASSED] Source classification validation")

    # Filter evidence

    filtered_evidence = filter_evidence(
        final_state
    )

    retained_ids = {
        item["source_id"]
        for item in filtered_evidence
    }

    assert retained_ids == valid_ids - weak_ids

    print("[PASSED] Weak-source filtering validation")

    # Validate final report status

    status = final_state["status"]

    assert status in (
        "completed",
        "completed_with_limitations",
        "report_unavailable"
    )

    assert final_state["final_report"].strip()

    # Handle unavailable research reports

    if status == "report_unavailable":

        assert not filtered_evidence

        assert not final_state["citations"]

        assert not final_state["is_sufficient"]

        print(
            "[PASSED] Unavailable report handling"
        )

    else:

        assert filtered_evidence

        assert final_state["citations"]

        # Validate citations against filtered evidence

        validation = validate_citations(
            final_state["final_report"],
            filtered_evidence
        )

        assert validation["is_valid"]

        cited_ids = set(
            final_state["citations"]
        )

        assert cited_ids.issubset(retained_ids)

        assert not cited_ids.intersection(weak_ids)

        assert cited_ids == set(
            validation["citations"]
        )

        print("[PASSED] Citation validation")

        print("[PASSED] Weak-source citation protection")

        # Validate report status consistency

        if status == "completed":

            assert final_state["is_sufficient"]

        elif status == "completed_with_limitations":

            assert not final_state["is_sufficient"]

            assert "Research limitation" in (
                final_state["final_report"]
            )

    print("[PASSED] Final report validation")

    # Validate research errors

    assert not final_state["errors"], (
        f"Research errors detected: "
        f"{final_state['errors']}"
    )

    print("[PASSED] Research error validation")

    print("\n" + "=" * 60)
    print("LANGGRAPH WORKFLOW VALIDATION: PASSED")
    print("=" * 60)

    # Save output files

    output_dir = Path("outputs")

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    report_path = (
        output_dir / "langgraph_research_report.md"
    )

    report_path.write_text(
        final_state["final_report"],
        encoding="utf-8"
    )

    graph_path = (
        output_dir / "workflow_graph.mmd"
    )

    graph_path.write_text(
        mermaid_graph,
        encoding="utf-8"
    )

    print(
        f"\nReport saved to: "
        f"{report_path.resolve()}"
    )

    print(
        f"Graph saved to: "
        f"{graph_path.resolve()}"
    )

    print(
        "\nIterative LangGraph workflow testing completed!"
    )


if __name__ == "__main__":
    main()
