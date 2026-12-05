
from copy import deepcopy

from unittest.mock import patch, MagicMock

from workflow.state import create_initial_state

from agents.refiner import (
    refiner_agent,
    RefinedPlan,
    RefinedTask,
    normalize_query
)


def create_test_state():

    state = create_initial_state(
        question="Compare ReAct and Reflexion",
        research_mode="hybrid",
        max_iterations=3
    )

    state["research_plan"] = [

        {
            "task_id": "T1",
            "question": "What is ReAct?",
            "search_query": "ReAct framework architecture"
        },

        {
            "task_id": "T2",
            "question": "What is Reflexion?",
            "search_query": "Reflexion framework architecture"
        }
    ]

    state["evidence"] = [

        {
            "source_id": "S1",
            "task_id": "T1",
            "source_type": "document",
            "title": "ReAct Research Paper",
            "content": "ReAct combines reasoning and acting.",
            "source": "page 1.pdf",
            "url": None,
            "page": 2,
            "chunk_id": 10
        }
    ]

    state["iteration"] = 1

    state["evaluation_score"] = 0.55

    state["is_sufficient"] = False

    state["feedback"] = (
        "Evidence explains ReAct but does not "
        "adequately explain Reflexion or comparative "
        "performance."
    )

    state["missing_information"] = [

        "Reflexion verbal reinforcement learning",

        "Performance comparison between ReAct and Reflexion"
    ]

    state["status"] = "evaluated"

    return state


def mock_refinement(tasks):

    mock_model = MagicMock()

    mock_model.with_structured_output.return_value \
        .invoke.return_value = RefinedPlan(
            tasks=tasks
        )

    return mock_model


def test_successful_refinement():

    state = create_test_state()

    original_state = deepcopy(state)

    mock_model = mock_refinement([

        RefinedTask(
            question="How does Reflexion learn from feedback?",
            search_query=(
                "Reflexion verbal reinforcement learning "
                "episodic memory"
            )
        ),

        RefinedTask(
            question="How do ReAct and Reflexion compare?",
            search_query=(
                "ReAct Reflexion comparative benchmark results"
            )
        )
    ])

    with patch(
        "agents.refiner.get_llm",
        return_value=mock_model
    ):

        result = refiner_agent(state)

    assert state == original_state

    state.update(result)

    assert state["status"] == "refined"

    assert len(state["research_plan"]) == 2

    assert len(state["query_history"]) == 4

    assert state["iteration"] == 1

    assert state["evidence"] == original_state["evidence"]

    assert (
        state["original_research_plan"]
        == original_state["research_plan"]
    )

    assert (
        state["research_plan"][0]["task_id"]
        == "R2_T1"
    )

    assert (
        state["research_plan"][1]["task_id"]
        == "R2_T2"
    )

    print("\n[PASSED] Successful refinement")


def test_duplicate_queries():

    state = create_test_state()

    mock_model = mock_refinement([

        RefinedTask(
            question="What is ReAct?",
            search_query="  REACT framework architecture "
        ),

        RefinedTask(
            question="How does Reflexion use memory?",
            search_query="Reflexion episodic memory mechanism"
        ),

        RefinedTask(
            question="Explain Reflexion memory.",
            search_query="Reflexion  episodic memory mechanism"
        )
    ])

    with patch(
        "agents.refiner.get_llm",
        return_value=mock_model
    ):

        result = refiner_agent(state)

    assert result["status"] == "refined"

    assert len(result["research_plan"]) == 1

    assert len(result["query_history"]) == 3

    print("\n[PASSED] Duplicate query prevention")


def test_stalled_refinement():

    state = create_test_state()

    mock_model = mock_refinement([

        RefinedTask(
            question="What is ReAct?",
            search_query="ReAct framework architecture"
        )
    ])

    with patch(
        "agents.refiner.get_llm",
        return_value=mock_model
    ):

        result = refiner_agent(state)

    assert result["status"] == "refinement_stalled"

    assert "research_plan" not in result

    print("\n[PASSED] Stalled refinement handling")


def expect_value_error(state):

    with patch("agents.refiner.get_llm") as mock_llm:

        try:

            refiner_agent(state)

        except ValueError:

            mock_llm.assert_not_called()

            return

    raise AssertionError(
        "Expected ValueError was not raised."
    )


def test_sufficient_evidence():

    state = create_test_state()

    state["is_sufficient"] = True

    expect_value_error(state)

    print("\n[PASSED] Sufficient evidence protection")


def test_iteration_limit():

    state = create_test_state()

    state["iteration"] = state["max_iterations"]

    expect_value_error(state)

    print("\n[PASSED] Iteration limit protection")


def test_empty_research_plan():

    state = create_test_state()

    state["research_plan"] = []

    expect_value_error(state)

    print("\n[PASSED] Empty research plan protection")


def test_query_history():

    state = create_test_state()

    state["query_history"] = [

        "Reflexion memory and feedback"
    ]

    mock_model = mock_refinement([

        RefinedTask(
            question="Explain Reflexion memory",
            search_query="REFLEXION memory and feedback"
        ),

        RefinedTask(
            question="Compare performance",
            search_query="Reflexion ReAct benchmark comparison"
        )
    ])

    with patch(
        "agents.refiner.get_llm",
        return_value=mock_model
    ):

        result = refiner_agent(state)

    assert len(result["research_plan"]) == 1

    assert len(result["query_history"]) == 4

    print("\n[PASSED] Previous query history protection")


def test_live_refinement():

    print("\n" + "=" * 60)
    print("LIVE GEMINI REFINEMENT TEST")
    print("=" * 60)

    state = create_test_state()

    previous_evidence = deepcopy(
        state["evidence"]
    )

    result = refiner_agent(state)

    state.update(result)

    assert state["status"] == "refined"

    assert 1 <= len(state["research_plan"]) <= 3

    assert state["iteration"] == 1

    assert state["evidence"] == previous_evidence

    normalized_queries = [

        normalize_query(query)

        for query in state["query_history"]
    ]

    assert len(normalized_queries) == len(
        set(normalized_queries)
    )

    print("\nREFINEMENT SUMMARY")

    print(
        f"Original tasks: "
        f"{len(state['original_research_plan'])}"
    )

    print(
        f"Refined tasks: "
        f"{len(state['research_plan'])}"
    )

    print(
        f"Query history: "
        f"{len(state['query_history'])}"
    )

    print(f"Evidence: {len(state['evidence'])}")

    print(f"Iteration: {state['iteration']}")

    print(f"Status: {state['status']}")

    print("\nLive refinement validation: PASSED")


def main():

    print("=" * 60)
    print("AUTONOMOUS AI RESEARCH AGENT")
    print("Stage 6.2: Query Refinement Agent Testing")
    print("=" * 60)

    print("\n1. Offline tests only")
    print("2. Live Gemini test only")
    print("3. Run all tests")

    choice = input(
        "\nSelect testing mode [3]: "
    ).strip() or "3"

    if choice not in ("1", "2", "3"):

        raise ValueError("Invalid testing mode.")

    if choice in ("1", "3"):

        test_successful_refinement()

        test_duplicate_queries()

        test_stalled_refinement()

        test_sufficient_evidence()

        test_iteration_limit()

        test_empty_research_plan()

        test_query_history()

        print("\n" + "=" * 60)
        print("OFFLINE REFINEMENT TEST SUMMARY")
        print("=" * 60)

        print("Total tests: 7")
        print("Passed: 7")
        print("Failed: 0")
        print("Success rate: 100%")

    if choice in ("2", "3"):

        test_live_refinement()

    print("\nQuery Refinement Agent testing completed!")


if __name__ == "__main__":
    main()
