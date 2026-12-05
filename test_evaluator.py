
from workflow.state import create_initial_state

from agents.planner import planner_agent
from agents.researcher import researcher_agent

from agents.evaluator import (
    evaluator_agent,
    EVALUATION_THRESHOLD
)


def main():

    print("=" * 60)
    print("AUTONOMOUS AI RESEARCH AGENT")
    print("Stage 5.5: Evaluator Agent Testing")
    print("=" * 60)

    question = input(
        "\nEnter your research question: "
    ).strip()

    research_mode = input(
        "Enter research mode "
        "(document/web/hybrid) [hybrid]: "
    ).strip().lower()

    if not research_mode:
        research_mode = "hybrid"

    # Initialize research state

    state = create_initial_state(
        question=question,
        research_mode=research_mode,
        max_iterations=3
    )

    # Step 1: Planner Agent

    planner_updates = planner_agent(state)
    state.update(planner_updates)

    # Step 2: Researcher Agent

    researcher_updates = researcher_agent(state)
    state.update(researcher_updates)

    assert state["evidence"], (
        "Researcher did not collect evidence."
    )

    # Step 3: Evaluator Agent

    evaluator_updates = evaluator_agent(state)
    state.update(evaluator_updates)

    # Display final evaluation summary

    print("\n" + "=" * 60)
    print("FINAL EVALUATION SUMMARY")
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

    print(f"Iteration: {state['iteration']}")
    print(f"Status: {state['status']}")
    print(f"Errors: {len(state['errors'])}")

    print("\nEvaluator feedback:")
    print(state["feedback"])

    print("\nMissing information:")

    for item in state["missing_information"]:
        print(f"- {item}")

    if not state["missing_information"]:
        print("None")

    # Determine the next recommended action

    if state["is_sufficient"]:

        print("\nNEXT ACTION: Generate final report.")

    elif state["iteration"] < state["max_iterations"]:

        print("\nNEXT ACTION: Perform additional research.")

    else:

        print("\nNEXT ACTION: Research limit reached.")

    # Validate evaluation output

    assert state["status"] == "evaluated"

    assert 0 <= state["evaluation_score"] <= 1

    assert isinstance(
        state["is_sufficient"], bool
    )

    assert isinstance(
        state["missing_information"], list
    )

    assert state["feedback"].strip()

    if state["is_sufficient"]:

        assert (
            state["evaluation_score"]
            >= EVALUATION_THRESHOLD
        )

        assert not state["missing_information"]

    print("\nEvaluator validation: PASSED")

    # Test empty evidence handling

    empty_state = create_initial_state(
        question="What is Agentic AI?"
    )

    empty_result = evaluator_agent(empty_state)

    assert empty_result["evaluation_score"] == 0.0

    assert empty_result["is_sufficient"] is False

    assert empty_result["missing_information"]

    print("\nEmpty evidence validation: PASSED")

    print("\nEvaluator Agent testing completed!")


if __name__ == "__main__":
    main()
