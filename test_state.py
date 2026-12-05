
import json

from workflow.state import create_initial_state


def main():

    print("=" * 60)
    print("AUTONOMOUS AI RESEARCH AGENT")
    print("Stage 5.1: Shared State Testing")
    print("=" * 60)

    question = "Compare ReAct and Reflexion."

    state = create_initial_state(
        question=question,
        research_mode="hybrid",
        max_iterations=3
    )

    print("\nInitial Research State:\n")

    print(
        json.dumps(
            state,
            indent=4,
            ensure_ascii=False
        )
    )

    # Validate the initial state

    assert state["question"] == question
    assert state["research_mode"] == "hybrid"
    assert state["research_plan"] == []
    assert state["evidence"] == []
    assert state["evaluation_score"] == 0.0
    assert state["is_sufficient"] is False
    assert state["iteration"] == 0
    assert state["max_iterations"] == 3
    assert state["final_report"] == ""
    assert state["status"] == "initialized"

    print("\nInitial state validation: PASSED")

    # Test all research modes

    print("\nTesting research modes:")

    for mode in ["document", "web", "hybrid"]:

        test_state = create_initial_state(
            question="What is Agentic AI?",
            research_mode=mode
        )

        assert test_state["research_mode"] == mode

        print(f"{mode}: PASSED")

    # Test invalid inputs

    print("\nTesting input validation:")

    invalid_inputs = [
        {"question": ""},
        {
            "question": "Test question",
            "research_mode": "invalid"
        },
        {
            "question": "Test question",
            "max_iterations": 0
        }
    ]

    for inputs in invalid_inputs:

        try:
            create_initial_state(**inputs)

        except ValueError as error:
            print(f"PASSED: {error}")

        else:
            raise AssertionError(
                "Invalid input was accepted."
            )

    print("\nShared state testing completed!")


if __name__ == "__main__":
    main()
