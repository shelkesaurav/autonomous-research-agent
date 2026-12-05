
import json

from workflow.state import create_initial_state
from agents.planner import planner_agent


def main():

    print("=" * 60)
    print("AUTONOMOUS AI RESEARCH AGENT")
    print("Stage 5.2: Planner Agent Testing")
    print("=" * 60)

    question = input(
        "\nEnter your research question: "
    ).strip()

    state = create_initial_state(
        question=question,
        research_mode="hybrid",
        max_iterations=3
    )

    print("\nInitial status:", state["status"])

    # Execute planner agent

    updates = planner_agent(state)

    # Simulate LangGraph state updates

    state.update(updates)

    print("\n" + "=" * 60)
    print("GENERATED RESEARCH PLAN")
    print("=" * 60)

    for task in state["research_plan"]:

        print(f"\nTask ID: {task['task_id']}")
        print(f"Question: {task['question']}")
        print(f"Search Query: {task['search_query']}")

        print("-" * 60)

    print("\n" + "=" * 60)
    print("UPDATED RESEARCH STATE")
    print("=" * 60)

    print(
        json.dumps(
            state,
            indent=4,
            ensure_ascii=False
        )
    )

    # Validate planner output

    assert state["status"] == "planned"

    assert 1 <= len(state["research_plan"]) <= 5

    assert state["question"] == question

    assert state["evidence"] == []

    for index, task in enumerate(
        state["research_plan"], start=1
    ):

        assert task["task_id"] == f"T{index}"
        assert task["question"].strip()
        assert task["search_query"].strip()

    print("\nPlanner validation: PASSED")

    print("\nPlanner Agent testing completed!")


if __name__ == "__main__":
    main()
