
from collections import Counter

from workflow.state import create_initial_state

from agents.planner import planner_agent
from agents.researcher import researcher_agent


def main():

    print("=" * 60)
    print("AUTONOMOUS AI RESEARCH AGENT")
    print("Stage 5.4: Researcher Agent Testing")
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

    # Initialize state

    state = create_initial_state(
        question=question,
        research_mode=research_mode,
        max_iterations=3
    )

    # Step 1: Planner Agent

    planner_updates = planner_agent(state)
    state.update(planner_updates)

    print("\nGENERATED RESEARCH PLAN")

    for task in state["research_plan"]:

        print(
            f"{task['task_id']}: "
            f"{task['question']}"
        )

    # Step 2: Researcher Agent

    researcher_updates = researcher_agent(state)
    state.update(researcher_updates)

    # Display evidence

    print("\n" + "=" * 60)
    print("COLLECTED RESEARCH EVIDENCE")
    print("=" * 60)

    for item in state["evidence"]:

        print(f"\nSource ID: {item['source_id']}")
        print(f"Task ID: {item['task_id']}")
        print(f"Source Type: {item['source_type']}")
        print(f"Title: {item['title']}")
        print(f"Source: {item['source']}")

        if item["page"] is not None:
            print(f"Page: {item['page']}")

        if item["url"]:
            print(f"URL: {item['url']}")

        print("\nContent:")
        print(item["content"][:300])

        print("-" * 60)

    # Research summary

    counts = Counter(
        item["source_type"]
        for item in state["evidence"]
    )

    print("\n" + "=" * 60)
    print("RESEARCH SUMMARY")
    print("=" * 60)

    print(f"Research mode: {state['research_mode']}")
    print(f"Tasks: {len(state['research_plan'])}")
    print(f"Document evidence: {counts['document']}")
    print(f"Web evidence: {counts['web']}")
    print(f"Total evidence: {len(state['evidence'])}")
    print(f"Iteration: {state['iteration']}")
    print(f"Status: {state['status']}")
    print(f"Errors: {len(state['errors'])}")

    for error in state["errors"]:
        print(f"ERROR: {error}")

    # Validate results

    assert state["status"] == "researched"
    assert state["iteration"] == 1
    assert len(state["evidence"]) > 0

    source_ids = [
        item["source_id"]
        for item in state["evidence"]
    ]

    assert len(source_ids) == len(set(source_ids))

    for item in state["evidence"]:

        assert item["content"].strip()

        assert item["source_type"] in (
            "document", "web"
        )

    if research_mode == "document":
        assert counts["web"] == 0
        assert counts["document"] > 0

    elif research_mode == "web":
        assert counts["document"] == 0
        assert counts["web"] > 0

    elif research_mode == "hybrid":
        assert counts["document"] > 0
        assert counts["web"] > 0

    assert not state["errors"], (
        "One or more research searches failed."
    )

    print("\nResearcher validation: PASSED")
    print("\nResearcher Agent testing completed!")


if __name__ == "__main__":
    main()
