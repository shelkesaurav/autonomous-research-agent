
from workflow.state import create_initial_state

from workflow.routing import route_after_evaluation


def test_route(
    name,
    is_sufficient,
    iteration,
    max_iterations,
    expected_route
):

    print("\n" + "-" * 60)
    print(f"TEST: {name}")
    print("-" * 60)

    state = create_initial_state(
        question="Compare ReAct and Reflexion",
        research_mode="hybrid",
        max_iterations=max_iterations
    )

    state["is_sufficient"] = is_sufficient
    state["iteration"] = iteration
    state["status"] = "evaluated"

    route = route_after_evaluation(state)

    print(f"\nExpected route: {expected_route}")
    print(f"Actual route: {route}")

    assert route == expected_route, (
        f"Expected {expected_route}, got {route}"
    )

    print(f"[PASSED] {name}")


def main():

    print("=" * 60)
    print("AUTONOMOUS AI RESEARCH AGENT")
    print("Stage 6.1: Conditional Routing Testing")
    print("=" * 60)

    test_cases = [

        {
            "name": "Sufficient evidence",
            "is_sufficient": True,
            "iteration": 1,
            "max_iterations": 3,
            "expected_route": "writer"
        },

        {
            "name": "Insufficient evidence - first iteration",
            "is_sufficient": False,
            "iteration": 1,
            "max_iterations": 3,
            "expected_route": "refine"
        },

        {
            "name": "Insufficient evidence - second iteration",
            "is_sufficient": False,
            "iteration": 2,
            "max_iterations": 3,
            "expected_route": "refine"
        },

        {
            "name": "Maximum iterations reached",
            "is_sufficient": False,
            "iteration": 3,
            "max_iterations": 3,
            "expected_route": "writer"
        },

        {
            "name": "Sufficient evidence at final iteration",
            "is_sufficient": True,
            "iteration": 3,
            "max_iterations": 3,
            "expected_route": "writer"
        },

        {
            "name": "Iteration limit exceeded",
            "is_sufficient": False,
            "iteration": 4,
            "max_iterations": 3,
            "expected_route": "writer"
        },

        {
            "name": "Single iteration budget",
            "is_sufficient": False,
            "iteration": 1,
            "max_iterations": 1,
            "expected_route": "writer"
        }
    ]

    for test_case in test_cases:

        test_route(**test_case)

    print("\n" + "=" * 60)
    print("CONDITIONAL ROUTING TEST SUMMARY")
    print("=" * 60)

    print(f"Total tests: {len(test_cases)}")
    print(f"Passed: {len(test_cases)}")
    print("Failed: 0")
    print("Success rate: 100%")

    print("\nConditional routing testing completed!")


if __name__ == "__main__":
    main()
