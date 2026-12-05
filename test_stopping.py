
from copy import deepcopy

from workflow.state import create_initial_state

from workflow.routing import (
    route_after_refinement,
    determine_stop_reason,
    record_stop_reason
)


def create_test_state():

    state = create_initial_state(
        question="Compare ReAct and Reflexion",
        research_mode="hybrid",
        max_iterations=3
    )

    state.update({

        "iteration": 1,

        "evaluation_score": 0.65,

        "is_sufficient": False,

        "status": "refined",

        "research_plan": [
            {
                "task_id": "R2_T1",
                "question": "Compare benchmark results",
                "search_query": "ReAct Reflexion benchmarks"
            }
        ]
    })

    return state


# Test 1: Successful refinement

def test_successful_refinement():

    state = create_test_state()

    assert route_after_refinement(state) == "researcher"

    assert determine_stop_reason(state) == "not_stopped"


# Test 2: Stalled refinement

def test_stalled_refinement():

    state = create_test_state()

    state["status"] = "refinement_stalled"

    assert route_after_refinement(state) == "writer"

    assert (
        determine_stop_reason(state)
        == "refinement_stalled"
    )


# Test 3: Sufficient evidence

def test_sufficient_evidence():

    state = create_test_state()

    state["is_sufficient"] = True

    state["evaluation_score"] = 0.95

    assert route_after_refinement(state) == "writer"

    assert (
        determine_stop_reason(state)
        == "evidence_sufficient"
    )


# Test 4: Maximum iterations reached

def test_maximum_iterations():

    state = create_test_state()

    state["iteration"] = 3

    assert route_after_refinement(state) == "writer"

    assert (
        determine_stop_reason(state)
        == "max_iterations_reached"
    )


# Test 5: Sufficient evidence at final iteration

def test_sufficient_final_iteration():

    state = create_test_state()

    state["iteration"] = 3

    state["is_sufficient"] = True

    assert (
        determine_stop_reason(state)
        == "evidence_sufficient"
    )


# Test 6: Record stopping reason

def test_record_stop_reason():

    state = create_test_state()

    state["iteration"] = 3

    result = record_stop_reason(state)

    assert result == {
        "stop_reason": "max_iterations_reached"
    }

    state.update(result)

    assert (
        state["stop_reason"]
        == "max_iterations_reached"
    )


# Test 7: Prevent premature stopping

def test_premature_stopping():

    state = create_test_state()

    try:

        record_stop_reason(state)

    except ValueError as error:

        assert "Cannot finalize research" in str(error)

    else:

        raise AssertionError(
            "Premature stopping was not prevented."
        )


# Test 8: Invalid refinement status

def test_invalid_status():

    state = create_test_state()

    state["status"] = "unexpected_status"

    try:

        route_after_refinement(state)

    except ValueError as error:

        assert "Unexpected refinement status" in str(error)

    else:

        raise AssertionError(
            "Invalid status was not detected."
        )


# Test 9: Empty refined research plan

def test_empty_refined_plan():

    state = create_test_state()

    state["research_plan"] = []

    try:

        route_after_refinement(state)

    except ValueError as error:

        assert "without research tasks" in str(error)

    else:

        raise AssertionError(
            "Empty research plan was not detected."
        )


# Test 10: Input state preservation

def test_state_preservation():

    state = create_test_state()

    state["status"] = "refinement_stalled"

    original_state = deepcopy(state)

    route_after_refinement(state)

    determine_stop_reason(state)

    result = record_stop_reason(state)

    assert state == original_state

    assert result["stop_reason"] == "refinement_stalled"


def main():

    print("=" * 60)
    print("AUTONOMOUS AI RESEARCH AGENT")
    print("Stage 6.5.3: Stopping Conditions Testing")
    print("=" * 60)

    tests = [

        test_successful_refinement,

        test_stalled_refinement,

        test_sufficient_evidence,

        test_maximum_iterations,

        test_sufficient_final_iteration,

        test_record_stop_reason,

        test_premature_stopping,

        test_invalid_status,

        test_empty_refined_plan,

        test_state_preservation
    ]

    passed = 0

    failed = 0

    for test in tests:

        print("\n" + "-" * 60)

        print(f"TEST: {test.__name__}")

        print("-" * 60)

        try:

            test()

            passed += 1

            print(f"[PASSED] {test.__name__}")

        except Exception as error:

            failed += 1

            print(f"[FAILED] {test.__name__}")

            print(f"Error: {error}")

    total = len(tests)

    success_rate = (passed / total) * 100

    print("\n" + "=" * 60)
    print("STOPPING CONDITIONS TEST SUMMARY")
    print("=" * 60)

    print(f"Total tests: {total}")

    print(f"Passed: {passed}")

    print(f"Failed: {failed}")

    print(f"Success rate: {success_rate:.2f}%")

    if failed == 0:

        print("\nAll stopping condition tests passed!")

    else:

        raise SystemExit(1)


if __name__ == "__main__":

    main()

