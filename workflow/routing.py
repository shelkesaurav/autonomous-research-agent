
from typing import Literal

from workflow.state import (
    ResearchState,
    StopReason
)


ResearchRoute = Literal[
    "refine",
    "writer",
    "end"
]

RefinementRoute = Literal[
    "researcher",
    "writer",
    "end"
]

PlannerRoute = Literal[
    "researcher",
    "end"
]


def has_api_failure(
    state: ResearchState
) -> bool:
    """
    Check whether research has encountered
    a recorded API failure.
    """

    return (
        state.get("failure") is not None
        or state["status"] == "api_failed"
        or state["stop_reason"] == "api_failure"
    )


def route_after_planning(
    state: ResearchState
) -> PlannerRoute:
    """
    Continue to research only when planning
    has completed successfully.
    """

    if has_api_failure(state):

        print("[ROUTER] Planner API failure.")
        print("[ROUTER] Ending research safely.")

        return "end"

    if state["status"] != "planned":

        raise ValueError(
            f"Unexpected planner status: "
            f"{state['status']}"
        )

    if not state["research_plan"]:

        raise ValueError(
            "Planning completed without research tasks."
        )

    return "researcher"


def route_after_evaluation(
    state: ResearchState
) -> ResearchRoute:
    """
    Decide whether to refine queries,
    generate a report or stop after API failure.
    """

    print("\n[ROUTER] Evaluating next action...")

    # API failure must take priority.
    if has_api_failure(state):

        print("[ROUTER] API failure detected.")
        print("[ROUTER] Ending research safely.")

        return "end"

    print(
        f"Evidence sufficient: "
        f"{state['is_sufficient']}"
    )

    print(
        f"Current iteration: "
        f"{state['iteration']}"
    )

    print(
        f"Maximum iterations: "
        f"{state['max_iterations']}"
    )

    if state["is_sufficient"]:

        print(
            "[ROUTER] Evidence is sufficient. "
            "Proceeding to Writer Agent."
        )

        return "writer"

    if state["iteration"] >= state["max_iterations"]:

        print(
            "[ROUTER] Research iteration limit reached."
        )

        print(
            "[ROUTER] Generating report "
            "with research limitations."
        )

        return "writer"

    print("[ROUTER] Additional research required.")
    print("[ROUTER] Proceeding to query refinement.")

    return "refine"


def route_after_refinement(
    state: ResearchState
) -> RefinementRoute:
    """
    Decide whether to continue researching,
    generate a report or stop after API failure.
    """

    print("\n[ROUTER] Checking refinement results...")

    if has_api_failure(state):

        print("[ROUTER] Refiner API failure.")
        print("[ROUTER] Ending research safely.")

        return "end"

    status = state["status"]

    print(f"Refinement status: {status}")

    if status == "refinement_stalled":

        print(
            "[ROUTER] No unique follow-up queries."
        )

        return "writer"

    if state["is_sufficient"]:

        return "writer"

    if state["iteration"] >= state["max_iterations"]:

        return "writer"

    if status == "refined":

        if not state["research_plan"]:

            raise ValueError(
                "Refinement completed "
                "without research tasks."
            )

        print(
            f"[ROUTER] New research tasks: "
            f"{len(state['research_plan'])}"
        )

        print(
            "[ROUTER] Returning to Researcher Agent."
        )

        return "researcher"

    raise ValueError(
        f"Unexpected refinement status: {status}"
    )


def determine_stop_reason(
    state: ResearchState
) -> StopReason:
    """
    Determine why research has stopped.
    """

    if has_api_failure(state):

        return "api_failure"

    if state["is_sufficient"]:

        return "evidence_sufficient"

    if state["iteration"] >= state["max_iterations"]:

        return "max_iterations_reached"

    if state["status"] == "refinement_stalled":

        return "refinement_stalled"

    return "not_stopped"


def record_stop_reason(
    state: ResearchState
) -> dict:
    """
    Record the final research stopping reason.
    """

    stop_reason = determine_stop_reason(state)

    if stop_reason == "not_stopped":

        raise ValueError(
            "Cannot finalize research before "
            "a stopping condition is reached."
        )

    print("\n" + "=" * 60)
    print("RESEARCH STOPPING SUMMARY")
    print("=" * 60)

    print(f"Stop reason: {stop_reason}")

    print(
        f"Iterations completed: "
        f"{state['iteration']}"
    )

    print(
        f"Maximum iterations: "
        f"{state['max_iterations']}"
    )

    evaluation_current = (
        state.get("evaluated_iteration") is not None
        and state["evaluated_iteration"]
        == state["iteration"]
    )

    if stop_reason == "api_failure" and not evaluation_current:

        print("Evaluation score: Unavailable")
        print("Evidence sufficiency: Not evaluated")

    else:

        print(
            f"Evaluation score: "
            f"{state['evaluation_score']:.3f}"
        )

        print(
            f"Evidence sufficient: "
            f"{state['is_sufficient']}"
        )

    print(
        f"Evidence collected: "
        f"{len(state['evidence'])}"
    )

    return {
        "stop_reason": stop_reason
    }

def route_after_research(
    state: ResearchState
) -> Literal["evaluator", "end"]:
    """
    Decide whether research should proceed
    to evidence evaluation.
    """

    print("\n[ROUTER] Checking research results...")

    if has_api_failure(state):

        print("[ROUTER] Researcher API failure.")
        print("[ROUTER] Ending research safely.")

        return "end"

    print("[ROUTER] Proceeding to Evaluator Agent.")

    return "evaluator"