
from utils.exceptions import ResearchAPIError

from workflow.state import (
    ResearchState,
    ResearchFailure,
    FailureType
)


def is_evaluation_current(
    state: ResearchState
) -> bool:
    """
    Check whether the latest research iteration
    has been successfully evaluated.
    """

    return (
        state["evaluated_iteration"] is not None
        and state["evaluated_iteration"]
        == state["iteration"]
    )


def handle_api_failure(
    state: ResearchState,
    error: ResearchAPIError
) -> dict:
    """
    Convert an API exception into a safe
    research state update.

    Existing evidence, research plans and query
    history are preserved.
    """

    if not isinstance(error, ResearchAPIError):
        raise TypeError(
            "Expected a ResearchAPIError instance."
        )

    failure_type: FailureType = (
        "temporary_api_error"
        if error.retryable
        else "permanent_api_error"
    )

    failure: ResearchFailure = {
        "agent": error.operation_name,
        "failure_type": failure_type,
        "status_code": error.status_code,
        "message": str(error),
        "retryable": error.retryable,
        "iteration": state["iteration"]
    }

    # Preserve previous errors without modifying
    # the original state.
    errors = list(state["errors"])

    error_message = str(error)

    if error_message not in errors:
        errors.append(error_message)

    evaluation_current = is_evaluation_current(state)

    print("\n" + "=" * 60)
    print("GRACEFUL API FAILURE")
    print("=" * 60)

    print(f"Failed agent: {failure['agent']}")
    print(f"Failure type: {failure_type}")
    print(f"API status: {error.status_code}")
    print(f"Retryable: {error.retryable}")
    print(f"Research iteration: {state['iteration']}")

    print(
        f"Evidence preserved: "
        f"{len(state['evidence'])}"
    )

    print(
        f"Evaluation current: "
        f"{evaluation_current}"
    )

    print("Research stopped safely.")
    print("=" * 60)

    updates = {
        "failure": failure,
        "errors": errors,
        "status": "api_failed",
        "stop_reason": "api_failure",

        # Never present an incomplete report
        # as a successful research result.
        "final_report": "",
        "citations": []
    }

    # An older evaluation must not be treated
    # as an evaluation of newly collected evidence.
    if not evaluation_current:
        updates.update({
            "evaluation_score": 0.0,
            "is_sufficient": False,
            "useful_source_ids": [],
            "weak_source_ids": [],
            "missing_information": [],
            "feedback": (
                "The latest evidence evaluation "
                "could not be completed."
            )
        })

    return updates


def get_failure_message(
    failure: ResearchFailure
) -> str:
    """
    Generate a user-friendly failure message
    for CLI and future Streamlit interfaces.
    """

    agent = failure["agent"]
    status_code = failure["status_code"]

    if failure["retryable"]:

        return (
            f"Research was interrupted because "
            f"{agent} could not complete an API "
            f"request (status: {status_code}). "
            f"The failure may be temporary. "
            f"Previously collected evidence "
            f"has been preserved."
        )

    return (
        f"Research was interrupted because "
        f"{agent} encountered a non-retryable "
        f"API error (status: {status_code}). "
        f"Check the API configuration, credentials, "
        f"permissions or quota before trying again."
    )
