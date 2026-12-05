from typing import TypedDict
from typing import Literal

from langchain_core.runnables import RunnableConfig
from copy import deepcopy
from pathlib import Path
from typing import cast


from workflow.state import ResearchState

from workflow.session import (
    validate_thread_id,
    build_session_config
)

from workflow.checkpoint import (
    get_checkpoint_db_path,
    open_checkpointer
)

from workflow.graph import build_checkpointed_graph


def recover_research_state(
    thread_id: str,
    db_path: str | Path | None = None
) -> ResearchState:
    """
    Retrieve the latest saved research state
    without executing any research agents.
    """

    thread_id = validate_thread_id(thread_id)

    path = get_checkpoint_db_path(db_path)

    if not path.is_file():
        raise FileNotFoundError(
            f"Checkpoint database does not exist: {path}"
        )

    config = build_session_config(
        thread_id=thread_id
    )

    with open_checkpointer(path) as saver:

        graph = build_checkpointed_graph(
            checkpointer=saver
        )

        snapshot = graph.get_state(config)

        if not snapshot.values:
            raise LookupError(
                f"Research session not found: {thread_id}"
            )

        saved_state = deepcopy(snapshot.values)

        if saved_state.get("thread_id") != thread_id:
            raise RuntimeError(
                "Recovered checkpoint thread ID mismatch."
            )

        required_fields = (
            "thread_id",
            "created_at",
            "question",
            "research_mode",
            "research_plan",
            "evidence",
            "iteration",
            "max_iterations",
            "status",
            "stop_reason",
            "failure",
            "final_report",
            "citations"
        )

        missing_fields = [
            field
            for field in required_fields
            if field not in saved_state
        ]

        if missing_fields:
            raise RuntimeError(
                "Incomplete research checkpoint. "
                f"Missing fields: {missing_fields}"
            )

    print("\n[RECOVERY] Research state retrieved.")

    print(f"[RECOVERY] Thread ID: {thread_id}")

    print(
        f"[RECOVERY] Status: "
        f"{saved_state['status']}"
    )

    print(
        f"[RECOVERY] Iteration: "
        f"{saved_state['iteration']}"
    )

    print(
        f"[RECOVERY] Evidence recovered: "
        f"{len(saved_state['evidence'])}"
    )

    return cast(ResearchState, saved_state)


class ResearchCheckpoint(TypedDict):

    checkpoint_id: str
    thread_id: str
    created_at: str | None
    step: int | None
    next_nodes: list[str]
    status: str
    iteration: int
    evidence_count: int
    state: dict
    config: RunnableConfig
    parent_checkpoint_id: str | None


def get_research_history(
    thread_id: str,
    db_path: str | Path | None = None
) -> list[ResearchCheckpoint]:
    """
    Retrieve historical research checkpoints.

    Checkpoints are returned from newest to oldest.

    No research agents are executed.
    """

    thread_id = validate_thread_id(thread_id)

    path = get_checkpoint_db_path(db_path)

    if not path.is_file():

        raise FileNotFoundError(
            f"Checkpoint database does not exist: {path}"
        )

    config = build_session_config(
        thread_id=thread_id
    )

    history: list[ResearchCheckpoint] = []

    with open_checkpointer(path) as saver:

        graph = build_checkpointed_graph(
            checkpointer=saver
        )

        snapshots = graph.get_state_history(
            config
        )

        for snapshot in snapshots:

            checkpoint_config = deepcopy(
                snapshot.config
            )

            configurable = checkpoint_config.get(
                "configurable", {}
            )

            checkpoint_id = configurable.get(
                "checkpoint_id"
            )

            saved_thread_id = configurable.get(
                "thread_id"
            )

            if not checkpoint_id:

                raise RuntimeError(
                    "Checkpoint ID is missing."
                )

            if saved_thread_id != thread_id:

                raise RuntimeError(
                    "Checkpoint thread ID mismatch."
                )

            state = deepcopy(snapshot.values)

            state_thread_id = state.get(
                "thread_id"
            )

            if (
                state_thread_id is not None
                and state_thread_id != thread_id
            ):

                raise RuntimeError(
                    "Checkpoint state thread ID mismatch."
                )

            metadata = snapshot.metadata or {}

            parent_config = (
                snapshot.parent_config or {}
            )

            parent_checkpoint_id = (
                parent_config
                .get("configurable", {})
                .get("checkpoint_id")
            )

            checkpoint: ResearchCheckpoint = {

                "checkpoint_id": checkpoint_id,

                "thread_id": thread_id,

                "created_at": snapshot.created_at,

                "step": metadata.get("step"),

                "next_nodes": list(snapshot.next),

                "status": state.get(
                    "status", "not_initialized"
                ),

                "iteration": state.get(
                    "iteration", 0
                ),

                "evidence_count": len(
                    state.get("evidence", [])
                ),

                "state": state,

                "config": checkpoint_config,

                "parent_checkpoint_id":
                    parent_checkpoint_id
            }

            history.append(checkpoint)

    if not history:

        raise LookupError(
            f"Research session not found: {thread_id}"
        )

    print("\n[RECOVERY] Checkpoint history retrieved.")

    print(f"[RECOVERY] Thread ID: {thread_id}")

    print(
        f"[RECOVERY] Total checkpoints: "
        f"{len(history)}"
    )

    return history


AgentNode = Literal[
    "planner",
    "researcher",
    "evaluator",
    "refiner",
    "writer"
]


AGENT_NODE_MAP: dict[str, AgentNode] = {
    "Planner Agent": "planner",
    "Researcher Agent": "researcher",
    "Evaluator Agent": "evaluator",
    "Refiner Agent": "refiner",
    "Writer Agent": "writer"
}


class FailureIdentification(TypedDict):

    thread_id: str
    agent: str
    node: AgentNode
    failure_type: str
    status_code: int | None
    message: str
    retryable: bool
    iteration: int
    max_iterations: int
    evidence_count: int
    evaluation_current: bool
    eligible_for_recovery: bool
    recovery_reason: str


def identify_failed_agent(
    state: ResearchState
) -> FailureIdentification:
    """
    Identify the failed research agent and determine
    whether the API failure is eligible for recovery.

    This function does not execute research agents
    or modify the supplied research state.
    """

    thread_id = validate_thread_id(
        state.get("thread_id", "")
    )

    if state["status"] != "api_failed":

        raise ValueError(
            "Research session is not in an API failure state."
        )

    if state["stop_reason"] != "api_failure":

        raise ValueError(
            "Invalid stop reason for failed research."
        )

    failure = state.get("failure")

    if not isinstance(failure, dict):

        raise ValueError(
            "Research failure details are missing."
        )

    required_fields = (
        "agent",
        "failure_type",
        "status_code",
        "message",
        "retryable",
        "iteration"
    )

    missing_fields = [
        field
        for field in required_fields
        if field not in failure
    ]

    if missing_fields:

        raise ValueError(
            f"Incomplete failure details: {missing_fields}"
        )

    agent = failure["agent"]

    if (
        not isinstance(agent, str)
        or agent not in AGENT_NODE_MAP
    ):

        raise ValueError(
            f"Unknown failed agent: {agent}"
        )

    node = AGENT_NODE_MAP[agent]

    failure_type = failure["failure_type"]

    if failure_type not in (
        "temporary_api_error",
        "permanent_api_error"
    ):

        raise ValueError(
            f"Unknown failure type: {failure_type}"
        )

    retryable = failure["retryable"]

    if type(retryable) is not bool:

        raise ValueError(
            "Retryable must be a boolean."
        )

    if retryable != (
        failure_type == "temporary_api_error"
    ):

        raise ValueError(
            "Failure type and retryable flag are inconsistent."
        )

    status_code = failure["status_code"]

    if (
        status_code is not None
        and type(status_code) is not int
    ):

        raise ValueError(
            "Invalid API status code."
        )

    if not isinstance(failure["message"], str):

        raise ValueError(
            "Invalid failure message."
        )

    iteration = state["iteration"]

    max_iterations = state["max_iterations"]

    if (
        type(iteration) is not int
        or type(max_iterations) is not int
        or max_iterations < 1
        or iteration < 0
        or iteration > max_iterations
    ):

        raise ValueError(
            "Invalid research iteration information."
        )

    if (
        type(failure["iteration"]) is not int
        or failure["iteration"] != iteration
    ):

        raise ValueError(
            "Failure iteration does not match research state."
        )

    evaluated_iteration = state.get(
        "evaluated_iteration"
    )

    evaluation_current = (
        evaluated_iteration is not None
        and evaluated_iteration == iteration
    )

    eligible_for_recovery = retryable

    if eligible_for_recovery:

        recovery_reason = (
            "Temporary API failure. "
            "A valid recovery checkpoint must be located."
        )

    else:

        recovery_reason = (
            "Permanent API failure. "
            "Resolve the API configuration or access issue "
            "before attempting recovery."
        )

    return {
        "thread_id": thread_id,
        "agent": agent,
        "node": node,
        "failure_type": failure_type,
        "status_code": status_code,
        "message": failure["message"],
        "retryable": retryable,
        "iteration": iteration,
        "max_iterations": max_iterations,
        "evidence_count": len(state["evidence"]),
        "evaluation_current": evaluation_current,
        "eligible_for_recovery": eligible_for_recovery,
        "recovery_reason": recovery_reason
    }


def get_research_failure(
    thread_id: str,
    db_path: str | Path | None = None
) -> FailureIdentification:
    """
    Retrieve a saved research session and identify
    its failed agent.
    """

    state = recover_research_state(
        thread_id=thread_id,
        db_path=db_path
    )

    result = identify_failed_agent(state)

    print("\n" + "=" * 60)

    print("RESEARCH FAILURE IDENTIFICATION")

    print("=" * 60)

    print(f"Thread ID: {result['thread_id']}")

    print(f"Failed agent: {result['agent']}")

    print(f"Recovery node: {result['node']}")

    print(f"Failure type: {result['failure_type']}")

    print(f"API status: {result['status_code']}")

    print(f"Retryable: {result['retryable']}")

    print(
        f"Research iteration: "
        f"{result['iteration']} / "
        f"{result['max_iterations']}"
    )

    print(
        f"Evidence preserved: "
        f"{result['evidence_count']}"
    )

    print(
        f"Evaluation current: "
        f"{result['evaluation_current']}"
    )

    print(
        f"Eligible for recovery: "
        f"{result['eligible_for_recovery']}"
    )

    print(result["recovery_reason"])

    return result



class RecoverySelection(TypedDict):

    thread_id: str
    failed_agent: str
    recovery_node: AgentNode
    failed_checkpoint_id: str
    recovery_checkpoint_id: str
    iteration: int
    evidence_count: int
    state: ResearchState
    config: RunnableConfig


def select_recovery_checkpoint(
    history: list[ResearchCheckpoint]
) -> RecoverySelection:
    """
    Select the checkpoint immediately before
    the failed research agent executed.

    No agents are executed.
    """

    if not history:

        raise LookupError(
            "Research checkpoint history is empty."
        )

    latest = history[0]

    failed_state = cast(
        ResearchState,
        latest["state"]
    )

    failure = identify_failed_agent(
        failed_state
    )

    thread_id = failure["thread_id"]

    if not failure["eligible_for_recovery"]:

        raise ValueError(
            "Permanent API failures are not eligible "
            "for automatic recovery."
        )

    checkpoint_map = {}

    for checkpoint in history:

        if checkpoint["thread_id"] != thread_id:

            raise RuntimeError(
                "Checkpoint history contains "
                "a different research session."
            )

        checkpoint_id = checkpoint["checkpoint_id"]

        if checkpoint_id in checkpoint_map:

            raise RuntimeError(
                "Duplicate checkpoint ID detected."
            )

        checkpoint_map[checkpoint_id] = checkpoint

    if latest["next_nodes"]:

        raise RuntimeError(
            "Failed research workflow is not terminal."
        )

    parent_id = latest["parent_checkpoint_id"]

    if not parent_id:

        raise LookupError(
            "Failed checkpoint has no recovery parent."
        )

    candidate = checkpoint_map.get(parent_id)

    if candidate is None:

        raise LookupError(
            "Parent recovery checkpoint not found."
        )

    if candidate["checkpoint_id"] == latest["checkpoint_id"]:

        raise RuntimeError(
            "Invalid self-referencing checkpoint."
        )

    expected_node = failure["node"]

    if candidate["next_nodes"] != [expected_node]:

        raise RuntimeError(
            "Recovery checkpoint does not schedule "
            f"the failed agent: {expected_node}"
        )

    candidate_state = candidate["state"]

    if candidate_state.get("thread_id") != thread_id:

        raise RuntimeError(
            "Recovery checkpoint thread ID mismatch."
        )

    if (
        candidate_state.get("failure") is not None
        or candidate_state.get("status") == "api_failed"
        or candidate_state.get("stop_reason") == "api_failure"
    ):

        raise RuntimeError(
            "Recovery checkpoint contains an API failure."
        )

    expected_statuses = {
        "planner": ("initialized",),
        "researcher": ("planned", "refined"),
        "evaluator": ("researched", "research_failed"),
        "refiner": ("evaluated",),
        "writer": (
            "evaluated",
            "refinement_stalled"
        )
    }

    if candidate_state.get("status") not in (
        expected_statuses[expected_node]
    ):

        raise RuntimeError(
            "Unexpected pre-failure research status."
        )

    if candidate_state.get("iteration") != (
        failed_state["iteration"]
    ):

        raise RuntimeError(
            "Recovery checkpoint iteration mismatch."
        )

    if candidate_state.get("evidence") != (
        failed_state["evidence"]
    ):

        raise RuntimeError(
            "Recovery checkpoint evidence mismatch."
        )

    stable_fields = (
        "question",
        "created_at",
        "research_mode",
        "max_iterations",
        "research_plan",
        "original_research_plan",
        "query_history"
    )

    for field in stable_fields:

        if (
            field not in candidate_state
            or field not in failed_state
            or candidate_state[field] != failed_state[field]
        ):

            raise RuntimeError(
                f"Recovery checkpoint mismatch: {field}"
            )

    if expected_node == "writer":

        if candidate_state.get("stop_reason") not in (
            "evidence_sufficient",
            "max_iterations_reached",
            "refinement_stalled"
        ):

            raise RuntimeError(
                "Writer recovery checkpoint has "
                "no valid stopping reason."
            )

    elif candidate_state.get("stop_reason") != "not_stopped":

        raise RuntimeError(
            "Unexpected pre-failure stopping reason."
        )

    recovery_config = deepcopy(
        candidate["config"]
    )

    configurable = recovery_config.get(
        "configurable", {}
    )

    if configurable.get("thread_id") != thread_id:

        raise RuntimeError(
            "Recovery configuration thread ID mismatch."
        )

    if configurable.get("checkpoint_id") != parent_id:

        raise RuntimeError(
            "Recovery configuration checkpoint ID mismatch."
        )

    session_config = build_session_config(
        thread_id=thread_id,
        max_iterations=failed_state["max_iterations"]
    )

    recovery_config["recursion_limit"] = (
        session_config["recursion_limit"]
    )

    return {
        "thread_id": thread_id,
        "failed_agent": failure["agent"],
        "recovery_node": expected_node,
        "failed_checkpoint_id": latest["checkpoint_id"],
        "recovery_checkpoint_id": parent_id,
        "iteration": candidate_state["iteration"],
        "evidence_count": len(candidate_state["evidence"]),
        "state": cast(
            ResearchState,
            deepcopy(candidate_state)
        ),
        "config": recovery_config
    }


def find_recovery_checkpoint(
    thread_id: str,
    db_path: str | Path | None = None
) -> RecoverySelection:
    """
    Retrieve checkpoint history from SQLite
    and select the appropriate recovery point.
    """

    history = get_research_history(
        thread_id=thread_id,
        db_path=db_path
    )

    result = select_recovery_checkpoint(
        history
    )

    print("\n" + "=" * 60)

    print("RECOVERY CHECKPOINT SELECTION")

    print("=" * 60)

    print(f"Thread ID: {result['thread_id']}")

    print(f"Failed agent: {result['failed_agent']}")

    print(f"Recovery node: {result['recovery_node']}")

    print(
        f"Failed checkpoint: "
        f"{result['failed_checkpoint_id']}"
    )

    print(
        f"Recovery checkpoint: "
        f"{result['recovery_checkpoint_id']}"
    )

    print(
        f"Research iteration: "
        f"{result['iteration']}"
    )

    print(
        f"Evidence preserved: "
        f"{result['evidence_count']}"
    )

    print(
        "[RECOVERY] Valid recovery checkpoint selected."
    )

    return result
