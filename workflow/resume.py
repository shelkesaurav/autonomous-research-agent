
from pathlib import Path

from workflow.state import ResearchState

from workflow.session import (
    validate_thread_id,
    build_session_config
)

from workflow.checkpoint import open_checkpointer

from workflow.graph import build_checkpointed_graph

from workflow.recovery import find_recovery_checkpoint


def resume_research(
    thread_id: str,
    db_path: str | Path | None = None
) -> ResearchState:
    """
    Resume an interrupted research session from
    the checkpoint immediately before its failed agent.

    Previously completed research is preserved.
    A new research session is not created.
    """

    thread_id = validate_thread_id(thread_id)

    selection = find_recovery_checkpoint(
        thread_id=thread_id,
        db_path=db_path
    )

    recovery_config = selection["config"]

    recovery_state = selection["state"]

    latest_config = build_session_config(
        thread_id=thread_id,
        max_iterations=recovery_state["max_iterations"]
    )

    print("\n" + "=" * 60)

    print("RESUMING RESEARCH SESSION")

    print("=" * 60)

    print(f"Thread ID: {thread_id}")

    print(
        f"Question: {recovery_state['question']}"
    )

    print(
        f"Failed agent: {selection['failed_agent']}"
    )

    print(
        f"Resuming node: {selection['recovery_node']}"
    )

    print(
        f"Recovery checkpoint: "
        f"{selection['recovery_checkpoint_id']}"
    )

    print(
        f"Research iteration: {selection['iteration']}"
    )

    print(
        f"Evidence preserved: {selection['evidence_count']}"
    )

    with open_checkpointer(db_path) as saver:

        graph = build_checkpointed_graph(
            checkpointer=saver
        )

        latest_snapshot = graph.get_state(
            latest_config
        )

        latest_checkpoint_id = (
            latest_snapshot.config
            .get("configurable", {})
            .get("checkpoint_id")
        )

        if latest_checkpoint_id != (
            selection["failed_checkpoint_id"]
        ):

            raise RuntimeError(
                "Research session changed after "
                "checkpoint selection."
            )

        recovery_snapshot = graph.get_state(
            recovery_config
        )

        if recovery_snapshot.values != recovery_state:

            raise RuntimeError(
                "Recovery checkpoint state mismatch."
            )

        if recovery_snapshot.next != (
            selection["recovery_node"],
        ):

            raise RuntimeError(
                "Recovery checkpoint schedules "
                "an unexpected node."
            )

        print(
            "\n[RESUME] Recovery checkpoint validated."
        )

        print(
            "[RESUME] Continuing research execution..."
        )

        final_state = graph.invoke(
            None,
            config=recovery_config,
            durability="sync"
        )

        if final_state.get("thread_id") != thread_id:

            raise RuntimeError(
                "Resumed research thread ID mismatch."
            )

        saved_snapshot = graph.get_state(
            latest_config
        )

        if saved_snapshot.values != final_state:

            raise RuntimeError(
                "Saved checkpoint does not match "
                "the resumed research state."
            )

        if saved_snapshot.next:

            raise RuntimeError(
                "Resumed research has unfinished nodes."
            )

        saved_checkpoint_id = (
            saved_snapshot.config
            .get("configurable", {})
            .get("checkpoint_id")
        )

        if (
            not saved_checkpoint_id
            or saved_checkpoint_id
            == selection["failed_checkpoint_id"]
            or saved_checkpoint_id
            == selection["recovery_checkpoint_id"]
        ):

            raise RuntimeError(
                "No new research checkpoint was created."
            )

        print(
            "[RESUME] Updated research state saved."
        )

    print(
        "[RESUME] Database connection closed."
    )

    print("\n" + "=" * 60)

    print("RESUMED RESEARCH SUMMARY")

    print("=" * 60)

    print(f"Thread ID: {thread_id}")

    print(
        f"Status: {final_state['status']}"
    )

    print(
        f"Iterations: {final_state['iteration']} / "
        f"{final_state['max_iterations']}"
    )

    print(
        f"Evidence collected: "
        f"{len(final_state['evidence'])}"
    )

    print(
        f"Stop reason: {final_state['stop_reason']}"
    )

    status = final_state["status"]

    if status == "completed":

        print(
            "Research resumed and completed successfully."
        )

    elif status == "completed_with_limitations":

        print(
            "Research resumed and completed "
            "with limitations."
        )

    elif status == "report_unavailable":

        print(
            "Research resumed but no usable "
            "report was generated."
        )

    elif status == "api_failed":

        print(
            "Research encountered another API failure."
        )

        print(
            "Updated research progress preserved."
        )

    else:

        raise ValueError(
            f"Unexpected resumed research status: {status}"
        )

    return final_state
