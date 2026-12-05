
from pathlib import Path

from workflow.state import (
    ResearchMode,
    ResearchState
)

from workflow.session import (
    create_research_session,
    create_session_state,
    build_session_config
)

from workflow.checkpoint import open_checkpointer

from workflow.graph import build_checkpointed_graph


def run_persistent_research(
    question: str,
    research_mode: ResearchMode = "hybrid",
    max_iterations: int = 3,
    db_path: str | Path | None = None
) -> ResearchState:
    """
    Execute a new research session with persistent
    SQLite checkpoint storage.

    Each execution receives a unique thread ID.

    The database connection remains open throughout
    graph execution and closes automatically afterward.
    """

    # --------------------------------------------------
    # Step 1: Create research session
    # --------------------------------------------------

    session = create_research_session(
        question=question,
        research_mode=research_mode,
        max_iterations=max_iterations
    )

    # --------------------------------------------------
    # Step 2: Initialize session-specific state
    # --------------------------------------------------

    initial_state = create_session_state(
        session
    )

    # --------------------------------------------------
    # Step 3: Build LangGraph configuration
    # --------------------------------------------------

    config = build_session_config(
        thread_id=session["thread_id"],
        max_iterations=session["max_iterations"]
    )

    print("\n" + "=" * 60)
    print("PERSISTENT RESEARCH SESSION")
    print("=" * 60)

    print(f"Thread ID: {session['thread_id']}")
    print(f"Created at: {session['created_at']}")
    print(f"Question: {session['question']}")
    print(f"Research mode: {session['research_mode']}")
    print(f"Maximum iterations: {session['max_iterations']}")

    # --------------------------------------------------
    # Step 4: Open persistent checkpoint storage
    # --------------------------------------------------

    with open_checkpointer(db_path) as saver:

        # Compile the graph using SQLite.

        graph = build_checkpointed_graph(
            checkpointer=saver
        )

        print("\n[CHECKPOINT] Persistent storage enabled.")

        # --------------------------------------------------
        # Step 5: Execute research
        # --------------------------------------------------

        final_state = graph.invoke(
            initial_state,
            config=config,
            durability="sync"
        )

        # --------------------------------------------------
        # Step 6: Verify the saved state
        # --------------------------------------------------

        snapshot = graph.get_state(config)

        if not snapshot.values:

            raise RuntimeError(
                "Research checkpoint was not saved."
            )

        if snapshot.values.get("thread_id") != session["thread_id"]:

            raise RuntimeError(
                "Checkpoint thread ID does not match the session."
            )

        if snapshot.values != final_state:

            raise RuntimeError(
                "Saved checkpoint does not match final research state."
            )

        print("[CHECKPOINT] Final research state saved.")

    # --------------------------------------------------
    # Step 7: Database connection closed
    # --------------------------------------------------

    print("[CHECKPOINT] Database connection closed.")

    print("\n" + "=" * 60)
    print("PERSISTENT RESEARCH SUMMARY")
    print("=" * 60)

    print(f"Thread ID: {session['thread_id']}")
    print(f"Status: {final_state['status']}")
    print(f"Iterations: {final_state['iteration']}")
    print(f"Evidence collected: {len(final_state['evidence'])}")
    print(f"Stop reason: {final_state['stop_reason']}")

    if final_state["status"] == "api_failed":

        print("Research interrupted by an API failure.")
        print("Research state preserved in SQLite.")

    elif final_state["status"] == "completed":

        print("Research completed successfully.")

    elif final_state["status"] == "completed_with_limitations":

        print("Research completed with limitations.")

    elif final_state["status"] == "report_unavailable":

        print("Research finished without a usable report.")

    else:

        raise ValueError(
            f"Unexpected research status: {final_state['status']}"
        )

    return final_state

