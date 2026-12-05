
from datetime import datetime, timezone
from typing import TypedDict
from uuid import uuid4, UUID

from langchain_core.runnables import RunnableConfig

from workflow.state import (
    ResearchMode,
    ResearchState,
    create_initial_state
)


class ResearchSession(TypedDict):
    thread_id: str
    question: str
    research_mode: ResearchMode
    max_iterations: int
    created_at: str


def generate_thread_id() -> str:
    """
    Generate a unique research session identifier.
    """

    return str(uuid4())


def validate_thread_id(thread_id: str) -> str:
    """
    Validate and normalize a research thread ID.
    """

    if not isinstance(thread_id, str):
        raise ValueError(
            "Thread ID must be a string."
        )

    thread_id = thread_id.strip()

    if not thread_id:
        raise ValueError(
            "Thread ID cannot be empty."
        )

    try:

        parsed_id = UUID(thread_id)

    except ValueError as error:

        raise ValueError(
            "Invalid research thread ID."
        ) from error

    if parsed_id.version != 4:

        raise ValueError(
            "Thread ID must be a UUID version 4."
        )

    return str(parsed_id)


def get_utc_timestamp() -> str:
    """
    Return the current UTC timestamp.
    """

    return datetime.now(
        timezone.utc
    ).isoformat()


def create_research_session(
    question: str,
    research_mode: ResearchMode = "hybrid",
    max_iterations: int = 3
) -> ResearchSession:
    """
    Create metadata for a new research session.
    """

    if not isinstance(question, str):

        raise ValueError(
            "Research question must be a string."
        )

    question = question.strip()

    if not question:

        raise ValueError(
            "Research question cannot be empty."
        )

    if research_mode not in (
        "document",
        "web",
        "hybrid"
    ):

        raise ValueError(
            "Invalid research mode."
        )

    if (
        type(max_iterations) is not int
        or max_iterations < 1
    ):

        raise ValueError(
            "Maximum iterations must be a positive integer."
        )

    session: ResearchSession = {
        "thread_id": generate_thread_id(),
        "question": question,
        "research_mode": research_mode,
        "max_iterations": max_iterations,
        "created_at": get_utc_timestamp()
    }

    return session


def build_session_config(
    thread_id: str,
    max_iterations: int = 3
) -> RunnableConfig:
    """
    Build the LangGraph configuration for a
    specific research session.
    """

    thread_id = validate_thread_id(thread_id)

    if (
        type(max_iterations) is not int
        or max_iterations < 1
    ):

        raise ValueError(
            "Maximum iterations must be a positive integer."
        )

    recursion_limit = (
        max_iterations * 3
    ) + 10

    config: RunnableConfig = {
        "configurable": {
            "thread_id": thread_id
        },
        "recursion_limit": recursion_limit
    }

    return config

def create_session_state(
    session: ResearchSession
) -> ResearchState:
    """
    Create an initial research state associated
    with a persistent research session.

    Existing non-persistent research initialization
    remains unchanged.
    """

    thread_id = validate_thread_id(
        session["thread_id"]
    )

    created_at = session["created_at"]

    if not isinstance(created_at, str):
        raise ValueError(
            "Session creation timestamp must be a string."
        )

    try:
        timestamp = datetime.fromisoformat(
            created_at
        )

    except ValueError as error:
        raise ValueError(
            "Invalid session creation timestamp."
        ) from error

    if timestamp.utcoffset() is None:
        raise ValueError(
            "Session timestamp must include timezone information."
        )

    # Create the standard research state.

    state = create_initial_state(
        question=session["question"],
        research_mode=session["research_mode"],
        max_iterations=session["max_iterations"]
    )

    # Associate the state with the session.

    state["thread_id"] = thread_id

    state["created_at"] = created_at

    return state