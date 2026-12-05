
from typing import TypedDict, Literal, NotRequired


# Supported research modes
ResearchMode = Literal[
    "document",
    "web",
    "hybrid"
]


# Research stopping conditions
StopReason = Literal[
    "not_stopped",
    "evidence_sufficient",
    "max_iterations_reached",
    "refinement_stalled",
    "api_failure"
]


# Supported failure categories
FailureType = Literal[
    "temporary_api_error",
    "permanent_api_error"
]


class ResearchFailure(TypedDict):
    agent: str
    failure_type: FailureType
    status_code: int | None
    message: str
    retryable: bool
    iteration: int


class ResearchTask(TypedDict):
    task_id: str
    question: str
    search_query: str


class ResearchEvidence(TypedDict):
    source_id: str
    task_id: str
    source_type: Literal["document", "web"]
    title: str
    content: str
    source: str
    url: str | None
    page: int | None
    chunk_id: int | None


class ResearchState(TypedDict):
    
    thread_id: NotRequired[str]

    created_at: NotRequired[str]

    # Research input
    question: str
    research_mode: ResearchMode

    # Research planning
    research_plan: list[ResearchTask]
    original_research_plan: list[ResearchTask]
    query_history: list[str]

    # Research evidence
    evidence: list[ResearchEvidence]

    # Evidence evaluation
    evaluation_score: float
    is_sufficient: bool
    feedback: str
    missing_information: list[str]
    useful_source_ids: list[str]
    weak_source_ids: list[str]

    # Evaluation validity
    evaluated_iteration: int | None

    # Iteration management
    iteration: int
    max_iterations: int
    stop_reason: StopReason

    # Final output
    final_report: str
    citations: list[str]

    # Workflow status
    status: str
    errors: list[str]

    # API failure information
    failure: ResearchFailure | None


def create_initial_state(
    question: str,
    research_mode: ResearchMode = "hybrid",
    max_iterations: int = 3
) -> ResearchState:

    """
    Create the initial state for an autonomous
    research workflow.
    """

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

    if max_iterations < 1:
        raise ValueError(
            "Maximum iterations must be at least 1."
        )

    return {
        "question": question,
        "research_mode": research_mode,

        "research_plan": [],
        "original_research_plan": [],
        "query_history": [],

        "evidence": [],

        "evaluation_score": 0.0,
        "is_sufficient": False,
        "feedback": "",
        "missing_information": [],
        "useful_source_ids": [],
        "weak_source_ids": [],

        "evaluated_iteration": None,

        "iteration": 0,
        "max_iterations": max_iterations,
        "stop_reason": "not_stopped",

        "final_report": "",
        "citations": [],

        "status": "initialized",
        "errors": [],

        "failure": None
    }
