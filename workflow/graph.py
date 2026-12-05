

from functools import lru_cache

from langgraph.graph import StateGraph, START, END

from functools import lru_cache

from langgraph.graph import StateGraph, START, END

from langgraph.checkpoint.base import BaseCheckpointSaver

from utils.agent_executor import safe_agent_execution

from utils.failure_handler import (
    is_evaluation_current,
    get_failure_message
)

from workflow.state import (
    ResearchState,
    ResearchMode,
    create_initial_state
)

from workflow.routing import (
    route_after_planning,
    route_after_research,
    route_after_evaluation,
    route_after_refinement,
    record_stop_reason
)

from agents.planner import planner_agent
from agents.researcher import researcher_agent
from agents.evaluator import evaluator_agent
from agents.refiner import refiner_agent
from agents.writer import writer_agent



def create_research_workflow() -> StateGraph:
    """
    Build and compile the autonomous research graph.

    Supports iterative research, evidence evaluation,
    query refinement and graceful API failure handling.
    """

    workflow = StateGraph(ResearchState)

    # --------------------------------------------------
    # Register agents with centralized failure handling
    # --------------------------------------------------

    workflow.add_node(
        "planner",
        safe_agent_execution(planner_agent)
    )

    workflow.add_node(
        "researcher",
        safe_agent_execution(researcher_agent)
    )

    workflow.add_node(
        "evaluator",
        safe_agent_execution(evaluator_agent)
    )

    workflow.add_node(
        "refiner",
        safe_agent_execution(refiner_agent)
    )

    workflow.add_node(
        "writer",
        safe_agent_execution(writer_agent)
    )

    # Deterministic stopping summary node

    workflow.add_node(
        "record_stop_reason",
        record_stop_reason
    )

    # --------------------------------------------------
    # Workflow entry point
    # --------------------------------------------------

    workflow.add_edge(
        START,
        "planner"
    )

    # --------------------------------------------------
    # Planner routing
    # --------------------------------------------------

    workflow.add_conditional_edges(
        "planner",
        route_after_planning,
        {
            "researcher": "researcher",
            "end": END
        }
    )

    # --------------------------------------------------
    # Researcher routing
    # --------------------------------------------------

    workflow.add_conditional_edges(
        "researcher",
        route_after_research,
        {
            "evaluator": "evaluator",
            "end": END
        }
    )

    # --------------------------------------------------
    # Evaluator routing
    # --------------------------------------------------

    workflow.add_conditional_edges(
        "evaluator",
        route_after_evaluation,
        {
            "refine": "refiner",
            "writer": "record_stop_reason",
            "end": END
        }
    )

    # --------------------------------------------------
    # Refiner routing
    # --------------------------------------------------

    workflow.add_conditional_edges(
        "refiner",
        route_after_refinement,
        {
            "researcher": "researcher",
            "writer": "record_stop_reason",
            "end": END
        }
    )

    # --------------------------------------------------
    # Final report generation
    # --------------------------------------------------

    workflow.add_edge(
        "record_stop_reason",
        "writer"
    )

    workflow.add_edge(
        "writer",
        END
    )

        # --------------------------------------------------
    # Return uncompiled workflow
    # --------------------------------------------------

    return workflow


@lru_cache(maxsize=1)
def build_research_graph():
    """
    Compile the standard research graph.

    This graph does not use persistent checkpointing.
    Existing execution and tests remain compatible.
    """

    workflow = create_research_workflow()

    return workflow.compile()


def build_checkpointed_graph(
    checkpointer: BaseCheckpointSaver
):
    """
    Compile a research graph with persistent checkpointing.

    The caller must keep the checkpointer connection
    open throughout graph execution.
    """

    if not isinstance(
        checkpointer,
        BaseCheckpointSaver
    ):
        raise TypeError(
            "A valid LangGraph checkpointer is required."
        )

    workflow = create_research_workflow()

    return workflow.compile(
        checkpointer=checkpointer
    )


def run_research(
    question: str,
    research_mode: ResearchMode = "hybrid",
    max_iterations: int = 3
) -> ResearchState:
    """
    Execute the autonomous research workflow.

    Return the final research state for both
    successful execution and recognized API failures.
    """

    initial_state = create_initial_state(
        question=question,
        research_mode=research_mode,
        max_iterations=max_iterations
    )

    graph = build_research_graph()

    recursion_limit = (
        max_iterations * 3
    ) + 10

    print("\n" + "=" * 60)
    print("AUTONOMOUS RESEARCH WORKFLOW")
    print("=" * 60)

    print(f"Research question: {question}")
    print(f"Research mode: {research_mode}")
    print(f"Maximum iterations: {max_iterations}")
    print(f"Graph recursion limit: {recursion_limit}")

    print("\n[LANGGRAPH] Starting research workflow...")

    # Execute the compiled graph

    final_state = graph.invoke(
        initial_state,
        config={
            "recursion_limit": recursion_limit
        }
    )

    # Check whether the latest evaluation is valid

    evaluation_current = is_evaluation_current(
        final_state
    )

    status = final_state["status"]

    # Display execution summary

    print("\n" + "=" * 60)
    print("AUTONOMOUS RESEARCH SUMMARY")
    print("=" * 60)

    print(
        f"Research mode: "
        f"{final_state['research_mode']}"
    )

    print(
        f"Original research tasks: "
        f"{len(final_state['original_research_plan'])}"
    )

    print(
        f"Unique queries generated: "
        f"{len(final_state['query_history'])}"
    )

    print(
        f"Iterations completed: "
        f"{final_state['iteration']}"
    )

    print(
        f"Maximum iterations: "
        f"{final_state['max_iterations']}"
    )

    print(
        f"Total evidence collected: "
        f"{len(final_state['evidence'])}"
    )

    print(
        f"Latest evaluation iteration: "
        f"{final_state['evaluated_iteration']}"
    )

    print(
        f"Evaluation current: "
        f"{evaluation_current}"
    )

    if evaluation_current:

        print(
            f"Useful sources: "
            f"{len(final_state['useful_source_ids'])}"
        )

        print(
            f"Weak sources: "
            f"{len(final_state['weak_source_ids'])}"
        )

        print(
            f"Evaluation score: "
            f"{final_state['evaluation_score']:.3f}"
        )

        print(
            f"Evidence sufficient: "
            f"{final_state['is_sufficient']}"
        )

    else:

        print("Useful sources: Not evaluated")
        print("Weak sources: Not evaluated")
        print("Evaluation score: Unavailable")
        print("Evidence sufficient: Not evaluated")

    print(
        f"Stop reason: "
        f"{final_state['stop_reason']}"
    )

    print(
        f"Cited sources: "
        f"{len(final_state['citations'])}"
    )

    print(f"Final status: {status}")

    print(
        f"Research errors: "
        f"{len(final_state['errors'])}"
    )

    # Handle final execution status

    if status == "api_failed":

        failure = final_state["failure"]

        if failure is None:

            raise ValueError(
                "API failure status detected "
                "without failure details."
            )

        print("\n" + "=" * 60)
        print("RESEARCH INTERRUPTED")
        print("=" * 60)

        print(
            f"Failed agent: "
            f"{failure['agent']}"
        )

        print(
            f"Failure type: "
            f"{failure['failure_type']}"
        )

        print(
            f"API status: "
            f"{failure['status_code']}"
        )

        print(
            f"Retryable: "
            f"{failure['retryable']}"
        )

        print(
            f"Failed iteration: "
            f"{failure['iteration']}"
        )

        print(
            f"Evidence preserved: "
            f"{len(final_state['evidence'])}"
        )

        print("\n" + get_failure_message(failure))

        print("Final report: Not generated")

        print(
            "\n[LANGGRAPH] "
            "Research workflow stopped safely."
        )

    elif status == "completed":

        print(
            "\n[LANGGRAPH] "
            "Research workflow completed."
        )

    elif status == "completed_with_limitations":

        print(
            "\n[LANGGRAPH] "
            "Research completed with limitations."
        )

    elif status == "report_unavailable":

        print(
            "\n[LANGGRAPH] "
            "Research finished without a usable report."
        )

    else:

        raise ValueError(
            f"Unexpected final workflow status: {status}"
        )

    return final_state
