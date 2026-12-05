
from functools import wraps
from typing import Callable

from workflow.state import ResearchState

from utils.exceptions import ResearchAPIError

from utils.failure_handler import handle_api_failure


def safe_agent_execution(
    agent_function: Callable[[ResearchState], dict]
) -> Callable[[ResearchState], dict]:
    """
    Wrap an agent with centralized API failure handling.

    Successful execution:
        Return the original agent's state updates.

    Recognized API failure:
        Return structured failure state updates.

    Unexpected programming error:
        Allow the original exception to propagate.
    """

    @wraps(agent_function)
    def wrapper(state: ResearchState) -> dict:

        try:

            result = agent_function(state)

            if not isinstance(result, dict):

                raise TypeError(
                    f"{agent_function.__name__} "
                    "must return a dictionary."
                )

            return result

        except ResearchAPIError as error:

            print(
                "\n[AGENT EXECUTOR] "
                "Recognized API failure."
            )

            print(
                f"[AGENT EXECUTOR] "
                f"Failed agent: {error.operation_name}"
            )

            return handle_api_failure(
                state=state,
                error=error
            )

    return wrapper
