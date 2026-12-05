
import re

from tenacity import (
    Retrying,
    stop_after_attempt,
    wait_exponential_jitter,
    retry_if_exception
)

from google.genai.errors import APIError

from langchain_google_genai.chat_models import (
    GoogleAPIError
)

from config.settings import (
    LLM_MAX_ATTEMPTS,
    LLM_RETRY_INITIAL_DELAY,
    LLM_RETRY_MAX_DELAY
)

from utils.exceptions import (
    APIServiceUnavailableError,
    APIPermanentError
)


RETRYABLE_STATUS_CODES = {
    408,
    429,
    500,
    502,
    503,
    504
}


def get_exception_chain(error: Exception):
    """
    Inspect an exception and its underlying causes.
    """

    current_error = error
    visited = set()

    while current_error is not None:

        if id(current_error) in visited:
            break

        visited.add(id(current_error))

        yield current_error

        current_error = (
            current_error.__cause__
            or current_error.__context__
        )


def get_error_status_code(
    error: Exception
) -> int | None:
    """
    Extract an HTTP status code from an API exception.
    """

    for current_error in get_exception_chain(error):

        for attribute in ("status_code", "code"):

            value = getattr(
                current_error,
                attribute,
                None
            )

            if (
                isinstance(value, int)
                and 100 <= value <= 599
            ):
                return value

        response = getattr(
            current_error,
            "response",
            None
        )

        status_code = getattr(
            response,
            "status_code",
            None
        )

        if (
            isinstance(status_code, int)
            and 100 <= status_code <= 599
        ):
            return status_code

        # Only inspect message text for known
        # Google API exception classes.
        if isinstance(
            current_error,
            (APIError, GoogleAPIError)
        ):

            match = re.search(
                r"\b(400|401|403|404|408|429|500|502|503|504)\b",
                str(current_error)
            )

            if match:
                return int(match.group(1))

    return None


def is_api_error(error: Exception) -> bool:
    """
    Identify recognized API and connection failures.
    """

    if get_error_status_code(error) is not None:
        return True

    return any(
        isinstance(
            current_error,
            (
                APIError,
                GoogleAPIError,
                TimeoutError,
                ConnectionError
            )
        )
        for current_error in get_exception_chain(error)
    )


def is_retryable_error(
    error: Exception
) -> bool:
    """
    Decide whether an API request should be retried.
    """

    status_code = get_error_status_code(error)

    message = " ".join(
        str(current_error).lower()
        for current_error in get_exception_chain(error)
    )

    permanent_quota_indicators = (
        "daily quota",
        "per day",
        "perday",
        "billing disabled",
        "insufficient quota",
        "limit: 0"
    )

    if status_code == 429:

        if any(
            indicator in message
            for indicator in permanent_quota_indicators
        ):
            return False

    if status_code is not None:

        return (
            status_code in RETRYABLE_STATUS_CODES
        )

    return any(
        isinstance(
            current_error,
            (TimeoutError, ConnectionError)
        )
        for current_error in get_exception_chain(error)
    )


def log_retry(retry_state):
    """
    Display safe retry information.
    """

    error = retry_state.outcome.exception()

    status_code = get_error_status_code(error)

    delay = retry_state.next_action.sleep

    print(
        f"[API RETRY] Attempt "
        f"{retry_state.attempt_number} failed."
    )

    print(
        f"[API RETRY] Error type: "
        f"{type(error).__name__}"
    )

    print(
        f"[API RETRY] Status code: "
        f"{status_code}"
    )

    print(
        f"[API RETRY] Retrying in "
        f"{delay:.1f} seconds..."
    )


def invoke_with_retry(
    runnable,
    messages,
    operation_name: str = "LLM request"
):
    """
    Execute an LLM request with controlled retries.

    Recognized API failures are converted into
    structured research exceptions.

    Unexpected programming errors are re-raised.
    """

    retrying = Retrying(
        stop=stop_after_attempt(
            LLM_MAX_ATTEMPTS
        ),

        wait=wait_exponential_jitter(
            initial=LLM_RETRY_INITIAL_DELAY,
            max=LLM_RETRY_MAX_DELAY,
            jitter=1
        ),

        retry=retry_if_exception(
            is_retryable_error
        ),

        before_sleep=log_retry,

        reraise=True
    )

    try:

        return retrying(
            runnable.invoke,
            messages
        )

    except Exception as error:

        # Do not disguise programming errors
        # as API failures.
        if not is_api_error(error):
            raise

        status_code = get_error_status_code(error)

        print(
            f"[API ERROR] "
            f"{operation_name} failed."
        )

        print(
            f"[API ERROR] Error type: "
            f"{type(error).__name__}"
        )

        print(
            f"[API ERROR] Status code: "
            f"{status_code}"
        )

        if is_retryable_error(error):

            raise APIServiceUnavailableError(
                operation_name=operation_name,
                status_code=status_code
            ) from error

        raise APIPermanentError(
            operation_name=operation_name,
            status_code=status_code
        ) from error
