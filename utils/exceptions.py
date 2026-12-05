
class ResearchAPIError(Exception):
    """
    Base exception for research API failures.
    """

    def __init__(
        self,
        operation_name: str,
        status_code: int | None = None,
        retryable: bool = False
    ):

        self.operation_name = operation_name
        self.status_code = status_code
        self.retryable = retryable

        status = (
            str(status_code)
            if status_code is not None
            else "Unknown"
        )

        message = (
            f"{operation_name} failed. "
            f"API status: {status}."
        )

        super().__init__(message)


class APIServiceUnavailableError(ResearchAPIError):
    """
    Raised when a temporary API failure
    continues after retry attempts.
    """

    def __init__(
        self,
        operation_name: str,
        status_code: int | None = None
    ):

        super().__init__(
            operation_name=operation_name,
            status_code=status_code,
            retryable=True
        )


class APIPermanentError(ResearchAPIError):
    """
    Raised when an API request fails with
    a non-retryable error.
    """

    def __init__(
        self,
        operation_name: str,
        status_code: int | None = None
    ):

        super().__init__(
            operation_name=operation_name,
            status_code=status_code,
            retryable=False
        )
