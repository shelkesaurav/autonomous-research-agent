
import unittest

from unittest.mock import (
    MagicMock,
    patch
)

from utils.retry import (
    invoke_with_retry,
    is_api_error,
    is_retryable_error,
    get_error_status_code
)

from utils.exceptions import (
    APIServiceUnavailableError,
    APIPermanentError
)


class MockAPIError(Exception):

    def __init__(self, status_code, message):

        self.status_code = status_code

        super().__init__(message)


class APIExceptionTests(unittest.TestCase):

    @patch("utils.retry.LLM_MAX_ATTEMPTS", 3)
    @patch("tenacity.nap.time.sleep")
    def test_01_temporary_api_failure(
        self,
        mock_sleep
    ):

        runnable = MagicMock()

        original_error = MockAPIError(
            503,
            "Service unavailable"
        )

        runnable.invoke.side_effect = original_error

        with self.assertRaises(
            APIServiceUnavailableError
        ) as context:

            invoke_with_retry(
                runnable,
                [],
                "Evaluator Agent"
            )

        error = context.exception

        self.assertEqual(error.status_code, 503)

        self.assertEqual(
            error.operation_name,
            "Evaluator Agent"
        )

        self.assertTrue(error.retryable)

        self.assertIs(
            error.__cause__,
            original_error
        )

        self.assertEqual(
            runnable.invoke.call_count,
            3
        )

        self.assertEqual(
            mock_sleep.call_count,
            2
        )

    @patch("tenacity.nap.time.sleep")
    def test_02_permanent_api_failure(
        self,
        mock_sleep
    ):

        runnable = MagicMock()

        runnable.invoke.side_effect = MockAPIError(
            401,
            "Unauthorized"
        )

        with self.assertRaises(
            APIPermanentError
        ) as context:

            invoke_with_retry(
                runnable,
                [],
                "Planner Agent"
            )

        self.assertEqual(
            context.exception.status_code,
            401
        )

        self.assertFalse(
            context.exception.retryable
        )

        self.assertEqual(
            runnable.invoke.call_count,
            1
        )

        mock_sleep.assert_not_called()

    def test_03_programming_error_preserved(self):

        runnable = MagicMock()

        original_error = ValueError(
            "Invalid research state"
        )

        runnable.invoke.side_effect = original_error

        with self.assertRaises(
            ValueError
        ) as context:

            invoke_with_retry(
                runnable,
                [],
                "Writer Agent"
            )

        self.assertIs(
            context.exception,
            original_error
        )

        self.assertEqual(
            runnable.invoke.call_count,
            1
        )

    def test_04_numeric_false_positive(self):

        error = ValueError(
            "Document contains 503 characters"
        )

        self.assertIsNone(
            get_error_status_code(error)
        )

        self.assertFalse(
            is_api_error(error)
        )

        self.assertFalse(
            is_retryable_error(error)
        )

    def test_05_wrapped_api_error(self):

        original_error = MockAPIError(
            503,
            "Service unavailable"
        )

        wrapped_error = RuntimeError(
            "Request failed"
        )

        wrapped_error.__cause__ = original_error

        self.assertTrue(
            is_api_error(wrapped_error)
        )

        self.assertTrue(
            is_retryable_error(wrapped_error)
        )

        self.assertEqual(
            get_error_status_code(wrapped_error),
            503
        )

    @patch("tenacity.nap.time.sleep")
    def test_06_permanent_quota_failure(
        self,
        mock_sleep
    ):

        runnable = MagicMock()

        runnable.invoke.side_effect = MockAPIError(
            429,
            "Daily quota exceeded"
        )

        with self.assertRaises(
            APIPermanentError
        ):

            invoke_with_retry(
                runnable,
                [],
                "Refiner Agent"
            )

        self.assertEqual(
            runnable.invoke.call_count,
            1
        )

        mock_sleep.assert_not_called()

    @patch("utils.retry.LLM_MAX_ATTEMPTS", 2)
    @patch("tenacity.nap.time.sleep")
    def test_07_timeout_conversion(
        self,
        mock_sleep
    ):

        runnable = MagicMock()

        runnable.invoke.side_effect = TimeoutError(
            "Request timed out"
        )

        with self.assertRaises(
            APIServiceUnavailableError
        ) as context:

            invoke_with_retry(
                runnable,
                [],
                "Writer Agent"
            )

        self.assertIsNone(
            context.exception.status_code
        )

        self.assertTrue(
            context.exception.retryable
        )

        self.assertEqual(
            runnable.invoke.call_count,
            2
        )

    @patch("tenacity.nap.time.sleep")
    def test_08_successful_recovery(
        self,
        mock_sleep
    ):

        runnable = MagicMock()

        runnable.invoke.side_effect = [
            MockAPIError(
                503,
                "Service unavailable"
            ),
            "Successful response"
        ]

        result = invoke_with_retry(
            runnable,
            [],
            "Planner Agent"
        )

        self.assertEqual(
            result,
            "Successful response"
        )

        self.assertEqual(
            runnable.invoke.call_count,
            2
        )

        self.assertEqual(
            mock_sleep.call_count,
            1
        )


if __name__ == "__main__":

    unittest.main(verbosity=2)
