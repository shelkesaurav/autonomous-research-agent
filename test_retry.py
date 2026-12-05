from utils.exceptions import (
    APIServiceUnavailableError,
    APIPermanentError
)
import unittest

from unittest.mock import MagicMock, patch

from utils.retry import (
    get_error_status_code,
    is_retryable_error,
    invoke_with_retry,
)


class MockAPIError(Exception):

    def __init__(self, status_code, message):

        self.status_code = status_code

        super().__init__(message)


class TestRetryMechanism(unittest.TestCase):

    def test_01_extract_status_code(self):

        error = MockAPIError(
            503,
            "Service unavailable"
        )

        self.assertEqual(
            get_error_status_code(error),
            503
        )

    def test_02_wrapped_error(self):

        original = MockAPIError(
            503,
            "Service unavailable"
        )

        wrapped = RuntimeError(
            "Gemini request failed"
        )

        wrapped.__cause__ = original

        self.assertEqual(
            get_error_status_code(wrapped),
            503
        )

    def test_03_retryable_server_errors(self):

        for code in (408, 500, 502, 503, 504):

            with self.subTest(code=code):

                error = MockAPIError(
                    code,
                    "Temporary API failure"
                )

                self.assertTrue(
                    is_retryable_error(error)
                )

    def test_04_permanent_errors(self):

        for code in (400, 401, 403, 404):

            with self.subTest(code=code):

                error = MockAPIError(
                    code,
                    "Permanent API failure"
                )

                self.assertFalse(
                    is_retryable_error(error)
                )

    def test_05_temporary_rate_limit(self):

        error = MockAPIError(
            429,
            "Requests per minute exceeded"
        )

        self.assertTrue(
            is_retryable_error(error)
        )

    def test_06_daily_quota(self):

        error = MockAPIError(
            429,
            "Daily quota exceeded"
        )

        self.assertFalse(
            is_retryable_error(error)
        )

    def test_07_successful_request(self):

        llm = MagicMock()

        llm.invoke.return_value = "Success"

        result = invoke_with_retry(
            llm,
            ["Test message"]
        )

        self.assertEqual(result, "Success")

        self.assertEqual(
            llm.invoke.call_count,
            1
        )

    @patch("tenacity.nap.time.sleep")
    def test_08_recovery_after_503(self, mock_sleep):

        llm = MagicMock()

        llm.invoke.side_effect = [

            MockAPIError(
                503,
                "Service unavailable"
            ),

            MockAPIError(
                503,
                "Service unavailable"
            ),

            "Recovered successfully"
        ]

        result = invoke_with_retry(
            llm,
            ["Test message"],
            operation_name="Mock recovery"
        )

        self.assertEqual(
            result,
            "Recovered successfully"
        )

        self.assertEqual(
            llm.invoke.call_count,
            3
        )

        self.assertEqual(
            mock_sleep.call_count,
            2
        )

    @patch("tenacity.nap.time.sleep")
    @patch("utils.retry.LLM_MAX_ATTEMPTS", 3)
    def test_09_retries_exhausted(self, mock_sleep):

        llm = MagicMock()

        llm.invoke.side_effect = MockAPIError(
            503,
            "Service unavailable"
        )

        with self.assertRaises(APIServiceUnavailableError):

            invoke_with_retry(
                llm,
                ["Test message"]
            )

        self.assertEqual(
            llm.invoke.call_count,
            3
        )

        self.assertEqual(
            mock_sleep.call_count,
            2
        )

    @patch("tenacity.nap.time.sleep")
    def test_10_no_retry_for_invalid_request(
        self,
        mock_sleep
    ):

        llm = MagicMock()

        llm.invoke.side_effect = MockAPIError(
            400,
            "Invalid request"
        )

        with self.assertRaises(APIPermanentError):

            invoke_with_retry(
                llm,
                ["Test message"]
            )

        self.assertEqual(
            llm.invoke.call_count,
            1
        )

        mock_sleep.assert_not_called()

    def test_11_unknown_exception(self):

        error = ValueError(
            "Invalid structured output"
        )

        self.assertFalse(
            is_retryable_error(error)
        )

    def test_12_timeout_error(self):

        self.assertTrue(
            is_retryable_error(
                TimeoutError("Request timed out")
            )
        )


if __name__ == "__main__":

    unittest.main(verbosity=2)
