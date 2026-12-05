
from langchain_google_genai import ChatGoogleGenerativeAI

from config.settings import (
    GEMINI_MODEL,
    GOOGLE_API_KEY,
    LLM_TIMEOUT,
)


def get_llm():
    """
    Initialize and return the Gemini language model.

    Application-level retries are handled by
    utils.retry.invoke_with_retry.
    """

    llm = ChatGoogleGenerativeAI(
        model=GEMINI_MODEL,
        google_api_key=GOOGLE_API_KEY,
        temperature=0.2,
        max_retries=1,
        timeout=LLM_TIMEOUT
    )

    return llm
