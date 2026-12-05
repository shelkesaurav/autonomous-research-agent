
import json
from functools import lru_cache

from tavily import TavilyClient
from langchain_core.tools import tool

from config.settings import TAVILY_API_KEY


@lru_cache(maxsize=1)
def get_tavily_client():
    """Initialize and reuse the Tavily client."""

    if not TAVILY_API_KEY:
        raise ValueError(
            "TAVILY_API_KEY is missing from the .env file."
        )

    return TavilyClient(
        api_key=TAVILY_API_KEY
    )


def search_web(
    query: str,
    max_results: int = 5,
    search_depth: str = "basic"
) -> list[dict]:
    """Search the internet and return structured evidence."""

    query = query.strip()

    if not query:
        raise ValueError("Search query cannot be empty.")

    if not 1 <= max_results <= 10:
        raise ValueError(
            "max_results must be between 1 and 10."
        )

    if search_depth not in ("basic", "advanced"):
        raise ValueError("Invalid search depth.")

    print(f"\n[WEB SEARCH] Searching: {query}")

    client = get_tavily_client()

    response = client.search(
        query=query,
        search_depth=search_depth,
        max_results=max_results,
        include_answer=False,
        include_raw_content=False
    )

    results = []

    for item in response.get("results", []):

        content = (item.get("content") or "").strip()
        url = (item.get("url") or "").strip()

        if not content or not url:
            continue

        results.append({
            "title": item.get("title") or "Untitled",
            "url": url,
            "content": content,
            "score": float(item.get("score") or 0.0),
            "source_type": "web"
        })

    print(
        f"[WEB SEARCH] Retrieved "
        f"{len(results)} results."
    )

    return results


@tool
def web_search_tool(query: str) -> str:
    """Search the internet for relevant research evidence."""

    results = search_web(query)

    if not results:
        return "No relevant web evidence found."

    return json.dumps(
        results,
        indent=2,
        ensure_ascii=False
    )
