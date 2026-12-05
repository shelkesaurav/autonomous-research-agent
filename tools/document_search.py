
from langchain_core.tools import tool

from rag.retriever import retrieve_documents

from config.settings import TOP_K


def search_documents(
    query: str,
    k: int = TOP_K,
    search_type: str = "mmr"
) -> list[dict]:
    """
    Search indexed research documents and
    return structured evidence.
    """

    documents = retrieve_documents(
        query=query,
        k=k,
        search_type=search_type
    )

    results = []

    for index, document in enumerate(
        documents,
        start=1
    ):

        results.append({
            "source_id": f"S{index}",
            "source": document.metadata.get(
                "source", "Unknown"
            ),
            "page": document.metadata.get("page"),
            "chunk_id": document.metadata.get("chunk_id"),
            "content": document.page_content
        })

    return results


def format_context(results: list[dict]) -> str:
    """
    Convert retrieved evidence into LLM context.
    """

    context_parts = []

    for result in results:

        source = result["source"]
        source_id = result["source_id"]
        page = result["page"]
        content = result["content"]

        location = (
            f"Page {page}"
            if page is not None
            else "Text document"
        )

        context_parts.append(
            f"[{source_id}]\n"
            f"Source: {source}\n"
            f"Location: {location}\n"
            f"Content:\n{content}"
        )

    return "\n\n---\n\n".join(context_parts)


@tool
def document_search_tool(query: str) -> str:
    """
    Search locally indexed research papers for
    evidence relevant to a research question.
    """

    results = search_documents(query)

    if not results:
        return "No relevant document evidence retrieved."

    return format_context(results)
