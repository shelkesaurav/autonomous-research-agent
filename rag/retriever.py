
from langchain_core.documents import Document

from rag.vector_store import get_vector_store

from config.settings import (
    TOP_K,
    FETCH_K,
    MMR_LAMBDA,
    RETRIEVAL_TYPE
)


def retrieve_documents(
    query: str,
    k: int = TOP_K,
    search_type: str = RETRIEVAL_TYPE
) -> list[Document]:
    """
    Retrieve relevant document chunks using
    similarity search or MMR.
    """

    query = query.strip()

    if not query:
        raise ValueError("Query cannot be empty.")

    if k <= 0:
        raise ValueError("k must be greater than zero.")

    vector_store = get_vector_store()

    if not vector_store.get(
        limit=1,
        include=[]
    )["ids"]:
        return []

    if search_type == "similarity":

        documents = vector_store.similarity_search(
            query=query,
            k=k
        )

    elif search_type == "mmr":

        documents = (
            vector_store.max_marginal_relevance_search(
                query=query,
                k=k,
                fetch_k=max(FETCH_K, k),
                lambda_mult=MMR_LAMBDA
            )
        )

    else:

        raise ValueError(
            "Search type must be similarity or mmr."
        )

    return documents


def similarity_search_with_scores(
    query: str,
    k: int = TOP_K
):
    """
    Return documents and their distance scores.
    """

    vector_store = get_vector_store()

    results = vector_store.similarity_search_with_score(
        query=query,
        k=k
    )

    return results
