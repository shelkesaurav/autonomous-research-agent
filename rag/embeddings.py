
from functools import lru_cache

from langchain_google_genai import (
    GoogleGenerativeAIEmbeddings
)

from langchain_core.documents import Document

from config.settings import (
    GOOGLE_API_KEY,
    EMBEDDING_MODEL,
    EMBEDDING_BATCH_SIZE
)


@lru_cache(maxsize=1)
def get_embeddings():
    """
    Initialize and reuse the Gemini embedding model.
    """

    return GoogleGenerativeAIEmbeddings(
        model=EMBEDDING_MODEL,
        google_api_key=GOOGLE_API_KEY
    )


def generate_embeddings(
    chunks: list[Document],
    batch_size: int = EMBEDDING_BATCH_SIZE
) -> list[list[float]]:

    if batch_size <= 0:
        raise ValueError(
            "Batch size must be greater than zero."
        )

    if not chunks:
        return []

    embeddings = get_embeddings()

    texts = [
        chunk.page_content
        for chunk in chunks
    ]

    all_vectors = []

    for start in range(0, len(texts), batch_size):

        batch = texts[start:start + batch_size]

        vectors = embeddings.embed_documents(batch)

        all_vectors.extend(vectors)

        print(
            f"Embedded {len(all_vectors)}"
            f"/{len(texts)} chunks"
        )

    return all_vectors


def embed_query(query: str) -> list[float]:

    if not query.strip():
        raise ValueError("Query cannot be empty.")

    return get_embeddings().embed_query(query)
