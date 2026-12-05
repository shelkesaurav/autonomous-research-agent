
import hashlib
import json
import time
import re

from functools import lru_cache

from langchain_chroma import Chroma
from langchain_core.documents import Document


from rag.embeddings import get_embeddings

from config.settings import (
    CHROMA_DB_PATH,
    CHROMA_COLLECTION,
    EMBEDDING_MODEL,
    EMBEDDING_BATCH_SIZE
)


@lru_cache(maxsize=1)
def get_vector_store():
    """
    Initialize and reuse the persistent ChromaDB.
    """

    CHROMA_DB_PATH.mkdir(
        parents=True,
        exist_ok=True
    )

    print("Connecting to ChromaDB...", flush=True)

    vector_store = Chroma(
        collection_name=CHROMA_COLLECTION,
        embedding_function=get_embeddings(),
        persist_directory=str(CHROMA_DB_PATH),
        collection_metadata={
            "hnsw:space": "cosine"
        }
    )

    print("ChromaDB connected.", flush=True)

    return vector_store


def generate_chunk_id(document: Document) -> str:
    """
    Generate a deterministic ID for each chunk.
    """

    data = {
        "source": document.metadata.get("source"),
        "page": document.metadata.get("page"),
        "start_index": document.metadata.get("start_index"),
        "content": document.page_content,
        "embedding_model": EMBEDDING_MODEL
    }

    raw_data = json.dumps(
        data,
        sort_keys=True,
        ensure_ascii=False
    )

    return hashlib.sha256(
        raw_data.encode("utf-8")
    ).hexdigest()



def add_documents_to_store(
    chunks: list[Document]
):
    """
    Add new chunks, skip duplicates,
    and handle Gemini API rate limits.
    """

    vector_store = get_vector_store()

    if not chunks:
        print("No chunks available.")
        return vector_store

    print("Checking existing documents...", flush=True)

    existing_ids = set(
        vector_store.get(include=[])["ids"]
    )

    new_chunks = []
    new_ids = []

    skipped = 0

    for chunk in chunks:

        chunk_id = generate_chunk_id(chunk)

        if chunk_id in existing_ids:
            skipped += 1
            continue

        new_chunks.append(chunk)
        new_ids.append(chunk_id)

        existing_ids.add(chunk_id)

    print(f"Total input chunks: {len(chunks)}")
    print(f"Duplicate chunks skipped: {skipped}")
    print(f"New chunks to index: {len(new_chunks)}")

    if not new_chunks:
        print("No new chunks to index.")
        return vector_store

    total = len(new_chunks)

    for start in range(
        0,
        total,
        EMBEDDING_BATCH_SIZE
    ):

        end = start + EMBEDDING_BATCH_SIZE

        batch_documents = new_chunks[start:end]
        batch_ids = new_ids[start:end]

        # NEW: Automatic retry mechanism
        max_retries = 5

        for attempt in range(max_retries):

            try:

                vector_store.add_documents(
                    documents=batch_documents,
                    ids=batch_ids
                )

                break

            except Exception as error:

                error_message = str(error)

                if (
                    "429" not in error_message
                    and "RESOURCE_EXHAUSTED" not in error_message
                ):
                    raise

                if attempt == max_retries - 1:
                    raise

                match = re.search(
                    r"retry in ([\d.]+)s",
                    error_message
                )

                wait_time = (
                    max(65, float(match.group(1)) + 5)
                    if match
                    else 65
                )

                print("\nGemini API rate limit reached.")
                print(f"Waiting {wait_time:.0f} seconds...")
                print(f"Retry {attempt + 1}/{max_retries - 1}")

                time.sleep(wait_time)

        print(
            f"Indexed {min(end, total)}/{total} chunks",
            flush=True
        )

        # NEW: Delay between batches
        if end < total:

            print(
                "Waiting 20 seconds before next batch...",
                flush=True
            )

            time.sleep(20)

    print("Documents stored successfully.")

    return vector_store



def get_document_count():
    """
    Return the total number of stored chunks.
    """

    vector_store = get_vector_store()

    print("Counting stored documents...", flush=True)

    return vector_store._collection.count()
