
from rag.retriever import (
    retrieve_documents,
    similarity_search_with_scores
)

from rag.vector_store import get_document_count


def main():

    print("=" * 60)
    print("AUTONOMOUS AI RESEARCH AGENT")
    print("Document Retrieval Testing")
    print("=" * 60)

    count = get_document_count()

    print(f"\nTotal stored chunks: {count}")

    if count == 0:
        print("Please index documents first.")
        return

    query = "How does ReAct combine reasoning and acting?"

    print(f"\nResearch Question: {query}")

    # Test 1: Similarity Search

    print("\n" + "=" * 60)
    print("TEST 1: SIMILARITY SEARCH")
    print("=" * 60)

    results = similarity_search_with_scores(
        query=query,
        k=4
    )

    for i, (document, score) in enumerate(results, 1):

        print(f"\nResult {i}")

        print(f"Source: {document.metadata.get('source')}")
        print(f"Page: {document.metadata.get('page')}")
        print(f"Distance: {score:.4f}")

        print("\nContent:")
        print(document.page_content[:500])

        print("-" * 60)

    # Test 2: MMR Search

    print("\n" + "=" * 60)
    print("TEST 2: MMR SEARCH")
    print("=" * 60)

    results = retrieve_documents(
        query=query,
        k=4,
        search_type="mmr"
    )

    for i, document in enumerate(results, 1):

        print(f"\nResult {i}")

        print(f"Source: {document.metadata.get('source')}")
        print(f"Page: {document.metadata.get('page')}")

        print("\nContent:")
        print(document.page_content[:500])

        print("-" * 60)

    print("\nRetrieval testing completed!")


if __name__ == "__main__":
    main()
