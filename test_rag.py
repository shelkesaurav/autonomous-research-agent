
from generation.rag_answer import generate_rag_answer

from rag.vector_store import get_document_count

from config.settings import (
    TOP_K,
    RETRIEVAL_TYPE
)


def main():

    print("=" * 60)
    print("AUTONOMOUS AI RESEARCH AGENT")
    print("Stage 4: RAG Question Answering")
    print("=" * 60)

    count = get_document_count()

    print(f"\nStored chunks: {count}")

    if count == 0:
        print("Vector database is empty.")
        print("Run python index_documents.py first.")
        return

    print(f"Top K: {TOP_K}")
    print(f"Retrieval method: {RETRIEVAL_TYPE}")

    print("\nType 'exit' to stop the application.")

    while True:

        question = input(
            "\nEnter your research question: "
        ).strip()

        if question.lower() in ["exit", "quit"]:
            print("Research session ended.")
            break

        if not question:
            print("Please enter a valid question.")
            continue

        try:

            print("\nRetrieving research evidence...")

            result = generate_rag_answer(question)

            print("\n" + "=" * 60)
            print("GENERATED ANSWER")
            print("=" * 60)

            print(result["answer"])

            print("\n" + "=" * 60)
            print("CITED SOURCES")
            print("=" * 60)

            if not result["sources"]:
                print("No sources cited.")

            for source in result["sources"]:

                print(
                    f"\n[{source['source_id']}] "
                    f"{source['source']}"
                )

                print(f"Page: {source['page']}")

                print(
                    f"Chunk ID: {source['chunk_id']}"
                )

                print(
                    f"Evidence: "
                    f"{source['content'][:300]}..."
                )

            print("\nRetrieved chunks:",
                  len(result["retrieved_chunks"]))

            if result["citation_valid"]:
                print("Citation format validation: PASSED")
            else:
                print("Citation format validation: WARNING")
                print("Review missing or invalid citations.")

        except Exception as error:

            print(f"\nError: {error}")


if __name__ == "__main__":
    main()
