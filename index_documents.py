
from rag.document_loader import load_documents
from rag.chunking import chunk_documents

from rag.vector_store import (
    add_documents_to_store,
    get_document_count
)


def main():

    print("=" * 60)
    print("AUTONOMOUS AI RESEARCH AGENT")
    print("Document Indexing Pipeline")
    print("=" * 60)

    print("\nSTEP 1: Loading documents...\n")

    documents = load_documents()

    if not documents:
        print("No documents found.")
        return

    print(f"\nDocument objects: {len(documents)}")


    print("\nSTEP 2: Creating chunks...\n")

    chunks = chunk_documents(documents)

    print(f"Total chunks: {len(chunks)}")

    if not chunks:
        print("No chunks found.")
        return


    print("\nSTEP 3: Indexing into ChromaDB...\n")

    add_documents_to_store(chunks)


    print("\nSTEP 4: Verifying database...\n")

    total = get_document_count()

    print(f"Total stored chunks: {total}")

    print("\nDocument indexing completed!")


if __name__ == "__main__":
    main()
