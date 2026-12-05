
from rag.document_loader import load_documents
from rag.chunking import chunk_documents
from rag.embeddings import (
    generate_embeddings,
    embed_query
)


def main():

    print("=" * 60)
    print("AUTONOMOUS AI RESEARCH AGENT")
    print("Stage 3: Document Ingestion Test")
    print("=" * 60)


    # Step 1: Load documents
    print("\nSTEP 1: Loading documents...\n")

    documents = load_documents()

    print(
        f"\nTotal document objects: {len(documents)}"
    )

    if not documents:
        print("No readable documents found.")
        print("Add PDFs or TXT files to data/documents/")
        return


    # Step 2: Display sample document
    print("\nSTEP 2: Sample document\n")

    print("Metadata:")
    print(documents[0].metadata)

    print("\nExtracted text:")
    print(documents[0].page_content[:500])


    # Step 3: Chunk documents
    print("\nSTEP 3: Chunking documents...\n")

    chunks = chunk_documents(documents)

    print(f"Total chunks created: {len(chunks)}")

    if not chunks:
        print("No chunks generated.")
        return

    print("\nSample chunk:")
    print(chunks[0].page_content)

    print("\nChunk metadata:")
    print(chunks[0].metadata)


    # Step 4: Generate embeddings
    print("\nSTEP 4: Generating embeddings...\n")

    # Test only the first five chunks to save API quota
    sample_chunks = chunks[:5]

    vectors = generate_embeddings(sample_chunks)

    print(f"\nTotal embeddings: {len(vectors)}")

    print(
        f"Embedding dimensions: {len(vectors[0])}"
    )

    print("\nFirst 10 embedding values:")
    print(vectors[0][:10])


    # Step 5: Test query embedding
    print("\nSTEP 5: Testing query embedding...\n")

    query = "What is Agentic AI?"

    query_vector = embed_query(query)

    print(f"Query: {query}")

    print(
        f"Query dimensions: {len(query_vector)}"
    )


    # Validate embedding compatibility
    assert len(vectors) == len(sample_chunks)

    assert all(
        len(vector) == len(query_vector)
        for vector in vectors
    )


    print("\n" + "=" * 60)
    print("Stage 3 completed successfully!")
    print("=" * 60)


if __name__ == "__main__":
    main()
