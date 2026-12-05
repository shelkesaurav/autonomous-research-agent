
import chromadb
import tempfile

print("ChromaDB version:", chromadb.__version__)

temp_dir = tempfile.mkdtemp(prefix="chroma_test_")

print("Test directory:", temp_dir)

print("Initializing ChromaDB...")

client = chromadb.PersistentClient(
    path=temp_dir
)

print("Creating collection...")

collection = client.get_or_create_collection(
    name="test_collection"
)

print("Adding test documents...")

collection.add(
    ids=["doc1", "doc2"],
    documents=[
        "Artificial Intelligence",
        "Machine Learning"
    ],
    embeddings=[
        [0.1, 0.2, 0.3],
        [0.4, 0.5, 0.6]
    ]
)

print("Testing count...")

print("Total documents:", collection.count())

print("Testing retrieval...")

results = collection.query(
    query_embeddings=[[0.1, 0.2, 0.3]],
    n_results=1
)

print(results)

print("ChromaDB test successful!")
