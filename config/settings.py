
import os
from pathlib import Path
from dotenv import load_dotenv


# Project root directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Load environment variables
load_dotenv(BASE_DIR / ".env")


# API configuration
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")


# Gemini configuration
GEMINI_MODEL = os.getenv(
    "GEMINI_MODEL",
    "gemini-2.5-flash"
)

EMBEDDING_MODEL = os.getenv(
    "EMBEDDING_MODEL",
    "gemini-embedding-001"
)

# LLM retry configuration

LLM_MAX_ATTEMPTS = int(
    os.getenv("LLM_MAX_ATTEMPTS", "5")
)

LLM_RETRY_INITIAL_DELAY = float(
    os.getenv("LLM_RETRY_INITIAL_DELAY", "5")
)

LLM_RETRY_MAX_DELAY = float(
    os.getenv("LLM_RETRY_MAX_DELAY", "60")
)

LLM_TIMEOUT = float(
    os.getenv("LLM_TIMEOUT", "60")
)

# Chunking configuration
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "1000"))

CHUNK_OVERLAP = int(
    os.getenv("CHUNK_OVERLAP", "200")
)

# ChromaDB configuration
CHROMA_COLLECTION = os.getenv(
    "CHROMA_COLLECTION",
    "research_documents"
)

# Retrieval configuration
TOP_K = int(os.getenv("TOP_K", "4"))

FETCH_K = int(os.getenv("FETCH_K", "20"))

MMR_LAMBDA = float(
    os.getenv("MMR_LAMBDA", "0.5")
)

RETRIEVAL_TYPE = os.getenv(
    "RETRIEVAL_TYPE",
    "mmr"
).lower()

EMBEDDING_BATCH_SIZE = int(
    os.getenv("EMBEDDING_BATCH_SIZE", "20")
)

# Directory configuration
DOCUMENTS_DIR = BASE_DIR / "data" / "documents"

CHROMA_DB_PATH = BASE_DIR / os.getenv(
    "CHROMA_DB_PATH",
    "vector_db"
)


# Validation
if not GOOGLE_API_KEY:
    raise ValueError(
        "GOOGLE_API_KEY is missing in the .env file."
    )

if not 0 <= CHUNK_OVERLAP < CHUNK_SIZE:
    raise ValueError(
        "Chunk overlap must be smaller than chunk size."
    )



# Validation
if TOP_K <= 0:
    raise ValueError("TOP_K must be greater than zero.")

if FETCH_K < TOP_K:
    raise ValueError("FETCH_K must be at least TOP_K.")

if not 0 <= MMR_LAMBDA <= 1:
    raise ValueError("MMR_LAMBDA must be between 0 and 1.")

if RETRIEVAL_TYPE not in ["similarity", "mmr"]:
    raise ValueError("Invalid retrieval type.")

if EMBEDDING_BATCH_SIZE <= 0:
    raise ValueError("Invalid embedding batch size.")


# LLM retry configuration validation

if LLM_MAX_ATTEMPTS < 1:
    raise ValueError(
        "LLM_MAX_ATTEMPTS must be at least 1."
    )

if LLM_RETRY_INITIAL_DELAY <= 0:
    raise ValueError(
        "LLM_RETRY_INITIAL_DELAY must be positive."
    )

if LLM_RETRY_MAX_DELAY < LLM_RETRY_INITIAL_DELAY:
    raise ValueError(
        "LLM_RETRY_MAX_DELAY must be at least "
        "LLM_RETRY_INITIAL_DELAY."
    )

if LLM_TIMEOUT <= 0:
    raise ValueError(
        "LLM_TIMEOUT must be positive."
    )
    
    # --------------------------------------------------
# Research checkpoint configuration
# --------------------------------------------------

CHECKPOINT_DB_PATH = BASE_DIR / os.getenv(
    "CHECKPOINT_DB_PATH",
    "checkpoints/research_checkpoints.db"
)