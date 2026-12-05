
# Autonomous AI Research Agent

An intelligent multi-agent research application that automates
research planning, document retrieval, web searching, evidence
evaluation, query refinement, and report generation using
Agentic RAG.

## Overview

The Autonomous AI Research Agent combines Large Language Models,
Retrieval-Augmented Generation (RAG), and multi-agent workflows
to generate structured research reports with source citations.

The application supports iterative research, persistent
checkpointing, API failure handling, and document indexing
through an interactive Streamlit interface.

## Key Features

- Autonomous research planning
- Multi-agent orchestration using LangGraph
- Gemini LLM integration
- Retrieval-Augmented Generation (RAG)
- Persistent ChromaDB vector database
- PDF upload and automatic document indexing
- Duplicate chunk prevention using SHA-256
- Semantic search and MMR retrieval
- Real-time web search using Tavily
- Iterative query refinement
- Evidence evaluation and filtering
- Structured research reports with citations
- Markdown report downloads
- Automatic API retry mechanism
- SQLite-based research checkpointing
- Recovery from eligible API failures
- Interactive Streamlit interface

## Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python 3.12 |
| Large Language Model | Google Gemini |
| Embedding Model | gemini-embedding-001 |
| Agent Orchestration | LangGraph |
| LLM Framework | LangChain |
| Vector Database | ChromaDB |
| Web Search | Tavily API |
| Document Processing | PyMuPDF |
| Text Splitting | RecursiveCharacterTextSplitter |
| Checkpoint Database | SQLite |
| Retry Mechanism | Tenacity |
| User Interface | Streamlit |
| Version Control | Git and GitHub |

## System Architecture

```mermaid
flowchart TD
    A[User Research Question] --> B[Streamlit Interface]
    B --> C[Planner Agent]
    C --> D[Researcher Agent]
    D --> E[Document Retrieval]
    D --> F[Web Search]
    E --> G[ChromaDB]
    F --> H[Tavily API]
    G --> I[Collected Evidence]
    H --> I
    I --> J[Evaluator Agent]
    J --> K{Continue Research?}
    K -->|Refine| L[Refiner Agent]
    L --> D
    K -->|Stop| M[Writer Agent]
    M --> N[Research Report]
    N --> O[Display and Download]
```

Research workflow state is persisted using SQLite checkpoints.

## Research Agents

### Planner Agent

Breaks a complex research question into smaller research
tasks and generates relevant search queries.

### Researcher Agent

Collects evidence from uploaded documents, the vector database,
and web search results.

### Evaluator Agent

Evaluates evidence quality, relevance, coverage, and
remaining information gaps.

### Refiner Agent

Generates improved search queries when the collected
evidence is insufficient.

### Writer Agent

Generates a structured research report using retained
evidence and source citations.

## Research Modes

| Mode | Description |
|---|---|
| Document | Research using indexed local documents |
| Web | Research using online sources |
| Hybrid | Combines document retrieval and web search |

## Project Structure

```text
autonomous-research-agent/
|
|-- agents/
|   |-- planner.py
|   |-- researcher.py
|   |-- evaluator.py
|   |-- refiner.py
|   |-- writer.py
|
|-- config/
|   |-- settings.py
|   |-- llm.py
|
|-- rag/
|   |-- document_loader.py
|   |-- chunking.py
|   |-- embeddings.py
|   |-- vector_store.py
|   |-- retriever.py
|
|-- tools/
|   |-- web_search.py
|   |-- document_search.py
|
|-- workflow/
|   |-- state.py
|   |-- graph.py
|   |-- routing.py
|   |-- session.py
|   |-- checkpoint.py
|   |-- persistent_runner.py
|   |-- recovery.py
|   |-- resume.py
|
|-- generation/
|   |-- report_generator.py
|   |-- rag_answer.py
|   |-- evidence_filter.py
|
|-- utils/
|   |-- retry.py
|   |-- exceptions.py
|   |-- failure_handler.py
|   |-- agent_executor.py
|   |-- helpers.py
|
|-- data/
|   |-- documents/
|
|-- app.py
|-- requirements.txt
|-- .env.example
|-- .gitignore
|-- README.md
```

## Installation

### 1. Clone the repository

Clone this repository using its GitHub URL and open
the project directory.

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate on Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Activate on Linux or macOS:

```bash
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 4. Configure environment variables

Create a `.env` file in the project root.

```env
GOOGLE_API_KEY=your_google_api_key
TAVILY_API_KEY=your_tavily_api_key

GEMINI_MODEL=gemini-2.5-flash
EMBEDDING_MODEL=gemini-embedding-001

CHUNK_SIZE=1000
CHUNK_OVERLAP=200

CHROMA_DB_PATH=./vector_db
CHROMA_COLLECTION=research_documents

TOP_K=4
FETCH_K=20
MMR_LAMBDA=0.5
RETRIEVAL_TYPE=mmr

EMBEDDING_BATCH_SIZE=20

LLM_MAX_ATTEMPTS=5
LLM_RETRY_INITIAL_DELAY=5
LLM_RETRY_MAX_DELAY=60
LLM_TIMEOUT=60

CHECKPOINT_DB_PATH=checkpoints/research_checkpoints.db
```

Never commit real API keys to GitHub.

### 5. Run the application

```bash
python -m streamlit run app.py
```

Open:

http://localhost:8501

## How to Use

1. Upload PDF research documents.
2. Click Index Documents.
3. Select a research mode.
4. Set the maximum research iterations.
5. Enter a research question.
6. Click Start Research.
7. Review the generated report and citations.
8. Download the report in Markdown format.

## Agentic AI Design Patterns

The project implements the following agentic AI patterns:

- Planning: Decomposing complex research questions.
- Tool Use: Retrieving documents and searching the web.
- Reflection: Evaluating evidence and refining queries.
- Multi-Agent Collaboration: Coordinating specialized agents.
- Iterative Reasoning: Repeating research until a stopping
  condition is reached.

## Error Handling and Recovery

The application includes:

- Automatic retries for temporary API failures.
- Exponential backoff for supported retryable errors.
- Persistent SQLite research checkpoints.
- Unique research thread IDs.
- Recovery from eligible interrupted research sessions.
- Graceful failure handling.

Completed research sessions cannot be resumed using
the API failure recovery mechanism.

## Testing and Validation

The project has been tested for:

- Gemini connectivity
- Document extraction and chunking
- Embedding generation
- Persistent vector storage
- Similarity and MMR retrieval
- Multi-agent workflow execution
- Evidence evaluation and query refinement
- API retry and failure routing
- Checkpoint persistence
- Checkpoint recovery using mocked failures
- PDF upload and indexing
- Duplicate chunk prevention
- Research report generation
- Streamlit interface integration

Live research execution has been validated in document,
web, and hybrid modes.

## Limitations

- API usage is subject to provider quotas and availability.
- Research reports may contain inaccurate information.
- Evaluation scores are LLM-based assessments, not
  independently verified accuracy measurements.
- Scanned PDFs without extractable text require OCR,
  which is not currently implemented.
- Uploaded documents share a common vector collection.
- Live API failure recovery has not been fully validated.
- The application is designed as a local, single-user
  portfolio project.

## Future Enhancements

- User authentication
- User-specific document collections
- OCR support
- Research history dashboard
- Advanced observability
- Cloud deployment
- Concurrent research execution

## Learning Outcomes

This project demonstrates practical implementation of:

- Generative AI
- Agentic AI
- Retrieval-Augmented Generation
- Multi-agent systems
- Prompt engineering
- Vector databases
- LLM tool integration
- Workflow orchestration
- Persistent state management
- API resilience
- AI application development

## Author

Saurav Shelke

Computer Engineering Graduate |
AI, Machine Learning and Generative AI Developer
