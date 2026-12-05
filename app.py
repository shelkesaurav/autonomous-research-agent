import streamlit as st

from pathlib import Path
import hashlib

from config.settings import DOCUMENTS_DIR

from rag.document_loader import load_pdf
from rag.chunking import chunk_documents

from rag.vector_store import (
    add_documents_to_store,
    get_document_count
)

from workflow.persistent_runner import run_persistent_research
from workflow.resume import resume_research

# Page configuration
st.set_page_config(
    page_title="Autonomous AI Research Agent",
    page_icon="🔬",
    layout="wide"
)


# Application title
st.title("🔬 Autonomous AI Research Agent")

st.caption(
    "Powered by Gemini, LangGraph, ChromaDB and Agentic RAG"
)


# Store research results
if "result" not in st.session_state:
    st.session_state.result = None


# Sidebar configuration
with st.sidebar:

    st.header("Research Settings")

    research_mode = st.selectbox(
        "Research Mode",
        ["hybrid", "document", "web"]
    )

    max_iterations = st.slider(
        "Maximum Iterations",
        min_value=1,
        max_value=5,
        value=3
    )

    st.divider()

    st.header("Resume Research")

    thread_id = st.text_input(
        "Enter Research Thread ID"
    )

    resume_button = st.button(
        "Resume Research",
        use_container_width=True
    )



# PDF upload and indexing
st.subheader("Upload Research Documents")

uploaded_files = st.file_uploader(
    "Upload PDF documents",
    type=["pdf"],
    accept_multiple_files=True
)

if st.button("Index Documents"):

    if not uploaded_files:

        st.warning("Please upload at least one PDF.")

    else:

        try:

            with st.spinner("Processing and indexing documents..."):

                documents_dir = Path(DOCUMENTS_DIR)

                documents_dir.mkdir(
                    parents=True,
                    exist_ok=True
                )

                all_chunks = []

                for uploaded_file in uploaded_files:

                    file_data = uploaded_file.getvalue()

                    file_hash = hashlib.sha256(
                        file_data
                    ).hexdigest()[:16]

                    safe_name = Path(
                        uploaded_file.name
                    ).name

                    file_path = documents_dir / (
                        f"{file_hash}_{safe_name}"
                    )

                    # Save uploaded PDF
                    file_path.write_bytes(file_data)

                    # Extract text
                    documents = load_pdf(file_path)

                    if not documents:

                        st.warning(
                            f"No text extracted from {safe_name}"
                        )

                        continue

                    # Split documents into chunks
                    chunks = chunk_documents(documents)

                    all_chunks.extend(chunks)

                    st.write(
                        f"Processed {safe_name}: "
                        f"{len(chunks)} chunks"
                    )

                if all_chunks:

                    before_count = get_document_count()

                    # Generate embeddings and store
                    add_documents_to_store(all_chunks)

                    after_count = get_document_count()

                    st.success(
                        "Documents indexed successfully!"
                    )

                    col1, col2 = st.columns(2)

                    col1.metric(
                        "New Chunks Indexed",
                        after_count - before_count
                    )

                    col2.metric(
                        "Total Indexed Chunks",
                        after_count
                    )

                else:

                    st.warning(
                        "No searchable text was found."
                    )

        except Exception as error:

            st.error(
                f"Document indexing failed: "
                f"{type(error).__name__}"
            )

st.divider()


# Research question
question = st.text_area(
    "Enter your research question",
    placeholder="Compare ReAct and Reflexion...",
    height=120
)


# Start research
if st.button(
    "Start Research",
    type="primary",
    use_container_width=True
):

    if not question.strip():

        st.warning("Please enter a research question.")

    else:

        st.session_state.result = None

        try:

            with st.spinner("Research agents are working..."):

                st.session_state.result = (
                    run_persistent_research(
                        question=question,
                        research_mode=research_mode,
                        max_iterations=max_iterations
                    )
                )

        except Exception as error:

            st.error(
                f"Research execution failed: {type(error).__name__}"
            )


# Resume existing research
if resume_button:

    if not thread_id.strip():

        st.warning("Please enter a thread ID.")

    else:

        st.session_state.result = None

        try:

            with st.spinner("Resuming research..."):

                st.session_state.result = resume_research(
                    thread_id=thread_id
                )

        except ValueError as error:
            st.warning(str(error))

        except Exception as error:
            st.error(
                f"Unable to resume research: {type(error).__name__}"
    )


# Display research results
result = st.session_state.result

if result is not None:

    st.divider()

    status = result["status"]

    if status == "completed":

        st.success("Research completed successfully!")

    elif status == "completed_with_limitations":

        st.warning("Research completed with limitations.")

    elif status == "api_failed":

        st.error(
            "API failure encountered. Research progress saved."
        )

    else:

        st.warning(f"Research status: {status}")


    # Research session information
    st.write("Research Thread ID")

    st.code(result["thread_id"])


    # Research metrics
    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Evidence",
        len(result["evidence"])
    )

    col2.metric(
        "Citations",
        len(result["citations"])
    )

    col3.metric(
        "Iterations",
        result["iteration"]
    )

    col4.metric(
        "Evaluation Score",
        f"{result['evaluation_score']:.1%}"
    )


    # Display final report
    if result["final_report"]:

        st.header("Research Report")

        st.markdown(result["final_report"])

        st.download_button(
            label="Download Research Report",
            data=result["final_report"],
            file_name="research_report.md",
            mime="text/markdown"
        )


    # Display research evidence
    with st.expander("Collected Evidence"):

        for evidence in result["evidence"]:

            st.subheader(
                f"{evidence['source_id']} — {evidence['title']}"
            )

            st.write(evidence["content"])

            st.caption(
                f"Source: {evidence['source']}"
            )

            st.divider()


    # Display research plan
    with st.expander("Research Plan"):

        st.json(result["original_research_plan"])


    # Display search history
    with st.expander("Search Query History"):

        st.write(result["query_history"])


    # Display failure information
    if result.get("failure"):

        with st.expander("Failure Details"):

            st.json(result["failure"])
