
import hashlib

from config.settings import TOP_K, RETRIEVAL_TYPE

from workflow.state import (
    ResearchState,
    ResearchEvidence
)

from tools.document_search import search_documents
from tools.web_search import search_web


WEB_MAX_RESULTS = 3


def generate_evidence_key(
    evidence: ResearchEvidence
) -> str:
    """Generate a unique fingerprint for evidence."""

    content = " ".join(
        evidence["content"].split()
    ).lower()

    return hashlib.sha256(
        content.encode("utf-8")
    ).hexdigest()


def researcher_agent(state: ResearchState) -> dict:
    """Collect evidence for each planned research task."""

    print("\n[RESEARCHER AGENT] Starting research...")

    research_mode = state["research_mode"]
    research_plan = state["research_plan"]

    if not research_plan:
        raise ValueError(
            "Research plan is empty. Run the planner first."
        )

    if state["iteration"] >= state["max_iterations"]:
        raise ValueError(
            "Maximum research iterations reached."
        )

    # Preserve existing evidence and errors

    evidence: list[ResearchEvidence] = list(
        state["evidence"]
    )

    errors = list(state["errors"])

    existing_keys = {
        generate_evidence_key(item)
        for item in evidence
    }

    initial_count = len(evidence)

    next_source_number = max(
        (
            int(item["source_id"][1:])
            for item in evidence
        ),
        default=0
    ) + 1

    def add_evidence(item: ResearchEvidence):
        """Add evidence if it is not a duplicate."""

        nonlocal next_source_number

        key = generate_evidence_key(item)

        if key in existing_keys:
            return

        item["source_id"] = f"S{next_source_number}"

        evidence.append(item)
        existing_keys.add(key)

        next_source_number += 1

    print(f"Research mode: {research_mode}")
    print(f"Research tasks: {len(research_plan)}")

    # Process each research task

    for task in research_plan:

        task_id = task["task_id"]
        query = task["search_query"]

        print("\n" + "-" * 60)
        print(f"[TASK {task_id}] {task['question']}")
        print(f"Search query: {query}")

        # -----------------------------------------
        # Document research
        # -----------------------------------------

        if research_mode in ("document", "hybrid"):

            try:

                document_results = search_documents(
                    query=query,
                    k=TOP_K,
                    search_type=RETRIEVAL_TYPE
                )

                for result in document_results:

                    content = result["content"].strip()

                    if not content:
                        continue

                    item: ResearchEvidence = {
                        "source_id": "",
                        "task_id": task_id,
                        "source_type": "document",

                        "title": result["source"],
                        "content": content,

                        "source": result["source"],
                        "url": None,
                        "page": result.get("page"),
                        "chunk_id": result.get("chunk_id")
                    }

                    add_evidence(item)

                print(
                    f"[DOCUMENT SEARCH] Retrieved "
                    f"{len(document_results)} chunks."
                )

            except Exception as error:

                message = (
                    f"{task_id} document search failed: "
                    f"{type(error).__name__}"
                )

                errors.append(message)
                print(f"[ERROR] {message}")

        # -----------------------------------------
        # Web research
        # -----------------------------------------

        if research_mode in ("web", "hybrid"):

            try:

                web_results = search_web(
                    query=query,
                    max_results=WEB_MAX_RESULTS,
                    search_depth="basic"
                )

                for result in web_results:

                    content = result["content"].strip()

                    if not content:
                        continue

                    item: ResearchEvidence = {
                        "source_id": "",
                        "task_id": task_id,
                        "source_type": "web",

                        "title": result["title"],
                        "content": content,

                        "source": result["url"],
                        "url": result["url"],
                        "page": None,
                        "chunk_id": None
                    }

                    add_evidence(item)

            except Exception as error:

                message = (
                    f"{task_id} web search failed: "
                    f"{type(error).__name__}"
                )

                errors.append(message)
                print(f"[ERROR] {message}")

    # -----------------------------------------
    # Research summary
    # -----------------------------------------

    new_evidence_count = len(evidence) - initial_count

    document_count = sum(
        item["source_type"] == "document"
        for item in evidence
    )

    web_count = sum(
        item["source_type"] == "web"
        for item in evidence
    )

    print("\n" + "=" * 60)
    print("[RESEARCHER AGENT] Research completed")
    print("=" * 60)

    print(f"New evidence: {new_evidence_count}")
    print(f"Document evidence: {document_count}")
    print(f"Web evidence: {web_count}")
    print(f"Total unique evidence: {len(evidence)}")
    print(f"Errors: {len(errors)}")

    return {
        "evidence": evidence,
        "iteration": state["iteration"] + 1,
        "status": (
            "researched" if evidence
            else "research_failed"
        ),
        "errors": errors
    }
