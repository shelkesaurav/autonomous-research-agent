
from copy import deepcopy
from unittest.mock import patch

from workflow.state import create_initial_state

from agents.researcher import (
    researcher_agent,
    generate_evidence_key
)


# ==========================================
# SAMPLE RESEARCH DATA
# ==========================================

def create_test_state(mode="hybrid"):

    state = create_initial_state(
        question="Compare ReAct and Reflexion",
        research_mode=mode,
        max_iterations=3
    )

    state["research_plan"] = [
        {
            "task_id": "T1",
            "question": "What is ReAct?",
            "search_query": "ReAct framework architecture"
        }
    ]

    state["status"] = "planned"

    return state


def create_document_result(content, chunk_id=1):

    return {
        "source_id": "S1",
        "source": "sample.pdf",
        "page": 1,
        "chunk_id": chunk_id,
        "content": content
    }


def create_web_result(content, url):

    return {
        "title": "Sample research article",
        "url": url,
        "content": content,
        "score": 0.95,
        "source_type": "web"
    }


def create_first_iteration():

    state = create_test_state()

    document_results = [

        create_document_result(
            "ReAct combines reasoning and acting.",
            chunk_id=1
        ),

        create_document_result(
            "ReAct uses environment observations.",
            chunk_id=2
        )
    ]

    web_results = [

        create_web_result(
            "Reflexion learns through verbal feedback.",
            "https://example.com/reflexion"
        )
    ]

    with patch(
        "agents.researcher.search_documents",
        return_value=document_results
    ), patch(
        "agents.researcher.search_web",
        return_value=web_results
    ):

        result = researcher_agent(state)

    state.update(result)

    assert state["iteration"] == 1
    assert len(state["evidence"]) == 3

    return state


# ==========================================
# TEST 1: EVIDENCE ACCUMULATION
# ==========================================

def test_evidence_accumulation():

    state = create_first_iteration()

    old_evidence = deepcopy(state["evidence"])

    state["research_plan"] = [
        {
            "task_id": "R2_T1",
            "question": "How does Reflexion use memory?",
            "search_query": "Reflexion episodic memory"
        }
    ]

    document_results = [

        # Duplicate evidence

        create_document_result(
            "ReAct combines reasoning and acting.",
            chunk_id=1
        ),

        # New evidence

        create_document_result(
            "Reflexion stores feedback in episodic memory.",
            chunk_id=3
        )
    ]

    web_results = [

        # Duplicate evidence

        create_web_result(
            "Reflexion learns through verbal feedback.",
            "https://example.com/reflexion"
        ),

        # New evidence

        create_web_result(
            "Reflexion improves through repeated attempts.",
            "https://example.com/reflexion-memory"
        )
    ]

    with patch(
        "agents.researcher.search_documents",
        return_value=document_results
    ), patch(
        "agents.researcher.search_web",
        return_value=web_results
    ):

        result = researcher_agent(state)

    state.update(result)

    assert len(state["evidence"]) == 5

    assert state["evidence"][:3] == old_evidence

    assert state["iteration"] == 2

    assert not state["errors"]

    print("\nPrevious evidence: 3")
    print("Retrieved evidence: 4")
    print("Duplicates skipped: 2")
    print("New evidence added: 2")
    print("Total unique evidence: 5")

    print("[PASSED] Evidence accumulation")


# ==========================================
# TEST 2: DUPLICATE DETECTION
# ==========================================

def test_duplicate_detection():

    state = create_test_state("document")

    document_results = [

        create_document_result(
            "ReAct combines reasoning and acting."
        ),

        create_document_result(
            "  REACT combines   reasoning and acting. "
        ),

        create_document_result(
            "ReAct combines reasoning and acting."
        )
    ]

    with patch(
        "agents.researcher.search_documents",
        return_value=document_results
    ), patch(
        "agents.researcher.search_web"
    ) as mock_web:

        result = researcher_agent(state)

        mock_web.assert_not_called()

    assert len(result["evidence"]) == 1

    print("[PASSED] Duplicate detection")


# ==========================================
# TEST 3: CITATION ID CONTINUITY
# ==========================================

def test_source_id_continuity():

    state = create_first_iteration()

    state["research_plan"] = [
        {
            "task_id": "R2_T1",
            "question": "Explain Reflexion memory",
            "search_query": "Reflexion memory mechanism"
        }
    ]

    with patch(
        "agents.researcher.search_documents",
        return_value=[
            create_document_result(
                "Reflexion uses episodic memory."
            )
        ]
    ), patch(
        "agents.researcher.search_web",
        return_value=[
            create_web_result(
                "Reflection helps guide future attempts.",
                "https://example.com/memory"
            )
        ]
    ):

        result = researcher_agent(state)

    source_ids = [
        item["source_id"]
        for item in result["evidence"]
    ]

    assert source_ids == [
        "S1", "S2", "S3", "S4", "S5"
    ]

    assert len(source_ids) == len(set(source_ids))

    assert result["evidence"][3]["task_id"] == "R2_T1"

    assert result["evidence"][4]["task_id"] == "R2_T1"

    print(f"\nSource IDs: {source_ids}")

    print("[PASSED] Citation ID continuity")


# ==========================================
# TEST 4: ITERATION TRACKING
# ==========================================

def test_iteration_tracking():

    state = create_test_state("document")

    for iteration in range(1, 4):

        state["research_plan"] = [
            {
                "task_id": f"T{iteration}",
                "question": "Research test question",
                "search_query": f"Research query {iteration}"
            }
        ]

        with patch(
            "agents.researcher.search_documents",
            return_value=[
                create_document_result(
                    f"Unique evidence for iteration {iteration}"
                )
            ]
        ):

            result = researcher_agent(state)

        state.update(result)

        assert state["iteration"] == iteration

        assert len(state["evidence"]) == iteration

        print(
            f"Iteration: {state['iteration']} | "
            f"Evidence: {len(state['evidence'])}"
        )

    print("[PASSED] Iteration tracking")


# ==========================================
# TEST 5: STATE PRESERVATION
# ==========================================

def test_state_preservation():

    state = create_first_iteration()

    original_state = deepcopy(state)

    with patch(
        "agents.researcher.search_documents",
        return_value=[
            create_document_result(
                "Additional research evidence."
            )
        ]
    ), patch(
        "agents.researcher.search_web",
        return_value=[]
    ):

        result = researcher_agent(state)

    assert state == original_state

    assert len(result["evidence"]) == 4

    assert result["iteration"] == 2

    print("[PASSED] State preservation")


# ==========================================
# TEST 6: RESEARCH MODE PROTECTION
# ==========================================

def test_research_mode_protection():

    for mode in ("document", "web", "hybrid"):

        state = create_test_state(mode)

        with patch(
            "agents.researcher.search_documents",
            return_value=[
                create_document_result(
                    "Document research evidence."
                )
            ]
        ) as mock_document, patch(
            "agents.researcher.search_web",
            return_value=[
                create_web_result(
                    "Web research evidence.",
                    "https://example.com/research"
                )
            ]
        ) as mock_web:

            result = researcher_agent(state)

            if mode == "document":

                mock_document.assert_called_once()
                mock_web.assert_not_called()

                expected_types = {"document"}

            elif mode == "web":

                mock_document.assert_not_called()
                mock_web.assert_called_once()

                expected_types = {"web"}

            else:

                mock_document.assert_called_once()
                mock_web.assert_called_once()

                expected_types = {"document", "web"}

        actual_types = {
            item["source_type"]
            for item in result["evidence"]
        }

        assert actual_types == expected_types

        print(
            f"Mode: {mode} | "
            f"Sources: {sorted(actual_types)}"
        )

    print("[PASSED] Research mode protection")


# ==========================================
# TEST 7: MAXIMUM ITERATION PROTECTION
# ==========================================

def test_maximum_iteration():

    state = create_test_state()

    state["iteration"] = state["max_iterations"]

    with patch(
        "agents.researcher.search_documents"
    ) as mock_document, patch(
        "agents.researcher.search_web"
    ) as mock_web:

        try:

            researcher_agent(state)

        except ValueError:

            mock_document.assert_not_called()
            mock_web.assert_not_called()

            print("[PASSED] Maximum iteration protection")

            return

    raise AssertionError(
        "Expected ValueError was not raised."
    )


# ==========================================
# TEST 8: SEARCH FAILURE HANDLING
# ==========================================

def test_search_failure():

    state = create_first_iteration()

    old_evidence = deepcopy(state["evidence"])

    with patch(
        "agents.researcher.search_documents",
        side_effect=RuntimeError("Document search failed")
    ), patch(
        "agents.researcher.search_web",
        side_effect=RuntimeError("Web search failed")
    ):

        result = researcher_agent(state)

    assert result["evidence"] == old_evidence

    assert len(result["errors"]) == 2

    assert result["iteration"] == 2

    print(f"Preserved evidence: {len(result['evidence'])}")

    print(f"Recorded errors: {len(result['errors'])}")

    print("[PASSED] Search failure handling")


# ==========================================
# TEST RUNNER
# ==========================================

def main():

    print("=" * 60)
    print("AUTONOMOUS AI RESEARCH AGENT")
    print("Stage 6.3: Evidence Accumulation Testing")
    print("=" * 60)

    tests = [

        test_evidence_accumulation,

        test_duplicate_detection,

        test_source_id_continuity,

        test_iteration_tracking,

        test_state_preservation,

        test_research_mode_protection,

        test_maximum_iteration,

        test_search_failure
    ]

    passed = 0
    failed = 0

    for test in tests:

        print("\n" + "-" * 60)
        print(f"TEST: {test.__name__}")
        print("-" * 60)

        try:

            test()

            passed += 1

        except Exception as error:

            failed += 1

            print(f"[FAILED] {test.__name__}")
            print(f"Error: {error}")

    print("\n" + "=" * 60)
    print("EVIDENCE ACCUMULATION TEST SUMMARY")
    print("=" * 60)

    print(f"Total tests: {len(tests)}")
    print(f"Passed: {passed}")
    print(f"Failed: {failed}")

    print(
        f"Success rate: "
        f"{passed / len(tests) * 100:.2f}%"
    )

    if failed:

        raise SystemExit(1)

    print("\nAll evidence accumulation tests passed!")


if __name__ == "__main__":
    main()
