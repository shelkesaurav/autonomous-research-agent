
from workflow.state import (
    ResearchState,
    ResearchEvidence
)


def filter_evidence(
    state: ResearchState
) -> list[ResearchEvidence]:
    """
    Exclude weak evidence from report generation.

    Preserve original evidence and source IDs.
    """

    evidence = state["evidence"]

    weak_ids = set(
        state.get("weak_source_ids", [])
    )

    useful_ids = set(
        state.get("useful_source_ids", [])
    )

    valid_ids = {
        item["source_id"]
        for item in evidence
    }

    # Validate evaluator classifications

    invalid_ids = (
        weak_ids | useful_ids
    ) - valid_ids

    if invalid_ids:

        raise ValueError(
            f"Invalid evidence source IDs: "
            f"{sorted(invalid_ids)}"
        )

    # Weak classification takes priority

    conflicting_ids = weak_ids & useful_ids

    if conflicting_ids:

        print(
            "[EVIDENCE FILTER] Conflicting "
            "classifications detected: "
            f"{sorted(conflicting_ids)}"
        )

    # Exclude weak sources

    filtered_evidence = [

        item

        for item in evidence

        if item["source_id"] not in weak_ids

    ]

    # Prioritize useful sources while retaining
    # unclassified evidence

    filtered_evidence.sort(

        key=lambda item: (
            item["source_id"] not in useful_ids
        )

    )

    print("\n[EVIDENCE FILTER] Filtering completed")

    print(f"Original evidence: {len(evidence)}")

    print(
        f"Useful sources: "
        f"{len(useful_ids - weak_ids)}"
    )

    print(
        f"Weak sources excluded: "
        f"{len(evidence) - len(filtered_evidence)}"
    )

    print(
        f"Retained evidence: "
        f"{len(filtered_evidence)}"
    )

    return filtered_evidence
