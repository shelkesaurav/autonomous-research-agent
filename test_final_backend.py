
from workflow.persistent_runner import run_persistent_research
from workflow.recovery import recover_research_state


def main():

    print("=" * 60)
    print("FINAL BACKEND SMOKE TEST")
    print("=" * 60)

    result = run_persistent_research(
        question=(
            "Compare ReAct and Reflexion in terms of "
            "architecture, reasoning and feedback mechanisms."
        ),
        research_mode="hybrid",
        max_iterations=2
    )

    print("\n" + "=" * 60)
    print("FINAL RESULT")
    print("=" * 60)

    print("Thread ID:", result["thread_id"])
    print("Status:", result["status"])
    print("Iterations:", result["iteration"])
    print("Evidence:", len(result["evidence"]))
    print("Evaluation score:", result["evaluation_score"])
    print("Stop reason:", result["stop_reason"])

    if result["status"] == "api_failed":

        print("\nAPI failure encountered.")
        print("Failure:", result["failure"])
        print("Research progress has been saved.")
        return

    print("\nFINAL REPORT:\n")
    print(result["final_report"])

    print("\nCITATIONS:")
    print(result["citations"])

    saved_state = recover_research_state(
        thread_id=result["thread_id"]
    )

    assert saved_state == result, "Checkpoint mismatch."

    assert result["status"] in (
        "completed",
        "completed_with_limitations"
    ), "Research did not complete successfully."

    assert result["evidence"], "No evidence collected."

    assert result["final_report"].strip(), "Report is empty."

    assert result["citations"], "No citations generated."

    print("\n" + "=" * 60)
    print("FINAL BACKEND SMOKE TEST: PASSED")
    print("=" * 60)


if __name__ == "__main__":
    main()
