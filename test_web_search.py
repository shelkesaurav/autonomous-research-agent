
from tools.web_search import search_web


def main():

    print("=" * 60)
    print("AUTONOMOUS AI RESEARCH AGENT")
    print("Stage 5.3: Web Search Testing")
    print("=" * 60)

    query = input(
        "\nEnter your research query: "
    ).strip()

    results = search_web(
        query=query,
        max_results=5,
        search_depth="basic"
    )

    print("\n" + "=" * 60)
    print("WEB SEARCH RESULTS")
    print("=" * 60)

    if not results:
        print("No web results found.")
        return

    for index, result in enumerate(results, start=1):

        print(f"\nResult {index}")

        print(f"Title: {result['title']}")
        print(f"URL: {result['url']}")
        print(f"Score: {result['score']:.4f}")
        print(f"Source Type: {result['source_type']}")

        print("\nContent:")
        print(result["content"][:500])

        print("-" * 60)

    # Validate web search results

    assert 1 <= len(results) <= 5

    for result in results:

        assert result["title"]
        assert result["url"].startswith(
            ("http://", "https://")
        )
        assert result["content"]
        assert result["source_type"] == "web"

    print(f"\nTotal web results: {len(results)}")

    print("\nWeb search validation: PASSED")

    print("\nWeb search testing completed!")


if __name__ == "__main__":
    main()
