import argparse
from langchain_core.messages import HumanMessage
from agent.graph import graph, set_search_directory


def main() -> None:
    """Run the research agent from the command line with local directory search."""
    parser = argparse.ArgumentParser(description="Run the LangGraph research agent with local file search")
    parser.add_argument("question", help="Research question")
    parser.add_argument(
        "--dir",
        type=str,
        required=True,
        help="Directory to search in for local files",
    )
    parser.add_argument(
        "--initial-queries",
        type=int,
        default=3,
        help="Number of initial search queries",
    )
    parser.add_argument(
        "--max-loops",
        type=int,
        default=2,
        help="Maximum number of research loops",
    )
    parser.add_argument(
        "--reasoning-model",
        default="llama-3.3-70b-versatile",
        help="Model for reasoning (default: llama-3.3-70b-versatile)",
    )
    args = parser.parse_args()

    # Initialize the local search engine with the specified directory
    try:
        set_search_directory(args.dir)
        print(f"Initialized local search in directory: {args.dir}")
    except Exception as e:
        print(f"Error initializing search directory: {e}")
        return

    state = {
        "messages": [HumanMessage(content=args.question)],
        "initial_search_query_count": args.initial_queries,
        "max_research_loops": args.max_loops,
        "reasoning_model": args.reasoning_model,
    }

    print(f"\nResearching: {args.question}\n")
    print("=" * 80)

    try:
        result = graph.invoke(state)
        messages = result.get("messages", [])
        if messages:
            print("\n" + "=" * 80)
            print("RESEARCH RESULTS:")
            print("=" * 80 + "\n")
            print(messages[-1].content)

            # Print sources if available
            sources = result.get("sources_gathered", [])
            if sources:
                print("\n" + "=" * 80)
                print("SOURCES CONSULTED:")
                print("=" * 80 + "\n")
                for idx, source in enumerate(sources, 1):
                    print(f"{idx}. Query: {source.get('query', 'N/A')}")
                    if 'files_searched' in source:
                        print(f"   Files searched: {source['files_searched']}")
    except Exception as e:
        print(f"\nError during research: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()