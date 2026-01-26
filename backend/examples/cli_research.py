import sys
import os
import glob
from pathlib import Path

# Add src directory to Python path for local development
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import argparse
from langchain_core.messages import HumanMessage
from agent.graph import graph


def main() -> None:
    """Run the research agent from the command line."""
    parser = argparse.ArgumentParser(description="Run the LangGraph research agent")
    parser.add_argument("question", help="Research question")
    parser.add_argument(
        "--dir",
        required=True,
        help="Directory containing .md documentation files",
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
        help="Model for the final answer",
    )
    args = parser.parse_args()

    # Validate directory
    if not os.path.isdir(args.dir):
        print(f"Error: Directory not found: {args.dir}")
        sys.exit(1)

    # Check for .md files
    md_files = glob.glob(f"{args.dir}/**/*.md", recursive=True)
    if not md_files:
        print(f"Error: No .md files found in {args.dir}")
        print("Please provide a directory containing markdown documentation.")
        sys.exit(1)

    print(f"Found {len(md_files)} .md files")

    state = {
        "messages": [HumanMessage(content=args.question)],
        "initial_search_query_count": args.initial_queries,
        "max_research_loops": args.max_loops,
        "reasoning_model": args.reasoning_model,
        "docs_dir": args.dir,
    }

    result = graph.invoke(state)
    messages = result.get("messages", [])
    if messages:
        print(messages[-1].content)


if __name__ == "__main__":
    main()
