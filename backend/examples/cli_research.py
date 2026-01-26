import argparse
import os
import sys
from pathlib import Path
from dotenv import load_dotenv

# Load .env before importing agent
repo_root = Path(__file__).resolve().parents[1]
env_file = repo_root / ".env"
load_dotenv(dotenv_path=str(env_file))

# Add local src to path before agent imports
local_src = str(repo_root / "src")
sys.path.insert(0, local_src)

if "agent" in sys.modules:
    del sys.modules["agent"]

from langchain_core.messages import HumanMessage
from agent.graph import graph


def main() -> None:
    """Run the research agent from the command line."""
    parser = argparse.ArgumentParser(description="Run the LangGraph research agent")
    parser.add_argument("question", help="Research question")
    parser.add_argument("--initial-queries", type=int, default=3, help="Number of initial search queries")
    parser.add_argument("--max-loops", type=int, default=2, help="Maximum number of research loops")
    parser.add_argument("--reasoning-model", default="llama-3.3-70b-versatile", help="Model for the final answer")
    parser.add_argument(
        "--dir",
        dest="docs_dir",
        default=str(repo_root / "langgraph_old_docs"),
        help="Local directory with .md docs to search (recursive)",
    )
    args = parser.parse_args()

    state = {
        "messages": [HumanMessage(content=args.question)],
        "initial_search_query_count": args.initial_queries,
        "max_research_loops": args.max_loops,
        "reasoning_model": args.reasoning_model,
        "docs_dir": args.docs_dir,
    }

    result = graph.invoke(state)
    messages = result.get("messages", [])
    if messages:
        print(messages[-1].content)


if __name__ == "__main__":
    main()
