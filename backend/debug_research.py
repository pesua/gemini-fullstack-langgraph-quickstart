#!/usr/bin/env python3
"""Debug Groq API calls in the graph."""
import os
import sys
from pathlib import Path

# Add local src before imports
repo_root = Path(__file__).resolve().parent
local_src = str(repo_root / "src")
sys.path.insert(0, local_src)

if "agent" in sys.modules:
    del sys.modules["agent"]

from dotenv import load_dotenv
load_dotenv()

from agent.graph import graph
from langchain_core.messages import HumanMessage

print("=" * 60)
print("Running research agent...")
print("=" * 60)

state = {
    "messages": [HumanMessage(content="What is the capital of France?")],
    "initial_search_query_count": 1,
    "max_research_loops": 1,
    "reasoning_model": "llama-3.3-70b-versatile",
}

try:
    result = graph.invoke(state)
    messages = result.get("messages", [])
    if messages:
        output = messages[-1].content
        print("\n" + "=" * 60)
        print("RESPONSE:")
        print("=" * 60)
        print(output)
        
        if "[Offline fallback]" in output:
            print("\n⚠️  Offline fallback used (API unavailable)")
        else:
            print("\n✅ Response from Groq API")
        
except Exception as e:
    print(f"❌ Error: {type(e).__name__}: {e}")
