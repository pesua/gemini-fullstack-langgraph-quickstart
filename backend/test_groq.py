#!/usr/bin/env python3
"""Test Groq API connection."""
import os
import sys
from pathlib import Path

# Add local src to path before imports
repo_root = Path(__file__).resolve().parent
local_src = str(repo_root / "src")
sys.path.insert(0, local_src)

if "agent" in sys.modules:
    del sys.modules["agent"]

from dotenv import load_dotenv
load_dotenv()

api_key = os.getenv("GROQ_API_KEY")
print(f"GROQ_API_KEY present: {bool(api_key)}")
if api_key:
    print(f"Key starts with: gsk_{api_key[4:10]}...")

try:
    from agent.groq_client import GroqClient
    
    client = GroqClient()
    print("✓ GroqClient initialized")
    
    print("\nTesting API call...")
    response = client.complete(
        "What is 2+2?",
        model="llama-3.3-70b-versatile",
        temperature=0.0,
        max_tokens=100
    )
    print(f"✓ API Response: {response}")
    
except Exception as e:
    print(f"✗ Error: {type(e).__name__}: {e}")
