import os
import json
import requests
from pathlib import Path
from dotenv import load_dotenv
from langchain_core.messages import AIMessage
from langgraph.types import Send
from langgraph.graph import StateGraph, START, END
from langchain_core.runnables import RunnableConfig

from agent.groq_client import GroqClient
from agent.state import OverallState, QueryGenerationState, ReflectionState, WebSearchState
from agent.configuration import Configuration
from agent.prompts import (
    get_current_date,
    query_writer_instructions,
    web_searcher_instructions,
    reflection_instructions,
    answer_instructions,
)
from agent.utils import get_research_topic

# Load .env from backend directory regardless of where script is run from
backend_dir = Path(__file__).resolve().parents[2]
env_file = backend_dir / ".env"
load_dotenv(dotenv_path=str(env_file))
groq_client = GroqClient(api_key=os.getenv("GROQ_API_KEY"))


def generate_query(state: OverallState, config: RunnableConfig) -> QueryGenerationState:
    """Generate initial search queries from user's question."""
    configurable = Configuration.from_runnable_config(config)
    
    current_date = get_current_date()
    formatted_prompt = query_writer_instructions.format(
        current_date=current_date,
        research_topic=get_research_topic(state["messages"]),
        number_queries=state["initial_search_query_count"],
    )

    try:
        result_text = groq_client.complete(
            formatted_prompt,
            model=configurable.query_generator_model,
            temperature=1.0
        )
        parsed = json.loads(result_text)
        queries = parsed.get("query") or parsed.get("queries") or []
    except requests.RequestException:
        # API unavailable - use research topic as fallback
        topic = get_research_topic(state["messages"])
        queries = [topic] if isinstance(topic, str) else ["research topic"]
    except json.JSONDecodeError:
        # JSON parsing failed - extract queries from lines
        lines = [l.strip() for l in result_text.splitlines() if l.strip()]
        queries = [l for l in lines if len(l) < 500]

    return {"search_query": queries[: state["initial_search_query_count"]]}
def continue_to_web_research(state: QueryGenerationState):
    """Send each search query to web_research node in parallel."""
    return [
        Send("web_research", {"search_query": search_query, "id": int(idx)})
        for idx, search_query in enumerate(state["search_query"])
    ]


def web_research(state: WebSearchState, config: RunnableConfig) -> OverallState:
    """Synthesize research summary for a search query using Groq."""
    configurable = Configuration.from_runnable_config(config)
    formatted_prompt = web_searcher_instructions.format(
        current_date=get_current_date(),
        research_topic=state["search_query"],
    )

    try:
        response_text = groq_client.complete(
            formatted_prompt, model=configurable.query_generator_model, temperature=0
        )
    except Exception as e:
        error_msg = str(e)
        if "429" in error_msg:
            response_text = "[Rate Limit] Groq API rate limit reached. Please wait a few moments and try again."
        else:
            response_text = f"[Offline fallback] Could not reach Groq API. Query: {state['search_query']}"

    return {
        "sources_gathered": [],
        "search_query": [state["search_query"]],
        "web_research_result": [response_text],
    }


def reflection(state: OverallState, config: RunnableConfig) -> ReflectionState:
    """Check if research is sufficient, identify gaps, and suggest follow-up queries."""
    configurable = Configuration.from_runnable_config(config)
    state["research_loop_count"] = state.get("research_loop_count", 0) + 1
    reasoning_model = state.get("reasoning_model", configurable.reflection_model)

    current_date = get_current_date()
    formatted_prompt = reflection_instructions.format(
        current_date=current_date,
        research_topic=get_research_topic(state["messages"]),
        summaries="\n\n---\n\n".join(state["web_research_result"]),
    )

    try:
        result_text = groq_client.complete(
            formatted_prompt,
            model=reasoning_model,
            temperature=1.0
        )
        parsed = json.loads(result_text)
        is_sufficient = bool(parsed.get("is_sufficient", False))
        knowledge_gap = parsed.get("knowledge_gap", "")
        follow_up_queries = parsed.get("follow_up_queries", [])
    except (requests.RequestException, json.JSONDecodeError):
        # Assume sufficiency if analysis fails to avoid infinite loops
        is_sufficient = True
        knowledge_gap = ""
        follow_up_queries = []

    return {
        "is_sufficient": is_sufficient,
        "knowledge_gap": knowledge_gap,
        "follow_up_queries": follow_up_queries,
        "research_loop_count": state["research_loop_count"],
        "number_of_ran_queries": len(state["search_query"]),
    }


def evaluate_research(state: ReflectionState, config: RunnableConfig) -> OverallState:
    """Decide whether to continue research or finalize answer."""
    configurable = Configuration.from_runnable_config(config)
    max_research_loops = (
        state.get("max_research_loops")
        if state.get("max_research_loops") is not None
        else configurable.max_research_loops
    )
    if state["is_sufficient"] or state["research_loop_count"] >= max_research_loops:
        return "finalize_answer"
    else:
        return [
            Send(
                "web_research",
                {
                    "search_query": follow_up_query,
                    "id": state["number_of_ran_queries"] + int(idx),
                },
            )
            for idx, follow_up_query in enumerate(state["follow_up_queries"])
        ]


def finalize_answer(state: OverallState, config: RunnableConfig):
    """Synthesize final answer from research summaries."""
    configurable = Configuration.from_runnable_config(config)
    reasoning_model = state.get("reasoning_model") or configurable.answer_model

    current_date = get_current_date()
    formatted_prompt = answer_instructions.format(
        current_date=current_date,
        research_topic=get_research_topic(state["messages"]),
        summaries="\n---\n\n".join(state["web_research_result"]),
    )

    try:
        result_text = groq_client.complete(
            formatted_prompt,
            model=reasoning_model,
            temperature=0
        )
    except Exception as e:
        error_msg = str(e)
        if "429" in error_msg:
            result_text = "[Rate Limit] Groq API rate limit reached. Please wait a few moments and try again."
        else:
            result_text = "[Offline fallback] Could not reach Groq API to synthesize final answer."

    return {
        "messages": [AIMessage(content=result_text)],
        "sources_gathered": state.get("sources_gathered", [])
    }


# Create Agent Graph
builder = StateGraph(OverallState, config_schema=Configuration)

builder.add_node("generate_query", generate_query)
builder.add_node("web_research", web_research)
builder.add_node("reflection", reflection)
builder.add_node("finalize_answer", finalize_answer)

builder.add_edge(START, "generate_query")
builder.add_conditional_edges("generate_query", continue_to_web_research, ["web_research"])
builder.add_edge("web_research", "reflection")
builder.add_conditional_edges("reflection", evaluate_research, ["web_research", "finalize_answer"])
builder.add_edge("finalize_answer", END)

graph = builder.compile(name="pro-search-agent")
