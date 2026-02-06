import os
import json

from agent.tools_and_schemas import SearchQueryList, Reflection
from dotenv import load_dotenv
from langchain_core.messages import AIMessage
from langgraph.types import Send
from langgraph.graph import StateGraph
from langgraph.graph import START, END
from langchain_core.runnables import RunnableConfig
from langchain_groq import ChatGroq

from agent.state import (
    OverallState,
    QueryGenerationState,
    ReflectionState,
    WebSearchState,
)
from agent.configuration import Configuration
from agent.prompts import (
    get_current_date,
    query_writer_instructions,
    local_searcher_instructions,
    reflection_instructions,
    answer_instructions,
)
from agent.utils import (
    get_research_topic,
)
from agent.local_search import LocalSearchEngine

load_dotenv()

if os.getenv("GROQ_API_KEY") is None:
    raise ValueError("GROQ_API_KEY is not set")

# Global search engine instance (will be initialized with directory)
_search_engine: LocalSearchEngine = None


def set_search_directory(directory: str):
    """Set the directory for local search."""
    global _search_engine
    _search_engine = LocalSearchEngine(directory)


def parse_json_response(response_text: str, model_class):
    """Helper function to parse JSON from LLM response"""
    try:
        # Try to find JSON in code blocks
        if "```json" in response_text:
            json_str = response_text.split("```json")[1].split("```")[0].strip()
        elif "```" in response_text:
            json_str = response_text.split("```")[1].split("```")[0].strip()
        else:
            json_str = response_text.strip()

        data = json.loads(json_str)
        return model_class(**data)
    except Exception as e:
        print(f"Error parsing JSON: {e}")
        print(f"Response text: {response_text}")
        raise


# Nodes
def generate_query(state: OverallState, config: RunnableConfig) -> QueryGenerationState:
    """LangGraph node that generates search queries based on the User's question.

    Uses Groq Llama 3.3 to create optimized search queries for local file research.

    Args:
        state: Current graph state containing the User's question
        config: Configuration for the runnable, including LLM provider settings

    Returns:
        Dictionary with state update, including search_query key containing the generated queries
    """
    configurable = Configuration.from_runnable_config(config)

    # check for custom initial search query count
    if state.get("initial_search_query_count") is None:
        state["initial_search_query_count"] = configurable.number_of_initial_queries

    # init Groq with Llama 3.3
    llm = ChatGroq(
        model=configurable.query_generator_model,
        temperature=1.0,
        max_retries=2,
        api_key=os.getenv("GROQ_API_KEY"),
    )

    # Format the prompt - adapted for local search
    current_date = get_current_date()
    formatted_prompt = query_writer_instructions.format(
        current_date=current_date,
        research_topic=get_research_topic(state["messages"]),
        number_queries=state["initial_search_query_count"],
    )

    # Add context about local search
    formatted_prompt += "\n\nNote: These queries will be used to search local files, so focus on key terms and concepts rather than web-style queries."

    # Generate the search queries
    response = llm.invoke(formatted_prompt)
    result = parse_json_response(response.content, SearchQueryList)

    return {"search_query": result.query}


def continue_to_local_research(state: QueryGenerationState):
    """LangGraph node that sends the search queries to the local research node.

    This is used to spawn n number of research nodes, one for each search query.
    """
    return [
        Send("local_research", {"search_query": search_query, "id": int(idx)})
        for idx, search_query in enumerate(state["search_query"])
    ]


def local_research(state: WebSearchState, config: RunnableConfig) -> OverallState:
    """LangGraph node that performs local file research.

    Searches local directory and summarizes results using Groq Llama 3.3.

    Args:
        state: Current graph state containing the search query and research loop count
        config: Configuration for the runnable, including search API settings

    Returns:
        Dictionary with state update, including sources_gathered and research_results
    """
    global _search_engine

    if _search_engine is None:
        raise ValueError("Search directory not initialized. Call set_search_directory() first.")

    configurable = Configuration.from_runnable_config(config)

    # Perform local file search
    search_query = state["search_query"]
    search_results = _search_engine.search(search_query)

    # Use Groq to analyze and summarize the search results
    llm = ChatGroq(
        model=configurable.query_generator_model,
        temperature=0,
        api_key=os.getenv("GROQ_API_KEY"),
    )

    formatted_prompt = local_searcher_instructions.format(
        current_date=get_current_date(),
        research_topic=search_query,
    )

    analysis_prompt = f"{formatted_prompt}\n\nLocal File Search Results:\n{search_results}\n\nProvide a summary with file references."

    response = llm.invoke(analysis_prompt)
    modified_text = response.content

    # Extract sources from search results
    sources_gathered = [{
        "query": search_query,
        "id": state["id"],
        "summary": modified_text[:200],
        "files_searched": len(_search_engine.list_files())
    }]

    return {
        "sources_gathered": sources_gathered,
        "search_query": [state["search_query"]],
        "web_research_result": [modified_text],  # Keep same key for compatibility
    }


def reflection(state: OverallState, config: RunnableConfig) -> ReflectionState:
    """LangGraph node that identifies knowledge gaps and generates potential follow-up queries.

    Analyzes the current summary to identify areas for further research using Groq Llama 3.3.

    Args:
        state: Current graph state containing the running summary and research topic
        config: Configuration for the runnable, including LLM provider settings

    Returns:
        Dictionary with state update, including search_query key containing follow-up queries
    """
    configurable = Configuration.from_runnable_config(config)
    # Increment the research loop count and get the reasoning model
    state["research_loop_count"] = state.get("research_loop_count", 0) + 1
    reasoning_model = state.get("reasoning_model", configurable.reflection_model)

    # Format the prompt
    current_date = get_current_date()
    formatted_prompt = reflection_instructions.format(
        current_date=current_date,
        research_topic=get_research_topic(state["messages"]),
        summaries="\n\n---\n\n".join(state["web_research_result"]),
    )

    # Add context about local search
    formatted_prompt += "\n\nNote: Follow-up queries will search local files, so focus on specific terms that might appear in documentation or code."

    # init Groq Llama 3.3
    llm = ChatGroq(
        model=reasoning_model,
        temperature=1.0,
        max_retries=2,
        api_key=os.getenv("GROQ_API_KEY"),
    )

    response = llm.invoke(formatted_prompt)
    result = parse_json_response(response.content, Reflection)

    return {
        "is_sufficient": result.is_sufficient,
        "knowledge_gap": result.knowledge_gap,
        "follow_up_queries": result.follow_up_queries,
        "research_loop_count": state["research_loop_count"],
        "number_of_ran_queries": len(state["search_query"]),
    }


def evaluate_research(
        state: ReflectionState,
        config: RunnableConfig,
) -> OverallState:
    """LangGraph routing function that determines the next step in the research flow.

    Controls the research loop by deciding whether to continue gathering information
    or to finalize the summary based on the configured maximum number of research loops.

    Args:
        state: Current graph state containing the research loop count
        config: Configuration for the runnable, including max_research_loops setting

    Returns:
        String literal indicating the next node to visit ("local_research" or "finalize_summary")
    """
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
                "local_research",
                {
                    "search_query": follow_up_query,
                    "id": state["number_of_ran_queries"] + int(idx),
                },
            )
            for idx, follow_up_query in enumerate(state["follow_up_queries"])
        ]


def finalize_answer(state: OverallState, config: RunnableConfig):
    """LangGraph node that finalizes the research summary using Groq Llama 3.3.

    Prepares the final output by combining summaries into a well-structured
    research report with proper file references.

    Args:
        state: Current graph state containing the running summary and sources gathered

    Returns:
        Dictionary with state update, including messages with the final answer
    """
    configurable = Configuration.from_runnable_config(config)
    reasoning_model = state.get("reasoning_model") or configurable.answer_model

    # Format the prompt
    current_date = get_current_date()
    formatted_prompt = answer_instructions.format(
        current_date=current_date,
        research_topic=get_research_topic(state["messages"]),
        summaries="\n---\n\n".join(state["web_research_result"]),
    )

    # Add context about local sources
    formatted_prompt += "\n\nNote: Cite specific files and snippets from the local directory when making claims."

    # init Groq Llama 3.3
    llm = ChatGroq(
        model=reasoning_model,
        temperature=0,
        max_retries=2,
        api_key=os.getenv("GROQ_API_KEY"),
    )
    result = llm.invoke(formatted_prompt)

    return {
        "messages": [AIMessage(content=result.content)],
        "sources_gathered": state["sources_gathered"],
    }


# Create our Agent Graph
builder = StateGraph(OverallState, config_schema=Configuration)

# Define the nodes we will cycle between
builder.add_node("generate_query", generate_query)
builder.add_node("local_research", local_research)  # Renamed from web_research
builder.add_node("reflection", reflection)
builder.add_node("finalize_answer", finalize_answer)

# Set the entrypoint as `generate_query`
builder.add_edge(START, "generate_query")
# Add conditional edge to continue with search queries in a parallel branch
builder.add_conditional_edges(
    "generate_query", continue_to_local_research, ["local_research"]
)
# Reflect on the local research
builder.add_edge("local_research", "reflection")
# Evaluate the research
builder.add_conditional_edges(
    "reflection", evaluate_research, ["local_research", "finalize_answer"]
)
# Finalize the answer
builder.add_edge("finalize_answer", END)

graph = builder.compile(name="local-search-agent")