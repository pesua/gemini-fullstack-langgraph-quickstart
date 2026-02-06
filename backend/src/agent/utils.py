from typing import List
from langchain_core.messages import AnyMessage, AIMessage, HumanMessage


def get_research_topic(messages: List[AnyMessage]) -> str:
    """
    Get the research topic from the messages.
    """
    # check if request has a history and combine the messages into a single string
    if len(messages) == 1:
        research_topic = messages[-1].content
    else:
        research_topic = ""
        for message in messages:
            if isinstance(message, HumanMessage):
                research_topic += f"User: {message.content}\n"
            elif isinstance(message, AIMessage):
                research_topic += f"Assistant: {message.content}\n"
    return research_topic


def format_search_results(results: str, query_id: int) -> dict:
    """
    Format search results with citations.

    Args:
        results: Raw search results string
        query_id: Unique identifier for this query

    Returns:
        Dictionary with formatted results and metadata
    """
    return {
        "content": results,
        "query_id": query_id,
        "source": f"search-{query_id}"
    }