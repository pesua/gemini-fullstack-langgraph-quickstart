"""Utility functions for the research agent."""

from typing import List

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage


def get_research_topic(messages: List[AnyMessage]) -> str:
    """Get the research topic from the messages.

    Args:
        messages: List of conversation messages

    Returns:
        Combined research topic string from all messages
    """
    if len(messages) == 1:
        return messages[-1].content

    research_topic = ""
    for message in messages:
        if isinstance(message, HumanMessage):
            research_topic += f"User: {message.content}\n"
        elif isinstance(message, AIMessage):
            research_topic += f"Assistant: {message.content}\n"
    return research_topic
