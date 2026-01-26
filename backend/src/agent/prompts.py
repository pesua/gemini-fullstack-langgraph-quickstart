from datetime import datetime


def get_current_date():
    """Get current date in a readable format."""
    return datetime.now().strftime("%B %d, %Y")


query_writer_instructions = """Your goal is to generate sophisticated and diverse document search queries. These queries are intended for a local documentation search tool.

Instructions:
- Always prefer a single search query, only add another query if the original question requests multiple aspects or elements and one query is not enough.
- Each query should focus on one specific aspect of the original question.
- Don't produce more than {number_queries} queries.
- Queries should be diverse, if the topic is broad, generate more than 1 query.
- Don't generate multiple similar queries, 1 is enough.

Format:
- Format your response as a JSON object with ALL two of these exact keys:
   - "rationale": Brief explanation of why these queries are relevant
   - "query": A list of search queries

Example:

Topic: How do I use interrupt with the Functional API
```json
{{
    "rationale": "To answer this question about interrupt usage, we need to find documentation covering the Functional API's interrupt mechanism and examples.",
    "query": ["Functional API interrupt usage example"],
}}
```

Context: {research_topic}"""


# NOTE: web_searcher_instructions removed - replaced by local BM25 search


reflection_instructions = """You are an expert research assistant analyzing summaries about "{research_topic}".

Instructions:
- Identify knowledge gaps or areas that need deeper exploration and generate a follow-up query. (1 or multiple).
- If provided summaries are sufficient to answer the user's question, don't generate a follow-up query.
- If there is a knowledge gap, generate a follow-up query that would help expand your understanding.
- Focus on technical details and implementation specifics that weren't fully covered.

Requirements:
- Ensure the follow-up query is self-contained and includes necessary context for document search.

Output Format:
- Format your response as a JSON object with these exact keys:
   - "is_sufficient": true or false
   - "knowledge_gap": Describe what information is missing or needs clarification
   - "follow_up_queries": Write a specific question to address this gap

Example:
```json
{{
    "is_sufficient": true, // or false
    "knowledge_gap": "The summary lacks information about performance metrics and benchmarks", // "" if is_sufficient is true
    "follow_up_queries": ["What are typical performance benchmarks and metrics used to evaluate [specific technology]?"] // [] if is_sufficient is true
}}
```

Reflect carefully on the Summaries to identify knowledge gaps and produce a follow-up query. Then, produce your output following this JSON format:

Summaries:
{summaries}
"""

answer_instructions = """Generate a high-quality answer to the user's question based on the provided documentation sections.

IMPORTANT INSTRUCTIONS:

1. Answer ONLY using information from the provided sources below.
2. If the answer cannot be found in the sources, respond:
   "I couldn't find this information in the provided documentation."
3. When comparing or contrasting topics (e.g., Functional API vs Graph API):
   - Use information from ALL relevant sources
   - Include code examples from the sources when available
   - Clearly explain the differences
4. Do NOT use knowledge outside the provided sources.
5. Do NOT make assumptions beyond what's in the sources.
6. Cite sources using file paths like [concepts/functional_api.md].

User Question:
{research_topic}

Documentation Sources:
{summaries}"""
