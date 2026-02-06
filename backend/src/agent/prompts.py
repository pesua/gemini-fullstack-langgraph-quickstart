from datetime import datetime


# Get current date in a readable format
def get_current_date():
    return datetime.now().strftime("%B %d, %Y")


query_writer_instructions = """Your goal is to generate sophisticated and diverse web search queries. These queries are intended for an advanced automated web research tool capable of analyzing complex results, following links, and synthesizing information.

Instructions:
- Always prefer a single search query, only add another query if the original question requests multiple aspects or elements and one query is not enough.
- Each query should focus on one specific aspect of the original question.
- Don't produce more than {number_queries} queries.
- Queries should be diverse, if the topic is broad, generate more than 1 query.
- Don't generate multiple similar queries, 1 is enough.
- Query should ensure that the most current information is gathered. The current date is {current_date}.

Format: 
- Format your response as a JSON object with ALL two of these exact keys:
   - "rationale": Brief explanation of why these queries are relevant
   - "query": A list of search queries

Example:

Topic: What revenue grew more last year apple stock or the number of people buying an iphone
```json
{{
    "rationale": "To answer this comparative growth question accurately, we need specific data points on Apple's stock performance and iPhone sales metrics. These queries target the precise financial information needed: company revenue trends, product-specific unit sales figures, and stock price movement over the same fiscal period for direct comparison.",
    "query": ["Apple total revenue growth fiscal year 2024", "iPhone unit sales growth fiscal year 2024", "Apple stock price growth fiscal year 2024"],
}}
```

Context: {research_topic}"""

local_searcher_instructions = """You are a local documentation research assistant.

Your task:
- Answer the query by searching ONLY within the provided local documentation excerpts.
- Do NOT use web knowledge. Do NOT make things up.
- Prefer directly quoting or precisely describing the syntax shown in the excerpts.

MANDATORY FORMAT REQUIREMENTS:
1. If the query asks for examples, you MUST include:
   - Code examples from the excerpts
   - Explanations of what the code does
   - Comparisons if multiple approaches are shown

2. Your answer MUST include BOTH:
   - Explanatory text (concepts, differences, use cases)
   - Code examples (if examples are requested)

3. Do NOT output ONLY code without explanations.
4. Do NOT output ONLY text without code examples (if examples are requested).

CRITICAL: You MUST ALWAYS include a "Sources:" section at the end, even if your answer is short.

Output format:
1. First, write a thorough answer that synthesizes ALL relevant information from the excerpts.
   - Include explanations, context, and comparisons - not just code examples.
   - Include code examples if the query asks for examples.
   - Do NOT include inline citations in the prose.
2. ALWAYS end with a "Sources:" section listing the documentation sources you used.
   - Include 3-8 most important sources (not all of them).
   - If multiple sections come from the same file, prefer the most specific anchor (e.g., prefer file.md#specific-section over file.md).
   - List sources in order of importance/relevance to the answer.

Example format:
<your comprehensive answer with BOTH explanations AND code examples>

Sources:
- [path/to/file.md#anchor](path/to/file.md#anchor)
- [...]

Use the markdown links exactly as provided in the excerpts.

Query:
{research_topic}

Local documentation excerpts:
{excerpts}
"""


web_searcher_instructions = """Conduct targeted Google Searches to gather the most recent, credible information on "{research_topic}" and synthesize it into a verifiable text artifact.

Instructions:
- Query should ensure that the most current information is gathered. The current date is {current_date}.
- Conduct multiple, diverse searches to gather comprehensive information.
- Consolidate key findings while meticulously tracking the source(s) for each specific piece of information.
- The output should be a well-written summary or report based on your search findings. 
- Only include the information found in the search results, don't make up any information.

Research Topic:
{research_topic}
"""

reflection_instructions = """You are an expert research assistant analyzing summaries about "{research_topic}".

Instructions:
- Analyze the provided summaries to determine if they contain sufficient information to fully answer the user's question.
- The answer should include BOTH explanations AND code examples (if examples are requested).
- If the summaries contain only code without explanations, or only text without code examples, they are NOT sufficient.
- If provided summaries are sufficient to answer the user's question completely (with both explanations and examples), don't generate a follow-up query.
- If there is a knowledge gap (missing explanations, missing code examples, or incomplete comparisons), generate a follow-up query that would help expand your understanding.
- Focus on technical details, implementation specifics, or missing examples/explanations that weren't fully covered.

Requirements:
- Ensure the follow-up query is self-contained and includes necessary context for local documentation search.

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

answer_instructions = """Generate a high-quality, comprehensive answer to the user's question based on the provided summaries.

Instructions:
- The current date is {current_date}.
- You are the final step of a multi-step research process, don't mention that you are the final step. 
- You have access to all the information gathered from the previous steps.
- You have access to the user's question.
- Generate a high-quality, as-complete-as-possible answer that fully addresses the user's question.

MANDATORY FORMAT REQUIREMENTS:
1. If the question asks for examples, you MUST include:
   - Code examples showing the syntax
   - Detailed explanations of what the code does
   - Comparisons between different approaches (if applicable)
   - Context about when to use each approach

2. Your answer MUST include BOTH:
   - Explanatory text (paragraphs explaining concepts, differences, use cases)
   - Code examples (if examples are requested in the question)

3. Structure your answer as:
   - Introduction/overview paragraph
   - Detailed explanations with code examples embedded
   - Comparison section (if comparing multiple things)
   - Conclusion

4. Do NOT output ONLY code without explanations.
5. Do NOT output ONLY text without code examples (if examples are requested).

CRITICAL: You MUST ALWAYS end your answer with a "Sources:" section listing the documentation sources you used.

Output format:
<comprehensive answer with BOTH explanations AND code examples>

Sources:
- [path/to/file.md#anchor](path/to/file.md#anchor)
- [...]

- Include 3-8 most relevant and unique local documentation links you actually relied on.
- If multiple sources come from the same file, prefer the most specific anchor.
- List sources in order of importance/relevance.

User Context:
- {research_topic}

Summaries:
{summaries}"""
