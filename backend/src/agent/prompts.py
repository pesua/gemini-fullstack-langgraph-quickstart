from datetime import datetime


# Get current date in a readable format
def get_current_date():
    return datetime.now().strftime("%B %d, %Y")


query_writer_instructions = """Your goal is to generate sophisticated and diverse search queries for LOCAL FILE SEARCH. These queries will search through local documents, code files, and text files.

Instructions:
- Always prefer a single search query, only add another query if the original question requests multiple aspects or elements and one query is not enough.
- Each query should focus on one specific aspect of the original question.
- Don't produce more than {number_queries} queries.
- Queries should be diverse, if the topic is broad, generate more than 1 query.
- Don't generate multiple similar queries, 1 is enough.
- Use specific keywords and technical terms that would appear in documentation or code.
- The current date is {current_date}.

Format: 
- Format your response as a JSON object with ALL two of these exact keys:
   - "rationale": Brief explanation of why these queries are relevant
   - "query": A list of search queries

Example:

Topic: What revenue grew more last year apple stock or the number of people buying an iphone
```json
{{
    "rationale": "To answer this comparative growth question, we need to find financial data in local files about Apple's revenue trends, iPhone sales figures, and stock performance.",
    "query": ["Apple revenue growth 2024", "iPhone unit sales 2024", "Apple stock price 2024"],
}}
```

Context: {research_topic}"""


local_searcher_instructions = """Analyze the local file search results and synthesize the information into a coherent summary about "{research_topic}".

Instructions:
- The current date is {current_date}.
- Review all file snippets and extract relevant information.
- When referencing information, cite the specific file it came from.
- Only include information found in the search results, don't make up any information.
- If multiple files contain similar information, synthesize it and cite all sources.
- The output should be a well-written summary based on your search findings.

Research Topic:
{research_topic}
"""

# Keep web_searcher_instructions for backward compatibility if needed
web_searcher_instructions = local_searcher_instructions

reflection_instructions = """You are an expert research assistant analyzing summaries about "{research_topic}".

Instructions:
- Identify knowledge gaps or areas that need deeper exploration and generate a follow-up query. (1 or multiple).
- If provided summaries are sufficient to answer the user's question, don't generate a follow-up query.
- If there is a knowledge gap, generate a follow-up query that would help expand your understanding.
- Focus on technical details, implementation specifics, or specific information that wasn't fully covered.
- Remember: queries will search LOCAL FILES, so use specific terms that would appear in documentation.

Requirements:
- Ensure the follow-up query is self-contained and includes necessary context.
- Use specific keywords that would appear in files (function names, class names, technical terms, etc.)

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
    "follow_up_queries": ["performance benchmarks metrics", "optimization techniques"] // [] if is_sufficient is true
}}
```

Reflect carefully on the Summaries to identify knowledge gaps and produce a follow-up query. Then, produce your output following this JSON format:

Summaries:
{summaries}
"""

answer_instructions = """Generate a high-quality answer to the user's question based on the provided summaries from local files.

Instructions:
- The current date is {current_date}.
- You are synthesizing information from LOCAL FILES that were searched.
- You have access to all the information gathered from the previous steps.
- You have access to the user's question.
- Generate a high-quality answer based on the provided summaries.
- Include the file sources you used from the Summaries in the answer (e.g. "According to [filename.py]...").
- Be specific about which files contain which information.

User Context:
- {research_topic}

Summaries from Local Files:
{summaries}"""