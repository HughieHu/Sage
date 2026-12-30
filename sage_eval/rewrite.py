"""API port of SAGE's final query rewriter. The caller supplies the search intent."""

INTENT_PROMPT = (
    "You are a search query generator. You will be given an AI assistant's internal reasoning "
    "about what information it needs to find. Extract the core information need from this reasoning "
    "and formulate a single concise natural language search query (one sentence). "
    "Focus on the specific topic, concepts, or question the assistant is trying to answer. "
    "Output ONLY the search query, nothing else."
)
QUERY_PROMPT = (
    "You are a search query rewriter. Rewrite the given search query "
    "into a clear, natural language query that better captures the "
    "information need. Output ONLY the rewritten query, nothing else."
)


def rewrite(client, query, intent=""):
    """Match the original 256-token greedy rewrite and empty-output fallback."""
    system = INTENT_PROMPT if intent.strip() else QUERY_PROMPT
    user = f"Reasoning:\n{intent.strip()}" if intent.strip() else query
    text = client.chat(system, user, max_tokens=256, temperature=0)
    return text.strip() or query
