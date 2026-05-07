import logging
from typing import List

from duckduckgo_search import DDGS

logger = logging.getLogger(__name__)


def web_search(query: str, max_results: int = 5) -> List[dict]:
    """
    Run a DuckDuckGo text search and return structured results.
    Returns an empty list on failure so callers can handle gracefully.
    """
    try:
        with DDGS() as ddgs:
            results = list(ddgs.text(query, max_results=max_results))
        return [
            {
                "title": r.get("title", ""),
                "url": r.get("href", ""),
                "snippet": r.get("body", ""),
            }
            for r in results
        ]
    except Exception as exc:
        logger.warning(f"Search failed for '{query}': {exc}")
        return []
