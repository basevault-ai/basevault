import os

import httpx


def brave_web_search(query: str, count: int) -> dict:
    api_key: str = os.environ.get("BRAVE_SEARCH_API_KEY", "")

    with httpx.Client(timeout=10) as client:
        response = client.get(
            "https://api.search.brave.com/res/v1/web/search",
            params={"q": query, "count": count},
            headers={
                "Accept": "application/json",
                "X-Subscription-Token": api_key,
            },
        )
        response.raise_for_status()
        return response.json()
