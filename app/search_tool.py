
import os
import json
import requests

from urllib.parse import urlencode
from dotenv import load_dotenv

load_dotenv()

# Bright Data credentials
SERPAPI_API_KEY = os.getenv("SERPAPI_API_KEY")
BRIGHT_DATA_URL = "https://api.brightdata.com/request"
BRIGHT_DATA_ZONE = os.getenv("BRIGHT_DATA_SERP_ZONE", "serp_api1")


def web_search(
    query: str,
    market: str = "worldwide",
    search_type: str = "news",
    freshness: str = "24h",
    max_results: int = 5
) -> str:
    """
    Search Google through Bright Data SERP API.

    Supported markets:
        india      -> Google search localized to India
        worldwide  -> Broad international search (no gl parameter)

    Supported search types:
        news       -> Google News results
        web        -> Regular Google Search results

    Supported freshness:
        24h        -> Results from the past 24 hours
        7d         -> Results from the past 7 days
        all        -> No date filter

    Returns:
        A formatted text summary containing titles, snippets,
        source names, publication dates and URLs.

    Compatibility:
        Existing calls such as web_search("latest AI news")
        continue to work.
    """

    if not SERPAPI_API_KEY:
        return (
            "Search Error: SERPAPI_API_KEY is missing. "
            "Please configure it in your environment variables."
        )

    if not query or not query.strip():
        return "Search Error: Search query cannot be empty."

    # Validate search options
    market = market.lower().strip()
    search_type = search_type.lower().strip()
    freshness = freshness.lower().strip()

    if market not in ("india", "worldwide"):
        return "Search Error: market must be 'india' or 'worldwide'."

    if search_type not in ("news", "web"):
        return "Search Error: search_type must be 'news' or 'web'."

    if freshness not in ("24h", "7d", "all"):
        return "Search Error: freshness must be '24h', '7d' or 'all'."

    max_results = max(1, min(int(max_results), 10))

    # Build Google search parameters.
    # Keep q as the first URL parameter.
    params = [
        ("q", query.strip())
    ]

    if search_type == "news":
        params.append(("tbm", "nws"))

    # India-specific search localization.
    # For worldwide searches, omit gl rather than treating
    # the US as a worldwide search market.
    if market == "india":
        params.append(("gl", "in"))

    params.append(("hl", "en"))

    # Google time filter.
    if freshness == "24h":
        params.append(("tbs", "qdr:d"))
    elif freshness == "7d":
        params.append(("tbs", "qdr:w"))

    # Ask Bright Data to return parsed Google JSON.
    params.append(("brd_json", "1"))

    google_url = (
        "https://www.google.com/search?"
        + urlencode(params)
    )

    headers = {
        "Authorization": f"Bearer {SERPAPI_API_KEY}",
        "Content-Type": "application/json"
    }

    payload = {
        "zone": BRIGHT_DATA_ZONE,
        "url": google_url,
        "format": "raw"
    }

    # Explicitly target the Indian proxy location for India searches.
    if market == "india":
        payload["country"] = "in"

    try:
        response = requests.post(
            BRIGHT_DATA_URL,
            headers=headers,
            json=payload,
            timeout=30
        )

        response.raise_for_status()

        # Bright Data normally returns parsed JSON because
        # brd_json=1 is included in the Google search URL.
        try:
            raw_data = response.json()
        except ValueError:
            return (
                "Search Error: Bright Data returned a response "
                "that was not valid JSON."
            )

        # Support both direct parsed JSON and wrapped responses.
        data = raw_data

        if isinstance(raw_data, dict) and "body" in raw_data:
            raw_body = raw_data["body"]

            if isinstance(raw_body, str):
                try:
                    data = json.loads(raw_body)
                except json.JSONDecodeError:
                    return (
                        "Search Error: Could not decode the "
                        "JSON response inside Bright Data's body."
                    )
            elif isinstance(raw_body, dict):
                data = raw_body

        if not isinstance(data, dict):
            return "Search Error: Unexpected search response structure."

        # Extract the appropriate search results.
        if search_type == "news":
            results = (
                data.get("news_results")
                or data.get("organic")
                or data.get("organic_results")
                or data.get("news")
                or []
            )
        else:
            results = (
                data.get("organic")
                or data.get("organic_results")
                or []
            )

        if not results:
            return (
                f"No {search_type} results found for: {query}\n"
                f"Market: {market}\n"
                f"Freshness filter: {freshness}"
            )

        summary = []

        for index, item in enumerate(results[:max_results], start=1):

            title = (
                item.get("title")
                or item.get("name")
                or "Title unavailable"
            )

            snippet = (
                item.get("snippet")
                or item.get("description")
                or "Description unavailable"
            )

            link = (
                item.get("link")
                or item.get("url")
                or "URL unavailable"
            )

            # Bright Data / Google may return source as a string
            # or as an object containing publisher information.
            source_data = item.get("source", "")

            if isinstance(source_data, dict):
                source = (
                    source_data.get("name")
                    or source_data.get("title")
                    or "Publisher unavailable"
                )
            else:
                source = source_data or "Publisher unavailable"

            # Publication date field names can differ by result type.
            publication_date = (
                item.get("date")
                or item.get("published")
                or item.get("published_date")
                or item.get("date_utc")
                or item.get("time")
                or "Publication date unavailable"
            )

            result_text = (
                f"RESULT {index}\n"
                f"Title: {title}\n"
                f"Source: {source}\n"
                f"Publication Date: {publication_date}\n"
                f"Snippet: {snippet}\n"
                f"URL: {link}\n"
            )

            summary.append(result_text)

        search_header = (
            f"SEARCH QUERY: {query}\n"
            f"MARKET: {market}\n"
            f"SEARCH TYPE: {search_type}\n"
            f"FRESHNESS FILTER: {freshness}\n"
            f"RESULTS FOUND: {len(results)}\n"
            f"-----------------------------------\n"
        )

        return search_header + "\n".join(summary)

    except requests.exceptions.Timeout:
        return "Search Error: Bright Data request timed out."

    except requests.exceptions.HTTPError as error:
        status_code = (
            error.response.status_code
            if error.response is not None
            else "Unknown"
        )

        error_body = (
            error.response.text[:500]
            if error.response is not None
            else str(error)
        )

        return (
            f"Bright Data HTTP Error: {status_code}\n"
            f"Details: {error_body}"
        )

    except requests.exceptions.RequestException as error:
        return f"Bright Data connection error: {str(error)}"

    except Exception as error:
        return f"Unexpected search error: {str(error)}"
