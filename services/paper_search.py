
"""Combined paper search: arXiv plus Tavily (limited to scholarly sites)."""

# json: Converts Python dictionaries into JSON and JSON responses into Python objects.
import json

# os: Used to read environment variables, such as the Tavily API key.
import os

# re: Used for pattern matching and cleaning titles, URLs and text.
import re

# urllib.request: Used to send HTTP requests to the Tavily API.
import urllib.request

# List and Tuple: Used for specifying function return types.
from typing import List, Tuple

# Importing existing functions, classes and utilities from our arxiv_client.py file.
from services.arxiv_client import (
    ArxivError,        # Custom error raised when arXiv search fails.
    Paper,             # Data structure representing a research paper.
    _clean,            # Cleans unwanted text from strings.
    _score,            # Calculates how relevant a paper is to the topic.
    extract_keywords,  # Extracts important keywords from the research topic.
    search_arxiv,      # Searches for research papers on arXiv.
)

# Tavily API endpoint used to search the web.
TAVILY_URL = "https://api.tavily.com/search"

# Reserve a maximum of 4 result slots for papers found outside arXiv.
WEB_SLOTS = 4

# List of trusted academic websites.
# Tavily will restrict its search to these domains.
SCHOLARLY_DOMAINS = [
    "aclanthology.org", "openreview.net", "proceedings.mlr.press",
    "proceedings.neurips.cc", "openaccess.thecvf.com", "dl.acm.org",
    "ieeexplore.ieee.org", "link.springer.com", "nature.com",
    "sciencedirect.com", "pmc.ncbi.nlm.nih.gov", "pubmed.ncbi.nlm.nih.gov",
    "mdpi.com", "frontiersin.org", "journals.plos.org",
]

# URLs containing these fragments will be skipped.
# These pages may discuss a paper but are not the actual paper.
SKIP_URL_PARTS = ["/review_report"]

# Regular expression to remove website names from the end of titles.
# Example: "Paper Title - SpringerLink" becomes "Paper Title".
_SITE_SUFFIX = re.compile(
    r"\s+-\s+(ScienceDirect|SpringerLink|Springer|Nature|PubMed|PMC|MDPI|Frontiers)\s*$",
    re.IGNORECASE,
)


def _clean_title(title: str) -> str:
    """Remove unnecessary website names and suffixes from paper titles."""

    # Split the title wherever " | " occurs and keep the first part.
    # Example: "Paper Title | IEEE Xplore" becomes "Paper Title".
    title = re.split(r"\s+\|\s+", title)[0]

    # Remove recognized website suffixes and extra spaces.
    return _SITE_SUFFIX.sub("", title).strip()


def _title_key(title: str) -> str:
    """Create a standardized title for duplicate checking."""

    # Convert title to lowercase and remove all characters except letters and numbers.
    # Example: "Deep Learning: A Review!" becomes "deeplearningareview".
    return re.sub(r"[^a-z0-9]+", "", _clean_title(title).lower())


def _url_key(url: str) -> str:
    """Create a standardized URL for duplicate checking."""

    # Remove http:// or https:// and optional www.
    # Also remove trailing slashes and convert everything to lowercase.
    # This helps identify the same page even if its URL format differs.
    return re.sub(r"^https?://(www\.)?", "", url).rstrip("/").lower()


def _clean_excerpt(text: str) -> str:
    """Clean the abstract or description retrieved from a website."""

    # Remove Markdown heading symbols such as #, ## or ###.
    text = re.sub(r"(^|\s)#{1,6}\s*", r"\1", text)

    # Remove "Abstract:" if it appears at the beginning of the text.
    # strip() removes unnecessary spaces at the beginning and end.
    return re.sub(r"^\s*Abstract\s*:\s*", "", text, flags=re.IGNORECASE).strip()


def search_tavily(topic: str, api_key: str, max_results: int = WEB_SLOTS) -> List[Paper]:
    """
    Search scholarly websites using Tavily.
    Returns a list of Paper objects.
    """

    # Prepare the request body containing search instructions.
    body = {
        "query": f"{topic} research paper"[:400],  # Search topic + research paper.
        "search_depth": "basic",                   # Use basic search depth.
        "max_results": max_results * 2,            # Fetch extra results before filtering.
        "include_domains": SCHOLARLY_DOMAINS,      # Search only trusted academic domains.
    }

    # Create an HTTP POST request for the Tavily API.
    request = urllib.request.Request(
        TAVILY_URL,
        data=json.dumps(body).encode(),  # Convert dictionary into JSON bytes.
        headers={
            "Authorization": f"Bearer {api_key}",  # Pass API key for authentication.
            "Content-Type": "application/json",    # Tell API that request data is JSON.
        },
    )

    # Send the request and wait up to 30 seconds for the response.
    with urllib.request.urlopen(request, timeout=30) as response:

        # Read JSON response and extract the search results.
        results = json.load(response).get("results", [])

    # Extract important keywords from the user's research topic.
    keywords = extract_keywords(topic)

    # Create an empty list to store valid research papers.
    papers = []

    # Process each search result returned by Tavily.
    for item in results:

        # Clean the paper title by removing unnecessary website information.
        title = _clean_title(_clean(item.get("title")))

        # Extract the webpage URL.
        url = item.get("url") or ""

        # Clean the webpage description or abstract.
        excerpt = _clean_excerpt(_clean(item.get("content")))

        # Ignore results that have:
        # 1. No title.
        # 2. No abstract or description.
        # 3. An invalid URL.
        if not (title and excerpt and url.startswith(("http://", "https://"))):
            continue

        # Skip pages that match unwanted URL patterns.
        if any(part in url for part in SKIP_URL_PARTS):
            continue

        # Encode spaces and brackets in URLs so they work safely in Markdown links.
        url = url.replace(" ", "%20").replace("(", "%28").replace(")", "%29")

        # Convert the Tavily search result into our existing Paper data structure.
        paper = Paper(
            arxiv_id="",  # Empty because this paper was not obtained from arXiv.
            title=title,  # Cleaned paper title.

            # Extract the website/domain name from the URL.
            # It is used instead of displaying "Unknown" as the author.
            authors=[_url_key(url).split("/")[0]],

            abstract=excerpt,       # Retrieved description of the paper.
            abs_url=url,            # Link to the original webpage.
            source="Web (Tavily)",  # Identify where this paper came from.
        )

        # Calculate relevance between the paper and the user's research topic.
        # If no keywords exist, assign relevance score 0.
        paper.relevance = _score(paper, keywords) if keywords else 0.0

        # Keep only papers with a relevance score of at least 0.5.
        if paper.relevance >= 0.5:
            papers.append(paper)

    # Return only the required number of Tavily papers.
    return papers[:max_results]


def search_papers(topic: str, max_results: int = 8) -> Tuple[List[Paper], List[str]]:
    """
    Search arXiv and Tavily together.

    Returns:
        1. List of research papers.
        2. List of warnings if any search source fails.
    """

    # Initialize empty lists for warnings and results from both sources.
    warnings, arxiv, web = [], [], []

    # -------------------- STEP 1: SEARCH ARXIV --------------------

    try:
        # Search arXiv for research papers related to the topic.
        arxiv = search_arxiv(topic, max_results=max_results)

    except ArxivError as e:
        # If arXiv fails, save the error as a warning.
        # The program will continue instead of stopping.
        warnings.append(f"arXiv unavailable ({e})")

    # -------------------- STEP 2: SEARCH TAVILY --------------------

    # Read the Tavily API key from environment variables.
    # strip() removes unnecessary spaces.
    api_key = (os.getenv("TAVILY_API_KEY") or "").strip()

    # If an API key exists, try searching scholarly websites.
    if api_key:
        try:
            # Search academic websites using Tavily.
            web = search_tavily(topic, api_key)

        except Exception as e:  # noqa: BLE001 - web search is optional
            # If Tavily fails, save a warning.
            # arXiv results can still be used.
            warnings.append(f"Tavily search failed ({e})")

    else:
        # If no Tavily key exists, continue with arXiv only.
        warnings.append("TAVILY_API_KEY not set; searching arXiv only")

    # -------------------- STEP 3: REMOVE DUPLICATES --------------------

    # Create sets containing standardized titles of arXiv papers.
    seen_titles = {_title_key(p.title) for p in arxiv}

    # Create sets containing standardized URLs of arXiv papers.
    seen_urls = {_url_key(p.abs_url) for p in arxiv if p.abs_url}

    # This list will store only unique Tavily papers.
    unique = []

    # Check every Tavily paper against existing arXiv results.
    for p in web:

        # Generate standardized title and URL keys.
        t, u = _title_key(p.title), _url_key(p.abs_url)

        # If either title or URL already exists, skip this paper.
        if t in seen_titles or u in seen_urls:
            continue

        # Otherwise, add its title and URL to the tracking sets.
        # This also prevents duplicate Tavily results.
        seen_titles.add(t)
        seen_urls.add(u)

        # Store the unique paper.
        unique.append(p)

    # -------------------- STEP 4: COMBINE RESULTS --------------------

    # Return arXiv papers first, followed by unique Tavily papers.
    # The total number of results will not exceed max_results.
    #
    # Also return warnings so the frontend or calling function
    # can display source-related issues to the user.
    return arxiv[: max_results - len(unique)] + unique, warnings
