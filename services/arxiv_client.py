
"""arXiv API client (Phase 2). Standard library only, no API key needed.

Follows arXiv API guidelines: one request at a time, at least 3 seconds
between requests, identifying User-Agent, backoff on 429/503.
"""

# re: Used for regular expressions and text processing.
import re

# time: Used to introduce delays between API requests and retries.
import time

# urllib.error: Handles HTTP errors, URL errors and network failures.
import urllib.error

# urllib.parse: Encodes query parameters into a URL-safe format.
import urllib.parse

# urllib.request: Sends HTTP requests to the arXiv API.
import urllib.request

# ElementTree: Parses the XML response returned by arXiv.
import xml.etree.ElementTree as ET

# dataclass: Automatically generates methods like __init__ for a class.
# field: Creates default values for attributes such as empty lists.
from dataclasses import dataclass, field

# Type hints used to specify expected data types.
from typing import Dict, List, Optional


# Base URL of the arXiv API.
API_URL = "https://export.arxiv.org/api/query"

# Identifies our application when making requests to arXiv.
# This helps arXiv identify the application sending requests.
USER_AGENT = "multi-agent-research-assistant/0.2 (college project)"

# Minimum 3-second gap between consecutive API requests.
MIN_DELAY_SECONDS = 3.0

# Maximum number of attempts if a request fails.
MAX_RETRIES = 3

# Maximum time to wait for an API response.
TIMEOUT_SECONDS = 30


# XML namespaces used in the arXiv API response.
# Atom contains standard paper information.
# arXiv contains additional arXiv-specific information such as DOI.
NS = {
    "atom": "http://www.w3.org/2005/Atom",
    "arxiv": "http://arxiv.org/schemas/atom",
}


# Common words that do not add much meaning to a research topic.
# These are removed during keyword extraction.
STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "by", "for", "from", "in", "into",
    "is", "of", "on", "or", "the", "to", "with", "using", "use", "via",
    "applications", "application", "overview", "review", "study", "studies",
    "role", "impact", "recent", "current", "about", "its", "their",
}


# Stores the time at which the previous API request was completed.
# Initially set to 0 because no request has been made yet.
_last_request_time = 0.0


# Custom exception used when something goes wrong with the arXiv API.
# Instead of handling different errors everywhere, we use ArxivError.
class ArxivError(Exception):
    """Raised when the arXiv API request or parsing fails."""


# Dataclass representing one research paper.
# It stores all the information retrieved about a paper.
@dataclass
class Paper:

    # Unique arXiv paper identifier.
    arxiv_id: str

    # Title of the research paper.
    title: str

    # Names of the paper's authors.
    # default_factory=list creates a separate empty list for every object.
    authors: List[str] = field(default_factory=list)

    # Abstract or summary of the research paper.
    abstract: str = "No abstract available."

    # Publication date of the paper.
    published: str = "Unknown"

    # Research categories assigned by arXiv.
    categories: List[str] = field(default_factory=list)

    # DOI (Digital Object Identifier), if available.
    # Optional means this field can also contain None.
    doi: Optional[str] = None

    # URL of the paper's abstract page.
    abs_url: str = ""

    # Direct URL of the paper's PDF.
    pdf_url: str = ""

    # Relevance score indicating how closely the paper matches the topic.
    relevance: float = 0.0

    # Identifies the source from which the paper was obtained.
    source: str = "arXiv"


# ---------------------------------------------------------------- helpers


def _clean(text: Optional[str]) -> str:
    """Collapse all whitespace/newlines into single spaces."""

    # Replace multiple spaces, tabs and newlines with a single space.
    # If text is None, use an empty string instead.
    return re.sub(r"\s+", " ", text or "").strip()


def extract_keywords(topic: str, limit: int = 6) -> List[str]:
    """Turn a topic into a short list of meaningful search keywords."""

    # Store extracted keywords without duplicates.
    seen: List[str] = []

    # Find words containing letters, numbers and optional hyphens.
    # Convert the topic to lowercase for consistent comparison.
    for word in re.findall(r"[A-Za-z0-9][A-Za-z0-9\-]*", topic.lower()):

        # Ignore common stopwords and already extracted keywords.
        if word not in STOPWORDS and word not in seen:

            # Add meaningful and unique words to the keyword list.
            seen.append(word)

    # Return only the first 'limit' keywords.
    # By default, a maximum of 6 keywords is returned.
    return seen[:limit]


def _build_query(keywords: List[str], operator: str) -> str:

    # Convert keywords into the search format accepted by arXiv.
    # all: searches for a keyword across all searchable fields.
    #
    # Example:
    # keywords = ["neural", "networks"]
    # operator = "AND"
    # Result = "all:neural AND all:networks"
    #
    # AND means all keywords must match.
    # OR means at least one keyword must match.
    return f" {operator} ".join(f"all:{k}" for k in keywords)


def _wait_for_rate_limit() -> None:

    # global allows this function to access the variable outside the function.
    global _last_request_time

    # Calculate how much time has passed since the last request.
    # monotonic() is used because it is reliable for measuring elapsed time.
    elapsed = time.monotonic() - _last_request_time

    # If less than 3 seconds have passed, wait for the remaining time.
    if elapsed < MIN_DELAY_SECONDS:
        time.sleep(MIN_DELAY_SECONDS - elapsed)


def _fetch(params: Dict[str, str]) -> bytes:
    """Perform one polite, retrying GET request to the arXiv API."""

    # Access the shared variable storing the previous request time.
    global _last_request_time

    # Convert parameters into URL-encoded query parameters.
    # Example: search_query=all:neural becomes URL-safe.
    url = f"{API_URL}?{urllib.parse.urlencode(params)}"

    # Create an HTTP GET request with our identifying User-Agent.
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})

    # Stores the most recent error in case all attempts fail.
    last_error = "unknown error"

    # Try making the API request up to MAX_RETRIES times.
    for attempt in range(1, MAX_RETRIES + 1):

        # Ensure the minimum delay between requests.
        _wait_for_rate_limit()

        try:
            # Send the request and wait up to TIMEOUT_SECONDS.
            with urllib.request.urlopen(request, timeout=TIMEOUT_SECONDS) as r:

                # Read the API response as raw bytes.
                # XML parsing will happen later.
                data = r.read()

            # Update the time after a successful request.
            _last_request_time = time.monotonic()

            # Return the XML response data.
            return data

        except urllib.error.HTTPError as e:

            # Update request time even if the server returned an HTTP error.
            _last_request_time = time.monotonic()

            # Store the HTTP error code.
            last_error = f"HTTP {e.code}"

            # HTTP 429 = Too Many Requests.
            # HTTP 503 = Service Unavailable.
            # Retry these errors if attempts are still available.
            if e.code in (429, 503) and attempt < MAX_RETRIES:

                # Check whether the server tells us how long to wait.
                retry_after = e.headers.get("Retry-After") if e.headers else None

                # Use the server-provided delay if it is a valid integer.
                # Otherwise use exponential-style increasing delays:
                # Attempt 1 -> 5 seconds
                # Attempt 2 -> 10 seconds
                delay = int(retry_after) if retry_after and retry_after.isdigit() else 5 * attempt

                # Wait before trying again.
                time.sleep(delay)

                # Skip the remaining code and start the next attempt.
                continue

            # If the error is not retryable or attempts are exhausted,
            # raise our custom exception.
            raise ArxivError(f"arXiv API returned {last_error}.") from e

        except (urllib.error.URLError, TimeoutError, OSError) as e:

            # Handle network problems, timeouts and operating system errors.
            _last_request_time = time.monotonic()

            # Save the error message.
            last_error = str(e)

            # If attempts remain, wait before retrying.
            if attempt < MAX_RETRIES:
                time.sleep(5 * attempt)
                continue

    # If all attempts fail, raise an informative custom error.
    raise ArxivError(
        f"Could not reach arXiv after {MAX_RETRIES} attempts ({last_error}). "
        "Check your internet connection."
    )


def _parse_entry(entry: ET.Element) -> Optional[Paper]:

    # Extract the abstract page URL from the XML entry.
    abs_url = _clean(entry.findtext("atom:id", default="", namespaces=NS))

    # Extract and clean the paper title.
    title = _clean(entry.findtext("atom:title", default="", namespaces=NS))

    # arXiv reports query errors through an Atom entry pointing to /api/errors.
    # Detect such entries and raise an error instead of treating them as papers.
    if "api/errors" in abs_url:

        # Extract the error description from the response.
        summary = _clean(entry.findtext("atom:summary", default="", namespaces=NS))

        # Raise an error with the API's explanation.
        raise ArxivError(f"arXiv rejected the query: {summary or title}")

    # If title or URL is missing, the entry cannot be used.
    if not abs_url or not title:
        return None  # Skip this unusable entry.

    # Extract the arXiv ID from the abstract URL.
    # Example: https://arxiv.org/abs/2401.12345
    # Result: 2401.12345
    arxiv_id = abs_url.rsplit("/abs/", 1)[-1]

    # Extract all author names from the XML.
    authors = [
        _clean(a.findtext("atom:name", default="", namespaces=NS))
        for a in entry.findall("atom:author", NS)
    ]

    # Remove empty author names.
    # If no author is found, use "Unknown".
    authors = [a for a in authors if a] or ["Unknown"]

    # Extract the categories assigned to the research paper.
    # Example: cs.AI, cs.LG, stat.ML.
    categories = [
        c.get("term", "") for c in entry.findall("atom:category", NS) if c.get("term")
    ]

    # Initially, no PDF URL is available.
    pdf_url = ""

    # Search through all links associated with the paper.
    for link in entry.findall("atom:link", NS):

        # Find the link specifically marked as the PDF.
        if link.get("title") == "pdf":

            # Extract the direct PDF URL.
            pdf_url = link.get("href", "")

    # If no PDF link was found, construct one from the abstract URL.
    if not pdf_url:
        pdf_url = abs_url.replace("/abs/", "/pdf/")

    # Extract the publication date.
    published = _clean(entry.findtext("atom:published", default="", namespaces=NS))

    # Extract the DOI from the arXiv-specific XML namespace.
    # If DOI is empty, store None instead.
    doi = _clean(entry.findtext("arxiv:doi", default="", namespaces=NS)) or None

    # Create and return a Paper object with all extracted information.
    return Paper(
        arxiv_id=arxiv_id,
        title=title,
        authors=authors,

        # Extract the abstract and use a fallback if it is missing.
        abstract=_clean(entry.findtext("atom:summary", default="", namespaces=NS))
        or "No abstract available.",

        # Keep only the date portion (YYYY-MM-DD).
        published=published[:10] if published else "Unknown",

        categories=categories,
        doi=doi,
        abs_url=abs_url,
        pdf_url=pdf_url,
    )


def _parse_feed(xml_bytes: bytes) -> List[Paper]:

    # Convert the XML response bytes into an XML tree.
    try:
        root = ET.fromstring(xml_bytes)

    # Handle invalid or malformed XML responses.
    except ET.ParseError as e:
        raise ArxivError(f"Could not parse arXiv response: {e}") from e

    # Store all successfully parsed research papers.
    papers = []

    # Find every Atom entry in the XML document.
    # Each entry represents one research paper.
    for entry in root.findall("atom:entry", NS):

        # Extract the information from the current entry.
        paper = _parse_entry(entry)

        # Add valid Paper objects to the list.
        if paper:
            papers.append(paper)

    # Return all successfully parsed papers.
    return papers


def _score(paper: Paper, keywords: List[str]) -> float:
    """Fraction of keywords present in the title + abstract."""

    # Combine the title and abstract into one lowercase string.
    text = f"{paper.title} {paper.abstract}".lower()

    # Count how many keywords appear in the combined text.
    # Divide by the total number of keywords to get a score between 0 and 1.
    #
    # Example:
    # Total keywords = 4
    # Matching keywords = 3
    # Score = 3/4 = 0.75
    return sum(1 for k in keywords if k in text) / len(keywords)


def _query_papers(keywords: List[str], operator: str, count: int) -> List[Paper]:

    # Prepare the parameters required by the arXiv API.
    params = {

        # Build the actual search query using AND or OR.
        "search_query": _build_query(keywords, operator),

        # Start retrieving results from the first result.
        "start": "0",

        # Maximum number of results to retrieve.
        "max_results": str(count),

        # Ask arXiv to sort results by relevance.
        "sortBy": "relevance",

        # Show the most relevant results first.
        "sortOrder": "descending",
    }

    # Fetch XML from arXiv, parse it and return Paper objects.
    return _parse_feed(_fetch(params))


# ------------------------------------------------------------- public API


def search_arxiv(
    topic: str,
    max_results: int = 8,
    min_relevance: float = 0.5,
    min_wanted: int = 5,
) -> List[Paper]:
    """Search arXiv for papers on a topic and return relevant ones.

    Returns an empty list if nothing relevant is found.
    Raises ArxivError on network/API failures.
    """

    # STEP 1: Extract meaningful keywords from the user's research topic.
    keywords = extract_keywords(topic)

    # If no usable keywords are found, searching is not possible.
    if not keywords:
        raise ArxivError("The topic has no usable keywords for searching.")

    # STEP 2: Decide how many candidate papers to retrieve.
    # Fetch twice the requested number to allow filtering.
    # But never fetch more than 30 papers.
    fetch_count = min(max_results * 2, 30)

    # STEP 3: Perform a strict search using AND.
    # Papers must match all the extracted keywords in arXiv's searchable fields.
    candidates = _query_papers(keywords, "AND", fetch_count)

    # STEP 4: Broaden the search if strict search gives too few results.
    # This improves coverage when the topic is very specific.
    if len(candidates) < min_wanted and len(keywords) > 1:

        # Search again using OR.
        # Now a paper can match any one of the keywords.
        broad = _query_papers(keywords, "OR", fetch_count)

        # Store the IDs of papers already found in the strict search.
        known = {p.arxiv_id for p in candidates}

        # Add only broad-search papers that are not already present.
        candidates += [p for p in broad if p.arxiv_id not in known]

    # STEP 5: Calculate the relevance score for every candidate.
    relevant = []

    # enumerate() gives each paper its position in the original search results.
    for rank, paper in enumerate(candidates):

        # Calculate keyword coverage using title and abstract.
        paper.relevance = _score(paper, keywords)

        # Keep papers whose score meets the minimum relevance threshold.
        if paper.relevance >= min_relevance:

            # Store:
            # 1. Relevance score.
            # 2. Negative rank to preserve original ordering in ties.
            # 3. Paper object itself.
            relevant.append((paper.relevance, -rank, paper))

    # STEP 6: Sort papers.
    # Higher relevance comes first.
    # If scores are equal, the earlier arXiv result comes first.
    relevant.sort(key=lambda t: (t[0], t[1]), reverse=True)

    # Extract the Paper objects and return only the requested number.
    return [p for _, _, p in relevant][:max_results]


def format_papers_for_prompt(papers: List[Paper], max_abstract_chars: int = 700) -> str:
    """Plain-text block of numbered papers for agent prompts."""

    # If there are no papers, return an informative message.
    if not papers:
        return "No papers were retrieved for this topic."

    # Store formatted paper descriptions.
    blocks = []

    # Process each paper and assign it a number starting from 1.
    for i, p in enumerate(papers, start=1):

        # Get the abstract.
        abstract = p.abstract

        # Limit abstract length to avoid sending excessively large prompts to agents.
        if len(abstract) > max_abstract_chars:

            # Cut the abstract at the maximum length.
            # rsplit(" ", 1) avoids cutting the final word in half.
            abstract = abstract[:max_abstract_chars].rsplit(" ", 1)[0] + " ..."

        # Handle papers obtained from sources other than arXiv.
        if p.source != "arXiv":

            # Create a shorter format for web results.
            blocks.append(
                f"[{i}] {p.title}\n"
                f"Source: {p.source} (may not be peer reviewed)\n"
                f"Link: {p.abs_url}\n"
                f"Excerpt (not the full abstract): {abstract}"
            )

            # Skip the remaining arXiv-specific formatting for this paper.
            continue

        # Format an arXiv paper with its authors, date, categories and abstract.
        blocks.append(
            f"[{i}] {p.title}\n"
            f"Authors: {', '.join(p.authors[:6])}{' et al.' if len(p.authors) > 6 else ''}\n"
            f"Published: {p.published} | Categories: {', '.join(p.categories) or 'N/A'}\n"
            f"Link: {p.abs_url}\n"
            f"Abstract: {abstract}"
        )

    # Join all formatted papers with two newline characters.
    # This produces a readable text block for the AI agents.
    return "\n\n".join(blocks)


def format_references_markdown(papers: List[Paper]) -> str:
    """Markdown reference list built from real API data (no LLM involved)."""

    # If no papers exist, return a message in italic Markdown.
    if not papers:
        return "_No papers were retrieved for this topic._"

    # Store the generated reference entries.
    lines = []

    # Process papers and assign reference numbers.
    for i, p in enumerate(papers, start=1):

        # Format references for papers obtained from non-arXiv websites.
        if p.source != "arXiv":

            # Provide title, source description and clickable link.
            lines.append(f"[{i}] {p.title}. Web source. [Link]({p.abs_url})")

            # Move to the next paper.
            continue

        # Get the first six author names.
        # If there are more than six, append "et al.".
        authors = ", ".join(p.authors[:6]) + (" et al." if len(p.authors) > 6 else "")

        # Extract publication year from the publication date.
        # If the date is unknown, use "n.d." (no date).
        year = p.published[:4] if p.published != "Unknown" else "n.d."

        # Build a Markdown reference containing author, year, title,
        # arXiv ID, abstract link and PDF link.
        line = f"[{i}] {authors} ({year}). {p.title}. arXiv:{p.arxiv_id}. [Abstract]({p.abs_url}) | [PDF]({p.pdf_url})"

        # If DOI is available, add a clickable DOI link.
        if p.doi:
            line += f" | [DOI](https://doi.org/{p.doi})"

        # Add the completed reference to the list.
        lines.append(line)

    # Combine all references with blank lines between them.
    return "\n\n".join(lines)
