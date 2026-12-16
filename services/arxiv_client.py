"""arXiv API client (Phase 2). Standard library only, no API key needed.

Follows arXiv API guidelines: one request at a time, at least 3 seconds
between requests, identifying User-Agent, backoff on 429/503.
"""

import re
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from typing import Dict, List, Optional

API_URL = "https://export.arxiv.org/api/query"
USER_AGENT = "multi-agent-research-assistant/0.2 (college project)"
MIN_DELAY_SECONDS = 3.0
MAX_RETRIES = 3
TIMEOUT_SECONDS = 30

NS = {
    "atom": "http://www.w3.org/2005/Atom",
    "arxiv": "http://arxiv.org/schemas/atom",
}

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "by", "for", "from", "in", "into",
    "is", "of", "on", "or", "the", "to", "with", "using", "use", "via",
    "applications", "application", "overview", "review", "study", "studies",
    "role", "impact", "recent", "current", "about", "its", "their",
}

_last_request_time = 0.0


class ArxivError(Exception):
    """Raised when the arXiv API request or parsing fails."""


@dataclass
class Paper:
    arxiv_id: str
    title: str
    authors: List[str] = field(default_factory=list)
    abstract: str = "No abstract available."
    published: str = "Unknown"
    categories: List[str] = field(default_factory=list)
    doi: Optional[str] = None
    abs_url: str = ""
    pdf_url: str = ""
    relevance: float = 0.0
    source: str = "arXiv"


# ---------------------------------------------------------------- helpers

def _clean(text: Optional[str]) -> str:
    """Collapse all whitespace/newlines into single spaces."""
    return re.sub(r"\s+", " ", text or "").strip()


def extract_keywords(topic: str, limit: int = 6) -> List[str]:
    """Turn a topic into a short list of meaningful search keywords."""
    seen: List[str] = []
    for word in re.findall(r"[A-Za-z0-9][A-Za-z0-9\-]*", topic.lower()):
        if word not in STOPWORDS and word not in seen:
            seen.append(word)
    return seen[:limit]


def _build_query(keywords: List[str], operator: str) -> str:
    return f" {operator} ".join(f"all:{k}" for k in keywords)


def _wait_for_rate_limit() -> None:
    global _last_request_time
    elapsed = time.monotonic() - _last_request_time
    if elapsed < MIN_DELAY_SECONDS:
        time.sleep(MIN_DELAY_SECONDS - elapsed)


def _fetch(params: Dict[str, str]) -> bytes:
    """Perform one polite, retrying GET request to the arXiv API."""
    global _last_request_time
    url = f"{API_URL}?{urllib.parse.urlencode(params)}"
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})

    last_error = "unknown error"
    for attempt in range(1, MAX_RETRIES + 1):
        _wait_for_rate_limit()
        try:
            with urllib.request.urlopen(request, timeout=TIMEOUT_SECONDS) as r:
                data = r.read()
            _last_request_time = time.monotonic()
            return data
        except urllib.error.HTTPError as e:
            _last_request_time = time.monotonic()
            last_error = f"HTTP {e.code}"
            if e.code in (429, 503) and attempt < MAX_RETRIES:
                retry_after = e.headers.get("Retry-After") if e.headers else None
                delay = int(retry_after) if retry_after and retry_after.isdigit() else 5 * attempt
                time.sleep(delay)
                continue
            raise ArxivError(f"arXiv API returned {last_error}.") from e
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            _last_request_time = time.monotonic()
            last_error = str(e)
            if attempt < MAX_RETRIES:
                time.sleep(5 * attempt)
                continue

    raise ArxivError(
        f"Could not reach arXiv after {MAX_RETRIES} attempts ({last_error}). "
        "Check your internet connection."
    )


def _parse_entry(entry: ET.Element) -> Optional[Paper]:
    abs_url = _clean(entry.findtext("atom:id", default="", namespaces=NS))
    title = _clean(entry.findtext("atom:title", default="", namespaces=NS))

    # arXiv reports query problems as an Atom entry pointing at /api/errors
    if "api/errors" in abs_url:
        summary = _clean(entry.findtext("atom:summary", default="", namespaces=NS))
        raise ArxivError(f"arXiv rejected the query: {summary or title}")

    if not abs_url or not title:
        return None  # unusable entry, skip

    arxiv_id = abs_url.rsplit("/abs/", 1)[-1]

    authors = [
        _clean(a.findtext("atom:name", default="", namespaces=NS))
        for a in entry.findall("atom:author", NS)
    ]
    authors = [a for a in authors if a] or ["Unknown"]

    categories = [
        c.get("term", "") for c in entry.findall("atom:category", NS) if c.get("term")
    ]

    pdf_url = ""
    for link in entry.findall("atom:link", NS):
        if link.get("title") == "pdf":
            pdf_url = link.get("href", "")
    if not pdf_url:
        pdf_url = abs_url.replace("/abs/", "/pdf/")

    published = _clean(entry.findtext("atom:published", default="", namespaces=NS))
    doi = _clean(entry.findtext("arxiv:doi", default="", namespaces=NS)) or None

    return Paper(
        arxiv_id=arxiv_id,
        title=title,
        authors=authors,
        abstract=_clean(entry.findtext("atom:summary", default="", namespaces=NS))
        or "No abstract available.",
        published=published[:10] if published else "Unknown",
        categories=categories,
        doi=doi,
        abs_url=abs_url,
        pdf_url=pdf_url,
    )


def _parse_feed(xml_bytes: bytes) -> List[Paper]:
    try:
        root = ET.fromstring(xml_bytes)
    except ET.ParseError as e:
        raise ArxivError(f"Could not parse arXiv response: {e}") from e

    papers = []
    for entry in root.findall("atom:entry", NS):
        paper = _parse_entry(entry)
        if paper:
            papers.append(paper)
    return papers


def _score(paper: Paper, keywords: List[str]) -> float:
    """Fraction of keywords present in the title + abstract."""
    text = f"{paper.title} {paper.abstract}".lower()
    return sum(1 for k in keywords if k in text) / len(keywords)


def _query_papers(keywords: List[str], operator: str, count: int) -> List[Paper]:
    params = {
        "search_query": _build_query(keywords, operator),
        "start": "0",
        "max_results": str(count),
        "sortBy": "relevance",
        "sortOrder": "descending",
    }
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
    keywords = extract_keywords(topic)
    if not keywords:
        raise ArxivError("The topic has no usable keywords for searching.")

    fetch_count = min(max_results * 2, 30)
    candidates = _query_papers(keywords, "AND", fetch_count)

    # Too few strict matches: broaden to ANY keyword
    if len(candidates) < min_wanted and len(keywords) > 1:
        broad = _query_papers(keywords, "OR", fetch_count)
        known = {p.arxiv_id for p in candidates}
        candidates += [p for p in broad if p.arxiv_id not in known]

    relevant = []
    for rank, paper in enumerate(candidates):
        paper.relevance = _score(paper, keywords)
        if paper.relevance >= min_relevance:
            relevant.append((paper.relevance, -rank, paper))

    # Highest keyword coverage first, then arXiv's own relevance order
    relevant.sort(key=lambda t: (t[0], t[1]), reverse=True)
    return [p for _, _, p in relevant][:max_results]


def format_papers_for_prompt(papers: List[Paper], max_abstract_chars: int = 700) -> str:
    """Plain-text block of numbered papers for agent prompts."""
    if not papers:
        return "No papers were retrieved for this topic."

    blocks = []
    for i, p in enumerate(papers, start=1):
        abstract = p.abstract
        if len(abstract) > max_abstract_chars:
            abstract = abstract[:max_abstract_chars].rsplit(" ", 1)[0] + " ..."
        if p.source != "arXiv":
            blocks.append(
                f"[{i}] {p.title}\n"
                f"Source: {p.source} (may not be peer reviewed)\n"
                f"Link: {p.abs_url}\n"
                f"Excerpt (not the full abstract): {abstract}"
            )
            continue
        blocks.append(
            f"[{i}] {p.title}\n"
            f"Authors: {', '.join(p.authors[:6])}{' et al.' if len(p.authors) > 6 else ''}\n"
            f"Published: {p.published} | Categories: {', '.join(p.categories) or 'N/A'}\n"
            f"Link: {p.abs_url}\n"
            f"Abstract: {abstract}"
        )
    return "\n\n".join(blocks)


def format_references_markdown(papers: List[Paper]) -> str:
    """Markdown reference list built from real API data (no LLM involved)."""
    if not papers:
        return "_No papers were retrieved for this topic._"

    lines = []
    for i, p in enumerate(papers, start=1):
        if p.source != "arXiv":
            lines.append(f"[{i}] {p.title}. Web source. [Link]({p.abs_url})")
            continue
        authors = ", ".join(p.authors[:6]) + (" et al." if len(p.authors) > 6 else "")
        year = p.published[:4] if p.published != "Unknown" else "n.d."
        line = f"[{i}] {authors} ({year}). {p.title}. arXiv:{p.arxiv_id}. [Abstract]({p.abs_url}) | [PDF]({p.pdf_url})"
        if p.doi:
            line += f" | [DOI](https://doi.org/{p.doi})"
        lines.append(line)
    return "\n\n".join(lines)