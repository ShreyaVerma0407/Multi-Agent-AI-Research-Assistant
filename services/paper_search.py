"""Combined paper search: arXiv plus Tavily (limited to scholarly sites)."""

import json
import os
import re
import urllib.request
from typing import List, Tuple

from services.arxiv_client import (
    ArxivError,
    Paper,
    _clean,
    _score,
    extract_keywords,
    search_arxiv,
)

TAVILY_URL = "https://api.tavily.com/search"
WEB_SLOTS = 4  # places reserved for non-arXiv results

# Edit this list to suit your research field
SCHOLARLY_DOMAINS = [
    "aclanthology.org", "openreview.net", "proceedings.mlr.press",
    "proceedings.neurips.cc", "openaccess.thecvf.com", "dl.acm.org",
    "ieeexplore.ieee.org", "link.springer.com", "nature.com",
    "sciencedirect.com", "pmc.ncbi.nlm.nih.gov", "pubmed.ncbi.nlm.nih.gov",
    "mdpi.com", "frontiersin.org", "journals.plos.org",
]

# URL fragments of pages that are about a paper but are not the paper itself
SKIP_URL_PARTS = ["/review_report"]

_SITE_SUFFIX = re.compile(
    r"\s+-\s+(ScienceDirect|SpringerLink|Springer|Nature|PubMed|PMC|MDPI|Frontiers)\s*$",
    re.IGNORECASE,
)


def _clean_title(title: str) -> str:
    """Drop site suffixes such as ' | IEEE Journals & Magazine | IEEE Xplore'."""
    title = re.split(r"\s+\|\s+", title)[0]
    return _SITE_SUFFIX.sub("", title).strip()


def _title_key(title: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", _clean_title(title).lower())


def _url_key(url: str) -> str:
    """Same page with http/https, www or a trailing slash gets the same key."""
    return re.sub(r"^https?://(www\.)?", "", url).rstrip("/").lower()


def _clean_excerpt(text: str) -> str:
    """Remove stray Markdown headings and a leading 'Abstract:' from web text."""
    text = re.sub(r"(^|\s)#{1,6}\s*", r"\1", text)
    return re.sub(r"^\s*Abstract\s*:\s*", "", text, flags=re.IGNORECASE).strip()


def search_tavily(topic: str, api_key: str, max_results: int = WEB_SLOTS) -> List[Paper]:
    body = {
        "query": f"{topic} research paper"[:400],
        "search_depth": "basic",
        "max_results": max_results * 2,
        "include_domains": SCHOLARLY_DOMAINS,
    }
    request = urllib.request.Request(
        TAVILY_URL,
        data=json.dumps(body).encode(),
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        results = json.load(response).get("results", [])

    keywords = extract_keywords(topic)
    papers = []
    for item in results:
        title = _clean_title(_clean(item.get("title")))
        url = item.get("url") or ""
        excerpt = _clean_excerpt(_clean(item.get("content")))
        if not (title and excerpt and url.startswith(("http://", "https://"))):
            continue
        if any(part in url for part in SKIP_URL_PARTS):
            continue
        # Markdown link syntax breaks on spaces and brackets
        url = url.replace(" ", "%20").replace("(", "%28").replace(")", "%29")
        paper = Paper(
            arxiv_id="",
            title=title,
            authors=[_url_key(url).split("/")[0]],  # site name, shown instead of "Unknown"
            abstract=excerpt,
            abs_url=url,
            source="Web (Tavily)",
        )
        paper.relevance = _score(paper, keywords) if keywords else 0.0
        if paper.relevance >= 0.5:
            papers.append(paper)
    return papers[:max_results]


def search_papers(topic: str, max_results: int = 8) -> Tuple[List[Paper], List[str]]:
    """Return (papers, warnings). A failing source never stops the run."""
    warnings, arxiv, web = [], [], []

    try:
        arxiv = search_arxiv(topic, max_results=max_results)
    except ArxivError as e:
        warnings.append(f"arXiv unavailable ({e})")

    api_key = (os.getenv("TAVILY_API_KEY") or "").strip()
    if api_key:
        try:
            web = search_tavily(topic, api_key)
        except Exception as e:  # noqa: BLE001 - web search is optional
            warnings.append(f"Tavily search failed ({e})")
    else:
        warnings.append("TAVILY_API_KEY not set; searching arXiv only")

    # Skip web results that repeat a paper by title or by URL
    seen_titles = {_title_key(p.title) for p in arxiv}
    seen_urls = {_url_key(p.abs_url) for p in arxiv if p.abs_url}
    unique = []
    for p in web:
        t, u = _title_key(p.title), _url_key(p.abs_url)
        if t in seen_titles or u in seen_urls:
            continue
        seen_titles.add(t)
        seen_urls.add(u)
        unique.append(p)

    return arxiv[: max_results - len(unique)] + unique, warnings