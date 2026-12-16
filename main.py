
"""Multi-Agent AI Research Assistant: CrewAI + Groq + arXiv (Phase 2)."""

import re
import sys
from datetime import datetime
from pathlib import Path

from crewai import Crew, Process

from agents.fact_checker import create_fact_checker
from agents.literature_analyst import create_literature_analyst
from agents.report_writer import create_report_writer
from agents.researcher import create_researcher
from config.llm_config import ConfigError, get_llm
from services.arxiv_client import (
    format_papers_for_prompt,
    format_references_markdown,
)
from services.paper_search import search_papers
from tasks.fact_check_task import create_fact_check_task
from tasks.literature_task import create_literature_task
from tasks.report_task import create_report_task
from tasks.research_task import create_research_task

OUTPUT_DIR = Path("outputs")


def build_crew(task_callback=None) -> Crew:
    """Create fresh agents, tasks and the crew (shared Groq LLM)."""

    llm = get_llm(temperature=0.3, max_tokens=3000)

    researcher = create_researcher(llm)
    analyst = create_literature_analyst(llm)
    checker = create_fact_checker(llm)
    writer = create_report_writer(llm)

    research_task = create_research_task(researcher)
    literature_task = create_literature_task(
        analyst, context=[research_task]
    )
    fact_check_task = create_fact_check_task(
        checker, context=[research_task, literature_task]
    )
    report_task = create_report_task(
        writer, context=[research_task, literature_task, fact_check_task]
    )

    # Attach callback to all four tasks if provided
    if task_callback is not None:
        for t in (
            research_task,
            literature_task,
            fact_check_task,
            report_task,
        ):
            t.callback = task_callback

    return Crew(
        agents=[researcher, analyst, checker, writer],
        tasks=[
            research_task,
            literature_task,
            fact_check_task,
            report_task,
        ],
        process=Process.sequential,
        verbose=True,
    )


def slugify(text: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", text.strip().lower()).strip("_")
    return slug[:50] or "report"


def save_report(topic: str, content: str) -> Path:
    OUTPUT_DIR.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = OUTPUT_DIR / f"{slugify(topic)}_{stamp}.md"
    path.write_text(content, encoding="utf-8")
    return path


def explain_error(e: Exception) -> str:
    msg = str(e).lower()

    if ("rate" in msg and "limit" in msg) or "429" in msg:
        return (
            "Groq rate limit reached. Wait about a minute and run again, "
            "or choose a shorter topic."
        )

    if "401" in msg or "invalid api key" in msg or "authentication" in msg:
        return "Invalid Groq API key. Check GROQ_API_KEY in your .env file."

    if "decommissioned" in msg or ("model" in msg and "not found" in msg):
        return "Model unavailable. Update GROQ_MODEL in .env (see Groq docs)."

    if "connection" in msg or "timeout" in msg:
        return "Network problem. Check your internet connection and retry."

    return "Unexpected failure. See the error above."


def fetch_papers(topic: str):
    """Fetch arXiv papers. Never stops the workflow if arXiv fails."""

    print("\n[Phase 2] Searching arXiv and the web for papers...")

    papers, warnings = search_papers(topic, max_results=8)

    for warning in warnings:
        print(f"[SEARCH WARNING] {warning}")

    if not papers:
        print("[SEARCH WARNING] No relevant papers found. Continuing without papers.")

    else:
        print(f"[Phase 2] Retrieved {len(papers)} relevant papers:")

        for i, p in enumerate(papers, start=1):
            print(f"  [{i}] {p.title} ({p.source}, {p.published})")

    return papers


def run_once(topic: str) -> bool:

    try:
        crew = build_crew()

    except ConfigError as e:
        print(f"\n[CONFIG ERROR] {e}")
        return False

    papers = fetch_papers(topic)
    papers_text = format_papers_for_prompt(papers)

    print(f"\nStarting workflow for topic: {topic}\n")

    try:
        result = crew.kickoff(
            inputs={
                "topic": topic,
                "papers": papers_text,
            }
        )

    except Exception as e:
        print(f"\n[EXECUTION ERROR] {type(e).__name__}: {e}")
        print(f"Hint: {explain_error(e)}")
        return False

    stage_names = [
        "Researcher",
        "Literature Analyst",
        "Fact Checker",
        "Report Writer",
    ]

    print("\n===== WORKFLOW VERIFICATION =====")

    for name, out in zip(stage_names, result.tasks_output):
        print(f"{name:<20} output length: {len(out.raw)} characters")

    report = (result.raw or "").strip()

    if not report:
        print("\n[ERROR] The final report is empty.")
        return False

    # Append the real, API-sourced references (not written by the LLM)
    report += "\n\n## References\n\n" + format_references_markdown(papers) + "\n"

    print("\n===== FINAL RESEARCH REPORT =====\n")
    print(report)

    path = save_report(topic, report)

    print(f"\nReport saved to: {path.resolve()}")

    return True


def main() -> None:

    print("=== Multi-Agent AI Research Assistant ===")
    print("Type 'quit' to exit.\n")

    while True:

        try:
            topic = input("Enter a research topic: ").strip()

        except (KeyboardInterrupt, EOFError):
            print("\nExiting.")
            sys.exit(0)

        if topic.lower() in {"quit", "exit", "q"}:
            print("Goodbye.")
            break

        if not topic:
            print("Please enter a topic.\n")
            continue

        run_once(topic)

        print("\n" + "=" * 50 + "\n")


if __name__ == "__main__":
    main()
