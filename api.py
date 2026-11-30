"""FastAPI backend connecting the web UI to the CrewAI research workflow."""

import os

# Keep CrewAI telemetry quiet when running in a background thread
os.environ.setdefault("OTEL_SDK_DISABLED", "true")

import copy
import threading
import traceback
import uuid
from contextlib import contextmanager
from dataclasses import asdict
from datetime import datetime
from typing import Any, Dict

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from config.llm_config import ConfigError, get_llm
from main import build_crew, explain_error, save_report
from services.arxiv_client import (
    ArxivError,
    format_papers_for_prompt,
    format_references_markdown,
    search_arxiv,
)

# Keys must match AGENTS[].key in frontend/js/config.js (pipeline order)
AGENT_KEYS = ["researcher", "literature_analyst", "fact_checker", "report_writer"]

# CrewAI agent role -> UI key
ROLE_TO_KEY = {
    "Research Specialist": "researcher",
    "Literature Analyst": "literature_analyst",
    "Fact Checker": "fact_checker",
    "Research Report Writer": "report_writer",
}

WORKING_MESSAGE = {
    "researcher": "Researching the topic using the retrieved papers…",
    "literature_analyst": "Comparing papers and identifying gaps…",
    "fact_checker": "Assessing claims for support and consistency…",
    "report_writer": "Writing the final report…",
}

FRONTEND_ORIGINS = ["http://127.0.0.1:5500", "http://localhost:5500"]
MAX_JOBS = 20

app = FastAPI(title="Agentic Research Assistant API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in os.getenv("ALLOWED_ORIGINS", "http://127.0.0.1:5500,http://localhost:5500").split(",")],
    allow_methods=["*"],
    allow_headers=["*"],
)

_jobs: Dict[str, Dict[str, Any]] = {}
_lock = threading.Lock()


# ------------------------------------------------------------ job helpers

def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


@contextmanager
def _job(job_id: str):
    """Locked access to one job dict."""
    with _lock:
        yield _jobs[job_id]


def _new_job(topic: str, description: str) -> Dict[str, Any]:
    return {
        "status": "queued",
        "topic": topic,
        "description": description,
        "agents": {
            k: {"status": "idle", "progress": None, "message": ""} for k in AGENT_KEYS
        },
        "papers": [],
        "report_markdown": "",
        "events": [],
        "error": None,
        "output_file": None,
        "created": _now(),
    }


def _event(job: Dict[str, Any], message: str, agent: str = None) -> None:
    job["events"].append({"time": _now(), "agent": agent, "message": message})


def _set_agent(job: Dict[str, Any], key: str, status: str, message: str = "") -> None:
    a = job["agents"][key]
    a["status"] = status
    a["progress"] = 100 if status == "completed" else None  # None = indeterminate bar
    a["message"] = message


def _prune_jobs() -> None:
    finished = [k for k, j in _jobs.items() if j["status"] in ("completed", "failed")]
    while len(_jobs) > MAX_JOBS and finished:
        _jobs.pop(finished.pop(0), None)


# ----------------------------------------------------------------- worker

def _run_job(job_id: str, topic: str, description: str) -> None:
    # The optional description steers the agents; arXiv is searched with the pure topic
    agent_topic = f"{topic} (focus: {description})" if description else topic

    def on_task_done(output) -> None:
        """Called by CrewAI when each task finishes."""
        with _job(job_id) as j:
            key = ROLE_TO_KEY.get(getattr(output, "agent", None))
            if key is None:  # fallback: first agent not completed yet
                key = next(
                    (k for k in AGENT_KEYS if j["agents"][k]["status"] != "completed"),
                    None,
                )
            if key is None:
                return
            i = AGENT_KEYS.index(key)
            last = i == len(AGENT_KEYS) - 1
            _set_agent(
                j, key, "completed",
                "Final report produced" if last else "Output passed to the next agent",
            )
            _event(j, "Finished", key)
            if not last:
                nxt = AGENT_KEYS[i + 1]
                _set_agent(j, nxt, "running", WORKING_MESSAGE[nxt])
                _event(j, "Started", nxt)

    try:
        with _job(job_id) as j:
            j["status"] = "running"
            _set_agent(j, "researcher", "running", "Retrieving papers from arXiv…")
            _event(j, f"Searching arXiv for: {topic}", "researcher")

        # --- Phase 2: arXiv retrieval (never aborts the run) ---
        papers = []
        try:
            papers = search_arxiv(topic, max_results=8)
            note = (
                f"Retrieved {len(papers)} relevant papers from arXiv"
                if papers
                else "No relevant arXiv papers found; continuing without papers"
            )
        except ArxivError as e:
            note = f"arXiv unavailable ({e}); continuing without papers"

        with _job(job_id) as j:
            j["papers"] = [asdict(p) for p in papers]
            _event(j, note, "researcher")
            _set_agent(j, "researcher", "running", WORKING_MESSAGE["researcher"])

        # --- Phase 1: the four-agent CrewAI workflow ---
        crew = build_crew(task_callback=on_task_done)
        result = crew.kickoff(
            inputs={"topic": agent_topic, "papers": format_papers_for_prompt(papers)}
        )

        report = (result.raw or "").strip()
        if not report:
            raise RuntimeError("The final report is empty.")
        report += "\n\n## References\n\n" + format_references_markdown(papers) + "\n"
        path = save_report(topic, report)

        with _job(job_id) as j:
            # kickoff() returned successfully, so every stage ran
            for k in AGENT_KEYS:
                if j["agents"][k]["status"] != "completed":
                    _set_agent(j, k, "completed", "Done")
            j["report_markdown"] = report
            j["output_file"] = str(path)
            j["status"] = "completed"
            _event(j, f"Report saved to {path.name}")

    except Exception as e:  # noqa: BLE001 - report any failure to the UI
        traceback.print_exc()
        with _job(job_id) as j:
            running = next(
                (k for k in AGENT_KEYS if j["agents"][k]["status"] == "running"), None
            )
            if running:
                _set_agent(j, running, "failed", "Stopped with an error")
            j["status"] = "failed"
            j["error"] = f"{type(e).__name__}: {str(e)[:400]}. {explain_error(e)}"
            _event(j, "Run failed", running)


# -------------------------------------------------------------- endpoints

class ResearchRequest(BaseModel):
    topic: str
    description: str = ""


@app.get("/api/health")
def health():
    return {"status": "ok"}


@app.post("/api/research")
def start_research(req: ResearchRequest):
    topic = " ".join(req.topic.split())
    description = " ".join(req.description.split())

    if len(topic) < 3:
        raise HTTPException(status_code=400, detail="Topic must be at least 3 characters.")
    if len(topic) > 200:
        raise HTTPException(status_code=400, detail="Topic must be at most 200 characters.")
    if len(description) > 1000:
        raise HTTPException(status_code=400, detail="Description must be at most 1000 characters.")

    # Fail fast on a missing/placeholder Groq key
    try:
        get_llm()
    except ConfigError as e:
        raise HTTPException(status_code=500, detail=str(e))

    with _lock:
        # One run at a time: respects arXiv's request limits and Groq's rate limits
        if any(j["status"] in ("queued", "running") for j in _jobs.values()):
            raise HTTPException(
                status_code=409,
                detail="Another research run is already in progress. Please wait for it to finish.",
            )
        job_id = uuid.uuid4().hex[:12]
        _jobs[job_id] = _new_job(topic, description)
        _prune_jobs()

    threading.Thread(
        target=_run_job, args=(job_id, topic, description), daemon=True
    ).start()
    return {"job_id": job_id}


@app.get("/api/research/{job_id}")
def get_research(job_id: str):
    with _lock:
        job = _jobs.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Job not found.")
        return copy.deepcopy(job)