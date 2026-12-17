"""FastAPI backend connecting the web UI to the CrewAI research workflow."""

import os

# Disable OpenTelemetry SDK functionality if not already configured.
os.environ.setdefault("OTEL_SDK_DISABLED", "true")

import copy
import threading
import traceback
import uuid
import re

from contextlib import contextmanager
from dataclasses import asdict
from datetime import datetime
from typing import Any, Dict

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

# Import LLM configuration and error handling.
from config.llm_config import ConfigError, get_llm

# Import CrewAI workflow functions.
from main import build_crew, explain_error, save_report

# Import arXiv formatting functions.
from services.arxiv_client import (
    format_papers_for_prompt,
    format_references_markdown,
)

# Import paper search function.
from services.paper_search import search_papers


# ------------------------------------------------------------
# AGENT CONFIGURATION
# ------------------------------------------------------------

AGENT_KEYS = [
    "researcher",
    "literature_analyst",
    "fact_checker",
    "report_writer"
]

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


# ------------------------------------------------------------
# APPLICATION CONFIGURATION
# ------------------------------------------------------------

FRONTEND_ORIGINS = [
    "http://127.0.0.1:5500",
    "http://localhost:5500"
]

MAX_JOBS = 20

app = FastAPI(title="Agentic Research Assistant API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        o.strip()
        for o in os.getenv("ALLOWED_ORIGINS", "").split(",")
        if o.strip()
    ] or FRONTEND_ORIGINS,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ------------------------------------------------------------
# JOB STORAGE AND THREAD SYNCHRONIZATION
# ------------------------------------------------------------

_jobs: Dict[str, Dict[str, Any]] = {}

_lock = threading.Lock()


# ------------------------------------------------------------
# JOB HELPER FUNCTIONS
# ------------------------------------------------------------

def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


@contextmanager
def _job(job_id: str):
    with _lock:
        yield _jobs[job_id]


def _new_job(topic: str, description: str) -> Dict[str, Any]:

    return {
        "status": "queued",
        "topic": topic,
        "description": description,

        "agents": {
            k: {
                "status": "idle",
                "progress": None,
                "message": ""
            }
            for k in AGENT_KEYS
        },

        "papers": [],
        "report_markdown": "",
        "events": [],
        "error": None,
        "output_file": None,
        "created": _now(),
    }


def _event(
    job: Dict[str, Any],
    message: str,
    agent: str = None
) -> None:

    job["events"].append({
        "time": _now(),
        "agent": agent,
        "message": message
    })


def _set_agent(
    job: Dict[str, Any],
    key: str,
    status: str,
    message: str = ""
) -> None:

    a = job["agents"][key]

    a["status"] = status
    a["progress"] = 100 if status == "completed" else None
    a["message"] = message


def _prune_jobs() -> None:

    finished = [
        k
        for k, j in _jobs.items()
        if j["status"] in ("completed", "failed")
    ]

    while len(_jobs) > MAX_JOBS and finished:
        _jobs.pop(finished.pop(0), None)


# ------------------------------------------------------------
# BACKGROUND RESEARCH WORKER
# ------------------------------------------------------------

def _run_job(
    job_id: str,
    topic: str,
    description: str
) -> None:

    agent_topic = (
        f"{topic} (focus: {description})"
        if description
        else topic
    )

    # --------------------------------------------------------
    # CALLBACK FUNCTION
    # --------------------------------------------------------

    def on_task_done(output) -> None:

        with _job(job_id) as j:

            key = ROLE_TO_KEY.get(
                getattr(output, "agent", None)
            )

            if key is None:

                key = next(
                    (
                        k
                        for k in AGENT_KEYS
                        if j["agents"][k]["status"] != "completed"
                    ),
                    None
                )

            if key is None:
                return

            i = AGENT_KEYS.index(key)

            last = i == len(AGENT_KEYS) - 1

            _set_agent(
                j,
                key,
                "completed",
                "Final report produced"
                if last
                else "Output passed to the next agent",
            )

            _event(j, "Finished", key)

            if not last:

                nxt = AGENT_KEYS[i + 1]

                _set_agent(
                    j,
                    nxt,
                    "running",
                    WORKING_MESSAGE[nxt]
                )

                _event(j, "Started", nxt)

    # --------------------------------------------------------
    # MAIN RESEARCH EXECUTION
    # --------------------------------------------------------

    try:

        with _job(job_id) as j:

            j["status"] = "running"

            _set_agent(
                j,
                "researcher",
                "running",
                "Retrieving papers…"
            )

            _event(
                j,
                f"Searching for papers on: {topic}",
                "researcher"
            )

        # ----------------------------------------------------
        # PHASE 1: PAPER RETRIEVAL
        # ----------------------------------------------------

        papers, warnings = search_papers(
            topic,
            max_results=8
        )

        if papers:
            note = f"Retrieved {len(papers)} relevant sources"
        else:
            note = "No relevant papers found; continuing without papers"

        if warnings:
            note += f" ({'; '.join(warnings)})"

        with _job(job_id) as j:

            j["papers"] = [
                asdict(p)
                for p in papers
            ]

            _event(j, note, "researcher")

            _set_agent(
                j,
                "researcher",
                "running",
                WORKING_MESSAGE["researcher"]
            )

        # ----------------------------------------------------
        # PHASE 2: CREWAI MULTI-AGENT WORKFLOW
        # ----------------------------------------------------

        crew = build_crew(
            task_callback=on_task_done
        )

        result = crew.kickoff(
            inputs={
                "topic": agent_topic,
                "papers": format_papers_for_prompt(papers)
            }
        )

        # ----------------------------------------------------
        # PHASE 3: FINAL REPORT PROCESSING
        # ----------------------------------------------------

        report = (result.raw or "").strip()

        if not report:
            raise RuntimeError("The final report is empty.")

        report += (
            "\n\n## References\n\n"
            + format_references_markdown(papers)
            + "\n"
        )

        path = save_report(topic, report)

        # ----------------------------------------------------
        # PHASE 4: MARK JOB AS COMPLETED
        # ----------------------------------------------------

        with _job(job_id) as j:

            for k in AGENT_KEYS:

                if j["agents"][k]["status"] != "completed":

                    _set_agent(
                        j,
                        k,
                        "completed",
                        "Done"
                    )

            j["report_markdown"] = report
            j["output_file"] = str(path)
            j["status"] = "completed"

            _event(j, f"Report saved to {path.name}")

    # --------------------------------------------------------
    # ERROR HANDLING
    # --------------------------------------------------------

    except Exception as e:

        traceback.print_exc()

        with _job(job_id) as j:

            running = next(
                (
                    k
                    for k in AGENT_KEYS
                    if j["agents"][k]["status"] == "running"
                ),
                None
            )

            if running:

                _set_agent(
                    j,
                    running,
                    "failed",
                    "Stopped with an error"
                )

            j["status"] = "failed"

            j["error"] = (
                f"{type(e).__name__}: {str(e)[:400]}. "
                f"{explain_error(e)}"
            )

            _event(j, "Run failed", running)


# ------------------------------------------------------------
# API ENDPOINTS
# ------------------------------------------------------------

class ResearchRequest(BaseModel):

    topic: str
    description: str = ""


# ------------------------------------------------------------
# ENDPOINT 1: HEALTH CHECK
# ------------------------------------------------------------

@app.get("/api/health")
def health():

    return {"status": "ok"}


# ------------------------------------------------------------
# ENDPOINT 2: START A NEW RESEARCH JOB
# ------------------------------------------------------------

@app.post("/api/research")
def start_research(req: ResearchRequest):

    # --------------------------------------------------------
    # INPUT VALIDATION
    # --------------------------------------------------------

    # Remove extra spaces and newlines.
    topic = " ".join(req.topic.split())
    description = " ".join(req.description.split())

    # Check minimum and maximum topic length.
    if len(topic) < 2:
        raise HTTPException(
            status_code=400,
            detail="Research topic is too short."
        )

    if len(topic) > 200:
        raise HTTPException(
            status_code=400,
            detail="Research topic must be at most 200 characters."
        )

    # Ensure the topic contains at least two letters.
    if sum(char.isalpha() for char in topic) < 2:
        raise HTTPException(
            status_code=400,
            detail="Please enter a meaningful research topic."
        )

    # Allow only letters, numbers and common punctuation.
    if not re.fullmatch(
        r"[\w\s\-&,().:/]+",
        topic,
        re.UNICODE
    ):
        raise HTTPException(
            status_code=400,
            detail="Research topic contains invalid characters."
        )

    # Reject common meaningless keyboard sequences.
    normalized_topic = re.sub(
        r"[^a-z]",
        "",
        topic.lower()
    )

    invalid_patterns = {
        "qwerty",
        "asdfgh",
        "zxcvbn",
        "qazwsx",
        "poiuyt",
        "lkjhgfdsa",
        "mnbvcxz"
    }

    if normalized_topic in invalid_patterns:
        raise HTTPException(
            status_code=400,
            detail="Please enter a meaningful research topic."
        )

    # Check description length.
    if len(description) > 1000:
        raise HTTPException(
            status_code=400,
            detail="Description must be at most 1000 characters."
        )

    # --------------------------------------------------------
    # CHECK LLM CONFIGURATION
    # --------------------------------------------------------

    try:

        get_llm()

    except ConfigError as e:

        raise HTTPException(
            status_code=500,
            detail=str(e)
        )

    # --------------------------------------------------------
    # CREATE AND REGISTER THE JOB
    # --------------------------------------------------------

    with _lock:

        # Prevent multiple simultaneous research runs.
        if any(
            j["status"] in ("queued", "running")
            for j in _jobs.values()
        ):

            raise HTTPException(
                status_code=409,
                detail=(
                    "Another research run is already in progress. "
                    "Please wait for it to finish."
                )
            )

        # Generate a unique job ID.
        job_id = uuid.uuid4().hex[:12]

        # Initialize and store the research job.
        _jobs[job_id] = _new_job(
            topic,
            description
        )

        # Remove old finished jobs if necessary.
        _prune_jobs()

    # --------------------------------------------------------
    # START BACKGROUND THREAD
    # --------------------------------------------------------

    threading.Thread(
        target=_run_job,
        args=(job_id, topic, description),
        daemon=True
    ).start()

    # Return the job ID to the frontend.
    return {"job_id": job_id}


# ------------------------------------------------------------
# ENDPOINT 3: GET RESEARCH JOB STATUS AND RESULTS
# ------------------------------------------------------------

@app.get("/api/research/{job_id}")
def get_research(job_id: str):

    with _lock:

        job = _jobs.get(job_id)

        if job is None:

            raise HTTPException(
                status_code=404,
                detail="Job not found."
            )

        return copy.deepcopy(job)