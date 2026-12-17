
"""FastAPI backend connecting the web UI to the CrewAI research workflow."""

import os  # Used to access environment variables and operating-system settings.

# Disable OpenTelemetry SDK functionality if it has not already been configured.
# This helps keep CrewAI telemetry quiet when running in a background thread.
os.environ.setdefault("OTEL_SDK_DISABLED", "true")

import copy  # Used to create independent copies of job data.
import threading  # Used to run research in a separate background thread.
import traceback  # Used to print detailed error information.
import uuid  # Used to generate unique IDs for research jobs.

from contextlib import contextmanager  # Allows functions to work with the 'with' statement.
from dataclasses import asdict  # Converts dataclass objects into dictionaries.
from datetime import datetime  # Used to get the current date and time.
from typing import Any, Dict  # Used for Python type hints.

from fastapi import FastAPI, HTTPException  # FastAPI application and HTTP error handling.
from fastapi.middleware.cors import CORSMiddleware  # Allows frontend-backend cross-origin communication.
from pydantic import BaseModel  # Used to validate incoming API request data.

# Import LLM configuration and error handling functions.
from config.llm_config import ConfigError, get_llm

# Import functions responsible for building the CrewAI workflow,
# explaining errors and saving the final research report.
from main import build_crew, explain_error, save_report

# Import functions for formatting retrieved research papers and references.
from services.arxiv_client import (
    format_papers_for_prompt,  # Converts paper information into text for AI prompts.
    format_references_markdown,  # Converts paper details into Markdown references.
)

# Import the paper search function.
from services.paper_search import search_papers


# ------------------------------------------------------------
# AGENT CONFIGURATION
# ------------------------------------------------------------

# These keys must match the agent keys defined in frontend/js/config.js.
# The order represents the expected agent pipeline.
AGENT_KEYS = [
    "researcher",
    "literature_analyst",
    "fact_checker",
    "report_writer"
]

# Maps CrewAI agent role names to the shorter keys used by the frontend.
# This helps the frontend identify which agent has completed its task.
ROLE_TO_KEY = {
    "Research Specialist": "researcher",
    "Literature Analyst": "literature_analyst",
    "Fact Checker": "fact_checker",
    "Research Report Writer": "report_writer",
}

# Messages displayed in the frontend while individual agents are working.
WORKING_MESSAGE = {
    "researcher": "Researching the topic using the retrieved papers…",
    "literature_analyst": "Comparing papers and identifying gaps…",
    "fact_checker": "Assessing claims for support and consistency…",
    "report_writer": "Writing the final report…",
}


# ------------------------------------------------------------
# APPLICATION CONFIGURATION
# ------------------------------------------------------------

# Default frontend addresses allowed to communicate with the backend.
FRONTEND_ORIGINS = [
    "http://127.0.0.1:5500",
    "http://localhost:5500"
]

# Maximum number of research jobs to retain in memory.
MAX_JOBS = 20

# Create the FastAPI application with its title.
app = FastAPI(title="Agentic Research Assistant API")

# Add CORS middleware to allow frontend-backend communication.
app.add_middleware(
    CORSMiddleware,

    # Read allowed frontend addresses from the ALLOWED_ORIGINS environment variable.
    # If no addresses are configured, use the default frontend addresses.
    allow_origins=[
        o.strip()
        for o in os.getenv("ALLOWED_ORIGINS", "").split(",")
        if o.strip()
    ] or FRONTEND_ORIGINS,

    # Allow all HTTP methods, such as GET and POST.
    allow_methods=["*"],

    # Allow all HTTP request headers.
    allow_headers=["*"],
)


# ------------------------------------------------------------
# JOB STORAGE AND THREAD SYNCHRONIZATION
# ------------------------------------------------------------

# Dictionary that stores all research jobs.
# Each job ID is associated with its job information.
_jobs: Dict[str, Dict[str, Any]] = {}

# Thread lock used to prevent simultaneous conflicting access to job data.
_lock = threading.Lock()


# ------------------------------------------------------------
# JOB HELPER FUNCTIONS
# ------------------------------------------------------------

# Function to get the current date and time.
def _now() -> str:

    # Return the current time in ISO format, without microseconds.
    return datetime.now().isoformat(timespec="seconds")


# Context manager that provides locked access to a particular job.
@contextmanager
def _job(job_id: str):

    # Acquire the thread lock before accessing shared job data.
    with _lock:

        # Provide the requested job dictionary to the calling code.
        yield _jobs[job_id]

    # The lock is automatically released when the with block finishes.


# Function to create and initialize a new research job.
def _new_job(topic: str, description: str) -> Dict[str, Any]:

    # Return a dictionary containing all initial job information.
    return {

        # Initially, the job is waiting to start.
        "status": "queued",

        # Store the research topic entered by the user.
        "topic": topic,

        # Store the optional research description.
        "description": description,

        # Initialize all four agents with idle status.
        "agents": {
            k: {
                "status": "idle",  # Agent has not started yet.
                "progress": None,  # No numerical progress is available initially.
                "message": ""  # No status message initially.
            }
            for k in AGENT_KEYS
        },

        # Stores the research papers retrieved from paper search.
        "papers": [],

        # Stores the final report in Markdown format.
        "report_markdown": "",

        # Stores the history of research activities.
        "events": [],

        # Stores error information if the job fails.
        "error": None,

        # Stores the location of the saved report file.
        "output_file": None,

        # Store the job creation timestamp.
        "created": _now(),
    }


# Function to add an activity event to the job history.
def _event(job: Dict[str, Any], message: str, agent: str = None) -> None:

    # Append an event containing its timestamp, agent and message.
    job["events"].append({
        "time": _now(),
        "agent": agent,
        "message": message
    })


# Function to update the status of a particular agent.
def _set_agent(
    job: Dict[str, Any],
    key: str,
    status: str,
    message: str = ""
) -> None:

    # Get the dictionary containing the selected agent's information.
    a = job["agents"][key]

    # Update the agent's current status.
    a["status"] = status

    # Set progress to 100 when completed.
    # Otherwise, use None to indicate indeterminate progress.
    a["progress"] = 100 if status == "completed" else None

    # Update the message displayed for this agent.
    a["message"] = message


# Function to remove old completed or failed jobs when necessary.
def _prune_jobs() -> None:

    # Collect IDs of jobs that have already finished or failed.
    finished = [
        k
        for k, j in _jobs.items()
        if j["status"] in ("completed", "failed")
    ]

    # Remove finished jobs while the total job count exceeds the limit.
    while len(_jobs) > MAX_JOBS and finished:

        # Remove the oldest matching finished job from the list
        # and remove its corresponding entry from the job dictionary.
        _jobs.pop(finished.pop(0), None)


# ------------------------------------------------------------
# BACKGROUND RESEARCH WORKER
# ------------------------------------------------------------

# This function performs the complete research workflow.
# It executes in a separate background thread.
def _run_job(job_id: str, topic: str, description: str) -> None:

    # Combine the topic and description if an additional focus is provided.
    # Otherwise, use only the original topic.
    agent_topic = (
        f"{topic} (focus: {description})"
        if description
        else topic
    )

    # --------------------------------------------------------
    # CALLBACK FUNCTION
    # --------------------------------------------------------

    # CrewAI calls this function whenever an individual task finishes.
    def on_task_done(output) -> None:

        # Acquire safe access to the current job.
        with _job(job_id) as j:

            # Get the agent role from CrewAI's task output.
            # Convert its role name into the corresponding frontend key.
            key = ROLE_TO_KEY.get(
                getattr(output, "agent", None)
            )

            # If the agent role cannot be identified,
            # find the first agent that has not completed yet.
            if key is None:

                key = next(
                    (
                        k
                        for k in AGENT_KEYS
                        if j["agents"][k]["status"] != "completed"
                    ),
                    None
                )

            # If no unfinished agent is found, stop the callback.
            if key is None:
                return

            # Find the position of the current agent in the pipeline.
            i = AGENT_KEYS.index(key)

            # Check whether the current agent is the last agent.
            last = i == len(AGENT_KEYS) - 1

            # Mark the current agent as completed.
            # The last agent gets a different completion message.
            _set_agent(
                j,
                key,
                "completed",
                "Final report produced"
                if last
                else "Output passed to the next agent",
            )

            # Record the agent completion event.
            _event(j, "Finished", key)

            # If this is not the last agent, start the next agent.
            if not last:

                # Get the next agent's key from the pipeline.
                nxt = AGENT_KEYS[i + 1]

                # Update the next agent's status to running.
                _set_agent(
                    j,
                    nxt,
                    "running",
                    WORKING_MESSAGE[nxt]
                )

                # Record that the next agent has started.
                _event(j, "Started", nxt)

    # --------------------------------------------------------
    # MAIN RESEARCH EXECUTION
    # --------------------------------------------------------

    # Use try-except to catch errors during research execution.
    try:

        # Acquire access to the job.
        with _job(job_id) as j:

            # Change the overall job status to running.
            j["status"] = "running"

            # Mark the researcher as running.
            _set_agent(
                j,
                "researcher",
                "running",
                "Retrieving papers…"
            )

            # Record that paper retrieval has started.
            _event(
                j,
                f"Searching for papers on: {topic}",
                "researcher"
            )

        # ----------------------------------------------------
        # PHASE 1: PAPER RETRIEVAL
        # ----------------------------------------------------

        # Search for a maximum of eight relevant research papers.
        # The function returns paper objects and possible warnings.
        papers, warnings = search_papers(topic, max_results=8)

        # Prepare an activity message based on the search results.
        if papers:

            # Record how many relevant sources were retrieved.
            note = f"Retrieved {len(papers)} relevant sources"

        else:

            # Continue the workflow even if no papers were found.
            note = "No relevant papers found; continuing without papers"

        # If any search warnings exist, append them to the message.
        if warnings:

            note += f" ({'; '.join(warnings)})"

        # Acquire access to the current job.
        with _job(job_id) as j:

            # Convert paper dataclass objects into dictionaries.
            # Store the resulting paper information in the job.
            j["papers"] = [
                asdict(p)
                for p in papers
            ]

            # Add the paper retrieval result to the activity history.
            _event(j, note, "researcher")

            # Update the researcher's current working message.
            _set_agent(
                j,
                "researcher",
                "running",
                WORKING_MESSAGE["researcher"]
            )

        # ----------------------------------------------------
        # PHASE 2: CREWAI MULTI-AGENT WORKFLOW
        # ----------------------------------------------------

        # Build the four-agent CrewAI workflow.
        # Pass the callback so agent statuses can be updated
        # whenever CrewAI reports that a task has finished.
        crew = build_crew(task_callback=on_task_done)

        # Start the CrewAI workflow.
        # Pass the research topic and formatted research papers
        # as inputs to the agents.
        result = crew.kickoff(
            inputs={
                "topic": agent_topic,

                # Convert retrieved papers into text suitable for AI prompts.
                "papers": format_papers_for_prompt(papers)
            }
        )

        # ----------------------------------------------------
        # PHASE 3: FINAL REPORT PROCESSING
        # ----------------------------------------------------

        # Extract the raw final output from the CrewAI result.
        # Use an empty string if no output exists.
        # strip() removes unnecessary spaces and newlines.
        report = (result.raw or "").strip()

        # Check whether the generated report is empty.
        if not report:

            # Raise an error if no final report was generated.
            raise RuntimeError("The final report is empty.")

        # Append a References section to the final report.
        # The references are formatted using the retrieved papers.
        report += (
            "\n\n## References\n\n"
            + format_references_markdown(papers)
            + "\n"
        )

        # Save the final report to a file.
        # The function returns the saved file's path.
        path = save_report(topic, report)

        # ----------------------------------------------------
        # PHASE 4: MARK JOB AS COMPLETED
        # ----------------------------------------------------

        # Acquire access to the current job.
        with _job(job_id) as j:

            # Ensure all agents are marked as completed
            # after the entire CrewAI workflow succeeds.
            for k in AGENT_KEYS:

                # Check whether the current agent is not completed.
                if j["agents"][k]["status"] != "completed":

                    # Mark the agent as completed.
                    _set_agent(j, k, "completed", "Done")

            # Store the final Markdown report in the job.
            j["report_markdown"] = report

            # Store the path of the saved report file.
            j["output_file"] = str(path)

            # Change the overall job status to completed.
            j["status"] = "completed"

            # Add a final event indicating that the report was saved.
            _event(j, f"Report saved to {path.name}")

    # --------------------------------------------------------
    # ERROR HANDLING
    # --------------------------------------------------------

    # Catch any exception raised during the research process.
    except Exception as e:

        # Print the complete error traceback in the backend terminal.
        traceback.print_exc()

        # Acquire access to the current job.
        with _job(job_id) as j:

            # Find the agent that was running when the error occurred.
            running = next(
                (
                    k
                    for k in AGENT_KEYS
                    if j["agents"][k]["status"] == "running"
                ),
                None
            )

            # If an agent was running, mark it as failed.
            if running:

                _set_agent(
                    j,
                    running,
                    "failed",
                    "Stopped with an error"
                )

            # Mark the overall research job as failed.
            j["status"] = "failed"

            # Store the exception type, a shortened error message
            # and a user-friendly explanation.
            j["error"] = (
                f"{type(e).__name__}: {str(e)[:400]}. "
                f"{explain_error(e)}"
            )

            # Record the failure event in the activity history.
            _event(j, "Run failed", running)


# ------------------------------------------------------------
# API ENDPOINTS
# ------------------------------------------------------------

# Define the structure of the research request sent by the frontend.
class ResearchRequest(BaseModel):

    # Research topic is mandatory and must be a string.
    topic: str

    # Description is optional and defaults to an empty string.
    description: str = ""


# ------------------------------------------------------------
# ENDPOINT 1: HEALTH CHECK
# ------------------------------------------------------------

# GET endpoint used to check whether the backend is running.
@app.get("/api/health")
def health():

    # Return a simple JSON response indicating that the API is working.
    return {"status": "ok"}


# ------------------------------------------------------------
# ENDPOINT 2: START A NEW RESEARCH JOB
# ------------------------------------------------------------

# POST endpoint that receives research details and starts processing.
@app.post("/api/research")
def start_research(req: ResearchRequest):

    # Remove extra spaces and newlines from the research topic.
    topic = " ".join(req.topic.split())

    # Remove extra spaces and newlines from the optional description.
    description = " ".join(req.description.split())

    # Validate that the topic contains at least three characters.
    if len(topic) < 3:

        # Return HTTP 400 if the topic is too short.
        raise HTTPException(
            status_code=400,
            detail="Topic must be at least 3 characters."
        )

    # Validate that the topic does not exceed 200 characters.
    if len(topic) > 200:

        # Return HTTP 400 if the topic is too long.
        raise HTTPException(
            status_code=400,
            detail="Topic must be at most 200 characters."
        )

    # Validate that the description does not exceed 1000 characters.
    if len(description) > 1000:

        # Return HTTP 400 if the description is too long.
        raise HTTPException(
            status_code=400,
            detail="Description must be at most 1000 characters."
        )

    # --------------------------------------------------------
    # CHECK LLM CONFIGURATION
    # --------------------------------------------------------

    # Check whether the Groq LLM configuration is valid
    # before starting a new research job.
    try:

        get_llm()

    # Catch configuration errors such as missing API keys.
    except ConfigError as e:

        # Return HTTP 500 with the configuration error details.
        raise HTTPException(
            status_code=500,
            detail=str(e)
        )

    # --------------------------------------------------------
    # CREATE AND REGISTER THE JOB
    # --------------------------------------------------------

    # Acquire the global lock before checking and creating jobs.
    with _lock:

        # Check whether another research job is already queued or running.
        if any(
            j["status"] in ("queued", "running")
            for j in _jobs.values()
        ):

            # Return HTTP 409 if another research run is in progress.
            raise HTTPException(
                status_code=409,
                detail=(
                    "Another research run is already in progress. "
                    "Please wait for it to finish."
                )
            )

        # Generate a unique 12-character hexadecimal job ID.
        job_id = uuid.uuid4().hex[:12]

        # Initialize and store the new research job.
        _jobs[job_id] = _new_job(topic, description)

        # Remove old finished jobs if the storage limit is exceeded.
        _prune_jobs()

    # --------------------------------------------------------
    # START BACKGROUND THREAD
    # --------------------------------------------------------

    # Create a separate thread to execute the research workflow.
    threading.Thread(

        # Specify the function that the thread should execute.
        target=_run_job,

        # Pass the job ID, topic and description to that function.
        args=(job_id, topic, description),

        # Allow the thread to exit when the main application exits.
        daemon=True

    # Start executing the background thread.
    ).start()

    # Immediately return the job ID to the frontend.
    # The frontend can use this ID to check the job's progress.
    return {"job_id": job_id}


# ------------------------------------------------------------
# ENDPOINT 3: GET RESEARCH JOB STATUS AND RESULTS
# ------------------------------------------------------------

# GET endpoint that retrieves information about a particular research job.
# The job ID is passed as part of the URL.
@app.get("/api/research/{job_id}")
def get_research(job_id: str):

    # Acquire the global lock before reading the job dictionary.
    with _lock:

        # Find the requested job using its unique ID.
        job = _jobs.get(job_id)

        # If the job does not exist, return HTTP 404.
        if job is None:

            raise HTTPException(
                status_code=404,
                detail="Job not found."
            )

        # Return an independent copy of the job information.
        # This prevents the caller from directly modifying shared job data.
        return copy.deepcopy(job)
