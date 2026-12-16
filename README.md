<div align="center">

<img src="https://readme-typing-svg.herokuapp.com?font=Poppins&weight=700&size=35&pause=1000&color=00BFFF&center=true&vCenter=true&width=900&repeat=false&lines=Multi-Agent+AI+Research+Assistant" alt="Multi-Agent AI Research Assistant" />

*A team of four AI agents that research a topic together, using real academic papers from arXiv, and write a referenced report.*

</div>

## What the title means

- **Multi-Agent:** the work is split between four specialised AI agents. Each has one job, and each passes its result to the next, like a small research team.
- **AI:** each agent is powered by a large language model (GPT-OSS 120B, served by Groq).
- **Research Assistant:** you give it a topic. It finds real papers, analyses them, checks the claims and writes a structured report. It helps you research; it does not replace reading the sources.

## Contents

1. [Features](#features)
2. [How it works](#how-it-works)
3. [Tech stack](#tech-stack)
4. [Project structure](#project-structure)
5. [Setup and run locally](#setup-and-run-locally)
6. [API reference](#api-reference)
7. [Deployment](#deployment)
8. [Testing](#testing)
9. [Limitations](#limitations)
10. [Troubleshooting](#troubleshooting)

## Features

- Four CrewAI agents running in sequence: Researcher, Literature Analyst, Fact Checker and Report Writer.
- Real papers from the free arXiv API (no API key needed): title, authors, abstract, date, categories, DOI and links.
- A nine-section report that cites papers as `[1]`, `[2]`, and so on.
- The References section is built by program code from arXiv data, so the model cannot invent references.
- The Fact Checker is told it has no internet access, so it checks cited claims against abstracts and never claims external verification. Unverified claims stay marked `[Needs verification]`.
- A web interface in plain HTML, CSS and JavaScript, with five pages: Dashboard, New Research, Agent Workspace, Research Papers and Final Report.
- The Agent Workspace shows each agent's real status. Nothing is simulated, and empty states are shown until the backend reports progress.
- A FastAPI backend that runs jobs in the background while the page checks their status.
- Clear error messages for a missing API key, Groq rate limits, and arXiv problems.

## How it works

### Architecture

```mermaid
flowchart LR
    UI["Web UI<br/>HTML, CSS, JavaScript"] -->|"POST /api/research<br/>GET status every 2 s"| API["FastAPI backend<br/>api.py"]
    API -->|"1. search"| ARX["arXiv API<br/>export.arxiv.org"]
    API -->|"2. run crew"| CREW["CrewAI crew<br/>4 agents, sequential"]
    CREW -->|"prompts"| LLM["Groq<br/>GPT-OSS 120B"]
    API -->|"3. save"| OUT[("outputs/<br/>Markdown report")]
```

### The four-agent pipeline

```mermaid
flowchart LR
    T["Topic + arXiv papers"] --> A1["1. Researcher<br/>overview, key concepts,<br/>findings, open questions"]
    A1 --> A2["2. Literature Analyst<br/>compares papers, themes,<br/>trends, gaps"]
    A2 --> A3["3. Fact Checker<br/>labels each claim,<br/>flags unverified ones"]
    A3 --> A4["4. Report Writer<br/>nine-section cited report"]
    A4 --> R["Final report<br/>+ References from arXiv data"]
```

Each task receives the outputs of the earlier tasks through CrewAI's `context`, so later agents work from real earlier text. The crew runs with `Process.sequential`.

| Agent (backend) | UI name | Produces |
|---|---|---|
| Researcher | Research Agent | Research overview, key concepts, findings, open questions |
| Literature Analyst | Analysis Agent | Paper comparison, themes, trends, gaps, limitations |
| Fact Checker | Decision Agent | Claims labelled, unverified items flagged |
| Report Writer | Writing Agent | Final nine-section report |

### One research run

```mermaid
sequenceDiagram
    participant U as Browser
    participant A as FastAPI
    participant X as arXiv
    participant C as CrewAI crew
    participant G as Groq
    U->>A: POST /api/research (topic)
    A-->>U: job_id
    A->>X: search papers
    X-->>A: up to 8 papers
    A->>C: run crew (topic + papers)
    loop each of the 4 agents
        C->>G: prompt with earlier outputs
        G-->>C: agent output
        C-->>A: status update
    end
    loop every 2 seconds
        U->>A: GET /api/research/{job_id}
        A-->>U: status, agents, papers, report
    end
```

### The report

The report has nine sections: Title, Introduction, Research Overview, Literature Review, Key Findings, Research Gaps, Limitations, Claims Requiring Further Verification and Conclusion. The References section is appended afterwards from the arXiv data.

### How papers are retrieved

1. Extract keywords from the topic, dropping common stop words.
2. Query arXiv for papers matching all keywords.
3. If fewer than 5 papers come back, broaden the query to match any keyword.
4. Score each paper for relevance and drop weak matches.
5. Keep up to 8 papers and number them.

The client uses only the Python standard library. It waits 3 seconds between requests, sends an identifying User-Agent, and retries with backoff on HTTP 429 and 503. Missing fields get safe defaults, so incomplete records never crash a run. If arXiv is unreachable, the run continues without papers and the report says so.

## Tech stack

| Layer | Technology |
|---|---|
| Language | Python 3.10 or newer |
| Agents | CrewAI |
| LLM | Groq, `groq/openai/gpt-oss-120b`, through LiteLLM |
| Papers | arXiv API |
| Backend | FastAPI and Uvicorn |
| Frontend | HTML, CSS, vanilla JavaScript (no frameworks) |
| Hosting | Render for the backend, Vercel for the frontend |

## Project structure

```text
.
├── agents/                  one file per agent
│   ├── researcher.py
│   ├── literature_analyst.py
│   ├── fact_checker.py
│   └── report_writer.py
├── tasks/                   one file per task
│   ├── research_task.py
│   ├── literature_task.py
│   ├── fact_check_task.py
│   └── report_task.py
├── config/
│   └── llm_config.py        shared Groq LLM setup and error handling
├── services/
│   └── arxiv_client.py      arXiv search, parsing, references
├── frontend/
│   ├── index.html
│   ├── css/styles.css
│   └── js/                  config.js, env.js (generated), api.js, app.js, ...
├── outputs/                 saved reports (git-ignored)
├── api.py                   FastAPI backend
├── main.py                  command-line entry point and crew builder
├── run_frontend.ps1         starts the local web server (Windows)
├── test_groq.py             checks the Groq connection
├── test_researcher.py       runs the Researcher agent alone
├── test_arxiv.py            tests the arXiv module alone
├── requirements.txt
├── .env.example
└── .gitignore
```

## Setup and run locally

These steps use Windows PowerShell and Python 3.10 or newer.

### 1. Install

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

If PowerShell blocks the activation script, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once.

### 2. Configure the backend

Create a free Groq API key at https://console.groq.com. Copy the example file and edit it:

```powershell
Copy-Item .env.example .env
```

```text
GROQ_API_KEY=your_key_here
ALLOWED_ORIGINS=http://127.0.0.1:5500,http://localhost:5500
TAVILY_API_KEY=optional_tavily_key
```

`.env` is git-ignored, so your key is never committed.

### 3. Configure the frontend

Create `frontend\.env` (also git-ignored):

```text
BACKEND_URL=http://127.0.0.1:8000
```

### 4. Run

Terminal 1, the backend:

```powershell
.\venv\Scripts\Activate.ps1
uvicorn api:app --host 127.0.0.1 --port 8000
```

Terminal 2, the frontend:

```powershell
.\run_frontend.ps1
```

Open http://127.0.0.1:5500. The bottom-left indicator should say "Backend connected". Then choose **New Research**, enter a topic and watch the **Agent Workspace**.

### Command-line version

```powershell
python main.py
```

It asks for a topic, runs the same pipeline and saves the report in `outputs/`.

## API reference

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/api/health` | Connection check. Returns `{"status": "ok"}` |
| POST | `/api/research` | Start a run. Body: `{"topic": "...", "description": "..."}`. Returns `{"job_id": "..."}` |
| GET | `/api/research/{job_id}` | Status of the run, its agents, papers, report and log |

The status response includes:

- `status`: `queued`, `running`, `completed` or `failed`.
- `agents`: for each of the four agents, a status (`idle`, `running`, `completed` or `failed`) and a message.
- `papers`: the retrieved arXiv papers.
- `error`: the error message, if the run failed.
- `output_file`: the saved report file, when completed.

Only one run can be active at a time, to stay inside the Groq free-tier rate limits. Starting another returns HTTP 409.

Interactive API documentation is available at `/docs` on the backend.

## Deployment

The backend runs on Render and the frontend on Vercel. Secrets live only in environment variables.

### Backend on Render

1. Push the repository to GitHub.
2. In Render, create a **Web Service** from the repository, with the runtime set to Python 3.
3. Build command: `pip install -r requirements.txt`
4. Start command: `uvicorn api:app --host 0.0.0.0 --port $PORT`
5. Health check path: `/api/health`
6. Set these environment variables:

| Variable | Value |
|---|---|
| `GROQ_API_KEY` | Your Groq key |
| `ALLOWED_ORIGINS` | Your exact Vercel address, with `https://` and no trailing slash |
| `PYTHON_VERSION` | Same version as your local Python, for example `3.10.11` |

### Frontend on Vercel

1. Import the same repository in Vercel.
2. Set **Root Directory** to `frontend` and **Framework Preset** to Other.
3. Override **Build Command** with: `echo "window.BACKEND_URL='$BACKEND_URL'" > js/env.js`
4. Override **Output Directory** with: `.`
5. Add the environment variable `BACKEND_URL` with your Render address, with no trailing slash.

### Notes for the free plans

- Render's free service sleeps after about 15 minutes idle, so the first request can take 50 seconds or more.
- Its disk and in-memory jobs are lost on restart.
- There is no login, so anyone with the link can use your Groq key. Do not share the URL widely.
- `requirements.txt` must list every package the app needs, including `litellm`.

## Testing

Each layer was tested on its own before being connected to the next:

```powershell
python test_groq.py         # Groq connection with a real call
python test_researcher.py   # Researcher agent alone on a typed topic
python test_arxiv.py        # arXiv module alone, before any agent
python main.py              # the full four-agent pipeline
```

## Limitations

- Papers come from arXiv only, and the agents read abstracts, not full texts.
- The Fact Checker has no internet access. It checks claims against paper abstracts, consistency and general knowledge, not full texts or other external sources.
- The language model can still misattribute a citation number. Check cited claims against the real papers.
- Jobs are kept in memory, one at a time, so a server restart loses a running job.
- Groq's free tier can rate-limit long runs.
- arXiv does not cover every field, so some topics return few relevant papers.

## Troubleshooting

| Symptom | Likely cause and fix |
|---|---|
| "Backend not connected" | The backend is not running or asleep. Open `/api/health` on it and retry. |
| Browser shows a CORS error | The origin in `ALLOWED_ORIGINS` does not exactly match the site address. Also, a backend crash (HTTP 500) is shown by browsers as a CORS error, so check the server logs. |
| `HTTP 409: Another research run is already in progress` | A run is still going. Wait for it to finish, or restart the backend. |
| Error mentioning `litellm` or a missing module | A package is missing from `requirements.txt`. Generate the file from your working venv with `python -m pip freeze`. |
| `[Errno 10048]` on startup | Port 8000 is already used by an old server. Stop it or use another port. |
| Groq rate limit or key error | Check `GROQ_API_KEY`, wait a minute, and retry. |
| `GET / 404` in the backend log | Harmless. The API has no home page, and the UI is served separately. |

## Acknowledgements

Built with [CrewAI](https://docs.crewai.com), [Groq](https://console.groq.com), the [arXiv API](https://info.arxiv.org/help/api/) and [FastAPI](https://fastapi.tiangolo.com). Thank you to arXiv for use of its open access interoperability.
