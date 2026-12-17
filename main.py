"""Multi-Agent AI Research Assistant: CrewAI + Groq + arXiv (Phase 2)."""
# This is the module's docstring.
# It tells us that this file runs a multi-agent research assistant
# using CrewAI agents, Groq LLM and research papers from arXiv.


import re  # Used for regular expressions, mainly to clean topic names for filenames.
import sys  # Provides access to system-related functions, such as exiting the program.
from datetime import datetime  # Used to generate the current date and time for filenames.
from pathlib import Path  # Provides an easy way to create and manage file paths.

from crewai import Crew, Process  # Crew manages multiple agents; Process defines their execution order.

# Import functions that create the four AI agents.
from agents.fact_checker import create_fact_checker
from agents.literature_analyst import create_literature_analyst
from agents.report_writer import create_report_writer
from agents.researcher import create_researcher

from config.llm_config import ConfigError, get_llm
# ConfigError handles configuration-related errors.
# get_llm() creates and returns the configured Groq language model.

from services.arxiv_client import (
    format_papers_for_prompt,  # Converts retrieved research papers into text for the LLM.
    format_references_markdown,  # Converts actual paper details into Markdown references.
)

from services.paper_search import search_papers
# Searches for relevant research papers using arXiv and web sources.

# Import functions responsible for creating tasks for each agent.
from tasks.fact_check_task import create_fact_check_task
from tasks.literature_task import create_literature_task
from tasks.report_task import create_report_task
from tasks.research_task import create_research_task


OUTPUT_DIR = Path("outputs")
# Defines the folder where generated research reports will be saved.
# Path() represents the folder as a filesystem path.


def build_crew(task_callback=None) -> Crew:
    # Creates and returns a new CrewAI crew.
    # task_callback is optional and can be used to track task completion.
    # -> Crew indicates that this function is expected to return a Crew object.

    """Create fresh agents, tasks and the crew (shared Groq LLM)."""
    # Function docstring explaining its purpose.

    llm = get_llm(temperature=0.3, max_tokens=3000)
    # Creates the Groq language model.
    # temperature=0.3 means responses are relatively focused and less random.
    # max_tokens=3000 limits the maximum generated tokens.

    researcher = create_researcher(llm)
    # Creates the Researcher agent using the shared Groq LLM.

    analyst = create_literature_analyst(llm)
    # Creates the Literature Analyst agent.

    checker = create_fact_checker(llm)
    # Creates the Fact Checker agent.

    writer = create_report_writer(llm)
    # Creates the Report Writer agent.

    research_task = create_research_task(researcher)
    # Assigns the research task to the Researcher agent.

    literature_task = create_literature_task(
        analyst, context=[research_task]
    )
    # Assigns the literature analysis task to the Analyst.
    # context=[research_task] gives it the Researcher's output as input.

    fact_check_task = create_fact_check_task(
        checker, context=[research_task, literature_task]
    )
    # Assigns fact-checking to the Fact Checker.
    # It receives both the original research and literature analysis outputs.

    report_task = create_report_task(
        writer, context=[research_task, literature_task, fact_check_task]
    )
    # Assigns final report generation to the Writer.
    # It receives outputs from the first three tasks.

    # Attach callback to all four tasks if provided.
    if task_callback is not None:
        # Checks whether a callback function was provided.

        for t in (
            research_task,
            literature_task,
            fact_check_task,
            report_task,
        ):
            # Iterates over all four tasks.

            t.callback = task_callback
            # Assigns the same callback to each task.
            # CrewAI calls it when the corresponding task completes.

    return Crew(
        agents=[researcher, analyst, checker, writer],
        # Registers all four agents in the crew.

        tasks=[
            research_task,
            literature_task,
            fact_check_task,
            report_task,
        ],
        # Registers all four tasks in the execution order.

        process=Process.sequential,
        # Executes tasks one after another, not simultaneously.

        verbose=True,
        # Displays detailed execution logs in the terminal.
    )


def slugify(text: str) -> str:
    # Converts a given string into a filename-friendly format.
    # text: str means the input should be a string.
    # -> str means the function returns a string.

    slug = re.sub(
        r"[^a-zA-Z0-9]+",  # Matches one or more characters that are not letters or digits.
        "_",               # Replaces those characters with underscores.
        text.strip().lower()  # Removes outer spaces and converts text to lowercase.
    ).strip("_")  # Removes underscores from the beginning and end.

    return slug[:50] or "report"
    # Limits the filename part to 50 characters.
    # If the result is empty, uses "report" as the default name.


def save_report(topic: str, content: str) -> Path:
    # Saves the generated research report as a Markdown file.
    # Takes the research topic and report content as inputs.
    # Returns the path of the saved file.

    OUTPUT_DIR.mkdir(exist_ok=True)
    # Creates the outputs folder if it does not already exist.
    # exist_ok=True prevents an error if the folder already exists.

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    # Gets the current date and time.
    # Example: 20261217_103500.

    path = OUTPUT_DIR / f"{slugify(topic)}_{stamp}.md"
    # Creates the complete file path.
    # Example: outputs/machine_learning_20261217_103500.md.
    # The / operator joins folder and filename paths.

    path.write_text(content, encoding="utf-8")
    # Writes the report content into the Markdown file.
    # UTF-8 supports different characters and symbols.

    return path
    # Returns the path of the saved report.


def explain_error(e: Exception) -> str:
    # Converts technical errors into understandable messages.
    # Takes an exception object and returns a user-friendly string.

    msg = str(e).lower()
    # Converts the exception into lowercase text for easier matching.

    if ("rate" in msg and "limit" in msg) or "429" in msg:
        # Checks whether the error is related to an API rate limit.
        # HTTP 429 means Too Many Requests.

        return (
            "Groq rate limit reached. Wait about a minute and run again, "
            "or choose a shorter topic."
        )
        # Returns a message suggesting the user wait or reduce the request.

    if "401" in msg or "invalid api key" in msg or "authentication" in msg:
        # Checks for authentication errors.
        # HTTP 401 generally indicates unauthorized access.

        return "Invalid Groq API key. Check GROQ_API_KEY in your .env file."
        # Tells the user to verify the API key.

    if "decommissioned" in msg or ("model" in msg and "not found" in msg):
        # Checks whether the selected Groq model is unavailable.

        return "Model unavailable. Update GROQ_MODEL in .env (see Groq docs)."
        # Suggests changing the model name in the environment configuration.

    if "connection" in msg or "timeout" in msg:
        # Checks for internet connection or timeout problems.

        return "Network problem. Check your internet connection and retry."
        # Displays a network-related error message.

    return "Unexpected failure. See the error above."
    # Default message when none of the above conditions match.


def fetch_papers(topic: str):
    # Searches for relevant research papers based on the user's topic.

    """Fetch arXiv papers. Never stops the workflow if arXiv fails."""
    # Explains that paper searching is optional for the overall workflow.

    print("\n[Phase 2] Searching arXiv and the web for papers...")
    # Displays a message indicating that paper retrieval has started.

    papers, warnings = search_papers(topic, max_results=8)
    # Searches for papers related to the topic.
    # max_results=8 means it requests a maximum of eight papers.
    # Returns two values:
    # papers = retrieved paper objects.
    # warnings = warnings encountered during searching.

    for warning in warnings:
        # Iterates through all search warnings.

        print(f"[SEARCH WARNING] {warning}")
        # Displays each warning in the terminal.

    if not papers:
        # Checks whether the search returned zero papers.

        print("[SEARCH WARNING] No relevant papers found. Continuing without papers.")
        # Displays a warning but does not stop the workflow.

    else:
        # Executes when at least one paper has been found.

        print(f"[Phase 2] Retrieved {len(papers)} relevant papers:")
        # Displays the number of retrieved papers.
        # len(papers) calculates the number of papers.

        for i, p in enumerate(papers, start=1):
            # Iterates over papers.
            # enumerate() provides both the index and paper object.
            # start=1 makes numbering begin from 1 instead of 0.

            print(f"  [{i}] {p.title} ({p.source}, {p.published})")
            # Displays paper number, title, source and publication date.

    return papers
    # Returns the retrieved papers to the calling function.


def run_once(topic: str) -> bool:
    # Executes the complete research workflow once for the given topic.
    # Returns True if successful and False if an error occurs.

    try:
        # Starts a try block to catch configuration errors.

        crew = build_crew()
        # Creates all agents, tasks and the CrewAI crew.

    except ConfigError as e:
        # Handles errors related to Groq or LLM configuration.

        print(f"\n[CONFIG ERROR] {e}")
        # Displays the configuration error.

        return False
        # Stops this execution and reports failure.

    papers = fetch_papers(topic)
    # Searches for relevant research papers.

    papers_text = format_papers_for_prompt(papers)
    # Converts paper objects into formatted text.
    # This text will be passed to the AI agents as context.

    print(f"\nStarting workflow for topic: {topic}\n")
    # Displays the topic for which the workflow is starting.

    try:
        # Starts another try block to catch execution errors.

        result = crew.kickoff(
            inputs={
                "topic": topic,
                "papers": papers_text,
            }
        )
        # Starts the CrewAI workflow.
        # kickoff() executes all tasks in the configured order.
        # inputs provides the variables used in task descriptions.
        # topic contains the user's research topic.
        # papers contains the retrieved research paper information.
        # result stores the final CrewAI execution result.

    except Exception as e:
        # Catches any exception occurring during workflow execution.

        print(f"\n[EXECUTION ERROR] {type(e).__name__}: {e}")
        # Displays the error type and its actual message.

        print(f"Hint: {explain_error(e)}")
        # Displays a simplified explanation of the error.

        return False
        # Returns False because the workflow failed.

    stage_names = [
        "Researcher",
        "Literature Analyst",
        "Fact Checker",
        "Report Writer",
    ]
    # Defines readable names for the four workflow stages.
    # These names are used when displaying task verification results.

    print("\n===== WORKFLOW VERIFICATION =====")
    # Displays the workflow verification heading.

    for name, out in zip(stage_names, result.tasks_output):
        # zip() combines each stage name with its corresponding task output.
        # result.tasks_output contains the outputs generated by all tasks.

        print(f"{name:<20} output length: {len(out.raw)} characters")
        # Prints the stage name and the length of its output.
        # <20 aligns the stage names within a 20-character space.
        # out.raw contains the actual text generated by the task.

    report = (result.raw or "").strip()
    # Extracts the final result as text.
    # If result.raw is None or empty, uses an empty string.
    # strip() removes unnecessary spaces and newlines at the beginning and end.

    if not report:
        # Checks whether the final report is empty.

        print("\n[ERROR] The final report is empty.")
        # Displays an error message.

        return False
        # Stops execution because there is no report to save.

    # Append the real, API-sourced references (not written by the LLM).
    report += "\n\n## References\n\n" + format_references_markdown(papers) + "\n"
    # Adds a References heading to the report.
    # format_references_markdown() formats the actual retrieved paper references.
    # These references come from the paper-search results rather than being
    # generated independently by the language model.

    print("\n===== FINAL RESEARCH REPORT =====\n")
    # Displays the final report heading.

    print(report)
    # Prints the complete research report in the terminal.

    path = save_report(topic, report)
    # Saves the report as a Markdown file inside the outputs folder.

    print(f"\nReport saved to: {path.resolve()}")
    # Displays the absolute path of the saved report.
    # resolve() converts the relative path into its full filesystem path.

    return True
    # Indicates that the complete workflow finished successfully.


def main() -> None:
    # Main entry point of the program.
    # -> None means this function does not explicitly return a value.

    print("=== Multi-Agent AI Research Assistant ===")
    # Displays the application title.

    print("Type 'quit' to exit.\n")
    # Informs the user how to close the application.

    while True:
        # Starts an infinite loop.
        # Allows the user to perform multiple research queries.

        try:
            # Handles keyboard interruption and end-of-input situations.

            topic = input("Enter a research topic: ").strip()
            # Takes the research topic from the user.
            # strip() removes unnecessary spaces around the input.

        except (KeyboardInterrupt, EOFError):
            # Handles Ctrl+C or end-of-input (EOF).

            print("\nExiting.")
            # Displays an exit message.

            sys.exit(0)
            # Terminates the Python program.
            # 0 indicates normal termination.

        if topic.lower() in {"quit", "exit", "q"}:
            # Checks whether the user wants to exit.
            # lower() makes the comparison case-insensitive.
            # The set contains all accepted exit commands.

            print("Goodbye.")
            # Displays a goodbye message.

            break
            # Exits the while loop.

        if not topic:
            # Checks whether the user entered an empty topic.

            print("Please enter a topic.\n")
            # Asks the user to enter a valid topic.

            continue
            # Skips the remaining loop statements and asks for input again.

        run_once(topic)
        # Executes the complete research workflow for the entered topic.

        print("\n" + "=" * 50 + "\n")
        # Prints a separator line consisting of 50 equal signs.
        # Helps visually separate different research runs.


if __name__ == "__main__":
    # Checks whether this Python file is being executed directly.
    # If imported into another Python file, this condition will be False.

    main()
    # Starts the application by calling the main() function.