"""Task for the Researcher Agent."""

from crewai import Agent, Task


def create_research_task(agent: Agent) -> Task:
    return Task(
        description=(
            "Research the topic: {topic}\n\n"
            "Below are sources retrieved from arXiv and scholarly websites. Use them as your "
            "primary evidence and cite them by number, like [1] or [2][4].\n\n"
            "=== SOURCES ===\n{papers}\n=== END OF PAPERS ===\n\n"
            "Produce a detailed research overview with these sections:\n"
            "1. Topic Overview\n"
            "2. Important Concepts\n"
            "3. Key Findings and Developments (cite paper numbers)\n"
            "4. Relevant Research Questions\n\n"
            "Rules: only cite paper numbers that appear above. Do not invent "
            "citations, statistics or paper titles. If a claim comes from "
            "your general knowledge rather than a listed paper, say so. If "
            "the papers section says none were retrieved, state that and "
            "rely on general knowledge, clearly labelled. "
            "Keep the output under 800 words."
        ),
        expected_output=(
            "A structured Markdown research overview with the four sections, "
            "with findings tied to paper numbers like [1], [2]."
        ),
        agent=agent,
    )