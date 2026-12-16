"""Task for the Literature Analyst Agent."""

from typing import List

from crewai import Agent, Task


def create_literature_task(agent: Agent, context: List[Task]) -> Task:
    return Task(
        description=(
            "Produce a literature analysis for the topic: {topic}\n\n"
            "Use the research findings in the context AND the sources "
            "below.\n\n"
            "=== SOURCES ===\n{papers}\n=== END OF PAPERS ===\n\n"
            "Include these sections:\n"
            "1. Major Themes\n"
            "2. Common Findings Across Papers (cite numbers, e.g. [1][3])\n"
            "3. Trends and Developments (use publication dates)\n"
            "4. Comparison of Approaches and Findings (compare specific "
            "papers: methods, scope, differences, agreements)\n"
            "5. Research Gaps\n"
            "6. Limitations (of the papers and of this analysis, including "
            "that only abstracts were available, not full texts)\n\n"
            "Rules: only cite paper numbers listed above. Base comparisons "
            "on the abstracts only. Do not invent papers, authors, results "
            "or statistics. If fewer than 2 papers are available, say that "
            "a real comparison is limited. Keep it under 800 words."
        ),
        expected_output=(
            "A structured Markdown literature analysis with six sections, "
            "comparing papers by number and noting gaps and limitations."
        ),
        agent=agent,
        context=context,
    )