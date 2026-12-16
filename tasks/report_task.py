"""Task for the Research Report Writer Agent."""

from typing import List

from crewai import Agent, Task


def create_report_task(agent: Agent, context: List[Task]) -> Task:
    return Task(
        description=(
            "Write the final research report on the topic: {topic}\n\n"
            "Use the research findings, literature analysis and fact-check "
            "results from the context. The available sources, for "
            "citation numbering, are:\n\n"
            "=== SOURCES ===\n{papers}\n=== END OF PAPERS ===\n\n"
            "The report must contain these sections, in order:\n"
            "1. Title\n"
            "2. Introduction\n"
            "3. Research Overview\n"
            "4. Literature Review (compare papers, cite as [1], [2])\n"
            "5. Key Findings\n"
            "6. Research Gaps\n"
            "7. Limitations\n"
            "8. Claims Requiring Further Verification\n"
            "9. Conclusion\n\n"
            "Rules:\n"
            "- Cite papers only by the numbers listed above.\n"
            "- Do NOT write a References section. It is appended "
            "automatically from the real search data.\n"
            "- Mark any claim the Fact Checker flagged with '[Needs "
            "verification]'.\n"
            "- Do not add facts, statistics or citations that are not in "
            "the context or the paper list.\n"
            "- Do not wrap the report in a code block."
        ),
        expected_output=(
            "A complete Markdown research report with all nine sections, "
            "paper citations as [n], unverified claims marked, and no "
            "References section."
        ),
        agent=agent,
        context=context,
    )