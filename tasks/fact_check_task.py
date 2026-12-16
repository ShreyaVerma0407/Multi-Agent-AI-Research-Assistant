"""Task for the Fact Checker Agent."""

from typing import List

from crewai import Agent, Task


def create_fact_check_task(agent: Agent, context: List[Task]) -> Task:
    return Task(
        description=(
            "Review the research findings and the literature analysis in the "
            "context for the topic: {topic}\n\n"
            "Check cited claims against these sources (abstracts may "
            "be shortened):\n\n"
            "=== SOURCES ===\n{papers}\n=== END OF PAPERS ===\n\n"
            "Go through the key claims and classify each one as:\n"
            "- WELL-ESTABLISHED: widely accepted general knowledge\n"
            "- NEEDS VERIFICATION: plausible but unsourced, specific, or "
            "numerical\n"
            "- QUESTIONABLE: vague, overstated, or possibly wrong\n\n"
            "For each claim that cites a paper number, also mark it as:\n"
            "- SUPPORTED: the abstract of that paper backs the claim\n"
            "- NOT SUPPORTED: the abstract contradicts it, or the number "
            "is not in the list\n"
            "- NOT IN ABSTRACT: the abstract does not say either way\n\n"
            "Also list any inconsistencies between the two inputs.\n\n"
            "IMPORTANT: You have no internet or external sources. You only "
            "have the abstracts above, not the full papers. Do NOT say any "
            "claim was fully verified. State clearly that this assessment "
            "uses the abstracts, general knowledge and internal "
            "consistency only. Keep it under 700 words."
        ),
        expected_output=(
            "A Markdown fact-check report with: a Claims Assessment table or "
            "list (claim, classification, cited paper and support label, reason), an Inconsistencies "
            "section, a Claims Requiring Verification section, and a note "
            "on the limits of this check."
        ),
        agent=agent,
        context=context,
    )