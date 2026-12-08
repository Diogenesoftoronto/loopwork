"""Proposal prompt template from arXiv:2610.02140 Section 4.3."""

from __future__ import annotations

PROPOSAL_TEMPLATE = """\
You are given a question, an expert solution, and an initial, partial response. Examine the \
solution, identifying all information provided in the reasoning process.

Question:
{query}

This is an expert solution to the query:
{trajectory}

Here is a partial response:
{partial}

Starting with the partial response, continue in your own words. Ensure your response is logically \
consistent with the expert solution and leads to a complete and correct final answer."""


def format_proposal_prompt(query: str, trajectory: str, partial: str = "") -> str:
    return PROPOSAL_TEMPLATE.format(query=query.strip(), trajectory=trajectory.strip(), partial=partial)
