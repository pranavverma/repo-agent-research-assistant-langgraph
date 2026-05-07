import logging
import re
from typing import List

from langchain_core.messages import HumanMessage
from langchain_ollama import ChatOllama

from src.agent.state import ResearchNote, ResearchState, Source
from src.agent.tools import web_search

logger = logging.getLogger(__name__)


def _llm(cfg: dict) -> ChatOllama:
    return ChatOllama(
        model=cfg["ollama"]["model"],
        base_url=cfg["ollama"]["base_url"],
        temperature=cfg["ollama"]["temperature"],
    )


# ------------------------------------------------------------------ #
#  Node: planner                                                        #
# ------------------------------------------------------------------ #

def plan(state: ResearchState, cfg: dict) -> dict:
    """
    Decompose the research topic into a set of focused sub-questions.

    Generating a plan first (rather than searching immediately) lets the agent
    cover the topic systematically instead of following whatever the first
    search result happens to be about.
    """
    n = cfg["agent"]["plan_questions"]
    prompt = (
        f"You are a research planner. Break the following topic into exactly {n} specific, "
        f"non-overlapping sub-questions that together provide comprehensive coverage.\n\n"
        f"Topic: {state['topic']}\n\n"
        f"Return a numbered list only — one question per line, no preamble."
    )

    response = _llm(cfg).invoke([HumanMessage(content=prompt)])
    text = response.content.strip()

    questions = []
    for line in text.splitlines():
        cleaned = re.sub(r"^\s*\d+[.)]\s*", "", line).strip()
        if cleaned:
            questions.append(cleaned)

    # fallback if LLM didn't number its output
    if not questions:
        questions = [l.strip() for l in text.splitlines() if l.strip()]

    questions = questions[:n]
    logger.info(f"Plan: {len(questions)} sub-questions generated")
    return {
        "plan": questions,
        "answered": [],
        "notes": [],
        "reflection": "",
        "report": "",
        "iterations": 0,
    }


# ------------------------------------------------------------------ #
#  Node: researcher                                                     #
# ------------------------------------------------------------------ #

def research(state: ResearchState, cfg: dict) -> dict:
    """
    Search the web for every unanswered sub-question and summarise findings.

    Each question is searched independently so results stay focused. The LLM
    then distils the raw snippets into a coherent paragraph rather than just
    concatenating them.
    """
    pending = [q for q in state["plan"] if q not in state["answered"]]
    new_notes: List[ResearchNote] = []
    answered = list(state["answered"])

    for question in pending:
        logger.info(f"Researching: {question}")
        results = web_search(question, max_results=cfg["agent"]["search_results"])

        if not results:
            note = ResearchNote(question=question, findings="No results found.", sources=[])
        else:
            context = "\n\n".join(
                f"Title: {r['title']}\nURL: {r['url']}\n{r['snippet']}"
                for r in results
            )
            summary_prompt = (
                f"Using only the search results below, write a concise factual summary "
                f"(3–5 sentences) that directly answers:\n\n"
                f"Question: {question}\n\n"
                f"Search results:\n{context}\n\n"
                f"Write the summary only — no preamble."
            )
            findings = _llm(cfg).invoke([HumanMessage(content=summary_prompt)]).content.strip()
            sources = [
                Source(title=r["title"], url=r["url"], snippet=r["snippet"][:200])
                for r in results
            ]
            note = ResearchNote(question=question, findings=findings, sources=sources)

        new_notes.append(note)
        answered.append(question)

    return {
        "notes": state["notes"] + new_notes,
        "answered": answered,
    }


# ------------------------------------------------------------------ #
#  Node: reflector                                                      #
# ------------------------------------------------------------------ #

def reflect(state: ResearchState, cfg: dict) -> dict:
    """
    Critically assess whether the gathered notes are sufficient for a full report.

    If gaps remain and the iteration budget hasn't been exhausted, the reflector
    adds follow-up questions to the plan so the researcher can fill them in on
    the next cycle. This is the core of the agent's self-correction loop.
    """
    notes_text = "\n\n".join(
        f"Q: {n['question']}\nFindings: {n['findings']}" for n in state["notes"]
    )

    prompt = (
        f'You are a critical research reviewer. The research topic is: "{state["topic"]}"\n\n'
        f"Gathered research notes:\n{notes_text}\n\n"
        f"Decide whether these notes are sufficient for a comprehensive report.\n"
        f"  - If yes, respond: SUFFICIENT: [one sentence explaining why]\n"
        f"  - If no, respond: NEEDS_MORE: then list 1–2 specific follow-up questions "
        f"(one per line) that would fill the gaps.\n"
        f"Your response MUST start with SUFFICIENT or NEEDS_MORE."
    )

    verdict = _llm(cfg).invoke([HumanMessage(content=prompt)]).content.strip()
    new_iter = state["iterations"] + 1
    logger.info(f"Reflection #{new_iter}: {verdict[:120]}")

    updates: dict = {"reflection": verdict, "iterations": new_iter}

    if verdict.upper().startswith("NEEDS_MORE") and new_iter < cfg["agent"]["max_iterations"]:
        follow_ups = [
            re.sub(r"^\s*[-*\d.]+\s*", "", line).strip()
            for line in verdict.splitlines()[1:]
            if line.strip()
        ]
        if follow_ups:
            updates["plan"] = state["plan"] + follow_ups

    return updates


# ------------------------------------------------------------------ #
#  Node: writer                                                         #
# ------------------------------------------------------------------ #

def write(state: ResearchState, cfg: dict) -> dict:
    """
    Synthesise all research notes into a structured markdown report.
    Sources are appended as a reference list at the end.
    """
    notes_text = "\n\n".join(
        f"### {n['question']}\n{n['findings']}" for n in state["notes"]
    )

    prompt = (
        f'Write a well-structured research report on: "{state["topic"]}"\n\n'
        f"Base the report solely on these research notes:\n\n{notes_text}\n\n"
        f"Structure:\n"
        f"1. Brief introduction\n"
        f"2. One section per research question (use the question as the heading)\n"
        f"3. Conclusion summarising key takeaways\n\n"
        f"Format in markdown. Do not add information not present in the notes."
    )

    report = _llm(cfg).invoke([HumanMessage(content=prompt)]).content.strip()

    # Build a deduplicated source list
    seen_urls: set = set()
    source_lines = []
    for note in state["notes"]:
        for s in note["sources"]:
            if s.get("url") and s["url"] not in seen_urls:
                seen_urls.add(s["url"])
                source_lines.append(f"- [{s['title']}]({s['url']})")

    if source_lines:
        report += "\n\n---\n\n## Sources\n\n" + "\n".join(source_lines)

    return {"report": report}
