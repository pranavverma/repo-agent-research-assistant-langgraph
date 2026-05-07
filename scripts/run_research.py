"""
CLI entry point for the research agent.

Usage:
    python scripts/run_research.py "The role of attention mechanisms in modern NLP"
    python scripts/run_research.py "Quantum computing fundamentals" --output report.md
    python scripts/run_research.py "Climate tech startups" --max-iterations 2
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import yaml


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the autonomous research agent")
    parser.add_argument("topic", help="Research topic or question")
    parser.add_argument("--config", default="config/config.yaml")
    parser.add_argument("--output", help="Write the final report to this file")
    parser.add_argument("--max-iterations", type=int, help="Override max research loops")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    if args.max_iterations:
        cfg["agent"]["max_iterations"] = args.max_iterations

    from src.agent.graph import build_graph

    graph = build_graph(cfg)
    initial = {
        "topic": args.topic,
        "plan": [],
        "answered": [],
        "notes": [],
        "reflection": "",
        "report": "",
        "iterations": 0,
    }

    print(f"\nTopic: {args.topic}")
    print("=" * 65)

    final_state = initial.copy()

    for chunk in graph.stream(initial, stream_mode="values"):
        # Each chunk is the full state after a node has run; diff against previous
        node_ran = _detect_node(final_state, chunk)
        final_state = chunk

        if node_ran == "planner":
            print(f"\n[Planner]  {len(chunk['plan'])} sub-questions:")
            for i, q in enumerate(chunk["plan"], 1):
                print(f"  {i}. {q}")

        elif node_ran == "researcher":
            new_notes = len(chunk["notes"]) - len([n for n in chunk["notes"] if n["question"] in initial.get("answered", [])])
            print(f"\n[Researcher]  gathered {len(chunk['answered'])} notes so far")

        elif node_ran == "reflector":
            verdict = chunk["reflection"]
            tag = "SUFFICIENT ✓" if verdict.upper().startswith("SUFFICIENT") else f"NEEDS MORE ↻  (loop {chunk['iterations']})"
            print(f"\n[Reflector]  {tag}")

        elif node_ran == "writer":
            print("\n[Writer]  report compiled ✓")

    print(f"\n{'=' * 65}\n")
    print(final_state["report"])

    if args.output:
        Path(args.output).write_text(final_state["report"], encoding="utf-8")
        print(f"\nSaved to {args.output}")


def _detect_node(prev: dict, curr: dict) -> str:
    """Heuristic: figure out which node just ran by what changed in state."""
    if curr.get("plan") and not prev.get("plan"):
        return "planner"
    if curr.get("report") and not prev.get("report"):
        return "writer"
    if curr.get("reflection") != prev.get("reflection"):
        return "reflector"
    if len(curr.get("answered", [])) > len(prev.get("answered", [])):
        return "researcher"
    return "unknown"


if __name__ == "__main__":
    main()
