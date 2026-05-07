from langgraph.graph import END, StateGraph

from src.agent.nodes import plan, reflect, research, write
from src.agent.state import ResearchState


def _should_write(state: ResearchState, cfg: dict) -> str:
    """
    Conditional routing function called after the reflector node.

    Forces a transition to the writer when the iteration budget is exhausted,
    even if the reflector still wants more research — this prevents infinite loops.
    """
    if state["iterations"] >= cfg["agent"]["max_iterations"]:
        return "write"
    if state["reflection"].upper().startswith("SUFFICIENT"):
        return "write"
    return "research_more"


def build_graph(cfg: dict):
    """
    Compile the research agent graph.

    Topology:
        planner
            │
        researcher ◄──────────────────────┐
            │                             │ (research_more)
        reflector ──── write ────► writer ─┘
                                    │
                                   END
    """
    workflow = StateGraph(ResearchState)

    workflow.add_node("planner", lambda s: plan(s, cfg))
    workflow.add_node("researcher", lambda s: research(s, cfg))
    workflow.add_node("reflector", lambda s: reflect(s, cfg))
    workflow.add_node("writer", lambda s: write(s, cfg))

    workflow.set_entry_point("planner")
    workflow.add_edge("planner", "researcher")
    workflow.add_edge("researcher", "reflector")
    workflow.add_conditional_edges(
        "reflector",
        lambda s: _should_write(s, cfg),
        {"research_more": "researcher", "write": "writer"},
    )
    workflow.add_edge("writer", END)

    return workflow.compile()
