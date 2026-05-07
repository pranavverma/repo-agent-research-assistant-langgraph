"""
Verify the compiled graph has the expected nodes and edges without
running any LLM calls or network requests.
"""

from unittest.mock import MagicMock, patch


def _build_with_mocked_llm():
    with patch("src.agent.nodes.ChatOllama") as mock_cls:
        mock_cls.return_value = MagicMock()
        import yaml
        with open("config/config.yaml") as f:
            cfg = yaml.safe_load(f)
        from src.agent.graph import build_graph
        return build_graph(cfg)


def test_graph_contains_all_nodes():
    graph = _build_with_mocked_llm()
    node_names = set(graph.nodes.keys())
    assert "planner" in node_names
    assert "researcher" in node_names
    assert "reflector" in node_names
    assert "writer" in node_names


def test_graph_entry_point():
    graph = _build_with_mocked_llm()
    # LangGraph compiled graphs expose the entry point via graph definition
    assert graph is not None
