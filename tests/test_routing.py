"""
Tests for the graph routing logic. These run without Ollama or network access
since they only exercise the conditional edge function.
"""

import pytest
from src.agent.graph import _should_write


_CFG = {"agent": {"max_iterations": 3}}


def test_routes_to_write_when_sufficient():
    state = {"reflection": "SUFFICIENT: all questions are well covered.", "iterations": 1}
    assert _should_write(state, _CFG) == "write"


def test_routes_to_research_when_needs_more():
    state = {"reflection": "NEEDS_MORE: missing recent statistics.", "iterations": 1}
    assert _should_write(state, _CFG) == "research_more"


def test_forces_write_at_max_iterations():
    state = {"reflection": "NEEDS_MORE: still incomplete.", "iterations": 3}
    assert _should_write(state, _CFG) == "write"


def test_forces_write_beyond_max_iterations():
    state = {"reflection": "NEEDS_MORE: still incomplete.", "iterations": 99}
    assert _should_write(state, _CFG) == "write"


def test_sufficient_check_is_case_insensitive():
    state = {"reflection": "sufficient: done.", "iterations": 1}
    assert _should_write(state, _CFG) == "write"


def test_custom_max_iterations_respected():
    cfg = {"agent": {"max_iterations": 1}}
    state = {"reflection": "NEEDS_MORE: more data required.", "iterations": 1}
    assert _should_write(state, cfg) == "write"
