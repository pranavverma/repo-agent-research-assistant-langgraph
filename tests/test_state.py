from src.agent.state import ResearchNote, ResearchState, Source


def test_source_fields():
    s = Source(title="Example", url="https://example.com", snippet="A snippet")
    assert s["title"] == "Example"
    assert s["url"] == "https://example.com"


def test_research_note_fields():
    note = ResearchNote(
        question="What is X?",
        findings="X is Y.",
        sources=[Source(title="Ref", url="https://ref.com", snippet="...")],
    )
    assert note["question"] == "What is X?"
    assert len(note["sources"]) == 1


def test_research_state_defaults():
    state = ResearchState(
        topic="Test topic",
        plan=[],
        answered=[],
        notes=[],
        reflection="",
        report="",
        iterations=0,
    )
    assert state["topic"] == "Test topic"
    assert state["iterations"] == 0
    assert state["notes"] == []


def test_research_state_with_notes():
    note = ResearchNote(question="Q1?", findings="Finding 1.", sources=[])
    state = ResearchState(
        topic="Topic",
        plan=["Q1?"],
        answered=["Q1?"],
        notes=[note],
        reflection="SUFFICIENT: covered.",
        report="",
        iterations=1,
    )
    assert len(state["notes"]) == 1
    assert state["answered"] == ["Q1?"]
