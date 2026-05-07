from typing import List, Optional
from pydantic import BaseModel, Field


class ResearchRequest(BaseModel):
    topic: str
    max_iterations: Optional[int] = Field(
        default=None,
        ge=1,
        le=10,
        description="Override the configured max research→reflect iterations.",
    )


class SourceInfo(BaseModel):
    title: str
    url: str
    snippet: str


class ResearchNoteInfo(BaseModel):
    question: str
    findings: str
    sources: List[SourceInfo]


class ResearchResponse(BaseModel):
    topic: str
    report: str
    notes: List[ResearchNoteInfo]
    iterations: int


class HealthResponse(BaseModel):
    status: str
    ollama_reachable: bool
    model: str
