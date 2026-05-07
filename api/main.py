import json
import logging
from contextlib import asynccontextmanager

import httpx
import yaml
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse

from api.schemas import HealthResponse, ResearchRequest, ResearchResponse
from src.agent.graph import build_graph

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

cfg: dict = {}


def _load_config(path: str = "config/config.yaml") -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def _make_cfg(base: dict, req: ResearchRequest) -> dict:
    """Merge per-request overrides onto the base config."""
    if req.max_iterations is None:
        return base
    return {**base, "agent": {**base["agent"], "max_iterations": req.max_iterations}}


@asynccontextmanager
async def lifespan(app: FastAPI):
    global cfg
    cfg = _load_config()
    yield


app = FastAPI(
    title="Research Agent API",
    description=(
        "Autonomous research assistant built on LangGraph. "
        "Provide a topic and the agent plans, searches, reflects, and writes a full report."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

_EMPTY_STATE = {
    "topic": "",
    "plan": [],
    "answered": [],
    "notes": [],
    "reflection": "",
    "report": "",
    "iterations": 0,
}


@app.get("/health", response_model=HealthResponse)
async def health():
    ollama_ok = False
    try:
        async with httpx.AsyncClient(timeout=3.0) as client:
            r = await client.get(f"{cfg['ollama']['base_url']}/api/tags")
            ollama_ok = r.status_code == 200
    except Exception:
        pass
    return HealthResponse(
        status="ok",
        ollama_reachable=ollama_ok,
        model=cfg.get("ollama", {}).get("model", "unknown"),
    )


@app.post("/research", response_model=ResearchResponse)
def run_research(req: ResearchRequest):
    """Run the full agent pipeline and return the completed report."""
    run_cfg = _make_cfg(cfg, req)
    graph = build_graph(run_cfg)
    final = graph.invoke({**_EMPTY_STATE, "topic": req.topic})
    return ResearchResponse(
        topic=req.topic,
        report=final["report"],
        notes=final["notes"],
        iterations=final["iterations"],
    )


@app.post("/research/stream")
def run_research_stream(req: ResearchRequest):
    """
    Stream node-by-node progress as newline-delimited JSON.
    Each line: {"node": "<name>", "data": {...}}
    Final line carries the completed report.
    """
    run_cfg = _make_cfg(cfg, req)
    graph = build_graph(run_cfg)

    def event_gen():
        for chunk in graph.stream({**_EMPTY_STATE, "topic": req.topic}, stream_mode="updates"):
            for node_name, updates in chunk.items():
                # omit raw notes array from stream to keep payloads small
                payload = {k: v for k, v in updates.items() if k != "notes"}
                if "notes" in updates:
                    payload["notes_added"] = len(updates["notes"])
                yield json.dumps({"node": node_name, "data": payload}) + "\n"

    return StreamingResponse(event_gen(), media_type="application/x-ndjson")
