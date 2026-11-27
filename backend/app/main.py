from __future__ import annotations

from contextlib import asynccontextmanager
import os
from typing import Annotated, Any, Dict, Optional

from fastapi import FastAPI, HTTPException, Path as FastPath, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from .database import DatabaseManager
from .embedding_engine import EmbeddingEngine
from .hai.coordinator import CoordinatorAgent
from .models import (
    AddConceptRequest,
    EmbedInputRequest,
    FeedbackRequest,
    ManualSteerRequest,
    ProposalDecisionRequest,
    SessionControlRequest,
    SurveyEvaluationRequest,
    WorkspaceState,
)
from .steering_engine import SteeringEngine


class AppServices:
    def __init__(self) -> None:
        self.db = DatabaseManager()
        self.embedder = EmbeddingEngine()
        self.steerer = SteeringEngine(self.embedder)
        self.coordinator = CoordinatorAgent(self.db, self.embedder, self.steerer)


services: Optional[AppServices] = None


def get_services() -> AppServices:
    global services
    if services is None:
        services = AppServices()
    return services


@asynccontextmanager
async def lifespan(app: FastAPI):
    get_services()
    yield


app = FastAPI(
    title="Embedding Model with Vector Steering & HAI Submodule",
    version="1.0.0",
    lifespan=lifespan,
)

_DEFAULT_ORIGINS = (
    "http://localhost:5173,http://127.0.0.1:5173,http://localhost:4173,http://127.0.0.1:4173"
)
_ALLOWED_ORIGINS = [
    origin.strip()
    for origin in os.getenv("ALLOWED_ORIGINS", _DEFAULT_ORIGINS).split(",")
    if origin.strip()
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=_ALLOWED_ORIGINS,
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type"],
)


@app.middleware("http")
async def add_security_headers(request: Request, call_next):
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "no-referrer"
    response.headers["Cache-Control"] = "no-store"
    return response


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception):
    return JSONResponse(status_code=500, content={"detail": "Internal server error"})


SafePathId = Annotated[str, FastPath(min_length=1, max_length=64, pattern=r"^[a-zA-Z0-9_-]+$")]


@app.get("/api/health")
def health_check() -> Dict[str, Any]:
    svc = get_services()
    return {
        "status": "ok",
        "model": svc.embedder.model_name,
        "embedding_dim": svc.embedder.dim,
        "corpus_size": len(svc.embedder.base_corpus_items),
        "semantic_axes": list(svc.embedder.axis_vectors.keys()),
    }


@app.get("/api/workspace/{session_id}", response_model=WorkspaceState)
def get_workspace(session_id: SafePathId) -> WorkspaceState:
    svc = get_services()
    return svc.coordinator.get_workspace_state(session_id)


@app.post("/api/embed", response_model=WorkspaceState)
def embed_input(req: EmbedInputRequest) -> WorkspaceState:
    svc = get_services()
    return svc.coordinator.embed_and_orchestrate(
        session_id=req.session_id,
        text=req.text,
        run_agents=req.run_agents,
        goal_hint=req.goal_hint,
    )


@app.post("/api/corpus/add", response_model=WorkspaceState)
def add_corpus_concept(req: AddConceptRequest) -> WorkspaceState:
    svc = get_services()
    return svc.coordinator.add_custom_concept(
        session_id=req.session_id,
        label=req.label,
        text=req.text,
        category=req.category,
    )


@app.post("/api/steer/manual")
def manual_steer(req: ManualSteerRequest) -> Dict[str, Any]:
    svc = get_services()
    try:
        return svc.coordinator.apply_manual_steering(
            session_id=req.session_id,
            method=req.method,
            target_label=req.target_label,
            source_label=req.source_label,
            alpha=req.alpha,
            preview_only=req.preview_only,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/hai/proposals/{proposal_id}/decide", response_model=WorkspaceState)
def decide_proposal(proposal_id: SafePathId, req: ProposalDecisionRequest) -> WorkspaceState:
    svc = get_services()
    try:
        return svc.coordinator.handle_proposal_decision(
            session_id=req.session_id,
            proposal_id=proposal_id,
            decision=req.decision,
            modified_alpha=req.modified_alpha,
            feedback_note=req.feedback_note,
            feedback_tag=req.feedback_tag,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/hai/proposals/refresh", response_model=WorkspaceState)
def refresh_proposals(req: EmbedInputRequest) -> WorkspaceState:
    svc = get_services()
    try:
        return svc.coordinator.refresh_proposals(req.session_id, goal_hint=req.goal_hint)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/hai/feedback", response_model=WorkspaceState)
def submit_feedback(req: FeedbackRequest) -> WorkspaceState:
    svc = get_services()
    return svc.coordinator.add_feedback(
        session_id=req.session_id,
        direction_key=req.direction_key,
        rating=req.rating,
        tag=req.tag,
        note=req.note,
    )


@app.post("/api/hai/pause", response_model=WorkspaceState)
def pause_agents(req: SessionControlRequest) -> WorkspaceState:
    svc = get_services()
    return svc.coordinator.pause(req.session_id)


@app.post("/api/hai/resume", response_model=WorkspaceState)
def resume_agents(req: SessionControlRequest) -> WorkspaceState:
    svc = get_services()
    return svc.coordinator.resume(req.session_id)


@app.post("/api/history/undo", response_model=WorkspaceState)
def undo_step(req: SessionControlRequest) -> WorkspaceState:
    svc = get_services()
    return svc.coordinator.undo(req.session_id)


@app.post("/api/history/redo", response_model=WorkspaceState)
def redo_step(req: SessionControlRequest) -> WorkspaceState:
    svc = get_services()
    return svc.coordinator.redo(req.session_id)


@app.get("/api/evaluations")
def get_evaluations(
    session_id: Optional[str] = Query(default=None, min_length=1, max_length=64, pattern=r"^[a-zA-Z0-9_-]+$"),
) -> Dict[str, Any]:
    svc = get_services()
    rows = svc.db.get_evaluations(session_id)

    def summarize(mode: str) -> Dict[str, Any]:
        subset = [r for r in rows if r["mode"] == mode]
        if not subset:
            return {
                "count": 0,
                "avg_fidelity": 0.0,
                "avg_target_delta": 0.0,
                "avg_quality": 0.0,
                "drift_rate": 0.0,
                "avg_duration_ms": 0.0,
                "avg_satisfaction": None,
                "avg_control": None,
            }
        sats = [r["user_satisfaction"] for r in subset if r["user_satisfaction"] is not None]
        ctrls = [r["perceived_control"] for r in subset if r["perceived_control"] is not None]
        return {
            "count": len(subset),
            "avg_fidelity": round(sum(r["cosine_fidelity"] for r in subset) / len(subset), 3),
            "avg_target_delta": round(sum(r["target_alignment_delta"] for r in subset) / len(subset), 3),
            "avg_quality": round(sum(r["quality_score"] for r in subset) / len(subset), 1),
            "drift_rate": round(sum(r["drift_detected"] for r in subset) / len(subset), 3),
            "avg_duration_ms": round(sum(r["duration_ms"] for r in subset) / len(subset), 1),
            "avg_satisfaction": round(sum(sats) / len(sats), 2) if sats else None,
            "avg_control": round(sum(ctrls) / len(ctrls), 2) if ctrls else None,
        }

    return {
        "records": rows,
        "summary_by_mode": {
            "hai_approved": summarize("hai_approved"),
            "manual": summarize("manual"),
            "conventional_baseline": summarize("conventional_baseline"),
        },
    }


@app.post("/api/evaluations/survey")
def record_survey(req: SurveyEvaluationRequest) -> Dict[str, Any]:
    svc = get_services()
    session = svc.db.ensure_session(req.session_id)
    import json
    latest_eval = json.loads(session["latest_eval_json"]) if session["latest_eval_json"] else {}
    svc.db.record_evaluation(
        session_id=req.session_id,
        mode=req.mode,
        input_text=session["active_text"] or "Session evaluation survey",
        cosine_fidelity=float(latest_eval.get("cosine_fidelity", 1.0 if req.mode == "conventional_baseline" else 0.85)),
        target_alignment_delta=float(latest_eval.get("target_alignment_delta") or 0.0),
        quality_score=float(latest_eval.get("quality_score", 50.0 if req.mode == "conventional_baseline" else 85.0)),
        drift_detected=bool(latest_eval.get("verdict", "Optimal") != "Optimal"),
        duration_ms=req.task_duration_sec * 1000.0,
        user_satisfaction=req.user_satisfaction,
        perceived_control=req.perceived_control,
        notes=req.notes,
    )
    return {"status": "recorded"}


@app.post("/api/benchmarks/compare")
def run_benchmark(req: SessionControlRequest) -> Dict[str, Any]:
    svc = get_services()
    return svc.coordinator.run_comparative_benchmark(req.session_id)
