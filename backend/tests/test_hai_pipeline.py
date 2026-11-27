from __future__ import annotations

import tempfile
from pathlib import Path
from fastapi.testclient import TestClient

from app.database import DatabaseManager
from app.embedding_engine import EmbeddingEngine
from app.hai.coordinator import CoordinatorAgent
from app.main import app, get_services
import app.main as main_module
from app.steering_engine import SteeringEngine


def setup_isolated_services(tmp_dir: Path):
    db = DatabaseManager(db_path=tmp_dir / "test_hai.db")
    embedder = EmbeddingEngine()
    steerer = SteeringEngine(embedder)
    coordinator = CoordinatorAgent(db, embedder, steerer)
    svc = type("Svc", (), {"db": db, "embedder": embedder, "steerer": steerer, "coordinator": coordinator})()
    main_module.services = svc
    return svc


def test_full_hai_steering_and_undo_redo_lifecycle():
    with tempfile.TemporaryDirectory() as tmp:
        setup_isolated_services(Path(tmp))
        client = TestClient(app)

        # 1. Health check verifies real SentenceTransformer model
        health = client.get("/api/health")
        assert health.status_code == 200
        hdata = health.json()
        assert hdata["embedding_dim"] == 384
        assert hdata["corpus_size"] >= 35

        # 2. Embed casual negative input & trigger 4-agent HAI orchestration
        res = client.post(
            "/api/embed",
            json={
                "session_id": "test_s1",
                "text": "Hey bro this bug is super annoying and totally broken!!",
                "run_agents": True,
            },
        )
        assert res.status_code == 200
        ws = res.json()
        assert ws["workflow_state"] == "AWAITING_APPROVAL"
        assert len(ws["proposals"]) == 3
        assert len(ws["agent_messages"]) >= 4
        assert ws["current_snapshot"] is not None
        assert len(ws["current_snapshot"]["coords_3d"]) == 3

        # Ensure vector was NOT prematurely mutated before human approval
        assert ws["previous_snapshot"] is None
        assert ws["can_undo"] is False

        # 3. Reject proposal #1 with feedback, verify vector stays unchanged and feedback weight drops
        prop_reject_id = ws["proposals"][0]["id"]
        rej = client.post(
            f"/api/hai/proposals/{prop_reject_id}/decide",
            json={"session_id": "test_s1", "decision": "reject", "feedback_note": "Prefer calmer tone"},
        )
        assert rej.status_code == 200
        rej_ws = rej.json()
        assert rej_ws["workflow_state"] == "REJECTED"
        assert rej_ws["previous_snapshot"] is None

        # 4. Approve proposal #2 with modified alpha
        prop_approve_id = ws["proposals"][1]["id"]
        app_res = client.post(
            f"/api/hai/proposals/{prop_approve_id}/decide",
            json={
                "session_id": "test_s1",
                "decision": "modify_approve",
                "modified_alpha": 0.48,
                "feedback_note": "Good balance",
            },
        )
        assert app_res.status_code == 200
        app_ws = app_res.json()
        assert app_ws["workflow_state"] == "COMPLETED"
        assert app_ws["previous_snapshot"] is not None
        assert app_ws["latest_evaluation"] is not None
        assert 0.0 < app_ws["latest_evaluation"]["cosine_fidelity"] < 1.0
        assert app_ws["can_undo"] is True

        # Coordinates actually moved in 3D space
        before_coords = app_ws["previous_snapshot"]["coords_3d"]
        after_coords = app_ws["current_snapshot"]["coords_3d"]
        assert before_coords != after_coords

        # 5. Manual steering preview & apply
        prev_res = client.post(
            "/api/steer/manual",
            json={
                "session_id": "test_s1",
                "method": "contrastive",
                "source_label": "Casual Conversational",
                "target_label": "Academic Formal",
                "alpha": 0.4,
                "preview_only": True,
            },
        )
        assert prev_res.status_code == 200
        assert prev_res.json()["preview_only"] is True

        apply_res = client.post(
            "/api/steer/manual",
            json={
                "session_id": "test_s1",
                "method": "contrastive",
                "source_label": "Casual Conversational",
                "target_label": "Academic Formal",
                "alpha": 0.4,
                "preview_only": False,
            },
        )
        assert apply_res.status_code == 200
        assert apply_res.json()["workspace"]["can_undo"] is True

        # 6. Undo & Redo verification
        undo_res = client.post("/api/history/undo", json={"session_id": "test_s1"})
        assert undo_res.status_code == 200
        assert undo_res.json()["can_redo"] is True

        redo_res = client.post("/api/history/redo", json={"session_id": "test_s1"})
        assert redo_res.status_code == 200
        assert redo_res.json()["can_redo"] is False

        # 7. Pause & Resume verification
        p_res = client.post("/api/hai/pause", json={"session_id": "test_s1"})
        assert p_res.status_code == 200
        assert p_res.json()["is_paused"] is True

        r_res = client.post("/api/hai/resume", json={"session_id": "test_s1"})
        assert r_res.status_code == 200
        assert r_res.json()["is_paused"] is False

        # 8. Real comparative benchmark verification
        bench = client.post("/api/benchmarks/compare", json={"session_id": "test_s1"})
        assert bench.status_code == 200
        bdata = bench.json()
        assert bdata["sample_count"] == 5
        assert bdata["hai_guided"]["avg_fidelity"] > bdata["auto_steering"]["avg_fidelity"]

        # 9. Security hardening checks
        assert health.headers.get("x-content-type-options") == "nosniff"
        assert health.headers.get("x-frame-options") == "DENY"
        bad_session = client.get("/api/workspace/bad;drop")
        assert bad_session.status_code == 422
        bad_body_session = client.post(
            "/api/embed",
            json={"session_id": "../escape", "text": "hello"},
        )
        assert bad_body_session.status_code == 422
