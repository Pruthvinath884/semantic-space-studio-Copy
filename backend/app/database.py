from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional


DB_PATH = Path(__file__).resolve().parent.parent / "data" / "hai_embeddings.db"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class DatabaseManager:
    """SQLite persistence for sessions, vector snapshots, undo/redo history, HAI logs, feedback, and benchmarks."""

    def __init__(self, db_path: Optional[Path] = None) -> None:
        self.db_path = db_path or DB_PATH
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS sessions (
                    session_id TEXT PRIMARY KEY,
                    active_text TEXT NOT NULL DEFAULT '',
                    workflow_state TEXT NOT NULL DEFAULT 'IDLE',
                    is_paused INTEGER NOT NULL DEFAULT 0,
                    base_vector_json TEXT,
                    previous_vector_json TEXT,
                    current_vector_json TEXT,
                    latest_eval_json TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS custom_concepts (
                    id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    label TEXT NOT NULL,
                    text TEXT NOT NULL,
                    category TEXT NOT NULL,
                    vector_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS vector_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    step_index INTEGER NOT NULL,
                    label TEXT NOT NULL,
                    action_type TEXT NOT NULL,
                    vector_json TEXT NOT NULL,
                    previous_vector_json TEXT,
                    steering_params_json TEXT NOT NULL,
                    metrics_json TEXT,
                    is_undone INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS proposals (
                    id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    title TEXT NOT NULL,
                    method TEXT NOT NULL,
                    source_label TEXT,
                    target_label TEXT NOT NULL,
                    alpha REAL NOT NULL,
                    direction_json TEXT NOT NULL,
                    rationale TEXT NOT NULL,
                    expected_changes_json TEXT NOT NULL,
                    predicted_neighbors_json TEXT NOT NULL,
                    pre_eval_json TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    status TEXT NOT NULL DEFAULT 'pending',
                    feedback_note TEXT,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS agent_messages (
                    id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    agent_id TEXT NOT NULL,
                    agent_name TEXT NOT NULL,
                    target_agent TEXT NOT NULL,
                    message_type TEXT NOT NULL,
                    content TEXT NOT NULL,
                    metadata_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS feedback_weights (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    direction_key TEXT NOT NULL,
                    weight_delta REAL NOT NULL,
                    tag TEXT,
                    note TEXT,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS evaluations (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    mode TEXT NOT NULL,
                    input_text TEXT NOT NULL,
                    cosine_fidelity REAL NOT NULL,
                    target_alignment_delta REAL NOT NULL,
                    quality_score REAL NOT NULL,
                    drift_detected INTEGER NOT NULL DEFAULT 0,
                    duration_ms REAL NOT NULL DEFAULT 0.0,
                    user_satisfaction INTEGER,
                    perceived_control INTEGER,
                    notes TEXT,
                    created_at TEXT NOT NULL
                );
                """
            )

    def ensure_session(self, session_id: str) -> Dict[str, Any]:
        now = utc_now()
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM sessions WHERE session_id = ?", (session_id,)
            ).fetchone()
            if row is None:
                conn.execute(
                    """
                    INSERT INTO sessions (session_id, active_text, workflow_state, is_paused, created_at, updated_at)
                    VALUES (?, '', 'IDLE', 0, ?, ?)
                    """,
                    (session_id, now, now),
                )
                row = conn.execute(
                    "SELECT * FROM sessions WHERE session_id = ?", (session_id,)
                ).fetchone()
            return dict(row)

    def update_session_vectors(
        self,
        session_id: str,
        *,
        active_text: Optional[str] = None,
        workflow_state: Optional[str] = None,
        is_paused: Optional[bool] = None,
        base_vector: Optional[List[float]] = None,
        previous_vector: Optional[List[float]] = None,
        current_vector: Optional[List[float]] = None,
        latest_eval: Optional[Dict[str, Any]] = None,
        clear_previous: bool = False,
        clear_eval: bool = False,
    ) -> None:
        self.ensure_session(session_id)
        updates: List[str] = ["updated_at = ?"]
        params: List[Any] = [utc_now()]

        if active_text is not None:
            updates.append("active_text = ?")
            params.append(active_text)
        if workflow_state is not None:
            updates.append("workflow_state = ?")
            params.append(workflow_state)
        if is_paused is not None:
            updates.append("is_paused = ?")
            params.append(1 if is_paused else 0)
        if base_vector is not None:
            updates.append("base_vector_json = ?")
            params.append(json.dumps(base_vector))
        if previous_vector is not None:
            updates.append("previous_vector_json = ?")
            params.append(json.dumps(previous_vector))
        elif clear_previous:
            updates.append("previous_vector_json = NULL")
        if current_vector is not None:
            updates.append("current_vector_json = ?")
            params.append(json.dumps(current_vector))
        if latest_eval is not None:
            updates.append("latest_eval_json = ?")
            params.append(json.dumps(latest_eval))
        elif clear_eval:
            updates.append("latest_eval_json = NULL")

        params.append(session_id)
        with self._connect() as conn:
            conn.execute(
                f"UPDATE sessions SET {', '.join(updates)} WHERE session_id = ?",
                params,
            )

    def add_custom_concept(
        self,
        concept_id: str,
        session_id: str,
        label: str,
        text: str,
        category: str,
        vector: List[float],
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO custom_concepts (id, session_id, label, text, category, vector_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (concept_id, session_id, label, text, category, json.dumps(vector), utc_now()),
            )

    def get_custom_concepts(self, session_id: str) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM custom_concepts WHERE session_id = ? ORDER BY created_at ASC",
                (session_id,),
            ).fetchall()
            return [
                {
                    "id": r["id"],
                    "label": r["label"],
                    "text": r["text"],
                    "category": r["category"],
                    "vector": json.loads(r["vector_json"]),
                }
                for r in rows
            ]

    def reset_history_for_new_input(self, session_id: str) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM vector_history WHERE session_id = ?", (session_id,))
            conn.execute("DELETE FROM proposals WHERE session_id = ?", (session_id,))

    def push_history(
        self,
        session_id: str,
        label: str,
        action_type: str,
        vector: List[float],
        previous_vector: Optional[List[float]],
        steering_params: Dict[str, Any],
        metrics: Optional[Dict[str, Any]],
    ) -> int:
        with self._connect() as conn:
            # Clear undone future steps when branching a new operation
            conn.execute(
                "DELETE FROM vector_history WHERE session_id = ? AND is_undone = 1",
                (session_id,),
            )
            max_row = conn.execute(
                "SELECT COALESCE(MAX(step_index), -1) AS m FROM vector_history WHERE session_id = ?",
                (session_id,),
            ).fetchone()
            next_idx = int(max_row["m"]) + 1
            cur = conn.execute(
                """
                INSERT INTO vector_history
                (session_id, step_index, label, action_type, vector_json, previous_vector_json, steering_params_json, metrics_json, is_undone, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, 0, ?)
                """,
                (
                    session_id,
                    next_idx,
                    label,
                    action_type,
                    json.dumps(vector),
                    json.dumps(previous_vector) if previous_vector is not None else None,
                    json.dumps(steering_params),
                    json.dumps(metrics) if metrics is not None else None,
                    utc_now(),
                ),
            )
            return int(cur.lastrowid)

    def get_history(self, session_id: str, include_undone: bool = False) -> List[Dict[str, Any]]:
        query = "SELECT * FROM vector_history WHERE session_id = ?"
        if not include_undone:
            query += " AND is_undone = 0"
        query += " ORDER BY step_index ASC"
        with self._connect() as conn:
            rows = conn.execute(query, (session_id,)).fetchall()
            result = []
            for r in rows:
                result.append(
                    {
                        "id": r["id"],
                        "step_index": r["step_index"],
                        "label": r["label"],
                        "action_type": r["action_type"],
                        "vector": json.loads(r["vector_json"]),
                        "previous_vector": json.loads(r["previous_vector_json"])
                        if r["previous_vector_json"]
                        else None,
                        "steering_params": json.loads(r["steering_params_json"]),
                        "metrics": json.loads(r["metrics_json"]) if r["metrics_json"] else None,
                        "is_undone": bool(r["is_undone"]),
                        "created_at": r["created_at"],
                    }
                )
            return result

    def undo_step(self, session_id: str) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            active = conn.execute(
                "SELECT * FROM vector_history WHERE session_id = ? AND is_undone = 0 ORDER BY step_index DESC",
                (session_id,),
            ).fetchall()
            if len(active) <= 1:
                return None
            top = active[0]
            prev = active[1]
            conn.execute(
                "UPDATE vector_history SET is_undone = 1 WHERE id = ?",
                (top["id"],),
            )
            return {
                "restored": {
                    "vector": json.loads(prev["vector_json"]),
                    "previous_vector": json.loads(prev["previous_vector_json"])
                    if prev["previous_vector_json"]
                    else None,
                    "metrics": json.loads(prev["metrics_json"]) if prev["metrics_json"] else None,
                    "label": prev["label"],
                },
                "undone_label": top["label"],
            }

    def redo_step(self, session_id: str) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            undone = conn.execute(
                "SELECT * FROM vector_history WHERE session_id = ? AND is_undone = 1 ORDER BY step_index ASC LIMIT 1",
                (session_id,),
            ).fetchone()
            if undone is None:
                return None
            conn.execute(
                "UPDATE vector_history SET is_undone = 0 WHERE id = ?",
                (undone["id"],),
            )
            return {
                "restored": {
                    "vector": json.loads(undone["vector_json"]),
                    "previous_vector": json.loads(undone["previous_vector_json"])
                    if undone["previous_vector_json"]
                    else None,
                    "metrics": json.loads(undone["metrics_json"]) if undone["metrics_json"] else None,
                    "label": undone["label"],
                }
            }

    def save_proposals(self, session_id: str, proposals: List[Dict[str, Any]]) -> None:
        with self._connect() as conn:
            # Mark older pending proposals superseded if needed or replace current pending batch
            conn.execute(
                "DELETE FROM proposals WHERE session_id = ? AND status = 'pending'",
                (session_id,),
            )
            for p in proposals:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO proposals
                    (id, session_id, title, method, source_label, target_label, alpha, direction_json,
                     rationale, expected_changes_json, predicted_neighbors_json, pre_eval_json, confidence,
                     status, feedback_note, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        p["id"],
                        session_id,
                        p["title"],
                        p["method"],
                        p.get("source_label"),
                        p["target_label"],
                        float(p["alpha"]),
                        json.dumps(p["direction"]),
                        p["rationale"],
                        json.dumps(p["expected_changes"]),
                        json.dumps(p["predicted_neighbors"]),
                        json.dumps(p["pre_eval"]),
                        float(p["confidence"]),
                        p.get("status", "pending"),
                        p.get("feedback_note"),
                        utc_now(),
                    ),
                )

    def get_proposals(self, session_id: str) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM proposals WHERE session_id = ? ORDER BY created_at DESC LIMIT 10",
                (session_id,),
            ).fetchall()
            out = []
            for r in rows:
                out.append(
                    {
                        "id": r["id"],
                        "title": r["title"],
                        "method": r["method"],
                        "source_label": r["source_label"],
                        "target_label": r["target_label"],
                        "alpha": r["alpha"],
                        "direction": json.loads(r["direction_json"]),
                        "rationale": r["rationale"],
                        "expected_changes": json.loads(r["expected_changes_json"]),
                        "predicted_neighbors": json.loads(r["predicted_neighbors_json"]),
                        "pre_eval": json.loads(r["pre_eval_json"]),
                        "confidence": r["confidence"],
                        "status": r["status"],
                        "feedback_note": r["feedback_note"],
                    }
                )
            return out

    def get_proposal(self, proposal_id: str) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            r = conn.execute("SELECT * FROM proposals WHERE id = ?", (proposal_id,)).fetchone()
            if r is None:
                return None
            return {
                "id": r["id"],
                "session_id": r["session_id"],
                "title": r["title"],
                "method": r["method"],
                "source_label": r["source_label"],
                "target_label": r["target_label"],
                "alpha": r["alpha"],
                "direction": json.loads(r["direction_json"]),
                "rationale": r["rationale"],
                "expected_changes": json.loads(r["expected_changes_json"]),
                "predicted_neighbors": json.loads(r["predicted_neighbors_json"]),
                "pre_eval": json.loads(r["pre_eval_json"]),
                "confidence": r["confidence"],
                "status": r["status"],
                "feedback_note": r["feedback_note"],
            }

    def update_proposal_status(
        self,
        proposal_id: str,
        status: str,
        feedback_note: Optional[str] = None,
        modified_alpha: Optional[float] = None,
    ) -> None:
        with self._connect() as conn:
            if modified_alpha is not None:
                conn.execute(
                    "UPDATE proposals SET status = ?, feedback_note = ?, alpha = ? WHERE id = ?",
                    (status, feedback_note, modified_alpha, proposal_id),
                )
            else:
                conn.execute(
                    "UPDATE proposals SET status = ?, feedback_note = ? WHERE id = ?",
                    (status, feedback_note, proposal_id),
                )

    def add_agent_message(
        self,
        msg_id: str,
        session_id: str,
        agent_id: str,
        agent_name: str,
        target_agent: str,
        message_type: str,
        content: str,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        ts = utc_now()
        meta = metadata or {}
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO agent_messages
                (id, session_id, agent_id, agent_name, target_agent, message_type, content, metadata_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    msg_id,
                    session_id,
                    agent_id,
                    agent_name,
                    target_agent,
                    message_type,
                    content,
                    json.dumps(meta),
                    ts,
                ),
            )
        return {
            "id": msg_id,
            "agent_id": agent_id,
            "agent_name": agent_name,
            "target_agent": target_agent,
            "message_type": message_type,
            "content": content,
            "metadata": meta,
            "created_at": ts,
        }

    def get_agent_messages(self, session_id: str, limit: int = 80) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM agent_messages WHERE session_id = ? ORDER BY created_at ASC LIMIT ?",
                (session_id, limit),
            ).fetchall()
            return [
                {
                    "id": r["id"],
                    "agent_id": r["agent_id"],
                    "agent_name": r["agent_name"],
                    "target_agent": r["target_agent"],
                    "message_type": r["message_type"],
                    "content": r["content"],
                    "metadata": json.loads(r["metadata_json"]),
                    "created_at": r["created_at"],
                }
                for r in rows
            ]

    def clear_agent_messages(self, session_id: str) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM agent_messages WHERE session_id = ?", (session_id,))

    def add_feedback_weight(
        self,
        session_id: str,
        direction_key: str,
        weight_delta: float,
        tag: Optional[str] = None,
        note: Optional[str] = None,
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO feedback_weights (session_id, direction_key, weight_delta, tag, note, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (session_id, direction_key, weight_delta, tag, note, utc_now()),
            )

    def get_feedback_weights(self, session_id: str) -> Dict[str, float]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT direction_key, SUM(weight_delta) AS total_delta
                FROM feedback_weights
                WHERE session_id = ?
                GROUP BY direction_key
                """,
                (session_id,),
            ).fetchall()
            return {r["direction_key"]: float(r["total_delta"]) for r in rows}

    def record_evaluation(
        self,
        session_id: str,
        mode: str,
        input_text: str,
        cosine_fidelity: float,
        target_alignment_delta: float,
        quality_score: float,
        drift_detected: bool,
        duration_ms: float = 0.0,
        user_satisfaction: Optional[int] = None,
        perceived_control: Optional[int] = None,
        notes: Optional[str] = None,
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO evaluations
                (session_id, mode, input_text, cosine_fidelity, target_alignment_delta,
                 quality_score, drift_detected, duration_ms, user_satisfaction, perceived_control, notes, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    session_id,
                    mode,
                    input_text,
                    cosine_fidelity,
                    target_alignment_delta,
                    quality_score,
                    1 if drift_detected else 0,
                    duration_ms,
                    user_satisfaction,
                    perceived_control,
                    notes,
                    utc_now(),
                ),
            )

    def get_evaluations(self, session_id: Optional[str] = None) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            if session_id:
                rows = conn.execute(
                    "SELECT * FROM evaluations WHERE session_id = ? ORDER BY created_at DESC LIMIT 200",
                    (session_id,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM evaluations ORDER BY created_at DESC LIMIT 200"
                ).fetchall()
            return [dict(r) for r in rows]
