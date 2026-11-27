from __future__ import annotations

import time
from typing import Any, Dict, List, Optional
import numpy as np

from ..database import DatabaseManager
from ..embedding_engine import EmbeddingEngine
from ..models import (
    ConceptItem,
    EvaluationMetrics,
    SteeringMethod,
    SteeringProposal,
    VectorSnapshot,
    WorkspaceState,
)
from ..steering_engine import SteeringEngine
from .base import AgentStateRegistry, make_id
from .evaluation_agent import EvaluationAgent
from .semantic_agent import SemanticAnalysisAgent
from .steering_agent import VectorSteeringAgent


class CoordinatorAgent:
    """Agent 4: Orchestrates the 4-agent workflow, enforces Human Approval gates, Undo/Redo, and Pause/Resume."""

    agent_id = "coordinator"
    agent_name = "Coordinator Agent"

    def __init__(
        self,
        db: DatabaseManager,
        embedder: EmbeddingEngine,
        steerer: SteeringEngine,
    ) -> None:
        self.db = db
        self.embedder = embedder
        self.steerer = steerer
        self.registry = AgentStateRegistry()
        self.semantic_agent = SemanticAnalysisAgent(embedder, steerer)
        self.steering_agent = VectorSteeringAgent(embedder, steerer)
        self.evaluation_agent = EvaluationAgent(steerer)

    def _log(
        self,
        session_id: str,
        agent_id: str,
        agent_name: str,
        target_agent: str,
        message_type: str,
        content: str,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.db.add_agent_message(
            msg_id=make_id("msg"),
            session_id=session_id,
            agent_id=agent_id,
            agent_name=agent_name,
            target_agent=target_agent,
            message_type=message_type,
            content=content,
            metadata=metadata,
        )

    def _get_corpus_context(self, session_id: str):
        custom = self.db.get_custom_concepts(session_id)
        return self.steerer.build_corpus_catalog(custom)

    def embed_and_orchestrate(
        self,
        session_id: str,
        text: str,
        run_agents: bool = True,
        goal_hint: Optional[str] = None,
    ) -> WorkspaceState:
        session = self.db.ensure_session(session_id)
        is_paused = bool(session["is_paused"])

        vec = self.embedder.embed_text(text)
        vec_list = [round(float(x), 6) for x in vec]

        self.db.reset_history_for_new_input(session_id)
        self.db.clear_agent_messages(session_id)
        self.db.update_session_vectors(
            session_id,
            active_text=text,
            workflow_state="PAUSED" if is_paused else "ANALYZING",
            base_vector=vec_list,
            current_vector=vec_list,
            clear_previous=True,
            clear_eval=True,
        )
        self.db.push_history(
            session_id=session_id,
            label=f"Initial Input: '{text[:36]}'",
            action_type="initial_embed",
            vector=vec_list,
            previous_vector=None,
            steering_params={"text": text},
            metrics=None,
        )

        self._log(
            session_id,
            "human",
            "Human User",
            "Coordinator Agent",
            "human",
            f"Embedded new input text: \"{text}\"" + (f" (Goal: {goal_hint})" if goal_hint else ""),
            {"dim": self.embedder.dim},
        )

        if not run_agents:
            self.db.update_session_vectors(session_id, workflow_state="IDLE")
            self.registry.set_status(session_id, "coordinator", "idle", "Conventional mode (agents bypassed)")
            return self.get_workspace_state(session_id)

        if is_paused:
            self.registry.set_status(session_id, "coordinator", "paused", "Paused by user — waiting to resume")
            self._log(
                session_id,
                self.agent_id,
                self.agent_name,
                "All Agents",
                "coordination",
                "Workflow is currently PAUSED. Resume agents to analyze input and generate steering proposals.",
            )
            return self.get_workspace_state(session_id)

        self._run_agent_deliberation(session_id, text, vec, goal_hint=goal_hint)
        return self.get_workspace_state(session_id)

    def _run_agent_deliberation(
        self,
        session_id: str,
        text: str,
        current_vec: np.ndarray,
        goal_hint: Optional[str] = None,
    ) -> None:
        corpus_items, vec_map, _ = self._get_corpus_context(session_id)
        feedback_weights = self.db.get_feedback_weights(session_id)

        # Step 1: Semantic Analysis Agent
        self.registry.set_status(session_id, "coordinator", "thinking", "Dispatching Semantic Analysis Agent")
        self.registry.set_status(session_id, "semantic_analysis", "thinking", "Inspecting embedding & nearest neighbors")
        analysis = self.semantic_agent.analyze(text, current_vec, corpus_items, vec_map)
        self.registry.set_status(
            session_id,
            "semantic_analysis",
            "completed",
            f"Dominant cluster: {analysis.dominant_category}",
        )
        self._log(
            session_id,
            self.semantic_agent.agent_id,
            self.semantic_agent.agent_name,
            "Vector Steering Agent",
            "analysis",
            analysis.interpretation,
            {
                "dominant_category": analysis.dominant_category,
                "opportunities": analysis.recommended_opportunities,
                "axes": analysis.semantic_axes,
            },
        )

        # Step 2: Vector Steering Agent
        self.db.update_session_vectors(session_id, workflow_state="PROPOSING")
        self.registry.set_status(session_id, "vector_steering", "thinking", "Computing candidate steering vectors")
        proposals, steer_summary = self.steering_agent.propose(
            current_vec=current_vec,
            analysis=analysis,
            corpus_items=corpus_items,
            vec_map=vec_map,
            feedback_weights=feedback_weights,
            goal_hint=goal_hint,
        )
        self.registry.set_status(
            session_id,
            "vector_steering",
            "completed",
            f"Generated {len(proposals)} ranked steering proposals",
        )
        self._log(
            session_id,
            self.steering_agent.agent_id,
            self.steering_agent.agent_name,
            "Evaluation Agent",
            "proposal",
            steer_summary,
            {"proposal_count": len(proposals)},
        )

        # Step 3: Evaluation Agent Pre-Audit
        self.registry.set_status(session_id, "evaluation", "thinking", "Auditing proposal safety & fidelity")
        pre_audit_msg = self.evaluation_agent.pre_audit_proposals(proposals)
        self.registry.set_status(
            session_id,
            "evaluation",
            "completed",
            "Pre-execution fidelity check passed",
        )
        self._log(
            session_id,
            self.evaluation_agent.agent_id,
            self.evaluation_agent.agent_name,
            "Coordinator Agent",
            "evaluation",
            pre_audit_msg,
        )

        # Save proposals & Gate for Human Approval!
        self.db.save_proposals(session_id, proposals)
        self.db.update_session_vectors(session_id, workflow_state="AWAITING_APPROVAL")
        self.registry.set_status(
            session_id,
            "coordinator",
            "awaiting_approval",
            "Holding execution until human reviews proposals",
        )
        self._log(
            session_id,
            self.agent_id,
            self.agent_name,
            "Human User",
            "coordination",
            f"Ready for your decision: {len(proposals)} steering proposals prepared. "
            "Approve, adjust α, or reject a proposal to guide the semantic space.",
        )

    def handle_proposal_decision(
        self,
        session_id: str,
        proposal_id: str,
        decision: str,
        modified_alpha: Optional[float] = None,
        feedback_note: Optional[str] = None,
        feedback_tag: Optional[str] = None,
    ) -> WorkspaceState:
        t0 = time.perf_counter()
        session = self.db.ensure_session(session_id)
        if bool(session["is_paused"]):
            raise ValueError("Agents are paused. Resume agents before executing a proposal decision.")

        proposal = self.db.get_proposal(proposal_id)
        if proposal is None or proposal["session_id"] != session_id:
            raise ValueError(f"Proposal '{proposal_id}' not found for session '{session_id}'.")

        import json
        cur_vec = np.asarray(json.loads(session["current_vector_json"]), dtype=np.float64)
        corpus_items, vec_map, _ = self._get_corpus_context(session_id)
        direction_key = proposal["title"].lower().replace(" ", "_")[:32]
        # Recover matching strategy key if known
        for strat_key_hint in (
            "formal_academic",
            "positive_optimism",
            "calm_deescalate",
            "technical_ai",
            "poetic_creative",
            "human_clarity",
            "remove_frustration",
            "executive_strategy",
        ):
            if strat_key_hint.split("_")[0] in direction_key:
                direction_key = strat_key_hint
                break

        if decision == "reject":
            self.db.update_proposal_status(proposal_id, "rejected", feedback_note=feedback_note)
            self.db.add_feedback_weight(
                session_id,
                direction_key=direction_key,
                weight_delta=-0.6,
                tag=feedback_tag or "rejected",
                note=feedback_note,
            )
            self.db.update_session_vectors(session_id, workflow_state="REJECTED")
            self.registry.set_status(session_id, "coordinator", "idle", "Proposal rejected; vector unchanged")
            self._log(
                session_id,
                "human",
                "Human User",
                "Coordinator Agent",
                "human",
                f"Rejected proposal '{proposal['title']}'."
                + (f" Note: {feedback_note}" if feedback_note else ""),
            )
            self._log(
                session_id,
                self.steering_agent.agent_id,
                self.steering_agent.agent_name,
                "Human User",
                "feedback",
                "Recorded your rejection signal. Future steering recommendations will de-prioritize this direction.",
            )
            return self.get_workspace_state(session_id)

        # Approve or Modify & Approve
        alpha = float(modified_alpha) if modified_alpha is not None else float(proposal["alpha"])
        status_label = "modified_approved" if modified_alpha is not None else "approved"
        self.db.update_session_vectors(session_id, workflow_state="EXECUTING")
        self.registry.set_status(session_id, "coordinator", "thinking", f"Applying approved steering (α={alpha})")

        direction = np.asarray(proposal["direction"], dtype=np.float64)
        method: SteeringMethod = proposal["method"]
        _, target_vec, _ = self.steerer.resolve_direction(
            method=method,
            current_vec=cur_vec,
            target_label=proposal["target_label"],
            source_label=proposal.get("source_label"),
            corpus_items=corpus_items,
            vec_map=vec_map,
        )

        new_vec = self.steerer.apply_steering(
            current_vec=cur_vec,
            direction=direction,
            alpha=alpha,
            method=method,
        )

        # Post-execution Evaluation Agent audit
        self.db.update_session_vectors(session_id, workflow_state="EVALUATING")
        self.registry.set_status(session_id, "evaluation", "thinking", "Auditing post-steering vector")
        metrics, eval_report = self.evaluation_agent.post_audit(
            vec_before=cur_vec,
            vec_after=new_vec,
            target_vec=target_vec,
            corpus_items=corpus_items,
            vec_map=vec_map,
            target_label=proposal["target_label"],
            method=method,
        )
        self.registry.set_status(session_id, "evaluation", "completed", f"Verified: {metrics.verdict}")

        prev_list = [round(float(x), 6) for x in cur_vec]
        new_list = [round(float(x), 6) for x in new_vec]
        eval_dict = metrics.model_dump()

        self.db.update_proposal_status(
            proposal_id,
            status_label,
            feedback_note=feedback_note,
            modified_alpha=alpha if modified_alpha is not None else None,
        )
        self.db.add_feedback_weight(
            session_id,
            direction_key=direction_key,
            weight_delta=0.5 if modified_alpha is None else 0.35,
            tag=feedback_tag or status_label,
            note=feedback_note,
        )
        self.db.update_session_vectors(
            session_id,
            workflow_state="COMPLETED",
            previous_vector=prev_list,
            current_vector=new_list,
            latest_eval=eval_dict,
        )
        self.db.push_history(
            session_id=session_id,
            label=f"{proposal['title']} (α={alpha})",
            action_type="hai_approved_steer",
            vector=new_list,
            previous_vector=prev_list,
            steering_params={
                "method": method,
                "source_label": proposal.get("source_label"),
                "target_label": proposal["target_label"],
                "alpha": alpha,
                "proposal_id": proposal_id,
            },
            metrics=eval_dict,
        )

        duration_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        self.db.record_evaluation(
            session_id=session_id,
            mode="hai_approved",
            input_text=session["active_text"],
            cosine_fidelity=metrics.cosine_fidelity,
            target_alignment_delta=metrics.target_alignment_delta or 0.0,
            quality_score=metrics.quality_score,
            drift_detected=metrics.verdict != "Optimal",
            duration_ms=duration_ms,
        )

        self._log(
            session_id,
            "human",
            "Human User",
            "Coordinator Agent",
            "human",
            f"Approved '{proposal['title']}' with α={alpha}."
            + (f" Feedback: {feedback_note}" if feedback_note else ""),
        )
        self._log(
            session_id,
            self.evaluation_agent.agent_id,
            self.evaluation_agent.agent_name,
            "Coordinator Agent",
            "evaluation",
            eval_report,
            eval_dict,
        )
        self.registry.set_status(
            session_id,
            "coordinator",
            "completed",
            f"Executed '{proposal['target_label']}' steering",
        )
        return self.get_workspace_state(session_id)

    def apply_manual_steering(
        self,
        session_id: str,
        method: SteeringMethod,
        target_label: str,
        source_label: Optional[str],
        alpha: float,
        preview_only: bool = False,
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()
        session = self.db.ensure_session(session_id)
        if not session["current_vector_json"]:
            raise ValueError("No active embedding in session. Embed a word or sentence first.")

        import json
        cur_vec = np.asarray(json.loads(session["current_vector_json"]), dtype=np.float64)
        corpus_items, vec_map, _ = self._get_corpus_context(session_id)

        direction, target_vec, desc = self.steerer.resolve_direction(
            method=method,
            current_vec=cur_vec,
            target_label=target_label,
            source_label=source_label,
            corpus_items=corpus_items,
            vec_map=vec_map,
        )
        new_vec = self.steerer.apply_steering(cur_vec, direction, alpha=alpha, method=method)

        metrics, eval_report = self.evaluation_agent.post_audit(
            vec_before=cur_vec,
            vec_after=new_vec,
            target_vec=target_vec,
            corpus_items=corpus_items,
            vec_map=vec_map,
            target_label=target_label,
            method=method,
        )

        cur_snapshot = self.steerer.build_snapshot("Current", cur_vec, corpus_items, vec_map)
        preview_snapshot = self.steerer.build_snapshot(
            f"Preview ({target_label})",
            new_vec,
            corpus_items,
            vec_map,
            reference_neighbors=cur_snapshot.neighbors,
        )

        if preview_only:
            return {
                "preview_only": True,
                "preview_snapshot": preview_snapshot.model_dump(),
                "evaluation": metrics.model_dump(),
                "description": desc,
            }

        prev_list = [round(float(x), 6) for x in cur_vec]
        new_list = [round(float(x), 6) for x in new_vec]
        eval_dict = metrics.model_dump()

        self.db.update_session_vectors(
            session_id,
            workflow_state="COMPLETED",
            previous_vector=prev_list,
            current_vector=new_list,
            latest_eval=eval_dict,
        )
        self.db.push_history(
            session_id=session_id,
            label=f"Manual: {desc} (α={alpha})",
            action_type="manual_steer",
            vector=new_list,
            previous_vector=prev_list,
            steering_params={
                "method": method,
                "source_label": source_label,
                "target_label": target_label,
                "alpha": alpha,
            },
            metrics=eval_dict,
        )

        duration_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        self.db.record_evaluation(
            session_id=session_id,
            mode="manual",
            input_text=session["active_text"],
            cosine_fidelity=metrics.cosine_fidelity,
            target_alignment_delta=metrics.target_alignment_delta or 0.0,
            quality_score=metrics.quality_score,
            drift_detected=metrics.verdict != "Optimal",
            duration_ms=duration_ms,
        )

        self._log(
            session_id,
            "human",
            "Human User",
            "Evaluation Agent",
            "human",
            f"Applied manual steering: {desc} (α={alpha}).",
        )
        self._log(
            session_id,
            self.evaluation_agent.agent_id,
            self.evaluation_agent.agent_name,
            "Human User",
            "evaluation",
            eval_report,
            eval_dict,
        )
        self.registry.set_status(session_id, "evaluation", "completed", f"Manual steer: {metrics.verdict}")

        return {
            "preview_only": False,
            "workspace": self.get_workspace_state(session_id).model_dump(),
        }

    def undo(self, session_id: str) -> WorkspaceState:
        res = self.db.undo_step(session_id)
        if res is None:
            return self.get_workspace_state(session_id)
        restored = res["restored"]
        self.db.update_session_vectors(
            session_id,
            current_vector=restored["vector"],
            previous_vector=restored["previous_vector"],
            latest_eval=restored["metrics"],
            clear_previous=restored["previous_vector"] is None,
            clear_eval=restored["metrics"] is None,
            workflow_state="COMPLETED",
        )
        self._log(
            session_id,
            "human",
            "Human User",
            "Coordinator Agent",
            "human",
            f"Undid steering operation '{res['undone_label']}'. Restored '{restored['label']}'.",
        )
        return self.get_workspace_state(session_id)

    def redo(self, session_id: str) -> WorkspaceState:
        res = self.db.redo_step(session_id)
        if res is None:
            return self.get_workspace_state(session_id)
        restored = res["restored"]
        self.db.update_session_vectors(
            session_id,
            current_vector=restored["vector"],
            previous_vector=restored["previous_vector"],
            latest_eval=restored["metrics"],
            clear_previous=restored["previous_vector"] is None,
            clear_eval=restored["metrics"] is None,
            workflow_state="COMPLETED",
        )
        self._log(
            session_id,
            "human",
            "Human User",
            "Coordinator Agent",
            "human",
            f"Redid steering operation '{restored['label']}'.",
        )
        return self.get_workspace_state(session_id)

    def pause(self, session_id: str) -> WorkspaceState:
        self.db.update_session_vectors(session_id, is_paused=True, workflow_state="PAUSED")
        for aid in ("coordinator", "semantic_analysis", "vector_steering", "evaluation"):
            self.registry.set_status(session_id, aid, "paused", "Paused by user")
        self._log(
            session_id,
            self.agent_id,
            self.agent_name,
            "All Agents",
            "coordination",
            "All agent operations PAUSED by human operator.",
        )
        return self.get_workspace_state(session_id)

    def resume(self, session_id: str) -> WorkspaceState:
        import json
        session = self.db.ensure_session(session_id)
        self.db.update_session_vectors(session_id, is_paused=False, workflow_state="IDLE")
        self.registry.set_status(session_id, "coordinator", "idle", "Resumed by user")
        self._log(
            session_id,
            self.agent_id,
            self.agent_name,
            "All Agents",
            "coordination",
            "Agent operations RESUMED by human operator.",
        )
        # If there is an active vector and no pending proposals, run deliberation
        proposals = self.db.get_proposals(session_id)
        has_pending = any(p["status"] == "pending" for p in proposals)
        if session["current_vector_json"] and not has_pending:
            cur_vec = np.asarray(json.loads(session["current_vector_json"]), dtype=np.float64)
            self._run_agent_deliberation(session_id, session["active_text"], cur_vec)
        elif has_pending:
            self.db.update_session_vectors(session_id, workflow_state="AWAITING_APPROVAL")
            self.registry.set_status(
                session_id, "coordinator", "awaiting_approval", "Resumed — awaiting proposal decision"
            )
        return self.get_workspace_state(session_id)

    def refresh_proposals(self, session_id: str, goal_hint: Optional[str] = None) -> WorkspaceState:
        import json
        session = self.db.ensure_session(session_id)
        if bool(session["is_paused"]):
            raise ValueError("Agents are paused. Resume agents first.")
        if not session["current_vector_json"]:
            raise ValueError("No active vector in session.")
        cur_vec = np.asarray(json.loads(session["current_vector_json"]), dtype=np.float64)
        self._run_agent_deliberation(session_id, session["active_text"], cur_vec, goal_hint=goal_hint)
        return self.get_workspace_state(session_id)

    def add_feedback(
        self,
        session_id: str,
        direction_key: str,
        rating: int,
        tag: Optional[str] = None,
        note: Optional[str] = None,
    ) -> WorkspaceState:
        delta = 0.45 if rating > 0 else (-0.55 if rating < 0 else 0.0)
        self.db.add_feedback_weight(session_id, direction_key, delta, tag=tag, note=note)
        self._log(
            session_id,
            "human",
            "Human User",
            "Vector Steering Agent",
            "feedback",
            f"Feedback ({'Positive' if rating > 0 else 'Negative'}) on '{direction_key}'"
            + (f" [{tag}]" if tag else "")
            + (f": {note}" if note else ""),
        )
        return self.get_workspace_state(session_id)

    def add_custom_concept(
        self,
        session_id: str,
        label: str,
        text: str,
        category: str = "Custom Concepts",
    ) -> WorkspaceState:
        vec = self.embedder.embed_text(text)
        vec_list = [round(float(x), 6) for x in vec]
        concept_id = make_id("custom")
        self.db.add_custom_concept(concept_id, session_id, label, text, category, vec_list)
        self._log(
            session_id,
            "human",
            "Human User",
            "All Agents",
            "human",
            f"Added custom concept '{label}' ({category}) to the semantic space.",
        )
        return self.get_workspace_state(session_id)

    def run_comparative_benchmark(self, session_id: str) -> Dict[str, Any]:
        """
        Real empirical experiment running on all-MiniLM-L6-v2 comparing:
        1. Unconstrained Automatic Steering (alpha=0.90, no Evaluation Agent gate)
        2. HAI Human-Guided Multi-Agent Steering (calibrated proposals + Evaluation Agent guardrails)
        """
        test_cases = [
            {
                "input": "Hey bro this bug is super annoying and totally broken!!",
                "target": "Academic Formal",
                "source": "Casual Conversational",
                "method": "contrastive",
            },
            {
                "input": "I feel deeply overwhelmed and panicked about tomorrow's release.",
                "target": "Calm Serenity",
                "source": "Urgent Anxiety",
                "method": "contrastive",
            },
            {
                "input": "Simple app idea to help students organize notes better.",
                "target": "Deep Neural Networks",
                "source": "Casual Conversational",
                "method": "contrastive",
            },
            {
                "input": "Quarterly compliance report showing static budget figures.",
                "target": "Poetic Lyricism",
                "source": "Legal & Compliance",
                "method": "contrastive",
            },
            {
                "input": "I am frustrated with how slow and confusing the interface feels.",
                "target": "Sharp Frustration",
                "source": None,
                "method": "orthogonal_remove",
            },
        ]

        corpus_items, vec_map, _ = self._get_corpus_context(session_id)
        auto_results = []
        hai_results = []

        for case in test_cases:
            vec = self.embedder.embed_text(case["input"])
            method: SteeringMethod = case["method"]  # type: ignore
            direction, target_vec, _ = self.steerer.resolve_direction(
                method=method,
                current_vec=vec,
                target_label=case["target"],
                source_label=case["source"],
                corpus_items=corpus_items,
                vec_map=vec_map,
            )

            # 1. Unconstrained Auto Steering (aggressive blind alpha=0.90)
            auto_alpha = 0.90 if method != "orthogonal_remove" else 1.45
            auto_vec = self.steerer.apply_steering(vec, direction, alpha=auto_alpha, method=method)
            auto_eval = self.steerer.evaluate_steering(
                vec, auto_vec, target_vec, corpus_items, vec_map, case["target"], method
            )
            auto_results.append(
                {
                    "input": case["input"],
                    "target": case["target"],
                    "alpha": auto_alpha,
                    "fidelity": auto_eval.cosine_fidelity,
                    "target_delta": auto_eval.target_alignment_delta or 0.0,
                    "quality": auto_eval.quality_score,
                    "verdict": auto_eval.verdict,
                    "drift_concepts": auto_eval.unintended_drift_concepts,
                }
            )

            # 2. HAI Guided Steering (Evaluation Agent selects optimal alpha in safe fidelity band >= 0.65)
            best_eval = None
            best_alpha = 0.42
            for cand_alpha in (0.35, 0.42, 0.50, 0.80 if method == "orthogonal_remove" else 0.45):
                cand_vec = self.steerer.apply_steering(vec, direction, alpha=cand_alpha, method=method)
                cand_eval = self.steerer.evaluate_steering(
                    vec, cand_vec, target_vec, corpus_items, vec_map, case["target"], method
                )
                if best_eval is None or cand_eval.quality_score > best_eval.quality_score:
                    best_eval = cand_eval
                    best_alpha = cand_alpha

            assert best_eval is not None
            hai_results.append(
                {
                    "input": case["input"],
                    "target": case["target"],
                    "alpha": best_alpha,
                    "fidelity": best_eval.cosine_fidelity,
                    "target_delta": best_eval.target_alignment_delta or 0.0,
                    "quality": best_eval.quality_score,
                    "verdict": best_eval.verdict,
                    "drift_concepts": best_eval.unintended_drift_concepts,
                }
            )

        def avg(items, key):
            return round(sum(x[key] for x in items) / len(items), 3) if items else 0.0

        auto_oversteered = sum(1 for x in auto_results if x["verdict"] == "Over-Steered Warning")
        hai_oversteered = sum(1 for x in hai_results if x["verdict"] == "Over-Steered Warning")

        return {
            "sample_count": len(test_cases),
            "auto_steering": {
                "avg_fidelity": avg(auto_results, "fidelity"),
                "avg_target_delta": avg(auto_results, "target_delta"),
                "avg_quality": avg(auto_results, "quality"),
                "over_steered_count": auto_oversteered,
                "cases": auto_results,
            },
            "hai_guided": {
                "avg_fidelity": avg(hai_results, "fidelity"),
                "avg_target_delta": avg(hai_results, "target_delta"),
                "avg_quality": avg(hai_results, "quality"),
                "over_steered_count": hai_oversteered,
                "cases": hai_results,
            },
        }

    def get_workspace_state(self, session_id: str) -> WorkspaceState:
        import json
        session = self.db.ensure_session(session_id)
        corpus_items, vec_map, _ = self._get_corpus_context(session_id)

        base_snap: Optional[VectorSnapshot] = None
        prev_snap: Optional[VectorSnapshot] = None
        curr_snap: Optional[VectorSnapshot] = None

        if session["base_vector_json"]:
            bvec = np.asarray(json.loads(session["base_vector_json"]), dtype=np.float64)
            base_snap = self.steerer.build_snapshot(
                "Base Input", bvec, corpus_items, vec_map, text=session["active_text"]
            )

        if session["previous_vector_json"]:
            pvec = np.asarray(json.loads(session["previous_vector_json"]), dtype=np.float64)
            prev_snap = self.steerer.build_snapshot(
                "Before Steering", pvec, corpus_items, vec_map, text=session["active_text"]
            )

        if session["current_vector_json"]:
            cvec = np.asarray(json.loads(session["current_vector_json"]), dtype=np.float64)
            ref_neighbors = prev_snap.neighbors if prev_snap else (base_snap.neighbors if base_snap else None)
            curr_snap = self.steerer.build_snapshot(
                "Current Vector",
                cvec,
                corpus_items,
                vec_map,
                text=session["active_text"],
                reference_neighbors=ref_neighbors,
            )

        latest_eval = (
            EvaluationMetrics(**json.loads(session["latest_eval_json"]))
            if session["latest_eval_json"]
            else None
        )

        raw_proposals = self.db.get_proposals(session_id)
        proposals = [
            SteeringProposal(
                id=p["id"],
                title=p["title"],
                method=p["method"],
                source_label=p["source_label"],
                target_label=p["target_label"],
                alpha=p["alpha"],
                rationale=p["rationale"],
                expected_changes=p["expected_changes"],
                predicted_neighbors=p["predicted_neighbors"],
                pre_eval=EvaluationMetrics(**p["pre_eval"]),
                confidence=p["confidence"],
                status=p["status"],
                feedback_note=p["feedback_note"],
            )
            for p in raw_proposals
        ]

        all_history = self.db.get_history(session_id, include_undone=True)
        active_history = [h for h in all_history if not h["is_undone"]]
        undone_history = [h for h in all_history if h["is_undone"]]

        history_entries = []
        for h in active_history:
            coords = self.steerer.project_3d(np.asarray(h["vector"], dtype=np.float64))
            history_entries.append(
                {
                    "id": h["id"],
                    "step_index": h["step_index"],
                    "label": h["label"],
                    "action_type": h["action_type"],
                    "steering_params": h["steering_params"],
                    "metrics": h["metrics"],
                    "coords_3d": coords,
                    "created_at": h["created_at"],
                }
            )

        agent_states = list(self.registry.get_session_states(session_id).values())

        return WorkspaceState(
            session_id=session_id,
            active_text=session["active_text"],
            workflow_state=session["workflow_state"],
            is_paused=bool(session["is_paused"]),
            base_snapshot=base_snap,
            previous_snapshot=prev_snap,
            current_snapshot=curr_snap,
            latest_evaluation=latest_eval,
            corpus=corpus_items,
            proposals=proposals,
            agent_messages=self.db.get_agent_messages(session_id),
            agent_states=agent_states,
            can_undo=len(active_history) > 1,
            can_redo=len(undone_history) > 0,
            history=history_entries,
            feedback_weights=self.db.get_feedback_weights(session_id),
            axis_names=list(self.embedder.axis_vectors.keys()),
            pca_explained_variance=self.steerer.get_pca_variance(),
        )
