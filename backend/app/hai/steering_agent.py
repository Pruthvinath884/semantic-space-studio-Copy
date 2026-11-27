from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import numpy as np

from ..embedding_engine import EmbeddingEngine
from ..models import ConceptItem, SteeringMethod
from ..steering_engine import SteeringEngine
from .base import make_id
from .semantic_agent import SemanticAnalysisResult


@dataclass
class CandidateStrategy:
    key: str
    title: str
    method: SteeringMethod
    source_label: Optional[str]
    target_label: str
    base_alpha: float
    reason_template: str


DEFAULT_STRATEGIES: List[CandidateStrategy] = [
    CandidateStrategy(
        key="formal_academic",
        title="Elevate to Formal Academic Register",
        method="contrastive",
        source_label="Casual Conversational",
        target_label="Academic Formal",
        base_alpha=0.45,
        reason_template="Shifts linguistic register along the Casual → Academic axis while keeping core topic intact.",
    ),
    CandidateStrategy(
        key="positive_optimism",
        title="Steer Toward Positive Optimism",
        method="contrastive",
        source_label="Deep Sorrow",
        target_label="Pure Joy & Optimism",
        base_alpha=0.42,
        reason_template="Amplifies positive emotional valence along the Sorrow → Joy contrastive vector.",
    ),
    CandidateStrategy(
        key="calm_deescalate",
        title="De-escalate Urgency to Calm Serenity",
        method="contrastive",
        source_label="Urgent Anxiety",
        target_label="Calm Serenity",
        base_alpha=0.45,
        reason_template="Reduces panic/stress dimensions by steering along Urgent Anxiety → Calm Serenity.",
    ),
    CandidateStrategy(
        key="technical_ai",
        title="Inject Technical AI Precision",
        method="contrastive",
        source_label="Casual Conversational",
        target_label="Deep Neural Networks",
        base_alpha=0.42,
        reason_template="Moves concept closer to formal machine learning and algorithmic representation space.",
    ),
    CandidateStrategy(
        key="poetic_creative",
        title="Reframe with Poetic Imagination",
        method="contrastive",
        source_label="Legal & Compliance",
        target_label="Poetic Lyricism",
        base_alpha=0.44,
        reason_template="Adds expressive imagery and metaphor along the Compliance → Poetic axis.",
    ),
    CandidateStrategy(
        key="human_clarity",
        title="Human-Centered Empathy & Clarity",
        method="attract",
        source_label=None,
        target_label="Human-Centered UX",
        base_alpha=0.40,
        reason_template="Attracts representation toward intuitive, human-centered clarity and agency.",
    ),
    CandidateStrategy(
        key="remove_frustration",
        title="Orthogonally Neutralize Frustration",
        method="orthogonal_remove",
        source_label=None,
        target_label="Sharp Frustration",
        base_alpha=0.85,
        reason_template="Projects out the frustration subspace orthogonally so neutral semantics remain clean.",
    ),
    CandidateStrategy(
        key="executive_strategy",
        title="Align with Executive Strategy",
        method="contrastive",
        source_label="Casual Conversational",
        target_label="Executive Strategy",
        base_alpha=0.43,
        reason_template="Steers tone toward concise, goal-oriented strategic communication.",
    ),
]


class VectorSteeringAgent:
    """Agent 2: Proposes mathematically grounded steering directions and adapts to user feedback."""

    agent_id = "vector_steering"
    agent_name = "Vector Steering Agent"

    def __init__(self, embedder: EmbeddingEngine, steerer: SteeringEngine) -> None:
        self.embedder = embedder
        self.steerer = steerer

    def propose(
        self,
        current_vec: np.ndarray,
        analysis: SemanticAnalysisResult,
        corpus_items: List[ConceptItem],
        vec_map: Dict[str, np.ndarray],
        feedback_weights: Dict[str, float],
        goal_hint: Optional[str] = None,
    ) -> Tuple[List[Dict], str]:
        """Generate top 3 ranked steering proposals with exact direction vectors and predicted shifts."""
        strategies = list(DEFAULT_STRATEGIES)

        # If user specified an explicit steering goal hint, synthesize a custom strategy first
        if goal_hint and goal_hint.strip():
            hint = goal_hint.strip()
            strategies.insert(
                0,
                CandidateStrategy(
                    key=f"goal_{hint.lower()[:24]}",
                    title=f"User Goal Steering: '{hint[:36]}'",
                    method="attract",
                    source_label=None,
                    target_label=hint,
                    base_alpha=0.46,
                    reason_template=f"Directly aligns embedding with your requested semantic goal '{hint}'.",
                ),
            )

        scored_candidates: List[Tuple[float, Dict]] = []
        current_neighbors = analysis.top_neighbors

        for strat in strategies:
            direction, target_vec, desc = self.steerer.resolve_direction(
                method=strat.method,
                current_vec=current_vec,
                target_label=strat.target_label,
                source_label=strat.source_label,
                corpus_items=corpus_items,
                vec_map=vec_map,
            )
            if float(np.linalg.norm(direction)) < 1e-8:
                continue

            # Check if already very close to target (unless orthogonal_remove or explicit goal)
            if target_vec is not None and strat.method != "orthogonal_remove" and not strat.key.startswith("goal_"):
                cur_align = float(np.dot(self.embedder.normalize(current_vec), self.embedder.normalize(target_vec)))
                if cur_align > 0.72:
                    continue

            # Adapt alpha slightly based on past feedback on this direction
            fb_score = feedback_weights.get(strat.key, 0.0)
            alpha = strat.base_alpha
            if fb_score < -0.5:
                alpha = round(max(0.22, alpha * 0.75), 2)

            # Dry-run the steering operation to compute real predicted outcomes!
            steered_vec = self.steerer.apply_steering(
                current_vec=current_vec,
                direction=direction,
                alpha=alpha,
                method=strat.method,
            )
            pre_eval = self.steerer.evaluate_steering(
                vec_before=current_vec,
                vec_after=steered_vec,
                target_vec=target_vec,
                corpus_items=corpus_items,
                vec_map=vec_map,
                target_label=strat.target_label,
                method=strat.method,
            )
            predicted_neighbors = self.steerer.find_nearest_neighbors(
                steered_vec,
                corpus_items,
                vec_map,
                top_k=5,
                reference_neighbors=current_neighbors,
            )

            # Compute expected semantic axis changes
            axes_before = analysis.semantic_axes
            axes_after = self.embedder.get_semantic_axes(steered_vec)
            axis_deltas = sorted(
                ((k, round(axes_after[k] - axes_before.get(k, 0.0), 3)) for k in axes_after),
                key=lambda kv: abs(kv[1]),
                reverse=True,
            )
            expected_changes = [
                f"{k}: {axes_before.get(k, 0.0):+.2f} → {axes_after[k]:+.2f} ({d:+.2f})"
                for k, d in axis_deltas[:3]
            ]
            if pre_eval.target_alignment_delta is not None:
                expected_changes.append(
                    f"Alignment to '{strat.target_label}': {pre_eval.target_alignment_before:+.2f} → {pre_eval.target_alignment_after:+.2f}"
                )

            # Scoring heuristic grounded in semantic need + evaluation quality + human feedback
            need_bonus = 0.0
            if strat.key == "formal_academic" and axes_before.get("Formality", 0.0) < 0.05:
                need_bonus += 18.0
            if strat.key == "positive_optimism" and axes_before.get("Positivity", 0.0) < 0.05:
                need_bonus += 18.0
            if strat.key == "calm_deescalate" and axes_before.get("Urgency", 0.0) > 0.05:
                need_bonus += 16.0
            if strat.key == "remove_frustration" and axes_before.get("Positivity", 0.0) < -0.02:
                need_bonus += 15.0
            if strat.key.startswith("goal_"):
                need_bonus += 40.0

            rank_score = pre_eval.quality_score + need_bonus + (fb_score * 22.0)
            confidence = round(max(0.35, min(0.98, rank_score / 115.0)), 2)

            fb_note = ""
            if fb_score > 0.2:
                fb_note = " (Boosted from your prior positive feedback)"
            elif fb_score < -0.2:
                fb_note = " (Down-ranked/softened from prior feedback)"

            proposal_dict = {
                "id": make_id("prop"),
                "direction_key": strat.key,
                "title": strat.title,
                "method": strat.method,
                "source_label": strat.source_label,
                "target_label": strat.target_label,
                "alpha": alpha,
                "direction": [round(float(x), 6) for x in direction],
                "rationale": f"{strat.reason_template} {desc} with α={alpha}.{fb_note}",
                "expected_changes": expected_changes,
                "predicted_neighbors": [m.model_dump() for m in predicted_neighbors],
                "pre_eval": pre_eval.model_dump(),
                "confidence": confidence,
                "status": "pending",
            }
            scored_candidates.append((rank_score, proposal_dict))

        scored_candidates.sort(key=lambda item: item[0], reverse=True)
        selected = [p for _, p in scored_candidates[:3]]

        summary_msg = (
            f"Computed {len(scored_candidates)} candidate steering trajectories using real vector math. "
            f"Top recommendation: '{selected[0]['title']}' (α={selected[0]['alpha']}, "
            f"predicted quality {selected[0]['pre_eval']['quality_score']}/100, "
            f"fidelity {selected[0]['pre_eval']['cosine_fidelity']:.3f})."
            if selected
            else "No valid steering proposals could be constructed for this vector."
        )
        return selected, summary_msg
