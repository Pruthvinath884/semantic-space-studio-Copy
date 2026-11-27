from __future__ import annotations

from typing import Dict, List, Optional
import numpy as np

from ..models import ConceptItem, EvaluationMetrics, SteeringMethod
from ..steering_engine import SteeringEngine


class EvaluationAgent:
    """Agent 3: Audits proposed and applied vector operations for fidelity preservation and drift."""

    agent_id = "evaluation"
    agent_name = "Evaluation Agent"

    def __init__(self, steerer: SteeringEngine) -> None:
        self.steerer = steerer

    def pre_audit_proposals(self, proposals: List[Dict]) -> str:
        if not proposals:
            return "No proposals to audit."

        warnings = 0
        lines = []
        for idx, p in enumerate(proposals, start=1):
            ev = p["pre_eval"]
            verdict = ev["verdict"]
            if verdict == "Over-Steered Warning":
                warnings += 1
            lines.append(
                f"#{idx} '{p['title']}': fidelity={ev['cosine_fidelity']:.3f}, "
                f"quality={ev['quality_score']}/100 ({verdict})"
            )

        status_text = (
            f"Pre-execution audit complete across {len(proposals)} proposals "
            f"({warnings} over-steering warnings): " + " | ".join(lines)
        )
        return status_text

    def post_audit(
        self,
        vec_before: np.ndarray,
        vec_after: np.ndarray,
        target_vec: Optional[np.ndarray],
        corpus_items: List[ConceptItem],
        vec_map: Dict[str, np.ndarray],
        target_label: str,
        method: SteeringMethod,
    ) -> tuple[EvaluationMetrics, str]:
        metrics = self.steerer.evaluate_steering(
            vec_before=vec_before,
            vec_after=vec_after,
            target_vec=target_vec,
            corpus_items=corpus_items,
            vec_map=vec_map,
            target_label=target_label,
            method=method,
        )

        drift_note = (
            f" Unintended drift noticed near: {', '.join(metrics.unintended_drift_concepts)}."
            if metrics.unintended_drift_concepts
            else " No unintended semantic cluster drift detected."
        )
        report = (
            f"Post-steering verification [{metrics.verdict}]: "
            f"Cosine fidelity={metrics.cosine_fidelity:.3f}, "
            f"Vector shift ‖Δv‖={metrics.vector_shift_norm:.3f}, "
            f"Top-6 neighbor retention={metrics.neighbor_retention_jaccard:.2f}, "
            f"Quality={metrics.quality_score}/100.{drift_note}"
        )
        return metrics, report
