from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List
import numpy as np

from ..embedding_engine import EmbeddingEngine
from ..models import ConceptItem, NeighborMatch
from ..steering_engine import SteeringEngine


@dataclass
class SemanticAnalysisResult:
    dominant_category: str
    top_neighbors: List[NeighborMatch]
    semantic_axes: Dict[str, float]
    strongest_axes: List[str]
    interpretation: str
    recommended_opportunities: List[str]


class SemanticAnalysisAgent:
    """Agent 1: Analyzes input embeddings, nearest semantic clusters, and interpretable axes."""

    agent_id = "semantic_analysis"
    agent_name = "Semantic Analysis Agent"

    def __init__(self, embedder: EmbeddingEngine, steerer: SteeringEngine) -> None:
        self.embedder = embedder
        self.steerer = steerer

    def analyze(
        self,
        text: str,
        vector: np.ndarray,
        corpus_items: List[ConceptItem],
        vec_map: Dict[str, np.ndarray],
    ) -> SemanticAnalysisResult:
        neighbors = self.steerer.find_nearest_neighbors(vector, corpus_items, vec_map, top_k=5)
        axes = self.embedder.get_semantic_axes(vector)

        # Determine dominant cluster across top-5 weighted by similarity
        cat_scores: Dict[str, float] = {}
        for m in neighbors:
            cat_scores[m.category] = cat_scores.get(m.category, 0.0) + max(0.0, m.similarity)
        dominant_category = max(cat_scores.items(), key=lambda x: x[1])[0] if cat_scores else "General"

        # Rank semantic axes by absolute projection magnitude
        sorted_axes = sorted(axes.items(), key=lambda kv: abs(kv[1]), reverse=True)
        strongest = []
        for axis_name, val in sorted_axes[:3]:
            polarity = "high" if val >= 0 else "low"
            strongest.append(f"{axis_name} ({polarity}: {val:+.2f})")

        top1 = neighbors[0] if neighbors else None
        top2 = neighbors[1] if len(neighbors) > 1 else None

        opportunities: List[str] = []
        if axes.get("Formality", 0.0) < 0.05:
            opportunities.append("Low formality detected — candidate for Academic or Executive elevation.")
        if axes.get("Positivity", 0.0) < 0.05:
            opportunities.append("Negative/tense valence — candidate for Optimistic or Calm Sentiment shift.")
        if axes.get("Urgency", 0.0) > 0.10:
            opportunities.append("Elevated urgency — candidate for De-escalation / Serenity steering.")
        if axes.get("Technicality", 0.0) < 0.08:
            opportunities.append("Non-technical phrasing — candidate for Technical / AI Precision steering.")
        if not opportunities:
            opportunities.append("Balanced embedding profile — explore creative reframing or cross-domain shifts.")

        if top1 and top2:
            interpretation = (
                f"Input '{text[:70]}' anchors primarily in '{dominant_category}'. "
                f"Closest semantic neighbors are '{top1.label}' (cos={top1.similarity:.3f}) "
                f"and '{top2.label}' (cos={top2.similarity:.3f}). "
                f"Dominant semantic axes: {', '.join(strongest)}."
            )
        else:
            interpretation = f"Embedded input across {len(axes)} semantic axes."

        return SemanticAnalysisResult(
            dominant_category=dominant_category,
            top_neighbors=neighbors,
            semantic_axes=axes,
            strongest_axes=strongest,
            interpretation=interpretation,
            recommended_opportunities=opportunities,
        )
