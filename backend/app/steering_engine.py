from __future__ import annotations

from typing import Dict, List, Optional, Tuple
import numpy as np
from sklearn.decomposition import PCA

from .embedding_engine import EmbeddingEngine
from .models import (
    ConceptItem,
    EvaluationMetrics,
    NeighborMatch,
    SteeringMethod,
    VectorSnapshot,
)


class SteeringEngine:
    """Real vector arithmetic, PCA 3D projection, nearest-neighbor analysis, and quality evaluation."""

    def __init__(self, embedder: EmbeddingEngine) -> None:
        self.embedder = embedder
        self._pca: Optional[PCA] = None
        self._pca_variance: List[float] = [0.0, 0.0, 0.0]
        self._fit_baseline_pca()

    def _fit_baseline_pca(self) -> None:
        """Fit a stable 3D PCA basis on the curated anchor corpus so points stay visually anchored during steering."""
        matrix = np.stack(
            [self.embedder.base_vectors[item["id"]] for item in self.embedder.base_corpus_items],
            axis=0,
        )
        pca = PCA(n_components=3, random_state=42)
        pca.fit(matrix)
        # Deterministic sign stabilization so axes never flip across restarts
        for i in range(pca.components_.shape[0]):
            max_idx = int(np.argmax(np.abs(pca.components_[i])))
            if pca.components_[i, max_idx] < 0:
                pca.components_[i] *= -1.0
        self._pca = pca
        self._pca_variance = [round(float(v), 4) for v in pca.explained_variance_ratio_]

    def project_3d(self, vec: np.ndarray) -> List[float]:
        assert self._pca is not None
        coords = self._pca.transform(vec.reshape(1, -1))[0]
        return [round(float(c), 4) for c in coords]

    def project_batch_3d(self, vecs: np.ndarray) -> List[List[float]]:
        assert self._pca is not None
        coords = self._pca.transform(vecs)
        return [[round(float(c), 4) for c in row] for row in coords]

    def get_pca_variance(self) -> List[float]:
        return list(self._pca_variance)

    def build_corpus_catalog(
        self, custom_concepts: List[Dict]
    ) -> Tuple[List[ConceptItem], Dict[str, np.ndarray], Dict[str, Dict]]:
        items: List[ConceptItem] = []
        vec_map: Dict[str, np.ndarray] = {}
        meta_map: Dict[str, Dict] = {}

        all_raw = []
        for c in self.embedder.base_corpus_items:
            all_raw.append(
                {
                    "id": c["id"],
                    "label": c["label"],
                    "text": c["text"],
                    "category": c["category"],
                    "is_custom": False,
                    "vec": self.embedder.base_vectors[c["id"]],
                }
            )
        for c in custom_concepts:
            vec = self.embedder.normalize(np.asarray(c["vector"], dtype=np.float64))
            all_raw.append(
                {
                    "id": c["id"],
                    "label": c["label"],
                    "text": c["text"],
                    "category": c["category"],
                    "is_custom": True,
                    "vec": vec,
                }
            )

        matrix = np.stack([r["vec"] for r in all_raw], axis=0)
        coords_list = self.project_batch_3d(matrix)

        for raw, coords in zip(all_raw, coords_list):
            vec = raw["vec"]
            axes = self.embedder.get_semantic_axes(vec)
            item = ConceptItem(
                id=raw["id"],
                label=raw["label"],
                text=raw["text"],
                category=raw["category"],
                is_custom=raw["is_custom"],
                coords_3d=coords,
                semantic_axes=axes,
            )
            items.append(item)
            vec_map[raw["id"]] = vec
            vec_map[raw["label"]] = vec
            meta_map[raw["id"]] = raw

        return items, vec_map, meta_map

    def resolve_direction(
        self,
        method: SteeringMethod,
        current_vec: np.ndarray,
        target_label: str,
        source_label: Optional[str],
        corpus_items: List[ConceptItem],
        vec_map: Dict[str, np.ndarray],
    ) -> Tuple[np.ndarray, Optional[np.ndarray], str]:
        """Compute normalized steering direction vector and optional target vector."""
        target_vec = self._find_vector(target_label, corpus_items, vec_map)
        if target_vec is None:
            # Allow dynamic ad-hoc text target embedding!
            target_vec = self.embedder.embed_text(target_label)

        if method == "contrastive":
            if source_label:
                source_vec = self._find_vector(source_label, corpus_items, vec_map)
                if source_vec is None:
                    source_vec = self.embedder.embed_text(source_label)
                raw_dir = target_vec - source_vec
            else:
                raw_dir = target_vec - current_vec
            desc = f"Contrastive shift from '{source_label or 'current state'}' toward '{target_label}'"
        elif method == "attract":
            raw_dir = target_vec - current_vec
            desc = f"Direct attraction toward '{target_label}'"
        elif method == "orthogonal_remove":
            if source_label:
                source_vec = self._find_vector(source_label, corpus_items, vec_map)
                if source_vec is None:
                    source_vec = self.embedder.embed_text(source_label)
                raw_dir = target_vec - source_vec
            else:
                raw_dir = target_vec
            desc = f"Orthogonal projection removing '{target_label}' component"
        else:
            raw_dir = target_vec - current_vec
            desc = f"Steering toward '{target_label}'"

        norm = float(np.linalg.norm(raw_dir))
        if norm < 1e-10:
            return np.zeros_like(current_vec), target_vec, desc
        return raw_dir / norm, target_vec, desc

    @staticmethod
    def _find_vector(
        name_or_id: str,
        corpus_items: List[ConceptItem],
        vec_map: Dict[str, np.ndarray],
    ) -> Optional[np.ndarray]:
        if name_or_id in vec_map:
            return vec_map[name_or_id]
        lowered = name_or_id.strip().lower()
        for item in corpus_items:
            if item.id.lower() == lowered or item.label.lower() == lowered:
                return vec_map[item.id]
        # Check semantic axis names directly
        return None

    def apply_steering(
        self,
        current_vec: np.ndarray,
        direction: np.ndarray,
        alpha: float,
        method: SteeringMethod = "contrastive",
    ) -> np.ndarray:
        """Apply controlled vector modification and re-normalize onto the unit hypersphere."""
        cur = self.embedder.normalize(current_vec)
        d = self.embedder.normalize(direction)
        if float(np.linalg.norm(d)) < 1e-10:
            return cur

        if method == "orthogonal_remove":
            proj = float(np.dot(cur, d))
            steered = cur - alpha * proj * d
        else:
            steered = cur + alpha * d

        return self.embedder.normalize(steered)

    def find_nearest_neighbors(
        self,
        vec: np.ndarray,
        corpus_items: List[ConceptItem],
        vec_map: Dict[str, np.ndarray],
        top_k: int = 8,
        reference_neighbors: Optional[List[NeighborMatch]] = None,
    ) -> List[NeighborMatch]:
        normed = self.embedder.normalize(vec)
        scored = []
        for item in corpus_items:
            cvec = vec_map[item.id]
            sim = float(np.dot(normed, cvec))
            scored.append((sim, item))

        scored.sort(key=lambda x: x[0], reverse=True)

        ref_rank_map: Dict[str, Tuple[int, float]] = {}
        if reference_neighbors:
            for m in reference_neighbors:
                ref_rank_map[m.id] = (m.rank, m.similarity)

        # Also check full ranking in corpus when computing rank deltas
        full_rank_map = {item.id: idx + 1 for idx, (_, item) in enumerate(scored)}

        results: List[NeighborMatch] = []
        for idx, (sim, item) in enumerate(scored[:top_k]):
            rank = idx + 1
            rank_delta = None
            sim_delta = None
            if item.id in ref_rank_map:
                old_rank, old_sim = ref_rank_map[item.id]
                rank_delta = old_rank - rank
                sim_delta = round(sim - old_sim, 4)
            results.append(
                NeighborMatch(
                    id=item.id,
                    label=item.label,
                    text=item.text,
                    category=item.category,
                    similarity=round(sim, 4),
                    rank=rank,
                    rank_delta=rank_delta,
                    similarity_delta=sim_delta,
                )
            )
        return results

    def build_snapshot(
        self,
        label: str,
        vec: np.ndarray,
        corpus_items: List[ConceptItem],
        vec_map: Dict[str, np.ndarray],
        text: Optional[str] = None,
        top_k: int = 8,
        reference_neighbors: Optional[List[NeighborMatch]] = None,
    ) -> VectorSnapshot:
        normed = self.embedder.normalize(vec)
        return VectorSnapshot(
            label=label,
            text=text,
            coords_3d=self.project_3d(normed),
            semantic_axes=self.embedder.get_semantic_axes(normed),
            neighbors=self.find_nearest_neighbors(
                normed,
                corpus_items,
                vec_map,
                top_k=top_k,
                reference_neighbors=reference_neighbors,
            ),
            norm=round(float(np.linalg.norm(vec)), 4),
        )

    def evaluate_steering(
        self,
        vec_before: np.ndarray,
        vec_after: np.ndarray,
        target_vec: Optional[np.ndarray],
        corpus_items: List[ConceptItem],
        vec_map: Dict[str, np.ndarray],
        target_label: str = "",
        method: SteeringMethod = "contrastive",
    ) -> EvaluationMetrics:
        vb = self.embedder.normalize(vec_before)
        va = self.embedder.normalize(vec_after)

        fidelity = float(np.dot(vb, va))
        shift_norm = float(np.linalg.norm(va - vb))

        align_before = None
        align_after = None
        align_delta = None
        if target_vec is not None:
            tv = self.embedder.normalize(target_vec)
            align_before = round(float(np.dot(vb, tv)), 4)
            align_after = round(float(np.dot(va, tv)), 4)
            align_delta = round(align_after - align_before, 4)

        nn_before = self.find_nearest_neighbors(vb, corpus_items, vec_map, top_k=6)
        nn_after = self.find_nearest_neighbors(va, corpus_items, vec_map, top_k=6)

        ids_before = {m.id for m in nn_before}
        ids_after = {m.id for m in nn_after}
        union = ids_before | ids_after
        jaccard = len(ids_before & ids_after) / len(union) if union else 1.0

        # Detect unintended semantic jumps outside target concept
        target_lower = target_label.lower()
        unintended_concepts: List[str] = []
        max_drift = 0.0
        for item in corpus_items:
            if item.id.lower() in target_lower or item.label.lower() in target_lower:
                continue
            cv = vec_map[item.id]
            delta = float(np.dot(va, cv)) - float(np.dot(vb, cv))
            if delta > max_drift:
                max_drift = delta
            if delta > 0.14 and item.id not in ids_before:
                unintended_concepts.append(f"{item.label} (+{delta:.2f})")

        # Calculate balanced quality score (0..100)
        # Good steering achieves meaningful target shift while keeping fidelity >= 0.55
        if method == "orthogonal_remove":
            goal_gain = max(0.0, -(align_delta or 0.0))
        else:
            goal_gain = max(0.0, align_delta or 0.0)

        fidelity_component = max(0.0, min(1.0, (fidelity - 0.30) / 0.65)) * 55.0
        goal_component = min(1.0, goal_gain / 0.22) * 35.0
        neighborhood_component = jaccard * 10.0
        drift_penalty = max(0.0, (max_drift - 0.18) * 60.0)
        quality = max(0.0, min(100.0, fidelity_component + goal_component + neighborhood_component - drift_penalty))

        if fidelity < 0.48 or shift_norm > 1.02:
            verdict = "Over-Steered Warning"
            summary = (
                f"Base semantic fidelity dropped to {fidelity:.3f} (shift norm {shift_norm:.3f}). "
                "Original meaning is significantly distorted; consider reducing alpha."
            )
        elif max_drift > 0.22 or fidelity < 0.62:
            verdict = "Acceptable with Drift"
            summary = (
                f"Target alignment shifted by {align_delta:+.3f} with moderate drift "
                f"(fidelity {fidelity:.3f}, neighbor overlap {jaccard:.2f})."
                if align_delta is not None
                else f"Vector shifted with moderate drift (fidelity {fidelity:.3f})."
            )
        else:
            verdict = "Optimal"
            summary = (
                f"Clean semantic steering: fidelity preserved at {fidelity:.3f}, "
                f"target alignment delta {align_delta:+.3f}, quality {quality:.1f}/100."
                if align_delta is not None
                else f"Clean steering with high fidelity ({fidelity:.3f}) and quality {quality:.1f}/100."
            )

        return EvaluationMetrics(
            cosine_fidelity=round(fidelity, 4),
            target_alignment_before=align_before,
            target_alignment_after=align_after,
            target_alignment_delta=align_delta,
            vector_shift_norm=round(shift_norm, 4),
            neighbor_retention_jaccard=round(jaccard, 4),
            max_unintended_drift=round(max_drift, 4),
            unintended_drift_concepts=unintended_concepts[:4],
            quality_score=round(quality, 1),
            verdict=verdict,
            summary=summary,
        )
