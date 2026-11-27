from __future__ import annotations

import logging
from typing import Dict, List, Tuple
import numpy as np
from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)

# Rich curated semantic anchor corpus spanning 6 distinct semantic domains
CURATED_CORPUS: List[Dict[str, str]] = [
    # 1. Emotion & Sentiment
    {"id": "joy", "label": "Pure Joy & Optimism", "text": "Pure joy, excitement, gratitude, and bright hopeful optimism.", "category": "Emotion & Sentiment"},
    {"id": "serenity", "label": "Calm Serenity", "text": "Peaceful calm serenity, quiet mindfulness, and emotional balance.", "category": "Emotion & Sentiment"},
    {"id": "sorrow", "label": "Deep Sorrow", "text": "Deep grief, melancholy, disappointment, and heavy sadness.", "category": "Emotion & Sentiment"},
    {"id": "anxiety", "label": "Urgent Anxiety", "text": "High stress, frantic panic, confusion, and overwhelming worry.", "category": "Emotion & Sentiment"},
    {"id": "empathy", "label": "Compassionate Empathy", "text": "Warm human compassion, understanding, kindness, and supportive care.", "category": "Emotion & Sentiment"},
    {"id": "frustration", "label": "Sharp Frustration", "text": "Irritation, annoyance, unresolved anger, and bitter complaint.", "category": "Emotion & Sentiment"},
    {"id": "inspiration", "label": "Creative Wonder", "text": "Awe, curiosity, artistic inspiration, and imaginative delight.", "category": "Emotion & Sentiment"},

    # 2. Tone & Formality
    {"id": "academic", "label": "Academic Formal", "text": "Peer-reviewed scholarly methodology presenting rigorous empirical evidence.", "category": "Tone & Formality"},
    {"id": "executive", "label": "Executive Strategy", "text": "Concise boardroom briefing detailing strategic deliverables and KPIs.", "category": "Tone & Formality"},
    {"id": "casual", "label": "Casual Conversational", "text": "Hey buddy, just hanging out and chatting casually like good friends.", "category": "Tone & Formality"},
    {"id": "poetic", "label": "Poetic Lyricism", "text": "Silver moonlight drifting softly across quiet velvet horizons.", "category": "Tone & Formality"},
    {"id": "legal", "label": "Legal & Compliance", "text": "Pursuant to statutory obligations and binding contractual covenants.", "category": "Tone & Formality"},
    {"id": "didactic", "label": "Clear Pedagogical", "text": "Simple step-by-step explanation designed for beginners to grasp easily.", "category": "Tone & Formality"},
    {"id": "satire", "label": "Playful Humour", "text": "Witty irony, lighthearted comedy, and clever playful banter.", "category": "Tone & Formality"},

    # 3. Technology & AI
    {"id": "neural_nets", "label": "Deep Neural Networks", "text": "Transformer attention layers optimizing high-dimensional latent representations.", "category": "Technology & AI"},
    {"id": "debugging", "label": "Software Debugging", "text": "Diagnosing runtime exceptions, memory leaks, and broken API integrations.", "category": "Technology & AI"},
    {"id": "cybersecurity", "label": "Cybersecurity Defense", "text": "Zero-trust cryptographic authentication, threat detection, and resilience.", "category": "Technology & AI"},
    {"id": "robotics", "label": "Autonomous Robotics", "text": "Sensor fusion, kinematics, and real-time physical environment actuation.", "category": "Technology & AI"},
    {"id": "hci", "label": "Human-Centered UX", "text": "Intuitive interactive interfaces empowering human agency and clarity.", "category": "Technology & AI"},
    {"id": "cloud_infra", "label": "Distributed Systems", "text": "Fault-tolerant microservices scaling seamlessly across cloud clusters.", "category": "Technology & AI"},
    {"id": "quantum_comp", "label": "Quantum Computing", "text": "Entangled qubits executing unitary gates in Hilbert vector space.", "category": "Technology & AI"},

    # 4. Nature & Biology
    {"id": "forest", "label": "Ancient Forest", "text": "Sunlight filtering through towering cedar trees beside a mossy creek.", "category": "Nature & Biology"},
    {"id": "ocean", "label": "Deep Ocean Currents", "text": "Vast turquoise ocean waves surging over vibrant coral reefs.", "category": "Nature & Biology"},
    {"id": "genetics", "label": "Molecular Genetics", "text": "Cellular DNA transcription, protein folding, and evolutionary adaptation.", "category": "Nature & Biology"},
    {"id": "ecology", "label": "Sustainable Ecology", "text": "Regenerative biodiversity, clean renewable energy, and climate balance.", "category": "Nature & Biology"},
    {"id": "cosmos", "label": "Astrophysics & Cosmos", "text": "Spiral galaxies, gravitational waves, and starlight across deep space.", "category": "Nature & Biology"},
    {"id": "medicine", "label": "Clinical Medicine", "text": "Diagnostic precision, patient recovery, immunology, and preventive health.", "category": "Nature & Biology"},

    # 5. Philosophy & Abstraction
    {"id": "ethics", "label": "AI Ethics & Fairness", "text": "Algorithmic transparency, moral accountability, and equitable human values.", "category": "Philosophy & Abstraction"},
    {"id": "epistemology", "label": "Epistemology", "text": "Philosophical inquiry into knowledge, truth, perception, and reasoning.", "category": "Philosophy & Abstraction"},
    {"id": "geometry", "label": "Abstract Geometry", "text": "Topological manifolds, orthogonal projections, and vector symmetries.", "category": "Philosophy & Abstraction"},
    {"id": "concrete_object", "label": "Tangible Everyday Object", "text": "A sturdy wooden kitchen chair holding a warm ceramic coffee mug.", "category": "Philosophy & Abstraction"},
    {"id": "time_memory", "label": "Memory & Nostalgia", "text": "Fleeting childhood memories echoed through old photographs and time.", "category": "Philosophy & Abstraction"},

    # 6. Business & Action
    {"id": "leadership", "label": "Decisive Leadership", "text": "Bold visionary leadership inspiring teams to execute ambitious goals.", "category": "Business & Action"},
    {"id": "finance", "label": "Financial Markets", "text": "Portfolio risk calibration, quarterly revenue growth, and capital allocation.", "category": "Business & Action"},
    {"id": "urgency_action", "label": "Immediate Action", "text": "Critical emergency intervention executed immediately without delay.", "category": "Business & Action"},
    {"id": "collaboration", "label": "Team Collaboration", "text": "Coordinated human-AI teamwork combining diverse expertise toward shared success.", "category": "Business & Action"},
    {"id": "innovation", "label": "Startup Innovation", "text": "Rapid prototyping, disruptive product discovery, and agile iteration.", "category": "Business & Action"},
]

# Definitional pole pairs for 6 interpretable semantic axes
SEMANTIC_AXIS_DEFINITIONS: Dict[str, Tuple[str, str]] = {
    "Positivity": (
        "Pure joy, optimism, happiness, gratitude, success, and warmth.",
        "Deep sorrow, despair, failure, misery, anger, and negativity.",
    ),
    "Formality": (
        "Formal academic scholarly treatise written in rigorous professional prose.",
        "Hey bro casual slang informal texting chat with friends.",
    ),
    "Technicality": (
        "Algorithmic neural network architecture, vector calculus, and software engineering.",
        "Simple everyday storytelling about daily life and feelings.",
    ),
    "Abstraction": (
        "Abstract metaphysical philosophy, theoretical epistemology, and conceptual manifolds.",
        "Concrete physical wooden table, red apple, and tangible hands-on tools.",
    ),
    "Urgency": (
        "Critical emergency deadline requiring immediate urgent action right now.",
        "Peaceful timeless relaxation, unhurried calm patience, and quiet rest.",
    ),
    "Creativity": (
        "Vivid poetic metaphor, surreal imagination, and expressive artistic beauty.",
        "Dry literal compliance audit checklist and factual spreadsheet report.",
    ),
}


class EmbeddingEngine:
    """Wraps SentenceTransformer ('all-MiniLM-L6-v2') for real normalized 384-dim embeddings."""

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2") -> None:
        self.model_name = model_name
        self.model = self._load_model(model_name)
        dim_fn = getattr(self.model, "get_embedding_dimension", None) or getattr(
            self.model, "get_sentence_embedding_dimension"
        )
        self.dim = dim_fn() or 384
        self.base_corpus_items: List[Dict[str, str]] = list(CURATED_CORPUS)
        self.base_vectors: Dict[str, np.ndarray] = {}
        self.axis_vectors: Dict[str, np.ndarray] = {}
        self._precompute_corpus_and_axes()

    def _load_model(self, model_name: str) -> SentenceTransformer:
        try:
            logger.info("Loading SentenceTransformer '%s' from local cache...", model_name)
            return SentenceTransformer(model_name, local_files_only=True)
        except Exception as exc:
            logger.warning("Local-only load failed (%s); falling back to standard load.", exc)
            return SentenceTransformer(model_name)

    @staticmethod
    def normalize(vec: np.ndarray) -> np.ndarray:
        norm = float(np.linalg.norm(vec))
        if norm < 1e-12:
            return vec
        return vec / norm

    def embed_text(self, text: str) -> np.ndarray:
        vec = self.model.encode(text, convert_to_numpy=True, normalize_embeddings=True)
        return np.asarray(vec, dtype=np.float64)

    def embed_batch(self, texts: List[str]) -> np.ndarray:
        vecs = self.model.encode(texts, convert_to_numpy=True, normalize_embeddings=True)
        return np.asarray(vecs, dtype=np.float64)

    def _precompute_corpus_and_axes(self) -> None:
        texts = [item["text"] for item in self.base_corpus_items]
        vecs = self.embed_batch(texts)
        for item, vec in zip(self.base_corpus_items, vecs):
            self.base_vectors[item["id"]] = self.normalize(vec)

        pos_texts = [pair[0] for pair in SEMANTIC_AXIS_DEFINITIONS.values()]
        neg_texts = [pair[1] for pair in SEMANTIC_AXIS_DEFINITIONS.values()]
        pos_vecs = self.embed_batch(pos_texts)
        neg_vecs = self.embed_batch(neg_texts)

        for axis_name, p_vec, n_vec in zip(SEMANTIC_AXIS_DEFINITIONS.keys(), pos_vecs, neg_vecs):
            self.axis_vectors[axis_name] = self.normalize(p_vec - n_vec)

    def get_semantic_axes(self, vec: np.ndarray) -> Dict[str, float]:
        normed = self.normalize(vec)
        return {
            axis_name: round(float(np.dot(normed, axis_vec)), 4)
            for axis_name, axis_vec in self.axis_vectors.items()
        }
