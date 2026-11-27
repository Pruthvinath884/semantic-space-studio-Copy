from __future__ import annotations

from typing import Annotated, Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field


SafeId = Annotated[str, Field(min_length=1, max_length=64, pattern=r"^[a-zA-Z0-9_-]+$")]


SteeringMethod = Literal["contrastive", "attract", "orthogonal_remove"]
WorkflowState = Literal[
    "IDLE",
    "ANALYZING",
    "PROPOSING",
    "AWAITING_APPROVAL",
    "EXECUTING",
    "EVALUATING",
    "COMPLETED",
    "PAUSED",
    "REJECTED",
]
AgentStatus = Literal["idle", "thinking", "awaiting_approval", "paused", "completed", "error"]


class ConceptItem(BaseModel):
    id: str
    label: str
    text: str
    category: str
    is_custom: bool = False
    coords_3d: List[float] = Field(default_factory=list)
    semantic_axes: Dict[str, float] = Field(default_factory=dict)


class NeighborMatch(BaseModel):
    id: str
    label: str
    text: str
    category: str
    similarity: float
    rank: int
    rank_delta: Optional[int] = None
    similarity_delta: Optional[float] = None


class VectorSnapshot(BaseModel):
    label: str
    text: Optional[str] = None
    coords_3d: List[float]
    semantic_axes: Dict[str, float]
    neighbors: List[NeighborMatch]
    norm: float = 1.0


class EvaluationMetrics(BaseModel):
    cosine_fidelity: float
    target_alignment_before: Optional[float] = None
    target_alignment_after: Optional[float] = None
    target_alignment_delta: Optional[float] = None
    vector_shift_norm: float
    neighbor_retention_jaccard: float
    max_unintended_drift: float
    unintended_drift_concepts: List[str] = Field(default_factory=list)
    quality_score: float
    verdict: Literal["Optimal", "Acceptable with Drift", "Over-Steered Warning"]
    summary: str


class SteeringProposal(BaseModel):
    id: str
    title: str
    method: SteeringMethod
    source_label: Optional[str] = None
    target_label: str
    alpha: float
    rationale: str
    expected_changes: List[str]
    predicted_neighbors: List[NeighborMatch]
    pre_eval: EvaluationMetrics
    confidence: float
    status: Literal["pending", "approved", "rejected", "modified_approved"] = "pending"
    feedback_note: Optional[str] = None


class AgentMessage(BaseModel):
    id: str
    agent_id: str
    agent_name: str
    target_agent: str
    message_type: Literal["analysis", "proposal", "evaluation", "coordination", "human", "feedback"]
    content: str
    metadata: Dict[str, Any] = Field(default_factory=dict)
    created_at: str


class AgentCardState(BaseModel):
    agent_id: str
    name: str
    role: str
    status: AgentStatus
    last_action: str


class HistoryEntry(BaseModel):
    id: int
    step_index: int
    label: str
    action_type: str
    steering_params: Dict[str, Any] = Field(default_factory=dict)
    metrics: Optional[EvaluationMetrics] = None
    coords_3d: List[float] = Field(default_factory=list)
    created_at: str


class WorkspaceState(BaseModel):
    session_id: str
    active_text: str
    workflow_state: WorkflowState
    is_paused: bool
    base_snapshot: Optional[VectorSnapshot] = None
    previous_snapshot: Optional[VectorSnapshot] = None
    current_snapshot: Optional[VectorSnapshot] = None
    latest_evaluation: Optional[EvaluationMetrics] = None
    corpus: List[ConceptItem] = Field(default_factory=list)
    proposals: List[SteeringProposal] = Field(default_factory=list)
    agent_messages: List[AgentMessage] = Field(default_factory=list)
    agent_states: List[AgentCardState] = Field(default_factory=list)
    can_undo: bool = False
    can_redo: bool = False
    history: List[HistoryEntry] = Field(default_factory=list)
    feedback_weights: Dict[str, float] = Field(default_factory=dict)
    axis_names: List[str] = Field(default_factory=list)
    pca_explained_variance: List[float] = Field(default_factory=list)


class EmbedInputRequest(BaseModel):
    session_id: SafeId = "default"
    text: str = Field(..., min_length=1, max_length=1000)
    run_agents: bool = True
    goal_hint: Optional[str] = Field(default=None, max_length=200)


class AddConceptRequest(BaseModel):
    session_id: SafeId = "default"
    label: str = Field(..., min_length=1, max_length=80)
    text: str = Field(..., min_length=1, max_length=500)
    category: str = Field(default="Custom Concepts", min_length=1, max_length=60)


class ManualSteerRequest(BaseModel):
    session_id: SafeId = "default"
    method: SteeringMethod = "contrastive"
    source_label: Optional[str] = Field(default=None, max_length=120)
    target_label: str = Field(..., min_length=1, max_length=120)
    alpha: float = Field(default=0.45, ge=-2.0, le=2.0)
    preview_only: bool = False


class ProposalDecisionRequest(BaseModel):
    session_id: SafeId = "default"
    decision: Literal["approve", "reject", "modify_approve"]
    modified_alpha: Optional[float] = Field(default=None, ge=-2.0, le=2.0)
    feedback_note: Optional[str] = Field(default=None, max_length=400)
    feedback_tag: Optional[str] = Field(default=None, max_length=60)


class FeedbackRequest(BaseModel):
    session_id: SafeId = "default"
    proposal_id: Optional[SafeId] = None
    direction_key: str = Field(..., min_length=1, max_length=120)
    rating: int = Field(..., ge=-1, le=1)  # -1 negative, 1 positive
    tag: Optional[str] = Field(default=None, max_length=60)
    note: Optional[str] = Field(default=None, max_length=400)


class SessionControlRequest(BaseModel):
    session_id: SafeId = "default"


class SurveyEvaluationRequest(BaseModel):
    session_id: SafeId = "default"
    mode: Literal["hai_approved", "conventional_baseline"]
    task_duration_sec: float = Field(..., ge=0.1, le=86400.0)
    user_satisfaction: int = Field(..., ge=1, le=5)
    perceived_control: int = Field(..., ge=1, le=5)
    notes: Optional[str] = Field(default=None, max_length=500)
