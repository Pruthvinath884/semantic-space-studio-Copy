from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from typing import Dict

from . import __name__ as _pkg  # noqa: F401
from ..models import AgentCardState, AgentStatus


def make_id(prefix: str = "msg") -> str:
    return f"{prefix}_{uuid.uuid4().hex[:10]}"


@dataclass
class AgentStateRegistry:
    """Tracks live UI status cards for all 4 specialized HAI agents per session."""

    states: Dict[str, Dict[str, AgentCardState]] = field(default_factory=dict)

    def get_session_states(self, session_id: str) -> Dict[str, AgentCardState]:
        if session_id not in self.states:
            self.states[session_id] = {
                "coordinator": AgentCardState(
                    agent_id="coordinator",
                    name="Coordinator Agent",
                    role="Orchestration & Human Gate",
                    status="idle",
                    last_action="Ready to coordinate semantic exploration",
                ),
                "semantic_analysis": AgentCardState(
                    agent_id="semantic_analysis",
                    name="Semantic Analysis Agent",
                    role="Meaning & Cluster Interpreter",
                    status="idle",
                    last_action="Waiting for input vector",
                ),
                "vector_steering": AgentCardState(
                    agent_id="vector_steering",
                    name="Vector Steering Agent",
                    role="Direction & Alpha Strategist",
                    status="idle",
                    last_action="Waiting for semantic analysis",
                ),
                "evaluation": AgentCardState(
                    agent_id="evaluation",
                    name="Evaluation Agent",
                    role="Fidelity & Drift Auditor",
                    status="idle",
                    last_action="Waiting for candidate or applied vector",
                ),
            }
        return self.states[session_id]

    def set_status(
        self,
        session_id: str,
        agent_id: str,
        status: AgentStatus,
        last_action: str,
    ) -> None:
        session_map = self.get_session_states(session_id)
        if agent_id in session_map:
            session_map[agent_id].status = status
            session_map[agent_id].last_action = last_action
