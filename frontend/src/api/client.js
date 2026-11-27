const API_BASE = '/api';

async function request(path, options = {}) {
  const res = await fetch(`${API_BASE}${path}`, {
    headers: { 'Content-Type': 'application/json', ...(options.headers || {}) },
    ...options,
  });
  if (!res.ok) {
    let detail = `Request failed (${res.status})`;
    try {
      const err = await res.json();
      if (err?.detail) detail = err.detail;
    } catch {
      // ignore json parse error
    }
    throw new Error(detail);
  }
  return res.json();
}

export const api = {
  health: () => request('/health'),
  getWorkspace: (sessionId = 'default') => request(`/workspace/${encodeURIComponent(sessionId)}`),
  embedInput: (sessionId, text, runAgents = true, goalHint = null) =>
    request('/embed', {
      method: 'POST',
      body: JSON.stringify({ session_id: sessionId, text, run_agents: runAgents, goal_hint: goalHint }),
    }),
  addConcept: (sessionId, label, text, category = 'Custom Concepts') =>
    request('/corpus/add', {
      method: 'POST',
      body: JSON.stringify({ session_id: sessionId, label, text, category }),
    }),
  manualSteer: (sessionId, method, sourceLabel, targetLabel, alpha, previewOnly = false) =>
    request('/steer/manual', {
      method: 'POST',
      body: JSON.stringify({
        session_id: sessionId,
        method,
        source_label: sourceLabel || null,
        target_label: targetLabel,
        alpha,
        preview_only: previewOnly,
      }),
    }),
  decideProposal: (sessionId, proposalId, decision, modifiedAlpha = null, feedbackNote = null, feedbackTag = null) =>
    request(`/hai/proposals/${encodeURIComponent(proposalId)}/decide`, {
      method: 'POST',
      body: JSON.stringify({
        session_id: sessionId,
        decision,
        modified_alpha: modifiedAlpha,
        feedback_note: feedbackNote,
        feedback_tag: feedbackTag,
      }),
    }),
  refreshProposals: (sessionId, text, goalHint = null) =>
    request('/hai/proposals/refresh', {
      method: 'POST',
      body: JSON.stringify({ session_id: sessionId, text: text || 'refresh', run_agents: true, goal_hint: goalHint }),
    }),
  submitFeedback: (sessionId, directionKey, rating, tag = null, note = null) =>
    request('/hai/feedback', {
      method: 'POST',
      body: JSON.stringify({ session_id: sessionId, direction_key: directionKey, rating, tag, note }),
    }),
  pauseAgents: (sessionId) =>
    request('/hai/pause', { method: 'POST', body: JSON.stringify({ session_id: sessionId }) }),
  resumeAgents: (sessionId) =>
    request('/hai/resume', { method: 'POST', body: JSON.stringify({ session_id: sessionId }) }),
  undo: (sessionId) =>
    request('/history/undo', { method: 'POST', body: JSON.stringify({ session_id: sessionId }) }),
  redo: (sessionId) =>
    request('/history/redo', { method: 'POST', body: JSON.stringify({ session_id: sessionId }) }),
  getEvaluations: (sessionId = null) =>
    request(sessionId ? `/evaluations?session_id=${encodeURIComponent(sessionId)}` : '/evaluations'),
  recordSurvey: (payload) =>
    request('/evaluations/survey', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),
  runBenchmark: (sessionId) =>
    request('/benchmarks/compare', { method: 'POST', body: JSON.stringify({ session_id: sessionId }) }),
};
