import React, { useState } from 'react';
import {
  Bot,
  Check,
  ChevronDown,
  ChevronUp,
  MessageSquare,
  RefreshCw,
  ShieldCheck,
  Sparkles,
  ThumbsDown,
  ThumbsUp,
  User,
  X,
} from 'lucide-react';

const STATUS_STYLE = {
  idle: 'bg-slate-800 text-slate-400 border-slate-700',
  thinking: 'bg-cyan-950 text-cyan-300 border-cyan-600/60',
  awaiting_approval: 'bg-amber-950 text-amber-300 border-amber-500/70',
  paused: 'bg-rose-950 text-rose-300 border-rose-600/60',
  completed: 'bg-emerald-950 text-emerald-300 border-emerald-600/60',
  error: 'bg-red-950 text-red-300 border-red-600',
};

const MSG_STYLE = {
  analysis: 'border-l-cyan-400 bg-cyan-950/20',
  proposal: 'border-l-indigo-400 bg-indigo-950/20',
  evaluation: 'border-l-emerald-400 bg-emerald-950/20',
  coordination: 'border-l-amber-400 bg-amber-950/20',
  human: 'border-l-slate-400 bg-slate-800/40',
  feedback: 'border-l-pink-400 bg-pink-950/20',
};

export default function AgentCollaborationPanel({
  workspace,
  onDecideProposal,
  onRefreshProposals,
  onFeedback,
  loading,
}) {
  const [alphaOverrides, setAlphaOverrides] = useState({});
  const [feedbackNote, setFeedbackNote] = useState('');
  const [expandedProp, setExpandedProp] = useState(null);
  const [goalPrompt, setGoalPrompt] = useState('');

  const agentStates = workspace?.agent_states || [];
  const proposals = workspace?.proposals || [];
  const messages = workspace?.agent_messages || [];
  const pendingProposals = proposals.filter((p) => p.status === 'pending');
  const resolvedProposals = proposals.filter((p) => p.status !== 'pending').slice(0, 3);

  const getAlpha = (p) => alphaOverrides[p.id] ?? p.alpha;

  return (
    <div className="flex flex-col gap-3">
      {/* 1. 4 Specialized Agent Cards */}
      <div className="rounded-2xl bg-slate-900/80 border border-slate-800 p-3.5 shadow-xl">
        <div className="flex items-center justify-between mb-2.5">
          <h2 className="text-xs font-semibold uppercase tracking-wider text-indigo-300 flex items-center gap-1.5">
            <Bot className="w-3.5 h-3.5" />
            HAI Multi-Agent Submodule
          </h2>
          <span className="text-[10px] font-mono text-slate-400">4 Active Agents</span>
        </div>
        <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
          {agentStates.map((a) => (
            <div key={a.agent_id} className="rounded-xl bg-slate-950/90 border border-slate-800 p-2.5">
              <div className="flex items-center justify-between gap-1 mb-1">
                <span className="text-[11px] font-semibold text-white truncate">{a.name}</span>
                <span
                  className={`text-[9px] uppercase font-bold px-1.5 py-0.5 rounded border ${
                    STATUS_STYLE[a.status] || STATUS_STYLE.idle
                  }`}
                >
                  {a.status.replace('_', ' ')}
                </span>
              </div>
              <p className="text-[10px] text-slate-400 leading-snug line-clamp-2">{a.last_action}</p>
            </div>
          ))}
        </div>
      </div>

      {/* 2. Human-in-the-Loop Coordinator Proposals & Approval Gate */}
      <div className="rounded-2xl bg-slate-900/80 border border-slate-800 p-3.5 shadow-xl space-y-3">
        <div className="flex items-center justify-between gap-2">
          <h2 className="text-xs font-semibold uppercase tracking-wider text-amber-300 flex items-center gap-1.5">
            <ShieldCheck className="w-3.5 h-3.5" />
            Human Approval & AI Proposals
          </h2>
          {workspace?.current_snapshot && (
            <button
              type="button"
              disabled={loading || workspace?.is_paused}
              onClick={() => onRefreshProposals(goalPrompt.trim() || null)}
              className="flex items-center gap-1 text-[11px] px-2 py-1 rounded-lg bg-slate-950 hover:bg-slate-800 border border-slate-700 text-cyan-300 disabled:opacity-40"
              title="Ask Vector Steering Agent to generate fresh proposals using your feedback weights"
            >
              <RefreshCw className="w-3 h-3" />
              <span>Re-Propose</span>
            </button>
          )}
        </div>

        {/* Feedback / Goal Steering prompt for Agent Adaptation */}
        {workspace?.current_snapshot && (
          <div className="flex gap-1.5">
            <input
              type="text"
              value={goalPrompt}
              onChange={(e) => setGoalPrompt(e.target.value)}
              placeholder="Guide agents (e.g. 'more technical' or 'less formal')..."
              className="flex-1 rounded-xl bg-slate-950 border border-slate-800 px-2.5 py-1.5 text-[11px] text-slate-100 placeholder-slate-500 focus:outline-none focus:border-cyan-500"
            />
            <button
              type="button"
              disabled={loading || workspace?.is_paused}
              onClick={() => onRefreshProposals(goalPrompt.trim() || null)}
              className="px-2.5 py-1.5 rounded-xl bg-indigo-600 hover:bg-indigo-500 text-[11px] font-semibold text-white disabled:opacity-40"
            >
              Ask Agents
            </button>
          </div>
        )}

        {pendingProposals.length === 0 ? (
          <div className="rounded-xl bg-slate-950/70 border border-slate-800 p-3 text-[11px] text-slate-400">
            {workspace?.current_snapshot
              ? 'No pending proposals. Click "Re-Propose" or enter a guidance goal above for new AI steering suggestions.'
              : 'Embed text on the left to start multi-agent semantic analysis and steering proposals.'}
          </div>
        ) : (
          <div className="space-y-2.5">
            {pendingProposals.map((p, idx) => {
              const curAlpha = getAlpha(p);
              const isModified = Math.abs(curAlpha - p.alpha) > 0.005;
              const isExpanded = expandedProp === p.id || idx === 0;

              return (
                <div
                  key={p.id}
                  className="rounded-xl bg-slate-950 border border-amber-500/40 p-3 space-y-2.5 shadow-lg"
                >
                  <div className="flex items-start justify-between gap-2">
                    <div>
                      <div className="flex items-center gap-1.5">
                        <span className="text-[10px] font-mono px-1.5 py-0.5 rounded bg-amber-500/20 text-amber-300">
                          #{idx + 1} · {(p.confidence * 100).toFixed(0)}% conf
                        </span>
                        <span className="text-[10px] font-mono text-slate-400">{p.method}</span>
                      </div>
                      <h4 className="text-xs font-bold text-white mt-1">{p.title}</h4>
                    </div>
                    <button
                      type="button"
                      onClick={() => setExpandedProp(isExpanded && idx !== 0 ? null : p.id)}
                      className="text-slate-400 hover:text-white p-1"
                    >
                      {isExpanded ? <ChevronUp className="w-4 h-4" /> : <ChevronDown className="w-4 h-4" />}
                    </button>
                  </div>

                  {/* Explainable Decision */}
                  <p className="text-[11px] text-slate-300 leading-relaxed">{p.rationale}</p>

                  {isExpanded && (
                    <div className="space-y-2 pt-1 border-t border-slate-800/80">
                      <div className="space-y-1">
                        <div className="text-[10px] font-semibold text-cyan-400 uppercase">Expected Semantic Shifts</div>
                        {p.expected_changes.map((chg, i) => (
                          <div key={i} className="text-[10.5px] font-mono text-slate-300 bg-slate-900/90 px-2 py-1 rounded">
                            {chg}
                          </div>
                        ))}
                      </div>
                      <div className="flex items-center justify-between text-[10.5px] bg-slate-900/90 px-2.5 py-1.5 rounded-lg">
                        <span className="text-slate-400">Pre-Audit (Eval Agent):</span>
                        <span className="font-mono text-emerald-300 font-semibold">
                          Fidelity {p.pre_eval.cosine_fidelity.toFixed(3)} · {p.pre_eval.verdict}
                        </span>
                      </div>
                    </div>
                  )}

                  {/* Inline Human Alpha Adjustment */}
                  <div className="pt-1">
                    <div className="flex justify-between text-[10.5px] mb-1">
                      <span className="text-slate-400">Adjust Strength (α) before applying:</span>
                      <span className="font-mono font-bold text-cyan-300">{curAlpha.toFixed(2)}</span>
                    </div>
                    <input
                      type="range"
                      min="0.1"
                      max="1.2"
                      step="0.02"
                      value={curAlpha}
                      onChange={(e) =>
                        setAlphaOverrides((prev) => ({ ...prev, [p.id]: parseFloat(e.target.value) }))
                      }
                      className="w-full accent-amber-400 cursor-pointer"
                    />
                  </div>

                  {/* Approve / Reject / Feedback */}
                  <input
                    type="text"
                    value={feedbackNote}
                    onChange={(e) => setFeedbackNote(e.target.value)}
                    placeholder="Optional feedback note for agents..."
                    className="w-full rounded-lg bg-slate-900 border border-slate-800 px-2.5 py-1 text-[11px] text-slate-200 placeholder-slate-500"
                  />

                  <div className="grid grid-cols-2 gap-2">
                    <button
                      type="button"
                      disabled={loading || workspace?.is_paused}
                      onClick={() => {
                        onDecideProposal(
                          p.id,
                          isModified ? 'modify_approve' : 'approve',
                          isModified ? curAlpha : null,
                          feedbackNote || null
                        );
                        setFeedbackNote('');
                      }}
                      className="flex items-center justify-center gap-1.5 py-1.5 px-2.5 rounded-lg bg-emerald-600 hover:bg-emerald-500 text-[11px] font-semibold text-white disabled:opacity-40"
                    >
                      <Check className="w-3.5 h-3.5" />
                      <span>{isModified ? `Approve (α=${curAlpha.toFixed(2)})` : 'Approve & Apply'}</span>
                    </button>

                    <button
                      type="button"
                      disabled={loading || workspace?.is_paused}
                      onClick={() => {
                        onDecideProposal(p.id, 'reject', null, feedbackNote || 'Rejected by user');
                        setFeedbackNote('');
                      }}
                      className="flex items-center justify-center gap-1.5 py-1.5 px-2.5 rounded-lg bg-rose-950/80 hover:bg-rose-900 border border-rose-700/70 text-[11px] font-semibold text-rose-200 disabled:opacity-40"
                    >
                      <X className="w-3.5 h-3.5" />
                      <span>Reject</span>
                    </button>
                  </div>

                  {/* Quick Feedback Adaptation Buttons */}
                  <div className="flex items-center justify-between pt-1 text-[10px] text-slate-400">
                    <span>Train Steering Agent:</span>
                    <div className="flex items-center gap-1.5">
                      <button
                        type="button"
                        onClick={() => onFeedback(p.title, 1, 'helpful', 'Boost similar proposals')}
                        className="flex items-center gap-1 px-2 py-0.5 rounded bg-slate-900 hover:bg-emerald-950 border border-slate-700 text-emerald-300"
                      >
                        <ThumbsUp className="w-2.5 h-2.5" /> Good Idea
                      </button>
                      <button
                        type="button"
                        onClick={() => onFeedback(p.title, -1, 'off_target', 'Down-rank direction')}
                        className="flex items-center gap-1 px-2 py-0.5 rounded bg-slate-900 hover:bg-rose-950 border border-slate-700 text-rose-300"
                      >
                        <ThumbsDown className="w-2.5 h-2.5" /> Off-Target
                      </button>
                    </div>
                  </div>
                </div>
              );
            })}
          </div>
        )}

        {resolvedProposals.length > 0 && (
          <div className="space-y-1 pt-1 border-t border-slate-800/70">
            <div className="text-[10px] uppercase font-semibold text-slate-500">Recent Decisions</div>
            {resolvedProposals.map((rp) => (
              <div key={rp.id} className="flex items-center justify-between text-[11px] text-slate-400 px-2 py-1 rounded bg-slate-950/60">
                <span className="truncate">{rp.title}</span>
                <span
                  className={`font-mono text-[10px] px-1.5 py-0.5 rounded ${
                    rp.status === 'rejected'
                      ? 'bg-rose-950 text-rose-300'
                      : 'bg-emerald-950 text-emerald-300'
                  }`}
                >
                  {rp.status}
                </span>
              </div>
            ))}
          </div>
        )}
      </div>

      {/* 3. Live Agent Communication Log */}
      <div className="rounded-2xl bg-slate-900/80 border border-slate-800 p-3.5 shadow-xl">
        <div className="flex items-center justify-between mb-2">
          <h2 className="text-xs font-semibold uppercase tracking-wider text-cyan-300 flex items-center gap-1.5">
            <MessageSquare className="w-3.5 h-3.5" />
            Agent Deliberation Stream
          </h2>
          <span className="text-[10px] font-mono text-slate-500">{messages.length} events</span>
        </div>

        <div className="space-y-2 max-h-[300px] overflow-y-auto pr-1">
          {messages.length === 0 ? (
            <p className="text-[11px] text-slate-500 italic">Agent communication log will appear here.</p>
          ) : (
            messages.map((m) => (
              <div
                key={m.id}
                className={`rounded-r-xl border-l-2 px-2.5 py-2 text-[11px] space-y-0.5 ${
                  MSG_STYLE[m.message_type] || MSG_STYLE.human
                }`}
              >
                <div className="flex items-center justify-between text-[10px] font-semibold">
                  <span className="text-slate-200 flex items-center gap-1">
                    {m.agent_id === 'human' ? (
                      <User className="w-3 h-3 text-slate-300" />
                    ) : (
                      <Sparkles className="w-3 h-3 text-cyan-400" />
                    )}
                    {m.agent_name} → {m.target_agent}
                  </span>
                  <span className="text-slate-500 font-mono">{m.message_type}</span>
                </div>
                <p className="text-slate-300 leading-snug">{m.content}</p>
              </div>
            ))
          )}
        </div>
      </div>
    </div>
  );
}
