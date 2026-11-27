import React from 'react';
import { Clock, GitCommit, Redo2, Undo2 } from 'lucide-react';

export default function HistoryAuditPanel({ workspace, onUndo, onRedo, loading }) {
  const history = workspace?.history || [];

  return (
    <div className="max-w-[1400px] mx-auto space-y-4">
      <div className="rounded-2xl bg-slate-900/80 border border-slate-800 p-5 shadow-xl">
        <div className="flex flex-wrap items-center justify-between gap-3 mb-4">
          <div>
            <h2 className="text-sm font-bold text-white">Vector Steering Timeline & Undo/Redo Audit</h2>
            <p className="text-xs text-slate-400">
              Every vector embedding, approved AI proposal, and manual modification is checkpointed in SQLite.
            </p>
          </div>
          <div className="flex items-center gap-2">
            <button
              type="button"
              disabled={!workspace?.can_undo || loading}
              onClick={onUndo}
              className="flex items-center gap-1.5 px-3 py-1.5 rounded-xl bg-slate-950 border border-slate-700 text-xs text-slate-200 hover:bg-slate-800 disabled:opacity-40"
            >
              <Undo2 className="w-3.5 h-3.5" /> Undo Latest
            </button>
            <button
              type="button"
              disabled={!workspace?.can_redo || loading}
              onClick={onRedo}
              className="flex items-center gap-1.5 px-3 py-1.5 rounded-xl bg-slate-950 border border-slate-700 text-xs text-slate-200 hover:bg-slate-800 disabled:opacity-40"
            >
              <Redo2 className="w-3.5 h-3.5" /> Redo
            </button>
          </div>
        </div>

        {history.length === 0 ? (
          <div className="rounded-xl bg-slate-950 border border-slate-800 p-6 text-center text-xs text-slate-400">
            No steering checkpoints recorded in this session yet.
          </div>
        ) : (
          <div className="space-y-2.5">
            {history.map((h, i) => {
              const isLatest = i === history.length - 1;
              return (
                <div
                  key={h.id}
                  className={`rounded-xl border p-3.5 flex flex-wrap items-center justify-between gap-3 ${
                    isLatest
                      ? 'bg-cyan-950/20 border-cyan-500/50'
                      : 'bg-slate-950/80 border-slate-800'
                  }`}
                >
                  <div className="flex items-start gap-3">
                    <div className="mt-0.5 p-1.5 rounded-lg bg-slate-900 border border-slate-700">
                      <GitCommit className={`w-4 h-4 ${isLatest ? 'text-cyan-400' : 'text-slate-400'}`} />
                    </div>
                    <div>
                      <div className="flex items-center gap-2">
                        <span className="text-xs font-bold text-white">Step {h.step_index + 1}: {h.label}</span>
                        {isLatest && (
                          <span className="text-[10px] font-semibold px-2 py-0.5 rounded-full bg-cyan-500/20 text-cyan-300 border border-cyan-500/40">
                            Active State
                          </span>
                        )}
                        <span className="text-[10px] font-mono px-2 py-0.5 rounded bg-slate-900 text-slate-400">
                          {h.action_type}
                        </span>
                      </div>
                      <div className="text-[11px] font-mono text-slate-400 mt-1">
                        PCA 3D: [{h.coords_3d.map((v) => v.toFixed(3)).join(', ')}]
                        {h.metrics && (
                          <span className="ml-3 text-emerald-300">
                            Fidelity: {h.metrics.cosine_fidelity.toFixed(3)} · Quality: {h.metrics.quality_score}/100
                          </span>
                        )}
                      </div>
                    </div>
                  </div>
                  <div className="flex items-center gap-1.5 text-[11px] font-mono text-slate-500">
                    <Clock className="w-3 h-3" />
                    <span>{new Date(h.created_at).toLocaleTimeString()}</span>
                  </div>
                </div>
              );
            })}
          </div>
        )}
      </div>
    </div>
  );
}
