import React from 'react';
import { AlertTriangle, ArrowUpRight, CheckCircle2, ShieldAlert, TrendingDown, TrendingUp } from 'lucide-react';

export default function BeforeAfterComparison({ workspace }) {
  const curr = workspace?.current_snapshot;
  const prev = workspace?.previous_snapshot;
  const ev = workspace?.latest_evaluation;

  if (!curr) {
    return (
      <div className="rounded-2xl bg-slate-900/60 border border-slate-800 p-6 text-center text-xs text-slate-400">
        Enter a word or sentence to compute embeddings and inspect nearest semantic neighbors.
      </div>
    );
  }

  const verdictColor =
    ev?.verdict === 'Optimal'
      ? 'bg-emerald-950/60 border-emerald-600/50 text-emerald-300'
      : ev?.verdict === 'Acceptable with Drift'
      ? 'bg-amber-950/60 border-amber-600/50 text-amber-300'
      : 'bg-rose-950/60 border-rose-600/50 text-rose-300';

  const VerdictIcon =
    ev?.verdict === 'Optimal'
      ? CheckCircle2
      : ev?.verdict === 'Acceptable with Drift'
      ? AlertTriangle
      : ShieldAlert;

  return (
    <div className="rounded-2xl bg-slate-900/80 border border-slate-800 p-4 shadow-xl space-y-3">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-200">
          Before & After Semantic Comparison
        </h3>
        {ev && (
          <div className={`flex items-center gap-1.5 px-2.5 py-1 rounded-lg border text-[11px] font-semibold ${verdictColor}`}>
            <VerdictIcon className="w-3.5 h-3.5" />
            <span>
              {ev.verdict} · Quality {ev.quality_score}/100
            </span>
          </div>
        )}
      </div>

      {/* Post-Steering Evaluation Strip */}
      {ev && (
        <div className="grid grid-cols-2 sm:grid-cols-4 gap-2">
          <div className="rounded-xl bg-slate-950 border border-slate-800 p-2.5">
            <div className="text-[10px] text-slate-400">Base Semantic Fidelity</div>
            <div className="text-sm font-mono font-bold text-cyan-300">{ev.cosine_fidelity.toFixed(3)}</div>
          </div>
          <div className="rounded-xl bg-slate-950 border border-slate-800 p-2.5">
            <div className="text-[10px] text-slate-400">Target Alignment Δ</div>
            <div
              className={`text-sm font-mono font-bold ${
                (ev.target_alignment_delta ?? 0) >= 0 ? 'text-emerald-400' : 'text-amber-300'
              }`}
            >
              {ev.target_alignment_delta !== null
                ? `${ev.target_alignment_delta >= 0 ? '+' : ''}${ev.target_alignment_delta.toFixed(3)}`
                : 'N/A'}
            </div>
          </div>
          <div className="rounded-xl bg-slate-950 border border-slate-800 p-2.5">
            <div className="text-[10px] text-slate-400">Vector Shift ‖Δv‖</div>
            <div className="text-sm font-mono font-bold text-indigo-300">{ev.vector_shift_norm.toFixed(3)}</div>
          </div>
          <div className="rounded-xl bg-slate-950 border border-slate-800 p-2.5">
            <div className="text-[10px] text-slate-400">Top-6 Retention</div>
            <div className="text-sm font-mono font-bold text-slate-200">
              {(ev.neighbor_retention_jaccard * 100).toFixed(0)}%
            </div>
          </div>
        </div>
      )}

      {ev?.unintended_drift_concepts?.length > 0 && (
        <div className="rounded-xl bg-amber-950/30 border border-amber-700/40 px-3 py-2 text-[11px] text-amber-200">
          <strong>Evaluation Agent Drift Watch:</strong> Secondary similarity rise detected in{' '}
          {ev.unintended_drift_concepts.join(', ')}.
        </div>
      )}

      {/* Side-by-side Nearest Neighbors */}
      <div className={`grid gap-3 ${prev ? 'grid-cols-1 md:grid-cols-2' : 'grid-cols-1'}`}>
        {prev && (
          <div className="rounded-xl bg-slate-950/80 border border-slate-800 p-3">
            <div className="text-[11px] font-semibold text-slate-400 mb-2">Before Steering (Nearest Neighbors)</div>
            <div className="space-y-1.5">
              {prev.neighbors.slice(0, 6).map((n) => (
                <div key={n.id} className="flex items-center justify-between text-[11px] gap-2">
                  <div className="flex items-center gap-1.5 min-w-0">
                    <span className="font-mono text-slate-500 w-4">#{n.rank}</span>
                    <span className="text-slate-300 truncate">{n.label}</span>
                  </div>
                  <span className="font-mono text-slate-400">{n.similarity.toFixed(3)}</span>
                </div>
              ))}
            </div>
          </div>
        )}

        <div className="rounded-xl bg-slate-950/80 border border-cyan-900/40 p-3">
          <div className="text-[11px] font-semibold text-cyan-300 mb-2 flex items-center justify-between">
            <span>{prev ? 'After Steering (Updated Neighbors)' : 'Nearest Semantic Neighbors'}</span>
            <span className="font-mono text-[10px] text-slate-500">Cosine Sim</span>
          </div>
          <div className="space-y-1.5">
            {curr.neighbors.slice(0, 6).map((n) => (
              <div key={n.id} className="flex items-center justify-between text-[11px] gap-2">
                <div className="flex items-center gap-1.5 min-w-0">
                  <span className="font-mono text-cyan-500 w-4">#{n.rank}</span>
                  <span className="text-slate-100 font-medium truncate">{n.label}</span>
                  {n.rank_delta !== null && n.rank_delta !== 0 && (
                    <span
                      className={`inline-flex items-center text-[10px] font-mono px-1 rounded ${
                        n.rank_delta > 0
                          ? 'bg-emerald-950 text-emerald-400'
                          : 'bg-rose-950 text-rose-400'
                      }`}
                    >
                      {n.rank_delta > 0 ? <TrendingUp className="w-2.5 h-2.5 mr-0.5" /> : <TrendingDown className="w-2.5 h-2.5 mr-0.5" />}
                      {n.rank_delta > 0 ? `+${n.rank_delta}` : n.rank_delta}
                    </span>
                  )}
                  {prev && n.rank_delta === null && (
                    <span className="inline-flex items-center text-[9px] font-mono px-1 rounded bg-cyan-950 text-cyan-300">
                      <ArrowUpRight className="w-2.5 h-2.5 mr-0.5" />
                      NEW
                    </span>
                  )}
                </div>
                <div className="flex items-center gap-1.5">
                  {n.similarity_delta !== null && (
                    <span
                      className={`text-[10px] font-mono ${
                        n.similarity_delta >= 0 ? 'text-emerald-400' : 'text-rose-400'
                      }`}
                    >
                      {n.similarity_delta >= 0 ? '+' : ''}
                      {n.similarity_delta.toFixed(2)}
                    </span>
                  )}
                  <span className="font-mono text-cyan-300 font-semibold">{n.similarity.toFixed(3)}</span>
                </div>
              </div>
            ))}
          </div>
        </div>
      </div>
    </div>
  );
}
