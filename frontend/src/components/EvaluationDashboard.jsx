import React, { useEffect, useState } from 'react';
import {
  Activity,
  AlertTriangle,
  Award,
  BarChart3,
  CheckCircle2,
  Play,
  ShieldCheck,
  Sparkles,
} from 'lucide-react';
import { api } from '../api/client';

export default function EvaluationDashboard({ sessionId, elapsedSec, conventionalMode }) {
  const [evalData, setEvalData] = useState(null);
  const [benchmark, setBenchmark] = useState(null);
  const [runningBench, setRunningBench] = useState(false);
  const [satisfaction, setSatisfaction] = useState(5);
  const [controlRating, setControlRating] = useState(5);
  const [surveyMode, setSurveyMode] = useState(conventionalMode ? 'conventional_baseline' : 'hai_approved');
  const [notes, setNotes] = useState('');
  const [savedBanner, setSavedBanner] = useState(false);

  const loadEvaluations = async () => {
    try {
      const res = await api.getEvaluations();
      setEvalData(res);
    } catch (e) {
      console.error(e);
    }
  };

  useEffect(() => {
    loadEvaluations();
  }, []);

  const handleRunBenchmark = async () => {
    setRunningBench(true);
    try {
      const res = await api.runBenchmark(sessionId);
      setBenchmark(res);
    } catch (e) {
      console.error(e);
    } finally {
      setRunningBench(false);
    }
  };

  const handleSubmitSurvey = async (e) => {
    e.preventDefault();
    try {
      await api.recordSurvey({
        session_id: sessionId,
        mode: surveyMode,
        task_duration_sec: Math.max(1, elapsedSec),
        user_satisfaction: satisfaction,
        perceived_control: controlRating,
        notes: notes.trim() || null,
      });
      setNotes('');
      setSavedBanner(true);
      setTimeout(() => setSavedBanner(false), 3000);
      loadEvaluations();
    } catch (err) {
      console.error(err);
    }
  };

  const summary = evalData?.summary_by_mode || {};
  const haiStats = summary.hai_approved || {};
  const manualStats = summary.manual || {};
  const baseStats = summary.conventional_baseline || {};

  return (
    <div className="max-w-[1600px] mx-auto space-y-5">
      {/* Top KPI Cards */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3">
        <div className="rounded-2xl bg-slate-900/80 border border-slate-800 p-4">
          <div className="flex items-center justify-between text-xs text-slate-400 mb-1">
            <span>HAI Semantic Fidelity</span>
            <ShieldCheck className="w-4 h-4 text-cyan-400" />
          </div>
          <div className="text-2xl font-mono font-bold text-cyan-300">
            {haiStats.count ? haiStats.avg_fidelity.toFixed(3) : '—'}
          </div>
          <p className="text-[11px] text-slate-500 mt-1">
            Mean cos(v_before, v_after) across {haiStats.count || 0} HAI-approved runs
          </p>
        </div>

        <div className="rounded-2xl bg-slate-900/80 border border-slate-800 p-4">
          <div className="flex items-center justify-between text-xs text-slate-400 mb-1">
            <span>HAI Quality Score</span>
            <Award className="w-4 h-4 text-emerald-400" />
          </div>
          <div className="text-2xl font-mono font-bold text-emerald-300">
            {haiStats.count ? `${haiStats.avg_quality}/100` : '—'}
          </div>
          <p className="text-[11px] text-slate-500 mt-1">
            Drift incidents: {haiStats.count ? `${(haiStats.drift_rate * 100).toFixed(0)}%` : '0%'}
          </p>
        </div>

        <div className="rounded-2xl bg-slate-900/80 border border-slate-800 p-4">
          <div className="flex items-center justify-between text-xs text-slate-400 mb-1">
            <span>User Control & Satisfaction</span>
            <Sparkles className="w-4 h-4 text-indigo-400" />
          </div>
          <div className="text-2xl font-mono font-bold text-indigo-300">
            {haiStats.avg_satisfaction ? `${haiStats.avg_satisfaction}/5` : '—'}
          </div>
          <p className="text-[11px] text-slate-500 mt-1">
            Perceived control: {haiStats.avg_control ? `${haiStats.avg_control}/5` : 'Submit survey below'}
          </p>
        </div>

        <div className="rounded-2xl bg-slate-900/80 border border-slate-800 p-4">
          <div className="flex items-center justify-between text-xs text-slate-400 mb-1">
            <span>Conventional Baseline</span>
            <Activity className="w-4 h-4 text-amber-400" />
          </div>
          <div className="text-2xl font-mono font-bold text-amber-300">
            {baseStats.avg_satisfaction ? `${baseStats.avg_satisfaction}/5` : `${baseStats.count || 0} logged`}
          </div>
          <p className="text-[11px] text-slate-500 mt-1">
            Static visualizer without AI agents or steering guardrails
          </p>
        </div>
      </div>

      {/* Empirical Auto-Steering vs HAI-Guided Steering Benchmark */}
      <div className="rounded-2xl bg-slate-900/80 border border-slate-800 p-5 shadow-xl space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h2 className="text-sm font-bold text-white flex items-center gap-2">
              <BarChart3 className="w-4 h-4 text-cyan-400" />
              Empirical Experiment: Automatic Steering vs. Human-Approved HAI Steering
            </h2>
            <p className="text-xs text-slate-400 mt-0.5">
              Executes 5 live embedding steering benchmarks on <code className="text-cyan-300">all-MiniLM-L6-v2</code> comparing blind automatic steering against Evaluation-Agent-guarded HAI steering.
            </p>
          </div>
          <button
            type="button"
            disabled={runningBench}
            onClick={handleRunBenchmark}
            className="flex items-center gap-2 px-4 py-2 rounded-xl bg-gradient-to-r from-cyan-600 to-indigo-600 hover:from-cyan-500 hover:to-indigo-500 text-xs font-semibold text-white shadow-lg disabled:opacity-50"
          >
            <Play className="w-3.5 h-3.5" />
            <span>{runningBench ? 'Running Live Model Benchmark...' : 'Run Live Benchmark'}</span>
          </button>
        </div>

        {benchmark && (
          <div className="space-y-4">
            <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
              {/* Bar Comparison Card */}
              <div className="rounded-xl bg-slate-950 border border-slate-800 p-4 space-y-3">
                <div className="text-xs font-semibold text-slate-200">
                  Quality & Fidelity Preservation (Mean across {benchmark.sample_count} tasks)
                </div>

                {[
                  {
                    label: 'Base Semantic Fidelity (Higher = Better Meaning Preservation)',
                    autoVal: benchmark.auto_steering.avg_fidelity,
                    haiVal: benchmark.hai_guided.avg_fidelity,
                    max: 1.0,
                    fmt: (v) => v.toFixed(3),
                  },
                  {
                    label: 'Overall Quality Score (0–100)',
                    autoVal: benchmark.auto_steering.avg_quality,
                    haiVal: benchmark.hai_guided.avg_quality,
                    max: 100,
                    fmt: (v) => `${v.toFixed(1)}`,
                  },
                ].map((metric) => (
                  <div key={metric.label} className="space-y-1.5">
                    <div className="text-[11px] text-slate-400">{metric.label}</div>
                    <div className="space-y-1">
                      <div className="flex items-center gap-2 text-[11px]">
                        <span className="w-28 text-rose-300 font-medium">Auto Blind</span>
                        <div className="flex-1 h-2.5 bg-slate-900 rounded-full overflow-hidden">
                          <div
                            className="h-full bg-rose-500 rounded-full"
                            style={{ width: `${(metric.autoVal / metric.max) * 100}%` }}
                          />
                        </div>
                        <span className="w-12 text-right font-mono text-rose-300">{metric.fmt(metric.autoVal)}</span>
                      </div>
                      <div className="flex items-center gap-2 text-[11px]">
                        <span className="w-28 text-emerald-300 font-medium">HAI Guided</span>
                        <div className="flex-1 h-2.5 bg-slate-900 rounded-full overflow-hidden">
                          <div
                            className="h-full bg-emerald-500 rounded-full"
                            style={{ width: `${(metric.haiVal / metric.max) * 100}%` }}
                          />
                        </div>
                        <span className="w-12 text-right font-mono text-emerald-300">{metric.fmt(metric.haiVal)}</span>
                      </div>
                    </div>
                  </div>
                ))}
              </div>

              {/* Over-steering safety summary */}
              <div className="rounded-xl bg-slate-950 border border-slate-800 p-4 flex flex-col justify-between">
                <div className="text-xs font-semibold text-slate-200 mb-2">
                  Safety & Unwanted Drift Prevention
                </div>
                <div className="grid grid-cols-2 gap-3">
                  <div className="rounded-xl bg-rose-950/30 border border-rose-700/40 p-3">
                    <div className="text-[11px] text-rose-300 flex items-center gap-1">
                      <AlertTriangle className="w-3.5 h-3.5" />
                      Auto Over-Steered
                    </div>
                    <div className="text-2xl font-mono font-bold text-rose-200 mt-1">
                      {benchmark.auto_steering.over_steered_count} / {benchmark.sample_count}
                    </div>
                    <div className="text-[10px] text-rose-300/70 mt-1">
                      Target Δ: {benchmark.auto_steering.avg_target_delta >= 0 ? '+' : ''}
                      {benchmark.auto_steering.avg_target_delta}
                    </div>
                  </div>
                  <div className="rounded-xl bg-emerald-950/30 border border-emerald-700/40 p-3">
                    <div className="text-[11px] text-emerald-300 flex items-center gap-1">
                      <CheckCircle2 className="w-3.5 h-3.5" />
                      HAI Over-Steered
                    </div>
                    <div className="text-2xl font-mono font-bold text-emerald-200 mt-1">
                      {benchmark.hai_guided.over_steered_count} / {benchmark.sample_count}
                    </div>
                    <div className="text-[10px] text-emerald-300/70 mt-1">
                      Target Δ: {benchmark.hai_guided.avg_target_delta >= 0 ? '+' : ''}
                      {benchmark.hai_guided.avg_target_delta}
                    </div>
                  </div>
                </div>
                <p className="text-[11px] text-slate-400 mt-3 leading-relaxed">
                  Unconstrained automatic steering routinely over-shoots (α=0.90), collapsing semantic fidelity.
                  The HAI Evaluation + Coordinator gate prevents semantic collapse while preserving controlled target alignment.
                </p>
              </div>
            </div>

            {/* Per-case table */}
            <div className="overflow-x-auto rounded-xl border border-slate-800">
              <table className="w-full text-left text-xs">
                <thead className="bg-slate-950 text-slate-400 uppercase text-[10px]">
                  <tr>
                    <th className="px-3 py-2">Input Sentence</th>
                    <th className="px-3 py-2">Target Pole</th>
                    <th className="px-3 py-2">Auto Fidelity / Score</th>
                    <th className="px-3 py-2">HAI Fidelity / Score</th>
                    <th className="px-3 py-2">HAI Verdict</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/80 bg-slate-900/40">
                  {benchmark.hai_guided.cases.map((hc, i) => {
                    const ac = benchmark.auto_steering.cases[i];
                    return (
                      <tr key={i} className="hover:bg-slate-800/30">
                        <td className="px-3 py-2 text-slate-200 max-w-xs truncate">{hc.input}</td>
                        <td className="px-3 py-2 text-cyan-300">{hc.target}</td>
                        <td className="px-3 py-2 font-mono text-rose-300">
                          {ac.fidelity.toFixed(3)} · {ac.quality}/100 ({ac.verdict})
                        </td>
                        <td className="px-3 py-2 font-mono text-emerald-300">
                          {hc.fidelity.toFixed(3)} · {hc.quality}/100 (α={hc.alpha})
                        </td>
                        <td className="px-3 py-2">
                          <span className="px-2 py-0.5 rounded bg-emerald-950 text-emerald-300 text-[10px] font-semibold">
                            {hc.verdict}
                          </span>
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </div>
        )}
      </div>

      {/* Mode Comparison & User Control / Satisfaction Survey */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
        <div className="rounded-2xl bg-slate-900/80 border border-slate-800 p-4 space-y-3">
          <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-200">
            Session Mode Comparison (Stored in SQLite)
          </h3>
          <div className="overflow-x-auto rounded-xl border border-slate-800">
            <table className="w-full text-left text-xs">
              <thead className="bg-slate-950 text-slate-400 text-[10px] uppercase">
                <tr>
                  <th className="px-3 py-2">System Mode</th>
                  <th className="px-3 py-2">Runs</th>
                  <th className="px-3 py-2">Fidelity</th>
                  <th className="px-3 py-2">Quality</th>
                  <th className="px-3 py-2">Satisfaction</th>
                  <th className="px-3 py-2">Control</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/70">
                {[
                  { key: 'hai_approved', label: 'HAI Multi-Agent Guided', data: haiStats },
                  { key: 'manual', label: 'Interactive Manual Steering', data: manualStats },
                  { key: 'conventional_baseline', label: 'Conventional Visualizer', data: baseStats },
                ].map((row) => (
                  <tr key={row.key}>
                    <td className="px-3 py-2 font-medium text-slate-200">{row.label}</td>
                    <td className="px-3 py-2 font-mono text-slate-400">{row.data.count || 0}</td>
                    <td className="px-3 py-2 font-mono text-cyan-300">
                      {row.data.count ? row.data.avg_fidelity?.toFixed(3) : '—'}
                    </td>
                    <td className="px-3 py-2 font-mono text-emerald-300">
                      {row.data.count ? row.data.avg_quality : '—'}
                    </td>
                    <td className="px-3 py-2 font-mono text-indigo-300">
                      {row.data.avg_satisfaction ?? '—'}
                    </td>
                    <td className="px-3 py-2 font-mono text-amber-300">
                      {row.data.avg_control ?? '—'}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>

        {/* User Satisfaction & Task Timing Logger */}
        <form onSubmit={handleSubmitSurvey} className="rounded-2xl bg-slate-900/80 border border-slate-800 p-4 space-y-3">
          <div className="flex items-center justify-between">
            <h3 className="text-xs font-semibold uppercase tracking-wider text-indigo-300">
              Record Task Evaluation & Satisfaction
            </h3>
            <span className="text-[11px] font-mono text-slate-400">Elapsed: {elapsedSec}s</span>
          </div>

          <div className="grid grid-cols-3 gap-2 text-xs">
            <div>
              <label className="block text-[11px] text-slate-400 mb-1">Evaluated Mode</label>
              <select
                value={surveyMode}
                onChange={(e) => setSurveyMode(e.target.value)}
                className="w-full rounded-lg bg-slate-950 border border-slate-700 px-2 py-1.5 text-slate-200"
              >
                <option value="hai_approved">HAI Multi-Agent</option>
                <option value="conventional_baseline">Conventional Baseline</option>
              </select>
            </div>
            <div>
              <label className="block text-[11px] text-slate-400 mb-1">Satisfaction (1–5)</label>
              <input
                type="number"
                min="1"
                max="5"
                value={satisfaction}
                onChange={(e) => setSatisfaction(Number(e.target.value))}
                className="w-full rounded-lg bg-slate-950 border border-slate-700 px-2 py-1.5 text-slate-200"
              />
            </div>
            <div>
              <label className="block text-[11px] text-slate-400 mb-1">Perceived Control (1–5)</label>
              <input
                type="number"
                min="1"
                max="5"
                value={controlRating}
                onChange={(e) => setControlRating(Number(e.target.value))}
                className="w-full rounded-lg bg-slate-950 border border-slate-700 px-2 py-1.5 text-slate-200"
              />
            </div>
          </div>

          <div className="flex gap-2">
            <input
              type="text"
              value={notes}
              onChange={(e) => setNotes(e.target.value)}
              placeholder="Observations comparing HAI collaboration vs conventional visualizer..."
              className="flex-1 rounded-xl bg-slate-950 border border-slate-700 px-3 py-1.5 text-xs text-slate-200"
            />
            <button
              type="submit"
              className="px-4 py-1.5 rounded-xl bg-indigo-600 hover:bg-indigo-500 text-xs font-semibold text-white"
            >
              Log Score
            </button>
          </div>
          {savedBanner && (
            <p className="text-[11px] text-emerald-400 font-medium">
              Evaluation metrics & task duration saved to SQLite!
            </p>
          )}
        </form>
      </div>
    </div>
  );
}
