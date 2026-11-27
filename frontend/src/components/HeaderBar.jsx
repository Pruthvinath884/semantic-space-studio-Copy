import React from 'react';
import {
  Activity,
  Bot,
  Compass,
  History,
  Pause,
  Play,
  Redo2,
  RotateCcw,
  Sparkles,
  Timer,
  Undo2,
} from 'lucide-react';

const WORKFLOW_BADGE_MAP = {
  IDLE: 'bg-slate-800 text-slate-300 border-slate-700',
  ANALYZING: 'bg-cyan-950/70 text-cyan-300 border-cyan-700/60',
  PROPOSING: 'bg-indigo-950/70 text-indigo-300 border-indigo-700/60',
  AWAITING_APPROVAL: 'bg-amber-950/70 text-amber-300 border-amber-600/70 animate-pulse',
  EXECUTING: 'bg-blue-950/70 text-blue-300 border-blue-700/60',
  EVALUATING: 'bg-emerald-950/70 text-emerald-300 border-emerald-700/60',
  COMPLETED: 'bg-emerald-950/60 text-emerald-300 border-emerald-700/60',
  PAUSED: 'bg-rose-950/70 text-rose-300 border-rose-700/60',
  REJECTED: 'bg-orange-950/70 text-orange-300 border-orange-700/60',
};

export default function HeaderBar({
  activeTab,
  setActiveTab,
  workspace,
  health,
  conventionalMode,
  setConventionalMode,
  onPauseToggle,
  onUndo,
  onRedo,
  onNewSession,
  elapsedSec,
  loading,
}) {
  const workflowState = workspace?.workflow_state || 'IDLE';
  const isPaused = Boolean(workspace?.is_paused);

  const formatTime = (s) => {
    const mins = Math.floor(s / 60);
    const secs = s % 60;
    return `${String(mins).padStart(2, '0')}:${String(secs).padStart(2, '0')}`;
  };

  return (
    <header className="sticky top-0 z-30 border-b border-slate-800/90 bg-slate-950/95 backdrop-blur-md px-4 py-2.5">
      <div className="max-w-[1720px] mx-auto flex flex-wrap items-center justify-between gap-3">
        {/* Brand */}
        <div className="flex items-center gap-3">
          <div className="h-9 w-9 rounded-xl bg-gradient-to-br from-cyan-500 via-indigo-500 to-emerald-500 p-[1px] shadow-lg shadow-cyan-500/20">
            <div className="h-full w-full rounded-[11px] bg-slate-950 flex items-center justify-center">
              <Compass className="w-5 h-5 text-cyan-400" />
            </div>
          </div>
          <div>
            <div className="flex items-center gap-2">
              <h1 className="text-sm sm:text-base font-bold tracking-tight text-white">
                VectorSteer <span className="text-cyan-400">HAI</span>
              </h1>
              <span className="hidden md:inline-flex items-center gap-1 text-[11px] font-mono px-2 py-0.5 rounded-full bg-slate-900 border border-slate-700 text-slate-300">
                <Sparkles className="w-3 h-3 text-cyan-400" />
                {health?.model ? health.model.replace('sentence-transformers/', '') : 'all-MiniLM-L6-v2'} ({health?.embedding_dim || 384}d)
              </span>
            </div>
            <p className="text-[11px] text-slate-400">
              Embedding Model with Vector Steering, Semantic Visualizer & Human-Agent Interaction
            </p>
          </div>
        </div>

        {/* Center Navigation Tabs */}
        <nav className="flex items-center gap-1 bg-slate-900/90 p-1 rounded-xl border border-slate-800">
          {[
            { id: 'workbench', label: 'Interactive Workbench', icon: Compass },
            { id: 'evaluation', label: 'Evaluation & Benchmarks', icon: Activity },
            { id: 'history', label: 'History & Audit', icon: History },
          ].map(({ id, label, icon: Icon }) => (
            <button
              key={id}
              onClick={() => setActiveTab(id)}
              className={`flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium transition-all ${
                activeTab === id
                  ? 'bg-cyan-500/15 text-cyan-300 border border-cyan-500/40 shadow-sm'
                  : 'text-slate-400 hover:text-slate-200 hover:bg-slate-800/70 border border-transparent'
              }`}
            >
              <Icon className="w-3.5 h-3.5" />
              <span>{label}</span>
            </button>
          ))}
        </nav>

        {/* Right Controls */}
        <div className="flex items-center flex-wrap gap-2">
          {/* Task Stopwatch */}
          <div
            title="Active exploration elapsed time (used in Evaluation comparison)"
            className="hidden sm:flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg bg-slate-900 border border-slate-800 text-xs font-mono text-slate-300"
          >
            <Timer className="w-3.5 h-3.5 text-cyan-400" />
            <span>{formatTime(elapsedSec)}</span>
          </div>

          {/* HAI vs Conventional Baseline Mode Toggle */}
          <button
            onClick={() => setConventionalMode(!conventionalMode)}
            title="Switch between HAI Multi-Agent Collaboration and Conventional Visualizer Baseline (for Section 8 comparison)"
            className={`flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg text-xs font-medium border transition-all ${
              conventionalMode
                ? 'bg-slate-800 border-slate-600 text-slate-200'
                : 'bg-indigo-500/15 border-indigo-500/40 text-indigo-300 hover:bg-indigo-500/25'
            }`}
          >
            <Bot className="w-3.5 h-3.5" />
            <span>{conventionalMode ? 'Mode: Conventional Baseline' : 'Mode: HAI Submodule Active'}</span>
          </button>

          {/* Workflow Status Badge */}
          {!conventionalMode && (
            <span
              className={`text-[11px] font-semibold px-2.5 py-1 rounded-lg border ${
                WORKFLOW_BADGE_MAP[workflowState] || WORKFLOW_BADGE_MAP.IDLE
              }`}
            >
              {workflowState.replace('_', ' ')}
            </span>
          )}

          {/* Pause / Resume */}
          {!conventionalMode && (
            <button
              onClick={onPauseToggle}
              disabled={loading}
              className={`flex items-center gap-1 px-2.5 py-1.5 rounded-lg text-xs font-medium border transition-all ${
                isPaused
                  ? 'bg-emerald-500/20 border-emerald-500/50 text-emerald-300 hover:bg-emerald-500/30'
                  : 'bg-slate-900 border-slate-700 text-slate-200 hover:bg-slate-800'
              }`}
            >
              {isPaused ? <Play className="w-3.5 h-3.5" /> : <Pause className="w-3.5 h-3.5" />}
              <span>{isPaused ? 'Resume' : 'Pause'}</span>
            </button>
          )}

          {/* Undo / Redo */}
          <div className="flex items-center rounded-lg border border-slate-800 bg-slate-900 overflow-hidden">
            <button
              onClick={onUndo}
              disabled={!workspace?.can_undo || loading}
              title="Undo previous steering step"
              className="px-2.5 py-1.5 text-xs text-slate-300 hover:bg-slate-800 disabled:opacity-35 disabled:cursor-not-allowed flex items-center gap-1 border-r border-slate-800"
            >
              <Undo2 className="w-3.5 h-3.5" />
              <span className="hidden xl:inline">Undo</span>
            </button>
            <button
              onClick={onRedo}
              disabled={!workspace?.can_redo || loading}
              title="Redo steering step"
              className="px-2.5 py-1.5 text-xs text-slate-300 hover:bg-slate-800 disabled:opacity-35 disabled:cursor-not-allowed flex items-center gap-1"
            >
              <Redo2 className="w-3.5 h-3.5" />
              <span className="hidden xl:inline">Redo</span>
            </button>
          </div>

          <button
            onClick={onNewSession}
            title="Start a clean session"
            className="p-1.5 rounded-lg bg-slate-900 border border-slate-800 text-slate-400 hover:text-white hover:bg-slate-800"
          >
            <RotateCcw className="w-3.5 h-3.5" />
          </button>
        </div>
      </div>
    </header>
  );
}
