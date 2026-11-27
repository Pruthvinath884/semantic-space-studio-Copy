import React, { useState } from 'react';
import {
  ArrowRight,
  Eye,
  Plus,
  Send,
  Sliders,
  Sparkles,
  Target,
  Zap,
} from 'lucide-react';

const PRESET_INPUTS = [
  {
    label: 'Bug Frustration (Casual)',
    text: 'Hey bro this bug is super annoying and totally broken!!',
    goal: 'Academic Formal',
  },
  {
    label: 'Launch Anxiety',
    text: 'I feel deeply overwhelmed and panicked about tomorrow release deadline.',
    goal: 'Calm Serenity',
  },
  {
    label: 'Simple App Pitch',
    text: 'A friendly mobile app that helps students organize daily study notes.',
    goal: 'Deep Neural Networks',
  },
  {
    label: 'Dry Bureaucratic Memo',
    text: 'Pursuant to section 4, quarterly budget compliance metrics remain unchanged.',
    goal: 'Poetic Lyricism',
  },
];

export default function InputAndSteeringPanel({
  workspace,
  conventionalMode,
  onEmbed,
  onAddConcept,
  manualConfig,
  setManualConfig,
  onManualPreview,
  onManualApply,
  previewData,
  loading,
}) {
  const [inputText, setInputText] = useState(
    workspace?.active_text || 'Hey bro this bug is super annoying and totally broken!!'
  );
  const [goalHint, setGoalHint] = useState('');
  const [showAddConcept, setShowAddConcept] = useState(false);
  const [newLabel, setNewLabel] = useState('');
  const [newText, setNewText] = useState('');
  const [newCategory, setNewCategory] = useState('Custom Concepts');

  const corpus = workspace?.corpus || [];
  const currentAxes = workspace?.current_snapshot?.semantic_axes || {};
  const previousAxes =
    workspace?.previous_snapshot?.semantic_axes ||
    workspace?.base_snapshot?.semantic_axes ||
    {};
  const previewAxes = previewData?.preview_snapshot?.semantic_axes || null;

  const handleEmbedSubmit = (e) => {
    e.preventDefault();
    if (!inputText.trim()) return;
    onEmbed(inputText.trim(), goalHint.trim() || null);
  };

  const handleCreateConcept = (e) => {
    e.preventDefault();
    if (!newLabel.trim() || !newText.trim()) return;
    onAddConcept(newLabel.trim(), newText.trim(), newCategory.trim() || 'Custom Concepts');
    setNewLabel('');
    setNewText('');
    setShowAddConcept(false);
  };

  return (
    <div className="flex flex-col gap-3">
      {/* 1. Input Word / Sentence Box */}
      <div className="rounded-2xl bg-slate-900/80 border border-slate-800 p-4 shadow-xl">
        <div className="flex items-center justify-between mb-2.5">
          <h2 className="text-xs font-semibold uppercase tracking-wider text-cyan-400 flex items-center gap-1.5">
            <Sparkles className="w-3.5 h-3.5" />
            1. Semantic Input Encoder
          </h2>
          <span className="text-[11px] font-mono text-slate-400">{corpus.length} concepts</span>
        </div>

        <form onSubmit={handleEmbedSubmit} className="space-y-2.5">
          <textarea
            rows={3}
            value={inputText}
            onChange={(e) => setInputText(e.target.value)}
            placeholder="Enter a word, phrase, or sentence to project into the semantic vector space..."
            className="w-full rounded-xl bg-slate-950 border border-slate-700/80 px-3 py-2 text-xs text-slate-100 placeholder-slate-500 focus:outline-none focus:border-cyan-500 resize-none"
          />

          {!conventionalMode && (
            <input
              type="text"
              value={goalHint}
              onChange={(e) => setGoalHint(e.target.value)}
              placeholder="Optional steering goal for AI agents (e.g. 'Academic Formal', 'Calm')"
              className="w-full rounded-xl bg-slate-950 border border-slate-800 px-3 py-1.5 text-xs text-slate-200 placeholder-slate-500 focus:outline-none focus:border-indigo-500"
            />
          )}

          <button
            type="submit"
            disabled={loading || !inputText.trim()}
            className="w-full flex items-center justify-center gap-2 py-2 px-3 rounded-xl bg-gradient-to-r from-cyan-600 to-indigo-600 hover:from-cyan-500 hover:to-indigo-500 text-xs font-semibold text-white shadow-lg shadow-cyan-900/30 disabled:opacity-50 transition-all"
          >
            <Send className="w-3.5 h-3.5" />
            <span>
              {loading
                ? 'Embedding & Computing...'
                : conventionalMode
                ? 'Embed into Visualizer'
                : 'Embed & Run HAI Agents'}
            </span>
          </button>
        </form>

        {/* Quick Examples */}
        <div className="mt-3 pt-2.5 border-t border-slate-800/80">
          <p className="text-[11px] text-slate-400 mb-1.5">Quick test phrases:</p>
          <div className="flex flex-wrap gap-1.5">
            {PRESET_INPUTS.map((p) => (
              <button
                key={p.label}
                type="button"
                onClick={() => {
                  setInputText(p.text);
                  setGoalHint(p.goal);
                  onEmbed(p.text, conventionalMode ? null : p.goal);
                }}
                className="text-[11px] px-2 py-1 rounded-lg bg-slate-950 hover:bg-slate-800 border border-slate-800 text-slate-300 transition-colors"
              >
                {p.label}
              </button>
            ))}
          </div>
        </div>

        {/* Add Custom Concept */}
        <div className="mt-2.5 pt-2 border-t border-slate-800/80">
          <button
            type="button"
            onClick={() => setShowAddConcept(!showAddConcept)}
            className="text-[11px] text-cyan-400 hover:text-cyan-300 flex items-center gap-1 font-medium"
          >
            <Plus className="w-3.5 h-3.5" />
            <span>{showAddConcept ? 'Hide custom concept form' : 'Add custom anchor concept to space'}</span>
          </button>

          {showAddConcept && (
            <form onSubmit={handleCreateConcept} className="mt-2 space-y-2 bg-slate-950/90 p-2.5 rounded-xl border border-slate-800">
              <input
                type="text"
                value={newLabel}
                onChange={(e) => setNewLabel(e.target.value)}
                placeholder="Concept label (e.g. 'Bioinformatics')"
                className="w-full rounded-lg bg-slate-900 border border-slate-700 px-2.5 py-1 text-xs text-white"
              />
              <input
                type="text"
                value={newText}
                onChange={(e) => setNewText(e.target.value)}
                placeholder="Concept description sentence..."
                className="w-full rounded-lg bg-slate-900 border border-slate-700 px-2.5 py-1 text-xs text-white"
              />
              <div className="flex gap-2">
                <input
                  type="text"
                  value={newCategory}
                  onChange={(e) => setNewCategory(e.target.value)}
                  placeholder="Category"
                  className="flex-1 rounded-lg bg-slate-900 border border-slate-700 px-2.5 py-1 text-xs text-white"
                />
                <button
                  type="submit"
                  className="px-3 py-1 rounded-lg bg-cyan-600 hover:bg-cyan-500 text-xs font-medium text-white"
                >
                  Add
                </button>
              </div>
            </form>
          )}
        </div>
      </div>

      {/* 2. Interactive Manual Steering Controls */}
      <div className="rounded-2xl bg-slate-900/80 border border-slate-800 p-4 shadow-xl">
        <div className="flex items-center justify-between mb-2.5">
          <h2 className="text-xs font-semibold uppercase tracking-wider text-indigo-400 flex items-center gap-1.5">
            <Sliders className="w-3.5 h-3.5" />
            2. Interactive Vector Steering
          </h2>
          <span className="text-[11px] text-slate-400">Click node in plot to set target</span>
        </div>

        <div className="space-y-2.5">
          <div>
            <label className="block text-[11px] text-slate-400 mb-1">Steering Operation</label>
            <div className="grid grid-cols-3 gap-1 bg-slate-950 p-1 rounded-xl border border-slate-800">
              {[
                { id: 'contrastive', label: 'Contrastive' },
                { id: 'attract', label: 'Attract' },
                { id: 'orthogonal_remove', label: 'Remove' },
              ].map((m) => (
                <button
                  key={m.id}
                  type="button"
                  onClick={() => setManualConfig((prev) => ({ ...prev, method: m.id }))}
                  className={`py-1 rounded-lg text-[11px] font-medium transition-all ${
                    manualConfig.method === m.id
                      ? 'bg-indigo-600 text-white shadow'
                      : 'text-slate-400 hover:text-slate-200'
                  }`}
                >
                  {m.label}
                </button>
              ))}
            </div>
          </div>

          {manualConfig.method === 'contrastive' && (
            <div>
              <label className="block text-[11px] text-slate-400 mb-1">Source Pole (From)</label>
              <select
                value={manualConfig.sourceLabel}
                onChange={(e) => setManualConfig((prev) => ({ ...prev, sourceLabel: e.target.value }))}
                className="w-full rounded-xl bg-slate-950 border border-slate-700 px-2.5 py-1.5 text-xs text-slate-100 focus:outline-none focus:border-indigo-500"
              >
                <option value="">Current Vector Origin</option>
                {corpus.map((c) => (
                  <option key={c.id} value={c.label}>
                    {c.label} ({c.category})
                  </option>
                ))}
              </select>
            </div>
          )}

          <div>
            <label className="block text-[11px] text-slate-400 mb-1 flex items-center gap-1">
              <Target className="w-3 h-3 text-cyan-400" />
              <span>{manualConfig.method === 'orthogonal_remove' ? 'Subspace to Remove' : 'Target Pole (Toward)'}</span>
            </label>
            <select
              value={manualConfig.targetLabel}
              onChange={(e) => setManualConfig((prev) => ({ ...prev, targetLabel: e.target.value }))}
              className="w-full rounded-xl bg-slate-950 border border-slate-700 px-2.5 py-1.5 text-xs text-slate-100 focus:outline-none focus:border-cyan-500"
            >
              {corpus.map((c) => (
                <option key={c.id} value={c.label}>
                  {c.label} ({c.category})
                </option>
              ))}
            </select>
          </div>

          <div>
            <div className="flex items-center justify-between text-[11px] mb-1">
              <span className="text-slate-400">Steering Strength (α)</span>
              <span className="font-mono font-semibold text-cyan-300">{manualConfig.alpha.toFixed(2)}</span>
            </div>
            <input
              type="range"
              min="-1.2"
              max="1.5"
              step="0.05"
              value={manualConfig.alpha}
              onChange={(e) => setManualConfig((prev) => ({ ...prev, alpha: parseFloat(e.target.value) }))}
              className="w-full accent-cyan-500 cursor-pointer"
            />
            <div className="flex justify-between text-[10px] text-slate-500 font-mono">
              <span>-1.2 (Repel)</span>
              <span>0.45 (Safe)</span>
              <span>+1.5 (Strong)</span>
            </div>
          </div>

          <div className="grid grid-cols-2 gap-2 pt-1">
            <button
              type="button"
              disabled={!workspace?.current_snapshot || loading}
              onClick={onManualPreview}
              className="flex items-center justify-center gap-1.5 py-2 px-2.5 rounded-xl bg-slate-950 hover:bg-slate-800 border border-slate-700 text-xs font-medium text-slate-200 disabled:opacity-40"
            >
              <Eye className="w-3.5 h-3.5 text-amber-400" />
              <span>Preview Vector</span>
            </button>
            <button
              type="button"
              disabled={!workspace?.current_snapshot || loading}
              onClick={onManualApply}
              className="flex items-center justify-center gap-1.5 py-2 px-2.5 rounded-xl bg-indigo-600 hover:bg-indigo-500 text-xs font-semibold text-white disabled:opacity-40"
            >
              <Zap className="w-3.5 h-3.5" />
              <span>Apply Steering</span>
            </button>
          </div>

          {previewData && (
            <div className="mt-2 p-2.5 rounded-xl bg-amber-950/30 border border-amber-600/40 text-[11px] space-y-1">
              <div className="flex items-center justify-between font-semibold text-amber-300">
                <span>Live Preview (Uncommitted)</span>
                <span>{previewData.evaluation.verdict}</span>
              </div>
              <p className="text-slate-300">
                Fidelity: <span className="font-mono">{previewData.evaluation.cosine_fidelity}</span> · Quality:{' '}
                <span className="font-mono">{previewData.evaluation.quality_score}/100</span>
              </p>
            </div>
          )}
        </div>
      </div>

      {/* 3. Semantic Axis Profile */}
      {workspace?.current_snapshot && (
        <div className="rounded-2xl bg-slate-900/80 border border-slate-800 p-4 shadow-xl">
          <div className="flex items-center justify-between mb-2.5">
            <h2 className="text-xs font-semibold uppercase tracking-wider text-emerald-400">
              3. Semantic Axis Projections
            </h2>
            <span className="text-[10px] text-slate-400">Before vs After</span>
          </div>
          <div className="space-y-2.5">
            {Object.entries(currentAxes).map(([axis, val]) => {
              const prevVal = previousAxes[axis] ?? val;
              const previewVal = previewAxes ? previewAxes[axis] : null;
              const delta = val - prevVal;
              // Map dot product [-0.55, +0.55] -> [0%, 100%]
              const toPct = (v) => Math.max(4, Math.min(96, ((v + 0.55) / 1.1) * 100));

              return (
                <div key={axis} className="space-y-1">
                  <div className="flex items-center justify-between text-[11px]">
                    <span className="text-slate-300 font-medium">{axis}</span>
                    <div className="flex items-center gap-1.5 font-mono">
                      {Math.abs(delta) > 0.005 && (
                        <span className="text-slate-500 flex items-center gap-0.5">
                          {prevVal >= 0 ? '+' : ''}
                          {prevVal.toFixed(2)}
                          <ArrowRight className="w-2.5 h-2.5" />
                        </span>
                      )}
                      <span className={val >= 0 ? 'text-cyan-300' : 'text-rose-300'}>
                        {val >= 0 ? '+' : ''}
                        {val.toFixed(2)}
                      </span>
                    </div>
                  </div>
                  <div className="relative h-2 rounded-full bg-slate-950 border border-slate-800 overflow-hidden">
                    {/* Center zero line */}
                    <div className="absolute left-1/2 top-0 bottom-0 w-px bg-slate-700" />
                    {/* Previous marker */}
                    {Math.abs(delta) > 0.005 && (
                      <div
                        className="absolute top-0 bottom-0 w-1.5 rounded-full bg-slate-500/70"
                        style={{ left: `calc(${toPct(prevVal)}% - 3px)` }}
                      />
                    )}
                    {/* Current marker */}
                    <div
                      className="absolute top-0 bottom-0 w-2.5 rounded-full bg-cyan-400 shadow shadow-cyan-400/50 transition-all duration-300"
                      style={{ left: `calc(${toPct(val)}% - 5px)` }}
                    />
                    {/* Preview marker */}
                    {previewVal !== null && (
                      <div
                        className="absolute top-0 bottom-0 w-2 rounded-full bg-amber-400 ring-1 ring-amber-200"
                        style={{ left: `calc(${toPct(previewVal)}% - 4px)` }}
                      />
                    )}
                  </div>
                </div>
              );
            })}
          </div>
        </div>
      )}
    </div>
  );
}
