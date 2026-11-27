import React, { useEffect, useState } from 'react';
import { Box, Compass, Layers } from 'lucide-react';
import { api } from './api/client';
import HeaderBar from './components/HeaderBar';
import InputAndSteeringPanel from './components/InputAndSteeringPanel';
import SemanticVisualizer2D from './components/SemanticVisualizer2D';
import SemanticVisualizer3D from './components/SemanticVisualizer3D';
import BeforeAfterComparison from './components/BeforeAfterComparison';
import AgentCollaborationPanel from './components/AgentCollaborationPanel';
import EvaluationDashboard from './components/EvaluationDashboard';
import HistoryAuditPanel from './components/HistoryAuditPanel';

export default function App() {
  const [sessionId, setSessionId] = useState('default');
  const [activeTab, setActiveTab] = useState('workbench');
  const [workspace, setWorkspace] = useState(null);
  const [health, setHealth] = useState(null);
  const [loading, setLoading] = useState(false);
  const [errorMsg, setErrorMsg] = useState(null);
  const [conventionalMode, setConventionalMode] = useState(false);

  const [vizView, setVizView] = useState('pca2d'); // 'pca2d' | 'axes2d' | 'pca3d'
  const [axisX, setAxisX] = useState('Positivity');
  const [axisY, setAxisY] = useState('Formality');

  const [manualConfig, setManualConfig] = useState({
    method: 'contrastive',
    sourceLabel: 'Casual Conversational',
    targetLabel: 'Academic Formal',
    alpha: 0.45,
  });
  const [previewData, setPreviewData] = useState(null);
  const [elapsedSec, setElapsedSec] = useState(0);

  // Task stopwatch timer
  useEffect(() => {
    const timer = setInterval(() => {
      setElapsedSec((s) => s + 1);
    }, 1000);
    return () => clearInterval(timer);
  }, [sessionId]);

  const loadInitial = async (sid) => {
    setLoading(true);
    setErrorMsg(null);
    try {
      const [h, ws] = await Promise.all([api.health(), api.getWorkspace(sid)]);
      setHealth(h);
      if (!ws.current_snapshot) {
        // Seed initial workspace demo input cleanly using real embedding model
        const seeded = await api.embedInput(
          sid,
          'Hey bro this bug is super annoying and totally broken!!',
          !conventionalMode,
          'Academic Formal'
        );
        setWorkspace(seeded);
      } else {
        setWorkspace(ws);
      }
    } catch (err) {
      setErrorMsg(err.message || 'Failed to connect to backend API.');
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    loadInitial(sessionId);
  }, [sessionId]);

  const runAction = async (fn) => {
    setLoading(true);
    setErrorMsg(null);
    try {
      const result = await fn();
      return result;
    } catch (err) {
      setErrorMsg(err.message || 'Operation failed');
      return null;
    } finally {
      setLoading(false);
    }
  };

  const handleEmbed = async (text, goalHint) => {
    setPreviewData(null);
    const ws = await runAction(() => api.embedInput(sessionId, text, !conventionalMode, goalHint));
    if (ws) setWorkspace(ws);
  };

  const handleAddConcept = async (label, text, category) => {
    const ws = await runAction(() => api.addConcept(sessionId, label, text, category));
    if (ws) setWorkspace(ws);
  };

  const handleManualPreview = async () => {
    const res = await runAction(() =>
      api.manualSteer(
        sessionId,
        manualConfig.method,
        manualConfig.sourceLabel,
        manualConfig.targetLabel,
        manualConfig.alpha,
        true
      )
    );
    if (res?.preview_only) setPreviewData(res);
  };

  const handleManualApply = async () => {
    const res = await runAction(() =>
      api.manualSteer(
        sessionId,
        manualConfig.method,
        manualConfig.sourceLabel,
        manualConfig.targetLabel,
        manualConfig.alpha,
        false
      )
    );
    if (res?.workspace) {
      setWorkspace(res.workspace);
      setPreviewData(null);
    }
  };

  const handleDecideProposal = async (proposalId, decision, modifiedAlpha, feedbackNote) => {
    setPreviewData(null);
    const ws = await runAction(() =>
      api.decideProposal(sessionId, proposalId, decision, modifiedAlpha, feedbackNote)
    );
    if (ws) setWorkspace(ws);
  };

  const handleRefreshProposals = async (goalHint) => {
    const ws = await runAction(() => api.refreshProposals(sessionId, workspace?.active_text, goalHint));
    if (ws) setWorkspace(ws);
  };

  const handleFeedback = async (directionKey, rating, tag, note) => {
    const ws = await runAction(() => api.submitFeedback(sessionId, directionKey, rating, tag, note));
    if (ws) setWorkspace(ws);
  };

  const handlePauseToggle = async () => {
    const ws = await runAction(() =>
      workspace?.is_paused ? api.resumeAgents(sessionId) : api.pauseAgents(sessionId)
    );
    if (ws) setWorkspace(ws);
  };

  const handleUndo = async () => {
    setPreviewData(null);
    const ws = await runAction(() => api.undo(sessionId));
    if (ws) setWorkspace(ws);
  };

  const handleRedo = async () => {
    setPreviewData(null);
    const ws = await runAction(() => api.redo(sessionId));
    if (ws) setWorkspace(ws);
  };

  const handleNewSession = () => {
    setPreviewData(null);
    setElapsedSec(0);
    setSessionId(`session_${Date.now().toString(36)}`);
  };

  return (
    <div className="min-h-screen bg-slate-950 text-slate-100 flex flex-col">
      <HeaderBar
        activeTab={activeTab}
        setActiveTab={setActiveTab}
        workspace={workspace}
        health={health}
        conventionalMode={conventionalMode}
        setConventionalMode={setConventionalMode}
        onPauseToggle={handlePauseToggle}
        onUndo={handleUndo}
        onRedo={handleRedo}
        onNewSession={handleNewSession}
        elapsedSec={elapsedSec}
        loading={loading}
      />

      {errorMsg && (
        <div className="max-w-[1720px] w-full mx-auto px-4 pt-3">
          <div className="rounded-xl bg-rose-950/80 border border-rose-700 px-4 py-2 text-xs text-rose-200 flex items-center justify-between">
            <span>{errorMsg}</span>
            <button onClick={() => setErrorMsg(null)} className="text-rose-300 hover:text-white font-bold">
              Dismiss
            </button>
          </div>
        </div>
      )}

      <main className="flex-1 max-w-[1720px] w-full mx-auto p-4">
        {activeTab === 'workbench' && (
          <div
            className={`grid gap-4 items-start ${
              conventionalMode
                ? 'grid-cols-1 lg:grid-cols-12'
                : 'grid-cols-1 xl:grid-cols-12'
            }`}
          >
            {/* Left Column: Input, Manual Steering & Axis Profile */}
            <div className={conventionalMode ? 'lg:col-span-4' : 'xl:col-span-3'}>
              <InputAndSteeringPanel
                workspace={workspace}
                conventionalMode={conventionalMode}
                onEmbed={handleEmbed}
                onAddConcept={handleAddConcept}
                manualConfig={manualConfig}
                setManualConfig={setManualConfig}
                onManualPreview={handleManualPreview}
                onManualApply={handleManualApply}
                previewData={previewData}
                loading={loading}
              />
            </div>

            {/* Center Column: Semantic Space Visualizer + Before/After Comparison */}
            <div className={`${conventionalMode ? 'lg:col-span-8' : 'xl:col-span-5'} space-y-4`}>
              <div className="rounded-2xl bg-slate-900/80 border border-slate-800 p-4 shadow-xl space-y-3">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div>
                    <h2 className="text-xs font-semibold uppercase tracking-wider text-white flex items-center gap-1.5">
                      <Compass className="w-4 h-4 text-cyan-400" />
                      Semantic Embedding Space Visualizer
                    </h2>
                    <p className="text-[11px] text-slate-400 mt-0.5 truncate max-w-md">
                      Active text: <span className="text-slate-200 font-medium">"{workspace?.active_text || '—'}"</span>
                    </p>
                  </div>

                  {/* 2D PCA / Semantic Axes / 3D Switcher */}
                  <div className="flex items-center gap-1 bg-slate-950 p-1 rounded-xl border border-slate-800">
                    {[
                      { id: 'pca2d', label: '2D PCA', icon: Compass },
                      { id: 'axes2d', label: 'Semantic Axes', icon: Layers },
                      { id: 'pca3d', label: '3D Space', icon: Box },
                    ].map(({ id, label, icon: Icon }) => (
                      <button
                        key={id}
                        type="button"
                        onClick={() => setVizView(id)}
                        className={`flex items-center gap-1 px-2.5 py-1 rounded-lg text-[11px] font-medium transition-all ${
                          vizView === id
                            ? 'bg-cyan-500/20 text-cyan-300 border border-cyan-500/40'
                            : 'text-slate-400 hover:text-slate-200 border border-transparent'
                        }`}
                      >
                        <Icon className="w-3 h-3" />
                        <span>{label}</span>
                      </button>
                    ))}
                  </div>
                </div>

                {vizView === 'pca3d' ? (
                  <SemanticVisualizer3D
                    workspace={workspace}
                    previewData={previewData}
                    onSelectTarget={(lbl) => setManualConfig((prev) => ({ ...prev, targetLabel: lbl }))}
                  />
                ) : (
                  <SemanticVisualizer2D
                    workspace={workspace}
                    previewData={previewData}
                    projectionMode={vizView}
                    axisX={axisX}
                    axisY={axisY}
                    setAxisX={setAxisX}
                    setAxisY={setAxisY}
                    selectedTargetLabel={manualConfig.targetLabel}
                    onSelectTarget={(lbl) => setManualConfig((prev) => ({ ...prev, targetLabel: lbl }))}
                  />
                )}
              </div>

              <BeforeAfterComparison workspace={workspace} />
            </div>

            {/* Right Column: Integrated HAI Multi-Agent Submodule */}
            {!conventionalMode && (
              <div className="xl:col-span-4">
                <AgentCollaborationPanel
                  workspace={workspace}
                  onDecideProposal={handleDecideProposal}
                  onRefreshProposals={handleRefreshProposals}
                  onFeedback={handleFeedback}
                  loading={loading}
                />
              </div>
            )}
          </div>
        )}

        {activeTab === 'evaluation' && (
          <EvaluationDashboard
            sessionId={sessionId}
            elapsedSec={elapsedSec}
            conventionalMode={conventionalMode}
          />
        )}

        {activeTab === 'history' && (
          <HistoryAuditPanel
            workspace={workspace}
            onUndo={handleUndo}
            onRedo={handleRedo}
            loading={loading}
          />
        )}
      </main>
    </div>
  );
}
