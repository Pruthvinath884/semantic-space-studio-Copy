import React, { useMemo, useState } from 'react';
import { Maximize2, RotateCcw, ZoomIn, ZoomOut } from 'lucide-react';

const CATEGORY_COLORS = {
  'Emotion & Sentiment': '#f43f5e',
  'Tone & Formality': '#a855f7',
  'Technology & AI': '#06b6d4',
  'Nature & Biology': '#10b981',
  'Philosophy & Abstraction': '#f59e0b',
  'Business & Action': '#3b82f6',
  'Custom Concepts': '#ec4899',
};

export default function SemanticVisualizer2D({
  workspace,
  previewData,
  projectionMode, // 'pca2d' | 'axes2d'
  axisX,
  axisY,
  setAxisX,
  setAxisY,
  onSelectTarget,
  selectedTargetLabel,
}) {
  const [zoom, setZoom] = useState(1);
  const [pan, setPan] = useState({ x: 0, y: 0 });
  const [dragging, setDragging] = useState(false);
  const [dragStart, setDragStart] = useState({ x: 0, y: 0 });
  const [hoveredNode, setHoveredNode] = useState(null);

  const corpus = workspace?.corpus || [];
  const axisNames = workspace?.axis_names || [
    'Positivity',
    'Formality',
    'Technicality',
    'Abstraction',
    'Urgency',
    'Creativity',
  ];
  const pcaVar = workspace?.pca_explained_variance || [0, 0, 0];

  const currentSnap = workspace?.current_snapshot;
  const prevSnap = workspace?.previous_snapshot;
  const baseSnap = workspace?.base_snapshot;
  const previewSnap = previewData?.preview_snapshot || null;

  const getXY = (item) => {
    if (!item) return [0, 0];
    if (projectionMode === 'axes2d') {
      return [
        item.semantic_axes?.[axisX] ?? 0,
        item.semantic_axes?.[axisY] ?? 0,
      ];
    }
    return [item.coords_3d?.[0] ?? 0, item.coords_3d?.[1] ?? 0];
  };

  // Calculate normalized view bounds
  const { points, bounds } = useMemo(() => {
    const allPts = corpus.map((c) => {
      const [x, y] = getXY(c);
      return { ...c, x, y };
    });

    const special = [];
    if (baseSnap) special.push({ kind: 'base', snap: baseSnap });
    if (prevSnap) special.push({ kind: 'prev', snap: prevSnap });
    if (currentSnap) special.push({ kind: 'current', snap: currentSnap });
    if (previewSnap) special.push({ kind: 'preview', snap: previewSnap });

    const xs = allPts.map((p) => p.x);
    const ys = allPts.map((p) => p.y);
    special.forEach(({ snap }) => {
      const [sx, sy] = getXY(snap);
      xs.push(sx);
      ys.push(sy);
    });

    const minX = xs.length ? Math.min(...xs) : -0.6;
    const maxX = xs.length ? Math.max(...xs) : 0.6;
    const minY = ys.length ? Math.min(...ys) : -0.6;
    const maxY = ys.length ? Math.max(...ys) : 0.6;

    const padX = Math.max(0.12, (maxX - minX) * 0.16);
    const padY = Math.max(0.12, (maxY - minY) * 0.16);

    return {
      points: allPts,
      bounds: {
        minX: minX - padX,
        maxX: maxX + padX,
        minY: minY - padY,
        maxY: maxY + padY,
      },
    };
  }, [corpus, baseSnap, prevSnap, currentSnap, previewSnap, projectionMode, axisX, axisY]);

  const W = 760;
  const H = 460;
  const toSvg = (x, y) => {
    const nx = (x - bounds.minX) / Math.max(1e-6, bounds.maxX - bounds.minX);
    const ny = (y - bounds.minY) / Math.max(1e-6, bounds.maxY - bounds.minY);
    const cx = nx * W;
    const cy = H - ny * H;
    return [
      (cx - W / 2) * zoom + W / 2 + pan.x,
      (cy - H / 2) * zoom + H / 2 + pan.y,
    ];
  };

  const neighborIds = new Set((currentSnap?.neighbors || []).slice(0, 5).map((n) => n.id));

  const currPos = currentSnap ? toSvg(...getXY(currentSnap)) : null;
  const prevPos = prevSnap ? toSvg(...getXY(prevSnap)) : null;
  const basePos = baseSnap ? toSvg(...getXY(baseSnap)) : null;
  const previewPos = previewSnap ? toSvg(...getXY(previewSnap)) : null;

  const originPos = toSvg(0, 0);

  return (
    <div className="relative flex flex-col gap-2">
      {/* Sub-toolbar for semantic axes & zoom */}
      <div className="flex flex-wrap items-center justify-between gap-2 text-[11px]">
        {projectionMode === 'axes2d' ? (
          <div className="flex items-center gap-2">
            <span className="text-slate-400">X-Axis:</span>
            <select
              value={axisX}
              onChange={(e) => setAxisX(e.target.value)}
              className="rounded-lg bg-slate-950 border border-slate-700 px-2 py-1 text-slate-200"
            >
              {axisNames.map((a) => (
                <option key={a} value={a}>
                  {a}
                </option>
              ))}
            </select>
            <span className="text-slate-400">Y-Axis:</span>
            <select
              value={axisY}
              onChange={(e) => setAxisY(e.target.value)}
              className="rounded-lg bg-slate-950 border border-slate-700 px-2 py-1 text-slate-200"
            >
              {axisNames.map((a) => (
                <option key={a} value={a}>
                  {a}
                </option>
              ))}
            </select>
          </div>
        ) : (
          <div className="text-slate-400 font-mono">
            PCA Basis Variance: PC1 {(pcaVar[0] * 100).toFixed(1)}% · PC2 {(pcaVar[1] * 100).toFixed(1)}%
          </div>
        )}

        <div className="flex items-center gap-1">
          <button
            type="button"
            onClick={() => setZoom((z) => Math.min(3.5, z + 0.25))}
            className="p-1.5 rounded-lg bg-slate-950 border border-slate-800 text-slate-300 hover:text-white"
            title="Zoom in"
          >
            <ZoomIn className="w-3.5 h-3.5" />
          </button>
          <button
            type="button"
            onClick={() => setZoom((z) => Math.max(0.6, z - 0.25))}
            className="p-1.5 rounded-lg bg-slate-950 border border-slate-800 text-slate-300 hover:text-white"
            title="Zoom out"
          >
            <ZoomOut className="w-3.5 h-3.5" />
          </button>
          <button
            type="button"
            onClick={() => {
              setZoom(1);
              setPan({ x: 0, y: 0 });
            }}
            className="p-1.5 rounded-lg bg-slate-950 border border-slate-800 text-slate-300 hover:text-white"
            title="Reset viewport"
          >
            <RotateCcw className="w-3.5 h-3.5" />
          </button>
        </div>
      </div>

      {/* Main SVG Interactive Plot */}
      <div
        className="relative rounded-2xl bg-slate-950 border border-slate-800 overflow-hidden select-none cursor-grab active:cursor-grabbing"
        onMouseDown={(e) => {
          setDragging(true);
          setDragStart({ x: e.clientX - pan.x, y: e.clientY - pan.y });
        }}
        onMouseMove={(e) => {
          if (!dragging) return;
          setPan({ x: e.clientX - dragStart.x, y: e.clientY - dragStart.y });
        }}
        onMouseUp={() => setDragging(false)}
        onMouseLeave={() => setDragging(false)}
      >
        <svg viewBox={`0 0 ${W} ${H}`} className="w-full h-[430px] block">
          <defs>
            <marker id="arrow-cyan" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
              <path d="M 0 1 L 10 5 L 0 9 z" fill="#22d3ee" />
            </marker>
            <marker id="arrow-amber" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
              <path d="M 0 1 L 10 5 L 0 9 z" fill="#fbbf24" />
            </marker>
            <radialGradient id="glow-cyan" cx="50%" cy="50%" r="50%">
              <stop offset="0%" stopColor="#22d3ee" stopOpacity="0.45" />
              <stop offset="100%" stopColor="#22d3ee" stopOpacity="0" />
            </radialGradient>
          </defs>

          {/* Subtle Grid */}
          {[0.2, 0.4, 0.6, 0.8].map((t) => (
            <React.Fragment key={t}>
              <line x1={W * t} y1={0} x2={W * t} y2={H} stroke="#1e293b" strokeWidth="1" strokeDasharray="3 4" />
              <line x1={0} y1={H * t} x2={W} y2={H * t} stroke="#1e293b" strokeWidth="1" strokeDasharray="3 4" />
            </React.Fragment>
          ))}

          {/* Origin crosshairs */}
          <line x1={originPos[0]} y1={0} x2={originPos[0]} y2={H} stroke="#334155" strokeWidth="1" />
          <line x1={0} y1={originPos[1]} x2={W} y2={originPos[1]} stroke="#334155" strokeWidth="1" />

          {/* Axis Labels */}
          <text x={W - 14} y={Math.max(20, Math.min(H - 12, originPos[1] - 8))} textAnchor="end" fill="#64748b" fontSize="11" fontFamily="monospace">
            {projectionMode === 'axes2d' ? `${axisX} (+)` : 'PC1 (+)'}
          </text>
          <text x={Math.max(14, Math.min(W - 80, originPos[0] + 8))} y={18} fill="#64748b" fontSize="11" fontFamily="monospace">
            {projectionMode === 'axes2d' ? `${axisY} (+)` : 'PC2 (+)'}
          </text>

          {/* Nearest-neighbor connection threads from active vector */}
          {currPos &&
            points
              .filter((p) => neighborIds.has(p.id))
              .map((p) => {
                const [px, py] = toSvg(p.x, p.y);
                return (
                  <line
                    key={`nn-${p.id}`}
                    x1={currPos[0]}
                    y1={currPos[1]}
                    x2={px}
                    y2={py}
                    stroke="#22d3ee"
                    strokeOpacity="0.28"
                    strokeWidth="1.3"
                    strokeDasharray="4 3"
                  />
                );
              })}

          {/* Corpus Concept Nodes */}
          {points.map((p) => {
            const [sx, sy] = toSvg(p.x, p.y);
            const color = CATEGORY_COLORS[p.category] || '#94a3b8';
            const isNeighbor = neighborIds.has(p.id);
            const isTarget = selectedTargetLabel === p.label;

            return (
              <g
                key={p.id}
                className="cursor-pointer"
                onClick={(e) => {
                  e.stopPropagation();
                  onSelectTarget(p.label);
                }}
                onMouseEnter={() => setHoveredNode(p)}
                onMouseLeave={() => setHoveredNode(null)}
              >
                {isTarget && (
                  <circle cx={sx} cy={sy} r={13} fill="none" stroke="#f59e0b" strokeWidth="2" strokeDasharray="3 2" />
                )}
                {isNeighbor && (
                  <circle cx={sx} cy={sy} r={9.5} fill="none" stroke="#22d3ee" strokeOpacity="0.55" strokeWidth="1.5" />
                )}
                <circle
                  cx={sx}
                  cy={sy}
                  r={p.is_custom ? 6.5 : isNeighbor ? 5.5 : 4.5}
                  fill={color}
                  stroke="#020617"
                  strokeWidth="1.5"
                />
                <text
                  x={sx + 8}
                  y={sy + 3}
                  fill={isNeighbor || isTarget ? '#f8fafc' : '#94a3b8'}
                  fontSize={isNeighbor || isTarget ? '10.5' : '9.5'}
                  fontWeight={isNeighbor || isTarget ? '600' : '400'}
                  className="pointer-events-none"
                >
                  {p.label}
                </text>
              </g>
            );
          })}

          {/* Base / Previous Ghost Nodes & Steering Trajectory Arrow */}
          {basePos && prevPos && (Math.abs(basePos[0] - prevPos[0]) > 2 || Math.abs(basePos[1] - prevPos[1]) > 2) && (
            <g>
              <circle cx={basePos[0]} cy={basePos[1]} r={6} fill="#64748b" fillOpacity="0.4" stroke="#94a3b8" strokeDasharray="2 2" strokeWidth="1.5" />
              <text x={basePos[0] - 8} y={basePos[1] - 10} textAnchor="end" fill="#94a3b8" fontSize="10" fontWeight="600">
                Origin
              </text>
            </g>
          )}

          {prevPos && currPos && (
            <g>
              <circle cx={prevPos[0]} cy={prevPos[1]} r={7} fill="#0f172a" stroke="#94a3b8" strokeWidth="2" strokeDasharray="3 2" />
              <text x={prevPos[0] - 10} y={prevPos[1] + 15} textAnchor="middle" fill="#cbd5e1" fontSize="10" fontWeight="600">
                Before
              </text>
              <line
                x1={prevPos[0]}
                y1={prevPos[1]}
                x2={currPos[0]}
                y2={currPos[1]}
                stroke="#22d3ee"
                strokeWidth="2.5"
                markerEnd="url(#arrow-cyan)"
              />
            </g>
          )}

          {/* Live Manual Preview Trajectory */}
          {currPos && previewPos && (
            <g>
              <line
                x1={currPos[0]}
                y1={currPos[1]}
                x2={previewPos[0]}
                y2={previewPos[1]}
                stroke="#fbbf24"
                strokeWidth="2"
                strokeDasharray="5 3"
                markerEnd="url(#arrow-amber)"
              />
              <circle cx={previewPos[0]} cy={previewPos[1]} r={7.5} fill="#fbbf24" fillOpacity="0.35" stroke="#fbbf24" strokeWidth="2" />
              <text x={previewPos[0] + 11} y={previewPos[1] - 8} fill="#fcd34d" fontSize="10.5" fontWeight="700">
                Preview
              </text>
            </g>
          )}

          {/* Active Current Vector Marker */}
          {currPos && (
            <g>
              <circle cx={currPos[0]} cy={currPos[1]} r={24} fill="url(#glow-cyan)" />
              <circle cx={currPos[0]} cy={currPos[1]} r={8.5} fill="#22d3ee" stroke="#ffffff" strokeWidth="2.2" />
              <text x={currPos[0] + 12} y={currPos[1] - 10} fill="#67e8f9" fontSize="11" fontWeight="700">
                {prevPos ? 'After Steering' : 'Active Input'}
              </text>
            </g>
          )}
        </svg>

        {/* Hover Tooltip */}
        {hoveredNode && (
          <div className="absolute bottom-3 left-3 max-w-sm rounded-xl bg-slate-900/95 border border-slate-700 p-3 shadow-2xl pointer-events-none">
            <div className="flex items-center justify-between gap-2 mb-1">
              <span className="text-xs font-bold text-white">{hoveredNode.label}</span>
              <span
                className="text-[10px] px-2 py-0.5 rounded-full font-medium text-white"
                style={{ backgroundColor: CATEGORY_COLORS[hoveredNode.category] || '#475569' }}
              >
                {hoveredNode.category}
              </span>
            </div>
            <p className="text-[11px] text-slate-300 leading-snug mb-1.5">{hoveredNode.text}</p>
            <p className="text-[10px] font-mono text-cyan-400">
              Click node to select as Steering Target
            </p>
          </div>
        )}
      </div>

      {/* Category Color Legend */}
      <div className="flex flex-wrap items-center gap-x-3 gap-y-1 px-1">
        {Object.entries(CATEGORY_COLORS).map(([cat, col]) => (
          <div key={cat} className="flex items-center gap-1.5 text-[10.5px] text-slate-400">
            <span className="w-2.5 h-2.5 rounded-full inline-block" style={{ backgroundColor: col }} />
            <span>{cat}</span>
          </div>
        ))}
      </div>
    </div>
  );
}
