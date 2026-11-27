# VectorSteer HAI: Embedding Model with Vector Steering, Semantic Space Visualizer & Human-Agent Interaction

An interactive semantic embedding exploration and steering platform powered by `sentence-transformers/all-MiniLM-L6-v2`, NumPy vector arithmetic, PCA 2D/3D dimensionality reduction, SQLite persistence, and a deeply integrated **Human-Agent Interaction (HAI)** 4-agent submodule.

## Architecture

### Main Project (`backend/app/embedding_engine.py`, `backend/app/steering_engine.py`, `frontend/src/components/SemanticVisualizer*.jsx`)
- **Real Embedding Engine**: Generates L2-normalized 384-dimensional embeddings via `sentence-transformers/all-MiniLM-L6-v2`.
- **Curated & Extensible Corpus**: 37 rich semantic anchor concepts across 6 domains plus custom concept injection.
- **Interpretable Semantic Axes**: 6 computed semantic axis projections (`Positivity`, `Formality`, `Technicality`, `Abstraction`, `Urgency`, `Creativity`).
- **Vector Steering Engine**: Contrastive axis steering, target attraction, and orthogonal subspace removal with deterministic 2D/3D PCA projections and nearest-neighbor rank tracking.
- **Interactive 2D & 3D Visualizers**: Zoomable SVG PCA / Semantic Axis plot and interactive Three.js 3D WebGL manifold showing Before → After steering trajectories and live uncommitted vector previews.

### Integrated HAI Submodule (`backend/app/hai/`)
- **Agent 1 — Semantic Analysis Agent (`semantic_agent.py`)**: Inspects embedding clusters, nearest neighbors, and dominant semantic axes.
- **Agent 2 — Vector Steering Agent (`steering_agent.py`)**: Dry-runs candidate steering vectors, ranks proposals, explains expected shifts, and adapts weights from human feedback.
- **Agent 3 — Evaluation Agent (`evaluation_agent.py`)**: Runs pre-execution safety audits and post-execution fidelity, drift, and quality verification.
- **Agent 4 — Coordinator Agent (`coordinator.py`)**: Orchestrates inter-agent communication, enforces human approval before applying AI proposals, and manages Pause/Resume & Undo/Redo stacks.

## Quick Start

### 1. Start Backend (FastAPI)
```powershell
cd backend
pip install -r requirements.txt
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

### 2. Start Frontend (React + Vite + Tailwind)
```powershell
cd frontend
npm install
npm run dev
```

Or run both together via `start.ps1` from the repository root:
```powershell
powershell -ExecutionPolicy Bypass -File .\start.ps1
```

## Security & Configuration
- Copy `.env.example` to `.env` to customize `ALLOWED_ORIGINS` if needed.
- Runtime SQLite databases (`backend/data/`) and `.env` files are excluded via `.gitignore`.

## Running Tests
```powershell
cd backend
python -m pytest -v tests/test_hai_pipeline.py
```
