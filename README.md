# Offside XI

> Fantasy Premier League decision engine — ML predictions + ILP squad optimisation, served through a React frontend.

**Live demo:** https://offside-xi.vercel.app/  
**Backend:** https://offside-xi-backend.onrender.com/

---

## Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Architecture](#architecture)
- [ML Pipeline](#ml-pipeline)
- [ILP Optimiser](#ilp-optimiser)
- [Tech Stack](#tech-stack)
- [Project Structure](#project-structure)
- [Getting Started](#getting-started)
- [Environment Variables](#environment-variables)
- [API Reference](#api-reference)
- [Deployment](#deployment)
- [Model Retraining](#model-retraining)

---

## Overview

Offside XI pulls live data from the official FPL API, engineers per-player rolling features, trains a LightGBM model to predict next-gameweek points, and runs an Integer Linear Programming optimiser to build the highest-scoring squad within budget. The result is served through a FastAPI backend to a React frontend.

The model achieved **MAE 1.021** against a baseline of 1.563 (34.7% improvement). In GW27 it selected a squad that scored **52 points** against the global FPL average of 45.

---

## Features

- **Top Picks** — ranked ML predictions for every active FPL player, filterable by position and price
- **Optimal Squad** — ILP-generated 15-man squad within any £80–100m budget
- **Transfer Planner** — loads your live FPL squad by Team ID and suggests hit-aware transfers
- **Challenge the Model** — swap players from the AI squad before deadline; scoring resolves after the GW
- **Model Insights** — feature importances, model comparison table, validation MAE
- **India FC** — ISL standings/scorers, community join form, quiz, and FSL survey data

---

## Architecture

```
FPL API (public)
    │
    ▼
FastAPI backend (Render)
    ├── Feature engineering  →  LightGBM inference
    ├── ILP optimiser (PuLP/CBC)
    ├── MongoDB Atlas  ─────────  predictions cache
    │                            squad snapshots
    │                            user auth + history
    │                            community members
    └── REST API
          │
          ▼
    React frontend (Vercel)
```

The prediction pipeline runs on-demand for `/api/players` and on a weekly cron via GitHub Actions (`retrain.yml`). Squad snapshots are written to MongoDB before each GW deadline and are immutable thereafter, so the "Challenge the Model" feature scores fairly regardless of when the GW ends.

---

## ML Pipeline

### Features

| Feature | Description |
|---|---|
| `avg_pts_last3` | Rolling 3-GW average points |
| `avg_pts_last5` | Rolling 5-GW average points |
| `form_trend` | `avg_pts_last3 − avg_pts_last5` |
| `avg_minutes_last3` | Rolling 3-GW average minutes played |
| `avg_xgi_last3` | Rolling 3-GW expected goal involvements |
| `avg_ict_last3` | Rolling 3-GW ICT index |
| `avg_bps_last3` | Rolling 3-GW bonus point system score |
| `is_home` | Home fixture flag |
| `value` | Player price in tenths (55 = £5.5m) |
| `avg_fixture_difficulty` | Average FDR for next 3 fixtures |

All rolling features use `.shift(1)` before the rolling window to prevent data leakage.

### Training

- **Dataset:** 20,703 rows — 817 players across 26+ gameweeks
- **Split:** 80/20 train/test
- **Tuning:** Optuna, 50 Bayesian trials

### Results

| Model | MAE | vs Baseline |
|---|---|---|
| Baseline (mean) | 1.563 | — |
| Linear Regression | 1.053 | −32.6% |
| Random Forest | 1.052 | −32.7% |
| LightGBM (tuned) | **1.021** | **−34.7%** |
| Validation MAE (GW23–27) | 0.865 | — |

### Best Hyperparameters

```
n_estimators: 457
learning_rate: 0.0154
num_leaves: 45
min_child_samples: 36
subsample: 0.963
colsample_bytree: 0.809
```

---

## ILP Optimiser

Two-phase integer linear programme via PuLP + CBC solver.

**Phase 1 — 15-man squad**

- Maximise total `predicted_pts`
- Budget ≤ £100m
- Exactly 2 GK, 5 DEF, 5 MID, 3 FWD
- Max 3 players from any single club
- At least one GK priced ≤ £4.0m

**Phase 2 — Starting XI**

- Second ILP pass on the 15-man output
- Picks best 11 within valid formation (1 GK, 3–5 DEF, 3–5 MID, 1–3 FWD)
- Captain = highest `predicted_pts` starter (×2 points)

**Transfer optimiser** adds binary transfer-in/out variables and a hit-penalty term (`−4 × max(0, transfers − free_transfers)`) to the objective.

---

## Tech Stack

| Layer | Technology |
|---|---|
| Frontend | React 18, Vite, deployed on Vercel |
| Backend | FastAPI, Python 3.11, deployed on Render |
| Database | MongoDB Atlas (free tier) |
| ML | LightGBM 4.5, Optuna, scikit-learn |
| Optimisation | PuLP 2.9 + CBC |
| Auth | JWT (python-jose), bcrypt (passlib) |
| Scheduling | GitHub Actions (weekly cron) |
| Uptime | UptimeRobot (pings `/api/health` every 5 min) |
| ISL data | API-Football v3 (1-hour in-memory cache) |

---

## Project Structure

```
├── fpl-app/
│   ├── backend/
│   │   └── main.py              # All FastAPI endpoints
│   └── frontend/
│       └── src/
│           ├── api/client.js        # Centralised API calls
│           ├── components/
│           │   ├── AppLayout.jsx    # Shell, topbar, nav, auth
│           │   ├── MainPitch.jsx    # My Squad / Challenge the Model
│           │   ├── PlayerPanel.jsx  # Slide-in player detail panel
│           │   ├── SidebarLeft.jsx  # PL table
│           │   └── SidebarRight.jsx # News + fixtures
│           ├── hooks/
│           │   ├── useAuth.jsx
│           │   └── useGameweek.js
│           └── pages/
│               ├── GameweekHub.jsx
│               ├── TopPicks.jsx
│               ├── OptimalSquad.jsx
│               ├── TransferPlanner.jsx
│               ├── ModelInsights.jsx
│               ├── IndianFootballCommunity.jsx
│               └── IndiaFootballQuiz.jsx
├── FPL_Pipeline_Fixed.ipynb     # Full ML pipeline (data → model → predictions)
├── requirements.txt
├── render.yaml
└── .github/
    └── workflows/
        └── retrain.yml          # Weekly prediction refresh
```

---

## Getting Started

### Prerequisites

- Python 3.11+
- Node.js 18+
- MongoDB Atlas URI (or local MongoDB)

### Backend

```bash
cd fpl-app/backend
pip install -r requirements.txt

# Required
export MONGO_URI="mongodb+srv://..."
export JWT_SECRET="your-secret"
export RETRAIN_SECRET="your-retrain-secret"

uvicorn main:app --reload --port 8000
```

The backend has a three-tier prediction fallback:

1. MongoDB `predictions_cache` (populated by `/api/retrain`)
2. `player_predictions.csv` on disk (generated by the notebook)
3. Live FPL API season averages (last resort — no ML inference)

To use the full ML model, run `FPL_Pipeline_Fixed.ipynb` first. This generates `fpl_model.pkl` and `player_predictions.csv`.

### Frontend

```bash
cd fpl-app/frontend
npm install

# Required
echo "VITE_API_URL=http://localhost:8000" > .env.local

npm run dev
```

---

## Environment Variables

| Variable | Where | Description |
|---|---|---|
| `MONGO_URI` | Render | MongoDB Atlas connection string |
| `JWT_SECRET` | Render | JWT signing key |
| `RETRAIN_SECRET` | Render + GitHub Actions | Protects `POST /api/retrain` |
| `VITE_API_URL` | Vercel | Backend URL for React |
| `API_FOOTBALL_KEY` | Render | API-Football v3 key for ISL data (optional) |

---

## API Reference

| Method | Endpoint | Description |
|---|---|---|
| GET | `/api/health` | Health check |
| GET | `/api/current-gw` | Current GW, deadline, finished flag |
| GET | `/api/players` | Filtered player predictions |
| GET | `/api/players/{id}` | Full player detail + GW history + fixtures |
| GET | `/api/model/insights` | Feature importances, MAE, comparison |
| POST | `/api/squad/optimize` | One-time ILP squad |
| POST | `/api/squad/snapshot/{gw}` | Create / return locked pre-deadline squad |
| GET | `/api/squad/snapshot/{gw}` | Read locked squad |
| GET | `/api/transfers/squad/{team_id}` | Fetch user's live FPL squad |
| POST | `/api/transfers/optimize` | Transfer optimisation |
| GET | `/api/fpl/news` | Injury/availability news |
| GET | `/api/fpl/fixtures` | Live GW fixtures |
| GET | `/api/pl/table` | Computed PL standings |
| GET | `/api/fpl/entry/{team_id}` | Overall rank + bank |
| GET | `/api/gw-points/{gw}` | Actual GW points for given player IDs |
| GET | `/api/predictions/status` | Cache health (source, timestamp, count) |
| POST | `/api/retrain` | Rebuild features + predictions, hot-swap cache |
| POST | `/api/auth/register` | Register |
| POST | `/api/auth/login` | Login, returns JWT |
| GET | `/api/user/profile` | Profile + challenge history |
| PUT | `/api/user/profile` | Update name, FPL Team ID |
| POST | `/api/user/challenge-state` | Save challenge squad |
| GET | `/api/user/challenge-state` | Load challenge squad |
| POST | `/api/user/challenge` | Save GW result |
| POST | `/api/community/join` | India FC community join |
| GET | `/api/community/count` | Community member count |
| GET | `/api/isl/standings` | ISL standings (API-Football) |
| GET | `/api/isl/top-scorers` | ISL top scorers (API-Football) |

Full request/response shapes are visible at `/docs` (FastAPI auto-generated Swagger UI).

---

## Deployment

### Backend (Render)

The `render.yaml` at the project root configures the web service. Set the five environment variables listed above in the Render dashboard.

Render's free tier sleeps after 15 minutes of inactivity. UptimeRobot is configured to ping `/api/health` every 5 minutes to keep it warm.

### Frontend (Vercel)

Connect the repository to Vercel, set `VITE_API_URL` to the Render backend URL, and deploy. No build configuration beyond the default Vite preset is needed.

---

## Model Retraining

Predictions are refreshed automatically every Thursday at 22:00 UTC via `.github/workflows/retrain.yml`. This timing catches midweek GW data before the weekend deadline.

The workflow calls `POST /api/retrain?secret=<RETRAIN_SECRET>`. The endpoint:

1. Fetches the last 5 completed GWs of live event data from the FPL API
2. Rebuilds rolling features for every player
3. Runs LightGBM inference using the saved `fpl_model.pkl`
4. Writes results to MongoDB `predictions_cache`
5. Hot-swaps the in-memory prediction cache — no restart required

To trigger a manual retrain:

```bash
curl -X POST "https://offside-xi-backend.onrender.com/api/retrain?secret=YOUR_SECRET"
```

To retrain the underlying model (not just predictions), re-run `FPL_Pipeline_Fixed.ipynb` and redeploy `fpl_model.pkl`.
