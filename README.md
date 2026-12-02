# QuickSim

**High-Throughput Dark-Store Monte Carlo SLA Simulator, Calibrated ML Surrogate & MILP Rider Rebalancer**

QuickSim models quick-commerce dark-store fulfillment across real-world high-traffic urban topologies (**Bengaluru**, **Chennai**, and **Mumbai** — 16 GPS-pinned hubs per city segregated into `CBD / Tech Corridor`, `Dense Residential`, and `Outer Arterial`), combining:
1. **Numba `@njit(parallel=True)` Monte Carlo Engine** (`10k–500k+` stochastic order-hour paths) with deterministic SplitMix64 per-path seeding, inhomogeneous Poisson arrivals, Gamma prep queues, correlated LogNormal rain/traffic shocks, and `uniform` / `cbd_hotspot` shock profiles.
2. **Distilled ML Surrogate & Explainability**: LightGBM breach-risk surrogate calibrated via 5-fold scenario-grouped out-of-fold `ShrunkIsotonicCalibrator` (`GroupShuffleSplit` + `GroupKFold` to prevent scenario leakage), a monotonic PyTorch Quantile Neural Network (`P10 / P50 / P90 / P99` ETA via Pinball Loss), live **SHAP** risk drivers, **PSI / KS-test** feature drift detection, and **MLflow** experiment tracking. *(Note: trained on synthetic Monte Carlo rollouts as a fast interactive UI surrogate, not on historical real-world order logs.)*
3. **MILP Fleet Rebalancer**: Exact Mixed-Integer Linear Program (`scipy.optimize.milp` / HiGHS) over smooth Common-Random-Numbers (CRN) Numba zone curves and Haversine road travel times, reallocating riders within transfer budgets and capacity bounds to minimize expected SLA breaches.
4. **Async FastAPI + Redis Streams + WebSockets + Next.js Command Center**: Real-time chunked progress streaming, `asyncio.to_thread` offloading for CPU-bound inference/MILP, Prometheus `/metrics`, PostgreSQL/SQLite persistence, and an interactive dark-mode OpenStreetMap Leaflet geo-risk UI.

---

## Architecture

```mermaid
flowchart LR
    Web["Next.js 15 + Leaflet OSM UI<br/>Command Center / Benchmarks / Optimizer"]
    API["FastAPI Service<br/>REST + WS /ws/simulations/{id} + /metrics"]
    Redis["Redis<br/>Streams Queue & Pub/Sub"]
    Worker["Numba MC Worker<br/>@njit(parallel=True) Chunked Rollouts"]
    DB["PostgreSQL / SQLite<br/>Runs, ZoneMetrics, Plans"]
    ML["Distilled Surrogate & MILP<br/>LightGBM + PyTorch Quantiles + SHAP + HiGHS"]
    MLflow["MLflow Tracking<br/>ECE / Brier / Pinball"]

    Web -->|REST & WS| API
    API -->|XADD| Redis
    API -->|to_thread Predict / Optimize| ML
    API -->|Read / Write| DB
    Redis -->|XREADGROUP| Worker
    Worker -->|Progress Pub/Sub| Redis
    Worker -->|Persist Metrics| DB
    ML -->|Log Artifacts| MLflow
```

---

## Quickstart

### 1. Full Stack with Docker Compose

```bash
cp .env.example .env
docker compose up --build
```

- **Frontend Command Center (Geo Map):** http://localhost:3000
- **MILP Optimizer:** http://localhost:3000/optimizer
- **Benchmarks & ML Calibration:** http://localhost:3000/benchmarks
- **FastAPI Docs (Swagger):** http://localhost:8000/docs
- **Prometheus Metrics:** http://localhost:8000/metrics
- **MLflow Tracking UI:** http://127.0.0.1:5000

### 2. Local Development (SQLite + Local Asyncio Fallback)

```bash
cd backend
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install -e ".[dev]"
uvicorn app.main:app --reload --port 8000

# Frontend (new terminal)
cd frontend
npm install
npm run dev
```

---

## Benchmarks, Training, Load Testing & CI

```bash
make sim-bench   # Naive Python vs. Numba parallel benchmark (10k / 100k / 500k paths)
make train       # Train distilled surrogate (MLflow) + 3-city MC-verified MILP evaluation
make test        # Run pytest suite (12 tests)
make lint        # ruff check . + mypy app + tsc + next lint
make load-test   # Locust RPS & p95/p99 latency benchmark
```

### Measured Benchmark Results

#### 1. Naive Python vs. Numba `@njit(parallel=True)` (`scripts/run_benchmarks.py --naive-cap 10000`)

| Monte Carlo Paths | Naive Python (ms) | Numba Parallel (ms) | Speedup | Naive SLA Breach | Numba SLA Breach |
|---:|---:|---:|---:|---:|---:|
| 10,000 | 56,039.3 *(direct)* | 280.5 | **199.8x** | 64.44% | 64.55% |
| 100,000 | 559,158.5\* | 2,851.0 | **196.1x** | 64.44% | 64.55% |
| 500,000 | 2,807,624.0\* | 14,521.2 | **193.3x** | 64.44% | 64.53% |

*\*100k and 500k Naive runtimes linearly scaled from the directly measured 10,000-path Naive baseline.*

#### 2. Distilled ML Surrogate & 3-City MILP Evaluation (`scripts/evaluate_e2e.py`, MLflow Run `c845010e3f754dbaaf4b2d6a79b45f83`)
- **Surrogate (`3,840` scenario-grouped rollouts across Bengaluru, Chennai, Mumbai):**
  - `ECE`: `0.0086 -> 0.0033` | `Brier`: `0.00114 -> 0.00112` | `PyTorch Pinball Loss`: `0.1309`
- **MC-Verified MILP Rebalancing (`max_moves = 24`, fleet conserved):**
  - `uniform_moderate_peak` (`0.25` rain, `1.25x` surge, `0.10` dropout):
    - **Bengaluru:** `53.11% -> 45.68%` (**-13.98%**, `94.5` orders/hr saved)
    - **Chennai:** `51.14% -> 44.55%` (**-12.87%**, `82.6` orders/hr saved)
    - **Mumbai:** `47.31% -> 40.72%` (**-13.93%**, `82.8` orders/hr saved)
  - `cbd_hotspot_peak` (`0.20` rain, `1.45x` surge, `0.12` dropout):
    - **Bengaluru:** `50.88% -> 43.53%` (**-14.44%**, `91.2` orders/hr saved)
    - **Chennai:** `48.11% -> 41.63%` (**-13.48%**, `79.1` orders/hr saved)
    - **Mumbai:** `44.21% -> 36.80%` (**-16.76%**, `91.0` orders/hr saved)

#### 3. Locust Load Tests (`load_tests/locustfile.py`, 20 concurrent users, 20s headless against Docker API)

**Interactive API Profile (`--tags interactive` — `/health`, `/cities`, `/topology`, `/model/metrics`, `/predict/sla`, `/simulations`):**
- **Aggregate:** `990` requests in `20s`, **`0.00%` failures**, **`51.18 RPS`**, **`p50 = 12 ms`**, **`p95 = 130 ms`**, **`p99 = 240 ms`**
- **Endpoint Latencies (p50 / p95 / p99):**
  - `GET /api/v1/topology` *(cached)*: `4 ms` / `18 ms` / `48 ms`
  - `GET /api/v1/model/metrics`: `4 ms` / `24 ms` / `70 ms`
  - `GET /health`: `6 ms` / `24 ms` / `68 ms`
  - `GET /api/v1/simulations/{run_id}`: `13 ms` / `48 ms` / `110 ms`
  - `POST /api/v1/predict/sla` *(LightGBM + PyTorch + SHAP)*: `86 ms` / `180 ms` / `240 ms`
  - `POST /api/v1/simulations` *(Postgres + Redis XADD)*: `86 ms` / `1,500 ms` / `2,100 ms`

**Mixed Compute Profile (all tags including CPU-heavy `POST /api/v1/optimize/rebalance`):**
- **Aggregate:** `218` requests in `20s`, **`0.00%` failures**, **`11.33 RPS`**, **`p50 = 130 ms`**, **`p95 = 4,200 ms`** *(single-worker CPU contention from concurrent Numba CRN + MILP solves)*
