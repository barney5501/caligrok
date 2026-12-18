# Caligo

**Caligo** is an offline-first, deterministic, privacy-aware synthetic data platform built for software development, QA, integration testing, and data analysis across isolated environments.

## Core Capabilities (v0.1.0)

- **Three Modeling Modes (Unified Portable Format)**:
  - **Learn (Analyzer)**: Infers schemas, univariate marginals, multivariate dependencies, relational FKs, and nested structures from CSV or JSON.
  - **Design**: Declarative YAML/JSON model creation without source records.
  - **Hybrid**: Learn from data, inspect/edit the portable model, and save immutable revisions.
- **Faithful Statistical Modeling (per 10.12 Specification)**:
  - Continuous marginals fitted via `scipy.stats` (`normal`, `uniform`, `exponential`) using **Kolmogorov–Smirnov (KS)** and **Anderson–Darling (AD)** goodness-of-fit, falling back to **iterative Histogram-Based Sampling**.
  - **Continuous-on-Continuous**: **Gaussian Copula** (empirical rank-CDF -> latent normal -> PSD correlation matrix), including optional per-category correlation matrices.
  - **Discrete-on-Discrete**: **Conditional Probability Tables (CPT)**.
  - **Mixed (Continuous-on-Discrete)**: **Conditional Distributions** per category.
- **Deterministic Generation (Seed per Record)**:
  - SHA-256 + `numpy.random.SeedSequence` hierarchy enabling both deterministic batch generation and **stateless single-record generation by ID** (`record_id` + `seed`).
  - Safe AST-based hard constraint enforcement (no `eval()`) and conditional query filtering (e.g. `age_gt=40`).
- **Privacy & Security Basics**:
  - Configurable `PrivacyPolicy` profiles (`fidelity`, `balanced`, `privacy`): PII detection & synthetic semantic replacement, rare category bucketing (`__OTHER__`), outlier clipping + inward boundary shifting, and ephemeral Laplace perturbation.
  - **Model Sanitizer** pre-export audit (no pickle, no raw records, no secrets, digest verification).
- **Evaluation & Explainability Center**:
  - Evaluates statistical fidelity (KS, TVD, JSD, Correlation Matrix Error, Conditional Error, Coverage), privacy (Exact Match Rate, DCR Ratio, Outlier Leakage, empirical Singling-Out), and correctness (Determinism, Validity, Referential Integrity) with structured **Explainability Cards**.

## Quick Start

```bash
cd /workspace/Caligo
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

# Run unit & integration tests
pytest -v

# Start FastAPI server + offline Web UI
uvicorn caligo.api.app:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000/` for the minimal offline-first Web UI, or `http://127.0.0.1:8000/docs` for OpenAPI/Swagger documentation.

## Standalone Offline CLI

```bash
caligo analyze  --input sample.csv --output model.caligo.yaml --model-id demo --profile balanced
caligo validate --model model.caligo.yaml
caligo generate --model model.caligo.yaml --rows 100 --seed 42 --output synthetic.json
caligo evaluate --model model.caligo.yaml --source source.json --seed 42
```

## Key REST API Endpoints

### Versioned Management & Evaluation API (`/api/v1`)
- `GET  /api/v1/health` — Health check
- `GET  /api/v1/models` — List saved models
- `POST /api/v1/models/design` — Save designed model (JSON or YAML)
- `POST /api/v1/models/learn` — Learn model from CSV or JSON with `PrivacyPolicy`
- `GET  /api/v1/models/{model_id}` — Inspect model & sanitizer audit
- `GET  /api/v1/models/{model_id}/export?format=yaml|json` — Export portable artifact
- `POST /api/v1/models/import` — Safely import & validate portable artifact
- `POST /api/v1/models/{model_id}/validate` — Run Model Sanitizer
- `POST /api/v1/models/{model_id}/generate` — Deterministic batch generation
- `GET  /api/v1/models/{model_id}/entities/{entity}/record/{record_id}?seed=42` — Stateless record-by-ID
- `POST /api/v1/models/{model_id}/evaluate` — Evaluation & Explainability Cards
- `POST /api/v1/demo/bootstrap` — Load built-in relational + nested demo model

### Developer Mock API (per 10.12 Specification)
- `GET /entities` — List available entities
- `GET /entities/{id}/generate?size=100&seed=2260&age_gt=40` — Batch & conditional generation
- `GET /entities/{id}/record/{record_id}?seed=2260` — Stateless deterministic record
- `GET /entities/{id}/config` — Retrieve entity portable configuration

## Project Layout

See [`docs/DESIGN.md`](docs/DESIGN.md) for architecture notes, design decisions, assumptions, and the full 10.12 Specification traceability matrix.
