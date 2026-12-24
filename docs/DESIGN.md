# Caligo — Architecture, Design Decisions & Traceability Matrix

## 1. Architectural Overview

All Python source paths in this document are relative to `backend/`. The model registry (`data/models/`) and benchmarks (`benchmarks/`) remain at the repository root.

Caligo separates **source-environment analysis** from **target-environment generation** around a single declarative **Portable Model** (`.caligo.toml` / `.caligo.json`):

```
Source Data (CSV / JSON)
        │
        ▼
┌────────────────────┐      PrivacyPolicy (PII masking, clipping,
│  caligo.analyzer   │◄──── rare bucketing, ephemeral Laplace noise)
└────────┬───────────┘
         │  emits validated PortableModel (.caligo.toml)
         ▼
┌────────────────────┐
│  Model Sanitizer   │  (no raw records, no secrets, PSD check, SHA-256 digest)
└────────┬───────────┘
         │  portable artifact (offline transfer)
         ▼
┌────────────────────┐      GenerationPolicy (seed, counts, conditions)
│  caligo.generator  │◄──── 100% independent of source data
└────────┬───────────┘
         │
         ▼
┌────────────────────┐
│ caligo.evaluation  │  (PDF thresholds + Explainability Cards)
└────────────────────┘
```

All three interfaces — Python SDK, standalone CLI (`caligo.cli`), and FastAPI REST API + minimal Web UI (`caligo.api`, `caligo.web`) — invoke the exact same core modules without duplicating logic.

## 2. Key Design Decisions & Assumptions

1. **Algorithms Faithful to the 10.12 Detailed Specification PDF**:
   - Continuous marginals test `normal`, `uniform`, and `exponential` via `scipy.stats`, requiring both KS `<= 0.10` and Anderson–Darling `p >= 0.05`; otherwise, iterative **Histogram-Based Sampling** increases bin count (5 to 25) until KS `<= 0.08`.
   - All three relationship families from the PDF are implemented as first-class portable model dependencies: **Gaussian Copula** (with optional per-category correlation matrices), **Conditional Probability Tables (CPT)**, and **Conditional Distributions**.
2. **Stateless Determinism via `SeedSequence`**:
   - Seeds are derived via SHA-256 over `("caligo-v1", model_digest, entity, dataset_seed, record_index, subkey)` and fed to `numpy.random.PCG64(SeedSequence(...))`. Python's salted `hash()` is never used.
   - Because each record's RNG is keyed by its 1-based `record_index`, `generate_record(model, entity, record_id=k, seed=S)` reproduces the exact `k`-th record of `generate_dataset(..., seed=S)` without materializing records `1..k-1`.
3. **Safe Serialization & Constraint Evaluation**:
   - Portable models use Pydantic v2 with TOML (primary; stdlib `tomllib` + `tomli-w`) and JSON (secondary) only (never `pickle`). TOML has no null, so `None` fields are omitted on write (`exclude_none=True`) and restored from defaults on load; round trips preserve equality and `model_digest`.
   - Hard constraints are parsed and checked with a restricted Python AST whitelist (`caligo.core.constraints`); `eval()` is never used.
4. **Privacy Honesty**:
   - Ephemeral OS CSPRNG (`secrets.randbits(128)`) is used for Laplace perturbation during `learn` so noise seeds are never persisted in the exported model.
   - Documentation and Evaluation Cards explicitly note that per-statistic Laplace noise and empirical checks (Exact Match, DCR, Singling-Out) reduce disclosure risk but are **not** a formal end-to-end Differential Privacy guarantee.
5. **Minimal Offline Web UI (v0.1 Scope)**:
   - The 10.12 PDF envisions a React + TypeScript + NestJS web layer for the final full product. For this v0.1 Python/FastAPI build, we serve a zero-dependency vanilla HTML/CSS/JS SPA directly from FastAPI (`/`) with no external CDNs or Node build step, keeping the repo minimal, offline-first, and immediately runnable. A React frontend can consume the exact same `/api/v1/*` and `/entities/*` REST APIs later.

## 3. Traceability Matrix (10.12 PDF Specification → Implementation)

| Spec Requirement (10.12 PDF & System Spec) | Module(s) | Status |
|---|---|---|
| Continuous fitting: Normal, Uniform, Exponential via `scipy.stats` KS + AD | `caligo/analyzer/learner.py` | Implemented & Tested |
| Iterative Histogram-Based Sampling fallback | `caligo/analyzer/learner.py`, `caligo/generator/engine.py` | Implemented & Tested |
| Continuous-on-Continuous: Gaussian Copula (+ per-category matrices) | `caligo/analyzer/learner.py`, `caligo/generator/engine.py` | Implemented & Tested |
| Discrete-on-Discrete: Conditional Probability Tables (CPT) | `caligo/analyzer/learner.py`, `caligo/generator/engine.py` | Implemented & Tested |
| Mixed Continuous-on-Discrete: Conditional Distributions | `caligo/analyzer/learner.py`, `caligo/generator/engine.py` | Implemented & Tested |
| Unified portable config (`.caligo.toml`) for Learn / Design / Hybrid | `caligo/core/schema.py`, `caligo/storage/registry.py` | Implemented & Tested |
| Deterministic per-record Seed & stateless record-by-ID | `caligo/core/determinism.py`, `caligo/generator/engine.py` | Implemented & Tested |
| Relational (PK/FK) & Nested (object / array) support | `caligo/core/schema.py`, `caligo/analyzer/learner.py`, `caligo/generator/engine.py` | Implemented & Tested |
| Privacy masking in config (PII, rare bucketing, clipping/boundary shift, Laplace noise) | `caligo/privacy/engine.py` | Implemented & Tested |
| Model Sanitizer pre-export audit | `caligo/privacy/engine.py` | Implemented & Tested |
| Statistical Evaluation (KS, TVD, JSD, Corr Error, Cond Error, Coverage) | `caligo/evaluation/evaluator.py` | Implemented & Tested |
| Privacy Evaluation (Exact Match, DCR Ratio, Outlier Leakage, Singling-Out) | `caligo/privacy/checks.py`, `caligo/evaluation/evaluator.py` | Implemented & Tested |
| Explainability Cards (formula, interpretation, limitations) | `caligo/evaluation/evaluator.py` | Implemented & Tested |
| Developer REST API (`/entities`, `/entities/{id}/generate`, `/entities/{id}/config`) | `caligo/api/routes.py` | Implemented & Tested |
| Minimal Web UI (Entities, Learn, Schema/Heatmap Inspector, Generate, Evaluate) | `caligo/web/static/` | Implemented & Verified |
| Manual design from scratch: independent field definitions + correlation / affinity relationships ("אפיון נורמלי") | `caligo/web/static/builder.js`, `POST /api/v1/models/preview` | Implemented & Verified |
| Live DB Connectors (PostgreSQL / MongoDB) | Deferred (P1) | Planned next |
| Benchmark Suite (SDGym / SDMetrics / Anonymeter vs SDV, CTGAN, TVAE) | Deferred (P1) | Planned next |
| Stochastic Processes (Poisson, Markov) & Custom Generator Sandbox | Deferred (P1) | Planned next |
| React + TypeScript full visual graph editor | Deferred (P1/P2) | Planned next |

## 4. Phase 1 Changes

1. **TOML as primary portable format** (`caligo/core/serialization.py`): replaces YAML everywhere (registry files `v<N>.caligo.toml`, export default `format=toml`, design via `toml_text`, CLI, Web UI, docs). JSON stays as the secondary format; import auto-detects JSON by a leading `{`. Legacy `.caligo.toml` revisions are migrated to TOML on startup only if PyYAML happens to be installed; PyYAML was removed from the dependencies. The existing local `data/models/employee_management/v1.caligo.toml` was migrated to `v1.caligo.toml` with the same digest (`6ee0bcf3eeecfb51`).
2. **Schema builder** (`caligo/web/static/builder.js`): follows "אפיון נורמלי" — fields described independently (type, range, distribution) and relationships per type: continuous–continuous as correlation strength, categorical–categorical as an affinity heatmap whose rows are normalized to CPT probabilities, and categorical–continuous as per-category conditional distributions (the 10.12 PDF's mixed-relationship method; the binned affinity variant from "אפיון נורמלי" is not a separate dependency type). Pairwise correlations that share fields are merged into one matrix; a non-PSD combination is rejected by the Model Sanitizer on save with an explicit error. The builder currently designs a single entity per model; multi-entity relational designs can still be written as raw TOML/JSON.
3. **Name/email consistency**: `email` fields are derived deterministically from the record's `full_name` when the entity has exactly one `full_name` generator field. Because the digest covers the model, not generator code, models saved before this change produce different emails for the same seed after the change.
