# Caligo

**Caligo** is an offline-first, deterministic, privacy-aware synthetic data platform built for software development, QA, integration testing, and data analysis across isolated environments.

## Core Capabilities (v0.1.0)

- **Three Modeling Modes (Unified Portable Format)**:
  - **Learn (Analyzer)**: Infers schemas, univariate marginals, multivariate dependencies, relational FKs, and nested structures from CSV or JSON.
  - **Design**: Declarative TOML/JSON model creation without source records: write the file by hand, start it from a database with `caligo init`, or use the Schema Builder of the [model library page](#model-library-server).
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

`caligo serve` reads the model files of a project and serves them, with a web UI and an API,
on your machine. You need Python 3.11 or newer, and for the web UI Node.js 22.15+ and
pnpm 10.12.1. Run these commands from the repository root.

First build the web UI, once per clone and again after pulling frontend changes (the built
files are not committed):

```bash
cd frontend
pnpm install --frozen-lockfile
pnpm build:package                # builds into backend/caligo/web/ui/
cd ..
```

Then install Caligo and serve the example model. In Windows PowerShell with uv:

```powershell
uv venv .venv
uv pip install -e "./backend[dev]"
.\.venv\Scripts\caligo.exe serve --dir examples/caligo
```

On macOS or Linux with pip:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e "./backend[dev]"
caligo serve --dir examples/caligo
```

If you already have a virtual environment, skip the creation step and reinstall the editable
package from `backend/`.

Open `http://127.0.0.1:8000/` for the web UI, or `http://127.0.0.1:8000/docs` for the
OpenAPI/Swagger documentation. Without the build step `caligo serve` still works, but `/`
shows the entity list instead. To run the tests, use `pytest` in the activated environment
(`.\.venv\Scripts\python.exe -m pytest` in PowerShell).

## Use it in your project

Keep your model files in a `caligo/` folder inside your own project, next to your code:

```text
my-app/
  caligo/
    employee_management.caligo.toml
```

Build the web UI as above, then install Caligo into an environment and start it from the
project folder:

```bash
uv pip install /path/to/caligo/backend
caligo serve                      # reads ./caligo/*.caligo.toml, http://127.0.0.1:8000
```

After rebuilding the web UI, a normal install needs
`uv pip install --reinstall-package caligo /path/to/caligo/backend`; an editable install
only needs a restart.

```bash
curl "http://127.0.0.1:8000/entities/employees/generate?size=100&seed=2260&age_gt=40"
```

- The files are the source of truth. There is no import step.
- Edit a file and the next request uses it.
- A file that cannot be loaded is reported with its name and line; the other files keep working.
- If two files define the same entity name, ask for `<model_id>:<entity>`.
- It listens on your machine only. Use `--port` to change the port and `--dir` for another folder.
- It does not import or delete models, and adds one only from the Database screen.
- An empty folder is served too, so you can start from a database. A folder that does not
  exist is not.

## The web UI

The entities of your model files are listed on the left. The selected one has two tabs.
The page picks up changes to the files by itself.
The **Database** button opens [the Database screen](#the-database-screen).

### Data

- Set the number of rows (up to 50,000) and the seed, add conditions on columns if you want,
  and press **Run**. The same model, seed, row count and conditions give the same rows.
- The table shows the first 200 rows. **CSV** and **JSON** download all of them, and
  **Copy URL** gives the API request that returns them again.

### Schema

- Shows the columns (type, values, share of nulls, what they depend on), the relationships
  between them and the constraints. A reference opens the entity it points at.
- The pencil on a column changes its type, null rate, min and max, decimals and
  distribution, as far as they apply to it. Correlations, probability tables and
  per-category distributions can be added, changed and removed.
- Columns and entities cannot be added, renamed or removed here, and constraints, row counts
  and nested fields cannot be changed. Edit the file for those.
- **Save** writes the change back to the file it came from. Comments and layout stay, and a
  `model_digest` in the file is updated. A change that would not load is refused, as is one
  to a file that changed on disk since you started editing. Only the server's own page can
  save.

## Start from an existing database: `caligo init`

`caligo init` writes a starter model file from the tables of a PostgreSQL database, so you
do not have to write it by hand. It needs the `postgres` extra, like `seed`.

```bash
export DATABASE_URL="postgresql://user:password@127.0.0.1:5432/app"   # or pass --url
caligo init                 # writes ./caligo/app.caligo.toml; --dir picks another folder
```

It reads only the structure, never the rows, so no stored value can end up in the file. It
covers the tables of the current schema, with one entity per table, one field per column and
100 rows each. It asks before overwriting a file, and ends with a list of what it guessed,
what it left out, and anything that may stop `seed`. Read that list and edit the file.

| In the database | In the model file |
| --- | --- |
| integer primary key | `integer`, `primary_key = true` |
| foreign key to an integer primary key `id` | `reference = "<table>.id"` |
| integer, numeric, float, boolean | that type; numbers are uniform from 0 to 100 |
| enum | `categorical`, every label equally likely |
| text, varchar, char | `string`, with a generator guessed from the column name |
| uuid | `string`, `generator = "uuid"` |
| array | `array` of the matching item type |
| json, jsonb | an empty `object` |

- Generated columns, other types (such as dates and timestamps) and other foreign keys are
  left out. If a required column with no default is left out, `seed` cannot fill the table.
- Where tables reference each other in a loop, or a table references itself, one reference
  is left out so the parents can be filled first.
- Unique text columns get values numbered by row. A unique column that cannot be kept free
  of duplicates stays NULL if it can; otherwise the summary says so.
- `CHECK` constraints are not read.

## Fill a PostgreSQL database: `caligo seed`

`caligo seed` inserts generated rows into tables that already exist. The entity name is the
table name, the field name is the column name (matched exactly), and each table gets the
`count` from its model file. It needs the `postgres` extra:

```bash
uv pip install "/path/to/caligo/backend[postgres]"
```

```bash
export DATABASE_URL="postgresql://user:password@127.0.0.1:5432/app"   # or pass --url
caligo seed                 # fills empty tables from ./caligo/*.caligo.toml
caligo seed --add           # adds another `count` rows to each table
caligo seed --reset         # shows the row counts, asks, empties the tables and fills them
```

In PowerShell, set the address with `$env:DATABASE_URL = "postgresql://..."`. Use `--dir`
for another folder and `--seed` (default 42) for other data. In empty tables the rows are
the ones `caligo serve` returns for the same seed and row count.

- It never creates or alters a table. It runs in one transaction, so a failure leaves the
  data as it was (an ID counter may skip some numbers).
- Before writing, it checks that every model file loads and that every table and column
  exists. A column without a field must be nullable or have a default.
- Without `--add` or `--reset` it stops if any of the tables has rows.
- `--reset` uses `TRUNCATE ... RESTART IDENTITY`, never `CASCADE`. It stops if a table
  outside the model files references one of them, or if there is no terminal to ask in.
- A reference must point at an integer primary key named `id`, and `--add` needs an
  integer primary key in every table.
- A table that references itself can be refused by the database when the row referred
  to comes later than the row referring to it.

To try it with the example, create its tables from [`examples/schema.sql`](examples/schema.sql)
and run `caligo seed --dir examples/caligo`.

## The Database screen

The **Database** button of the web UI does `caligo init` and `caligo seed` without a
terminal. It needs the `postgres` extra; without it the screen says how to install it.

```bash
uv pip install "/path/to/caligo/backend[postgres]"
mkdir caligo                # if the project has none yet
caligo serve
```

1. **Connect.** Enter the database URL; the field is hidden like a password. If `caligo serve`
   was started with `DATABASE_URL` set, you can use that instead, and it is never sent to the
   browser.
2. **Create a model file.** Choose tables. A table that one of them references is included
   too, and the screen says so. It writes `<database>.caligo.toml` as `caligo init` does and
   shows what was guessed or left out. It asks before overwriting that file, and refuses a
   table that another file already defines.
3. **Fill the database.** "Check tables" shows every table of the model files with the rows it
   has and the rows that would be added. Nothing is inserted until you confirm. If a table has
   rows, you have to choose to add more. The data is that of `caligo seed` with its default
   seed. Emptying tables is left to `caligo seed --reset`.

The URL and its password stay in memory, in the page and in the server while a request runs.
They are not written to a file, a log or the browser's storage, and they are left out of
error messages. Only the server's own page can call these endpoints.

## Standalone Offline CLI

```bash
caligo analyze  --input sample.csv --output model.caligo.toml --model-id demo --profile balanced
caligo validate --model model.caligo.toml
caligo generate --model model.caligo.toml --rows 100 --seed 42 --output synthetic.json
caligo evaluate --model model.caligo.toml --source source.json --seed 42
```

## Key REST API Endpoints

### Versioned Management & Evaluation API (`/api/v1`)
- `GET  /api/v1/health` — Health check
- `GET  /api/v1/models` — List saved models
- `POST /api/v1/models/design` — Save designed model (JSON object, `toml_text`, or `json_text`)
- `POST /api/v1/models/preview` — Validate a designed model and return its TOML without saving
- `POST /api/v1/models/learn` — Learn model from CSV or JSON with `PrivacyPolicy`
- `GET  /api/v1/models/{model_id}` — Inspect model & sanitizer audit
- `PUT  /api/v1/models/{model_id}` — Save edited entities to their `.caligo.toml` file (`caligo serve` only)
- `GET  /api/v1/models/{model_id}/export?format=toml|json` — Export portable artifact
- `POST /api/v1/models/import` — Safely import & validate portable TOML or JSON artifact
- `POST /api/v1/models/{model_id}/validate` — Run Model Sanitizer
- `POST /api/v1/models/{model_id}/generate` — Deterministic batch generation
- `GET  /api/v1/models/{model_id}/entities/{entity}/record/{record_id}?seed=42` — Stateless record-by-ID
- `POST /api/v1/models/{model_id}/evaluate` — Evaluation & Explainability Cards
- `POST /api/v1/demo/bootstrap` — Load built-in relational + nested demo model
- `GET  /api/v1/database`, `POST /api/v1/database/{tables,model,preview,fill}` — The Database screen (`caligo serve` only)

### Developer Mock API (per 10.12 Specification)
- `GET /entities` — List available entities
- `GET /entities/{id}/generate?size=100&seed=2260&age_gt=40` — Batch & conditional generation
- `GET /entities/{id}/record/{record_id}?seed=2260` — Stateless deterministic record
- `GET /entities/{id}/config` — Retrieve entity portable configuration

## Portable Model Format

TOML is the primary portable format (`.caligo.toml`), matching the configuration examples in the "אפיון נורמלי" spec; JSON (`.caligo.json`) remains a secondary option. TOML has no null value, so unset optional fields are omitted on write and restored from their defaults on load; `model -> TOML -> model` round trips preserve exact equality and `model_digest`. Reading uses stdlib `tomllib`, writing uses `tomli-w`.

Semantic consistency: when an entity has one `full_name` field, `email` fields are derived from that name (e.g. `Itay Azulay`, record 7 → `itay.azulay7@synthetic.caligo.local`).

## Model library server

The package can also run as a library of saved models, apart from any project folder:

```bash
python -m uvicorn caligo.api.app:app --host 127.0.0.1 --port 8000
```

It does not read your `caligo/` folder or use the web UI above. Its `/` is a separate, older
page for saving, learning, inspecting, generating from and evaluating models, including a
**Schema Builder** that designs a model from scratch.

## Project Layout

- [`backend/`](backend/) contains the `caligo` Python package, FastAPI application, CLI, model library page, and tests.
- [`frontend/`](frontend/) contains the React web UI of `caligo serve`. For development, run `caligo serve` and, from that directory, `pnpm install --frozen-lockfile` and `pnpm dev`.
- [`benchmarks/`](benchmarks/) contains the notebooks, frozen datasets, and benchmark results.
- [`docs/`](docs/) contains the design notes and specification mapping.
- `data/models/` holds the revisions saved by the model library server. Set `CALIGO_DATA_DIR` to an absolute directory to use a different registry.

See [`docs/DESIGN.md`](docs/DESIGN.md) for architecture notes, design decisions, assumptions, and the full 10.12 Specification traceability matrix.

## Benchmarks

Academic benchmark notebooks (statistical fidelity, privacy–utility trade-off, determinism,
scalability, and comparison with Independent Sampling, SDV GaussianCopula, CTGAN and TVAE) are in
[`benchmarks/`](benchmarks/README.md). They run offline and are stored with their executed outputs.
