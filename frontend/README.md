# Caligo frontend

The React app: every entity of the project's model files on the left, and on the right the
selected entity's generated data and its schema. It only views and generates. Run it with
Node.js 22.15+ and pnpm 10.12.1.

```sh
pnpm install --frozen-lockfile

# from the repository root
.venv/Scripts/caligo serve --dir examples/caligo   # .venv/bin/caligo outside Windows

# from frontend/, in a second terminal
pnpm dev
```

Open the local URL printed by Vite, which forwards `/api` and `/entities` to port 8000.
The app needs no internet connection. The browser stores only the light or dark theme
preference.

## Talking to the backend

Create `.venv` at the repository root first (see the root README), or set
`CALIGO_PYTHON`.

```sh
pnpm dev:all       # the model library (not your files): FastAPI on 8000 (CALIGO_API_PORT to change) and Vite, with a proxy
pnpm generate:api  # after changing a backend contract; commit the result
pnpm test          # starts its own backend with a temporary model registry
```

- `src/app/` holds the screen. `src/lib/conditions.ts` writes column conditions the way the
  engine compares them, `src/lib/export.ts` builds the CSV and the request URL, and
  `src/lib/describe.ts` puts columns and relationships into words.
- `src/api/` holds the client and one file per domain. Every failure is an `ApiError`
  with a `kind`: `http`, `network`, `timeout`, `aborted` or `parse`.
- `src/hooks/api.ts` holds the TanStack Query hooks: `useHealth`, `useModels`,
  `useModel`, `useRecord`, `useGenerate`, `useEvaluate` and `useLoadDemo`.
- There are no hooks for revisions, deleting or learning models yet. They wait for the
  decision on how projects store their models.

## Working with the theme

- `src/palette.css` defines the ten base colors and five shades of each, matched visually to the supplied image. For instance, `--color-teal` is the base and `--color-teal-1` through `--color-teal-5` are its shades.
- `src/index.css` maps colors to shadcn/ui roles in light and dark modes. Prefer semantic utilities such as `bg-primary text-primary-foreground` or `bg-card text-card-foreground` for app surfaces. Status badges support `success`, `info`, `warning`, and `danger`.
- `src/components/ui/` contains the shared shadcn/ui components. Use the `@/` alias for imports from `src/`.
- `src/preview/` contains the standalone swatch and component gallery. Select any swatch to copy its value. The export controls download raw palette tokens as CSS or JSON. The app does not import it; render `DesignSystem` from `src/main.tsx` to see it.

## Checks

Run `pnpm lint`, `pnpm typecheck`, and `pnpm build`. To inspect the static output
from `dist/`, run `pnpm preview`.

## Packaging

`pnpm build:package` builds and copies `dist/` into `backend/caligo/web/ui/`, which
`caligo serve` opens at `/`. It also deletes `backend/build/`, so that old hashed assets
do not end up in the next install. The library mode (`uvicorn caligo.api.app:app`) still
serves its own page.
