# Caligo frontend

This is the standalone React design system preview for chunk 00B. Run it from
`frontend/` with Node.js 22.15+ and pnpm 10.12.1.

```sh
pnpm install --frozen-lockfile
pnpm dev
```

Open the local URL printed by Vite. The preview needs no backend or runtime
internet connection. Inter, JetBrains Mono, icons, and the butterfly mark
are served locally. The browser stores only the light or dark theme preference.

## Talking to the backend

Create `.venv` at the repository root first (see the root README), or set
`CALIGO_PYTHON`.

```sh
pnpm dev:all       # FastAPI on 8000 (CALIGO_API_PORT to change) and Vite, with a proxy
pnpm generate:api  # after changing a backend contract; commit the result
pnpm test          # starts its own backend with a temporary model registry
```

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
- `src/preview/` contains the standalone swatch and component gallery. Select any swatch to copy its value. The export controls download raw palette tokens as CSS or JSON. The preview can be replaced at the React entry point without changing the shared theme.

## Checks

Run `pnpm lint`, `pnpm typecheck`, and `pnpm build`. To inspect the static output
from `dist/`, run `pnpm preview`.

## Packaging

`pnpm build:package` builds and copies `dist/` into `backend/caligo/web/ui/`, which
`caligo serve` opens at `/`. It also deletes `backend/build/`, so that old hashed assets
do not end up in the next install. The library mode (`uvicorn caligo.api.app:app`) still
serves its own page.
