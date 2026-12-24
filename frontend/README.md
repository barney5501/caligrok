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

## Working with the theme

- `src/palette.css` defines the ten base colors and five shades of each, matched visually to the supplied image. For instance, `--color-teal` is the base and `--color-teal-1` through `--color-teal-5` are its shades.
- `src/index.css` maps colors to shadcn/ui roles in light and dark modes. Prefer semantic utilities such as `bg-primary text-primary-foreground` or `bg-card text-card-foreground` for app surfaces. Status badges support `success`, `info`, `warning`, and `danger`.
- `src/components/ui/` contains the shared shadcn/ui components. Use the `@/` alias for imports from `src/`.
- `src/preview/` contains the standalone swatch and component gallery. Select any swatch to copy its value. The export controls download raw palette tokens as CSS or JSON. The preview can be replaced at the React entry point without changing the shared theme.

## Checks

Run `pnpm lint`, `pnpm typecheck`, and `pnpm build`. To inspect the static output
from `dist/`, run `pnpm preview`. The existing FastAPI app continues to serve its
own UI independently.
