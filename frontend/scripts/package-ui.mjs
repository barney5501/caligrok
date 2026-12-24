// Second half of `pnpm build:package`: copy dist/ into the Python package.
import { cpSync, rmSync } from "node:fs"
import { fileURLToPath } from "node:url"
import { repoRoot } from "./python.mjs"

const dist = fileURLToPath(new URL("../dist", import.meta.url))
const target = `${repoRoot}backend/caligo/web/ui`

// Asset names are hashed, so a copy over the old one would keep stale files.
rmSync(target, { recursive: true, force: true })
cpSync(dist, target, { recursive: true })
// setuptools reuses backend/build/, which would put deleted assets back into an install.
rmSync(`${repoRoot}backend/build`, { recursive: true, force: true })
console.log(`Copied the UI to ${target}`)
