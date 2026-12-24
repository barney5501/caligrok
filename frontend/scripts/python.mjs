// Locate the Python that has the backend installed: CALIGO_PYTHON, else the repo's .venv.
import { existsSync } from "node:fs"
import { fileURLToPath } from "node:url"

export const repoRoot = fileURLToPath(new URL("../..", import.meta.url))

export function findPython() {
  if (process.env.CALIGO_PYTHON) return process.env.CALIGO_PYTHON
  const relative = process.platform === "win32" ? "Scripts/python.exe" : "bin/python"
  const venv = fileURLToPath(new URL(`../../.venv/${relative}`, import.meta.url))
  if (existsSync(venv)) return venv
  throw new Error("No Python found. Create .venv at the repository root (see README) or set CALIGO_PYTHON.")
}
