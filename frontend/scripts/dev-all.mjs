// pnpm dev:all  – FastAPI (with reload) and Vite together. Ctrl+C stops both.
import { spawn, spawnSync } from "node:child_process"
import { fileURLToPath } from "node:url"
import { findPython, repoRoot } from "./python.mjs"

const port = process.env.CALIGO_API_PORT ?? "8000"
const frontend = fileURLToPath(new URL("..", import.meta.url))
const vite = fileURLToPath(new URL("../node_modules/vite/bin/vite.js", import.meta.url))

const children = [
  spawn(
    findPython(),
    ["-m", "uvicorn", "caligo.api.app:app", "--host", "127.0.0.1", "--port", port, "--reload", "--reload-dir", "backend"],
    { cwd: repoRoot, stdio: "inherit" },
  ),
  spawn(process.execPath, [vite, ...process.argv.slice(2)], { cwd: frontend, stdio: "inherit" }),
]

let stopping = false
function stop(code) {
  if (stopping) return
  stopping = true
  for (const child of children) {
    if (child.exitCode !== null || !child.pid) continue
    // uvicorn --reload has a worker process, so Windows needs the whole tree.
    if (process.platform === "win32") spawnSync("taskkill", ["/pid", String(child.pid), "/t", "/f"], { stdio: "ignore" })
    else child.kill("SIGTERM")
  }
  process.exit(code)
}

for (const child of children) child.on("exit", (code) => stop(code ?? 1))
process.on("SIGINT", () => stop(0))
process.on("SIGTERM", () => stop(0))
