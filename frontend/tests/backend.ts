/** Start a real backend on a free port with an empty, temporary model registry. */
import { spawn } from "node:child_process"
import { mkdtempSync, rmSync } from "node:fs"
import { createServer } from "node:net"
import { tmpdir } from "node:os"
import { join } from "node:path"
import type { TestProject } from "vitest/node"
// @ts-expect-error plain JavaScript helper without type declarations
import { findPython, repoRoot } from "../scripts/python.mjs"

declare module "vitest" {
  export interface ProvidedContext {
    apiUrl: string
  }
}

function freePort() {
  return new Promise<number>((resolve) => {
    const server = createServer().listen(0, "127.0.0.1", () => {
      const { port } = server.address() as { port: number }
      server.close(() => resolve(port))
    })
  })
}

export default async function setup(project: TestProject) {
  const dataDir = mkdtempSync(join(tmpdir(), "caligo-test-"))
  const port = await freePort()
  const url = `http://127.0.0.1:${port}`
  const server = spawn(
    findPython(),
    ["-m", "uvicorn", "caligo.api.app:app", "--host", "127.0.0.1", "--port", String(port), "--log-level", "warning"],
    { cwd: repoRoot, env: { ...process.env, CALIGO_DATA_DIR: dataDir }, stdio: ["ignore", "ignore", "inherit"] },
  )
  const stop = async () => {
    if (server.exitCode === null) {
      const exited = new Promise((resolve) => server.once("exit", resolve))
      server.kill()
      await exited
    }
    rmSync(dataDir, { recursive: true, force: true })
  }

  const deadline = Date.now() + 60_000
  while (true) {
    if (server.exitCode !== null) throw new Error("The test backend exited during startup.")
    try {
      if ((await fetch(`${url}/api/v1/health`)).ok) break
    } catch {
      // not listening yet
    }
    if (Date.now() > deadline) {
      await stop()
      throw new Error("The test backend did not start.")
    }
    await new Promise((resolve) => setTimeout(resolve, 200))
  }

  project.provide("apiUrl", url)
  return stop
}
