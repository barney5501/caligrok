/**
 * Start two real backends on free ports: one with an empty, temporary model registry, and
 * a project server (`caligo serve`) on a temporary copy of the example project.
 */
import { spawn } from "node:child_process"
import { cpSync, mkdtempSync, rmSync } from "node:fs"
import { createServer } from "node:net"
import { tmpdir } from "node:os"
import { join } from "node:path"
import type { TestProject } from "vitest/node"
// @ts-expect-error plain JavaScript helper without type declarations
import { findPython, repoRoot } from "../scripts/python.mjs"

declare module "vitest" {
  export interface ProvidedContext {
    apiUrl: string
    projectUrl: string
    /** The folder of model files the project server reads and saves to. */
    projectDir: string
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

/** Run a backend and wait until it answers. Returns its address and how to stop it. */
async function start(args: (port: string) => string[], env: NodeJS.ProcessEnv) {
  const port = await freePort()
  const url = `http://127.0.0.1:${port}`
  const server = spawn(findPython(), args(String(port)), { cwd: repoRoot, env, stdio: ["ignore", "ignore", "inherit"] })
  const stop = async () => {
    if (server.exitCode === null) {
      const exited = new Promise((resolve) => server.once("exit", resolve))
      server.kill()
      await exited
    }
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
  return { url, stop }
}

export default async function setup(project: TestProject) {
  const dataDir = mkdtempSync(join(tmpdir(), "caligo-test-"))
  const projectDir = mkdtempSync(join(tmpdir(), "caligo-test-project-"))
  cpSync(join(repoRoot, "examples", "caligo"), projectDir, { recursive: true })

  const library = await start(
    (port) => ["-m", "uvicorn", "caligo.api.app:app", "--host", "127.0.0.1", "--port", port, "--log-level", "warning"],
    { ...process.env, CALIGO_DATA_DIR: dataDir },
  )
  const files = await start((port) => ["-m", "caligo.cli", "serve", "--dir", projectDir, "--port", port], process.env)

  project.provide("apiUrl", library.url)
  project.provide("projectUrl", files.url)
  project.provide("projectDir", projectDir)
  return async () => {
    await Promise.all([library.stop(), files.stop()])
    for (const folder of [dataDir, projectDir]) rmSync(folder, { recursive: true, force: true })
  }
}
