// @vitest-environment jsdom
import { QueryClientProvider } from "@tanstack/react-query"
import { cleanup, fireEvent, render, screen, within } from "@testing-library/react"
import { afterEach, beforeAll, expect, inject, test, vi } from "vitest"
import { setApiBaseUrl } from "@/api/client"
import { createQueryClient } from "@/api/query-client"
import type { DatabaseTable } from "@/api/types"
import { App } from "@/app/app"
import { withParents } from "@/lib/database"

beforeAll(() => setApiBaseUrl(inject("projectUrl")))
afterEach(() => {
  cleanup()
  vi.unstubAllGlobals()
})

const table = (name: string, references: string[] = [], defined_in: string | null = null): DatabaseTable => ({
  name,
  references,
  defined_in,
  columns: [{ name: "id", type: "integer", required: false }],
})

const show = () =>
  render(
    <QueryClientProvider client={createQueryClient()}>
      <App />
    </QueryClientProvider>,
  )

const found = (role: string, name: string | RegExp) => screen.findByRole(role, { name }, { timeout: 10_000 })
const checkbox = (name: string) => screen.getByRole<HTMLInputElement>("checkbox", { name })

/** Answer the database endpoints here; everything else goes to the real server. */
function stubDatabase(answers: Record<string, (body: Record<string, unknown>) => [number, unknown]>) {
  const real = fetch
  const sent: Record<string, unknown>[] = []
  vi.stubGlobal("fetch", (input: string, init?: RequestInit) => {
    const answer = answers[new URL(input).pathname]
    if (!answer) return real(input, init)
    const body = init?.body ? (JSON.parse(init.body as string) as Record<string, unknown>) : {}
    sent.push(body)
    const [status, json] = answer(body)
    return Promise.resolve(new Response(JSON.stringify(json), { status }))
  })
  return sent
}

test("brings in every referenced table", () => {
  const tables = [table("a"), table("b", ["a"]), table("c", ["b"]), table("d")]
  expect(Object.fromEntries(withParents(tables, new Set(["c"])))).toEqual({ c: [], b: ["c"], a: ["b"] })
  expect(Object.fromEntries(withParents(tables, new Set(["b", "a"])))).toEqual({ a: [], b: [] })
  // A loop ends.
  const loop = [table("x", ["y"]), table("y", ["x"])]
  expect([...withParents(loop, new Set(["x"])).keys()]).toEqual(["x", "y"])
})

test("the real server shows why it cannot connect, and hides the URL field", async () => {
  show()
  fireEvent.click(await found("button", "Database"))
  const field = await screen.findByLabelText<HTMLInputElement>("Database URL")
  expect(field.type).toBe("password")

  fireEvent.change(field, { target: { value: "postgresql://user:hunter2@127.0.0.1:1/db" } })
  fireEvent.click(screen.getByRole("button", { name: "Connect" }))

  const alert = await screen.findByText(/cannot connect to the database/, {}, { timeout: 20_000 })
  expect(alert.textContent).not.toContain("hunter2")
  expect(localStorage.length === 0 || !JSON.stringify({ ...localStorage }).includes("hunter2")).toBe(true)
})

test("chooses tables, says what is brought in and asks before overwriting", async () => {
  const sent = stubDatabase({
    "/api/v1/database": () => [200, { driver: true, install: "", env_url: true }],
    "/api/v1/database/tables": () => [200, {
      database: "app",
      server: "localhost:5432",
      db_schema: "public",
      file: "app.caligo.toml",
      file_exists: true,
      tables: [table("departments"), table("employees", ["departments"]), table("old", [], "x.caligo.toml")],
      left_out: [],
    }],
    "/api/v1/database/model": (body) =>
      body.overwrite
        ? [201, {
            file: "app.caligo.toml",
            db_schema: "public",
            added: ["departments"],
            tables: { departments: ["id"], employees: ["id"] },
            guessed: [],
            left_out: ["employees.born: the type date is not supported"],
            warnings: [],
          }]
        : [409, { detail: "app.caligo.toml exists" }],
  })
  show()
  fireEvent.click(await found("button", "Database"))
  // The server's own URL is offered, and nothing has to be typed.
  fireEvent.click(await found("button", "Connect"))
  await found("button", "Create app.caligo.toml")
  expect(checkbox("old").disabled).toBe(true)

  fireEvent.click(checkbox("employees"))
  expect(checkbox("departments").checked).toBe(true)
  expect(checkbox("departments").disabled).toBe(true)
  expect(screen.getByText("Included because employees references it.")).toBeTruthy()

  fireEvent.click(screen.getByRole("button", { name: "Create app.caligo.toml" }))
  const dialog = await found("dialog", "Overwrite app.caligo.toml?")
  fireEvent.click(within(dialog).getByRole("button", { name: "Overwrite" }))

  const report = await found("status", "Report")
  expect(report.textContent).toContain("employees.born: the type date is not supported")
  expect(sent.slice(1)).toEqual([
    { url: null },
    { url: null, tables: ["employees"], overwrite: false },
    { url: null, tables: ["employees"], overwrite: true },
  ])
})

test("shows what will be inserted, needs \"add more\" for filled tables and asks first", async () => {
  const sent = stubDatabase({
    "/api/v1/database": () => [200, { driver: true, install: "", env_url: true }],
    "/api/v1/database/tables": () => [200, {
      database: "app", server: "localhost:5432", db_schema: "public", file: "app.caligo.toml",
      file_exists: false, tables: [table("departments")], left_out: [],
    }],
    "/api/v1/database/preview": () => [200, {
      database: "app", server: "localhost:5432", models: "mark", add_problem: null,
      tables: [{ name: "departments", rows: 3, insert: 100 }],
    }],
    "/api/v1/database/fill": () => [200, { inserted: { departments: 100 } }],
  })
  show()
  fireEvent.click(await found("button", "Database"))
  fireEvent.click(await found("button", "Connect"))
  // The project server has the example's files, so there is something to fill.
  await vi.waitFor(() => expect(screen.getByRole<HTMLButtonElement>("button", { name: "Check tables" }).disabled).toBe(false), { timeout: 10_000 })
  fireEvent.click(screen.getByRole("button", { name: "Check tables" }))

  const fillButton = (await found("button", "Fill…")) as HTMLButtonElement
  expect(screen.getByRole("row", { name: "departments 3 100" })).toBeTruthy()
  expect(fillButton.disabled).toBe(true)
  fireEvent.click(checkbox("Add more rows to tables that already have some"))
  fireEvent.click(fillButton)
  const dialog = await found("dialog", "Insert 100 rows?")
  expect(dialog.textContent).toContain("app on localhost:5432")
  expect(sent).toHaveLength(3) // nothing is inserted before the answer
  fireEvent.click(within(dialog).getByRole("button", { name: "Insert rows" }))

  const done = await found("status", "Inserted")
  expect(done.textContent).toContain("departments: inserted 100 rows")
  expect(sent.at(-1)).toEqual({ url: null, models: "mark", add: true })
})
