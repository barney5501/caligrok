// @vitest-environment jsdom
import { readFileSync, writeFileSync } from "node:fs"
import { join } from "node:path"
import { QueryClientProvider } from "@tanstack/react-query"
import { cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react"
import { afterEach, beforeAll, beforeEach, expect, inject, test } from "vitest"
import { setApiBaseUrl } from "@/api/client"
import { createQueryClient } from "@/api/query-client"
import { App } from "@/app/app"

const file = join(inject("projectDir"), "employee_management.caligo.toml")
const original = readFileSync(file, "utf8").replace(/\r\n/g, "\n")
const onDisk = () => readFileSync(file, "utf8").replace(/\r\n/g, "\n")

beforeAll(() => {
  setApiBaseUrl(inject("projectUrl"))
  // What the dropdowns need and jsdom does not have.
  Element.prototype.scrollIntoView = () => {}
  Element.prototype.hasPointerCapture = () => false
})
beforeEach(() => writeFileSync(file, original))
afterEach(cleanup)

const slow = { timeout: 10_000 }
const found = (role: string, name: string | RegExp) => screen.findByRole(role, { name }, slow)
const button = (name: string | RegExp) => screen.getByRole<HTMLButtonElement>("button", { name })
const input = (label: string) => screen.getByLabelText<HTMLInputElement>(label)
const type = (label: string, value: string) => fireEvent.change(input(label), { target: { value } })
const openTab = (name: string) => fireEvent.mouseDown(screen.getByRole("tab", { name }))
const bar = () => screen.queryByRole("region", { name: "Unsaved changes" })

async function choose(label: string, option: string) {
  fireEvent.keyDown(screen.getByRole("combobox", { name: label }), { key: "ArrowDown" })
  fireEvent.keyDown(await found("option", option), { key: "Enter" })
}

async function openSchema() {
  render(
    <QueryClientProvider client={createQueryClient()}>
      <App />
    </QueryClientProvider>,
  )
  fireEvent.click(await found("button", "employees"))
  await found("tab", "Schema")
  openTab("Schema")
  await found("button", "Edit age")
}

/** The lines of one table of the file. */
const table = (name: string) => onDisk().split(`[${name}]\n`)[1].split("\n\n")[0]

test("keeps an edit across tabs and saves it to the file", async () => {
  await openSchema()
  expect(bar()).toBeNull()
  fireEvent.click(button("Edit age"))
  type("age normal mean", "41.")
  type("age null rate", "0.25")

  openTab("Data")
  openTab("Schema")
  await found("button", "Edit age")
  fireEvent.click(button("Edit age"))
  expect(input("age normal mean").value).toBe("41.")
  expect(input("age null rate").value).toBe("0.25")
  // The next poll must not put back what the file says.
  await new Promise((resolve) => setTimeout(resolve, 2_500))
  expect(input("age normal mean").value).toBe("41.")

  fireEvent.click(button("Save"))
  await waitFor(() => expect(bar()).toBeNull(), slow)
  const age = table("entities.employees.fields.age")
  expect(age).toContain("null_rate = 0.25")
  expect(age).toContain("nullable = true")
  expect(table("entities.employees.fields.age.distribution")).toContain("mean = 41.0")
})

test("changes the kind of a distribution and discards", async () => {
  await openSchema()
  fireEvent.click(button("Edit age"))
  await choose("age distribution", "uniform")
  expect(input("age uniform min").value).toBe("21")
  expect(input("age uniform max").value).toBe("65")
  await choose("age distribution", "normal")
  expect(bar()).toBeNull() // back to what the file says

  await choose("age distribution", "uniform")
  fireEvent.click(button("Discard"))
  expect(bar()).toBeNull()
  expect(screen.getByRole("combobox", { name: "age distribution" }).textContent).toBe("normal")
  expect(onDisk()).toBe(original)
})

test("shows why a save was refused and holds back what is not a number", async () => {
  await openSchema()
  fireEvent.click(button("Edit age"))
  type("age normal std", "x")
  expect(button("Save").disabled).toBe(true)
  expect(screen.getByText("Enter a number for: age normal std.")).toBeTruthy()

  type("age normal std", "-1")
  fireEvent.click(button("Save"))
  expect(await screen.findByText(/Not saved:.*std >= 0/, {}, slow)).toBeTruthy()
  expect(input("age normal std").value).toBe("-1")
  expect(onDisk()).toBe(original)
})

test("says that the file changed on disk and reloads it", async () => {
  await openSchema()
  fireEvent.click(button("Edit age"))
  type("age max", "60")
  writeFileSync(file, original.replace("mean = 35.0", "mean = 50.0"))

  await screen.findByText(/The file changed on disk/, {}, slow)
  expect(button("Save").disabled).toBe(true)
  fireEvent.click(button("Reload"))
  expect(bar()).toBeNull()
  await waitFor(() => expect(input("age normal mean").value).toBe("50"), slow)
  expect(input("age max").value).toBe("65")
  expect(within(screen.getByRole("group", { name: "Column age" })).queryByRole("alert")).toBeNull()
})

const openRelationship = (number: number) => fireEvent.click(button(`Edit relationship ${number}`))
const save = async () => {
  fireEvent.click(button("Save"))
  await waitFor(() => expect(bar()).toBeNull(), slow)
}

test("edits a relationship of each kind", async () => {
  await openSchema()
  openRelationship(1)
  type("relationship 1 QA → Junior", "0.9")
  openRelationship(2)
  type("relationship 2 Mid normal mean", "30000")
  openRelationship(3)
  type("relationship 3 age × salary", "0.5")
  await save()

  expect(table("entities.employees.dependencies.table.QA")).toContain("Junior = 0.9")
  expect(table("entities.employees.dependencies.distributions.Mid")).toContain("mean = 30000.0")
  expect(onDisk()).toMatch(/0\.8,\n\s+0\.5,\n\s+\],\n\s+\[\n\s+0\.8,/)
  expect(onDisk()).toMatch(/\n\s+0\.5,\n\s+0\.72,\n\s+1\.0,/)
})

test("removes and adds relationships of each kind", async () => {
  await openSchema()
  for (let left = 3; left > 0; left--) fireEvent.click(button(`Remove relationship ${left}`))
  await save()
  expect(onDisk()).not.toContain("dependencies.table")
  expect(onDisk()).not.toContain('type = "gaussian_copula"')

  fireEvent.click(button("Add probability table"))
  fireEvent.click(button("Add per-category distribution"))
  fireEvent.click(button("Add correlation"))
  await save()
  const written = onDisk()
  for (const kind of ["cpt", "conditional_distribution", "gaussian_copula"]) {
    expect(written).toContain(`type = "${kind}"`)
  }
  expect(screen.getAllByRole("article")).toHaveLength(3)
})

test("builds a table over two parents and a grid for each category", async () => {
  writeFileSync(file, `${original}\n[entities.employees.fields.remote]\ntype = "boolean"\n`)
  await openSchema()
  openRelationship(1)
  const editor = within(screen.getByRole("group", { name: "relationship 1" }))
  // Columns without listed values are not offered.
  expect(editor.queryByRole("checkbox", { name: "full_name" })).toBeNull()
  fireEvent.click(editor.getByRole("checkbox", { name: "remote" }))
  expect(editor.queryAllByRole("row")).toHaveLength(9) // a header, then 4 roles by 2
  type("relationship 1 QA|True → Junior", "0.7")

  openRelationship(3)
  await choose("relationship 3 condition column", "seniority")
  type("relationship 3 Junior age × experience_years", "0.9")
  await save()
  expect(table('entities.employees.dependencies.table."QA|True"')).toContain("Junior = 0.7")
  expect(onDisk()).toContain('condition_field = "seniority"')
  expect(table("entities.employees.dependencies.per_category_correlations")).toContain("Junior")
})

test("refuses values that cannot all be correlations", async () => {
  await openSchema()
  openRelationship(3)
  type("relationship 3 age × experience_years", "0.9")
  type("relationship 3 age × salary", "0.9")
  type("relationship 3 experience_years × salary", "-0.9")
  fireEvent.click(button("Save"))
  expect(await screen.findByText(/not a valid correlation matrix/, {}, slow)).toBeTruthy()
  expect(onDisk()).toBe(original)
})
