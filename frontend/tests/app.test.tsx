// @vitest-environment jsdom
import { QueryClientProvider } from "@tanstack/react-query"
import { cleanup, fireEvent, render, screen } from "@testing-library/react"
import { afterEach, beforeAll, expect, inject, test } from "vitest"
import { setApiBaseUrl } from "@/api/client"
import { bootstrapDemo } from "@/api/models"
import { createQueryClient } from "@/api/query-client"
import { App } from "@/app/app"

beforeAll(async () => {
  setApiBaseUrl(inject("apiUrl"))
  await bootstrapDemo()
})
afterEach(cleanup)

const show = () =>
  render(
    <QueryClientProvider client={createQueryClient()}>
      <App />
    </QueryClientProvider>,
  )

const found = (role: string, name: string | RegExp) => screen.findByRole(role, { name }, { timeout: 10_000 })
const input = (label: string) => screen.getByLabelText<HTMLInputElement>(label)

test("lists the entities, generates rows and keeps each entity's controls", async () => {
  show()
  fireEvent.click(await found("button", "employees"))
  await found("button", "Run")
  expect(input("Rows").value).toBe("120")
  expect(input("Seed").value).toBe("42")

  fireEvent.change(input("Rows"), { target: { value: "250" } })
  fireEvent.click(screen.getByRole("button", { name: "Run" }))
  await screen.findByText("Showing the first 200 of 250 rows", {}, { timeout: 10_000 })
  expect(screen.getAllByRole("row")).toHaveLength(201)

  fireEvent.click(screen.getByRole("button", { name: "departments" }))
  await found("button", "Run")
  expect(input("Rows").value).toBe("8")
  fireEvent.click(screen.getByRole("button", { name: "employees" }))
  await found("button", "Run")
  expect(input("Rows").value).toBe("250")
})

const openTab = (name: string) => fireEvent.mouseDown(screen.getByRole("tab", { name }))

test("shows the schema, follows a reference and keeps the generated rows", async () => {
  show()
  fireEvent.click(await found("button", "employees"))
  await found("button", "Run")
  fireEvent.click(screen.getByRole("button", { name: "Run" }))
  await screen.findByText("120 rows", {}, { timeout: 10_000 })

  openTab("Schema")
  await found("article", "role → seniority")
  expect(screen.getByRole("article", { name: "seniority → salary" })).toBeTruthy()
  expect(screen.getByRole("article", { name: "Correlation of age, experience_years, salary" })).toBeTruthy()
  expect(screen.getByText("experience_years <= age - 18")).toBeTruthy()
  expect(screen.getByText("street")).toBeTruthy()
  fireEvent.click(screen.getByRole("button", { name: "Fields of address" }))
  expect(screen.queryByText("street")).toBeNull()

  openTab("Data")
  expect(screen.getByText("120 rows")).toBeTruthy()

  openTab("Schema")
  fireEvent.click(screen.getByRole("button", { name: "→ departments.id" }))
  await found("heading", "departments")
  expect(screen.getByRole("tab", { name: "Schema" }).getAttribute("aria-selected")).toBe("true")
  expect(await screen.findByText("No relationships between columns.")).toBeTruthy()
})

test("refuses a row count out of range", async () => {
  show()
  await found("button", "Run")
  fireEvent.change(input("Rows"), { target: { value: "50001" } })
  expect(screen.getByRole<HTMLButtonElement>("button", { name: "Run" }).disabled).toBe(true)
  expect(screen.getByText("Rows must be a whole number from 1 to 50,000.")).toBeTruthy()
})

test("says when the server is not running", async () => {
  setApiBaseUrl("http://127.0.0.1:1")
  try {
    show()
    await screen.findByText("The server is not running", {}, { timeout: 10_000 })
  } finally {
    setApiBaseUrl(inject("apiUrl"))
  }
})
