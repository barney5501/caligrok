import { beforeAll, describe, expect, inject, test } from "vitest"
import { api, setApiBaseUrl } from "@/api/client"
import { generateRecords } from "@/api/generation"
import { bootstrapDemo, getModel } from "@/api/models"
import { buildConditions, type Condition, type Operator } from "@/lib/conditions"
import { requestUrl, toCsv, type Row } from "@/lib/export"

const MODEL = "employee_management"

let fields: Parameters<typeof buildConditions>[1]

beforeAll(async () => {
  setApiBaseUrl(inject("apiUrl"))
  await bootstrapDemo()
  fields = (await getModel(MODEL)).model.entities.employees.fields
})

const list = (...items: [string, Operator, string][]): Condition[] =>
  items.map(([column, operator, value], id) => ({ id, column, operator, value }))

const generate = (conditions: Record<string, string>, rows = 20) =>
  generateRecords(MODEL, {
    seed: 2260,
    counts: { employees: rows },
    conditions: { employees: conditions },
    entities: ["employees"],
  }).then((result) => result.data.employees)

describe("conditions", () => {
  test("writes values the way the engine compares them", () => {
    const { conditions, problems } = buildConditions(
      list(["age", "in", "30, 31,"], ["salary", "eq", "26000"], ["salary", "gt", "9000"], ["role", "in", "QA , Product"]),
      fields,
    )
    expect(problems.size).toBe(0)
    expect(conditions).toEqual({ age_in: "30,31", salary_eq: "26000.0", salary_gt: "9000", role_in: "QA,Product" })
  })

  test("reports what cannot be sent", () => {
    const { conditions, problems } = buildConditions(
      list(["age", "gt", ""], ["age", "eq", "4.5"], ["gone", "eq", "1"], ["address", "eq", "x"], ["role", "gt", "1"], ["age", "lt", "50"], ["age", "lt", "40"]),
      fields,
    )
    expect([...problems.keys()]).toEqual([0, 1, 2, 3, 4, 6])
    expect(conditions).toEqual({ age_lt: "50" })
  })

  test("matches rows on every value of `in`, spaces or not", async () => {
    const rows = await generate(buildConditions(list(["age", "in", "30, 31"]), fields).conditions, 100)
    expect(new Set(rows.map((row) => row.age))).toEqual(new Set([30, 31]))
  })
})

test("the copied URL returns the same rows", async () => {
  const conditions = { age_gt: "40", role_in: "QA,Data Scientist" }
  const url = requestUrl("", { modelId: MODEL, entity: "employees", rows: 25, seed: 2260, conditions })
  const { records } = await api.get<{ records: Row[] }>(url)
  expect(records).toHaveLength(25)
  expect(records).toEqual(await generate(conditions, 25))
})

test("CSV is quoted, starts with a BOM and writes nested values as JSON", () => {
  const csv = toCsv([{ name: 'כהן, "דנה"', note: "", missing: null, tags: ["a", "b"], home: { city: "Haifa" } }])
  expect(csv).toBe(
    '\uFEFFname,note,missing,tags,home\r\n"כהן, ""דנה""","",,"[""a"",""b""]","{""city"":""Haifa""}"\r\n',
  )
})
