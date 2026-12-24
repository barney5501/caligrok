import { execFileSync } from "node:child_process"
import { fileURLToPath } from "node:url"
import { beforeAll, describe, expect, inject, test } from "vitest"
import { api, setApiBaseUrl } from "@/api/client"
import { ApiError } from "@/api/errors"
import { evaluateModel } from "@/api/evaluation"
import { generateRecords, getRecord } from "@/api/generation"
import { getHealth } from "@/api/health"
import { bootstrapDemo, exportModel, getModel, listModels } from "@/api/models"

const MODEL = "employee_management"

beforeAll(async () => {
  setApiBaseUrl(inject("apiUrl"))
  await bootstrapDemo()
})

async function failure(promise: Promise<unknown>) {
  const error = await promise.then(
    () => undefined,
    (reason: unknown) => reason,
  )
  expect(error).toBeInstanceOf(ApiError)
  return error as ApiError
}

test("reports the engine as healthy", async () => {
  expect(await getHealth()).toMatchObject({ status: "ok", offline: true })
})

test("lists and inspects the demo model", async () => {
  expect((await listModels()).models.map((m) => m.model_id)).toContain(MODEL)
  const { model, audit } = await getModel(MODEL)
  expect(Object.keys(model.entities)).toEqual(["departments", "employees"])
  expect(audit.passed).toBe(true)
})

test("generates records that satisfy a condition", async () => {
  const result = await generateRecords(MODEL, {
    seed: 2260,
    counts: { employees: 12 },
    conditions: { employees: { age_gt: 40 } },
  })
  expect(result.data.employees).toHaveLength(12)
  expect(result.data.employees.every((row) => (row.age as number) > 40)).toBe(true)
})

test("returns the same record on its own as in a batch", async () => {
  const batch = await generateRecords(MODEL, { seed: 7, counts: { employees: 5 } })
  const single = await getRecord({ modelId: MODEL, entity: "employees", recordId: 5, seed: 7 })
  expect(single.record).toEqual(batch.data.employees[4])
})

test("exports TOML and JSON as text", async () => {
  expect(await exportModel(MODEL, "toml")).toContain(`model_id = "${MODEL}"`)
  expect(JSON.parse(await exportModel(MODEL, "json")).model_id).toBe(MODEL)
})

test("evaluates a model", async () => {
  const report = await evaluateModel(MODEL, { sample_size: 50 })
  expect(report.summary.overall_status).toBe("PASS")
  expect(report.cards.length).toBeGreaterThan(0)
})

describe("errors", () => {
  test("a missing model", async () => {
    const error = await failure(getModel("nope"))
    expect(error).toMatchObject({ kind: "http", status: 404, message: "Model 'nope' not found" })
  })

  test("validation errors name the field", async () => {
    const error = await failure(generateRecords(MODEL, { seed: -1 }))
    expect(error).toMatchObject({ kind: "http", status: 422 })
    expect(error.message).toContain("body.seed")
  })

  test("conditions nothing can satisfy", async () => {
    const error = await failure(
      generateRecords(MODEL, { conditions: { employees: { age_gt: 999 } }, max_rejection_attempts: 10 }),
    )
    expect(error).toMatchObject({ kind: "http", status: 422 })
  })

  test("cancellation", async () => {
    const controller = new AbortController()
    controller.abort()
    expect((await failure(listModels({ signal: controller.signal }))).kind).toBe("aborted")
  })

  test("timeout", async () => {
    expect((await failure(evaluateModel(MODEL, {}, { timeoutMs: 1 }))).kind).toBe("timeout")
  })

  test("a disconnected engine", async () => {
    setApiBaseUrl("http://127.0.0.1:1")
    try {
      expect((await failure(api.get("/api/v1/health"))).kind).toBe("network")
    } finally {
      setApiBaseUrl(inject("apiUrl"))
    }
  })
})

test("the committed types match the backend", () => {
  execFileSync(process.execPath, [fileURLToPath(new URL("../scripts/generate-api.mjs", import.meta.url)), "--check"])
})
