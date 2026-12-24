import { describe, expect, test } from "vitest"
import type { EntitySpec, FieldSpec } from "@/api/types"
import { childFields, columnDependencies, describeDistribution, describeValues, nullShare } from "@/lib/describe"

const field = (spec: Partial<FieldSpec> = {}): FieldSpec => ({
  type: "float", primary_key: false, nullable: false, null_rate: 0, pii: false, sensitive: false,
  min_items: 0, max_items: 5, ...spec,
})

describe("column values", () => {
  test("shows probabilities as shares of their sum", () => {
    expect(describeDistribution({ kind: "categorical", loc: 0, categories: ["a", "b"], probabilities: [3, 1] })).toBe(
      "a 75%, b 25%",
    )
  })

  test("says which source the engine uses", () => {
    expect(describeValues(field({ type: "string", generator: "city", distribution: { kind: "boolean", loc: 0, p_true: 1 } }))).toEqual([
      "generator: city",
    ])
    expect(describeValues(field({ type: "integer", primary_key: true }))).toEqual(["counts up from 1"])
    expect(describeValues(field({ min: 100, max: 2500, decimals: 1 }))).toEqual([
      "any number", "range 100 to 2500", "1 decimal",
    ])
  })

  test("writes bounds once, and says when a value is only a fallback", () => {
    const distribution = { kind: "normal", loc: 0, mean: 35, std: 8, min: 21, max: 65 } as const
    expect(describeValues(field({ min: 21, max: 65, distribution }))).toEqual(["normal, mean 35, std 8", "range 21 to 65"])
    expect(describeValues(field({ distribution }))).toEqual(["normal, mean 35, std 8, kept 21 to 65"])
    expect(describeValues(field({ type: "categorical" }), true)).toEqual(["if not listed: generator: code"])
  })

  test("counts nulls only where the engine makes them", () => {
    expect(nullShare(field({ null_rate: 0.2 }))).toBe(0)
    expect(nullShare(field({ nullable: true, null_rate: 0.2 }))).toBe(0.2)
  })

  test("shows what an array holds, also without item_field", () => {
    expect(childFields(field({ type: "array" }))).toMatchObject([["each item", { generator: "skill" }]])
    expect(describeValues(field({ type: "array", length_probabilities: { "1": 1, "2": 3 } }))).toEqual([
      "number of items: 1 25%, 2 75%",
    ])
  })
})

test("lists what each column depends on", () => {
  const entity: EntitySpec = {
    count: 1,
    fields: {
      name: field({ type: "string", generator: "full_name" }),
      email: field({ type: "string", generator: "email" }),
      a: field(),
      b: field(),
    },
    dependencies: [
      { type: "gaussian_copula", fields: ["a", "b"], correlation_matrix: [[1, 0.5], [0.5, 1]] },
      { type: "conditional_distribution", parent: "name", target: "b", distributions: {} },
    ],
  }
  expect(Object.fromEntries(columnDependencies(entity))).toEqual({
    a: ["moves with b"],
    b: ["moves with a", "depends on name"],
    email: ["built from name"],
  })
})
