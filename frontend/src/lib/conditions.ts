/**
 * Column conditions, as the engine reads them: `{column}_{operator}: value`.
 * `eq`, `ne` and `in` compare the value as Python text, so it has to be written the way
 * Python prints it: `True`, `26000.0`, and no spaces around the commas of `in`.
 */
import type { FieldSpec } from "@/api/types"

export const operators = [
  { value: "eq", label: "=" },
  { value: "ne", label: "≠" },
  { value: "gt", label: ">" },
  { value: "gte", label: "≥" },
  { value: "lt", label: "<" },
  { value: "lte", label: "≤" },
  { value: "in", label: "in" },
] as const

export type Operator = (typeof operators)[number]["value"]

/** `number` is a categorical column of numbers: its values are sent as typed. */
export type ColumnKind = "integer" | "float" | "number" | "boolean" | "text"

export interface Condition {
  id: number
  column: string
  operator: Operator
  value: string
}

export function columnKind(spec: FieldSpec): ColumnKind {
  if (spec.type === "integer" || spec.type === "float" || spec.type === "boolean") return spec.type
  const categories = spec.type === "categorical" ? spec.distribution?.categories : undefined
  if (categories?.length && categories.every((category) => typeof category === "number")) return "number"
  return "text"
}

/** The columns a condition can use: nested objects and arrays cannot be compared. */
export const conditionColumns = (fields: Record<string, FieldSpec>) =>
  Object.keys(fields).filter((name) => fields[name].type !== "object" && fields[name].type !== "array")

export function operatorsFor(kind: ColumnKind) {
  const allowed: Operator[] | undefined =
    kind === "boolean" ? ["eq", "ne"] : kind === "text" ? ["eq", "ne", "in"] : undefined
  return operators.filter((operator) => !allowed || allowed.includes(operator.value))
}

export const defaultValue = (kind: ColumnKind) => (kind === "boolean" ? "True" : "")

/** A categorical value as Python prints it, for suggestions. */
export const categoryText = (category: unknown) =>
  typeof category === "boolean" ? (category ? "True" : "False") : String(category)

function writeValue(kind: ColumnKind, operator: Operator, raw: string): { value: string } | { problem: string } {
  if (kind === "boolean") return { value: raw }
  if (kind === "text") {
    const value = operator === "in" ? raw.split(",").map((item) => item.trim()).filter(Boolean).join(",") : raw
    return value ? { value } : { problem: "Enter a value." }
  }

  const exact = operator === "eq" || operator === "ne" || operator === "in"
  const items = (operator === "in" ? raw.split(",") : [raw]).map((item) => item.trim()).filter(Boolean)
  if (items.length === 0) return { problem: "Enter a value." }
  const written: string[] = []
  for (const item of items) {
    const number = Number(item)
    if (!Number.isFinite(number)) return { problem: `"${item}" is not a number.` }
    if (kind === "integer" && exact && !Number.isInteger(number)) return { problem: "Enter a whole number." }
    if (!exact || kind === "number") written.push(item)
    else written.push(kind === "float" && Number.isInteger(number) ? `${number}.0` : String(number))
  }
  return { value: written.join(",") }
}

export function buildConditions(list: Condition[], fields: Record<string, FieldSpec>) {
  const conditions: Record<string, string> = {}
  const problems = new Map<number, string>()
  const columns = conditionColumns(fields)
  for (const { id, column, operator, value } of list) {
    if (!columns.includes(column)) {
      problems.set(id, `Column "${column}" is no longer in the model.`)
      continue
    }
    const kind = columnKind(fields[column])
    if (!operatorsFor(kind).some((item) => item.value === operator)) {
      problems.set(id, "This comparison does not work on this column.")
      continue
    }
    const key = `${column}_${operator}`
    const written = writeValue(kind, operator, value)
    if ("problem" in written) problems.set(id, written.problem)
    else if (key in conditions) problems.set(id, "This column already has this comparison.")
    else conditions[key] = written.value
  }
  return { conditions, problems }
}
