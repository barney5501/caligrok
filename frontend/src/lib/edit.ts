/** Unsaved changes to one entity, and the small rules of editing it. */
import type { DistributionSpec, EntitySpec, FieldSpec } from "@/api/types"

export interface Edit {
  /** The entity as it was when the first change was made. */
  base: EntitySpec
  spec: EntitySpec
  /** What is typed in the inputs that does not read as their value, by input name. */
  texts: Record<string, string>
  /** Why saving was refused. */
  error?: string
  saving?: boolean
}

export function same(a: unknown, b: unknown): boolean {
  if (a === b) return true
  if (typeof a !== "object" || typeof b !== "object" || !a || !b) return false
  const keys = Object.keys(a)
  return (
    Array.isArray(a) === Array.isArray(b) &&
    keys.length === Object.keys(b).length &&
    keys.every((key) => key in b && same(a[key as keyof typeof a], b[key as keyof typeof b]))
  )
}

/** Nothing left to save: there is no edit. */
export const tidy = (edit: Edit) =>
  same(edit.base, edit.spec) && Object.keys(edit.texts).length === 0 ? undefined : edit

/** A number as typed; `null` for an empty optional one; `undefined` if it is neither. */
export function parseNumber(text: string, { optional = false, integer = false } = {}) {
  if (text.trim() === "") return optional ? null : undefined
  const value = Number(text)
  return Number.isFinite(value) && (!integer || Number.isInteger(value)) ? value : undefined
}

export const columnTypes = ["integer", "float", "categorical", "boolean", "string"] as const

export const distributionKinds: DistributionSpec["kind"][] = [
  "normal", "uniform", "exponential", "lognormal", "histogram", "categorical", "boolean",
]

/** A distribution of this kind that the engine accepts, within the column's range. */
export function newDistribution(kind: DistributionSpec["kind"], field?: FieldSpec): DistributionSpec {
  const low = field?.min ?? 0
  const high = field?.max ?? low + 1
  const values: Record<DistributionSpec["kind"], Partial<DistributionSpec>> = {
    normal: { mean: (low + high) / 2, std: (high - low) / 6 },
    uniform: { min: low, max: high },
    exponential: { rate: 1 },
    lognormal: { mu: 0, sigma: 1 },
    histogram: { bin_edges: [low, high], probabilities: [1] },
    categorical: { categories: ["a", "b"], probabilities: [0.5, 0.5] },
    boolean: { p_true: 0.5 },
  }
  return { kind, loc: 0, ...values[kind] }
}

/** Why the column's own distribution is not used, if it is not. */
export function fixedSource(field: FieldSpec) {
  if (field.primary_key) return "Values of a primary key are not drawn from a distribution."
  if (field.reference) return `Values are picked from ${field.reference}.`
  if (field.generator) return `Values come from the ${field.generator} generator.`
  if (field.type === "object" || field.type === "array") return "Nested values are edited in the file."
}
