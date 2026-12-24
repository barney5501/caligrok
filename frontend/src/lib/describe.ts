/**
 * The model's columns and relationships in words. Follows what the engine does with a
 * field (`backend/caligo/generator/_vector.py`): a key before a reference, a generator
 * before a distribution, and nulls only in nullable columns.
 */
import type { DistributionSpec, EntitySpec, FieldSpec } from "@/api/types"

/** At most four decimals, without trailing zeros. */
export const numberText = (value: number) => String(Number(value.toFixed(4)))

export function percent(share: number) {
  if (share > 0 && share < 0.001) return "<0.1%"
  return `${Number((share * 100).toFixed(1))}%`
}

/** Weights as shares of their sum: the model's probabilities need not add up to 1. */
export function shares(weights: number[]) {
  const total = weights.reduce((sum, weight) => sum + weight, 0)
  return weights.map((weight) => (total > 0 ? weight / total : 0))
}

function range(min: number | null | undefined, max: number | null | undefined) {
  if (min != null && max != null) return `${numberText(min)} to ${numberText(max)}`
  if (min != null) return `at least ${numberText(min)}`
  if (max != null) return `at most ${numberText(max)}`
}

const LISTED = 8

function weighted(labels: string[], weights: number[]) {
  const parts = shares(weights).map((share, index) => `${labels[index]} ${percent(share)}`)
  const more = parts.length - LISTED
  return more > 0 ? `${parts.slice(0, LISTED).join(", ")} and ${more} more` : parts.join(", ")
}

export function describeDistribution(spec: DistributionSpec): string {
  const number = (value: number | null | undefined) => numberText(value ?? 0)
  const clipped = range(spec.min, spec.max)
  const bounds = clipped ? `, kept ${clipped}` : ""
  switch (spec.kind) {
    case "normal":
      return `normal, mean ${number(spec.mean)}, std ${number(spec.std)}${bounds}`
    case "uniform":
      return `uniform, ${range(spec.min, spec.max)}`
    case "exponential":
      return `exponential, rate ${number(spec.rate)}${spec.loc ? `, from ${number(spec.loc)}` : ""}${bounds}`
    case "lognormal":
      return `lognormal, mu ${number(spec.mu)}, sigma ${number(spec.sigma)}${bounds}`
    case "histogram": {
      const edges = spec.bin_edges ?? []
      return `histogram, ${edges.length - 1} bins from ${number(edges[0])} to ${number(edges.at(-1))}`
    }
    case "categorical":
      return weighted((spec.categories ?? []).map(String), spec.probabilities ?? [])
    case "boolean":
      return `true ${percent(spec.p_true ?? 0)}`
  }
}

/** Where a column's own values come from, before any relationship. */
function source(field: FieldSpec): string | undefined {
  if (field.primary_key) {
    return field.type === "integer" ? "counts up from 1" : `generator: ${field.generator ?? "uuid"}`
  }
  if (field.reference) return `a random ${field.reference}`
  if (field.type === "object") return undefined
  if (field.type === "array") {
    const lengths = field.length_probabilities
    if (!lengths || Object.keys(lengths).length === 0) {
      return `${field.min_items} to ${Math.max(field.min_items, field.max_items)} items`
    }
    return `number of items: ${weighted(Object.keys(lengths), Object.values(lengths))}`
  }
  if (field.generator) return `generator: ${field.generator}`
  const { distribution, min, max } = field
  if (distribution) {
    // Bounds equal to the column's range are written once, as the range.
    const repeated = distribution.kind !== "uniform" && distribution.min === min && distribution.max === max
    return describeDistribution(repeated ? { ...distribution, min: null, max: null } : distribution)
  }
  const bounded = min != null && max != null
  if (field.type === "integer") {
    return bounded ? "any whole number" : `any whole number, ${range(Math.trunc(min || 0), Math.trunc(max || 100))}`
  }
  if (field.type === "float") return bounded ? "any number" : `any number, ${range(min ?? 0, max ?? 1)}`
  if (field.type === "boolean") return "true 50%"
  return "generator: code"
}

/** `inTable`: a relationship sets this column, for the parent values that it lists. */
export function describeValues(field: FieldSpec, inTable = false) {
  const lines: string[] = []
  const from = source(field)
  const own = field.primary_key || field.reference || field.generator || field.distribution
  const fallback = inTable && !own && field.type !== "object" && field.type !== "array"
  if (from) lines.push(fallback ? `if not listed: ${from}` : from)
  const limits = range(field.min, field.max)
  if (limits) lines.push(`range ${limits}`)
  if (field.type === "float" && field.decimals != null) {
    lines.push(`${field.decimals} ${field.decimals === 1 ? "decimal" : "decimals"}`)
  }
  return lines
}

export const nullShare = (field: FieldSpec) => (!field.primary_key && field.nullable ? field.null_rate : 0)

/** The fields inside an object or an array, as the rows to show under it. */
export function childFields(field: FieldSpec): [string, FieldSpec][] {
  if (field.type === "object") return Object.entries(field.fields ?? {})
  if (field.type !== "array") return []
  // Without `item_field` the engine fills the array with skills.
  const item = field.item_field ?? ({
    type: "string", generator: "skill", primary_key: false, nullable: false, null_rate: 0,
    pii: false, sensitive: false, min_items: 0, max_items: 0,
  } satisfies FieldSpec)
  return [["each item", item]]
}

/** For each column, a line per other column that its values depend on. */
export function columnDependencies(entity: EntitySpec) {
  const notes = new Map<string, string[]>()
  const add = (column: string, note: string) => {
    const list = notes.get(column) ?? []
    if (!list.includes(note)) notes.set(column, [...list, note])
  }
  for (const dependency of entity.dependencies ?? []) {
    if (dependency.type === "cpt") add(dependency.target, `depends on ${dependency.parents.join(", ")}`)
    else if (dependency.type === "conditional_distribution") add(dependency.target, `depends on ${dependency.parent}`)
    else {
      for (const column of dependency.fields) {
        add(column, `moves with ${dependency.fields.filter((other) => other !== column).join(", ")}`)
        if (dependency.condition_field && dependency.per_category_correlations) {
          add(column, `depends on ${dependency.condition_field}`)
        }
      }
    }
  }
  // Not declared in the model: the engine writes an email from the one full name.
  const fields = Object.entries(entity.fields)
  const names = fields.filter(([, field]) => field.generator === "full_name")
  if (names.length === 1) {
    for (const [column, field] of fields) {
      if (field.generator === "email") add(column, `built from ${names[0][0]}`)
    }
  }
  return notes
}
