/**
 * Building and reshaping the three kinds of relationship. Category keys are written as
 * the engine reads them: a value as Python prints it, several parents joined with `|`.
 */
import type { DependencySpec, DistributionSpec, EntitySpec, FieldSpec } from "@/api/types"
import { categoryText } from "./conditions"
import { newDistribution } from "./edit"

type Of<Type extends DependencySpec["type"]> = Extract<DependencySpec, { type: Type }>
export type Copula = Of<"gaussian_copula">
export type Cpt = Of<"cpt">
export type PerCategory = Of<"conditional_distribution">

const columns = (entity: EntitySpec, keep: (field: FieldSpec) => boolean) =>
  Object.entries(entity.fields)
    .filter(([, field]) => !field.primary_key && !field.reference && keep(field))
    .map(([name]) => name)

export const numericColumns = (entity: EntitySpec) =>
  columns(entity, (field) => field.type === "integer" || field.type === "float")

/** Columns a relationship can tell apart by value: those whose values the model lists. */
export const categoryColumns = (entity: EntitySpec) =>
  columns(entity, (field) => field.type === "categorical" || field.type === "boolean" || field.type === "string").filter(
    (name) => columnValues(entity, name).length > 0,
  )

/** The values a column is known to take. */
export function columnValues(entity: EntitySpec, name: string) {
  const field = entity.fields[name]
  const values = new Set<string>((field?.distribution?.categories ?? []).map(categoryText))
  if (field?.type === "boolean") values.add("True").add("False")
  for (const dependency of entity.dependencies ?? []) {
    if (dependency.type === "cpt" && dependency.target === name) {
      Object.values(dependency.table).forEach((row) => Object.keys(row).forEach((value) => values.add(value)))
    }
  }
  return [...values]
}

/** Every combination of the parents' values, as row keys. */
export function rowKeys(entity: EntitySpec, parents: string[]) {
  return parents.reduce<string[]>(
    (keys, parent, index) =>
      keys.flatMap((key) => columnValues(entity, parent).map((value) => (index ? `${key}|${value}` : value))),
    parents.length ? [""] : [],
  )
}

/** A new row starts with the target's own weights, or all values alike. */
export function newRow(entity: EntitySpec, target: string, values = columnValues(entity, target)) {
  const own = entity.fields[target]?.distribution
  const weights = new Map(own?.categories?.map((category, i) => [categoryText(category), own.probabilities?.[i] ?? 0]))
  return Object.fromEntries(values.map((value) => [value, weights.get(value) ?? Number((1 / values.length).toFixed(4))]))
}

/** The table for another set of parents, keeping the weights of rows that still mean the same. */
export function reparent(entity: EntitySpec, dependency: Cpt, parents: string[]): Cpt {
  const old = Object.entries(dependency.table).map(([key, row]) => [key.split("|"), row] as const)
  const table = Object.fromEntries(
    rowKeys(entity, parents).map((key) => {
      const parts = key.split("|")
      const match = old.find(([values]) =>
        dependency.parents.every((parent, i) => !parents.includes(parent) || values[i] === parts[parents.indexOf(parent)]),
      )
      return [key, match ? { ...match[1] } : newRow(entity, dependency.target)]
    }),
  )
  return { ...dependency, parents, table }
}

export function retarget(entity: EntitySpec, dependency: Cpt, target: string): Cpt {
  const table = Object.fromEntries(Object.keys(dependency.table).map((key) => [key, newRow(entity, target)]))
  return { ...dependency, target, table }
}

export const identity = (size: number) =>
  Array.from({ length: size }, (_, i) => Array.from({ length: size }, (_, j) => (i === j ? 1 : 0)))

/** The same correlations over another set of columns; new pairs start unrelated. */
export function recolumn(dependency: Copula, fields: string[]): Copula {
  const reshape = (matrix: number[][]) =>
    fields.map((a, i) =>
      fields.map((b, j) => {
        const [from, to] = [dependency.fields.indexOf(a), dependency.fields.indexOf(b)]
        return i === j ? 1 : (matrix[from]?.[to] ?? 0)
      }),
    )
  const per = dependency.per_category_correlations
  return {
    ...dependency,
    fields,
    correlation_matrix: reshape(dependency.correlation_matrix),
    per_category_correlations: per && Object.fromEntries(Object.entries(per).map(([key, matrix]) => [key, reshape(matrix)])),
  }
}

/** A grid for each category of `column`, each starting as the one there is. */
export function condition(entity: EntitySpec, dependency: Copula, column: string | null): Copula {
  return {
    ...dependency,
    condition_field: column,
    per_category_correlations:
      column === null
        ? null
        : Object.fromEntries(columnValues(entity, column).map((value) => [value, dependency.correlation_matrix])),
  }
}

export function categoryDistribution(entity: EntitySpec, target: string): DistributionSpec {
  const field = entity.fields[target]
  return field?.distribution ?? newDistribution("normal", field)
}

/** A relationship of this kind over columns of the entity, or nothing if it has too few. */
export function newDependency(entity: EntitySpec, type: DependencySpec["type"]): DependencySpec | undefined {
  const taken = new Set((entity.dependencies ?? []).flatMap((item) => (item.type === "gaussian_copula" ? item.fields : [item.target])))
  // Columns that no relationship uses yet come first.
  const free = (names: string[]) => [...names].sort((a, b) => Number(taken.has(a)) - Number(taken.has(b)))
  const numeric = free(numericColumns(entity))
  const categorical = categoryColumns(entity)

  if (type === "gaussian_copula") {
    if (numeric.length < 2) return
    const fields = numeric.slice(0, 2)
    return { type, fields, correlation_matrix: identity(2), condition_field: null, per_category_correlations: null }
  }
  if (type === "cpt") {
    const target = free(categorical).find((name) => categorical.some((other) => other !== name))
    const parent = categorical.find((name) => name !== target)
    if (!target || !parent) return
    const table = Object.fromEntries(rowKeys(entity, [parent]).map((key) => [key, newRow(entity, target)]))
    return { type, parents: [parent], target, table }
  }
  const [parent] = categorical
  const [target] = numeric
  if (!parent || !target) return
  const distribution = categoryDistribution(entity, target)
  const distributions = Object.fromEntries(columnValues(entity, parent).map((value) => [value, distribution]))
  return { type, parent, target, distributions }
}
