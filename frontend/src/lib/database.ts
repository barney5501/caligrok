import type { DatabaseTable } from "@/api/types"

/**
 * The chosen tables and every table they reference, directly or through another.
 * Each one brought in maps to the included tables that reference it; a chosen one to [].
 */
export function withParents(tables: DatabaseTable[], chosen: ReadonlySet<string>) {
  const byName = new Map(tables.map((table) => [table.name, table]))
  const included = new Map<string, string[]>([...chosen].map((name) => [name, []]))
  const waiting = [...chosen]
  for (const name of waiting) { // grows while it is walked
    for (const parent of byName.get(name)?.references ?? []) {
      if (!included.has(parent)) {
        included.set(parent, [])
        waiting.push(parent)
      }
      if (!chosen.has(parent)) included.get(parent)!.push(name)
    }
  }
  return included
}
