import type { Condition } from "@/lib/conditions"

/** The controls of one entity, as typed. `rows: null` follows the model's row count. */
export interface Draft {
  rows: string | null
  seed: string
  conditions: Condition[]
}

export const newDraft: Draft = { rows: null, seed: "42", conditions: [] }
