/** Turning generated rows into files and into the request that returns them again. */

export type Row = Record<string, unknown>

function csvValue(value: unknown) {
  if (value === null || value === undefined) return ""
  const text = typeof value === "object" ? JSON.stringify(value) : String(value)
  // An empty string is quoted so that it stays different from null.
  return text === "" || /[",\r\n]|^\s|\s$/.test(text) ? `"${text.replaceAll('"', '""')}"` : text
}

/** Starts with a UTF-8 BOM so that Excel reads Hebrew and other non-Latin text. */
export function toCsv(rows: Row[]) {
  const columns = Object.keys(rows[0] ?? {})
  const lines = [columns, ...rows.map((row) => columns.map((column) => row[column]))]
  return "\uFEFF" + lines.map((line) => line.map(csvValue).join(",") + "\r\n").join("")
}

export interface EntityRequest {
  modelId: string
  entity: string
  rows: number
  seed: number
  conditions: Record<string, string>
}

export function requestUrl(origin: string, { modelId, entity, rows, seed, conditions }: EntityRequest) {
  const query = new URLSearchParams({ size: String(rows), seed: String(seed), ...conditions })
  return `${origin}/entities/${encodeURIComponent(modelId)}:${encodeURIComponent(entity)}/generate?${query}`
}
