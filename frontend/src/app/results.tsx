import { useState } from "react"
import { Check, Copy, Download } from "lucide-react"
import { downloadFile } from "@/api/client"
import type { FieldSpec, GenerationResult } from "@/api/types"
import { Button } from "@/components/ui/button"
import { Input } from "@/components/ui/input"
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table"
import { requestUrl, toCsv, type EntityRequest, type Row } from "@/lib/export"
import { Banner } from "./notice"

const SHOWN_ROWS = 200

/** Nested values on one line: `{city: Haifa, street: Herzl 1}`, `[SQL, Testing]`. */
function cellText(value: unknown): string {
  if (Array.isArray(value)) return `[${value.map(cellText).join(", ")}]`
  if (value !== null && typeof value === "object") {
    return `{${Object.entries(value).map(([key, item]) => `${key}: ${cellText(item)}`).join(", ")}}`
  }
  return String(value)
}

export function Results({ request, result, fields, stale }: {
  request: EntityRequest
  result: GenerationResult
  fields: Record<string, FieldSpec>
  /** The model changed after these rows were generated. */
  stale: boolean
}) {
  const rows: Row[] = result.data[request.entity]
  const columns = Object.keys(rows[0] ?? {})
  const url = requestUrl(window.location.origin, request)
  const fileName = `${request.modelId}_${request.entity}_seed${request.seed}`
  const [copied, setCopied] = useState<"yes" | "failed">()

  async function copyUrl() {
    try {
      await navigator.clipboard.writeText(url)
      setCopied("yes")
      window.setTimeout(() => setCopied(undefined), 1800)
    } catch {
      setCopied("failed")
    }
  }

  const total = rows.length.toLocaleString("en-US")
  return (
    <section aria-label="Results" className="flex min-h-0 flex-1 flex-col">
      {stale && <Banner tone="warning">The model changed after these rows were generated. Run again to refresh.</Banner>}
      <div className="flex flex-wrap items-center justify-between gap-2 border-b px-4 py-2">
        <p role="status" className="text-muted-foreground">
          {rows.length > SHOWN_ROWS ? `Showing the first ${SHOWN_ROWS} of ${total} rows` : `${total} ${rows.length === 1 ? "row" : "rows"}`}
        </p>
        <div className="flex flex-wrap gap-2">
          <Button variant="outline" size="sm" onClick={() => downloadFile(`${fileName}.csv`, toCsv(rows), "text/csv;charset=utf-8")}>
            <Download /> CSV
          </Button>
          <Button variant="outline" size="sm" onClick={() => downloadFile(`${fileName}.json`, JSON.stringify(rows, null, 2), "application/json")}>
            <Download /> JSON
          </Button>
          <Button variant="outline" size="sm" onClick={copyUrl} title={url}>
            {copied === "yes" ? <Check /> : <Copy />} {copied === "yes" ? "Copied" : "Copy URL"}
          </Button>
        </div>
        {copied === "failed" && (
          <Input readOnly autoFocus aria-label="Request URL" value={url} className="font-mono" onFocus={(event) => event.target.select()} />
        )}
      </div>
      {/* This box scrolls both ways, so that the column names stay in view. */}
      <div className="min-h-64 flex-1 overflow-auto bg-card [&_[data-slot=table-container]]:overflow-visible">
        <Table className="font-mono text-[13px]">
          <TableHeader className="sticky top-0 bg-muted">
            <TableRow>
              {columns.map((column) => (
                <TableHead key={column} className="px-3">
                  {column}
                  <span className="ml-2 text-[11px] font-normal text-muted-foreground">{fields[column]?.type}</span>
                </TableHead>
              ))}
            </TableRow>
          </TableHeader>
          <TableBody>
            {rows.slice(0, SHOWN_ROWS).map((row, index) => (
              <TableRow key={index}>
                {columns.map((column) => {
                  const value = row[column]
                  if (value === null) return <TableCell key={column} className="px-3 text-muted-foreground italic">null</TableCell>
                  const text = cellText(value)
                  return (
                    <TableCell key={column} className="max-w-md truncate px-3" title={text}>{text}</TableCell>
                  )
                })}
              </TableRow>
            ))}
          </TableBody>
        </Table>
      </div>
    </section>
  )
}
