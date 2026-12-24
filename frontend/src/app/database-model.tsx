import { useState } from "react"
import type { DatabaseUrl } from "@/api/database"
import { isApiError } from "@/api/errors"
import type { CreatedModel, DatabaseTables } from "@/api/types"
import { Button } from "@/components/ui/button"
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card"
import { Dialog, DialogContent, DialogDescription, DialogFooter, DialogHeader, DialogTitle } from "@/components/ui/dialog"
import { useCreateModel } from "@/hooks/api"
import { withParents } from "@/lib/database"

const names = (list: string[]) => list.join(", ")

function ReportList({ title, lines }: { title: string; lines: string[] }) {
  if (lines.length === 0) return null
  return (
    <div>
      <h3 className="font-semibold">{title}</h3>
      <ul className="max-h-48 overflow-auto font-mono text-xs break-words">
        {lines.map((line) => <li key={line}>{line}</li>)}
      </ul>
    </div>
  )
}

function Report({ report }: { report: CreatedModel }) {
  const count = Object.keys(report.tables).length
  return (
    <div role="status" aria-label="Report" className="space-y-3 rounded-md border p-3">
      <p className="font-semibold">
        Wrote {report.file}: {count} {count === 1 ? "table" : "tables"} from schema {report.db_schema}
      </p>
      {report.added.length > 0 && <p>Also included, because a chosen table references them: {names(report.added)}.</p>}
      <ReportList title="Check before filling" lines={report.warnings} />
      <ReportList title="Left out" lines={report.left_out} />
      <ReportList title="Guessed" lines={report.guessed} />
    </div>
  )
}

/** Choose tables and write a model file for them. */
export function DatabaseModel({ url, listing }: { url: DatabaseUrl; listing: DatabaseTables }) {
  const [chosen, setChosen] = useState<ReadonlySet<string>>(new Set())
  const [asking, setAsking] = useState(false)
  const create = useCreateModel()

  const { tables, file } = listing
  const included = withParents(tables, chosen)
  const taken = tables.filter((table) => included.has(table.name) && table.defined_in)
  const free = tables.filter((table) => !table.defined_in)

  const choose = (next: ReadonlySet<string>) => {
    setChosen(next)
    create.reset()
  }
  const toggle = (name: string) => {
    const next = new Set(chosen)
    if (!next.delete(name)) next.add(name)
    choose(next)
  }
  const write = (overwrite: boolean) => {
    setAsking(false)
    create.mutate(
      { url, tables: [...chosen], overwrite },
      { onError: (error) => setAsking(!overwrite && isApiError(error) && error.status === 409) },
    )
  }
  const exists = isApiError(create.error) && create.error.status === 409

  return (
    <Card>
      <CardHeader>
        <CardTitle>Create a model file</CardTitle>
        <CardDescription>
          From the structure of schema {listing.db_schema} in {listing.database} on {listing.server}. No rows are read.
        </CardDescription>
      </CardHeader>
      <CardContent className="space-y-3">
        {tables.length === 0 ? (
          <p>This schema has no tables.</p>
        ) : (
          <>
            <div className="flex gap-2">
              <Button type="button" variant="outline" size="sm" onClick={() => choose(new Set(free.map((t) => t.name)))}>
                Select all
              </Button>
              <Button type="button" variant="outline" size="sm" disabled={chosen.size === 0} onClick={() => choose(new Set())}>
                Clear
              </Button>
            </div>
            <ul aria-label="Tables" className="divide-y rounded-md border">
              {tables.map((table) => {
                const because = included.get(table.name) ?? []
                return (
                  <li key={table.name} className="space-y-1 px-3 py-2">
                    <label className="flex items-center gap-2 font-mono font-medium">
                      <input
                        type="checkbox"
                        className="size-4 accent-primary"
                        checked={included.has(table.name)}
                        // Brought in by a reference: only the table that needs it can let it go.
                        disabled={because.length > 0 || (Boolean(table.defined_in) && !chosen.has(table.name))}
                        onChange={() => toggle(table.name)}
                      />
                      {table.name}
                    </label>
                    {because.length > 0 && (
                      <p className="pl-6 text-sm">Included because {names(because)} references it.</p>
                    )}
                    {table.defined_in && (
                      <p className="pl-6 text-sm text-muted-foreground">Already defined in {table.defined_in}.</p>
                    )}
                    <p className="pl-6 font-mono text-xs break-words text-muted-foreground">
                      {table.columns.map((column) => `${column.name} ${column.type}`).join(" · ")}
                    </p>
                  </li>
                )
              })}
            </ul>
          </>
        )}
        <ReportList title="Cannot be chosen" lines={listing.left_out} />
        {taken.length > 0 && (
          <p role="alert" className="text-destructive">
            A table can be in one file only: {names(taken.map((t) => `${t.name} is in ${t.defined_in}`))}.
          </p>
        )}
        {create.error && !exists && (
          <p role="alert" className="whitespace-pre-wrap break-words text-destructive">{create.error.message}</p>
        )}
        <Button
          type="button"
          disabled={chosen.size === 0 || taken.length > 0 || create.isPending}
          onClick={() => write(false)}
        >
          {create.isPending ? "Creating…" : `Create ${file}`}
        </Button>
        {create.data && <Report report={create.data} />}
      </CardContent>
      <Dialog open={asking} onOpenChange={setAsking}>
        <DialogContent>
          <DialogHeader>
            <DialogTitle>Overwrite {file}?</DialogTitle>
            <DialogDescription>
              The file exists. Its contents, with any edits made to it, are replaced by a new model of the chosen tables.
            </DialogDescription>
          </DialogHeader>
          <DialogFooter>
            <Button type="button" variant="outline" onClick={() => setAsking(false)}>Keep the file</Button>
            <Button type="button" variant="destructive" onClick={() => write(true)}>Overwrite</Button>
          </DialogFooter>
        </DialogContent>
      </Dialog>
    </Card>
  )
}
