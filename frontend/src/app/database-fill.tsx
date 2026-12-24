import { useState } from "react"
import type { DatabaseUrl } from "@/api/database"
import { isApiError } from "@/api/errors"
import type { FillPreview } from "@/api/types"
import { Button } from "@/components/ui/button"
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card"
import { Dialog, DialogContent, DialogDescription, DialogFooter, DialogHeader, DialogTitle } from "@/components/ui/dialog"
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table"
import { useFill, usePreviewFill } from "@/hooks/api"

const count = (n: number, noun: string) => `${n.toLocaleString("en-US")} ${noun}${n === 1 ? "" : "s"}`

/** Whether the server's answer never came, so that the rows may be in all the same. */
const unanswered = (error: Error) => isApiError(error) && (error.kind === "network" || error.kind === "timeout")

function Plan({ preview, add, onAdd }: { preview: FillPreview; add: boolean; onAdd: (add: boolean) => void }) {
  const filled = preview.tables.some((table) => table.rows > 0)
  return (
    <>
      <Table aria-label="Tables to fill">
        <TableHeader>
          <TableRow>
            <TableHead>Table</TableHead>
            <TableHead className="text-right">Rows now</TableHead>
            <TableHead className="text-right">Rows to add</TableHead>
          </TableRow>
        </TableHeader>
        <TableBody>
          {preview.tables.map((table) => (
            <TableRow key={table.name}>
              <TableCell className="font-mono">{table.name}</TableCell>
              <TableCell className="text-right font-mono">{table.rows.toLocaleString("en-US")}</TableCell>
              <TableCell className="text-right font-mono">{table.insert.toLocaleString("en-US")}</TableCell>
            </TableRow>
          ))}
        </TableBody>
      </Table>
      {filled && (
        <div className="space-y-1">
          <label className="flex items-center gap-2">
            <input
              type="checkbox"
              className="size-4 accent-primary"
              checked={add}
              disabled={preview.add_problem !== null}
              onChange={(event) => onAdd(event.target.checked)}
            />
            Add more rows to tables that already have some
          </label>
          {preview.add_problem ? (
            <p role="alert" className="whitespace-pre-wrap text-destructive">
              Rows cannot be added here. {preview.add_problem}
            </p>
          ) : (
            !add && <p className="text-muted-foreground">Some tables have rows. Choose this to fill them.</p>
          )}
        </div>
      )}
    </>
  )
}

/** Insert generated rows into the tables the model files describe, after asking. */
export function DatabaseFill({ url, hasModels }: { url: DatabaseUrl; hasModels: boolean }) {
  const [add, setAdd] = useState(false)
  const [asking, setAsking] = useState(false)
  const preview = usePreviewFill()
  const fill = useFill()
  const plan = preview.data

  const check = () => {
    setAdd(false)
    fill.reset()
    preview.mutate(url)
  }
  const rows = plan?.tables.reduce((sum, table) => sum + table.insert, 0) ?? 0
  const ready = plan && (add || plan.tables.every((table) => table.rows === 0))
  const insert = () => {
    setAsking(false)
    // Either way what the preview showed is out of date now.
    if (plan) fill.mutate({ url, models: plan.models, add }, { onSettled: () => preview.reset() })
  }
  const inserted = Object.entries(fill.data?.inserted ?? {})

  return (
    <Card>
      <CardHeader>
        <CardTitle>Fill the database</CardTitle>
        <CardDescription>
          Inserts generated rows into the tables of the model files. It never empties a table; that is{" "}
          <code className="font-mono">caligo seed --reset</code> in a terminal.
        </CardDescription>
      </CardHeader>
      <CardContent className="space-y-3">
        {!hasModels && <p>Create a model file first.</p>}
        {plan && <Plan preview={plan} add={add} onAdd={setAdd} />}
        {preview.error && (
          <p role="alert" className="whitespace-pre-wrap break-words text-destructive">{preview.error.message}</p>
        )}
        {fill.error && (
          <p role="alert" className="whitespace-pre-wrap break-words text-destructive">
            {fill.error.message}
            {unanswered(fill.error) && " The rows may or may not have been inserted; check the tables again."}
          </p>
        )}
        {fill.data && (
          <div role="status" aria-label="Inserted" className="rounded-md border p-3">
            <p className="font-semibold">The database is filled</p>
            <ul className="font-mono text-xs">
              {inserted.map(([table, n]) => <li key={table}>{table}: inserted {count(n, "row")}</li>)}
            </ul>
          </div>
        )}
        <div className="flex gap-2">
          <Button type="button" variant={plan ? "outline" : "default"} disabled={!hasModels || preview.isPending || fill.isPending} onClick={check}>
            {preview.isPending ? "Checking…" : plan ? "Check again" : "Check tables"}
          </Button>
          {(plan || fill.isPending) && (
            <Button type="button" disabled={!ready || fill.isPending} onClick={() => setAsking(true)}>
              {fill.isPending ? "Filling…" : "Fill…"}
            </Button>
          )}
        </div>
      </CardContent>
      {plan && (
        <Dialog open={asking} onOpenChange={setAsking}>
          <DialogContent>
            <DialogHeader>
              <DialogTitle>Insert {count(rows, "row")}?</DialogTitle>
              <DialogDescription>
                Into {count(plan.tables.length, "table")} of {plan.database} on {plan.server}. This screen cannot
                take them out again.
              </DialogDescription>
            </DialogHeader>
            <DialogFooter>
              <Button type="button" variant="outline" onClick={() => setAsking(false)}>Cancel</Button>
              <Button type="button" onClick={insert}>Insert rows</Button>
            </DialogFooter>
          </DialogContent>
        </Dialog>
      )}
    </Card>
  )
}
