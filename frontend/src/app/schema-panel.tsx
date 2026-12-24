import { useState } from "react"
import { ChevronDown, ChevronRight } from "lucide-react"
import type { FieldSpec } from "@/api/types"
import { Badge } from "@/components/ui/badge"
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table"
import { useModel } from "@/hooks/api"
import { childFields, columnDependencies, describeValues, nullShare, percent } from "@/lib/describe"
import { Banner, EmptyState } from "./notice"
import { Relationship } from "./relationships"

interface ColumnRowsProps {
  name: string
  field: FieldSpec
  depth: number
  notes?: string[]
  /** A relationship sets this column. */
  inTable?: boolean
  /** The entities a reference can open. */
  entities: string[]
  onOpenEntity: (entity: string) => void
}

/** A column and, under it, whatever is nested in it. */
function ColumnRows({ name, field, depth, notes, inTable, entities, onOpenEntity }: ColumnRowsProps) {
  const [open, setOpen] = useState(true)
  const children = childFields(field)
  const target = field.reference?.split(".")[0]
  return (
    <>
      <TableRow className="has-aria-expanded:bg-transparent">
        <TableCell className="px-3 align-top">
          <div className="flex items-center gap-1.5" style={{ paddingLeft: `${depth * 1.25}rem` }}>
            {children.length > 0 ? (
              <button
                type="button"
                aria-expanded={open}
                aria-label={`Fields of ${name}`}
                onClick={() => setOpen(!open)}
                className="rounded-sm text-muted-foreground hover:text-foreground"
              >
                {open ? <ChevronDown size={14} /> : <ChevronRight size={14} />}
              </button>
            ) : (
              <span className="w-3.5" />
            )}
            <span className="font-mono font-medium">{name}</span>
            {field.primary_key && <Badge>primary key</Badge>}
            {field.reference &&
              (target && entities.includes(target) ? (
                <Badge variant="info" asChild>
                  <button type="button" onClick={() => onOpenEntity(target)} className="underline underline-offset-2">
                    → {field.reference}
                  </button>
                </Badge>
              ) : (
                <Badge variant="info">→ {field.reference}</Badge>
              ))}
            {field.pii && <Badge variant="danger">PII</Badge>}
            {field.sensitive && <Badge variant="warning">sensitive</Badge>}
          </div>
        </TableCell>
        <TableCell className="px-3 align-top font-mono text-muted-foreground">{field.type}</TableCell>
        <TableCell className="min-w-64 px-3 align-top whitespace-normal">
          {describeValues(field, inTable).map((line) => <div key={line}>{line}</div>)}
        </TableCell>
        <TableCell className="px-3 align-top">{percent(nullShare(field))}</TableCell>
        <TableCell className="px-3 align-top">
          {notes?.map((note) => <div key={note}>{note}</div>)}
        </TableCell>
      </TableRow>
      {open &&
        children.map(([child, spec]) => (
          <ColumnRows
            key={child}
            name={child}
            field={spec}
            depth={depth + 1}
            entities={entities}
            onOpenEntity={onOpenEntity}
          />
        ))}
    </>
  )
}

export function SchemaPanel({ modelId, entity, available, onOpenEntity }: {
  modelId: string
  entity: string
  /** False while the entity is missing from the model files. */
  available: boolean
  onOpenEntity: (entity: string) => void
}) {
  const model = useModel(modelId)
  const spec = model.data?.model.entities[entity]
  if (!model.data || !spec) {
    if (model.isPending) return <EmptyState title="Loading columns…" />
    return (
      <EmptyState title={`"${entity}" is not in the model files`} tone="danger">
        {model.error?.message ?? "Pick another entity."}
      </EmptyState>
    )
  }

  const entities = Object.keys(model.data.model.entities)
  const notes = columnDependencies(spec)
  const dependencies = spec.dependencies ?? []
  const constraints = spec.constraints ?? []
  const targets = new Set(dependencies.flatMap((item) => (item.type === "gaussian_copula" ? [] : [item.target])))
  return (
    <div className="min-h-0 flex-1 overflow-auto">
      {!available && <Banner tone="warning">"{entity}" is not in the model files right now. This is how it last was.</Banner>}
      <div className="space-y-8 p-4">
        <section aria-labelledby="columns-heading">
          <div className="flex items-baseline justify-between gap-3">
            <h2 id="columns-heading" className="text-base font-semibold">Columns</h2>
            <p className="text-muted-foreground">{spec.count.toLocaleString("en-US")} rows by default</p>
          </div>
          <div className="mt-2 rounded-lg border bg-card">
            <Table className="text-[13px]">
              <TableHeader>
                <TableRow>
                  {["Name", "Type", "Values", "Nulls", "Depends on"].map((title) => (
                    <TableHead key={title} className="px-3">{title}</TableHead>
                  ))}
                </TableRow>
              </TableHeader>
              <TableBody>
                {Object.entries(spec.fields).map(([name, field]) => (
                  <ColumnRows
                    key={name}
                    name={name}
                    field={field}
                    depth={0}
                    notes={notes.get(name)}
                    inTable={targets.has(name)}
                    entities={entities}
                    onOpenEntity={onOpenEntity}
                  />
                ))}
              </TableBody>
            </Table>
          </div>
        </section>

        <section aria-labelledby="relationships-heading">
          <h2 id="relationships-heading" className="text-base font-semibold">Relationships</h2>
          {dependencies.length === 0 && <p className="mt-2 text-muted-foreground">No relationships between columns.</p>}
          <div className="mt-2 space-y-3">
            {dependencies.map((dependency, index) => <Relationship key={index} dependency={dependency} />)}
          </div>
        </section>

        <section aria-labelledby="constraints-heading">
          <h2 id="constraints-heading" className="text-base font-semibold">Constraints</h2>
          {constraints.length === 0 ? (
            <p className="mt-2 text-muted-foreground">No constraints.</p>
          ) : (
            <ul className="mt-2 space-y-1 font-mono text-[13px]">
              {constraints.map((constraint, index) => (
                <li key={index} className="w-fit rounded-md border bg-card px-3 py-1.5">{constraint}</li>
              ))}
            </ul>
          )}
        </section>
      </div>
    </div>
  )
}
