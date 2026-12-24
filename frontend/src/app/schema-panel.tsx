import { useState, type ReactNode } from "react"
import { ChevronDown, ChevronRight, Pencil, Plus, Trash2 } from "lucide-react"
import type { DependencySpec, EntitySpec, FieldSpec } from "@/api/types"
import { Badge } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table"
import { useModel, useSaveEntity } from "@/hooks/api"
import { childFields, columnDependencies, describeValues, nullShare, percent } from "@/lib/describe"
import { same, tidy, type Edit } from "@/lib/edit"
import { newDependency } from "@/lib/relationships"
import { ColumnEditor } from "./column-editor"
import { Banner, EmptyState } from "./notice"
import { RelationshipEditor } from "./relationship-editor"
import { Relationship } from "./relationships"
import { SaveBar } from "./save-bar"
import { TextsContext, type Texts } from "./texts"

interface ColumnRowsProps {
  name: string
  field: FieldSpec
  depth: number
  notes?: string[]
  /** A relationship sets this column. */
  inTable?: boolean
  /** It has unsaved changes. */
  changed?: boolean
  /** The form that edits this column, if it can be edited. */
  editor?: { open: boolean; toggle: () => void; form: ReactNode }
  /** The entities a reference can open. */
  entities: string[]
  onOpenEntity: (entity: string) => void
}

/** A column and, under it, whatever is nested in it. */
function ColumnRows({ name, field, depth, notes, inTable, changed, editor, entities, onOpenEntity }: ColumnRowsProps) {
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
            {changed && <Badge variant="warning">edited</Badge>}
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
        {editor && (
          <TableCell className="px-3 text-right align-top">
            <Button type="button" variant="ghost" size="icon-xs" aria-label={`Edit ${name}`} aria-expanded={editor.open} onClick={editor.toggle}>
              <Pencil />
            </Button>
          </TableCell>
        )}
      </TableRow>
      {editor?.open && (
        <TableRow className="hover:bg-transparent">
          <TableCell colSpan={6} className="bg-muted/40 px-3 whitespace-normal">{editor.form}</TableCell>
        </TableRow>
      )}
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

export function SchemaPanel({ modelId, entity, available, edit, onEdit, onOpenEntity }: {
  modelId: string
  entity: string
  /** False while the entity is missing from the model files. */
  available: boolean
  edit: Edit | undefined
  onEdit: (update: (current: Edit | undefined) => Edit | undefined) => void
  onOpenEntity: (entity: string) => void
}) {
  const model = useModel(modelId)
  const [editing, setEditing] = useState<string>()
  const [editingRelationship, setEditingRelationship] = useState<number>()
  const save = useSaveEntity({
    onSaved: () => onEdit(() => undefined),
    onRefused: (error) => onEdit((current) => current && { ...current, saving: false, error: error.message }),
  })
  const onDisk = model.data?.model.entities[entity]
  const spec = edit?.spec ?? onDisk
  if (!model.data || !onDisk || !spec) {
    if (model.isPending) return <EmptyState title="Loading columns…" />
    return (
      <EmptyState title={`"${entity}" is not in the model files`} tone="danger">
        {model.error?.message ?? "Pick another entity."}
      </EmptyState>
    )
  }

  const entities = Object.keys(model.data.model.entities)
  const editable = Boolean(model.data.editable)
  const digest = model.data.model.model_digest
  const base = edit?.base ?? onDisk
  const stale = edit !== undefined && !same(edit.base, onDisk)

  /** Apply a change to the unsaved edit, starting one from what is on disk if there is none. */
  function update(change: (current: Edit) => Edit) {
    const fresh: Edit = { base: onDisk!, spec: onDisk!, texts: {} }
    onEdit((current) => tidy({ ...change(current ?? fresh), error: undefined }))
  }
  const changeSpec = (change: (spec: EntitySpec) => EntitySpec) =>
    update((current) => ({ ...current, spec: change(current.spec) }))

  const texts: Texts = {
    texts: edit?.texts ?? {},
    setText: (name, text) => {
      if (text === undefined && edit?.texts[name] === undefined) return
      update((current) => {
        const next = { ...current.texts }
        if (text === undefined) delete next[name]
        else next[name] = text
        return { ...current, texts: next }
      })
    },
  }

  const changeDependencies = (next: DependencySpec[]) =>
    changeSpec((current) => ({ ...current, dependencies: next }))

  function addRelationship(type: DependencySpec["type"]) {
    changeDependencies([...dependencies, newDependency(spec!, type)!])
    setEditingRelationship(dependencies.length)
  }

  function removeRelationship(index: number) {
    // The ones below move up, so what was typed in them no longer belongs to them.
    update((current) => ({
      ...current,
      spec: { ...current.spec, dependencies: (current.spec.dependencies ?? []).filter((_, i) => i !== index) },
      texts: Object.fromEntries(Object.entries(current.texts).filter(([name]) => !name.startsWith("relationship "))),
    }))
    setEditingRelationship(undefined)
  }

  const relationshipControls = (dependency: DependencySpec, index: number) => {
    const name = `relationship ${index + 1}`
    const open = editingRelationship === index
    return (
      <fieldset disabled={edit?.saving} className="mt-3 space-y-3 border-t pt-2">
        <div className="flex gap-2">
          <Button type="button" variant="outline" size="sm" aria-expanded={open} aria-label={`Edit ${name}`} onClick={() => setEditingRelationship(open ? undefined : index)}>
            <Pencil /> {open ? "Close" : "Edit"}
          </Button>
          <Button type="button" variant="ghost" size="sm" aria-label={`Remove ${name}`} onClick={() => removeRelationship(index)}>
            <Trash2 /> Remove
          </Button>
        </div>
        {open && (
          <RelationshipEditor
            name={name}
            entity={spec}
            dependency={dependency}
            onChange={(next) => changeDependencies(dependencies.map((item, i) => (i === index ? next : item)))}
          />
        )}
      </fieldset>
    )
  }

  const columnEditor = (name: string, field: FieldSpec) => ({
    open: editing === name,
    toggle: () => setEditing(editing === name ? undefined : name),
    form: (
      <fieldset disabled={edit?.saving}>
        <ColumnEditor
          name={name}
          field={field}
          base={base.fields[name] ?? field}
          related={targets.has(name)}
          onChange={(next) => changeSpec((current) => ({ ...current, fields: { ...current.fields, [name]: next } }))}
        />
      </fieldset>
    ),
  })
  const notes = columnDependencies(spec)
  const dependencies = spec.dependencies ?? []
  const constraints = spec.constraints ?? []
  const targets = new Set(dependencies.flatMap((item) => (item.type === "gaussian_copula" ? [] : [item.target])))
  return (
    <TextsContext value={texts}>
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
                    {editable && <TableHead className="w-0 px-3"><span className="sr-only">Edit</span></TableHead>}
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
                      changed={!same(field, base.fields[name])}
                      editor={editable ? columnEditor(name, field) : undefined}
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
            {dependencies.map((dependency, index) => (
                <Relationship
                  key={index}
                  dependency={dependency}
                  footer={editable && relationshipControls(dependency, index)}
                />
              ))}
            </div>
            {editable && (
              <div className="mt-3 flex flex-wrap gap-2">
                {([
                  ["gaussian_copula", "Add correlation"],
                  ["cpt", "Add probability table"],
                  ["conditional_distribution", "Add per-category distribution"],
                ] as const).map(([type, label]) => (
                  <Button
                    key={type}
                    type="button"
                    variant="outline"
                    size="sm"
                    disabled={edit?.saving || !newDependency(spec, type)}
                    onClick={() => addRelationship(type)}
                  >
                    <Plus /> {label}
                  </Button>
                ))}
              </div>
            )}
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
        {edit && (
          <SaveBar
            edit={edit}
            stale={stale}
            available={available}
            onSave={() => {
              onEdit((current) => current && { ...current, saving: true, error: undefined })
              save.mutate({ modelId, digest, entity, spec: edit.spec })
            }}
            onDiscard={() => {
              onEdit(() => undefined)
              void model.refetch()
            }}
          />
        )}
      </div>
    </TextsContext>
  )
}
