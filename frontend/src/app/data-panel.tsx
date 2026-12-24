import { useEffect, useRef, type FormEvent } from "react"
import { Play, X } from "lucide-react"
import { isApiError } from "@/api/errors"
import { Button } from "@/components/ui/button"
import { Input } from "@/components/ui/input"
import { Label } from "@/components/ui/label"
import { useGenerate, useModel } from "@/hooks/api"
import { buildConditions } from "@/lib/conditions"
import { ConditionEditor } from "./conditions"
import type { Draft } from "./draft"
import { EmptyState } from "./notice"
import { Results } from "./results"

const MAX_ROWS = 50_000

const wholeNumber = (text: string, min: number, max: number) => {
  const number = /^\s*\d+\s*$/.test(text) ? Number(text) : NaN
  return number >= min && number <= max ? number : undefined
}

function failure(error: Error, hasConditions: boolean) {
  const kind = isApiError(error) ? error.kind : undefined
  if (kind === "network") return { title: "The server is not running", text: "Start it, then run again." }
  if (kind === "timeout") {
    return {
      title: "Generating took too long",
      text: "Rare or impossible conditions are slow with many rows. Try fewer rows or looser conditions.",
    }
  }
  if (error.message.startsWith("Could not satisfy")) {
    return {
      title: hasConditions ? "These conditions cannot be met" : "The model's constraints cannot be met",
      text: error.message,
    }
  }
  return { title: "Could not generate rows", text: error.message }
}

export function DataPanel({ modelId, entity, available, draft, onDraftChange }: {
  modelId: string
  entity: string
  /** False while the entity is missing from the model files. */
  available: boolean
  draft: Draft
  onDraftChange: (draft: Draft) => void
}) {
  const model = useModel(modelId)
  const generate = useGenerate()
  const running = useRef<AbortController>(undefined)
  useEffect(() => () => running.current?.abort(), [])

  const spec = model.data?.model.entities[entity]
  if (!spec) {
    if (model.isPending) return <EmptyState title="Loading columns…" />
    return (
      <EmptyState title={`"${entity}" is not in the model files`} tone="danger">
        {model.error?.message ?? "Pick another entity."}
      </EmptyState>
    )
  }

  const rowsText = draft.rows ?? String(Math.min(Math.max(spec.count, 1), MAX_ROWS))
  const rows = wholeNumber(rowsText, 1, MAX_ROWS)
  const seed = wholeNumber(draft.seed, 0, Number.MAX_SAFE_INTEGER)
  const { conditions, problems } = buildConditions(draft.conditions, spec.fields)
  const ready = available && rows !== undefined && seed !== undefined && problems.size === 0

  function run(event: FormEvent) {
    event.preventDefault()
    if (!ready || generate.isPending) return
    running.current = new AbortController()
    generate.mutate({
      modelId,
      seed,
      counts: { [entity]: rows },
      conditions: { [entity]: conditions },
      entities: [entity],
      signal: running.current.signal,
    })
  }

  function cancel() {
    running.current?.abort()
    generate.reset()
  }

  // What was asked for, which the controls may no longer show.
  const sent = generate.variables
  const sentConditions = (sent?.conditions?.[entity] ?? {}) as Record<string, string>

  function output() {
    if (generate.isPending) return <EmptyState title="Generating rows…" />
    if (generate.error) {
      const { title, text } = failure(generate.error, Object.keys(sentConditions).length > 0)
      return <EmptyState title={title} tone="danger">{text}</EmptyState>
    }
    if (!generate.data || !sent) {
      return <EmptyState title="No rows yet">Set the number of rows and press Run.</EmptyState>
    }
    return (
      <Results
        request={{
          modelId,
          entity,
          rows: sent.counts![entity],
          seed: sent.seed!,
          conditions: sentConditions,
        }}
        result={generate.data}
        fields={spec!.fields}
        stale={generate.data.model_digest !== model.data!.model.model_digest}
      />
    )
  }

  return (
    <>
      <form onSubmit={run} noValidate className="max-h-72 shrink-0 space-y-3 overflow-auto border-b bg-card px-4 py-3">
        <div className="flex flex-wrap items-end gap-3">
          <div className="grid gap-1.5">
            <Label htmlFor="rows">Rows</Label>
            <Input
              id="rows"
              inputMode="numeric"
              className="w-28"
              value={rowsText}
              aria-invalid={rows === undefined}
              onChange={(event) => onDraftChange({ ...draft, rows: event.target.value })}
            />
          </div>
          <div className="grid gap-1.5">
            <Label htmlFor="seed">Seed</Label>
            <Input
              id="seed"
              inputMode="numeric"
              className="w-28"
              value={draft.seed}
              aria-invalid={seed === undefined}
              onChange={(event) => onDraftChange({ ...draft, seed: event.target.value })}
            />
          </div>
          <Button type="submit" disabled={!ready || generate.isPending}>
            <Play /> Run
          </Button>
          {generate.isPending && (
            <Button type="button" variant="outline" onClick={cancel}>
              <X /> Cancel
            </Button>
          )}
        </div>
        {rows === undefined && <p className="text-destructive">Rows must be a whole number from 1 to 50,000.</p>}
        {seed === undefined && <p className="text-destructive">Seed must be a whole number, 0 or more.</p>}
        {!available && <p className="text-destructive">"{entity}" is not in the model files right now.</p>}
        <ConditionEditor
          fields={spec.fields}
          conditions={draft.conditions}
          problems={problems}
          onChange={(next) => onDraftChange({ ...draft, conditions: next })}
        />
      </form>
      {output()}
    </>
  )
}
