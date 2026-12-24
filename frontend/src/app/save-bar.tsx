import { Button } from "@/components/ui/button"
import { parseNumber, type Edit } from "@/lib/edit"

/** Stays at the bottom of the schema, next to whichever form is being changed. */
export function SaveBar({ edit, stale, available, onSave, onDiscard }: {
  edit: Edit
  /** The entity changed on disk after the first unsaved change. */
  stale: boolean
  available: boolean
  onSave: () => void
  onDiscard: () => void
}) {
  // Text such as "1." reads as a number; only what does not holds up saving.
  const unreadable = Object.entries(edit.texts)
    .filter(([, text]) => parseNumber(text, { optional: true }) === undefined || text.trim() === "")
    .map(([name]) => name)
  return (
    <div role="region" aria-label="Unsaved changes" className="sticky bottom-0 z-10 space-y-2 border-t bg-card px-4 py-3">
      {stale && (
        <p role="alert" className="text-destructive">
          The file changed on disk since you started editing. Reload to see it; your unsaved changes are dropped.
        </p>
      )}
      {edit.error && <p role="alert" className="break-words text-destructive">Not saved: {edit.error}</p>}
      {unreadable.length > 0 && <p className="text-destructive">Enter a number for: {unreadable.join(", ")}.</p>}
      <div className="flex items-center gap-2">
        <p className="mr-auto text-muted-foreground">Unsaved changes</p>
        <Button type="button" variant="outline" size="sm" disabled={edit.saving} onClick={onDiscard}>
          {stale ? "Reload" : "Discard"}
        </Button>
        <Button type="button" size="sm" disabled={edit.saving || stale || !available || unreadable.length > 0} onClick={onSave}>
          {edit.saving ? "Saving…" : "Save"}
        </Button>
      </div>
    </div>
  )
}
