import { useContext } from "react"
import type { DistributionSpec, FieldSpec } from "@/api/types"
import { columnTypes, distributionKinds, fixedSource, newDistribution } from "@/lib/edit"
import { DistributionValues } from "./distribution-editor"
import { ChoiceField, NumberField } from "./inputs"
import { TextsContext } from "./texts"

export function ColumnEditor({ name, field, base, related, onChange }: {
  name: string
  field: FieldSpec
  /** The column before the unsaved changes. */
  base: FieldSpec
  /** A relationship sets this column. */
  related: boolean
  onChange: (field: FieldSpec) => void
}) {
  const nested = field.type === "object" || field.type === "array"
  const numeric = field.type === "integer" || field.type === "float"
  const fixed = fixedSource(field)
  const { distribution } = field
  const { texts, setText } = useContext(TextsContext)

  function changeKind(kind: string) {
    // What was typed for the other kind's values goes with its inputs.
    Object.keys(texts)
      .filter((input) => distribution && input.startsWith(`${name} ${distribution.kind} `))
      .forEach((input) => setText(input, undefined))
    if (kind === "none") return onChange({ ...field, distribution: null })
    // Going back to the kind the column had brings its values back.
    const next = base.distribution?.kind === kind
      ? base.distribution
      : newDistribution(kind as DistributionSpec["kind"], field)
    onChange({ ...field, distribution: next })
  }

  return (
    <div role="group" aria-label={`Column ${name}`} className="space-y-3 py-1">
      <div className="flex flex-wrap items-end gap-3">
        {!nested && (
          <ChoiceField
            label="Type"
            name={`${name} type`}
            value={field.type ?? "float"}
            options={columnTypes}
            onValue={(type) => onChange({ ...field, type: type as FieldSpec["type"] })}
          />
        )}
        {!field.primary_key && (
          <NumberField
            label="Null rate (0 to 1)"
            name={`${name} null rate`}
            value={field.nullable ? field.null_rate : 0}
            // Only a nullable column has nulls.
            onValue={(rate) => onChange({ ...field, null_rate: rate!, nullable: rate! > 0 || base.nullable })}
          />
        )}
        {(numeric || field.min != null || field.max != null) && (
          <>
            <NumberField label="Min" name={`${name} min`} value={field.min} optional onValue={(min) => onChange({ ...field, min })} />
            <NumberField label="Max" name={`${name} max`} value={field.max} optional onValue={(max) => onChange({ ...field, max })} />
          </>
        )}
        {field.type === "float" && (
          <NumberField
            label="Decimals"
            name={`${name} decimals`}
            value={field.decimals}
            optional
            integer
            onValue={(decimals) => onChange({ ...field, decimals })}
          />
        )}
        {!fixed && (
          <ChoiceField
            label="Distribution"
            name={`${name} distribution`}
            value={distribution?.kind ?? "none"}
            options={["none", ...distributionKinds]}
            onValue={changeKind}
          />
        )}
      </div>
      {fixed && <p className="text-muted-foreground">{fixed}</p>}
      {related && <p className="text-muted-foreground">A relationship sets this column; this is used where it says nothing.</p>}
      {!fixed && distribution && (
        <DistributionValues name={name} spec={distribution} onChange={(next) => onChange({ ...field, distribution: next })} />
      )}
    </div>
  )
}
