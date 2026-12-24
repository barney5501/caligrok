import { Plus, Trash2 } from "lucide-react"
import type { FieldSpec } from "@/api/types"
import { Button } from "@/components/ui/button"
import { Input } from "@/components/ui/input"
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select"
import {
  categoryText,
  columnKind,
  conditionColumns,
  defaultValue,
  operatorsFor,
  type Condition,
  type Operator,
} from "@/lib/conditions"

export function ConditionEditor({ fields, conditions, problems, onChange }: {
  fields: Record<string, FieldSpec>
  conditions: Condition[]
  problems: Map<number, string>
  onChange: (conditions: Condition[]) => void
}) {
  const columns = conditionColumns(fields)
  const change = (id: number, patch: Partial<Condition>) =>
    onChange(conditions.map((item) => (item.id === id ? { ...item, ...patch } : item)))

  function add() {
    const column = columns[0]
    const id = Math.max(0, ...conditions.map((item) => item.id)) + 1
    onChange([...conditions, { id, column, operator: "eq", value: defaultValue(columnKind(fields[column])) }])
  }

  function changeColumn(condition: Condition, column: string) {
    const kind = columnKind(fields[column])
    const keep = operatorsFor(kind).some((item) => item.value === condition.operator)
    change(condition.id, { column, operator: keep ? condition.operator : "eq", value: defaultValue(kind) })
  }

  return (
    <fieldset className="space-y-2">
      <legend className="sr-only">Column conditions</legend>
      {conditions.map((condition, index) => {
        const spec = columns.includes(condition.column) ? fields[condition.column] : undefined
        const kind = spec ? columnKind(spec) : "text"
        const suggestions = spec?.distribution?.categories
        const problem = problems.get(condition.id)
        const name = `Condition ${index + 1}`
        const valueProps = {
          "aria-label": `${name} value`,
          "aria-invalid": Boolean(problem),
        }
        return (
          <div key={condition.id} className="flex flex-wrap items-center gap-2">
            <Select value={spec ? condition.column : ""} onValueChange={(column) => changeColumn(condition, column)}>
              <SelectTrigger aria-label={`${name} column`} className="w-48 font-mono">
                <SelectValue placeholder={condition.column} />
              </SelectTrigger>
              <SelectContent>
                {columns.map((column) => <SelectItem key={column} value={column}>{column}</SelectItem>)}
              </SelectContent>
            </Select>
            <Select value={condition.operator} onValueChange={(operator) => change(condition.id, { operator: operator as Operator })}>
              <SelectTrigger aria-label={`${name} comparison`} className="w-20">
                <SelectValue />
              </SelectTrigger>
              <SelectContent>
                {operatorsFor(kind).map(({ value, label }) => <SelectItem key={value} value={value}>{label}</SelectItem>)}
              </SelectContent>
            </Select>
            {kind === "boolean" ? (
              <Select value={condition.value} onValueChange={(value) => change(condition.id, { value })}>
                <SelectTrigger {...valueProps} className="w-48"><SelectValue /></SelectTrigger>
                <SelectContent>
                  <SelectItem value="True">true</SelectItem>
                  <SelectItem value="False">false</SelectItem>
                </SelectContent>
              </Select>
            ) : (
              <>
                <Input
                  {...valueProps}
                  className="w-48"
                  value={condition.value}
                  placeholder={condition.operator === "in" ? "a, b, c" : "value"}
                  list={suggestions ? `values-${condition.id}` : undefined}
                  onChange={(event) => change(condition.id, { value: event.target.value })}
                />
                {suggestions && (
                  <datalist id={`values-${condition.id}`}>
                    {suggestions.map((value) => <option key={categoryText(value)} value={categoryText(value)} />)}
                  </datalist>
                )}
              </>
            )}
            <Button
              type="button"
              variant="ghost"
              size="icon-sm"
              aria-label={`Remove ${name.toLowerCase()}`}
              onClick={() => onChange(conditions.filter((item) => item.id !== condition.id))}
            >
              <Trash2 />
            </Button>
            {problem && <span className="text-destructive">{problem}</span>}
          </div>
        )
      })}
      <Button type="button" variant="outline" size="sm" onClick={add} disabled={columns.length === 0}>
        <Plus /> Add condition
      </Button>
    </fieldset>
  )
}
