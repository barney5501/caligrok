import { useState } from "react"
import { Database } from "lucide-react"
import { isApiError } from "@/api/errors"
import type { ModelSummary } from "@/api/types"
import { ThemeToggle } from "@/components/theme-toggle"
import { Button } from "@/components/ui/button"
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs"
import { useHealth, useModels } from "@/hooks/api"
import type { Edit } from "@/lib/edit"
import { cn } from "@/lib/utils"
import { DataPanel } from "./data-panel"
import { DatabaseScreen } from "./database-screen"
import { newDraft, type Draft } from "./draft"
import { Banner, EmptyState } from "./notice"
import { SchemaPanel } from "./schema-panel"

interface Selection {
  modelId: string
  entity: string
}

const selectionKey = ({ modelId, entity }: Selection) => `${modelId}:${entity}`

/**
 * The query's error, kept while it is asked again: a query without data forgets its
 * error on every poll, which would make the error states flicker.
 */
function useLastError(query: { error: Error | null; isSuccess: boolean }) {
  const [last, setLast] = useState<Error | null>(null)
  const error = query.error ?? (query.isSuccess ? null : last)
  if (error !== last) setLast(error)
  return error
}

function EntityList({ models, selected, onSelect }: {
  models: ModelSummary[]
  selected: Selection | undefined
  onSelect: (selection: Selection) => void
}) {
  return (
    <nav aria-label="Entities" className="max-h-52 shrink-0 overflow-auto border-b bg-sidebar p-2 md:max-h-none md:w-60 md:border-r md:border-b-0">
      {models.map((model) => (
        <div key={model.model_id} className="mb-2">
          {models.length > 1 && (
            <h2 className="truncate px-2 py-1.5 text-xs font-semibold text-muted-foreground" title={model.description}>
              {model.model_id}
            </h2>
          )}
          <ul>
            {model.entities.map((entity) => {
              const active = selected?.modelId === model.model_id && selected.entity === entity
              return (
                <li key={entity}>
                  <button
                    type="button"
                    aria-current={active ? "page" : undefined}
                    onClick={() => onSelect({ modelId: model.model_id, entity })}
                    className={cn(
                      "w-full truncate rounded-md px-2 py-1.5 text-left font-mono text-[13px]",
                      active ? "bg-sidebar-accent font-semibold text-sidebar-accent-foreground" : "hover:bg-muted",
                    )}
                  >
                    {entity}
                  </button>
                </li>
              )
            })}
          </ul>
        </div>
      ))}
    </nav>
  )
}

export function App() {
  const health = useHealth()
  const models = useModels()
  const healthError = useLastError(health)
  const modelsError = useLastError(models)
  const offline = [healthError, modelsError].some((error) => isApiError(error) && error.kind === "network")

  const [selected, setSelected] = useState<Selection>()
  const [screen, setScreen] = useState<"entities" | "database">("entities")
  // Once opened it stays mounted, so that leaving it does not forget the connection.
  const [databaseOpened, setDatabaseOpened] = useState(false)
  const openDatabase = () => {
    setScreen("database")
    setDatabaseOpened(true)
  }
  const openEntity = (selection: Selection) => {
    setSelected(selection)
    setScreen("entities")
  }
  // Kept here so that the controls survive switching entities and a file that is briefly broken.
  const [drafts, setDrafts] = useState<Record<string, Draft>>({})

  // Unsaved schema changes, by entity. Kept here for the same reason.
  const [edits, setEdits] = useState<Record<string, Edit | undefined>>({})

  const list = models.data?.models ?? []
  const loadErrors = models.data?.errors ?? []
  const first = list.find((model) => model.entities.length > 0)
  if (!selected && first) setSelected({ modelId: first.model_id, entity: first.entities[0] })

  const available = Boolean(
    selected && list.find((model) => model.model_id === selected.modelId)?.entities.includes(selected.entity),
  )

  function content() {
    if (!models.data) {
      if (offline) {
        return (
          <EmptyState title="The server is not running" tone="danger">
            Start it with <code className="font-mono">caligo serve</code>. This page connects by itself.
          </EmptyState>
        )
      }
      if (modelsError) return <EmptyState title="Could not read the model files" tone="danger">{modelsError.message}</EmptyState>
      return <EmptyState title="Loading model files…" />
    }
    if (!selected) {
      return loadErrors.length ? (
        <EmptyState title="No model file could be loaded">Fix the errors above. This page updates by itself.</EmptyState>
      ) : (
        <EmptyState title="No model files">
          Add a <code className="font-mono">*.caligo.toml</code> file to the folder that{" "}
          <code className="font-mono">caligo serve</code> reads (<code className="font-mono">./caligo</code> by default),
          or make one from the tables of a database.
          <Button type="button" className="mx-auto mt-4 flex" onClick={openDatabase}>Connect to a database</Button>
        </EmptyState>
      )
    }
    const key = selectionKey(selected)
    return (
      <Tabs defaultValue="data" className="min-h-0 flex-1">
        <div className="flex items-end justify-between gap-4 border-b bg-card px-4 pt-3">
          <h1 className="truncate pb-2 font-mono text-base font-semibold">{selected.entity}</h1>
          <TabsList aria-label="Entity views">
            <TabsTrigger value="data">Data</TabsTrigger>
            <TabsTrigger value="schema">Schema</TabsTrigger>
          </TabsList>
        </div>
        {/* Stays mounted, so that looking at the schema does not drop the generated rows. */}
        <TabsContent value="data" forceMount className="flex min-h-0 flex-col data-[state=inactive]:hidden">
          <DataPanel
            key={key}
            modelId={selected.modelId}
            entity={selected.entity}
            available={available}
            draft={drafts[key] ?? newDraft}
            onDraftChange={(draft) => setDrafts((all) => ({ ...all, [key]: draft }))}
          />
        </TabsContent>
        <TabsContent value="schema" className="flex min-h-0 flex-col">
          <SchemaPanel
            key={key}
            modelId={selected.modelId}
            entity={selected.entity}
            available={available}
            edit={edits[key]}
            onEdit={(update) => setEdits((all) => ({ ...all, [key]: update(all[key]) }))}
            onOpenEntity={(entity) => setSelected({ modelId: selected.modelId, entity })}
          />
        </TabsContent>
      </Tabs>
    )
  }

  return (
    <div className="flex min-h-dvh flex-col md:h-dvh">
      <header className="flex h-14 shrink-0 items-center justify-between border-b bg-card px-4">
        <div className="flex items-center gap-2.5 text-xl font-bold tracking-[-0.05em]">
          <img src="/logo.png" width="30" height="26" alt="" />
          Caligo
        </div>
        <div className="flex items-center gap-2">
          <Button
            type="button"
            variant={screen === "database" ? "secondary" : "ghost"}
            size="sm"
            aria-pressed={screen === "database"}
            onClick={screen === "database" ? () => setScreen("entities") : openDatabase}
          >
            <Database /> Database
          </Button>
          <ThemeToggle />
        </div>
      </header>
      {offline && models.data && (
        <Banner tone="danger">
          The server is not running. Start it with <code className="font-mono">caligo serve</code>.
        </Banner>
      )}
      {loadErrors.length > 0 && (
        <Banner tone="warning">
          <p className="font-semibold">
            {loadErrors.length === 1 ? "A model file could not be loaded" : `${loadErrors.length} problems in the model files`}
          </p>
          <ul className="max-h-28 overflow-auto font-mono text-xs break-words">
            {loadErrors.map((error) => <li key={error}>{error}</li>)}
          </ul>
        </Banner>
      )}
      <div className="flex min-h-0 flex-1 flex-col md:flex-row">
        {list.length > 0 && (
          <EntityList models={list} selected={screen === "entities" ? selected : undefined} onSelect={openEntity} />
        )}
        <main className="flex min-h-0 min-w-0 flex-1 flex-col">
          {/* Hidden rather than removed: generated rows live in these components. */}
          <div hidden={screen !== "entities"} className="flex min-h-0 flex-1 flex-col">{content()}</div>
          {databaseOpened && (
            <div hidden={screen !== "database"} className="flex min-h-0 flex-1 flex-col">
              <DatabaseScreen />
            </div>
          )}
        </main>
      </div>
    </div>
  )
}
