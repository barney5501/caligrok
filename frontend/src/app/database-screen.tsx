import { useId, useState } from "react"
import type { DatabaseUrl } from "@/api/database"
import type { DatabaseStatus, DatabaseTables } from "@/api/types"
import { Button } from "@/components/ui/button"
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card"
import { Input } from "@/components/ui/input"
import { Label } from "@/components/ui/label"
import { Switch } from "@/components/ui/switch"
import { useDatabaseStatus, useListTables, useModels } from "@/hooks/api"
import { DatabaseFill } from "./database-fill"
import { DatabaseModel } from "./database-model"
import { EmptyState } from "./notice"

interface Connection {
  url: DatabaseUrl
  listing: DatabaseTables
}

function Connect({ status }: { status: DatabaseStatus }) {
  const [url, setUrl] = useState("")
  const [useServer, setUseServer] = useState(status.env_url)
  const [connection, setConnection] = useState<Connection>()
  const list = useListTables()
  const models = useModels().data?.models ?? []
  // A preview of the fill holds for the files as they were then.
  const files = models.map((model) => `${model.model_id}:${model.model_digest}`).join()
  const urlId = useId()
  const serverId = useId()
  const ready = !list.isPending && (useServer || url.trim() !== "")

  // What is on screen belongs to one database; another URL starts over.
  const forget = () => {
    setConnection(undefined)
    list.reset()
  }
  const connect = () => {
    const chosen = useServer ? null : url
    forget()
    if (ready) list.mutate(chosen, { onSuccess: (listing) => setConnection({ url: chosen, listing }) })
  }

  return (
    <>
      <Card>
        <CardHeader>
          <CardTitle>Connect to PostgreSQL</CardTitle>
          <CardDescription>The URL stays in this page's memory and in the server while it uses it.</CardDescription>
        </CardHeader>
        <CardContent className="space-y-3">
          {status.env_url && (
            <div className="flex items-center gap-2">
              <Switch
                id={serverId}
                checked={useServer}
                disabled={list.isPending}
                onCheckedChange={(checked) => {
                  setUseServer(checked)
                  forget()
                }}
              />
              <Label htmlFor={serverId}>Use the server's DATABASE_URL</Label>
            </div>
          )}
          {!useServer && (
            <div className="grid gap-1.5">
              <Label htmlFor={urlId}>Database URL</Label>
              <Input
                id={urlId}
                type="password"
                autoComplete="off"
                spellCheck={false}
                className="font-mono"
                placeholder="postgresql://user:password@localhost:5432/app"
                value={url}
                disabled={list.isPending}
                onChange={(event) => {
                  setUrl(event.target.value)
                  forget()
                }}
                onKeyDown={(event) => event.key === "Enter" && connect()}
              />
            </div>
          )}
          {list.error && <p role="alert" className="whitespace-pre-wrap break-words text-destructive">{list.error.message}</p>}
          <Button type="button" disabled={!ready} onClick={connect}>
            {list.isPending ? "Connecting…" : "Connect"}
          </Button>
        </CardContent>
      </Card>
      {connection && (
        <>
          <DatabaseModel url={connection.url} listing={connection.listing} />
          <DatabaseFill key={files} url={connection.url} hasModels={models.length > 0} />
        </>
      )}
    </>
  )
}

export function DatabaseScreen() {
  const status = useDatabaseStatus()
  if (!status.data) {
    return status.error ? (
      <EmptyState title="The database screen is not available" tone="danger">{status.error.message}</EmptyState>
    ) : (
      <EmptyState title="Loading…" />
    )
  }
  if (!status.data.driver) {
    return <EmptyState title="The PostgreSQL driver is not installed">{status.data.install}</EmptyState>
  }
  return (
    <div className="min-h-0 flex-1 overflow-auto">
      <div className="mx-auto w-full max-w-4xl space-y-4 p-4">
        <h1 className="text-base font-semibold">Database</h1>
        <Connect status={status.data} />
      </div>
    </div>
  )
}
