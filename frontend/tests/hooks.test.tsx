// @vitest-environment jsdom
import { QueryClientProvider } from "@tanstack/react-query"
import { cleanup, renderHook, waitFor } from "@testing-library/react"
import type { ReactNode } from "react"
import { afterEach, beforeAll, expect, inject, test } from "vitest"
import { setApiBaseUrl } from "@/api/client"
import { createQueryClient } from "@/api/query-client"
import { useLoadDemo, useModel, useModels } from "@/hooks/api"

beforeAll(() => setApiBaseUrl(inject("apiUrl")))
afterEach(cleanup)

function render<T>(hook: () => T) {
  const client = createQueryClient()
  const wrapper = ({ children }: { children: ReactNode }) => (
    <QueryClientProvider client={client}>{children}</QueryClientProvider>
  )
  return renderHook(hook, { wrapper })
}

test("useModel stays idle without an id", () => {
  const { result } = render(() => useModel(undefined))
  expect(result.current.fetchStatus).toBe("idle")
})

test("loading the demo refreshes the model list", async () => {
  const { result } = render(() => ({ models: useModels(), demo: useLoadDemo() }))
  await waitFor(() => expect(result.current.models.isSuccess).toBe(true))
  const fetchedAt = result.current.models.dataUpdatedAt

  await result.current.demo.mutateAsync()

  await waitFor(() => expect(result.current.models.dataUpdatedAt).toBeGreaterThan(fetchedAt))
  expect(result.current.models.data?.models.map((m) => m.model_id)).toContain("employee_management")
})
