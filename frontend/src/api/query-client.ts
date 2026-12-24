import { QueryClient } from "@tanstack/react-query"
import { isApiError } from "./errors"

export function createQueryClient() {
  return new QueryClient({
    defaultOptions: {
      queries: {
        // The engine is local: keep working when the browser thinks it is offline.
        networkMode: "always",
        staleTime: 10_000,
        // Retry only an unreachable engine; an error answer will not change.
        retry: (failures, error) => failures < 2 && isApiError(error) && error.kind === "network",
      },
      mutations: { networkMode: "always", retry: false },
    },
  })
}
