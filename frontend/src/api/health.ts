import { api, type RequestOptions } from "./client"
import type { Health } from "./types"

export const getHealth = (options?: RequestOptions) =>
  api.get<Health>("/api/v1/health", { timeoutMs: 3_000, ...options })
