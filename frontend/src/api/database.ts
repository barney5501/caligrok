/**
 * The database screen. The URL goes to the server in the body of each request and is
 * kept in memory only.
 */
import { api, type RequestOptions } from "./client"
import type {
  CreatedModel,
  CreateModelRequest,
  DatabaseStatus,
  DatabaseTables,
  Filled,
  FillPreview,
  FillRequest,
} from "./types"

/** `null` stands for the server's own DATABASE_URL. */
export type DatabaseUrl = string | null

export const getDatabaseStatus = (options?: RequestOptions) => api.get<DatabaseStatus>("/api/v1/database", options)

export const listTables = (url: DatabaseUrl, options?: RequestOptions) =>
  api.post<DatabaseTables>("/api/v1/database/tables", { url }, options)

export const createModel = (body: CreateModelRequest, options?: RequestOptions) =>
  api.post<CreatedModel>("/api/v1/database/model", body, options)

// Counting and inserting rows take as long as the tables are big.
export const previewFill = (url: DatabaseUrl) =>
  api.post<FillPreview>("/api/v1/database/preview", { url }, { timeoutMs: 120_000 })

export const fillDatabase = (body: FillRequest) =>
  api.post<Filled>("/api/v1/database/fill", body, { timeoutMs: 30 * 60_000 })
