/**
 * The database screen. The URL goes to the server in the body of each request and is
 * kept in memory only.
 */
import { api, type RequestOptions } from "./client"
import type { CreatedModel, CreateModelRequest, DatabaseStatus, DatabaseTables } from "./types"

/** `null` stands for the server's own DATABASE_URL. */
export type DatabaseUrl = string | null

export const getDatabaseStatus = (options?: RequestOptions) => api.get<DatabaseStatus>("/api/v1/database", options)

export const listTables = (url: DatabaseUrl, options?: RequestOptions) =>
  api.post<DatabaseTables>("/api/v1/database/tables", { url }, options)

export const createModel = (body: CreateModelRequest, options?: RequestOptions) =>
  api.post<CreatedModel>("/api/v1/database/model", body, options)
