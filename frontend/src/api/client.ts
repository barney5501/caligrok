import { ApiError, describeDetail } from "./errors"

export const DEFAULT_TIMEOUT_MS = 30_000

/** Empty in the browser: requests are same-origin and Vite proxies them. Tests set it. */
let baseUrl = ""
export function setApiBaseUrl(url: string) {
  baseUrl = url.replace(/\/$/, "")
}

export interface RequestOptions {
  signal?: AbortSignal
  timeoutMs?: number
}

export type Query = Record<string, string | number | boolean | null | undefined>

interface SendOptions extends RequestOptions {
  method?: "GET" | "POST" | "PUT" | "DELETE"
  query?: Query
  body?: unknown
}

function buildUrl(path: string, query?: Query) {
  const params = new URLSearchParams()
  for (const [key, value] of Object.entries(query ?? {})) {
    if (value !== undefined && value !== null) params.set(key, String(value))
  }
  const search = params.toString()
  return `${baseUrl}${path}${search ? `?${search}` : ""}`
}

/** Send a request and return the raw body text of a successful response. */
async function send(path: string, options: SendOptions): Promise<string> {
  const { method = "GET", query, body, signal, timeoutMs = DEFAULT_TIMEOUT_MS } = options
  const timeout = AbortSignal.timeout(timeoutMs)
  let response: Response
  let text: string
  try {
    response = await fetch(buildUrl(path, query), {
      method,
      cache: "no-store", // generated and source records must never be cached on disk
      headers: body === undefined ? undefined : { "Content-Type": "application/json" },
      body: body === undefined ? undefined : JSON.stringify(body),
      signal: signal ? AbortSignal.any([signal, timeout]) : timeout,
    })
    text = await response.text()
  } catch (cause) {
    if (signal?.aborted) throw new ApiError("aborted", "The request was cancelled.", { cause })
    if (timeout.aborted) throw new ApiError("timeout", `The engine did not answer within ${timeoutMs / 1000}s.`, { cause })
    throw new ApiError("network", "Cannot reach the Caligo engine.", { cause })
  }
  if (response.ok) return text

  let detail: unknown
  try {
    detail = (JSON.parse(text) as { detail?: unknown }).detail
  } catch {
    detail = undefined
  }
  // A gateway status without a `detail` comes from the dev proxy, not from Caligo.
  if (detail === undefined && [502, 503, 504].includes(response.status)) {
    throw new ApiError("network", "Cannot reach the Caligo engine.", { status: response.status })
  }
  const message = describeDetail(detail) ?? `Request failed with status ${response.status}.`
  throw new ApiError("http", message, { status: response.status, detail })
}

async function json<T>(path: string, options: SendOptions): Promise<T> {
  const text = await send(path, options)
  try {
    return JSON.parse(text) as T
  } catch (cause) {
    throw new ApiError("parse", "The engine sent an unreadable response.", { cause })
  }
}

export const api = {
  get: <T>(path: string, options: Omit<SendOptions, "method" | "body"> = {}) => json<T>(path, options),
  post: <T>(path: string, body?: unknown, options: Omit<SendOptions, "method" | "body"> = {}) =>
    json<T>(path, { ...options, method: "POST", body }),
  put: <T>(path: string, body: unknown, options: Omit<SendOptions, "method" | "body"> = {}) =>
    json<T>(path, { ...options, method: "PUT", body }),
  delete: <T>(path: string, options: Omit<SendOptions, "method" | "body"> = {}) =>
    json<T>(path, { ...options, method: "DELETE" }),
  /** For TOML and other non-JSON responses. */
  text: (path: string, options: Omit<SendOptions, "method" | "body"> = {}) => send(path, options),
}

/** Save text the app already holds as a file on the user's machine. */
export function downloadFile(filename: string, content: string, type = "text/plain") {
  const url = URL.createObjectURL(new Blob([content], { type }))
  const link = document.createElement("a")
  link.href = url
  link.download = filename
  link.click()
  URL.revokeObjectURL(url)
}
