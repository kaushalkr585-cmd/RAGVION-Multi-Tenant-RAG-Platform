import { reconcileEvaluationSnapshot } from "./evaluationSync";
import { normalizeKnowledgeMode } from "./knowledgeMode";
import { type IngestionProgressEvent, parseSseProgressChunk } from "./uploadProgress";
import {
  AuthUser,
  BenchmarkRunResponse,
  ChatHistoryItem,
  ChatResponse,
  ChunkingStrategy,
  CrawlCollection,
  CrawlJob,
  CrawlMode,
  CrawlPage,
  DocumentEditRequest,
  DocumentEditResponse,
  DocumentPreviewResponse,
  DocumentSuggestionsResponse,
  DriveTestReport,
  EvaluationDataset,
  EvaluationRunSummary,
  EvaluationHistoryStats,
  EvaluationSample,
  ExperimentReport,
  GitHubBatchImportResponse,
  GitHubConnectorStatus,
  GitHubRepoListResponse,
  GitHubTreeResponse,
  NotionBatchImportResponse,
  NotionConnectorStatus,
  NotionPageListResponse,
  GoogleDriveConnectorStatus,
  GoogleDriveFile,
  GoogleDriveListResponse,
  GoogleDrivePickerConfig,
  ManagedDocument,
  ObservabilityStats,
  QueryMode,
  RagvionPreferences,
  RetrievalStrategy,
  StartCrawlResponse,
  TraceRecord,
  UserAccountState,
  WorkspaceItem,
} from "./types";

export const API_BASE = process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000/api/v1";

export function sanitizeRedirectPath(
  target: string | null | undefined,
  fallback = "/"
): string {
  if (typeof target !== "string") return fallback;
  const raw = target.trim();
  if (!raw) return fallback;
  let decoded = raw;
  try {
    decoded = decodeURIComponent(raw);
  } catch {
    return fallback;
  }
  for (const candidate of [raw, decoded]) {
    if (/[\x00-\x1f\x7f]/.test(candidate)) return fallback;
    if (candidate.includes("\\")) return fallback;
    if (!candidate.startsWith("/") || candidate.startsWith("//")) return fallback;
  }
  try {
    const parsed = new URL(raw, "https://ragvion.local");
    if (parsed.origin !== "https://ragvion.local") return fallback;
  } catch {
    return fallback;
  }
  return raw;
}

export class ApiError extends Error {
  constructor(message: string, public readonly status: number) {
    super(message);
    this.name = "ApiError";
  }
}

let refreshTokensRequest: Promise<boolean> | null = null;

const LEGACY_ACCESS_KEY = "ragvion_access_token";
const LEGACY_REFRESH_KEY = "ragvion_refresh_token";
const SESSION_HINT_KEY = "ragvion_auth_session_hint";
const AUTH_CSRF_COOKIE = "ragvion_csrf_token";

function scrubLegacyWebStorageTokens(): void {
  if (typeof window === "undefined") return;
  try {
    window.sessionStorage.removeItem(LEGACY_ACCESS_KEY);
    window.localStorage.removeItem(LEGACY_REFRESH_KEY);
  } catch {
    // Storage may be restricted in private browsing.
  }
}

export function getCookieValue(name: string): string | null {
  if (typeof document === "undefined") return null;
  const cookies = document.cookie ? document.cookie.split(";") : [];
  const prefix = `${name}=`;
  for (const rawCookie of cookies) {
    const trimmed = rawCookie.trim();
    if (trimmed.startsWith(prefix)) {
      return decodeURIComponent(trimmed.slice(prefix.length));
    }
  }
  return null;
}

export function getStoredTokens(): { accessToken: string | null; refreshToken: string | null } {
  scrubLegacyWebStorageTokens();
  // Tokens reside strictly in HttpOnly SameSite cookies, never readable Web Storage.
  return { accessToken: null, refreshToken: null };
}

export function setAuthSessionHint(signedIn: boolean): void {
  if (typeof window === "undefined") return;
  scrubLegacyWebStorageTokens();
  try {
    if (signedIn) {
      window.localStorage.setItem(SESSION_HINT_KEY, "1");
    } else {
      window.localStorage.removeItem(SESSION_HINT_KEY);
    }
  } catch {
    // Storage may be restricted in private browsing.
  }
}

export function hasClientSessionHint(): boolean {
  if (typeof window === "undefined") return false;
  scrubLegacyWebStorageTokens();
  try {
    if (getCookieValue(AUTH_CSRF_COOKIE)) return true;
    if (window.localStorage.getItem(SESSION_HINT_KEY) === "1") return true;
  } catch {
    return false;
  }
  return false;
}

export function setStoredTokens(accessToken?: string | null, refreshToken?: string | null): void {
  if (typeof window === "undefined") return;
  scrubLegacyWebStorageTokens();
  if (accessToken || refreshToken || getCookieValue(AUTH_CSRF_COOKIE)) {
    setAuthSessionHint(true);
  } else if (accessToken === null && refreshToken === null) {
    setAuthSessionHint(false);
  }
}

export function clearStoredTokens(): void {
  if (typeof window === "undefined") return;
  scrubLegacyWebStorageTokens();
  setAuthSessionHint(false);
}

function normalizeConnectionError(err: unknown): Error {
  if (err instanceof DOMException && err.name === "AbortError") {
    return err as unknown as Error;
  }
  if (err instanceof Error && err.name === "AbortError") {
    return err;
  }
  const msg = err instanceof Error ? err.message : String(err || "");
  if (
    err instanceof TypeError ||
    /failed to fetch|networkerror|err_connection_refused|load failed/i.test(msg)
  ) {
    return new Error(
      `Cannot connect to Ragvion backend at ${API_BASE}. Make sure the FastAPI server is running and reachable.`
    );
  }
  return err instanceof Error ? err : new Error(msg || "Unexpected network error");
}

function linkAbortSignals(
  externalSignal?: AbortSignal,
  timeoutMs = 25000
): { signal: AbortSignal; cleanup: () => void; didTimeout: () => boolean } {
  const controller = new AbortController();
  let timedOut = false;

  let timer: ReturnType<typeof setTimeout> | null = null;
  if (timeoutMs > 0) {
    timer = setTimeout(() => {
      timedOut = true;
      controller.abort();
    }, timeoutMs);
  }

  const onExternalAbort = () => controller.abort();
  if (externalSignal) {
    if (externalSignal.aborted) {
      controller.abort();
    } else {
      externalSignal.addEventListener("abort", onExternalAbort, { once: true });
    }
  }

  return {
    signal: controller.signal,
    didTimeout: () => timedOut,
    cleanup: () => {
      if (timer !== null) {
        clearTimeout(timer);
      }
      if (externalSignal) {
        externalSignal.removeEventListener("abort", onExternalAbort);
      }
    },
  };
}

async function refreshAccessSession(): Promise<boolean> {
  if (!refreshTokensRequest) {
    refreshTokensRequest = (async () => {
      const csrfToken = getCookieValue(AUTH_CSRF_COOKIE);
      const headers: Record<string, string> = { "Content-Type": "application/json" };
      if (csrfToken) headers["X-CSRF-Token"] = csrfToken;
      let refreshRes: Response;
      const refreshController = new AbortController();
      const refreshTimer = setTimeout(() => refreshController.abort(), 15000);
      try {
        refreshRes = await fetch(`${API_BASE}/auth/refresh`, {
          method: "POST",
          headers,
          credentials: "include",
          body: JSON.stringify({}),
          signal: refreshController.signal,
        });
      } catch (error) {
        if (error instanceof DOMException && error.name === "AbortError") {
          throw new ApiError("Session refresh timed out. Please try again.", 504);
        }
        throw normalizeConnectionError(error);
      } finally {
        clearTimeout(refreshTimer);
      }
      if (refreshRes.ok) {
        setAuthSessionHint(true);
        return true;
      }
      if (refreshRes.status === 400 || refreshRes.status === 401 || refreshRes.status === 403) clearStoredTokens();
      else throw new ApiError("Session refresh is temporarily unavailable.", refreshRes.status);
      return false;
    })().finally(() => {
      refreshTokensRequest = null;
    });
  }
  return refreshTokensRequest;
}

async function apiFetch(
  path: string,
  init: RequestInit = {},
  retry = true,
  timeoutMs = 30000
): Promise<Response> {
  const headers = new Headers(init.headers || {});
  const method = (init.method || "GET").toUpperCase();
  if (!["GET", "HEAD", "OPTIONS"].includes(method)) {
    const csrfToken = getCookieValue(AUTH_CSRF_COOKIE);
    if (csrfToken && !headers.has("X-CSRF-Token")) {
      headers.set("X-CSRF-Token", csrfToken);
    }
  }

  const { signal, cleanup, didTimeout } = linkAbortSignals(
    init.signal ?? undefined,
    timeoutMs
  );

  let res: Response;
  try {
    res = await fetch(`${API_BASE}${path}`, {
      ...init,
      headers,
      signal,
      credentials: "include",
    });
  } catch (err) {
    cleanup();
    if (didTimeout()) {
      throw new Error(`Request to ${path} timed out after ${Math.round(timeoutMs / 1000)}s.`);
    }
    throw normalizeConnectionError(err);
  }
  cleanup();

  const mayRefreshSession = !path.startsWith("/auth/") || path === "/auth/me";
  if (res.status === 401 && retry && mayRefreshSession) {
    if (await refreshAccessSession()) return apiFetch(path, init, false, timeoutMs);
  }
  return res;
}

async function parseJsonOrThrow<T>(res: Response, fallbackMsg: string): Promise<T> {
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    const detail = typeof err.detail === "string" ? err.detail : err.message;
    throw new ApiError(detail || fallbackMsg, res.status);
  }
  return res.json();
}

export interface StreamHandlers {
  onStatus?: (payload: { stage: string; message: string; request_id?: string }) => void;
  onToken: (delta: string) => void;
  onSources: (payload: { strategy?: string; sources?: any[]; citations?: any[] }) => void;
  onMetadata: (payload: any) => void;
  onDone: () => void;
  onError: (err: string) => void;
}

// ---------- Authentication API ----------

export interface AuthTokenResponse {
  access_token: string;
  refresh_token: string;
  user: AuthUser;
  redirect_to?: string | null;
}

export async function authRegister(params: {
  name: string;
  email: string;
  password: string;
}): Promise<AuthTokenResponse> {
  const res = await apiFetch("/auth/register", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(params),
  });
  const data = await parseJsonOrThrow<AuthTokenResponse>(res, "Registration failed");
  setStoredTokens(data.access_token, data.refresh_token);
  return data;
}

export async function authLogin(params: { email: string; password: string }): Promise<AuthTokenResponse> {
  const res = await apiFetch("/auth/login", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(params),
  });
  const data = await parseJsonOrThrow<AuthTokenResponse>(res, "Invalid email or password");
  setStoredTokens(data.access_token, data.refresh_token);
  return data;
}

export async function authLogout(): Promise<void> {
  await apiFetch("/auth/logout", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({}),
  }).catch(() => {});
  clearStoredTokens();
}

export async function authMe(): Promise<AuthUser> {
  const res = await apiFetch("/auth/me");
  return parseJsonOrThrow<AuthUser>(res, "Not authenticated");
}

export async function authForgotPassword(email: string): Promise<{ message: string; token_preview?: string }> {
  const res = await apiFetch("/auth/forgot-password", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ email }),
  });
  return parseJsonOrThrow(res, "Password reset request failed");
}

export async function authResetPassword(token: string, newPassword: string): Promise<{ status: string }> {
  const res = await apiFetch("/auth/reset-password", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ token, new_password: newPassword }),
  });
  return parseJsonOrThrow(res, "Password reset failed");
}

export async function authChangePassword(currentPassword: string, newPassword: string): Promise<void> {
  const res = await apiFetch("/auth/change-password", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ current_password: currentPassword, new_password: newPassword }),
  });
  await parseJsonOrThrow(res, "Password update failed");
}

export async function authGetGoogleUrl(
  redirectTo = "/"
): Promise<{ authorization_url: string; state: string }> {
  const safeDest = redirectTo.startsWith("/") ? redirectTo : "/";
  const sp = new URLSearchParams({ redirect_to: safeDest });
  if (typeof window !== "undefined" && window.location?.origin) {
    sp.set("redirect_uri", `${window.location.origin}/auth/callback`);
  }
  const res = await apiFetch(`/auth/google/url?${sp.toString()}`);
  const data = await parseJsonOrThrow<{
    authorization_url?: string;
    auth_url?: string;
    state: string;
  }>(res, "Google OAuth is not configured");
  const targetUrl = data.authorization_url || data.auth_url;
  if (!targetUrl || !targetUrl.startsWith("http")) {
    throw new Error("Server returned an invalid Google OAuth authorization URL.");
  }
  return { authorization_url: targetUrl, state: data.state };
}

export async function authGoogleCallback(code: string, state: string): Promise<AuthTokenResponse> {
  const redirectUri =
    typeof window !== "undefined" && window.location?.origin
      ? `${window.location.origin}/auth/callback`
      : undefined;
  const res = await apiFetch("/auth/google/callback", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ code, state, redirect_uri: redirectUri }),
  });
  const data = await parseJsonOrThrow<AuthTokenResponse>(res, "Google sign-in callback failed");
  setStoredTokens(data.access_token, data.refresh_token);
  return data;
}

// ---------- Health & Workspaces ----------

export async function checkBackendHealth(): Promise<boolean> {
  try {
    const res = await fetch(`${API_BASE}/health`, { credentials: "include" });
    return res.ok;
  } catch {
    return false;
  }
}

export async function listWorkspaces(): Promise<WorkspaceItem[]> {
  const res = await apiFetch("/workspaces");
  return parseJsonOrThrow(res, "Failed to load workspaces");
}

export async function createWorkspace(name: string, description?: string): Promise<WorkspaceItem> {
  const res = await apiFetch("/workspaces", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ name, description }),
  });
  return parseJsonOrThrow(res, "Failed to create workspace");
}

export async function deleteWorkspace(
  workspaceId: string
): Promise<{ status: string; workspace_id: string }> {
  const res = await apiFetch(`/workspaces/${encodeURIComponent(workspaceId)}`, {
    method: "DELETE",
  });
  return parseJsonOrThrow(res, "Failed to delete workspace");
}

// ---------- Documents & Ingestion Vault ----------

export async function listDocuments(workspaceId?: string): Promise<ManagedDocument[]> {
  const qs = workspaceId ? `?workspace_id=${encodeURIComponent(workspaceId)}` : "";
  const res = await apiFetch(`/documents${qs}`);
  const rows = await parseJsonOrThrow<any[]>(res, "Failed to load documents");
  return rows.map((r) => ({
    id: r.document_id,
    workspaceId: r.workspace_id,
    filename: r.filename,
    fileType: r.file_type,
    fileSizeBytes: r.file_size_bytes || 0,
    source:
      r.source === "google_drive"
        ? "google_drive"
        : r.source === "github"
        ? "github"
        : r.source === "notion"
        ? "notion"
        : r.source === "web"
        ? "web"
        : "local",
    sourceUrl: r.source_url ?? null,
    canonicalUrl: r.canonical_url ?? null,
    pageTitle: r.page_title ?? null,
    crawlCollectionId: r.crawl_collection_id ?? null,
    fetchedAt: r.fetched_at ?? null,
    lastModified: r.last_modified ?? null,
    extractionStatus: r.extraction_status ?? null,
    totalChunks: r.total_chunks || r.chunk_count || 0,
    processedChunks: r.processed_chunks ?? 0,
    selected: r.status === "completed",
    strategy: r.chunking_strategy,
    status: r.status,
    currentStage: r.current_stage ?? null,
    progressPct: r.progress_pct ?? (r.status === "completed" ? 100 : 0),
    retryCount: r.retry_count ?? 0,
    jobId: r.job_id ?? null,
    errorDetails: r.error_details,
    startedAt: r.started_at ?? null,
    completedAt: r.completed_at ?? null,
    createdAt: r.created_at,
  }));
}

export interface DocumentUploadLimits {
  max_upload_size_mb: number;
  max_upload_size_bytes: number;
  allowed_extensions: string[];
}

export async function getDocumentLimits(): Promise<DocumentUploadLimits> {
  try {
    const res = await fetch(`${API_BASE}/documents/limits`);
    if (res.ok) {
      return await res.json();
    }
  } catch {
    // network or backend down fallback
  }
  return {
    max_upload_size_mb: 50,
    max_upload_size_bytes: 50 * 1024 * 1024,
    allowed_extensions: [".pdf", ".docx", ".txt", ".md", ".csv", ".xlsx"],
  };
}

export interface UploadProgressEvent {
  loadedBytes: number;
  totalBytes: number;
  percentage: number;
}

export interface DocumentUploadResponsePayload {
  document_id: string;
  filename: string;
  total_chunks: number;
  duration_ms: number;
  status: string;
  job_id?: string | null;
  message?: string | null;
}

export interface DocumentUploadOptions {
  onProgress?: (progress: UploadProgressEvent) => void;
  idempotencyKey?: string;
  clientDocumentId?: string;
  signal?: AbortSignal;
  stallTimeoutMs?: number;
  responseTimeoutMs?: number;
  responseTimeoutMessage?: string;
}

async function xhrMultipartUpload<T>(
  path: string,
  buildFormData: () => FormData,
  fallbackErrorMsg: string,
  options: DocumentUploadOptions & {
    includeAuth?: boolean;
    retryOn401?: boolean;
    withCredentials?: boolean;
    extraHeaders?: Record<string, string>;
  } = {}
): Promise<T> {
  const {
    onProgress,
    idempotencyKey,
    signal,
    stallTimeoutMs = 60000,
    responseTimeoutMs = 120000,
    responseTimeoutMessage = "Server took too long to queue uploaded document.",
    includeAuth = true,
    retryOn401 = true,
    withCredentials = includeAuth,
    extraHeaders,
  } = options;

  const executeAttempt = (allowRetry: boolean): Promise<T> =>
    new Promise<T>((resolve, reject) => {
      if (signal?.aborted) {
        const abortErr = new Error("Upload cancelled.");
        abortErr.name = "AbortError";
        reject(abortErr);
        return;
      }

      const xhr = new XMLHttpRequest();
      let settled = false;
      let inactivityTimer: ReturnType<typeof setTimeout> | null = null;

      const clearTimers = () => {
        if (inactivityTimer !== null) {
          clearTimeout(inactivityTimer);
          inactivityTimer = null;
        }
        if (signal) {
          signal.removeEventListener("abort", handleAbort);
        }
      };

      const resetTimer = (ms: number, message: string) => {
        if (inactivityTimer !== null) clearTimeout(inactivityTimer);
        inactivityTimer = setTimeout(() => {
          if (settled) return;
          settled = true;
          try {
            xhr.abort();
          } catch {
            // ignore
          }
          clearTimers();
          reject(new Error(message));
        }, ms);
      };

      const handleAbort = () => {
        if (settled) return;
        settled = true;
        try {
          xhr.abort();
        } catch {
          // ignore
        }
        clearTimers();
        const abortErr = new Error("Upload cancelled.");
        abortErr.name = "AbortError";
        reject(abortErr);
      };

      if (signal) {
        signal.addEventListener("abort", handleAbort, { once: true });
      }

      xhr.open("POST", `${API_BASE}${path}`, true);
      xhr.withCredentials = withCredentials;
      xhr.timeout = 0; // Do not cap active large-file transfers by total elapsed wall-clock time

      if (includeAuth) {
        const csrfToken = getCookieValue(AUTH_CSRF_COOKIE);
        if (csrfToken) {
          xhr.setRequestHeader("X-CSRF-Token", csrfToken);
        }
      }
      if (extraHeaders) {
        for (const [k, v] of Object.entries(extraHeaders)) {
          if (v) xhr.setRequestHeader(k, v);
        }
      }
      if (idempotencyKey) {
        xhr.setRequestHeader("Idempotency-Key", idempotencyKey);
      }

      resetTimer(stallTimeoutMs, "Upload stalled without network progress for 60s.");

      xhr.upload.onprogress = (evt: ProgressEvent<EventTarget>) => {
        if (settled) return;
        resetTimer(stallTimeoutMs, "Upload stalled without network progress for 60s.");
        const totalBytes = evt.lengthComputable && evt.total > 0 ? evt.total : 0;
        const loadedBytes = Math.max(0, evt.loaded || 0);
        const percentage =
          totalBytes > 0
            ? Math.max(0, Math.min(100, Math.round((loadedBytes / totalBytes) * 100)))
            : 0;
        onProgress?.({ loadedBytes, totalBytes, percentage });
      };

      xhr.upload.onload = () => {
        if (settled) return;
        // Bytes finished transferring; wait generously for server to validate/index or enqueue job
        resetTimer(responseTimeoutMs, responseTimeoutMessage);
      };

      xhr.onerror = () => {
        if (settled) return;
        settled = true;
        clearTimers();
        reject(new Error("Network connection failed while uploading file. Please retry."));
      };

      xhr.onabort = () => {
        if (settled) return;
        settled = true;
        clearTimers();
        const abortErr = new Error("Upload cancelled.");
        abortErr.name = "AbortError";
        reject(abortErr);
      };

      xhr.onload = async () => {
        if (settled) return;
        clearTimers();

        if (xhr.status === 401 && allowRetry && includeAuth) {
          try {
            const refreshed = await refreshAccessSession();
            if (refreshed) {
              settled = true;
              resolve(await executeAttempt(false));
              return;
            }
          } catch (refreshErr) {
            settled = true;
            reject(refreshErr);
            return;
          }
        }

        settled = true;
        let parsed: any = {};
        try {
          parsed = xhr.responseText ? JSON.parse(xhr.responseText) : {};
        } catch {
          parsed = {};
        }

        if (xhr.status >= 200 && xhr.status < 300) {
          resolve(parsed as T);
          return;
        }
        const detail =
          typeof parsed.detail === "string" ? parsed.detail : parsed.message;
        reject(new ApiError(detail || fallbackErrorMsg, xhr.status));
      };

      xhr.send(buildFormData());
    });

  return executeAttempt(retryOn401);
}

export async function uploadDocumentWithProgress(
  file: File,
  strategy: ChunkingStrategy = "recursive",
  workspaceId?: string,
  chunkSize = 500,
  asyncProcess = true,
  options: DocumentUploadOptions = {}
): Promise<DocumentUploadResponsePayload> {
  const params = new URLSearchParams({
    strategy,
    chunk_size: String(chunkSize),
    async_process: String(asyncProcess),
  });
  if (workspaceId) params.set("workspace_id", workspaceId);

  return xhrMultipartUpload<DocumentUploadResponsePayload>(
    `/documents/upload?${params.toString()}`,
    () => {
      const formData = new FormData();
      formData.append("file", file);
      return formData;
    },
    "Document upload failed",
    {
      ...options,
      onProgress: options.onProgress
        ? (p) =>
            options.onProgress?.({
              loadedBytes: p.loadedBytes,
              totalBytes: p.totalBytes > 0 ? p.totalBytes : file.size,
              percentage:
                p.totalBytes > 0
                  ? p.percentage
                  : file.size > 0
                  ? Math.max(0, Math.min(100, Math.round((p.loadedBytes / file.size) * 100)))
                  : 0,
            })
        : undefined,
      includeAuth: true,
      retryOn401: true,
    }
  );
}

export async function uploadDocument(
  file: File,
  strategy: ChunkingStrategy = "recursive",
  workspaceId?: string,
  chunkSize = 500,
  asyncProcess = true
): Promise<DocumentUploadResponsePayload> {
  return uploadDocumentWithProgress(file, strategy, workspaceId, chunkSize, asyncProcess);
}

export interface DocumentStatusResponse {
  document_id: string;
  job_id?: string | null;
  filename: string;
  status: ManagedDocument["status"];
  current_stage?: string | null;
  progress_pct: number;
  progress_percentage?: number;
  chunk_count: number;
  total_chunks?: number;
  processed_chunks?: number;
  retry_count?: number;
  chunking_strategy?: ChunkingStrategy;
  error_details?: string | null;
  error_message?: string | null;
  started_at?: string | null;
  completed_at?: string | null;
}

export async function getDocumentStatus(documentId: string): Promise<DocumentStatusResponse> {
  const res = await apiFetch(`/documents/${encodeURIComponent(documentId)}/status`);
  return parseJsonOrThrow(res, "Failed to fetch document status");
}

export async function getDocumentsStatusBatch(
  documentIds: string[]
): Promise<DocumentStatusResponse[]> {
  if (documentIds.length === 0) return [];
  const res = await apiFetch("/documents/status/batch", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ document_ids: documentIds.slice(0, 100) }),
  });
  const parsed = await parseJsonOrThrow<{ statuses: DocumentStatusResponse[] }>(
    res,
    "Failed to fetch document statuses"
  );
  return parsed.statuses || [];
}

export async function cancelDocumentProcessing(
  documentId: string
): Promise<DocumentStatusResponse> {
  const res = await apiFetch(`/documents/${encodeURIComponent(documentId)}/cancel`, {
    method: "POST",
  });
  return parseJsonOrThrow(res, "Failed to cancel document processing");
}

export async function rechunkDocument(
  documentId: string,
  strategy: ChunkingStrategy,
  asyncProcess = true
): Promise<any> {
  const params = new URLSearchParams({
    strategy,
    async_process: String(asyncProcess),
  });
  const res = await apiFetch(
    `/documents/${encodeURIComponent(documentId)}/rechunk?${params.toString()}`,
    { method: "POST" }
  );
  return parseJsonOrThrow(res, "Failed to re-chunk document");
}

export async function retryDocument(documentId: string, asyncProcess = true): Promise<any> {
  const res = await apiFetch(`/documents/${encodeURIComponent(documentId)}/retry?async_process=${asyncProcess}`, {
    method: "POST",
  });
  return parseJsonOrThrow(res, "Failed to retry ingestion");
}

export async function deleteDocument(documentId: string): Promise<void> {
  const res = await apiFetch(`/documents/${encodeURIComponent(documentId)}`, { method: "DELETE" });
  await parseJsonOrThrow(res, "Failed to delete document");
}

// ---------- Conversations & Chat ----------

export async function listConversations(workspaceId?: string, search?: string, archived = false): Promise<any[]> {
  const params = new URLSearchParams();
  if (workspaceId) params.set("workspace_id", workspaceId);
  if (search) params.set("search", search);
  if (archived) params.set("archived", "true");
  const qs = params.toString() ? `?${params.toString()}` : "";
  const res = await apiFetch(`/chat/conversations${qs}`);
  return parseJsonOrThrow(res, "Failed to load conversations");
}

export async function createConversation(title: string, workspaceId?: string): Promise<any> {
  const res = await apiFetch("/chat/conversations", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ title, workspace_id: workspaceId }),
  });
  return parseJsonOrThrow(res, "Failed to create conversation");
}

export async function getConversation(conversationId: string, signal?: AbortSignal): Promise<any> {
  const res = await apiFetch(`/chat/conversations/${encodeURIComponent(conversationId)}`, { signal });
  return parseJsonOrThrow(res, "Failed to load conversation");
}

export async function renameConversation(conversationId: string, title: string): Promise<any> {
  const res = await apiFetch(`/chat/conversations/${encodeURIComponent(conversationId)}`, {
    method: "PATCH",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ title }),
  });
  return parseJsonOrThrow(res, "Failed to rename conversation");
}

export async function deleteConversation(conversationId: string): Promise<void> {
  const res = await apiFetch(`/chat/conversations/${encodeURIComponent(conversationId)}`, {
    method: "DELETE",
  });
  await parseJsonOrThrow(res, "Failed to delete conversation");
}

export async function updateConversationState(
  conversationId: string,
  state: { is_pinned?: boolean; is_unread?: boolean; is_archived?: boolean }
): Promise<any> {
  const res = await apiFetch(`/chat/conversations/${encodeURIComponent(conversationId)}/state`, {
    method: "PATCH",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(state),
  });
  return parseJsonOrThrow(res, "Failed to update conversation");
}

export async function editConversationMessage(
  conversationId: string,
  messageId: string,
  content: string
): Promise<{ message_id: string; content: string; discarded_later_turns: number }> {
  const res = await apiFetch(
    `/chat/conversations/${encodeURIComponent(conversationId)}/messages/${encodeURIComponent(messageId)}`,
    {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ content }),
    }
  );
  return parseJsonOrThrow(res, "Failed to edit message");
}

export async function getConversationMessages(
  conversationId: string,
  options: { limit?: number; offset?: number; beforeMessageId?: string; signal?: AbortSignal } = {}
): Promise<any[]> {
  const params = new URLSearchParams({
    limit: String(options.limit ?? 100),
    offset: String(options.offset ?? 0),
  });
  if (options.beforeMessageId) params.set("before_message_id", options.beforeMessageId);
  const res = await apiFetch(
    `/chat/conversations/${encodeURIComponent(conversationId)}/messages?${params.toString()}`,
    { signal: options.signal }
  );
  return parseJsonOrThrow(res, "Failed to load messages");
}

export async function sendChatCompletion(params: {
  message: string;
  selectedContext?: string;
  conversationId?: string;
  workspaceId?: string;
  history?: ChatHistoryItem[];
  strategy: RetrievalStrategy;
  queryMode: QueryMode;
  knowledgeMode?: import("./types").KnowledgeMode;
  topK: number;
  documentId?: string;
  documentIds?: string[];
  suggestionEvidence?: import("./types").SuggestionProvenanceInput;
  replaceMessageId?: string;
  signal?: AbortSignal;
}): Promise<ChatResponse> {
  const res = await apiFetch("/chat/completions", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    signal: params.signal,
    body: JSON.stringify({
      message: params.message,
      selected_context: params.selectedContext || null,
      context_type: params.selectedContext ? "text_selection" : null,
      conversation_id: params.conversationId || null,
      replace_message_id: params.replaceMessageId || null,
      workspace_id: params.workspaceId || null,
      history: params.history || null,
      strategy: params.strategy,
      query_mode: params.queryMode,
      knowledge_mode: normalizeKnowledgeMode(params.knowledgeMode),
      top_k: params.topK,
      document_id: params.documentId || null,
      document_ids: params.documentIds?.length ? params.documentIds : null,
      suggestion_evidence: params.suggestionEvidence || null,
      enable_guardrails: true,
    }),
  });
  return parseJsonOrThrow<ChatResponse>(res, "Chat request failed");
}

async function consumeSSEStream(
  res: Response,
  handlers: StreamHandlers,
  externalSignal?: AbortSignal,
  idleTimeoutMs = 35000
): Promise<void> {
  if (!res.body) {
    throw new Error("Streaming response body missing from backend.");
  }

  const reader = res.body.getReader();
  const decoder = new TextDecoder("utf-8");
  let buffer = "";
  let currentEvent = "message";
  let dataLines: string[] = [];
  let receivedDone = false;
  let receivedAnyContent = false;
  let receivedStreamError = false;

  const flushEvent = () => {
    if (dataLines.length === 0) {
      currentEvent = "message";
      return;
    }

    const jsonStr = dataLines.join("\n").trim();
    const eventType = currentEvent;
    currentEvent = "message";
    dataLines = [];
    if (!jsonStr) return;

    let parsed: any;
    try {
      parsed = JSON.parse(jsonStr);
    } catch {
      return;
    }

    // IMPORTANT: Dispatch handlers OUTSIDE JSON.parse try/catch so thrown stream errors are never swallowed
    let receivedError = false;
    if (eventType === "status") {
      handlers.onStatus?.(parsed);
    } else if (eventType === "token" && parsed.delta) {
      receivedAnyContent = true;
      handlers.onToken(parsed.delta);
    } else if (eventType === "sources") {
      handlers.onSources(parsed);
    } else if (eventType === "metadata") {
      handlers.onMetadata(parsed);
    } else if (eventType === "done") {
      receivedDone = true;
      handlers.onDone();
    } else if (eventType === "error") {
      receivedError = true;
      const stagePrefix = parsed.stage ? `[${parsed.stage}] ` : "";
      handlers.onError(`${stagePrefix}${parsed.error || "RAG pipeline execution error"}`);
    }
    if (receivedError) {
      receivedStreamError = true;
    }
  };

  const dispatchLine = (rawLine: string) => {
    const line = rawLine.replace(/\r$/, "");
    if (!line.trim()) {
      flushEvent();
      return;
    }
    if (line.startsWith(":")) return; // SSE comment / keepalive
    if (line.startsWith("event:")) {
      currentEvent = line.slice(6).trim() || "message";
      return;
    }
    if (line.startsWith("data:")) {
      dataLines.push(line.slice(5).trimStart());
    }
  };

  try {
    while (true) {
      if (externalSignal?.aborted) {
        await reader.cancel().catch(() => {});
        throw new DOMException("Generation stopped by user.", "AbortError");
      }

      let timeoutId: ReturnType<typeof setTimeout> | undefined;
      const readResult = await Promise.race([
        reader.read(),
        new Promise<never>((_, reject) => {
          timeoutId = setTimeout(() => {
            reader.cancel().catch(() => {});
            reject(
              new Error(
                "Response stream timed out waiting for the backend. Click Retry to try again."
              )
            );
          }, idleTimeoutMs);
        }),
      ]).finally(() => {
        if (timeoutId) clearTimeout(timeoutId);
      });

      const { done, value } = readResult;
      if (done) {
        buffer += decoder.decode();
        break;
      }

      buffer += decoder.decode(value, { stream: true });
      const lines = buffer.split("\n");
      buffer = lines.pop() || "";

      for (const line of lines) {
        dispatchLine(line);
      }
    }

    if (buffer.trim()) {
      dispatchLine(buffer);
    }
    flushEvent();

    if (!receivedDone && !receivedAnyContent && !receivedStreamError) {
      throw new Error(
        "The backend closed the stream before producing an answer. Check backend logs or retry."
      );
    }
  } finally {
    reader.releaseLock();
  }
}

export async function streamChatCompletion(
  params: {
    message: string;
    selectedContext?: string;
    conversationId?: string;
    workspaceId?: string;
    history?: ChatHistoryItem[];
    strategy: RetrievalStrategy;
    queryMode: QueryMode;
    knowledgeMode?: import("./types").KnowledgeMode;
    topK: number;
    documentId?: string;
    documentIds?: string[];
    suggestionEvidence?: import("./types").SuggestionProvenanceInput;
    replaceMessageId?: string;
    signal?: AbortSignal;
  },
  handlers: StreamHandlers
): Promise<void> {
  const res = await apiFetch(
    "/chat/stream",
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      signal: params.signal,
      body: JSON.stringify({
        message: params.message,
        selected_context: params.selectedContext || null,
        context_type: params.selectedContext ? "text_selection" : null,
        conversation_id: params.conversationId || null,
        replace_message_id: params.replaceMessageId || null,
        workspace_id: params.workspaceId || null,
        history: params.history || null,
        strategy: params.strategy,
        query_mode: params.queryMode,
        knowledge_mode: normalizeKnowledgeMode(params.knowledgeMode),
        top_k: params.topK,
        document_id: params.documentId || null,
        document_ids: params.documentIds?.length ? params.documentIds : null,
        suggestion_evidence: params.suggestionEvidence || null,
        enable_guardrails: true,
      }),
    },
    true,
    45000
  );

  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error(err.detail || `Streaming endpoint error (HTTP ${res.status})`);
  }

  await consumeSSEStream(res, handlers, params.signal);
}

// ---------- Google Drive Connector (Per-User OAuth2, Picker & Browser) ----------

export async function getDriveStatus(): Promise<GoogleDriveConnectorStatus> {
  const res = await apiFetch("/connectors/gdrive/status");
  return parseJsonOrThrow(res, "Failed to get Drive status");
}

export async function getDriveOAuthUrl(params?: {
  redirectTo?: string;
  redirectUri?: string;
  scopeMode?: "full" | "picker_only";
  switchAccount?: boolean;
}): Promise<{ authorization_url: string; auth_url: string; state: string; redirect_uri: string }> {
  const sp = new URLSearchParams();
  if (params?.redirectTo) sp.set("redirect_to", params.redirectTo);
  const resolvedRedirectUri =
    params?.redirectUri ||
    (typeof window !== "undefined" ? `${window.location.origin}/auth/callback` : undefined);
  if (resolvedRedirectUri) sp.set("redirect_uri", resolvedRedirectUri);
  if (params?.scopeMode) sp.set("scope_mode", params.scopeMode);
  if (params?.switchAccount) sp.set("switch_account", "true");
  const qs = sp.toString() ? `?${sp.toString()}` : "";
  const res = await apiFetch(`/connectors/gdrive/oauth/url${qs}`);
  return parseJsonOrThrow(res, "Failed to generate Google Drive authorization URL");
}

export async function completeDriveOAuthCallback(
  code: string,
  state: string,
  redirectUri?: string
): Promise<GoogleDriveConnectorStatus & { redirect_to?: string }> {
  const resolvedRedirectUri =
    redirectUri ||
    (typeof window !== "undefined" ? `${window.location.origin}/auth/callback` : null);
  const res = await apiFetch("/connectors/gdrive/oauth/callback", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ code, state, redirect_uri: resolvedRedirectUri }),
  });
  return parseJsonOrThrow(res, "Failed to complete Google Drive authorization");
}

export async function disconnectDriveConnector(): Promise<GoogleDriveConnectorStatus> {
  const res = await apiFetch("/connectors/gdrive/disconnect", { method: "POST" });
  return parseJsonOrThrow(res, "Failed to disconnect Google Drive");
}

export async function getDrivePickerConfig(): Promise<GoogleDrivePickerConfig> {
  const res = await apiFetch("/connectors/gdrive/picker-config");
  return parseJsonOrThrow(res, "Failed to fetch Google Picker configuration");
}

export async function testDriveConnection(folderId?: string): Promise<DriveTestReport> {
  const qs = folderId ? `?folder_id=${encodeURIComponent(folderId)}` : "";
  const res = await apiFetch(`/connectors/gdrive/test${qs}`, { method: "POST" });
  return parseJsonOrThrow(res, "Drive connection test failed");
}

export async function updateDriveFolder(
  folderId: string,
  workspaceId?: string
): Promise<{ folder_id: string; status: string }> {
  const res = await apiFetch("/connectors/gdrive/folder", {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ folder_id: folderId, workspace_id: workspaceId }),
  });
  return parseJsonOrThrow(res, "Failed to update Drive folder");
}

export async function syncGoogleDrive(params: {
  folderId?: string;
  workspaceId?: string;
  strategy?: ChunkingStrategy;
  fullResync?: boolean;
}): Promise<{
  total_requested: number;
  successful_imports: number;
  failed_imports: number;
  total_chunks_created: number;
}> {
  const res = await apiFetch("/connectors/gdrive/sync", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      folder_id: params.folderId ?? null,
      workspace_id: params.workspaceId || null,
      strategy: params.strategy || "recursive",
      full_resync: params.fullResync || false,
    }),
  }, true, 180000);
  return parseJsonOrThrow(res, "Google Drive sync failed");
}

export async function listGoogleDriveFiles(params?: {
  folderId?: string;
  q?: string;
  pageToken?: string;
  pageSize?: number;
  includeFolders?: boolean;
}): Promise<GoogleDriveListResponse> {
  const sp = new URLSearchParams();
  if (params?.folderId) sp.set("folder_id", params.folderId);
  if (params?.q) sp.set("q", params.q);
  if (params?.pageToken) sp.set("page_token", params.pageToken);
  if (params?.pageSize) sp.set("page_size", String(params.pageSize));
  if (params?.includeFolders !== undefined) sp.set("include_folders", String(params.includeFolders));
  const qs = sp.toString() ? `?${sp.toString()}` : "";
  const res = await apiFetch(`/connectors/gdrive/files${qs}`);
  return parseJsonOrThrow(res, "Failed to list Google Drive files");
}

export async function importGoogleDriveFile(
  fileId: string,
  strategy: ChunkingStrategy = "recursive"
): Promise<{
  file_id: string;
  filename: string;
  status: string;
  ingestion?: { document_id: string; total_chunks: number };
  error_message?: string;
}> {
  const res = await apiFetch("/connectors/gdrive/import", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ file_id: fileId, strategy }),
  }, true, 180000);
  return parseJsonOrThrow(res, "Google Drive import failed");
}

export async function batchImportGoogleDriveFiles(params: {
  fileIds: string[];
  workspaceId?: string;
  strategy?: ChunkingStrategy;
}): Promise<{
  total_requested: number;
  successful_imports: number;
  failed_imports: number;
  total_chunks_created: number;
}> {
  const res = await apiFetch("/connectors/gdrive/batch-import", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      file_ids: params.fileIds,
      workspace_id: params.workspaceId || null,
      strategy: params.strategy || "recursive",
    }),
  }, true, 180000);
  return parseJsonOrThrow(res, "Google Drive batch import failed");
}

// ---------- GitHub Repository Connector ----------

export async function getGitHubStatus(): Promise<GitHubConnectorStatus> {
  const res = await apiFetch("/connectors/github/status");
  return parseJsonOrThrow(res, "Failed to load GitHub connector status");
}

export async function getGitHubOAuthUrl(): Promise<{
  auth_url: string;
  install_url: string;
  state: string;
  mode: "live" | "mock";
}> {
  const res = await apiFetch("/connectors/github/oauth/url");
  return parseJsonOrThrow(res, "Failed to start GitHub connection");
}

export async function completeGitHubOAuthCallback(params: {
  code: string;
  state: string;
  installation_id?: string;
}): Promise<GitHubConnectorStatus> {
  const res = await apiFetch("/connectors/github/oauth/callback", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(params),
  });
  return parseJsonOrThrow(res, "Failed to complete GitHub connection");
}

export async function disconnectGitHub(): Promise<GitHubConnectorStatus> {
  const res = await apiFetch("/connectors/github/disconnect", { method: "POST" });
  return parseJsonOrThrow(res, "Failed to disconnect GitHub");
}

export async function listGitHubRepos(search = ""): Promise<GitHubRepoListResponse> {
  const qs = search.trim() ? `?search=${encodeURIComponent(search.trim())}` : "";
  const res = await apiFetch(`/connectors/github/repos${qs}`);
  return parseJsonOrThrow(res, "Failed to list GitHub repositories");
}

export async function listGitHubRepoTree(params: {
  repo: string;
  branch?: string;
  search?: string;
  category?: string;
  workspaceId?: string;
}): Promise<GitHubTreeResponse> {
  const qs = new URLSearchParams({ repo: params.repo });
  if (params.branch) qs.set("branch", params.branch);
  if (params.search?.trim()) qs.set("search", params.search.trim());
  if (params.category) qs.set("category", params.category);
  if (params.workspaceId) qs.set("workspace_id", params.workspaceId);
  const res = await apiFetch(`/connectors/github/tree?${qs.toString()}`);
  return parseJsonOrThrow(res, "Failed to load repository files");
}

export async function importGitHubFiles(params: {
  repo: string;
  branch?: string;
  paths: string[];
  workspaceId?: string;
  strategy?: ChunkingStrategy;
}): Promise<GitHubBatchImportResponse> {
  const res = await apiFetch(
    "/connectors/github/import",
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        repo: params.repo,
        branch: params.branch || null,
        paths: params.paths,
        workspace_id: params.workspaceId || null,
        strategy: params.strategy || "recursive",
      }),
    },
    true,
    180000
  );
  return parseJsonOrThrow(res, "GitHub file import failed");
}

export async function syncGitHubRepo(params: {
  repo: string;
  branch?: string;
  workspaceId?: string;
  fullResync?: boolean;
  strategy?: ChunkingStrategy;
}): Promise<GitHubBatchImportResponse> {
  const res = await apiFetch(
    "/connectors/github/sync",
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        repo: params.repo,
        branch: params.branch || null,
        workspace_id: params.workspaceId || null,
        full_resync: Boolean(params.fullResync),
        strategy: params.strategy || "recursive",
      }),
    },
    true,
    180000
  );
  return parseJsonOrThrow(res, "GitHub repository sync failed");
}

// ---------- Notion Public OAuth Connector ----------

export async function getNotionStatus(): Promise<NotionConnectorStatus> {
  const res = await apiFetch("/connectors/notion/status");
  return parseJsonOrThrow(res, "Failed to load Notion connector status");
}

export async function getNotionOAuthUrl(): Promise<{
  auth_url: string;
  redirect_uri: string;
  state: string;
  mode: "live" | "mock";
}> {
  const res = await apiFetch("/connectors/notion/oauth/url");
  return parseJsonOrThrow(res, "Failed to start Notion connection");
}

export async function completeNotionOAuthCallback(params: {
  code: string;
  state: string;
}): Promise<NotionConnectorStatus> {
  const res = await apiFetch("/connectors/notion/oauth/callback", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(params),
  });
  return parseJsonOrThrow(res, "Failed to complete Notion connection");
}

export async function disconnectNotion(): Promise<NotionConnectorStatus> {
  const res = await apiFetch("/connectors/notion/disconnect", { method: "POST" });
  return parseJsonOrThrow(res, "Failed to disconnect Notion");
}

export async function listNotionPages(params?: {
  search?: string;
  objectType?: string;
  workspaceId?: string;
}): Promise<NotionPageListResponse> {
  const qs = new URLSearchParams();
  if (params?.search) qs.set("search", params.search);
  if (params?.objectType) qs.set("object_type", params.objectType);
  if (params?.workspaceId) qs.set("workspace_id", params.workspaceId);
  const query = qs.toString();
  const res = await apiFetch(`/connectors/notion/pages${query ? `?${query}` : ""}`);
  return parseJsonOrThrow(res, "Failed to load Notion pages");
}

export async function importNotionPages(params: {
  pageIds: string[];
  workspaceId?: string;
  strategy?: ChunkingStrategy;
}): Promise<NotionBatchImportResponse> {
  const res = await apiFetch(
    "/connectors/notion/import",
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        page_ids: params.pageIds,
        workspace_id: params.workspaceId || null,
        strategy: params.strategy || "recursive",
      }),
    },
    true,
    180000
  );
  return parseJsonOrThrow(res, "Notion page import failed");
}

export async function syncNotionWorkspace(params?: {
  pageIds?: string[];
  workspaceId?: string;
  fullResync?: boolean;
  strategy?: ChunkingStrategy;
}): Promise<NotionBatchImportResponse> {
  const res = await apiFetch(
    "/connectors/notion/sync",
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        page_ids: params?.pageIds || null,
        workspace_id: params?.workspaceId || null,
        full_resync: Boolean(params?.fullResync),
        strategy: params?.strategy || "recursive",
      }),
    },
    true,
    180000
  );
  return parseJsonOrThrow(res, "Notion sync failed");
}

// ---------- Web Knowledge Crawler ----------

export async function startWebCrawl(params: {
  url: string;
  mode: CrawlMode;
  name?: string;
  workspaceId?: string;
  maxPages?: number;
  maxDepth?: number;
  respectRobots?: boolean;
  chunkingStrategy?: ChunkingStrategy;
}): Promise<StartCrawlResponse> {
  const res = await apiFetch("/crawler/crawl", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      url: params.url.trim(),
      mode: params.mode,
      name: params.name?.trim() || null,
      workspace_id: params.workspaceId || null,
      max_pages: params.maxPages ?? 100,
      max_depth: params.maxDepth ?? 3,
      respect_robots: params.respectRobots ?? true,
      chunking_strategy: params.chunkingStrategy || "recursive",
    }),
  });
  return parseJsonOrThrow(res, "Failed to start web crawl");
}

export async function getCrawlJobStatus(jobId: string): Promise<CrawlJob> {
  const res = await apiFetch(`/crawler/jobs/${encodeURIComponent(jobId)}`);
  return parseJsonOrThrow(res, "Failed to load crawl job status");
}

export async function cancelCrawlJob(jobId: string): Promise<CrawlJob> {
  const res = await apiFetch(`/crawler/jobs/${encodeURIComponent(jobId)}/cancel`, {
    method: "POST",
  });
  return parseJsonOrThrow(res, "Failed to cancel crawl job");
}

export async function listCrawlCollections(workspaceId?: string): Promise<CrawlCollection[]> {
  const qs = workspaceId ? `?workspace_id=${encodeURIComponent(workspaceId)}` : "";
  const res = await apiFetch(`/crawler/collections${qs}`);
  return parseJsonOrThrow(res, "Failed to load web crawl collections");
}

export async function listCrawlCollectionPages(
  collectionId: string,
  statusFilter?: string
): Promise<CrawlPage[]> {
  const qs = statusFilter ? `?status=${encodeURIComponent(statusFilter)}` : "";
  const res = await apiFetch(`/crawler/collections/${encodeURIComponent(collectionId)}/pages${qs}`);
  return parseJsonOrThrow(res, "Failed to load crawled pages");
}

export async function recrawlCollection(
  collectionId: string,
  options?: {
    retryFailedOnly?: boolean;
    maxPages?: number;
    maxDepth?: number;
    respectRobots?: boolean;
    chunkingStrategy?: ChunkingStrategy;
  }
): Promise<StartCrawlResponse> {
  const res = await apiFetch(`/crawler/collections/${encodeURIComponent(collectionId)}/recrawl`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      retry_failed_only: Boolean(options?.retryFailedOnly),
      max_pages: options?.maxPages ?? null,
      max_depth: options?.maxDepth ?? null,
      respect_robots: options?.respectRobots ?? null,
      chunking_strategy: options?.chunkingStrategy ?? null,
    }),
  });
  return parseJsonOrThrow(res, "Failed to start re-crawl");
}

export async function deleteCrawlPage(collectionId: string, pageId: string): Promise<void> {
  const res = await apiFetch(
    `/crawler/collections/${encodeURIComponent(collectionId)}/pages/${encodeURIComponent(pageId)}`,
    { method: "DELETE" }
  );
  await parseJsonOrThrow(res, "Failed to delete crawled page");
}

export async function deleteCrawlCollection(collectionId: string): Promise<void> {
  const res = await apiFetch(`/crawler/collections/${encodeURIComponent(collectionId)}`, {
    method: "DELETE",
  });
  await parseJsonOrThrow(res, "Failed to delete crawl collection");
}

// ---------- Evaluation, Observability & A/B Lab ----------

export async function fetchObservabilityStats(): Promise<ObservabilityStats> {
  const res = await apiFetch("/observability/stats");
  return parseJsonOrThrow(res, "Failed to load observability stats");
}

export async function fetchRecentTraces(
  limit = 20,
  filters?: {
    mode?: string;
    compliance?: string;
    evidenceSufficiency?: string;
    fallbackExecuted?: boolean;
  }
): Promise<TraceRecord[]> {
  const params = new URLSearchParams({ limit: String(limit) });
  if (filters?.mode) params.set("mode", filters.mode);
  if (filters?.compliance) params.set("compliance", filters.compliance);
  if (filters?.evidenceSufficiency) params.set("evidence_sufficiency", filters.evidenceSufficiency);
  if (typeof filters?.fallbackExecuted === "boolean") {
    params.set("fallback_executed", String(filters.fallbackExecuted));
  }
  const res = await apiFetch(`/observability/traces?${params.toString()}`);
  return parseJsonOrThrow(res, "Failed to load traces");
}

export async function submitUserFeedback(traceId: string, score: number, comment?: string): Promise<void> {
  const res = await apiFetch("/observability/feedback", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ trace_id: traceId, score, comment }),
  });
  await parseJsonOrThrow(res, "Failed to submit feedback");
}

export async function submitResponseFeedback(params: {
  responseId: string;
  score: number;
  reason?: string;
  comment?: string;
}): Promise<void> {
  const res = await apiFetch("/observability/feedback", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      trace_id: params.responseId,
      score: params.score,
      reason: params.reason || null,
      comment: params.comment || null,
    }),
  });
  await parseJsonOrThrow(res, "Failed to submit feedback");
}

export async function submitGuestResponseFeedback(params: {
  guestSessionId: string;
  responseId: string;
  question: string;
  answer: string;
  score: number;
  reason?: string;
  comment?: string;
}): Promise<void> {
  const session = await ensureGuestSession();
  const res = await fetch(`${API_BASE}/guest/feedback`, {
    method: "POST",
    credentials: "include",
    headers: {
      "Content-Type": "application/json",
      ...(session.csrfToken ? { "X-Guest-CSRF": session.csrfToken } : {}),
    },
    body: JSON.stringify({
      guest_session_id: session.guestSessionId,
      response_id: params.responseId,
      original_question: params.question,
      response_content: params.answer,
      score: params.score,
      reason: params.reason || null,
      comment: params.comment || null,
    }),
  });
  await parseJsonOrThrow(res, "Failed to submit feedback");
}

export async function listEvalDatasets(): Promise<EvaluationDataset[]> {
  const res = await apiFetch("/evaluation/datasets");
  return parseJsonOrThrow(res, "Failed to load evaluation datasets");
}

export async function createEvalDataset(payload: {
  name: string;
  description?: string;
  items: { id?: string; question: string; ground_truth: string; domain: string }[];
}): Promise<EvaluationDataset> {
  const res = await apiFetch("/evaluation/datasets", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  return parseJsonOrThrow(res, "Failed to create evaluation dataset");
}

export async function updateEvalDataset(datasetId: string, payload: {
  name: string;
  description?: string;
  items: { id?: string; question: string; ground_truth: string; domain: string }[];
}): Promise<EvaluationDataset> {
  const res = await apiFetch(`/evaluation/datasets/${encodeURIComponent(datasetId)}`, {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  return parseJsonOrThrow(res, "Failed to update evaluation dataset");
}

export async function duplicateEvalDataset(datasetId: string): Promise<EvaluationDataset> {
  const res = await apiFetch(`/evaluation/datasets/${encodeURIComponent(datasetId)}/duplicate`, {
    method: "POST",
  });
  return parseJsonOrThrow(res, "Failed to duplicate evaluation dataset");
}

export async function deleteEvalDataset(datasetId: string): Promise<void> {
  const res = await apiFetch(`/evaluation/datasets/${encodeURIComponent(datasetId)}`, {
    method: "DELETE",
  });
  await parseJsonOrThrow(res, "Failed to delete dataset");
}

export async function listEvalRuns(workspaceId?: string): Promise<EvaluationRunSummary[]> {
  const qs = workspaceId ? `?workspace_id=${encodeURIComponent(workspaceId)}` : "";
  const res = await apiFetch(`/evaluation/runs${qs}`);
  return parseJsonOrThrow(res, "Failed to load evaluation runs");
}

export async function fetchEvaluationHistoryStats(): Promise<EvaluationHistoryStats> {
  const res = await apiFetch("/evaluation/stats");
  return parseJsonOrThrow(res, "Failed to load evaluation history stats");
}

export async function fetchEvaluationRun(
  runId: string,
  options?: { signal?: AbortSignal; workspaceId?: string }
): Promise<BenchmarkRunResponse> {
  const qs = options?.workspaceId ? `?workspace_id=${encodeURIComponent(options.workspaceId)}` : "";
  const res = await apiFetch(`/evaluation/runs/${encodeURIComponent(runId)}${qs}`, {
    signal: options?.signal,
  });
  return parseJsonOrThrow(res, "Failed to load evaluation run");
}

export async function pauseEvaluationRun(
  runId: string,
  workspaceId?: string
): Promise<BenchmarkRunResponse> {
  const qs = workspaceId ? `?workspace_id=${encodeURIComponent(workspaceId)}` : "";
  const res = await apiFetch(`/evaluation/runs/${encodeURIComponent(runId)}/pause${qs}`, {
    method: "POST",
  });
  return parseJsonOrThrow(res, "Failed to pause evaluation run");
}

export async function cancelEvaluationRun(
  runId: string,
  workspaceId?: string
): Promise<BenchmarkRunResponse> {
  const qs = workspaceId ? `?workspace_id=${encodeURIComponent(workspaceId)}` : "";
  const res = await apiFetch(`/evaluation/runs/${encodeURIComponent(runId)}/cancel${qs}`, {
    method: "POST",
  });
  return parseJsonOrThrow(res, "Failed to cancel evaluation run");
}

export async function enqueueResumeEvaluationRun(
  runId: string,
  options?: { signal?: AbortSignal; workspaceId?: string; rerunCompleted?: boolean; rerunFailed?: boolean }
): Promise<BenchmarkRunResponse> {
  const qs = options?.workspaceId ? `?workspace_id=${encodeURIComponent(options.workspaceId)}` : "";
  const res = await apiFetch(
    `/evaluation/runs/${encodeURIComponent(runId)}/resume${qs}`,
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        rerun_completed: Boolean(options?.rerunCompleted),
        rerun_failed: options?.rerunFailed ?? true,
      }),
      signal: options?.signal,
    }
  );
  return parseJsonOrThrow(res, "Failed to resume evaluation run");
}

export async function resumeEvaluationRun(
  runId: string,
  onProgress?: (run: BenchmarkRunResponse) => void,
  options?: { signal?: AbortSignal; workspaceId?: string; rerunCompleted?: boolean; rerunFailed?: boolean }
): Promise<BenchmarkRunResponse> {
  const queued = await enqueueResumeEvaluationRun(runId, options);
  onProgress?.(queued);
  if (queued.status && WATCH_STOP_EVAL_STATUSES.has(queued.status) && queued.status !== "paused") {
    return queued;
  }
  return watchEvaluationRun(runId, onProgress, { ...options, initialSnapshot: queued });
}

const WATCH_STOP_EVAL_STATUSES = new Set([
  "completed",
  "partially_completed",
  "failed",
  "cancelled",
  "paused",
]);

function abortableDelay(ms: number, signal?: AbortSignal): Promise<void> {
  if (!signal) {
    return new Promise((resolve) => globalThis.setTimeout(resolve, ms));
  }
  if (signal.aborted) {
    return Promise.reject(new DOMException("The operation was aborted.", "AbortError"));
  }
  return new Promise((resolve, reject) => {
    const timer = globalThis.setTimeout(() => {
      signal.removeEventListener("abort", onAbort);
      resolve();
    }, ms);
    const onAbort = () => {
      globalThis.clearTimeout(timer);
      signal.removeEventListener("abort", onAbort);
      reject(new DOMException("The operation was aborted.", "AbortError"));
    };
    signal.addEventListener("abort", onAbort, { once: true });
  });
}

async function streamEvaluationRunSSE(
  runId: string,
  onProgress?: (run: BenchmarkRunResponse) => void,
  signal?: AbortSignal,
  workspaceId?: string
): Promise<BenchmarkRunResponse | null> {
  const res = await apiFetch(
    `/evaluation/runs/${encodeURIComponent(runId)}/stream`,
    {
      headers: { Accept: "text/event-stream" },
      signal,
    },
    true,
    0
  );
  if (!res.ok || !res.body) {
    return null;
  }

  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  const EVAL_SSE_IDLE_TIMEOUT_MS = 45000;
  let buffer = "";
  let currentEvent = "message";
  let dataLines: string[] = [];
  let terminalReached = false;

  const flushEvent = () => {
    if (dataLines.length === 0) {
      currentEvent = "message";
      return;
    }
    const raw = dataLines.join("\n").trim();
    dataLines = [];
    const evtType = currentEvent;
    currentEvent = "message";
    if (!raw) return;

    let payload: Partial<BenchmarkRunResponse>;
    try {
      payload = JSON.parse(raw) as Partial<BenchmarkRunResponse>;
    } catch {
      // Ignore malformed SSE JSON tick
      return;
    }
    if (evtType === "error") {
      throw new Error(
        (payload as { error?: string; detail?: string }).error ||
          (payload as { error?: string; detail?: string }).detail ||
          "Evaluation stream reported an error."
      );
    }
    const merged: BenchmarkRunResponse = {
      benchmark_id: payload.benchmark_id || runId,
      timestamp: payload.started_at || payload.last_updated || new Date().toISOString(),
      total_test_samples: payload.total_test_samples ?? 0,
      strategy_summaries: payload.strategy_summaries || [],
      recommended_strategy: payload.recommended_strategy || "",
      summary_markdown_table: payload.summary_markdown_table || "",
      status: payload.status,
      is_partial: payload.is_partial,
      started_at: payload.started_at,
      paused_at: payload.paused_at,
      resumed_at: payload.resumed_at,
      active_started_at: payload.active_started_at,
      accumulated_active_ms: payload.accumulated_active_ms,
      accumulated_paused_ms: payload.accumulated_paused_ms,
      active_execution_seconds: payload.active_execution_seconds,
      paused_duration_seconds: payload.paused_duration_seconds,
      wall_clock_seconds: payload.wall_clock_seconds,
      active_execution_time: payload.active_execution_time,
      paused_duration_time: payload.paused_duration_time,
      wall_clock_time: payload.wall_clock_time,
      cancel_requested_at: payload.cancel_requested_at,
      cancelled_at: payload.cancelled_at,
      completed_at: payload.completed_at,
      last_updated: payload.last_updated,
      lifecycle_epoch: payload.lifecycle_epoch,
      last_transition_source: payload.last_transition_source,
      last_transition_reason: payload.last_transition_reason,
      failed_cases: payload.failed_cases || [],
      progress: payload.progress || {},
      error_details: payload.error_details,
    };
    onProgress?.(merged);
    if (
      evtType === "complete" ||
      evtType === "cancelled" ||
      evtType === "paused" ||
      evtType === "failed" ||
      (merged.status && WATCH_STOP_EVAL_STATUSES.has(merged.status))
    ) {
      terminalReached = true;
    }
  };

  try {
    while (true) {
      if (signal?.aborted) {
        throw new DOMException("The operation was aborted.", "AbortError");
      }
      let idleTimer: ReturnType<typeof setTimeout> | null = null;
      const idleTimeoutPromise = new Promise<never>((_, reject) => {
        idleTimer = setTimeout(() => {
          reader.cancel().catch(() => {});
          reject(new Error("Evaluation SSE stream idle timeout exceeded."));
        }, EVAL_SSE_IDLE_TIMEOUT_MS);
      });
      let readResult: ReadableStreamReadResult<Uint8Array>;
      try {
        readResult = await Promise.race([reader.read(), idleTimeoutPromise]);
      } finally {
        if (idleTimer !== null) {
          clearTimeout(idleTimer);
        }
      }
      const { done, value } = readResult;
      if (done) {
        buffer += decoder.decode();
        break;
      }
      buffer += decoder.decode(value, { stream: true });
      const lines = buffer.split("\n");
      buffer = lines.pop() || "";
      for (const rawLine of lines) {
        const line = rawLine.replace(/\r$/, "");
        if (!line) {
          flushEvent();
          if (terminalReached) {
            return await fetchEvaluationRun(runId, { signal, workspaceId });
          }
          continue;
        }
        if (line.startsWith(":")) continue;
        if (line.startsWith("event:")) {
          currentEvent = line.slice(6).trim();
        } else if (line.startsWith("data:")) {
          dataLines.push(line.slice(5).trimStart());
        }
      }
    }
    if (buffer.trim()) {
      for (const line of buffer.split("\n")) {
        const clean = line.replace(/\r$/, "");
        if (clean.startsWith("data:")) dataLines.push(clean.slice(5).trimStart());
        else if (clean.startsWith("event:")) currentEvent = clean.slice(6).trim();
      }
    }
    flushEvent();
    if (terminalReached) {
      return await fetchEvaluationRun(runId, { signal, workspaceId });
    }
    return null;
  } finally {
    reader.releaseLock();
  }
}

export async function watchEvaluationRun(
  runId: string,
  onProgress?: (run: BenchmarkRunResponse) => void,
  options?: { signal?: AbortSignal; workspaceId?: string; initialSnapshot?: BenchmarkRunResponse }
): Promise<BenchmarkRunResponse> {
  let consecutiveFailures = 0;
  let pollCyclesSinceSse = 0;
  let latestSnapshot: BenchmarkRunResponse | null = options?.initialSnapshot ?? null;

  const emitReconciled = (next: BenchmarkRunResponse): BenchmarkRunResponse => {
    latestSnapshot = reconcileEvaluationSnapshot(latestSnapshot, next);
    onProgress?.(latestSnapshot);
    return latestSnapshot;
  };

  while (true) {
    if (options?.signal?.aborted) {
      throw new DOMException("The operation was aborted.", "AbortError");
    }

    if (pollCyclesSinceSse === 0 || pollCyclesSinceSse >= 4) {
      pollCyclesSinceSse = 0;
      try {
        const sseResult = await streamEvaluationRunSSE(
          runId,
          emitReconciled,
          options?.signal,
          options?.workspaceId
        );
        if (sseResult) {
          return emitReconciled(sseResult);
        }
      } catch (err) {
        if (options?.signal?.aborted) {
          throw err;
        }
        // SSE disconnect never affects backend evaluation; fall back to polling and reconnect
      }
    }

    try {
      const run = await fetchEvaluationRun(runId, {
        signal: options?.signal,
        workspaceId: options?.workspaceId,
      });
      consecutiveFailures = 0;
      pollCyclesSinceSse += 1;
      const reconciled = emitReconciled(run);
      if (reconciled.status && WATCH_STOP_EVAL_STATUSES.has(reconciled.status)) return reconciled;
      await abortableDelay(1500, options?.signal);
    } catch (error) {
      if (options?.signal?.aborted) {
        throw error;
      }
      pollCyclesSinceSse += 1;
      const isTransientAbort =
        (error instanceof DOMException || error instanceof Error) &&
        error.name === "AbortError";
      const retryable =
        isTransientAbort ||
        !(error instanceof ApiError) ||
        error.status === 408 ||
        error.status === 429 ||
        error.status >= 500;
      if (!retryable) throw error;
      consecutiveFailures += 1;
      const delay = Math.min(10000, 1500 * 2 ** Math.min(consecutiveFailures, 3));
      await abortableDelay(delay, options?.signal);
    }
  }
}

export async function enqueueEvaluationBenchmark(
  datasetId?: string,
  workspaceId?: string,
  options?: { signal?: AbortSignal }
): Promise<BenchmarkRunResponse> {
  const params = new URLSearchParams();
  if (datasetId) params.set("dataset_id", datasetId);
  if (workspaceId) params.set("workspace_id", workspaceId);
  const qs = params.toString() ? `?${params.toString()}` : "";
  const res = await apiFetch(`/evaluation/benchmark${qs}`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    signal: options?.signal,
    body: JSON.stringify({
      strategies: ["dense", "bm25", "hybrid", "hybrid_rerank"],
      top_k: 3,
    }),
  });
  return parseJsonOrThrow(res, "Evaluation benchmark failed");
}

export async function runEvaluationBenchmark(
  datasetId?: string,
  workspaceId?: string,
  onProgress?: (run: BenchmarkRunResponse) => void,
  options?: { signal?: AbortSignal }
): Promise<BenchmarkRunResponse> {
  const queued = await enqueueEvaluationBenchmark(datasetId, workspaceId, options);
  onProgress?.(queued);
  return watchEvaluationRun(queued.benchmark_id, onProgress, {
    ...options,
    workspaceId,
    initialSnapshot: queued,
  });
}

export async function fetchExperimentReport(experimentId = "rag_retrieval_v1"): Promise<ExperimentReport> {
  const res = await apiFetch(`/experiments/${encodeURIComponent(experimentId)}/report`);
  return parseJsonOrThrow(res, "Failed to load experiment report");
}

export async function fetchGuestEvalDataset(): Promise<EvaluationSample[]> {
  const res = await apiFetch("/guest/evaluation/dataset");
  return parseJsonOrThrow(res, "Failed to load public evaluation dataset");
}

export async function fetchGuestBenchmarkPreview(): Promise<BenchmarkRunResponse> {
  const res = await apiFetch("/guest/evaluation/benchmark/preview");
  return parseJsonOrThrow(res, "Failed to load public evaluation benchmark preview");
}

export async function runGuestEvaluationBenchmark(sampleIds?: string[]): Promise<BenchmarkRunResponse> {
  const res = await apiFetch("/guest/evaluation/benchmark", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      strategies: ["dense", "bm25", "hybrid", "hybrid_rerank"],
      sample_ids: sampleIds && sampleIds.length > 0 ? sampleIds : null,
      top_k: 3,
    }),
  }, false, 120000);
  return parseJsonOrThrow(res, "Public evaluation benchmark failed");
}

// ---------- Account & Settings ----------

export async function fetchAccountProfile(): Promise<UserAccountState> {
  const res = await apiFetch("/account/profile");
  return parseJsonOrThrow(res, "Failed to load account profile");
}

export async function connectGoogleDriveAccount(
  accountEmail: string,
  folderId = ""
): Promise<UserAccountState> {
  const res = await apiFetch("/account/gdrive/connect", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ account_email: accountEmail, folder_id: folderId }),
  });
  return parseJsonOrThrow(res, "Google Drive connect failed");
}

export async function disconnectGoogleDriveAccount(): Promise<UserAccountState> {
  const res = await apiFetch("/account/gdrive/disconnect", { method: "POST" });
  return parseJsonOrThrow(res, "Google Drive disconnect failed");
}

export async function saveUserPreferences(
  prefs: RagvionPreferences,
  options?: { signal?: AbortSignal }
): Promise<UserAccountState> {
  const res = await apiFetch("/account/preferences", {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(prefs),
    signal: options?.signal,
  });
  return parseJsonOrThrow(res, "Failed to save preferences");
}

export async function uploadUserAvatar(file: File): Promise<UserAccountState> {
  const formData = new FormData();
  formData.append("file", file);
  const res = await apiFetch("/account/avatar", {
    method: "POST",
    body: formData,
  });
  return parseJsonOrThrow(res, "Failed to upload profile picture");
}

export async function removeUserAvatar(): Promise<UserAccountState> {
  const res = await apiFetch("/account/avatar", {
    method: "DELETE",
  });
  return parseJsonOrThrow(res, "Failed to remove profile picture");
}

export async function deleteUserAccount(): Promise<{ status: string; deleted_user_id: string }> {
  const res = await apiFetch("/account", { method: "DELETE" });
  const out = await parseJsonOrThrow<{ status: string; deleted_user_id: string }>(
    res,
    "Account deletion failed"
  );
  clearStoredTokens();
  return out;
}

// ---------- Ephemeral Guest Mode API (Zero Database/Storage Persistence) ----------

let activeGuestSession: {
  guestSessionId: string;
  csrfToken: string;
  expiresAt: number;
} | null = null;
let guestSessionPromise: Promise<{ guestSessionId: string; csrfToken: string }> | null = null;

function readCookieValue(name: string): string | null {
  if (typeof document === "undefined") return null;
  const prefix = `${name}=`;
  for (const part of document.cookie.split(";")) {
    const trimmed = part.trim();
    if (trimmed.startsWith(prefix)) {
      return decodeURIComponent(trimmed.slice(prefix.length));
    }
  }
  return null;
}

export async function ensureGuestSession(forceNew = false): Promise<{
  guestSessionId: string;
  csrfToken: string;
}> {
  const nowSec = Math.floor(Date.now() / 1000);
  if (!forceNew && activeGuestSession && activeGuestSession.expiresAt > nowSec + 30) {
    return {
      guestSessionId: activeGuestSession.guestSessionId,
      csrfToken: readCookieValue("ragvion_guest_csrf") || activeGuestSession.csrfToken,
    };
  }
  if (!guestSessionPromise || forceNew) {
    guestSessionPromise = (async () => {
      const res = await fetch(`${API_BASE}/guest/session${forceNew ? "?new=true" : ""}`, {
        method: "POST",
        credentials: "include",
      });
      const data = await parseJsonOrThrow<{
        guest_session_id: string;
        csrf_token: string;
        expires_at: number;
      }>(res, "Failed to initialize guest session");
      activeGuestSession = {
        guestSessionId: data.guest_session_id,
        csrfToken: readCookieValue("ragvion_guest_csrf") || data.csrf_token || "",
        expiresAt: data.expires_at || nowSec + 1800,
      };
      return {
        guestSessionId: activeGuestSession.guestSessionId,
        csrfToken: activeGuestSession.csrfToken,
      };
    })().finally(() => {
      guestSessionPromise = null;
    });
  }
  return guestSessionPromise;
}

export function clearCachedGuestSession(): void {
  activeGuestSession = null;
}

export async function guestUploadDocumentWithProgress(
  file: File,
  _guestSessionId: string,
  strategy: ChunkingStrategy = "recursive",
  options: DocumentUploadOptions = {}
): Promise<{
  document_id: string;
  filename: string;
  file_type: string;
  file_size_bytes: number;
  total_chunks: number;
  ttl_minutes: number;
  status: string;
}> {
  const session = await ensureGuestSession();
  const params = new URLSearchParams({
    guest_session_id: session.guestSessionId,
    strategy,
  });
  if (options.clientDocumentId) {
    params.set("client_document_id", options.clientDocumentId);
  }
  return xhrMultipartUpload(
    `/guest/documents/upload?${params.toString()}`,
    () => {
      const formData = new FormData();
      formData.append("file", file);
      return formData;
    },
    "Temporary guest upload failed",
    {
      ...options,
      includeAuth: false,
      withCredentials: true,
      extraHeaders: session.csrfToken ? { "X-Guest-CSRF": session.csrfToken } : undefined,
      retryOn401: false,
      responseTimeoutMs: 600000,
      responseTimeoutMessage:
        "Guest document indexing took longer than 10 minutes. Try a smaller file or sign in to use background queue processing.",
    }
  );
}

export async function guestUploadDocument(
  file: File,
  guestSessionId: string,
  strategy: ChunkingStrategy = "recursive"
): Promise<{
  document_id: string;
  filename: string;
  file_type: string;
  file_size_bytes: number;
  total_chunks: number;
  ttl_minutes: number;
  status: string;
}> {
  return guestUploadDocumentWithProgress(file, guestSessionId, strategy);
}

export async function guestDeleteDocument(documentId: string, _guestSessionId: string): Promise<void> {
  const session = await ensureGuestSession();
  await fetch(
    `${API_BASE}/guest/documents/${encodeURIComponent(documentId)}?guest_session_id=${encodeURIComponent(session.guestSessionId)}`,
    {
      method: "DELETE",
      credentials: "include",
      headers: session.csrfToken ? { "X-Guest-CSRF": session.csrfToken } : undefined,
    }
  ).catch(() => {});
}

async function consumeProgressSseStream(
  url: string,
  options: {
    signal?: AbortSignal;
    idleTimeoutMs?: number;
    onEvent: (event: IngestionProgressEvent) => void;
    onError?: (err: Error) => void;
  }
): Promise<void> {
  const idleTimeoutMs = options.idleTimeoutMs ?? 45000;
  const localController = new AbortController();
  const externalSignal = options.signal;
  const abortFromExternal = () => localController.abort();
  if (externalSignal) {
    if (externalSignal.aborted) return;
    externalSignal.addEventListener("abort", abortFromExternal, { once: true });
  }

  let reader: ReadableStreamDefaultReader<Uint8Array> | null = null;
  let idleTimer: ReturnType<typeof setTimeout> | null = null;
  const resetIdle = () => {
    if (idleTimer !== null) clearTimeout(idleTimer);
    idleTimer = setTimeout(() => localController.abort(), idleTimeoutMs);
  };

  try {
    resetIdle();
    const res = await fetch(url, {
      method: "GET",
      credentials: "include",
      headers: { Accept: "text/event-stream" },
      signal: localController.signal,
    });
    if (!res.ok || !res.body) {
      throw new ApiError(`Progress stream unavailable (HTTP ${res.status})`, res.status);
    }

    reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";

    while (!localController.signal.aborted) {
      resetIdle();
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const { events, remainder } = parseSseProgressChunk(buffer);
      buffer = remainder;
      for (const evt of events) {
        options.onEvent(evt);
      }
    }
  } catch (err) {
    if (!externalSignal?.aborted) {
      options.onError?.(err instanceof Error ? err : new Error(String(err)));
    }
  } finally {
    if (idleTimer !== null) clearTimeout(idleTimer);
    if (externalSignal) {
      externalSignal.removeEventListener("abort", abortFromExternal);
    }
    if (reader) {
      await reader.cancel().catch(() => {});
    }
  }
}

export async function streamDocumentProgressSSE(options: {
  workspaceId?: string;
  documentId?: string;
  signal?: AbortSignal;
  idleTimeoutMs?: number;
  onEvent: (event: IngestionProgressEvent) => void;
  onError?: (err: Error) => void;
}): Promise<void> {
  const params = new URLSearchParams();
  if (options.workspaceId) params.set("workspace_id", options.workspaceId);
  if (options.documentId) params.set("document_id", options.documentId);
  const qs = params.toString();
  const url = `${API_BASE}/documents/progress/stream${qs ? `?${qs}` : ""}`;
  return consumeProgressSseStream(url, options);
}

export async function streamGuestDocumentProgressSSE(options: {
  documentId?: string;
  signal?: AbortSignal;
  idleTimeoutMs?: number;
  onEvent: (event: IngestionProgressEvent) => void;
  onError?: (err: Error) => void;
}): Promise<void> {
  const session = await ensureGuestSession();
  const params = new URLSearchParams({
    guest_session_id: session.guestSessionId,
  });
  if (options.documentId) params.set("document_id", options.documentId);
  const url = `${API_BASE}/guest/documents/progress/stream?${params.toString()}`;
  return consumeProgressSseStream(url, options);
}

export async function fetchGuestDocumentStatus(
  documentId: string
): Promise<IngestionProgressEvent | null> {
  const session = await ensureGuestSession();
  const params = new URLSearchParams({
    guest_session_id: session.guestSessionId,
  });
  const res = await fetch(
    `${API_BASE}/guest/documents/${encodeURIComponent(documentId)}/status?${params.toString()}`,
    {
      method: "GET",
      credentials: "include",
    }
  );
  if (!res.ok) return null;
  return (await res.json()) as IngestionProgressEvent;
}

export async function guestClearSession(_guestSessionId: string): Promise<void> {
  const session = await ensureGuestSession();
  await fetch(
    `${API_BASE}/guest/session?guest_session_id=${encodeURIComponent(session.guestSessionId)}`,
    {
      method: "DELETE",
      credentials: "include",
      headers: session.csrfToken ? { "X-Guest-CSRF": session.csrfToken } : undefined,
    }
  ).catch(() => {});
  clearCachedGuestSession();
}

export async function guestStreamChatCompletion(
  params: {
    guestSessionId: string;
    message: string;
    selectedContext?: string;
    history?: ChatHistoryItem[];
    strategy: RetrievalStrategy;
    queryMode: QueryMode;
    knowledgeMode?: import("./types").KnowledgeMode;
    topK: number;
    documentId?: string;
    documentIds?: string[];
    suggestionEvidence?: import("./types").SuggestionProvenanceInput;
    signal?: AbortSignal;
  },
  handlers: StreamHandlers
): Promise<void> {
  const session = await ensureGuestSession();
  const { signal, cleanup, didTimeout } = linkAbortSignals(params.signal, 45000);
  let res: Response;
  try {
    res = await fetch(`${API_BASE}/guest/chat/stream`, {
      method: "POST",
      credentials: "include",
      headers: {
        "Content-Type": "application/json",
        ...(session.csrfToken ? { "X-Guest-CSRF": session.csrfToken } : {}),
      },
      signal,
      body: JSON.stringify({
        guest_session_id: session.guestSessionId,
        message: params.message,
        selected_context: params.selectedContext || null,
        context_type: params.selectedContext ? "text_selection" : null,
        history: params.history || [],
        strategy: params.strategy,
        query_mode: params.queryMode,
        knowledge_mode: normalizeKnowledgeMode(params.knowledgeMode),
        top_k: params.topK,
        document_id: params.documentId || null,
        document_ids: params.documentIds?.length ? params.documentIds : null,
        suggestion_evidence: params.suggestionEvidence || null,
        include_demo_knowledge: true,
      }),
    });
  } catch (err) {
    cleanup();
    if (didTimeout()) {
      throw new Error("Guest chat request timed out contacting the backend.");
    }
    throw normalizeConnectionError(err);
  }
  cleanup();

  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error(err.detail || `Guest streaming endpoint unavailable (HTTP ${res.status})`);
  }

  await consumeSSEStream(res, handlers, params.signal);
}

// ---------- Document Preview & Download API (Authenticated + Guest) ----------

export async function fetchDocumentPreview(
  documentId: string,
  opts?: { isGuest?: boolean; guestSessionId?: string; signal?: AbortSignal }
): Promise<DocumentPreviewResponse> {
  if (opts?.isGuest) {
    const session = await ensureGuestSession();
    const gid = encodeURIComponent(session.guestSessionId);
    const res = await fetch(
      `${API_BASE}/guest/documents/${encodeURIComponent(documentId)}/preview?guest_session_id=${gid}`,
      { signal: opts.signal, credentials: "include" }
    );
    return parseJsonOrThrow<DocumentPreviewResponse>(res, "Failed to load document preview.");
  }
  const res = await apiFetch(
    `/documents/${encodeURIComponent(documentId)}/preview`,
    { signal: opts?.signal },
    true,
    45000
  );
  return parseJsonOrThrow<DocumentPreviewResponse>(res, "Failed to load document preview.");
}

export async function fetchDocumentBinary(
  documentId: string,
  opts?: { isGuest?: boolean; guestSessionId?: string; download?: boolean; signal?: AbortSignal }
): Promise<Blob> {
  const dlParam = opts?.download ? "download=true&raw=true" : "download=false&raw=true";
  let res: Response;
  if (opts?.isGuest) {
    const session = await ensureGuestSession();
    const gid = encodeURIComponent(session.guestSessionId);
    res = await fetch(
      `${API_BASE}/guest/documents/${encodeURIComponent(documentId)}/content?guest_session_id=${gid}&${dlParam}`,
      { signal: opts.signal, credentials: "include" }
    );
  } else {
    res = await apiFetch(
      `/documents/${encodeURIComponent(documentId)}/content?${dlParam}`,
      { signal: opts?.signal },
      true,
      60000
    );
  }
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    const detail = typeof err.detail === "string" ? err.detail : err.message;
    throw new Error(detail || `Failed to load file content (HTTP ${res.status}).`);
  }
  return res.blob();
}

export async function downloadDocumentFile(
  documentId: string,
  filename: string,
  opts?: { isGuest?: boolean; guestSessionId?: string }
): Promise<void> {
  const blob = await fetchDocumentBinary(documentId, {
    ...opts,
    download: true,
  });
  const objectUrl = URL.createObjectURL(blob);
  try {
    const a = document.createElement("a");
    a.href = objectUrl;
    a.download = filename || "document";
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
  } finally {
    setTimeout(() => URL.revokeObjectURL(objectUrl), 1000);
  }
}

// ---------- Hybrid Context-Aware Suggestions API (Authenticated + Guest) ----------

export async function fetchDocumentSuggestions(
  params: {
    workspaceId?: string;
    documentIds?: string[];
    count?: number;
    forceRefresh?: boolean;
  },
  options?: { signal?: AbortSignal }
): Promise<DocumentSuggestionsResponse> {
  const res = await apiFetch(
    "/documents/suggestions",
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      signal: options?.signal,
      body: JSON.stringify({
        workspace_id: params.workspaceId || null,
        document_ids: params.documentIds?.length ? params.documentIds : null,
        count: params.count ?? 4,
        force_refresh: Boolean(params.forceRefresh),
      }),
    },
    true,
    15000
  );
  return parseJsonOrThrow<DocumentSuggestionsResponse>(
    res,
    "Failed to generate document suggestions."
  );
}

export async function fetchGuestDocumentSuggestions(
  params: {
    guestSessionId: string;
    documentIds?: string[];
    count?: number;
    forceRefresh?: boolean;
  },
  options?: { signal?: AbortSignal }
): Promise<DocumentSuggestionsResponse> {
  const session = await ensureGuestSession();
  const res = await apiFetch(
    "/guest/documents/suggestions",
    {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        ...(session.csrfToken ? { "X-Guest-CSRF": session.csrfToken } : {}),
      },
      signal: options?.signal,
      body: JSON.stringify({
        guest_session_id: session.guestSessionId,
        document_ids: params.documentIds?.length ? params.documentIds : null,
        count: params.count ?? 4,
        force_refresh: Boolean(params.forceRefresh),
      }),
    },
    false,
    15000
  );
  return parseJsonOrThrow<DocumentSuggestionsResponse>(
    res,
    "Failed to generate guest document suggestions."
  );
}

export async function editDocumentWithAI(
  params: DocumentEditRequest,
  options?: { signal?: AbortSignal }
): Promise<DocumentEditResponse> {
  const res = await apiFetch(
    "/chat/edit-document",
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      signal: options?.signal,
      body: JSON.stringify(params),
    },
    true,
    35000
  );
  return parseJsonOrThrow<DocumentEditResponse>(
    res,
    "Failed to edit document with AI."
  );
}
