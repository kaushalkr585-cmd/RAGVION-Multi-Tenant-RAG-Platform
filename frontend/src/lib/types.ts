export type RetrievalStrategy = "dense" | "bm25" | "hybrid" | "hybrid_rerank";
export type QueryMode = "direct" | "rewrite" | "decompose" | "hyde" | "step_back" | "multi_query";
export type ChunkingStrategy = "fixed" | "recursive" | "semantic" | "agentic";
export type KnowledgeMode = "strict_document" | "hybrid_knowledge" | "general_ai";
export type SelectedKnowledgeMode = "document_grounded" | "hybrid_ai" | "general_ai";
export type ResponseType =
  | "general_conversation"
  | "document_grounded"
  | "partially_grounded"
  | "hybrid_grounded"
  | "general_ai"
  | "insufficient_evidence";
export type GroundingStatus = "not_required" | "grounded" | "partial" | "hybrid" | "insufficient";
export type ResponseFormatKind = "markdown" | "json";

export type ResponseContentType =
  | "conversational"
  | "email_draft"
  | "formal_letter"
  | "report"
  | "code"
  | "json"
  | "table"
  | "list"
  | "math"
  | "instructions"
  | "extracted_data"
  | "summary";

export type DocumentEditAction =
  | "improve_writing"
  | "make_shorter"
  | "make_longer"
  | "change_tone"
  | "fix_grammar"
  | "simplify_language"
  | "make_more_professional"
  | "custom";

export interface DocumentEditRequest {
  content: string;
  action: DocumentEditAction;
  instruction?: string;
  title?: string;
  tone?: string;
  selected_text?: string;
}

export interface DocumentEditResponse {
  content: string;
  title?: string | null;
  action: DocumentEditAction;
  model?: string | null;
}
export type ResponseMode =
  | "DOCUMENT_GROUNDED"
  | "PARTIALLY_GROUNDED"
  | "GENERAL_KNOWLEDGE"
  | "HYBRID"
  | "INSUFFICIENT_EVIDENCE";
export type ActiveTab = "ask" | "documents" | "eval" | "settings";
export type ThemeMode = "light" | "dark";

export interface AuthUser {
  id: string;
  name: string;
  email: string;
  auth_provider: string;
  is_verified: boolean;
  avatar_url?: string | null;
  default_workspace_id?: string | null;
}

export interface WorkspaceItem {
  id: string;
  owner_id: string;
  name: string;
  description?: string | null;
  config_json: Record<string, unknown>;
  document_count: number;
  created_at: string;
  updated_at: string;
}

export interface RagvionPreferences {
  theme: ThemeMode;
  accent_color?: string;
  default_retrieval_strategy: RetrievalStrategy;
  default_query_mode: QueryMode;
  default_chunking_strategy: ChunkingStrategy;
  default_chunk_size: number;
  default_top_k: number;
  knowledge_mode?: KnowledgeMode;
  enable_guardrails: boolean;
  mask_pii_in_traces: boolean;
  enable_streaming: boolean;
  participate_ab_tests: boolean;
}

export interface GoogleDriveConnectionState {
  connected: boolean;
  account_email?: string | null;
  account_name?: string | null;
  avatar_url?: string | null;
  folder_id?: string | null;
  mode: "mock" | "live";
  granted_scopes?: string[];
  picker_configured?: boolean;
  needs_reauth?: boolean;
  sync_status?: string;
  last_sync_at?: string | null;
  discovered_count?: number;
  indexed_count?: number;
  skipped_count?: number;
  failed_count?: number;
  last_error?: string | null;
  connected_at?: string | null;
}

export interface UserAccountState {
  signed_in: boolean;
  user_id: string;
  name: string;
  email: string;
  auth_provider: "google_oauth" | "email" | "guest";
  avatar_url?: string | null;
  google_drive: GoogleDriveConnectionState;
  preferences: RagvionPreferences;
  updated_at?: string;
}

export type DocumentLifecycleStatus =
  | "uploaded"
  | "validating"
  | "queued"
  | "processing"
  | "extracting"
  | "cleaning"
  | "chunking"
  | "embedding"
  | "indexing"
  | "completed"
  | "failed"
  | "cancelled"
  | "deleting"
  | "deleted";

export interface ManagedDocument {
  id: string;
  workspaceId: string;
  filename: string;
  fileType: string;
  fileSizeBytes: number;
  source: "local" | "google_drive" | "github" | "notion" | "web";
  sourceUrl?: string | null;
  canonicalUrl?: string | null;
  pageTitle?: string | null;
  crawlCollectionId?: string | null;
  fetchedAt?: string | null;
  lastModified?: string | null;
  extractionStatus?: string | null;
  totalChunks: number;
  processedChunks?: number;
  selected: boolean;
  strategy?: ChunkingStrategy;
  status: DocumentLifecycleStatus;
  currentStage?: string | null;
  progressPct: number;
  progressIndeterminate?: boolean;
  statusMessage?: string | null;
  uploadCompleted?: boolean;
  retryCount?: number;
  jobId?: string | null;
  errorDetails?: string | null;
  startedAt?: string | null;
  completedAt?: string | null;
  createdAt?: string;
}

export interface UploadTransferItem {
  localId: string;
  workspaceId: string;
  filename: string;
  fileType: string;
  fileSizeBytes: number;
  strategy: ChunkingStrategy;
  phase: "uploading" | "upload_failed" | "cancelled";
  loadedBytes: number;
  totalBytes: number;
  uploadPercentage: number;
  idempotencyKey: string;
  errorMessage?: string | null;
  dismissed?: boolean;
}

export interface CitationItem {
  citation_index: number;
  chunk_id: string;
  document_id: string;
  filename: string;
  page_number?: number | null;
  quote_snippet: string;
  score: number;
  retrieval_method?: string;
  source_url?: string | null;
  page_title?: string | null;
  source_type?: string | null;
}

export interface RetrievedChunk {
  chunk_id: string;
  document_id: string;
  text: string;
  score: number;
  filename: string;
  page_number?: number | null;
  chunk_index: number;
  retrieval_method?: string;
}

export interface EvidenceAssessmentSummary {
  evidence_level: "sufficient" | "partial" | "insufficient";
  evidence_available: boolean;
  retrieval_relevance: number;
  semantic_relevance: number;
  evidence_coverage: number;
  context_completeness: number;
  supported_chunk_count: number;
  checked_document_count: number;
  reason?: string | null;
}

export interface RetrievedDocumentReference {
  document_id?: string | null;
  filename: string;
  page_numbers: number[];
  chunk_count: number;
  max_score?: number | null;
}

export interface ResponseProvenance {
  answer_source: ResponseMode;
  knowledge_mode: KnowledgeMode;
  selected_knowledge_mode?: SelectedKnowledgeMode | null;
  response_type?: ResponseType | null;
  grounding_status?: GroundingStatus | null;
  retrieval_performed?: boolean | null;
  retrieved_document_references: RetrievedDocumentReference[];
  evidence_available: boolean;
  general_knowledge_used: boolean;
  fallback_reason?: string | null;
  evidence_assessment?: EvidenceAssessmentSummary | null;
}

export interface GuardrailReport {
  input_safe: boolean;
  unsupported_question: boolean;
  is_grounded: boolean;
  response_mode?: ResponseMode;
  hallucination_risk: "low" | "medium" | "high";
  grounding_score: number;
  violations: string[];
  warnings: string[];
  tenant_user_id: string;
  provenance?: ResponseProvenance | null;
}

export interface ResponseQualitySummary {
  relevance: number;
  completeness: number;
  readability: number;
  groundedness: number;
  formatting: number;
  code_correctness?: number | null;
  overall_score: number;
  passed: boolean;
  intent: string;
  format: ResponseFormatKind;
  issues?: string[];
}

export interface ChatResponse {
  answer: string;
  conversation_id: string;
  sources: RetrievedChunk[];
  citations: CitationItem[];
  guardrails?: GuardrailReport | null;
  model: string;
  conversation_mode?: "general_chat" | "rag";
  source_types?: Array<"document" | "general_knowledge" | "conversation_context">;
  knowledge_mode_used?: KnowledgeMode;
  selected_knowledge_mode?: SelectedKnowledgeMode | null;
  response_type?: ResponseType | null;
  grounding_status?: GroundingStatus | null;
  retrieval_performed?: boolean | null;
  response_format?: ResponseFormatKind | null;
  response_intent?: string | null;
  quality_evaluation?: ResponseQualitySummary | null;
  normalized_content?: string | null;
  provenance?: ResponseProvenance | null;
  retrieval_count: number;
  strategy_used: string;
  query_mode_used: string;
  rewritten_query?: string | null;
  sub_queries: string[];
  execution_trace: string[];
  suggested_follow_ups: string[];
  execution_time_ms: number;
  trace_id?: string | null;
  experiment_id?: string | null;
  variant_name?: string | null;
  mode_telemetry?: ModeTelemetry | null;
  policy_compliance?: ModePolicyCompliance | null;
}

export interface GenerationConfig {
  document_id?: string | null;
  selected_context?: string | null;
  top_k?: number;
  strategy?: RetrievalStrategy;
  query_mode?: QueryMode;
  knowledge_mode?: KnowledgeMode;
}

export interface ChatThreadItem {
  id: string;
  role: "user" | "assistant";
  content: string;
  createdAt?: string;
  streamStage?: string | null;
  streamStageId?: string | null;
  responseMeta?: ChatResponse;
  generationConfig?: GenerationConfig;
  feedbackScore?: number | null;
  selectedContext?: string;
  errorMessage?: string | null;
}

export type ChatMessage = ChatThreadItem;

export interface ChatHistoryItem {
  role: "user" | "assistant";
  content: string;
  message_id?: string | null;
  citations?: CitationItem[];
  sources?: RetrievedChunk[];
  knowledge_mode?: KnowledgeMode | null;
  response_mode?: string | null;
  created_at?: string | null;
}

export interface ChatSession {
  id: string;
  workspaceId?: string;
  title: string;
  messages: ChatThreadItem[];
  updatedAt: string;
  messageCount?: number;
  isPinned?: boolean;
  isUnread?: boolean;
  isArchived?: boolean;
  pinnedAt?: string | null;
}

export interface GoogleDriveFile {
  id: string;
  name: string;
  mime_type: string;
  size_bytes: number;
  modified_time?: string | null;
  is_supported: boolean;
  is_folder?: boolean;
  parents?: string[];
  web_view_link?: string | null;
  thumbnail_link?: string | null;
  ingested_status?: string | null;
}

export interface GoogleDriveBreadcrumb {
  id: string;
  name: string;
}

export interface GoogleDriveListResponse {
  folder_id?: string | null;
  breadcrumbs: GoogleDriveBreadcrumb[];
  total_files: number;
  files: GoogleDriveFile[];
  next_page_token?: string | null;
  search_query?: string | null;
  connected_account_email?: string | null;
  mode: string;
}

export interface GoogleDriveConnectorStatus {
  provider: string;
  mock_mode: boolean;
  connected: boolean;
  oauth_connected: boolean;
  account_email?: string | null;
  account_name?: string | null;
  avatar_url?: string | null;
  granted_scopes: string[];
  default_folder_id?: string | null;
  oauth_configured: boolean;
  credentials_configured: boolean;
  picker_configured: boolean;
  app_id?: string | null;
  needs_reauth: boolean;
  sync_status: string;
  last_sync_at?: string | null;
  discovered_count: number;
  synced_file_count: number;
  indexed_count: number;
  skipped_count: number;
  failed_count: number;
  last_error?: string | null;
  connected_at?: string | null;
  status: string;
}

export interface GoogleDrivePickerConfig {
  enabled: boolean;
  reason?: string | null;
  access_token?: string | null;
  developer_key?: string | null;
  client_id?: string | null;
  app_id?: string | null;
  account_email?: string | null;
}

export interface DriveTestReport {
  connected: boolean;
  mode: string;
  service_email?: string | null;
  folder_id?: string | null;
  folder_name?: string | null;
  reachable_files: number;
  error?: string | null;
}

export interface ObservabilityStats {
  total_traces: number;
  mean_duration_ms: number;
  total_tokens_consumed: number;
  total_estimated_cost_usd: number;
  feedback_satisfaction_rate: number | null;
  active_provider: string;
  mock_mode: boolean;
}

export interface TraceSpan {
  span_id: string;
  parent_span_id?: string | null;
  name: string;
  span_type: string;
  start_time?: string | null;
  end_time?: string | null;
  duration_ms: number;
  level: string;
  status?: "running" | "completed" | "failed" | "skipped" | "cancelled";
  input_data?: Record<string, unknown> | null;
  output_data?: Record<string, unknown> | null;
  metadata?: Record<string, unknown>;
  status_message?: string | null;
}

export interface ModeTelemetry {
  selected_mode: KnowledgeMode | "strict_docs" | "hybrid";
  canonical_mode?: KnowledgeMode;
  effective_mode?: KnowledgeMode;
  policy_id?: "strict_docs" | "hybrid" | "general_ai";
  mode_label?: "STRICT_DOCUMENT" | "HYBRID" | "GENERAL_AI";
  trace_label?: "STRICT_DOCUMENT" | "HYBRID" | "GENERAL_AI";
  retrieval_executed: boolean;
  dense_search_executed: boolean;
  bm25_executed: boolean;
  reranking_executed: boolean;
  general_ai_enabled?: boolean;
  document_context_injected: boolean;
  evidence_gate_executed: boolean;
  evidence_sufficiency: string;
  generation_route: string;
  fallback_executed: boolean;
  fallback_type: string;
  citations_enabled: boolean;
  citations_count?: number;
  response_format: string;
  response_mode?: string;
  response_type?: ResponseType | string | null;
  grounding_status?: GroundingStatus | string | null;
  total_latency?: number;
  total_latency_ms?: number;
  has_workspace_documents?: boolean | null;
  strategy?: string | null;
  document_warnings_present?: boolean;
  general_ai_leak_detected?: boolean;
  blocked_by_input_guard?: boolean;
}

export interface ModePolicyViolation {
  code: string;
  severity: "critical" | "warning";
  message: string;
  expected?: unknown;
  actual?: unknown;
}

export interface ModePolicyVerificationRow {
  aspect?: string;
  field?: string;
  key: string;
  expected: string;
  actual: string;
  status: "passed" | "pass" | "warning" | "critical";
}

export interface ModePolicyCompliance {
  status: "passed" | "warning" | "critical";
  selected_mode?: string;
  policy_id?: string;
  violations: ModePolicyViolation[];
  critical_count?: number;
  warning_count?: number;
  verification_rows: ModePolicyVerificationRow[];
}

export interface TraceRecord {
  trace_id: string;
  name: string;
  session_id?: string | null;
  user_id: string;
  start_time: string;
  end_time?: string | null;
  status?: "running" | "completed" | "failed" | "cancelled";
  error_details?: string | null;
  total_duration_ms: number;
  spans: TraceSpan[];
  tags?: string[];
  metadata?: Record<string, unknown>;
  mode_telemetry?: ModeTelemetry | null;
  policy_compliance?: ModePolicyCompliance | null;
  token_usage: {
    prompt_tokens: number;
    completion_tokens: number;
    total_tokens: number;
    estimated_cost_usd: number;
  };
  user_feedback_score?: number | null;
}

export interface StrategyBenchmarkSummary {
  strategy_name: string;
  total_samples: number;
  completed_cases?: number;
  failed_cases?: number;
  cancelled_cases?: number;
  status?: string;
  is_partial?: boolean;
  mean_faithfulness: number;
  mean_answer_relevance: number;
  mean_context_precision: number;
  mean_context_recall: number;
  mean_semantic_similarity: number;
  mean_citation_accuracy?: number | null;
  mean_abstention_accuracy?: number | null;
  mean_numerical_accuracy?: number | null;
  overall_rag_score: number;
  mean_latency_ms: number;
  pass_rate: number;
}

export type EvaluationRunStatus =
  | "created"
  | "queued"
  | "running"
  | "pausing"
  | "paused"
  | "resuming"
  | "cancelling"
  | "cancellation_requested"
  | "completed"
  | "partially_completed"
  | "failed"
  | "cancelled";

export interface BenchmarkRunResponse {
  benchmark_id: string;
  timestamp: string;
  total_test_samples: number;
  strategy_summaries: StrategyBenchmarkSummary[];
  recommended_strategy: string;
  summary_markdown_table: string;
  status?: EvaluationRunStatus;
  lifecycle_state?: string | null;
  is_partial?: boolean;
  started_at?: string | null;
  paused_at?: string | null;
  resumed_at?: string | null;
  active_started_at?: string | null;
  accumulated_active_ms?: number | null;
  accumulated_paused_ms?: number | null;
  active_execution_seconds?: number | null;
  paused_duration_seconds?: number | null;
  wall_clock_seconds?: number | null;
  active_execution_time?: string | null;
  paused_duration_time?: string | null;
  wall_clock_time?: string | null;
  cancel_requested_at?: string | null;
  cancelled_at?: string | null;
  completed_at?: string | null;
  last_updated?: string | null;
  lifecycle_epoch?: number | null;
  last_transition_source?: string | null;
  last_transition_reason?: string | null;
  failed_cases?: { case_id: string; strategy: string; error: string }[];
  progress?: EvaluationProgress;
  error_details?: string | null;
  detailed_results?: unknown[];
}

export interface StrategyProgressEntry {
  strategy_name?: string;
  total: number;
  completed: number;
  failed: number;
  skipped?: number;
  cancelled?: number;
  running: number;
  pending: number;
  terminal?: number;
  progress_percentage?: number;
  status?: "queued" | "running" | "pausing" | "paused" | "resuming" | "cancelling" | "completed" | "failed" | "cancelled";
}

export interface EvaluationProgress {
  evaluation_run_id?: string;
  status?: EvaluationRunStatus;
  lifecycle_state?: string | null;
  total?: number;
  total_cases?: number;
  completed?: number;
  completed_cases?: number;
  failed?: number;
  failed_cases?: number;
  skipped?: number;
  skipped_cases?: number;
  cancelled?: number;
  cancelled_cases?: number;
  running?: number;
  running_cases?: number;
  pending?: number;
  pending_cases?: number;
  terminal_cases?: number;
  progress_percentage?: number;
  elapsed_seconds?: number;
  elapsed_time?: string;
  active_execution_seconds?: number;
  active_execution_time?: string;
  paused_duration_seconds?: number;
  paused_duration_time?: string;
  wall_clock_seconds?: number;
  wall_clock_time?: string;
  estimated_remaining_seconds?: number | null;
  estimated_remaining_time?: string | null;
  eta_status?: string;
  is_stalled?: boolean;
  observed_completion_rate?: number | null;
  current_case?: string | null;
  current_case_id?: string | null;
  current_strategy?: string | null;
  active_strategies?: string[];
  current_attempt?: number | null;
  last_heartbeat_at?: string | null;
  last_updated?: string | null;
  stage?: string;
  performance?: {
    execution_duration_ms?: number;
    average_case_latency_ms?: number;
    median_case_latency_ms?: number;
    p95_case_latency_ms?: number;
    completed_case_measurements?: number;
  };
  strategy_progress?: Record<string, StrategyProgressEntry>;
}

export interface EvaluationSample {
  id: string;
  question: string;
  ground_truth: string;
  domain: string;
}

export interface EvaluationDataset {
  id: string;
  name: string;
  description?: string | null;
  items: EvaluationSample[];
  created_at: string;
}

export interface EvaluationRunSummary {
  id: string;
  dataset_id?: string | null;
  recommended_strategy?: string | null;
  status: string;
  lifecycle_state?: string | null;
  is_partial?: boolean;
  error_details?: string | null;
  strategy_summaries: StrategyBenchmarkSummary[];
  configuration?: { workspace_id?: string | null; total_samples?: number } | null;
  progress?: EvaluationProgress;
  started_at?: string | null;
  paused_at?: string | null;
  resumed_at?: string | null;
  active_execution_seconds?: number | null;
  paused_duration_seconds?: number | null;
  wall_clock_seconds?: number | null;
  cancel_requested_at?: string | null;
  cancelled_at?: string | null;
  completed_at?: string | null;
  lifecycle_epoch?: number | null;
  last_transition_source?: string | null;
  last_transition_reason?: string | null;
  created_at: string;
}

export interface EvaluationHistoryStats {
  total_runs: number;
  completed_runs: number;
  failed_runs: number;
  running_runs: number;
  cancelled_runs?: number;
}

export interface VariantPerformanceSummary {
  variant_name: string;
  is_control: boolean;
  total_impressions: number;
  total_feedback_count: number;
  positive_feedback_count: number;
  satisfaction_rate: number | null;
  mean_latency_ms: number;
  total_tokens_consumed: number;
  total_cost_usd: number;
  unsupported_rate: number | null;
}

export interface ExperimentReport {
  experiment_id: string;
  name: string;
  status: string;
  total_traffic: number;
  variant_summaries: VariantPerformanceSummary[];
  winning_variant?: string | null;
  statistical_significance_note?: string | null;
}

export interface DocxTextRun {
  text: string;
  bold?: boolean;
  italic?: boolean;
  underline?: boolean;
  code?: boolean;
}

export type DocxPreviewBlock =
  | { type: "heading"; level: number; runs: DocxTextRun[] }
  | { type: "paragraph"; runs: DocxTextRun[] }
  | { type: "list"; ordered: boolean; items: DocxTextRun[][] }
  | { type: "table"; rows: string[][] };

export interface PreviewTableSheet {
  name: string;
  columns: string[];
  rows: string[][];
  total_rows: number;
  truncated: boolean;
}

export interface DocumentPreviewResponse {
  document_id: string;
  filename: string;
  file_type: string;
  file_size_bytes: number;
  mime_type: string;
  kind: "pdf" | "docx" | "markdown" | "text" | "table" | "unsupported";
  total_pages?: number | null;
  pdf_base64?: string;
  stream_binary?: boolean;
  blocks?: DocxPreviewBlock[];
  content?: string;
  total_chars?: number;
  sheets?: PreviewTableSheet[];
  truncated?: boolean;
  message?: string;
}

export type SuggestionMode = "empty" | "processing" | "ready" | "error";

export type SuggestionCategoryId = "rag" | "ai" | "ragvion";

export interface PredefinedSuggestion {
  id: string;
  category: SuggestionCategoryId;
  categoryLabel: string;
  text: string;
}

export interface SuggestionEvidenceRef {
  document_id: string;
  filename: string;
  chunk_id: string;
  page_number?: number | null;
  section?: string | null;
  excerpt: string;
}

export interface SuggestionProvenanceInput {
  document_ids: string[];
  chunk_ids: string[];
  components: string[];
}

export interface GroundedSuggestionItem {
  question: string;
  answerability: "ANSWERABLE" | "PARTIALLY_ANSWERABLE" | "UNANSWERABLE";
  is_comparison: boolean;
  document_ids: string[];
  chunk_ids: string[];
  components: string[];
  evidence: SuggestionEvidenceRef[];
  coverage_summary?: string | null;
}

export interface DocumentSuggestionsResponse {
  state: "empty" | "ready" | "error";
  fingerprint: string;
  document_count: number;
  cached: boolean;
  suggestions: string[];
  grounded_suggestions?: GroundedSuggestionItem[];
  error?: string | null;
}

// ---------- GitHub Repository Connector ----------

export interface GitHubConnectorStatus {
  connected: boolean;
  configured: boolean;
  mode: "live" | "mock";
  needs_reauth: boolean;
  login?: string | null;
  name?: string | null;
  avatar_url?: string | null;
  app_slug: string;
  install_url: string;
  selected_repo?: string | null;
  selected_branch?: string | null;
  last_synced_commit_sha?: string | null;
  last_sync_at?: string | null;
  sync_status: string;
  discovered_count: number;
  indexed_count: number;
  skipped_count: number;
  failed_count: number;
  last_error?: string | null;
}

export interface GitHubRepoItem {
  full_name: string;
  name: string;
  owner: string;
  default_branch: string;
  private: boolean;
  description?: string | null;
  html_url?: string | null;
  pushed_at?: string | null;
  language?: string | null;
}

export interface GitHubRepoListResponse {
  repos: GitHubRepoItem[];
  total_repos: number;
  mode: "live" | "mock";
  connected_login?: string | null;
}

export interface GitHubTreeFile {
  path: string;
  name: string;
  sha: string;
  size_bytes: number;
  category: "readme" | "docs" | "code" | "config" | string;
  ingested_status?: string | null;
  outdated: boolean;
}

export interface GitHubTreeResponse {
  repo: string;
  branch: string;
  commit_sha?: string | null;
  total_files: number;
  files: GitHubTreeFile[];
  mode: "live" | "mock";
}

export interface GitHubImportResult {
  path: string;
  filename: string;
  sha?: string | null;
  status: "success" | "skipped" | "error" | string;
  document_id?: string | null;
  chunk_count: number;
  error_message?: string | null;
}

export interface GitHubBatchImportResponse {
  repo: string;
  branch: string;
  commit_sha?: string | null;
  total_requested: number;
  indexed_count: number;
  skipped_count: number;
  failed_count: number;
  total_chunks_created: number;
  results: GitHubImportResult[];
}

// ---------- Notion Public OAuth Connector ----------

export interface NotionConnectorStatus {
  connected: boolean;
  configured: boolean;
  mode: "live" | "mock";
  needs_reauth: boolean;
  workspace_id?: string | null;
  workspace_name?: string | null;
  workspace_icon?: string | null;
  owner_name?: string | null;
  owner_email?: string | null;
  last_sync_at?: string | null;
  sync_status: string;
  discovered_count: number;
  indexed_count: number;
  skipped_count: number;
  failed_count: number;
  last_error?: string | null;
}

export interface NotionPageItem {
  id: string;
  object_type: "page" | "database" | string;
  title: string;
  url?: string | null;
  icon?: string | null;
  parent_type?: string | null;
  last_edited_time?: string | null;
  archived: boolean;
  ingested_status?: string | null;
  outdated: boolean;
}

export interface NotionPageListResponse {
  pages: NotionPageItem[];
  total_pages: number;
  mode: "live" | "mock";
  workspace_name?: string | null;
}

export interface NotionImportResult {
  page_id: string;
  object_type: string;
  title: string;
  filename: string;
  url?: string | null;
  last_edited_time?: string | null;
  status: "success" | "skipped" | "error" | string;
  document_id?: string | null;
  chunk_count: number;
  error_message?: string | null;
}

export interface NotionBatchImportResponse {
  workspace_name?: string | null;
  total_requested: number;
  indexed_count: number;
  skipped_count: number;
  failed_count: number;
  total_chunks_created: number;
  results: NotionImportResult[];
}

// ---------- Web Knowledge Crawler ----------

export type CrawlMode = "single" | "sitemap" | "crawl";

export type CrawlJobStatus =
  | "queued"
  | "running"
  | "completed"
  | "partially_completed"
  | "failed"
  | "cancelled";

export interface CrawlJob {
  id: string;
  collection_id: string;
  workspace_id: string;
  job_type: string;
  status: CrawlJobStatus | string;
  stage: string;
  current_url?: string | null;
  cancel_requested: boolean;
  discovered_count: number;
  queued_count: number;
  fetched_count: number;
  extracted_count: number;
  indexed_count: number;
  unchanged_count: number;
  skipped_count: number;
  failed_count: number;
  total_chunks_created: number;
  elapsed_ms: number;
  error_message?: string | null;
  started_at?: string | null;
  completed_at?: string | null;
  created_at: string;
  updated_at: string;
}

export interface CrawlCollection {
  id: string;
  workspace_id: string;
  name: string;
  root_url: string;
  origin: string;
  mode: CrawlMode | string;
  max_pages: number;
  max_depth: number;
  respect_robots: boolean;
  chunking_strategy: ChunkingStrategy | string;
  status: CrawlJobStatus | string;
  robots_status?: string | null;
  discovered_count: number;
  indexed_count: number;
  skipped_count: number;
  failed_count: number;
  total_chunks: number;
  active_job?: CrawlJob | null;
  last_crawled_at?: string | null;
  last_error?: string | null;
  created_at: string;
  updated_at: string;
}

export interface CrawlPage {
  id: string;
  collection_id: string;
  document_id?: string | null;
  normalized_url: string;
  canonical_url?: string | null;
  page_title?: string | null;
  depth: number;
  status: string;
  extraction_status?: string | null;
  skip_reason?: string | null;
  error_message?: string | null;
  content_hash?: string | null;
  content_type?: string | null;
  last_modified?: string | null;
  chunk_count: number;
  fetched_at?: string | null;
  updated_at: string;
}

export interface StartCrawlResponse {
  collection: CrawlCollection;
  job: CrawlJob;
}
