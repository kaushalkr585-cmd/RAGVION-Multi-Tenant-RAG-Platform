import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import test from "node:test";
import ts from "typescript";

const uploadProgressSource = await readFile(
  new URL("../src/lib/uploadProgress.ts", import.meta.url),
  "utf8"
);
const compiled = ts.transpileModule(uploadProgressSource, {
  compilerOptions: { module: ts.ModuleKind.ESNext, target: ts.ScriptTarget.ES2022 },
}).outputText;
const mod = await import(
  `data:text/javascript;base64,${Buffer.from(compiled).toString("base64")}`
);

const {
  formatUploadBytes,
  formatDocumentTypeLabel,
  computeUploadPercentage,
  createUploadTransferItem,
  applyUploadTransferProgress,
  derivePipelineView,
  mergeDocumentStatusUpdate,
  isDocumentTerminalStatus,
  isDocumentActivelyProcessing,
} = mod;

test("formatUploadBytes and computeUploadPercentage calculate real ratios accurately", () => {
  assert.equal(formatUploadBytes(0), "0 B");
  assert.equal(formatUploadBytes(512), "512 B");
  assert.equal(formatUploadBytes(7.2 * 1024 * 1024), "7.2 MB");
  assert.equal(formatUploadBytes(12 * 1024 * 1024), "12 MB");
  assert.equal(computeUploadPercentage(0, 12_000_000), 0);
  assert.equal(computeUploadPercentage(7_200_000, 12_000_000), 60);
  assert.equal(computeUploadPercentage(15_000_000, 12_000_000), 100);
  assert.equal(formatDocumentTypeLabel("Research_Paper.pdf"), "PDF");
  assert.equal(formatDocumentTypeLabel("Notes.markdown"), "MARKDOWN");
});

test("XHR transfer state transitions track actual bytes without fabricated percentages", () => {
  let item = createUploadTransferItem({
    localId: "up_1",
    workspaceId: "ws_1",
    filename: "Research_Paper.pdf",
    fileSizeBytes: 12 * 1024 * 1024,
    strategy: "recursive",
    idempotencyKey: "idem_1",
  });
  assert.equal(item.phase, "uploading");
  assert.equal(item.uploadPercentage, 0);

  item = applyUploadTransferProgress(item, 7.2 * 1024 * 1024, 12 * 1024 * 1024);
  assert.equal(item.uploadPercentage, 60);
  assert.equal(formatUploadBytes(item.loadedBytes), "7.2 MB");
  assert.equal(formatUploadBytes(item.totalBytes), "12 MB");
});

test("derivePipelineView accurately renders PDF & non-PDF backend stages and chunk counts", () => {
  const embeddingDoc = {
    id: "doc_1",
    workspaceId: "ws_1",
    filename: "Technical_Report.pdf",
    fileType: "pdf",
    fileSizeBytes: 12 * 1024 * 1024,
    source: "local",
    totalChunks: 200,
    processedChunks: 120,
    selected: false,
    strategy: "recursive",
    status: "processing",
    currentStage: "embedding_generation",
    progressPct: 62,
  };

  const view = derivePipelineView(embeddingDoc);
  assert.equal(view.headline, "Generating embeddings");
  assert.equal(view.badgeLabel, "Processing");
  assert.equal(view.progressPct, 62);
  assert.equal(view.isTerminal, false);
  assert.deepEqual(
    view.steps.map((s) => [s.label, s.state]),
    [
      ["PDF extracted", "completed"],
      ["Text cleaned", "completed"],
      ["Chunks generated · 200", "completed"],
      ["Generating embeddings", "active"],
      ["Qdrant indexing", "pending"],
      ["Ready for RAG", "pending"],
    ]
  );
  assert.equal(view.steps[3].detail, "120 / 200 chunks");

  const docxDone = derivePipelineView({
    ...embeddingDoc,
    filename: "Handbook.docx",
    fileType: "docx",
    status: "completed",
    currentStage: "ready",
    progressPct: 100,
    processedChunks: 200,
  });
  assert.equal(docxDone.steps[0].label, "Document extracted");
  assert.equal(docxDone.steps[5].state, "completed");
  assert.equal(docxDone.isTerminal, true);
  assert.equal(docxDone.badgeLabel, "Ready");
});

test("derivePipelineView handles failed and cancelled terminal states safely", () => {
  const failed = derivePipelineView({
    id: "doc_fail",
    workspaceId: "ws_1",
    filename: "Locked.pdf",
    fileType: "pdf",
    fileSizeBytes: 1024,
    source: "local",
    totalChunks: 0,
    processedChunks: 0,
    selected: false,
    status: "failed",
    currentStage: "failed",
    progressPct: 10,
    errorDetails: "PDF file is encrypted and cannot be indexed.",
  });
  assert.equal(failed.badgeLabel, "Failed");
  assert.equal(failed.isTerminal, true);
  assert.equal(failed.steps[0].state, "failed");
  assert.equal(failed.headline, "PDF file is encrypted and cannot be indexed.");

  const cancelled = derivePipelineView({
    id: "doc_cancel",
    workspaceId: "ws_1",
    filename: "Cancel.pdf",
    fileType: "pdf",
    fileSizeBytes: 1024,
    source: "local",
    totalChunks: 40,
    processedChunks: 0,
    selected: false,
    status: "cancelled",
    currentStage: "cancelled",
    progressPct: 35,
  });
  assert.equal(cancelled.badgeLabel, "Cancelled");
  assert.equal(cancelled.isTerminal, true);
  assert.equal(isDocumentTerminalStatus(cancelled.badgeLabel.toLowerCase()), true);
  assert.equal(isDocumentActivelyProcessing("cancelled"), false);
  assert.equal(isDocumentActivelyProcessing("processing"), true);
});

test("mergeDocumentStatusUpdate preserves selection state and syncs backend truth across polling", () => {
  const initial = {
    id: "doc_9",
    workspaceId: "ws_1",
    filename: "Big.pdf",
    fileType: "pdf",
    fileSizeBytes: 12_000_000,
    source: "local",
    totalChunks: 0,
    processedChunks: 0,
    selected: false,
    status: "queued",
    currentStage: "uploaded",
    progressPct: 5,
  };

  const mid = mergeDocumentStatusUpdate(initial, {
    document_id: "doc_9",
    filename: "Big.pdf",
    status: "processing",
    current_stage: "embedding_generation",
    progress_pct: 58,
    progress_percentage: 58,
    chunk_count: 200,
    total_chunks: 200,
    processed_chunks: 100,
  });
  assert.equal(mid.progressPct, 58);
  assert.equal(mid.totalChunks, 200);
  assert.equal(mid.processedChunks, 100);
  assert.equal(mid.selected, false);

  const done = mergeDocumentStatusUpdate(mid, {
    document_id: "doc_9",
    filename: "Big.pdf",
    status: "completed",
    current_stage: "ready",
    progress_pct: 100,
    progress_percentage: 100,
    chunk_count: 200,
    total_chunks: 200,
    processed_chunks: 200,
  });
  assert.equal(done.status, "completed");
  assert.equal(done.progressPct, 100);
  assert.equal(done.selected, true);
});

test("api.ts removes 30s timeout from document uploads and uses XHR upload progress", async () => {
  const apiSource = await readFile(new URL("../src/lib/api.ts", import.meta.url), "utf8");
  assert.match(apiSource, /xhrMultipartUpload/);
  assert.match(apiSource, /xhr\.timeout = 0/);
  assert.match(apiSource, /xhr\.upload\.onprogress/);
  assert.match(apiSource, /Idempotency-Key/);
  assert.match(apiSource, /\/documents\/status\/batch/);
});
