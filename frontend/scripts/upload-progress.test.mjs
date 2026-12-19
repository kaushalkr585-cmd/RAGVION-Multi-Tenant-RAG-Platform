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
  applyIngestionProgressEvent,
  parseSseProgressChunk,
  computeWeightedBatchProgress,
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

test("VaultView and PromptCapsule snapshot FileList into File[] before clearing input.value", async () => {
  const vaultSource = await readFile(
    new URL("../src/components/VaultView.tsx", import.meta.url),
    "utf8"
  );
  const promptSource = await readFile(
    new URL("../src/components/PromptCapsule.tsx", import.meta.url),
    "utf8"
  );

  // Verify VaultView snapshots files with Array.from(files) BEFORE resetting fileInputRef.current.value = ""
  const snapshotIdx = vaultSource.indexOf("const selectedFiles = Array.from(files)");
  const clearIdx = vaultSource.indexOf('if (fileInputRef.current) fileInputRef.current.value = ""');
  const invokeIdx = vaultSource.indexOf("await onUploadFiles(selectedFiles, chunkStrategy)");
  assert.ok(snapshotIdx > 0 && clearIdx > snapshotIdx && invokeIdx > clearIdx);

  // Verify PromptCapsule snapshots e.target.files BEFORE clearing e.target.value = ""
  const pSnap = promptSource.indexOf("const selected = Array.from(e.target.files)");
  const pClear = promptSource.indexOf('e.target.value = ""');
  const pInvoke = promptSource.indexOf("await onUploadLocalFiles(selected)");
  assert.ok(pSnap > 0 && pClear > pSnap && pInvoke > pClear);

  // Simulate live DOM FileList clearing behavior: resetting input.value mutates live FileList to length 0,
  // while the snapshotted array retains all File entries intact.
  const mockLiveList = [{ name: "Research_Paper.pdf", size: 1024 }];
  const captured = Array.from(mockLiveList);
  mockLiveList.length = 0; // Browser behavior upon input.value = ""
  assert.equal(mockLiveList.length, 0);
  assert.equal(captured.length, 1);
  assert.equal(captured[0].name, "Research_Paper.pdf");
});

test("applyIngestionProgressEvent prevents cross-doc overwrite and completed regression", () => {
  const doc = {
    id: "doc_sse",
    workspaceId: "ws_1",
    filename: "Guide.pdf",
    fileType: "pdf",
    fileSizeBytes: 2_000_000,
    source: "local",
    totalChunks: 10,
    processedChunks: 0,
    selected: false,
    status: "queued",
    currentStage: "document_received",
    progressPct: 5,
  };

  // Mismatched document_id must be ignored
  const ignored = applyIngestionProgressEvent(doc, {
    document_id: "other_doc",
    filename: "Other.pdf",
    phase: "ingestion",
    status: "processing",
    stage: "embedding",
    progress: 65,
  });
  assert.equal(ignored, doc);

  // Indeterminate Google Drive event sets progressIndeterminate=true
  const indet = applyIngestionProgressEvent(doc, {
    document_id: "doc_sse",
    filename: "Guide.pdf",
    phase: "upload",
    status: "downloading",
    stage: "downloading",
    progress: null,
    message: "Downloading from Google Drive...",
  });
  assert.equal(indet.progressIndeterminate, true);
  assert.equal(indet.statusMessage, "Downloading from Google Drive...");
  assert.equal(derivePipelineView(indet).progressIndeterminate, true);

  // Finalizing stays under 100% until completed
  const fin = applyIngestionProgressEvent(indet, {
    document_id: "doc_sse",
    filename: "Guide.pdf",
    phase: "ingestion",
    status: "processing",
    stage: "finalizing",
    progress: 95,
    total_chunks: 10,
    processed_chunks: 10,
  });
  assert.equal(fin.progressPct, 95);
  assert.equal(fin.progressIndeterminate, false);
  assert.equal(fin.uploadCompleted, true);

  const done = applyIngestionProgressEvent(fin, {
    document_id: "doc_sse",
    filename: "Guide.pdf",
    phase: "ingestion",
    status: "completed",
    stage: "completed",
    progress: 100,
    total_chunks: 10,
    processed_chunks: 10,
  });
  assert.equal(done.status, "completed");
  assert.equal(done.progressPct, 100);
  assert.equal(done.selected, true);

  // Late stale event must not regress completed document
  const stale = applyIngestionProgressEvent(done, {
    document_id: "doc_sse",
    filename: "Guide.pdf",
    phase: "ingestion",
    status: "processing",
    stage: "embedding",
    progress: 50,
  });
  assert.equal(stale.status, "completed");
  assert.equal(stale.progressPct, 100);
});

test("parseSseProgressChunk decodes multi-frame SSE streams and keeps partial remainder", () => {
  const chunk =
    ": keepalive\n\n" +
    'event: progress\ndata: {"document_id":"d1","filename":"a.pdf","phase":"ingestion","status":"processing","stage":"chunking","progress":40}\n\n' +
    'event: progress\ndata: {"document_id":"d2","filename":"b.pdf"';
  const { events, remainder } = parseSseProgressChunk(chunk);
  assert.equal(events.length, 1);
  assert.equal(events[0].document_id, "d1");
  assert.equal(events[0].progress, 40);
  assert.ok(remainder.includes('"document_id":"d2"'));
});

test("computeWeightedBatchProgress weights items by file size and separates transfer/ingestion phases", () => {
  const smallDone = {
    id: "small",
    workspaceId: "ws",
    filename: "small.txt",
    fileType: "txt",
    fileSizeBytes: 1_000_000,
    source: "local",
    totalChunks: 4,
    processedChunks: 4,
    selected: true,
    status: "completed",
    progressPct: 100,
  };
  const largeTransfer = {
    localId: "up_large",
    workspaceId: "ws",
    filename: "large.pdf",
    fileType: "PDF",
    fileSizeBytes: 9_000_000,
    strategy: "recursive",
    phase: "uploading",
    loadedBytes: 4_500_000,
    totalBytes: 9_000_000,
    uploadPercentage: 50,
    idempotencyKey: "k1",
  };
  const summary = computeWeightedBatchProgress([largeTransfer], [smallDone]);
  assert.equal(summary.total, 2);
  assert.equal(summary.completed, 1);
  assert.equal(summary.uploading, 1);
  // 1MB * 1.0 + 9MB * (0.35 * 0.5) = 2.575 / 10 = ~26% (NOT naive 75% average)
  assert.equal(summary.overallPct, 26);
});
