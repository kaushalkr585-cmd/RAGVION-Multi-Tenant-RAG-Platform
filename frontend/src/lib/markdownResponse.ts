import type { ResponseFormatKind } from "./types";

const ENVELOPE_TEXT_KEYS = [
  "content",
  "answer",
  "response",
  "reply",
  "markdown",
  "explanation",
  "summary",
  "message",
  "text",
] as const;

const ENVELOPE_META_KEYS = new Set([
  "format",
  "response_format",
  "intent",
  "sources",
  "citations",
  "metadata",
  "guardrails",
  "provenance",
  "trace_id",
  "conversation_mode",
  "response_type",
  "grounding_status",
  "status",
]);

function humanizeHeading(key: string): string {
  const acronyms: Record<string, string> = {
    api: "API",
    json: "JSON",
    rag: "RAG",
    llm: "LLM",
    sla: "SLA",
    sql: "SQL",
  };
  return (key || "Details")
    .replace(/[_-]+/g, " ")
    .trim()
    .split(/\s+/)
    .filter(Boolean)
    .map((w) => acronyms[w.toLowerCase()] ?? w.charAt(0).toUpperCase() + w.slice(1))
    .join(" ");
}

function looksLikePythonSnippet(text: string): boolean {
  const s = text.trim();
  if (!s.includes("\n") || s.includes("```")) return false;
  const cues = ["from pydantic import", "import ", "class ", "def ", "print(", "model_dump(", "BaseModel"];
  let hits = 0;
  for (const cue of cues) {
    if (s.includes(cue)) hits++;
  }
  return hits >= 2;
}

function formatJsonValueAsMarkdown(val: unknown, depth = 0): string {
  if (val === null || val === undefined) return "";
  if (typeof val === "boolean") return val ? "Yes" : "No";
  if (typeof val === "number") return String(val);
  if (typeof val === "string") {
    const t = val.trim();
    if (!t) return "";
    return looksLikePythonSnippet(t) ? `\`\`\`python\n${t}\n\`\`\`` : t;
  }
  if (Array.isArray(val)) {
    const lines: string[] = [];
    for (const item of val) {
      if (item && typeof item === "object" && !Array.isArray(item)) {
        const parts: string[] = [];
        for (const [k, v] of Object.entries(item as Record<string, unknown>)) {
          const r = formatJsonValueAsMarkdown(v, depth + 1);
          if (r) parts.push(`**${humanizeHeading(k)}:** ${r}`);
        }
        if (parts.length > 0) lines.push(`- ${parts.join(" — ")}`);
      } else {
        const r = formatJsonValueAsMarkdown(item, depth + 1);
        if (r) lines.push(`- ${r}`);
      }
    }
    return lines.join("\n");
  }
  if (typeof val === "object") {
    const sections: string[] = [];
    const heading = "#".repeat(Math.min(4, 3 + depth));
    for (const [k, v] of Object.entries(val as Record<string, unknown>)) {
      if (depth === 0 && ENVELOPE_META_KEYS.has(k.toLowerCase())) continue;
      const r = formatJsonValueAsMarkdown(v, depth + 1);
      if (!r) continue;
      if (depth === 0) {
        sections.push(`${heading} ${humanizeHeading(k)}\n\n${r}`);
      } else {
        sections.push(`- **${humanizeHeading(k)}:** ${r}`);
      }
    }
    return depth === 0 ? sections.join("\n\n") : sections.join("\n");
  }
  return String(val);
}

function tryUnwrapUnexpectedJsonToMarkdown(raw: string): string | null {
  const trimmed = raw.trim();
  if (!trimmed) return null;

  let candidate = trimmed;
  const fenced = /^```(?:json)?\s*([\s\S]*?)\s*```$/i.exec(trimmed);
  if (fenced) {
    candidate = fenced[1].trim();
  }
  if (!(candidate.startsWith("{") && candidate.endsWith("}")) && !(candidate.startsWith("[") && candidate.endsWith("]"))) {
    return null;
  }

  let parsed: unknown;
  try {
    parsed = JSON.parse(candidate);
  } catch {
    return null;
  }

  if (parsed && typeof parsed === "object" && !Array.isArray(parsed)) {
    const obj = parsed as Record<string, unknown>;
    for (const key of ENVELOPE_TEXT_KEYS) {
      const val = obj[key];
      if (typeof val === "string" && val.trim()) {
        const extraNonMeta = Object.keys(obj).filter(
          (k) => k !== key && !ENVELOPE_META_KEYS.has(k.toLowerCase()) && obj[k] !== null && obj[k] !== "" && !(Array.isArray(obj[k]) && (obj[k] as unknown[]).length === 0)
        );
        if (extraNonMeta.length === 0) {
          return val.trim();
        }
      }
    }
    const md = formatJsonValueAsMarkdown(obj, 0).trim();
    return md || null;
  }

  if (Array.isArray(parsed)) {
    const md = formatJsonValueAsMarkdown(parsed, 0).trim();
    return md || null;
  }

  return null;
}

/**
 * Stabilize incomplete trailing Markdown constructs (unclosed code fences, partial table rows,
 * and unclosed display math) while streaming so AST parsing never flickers or throws errors.
 * Never parses incomplete JSON mid-stream.
 */
export function stabilizeStreamingMarkdown(
  raw: string,
  isStreaming: boolean,
  responseFormat?: ResponseFormatKind | null
): string {
  if (!isStreaming || !raw) return raw;

  if (responseFormat === "json") {
    const trimmed = raw.trimStart();
    if (trimmed.startsWith("```")) return raw;
    return `\`\`\`json\n${raw.replace(/\n$/, "")}\n\`\`\``;
  }

  const endsWithNewline = raw.endsWith("\n");
  const lines = raw.split("\n");

  let inFence = false;
  let fenceMarker = "```";
  for (const line of lines) {
    const m = /^(\s*)(`{3,}|~{3,})/.exec(line);
    if (!m) continue;
    const token = m[2];
    if (!inFence) {
      inFence = true;
      fenceMarker = token[0].repeat(token.length);
    } else if (token[0] === fenceMarker[0] && token.length >= fenceMarker.length && line.trim() === token) {
      inFence = false;
    }
  }

  let out = raw;

  if (inFence) {
    return `${out}${endsWithNewline ? "" : "\n"}${fenceMarker}`;
  }

  if (!endsWithNewline && lines.length >= 2) {
    const lastLine = lines[lines.length - 1];
    const prevLine = lines[lines.length - 2];
    const looksLikeTableTail = lastLine.trimStart().startsWith("|");
    const hasTableAbove = prevLine.trimStart().startsWith("|");
    if (looksLikeTableTail && hasTableAbove) {
      out = lines.slice(0, -1).join("\n");
    }
  }

  const nonCodeParts = out.split(/(```[\s\S]*?```|~~~[\s\S]*?~~~)/g);
  const lastPartIdx = nonCodeParts.length - 1;
  if (lastPartIdx >= 0 && lastPartIdx % 2 === 0) {
    const proseTail = nonCodeParts[lastPartIdx];
    const ddMatches = proseTail.match(/\$\$/g);
    if (ddMatches && ddMatches.length % 2 === 1) {
      const lastOpenIdx = proseTail.lastIndexOf("$$");
      if (lastOpenIdx !== -1) {
        const incompleteMath = proseTail.slice(lastOpenIdx + 2).trim();
        nonCodeParts[lastPartIdx] =
          proseTail.slice(0, lastOpenIdx) + (incompleteMath ? `\`${incompleteMath}\`` : "");
        out = nonCodeParts.join("");
      }
    }
  }

  return out;
}

/**
 * Normalize completed or streaming response text according to the explicit ResponseFormat contract:
 * - Explicit JSON -> rendered cleanly in syntax-highlighted JSON block once complete (never JSON.parse mid-stream)
 * - Normal Markdown -> prevents raw internal envelopes or topic-keyed JSON dicts from rendering verbatim
 */
export function normalizeRenderedContent(
  raw: string,
  responseFormat?: ResponseFormatKind | null,
  isStreaming = false
): { content: string; format: ResponseFormatKind } {
  const safeRaw = raw || "";

  if (responseFormat === "json") {
    if (isStreaming) {
      return {
        content: stabilizeStreamingMarkdown(safeRaw, true, "json"),
        format: "json",
      };
    }
    const trimmed = safeRaw.trim();
    const fenced = /^```(?:json)?\s*([\s\S]*?)\s*```$/i.exec(trimmed);
    const candidate = fenced ? fenced[1].trim() : trimmed;
    try {
      const parsed = JSON.parse(candidate);
      const pretty = JSON.stringify(parsed, null, 2);
      return {
        content: `\`\`\`json\n${pretty}\n\`\`\``,
        format: "json",
      };
    } catch {
      return {
        content: candidate.startsWith("{") || candidate.startsWith("[")
          ? `\`\`\`json\n${candidate}\n\`\`\``
          : safeRaw,
        format: candidate.startsWith("{") || candidate.startsWith("[") ? "json" : "markdown",
      };
    }
  }

  if (isStreaming) {
    return {
      content: stabilizeStreamingMarkdown(safeRaw, true, "markdown"),
      format: "markdown",
    };
  }

  const unwrapped = tryUnwrapUnexpectedJsonToMarkdown(safeRaw);
  if (unwrapped) {
    return {
      content: unwrapped,
      format: "markdown",
    };
  }

  return {
    content: safeRaw,
    format: "markdown",
  };
}
