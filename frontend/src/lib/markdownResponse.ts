import type { ResponseContentType, ResponseFormatKind } from "./types";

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

const EMAIL_HEADER_RE = /(?:^|\n)\s*(?:\*\*)?(?:subject|to|cc|bcc)(?:\*\*)?\s*:/i;
const EMAIL_HEADER_LINE_RE = /^(?:\*\*)?(to|cc|bcc|subject)(?:\*\*)?\s*:\s*(?:\*\*)?\s*(.*?)\s*(?:\*\*)?$/i;
const INLINE_EMAIL_CITATION_RE = /(?:\s*(?:【(?:Source\s*)?\d+(?:\s*,\s*Page\s*\d+)?】|\[(?:Source\s+\d+(?:\s*,\s*Page\s*\d+)?|\d+)\]))+/gi;
const MAILTO_LINK_RE = /\[([^\]]+@[^\]]+)\]\(mailto:[^)]+\)/gi;
const EMAIL_SALUTATION_RE =
  /(?:^|\n)\s*(?:dear|hello|hi|good\s+(?:morning|afternoon|evening))\s+[^\n,]{1,60},/i;
const EMAIL_SIGNOFF_RE =
  /(?:^|\n)\s*(?:best(?:\s+regards)?|warm\s+regards|kind\s+regards|regards|sincerely|thanks|thank\s+you|yours\s+(?:truly|sincerely|faithfully)|cheers),?\s*(?:\n|$)/i;
const STRONG_CODE_SYNTAX_RE =
  /(?:^\s*(?:import|from|def|class|async\s+def|function|const|let|var|export|return|public\s+class|private\s+|SELECT\s+|INSERT\s+INTO|UPDATE\s+|DELETE\s+FROM|CREATE\s+TABLE|#!\/bin\/|curl\s+-)\b|\{\s*\n[\s\S]*\n\s*\})/m;
const REAL_CODE_LANGS = new Set([
  "python", "py", "javascript", "js", "typescript", "ts", "tsx", "jsx", "java",
  "c", "cpp", "cc", "csharp", "cs", "go", "golang", "rust", "rs", "ruby", "rb",
  "php", "swift", "kotlin", "kt", "scala", "sql", "bash", "sh", "shell", "zsh",
  "powershell", "ps1", "yaml", "yml", "toml", "ini", "xml", "html", "css", "scss",
  "dockerfile", "makefile", "graphql", "json", "jsonc", "r", "matlab", "perl", "lua",
]);

/**
 * Returns true if the text clearly represents a readable email draft or formal letter
 * (never triggers merely because of email addresses, URLs, or special characters).
 */
export function looksLikeEmailOrLetter(text: string): boolean {
  const s = (text || "").trim();
  if (!s || s.length < 40) return false;
  if (STRONG_CODE_SYNTAX_RE.test(s)) return false;
  const hasHeader = EMAIL_HEADER_RE.test(s);
  const hasSalutation = EMAIL_SALUTATION_RE.test(s);
  const hasSignoff = EMAIL_SIGNOFF_RE.test(s);
  return (hasHeader && (hasSalutation || hasSignoff)) || (hasSalutation && hasSignoff);
}

/**
 * Unwraps fenced code blocks (` ``` `, ` ```text `, ` ```email `, etc.) that actually
 * hold an email draft or formal letter, and removes accidental 4-space paragraph indents
 * that Markdown would otherwise turn into horizontal-scrolling `<pre><code>` blocks.
 */
export function unwrapAccidentalProseCodeFences(text: string): string {
  if (!text) return "";
  let out = text;
  if (out.includes("```")) {
    out = out.replace(/```([a-zA-Z0-9_+-]*)\s*\n([\s\S]*?)```/g, (full, rawLang: string, body: string) => {
      const lang = (rawLang || "").trim().toLowerCase();
      if (REAL_CODE_LANGS.has(lang)) return full;
      if (
        ["", "text", "txt", "plaintext", "plain", "email", "mail", "letter", "markdown", "md"].includes(lang) &&
        looksLikeEmailOrLetter(body)
      ) {
        const cleanedLines = body
          .trim()
          .split("\n")
          .map((ln) => (ln.startsWith("    ") && !ln.trimStart().startsWith("-") && !ln.trimStart().startsWith("*") ? ln.slice(4) : ln));
        const unwrapped = cleanedLines.join("\n").trim();
        return `\n\n${unwrapped}\n\n`;
      }
      return full;
    });
  }
  // If an un-fenced email draft has 4-space indented prose paragraphs, dedent them so Markdown never makes a code block.
  if (!out.includes("```") && looksLikeEmailOrLetter(out)) {
    const lines = out.split("\n");
    const indentedProseCount = lines.filter((ln) => /^ {4,}[^\s\-*]/.test(ln)).length;
    if (indentedProseCount >= 2) {
      out = lines
        .map((ln) => (/^ {4,}[^\s\-*]/.test(ln) ? ln.replace(/^ {4,}/, "") : ln))
        .join("\n");
    }
  }
  return out.replace(/\n{3,}/g, "\n\n");
}

export interface ParsedEmailDraft {
  intro: string;
  to: string;
  cc: string;
  bcc: string;
  subject: string;
  body: string;
  outro: string;
  fullEmailText: string;
}

function cleanEmailText(text: string): string {
  return (text || "")
    .replace(MAILTO_LINK_RE, "$1")
    .replace(INLINE_EMAIL_CITATION_RE, "")
    .replace(/[ \t]+([.,;:!?])/g, "$1")
    .replace(/[ \t]{2,}/g, " ")
    .trim();
}

/**
 * Separates an email draft (recipient headers + subject + body) from optional assistant
 * intro/outro notes so emails render cleanly in normal typography with zero raw Markdown
 * artifacts or leaked internal `[Source N]` citations.
 */
export function extractEmailDraft(raw: string): ParsedEmailDraft | null {
  const cleaned = unwrapAccidentalProseCodeFences(raw || "").trim();
  if (!looksLikeEmailOrLetter(cleaned)) return null;

  const lines = cleaned.split("\n");
  let firstHeaderIdx = -1;
  let lastHeaderIdx = -1;
  let to = "";
  let cc = "";
  let bcc = "";
  let subject = "";

  // Scan top header block (To / Cc / Bcc / Subject) even if mixed with blank lines.
  for (let i = 0; i < Math.min(lines.length, 16); i++) {
    const trimmed = lines[i].trim();
    if (!trimmed) continue;
    const m = EMAIL_HEADER_LINE_RE.exec(trimmed);
    if (m) {
      const key = m[1].toLowerCase();
      const val = cleanEmailText(m[2].replace(/^\*+|\*+$/g, "").trim());
      if (firstHeaderIdx === -1) firstHeaderIdx = i;
      lastHeaderIdx = i;
      if (key === "to" && !to) to = val;
      else if (key === "cc" && !cc) cc = val;
      else if (key === "bcc" && !bcc) bcc = val;
      else if (key === "subject" && !subject) subject = val;
    } else if (firstHeaderIdx !== -1 && i > lastHeaderIdx) {
      break;
    }
  }

  let bodyStart = lastHeaderIdx >= 0 ? lastHeaderIdx + 1 : -1;
  let intro = "";
  if (firstHeaderIdx > 0) {
    intro = lines.slice(0, firstHeaderIdx).join("\n").replace(/\n-{3,}\s*$/, "").trim();
  } else if (firstHeaderIdx === -1) {
    const salIdx = lines.findIndex((ln) => EMAIL_SALUTATION_RE.test(ln));
    if (salIdx === -1) return null;
    intro = lines.slice(0, salIdx).join("\n").replace(/\n-{3,}\s*$/, "").trim();
    bodyStart = salIdx;
  }

  const remaining = lines.slice(Math.max(0, bodyStart));
  while (remaining.length > 0 && (!remaining[0].trim() || /^[-*_]{3,}$/.test(remaining[0].trim()))) {
    remaining.shift();
  }

  // Split trailing horizontal rule + assistant commentary ("Let me know if you want changes...")
  let outro = "";
  const hrIdx = remaining.findIndex((ln, idx) => idx > 1 && /^[-*_]{3,}$/.test(ln.trim()));
  if (hrIdx !== -1) {
    outro = remaining.slice(hrIdx + 1).join("\n").trim();
    remaining.splice(hrIdx);
  } else {
    const noteIdx = remaining.findIndex(
      (ln, idx) =>
        idx > 2 &&
        /^(?:\*\*)?(?:note|tip|notes|suggestions?|feel free|let me know|i can also|would you like|before sending)\b/i.test(
          ln.trim()
        )
    );
    if (noteIdx !== -1) {
      outro = remaining.slice(noteIdx).join("\n").trim();
      remaining.splice(noteIdx);
    }
  }

  // Remove any accidental duplicated To/Cc/Bcc/Subject lines left inside the top of body.
  while (remaining.length > 0) {
    const top = remaining[0].trim();
    if (!top) {
      remaining.shift();
      continue;
    }
    const hm = EMAIL_HEADER_LINE_RE.exec(top);
    if (hm) {
      const k = hm[1].toLowerCase();
      const v = cleanEmailText(hm[2].replace(/^\*+|\*+$/g, "").trim());
      if (k === "to" && !to) to = v;
      if (k === "cc" && !cc) cc = v;
      if (k === "bcc" && !bcc) bcc = v;
      if (k === "subject" && !subject) subject = v;
      remaining.shift();
      continue;
    }
    break;
  }

  const body = remaining
    .join("\n")
    .split("\n")
    .map((ln) => cleanEmailText(ln).length === 0 ? "" : ln.replace(MAILTO_LINK_RE, "$1").replace(INLINE_EMAIL_CITATION_RE, "").replace(/[ \t]+([.,;:!?])/g, "$1"))
    .join("\n")
    .replace(/\n{3,}/g, "\n\n")
    .trim();

  if (!body) return null;

  const headerParts: string[] = [];
  if (to) headerParts.push(`To: ${to}`);
  if (cc) headerParts.push(`Cc: ${cc}`);
  if (bcc) headerParts.push(`Bcc: ${bcc}`);
  if (subject) headerParts.push(`Subject: ${subject}`);
  const fullEmailText = headerParts.length > 0 ? `${headerParts.join("\n")}\n\n${body}` : body;

  return {
    intro,
    to,
    cc,
    bcc,
    subject,
    body,
    outro,
    fullEmailText,
  };
}

/**
 * Classifies rendered assistant content into a structured UI content type.
 */
export function classifyResponseContent(
  raw: string,
  responseFormat?: ResponseFormatKind | null
): ResponseContentType {
  if (responseFormat === "json") return "json";
  const cleaned = unwrapAccidentalProseCodeFences(raw || "").trim();
  if (!cleaned) return "conversational";
  if (looksLikeEmailOrLetter(cleaned)) {
    return EMAIL_HEADER_RE.test(cleaned) ? "email_draft" : "formal_letter";
  }
  const trimmed = cleaned;
  // Pure fenced programming code response
  const singleFence = /^```([a-zA-Z0-9_+-]+)\n[\s\S]*```$/.exec(trimmed);
  if (singleFence && REAL_CODE_LANGS.has(singleFence[1].toLowerCase())) {
    return singleFence[1].toLowerCase() === "json" ? "json" : "code";
  }
  if (/^\|.+\|\s*\n\|[\s:\-|]+\|/m.test(trimmed)) return "table";
  if (/\$\$[\s\S]+\$\$/.test(trimmed)) return "math";
  if (/^\s*1\.\s+/m.test(trimmed) && /^\s*2\.\s+/m.test(trimmed)) return "instructions";
  if (/(?:^|\n)#{1,3}\s+/.test(trimmed) && trimmed.length >= 450) return "report";
  if (/^\s*[-*]\s+/m.test(trimmed) && trimmed.split("\n").length >= 4) return "list";
  return "conversational";
}

/**
 * Returns true when an assistant message is a substantial editable document
 * (emails, letters, reports, articles, essays, proposals) — never short chats or pure code.
 */
export function isEditorEligible(
  raw: string,
  contentType: ResponseContentType
): boolean {
  const cleaned = (raw || "").trim();
  if (!cleaned) return false;
  if (contentType === "code" || contentType === "json") return false;
  if (contentType === "email_draft" || contentType === "formal_letter") return true;
  if (contentType === "report" || contentType === "summary") return true;
  // Substantial multi-paragraph prose documents
  const nonCodeText = cleaned.replace(/```[\s\S]*?```/g, "").trim();
  return nonCodeText.length >= 420 && nonCodeText.split(/\n\s*\n/).length >= 2;
}

/**
 * Derives a clean default document title for the Open Editor workspace.
 */
export function deriveEditorTitle(
  raw: string,
  contentType: ResponseContentType
): string {
  if (contentType === "email_draft") {
    const draft = extractEmailDraft(raw);
    if (draft?.subject) return draft.subject.slice(0, 80);
    return "Email Draft";
  }
  if (contentType === "formal_letter") return "Letter Draft";
  const heading = /^#{1,3}\s+(.+)$/m.exec(raw || "");
  if (heading?.[1]) return heading[1].replace(/\*\*/g, "").trim().slice(0, 80);
  if (contentType === "report") return "Report Draft";
  if (contentType === "summary") return "Summary Draft";
  return "Document Draft";
}

/**
 * Strips raw internal status enum prefixes such as `INSUFFICIENT_EVIDENCE:` from
 * user-facing assistant prose while leaving programming code blocks untouched.
 */
export function sanitizeInternalStatusTokens(raw: string): string {
  if (!raw || !/INSUFFICIENT_EVIDENCE/i.test(raw)) return raw;
  const FRIENDLY_FALLBACK =
    "I couldn't retrieve all the requested entries confidently. I may need to inspect more of the document to provide a complete list.";
  const parts = raw.split(/(```[\s\S]*?(?:```|$)|~~~[\s\S]*?(?:~~~|$)|`[^`\n]+`)/g);
  return parts
    .map((part, idx) => {
      if (idx % 2 === 1) return part;
      let cleaned = part.replace(
        /^\s*(?:\*\*)?INSUFFICIENT_EVIDENCE(?:\*\*)?\s*[:\-—]?\s*/gim,
        ""
      );
      cleaned = cleaned.replace(
        /\bINSUFFICIENT_EVIDENCE\s*[:\-—]?\s*/g,
        ""
      );
      const trimmed = cleaned.trim();
      if (!trimmed && part.trim()) return FRIENDLY_FALLBACK;
      return trimmed ? cleaned.replace(/^\s+/, "") : cleaned;
    })
    .join("")
    .trim();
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
    const stabilized = stabilizeStreamingMarkdown(safeRaw, true, "markdown");
    return {
      content: sanitizeInternalStatusTokens(unwrapAccidentalProseCodeFences(stabilized)),
      format: "markdown",
    };
  }

  const unwrapped = tryUnwrapUnexpectedJsonToMarkdown(safeRaw);
  if (unwrapped) {
    return {
      content: sanitizeInternalStatusTokens(unwrapAccidentalProseCodeFences(unwrapped)),
      format: "markdown",
    };
  }

  return {
    content: sanitizeInternalStatusTokens(unwrapAccidentalProseCodeFences(safeRaw)),
    format: "markdown",
  };
}
