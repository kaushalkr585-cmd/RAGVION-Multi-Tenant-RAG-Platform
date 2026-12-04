"use client";

import React, { useState, useMemo } from "react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import remarkMath from "remark-math";
import rehypeKatex from "rehype-katex";
import rehypeHighlight from "rehype-highlight";
import { Copy, Check } from "@/components/icons";
import { CitationItem } from "@/lib/types";

const CITATION_PATTERN = /(?:【(?:Source\s+)?(\d+)】|\[(?:Source\s+)?(\d+)\])/g;
const TABLE_HTML_TAG_PATTERN = /<\/?(?:ul|ol|li|br|strong|b|em|i|code|p)\b/i;
const REMARK_PLUGINS = [remarkGfm, remarkMath];
const REHYPE_PLUGINS = [rehypeKatex, rehypeHighlight];

interface MarkdownRendererProps {
  content: string;
  isStreaming?: boolean;
  citations?: CitationItem[];
  onCitationClick?: (citation: CitationItem) => void;
  activeCitationIndex?: number | null;
  className?: string;
}

/**
 * Stabilize incomplete trailing Markdown constructs (unclosed code fences, partial table rows,
 * and unclosed display math) while streaming so AST parsing never flickers or flashes errors.
 * When isStreaming is false, returns text untouched so final output matches persisted output 100%.
 */
function stabilizeStreamingMarkdown(raw: string, isStreaming: boolean): string {
  if (!isStreaming || !raw) return raw;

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

  // 1. If inside an unclosed code fence, close it cleanly so <pre> syntax highlighting stays steady
  if (inFence) {
    return `${out}${endsWithNewline ? "" : "\n"}${fenceMarker}`;
  }

  // 2. If trailing line is an unfinished table row (started with `|` without trailing `\n`),
  // hold that incomplete row briefly until newline finishes it so table columns don't jump mid-cell.
  if (!endsWithNewline && lines.length >= 2) {
    const lastLine = lines[lines.length - 1];
    const prevLine = lines[lines.length - 2];
    const looksLikeTableTail = lastLine.trimStart().startsWith("|");
    const hasTableAbove = prevLine.trimStart().startsWith("|");
    if (looksLikeTableTail && hasTableAbove) {
      out = lines.slice(0, -1).join("\n");
    }
  }

  // 3. Avoid flashing raw KaTeX parse errors on unclosed trailing $$ display math blocks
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

const ENTITY_MAP: Record<string, string> = {
  "&amp;": "&",
  "&lt;": "<",
  "&gt;": ">",
  "&quot;": '"',
  "&#39;": "'",
  "&apos;": "'",
  "&nbsp;": " ",
};

function decodeEntities(str: string): string {
  return str.replace(/&(?:amp|lt|gt|quot|#39|apos|nbsp);/g, (m) => ENTITY_MAP[m] ?? m);
}

/**
 * Convert nested or flat HTML <ul>/<ol>/<li> lists outside table rows into Markdown lists.
 */
function convertHtmlListsToMarkdown(input: string): string {
  let out = input;

  // Iteratively resolve innermost <ul> or <ol> blocks first so nested lists indent accurately
  const listRegex = /<(ul|ol)\b[^>]*>((?:(?!<\/?(?:ul|ol)\b)[\s\S])*)<\/\1>/gi;
  let depthPass = 0;

  while (listRegex.test(out) && depthPass < 6) {
    out = out.replace(listRegex, (_, tag: string, inner: string) => {
      const isOrdered = tag.toLowerCase() === "ol";
      let counter = 1;
      const items: string[] = [];

      const liRegex = /<li\b[^>]*>([\s\S]*?)<\/li>/gi;
      let liMatch: RegExpExecArray | null;
      while ((liMatch = liRegex.exec(inner)) !== null) {
        const rawItem = liMatch[1].trim();
        // Separate any already-converted nested markdown list lines
        const lines = rawItem.split("\n").map((line) => line.trimEnd());
        const prefix = isOrdered ? `${counter++}. ` : "- ";
        const firstLine = (lines[0] || "").trim();
        const restLines = lines
          .slice(1)
          .filter((l) => l.length > 0)
          .map((l) => `  ${l}`);
        items.push([`${prefix}${firstLine}`, ...restLines].join("\n"));
      }

      if (items.length === 0) {
        return inner.replace(/<\/?li\b[^>]*>/gi, " ").trim();
      }
      return `\n${items.join("\n")}\n`;
    });
    listRegex.lastIndex = 0;
    depthPass++;
  }

  // Fallback for orphan <li> tags outside <ul>/<ol>
  out = out.replace(/<li\b[^>]*>([\s\S]*?)<\/li>/gi, "\n- $1\n");
  out = out.replace(/<\/?(?:ul|ol)\b[^>]*>/gi, "\n");
  return out;
}

/**
 * Convert HTML <table> blocks into clean GFM Markdown tables when outside code blocks.
 */
function convertHtmlTablesToMarkdown(input: string): string {
  return input.replace(/<table\b[^>]*>([\s\S]*?)<\/table>/gi, (_, tableInner: string) => {
    const rows: string[][] = [];
    const trRegex = /<tr\b[^>]*>([\s\S]*?)<\/tr>/gi;
    let trMatch: RegExpExecArray | null;

    while ((trMatch = trRegex.exec(tableInner)) !== null) {
      const cells: string[] = [];
      const cellRegex = /<(th|td)\b[^>]*>([\s\S]*?)<\/\1>/gi;
      let cellMatch: RegExpExecArray | null;
      while ((cellMatch = cellRegex.exec(trMatch[1])) !== null) {
        // Keep safe inline/list markup inside cells single-line so GFM table row stays valid
        const cellVal = cellMatch[2]
          .replace(/\r?\n+/g, " ")
          .replace(/\|/g, "\\|")
          .trim();
        cells.push(cellVal);
      }
      if (cells.length > 0) {
        rows.push(cells);
      }
    }

    if (rows.length === 0) return "";
    const colCount = Math.max(...rows.map((r) => r.length));
    const padRow = (r: string[]) => {
      const copy = [...r];
      while (copy.length < colCount) copy.push("");
      return `| ${copy.join(" | ")} |`;
    };

    const header = padRow(rows[0]);
    const separator = `| ${Array(colCount).fill("---").join(" | ")} |`;
    const body = rows.slice(1).map(padRow);
    return `\n\n${[header, separator, ...body].join("\n")}\n\n`;
  });
}

function normalizeProseChunk(segment: string): string {
  if (!segment) return "";

  // Decode entity-encoded tags first so &lt;ul&gt;&lt;li&gt; are parsed into proper markdown lists
  let cleaned = decodeEntities(segment);

  // Strip dangerous or invisible container tags completely
  cleaned = cleaned.replace(/<(script|style|iframe|object|embed)\b[^>]*>[\s\S]*?<\/\1>/gi, "");
  cleaned = cleaned.replace(/<\/?(?:script|style|iframe|object|embed|div|span)\b[^>]*>/gi, "");

  // Convert full HTML tables to Markdown tables first
  cleaned = convertHtmlTablesToMarkdown(cleaned);

  // Convert display math \[ ... \] -> $$ ... $$ and inline math \( ... \) -> $ ... $
  cleaned = cleaned.replace(/\\\[([\s\S]*?)\\\]/g, (_, math) => `\n$$\n${math.trim()}\n$$\n`);
  cleaned = cleaned.replace(/\\\(([\s\S]*?)\\\)/g, (_, math) => `$${math.trim()}$`);

  // Process line-by-line so Markdown table rows never have newlines injected into them
  const lines = cleaned.split("\n");
  const normalizedLines: string[] = [];
  let proseBuffer: string[] = [];

  const flushProseBuffer = () => {
    if (proseBuffer.length === 0) return;
    let block = proseBuffer.join("\n");

    // Convert HTML structural elements in normal prose to native Markdown
    block = block.replace(/<br\s*\/?>/gi, "\n");
    block = block.replace(/<hr\s*\/?>/gi, "\n\n---\n\n");
    block = block.replace(/<h([1-6])\b[^>]*>([\s\S]*?)<\/h\1>/gi, (_, lvl, txt) => {
      return `\n\n${"#".repeat(Number(lvl))} ${txt.trim()}\n\n`;
    });
    block = block.replace(/<blockquote\b[^>]*>([\s\S]*?)<\/blockquote>/gi, (_, inner) => {
      const qLines = inner
        .trim()
        .split("\n")
        .map((l: string) => `> ${l.trim()}`);
      return `\n\n${qLines.join("\n")}\n\n`;
    });
    block = block.replace(/<pre\b[^>]*><code(?:\s+class=["']language-([^"']+)["'])?[^>]*>([\s\S]*?)<\/code><\/pre>/gi, (_, lang, code) => {
      return `\n\`\`\`${lang || ""}\n${decodeEntities(code).trimEnd()}\n\`\`\`\n`;
    });
    block = block.replace(/<code\b[^>]*>([\s\S]*?)<\/code>/gi, (_, code) => `\`${decodeEntities(code)}\``);
    block = block.replace(/<(?:strong|b)\b[^>]*>([\s\S]*?)<\/(?:strong|b)>/gi, "**$1**");
    block = block.replace(/<(?:em|i)\b[^>]*>([\s\S]*?)<\/(?:em|i)>/gi, "*$1*");
    block = block.replace(/<a\b[^>]*href=["'](https?:\/\/[^"']+)["'][^>]*>([\s\S]*?)<\/a>/gi, "[$2]($1)");

    block = convertHtmlListsToMarkdown(block);
    block = block.replace(/<p\b[^>]*>([\s\S]*?)<\/p>/gi, "\n\n$1\n\n");

    // Clean up any stray or malformed list tags that escaped conversion
    block = block.replace(/<\/?(?:ul|ol|li)\b[^>]*>/gi, "\n");

    // Strip any remaining unknown HTML tags in prose (requires <[a-zA-Z] so math like x < 5 stays untouched)
    block = block.replace(/<\/?[a-zA-Z][a-zA-Z0-9-]*(?:\s+[^<>]*)?\/?>/g, "");
    block = decodeEntities(block);

    normalizedLines.push(block);
    proseBuffer = [];
  };

  for (const line of lines) {
    const trimmed = line.trim();
    const isTableRow = trimmed.startsWith("|") && trimmed.includes("|", 1);

    if (isTableRow) {
      flushProseBuffer();
      // Inside table rows, preserve safe inline/list tags (<ul/ol/li/br/strong/b/em/i/code>)
      // for the safe table-cell JSX parser, and strip everything else.
      const safeTableRow = line.replace(
        /<(\/?)([a-zA-Z][a-zA-Z0-9-]*)(?:\s+[^<>]*)?\/?>/g,
        (full, slash: string, tagName: string) => {
          const lower = tagName.toLowerCase();
          if (["ul", "ol", "li", "br", "strong", "b", "em", "i", "code", "p"].includes(lower)) {
            if (lower === "br") return "<br/>";
            return `<${slash}${lower}>`;
          }
          return "";
        }
      );
      normalizedLines.push(safeTableRow);
    } else {
      proseBuffer.push(line);
    }
  }
  flushProseBuffer();

  return normalizedLines.join("\n").replace(/\n{3,}/g, "\n\n");
}

/**
 * Preprocess raw LLM output while leaving fenced code blocks and inline code untouched.
 */
function preprocessMarkdown(text: string): string {
  if (!text) return "";

  // Match fenced code blocks (including unclosed trailing fences during streaming) and inline code
  const codeSplitter = /(```[\s\S]*?(?:```|$)|~~~[\s\S]*?(?:~~~|$)|`[^`\n]+`)/g;
  const parts = text.split(codeSplitter);

  return parts
    .map((part, idx) => (idx % 2 === 1 ? part : normalizeProseChunk(part)))
    .join("");
}

/**
 * Recursively extract plain text from React children (for copying highlighted code blocks).
 */
function extractText(node: React.ReactNode): string {
  if (node == null || typeof node === "boolean") return "";
  if (typeof node === "string" || typeof node === "number") return String(node);
  if (Array.isArray(node)) return node.map(extractText).join("");
  if (React.isValidElement(node)) {
    return extractText((node.props as { children?: React.ReactNode }).children);
  }
  return "";
}

/**
 * Custom CodeBlock container rendered for <pre> elements.
 */
function CodeBlockPre({
  children,
}: React.DetailedHTMLProps<React.HTMLAttributes<HTMLPreElement>, HTMLPreElement>) {
  const [copied, setCopied] = useState(false);

  // Extract language class and raw text from inner <code> element
  let language = "code";
  if (React.isValidElement(children)) {
    const codeClass = (children.props as { className?: string }).className || "";
    const match = /language-([a-zA-Z0-9_+-]+)/.exec(codeClass);
    if (match) {
      language = match[1];
    }
  }
  const rawCode = extractText(children).replace(/\n$/, "");

  const handleCopy = async () => {
    try {
      await navigator.clipboard.writeText(rawCode);
      setCopied(true);
      setTimeout(() => setCopied(false), 1600);
    } catch {
      // Clipboard fallback ignored
    }
  };

  return (
    <div className="my-4 rounded-xl border border-black/[0.09] dark:border-white/[0.1] bg-[#161614] text-[#EFEFEC] overflow-hidden max-w-full">
      <div className="flex items-center justify-between px-4 py-2 border-b border-white/[0.08] bg-white/[0.03] text-xs select-none">
        <span className="font-mono text-[11px] font-medium tracking-wide uppercase text-white/55">
          {language}
        </span>
        <button
          type="button"
          onClick={handleCopy}
          className="flex items-center gap-1.5 px-2 py-0.5 rounded-md text-[11px] text-white/70 hover:text-white hover:bg-white/[0.08] transition cursor-pointer"
          title="Copy code"
        >
          {copied ? (
            <>
              <Check className="w-3.5 h-3.5 text-emerald-400" />
              <span className="text-emerald-400 font-medium">Copied</span>
            </>
          ) : (
            <>
              <Copy className="w-3.5 h-3.5" />
              <span>Copy</span>
            </>
          )}
        </button>
      </div>
      <div className="p-4 overflow-x-auto text-[13px] leading-[1.6] font-mono">
        <pre className="m-0 p-0 bg-transparent border-0 font-mono whitespace-pre">
          {children}
        </pre>
      </div>
    </div>
  );
}

/**
 * Safely parse allowlisted inline/list HTML tags inside Markdown table cells into pure React elements.
 * Never uses dangerouslySetInnerHTML.
 */
function parseSafeCellHtml(
  htmlStr: string,
  renderTextLeaf: (text: string, keyPrefix: string) => React.ReactNode,
  keyPrefix = "cell"
): React.ReactNode[] {
  const tokens = htmlStr
    .split(/(<\/?(?:ul|ol|li|br|strong|b|em|i|code|p)\b\s*\/?>)/gi)
    .filter((t) => t.length > 0);

  type Frame = { tag: string; children: React.ReactNode[] };
  const root: Frame = { tag: "root", children: [] };
  const stack: Frame[] = [root];
  let nodeCounter = 0;

  const wrapElement = (tag: string, children: React.ReactNode[], key: string): React.ReactNode => {
    switch (tag) {
      case "ul":
        return (
          <ul key={key} className="list-disc pl-4 my-1 space-y-1">
            {children}
          </ul>
        );
      case "ol":
        return (
          <ol key={key} className="list-decimal pl-4 my-1 space-y-1">
            {children}
          </ol>
        );
      case "li":
        return (
          <li key={key} className="leading-snug">
            {children}
          </li>
        );
      case "strong":
      case "b":
        return (
          <strong key={key} className="font-semibold">
            {children}
          </strong>
        );
      case "em":
      case "i":
        return (
          <em key={key} className="italic">
            {children}
          </em>
        );
      case "code":
        return (
          <code
            key={key}
            className="font-mono text-[0.86em] bg-black/[0.06] dark:bg-white/[0.09] px-1 py-0.5 rounded"
          >
            {children}
          </code>
        );
      case "p":
        return (
          <span key={key} className="block mb-1 last:mb-0">
            {children}
          </span>
        );
      default:
        return <React.Fragment key={key}>{children}</React.Fragment>;
    }
  };

  for (const token of tokens) {
    const tagMatch = /^<(\/?)([a-zA-Z]+)\s*\/?>$/.exec(token);
    if (!tagMatch) {
      const top = stack[stack.length - 1];
      top.children.push(renderTextLeaf(decodeEntities(token), `${keyPrefix}-${nodeCounter++}`));
      continue;
    }

    const isClose = tagMatch[1] === "/";
    const tag = tagMatch[2].toLowerCase();

    if (tag === "br") {
      stack[stack.length - 1].children.push(<br key={`${keyPrefix}-br-${nodeCounter++}`} />);
      continue;
    }

    if (!isClose) {
      stack.push({ tag, children: [] });
    } else {
      // Pop matching open frame safely
      const matchIdx = [...stack].reverse().findIndex((f) => f.tag === tag);
      if (matchIdx !== -1 && stack.length > 1) {
        const targetIdx = stack.length - 1 - matchIdx;
        while (stack.length > targetIdx) {
          const popped = stack.pop()!;
          const el = wrapElement(popped.tag, popped.children, `${keyPrefix}-${popped.tag}-${nodeCounter++}`);
          stack[stack.length - 1].children.push(el);
        }
      }
    }
  }

  // Close any unclosed frames safely
  while (stack.length > 1) {
    const popped = stack.pop()!;
    const el = wrapElement(popped.tag, popped.children, `${keyPrefix}-${popped.tag}-${nodeCounter++}`);
    stack[stack.length - 1].children.push(el);
  }

  return root.children;
}

function createCitationTextRenderer(
  citations: CitationItem[],
  activeCitationIndex: number | null | undefined,
  onCitationClick?: (citation: CitationItem) => void
) {
  const citByIndex = new Map<number, CitationItem>();
  for (const c of citations) {
    citByIndex.set(c.citation_index, c);
  }
  return function renderTextWithCitations(
    textStr: string,
    keyPrefix = "txt"
  ): React.ReactNode {
    CITATION_PATTERN.lastIndex = 0;
    if (!CITATION_PATTERN.test(textStr)) {
      return textStr;
    }

    const elements: React.ReactNode[] = [];
    let lastIndex = 0;
    CITATION_PATTERN.lastIndex = 0;
    let match: RegExpExecArray | null;

    while ((match = CITATION_PATTERN.exec(textStr)) !== null) {
      if (match.index > lastIndex) {
        elements.push(textStr.slice(lastIndex, match.index));
      }

      const citNum = Number(match[1] || match[2]);
      const matchedCit = citByIndex.get(citNum);
      const isActive = activeCitationIndex === citNum;

      elements.push(
        <button
          key={`${keyPrefix}-cit-${match.index}-${citNum}`}
          type="button"
          onClick={() => {
            if (matchedCit && onCitationClick) {
              onCitationClick(matchedCit);
            }
          }}
          className={`citation-pill ${isActive ? "active" : ""}`}
          title={
            matchedCit
              ? `${matchedCit.filename} (Page ${matchedCit.page_number || 1})`
              : `Source ${citNum}`
          }
        >
          {citNum}
        </button>
      );

      lastIndex = CITATION_PATTERN.lastIndex;
    }

    if (lastIndex < textStr.length) {
      elements.push(textStr.slice(lastIndex));
    }

    return <React.Fragment key={keyPrefix}>{elements}</React.Fragment>;
  };
}

export const MarkdownRenderer = React.memo(function MarkdownRenderer({
  content,
  isStreaming = false,
  citations = [],
  onCitationClick,
  activeCitationIndex,
  className = "",
}: MarkdownRendererProps) {
  const processedText = useMemo(
    () => preprocessMarkdown(stabilizeStreamingMarkdown(content, isStreaming)),
    [content, isStreaming]
  );

  const renderTextWithCitations = useMemo(
    () => createCitationTextRenderer(citations, activeCitationIndex, onCitationClick),
    [citations, activeCitationIndex, onCitationClick]
  );

  /**
   * Recursively traverse React children to activate inline citations (and safe table HTML when enabled).
   */
  const transformChildren = useMemo(() => {
    const walk = (
      children: React.ReactNode,
      allowTableHtml = false,
      depth = 0
    ): React.ReactNode => {
      return React.Children.map(children, (child, idx) => {
        if (typeof child === "string") {
          if (allowTableHtml && TABLE_HTML_TAG_PATTERN.test(child)) {
            return parseSafeCellHtml(child, renderTextWithCitations, `d${depth}-i${idx}`);
          }
          return renderTextWithCitations(child, `d${depth}-i${idx}`);
        }

        if (React.isValidElement(child)) {
          // Do not alter code, pre, or interactive link/button subtrees
          if (child.type === "code" || child.type === "pre" || child.type === "button") {
            return child;
          }
          const childProps = child.props as { children?: React.ReactNode };
          if (childProps && childProps.children !== undefined) {
            return React.cloneElement(child, {
              ...childProps,
              children: walk(childProps.children, allowTableHtml, depth + 1),
            } as React.Attributes);
          }
        }

        return child;
      });
    };
    return walk;
  }, [renderTextWithCitations]);

  const markdownComponents = useMemo<React.ComponentProps<typeof ReactMarkdown>["components"]>(
    () => ({
      pre: CodeBlockPre,
      code: ({ className: codeClass, children, ...props }) => (
        <code className={codeClass} {...props}>
          {children}
        </code>
      ),
      table: ({ children, ...props }) => (
        <div className="ragvion-table-wrapper">
          <table {...props}>{children}</table>
        </div>
      ),
      th: ({ children, ...props }) => (
        <th {...props}>{transformChildren(children, true)}</th>
      ),
      td: ({ children, ...props }) => (
        <td {...props}>{transformChildren(children, true)}</td>
      ),
      p: ({ children }) => <p>{transformChildren(children)}</p>,
      li: ({ children }) => <li>{transformChildren(children)}</li>,
      a: ({ href, children, ...props }) => (
        <a
          href={href}
          target="_blank"
          rel="noopener noreferrer"
          className="text-ink font-medium underline underline-offset-2 hover:opacity-75 transition"
          {...props}
        >
          {children}
        </a>
      ),
      h1: ({ children }) => (
        <h1 className="font-sans font-semibold text-[1.4rem] md:text-[1.5rem] tracking-[-0.015em] text-ink mt-6 mb-3 pb-2 border-b border-black/[0.07] dark:border-white/[0.08]">
          {transformChildren(children)}
        </h1>
      ),
      h2: ({ children }) => (
        <h2 className="font-sans font-semibold text-[1.18rem] md:text-[1.25rem] tracking-[-0.01em] text-ink mt-6 mb-2.5">
          {transformChildren(children)}
        </h2>
      ),
      h3: ({ children }) => (
        <h3 className="font-sans font-semibold text-[1.03rem] md:text-[1.08rem] tracking-[-0.008em] text-ink mt-4 mb-2">
          {transformChildren(children)}
        </h3>
      ),
      h4: ({ children }) => (
        <h4 className="font-sans font-semibold text-[0.95rem] text-ink/90 mt-3.5 mb-1.5">
          {transformChildren(children)}
        </h4>
      ),
      blockquote: ({ children }) => (
        <blockquote className="border-l-2 border-black/20 dark:border-white/25 pl-4 py-0.5 my-4 text-ink/80">
          {transformChildren(children)}
        </blockquote>
      ),
      hr: () => (
        <hr className="my-6 border-0 border-t border-black/[0.08] dark:border-white/[0.08]" />
      ),
    }),
    [transformChildren]
  );

  return (
    <div className={`ragvion-prose font-sans ${className}`}>
      <ReactMarkdown
        remarkPlugins={REMARK_PLUGINS}
        rehypePlugins={REHYPE_PLUGINS}
        components={markdownComponents}
      >
        {processedText}
      </ReactMarkdown>
    </div>
  );
});
