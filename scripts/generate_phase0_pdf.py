import os
import subprocess
import sys
import shutil

def build_html():
    return r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>Phase 0: Production RAG Chatbot with Evaluation & Observability (Groq Cloud Architecture)</title>
<style>
  @page {
    size: A4;
    margin: 16mm 14mm 18mm 14mm;
    @bottom-center {
      content: "Production RAG Architectural Blueprint - Phase 0 (Live Cloud Architecture)";
      font-size: 8pt;
      color: #94a3b8;
    }
    @bottom-right {
      content: "Page " counter(page);
      font-size: 8pt;
      font-weight: 600;
      color: #64748b;
    }
  }

  * {
    box-sizing: border-box;
    -webkit-print-color-adjust: exact !important;
    print-color-adjust: exact !important;
  }

  body {
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
    color: #1e293b;
    line-height: 1.5;
    font-size: 9.5pt;
    margin: 0;
    padding: 0;
    background-color: #ffffff;
  }

  /* Headings */
  h1, h2, h3, h4 {
    color: #0f172a;
    font-weight: 700;
    margin-top: 1.2em;
    margin-bottom: 0.4em;
    page-break-after: avoid;
  }

  h1 {
    font-size: 20pt;
    line-height: 1.2;
    border-bottom: 2px solid #0284c7;
    padding-bottom: 6px;
    margin-top: 0;
  }

  h2 {
    font-size: 14pt;
    border-left: 4px solid #0284c7;
    padding-left: 10px;
    margin-top: 1.4em;
    background-color: #f8fafc;
    padding-top: 4px;
    padding-bottom: 4px;
  }

  h3 {
    font-size: 11pt;
    color: #0369a1;
    margin-top: 1.1em;
  }

  h4 {
    font-size: 10pt;
    color: #334155;
    margin-bottom: 4px;
  }

  p {
    margin-top: 0;
    margin-bottom: 0.65em;
    color: #334155;
  }

  ul, ol {
    margin-top: 0;
    margin-bottom: 0.75em;
    padding-left: 20px;
    color: #334155;
  }

  li {
    margin-bottom: 0.3em;
  }

  /* Cover / Title Page Header */
  .cover-card {
    background: linear-gradient(135deg, #0f172a 0%, #1e293b 100%);
    color: #ffffff;
    border-radius: 10px;
    padding: 24px 28px;
    margin-bottom: 20px;
    box-shadow: 0 4px 12px rgba(15, 23, 42, 0.15);
  }

  .cover-card h1 {
    color: #f8fafc;
    border-bottom: 2px solid #38bdf8;
    font-size: 18pt;
    margin-bottom: 6px;
  }

  .cover-card .subtitle {
    color: #38bdf8;
    font-size: 11pt;
    font-weight: 600;
    margin-bottom: 12px;
  }

  .cover-card .metadata-grid {
    display: grid;
    grid-template-columns: repeat(2, 1fr);
    gap: 8px;
    margin-top: 14px;
    font-size: 8.5pt;
    border-top: 1px solid #334155;
    padding-top: 12px;
  }

  .cover-card .metadata-item strong {
    color: #94a3b8;
    display: block;
    text-transform: uppercase;
    font-size: 7pt;
    letter-spacing: 0.5px;
  }

  .cover-card .metadata-item span {
    color: #e2e8f0;
    font-weight: 500;
  }

  /* Callout Boxes */
  .callout {
    border-radius: 6px;
    padding: 10px 14px;
    margin: 12px 0;
    font-size: 9pt;
    break-inside: avoid;
  }

  .callout-info {
    background-color: #f0f9ff;
    border-left: 4px solid #0284c7;
    color: #0c4a6e;
  }

  .callout-success {
    background-color: #f0fdf4;
    border-left: 4px solid #16a34a;
    color: #14532d;
  }

  .callout-warning {
    background-color: #fffbeb;
    border-left: 4px solid #d97706;
    color: #78350f;
  }

  .callout-analogy {
    background-color: #faf5ff;
    border-left: 4px solid #9333ea;
    color: #581c87;
  }

  .callout-title {
    font-weight: 700;
    margin-bottom: 4px;
    display: flex;
    align-items: center;
    gap: 6px;
  }

  /* Tables */
  table {
    width: 100%;
    border-collapse: collapse;
    margin: 12px 0;
    font-size: 8.5pt;
  }

  tr {
    break-inside: avoid;
  }

  th, td {
    padding: 7px 9px;
    border: 1px solid #cbd5e1;
    text-align: left;
    vertical-align: top;
  }

  th {
    background-color: #f1f5f9;
    color: #0f172a;
    font-weight: 700;
  }

  tr:nth-child(even) td {
    background-color: #f8fafc;
  }

  /* Diagrams & SVG */
  .diagram-container {
    background: #ffffff;
    border: 1px solid #e2e8f0;
    border-radius: 8px;
    padding: 10px;
    margin: 14px 0;
    text-align: center;
    break-inside: avoid;
  }

  .diagram-caption {
    font-size: 8pt;
    color: #64748b;
    margin-top: 6px;
    font-style: italic;
  }

  /* Code Blocks */
  pre, code {
    font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, "Liberation Mono", "Courier New", monospace;
  }

  code {
    background-color: #f1f5f9;
    color: #0f172a;
    padding: 1px 4px;
    border-radius: 3px;
    font-size: 8pt;
  }

  pre {
    background-color: #0f172a;
    color: #f8fafc;
    padding: 10px 12px;
    border-radius: 6px;
    font-size: 7.5pt;
    overflow-x: auto;
    line-height: 1.4;
    margin: 10px 0;
    break-inside: avoid;
  }

  /* Component Grid */
  .comp-grid {
    display: grid;
    grid-template-columns: repeat(2, 1fr);
    gap: 10px;
    margin: 10px 0;
  }

  .comp-card {
    background: #f8fafc;
    border: 1px solid #e2e8f0;
    border-radius: 6px;
    padding: 8px 10px;
    break-inside: avoid;
  }

  .comp-card h4 {
    margin: 0 0 3px 0;
    color: #0369a1;
    font-size: 8.5pt;
  }

  .comp-card p {
    margin: 0;
    font-size: 7.5pt;
    line-height: 1.35;
    color: #475569;
  }

  .section-num {
    color: #0284c7;
    margin-right: 6px;
  }
</style>
</head>
<body>

<!-- COVER / TITLE BLOCK -->
<div class="cover-card">
  <h1>PRODUCTION RAG CHATBOT WITH EVALUATION &amp; OBSERVABILITY</h1>
  <div class="subtitle">Phase 0: Complete Architectural Blueprint — Live Cloud Deployable with Groq LPU Engine</div>
  <p style="color: #cbd5e1; font-size: 9pt; margin-bottom: 0;">
    A production-oriented Retrieval-Augmented Generation system architected specifically for <strong>live cloud deployment on free tiers</strong> 
    (Vercel + Render/Koyeb + Qdrant Cloud + Groq API). Deliver a public, interactive URL with sub-second streaming on your portfolio for technical recruiters.
  </p>
  <div class="metadata-grid">
    <div class="metadata-item">
      <strong>Engineering Role</strong>
      <span>Senior AI Engineer, Software Architect &amp; Technical Mentor</span>
    </div>
    <div class="metadata-item">
      <strong>Target Platform &amp; Cost</strong>
      <span>100% Free-Tier Cloud Deployable (Live Link for Resume / Recruiter Demos)</span>
    </div>
    <div class="metadata-item">
      <strong>Generation LLM Engine</strong>
      <span>Groq Cloud LPU (Llama 3.3 70B / Llama 3.1 8B Instant — 300–500 tok/sec)</span>
    </div>
    <div class="metadata-item">
      <strong>Core Stack</strong>
      <span>FastAPI + Qdrant + Groq LPU + LangGraph + RAGAS + Langfuse + Next.js 14</span>
    </div>
  </div>
</div>

<!-- ========================================================================= -->
<!-- SECTION 1: PROJECT OVERVIEW -->
<!-- ========================================================================= -->
<h2><span class="section-num">1.</span> Project Overview &amp; The Paradigm of Production RAG</h2>

<h3>1.1 What Exactly Are We Building?</h3>
<p>
  We are engineering an <strong>enterprise-grade, cloud-deployable, multi-stage Retrieval-Augmented Generation (RAG) platform</strong>. 
  Unlike simple tutorial scripts that blindly feed arbitrary text chunks to an LLM, this platform implements a dual-engine indexing architecture (Sparse lexical BM25 + Dense vector HNSW), Reciprocal Rank Fusion (RRF), Cross-Encoder deep attention reranking, cyclic state-machine query intelligence via LangGraph, deterministic citation grounding, automated quantitative evaluation via RAGAS, and end-to-end OpenTelemetry-compliant observability.
</p>
<p>
  Crucially, by leveraging <strong>Groq's LPU (Language Processing Unit) API</strong>, we decouple large-scale model compute from the backend server. The entire backend container consumes less than <strong>180 MB of RAM</strong>, allowing it to run smoothly on free cloud hosting platforms (like Render or Koyeb) while delivering blistering streaming throughput (300–500 tokens/sec) that recruiters can interact with in real time.
</p>

<div class="callout callout-analogy">
  <div class="callout-title">The Master Mental Model: Open-Book vs. Closed-Book Exams</div>
  <p>
    <strong>Fine-Tuning an LLM</strong> is like training a student for months to memorize an entire medical encyclopedia for a <em>closed-book exam</em>. If a medical guideline changes tomorrow, the student must be re-educated from scratch (costly GPU retraining). Furthermore, when answering, the student cannot point to the exact paragraph or page where they learned a fact, leading to confident fabrications (hallucinations).
  </p>
  <p style="margin-bottom: 0;">
    <strong>Production RAG with Groq</strong> is like giving an elite researcher an <em>open-book exam</em> with an ultra-fast librarian and instant reading comprehension. The researcher (Groq Llama 3.3 70B) doesn't memorize private contracts or technical manuals in advance. When a question arrives, the librarian (Hybrid Retriever + Reranker) locates the exact five relevant paragraphs in 50 milliseconds. The researcher synthesizes the answer at 500 tokens/second, citing the exact page and paragraph numbers. If a document changes, the vector store updates in seconds.
  </p>
</div>

<h3>1.2 Why RAG is Required: Parametric vs. Non-Parametric Memory</h3>
<p>
  Large Language Models store information in their internal weights ($\theta$). This is <strong>parametric memory</strong>. While parametric memory is exceptional at mastering grammar, logical reasoning, code syntax, and abstract concepts, it suffers from three structural flaws:
</p>
<ul>
  <li><strong>Knowledge Cutoffs:</strong> The model cannot know facts that emerged after its training run concluded.</li>
  <li><strong>Private Enterprise Blindness:</strong> Models have zero knowledge of confidential corporate documents, internal APIs, or legal agreements.</li>
  <li><strong>Unbounded Hallucination:</strong> Autoregressive decoders output tokens based on statistical transition probabilities. When uncertain, they generate plausible-sounding falsehoods with zero audit trail.</li>
</ul>
<p>
  RAG decouples <strong>reasoning capability</strong> (the parametric LLM) from <strong>factual knowledge storage</strong> (the non-parametric external database). This guarantees factual accuracy, instant updates, document access isolation (ACLs), and complete source verifiability.
</p>

<h3>1.3 Naive PDF Chatbot vs. Production-Oriented RAG System</h3>

<table>
  <thead>
    <tr>
      <th style="width: 20%;">Dimension</th>
      <th style="width: 40%;">Naive "Toy" PDF Chatbot (Tutorial Level)</th>
      <th style="width: 40%;">Production-Oriented RAG (Our Blueprint)</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><strong>Document Ingestion &amp; Parsing</strong></td>
      <td>Blind text dump using basic <code>pypdf</code>. Ignores tables, header hierarchies, bullet structures, and layout geometry.</td>
      <td>Format-aware structural parsing (PDF, DOCX, MD). Preserves tables as structured Markdown, extracts section hierarchies, page indices, and document metadata.</td>
    </tr>
    <tr>
      <td><strong>Text Cleaning</strong></td>
      <td>None. Raw extracted text is dumped directly into the chunker with broken ligatures, hyphenated words across lines, and unescaped control chars.</td>
      <td>Unicode NFKC normalization, whitespace coalescing, de-hyphenation across line breaks, stripping of printer control codes and orphan headers.</td>
    </tr>
    <tr>
      <td><strong>Chunking Strategy</strong></td>
      <td>Hardcoded mechanical slicing (e.g., fixed 500 characters, 50 character overlap). Slices sentences and code blocks mid-thought.</td>
      <td>Multi-strategy engine: Recursive syntactic chunking, Semantic distance boundary chunking, and Agentic boundary detection with metadata inheritance.</td>
    </tr>
    <tr>
      <td><strong>Retrieval Architecture</strong></td>
      <td>Single vector search (Dense cosine similarity only). Completely blind to exact keywords, error codes, and unique identifiers.</td>
      <td><strong>Hybrid Retrieval:</strong> Sparse BM25 (lexical exact-match) + Dense HNSW (semantic vector) merged via <strong>Reciprocal Rank Fusion (RRF)</strong>.</td>
    </tr>
    <tr>
      <td><strong>Relevance Filtering</strong></td>
      <td>Top-K chunks are blindly stuffed into LLM context, regardless of whether their similarity score is 0.85 or 0.15.</td>
      <td><strong>Cross-Encoder Reranker</strong> computes all-to-all deep cross-attention, followed by a strict relevance cutoff threshold to eliminate irrelevant context.</td>
    </tr>
    <tr>
      <td><strong>Query Handling</strong></td>
      <td>Raw user query sent directly to search. Fails on ambiguous, multi-turn, or conversational prompts.</td>
      <td><strong>Query Intelligence:</strong> Conversational coreference resolution, HyDE (Hypothetical Document Embeddings), and sub-query decomposition.</td>
    </tr>
    <tr>
      <td><strong>Generation &amp; Streaming</strong></td>
      <td>Synchronous blocking call. The user stares at a blank screen for 6 to 10 seconds before the full text appears.</td>
      <td>True asynchronous <strong>Server-Sent Events (SSE)</strong> streaming powered by <strong>Groq LPU</strong>. TTFT (Time to First Token) under 250ms with 300–500 tokens/sec.</td>
    </tr>
    <tr>
      <td><strong>Source Citations</strong></td>
      <td>None, or vague mentions like "Source: document.pdf".</td>
      <td>Deterministic citation mappings linking statements directly to source document IDs, section titles, page numbers, and exact text spans.</td>
    </tr>
    <tr>
      <td><strong>Safety &amp; Guardrails</strong></td>
      <td>Zero protection against prompt injection, jailbreaks, or out-of-domain queries.</td>
      <td>Inbound prompt injection screening, retrieval score relevance gates, and outbound contextual hallucination detection.</td>
    </tr>
    <tr>
      <td><strong>Evaluation</strong></td>
      <td>"Vibe checking" (subjective human reading of 2 or 3 test questions).</td>
      <td>Automated quantitative evaluation via <strong>RAGAS</strong> (Faithfulness, Answer Relevancy, Context Precision, Context Recall).</td>
    </tr>
    <tr>
      <td><strong>Observability</strong></td>
      <td>Terminal <code>print()</code> statements that vanish on restart.</td>
      <td>OpenTelemetry-compatible trace trees (Langfuse / SQLite) capturing latency percentiles ($P_{50}, P_{95}, P_{99}$), span durations, and token usage.</td>
    </tr>
  </tbody>
</table>

<!-- ========================================================================= -->
<!-- SECTION 2: COMPLETE SYSTEM ARCHITECTURE -->
<!-- ========================================================================= -->
<h2><span class="section-num">2.</span> Complete System Architecture &amp; The 22 Components</h2>

<p>
  Below is the comprehensive architectural schematic illustrating how data flows through ingestion, indexing, retrieval, synthesis, evaluation, and observability in a cloud-deployable setup.
</p>

<!-- SVG ARCHITECTURE TOPOLOGY DIAGRAM -->
<div class="diagram-container">
  <svg viewBox="0 0 850 480" width="100%" height="480" xmlns="http://www.w3.org/2000/svg">
    <defs>
      <linearGradient id="gradIngest" x1="0%" y1="0%" x2="100%" y2="100%">
        <stop offset="0%" stop-color="#0284c7" />
        <stop offset="100%" stop-color="#0369a1" />
      </linearGradient>
      <linearGradient id="gradStore" x1="0%" y1="0%" x2="100%" y2="100%">
        <stop offset="0%" stop-color="#4f46e5" />
        <stop offset="100%" stop-color="#3730a3" />
      </linearGradient>
      <linearGradient id="gradQuery" x1="0%" y1="0%" x2="100%" y2="100%">
        <stop offset="0%" stop-color="#059669" />
        <stop offset="100%" stop-color="#047857" />
      </linearGradient>
      <linearGradient id="gradGroq" x1="0%" y1="0%" x2="100%" y2="100%">
        <stop offset="0%" stop-color="#f97316" />
        <stop offset="100%" stop-color="#c2410c" />
      </linearGradient>
      <linearGradient id="gradObs" x1="0%" y1="0%" x2="100%" y2="100%">
        <stop offset="0%" stop-color="#475569" />
        <stop offset="100%" stop-color="#334155" />
      </linearGradient>
    </defs>

    <rect width="850" height="480" rx="8" fill="#f8fafc" stroke="#e2e8f0" stroke-width="1.5"/>

    <!-- Layer 1: Ingestion Tier -->
    <rect x="25" y="20" width="800" height="85" rx="6" fill="#ffffff" stroke="#cbd5e1" stroke-width="1"/>
    <text x="35" y="38" font-family="sans-serif" font-size="10" font-weight="bold" fill="#0284c7">TIER 1: DOCUMENT INGESTION &amp; INDEXING PIPELINE</text>
    
    <rect x="40" y="48" width="100" height="42" rx="4" fill="url(#gradIngest)" />
    <text x="90" y="66" font-family="sans-serif" font-size="8.5" font-weight="bold" fill="#ffffff" text-anchor="middle">1. Raw Upload</text>
    <text x="90" y="78" font-family="sans-serif" font-size="7.5" fill="#e0f2fe" text-anchor="middle">PDF, DOCX, MD</text>

    <line x1="140" y1="69" x2="160" y2="69" stroke="#94a3b8" stroke-width="1.5" />

    <rect x="160" y="48" width="115" height="42" rx="4" fill="#ffffff" stroke="#0284c7" stroke-width="1.2" />
    <text x="217" y="66" font-family="sans-serif" font-size="8" font-weight="bold" fill="#0369a1" text-anchor="middle">2 &amp; 3. Parse &amp; Clean</text>
    <text x="217" y="78" font-family="sans-serif" font-size="7" fill="#64748b" text-anchor="middle">NFKC, Layout, De-noise</text>

    <line x1="275" y1="69" x2="295" y2="69" stroke="#94a3b8" stroke-width="1.5" />

    <rect x="295" y="48" width="115" height="42" rx="4" fill="#ffffff" stroke="#0284c7" stroke-width="1.2" />
    <text x="352" y="66" font-family="sans-serif" font-size="8" font-weight="bold" fill="#0369a1" text-anchor="middle">4. Chunking Engine</text>
    <text x="352" y="78" font-family="sans-serif" font-size="7" fill="#64748b" text-anchor="middle">Recursive / Semantic</text>

    <line x1="410" y1="69" x2="435" y2="69" stroke="#94a3b8" stroke-width="1.5" />

    <rect x="435" y="32" width="125" height="32" rx="4" fill="#ffffff" stroke="#4f46e5" stroke-width="1.2" />
    <text x="497" y="48" font-family="sans-serif" font-size="7.5" font-weight="bold" fill="#4338ca" text-anchor="middle">5. BGE Embeddings</text>
    <text x="497" y="58" font-family="sans-serif" font-size="6.5" fill="#64748b" text-anchor="middle">BAAI/bge-small (FastEmbed)</text>

    <rect x="435" y="70" width="125" height="32" rx="4" fill="#ffffff" stroke="#4f46e5" stroke-width="1.2" />
    <text x="497" y="86" font-family="sans-serif" font-size="7.5" font-weight="bold" fill="#4338ca" text-anchor="middle">7. BM25 Tokenizer</text>
    <text x="497" y="96" font-family="sans-serif" font-size="6.5" fill="#64748b" text-anchor="middle">Inverted Term Index</text>

    <line x1="560" y1="48" x2="590" y2="48" stroke="#94a3b8" stroke-width="1.5" />
    <line x1="560" y1="86" x2="590" y2="86" stroke="#94a3b8" stroke-width="1.5" />

    <rect x="590" y="32" width="110" height="32" rx="4" fill="url(#gradStore)" />
    <text x="645" y="48" font-family="sans-serif" font-size="8" font-weight="bold" fill="#ffffff" text-anchor="middle">6. Qdrant Cloud</text>
    <text x="645" y="58" font-family="sans-serif" font-size="6.5" fill="#c7d2fe" text-anchor="middle">Managed Free Cluster</text>

    <rect x="590" y="70" width="110" height="32" rx="4" fill="url(#gradStore)" />
    <text x="645" y="86" font-family="sans-serif" font-size="8" font-weight="bold" fill="#ffffff" text-anchor="middle">7. Rank-BM25</text>
    <text x="645" y="96" font-family="sans-serif" font-size="6.5" fill="#c7d2fe" text-anchor="middle">Sparse Lexical Store</text>

    <rect x="715" y="48" width="95" height="42" rx="4" fill="#ffffff" stroke="#334155" stroke-width="1" />
    <text x="762" y="66" font-family="sans-serif" font-size="7.5" font-weight="bold" fill="#1e293b" text-anchor="middle">SQLite Storage</text>
    <text x="762" y="78" font-family="sans-serif" font-size="6.5" fill="#64748b" text-anchor="middle">Docs, Hashes, Metadata</text>

    <!-- Layer 2: Runtime Query & Retrieval Tier -->
    <rect x="25" y="125" width="800" height="185" rx="6" fill="#ffffff" stroke="#cbd5e1" stroke-width="1"/>
    <text x="35" y="143" font-family="sans-serif" font-size="10" font-weight="bold" fill="#059669">TIER 2: RUNTIME QUERY, HYBRID RETRIEVAL &amp; RERANKING</text>

    <rect x="40" y="160" width="110" height="45" rx="4" fill="url(#gradQuery)" />
    <text x="95" y="180" font-family="sans-serif" font-size="8.5" font-weight="bold" fill="#ffffff" text-anchor="middle">User Query</text>
    <text x="95" y="193" font-family="sans-serif" font-size="7" fill="#d1fae5" text-anchor="middle">+ Conv. Session ID</text>

    <line x1="150" y1="182" x2="175" y2="182" stroke="#94a3b8" stroke-width="1.5" />

    <rect x="175" y="160" width="125" height="45" rx="4" fill="#ffffff" stroke="#dc2626" stroke-width="1.2" />
    <text x="237" y="178" font-family="sans-serif" font-size="8" font-weight="bold" fill="#b91c1c" text-anchor="middle">18. Inbound Guardrail</text>
    <text x="237" y="191" font-family="sans-serif" font-size="7" fill="#64748b" text-anchor="middle">Injection &amp; Jailbreak Gate</text>

    <line x1="300" y1="182" x2="325" y2="182" stroke="#94a3b8" stroke-width="1.5" />

    <rect x="325" y="160" width="130" height="45" rx="4" fill="#ffffff" stroke="#059669" stroke-width="1.2" />
    <text x="390" y="178" font-family="sans-serif" font-size="8" font-weight="bold" fill="#065f46" text-anchor="middle">12 &amp; 14. Query Intel</text>
    <text x="390" y="191" font-family="sans-serif" font-size="7" fill="#64748b" text-anchor="middle">Memory + HyDE / MultiQ</text>

    <line x1="455" y1="182" x2="480" y2="182" stroke="#94a3b8" stroke-width="1.5" />

    <rect x="480" y="152" width="135" height="30" rx="4" fill="#ffffff" stroke="#4f46e5" stroke-width="1.2" />
    <text x="547" y="167" font-family="sans-serif" font-size="7.5" font-weight="bold" fill="#3730a3" text-anchor="middle">8. Dense Search (Qdrant)</text>
    <text x="547" y="176" font-family="sans-serif" font-size="6.5" fill="#64748b" text-anchor="middle">Cosine Sim Top-25 Chunks</text>

    <rect x="480" y="190" width="135" height="30" rx="4" fill="#ffffff" stroke="#4f46e5" stroke-width="1.2" />
    <text x="547" y="205" font-family="sans-serif" font-size="7.5" font-weight="bold" fill="#3730a3" text-anchor="middle">7. Sparse Search (BM25)</text>
    <text x="547" y="214" font-family="sans-serif" font-size="6.5" fill="#64748b" text-anchor="middle">Lexical Exact Top-25 Chunks</text>

    <line x1="615" y1="167" x2="640" y2="182" stroke="#94a3b8" stroke-width="1.5" />
    <line x1="615" y1="205" x2="640" y2="182" stroke="#94a3b8" stroke-width="1.5" />

    <rect x="640" y="160" width="165" height="45" rx="4" fill="#ffffff" stroke="#059669" stroke-width="1.2" />
    <text x="722" y="178" font-family="sans-serif" font-size="8" font-weight="bold" fill="#065f46" text-anchor="middle">10. Reciprocal Rank Fusion</text>
    <text x="722" y="191" font-family="sans-serif" font-size="7" fill="#64748b" text-anchor="middle">Merged Rank-Invariant Top-30</text>

    <line x1="722" y1="205" x2="722" y2="235" stroke="#94a3b8" stroke-width="1.5" />

    <rect x="625" y="235" width="195" height="55" rx="4" fill="#f8fafc" stroke="#d97706" stroke-width="1.4" />
    <text x="722" y="254" font-family="sans-serif" font-size="8.5" font-weight="bold" fill="#b45309" text-anchor="middle">11. Cross-Encoder Reranker</text>
    <text x="722" y="267" font-family="sans-serif" font-size="7.5" fill="#475569" text-anchor="middle">BAAI/bge-reranker-base</text>
    <text x="722" y="279" font-family="sans-serif" font-size="7" font-weight="bold" fill="#b91c1c" text-anchor="middle">Relevance Gate: Score &gt; 0.35</text>

    <line x1="625" y1="262" x2="520" y2="262" stroke="#94a3b8" stroke-width="1.5" />

    <rect x="360" y="240" width="160" height="45" rx="4" fill="#ffffff" stroke="#0284c7" stroke-width="1.2" />
    <text x="440" y="259" font-family="sans-serif" font-size="8" font-weight="bold" fill="#0369a1" text-anchor="middle">13. Context Compactor</text>
    <text x="440" y="272" font-family="sans-serif" font-size="7" fill="#64748b" text-anchor="middle">Window Budget &amp; De-duplication</text>

    <!-- Layer 3: Generation & Observability -->
    <rect x="25" y="325" width="800" height="140" rx="6" fill="#ffffff" stroke="#cbd5e1" stroke-width="1"/>
    <text x="35" y="343" font-family="sans-serif" font-size="10" font-weight="bold" fill="#ea580c">TIER 3: GROQ CLOUD LPU GENERATION &amp; OBSERVABILITY</text>

    <line x1="360" y1="262" x2="160" y2="262" stroke="#94a3b8" stroke-width="1.5" />
    <line x1="160" y1="262" x2="160" y2="355" stroke="#94a3b8" stroke-width="1.5" />

    <rect x="70" y="355" width="180" height="50" rx="4" fill="url(#gradGroq)" />
    <text x="160" y="377" font-family="sans-serif" font-size="9" font-weight="bold" fill="#ffffff" text-anchor="middle">15. Groq LPU API</text>
    <text x="160" y="391" font-family="sans-serif" font-size="7.5" fill="#ffedd5" text-anchor="middle">Llama 3.3 70B (500 tok/sec)</text>

    <line x1="250" y1="380" x2="285" y2="380" stroke="#94a3b8" stroke-width="1.5" />

    <rect x="285" y="355" width="145" height="50" rx="4" fill="#ffffff" stroke="#0284c7" stroke-width="1.2" />
    <text x="357" y="375" font-family="sans-serif" font-size="8" font-weight="bold" fill="#0369a1" text-anchor="middle">16 &amp; 17. SSE &amp; Citations</text>
    <text x="357" y="388" font-family="sans-serif" font-size="7" fill="#64748b" text-anchor="middle">Token Stream &amp; Source Offset</text>

    <line x1="430" y1="380" x2="465" y2="380" stroke="#94a3b8" stroke-width="1.5" />

    <rect x="465" y="355" width="120" height="50" rx="4" fill="#0f172a" />
    <text x="525" y="377" font-family="sans-serif" font-size="8.5" font-weight="bold" fill="#38bdf8" text-anchor="middle">22. Next.js 14 UI</text>
    <text x="525" y="391" font-family="sans-serif" font-size="7" fill="#94a3b8" text-anchor="middle">Vercel Edge Hosted</text>

    <rect x="615" y="348" width="195" height="102" rx="4" fill="url(#gradObs)" />
    <text x="712" y="368" font-family="sans-serif" font-size="8.5" font-weight="bold" fill="#ffffff" text-anchor="middle">19, 20 &amp; 21. EVAL &amp; OBSERVE</text>
    <text x="712" y="383" font-family="sans-serif" font-size="7.5" fill="#cbd5e1" text-anchor="middle">• OpenTelemetry Spans &amp; Traces</text>
    <text x="712" y="397" font-family="sans-serif" font-size="7.5" fill="#cbd5e1" text-anchor="middle">• P50, P95, P99 Latency Profiling</text>
    <text x="712" y="411" font-family="sans-serif" font-size="7.5" fill="#cbd5e1" text-anchor="middle">• Token Counting &amp; Cost Audits</text>
    <text x="712" y="425" font-family="sans-serif" font-size="7.5" fill="#38bdf8" text-anchor="middle">• RAGAS Quantitative Triad</text>
  </svg>
  <div class="diagram-caption">Figure 2.1: End-to-End Production RAG System Architecture with Groq Cloud LPU Inference.</div>
</div>

<h3>2.2 The 22 Core Architecture Components Explained</h3>

<div class="comp-grid">
  <div class="comp-card">
    <h4>1. Document Ingestion</h4>
    <p>Validates file integrity, inspects MIME magic bytes, generates SHA-256 cryptographic hashes to block duplicate uploads, and manages temporary local staging.</p>
  </div>
  <div class="comp-card">
    <h4>2. Parsing &amp; Structural Extraction</h4>
    <p>Translates complex PDF layouts, Word documents, and Markdown into unified Document representations while preserving tables and heading hierarchies.</p>
  </div>
  <div class="comp-card">
    <h4>3. Cleaning &amp; Normalization</h4>
    <p>Standardizes raw text to Unicode NFKC, cleans up hyphenated line breaks, eliminates runaway whitespace, and strips printer control codes.</p>
  </div>
  <div class="comp-card">
    <h4>4. Chunking Strategies</h4>
    <p>Segments documents into digestible semantic units. Implements Fixed-Size, Recursive Syntactic, Semantic Distance, and Agentic boundaries.</p>
  </div>
  <div class="comp-card">
    <h4>5. Embedding Generation</h4>
    <p>Projects text into 384/768-d vector space using <code>bge-small-en-v1.5</code> via ONNX runtime on CPU (~90 MB RAM footprint, ideal for free containers).</p>
  </div>
  <div class="comp-card">
    <h4>6. Vector Database (Qdrant)</h4>
    <p>Stores dense vectors and executes Approximate Nearest Neighbor (ANN) search via HNSW graphs. Connects to Qdrant Cloud Free Tier or local container.</p>
  </div>
  <div class="comp-card">
    <h4>7. BM25 Keyword Retrieval</h4>
    <p>Maintains an inverted index for exact keyword matching (SKUs, error codes, technical jargon) using the BM25 Okapi probabilistic relevance model.</p>
  </div>
  <div class="comp-card">
    <h4>8. Dense Semantic Retrieval</h4>
    <p>Identifies conceptually similar passages via cosine similarity, capturing synonyms and broad concepts even when keywords differ completely.</p>
  </div>
  <div class="comp-card">
    <h4>9. Hybrid Retrieval Coordinator</h4>
    <p>Executes concurrent Sparse (BM25) and Dense (Qdrant) queries, collecting the top-25 candidate passages from both search spaces.</p>
  </div>
  <div class="comp-card">
    <h4>10. Reciprocal Rank Fusion (RRF)</h4>
    <p>Merges different scoring scales (unbounded BM25 scores vs [0,1] cosine scores) using reciprocal rank positions, creating a balanced top-30 candidate list.</p>
  </div>
  <div class="comp-card">
    <h4>11. Cross-Encoder Reranking</h4>
    <p>Applies full token-to-token cross-attention using <code>bge-reranker-base</code> to compute joint relevance scores, filtering out false positives.</p>
  </div>
  <div class="comp-card">
    <h4>12. Query Transformation Layer</h4>
    <p>Rewrites, expands, or decomposes prompts before search using HyDE (hypothetical answers), multi-query generation, and step-back abstraction.</p>
  </div>
  <div class="comp-card">
    <h4>13. Context Window Compaction</h4>
    <p>Deduplicates overlapping chunk spans, enforces strict token limits, and positions the most relevant passages at the top and bottom to avoid context loss.</p>
  </div>
  <div class="comp-card">
    <h4>14. Conversational Memory</h4>
    <p>Tracks multi-turn dialogues and uses LLM coreference resolution to rewrite pronouns ("How does it compare?") into self-contained search queries.</p>
  </div>
  <div class="comp-card">
    <h4>15. Cloud LLM Generation (Groq LPU)</h4>
    <p>Generates grounded answers at 300–500 tokens/sec via Groq's free API (Llama 3.3 70B / Llama 3.1 8B). Consumes 0 MB RAM on the backend server.</p>
  </div>
  <div class="comp-card">
    <h4>16. Server-Sent Events (SSE) Streaming</h4>
    <p>Pushes generated tokens to the frontend in real time over standard HTTP, delivering instantaneous Time to First Token (TTFT &lt; 250ms).</p>
  </div>
  <div class="comp-card">
    <h4>17. Citation &amp; Source Grounding</h4>
    <p>Maps every factual claim back to its source document ID, section title, and page number, providing clickable references in the UI.</p>
  </div>
  <div class="comp-card">
    <h4>18. Inbound &amp; Outbound Guardrails</h4>
    <p>Blocks adversarial prompt injections, enforces minimum relevance thresholds on retrieved chunks, and screens outputs for potential hallucinations.</p>
  </div>
  <div class="comp-card">
    <h4>19. RAGAS Evaluation Pipeline</h4>
    <p>Measures the RAG Triad (Faithfulness, Answer Relevancy, Context Precision, Context Recall) across automated test datasets using Groq.</p>
  </div>
  <div class="comp-card">
    <h4>20. Distributed Observability</h4>
    <p>Instruments every pipeline step with OpenTelemetry traces, recording step-by-step inputs, outputs, and execution times for transparent debugging.</p>
  </div>
  <div class="comp-card">
    <h4>21. Cost &amp; Latency Monitoring</h4>
    <p>Tracks token counts across prompts and completions, calculates theoretical cloud API costs, and visualizes P50, P95, and P99 latency percentiles.</p>
  </div>
  <div class="comp-card">
    <h4>22. Frontend &amp; Backend Contract</h4>
    <p>Decoupled Next.js 14 frontend (Vercel) and FastAPI backend (Render/Koyeb) communicating via typed REST APIs and streaming SSE channels.</p>
  </div>
</div>

<!-- ========================================================================= -->
<!-- SECTION 3: DEEP TECHNOLOGY EVALUATION -->
<!-- ========================================================================= -->
<h2><span class="section-num">3.</span> Technology Evaluation &amp; Architectural Trade-offs</h2>

<p>
  Every technology in our stack was selected based on measurable engineering trade-offs, resource constraints, and license terms:
</p>

<!-- 1. FastAPI vs Flask -->
<h3>3.1 Web Framework: FastAPI vs. Flask</h3>
<ul>
  <li><strong>Recommendation:</strong> <strong>FastAPI</strong>. Native async support for Server-Sent Events (SSE), built-in Pydantic data validation, and automatic OpenAPI documentation. Base RAM footprint: ~30 MB.</li>
</ul>

<!-- 2. Qdrant vs ChromaDB vs FAISS -->
<h3>3.2 Vector Database: Qdrant vs. ChromaDB vs. FAISS</h3>
<ul>
  <li><strong>Recommendation:</strong> <strong>Qdrant</strong>. Offers a generous permanent Free Tier on Qdrant Cloud (1 GB storage, fully managed, zero credit card required), as well as local Docker/embedded support. Eliminates database memory load on the free hosting container.</li>
</ul>

<!-- 3. BM25 vs Dense Retrieval -->
<h3>3.3 Information Retrieval: BM25 vs. Dense Vector Search</h3>
<ul>
  <li><strong>Recommendation:</strong> <strong>Hybrid Dual-Retrieval (BM25 + Dense)</strong> fused via Reciprocal Rank Fusion (RRF). Combines exact lexical precision (for technical codes and SKUs) with semantic recall.</li>
</ul>

<!-- 4. Embeddings: BGE vs Sentence-Transformers -->
<h3>3.4 Embeddings: BAAI/bge-small-en-v1.5 (FastEmbed ONNX)</h3>
<ul>
  <li><strong>Recommendation:</strong> <strong>BAAI/bge-small-en-v1.5</strong> via <code>fastembed</code>. Weighs only ~130 MB and runs in ~90 MB RAM on CPU. Fits effortlessly into free 512 MB cloud hosting tiers.</li>
</ul>

<!-- 5. Cross-Encoder vs Bi-Encoder -->
<h3>3.5 Precision Reranking: Cross-Encoder (bge-reranker-base)</h3>
<ul>
  <li><strong>Recommendation:</strong> <strong>BAAI/bge-reranker-base</strong>. Reranks top-30 candidates via deep cross-attention, eliminating false positives before context packing.</li>
</ul>

<!-- 6. Groq LPU vs Local Ollama -->
<h3>3.6 Generative LLM: Groq LPU API vs. Local Ollama</h3>
<ul>
  <li><strong>The Core Trade-off:</strong> Ollama requires 4–16 GB of local RAM/VRAM, making free cloud deployment impossible (free cloud tiers provide only 512 MB RAM). Groq runs on custom Language Processing Units (LPUs) with an OpenAI-compatible API, delivering <strong>300–500 tokens/second</strong> with <strong>0 MB backend server RAM usage</strong> and a permanent free tier with no credit card required.</li>
  <li><strong>Recommendation:</strong> <strong>Groq API</strong> as primary generation engine (with <code>llama-3.3-70b-versatile</code> for high-complexity queries and <code>llama-3.1-8b-instant</code> for rapid search tasks).</li>
</ul>

<!-- 7. LangGraph vs Basic Scripts -->
<h3>3.7 Workflow Orchestration: LangGraph vs. Basic Python Scripts</h3>
<ul>
  <li><strong>Recommendation:</strong> <strong>LangGraph</strong>. Clear state machine design with minimal overhead (&lt; 10 MB RAM), handling cycles, query rewriting, and conditional fallbacks cleanly.</li>
</ul>

<!-- 8. RAGAS vs DeepEval -->
<h3>3.8 Quantitative Evaluation: RAGAS Framework</h3>
<ul>
  <li><strong>Recommendation:</strong> <strong>RAGAS</strong>. Industry standard for evaluating Faithfulness, Answer Relevancy, Context Precision, and Context Recall.</li>
</ul>

<!-- 9. Langfuse vs LangSmith -->
<h3>3.9 Observability: Langfuse (Self-Hosted / SQLite Reporter)</h3>
<ul>
  <li><strong>Recommendation:</strong> <strong>Langfuse (Open-Source / SQLite Trace Reporter)</strong>. OpenTelemetry traces, span timing, and token monitoring at zero cost.</li>
</ul>

<!-- 10. SSE vs WebSockets -->
<h3>3.10 Real-Time Transport: Server-Sent Events (SSE)</h3>
<ul>
  <li><strong>Recommendation:</strong> <strong>Server-Sent Events (SSE)</strong>. Clean, unidirectional, standard HTTP streaming with automatic browser reconnection support.</li>
</ul>

<!-- ========================================================================= -->
<!-- SECTION 4: FREE-TIER CLOUD DEPLOYMENT BLUEPRINT -->
<!-- ========================================================================= -->
<h2><span class="section-num">4.</span> Free-Tier Cloud Deployment Architecture ($0.00 Budget)</h2>

<p>
  To provide a live public link for your resume and recruiter demonstrations, we architect the system so every tier operates within permanent free limits:
</p>

<table>
  <thead>
    <tr>
      <th style="width: 25%;">System Tier</th>
      <th style="width: 25%;">Technology Selected</th>
      <th style="width: 25%;">Cloud Host (Free Tier)</th>
      <th style="width: 25%;">Resource Consumption</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><strong>Frontend UI</strong></td>
      <td>Next.js 14 + Tailwind CSS</td>
      <td><strong>Vercel / Netlify</strong></td>
      <td>Free Global Edge CDN (0 Server RAM)</td>
    </tr>
    <tr>
      <td><strong>Backend API</strong></td>
      <td>FastAPI + Uvicorn (Async)</td>
      <td><strong>Render / Koyeb</strong></td>
      <td><strong>~45 MB RAM</strong> (Inside 512 MB Free Tier)</td>
    </tr>
    <tr>
      <td><strong>Generation LLM</strong></td>
      <td>Groq Cloud API (Llama 3.3 70B)</td>
      <td><strong>Groq LPU Hardware</strong></td>
      <td><strong>0 MB Server RAM</strong> (300–500 tok/sec)</td>
    </tr>
    <tr>
      <td><strong>Dense Embeddings</strong></td>
      <td>BGE-Small v1.5 (FastEmbed ONNX)</td>
      <td>In-Process Backend CPU</td>
      <td><strong>~90 MB RAM</strong> (Lightweight CPU)</td>
    </tr>
    <tr>
      <td><strong>Sparse Lexical Search</strong></td>
      <td>Rank-BM25 Inverted Index</td>
      <td>In-Process Backend RAM</td>
      <td><strong>~15 MB RAM</strong></td>
    </tr>
    <tr>
      <td><strong>Vector Database</strong></td>
      <td>Qdrant Managed Cluster</td>
      <td><strong>Qdrant Cloud Free Tier</strong></td>
      <td>1 GB Storage Free (Zero Backend RAM)</td>
    </tr>
    <tr>
      <td><strong>Relational Metadata</strong></td>
      <td>SQLite (WAL Mode)</td>
      <td>Persistent Disk / Volume</td>
      <td><strong>~10 MB RAM</strong></td>
    </tr>
  </tbody>
</table>

<div class="callout callout-success">
  <div class="callout-title">Total Container Footprint: ~160 MB (Well under 512 MB Limit)</div>
  <p style="margin-bottom: 0;">
    By delegating LLM generation to Groq and vector indexing to Qdrant Cloud Free Tier, your backend container requires only ~160 MB of RAM. This guarantees <strong>100% stability without OOM crashes</strong> on free hosting platforms, giving you an always-available demo link for hiring managers.
  </p>
</div>

<!-- ========================================================================= -->
<!-- SECTION 5: PROJECT DIRECTORY STRUCTURE -->
<!-- ========================================================================= -->
<h2><span class="section-num">5.</span> Proposed Modular Directory Structure</h2>

<pre>
production-rag/
│
├── backend/
│   ├── app/
│   │   ├── main.py                     # FastAPI application factory & lifespan management
│   │   ├── api/v1/                     # Presentation Tier: REST routers (chat, docs, analytics)
│   │   ├── core/                       # Foundation: Pydantic Settings, JSON logging, error handlers
│   │   ├── schemas/                    # Pydantic DTO data contracts for requests and responses
│   │   ├── ingestion/                  # Extraction pipeline & format-specific parsers (PDF, DOCX)
│   │   ├── chunking/                   # Segmenters: Fixed, Recursive, Semantic & Agentic
│   │   ├── embeddings/                 # Dense vector providers (BGE-Small v1.5 ONNX FastEmbed)
│   │   ├── retrieval/                  # Qdrant Cloud HNSW + BM25 sparse index + Reciprocal Rank Fusion
│   │   ├── reranking/                  # Cross-Encoder precision scoring (BGE-Reranker-Base)
│   │   ├── orchestration/              # LangGraph cyclic state machine & query transforms (HyDE)
│   │   ├── memory/                     # Multi-turn conversational history & coreference resolution
│   │   ├── generation/                 # Groq async client, grounding prompts & SSE streamer
│   │   ├── citations/                  # Precise token offset grounder & source citation mapper
│   │   ├── guardrails/                 # Inbound injection detection & outbound hallucination gates
│   │   ├── evaluation/                 # RAGAS automated quantitative evaluation harness
│   │   ├── observability/              # OpenTelemetry tracing spans, latency & token metrics
│   │   └── database/                   # SQLite engine (WAL mode) & Clean Repository DAO layer
│   ├── tests/                          # Automated Pytest suite (unit & integration tests)
│   ├── requirements.txt                # Pinned production dependencies (groq, fastapi, qdrant-client)
│   └── .env.example                    # Template environment variables (GROQ_API_KEY, QDRANT_URL)
│
├── frontend/                           # Next.js 14 App Router + Tailwind CSS web interface
│   ├── src/app/                        # Next.js pages & layouts
│   ├── src/components/                 # Chat UI, citation drawer, dropzone, latency charts
│   └── src/hooks/                      # useChat, useSSE streaming listeners
│
├── docs/                               # 16 Comprehensive technical architecture markdown guides
├── docker/                             # Dockerfile.backend, Dockerfile.frontend, qdrant config
├── docker-compose.yml                  # Unified multi-service local deployment manifest
└── README.md
</pre>

<!-- ========================================================================= -->
<!-- SECTION 6: THE 10-MILESTONE ROADMAP -->
<!-- ========================================================================= -->
<h2><span class="section-num">6.</span> The 10-Milestone Engineering Roadmap</h2>

<table>
  <thead>
    <tr>
      <th style="width: 8%;">MS</th>
      <th style="width: 22%;">Milestone Name</th>
      <th style="width: 40%;">Core Objectives &amp; Technical Capabilities</th>
      <th style="width: 30%;">Key Verification Test</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><strong>M1</strong></td>
      <td><strong>Foundation &amp; Basic RAG</strong></td>
      <td>Project structure, Pydantic settings, FastAPI app, PDF/DOCX extraction, cleaning, recursive chunking, BGE vector embeddings, Qdrant client, <strong>Groq API integration</strong>.</td>
      <td>Upload sample PDF, query via REST endpoint, verify grounded streaming answer from Groq with logged latency.</td>
    </tr>
    <tr>
      <td><strong>M2</strong></td>
      <td><strong>Advanced Chunking Strategies</strong></td>
      <td>Fixed-size, recursive syntactic, semantic distance, and agentic chunking. Chunking benchmark harness tracking distribution, boundary splits, and processing times.</td>
      <td>Run automated comparative benchmark across all 4 strategies; generate evaluation report.</td>
    </tr>
    <tr>
      <td><strong>M3</strong></td>
      <td><strong>Advanced Retrieval Engineering</strong></td>
      <td>Sparse BM25 search, dense vector search, hybrid retrieval coordinator, Reciprocal Rank Fusion (RRF), Cross-Encoder reranking (<code>bge-reranker-base</code>), score gating.</td>
      <td>Query with specific technical error code (e.g., <code>0x80040154</code>); confirm hybrid + rerank puts it at Rank 1.</td>
    </tr>
    <tr>
      <td><strong>M4</strong></td>
      <td><strong>Query Intelligence &amp; LangGraph</strong></td>
      <td>LangGraph cyclic state machine: HyDE (Hypothetical Document Embeddings via Groq), query decomposition, step-back abstraction, conversational memory, coreference resolution.</td>
      <td>Multi-turn query test: Verify pronoun "its" resolves to the previous turn's subject before retrieval runs.</td>
    </tr>
    <tr>
      <td><strong>M5</strong></td>
      <td><strong>Citations &amp; Guardrails</strong></td>
      <td>Statement-to-chunk citation mapping, inbound prompt injection detector, retrieval relevance score threshold, and outbound contextual hallucination gate.</td>
      <td>Prompt injection attack is blocked (400 error); out-of-scope query safely returns fallback notice.</td>
    </tr>
    <tr>
      <td><strong>M6</strong></td>
      <td><strong>Quantitative RAGAS Evaluation</strong></td>
      <td>Automated evaluation harness using RAGAS: Faithfulness, Answer Relevancy, Context Precision, Context Recall. Evaluator LLM running via Groq.</td>
      <td>Run evaluation across 15 ground-truth test pairs; output structured Markdown and JSON benchmark report.</td>
    </tr>
    <tr>
      <td><strong>M7</strong></td>
      <td><strong>Observability &amp; Tracing</strong></td>
      <td>OpenTelemetry trace instrumentation, span trees (parsing, embedding, search, rerank, generation), token usage metrics, P50/P95/P99 latency tracking.</td>
      <td>Every query outputs a trace record detailing span timings, TTFT, and prompt/completion token counts.</td>
    </tr>
    <tr>
      <td><strong>M8</strong></td>
      <td><strong>A/B Testing Framework</strong></td>
      <td>Configurable experiment framework comparing chunk sizes, hybrid ratios, reranking on/off, and model variants (e.g. Llama 3.3 70B vs Llama 3.1 8B) against RAGAS metrics.</td>
      <td>Generate empirical Pareto optimization matrix proving which setup achieves the best balance of quality vs. speed.</td>
    </tr>
    <tr>
      <td><strong>M9</strong></td>
      <td><strong>Next.js 14 Frontend</strong></td>
      <td>Modern React web interface, Server-Sent Events (SSE) reader, document uploader, interactive citation drawer, real-time observability dashboard.</td>
      <td>Full browser workflow: Upload document, stream responses in real-time, click citations to inspect source chunks.</td>
    </tr>
    <tr>
      <td><strong>M10</strong></td>
      <td><strong>Cloud Deployment &amp; Live Demo</strong></td>
      <td>Multi-stage Docker builds, live deployment to <strong>Vercel (Frontend)</strong> and <strong>Render/Koyeb (Backend)</strong> connected to Qdrant Cloud and Groq. Structured logging, rate limiting, and tests.</td>
      <td><strong>Live Public URL Active:</strong> Recruiter can visit live URL, upload a resume/document, and test the system with live citations.</td>
    </tr>
  </tbody>
</table>

<!-- ========================================================================= -->
<!-- SECTION 7: INTERVIEW PREPARATION -->
<!-- ========================================================================= -->
<h2><span class="section-num">7.</span> Architectural Decision Log &amp; Interview Mastery</h2>

<div class="callout callout-info">
  <div class="callout-title">Q1: "Why use Groq LPU over self-hosted LLMs or cloud GPUs for a production portfolio project?"</div>
  <p style="margin-bottom: 0;">
    <strong>Architectural Answer:</strong> Running local or containerized 70B models requires massive GPU compute (e.g. $800+/month AWS A10G instances), which is impractical for free deployment. Free cloud tiers limit containers to 512 MB of RAM without GPUs, causing immediate OOM kills when loading local models. Groq's custom Language Processing Unit (LPU) provides a permanent free tier with zero backend memory footprint, while streaming at <strong>300–500 tokens/second</strong> with sub-250ms Time to First Token (TTFT). This enables a live, public demo URL that showcases flagship 70B model reasoning at zero operational cost.
  </p>
</div>

<div class="callout callout-info">
  <div class="callout-title">Q2: "Why use Hybrid Retrieval instead of Dense Vector Search alone?"</div>
  <p style="margin-bottom: 0;">
    <strong>Architectural Answer:</strong> Dense vector models project text into high-dimensional semantic space. While they excel at capturing synonyms and conceptual equivalence, they struggle with exact keyword matching—such as product SKUs, software error codes, chemical formulas, or rare proper nouns. BM25 Okapi provides deterministic, frequency-normalized lexical matching. Combining BM25 and Dense search using Reciprocal Rank Fusion (RRF) ensures the system catches both exact keyword matches and high-level conceptual questions.
  </p>
</div>

<div class="callout callout-info">
  <div class="callout-title">Q3: "What is the difference between a Bi-Encoder and a Cross-Encoder?"</div>
  <p style="margin-bottom: 0;">
    <strong>Architectural Answer:</strong> A Bi-Encoder encodes the query and documents independently into fixed-length vectors, allowing candidates to be pre-indexed and searched in sub-10ms via HNSW graph traversal. However, compressing an entire passage into a single vector loses fine-grained token-level interactions. A Cross-Encoder feeds the query and document together through full transformer cross-attention, evaluating every query token against every document token. The optimal architecture uses the Bi-Encoder for fast candidate retrieval (top-30), followed by the Cross-Encoder as a precision reranker.
  </p>
</div>

<div class="callout callout-info">
  <div class="callout-title">Q4: "How does Reciprocal Rank Fusion (RRF) work, and why prefer it over weighted score normalization?"</div>
  <p style="margin-bottom: 0;">
    <strong>Architectural Answer:</strong> Weighted score normalization requires converting dense cosine similarity ($[0, 1]$) and BM25 scores ($[0, \infty)$) into a shared scale. This approach is brittle because score distributions shift dramatically depending on query length and vocabulary rarity. RRF bypasses score calibration entirely by working with relative rank positions:
    $RRF\_Score(d) = \sum_{m \in M} \frac{1}{k + r_m(d)}$ (where $k \approx 60$). RRF is rank-invariant, robust to outliers, and requires zero dynamic calibration across queries.
  </p>
</div>

<!-- ========================================================================= -->
<!-- SIGN-OFF SECTION -->
<!-- ========================================================================= -->
<div style="margin-top: 24px; padding: 16px 20px; background-color: #f1f5f9; border-radius: 8px; border: 1px solid #cbd5e1; break-inside: avoid;">
  <h3 style="margin-top: 0; color: #0f172a;">Phase 0 Blueprint Summary &amp; Formal Sign-Off</h3>
  <p style="color: #334155; font-size: 8.5pt; margin-bottom: 8px;">
    The architectural blueprint has been updated to reflect our live cloud deployment strategy:
  </p>
  <ul style="color: #334155; font-size: 8pt; margin-bottom: 10px;">
    <li><strong>Groq Cloud LPU</strong> adopted as primary generation engine (Llama 3.3 70B at 300–500 tok/sec, 0 MB backend RAM).</li>
    <li><strong>Free-Tier Cloud Blueprint</strong> finalized: Vercel (Frontend) + Render/Koyeb (Backend) + Qdrant Cloud Free Tier.</li>
    <li>Total backend container footprint sized at ~160 MB (well below the 512 MB free tier ceiling).</li>
    <li><strong>Milestone 10</strong> focused on delivering a live, public URL for your resume and recruiter portfolio.</li>
  </ul>
  <p style="font-weight: 600; color: #0369a1; font-size: 8.5pt; margin-bottom: 0;">
    Ready to proceed to Milestone 1: Project Foundation and Basic RAG upon approval.
  </p>
</div>

</body>
</html>
"""

def generate_pdf():
    html_content = build_html()
    
    html_file = os.path.abspath("scripts/phase_0_blueprint.html")
    with open(html_file, "w", encoding="utf-8") as f:
        f.write(html_content)
    print(f"HTML blueprint written to: {html_file}")
    
    docs_pdf = os.path.abspath("docs/PHASE_0_SYSTEM_ARCHITECTURE.pdf")
    root_pdf = os.path.abspath("Production_RAG_Phase_0_Architecture.pdf")
    
    chrome_paths = [
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"
    ]
    
    browser_exe = None
    for p in chrome_paths:
        if os.path.exists(p):
            browser_exe = p
            break
            
    if not browser_exe:
        print("Error: Could not locate Chrome or Edge executable.")
        sys.exit(1)
        
    print(f"Using browser executable: {browser_exe}")
    
    cmd = [
        browser_exe,
        "--headless=new",
        "--disable-gpu",
        "--no-pdf-header-footer",
        f"--print-to-pdf={docs_pdf}",
        html_file
    ]
    
    print("Generating PDF...")
    result = subprocess.run(cmd, capture_output=True, text=True)
    
    if os.path.exists(docs_pdf) and os.path.getsize(docs_pdf) > 0:
        print(f"SUCCESS! PDF created at: {docs_pdf} ({os.path.getsize(docs_pdf):,} bytes)")
        shutil.copyfile(docs_pdf, root_pdf)
        print(f"Copy placed at root: {root_pdf}")
    else:
        print(f"PDF generation failed! Return code: {result.returncode}")
        sys.exit(1)

if __name__ == "__main__":
    generate_pdf()
