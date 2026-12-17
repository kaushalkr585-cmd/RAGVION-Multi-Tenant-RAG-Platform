"""Independent Response Quality Evaluation Engine.

Evaluates user-facing generation quality across 6 orthogonal dimensions separately from
retrieval/RAGAS metrics:
1. Relevance
2. Completeness
3. Readability
4. Groundedness
5. Formatting
6. Code Correctness

Uses fast deterministic AST, JSON, structural, and coverage checks for every response,
and supports optional sampled LLM-as-a-judge semantic scoring for deep evaluations without
imposing an extra LLM round-trip on every chat turn.
"""

from __future__ import annotations

import ast
import json
import re
from typing import Any, Dict, List, Literal, Optional, Sequence

from pydantic import BaseModel, Field

from app.core.logging import get_logger
from app.intelligence.response_intelligence import ResponseIntentSpec, analyze_response_intent

logger = get_logger(__name__)

_FENCE_OPEN_RE = re.compile(r"^\s*(```|~~~)\s*([a-zA-Z0-9_+-]*)\s*$")
_FENCE_CLOSE_RE = re.compile(r"^\s*(```|~~~)\s*$")
_FENCE_LINE_RE = re.compile(r"(?m)^\s*(?:```|~~~)")


def _extract_code_blocks(content: str) -> List[tuple[str, str]]:
    """Extract fenced code blocks cleanly line-by-line without pairing closing fences as openings."""
    blocks: List[tuple[str, str]] = []
    in_fence = False
    fence_marker = ""
    current_lang = ""
    buf: List[str] = []

    for line in (content or "").splitlines():
        if not in_fence:
            m_open = _FENCE_OPEN_RE.match(line)
            if m_open:
                in_fence = True
                fence_marker = m_open.group(1)
                current_lang = (m_open.group(2) or "").strip()
                buf = []
            continue

        m_close = _FENCE_CLOSE_RE.match(line)
        if m_close and m_close.group(1) == fence_marker:
            blocks.append((current_lang, "\n".join(buf)))
            in_fence = False
            fence_marker = ""
            current_lang = ""
            buf = []
        else:
            buf.append(line)

    return blocks
_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does",
    "explain", "for", "from", "how", "i", "in", "is", "it", "me", "of",
    "on", "or", "please", "returns", "show", "teach", "tell", "that", "the",
    "these", "this", "to", "what", "when", "where", "which", "who", "why",
    "with", "all", "about", "give", "using", "into",
    # Meta-instruction & formatting modifiers (not subject nouns)
    "summarize", "summarise", "summary", "overview", "concise", "concisely",
    "quick", "briefly", "tldr", "beginner", "beginners", "tutorial", "guide",
    "walk", "through", "scratch", "step", "steps", "compare", "comparison",
    "difference", "differences", "between", "extract", "return", "output",
    "only", "json", "format", "object", "array", "table", "markdown",
    "previous", "document", "documents", "file", "pdf", "uploaded",
    "short", "explanation", "explanations", "key", "main", "topic", "topics",
    "convert", "your", "example", "examples", "practical", "sample",
    "create", "write", "build", "implement", "function", "method",
    "need", "work", "save", "detail", "detailed", "depth", "clearly",
}
_PYDANTIC_V1_DEPRECATED_RE = re.compile(r"\.(?:dict|json)\s*\(")
_PYDANTIC_V2_MODERN_RE = re.compile(r"\bmodel_dump(?:_json)?\s*\(|@field_validator\b")


class ResponseQualityReport(BaseModel):
    """Structured six-dimension response quality assessment independent of retrieval scoring."""

    relevance: float = Field(..., ge=0.0, le=1.0)
    completeness: float = Field(..., ge=0.0, le=1.0)
    readability: float = Field(..., ge=0.0, le=1.0)
    groundedness: float = Field(..., ge=0.0, le=1.0)
    formatting: float = Field(..., ge=0.0, le=1.0)
    code_correctness: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    overall_score: float = Field(..., ge=0.0, le=1.0)
    passed: bool = Field(default=True)
    intent: str = Field(default="question_answering")
    format: Literal["markdown", "json"] = Field(default="markdown")
    evaluation_mode: Literal["deterministic", "hybrid_sampled"] = Field(default="deterministic")
    issues: List[str] = Field(default_factory=list)


def _extract_topic_phrases(query: str) -> List[str]:
    """Extract distinct requested sub-topics for multi-topic completeness scoring."""
    raw = (query or "").strip()
    lines = [ln.strip(" -*•\t") for ln in raw.splitlines() if ln.strip()]
    if len(lines) >= 3:
        topics: List[str] = []
        for ln in lines:
            head = re.split(r"->|:|\(|explain\s+(?:me\s+)?all", ln, maxsplit=1, flags=re.I)[0].strip()
            if len(head) >= 3:
                topics.append(head)
        if topics:
            return topics[:10]

    tokens = [
        tok
        for tok in re.findall(r"\b[a-zA-Z][a-zA-Z0-9_]{2,}\b", raw.lower())
        if tok not in _STOPWORDS
    ]
    return list(dict.fromkeys(tokens))[:8]


class ResponseQualityEvaluator:
    """Lightweight deterministic + optional sampled semantic response-quality evaluator."""

    @staticmethod
    def _score_code_blocks(
        content: str,
        intent_spec: ResponseIntentSpec,
        issues: List[str],
    ) -> Optional[float]:
        any_blocks = _extract_code_blocks(content)
        py_blocks = [body for lang, body in any_blocks if lang.lower() in ("python", "py")]

        if not any_blocks and not py_blocks:
            if intent_spec.intent_category == "code_generation":
                issues.append("Code generation query produced no fenced code block.")
                return 0.2
            return None

        score = 1.0
        for code in py_blocks:
            snippet = code.strip()
            if not snippet:
                score -= 0.3
                issues.append("Empty Python code block.")
                continue
            try:
                ast.parse(snippet)
            except SyntaxError as exc:
                score -= 0.45
                issues.append(f"Python syntax error in code block: {exc.msg} (line {exc.lineno}).")

            if intent_spec.mentions_pydantic or "BaseModel" in snippet or "pydantic" in snippet.lower():
                has_v1 = bool(_PYDANTIC_V1_DEPRECATED_RE.search(snippet))
                has_v2 = bool(_PYDANTIC_V2_MODERN_RE.search(snippet))
                if has_v1 and not has_v2 and "v1" not in snippet.lower():
                    score -= 0.25
                    issues.append("Pydantic example uses deprecated v1 .dict()/.json() instead of v2 model_dump()/model_dump_json().")

        # Encourage explicit imports on full standalone examples (class/function/BaseModel)
        if py_blocks and any("BaseModel" in b and "import" not in b for b in py_blocks):
            score -= 0.1
            issues.append("Python example references BaseModel without showing its import statement.")

        return round(max(0.0, min(1.0, score)), 4)

    def evaluate_response(
        self,
        *,
        query: str,
        content: str,
        response_format: Literal["markdown", "json"] = "markdown",
        intent_spec: Optional[ResponseIntentSpec] = None,
        knowledge_mode: str = "hybrid_knowledge",
        citations_count: int = 0,
        is_insufficient_evidence: bool = False,
        response_type: Optional[str] = None,
        general_ai_leak_detected: bool = False,
    ) -> ResponseQualityReport:
        """Compute deterministic response quality metrics without extra LLM calls."""
        spec = intent_spec or analyze_response_intent(query)
        text = (content or "").strip()
        issues: List[str] = []

        if not text:
            return ResponseQualityReport(
                relevance=0.0,
                completeness=0.0,
                readability=0.0,
                groundedness=0.0 if knowledge_mode == "strict_document" else 0.5,
                formatting=0.0,
                code_correctness=None,
                overall_score=0.0,
                passed=False,
                intent=spec.intent_category,
                format=response_format,
                issues=["Response content is empty."],
            )

        # 1. Formatting & Presentation
        fmt_score = 1.0
        trimmed_looks_json = (
            (text.startswith("{") and text.endswith("}"))
            or (text.startswith("[") and text.endswith("]"))
        )
        if response_format == "json":
            try:
                parsed = json.loads(text)
                if not isinstance(parsed, (dict, list)):
                    fmt_score -= 0.4
                    issues.append("JSON response root must be object or array.")
            except json.JSONDecodeError as exc:
                fmt_score -= 0.7
                issues.append(f"Invalid JSON formatting: {exc.msg}.")
        else:
            if trimmed_looks_json:
                fmt_score -= 0.75
                issues.append("Unrequested raw JSON payload exposed instead of formatted Markdown.")
            fence_count = len(_FENCE_LINE_RE.findall(text))
            if fence_count % 2 == 1:
                fmt_score -= 0.35
                issues.append("Unclosed Markdown code fence detected.")
            for lang, _body in _extract_code_blocks(text):
                if not lang.strip():
                    fmt_score -= 0.1
                    issues.append("Code block is missing explicit language tag.")
            if spec.intent_category == "comparison" and "|" not in text and "vs" not in text.lower() and len(text) > 120:
                fmt_score -= 0.2
                issues.append("Comparison response could benefit from structured contrast/table formatting.")

        # 2. Readability
        readability = 1.0
        if response_format == "markdown":
            if trimmed_looks_json:
                readability -= 0.75
            elif len(text) > 850 and "\n\n" not in text and "\n#" not in text and "\n-" not in text:
                readability -= 0.25
                issues.append("Long response lacks paragraph/section structure.")
            if spec.wants_concise and len(text) > 1800:
                readability -= 0.15
                issues.append("Concise request produced overly verbose output.")
            elif (
                spec.intent_category in ("explanation", "teaching")
                and not is_insufficient_evidence
                and spec.topic_count >= 2
                and len(text) < 160
            ):
                readability -= 0.25
                issues.append("Educational multi-topic response is overly compressed.")

        # 3. Relevance & Completeness
        topics = _extract_topic_phrases(query)
        low_text = text.lower()
        if is_insufficient_evidence:
            relevance = 0.9 if ("insufficient_evidence" in low_text or "do not" in low_text or "not contain" in low_text) else 0.7
            completeness = 0.9 if relevance >= 0.9 else 0.7
        elif spec.intent_category == "casual_conversation":
            relevance = 1.0 if len(text) <= 400 else 0.85
            completeness = 1.0
        else:
            if topics:
                # For each topic phrase check if its meaningful content words appear
                covered = 0
                for tp in topics:
                    words = [w for w in re.findall(r"\b[a-z0-9_]+\b", tp.lower()) if w not in _STOPWORDS and len(w) >= 3]
                    if not words or any(
                        w in low_text or (len(w) >= 6 and w[:5] in low_text) or (w.endswith("s") and w[:-1] in low_text)
                        for w in words
                    ):
                        covered += 1
                coverage_ratio = covered / len(topics)
            else:
                coverage_ratio = 1.0
            relevance = round(max(0.35, min(1.0, 0.4 + 0.6 * coverage_ratio)), 4)
            completeness = round(coverage_ratio, 4)
            if coverage_ratio < 0.75 and len(topics) >= 3:
                issues.append(f"Incomplete sub-topic coverage ({int(coverage_ratio * 100)}% of requested topics addressed).")

        # 4. Groundedness
        groundedness = 1.0
        if general_ai_leak_detected:
            groundedness = 0.1
            issues.append("General AI leakage detected under Strict Document policy.")
        elif response_type == "document_grounded" and citations_count == 0 and response_format != "json":
            groundedness = 0.35
            issues.append("Document-grounded non-JSON response lacks verified inline citations.")
        elif knowledge_mode == "strict_document" and response_type == "hybrid_grounded":
            groundedness = 0.2
            issues.append("Hybrid response classification occurred under Strict Document mode.")

        # 5. Code correctness (if code blocks present or requested)
        code_score = None
        if response_format != "json":
            code_score = self._score_code_blocks(text, spec, issues)

        # Penalize deprecated Pydantic v1 methods if mentioned in prose on Pydantic explanations too
        if spec.mentions_pydantic and knowledge_mode != "strict_document" and response_format != "json":
            if re.search(r"\.\s*(?:dict|json)\s*\(\)", text) and "model_dump" not in text:
                if code_score is None:
                    code_score = 0.7
                else:
                    code_score = round(max(0.0, code_score - 0.15), 4)
                issues.append("Pydantic prose mentions deprecated .dict()/.json() without Pydantic v2 model_dump()/model_dump_json().")

        components = [relevance, completeness, readability, groundedness, max(0.0, fmt_score)]
        if code_score is not None:
            components.append(code_score)
        overall = round(sum(components) / len(components), 4)
        passed = bool(overall >= 0.7 and fmt_score >= 0.5 and readability >= 0.5 and groundedness >= 0.5)

        return ResponseQualityReport(
            relevance=round(relevance, 4),
            completeness=round(completeness, 4),
            readability=round(max(0.0, readability), 4),
            groundedness=round(groundedness, 4),
            formatting=round(max(0.0, fmt_score), 4),
            code_correctness=code_score,
            overall_score=overall,
            passed=passed,
            intent=spec.intent_category,
            format=response_format,
            evaluation_mode="deterministic",
            issues=issues,
        )

    async def evaluate_with_optional_llm(
        self,
        *,
        query: str,
        content: str,
        llm_client: Any = None,
        sample_for_llm: bool = False,
        **kwargs: Any,
    ) -> ResponseQualityReport:
        """Run deterministic quality evaluation, optionally blended with a sampled LLM judge score."""
        report = self.evaluate_response(query=query, content=content, **kwargs)
        if (
            not sample_for_llm
            or llm_client is None
            or not getattr(llm_client, "is_live", False)
            or not content.strip()
        ):
            return report

        gen_prompt_fn = getattr(llm_client, "generate_prompt", None)
        if not callable(gen_prompt_fn):
            return report

        judge_prompt = (
            "Score this assistant response on a 0.0 to 1.0 scale for relevance, completeness, and clarity.\n"
            f"Question: {query[:600]}\n"
            f"Answer: {content[:1800]}\n"
            'Return ONLY JSON: {"relevance": 0.0, "completeness": 0.0, "readability": 0.0}'
        )
        try:
            raw = await gen_prompt_fn(judge_prompt, temperature=0.0, max_tokens=100, timeout=5.0)
            parsed = json.loads(raw.strip())
            if isinstance(parsed, dict):
                rel = float(parsed.get("relevance", report.relevance))
                comp = float(parsed.get("completeness", report.completeness))
                read = float(parsed.get("readability", report.readability))
                report.relevance = round(0.5 * report.relevance + 0.5 * max(0.0, min(1.0, rel)), 4)
                report.completeness = round(0.5 * report.completeness + 0.5 * max(0.0, min(1.0, comp)), 4)
                report.readability = round(0.5 * report.readability + 0.5 * max(0.0, min(1.0, read)), 4)
                parts = [report.relevance, report.completeness, report.readability, report.groundedness, report.formatting]
                if report.code_correctness is not None:
                    parts.append(report.code_correctness)
                report.overall_score = round(sum(parts) / len(parts), 4)
                report.evaluation_mode = "hybrid_sampled"
        except Exception:
            pass
        return report


__all__ = [
    "ResponseQualityEvaluator",
    "ResponseQualityReport",
]
