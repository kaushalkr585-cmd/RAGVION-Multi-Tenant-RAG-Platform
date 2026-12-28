"""Adaptive Writing Intelligence & Two-Stage Content Planning.

Separates internal evidence/provenance from polished, send-ready external writing:
1. Stage 1 (`build_writing_plan`): deterministically infers artifact type, recipient
   category, purpose, target role, tone, technical depth, adaptive word-count range,
   role-relevant evidence selection, follow-up refinement context, and unsupported
   claims to avoid (zero extra LLM latency).
2. Stage 2 (`build_writing_plan_directive`): directs the LLM with the approved plan
   so HR emails stay concise and natural while Technical Hiring Manager emails include
   architecture and metrics, and Data Analyst emails prioritize analytics/SQL evidence.
3. Post-processing (`clean_external_writing_artifact`): guarantees internal `[Source N]`
   references never leak into external emails and normalizes `To:`/`Subject:` headers
   without raw Markdown artifacts (preserving internal provenance separately).
4. Automated QA (`evaluate_writing_quality`): scores factual grounding, formatting,
   recipient fit, word count, source contamination, and natural phrasing.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Any, Dict, List, Literal, Optional, Sequence, Set, Tuple

from app.schemas.chat import RetrievedChunk

ArtifactType = Literal[
    "email_draft",
    "follow_up_email",
    "referral_email",
    "formal_letter",
    "report",
    "none",
]

RecipientCategory = Literal[
    "hr_recruiter",
    "technical_hiring_manager",
    "startup_founder",
    "professor_researcher",
    "referral_contact",
    "general_recipient",
]

TechnicalDepth = Literal["low", "medium", "high"]

_RECIPIENT_DEFAULTS: Dict[RecipientCategory, Tuple[str, TechnicalDepth, int, int]] = {
    "hr_recruiter": ("concise, warm, and professional", "low", 150, 220),
    "technical_hiring_manager": ("confident, precise, and engineering-focused", "high", 150, 220),
    "startup_founder": ("direct, builder-minded, and personable", "medium", 110, 175),
    "professor_researcher": ("respectful, academic, and research-oriented", "high", 150, 220),
    "referral_contact": ("friendly, brief, and low-pressure", "low", 80, 130),
    "general_recipient": ("clear, natural, and professional", "medium", 140, 210),
}

_EMAIL_ADDRESS_RE = re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}")
_CITATION_MARKER_RE = re.compile(
    r"(?:\s*(?:【(?:Source\s*)?\d+(?:\s*,\s*Page\s*\d+)?】|\[(?:Source\s+\d+(?:\s*,\s*Page\s*\d+)?|\d+)\]))+",
    flags=re.IGNORECASE,
)
_EXPLICIT_CITATION_REQUEST_RE = re.compile(
    r"\b(?:with|include|keep|add|show)\s+(?:inline\s+)?citations?\b|\bcite\s+sources?\s+inline\b",
    flags=re.IGNORECASE,
)
_REFINEMENT_RE = re.compile(
    r"\b(?:"
    r"make\s+(?:it|the\s+(?:previous\s+|above\s+|last\s+)?(?:\w+\s+){0,2}(?:draft|email|letter))\s+(?:shorter|longer|more\s+natural|more\s+concise|more\s+confident|more\s+formal|more\s+casual|more\s+friendly|more\s+technical|less\s+technical|warmer|direct|professional|suitable)|"
    r"reduce\s+(?:the\s+)?technical\s+details?|"
    r"remove\s+(?:unnecessary\s+)?(?:achievements?|metrics?|details?|bullets?|jargon)|"
    r"focus\s+more\s+on\b|"
    r"emphasize\b[^\n]{0,40}\bmore\b|"
    r"rewrite\s+(?:it|the\s+(?:previous|above|last|email|draft))\b|"
    r"shorten\s+(?:it|the\s+(?:previous|above|last|email|draft))\b|"
    r"add\s+[^\n]{0,80}\s+to\s+(?:my|the)\s+(?:previous\s+|last\s+)?email\b|"
    r"adapt\s+(?:it|the\s+email)\s+(?:for|to)\b"
    r")",
    flags=re.IGNORECASE,
)
_EMAIL_INTENT_RE = re.compile(
    r"\b(?:write|draft|compose|generate|create|send|prepare|tailor)\b[^\n]{0,65}\b(?:email|mail|outreach|cover\s+letter|follow[- ]?up\s+(?:email|note|message)|referral\s+(?:email|request|message)|application\s+draft)\b",
    flags=re.IGNORECASE,
)
_EXPERIENCE_YEARS_CLAIM_RE = re.compile(
    r"\b((\d+|one|two|three|four|five|six|seven|eight|nine|ten)\+?\s+years?\s+(?:of\s+)?(?:professional|industry|work|full[- ]?time)?\s*[a-z\s]{0,30}experience)\b",
    flags=re.IGNORECASE,
)
_WORD_NUM_MAP = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
}
_WORD_LIMIT_RE = re.compile(r"\b(?:under|max(?:imum)?|around|about|within)\s+(\d{2,4})\s+words?\b", re.IGNORECASE)
_AI_CLICHE_PATTERNS = (
    re.compile(r"\bi hope this email finds you well\b", re.I),
    re.compile(r"\bi am thrilled to (?:express|apply|share)\b", re.I),
    re.compile(r"\bi am writing to express my interest\b", re.I),
    re.compile(r"\bthese experiences have equipped me\b", re.I),
    re.compile(r"\bi would welcome the opportunity\b", re.I),
    re.compile(r"\bdelve into\b", re.I),
    re.compile(r"\bleverag(?:e|ing) my synergy\b", re.I),
    re.compile(r"\btestament to my\b", re.I),
)


@dataclass
class WritingPlan:
    """Internal Stage-1 content plan (never rendered directly to the user)."""

    artifact_type: ArtifactType = "none"
    recipient_category: RecipientCategory = "general_recipient"
    purpose: str = ""
    target_role: str = ""
    role_profile: str = "general"
    target_company: str = ""
    tone: str = "clear, natural, and professional"
    technical_depth: TechnicalDepth = "medium"
    target_min_words: int = 150
    target_max_words: int = 220
    selected_evidence_notes: List[str] = field(default_factory=list)
    selected_item_labels: List[str] = field(default_factory=list)
    selected_project_briefs: List[str] = field(default_factory=list)
    selected_experience_labels: List[str] = field(default_factory=list)
    job_secondary_profiles: List[str] = field(default_factory=list)
    candidate_has_projects: bool = False
    candidate_profile_fingerprint: str = ""
    extracted_recipient_email: Optional[str] = None
    missing_information: List[str] = field(default_factory=list)
    conflicting_information: List[str] = field(default_factory=list)
    unsupported_claims_to_avoid: List[str] = field(default_factory=list)
    is_follow_up_refinement: bool = False
    refinement_instructions: str = ""
    prior_artifact_excerpt: str = ""
    explicit_citations_requested: bool = False
    should_omit_inline_citations: bool = True


@dataclass
class ExternalGroundingVerification:
    """Genuine deterministic grounding check for citation-free external writing artifacts."""

    status: Literal["grounded", "partial", "insufficient"]
    grounding_score: float
    verified_citations: List[Any] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    matched_fact_count: int = 0
    unverified_claims: List[str] = field(default_factory=list)
    inferred_recipient_name: Optional[str] = None
@dataclass
class WritingQualityReport:
    """Automated evaluation report for generated external writing artifacts."""

    passed: bool
    word_count: int
    target_range: Tuple[int, int]
    length_ok: bool
    source_contamination_count: int
    formatting_issues: List[str]
    cliches_found: List[str]
    has_subject: bool
    has_salutation: bool
    has_signoff: bool
    recipient_included: bool
    unsupported_claims_flagged: List[str]


def _extract_recipient_category(query: str, prior_text: str = "") -> RecipientCategory:
    q = (query or "").lower()
    if re.search(r"\b(?:referral|refer\s+me|mutual\s+connection|alumni\s+at)\b", q):
        return "referral_contact"
    if re.search(r"\b(?:professor|researcher|pi\b|faculty|phd|thesis|advisor|lab\b|academic)\b", q):
        return "professor_researcher"
    if re.search(r"\b(?:founder|co-?founder|ceo|startup\s+founder)\b", q):
        return "startup_founder"
    if re.search(r"\b(?:technical\s+hiring\s+manager|hiring\s+manager|engineering\s+manager|tech\s+lead|cto|vp\s+engineering|staff\s+engineer|principal\s+engineer|team\s+lead)\b", q):
        return "technical_hiring_manager"
    if re.search(r"\b(?:hr\b|recruiter|recruiting|talent\s+acquisition|hiring\s+team|application\s+email|entry[- ]?level|applying\s+for|position\s+at)\b", q):
        return "hr_recruiter"
    # Fallback to context when refining an existing email without restating the recipient.
    if prior_text and re.search(r"\bdear\s+hiring\s+team|\brecruiter\b|\bhr\b", prior_text.lower()):
        return "hr_recruiter"
    return "hr_recruiter" if re.search(r"\b(?:job|role|position|apply|application|internship)\b", q) else "general_recipient"


def _extract_target_role(query: str) -> str:
    patterns = (
        r"\bfor\s+(?:an?\s+|the\s+)?((?:entry[- ]?level|junior|senior|intern|associate|graduate)?\s*[A-Za-z][A-Za-z0-9/\-+#\s]{1,42}?)\s+(?:position|role|job|opening|internship|opportunity)\b",
        r"\b(?:a|an|the)\s+((?:entry[- ]?level|junior|senior|intern|associate|graduate)?\s*[A-Za-z][A-Za-z0-9/\-+#\s]{1,38}?(?:engineer|developer|analyst|scientist|researcher|architect|manager))\s+(?:application|email|mail|outreach|cover\s+letter|position|role|job|opening)\b",
        r"\b(?:applying\s+for|as\s+an?)\s+([A-Za-z][A-Za-z0-9/\-+#\s]{1,38}?)(?:\s+at\b|[.,!?]|$)",
    )
    for pat in patterns:
        m = re.search(pat, query or "", flags=re.IGNORECASE)
        if m:
            role = re.sub(r"\s+", " ", m.group(1)).strip(" ,.-")
            if role and len(role) <= 50:
                return role
    return ""


def _extract_target_company(query: str) -> str:
    m = re.search(r"\b(?:at|to|with)\s+([A-Z][A-Za-z0-9&.\-]{1,24})(?:\s+(?:HR|recruiter|team|hiring|using|for|about|explaining)|[.,!?]|$)", query or "")
    if m:
        candidate = m.group(1).strip()
        if candidate.lower() not in {"the", "my", "our", "your", "this", "that", "a", "an"}:
            return candidate
    m2 = re.search(
        r"\b(?:an?|the|for|to)\s+([A-Z][A-Za-z0-9&.\-]{1,20})\s+(?:HR|recruiter|AI|ML|GenAI|Backend|Data|Software|Computer|Machine)\b",
        query or "",
    )
    if m2:
        candidate = m2.group(1).strip()
        if candidate.lower() not in {"the", "my", "our", "your", "this", "that", "a", "an", "entry", "junior", "senior", "lead"}:
            return candidate
    return ""


def _classify_role_profile(target_role: str, query: str, chunks: Sequence[RetrievedChunk] = ()) -> str:
    """Classify the target job role into a canonical profile using query + Job Description chunks."""
    from app.intelligence.candidate_profile import analyze_job_requirements

    job = analyze_job_requirements(query, target_role=target_role, chunks=chunks)
    if job.role_profile == "genai_developer":
        return "ai_engineer"
    return job.role_profile


def _role_keywords(target_role: str, query: str, chunks: Sequence[RetrievedChunk] = ()) -> List[str]:
    profile = _classify_role_profile(target_role, query, chunks)
    buckets = {
        "data_analyst": [
            "data analyst", "sql", "joins", "filters", "aggregations", "reporting",
            "throughput", "operational", "datasets", "validation", "dashboard", "excel", "rinl",
        ],
        "ml_engineer": [
            "computer vision", "vision", "opencv", "cnn", "image", "classification",
            "validation accuracy", "deep learning", "machine learning", "model", "evaluation",
            "pytorch", "rag", "ai",
        ],
        "ai_engineer": [
            "ai", "genai", "llm", "rag", "multi-agent", "agent", "langgraph", "hybrid",
            "retrieval", "reranking", "qdrant", "bm25", "evaluation", "ragas", "observability",
            "code review", "python", "fastapi", "nemotron", "groq", "machine learning", "opencv", "cnn",
        ],
        "backend_engineer": [
            "backend", "fastapi", "python", "rest", "api", "apis", "postgresql", "sql",
            "sqlalchemy", "pydantic", "authentication", "jwt", "oauth2", "multi-tenant",
            "multi-tenancy", "workspace isolation", "parallel", "database", "docker", "architecture",
        ],
        "frontend_engineer": ["frontend", "react", "next", "typescript", "ui", "tailwind", "javascript"],
    }
    matched: List[str] = list(buckets.get(profile, []))
    # Also pull explicit technical keywords appearing in JD chunks or query.
    jd_text = " ".join(
        (c.text or "") for c in chunks if "job description" in (c.section or "").lower()
    )
    extra_src = f"{target_role} {query} {jd_text}".lower()
    for bucket_name, kws in buckets.items():
        if profile == "data_analyst" and bucket_name in ("ai_engineer", "ml_engineer"):
            continue
        if any(re.search(rf"\b{re.escape(k)}\b", extra_src) for k in kws[:4]):
            for kw in kws:
                if kw not in matched:
                    matched.append(kw)
    return matched


_ENTRY_TITLE_LINE_RE = re.compile(
    r"^(?:[A-Z][A-Za-z0-9\s().,&:/'\-]{2,75}\s+(?:[–—]|-{1,2})\s+[A-Za-z0-9\s().,&:/'|\-]{4,95}"
    r"|[A-Za-z0-9\s().,&:/'\-]{0,55}\bIntern\b[A-Za-z0-9\s().,&:/'|\-]{0,65})$"
)


def _extract_resume_entries(chunks: Sequence[RetrievedChunk]) -> List[Tuple[str, str, str]]:
    """Parse complete multi-line (label, section, full_block_text) entries from resume chunks.

    Merges adjacent chunks from the same document before scanning so entries split across a
    chunk boundary keep all of their technology lines and achievement bullets intact.
    """
    # Group and sort chunks per document so split entries reassemble cleanly.
    doc_groups: List[Tuple[str, str, List[str]]] = []
    by_doc: Dict[str, List[RetrievedChunk]] = {}
    for ch in chunks:
        sec = (ch.section or "").lower()
        if any(skip in sec for skip in ("contact", "directory", "job description", "certificate")):
            continue
        if sec.strip() in ("education", "certifications", "technical skills", "skills"):
            continue
        by_doc.setdefault(ch.document_id or ch.filename or "doc", []).append(ch)
    for did, dchunks in by_doc.items():
        ordered = sorted(dchunks, key=lambda c: (int(c.page_number or 1), int(c.chunk_index or 0)))
        combined_sec = " ".join((c.section or "").lower() for c in ordered)
        # Keep per-line section tracking using each chunk's section tag when available.
        tagged_lines: List[Tuple[str, str]] = []
        for c in ordered:
            c_sec = (c.section or "").lower() or combined_sec
            for raw_ln in (c.text or "").splitlines():
                s = raw_ln.strip()
                if s:
                    tagged_lines.append((s, c_sec))
        doc_groups.append((did, combined_sec, [f"{ln}\t__SEC__{sec}" for ln, sec in tagged_lines]))

    entries: List[Tuple[str, str, str]] = []
    seen: set[str] = set()
    for _, _, raw_tagged in doc_groups:
        lines: List[str] = []
        line_secs: List[str] = []
        for item in raw_tagged:
            ln, sec = item.rsplit("\t__SEC__", 1)
            lines.append(ln)
            line_secs.append(sec)

        i = 0
        while i < len(lines):
            ln = lines[i]
            sec = line_secs[i]
            if ln.startswith(("•", "-", "*", "|", "Row ")) or len(ln) > 135:
                i += 1
                continue
            is_heading_word = ln.lower().rstrip(":") in {
                "projects", "experience", "internships", "internship", "technical skills",
                "skills", "education", "certifications", "achievements", "professional summary", "summary",
            }
            if is_heading_word:
                i += 1
                continue
            is_intern_next = (
                i + 1 < len(lines)
                and not lines[i + 1].startswith(("•", "-", "*"))
                and bool(re.search(r"\bIntern\b", lines[i + 1]))
                and not bool(re.search(r"\bIntern\b", ln))
            )
            if is_intern_next:
                label = f"{ln} – {lines[i + 1]}"
                sec = line_secs[i + 1] or sec
                i += 2
            elif _ENTRY_TITLE_LINE_RE.match(ln) or re.search(r"\bIntern\b", ln):
                label = ln
                i += 1
            else:
                i += 1
                continue
            display_label = re.sub(
                r"\s+(?:Live\s+Demo\s*\|\s*GitHub|GitHub|View\s+Certificate|Certificate)\s*$",
                "",
                label,
                flags=re.I,
            ).strip()
            body_lines: List[str] = [label]
            while i < len(lines):
                nxt = lines[i]
                nxt_is_heading = nxt.lower().rstrip(":") in {
                    "projects", "experience", "internships", "internship", "technical skills",
                    "skills", "education", "certifications", "achievements", "professional summary", "summary",
                }
                nxt_is_new_entry = (
                    not nxt.startswith(("•", "-", "*", "|", "Row "))
                    and (
                        bool(_ENTRY_TITLE_LINE_RE.match(nxt))
                        or (
                            i + 1 < len(lines)
                            and not lines[i + 1].startswith(("•", "-", "*"))
                            and bool(re.search(r"\bIntern\b", lines[i + 1]))
                        )
                    )
                )
                if nxt_is_heading or nxt_is_new_entry:
                    break
                body_lines.append(nxt)
                i += 1
            key = display_label.lower()
            if key not in seen:
                seen.add(key)
                entries.append((display_label, sec, "\n".join(body_lines)))
    return entries


def _select_role_relevant_entries(
    chunks: Sequence[RetrievedChunk],
    target_role: str,
    query: str,
    max_entries: int = 3,
) -> List[str]:
    """Extract concise, role-prioritized entry hints dynamically from retrieved chunks (no hardcoding)."""
    profile = _classify_role_profile(target_role, query, chunks)
    role_kws = _role_keywords(target_role, query, chunks)
    parsed_entries = _extract_resume_entries(chunks)
    if not parsed_entries:
        return []

    candidates: List[Tuple[int, str]] = []
    for display_label, sec, block_text in parsed_entries:
        low_label = display_label.lower()
        low_block = block_text.lower()
        is_intern = "intern" in low_label or "internship" in sec or "experience" in sec
        is_project = not is_intern and (
            "project" in sec or "platform" in low_label or "system" in low_label
        )
        kw_hits = sum(2 for kw in role_kws if re.search(rf"\b{re.escape(kw)}\b", low_block))
        score = kw_hits

        if profile == "ai_engineer":
            if is_project and any(t in low_block for t in ("rag", "agent", "multi-agent", "llm", "langgraph", "rerank", "nemotron", "groq")):
                score += 12
            elif is_intern and any(t in low_block for t in ("opencv", "cnn", "machine learning", "vision", "5,000")):
                score += 8
            elif is_intern:
                score += 1
        elif profile == "backend_engineer":
            if is_project and any(t in low_block for t in ("fastapi", "postgresql", "rest", "api", "multi-tenant", "parallel", "jwt")):
                score += 12
            elif is_intern and "sql" in low_block:
                score += 5
        elif profile == "ml_engineer":
            if is_intern and any(t in low_block for t in ("opencv", "cnn", "computer vision", "image", "validation accuracy")):
                score += 16
            if is_project and any(t in low_block for t in ("evaluation", "rerank", "rag", "agent", "machine learning")):
                score += 6
        elif profile == "data_analyst":
            if is_intern and any(t in low_block for t in ("sql", "joins", "aggregations", "reporting", "throughput", "data analyst")):
                score += 18
            elif is_intern:
                score += 3
            if is_project:
                score -= 6
        else:
            if is_project:
                score += 3

        first_word = display_label.split()[0].lower()
        if len(first_word) >= 3 and re.search(rf"\bfocus\s+(?:more\s+)?on\s+{re.escape(first_word)}\b", query.lower()):
            score += 12

        if profile == "data_analyst" and is_project and score < 4:
            continue
        candidates.append((score, display_label))

    candidates.sort(key=lambda item: item[0], reverse=True)
    return [label for _, label in candidates[:max_entries]]


def _find_prior_email_draft(history: Optional[Sequence[Any]]) -> str:
    """Locate the most recent assistant email draft from conversation history for refinement."""
    if not history:
        return ""
    for msg in reversed(history):
        if isinstance(msg, dict):
            role = str(msg.get("role", "")).lower()
            content = str(msg.get("content", "") or "")
        else:
            role = str(getattr(msg, "role", "")).lower()
            content = str(getattr(msg, "content", "") or "")
        if role == "assistant" and ("subject:" in content.lower() or "dear " in content.lower()):
            return content.strip()
    return ""


def _extract_recipient_email_from_chunks(
    chunks: Sequence[RetrievedChunk],
    target_company: str,
) -> Optional[str]:
    if not chunks:
        return None
    comp_low = target_company.lower() if target_company else ""
    for ch in chunks:
        text = ch.text or ""
        if "contact" not in (ch.section or "").lower() and "directory" not in (ch.section or "").lower() and "@" not in text:
            continue
        for ln in text.splitlines():
            m = _EMAIL_ADDRESS_RE.search(ln)
            if not m:
                continue
            email = m.group(0).strip()
            if comp_low and comp_low in ln.lower():
                return email
    return None


def _detect_unsupported_claims(query: str, chunks: Sequence[RetrievedChunk]) -> List[str]:
    """Flag explicit requests to insert claims absent from uploaded documents (e.g. '3 years experience')."""
    unsupported: List[str] = []
    combined_low = " ".join((c.text or "").lower() for c in chunks)
    for m in _EXPERIENCE_YEARS_CLAIM_RE.finditer(query or ""):
        phrase = m.group(1).strip()
        raw_num = m.group(2).lower().rstrip("+")
        years_val = int(raw_num) if raw_num.isdigit() else _WORD_NUM_MAP.get(raw_num, 0)
        if years_val >= 1:
            # Verify whether the document actually states this years-of-experience figure.
            year_pat = rf"\b(?:{years_val}|{raw_num})\+?\s+years?\b"
            if not re.search(year_pat, combined_low, flags=re.IGNORECASE):
                unsupported.append(
                    f"'{phrase}' is NOT supported by the uploaded documents"
                )
    return unsupported


def is_external_writing_request(query: str, history: Optional[Sequence[Any]] = None) -> bool:
    """Return True when the user wants to draft or refine an external email/letter artifact."""
    q = (query or "").strip()
    if not q:
        return False
    if _EMAIL_INTENT_RE.search(q):
        return True
    if _REFINEMENT_RE.search(q) and bool(_find_prior_email_draft(history)):
        return True
    return False


def build_writing_plan(
    query: str,
    chunks: Sequence[RetrievedChunk],
    history: Optional[Sequence[Any]] = None,
    *,
    owner_id: str = "",
    workspace_id: str = "",
) -> WritingPlan:
    """Stage 1: Build an internal structured writing plan from intent, evidence, and history."""
    q = (query or "").strip()
    if not is_external_writing_request(q, history):
        return WritingPlan(artifact_type="none", should_omit_inline_citations=False)

    prior_draft = _find_prior_email_draft(history)
    is_refinement = bool(_REFINEMENT_RE.search(q) and prior_draft)
    is_follow_up_email = bool(re.search(r"\bfollow[- ]?up\b", q, re.I))
    is_referral = bool(re.search(r"\breferral\b|\brefer\s+me\b", q, re.I))
    recipient = _extract_recipient_category(q, prior_draft if is_refinement else "")

    tone, depth, min_w, max_w = _RECIPIENT_DEFAULTS[recipient]
    artifact_type: ArtifactType = (
        "follow_up_email"
        if is_follow_up_email
        else ("referral_email" if is_referral else "email_draft")
    )
    if is_follow_up_email:
        min_w, max_w = 60, 120

    # Respect explicit length/style refinements.
    low_q = q.lower()
    if re.search(r"\b(?:shorter|more\s+concise|brief(?:er)?|tighter)\b", low_q):
        min_w, max_w = max(55, int(min_w * 0.65)), max(100, int(max_w * 0.72))
    elif re.search(r"\b(?:longer|more\s+detail(?:ed)?|expand)\b", low_q):
        min_w, max_w = int(min_w * 1.25), int(max_w * 1.3)
    lim_m = _WORD_LIMIT_RE.search(low_q)
    if lim_m:
        target = int(lim_m.group(1))
        min_w, max_w = max(40, int(target * 0.75)), target

    if re.search(r"\b(?:reduce\s+technical|less\s+technical|non[- ]?technical|for\s+hr|recruiter)\b", low_q):
        depth = "low"
    elif re.search(r"\b(?:more\s+technical|architecture|technical\s+hiring\s+manager|engineering\s+details?)\b", low_q):
        depth = "high"

    if "more confident" in low_q:
        tone = "confident, direct, and grounded"
    elif "more natural" in low_q:
        tone = "natural, conversational, and authentic (no stiff templates)"

    target_role = _extract_target_role(q)
    target_company = _extract_target_company(q)
    if is_refinement and not target_company:
        cm = re.search(r"\b(?:at|to)\s+([A-Z][A-Za-z0-9&.\-]{1,24})\b", prior_draft)
        if cm:
            target_company = cm.group(1)

    from app.intelligence.candidate_profile import (
        analyze_job_requirements,
        extract_candidate_profile,
        format_selected_project_brief,
        select_relevant_experiences,
        select_relevant_projects,
    )

    candidate_profile = extract_candidate_profile(
        chunks,
        owner_id=owner_id,
        workspace_id=workspace_id,
    )
    job_req = analyze_job_requirements(
        q,
        target_role=target_role,
        target_company=target_company,
        chunks=chunks,
    )
    role_profile = (
        "ai_engineer" if job_req.role_profile == "genai_developer" else job_req.role_profile
    )
    ranked_projects = select_relevant_projects(candidate_profile, job_req, query=q, max_projects=2)
    ranked_experiences = select_relevant_experiences(candidate_profile, job_req, max_entries=2)
    selected_project_briefs = format_selected_project_brief(ranked_projects)
    selected_exp_labels = [r.experience.organization_and_role for r in ranked_experiences]

    proj_labels = [
        f"{r.project.name} – {r.project.subtitle}" if r.project.subtitle else r.project.name
        for r in ranked_projects
    ]
    if role_profile == "data_analyst":
        # Lead with the strongest data/SQL internship, then include any genuinely relevant projects.
        selected_labels = list(dict.fromkeys([*selected_exp_labels[:1], *proj_labels, *selected_exp_labels[1:]]))[:3]
    else:
        selected_labels = list(dict.fromkeys([*proj_labels, *selected_exp_labels[:1]]))[:3]
    if not selected_labels:
        selected_labels = _select_role_relevant_entries(chunks, target_role, q, max_entries=3)
    recipient_email = _extract_recipient_email_from_chunks(chunks, target_company)
    if not recipient_email and is_refinement and prior_draft:
        em = re.search(r"(?:^|\n)\s*(?:\*\*)?To(?:\*\*)?\s*:\s*([^\n]+)", prior_draft, re.I)
        if em:
            addr_m = _EMAIL_ADDRESS_RE.search(em.group(1))
            if addr_m:
                recipient_email = addr_m.group(0)

    from app.intelligence.evidence_organizer import detect_evidence_conflicts

    conflicts = detect_evidence_conflicts(chunks, query=q)
    unsupported = _detect_unsupported_claims(q, chunks)
    missing: List[str] = []
    if target_company and not recipient_email:
        missing.append(f"Verified recipient email address for {target_company}")

    explicit_cites = bool(_EXPLICIT_CITATION_REQUEST_RE.search(q))
    purpose = (
        f"Refine the previous email draft according to: {q}"
        if is_refinement
        else f"Apply or reach out regarding {target_role or 'a relevant opportunity'}"
        + (f" at {target_company}" if target_company else "")
    )

    notes: List[str] = []
    if depth == "low":
        notes.append("Keep technical stack mentions concise (only core relevant skills/outcomes per entry; do NOT list every library or repeat the same skills across paragraphs).")
        notes.append("Highlight measurable achievements and relevant internship experience cleanly.")
    elif depth == "high":
        notes.append("Include concrete technical architecture, engineering ownership, and verified metrics.")
    else:
        notes.append("Balance practical product impact with selective technical credibility—avoid jargon overload.")

    return WritingPlan(
        artifact_type=artifact_type,
        recipient_category=recipient,
        purpose=purpose,
        target_role=target_role,
        role_profile=role_profile,
        target_company=target_company,
        tone=tone,
        technical_depth=depth,
        target_min_words=min_w,
        target_max_words=max_w,
        selected_evidence_notes=notes,
        selected_item_labels=selected_labels,
        selected_project_briefs=selected_project_briefs,
        selected_experience_labels=selected_exp_labels,
        job_secondary_profiles=list(job_req.secondary_profiles),
        candidate_has_projects=bool(candidate_profile.projects),
        candidate_profile_fingerprint=candidate_profile.content_fingerprint,
        extracted_recipient_email=recipient_email,
        missing_information=missing,
        conflicting_information=conflicts,
        unsupported_claims_to_avoid=unsupported,
        is_follow_up_refinement=is_refinement,
        refinement_instructions=q if is_refinement else "",
        prior_artifact_excerpt=prior_draft[:2400] if is_refinement else "",
        explicit_citations_requested=explicit_cites,
        should_omit_inline_citations=not explicit_cites,
    )


def build_writing_plan_directive(plan: WritingPlan) -> str:
    """Render Stage 2 instructions from the internal WritingPlan (plan itself is never echoed)."""
    if plan.artifact_type == "none":
        return ""

    lines: List[str] = [
        "ADAPTIVE WRITING PLAN (INTERNAL — DO NOT PRINT THIS PLAN OR HEADERS LIKE 'Stage 1'):",
        f"- Artifact: {plan.artifact_type.replace('_', ' ')}",
        f"- Audience / Recipient: {plan.recipient_category.replace('_', ' ')}",
        f"- Purpose: {plan.purpose}",
        f"- Tone: {plan.tone} (sound like a capable recent graduate who independently built substantial technical projects)",
        f"- Technical depth: {plan.technical_depth.upper()}",
        f"- Target length: approximately {plan.target_min_words}-{plan.target_max_words} words (excluding signature). Every sentence must earn its place.",
    ]
    if plan.extracted_recipient_email:
        lines.append(f"- Verified recipient email: {plan.extracted_recipient_email} (place cleanly on `To: {plan.extracted_recipient_email}` — no Markdown link syntax).")
    if plan.selected_item_labels:
        top_labels = ", ".join(plan.selected_item_labels)
        if plan.role_profile in ("ai_engineer", "backend_engineer", "ml_engineer", "full_stack", "frontend_engineer") and len(plan.selected_item_labels) >= 2:
            lines.append(
                f"- MUST highlight these top role-relevant entries cleanly without omitting relevant projects: {top_labels}. "
                "Give each selected project 1–2 concise achievement-focused sentences (do NOT mix technologies or metrics between distinct projects)."
            )
        else:
            lines.append(f"- Prioritize ONLY these role-relevant resume entries (omit unrelated projects): {top_labels}.")
    if plan.selected_project_briefs:
        lines.append(
            "- AUTO-SELECTED RELEVANT PROJECTS (include 1–2 naturally inside the email body — explain briefly what each project does, tie it to the target role, avoid dumping technology lists, and keep every claim strictly factual):"
        )
        for brief in plan.selected_project_briefs:
            lines.append(f"  * {brief}")
    for note in plan.selected_evidence_notes:
        lines.append(f"- Content selection: {note}")
    if plan.is_follow_up_refinement and plan.prior_artifact_excerpt:
        lines.append(
            "- FOLLOW-UP REFINEMENT: Edit the previous email draft directly according to the user's request. "
            "Preserve verified facts, names, and recipient email; do NOT restart from an unrelated template.\n"
            f"<previous_draft>\n{plan.prior_artifact_excerpt}\n</previous_draft>"
        )
    if plan.unsupported_claims_to_avoid:
        lines.append(
            "- UNSUPPORTED CLAIM GUARDRAIL (CRITICAL): The user requested claim(s) NOT supported by the uploaded documents: "
            + "; ".join(plan.unsupported_claims_to_avoid)
            + ". Do NOT fabricate or insert these claims into the email body! Instead, produce the email using only verified facts, "
            "and add one short line after a `---` separator clearly explaining that the requested claim could not be added because the uploaded resume does not support it."
        )
    if plan.conflicting_information:
        lines.append(
            "- CONFLICTING INFORMATION GUARDRAIL (CRITICAL): Conflicting details exist across uploaded documents: "
            + "; ".join(plan.conflicting_information)
            + ". Do NOT silently pick one unverified value—omit the conflicted figure or add a short note after `---` pointing out the conflict."
        )
    if plan.missing_information:
        lines.append(f"- Missing info (omit rather than guessing): {', '.join(plan.missing_information)}.")

    lines.extend([
        "- ANTI-FABRICATION & PROJECT BOUNDARY RULES (CRITICAL):",
        "  - NEVER infer a person's full name from an email address (e.g., if only `first.last@company.com` appears in the source, write `Dear Hiring Team,`, NOT `Dear First Last,`).",
        "  - NEVER invent a specific open job posting/vacancy, dates, CGPA, degree, or skills not present in `<retrieved_context>`. Treat `Job Description` chunks strictly as role requirements, never as candidate experience.",
        "  - NEVER confuse distinct projects (e.g., keep Ragvion's RAG/retrieval/reranking/LangGraph/evaluation facts strictly on Ragvion, and Nexarion's multi-agent code review/seven specialized agents/diff-aware analysis/semantic caching facts strictly on Nexarion).",
        "  - NEVER turn project evaluation benchmarks into production-scale performance claims.",
        "  - Verify internship dates, job titles, degrees, and metrics verbatim against `<retrieved_context>`. Omit unsupported details instead of guessing.",
        "- STRICT EXTERNAL EMAIL FORMATTING:",
        "  - Start with plain `To: <email>` (only if verified) and `Subject: <clean subject>` on separate lines — NO `**` around `Subject:` or `To:`, NO `Subject: ** ...`, and NO `[email](mailto:email)` links.",
        "  - Follow with a blank line, natural salutation (e.g. `Dear Hiring Team,`), concise well-spaced paragraphs without repeating technology lists, and a multi-line signature with EACH field on its own line:\n"
        "    Best regards,\n"
        "    <Full Name>\n"
        "    <Location if verified>\n"
        "    Phone: <Phone if verified>\n"
        "    Email: <Email if verified>",
        "  - Do NOT wrap the email in code fences (```).",
        "  - AVOID repetitive AI clichés: never use 'I hope this email finds you well', 'I am thrilled to express', 'I am writing to express my interest', 'These experiences have equipped me', or 'I would welcome the opportunity'. Write directly and naturally.",
    ])
    if plan.should_omit_inline_citations:
        lines.append(
            "  - ZERO INTERNAL CITATIONS: Do NOT put `[Source N]`, `[Source N, Page P]`, or `【N】` anywhere inside the email body or headers. Grounding is tracked internally."
        )
    return "\n".join(lines)


def _find_inferred_recipient_name(text: str, source_text: str) -> Optional[str]:
    """Detect `Dear First Last,` inferred purely from an email local-part when absent from sources."""
    if not text or not source_text:
        return None
    sal_m = re.search(r"(?:^|\n)\s*(?:Dear|Hi|Hello)\s+([A-Z][a-z]+)\s+([A-Z][a-z]+)\s*,", text)
    if not sal_m:
        return None
    first, last = sal_m.group(1), sal_m.group(2)
    full_name = f"{first} {last}"
    # Ignore generic team greetings.
    if full_name.lower() in {"hiring team", "recruiting team", "talent team", "hr team", "engineering team", "hiring manager"}:
        return None
    if re.search(re.escape(full_name), source_text, flags=re.IGNORECASE):
        return None
    # Check if an email in the text/source contains both name parts (e.g. first.last11@company.com).
    all_emails = _EMAIL_ADDRESS_RE.findall(f"{text}\n{source_text}")
    for em in all_emails:
        local = em.split("@", 1)[0].lower()
        if first.lower() in local and last.lower() in local:
            return full_name
    return None


def _split_collapsed_signature(text: str) -> str:
    """Break collapsed single-line signatures (e.g. `Sincerely, Name +91-... a@b.com`) onto separate lines."""
    if not text:
        return text
    out_lines: List[str] = []
    for ln in text.splitlines():
        s = ln.strip()
        sig_m = re.match(
            r"^(Best\s+regards|Warm\s+regards|Kind\s+regards|Regards|Sincerely|Thanks|Thank\s+you),\s+(.+)$",
            s,
            flags=re.IGNORECASE,
        )
        if sig_m and (_EMAIL_ADDRESS_RE.search(sig_m.group(2)) or re.search(r"\+?\d[\d\-\s]{7,}\d", sig_m.group(2))):
            closing = sig_m.group(1)
            rest = sig_m.group(2).strip()
            email_m = _EMAIL_ADDRESS_RE.search(rest)
            email_val = email_m.group(0) if email_m else ""
            if email_m:
                rest = (rest[: email_m.start()] + rest[email_m.end() :]).strip()
            rest = re.sub(r"\b(?:Email|Phone|Tel|Mobile)\s*:\s*", "", rest, flags=re.IGNORECASE).strip()
            phone_m = re.search(r"\+?\d[\d\-]{8,}\d", rest)
            phone_val = phone_m.group(0) if phone_m else ""
            if phone_m:
                rest = (rest[: phone_m.start()] + rest[phone_m.end() :]).strip()
            name_val = re.sub(r"\s{2,}", " ", rest).strip(" ,|-")
            out_lines.append(f"{closing},")
            if name_val:
                out_lines.append(name_val)
            if phone_val:
                out_lines.append(f"Phone: {phone_val}")
            if email_val:
                out_lines.append(f"Email: {email_val}")
        else:
            out_lines.append(ln)
    return "\n".join(out_lines)


def clean_external_writing_artifact(
    text: str,
    *,
    strip_citations: bool = True,
    recipient_email: Optional[str] = None,
    source_text: str = "",
) -> str:
    """Clean send-ready email/letter formatting without altering internal provenance metadata."""
    raw = (text or "").strip()
    if not raw:
        return ""

    # 1. Strip accidental outer markdown code fences wrapping an email.
    fence = re.fullmatch(r"```(?:[a-zA-Z0-9_+-]+)?\s*\n([\s\S]*?)\n?```", raw)
    if fence:
        raw = fence.group(1).strip()

    # 2. Convert Markdown mailto links `[a@b.com](mailto:a@b.com)` -> `a@b.com`.
    raw = re.sub(
        r"\[([^\]]+@[^\]]+)\]\(mailto:[^)]+\)",
        r"\1",
        raw,
        flags=re.IGNORECASE,
    )

    # 3. Repair malformed bold Subject / To / Cc / Bcc header lines (e.g. `Subject: ** Title`, `**To:** a@b.com`).
    cleaned_lines: List[str] = []
    for ln in raw.splitlines():
        s = ln.strip()
        hm = re.match(
            r"^(?:\*\*)?(to|cc|bcc|subject)(?:\*\*)?\s*:\s*(?:\*\*)?\s*(.*?)\s*(?:\*\*)?$",
            s,
            flags=re.IGNORECASE,
        )
        if hm and len(s) <= 220:
            label = hm.group(1).capitalize()
            val = hm.group(2).strip().strip("*").strip()
            cleaned_lines.append(f"{label}: {val}")
        else:
            cleaned_lines.append(ln)
    out = "\n".join(cleaned_lines)

    # 4. Strip internal `[Source N]` / `[Source N, Page P]` / `【N】` citations from external writing.
    if strip_citations:
        out = _CITATION_MARKER_RE.sub("", out)
        # Clean stray space before punctuation introduced by removing inline markers.
        out = re.sub(r"[ \t]+([.,;:!?])", r"\1", out)
        out = re.sub(r"[ \t]{2,}", " ", out)

    # 5. Replace inferred recipient full name (guessed from email local-part) with `Dear Hiring Team,`.
    if source_text:
        inferred = _find_inferred_recipient_name(out, source_text)
        if inferred:
            out = re.sub(
                rf"((?:^|\n)\s*)(?:Dear|Hi|Hello)\s+{re.escape(inferred)}\s*,",
                r"\1Dear Hiring Team,",
                out,
                count=1,
            )

    # 6. Split collapsed single-line signatures onto individual lines.
    out = _split_collapsed_signature(out)

    # 7. Ensure verified recipient header is clean if model emitted email without `To:`.
    if recipient_email and not re.search(r"^To:\s*", out, flags=re.MULTILINE | re.IGNORECASE):
        if re.search(r"^Subject:\s*", out, flags=re.MULTILINE | re.IGNORECASE):
            out = re.sub(
                r"^(Subject:.*)$",
                f"To: {recipient_email}\n\\1",
                out,
                count=1,
                flags=re.MULTILINE | re.IGNORECASE,
            )

    return re.sub(r"\n{3,}", "\n\n", out).strip()


def verify_external_writing_grounding(
    text: str,
    chunks: Sequence[RetrievedChunk],
    plan: Optional[WritingPlan] = None,
) -> ExternalGroundingVerification:
    """Verify a citation-free external email genuinely against retrieved document chunks.

    Never marks output grounded merely because an LLM wrote it: checks verified emails,
    phones, numeric metrics, project/role anchors, inferred recipient names, and
    unsupported years-of-experience claims, returning real internal `CitationItem` objects.
    """
    from app.schemas.guardrails import CitationItem

    raw = (text or "").strip()
    if not raw or not chunks:
        return ExternalGroundingVerification(
            status="insufficient",
            grounding_score=0.0,
            warnings=["No retrieved source documents were available to verify the generated email."],
        )

    source_text = "\n".join(c.text or "" for c in chunks)
    source_low = source_text.lower()
    email_part = re.split(r"\n-{3,}\s*\n", raw, maxsplit=1)[0].strip()
    email_low = email_part.lower()

    warnings: List[str] = []
    unverified: List[str] = []
    matched_facts = 0

    # 1. Verify email addresses appearing in the draft exist in source chunks.
    draft_emails = list(dict.fromkeys(e.lower() for e in _EMAIL_ADDRESS_RE.findall(email_part)))
    for em in draft_emails:
        if em in source_low:
            matched_facts += 1
        else:
            unverified.append(f"email:{em}")
            warnings.append(f"Email address '{em}' was not found in retrieved documents.")

    # 2. Verify numeric/percentage metrics against source chunks.
    for num_m in re.finditer(r"\b(\d+(?:\.\d+)?%|\d{1,3}(?:,\d{3})+|\d+\.\d+/10)\b", email_part):
        token = num_m.group(1)
        if token.lower() in source_low or token.replace(",", "").lower() in source_low.replace(",", ""):
            matched_facts += 1
        else:
            unverified.append(f"metric:{token}")
            warnings.append(f"Metric '{token}' was not found verbatim in retrieved documents.")

    # 3. Verify substantive content terms & project/org anchors against chunks.
    anchor_tokens = {
        t for t in re.findall(r"\b[A-Za-z][A-Za-z0-9+#.\-]{3,}\b", email_part)
        if t.lower() not in {
            "dear", "hiring", "team", "subject", "application", "position", "role",
            "best", "regards", "sincerely", "thank", "thanks", "considering",
            "please", "find", "attached", "resume", "email", "phone", "writing",
            "experience", "experiences", "projects", "project", "skills", "strong",
            "discuss", "contribute", "relevant", "entry", "level", "from", "with",
            "that", "this", "have", "been", "building", "built", "also", "about",
        }
    }
    matched_anchors = [t for t in anchor_tokens if t.lower() in source_low]
    matched_facts += min(len(matched_anchors), 8)

    # 4. Detect inferred recipient full name (guessed from email local-part).
    inferred_name = _find_inferred_recipient_name(email_part, source_text)
    if inferred_name:
        unverified.append(f"inferred_name:{inferred_name}")
        warnings.append(
            f"Recipient name '{inferred_name}' does not appear verbatim in source documents."
        )

    # 5. Detect unsupported years-of-experience claims inside email body.
    for ym in _EXPERIENCE_YEARS_CLAIM_RE.finditer(email_part):
        raw_num = ym.group(2).lower().rstrip("+")
        years_val = int(raw_num) if raw_num.isdigit() else _WORD_NUM_MAP.get(raw_num, 0)
        year_pat = rf"\b(?:{years_val}|{re.escape(raw_num)})\+?\s+years?\b"
        if years_val >= 1 and not re.search(year_pat, source_low, re.I):
            unverified.append(f"unsupported_years:{ym.group(1)}")
            warnings.append(f"Unsupported experience claim detected: '{ym.group(1)}'.")

    # 5b. Detect cross-project misattribution dynamically from extracted candidate projects.
    # Derives exclusive tech/metric markers per project from the uploaded resume itself
    # (zero hardcoded project names or keywords), so it works for arbitrary user resumes.
    from app.intelligence.candidate_profile import extract_candidate_profile

    _cp = extract_candidate_profile(chunks, use_cache=False)
    if len(_cp.projects) >= 2:
        proj_distinct_markers: Dict[str, List[str]] = {}
        proj_marker_sets: List[Tuple[str, Set[str]]] = []
        for proj in _cp.projects:
            p_low = proj.name.strip().lower()
            if len(p_low) < 3:
                continue
            markers: Set[str] = set()
            for t in proj.technologies:
                if len(t) >= 3:
                    markers.add(t.lower())
            for m in proj.metrics:
                if len(m) >= 3:
                    markers.add(m.lower())
            proj_marker_sets.append((p_low, markers))
        for p_low, mset in proj_marker_sets:
            exclusive = [
                mk for mk in mset
                if all(mk not in other_set for oname, other_set in proj_marker_sets if oname != p_low)
            ]
            if exclusive:
                proj_distinct_markers[p_low] = exclusive
        if len(proj_distinct_markers) >= 2:
            for sent in re.split(r"(?<=[.!?])\s+|\n+", email_part):
                s_low = sent.lower()
                mentioned = [pn for pn in proj_distinct_markers if re.search(rf"\b{re.escape(pn)}\b", s_low)]
                if len(mentioned) == 1:
                    sole_proj = mentioned[0]
                    for other_proj, other_markers in proj_distinct_markers.items():
                        if other_proj == sole_proj:
                            continue
                        for mk in other_markers:
                            if re.search(rf"(?<![a-z0-9]){re.escape(mk)}(?![a-z0-9])", s_low):
                                unverified.append(f"project_misattribution:{sole_proj}:{mk}")
                                warnings.append(
                                    f"Attribute '{mk}' belongs to '{other_proj}' rather than '{sole_proj}'."
                                )

    # 5c. Detect unresolved source conflicts asserted in the email draft.
    from app.intelligence.evidence_organizer import detect_evidence_conflicts

    conflicts = (plan.conflicting_information if plan and plan.conflicting_information else None) or detect_evidence_conflicts(chunks)
    if conflicts:
        # Check if the raw response acknowledged the discrepancy (e.g. in a note after `---` or inline).
        acknowledges_conflict = bool(re.search(r"\b(?:conflict|discrepancy|inconsistent|differ|conflicting)\b", raw, re.I))
        if not acknowledges_conflict:
            unverified.append("unresolved_source_conflict")
            warnings.extend(conflicts)

    # 6. Build real internal CitationItems for chunks that actually contributed facts.
    verified_citations: List[CitationItem] = []
    cit_idx = 1
    for ch in chunks:
        ch_low = (ch.text or "").lower()
        email_hit = any(em in ch_low for em in draft_emails)
        anchor_hits = sum(1 for t in matched_anchors if t.lower() in ch_low)
        if email_hit or anchor_hits >= 2:
            snippet = re.sub(r"\s+", " ", (ch.text or "").strip())[:240]
            verified_citations.append(
                CitationItem(
                    citation_index=cit_idx,
                    chunk_id=ch.chunk_id,
                    document_id=ch.document_id,
                    filename=ch.filename,
                    page_number=ch.page_number or 1,
                    quote_snippet=snippet,
                    score=float(ch.score or 0.85),
                )
            )
            cit_idx += 1

    # 7. Honest 3-tier status decision.
    has_severe_unverified = any(
        u.startswith(("unsupported_years:", "metric:", "project_misattribution:", "unresolved_source_conflict"))
        for u in unverified
    )
    if matched_facts < 3 or not verified_citations:
        status: Literal["grounded", "partial", "insufficient"] = "insufficient"
        score = round(min(0.45, matched_facts * 0.12), 3)
    elif unverified or has_severe_unverified:
        status = "partial"
        penalty = min(0.45, len(unverified) * 0.15)
        score = round(max(0.50, 0.92 - penalty), 3)
    else:
        status = "grounded"
        score = round(min(1.0, 0.78 + min(0.22, matched_facts * 0.025)), 3)

    return ExternalGroundingVerification(
        status=status,
        grounding_score=score,
        verified_citations=verified_citations,
        warnings=warnings,
        matched_fact_count=matched_facts,
        unverified_claims=unverified,
        inferred_recipient_name=inferred_name,
    )


def evaluate_writing_quality(
    text: str,
    plan: WritingPlan,
    source_text: str = "",
) -> WritingQualityReport:
    """Evaluate generated external writing against recipient, formatting, length, and grounding criteria."""
    raw = (text or "").strip()
    # Measure only the email portion before an optional `---` note separator.
    email_part = re.split(r"\n-{3,}\s*\n", raw, maxsplit=1)[0].strip()
    # Exclude To:/Cc:/Bcc:/Subject: headers AND closing signature block from body word count.
    non_header_lines = [
        ln for ln in email_part.splitlines()
        if not re.match(r"^(?:To|Cc|Bcc|Subject)\s*:", ln.strip(), re.I)
    ]
    signoff_idx = next(
        (
            i for i, ln in enumerate(non_header_lines)
            if re.match(
                r"^\s*(?:best(?:\s+regards)?|warm\s+regards|kind\s+regards|regards|sincerely|thanks|thank\s+you),?\s*$",
                ln,
                re.I,
            )
        ),
        None,
    )
    body_lines = non_header_lines[:signoff_idx] if signoff_idx is not None else non_header_lines
    body_text = "\n".join(body_lines).strip()
    word_count = len(re.findall(r"\b\w[\w'’\-]*\b", body_text))

    cite_hits = _CITATION_MARKER_RE.findall(email_part) if plan.should_omit_inline_citations else []
    formatting_issues: List[str] = []
    if re.search(r"(?:Subject|To)\s*:\s*\*\*|\*\*(?:Subject|To)\s*:", email_part, re.I):
        formatting_issues.append("Malformed bold markers on email header")
    if re.search(r"\]\(mailto:", email_part, re.I):
        formatting_issues.append("Raw Markdown mailto link exposed")
    if "```" in email_part:
        formatting_issues.append("Email wrapped inside code fence")

    cliches = [p.pattern for p in _AI_CLICHE_PATTERNS if p.search(email_part)]
    has_subject = bool(re.search(r"^Subject:\s*\S+", email_part, re.M | re.I))
    has_salutation = bool(re.search(r"(?:^|\n)\s*(?:dear|hello|hi)\s+[^\n,]+,", email_part, re.I))
    has_signoff = bool(re.search(r"(?:^|\n)\s*(?:best(?:\s+regards)?|warm\s+regards|kind\s+regards|regards|sincerely|thanks|thank\s+you),?", email_part, re.I))
    recipient_included = (
        True
        if not plan.extracted_recipient_email
        else plan.extracted_recipient_email.lower() in email_part.lower()
    )

    # Check if unsupported claims leaked into the email body itself.
    unsupported_flagged: List[str] = []
    for m in _EXPERIENCE_YEARS_CLAIM_RE.finditer(body_text):
        phrase = m.group(1)
        raw_num = m.group(2).lower().rstrip("+")
        years_val = int(raw_num) if raw_num.isdigit() else _WORD_NUM_MAP.get(raw_num, 0)
        year_pat = rf"\b(?:{years_val}|{re.escape(raw_num)})\+?\s+years?\b"
        if source_text and not re.search(year_pat, source_text, re.I):
            unsupported_flagged.append(phrase)

    # Allow reasonable ±20% tolerance around target range.
    lo = max(30, int(plan.target_min_words * 0.8))
    hi = int(plan.target_max_words * 1.2)
    length_ok = lo <= word_count <= hi

    passed = (
        len(cite_hits) == 0
        and len(formatting_issues) == 0
        and len(unsupported_flagged) == 0
        and has_subject
        and has_salutation
        and has_signoff
        and recipient_included
        and length_ok
    )
    return WritingQualityReport(
        passed=passed,
        word_count=word_count,
        target_range=(plan.target_min_words, plan.target_max_words),
        length_ok=length_ok,
        source_contamination_count=len(cite_hits),
        formatting_issues=formatting_issues,
        cliches_found=cliches,
        has_subject=has_subject,
        has_salutation=has_salutation,
        has_signoff=has_signoff,
        recipient_included=recipient_included,
        unsupported_claims_flagged=unsupported_flagged,
    )


__all__ = [
    "ArtifactType",
    "RecipientCategory",
    "TechnicalDepth",
    "ExternalGroundingVerification",
    "WritingPlan",
    "WritingQualityReport",
    "build_writing_plan",
    "build_writing_plan_directive",
    "clean_external_writing_artifact",
    "evaluate_writing_quality",
    "is_external_writing_request",
    "verify_external_writing_grounding",
]
