"""Intent-Aware Semantic Evidence Organization & Section-Scoped Retrieval.

Solves a core RAG failure on structured documents (resumes, reports, specs, CVs):
1. Plain-text PDFs often omit Markdown `#` headers, causing retrieved chunks to lose
   their owning section (`Projects` vs `Experience`/`Internships` vs `Education`).
2. Small top-K fragment retrieval splits multi-bullet entries apart or mixes
   internship bullets with personal projects, prompting LLMs to render raw chunk
   tables instead of coherent, synthesized answers.

This module provides:
- Lightweight, deterministic intent classification for structured document questions
  (project lists/descriptions, internships, technologies, achievements/metrics,
  project comparisons, and application/outreach emails).
- Dynamic section heading propagation across ordered document chunks (works on
  both newly ingested and already-indexed production documents).
- Tenant-isolated, bounded section-evidence expansion via `BM25Index.get_chunks_for_user`.
- Compact `<semantic_evidence_map>` guidance directing the LLM on semantic separation,
  presentation format, deduplication, and strict source attribution.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Dict, List, Literal, Optional, Sequence, Set, Tuple

from app.retrieval.sparse_bm25 import BM25Index
from app.schemas.chat import RetrievedChunk
from app.schemas.document import TextChunk

SemanticSection = Literal[
    "projects",
    "internships",
    "experience",
    "skills",
    "education",
    "certifications",
    "achievements",
    "contact",
    "summary",
    "general",
]

StructuredDocIntent = Literal[
    "project_list",
    "project_detail",
    "internship_list",
    "experience_list",
    "technology_by_project",
    "achievements",
    "project_comparison",
    "application_email",
    "education_list",
    "certifications_list",
    "skills_list",
    "none",
]

_SECTION_HEADING_RULES: Tuple[Tuple[re.Pattern[str], SemanticSection], ...] = (
    (re.compile(r"^(?:professional\s+summary|executive\s+summary|summary|objective|profile|about(?:\s+me)?)\s*:?$", re.I), "summary"),
    (re.compile(r"^(?:technical\s+skills|core\s+competencies|skills(?:\s*&\s*tools)?|technologies|tech\s+stack)\s*:?$", re.I), "skills"),
    (re.compile(r"^(?:academic\s+|personal\s+|key\s+|selected\s+|featured\s+)?projects?\s*:?$", re.I), "projects"),
    (re.compile(r"^internships?\s*:?$", re.I), "internships"),
    (re.compile(r"^(?:(?:work\s+|professional\s+|industry\s+|relevant\s+)?experience|employment(?:\s+history)?)\s*:?$", re.I), "experience"),
    (re.compile(r"^(?:education|academic\s+background)\s*:?$", re.I), "education"),
    (re.compile(r"^(?:certifications?|licenses?(?:\s*&\s*certifications?)?|courses?)\s*:?$", re.I), "certifications"),
    (re.compile(r"^(?:achievements?|accomplishments?|honors?(?:\s*&\s*awards?)?|awards?|recognition)\s*:?$", re.I), "achievements"),
    (re.compile(r"^contact(?:\s+information)?\s*:?$", re.I), "contact"),
)

_SECTION_LABELS: Dict[SemanticSection, str] = {
    "projects": "Projects",
    "internships": "Internships",
    "experience": "Experience / Internships",
    "skills": "Technical Skills",
    "education": "Education",
    "certifications": "Certifications",
    "achievements": "Achievements",
    "contact": "Contact Information",
    "summary": "Professional Summary",
    "general": "General",
}

_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}")
_METRIC_RE = re.compile(r"\b\d+(?:\.\d+)?\s*(?:%|k\b|x\b|ms\b|s\b|seconds?\b|minutes?\b|prs?\b|images?\b|samples?\b|checks?\b|tests?\b|agents?\b|findings?\b)", re.I)

_INTENT_APPLICATION_EMAIL_RE = re.compile(
    r"\b(?:write|draft|compose|generate|create|prepare|send)\b[^\n]{0,55}\b(?:email|mail|cover\s+letter|outreach|follow[- ]?up\s+(?:email|note|message)|referral\s+(?:email|request|message)|application\s+(?:email|letter|note|message))\b|"
    r"\b(?:make\s+(?:it|the\s+(?:previous\s+|above\s+|last\s+)?(?:\w+\s+){0,2}(?:email|draft|letter))\s+(?:shorter|longer|more\s+natural|more\s+concise|more\s+confident|less\s+technical|more\s+technical|more\s+suitable)|reduce\s+(?:the\s+)?technical\s+details?|focus\s+more\s+on\b|add\s+[^\n]{0,80}\s+to\s+(?:my|the)\s+(?:previous\s+|last\s+)?email\b)",
    re.I,
)
_INTENT_COMPARE_PROJECTS_RE = re.compile(
    r"\b(?:compare|comparison|difference(?:s)?\s+between|versus|vs\.?|contrast)\b[^\n]{0,50}\bprojects?\b",
    re.I,
)
_INTENT_TECH_BY_PROJECT_RE = re.compile(
    r"\b(?:technolog(?:y|ies)|tech\s+stack|tools?|frameworks?|languages?|stack)\b[^\n]{0,50}\b(?:used|in|for|per|each|project|projects|experience|resume|cv|did\s+i\s+use)\b",
    re.I,
)
_INTENT_INTERNSHIPS_RE = re.compile(
    r"\binternships?\b|\bintern\s+(?:roles?|experience|positions?)\b",
    re.I,
)
_INTENT_EXPERIENCE_RE = re.compile(
    r"\b(?:work|professional|previous|industry)?\s*experience\b|\bjobs?\b|\bemployment\b",
    re.I,
)
_INTENT_ACHIEVEMENTS_RE = re.compile(
    r"\b(?:achievements?|accomplishments?|metrics?|results?|impact|awards?|honors?|numbers?)\b",
    re.I,
)
_INTENT_PROJECT_DETAIL_RE = re.compile(
    r"\b(?:describe|explain|detail|break\s+down|elaborate\s+on|walk\s+through)\b[^\n]{0,40}\bprojects?\b",
    re.I,
)
_INTENT_PROJECT_LIST_RE = re.compile(
    r"\bprojects?\b",
    re.I,
)
_INTENT_EDUCATION_RE = re.compile(
    r"\b(?:education|degree|cgpa|gpa|university|college|b\.?tech|graduation)\b",
    re.I,
)
_INTENT_CERTIFICATIONS_RE = re.compile(
    r"\b(?:certifications?|certificates?|courses?|licenses?)\b",
    re.I,
)
_INTENT_SKILLS_RE = re.compile(
    r"\b(?:technical\s+)?skills?\b|\btech\s+stack\b|\bproficienc(?:y|ies)\b",
    re.I,
)
_DOCUMENT_CONTEXT_HINT_RE = re.compile(
    r"\b(?:my|resume|cv|profile|portfolio|document|pdf|uploaded|file|mentioned|listed|completed|did\s+i)\b",
    re.I,
)


@dataclass
class DocumentSectionPlan:
    """Semantic intent and section selection plan for structured documents."""

    intent: StructuredDocIntent = "none"
    target_sections: Tuple[SemanticSection, ...] = ()
    excluded_sections: Tuple[SemanticSection, ...] = ()
    preferred_format: Literal["numbered_sections", "bullets", "comparison_table", "email_draft", "prose"] = "prose"
    include_header_contact: bool = False


def classify_document_intent(query: str) -> DocumentSectionPlan:
    """Classify structured profile/resume/report questions without hardcoding document names."""
    q = (query or "").strip()
    if not q:
        return DocumentSectionPlan()

    has_doc_hint = bool(_DOCUMENT_CONTEXT_HINT_RE.search(q))
    mentions_projects = bool(_INTENT_PROJECT_LIST_RE.search(q))
    mentions_internships = bool(_INTENT_INTERNSHIPS_RE.search(q))
    mentions_experience = bool(_INTENT_EXPERIENCE_RE.search(q))
    mentions_achievements = bool(_INTENT_ACHIEVEMENTS_RE.search(q))
    mentions_compare = bool(_INTENT_COMPARE_PROJECTS_RE.search(q))
    mentions_tech = bool(_INTENT_TECH_BY_PROJECT_RE.search(q))
    mentions_email = bool(_INTENT_APPLICATION_EMAIL_RE.search(q))

    # Avoid hijacking generic coding/conceptual questions that lack personal/doc context.
    if not (has_doc_hint or mentions_email or mentions_internships or mentions_compare or mentions_achievements):
        if mentions_projects and re.search(r"\b(?:what|which|list|describe|show|summarize|explain|detail)\s+(?:(?:the|each|every|all|my)\s+)?projects?\b", q, re.I):
            pass
        else:
            return DocumentSectionPlan()

    if mentions_email:
        return DocumentSectionPlan(
            intent="application_email",
            target_sections=("contact", "summary", "projects", "internships", "experience", "skills", "education"),
            preferred_format="email_draft",
            include_header_contact=True,
        )
    if mentions_compare and mentions_projects:
        return DocumentSectionPlan(
            intent="project_comparison",
            target_sections=("projects",),
            excluded_sections=("internships", "experience"),
            preferred_format="comparison_table",
        )
    if mentions_tech and (mentions_projects or has_doc_hint):
        targets: Tuple[SemanticSection, ...] = (
            ("projects", "skills")
            if mentions_projects and not (mentions_internships or mentions_experience)
            else ("projects", "skills", "internships", "experience")
        )
        return DocumentSectionPlan(
            intent="technology_by_project",
            target_sections=targets,
            preferred_format="bullets",
        )
    if mentions_achievements:
        return DocumentSectionPlan(
            intent="achievements",
            target_sections=("achievements", "projects", "internships", "experience", "certifications"),
            preferred_format="bullets",
        )
    if mentions_internships and not mentions_projects:
        return DocumentSectionPlan(
            intent="internship_list",
            target_sections=("internships", "experience"),
            excluded_sections=("projects",),
            preferred_format="bullets",
        )
    if mentions_experience and not mentions_projects:
        return DocumentSectionPlan(
            intent="experience_list",
            target_sections=("experience", "internships"),
            excluded_sections=("projects",),
            preferred_format="bullets",
        )
    if mentions_projects and mentions_internships:
        return DocumentSectionPlan(
            intent="project_detail",
            target_sections=("projects", "internships", "experience"),
            preferred_format="numbered_sections",
        )
    if _INTENT_PROJECT_DETAIL_RE.search(q):
        return DocumentSectionPlan(
            intent="project_detail",
            target_sections=("projects",),
            excluded_sections=("internships", "experience"),
            preferred_format="numbered_sections",
        )
    if mentions_projects:
        return DocumentSectionPlan(
            intent="project_list",
            target_sections=("projects",),
            excluded_sections=("internships", "experience"),
            preferred_format="numbered_sections",
        )
    if _INTENT_EDUCATION_RE.search(q) and has_doc_hint:
        return DocumentSectionPlan(
            intent="education_list",
            target_sections=("education",),
            preferred_format="bullets",
        )
    if _INTENT_CERTIFICATIONS_RE.search(q) and has_doc_hint:
        return DocumentSectionPlan(
            intent="certifications_list",
            target_sections=("certifications",),
            preferred_format="bullets",
        )
    if _INTENT_SKILLS_RE.search(q) and has_doc_hint:
        return DocumentSectionPlan(
            intent="skills_list",
            target_sections=("skills", "projects"),
            preferred_format="bullets",
        )
    return DocumentSectionPlan()


def _match_heading_line(line: str) -> Optional[SemanticSection]:
    """Match a standalone line (or Markdown heading) to a canonical semantic section."""
    cleaned = re.sub(r"^#{1,6}\s+", "", (line or "").strip()).strip()
    if not cleaned or len(cleaned) > 48:
        return None
    for pat, section in _SECTION_HEADING_RULES:
        if pat.match(cleaned):
            return section
    return None


def _split_chunk_by_sections(
    text: str,
    starting_section: SemanticSection,
) -> Tuple[List[Tuple[SemanticSection, str]], SemanticSection]:
    """Partition a chunk's lines by section headings, tracking the active section onward."""
    lines = (text or "").splitlines()
    if not lines:
        return [], starting_section

    segments: List[Tuple[SemanticSection, List[str]]] = []
    cur_section = starting_section
    cur_lines: List[str] = []

    for ln in lines:
        matched = _match_heading_line(ln)
        if matched is not None:
            if cur_lines:
                body = "\n".join(cur_lines).strip()
                if body:
                    segments.append((cur_section, [body]))
                cur_lines = []
            cur_section = matched
            cur_lines.append(ln)
        else:
            cur_lines.append(ln)

    if cur_lines:
        body = "\n".join(cur_lines).strip()
        if body:
            segments.append((cur_section, [body]))

    # Reclassify Experience lines explicitly describing internships when appropriate.
    normalized: List[Tuple[SemanticSection, str]] = []
    for sec, parts in segments:
        body = "\n".join(parts).strip()
        if sec == "experience" and re.search(r"\bintern(?:ship)?\b", body, re.I):
            normalized.append(("internships", body))
        else:
            normalized.append((sec, body))
    return normalized, cur_section


def _is_structured_profile_document(ordered_chunks: Sequence[TextChunk]) -> bool:
    """Return True when ordered document chunks contain >= 2 distinct resume/profile sections."""
    seen_sections: Set[SemanticSection] = set()
    for ch in ordered_chunks:
        for ln in (ch.text or "").splitlines():
            sec = _match_heading_line(ln)
            if sec is not None and sec not in ("general", "contact"):
                seen_sections.add(sec)
                if len(seen_sections) >= 2:
                    return True
    return False


def _canonical_section_from_breadcrumb(breadcrumb: str) -> Optional[SemanticSection]:
    if not breadcrumb:
        return None
    last = breadcrumb.split(">")[-1].strip()
    return _match_heading_line(last)


def _dedupe_overlapping_lines(chunks: List[RetrievedChunk]) -> List[RetrievedChunk]:
    """Trim exact duplicated leading overlap lines shared with the previous chunk from the same doc."""
    if len(chunks) < 2:
        return chunks
    out: List[RetrievedChunk] = [chunks[0]]
    for cur in chunks[1:]:
        prev = out[-1]
        if prev.document_id == cur.document_id and cur.chunk_index == prev.chunk_index + 1:
            prev_lines = [ln.strip() for ln in (prev.text or "").splitlines() if ln.strip()]
            cur_lines = (cur.text or "").splitlines()
            if prev_lines and cur_lines and cur_lines[0].strip() == prev_lines[-1]:
                trimmed = "\n".join(cur_lines[1:]).strip()
                if trimmed:
                    cur = cur.model_copy(update={"text": trimmed})
        out.append(cur)
    return out


def annotate_document_sections(ordered_chunks: Sequence[TextChunk]) -> List[Tuple[TextChunk, List[Tuple[SemanticSection, str]]]]:
    """Propagate active section headings across ordered chunks of a single document."""
    cur_section: SemanticSection = "general"
    annotated: List[Tuple[TextChunk, List[Tuple[SemanticSection, str]]]] = []
    for ch in ordered_chunks:
        if cur_section == "general":
            bc_sec = _canonical_section_from_breadcrumb(str((ch.metadata or {}).get("breadcrumb") or ""))
            if bc_sec is not None:
                cur_section = bc_sec
        segs, cur_section = _split_chunk_by_sections(ch.text or "", cur_section)
        # Heuristic contact tagging for header chunks containing email/phone before Summary.
        if segs and segs[0][0] == "general" and _EMAIL_RE.search(ch.text or ""):
            segs = [("contact", body) if sec == "general" else (sec, body) for sec, body in segs]
        annotated.append((ch, segs))
    return annotated


def _chunk_matches_targets(
    segs: List[Tuple[SemanticSection, str]],
    target_set: Set[SemanticSection],
    excluded_set: Set[SemanticSection],
) -> Tuple[bool, List[SemanticSection], str]:
    """Select only the text segments belonging to requested sections, stripping excluded noise."""
    kept_parts: List[str] = []
    kept_secs: List[SemanticSection] = []
    for sec, body in segs:
        if sec in excluded_set and sec not in target_set:
            continue
        if sec in target_set:
            kept_parts.append(body)
            if sec not in kept_secs:
                kept_secs.append(sec)
    if not kept_parts:
        return False, [], ""
    return True, kept_secs, "\n".join(kept_parts).strip()


def expand_section_evidence(
    bm25_index: Optional[BM25Index],
    *,
    query: str,
    retrieved_chunks: List[RetrievedChunk],
    user_id: Optional[str],
    workspace_id: Optional[str],
    document_id: Optional[str] = None,
    document_ids: Optional[List[str]] = None,
    max_chunks: int = 14,
) -> Tuple[List[RetrievedChunk], DocumentSectionPlan, bool]:
    """Expand & semantically filter structured document evidence for section-scoped queries.

    Returns `(chunks, plan, applied)`:
    - Strictly enforces `(user_id, workspace_id, document_id/document_ids)`.
    - Never dumps non-profile documents (e.g. HR directory PDFs) into the prompt.
    - Preserves unrelated chunks (e.g. HR contact rows) for cross-document application emails.
    """
    plan = classify_document_intent(query)
    if plan.intent == "none" or bm25_index is None or not user_id:
        return retrieved_chunks, plan, False

    allowed_ids: Optional[Set[str]] = None
    if document_id or document_ids:
        allowed_ids = {d for d in (document_ids or []) if d}
        if document_id:
            allowed_ids.add(document_id)

    all_user_chunks = bm25_index.get_chunks_for_user(
        user_id=user_id,
        allowed_doc_ids=allowed_ids,
        workspace_id=workspace_id,
    )
    if not all_user_chunks:
        return retrieved_chunks, plan, False

    by_doc: Dict[str, List[TextChunk]] = {}
    for ch in all_user_chunks:
        by_doc.setdefault(ch.document_id, []).append(ch)
    for doc_chunks in by_doc.values():
        doc_chunks.sort(key=lambda c: (int(c.page_number or 1), int(c.chunk_index or 0)))

    # Identify structured profile documents in scope (e.g., resumes, CVs, structured bios).
    profile_doc_ids: List[str] = [
        doc_id for doc_id, dchunks in by_doc.items()
        if len(dchunks) <= 40 and _is_structured_profile_document(dchunks)
    ]
    if not profile_doc_ids:
        return retrieved_chunks, plan, False

    target_set = set(plan.target_sections)
    excluded_set = set(plan.excluded_sections)
    expanded: List[RetrievedChunk] = []

    for doc_id in profile_doc_ids:
        annotated = annotate_document_sections(by_doc[doc_id])
        doc_hits = 0
        for ch, segs in annotated:
            matched, kept_secs, kept_text = _chunk_matches_targets(segs, target_set, excluded_set)
            if not matched or not kept_text:
                continue
            section_label = " / ".join(_SECTION_LABELS[s] for s in kept_secs)
            expanded.append(
                RetrievedChunk(
                    chunk_id=ch.chunk_id,
                    document_id=ch.document_id,
                    text=kept_text,
                    score=0.95,
                    dense_score=0.80,
                    filename=str((ch.metadata or {}).get("filename") or "document"),
                    page_number=ch.page_number,
                    chunk_index=ch.chunk_index,
                    retrieval_method="section_organized",
                    section=section_label,
                    final_rank=len(expanded) + 1,
                )
            )
            doc_hits += 1
            if len(expanded) >= max_chunks:
                break
        if len(expanded) >= max_chunks:
            break

    if not expanded:
        return retrieved_chunks, plan, False

    expanded = _dedupe_overlapping_lines(expanded)

    # For cross-document application emails, preserve relevant non-profile chunks (e.g. target HR contact).
    if plan.intent == "application_email":
        profile_set = set(profile_doc_ids)
        existing_ids = {c.chunk_id for c in expanded}
        for rc in retrieved_chunks:
            if rc.document_id in profile_set or rc.chunk_id in existing_ids:
                continue
            if _EMAIL_RE.search(rc.text or ""):
                expanded.append(rc.model_copy(update={"section": rc.section or "Contact Directory"}))
                existing_ids.add(rc.chunk_id)
                if len(expanded) >= max_chunks + 3:
                    break

    for idx, ch in enumerate(expanded, start=1):
        expanded[idx - 1] = ch.model_copy(update={"final_rank": idx})
    return expanded, plan, True


def build_semantic_evidence_brief(
    chunks: Sequence[RetrievedChunk],
    plan: DocumentSectionPlan,
) -> str:
    """Build concise semantic-organization & presentation directives for the LLM."""
    if plan.intent == "none" or not chunks:
        return ""

    present_sections: List[str] = []
    for ch in chunks:
        sec = (ch.section or "").strip()
        if sec and sec not in present_sections:
            present_sections.append(sec)

    lines: List[str] = ["SEMANTIC EVIDENCE ORGANIZATION (MANDATORY):"]
    if present_sections:
        lines.append(f"- Verified sections present in <retrieved_context>: {', '.join(present_sections)}.")

    lines.extend([
        "- Group multiple chunks/bullets that belong to the SAME project or role together under that single entry.",
        "- Do NOT treat individual bullet points as separate projects.",
        "- Do NOT classify internships or work-experience entries as personal projects.",
        "- Do NOT invent project titles, technologies, achievements, or metrics that do not appear verbatim in <retrieved_context>.",
        "- Do NOT supplement missing document details with General AI knowledge.",
        "- Cite the exact `[Source N, Page P]` on the specific project/role it supports (do not attach one generic citation to unrelated items).",
    ])

    if plan.intent == "project_list":
        lines.append(
            "- PRESENTATION (PROJECT LIST): Use clean **numbered sections** (e.g., `1. **<Exact Project Title>**` — short summary, key technologies if stated, key metrics if stated, `[Source N, Page P]`). "
            "Do NOT output a rigid Markdown table unless the user asked for a table or comparison. "
            "Include ONLY personal/academic projects from the Projects section—never mix in internships or experience."
        )
    elif plan.intent == "project_detail":
        lines.append(
            "- PRESENTATION (PROJECT DESCRIPTIONS): Use clear **numbered sections** for each distinct project with exact title, concise overview, supported tech stack, and verified metrics. "
            "If internships/experience were also requested, place them under a separate `## Internships / Experience` heading."
        )
    elif plan.intent == "internship_list":
        lines.append(
            "- PRESENTATION (INTERNSHIPS): List ONLY internship roles under clean bullet points or numbered entries with organization, role title, dates (if present), and key responsibilities/outcomes. "
            "Do NOT list personal projects."
        )
    elif plan.intent == "experience_list":
        lines.append(
            "- PRESENTATION (EXPERIENCE): List work/internship roles clearly with organization, title, dates, and outcomes. Do NOT mix in personal projects."
        )
    elif plan.intent == "technology_by_project":
        lines.append(
            "- PRESENTATION (TECHNOLOGIES BY PROJECT): Group technologies cleanly under the exact project or experience entry that used them, plus a concise `Overall Technical Skills` bullet list if the Skills section is present. Only associate a technology with a project if stated in the source."
        )
    elif plan.intent == "achievements":
        lines.append(
            "- PRESENTATION (ACHIEVEMENTS & METRICS): Extract concrete, verifiable achievements and exact metrics as clean bullet points grouped by their owning project, internship, or certification. Never invent or round numbers."
        )
    elif plan.intent == "project_comparison":
        lines.append(
            "- PRESENTATION (PROJECT COMPARISON): Present a concise **Markdown comparison table** comparing the actual distinct projects across supported dimensions (e.g., Purpose, Technologies, Architecture/Scale, Verified Metrics, Source), followed by a brief synthesis noting key differences. Leave unstated attributes marked `Not specified` rather than guessing."
        )
    elif plan.intent == "application_email":
        lines.append(
            "- PRESENTATION (APPLICATION EMAIL): Write a natural, tailored professional email in normal Markdown prose (`**Subject:** ...` on its own line, blank line, salutation, concise body highlighting verified projects/internships from the resume, sign-off). "
            "NEVER wrap the email inside code fences (```). Use ONLY verified contact emails and resume facts from <retrieved_context>."
        )
    elif plan.intent == "education_list":
        lines.append(
            "- PRESENTATION (EDUCATION): Present institution, degree, specialization, dates, and GPA/CGPA verbatim as clean bullets or short prose."
        )
    elif plan.intent == "certifications_list":
        lines.append(
            "- PRESENTATION (CERTIFICATIONS): Present each certification verbatim with issuer and date (if present) as a clean bullet list."
        )
    elif plan.intent == "skills_list":
        lines.append(
            "- PRESENTATION (SKILLS): Organize verified skills by category (Languages, AI/ML, Backend, etc.) as clean bullet points."
        )

    # Light completeness check for achievements/metrics queries.
    if plan.intent == "achievements":
        has_metrics = any(_METRIC_RE.search(c.text or "") for c in chunks)
        if not has_metrics:
            lines.append("- Note honestly that no quantitative metrics were found in the retrieved passages.")

    return "\n".join(lines)


__all__ = [
    "DocumentSectionPlan",
    "SemanticSection",
    "StructuredDocIntent",
    "annotate_document_sections",
    "build_semantic_evidence_brief",
    "classify_document_intent",
    "expand_section_evidence",
]
