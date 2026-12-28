"""Structured Candidate Profile Extraction, Caching & Semantic Project Selection.

Provides a reusable, tenant-isolated candidate-context pipeline for resume-aware
writing without hardcoding any candidate names, emails, or project titles:

    Resume chunks
      -> CandidateProfile (cached by owner/workspace + document content hash)
      -> JobRequirements (role classification + required skills + JD concepts)
      -> Hybrid Project Relevance Ranking (semantic concept cosine + technical overlap
         + verified evidence bonus)
      -> Selected Top 1-2 Projects (structured briefs with source provenance)

All data is extracted strictly from uploaded documents. Missing fields remain empty
and are never invented.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field
import hashlib
import math
import re
from threading import Lock
from typing import Dict, List, Literal, Optional, Sequence, Set, Tuple

from app.schemas.chat import RetrievedChunk

RoleProfile = Literal[
    "ai_engineer",
    "genai_developer",
    "ml_engineer",
    "backend_engineer",
    "full_stack",
    "frontend_engineer",
    "data_analyst",
    "general",
]

# General domain technology dictionary for accurate skill extraction from arbitrary resumes.
_KNOWN_TECH_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    ("Python", re.compile(r"\bpython\b", re.I)),
    ("TypeScript", re.compile(r"\btypescript\b", re.I)),
    ("JavaScript", re.compile(r"\bjavascript\b", re.I)),
    ("Java", re.compile(r"\bjava\b(?!\s*script)", re.I)),
    ("C++", re.compile(r"\bc\+\+", re.I)),
    ("C", re.compile(r"(?<![A-Za-z0-9+])C(?![A-Za-z0-9+#])")),
    ("Go", re.compile(r"\bgolang\b|\bgo\s+programming\b|(?<!\w)Go(?=\s*[,|/])")),
    ("Rust", re.compile(r"\brust\b", re.I)),
    ("SQL", re.compile(r"\bsql\b", re.I)),
    ("PostgreSQL", re.compile(r"\bpostgres(?:ql)?\b", re.I)),
    ("MySQL", re.compile(r"\bmysql\b", re.I)),
    ("MongoDB", re.compile(r"\bmongodb\b", re.I)),
    ("Redis", re.compile(r"\bredis\b", re.I)),
    ("SQLAlchemy", re.compile(r"\bsqlalchemy\b", re.I)),
    ("FastAPI", re.compile(r"\bfastapi\b", re.I)),
    ("Django", re.compile(r"\bdjango\b", re.I)),
    ("Flask", re.compile(r"\bflask\b", re.I)),
    ("Node.js", re.compile(r"\bnode\.?js\b", re.I)),
    ("Express", re.compile(r"\bexpress(?:\.js)?\b", re.I)),
    ("React", re.compile(r"\breact(?:\.js)?\b", re.I)),
    ("Next.js", re.compile(r"\bnext\.?js\b", re.I)),
    ("Vue.js", re.compile(r"\bvue(?:\.js)?\b", re.I)),
    ("Tailwind CSS", re.compile(r"\btailwind(?:\s*css)?\b", re.I)),
    ("HTML", re.compile(r"\bhtml5?\b", re.I)),
    ("CSS", re.compile(r"\bcss3?\b", re.I)),
    ("REST API", re.compile(r"\brest(?:ful)?\s+apis?\b", re.I)),
    ("GraphQL", re.compile(r"\bgraphql\b", re.I)),
    ("Docker", re.compile(r"\bdocker\b", re.I)),
    ("Kubernetes", re.compile(r"\bkubernetes\b|\bk8s\b", re.I)),
    ("AWS", re.compile(r"\baws\b|\bamazon\s+web\s+services\b", re.I)),
    ("GCP", re.compile(r"\bgcp\b|\bgoogle\s+cloud\b", re.I)),
    ("Git", re.compile(r"\bgit\b(?!hub)", re.I)),
    ("GitHub", re.compile(r"\bgithub\b", re.I)),
    ("PyTorch", re.compile(r"\bpytorch\b", re.I)),
    ("TensorFlow", re.compile(r"\btensorflow\b", re.I)),
    ("Scikit-learn", re.compile(r"\bscikit[- ]?learn\b|\bsklearn\b", re.I)),
    ("OpenCV", re.compile(r"\bopencv\b", re.I)),
    ("CNN", re.compile(r"\bcnns?\b|\bconvolutional\s+neural\b", re.I)),
    ("Pandas", re.compile(r"\bpandas\b", re.I)),
    ("NumPy", re.compile(r"\bnumpy\b", re.I)),
    ("Tableau", re.compile(r"\btableau\b", re.I)),
    ("Power BI", re.compile(r"\bpower\s*bi\b", re.I)),
    ("Excel", re.compile(r"\bexcel\b", re.I)),
    ("LangChain", re.compile(r"\blangchain\b", re.I)),
    ("LangGraph", re.compile(r"\blanggraph\b", re.I)),
    ("RAG", re.compile(r"\brag\b|\bretrieval[- ]augmented\b", re.I)),
    ("Qdrant", re.compile(r"\bqdrant\b", re.I)),
    ("Pinecone", re.compile(r"\bpinecone\b", re.I)),
    ("FAISS", re.compile(r"\bfaiss\b", re.I)),
    ("BM25", re.compile(r"\bbm25\b", re.I)),
    ("RAGAS", re.compile(r"\bragas\b", re.I)),
    ("LLM", re.compile(r"\bllms?\b|\blarge\s+language\s+models?\b", re.I)),
    ("Groq", re.compile(r"\bgroq\b", re.I)),
    ("OpenAI", re.compile(r"\bopenai\b", re.I)),
    ("Nemotron", re.compile(r"\bnemotron\b", re.I)),
    ("Multi-Agent", re.compile(r"\bmulti[- ]?agent\b|\bagentic\b", re.I)),
    ("Pydantic", re.compile(r"\bpydantic\b", re.I)),
    ("Pytest", re.compile(r"\bpytest\b", re.I)),
    ("JWT", re.compile(r"\bjwt\b", re.I)),
    ("OAuth2", re.compile(r"\boauth2?\b", re.I)),
)

# Domain-general semantic concept families so cosine similarity catches paraphrases
# across job descriptions and resume projects (zero external model latency).
_CONCEPT_FAMILIES: Dict[str, Tuple[str, ...]] = {
    "concept_genai": ("genai", "generative", "llm", "llms", "rag", "retrieval", "augmented", "embedding", "embeddings", "vector", "qdrant", "pinecone", "faiss", "langchain", "langgraph", "prompt", "reranking", "rerank", "bm25", "hybrid", "groq", "openai", "nemotron", "chatbot", "agent", "agentic", "multi-agent", "hallucination", "evaluation", "ragas", "observability"),
    "concept_ml": ("machine", "learning", "ml", "deep", "neural", "cnn", "pytorch", "tensorflow", "sklearn", "scikit-learn", "model", "training", "validation", "accuracy", "classification", "prediction", "forecasting", "vision", "opencv", "image", "nlp", "feature"),
    "concept_data": ("data", "analytics", "analyst", "analysis", "sql", "joins", "aggregations", "filters", "query", "warehouse", "etl", "pipeline", "pandas", "numpy", "excel", "tableau", "power", "bi", "dashboard", "reporting", "metrics", "kpi", "throughput", "insights", "dataset", "datasets", "statistics", "statistical"),
    "concept_backend": ("backend", "server", "api", "apis", "rest", "restful", "graphql", "fastapi", "django", "flask", "node", "express", "microservices", "database", "databases", "postgresql", "postgres", "mysql", "mongodb", "redis", "sqlalchemy", "pydantic", "auth", "authentication", "authorization", "jwt", "oauth", "multi-tenant", "tenant", "async", "docker", "kubernetes", "aws", "deployment", "scalable", "architecture"),
    "concept_frontend": ("frontend", "front-end", "ui", "ux", "react", "next", "nextjs", "vue", "typescript", "javascript", "html", "css", "tailwind", "responsive", "component", "components", "web", "browser", "client"),
    "concept_fullstack": ("full-stack", "fullstack", "end-to-end", "react", "next", "nextjs", "typescript", "fastapi", "node", "postgresql", "api", "web", "platform", "application"),
    "concept_engineering": ("testing", "pytest", "automated", "ci", "cd", "review", "code", "security", "performance", "documentation", "repository", "pull", "request", "github", "git", "quality", "monitoring"),
}

_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}")
_PHONE_RE = re.compile(r"(?:\+\d{1,3}[\s\-]?)?(?:\(\d{2,4}\)[\s\-]?)?\d{3,5}[\s\-]?\d{4,6}")
_URL_RE = re.compile(r"https?://[^\s)>\]|,]+", re.I)
_METRIC_RE = re.compile(
    r"\b(?:\d+(?:\.\d+)?%\s*(?:to\s*\d+(?:\.\d+)?%)?"
    r"|\d+(?:\.\d+)?\s*(?:ms|s|sec|seconds?|min|minutes?|x|k\+?)\b"
    r"|\d{1,3}(?:,\d{3})+\+?\s*(?:images?|rows?|records?|samples?|docs?|documents?|users?|requests?|lines?)?"
    r"|\d+\.\d+\s*(?:score|gpa|cgpa|/10|/4\.0)"
    r"|\b\d+\s+(?:passing|specialized|agents?|findings?|tests?|checks?|endpoints?|tables?|dashboards?|models?))\b",
    re.I,
)

_SECTION_STOPWORDS = {
    "projects", "academic projects", "personal projects", "technical projects", "key projects",
    "selected projects", "featured projects", "experience", "work experience",
    "professional experience", "internships", "internship", "internship experience",
    "technical skills", "skills", "skills & tools", "technologies", "education",
    "academic background", "certifications", "certificates", "achievements",
    "accomplishments", "awards", "professional summary", "summary", "objective", "contact",
}

_QUERY_STOPWORDS = {
    "the", "and", "for", "with", "from", "using", "based", "write", "draft", "compose",
    "generate", "create", "prepare", "email", "mail", "application", "apply", "role",
    "position", "job", "opportunity", "resume", "about", "that", "this", "into", "your",
    "have", "will", "been", "they", "them", "their", "our", "you", "can", "are", "was",
    "were", "has", "had", "not", "but", "all", "any", "per", "via", "also", "more",
    "entry", "level", "junior", "senior", "intern", "hiring", "team", "company", "please",
    "make", "short", "shorter", "concise", "natural", "send", "recruiter", "manager",
}

_TITLE_WITH_SEP_RE = re.compile(
    r"^(?:\d+[.)]\s*|#{1,4}\s*)?(?:\*\*)?([A-Z][A-Za-z0-9\s().,&:/'\-]{1,68}?)(?:\*\*)?\s+(?:[–—|]|-{1,2}|:)\s+(.{3,120})$"
)
_BOLD_OR_HEADING_TITLE_RE = re.compile(
    r"^(?:#{2,4}\s+([A-Z][^\n]{2,80})|\*\*([A-Z][^*\n]{2,70})\*\*\s*[:\-–—]?\s*(.*))$"
)
_INTERN_TITLE_RE = re.compile(r"\b(?:intern|internship|trainee|apprentice)\b", re.I)
_TRAILING_LINK_LABEL_RE = re.compile(
    r"\s+(?:Live\s+Demo\s*\|\s*GitHub|Live\s+Demo|GitHub|Demo|View\s+Certificate|Certificate|Repo|Source)\s*$",
    re.I,
)


@dataclass
class ExtractedProject:
    """Structured representation of a single candidate project extracted from a resume."""

    name: str
    subtitle: str = ""
    problem_summary: str = ""
    core_functionality: str = ""
    architecture_details: str = ""
    technologies: List[str] = field(default_factory=list)
    metrics: List[str] = field(default_factory=list)
    links: List[str] = field(default_factory=list)
    bullets: List[str] = field(default_factory=list)
    raw_text: str = ""
    source_document_id: str = ""
    source_filename: str = ""
    page_number: int = 1


@dataclass
class ExtractedExperience:
    """Structured representation of an internship or work-experience entry."""

    organization_and_role: str
    dates: str = ""
    is_internship: bool = False
    summary: str = ""
    technologies: List[str] = field(default_factory=list)
    metrics: List[str] = field(default_factory=list)
    bullets: List[str] = field(default_factory=list)
    raw_text: str = ""
    source_document_id: str = ""
    source_filename: str = ""
    page_number: int = 1


@dataclass
class CandidateProfile:
    """Reusable structured candidate profile strictly scoped to one tenant & resume version."""

    name: str = ""
    email: str = ""
    phone: str = ""
    location: str = ""
    links: List[str] = field(default_factory=list)
    education: List[str] = field(default_factory=list)
    technical_skills: List[str] = field(default_factory=list)
    experiences: List[ExtractedExperience] = field(default_factory=list)
    projects: List[ExtractedProject] = field(default_factory=list)
    certifications: List[str] = field(default_factory=list)
    achievements: List[str] = field(default_factory=list)
    source_document_ids: List[str] = field(default_factory=list)
    source_filenames: List[str] = field(default_factory=list)
    content_fingerprint: str = ""


@dataclass
class JobRequirements:
    """Analyzed target role & job-description requirements."""

    target_role: str = ""
    role_profile: RoleProfile = "general"
    secondary_profiles: List[RoleProfile] = field(default_factory=list)
    target_company: str = ""
    required_skills: List[str] = field(default_factory=list)
    jd_text: str = ""
    is_vague: bool = True


@dataclass
class RankedProject:
    """A candidate project scored for relevance against the analyzed JobRequirements."""

    project: ExtractedProject
    score: float
    semantic_similarity: float
    tech_overlap: List[str] = field(default_factory=list)
    role_alignment: float = 0.0
    reason: str = ""


@dataclass
class RankedExperience:
    """An internship/work-experience entry scored for relevance against the target role."""

    experience: ExtractedExperience
    score: float
    tech_overlap: List[str] = field(default_factory=list)


# Bounded in-memory LRU cache strictly keyed by (owner_id, workspace_id, content_fingerprint).
# Automatically invalidates when a document is replaced or its text changes.
_PROFILE_CACHE_MAX = 128
_PROFILE_CACHE: "OrderedDict[Tuple[str, str, str], CandidateProfile]" = OrderedDict()
_PROFILE_CACHE_LOCK = Lock()


def _extract_technologies(text: str) -> List[str]:
    if not text:
        return []
    found: List[str] = []
    for label, pat in _KNOWN_TECH_PATTERNS:
        if pat.search(text) and label not in found:
            found.append(label)
    return found


def _extract_metrics(text: str) -> List[str]:
    if not text:
        return []
    seen: Set[str] = set()
    out: List[str] = []
    for m in _METRIC_RE.finditer(text):
        tok = re.sub(r"\s+", " ", m.group(0)).strip(" ,.;")
        low = tok.lower()
        if len(tok) >= 2 and low not in seen:
            seen.add(low)
            out.append(tok)
    return out[:6]


def _extract_links(text: str) -> List[str]:
    if not text:
        return []
    return list(dict.fromkeys(m.group(0).rstrip(".,;)") for m in _URL_RE.finditer(text)))[:5]


def _tokenize_with_concepts(text: str) -> Dict[str, float]:
    """Build a weighted token + semantic-concept bag-of-words vector."""
    weights: Dict[str, float] = {}
    tokens = [
        t for t in re.findall(r"[a-z0-9][a-z0-9+#.\-]{1,}", (text or "").lower())
        if t not in _QUERY_STOPWORDS and len(t) >= 2
    ]
    for tok in tokens:
        weights[tok] = weights.get(tok, 0.0) + 1.0
        if tok.endswith("s") and len(tok) > 4:
            stem = tok[:-1]
            weights[stem] = weights.get(stem, 0.0) + 0.5
        if "-" in tok:
            for part in tok.split("-"):
                if len(part) >= 2 and part not in _QUERY_STOPWORDS:
                    weights[part] = weights.get(part, 0.0) + 0.65

    token_set = set(weights.keys())
    for concept, members in _CONCEPT_FAMILIES.items():
        hits = sum(1 for m in members if m in token_set)
        if hits > 0:
            # Sublinear boost prevents one long bullet from dominating similarity.
            weights[concept] = 1.0 + math.log1p(hits) * 0.9
    return weights


def _cosine_similarity(vec_a: Dict[str, float], vec_b: Dict[str, float]) -> float:
    if not vec_a or not vec_b:
        return 0.0
    common = set(vec_a.keys()) & set(vec_b.keys())
    if not common:
        return 0.0
    dot = sum(vec_a[k] * vec_b[k] for k in common)
    norm_a = math.sqrt(sum(v * v for v in vec_a.values()))
    norm_b = math.sqrt(sum(v * v for v in vec_b.values()))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def _compute_resume_fingerprint(resume_chunks: Sequence[RetrievedChunk]) -> str:
    h = hashlib.sha256()
    ordered = sorted(
        resume_chunks,
        key=lambda c: (c.document_id or "", int(c.page_number or 1), int(c.chunk_index or 0)),
    )
    for ch in ordered:
        h.update((ch.document_id or "").encode("utf-8", errors="ignore"))
        h.update(b"|")
        h.update((ch.chunk_id or "").encode("utf-8", errors="ignore"))
        h.update(b"|")
        h.update((ch.text or "").encode("utf-8", errors="ignore"))
        h.update(b"\n")
    return h.hexdigest()[:24]


def _is_resume_chunk(chunk: RetrievedChunk) -> bool:
    sec = (chunk.section or "").lower()
    if any(skip in sec for skip in ("contact directory", "job description", "certificate")):
        return False
    return True


def _clean_entry_label(raw: str) -> str:
    cleaned = re.sub(r"^\d+[.)]\s*|^#{1,4}\s*", "", (raw or "").strip())
    cleaned = cleaned.replace("**", "").strip()
    cleaned = _TRAILING_LINK_LABEL_RE.sub("", cleaned).strip()
    return cleaned.strip(" -–—:|")


def _detect_entry_header(line: str, next_line: str = "") -> Optional[Tuple[str, str, bool]]:
    """Detect a project or experience entry title line dynamically.

    Returns `(clean_name, subtitle, consumed_next_line)` or `None`.
    """
    s = (line or "").strip()
    if not s or len(s) > 140:
        return None
    if s.startswith(("•", "-", "*", "|", "Row ", "http://", "https://")):
        # Allow markdown bold bullets like `**Title**: desc` only if bold starts immediately.
        if not s.startswith("**"):
            return None
    if s.lower().rstrip(":") in _SECTION_STOPWORDS:
        return None

    # Pattern 1: Markdown heading or bold project title (`### Foo` or `**Foo**: desc`)
    bm = _BOLD_OR_HEADING_TITLE_RE.match(s)
    if bm:
        if bm.group(1):
            t = _clean_entry_label(bm.group(1))
            if t.lower() not in _SECTION_STOPWORDS:
                if "–" in t or "—" in t:
                    left, right = re.split(r"\s*[–—]\s*", t, maxsplit=1)
                    return _clean_entry_label(left), _clean_entry_label(right), False
                return t, "", False
        else:
            t = _clean_entry_label(bm.group(2))
            rest = _clean_entry_label(bm.group(3) or "")
            if t.lower() not in _SECTION_STOPWORDS and len(t.split()) <= 8:
                return t, rest, False

    # Pattern 2: `Org Name` followed immediately by `Role Intern (Dates)`
    nxt = (next_line or "").strip()
    if (
        nxt
        and not nxt.startswith(("•", "-", "*"))
        and _INTERN_TITLE_RE.search(nxt)
        and not _INTERN_TITLE_RE.search(s)
        and len(s) <= 85
        and s.lower().rstrip(":") not in _SECTION_STOPWORDS
    ):
        return f"{_clean_entry_label(s)} – {_clean_entry_label(nxt)}", "", True

    # Pattern 3: `Title – Subtitle`, `Title | Tech`, `Title: Subtitle`, `Title - Subtitle`
    tm = _TITLE_WITH_SEP_RE.match(s)
    if tm:
        left = _clean_entry_label(tm.group(1))
        right = _clean_entry_label(tm.group(2))
        if left and left.lower() not in _SECTION_STOPWORDS and len(left.split()) <= 9:
            # Skip plain key-value contact/skill category lines like `Languages: Python, SQL`.
            if left.lower() in {
                "languages", "frameworks", "tools", "databases", "libraries",
                "cloud", "devops", "email", "phone", "location", "github", "linkedin",
                "portfolio", "cgpa", "gpa", "degree", "coursework", "technologies",
                "tech stack", "skills", "core skills", "soft skills",
            }:
                return None
            return left, right, False

    # Pattern 4: Standalone intern role line
    if _INTERN_TITLE_RE.search(s) and len(s) <= 105:
        return _clean_entry_label(s), "", False

    # Pattern 5: Standalone short title followed immediately by bullet or tech stack line
    is_tech_stack_line = ("," in s and len(_extract_technologies(s)) >= 2) or len(_extract_technologies(s)) >= 3
    if (
        nxt
        and (nxt.startswith(("•", "-", "*")) or len(_extract_technologies(nxt)) >= 2)
        and 2 <= len(s) <= 64
        and not s.endswith(".")
        and not re.search(r"[@]\w+\.\w+", s)
        and len(s.split()) <= 7
        and s[0].isupper()
        and not is_tech_stack_line
    ):
        return _clean_entry_label(s), "", False

    return None


def _parse_dates(text: str) -> str:
    m = re.search(
        r"((?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|"
        r"Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\s+\d{4}\s*[–\-—]+\s*"
        r"(?:Present|Current|(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|"
        r"Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\s+\d{4}))",
        text or "",
        re.I,
    )
    return re.sub(r"\s+", " ", m.group(1)).strip() if m else ""


def _build_project_from_block(
    name: str,
    subtitle: str,
    body_lines: List[str],
    doc_id: str,
    filename: str,
    page_number: int,
) -> ExtractedProject:
    bullets: List[str] = []
    tech_lines: List[str] = []
    plain_lines: List[str] = []
    for ln in body_lines:
        s = ln.strip()
        if not s:
            continue
        if s.startswith(("•", "-", "*")):
            bullets.append(re.sub(r"^[•\-*]\s*", "", s).strip())
        elif re.match(r"^(?:tech(?:\s+stack)?|technologies|stack|tools)\s*:", s, re.I) or (
            "," in s and len(_extract_technologies(s)) >= 2
        ):
            tech_lines.append(s)
        else:
            plain_lines.append(s)

    raw_text = "\n".join([f"{name} – {subtitle}" if subtitle else name, *body_lines]).strip()
    technologies = _extract_technologies(f"{subtitle}\n" + "\n".join(tech_lines) + "\n" + "\n".join(bullets))
    metrics = _extract_metrics(raw_text)
    links = _extract_links(raw_text)

    # Summarize problem/core functionality concisely from subtitle + first non-empty bullet.
    core_fn = subtitle or (plain_lines[0] if plain_lines else (bullets[0] if bullets else ""))
    arch_parts = [b for b in bullets if re.search(r"\b(?:architect|pipeline|coordinat|multi[- ]agent|multi[- ]tenant|hybrid|rerank|api|database|cache|stream|deploy|model|cnn|sql|schema)\b", b, re.I)]
    return ExtractedProject(
        name=name,
        subtitle=subtitle,
        problem_summary=plain_lines[0] if plain_lines else subtitle,
        core_functionality=core_fn[:220],
        architecture_details="; ".join(arch_parts[:2])[:260],
        technologies=technologies,
        metrics=metrics,
        links=links,
        bullets=bullets[:5],
        raw_text=raw_text,
        source_document_id=doc_id,
        source_filename=filename,
        page_number=page_number,
    )


def _build_experience_from_block(
    label: str,
    body_lines: List[str],
    doc_id: str,
    filename: str,
    page_number: int,
) -> ExtractedExperience:
    bullets = [
        re.sub(r"^[•\-*]\s*", "", ln.strip()).strip()
        for ln in body_lines
        if ln.strip().startswith(("•", "-", "*"))
    ]
    raw_text = "\n".join([label, *body_lines]).strip()
    dates = _parse_dates(raw_text)
    summary = bullets[0][:220] if bullets else (body_lines[0][:220] if body_lines else "")
    return ExtractedExperience(
        organization_and_role=label,
        dates=dates,
        is_internship=bool(_INTERN_TITLE_RE.search(label) or _INTERN_TITLE_RE.search(raw_text)),
        summary=summary,
        technologies=_extract_technologies(raw_text),
        metrics=_extract_metrics(raw_text),
        bullets=bullets[:5],
        raw_text=raw_text,
        source_document_id=doc_id,
        source_filename=filename,
        page_number=page_number,
    )


def extract_candidate_profile(
    chunks: Sequence[RetrievedChunk],
    *,
    owner_id: str = "",
    workspace_id: str = "",
    use_cache: bool = True,
) -> CandidateProfile:
    """Extract a structured CandidateProfile from resume chunks with tenant-scoped caching."""
    resume_chunks = [c for c in chunks if _is_resume_chunk(c)]
    if not resume_chunks:
        return CandidateProfile()

    fingerprint = _compute_resume_fingerprint(resume_chunks)
    cache_key = (owner_id or "__anon__", workspace_id or "__default__", fingerprint)
    if use_cache and owner_id:
        with _PROFILE_CACHE_LOCK:
            cached = _PROFILE_CACHE.get(cache_key)
            if cached is not None:
                _PROFILE_CACHE.move_to_end(cache_key)
                return cached

    profile = CandidateProfile(
        source_document_ids=list(dict.fromkeys(c.document_id for c in resume_chunks if c.document_id)),
        source_filenames=list(dict.fromkeys(c.filename for c in resume_chunks if c.filename)),
        content_fingerprint=fingerprint,
    )

    by_doc: Dict[str, List[RetrievedChunk]] = {}
    for ch in resume_chunks:
        by_doc.setdefault(ch.document_id or ch.filename or "doc", []).append(ch)

    seen_projects: Set[str] = set()
    seen_experiences: Set[str] = set()
    all_tech: List[str] = []

    for doc_id, dchunks in by_doc.items():
        ordered = sorted(dchunks, key=lambda c: (int(c.page_number or 1), int(c.chunk_index or 0)))
        filename = ordered[0].filename or "document"
        tagged_lines: List[Tuple[str, str, int]] = []
        for c in ordered:
            c_sec = (c.section or "").lower()
            pnum = int(c.page_number or 1)
            for raw_ln in (c.text or "").splitlines():
                s = raw_ln.strip()
                if s:
                    tagged_lines.append((s, c_sec, pnum))

        # Contact metadata from top/contact lines (also handles unsplit header chunks labeled with a later section)
        for idx, (ln, sec, _) in enumerate(tagged_lines):
            next_is_email = (
                idx + 1 < len(tagged_lines) and bool(_EMAIL_RE.search(tagged_lines[idx + 1][0]))
            )
            if not profile.name and ("contact" in sec or (idx <= 3 and next_is_email)):
                if not _EMAIL_RE.search(ln) and not re.search(r"\d{4}", ln) and ln.lower().rstrip(":") not in _SECTION_STOPWORDS:
                    cand_name = ln.strip(" |")
                    if 2 <= len(cand_name.split()) <= 4 and cand_name.replace(" ", "").isalpha():
                        profile.name = cand_name
            if "contact" in sec or _EMAIL_RE.search(ln):
                if not profile.email:
                    em = _EMAIL_RE.search(ln)
                    if em:
                        profile.email = em.group(0)
                if not profile.phone:
                    pm = _PHONE_RE.search(ln)
                    if pm and len(re.sub(r"\D", "", pm.group(0))) >= 10:
                        profile.phone = pm.group(0).strip()
                if not profile.location and "|" in ln:
                    for part in [p.strip() for p in ln.split("|")]:
                        if "," in part and "@" not in part and not re.search(r"\d{6,}", part) and len(part) <= 45:
                            profile.location = part
                            break
                for u in _extract_links(ln):
                    if u not in profile.links:
                        profile.links.append(u)

        # Track inline section headings so unlabeled multi-section chunks stay separated.
        cur_sec = ""
        i = 0
        while i < len(tagged_lines):
            ln, chunk_sec, pnum = tagged_lines[i]
            ln_low = re.sub(r"^#{1,6}\s+", "", ln).strip().lower().rstrip(":")
            if ln_low in _SECTION_STOPWORDS:
                if "project" in ln_low:
                    cur_sec = "projects"
                elif "intern" in ln_low:
                    cur_sec = "internships"
                elif "experience" in ln_low:
                    cur_sec = "experience"
                elif "education" in ln_low:
                    cur_sec = "education"
                elif "certif" in ln_low:
                    cur_sec = "certifications"
                elif "achiev" in ln_low or "award" in ln_low:
                    cur_sec = "achievements"
                elif "skill" in ln_low or "technolog" in ln_low:
                    cur_sec = "skills"
                elif "summary" in ln_low or "objective" in ln_low:
                    cur_sec = "summary"
                else:
                    cur_sec = ln_low
                i += 1
                continue

            effective_sec = cur_sec or chunk_sec
            if "education" in effective_sec:
                if ln not in profile.education and len(profile.education) < 4:
                    profile.education.append(ln)
                i += 1
                continue
            if "certif" in effective_sec:
                cleaned_cert = re.sub(r"^[•\-*]\s*", "", ln).strip()
                if cleaned_cert and cleaned_cert not in profile.certifications and len(profile.certifications) < 8:
                    profile.certifications.append(cleaned_cert)
                i += 1
                continue
            if "achiev" in effective_sec:
                cleaned_ach = re.sub(r"^[•\-*]\s*", "", ln).strip()
                if cleaned_ach and cleaned_ach not in profile.achievements and len(profile.achievements) < 8:
                    profile.achievements.append(cleaned_ach)
                i += 1
                continue
            if "skills" in effective_sec or effective_sec.strip() == "technical skills":
                for t in _extract_technologies(ln):
                    if t not in all_tech:
                        all_tech.append(t)
                i += 1
                continue
            if "contact" in effective_sec or "summary" in effective_sec:
                for t in _extract_technologies(ln):
                    if t not in all_tech:
                        all_tech.append(t)
                i += 1
                continue

            # Projects / Internships / Experience entry extraction
            next_ln = tagged_lines[i + 1][0] if i + 1 < len(tagged_lines) else ""
            header = _detect_entry_header(ln, next_ln)
            if header is None:
                i += 1
                continue

            name, subtitle, consumed_next = header
            i += 2 if consumed_next else 1
            body_lines: List[str] = []
            while i < len(tagged_lines):
                nxt_ln, nxt_csec, _ = tagged_lines[i]
                nxt_low = re.sub(r"^#{1,6}\s+", "", nxt_ln).strip().lower().rstrip(":")
                if nxt_low in _SECTION_STOPWORDS:
                    break
                # Stop when the next chunk moves into a completely different semantic category.
                if (
                    not cur_sec
                    and nxt_csec
                    and chunk_sec
                    and nxt_csec != chunk_sec
                    and any(k in nxt_csec for k in ("education", "certif", "contact", "skills"))
                ):
                    break
                after_nxt = tagged_lines[i + 1][0] if i + 1 < len(tagged_lines) else ""
                if not nxt_ln.startswith(("•", "-", "*")) and _detect_entry_header(nxt_ln, after_nxt) is not None:
                    # Only split on bare standalone title lines if they are not just a tech stack line
                    nxt_is_tech = ("," in nxt_ln and len(_extract_technologies(nxt_ln)) >= 2) or len(_extract_technologies(nxt_ln)) >= 3
                    if not nxt_is_tech or _TITLE_WITH_SEP_RE.match(nxt_ln) or _INTERN_TITLE_RE.search(nxt_ln):
                        break
                body_lines.append(nxt_ln)
                i += 1

            is_intern_or_exp = (
                "intern" in effective_sec
                or "experience" in effective_sec
                or bool(_INTERN_TITLE_RE.search(name))
            )
            if is_intern_or_exp and "project" not in effective_sec:
                full_lbl = f"{name} – {subtitle}" if subtitle else name
                ekey = full_lbl.lower()
                if ekey not in seen_experiences:
                    seen_experiences.add(ekey)
                    exp = _build_experience_from_block(full_lbl, body_lines, doc_id, filename, pnum)
                    profile.experiences.append(exp)
                    for t in exp.technologies:
                        if t not in all_tech:
                            all_tech.append(t)
            else:
                # Only treat as a project if explicitly in projects section OR has tech/bullets/subtitle.
                has_substance = bool(subtitle or body_lines)
                if has_substance and ("project" in effective_sec or not effective_sec or "general" in effective_sec):
                    pkey = name.lower()
                    if pkey not in seen_projects:
                        seen_projects.add(pkey)
                        proj = _build_project_from_block(name, subtitle, body_lines, doc_id, filename, pnum)
                        profile.projects.append(proj)
                        for t in proj.technologies:
                            if t not in all_tech:
                                all_tech.append(t)

    profile.technical_skills = all_tech

    if use_cache and owner_id:
        with _PROFILE_CACHE_LOCK:
            _PROFILE_CACHE[cache_key] = profile
            _PROFILE_CACHE.move_to_end(cache_key)
            while len(_PROFILE_CACHE) > _PROFILE_CACHE_MAX:
                _PROFILE_CACHE.popitem(last=False)

    return profile


def analyze_job_requirements(
    query: str,
    target_role: str = "",
    target_company: str = "",
    chunks: Sequence[RetrievedChunk] = (),
) -> JobRequirements:
    """Analyze the target job role and any uploaded Job Description chunks."""
    jd_chunks = [c for c in chunks if "job description" in (c.section or "").lower()]
    jd_text = "\n".join((c.text or "") for c in jd_chunks).strip()
    # Normalize hyphens/slashes so `Data-Analytics / Machine-Learning` matches cleanly.
    role_signal = re.sub(r"[-/]+", " ", f"{target_role} {query}").lower()
    jd_signal = re.sub(r"[-/]+", " ", jd_text[:1200]).lower()
    combined = f"{role_signal} {jd_signal}"

    matched_profiles: List[RoleProfile] = []
    checks: Tuple[Tuple[RoleProfile, str], ...] = (
        ("genai_developer", r"\b(?:genai|generative\s+ai|llm|rag|agentic|multi\s+agent|prompt\s+engineer|langgraph|langchain)\b"),
        ("full_stack", r"\b(?:full\s*stack|fullstack|mern|mean|frontend\s+and\s+backend|react\s+and\s+(?:fastapi|node|python|django))\b"),
        ("ai_engineer", r"\b(?:ai\s+engineer|ai\s+ml|applied\s+ai|artificial\s+intelligence)\b"),
        ("ml_engineer", r"\b(?:machine\s+learning|ml\s+engineer|deep\s+learning|computer\s+vision|opencv|vision\s+engineer|data\s+scientist)\b"),
        ("backend_engineer", r"\b(?:backend|back\s+end|python\s+(?:developer|engineer)|api\s+engineer|server\s+side|fastapi|django|platform\s+engineer|software\s+engineer)\b"),
        ("frontend_engineer", r"\b(?:frontend|front\s+end|react\s+(?:developer|engineer)|next\.?js|ui\s+engineer)\b"),
        ("data_analyst", r"\b(?:data\s+analyst|data\s+analytics|analytics|business\s+analyst|bi\s+analyst|reporting\s+analyst|sql\s+analyst)\b"),
    )
    # Score role-signal matches higher than passing JD mentions.
    profile_scores: Dict[RoleProfile, int] = {}
    for prof, pat in checks:
        q_hits = len(re.findall(pat, role_signal))
        j_hits = len(re.findall(pat, jd_signal))
        total = q_hits * 3 + j_hits
        if total > 0:
            profile_scores[prof] = total
    if profile_scores:
        ordered_profs = sorted(profile_scores.items(), key=lambda item: item[1], reverse=True)
        matched_profiles = [p for p, _ in ordered_profs]

    primary: RoleProfile = matched_profiles[0] if matched_profiles else "general"
    secondary = matched_profiles[1:3] if len(matched_profiles) > 1 else []
    required_skills = _extract_technologies(f"{target_role} {query} {jd_text}")
    is_vague = (primary == "general" and not jd_text and not required_skills)

    return JobRequirements(
        target_role=target_role,
        role_profile=primary,
        secondary_profiles=secondary,
        target_company=target_company,
        required_skills=required_skills,
        jd_text=jd_text,
        is_vague=is_vague,
    )


_PROFILE_CONCEPT_HINTS: Dict[RoleProfile, str] = {
    "genai_developer": "genai llm rag retrieval reranking agentic multi-agent langgraph vector qdrant bm25 evaluation ragas python fastapi observability",
    "ai_engineer": "ai llm rag machine learning multi-agent agentic python fastapi evaluation retrieval deep learning vision",
    "ml_engineer": "machine learning deep learning computer vision opencv cnn image validation accuracy model pytorch sklearn data python",
    "backend_engineer": "backend python fastapi django flask api rest postgresql sql database multi-tenant authentication docker architecture testing",
    "full_stack": "full-stack react nextjs typescript javascript fastapi node postgresql api web platform frontend backend",
    "frontend_engineer": "frontend react nextjs typescript javascript html css tailwind responsive ui",
    "data_analyst": "data analytics sql joins aggregations reporting dashboard excel tableau power bi pandas numpy metrics throughput insights",
    "general": "software engineering project architecture api data python application",
}


def select_relevant_projects(
    profile: CandidateProfile,
    job: JobRequirements,
    query: str = "",
    *,
    max_projects: int = 2,
) -> List[RankedProject]:
    """Rank candidate projects by semantic concept cosine similarity + technical overlap."""
    if not profile.projects:
        return []

    sec_hints = " ".join(_PROFILE_CONCEPT_HINTS.get(sp, "") for sp in job.secondary_profiles)
    job_text = " ".join(
        filter(
            None,
            [
                job.target_role,
                query,
                job.jd_text[:1500],
                " ".join(job.required_skills),
                _PROFILE_CONCEPT_HINTS.get(job.role_profile, ""),
                sec_hints,
            ],
        )
    )
    job_vec = _tokenize_with_concepts(job_text)
    req_skills_low = {s.lower() for s in job.required_skills}
    q_low = (query or "").lower()

    ranked: List[RankedProject] = []
    for proj in profile.projects:
        proj_text = " ".join(
            [
                proj.name,
                proj.subtitle,
                proj.core_functionality,
                proj.architecture_details,
                " ".join(proj.technologies),
                " ".join(proj.bullets),
            ]
        )
        proj_vec = _tokenize_with_concepts(proj_text)
        sem_sim = _cosine_similarity(job_vec, proj_vec)

        proj_skills_low = {t.lower() for t in proj.technologies}
        overlap = [
            t for t in proj.technologies
            if t.lower() in req_skills_low
        ]
        # Explicit user focus boost (e.g., "focus more on <project name>").
        focus_boost = 0.0
        first_tok = re.sub(r"[^a-z0-9]", "", proj.name.split()[0].lower()) if proj.name.split() else ""
        if len(first_tok) >= 3 and re.search(rf"\bfocus\s+(?:more\s+)?on\s+{re.escape(first_tok)}\b", q_low):
            focus_boost = 2.0
        elif len(first_tok) >= 3 and re.search(rf"\bmention\s+{re.escape(first_tok)}\b", q_low):
            focus_boost = 1.5

        # Evidence strength bonus (verified metrics + architecture bullets).
        evidence_bonus = min(0.28, len(proj.metrics) * 0.08 + len(proj.bullets) * 0.03)
        tech_score = min(1.0, len(overlap) * 0.25)

        # Profile-specific alignment without hardcoding any project titles.
        role_bonus = 0.0
        p_low = proj_text.lower()
        all_profs = [job.role_profile, *job.secondary_profiles]
        if "genai_developer" in all_profs or "ai_engineer" in all_profs:
            if any(k in p_low for k in ("rag", "llm", "agent", "retrieval", "rerank", "langgraph", "langchain", "vector", "qdrant", "eval")):
                role_bonus += 0.32
        if "ml_engineer" in all_profs:
            if any(k in p_low for k in ("model", "cnn", "opencv", "vision", "accuracy", "training", "ml", "evaluation", "rerank")):
                role_bonus += 0.30
        if "backend_engineer" in all_profs:
            if proj_skills_low & {"fastapi", "django", "flask", "postgresql", "mysql", "sql", "node.js", "rest api", "docker", "sqlalchemy", "redis"}:
                role_bonus += 0.30
        if "full_stack" in all_profs:
            has_fe = bool(proj_skills_low & {"react", "next.js", "vue.js", "typescript", "javascript", "html", "css", "tailwind css"})
            has_be = bool(proj_skills_low & {"fastapi", "django", "flask", "node.js", "express", "postgresql", "mysql", "mongodb", "rest api"})
            if has_fe and has_be:
                role_bonus += 0.42
            elif has_fe or has_be:
                role_bonus += 0.18
        if "frontend_engineer" in all_profs:
            if proj_skills_low & {"react", "next.js", "vue.js", "typescript", "tailwind css", "html", "css"}:
                role_bonus += 0.35
        if "data_analyst" in all_profs:
            if proj_skills_low & {"sql", "pandas", "numpy", "tableau", "power bi", "excel", "postgresql"} or any(
                k in p_low for k in ("analytics", "dashboard", "reporting", "dataset", "metrics", "aggregation", "forecast")
            ):
                role_bonus += 0.32

        total_score = round(sem_sim * 1.45 + tech_score + role_bonus + evidence_bonus + focus_boost, 4)
        reason_parts: List[str] = []
        if overlap:
            reason_parts.append(f"matching stack: {', '.join(overlap[:4])}")
        if sem_sim >= 0.18:
            reason_parts.append(f"semantic fit {sem_sim:.2f}")
        if proj.metrics:
            reason_parts.append("verified metrics")
        ranked.append(
            RankedProject(
                project=proj,
                score=total_score,
                semantic_similarity=round(sem_sim, 4),
                tech_overlap=overlap,
                role_alignment=round(role_bonus, 3),
                reason="; ".join(reason_parts) or "strongest available project",
            )
        )

    ranked.sort(key=lambda r: r.score, reverse=True)

    # Do not force completely irrelevant projects onto a specific unrelated role.
    if not job.is_vague and job.role_profile != "general":
        relevant = [r for r in ranked if r.score >= 0.36 or r.tech_overlap or r.role_alignment > 0]
        if relevant:
            return relevant[:max_projects]
        # For Data Analyst roles where no project matches analytics at all, allow 0 forced projects
        # (internships will carry the email).
        if job.role_profile == "data_analyst" and not job.secondary_profiles:
            return []

    return ranked[:max_projects]


def select_relevant_experiences(
    profile: CandidateProfile,
    job: JobRequirements,
    *,
    max_entries: int = 2,
) -> List[RankedExperience]:
    """Rank internships/work experience dynamically by overlap with the target role."""
    if not profile.experiences:
        return []
    job_text = " ".join(
        filter(
            None,
            [
                job.target_role,
                job.jd_text[:1000],
                " ".join(job.required_skills),
                _PROFILE_CONCEPT_HINTS.get(job.role_profile, ""),
                " ".join(_PROFILE_CONCEPT_HINTS.get(sp, "") for sp in job.secondary_profiles),
            ],
        )
    )
    job_vec = _tokenize_with_concepts(job_text)
    req_low = {s.lower() for s in job.required_skills}
    ranked: List[RankedExperience] = []
    for exp in profile.experiences:
        exp_vec = _tokenize_with_concepts(f"{exp.organization_and_role} {exp.raw_text}")
        sem = _cosine_similarity(job_vec, exp_vec)
        overlap = [t for t in exp.technologies if t.lower() in req_low]
        bonus = 0.0
        exp_low = exp.raw_text.lower()
        if job.role_profile == "data_analyst" and any(k in exp_low for k in ("data analyst", "sql", "analytics", "reporting", "dashboard")):
            bonus += 0.55
        if ("ml_engineer" in [job.role_profile, *job.secondary_profiles]) and any(k in exp_low for k in ("computer vision", "machine learning", "cnn", "opencv")):
            bonus += 0.45
        score = round(sem * 1.4 + len(overlap) * 0.2 + bonus, 4)
        ranked.append(RankedExperience(experience=exp, score=score, tech_overlap=overlap))
    ranked.sort(key=lambda r: r.score, reverse=True)
    return ranked[:max_entries]


def format_selected_project_brief(ranked: Sequence[RankedProject]) -> List[str]:
    """Format compact, verified project briefs for the Stage-2 email prompt."""
    lines: List[str] = []
    for r in ranked:
        p = r.project
        title = f"{p.name} — {p.subtitle}" if p.subtitle else p.name
        parts: List[str] = [title]
        if p.core_functionality and p.core_functionality.lower() != p.subtitle.lower():
            parts.append(f"What it does: {p.core_functionality}")
        if p.technologies:
            parts.append(f"Tech: {', '.join(p.technologies[:6])}")
        if p.metrics:
            parts.append(f"Verified metrics: {', '.join(p.metrics[:2])}")
        lines.append(" | ".join(parts))
    return lines


def clear_candidate_profile_cache() -> None:
    """Clear the cached profiles (useful in tests)."""
    with _PROFILE_CACHE_LOCK:
        _PROFILE_CACHE.clear()


__all__ = [
    "CandidateProfile",
    "ExtractedExperience",
    "ExtractedProject",
    "JobRequirements",
    "RankedExperience",
    "RankedProject",
    "RoleProfile",
    "analyze_job_requirements",
    "clear_candidate_profile_cache",
    "extract_candidate_profile",
    "format_selected_project_brief",
    "select_relevant_experiences",
    "select_relevant_projects",
]
