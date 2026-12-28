"""Tests for structured candidate profile extraction, caching, tenant isolation,
and semantic/technical project selection across all target job roles.

Uses completely arbitrary candidate and project names to verify zero hardcoding.
"""

from app.intelligence.candidate_profile import (
    analyze_job_requirements,
    clear_candidate_profile_cache,
    extract_candidate_profile,
    select_relevant_projects,
)
from app.intelligence.writing_intelligence import (
    build_writing_plan,
    build_writing_plan_directive,
    verify_external_writing_grounding,
)
from app.schemas.chat import RetrievedChunk


ARBITRARY_RESUME_CHUNKS = [
    RetrievedChunk(
        chunk_id="c-contact",
        document_id="doc-res-1",
        text="Priya Nair\nBengaluru, India | +91-9876543210 | priya.nair@example.org",
        score=0.96,
        filename="Priya_Nair_Resume.pdf",
        page_number=1,
        chunk_index=0,
        section="Contact Information",
    ),
    RetrievedChunk(
        chunk_id="c-proj-genai",
        document_id="doc-res-1",
        text=(
            "Projects\n"
            "DocuPulse – Enterprise RAG Knowledge Assistant\n"
            "Python, FastAPI, LangGraph, Qdrant, BM25, Groq, Docker\n"
            "• Built a multi-tenant retrieval-augmented generation pipeline improving recall from 78% to 94%.\n"
            "• Added automated RAGAS evaluation and observability dashboards."
        ),
        score=0.95,
        filename="Priya_Nair_Resume.pdf",
        page_number=1,
        chunk_index=1,
        section="Projects",
    ),
    RetrievedChunk(
        chunk_id="c-proj-fullstack",
        document_id="doc-res-1",
        text=(
            "CartForge – Full-Stack Marketplace Platform\n"
            "React, TypeScript, Next.js, Tailwind CSS, FastAPI, PostgreSQL, Redis\n"
            "• Designed responsive storefront and REST API handling 12,000 simulated orders with JWT auth.\n"
            "• Reduced checkout latency by 38% using Redis caching."
        ),
        score=0.94,
        filename="Priya_Nair_Resume.pdf",
        page_number=1,
        chunk_index=2,
        section="Projects",
    ),
    RetrievedChunk(
        chunk_id="c-proj-data",
        document_id="doc-res-1",
        text=(
            "MetricLens – Retail Sales Analytics Dashboard\n"
            "Python, SQL, Pandas, NumPy, Tableau, PostgreSQL\n"
            "• Aggregated 50,000 rows of store transactions with SQL joins and window functions for weekly KPI reporting.\n"
            "• Identified inventory bottlenecks reducing stockouts by 18%."
        ),
        score=0.93,
        filename="Priya_Nair_Resume.pdf",
        page_number=1,
        chunk_index=3,
        section="Projects",
    ),
    RetrievedChunk(
        chunk_id="c-proj-ml",
        document_id="doc-res-1",
        text=(
            "MedScan – Chest X-Ray Vision Classifier\n"
            "Python, PyTorch, OpenCV, Scikit-learn\n"
            "• Trained a CNN on 8,000 labeled medical images achieving 91.2% validation accuracy."
        ),
        score=0.92,
        filename="Priya_Nair_Resume.pdf",
        page_number=1,
        chunk_index=4,
        section="Projects",
    ),
    RetrievedChunk(
        chunk_id="c-exp-data",
        document_id="doc-res-1",
        text=(
            "Internships\n"
            "Northstar Retail\n"
            "Data Analyst Intern (May 2025 – July 2025)\n"
            "• Built SQL reporting queries and Tableau dashboards monitoring operational throughput."
        ),
        score=0.91,
        filename="Priya_Nair_Resume.pdf",
        page_number=1,
        chunk_index=5,
        section="Internships",
    ),
    RetrievedChunk(
        chunk_id="c-hr",
        document_id="doc-hr-1",
        text="Row 7 | COMPANY NAME: Acme | HR EMAIL ID: careers.hr@acme.example",
        score=0.95,
        filename="HR_Directory.pdf",
        page_number=1,
        chunk_index=0,
        section="Contact Directory",
    ),
]


def setup_function():
    clear_candidate_profile_cache()


def test_structured_profile_extracts_all_sections_without_mixing_hr():
    profile = extract_candidate_profile(ARBITRARY_RESUME_CHUNKS, owner_id="u1", workspace_id="w1")
    assert profile.name == "Priya Nair"
    assert profile.email == "priya.nair@example.org"
    assert profile.phone == "+91-9876543210"
    assert profile.location == "Bengaluru, India"
    project_names = [p.name for p in profile.projects]
    assert project_names == ["DocuPulse", "CartForge", "MetricLens", "MedScan"]
    assert len(profile.experiences) == 1
    assert profile.experiences[0].is_internship is True
    assert "DocuPulse" not in " ".join(e.organization_and_role for e in profile.experiences)
    assert "SQL" in profile.technical_skills
    assert "React" in profile.technical_skills
    assert "PyTorch" in profile.technical_skills


def test_five_core_roles_select_most_relevant_projects():
    profile = extract_candidate_profile(ARBITRARY_RESUME_CHUNKS, owner_id="u1", workspace_id="w1")

    # 1. AI/ML Engineer
    ai_ml = select_relevant_projects(
        profile,
        analyze_job_requirements("Apply for an AI/ML Engineer role using PyTorch and LLMs"),
        max_projects=2,
    )
    ai_names = [r.project.name for r in ai_ml]
    assert len(ai_names) == 2
    assert "DocuPulse" in ai_names and "MedScan" in ai_names

    # 2. GenAI Developer
    genai = select_relevant_projects(
        profile,
        analyze_job_requirements("Write an application email for a GenAI Developer role building RAG systems"),
        max_projects=2,
    )
    assert genai[0].project.name == "DocuPulse"

    # 3. Python Backend Developer
    backend = select_relevant_projects(
        profile,
        analyze_job_requirements("Apply for a Python Backend Developer role with FastAPI, PostgreSQL, and REST APIs"),
        max_projects=2,
    )
    be_names = [r.project.name for r in backend]
    assert "CartForge" in be_names or "DocuPulse" in be_names
    assert all("MedScan" != n for n in be_names)

    # 4. Full Stack Developer
    fs = select_relevant_projects(
        profile,
        analyze_job_requirements("Apply for a Full Stack Developer position using React, TypeScript, and FastAPI"),
        max_projects=2,
    )
    assert fs[0].project.name == "CartForge"

    # 5. Data Analyst
    da = select_relevant_projects(
        profile,
        analyze_job_requirements("Apply for a Data Analyst position working with SQL and Tableau dashboards"),
        max_projects=2,
    )
    assert da[0].project.name == "MetricLens"


def test_mixed_data_analytics_and_ml_role_includes_relevant_projects():
    query = "Based on my resume write an email to Acme for a Data-Analytics / Machine-Learning role."
    plan = build_writing_plan(query, ARBITRARY_RESUME_CHUNKS, owner_id="u1", workspace_id="w1")
    assert plan.artifact_type == "email_draft"
    assert plan.extracted_recipient_email == "careers.hr@acme.example"
    assert plan.selected_project_briefs, "Mixed Data-Analytics / ML role must auto-include relevant projects"
    joined = " | ".join(plan.selected_project_briefs)
    assert "MetricLens" in joined or "MedScan" in joined
    directive = build_writing_plan_directive(plan)
    assert "AUTO-SELECTED RELEVANT PROJECTS" in directive


def test_vague_job_description_still_auto_includes_top_projects():
    plan = build_writing_plan(
        "Write a job application email to Acme using my resume.",
        ARBITRARY_RESUME_CHUNKS,
        owner_id="u1",
        workspace_id="w1",
    )
    assert plan.candidate_has_projects is True
    assert 1 <= len(plan.selected_project_briefs) <= 2


def test_resume_without_projects_gracefully_skips_project_section():
    no_proj_chunks = [
        RetrievedChunk(
            chunk_id="np-1",
            document_id="doc-np",
            text="Asha Verma\nashaverma@example.org\nInternships\nData Analyst Intern (Jan 2025 – Apr 2025)\n• Wrote SQL queries for sales reporting.",
            score=0.94,
            filename="Asha_Resume.pdf",
            page_number=1,
            chunk_index=0,
            section="Internships",
        )
    ]
    plan = build_writing_plan("Write a Data Analyst application email using my resume.", no_proj_chunks)
    assert plan.candidate_has_projects is False
    assert plan.selected_project_briefs == []


def test_cache_isolation_and_invalidation_on_resume_replacement():
    p_a = extract_candidate_profile(ARBITRARY_RESUME_CHUNKS, owner_id="user-a", workspace_id="ws-1")
    other_chunks = [
        RetrievedChunk(
            chunk_id="b-1",
            document_id="doc-b",
            text="Rohan Das\nrohan@example.org\nProjects\nRouteOpt – Logistics Planner\nGo, PostgreSQL, Docker\n• Cut delivery time by 22%.",
            score=0.95,
            filename="Rohan_Resume.pdf",
            page_number=1,
            chunk_index=0,
            section="Projects",
        )
    ]
    p_b = extract_candidate_profile(other_chunks, owner_id="user-b", workspace_id="ws-2")
    assert p_a.name == "Priya Nair"
    assert p_b.name == "Rohan Das"
    assert p_a.content_fingerprint != p_b.content_fingerprint
    assert all(p.name != "DocuPulse" for p in p_b.projects)

    # Replacing user-a's resume invalidates cached entry automatically via fingerprint change.
    p_a_new = extract_candidate_profile(other_chunks, owner_id="user-a", workspace_id="ws-1")
    assert p_a_new.name == "Rohan Das"
    assert [p.name for p in p_a_new.projects] == ["RouteOpt"]


def test_job_description_does_not_leak_into_candidate_projects():
    jd_chunk = RetrievedChunk(
        chunk_id="jd-1",
        document_id="doc-jd",
        text="Job Description\nRequirements:\n• 5 years of Kubernetes and Rust experience.\n• Build Kafka streaming pipelines.",
        score=0.92,
        filename="Backend_JD.pdf",
        page_number=1,
        chunk_index=0,
        section="Job Description",
    )
    chunks = [*ARBITRARY_RESUME_CHUNKS, jd_chunk]
    profile = extract_candidate_profile(chunks, owner_id="u1", workspace_id="w1")
    assert "Rust" not in profile.technical_skills
    assert "Kubernetes" not in profile.technical_skills
    job = analyze_job_requirements("Apply for this role using my resume", chunks=chunks)
    assert "Rust" in job.required_skills and "Kubernetes" in job.required_skills


def test_dynamic_cross_project_misattribution_is_caught_for_arbitrary_projects():
    bad_email = (
        "To: careers.hr@acme.example\n"
        "Subject: Application for Role\n\n"
        "Dear Hiring Team,\n\n"
        "In DocuPulse, I used PyTorch and achieved 91.2% validation accuracy. "
        "In MedScan, I built a RAG pipeline with Qdrant.\n\n"
        "Best regards,\n"
        "Priya Nair\n"
        "Email: priya.nair@example.org"
    )
    verif = verify_external_writing_grounding(bad_email, ARBITRARY_RESUME_CHUNKS)
    assert verif.status == "partial"
    assert any(u.startswith("project_misattribution:") for u in verif.unverified_claims)
