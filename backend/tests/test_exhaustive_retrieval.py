"""Regression tests for exhaustive multi-record, page-scoped, and duplicate-aware
table retrieval using a synthetic 3-page 88-row borderless HR directory PDF."""

from io import BytesIO
from unittest.mock import MagicMock

from app.chunking.recursive import RecursiveChunker
from app.guardrails.relevance import RelevanceGate
from app.ingestion.parsers import PDFParser
from app.retrieval.exhaustive import (
    extract_structured_rows,
    filter_rows_by_entity,
    find_duplicate_companies,
    parse_exhaustive_query,
    retrieve_exhaustive_chunks,
)
from app.retrieval.hybrid import HybridRetriever
from app.retrieval.sparse_bm25 import BM25Index
from app.schemas.document import Document, DocumentMetadata

PAGE_1_ROWS = [
    (1, "Cognizant", "thameesthin.J@cognizant.com"),
    (2, "Black Turtle", "shalini.gupta@black-turtle.co"),
    (3, "IBM", "swati.sharma11@ibm.com"),
    (4, "EPAM", "Kavitha_Balu@epam.com"),
    (5, "Impact Analytics", "simran.priya@impactanalytics.co"),
    (6, "Accenture", "isha.qureshi@accenture.com"),
    (7, "Synechron", "veena.m1@synechron.com"),
    (8, "Quarks Technosoft", "anjali2.kumari@qtsolv.com"),
    (9, "Altimetrik", "prajaput@altimetrik.com"),
    (10, "Tech Wurkz", "monishaki@techwurkz.com"),
    (11, "Tresvista", "priyanka.yenurkar@tresvista.com"),
    (12, "Standard Chartered", "jyotsna.chandran@sc.com"),
    (13, "Standard Chartered", "pooja.palkar@sc.com"),
    (14, "Geoserve", "prachi@talentpipeline.co"),
    (15, "Interone", "md.hashir@interone.io"),
    (16, "Galent", "gowtham.d@galent.com"),
    (17, "ZiniosEdge", "sheema.a@ziniosedge.com"),
    (18, "Ascendion", "mrankha.malek@ascendion.com"),
    (19, "Adecco", "Rajorshee.Chatterjee@adecco.com"),
    (20, "LehLah", "hamsika@talent-pursuits.com"),
    (21, "Tactica", "sajidah.s@tactica.in"),
    (22, "Finacplus", "SmitaS@finacplus.com"),
    (23, "Curatal", "yamini@curatal.com"),
    (24, "NTT DATA", "Yash.Sandhu@nttdata.com"),
    (25, "Altimetrik", "mshanmathy@altimetrik.com"),
    (26, "SLK Software", "ritesh.kumar@slksoftware.com"),
    (27, "SLK Software", "mukesh.m@slksoftware.com"),
    (28, "Job World", "manisha.m@jobworld.jobs"),
    (29, "Joulestowatts", "sandipta.p@joulestowatts.com"),
    (30, "Joulestowatts", "nupur.gupta@joulestowatts.co"),
]

PAGE_2_ROWS = [
    (31, "Joulestowatts", "hashim.m@joulestowatts.com"),
    (32, "Joulestowatts", "bollamma.pa@joulestowatts.com"),
    (33, "Joulestowatts", "gopinath.sn@joulestowatts.com"),
    (34, "Indium Tech", "albert.baby@indium.tech"),
    (35, "PayPal", "akkohli@paypal.com"),
    (36, "NTT DATA", "vertika.sharma@nttdata.com"),
    (37, "EIT Professionals", "veena@eitprofessionals.com"),
    (38, "Ciklum", "sunaa@ciklum.com"),
    (39, "Airtel Bank", "prerana.venugopalan@airtelbank.com"),
    (40, "Job World", "cibi.s@jobworld.jobs"),
    (41, "EY", "Yalagada.Akhil@in.ey.com"),
    (42, "Summit Consulting", "Priyanka.sinha@summitconsulting.in"),
    (43, "Bounteous", "Mitali.Gambhir@bounteous.com"),
    (44, "BSS Recruit", "alan@bssrecruit.com"),
    (45, "Lenskart", "vardaan.mishra@lenskart.in"),
    (46, "Lenskart", "sheetal.adavani@lenskart.in"),
    (47, "PR Jobs", "prjobs@wavevisas.com"),
    (48, "Esper", "preeti@esper.io"),
    (49, "BCT Consulting", "pushpanjali.p@bct-consulting.com"),
    (50, "The Optimum", "naresh.k@theoptimum.net"),
    (51, "Flexiple", "anisha.gupta@flexiple.com"),
    (52, "Adept Solutions India", "rajani@adeptsolutionsindia.com"),
    (53, "Akamai", "hr-akamaijobs@akamai.com"),
    (54, "Jconnect", "mandira@jconnect.in"),
    (55, "EPAM", "shreyas_naik@epam.com"),
    (56, "EPAM", "nilesh_kumar@epam.com"),
    (57, "Coforge", "Gaurav.2.Kumar@coforge.com"),
    (58, "Antal", "puja.sharma@antal.com"),
    (59, "Five9", "pratheeksha.revankar@five9.com"),
    (60, "Five9", "aishwaryaa.vm@five9.com"),
    (61, "Magellanic Cloud", "Indushree.r@magellanic-cloud.com"),
]

PAGE_3_ROWS = [
    (62, "Xoriant", "Ruchi.Ghodke@xoriant.com"),
    (63, "Springer Capital", "jenny.birch@springer.capital"),
    (64, "GlobalLogic", "bharti.singh2@globallogic.com"),
    (65, "Sun Technologies", "udayak@suntechnologies.com"),
    (66, "Wipro", "shweatha.raman@wipro.com"),
    (67, "TEK Systems", "gjoshitha@teksystems.com"),
    (68, "TEK Systems", "usoumya@teksystems.com"),
    (69, "Synechron", "rutuja.dolaskar@synechron.com"),
    (70, "Programmers.io", "kanika.agrawal@programmers.io"),
    (71, "Trustt", "bharath.mb@trustt.com"),
    (72, "EPAM", "Farzana_andrabi@epam.com"),
    (73, "Meeden Labs", "sameer@meedenlabs.com"),
    (74, "Synechron", "Sudipta.Purkayastha1@synechron.com"),
    (75, "Boss In iTech", "jithum@bossinitech.com"),
    (76, "Flex Toninc", "vivekm@flextoninc.com"),
    (77, "Five9", "srishti.kapoor@five9.com"),
    (78, "Aeries Technology", "saisiva.dandu@aeriestechnology.com"),
    (79, "Falcon System", "vani@falconsystem.co"),
    (80, "Talent Pipeline", "prachi@talentpipeline.co"),
    (81, "Top Hire", "sakthi.vaishnavi@tophire.co"),
    (82, "Coderound", "chaitanya@coderound.tech"),
    (83, "Success Pact", "swati.sinha@successpact.com"),
    (84, "Pylonmc", "shruti.pylonmc@gmail.com"),
    (85, "Net 2 Source", "mishra.sneha@net2source.co.in"),
    (86, "BMW Techworks", "Amruta.Dalvi@bmwtechworks.in"),
    (87, "Revilo Recruitment", "oliver.reeves@revilorecruitment.com"),
    (88, "Ridik", "subhadarsini.mallick@ridik.net"),
]


def _build_full_88_row_pdf_bytes() -> bytes:
    def _esc(s: str) -> str:
        return s.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")

    def _page_stream(rows: list[tuple[int, str, str]], include_header: bool) -> bytes:
        ops = ["BT", "/F1 9 Tf"]
        y = 780
        if include_header:
            ops.append(f"1 0 0 1 80 {y} Tm (COMPANY NAME) Tj")
            ops.append(f"1 0 0 1 260 {y} Tm (HR EMAIL ID) Tj")
            y -= 20
        for num, company, email in rows:
            ops.append(f"1 0 0 1 40 {y} Tm ({num}) Tj")
            ops.append(f"1 0 0 1 80 {y} Tm ({_esc(company)}) Tj")
            ops.append(f"1 0 0 1 260 {y} Tm ({_esc(email)}) Tj")
            y -= 22
        ops.append("ET")
        return "\n".join(ops).encode("latin-1")

    streams = [
        _page_stream(PAGE_1_ROWS, include_header=True),
        _page_stream(PAGE_2_ROWS, include_header=False),
        _page_stream(PAGE_3_ROWS, include_header=False),
    ]
    objs: list[bytes] = [
        b"1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n",
        b"2 0 obj << /Type /Pages /Kids [4 0 R 6 0 R 8 0 R] /Count 3 >> endobj\n",
        b"3 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> endobj\n",
    ]
    for idx, st in enumerate(streams):
        p_id = 4 + idx * 2
        c_id = p_id + 1
        objs.append(
            f"{p_id} 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 612 820] "
            f"/Resources << /Font << /F1 3 0 R >> >> /Contents {c_id} 0 R >> endobj\n".encode("latin-1")
        )
        objs.append(
            f"{c_id} 0 obj << /Length {len(st)} >> stream\n".encode("latin-1") + st + b"\nendstream endobj\n"
        )

    out = BytesIO()
    out.write(b"%PDF-1.4\n")
    offsets = [0]
    for o in objs:
        offsets.append(out.tell())
        out.write(o)
    xref_pos = out.tell()
    out.write(f"xref\n0 {len(offsets)}\n".encode("latin-1"))
    out.write(b"0000000000 65535 f \n")
    for off in offsets[1:]:
        out.write(f"{off:010d} 00000 n \n".encode("latin-1"))
    out.write(f"trailer << /Size {len(offsets)} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode("latin-1"))
    return out.getvalue()


def _indexed_bm25() -> BM25Index:
    pdf_bytes = _build_full_88_row_pdf_bytes()
    full_text, total_pages, page_texts = PDFParser().parse(pdf_bytes, "DOC-20260616-WA0003.pdf")
    assert total_pages == 3

    doc = Document(
        document_id="doc-88",
        text=full_text,
        metadata=DocumentMetadata(
            filename="DOC-20260616-WA0003.pdf",
            file_type=".pdf",
            file_size_bytes=len(pdf_bytes),
            page_count=total_pages,
            sha256_hash="hash88",
        ),
    )
    chunks = RecursiveChunker(chunk_size=500, chunk_overlap=50).chunk_document(doc, page_texts)
    for c in chunks:
        c.metadata["user_id"] = "user_a"
        c.metadata["workspace_id"] = "ws_a"
    bm25 = BM25Index(enable_db_sync=False)
    bm25.index_chunks(chunks)
    return bm25


def test_single_lookup_ibm_still_works():
    bm25 = _indexed_bm25()
    retriever = HybridRetriever(vector_store=MagicMock(), embedder=MagicMock(), bm25_index=bm25, reranker=None)
    hits = retriever.search_secondary_targeted(
        query="Find the IBM HR email address in the uploaded PDF.",
        top_k=4,
        user_id="user_a",
        workspace_id="ws_a",
    )
    assert any("swati.sharma11@ibm.com" in h.text for h in hits)
    assert RelevanceGate().assess_evidence(
        "Find the IBM HR email address in the uploaded PDF.", hits
    ).is_supported


def test_all_30_first_page_entries_retrieved_and_supported():
    bm25 = _indexed_bm25()
    q = "List all companies and their HR email addresses from the first page."
    chunks, spec, note = retrieve_exhaustive_chunks(
        bm25, query=q, user_id="user_a", workspace_id="ws_a"
    )
    assert spec.is_exhaustive
    assert spec.target_pages == [1]
    assert chunks and all(c.page_number == 1 for c in chunks)
    rows = extract_structured_rows(chunks)
    assert len(rows) == 30, f"Expected 30 rows on page 1, got {len(rows)}"
    emails = {r.email.lower() for r in rows}
    for _, _, expected_email in PAGE_1_ROWS:
        assert expected_email.lower() in emails
    assert note and "30" in note
    assert RelevanceGate().assess_evidence(q, chunks).is_supported


def test_all_epam_entries_across_all_three_pages():
    bm25 = _indexed_bm25()
    q = "List all EPAM entries."
    chunks, spec, _ = retrieve_exhaustive_chunks(
        bm25, query=q, user_id="user_a", workspace_id="ws_a"
    )
    assert spec.is_exhaustive
    rows = filter_rows_by_entity(extract_structured_rows(chunks), spec.entity_terms)
    assert len(rows) == 4
    assert {r.email for r in rows} == {
        "Kavitha_Balu@epam.com",
        "shreyas_naik@epam.com",
        "nilesh_kumar@epam.com",
        "Farzana_andrabi@epam.com",
    }
    assert sorted(r.page_number for r in rows) == [1, 2, 2, 3]


def test_all_duplicate_company_names_detected():
    bm25 = _indexed_bm25()
    q = "List all duplicate company names across all three pages."
    chunks, spec, note = retrieve_exhaustive_chunks(
        bm25, query=q, user_id="user_a", workspace_id="ws_a"
    )
    assert spec.wants_duplicates
    dups = find_duplicate_companies(extract_structured_rows(chunks))
    dup_keys = {k.lower() for k in dups}
    for expected in [
        "altimetrik",
        "standard chartered",
        "slk software",
        "joulestowatts",
        "ntt data",
        "job world",
        "synechron",
        "lenskart",
        "epam",
        "five9",
        "tek systems",
    ]:
        assert expected in dup_keys, f"Missing duplicate company: {expected} (found {sorted(dup_keys)})"
    assert len(dup_keys) == 11, f"Unexpected duplicate count: {sorted(dup_keys)}"
    assert note and "duplicate" in note.lower()


def test_all_31_page_2_entries_retrieved_with_original_row_numbers():
    bm25 = _indexed_bm25()
    q = "Extract all entries from page 2."
    chunks, spec, _ = retrieve_exhaustive_chunks(
        bm25, query=q, user_id="user_a", workspace_id="ws_a"
    )
    assert spec.target_pages == [2]
    assert all(c.page_number == 2 for c in chunks)
    rows = extract_structured_rows(chunks)
    assert len(rows) == 31
    assert rows[0].row_number == 31 and rows[0].company == "Joulestowatts"
    assert rows[-1].row_number == 61 and rows[-1].company == "Magellanic Cloud"


def test_all_88_entries_across_all_three_pages_and_tenant_isolation():
    bm25 = _indexed_bm25()
    q = "List all companies and emails from all three pages."
    chunks, spec, note = retrieve_exhaustive_chunks(
        bm25, query=q, user_id="user_a", workspace_id="ws_a"
    )
    assert spec.target_pages is None
    rows = extract_structured_rows(chunks)
    assert len(rows) == 88, f"Expected 88 total rows, got {len(rows)}"
    assert {r.page_number for r in rows} == {1, 2, 3}
    assert note and "88" in note

    # Tenant B must receive zero chunks
    other_chunks, _, _ = retrieve_exhaustive_chunks(
        bm25, query=q, user_id="user_b", workspace_id="ws_b"
    )
    assert other_chunks == []


def test_ordinary_single_query_not_flagged_exhaustive():
    assert not parse_exhaustive_query("Find the IBM HR email address in the uploaded PDF.").is_exhaustive
    assert not parse_exhaustive_query("What is the refund policy?").is_exhaustive
