"""Unit Tests for Document Format Parsers (PDF, DOCX, TXT)."""

import io
import pytest
from docx import Document as DocxDocument
from reportlab.pdfgen import canvas

from app.ingestion.parsers import DocxParser, PDFParser, PlainTextParser, get_parser_for_filename


def test_plain_text_parser():
    """Verify PlainTextParser extracts text correctly."""
    parser = PlainTextParser()
    raw_bytes = "This is plain text content.".encode("utf-8")
    full_text, total_pages, pages = parser.parse(raw_bytes, "test.txt")
    
    assert full_text == "This is plain text content."
    assert total_pages is None
    assert pages[1] == "This is plain text content."


def test_docx_parser():
    """Verify DocxParser extracts paragraphs and table cells."""
    # Create in-memory docx
    doc = DocxDocument()
    doc.add_paragraph("First paragraph of docx.")
    table = doc.add_table(rows=1, cols=2)
    table.rows[0].cells[0].text = "Header A"
    table.rows[0].cells[1].text = "Header B"
    
    stream = io.BytesIO()
    doc.save(stream)
    stream.seek(0)
    docx_bytes = stream.read()
    
    parser = DocxParser()
    full_text, total_pages, pages = parser.parse(docx_bytes, "sample.docx")
    
    assert "First paragraph of docx." in full_text
    assert "Header A" in full_text
    assert "Header B" in full_text
    assert total_pages is None


def test_pdf_parser():
    """Verify PDFParser extracts multi-page PDF documents page by page."""
    # Create in-memory 2-page PDF using reportlab
    stream = io.BytesIO()
    c = canvas.Canvas(stream)
    c.drawString(100, 750, "Page 1 Content: Introduction to RAG.")
    c.showPage()
    c.drawString(100, 750, "Page 2 Content: Details on Vector Search.")
    c.showPage()
    c.save()
    
    stream.seek(0)
    pdf_bytes = stream.read()
    
    parser = PDFParser()
    full_text, total_pages, pages = parser.parse(pdf_bytes, "two_pages.pdf")
    
    assert total_pages == 2
    assert 1 in pages
    assert 2 in pages
    assert "Page 1 Content" in pages[1]
    assert "Page 2 Content" in pages[2]
    assert "Introduction to RAG" in full_text
    assert "Details on Vector Search" in full_text


def test_parser_factory_routing():
    """Verify factory routes filenames to appropriate parser classes."""
    assert isinstance(get_parser_for_filename("doc.pdf"), PDFParser)
    assert isinstance(get_parser_for_filename("doc.docx"), DocxParser)
    assert isinstance(get_parser_for_filename("doc.txt"), PlainTextParser)
    assert isinstance(get_parser_for_filename("doc.md"), PlainTextParser)
