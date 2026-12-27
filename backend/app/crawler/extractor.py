"""Safe XML Sitemap parsing, HTML link discovery, and structured HTML-to-Markdown extraction.

Uses `defusedxml` to defend against XXE / billion-laughs XML attacks, and `BeautifulSoup`
with `lxml` / `html.parser` to preserve headings, lists, tables, and fenced code blocks
while stripping navigation menus, headers, footers, cookie banners, ads, and scripts.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import re
from typing import List, Optional, Sequence, Set, Tuple
from urllib.parse import urlsplit

from bs4 import BeautifulSoup, NavigableString, Tag
from defusedxml import ElementTree as DefusedET
from defusedxml.common import DefusedXmlException

from app.crawler.security import SSRFBlockedError, is_eligible_crawl_url, is_same_origin, normalize_url

_STRIP_TAGS = frozenset({
    "script", "style", "noscript", "svg", "canvas", "iframe", "object", "embed",
    "nav", "footer", "aside", "form", "button", "input", "select", "textarea",
    "template", "dialog", "menu", "menuitem",
})

_NOISE_ATTR_RE = re.compile(
    r"(^|[\s_-])(nav|navbar|sidebar|side-nav|sidenav|toc|table-of-contents|breadcrumb|"
    r"footer|site-footer|header|site-header|cookie|consent|banner|advert|adsense|"
    r"promo|newsletter|social|share|comment|pagination|pager|skip-link|search-box|"
    r"edit-page|feedback-widget)([\s_-]|$)",
    re.IGNORECASE,
)

_LANG_CLASS_RE = re.compile(r"(?:language|lang|highlight)-([A-Za-z0-9_+#.-]+)")

_MIN_MEANINGFUL_CHARS = 80


@dataclass
class ExtractedPage:
    """Clean Markdown document extracted from a fetched HTML or text/markdown webpage."""

    url: str
    canonical_url: Optional[str]
    title: str
    markdown: str
    content_hash: str
    char_count: int
    discovered_links: List[str] = field(default_factory=list)
    extraction_status: str = "ok"  # "ok", "skipped_empty", "skipped_insufficient"
    skip_reason: Optional[str] = None


@dataclass
class ParsedSitemap:
    """Result of parsing a sitemap XML or sitemap index document."""

    page_urls: List[str] = field(default_factory=list)
    child_sitemaps: List[str] = field(default_factory=list)
    is_index: bool = False


def compute_content_hash(markdown_text: str) -> str:
    """Stable SHA-256 hash over normalized Markdown content."""
    normalized = re.sub(r"\s+", " ", (markdown_text or "").strip())
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def parse_sitemap_xml(xml_bytes: bytes, *, source_url: str, max_urls: int = 2000) -> ParsedSitemap:
    """Safely parse sitemap `<urlset>` or `<sitemapindex>` XML using `defusedxml`."""
    try:
        root = DefusedET.fromstring(xml_bytes)
    except (DefusedXmlException, Exception) as exc:
        raise ValueError(f"Malformed or unsafe sitemap XML at '{source_url}': {exc}") from exc

    def _local_name(tag: str) -> str:
        return tag.split("}", 1)[-1].lower() if "}" in tag else tag.lower()

    root_tag = _local_name(root.tag)
    result = ParsedSitemap()
    seen: Set[str] = set()

    if root_tag == "sitemapindex":
        result.is_index = True
        for elem in root:
            if _local_name(elem.tag) != "sitemap":
                continue
            for child in elem:
                if _local_name(child.tag) == "loc" and child.text:
                    try:
                        norm = normalize_url(child.text.strip(), base_url=source_url)
                        if norm not in seen:
                            seen.add(norm)
                            result.child_sitemaps.append(norm)
                    except SSRFBlockedError:
                        continue
            if len(result.child_sitemaps) >= max_urls:
                break
        return result

    if root_tag == "urlset":
        for elem in root:
            if _local_name(elem.tag) != "url":
                continue
            for child in elem:
                if _local_name(child.tag) == "loc" and child.text:
                    try:
                        norm = normalize_url(child.text.strip(), base_url=source_url)
                        if norm not in seen:
                            seen.add(norm)
                            result.page_urls.append(norm)
                    except SSRFBlockedError:
                        continue
            if len(result.page_urls) >= max_urls:
                break
        return result

    raise ValueError(f"Unsupported XML root element '<{root_tag}>' in sitemap '{source_url}'.")


def _extract_links(soup: BeautifulSoup, page_url: str, *, root_origin: Optional[str]) -> List[str]:
    links: List[str] = []
    seen: Set[str] = set()
    origin_filter = root_origin
    for a in soup.find_all("a", href=True):
        href = str(a.get("href") or "").strip()
        if not href or href.startswith(("#", "mailto:", "tel:", "javascript:", "data:")):
            continue
        try:
            norm = normalize_url(href, base_url=page_url)
        except SSRFBlockedError:
            continue
        if origin_filter and not is_same_origin(norm, origin_filter):
            continue
        eligible, _ = is_eligible_crawl_url(norm)
        if not eligible:
            continue
        if norm not in seen:
            seen.add(norm)
            links.append(norm)
    return links


def _extract_canonical(soup: BeautifulSoup, page_url: str) -> Optional[str]:
    tag = soup.find("link", rel=lambda v: v and ("canonical" in ([v] if isinstance(v, str) else v)))
    if isinstance(tag, Tag) and tag.get("href"):
        try:
            return normalize_url(str(tag["href"]), base_url=page_url)
        except SSRFBlockedError:
            return None
    return None


def _is_noise_element(el: Tag) -> bool:
    if el.name in _STRIP_TAGS:
        return True
    role = str(el.get("role") or "").lower()
    if role in ("navigation", "banner", "contentinfo", "complementary", "dialog", "alertdialog", "search"):
        return True
    if el.get("aria-hidden") == "true":
        return True
    cls_val = el.get("class") or []
    classes = " ".join(cls_val) if isinstance(cls_val, list) else str(cls_val)
    el_id = str(el.get("id") or "")
    combined = f"{el_id} {classes}".strip()
    if combined and _NOISE_ATTR_RE.search(combined):
        # Never strip root document wrappers or main content containers
        if el.name in ("html", "body", "main", "article"):
            return False
        if el.find(["article", "main"]) is not None:
            return False
        return True
    return False


def _detect_code_language(node: Tag) -> str:
    for target in (node, node.parent if isinstance(node.parent, Tag) else None):
        if target is None:
            continue
        cls_val = target.get("class") or []
        classes = " ".join(cls_val) if isinstance(cls_val, list) else str(cls_val)
        m = _LANG_CLASS_RE.search(classes)
        if m:
            return m.group(1).lower()
        data_lang = target.get("data-lang") or target.get("data-language")
        if data_lang:
            return str(data_lang).strip().lower().split()[0]
    return ""


def _inline_md(node: Tag | NavigableString, page_url: str) -> str:
    if isinstance(node, NavigableString):
        return re.sub(r"\s+", " ", str(node))
    if not isinstance(node, Tag):
        return ""
    name = node.name.lower()
    if name in _STRIP_TAGS:
        return ""
    if name == "br":
        return "  \n"
    if name == "code" and (not node.parent or node.parent.name != "pre"):
        txt = node.get_text()
        if not txt:
            return ""
        return f"`{txt.replace('`', '')}`"
    if name in ("strong", "b"):
        inner = "".join(_inline_md(c, page_url) for c in node.children).strip()
        return f"**{inner}**" if inner else ""
    if name in ("em", "i"):
        inner = "".join(_inline_md(c, page_url) for c in node.children).strip()
        return f"*{inner}*" if inner else ""
    if name == "a":
        inner = "".join(_inline_md(c, page_url) for c in node.children).strip()
        href = str(node.get("href") or "").strip()
        if not inner:
            return ""
        if href and not href.startswith(("#", "javascript:", "data:")):
            try:
                resolved = normalize_url(href, base_url=page_url)
                return f"[{inner}]({resolved})"
            except SSRFBlockedError:
                return inner
        return inner
    return "".join(_inline_md(c, page_url) for c in node.children)


def _table_to_markdown(table: Tag, page_url: str) -> str:
    rows: List[List[str]] = []
    for tr in table.find_all("tr"):
        # Avoid nested table duplication
        if tr.find_parent("table") is not table:
            continue
        cells = []
        for cell in tr.find_all(["th", "td"], recursive=False):
            txt = "".join(_inline_md(c, page_url) for c in cell.children).strip()
            txt = re.sub(r"\s+", " ", txt).replace("|", "\\|")
            cells.append(txt)
        if any(cells):
            rows.append(cells)
    if not rows:
        return ""
    col_count = max(len(r) for r in rows)
    padded = [r + [""] * (col_count - len(r)) for r in rows]
    lines = [
        "| " + " | ".join(padded[0]) + " |",
        "| " + " | ".join("---" for _ in range(col_count)) + " |",
    ]
    for r in padded[1:]:
        lines.append("| " + " | ".join(r) + " |")
    return "\n".join(lines)


def _blocks_to_markdown(container: Tag, page_url: str, depth: int = 0) -> List[str]:
    blocks: List[str] = []
    for child in container.children:
        if isinstance(child, NavigableString):
            txt = re.sub(r"\s+", " ", str(child)).strip()
            if txt:
                blocks.append(txt)
            continue
        if not isinstance(child, Tag):
            continue
        if _is_noise_element(child):
            continue

        name = child.name.lower()
        if name in ("h1", "h2", "h3", "h4", "h5", "h6"):
            level = int(name[1])
            txt = re.sub(r"\s+", " ", child.get_text(" ", strip=True)).strip()
            # Strip trailing anchor symbols like '#' or '¶'
            txt = txt.rstrip("¶#").strip()
            if txt:
                blocks.append(f"{'#' * level} {txt}")
        elif name == "pre":
            code_tag = child.find("code")
            lang = _detect_code_language(code_tag if isinstance(code_tag, Tag) else child)
            raw_code = (code_tag.get_text() if isinstance(code_tag, Tag) else child.get_text()).rstrip("\n")
            if raw_code.strip():
                fence = "````" if "```" in raw_code else "```"
                blocks.append(f"{fence}{lang}\n{raw_code}\n{fence}")
        elif name == "table":
            md_tbl = _table_to_markdown(child, page_url)
            if md_tbl:
                blocks.append(md_tbl)
        elif name in ("ul", "ol"):
            list_lines: List[str] = []
            idx = 1
            for li in child.find_all("li", recursive=False):
                # Separate nested lists from item label
                parts: List[str] = []
                nested: List[str] = []
                for sub in li.children:
                    if isinstance(sub, Tag) and sub.name in ("ul", "ol"):
                        nested.extend(_blocks_to_markdown(sub, page_url, depth=depth + 1))
                    else:
                        parts.append(_inline_md(sub, page_url))
                item_txt = re.sub(r"\s+", " ", "".join(parts)).strip()
                prefix = f"{idx}." if name == "ol" else "-"
                if item_txt:
                    list_lines.append(f"{'  ' * depth}{prefix} {item_txt}")
                    idx += 1
                list_lines.extend(nested)
            if list_lines:
                blocks.append("\n".join(list_lines))
        elif name == "blockquote":
            inner_blocks = _blocks_to_markdown(child, page_url, depth=depth)
            if inner_blocks:
                quoted = "\n".join(f"> {line}" for b in inner_blocks for line in b.splitlines())
                blocks.append(quoted)
        elif name == "p":
            txt = re.sub(r"[ \t]+", " ", "".join(_inline_md(c, page_url) for c in child.children)).strip()
            if txt:
                blocks.append(txt)
        elif name == "hr":
            continue
        elif name in ("header",) and child.find("h1") is not None:
            blocks.extend(_blocks_to_markdown(child, page_url, depth=depth))
        elif name in ("section", "article", "main", "div", "body", "details", "figure", "figcaption", "dl", "dt", "dd"):
            blocks.extend(_blocks_to_markdown(child, page_url, depth=depth))
        else:
            txt = re.sub(r"\s+", " ", "".join(_inline_md(c, page_url) for c in child.children)).strip()
            if txt:
                blocks.append(txt)
    return blocks


def _pick_main_container(soup: BeautifulSoup) -> Tag:
    """Select the richest primary content element (article/main/role=main/body)."""
    for selector in (
        "main article",
        "article",
        "main",
        "[role='main']",
        ".markdown-body",
        ".doc-content",
        ".docs-content",
        ".rst-content",
        "#content",
    ):
        found = soup.select_one(selector)
        if isinstance(found, Tag) and len(found.get_text(" ", strip=True)) >= _MIN_MEANINGFUL_CHARS:
            return found
    body = soup.body
    return body if isinstance(body, Tag) else soup


def _derive_title(soup: BeautifulSoup, page_url: str) -> str:
    h1 = soup.find("h1")
    if isinstance(h1, Tag):
        h1_txt = re.sub(r"\s+", " ", h1.get_text(" ", strip=True)).rstrip("¶#").strip()
        if h1_txt:
            return h1_txt[:180]
    if soup.title and soup.title.string:
        title_txt = re.sub(r"\s+", " ", soup.title.string).strip()
        if title_txt:
            return title_txt[:180]
    og = soup.find("meta", property="og:title")
    if isinstance(og, Tag) and og.get("content"):
        return str(og["content"]).strip()[:180]
    parts = urlsplit(page_url)
    path_seg = parts.path.rstrip("/").split("/")[-1]
    return (path_seg or parts.hostname or "Web Page")[:180]


def extract_page_markdown(
    *,
    body: bytes,
    charset: str,
    content_type: str,
    page_url: str,
    root_origin: Optional[str] = None,
    min_chars: int = _MIN_MEANINGFUL_CHARS,
) -> ExtractedPage:
    """Convert raw HTML (or plain text / Markdown) bytes into a clean `ExtractedPage`."""
    decoded = body.decode(charset or "utf-8", errors="replace").strip()
    if not decoded:
        return ExtractedPage(
            url=page_url,
            canonical_url=None,
            title=page_url,
            markdown="",
            content_hash="",
            char_count=0,
            extraction_status="skipped_empty",
            skip_reason="empty_response_body",
        )

    # Plain text / Markdown pages pass directly through cleanly
    if content_type in ("text/markdown", "text/x-markdown", "text/plain"):
        if len(decoded) < min_chars:
            return ExtractedPage(
                url=page_url,
                canonical_url=None,
                title=_derive_title(BeautifulSoup("", "html.parser"), page_url),
                markdown="",
                content_hash="",
                char_count=len(decoded),
                extraction_status="skipped_insufficient",
                skip_reason=f"insufficient_content_chars:{len(decoded)}",
            )
        first_h1 = re.search(r"^#\s+(.+)$", decoded, re.MULTILINE)
        title = first_h1.group(1).strip()[:180] if first_h1 else (urlsplit(page_url).path.rstrip("/").split("/")[-1] or urlsplit(page_url).hostname or "Web Page")
        return ExtractedPage(
            url=page_url,
            canonical_url=page_url,
            title=title,
            markdown=decoded,
            content_hash=compute_content_hash(decoded),
            char_count=len(decoded),
            extraction_status="ok",
        )

    soup = BeautifulSoup(decoded, "lxml")

    # Discover internal links and canonical URL BEFORE removing nav/aside elements
    canonical = _extract_canonical(soup, page_url)
    discovered_links = _extract_links(soup, page_url, root_origin=root_origin)
    title = _derive_title(soup, page_url)

    # Strip non-content tags completely before extraction
    for tag in soup.find_all(list(_STRIP_TAGS)):
        if tag.name in ("header",) and tag.find("h1") is not None:
            continue
        tag.decompose()

    main_container = _pick_main_container(soup)
    blocks = _blocks_to_markdown(main_container, page_url)
    body_md = "\n\n".join(b for b in blocks if b.strip()).strip()

    # Ensure title heading appears at top if not already present
    if title and body_md and not body_md.lstrip().startswith("# "):
        markdown = f"# {title}\n\n{body_md}"
    else:
        markdown = body_md

    # Collapse excessive blank lines
    markdown = re.sub(r"\n{3,}", "\n\n", markdown).strip()

    # Measure meaningful non-whitespace characters
    meaningful_len = len(re.sub(r"[\s#|\-`*]+", "", body_md))
    if not body_md:
        return ExtractedPage(
            url=page_url,
            canonical_url=canonical,
            title=title,
            markdown="",
            content_hash="",
            char_count=0,
            discovered_links=discovered_links,
            extraction_status="skipped_empty",
            skip_reason="no_extractable_content",
        )

    if meaningful_len < min_chars:
        return ExtractedPage(
            url=page_url,
            canonical_url=canonical,
            title=title,
            markdown="",
            content_hash="",
            char_count=meaningful_len,
            discovered_links=discovered_links,
            extraction_status="skipped_insufficient",
            skip_reason=f"insufficient_content_chars:{meaningful_len}",
        )

    return ExtractedPage(
        url=page_url,
        canonical_url=canonical,
        title=title,
        markdown=markdown,
        content_hash=compute_content_hash(markdown),
        char_count=len(markdown),
        discovered_links=discovered_links,
        extraction_status="ok",
    )


def build_web_document_filename(page_title: str, page_url: str) -> str:
    """Create a safe `.md` filename compatible with RAGvion's existing ingestion parser."""
    raw = (page_title or "").strip()
    if not raw:
        parts = urlsplit(page_url)
        raw = f"{parts.hostname or 'web'}_{parts.path.strip('/').replace('/', '_')}"
    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", raw).strip("_.-") or "web_page"
    short_hash = hashlib.sha256(page_url.encode("utf-8")).hexdigest()[:8]
    return f"{slug[:90]}_{short_hash}.md"
