"""Per-User Notion Public OAuth Connector Service.

Supports:
1. Notion Public Integration OAuth 2.0 flow (authorize URL + HTTP Basic token exchange).
2. Rate-limit aware Notion REST API client (`httpx`) with automatic `429 Retry-After`
   handling and ~3 req/s request pacing.
3. Discovery of shared pages and databases via `POST /v1/search`.
4. Recursive block-to-Markdown conversion (headings, lists, to-dos, quotes, callouts,
   toggles, code blocks, tables, equations, bookmarks, rich-text annotations).
5. Database schema + row query conversion into structured Markdown tables.
6. Deterministic in-memory mock store for pytest suites and offline preview when
   `NOTION_MOCK_MODE=true` or live OAuth credentials are absent.
"""

from __future__ import annotations

import base64
import hashlib
import logging
import re
import time
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlencode

import httpx

from app.core.config import get_settings
from app.core.errors import AppException
from app.schemas.connectors import NotionPageItem

logger = logging.getLogger(__name__)

NOTION_API_BASE = "https://api.notion.com/v1"
_NOTION_ID_RE = re.compile(r"^[0-9a-fA-F\-]{8,64}$")
_SAFE_FILENAME_RE = re.compile(r"[^a-zA-Z0-9._\-]+")


class NotionConnectorError(AppException):
    """Raised when an operation against the Notion API fails."""

    status_code = 502
    error_code = "NOTION_CONNECTOR_ERROR"

    def __init__(self, message: str, status_code: int = 502) -> None:
        self.status_code = status_code
        super().__init__(message)


def normalize_notion_id(raw_id: str) -> str:
    """Validate and return a clean Notion UUID/ID string."""
    cleaned = (raw_id or "").strip()
    if not _NOTION_ID_RE.match(cleaned):
        raise NotionConnectorError(f"Invalid Notion page/database ID: '{raw_id}'.", status_code=400)
    return cleaned


def to_notion_filename(title: str, page_id: str, object_type: str = "page") -> str:
    """Convert a Notion title into a safe `.md` filename compatible with RAGvion ingestion."""
    slug = _SAFE_FILENAME_RE.sub("_", (title or "Untitled").strip()).strip("_.") or "Untitled"
    short_id = normalize_notion_id(page_id).replace("-", "")[:8]
    prefix = "db_" if object_type == "database" else ""
    return f"notion__{prefix}{slug[:120]}_{short_id}.md"[:240]


def canonical_notion_key(page_id: str, object_type: str = "page") -> str:
    """Stable rename-safe key stored in DocumentRecord.canonical_url."""
    clean_id = normalize_notion_id(page_id).replace("-", "")
    kind = "database" if object_type == "database" else "page"
    return f"notion://{kind}/{clean_id}"


def extract_rich_text(rich_text: Optional[List[Dict[str, Any]]], *, markdown: bool = True) -> str:
    """Flatten Notion rich_text arrays into clean plain text or inline Markdown."""
    if not rich_text:
        return ""
    parts: List[str] = []
    for seg in rich_text:
        if not isinstance(seg, dict):
            continue
        text = str(seg.get("plain_text") or "")
        if not text:
            continue
        if not markdown:
            parts.append(text)
            continue
        ann = seg.get("annotations") or {}
        if ann.get("code"):
            text = f"`{text}`"
        else:
            if ann.get("bold"):
                text = f"**{text}**"
            if ann.get("italic"):
                text = f"*{text}*"
            if ann.get("strikethrough"):
                text = f"~~{text}~~"
        href = seg.get("href") or ((seg.get("text") or {}).get("link") or {}).get("url")
        if href and str(href).startswith(("http://", "https://")):
            text = f"[{text}]({href})"
        parts.append(text)
    return "".join(parts)


def extract_icon(icon: Optional[Dict[str, Any]]) -> Optional[str]:
    if not isinstance(icon, dict):
        return None
    kind = icon.get("type")
    if kind == "emoji":
        return str(icon.get("emoji") or "")
    if kind == "external":
        return str((icon.get("external") or {}).get("url") or "")
    if kind == "file":
        return str((icon.get("file") or {}).get("url") or "")
    return None


def extract_notion_title(obj: Dict[str, Any]) -> str:
    """Extract display title from either a Notion page or database payload."""
    if obj.get("object") == "database":
        title = extract_rich_text(obj.get("title"), markdown=False).strip()
        return title or "Untitled Database"

    props = obj.get("properties") or {}
    if isinstance(props, dict):
        for prop in props.values():
            if isinstance(prop, dict) and prop.get("type") == "title":
                title = extract_rich_text(prop.get("title"), markdown=False).strip()
                if title:
                    return title
    return "Untitled Page"


def extract_property_text(prop: Dict[str, Any]) -> str:
    """Convert any Notion database property value into a compact readable string."""
    if not isinstance(prop, dict):
        return ""
    ptype = prop.get("type")
    val = prop.get(ptype) if ptype else None
    if val is None:
        return ""

    if ptype in ("title", "rich_text"):
        return extract_rich_text(val, markdown=False).strip()
    if ptype == "number":
        return str(val)
    if ptype == "checkbox":
        return "Yes" if val else "No"
    if ptype in ("select", "status"):
        return str(val.get("name") or "") if isinstance(val, dict) else ""
    if ptype == "multi_select":
        return ", ".join(str(item.get("name") or "") for item in val if isinstance(item, dict) and item.get("name"))
    if ptype == "date":
        if not isinstance(val, dict):
            return ""
        start = str(val.get("start") or "")
        end = str(val.get("end") or "")
        return f"{start} -> {end}" if end else start
    if ptype in ("url", "email", "phone_number"):
        return str(val)
    if ptype == "people":
        return ", ".join(str(p.get("name") or p.get("id") or "") for p in val if isinstance(p, dict))
    if ptype == "relation":
        return f"{len(val)} linked" if isinstance(val, list) and val else ""
    if ptype == "formula":
        if isinstance(val, dict):
            ftype = val.get("type")
            return str(val.get(ftype) or "") if ftype else ""
    if ptype == "rollup":
        if isinstance(val, dict):
            rtype = val.get("type")
            if rtype == "array":
                return ", ".join(extract_property_text(item) for item in (val.get("array") or []) if isinstance(item, dict))
            return str(val.get(rtype) or "") if rtype else ""
    if ptype in ("created_time", "last_edited_time"):
        return str(val)
    if ptype in ("created_by", "last_edited_by"):
        return str(val.get("name") or "") if isinstance(val, dict) else ""
    return ""


def _escape_md_cell(value: str) -> str:
    return value.replace("|", "\\|").replace("\r", " ").replace("\n", " ").strip()


def blocks_to_markdown(blocks: List[Dict[str, Any]], indent_level: int = 0) -> str:
    """Convert a tree of Notion block objects (with optional `_children`) into clean Markdown."""
    lines: List[str] = []
    indent = "  " * indent_level
    numbered_counter = 0

    for block in blocks:
        if not isinstance(block, dict):
            continue
        btype = str(block.get("type") or "")
        data = block.get(btype) if isinstance(block.get(btype), dict) else {}
        children: List[Dict[str, Any]] = block.get("_children") or []

        if btype != "numbered_list_item":
            numbered_counter = 0

        if btype == "heading_1":
            txt = extract_rich_text(data.get("rich_text"))
            if txt:
                lines.append(f"# {txt}")
        elif btype == "heading_2":
            txt = extract_rich_text(data.get("rich_text"))
            if txt:
                lines.append(f"## {txt}")
        elif btype == "heading_3":
            txt = extract_rich_text(data.get("rich_text"))
            if txt:
                lines.append(f"### {txt}")
        elif btype == "paragraph":
            txt = extract_rich_text(data.get("rich_text"))
            if txt:
                lines.append(f"{indent}{txt}")
        elif btype == "bulleted_list_item":
            txt = extract_rich_text(data.get("rich_text"))
            if txt:
                lines.append(f"{indent}- {txt}")
        elif btype == "numbered_list_item":
            numbered_counter += 1
            txt = extract_rich_text(data.get("rich_text"))
            if txt:
                lines.append(f"{indent}{numbered_counter}. {txt}")
        elif btype == "to_do":
            txt = extract_rich_text(data.get("rich_text"))
            checked = "x" if data.get("checked") else " "
            if txt:
                lines.append(f"{indent}- [{checked}] {txt}")
        elif btype == "quote":
            txt = extract_rich_text(data.get("rich_text"))
            if txt:
                lines.append(f"{indent}> {txt}")
        elif btype == "callout":
            txt = extract_rich_text(data.get("rich_text"))
            icon = extract_icon(data.get("icon")) or "Note"
            if txt:
                lines.append(f"{indent}> **{icon}** {txt}")
        elif btype == "toggle":
            txt = extract_rich_text(data.get("rich_text"))
            if txt:
                lines.append(f"{indent}- **{txt}**")
        elif btype == "code":
            code = extract_rich_text(data.get("rich_text"), markdown=False)
            lang = str(data.get("language") or "").strip()
            if code:
                lines.append(f"```{lang}\n{code}\n```")
        elif btype == "equation":
            expr = str(data.get("expression") or "").strip()
            if expr:
                lines.append(f"$$\n{expr}\n$$")
        elif btype == "divider":
            lines.append("---")
        elif btype == "bookmark":
            url = str(data.get("url") or "").strip()
            caption = extract_rich_text(data.get("caption"), markdown=False).strip()
            if url:
                lines.append(f"{indent}- [{caption or url}]({url})")
        elif btype == "embed":
            url = str(data.get("url") or "").strip()
            if url:
                lines.append(f"{indent}- Embed: {url}")
        elif btype == "table":
            table_rows = [
                c for c in children if isinstance(c, dict) and c.get("type") == "table_row"
            ]
            has_header = bool(data.get("has_column_header", True))
            if table_rows:
                rendered_rows: List[str] = []
                for idx, r in enumerate(table_rows):
                    cells = (r.get("table_row") or {}).get("cells") or []
                    row_vals = [_escape_md_cell(extract_rich_text(c, markdown=False)) for c in cells]
                    rendered_rows.append("| " + " | ".join(row_vals) + " |")
                    if idx == 0 and has_header and row_vals:
                        rendered_rows.append("| " + " | ".join("---" for _ in row_vals) + " |")
                lines.append("\n".join(rendered_rows))
            # Avoid double-rendering table_row children below
            continue
        elif btype == "child_page":
            title = str(data.get("title") or "").strip()
            if title:
                lines.append(f"{indent}- Child page: {title}")
        elif btype == "child_database":
            title = str(data.get("title") or "").strip()
            if title:
                lines.append(f"{indent}- Child database: {title}")
        elif btype == "table_of_contents":
            pass
        else:
            txt = extract_rich_text(data.get("rich_text"))
            if txt:
                lines.append(f"{indent}{txt}")

        if children:
            child_md = blocks_to_markdown(
                children,
                indent_level=indent_level + (1 if btype in ("bulleted_list_item", "numbered_list_item", "to_do", "toggle") else 0),
            )
            if child_md:
                lines.append(child_md)

    return "\n\n".join(line for line in lines if line.strip())


def database_to_markdown(
    *,
    title: str,
    url: Optional[str],
    last_edited_time: Optional[str],
    schema_properties: Dict[str, Any],
    rows: List[Dict[str, Any]],
) -> str:
    """Render a Notion database schema and rows into clean, RAG-friendly Markdown."""
    header_lines = [f"# {title}", "", "Type: Notion Database"]
    if url:
        header_lines.append(f"Source URL: {url}")
    if last_edited_time:
        header_lines.append(f"Last Edited: {last_edited_time}")

    col_names = [
        name for name, meta in schema_properties.items()
        if isinstance(meta, dict) and meta.get("type") not in ("button", "verification")
    ]
    # Put title column first for readability.
    col_names.sort(key=lambda n: (0 if (schema_properties.get(n) or {}).get("type") == "title" else 1, n.lower()))

    if not rows:
        header_lines.extend(["", "_No rows found in this database._"])
        return "\n".join(header_lines) + "\n"

    sections = ["\n".join(header_lines), ""]
    if col_names and len(col_names) <= 10:
        sections.append("| " + " | ".join(_escape_md_cell(c) for c in col_names) + " |")
        sections.append("| " + " | ".join("---" for _ in col_names) + " |")
        for r in rows:
            props = r.get("properties") or {}
            vals = [_escape_md_cell(extract_property_text(props.get(c) or {})) for c in col_names]
            sections.append("| " + " | ".join(vals) + " |")
        sections.append("")

    # Also emit structured per-row bullets for richer semantic chunk retrieval.
    sections.append("## Records")
    for r in rows:
        row_title = extract_notion_title(r)
        row_url = r.get("url")
        props = r.get("properties") or {}
        heading = f"### {row_title}"
        if row_url:
            heading = f"### [{row_title}]({row_url})"
        row_lines = [heading]
        for c in col_names:
            prop_obj = props.get(c) or {}
            if prop_obj.get("type") == "title":
                continue
            val_txt = extract_property_text(prop_obj)
            if val_txt:
                row_lines.append(f"- **{c}**: {val_txt}")
        sections.append("\n".join(row_lines))

    return "\n\n".join(sections).strip() + "\n"


# --- Deterministic mock store (used when NOTION_MOCK_MODE=true or creds unset) ---

_MOCK_WORKSPACE_NAME = "RAGvion Demo Workspace"
_MOCK_ITEMS: Dict[str, Dict[str, Any]] = {
    "11111111-1111-1111-1111-111111111111": {
        "id": "11111111-1111-1111-1111-111111111111",
        "object": "page",
        "title": "RAGvion Product Architecture",
        "url": "https://www.notion.so/ragvion-demo/RAGvion-Product-Architecture-11111111",
        "icon": "📐",
        "parent_type": "workspace",
        "last_edited_time": "2026-12-27T10:30:00.000Z",
        "markdown": (
            "# RAGvion Product Architecture\n\n"
            "Source URL: https://www.notion.so/ragvion-demo/RAGvion-Product-Architecture-11111111\n\n"
            "## Retrieval Stack\n\n"
            "- Dense vector search using BAAI/bge-small-en-v1.5 stored in Qdrant.\n"
            "- Sparse lexical retrieval using per-tenant BM25Okapi indexes.\n"
            "- Reciprocal Rank Fusion (k=60) followed by Cross-Encoder reranking.\n\n"
            "## Guardrails\n\n"
            "Every response is checked for grounding, inline citations, and hallucination risk before delivery.\n"
        ),
    },
    "22222222-2222-2222-2222-222222222222": {
        "id": "22222222-2222-2222-2222-222222222222",
        "object": "page",
        "title": "Onboarding Runbook",
        "url": "https://www.notion.so/ragvion-demo/Onboarding-Runbook-22222222",
        "icon": "📘",
        "parent_type": "workspace",
        "last_edited_time": "2026-12-26T14:15:00.000Z",
        "markdown": (
            "# Onboarding Runbook\n\n"
            "Source URL: https://www.notion.so/ragvion-demo/Onboarding-Runbook-22222222\n\n"
            "1. Connect Google Drive, GitHub, or Notion from the Documents Vault.\n"
            "2. Select chunking strategy (recursive, semantic, or sentence).\n"
            "3. Wait for live 7-stage ingestion to finish in the Activity Monitor.\n"
        ),
    },
    "33333333-3333-3333-3333-333333333333": {
        "id": "33333333-3333-3333-3333-333333333333",
        "object": "database",
        "title": "Q4 Launch Roadmap",
        "url": "https://www.notion.so/ragvion-demo/Q4-Launch-Roadmap-33333333",
        "icon": "🗺️",
        "parent_type": "workspace",
        "last_edited_time": "2026-12-27T18:00:00.000Z",
        "markdown": (
            "# Q4 Launch Roadmap\n\n"
            "Type: Notion Database\n"
            "Source URL: https://www.notion.so/ragvion-demo/Q4-Launch-Roadmap-33333333\n\n"
            "| Feature | Owner | Status |\n"
            "| --- | --- | --- |\n"
            "| Notion OAuth Connector | Platform Team | In Progress |\n"
            "| Unified SSE Ingestion Monitor | Core Team | Completed |\n"
            "| Hybrid Knowledge Mode | Retrieval Team | Completed |\n"
        ),
    },
}


def update_mock_notion_item(page_id: str, *, markdown: str, last_edited_time: str) -> None:
    """Test helper to simulate an updated Notion page for incremental sync verification."""
    item = _MOCK_ITEMS[page_id]
    item["markdown"] = markdown
    item["last_edited_time"] = last_edited_time


class NotionClient:
    """Notion Public OAuth REST client with rate pacing, backoff, and mock-mode fallback."""

    def __init__(self, *, mock_mode: Optional[bool] = None) -> None:
        settings = get_settings()
        has_live_creds = bool(settings.NOTION_CLIENT_ID and settings.NOTION_CLIENT_SECRET)
        if mock_mode is not None:
            self.mock_mode = mock_mode
        else:
            self.mock_mode = bool(settings.NOTION_MOCK_MODE or not has_live_creds)
        self.client_id = settings.NOTION_CLIENT_ID
        self.client_secret = settings.NOTION_CLIENT_SECRET
        self.api_version = settings.NOTION_API_VERSION or "2022-06-28"
        self.max_db_rows = int(settings.NOTION_MAX_DATABASE_ROWS)
        self.max_block_depth = int(settings.NOTION_MAX_BLOCK_DEPTH)
        self.min_request_interval = float(settings.NOTION_REQUEST_INTERVAL_SECONDS)
        self._last_request_ts = 0.0

    @property
    def is_live_configured(self) -> bool:
        return bool(self.client_id and self.client_secret)

    def build_oauth_url(self, *, state: str, redirect_uri: str) -> str:
        params = {
            "client_id": self.client_id or "mock-notion-client-id",
            "response_type": "code",
            "owner": "user",
            "redirect_uri": redirect_uri,
            "state": state,
        }
        return f"{NOTION_API_BASE}/oauth/authorize?{urlencode(params)}"

    def exchange_oauth_code(self, *, code: str, redirect_uri: str) -> Dict[str, Any]:
        """Exchange a Notion OAuth authorization code using HTTP Basic authentication."""
        if self.mock_mode:
            return {
                "access_token": "mock_notion_access_token",
                "bot_id": "mock-notion-bot-001",
                "workspace_id": "mock-notion-ws-001",
                "workspace_name": _MOCK_WORKSPACE_NAME,
                "workspace_icon": "❄️",
                "owner_name": "Demo Notion User",
                "owner_email": "demo@ragvion.local",
            }
        try:
            basic_raw = f"{self.client_id}:{self.client_secret}".encode("utf-8")
            basic_b64 = base64.b64encode(basic_raw).decode("ascii")
            with httpx.Client(timeout=20.0) as client:
                res = client.post(
                    f"{NOTION_API_BASE}/oauth/token",
                    headers={
                        "Authorization": f"Basic {basic_b64}",
                        "Content-Type": "application/json",
                        "Notion-Version": self.api_version,
                    },
                    json={
                        "grant_type": "authorization_code",
                        "code": code,
                        "redirect_uri": redirect_uri,
                    },
                )
                data = res.json() if res.content else {}
                if res.status_code >= 400 or not data.get("access_token"):
                    msg = data.get("error_description") or data.get("error") or f"HTTP {res.status_code}"
                    raise NotionConnectorError(f"Notion authorization failed: {msg}", status_code=400)
                owner = data.get("owner") or {}
                user_obj = owner.get("user") if isinstance(owner, dict) else {}
                person_obj = (user_obj or {}).get("person") if isinstance(user_obj, dict) else {}
                return {
                    "access_token": data["access_token"],
                    "bot_id": data.get("bot_id"),
                    "workspace_id": data.get("workspace_id"),
                    "workspace_name": data.get("workspace_name") or "Notion Workspace",
                    "workspace_icon": data.get("workspace_icon"),
                    "owner_name": (user_obj or {}).get("name"),
                    "owner_email": (person_obj or {}).get("email"),
                }
        except NotionConnectorError:
            raise
        except httpx.HTTPError as exc:
            raise NotionConnectorError(f"Failed to communicate with Notion OAuth: {exc}") from exc

    def _headers(self, access_token: str) -> Dict[str, str]:
        return {
            "Authorization": f"Bearer {access_token}",
            "Content-Type": "application/json",
            "Notion-Version": self.api_version,
        }

    def _pace(self) -> None:
        if self.min_request_interval <= 0:
            return
        now = time.monotonic()
        wait = self.min_request_interval - (now - self._last_request_ts)
        if wait > 0:
            time.sleep(wait)
        self._last_request_ts = time.monotonic()

    def _request(
        self,
        client: httpx.Client,
        method: str,
        path: str,
        *,
        access_token: str,
        json_body: Optional[Dict[str, Any]] = None,
        params: Optional[Dict[str, Any]] = None,
        context: str = "calling Notion API",
    ) -> Dict[str, Any]:
        url = f"{NOTION_API_BASE}{path}"
        for attempt in range(3):
            self._pace()
            res = client.request(
                method,
                url,
                headers=self._headers(access_token),
                json=json_body,
                params=params,
            )
            if res.status_code == 429 and attempt < 2:
                retry_after_raw = res.headers.get("Retry-After")
                try:
                    sleep_s = min(10.0, max(0.5, float(retry_after_raw or 1.2)))
                except ValueError:
                    sleep_s = 1.2
                time.sleep(sleep_s)
                continue
            if res.status_code == 401:
                raise NotionConnectorError(
                    "Notion authorization expired or was revoked. Please reconnect Notion.",
                    status_code=401,
                )
            if res.status_code == 403:
                raise NotionConnectorError(
                    "Notion denied access to this page. Reconnect Notion and share the page with RAGvion.",
                    status_code=403,
                )
            if res.status_code == 404:
                raise NotionConnectorError(f"Notion item not found ({context}).", status_code=404)
            if res.status_code == 429:
                raise NotionConnectorError(
                    "Notion API rate limit reached. Please wait a moment and retry.",
                    status_code=429,
                )
            if res.status_code >= 400:
                err_msg = ""
                try:
                    err_msg = str((res.json() or {}).get("message") or "")
                except Exception:
                    err_msg = ""
                suffix = f": {err_msg}" if err_msg else ""
                raise NotionConnectorError(f"Notion API error ({res.status_code}) while {context}{suffix}.")
            return res.json() if res.content else {}
        raise NotionConnectorError(f"Notion API retries exhausted while {context}.")

    def list_items(
        self,
        *,
        access_token: Optional[str],
        search: str = "",
        object_type: Optional[str] = None,
    ) -> List[NotionPageItem]:
        term = (search or "").strip().lower()
        type_filter = (object_type or "").strip().lower()

        if self.mock_mode:
            items: List[NotionPageItem] = []
            for entry in _MOCK_ITEMS.values():
                if type_filter in ("page", "database") and entry["object"] != type_filter:
                    continue
                if term and term not in str(entry["title"]).lower():
                    continue
                items.append(
                    NotionPageItem(
                        id=entry["id"],
                        object_type=entry["object"],
                        title=entry["title"],
                        url=entry.get("url"),
                        icon=entry.get("icon"),
                        parent_type=entry.get("parent_type"),
                        last_edited_time=entry.get("last_edited_time"),
                        archived=False,
                    )
                )
            items.sort(key=lambda i: (i.last_edited_time or ""), reverse=True)
            return items

        if not access_token:
            raise NotionConnectorError("Notion is not connected. Click 'Connect Notion' first.", status_code=401)

        items = []
        cursor: Optional[str] = None
        try:
            with httpx.Client(timeout=25.0) as client:
                for _ in range(5):
                    body: Dict[str, Any] = {
                        "page_size": 100,
                        "sort": {"direction": "descending", "timestamp": "last_edited_time"},
                    }
                    if search.strip():
                        body["query"] = search.strip()
                    if type_filter in ("page", "database"):
                        body["filter"] = {"value": type_filter, "property": "object"}
                    if cursor:
                        body["start_cursor"] = cursor

                    data = self._request(
                        client,
                        "POST",
                        "/search",
                        access_token=access_token,
                        json_body=body,
                        context="searching Notion pages",
                    )
                    for obj in data.get("results") or []:
                        if obj.get("archived") or obj.get("in_trash"):
                            continue
                        obj_type = str(obj.get("object") or "page")
                        if obj_type not in ("page", "database"):
                            continue
                        parent = obj.get("parent") or {}
                        items.append(
                            NotionPageItem(
                                id=str(obj.get("id") or ""),
                                object_type=obj_type,
                                title=extract_notion_title(obj),
                                url=obj.get("url"),
                                icon=extract_icon(obj.get("icon")),
                                parent_type=str(parent.get("type") or "") if isinstance(parent, dict) else None,
                                last_edited_time=obj.get("last_edited_time"),
                                archived=bool(obj.get("archived")),
                            )
                        )
                    if not data.get("has_more") or not data.get("next_cursor"):
                        break
                    cursor = str(data["next_cursor"])
        except NotionConnectorError:
            raise
        except httpx.HTTPError as exc:
            raise NotionConnectorError(f"Failed to list Notion pages: {exc}") from exc
        return items

    def get_item_metadata(self, *, access_token: Optional[str], page_id: str) -> NotionPageItem:
        """Fetch lightweight metadata for a single page or database (auto-detects object type)."""
        clean_id = normalize_notion_id(page_id)
        if self.mock_mode:
            entry = _MOCK_ITEMS.get(clean_id)
            if not entry:
                raise NotionConnectorError(f"Mock Notion item '{clean_id}' not found.", status_code=404)
            return NotionPageItem(
                id=entry["id"],
                object_type=entry["object"],
                title=entry["title"],
                url=entry.get("url"),
                icon=entry.get("icon"),
                parent_type=entry.get("parent_type"),
                last_edited_time=entry.get("last_edited_time"),
                archived=False,
            )

        if not access_token:
            raise NotionConnectorError("Notion is not connected.", status_code=401)
        try:
            with httpx.Client(timeout=20.0) as client:
                try:
                    obj = self._request(
                        client,
                        "GET",
                        f"/pages/{clean_id}",
                        access_token=access_token,
                        context=f"reading page {clean_id}",
                    )
                except NotionConnectorError as exc:
                    if exc.status_code not in (400, 404):
                        raise
                    obj = self._request(
                        client,
                        "GET",
                        f"/databases/{clean_id}",
                        access_token=access_token,
                        context=f"reading database {clean_id}",
                    )
                obj_type = str(obj.get("object") or "page")
                parent = obj.get("parent") or {}
                return NotionPageItem(
                    id=str(obj.get("id") or clean_id),
                    object_type=obj_type,
                    title=extract_notion_title(obj),
                    url=obj.get("url"),
                    icon=extract_icon(obj.get("icon")),
                    parent_type=str(parent.get("type") or "") if isinstance(parent, dict) else None,
                    last_edited_time=obj.get("last_edited_time"),
                    archived=bool(obj.get("archived") or obj.get("in_trash")),
                )
        except NotionConnectorError:
            raise
        except httpx.HTTPError as exc:
            raise NotionConnectorError(f"Failed to read Notion item metadata: {exc}") from exc

    def _fetch_block_children(
        self,
        client: httpx.Client,
        *,
        access_token: str,
        block_id: str,
        depth: int = 0,
    ) -> List[Dict[str, Any]]:
        if depth > self.max_block_depth:
            return []
        collected: List[Dict[str, Any]] = []
        cursor: Optional[str] = None
        while len(collected) < 500:
            params: Dict[str, Any] = {"page_size": 100}
            if cursor:
                params["start_cursor"] = cursor
            data = self._request(
                client,
                "GET",
                f"/blocks/{block_id}/children",
                access_token=access_token,
                params=params,
                context=f"reading blocks for {block_id}",
            )
            results = data.get("results") or []
            for block in results:
                if not isinstance(block, dict):
                    continue
                btype = str(block.get("type") or "")
                # Skip fetching child pages/databases recursively inside body to avoid exploding crawl scope.
                if (
                    block.get("has_children")
                    and btype not in ("child_page", "child_database")
                    and depth < self.max_block_depth
                ):
                    block["_children"] = self._fetch_block_children(
                        client,
                        access_token=access_token,
                        block_id=str(block.get("id") or ""),
                        depth=depth + 1,
                    )
                collected.append(block)
            if not data.get("has_more") or not data.get("next_cursor"):
                break
            cursor = str(data["next_cursor"])
        return collected

    def fetch_item_markdown(
        self,
        *,
        access_token: Optional[str],
        item: NotionPageItem,
    ) -> Tuple[bytes, str]:
        """Fetch a Notion page or database as UTF-8 Markdown bytes and its SHA-256 hash."""
        if self.mock_mode:
            entry = _MOCK_ITEMS.get(item.id)
            if not entry:
                raise NotionConnectorError(f"Mock Notion item '{item.id}' not found.", status_code=404)
            data = str(entry["markdown"]).encode("utf-8")
            return data, hashlib.sha256(data).hexdigest()

        if not access_token:
            raise NotionConnectorError("Notion is not connected.", status_code=401)

        try:
            with httpx.Client(timeout=30.0) as client:
                if item.object_type == "database":
                    db_obj = self._request(
                        client,
                        "GET",
                        f"/databases/{item.id}",
                        access_token=access_token,
                        context=f"reading database schema {item.id}",
                    )
                    rows: List[Dict[str, Any]] = []
                    cursor: Optional[str] = None
                    while len(rows) < self.max_db_rows:
                        body: Dict[str, Any] = {"page_size": min(100, self.max_db_rows - len(rows))}
                        if cursor:
                            body["start_cursor"] = cursor
                        res = self._request(
                            client,
                            "POST",
                            f"/databases/{item.id}/query",
                            access_token=access_token,
                            json_body=body,
                            context=f"querying database {item.id}",
                        )
                        rows.extend(r for r in (res.get("results") or []) if not r.get("archived"))
                        if not res.get("has_more") or not res.get("next_cursor"):
                            break
                        cursor = str(res["next_cursor"])
                    md_text = database_to_markdown(
                        title=extract_notion_title(db_obj) or item.title,
                        url=db_obj.get("url") or item.url,
                        last_edited_time=db_obj.get("last_edited_time") or item.last_edited_time,
                        schema_properties=db_obj.get("properties") or {},
                        rows=rows[: self.max_db_rows],
                    )
                else:
                    blocks = self._fetch_block_children(
                        client,
                        access_token=access_token,
                        block_id=item.id,
                        depth=0,
                    )
                    body_md = blocks_to_markdown(blocks)
                    header = [f"# {item.title}"]
                    if item.url:
                        header.append(f"Source URL: {item.url}")
                    if item.last_edited_time:
                        header.append(f"Last Edited: {item.last_edited_time}")
                    md_text = "\n\n".join(["\n".join(header), body_md]).strip() + "\n"
        except NotionConnectorError:
            raise
        except httpx.HTTPError as exc:
            raise NotionConnectorError(f"Failed to fetch Notion content for '{item.title}': {exc}") from exc

        if not md_text.strip():
            md_text = f"# {item.title}\n\n_(No readable text blocks found.)_\n"
        raw_bytes = md_text.encode("utf-8")
        return raw_bytes, hashlib.sha256(raw_bytes).hexdigest()
