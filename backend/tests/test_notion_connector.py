"""Tests for Notion Public OAuth Connector (converters, OAuth CSRF, import, sync, isolation)."""

from __future__ import annotations

from app.connectors.notion import (
    _MOCK_ITEMS,
    blocks_to_markdown,
    database_to_markdown,
    extract_property_text,
    update_mock_notion_item,
)


def _auth_header(client, email: str = "notion-tester@example.com") -> dict[str, str]:
    res = client.post(
        "/api/v1/auth/register",
        json={"email": email, "password": "StrongPassword!123", "name": "Notion Tester"},
    )
    if res.status_code in (200, 201):
        token = res.json()["access_token"]
    else:
        login = client.post(
            "/api/v1/auth/login",
            json={"email": email, "password": "StrongPassword!123"},
        )
        assert login.status_code == 200, login.text
        token = login.json()["access_token"]
    return {"Authorization": f"Bearer {token}"}


def test_blocks_to_markdown_handles_nested_rich_blocks():
    blocks = [
        {
            "type": "heading_1",
            "heading_1": {"rich_text": [{"plain_text": "Release Notes", "annotations": {}}]},
        },
        {
            "type": "paragraph",
            "paragraph": {
                "rich_text": [
                    {"plain_text": "Read ", "annotations": {}},
                    {
                        "plain_text": "the docs",
                        "annotations": {"bold": True},
                        "href": "https://example.com/docs",
                    },
                ]
            },
        },
        {
            "type": "bulleted_list_item",
            "bulleted_list_item": {"rich_text": [{"plain_text": "Parent item", "annotations": {}}]},
            "_children": [
                {
                    "type": "to_do",
                    "to_do": {
                        "checked": True,
                        "rich_text": [{"plain_text": "Nested task", "annotations": {}}],
                    },
                }
            ],
        },
        {
            "type": "code",
            "code": {
                "language": "python",
                "rich_text": [{"plain_text": "print('hello')", "annotations": {}}],
            },
        },
        {
            "type": "table",
            "table": {"has_column_header": True},
            "_children": [
                {
                    "type": "table_row",
                    "table_row": {
                        "cells": [
                            [{"plain_text": "Key"}],
                            [{"plain_text": "Value"}],
                        ]
                    },
                },
                {
                    "type": "table_row",
                    "table_row": {
                        "cells": [
                            [{"plain_text": "Mode"}],
                            [{"plain_text": "OAuth"}],
                        ]
                    },
                },
            ],
        },
    ]

    md = blocks_to_markdown(blocks)
    assert "# Release Notes" in md
    assert "[**the docs**](https://example.com/docs)" in md
    assert "- Parent item" in md
    assert "  - [x] Nested task" in md
    assert "```python\nprint('hello')\n```" in md
    assert "| Key | Value |\n| --- | --- |\n| Mode | OAuth |" in md


def test_database_to_markdown_renders_schema_and_rows():
    schema = {
        "Name": {"type": "title"},
        "Owner": {"type": "select"},
        "Done": {"type": "checkbox"},
    }
    rows = [
        {
            "url": "https://www.notion.so/row-1",
            "properties": {
                "Name": {"type": "title", "title": [{"plain_text": "Ship Notion"}]},
                "Owner": {"type": "select", "select": {"name": "Platform"}},
                "Done": {"type": "checkbox", "checkbox": True},
            },
        }
    ]
    assert extract_property_text({"type": "multi_select", "multi_select": [{"name": "a"}, {"name": "b"}]}) == "a, b"
    md = database_to_markdown(
        title="Roadmap",
        url="https://www.notion.so/roadmap",
        last_edited_time="2026-12-28T00:00:00Z",
        schema_properties=schema,
        rows=rows,
    )
    assert "# Roadmap" in md
    assert "| Name | Done | Owner |" in md
    assert "| Ship Notion | Yes | Platform |" in md
    assert "### [Ship Notion](https://www.notion.so/row-1)" in md


def test_notion_oauth_status_list_import_sync_and_disconnect(client):
    headers = _auth_header(client, "notion-flow@example.com")

    # 1. Status starts connected in mock mode
    st = client.get("/api/v1/connectors/notion/status", headers=headers)
    assert st.status_code == 200, st.text
    assert st.json()["connected"] is True
    assert st.json()["mode"] == "mock"

    # 2. OAuth URL returns CSRF-protected state + Notion authorize endpoint
    url_res = client.get("/api/v1/connectors/notion/oauth/url", headers=headers)
    assert url_res.status_code == 200, url_res.text
    url_data = url_res.json()
    assert "https://api.notion.com/v1/oauth/authorize" in url_data["auth_url"]
    assert url_data["state"]

    # Reject mismatched user OAuth state
    other_headers = _auth_header(client, "notion-other@example.com")
    bad_cb = client.post(
        "/api/v1/connectors/notion/oauth/callback",
        headers=other_headers,
        json={"code": "fake-code", "state": url_data["state"]},
    )
    assert bad_cb.status_code == 403

    # Accept valid OAuth callback for original user
    good_cb = client.post(
        "/api/v1/connectors/notion/oauth/callback",
        headers=headers,
        json={"code": "fake-code", "state": url_data["state"]},
    )
    assert good_cb.status_code == 200, good_cb.text
    assert good_cb.json()["connected"] is True

    # 3. List pages & databases
    pages_res = client.get("/api/v1/connectors/notion/pages", headers=headers)
    assert pages_res.status_code == 200, pages_res.text
    pages = pages_res.json()["pages"]
    assert len(pages) == 3
    assert any(p["object_type"] == "database" for p in pages)

    page_id = "11111111-1111-1111-1111-111111111111"
    orig_entry = dict(_MOCK_ITEMS[page_id])

    try:
        # 4. Import a page
        imp = client.post(
            "/api/v1/connectors/notion/import",
            headers=headers,
            json={"page_ids": [page_id], "strategy": "recursive"},
        )
        assert imp.status_code == 200, imp.text
        imp_data = imp.json()
        assert imp_data["indexed_count"] == 1
        assert imp_data["total_chunks_created"] >= 1

        # 5. Re-sync unchanged page -> skipped
        sync_skip = client.post(
            "/api/v1/connectors/notion/sync",
            headers=headers,
            json={"page_ids": [page_id]},
        )
        assert sync_skip.status_code == 200, sync_skip.text
        assert sync_skip.json()["skipped_count"] == 1
        assert sync_skip.json()["indexed_count"] == 0

        # 6. Simulate Notion page edit -> re-sync re-indexes it
        update_mock_notion_item(
            page_id,
            markdown="# Updated Architecture\n\nNow with Notion Public OAuth sync support!\n",
            last_edited_time="2026-12-28T02:00:00.000Z",
        )
        sync_upd = client.post(
            "/api/v1/connectors/notion/sync",
            headers=headers,
            json={"page_ids": [page_id]},
        )
        assert sync_upd.status_code == 200, sync_upd.text
        assert sync_upd.json()["indexed_count"] == 1
    finally:
        _MOCK_ITEMS[page_id] = orig_entry

    # 7. Disconnect preserves imported docs and blocks further listing
    disc = client.post("/api/v1/connectors/notion/disconnect", headers=headers)
    assert disc.status_code == 200, disc.text
    assert disc.json()["connected"] is False

    blocked = client.get("/api/v1/connectors/notion/pages", headers=headers)
    assert blocked.status_code == 401
