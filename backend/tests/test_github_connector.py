"""Integration & security tests for the GitHub Repository Connector."""

import pytest
from fastapi.testclient import TestClient

from app.connectors.github import (
    GitHubClient,
    GitHubConnectorError,
    update_mock_repo_file,
    validate_repo_full_name,
    validate_repo_path,
)
from tests.helpers import register_and_login


def test_github_validation_rejects_traversal_and_bad_repo_names():
    assert validate_repo_full_name("owner/repo-name") == "owner/repo-name"
    with pytest.raises(GitHubConnectorError):
        validate_repo_full_name("../evil/repo")
    with pytest.raises(GitHubConnectorError):
        validate_repo_full_name("not-a-repo")
    assert validate_repo_path("docs/architecture.md") == "docs/architecture.md"
    with pytest.raises(GitHubConnectorError):
        validate_repo_path("../../etc/passwd")
    with pytest.raises(GitHubConnectorError):
        validate_repo_path("foo\\bar.py")


def test_github_status_oauth_csrf_and_disconnect(client: TestClient):
    status_res = client.get("/api/v1/connectors/github/status")
    assert status_res.status_code == 200
    body = status_res.json()
    assert body["connected"] is True
    assert body["mode"] == "mock"
    assert body["app_slug"] == "ragvion"

    url_res = client.get("/api/v1/connectors/github/oauth/url")
    assert url_res.status_code == 200
    url_data = url_res.json()
    assert "state" in url_data and "github.com/login/oauth/authorize" in url_data["auth_url"]

    # Callback rejects forged/mismatched CSRF state
    bad_cb = client.post(
        "/api/v1/connectors/github/oauth/callback",
        json={"code": "validcode123", "state": "invalid.state.token"},
    )
    assert bad_cb.status_code in (400, 401, 403)

    # Valid callback succeeds and persists encrypted mock token
    good_cb = client.post(
        "/api/v1/connectors/github/oauth/callback",
        json={"code": "validcode123", "state": url_data["state"], "installation_id": "12345"},
    )
    assert good_cb.status_code == 200
    assert good_cb.json()["login"] == "demo-github-user"

    # Cross-user CSRF state rejection
    _, other_headers = register_and_login(client, email="other-gh@example.com")
    wrong_user_cb = client.post(
        "/api/v1/connectors/github/oauth/callback",
        json={"code": "validcode123", "state": url_data["state"]},
        headers=other_headers,
    )
    assert wrong_user_cb.status_code == 403

    # Disconnect succeeds and actually disconnects even in mock mode
    disc = client.post("/api/v1/connectors/github/disconnect")
    assert disc.status_code == 200
    assert disc.json()["connected"] is False
    assert disc.json()["login"] is None

    # Disconnected status persists and blocks repo access until reconnected
    after_disc = client.get("/api/v1/connectors/github/status")
    assert after_disc.status_code == 200
    assert after_disc.json()["connected"] is False
    assert client.get("/api/v1/connectors/github/repos").status_code == 401

    # Reconnect restores connected state cleanly
    url_res2 = client.get("/api/v1/connectors/github/oauth/url").json()
    reconn = client.post(
        "/api/v1/connectors/github/oauth/callback",
        json={"code": "mock-oauth-code", "state": url_res2["state"]},
    )
    assert reconn.status_code == 200
    assert reconn.json()["connected"] is True
    assert reconn.json()["login"] == "demo-github-user"


def test_github_repo_list_tree_filtering_import_and_incremental_sha_sync(client: TestClient):
    # List repos
    repos_res = client.get("/api/v1/connectors/github/repos")
    assert repos_res.status_code == 200
    repos = repos_res.json()["repos"]
    assert any(r["full_name"] == "demo/ragvion-docs" for r in repos)

    # Browse tree: node_modules must be filtered out
    tree_res = client.get("/api/v1/connectors/github/tree?repo=demo/ragvion-docs")
    assert tree_res.status_code == 200
    tree = tree_res.json()
    paths = [f["path"] for f in tree["files"]]
    assert "README.md" in paths
    assert "docs/architecture.md" in paths
    assert "backend/app/retrieval.py" in paths
    assert not any("node_modules" in p for p in paths)

    # Import README.md + docs/architecture.md
    imp_res = client.post(
        "/api/v1/connectors/github/import",
        json={
            "repo": "demo/ragvion-docs",
            "paths": ["README.md", "docs/architecture.md"],
            "strategy": "recursive",
        },
    )
    assert imp_res.status_code == 200
    imp = imp_res.json()
    assert imp["indexed_count"] == 2
    assert imp["skipped_count"] == 0
    assert imp["failed_count"] == 0
    assert imp["total_chunks_created"] >= 2

    # Incremental re-sync with no changes skips both files!
    sync_same = client.post(
        "/api/v1/connectors/github/sync",
        json={
            "repo": "demo/ragvion-docs",
            "paths": ["README.md", "docs/architecture.md"],
        },
    )
    assert sync_same.status_code == 200
    same_body = sync_same.json()
    assert same_body["indexed_count"] == 0
    assert same_body["skipped_count"] == 2

    # Modify README.md in mock store -> incremental sync re-indexes ONLY README.md!
    original = (
        "# RAGVION\n\nMulti-tenant RAG platform using FastAPI, Qdrant, BM25, "
        "Reciprocal Rank Fusion, and Cross-Encoder reranking.\n"
    ).encode("utf-8")
    try:
        update_mock_repo_file(
            "demo/ragvion-docs",
            "README.md",
            original + b"\nUpdated architecture note for commit 2.\n",
            "mockcommit002_updated",
        )
        tree_after = client.get("/api/v1/connectors/github/tree?repo=demo/ragvion-docs").json()
        by_path = {f["path"]: f for f in tree_after["files"]}
        assert by_path["README.md"]["outdated"] is True
        assert by_path["docs/architecture.md"]["outdated"] is False

        sync_upd = client.post(
            "/api/v1/connectors/github/sync",
            json={
                "repo": "demo/ragvion-docs",
                "paths": ["README.md", "docs/architecture.md"],
            },
        )
        assert sync_upd.status_code == 200
        upd_body = sync_upd.json()
        assert upd_body["indexed_count"] == 1
        assert upd_body["skipped_count"] == 1
        assert upd_body["commit_sha"] == "mockcommit002_updated"

        # Cross-tenant isolation: User B cannot see User A's imported GitHub documents
        _, user_b_headers = register_and_login(client, email="tenant-b-gh@example.com")
        b_docs = client.get("/api/v1/documents", headers=user_b_headers).json()
        assert b_docs == [] or all(d.get("source") != "github" for d in (b_docs if isinstance(b_docs, list) else b_docs.get("documents", [])))
    finally:
        update_mock_repo_file("demo/ragvion-docs", "README.md", original, "mockcommit001")
