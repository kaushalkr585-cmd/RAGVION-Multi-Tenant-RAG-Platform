"""Per-User GitHub App / OAuth Repository Connector Service.

Supports:
1. Live GitHub REST API v3 via httpx with user OAuth tokens and optional GitHub App
   RS256 JWT installation tokens (strictly read from environment settings).
2. Repository listing, recursive Git Trees browsing, noise-directory filtering, and
   safe per-file size limits.
3. Commit SHA & blob SHA tracking for incremental synchronization.
4. Deterministic in-memory mock store for isolated pytest suites and offline preview
   when `GITHUB_MOCK_MODE=true`.
"""

from __future__ import annotations

import base64
from datetime import datetime, timedelta, timezone
import hashlib
import logging
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlencode

import httpx
from jose import jwt

from app.core.config import get_settings
from app.core.errors import AppException
from app.schemas.connectors import GitHubRepoItem, GitHubTreeFile

logger = logging.getLogger(__name__)

GITHUB_API_BASE = "https://api.github.com"
GITHUB_AUTH_BASE = "https://github.com"

_IGNORED_DIR_PARTS = frozenset({
    ".git",
    "node_modules",
    "dist",
    "build",
    "__pycache__",
    ".next",
    "venv",
    ".venv",
    ".mypy_cache",
    ".pytest_cache",
    "coverage",
    ".idea",
    ".vscode",
    "target",
})

_BINARY_DOC_EXTS = frozenset({".pdf", ".docx", ".xlsx"})
_DOC_EXTS = frozenset({".md", ".markdown", ".txt", ".rst", ".csv"})
_CONFIG_EXTS = frozenset({".json", ".yaml", ".yml", ".toml", ".ini", ".env.example"})
_CODE_EXTS = frozenset({
    ".py", ".ts", ".tsx", ".js", ".jsx", ".mjs", ".cjs", ".go", ".rs",
    ".java", ".kt", ".cs", ".cpp", ".c", ".h", ".sql", ".sh", ".html", ".css",
})
SUPPORTED_REPO_EXTS = _BINARY_DOC_EXTS | _DOC_EXTS | _CONFIG_EXTS | _CODE_EXTS

_REPO_NAME_RE = re.compile(r"^[A-Za-z0-9_.\-]+/[A-Za-z0-9_.\-]+$")


class GitHubConnectorError(AppException):
    """Raised when an operation against GitHub fails."""

    status_code = 502
    error_code = "GITHUB_CONNECTOR_ERROR"

    def __init__(self, message: str, status_code: int = 502) -> None:
        self.status_code = status_code
        super().__init__(message)


def validate_repo_full_name(repo: str) -> str:
    cleaned = (repo or "").strip().strip("/")
    if not _REPO_NAME_RE.match(cleaned) or ".." in cleaned:
        raise GitHubConnectorError(
            "Invalid repository format. Expected 'owner/repository'.", status_code=400
        )
    return cleaned


def validate_repo_path(path: str) -> str:
    cleaned = (path or "").strip().lstrip("/")
    if not cleaned or ".." in Path(cleaned).parts or "\\" in cleaned:
        raise GitHubConnectorError(f"Unsafe repository file path: '{path}'.", status_code=400)
    return cleaned


def _classify_repo_file(path: str) -> Tuple[bool, str]:
    parts = path.split("/")
    if any(p in _IGNORED_DIR_PARTS for p in parts[:-1]):
        return False, "ignored"
    name = parts[-1]
    low = name.lower()
    if low in ("dockerfile", "makefile"):
        return True, "config"
    if low.startswith("readme"):
        return True, "readme"
    if low.endswith(".env.example"):
        return True, "config"
    ext = Path(low).suffix
    if ext not in SUPPORTED_REPO_EXTS:
        return False, "unsupported"
    if ext in _DOC_EXTS or ext in _BINARY_DOC_EXTS or "docs/" in path.lower():
        return True, "docs"
    if ext in _CONFIG_EXTS:
        return True, "config"
    return True, "code"


def to_ingestion_filename(repo_full_name: str, path: str) -> str:
    """Convert repo path to a safe parser-compatible filename for RAGVION's ingestion pipeline."""
    safe_rel = path.replace("/", "__")
    repo_tag = repo_full_name.split("/")[-1]
    ext = Path(path.lower()).suffix
    if ext in (".pdf", ".docx", ".txt", ".md", ".markdown", ".csv", ".xlsx"):
        return f"{repo_tag}__{safe_rel}"[:240]
    # Code & config files parse cleanly as plain UTF-8 text preserving full path in filename.
    return f"{repo_tag}__{safe_rel}.txt"[:240]


def _sha1_blob(data: bytes) -> str:
    return hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()


# --- Deterministic mock store (used when GITHUB_MOCK_MODE=true) ---

_MOCK_REPOS: Dict[str, Dict[str, Any]] = {
    "demo/ragvion-docs": {
        "default_branch": "main",
        "private": False,
        "description": "RAGVION architecture docs, API notes, and retrieval modules.",
        "language": "Python",
        "commit_sha": "mockcommit001",
        "files": {
            "README.md": (
                "# RAGVION\n\nMulti-tenant RAG platform using FastAPI, Qdrant, BM25, "
                "Reciprocal Rank Fusion, and Cross-Encoder reranking.\n"
            ).encode("utf-8"),
            "docs/architecture.md": (
                "# Architecture\n\nRetrieval combines dense embeddings (BAAI/bge-small-en-v1.5) "
                "with per-tenant sharded BM25Okapi indexes, fused with RRF (k=60).\n"
            ).encode("utf-8"),
            "backend/app/retrieval.py": (
                '"""Hybrid retrieval helper."""\n\n'
                "def hybrid_search(query: str, top_k: int = 4):\n"
                "    return {'query': query, 'top_k': top_k, 'strategy': 'hybrid_rerank'}\n"
            ).encode("utf-8"),
            "node_modules/ignored/index.js": b"console.log('should never appear');",
        },
    },
    "demo/nexarion-core": {
        "default_branch": "main",
        "private": True,
        "description": "Multi-agent code review orchestration service.",
        "language": "TypeScript",
        "commit_sha": "mockcommit002",
        "files": {
            "README.md": (
                "# Nexarion\n\nCoordinates seven specialized code review agents "
                "for security, code quality, performance, documentation, and testing.\n"
            ).encode("utf-8"),
        },
    },
}


class GitHubClient:
    """Async/sync-friendly GitHub REST API v3 client with clean mock-mode fallback."""

    def __init__(self, *, mock_mode: Optional[bool] = None) -> None:
        settings = get_settings()
        has_live_creds = bool(settings.GITHUB_CLIENT_ID and settings.GITHUB_CLIENT_SECRET)
        if mock_mode is not None:
            self.mock_mode = mock_mode
        else:
            self.mock_mode = bool(settings.GITHUB_MOCK_MODE or not has_live_creds)
        self.app_id = settings.GITHUB_APP_ID
        self.app_slug = settings.GITHUB_APP_SLUG or "ragvion"
        self.client_id = settings.GITHUB_CLIENT_ID
        self.client_secret = settings.GITHUB_CLIENT_SECRET
        self.max_file_bytes = int(settings.GITHUB_MAX_FILE_BYTES)
        self.settings = settings

    @property
    def is_live_configured(self) -> bool:
        return bool(self.client_id and self.client_secret)

    def _load_private_key_pem(self) -> Optional[str]:
        if self.settings.GITHUB_PRIVATE_KEY_PEM:
            return self.settings.GITHUB_PRIVATE_KEY_PEM.replace("\\n", "\n")
        path = (self.settings.GITHUB_PRIVATE_KEY_PATH or "").strip()
        if path:
            p = Path(path)
            if p.exists() and p.is_file():
                return p.read_text(encoding="utf-8")
        return None

    def create_app_jwt(self) -> Optional[str]:
        """Mint a short-lived RS256 GitHub App JWT (used only for installation API calls)."""
        pem = self._load_private_key_pem()
        if not pem or not self.app_id:
            return None
        now = int(datetime.now(timezone.utc).timestamp())
        payload = {"iat": now - 60, "exp": now + 540, "iss": str(self.app_id)}
        return jwt.encode(payload, pem, algorithm="RS256")

    def build_oauth_url(self, *, state: str, redirect_uri: str) -> str:
        params = {
            "client_id": self.client_id or "mock-client-id",
            "redirect_uri": redirect_uri,
            "state": state,
        }
        return f"{GITHUB_AUTH_BASE}/login/oauth/authorize?{urlencode(params)}"

    def build_app_install_url(self) -> str:
        return f"{GITHUB_AUTH_BASE}/apps/{self.app_slug}/installations/new"

    def exchange_oauth_code(self, *, code: str, redirect_uri: str) -> Dict[str, Any]:
        """Exchange an OAuth authorization code for user access token & optional refresh token."""
        if self.mock_mode:
            return {
                "access_token": "mock_gh_access_token",
                "refresh_token": None,
                "expires_in": None,
                "login": "demo-github-user",
                "name": "Demo GitHub User",
                "user_id": "90001",
                "avatar_url": None,
            }
        try:
            with httpx.Client(timeout=15.0) as client:
                tok_res = client.post(
                    f"{GITHUB_AUTH_BASE}/login/oauth/access_token",
                    headers={"Accept": "application/json"},
                    data={
                        "client_id": self.client_id,
                        "client_secret": self.client_secret,
                        "code": code,
                        "redirect_uri": redirect_uri,
                    },
                )
                tok_res.raise_for_status()
                tok_data = tok_res.json()
                if "error" in tok_data or not tok_data.get("access_token"):
                    msg = tok_data.get("error_description") or tok_data.get("error") or "OAuth exchange failed."
                    raise GitHubConnectorError(f"GitHub authorization failed: {msg}", status_code=400)
                access_token = tok_data["access_token"]
                user_res = client.get(
                    f"{GITHUB_API_BASE}/user",
                    headers=self._headers(access_token),
                )
                user_res.raise_for_status()
                profile = user_res.json()
                return {
                    "access_token": access_token,
                    "refresh_token": tok_data.get("refresh_token"),
                    "expires_in": tok_data.get("expires_in"),
                    "login": profile.get("login"),
                    "name": profile.get("name") or profile.get("login"),
                    "user_id": str(profile.get("id", "")),
                    "avatar_url": profile.get("avatar_url"),
                }
        except GitHubConnectorError:
            raise
        except httpx.HTTPError as exc:
            raise GitHubConnectorError(f"Failed to communicate with GitHub OAuth: {exc}") from exc

    @staticmethod
    def _headers(access_token: str) -> Dict[str, str]:
        return {
            "Authorization": f"Bearer {access_token}",
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
        }

    def _raise_for_github_status(self, res: httpx.Response, context: str) -> None:
        if res.status_code == 401:
            raise GitHubConnectorError(
                "GitHub authorization expired or was revoked. Please reconnect GitHub.", status_code=401
            )
        if res.status_code == 403 and res.headers.get("X-RateLimit-Remaining") == "0":
            raise GitHubConnectorError(
                "GitHub API rate limit reached. Please wait a moment and try again.", status_code=429
            )
        if res.status_code == 404:
            raise GitHubConnectorError(f"GitHub resource not found ({context}).", status_code=404)
        if res.status_code >= 400:
            raise GitHubConnectorError(f"GitHub API error ({res.status_code}) while {context}.")

    def list_repos(self, *, access_token: Optional[str], search: str = "") -> List[GitHubRepoItem]:
        term = (search or "").strip().lower()
        if self.mock_mode:
            items: List[GitHubRepoItem] = []
            for full, meta in _MOCK_REPOS.items():
                if term and term not in full.lower() and term not in str(meta.get("description", "")).lower():
                    continue
                owner, name = full.split("/", 1)
                items.append(
                    GitHubRepoItem(
                        full_name=full,
                        name=name,
                        owner=owner,
                        default_branch=meta["default_branch"],
                        private=bool(meta["private"]),
                        description=meta.get("description"),
                        html_url=f"https://github.com/{full}",
                        language=meta.get("language"),
                    )
                )
            return items

        if not access_token:
            raise GitHubConnectorError("GitHub is not connected. Please connect your account.", status_code=401)
        repos: List[GitHubRepoItem] = []
        try:
            with httpx.Client(timeout=20.0) as client:
                for page in range(1, 4):
                    res = client.get(
                        f"{GITHUB_API_BASE}/user/repos",
                        headers=self._headers(access_token),
                        params={"per_page": 100, "sort": "updated", "page": page},
                    )
                    self._raise_for_github_status(res, "listing repositories")
                    batch = res.json() or []
                    for r in batch:
                        full = str(r.get("full_name", ""))
                        if term and term not in full.lower() and term not in str(r.get("description") or "").lower():
                            continue
                        repos.append(
                            GitHubRepoItem(
                                full_name=full,
                                name=str(r.get("name", "")),
                                owner=str((r.get("owner") or {}).get("login", "")),
                                default_branch=str(r.get("default_branch") or "main"),
                                private=bool(r.get("private", False)),
                                description=r.get("description"),
                                html_url=r.get("html_url"),
                                pushed_at=r.get("pushed_at"),
                                language=r.get("language"),
                            )
                        )
                    if len(batch) < 100:
                        break
        except GitHubConnectorError:
            raise
        except httpx.HTTPError as exc:
            raise GitHubConnectorError(f"Failed to list GitHub repositories: {exc}") from exc
        return repos

    def get_branch_and_commit_sha(
        self,
        *,
        access_token: Optional[str],
        repo: str,
        branch: Optional[str] = None,
    ) -> Tuple[str, str]:
        full = validate_repo_full_name(repo)
        if self.mock_mode:
            meta = _MOCK_REPOS.get(full)
            if not meta:
                raise GitHubConnectorError(f"Mock repository '{full}' not found.", status_code=404)
            return branch or str(meta["default_branch"]), str(meta["commit_sha"])

        if not access_token:
            raise GitHubConnectorError("GitHub is not connected.", status_code=401)
        try:
            with httpx.Client(timeout=20.0) as client:
                target_branch = (branch or "").strip()
                if not target_branch:
                    repo_res = client.get(f"{GITHUB_API_BASE}/repos/{full}", headers=self._headers(access_token))
                    self._raise_for_github_status(repo_res, f"reading {full}")
                    target_branch = str(repo_res.json().get("default_branch") or "main")
                ref_res = client.get(
                    f"{GITHUB_API_BASE}/repos/{full}/branches/{target_branch}",
                    headers=self._headers(access_token),
                )
                self._raise_for_github_status(ref_res, f"reading branch '{target_branch}' of {full}")
                sha = str(((ref_res.json() or {}).get("commit") or {}).get("sha") or "")
                return target_branch, sha
        except GitHubConnectorError:
            raise
        except httpx.HTTPError as exc:
            raise GitHubConnectorError(f"Failed to read branch metadata for {full}: {exc}") from exc

    def list_repo_tree(
        self,
        *,
        access_token: Optional[str],
        repo: str,
        branch: Optional[str] = None,
        search: str = "",
        category: Optional[str] = None,
    ) -> Tuple[str, str, List[GitHubTreeFile]]:
        full = validate_repo_full_name(repo)
        term = (search or "").strip().lower()
        cat_filter = (category or "").strip().lower()
        resolved_branch, commit_sha = self.get_branch_and_commit_sha(
            access_token=access_token, repo=full, branch=branch
        )

        if self.mock_mode:
            meta = _MOCK_REPOS[full]
            files: List[GitHubTreeFile] = []
            for p, data in sorted(meta["files"].items()):
                ok, cat = _classify_repo_file(p)
                if not ok:
                    continue
                if term and term not in p.lower():
                    continue
                if cat_filter and cat != cat_filter:
                    continue
                files.append(
                    GitHubTreeFile(
                        path=p,
                        name=Path(p).name,
                        sha=_sha1_blob(data),
                        size_bytes=len(data),
                        category=cat,
                    )
                )
            return resolved_branch, commit_sha, files

        if not access_token:
            raise GitHubConnectorError("GitHub is not connected.", status_code=401)
        try:
            with httpx.Client(timeout=25.0) as client:
                res = client.get(
                    f"{GITHUB_API_BASE}/repos/{full}/git/trees/{commit_sha}",
                    headers=self._headers(access_token),
                    params={"recursive": "1"},
                )
                self._raise_for_github_status(res, f"listing files in {full}")
                tree = (res.json() or {}).get("tree") or []
        except GitHubConnectorError:
            raise
        except httpx.HTTPError as exc:
            raise GitHubConnectorError(f"Failed to list repository tree for {full}: {exc}") from exc

        files = []
        for entry in tree:
            if entry.get("type") != "blob":
                continue
            p = str(entry.get("path") or "")
            size = int(entry.get("size") or 0)
            if not p or size > self.max_file_bytes:
                continue
            ok, cat = _classify_repo_file(p)
            if not ok:
                continue
            if term and term not in p.lower():
                continue
            if cat_filter and cat != cat_filter:
                continue
            files.append(
                GitHubTreeFile(
                    path=p,
                    name=Path(p).name,
                    sha=str(entry.get("sha") or ""),
                    size_bytes=size,
                    category=cat,
                )
            )
        files.sort(key=lambda f: (0 if f.category == "readme" else (1 if f.category == "docs" else 2), f.path.lower()))
        return resolved_branch, commit_sha, files

    def fetch_file_bytes(
        self,
        *,
        access_token: Optional[str],
        repo: str,
        path: str,
        ref: str,
    ) -> Tuple[bytes, str]:
        """Download a single repository file and return `(raw_bytes, blob_sha)`."""
        full = validate_repo_full_name(repo)
        safe_path = validate_repo_path(path)
        if self.mock_mode:
            meta = _MOCK_REPOS.get(full)
            if not meta or safe_path not in meta["files"]:
                raise GitHubConnectorError(f"File '{safe_path}' not found in '{full}'.", status_code=404)
            data = meta["files"][safe_path]
            return data, _sha1_blob(data)

        if not access_token:
            raise GitHubConnectorError("GitHub is not connected.", status_code=401)
        try:
            with httpx.Client(timeout=25.0) as client:
                res = client.get(
                    f"{GITHUB_API_BASE}/repos/{full}/contents/{safe_path}",
                    headers=self._headers(access_token),
                    params={"ref": ref},
                )
                self._raise_for_github_status(res, f"downloading {safe_path}")
                payload = res.json() or {}
                if payload.get("type") != "file":
                    raise GitHubConnectorError(f"'{safe_path}' is not a regular file.", status_code=400)
                size = int(payload.get("size") or 0)
                if size > self.max_file_bytes:
                    raise GitHubConnectorError(
                        f"'{safe_path}' exceeds maximum allowed size ({self.max_file_bytes // 1024} KB).",
                        status_code=413,
                    )
                blob_sha = str(payload.get("sha") or "")
                raw_b64 = payload.get("content")
                if raw_b64 and payload.get("encoding") == "base64":
                    data = base64.b64decode(raw_b64)
                else:
                    dl_url = payload.get("download_url")
                    if not dl_url:
                        raise GitHubConnectorError(f"No downloadable content returned for '{safe_path}'.")
                    raw_res = client.get(dl_url, headers=self._headers(access_token))
                    self._raise_for_github_status(raw_res, f"fetching raw content for {safe_path}")
                    data = raw_res.content
                if len(data) > self.max_file_bytes:
                    raise GitHubConnectorError(
                        f"'{safe_path}' exceeds maximum allowed size ({self.max_file_bytes // 1024} KB).",
                        status_code=413,
                    )
                return data, blob_sha
        except GitHubConnectorError:
            raise
        except httpx.HTTPError as exc:
            raise GitHubConnectorError(f"Failed to download '{safe_path}' from {full}: {exc}") from exc


def update_mock_repo_file(repo: str, path: str, content: bytes, commit_sha: str) -> None:
    """Helper strictly for tests to simulate a new commit modifying a file."""
    meta = _MOCK_REPOS[repo]
    meta["files"][path] = content
    meta["commit_sha"] = commit_sha
