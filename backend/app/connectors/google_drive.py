"""Per-User Google Drive OAuth2 Connector & Drive v3 Document Service.

Provides production-grade per-user Google Drive integration:
1. Per-user OAuth2 Credential reconstruction, automatic refresh, and revocation detection.
2. Live Google Drive v3 folder browsing, breadcrumbs, search, and pagination.
3. Google Workspace export (Google Docs -> DOCX, Google Sheets -> XLSX) & binary download.
4. Incremental change detection via Google Drive Changes API (startPageToken + changes.list).
5. Deterministic in-memory mock store for isolated pytest suites when GOOGLE_DRIVE_MOCK_MODE=true.
"""

from datetime import datetime, timedelta, timezone
import io
import json
import logging
import re
from typing import Any, Callable, Dict, List, Optional, Tuple

from app.core.config import get_settings
from app.core.errors import AppException
from app.core.security import decrypt_oauth_token, encrypt_oauth_token
from app.schemas.connectors import GoogleDriveBreadcrumb, GoogleDriveFile

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt", ".md", ".markdown", ".csv", ".xlsx"}
FOLDER_MIME_TYPE = "application/vnd.google-apps.folder"
GDOC_MIME_TYPE = "application/vnd.google-apps.document"
GSHEET_MIME_TYPE = "application/vnd.google-apps.spreadsheet"

DRIVE_OAUTH_SCOPES = [
    "openid",
    "email",
    "profile",
    "https://www.googleapis.com/auth/drive.readonly",
    "https://www.googleapis.com/auth/drive.file",
]

MIME_TYPE_MAP = {
    "application/pdf": ".pdf",
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document": ".docx",
    "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet": ".xlsx",
    "text/csv": ".csv",
    "text/plain": ".txt",
    "text/markdown": ".md",
    GDOC_MIME_TYPE: ".docx",
    GSHEET_MIME_TYPE: ".xlsx",
}


class GoogleDriveConnectorError(AppException):
    """Raised when an operation against Google Drive fails."""

    status_code = 502
    error_code = "GOOGLE_DRIVE_CONNECTOR_ERROR"

    def __init__(self, message: str, status_code: int = 502) -> None:
        self.status_code = status_code
        super().__init__(message)


_DRIVE_FOLDER_URL_RE = re.compile(r"https?://drive\.google\.com/drive/(?:u/\d+/)?folders/([A-Za-z0-9_-]+)")
_DRIVE_FILE_URL_RE = re.compile(r"https?://(?:drive|docs)\.google\.com/[^\s]*?/d/([A-Za-z0-9_-]+)")
_DRIVE_OPEN_ID_RE = re.compile(r"https?://drive\.google\.com/(?:open|uc)\?[^\s]*\bid=([A-Za-z0-9_-]+)")


def extract_drive_target(raw: Optional[str]) -> Tuple[Optional[str], Optional[str]]:
    """Extract ('folder' | 'file', id) when a Google Drive/Docs URL is pasted."""
    text = (raw or "").strip()
    if not text:
        return None, None
    m_folder = _DRIVE_FOLDER_URL_RE.search(text)
    if m_folder:
        return "folder", m_folder.group(1)
    m_file = _DRIVE_FILE_URL_RE.search(text)
    if m_file:
        return "file", m_file.group(1)
    m_open = _DRIVE_OPEN_ID_RE.search(text)
    if m_open:
        return "file", m_open.group(1)
    return None, None


def extract_drive_folder_id(raw: Optional[str]) -> str:
    """Normalize either a raw folder ID or a pasted Drive folder URL into a clean folder ID."""
    kind, target_id = extract_drive_target(raw)
    if kind == "folder" and target_id:
        return target_id
    return (raw or "").strip()


def _escape_drive_query(term: str) -> str:
    return (term or "").replace("\\", "\\\\").replace("'", "\\'").strip()


def _normalize_drive_filename(name: str, mime: str) -> Tuple[str, bool]:
    export_ext = MIME_TYPE_MAP.get(mime)
    is_folder = mime == FOLDER_MIME_TYPE
    is_supported = (
        not is_folder
        and (
            any(name.lower().endswith(ext) for ext in SUPPORTED_EXTENSIONS)
            or mime in (GDOC_MIME_TYPE, GSHEET_MIME_TYPE)
        )
    )
    if export_ext and "." not in name:
        name = f"{name}{export_ext}"
    return name, is_supported


def _to_drive_file(item: Dict[str, Any]) -> GoogleDriveFile:
    mime = item.get("mimeType", "application/octet-stream")
    raw_name = item.get("name", "Untitled")
    is_folder = mime == FOLDER_MIME_TYPE
    name, is_supported = _normalize_drive_filename(raw_name, mime)
    return GoogleDriveFile(
        id=str(item.get("id", "")),
        name=name,
        mime_type=mime,
        size_bytes=int(item.get("size", 0) or 0),
        modified_time=item.get("modifiedTime"),
        is_supported=is_supported,
        is_folder=is_folder,
        parents=list(item.get("parents") or []),
        web_view_link=item.get("webViewLink"),
        thumbnail_link=item.get("thumbnailLink"),
        ingested_status=None,
    )


def resolve_user_drive_credentials(drive_row: Any, db: Any) -> Any:
    """Decrypt user's OAuth tokens, auto-refresh if expired, and persist refreshed credentials."""
    from google.auth.exceptions import RefreshError
    from google.auth.transport.requests import Request as GoogleAuthRequest
    from google.oauth2.credentials import Credentials

    if not drive_row or not drive_row.connected or drive_row.token_revoked:
        raise GoogleDriveConnectorError(
            "Google Drive is not connected for this account. Click 'Connect Google Drive' to authorize access.",
            status_code=401,
        )

    access_token = decrypt_oauth_token(drive_row.encrypted_access_token)
    refresh_token = decrypt_oauth_token(drive_row.encrypted_refresh_token)
    if not access_token and not refresh_token:
        raise GoogleDriveConnectorError(
            "Missing OAuth credentials for Google Drive. Please reconnect your Google account.",
            status_code=401,
        )

    settings = get_settings()
    scopes = [s for s in (drive_row.granted_scopes or "").split() if s] or DRIVE_OAUTH_SCOPES
    expiry_naive = None
    if drive_row.token_expiry:
        expiry_dt = drive_row.token_expiry
        if expiry_dt.tzinfo is not None:
            expiry_naive = expiry_dt.astimezone(timezone.utc).replace(tzinfo=None)
        else:
            expiry_naive = expiry_dt

    creds = Credentials(
        token=access_token,
        refresh_token=refresh_token,
        token_uri="https://oauth2.googleapis.com/token",
        client_id=settings.GOOGLE_CLIENT_ID,
        client_secret=settings.GOOGLE_CLIENT_SECRET,
        scopes=scopes,
        expiry=expiry_naive,
    )

    now_naive = datetime.now(timezone.utc).replace(tzinfo=None)
    needs_refresh = not creds.token or (expiry_naive is not None and expiry_naive <= now_naive + timedelta(seconds=90))
    if needs_refresh:
        if not creds.refresh_token:
            drive_row.connected = False
            drive_row.token_revoked = True
            drive_row.last_error = "Google Drive access token expired without refresh token. Please reconnect."
            db.commit()
            raise GoogleDriveConnectorError(drive_row.last_error, status_code=401)
        try:
            creds.refresh(GoogleAuthRequest())
            drive_row.encrypted_access_token = encrypt_oauth_token(creds.token)
            if creds.expiry:
                drive_row.token_expiry = creds.expiry.replace(tzinfo=timezone.utc)
            drive_row.token_revoked = False
            drive_row.last_error = None
            db.commit()
        except RefreshError as exc:
            drive_row.connected = False
            drive_row.token_revoked = True
            drive_row.last_error = (
                "Google Drive access expired or was revoked. Please reconnect Google Drive."
            )
            db.commit()
            raise GoogleDriveConnectorError(drive_row.last_error, status_code=401) from exc

    return creds


class GoogleDriveClient:
    """Client for interacting with Google Drive v3 REST API using per-user OAuth or mock mode."""

    def __init__(self, mock_mode: Optional[bool] = None) -> None:
        self.settings = get_settings()
        self.mock_mode = (
            mock_mode
            if mock_mode is not None
            else bool(self.settings.GOOGLE_DRIVE_MOCK_MODE)
        )
        self._mock_files: Dict[str, Tuple[GoogleDriveFile, bytes]] = {}
        if self.mock_mode:
            self._init_mock_fixtures()

    def _init_mock_fixtures(self) -> None:
        """Seed deterministic mock files ONLY when mock mode is enabled for tests."""
        astronomy_bytes = self._build_mock_pdf(
            title="Introduction to Astronomy and Astrophysics",
            paragraphs=[
                (
                    "Astronomy is the scientific study of celestial objects, space, and the physical universe. "
                    "Our solar system consists of the Sun and eight planets: Mercury, Venus, Earth, Mars, "
                    "Jupiter, Saturn, Uranus, and Neptune. Jupiter is the largest planet, known for its Great Red Spot."
                ),
                (
                    "When a massive star exhausts its nuclear fuel, it may undergo core collapse, producing a supernova "
                    "and leaving behind a neutron star or a stellar-mass black hole. An event horizon is the boundary "
                    "marking the limits of a black hole where escape velocity exceeds the speed of light."
                ),
                (
                    "Astronomers discover exoplanets primarily through two methods: the transit method, where an exoplanet "
                    "crosses in front of its host star causing a dip in brightness, and the radial velocity method."
                ),
            ],
        )

        f1 = GoogleDriveFile(
            id="gdrive-astronomy-101",
            name="astronomy.pdf",
            mime_type="application/pdf",
            size_bytes=len(astronomy_bytes),
            modified_time="2026-11-20T10:00:00Z",
            is_supported=True,
            parents=["root"],
        )

        quantum_text = (
            "# Quantum Computing Fundamentals\n\n"
            "Quantum computers harness superposition and entanglement to perform specific calculations exponentially "
            "faster than classical supercomputers. Qubits can exist in a linear combination of states |0> and |1>."
        )
        quantum_bytes = quantum_text.encode("utf-8")

        f2 = GoogleDriveFile(
            id="gdrive-quantum-202",
            name="quantum_computing.md",
            mime_type="text/markdown",
            size_bytes=len(quantum_bytes),
            modified_time="2026-11-22T14:30:00Z",
            is_supported=True,
            parents=["root"],
        )

        unsupported_file = GoogleDriveFile(
            id="gdrive-archive-303",
            name="telescope_firmware.bin",
            mime_type="application/octet-stream",
            size_bytes=1048576,
            modified_time="2026-11-15T08:12:00Z",
            is_supported=False,
            parents=["root"],
        )

        self._mock_files["gdrive-astronomy-101"] = (f1, astronomy_bytes)
        self._mock_files["gdrive-quantum-202"] = (f2, quantum_bytes)
        self._mock_files["gdrive-archive-303"] = (unsupported_file, b"\x00\x01\x02\x03")

    def _build_mock_pdf(self, title: str, paragraphs: List[str]) -> bytes:
        try:
            from reportlab.lib.pagesizes import letter
            from reportlab.pdfgen import canvas

            buf = io.BytesIO()
            c = canvas.Canvas(buf, pagesize=letter)
            y = 750
            c.setFont("Helvetica-Bold", 16)
            c.drawString(50, y, title)
            y -= 40

            c.setFont("Helvetica", 10)
            for para in paragraphs:
                words = para.split()
                line = ""
                for w in words:
                    test_line = f"{line} {w}".strip()
                    if len(test_line) > 85:
                        c.drawString(50, y, line)
                        y -= 15
                        line = w
                    else:
                        line = test_line
                if line:
                    c.drawString(50, y, line)
                    y -= 25

            c.save()
            return buf.getvalue()
        except ImportError:
            return f"{title}\n\n" + "\n\n".join(paragraphs).encode("utf-8")

    def register_mock_file(
        self,
        file_id: str,
        filename: str,
        content_bytes: bytes,
        mime_type: str = "text/plain",
        modified_time: str = "2026-11-25T12:00:00Z",
    ) -> None:
        gfile = GoogleDriveFile(
            id=file_id,
            name=filename,
            mime_type=mime_type,
            size_bytes=len(content_bytes),
            modified_time=modified_time,
            is_supported=any(filename.lower().endswith(ext) for ext in SUPPORTED_EXTENSIONS),
            parents=["root"],
        )
        self._mock_files[file_id] = (gfile, content_bytes)

    def remove_mock_file(self, file_id: str) -> None:
        self._mock_files.pop(file_id, None)

    def _build_service(self, credentials: Any = None) -> Tuple[Any, Optional[str]]:
        from googleapiclient.discovery import build

        if credentials is not None:
            service = build("drive", "v3", credentials=credentials, cache_discovery=False)
            return service, None

        creds_data = self.settings.GOOGLE_DRIVE_SERVICE_ACCOUNT_INFO
        if not creds_data:
            raise GoogleDriveConnectorError(
                "Google Drive is not connected for this account. Click 'Connect Google Drive' to authorize access.",
                status_code=401,
            )

        from google.oauth2 import service_account

        service_email: Optional[str] = None
        if creds_data.startswith("{"):
            info = json.loads(creds_data)
            service_email = info.get("client_email")
            sa_creds = service_account.Credentials.from_service_account_info(
                info, scopes=["https://www.googleapis.com/auth/drive.readonly"]
            )
        else:
            sa_creds = service_account.Credentials.from_service_account_file(
                creds_data, scopes=["https://www.googleapis.com/auth/drive.readonly"]
            )
            service_email = getattr(sa_creds, "service_account_email", None)
        return build("drive", "v3", credentials=sa_creds, cache_discovery=False), service_email

    def _resolve_breadcrumbs(self, service: Any, folder_id: Optional[str]) -> List[GoogleDriveBreadcrumb]:
        crumbs: List[GoogleDriveBreadcrumb] = [GoogleDriveBreadcrumb(id="root", name="My Drive")]
        if not folder_id or folder_id == "root":
            return crumbs

        trail: List[GoogleDriveBreadcrumb] = []
        cursor: Optional[str] = folder_id
        visited: set[str] = set()
        for _ in range(6):
            if not cursor or cursor == "root" or cursor in visited:
                break
            visited.add(cursor)
            try:
                meta = service.files().get(
                    fileId=cursor,
                    supportsAllDrives=True,
                    fields="id, name, parents",
                ).execute()
                trail.append(GoogleDriveBreadcrumb(id=meta["id"], name=meta.get("name") or cursor))
                parents = meta.get("parents") or []
                cursor = parents[0] if parents else None
            except Exception:
                if cursor == folder_id:
                    short_id = f"{cursor[:10]}..." if len(cursor) > 12 else cursor
                    trail.append(GoogleDriveBreadcrumb(id=cursor, name=f"Folder ({short_id})"))
                break
        trail.reverse()
        return crumbs + trail

    def test_connection(
        self,
        folder_id: Optional[str] = None,
        credentials: Any = None,
        account_email: Optional[str] = None,
    ) -> Dict[str, Any]:
        target_folder = folder_id or self.settings.GOOGLE_DRIVE_FOLDER_ID or "root"
        if self.mock_mode:
            files = self.list_files(folder_id=target_folder)
            return {
                "connected": True,
                "mode": "mock",
                "service_email": account_email or "mock-drive@ragvion.local",
                "folder_id": target_folder,
                "folder_name": "Mock Drive Root",
                "reachable_files": len(files),
                "error": None,
            }
        try:
            service, service_email = self._build_service(credentials=credentials)
            about = service.about().get(fields="user(displayName, emailAddress)").execute()
            resolved_email = (
                account_email
                or (about.get("user") or {}).get("emailAddress")
                or service_email
            )
            folder_name = "My Drive"
            if target_folder and target_folder != "root":
                meta = service.files().get(fileId=target_folder, fields="id, name, mimeType").execute()
                folder_name = meta.get("name", target_folder)

            items, _, _ = self.browse_files(
                folder_id=target_folder,
                page_size=25,
                include_folders=False,
                credentials=credentials,
            )
            return {
                "connected": True,
                "mode": "live",
                "service_email": resolved_email,
                "folder_id": target_folder,
                "folder_name": folder_name,
                "reachable_files": len(items),
                "error": None,
            }
        except GoogleDriveConnectorError as e:
            return {
                "connected": False,
                "mode": "live",
                "service_email": account_email,
                "folder_id": target_folder,
                "folder_name": None,
                "reachable_files": 0,
                "error": e.message,
            }
        except Exception as e:
            return {
                "connected": False,
                "mode": "live",
                "service_email": account_email,
                "folder_id": target_folder,
                "folder_name": None,
                "reachable_files": 0,
                "error": str(e),
            }

    def browse_files(
        self,
        folder_id: Optional[str] = None,
        search_query: Optional[str] = None,
        page_token: Optional[str] = None,
        page_size: int = 50,
        include_folders: bool = True,
        credentials: Any = None,
    ) -> Tuple[List[GoogleDriveFile], List[GoogleDriveBreadcrumb], Optional[str]]:
        """List a single Drive folder page (folders first) or search across My Drive."""
        if self.mock_mode:
            items = [meta for meta, _ in self._mock_files.values()]
            if search_query:
                q_low = search_query.lower().strip()
                items = [f for f in items if q_low in f.name.lower()]
            return items, [GoogleDriveBreadcrumb(id="root", name="My Drive")], None

        try:
            service, _ = self._build_service(credentials=credentials)
            target_folder = extract_drive_folder_id(folder_id) or "root"
            url_kind, url_id = extract_drive_target(search_query)

            if url_kind == "file" and url_id:
                item = self.get_file_metadata(url_id, credentials=credentials)
                return [item], [GoogleDriveBreadcrumb(id="root", name="My Drive")], None

            clauses = ["trashed = false"]
            if url_kind == "folder" and url_id:
                target_folder = url_id
                clauses.append(f"'{_escape_drive_query(target_folder)}' in parents")
            elif search_query and search_query.strip():
                escaped = _escape_drive_query(search_query)
                clauses.append(f"name contains '{escaped}'")
            else:
                clauses.append(f"'{_escape_drive_query(target_folder)}' in parents")

            if not include_folders:
                clauses.append(f"mimeType != '{FOLDER_MIME_TYPE}'")

            resp = service.files().list(
                q=" and ".join(clauses),
                pageSize=min(max(page_size, 1), 100),
                pageToken=page_token,
                orderBy="folder,modifiedTime desc,name",
                includeItemsFromAllDrives=True,
                supportsAllDrives=True,
                fields=(
                    "nextPageToken, files(id, name, mimeType, size, modifiedTime, "
                    "parents, webViewLink, thumbnailLink)"
                ),
            ).execute()

            items = [_to_drive_file(item) for item in resp.get("files", [])]
            breadcrumbs = self._resolve_breadcrumbs(service, target_folder)
            return items, breadcrumbs, resp.get("nextPageToken")
        except GoogleDriveConnectorError:
            raise
        except Exception as e:
            logger.error(f"Google Drive browse_files failed: {e}")
            err_msg = str(e)
            if "insufficientPermissions" in err_msg or "insufficient authentication scopes" in err_msg:
                raise GoogleDriveConnectorError(
                    "Google Drive permission was not granted. Click 'Reconnect Google Drive' and check the Google Drive access box on Google's consent screen.",
                    status_code=403,
                ) from e
            raise GoogleDriveConnectorError(f"Google Drive API error: {err_msg}") from e

    def list_files_paginated(
        self,
        folder_id: Optional[str] = None,
        recursive: bool = True,
        credentials: Any = None,
        max_items: int = 5000,
    ) -> tuple[List[GoogleDriveFile], bool]:
        """Traverse folders (or root) and return (files, truncated) for safe sync/import."""
        if self.mock_mode:
            return [meta for meta, _ in self._mock_files.values() if not meta.is_folder], False

        try:
            service, _ = self._build_service(credentials=credentials)
            root_target = (folder_id or self.settings.GOOGLE_DRIVE_FOLDER_ID or "root").strip()
            discovered: List[GoogleDriveFile] = []
            visited_folders: set[str] = set()
            queue: List[str] = [root_target]
            truncated = False

            while queue:
                if len(discovered) >= max_items:
                    truncated = True
                    break
                current_folder = queue.pop(0)
                if current_folder in visited_folders:
                    continue
                visited_folders.add(current_folder)

                query = f"trashed = false and '{_escape_drive_query(current_folder)}' in parents"
                page_token: Optional[str] = None
                while True:
                    results = service.files().list(
                        q=query,
                        pageSize=100,
                        pageToken=page_token,
                        includeItemsFromAllDrives=True,
                        supportsAllDrives=True,
                        fields="nextPageToken, files(id, name, mimeType, size, modifiedTime, parents, webViewLink)",
                    ).execute()

                    files_page = results.get("files", [])
                    for idx, item in enumerate(files_page):
                        mime = item.get("mimeType", "")
                        if mime == FOLDER_MIME_TYPE:
                            if recursive and item.get("id"):
                                queue.append(item["id"])
                            continue
                        if len(discovered) >= max_items:
                            truncated = True
                            break
                        discovered.append(_to_drive_file(item))
                        if len(discovered) >= max_items and (idx + 1 < len(files_page) or results.get("nextPageToken") or queue):
                            truncated = True
                            break

                    if truncated:
                        break
                    page_token = results.get("nextPageToken")
                    if not page_token:
                        break
                if truncated:
                    break
            return discovered, truncated
        except GoogleDriveConnectorError:
            raise
        except Exception as e:
            logger.error(f"Google Drive list_files failed: {e}")
            raise GoogleDriveConnectorError(f"Google Drive API listing error: {str(e)}") from e

    def list_files(
        self,
        folder_id: Optional[str] = None,
        recursive: bool = True,
        credentials: Any = None,
        max_items: int = 5000,
    ) -> List[GoogleDriveFile]:
        """Traverse folders (or root) and return non-folder Drive files for sync/import."""
        files, _ = self.list_files_paginated(
            folder_id=folder_id,
            recursive=recursive,
            credentials=credentials,
            max_items=max_items,
        )
        return files

    def get_file_metadata(self, file_id: str, credentials: Any = None) -> GoogleDriveFile:
        if self.mock_mode:
            if file_id not in self._mock_files:
                raise GoogleDriveConnectorError(f"File '{file_id}' not found in Google Drive.", status_code=404)
            return self._mock_files[file_id][0]
        try:
            service, _ = self._build_service(credentials=credentials)
            item = service.files().get(
                fileId=file_id,
                supportsAllDrives=True,
                fields="id, name, mimeType, size, modifiedTime, parents, webViewLink, thumbnailLink",
            ).execute()
            return _to_drive_file(item)
        except GoogleDriveConnectorError:
            raise
        except Exception as e:
            raise GoogleDriveConnectorError(f"Failed inspecting Google Drive file '{file_id}': {e}") from e

    def get_changes_start_token(self, credentials: Any = None) -> Optional[str]:
        if self.mock_mode:
            return "mock-changes-token-1"
        try:
            service, _ = self._build_service(credentials=credentials)
            resp = service.changes().getStartPageToken(supportsAllDrives=True).execute()
            return resp.get("startPageToken")
        except Exception as e:
            logger.warning(f"Unable to fetch Google Drive startPageToken: {e}")
            return None

    def list_changes(
        self,
        page_token: str,
        credentials: Any = None,
    ) -> Tuple[List[Dict[str, Any]], Optional[str]]:
        """Collect all Drive change deltas since page_token and return new start token."""
        if self.mock_mode:
            return [], page_token
        try:
            service, _ = self._build_service(credentials=credentials)
            changes: List[Dict[str, Any]] = []
            cursor: Optional[str] = page_token
            new_start_token: Optional[str] = None
            while cursor:
                resp = service.changes().list(
                    pageToken=cursor,
                    spaces="drive",
                    includeRemoved=True,
                    includeItemsFromAllDrives=True,
                    supportsAllDrives=True,
                    fields=(
                        "nextPageToken, newStartPageToken, "
                        "changes(fileId, removed, file(id, name, mimeType, size, modifiedTime, trashed, parents, webViewLink))"
                    ),
                ).execute()
                changes.extend(resp.get("changes", []))
                new_start_token = resp.get("newStartPageToken") or new_start_token
                cursor = resp.get("nextPageToken")
            return changes, (new_start_token or page_token)
        except GoogleDriveConnectorError:
            raise
        except Exception as e:
            raise GoogleDriveConnectorError(f"Google Drive changes listing failed: {str(e)}") from e

    def download_file(
        self,
        file_id: str,
        credentials: Any = None,
        progress_callback: Optional[Callable[[int, Optional[int], str], None]] = None,
    ) -> Tuple[str, bytes]:
        """Download raw binary (or export Google Docs/Sheets) with optional real byte-progress callback."""
        if self.mock_mode:
            if file_id not in self._mock_files:
                raise GoogleDriveConnectorError(f"File '{file_id}' not found in Google Drive.", status_code=404)
            file_meta, file_bytes = self._mock_files[file_id]
            if progress_callback:
                progress_callback(len(file_bytes), len(file_bytes), file_meta.name)
            return file_meta.name, file_bytes

        try:
            from googleapiclient.http import MediaIoBaseDownload

            service, _ = self._build_service(credentials=credentials)
            file_metadata = service.files().get(
                fileId=file_id,
                supportsAllDrives=True,
                fields="name, mimeType, size",
            ).execute()
            filename = file_metadata.get("name", f"file_{file_id}")
            mime_type = file_metadata.get("mimeType", "")
            raw_size = int(file_metadata.get("size", 0) or 0)
            if raw_size and raw_size > self.settings.MAX_UPLOAD_SIZE_BYTES * 2:
                raise GoogleDriveConnectorError(
                    f"Google Drive file '{filename}' ({raw_size // (1024 * 1024)} MB) exceeds max import size."
                )

            if mime_type == GDOC_MIME_TYPE:
                request = service.files().export_media(
                    fileId=file_id,
                    mimeType="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                )
                if not filename.lower().endswith(".docx"):
                    filename += ".docx"
            elif mime_type == GSHEET_MIME_TYPE:
                request = service.files().export_media(
                    fileId=file_id,
                    mimeType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                )
                if not filename.lower().endswith(".xlsx"):
                    filename += ".xlsx"
            else:
                request = service.files().get_media(fileId=file_id, supportsAllDrives=True)

            known_total: Optional[int] = raw_size if raw_size > 0 else None
            if progress_callback:
                progress_callback(0, known_total, filename)

            fh = io.BytesIO()
            downloader = MediaIoBaseDownload(fh, request, chunksize=1024 * 1024)
            done = False
            while not done:
                dl_status, done = downloader.next_chunk()
                loaded = int(fh.tell())
                if dl_status is not None and getattr(dl_status, "total_size", None):
                    known_total = int(dl_status.total_size)
                if progress_callback:
                    progress_callback(loaded, known_total, filename)

            content = fh.getvalue()
            if len(content) > self.settings.MAX_UPLOAD_SIZE_BYTES:
                max_mb = self.settings.MAX_UPLOAD_SIZE_BYTES / (1024 * 1024)
                raise GoogleDriveConnectorError(
                    f"Downloaded file '{filename}' exceeds maximum allowed limit ({max_mb:.1f} MB)."
                )
            return filename, content
        except GoogleDriveConnectorError:
            raise
        except Exception as e:
            logger.error(f"Failed to download Drive file '{file_id}': {e}")
            raise GoogleDriveConnectorError(f"Failed to download Google Drive file: {str(e)}") from e
