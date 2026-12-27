"""URL validation, normalization, SSRF protection, DNS-pinned HTTP fetching, and robots.txt handling.

Security invariants:
1. Only `http` and `https` schemes are permitted.
2. Only standard HTTP/HTTPS ports (80, 443) are permitted by default.
3. Hostnames resolving to loopback, private, link-local, reserved, multicast, unspecified,
   IPv4-mapped IPv6, or cloud metadata addresses (e.g. 169.254.169.254) are rejected.
4. DNS resolution runs BEFORE connecting; the validated IP is pinned directly in the
   HTTP connection while preserving original `Host` and TLS `sni_hostname` (prevents DNS rebinding).
5. Automatic redirects are disabled; every redirect hop is fully re-validated up to `max_redirects`.
6. Response bodies are streamed with strict byte caps and content-type validation.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
import ipaddress
import logging
import re
import socket
import ssl
import time
from typing import Awaitable, Callable, Dict, List, Optional, Set, Tuple
from urllib.parse import parse_qsl, unquote, urlencode, urljoin, urlsplit, urlunsplit
from urllib.robotparser import RobotFileParser

import httpx

logger = logging.getLogger(__name__)

ALLOWED_SCHEMES = frozenset({"http", "https"})
DEFAULT_ALLOWED_PORTS = frozenset({80, 443})

_BLOCKED_HOSTNAMES = frozenset({
    "localhost",
    "localhost.localdomain",
    "ip6-localhost",
    "ip6-loopback",
    "metadata.google.internal",
    "metadata.goog",
    "metadata",
    "169.254.169.254",
    "100.100.100.200",
})

_BLOCKED_HOST_SUFFIXES = (
    ".localhost",
    ".local",
    ".localdomain",
    ".internal",
    ".home.arpa",
)

_TRACKING_QUERY_PARAMS = frozenset({
    "utm_source", "utm_medium", "utm_campaign", "utm_term", "utm_content",
    "utm_id", "fbclid", "gclid", "dclid", "msclkid", "mc_cid", "mc_eid",
    "ref", "ref_src", "_ga", "_gl", "igshid",
})

_BINARY_EXTENSIONS = frozenset({
    ".png", ".jpg", ".jpeg", ".gif", ".webp", ".svg", ".ico", ".bmp", ".tiff",
    ".mp4", ".webm", ".avi", ".mov", ".mp3", ".wav", ".ogg", ".flac",
    ".zip", ".tar", ".gz", ".bz2", ".7z", ".rar", ".exe", ".dmg", ".bin",
    ".woff", ".woff2", ".ttf", ".otf", ".eot", ".css", ".js", ".mjs", ".map",
    ".pdf", ".docx", ".xlsx", ".pptx",
})

_EXCLUDED_PATH_KEYWORDS = (
    "/login", "/logout", "/signin", "/signout", "/sign-in", "/sign-out",
    "/auth/", "/oauth/", "/register", "/signup", "/sign-up", "/account/delete",
    "/wp-admin", "/admin/",
)

_IPV4_ENCODED_RE = re.compile(r"^(0x[0-9a-f]+|\d+)(\.(0x[0-9a-f]+|\d+)){0,3}$", re.IGNORECASE)

USER_AGENT = "RAGvionWebCrawler/1.0 (+https://ragvion.in)"


class SSRFBlockedError(ValueError):
    """Raised when a URL or resolved IP destination violates SSRF safety rules."""


class CrawlFetchError(RuntimeError):
    """Raised when a safe remote fetch fails due to network, HTTP, size, or content-type limits."""

    def __init__(self, message: str, *, status_code: Optional[int] = None, code: str = "fetch_failed") -> None:
        super().__init__(message)
        self.status_code = status_code
        self.code = code


@dataclass(frozen=True)
class SafeFetchResult:
    """Validated HTTP response returned by `safe_fetch`."""

    requested_url: str
    final_url: str
    status_code: int
    content_type: str
    charset: str
    body: bytes
    last_modified: Optional[str] = None
    etag: Optional[str] = None
    elapsed_ms: float = 0.0
    redirects_followed: int = 0


ResolverFunc = Callable[[str, int], List[str]]


def is_prohibited_ip(ip_str: str) -> Tuple[bool, str]:
    """Classify an IPv4 or IPv6 literal and reject any non-public / unsafe address."""
    try:
        ip_obj = ipaddress.ip_address(ip_str.split("%", 1)[0].strip())
    except ValueError:
        return True, f"Invalid IP address: {ip_str}"

    # Unwrap IPv4-mapped IPv6 addresses (e.g. ::ffff:127.0.0.1, ::ffff:169.254.169.254)
    if isinstance(ip_obj, ipaddress.IPv6Address) and ip_obj.ipv4_mapped is not None:
        ip_obj = ip_obj.ipv4_mapped

    # Cloud metadata endpoint explicitly blocked
    if str(ip_obj) == "169.254.169.254":
        return True, "Cloud metadata endpoint (169.254.169.254) is blocked."

    # Carrier-grade NAT (RFC 6598 100.64.0.0/10)
    if isinstance(ip_obj, ipaddress.IPv4Address) and ip_obj in ipaddress.ip_network("100.64.0.0/10"):
        return True, "Shared carrier-grade NAT address range is blocked."

    # IPv6 unique local (fc00::/7), link-local (fe80::/10), multicast, etc.
    if isinstance(ip_obj, ipaddress.IPv6Address):
        if ip_obj in ipaddress.ip_network("fc00::/7"):
            return True, "IPv6 unique local address (fc00::/7) is blocked."
        if ip_obj in ipaddress.ip_network("fe80::/10"):
            return True, "IPv6 link-local address (fe80::/10) is blocked."

    if ip_obj.is_loopback:
        return True, f"Loopback address ({ip_obj}) is blocked."
    if ip_obj.is_private:
        return True, f"Private network address ({ip_obj}) is blocked."
    if ip_obj.is_link_local:
        return True, f"Link-local address ({ip_obj}) is blocked."
    if ip_obj.is_multicast:
        return True, f"Multicast address ({ip_obj}) is blocked."
    if ip_obj.is_reserved:
        return True, f"Reserved address ({ip_obj}) is blocked."
    if ip_obj.is_unspecified:
        return True, f"Unspecified address ({ip_obj}) is blocked."
    if not ip_obj.is_global:
        return True, f"Non-global address ({ip_obj}) is blocked."

    return False, "ok"


def _parse_obfuscated_int(segment: str) -> int:
    s = segment.lower()
    if s.startswith("0x"):
        return int(s, 16)
    if len(s) > 1 and s.startswith("0") and all(ch in "01234567" for ch in s):
        return int(s, 8)
    return int(s, 10)


def _detect_obfuscated_ip(hostname: str) -> Optional[str]:
    """Catch decimal, hex, or octal IPv4 tricks (e.g., 2130706433, 0x7f000001, 0177.0.0.1)."""
    low = hostname.strip().lower().rstrip(".")
    if not low or not _IPV4_ENCODED_RE.match(low):
        return None
    # Try standard dotted IP first
    try:
        return str(ipaddress.IPv4Address(low))
    except ValueError:
        pass
    parts = low.split(".")
    try:
        if len(parts) == 1:
            val = _parse_obfuscated_int(parts[0])
            if 0 <= val <= 0xFFFFFFFF:
                return str(ipaddress.IPv4Address(val))
        elif 2 <= len(parts) <= 4:
            nums = [_parse_obfuscated_int(p) for p in parts]
            if any(n < 0 for n in nums):
                return None
            # POSIX inet_aton rules
            if any(n > 255 for n in nums[:-1]):
                return None
            last_max = (1 << (8 * (5 - len(nums)))) - 1
            if nums[-1] > last_max:
                return None
            val = 0
            for idx, n in enumerate(nums[:-1]):
                val |= n << (8 * (3 - idx))
            val |= nums[-1]
            return str(ipaddress.IPv4Address(val))
    except ValueError:
        return None
    return None


def normalize_url(raw_url: str, *, base_url: Optional[str] = None, strip_tracking: bool = True) -> str:
    """Resolve relative links, normalize scheme/host/default port/trailing slash, and drop fragments."""
    candidate = (raw_url or "").strip()
    if not candidate:
        raise SSRFBlockedError("URL cannot be empty.")
    if any(ch in candidate for ch in ("\r", "\n", "\t", "\x00")):
        raise SSRFBlockedError("URL contains prohibited control characters.")

    if base_url:
        candidate = urljoin(base_url, candidate)

    parts = urlsplit(candidate)
    scheme = (parts.scheme or "").lower()
    if scheme not in ALLOWED_SCHEMES:
        raise SSRFBlockedError(f"Unsupported URL scheme '{scheme or 'none'}'. Only http and https are allowed.")

    if parts.username is not None or parts.password is not None:
        raise SSRFBlockedError("URLs containing embedded credentials are not permitted.")

    raw_host = parts.hostname
    if not raw_host:
        raise SSRFBlockedError("URL is missing a valid hostname.")

    decoded_host = unquote(raw_host).strip().lower().rstrip(".")
    if not decoded_host or any(ch in decoded_host for ch in ("/", "\\", "@", " ", "\x00")):
        raise SSRFBlockedError("Invalid or ambiguous hostname.")

    try:
        port = parts.port
    except ValueError as exc:
        raise SSRFBlockedError("Invalid URL port.") from exc

    # Normalize default ports
    if port is None or (scheme == "http" and port == 80) or (scheme == "https" and port == 443):
        netloc_port = ""
    else:
        netloc_port = f":{port}"

    # Bracket IPv6 literals cleanly
    host_display = f"[{decoded_host}]" if ":" in decoded_host else decoded_host
    netloc = f"{host_display}{netloc_port}"

    path = parts.path or "/"
    # Collapse duplicate slashes (except protocol)
    path = re.sub(r"/{2,}", "/", path)
    # Remove trailing slash for non-root paths to avoid duplicates
    if len(path) > 1 and path.endswith("/"):
        path = path.rstrip("/")

    query = parts.query
    if query and strip_tracking:
        filtered = [
            (k, v)
            for k, v in parse_qsl(query, keep_blank_values=False)
            if k.lower() not in _TRACKING_QUERY_PARAMS
        ]
        filtered.sort()
        query = urlencode(filtered, doseq=True)

    return urlunsplit((scheme, netloc, path, query, ""))


def validate_url_syntax_and_host(
    raw_url: str,
    *,
    allowed_ports: Set[int] | frozenset[int] = DEFAULT_ALLOWED_PORTS,
    base_url: Optional[str] = None,
) -> Tuple[str, str, int, str]:
    """Validate URL syntax, scheme, port, hostname, and literal/obfuscated IPs.

    Returns `(normalized_url, hostname, effective_port, scheme)`.
    """
    normalized = normalize_url(raw_url, base_url=base_url)
    parts = urlsplit(normalized)
    scheme = parts.scheme.lower()
    host = (parts.hostname or "").lower().rstrip(".")
    port = parts.port or (443 if scheme == "https" else 80)

    if port not in allowed_ports:
        raise SSRFBlockedError(f"Port {port} is not permitted. Allowed ports: {sorted(allowed_ports)}.")

    if host in _BLOCKED_HOSTNAMES or any(host.endswith(suf) for suf in _BLOCKED_HOST_SUFFIXES):
        raise SSRFBlockedError(f"Host '{host}' is prohibited (local/internal hostname).")

    # Literal IPv6 or IPv4 check (never swallow SSRFBlockedError — it subclasses ValueError!)
    is_literal_ip = False
    try:
        ipaddress.ip_address(host)
        is_literal_ip = True
    except ValueError:
        pass
    if is_literal_ip:
        blocked, reason = is_prohibited_ip(host)
        if blocked:
            raise SSRFBlockedError(reason)
        return normalized, host, port, scheme

    # Obfuscated IPv4 check (decimal/hex/octal)
    obfuscated = _detect_obfuscated_ip(host)
    if obfuscated:
        blocked, reason = is_prohibited_ip(obfuscated)
        if blocked:
            raise SSRFBlockedError(f"Obfuscated IP rejected: {reason}")
        raise SSRFBlockedError("Numeric/obfuscated IP hostnames are not permitted.")

    # Require at least one dot for public DNS names
    if "." not in host:
        raise SSRFBlockedError(f"Single-label internal hostname '{host}' is not permitted.")

    return normalized, host, port, scheme


def default_dns_resolve(hostname: str, port: int) -> List[str]:
    """Resolve all A/AAAA addresses for `hostname`."""
    try:
        infos = socket.getaddrinfo(hostname, port, type=socket.SOCK_STREAM)
    except socket.gaierror as exc:
        raise CrawlFetchError(f"DNS lookup failed for '{hostname}': {exc}", code="dns_failed") from exc

    ips: List[str] = []
    seen: Set[str] = set()
    for info in infos:
        addr = str(info[4][0]).split("%", 1)[0]
        if addr not in seen:
            seen.add(addr)
            ips.append(addr)
    return ips


def resolve_and_validate_ips(
    hostname: str,
    port: int,
    resolver: Optional[ResolverFunc] = None,
) -> List[str]:
    """Resolve hostname and verify EVERY returned IP is globally routable and allowed."""
    # If hostname is already a literal IP, validate directly without DNS lookup
    is_literal_ip = False
    try:
        ipaddress.ip_address(hostname)
        is_literal_ip = True
    except ValueError:
        pass
    if is_literal_ip:
        blocked, reason = is_prohibited_ip(hostname)
        if blocked:
            raise SSRFBlockedError(reason)
        return [hostname]

    fn = resolver or default_dns_resolve
    resolved = fn(hostname, port)
    if not resolved:
        raise CrawlFetchError(f"No DNS records found for '{hostname}'.", code="dns_empty")

    for ip_addr in resolved:
        blocked, reason = is_prohibited_ip(ip_addr)
        if blocked:
            raise SSRFBlockedError(f"Destination '{hostname}' resolved to prohibited IP: {reason}")
    return resolved


def get_origin(url: str) -> str:
    """Return canonical origin string `scheme://host[:port]`."""
    parts = urlsplit(url)
    scheme = parts.scheme.lower()
    host = (parts.hostname or "").lower().rstrip(".")
    port = parts.port
    if port is None or (scheme == "http" and port == 80) or (scheme == "https" and port == 443):
        return f"{scheme}://{f'[{host}]' if ':' in host else host}"
    return f"{scheme}://{f'[{host}]' if ':' in host else host}:{port}"


def is_same_origin(url: str, root_origin: str) -> bool:
    """Strict same-origin check (scheme + exact hostname + normalized port)."""
    try:
        return get_origin(url) == root_origin
    except Exception:
        return False


def is_eligible_crawl_url(url: str) -> Tuple[bool, str]:
    """Filter out binary assets, auth endpoints, and noisy URL shapes."""
    parts = urlsplit(url)
    path_low = (parts.path or "/").lower()

    for ext in _BINARY_EXTENSIONS:
        if path_low.endswith(ext):
            return False, f"binary_extension:{ext}"

    for kw in _EXCLUDED_PATH_KEYWORDS:
        if kw in path_low:
            return False, f"excluded_auth_path:{kw}"

    # Prevent unbounded search/filter query explosions
    query_pairs = parse_qsl(parts.query)
    if len(query_pairs) > 4:
        return False, "too_many_query_params"
    for k, _ in query_pairs:
        if k.lower() in ("search", "q", "query", "filter", "sort", "page_size", "per_page"):
            return False, f"search_query_param:{k}"

    return True, "ok"


def _parse_content_type(header_val: str) -> Tuple[str, str]:
    if not header_val:
        return "", "utf-8"
    parts = [p.strip() for p in header_val.split(";")]
    mime = parts[0].lower()
    charset = "utf-8"
    for param in parts[1:]:
        if param.lower().startswith("charset="):
            charset = param.split("=", 1)[1].strip().strip('"').strip("'") or "utf-8"
    return mime, charset


def _build_pinned_url(original_url: str, pinned_ip: str) -> Tuple[str, str, Dict[str, str]]:
    """Replace hostname with validated pinned IP while preserving Host header and SNI."""
    parts = urlsplit(original_url)
    host = (parts.hostname or "").lower().rstrip(".")
    port = parts.port
    default_port = 443 if parts.scheme.lower() == "https" else 80
    ip_host = f"[{pinned_ip}]" if ":" in pinned_ip else pinned_ip
    pinned_netloc = f"{ip_host}:{port}" if port and port != default_port else ip_host
    orig_host_hdr = f"{f'[{host}]' if ':' in host else host}:{port}" if port and port != default_port else (
        f"[{host}]" if ":" in host else host
    )
    pinned_url = urlunsplit((parts.scheme, pinned_netloc, parts.path, parts.query, ""))
    return pinned_url, host, {"Host": orig_host_hdr}


async def safe_fetch(
    url: str,
    *,
    allowed_content_types: Optional[Set[str] | frozenset[str]] = None,
    allowed_ports: Set[int] | frozenset[int] = DEFAULT_ALLOWED_PORTS,
    max_redirects: int = 5,
    max_bytes: int = 5 * 1024 * 1024,
    connect_timeout: float = 10.0,
    read_timeout: float = 15.0,
    total_deadline: float = 25.0,
    resolver: Optional[ResolverFunc] = None,
    transport: Optional[httpx.AsyncBaseTransport] = None,
    user_agent: str = USER_AGENT,
) -> SafeFetchResult:
    """Safely fetch an HTTP/HTTPS URL with DNS pinning, redirect revalidation, and size caps.

    When `transport` is supplied (e.g. `httpx.MockTransport` in tests), requests still pass
    through full syntax validation, DNS resolution + IP validation, redirect validation,
    content-type filtering, and streaming byte limits.
    """
    started = time.monotonic()
    deadline = started + max(1.0, total_deadline)
    current_url = url
    redirects_followed = 0
    seen_hops: Set[str] = set()

    timeout = httpx.Timeout(
        connect=min(connect_timeout, 15.0),
        read=min(read_timeout, 30.0),
        write=10.0,
        pool=10.0,
    )

    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise CrawlFetchError("Request exceeded total deadline.", code="deadline_exceeded")

        norm_url, orig_host, port, scheme = validate_url_syntax_and_host(
            current_url, allowed_ports=allowed_ports
        )
        if norm_url in seen_hops:
            raise CrawlFetchError("Redirect loop detected.", code="redirect_loop")
        seen_hops.add(norm_url)

        # Resolve DNS and verify EVERY IP BEFORE opening a connection
        ips = await asyncio.to_thread(resolve_and_validate_ips, orig_host, port, resolver)
        pinned_ip = ips[0]

        headers: Dict[str, str] = {
            "User-Agent": user_agent,
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,text/plain;q=0.8,*/*;q=0.5",
            "Accept-Encoding": "gzip, deflate",
        }
        extensions: Dict[str, object] = {}
        target_fetch_url = norm_url

        if transport is None:
            # Connection-level IP pinning: connect directly to validated IP while keeping Host + TLS SNI
            pinned_url, sni_host, host_hdr = _build_pinned_url(norm_url, pinned_ip)
            target_fetch_url = pinned_url
            headers.update(host_hdr)
            if scheme == "https":
                extensions["sni_hostname"] = sni_host.encode("ascii", errors="ignore")

        client_kwargs: Dict[str, object] = {
            "follow_redirects": False,
            "timeout": timeout,
            "trust_env": False,  # Never silently route through HTTP_PROXY/HTTPS_PROXY
        }
        if transport is not None:
            client_kwargs["transport"] = transport
        elif scheme == "https":
            client_kwargs["verify"] = ssl.create_default_context()

        try:
            async with httpx.AsyncClient(**client_kwargs) as client:  # type: ignore[arg-type]
                async with client.stream("GET", target_fetch_url, headers=headers, extensions=extensions) as resp:
                    if resp.status_code in (301, 302, 303, 307, 308):
                        location = resp.headers.get("location")
                        if not location:
                            raise CrawlFetchError(
                                f"Redirect response ({resp.status_code}) missing Location header.",
                                status_code=resp.status_code,
                                code="invalid_redirect",
                            )
                        redirects_followed += 1
                        if redirects_followed > max_redirects:
                            raise CrawlFetchError(
                                f"Exceeded maximum redirects ({max_redirects}).",
                                status_code=resp.status_code,
                                code="too_many_redirects",
                            )
                        # Re-validate redirect target from scratch (blocks SSRF via redirect!)
                        current_url = normalize_url(location, base_url=norm_url)
                        continue

                    if resp.status_code >= 400:
                        raise CrawlFetchError(
                            f"Remote server returned HTTP {resp.status_code}.",
                            status_code=resp.status_code,
                            code=f"http_{resp.status_code}",
                        )

                    mime, charset = _parse_content_type(resp.headers.get("content-type", ""))
                    if allowed_content_types and mime and mime not in allowed_content_types:
                        raise CrawlFetchError(
                            f"Unsupported content type '{mime}'.",
                            status_code=resp.status_code,
                            code="unsupported_content_type",
                        )

                    content_len_hdr = resp.headers.get("content-length")
                    if content_len_hdr:
                        try:
                            if int(content_len_hdr) > max_bytes:
                                raise CrawlFetchError(
                                    f"Response exceeds maximum allowed size ({max_bytes} bytes).",
                                    status_code=resp.status_code,
                                    code="response_too_large",
                                )
                        except ValueError:
                            pass

                    chunks: List[bytes] = []
                    total_read = 0
                    async for chunk in resp.aiter_bytes(chunk_size=65536):
                        if time.monotonic() > deadline:
                            raise CrawlFetchError("Response streaming exceeded total deadline.", code="deadline_exceeded")
                        total_read += len(chunk)
                        if total_read > max_bytes:
                            raise CrawlFetchError(
                                f"Response exceeded maximum allowed size ({max_bytes} bytes).",
                                status_code=resp.status_code,
                                code="response_too_large",
                            )
                        chunks.append(chunk)

                    return SafeFetchResult(
                        requested_url=url,
                        final_url=norm_url,
                        status_code=resp.status_code,
                        content_type=mime,
                        charset=charset,
                        body=b"".join(chunks),
                        last_modified=resp.headers.get("last-modified"),
                        etag=resp.headers.get("etag"),
                        elapsed_ms=round((time.monotonic() - started) * 1000.0, 2),
                        redirects_followed=redirects_followed,
                    )
        except (SSRFBlockedError, CrawlFetchError):
            raise
        except httpx.TimeoutException as exc:
            raise CrawlFetchError(f"Request timed out: {exc}", code="timeout") from exc
        except httpx.HTTPError as exc:
            raise CrawlFetchError(f"Network error while fetching '{norm_url}': {exc}", code="network_error") from exc


@dataclass
class RobotsPolicy:
    """Cached robots.txt policy for a single origin."""

    origin: str
    parser: Optional[RobotFileParser]
    crawl_delay: Optional[float]
    fetch_status: str  # "ok", "missing", "unavailable", "malformed"

    def is_allowed(self, url: str, user_agent: str = USER_AGENT) -> bool:
        if self.parser is None:
            return True
        try:
            return bool(self.parser.can_fetch(user_agent, url))
        except Exception:
            return True


async def fetch_robots_policy(
    origin: str,
    *,
    resolver: Optional[ResolverFunc] = None,
    transport: Optional[httpx.AsyncBaseTransport] = None,
    user_agent: str = USER_AGENT,
) -> RobotsPolicy:
    """Safely fetch and parse `/robots.txt` for an origin (fail-open only if missing/unreachable)."""
    robots_url = f"{origin.rstrip('/')}/robots.txt"
    try:
        res = await safe_fetch(
            robots_url,
            allowed_content_types={"text/plain", "text/html", ""},
            max_redirects=3,
            max_bytes=512 * 1024,
            connect_timeout=5.0,
            read_timeout=5.0,
            total_deadline=10.0,
            resolver=resolver,
            transport=transport,
            user_agent=user_agent,
        )
    except SSRFBlockedError:
        raise
    except CrawlFetchError as exc:
        status = "missing" if exc.status_code == 404 else "unavailable"
        return RobotsPolicy(origin=origin, parser=None, crawl_delay=None, fetch_status=status)

    try:
        text = res.body.decode(res.charset or "utf-8", errors="replace")
        rp = RobotFileParser()
        rp.parse(text.splitlines())
        delay = rp.crawl_delay(user_agent) or rp.crawl_delay("*")
        crawl_delay = float(delay) if delay is not None else None
        if crawl_delay is not None:
            crawl_delay = min(max(crawl_delay, 0.0), 10.0)
        return RobotsPolicy(origin=origin, parser=rp, crawl_delay=crawl_delay, fetch_status="ok")
    except Exception:
        return RobotsPolicy(origin=origin, parser=None, crawl_delay=None, fetch_status="malformed")
