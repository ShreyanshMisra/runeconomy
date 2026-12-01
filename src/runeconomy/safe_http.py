"""Outbound HTTP with destination, redirect and size guards (stdlib only).

Every RunEconomy request to a model server, metrics endpoint, judge or the
GitHub API goes through :func:`safe_urlopen`. It keeps ``urllib`` semantics
(callers still see ``HTTPError`` for non-2xx statuses and ``URLError`` for
unreachable servers) and adds four guards:

* only ``http`` and ``https`` URLs with a hostname are opened;
* destinations that resolve to link-local or cloud-metadata addresses
  (``169.254.0.0/16``, ``fe80::/10``, ``fd00:ec2::254``) are refused, both
  before connecting and against the connected peer, so DNS rebinding and
  redirects cannot reach them. Loopback and private (RFC 1918) addresses stay
  allowed because inference servers commonly run there;
* a redirect to another origin is refused while the request carries an
  ``Authorization``, ``api-key`` or ``x-api-key`` header, and redirects to
  non-HTTP schemes are always refused;
* response bodies are capped at ``max_bytes``. Reads stay incremental, so
  streaming (SSE) responses are not buffered.

Guard failures raise :class:`SafeHTTPError` subclasses. They derive from
``urllib.error.URLError`` so existing ``except URLError`` handlers still map
them onto each caller's error type; messages never include the destination.
"""

from __future__ import annotations

import http.client
import ipaddress
import socket
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Iterator

__all__ = [
    "BLOCKED_NETWORKS",
    "DEFAULT_MAX_BYTES",
    "STREAM_MAX_BYTES",
    "BlockedDestinationError",
    "RedirectRefusedError",
    "ResponseTooLargeError",
    "SafeHTTPError",
    "UnsafeURLError",
    "check_destination",
    "safe_urlopen",
    "validate_url",
]

DEFAULT_MAX_BYTES = 64 * 1024 * 1024
STREAM_MAX_BYTES = 256 * 1024 * 1024
BLOCKED_NETWORKS = (
    ipaddress.ip_network("169.254.0.0/16"),
    ipaddress.ip_network("fe80::/10"),
    ipaddress.ip_network("fd00:ec2::254/128"),
)
CREDENTIAL_HEADERS = frozenset({"authorization", "api-key", "x-api-key"})
_READ_CHUNK = 64 * 1024


class SafeHTTPError(urllib.error.URLError):
    """An outbound request was refused or cut off by a safety guard."""

    def __init__(self, message: str) -> None:
        super().__init__(message)

    def __str__(self) -> str:
        return str(self.reason)


class UnsafeURLError(SafeHTTPError):
    """The URL is not an absolute http(s) URL with a hostname."""


class BlockedDestinationError(SafeHTTPError):
    """The destination resolves to a link-local or cloud-metadata address."""


class RedirectRefusedError(SafeHTTPError):
    """A redirect would leave the origin with credentials, or leave HTTP."""


class ResponseTooLargeError(SafeHTTPError):
    """The response body exceeded the caller's byte limit."""

    def __init__(self, max_bytes: int) -> None:
        super().__init__(f"the response body exceeded the {max_bytes}-byte limit")
        self.max_bytes = max_bytes


# ---------------------------------------------------------------- checks


def validate_url(url: str) -> urllib.parse.SplitResult:
    """Return the split URL, or raise :class:`UnsafeURLError`."""

    try:
        parsed = urllib.parse.urlsplit(url)
        hostname = parsed.hostname
        parsed.port  # noqa: B018 - raises ValueError on a malformed port
    except ValueError as exc:
        raise UnsafeURLError("the URL is malformed") from exc
    if parsed.scheme.lower() not in {"http", "https"} or not hostname:
        raise UnsafeURLError("only absolute http:// or https:// URLs with a hostname are allowed")
    return parsed


def _is_blocked(address: str) -> bool:
    try:
        ip = ipaddress.ip_address(address.split("%", 1)[0])
    except ValueError:
        return False
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    return any(ip.version == network.version and ip in network for network in BLOCKED_NETWORKS)


def check_destination(hostname: str) -> None:
    """Refuse a hostname that resolves to any blocked address.

    A name that does not resolve is left to the connection attempt, which
    reports it as an ordinary unreachable-server ``URLError``.
    """

    try:
        infos = socket.getaddrinfo(hostname, None, type=socket.SOCK_STREAM)
    except (OSError, UnicodeError):
        return
    if any(_is_blocked(str(info[4][0])) for info in infos):
        raise BlockedDestinationError(
            "the destination resolves to a link-local or cloud-metadata address"
        )


def _origin(parsed: urllib.parse.SplitResult) -> tuple[str, str, int | None]:
    scheme = parsed.scheme.lower()
    return scheme, (parsed.hostname or "").lower(), parsed.port or {"http": 80, "https": 443}.get(scheme)


def _carries_credentials(request: urllib.request.Request) -> bool:
    names = [*request.headers, *request.unredirected_hdrs]
    return any(name.lower() in CREDENTIAL_HEADERS for name in names)


# --------------------------------------------------------------- transport


def _guarded_create_connection(address: Any, *args: Any, **kwargs: Any) -> socket.socket:
    sock = socket.create_connection(address, *args, **kwargs)
    try:
        peer = sock.getpeername()[0]
    except OSError:
        peer = ""
    if _is_blocked(str(peer)):
        sock.close()
        raise BlockedDestinationError(
            "the destination resolves to a link-local or cloud-metadata address"
        )
    return sock


class _GuardedHTTPConnection(http.client.HTTPConnection):
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._create_connection = _guarded_create_connection


class _GuardedHTTPSConnection(http.client.HTTPSConnection):
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._create_connection = _guarded_create_connection


class _GuardedHTTPHandler(urllib.request.HTTPHandler):
    def do_open(self, http_class: Any, req: Any, **kwargs: Any) -> Any:  # type: ignore[override]
        return super().do_open(_GuardedHTTPConnection, req, **kwargs)


class _GuardedHTTPSHandler(urllib.request.HTTPSHandler):
    def do_open(self, http_class: Any, req: Any, **kwargs: Any) -> Any:  # type: ignore[override]
        return super().do_open(_GuardedHTTPSConnection, req, **kwargs)


class _GuardedRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):  # type: ignore[no-untyped-def]
        try:
            target = validate_url(newurl)
        except UnsafeURLError:
            fp.close()
            raise RedirectRefusedError("a redirect to a non-HTTP URL was refused") from None
        if _carries_credentials(req) and _origin(target) != _origin(urllib.parse.urlsplit(req.full_url)):
            fp.close()
            raise RedirectRefusedError(
                "a redirect to a different origin was refused because the request carries credentials"
            )
        try:
            check_destination(target.hostname or "")
        except BlockedDestinationError:
            fp.close()
            raise
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _transport(request: urllib.request.Request, timeout: float) -> Any:
    """Open ``request`` through the guarded handlers (the test seam)."""

    opener = urllib.request.build_opener(
        _GuardedHTTPHandler, _GuardedHTTPSHandler, _GuardedRedirectHandler
    )
    try:
        return opener.open(request, timeout=timeout)
    except urllib.error.HTTPError:
        raise
    except urllib.error.URLError as exc:
        if isinstance(exc.reason, SafeHTTPError):
            raise exc.reason from None
        raise


# ---------------------------------------------------------------- response


class LimitedResponse:
    """Delegate to an HTTP response, refusing to read past ``max_bytes``."""

    def __init__(self, raw: Any, max_bytes: int) -> None:
        self._raw = raw
        self._max_bytes = max_bytes
        self._read = 0
        headers = getattr(raw, "headers", None)
        declared = headers.get("Content-Length") if hasattr(headers, "get") else None
        if isinstance(declared, str) and declared.strip().isdigit() and int(declared) > max_bytes:
            self.close()
            raise ResponseTooLargeError(max_bytes)

    @property
    def _remaining(self) -> int:
        return self._max_bytes - self._read

    def _count(self, data: bytes) -> bytes:
        self._read += len(data)
        if self._read > self._max_bytes:
            self.close()
            raise ResponseTooLargeError(self._max_bytes)
        return data

    def read(self, amt: int | None = None) -> bytes:
        if amt is not None and amt >= 0:
            return self._count(self._raw.read(min(amt, self._remaining + 1)))
        chunks = []
        while chunk := self._count(self._raw.read(min(_READ_CHUNK, self._remaining + 1))):
            chunks.append(chunk)
        return b"".join(chunks)

    def read1(self, amt: int = -1) -> bytes:
        return self.read(_READ_CHUNK if amt is None or amt < 0 else amt)

    def readline(self, limit: int = -1) -> bytes:
        cap = self._remaining + 1 if limit is None or limit < 0 else min(limit, self._remaining + 1)
        return self._count(self._raw.readline(cap))

    def readlines(self, hint: int = -1) -> list[bytes]:
        return list(self)

    def __iter__(self) -> Iterator[bytes]:
        while line := self.readline():
            yield line

    def close(self) -> None:
        close = getattr(self._raw, "close", None)
        if close is not None:
            close()

    def __enter__(self) -> "LimitedResponse":
        enter = getattr(self._raw, "__enter__", None)
        if enter is not None:
            entered = enter()
            if entered is not None:
                self._raw = entered
        return self

    def __exit__(self, *exc_info: Any) -> None:
        self.close()

    def __getattr__(self, name: str) -> Any:
        return getattr(self._raw, name)


# --------------------------------------------------------------------- API


def safe_urlopen(
    request: urllib.request.Request | str,
    *,
    timeout: float,
    max_bytes: int = DEFAULT_MAX_BYTES,
) -> LimitedResponse:
    """Open ``request`` like ``urllib.request.urlopen`` with the guards above.

    Returns a response wrapper usable as a context manager, iterable by line
    and readable incrementally. Raises :class:`SafeHTTPError` subclasses for
    refused URLs, destinations, redirects and oversized bodies; other failures
    surface exactly as from ``urlopen`` (``HTTPError``, ``URLError``, ...).
    """

    if isinstance(request, str):
        request = urllib.request.Request(request)
    if max_bytes <= 0:
        raise ValueError("max_bytes must be positive")
    parsed = validate_url(request.full_url)
    check_destination(parsed.hostname or "")
    return LimitedResponse(_transport(request, timeout), max_bytes)
