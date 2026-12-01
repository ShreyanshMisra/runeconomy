from __future__ import annotations

import io
import socket
import threading
import unittest
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest.mock import patch

from runeconomy import safe_http
from runeconomy.safe_http import (
    BlockedDestinationError,
    RedirectRefusedError,
    ResponseTooLargeError,
    SafeHTTPError,
    UnsafeURLError,
    check_destination,
    safe_urlopen,
)


def _addrinfo(*addresses: str):
    def fake(host, port, *args, **kwargs):
        return [
            (socket.AF_INET6 if ":" in address else socket.AF_INET, socket.SOCK_STREAM, 6, "", (address, 0))
            for address in addresses
        ]

    return fake


class _Handler(BaseHTTPRequestHandler):
    routes: dict[str, tuple[int, dict[str, str], bytes]] = {}
    seen_authorization: list[str | None] = []

    def do_GET(self) -> None:  # noqa: N802
        type(self).seen_authorization.append(self.headers.get("Authorization"))
        status, headers, body = self.routes.get(self.path, (404, {}, b"missing"))
        self.send_response(status)
        for name, value in headers.items():
            self.send_header(name, value)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args: object) -> None:
        pass


def _serve(routes: dict[str, tuple[int, dict[str, str], bytes]]) -> ThreadingHTTPServer:
    handler = type("Handler", (_Handler,), {"routes": routes, "seen_authorization": []})
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


class UrlValidationTests(unittest.TestCase):
    def test_non_http_schemes_and_hostless_urls_are_refused(self) -> None:
        for url in (
            "file:///etc/passwd",
            "data:text/plain,hello",
            "ftp://example.com/x",
            "gopher://example.com",
            "http:///no-host",
            "localhost:8000/v1",
        ):
            with self.subTest(url=url), self.assertRaises(UnsafeURLError):
                safe_urlopen(url, timeout=1)

    def test_guard_errors_are_url_errors_without_the_destination(self) -> None:
        with self.assertRaises(urllib.error.URLError) as caught:
            safe_urlopen("http://169.254.169.254/latest/meta-data/", timeout=1)
        self.assertIsInstance(caught.exception, SafeHTTPError)
        self.assertNotIn("169.254", str(caught.exception))


class DestinationTests(unittest.TestCase):
    def test_metadata_and_link_local_addresses_are_blocked(self) -> None:
        for address in ("169.254.169.254", "169.254.0.1", "fe80::1", "fd00:ec2::254", "::ffff:169.254.169.254"):
            with self.subTest(address=address):
                with patch.object(safe_http.socket, "getaddrinfo", _addrinfo(address)):
                    with self.assertRaises(BlockedDestinationError):
                        safe_urlopen("http://metadata.internal/", timeout=1)

    def test_any_blocked_resolution_blocks_the_name(self) -> None:
        with patch.object(safe_http.socket, "getaddrinfo", _addrinfo("10.0.0.5", "169.254.169.254")):
            with self.assertRaises(BlockedDestinationError):
                check_destination("mixed.internal")

    def test_loopback_and_private_addresses_are_allowed(self) -> None:
        for address in ("127.0.0.1", "::1", "10.1.2.3", "172.16.0.9", "192.168.1.20", "fd12:3456::1"):
            with self.subTest(address=address):
                with (
                    patch.object(safe_http.socket, "getaddrinfo", _addrinfo(address)),
                    patch.object(safe_http, "_transport", return_value=io.BytesIO(b"ok")) as transport,
                ):
                    with safe_urlopen("http://gpu-box.internal:8000/v1/models", timeout=1) as response:
                        self.assertEqual(response.read(), b"ok")
                transport.assert_called_once()

    def test_unresolvable_names_fail_as_ordinary_connection_errors(self) -> None:
        with patch.object(safe_http.socket, "getaddrinfo", side_effect=socket.gaierror("nope")):
            check_destination("missing.invalid")  # left to the connection attempt

    def test_connected_peer_is_checked_against_dns_rebinding(self) -> None:
        class Sock:
            closed = False

            def getpeername(self):
                return ("169.254.169.254", 80)

            def close(self):
                self.closed = True

        sock = Sock()
        with patch.object(safe_http.socket, "create_connection", return_value=sock):
            with self.assertRaises(BlockedDestinationError):
                safe_http._guarded_create_connection(("rebind.example", 80), 1)
        self.assertTrue(sock.closed)

    def test_real_loopback_server_round_trip(self) -> None:
        server = _serve({"/ok": (200, {"Content-Type": "application/json"}, b'{"ok":true}')})
        try:
            with safe_urlopen(f"http://127.0.0.1:{server.server_port}/ok", timeout=5) as response:
                self.assertEqual(response.status, 200)
                self.assertEqual(response.read(), b'{"ok":true}')
            with self.assertRaises(urllib.error.HTTPError) as caught:
                safe_urlopen(f"http://127.0.0.1:{server.server_port}/absent", timeout=5)
            self.assertEqual(caught.exception.code, 404)
            caught.exception.close()
        finally:
            server.shutdown()
            server.server_close()


class RedirectTests(unittest.TestCase):
    def setUp(self) -> None:
        self.target = _serve({"/final": (200, {}, b"target")})
        target = f"http://127.0.0.1:{self.target.server_port}/final"
        self.origin = _serve(
            {
                "/cross": (302, {"Location": target}, b""),
                "/same": (302, {"Location": "/final"}, b""),
                "/final": (200, {}, b"origin"),
                "/ftp": (302, {"Location": "ftp://example.com/x"}, b""),
                "/metadata": (302, {"Location": "http://169.254.169.254/latest/"}, b""),
            }
        )
        self.base = f"http://127.0.0.1:{self.origin.server_port}"

    def tearDown(self) -> None:
        for server in (self.origin, self.target):
            server.shutdown()
            server.server_close()

    def _request(self, path: str, header: str | None = None) -> urllib.request.Request:
        request = urllib.request.Request(self.base + path)
        if header == "authorization":
            request.add_unredirected_header("Authorization", "Bearer secret")
        elif header:
            request.add_header(header, "secret")
        return request

    def test_cross_origin_redirect_with_credentials_is_refused(self) -> None:
        for header in ("authorization", "api-key", "X-Api-Key"):
            with self.subTest(header=header), self.assertRaises(RedirectRefusedError):
                safe_urlopen(self._request("/cross", header), timeout=5)
        self.assertEqual(self.target.RequestHandlerClass.seen_authorization, [])

    def test_cross_origin_redirect_without_credentials_is_followed(self) -> None:
        with safe_urlopen(self._request("/cross"), timeout=5) as response:
            self.assertEqual(response.read(), b"target")

    def test_same_origin_redirect_with_credentials_is_followed(self) -> None:
        with safe_urlopen(self._request("/same", "authorization"), timeout=5) as response:
            self.assertEqual(response.read(), b"origin")

    def test_redirects_to_other_schemes_or_metadata_are_refused(self) -> None:
        with self.assertRaises(RedirectRefusedError):
            safe_urlopen(self._request("/ftp"), timeout=5)
        with self.assertRaises(BlockedDestinationError):
            safe_urlopen(self._request("/metadata"), timeout=5)


class SizeLimitTests(unittest.TestCase):
    def test_declared_length_over_the_limit_is_refused_before_reading(self) -> None:
        server = _serve({"/big": (200, {}, b"x" * 1000)})
        try:
            with self.assertRaises(ResponseTooLargeError) as caught:
                safe_urlopen(f"http://127.0.0.1:{server.server_port}/big", timeout=5, max_bytes=100)
            self.assertEqual(caught.exception.max_bytes, 100)
            with safe_urlopen(f"http://127.0.0.1:{server.server_port}/big", timeout=5, max_bytes=1000) as response:
                self.assertEqual(len(response.read()), 1000)
        finally:
            server.shutdown()
            server.server_close()

    def test_undeclared_body_over_the_limit_raises_while_reading(self) -> None:
        with patch.object(safe_http, "_transport", return_value=io.BytesIO(b"y" * 500)):
            response = safe_urlopen("http://127.0.0.1/", timeout=1, max_bytes=100)
            with self.assertRaises(ResponseTooLargeError):
                response.read()
        with patch.object(safe_http, "_transport", return_value=io.BytesIO(b"y" * 500)):
            response = safe_urlopen("http://127.0.0.1/", timeout=1, max_bytes=100)
            self.assertEqual(response.read(60), b"y" * 60)
            with self.assertRaises(ResponseTooLargeError):
                response.read(60)

    def test_streams_are_read_incrementally_under_a_cumulative_cap(self) -> None:
        wire = b"".join(f"data: {index}\n\n".encode() for index in range(100))
        with patch.object(safe_http, "_transport", return_value=io.BytesIO(wire)):
            lines = []
            with self.assertRaises(ResponseTooLargeError):
                with safe_urlopen("http://127.0.0.1/stream", timeout=1, max_bytes=50) as response:
                    for line in response:
                        lines.append(line)
        self.assertEqual(lines[:2], [b"data: 0\n", b"\n"])
        self.assertLess(sum(map(len, lines)), 51)
        with patch.object(safe_http, "_transport", return_value=io.BytesIO(wire)):
            with safe_urlopen("http://127.0.0.1/stream", timeout=1) as response:
                self.assertEqual(b"".join(response), wire)


if __name__ == "__main__":
    unittest.main()
