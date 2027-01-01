"""The listening HTTP server wrapper and socket setup for `serve.handler`."""
from __future__ import annotations

import os
import socket
import ssl
import sys
import threading
import time
from http.server import ThreadingHTTPServer

from serve.handler_body import HTTP_HEAD_S
from serve.router import Router
from serve.security import host_names_for, url_host
from serve.service import Service
from serve.util.ui_state import UIState


class Server(ThreadingHTTPServer):
    # On Windows SO_REUSEADDR lets a second process hijack an already-bound port; use SO_EXCLUSIVEADDRUSE instead.
    allow_reuse_address = os.name != "nt"
    request_queue_size = 256      # socketserver's backlog of 5 resets some clients of a burst of simultaneous connections

    router: Router | None = None
    web: Server | None = None                   # split ports: the page's listener, which ends with this one
    tls_context: ssl.SSLContext | None = None   # set: every accepted connection does its TLS handshake here

    def __init__(self, server_address, request_handler_cls, *args, tls_context=None, **kwargs):
        # socketserver only knows AF_INET; an IPv6 literal needs the other family, or the
        # bind fails with getaddrinfo and the port probe blames a port that is free
        if ":" in server_address[0]:
            self.address_family = socket.AF_INET6
        self.tls_context = tls_context
        self._head_deadlines: dict[int, float] = {}
        self.log_stop = threading.Event()
        super().__init__(server_address, request_handler_cls, *args, **kwargs)

    def server_bind(self):
        if os.name == "nt" and hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        super().server_bind()

    def finish_request(self, request, client_address):
        """With a TLS context the handshake runs here and the head's budget covers it: wrap_socket detaches the
        plain socket's descriptor into the TLS socket, so the request is served and shut down on that one."""
        if self.tls_context is None:
            super().finish_request(request, client_address)
            return
        from serve.tls import TLS_HANDSHAKE_S, handshake_server_socket
        head_deadline = time.monotonic() + HTTP_HEAD_S
        tls_sock = handshake_server_socket(self.tls_context, request, min(TLS_HANDSHAKE_S, HTTP_HEAD_S))
        self._head_deadlines[id(tls_sock)] = head_deadline
        try:
            super().finish_request(tls_sock, client_address)
        finally:
            self._head_deadlines.pop(id(tls_sock), None)
            if hasattr(tls_sock, "close_notify"):
                tls_sock.close_notify()
            super().shutdown_request(tls_sock)     # the plain socket is detached: the TLS socket holds the connection

    def shutdown(self):
        self.log_stop.set()
        if self.web is not None:
            self.web.shutdown()
        if getattr(self, "ui_state", None) is not None:
            self.ui_state.close()
        super().shutdown()

    def server_close(self):
        self.log_stop.set()
        if self.web is not None:
            self.web.server_close()
        if getattr(self, "ui_state", None) is not None:
            self.ui_state.close()
        super().server_close()
        if self.router is not None:
            self.router.stop_telemetry()           # serve() started the sampler, so closing the server ends it

    def handle_error(self, request, client_address):
        # a hang-up, a TLS handshake timeout or plain HTTP sent to an HTTPS port needs no stack trace
        if not isinstance(sys.exc_info()[1], (ConnectionError, TimeoutError, ssl.SSLError)):
            super().handle_error(request, client_address)


def listen_socket(fd: int) -> socket.socket:
    """The listening TCP socket already open on descriptor `fd` (--listen-fd), as systemd socket activation passes
    one. ValueError when the descriptor holds something else."""
    if fd < 0:
        raise ValueError(f"--listen-fd {fd}: not a socket")
    try:
        sock = socket.socket(fileno=fd)
    except OSError as e:
        raise ValueError(f"--listen-fd {fd}: not a socket ({e.strerror or e})") from None
    why = ""
    try:
        listening = (sock.family in (socket.AF_INET, socket.AF_INET6) and sock.type == socket.SOCK_STREAM
                     and sock.getsockopt(socket.SOL_SOCKET, socket.SO_ACCEPTCONN))
    except OSError as e:                # a state that can't be read is refused, never assumed
        listening, why = False, f" ({e.strerror or e})"
    if not listening:
        sock.detach()
        raise ValueError(f"--listen-fd {fd}: not a listening TCP socket{why}")
    sock.set_inheritable(False)     # systemd passes it inheritable; no process the server starts may hold the API's socket
    return sock


def _server(address, handler, sock: socket.socket | None, tls_context: ssl.SSLContext | None = None) -> Server:
    """A Server bound to `address`, or on `sock` when one is given (bound and listening already)."""
    if sock is None:
        return Server(address, handler, tls_context=tls_context)
    httpd = Server(address, handler, bind_and_activate=False, tls_context=tls_context)
    httpd.socket.close()
    httpd.socket, httpd.server_address = sock, sock.getsockname()
    return httpd


def serve_http(target: Service | Router, *, make_handler, api_origin_script,
               host="127.0.0.1", port=8080, web_host="127.0.0.1", web_port=None,
               sock: socket.socket | None = None, tls_context: ssl.SSLContext | None = None) -> ThreadingHTTPServer:
    """The listening server. With `web_port` apart from `port`, two listeners: the page and its data on
    `web_host`/`web_port`, the client APIs on `host`/`port`; the API-side server is returned, its `.web` holding the
    page-side one, and both end with it. Without `web_port`: one socket. `sock` (--listen-fd), when given, is the
    API-side socket in place of binding `host`:`port`."""
    router = target if isinstance(target, Router) else Router([target])
    shared = router.shared
    split = web_port is not None
    names = host_names_for(host, shared.allowed_hosts, shared.trusted_origins)
    if split:
        names |= host_names_for(web_host, shared.allowed_hosts, shared.trusted_origins)
    shared.host_names = names
    if router.services:                                 # with models still to register, they start it
        router.start_telemetry()
    if not split:
        httpd = _server((host, port), make_handler(router), sock, tls_context)
        httpd.ui_state = UIState(router)
    else:
        # the API on an address of its own is named to the page; on any address or the page's, the page uses its own host
        api_host = None if host in ("0.0.0.0", "", "::") or host == web_host else url_host(host)
        httpd = _server((host, port), make_handler(router, surface="api", web_port=web_port), sock, tls_context)
        try:
            web = Server((web_host, web_port), make_handler(router, surface="web",
                                                            api_script=api_origin_script(api_host, port)),
                         tls_context=tls_context)
        except OSError:
            httpd.server_close()
            raise
        web.ui_state = UIState(router)
        httpd.web = web
        threading.Thread(target=web.serve_forever, daemon=True).start()
    httpd.router = router
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return httpd
