"""The listening server: a ThreadingHTTPServer whose accepted sockets do their TLS handshake under tls_context
before their request is served, and end with close_notify."""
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