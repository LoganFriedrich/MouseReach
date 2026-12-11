"""The phone triage web server: password, pages, and its command line.

SECURITY
--------
- One password, never written in the code, the docs or any lab file: it is
  read at start from the environment variable PASSWORD_ENV, or from a file
  named by PASSWORD_FILE_ENV or --password-file. A password file inside the
  code folder is refused (it would end up in the repository).
- A correct password gives the browser a random session cookie (HttpOnly,
  SameSite=Strict; Secure when served over HTTPS), kept in memory only, valid
  SESSION_HOURS. Wrong passwords are answered slowly and, after
  MAX_FAILURES from one address within FAILURE_WINDOW_S, refused for that
  window.
- Answers are posted as JSON with a custom header, which another site's page
  cannot send without the browser asking this server first (and it says no).
- It listens on 127.0.0.1 unless told otherwise (--host). Making it
  reachable from the network (an address other than this machine, an open
  firewall port, a service that keeps it running) is a separate, deliberate
  step: docs/PHONE_TRIAGE.md.

ASCII-only log text (Windows cp1252 consoles cannot print Unicode).
"""
from __future__ import annotations

import argparse
import hmac
import json
import logging
import os
import secrets
import threading
import time
from http import HTTPStatus
from http.cookies import SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Dict, Optional
from urllib.parse import parse_qs, urlparse

from .session import PhoneTriageError, TriageSession

logger = logging.getLogger(__name__)

PASSWORD_ENV = "MOUSEREACH_PHONE_TRIAGE_PASSWORD"
PASSWORD_FILE_ENV = "MOUSEREACH_PHONE_TRIAGE_PASSWORD_FILE"
DEFAULT_PORT = 8765
SESSION_HOURS = 12
MAX_FAILURES = 10
FAILURE_WINDOW_S = 600
COOKIE = "mr_phone_triage"
API_HEADER = "X-Phone-Triage"


class PasswordError(Exception):
    """No usable password was given; the server does not start."""


def read_password(password_file: Optional[str] = None, environ=None) -> str:
    """The password: the environment variable, else the file (``--password-file``
    or the file variable). A file inside the code folder is refused."""
    environ = os.environ if environ is None else environ
    pw = environ.get(PASSWORD_ENV)
    if pw:
        return pw
    path = password_file or environ.get(PASSWORD_FILE_ENV)
    if not path:
        raise PasswordError(
            "No password: set %s, or name a file outside the code folder with "
            "--password-file or %s." % (PASSWORD_ENV, PASSWORD_FILE_ENV))
    p = Path(path).resolve()
    code_root = Path(__file__).resolve().parents[4]   # the repository (src/..)
    try:
        p.relative_to(code_root)
        inside = True
    except ValueError:
        inside = False
    if inside:
        raise PasswordError("The password file %s is inside the code folder %s; "
                            "keep it outside, where it cannot be committed." % (p, code_root))
    try:
        pw = p.read_text(encoding="utf-8").strip()
    except OSError as e:
        raise PasswordError("Could not read the password file %s (%s)." % (p, e))
    if not pw:
        raise PasswordError("The password file %s is empty." % p)
    return pw


class Gate:
    """Password check, sessions and the wrong-password brake."""

    def __init__(self, password: str):
        self._password = password.encode("utf-8")
        self._sessions: Dict[str, float] = {}
        self._failures: Dict[str, list] = {}
        self._lock = threading.Lock()

    def login(self, given: str, address: str) -> Optional[str]:
        now = time.time()
        with self._lock:
            recent = [t for t in self._failures.get(address, []) if now - t < FAILURE_WINDOW_S]
            self._failures[address] = recent
            if len(recent) >= MAX_FAILURES:
                return None
        if hmac.compare_digest(given.encode("utf-8"), self._password):
            token = secrets.token_urlsafe(32)
            with self._lock:
                self._sessions[token] = now + SESSION_HOURS * 3600
                self._failures.pop(address, None)
            return token
        with self._lock:
            self._failures.setdefault(address, []).append(now)
        time.sleep(1.0)
        return None

    def valid(self, token: Optional[str]) -> bool:
        if not token:
            return False
        with self._lock:
            until = self._sessions.get(token)
            if until is None:
                return False
            if until < time.time():
                self._sessions.pop(token, None)
                return False
            return True

    def logout(self, token: Optional[str]) -> None:
        with self._lock:
            self._sessions.pop(token or "", None)


def make_handler(session: TriageSession, gate: Gate, secure: bool):
    from .page import LOGIN_PAGE, PHONE_PAGE

    class Handler(BaseHTTPRequestHandler):
        server_version = "MouseReachPhoneTriage/1"
        sys_version = ""

        def log_message(self, fmt, *args):  # quieter, ASCII
            logger.info("%s %s", self.address_string(), fmt % args)

        # --- helpers -------------------------------------------------------
        def _token(self) -> Optional[str]:
            c = SimpleCookie(self.headers.get("Cookie") or "")
            m = c.get(COOKIE)
            return m.value if m else None

        def _send(self, status, body: bytes, ctype: str, extra=None):
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("X-Frame-Options", "DENY")
            self.send_header("Referrer-Policy", "no-referrer")
            for k, v in (extra or {}).items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)

        def _json(self, status, obj):
            self._send(status, json.dumps(obj).encode("utf-8"),
                       "application/json; charset=utf-8",
                       {"Cache-Control": "no-store"})

        def _html(self, text, status=HTTPStatus.OK, extra=None):
            hdr = {"Cache-Control": "no-store"}
            hdr.update(extra or {})
            self._send(status, text.encode("utf-8"), "text/html; charset=utf-8", hdr)

        def _authed(self) -> bool:
            return gate.valid(self._token())

        def _body(self) -> bytes:
            n = int(self.headers.get("Content-Length") or 0)
            if n > 100_000:
                raise PhoneTriageError("Request too large.")
            return self.rfile.read(n) if n else b""

        # --- GET -------------------------------------------------------------
        def do_GET(self):
            url = urlparse(self.path)
            if url.path == "/":
                if not self._authed():
                    self._html(LOGIN_PAGE.replace("{{ERROR}}", ""))
                    return
                self._html(PHONE_PAGE)
                return
            if not self._authed():
                self._json(HTTPStatus.UNAUTHORIZED, {"error": "Log in again."})
                return
            try:
                if url.path == "/api/state":
                    self._json(HTTPStatus.OK, session.state())
                    return
                if url.path.startswith("/frame/"):
                    n = int(url.path.rsplit("/", 1)[1].split(".")[0])
                    pic = session.picture(n)
                    self._send(HTTPStatus.OK, pic, "image/jpeg",
                               {"Cache-Control": "private, max-age=600"})
                    return
            except PhoneTriageError as e:
                self._json(HTTPStatus.CONFLICT, {"error": str(e)})
                return
            except (ValueError, IndexError) as e:
                self._json(HTTPStatus.BAD_REQUEST, {"error": str(e)})
                return
            except Exception as e:
                logger.exception("Phone triage: request failed")
                self._json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(e)})
                return
            self._json(HTTPStatus.NOT_FOUND, {"error": "Not found."})

        # --- POST ------------------------------------------------------------
        def do_POST(self):
            url = urlparse(self.path)
            if url.path == "/login":
                form = parse_qs(self._body().decode("utf-8", "replace"))
                token = gate.login((form.get("password") or [""])[0],
                                   self.client_address[0])
                if token is None:
                    self._html(LOGIN_PAGE.replace("{{ERROR}}", "Wrong password."),
                               HTTPStatus.UNAUTHORIZED)
                    return
                cookie = "%s=%s; HttpOnly; SameSite=Strict; Path=/; Max-Age=%d%s" % (
                    COOKIE, token, SESSION_HOURS * 3600, "; Secure" if secure else "")
                self._send(HTTPStatus.SEE_OTHER, b"", "text/plain",
                           {"Location": "/", "Set-Cookie": cookie})
                return
            if not self._authed():
                self._json(HTTPStatus.UNAUTHORIZED, {"error": "Log in again."})
                return
            if self.headers.get(API_HEADER) != "1":
                self._json(HTTPStatus.FORBIDDEN, {"error": "Missing header."})
                return
            try:
                data = json.loads(self._body() or b"{}")
                if url.path == "/api/answer":
                    out = session.answer(
                        int(data["segment_num"]), data.get("outcome"),
                        data.get("reach"), data.get("bounds"),
                        str(data.get("notes") or ""), bool(data.get("keep")))
                    self._json(HTTPStatus.OK, out)
                    return
                if url.path == "/api/needs-desktop":
                    self._json(HTTPStatus.OK, session.needs_desktop(int(data["segment_num"])))
                    return
                if url.path == "/api/logout":
                    gate.logout(self._token())
                    session.release()
                    self._json(HTTPStatus.OK, {"ok": True})
                    return
            except PhoneTriageError as e:
                self._json(HTTPStatus.CONFLICT, {"error": str(e)})
                return
            except (KeyError, ValueError, TypeError) as e:
                self._json(HTTPStatus.BAD_REQUEST, {"error": "Bad request: %s" % e})
                return
            except Exception as e:
                logger.exception("Phone triage: request failed")
                self._json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(e)})
                return
            self._json(HTTPStatus.NOT_FOUND, {"error": "Not found."})

    return Handler


def make_server(session: TriageSession, password: str, host: str = "127.0.0.1",
                port: int = DEFAULT_PORT, certfile: Optional[str] = None,
                keyfile: Optional[str] = None) -> ThreadingHTTPServer:
    """The server, not yet serving. With ``certfile`` it speaks HTTPS."""
    gate = Gate(password)
    httpd = ThreadingHTTPServer((host, port), make_handler(session, gate, bool(certfile)))
    httpd.daemon_threads = True
    if certfile:
        import ssl
        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        ctx.load_cert_chain(certfile, keyfile)
        httpd.socket = ctx.wrap_socket(httpd.socket, server_side=True)
    return httpd


def _idle_watch(session: TriageSession, stop: threading.Event) -> None:
    while not stop.wait(60):
        try:
            session.release_if_idle()
        except Exception as e:
            logger.warning("Phone triage: idle check failed: %s", e)


def main(argv=None) -> int:
    from mousereach.review.staging import DEFAULT_PENDING_DIR
    parser = argparse.ArgumentParser(
        prog="python -m mousereach.review.phone_triage",
        description="Phone triage page: answer triage pellets from a phone's "
                    "browser. Listens on this machine only unless --host says "
                    "otherwise.")
    parser.add_argument("--pending-dir", type=Path, default=DEFAULT_PENDING_DIR,
                        help="The triage queue folder (default: the configured "
                             "triage queue).")
    parser.add_argument("--host", default="127.0.0.1",
                        help="Address to listen on (default 127.0.0.1: this machine "
                             "only).")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--password-file", default=None,
                        help="File holding the password (outside the code folder). "
                             "Default: the %s variable, else %s." % (PASSWORD_ENV,
                                                                     PASSWORD_FILE_ENV))
    parser.add_argument("--cert", default=None, help="TLS certificate (PEM) for HTTPS.")
    parser.add_argument("--key", default=None, help="TLS private key (PEM).")
    from mousereach.review.queue_groups import add_group_arguments
    add_group_arguments(parser)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    if args.pending_dir is None or not Path(args.pending_dir).is_dir():
        print("Triage queue folder not found: %s" % args.pending_dir)
        return 1
    try:
        password = read_password(args.password_file)
    except PasswordError as e:
        print(str(e))
        return 1
    session = TriageSession(Path(args.pending_dir), group=getattr(args, "group", None))
    httpd = make_server(session, password, args.host, args.port, args.cert, args.key)
    stop = threading.Event()
    threading.Thread(target=_idle_watch, args=(session, stop), daemon=True).start()
    scheme = "https" if args.cert else "http"
    print("Phone triage on %s://%s:%d/ over %s (Ctrl+C stops)" % (
        scheme, args.host, args.port, args.pending_dir), flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        stop.set()
        session.release()
        httpd.server_close()
    return 0
