"""The phone triage web server: password, pages, and its command line.

SECURITY
--------
- One password, never written in the code, the docs or any lab file. It is,
  in this order: the environment variable PASSWORD_ENV; a file named by
  PASSWORD_FILE_ENV or --password-file (refused inside the code folder);
  else the one chosen on the page's setup screen, stored only as a salted
  hash in the settings folder (credentials.py, outside the code folder).
- With no password at all, the first screen asks for a one-time setup code
  (random, about an hour, one use) that the server writes only to a file in
  that settings folder, never to the console or the log, and then the new
  password. Using the code kills it.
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
from typing import Callable, Dict, Optional
from urllib.parse import parse_qs, urlparse

from .credentials import (MIN_PASSWORD_LEN, CredentialsError, PasswordStore, SetupCode,
                          inside_code_folder, instance_token, proof)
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
PING_APP = "mousereach-phone-triage"
IDLE_EXIT_MINUTES = 30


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
    if inside_code_folder(p):
        raise PasswordError("The password file %s is inside the code folder; "
                            "keep it outside, where it cannot be committed." % p)
    try:
        pw = p.read_text(encoding="utf-8").strip()
    except OSError as e:
        raise PasswordError("Could not read the password file %s (%s)." % (p, e))
    if not pw:
        raise PasswordError("The password file %s is empty." % p)
    return pw


def password_configured(password_file: Optional[str] = None, environ=None) -> bool:
    """True when the variable, a file variable or --password-file gives the
    password (these win over one chosen on the setup screen)."""
    environ = os.environ if environ is None else environ
    return bool(environ.get(PASSWORD_ENV) or password_file or environ.get(PASSWORD_FILE_ENV))


class Gate:
    """Password check, sessions, the wrong-password brake and first-time setup.

    The password is a plain one given at start (variable or file), else the
    stored hash (PasswordStore); with neither, the gate is in setup mode and
    the one-time code (SetupCode) lets the first visitor choose it."""

    def __init__(self, password: Optional[str] = None,
                 store: Optional[PasswordStore] = None,
                 setup: Optional[SetupCode] = None):
        self._store = store
        self._setup = setup
        self._check: Optional[Callable[[str], bool]] = None
        if password:
            secret = password.encode("utf-8")
            self._check = lambda given: hmac.compare_digest(given.encode("utf-8"), secret)
        elif store is not None:
            self._check = store.check_function()
        if self._check is None and (store is None or setup is None):
            raise PasswordError("No password and no way to set one.")
        self._sessions: Dict[str, float] = {}
        self._failures: Dict[str, list] = {}
        self._lock = threading.Lock()

    # --- first-time setup ------------------------------------------------------
    def needs_setup(self) -> bool:
        return self._check is None

    def setup_code_file(self) -> Path:
        """Makes sure a live setup code exists; returns the file holding it."""
        return self._setup.ensure()

    def setup(self, code: str, new: str, confirm: str, address: str):
        """Choose the password with the one-time code. Returns (token, None)
        on success, else (None, the reason to show)."""
        now = time.time()
        if not self.needs_setup():
            return None, "A password is already set; log in with it."
        if self._braked(address, now):
            return None, "Too many wrong tries; wait ten minutes."
        if len(new) < MIN_PASSWORD_LEN:
            return None, "Choose a password of at least %d characters." % MIN_PASSWORD_LEN
        if new != confirm:
            return None, "The two passwords differ."
        if not self._attempt(address, now):
            return None, "Too many wrong tries; wait ten minutes."
        if not self._setup.use(code):
            time.sleep(1.0)
            return None, "Wrong or expired setup code."
        try:
            self._store.save(new)
        except (CredentialsError, OSError) as e:
            return None, "The password could not be stored (%s); ask for a new code." % e
        with self._lock:
            self._check = self._store.check_function()
        return self._new_session(address, now), None

    # --- the brake and sessions ------------------------------------------------
    def _recent(self, address: str, now: float) -> list:
        recent = [t for t in self._failures.get(address, []) if now - t < FAILURE_WINDOW_S]
        self._failures[address] = recent
        return recent

    def _braked(self, address: str, now: float) -> bool:
        with self._lock:
            return len(self._recent(address, now)) >= MAX_FAILURES

    def _attempt(self, address: str, now: float) -> bool:
        """Count one password or code attempt BEFORE it is checked, in one
        step under the lock, so guesses sent in parallel cannot slip past
        MAX_FAILURES while the (slow) check runs. False: braked, not checked.
        A right answer clears the count (_new_session)."""
        with self._lock:
            recent = self._recent(address, now)
            if len(recent) >= MAX_FAILURES:
                return False
            recent.append(now)
            return True

    def _new_session(self, address: str, now: float) -> str:
        token = secrets.token_urlsafe(32)
        with self._lock:
            self._sessions[token] = now + SESSION_HOURS * 3600
            self._failures.pop(address, None)
        return token

    def login(self, given: str, address: str) -> Optional[str]:
        now = time.time()
        if self.needs_setup() or not self._attempt(address, now):
            return None
        if self._check(given):
            return self._new_session(address, now)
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


def make_handler(session: TriageSession, gate: Gate, secure: bool, state_dir=None):
    from .page import LOGIN_PAGE, PHONE_PAGE, SETUP_PAGE

    class Handler(BaseHTTPRequestHandler):
        server_version = "MouseReachPhoneTriage/1"
        sys_version = ""
        gate = None     # set below; read by main() and the tests
        last_request = time.time()      # any request counts as activity

        def log_message(self, fmt, *args):  # quieter, ASCII
            logger.info("%s %s", self.address_string(), fmt % args)

        def parse_request(self):
            Handler.last_request = time.time()
            return super().parse_request()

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
        def _setup_page(self, error="", status=HTTPStatus.OK):
            try:
                gate.setup_code_file()
            except CredentialsError as e:
                error = str(e)
            self._html(SETUP_PAGE.replace("{{ERROR}}", _escape(error))
                       .replace("{{MIN}}", str(MIN_PASSWORD_LEN)), status)

        def _to_page(self, token):
            cookie = "%s=%s; HttpOnly; SameSite=Strict; Path=/; Max-Age=%d%s" % (
                COOKIE, token, SESSION_HOURS * 3600, "; Secure" if secure else "")
            self._send(HTTPStatus.SEE_OTHER, b"", "text/plain",
                       {"Location": "/", "Set-Cookie": cookie})

        def do_GET(self):
            url = urlparse(self.path)
            if url.path == "/ping":         # the launcher's "already running?" check
                # With ?challenge=<random>, prove this is the account's own
                # server: an HMAC of the challenge with the account's token
                # (settings folder); the token itself is never sent.
                out = {"app": PING_APP}
                challenge = (parse_qs(url.query).get("challenge") or [""])[0][:128]
                if challenge:
                    try:
                        out["proof"] = proof(instance_token(state_dir), challenge)
                    except (CredentialsError, OSError) as e:
                        logger.warning("Phone triage: no instance token (%s)", e)
                self._json(HTTPStatus.OK, out)
                return
            if url.path == "/":
                if gate.needs_setup():
                    self._setup_page()
                    return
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
            if url.path == "/setup":
                form = parse_qs(self._body().decode("utf-8", "replace"))
                field = lambda k: (form.get(k) or [""])[0]
                token, error = gate.setup(field("code"), field("password"),
                                          field("confirm"), self.client_address[0])
                if token is None:
                    if not gate.needs_setup():
                        self._send(HTTPStatus.SEE_OTHER, b"", "text/plain", {"Location": "/"})
                        return
                    self._setup_page(error, HTTPStatus.UNAUTHORIZED)
                    return
                logger.info("Phone triage: password chosen on the setup screen")
                self._to_page(token)
                return
            if url.path == "/login":
                form = parse_qs(self._body().decode("utf-8", "replace"))
                if gate.needs_setup():
                    self._send(HTTPStatus.SEE_OTHER, b"", "text/plain", {"Location": "/"})
                    return
                token = gate.login((form.get("password") or [""])[0],
                                   self.client_address[0])
                if token is None:
                    self._html(LOGIN_PAGE.replace("{{ERROR}}", "Wrong password."),
                               HTTPStatus.UNAUTHORIZED)
                    return
                self._to_page(token)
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

    Handler.gate = gate
    return Handler


def _escape(text: str) -> str:
    return (text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
            .replace('"', "&quot;"))


def make_server(session: TriageSession, password: Optional[str] = None,
                host: str = "127.0.0.1", port: int = DEFAULT_PORT,
                certfile: Optional[str] = None, keyfile: Optional[str] = None,
                state_dir=None) -> ThreadingHTTPServer:
    """The server, not yet serving. With ``certfile`` it speaks HTTPS. Without
    ``password`` it uses the hash stored in ``state_dir``, or, with none
    stored, starts in setup mode."""
    if password:
        gate = Gate(password)
    else:
        store = PasswordStore(state_dir)
        gate = Gate(store=store, setup=None if store.exists() else SetupCode(state_dir))
    httpd = ThreadingHTTPServer((host, port), make_handler(session, gate, bool(certfile), state_dir))
    httpd.daemon_threads = True
    if certfile:
        import ssl
        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        ctx.load_cert_chain(certfile, keyfile)
        httpd.socket = ctx.wrap_socket(httpd.socket, server_side=True)
    return httpd


def _idle_watch(session: TriageSession, stop: threading.Event, httpd=None,
                idle_exit_s: float = 0, every_s: float = 60, clock=time.time) -> None:
    """Lets the video go after IDLE_RELEASE_S without an answer, and closes
    the server after ``idle_exit_s`` without any request (0: never), like
    the lab's other tools; the launcher starts it again when needed."""
    while not stop.wait(every_s):
        try:
            session.release_if_idle()
        except Exception as e:
            logger.warning("Phone triage: idle check failed: %s", e)
        if httpd is not None and idle_exit_s and \
                clock() - httpd.RequestHandlerClass.last_request > idle_exit_s:
            logger.info("Phone triage: no request for %d minutes; closing",
                        idle_exit_s // 60)
            stop.set()
            threading.Thread(target=httpd.shutdown, daemon=True).start()
            return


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
                             "Default: the %s variable, else %s, else the password "
                             "chosen on the setup screen." % (PASSWORD_ENV,
                                                              PASSWORD_FILE_ENV))
    parser.add_argument("--state-dir", default=None,
                        help="Settings folder for the stored password hash and the "
                             "one-time setup code (default ~/.mousereach/phone_triage; "
                             "never inside the code folder).")
    parser.add_argument("--idle-exit-minutes", type=int, default=IDLE_EXIT_MINUTES,
                        help="Close after this many minutes without a request "
                             "(default %d; 0 keeps it running)." % IDLE_EXIT_MINUTES)
    parser.add_argument("--cert", default=None, help="TLS certificate (PEM) for HTTPS.")
    parser.add_argument("--key", default=None, help="TLS private key (PEM).")
    from mousereach.review.queue_groups import add_group_arguments
    add_group_arguments(parser)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    if args.pending_dir is None or not Path(args.pending_dir).is_dir():
        print("Triage queue folder not found: %s" % args.pending_dir)
        return 1
    password = None
    try:
        if password_configured(args.password_file):
            password = read_password(args.password_file)
        session = TriageSession(Path(args.pending_dir), group=getattr(args, "group", None))
        httpd = make_server(session, password, args.host, args.port, args.cert, args.key,
                            state_dir=args.state_dir)
    except (PasswordError, CredentialsError) as e:
        print(str(e))
        return 1
    except OSError as e:
        print("Could not listen on %s:%d (%s); is it already running?" % (
            args.host, args.port, e))
        return 1
    gate = httpd.RequestHandlerClass.gate
    if gate.needs_setup():
        # The code itself is never printed or logged: only where to find it.
        print("No password is set yet. The page asks for the one-time setup code "
              "written to %s (valid about an hour and for one use; a new one is "
              "made when the page is opened after that)." % gate.setup_code_file(),
              flush=True)
    stop = threading.Event()
    threading.Thread(target=_idle_watch, daemon=True,
                     args=(session, stop, httpd, max(0, args.idle_exit_minutes) * 60)).start()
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
