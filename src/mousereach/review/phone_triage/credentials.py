"""The phone triage page's password, kept outside the code folder.

- A chosen password is stored only as a salted PBKDF2-SHA256 hash in
  ``<state dir>/password.json`` (default ``~/.mousereach/phone_triage``, the
  account's own settings folder, which only that account and administrators
  can read). The password itself is never written anywhere.
- With no password set, the server makes a one-time setup code
  (SetupCode): random, valid SETUP_CODE_TTL_S, good for one use. It is
  written only to ``<state dir>/setup_code.txt`` (never printed or logged),
  so it can be read out to the person, who types it on the page's first
  screen and chooses the password there. Using it, or its expiry, deletes the
  file; an expired code is replaced by a new one when the setup screen is
  next shown.
- A state folder inside the code folder is refused: nothing about the
  password may end up in the repository.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import os
import secrets
import threading
import time
from pathlib import Path
from typing import Callable, Optional

PBKDF2_ITERATIONS = 600_000
SETUP_CODE_TTL_S = 3600
MIN_PASSWORD_LEN = 8
PASSWORD_FILE = "password.json"
SETUP_CODE_FILE = "setup_code.txt"


class CredentialsError(Exception):
    """The password or its folder cannot be used; nothing was stored."""


def code_root() -> Path:
    """The repository folder (src/..): nothing secret may live under it."""
    return Path(__file__).resolve().parents[4]


def inside_code_folder(path) -> bool:
    try:
        Path(path).resolve().relative_to(code_root())
        return True
    except ValueError:
        return False


def default_state_dir() -> Path:
    return Path.home() / ".mousereach" / "phone_triage"


def state_dir_checked(path=None) -> Path:
    d = Path(path) if path else default_state_dir()
    if inside_code_folder(d):
        raise CredentialsError("The phone triage settings folder %s is inside the code "
                               "folder %s; keep it outside." % (d, code_root()))
    return d


def _write_private(path: Path, text: str) -> None:
    """Write ``text`` to ``path`` through a temporary file and one rename."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name("." + path.name + ".%s.tmp" % secrets.token_hex(4))
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    try:
        os.chmod(tmp, 0o600)          # POSIX; on Windows the profile folder's rights apply
    except OSError:
        pass
    os.replace(tmp, path)


def hash_password(password: str, iterations: Optional[int] = None) -> dict:
    it = int(iterations or PBKDF2_ITERATIONS)
    salt = secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, it)
    return {"scheme": "pbkdf2_sha256", "iterations": it,
            "salt": salt.hex(), "hash": digest.hex()}


def verify_password(password: str, record: dict) -> bool:
    if record.get("scheme") != "pbkdf2_sha256":
        return False
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"),
                                 bytes.fromhex(record["salt"]), int(record["iterations"]))
    return hmac.compare_digest(digest.hex(), record["hash"])


class PasswordStore:
    """The hashed password in the state folder."""

    def __init__(self, state_dir=None):
        self.dir = state_dir_checked(state_dir)
        self.path = self.dir / PASSWORD_FILE

    def exists(self) -> bool:
        return self.path.is_file()

    def check_function(self) -> Optional[Callable[[str], bool]]:
        """A function telling a right password from a wrong one, or None
        when no password is stored."""
        if not self.exists():
            return None
        try:
            record = json.loads(self.path.read_text(encoding="utf-8"))
            bytes.fromhex(record["salt"]), int(record["iterations"]), record["hash"]
        except (OSError, ValueError, KeyError, TypeError) as e:
            raise CredentialsError("The stored password %s cannot be read (%s); delete "
                                   "it to choose a new one with a setup code."
                                   % (self.path, e))
        return lambda given: verify_password(given, record)

    def save(self, password: str) -> None:
        if len(password) < MIN_PASSWORD_LEN:
            raise CredentialsError("Choose a password of at least %d characters."
                                   % MIN_PASSWORD_LEN)
        _write_private(self.path, json.dumps(hash_password(password), indent=2))


INSTANCE_TOKEN_FILE = "instance_token"


def instance_token(state_dir=None) -> bytes:
    """This account's secret for telling its own server from anything else
    on the port: made once, kept in the settings folder (which only the
    account and administrators can read). The server proves it knows it by
    answering the launcher's random challenge (proof); it is never sent."""
    d = state_dir_checked(state_dir)
    p = d / INSTANCE_TOKEN_FILE
    try:
        text = p.read_text(encoding="ascii").strip()
        if len(text) >= 32:
            return text.encode("ascii")
    except OSError:
        pass
    _write_private(p, secrets.token_hex(32))
    return p.read_text(encoding="ascii").strip().encode("ascii")


def proof(token: bytes, challenge: str) -> str:
    return hmac.new(token, challenge.encode("ascii", "replace"), hashlib.sha256).hexdigest()


class SetupCode:
    """The one-time code that lets the first visitor choose the password."""

    def __init__(self, state_dir=None, ttl_s: int = SETUP_CODE_TTL_S,
                 clock: Callable[[], float] = time.time):
        self.dir = state_dir_checked(state_dir)
        self.path = self.dir / SETUP_CODE_FILE
        self.ttl_s = ttl_s
        self.clock = clock
        self._lock = threading.Lock()
        self._digest: Optional[bytes] = None
        self._expires = 0.0
        self.used = False

    def ensure(self) -> Path:
        """A live code exists (a new one is made when none is, or it
        expired); returns the file it is written to."""
        with self._lock:
            if self.used:
                raise CredentialsError("The setup code was already used.")
            if self._digest is None or self.clock() >= self._expires:
                self._new()
            return self.path

    def _new(self) -> None:
        raw = secrets.token_hex(6).upper()           # 12 hex digits
        code = "-".join(raw[i:i + 4] for i in range(0, 12, 4))
        self._digest = hashlib.sha256(code.encode("ascii")).digest()
        self._expires = self.clock() + self.ttl_s
        until = time.strftime("%H:%M", time.localtime(self._expires))
        _write_private(self.path, "%s\nOne-time setup code for the phone triage page, "
                       "valid until %s and for one use.\n" % (code, until))

    def use(self, given: str) -> bool:
        """True once, for the right code before it expires; the code is then dead."""
        norm = (given or "").strip().upper().replace(" ", "")
        with self._lock:
            if self.used or self._digest is None:
                return False
            if self.clock() >= self._expires:
                self._discard()
                return False
            if not hmac.compare_digest(hashlib.sha256(norm.encode("ascii", "replace")).digest(),
                                       self._digest):
                return False
            self.used = True
            self._discard()
            return True

    def _discard(self) -> None:
        self._digest = None
        try:
            self.path.unlink()
        except OSError:
            pass
