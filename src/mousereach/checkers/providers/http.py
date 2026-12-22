"""One HTTPS POST of JSON with the retries every adapter shares. Standard library only, so a recorded exchange replays through the same code.

Retried, with a bounded wait that honours the server's ``retry-after``: 429 (rate limit), 529 (overloaded), 5xx, 408, and a connection that
failed. Not retried: 400, 401, 403, 404, 413 (asking again cannot help). After the last try the error goes up as a ProviderError whose text
holds the status, the provider's own error type and message and the request id, and never a request header: the key cannot reach a log.

ASCII-only text.
"""
from __future__ import annotations

import json
import random
import time
import urllib.error
import urllib.request
from typing import Callable, Dict, Optional, Tuple

from .base import ProviderError

MAX_TRIES = 6
MAX_WAIT_S = 120.0
RETRY_STATUS = (408, 429, 500, 502, 503, 504, 529)


def redact(text: str, secret: str) -> str:
    return text.replace(secret, "[key]") if secret else text


class Transport:
    """``post(url, headers, body bytes, timeout) -> (status, response headers (lower-case keys), body bytes)``. Raises OSError when no answer
    came. A test gives its own (a replay of recorded exchanges)."""

    def post(self, url: str, headers: Dict[str, str], body: bytes, timeout: float) -> Tuple[int, Dict[str, str], bytes]:
        req = urllib.request.Request(url, data=body, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.status, {k.lower(): v for k, v in r.headers.items()}, r.read()
        except urllib.error.HTTPError as e:
            return e.code, {k.lower(): v for k, v in (e.headers or {}).items()}, e.read()


def _kind(status: int) -> str:
    return {400: "bad_request", 401: "auth", 403: "auth", 404: "bad_request", 413: "too_large", 429: "rate", 529: "overloaded"}.get(
        status, "server" if status >= 500 else "other")


def _wait(headers: Dict[str, str], attempt: int) -> float:
    try:
        w = float(headers.get("retry-after", ""))
    except ValueError:
        w = min(MAX_WAIT_S, 2.0 * (2 ** attempt)) * (0.75 + 0.5 * random.random())
    return max(0.0, min(MAX_WAIT_S, w))


def post_json(url: str, headers: Dict[str, str], payload: dict, secret: str = "", timeout: float = 600.0, transport: Optional[Transport] = None,
              sleep: Optional[Callable[[float], None]] = None, request_id_header: str = "request-id",
              on_wait: Optional[Callable[[str], None]] = None) -> Tuple[dict, Dict[str, str]]:
    """The parsed JSON reply and its headers. Raises ProviderError."""
    transport = transport or Transport()
    sleep = sleep or time.sleep                      # looked up at call time, so a test can stand in for the wait
    body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    last = None
    for attempt in range(MAX_TRIES):
        try:
            status, rh, rb = transport.post(url, headers, body, timeout)
        except OSError as e:
            last = ProviderError("network", redact("no answer from the provider (%s)" % type(e).__name__, secret))
            status, rh = None, {}
        else:
            rid = rh.get(request_id_header, "") or rh.get("x-request-id", "")
            if 200 <= status < 300:
                try:
                    doc = json.loads(rb.decode("utf-8"))
                except ValueError:
                    raise ProviderError("other", "the provider's reply is not JSON (status %d)" % status, status, rid)
                return doc, rh
            etype, emsg = "", ""
            try:
                err = json.loads(rb.decode("utf-8", "replace")).get("error") or {}
                if isinstance(err, dict):
                    etype, emsg = str(err.get("type") or err.get("code") or ""), str(err.get("message") or "")
            except (ValueError, AttributeError):
                pass
            last = ProviderError(_kind(status), redact("the provider answered %d %s: %s%s" % (status, etype, emsg[:300], (" (request %s)" % rid) if rid else ""),
                                                       secret), status, rid)
            if status not in RETRY_STATUS:
                raise last
        if attempt + 1 < MAX_TRIES:
            w = _wait(rh, attempt)
            if on_wait:
                on_wait("waiting %.0f s before trying again (%s)" % (w, last.kind))
            sleep(w)
    raise last
