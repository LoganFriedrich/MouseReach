"""The phone triage page: its walk through the queue, its lock against the
desktop window, its pictures, its password and its web answers.

WHY: a reviewer answers triage pellets from a phone. The page asks what the
review window asks (the same queue, order, pellets and suggestion), shows
exactly the frame it names, never takes a video a desktop window has open
(nor lets a desktop window take the one on the phone), leaves a pellet in
the queue on "Needs desktop", and keeps out anyone without the password.
That its saved answers equal the window's is test_phone_answer_equals_
desktop_answer.py. Built under tmp_path with invented ids; the server
listens on 127.0.0.1 only.
"""
import http.client
import json
import threading
import time

import cv2
import numpy as np
import pytest

from phone_triage_support import (STEM, frame_value, freeze_clock_and_name,
                                  make_bundle, point_roots_at)
from mousereach.review import review_claims
from mousereach.review.phone_triage import server as srv
from mousereach.review.phone_triage.session import (IDLE_RELEASE_S, PhoneTriageError,
                                                    TriageSession)
from mousereach.watcher import claim_marker as cm


@pytest.fixture
def queue(tmp_path, monkeypatch):
    q = point_roots_at(tmp_path, monkeypatch)
    freeze_clock_and_name(monkeypatch)
    return q


def _held_by_a_desktop_window(bundle):
    assert cm.take(review_claims.claims_dir(bundle), bundle.name, "OTHERPC/reviewer-b",
                   review_claims.SUFFIX, process="1 1.0")


def _review(bundle):
    p = bundle / f"{bundle.name}_causal_review.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


# --------------------------------------------------------------- the walk

def test_the_page_asks_the_triaged_pellets_in_order(queue):
    b = make_bundle(queue)
    s = TriageSession(queue)
    st = s.state()
    assert (st["video"], st["segment_num"], st["pellet_index"], st["pellet_count"]) == (STEM, 1, 1, 2)
    assert (st["start_frame"], st["end_frame"]) == (50, 149)
    # The window's own suggestion: the reach nearest the interaction frame,
    # opened a little before it.
    assert st["suggested_reach"] == {"start": 100, "end": 112, "reach_id": 2}
    assert st["default_reach"] == 1 and st["reaches"][1]["likely"]
    assert st["opening_frame"] == 75
    assert st["outcome_choices"] == ["untouched", "displaced_sa", "displaced_outside",
                                     "retrieved", "abnormal"]
    s.answer(1, "retrieved", {"index": 1}, None, "")
    st = s.state()
    assert st["segment_num"] == 2 and st["pellet_index"] == 2
    s.answer(2, "untouched", None, None, "")
    assert s.state()["done"]                     # pellet 3 was not triaged
    assert review_claims.holder(b) is None       # the finished video is let go


def test_the_picture_is_the_frame_asked_for(queue):
    make_bundle(queue)
    s = TriageSession(queue)
    s.state()
    for n in (50, 51, 97, 149):
        img = cv2.imdecode(np.frombuffer(s.picture(n), np.uint8), cv2.IMREAD_GRAYSCALE)
        assert abs(int(img.mean()) - frame_value(n)) <= 3, n
    with pytest.raises(PhoneTriageError):
        s.picture(150)                           # outside this pellet
    s.release()


def test_needs_desktop_saves_nothing_and_leaves_the_pellet_open(queue):
    b = make_bundle(queue)
    s = TriageSession(queue)
    s.state()
    s.needs_desktop(1)
    assert s.state()["segment_num"] == 2
    assert _review(b) is None
    s.answer(2, "untouched", None, None, "")
    doc = _review(b)
    by = {r["segment_num"]: r for r in doc["segments"]}
    assert by[1]["answers"] == {"reviewed": False}           # still open
    from mousereach.review import triage_answers as ta
    assert ta.triage_bundle_eligible(b)                       # still in the queue's work


def test_a_stale_page_cannot_answer_another_pellet(queue):
    make_bundle(queue)
    s = TriageSession(queue)
    s.state()
    with pytest.raises(PhoneTriageError):
        s.answer(2, "retrieved", {"index": 0}, None, "")
    s.release()


# --------------------------------------------------------------- the lock

def test_the_phone_skips_a_video_a_desktop_window_has_open(queue):
    b = make_bundle(queue)
    _held_by_a_desktop_window(b)
    s = TriageSession(queue)
    assert s.state()["done"]
    assert review_claims.holder(b) == "OTHERPC/reviewer-b"


def test_a_desktop_window_skips_the_video_open_on_the_phone(queue):
    from types import SimpleNamespace
    from mousereach.review.causal_review_widget import CausalReviewWidget as W
    b = make_bundle(queue)
    s = TriageSession(queue)
    s.state()
    assert review_claims.holder(b) == review_claims.who()
    # A desktop window is another process: its claim is refused while the
    # phone server holds the marker.
    marker = review_claims.claims_dir(b) / f"{b.name}{review_claims.SUFFIX}"
    assert marker.is_file()
    assert not cm.take(review_claims.claims_dir(b), b.name, "OTHERPC/reviewer-b",
                       review_claims.SUFFIX, process="1 1.0")
    win = SimpleNamespace(_bundle_dir=None, _pool_cache=None,
                          _bundle_eligible=lambda bundle, root: True)
    s.release()
    assert not marker.exists()
    picked, _ = W._pick_eligible(win, [b], queue.parent)
    assert picked == b
    review_claims.release(b)


def test_an_answer_is_refused_once_a_desktop_window_took_the_video(queue):
    b = make_bundle(queue)
    s = TriageSession(queue)
    s.state()
    review_claims.release(b)                     # e.g. broken as idle
    _held_by_a_desktop_window(b)
    with pytest.raises(PhoneTriageError, match="open in a review window"):
        s.answer(1, "retrieved", {"index": 1}, None, "")
    assert _review(b) is None


def test_looking_without_saving_keeps_the_claim_in_use(queue, monkeypatch):
    """A long look at one pellet (pictures, reloads) touches the claim, so it
    never goes idle for a desktop window while the phone works; at most once
    a minute."""
    b = make_bundle(queue)
    s = TriageSession(queue)
    s.state()
    touched = []
    monkeypatch.setattr(review_claims, "touch", lambda bundle: touched.append(bundle))
    s._claim_touched = 0.0
    s.picture(60)
    assert touched == [b]
    s.picture(61)
    s.state()
    assert touched == [b]                       # not again within the minute
    s._claim_touched = 0.0
    s.state()
    assert touched == [b, b]
    s.release()


def test_an_answer_is_refused_when_the_review_was_saved_elsewhere(queue):
    b = make_bundle(queue)
    s = TriageSession(queue)
    s.state()
    s.answer(1, "retrieved", {"index": 1}, None, "")    # the phone's own save is fine
    before = (b / f"{b.name}_causal_review.json").read_text(encoding="utf-8")
    # someone else writes the review file (a window that broke an idle claim)
    p = b / f"{b.name}_causal_review.json"
    p.write_text(before.replace('"retrieved"', '"displaced_sa"'), encoding="utf-8")
    with pytest.raises(PhoneTriageError, match="saved elsewhere"):
        s.answer(2, "untouched", None, None, "")
    assert "displaced_sa" in p.read_text(encoding="utf-8")   # not written over
    s.release()


def test_a_bundle_gone_from_the_queue_gives_the_desktops_message(queue, monkeypatch):
    from mousereach.review import causal_review_io as io
    from mousereach.review import triage_answers as ta
    make_bundle(queue)
    s = TriageSession(queue)
    s.state()

    def gone(**kw):
        kw["problems"].append("The lasting copy was kept.")
        raise io.ReviewFolderGone("The video left the queue while it was open.")
    monkeypatch.setattr(ta, "write_review", gone)
    with pytest.raises(PhoneTriageError) as e:
        s.answer(1, "retrieved", {"index": 1}, None, "")
    text = str(e.value)
    assert text.startswith("[NOT SAVED IN THE QUEUE] " + STEM)
    assert "lasting copy was kept" in text and "left the queue" in text
    s.release()


def test_an_idle_phone_lets_the_video_go(queue):
    b = make_bundle(queue)
    s = TriageSession(queue)
    s.state()
    assert not s.release_if_idle(time.time() + 60)
    assert s.release_if_idle(time.time() + IDLE_RELEASE_S + 1)
    assert review_claims.holder(b) is None and s.frames is None


# --------------------------------------------------------------- password

def test_the_password_comes_from_the_environment_or_a_file_outside_the_code(tmp_path):
    assert srv.read_password(environ={srv.PASSWORD_ENV: "pw-env"}) == "pw-env"
    f = tmp_path / "pw.txt"
    f.write_text("pw-file\n", encoding="utf-8")
    assert srv.read_password(environ={srv.PASSWORD_FILE_ENV: str(f)}) == "pw-file"
    assert srv.read_password(str(f), environ={}) == "pw-file"
    with pytest.raises(srv.PasswordError):
        srv.read_password(environ={})
    inside = srv.Path(srv.__file__).resolve().parent / "pw.txt"   # never created
    with pytest.raises(srv.PasswordError, match="inside the code folder"):
        srv.read_password(str(inside), environ={})


# --------------------------------------------------------------- the web

@pytest.fixture
def web(queue, monkeypatch):
    monkeypatch.setattr(srv.time, "sleep", lambda s: None)    # wrong-password brake
    b = make_bundle(queue)
    session = TriageSession(queue)
    httpd = srv.make_server(session, "correct horse", "127.0.0.1", 0)
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    port = httpd.server_address[1]

    def req(method, path, body=None, headers=None, cookie=None):
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
        h = dict(headers or {})
        if cookie:
            h["Cookie"] = cookie
        c.request(method, path, body=body, headers=h)
        r = c.getresponse()
        data = r.read()
        c.close()
        return r, data

    yield req, b
    httpd.shutdown()
    httpd.server_close()
    session.release()


def _login(req, pw="correct horse"):
    r, _ = req("POST", "/login", "password=" + pw.replace(" ", "+"),
               {"Content-Type": "application/x-www-form-urlencoded"})
    return r, (r.getheader("Set-Cookie") or "").split(";")[0]


def test_nothing_is_served_without_the_password(web):
    req, b = web
    r, body = req("GET", "/")
    assert r.status == 200 and b'name="password"' in body and b"Save + Next" not in body
    for path in ("/api/state", "/frame/60.jpg"):
        r, _ = req("GET", path)
        assert r.status == 401
    r, _ = req("POST", "/api/answer", json.dumps({"segment_num": 1}),
               {"X-Phone-Triage": "1"})
    assert r.status == 401
    r, cookie = _login(req, "wrong")
    assert r.status == 401 and not cookie
    assert review_claims.holder(b) is None       # nothing was opened


def test_wrong_passwords_lock_the_address_out(web):
    req, _ = web
    for _ in range(srv.MAX_FAILURES):
        _login(req, "wrong")
    r, cookie = _login(req)                      # even the right one, for a while
    assert r.status == 401 and not cookie


def test_the_page_answers_over_the_web(web):
    req, b = web
    r, cookie = _login(req)
    assert r.status == 303 and "HttpOnly" in r.getheader("Set-Cookie")
    assert "SameSite=Strict" in r.getheader("Set-Cookie")
    r, body = req("GET", "/", cookie=cookie)
    assert b"Save + Next" in body and b"Needs desktop" in body
    r, body = req("GET", "/api/state", cookie=cookie)
    st = json.loads(body)
    assert st["segment_num"] == 1
    r, body = req("GET", "/frame/%d.jpg" % st["opening_frame"], cookie=cookie)
    assert r.status == 200 and r.getheader("Content-Type") == "image/jpeg" and body[:2] == b"\xff\xd8"
    answer = json.dumps({"segment_num": 1, "outcome": "retrieved", "reach": {"index": 1},
                         "bounds": None, "notes": "", "keep": False})
    r, _ = req("POST", "/api/answer", answer, {"Content-Type": "application/json"}, cookie)
    assert r.status == 403                       # no page header: not from this page
    assert _review(b) is None
    r, body = req("POST", "/api/answer", answer,
                  {"Content-Type": "application/json", "X-Phone-Triage": "1"}, cookie)
    assert r.status == 200 and json.loads(body)["saved"]
    by = {s["segment_num"]: s for s in _review(b)["segments"]}
    assert by[1]["human"]["outcome"] == "retrieved"
    r, body = req("POST", "/api/needs-desktop", json.dumps({"segment_num": 2}),
                  {"Content-Type": "application/json", "X-Phone-Triage": "1"}, cookie)
    assert r.status == 200
    r, body = req("GET", "/api/state", cookie=cookie)
    assert json.loads(body)["done"]
