"""The phone triage page's first-time password setup, its launcher, its
idle close and its zoom fallback.

WHY: the reviewer reaches the server from a phone with Remote Desktop and
uses the page in a browser there, so nobody needs to sit at a PC to set the
password: with none set, the server makes a one-time code (one use, about
an hour) that is written only to a file in the account's settings folder,
never to the console or the code folder, and the page's first screen trades
it for a password that is stored only as a salted hash. One command (the
launcher) starts the server on 127.0.0.1 at Idle priority if it is not
running and opens it in Edge full screen; nothing here starts a real
server process or browser (both are replaced by recorders). Built under
tmp_path with invented ids.
"""
import http.client
import json
import subprocess
import threading
import types

import pytest

from phone_triage_support import freeze_clock_and_name, make_bundle, point_roots_at
from mousereach.review.phone_triage import credentials as cr
from mousereach.review.phone_triage import launcher as la
from mousereach.review.phone_triage import page
from mousereach.review.phone_triage import server as srv
from mousereach.review.phone_triage.session import TriageSession


@pytest.fixture(autouse=True)
def quick_hash(monkeypatch):
    monkeypatch.setattr(cr, "PBKDF2_ITERATIONS", 1000)     # the real count is slow on purpose
    monkeypatch.setattr(srv.time, "sleep", lambda s: None)  # wrong-code brake


@pytest.fixture
def queue(tmp_path, monkeypatch):
    q = point_roots_at(tmp_path, monkeypatch)
    freeze_clock_and_name(monkeypatch)
    return q


def _code(state_dir):
    return (state_dir / cr.SETUP_CODE_FILE).read_text(encoding="utf-8").splitlines()[0]


# --------------------------------------------------------------- setup code

def test_the_setup_code_works_once_and_only_before_it_expires(tmp_path):
    now = [1000.0]
    code = cr.SetupCode(tmp_path / "s", clock=lambda: now[0])
    f = code.ensure()
    assert f == tmp_path / "s" / cr.SETUP_CODE_FILE and f.is_file()
    text = _code(tmp_path / "s")
    assert not code.use("WRONG-CODE-0000") and f.is_file()
    assert code.use(text.lower())                # typed in lower case still counts
    assert not f.exists() and not code.use(text)  # dead after one use
    with pytest.raises(cr.CredentialsError):
        code.ensure()

    later = cr.SetupCode(tmp_path / "t", clock=lambda: now[0])
    later.ensure()
    old = _code(tmp_path / "t")
    now[0] += cr.SETUP_CODE_TTL_S + 1
    assert not later.use(old)                    # expired: refused and its file removed
    assert not (tmp_path / "t" / cr.SETUP_CODE_FILE).exists()
    later.ensure()                               # showing the screen again makes a new one
    assert _code(tmp_path / "t") != old


def test_nothing_secret_may_live_in_the_code_folder():
    inside = cr.code_root() / "src" / "phone_state"   # never created
    with pytest.raises(cr.CredentialsError, match="inside the code folder"):
        cr.PasswordStore(inside)
    with pytest.raises(cr.CredentialsError, match="inside the code folder"):
        cr.SetupCode(inside)
    assert not inside.exists()


def test_the_password_is_stored_only_as_a_salted_hash(tmp_path):
    store = cr.PasswordStore(tmp_path)
    with pytest.raises(cr.CredentialsError):
        store.save("short")
    store.save("long enough pw")
    text = (tmp_path / cr.PASSWORD_FILE).read_text(encoding="utf-8")
    assert "long enough pw" not in text and json.loads(text)["scheme"] == "pbkdf2_sha256"
    check = store.check_function()
    assert check("long enough pw") and not check("long enough pW")
    (tmp_path / cr.PASSWORD_FILE).write_text("{broken", encoding="utf-8")
    with pytest.raises(cr.CredentialsError, match="cannot be read"):
        store.check_function()


# --------------------------------------------------------------- setup over the web

@pytest.fixture
def setup_web(queue, tmp_path):
    make_bundle(queue)
    state = tmp_path / "phone_state"
    servers = []

    def start():
        session = TriageSession(queue)
        httpd = srv.make_server(session, None, "127.0.0.1", 0, state_dir=state)
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        servers.append((httpd, session))
        port = httpd.server_address[1]

        def req(method, path, body=None, cookie=None, headers=None):
            c = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
            h = {"Content-Type": "application/x-www-form-urlencoded"}
            h.update(headers or {})
            if cookie:
                h["Cookie"] = cookie
            c.request(method, path, body=body, headers=h)
            r = c.getresponse()
            data = r.read()
            c.close()
            return r, data
        return req, httpd

    yield start, state
    for httpd, session in servers:
        httpd.shutdown()
        httpd.server_close()
        session.release()


def _form(**kw):
    from urllib.parse import urlencode
    return urlencode(kw)


def test_the_first_screen_trades_the_code_for_a_password(setup_web):
    start, state = setup_web
    req, _ = start()
    r, body = req("GET", "/")
    assert r.status == 200 and b'name="code"' in body and b"Save + Next" not in body
    code = _code(state)
    for path in ("/api/state", "/frame/60.jpg"):
        assert req("GET", path)[0].status == 401
    r, _ = req("POST", "/login", _form(password="anything"))
    assert r.status == 303 and r.getheader("Location") == "/"    # no login before setup

    r, body = req("POST", "/setup", _form(code=code, password="new password 1",
                                          confirm="new password 2"))
    assert r.status == 401 and b"differ" in body and (state / cr.SETUP_CODE_FILE).is_file()
    r, body = req("POST", "/setup", _form(code="AAAA-BBBB-CCCC", password="new password 1",
                                          confirm="new password 1"))
    assert r.status == 401 and b"Wrong or expired" in body
    assert not (state / cr.PASSWORD_FILE).exists()

    r, _ = req("POST", "/setup", _form(code=code, password="new password 1",
                                       confirm="new password 1"))
    assert r.status == 303 and "HttpOnly" in r.getheader("Set-Cookie")
    cookie = r.getheader("Set-Cookie").split(";")[0]
    assert not (state / cr.SETUP_CODE_FILE).exists()             # the code is dead
    assert "new password 1" not in (state / cr.PASSWORD_FILE).read_text(encoding="utf-8")
    r, body = req("GET", "/", cookie=cookie)
    assert b"Save + Next" in body
    r, _ = req("POST", "/setup", _form(code=code, password="taken over!!",
                                       confirm="taken over!!"))
    assert r.status == 303                                       # no second setup
    r, body = req("GET", "/")
    assert b'name="password"' in body and b'name="code"' not in body

    # A restarted server reads the stored hash: the chosen password logs in.
    req2, _ = start()
    assert b'name="code"' not in req2("GET", "/")[1]
    assert req2("POST", "/login", _form(password="taken over!!"))[0].status == 401
    r, _ = req2("POST", "/login", _form(password="new password 1"))
    assert r.status == 303 and r.getheader("Set-Cookie")


def test_parallel_guesses_cannot_pass_the_limit(monkeypatch):
    """Each attempt is counted before it is checked, under one lock: guesses
    sent at once while the slow hash runs stop at MAX_FAILURES."""
    checked = []
    gate = srv.Gate("right password")
    slow = threading.Event()

    def check(given):
        checked.append(given)
        slow.wait(0.2)                      # hold every check open together
        return given == "right password"
    gate._check = check
    threads = [threading.Thread(target=gate.login, args=("guess%d" % i, "1.2.3.4"))
               for i in range(5 * srv.MAX_FAILURES)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(checked) == srv.MAX_FAILURES
    assert gate.login("right password", "1.2.3.4") is None   # braked for the window


def test_wrong_setup_codes_lock_the_address_out(setup_web):
    start, state = setup_web
    req, _ = start()
    req("GET", "/")
    code = _code(state)
    for _ in range(srv.MAX_FAILURES):
        req("POST", "/setup", _form(code="AAAA-BBBB-CCCC", password="new password 1",
                                    confirm="new password 1"))
    r, body = req("POST", "/setup", _form(code=code, password="new password 1",
                                          confirm="new password 1"))
    assert r.status == 401 and b"Too many" in body and not (state / cr.PASSWORD_FILE).exists()


def test_the_server_never_prints_the_code(queue, tmp_path, monkeypatch, capsys):
    state = tmp_path / "phone_state"

    def stop_at_once(self, *a, **k):
        raise KeyboardInterrupt
    monkeypatch.setattr(srv.ThreadingHTTPServer, "serve_forever", stop_at_once)
    monkeypatch.delenv(srv.PASSWORD_ENV, raising=False)
    monkeypatch.delenv(srv.PASSWORD_FILE_ENV, raising=False)
    assert srv.main(["--pending-dir", str(queue), "--port", "0",
                     "--state-dir", str(state)]) == 0
    out = capsys.readouterr().out
    code = _code(state)
    assert str(state / cr.SETUP_CODE_FILE) in out and code not in out


def test_the_server_closes_after_a_quiet_half_hour():
    class FakeServer:
        RequestHandlerClass = types.SimpleNamespace(last_request=0.0)
        closed = threading.Event()

        def shutdown(self):
            self.closed.set()

    session = types.SimpleNamespace(release_if_idle=lambda: None)
    s = FakeServer()
    now = [100.0]
    stop = threading.Event()
    t = threading.Thread(target=srv._idle_watch, daemon=True,
                         args=(session, stop, s, 1800, 0.01, lambda: now[0]))
    t.start()
    assert not s.closed.wait(0.1)
    now[0] = 1901.0
    assert s.closed.wait(5) and stop.is_set()


# --------------------------------------------------------------- the launcher

def test_the_server_command_goes_through_the_core_limit_wrapper(tmp_path):
    w = tmp_path / "limit.cmd"
    w.write_text("@echo off\n", encoding="ascii")
    assert la.find_wrapper(environ={}, setting=lambda k, d=None: None) is None
    assert la.find_wrapper(environ={la.WRAPPER_ENV: str(w)}, setting=lambda k, d=None: None) == w
    assert la.find_wrapper(environ={}, setting=lambda k, d=None: str(w)) == w
    with pytest.raises(la.LaunchError, match="does not exist"):
        la.find_wrapper(str(tmp_path / "missing.cmd"), environ={})
    plain = la.server_command("py.exe", 8765, None, ["--group", "x"], None)
    assert plain == ["py.exe", "-m", "mousereach.review.phone_triage", "--port", "8765",
                     "--group", "x"]
    assert la.server_command("py.exe", 8765, "S", [], w) == [
        str(w), "--run", "--", "py.exe", "-m", "mousereach.review.phone_triage",
        "--port", "8765", "--state-dir", "S"]


class Recorder:
    def __init__(self):
        self.calls = []

    def __call__(self, cmd, **kw):
        self.calls.append((cmd, kw))
        return types.SimpleNamespace(poll=lambda: None, returncode=None)


def test_the_launcher_starts_the_server_at_idle_priority_then_opens_edge(tmp_path, monkeypatch):
    monkeypatch.setattr(la, "find_wrapper", lambda explicit=None: None)
    monkeypatch.setattr(la, "find_edge", lambda: "msedge.exe")
    pop = Recorder()
    answers = iter([la.NONE, la.NONE, la.OURS])   # nothing there; starting; up
    msg = la.launch(8765, str(tmp_path / "s"), ["--group", "g"], popen=pop,
                    probe_fn=lambda port: next(answers), sleep=lambda s: None)
    assert "Started" in msg and "Edge" in msg
    (server_cmd, server_kw), (edge_cmd, _) = pop.calls
    assert server_cmd[1:] == ["-m", "mousereach.review.phone_triage", "--port", "8765",
                              "--state-dir", str(tmp_path / "s"), "--group", "g"]
    assert "--host" not in server_cmd
    if la.os.name == "nt":
        assert server_kw["creationflags"] & la.IDLE_PRIORITY_CLASS
        assert server_kw["creationflags"] & la.CREATE_NO_WINDOW
    assert (tmp_path / "s" / "server.log").is_file()
    assert edge_cmd[0] == "msedge.exe"
    assert "--app=http://127.0.0.1:8765/" in edge_cmd and "--start-fullscreen" in edge_cmd
    assert "--user-data-dir=" + str(tmp_path / "s" / "edge-profile") in edge_cmd


def test_the_launcher_reuses_a_running_server(tmp_path, monkeypatch):
    monkeypatch.setattr(la, "find_edge", lambda: "msedge.exe")
    pop = Recorder()
    msg = la.launch(8765, str(tmp_path / "s"), [], popen=pop, probe_fn=lambda port: la.OURS)
    assert "already running" in msg
    assert len(pop.calls) == 1 and pop.calls[0][0][0] == "msedge.exe"


def test_the_launcher_opens_nothing_when_the_port_is_someone_elses(tmp_path, monkeypatch):
    monkeypatch.setattr(la, "find_edge", lambda: "msedge.exe")
    pop = Recorder()
    with pytest.raises(la.LaunchError, match="held by another"):
        la.launch(8765, str(tmp_path / "s"), [], popen=pop, probe_fn=lambda port: la.OTHER)
    assert pop.calls == []


def test_the_launcher_reports_a_server_that_stops_at_start(tmp_path, monkeypatch):
    monkeypatch.setattr(la, "find_wrapper", lambda explicit=None: None)
    dead = lambda cmd, **kw: types.SimpleNamespace(poll=lambda: 1, returncode=1)
    with pytest.raises(la.LaunchError, match="server.log"):
        la.launch(8765, str(tmp_path / "s"), [], popen=dead, probe_fn=lambda port: la.NONE,
                  sleep=lambda s: None, open_browser=False)


def test_the_launcher_keeps_the_server_on_this_machine(capsys):
    assert la.main(["--host", "0.0.0.0"]) == 2
    assert la.main(["--host=0.0.0.0"]) == 2


def test_the_ping_tells_this_accounts_server_from_anything_else(queue, tmp_path):
    make_bundle(queue)
    mine, theirs = tmp_path / "mine", tmp_path / "theirs"
    session = TriageSession(queue)
    httpd = srv.make_server(session, "correct horse", "127.0.0.1", 0, state_dir=mine)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    port = httpd.server_address[1]
    try:
        assert la.probe(port, mine) == la.OURS
        # another account (another token) sees a server that is not its own
        assert la.probe(port, theirs) == la.OTHER
        assert cr.instance_token(mine) != cr.instance_token(theirs)
    finally:
        httpd.shutdown()
        httpd.server_close()
        session.release()
    assert la.probe(port, mine, timeout=0.5) == la.NONE


def test_the_shortcut_is_written_only_by_its_install_step(tmp_path):
    script = la.shortcut_script(tmp_path / "Desk top" / "Phone Triage.lnk", r"C:\py\pythonw.exe",
                                "-m mousereach.review.phone_triage.launcher", r"C:\Users\x'y")
    assert "'" + str(tmp_path / "Desk top" / "Phone Triage.lnk") + "'" in script
    assert r"'C:\Users\x''y'" in script                     # quotes doubled for PowerShell
    assert "mousereach.review.phone_triage.launcher" in script
    import inspect
    src = inspect.getsource(la)
    # its definition and the --install-shortcut branch: launching never writes one
    assert src.count("install_shortcut(") == 2
    assert "install_shortcut" not in inspect.getsource(la.launch)


# --------------------------------------------------------------- the page

def test_the_page_has_zoom_buttons_and_follows_the_window_size():
    p = page.PHONE_PAGE
    for needle in ('id="zin"', 'id="zout"', 'id="zreset"', 'addEventListener("resize"',
                   "orientationchange", 'closest("#zoombtns")', '"wheel"'):
        assert needle in p
    s = page.SETUP_PAGE
    assert 'action="/setup"' in s and 'name="code"' in s and 'name="confirm"' in s
