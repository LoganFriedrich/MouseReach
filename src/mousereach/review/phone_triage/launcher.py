"""Phone Triage launcher: start the page's server if it is not running, and
open it in Edge as a full-screen app window.

    python -m mousereach.review.phone_triage.launcher [server options]

The route it is made for: the reviewer reaches the server machine from a
phone with Remote Desktop and uses the page in a browser on that machine, so
the server only ever listens on 127.0.0.1 (no network port, no firewall
change).

- Already running? It asks http://127.0.0.1:<port>/ping with a random
  challenge; only a server that answers it with this account's token (kept
  in the settings folder) counts as its own. Nothing on the port: it starts
  one. Something else on the port (another program, another account's
  server): it says so and opens nothing.
- Start: the server runs detached under the account that ran the launcher,
  at Idle priority, with its output in <settings folder>/server.log. When a
  core-limit wrapper is configured (--wrapper, the variable WRAPPER_ENV, or
  the lab setting WRAPPER_SETTING: a command taking ``--run -- <command>``)
  the server is started through it; otherwise the launcher itself asks
  Windows for Idle priority.
- Browser: Edge with --app (no address bar) and --start-fullscreen, so the
  window takes the whole screen of the session, whatever its resolution (the
  phone's when Remote Desktop connects from the phone). A separate Edge
  profile in the settings folder keeps the page's cookie there and makes the
  full-screen request take effect even while another Edge is open.
- ``--install-shortcut`` puts a "Phone Triage" shortcut that runs this
  launcher on the desktop of the account that runs it. It is an install
  step: nothing else creates the shortcut.

Unknown options (``--pending-dir``, ``--group``, ...) go to the server.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import List, Optional

import secrets


from .credentials import CredentialsError, instance_token, proof, state_dir_checked
from .server import DEFAULT_PORT, PING_APP

WRAPPER_ENV = "MOUSEREACH_CORE_LIMIT_WRAPPER"
WRAPPER_SETTING = "core_limit_wrapper"
SHORTCUT_NAME = "Phone Triage"
START_WAIT_S = 90

IDLE_PRIORITY_CLASS = 0x00000040
CREATE_NEW_PROCESS_GROUP = 0x00000200
CREATE_NO_WINDOW = 0x08000000

EDGE_PLACES = (
    r"%ProgramFiles(x86)%\Microsoft\Edge\Application\msedge.exe",
    r"%ProgramFiles%\Microsoft\Edge\Application\msedge.exe",
    r"%LocalAppData%\Microsoft\Edge\Application\msedge.exe",
)


class LaunchError(Exception):
    """The server or the browser could not be started; the message says why."""


def page_url(port: int) -> str:
    return "http://127.0.0.1:%d/" % port


OURS, OTHER, NONE = "ours", "other", "none"


def probe(port: int, state_dir=None, timeout: float = 1.5) -> str:
    """OURS: this account's own triage server answers on 127.0.0.1:<port>
    (it proved knowing the account's token); NONE: nothing listens there;
    OTHER: something else holds the port."""
    import socket
    try:    # Windows answers a closed local port only after about 2 s
        socket.create_connection(("127.0.0.1", port), timeout=max(timeout, 5.0)).close()
    except OSError:
        return NONE
    challenge = secrets.token_hex(16)
    try:
        with urllib.request.urlopen("%sping?challenge=%s" % (page_url(port), challenge),
                                    timeout=max(timeout, 3.0)) as r:
            got = json.loads(r.read().decode("utf-8"))
    except Exception:
        return OTHER
    import hmac
    want = proof(instance_token(state_dir), challenge)
    if got.get("app") == PING_APP and hmac.compare_digest(str(got.get("proof", "")), want):
        return OURS
    return OTHER


def is_running(port: int, state_dir=None, timeout: float = 1.5) -> bool:
    """True when this account's own server answers on 127.0.0.1:<port>."""
    return probe(port, state_dir, timeout) == OURS


def find_wrapper(explicit: Optional[str] = None, environ=None, setting=None) -> Optional[Path]:
    """The core-limit wrapper: --wrapper, else the variable, else the lab
    setting. None when none is configured; an error when one is named but
    missing (a silent fallback would run the server on every core)."""
    environ = os.environ if environ is None else environ
    if setting is None:
        from mousereach.config import lab_setting as setting
    name = explicit or environ.get(WRAPPER_ENV) or setting(WRAPPER_SETTING, None)
    if not name:
        return None
    p = Path(os.path.expandvars(str(name)))
    if not p.is_file():
        raise LaunchError("The core-limit wrapper %s does not exist." % p)
    return p


def console_python(python: Optional[str] = None) -> str:
    """python.exe beside pythonw.exe, so the server's output reaches its log."""
    p = Path(python or sys.executable)
    if p.name.lower() == "pythonw.exe" and (p.parent / "python.exe").is_file():
        return str(p.parent / "python.exe")
    return str(p)


def server_command(python: str, port: int, state_dir: Optional[str],
                   server_args: List[str], wrapper: Optional[Path]) -> List[str]:
    inner = [python, "-m", "mousereach.review.phone_triage", "--port", str(port)]
    if state_dir:
        inner += ["--state-dir", str(state_dir)]
    inner += list(server_args)
    if wrapper is not None:
        return [str(wrapper), "--run", "--"] + inner
    return inner


def start_server(cmd: List[str], log_path: Path, popen=subprocess.Popen):
    """Start the server detached at Idle priority; output to ``log_path``."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    flags = 0
    if os.name == "nt":
        flags = IDLE_PRIORITY_CLASS | CREATE_NEW_PROCESS_GROUP | CREATE_NO_WINDOW
    log = open(log_path, "ab")
    try:
        log.write(("\n--- start %s: %s\n" % (time.strftime("%Y-%m-%d %H:%M:%S"),
                                            " ".join(cmd))).encode("ascii", "replace"))
        log.flush()
        return popen(cmd, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                     creationflags=flags, close_fds=True)
    finally:
        log.close()


def wait_until_running(port: int, proc, wait_s: float = START_WAIT_S,
                       probe_fn=None, sleep=time.sleep) -> None:
    probe_fn = probe_fn or (lambda p: probe(p))
    waited = 0.0
    while waited < wait_s:
        if probe_fn(port) == OURS:
            return
        if proc is not None and proc.poll() is not None:
            raise LaunchError("The triage server stopped at start (exit code %s)."
                              % proc.returncode)
        sleep(0.5)
        waited += 0.5
    raise LaunchError("The triage server did not answer within %d s." % wait_s)


def find_edge(environ=None) -> Optional[str]:
    environ = os.environ if environ is None else environ
    for place in EDGE_PLACES:
        p = place
        for var in ("ProgramFiles(x86)", "ProgramFiles", "LocalAppData"):
            p = p.replace("%" + var + "%", environ.get(var, "") or "\0")
        if "\0" not in p and Path(p).is_file():
            return p
    return shutil.which("msedge")


def edge_command(edge: str, url: str, profile_dir: Path) -> List[str]:
    return [edge, "--app=" + url, "--start-fullscreen", "--new-window",
            "--user-data-dir=" + str(profile_dir), "--no-first-run",
            "--no-default-browser-check"]


def shortcut_script(link: Path, target: str, arguments: str, workdir: str) -> str:
    """PowerShell that writes the desktop shortcut (run only by --install-shortcut)."""
    def q(s):
        return "'" + str(s).replace("'", "''") + "'"
    return ("$s = (New-Object -ComObject WScript.Shell).CreateShortcut(%s); "
            "$s.TargetPath = %s; $s.Arguments = %s; $s.WorkingDirectory = %s; "
            "$s.Description = 'Open the phone triage page'; $s.Save()"
            % (q(link), q(target), q(arguments), q(workdir)))


def install_shortcut(extra_args: List[str], run=subprocess.run) -> Path:
    import ctypes.wintypes
    buf = ctypes.create_unicode_buffer(ctypes.wintypes.MAX_PATH)
    ctypes.windll.shell32.SHGetFolderPathW(None, 0x0010, None, 0, buf)   # the user's Desktop
    desktop = Path(buf.value or (Path.home() / "Desktop"))
    py = Path(sys.executable)
    pyw = py.parent / "pythonw.exe"
    target = str(pyw if pyw.is_file() else py)
    args = subprocess.list2cmdline(["-m", "mousereach.review.phone_triage.launcher"]
                                   + list(extra_args))
    link = desktop / (SHORTCUT_NAME + ".lnk")
    run(["powershell.exe", "-NoProfile", "-NonInteractive", "-Command",
         shortcut_script(link, target, args, str(Path.home()))], check=True)
    return link


def _tell(text: str) -> None:
    """Print, and show a message box when started without a console (pythonw)."""
    if sys.stdout is not None:
        print(text, flush=True)
    elif os.name == "nt":
        import ctypes
        ctypes.windll.user32.MessageBoxW(None, text, SHORTCUT_NAME, 0x40)


def launch(port: int, state_dir: Optional[str], server_args: List[str],
           wrapper: Optional[str] = None, open_browser: bool = True,
           popen=subprocess.Popen, probe_fn=None, sleep=time.sleep) -> str:
    """Start the server if needed, open the page; returns what was done."""
    settings = state_dir_checked(state_dir)
    probe_fn = probe_fn or (lambda p: probe(p, state_dir))
    done = []
    found = probe_fn(port)
    if found == OTHER:
        raise LaunchError("Port %d on this machine is held by another program or by "
                          "another account's triage server; the page was not opened. "
                          "Close that program, or start with --port." % port)
    if found == OURS:
        done.append("The triage server was already running.")
    else:
        cmd = server_command(console_python(), port, state_dir, server_args,
                             find_wrapper(wrapper))
        proc = start_server(cmd, settings / "server.log", popen=popen)
        try:
            wait_until_running(port, proc, probe_fn=probe_fn, sleep=sleep)
        except LaunchError as e:
            raise LaunchError("%s See %s." % (e, settings / "server.log"))
        done.append("Started the triage server.")
    if open_browser:
        edge = find_edge()
        if not edge:
            raise LaunchError("Microsoft Edge was not found; open %s in a browser."
                              % page_url(port))
        popen(edge_command(edge, page_url(port), settings / "edge-profile"),
              stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
              stderr=subprocess.DEVNULL, close_fds=True)
        done.append("Opened %s in Edge." % page_url(port))
    return " ".join(done)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m mousereach.review.phone_triage.launcher",
        description="Start the phone triage server on this machine (127.0.0.1) "
                    "if it is not running, and open it full screen in Edge. "
                    "Other options are passed to the server.")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--state-dir", default=None,
                        help="Settings folder (default ~/.mousereach/phone_triage).")
    parser.add_argument("--wrapper", default=None,
                        help="Core-limit wrapper command (default: the %s variable, "
                             "else the lab setting %s)." % (WRAPPER_ENV, WRAPPER_SETTING))
    parser.add_argument("--no-browser", action="store_true",
                        help="Only make sure the server runs.")
    parser.add_argument("--install-shortcut", action="store_true",
                        help="Install step: put a '%s' shortcut that runs this "
                             "launcher on this account's desktop, then stop." % SHORTCUT_NAME)
    args, server_args = parser.parse_known_args(argv)
    if any(a == "--host" or a.startswith("--host=") for a in server_args):
        _tell("The launcher keeps the server on 127.0.0.1; --host is not passed on.")
        return 2
    try:
        if args.install_shortcut:
            extra = []
            if args.port != DEFAULT_PORT:
                extra += ["--port", str(args.port)]
            if args.state_dir:
                extra += ["--state-dir", args.state_dir]
            if args.wrapper:
                extra += ["--wrapper", args.wrapper]
            _tell("Shortcut written: %s" % install_shortcut(extra + server_args))
            return 0
        _tell(launch(args.port, args.state_dir, server_args, args.wrapper,
                     open_browser=not args.no_browser))
        return 0
    except (LaunchError, CredentialsError, OSError, subprocess.CalledProcessError) as e:
        _tell("Phone Triage could not start: %s" % e)
        return 1


if __name__ == "__main__":
    sys.exit(main())
