"""Start one script of the frozen chain with some of the files it reads by fixed paths replaced by copies -- without changing a byte of the chain.

    <the chain's python> chain_launch.py <script> [arguments...]

WHY. The chain keeps lists of videos it knows from its own earlier work (filed copies, a listing of the filed tree) and reads a listed video from the
place the list gives, not from the folder it is handed. The pipeline step must decide on the video's OWN files. So, for a video a list names, the
runner (runner.py) writes a copy of that list without the video and starts each stage through this launcher, which serves the copy wherever the
script opens the original. The script itself, its rules and its numbers are untouched; for a video no list names the launcher is not used at all.

The environment variable ADDED_STEPS_OVERLAY names a JSON file ``{"replace": {"<original path>": "<copy>"}}``. Reads through ``open`` (so also
``json.load(open(...))`` and line reads) and through ``pandas.read_csv`` / ``read_parquet`` / ``read_json`` are redirected; nothing else is.

This file runs under the CHAIN's interpreter, in isolated mode: it imports nothing from this package. A process the script starts itself does not
pass through here (the chain's own sub-steps read the picture stores of the run, not the lists).

ASCII-only text.
"""
import builtins
import io
import json
import os
import runpy
import sys


def _norm(p):
    try:
        return os.path.normcase(os.path.abspath(os.fspath(p)))
    except TypeError:
        return None


def install(replace):
    table = {_norm(k): v for k, v in replace.items()}
    real_open = builtins.open

    def swap(p):
        return table.get(_norm(p), p) if isinstance(p, (str, bytes, os.PathLike)) else p

    class Opened:
        """WHY a callable object and not a function: pathlib (Python 3.10) keeps ``io.open`` as an attribute of its accessor class, and it
        does so when pandas first imports it -- which happens below, after io.open is replaced. A plain function there is bound to the
        accessor, so every Path.read_text / Path.open of the script then fails with "open() argument 'mode' must be str, not
        WindowsPath". An instance with __call__ is never bound."""

        def __call__(self, file, *a, **k):
            return real_open(swap(file), *a, **k)
    opened = Opened()
    builtins.open = opened
    io.open = opened
    try:
        import pandas
    except Exception:
        return
    for name in ("read_csv", "read_parquet", "read_json"):
        real = getattr(pandas, name, None)
        if real is None:
            continue

        def reader(path, *a, _real=real, **k):
            return _real(swap(path), *a, **k)
        setattr(pandas, name, reader)


def main():
    if len(sys.argv) < 2:
        raise SystemExit("usage: chain_launch.py <script> [arguments...]")
    spec = os.environ.get("ADDED_STEPS_OVERLAY")
    if spec:
        with open(spec, encoding="utf-8") as f:
            install(json.load(f).get("replace") or {})
    script = sys.argv[1]
    sys.argv = sys.argv[1:]
    runpy.run_path(script, run_name="__main__")


if __name__ == "__main__":
    main()
