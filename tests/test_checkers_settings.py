"""The checkers' settings are read strictly, the command is declared, the prompt texts ship with the package and their hash follows them."""
import re
from pathlib import Path

import pytest

from mousereach.checkers import cli, conversation, cost, pictures, prompts
from mousereach.checkers import settings as settings_mod
from mousereach.checkers.providers.base import Usage
from mousereach.checkers.settings import SettingsError, from_section
from checkers_support import KEY_ENV, PRICES, make_batch, make_settings, tiny_png

ROOT = Path(__file__).resolve().parent.parent


def base(**over):
    sec = dict(work_dir="W", control_sources=["C"], alarm_file="A", cap_run_money=5.0, cap_day_money=10.0)
    sec.update(over)
    return sec


def test_defaults_are_off_and_anthropic_only():
    s = from_section(base())
    assert s.enabled is False and s.provider == "anthropic" and s.allowed_providers == ["anthropic"]
    assert s.model == "claude-sonnet-5-6" and s.escalation_model == "claude-opus-5-6" and s.api_key_env == "ANTHROPIC_API_KEY"
    assert (s.batch_cases, s.batch_controls, s.max_batches_per_run, s.max_turns, s.max_looks_per_item, s.max_tiles_per_look) == (8, 8, 5, 40, 6, 16)
    assert (s.cap_run_tokens, s.cap_day_tokens, s.qualify_batches, s.qualify_threshold, s.max_age_days, s.drift_window) == (4000000, 8000000, 5, 0.95, 90, 5)
    assert s.prices == {} and "no price for model" in settings_mod.refusal(from_section(base(enabled=True)))


@pytest.mark.parametrize("sec, words", [
    (None, "no \"checkers\" section"),
    ({k: v for k, v in base().items() if k != "cap_day_money"}, "lacks required key(s): cap_day_money"),
    (base(api_key="sk-live"), "key(s) this version does not know: api_key"),
    (base(enabled="yes"), "checkers.enabled must be true or false"),
    (base(cap_run_tokens="many"), "checkers.cap_run_tokens must be a whole number"),
    (base(qualify_batches=3), "5 or more"),
    (base(batch_controls=0), "checkers.batch_controls"),
    (base(prices={"m": {"input": 1}}), "checkers.prices[m]"),
    (base(allowed_providers="anthropic"), "must be a list"),
])
def test_a_bad_section_stops_the_run(sec, words):
    with pytest.raises(SettingsError) as e:
        from_section(sec)
    assert words in str(e.value)


def test_a_damaged_lab_file_is_an_error_not_no_setting(monkeypatch):
    import mousereach.config as config
    from mousereach.settings_file import DamagedSettingsFile

    def broken(key, default=None, strict=False):
        assert key == "checkers" and strict is True
        raise DamagedSettingsFile("cannot be read")

    monkeypatch.setattr(config, "lab_setting", broken)
    with pytest.raises(SettingsError) as e:
        settings_mod.load_settings()
    assert "could not be read" in str(e.value)
    lines = []
    monkeypatch.setattr(cli, "_say", lines.append)
    assert cli.main(["report"]) == 2 and lines[0].startswith("NOT RUN: ")


def test_the_command_is_declared_and_its_help_lists_every_action(capsys):
    toml = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert re.search(r'^mousereach-checkers\s*=\s*"mousereach\.checkers\.cli:main"', toml, re.M)
    assert '"mousereach.checkers.prompts" = ["*.txt"]' in toml
    with pytest.raises(SystemExit):
        cli.main(["--help"])
    out = capsys.readouterr().out
    for word in ("plan", "estimate", "run", "qualify", "report"):
        assert word in out
    with pytest.raises(SystemExit):
        cli.main(["run", "--help"])
    assert "--dry-run" in capsys.readouterr().out


def test_report_and_estimate_print_plain_ascii(tmp_path, monkeypatch, capsys):
    s = make_settings(tmp_path)
    monkeypatch.setattr(settings_mod, "load_settings", lambda: s)
    assert cli.main(["estimate", "--batches", "5"]) == 0 and cli.main(["report"]) == 0 and cli.main(["plan"]) == 0
    out = capsys.readouterr().out
    assert "estimate for 5 batch(es): about 3" in out and "the gate's 215,000 tokens per checker" in out
    assert "CHECKERS REPORT" in out and "NOT VALID" in out and "open segments in the queue: 0" in out
    out.encode("ascii")


def test_the_price_table_prices_every_kind_of_token():
    u = Usage(input=1_000_000, output=100_000, cache_read=2_000_000, cache_write=400_000)
    assert cost.money(u, PRICES) == pytest.approx(2.0 + 1.0 + 0.4 + 1.0)
    assert u.new_tokens == 1_500_000


def test_the_prompt_texts_ship_with_the_package_and_the_hash_follows_every_part(tmp_path, monkeypatch):
    rules = prompts.text("rules.txt")
    assert rules.startswith("HOW TO JUDGE ONE ITEM") and "QUESTION 2 - causal reach" in rules and "\r" not in rules
    assert "submit_answers" in prompts.text("brief.txt") and "in_dispute" in prompts.text("escalation_brief.txt")
    for name in prompts.TEXTS:
        prompts.text(name).encode("ascii")
    s = make_settings(tmp_path)
    h = prompts.prompt_hash(s)
    assert len(h) == 64 and h == prompts.prompt_hash(make_settings(tmp_path, cap_run_money=1.0))       # a cap is not part of what a checker sees
    for change in (dict(image_quality=80), dict(max_tiles_per_look=8), dict(max_turns=10), dict(effort="high")):
        assert prompts.prompt_hash(make_settings(tmp_path, **change)) != h
    monkeypatch.setattr(pictures, "LAYOUT_VERSION", "other")
    assert prompts.prompt_hash(s) != h
    monkeypatch.undo()
    monkeypatch.setattr(prompts, "text", lambda name: "changed" if name == "brief.txt" else "same")
    h2 = prompts.prompt_hash(s)
    monkeypatch.setattr(prompts, "text", lambda name: "same")
    assert prompts.prompt_hash(s) != h2


def test_the_first_message_lists_items_without_names_and_marks_the_cache_once(tmp_path):
    s = make_settings(tmp_path)
    b = make_batch(s.work, "b00006")
    import json
    batch = json.loads((b / "batch.json").read_text(encoding="utf-8"))
    m = conversation.first_message(batch, b / "pictures", s)
    texts = [x["text"] for x in m["content"] if x["type"] == "text"]
    assert texts[0].startswith("ITEM LIST (16 items)") and "C01 | segment " in texts[0] and "R1=" in texts[0]
    assert sum(1 for x in m["content"] if x["type"] == "image") == 32 and [x.get("cache", False) for x in m["content"]].count(True) == 1
    assert m["content"][-1].get("cache") is True and "video" not in texts[0]


def test_a_tall_picture_is_cut_between_rows_never_through_a_frame():
    import cv2
    import numpy as np
    rows = []
    for k in range(5):
        rows += [np.full((30, 600, 3), 210, np.uint8), np.full((470, 600, 3), 40 + 30 * k, np.uint8)]
    png = cv2.imencode(".png", np.vstack(rows))[1].tobytes()
    parts = pictures.payload_parts(png, max_edge=1200, quality=90)
    heights = [cv2.imdecode(np.frombuffer(d, np.uint8), 1).shape[0] for _, d in parts]
    assert heights == [1000, 1000, 500] and all(mt == "image/jpeg" for mt, _ in parts)
    assert pictures.payload_parts(png, 1200, 90) == parts          # the same picture gives the same bytes
    assert len(pictures.payload_parts(tiny_png("x"), 2000, 90)) == 1


def test_a_look_is_held_to_the_segment_and_to_what_one_picture_can_show():
    fr, fa, fb, step = pictures.look_frames(1000, 3000, "900-1100", 0, "sa", 1, 16)
    assert (fa, fb) == (900, 1100) and len(fr) <= 16 and step == 13
    assert pictures.look_frames(1000, 3000, "0-99999", 0, "tray", 1, 16)[1:3] == (880, 3120)
    for bad, words in ((("1-2", 0, "sa", 1), "outside this item"), (("abc", 0, "sa", 1), "frames must be like"),
                       (("1000-1100", 1, "sa", 3), "at most 6"), (("1000", 0, "moon", 1), "view must be")):
        with pytest.raises(pictures.LookRefused) as e:
            pictures.look_frames(1000, 3000, bad[0], bad[1], bad[2], bad[3], 16)
        assert words in str(e.value)
