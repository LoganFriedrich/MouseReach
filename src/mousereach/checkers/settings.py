"""The ``checkers`` section of the lab settings, read strictly.

Everything that names a place, a provider, a model, a price or a limit of the blind AI checkers is in this one section of the shared lab
settings file (or of the person's own config.json, which wins whole: mousereach.config.lab_setting). Nothing in the package names a lab's
folder. A damaged settings file, an unknown key or a value of the wrong kind stops the run (SettingsError): a limit that guards money and a list
that guards where pictures are sent must never read as "not set".

The API key is NOT a setting. The section names the environment variable that holds it (``api_key_env``); read_key reads that variable and
nothing else, and the value never goes into a file, a log, a transcript or an error text.

ASCII-only text.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any, Dict, List, Optional

SECTION = "checkers"

# The Claude model ids come from the Claude API reference (claude-api skill, model table cached 2026-12-10): the gate was measured on a Sonnet,
# the second stage uses the stronger model.
DEFAULT_MODEL = "claude-sonnet-5-6"
DEFAULT_ESCALATION_MODEL = "claude-opus-5-6"


class SettingsError(Exception):
    """The checkers' settings cannot be used; the words say which key and why."""


@dataclass
class Settings:
    # --- switches and provider
    enabled: bool = False
    provider: str = "anthropic"
    allowed_providers: List[str] = field(default_factory=lambda: ["anthropic"])
    model: str = DEFAULT_MODEL
    escalation_model: str = DEFAULT_ESCALATION_MODEL
    api_key_env: str = "ANTHROPIC_API_KEY"
    base_url: Optional[str] = None
    effort: Optional[str] = None                 # provider's own default when None
    cache_ttl: str = "5m"                        # "5m" or "1h" (Anthropic prompt cache)
    request_timeout_s: int = 600
    max_output_tokens: int = 16000
    # --- places (no default: a lab names its own)
    work_dir: Optional[str] = None
    control_sources: List[str] = field(default_factory=list)
    alarm_file: Optional[str] = None
    queue_dir: Optional[str] = None              # None: the tool's own triage queue (config.Paths.TRIAGE_REVIEW)
    pose_file_contains: List[str] = field(default_factory=list)   # words a video's pose file name must hold when it has several
    # --- batches
    batch_cases: int = 8
    batch_controls: int = 8
    max_batches_per_run: int = 5
    max_turns: int = 40
    max_looks_per_item: int = 6
    max_tiles_per_look: int = 16
    max_failed_tries: int = 2
    # --- pictures as sent (part of the prompt hash)
    image_max_edge: int = 2000
    image_quality: int = 90
    max_request_mb: float = 26.0
    # --- cost
    cap_run_tokens: int = 4_000_000
    cap_day_tokens: int = 8_000_000
    cap_run_money: Optional[float] = None
    cap_day_money: Optional[float] = None
    prices: Dict[str, Dict[str, float]] = field(default_factory=dict)
    # --- qualification
    qualify_batches: int = 5
    qualify_threshold: float = 0.95
    max_age_days: int = 90
    drift_window: int = 5

    # ---- derived
    @property
    def work(self) -> Path:
        return Path(self.work_dir)

    def models(self) -> List[str]:
        return [self.model] if self.escalation_model == self.model else [self.model, self.escalation_model]


REQUIRED = ("work_dir", "control_sources", "alarm_file", "cap_run_money", "cap_day_money")
PRICE_KEYS = ("input", "output", "cache_read", "cache_write")
_KINDS = {"bool": bool, "int": int, "float": (int, float), "str": str}


def _kind_of(f) -> str:
    t = str(f.type)
    for k in ("bool", "int", "float", "str"):
        if t == k or t == "Optional[%s]" % k:
            return k
    return "list" if t.startswith("List") else "dict"


def from_section(section: Any) -> Settings:
    """A Settings from the section as the file holds it. Raises SettingsError on an unknown key, a wrong kind, a missing required key."""
    if section is None:
        raise SettingsError("the settings have no \"%s\" section: the checkers are not set up (docs/CHECKERS.md gives the block)" % SECTION)
    if not isinstance(section, dict):
        raise SettingsError("the \"%s\" section of the settings is not a record" % SECTION)
    known = {f.name: f for f in fields(Settings)}
    unknown = sorted(k for k in section if k not in known and not str(k).startswith("_"))
    if unknown:
        raise SettingsError("the \"%s\" section has key(s) this version does not know: %s" % (SECTION, ", ".join(unknown)))
    s = Settings()
    for name, f in known.items():
        if name not in section or section[name] is None:
            continue
        v, kind = section[name], _kind_of(f)
        if kind in _KINDS:
            if isinstance(v, bool) != (kind == "bool") or not isinstance(v, _KINDS[kind]):
                raise SettingsError("checkers.%s must be %s, not %r" % (name, {"bool": "true or false", "int": "a whole number", "float": "a number",
                                                                               "str": "text"}[kind], v))
        elif kind == "list":
            if not isinstance(v, list) or not all(isinstance(x, str) and x for x in v):
                raise SettingsError("checkers.%s must be a list of text values" % name)
        elif not isinstance(v, dict):
            raise SettingsError("checkers.%s must be a record" % name)
        setattr(s, name, v)
    missing = [k for k in REQUIRED if getattr(s, k) in (None, [], "")]
    if missing:
        raise SettingsError("the \"%s\" section lacks required key(s): %s" % (SECTION, ", ".join(missing)))
    for name in ("batch_cases", "batch_controls", "max_batches_per_run", "max_turns", "max_looks_per_item", "max_tiles_per_look",
                 "max_failed_tries", "cap_run_tokens", "cap_day_tokens", "qualify_batches", "max_age_days", "drift_window", "image_max_edge"):
        if getattr(s, name) < 1:
            raise SettingsError("checkers.%s must be 1 or more" % name)
    if s.batch_controls < 2:
        raise SettingsError("checkers.batch_controls must be 2 or more: every batch carries controls")
    if s.qualify_batches < 5:
        raise SettingsError("checkers.qualify_batches must be 5 or more (the gate's size)")
    if not 0.5 <= s.qualify_threshold <= 1.0:
        raise SettingsError("checkers.qualify_threshold must lie between 0.5 and 1")
    if s.cap_run_money <= 0 or s.cap_day_money <= 0:
        raise SettingsError("checkers.cap_run_money and cap_day_money must be above 0")
    if s.cache_ttl not in ("5m", "1h"):
        raise SettingsError("checkers.cache_ttl must be \"5m\" or \"1h\"")
    for model, p in s.prices.items():
        if not isinstance(p, dict) or any(not isinstance(p.get(k), (int, float)) or isinstance(p.get(k), bool) or p.get(k) < 0 for k in PRICE_KEYS):
            raise SettingsError("checkers.prices[%s] must give input, output, cache_read and cache_write (money per million tokens)" % model)
    return s


def load_settings() -> Settings:
    """The lab's (or the person's own) ``checkers`` section, read strictly: a settings file that is there but cannot be read stops the run."""
    from mousereach.config import lab_setting
    from mousereach.settings_file import ConfigurationError
    try:
        section = lab_setting(SECTION, None, strict=True)
    except ConfigurationError as e:
        raise SettingsError("the settings could not be read, so the checkers do not run: %s" % e)
    return from_section(section)


def queue_dir(s: Settings) -> Path:
    if s.queue_dir:
        return Path(s.queue_dir)
    from mousereach.config import Paths
    q = getattr(Paths, "TRIAGE_REVIEW", None)
    if q is None:
        raise SettingsError("this machine has no pipeline folder set up (mousereach-setup) and checkers.queue_dir is not set")
    return Path(q)


def refusal(s: Settings, need_enabled: bool = True) -> Optional[str]:
    """Why a run that calls a provider may not start, as one sentence; None when it may. (Qualification is checked apart.)"""
    if need_enabled and not s.enabled:
        return "the checkers are switched off (checkers.enabled is false)"
    if s.provider not in s.allowed_providers:
        return ("provider \"%s\" is not in checkers.allowed_providers (%s): pictures are sent only to providers the lab has allowed"
                % (s.provider, ", ".join(s.allowed_providers) or "none"))
    for m in s.models():
        if m not in s.prices:
            return "checkers.prices has no price for model \"%s\": a model without a price is not run" % m
    if not os.environ.get(s.api_key_env):
        return "the environment variable %s (named by checkers.api_key_env) is not set: there is no API key to run under" % s.api_key_env
    return None


def read_key(s: Settings) -> str:
    """The API key, from the named environment variable only. Never store, print or log the value."""
    key = os.environ.get(s.api_key_env) or ""
    if not key:
        raise SettingsError("the environment variable %s (named by checkers.api_key_env) is not set" % s.api_key_env)
    return key
