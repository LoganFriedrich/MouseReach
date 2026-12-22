"""Provider adapters. To add one: write a module with a ``Provider`` subclass (base.py says what it must do) and add ONE line to REGISTRY.
Nothing else in the package changes. A lab must still list the provider's name in checkers.allowed_providers and qualify the model.

ASCII-only text.
"""
from __future__ import annotations

from .base import Provider, ProviderError, Reply, ToolCall, Usage  # noqa: F401

# name -> "module:Class" (looked up on use, so an adapter is imported only when a lab runs it)
REGISTRY = {
    "anthropic": "mousereach.checkers.providers.anthropic:AnthropicProvider",
    "openai_compat": "mousereach.checkers.providers.openai_compat:OpenAICompatProvider",
}


def make(name: str, model: str, api_key: str, base_url=None, settings=None, transport=None) -> Provider:
    if name not in REGISTRY:
        raise ProviderError("bad_request", "no provider named \"%s\" (known: %s)" % (name, ", ".join(sorted(REGISTRY))))
    import importlib
    mod, cls = REGISTRY[name].split(":")
    return getattr(importlib.import_module(mod), cls)(model, api_key, base_url=base_url, settings=settings, transport=transport)
