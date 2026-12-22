"""The provider adapters against replayed HTTP exchanges (no network, no key that works): what goes on the wire, what comes back, the
shared back-off, and that the key never reaches an error text.

The exchanges are written in the wire shapes of the API references (Anthropic Messages API, version 2026-10-21; OpenAI chat completions).
They are not captures of paid calls: none was made."""
import base64
import json

import pytest

from mousereach.checkers import conversation, prompts
from mousereach.checkers.providers import REGISTRY, ProviderError, http, make
from mousereach.checkers.providers.base import image_block, text_block
from checkers_support import SECRET, make_batch, make_settings


class Replay(http.Transport):
    """Answers each POST with the next recorded (status, headers, body); keeps what was sent."""

    def __init__(self, answers):
        self.answers, self.sent = list(answers), []

    def post(self, url, headers, body, timeout):
        self.sent.append({"url": url, "headers": dict(headers), "body": json.loads(body.decode("utf-8")), "bytes": body})
        a = self.answers.pop(0)
        if isinstance(a, Exception):
            raise a
        status, rh, doc = a
        return status, rh, json.dumps(doc).encode("utf-8")


SYSTEM = [text_block("RULES"), text_block("BRIEF")]
FIRST = {"role": "user", "content": [text_block("ITEM LIST"), text_block("Item C01, close-up:"), image_block("image/jpeg", b"\xff\xd8JPEGDATA"),
                                     text_block("Judge every item.", cache=True)]}

ANTHROPIC_TOOL_REPLY = (200, {"request-id": "req_011A"}, {
    "id": "msg_01", "type": "message", "role": "assistant", "model": "claude-sonnet-5-6",
    "content": [{"type": "thinking", "thinking": "", "signature": "sig=="},
                {"type": "text", "text": "I need a closer look."},
                {"type": "tool_use", "id": "toolu_01", "name": "look", "input": {"item": "C01", "frames": "100-120", "zoom": 2}}],
    "stop_reason": "tool_use", "stop_sequence": None,
    "usage": {"input_tokens": 812, "cache_creation_input_tokens": 5200, "cache_read_input_tokens": 0, "output_tokens": 96}})
ANTHROPIC_END_REPLY = (200, {"request-id": "req_011B"}, {
    "id": "msg_02", "type": "message", "role": "assistant", "model": "claude-sonnet-5-6",
    "content": [{"type": "tool_use", "id": "toolu_02", "name": "submit_answers",
                 "input": {"rows": [{"item": "C01", "outcome": "retrieved", "causal_reach": "R1", "reason": "frames 104-110"}]}}],
    "stop_reason": "tool_use", "usage": {"input_tokens": 40, "cache_creation_input_tokens": 300, "cache_read_input_tokens": 6012, "output_tokens": 55}})


def anthropic(transport, **over):
    return make("anthropic", "claude-sonnet-5-6", SECRET, transport=transport, **over)


def test_anthropic_request_is_the_messages_api_shape():
    t = Replay([ANTHROPIC_TOOL_REPLY])
    reply = anthropic(t).send(SYSTEM, [FIRST], prompts.TOOLS, 16000)
    sent = t.sent[0]
    assert sent["url"] == "https://api.anthropic.com/v1/messages"
    assert sent["headers"]["x-api-key"] == SECRET and sent["headers"]["anthropic-version"] == "2026-10-21"
    body = sent["body"]
    assert body["model"] == "claude-sonnet-5-6" and body["max_tokens"] == 16000
    assert not {"temperature", "top_p", "top_k", "thinking", "tool_choice", "fallbacks"} & set(body)      # none of these may be sent
    assert body["system"] == [{"type": "text", "text": "RULES"}, {"type": "text", "text": "BRIEF", "cache_control": {"type": "ephemeral"}}]
    assert [x["name"] for x in body["tools"]] == ["look", "submit_answers"] and "input_schema" in body["tools"][0]
    content = body["messages"][0]["content"]
    assert content[2] == {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": base64.standard_b64encode(b"\xff\xd8JPEGDATA").decode()}}
    assert content[-1]["cache_control"] == {"type": "ephemeral"} and "cache_control" not in content[0]
    assert "cache_control" not in body                             # the first request carries the two explicit marks only
    assert reply.stop == "tool_use" and reply.text == "I need a closer look." and reply.model_reported == "claude-sonnet-5-6"
    assert reply.request_id == "req_011A"
    assert [(c.id, c.name, c.args) for c in reply.tool_calls] == [("toolu_01", "look", {"item": "C01", "frames": "100-120", "zoom": 2})]
    assert reply.usage.as_dict() == {"input": 812, "output": 96, "cache_read": 0, "cache_write": 5200}


def test_anthropic_second_request_returns_the_reply_unchanged_and_the_picture_in_the_tool_result():
    t = Replay([ANTHROPIC_TOOL_REPLY, ANTHROPIC_END_REPLY])
    p = anthropic(t)
    r1 = p.send(SYSTEM, [FIRST], prompts.TOOLS, 16000)
    messages = [FIRST, {"role": "assistant", "content": [], "raw": r1.raw},
                {"role": "user", "content": [{"type": "tool_result", "tool_call_id": "toolu_01",
                                              "content": [image_block("image/jpeg", b"LOOK"), text_block("Looks left for C01: 5.")]}]}]
    r2 = p.send(SYSTEM, messages, prompts.TOOLS, 16000)
    body = t.sent[1]["body"]
    assert body["messages"][1] == {"role": "assistant", "content": ANTHROPIC_TOOL_REPLY[2]["content"]}        # thinking block and all, untouched
    res = body["messages"][2]["content"][0]
    assert res["type"] == "tool_result" and res["tool_use_id"] == "toolu_01" and [x["type"] for x in res["content"]] == ["image", "text"]
    assert body["cache_control"] == {"type": "ephemeral"}          # the automatic mark for the growing tail
    assert t.sent[0]["body"]["messages"][0] == body["messages"][0]  # the first turn is the same bytes again: the cache prefix holds
    assert r2.usage.cache_read == 6012 and r2.tool_calls[0].name == "submit_answers"


def test_anthropic_refusal_and_cut_off_are_reported_not_raised():
    refusal = (200, {}, {"model": "m", "content": [], "stop_reason": "refusal", "stop_details": {"type": "refusal", "category": None}, "usage": {}})
    cut = (200, {}, {"model": "m", "content": [{"type": "text", "text": "..."}], "stop_reason": "max_tokens", "usage": {"output_tokens": 16000}})
    p = anthropic(Replay([refusal, cut]))
    assert p.send(SYSTEM, [FIRST], prompts.TOOLS, 100).stop == "refusal"
    assert p.send(SYSTEM, [FIRST], prompts.TOOLS, 100).stop == "max_tokens"


def test_a_429_waits_as_long_as_the_server_says_then_goes_on(monkeypatch):
    waits = []
    monkeypatch.setattr(http.time, "sleep", waits.append)
    limited = (429, {"retry-after": "7", "request-id": "req_r"}, {"type": "error", "error": {"type": "rate_limit_error", "message": "slow down"}})
    busy = (529, {}, {"type": "error", "error": {"type": "overloaded_error", "message": "busy"}})
    t = Replay([limited, busy, OSError("connection reset"), ANTHROPIC_TOOL_REPLY])
    reply = anthropic(t).send(SYSTEM, [FIRST], prompts.TOOLS, 16000)
    assert reply.stop == "tool_use" and len(t.sent) == 4
    assert waits[0] == 7.0 and len(waits) == 3 and all(0 <= w <= http.MAX_WAIT_S for w in waits)
    assert len({x["bytes"] for x in t.sent}) == 1                 # every try sends the same request


def test_retries_are_bounded_and_the_error_never_holds_the_key(monkeypatch):
    monkeypatch.setattr(http.time, "sleep", lambda w: None)
    limited = (429, {"retry-after": "1"}, {"error": {"type": "rate_limit_error", "message": "key %s is over its limit" % SECRET}})
    t = Replay([limited] * 10)
    with pytest.raises(ProviderError) as e:
        anthropic(t).send(SYSTEM, [FIRST], prompts.TOOLS, 16000)
    assert e.value.kind == "rate" and e.value.status == 429 and len(t.sent) == http.MAX_TRIES
    assert SECRET not in str(e.value) and "[key]" in str(e.value)


@pytest.mark.parametrize("status, etype, kind", [(401, "authentication_error", "auth"), (400, "invalid_request_error", "bad_request"),
                                                 (413, "request_too_large", "too_large"), (404, "not_found_error", "bad_request")])
def test_errors_that_asking_again_cannot_help_are_not_retried(status, etype, kind):
    t = Replay([(status, {"request-id": "req_x"}, {"type": "error", "error": {"type": etype, "message": "no"}})])
    with pytest.raises(ProviderError) as e:
        anthropic(t).send(SYSTEM, [FIRST], prompts.TOOLS, 16000)
    assert e.value.kind == kind and len(t.sent) == 1 and "req_x" in str(e.value) and SECRET not in str(e.value) and SECRET not in repr(anthropic(t))


def test_the_three_checkers_of_a_batch_send_byte_identical_first_requests(tmp_path):
    s = make_settings(tmp_path)
    b = make_batch(s.work, "b00006")
    batch = json.loads((b / "batch.json").read_text(encoding="utf-8"))
    bodies = []
    for role in ("W1", "W2", "W3"):
        t = Replay([ANTHROPIC_END_REPLY])
        p = make("anthropic", s.model, SECRET, settings=s, transport=t)
        p.send(conversation.system_blocks(False), [conversation.first_message(batch, b / "pictures", s)], prompts.TOOLS, s.max_output_tokens)
        bodies.append(t.sent[0]["bytes"])
    assert bodies[0] == bodies[1] == bodies[2] and len(bodies[0]) > 10000
    assert b'"W1"' not in bodies[0] and b"checker 1" not in bodies[0].lower()
    marks = bodies[0].count(b'"cache_control"')
    assert marks == 2                                              # rules + brief + tools, and the end of the pictures


def test_anthropic_effort_and_one_hour_cache_come_from_the_settings(tmp_path):
    s = make_settings(tmp_path, effort="high", cache_ttl="1h")
    t = Replay([ANTHROPIC_END_REPLY])
    make("anthropic", s.model, SECRET, settings=s, transport=t).send(SYSTEM, [FIRST], prompts.TOOLS, 100)
    body = t.sent[0]["body"]
    assert body["output_config"] == {"effort": "high"} and body["system"][-1]["cache_control"] == {"type": "ephemeral", "ttl": "1h"}


OPENAI_TOOL_REPLY = (200, {"x-request-id": "req_oa1"}, {
    "id": "chatcmpl-1", "object": "chat.completion", "model": "gpt-x-2026-11-01",
    "choices": [{"index": 0, "finish_reason": "tool_calls", "message": {
        "role": "assistant", "content": None,
        "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "look", "arguments": "{\"item\": \"C01\", \"frames\": \"100-120\"}"}}]}}],
    "usage": {"prompt_tokens": 900, "completion_tokens": 40, "total_tokens": 940, "prompt_tokens_details": {"cached_tokens": 600}}})
OPENAI_END_REPLY = (200, {}, {"id": "chatcmpl-2", "model": "gpt-x-2026-11-01",
                              "choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": "Done."}}],
                              "usage": {"prompt_tokens": 1200, "completion_tokens": 5}})


def test_openai_compatible_adapter_translates_both_ways():
    t = Replay([OPENAI_TOOL_REPLY, OPENAI_END_REPLY])
    p = make("openai_compat", "gpt-x", SECRET, base_url="https://llm.example.org/v1/", transport=t)
    r1 = p.send(SYSTEM, [FIRST], prompts.TOOLS, 4000)
    sent = t.sent[0]
    assert sent["url"] == "https://llm.example.org/v1/chat/completions" and sent["headers"]["authorization"] == "Bearer " + SECRET
    body = sent["body"]
    assert body["messages"][0] == {"role": "system", "content": "RULES\n\nBRIEF"}
    parts = body["messages"][1]["content"]
    assert parts[2]["image_url"]["url"].startswith("data:image/jpeg;base64,") and "cache_control" not in json.dumps(body)
    assert body["tools"][0] == {"type": "function", "function": {"name": "look", "description": prompts.LOOK_TOOL["description"],
                                                                 "parameters": prompts.LOOK_TOOL["input_schema"]}}
    assert r1.stop == "tool_use" and r1.tool_calls[0].args == {"item": "C01", "frames": "100-120"} and r1.model_reported == "gpt-x-2026-11-01"
    assert r1.usage.as_dict() == {"input": 300, "output": 40, "cache_read": 600, "cache_write": 0} and r1.request_id == "req_oa1"
    messages = [FIRST, {"role": "assistant", "content": [], "raw": r1.raw},
                {"role": "user", "content": [{"type": "tool_result", "tool_call_id": "call_1", "content": [image_block("image/jpeg", b"LOOK"), text_block("Looks left: 5.")]}]}]
    r2 = p.send(SYSTEM, messages, prompts.TOOLS, 4000)
    m = t.sent[1]["body"]["messages"]
    assert m[2]["tool_calls"][0]["id"] == "call_1"
    assert m[3] == {"role": "tool", "tool_call_id": "call_1", "content": "Looks left: 5."}
    assert m[4]["role"] == "user" and m[4]["content"][1]["type"] == "image_url"          # the look's picture follows its tool result
    assert r2.stop == "end" and r2.text == "Done."


def test_openai_compatible_adapter_needs_an_address_and_takes_the_shared_back_off(monkeypatch):
    monkeypatch.setattr(http.time, "sleep", lambda w: None)
    with pytest.raises(ProviderError) as e:
        make("openai_compat", "gpt-x", SECRET).send(SYSTEM, [FIRST], prompts.TOOLS, 100)
    assert "base_url" in str(e.value)
    t = Replay([(429, {"retry-after": "2"}, {"error": {"message": "rate", "type": "rate_limit"}}), OPENAI_END_REPLY])
    assert make("openai_compat", "gpt-x", SECRET, base_url="http://127.0.0.1:9/v1", transport=t).send(SYSTEM, [FIRST], prompts.TOOLS, 100).text == "Done."


def test_adding_a_provider_is_one_registry_line(monkeypatch):
    assert sorted(REGISTRY) == ["anthropic", "openai_compat"]     # the fake is not something a setting can choose
    monkeypatch.setitem(REGISTRY, "other", "mousereach.checkers.providers.fake:FakeProvider")
    with pytest.raises(ProviderError):
        make("nobody", "m", "k")
