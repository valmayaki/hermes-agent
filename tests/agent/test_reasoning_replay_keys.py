"""``reasoning_replay_keys`` on a ``model:`` or ``fallback_providers:`` entry names the keys that replayed
reasoning travels in, for endpoints the automatic choice gets wrong. Example: one gateway in front of Ollama (reads
only ``reasoning``) and llama.cpp or Strata (read only ``reasoning_content``) needs both, but its host looks remote,
so the automatic choice sends ``reasoning_content`` only and Ollama never sees the model's earlier thinking."""

from copy import deepcopy
from types import SimpleNamespace

import pytest

from agent.agent_runtime_helpers import _apply_primary_runtime_fields, copy_reasoning_content_for_api
from agent.message_sanitization import apply_reasoning_content_policy, normalize_replay_keys, reasoning_replay_route
from agent.transports.chat_completions import ChatCompletionsTransport
from run_agent import AIAgent

GATEWAY = "https://gateway.example.com:11406/v1"
TURN = {"role": "assistant", "content": "", "reasoning_content": "plan the reads",
        "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "t", "arguments": "{}"}}]}


def _keys_sent(provider, base_url, replay_keys, rejected=()):
    route = reasoning_replay_route("chat_completions", provider, "m", base_url, rejected=rejected,
                                   replay_keys=replay_keys)
    api_msg = deepcopy(TURN)
    apply_reasoning_content_policy(TURN, api_msg, route.pad, route.carriers)
    return {k: api_msg[k] for k in ("reasoning", "reasoning_content", "reasoning_details") if k in api_msg}


@pytest.mark.parametrize("value,expected", [
    (["reasoning", "reasoning_content"], frozenset({"reasoning", "reasoning_content"})),
    (["reasoning"], frozenset({"reasoning"})),
    ("reasoning_content", frozenset({"reasoning_content"})),
    (["reasoning", "bogus"], frozenset({"reasoning"})),
    ([" Reasoning "], frozenset({"reasoning"})),
    (["reasoning_details"], None),   # structured details are the provider's own format, not a replay key
    ([], None),
    (None, None),
    ("", None),
    (5, None),
])
def test_normalize_replay_keys(value, expected):
    assert normalize_replay_keys(value) == expected


def test_unset_keeps_the_automatic_choice():
    assert _keys_sent("custom", GATEWAY, None) == {"reasoning_content": "plan the reads"}


def test_setting_sends_exactly_the_named_keys():
    both = frozenset({"reasoning", "reasoning_content"})
    assert _keys_sent("custom", GATEWAY, both) == {"reasoning": "plan the reads", "reasoning_content": "plan the reads"}
    assert _keys_sent("custom", GATEWAY, frozenset({"reasoning"})) == {"reasoning": "plan the reads"}


def test_strict_provider_never_gets_a_key_even_with_the_setting():
    assert _keys_sent("mistral", "https://api.mistral.ai/v1", frozenset({"reasoning"})) == {}


def test_a_learned_rejection_still_strips_a_named_key():
    both = frozenset({"reasoning", "reasoning_content"})
    assert _keys_sent("custom", GATEWAY, both, rejected=("reasoning",)) == {"reasoning_content": "plan the reads"}


def _write_home(tmp_path, monkeypatch, keys_line):
    home = tmp_path / "hermes"
    home.mkdir()
    lines = ["model:", "  default: gemma4:12b-64k", "  provider: custom", f"  base_url: {GATEWAY}"]
    if keys_line:
        lines.append(keys_line)
    (home / "config.yaml").write_text("\n".join(lines) + "\n")
    monkeypatch.setenv("HERMES_HOME", str(home))
    try:
        from hermes_cli import config as _cfg
        for name in ("_CONFIG_CACHE", "_config_cache"):
            if hasattr(_cfg, name):
                getattr(_cfg, name).clear()
    except Exception:
        pass


def _agent():
    agent = object.__new__(AIAgent)
    agent._reasoning_echo_flag = False
    agent._reasoning_replay_keys = AIAgent._read_reasoning_replay_keys_from_config()
    agent.provider, agent.base_url, agent.model, agent.api_mode = "custom", GATEWAY, "gemma4:12b-64k", "chat_completions"
    agent.verbose_logging = False
    return agent


def test_setting_from_real_config_reaches_the_wire(tmp_path, monkeypatch):
    _write_home(tmp_path, monkeypatch, "  reasoning_replay_keys: [reasoning, reasoning_content]")
    agent = _agent()
    assert agent._reasoning_replay_keys == frozenset({"reasoning", "reasoning_content"})
    source = {"role": "assistant", "content": "", "reasoning_content": "the model's plan"}
    api_msg = dict(source)
    copy_reasoning_content_for_api(agent, source, api_msg)
    assert api_msg["reasoning"] == "the model's plan" and api_msg["reasoning_content"] == "the model's plan"


def test_without_the_setting_config_read_returns_none(tmp_path, monkeypatch):
    _write_home(tmp_path, monkeypatch, None)
    agent = _agent()
    assert agent._reasoning_replay_keys is None
    source = {"role": "assistant", "content": "", "reasoning_content": "the model's plan"}
    api_msg = dict(source)
    copy_reasoning_content_for_api(agent, source, api_msg)
    assert "reasoning" not in api_msg and api_msg["reasoning_content"] == "the model's plan"


def test_primary_runtime_restore_brings_the_setting_back():
    agent = SimpleNamespace(_reasoning_replay_keys=None)
    rt = {"model": "gemma4:12b-64k", "provider": "custom", "base_url": GATEWAY, "api_mode": "chat_completions",
          "api_key": "x", "client_kwargs": {}, "reasoning_replay_keys": frozenset({"reasoning", "reasoning_content"})}
    _apply_primary_runtime_fields(agent, rt)
    assert agent._reasoning_replay_keys == frozenset({"reasoning", "reasoning_content"})


# The wire conversion strips every reasoning key its route does not read; it must honour the setting too,
# or the keys the policy added are removed again before the request leaves (seen live on v0.23.6-eager.3).
BOTH = frozenset({"reasoning", "reasoning_content"})
WIRE_TURN = {"role": "assistant", "content": "", "reasoning": "plan", "reasoning_content": "plan",
             "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "t", "arguments": "{}"}}]}


def _wire_keys(provider, base_url, replay_keys=None):
    out = ChatCompletionsTransport().convert_messages([dict(WIRE_TURN)], model="m", base_url=base_url,
                                                      provider=provider, replay_keys=replay_keys)
    return {k for k in ("reasoning", "reasoning_content") if k in out[0]}


def test_wire_conversion_keeps_the_named_keys():
    assert _wire_keys("custom", GATEWAY, BOTH) == {"reasoning", "reasoning_content"}


def test_wire_conversion_without_the_setting_keeps_the_automatic_choice():
    assert _wire_keys("custom", GATEWAY) == {"reasoning_content"}


def test_wire_conversion_on_a_strict_route_ignores_the_setting():
    assert _wire_keys("mistral", "https://api.mistral.ai/v1", BOTH) == set()


def test_build_kwargs_carries_the_setting_to_the_wire():
    kwargs = ChatCompletionsTransport().build_kwargs(
        model="m", messages=[{"role": "user", "content": "hi"}, dict(WIRE_TURN)], base_url=GATEWAY,
        provider_name="custom", reasoning_replay_keys=BOTH)
    assert {k for k in ("reasoning", "reasoning_content") if k in kwargs["messages"][1]} == {"reasoning", "reasoning_content"}
