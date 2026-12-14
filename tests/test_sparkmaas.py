"""Exercise the plugin through Hermes discovery, credentials and transport."""

import copy
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from agent.transports.chat_completions import ChatCompletionsTransport
from agent.provider_route_hooks import route_answer
from openai.types.chat import ChatCompletion
from providers import get_provider_profile, list_providers, refresh_bound_home


@pytest.fixture(scope="module")
def profile(tmp_path_factory):
    home = tmp_path_factory.mktemp("spark-home")
    target = home / "plugins" / "model-providers" / "sparkmaas"
    target.mkdir(parents=True)
    for name in ("__init__.py", "plugin.yaml"):
        shutil.copyfile(Path(__file__).resolve().parents[1] / name, target / name)
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("HERMES_HOME", str(home))
        patch.delenv("SPARKMAAS_API_KEY", raising=False)
        refresh_bound_home()
        result = get_provider_profile("sparkmaas")
        assert result is not None
        yield result
    refresh_bound_home()


def build(profile, model="spark-x2.6", messages=None, **params):
    # AIAgent supplies this callback to the transport; exercise its real route resolver.
    def max_tokens(value):
        field = route_answer("max_tokens_param", provider=profile.name,
                             base_url=profile.base_url, model=model)
        return {field or "max_tokens": value}

    return ChatCompletionsTransport().build_kwargs(
        model, messages if messages is not None else [{"role": "user", "content": "Hello"}],
        provider_profile=profile, provider_name=profile.name, base_url=profile.base_url,
        max_tokens_param_fn=max_tokens,
        **params,
    )


def test_discovery_and_catalog(profile):
    from hermes_cli.models_catalog_static import listed_canonical_providers

    assert get_provider_profile("spark-maas") is profile
    assert [p.name for p in list_providers()].count("sparkmaas") == 1
    rows = [p for p in listed_canonical_providers() if p.slug == "sparkmaas"]
    assert [(p.label, p.tui_desc) for p in rows] == [
        ("Spark MaaS", "Spark MaaS (X2.6, X2.6-4B, Direct API)")
    ]
    assert profile.fallback_models == ("spark-x2.6", "spark-x2.6-4b")
    assert tuple(profile.model_capabilities) == profile.fallback_models
    assert profile.default_aux_model == "spark-x2.6-4b"
    assert profile.env_vars == profile.secret_env_vars == ("SPARKMAAS_API_KEY",)
    assert not profile.supports_model_listing
    assert not profile.supports_health_check
    for model in profile.fallback_models:
        assert profile.default_reasoning_config(model) == {"enabled": True}
        assert profile.model_capabilities[model] == {
            "supports_reasoning": True, "supports_vision": False,
            "supports_tools": True, "context_window": 1024000,
        }


@pytest.mark.parametrize("model", ["spark-x2.6", "spark-x2.6-4b"])
@pytest.mark.parametrize("config,expected", [
    (None, "enabled"), ({}, "enabled"), ({"enabled": True}, "enabled"),
    ({"enabled": False}, "disabled"), ({"effort": "none"}, "disabled"),
    ({"effort": " NONE "}, "disabled"), ({"effort": "disabled"}, "disabled"),
    ({"effort": "false"}, "disabled"), ({"effort": "minimal"}, "enabled"),
    ({"effort": "low"}, "enabled"), ({"effort": "medium"}, "enabled"),
    ({"effort": "high"}, "enabled"), ({"effort": "xhigh"}, "enabled"),
    ({"enabled": True, "effort": "none"}, "disabled"),
    ({"enabled": False, "effort": "high"}, "disabled"),
])
def test_thinking_wire_contract(profile, model, config, expected):
    before = copy.deepcopy(config)
    result = build(profile, model, reasoning_config=config, temperature=0.3)
    assert result["extra_body"] == {"thinking": {"type": expected}}
    assert "reasoning_effort" not in result
    assert "temperature" not in result
    assert "max_tokens" not in result
    assert result["max_completion_tokens"] == 8192
    assert config == before


@pytest.mark.parametrize("budget", [1, 8192, 16384])
def test_explicit_budget(profile, budget):
    assert build(profile, max_tokens=budget)["max_completion_tokens"] == budget


@pytest.mark.parametrize("model", ["spark-x2.6", "spark-x2.6-4b"])
@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("budget", [None, 1, 2048, 8192])
def test_auxiliary_explicit_budget(profile, monkeypatch, model, enabled, budget):
    from agent import auxiliary_client

    # Generic auxiliary routes use the legacy-compatible field. Keep unrelated
    # ambient endpoint configuration out of the host's field-selection heuristic.
    monkeypatch.setattr(auxiliary_client, "_current_custom_base_url", lambda: "")
    messages = [{"role": "user", "content": '摘要：中文🙂\n"quoted"\\path'}]
    original = copy.deepcopy(messages)
    result = auxiliary_client._build_call_kwargs(
        provider=profile.name, model=model, messages=messages,
        max_tokens=budget, reasoning_config={"enabled": enabled},
        base_url=profile.base_url, task="compression",
    )
    if budget is None:
        assert "max_tokens" not in result and "max_completion_tokens" not in result
    else:
        assert result["max_tokens"] == budget
        assert "max_completion_tokens" not in result
    assert result["extra_body"]["thinking"] == {"type": "enabled" if enabled else "disabled"}
    assert result["messages"] == original and messages == original


def test_auxiliary_budget_opt_in_is_provider_scoped(profile):
    from agent.auxiliary_profile_gates import profile_forwards_max_tokens

    assert profile_forwards_max_tokens("sparkmaas")
    assert profile_forwards_max_tokens("spark-maas")
    assert not profile_forwards_max_tokens("unregistered-budget-test-provider")


def test_explicit_body_override_is_preserved(profile):
    overrides = {"extra_body": {"thinking": {"type": "auto"}, "custom_field": "测试\n\""}}
    before = copy.deepcopy(overrides)
    result = build(profile, request_overrides=overrides)
    assert result["extra_body"] == overrides["extra_body"]
    assert overrides == before


@pytest.mark.parametrize("url", ["", "https://api.openai.com/v1", "https://unrelated.example/v2",
                                     "https://maas-api.cn-huabei-1.xf-yun.com.example/v2"])
def test_endpoint_hook_does_not_change_other_providers(profile, url):
    assert profile.max_tokens_param(base_url=url) is None


def test_tools_history_and_reasoning_are_preserved(profile):
    value = '中文🙂\n"quoted"\\path\t '
    messages = [
        {"role": "system", "content": "Keep exact input."},
        {"role": "user", "content": value},
        {"role": "assistant", "content": None, "reasoning_content": "先调用工具\n",
         "tool_calls": [{"id": "call_123", "type": "function",
                         "function": {"name": "echo_value", "arguments": '{"value":"中文\\n"}'}}]},
        {"role": "tool", "tool_call_id": "call_123", "content": value},
    ]
    tools = [{"type": "function", "function": {"name": "echo_value", "description": value,
              "parameters": {"type": "object", "properties": {"value": {"type": "string"}},
                             "required": ["value"], "additionalProperties": False}}}]
    original = copy.deepcopy((messages, tools))
    result = build(profile, messages=messages, tools=tools)
    assert result["messages"] == messages
    assert result["tools"] == tools
    assert (messages, tools) == original


@pytest.mark.parametrize("content", [None, "", "中文\n\"\\🙂"])
def test_response_normalization(profile, content):
    response = ChatCompletion.model_validate({
        "id": "test-completion", "object": "chat.completion", "created": 0, "model": "spark-x2.6",
        "choices": [{"index": 0, "finish_reason": "tool_calls", "message": {
            "role": "assistant", "content": content, "reasoning_content": "思考\n",
            "tool_calls": [{"id": "call_123", "type": "function", "function": {
                "name": "echo_value", "arguments": '{"value":"中文\\n"}'}}],
        }}], "usage": {"prompt_tokens": 10, "completion_tokens": 20, "total_tokens": 30},
    })
    result = ChatCompletionsTransport().normalize_response(response, provider_profile=profile)
    assert result.content == content
    assert result.finish_reason == "tool_calls"
    assert result.reasoning_content == "思考\n"
    assert result.tool_calls[0].id == "call_123"
    assert result.tool_calls[0].name == "echo_value"
    assert result.tool_calls[0].arguments == '{"value":"中文\\n"}'
    assert result.usage.total_tokens == 30


def test_host_resolves_credentials_and_runtime(profile, monkeypatch):
    from hermes_cli.auth import resolve_api_key_provider_credentials
    from hermes_cli.runtime_provider import resolve_runtime_provider

    monkeypatch.setenv("SPARKMAAS_API_KEY", "test-placeholder-only")
    credentials = resolve_api_key_provider_credentials("sparkmaas")
    assert credentials["api_key"] == "test-placeholder-only"
    assert credentials["base_url"] == profile.base_url
    runtime = resolve_runtime_provider(requested="sparkmaas", target_model="spark-x2.6-4b")
    assert runtime["api_key"] == "test-placeholder-only"
    assert runtime["api_mode"] == "chat_completions"
    assert runtime["base_url"] == profile.base_url


def test_scoped_credentials_do_not_leak(profile, monkeypatch):
    from agent.secret_scope import (set_secret_scope, reset_secret_scope,
                                    set_multiplex_context, reset_multiplex_context)
    from hermes_cli.auth import resolve_api_key_provider_credentials

    monkeypatch.setenv("SPARKMAAS_API_KEY", "global-placeholder-only")
    multiplex = set_multiplex_context(True)
    try:
        for placeholder in ("profile-a-placeholder", "profile-b-placeholder", None):
            scope = set_secret_scope({"SPARKMAAS_API_KEY": placeholder} if placeholder else {})
            try:
                resolved = resolve_api_key_provider_credentials("sparkmaas")
                assert (resolved["api_key"] or None) == placeholder
            finally:
                reset_secret_scope(scope)
    finally:
        reset_multiplex_context(multiplex)


def test_missing_credential_fails_before_inference(profile, monkeypatch):
    from hermes_cli.auth import AuthError
    from hermes_cli.runtime_provider import resolve_runtime_provider

    monkeypatch.delenv("SPARKMAAS_API_KEY", raising=False)
    with pytest.raises(AuthError):
        resolve_runtime_provider(requested="sparkmaas", target_model="spark-x2.6")


def test_plugin_is_not_visible_in_another_home(profile, tmp_path):
    # Pytest imports the plugin package's __init__.py while collecting its tests.
    # A fresh interpreter verifies installed-home discovery without that global registration.
    script = """
import sys
from providers import get_provider_profile, provider_source
from hermes_constants import set_hermes_home_override, reset_hermes_home_override
assert get_provider_profile('sparkmaas') is not None
assert provider_source('sparkmaas') == 'user'
token = set_hermes_home_override(sys.argv[1])
try:
    assert get_provider_profile('sparkmaas') is None
    assert get_provider_profile('spark-maas') is None
finally:
    reset_hermes_home_override(token)
assert get_provider_profile('sparkmaas') is not None
print('isolated')
"""
    result = subprocess.run([sys.executable, "-P", "-c", script, str(tmp_path)],
                            capture_output=True, text=True, timeout=90)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "isolated"
