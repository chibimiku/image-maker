"""分析请求的代理开关（`utils/net_proxy.py`）回归用例。

重点守住两件事：
1. 默认「直连」——不读 Windows 系统代理、不读 HTTP_PROXY/HTTPS_PROXY；
2. 打开开关才走指定代理，且环境变量能钉死策略。
"""

import httpx
import pytest

from utils import net_proxy


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    monkeypatch.delenv(net_proxy.ENV_PROXY_KEY, raising=False)
    # 环境里真配了代理也不该影响「默认直连」语义
    for name in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
        monkeypatch.delenv(name, raising=False)


def _cfg(enabled=None, url=None):
    cfg = {}
    if enabled is not None:
        cfg[net_proxy.PROXY_ENABLED_KEY] = enabled
    if url is not None:
        cfg[net_proxy.PROXY_URL_KEY] = url
    return cfg


def test_default_is_direct_even_with_system_proxy_registry(monkeypatch):
    # 模拟「Windows 注册表里配了系统代理」：urllib 的 getproxies() 会返回它
    monkeypatch.setattr("urllib.request.getproxies", lambda: {"http": "127.0.0.1:9567", "https": "127.0.0.1:9567"})
    settings = net_proxy.resolve_proxy_settings({})
    assert settings.mode == net_proxy.MODE_DIRECT
    assert settings.enabled is False
    assert settings.trust_env is False


def test_direct_client_ignores_env_and_system_proxy(monkeypatch):
    monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:9567")
    monkeypatch.setattr("urllib.request.getproxies", lambda: {"https": "127.0.0.1:9567"})
    client = net_proxy.build_http_client({})
    try:
        assert client.trust_env is False
        assert not client._mounts, "直连模式下不该挂任何代理 mount"
    finally:
        client.close()


def test_enabled_with_url_uses_that_proxy():
    settings = net_proxy.resolve_proxy_settings(_cfg(True, "http://127.0.0.1:7897"))
    assert settings.mode == net_proxy.MODE_PROXY
    assert settings.url == "http://127.0.0.1:7897"
    client = net_proxy.build_http_client(_cfg(True, "http://127.0.0.1:7897"))
    try:
        assert client.trust_env is False
        assert client._mounts, "指定代理时必须挂上代理 mount"
    finally:
        client.close()


def test_enabled_without_url_falls_back_to_system_proxy():
    settings = net_proxy.resolve_proxy_settings(_cfg(True, ""))
    assert settings.mode == net_proxy.MODE_SYSTEM
    assert settings.trust_env is True


def test_url_without_scheme_gets_http_prefix():
    assert net_proxy.normalize_proxy_url("127.0.0.1:7897") == "http://127.0.0.1:7897"
    assert net_proxy.normalize_proxy_url("  http://127.0.0.1:7897/  ") == "http://127.0.0.1:7897"
    assert net_proxy.normalize_proxy_url("") == ""


def test_env_var_direct_overrides_enabled_config(monkeypatch):
    monkeypatch.setenv(net_proxy.ENV_PROXY_KEY, "direct")
    settings = net_proxy.resolve_proxy_settings(_cfg(True, "http://127.0.0.1:7897"))
    assert settings.mode == net_proxy.MODE_DIRECT
    assert settings.source == f"env:{net_proxy.ENV_PROXY_KEY}"


def test_env_var_url_overrides_disabled_config(monkeypatch):
    monkeypatch.setenv(net_proxy.ENV_PROXY_KEY, "127.0.0.1:1080")
    settings = net_proxy.resolve_proxy_settings(_cfg(False, ""))
    assert settings.mode == net_proxy.MODE_PROXY
    assert settings.url == "http://127.0.0.1:1080"


def test_string_false_config_is_treated_as_disabled():
    settings = net_proxy.resolve_proxy_settings(_cfg("false", "http://127.0.0.1:7897"))
    assert settings.mode == net_proxy.MODE_DIRECT


def test_openai_http_kwargs_keeps_sdk_timeout_authority():
    """httpx 客户端不设 timeout，SDK 的 timeout= 才不会被它覆盖。"""
    kwargs = net_proxy.openai_http_kwargs({})
    client: httpx.Client = kwargs["http_client"]
    try:
        assert client.timeout == httpx.Timeout(httpx._config.DEFAULT_TIMEOUT_CONFIG)
    finally:
        client.close()

    from openai import OpenAI

    sdk = OpenAI(api_key="sk-test", base_url="http://127.0.0.1:1/v1", timeout=123, **net_proxy.openai_http_kwargs({}))
    assert sdk.timeout == 123


def test_requests_session_is_direct_by_default(monkeypatch):
    monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:9567")
    session = net_proxy.build_requests_session({})
    try:
        assert session.trust_env is False
        assert not session.proxies
    finally:
        session.close()


def test_requests_session_uses_configured_proxy():
    session = net_proxy.build_requests_session(_cfg(True, "http://127.0.0.1:7897"))
    try:
        assert session.trust_env is False
        assert session.proxies == {"http": "http://127.0.0.1:7897", "https": "http://127.0.0.1:7897"}
    finally:
        session.close()


def test_describe_mentions_mode():
    assert "直连" in net_proxy.resolve_proxy_settings({}).describe()
    assert "7897" in net_proxy.resolve_proxy_settings(_cfg(True, "http://127.0.0.1:7897")).describe()


def _secondary_cfg():
    return {"base_url": "https://api.deepseek.com", "api_key": "sk-test", "model": "deepseek-v4-pro"}


def test_secondary_text_client_gets_direct_http_client(monkeypatch):
    """Step 2 次级通道也必须走直连闸门，否则会撞上系统代理的死端口。"""
    from utils import analysis_secondary

    captured = {}

    class _Client:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    monkeypatch.setattr("urllib.request.getproxies", lambda: {"https": "127.0.0.1:9567"})
    client, model = analysis_secondary.create_secondary_text_client(
        _secondary_cfg(), client_factory=_Client, timeout_seconds=120)
    assert model == "deepseek-v4-pro"
    assert isinstance(client, _Client)
    assert captured["timeout"] == 120
    http_client = captured.get("http_client")
    assert http_client is not None, "次级客户端必须带上 trust_env=False 的 httpx 客户端"
    try:
        assert http_client.trust_env is False
        assert not http_client._mounts
    finally:
        http_client.close()


def test_secondary_text_client_survives_factory_without_http_client():
    """外部注入的 client_factory 只认三要素时，退回原样调用而不是抛 TypeError。"""
    from utils import analysis_secondary

    seen = []

    class _StrictClient:
        def __init__(self, api_key, base_url, timeout):
            seen.append((api_key, base_url, timeout))

    client, model = analysis_secondary.create_secondary_text_client(
        _secondary_cfg(), client_factory=_StrictClient, timeout_seconds=60)
    assert isinstance(client, _StrictClient)
    assert model == "deepseek-v4-pro"
    assert seen == [("sk-test", "https://api.deepseek.com", 60)]
