"""分析类（文本 / Vision）LLM 请求的代理开关。

背景：openai SDK 的传输层是 httpx，而 httpx 默认 `trust_env=True` —— 它会调
`urllib.request.getproxies()`，在 Windows 上这个函数**直接读注册表**里的系统代理
（`HKCU\\...\\Internet Settings\\ProxyServer`）。于是只要本机开了 Clash / v2ray 之类
并且打开了「系统代理」，所有分析请求都会被塞进那个代理：代理链路慢、或者代理只转发
部分域名时，表现就是「分析全程超时」，而同一台机器上直接访问接口一点问题都没有。

这里提供一个显式闸门：

- `analysis_proxy_enabled`（默认 **False**）为假时，给 SDK 一个 `trust_env=False` 的
  httpx 客户端 —— 既不看系统代理，也不看 `HTTP_PROXY` / `HTTPS_PROXY` / `ALL_PROXY`；
- 为真时显式用 `analysis_proxy_url`（默认本机 7897）做代理，同样 `trust_env=False`，
  免得环境变量里的另一个代理地址插一脚；
- 打开开关但把 URL 留空 → 退回「跟随系统/环境变量代理」的老行为（`trust_env=True`）；
- 环境变量 `IMAGE_MAKER_ANALYSIS_PROXY` 可以钉死：`direct` / `off` / `0` = 强制直连，
  其余非空值当作代理地址（优先级高于配置文件）。

配置读写走 `conf/config.json` 的顶层键，界面在「设置 → 文本分析 API」里改，
保存即生效（每次建客户端时重新读配置，不需要重启）。

注意 openai SDK 的行为：传进去的 `http_client` 如果自带非默认 timeout，会覆盖
`OpenAI(timeout=...)`；所以这里创建的 httpx 客户端**不设** timeout，让 SDK 自己的
超时参数（以及每次请求的 timeout）继续说了算。

回归用例：`tests/test_analysis_proxy.py`。
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONFIG_PATH = os.path.join(BASE_DIR, "conf", "config.json")

PROXY_ENABLED_KEY = "analysis_proxy_enabled"
PROXY_URL_KEY = "analysis_proxy_url"

# 默认不走代理：本机的分析通道（aigc2d / deepseek）直连更快，代理只会添乱。
DEFAULT_ANALYSIS_PROXY_ENABLED = False
DEFAULT_ANALYSIS_PROXY_URL = "http://127.0.0.1:7897"

ENV_PROXY_KEY = "IMAGE_MAKER_ANALYSIS_PROXY"
DIRECT_TOKENS = ("direct", "off", "none", "0", "false", "no")

MODE_DIRECT = "direct"
MODE_PROXY = "proxy"
MODE_SYSTEM = "system"


@dataclass(frozen=True)
class ProxySettings:
    """解析后的代理设置。`mode` 只有三种：直连 / 指定代理 / 跟随系统。"""

    mode: str = MODE_DIRECT
    url: str = ""
    source: str = "default"

    @property
    def enabled(self) -> bool:
        return self.mode != MODE_DIRECT

    @property
    def trust_env(self) -> bool:
        return self.mode == MODE_SYSTEM

    def describe(self) -> str:
        if self.mode == MODE_PROXY:
            return f"走代理 {self.url}（{self.source}）"
        if self.mode == MODE_SYSTEM:
            return f"跟随系统/环境变量代理（{self.source}）"
        return f"直连，不读系统代理与环境变量（{self.source}）"


def load_config(path: str | None = None) -> dict:
    """读 `conf/config.json`；文件缺失或坏了就按空配置处理（绝不因此让分析跑不起来）。"""
    target = path or CONFIG_PATH
    try:
        with open(target, "r", encoding="utf-8") as handle:
            data = json.load(handle)
    except Exception:  # noqa: BLE001 - 配置坏了不该影响请求
        return {}
    return data if isinstance(data, dict) else {}


def normalize_proxy_url(url) -> str:
    """把 `127.0.0.1:7897` 这类补成 `http://127.0.0.1:7897`；空值返回空串。"""
    text = str(url or "").strip()
    if not text:
        return ""
    if "://" not in text:
        text = "http://" + text
    return text.rstrip("/")


def resolve_proxy_settings(config: dict | None = None, env: dict | None = None) -> ProxySettings:
    """按「环境变量 > 配置文件 > 默认」解析出本次请求该怎么走。"""
    environ = os.environ if env is None else env
    raw_env = str(environ.get(ENV_PROXY_KEY, "") or "").strip()
    if raw_env:
        if raw_env.lower() in DIRECT_TOKENS:
            return ProxySettings(MODE_DIRECT, "", f"env:{ENV_PROXY_KEY}")
        return ProxySettings(MODE_PROXY, normalize_proxy_url(raw_env), f"env:{ENV_PROXY_KEY}")

    cfg = load_config() if config is None else (config or {})
    enabled = cfg.get(PROXY_ENABLED_KEY, DEFAULT_ANALYSIS_PROXY_ENABLED)
    if isinstance(enabled, str):
        enabled = enabled.strip().lower() not in ("", "0", "false", "no", "off")
    url = normalize_proxy_url(cfg.get(PROXY_URL_KEY) or "")
    if not enabled:
        return ProxySettings(MODE_DIRECT, "", "config.json")
    if not url:
        return ProxySettings(MODE_SYSTEM, "", "config.json")
    return ProxySettings(MODE_PROXY, url, "config.json")


def resolve_proxy_url(config: dict | None = None, env: dict | None = None) -> str | None:
    """方便调用点取「实际要用的代理地址」：None 表示不指定代理（直连或跟随系统）。"""
    settings = resolve_proxy_settings(config, env)
    return settings.url or None


def build_http_client(config: dict | None = None, env: dict | None = None):
    """给 openai SDK 用的 httpx 客户端；不设 timeout，让 SDK 的超时参数继续生效。"""
    import httpx

    settings = resolve_proxy_settings(config, env)
    if settings.mode == MODE_PROXY:
        return httpx.Client(proxy=settings.url, trust_env=False)
    if settings.mode == MODE_SYSTEM:
        return httpx.Client(trust_env=True)
    return httpx.Client(trust_env=False)


def openai_http_kwargs(config: dict | None = None, env: dict | None = None) -> dict:
    """`OpenAI(**cfg, **openai_http_kwargs())` —— 拿不到 httpx 时返回空 dict（退回老行为）。"""
    try:
        return {"http_client": build_http_client(config, env)}
    except Exception:  # noqa: BLE001 - httpx 缺失/版本不认 proxy= 时不要连带炸掉分析
        return {}


def build_requests_session(config: dict | None = None, env: dict | None = None):
    """给 requests 写法的分析调用用的会话。

    注意 requests 的坑：光传 `proxies={}` 不够 —— `Session.request` 会走
    `merge_environment_settings()`，只要 `session.trust_env` 还是 True 就把系统/环境变量
    代理 merge 回来。所以直连必须显式把 `trust_env` 关掉。
    """
    import requests

    settings = resolve_proxy_settings(config, env)
    session = requests.Session()
    if settings.mode == MODE_PROXY:
        session.trust_env = False
        session.proxies.update({"http": settings.url, "https": settings.url})
    elif settings.mode == MODE_SYSTEM:
        session.trust_env = True
    else:
        session.trust_env = False
    return session


def describe_current(config: dict | None = None) -> str:
    """给界面/日志用的一行说明。"""
    return resolve_proxy_settings(config).describe()


def probe_connectivity(base_url: str, config: dict | None = None, timeout: float = 15.0) -> tuple[bool, str]:
    """不建 LLM 客户端，直接按当前代理策略敲一下 `<base_url>/models`。

    Returns (ok, 描述)。HTTP 状态码本身不判失败（401 也算连通），只有传输层错误算失败。
    """
    import time

    import httpx

    settings = resolve_proxy_settings(config)
    url = str(base_url or "").strip().rstrip("/")
    if not url:
        return False, "Base URL 为空"
    target = url if url.endswith("/models") else url + "/models"
    kwargs: dict = {"timeout": timeout}
    if settings.mode == MODE_PROXY:
        kwargs.update(proxy=settings.url, trust_env=False)
    elif settings.mode == MODE_SYSTEM:
        kwargs.update(trust_env=True)
    else:
        kwargs.update(trust_env=False)
    started = time.time()
    try:
        with httpx.Client(**kwargs) as client:
            response = client.get(target)
        return True, f"{settings.mode} · HTTP {response.status_code} · {time.time() - started:.2f}s"
    except Exception as exc:  # noqa: BLE001 - 探测失败只回报文本
        return False, f"{settings.mode} · {type(exc).__name__}: {exc} · {time.time() - started:.2f}s"
