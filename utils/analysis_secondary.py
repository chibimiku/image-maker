"""Resolve the configured secondary text channel for post-vision editing."""
from __future__ import annotations

import json
from pathlib import Path


def secondary_http_kwargs() -> dict:
    """次级通道也要走「分析代理闸门」（直连 / 指定代理 / 跟随系统）。

    openai SDK 的传输层是 httpx，默认 `trust_env=True`，在 Windows 上会直接读注册表里的
    系统代理（`HKCU\\...\\Internet Settings\\ProxyServer`）。2026-11-14 只把闸门接进了主
    分析通道，Step 2 的次级客户端漏掉：系统代理端口没人监听时，请求立刻
    `ConnectError [WinError 10061] 目标计算机积极拒绝`，被重试逻辑记成
    「请求超时或连接中断」。同一份请求直连 52 秒就能正常返回。

    拿不到 httpx 时返回空 dict（退回 SDK 默认行为），不让代理闸门把分析链路搞挂。
    """
    try:
        from utils.net_proxy import openai_http_kwargs

        return openai_http_kwargs()
    except Exception:  # noqa: BLE001 - 代理解析失败不该阻断分析
        return {}


def secondary_text_config(config=None):
    from modules.others.api_backend import apply_secret_env_overrides

    if config is None:
        path = Path(__file__).resolve().parents[1] / "conf" / "config.json"
        with path.open(encoding="utf-8") as handle:
            config = json.load(handle)
    cfg = apply_secret_env_overrides(dict(config))
    return {
        "base_url": str(cfg.get("nsfw_base_url") or "").strip(),
        "api_key": str(cfg.get("nsfw_api_key") or "").strip(),
        "model": str(cfg.get("nsfw_model") or "").strip(),
    }


# `reasoning_effort` 的三个思考档位 + `none`（关闭思考）。
# DeepSeek 官方 `deepseek-flash`（= DeepSeek-V4.1-Flash）支持 low/high/max，默认 high；
# 实测同一份 Step 2 快照：默认 23s / low 21s / **none 3.4s**，输出结构都合法。
REASONING_EFFORT_LEVELS = ("none", "low", "high", "max")


def secondary_reasoning_effort(config=None) -> str:
    """次级通道的思考档位；空串表示不传（沿用端点默认档）。

    读 `conf/config.json` 顶层的 `nsfw_reasoning_effort`，非法值一律当没配。
    Step 2 只是把已有观察改写成生成描述，实测关掉思考能快 6–7 倍且结构不变，
    所以默认值由配置决定（本机 `none`），需要更细的措辞时可以改回 `high`。
    """
    from modules.others.api_backend import apply_secret_env_overrides

    if config is None:
        path = Path(__file__).resolve().parents[1] / "conf" / "config.json"
        try:
            with path.open(encoding="utf-8") as handle:
                config = json.load(handle)
        except Exception:  # noqa: BLE001 - 配置读不到就按「不传」处理
            return ""
    try:
        cfg = apply_secret_env_overrides(dict(config))
    except Exception:  # noqa: BLE001
        cfg = dict(config)
    value = str(cfg.get("nsfw_reasoning_effort") or "").strip().lower()
    return value if value in REASONING_EFFORT_LEVELS else ""


def create_secondary_text_client(config, *, client_factory, timeout_seconds):
    cfg = dict(config)
    missing = [key for key in ("base_url", "api_key", "model") if not cfg.get(key)]
    if missing:
        raise ValueError("DeepSeek 次级文本通道配置缺失：" + ", ".join(missing)
                         + "；请检查设置 → NSFW 文本 API。")
    kwargs = {
        "api_key": cfg["api_key"],
        "base_url": cfg["base_url"],
        "timeout": timeout_seconds,
    }
    http_kwargs = secondary_http_kwargs()
    try:
        client = client_factory(**kwargs, **http_kwargs)
    except TypeError as exc:
        # 只有「factory 签名不接受 http_client」才回退：测试替身、外部注入的客户端工厂
        # 常常只接受三要素。其它 TypeError（factory 内部炸的）必须原样抛出，别被吞掉。
        if "http_client" not in str(exc) or "unexpected keyword" not in str(exc):
            raise
        client = client_factory(**kwargs)
    return client, cfg["model"]
