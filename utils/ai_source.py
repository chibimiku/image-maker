# -*- coding: utf-8 -*-
"""分析 JSON 的 ``ai_source`` 标注。

标注的是成图工作流里**首图**所用的 AI 通道：

- ``gemini`` / Nano Banana → ``Gemini``
- ``gpt-image``（含 gpt / ChatGPT Images / DALL·E）→ ``ChatGPT``
- ``seedream``、``seedream-gemini``（Seedream 首图 → Gemini 重画）→ ``Seedream``
- ``minimax-h3`` / Hailuo → ``MiniMax``
- ``moss-image`` → ``MOSS``
- ``novelai`` / ``nai-diffusion`` → ``NovelAI``

未知通道返回空串，不编造来源。
"""

from __future__ import annotations

import re

# 按名称里的阶段顺序匹配，允许厂商前缀、模型版本和站点后缀。
_FAMILIES = {
    "seedream": "Seedream",
    "gpt": "ChatGPT",
    "chatgpt": "ChatGPT",
    "dalle": "ChatGPT",
    "gemini": "Gemini",
    "nanobanana": "Gemini",
    "minimax": "MiniMax",
    "hailuo": "MiniMax",
    "moss": "MOSS",
    "novelai": "NovelAI",
    "nai": "NovelAI",
}
_FAMILY = re.compile(
    r"(?<![a-z0-9])(seedream|chatgpt|gpt|dall[\s·-]?e|gemini|nano[\s-]?banana|minimax|hailuo|moss|novel[\s-]?ai|nai)(?![a-z])"
)


def ai_source_for_channel(channel) -> str:
    """识别首图通道，未知通道留空。"""
    key = str(channel or "").strip().lower().replace("_", "-")
    match = _FAMILY.search(key)
    if not match:
        return ""
    return _FAMILIES[re.sub(r"[\s·-]", "", match.group())]


def ai_source_for_generation(*, channel="", model_name="", api_type="") -> str:
    """显式生图通道优先，再查模型名和 API 节点。"""
    return (ai_source_for_channel(channel) or ai_source_for_channel(model_name)
            or ai_source_for_channel(api_type))
