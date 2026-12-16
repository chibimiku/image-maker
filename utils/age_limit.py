# -*- coding: utf-8 -*-
"""分析结果的内容分级字段 ``age_limit``（all / r-15 / r-18 / r-18g）。

分级口径（2026-12-16）：没有直接露出性器官、且没有明确性行为的内容最高只判
r-15——包括可见内衣（文胸、内裤等）、可见胸部或臀部、强烈性暗示姿势/表情/取景、
轻度非血腥暴力。仅露肩、锁骨、外衣滑落、暗示性姿势/表情/取景或泳装外穿而
无内衣/裸露时，仍判 all。

r-18 只用于直接露出性器官或明确性行为；r-18g 用于猎奇/血腥或性内容伴随血腥暴力。

分析链（Step 1 观察 → Step 2 编辑 → Step 3~5 修补）每一步的 JSON 都要带这个字段：
Step 1 由视觉模型判定，Step 2 沿用并在必要时修正，Step 3/4/5 只保留不重算。
这里的职责只有两件事：把模型给的写法归一化成四个合法值之一，以及在字段缺失时兜底，
保证任何一条分析流程最终落盘的 JSON 都带 ``age_limit``。
"""
import re

AGE_LIMIT_FIELD = "age_limit"
AGE_LIMIT_LEVELS = ("all", "r-15", "r-18", "r-18g")
AGE_LIMIT_DEFAULT = "all"

AGE_LIMIT_LABELS = {
    "all": "全年龄（all）",
    "r-15": "R-15（非露骨上限：内衣/胸部/臀部可见或强烈性暗示）",
    "r-18": "R-18（直接露出性器官或明确性行为）",
    "r-18g": "R-18G（猎奇/重度暴力）",
}

# 键是「去空格、去下划线、转小写」之后的形式；保留连字符写法，也收纯数字写法。
_ALIASES = {
    "all": "all", "allages": "all", "all-age": "all", "allage": "all",
    "everyone": "all", "general": "all", "safe": "all", "g": "all",
    "全年龄": "all", "全年齢": "all", "一般": "all", "全年龄向": "all",
    "r-15": "r-15", "r15": "r-15", "15+": "r-15", "r-15+": "r-15",
    "r-18": "r-18", "r18": "r-18", "18+": "r-18", "nsfw": "r-18",
    "adult": "r-18", "explicit": "r-18",
    "r-18g": "r-18g", "r18g": "r-18g", "18g": "r-18g", "guro": "r-18g",
}

# 模型偶尔会写「R-18（露骨）」这类带说明的串，按最长前缀优先匹配。
_PREFIXES = (
    ("r-18g", "r-18g"), ("r18g", "r-18g"), ("18g", "r-18g"), ("r-18-g", "r-18g"),
    ("r-18", "r-18"), ("r18", "r-18"),
    ("r-15", "r-15"), ("r15", "r-15"),
    ("all", "all"),
)


def normalize_age_limit(value, default=""):
    """把一个写法归一化成 ``all | r-15 | r-18 | r-18g``。

    认不出来（或空值）时返回 ``default``；调用方再决定兜底成什么。
    """
    fallback = str(default or "").strip()
    text = str(value or "").strip()
    if not text:
        return fallback
    compact = re.sub(r"[\s_]+", "", text.lower()).replace("＋", "+")
    if compact in _ALIASES:
        return _ALIASES[compact]
    for prefix, level in _PREFIXES:
        if compact.startswith(prefix):
            return level
    return fallback


def ensure_age_limit(payload, default=AGE_LIMIT_DEFAULT):
    """就地补一个合法 ``age_limit``，返回同一个 dict（非 dict 原样返回）。"""
    if not isinstance(payload, dict):
        return payload
    level = normalize_age_limit(payload.get(AGE_LIMIT_FIELD), default="")
    payload[AGE_LIMIT_FIELD] = level or str(default or AGE_LIMIT_DEFAULT)
    return payload


def describe_age_limit(value):
    """给日志/界面用的一行说明（未知写法原样回显）。"""
    level = normalize_age_limit(value, default="")
    return AGE_LIMIT_LABELS.get(level, str(value or "").strip() or AGE_LIMIT_DEFAULT)
