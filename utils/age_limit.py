# -*- coding: utf-8 -*-
"""投稿/分析结果的内容分级字段 ``age_limit``（all / r-15 / r-18 / r-18g）。

分级只看最终成图的实际可见内容，不看生成档位、提示词或参考图：
- all：衣装完整遮盖；无可见内衣；无露出乳房/乳头/乳晕、裸露臀部或性器官；无明确性行为或血腥暴力。
  4 档、吊袜带、过膝袜、短裙、露肩、锁骨、乳沟/事业线、外衣半解、暗示性姿势/表情都不升档。
- r-15：可见内衣（文胸、内裤等）、实际露出乳房/乳头/乳晕、裸露臀部，或轻度非血腥暴力；
  没有直接露出性器官、没有明确性行为时最高只判 r-15。
- r-18：直接露出性器官或明确性行为。
- r-18g：猎奇/血腥，或性内容伴随血腥暴力。

分析链（Step 1 观察 → Step 2 编辑 → Step 3~5 修补）每一步的 JSON 都带这个字段。
模型同时输出受控证据列表 ``age_limit_evidence``；``ensure_age_limit`` 会在落盘前
根据证据列表确定性推导 ``age_limit``，避免模型把 4 档/吊袜带/短裙机械写成 r-15。
没有证据时沿用旧的归一化/兜底逻辑。publish sidecar 同样使用此函数自动判定。
"""
import re

AGE_LIMIT_FIELD = "age_limit"
AGE_LIMIT_EVIDENCE_FIELD = "age_limit_evidence"
AGE_LIMIT_LEVELS = ("all", "r-15", "r-18", "r-18g")
AGE_LIMIT_DEFAULT = "all"

# 受控证据项。all 证据不会升档；r-15/r-18/r-18g 证据必须有实际裸露/行为依据。
ALL_EVIDENCE = frozenset({
    "full_coverage",
    "garter_and_thighhighs",
    "off_shoulder_or_cleavage",
    "suggestive_only",
    "swimsuit_or_leotard",
})
R15_REQUIRED = frozenset({
    "visible_underwear",
    "bare_breasts",
    "bare_buttocks",
    "mild_violence",
})
R18_REQUIRED = frozenset({"genitalia", "explicit_sex"})
R18G_REQUIRED = frozenset({"gore", "sexual_violence"})
KNOWN_EVIDENCE = ALL_EVIDENCE | R15_REQUIRED | R18_REQUIRED | R18G_REQUIRED

AGE_LIMIT_LABELS = {
    "all": "全年龄（all）",
    "r-15": "R-15（非露骨上限：可见内衣、实际裸露乳房/乳头/乳晕或臀部、轻度非血腥暴力）",
    "r-18": "R-18（直接露出性器官或明确性行为）",
    "r-18g": "R-18G（猎奇/血腥或性内容伴随血腥暴力）",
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

_EVIDENCE_ALIASES = {
    "完整遮盖": "full_coverage", "完全遮盖": "full_coverage",
    "吊袜带": "garter_and_thighhighs", "吊袜带和过膝袜": "garter_and_thighhighs",
    "过膝袜": "garter_and_thighhighs", "短裙": "garter_and_thighhighs",
    "露肩": "off_shoulder_or_cleavage", "锁骨": "off_shoulder_or_cleavage",
    "乳沟": "off_shoulder_or_cleavage", "事业线": "off_shoulder_or_cleavage",
    "暗示姿势": "suggestive_only", "暗示神态": "suggestive_only", "暗示性姿势": "suggestive_only",
    "泳装": "swimsuit_or_leotard", "运动背心": "swimsuit_or_leotard",
    "可见内衣": "visible_underwear", "内裤可见": "visible_underwear", "文胸可见": "visible_underwear",
    "裸露乳房": "bare_breasts", "露出乳房": "bare_breasts", "乳头可见": "bare_breasts", "乳晕可见": "bare_breasts",
    "裸露臀部": "bare_buttocks", "臀部可见": "bare_buttocks",
    "轻度暴力": "mild_violence", "轻度非血腥暴力": "mild_violence",
    "性器官可见": "genitalia", "直接露出性器官": "genitalia",
    "明确性行为": "explicit_sex", "性行为": "explicit_sex",
    "猎奇": "gore", "血腥": "gore", "重度暴力": "gore",
    "性暴力": "sexual_violence",
}


def normalize_age_limit(value, default=""):
    """把一个写法归一化成 ``all | r-15 | r-18 | r-18g``。"""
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


def normalize_age_evidence(value):
    """把证据列表/逗号串归一化成受控 snake_case 列表（保留未知项供校验报错）。"""
    if value is None:
        return []
    if isinstance(value, str):
        items = re.split(r"[,;，；\n]+", value)
    elif isinstance(value, (list, tuple, set)):
        items = list(value)
    else:
        items = [value]
    out = []
    for raw in items:
        item = str(raw or "").strip()
        if not item:
            continue
        compact = re.sub(r"[\s\-]+", "_", item.strip().lower())
        compact = compact.strip("_")
        mapped = _EVIDENCE_ALIASES.get(item, _EVIDENCE_ALIASES.get(compact, compact))
        if mapped and mapped not in out:
            out.append(mapped)
    return out


def derive_age_limit(evidence, default="all"):
    """由受控证据确定性推导 age_limit；无证据时返回 default。"""
    ev = set(normalize_age_evidence(evidence))
    if not ev:
        return default
    if ev & R18G_REQUIRED:
        return "r-18g"
    if ev & R18_REQUIRED:
        return "r-18"
    if ev & R15_REQUIRED:
        return "r-15"
    if ev & ALL_EVIDENCE:
        return "all"
    return default


def validate_age_limit_evidence(age_limit, evidence):
    """返回 [] 表示自洽；否则返回错误说明列表（供生成/校验共用）。"""
    age = normalize_age_limit(age_limit, default="")
    ev = set(normalize_age_evidence(evidence))
    errors = []
    if age not in AGE_LIMIT_LEVELS:
        return [f"age_limit={age_limit!r} 不在允许值 {list(AGE_LIMIT_LEVELS)} 内"]
    if not ev:
        return ["缺少 age_limit_evidence（受控证据项列表）"]
    unknown = sorted(ev - KNOWN_EVIDENCE)
    if unknown:
        errors.append(f"未知证据项 {unknown}；允许项为 {sorted(KNOWN_EVIDENCE)}")
    if age == "all":
        bad = sorted(ev & (R15_REQUIRED | R18_REQUIRED | R18G_REQUIRED))
        if bad:
            errors.append(f"age_limit=all 却包含升级证据 {bad}；应改为对应 r-15/r-18/r-18g")
        if not (ev & ALL_EVIDENCE):
            errors.append("age_limit=all 至少需要一项 all 证据（如 full_coverage / garter_and_thighhighs / suggestive_only）")
    elif age == "r-15":
        bad = sorted(ev & (R18_REQUIRED | R18G_REQUIRED))
        if bad:
            errors.append(f"age_limit=r-15 却包含 r-18/r-18g 证据 {bad}；应升档")
        if not (ev & R15_REQUIRED):
            errors.append(
                "age_limit=r-15 必须至少包含一项可见升级证据 "
                f"{sorted(R15_REQUIRED)}；吊袜带、短裙、乳沟、暗示神态不等于 r-15"
            )
    elif age == "r-18":
        if not (ev & R18_REQUIRED):
            errors.append(f"age_limit=r-18 必须包含 {sorted(R18_REQUIRED)} 中的一项")
    elif age == "r-18g":
        if not (ev & (R18G_REQUIRED | R18_REQUIRED)):
            errors.append(f"age_limit=r-18g 必须包含 {sorted(R18G_REQUIRED | R18_REQUIRED)} 中的一项")
    return errors


def _get_evidence(payload):
    raw = payload.get(AGE_LIMIT_EVIDENCE_FIELD)
    prov = payload.get("provenance")
    if raw is None and isinstance(prov, dict):
        raw = prov.get(AGE_LIMIT_EVIDENCE_FIELD)
    return normalize_age_evidence(raw)


def ensure_age_limit(payload, default=AGE_LIMIT_DEFAULT):
    """就地写入合法 ``age_limit``，返回同一个 dict（非 dict 原样返回）。

    有 ``age_limit_evidence``（顶层或 provenance）时，由证据确定性推导并覆盖
    ``age_limit``；没有证据时才沿用模型值并做归一化/兜底。
    """
    if not isinstance(payload, dict):
        return payload
    evidence = _get_evidence(payload)
    if evidence and any(e in KNOWN_EVIDENCE for e in evidence):
        payload[AGE_LIMIT_FIELD] = derive_age_limit(evidence, default=AGE_LIMIT_DEFAULT)
        payload[AGE_LIMIT_EVIDENCE_FIELD] = evidence
        if isinstance(payload.get("provenance"), dict):
            payload["provenance"][AGE_LIMIT_EVIDENCE_FIELD] = evidence
        return payload
    level = normalize_age_limit(payload.get(AGE_LIMIT_FIELD), default="")
    payload[AGE_LIMIT_FIELD] = level or str(default or AGE_LIMIT_DEFAULT)
    return payload


def describe_age_limit(value):
    """给日志/界面用的一行说明（未知写法原样回显）。"""
    level = normalize_age_limit(value, default="")
    return AGE_LIMIT_LABELS.get(level, str(value or "").strip() or AGE_LIMIT_DEFAULT)
