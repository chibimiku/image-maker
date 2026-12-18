#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Build Nano Banana 3 job plans for an adventure card set (character x scene x monster).

Usage (from the image-maker repo root):
    .\\.venv\\Scripts\\python.exe skills\\adventure-scene-cards\\scripts\\plan_adventure.py --spec <OUT>/spec.json

Writes:
    <OUT>/jobs/all_jobs.json
    <OUT>/jobs/worker_0.json ... worker_N.json
    <OUT>/catalog.json
    <OUT>/spec.json  (copy of the input spec)
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import datetime
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
STATE_PREFIX = {
    "explore": "explore",
    "encounter": "encounter",
    "defeat": "defeated",
    "aftermath": "aftermath",
    "aftermath_corner": "aftermath_corner",
}
DEFAULT_STATES = ["explore", "encounter", "defeat"]
ALLOWED_STATES = tuple(STATE_PREFIX)
ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]*$")

STYLE_LINE = (
    "The following images are style references only: use them for line quality, eye rendering, glossy grouped hair, "
    "layered colouring, highlights and overall rendering; do not copy the style-reference character's face, hair, "
    "clothing, or pose."
)
DEFAULT_TITLES = {
    "explore": "Dark-fantasy adventure story card — exploration moment.",
    "encounter": "Dark-fantasy adventure story card — monster encounter.",
    "defeat": "Dark-fantasy adventure story card — the character has been defeated by the monster.",
    "aftermath": "Dark-fantasy adventure story card — BAD ENDING after-story, the prisoner in the nest.",
    "aftermath_corner": "Dark-fantasy adventure story card — BAD ENDING after-story, sitting in the corner like a prisoner.",
}
DEFAULT_FRAMING = {
    "explore": (
        "She is alone, fully visible in the middle ground, with the environment receding into darkness behind her. "
        "Dramatic atmospheric lighting from the scene's own light sources, deep shadows, rich jewel-tone colours."
    ),
    "encounter": (
        "Dynamic confrontation composition: the character and the monster both clearly in frame, the monster looming "
        "from one side or above, camera slightly low, dramatic backlighting and rim light, dust and debris in the air."
    ),
    "defeat": (
        "Dramatic defeat composition: the character is down or held in the foreground, the monster dominant above or "
        "around her, low camera angle, tense chiaroscuro lighting, torn fabric and small wounds visible."
    ),
    "aftermath": (
        "Aftermath composition: the defeated character is captured and restrained in the foreground, head lowered, "
        "the dark nest cavern around her, quiet oppressive lighting, slime and residue on her clothes and hair, "
        "she looks like a prisoner."
    ),
    "aftermath_corner": (
        "Quiet corner composition: the captured character sits in a corner of the dark nest cavern with her back against "
        "the rough stone wall where two walls meet, knees drawn up or legs folded to one side, head lowered, small and "
        "subdued against the cave walls like a prisoner."
    ),
}
DEFAULT_TAIL = (
    "\n\nVertical {aspect} {genre} storytelling card illustration, one coherent scene with one character, "
    "with the chosen art style applied consistently. "
    "No text, no watermark, no border, no frame, no collage, no extra characters."
)


def cap_first(text: str) -> str:
    return text[:1].upper() + text[1:]


def _resolve_repo_path(value: str) -> Path:
    p = Path(value)
    return p if p.is_absolute() else (REPO / p)


def _posix_ref(value: str) -> str:
    p = Path(value)
    return p.as_posix() if p.is_absolute() else Path(value).as_posix()


def _check_id(value, what: str) -> str:
    if not isinstance(value, str) or not ID_RE.fullmatch(value):
        raise ValueError(f"{what} id 非法（小写字母/数字/-/_）: {value!r}")
    if "__" in value:
        raise ValueError(f"{what} id 不能含 '__': {value!r}")
    return value


def validate_spec(spec) -> None:
    if not isinstance(spec, dict):
        raise ValueError("spec 必须是一个 JSON 对象")
    missing = [k for k in ("output_root", "style", "characters", "scenes") if k not in spec]
    if missing:
        raise ValueError(
            "spec 缺少字段: "
            + ", ".join(missing)
            + "。按 skill 规则，画风 / 场景 / 怪物定义 / 输出目录缺失时必须先询问用户。"
        )
    if not isinstance(spec["output_root"], str) or not spec["output_root"].strip():
        raise ValueError("output_root 必须是非空字符串")
    if not isinstance(spec["style"], str):
        raise ValueError("style 必须是字符串（无预设时写空字符串 ''）")
    states = spec.get("states", DEFAULT_STATES)
    if not isinstance(states, list) or not states:
        raise ValueError("states 必须是非空数组")
    for s in states:
        if s not in ALLOWED_STATES:
            raise ValueError(f"未知状态 {s!r}；只支持 {ALLOWED_STATES}")

    chars = spec["characters"]
    if not isinstance(chars, list) or not chars:
        raise ValueError("characters 必须是非空数组")
    char_ids: list[str] = []
    for idx, c in enumerate(chars):
        if not isinstance(c, dict):
            raise ValueError(f"characters[{idx}] 必须是对象")
        for k in ("id", "ref", "label", "desc", "eye_lock", "weapon", "damage"):
            if k not in c or not isinstance(c[k], str) or not c[k].strip():
                raise ValueError(f"characters[{idx}] 缺少非空字符串字段 {k}")
        cid = _check_id(c["id"], "character")
        if cid in char_ids:
            raise ValueError(f"character id 重复: {cid}")
        char_ids.append(cid)
        if not _resolve_repo_path(c["ref"]).exists():
            raise FileNotFoundError(f"character {cid} 的 ref 不存在: {c['ref']}（相对仓库根 {REPO}）")

    scenes = spec["scenes"]
    if not isinstance(scenes, list) or not scenes:
        raise ValueError("scenes 必须是非空数组")
    scene_ids: list[str] = []
    for sidx, sc in enumerate(scenes):
        if not isinstance(sc, dict):
            raise ValueError(f"scenes[{sidx}] 必须是对象")
        for k in ("id", "desc"):
            if k not in sc or not isinstance(sc[k], str) or not sc[k].strip():
                raise ValueError(f"scenes[{sidx}] 缺少非空字符串字段 {k}")
        sid = _check_id(sc["id"], "scene")
        if sid in scene_ids:
            raise ValueError(f"scene id 重复: {sid}")
        scene_ids.append(sid)

        # Optional per-scene cast: when given, only these characters get cards for this scene.
        if "characters" in sc:
            sc_chars = sc["characters"]
            if not isinstance(sc_chars, list) or not sc_chars or not all(isinstance(x, str) for x in sc_chars):
                raise ValueError(f"scene {sid} 的 characters 必须是非空角色 id 数组")
            unknown = [x for x in sc_chars if x not in char_ids]
            if unknown:
                raise ValueError(f"scene {sid} 的 characters 含未知角色: {unknown}")
            scene_chars = sc_chars
        else:
            scene_chars = char_ids

        if "explore" in states:
            ex = sc.get("explore")
            if isinstance(ex, str):
                if not ex.strip():
                    raise ValueError(f"scene {sid} 的 explore 文本为空")
            elif isinstance(ex, dict):
                lacking = [cid for cid in scene_chars if cid not in ex and "default" not in ex]
                if lacking:
                    raise ValueError(f"scene {sid} 的 explore 缺少角色动作: {lacking}（可补 default）")
            else:
                raise ValueError(f"scene {sid} 缺少 explore（字符串或角色映射）")

        mons = sc.get("monsters")
        if not isinstance(mons, list):
            raise ValueError(f"scene {sid} 缺少 monsters 数组")
        needs_monsters = any(s in states for s in ("encounter", "defeat", "aftermath", "aftermath_corner"))
        if needs_monsters and not mons:
            raise ValueError(f"scene {sid} 在 states 包含遭遇/被击败时必须至少提供 1 种怪物")
        mids: set[str] = set()
        for midx, m in enumerate(mons):
            if not isinstance(m, dict):
                raise ValueError(f"scene {sid} monsters[{midx}] 必须是对象")
            mid = _check_id(m.get("id"), "monster")
            if mid in mids:
                raise ValueError(f"scene {sid} 的 monster id 重复: {mid}")
            mids.add(mid)
            if not isinstance(m.get("desc"), str) or not m["desc"].strip():
                raise ValueError(f"monster {sid}/{mid} 缺少 desc")
            for st in ("encounter", "defeat"):
                if st in states and (not isinstance(m.get(st), str) or not m[st].strip()):
                    raise ValueError(f"monster {sid}/{mid} 缺少 {st} 文本")
            for st in ("aftermath", "aftermath_corner"):
                if st in states and st in m and (not isinstance(m[st], str) or not m[st].strip()):
                    raise ValueError(f"monster {sid}/{mid} 的 {st} 必须是非空字符串（不需要可省略该字段）")

    for key in ("framing", "titles"):
        val = spec.get(key)
        if val is not None and not isinstance(val, dict):
            raise ValueError(f"{key} 必须是对象（可选）")
    if isinstance(spec.get("workers"), int) and spec["workers"] < 1:
        raise ValueError("workers 必须 >= 1")


def build_prompt(char: dict, scene: dict, monster: dict | None, state: str, spec: dict,
                 titles: dict, framing: dict, tail: str) -> str:
    style_clause = STYLE_LINE if spec["style"] else ""
    header = (
        f"Image 1 is the character reference sheet for {char['label']}. "
        "Use Image 1 ONLY for her identity: face, hair, eye colour, ears, body type and her exact outfit; "
        "do not copy the sheet layout, poses, number of figures, or plain background. "
        + (style_clause + " " if style_clause else "")
        + "\n\n"
    )
    if state == "explore":
        ex = scene["explore"]
        action = ex if isinstance(ex, str) else ex.get(char["id"], ex.get("default", ""))
        body = (
            f"{titles['explore']}\n\n"
            f"Scene: {scene['desc']}\n\n"
            f"{cap_first(char['desc'])}. {char['eye_lock']} {action}\n\n"
            f"{framing['explore']}"
        )
    else:
        assert monster is not None
        raw = monster[state].replace("{weapon}", char["weapon"]).replace("{damage}", char["damage"])
        body = (
            f"{titles[state]}\n\n"
            f"Scene: {scene['desc']}\n\n"
            f"Monster: {monster['desc']}.\n\n"
            f"{cap_first(char['desc'])}. {char['eye_lock']} {raw}\n\n"
            f"{framing[state]}"
        )
    return header + body + tail


def main(argv=None) -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass
    parser = argparse.ArgumentParser(description="Build adventure card plans from spec.json")
    parser.add_argument("--spec", required=True, type=Path, help="path to spec.json (UTF-8)")
    args = parser.parse_args(argv)

    spec_path = args.spec if args.spec.is_absolute() else (REPO / args.spec)
    if not spec_path.exists():
        print(f"spec not found: {spec_path}", file=sys.stderr)
        return 2
    try:
        spec = json.loads(spec_path.read_text(encoding="utf-8-sig"))
        validate_spec(spec)
    except (ValueError, FileNotFoundError, json.JSONDecodeError) as exc:
        print(f"spec validation failed: {exc}", file=sys.stderr)
        return 2

    states = spec.get("states", DEFAULT_STATES)
    titles = dict(DEFAULT_TITLES)
    titles.update(spec.get("titles") or {})
    framing = dict(DEFAULT_FRAMING)
    framing.update(spec.get("framing") or {})
    genre = spec.get("genre") or "dark-fantasy"
    aspect = spec.get("aspect_ratio") or "2:3"
    resolution = (spec.get("resolution") or "2K").upper()
    model = spec.get("model") or "gemini-nano-banana-3"
    workers = int(spec.get("workers") or 4)
    tail_raw = spec.get("prompt_tail") if isinstance(spec.get("prompt_tail"), str) and spec["prompt_tail"].strip() else DEFAULT_TAIL
    tail = tail_raw.replace("{aspect}", aspect).replace("{genre}", genre)

    root_abs = _resolve_repo_path(spec["output_root"]).resolve()
    try:
        root_posix = root_abs.relative_to(REPO.resolve()).as_posix()
    except ValueError:
        root_posix = root_abs.as_posix()

    jobs: list[dict] = []
    for char in spec["characters"]:
        cid = char["id"]
        for scene in spec["scenes"]:
            if scene.get("characters") and cid not in scene["characters"]:
                continue
            sid = scene["id"]
            if "explore" in states:
                jobs.append({
                    "id": f"{cid}__{sid}__explore",
                    "style": spec["style"],
                    "model": model,
                    "images": [_posix_ref(char["ref"])],
                    "aspect_ratio": aspect,
                    "resolution": resolution,
                    "output_dir": f"{root_posix}/{cid}/{sid}/00_explore",
                    "prefix": "explore",
                    "prompt": build_prompt(char, scene, None, "explore", spec, titles, framing, tail),
                })
            for monster in scene.get("monsters", []):
                for state in ("encounter", "defeat", "aftermath", "aftermath_corner"):
                    if state not in states:
                        continue
                    if state in ("aftermath", "aftermath_corner") and not (
                        isinstance(monster.get(state), str) and monster[state].strip()
                    ):
                        continue
                    jobs.append({
                        "id": f"{cid}__{sid}__{monster['id']}__{state}",
                        "style": spec["style"],
                        "model": model,
                        "images": [_posix_ref(char["ref"])],
                        "aspect_ratio": aspect,
                        "resolution": resolution,
                        "output_dir": f"{root_posix}/{cid}/{sid}/{monster['id']}",
                        "prefix": STATE_PREFIX[state],
                        "prompt": build_prompt(char, scene, monster, state, spec, titles, framing, tail),
                    })

    jobs_dir = root_abs / "jobs"
    jobs_dir.mkdir(parents=True, exist_ok=True)
    (jobs_dir / "all_jobs.json").write_text(json.dumps(jobs, ensure_ascii=False, indent=1), encoding="utf-8")
    for old in jobs_dir.glob("worker_*.json"):
        old.unlink()
    for i in range(workers):
        part = jobs[i::workers]
        (jobs_dir / f"worker_{i}.json").write_text(json.dumps(part, ensure_ascii=False, indent=1), encoding="utf-8")

    catalog = {
        "schema": "adventure-cards-catalog/v1",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "title": spec.get("title") or root_abs.name,
        "output_root": root_posix,
        "model": model,
        "style": spec["style"],
        "aspect_ratio": aspect,
        "resolution": resolution,
        "genre": genre,
        "states": states,
        "workers": workers,
        "total_jobs": len(jobs),
        "characters": {
            c["id"]: {"name": c.get("name_zh") or c.get("name") or c["id"], "label": c["label"]}
            for c in spec["characters"]
        },
        "scenes": {
            sc["id"]: {
                "name": sc.get("name_zh") or sc.get("name") or sc["id"],
                "source": sc.get("source", ""),
                "monsters": {
                    m["id"]: {"name": m.get("name_zh") or m.get("name") or m["id"]}
                    for m in sc.get("monsters", [])
                },
            }
            for sc in spec["scenes"]
        },
        "scene_sources": {
            sc["id"]: sc["source"] for sc in spec["scenes"] if sc.get("source")
        },
    }
    (root_abs / "catalog.json").write_text(json.dumps(catalog, ensure_ascii=False, indent=1), encoding="utf-8")
    (root_abs / "spec.json").write_text(json.dumps(spec, ensure_ascii=False, indent=1), encoding="utf-8")

    print(f"output_root={root_posix}")
    print(f"characters={len(spec['characters'])} scenes={len(spec['scenes'])} "
          f"monsters={sum(len(s.get('monsters', [])) for s in spec['scenes'])} states={states}")
    print(f"jobs={len(jobs)} workers={workers} -> " + ", ".join(
        f"worker_{i}={len(jobs[i::workers])}" for i in range(workers)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
