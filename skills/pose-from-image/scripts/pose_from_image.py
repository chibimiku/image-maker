#!/usr/bin/env python3
"""输入参考图 → 白模线稿 + 灰度深度图 姿势参考（2 栏拼版）。

Subcommands: prepare / generate / split / install / qa

Run from the Image Maker repo root (or set IMAGE_MAKER_ROOT).
Examples:
  python skills/pose-from-image/scripts/pose_from_image.py prepare \
    --dataset submodules/image-maker-reference/datasets/people/bitch_pose.json \
    --category bitch_pose --workspace data/20261221/pose-from-image/bitch
  python skills/pose-from-image/scripts/pose_from_image.py generate --workspace <ws>
  python skills/pose-from-image/scripts/pose_from_image.py split --workspace <ws>
  python skills/pose-from-image/scripts/pose_from_image.py qa --workspace <ws>
  python skills/pose-from-image/scripts/pose_from_image.py install --workspace <ws>
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image

SKILL_DIR = Path(__file__).resolve().parent.parent
DEFAULT_PROMPT = SKILL_DIR / "references" / "sheet_prompt.md"
DEFAULT_STYLE_REF = SKILL_DIR / "references" / "style_ref_lineart.png"
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
CATALOG_KEYS = [
    "id", "体系", "姿势编号", "分组", "分类", "姿势名称", "角度",
    "缩略图", "原图", "深度图", "检索", "标签", "英文", "说明",
    "来源", "生成日期", "源ID", "源图", "原帖",
]


def find_repo_root() -> Path:
    env = os.environ.get("IMAGE_MAKER_ROOT", "").strip()
    candidates = []
    if env:
        candidates.append(Path(env))
    candidates.append(Path.cwd())
    candidates.extend(SKILL_DIR.parents)
    for c in candidates:
        try:
            c = c.resolve()
        except OSError:
            continue
        if (c / "tools" / "nano_banana_gen.py").is_file() and (c / "submodules" / "image-maker-poses").is_dir():
            return c
    return Path.cwd().resolve()


ROOT = find_repo_root()
PY = ROOT / ".venv" / "Scripts" / "python.exe"
if not PY.is_file():
    PY = Path(sys.executable)
LIB_ROOT = ROOT / "submodules" / "image-maker-poses"
REF_ROOT = ROOT / "submodules" / "image-maker-reference"


# ---------------------------------------------------------------- helpers
def load_json(path: Path, default=None):
    if not path.is_file():
        return default
    return json.loads(path.read_text(encoding="utf-8-sig"))


def save_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


def slug(text: str) -> str:
    return re.sub(r"[^0-9A-Za-z]+", "_", str(text or "")).strip("_").lower()


def find_reference_root(dataset_path: Path) -> Path:
    for parent in dataset_path.resolve().parents:
        if (parent / "media").is_dir() and (parent / "datasets").is_dir():
            return parent
    return REF_ROOT


def rel_to_root(path: Path) -> str:
    try:
        return path.resolve().relative_to(ROOT).as_posix()
    except (ValueError, OSError):
        return str(path)


def save_png(src: Path, dst: Path) -> None:
    with Image.open(src) as im:
        dst.parent.mkdir(parents=True, exist_ok=True)
        im.convert("RGB").save(dst, "PNG")


def parse_json_output(text: str) -> dict:
    text = (text or "").strip()
    if not text:
        return {}
    try:
        data = json.loads(text)
        return data if isinstance(data, dict) else {}
    except Exception:
        pass
    for i in range(len(text) - 1, -1, -1):
        if text[i] == "{":
            try:
                data = json.loads(text[i:])
                if isinstance(data, dict):
                    return data
            except Exception:
                continue
    return {}


def run_tool(cmd: list[str], timeout: int) -> tuple[int, dict, str]:
    try:
        proc = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True,
                              encoding="utf-8", errors="replace", timeout=timeout)
    except subprocess.TimeoutExpired:
        return 124, {}, f"timeout after {timeout}s"
    except OSError as exc:
        return 127, {}, str(exc)
    return proc.returncode, parse_json_output(proc.stdout), (proc.stderr or "")[-2000:]


# ---------------------------------------------------------------- prepare
def cmd_prepare(args) -> int:
    ws = Path(args.workspace).resolve()
    lib_root = Path(args.lib_root).resolve() if args.lib_root else LIB_ROOT
    category = args.category
    prefix = args.id_prefix
    existing_ids, existing_sources = set(), set()
    existing_cat = load_json(lib_root / category / "catalog.json", []) or []
    for e in existing_cat:
        existing_ids.add(e.get("id"))
        if e.get("源ID"):
            existing_sources.add(e.get("源ID"))
        if e.get("源图"):
            existing_sources.add(e.get("源图"))

    jobs: list[dict] = []
    skipped: list[str] = []

    if args.dataset:
        ds_path = Path(args.dataset).resolve()
        data = load_json(ds_path, {})
        if not isinstance(data, dict) or not isinstance(data.get("groups"), list):
            raise SystemExit(f"not a reference dataset (no groups): {ds_path}")
        ref_root = Path(args.reference_root).resolve() if args.reference_root else find_reference_root(ds_path)
        kind = str(data.get("kind") or ds_path.stem)
        prefix = prefix or (kind[:-5] if kind.endswith("_pose") else slug(kind))
        system = args.system or str(data.get("title") or kind).title()
        for group in data["groups"]:
            gname = str(group.get("name") or "misc")
            gzh = str(group.get("zh") or gname)
            seq = 0
            for item in group.get("items", []):
                media = item.get("media") or []
                if not media or not media[0].get("path"):
                    continue
                src = ref_root / str(media[0]["path"])
                if not src.is_file():
                    print(f"[skip] missing source: {src}")
                    continue
                seq += 1
                jid = f"{prefix}_{slug(gname)}_P{seq:03d}"
                src_id = str(item.get("id") or "")
                src_rel = rel_to_root(src)
                if not args.force_include and (jid in existing_ids or src_id in existing_sources or src_rel in existing_sources):
                    skipped.append(jid)
                    continue
                jobs.append({
                    "id": jid,
                    "src": str(src),
                    "源图": src_rel,
                    "category": category,
                    "体系": system,
                    "姿势编号": f"P{seq:03d}",
                    "分组": gname,
                    "分类": gzh,
                    "姿势名称": str(item.get("zh") or item.get("tag") or jid),
                    "角度": args.angle or "正面",
                    "标签": list(item.get("prompt_tags") or []),
                    "英文": str(item.get("tag") or ""),
                    "说明": str(item.get("desc") or ""),
                    "源ID": src_id,
                    "原帖": str(item.get("source_url") or ""),
                })
    elif args.images:
        img_dir = Path(args.images).resolve()
        if not img_dir.is_dir():
            raise SystemExit(f"not a directory: {img_dir}")
        meta = load_json(Path(args.meta).resolve(), {}) if args.meta else {}
        if isinstance(meta, list):
            meta = {str(x.get("file") or x.get("src") or x.get("id")): x for x in meta if isinstance(x, dict)}
        files = sorted(p for p in img_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
        prefix = prefix or cat_slug(category)
        system = args.system or category.title()
        for idx, src in enumerate(files, 1):
            m = meta.get(src.name) or meta.get(src.stem) or {}
            jid = str(m.get("id") or f"{prefix}_P{idx:03d}")
            src_rel = rel_to_root(src)
            if not args.force_include and (jid in existing_ids or src_rel in existing_sources):
                skipped.append(jid)
                continue
            jobs.append({
                "id": jid,
                "src": str(src),
                "源图": src_rel,
                "category": category,
                "体系": m.get("体系") or system,
                "姿势编号": str(m.get("姿势编号") or f"P{idx:03d}"),
                "分组": str(m.get("分组") or ""),
                "分类": str(m.get("分类") or ""),
                "姿势名称": str(m.get("姿势名称") or src.stem),
                "角度": str(m.get("角度") or args.angle or "正面"),
                "标签": list(m.get("标签") or []),
                "英文": str(m.get("英文") or ""),
                "说明": str(m.get("说明") or ""),
                "源ID": str(m.get("源ID") or ""),
                "原帖": str(m.get("原帖") or ""),
            })
    else:
        raise SystemExit("prepare: give --dataset <reference dataset json> or --images <dir>")

    out = ws / "jobs.json"
    save_json(out, jobs)
    print(json.dumps({
        "workspace": str(ws), "jobs": len(jobs), "skipped_existing": len(skipped),
        "category": category, "jobs_file": str(out),
        "sample": jobs[0]["id"] if jobs else None,
    }, ensure_ascii=False, indent=1))
    return 0


def cat_slug(category: str) -> str:
    return slug(category).replace("_pose", "") or "pose"


# ---------------------------------------------------------------- generate
def build_prompt(template: str, job: dict) -> str:
    text = template
    reps = {
        "{id}": job.get("id", ""),
        "{说明}": job.get("说明") or job.get("姿势名称", ""),
        "{姿势名称}": job.get("姿势名称", ""),
        "{英文}": job.get("英文", ""),
        "{标签}": ", ".join(job.get("标签") or []),
        "{角度}": job.get("角度", ""),
    }
    for k, v in reps.items():
        text = text.replace(k, str(v))
    return text


def gen_with_nano(args, job: dict, prompt: str, style_ref: Path, sheets_dir: Path, prompts_dir: Path) -> tuple[bool, str]:
    src = Path(job["src"])
    cmd = [
        str(PY), str(ROOT / "tools" / "nano_banana_gen.py"),
        "--model", args.model,
        "--prompt", prompt,
        "--image", str(src),
        "--image", str(style_ref),
        "--resolution", args.resolution,
        "--aspect-ratio", args.aspect_ratio,
        "--output-dir", str(sheets_dir),
        "--prefix", job["id"],
        "--timeout", str(args.timeout),
        "--retry-limit", "0",
        "--json",
    ]
    rc, data, err = run_tool(cmd, args.timeout + 60)
    saved = data.get("saved_files") or []
    if rc != 0 or not saved:
        return False, (err or json.dumps(data, ensure_ascii=False))[-500:]
    save_png(Path(saved[-1]), sheets_dir / f"{job['id']}.png")
    return True, ""


def gen_with_seedream(args, job: dict, prompt: str, style_ref: Path, sheets_dir: Path) -> tuple[bool, str]:
    src = Path(job["src"])
    cmd = [
        str(PY), str(ROOT / "tools" / "seedream_gen.py"),
        "--prompt", prompt,
        "--image", str(src),
        "--image", str(style_ref),
        "--size", args.seedream_size,
    ]
    rc, data, err = run_tool(cmd, args.timeout + 30)
    saved = data.get("saved_files") or []
    if rc != 0 or not saved:
        return False, (err or json.dumps(data, ensure_ascii=False))[-500:]
    save_png(Path(saved[-1]), sheets_dir / f"{job['id']}.png")
    return True, ""


def cmd_generate(args) -> int:
    ws = Path(args.workspace).resolve()
    jobs = load_json(ws / "jobs.json")
    if not jobs:
        raise SystemExit(f"no jobs in {ws / 'jobs.json'}")
    template = Path(args.prompt_file).resolve().read_text(encoding="utf-8") if args.prompt_file else DEFAULT_PROMPT.read_text(encoding="utf-8")
    style_ref = Path(args.style_ref).resolve() if args.style_ref else DEFAULT_STYLE_REF
    if not style_ref.is_file():
        raise SystemExit(f"style reference missing: {style_ref}")
    sheets_dir = ws / "sheets"
    prompts_dir = ws / "prompts"
    sheets_dir.mkdir(parents=True, exist_ok=True)
    prompts_dir.mkdir(parents=True, exist_ok=True)
    only = {s.strip() for s in args.only.split(",") if s.strip()} if args.only else None
    done = 0
    for job in jobs:
        jid = job["id"]
        if only and jid not in only:
            continue
        sheet = sheets_dir / f"{jid}.png"
        if sheet.is_file() and not args.force:
            continue
        prompt = job.get("prompt") or build_prompt(template, job)
        (prompts_dir / f"{jid}.txt").write_text(prompt, encoding="utf-8")
        if args.dry_run:
            print(f"[dry-run] {jid}: nano -> {ROOT / 'tools' / 'nano_banana_gen.py'} (src={job['src']})")
            done += 1
            if args.limit and done >= args.limit:
                break
            continue
        ok, err = gen_with_nano(args, job, prompt, style_ref, Path(sheets_dir), prompts_dir)
        api = "Nano Banana 3"
        if not ok and not args.no_fallback:
            ok, err2 = gen_with_seedream(args, job, prompt, style_ref, Path(sheets_dir))
            api = "Seedream"
            if not ok:
                err = f"nano: {err} | seedream: {err2}"
        if ok:
            job.update({"sheet": str(sheet), "api": api, "status": "generated"})
            print(f"[ok] {jid} via {api}")
        else:
            job.update({"status": "error", "error": err})
            print(f"[fail] {jid}: {err[:300]}")
        save_json(ws / "jobs.json", jobs)
        done += 1
        if args.limit and done >= args.limit:
            break
    save_json(ws / "jobs.json", jobs)
    print(json.dumps({"jobs": len(jobs), "processed": done, "sheets": len(list(sheets_dir.glob('*.png')))}, ensure_ascii=False))
    return 0


# ---------------------------------------------------------------- split
def bbox_of(mask: np.ndarray):
    ys, xs = np.where(mask)
    if len(xs) == 0:
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def find_midline(arr: np.ndarray) -> tuple[int, float]:
    w = arr.shape[1]
    col_mean = arr.mean(axis=0).astype(float)
    lo, hi = int(w * 0.30), int(w * 0.70)
    seg = col_mean[lo:hi + 1]
    drops = seg[:-1] - seg[1:]
    i = int(np.argmax(drops))
    if drops[i] > 40:
        mid = lo + i + 1
        # 深度面板左缘常有 1–2 px 抗锯齿过渡列（均值 ~170），全部切进左栏会贴边挤进线稿；
        # 回退到紧邻的纯白列，保证左栏右边留白干净。
        while mid > lo + 1 and col_mean[mid - 1] < 235:
            mid -= 1
        return mid, float(drops[i])
    return w // 2, float(drops[i])


def frame_3x4(bbox, w: int, h: int, pad: float = 0.10):
    x0, y0, x1, y1 = bbox
    bw, bh = max(1, x1 - x0), max(1, y1 - y0)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    fh = max(bh * (1 + 2 * pad), bw * (1 + 2 * pad) * 4 / 3)
    fw = fh * 3 / 4
    if fw > w:
        fw, fh = float(w), w * 4 / 3
    if fh > h:
        fh, fw = float(h), h * 3 / 4
    fx0 = min(max(cx - fw / 2, 0), w - fw)
    fy0 = min(max(cy - fh / 2, 0), h - fh)
    return int(round(fx0)), int(round(fy0)), int(round(fx0 + fw)), int(round(fy0 + fh))


def pair_qa(img: Image.Image, dep: Image.Image) -> dict:
    im = np.array(img.convert("L"))
    dp = np.array(dep.convert("L"))
    h, w = dp.shape
    bh, bw = max(3, h // 50), max(3, w // 50)
    band = np.concatenate([dp[:bh].ravel(), dp[-bh:].ravel(), dp[:, :bw].ravel(), dp[:, -bw:].ravel()])
    white_frac = float((band > 235).mean())
    edge_mean = float(max(dp[0].mean(), dp[-1].mean(), dp[:, 0].mean(), dp[:, -1].mean()))
    dark = im < 200
    bb = bbox_of(dark)
    if bb:
        margins = (bb[0], bb[1], w - bb[2], h - bb[3])
    else:
        margins = (w, h, w, h)
    min_margin = int(min(margins))
    return {
        "size": [w, h],
        "depth_white_band_frac": round(white_frac, 5),
        "depth_edge_mean": round(edge_mean, 1),
        "content_margins_ltrb": [int(m) for m in margins],
        "min_margin_px": min_margin,
        "ok": bool(white_frac <= 0.01 and edge_mean <= 150 and min_margin >= 6),
    }


def split_sheet(path: Path, *, symmetric_panels=False) -> tuple[Image.Image, Image.Image, dict]:
    arr = np.array(Image.open(path).convert("L"))
    h, w = arr.shape
    mid, drop = find_midline(arr)
    left, right = arr[:, :mid], arr[:, mid:]
    # 右栏深度面板可能内缩在白色留白里：先裁出暗色面板（去掉白边与其抗锯齿亮边），
    # 再把左栏的取景框按归一化坐标映射到右面板上，保持同姿势同取景且 depth 四边无白边。
    rb = bbox_of(right < 235)
    if rb:
        ix = max(2, round(right.shape[1] * 0.004))
        iy = max(2, round(right.shape[0] * 0.004))
        px0 = min(rb[0] + ix, rb[2] - 1)
        px1 = max(rb[2] - ix, px0 + 1)
        py0 = min(rb[1] + iy, rb[3] - 1)
        py1 = max(rb[3] - iy, py0 + 1)
        right_panel = right[py0:py1, px0:px1]
    else:
        px0 = py0 = 0
        right_panel = right
    # 等大双栏都带外框时，左栏边界是深色面板关于整张图中线的镜像。
    left_x = left_y = 0
    rph, rpw = right_panel.shape
    right_x, right_y = px0, py0
    if symmetric_panels:
        left_x, left_y = w - mid - px0 - rpw, py0
        end = left_x + rpw
        if left_x < 0 or end > mid:
            raise ValueError(f"非对称拼版，不能镜像裁框: {path}")
        left = left[left_y:left_y + rph, left_x:end]
        # 面板可能接近方形。先等量扩边，避免强取 3:4 时把横向伸出的手脚裁断。
        border = round(max(rpw, rph) * 0.35)
        left = np.pad(left, border, constant_values=255)
        right_panel = np.pad(right_panel, border, mode="edge")
        left_x -= border
        left_y -= border
        right_x -= border
        right_y -= border
    lh, lw = left.shape
    ib = bbox_of(left < 200) or (0, 0, lw, lh)
    frame = frame_3x4(ib, lw, lh)
    rh, rw = right_panel.shape
    rbox = (
        min(rw - 1, int(round(frame[0] / lw * rw))),
        min(rh - 1, int(round(frame[1] / lh * rh))),
        max(1, min(rw, int(round(frame[2] / lw * rw)))),
        max(1, min(rh, int(round(frame[3] / lh * rh)))),
    )
    if rbox[2] - rbox[0] < 8 or rbox[3] - rbox[1] < 8:
        rbox = (0, 0, rw, rh)
    img = Image.fromarray(left).crop(frame).resize((900, 1200), Image.Resampling.LANCZOS)
    dep = Image.fromarray(right_panel).crop(rbox).resize((900, 1200), Image.Resampling.LANCZOS)
    info = {"sheet_size": [w, h], "midline": mid, "midline_drop": round(drop, 1),
            "left_frame": [frame[0] + left_x, frame[1] + left_y, frame[2] + left_x, frame[3] + left_y],
            "right_panel": [px0, py0, px0 + rpw, py0 + rph],
            "right_frame": [rbox[0] + right_x, rbox[1] + right_y, rbox[2] + right_x, rbox[3] + right_y]}
    return img, dep, info


def pad_pair(img: Image.Image, dep: Image.Image, scale: float) -> tuple[Image.Image, Image.Image]:
    """Shrink the split pair and pad it (white line-art / charcoal depth) so content clears the frame."""
    w, h = img.size
    nw, nh = max(8, int(round(w * scale))), max(8, int(round(h * scale)))
    lcanvas = Image.new("RGB", (w, h), (255, 255, 255))
    lcanvas.paste(img.resize((nw, nh), Image.Resampling.LANCZOS), ((w - nw) // 2, (h - nh) // 2))
    darr = np.array(dep.convert("L"))
    border = np.concatenate([darr[:8].ravel(), darr[-8:].ravel(), darr[:, :8].ravel(), darr[:, -8:].ravel()])
    dark = border[border < 110]
    bg = int(np.median(dark)) if dark.size else 24
    dcanvas = Image.new("L", (w, h), bg)
    dcanvas.paste(dep.convert("L").resize((nw, nh), Image.Resampling.LANCZOS), ((w - nw) // 2, (h - nh) // 2))
    return lcanvas, dcanvas


def cmd_split(args) -> int:
    ws = Path(args.workspace).resolve()
    jobs = load_json(ws / "jobs.json")
    if not jobs:
        raise SystemExit(f"no jobs in {ws / 'jobs.json'}")
    out_dir = ws / "split"
    out_dir.mkdir(parents=True, exist_ok=True)
    only = {s.strip() for s in args.only.split(",") if s.strip()} if args.only else None
    qa = load_json(ws / "qa.json", {}) or {}
    for job in jobs:
        jid = job["id"]
        if only and jid not in only:
            continue
        sheet = Path(job.get("sheet") or (ws / "sheets" / f"{jid}.png"))
        if not sheet.is_file():
            print(f"[skip] {jid}: no sheet")
            continue
        img, dep, info = split_sheet(sheet, symmetric_panels=args.symmetric_panels)
        q = pair_qa(img, dep)
        if not q["ok"]:
            for scale in (0.90, 0.84, 0.78):
                img2, dep2 = pad_pair(img, dep, scale)
                q2 = pair_qa(img2, dep2)
                if q2["ok"]:
                    img, dep, q = img2, dep2, q2
                    info["padded_scale"] = scale
                    break
        img.save(out_dir / f"{jid}.png", "PNG")
        dep.convert("L").save(out_dir / f"{jid}.webp", "WEBP", lossless=True)
        q.update(info)
        qa[jid] = q
        if not q["ok"]:
            print(f"[warn] {jid}: {json.dumps(q, ensure_ascii=False)}")
    save_json(ws / "qa.json", qa)
    n_ok = sum(bool(q.get("ok")) for q in qa.values())
    print(json.dumps({"split": len(qa), "qa_ok": n_ok, "qa_fail": len(qa) - n_ok, "dir": str(out_dir)}, ensure_ascii=False))
    return 0


# ---------------------------------------------------------------- install
def make_entry(job: dict, jid: str, today: str) -> dict:
    tags = list(job.get("标签") or [])
    fields = {
        "id": jid,
        "体系": job.get("体系") or "",
        "姿势编号": job.get("姿势编号") or "P001",
        "分组": job.get("分组") or "",
        "分类": job.get("分类") or "",
        "姿势名称": job.get("姿势名称") or jid,
        "角度": job.get("角度") or "正面",
        "缩略图": f"image/{jid}.png",
        "原图": f"image/{jid}.png",
        "深度图": f"depth/{jid}.webp",
    }
    search = " ".join(str(x) for x in [
        jid, fields["体系"], fields["分组"], fields["分类"], fields["姿势名称"],
        job.get("英文") or "", *tags, fields["角度"],
    ] if str(x).strip())
    fields.update({
        "检索": search,
        "标签": tags,
        "英文": job.get("英文") or "",
        "说明": job.get("说明") or "",
        "来源": job.get("api") or job.get("来源") or "",
        "生成日期": job.get("生成日期") or today,
        "源ID": job.get("源ID") or "",
        "源图": job.get("源图") or "",
        "原帖": job.get("原帖") or "",
    })
    return {k: fields[k] for k in CATALOG_KEYS}


def cmd_install(args) -> int:
    ws = Path(args.workspace).resolve()
    jobs = load_json(ws / "jobs.json")
    if not jobs:
        raise SystemExit(f"no jobs in {ws / 'jobs.json'}")
    lib_root = Path(args.lib_root).resolve() if args.lib_root else LIB_ROOT
    only = {s.strip() for s in args.only.split(",") if s.strip()} if args.only else None
    today = dt.date.today().isoformat()
    installed = skipped = 0
    by_cat: dict[str, int] = {}
    for job in jobs:
        jid = job["id"]
        if only and jid not in only:
            continue
        img_src = ws / "split" / f"{jid}.png"
        dep_src = ws / "split" / f"{jid}.webp"
        cat = job.get("category")
        if not cat or not img_src.is_file() or not dep_src.is_file():
            print(f"[skip] {jid}: missing split output or category")
            continue
        target = lib_root / cat
        cat_path = target / "catalog.json"
        catalog = load_json(cat_path, []) or []
        ids = {e.get("id"): i for i, e in enumerate(catalog) if isinstance(e, dict)}
        if jid in ids and not args.force:
            skipped += 1
            continue
        if args.dry_run:
            installed += 1
            by_cat[cat] = by_cat.get(cat, 0) + 1
            continue
        (target / "image").mkdir(parents=True, exist_ok=True)
        (target / "depth").mkdir(parents=True, exist_ok=True)
        save_png(img_src, target / "image" / f"{jid}.png")
        with Image.open(dep_src) as d:
            d.convert("L").save(target / "depth" / f"{jid}.webp", "WEBP", lossless=True)
        entry = make_entry(job, jid, today)
        if jid in ids:
            catalog[ids[jid]] = entry
        else:
            catalog.append(entry)
        save_json(cat_path, catalog)
        job["installed"] = True
        installed += 1
        by_cat[cat] = by_cat.get(cat, 0) + 1
    if not args.dry_run:
        save_json(ws / "jobs.json", jobs)
    print(json.dumps({
        "installed": installed, "skipped_existing": skipped, "by_category": by_cat,
        "reminder": "update submodules/image-maker-poses/INDEX.md (directory table, category table, counts)",
    }, ensure_ascii=False))
    return 0


# ---------------------------------------------------------------- qa
def cmd_qa(args) -> int:
    failures = []
    if args.workspace:
        ws = Path(args.workspace).resolve()
        qa = load_json(ws / "qa.json", {}) or {}
        if not qa:
            print(f"[warn] no qa.json in {ws}; run split first")
        for jid, q in qa.items():
            if not q.get("ok"):
                failures.append((jid, q))
        print(json.dumps({"checked": len(qa), "failures": len(failures)}, ensure_ascii=False))
        for jid, q in failures:
            print(f"[fail] {jid}: {json.dumps(q, ensure_ascii=False)}")
        return 1 if failures else 0
    if args.category:
        lib_root = Path(args.lib_root).resolve() if args.lib_root else LIB_ROOT
        cat = lib_root / args.category
        catalog = load_json(cat / "catalog.json", []) or []
        for e in catalog:
            jid = e.get("id")
            img_p = cat / str(e.get("原图") or "")
            dep_p = cat / str(e.get("深度图") or "")
            if not img_p.is_file() or not dep_p.is_file():
                failures.append((jid, "missing file"))
                continue
            with Image.open(img_p) as im, Image.open(dep_p) as dp:
                if im.size != (900, 1200) or dp.size != (900, 1200):
                    failures.append((jid, f"bad size {im.size} {dp.size}"))
                    continue
                q = pair_qa(im, dp.convert("RGB"))
            if not q["ok"]:
                failures.append((jid, q))
        print(json.dumps({"category": args.category, "checked": len(catalog), "failures": len(failures)}, ensure_ascii=False))
        for jid, why in failures[:20]:
            print(f"[fail] {jid}: {why}")
        return 1 if failures else 0
    raise SystemExit("qa: give --workspace <dir> or --category <pose category>")


# ---------------------------------------------------------------- main
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="输入参考图 → 白模线稿 + 灰度深度图 姿势参考")
    sub = p.add_subparsers(dest="cmd", required=True)

    sp = sub.add_parser("prepare", help="从参考数据集或图片目录生成 jobs.json")
    sp.add_argument("--workspace", required=True)
    sp.add_argument("--category", required=True, help="submodules/image-maker-poses/<category>/ 目录名")
    sp.add_argument("--dataset", help="参考库 datasets/<分类>/<kind>.json")
    sp.add_argument("--images", help="任意图片目录")
    sp.add_argument("--meta", help="--images 模式的元数据 JSON（按文件名/词干索引）")
    sp.add_argument("--id-prefix", help="ID 前缀（默认从 kind 推导，如 bitch_pose → bitch）")
    sp.add_argument("--system", help="体系字段（默认数据集 title）")
    sp.add_argument("--angle", default="正面")
    sp.add_argument("--reference-root", help="参考库根（默认自动从 dataset 路径推导）")
    sp.add_argument("--lib-root", help="姿势库根（默认 submodules/image-maker-poses）")
    sp.add_argument("--force-include", action="store_true", help="即使库里已有同源条目也重新包含")
    sp.set_defaults(func=cmd_prepare)

    sg = sub.add_parser("generate", help="Nano Banana 3 生成 2 栏拼版（失败 Seedream 兜底）")
    sg.add_argument("--workspace", required=True)
    sg.add_argument("--prompt-file", help="提示词模板（默认 references/sheet_prompt.md）")
    sg.add_argument("--style-ref", help="线稿风格参考（默认 references/style_ref_lineart.png）")
    sg.add_argument("--model", default="gemini-nano-banana-3")
    sg.add_argument("--resolution", default="2K")
    sg.add_argument("--aspect-ratio", default="3:2")
    sg.add_argument("--seedream-size", default="2304x1536")
    sg.add_argument("--timeout", type=int, default=300)
    sg.add_argument("--only", help="逗号分隔的 id")
    sg.add_argument("--limit", type=int, default=0)
    sg.add_argument("--force", action="store_true")
    sg.add_argument("--no-fallback", action="store_true")
    sg.add_argument("--dry-run", action="store_true")
    sg.set_defaults(func=cmd_generate)

    ss = sub.add_parser("split", help="2 栏拼版 → 中线切分 → 同 3:4 取景 900×1200")
    ss.add_argument("--workspace", required=True)
    ss.add_argument("--only")
    ss.add_argument("--symmetric-panels", action="store_true", help="两栏都有相同外框时，按深度面板镜像裁左栏")
    ss.set_defaults(func=cmd_split)

    si = sub.add_parser("install", help="把 split 产物写入姿势库并合并 catalog.json")
    si.add_argument("--workspace", required=True)
    si.add_argument("--lib-root")
    si.add_argument("--only")
    si.add_argument("--force", action="store_true")
    si.add_argument("--dry-run", action="store_true")
    si.set_defaults(func=cmd_install)

    sq = sub.add_parser("qa", help="检查 depth 白边 / 留白 / 尺寸 / 文件完整性")
    sq.add_argument("--workspace")
    sq.add_argument("--category")
    sq.add_argument("--lib-root")
    sq.set_defaults(func=cmd_qa)
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
