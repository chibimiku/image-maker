#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""vidpick —— 从视频里挑出「标志性动作 / 特写 / 高光」画面并导出 PNG。

设计原则
  1. 先便宜地全片扫一遍，用可计算的物理量给每一帧打分（运动量、清晰度、
     人脸占比、音量包络、镜头切换），得到一份候选清单，而不是均匀抽帧。
  2. 再从候选里挑真正好看的帧（可以交给视觉模型或 agent 看图挑）。
  3. 最后按帧号精确取全分辨率原图，导出干净 PNG。

子命令
  info   VIDEO                          打印视频基本信息
  scan   VIDEO [--out DIR]              全片分析 -> candidates.json / sheets/ / index.html
  pick   VIDEO --out DIR --ids 1,4,9    按候选编号导出全分辨率 PNG
  auto   VIDEO [--out DIR] [--count N]  扫描后按分数自动导出前 N 张（可选 VLM 判图）

依赖：python + opencv-python + numpy + pillow；ffmpeg/ffprobe（音频包络与兜底解码）。
"""

from __future__ import annotations

import argparse
import base64
import json
import math
import os
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, asdict, field

import numpy as np
import cv2

# --------------------------------------------------------------------------- #
# 环境探测
# --------------------------------------------------------------------------- #

_FFMPEG_CANDIDATES = [
    os.environ.get("FFMPEG", ""),
    os.environ.get("FFMPEG_BIN", ""),
    r"D:\tools\ffmpeg\ffmpeg-7.1.1-full_build\bin\ffmpeg.exe",
    r"C:\ffmpeg\bin\ffmpeg.exe",
    r"D:\ffmpeg\bin\ffmpeg.exe",
]


def _find_tool(name: str) -> str | None:
    found = shutil.which(name)
    if found:
        return found
    for cand in _FFMPEG_CANDIDATES:
        if not cand:
            continue
        if os.path.basename(cand).lower().startswith(name):
            if os.path.isfile(cand):
                return cand
        probe = os.path.join(os.path.dirname(cand), name + ".exe")
        if os.path.isfile(probe):
            return probe
    for root in (r"D:\tools", r"C:\tools", r"D:\ffmpeg", r"C:\ffmpeg", r"C:\Program Files"):
        if not os.path.isdir(root):
            continue
        for dirpath, dirnames, filenames in os.walk(root):
            if dirpath.count(os.sep) - root.count(os.sep) > 3:
                dirnames[:] = []
                continue
            if name + ".exe" in filenames:
                return os.path.join(dirpath, name + ".exe")
    return None


FFMPEG = _find_tool("ffmpeg")
FFPROBE = _find_tool("ffprobe")


def _run_to_file(cmd: list[str], out_path: str | None = None) -> int:
    """运行外部程序。绝不使用 subprocess.PIPE —— 沙箱禁止匿名管道。

    需要捕获输出时，把 stdout 重定向到真实文件再读回来。
    """
    err = out_path + ".err" if out_path else os.devnull
    with open(err, "w", encoding="utf-8", errors="replace") as fe:
        if out_path:
            with open(out_path, "wb") as fo:
                return subprocess.run(cmd, stdout=fo, stderr=fe, stdin=subprocess.DEVNULL).returncode
        return subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=fe, stdin=subprocess.DEVNULL).returncode


def fmt_time(t: float) -> str:
    m, s = divmod(max(0.0, t), 60.0)
    return f"{int(m):02d}:{s:06.3f}"


# --------------------------------------------------------------------------- #
# 数据结构
# --------------------------------------------------------------------------- #


@dataclass
class Candidate:
    id: int
    frame: int
    time: float
    tag: str
    score: float
    motion: float = 0.0
    sharp: float = 0.0
    face: float = 0.0
    bright: float = 0.0
    audio: float = 0.0
    note: str = ""
    thumb: str = ""

    @property
    def label(self) -> str:
        return f"#{self.id:02d} {fmt_time(self.time)} {self.tag}"


# --------------------------------------------------------------------------- #
# 第一遍：全片分析
# --------------------------------------------------------------------------- #


@dataclass
class Analysis:
    fps: float
    frames: int
    duration: float
    width: int
    height: int
    times: np.ndarray
    frames_idx: np.ndarray
    motion: np.ndarray
    sharp: np.ndarray
    bright: np.ndarray
    contrast: np.ndarray
    face: np.ndarray
    audio: np.ndarray | None = None


def probe_video(path: str) -> dict:
    info = {}
    if FFPROBE:
        tmp = os.path.join(os.environ.get("TEMP", "."), f"vidpick_probe_{os.getpid()}.json")
        rc = _run_to_file(
            [FFPROBE, "-v", "error", "-show_entries",
             "format=duration,size,bit_rate:stream=index,codec_name,codec_type,width,height,"
             "r_frame_rate,nb_frames,pix_fmt,channels,sample_rate",
             "-of", "json", path],
            tmp,
        )
        if rc == 0 and os.path.isfile(tmp):
            try:
                with open(tmp, encoding="utf-8") as fh:
                    info = json.load(fh)
            except Exception:
                info = {}
            finally:
                try:
                    os.remove(tmp)
                    os.remove(tmp + ".err")
                except OSError:
                    pass
    return info


def audio_envelope(path: str, sr: int = 16000, hop_ms: int = 20) -> np.ndarray | None:
    """用 ffmpeg 把音轨解成单声道 s16le 文件，再算 RMS 包络（每 hop 一格）。"""
    if not FFMPEG:
        return None
    tmp = os.path.join(os.environ.get("TEMP", "."), f"vidpick_audio_{os.getpid()}.pcm")
    rc = _run_to_file([FFMPEG, "-v", "error", "-y", "-i", path, "-vn",
                       "-ac", "1", "-ar", str(sr), "-f", "s16le", tmp])
    if rc != 0 or not os.path.isfile(tmp) or os.path.getsize(tmp) == 0:
        return None
    try:
        data = np.fromfile(tmp, dtype=np.int16)
    finally:
        try:
            os.remove(tmp)
        except OSError:
            pass
    if data.size == 0:
        return None
    hop = max(1, int(sr * hop_ms / 1000))
    n = data.size // hop
    if n < 2:
        return None
    blocks = data[: n * hop].reshape(n, hop).astype(np.float32) / 32768.0
    env = np.sqrt((blocks ** 2).mean(axis=1))
    return env


def analyze(path: str, analysis_fps: float = 10.0, analysis_width: int = 320,
            face_every: int = 2) -> Analysis:
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise SystemExit(f"[vidpick] 打不开视频：{path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    ow = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    oh = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    if total <= 0:
        total = int(fps * 600)

    stride = max(1, int(round(fps / max(1.0, analysis_fps))))
    sample_fps = fps / stride
    aw = analysis_width
    ah = max(2, int(round(analysis_width * oh / max(1, ow) / 2)) * 2)

    cascade = None
    try:
        cpath = os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml")
        if os.path.isfile(cpath):
            cascade = cv2.CascadeClassifier(cpath)
            if cascade.empty():
                cascade = None
    except Exception:
        cascade = None

    idxs, times, motion, sharp, bright, contrast, face = [], [], [], [], [], [], []
    prev = None
    i = 0
    face_hit = 0.0
    t0 = time.time()
    n_analysed = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if i % stride == 0:
            small = cv2.resize(frame, (aw, ah), interpolation=cv2.INTER_AREA)
            gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
            if prev is None:
                m = 0.0
            else:
                m = float(np.abs(gray.astype(np.int16) - prev.astype(np.int16)).mean())
            sp = float(cv2.Laplacian(gray, cv2.CV_64F).var())
            idxs.append(i)
            times.append(i / fps)
            motion.append(m)
            sharp.append(sp)
            bright.append(float(gray.mean()))
            contrast.append(float(gray.std()))
            f = 0.0
            if cascade is not None and (n_analysed % max(1, face_every) == 0):
                faces = cascade.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=5,
                                                 minSize=(24, 24))
                if len(faces):
                    f = max((w * h) for (x, y, w, h) in faces) / float(aw * ah)
                face_hit = f
            else:
                f = face_hit
            face.append(f)
            prev = gray
            n_analysed += 1
        i += 1
    cap.release()
    dt = time.time() - t0
    duration = (i / fps) if fps else 0.0
    print(f"[vidpick] 分析 {len(idxs)} 帧（每 {stride} 帧取 1，约 {sample_fps:.1f} fps），"
          f"用时 {dt:.1f}s，视频 {duration:.2f}s @ {fps:.3f}fps {ow}x{oh}")

    env = audio_envelope(path)
    return Analysis(
        fps=fps, frames=i, duration=duration, width=ow, height=oh,
        times=np.asarray(times, dtype=np.float64),
        frames_idx=np.asarray(idxs, dtype=np.int64),
        motion=np.asarray(motion, dtype=np.float64),
        sharp=np.asarray(sharp, dtype=np.float64),
        bright=np.asarray(bright, dtype=np.float64),
        contrast=np.asarray(contrast, dtype=np.float64),
        face=np.asarray(face, dtype=np.float64),
        audio=env,
    )


# --------------------------------------------------------------------------- #
# 候选挑选
# --------------------------------------------------------------------------- #


def _smooth(x: np.ndarray, win: int) -> np.ndarray:
    if win <= 1 or x.size == 0:
        return x
    win = min(win, max(1, x.size))
    k = np.ones(win, dtype=np.float64) / win
    return np.convolve(x, k, mode="same")


def _local_maxima(x: np.ndarray, min_gap_idx: int) -> list[int]:
    """返回局部极大值下标，按幅值降序，彼此至少隔 min_gap_idx。"""
    if x.size == 0:
        return []
    peaks = []
    for i in range(x.size):
        lo = max(0, i - 1)
        hi = min(x.size, i + 2)
        if x[i] >= x[lo:hi].max():
            peaks.append(i)
    peaks.sort(key=lambda i: -x[i])
    chosen: list[int] = []
    for i in peaks:
        if all(abs(i - j) >= min_gap_idx for j in chosen):
            chosen.append(i)
    return chosen


def _robust_threshold(x: np.ndarray, k: float) -> float:
    if x.size == 0:
        return 0.0
    med = float(np.median(x))
    mad = float(np.median(np.abs(x - med)))
    return med + k * 1.4826 * max(mad, 1e-6)


def build_candidates(a: Analysis, max_candidates: int = 36, min_gap: float = 0.6,
                     want_face: bool = True, want_audio: bool = True) -> list[Candidate]:
    n = a.times.size
    if n == 0:
        return []
    sample_fps = n / max(a.duration, 1e-6)
    gap_idx = max(1, int(round(min_gap * sample_fps)))

    med_sharp = float(np.median(a.sharp))
    med_motion = float(np.median(a.motion))
    ok = ((a.bright > 10.0) & (a.bright < 246.0) & (a.contrast > 6.0)
          & (a.sharp > 0.22 * max(med_sharp, 1e-6)))
    if not ok.any():
        ok = np.ones(n, dtype=bool)

    pools: dict[str, list[Candidate]] = {k: [] for k in
                                         ("peak", "hold", "closeup", "cut", "audio", "grid")}

    def push(tag: str, i: int, score: float, note: str = "") -> None:
        if not ok[i]:
            return
        pools[tag].append(Candidate(
            id=0, frame=int(a.frames_idx[i]), time=float(a.times[i]), tag=tag,
            score=float(score), motion=float(a.motion[i]), sharp=float(a.sharp[i]),
            face=float(a.face[i]), bright=float(a.bright[i]), note=note,
        ))

    # --- 动作峰值：运动量曲线的局部极大 -------------------------------- #
    motion_s = _smooth(a.motion, max(1, int(round(0.25 * sample_fps))))
    for i in _local_maxima(motion_s * ok, gap_idx):
        if motion_s[i] < max(med_motion * 1.25, _robust_threshold(motion_s, 1.5)):
            continue
        push("peak", i, motion_s[i], "动作峰值")
    pools["peak"].sort(key=lambda c: -c.score)

    # --- 定格/造型：运动量长低段，取段内最清晰的一帧 -------------------- #
    low = motion_s < 0.45 * max(med_motion, 1e-6)
    j = 0
    while j < n:
        if not low[j]:
            j += 1
            continue
        k = j
        while k + 1 < n and low[k + 1]:
            k += 1
        span = a.times[k] - a.times[j]
        if span >= 0.40:
            seg = slice(j, k + 1)
            sub = np.where(ok[seg], a.sharp[seg], -1.0)
            best = j + int(np.argmax(sub))
            if sub.max() > 0:
                push("hold", best, 0.5 * min(span, 2.0) + a.sharp[best] / max(med_sharp, 1e-6),
                     f"定格 {span:.2f}s")
        j = k + 1
    pools["hold"].sort(key=lambda c: -c.score)

    # --- 特写：人脸占比的局部极大 --------------------------------------- #
    if want_face and a.face.max() > 0:
        f_s = _smooth(a.face, max(1, int(round(0.3 * sample_fps))))
        thr = max(0.030, 0.55 * float(f_s.max()))
        for i in _local_maxima(f_s * ok, gap_idx):
            if f_s[i] < thr:
                continue
            push("closeup", i, f_s[i], f"人脸占比 {f_s[i]*100:.1f}%")
        pools["closeup"].sort(key=lambda c: -c.score)

    # --- 镜头切换：运动量尖峰（相对邻域中位数） -------------------------- #
    win = max(3, int(round(0.6 * sample_fps)))
    base = _smooth(a.motion, win) + 1e-6
    ratio = a.motion / base
    cut_thr = max(3.0, _robust_threshold(ratio, 2.5))
    for i in _local_maxima(ratio * ok, gap_idx):
        if ratio[i] < cut_thr or a.motion[i] < med_motion * 1.5:
            continue
        push("cut", i, float(ratio[i]), "镜头切换")
    pools["cut"].sort(key=lambda c: -c.score)

    # --- 高光：音量包络峰值（副歌/爆点/欢呼） --------------------------- #
    if want_audio and a.audio is not None and a.audio.size > 4:
        env = a.audio
        hop = a.duration / env.size
        env_s = _smooth(env, max(1, int(round(0.45 / max(hop, 1e-6)))))
        floor = float(np.percentile(env_s, 40))
        if env_s.max() > floor * 1.15:
            gap_a = max(1, int(round(max(min_gap, 1.2) / max(hop, 1e-6))))
            for j2 in _local_maxima(env_s, gap_a):
                if env_s[j2] < floor + 0.45 * (float(env_s.max()) - floor):
                    continue
                t = j2 * hop
                i2 = int(np.argmin(np.abs(a.times - t)))
                push("audio", i2, float(env_s[j2]) / max(floor, 1e-6), "音频高光")
        pools["audio"].sort(key=lambda c: -c.score)

    # --- 兜底均匀覆盖 ---------------------------------------------------- #
    quota_grid = max(4, int(round(max_candidates * 0.25)))
    for q in range(quota_grid):
        t = a.duration * (q + 0.5) / quota_grid
        i = int(np.argmin(np.abs(a.times - t)))
        # 均匀点附近找个最清晰的邻域帧
        lo = max(0, i - gap_idx // 2)
        hi = min(n, i + gap_idx // 2 + 1)
        sub = np.where(ok[lo:hi], a.sharp[lo:hi], -1.0)
        if sub.size and sub.max() > 0:
            push("grid", lo + int(np.argmax(sub)), 0.0, "均匀覆盖")

    # --- 轮转合并 + 时间去重 + 分类配额 ---------------------------------- #
    order = ["peak", "closeup", "hold", "audio", "cut", "grid"]
    share = {"peak": 0.35, "closeup": 0.20, "hold": 0.15,
             "audio": 0.15, "cut": 0.10, "grid": 0.25}
    quota = {k: max(2, int(round(max_candidates * v))) for k, v in share.items()}
    # 某一类没有货时，它的份额让给别的类
    for k in order:
        if not pools[k]:
            quota[k] = 0
    picked: list[Candidate] = []
    taken = {k: 0 for k in order}
    cursors = {k: 0 for k in order}
    while len(picked) < max_candidates:
        progressed = False
        for tag in order:
            if taken[tag] >= quota[tag]:
                continue
            pool = pools[tag]
            while cursors[tag] < len(pool):
                cand = pool[cursors[tag]]
                cursors[tag] += 1
                if all(abs(cand.time - p.time) >= min_gap for p in picked):
                    picked.append(cand)
                    taken[tag] += 1
                    progressed = True
                    break
            if len(picked) >= max_candidates:
                break
        if not progressed:
            break

    picked.sort(key=lambda c: c.time)
    for k, c in enumerate(picked, 1):
        c.id = k
    return picked


# --------------------------------------------------------------------------- #
# 缩略图 / 接触表 / 索引页
# --------------------------------------------------------------------------- #


def _grab(cap: cv2.VideoCapture, frame_idx: int) -> np.ndarray | None:
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_idx))
    ok, fr = cap.read()
    return fr if ok else None


def refine_frame(cap: cv2.VideoCapture, frame_idx: int, radius: int = 2,
                 width: int = 320) -> int:
    """在 frame_idx 附近 ±radius 帧里挑最清晰的一帧（减少运动模糊）。"""
    best, best_score = frame_idx, -1.0
    cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, frame_idx - radius))
    for k in range(-radius, radius + 1):
        ok, fr = cap.read()
        if not ok:
            break
        h, w = fr.shape[:2]
        g = cv2.cvtColor(cv2.resize(fr, (width, max(2, int(width * h / w)))), cv2.COLOR_BGR2GRAY)
        s = float(cv2.Laplacian(g, cv2.CV_64F).var())
        if s > best_score:
            best_score, best = s, max(0, frame_idx + k)
    return best


def write_thumbs(video: str, cands: list[Candidate], outdir: str, thumb_w: int = 480,
                 refine: bool = True) -> None:
    if not cands:
        return
    tdir = os.path.join(outdir, "thumbs")
    os.makedirs(tdir, exist_ok=True)
    cap = cv2.VideoCapture(video)
    for c in cands:
        fi = c.frame
        if refine:
            fi = refine_frame(cap, c.frame)
            c.frame = fi
            c.time = fi / (cap.get(cv2.CAP_PROP_FPS) or 30.0)
        fr = _grab(cap, fi)
        if fr is None:
            continue
        h, w = fr.shape[:2]
        tw = min(thumb_w, w)
        th = max(2, int(round(tw * h / w / 2)) * 2)
        small = cv2.resize(fr, (tw, th), interpolation=cv2.INTER_AREA)
        rel = os.path.join("thumbs", f"c{c.id:03d}.jpg")
        cv2.imwrite(os.path.join(outdir, rel), small, [cv2.IMWRITE_JPEG_QUALITY, 88])
        c.thumb = rel
    cap.release()


def _load_font(size: int):
    from PIL import ImageFont
    for name in ("msyh.ttc", "msyhbd.ttc", "simhei.ttf", "arial.ttf"):
        p = os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Fonts", name)
        if os.path.isfile(p):
            try:
                return ImageFont.truetype(p, size)
            except Exception:
                pass
    try:
        return ImageFont.load_default(size)
    except Exception:
        return ImageFont.load_default()


def make_sheets(cands: list[Candidate], outdir: str, cols: int = 4, rows: int = 3) -> list[str]:
    from PIL import Image, ImageDraw
    if not cands:
        return []
    sdir = os.path.join(outdir, "sheets")
    os.makedirs(sdir, exist_ok=True)
    per = cols * rows
    font = _load_font(18)
    bar = 28
    sheets = []
    for s in range(math.ceil(len(cands) / per)):
        chunk = cands[s * per:(s + 1) * per]
        imgs = []
        for c in chunk:
            p = os.path.join(outdir, c.thumb) if c.thumb else ""
            if p and os.path.isfile(p):
                imgs.append((c, Image.open(p).convert("RGB")))
        if not imgs:
            continue
        tw, th = imgs[0][1].size
        sheet = Image.new("RGB", (cols * tw, rows * (th + bar)), (16, 16, 18))
        draw = ImageDraw.Draw(sheet)
        for k, (c, im) in enumerate(imgs):
            cx, cy = (k % cols) * tw, (k // cols) * (th + bar)
            sheet.paste(im, (cx, cy + bar))
            draw.rectangle([cx, cy, cx + tw - 1, cy + bar - 1], fill=(24, 24, 28))
            draw.text((cx + 6, cy + 5), c.label,
                      fill=(240, 240, 240), font=font)
        name = f"sheet_{s + 1:02d}.jpg"
        sheet.save(os.path.join(sdir, name), quality=90)
        sheets.append(os.path.join("sheets", name))
        for _, im in imgs:
            im.close()
    return sheets


def make_final_sheet(exported: list[str], outdir: str, cols: int = 6,
                     thumb_w: int = 420) -> str | None:
    """把刚导出的成品拼成一张总览图，方便一眼做质检。"""
    from PIL import Image, ImageDraw
    paths = [os.path.join(outdir, p) for p in exported]
    paths = [p for p in paths if os.path.isfile(p)]
    if not paths:
        return None
    font = _load_font(16)
    bar = 24
    tiles = []
    for p in paths:
        im = Image.open(p).convert("RGB")
        w, h = im.size
        im = im.resize((thumb_w, max(2, int(round(thumb_w * h / w / 2)) * 2)), Image.LANCZOS)
        tiles.append(im)
    tw, th = tiles[0].size
    rows = math.ceil(len(tiles) / cols)
    sheet = Image.new("RGB", (cols * tw, rows * (th + bar)), (16, 16, 18))
    draw = ImageDraw.Draw(sheet)
    for k, im in enumerate(tiles):
        cx, cy = (k % cols) * tw, (k // cols) * (th + bar)
        sheet.paste(im, (cx, cy + bar))
        draw.rectangle([cx, cy, cx + tw - 1, cy + bar - 1], fill=(24, 24, 28))
        draw.text((cx + 6, cy + 4), os.path.basename(paths[k]).rsplit(".", 1)[0],
                  fill=(235, 235, 240), font=font)
    dest = os.path.join(outdir, "final_sheet.jpg")
    sheet.save(dest, quality=88)
    for im in tiles:
        im.close()
    return dest


def write_index(cands: list[Candidate], outdir: str, title: str) -> str:
    rows = []
    for c in cands:
        rows.append(
            f'<figure><img src="{c.thumb}" loading="lazy">'
            f'<figcaption><b>#{c.id:02d}</b> {fmt_time(c.time)} · {c.tag}'
            f'<span>{c.note}</span></figcaption></figure>'
        )
    html = f"""<!doctype html><meta charset="utf-8"><title>{title} · vidpick</title>
<style>
body{{background:#121214;color:#e8e8ea;font:14px/1.5 "Microsoft YaHei",system-ui;margin:24px}}
h1{{font-size:18px;font-weight:600;margin:0 0 16px}}
.grid{{display:grid;grid-template-columns:repeat(auto-fill,minmax(340px,1fr));gap:14px}}
figure{{margin:0;background:#1c1c20;border-radius:8px;overflow:hidden}}
img{{width:100%;display:block}}
figcaption{{padding:8px 10px;font-size:13px}}
figcaption span{{display:block;color:#9a9aa2;font-size:12px}}
</style>
<h1>{title} · 候选 {len(cands)} 帧</h1><div class="grid">{''.join(rows)}</div>
"""
    p = os.path.join(outdir, "index.html")
    with open(p, "w", encoding="utf-8") as fh:
        fh.write(html)
    return p


# --------------------------------------------------------------------------- #
# 导出
# --------------------------------------------------------------------------- #


def export_frames(video: str, cands: list[Candidate], outdir: str, fmt: str = "png",
                  refine: bool = True, prefix: str = "") -> list[str]:
    fdir = os.path.join(outdir, "frames")
    os.makedirs(fdir, exist_ok=True)
    cap = cv2.VideoCapture(video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    written = []
    for c in cands:
        fi = refine_frame(cap, c.frame) if refine else c.frame
        fr = _grab(cap, fi)
        if fr is None:
            print(f"[vidpick] 取帧失败 #{c.id} frame={fi}")
            continue
        c.frame, c.time = fi, fi / fps
        ts = fmt_time(c.time).replace(":", "-").replace(".", "_")
        name = f"{prefix}{c.id:03d}_{ts}_{c.tag}.{fmt}"
        dest = os.path.join(fdir, name)
        if fmt.lower() in ("jpg", "jpeg"):
            cv2.imwrite(dest, fr, [cv2.IMWRITE_JPEG_QUALITY, 95])
        else:
            cv2.imwrite(dest, fr, [cv2.IMWRITE_PNG_COMPRESSION, 3])
        c.thumb = c.thumb or ""
        written.append(os.path.join("frames", name))
        print(f"[vidpick] 导出 {name}  ({c.tag} {c.note})")
    cap.release()
    return written


# --------------------------------------------------------------------------- #
# 可选：本地 Ollama VLM 判图
# --------------------------------------------------------------------------- #


def vlm_judge(sheets: list[str], outdir: str, model: str, want: int,
              brief: str = "") -> list[int]:
    """让本地 Ollama 视觉模型逐张接触表挑帧，各表配额均衡后合并。"""
    import urllib.request
    if not sheets:
        return []
    per_sheet = max(2, math.ceil(want / len(sheets)))
    per_sheet_ids: list[list[int]] = []
    for rel in sheets:
        p = os.path.join(outdir, rel)
        if not os.path.isfile(p):
            continue
        prompt = (
            "这是一张视频候选帧的接触表(contact sheet)，每格左上角标了编号 #NN 和时间。\n"
            "请挑出最有画面价值的格子：标志性/舒展的动作造型、构图干净的全身或半身、"
            "面部特写、情绪或光影高光时刻。避开模糊、糊成一团、纯空景、过曝、画面里没人。\n"
            f"这张图里最多挑 {per_sheet} 格，按好坏从优到劣排序。{brief}\n"
            '只输出 JSON，形如 {"picks":[{"id":3,"reason":"..."}]}，不要任何其它文字。'
        )
        with open(p, "rb") as fh:
            b64 = base64.b64encode(fh.read()).decode()
        body = json.dumps({"model": model, "prompt": prompt, "images": [b64],
                           "stream": False, "format": "json",
                           "options": {"temperature": 0.1}}).encode()
        req = urllib.request.Request("http://127.0.0.1:11434/api/generate", data=body,
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=900) as resp:
                raw = json.loads(resp.read().decode()).get("response", "")
            data = json.loads(raw)
            got = []
            for item in data.get("picks", []):
                try:
                    got.append(int(item.get("id")))
                except (TypeError, ValueError):
                    continue
            per_sheet_ids.append(got[:per_sheet])
            print(f"[vidpick] VLM 判图 {rel} -> {got[:per_sheet]}")
        except Exception as exc:
            print(f"[vidpick] VLM 判图失败（{rel}）：{exc}")
            per_sheet_ids.append([])

    # 各表轮转取，保证每段视频都有人选
    out: list[int] = []
    seen: set[int] = set()
    for rank in range(per_sheet):
        for lst in per_sheet_ids:
            if rank < len(lst) and lst[rank] not in seen:
                seen.add(lst[rank])
                out.append(lst[rank])
            if len(out) >= want:
                return out
    return out[:want]


# --------------------------------------------------------------------------- #
# 落盘
# --------------------------------------------------------------------------- #


def save_manifest(outdir: str, video: str, cands: list[Candidate], sheets: list[str],
                  extra: dict | None = None, kind: str = "scan",
                  name: str = "candidates.json") -> str:
    payload = {
        "kind": kind,
        "video": os.path.abspath(video),
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "sheets": sheets,
        "candidates": [asdict(c) for c in cands],
    }
    if extra:
        payload.update(extra)
    p = os.path.join(outdir, name)
    with open(p, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2)
    return p


def load_manifest(outdir: str) -> dict:
    p = os.path.join(outdir, "candidates.json")
    if not os.path.isfile(p):
        raise SystemExit(f"[vidpick] 找不到 {p}，先跑 scan。")
    with open(p, encoding="utf-8") as fh:
        man = json.load(fh)
    if man.get("kind") not in (None, "scan"):
        raise SystemExit(f"[vidpick] {p} 不是 scan 产物（kind={man.get('kind')}），"
                         f"编号已不可信，请重新 scan。")
    return man


def write_report(outdir: str, video: str, a: Analysis | None, cands: list[Candidate],
                 exported: list[str]) -> str:
    tags: dict[str, int] = {}
    for c in cands:
        tags[c.tag] = tags.get(c.tag, 0) + 1
    lines = [f"# 抽帧报告 · {os.path.basename(video)}", ""]
    lines.append(f"- 源文件：`{os.path.abspath(video)}`")
    if a is not None and a.frames:
        lines.append(f"- 规格：{a.width}x{a.height} @ {a.fps:.3f} fps，"
                     f"{a.frames} 帧 / {a.duration:.2f}s")
    lines += [
        f"- 候选：{len(cands)} 帧（" + "、".join(f"{k} {v}" for k, v in sorted(tags.items())) + "）",
        f"- 导出：{len(exported)} 张",
        "",
        "| # | 时间 | 标签 | 帧号 | 说明 | 文件 |",
        "|---|---|---|---|---|---|",
    ]
    for c in cands:
        tag = f"{c.id:03d}_"
        f = next((x for x in exported
                  if os.path.basename(x).startswith(tag) or f"_{tag}" in os.path.basename(x)), "")
        lines.append(f"| {c.id} | {fmt_time(c.time)} | {c.tag} | {c.frame} | {c.note} | {f} |")
    p = os.path.join(outdir, "report.md")
    with open(p, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    return p


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #


def cmd_info(args) -> int:
    info = probe_video(args.video)
    cap = cv2.VideoCapture(args.video)
    print(f"文件      : {os.path.abspath(args.video)}")
    print(f"尺寸      : {int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))}x{int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))}")
    print(f"帧率      : {cap.get(cv2.CAP_PROP_FPS):.4f} fps")
    print(f"帧数      : {int(cap.get(cv2.CAP_PROP_FRAME_COUNT))}")
    cap.release()
    if info:
        print(json.dumps(info, ensure_ascii=False, indent=2))
    return 0


def cmd_scan(args) -> int:
    outdir = args.out or default_out(args.video)
    os.makedirs(outdir, exist_ok=True)
    a = analyze(args.video, analysis_fps=args.analysis_fps, analysis_width=args.analysis_width)
    cands = build_candidates(a, max_candidates=args.max_candidates, min_gap=args.min_gap,
                             want_face=not args.no_face, want_audio=not args.no_audio)
    if not cands:
        print("[vidpick] 没挑出候选帧。")
        return 2
    write_thumbs(args.video, cands, outdir, refine=not args.no_refine)
    sheets = make_sheets(cands, outdir, cols=args.sheet_cols, rows=args.sheet_rows)
    index = write_index(cands, outdir, os.path.basename(args.video))
    manifest = save_manifest(outdir, args.video, cands, sheets,
                             {"analysis": {"fps": a.fps, "frames": a.frames,
                                           "duration": a.duration, "width": a.width,
                                           "height": a.height}})
    print(f"\n[vidpick] 候选 {len(cands)} 帧 -> {outdir}")
    print(f"[vidpick] 接触表 {len(sheets)} 张：{', '.join(sheets)}")
    print(f"[vidpick] 索引页 {index}")
    print(f"[vidpick] 清单   {manifest}")
    print("[vidpick] 下一步：用 read_image 看 sheets/ 里的接触表，挑出编号后跑 pick。")
    return 0


def cmd_pick(args) -> int:
    outdir = args.out or default_out(args.video)
    man = load_manifest(outdir)
    by_id = {c["id"]: c for c in man["candidates"]}
    chosen: list[Candidate] = []
    if args.ids:
        for tok in args.ids.replace(" ", "").split(","):
            if not tok:
                continue
            cid = int(tok.lstrip("#"))
            if cid not in by_id:
                print(f"[vidpick] 跳过不存在的编号 {cid}")
                continue
            chosen.append(Candidate(**by_id[cid]))
    if args.times:
        cap = cv2.VideoCapture(args.video)
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        cap.release()
        for tok in args.times.replace(" ", "").split(","):
            if not tok:
                continue
            t = float(tok)
            chosen.append(Candidate(id=0, frame=int(round(t * fps)), time=t,
                                    tag="manual", score=0.0, note="手工指定"))
    if not chosen:
        print("[vidpick] 没有要导出的帧：给 --ids 或 --times。")
        return 2
    chosen.sort(key=lambda c: c.time)
    if args.renumber:
        for k, c in enumerate(chosen, 1):
            c.id = k
    exported = export_frames(args.video, chosen, outdir, fmt=args.format,
                             refine=not args.no_refine, prefix=args.prefix)
    # 注意：绝不覆盖 candidates.json —— 候选编号必须始终指向 scan 那一份清单，
    # 否则第二次 pick 的编号就会全错。导出记录单独写 picks.json。
    save_manifest(outdir, args.video, chosen, [], {"source": "pick"},
                  kind="pick", name="picks.json")
    report = write_report(outdir, args.video, None, chosen, exported)
    sheet = make_final_sheet(exported, outdir)
    print(f"\n[vidpick] 导出完成（{len(exported)} 张），报告：{report}")
    if sheet:
        print(f"[vidpick] 成品总览图（拿它做质检）：{sheet}")
    return 0


def cmd_auto(args) -> int:
    outdir = args.out or default_out(args.video)
    os.makedirs(outdir, exist_ok=True)
    a = analyze(args.video, analysis_fps=args.analysis_fps, analysis_width=args.analysis_width)
    cands = build_candidates(a, max_candidates=args.max_candidates, min_gap=args.min_gap,
                             want_face=not args.no_face, want_audio=not args.no_audio)
    if not cands:
        print("[vidpick] 没挑出候选帧。")
        return 2
    write_thumbs(args.video, cands, outdir, refine=not args.no_refine)
    sheets = make_sheets(cands, outdir, cols=args.sheet_cols, rows=args.sheet_rows)
    write_index(cands, outdir, os.path.basename(args.video))

    if args.judge == "vlm":
        ids = vlm_judge(sheets, outdir, args.model, args.count, args.brief)
        sel = [c for c in cands if c.id in set(ids)]
        if not sel:
            print("[vidpick] VLM 没给出可用编号，退回按分数取前 N。")
            sel = None
    else:
        sel = None

    if sel is None:
        order = {"peak": 0, "closeup": 1, "hold": 2, "audio": 3, "cut": 4, "grid": 5}
        ranked = sorted(cands, key=lambda c: (order.get(c.tag, 9), -c.score))
        picked, seen = [], set()
        while len(picked) < args.count and ranked:
            progressed = False
            for tag in ("peak", "closeup", "hold", "audio", "cut", "grid"):
                for c in ranked:
                    if c.tag == tag and c.id not in seen:
                        if all(abs(c.time - p.time) >= args.min_gap * 0.8 for p in picked):
                            picked.append(c)
                            seen.add(c.id)
                            progressed = True
                        break
                if len(picked) >= args.count:
                    break
            if not progressed:
                break
        sel = sorted(picked, key=lambda c: c.time)

    for k, c in enumerate(sel, 1):
        c.id = k
    exported = export_frames(args.video, sel, outdir, fmt=args.format,
                             refine=not args.no_refine)
    save_manifest(outdir, args.video, sel, sheets,
                  {"analysis": {"fps": a.fps, "frames": a.frames, "duration": a.duration,
                                "width": a.width, "height": a.height},
                   "judge": args.judge})
    report = write_report(outdir, args.video, a, sel, exported)
    sheet = make_final_sheet(exported, outdir)
    print(f"\n[vidpick] 完成：{len(exported)} 张 PNG -> {os.path.join(outdir, 'frames')}")
    print(f"[vidpick] 报告：{report}")
    if sheet:
        print(f"[vidpick] 成品总览图：{sheet}")
    return 0


def default_out(video: str) -> str:
    d = os.path.dirname(os.path.abspath(video))
    stem = os.path.splitext(os.path.basename(video))[0]
    return os.path.join(d, stem + "_highlights")


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    ap = argparse.ArgumentParser(prog="vidpick", description="视频高光/标志性动作/特写抽帧")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument("video")
        p.add_argument("--out", default=None, help="输出目录（默认 <视频同目录>/<名字>_highlights）")
        p.add_argument("--analysis-fps", type=float, default=10.0, help="分析采样帧率，默认 10")
        p.add_argument("--analysis-width", type=int, default=320, help="分析用缩略宽度，默认 320")
        p.add_argument("--max-candidates", type=int, default=36, help="候选帧上限，默认 36")
        p.add_argument("--min-gap", type=float, default=0.6, help="候选帧最小时间间隔（秒）")
        p.add_argument("--no-face", action="store_true", help="跳过人脸/特写检测")
        p.add_argument("--no-audio", action="store_true", help="跳过音频高光检测")
        p.add_argument("--no-refine", action="store_true", help="不做锐度微调（直接取原帧号）")
        p.add_argument("--sheet-cols", type=int, default=4)
        p.add_argument("--sheet-rows", type=int, default=3)

    p_info = sub.add_parser("info", help="打印视频信息")
    p_info.add_argument("video")
    p_info.set_defaults(func=cmd_info)

    p_scan = sub.add_parser("scan", help="全片分析，产出候选与接触表")
    common(p_scan)
    p_scan.set_defaults(func=cmd_scan)

    p_pick = sub.add_parser("pick", help="按候选编号导出全分辨率帧")
    common(p_pick)
    p_pick.add_argument("--ids", default="", help="候选编号，如 1,4,9")
    p_pick.add_argument("--times", default="", help="直接给时间点（秒），如 12.5,40")
    p_pick.add_argument("--format", default="png", choices=["png", "jpg"])
    p_pick.add_argument("--renumber", action="store_true", help="导出前重新编号")
    p_pick.add_argument("--prefix", default="")
    p_pick.set_defaults(func=cmd_pick)

    p_auto = sub.add_parser("auto", help="扫描 + 自动/判图挑选 + 导出")
    common(p_auto)
    p_auto.add_argument("--count", type=int, default=12, help="导出张数，默认 12")
    p_auto.add_argument("--judge", default="none", choices=["none", "vlm"],
                        help="vlm=调用本地 Ollama 视觉模型判图")
    p_auto.add_argument("--model", default="qwen2.5vl:7b")
    p_auto.add_argument("--brief", default="", help="给判图模型的额外说明")
    p_auto.add_argument("--format", default="png", choices=["png", "jpg"])
    p_auto.set_defaults(func=cmd_auto)

    args = ap.parse_args(argv)
    if not os.path.isfile(args.video):
        raise SystemExit(f"[vidpick] 文件不存在：{args.video}")
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
