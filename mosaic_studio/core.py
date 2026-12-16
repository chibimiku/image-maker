"""马赛克编辑的核心逻辑：与界面无关，便于单独测试。

设计要点：
* 原始像素始终留在内存中，画面显示和马赛克都在渲染时从原图重算；
* 撤销栈保存“区域列表”快照，Ctrl+Z 可以逐个撤销手动/自动添加的区域；
* 保存时先写临时文件并校验，再备份现有目标，最后原子替换目标文件；
* 备份放在目标文件同目录的 ``mosaic_backups`` 文件夹中。
"""

from __future__ import annotations

import hashlib
import os
import shutil
import uuid
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import Iterable, Sequence

import cv2
import numpy as np
from PIL import Image, ImageOps

BACKUP_DIR_NAME = "mosaic_backups"

# 打开/保存都支持的扩展名（GIF 只取第一帧会丢失动画，因此不列入）。
IMAGE_FORMAT_BY_EXT: dict[str, str] = {
    ".png": "PNG",
    ".jpg": "JPEG",
    ".jpeg": "JPEG",
    ".jfif": "JPEG",
    ".webp": "WEBP",
    ".bmp": "BMP",
    ".tif": "TIFF",
    ".tiff": "TIFF",
}
SUPPORTED_OPEN_EXTENSIONS = frozenset(IMAGE_FORMAT_BY_EXT)
SUPPORTED_SAVE_EXTENSIONS = SUPPORTED_OPEN_EXTENSIONS

MAX_UNDO_STEPS = 500


@dataclass(frozen=True, slots=True)
class Region:
    """原图像素坐标系下的一个矩形，right/bottom 为开区间。"""

    left: int
    top: int
    right: int
    bottom: int
    label: str = "手动"
    source: str = "manual"
    score: float | None = None

    def __post_init__(self) -> None:
        if self.right <= self.left or self.bottom <= self.top:
            raise ValueError(f"区域尺寸无效: {self!r}")

    @property
    def width(self) -> int:
        return self.right - self.left

    @property
    def height(self) -> int:
        return self.bottom - self.top

    @property
    def area(self) -> int:
        return self.width * self.height

    def clipped(self, width: int, height: int) -> "Region | None":
        left = min(max(int(self.left), 0), width)
        top = min(max(int(self.top), 0), height)
        right = min(max(int(self.right), 0), width)
        bottom = min(max(int(self.bottom), 0), height)
        if right <= left or bottom <= top:
            return None
        return replace(self, left=left, top=top, right=right, bottom=bottom)


@dataclass(frozen=True, slots=True)
class SaveResult:
    path: Path
    backup_path: Path | None
    bytes_written: int


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _fsync_file(path: Path) -> None:
    with path.open("rb+") as handle:
        handle.flush()
        os.fsync(handle.fileno())


def _flatten_on_white(rgb: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    a = alpha.astype(np.float32)[..., None] / 255.0
    out = rgb.astype(np.float32) * a + 255.0 * (1.0 - a)
    return np.clip(out, 0, 255).astype(np.uint8)


def composite_checker(rgb: np.ndarray, alpha: np.ndarray | None) -> np.ndarray:
    """透明图预览时垫灰白棋盘格；没有 alpha 时原样返回。"""
    if alpha is None:
        return rgb
    height, width = alpha.shape
    yy = (np.arange(height, dtype=np.int32) // 16)[:, None]
    xx = (np.arange(width, dtype=np.int32) // 16)[None, :]
    checker = np.where(((xx + yy) & 1) == 0, 230, 200).astype(np.float32)
    a = alpha.astype(np.float32)[..., None] / 255.0
    out = rgb.astype(np.float32) * a + checker[..., None] * (1.0 - a)
    return np.clip(out, 0, 255).astype(np.uint8)


def make_backup(target: Path, backup_dir: Path | None = None) -> Path:
    """把现有目标文件完整复制成带时间戳的备份，并做 SHA-256 校验。"""
    target = Path(target)
    if not target.is_file():
        raise FileNotFoundError(target)
    dest_dir = Path(backup_dir) if backup_dir is not None else target.parent / BACKUP_DIR_NAME
    dest_dir.mkdir(parents=True, exist_ok=True)

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    base = f"{target.stem}.backup-{stamp}"
    candidate = dest_dir / f"{base}{target.suffix}"
    counter = 2
    while candidate.exists():
        candidate = dest_dir / f"{base}-{counter}{target.suffix}"
        counter += 1

    shutil.copy2(target, candidate)
    source_hash = _sha256_file(target)
    if _sha256_file(candidate) != source_hash:
        try:
            candidate.unlink()
        finally:
            raise OSError(f"备份校验失败，未继续保存: {candidate}")
    return candidate


class MosaicDocument:
    """一张待打码图片的可编辑文档。"""

    def __init__(
        self,
        rgb: np.ndarray,
        alpha: np.ndarray | None = None,
        path: Path | None = None,
        icc_profile: bytes | None = None,
        source_format: str | None = None,
    ) -> None:
        rgb = np.ascontiguousarray(rgb, dtype=np.uint8)
        if rgb.ndim != 3 or rgb.shape[2] != 3:
            raise ValueError(f"RGB 像素数组形状应为 (H, W, 3)，实际为 {rgb.shape}")
        if alpha is not None:
            alpha = np.ascontiguousarray(alpha, dtype=np.uint8)
            if alpha.shape != rgb.shape[:2]:
                raise ValueError(f"alpha 尺寸 {alpha.shape} 与图像 {rgb.shape[:2]} 不一致")
            if int(alpha.min()) == 255:
                alpha = None
        rgb = rgb.copy()
        rgb.flags.writeable = False
        self._rgb = rgb
        if alpha is not None:
            alpha = alpha.copy()
            alpha.flags.writeable = False
        self._alpha = alpha
        self._icc_profile = icc_profile
        self._source_format = source_format
        self.path: Path | None = Path(path) if path is not None else None

        self._regions: list[Region] = []
        self._undo: list[list[Region]] = []
        self._redo: list[list[Region]] = []
        self._saved_regions: list[Region] = []

        self._cache_strength: int | None = None
        self._cache_rgb: np.ndarray | None = None

    # ------------------------------------------------------------------ 加载
    @classmethod
    def load(cls, path: str | os.PathLike[str]) -> "MosaicDocument":
        source = Path(path)
        if not source.is_file():
            raise FileNotFoundError(f"图片不存在: {source}")
        if source.suffix.lower() not in SUPPORTED_OPEN_EXTENSIONS:
            raise ValueError(
                f"不支持的图片格式: {source.suffix or '无扩展名'}。"
                f"支持: {', '.join(sorted(SUPPORTED_OPEN_EXTENSIONS))}"
            )

        with Image.open(source) as opened:
            opened.load()
            source_format = opened.format
            icc_profile = opened.info.get("icc_profile")
            # 按 EXIF Orientation 旋转到正确朝向；后续保存不复制 EXIF，
            # 因而不会把旋转标记再带回去造成二次旋转，也顺便去掉 GPS 等信息。
            transposed = ImageOps.exif_transpose(opened)
            has_alpha = transposed.mode in ("RGBA", "LA") or (
                transposed.mode == "P" and "transparency" in transposed.info
            )
            if has_alpha:
                rgba = np.array(transposed.convert("RGBA"), dtype=np.uint8)
                rgb = rgba[..., :3].copy()
                alpha = rgba[..., 3].copy()
            else:
                rgb = np.array(transposed.convert("RGB"), dtype=np.uint8)
                alpha = None

        return cls(
            rgb=rgb,
            alpha=alpha,
            path=source.resolve(),
            icc_profile=icc_profile,
            source_format=source_format,
        )

    # ------------------------------------------------------------------ 属性
    @property
    def width(self) -> int:
        return int(self._rgb.shape[1])

    @property
    def height(self) -> int:
        return int(self._rgb.shape[0])

    @property
    def has_alpha(self) -> bool:
        return self._alpha is not None

    @property
    def original_rgb(self) -> np.ndarray:
        return self._rgb

    @property
    def alpha(self) -> np.ndarray | None:
        return self._alpha

    @property
    def regions(self) -> tuple[Region, ...]:
        return tuple(self._regions)

    @property
    def can_undo(self) -> bool:
        return bool(self._undo)

    @property
    def can_redo(self) -> bool:
        return bool(self._redo)

    @property
    def is_dirty(self) -> bool:
        return self._regions != self._saved_regions

    # ------------------------------------------------------------------ 区域编辑
    def _commit(self, new_regions: Iterable[Region]) -> bool:
        normalized: list[Region] = []
        for region in new_regions:
            clipped = region.clipped(self.width, self.height)
            if clipped is not None:
                normalized.append(clipped)
        if normalized == self._regions:
            return False
        self._undo.append(list(self._regions))
        if len(self._undo) > MAX_UNDO_STEPS:
            del self._undo[: len(self._undo) - MAX_UNDO_STEPS]
        self._redo.clear()
        self._regions = normalized
        return True

    def add_region(self, region: Region) -> bool:
        return self._commit([*self._regions, region])

    def add_regions(self, regions: Sequence[Region]) -> bool:
        if not regions:
            return False
        return self._commit([*self._regions, *regions])

    def remove_region(self, index: int) -> bool:
        if not 0 <= index < len(self._regions):
            return False
        return self._commit([r for i, r in enumerate(self._regions) if i != index])

    def clear_regions(self) -> bool:
        if not self._regions:
            return False
        return self._commit([])

    def undo(self) -> bool:
        if not self._undo:
            return False
        self._redo.append(list(self._regions))
        self._regions = self._undo.pop()
        return True

    def redo(self) -> bool:
        if not self._redo:
            return False
        self._undo.append(list(self._regions))
        self._regions = self._redo.pop()
        return True

    def mark_saved(self) -> None:
        self._saved_regions = list(self._regions)

    # ------------------------------------------------------------------ 渲染
    def _pixelated(self, strength: int) -> np.ndarray:
        strength = int(strength)
        if strength < 2:
            raise ValueError("马赛克块大小至少为 2 像素")
        if self._cache_strength == strength and self._cache_rgb is not None:
            return self._cache_rgb

        small_w = max(1, self.width // strength)
        small_h = max(1, self.height // strength)
        small = cv2.resize(self._rgb, (small_w, small_h), interpolation=cv2.INTER_AREA)
        pixelated = cv2.resize(small, (self.width, self.height), interpolation=cv2.INTER_NEAREST)
        self._cache_strength = strength
        self._cache_rgb = pixelated
        return pixelated

    def render_rgb(self, strength: int = 24) -> np.ndarray:
        """返回应用了所有区域马赛克后的 RGB 像素（总是新数组）。"""
        out = self._rgb.copy()
        if not self._regions:
            return out
        pixelated = self._pixelated(strength)
        for region in self._regions:
            clipped = region.clipped(self.width, self.height)
            if clipped is None:
                continue
            out[clipped.top : clipped.bottom, clipped.left : clipped.right] = pixelated[
                clipped.top : clipped.bottom, clipped.left : clipped.right
            ]
        return out

    def preview_rgb(self, strength: int = 24) -> np.ndarray:
        """给界面用的不透明预览：透明图垫棋盘格。"""
        return composite_checker(self.render_rgb(strength), self._alpha)

    # ------------------------------------------------------------------ 保存
    def save(
        self,
        path: str | os.PathLike[str],
        strength: int = 24,
        *,
        make_backup_file: bool = True,
    ) -> SaveResult:
        """原子保存当前马赛克结果。

        流程：渲染 -> 写临时文件 -> 重新解码校验 -> 备份现有目标并校验 ->
        ``os.replace`` 原子替换。任何一步失败都不会改动原目标文件。
        """
        target = Path(path)
        suffix = target.suffix.lower()
        if suffix not in SUPPORTED_SAVE_EXTENSIONS:
            raise ValueError(f"不支持的保存格式: {target.suffix or '无扩展名'}")
        fmt = IMAGE_FORMAT_BY_EXT[suffix]
        target.parent.mkdir(parents=True, exist_ok=True)

        rgb = self.render_rgb(strength)
        if self._alpha is not None:
            if fmt in ("JPEG", "BMP"):
                array = _flatten_on_white(rgb, self._alpha)
                image = Image.fromarray(array)
            else:
                array = np.dstack((rgb, self._alpha))
                image = Image.fromarray(array)
        else:
            image = Image.fromarray(rgb)

        temp = target.with_name(
            f".{target.name}.mosaic-tmp-{uuid.uuid4().hex}{target.suffix}"
        )
        save_kwargs: dict[str, object] = {}
        if self._icc_profile is not None and fmt in ("JPEG", "PNG", "WEBP", "TIFF"):
            save_kwargs["icc_profile"] = self._icc_profile
        if fmt == "JPEG":
            save_kwargs.update(quality=95, subsampling=0, optimize=True)
        elif fmt == "PNG":
            save_kwargs.update(compress_level=6)
        elif fmt == "WEBP":
            save_kwargs.update(quality=95, method=4)
        elif fmt == "TIFF":
            save_kwargs.update(compression="tiff_lzw")

        try:
            image.save(temp, format=fmt, **save_kwargs)
            with Image.open(temp) as check:
                check.load()
                if check.size != (self.width, self.height):
                    raise OSError("临时文件校验失败：尺寸不一致")
            _fsync_file(temp)

            backup_path: Path | None = None
            if target.exists():
                if not target.is_file():
                    raise OSError(f"保存目标不是普通文件: {target}")
                if make_backup_file:
                    backup_path = make_backup(target)

            os.replace(temp, target)
        except Exception:
            try:
                temp.unlink(missing_ok=True)
            except OSError:
                pass
            raise

        self.path = target.resolve()
        self.mark_saved()
        return SaveResult(
            path=target,
            backup_path=backup_path,
            bytes_written=target.stat().st_size,
        )
