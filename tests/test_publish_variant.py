"""chichi-pui 10MB 上限：WebP 变体生成 + 服务端按平台取图。

约束（用户要求）：
- 原图绝不改动/覆盖/删除，变体是独立文件 `<原名去扩展>.chichipui.webp`
- 变体取「不超过上限的最高保真档」：无损 → q100 → 二分到下限，仍超限才缩边
- pixiv 端继续用原图；chichi-pui 端超限时用变体
"""
import hashlib
import os
import sqlite3
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import publish_server as ps  # noqa: E402
from utils.publish_variant import (  # noqa: E402
    CHICHI_PUI_MAX_BYTES,
    default_variant_path,
    ensure_publish_variant,
)


def _sha(path: str) -> str:
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def _noisy_png(path, size=(420, 300)):
    from PIL import Image

    img = Image.new("RGB", size)
    pixels = img.load()
    seed = 7
    for y in range(size[1]):
        for x in range(size[0]):
            seed = (seed * 1103515245 + 12345) & 0x7FFFFFFF
            pixels[x, y] = (seed >> 16 & 0xFF, seed >> 8 & 0xFF, seed & 0xFF)
    img.save(path)
    return path


def test_under_limit_returns_original(tmp_path):
    from PIL import Image

    src = tmp_path / "small.png"
    Image.new("RGB", (64, 64), (10, 20, 30)).save(src)
    info = ensure_publish_variant(str(src), max_bytes=CHICHI_PUI_MAX_BYTES)
    assert info["under_limit"] is True
    assert info["publish_path"] == str(src.resolve())
    assert info["created"] is False
    assert not os.path.exists(default_variant_path(str(src)))


def test_over_limit_creates_webp_and_keeps_original(tmp_path):
    src = _noisy_png(tmp_path / "big.png")
    before = _sha(src)
    size_before = os.path.getsize(src)
    limit = 60_000
    info = ensure_publish_variant(str(src), max_bytes=limit)
    assert info["under_limit"] is False
    assert info["created"] is True
    assert info["publish_path"].endswith(".chichipui.webp")
    assert os.path.getsize(info["publish_path"]) <= limit
    assert info["quality"] and info["width"] and info["height"]
    # 原图字节与路径都没被动过
    assert _sha(src) == before and os.path.getsize(src) == size_before
    assert os.path.isfile(src)


def test_variant_is_reused_and_force_rebuilds(tmp_path):
    src = _noisy_png(tmp_path / "big.png")
    first = ensure_publish_variant(str(src), max_bytes=60_000)
    second = ensure_publish_variant(str(src), max_bytes=60_000)
    assert second["reused"] is True and second["created"] is False
    assert second["publish_path"] == first["publish_path"]
    forced = ensure_publish_variant(str(src), max_bytes=60_000, force=True)
    assert forced["created"] is True and forced["reused"] is False


def test_alpha_png_is_flattened(tmp_path):
    from PIL import Image

    src = tmp_path / "alpha.png"
    img = Image.new("RGBA", (256, 256), (255, 0, 0, 0))
    img.save(src)
    info = ensure_publish_variant(str(src), max_bytes=20_000)
    assert os.path.isfile(info["publish_path"])
    with Image.open(info["publish_path"]) as out:
        assert out.mode in ("RGB", "RGBA")


def test_quality_is_maximised_under_the_cap(tmp_path):
    """给两倍预算时应该拿到不低的质量，而不是一律压到最低。"""
    src = _noisy_png(tmp_path / "big.png", size=(800, 600))
    tight = ensure_publish_variant(str(src), max_bytes=120_000, suffix=".tight.webp")
    loose = ensure_publish_variant(str(src), max_bytes=900_000, suffix=".loose.webp")
    assert tight["quality"] and loose["quality"]
    assert loose["quality"] >= tight["quality"]


class _Row(dict):
    def keys(self):
        return super().keys()


def _queue_db(tmp_path, image_path, variant=""):
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    conn.execute("""CREATE TABLE publish_queue (
        uuid TEXT, image_path TEXT, chichipui_image_path TEXT, image_md5 TEXT,
        json_path TEXT, metadata TEXT, pixiv_status TEXT, chichipui_status TEXT)""")
    conn.execute("INSERT INTO publish_queue VALUES (?,?,?,?,?,?,?,?)",
                 ["uuid-1", str(image_path), variant, "md5", "", "{}", "pending", "pending"])
    conn.commit()
    return conn


def test_chichipui_platform_uses_variant_and_pixiv_uses_original(tmp_path, monkeypatch):
    src = _noisy_png(tmp_path / "big.png")
    variant = tmp_path / "big.chichipui.webp"
    variant.write_bytes(b"RIFF0000WEBPVP8 ")
    conn = _queue_db(tmp_path, src, str(variant))
    row = conn.execute("SELECT * FROM publish_queue WHERE uuid='uuid-1'").fetchone()

    chichi = ps._row_to_item_for_platform(conn, row, "chichipui")
    pixiv = ps._row_to_item_for_platform(conn, row, "pixiv")

    assert chichi["publish_image_is_variant"] is True
    assert os.path.basename(chichi["publish_image_path"]) == variant.name
    assert pixiv["publish_image_is_variant"] is False
    assert pixiv["publish_image_path"] == str(src)
    assert pixiv["image_path"] == str(src)


def test_chichipui_platform_generates_and_records_variant(tmp_path, monkeypatch):
    src = _noisy_png(tmp_path / "big.png")
    conn = _queue_db(tmp_path, src)
    row = conn.execute("SELECT * FROM publish_queue WHERE uuid='uuid-1'").fetchone()
    calls = []

    def fake_ensure(path, max_bytes=CHICHI_PUI_MAX_BYTES, **kwargs):
        calls.append(path)
        variant = tmp_path / "big.chichipui.webp"
        variant.write_bytes(b"RIFF0000WEBPVP8 ")
        return {"publish_path": str(variant), "created": True, "reused": False,
                "under_limit": False, "quality": 100, "lossless": False,
                "scale": 1.0, "width": 420, "height": 300, "size_bytes": variant.stat().st_size}

    monkeypatch.setattr("utils.publish_variant.ensure_publish_variant", fake_ensure)
    path = ps._chichipui_source_path(conn, row)
    assert calls and path.endswith(".chichipui.webp")
    stored = conn.execute("SELECT chichipui_image_path FROM publish_queue WHERE uuid='uuid-1'").fetchone()[0]
    assert stored == path


def test_guess_mime_knows_webp():
    assert ps._guess_mime("x.chichipui.webp") == "image/webp"
    assert ps._guess_mime("x.png") == "image/png"
