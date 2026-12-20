#!/usr/bin/env python3
"""Create the local data/char -> submodules/image-maker-characters link.

The character library lives in a git submodule.  On Windows a directory
junction is used (no administrator rights needed), on other platforms a
relative symlink is created.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LINK = ROOT / "data" / "char"
TARGET = ROOT / "submodules" / "image-maker-characters"


def _is_junction(path: Path) -> bool:
    checker = getattr(path, "is_junction", None)
    if checker is None:
        return False
    try:
        return bool(checker())
    except OSError:
        return False


def _is_link(path: Path) -> bool:
    return path.is_symlink() or _is_junction(path)


def _points_to(path: Path, target: Path) -> bool:
    try:
        return os.path.samefile(path, target)
    except OSError:
        return False


def _remove_link(path: Path) -> None:
    # os.rmdir removes a Windows junction/symlink without touching its target.
    try:
        os.rmdir(path)
    except OSError:
        path.unlink()


def main() -> int:
    parser = argparse.ArgumentParser(
        description="把 data/char 链接到角色库子模块 submodules/image-maker-characters"
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="替换指向其他位置的旧链接（不会删除真实目录）",
    )
    args = parser.parse_args()

    if not (TARGET / "character_index.json").is_file():
        print(
            f"未找到角色库 {TARGET}。请先在仓库根目录运行：\n"
            "  git submodule update --init submodules/image-maker-characters",
            file=sys.stderr,
        )
        return 1

    if os.path.lexists(LINK):
        if not _is_link(LINK):
            print(
                f"{LINK} 是真实目录，不是链接。请先备份并移走该目录后再运行本脚本（不会自动删除真实目录）。",
                file=sys.stderr,
            )
            return 1
        if _points_to(LINK, TARGET):
            print(f"链接已就绪：{LINK} -> {TARGET}")
            return 0
        if not args.force:
            print(
                f"{LINK} 已是链接但未指向 {TARGET}；确认后加 --force 重新创建。",
                file=sys.stderr,
            )
            return 1
        _remove_link(LINK)
        print(f"已移除旧链接：{LINK}")

    LINK.parent.mkdir(parents=True, exist_ok=True)
    if os.name == "nt":
        subprocess.run(
            ["cmd", "/c", "mklink", "/J", str(LINK), str(TARGET)],
            check=True,
            stdout=subprocess.DEVNULL,
        )
    else:
        LINK.symlink_to(
            os.path.relpath(TARGET, LINK.parent), target_is_directory=True
        )
    print(f"已创建链接：{LINK} -> {TARGET}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
