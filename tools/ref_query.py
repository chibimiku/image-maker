# -*- coding: utf-8 -*-
"""主仓库入口：默认合并 image-maker-reference 和 image-maker-clothes，--root 可指定单库。

用法:
  python tools/ref_query.py search "骑乘 女同" --kind lesbian --json
  python tools/ref_query.py show theme:noncon
  python tools/ref_query.py prompt theme:noncon lesbian:tribbing
  python tools/ref_query.py stats
  python tools/ref_query.py poses "墙铐 双手" --category bdsm_pose --json

可用环境变量 IMAGE_MAKER_REFERENCE_ROOT 覆盖参考资料库根目录。
"""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path


def query_poses(argv):
    parser = argparse.ArgumentParser(description="检索白模和深度图，空格分隔多个必含词")
    parser.add_argument("query", nargs="?", default="")
    parser.add_argument("--category", help="分类目录名，也接受合并前的目录名")
    parser.add_argument("--group", help="分组 key")
    parser.add_argument("--angle", help="角度，如 正面、斜侧")
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1]
                        / "submodules" / "image-maker-poses")
    args = parser.parse_args(argv)
    if args.limit < 1:
        parser.error("--limit 必须为正数")
    catalogs = sorted(args.root.resolve().glob("*/catalog.json"))
    if not catalogs:
        parser.error("未找到姿势索引，请先初始化 submodules/image-maker-poses")
    words = args.query.casefold().split()
    results = []
    for catalog in catalogs:
        folder = catalog.parent
        for row in json.loads(catalog.read_text(encoding="utf-8-sig")):
            if args.category and args.category not in (folder.name, row.get("原分类目录")):
                continue
            if args.group and args.group != row.get("分组"):
                continue
            if args.angle and args.angle != row.get("角度"):
                continue
            terms = " ".join([folder.name, row["id"], row["检索"], row.get("说明", ""),
                              row.get("原分类目录", "")]).casefold()
            if not all(word in terms for word in words):
                continue
            image, depth = folder / row["原图"], folder / row["深度图"]
            if not image.is_file() or not depth.is_file():
                print(f"跳过缺图条目 {row['id']}", file=sys.stderr)
                continue
            results.append(dict(row, category=folder.name, image=str(image), depth=str(depth)))
    # 精确 ID 优先。其他查询优先返回无需复核且动作名称匹配的条目。
    results.sort(key=lambda row: (row["id"].casefold() != args.query.casefold(),
                                  bool(row.get("复核提示")),
                                  -sum(word in row["姿势名称"].casefold() for word in words)))
    shown = results[:args.limit]
    if args.json:
        payload = {"ok": True, "data": {"matched": len(results), "results": shown}}
        sys.stdout.buffer.write((json.dumps(payload, ensure_ascii=False) + "\n").encode("utf-8"))
    else:
        print(f"匹配 {len(results)} 对，显示 {len(shown)} 对")
        for row in shown:
            print(f"{row['category']}/{row['id']}  {row['姿势名称']}  {row['角度']}"
                  f"\n  {row['image']}\n  {row['depth']}")
            if row.get("复核提示"):
                print(f"  复核提示：{row['复核提示']}")
    return 0


def main():
    if sys.argv[1:2] == ["poses"]:
        return query_poses(sys.argv[2:])
    root = Path(os.environ.get(
        "IMAGE_MAKER_REFERENCE_ROOT",
        Path(__file__).resolve().parent.parent / "submodules" / "image-maker-reference",
    ))
    clothes = root.with_name("image-maker-clothes")
    auto = "IMAGE_MAKER_REFERENCE_ROOT" not in os.environ and not any(
        arg == "--root" or arg.startswith("--root=") for arg in sys.argv[1:])
    if auto and not (root / "datasets/index.json").exists():
        root = clothes
    target = root / "tools" / "ref_query.py"
    if not target.exists():
        print(f"reference query tool not found: {target}", file=sys.stderr)
        print("run: git submodule update --init --recursive submodules/image-maker-reference",
              file=sys.stderr)
        return 2
    # JSON consumers (including Harness) decode UTF-8 even on Windows.
    env = os.environ.copy()
    env.pop("IMAGE_MAKER_QUERY_EXTRA", None)
    if auto and root != clothes and (clothes / "datasets/index.json").is_file():
        env["IMAGE_MAKER_QUERY_EXTRA"] = str(clothes)
    if "--json" in sys.argv[1:]:
        env["PYTHONIOENCODING"] = "utf-8"
    return subprocess.call([sys.executable, str(target), *sys.argv[1:]], env=env)


if __name__ == "__main__":
    raise SystemExit(main())
