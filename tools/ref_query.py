# -*- coding: utf-8 -*-
"""主仓库入口：默认合并 image-maker-reference 和 image-maker-clothes，--root 可指定单库。

用法:
  python tools/ref_query.py search "骑乘 女同" --kind lesbian --json
  python tools/ref_query.py show theme:noncon
  python tools/ref_query.py prompt theme:noncon lesbian:tribbing
  python tools/ref_query.py stats

可用环境变量 IMAGE_MAKER_REFERENCE_ROOT 覆盖参考资料库根目录。
"""
import os
import subprocess
import sys
from pathlib import Path


def main():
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
