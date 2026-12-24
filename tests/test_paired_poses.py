"""Regression tests for the main-repo pose lookup and paired sheet crops."""
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]


def test_pose_query_legacy_filter_and_missing_pair(tmp_path):
    folder = tmp_path / "bdsm_pose"
    (folder / "image").mkdir(parents=True)
    (folder / "depth").mkdir()
    rows = []
    for uid in ("new", "old", "missing"):
        entry = {"id": uid, "原图": f"image/{uid}.png", "深度图": f"depth/{uid}.webp",
                 "姿势名称": "墙铐", "分组": "wall", "角度": "正面", "检索": "墙铐 Hands up"}
        if uid != "new":
            entry["原分类目录"] = "imprisonment"
        rows.append(entry)
        (folder / entry["原图"]).touch()
        if uid != "missing":
            (folder / entry["深度图"]).touch()
    (folder / "catalog.json").write_text(json.dumps(rows), encoding="utf-8")
    cmd = [sys.executable, str(ROOT / "tools/ref_query.py"), "poses", "--root", str(tmp_path),
           "--json", "--group", "wall", "--angle", "正面"]
    for category, count in (("imprisonment", 1), ("bdsm_pose", 2)):
        result = subprocess.run(cmd + ["墙铐 HANDS", "--category", category],
                                capture_output=True, check=True)
        data = json.loads(result.stdout)["data"]
        assert data["matched"] == count
        assert b"missing" in result.stderr
        row = data["results"][-1]
        assert row["category"] == "bdsm_pose"
        assert Path(row["image"]) == folder / "image/old.png"
        assert Path(row["depth"]) == folder / "depth/old.webp"


def test_symmetric_sheet_preserves_wide_pose(tmp_path):
    spec = importlib.util.spec_from_file_location(
        "pose_from_image", ROOT / "skills/pose-from-image/scripts/pose_from_image.py")
    pose = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pose)
    sheet = np.full((400, 600), 255, dtype=np.uint8)
    sheet[80:320, 320:580] = 25
    sheet[130:270, 30:270] = 0
    sheet[130:270, 330:570] = 220
    path = tmp_path / "sheet.png"
    Image.fromarray(sheet).save(path)
    line, depth, _ = pose.split_sheet(path, symmetric_panels=True)
    assert line.size == depth.size == (900, 1200)
    assert pose.pair_qa(line, depth)["ok"]
    assert np.mean((np.array(line) < 128) != (np.array(depth) > 120)) < .001
    assert not pose.pair_qa(line, Image.new("L", line.size, 180))["ok"]
