#!/usr/bin/env python3
"""Validate age_limit against controlled evidence in publish sidecar JSONs.

Usage:
    python tools/check_publish_age_limit.py "data/<date>/<batch>/outputs"
    python tools/check_publish_age_limit.py path/to/sidecar.json --json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from utils.age_limit import (AGE_LIMIT_EVIDENCE_FIELD, AGE_LIMIT_LEVELS,
                             normalize_age_evidence, validate_age_limit_evidence)


def validate_metadata(md: dict) -> list[str]:
    age = md.get("age_limit")
    prov = md.get("provenance") or {}
    if not isinstance(prov, dict):
        prov = {}
    evidence = prov.get(AGE_LIMIT_EVIDENCE_FIELD)
    if evidence is None:
        evidence = md.get(AGE_LIMIT_EVIDENCE_FIELD)
    evidence = normalize_age_evidence(evidence)
    if not evidence:
        return [
            "缺少 provenance.age_limit_evidence（受控证据项列表）；"
            "按 docs/publish/AGE-LIMIT-RULES.md 根据实际成图填写"
        ]
    errors = validate_age_limit_evidence(age, evidence)
    review = prov.get("age_limit_review") or md.get("age_limit_review") or ""
    if not str(review).strip():
        errors.append("缺少 provenance.age_limit_review，需写明实际可见的覆盖/裸露情况")
    return errors


def collect(paths: list[str]) -> list[Path]:
    found: list[Path] = []
    for raw in paths:
        p = Path(raw)
        if p.is_file():
            found.append(p)
        elif p.is_dir():
            for f in sorted(p.rglob("*.json")):
                found.append(f)
        else:
            print(f"WARN 路径不存在: {p}", file=sys.stderr)
    return found


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("paths", nargs="+", help="sidecar JSON 文件或输出目录")
    ap.add_argument("--json", action="store_true", help="输出 JSON 结果")
    args = ap.parse_args()

    results = []
    checked = 0
    for path in collect(args.paths):
        try:
            md = json.loads(path.read_text(encoding="utf-8"))
        except Exception as exc:  # noqa: BLE001
            results.append({"file": str(path), "status": "error", "errors": [f"JSON 读取失败: {exc}"]})
            continue
        if not isinstance(md, dict) or "age_limit" not in md:
            continue
        checked += 1
        errors = validate_metadata(md)
        results.append({
            "file": str(path),
            "status": "ok" if not errors else "error",
            "age_limit": md.get("age_limit"),
            "evidence": ((md.get("provenance") or {}).get("age_limit_evidence") if isinstance(md.get("provenance"), dict) else None),
            "errors": errors,
        })

    bad = [r for r in results if r["status"] != "ok"]
    if args.json:
        print(json.dumps({"checked": checked, "errors": len(bad), "results": results}, ensure_ascii=False, indent=2))
    else:
        for r in results:
            if r["status"] == "ok":
                print(f"OK   {r['file']}  age_limit={r.get('age_limit')} evidence={r.get('evidence')}")
            else:
                print(f"FAIL {r['file']}  age_limit={r.get('age_limit')}")
                for e in r["errors"]:
                    print(f"     - {e}")
        print(f"checked={checked} errors={len(bad)}")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
