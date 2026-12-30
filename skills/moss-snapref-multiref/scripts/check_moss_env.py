#!/usr/bin/env python3
"""Read-only environment check for MOSS SnapRef multi-reference generation.

Usage:
    $env:MOSS_SSH_PASS = '<password>'
    python -X utf8 scripts/check_moss_env.py
    python -X utf8 scripts/check_moss_env.py --json

Checks:
  local assets (references / prompts / client)
  SSH login with MOSS_SSH_PASS
  remote base dir, venv python, token, verified flag
  gateway process from service.pid / pgrep
  /v1/qwen/health and /v1/qwen/capabilities (snapref_multi)
  gateway source includes multi-reference path
  SnapRef Moss plugin supports multi_character
  snapref_moss_v4_fp8.safetensors adapter exists
  onnxruntime availability (only needed for RGB references with auto background removal)

Exit code 0 if all critical checks pass, else 1. Never prints token or password.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import paramiko

SKILL_ROOT = Path(__file__).resolve().parents[1]
BASE = "/root/autodl-tmp/spicy/base"
VENV_PY = "/root/autodl-tmp/spicy/venv/bin/python"
API = "http://127.0.0.1:19596"
PLUGIN_DIR = f"{BASE}/ComfyUI/custom_nodes/snapref_moss"
ADAPTER_NAMES = ("snapref_moss_v4_fp8.safetensors", "snapref_moss_v4.safetensors")

checks: list[dict] = []


def add(group: str, name: str, level: str, detail: str, fix: str = "") -> None:
    """level: OK / WARN / FAIL"""
    checks.append({"group": group, "name": name, "level": level, "detail": detail, "fix": fix})


def run(c, cmd: str, timeout: int = 30) -> tuple[int, str, str]:
    _stdin, out, err = c.exec_command(cmd, timeout=timeout)
    text = out.read().decode("utf-8", "replace")
    error = err.read().decode("utf-8", "replace")
    return out.channel.recv_exit_status(), text, error


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", action="store_true", help="print JSON only")
    ap.add_argument("--timeout", type=int, default=25)
    args = ap.parse_args()

    # ---------- local ----------
    local_required = [
        ("references/han-underwear-front-rgba.png", "韩疏竹纯内衣参考"),
        ("references/teacher-F1-front-rgba.png", "先生 F1 参考"),
        ("references/style-gpt-image-krad-mg1.png", "GPT-image 画风卡"),
        ("prompts/R18-01-trial10-旧仓初调-charref-style.txt", "v10 提示词模板"),
        ("prompts/negative-v10.txt", "v10 负向词"),
    ]
    for rel, label in local_required:
        p = SKILL_ROOT / rel
        if p.is_file() and p.stat().st_size > 0:
            add("local", label, "OK", f"{rel} ({p.stat().st_size} B)")
        else:
            add("local", label, "FAIL", f"missing {p}",
                "检查 skill 是否完整；重新复制缺失的输入文件")
    client = SKILL_ROOT / "scripts" / "moss_client.py"
    if client.is_file():
        add("local", "moss_client.py", "OK", str(client))
    else:
        add("local", "moss_client.py", "FAIL", f"missing {client}",
            "从 C:\\code\\image-moss-dev\\code\\moss-gateway\\moss_client.py 复制")

    password = os.environ.get("MOSS_SSH_PASS", "")
    host = os.environ.get("MOSS_SSH_HOST", "connect.westd.seetacloud.com")
    port = int(os.environ.get("MOSS_SSH_PORT", "33338"))
    user = os.environ.get("MOSS_SSH_USER", "root")
    if not password:
        add("ssh", "MOSS_SSH_PASS", "FAIL", "environment variable not set",
            "$env:MOSS_SSH_PASS = '<服务器 root 密码>'  (密码只走环境变量，不写进文件)")
    else:
        add("ssh", "MOSS_SSH_PASS", "OK", f"set (length {len(password)})")

    c = None
    if password:
        try:
            c = paramiko.SSHClient()
            c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
            c.connect(host, port=port, username=user, password=password,
                      timeout=args.timeout, banner_timeout=args.timeout, auth_timeout=args.timeout,
                      look_for_keys=False, allow_agent=False)
            add("ssh", "connect", "OK", f"{user}@{host}:{port}")
        except Exception as exc:  # noqa: BLE001
            add("ssh", "connect", "FAIL", f"{type(exc).__name__}: {exc}",
                "检查 MOSS_SSH_HOST/PORT/USER/PASS 与网络；AutoDL 实例是否开机/端口是否正确")
            c = None

    rc_all = None
    if c is not None:
        def r(cmd: str, t: int = 30) -> tuple[int, str, str]:
            try:
                return run(c, cmd, t)
            except Exception as exc:  # noqa: BLE001
                return 255, "", f"{type(exc).__name__}: {exc}"

        # base + token + verified + venv python
        rc, out, err = r(f"test -d {BASE} && echo OK")
        add("remote", "base dir", "OK" if rc == 0 else "FAIL", BASE,
            f"确认 MOSS_ROOT 是 {BASE}；若路径不同改脚本常量")

        rc, out, err = r(f"test -x {VENV_PY} && echo OK")
        add("remote", "venv python", "OK" if rc == 0 else "FAIL", VENV_PY,
            f"此镜像没有 python3；编译/依赖检查用 {VENV_PY}")

        rc, out, err = r(f"stat -c %s {BASE}/token 2>/dev/null")
        tok_size = out.strip() if rc == 0 else "0"
        try:
            tok_ok = int(tok_size or 0) >= 32
        except ValueError:
            tok_ok = False
        add("remote", "token", "OK" if tok_ok else "FAIL", f"{BASE}/token size={tok_size}",
            "token 缺失/太短：检查部署是否完整；不要把 token 打印或入库")

        rc, out, err = r(f"test -f {BASE}/verified && echo OK")
        add("remote", "verified flag", "OK" if rc == 0 else "FAIL", f"{BASE}/verified",
            "缺少 verified 表示模型准备未完成；检查基础权重和部署脚本")

        # gateway process
        rc, out, err = r(f"cat {BASE}/service.pid 2>/dev/null")
        pid = out.strip()
        alive = False
        if pid.isdigit():
            rc2, out2, err2 = r(f"ps -o args= -p {pid} 2>/dev/null")
            alive = "moss_gateway.py" in out2
        if not alive:
            rc3, out3, err3 = r("pgrep -af 'venv/bin/python -u moss_gateway.py' | head -1")
            alive = "moss_gateway.py" in out3
            if alive:
                pid = out3.split(None, 1)[0]
        add("remote", "gateway process", "OK" if alive else "FAIL",
            f"PID {pid}" if alive else "moss_gateway.py not running",
            f"cd {BASE} && bash moss-start.sh; 若起不来查看 {BASE}/service.log")

        # gateway API helpers
        api_prefix = f'TOK=$(cat {BASE}/token); curl -sS --max-time 8 -H "Authorization: Bearer $TOK" '
        health = {}
        rc, out, err = r(api_prefix + f"{API}/v1/qwen/health; echo")
        if rc == 0 and out.strip():
            try:
                health = json.loads(out.strip().splitlines()[-1])
                add("gateway-api", "health", "OK" if health.get("status") == "ok" else "WARN",
                    json.dumps(health, ensure_ascii=False))
                if not health.get("ready"):
                    add("gateway-api", "ready", "FAIL", "ready=false",
                        "模型准备未完成，检查 service.log、基础权重、verified 文件")
                elif not health.get("loaded"):
                    add("gateway-api", "loaded", "WARN", "loaded=false（正常：首个作业会花约 80s 加载）")
                if health.get("busy"):
                    add("gateway-api", "busy", "WARN", "busy=true：有作业在跑；先等到空闲或取消后再重启网关")
            except Exception as exc:  # noqa: BLE001
                add("gateway-api", "health", "FAIL", f"bad JSON: {out[:200]!r} ({exc})",
                    "网关未启动/端口不对/服务启动报错；查看 service.log")
        else:
            add("gateway-api", "health", "FAIL", (out + err).strip()[:300] or "empty response",
                "网关进程可能在但回环端口未监听；查看 service.log")
            add("gateway-api", "ready", "FAIL", "cannot query health")
            add("gateway-api", "loaded", "WARN", "cannot query health")

        caps = {}
        rc, out, err = r(api_prefix + f"{API}/v1/qwen/capabilities; echo")
        if rc == 0 and out.strip():
            try:
                caps = json.loads(out.strip().splitlines()[-1])
            except Exception:
                caps = {}
        feats = caps.get("features", []) if isinstance(caps, dict) else []
        add("gateway-api", "capabilities", "OK" if caps else "FAIL",
            json.dumps(caps, ensure_ascii=False)[:500] if caps else (out + err).strip()[:200])
        if "snapref_multi" in feats:
            add("gateway-api", "snapref_multi", "OK", "multi-reference refs API available")
        else:
            add("gateway-api", "snapref_multi", "FAIL", "missing from capabilities.features",
                "网关是旧版单参考！部署 C:\\code\\image-moss-dev\\code\\moss-gateway\\moss_gateway.py："
                f"备份 {BASE}/moss_gateway.py → 上传 → {VENV_PY} -m py_compile → kill $(cat service.pid) → bash moss-start.sh")
        add("gateway-api", "snapref_v4", "OK" if "snapref_v4" in feats else "FAIL",
            "present" if "snapref_v4" in feats else "missing",
            "确认 SnapRef Moss v4 适配器与插件已加载")

        # gateway source contains patch
        rc, out, err = r(f"grep -c '_refs' {BASE}/moss_gateway.py; grep -c 'snapref_multi' {BASE}/moss_gateway.py")
        counts = [x.strip() for x in out.split() if x.strip().isdigit()]
        patched = len(counts) >= 2 and int(counts[0]) > 0 and int(counts[1]) > 0
        add("remote", "gateway source multi-ref patch", "OK" if patched else "FAIL",
            f"_refs hits/features hits = {counts}",
            "替换为 image-moss-dev/code/moss-gateway/moss_gateway.py；替换后必须重启进程才生效")

        # plugin
        rc, out, err = r(f"test -f {PLUGIN_DIR}/nodes.py && grep -c 'multi_character' {PLUGIN_DIR}/nodes.py")
        plugin_ok = rc == 0 and out.strip().isdigit() and int(out.strip()) > 0
        add("plugin", "snapref_moss nodes.py", "OK" if plugin_ok else "FAIL",
            f"{PLUGIN_DIR}/nodes.py multi_character hits={out.strip()}",
            "安装/更新 ComfyUI custom_nodes/snapref_moss（README 要求 v4；需支持 multi_character / MAX_REFERENCES）")
        rc, out, err = r(f"grep -n 'MAX_REFERENCES' {PLUGIN_DIR}/nodes.py | head -1")
        add("plugin", "MAX_REFERENCES", "OK" if "4" in out else "WARN", out.strip() or "not found")

        # adapter
        found = []
        for root in (f"{BASE}/ComfyUI/models/snapref_moss", f"{BASE}/models/snapref_moss"):
            for nm in ADAPTER_NAMES:
                rc, out, err = r(f"test -f {root}/{nm} && stat -c %s {root}/{nm}")
                if rc == 0 and out.strip().isdigit():
                    found.append(f"{root}/{nm} ({out.strip()} B)")
        add("plugin", "SnapRef v4 adapter", "OK" if found else "FAIL",
            "; ".join(found) if found else "snapref_moss_v4*.safetensors not found",
            "放入 ComfyUI/models/snapref_moss/snapref_moss_v4_fp8.safetensors（4.0.1+ 才支持多角色）")

        # optional onnxruntime
        rc, out, err = r(f"{VENV_PY} -c 'import onnxruntime; print(onnxruntime.__version__)' 2>&1")
        onnx_ok = rc == 0
        add("plugin", "onnxruntime (optional)", "OK" if onnx_ok else "WARN",
            out.strip()[:120] if onnx_ok else "not installed; RGB refs with background=auto may read whole picture",
            "非必须：角色卡用透明底 RGBA 即可绕开；或安装 onnxruntime + isnetis.onnx 到 models/snapref_moss/")

        # recent log errors (only if something failed)
        if any(x["level"] == "FAIL" for x in checks):
            rc, out, err = r(f"tail -c 3000 {BASE}/service.log 2>/dev/null | tr '\\r' '\\n' | tail -12")
            add("remote", "service.log tail (diagnostic)", "WARN", out.strip()[-1200:] if out.strip() else "empty/no log")
        c.close()

    failures = [x for x in checks if x["level"] == "FAIL"]
    warnings = [x for x in checks if x["level"] == "WARN"]
    if args.json:
        print(json.dumps({"ok": not failures, "failures": len(failures), "warnings": len(warnings), "checks": checks},
                         ensure_ascii=False, indent=2))
    else:
        print(f"== MOSS SnapRef multi-ref environment check ({host}:{port}) ==")
        for x in checks:
            print(f"[{x['level']:4}] {x['group']:12} {x['name']}: {x['detail']}")
            if x.get("fix") and x["level"] in ("FAIL", "WARN"):
                print(f"       → {x['fix']}")
        print(f"-- summary: {len(checks)-len(failures)-len(warnings)} OK, {len(warnings)} WARN, {len(failures)} FAIL")
        if not failures:
            print("Environment OK for refs=[char,char,style]. 开始出图：见 SKILL.md §3 调用配方。")
        else:
            print("先解决 FAIL 项再出图；多数是网关旧版(snapref_multi 缺失)、网关没起、token/adapter 缺失。")
    return 0 if not failures else 1


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    raise SystemExit(main())
