#!/usr/bin/env python3
"""Submit a job to the private MOSS-Image gateway on the user's AutoDL host.

The SSH password is read from MOSS_SSH_PASS; it is never written to disk.
Transport is SSH + loopback curl on the GPU host, so port 19596 stays private.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import uuid
from pathlib import Path

import paramiko


HOST = os.environ.get("MOSS_SSH_HOST", "connect.westd.seetacloud.com")
PORT = int(os.environ.get("MOSS_SSH_PORT", "33338"))
USER = os.environ.get("MOSS_SSH_USER", "root")
BASE = "/root/autodl-tmp/spicy/base"
REMOTE_JOBS = "/root/autodl-tmp/moss_assets/jobs"
TOKEN_FILE = f"{BASE}/token"
LOCAL_API = "http://127.0.0.1:19596"


def connect() -> paramiko.SSHClient:
    password = os.environ.get("MOSS_SSH_PASS")
    if not password:
        raise SystemExit("MOSS_SSH_PASS is not set")
    c = paramiko.SSHClient()
    c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    c.connect(
        HOST, port=PORT, username=USER, password=password,
        timeout=25, banner_timeout=25, auth_timeout=25,
        look_for_keys=False, allow_agent=False,
    )
    return c


def run(c: paramiko.SSHClient, command: str, timeout: int = 120) -> str:
    _, out, err = c.exec_command(command, timeout=timeout)
    text = out.read().decode("utf-8", "replace")
    error = err.read().decode("utf-8", "replace")
    status = out.channel.recv_exit_status()
    if status:
        raise RuntimeError(f"remote command failed ({status}): {command[:180]}\n{error[-2500:]}\n{text[-800:]}")
    return text


def api(c: paramiko.SSHClient, method: str, path: str, data_file: str | None = None,
        output_file: str | None = None, timeout: int = 120) -> str:
    # Double quotes around $TOK are expanded by the remote login shell only.
    parts = [
        f'TOK=$(cat "{TOKEN_FILE}");',
        f'curl -sS --max-time {timeout} -X {method}',
        '-H "Authorization: Bearer $TOK"',
    ]
    if data_file:
        parts.append('-H "Content-Type: application/json"')
        parts.append(f'--data-binary @"{data_file}"')
    if output_file:
        parts.append(f'--output "{output_file}"')
    parts.append(f'"{LOCAL_API}{path}"')
    return run(c, " ".join(parts), timeout=timeout + 15)


def upload_reference(c: paramiko.SSHClient, sftp: paramiko.SFTPClient, path: Path) -> str:
    raw = path.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    remote = f"{REMOTE_JOBS}/{sha}.png"
    sftp.put(str(path), remote)
    # curl needs a binary upload rather than the JSON helper.
    cmd = (
        f'TOK=$(cat "{TOKEN_FILE}"); '
        'curl -sS --max-time 120 -X PUT -H "Authorization: Bearer $TOK" '
        f'-H "Content-Type: image/png" --data-binary @"{remote}" '
        f'"{LOCAL_API}/v1/qwen/assets/{sha}?kind=image"'
    )
    body = run(c, cmd)
    if sha not in body:
        raise RuntimeError(f"reference upload rejected: {body[:1000]}")
    return sha


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt-file", required=True, type=Path)
    ap.add_argument("--negative-file", type=Path)
    ap.add_argument("--reference", type=Path)
    ap.add_argument("--ref-mode", choices=("character", "style"), default="character")
    ap.add_argument("--ref-strength", type=float, default=1.0)
    ap.add_argument("--char-ref", type=Path, action="append", default=[],
                    help="additional character reference card (repeatable; switches to Mix multi-character)")
    ap.add_argument("--style-ref", type=Path, action="append", default=[],
                    help="style reference card for Mix mode (repeatable)")
    ap.add_argument("--width", type=int, default=1168)
    ap.add_argument("--height", type=int, default=1760)
    ap.add_argument("--steps", type=int, default=28)
    ap.add_argument("--guidance", type=float, default=4.0)
    ap.add_argument("--seed", type=int, default=2026123001)
    ap.add_argument("--lora-scale", type=float, default=0.8)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--meta", required=True, type=Path)
    ap.add_argument("--job-id", default=None)
    ap.add_argument("--poll-seconds", type=int, default=5)
    ap.add_argument("--max-wait", type=int, default=900)
    args = ap.parse_args()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.meta.parent.mkdir(parents=True, exist_ok=True)
    job_id = args.job_id or uuid.uuid4().hex
    if len(job_id) != 32 or any(ch not in "0123456789abcdef" for ch in job_id):
        raise SystemExit("job id must be lowercase 32-char hex")

    prompt = args.prompt_file.read_text(encoding="utf-8").strip()
    negative = args.negative_file.read_text(encoding="utf-8").strip() if args.negative_file else ""
    payload = {
        "model": "moss-image-base",
        "id": job_id,
        "prompt": prompt,
        "negative_prompt": negative,
        "width": args.width,
        "height": args.height,
        "steps": args.steps,
        "seed": args.seed,
        "guidance": args.guidance,
        "scheduler": "linear",
    }
    if args.lora_scale:
        # SHA-256 of the provisioned tinkle_v2-comfy.safetensors on this host.
        payload["loras"] = [{"sha": "445cef8ab73905d5fc04d414190a4a30e11a9e524177f0c25e3d827bc8b5fad6",
                             "scale": args.lora_scale}]
    refs = []
    if args.reference:
        refs.append((args.reference, args.ref_mode, args.ref_strength))
    for p in args.char_ref:
        refs.append((p, "character", args.ref_strength))
    for p in args.style_ref:
        refs.append((p, "style", args.ref_strength))

    c = connect()
    try:
        sftp = c.open_sftp()
        run(c, f"mkdir -p {REMOTE_JOBS}")
        health = api(c, "GET", "/v1/qwen/health")
        info = json.loads(health)
        if not info.get("ready"):
            raise RuntimeError(f"gateway not ready: {health[:1000]}")
        uploaded_refs = []
        for ref_path, ref_mode, ref_strength in refs:
            ref_sha = upload_reference(c, sftp, ref_path)
            uploaded_refs.append({"path": str(ref_path), "sha": ref_sha, "mode": ref_mode, "strength": ref_strength})
            print(f"uploaded ref {ref_path.name} -> {ref_sha[:16]}… ({ref_mode}, {ref_strength})", flush=True)
        if len(uploaded_refs) == 1:
            r = uploaded_refs[0]
            payload["source_sha"] = r["sha"]
            payload["snapref_mode"] = r["mode"]
            payload["snapref_strength"] = r["strength"]
        elif len(uploaded_refs) > 1:
            payload["refs"] = [{"sha": r["sha"], "role": "char" if r["mode"] == "character" else "style",
                                "strength": r["strength"]} for r in uploaded_refs]
            payload["snapref_strength"] = 1.0
        request_path = args.meta.with_suffix(".request.json")
        request_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        remote_request = f"{REMOTE_JOBS}/{job_id}.json"
        sftp.put(str(request_path), remote_request)
        response = api(c, "POST", "/v1/qwen/jobs", data_file=remote_request)
        try:
            first = json.loads(response)
        except Exception:
            raise RuntimeError(f"bad submit response: {response[:1500]}")
        if first.get("error"):
            raise RuntimeError(f"submit rejected: {first}")
        started = time.monotonic()
        seen = {}
        while True:
            status_text = api(c, "GET", f"/v1/qwen/jobs/{job_id}", timeout=30)
            try:
                state = json.loads(status_text)
            except Exception:
                raise RuntimeError(f"bad status response: {status_text[:1000]}")
            status = state.get("status")
            key = (status, state.get("phase"), state.get("step"))
            if key != seen.get("key"):
                print(f"[{time.monotonic()-started:6.1f}s] status={status} step={state.get('step')}/{state.get('sampling_steps')} phase={state.get('phase')}", flush=True)
                seen = {"key": key}
            if status == "complete":
                remote_png = f"{REMOTE_JOBS}/{job_id}.png"
                api(c, "GET", f"/v1/qwen/jobs/{job_id}/image", output_file=remote_png, timeout=180)
                sftp.get(remote_png, str(args.out))
                elapsed = round(time.monotonic() - started, 2)
                meta = {
                    "job_id": job_id, "status": status, "elapsed_seconds": elapsed,
                    "width": args.width, "height": args.height, "steps": args.steps,
                    "guidance": args.guidance, "seed": args.seed, "lora_scale": args.lora_scale,
                    "reference": str(args.reference) if args.reference else None,
                    "reference_sha256": uploaded_refs[0]["sha"] if len(uploaded_refs) == 1 else None,
                    "ref_mode": args.ref_mode if args.reference else None,
                    "ref_strength": args.ref_strength if args.reference else None,
                    "references": uploaded_refs,
                    "prompt_file": str(args.prompt_file), "negative_file": str(args.negative_file) if args.negative_file else None,
                    "output": str(args.out),
                }
                args.meta.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
                print(json.dumps(meta, ensure_ascii=False, indent=2))
                return
            if status in ("failed", "cancelled"):
                raise RuntimeError(f"generation {status}: {state.get('error') or state}")
            if time.monotonic() - started > args.max_wait:
                raise TimeoutError(f"job still {status} after {args.max_wait}s")
            time.sleep(args.poll_seconds)
    finally:
        c.close()


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    main()
