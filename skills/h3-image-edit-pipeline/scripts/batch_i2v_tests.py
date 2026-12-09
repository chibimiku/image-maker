"""Batch-run H3 I2V tests: one line per job -> image + prompt + lora + seed + tag."""
import os
import subprocess
import sys
from pathlib import Path

SCRIPT = Path(r"D:\tools\video-maker\skills\h3-image-edit-pipeline\scripts\run_i2v.py")
POOL = Path(r"D:\tools\video-maker\outputs\h3-video\char-pool")

JOBS = [
    ("c1-pinkhair.png", "p-oral-1.txt", "2d-oral-sex-v1.safetensors", 42, "oral1"),
    ("c2-two-girls.png", "p-oral-2.txt", "2d-oral-sex-v1.safetensors", 7, "oral2"),
    ("c3-kimono.png", "p-oral-3.txt", "2d-oral-sex-v1.safetensors", 1234, "oral3"),
    ("c1-pinkhair.png", "p-sex-1.txt", "dialectical-love-i2v-mh3.safetensors", 42, "sex1"),
    ("c4-snake.png", "p-sex-2.txt", "dialectical-love-i2v-mh3.safetensors", 2024, "sex2"),
    ("c5-gothic.png", "p-sex-3.txt", "dialectical-love-i2v-mh3.safetensors", 31337, "sex3"),
]


def run(job):
    img, prompt, lora, seed, tag = job
    cmd = [sys.executable, str(SCRIPT),
           "--image", str(POOL / img),
           "--prompt-file", str(POOL / prompt),
           "--lora", lora,
           "--strength", "1.0",
           "--seconds", "5",
           "--width", "832", "--height", "544",
           "--seed", str(seed), "--steps", "8",
           "--tag", tag]
    print(f"=== {tag}: {img} + {lora} seed={seed}", flush=True)
    p = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8",
                       errors="replace", env=os.environ.copy())
    tail = [l for l in p.stdout.splitlines() if l.startswith(("PROMPT_ID", "done", "JOB_DIRECTORY", "frames="))]
    print("\n".join(tail) or p.stdout[-800:], flush=True)
    if p.returncode != 0:
        print("STDERR:", p.stderr[-800:], flush=True)
    return p.returncode == 0


if __name__ == "__main__":
    only = sys.argv[1:] or None
    ok = fail = 0
    for job in JOBS:
        if only and job[4] not in only:
            continue
        if run(job):
            ok += 1
        else:
            fail += 1
    print(f"\nbatch done: ok={ok} failed={fail}")
