"""Run one H3 edit job end to end (prepare -> submit -> wait) for several seeds.

Usage:
  python run_edit.py <image> <prompt-file> "tag:seed" ["tag2:seed2" ...]
Options via env:
  H3_REMOTE_EDIT  path to remote_edit.py (default: the h3-remote-image-edit skill copy)
  H3_OUT_DIR      job output root   (default: ./outputs/h3-jobs)
"""
import os
import subprocess
import sys

DEFAULT_REMOTE = os.path.join(os.path.expanduser("~"), ".config", "h3-image-edit", "remote_edit.py")
REMOTE = os.environ.get("H3_REMOTE_EDIT", DEFAULT_REMOTE)
OUT = os.environ.get("H3_OUT_DIR", os.path.join(os.getcwd(), "outputs", "h3-jobs"))


def call(*args):
    p = subprocess.run([sys.executable, REMOTE, *args], capture_output=True, text=True,
                       encoding="utf-8", errors="replace", env=os.environ.copy())
    if p.returncode != 0:
        print(p.stdout[-3000:])
        print(p.stderr[-3000:])
        raise SystemExit(f"failed: {' '.join(args)}")
    return p.stdout


def job(image, prompt, seed, tag):
    out = call("prepare", "--image", image, "--prompt-file", prompt,
               "--output-dir", OUT, "--seed", str(seed))
    line = [l for l in out.splitlines() if l.startswith("JOB_DIRECTORY")][0]
    directory = line.split(" ", 1)[1].strip()
    print(f"[{tag}] job {directory}", flush=True)
    call("submit", directory)
    res = call("wait", directory, "--timeout", "1800")
    print(f"[{tag}] done\n{res[-600:]}", flush=True)
    return directory


if __name__ == "__main__":
    if len(sys.argv) < 4:
        raise SystemExit(__doc__)
    image, prompt = sys.argv[1], sys.argv[2]
    for tag_seed in sys.argv[3:]:
        tag, seed = tag_seed.split(":")
        job(image, prompt, int(seed), tag)
