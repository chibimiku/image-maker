"""Run one ad-hoc command on the AutoDL box over SSH (diagnostics only).

Env:
  H3_SSH_PASSWORD  required
  H3_SERVER_JSON   path to server.json of the h3-remote-image-edit skill
  PROBE_TIMEOUT    seconds, default 120

Examples:
  python h3probe.py "pgrep -af 'main\\.py .*--port 8188'"
  python h3probe.py "tail -n 40 /root/h3-runtime/image-edit/comfy.log"
  python h3probe.py "df -h / /root/autodl-tmp"
"""
import json
import os
import sys
from pathlib import Path

import paramiko

DEFAULT_JSON = Path(os.path.expanduser("~")) / ".config" / "h3-image-edit" / "server.json"
CONFIG = json.loads(Path(os.environ.get("H3_SERVER_JSON", DEFAULT_JSON)).read_text())


def client():
    c = paramiko.SSHClient()
    c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    c.connect(CONFIG["host"], port=CONFIG["port"], username=CONFIG["user"],
              password=os.environ["H3_SSH_PASSWORD"], timeout=25,
              allow_agent=False, look_for_keys=False)
    c.get_transport().set_keepalive(20)
    return c


def run(c, cmd, timeout=120):
    _, out, err = c.exec_command(cmd, timeout=timeout)
    o = out.read().decode("utf-8", "replace")
    e = err.read().decode("utf-8", "replace")
    return out.channel.recv_exit_status(), o, e


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "true"
    timeout = int(os.environ.get("PROBE_TIMEOUT", "120"))
    c = client()
    try:
        code, o, e = run(c, cmd, timeout)
        print(o, end="")
        if e.strip():
            print("--- stderr ---")
            print(e, end="")
        print(f"[exit {code}]")
    finally:
        c.close()
