"""Deploy the idempotent H3 ComfyUI autostart hook to the AutoDL box."""
import json, os, sys
from pathlib import Path
import paramiko

DEFAULT_JSON = Path(os.path.expanduser("~")) / ".config" / "h3-image-edit" / "server.json"
CONFIG = json.loads(Path(os.environ.get("H3_SERVER_JSON", DEFAULT_JSON)).read_text())
LOCAL = Path(__file__).with_name("autostart.sh")
MARK = "# >>> h3-comfyui autostart (managed) >>>"
HOOK = f"{MARK}\n[ -x /root/h3-runtime/autostart.sh ] && setsid nohup /root/h3-runtime/autostart.sh >/dev/null 2>&1 &\n# <<< h3-comfyui autostart <<<\n"

AUTODL_SH = """#!/usr/bin/env bash
# AutoDL user boot hook. Executed by /init/bin/customer.cmd.sh on container start.
# Must never block or fail the boot: the launcher detaches itself.

# >>> h3-comfyui autostart (managed) >>>
if [ -x /root/h3-runtime/autostart.sh ]; then
  setsid nohup /root/h3-runtime/autostart.sh >/dev/null 2>&1 &
fi
# <<< h3-comfyui autostart <<<
"""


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
    code = out.channel.recv_exit_status()
    if code:
        raise RuntimeError(f"remote failed ({code}): {cmd}\n{o}\n{e}")
    return o


def main():
    c = client()
    try:
        # 1. upload launcher (LF endings enforced)
        text = LOCAL.read_text(encoding="utf-8").replace("\r\n", "\n")
        tmp = "/root/h3-runtime/.autostart.sh.new"
        with c.open_sftp() as sftp:
            with sftp.open(tmp, "w") as fh:
                fh.write(text)
        run(c, f"install -m 0755 {tmp} /root/h3-runtime/autostart.sh && rm -f {tmp}")
        run(c, "bash -n /root/h3-runtime/autostart.sh && echo autostart_syntax_ok")
        print(run(c, "ls -l /root/h3-runtime/autostart.sh; grep -c $'\\r' /root/h3-runtime/autostart.sh || true"))

        # 2. /etc/autodl.sh (AutoDL boot hook) — create or extend, idempotent
        existing = run(c, "[ -f /etc/autodl.sh ] && cat /etc/autodl.sh || true")
        if MARK in existing:
            body = existing if existing.endswith("\n") else existing + "\n"
            print("autodl.sh already managed")
        else:
            body = (existing + ("\n" if existing and not existing.endswith("\n") else "") + AUTODL_SH)
            print("autodl.sh will contain:")
            print(body)
        body = body.replace("\r\n", "\n")
        with c.open_sftp() as sftp:
            if existing:
                run(c, "cp -a /etc/autodl.sh /etc/autodl.sh.bak-$(date +%Y%m%d%H%M%S)")
            with sftp.open("/etc/autodl.sh", "w") as fh:
                fh.write(body)
        run(c, "chmod 0755 /etc/autodl.sh && bash -n /etc/autodl.sh && echo autodl_syntax_ok")

        # 3. ~/.bashrc fallback (interactive logins only; the file returns early for non-interactive)
        bashrc = run(c, "cat /root/.bashrc")
        if MARK in bashrc:
            print("bashrc already managed")
        else:
            run(c, "cp -a /root/.bashrc /root/.bashrc.bak-$(date +%Y%m%d%H%M%S)")
            payload = bashrc.replace("\r\n", "\n")
            if not payload.endswith("\n"):
                payload += "\n"
            payload += "\n" + HOOK
            with c.open_sftp() as sftp:
                with sftp.open("/root/.bashrc", "w") as fh:
                    fh.write(payload)
            run(c, "bash -n /root/.bashrc && echo bashrc_syntax_ok")

        print("=== final state ===")
        print(run(c, "tail -n 8 /root/.bashrc; echo ---; cat /etc/autodl.sh"))
    finally:
        c.close()


if __name__ == "__main__":
    main()
