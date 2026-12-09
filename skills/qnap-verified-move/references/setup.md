# 连接 QNAP 并让 DeepSeek 调用

## 首次连接

1. 在 QNAP 控制台的 **控制台 → 网络和文件服务 → Telnet/SSH** 中检查是否允许 SSH，并启用 SFTP。使用获准通过 SSH 登录、且对目标共享文件夹有读写权限的账号。QTS 5.2 对 SSH 登录账号有管理员权限要求。确认目标共享目录可以通过 SFTP 访问，例如 `/share/Archive/待归档`，示例路径需换成实际路径。[QNAP QTS SSH 设置](https://docs.qnap.com/operating-system/qts/5.2.x/en-us/configuring-ssh-connections-928DF42B.html)
2. 先核对 NAS 的 SSH 主机密钥指纹，再从运行 Agent 的机器用 OpenSSH 连接一次，将已确认的主机密钥写入 `known_hosts`。脚本默认读取 `~/.ssh/known_hosts`，也可用 `--known-hosts` 指定文件。`--host` 填该文件中对应的主机名或 IP，非默认端口加 `--port`，例如 `--port 2222`。脚本拒绝未知或不匹配的主机密钥。
3. 使用 SSH 密钥登录。通常可用本机 SSH agent 或默认密钥。指定密钥时加 `--key-file` 和本地密钥路径。带口令的私钥请先解锁并加载进本机 SSH agent，再省略 `--key-file`。将密钥和 `known_hosts` 放在迁移源目录之外。模型只需要连接字段及密钥文件位置。
4. 在运行 Agent 的环境中安装 Python 3.10+ 和依赖。在技能目录下执行 `python -m pip install -r scripts/requirements.txt`。首次可用小目录试跑 `--dry-run` 和 `--copy-only`，核对 NAS 路径及日志后再移正式目录。

## DeepSeek 的两种接入方式

- **DeepSeek Harness**。将整个 `qnap-verified-move` 文件夹放入用户级技能目录，通常是 `%USERPROFILE%\.dsh\skills`。若环境配置了 `DSH_HOME`，用其 `skills` 子目录。在 Harness 中说「用 qnap-verified-move，把本地目录……移动到 NAS 的……」。脚本须由能访问这些目录的本机终端执行。[Harness 技能发现规则](https://deepseek-harness.github.io/deepseek-harness/en/reference/subsystems/skills)
- **自建 DeepSeek API 应用**。注册名为 `qnap_verified_move` 的工具，模型参数包括 `source`、`dest`、`mode`，其中 `mode` 限定为 `dry-run`、`copy-only`、`apply`。为复制和移动调用加入 `plan_sha256`，取自前一次成功预览的 `start` 事件。应用端执行下面的参数列表，将退出码及 JSON 行日志返回给模型。SSH 配置和允许访问的源、目标范围由应用端控制。只有已收到用户本次移动授权的调用才能进入 `apply`。DeepSeek 函数调用生成参数，命令由你的应用执行。[DeepSeek Tool Calls](https://api-docs.deepseek.com/guides/tool_calls/)

```python
# 应用端在完成参数及授权检查后构建 argv，使用 shell=False 执行。
mode_flags = {"dry-run": "--dry-run", "copy-only": "--copy-only", "apply": "--apply"}
argv = [
    sys.executable, str(skill_dir / "scripts" / "qnap_move.py"),
    "--host", nas_host, "--port", str(nas_port), "--user", nas_user,
    "--source", source, "--dest", dest, mode_flags[mode],
]
if mode in ("copy-only", "apply"):
    argv.extend(["--expect-plan", plan_sha256])
```

## 运行结果与故障恢复

- **目标目录**可以使用 QNAP 共享文件夹入口。脚本通过 SFTP 解析此入口，并在 `start.dest` 记录实际目录。子路径上的符号链接会阻止迁移。源目录请选本机文件系统。通过 SMB、NFS 或其他方式挂载的 NAS 目录可能和目标指向同一份文件。
- **校验**通过 SFTP 分段读回 NAS 文件并计算 SHA-256。新文件上传后读回一次，正式删除前读回最终文件一次。因此每迁移 1 GB 新数据，一般会上传约 1 GB、再从 NAS 读回约 2 GB。脚本只需 NAS 的 SFTP 子系统。内容和相对路径参与迁移，NAS 文件采用目标存储的权限设置。需要保留时间戳、ACL、扩展属性或 Windows 备用数据流的任务，需使用支持对应元数据的迁移工具。
- **中断**后可重跑相同路径。新任务扫描当时在源目录中的文件，并对已存在的 NAS 文件重新校验。进程被强制结束或 SSH 断开时，NAS 上可能留下 `.qnap-move-*.part`。以该次日志里的 `staging` 路径为准，确认相关进程已退出后，可单独清理确切的临时文件。
- **范围**以本次执行起初扫描到的普通文件为准。预览和实际运行分别扫描。`--expect-plan` 校对两次扫描的普通文件清单与文件状态、连接参数、SSH 主机密钥和解析后的 NAS 路径。该指纹用来核对操作范围，文件内容仍在迁移阶段独立计算 SHA-256。在预览与实际执行之间以及执行期间保持两端目录和文件稳定。文件系统无法把跨网络验证和本地删除合并成一次原子操作。

## 现成工具对比

| 工具 | 适用方式 |
| --- | --- |
| `rsync` | 两端都有 `rsync` 时适合大量文件及增量传输。它会校验传输重建结果，`--checksum` 主要用于决定哪些文件需要重新传输。`--remove-source-files` 针对已同步文件逐个移除，适合接受其内置校验及删除时序的任务。[rsync 手册](https://rsync.samba.org/ftp/rsync/rsync.1.html) |
| `rclone` | 适合作为 Windows 到 QNAP SFTP 的现成复制工具。可以配置 `known_hosts_file`，再调用 `rclone copy --immutable` 和 `rclone check --one-way --download` 做复制及逐文件内容检查。`rclone move` 的删除随成功复制进行。SFTP 本身没有通用的文件哈希接口，rclone 需要远端 shell 支持才能在 NAS 计算相应哈希。[SFTP 后端](https://rclone.org/sftp/) · [copy](https://rclone.org/commands/rclone_copy/) · [check](https://rclone.org/commands/rclone_check/) · [move](https://rclone.org/commands/rclone_move/) |
| 本技能的脚本 | 一条命令执行整批复制与 SHA-256 校验，全部通过才进入逐个复核和删除的阶段。每个已校验和已删除文件都有独立日志。 |
