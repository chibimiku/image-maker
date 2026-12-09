# 服务器与运维

## 连接

连接信息**不进版本库**。本 skill 的脚本从环境变量指向的本地文件读取：

```bash
export H3_SERVER_JSON=~/.config/h3-image-edit/server.json   # 权限 600
export H3_SSH_PASSWORD='...'                                # 只放进程环境
```

`server.json` 的字段结构见同目录的 `server.example.json`，全部用占位符：

```json
{
  "host": "<REMOTE_HOST>",
  "port": 12345,
  "user": "<REMOTE_USER>",
  "host_key_sha256": "<SHA256_FINGERPRINT>",
  "runtime": "/root/h3-runtime",
  "models": "/root/autodl-tmp/h3/models",
  "output": "/root/autodl-tmp/h3/results",
  "api": "http://127.0.0.1:8188"
}
```

- 真实主机、端口、用户名、指纹只存在于本机那份 `server.json` 里，写进仓库等于把 SSH 入口公开，只靠密码挡着。
- 密码只通过进程环境 `H3_SSH_PASSWORD` 传，不落盘、不写进 job.json。
- `host_key_sha256` 也要当作敏感信息：它虽然不能直接登录，但能确认目标身份、便于精确对准爆破。
- 换机器时改本地 `server.json` 即可，仓库里的文档不需要动。


## 存储布局

三块盘，容量与用途完全不同，别放错：

| 挂载点 | 类型 | 典型容量 | 用途 |
|---|---|---|---|
| `/` | 系统盘 overlay | ~30 G（很紧） | 运行时、ComfyUI、venv、日志 |
| `/root/autodl-tmp` | 本地数据盘 | ~50 G（很紧） | 权重（UNET / 文本编码器 / VAE） |
| `/root/autodl-fs` → `/autodl-fs/data` | NAS 网络盘 | 200 G（宽裕） | 大体积 LoRA、备份、可跨实例共享 |

大文件一律放 NAS，本地盘只留运行时需要热加载的权重。当前 LoRA 已经这样处理：

```
/root/autodl-fs/h3-loras/              真实文件（NAS）
/root/autodl-tmp/h3/models/loras ->    符号链接指向上面的目录
```

好处是 ComfyUI 的 `model-paths.yaml` 一个字都不用改，重启后照样扫描到。代价是首次加载走网络盘，比本地盘慢一点。

搬家与回滚：

```bash
# 搬到 NAS 并留下符号链接（本机已执行过，重复执行会跳过）
if [ ! -L /root/autodl-tmp/h3/models/loras ]; then
  mv /root/autodl-tmp/h3/models/loras /root/autodl-tmp/h3/models/loras.local
  mkdir -p /root/autodl-fs/h3-loras
  mv /root/autodl-tmp/h3/models/loras.local/* /root/autodl-fs/h3-loras/
  rmdir /root/autodl-tmp/h3/models/loras.local
  ln -s /root/autodl-fs/h3-loras /root/autodl-tmp/h3/models/loras
fi

# 验证 ComfyUI 仍能看到 LoRA
curl -s http://127.0.0.1:8188/object_info/LoraLoaderModelOnly | \
  <venv>/bin/python -c "import json,sys;print(json.load(sys.stdin)['LoraLoaderModelOnly']['input']['required']['lora_name'][0])"

# 回滚
rm /root/autodl-tmp/h3/models/loras
mv /root/autodl-fs/h3-loras /root/autodl-tmp/h3/models/loras
```

注意 NAS 的挂载时序：如果开机时 NAS 还没挂上，ComfyUI 起来后 LoRA 列表会是空的。真遇到就重启 ComfyUI 一次。

## 从 Civitai 取模型

`scripts/fetch_civitai.sh <versionId> <outDir> [filename]`，认证两选一：

```bash
# 推荐：API key（Civitai 账户设置 → API Keys）
CIVITAI_TOKEN=xxxx python-less scripts/fetch_civitai.sh 3354340 /root/autodl-fs/h3-loras resqor_lora_v1_500.safetensors

# 备选：Netscape cookies（只有公开/免登录模型够用）
CIVITAI_COOKIE=/root/.civ-cookies.txt scripts/fetch_civitai.sh 3354340 /root/autodl-fs/h3-loras
```

踩过的坑：

- 域名用 `civitai.red`。`civitai.com` 在国内直连是 000（需要代理）。
- **浏览器导出的 cookie 里往往只有 `__Host-civ-token`**，那是设备/身份 token，不是登录会话。用它打 `/api/v1/models/<id>` 能读到元数据（200），但下载仍然 307 跳 `/login?reason=download-auth`；`/api/auth/session` 返回 `{}`、`/api/v1/me` 返回 401，等于没登录。
- 判断「是模型限制还是认证问题」：换一个已知公开模型（随便一个热门 LoRA 的 versionId）试同一个接口，如果它 307 到 `*.r2.cloudflarestorage.com` 的签名 URL，就说明你的网络和接口都正常，纯粹是这个模型要求登录。
- 脚本会校验返回大小和 safetensors 头长度，避免把登录页 HTML 存成 `.safetensors`。

## 运行时结构

```
/root/h3-runtime/              系统盘，约 30 G
  ComfyUI/                     ComfyUI 0.45.0
  venv/
  start.sh                     启动脚本（exec python main.py --listen 127.0.0.1 --port 8188）
  autostart.sh                 幂等启动器（本 skill 提供）
  image-edit/
    comfy.log                  ComfyUI 日志
    autostart.log              自启日志
    jobs/<JOB_ID>/api.json     提交的节点图
/root/autodl-tmp/h3/           数据盘，约 50 G
  models/                      UNET / 文本编码器 / 视频 VAE / LoRA
  results/                     输出 PNG（会堆积，注意清理）
```

模型四件套（SHA256 见 `models.json`）：

- `diffusion_models/minimax_h3_hybrid_fl2va_ref2va_b25-49-int8.safetensors`
- `text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors`
- `vae/minimax_h3_video_vae_int8_convrot.safetensors`
- `loras/pika_h3_flex_turbo_8step_hd_ref2va.safetensors`

## 开机自启

三层，全部幂等：

1. `/etc/autodl.sh`（AutoDL 官方用户启动钩子，由 `/init/bin/customer.cmd.sh` 执行）→ 调用启动器
2. `/root/h3-runtime/autostart.sh` → 探活、等数据盘、等 GPU、`setsid nohup` 起服务、写日志
3. `~/.bashrc` 末尾 → SSH 登录时兜底（只在交互 shell 生效）

部署 / 修复：

```powershell
$env:H3_SSH_PASSWORD = '<密码>'
python scripts/deploy_autostart.py
```

`autostart.sh` 的关键点（踩过的坑都在这）：`flock` 单实例；启动子进程时 `9>&-` 关掉锁的 fd，否则 ComfyUI 会一直持有锁；`start.sh` 用 `exec`，PID 即服务 PID；日志超 20 MB 自动轮转，因为系统盘只剩 2 G 左右。

## 诊断命令

```powershell
python scripts/h3probe.py "pgrep -af 'main\.py .*--port 8188'"
python scripts/h3probe.py "curl -s -m 5 -o /dev/null -w 'http %{http_code}\n' http://127.0.0.1:8188/system_stats"
python scripts/h3probe.py "tail -n 40 /root/h3-runtime/image-edit/comfy.log"
python scripts/h3probe.py "df -h / /root/autodl-tmp"
python scripts/h3probe.py "tail -n 10 /root/h3-runtime/image-edit/autostart.log"
```

## 常见报错

| 现象 | 含义 | 处理 |
|---|---|---|
| `ConnectionRefusedError ... 8188` | ComfyUI 没起 | `remote_edit.py start`，或 `/root/h3-runtime/autostart.sh` |
| `start` 报 paramiko `TimeoutError` 但进程存在 | 后台进程继承了 stdout，读取 EOF 超时 | 已验证服务已起，忽略；先 `pgrep` + `curl` |
| job `failed`，日志里 `CUDA out of memory` | 画布/参考图太多 | 降 `--megapixels`、减少参考图、清队列 |
| 输出尺寸与 job.json 不符 | 画布算法与 prompt 冲突 | 检查 `--width/--height` 是否 32 的倍数 |
| `audio_src = x[1] IndexError` | 试图用 `VAEEncode` 的单视频 latent 做 inpaint | H3 无 inpaint 通道，改用合成（SKILL.md 第六节） |
| 磁盘满，保存失败 | results 堆积 | 清 `/root/autodl-tmp/h3/results` 旧任务 |

## 成本参考

- 单张编辑（2 MP、5 帧、8 步）约 30–60 秒，含排队与上传。
- 一轮 5 个 seed 约 4–5 分钟。
- 首轮启动要加载 21 G UNET，冷启动 50–60 秒。
