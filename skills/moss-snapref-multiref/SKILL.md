---
name: moss-snapref-multiref
description: >-
  Use when generating MOSS-Image illustrations through the self-hosted AutoDL gateway with
  SnapRef Moss v4 multi-reference — several separate character cards (role=char) plus an
  optional style card (role=style) in Mix mode. Covers the private gateway `refs` API,
  the char/char/style three-card recipe, character sheets as identity anchors, GPT-image
  style transfer, explicit-scene pose/clothing/anatomy prompting, and QA pitfalls.
  Triggers: MOSS, SnapRef, 多角色参考, 多参考槽, 多张参考图, charref, refs, Mix, style ref,
  画风引用, 画风迁移, 角色一致性, 双人参考, 固定反派, GPT-image 画风, moss_client --char-ref --style-ref.
license: Apache-2.0
---

# MOSS SnapRef 多角色 / 画风参考

用私人 AutoDL 网关的 MOSS-Image + **SnapRef Moss v4** 同时锁定 1–4 张参考图：
每张角色卡给一个独立身份（`role="char"`），另可挂画风卡（`role="style"`）。
本 skill 把 2026-12-30 R18-01《旧仓的两栏》从 v1 迭代到 v10 成功的输入、
提示词、参数与踩坑点固化下来。

> **不要混淆**：这里用的是 ComfyUI 插件 `snapref_moss` 的 v4 适配器
> （`snapref_moss_v4_fp8.safetensors`）。`image-moss-dev` 里 `code/charref/run_charref.py`
> 是另一个东西——7err4 的 CharRef v2 角色引用 LoRA，走 ComfyUI 原生 `TextEncodeMOSSImageEdit`。
> 两者不是同一条链路。

## 0. 失败了先做什么：检查环境 → 补缺 → 再出图

**不要一开始就盲改提示词或重复提交。** 先跑只读诊断脚本：

```powershell
$env:MOSS_SSH_PASS = '<服务器 root 密码>'
python -X utf8 C:\code\image-maker\skills\moss-snapref-multiref\scripts\check_moss_env.py
# 机器可读：加 --json
```

脚本逐项打印 `[OK]/[WARN]/[FAIL]`，并在 FAIL/WARN 下给出修复方向。当前正常环境应为
**21 OK / 1 WARN（onnxruntime 未装，可选） / 0 FAIL**。判定口径：

| 失败/告警 | 含义 | 怎么补 / 怎么处理 |
|---|---|---|
| `ssh MOSS_SSH_PASS: not set` 或 `ssh connect: FAIL` | 没设密码环境变量、主机/端口错、实例没开机 | 设 `MOSS_SSH_PASS`；核对 `MOSS_SSH_HOST/PORT/USER`；确认 AutoDL 实例已启动、端口没变 |
| `remote gateway process: FAIL` | `moss_gateway.py` 不在跑 | `cd /root/autodl-tmp/spicy/base && bash moss-start.sh`；起不来看 `tail -c 4000 service.log \| tr '\r' '\n' \| tail -30` |
| `gateway-api health: FAIL` | 进程/端口/服务异常 | 看 `service.log` 的 Traceback；确认 `token`、`verified` 存在；网关只监听回环 `127.0.0.1:19596`，远程 curl 才通 |
| `gateway-api snapref_multi: FAIL` | **旧版网关**只认识单张 `source_sha`——这就是本次一开始的状态 | 按下面 A 升级网关源码并重启；不升级的话三卡 `refs` 请求会被拒/无法多角色 |
| `gateway source multi-ref patch: FAIL` | 源码里没有 `_refs`/`snapref_multi` | 上传 `C:\code\image-moss-dev\code\moss-gateway\moss_gateway.py` 覆盖并重启（A） |
| `plugin snapref_moss nodes.py: FAIL` | 插件缺失或不支持 `multi_character` | 安装/更新 `ComfyUI/custom_nodes/snapref_moss/`（v4，≥4.0.1）见 B |
| `plugin SnapRef v4 adapter: FAIL` | 没有 `snapref_moss_v4*.safetensors` | 放 `ComfyUI/models/snapref_moss/snapref_moss_v4_fp8.safetensors`，重启网关（B） |
| `remote venv python: FAIL` | 这台镜像没有 `python3`，而 venv 路径不对 | 用实际 venv Python（本机为 `/root/autodl-tmp/spicy/venv/bin/python`）；不要用 `python3`，会报 `command not found` |
| `token: FAIL` / `verified flag: FAIL` | 部署不完整或模型准备未完成 | 从原部署恢复 `token`（敏感，不入库）与 `verified`；检查基础权重 |
| `gateway-api ready: FAIL` | 模型/权重未就绪 | 看 `service.log`；确认 MOSS-Image Base、VAE、CLIP 与 SnapRef 权重存在 |
| `gateway-api loaded: WARN` | 正常空闲（模型未驻留） | 首个作业会包含约 80s 加载时间，`--max-wait 720` 足够 |
| `gateway-api busy: WARN` | 有作业在跑 | 等 `busy:false` 再重启网关；或先取消旧作业（`POST /v1/qwen/jobs/{id}/cancel`） |
| 作业 `status=failed`、`bad status response`、`generation failed` | 运行时报错；网关重启会丢 `jobs` 内存表 | 看 `service.log` Traceback：显存不足/适配器不匹配/参考图无效；确认 `busy:false` 后重新提交；`bad status response` 多因服务重启后旧 job_id 不存在 |
| 400 / 参考图无效 | 上传资产过期（网关保留 15 分钟）或 `refs` 格式错 | 重新运行客户端会自动重传；确认每项是 `{sha, role:"char"\\|"style", strength:0–2}` |
| 图能出但画风卡没效果 | 没走 style 分支或权重太低 | 查请求 JSON `references` 第三张 `role=style`；确认网关 `mix_roles="char,char,style"`；调高 `style_strength`（0–2）或换更干净的单人画风图 |

### A. 升级/恢复多参考网关（本次一开始缺的就是这个）

本地已有 Git 版：`C:\code\image-moss-dev\code\moss-gateway\moss_gateway.py`（commit `9b1a882`）。
把它上传到远程 `$BASE/moss_gateway.py.new` 后，在服务器执行：

```bash
BASE=/root/autodl-tmp/spicy/base
PY=/root/autodl-tmp/spicy/venv/bin/python
cd "$BASE"

# ① 备份旧网关（只需首次）
cp -p moss_gateway.py moss_gateway.py.bak.$(date +%Y%m%d)_single_ref

# ② 编译新文件；成功后才能替换
"$PY" -m py_compile moss_gateway.py.new
cp -p moss_gateway.py.new moss_gateway.py

# ③ 重启（不要手动另起端口；用官方启动脚本）
kill "$(cat service.pid)" 2>/dev/null || true
sleep 1
bash moss-start.sh
sleep 1
cat service.pid

# ④ 验证 features 里出现 snapref_multi
TOK=$(cat token)
curl -sS -H "Authorization: Bearer $TOK" http://127.0.0.1:19596/v1/qwen/capabilities
```

**本次踩坑**：远程没有 `python3`，`python3 -m py_compile` 失败导致 `&& mv` 没执行，却又杀掉了旧进程，
结果重启回旧代码（capabilities 仍无 `snapref_multi`）。务必用 venv Python，并且编译通过再 kill。
替换完成后重新跑 `scripts/check_moss_env.py`，应看到 `snapref_multi: OK`。

**回滚**：

```bash
cd /root/autodl-tmp/spicy/base
cp -p moss_gateway.py.bak.20261230_single_ref moss_gateway.py
/root/autodl-tmp/spicy/venv/bin/python -m py_compile moss_gateway.py
kill "$(cat service.pid)" 2>/dev/null || true; sleep 1; bash moss-start.sh
```
回滚后只支持旧单参考 `source_sha`，`snapref_multi` 会再次缺少。

### B. 新增/修复 SnapRef 插件与适配器

1. 插件目录：`$BASE/ComfyUI/custom_nodes/snapref_moss/`，至少包含 `__init__.py`、`nodes.py`、`core/`、`web/` 与 `README.md`；检查 `grep -n 'multi_character' nodes.py` 有命中、`MAX_REFERENCES = 4`。
2. 适配器：`snapref_moss_v4_fp8.safetensors`（或 `snapref_moss_v4.safetensors`）放 `$BASE/ComfyUI/models/snapref_moss/`（本机也见到 `$BASE/models/snapref_moss/` 软链/镜像路径）。4.0.1+ 才修好多角色 group ref。
3. 放好后重启网关进程（`kill $(cat service.pid)` → `bash moss-start.sh`），再跑诊断脚本确认 `snapref_v4` 与 `snapref_multi` 都在。
4. `onnxruntime` 是可选项：只影响 RGB（非透明底）角色参考的自动抠图；角色卡用透明底 RGBA 就不用装。要装则 `$PY -m pip install onnxruntime` 并把 `isnetis.onnx` 放 `models/snapref_moss/`。

### C. 增设新的输入（后续扩展）

- **加角色卡**：把透明底 RGBA 全身/正面图放进 `references/`，命令里追加 `--char-ref <图>`；多张 `char` 会自动 `multi_character=True`。两个以上角色仍按顺序写“参考图1…参考图2…”，并保证发色/年龄/服饰差异在提示词里再强调一遍。超过 4 张卡（Advanced 上限）需改用普通 SnapRef 节点（最多 8 卡）或先拼参考板。
- **换画风卡**：直接替换 `--style-ref <图>`。优先选单人、无文字、无多格的干净插画；漫画页含分格/对白容易把布局带进来。要更浓可调 `style_strength`（网关 `refs` 请求字段，0–2，默认 1.0）。
- **角色卡制作**：从三视图/设定图裁出正面全身，白底转透明（参考 `image-moss-dev/code/moss-gateway/README.md` 或本 skill `references/*-rgba.png` 的 alpha 边缘）；裁掉水印/文字，否则可能被读进图里。
- **加同角色多视角**：同一角色的多张图应走单角色多卡，不要打开 `multi_character`（否则会被当成多个人）；不同独立角色才开。

### D. 每次都记下来

失败排查也要落盘：命令、`check_moss_env.py` 结果摘要、jobs id、报错 tail、改了哪个文件/seed/prompt、是否回滚。生成批次沿用
`raw/<场景>/<页>.png + .json + .request.json`、`qa/batch.log`、批次 `README.md` 的表格式；参考图与提示词放 `references/`、`prompts/`。

## 1. 输入清单（本 skill 自带）

| 作用 | 文件（相对 skill 根） | 尺寸 / 来源 | 角色 |
|---|---|---|---|
| 女主身份卡 | [references/han-underwear-front-rgba.png](references/han-underwear-front-rgba.png) | 346×987，透明底。官方纯内衣三视图 `anchors/underwear-turnaround-v2.png` 正面裁图 | `char`，weight 1.0 |
| 反派身份卡 | [references/teacher-F1-front-rgba.png](references/teacher-F1-front-rgba.png) | 164×511，透明底。`dark-worm/reader/cast/F.png` 第一排 F1「掌蛊的先生」正面裁图 | `char`，weight 1.0 |
| GPT-image 画风卡 | [references/style-gpt-image-krad-mg1.png](references/style-gpt-image-krad-mg1.png) | 源自 `C:\data\ArtLibrary\works\20261224\magical-girl-krad-gpt\outputs\krad-mg-1_output_124309_0_6e9076.png`（gpt-image-2.6-sunburst-c 竖幅单人插画，无文字） | `style`，weight 1.0 |
| 成稿提示词 | [prompts/R18-01-trial10-旧仓初调-charref-style.txt](prompts/R18-01-trial10-旧仓初调-charref-style.txt) | v10 采用版：侧面视角、摁头跪地口交、男方裤褪胯露、三卡对应说明 | — |
| 负向词 | [prompts/negative-v10.txt](prompts/negative-v10.txt) | 基础 anti-text/anti-cute 负向 + 排除披帛/纱衣/外袍碎布 + 排除悬空阴茎/完整裤子/衣袍遮胯 | — |
| 客户端 | [scripts/moss_client.py](scripts/moss_client.py) | 与 `C:\code\image-moss-dev\code\moss-gateway\moss_client.py` 同版；支持 `--reference`、可重复 `--char-ref`、可重复 `--style-ref` | — |
| 环境诊断 | [scripts/check_moss_env.py](scripts/check_moss_env.py) | 只读检查本地输入、SSH、网关进程/health/capabilities、`snapref_multi`、插件与适配器；失败给修复提示；`--json` 可机读 | — |

参考图人物设定（官方图鉴/角色卡）：

- **韩疏竹**：25 岁成年女性剑客。蓝紫长发到腰胯、发尾淡冰蓝、额前偏左一缕白挑染、两侧上层发束后脑拧小半披发髻；短青玉横簪、左耳后竹叶金饰+绿流苏、水滴玉坠；紫色杏眼。官方纯内衣：薄荷青丝缎短胸衣（墨青滚边、细齿白绣边、胸前青玉滴坠、肩带可断裂）+ 墨青细带内裤（腰侧小双环结）；两条独立半透黑过膝袜 + 深色武靴。
- **掌蛊的先生**：官方 `reader/cast/F.png` 第一排 F1。男，45 岁，**瘦长脸、无须、黑色头发在头顶束圆髻并横插一根髻簪**；深炭墨青交领直袍、深色腰封、前臂白色袖套；腰封右侧系绳垂挂**两块棕黑乌木片 + 铜铃**。不要画成蓝发年轻人、少年或与女主同款亮青绿衣服。

## 2. 网关与部署前提

- 远程：AutoDL `connect.westd.seetacloud.com:33338`，代码目录 `/root/autodl-tmp/spicy/base`；回环网关 `http://127.0.0.1:19596`；令牌 `/root/autodl-tmp/spicy/base/token`；启动脚本 `moss-start.sh`（写 `service.pid`，日志 `service.log`）。
- 登录参数走环境变量 `MOSS_SSH_HOST / MOSS_SSH_PORT / MOSS_SSH_USER / MOSS_SSH_PASS`；**密码/token 不入库、不写进 skill**。
- 网关源码与部署/回滚说明已入库：`C:\code\image-moss-dev\code\moss-gateway\`
  （`README.md`、`moss_gateway.py`、`moss_gateway_multi_ref.patch`，commit `9b1a882`）。
- 网关必须是多参考版本：`GET /v1/qwen/capabilities` 的 features 含 `"snapref_multi"`。旧单参考 `source_sha` 仍向后兼容。
- 新机器还需：ComfyUI 0.43.0+、`ComfyUI/custom_nodes/snapref_moss/` 插件（≥4.0.1）与 `models/snapref_moss/snapref_moss_v4_fp8.safetensors`；MOSS-Image Base 基础权重。
- 重启坑：远程镜像**没有 `python3`**，编译检查用 `/root/autodl-tmp/spicy/venv/bin/python -m py_compile`；先备份 `moss_gateway.py` 为 `*.bak.YYYYMMDD_single_ref`，替换编译通过后再 `kill $(cat service.pid)` → `sleep 1` → `bash moss-start.sh`。不要在编译链失败时先杀旧进程。

## 3. 调用配方

在 PowerShell 中（`$skill` 指向本 skill 目录）：

```powershell
$env:MOSS_SSH_PASS = '<服务器 root 密码>'
$skill = 'C:\code\image-maker\skills\moss-snapref-multiref'
python -X utf8 "$skill\scripts\moss_client.py" `
  --prompt-file "$skill\prompts\R18-01-trial10-旧仓初调-charref-style.txt" `
  --negative-file "$skill\prompts\negative-v10.txt" `
  --reference "$skill\references\han-underwear-front-rgba.png" `
  --ref-mode character --ref-strength 1.0 `
  --char-ref "$skill\references\teacher-F1-front-rgba.png" `
  --style-ref "$skill\references\style-gpt-image-krad-mg1.png" `
  --width 1168 --height 1760 --steps 28 --guidance 4.0 `
  --seed 2026125010 --lora-scale 0.0 `
  --out "<输出.png>" --meta "<输出.json>" `
  --poll-seconds 7 --max-wait 720
```

- `--reference` 是第 1 张，`--char-ref` 可重复；`--style-ref` 可重复。客户端会自动上传每张图（`PUT /v1/qwen/assets/<sha>?kind=image`），并把多张组装成 `refs`。
- 顺序即角色顺序：上例 = `refs=[char, char, style]`、`mix_roles="char,char,style"`、`multi_character=True`（`char` 多于 1 张自动 true）。同一角色多视角时要显式用单角色路径/关掉 `multi_character`，不要误走多角色分支。
- 实测耗时：模型已加载约 74–81 秒/张；卸载后首次含加载约 153–159 秒。VRAM 足够跑 1168×1760，不要加大 batch。

等价原始 JSON 要点（排查/手写请求时）：

```json
{
  "refs": [
    {"sha": "<韩疏竹参考 sha256>", "role": "char", "strength": 1.0},
    {"sha": "<先生参考 sha256>", "role": "char", "strength": 1.0},
    {"sha": "<画风参考 sha256>", "role": "style", "strength": 1.0}
  ],
  "snapref_strength": 1.0,
  "character_strength": 1.0,
  "style_strength": 1.0,
  "multi_character": true
}
```

网关把 `refs` 传给 `SnapRefMossAdvanced().apply(...)`：`image_1..N`、`mask_i=1-alpha_i`、`weight_i=strength_i`、`mode="Mix"`、`mix_roles="char,char,style"`、`multi_character=True`、`style_share=-1.0`。`style_strength`/`character_strength` 可在 0–2 调整（默认 1.0）；参考图透明底直接用 alpha，RGB 图在 `auto` 下走 isnetis（无 onnxruntime 时整张读入）。

## 4. 提示词结构（经验证）

按 `prompts/R18-01-trial10-…txt` 的顺序写，每段都不可省：

1. **版式铁律**：竖幅 2:3、一整张满幅单幅 CG，不是分格漫画/条漫/拼贴；连续同一时空；无文字/对白框/拟声/页码/水印。像素用 `--width 1168 --height 1760`。
2. **角色参考对应**：写明“本图有且只有两名成年人：参考图1=韩疏竹，参考图2=先生；第三张参考图只取画风，不取其中人物”。两个角色要写上“女方蓝紫长发、男方黑发中年，不要把特征混在一起”。
3. **女主外形与表情**：发色渐变、挑染、发髻、横簪、竹叶流苏、水滴耳坠、紫瞳逐项列；被迫表情要求：眼眶鼻尖通红、大颗淚珠滚落、淚水鼻涕糊脸、脸色惨白、眉头拧紧、被迫张嘴含住、喉头干呕、唾液拉丝。**反向强调**不要星星眼、心形眼、粉红娇羞红晕、微笑享受。
4. **女主衣装**：明确“全身只有这套内衣和鞋袜”，正向列全薄荷青短胸衣、墨青细带内裤、破洞抽丝半透黑过膝袜、深色武靴；再写“没有外袍/道袍/裙装/宽袖/袖套/披帛/任何残破布条，周围也没有青/紫碎布片”。
5. **反派外形**：照 F1 完整列黑发顶髻横插簪、瘦长脸无须、深炭墨青直袍、深色腰封、白袖套、腰间棕黑乌木片+铜铃；并写“不是蓝发年轻人/少年/同款亮青绿衣”。先生唇上不要短须（模型偶发加，写“洁净无须”）。
6. **表演铁律**：非自愿、痛苦、屈辱；女方挣扎、被反绑手挣动；男方冷漠粗暴、绝对压制；避免“两情相悦/情趣”。
7. **核心动作**：写清左右站位、朝向、肢体归属与插入关系（详见下一节）。
8. **环境与收尾**：旧仓布库：旧木桌、黄铜油灯、旧铁钥匙、画押纸/毛笔/砚台、成卷布匹、麻袋、粗梁绳环铁钩、青砖地；暖黄铜油灯 vs 冷青阴影；成年人、人体结构准确；全彩高细节完成稿。

## 5. 本次场景的关键注意点（踩坑记录）

### 5.1 姿势：必须写清“谁在哪、头在哪、从哪插入”

- 只说“跪在他两腿之间、脸正对胯部”容易被画成**从身后侵入**或**阴茎从双腿间冒出**（v5 错误）。
- 只说“先生在她面前”容易画成先生站在她背后、阴茎横向伸出（v6 错误）。
- **有效写法（v7/v8/v10）**：竖幅侧面视角，两个人左右相对：
  - 画面左侧：先生**站立**，身体朝右；画面右侧：韩疏竹双手反绑、**双膝跪在青砖地上**，身体朝左、脸埋在先生胯前。
  - 先生一只手**从上方按在她后脑勺上往下按**；另一只手拿两块乌木片。
  - “韩疏竹张开的嘴正含着先生的阴茎，大半截入口，龟头深入嘴里，柱身从先生胯间斜向下连进她嘴唇之间；嘴唇撑白、脸颊鼓起、喉头鼓起作呕、唾液拉丝”。
  - 加一句反例排除：“不是站在身后，不是从侧面露出，不是隔空。”

### 5.2 男方衣物状态：必须写出“裤褪胯露”，否则阴茎悬空

- v9 的教训：只写“长袍下摆掀到腰侧，露出阴茎”，模型仍画成完整长袍垂地、阴茎像贴在袍面上凭空出现。
- **有效写法（v10）**：
  - “墨青长袍下摆被撩到腰后并垂在两侧；深色长裤已经解开、褪到大腿中段与膝弯；腰以下胯部、腹股沟和大腿裸露；胯间黑色阴毛清晰可见；粗大青筋明显完全勃起的阴茎从阴毛覆盖的胯间真实长出，根部与下腹和两颗睾丸自然相连。”
  - “画面必须交代：裤子确实褪下、胯部裸露、阴茎根部连接胯间；绝不是隔着完整袍子凭空冒出来，绝不是悬空或贴图。”
- 负向词追加：`悬空阴茎，凭空出现的阴茎，完整裤子，裤子完好，衣袍遮住胯部，胯部被布料遮盖，错位，断层，无源器官，多个阴茎，重复器官`（见 `negative-v10.txt`）。

### 5.3 衣装：为什么选纯内衣参考、不能选重战损参考

- 作者指示：R18-01 这场**直接采用大战损着装、只保留内衣**，不复刻现行旧页的紫色外袍；后续 fullbleed 也统一此口径。
- 用 `han-heavy-front-rgba.png`（大战损参考）会自带外袍残片，把成图带成“撕裂外袍+内衣”（v3/v4 错误）。改用官方**纯内衣三视图**裁出的 `han-underwear-front-rgba.png` 后，v5/v6/v8 才能干净只剩内衣；再用正向+负向补“破洞抽丝袜/汗污擦伤”达到战损感。
- 即使提示词写没有碎布，个别 seed 仍会在手臂/背后加淡紫纱衣（v7 错误）。此时不要改角色/画风，只需换 seed 并在负向追加：`紫色纱衣，紫色披帛，女性外袍，女性衣袖残片，挂在手臂上的布条，挂在腰侧的飘带，肩上的破布`（v8 起用 `negative-v8.txt`）。地面少量落下的碎布不影响穿着，可接受。

### 5.4 画风参考（style card）

- `role="style"` 读整张参考图的调色、光影、笔触；不取身份，但可能轻微影响构图/脸部/色调。
- 选**单人、完整、无文字、非多格**的图做画风卡，避免把分镜框/多人物/对白带进成图。示例用 GPT-image 2.6 的竖幅单人插画 `krad-mg-1`。
- v8 vs v9（同 seed 2026125008、同提示词、同两张 char 卡，v9 多挂 style 卡）：v8 偏赛璐璐平涂利落线稿；v9 线条更柔、皮肤与布料水光更细、阴影过渡更厚涂，整体带上 GPT-image 的细腻渐变。参考图里的皇冠、城堡、紫裙**没有**泄漏进成图。冷紫氛围会把成图略提亮偏紫。
- 想要更浓/更淡：调 `style_strength`（0–2，默认 1.0）；换特定“其他漫画的 GPT-image 风”图只需替换 `--style-ref` 文件。
- 实测 v9 的副作用：风格卡不改变动作，但可能让模型忽略下身衣物状态——所以 v10 在保留画风卡的同时补强 5.2 的裤褪/胯露描述，才两全。

### 5.5 角色参考（char cards）

- 参考图用**透明底 RGBA**；节点以 alpha 作 mask（`mask_i=1-alpha_i`），白底 RGB 会走抠图（依赖 onnxruntime）。
- 角色卡裁图要干净：F1 从 `reader/cast/F.png`（1024×1536，三排各三人）取第一排正面，裁得 164×511 透明底；原白底裁图未裁透明边时不要直接用，先按 alpha bbox 裁。
- 反派参考图不能省：单靠文字描述时先生会被画成蓝发长发的年轻人（v1/v4）；挂上 F1 作为第二张 `char` 后（v6+）才稳定黑发顶髻簪、瘦长脸、深色直袍白袖套、腰间铜铃乌木片。
- 先生 v10 目前脸仍略比官方 F1 年轻少许；若要更贴，可提高第二张卡权重/重调描述，但不要削弱“45 岁、瘦长、无须、黑发高髻”锚点。

### 5.6 迭代过程速查（v1→v10）

| 版本 | 参考/参数 | 观察 | 教训 |
|---|---|---|---|
| v1 | 单参考（轻微战损）+ 单 char | 竖版满版成立；先生成蓝发年轻人、只站身后露生殖器，没口交 | 不能用女主单参考包打天下；反派要单独参考 |
| v2 | 单参考 + 改文字 | 先生黑发年长了；口部像管状、表情偏潮红可爱、衣服未战损 | 单参考会压过文字服装；口交连接处表述要更强 |
| v3 | 单参考切回重战损 | 露出胸乳、动作仍不明确；带外袍碎条 | 重战损参考自带外袍 |
| v4 | 重战损参考 + 负向补丁 | 仍带外袍残布，先生又变年轻，露骨度下降 | 参考图决定衣装上限；换纯内衣参考 |
| v5 | 纯内衣参考，单 char | 只剩内衣+破洞黑丝成功；动作成身后侵入，未口交 | 纯内衣参考对衣装有效；动作需侧面左右构图 |
| v6 | 双 char（韩纯内衣 + 先生 F1） | 先生命中官方 F1、衣装干净；动作是先生站身后、阴茎横向伸出 | **双角色参考**解决身份；继续修动作 |
| v7 | 双 char + 侧面/跪地/按头描述 | 动作完全正确（站左、跪右、手按后脑、口含插入）；手臂背后多淡紫破布 | 动作措辞对了；衣装随机残留靠负向/seed |
| v8 | 双 char + negative-v8，seed 2026125008 | 动作+纯内衣都两全；无画风卡，偏赛璐璐 | 作为无风格基准 |
| v9 | 三卡 char,char,style（同 v8 seed） | 画风变柔厚涂，动作保持；但先生长袍垂地裤子没脱，阴茎像凭空出现 | 画风卡有效；必须同时写男方裤褪胯露 |
| **v10** | 三卡 + 长裤/胯部描述 + negative-v10，seed 2026125010 | **动作、衣装、身份、GPT-image 厚涂画风、下身解剖连接全成立** | 当前采用模板 |

## 6. 验收清单（交付前逐项看）

- [ ] 画幅：1168×1760 竖版 2:3，单幅满版，无分格、无对白框、无任何文字/水印。
- [ ] 角色：女主蓝紫发/白挑染/紫瞳/青玉短横簪/竹叶绿流苏/水滴耳坠；先生黑发顶髻横簪、瘦长无须、深炭青直袍白袖套、腰间乌木片+铜铃。
- [ ] 衣装：女主**只穿**薄荷青短胸衣、墨青细带内裤、破洞黑过膝袜、武靴；检查手臂/肩背/腰侧无残布、无披帛、无紫纱。
- [ ] 动作：侧面站位（男左女右或明确相对），男方站立一手按后脑，女方双手反绑跪地、嘴含阴茎、插入关系清楚；不是身后、不是隔空。
- [ ] 男方下身：长袍撩开、裤子褪到膝弯、胯部/阴毛/大腿露出，阴茎根部连胯间；没有悬浮/贴图/多根。
- [ ] 表情：痛苦哭泣、泪流/流涎/干呕、无享受/微笑/心形眼。
- [ ] 画风：如挂 style 卡，整体笔触/光影是否朝参考靠拢且没有泄漏参考图人物/道具/多格布局。
- [ ] 记录：每次保存成 `raw/R18-01/01-vN-….png` + `.json` + `.request.json`，更新批次 README 表与远程镜像。

## 7. 产物与相关位置

- 实际迭代批次（试稿、README、对照图）：
  `C:\data\ArtLibrary\works\manga\dark-worm\production\20261230\moss-r18-fullbleed-run2\`
- 当前采用成图：`raw\R18-01\01-v10-style-gpt.png`（seed 2026125010，作业 `853dfe87…ae94`；1168×1760）。
- 无画风基准：`raw\R18-01\01-v8.png`；画风测试：`raw\R18-01\01-v9-style-gpt.png`。
- 网关/客户端代码与部署文档：`C:\code\image-moss-dev\code\moss-gateway\README.md`（commit `9b1a882`）。
- 远程产出镜像：`production\20261230\moss-remote-sync\`（`sync_remote_jobs.py` 可增量拉回）。
