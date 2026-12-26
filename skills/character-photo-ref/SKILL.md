---
name: character-photo-ref
description: 从微博（相册 / 超话）与推特 X（用户时间线 / 媒体）收集真人或 Coser 的人物参考图，筛选约 50 张差异最大的单人照（cosplay + 日常 + Lolita/礼服/旅行混选），导入 Image Maker 角色库 data/char/girls-photo-ref 并同步索引、README 与来源清单。触发词：收集人物参考图、拉取微博人物、抓推特写真、建角色参考库、miri chan、shika小鹿鹿、千莫、50张人物参考、非cos单人照、角色形象参考。
---

# 人物参考图收集（微博 + 推特）

把某个人物（真人/Coser/博主）在 **微博** 和 **推特** 上公开的照片拉下来，按“差异优先”挑出约 50 张单人参考图，存进 `data/char/girls-photo-ref/<id>/`，并更新索引与说明。适用于视觉参考受限、需要一组尽量不重复的参考图的场景。

## 环境与约定

- 从 Image Maker 仓库根目录运行；Python 用项目 `.venv`（如 `& .\.venv\Scripts\python.exe`）。
- 微博走访客 Cookie 流程（无需登录），推特走 X 访客 GraphQL；**本机直连 x.com 会超时，推特必须带代理**（默认 `http://127.0.0.1:7897`，可用 `--proxy` 或 `IMAGE_MAKER_X_PROXY` 覆盖）。
- 推特访客模式通常只能看到少量推文（`TimelineTerminateTimeline`）；要拉全时间线，可在内存中提供登录 Cookie：`--auth-token` / `--ct0`（或环境变量 `X_AUTH_TOKEN` / `X_CT0`），脚本不会把 Cookie 写盘或打印。也可用第三方代理 API：`--api socialdata`（`SOCIALDATA_API_KEY` 或 `IMAGE_MAKER_SOCIALDATA_API_KEY`，按条计费，无需本机代理）。X 的 GraphQL 查询 ID 会随前端更新，失败时用 `--user-by-screen-name-qid` / `--user-tweets-qid` 覆盖（从当前 x.com 页面 JS bundle 里搜 `params:{id:...,name:...}`）。各抓取方式对比见 [references/twitter-fetch-options.md](references/twitter-fetch-options.md)。
- 原平台水印保留；只作人物/服装参考，不冒充身份、不商用。未要求时不 git commit/push。

## 脚本（本技能目录 `scripts/`）

| 脚本 | 作用 |
|---|---|
| `weibo_person.py` | 解析昵称→UID、抓图片墙（分页）、抓每帖详情、输出精简帖子列表 |
| `twitter_person.py` | X 抓取：`--api guest`（访客 GraphQL，需代理，限少量推文）或 `--api socialdata`（第三方 API，需 key）；解析 screen_name→UID、拉时间线、提取图片/视频 URL；另支持登录 Cookie；`--download` 配 `--skip-retweets` 只收本人推文媒体 |
| `contact_sheets.py` | 下载缩略图并生成 6×6 联系表（带编号），输出 `cands.json` 供挑选 |
| `download_selected.py` | 按联系表编号批量下载原图，写 `manifest.json`（含来源 URL） |
| `import_refs.py` | 把选好的图导入角色库：`photos/01..NN.jpg`、`photos-manifest.json`、`profile.md`，并同步 `characters.json`、`character_index.json/.md`、`README.md` 与人数 |
| `build_media_manifest.py` | 从 `media/` 已下载原图生成逐图 `manifest.json`（尺寸/SHA-256/来源）与 6×6 图像级联系表 |

## 流程

### 1. 确认人物与平台

- 微博：`python skills/character-photo-ref/scripts/weibo_person.py resolve --name "<昵称>"`
  - 拿到 `uid`；必要时看资料（关注数、认证）确认是本人。微博 UID 约 10 位数字；昵称可能重名。
  - 抓取：`python skills/character-photo-ref/scripts/weibo_person.py fetch --uid <UID> --slug <slug> --out cache/temp`
  - 说明：微博图片墙一般只覆盖最近 1–2 年；更早作品可用帖子关键词搜索或相册分类容器补充。视频帖（`video: true`）可用 ffmpeg/cv2 截帧补图（星之海即从视频截帧）。
- 推特：`python skills/character-photo-ref/scripts/twitter_person.py --screen-name <handle> --slug <slug> --out cache/temp`
  - 先确认 handle（例如 Shika小鹿鹿 → @Shika42516408）；可用 web 搜索交叉验证，避免抓错人。
  - 需要下载媒体时加 `--download <dir>`；只收本人作品时加 `--skip-retweets`。
  - 下载后生成逐图清单与图像级联系表：`python skills/character-photo-ref/scripts/build_media_manifest.py --workdir <dir> --slug <slug>`。
- 推特与微博可都抓（同名人物），但选择时避免同一造型重复；挑选来源以清晰、高分辨率、无水印遮挡为准。

### 2. 生成联系表并人工挑图

```powershell
python skills/character-photo-ref/scripts/contact_sheets.py --source weibo --slug shika --workdir cache/temp
# 或 --source twitter --slug shika --workdir cache/temp
```

打开 `data/<date>/<slug>-contact/sheet_01.jpg ...`（6×6，标注 `编号 mblogid/tweetid 日期`），逐张看：

**挑选标准（与既有角色库一致）**

- **单人照优先**：排除多人合照、闺蜜/情侣合图；背景路人可忽略，主体必须只有她。
- **非图片截图**：排除聊天记录、抽奖/活动海报、淘宝/盒岛商品页、直播界面、纯文字截图、猫狗/食物/风景纯图。
- **差异最大化**（参考图数量有限，50 张左右一人）：
  - 覆盖不同年份/季节/室内外/昼夜、景别（特写/半身/全身/远景）；
  - 覆盖不同服装类型：日常服、JK/学院、Lolita、礼服/婚纱、和服/旗袍、旅行/露营、泳装、**cosplay**（不同角色/作品各 1–3 张）；
  - 同一造型最多留 1–2 张（不同角度/景别），不重复场景；
  - 优先露脸清晰；对镜自拍贴纸挡脸的可留作服装/身材参考，但控制数量。
- **cosplay 与日常混选**：参考近例，约 50 张 = 15–20 张日常/Lolita/礼服/旅行 + 30–35 张 cosplay（同一角色可取 2–3 张不同景别）。
- 人物特征确认：挑图时核对是本人在该帖中的单人照（博主本人发帖/出镜，非转载他人作品）。

### 3. 下载选中图并导入角色库

```powershell
# 例：用联系表编号 0,1,4,...（逗号分隔，来自 sheet 标注）
python skills/character-photo-ref/scripts/download_selected.py --source weibo --slug shika --indices "0,1,4,..." --out data/20261223/shika-50 --workdir cache/temp

python skills/character-photo-ref/scripts/import_refs.py `
  --id shika-xiaolulu --name-zh "Shika小鹿鹿" --name-romaji "Shika Xiaolulu" `
  --aliases "Shika,小鹿鹿,鹿鹿" --role "Coser、动漫博主、平面模特" `
  --source-url "https://weibo.com/u/5259369874?tabtype=album" --source-author "Shika小鹿鹿" `
  --tags "Shika小鹿鹿,Shika,cosplay,写真参考" `
  --appearance-summary "黑色长直发齐刘海；写真/Cos 多变假发与妆造" `
  --src data/20261223/shika-50
```

导入会创建/更新：

```
data/char/girls-photo-ref/<id>/
  photos/01.jpg .. NN.jpg
  photos-manifest.json     # 逐张来源 URL、SHA-256、日期、帖子文本
  profile.md               # 01–NN 列表、外形锚点、备注
data/char/girls-photo-ref/characters.json
data/char/character_index.json + character_index.md
data/char/girls-photo-ref/README.md、data/char/README.md（人数）
```

先 `--dry-run` 可只打印前几条确认。`--aliases` / `--tags` 用逗号分隔；`--appearance-summary` 写该人物的外形锚点（发色、发型、瞳色、常见造型）。

### 4. 验收

```powershell
python tools/char_list.py --tag "<姓名或别名>"
# 核对 photos 数量、reference_assets 数量、索引 photo_count 与 README 人数
```

- 确认 `photos/` 数量 = 期望值（如 50），`photos-manifest.json` 记录数与之一致，`reference_assets` 键数一致。
- 抽查若干张确认是目标人物、单人、非 cos/日常叙述正确（必要时替换个别图重新导入）。

### 5. 用收集到的参考图做“二次元复刻脸”（可选）

实测（2026-12-23，千莫，Nano Banana 3 / GPT gpt-image-2.6-sunburst-c / Seedream 5.5，puracotte-style-v2）：
- 新场景 + 多张参考一次性生成时，三者都倾向输出通用二次元脸，只能靠发型/服装/氛围辨认。
- 先把一张清晰正面照**直接改绘**成二次元头像（保留头角、表情、发饰、刘海），再把这 2D 结果当作主身份参考去生成新场景，更稳；Nano Banana 与 GPT 保留识别线索较好，Seedream 容易丢配饰/改角度。
- 提示词明确写“保持头部角度与视线方向不变、保留发夹/刘海/微笑”，并注明不要复制参考图的文字/水印；想严格同脸需本地 IP-Adapter FaceID / InstantID / PuLID 等管线。
- 样例与对比图见 `data/20261223/qianmo-2d-face-test/`。

### 6. 汇报

- 给出每人照片数（总数 + cos/日常拆分）、代表性造型、目录与索引位置；
- 附来源平台与账号（微博 UID / 推特 handle）、可选的内嵌示例图；
- 注明是否未 commit、水印保留、对镜挡脸图数量；如导入出现缺口，说明实际状态。

## 注意

- 微博图墙 / 推特访客接口都有浏览限制：微博相册只覆盖近期部分帖子；推特访客只返回少量推文。先用已有结果；不足时再考虑登录 Cookie 或补充其他平台（不可伪造来源）。
- 不要下载/使用非本人作品或私密内容；只收公开展示的造型参考。
- 选择新人物前先查 `data/char/character_index.json`，已有 ID 不要重复创建。
