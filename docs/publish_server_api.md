# 图片发布 Server — API 文档

**Base URL:** `http://127.0.0.1:{port}`（默认端口 `18765`，可在 GUI 中修改）

> 每条记录独立维护两个平台的投稿状态：`pixiv_status` 和 `chichipui_status`，互不影响。

---

## 1. 查询队列列表

```
GET /api/queue
```

### Query Parameters

| 参数 | 类型 | 必填 | 默认值 | 说明 |
|------|------|------|--------|------|
| `page` | int | 否 | `1` | 页码 |
| `per_page` | int | 否 | `20` | 每页条数 |
| `pixiv_status` | string | 否 | 无 | 按 Pixiv 状态筛选：`pending` / `uploading` / `uploaded` / `error` |
| `chichipui_status` | string | 否 | 无 | 按 Chichi-pui 状态筛选：`pending` / `uploading` / `uploaded` / `error` |

> 两个筛选条件可同时使用（AND 逻辑）。

### 响应示例

```json
{
  "page": 1,
  "per_page": 20,
  "total": 42,
  "items": [
    {
      "id": 1,
      "uuid": "a1b2c3d4-5678-90ab-cdef-1234567890ab",
      "image_path": "D:\\code\\image-maker\\data\\20260708\\ee721fed_003711-18b7de.jpg",
      "image_md5": "d41d8cd98f00b204e9800998ecf8427e",
      "json_path": "D:\\code\\image-maker\\data\\20260708\\20260708-003608-ee721fed-紫苑の天光.json",
      "image_base64": "/9j/4AAQSkZJRg...",
      "metadata": {
        "positive_prompt": "...",
        "negative_prompt": "..."
      },
      "pixiv_status": "pending",
      "chichipui_status": "uploaded",
      "created_at": "2026-07-08 12:00:00",
      "updated_at": "2026-07-08 12:00:00"
    }
  ]
}
```

### 字段说明

| 字段 | 说明 |
|------|------|
| `pixiv_status` | Pixiv 投稿状态：`pending` / `uploading` / `uploaded` / `error` |
| `chichipui_status` | Chichi-pui 投稿状态：`pending` / `uploading` / `uploaded` / `error` |
| `pixiv_published_at` | Pixiv 发布时间，UTC 字符串或 `null` |
| `chichipui_published_at` | Chichi-pui 发布时间，UTC 字符串或 `null` |
| `error_message` | 发布错误原因；缺图时包含缺失文件路径 |
| `group_id` | 分组标识（多图同稿）；空串表示单张稿件 |
| `group_order` | 组内页码，升序发布 |
| `image_base64` | 图片的 base64 编码 |
| `metadata` | 匹配到的 JSON 元数据对象；未匹配到时为 `null` |
| `json_path` | 匹配到的 JSON 文件路径；未匹配到时为 `null` |

---

## 2. 获取最新一条待上传数据

```
GET /api/queue/latest-pending?platform={pixiv|chichipui}
```

### Query Parameters

| 参数 | 类型 | 必填 | 默认值 | 说明 |
|------|------|------|--------|------|
| `platform` | string | 否 | `pixiv` | 指定平台：`pixiv` 或 `chichipui` |
| `claim` | string | 否 | `auto` | `auto`：只有多图组才把整组置为 `uploading`；`always`：单张也占位；`never`：只返回状态 |
| `with_base64` | string | 否 | `1` | `1`：组员都带 `image_base64`；`0`：`group_items` 不带 base64，图按 uuid 走 `/image` 拉 |
| `wait_group_stable` | string | 否 | chichi-pui 为 `1`，其他平台为 `0` | chichi-pui 分组领取前等成员列表稳定；设 `0` 可关闭 |
| `group_check_seconds` | number | 否 | `3` | 稳定性检查间隔，范围 0.1–30 秒 |
| `group_stable_checks` | integer | 否 | `3` | 连续无新组员的检查次数，范围 1–10 |

返回该平台 `status = 'pending'` 的最新一条记录。

**多图同稿**：取到的这条如果带 `group_id`（见文末「分组」），一次把同组**所有还没发完的图**按 `group_order` 一起返回，放在 `data.group_items` 里；响应额外带 `group_id` / `group_size` / `group_claimed`。默认整组占位（状态改 `uploading`），下一次轮询不会把同组另一张当新稿件再发一遍。chichi-pui 默认每 3 秒检查一次组员列表，连续 3 次无新增成员才返回整组；chichi-pui 单张也默认原子占位，多个标签页同时拉取时只有一个请求能领取成功。可用 `claim=never` 关闭占位（不建议自动投稿插件使用）。没有 `group_id` 的稿件响应字段维持原样。

服务启动时检查所有未完成记录的图片文件。缺图记录的 `pending` / `uploading` 平台标为 `error`，已上传平台状态保持。取待上传任务时也会检查文件；缺图、空文件或无法读取的记录自动标错并跳过，同一次请求继续寻找下一条有效图片。组员里只有缺图那一张被标错，同组其余图照发。

### 有数据时（单张稿件，无分组）

```json
{
  "code": 0,
  "message": "ok",
  "data": {
    "id": 1,
    "uuid": "a1b2c3d4-...",
    "image_path": "...",
    "image_md5": "...",
    "json_path": "...",
    "image_base64": "/9j/4AAQ...",
    "metadata": { "prompt": "..." },
    "group_id": "",
    "group_order": 0,
    "pixiv_status": "pending",
    "chichipui_status": "pending",
    "created_at": "2026-07-08 12:00:00",
    "updated_at": "2026-07-08 12:00:00"
  },
  "platform": "pixiv",
  "group_id": "",
  "group_size": 1,
  "group_claimed": false
}
```

### 有数据时（多图同稿，`group_id` 非空）

```json
{
  "code": 0,
  "message": "ok",
  "platform": "pixiv",
  "group_id": "lolita-duo-20261214",
  "group_size": 3,
  "group_claimed": true,
  "data": {
    "uuid": "0000-...",
    "image_base64": "/9j/4AAQ...",
    "group_id": "lolita-duo-20261214",
    "group_order": 0,
    "group_size": 3,
    "pixiv_status": "uploading",
    "group_items": [
      { "uuid": "0000-...", "group_order": 0, "image_base64": "/9j/4AAQ...", "...": "同 data 的其余字段" },
      { "uuid": "1111-...", "group_order": 1, "image_base64": "/9j/4AAQ...", "...": "..." },
      { "uuid": "2222-...", "group_order": 2, "image_base64": "/9j/4AAQ...", "...": "..." }
    ]
  }
}
```

`group_items` 的顺序就是发布顺序（`group_order` 升序，同序按入队 id），`data` 等于 `group_items[0]`（第一页，通常就是封面）。默认 `with_base64=1` 时每一页都自带 base64，其中 `group_items[0].image_base64` 与 `data.image_base64` 是同一张图（重复一次）；想省传输就传 `with_base64=0`，`group_items` 里一条 base64 都不带，按 uuid 走 `/api/queue/{uuid}/image` 拉二进制。

### 无待上传数据时（HTTP 200）

```json
{ "code": 1, "message": "no pending item for pixiv", "data": null }
```

---

## 3. 查询特定 UUID 数据

```
GET /api/queue/{uuid}
```

返回字段同列表中的单条 `item`。

### 未找到时

```json
{ "code": 404, "message": "uuid not found" }
```

---

## 4. 获取图片原始文件（Blob）

```
GET /api/queue/{uuid}/image
```

返回原始图片二进制数据，`Content-Type` 自动匹配图片格式（`image/jpeg` / `image/png` 等）。

前端可直接通过 `fetch().then(r => r.blob())` 获取 Blob 对象，无需 base64 解码转换。

---

## 5. 修改状态

```
PUT /api/queue/{uuid}/status
```

### Request Body (JSON)

```json
{
  "platform": "pixiv",
  "status": "uploading"
}
```

| 字段 | 类型 | 必填 | 说明 |
|------|------|------|------|
| `platform` | string | 是 | 目标平台：`pixiv` 或 `chichipui` |
| `status` | string | 是 | 新状态：`pending` / `uploading` / `uploaded` / `error` |
| `published_at` | string | 否 | 确认发布成功时传入，见 §5.5 |

### 成功响应

```json
{ "code": 0, "message": "ok", "uuid": "a1b2c3d4-...", "platform": "pixiv", "status": "uploading" }

图片不存在时，将状态设为 `pending` 或 `uploading` 返回 HTTP 409，防止缺图记录重新阻塞。恢复文件或修正图片路径后，可手动设回 `pending` 重试；错误记录不会自动恢复。
```

### 错误响应

```json
{ "code": 400, "message": "invalid platform, use pixiv or chichipui" }
```

```json
{ "code": 400, "message": "invalid status" }
```

```json
{ "code": 404, "message": "uuid not found" }
```

---

## 5.1 查询一个分组

```
GET /api/queue/group/{group_id}
```

| 参数 | 类型 | 必填 | 默认值 | 说明 |
|------|------|------|--------|------|
| `platform` | string | 否 | `pixiv` | 决定「还没发完」按哪个平台的状态判断 |
| `all` | string | 否 | `0` | `1` 时连已上传的组员一起列 |

返回 `{"code":0,"group_id":"...","platform":"pixiv","group_size":2,"items":[...]}`，每条不带 `image_base64`（要图走 `/api/queue/{uuid}/image`）。组不存在或该平台已经没有待发的组员时返回 HTTP 404。

---

## 5.2 整组改状态

```
PUT /api/queue/group/{group_id}/status
```

### Request Body (JSON)

```json
{
  "platform": "pixiv",
  "status": "uploaded",
  "uuids": ["0000-...", "1111-..."]
}
```

| 字段 | 类型 | 必填 | 说明 |
|------|------|------|------|
| `platform` | string | 是 | `pixiv` 或 `chichipui` |
| `status` | string | 是 | `pending` / `uploading` / `uploaded` / `error` |
| `uuids` | array | 否 | 只改其中几张；不传就是整组 |
| `published_at` | string | 否 | 为本次提交的所有页写入同一发布时间，见 §5.5 |

组内缺图的记录不会被设成 `pending`/`uploading`，而是标为 `error` 并出现在 `skipped` 里，其余照改。

### 成功响应

```json
{ "code": 0, "message": "ok", "group_id": "series-1", "platform": "pixiv",
  "status": "uploaded", "updated": 2, "uuids": ["0000-...", "1111-..."], "skipped": [] }
```

组不存在返回 HTTP 404；平台或状态非法返回 HTTP 400。

---

## 5.3 分组（多图同稿）说明

**默认不分组**：这是本服务的能力，不是默认行为。除非用户当次明确说「这几张分在一组 / 作为一次投稿一起发 / 同一个作品的多页」，投稿 JSON 不写 `group_id` 也不写 `group_order`，每张图各自单发。同一次生图任务出多张、同一批出图、同一批入队、同一风格同一主题，都不是分组理由。

投稿 JSON 加一个 `group_id` 字段，同一个 `group_id` 的稿件就是**一次投稿的多张图**（pixiv 多页作品、chichipui 多图 Post 等）。

| JSON 字段 | 类型 | 说明 |
|-----------|------|------|
| `group_id` | string | 分组标识，任意字符串（会去掉首尾空白）。空/不写 = 单张稿件。也认嵌套的 `metadata.group_id`；建议只用字母、数字和 `-_`，因为它会出现在 URL 路径里 |
| `group_order` | int | 组内顺序（页码），升序发布；不写默认 0，同序按入队 id |
| `group_index` | int | 旧写法别名，`group_order` 缺省时才用 |

入队时从 JSON 读入并写进队列表的 `group_id` / `group_order` 列（GUI 多出「分组」列，可直接改）。服务启动时会把库里老记录的分组字段从各自的 `metadata` 回填。

**单组 60MB 上限**：同一组一次提交到站点的实际图片总大小不得超过 60,000,000 字节（按 `chichipui_image_path` 变体优先、无变体用原图）。分组前先计算；超过时按原 `group_order` 顺序自动拆为 `<group_id>-1`、`<group_id>-2`…，组名加 `（1/N）`、`（2/N）`…，每组 `group_order` 从 0 重新开始且总大小 ≤60MB。拆分必须同时更新队列和投稿 JSON 的分组字段，并保留 `split_from`、各组页数和字节数。

发布契约：

1. 插件轮询 `/api/queue/latest-pending`，拿到 `data.group_id` 非空就按 `data.group_items` 一次性把所有页交上去；
2. 默认整组已被占位成 `uploading`，不会重复拉取；
3. 传完之后用 `PUT /api/queue/group/{group_id}/status` 一次性收尾（或逐条 `PUT /api/queue/{uuid}/status`）；
4. 单张稿件（无 `group_id`）的返回结构、占位行为都保持原样，老插件不受影响；
5. 万一整组卡在 `uploading`（插件中途崩了），在 GUI 里把这几条改回「待上传」，或用 `PUT /api/queue/group/{group_id}/status` 传 `pending` 复位。
6. 用户没要求分组却被合并了，用 `python tools/ungroup_publish.py --dir data/<日期> [--group <group_id>] [--apply]` 拆开：删 JSON 里的分组字段、清队列的 `group_id`/`group_order`、自动备份队列库（默认只预演）。
7. 拆错了（或用户本来就要求过分组）用 `python tools/restore_publish_groups.py --from <被拆之前的那份备份库> [--group <group_id>] [--apply]` 还原：队列与投稿 JSON 的分组字段按备份原样写回。

## 5.4 分析/投稿 JSON 的 ai_source 字段

| JSON 字段 | 类型 | 必填 | 说明 |
|-----------|------|------|------|
| `ai_source` | string | 是 | 成图首图所用 AI 通道。按实际生图通道填写：GPT/gpt-image → `ChatGPT`，Gemini → `Gemini`，Seedream → `Seedream`，Seedream 首图 → Gemini 重画的混合流程取首图 `Seedream`，其他按实际通道名如 `MiniMax`、`MOSS`。Agent 手写或生成分析/投稿 JSON 时都必须写入该字段 |

分析阶段按任务所选的首图通道预填，无法确定时写空字符串。这个字段不表示系统识别出了输入图片的创作来源。若后续改用其他通道，投稿前须按实际首图更新。

`publish_server` 会把 JSON 原样作为 `metadata` 返回给发布插件，不做改写；该字段和 `pixiv_tags` 等元数据一起随队列记录保存，供投稿端读取。旧记录缺少该字段时仍可读取。

---

## 5.5 发布成功后回写发布时间（site-utils 油猴脚本）

收到平台发布成功的确认后，调用现有状态接口，一次写入状态和时间。选择文件、点击提交或仅完成图片上传时不要写入。

- 单图用 `PUT /api/queue/{uuid}/status`。
- 多图同稿用 `PUT /api/queue/group/{group_id}/status`，可附加 `uuids` 数组限定实际发布的页面。

请求使用 `Content-Type: application/json`。

```json
{"platform":"chichipui","status":"uploaded","published_at":"2026-12-31T15:45:00.123Z"}
```

传入 `published_at` 时必须指定 `platform`（`pixiv` 或 `chichipui`）和 `status: "uploaded"`。优先使用平台返回的发布时间，拿不到时可在确认成功时取 `new Date().toISOString()`。支持秒或三位毫秒，必须带 `Z` 或时区偏移（如 `2026-12-31T23:45:00+08:00`）。无效时间、显式 `null` 或错误状态返回 HTTP 400，状态和时间都不修改。

成功返回 HTTP 200 和 `code: 0`，响应结构沿用 §5、§5.2。组请求核对返回的 `uuids`。回写失败时保留原时间重试回写，避免重复投稿。再次明确传入时间会覆盖该平台的时间。省略该字段保留原值，新入队和旧库升级时均为 `null`。

用 `GET /api/queue/{uuid}` 读取顶层字段 `pixiv_published_at` 和 `chichipui_published_at`，整组可查 `GET /api/queue/group/{group_id}?all=1` 的 `items`。接口统一返回 UTC 毫秒时间，窗口显示本机时间。

## 油猴脚本使用示例（Blob 方式）

```javascript
const BASE = "http://127.0.0.1:18765";

// 1. 拉取 Pixiv 最新待上传图片元数据
const resp = await fetch(`${BASE}/api/queue/latest-pending?platform=pixiv`);
const item = await resp.json();
if (item.code !== 0) {
    console.log("无待上传图片:", item.message);
    return;
}
const data = item.data;

// 2. 获取图片 Blob
const blob = await fetch(`${BASE}/api/queue/${data.uuid}/image`).then(r => r.blob());

// 3. 构造 File 对象，赋给页面的 file input
const file = new File([blob], data.image_path.split(/[/\\]/).pop(), { type: blob.type });
const dt = new DataTransfer();
dt.items.add(file);
document.querySelector("input[type=file]").files = dt.files;

// 4. 仅在 Pixiv 确认发布成功后执行
const published_at = new Date().toISOString();
await fetch(`${BASE}/api/queue/${data.uuid}/status`, {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ platform: "pixiv", status: "uploaded", published_at })
});
```

### 多图同稿（一次发一整组）

```javascript
const BASE = "http://127.0.0.1:18765";
const resp = await fetch(`${BASE}/api/queue/latest-pending?platform=pixiv&with_base64=0`);
const item = await resp.json();
if (item.code !== 0) return;

const data = item.data;
const pages = data.group_items || [data];   // 单张稿件没有 group_items，就只发这一张

// 页序＝group_items 顺序；每张都按 uuid 取二进制，不用关心组长那一份 base64 在哪
const files = [];
for (const page of pages) {
    const blob = await fetch(`${BASE}/api/queue/${page.uuid}/image?platform=pixiv`).then(r => r.blob());
    files.push(new File([blob], page.image_path.split(/[/\\]/).pop(), { type: blob.type }));
}
// ……把 files 一次性塞进多选上传控件，提交成一份多页作品……

// 平台确认整组发布成功后执行
const published_at = new Date().toISOString();
await fetch(`${BASE}/api/queue/group/${encodeURIComponent(data.group_id)}/status`, {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ platform: "pixiv", status: "uploaded", published_at, uuids: pages.map(p => p.uuid) })
});
```

---

## 元数据 JSON 匹配规则

图片拖入队列时，自动在同目录查找匹配的元数据 JSON 文件：

| 步骤 | 示例 |
|------|------|
| 图片文件 | `ee721fed_003711-18b7de.jpg` |
| 取 `_` 分割第一段 → key | `ee721fed` |
| 扫描同目录 `.json` 文件 | `20260708-003608-ee721fed-紫苑の天光.json` |
| 取 `-` 分割第 3 段（索引 2）| `ee721fed` ✓ 匹配 |

---

## 状态流转

两个平台独立维护，各自的流转逻辑相同：

```
pending ──→ uploading ──→ uploaded
  ↑            │              │
  └────────────┘              │
  (可回退重传)                └── 两平台都 uploaded 后可在 GUI 中清除
```
# 元数据 JSON 关联

单图分析工作流发布的最终图会把 8 位任务 hash 放在文件名第一个下划线字段，例如
`960cddea_ajicoma-quality-refine_...-final.jpg`。发布器用该 hash 匹配同目录
`YYYYMMDD-HHMMSS-960cddea-标题.json`。旧版 `ajicoma-960cddea-...-final.jpg` 也受支持；
服务启动时会自动补齐队列中已有但 `json_path` 为空的记录。
