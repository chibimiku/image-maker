"""
图片发布 Server — 拖拽本地图片入队，匹配元数据 JSON，通过 API 供油猴脚本拉取上传。
启动方式: python publish_server.py
"""
import os
import sys
import json
import uuid
import hashlib
import socket
import sqlite3
import base64
import logging
import mimetypes
import re
import threading
import time
from datetime import datetime
from pathlib import Path

from flask import Flask, request, jsonify, g, send_file

from modules.others.publish_status import PLATFORMS as VALID_PLATFORM, status_update

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CONF_DIR = os.path.join(BASE_DIR, "conf")
DATA_DIR = os.path.join(BASE_DIR, "data", "publish")
DB_PATH = os.path.join(DATA_DIR, "publish_queue.db")
CONFIG_FILE = os.path.join(CONF_DIR, "config-publish.json")

os.makedirs(CONF_DIR, exist_ok=True)
os.makedirs(DATA_DIR, exist_ok=True)

# ── 默认配置 ──────────────────────────────────────────────
DEFAULT_PORT = 18765
DEFAULT_CONFIG = {
    "port": DEFAULT_PORT,
    "pixiv_enabled": False,   # Pixiv 投稿开关：默认关闭（账号停用后不再派发 Pixiv 任务）
    "show_pixiv": True,       # GUI 是否显示 Pixiv 列 / 筛选
    "show_chichipui": True,   # GUI 是否显示 Chichi-pui 列 / 筛选
}


def port_is_available(port: int) -> bool:
    """检测指定端口是否可绑定"""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            s.bind(("127.0.0.1", port))
            return True
        except OSError:
            return False


def load_config():
    cfg = dict(DEFAULT_CONFIG)
    if os.path.exists(CONFIG_FILE):
        try:
            with open(CONFIG_FILE, "r", encoding="utf-8") as f:
                loaded = json.load(f)
            if isinstance(loaded, dict):
                cfg.update(loaded)
        except Exception:
            pass
    try:
        cfg["port"] = int(cfg.get("port", DEFAULT_PORT) or DEFAULT_PORT)
    except (TypeError, ValueError):
        cfg["port"] = DEFAULT_PORT
    for key in ("pixiv_enabled", "show_pixiv", "show_chichipui"):
        cfg[key] = bool(cfg.get(key))
    return cfg


def save_config(cfg: dict):
    with open(CONFIG_FILE, "w", encoding="utf-8") as f:
        json.dump(cfg, f, ensure_ascii=False, indent=2)


def pixiv_posting_enabled() -> bool:
    """Pixiv 投稿总开关；每次读取配置文件，GUI 改完立即对 API 生效。"""
    return bool(load_config().get("pixiv_enabled", False))


def void_pixiv_unfinished(conn) -> int:
    """Pixiv 投稿关闭时，把未完成的 Pixiv 状态（pending/uploading）置为 error。

    只改 pixiv_status 一列；chichipui_status（含卡在 uploading 的）保持原样。
    """
    cur = conn.execute(
        "UPDATE publish_queue SET pixiv_status = 'error', updated_at = datetime('now','localtime') "
        "WHERE pixiv_status IN ('pending', 'uploading')"
    )
    conn.commit()
    return cur.rowcount


# ── 数据库 ────────────────────────────────────────────────
def get_db() -> sqlite3.Connection:
    if "db" not in g:
        g.db = sqlite3.connect(DB_PATH)
        g.db.row_factory = sqlite3.Row
        g.db.execute("PRAGMA journal_mode=WAL")
    return g.db


def init_db():
    """初始化数据库表（独立连接，供 GUI 线程使用）"""
    conn = sqlite3.connect(DB_PATH)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("""
        CREATE TABLE IF NOT EXISTS publish_queue (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            uuid            TEXT UNIQUE NOT NULL,
            image_path      TEXT NOT NULL,
            image_md5       TEXT NOT NULL,
            json_path       TEXT,
            metadata        TEXT,
            pixiv_status    TEXT DEFAULT 'pending',
            chichipui_status TEXT DEFAULT 'pending',
            created_at      TEXT DEFAULT (datetime('now','localtime')),
            updated_at      TEXT DEFAULT (datetime('now','localtime'))
        )
    """)
    # 迁移旧表：如果存在旧 status 列则迁移为双平台字段
    cols = {r[1] for r in conn.execute("PRAGMA table_info(publish_queue)").fetchall()}
    if "status" in cols and "pixiv_status" not in cols:
        conn.execute("ALTER TABLE publish_queue RENAME COLUMN status TO pixiv_status")
        conn.execute("ALTER TABLE publish_queue ADD COLUMN chichipui_status TEXT DEFAULT 'pending'")
    for platform in VALID_PLATFORM:
        if f"{platform}_published_at" not in cols:
            conn.execute(f"ALTER TABLE publish_queue ADD COLUMN {platform}_published_at TEXT")
    if "error_message" not in cols:
        conn.execute("ALTER TABLE publish_queue ADD COLUMN error_message TEXT DEFAULT ''")
    if "chichipui_image_path" not in cols:
        # chichi-pui 单张上限 10MB：超限成品的 WebP 变体路径（原图 image_path 永不改动）
        conn.execute("ALTER TABLE publish_queue ADD COLUMN chichipui_image_path TEXT DEFAULT ''")
    if "group_id" not in cols:
        # 多图同稿：同一个 group_id 的稿件要作为一次投稿一起发出去
        conn.execute("ALTER TABLE publish_queue ADD COLUMN group_id TEXT DEFAULT ''")
    if "group_order" not in cols:
        # 组内顺序（页码）；缺省 0，同序时按入队 id 排
        conn.execute("ALTER TABLE publish_queue ADD COLUMN group_order INTEGER DEFAULT 0")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_publish_group ON publish_queue(group_id)")
    conn.commit()
    _repair_missing_metadata_links(conn)
    backfilled = backfill_group_fields(conn)
    if backfilled:
        print(f"[publish] 已从投稿 JSON 回填 {backfilled} 条记录的 group_id/group_order")
    missing = check_pending_files(conn)
    if not pixiv_posting_enabled():
        voided = void_pixiv_unfinished(conn)
        if voided:
            print(f"[publish] Pixiv 投稿已关闭：{voided} 条未完成的 Pixiv 记录已置为 error")
    conn.close()
    return missing


def mark_queue_file_error(conn, item_uuid, message):
    """Quarantine only unfinished platforms; preserve completed upload history."""
    cur = conn.execute("""UPDATE publish_queue SET
        pixiv_status = CASE WHEN pixiv_status IN ('pending','uploading') THEN 'error' ELSE pixiv_status END,
        chichipui_status = CASE WHEN chichipui_status IN ('pending','uploading') THEN 'error' ELSE chichipui_status END,
        error_message = ?, updated_at = datetime('now','localtime')
        WHERE uuid = ? AND (pixiv_status IN ('pending','uploading') OR chichipui_status IN ('pending','uploading'))""",
        [message, item_uuid])
    conn.commit()
    return cur.rowcount


def check_pending_files(conn):
    """Check all queued, unfinished images on startup (metadata is stored in DB)."""
    rows = conn.execute("""SELECT uuid, image_path FROM publish_queue
        WHERE pixiv_status IN ('pending','uploading') OR chichipui_status IN ('pending','uploading')""").fetchall()
    missing = []
    for item_uuid, image_path in rows:
        if not os.path.isfile(image_path):
            if mark_queue_file_error(conn, item_uuid, "图片文件不存在：" + image_path):
                missing.append(item_uuid)
    return missing


def close_db(error=None):
    db = g.pop("db", None)
    if db is not None:
        db.close()


# ── 元数据查找 ────────────────────────────────────────────
IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif")
_HEX8_KEY = re.compile(r"^[0-9a-f]{8}$")
_EMBEDDED_HEX8 = re.compile(r"(?<![0-9a-fA-F])([0-9a-fA-F]{8})(?![0-9a-fA-F])")
# 审计打回、没有被交付的候选：新链路 `…-first-xxxx-a1_011346-yyyy.jpg`，
# 以及 2026-10-07 手工改过名的 `rejected-…`。发布名（`…-first-xxxx.jpg`）不带这个标记。
_REJECTED_ROUND = re.compile(r"-a\d+_")


def image_name_keys(image_name: str) -> list[str]:
    """图片文件名里所有可以用来对齐任务 hash 的 key（小写、按优先级去重）。

    ① 第一个下划线分段 —— 现行产物命名 `<hash>_<HHMMSS>-first-xxxx.jpg`
    ② 文件名里独立出现的 8 位 hex —— 兼容 `ajicoma-960cddea-quality-refine_…-final.jpg`
       这类把画风名放在最前面的旧产物
    """
    stem = os.path.splitext(os.path.basename(image_name))[0]
    keys = []
    first = stem.split("_")[0].lower()
    if first:
        keys.append(first)
    for match in _EMBEDDED_HEX8.finditer(stem):
        key = match.group(1).lower()
        if key not in keys:
            keys.append(key)
    return keys


def is_rejected_candidate(image_name: str) -> bool:
    """这张图是不是「被打回、没被交付」的候选（`…-aN_…` 或已改名的 `rejected-…`）。"""
    stem = os.path.splitext(os.path.basename(image_name))[0]
    return bool(_REJECTED_ROUND.search(stem)) or stem.startswith("rejected-")


def json_task_key(json_path: str) -> str:
    """投稿 JSON 名里的任务 key：`YYYYMMDD-HHMMSS-<key>-标题.json` → `<key>`。"""
    parts = os.path.splitext(os.path.basename(json_path))[0].split("-")
    return parts[2].lower() if len(parts) >= 3 else ""


def json_task_time(json_path: str) -> str:
    """投稿 JSON 名里的提交时间 `HHMMSS`（不是六位数字就是空串）。"""
    parts = os.path.splitext(os.path.basename(json_path))[0].split("-")
    stamp = parts[1] if len(parts) >= 2 else ""
    return stamp if len(stamp) == 6 and stamp.isdigit() else ""


def image_belongs_to_key(image_path: str, key: str) -> bool:
    """这张图的文件名是否对得上这个 key（两个方向共用的唯一身份判据）。"""
    return bool(key) and key in image_name_keys(image_path)


def _read_json_source_image_path(json_path: str) -> str | None:
    """读取分析结果 JSON 内的 source_image_path，返回绝对路径；无效时返回 None。"""
    try:
        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        src = data.get("source_image_path", "")
        if isinstance(src, str) and src.strip():
            return os.path.abspath(src.strip())
    except Exception:
        pass
    return None


def find_metadata_json(image_path: str) -> str | None:
    """
    根据图片文件名查找同目录下的元数据 JSON。
    规则：
      图片: ee721fed_003711-18b7de.jpg → 取 _ 分割的第一段 "ee721fed"
      JSON:  20260708-003608-ee721fed-紫苑の天光.json → 取 - 分割的第3段 "ee721fed"
    匹配即返回 JSON 路径。

    同名 sidecar 优先，其次按 source_image_path 精确匹配，再兼容文件名 key。
    同一源图重复分析时，按文件名时间戳选择最新结果（mtime 可能被同步成源图时间）。
    """
    img_file = os.path.basename(image_path)
    img_dir = os.path.dirname(image_path)
    stem = os.path.splitext(img_file)[0]
    # 新产物把任务 hash 固定在第一个下划线字段；兼容旧产物把画风名放在前面
    # （如 ajicoma-960cddea-...-final.jpg），从全名再提取独立的 8 位 hex hash。
    keys = image_name_keys(img_file)
    first = stem.split("_")[0].lower()
    if not keys:
        return None

    try:
        entries = os.listdir(img_dir)
    except OSError:
        return None

    abs_image_path = os.path.abspath(image_path)
    candidates = []
    # 显式同名 sidecar 优先，便于其它生成链路直接携带投稿 JSON。
    for suffix in (".json", "_analysis.json"):
        sidecar = os.path.join(img_dir, stem + suffix)
        if os.path.isfile(sidecar):
            return sidecar
    for entry in sorted(entries, reverse=True):
        if not entry.lower().endswith(".json"):
            continue
        # JSON 文件名拆分，key 应在第3段（索引2）
        json_key = json_task_key(entry)
        candidate = os.path.join(img_dir, entry)
        src = _read_json_source_image_path(candidate)
        if src and os.path.normcase(src) == os.path.normcase(abs_image_path):
            return candidate
        if json_key in keys:
            # 原图共用 Gemini 等前缀时，不拿明确指向另一张原图的 JSON。
            # 生成产物的 hash 关联仍可指向分析时的源图。
            if (src and not _HEX8_KEY.match(first)
                    and os.path.basename(src).split("_")[0].lower() == first):
                continue
            candidates.append(candidate)

    return candidates[0] if candidates else None


def _repair_missing_metadata_links(conn: sqlite3.Connection) -> int:
    """给已经入队但未匹配 JSON 的现有记录补齐路径和元数据。"""
    rows = conn.execute(
        "SELECT uuid, image_path, json_path FROM publish_queue "
        "WHERE json_path IS NULL OR json_path = ''"
    ).fetchall()
    repaired = 0
    for row in rows:
        image_path = row[1]
        if not image_path or not os.path.isfile(image_path):
            continue
        json_path = find_metadata_json(image_path)
        if not json_path:
            continue
        try:
            with open(json_path, "r", encoding="utf-8") as f:
                metadata = f.read()
        except OSError:
            continue
        conn.execute(
            "UPDATE publish_queue SET json_path = ?, metadata = ?, "
            "updated_at = datetime('now','localtime') WHERE uuid = ?",
            [json_path, metadata, row[0]],
        )
        repaired += 1
    if repaired:
        conn.commit()
    return repaired


# ── 分组（多图同稿）──────────────────────────────────────
# 投稿 JSON 里新增的 `group_id` 表示「这几张图属于同一次投稿」，最典型的是
# pixiv 多页作品：一次发布要把同组的所有图按 `group_order` 顺序一起交上去。
GROUP_STATUSES = ("pending", "uploading")


def _normalize_group_id(value) -> str:
    """把 JSON 里的 group_id 收敛成去空白的字符串；空值统一返回空串。"""
    if value is None or isinstance(value, bool):
        return ""
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    return str(value).strip()


def _normalize_group_order(value) -> int:
    """组内顺序：接受整数、数字字符串；看不懂就当 0（按入队顺序兜底）。"""
    if value is None or isinstance(value, bool):
        return 0
    if isinstance(value, (int, float)):
        return int(value)
    text = str(value).strip()
    if re.fullmatch(r"[+-]?\d+", text):
        return int(text)
    return 0


def metadata_group_fields(metadata) -> tuple[str, int]:
    """从投稿 JSON 里取 (group_id, group_order)。

    兼容三种写法：顶层 `group_id` / 顶层 `group_index`、嵌套 `metadata.group_id`。
    任何一项都取不到时返回 ("", 0)，也就是「单张稿件」。
    """
    if not isinstance(metadata, dict):
        return "", 0
    group_id = _normalize_group_id(metadata.get("group_id"))
    if not group_id:
        nested = metadata.get("metadata")
        if isinstance(nested, dict):
            group_id = _normalize_group_id(nested.get("group_id"))
    order_raw = metadata.get("group_order")
    if order_raw is None:
        order_raw = metadata.get("group_index")
    return group_id, _normalize_group_order(order_raw)


def backfill_group_fields(conn: sqlite3.Connection) -> int:
    """给库里已有、还没写 group_id 的记录从各自的投稿 JSON 回填分组字段。"""
    rows = conn.execute(
        "SELECT uuid, metadata FROM publish_queue WHERE group_id IS NULL OR group_id = ''"
    ).fetchall()
    repaired = 0
    for row in rows:
        raw = row[1]
        if not raw:
            continue
        try:
            metadata = json.loads(raw)
        except (TypeError, ValueError):
            continue
        group_id, group_order = metadata_group_fields(metadata)
        if not group_id:
            continue
        conn.execute(
            "UPDATE publish_queue SET group_id = ?, group_order = ? WHERE uuid = ?",
            [group_id, group_order, row[0]],
        )
        repaired += 1
    if repaired:
        conn.commit()
    return repaired


def _group_member_rows(conn, group_id: str, status_column: str,
                       statuses=GROUP_STATUSES) -> list:
    """同组里还没发完的成员，按 group_order 升序、入队 id 升序（= 页码顺序）。"""
    placeholders = ",".join("?" for _ in statuses)
    return conn.execute(
        f"SELECT * FROM publish_queue WHERE group_id = ? "
        f"AND {status_column} IN ({placeholders}) "
        f"ORDER BY group_order ASC, id ASC",
        [group_id, *statuses],
    ).fetchall()


def _row_keys(row) -> set:
    return set(row.keys()) if hasattr(row, "keys") else set()


def _flag_arg(raw, default: bool) -> bool:
    """查询参数的布尔解析：不传用默认值，认 1/0/true/false/yes/no/on/off。"""
    if raw is None:
        return default
    text = str(raw).strip().lower()
    if text in ("", "auto"):
        return default
    return text in ("1", "true", "yes", "on", "y")


def _claim_mode(raw) -> str:
    """claim 语义：auto（默认，只有多图组才自动占位）/ always / never。"""
    if raw is None:
        return "auto"
    text = str(raw).strip().lower()
    if text in ("", "auto"):
        return "auto"
    if text in ("1", "true", "yes", "on", "y"):
        return "always"
    return "never"


def _queued_image_for_json(json_path: str) -> str | None:
    """这条 JSON 已经在发布队列里的话，沿用当初配好的那张。

    历史兼容用：库里已有的配对是用户实际发过的，重拖不该换图；而且这样
    `add_to_queue` 能报「图片路径已在队列中」而不是「无法确定对应原图」。
    """
    target = os.path.normcase(os.path.abspath(json_path))
    try:
        conn = sqlite3.connect(DB_PATH)
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            "SELECT image_path, json_path FROM publish_queue "
            "WHERE json_path IS NOT NULL AND json_path != ''"
        ).fetchall()
    except sqlite3.Error:
        return None
    finally:
        try:
            conn.close()
        except Exception:
            pass
    for row in rows:
        stored = str(row["json_path"] or "")
        if not stored or os.path.normcase(os.path.abspath(stored)) != target:
            continue
        image = str(row["image_path"] or "")
        if image and os.path.isfile(image):
            return os.path.abspath(image)
    return None


def _ledger_selected_file(json_path: str, key: str) -> str | None:
    """本轮首图审计台账里记的交付图（`<key>_<HHMMSS>-…-audit-first-image-audit.json`）。"""
    if not key:
        return None
    json_dir = os.path.dirname(json_path) or "."
    stamp = json_task_time(json_path)
    prefix = f"{key}_{stamp}" if stamp else key
    try:
        entries = sorted(os.listdir(json_dir))
    except OSError:
        return None
    for entry in entries:
        if not entry.endswith("-audit-first-image-audit.json") or not entry.startswith(prefix):
            continue
        try:
            with open(os.path.join(json_dir, entry), "r", encoding="utf-8") as f:
                record = json.load(f)
        except (OSError, ValueError):
            continue
        selected = str((record or {}).get("selected_file") or "").strip()
        if not selected or not os.path.isfile(selected):
            continue
        if not image_belongs_to_key(selected, key):
            continue
        return os.path.abspath(selected)
    return None


def find_image_for_json(json_path: str) -> str | None:
    """根据结果 JSON 定位它对应的那张图 —— 也就是**该投出去的那张**。

    分层判据，越靠前越权威；除第 ① 层（库里已配好的历史配对）以外，
    任何一层返回的图都必须与 JSON 的 key 对得上：

      ① 这条 JSON 已在发布队列里 → 沿用当初配对的那张（历史兼容，重拖不换图）
      ② 同目录里本轮的首图审计台账 `selected_file`（管线自己记的交付图）
      ③ 同目录里 key 对得上的图，且只有一张不是打回候选（`-aN` / `rejected-` 先排除）
      ④ key 对得上的图全都带打回标记 → 只可能是它（首图审计耗尽时就是这么交付的）
      ⑤ 旧流程「保存到原图同目录」：JSON 内 `source_image_path` 指向的图，
         且它的文件名与 JSON 的 key 一致
      都确定不了就返回 None —— 宁可让用户看到「无法确定对应原图」，
      也不要静默配错图。

    历史背景（2026-10-09 修复）：生成流程写进 JSON 的 `source_image_path` 是**本次生成的
    输入源图**，而 JSON 名里的 key 是**生成任务的 hash**；旧的「无条件优先 source_image_path」
    会把输入源图当成投稿图（实测历史上有 703 条这样的 JSON 会配到跟实际投出去的不一样的图）。
    只有「保存到原图同目录（不生成图片）」那种流程里源图才等于投稿图，所以第 ⑤ 层额外要求 key 一致。
    """
    if not os.path.isfile(json_path):
        return None
    key = json_task_key(json_path)

    queued = _queued_image_for_json(json_path)
    if queued:
        return queued

    ledger = _ledger_selected_file(json_path, key)
    if ledger:
        return ledger

    json_dir = os.path.dirname(json_path) or "."
    try:
        entries = os.listdir(json_dir)
    except OSError:
        return None
    candidates = [os.path.join(json_dir, entry) for entry in sorted(entries)
                  if entry.lower().endswith(IMAGE_EXTS) and image_belongs_to_key(entry, key)]
    delivered = [c for c in candidates if not is_rejected_candidate(c)]
    if len(delivered) == 1:
        return delivered[0]
    if not delivered and len(candidates) == 1:
        return candidates[0]

    src = _read_json_source_image_path(json_path)
    if src and os.path.isfile(src) and image_belongs_to_key(src, key):
        return src
    return None


def compute_md5(file_path: str) -> str:
    h = hashlib.md5()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def image_to_base64(image_path: str) -> str | None:
    try:
        with open(image_path, "rb") as f:
            return base64.b64encode(f.read()).decode("ascii")
    except Exception:
        return None


# ── Flask App ─────────────────────────────────────────────
flask_app = Flask(__name__)
flask_app.teardown_appcontext(close_db)


@flask_app.after_request
def _add_cors_headers(resp):
    """油猴脚本在 chichi-pui.com 页面上访问本机 127.0.0.1:18765，需要跨域头。"""
    resp.headers.setdefault("Access-Control-Allow-Origin", "*")
    resp.headers.setdefault("Access-Control-Allow-Methods", "GET, PUT, POST, DELETE, OPTIONS")
    resp.headers.setdefault("Access-Control-Allow-Headers", "Content-Type")
    resp.headers.setdefault("Access-Control-Allow-Private-Network", "true")
    return resp


STATUS_LABELS = {"pending": "待上传", "uploading": "正在上传", "uploaded": "已上传", "error": "错误"}
STATUS_VALUES = {label: value for value, label in STATUS_LABELS.items()}


@flask_app.route("/api/config", methods=["GET"])
def api_get_config():
    """投稿开关查询：Pixiv 关闭时油猴脚本不提供「💾 优化版 / 原版」按钮。"""
    cfg = load_config()
    return jsonify({
        "code": 0,
        "data": {
            "pixiv_enabled": bool(cfg.get("pixiv_enabled", False)),
            "show_pixiv": bool(cfg.get("show_pixiv", True)),
            "show_chichipui": bool(cfg.get("show_chichipui", True)),
        },
    })


def _row_to_item(r) -> dict:
    item = dict(r)
    item["image_base64"] = image_to_base64(r["image_path"])
    if item["metadata"]:
        try:
            item["metadata"] = json.loads(item["metadata"])
        except json.JSONDecodeError:
            pass
    return item


def _chichipui_source_path(db, row) -> str:
    """chichi-pui 该上传哪个文件：<=10MB 用原图，超限用同目录 WebP 变体（原图保留）。

    变体按需生成并写回 `chichipui_image_path`，生成失败时退回原图（由前端体积上限兜底报错）。
    """
    original = str(row["image_path"] or "")
    columns = row.keys() if hasattr(row, "keys") else []
    cached = str(row["chichipui_image_path"] or "") if "chichipui_image_path" in columns else ""
    if cached and os.path.isfile(cached):
        return cached
    try:
        from utils.publish_variant import ensure_publish_variant

        info = ensure_publish_variant(original)
    except Exception as exc:  # noqa: BLE001 - 压缩失败不该阻断上传，退回原图并留日志
        print(f"[publish] WebP 变体生成失败，退回原图 {original}: {exc}")
        return original
    publish_path = str(info.get("publish_path") or original)
    if os.path.normcase(os.path.abspath(publish_path)) != os.path.normcase(os.path.abspath(original)):
        try:
            db.execute("UPDATE publish_queue SET chichipui_image_path = ?, "
                       "updated_at = datetime('now','localtime') WHERE uuid = ?",
                       [publish_path, row["uuid"]])
            db.commit()
        except sqlite3.OperationalError:
            # 老库/精简测试表可能没有 updated_at：退一步只写路径
            db.execute("UPDATE publish_queue SET chichipui_image_path = ? WHERE uuid = ?",
                       [publish_path, row["uuid"]])
            db.commit()
        except Exception as exc:  # noqa: BLE001
            print(f"[publish] 记录 chichipui_image_path 失败: {exc}")
    return publish_path


def _row_to_item_for_platform(db, r, platform: str) -> dict:
    """按平台取不同的上传文件：pixiv 用原图，chichi-pui 超 10MB 时用 WebP 变体。"""
    item = _row_to_item(r)
    if platform == "chichipui":
        source = _chichipui_source_path(db, r)
        item["publish_image_path"] = source
        item["publish_image_is_variant"] = os.path.normcase(source) != os.path.normcase(item["image_path"])
        item["image_base64"] = image_to_base64(source)
    else:
        item["publish_image_path"] = item["image_path"]
        item["publish_image_is_variant"] = False
    return item


@flask_app.route("/api/queue", methods=["GET"])
def api_list():
    """查询列表：默认 20 条，按时间倒序，支持翻页"""
    page = request.args.get("page", 1, type=int)
    per_page = request.args.get("per_page", 20, type=int)
    pixiv_status = request.args.get("pixiv_status", None, type=str)
    chichipui_status = request.args.get("chichipui_status", None, type=str)
    group_id = request.args.get("group_id", None, type=str)

    db = get_db()
    conditions = []
    params = []
    if pixiv_status:
        conditions.append("pixiv_status = ?")
        params.append(pixiv_status)
    if chichipui_status:
        conditions.append("chichipui_status = ?")
        params.append(chichipui_status)
    if group_id is not None and group_id != "":
        conditions.append("group_id = ?")
        params.append(group_id)
    where = ("WHERE " + " AND ".join(conditions)) if conditions else ""

    row = db.execute(f"SELECT COUNT(*) as cnt FROM publish_queue {where}", params).fetchone()
    total = row["cnt"]

    offset = (page - 1) * per_page
    rows = db.execute(
        f"SELECT * FROM publish_queue {where} ORDER BY created_at DESC LIMIT ? OFFSET ?",
        params + [per_page, offset],
    ).fetchall()

    items = [_row_to_item(r) for r in rows]

    return jsonify({
        "page": page,
        "per_page": per_page,
        "total": total,
        "items": items,
    })


@flask_app.route("/api/queue/latest-pending", methods=["GET"])
def api_latest_pending():
    """拉取最新一条待上传数据。支持 ?platform=pixiv|chichipui，默认 pixiv

    多图同稿：取到的那条如果带 `group_id`，一次把**同组所有还没发完的图**按
    `group_order` 顺序一起返回（`data.group_items`），并对整组做占位（默认
    多图组自动置为 uploading），避免下一次轮询又把同组另一张当成新稿件发一遍。

    查询参数：
      platform    pixiv | chichipui
      claim       auto（默认，多图组自动占位）| always（单张也占位）| never
      with_base64 1（默认，组员附带 base64）| 0（只给元数据和路径，图走 /image 拉）
    """
    platform = request.args.get("platform", "pixiv", type=str)
    if platform not in VALID_PLATFORM:
        return jsonify({"code": 400, "message": "invalid platform, use pixiv or chichipui"}), 400
    if platform == "pixiv" and not pixiv_posting_enabled():
        return jsonify({"code": 1, "message": "pixiv posting is disabled", "data": None})
    col = "pixiv_status" if platform == "pixiv" else "chichipui_status"
    claim_mode = _claim_mode(request.args.get("claim"))
    with_base64 = _flag_arg(request.args.get("with_base64"), True)
    # Chichi-pui 的多个标签页共享同一队列：领取单张也必须先占位，避免两个标签页
    # 在上传前同时拿到同一条。分组先等列表稳定，给连续入队留出窗口。
    if platform == "chichipui" and claim_mode == "auto":
        claim_mode = "always"
    stable_wait = platform == "chichipui" and _flag_arg(request.args.get("wait_group_stable"), True)
    interval = max(0.1, min(request.args.get("group_check_seconds", default=3, type=float) or 3, 30))
    stable_checks = max(1, min(request.args.get("group_stable_checks", default=3, type=int) or 3, 10))

    db = get_db()
    while True:
        row = db.execute(
            f"SELECT * FROM publish_queue WHERE {col} = 'pending' ORDER BY created_at DESC, id DESC LIMIT 1"
        ).fetchone()
        if not row:
            return jsonify({"code": 1, "message": f"no pending item for {platform}", "data": None})
        if not os.path.isfile(row["image_path"]):
            mark_queue_file_error(db, row["uuid"], "图片文件不存在：" + row["image_path"])
            continue

        group_id = str(row["group_id"] or "").strip() if "group_id" in _row_keys(row) else ""
        if group_id and stable_wait:
            # 首次快照后每 interval 秒重查；连续 stable_checks 次成员集合未变化才继续。
            def snapshot():
                return tuple((r["uuid"], r["group_order"]) for r in _group_member_rows(db, group_id, col))
            previous = snapshot()
            stable = 0
            while stable < stable_checks:
                time.sleep(interval)
                current = snapshot()
                if current == previous:
                    stable += 1
                else:
                    previous, stable = current, 0
            # 等待期间可能被另一个标签页领取；仅在仍 pending 时领取原组。
            current_row = db.execute(
                f"SELECT * FROM publish_queue WHERE uuid = ? AND {col} = 'pending'", [row["uuid"]]
            ).fetchone()
            if not current_row:
                continue
            row = current_row
            group_id = str(row["group_id"] or "").strip()
        members = _group_member_rows(db, group_id, col) if group_id else [row]

        items = []
        for member in members:
            if not os.path.isfile(member["image_path"]):
                # 同组里有一张缺图：只把这张标错，剩下的照发，避免整组永远堵在队头
                mark_queue_file_error(db, member["uuid"], "图片文件不存在：" + member["image_path"])
                continue
            item = _row_to_item_for_platform(db, member, platform)
            if not item["image_base64"]:
                mark_queue_file_error(db, member["uuid"], "图片文件为空或无法读取：" + member["image_path"])
                continue
            items.append(item)
        if not items:
            continue

        claimed = claim_mode == "always" or (claim_mode == "auto" and len(items) > 1)
        if claimed:
            now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            changed = 0
            for item in items:
                changed += db.execute(
                    f"UPDATE publish_queue SET {col} = 'uploading', updated_at = ? WHERE uuid = ? AND {col} = 'pending'",
                    [now, item["uuid"]],
                ).rowcount
            if changed != len(items):
                db.rollback()
                return jsonify({"code": 1, "message": f"item already claimed for {platform}", "data": None})
            db.commit()
            for item in items:
                item[col] = "uploading"

        leader = dict(items[0])
        group_items = []
        for item in items:
            entry = dict(item)
            # with_base64=0 时组员一条 base64 都不带（组长的图仍在 data.image_base64，向后兼容）
            if not with_base64:
                entry.pop("image_base64", None)
            group_items.append(entry)
        if group_id:
            leader["group_size"] = len(items)
            leader["group_items"] = group_items

        return jsonify({
            "code": 0,
            "message": "ok",
            "data": leader,
            "platform": platform,
            "group_id": group_id,
            "group_size": len(items),
            "group_claimed": claimed,
        })


@flask_app.route("/api/queue/<item_uuid>", methods=["GET"])
def api_get_by_uuid(item_uuid):
    """查询特定 UUID 数据"""
    db = get_db()
    row = db.execute("SELECT * FROM publish_queue WHERE uuid = ?", [item_uuid]).fetchone()
    if not row:
        return jsonify({"code": 404, "message": "uuid not found"}), 404
    return jsonify(_row_to_item(row))


@flask_app.route("/api/queue/group/<group_id>", methods=["GET"])
def api_get_group(group_id):
    """看一个分组里都有哪些稿件（默认只列还没发完的，`?all=1` 列全部）。

    每条不带 base64；要图就按 uuid 走 `/api/queue/<uuid>/image`。
    """
    include_all = _flag_arg(request.args.get("all"), False)
    platform = request.args.get("platform", "pixiv", type=str)
    if platform not in VALID_PLATFORM:
        return jsonify({"code": 400, "message": "invalid platform, use pixiv or chichipui"}), 400
    col = "pixiv_status" if platform == "pixiv" else "chichipui_status"
    db = get_db()
    if include_all:
        rows = db.execute(
            "SELECT * FROM publish_queue WHERE group_id = ? ORDER BY group_order ASC, id ASC",
            [group_id],
        ).fetchall()
    else:
        rows = _group_member_rows(db, group_id, col)
    items = []
    for row in rows:
        item = _row_to_item_for_platform(db, row, platform)
        item.pop("image_base64", None)
        items.append(item)
    if not items:
        return jsonify({"code": 404, "message": "group not found or nothing left to publish",
                        "group_id": group_id, "items": []}), 404
    return jsonify({"code": 0, "message": "ok", "group_id": group_id,
                    "platform": platform, "group_size": len(items), "items": items})


@flask_app.route("/api/queue/group/<group_id>/status", methods=["PUT"])
def api_update_group_status(group_id):
    """一次把同一个 group_id 的所有稿件状态改掉（多图同稿发完之后用这个收尾）。

    Body: {"platform": "pixiv"|"chichipui", "status": "uploading"|"uploaded"|"pending"|"error",
           "uuids": ["..."]}   # uuids 可选，只改其中几张
    """
    data = request.get_json(silent=True)
    try:
        sql, args = status_update(data)
    except ValueError as exc:
        return jsonify({"code": 400, "message": str(exc)}), 400
    platform = data.get("platform", "pixiv")
    new_status = data["status"]
    db = get_db()
    rows = db.execute(
        "SELECT * FROM publish_queue WHERE group_id = ? ORDER BY group_order ASC, id ASC",
        [group_id],
    ).fetchall()
    if not rows:
        return jsonify({"code": 404, "message": "group not found"}), 404
    wanted = data.get("uuids")
    if "published_at" in data and "uuids" in data and not isinstance(wanted, list):
        return jsonify({"code": 400, "message": "uuids must be an array"}), 400
    wanted_set = {str(u) for u in wanted} if isinstance(wanted, list) else None
    rows = [r for r in rows if wanted_set is None or r["uuid"] in wanted_set]

    updated = []
    skipped = []
    for row in rows:
        if new_status in ("pending", "uploading") and not os.path.isfile(row["image_path"]):
            mark_queue_file_error(db, row["uuid"], "图片文件不存在：" + row["image_path"])
            skipped.append({"uuid": row["uuid"], "reason": "image file missing"})
            continue
        db.execute(sql, [*args, row["uuid"]])
        updated.append(row["uuid"])
    db.execute(
        "UPDATE publish_queue SET error_message = '' WHERE group_id = ? "
        "AND pixiv_status <> 'error' AND chichipui_status <> 'error'",
        [group_id],
    )
    db.commit()
    return jsonify({"code": 0, "message": "ok", "group_id": group_id, "platform": platform,
                    "status": new_status, "updated": len(updated), "uuids": updated,
                    "skipped": skipped})


def _guess_mime(path: str) -> str:
    ext = os.path.splitext(str(path))[1].lower()
    explicit = {
        ".webp": "image/webp", ".png": "image/png", ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg", ".gif": "image/gif", ".bmp": "image/bmp",
    }
    # Windows 注册表里 .webp 常常没有登记，mimetypes 会退成 octet-stream，浏览器拿不到可预览类型
    return explicit.get(ext) or mimetypes.guess_type(path)[0] or "application/octet-stream"


@flask_app.route("/api/queue/<item_uuid>/image", methods=["GET"])
def api_get_image(item_uuid):
    """返回该平台该上传的图片二进制（前端可直接 fetch 为 Blob）。

    `?platform=chichipui` 且原图 >10MB 时返回 WebP 变体（image/webp）；
    原始 PNG/JPG 始终保留在 `image_path`，pixiv 端仍取原图。
    """
    db = get_db()
    platform = request.args.get("platform", "pixiv", type=str)
    row = db.execute("SELECT * FROM publish_queue WHERE uuid = ?", [item_uuid]).fetchone()
    if not row:
        return jsonify({"code": 404, "message": "uuid not found"}), 404
    img_path = _chichipui_source_path(db, row) if platform == "chichipui" else row["image_path"]
    if not os.path.isfile(img_path):
        mark_queue_file_error(db, item_uuid, "图片文件不存在：" + img_path)
        return jsonify({"code": 404, "message": "image file not found on disk"}), 404
    try:
        return send_file(img_path, mimetype=_guess_mime(img_path))
    except OSError:
        mark_queue_file_error(db, item_uuid, "图片文件无法读取：" + img_path)
        return jsonify({"code": 404, "message": "image file unavailable on disk"}), 404


@flask_app.route("/api/queue/<item_uuid>/status", methods=["PUT"])
def api_update_status(item_uuid):
    """修改状态: {"platform": "pixiv"|"chichipui", "status": "uploading"|"uploaded"|"pending"}"""
    data = request.get_json(silent=True)
    try:
        sql, args = status_update(data)
    except ValueError as exc:
        return jsonify({"code": 400, "message": str(exc)}), 400
    platform = data.get("platform", "pixiv")
    new_status = data["status"]
    db = get_db()
    row = db.execute("SELECT image_path FROM publish_queue WHERE uuid = ?", [item_uuid]).fetchone()
    if row is None:
        return jsonify({"code": 404, "message": "uuid not found"}), 404
    if new_status in ("pending", "uploading") and not os.path.isfile(row["image_path"]):
        mark_queue_file_error(db, item_uuid, "图片文件不存在：" + row["image_path"])
        return jsonify({"code": 409, "message": "image file missing; restore image before retrying"}), 409
    cur = db.execute(sql, [*args, item_uuid])
    db.execute("UPDATE publish_queue SET error_message = '' WHERE uuid = ? AND pixiv_status <> 'error' AND chichipui_status <> 'error'", [item_uuid])
    db.commit()
    if cur.rowcount == 0:
        return jsonify({"code": 404, "message": "uuid not found"}), 404
    return jsonify({"code": 0, "message": "ok", "uuid": item_uuid, "platform": platform, "status": new_status})


# ── 辅助：添加图片到队列（供 GUI 调用） ──────────────────
def add_json_to_queue(json_path: str) -> dict:
    """拖入结果 JSON 时：定位它对应的那张交付图并入队（携带该 JSON 作为元数据）。

    直接拖 JSON 也能入队，与原图拖拽行为一致；找图规则见 `find_image_for_json`
    （不再是「无条件优先 source_image_path」——生成流程里那是输入源图，不是成品）。
    """
    if not os.path.isfile(json_path):
        return {"ok": False, "message": f"文件不存在: {json_path}", "uuid": None}
    image_path = find_image_for_json(json_path)
    if not image_path:
        return {"ok": False,
                "message": "无法从结果 JSON 确定对应的交付图（key 对得上的图不止一张，"
                           "或都不对得上；请直接拖图片）",
                "uuid": None, "error": "ambiguous_image"}
    # 最后一道闸：配到的图必须与 JSON 的 key 对得上（已经是队列里那条既有配对的除外）
    key = json_task_key(json_path)
    if not image_belongs_to_key(image_path, key) and not _queued_image_for_json(json_path):
        return {"ok": False,
                "message": f"配到的图与投稿 JSON 对不上（JSON key={key or '空'}，"
                           f"图 {os.path.basename(image_path)}），未加入队列",
                "uuid": None, "error": "mismatched_pairing"}
    return add_to_queue(image_path, json_path_override=json_path)


def add_to_queue(image_path: str, json_path_override: str | None = None) -> dict:
    """返回 {"ok": bool, "message": str, "uuid": str|None}

    json_path_override: 显式传入元数据 JSON 路径（拖入 JSON 时使用），不再自动 find_metadata_json。
    """
    if not os.path.isfile(image_path):
        return {"ok": False, "message": f"图片文件不存在: {image_path}", "uuid": None}
    json_path = json_path_override or find_metadata_json(image_path)
    if not json_path or not os.path.isfile(json_path):
        return {"ok": False, "message": f"找不到对应的投稿 JSON，未添加图片: {image_path}",
                "uuid": None, "error": "missing_metadata"}
    try:
        with open(json_path, "r", encoding="utf-8") as f:
            metadata = json.load(f)
        if not isinstance(metadata, dict):
            raise ValueError("根节点必须是 JSON 对象")
        metadata_str = json.dumps(metadata, ensure_ascii=False)
    except (OSError, UnicodeError, ValueError) as exc:
        return {"ok": False, "message": f"投稿 JSON 无法读取或格式无效，未添加图片: {json_path} ({exc})",
                "uuid": None, "error": "invalid_metadata"}

    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    try:
        # 检查是否已存在相同路径
        existing = conn.execute(
            "SELECT uuid FROM publish_queue WHERE image_path = ?", [image_path]
        ).fetchone()
        if existing:
            return {"ok": False, "message": f"图片路径已在队列中: {existing['uuid']}", "uuid": None}

        # 检查是否已存在相同内容（MD5）
        image_md5 = compute_md5(image_path)
        existing_md5 = conn.execute(
            "SELECT uuid, image_path FROM publish_queue WHERE image_md5 = ?", [image_md5]
        ).fetchone()
        if existing_md5:
            return {
                "ok": False,
                "message": f"图片内容已存在 (MD5 重复): {existing_md5['uuid']} → {existing_md5['image_path']}",
                "uuid": None,
            }

        item_uuid = str(uuid.uuid4())
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        group_id, group_order = metadata_group_fields(metadata)
        # Pixiv 投稿关闭时新条目直接记 error，不留永远不会被处理的 pending
        pixiv_status = "pending" if pixiv_posting_enabled() else "error"
        conn.execute(
            """INSERT INTO publish_queue (uuid, image_path, image_md5, json_path, metadata,
               pixiv_status, chichipui_status, group_id, group_order, created_at, updated_at)
               VALUES (?, ?, ?, ?, ?, ?, 'pending', ?, ?, ?, ?)""",
            [item_uuid, image_path, image_md5, json_path, metadata_str,
             pixiv_status, group_id, group_order, now, now],
        )
        conn.commit()
        # chichi-pui 单张 10MB：入队时就把 WebP 变体算好（原图保留、绝不覆盖），
        # 这样油猴拉 latest-pending 时不必等十几秒编码；失败也不阻断入队，上传时还会再试一次。
        try:
            from utils.publish_variant import CHICHI_PUI_MAX_BYTES, ensure_publish_variant

            if os.path.getsize(image_path) > CHICHI_PUI_MAX_BYTES:
                info = ensure_publish_variant(image_path)
                if info.get("publish_path") and info["publish_path"] != image_path:
                    conn.execute("UPDATE publish_queue SET chichipui_image_path = ? WHERE uuid = ?",
                                 [info["publish_path"], item_uuid])
                    conn.commit()
        except Exception as exc:  # noqa: BLE001
            print(f"[publish] 入队时生成 WebP 变体失败（上传时会重试）: {exc}")
        message = f"已加入队列: {item_uuid[:8]}..."
        if group_id:
            message += f"（分组 {group_id} · 顺序 {group_order}）"
        return {"ok": True, "message": message, "uuid": item_uuid,
                "group_id": group_id, "group_order": group_order}
    except Exception as e:
        return {"ok": False, "message": str(e), "uuid": None}
    finally:
        conn.close()


# ── Flask 服务器线程 ──────────────────────────────────────
class FlaskServerThread(threading.Thread):
    def __init__(self, port: int):
        super().__init__(daemon=True)
        self.port = port
        self._stop_event = threading.Event()

    def run(self):
        # 静默 Flask 的 banner 输出，避免干扰 GUI 日志
        log = logging.getLogger("werkzeug")
        log.setLevel(logging.WARNING)
        flask_app.run(host="127.0.0.1", port=self.port, debug=False, use_reloader=False)

    def stop(self):
        self._stop_event.set()


# ── PyQt6 GUI ─────────────────────────────────────────────
from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QLabel, QPushButton, QLineEdit, QSpinBox, QTableWidget, QTableWidgetItem,
    QPlainTextEdit, QHeaderView, QAbstractItemView, QSplitter, QMessageBox,
    QStyledItemDelegate, QComboBox, QMenu, QToolTip, QCheckBox,
)
from PyQt6.QtCore import Qt, QTimer, pyqtSignal, QObject, QSize, QByteArray, QBuffer, QIODevice, QEvent
from PyQt6.QtGui import QDragEnterEvent, QDropEvent, QPixmap, QHelpEvent, QCursor
import subprocess


class _SignalBridge(QObject):
    """跨线程信号桥接"""
    log_signal = pyqtSignal(str)
    refresh_signal = pyqtSignal()


# ── 状态下拉代理 ──────────────────────────────────────────
class StatusDelegate(QStyledItemDelegate):
    def createEditor(self, parent, option, index):
        combo = QComboBox(parent)
        combo.setEditable(True)
        combo.addItems(list(STATUS_VALUES))
        return combo

    def setEditorData(self, editor, index):
        current = index.data(Qt.ItemDataRole.DisplayRole)
        idx = editor.findText(current)
        if idx >= 0:
            editor.setCurrentIndex(idx)
        else:
            editor.setCurrentText(current or "")

    def setModelData(self, editor, model, index):
        text = editor.currentText()
        model.setData(index, text, Qt.ItemDataRole.DisplayRole)

    def updateEditorGeometry(self, editor, option, index):
        editor.setGeometry(option.rect)


class PublishServerWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("图片发布 Server")
        self.resize(1100, 700)
        self.setAcceptDrops(True)

        self._config = load_config()
        self._server: FlaskServerThread | None = None
        self._signal = _SignalBridge()
        self._signal.log_signal.connect(self._append_log)
        self._signal.refresh_signal.connect(self._refresh_table)

        # 翻页与筛选状态
        self._current_page = 1
        self._per_page = 20
        self._total_count = 0
        self._pixiv_filter = "全部"
        self._chichipui_filter = "全部"

        central = QWidget()
        self.setCentralWidget(central)
        root_layout = QVBoxLayout(central)

        # ── 顶部：端口 + 启停 ──
        top_layout = QHBoxLayout()
        top_layout.addWidget(QLabel("监听端口:"))
        self.port_spin = QSpinBox()
        self.port_spin.setRange(1024, 65535)
        self.port_spin.setValue(self._config.get("port", DEFAULT_PORT))
        self.port_spin.valueChanged.connect(self._on_port_changed)
        top_layout.addWidget(self.port_spin)

        self.btn_start = QPushButton("启动 Server")
        self.btn_start.clicked.connect(self._toggle_server)
        top_layout.addWidget(self.btn_start)

        self.status_label = QLabel("● 未启动")
        top_layout.addWidget(self.status_label)
        top_layout.addSpacing(16)

        self.chk_pixiv_enabled = QCheckBox("启用 Pixiv 投稿")
        self.chk_pixiv_enabled.setChecked(bool(self._config.get("pixiv_enabled", False)))
        self.chk_pixiv_enabled.setToolTip(
            "关闭时不派发 Pixiv 投稿任务，油猴脚本也不再显示「💾 优化版 / 原版」按钮；chichi-pui 投稿不受影响。")
        top_layout.addWidget(self.chk_pixiv_enabled)

        self.chk_show_pixiv = QCheckBox("显示 Pixiv")
        self.chk_show_pixiv.setChecked(bool(self._config.get("show_pixiv", True)))
        self.chk_show_pixiv.setToolTip("在表格和筛选栏中显示 Pixiv 列")
        top_layout.addWidget(self.chk_show_pixiv)

        self.chk_show_chichipui = QCheckBox("显示 Chichi-pui")
        self.chk_show_chichipui.setChecked(bool(self._config.get("show_chichipui", True)))
        self.chk_show_chichipui.setToolTip("在表格和筛选栏中显示 Chichi-pui 列")
        top_layout.addWidget(self.chk_show_chichipui)

        top_layout.addStretch()

        root_layout.addLayout(top_layout)

        # ── 筛选栏 ──
        filter_layout = QHBoxLayout()
        self.label_filter_pixiv = QLabel("筛选 Pixiv:")
        filter_layout.addWidget(self.label_filter_pixiv)
        self.filter_pixiv = QComboBox()
        self.filter_pixiv.addItems(["全部", *STATUS_VALUES])
        self.filter_pixiv.currentTextChanged.connect(self._on_filter_changed)
        filter_layout.addWidget(self.filter_pixiv)

        filter_layout.addSpacing(20)
        self.label_filter_chichipui = QLabel("筛选 Chichi-pui:")
        filter_layout.addWidget(self.label_filter_chichipui)
        self.filter_chichipui = QComboBox()
        self.filter_chichipui.addItems(["全部", *STATUS_VALUES])
        self.filter_chichipui.currentTextChanged.connect(self._on_filter_changed)
        filter_layout.addWidget(self.filter_chichipui)

        filter_layout.addStretch()
        root_layout.addLayout(filter_layout)

        # ── 中部：表格 + 日志 ──
        splitter = QSplitter(Qt.Orientation.Vertical)

        # 表格
        self.table = QTableWidget()
        self.table.setColumnCount(10)
        self.table.setHorizontalHeaderLabels(
            ["Pixiv", "Chichi-pui", "UUID", "图片路径", "MD5", "JSON路径", "创建时间", "分组",
             "Pixiv 发布时间", "Chichi-pui 发布时间"])
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.DoubleClicked)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setAlternatingRowColors(True)

        # 状态列使用下拉代理
        status_delegate = StatusDelegate(self.table)
        self.table.setItemDelegateForColumn(0, status_delegate)
        self.table.setItemDelegateForColumn(1, status_delegate)

        # 编辑后持久化
        self.table.cellChanged.connect(self._on_cell_changed)

        # 右键菜单
        self.table.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.table.customContextMenuRequested.connect(self._on_context_menu)

        # 悬浮预览：鼠标进入图片路径列时显示缩略图
        self.table.setMouseTracking(True)
        self.table.cellEntered.connect(self._on_cell_hover)
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(3, QHeaderView.ResizeMode.Stretch)
        header.setSectionResizeMode(4, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(5, QHeaderView.ResizeMode.Stretch)
        header.setSectionResizeMode(6, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(7, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(8, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(9, QHeaderView.ResizeMode.ResizeToContents)
        splitter.addWidget(self.table)

        # 日志
        log_widget = QWidget()
        log_layout = QVBoxLayout(log_widget)
        log_layout.setContentsMargins(0, 0, 0, 0)
        log_label = QLabel("日志:")
        log_layout.addWidget(log_label)
        self.log_text = QPlainTextEdit()
        self.log_text.setReadOnly(True)
        self.log_text.setMaximumBlockCount(500)
        log_layout.addWidget(self.log_text)
        splitter.addWidget(log_widget)
        splitter.setSizes([400, 200])

        root_layout.addWidget(splitter)

        # ── 底部按钮 ──
        bottom_layout = QHBoxLayout()

        # 翻页控件
        bottom_layout.addWidget(QLabel("每页:"))
        self.per_page_spin = QSpinBox()
        self.per_page_spin.setRange(5, 200)
        self.per_page_spin.setValue(self._per_page)
        self.per_page_spin.valueChanged.connect(self._on_per_page_changed)
        bottom_layout.addWidget(self.per_page_spin)

        self.btn_prev = QPushButton("上一页")
        self.btn_prev.clicked.connect(self._go_prev_page)
        bottom_layout.addWidget(self.btn_prev)

        self.page_label = QLabel("第 1 页 / 共 1 页")
        bottom_layout.addWidget(self.page_label)

        self.btn_next = QPushButton("下一页")
        self.btn_next.clicked.connect(self._go_next_page)
        bottom_layout.addWidget(self.btn_next)

        bottom_layout.addSpacing(30)

        self.btn_refresh = QPushButton("刷新列表")
        self.btn_refresh.clicked.connect(self._refresh_table)
        bottom_layout.addWidget(self.btn_refresh)

        self.btn_clear_uploaded = QPushButton("清除已上传记录")
        self.btn_clear_uploaded.clicked.connect(self._clear_uploaded)
        bottom_layout.addWidget(self.btn_clear_uploaded)

        self.btn_delete_selected = QPushButton("删除选中行")
        self.btn_delete_selected.clicked.connect(self._delete_selected)
        bottom_layout.addWidget(self.btn_delete_selected)
        bottom_layout.addStretch()

        url_label = QLabel(f"API 地址: http://127.0.0.1:{self.port_spin.value()}/api/queue")
        bottom_layout.addWidget(url_label)
        root_layout.addLayout(bottom_layout)

        # 定时刷新
        self._refresh_timer = QTimer()
        self._refresh_timer.timeout.connect(self._refresh_table)
        self._refresh_timer.start(5000)  # 5 秒刷新

        # 图片悬浮预览缓存
        self._tooltip_cache = {}

        # 平台显示 / Pixiv 投稿开关（持久化到 config-publish.json）
        self._apply_platform_visibility()
        self.chk_show_pixiv.toggled.connect(self._on_show_platform_toggled)
        self.chk_show_chichipui.toggled.connect(self._on_show_platform_toggled)
        self.chk_pixiv_enabled.toggled.connect(self._on_pixiv_enabled_toggled)

        # 初始化数据库并刷新
        missing = init_db()
        self._refresh_table()
        self._log("GUI 初始化完成，数据库就绪。")
        self._log("Pixiv 投稿开关：" + ("开启" if self._config.get("pixiv_enabled", False) else "关闭"))
        if missing:
            self._log(f"启动检查：{len(missing)} 条待发送记录的图片已缺失，已标为错误并跳过。")

        # 端口空闲则自动启动
        saved_port = self._config.get("port", DEFAULT_PORT)
        if port_is_available(saved_port):
            self._start_server()
            self._log(f"端口 {saved_port} 空闲，已自动启动。")
        else:
            self._log(f"端口 {saved_port} 已被占用，请手动切换端口后启动。")

    # ── 平台显示 / Pixiv 投稿开关 ──
    def _apply_platform_visibility(self):
        show_p = bool(self._config.get("show_pixiv", True))
        show_c = bool(self._config.get("show_chichipui", True))
        self.table.setColumnHidden(0, not show_p)
        self.table.setColumnHidden(1, not show_c)
        self.table.setColumnHidden(8, not show_p)
        self.table.setColumnHidden(9, not show_c)
        self.label_filter_pixiv.setVisible(show_p)
        self.filter_pixiv.setVisible(show_p)
        self.label_filter_chichipui.setVisible(show_c)
        self.filter_chichipui.setVisible(show_c)

    def _on_show_platform_toggled(self, _checked=None):
        self._config["show_pixiv"] = self.chk_show_pixiv.isChecked()
        self._config["show_chichipui"] = self.chk_show_chichipui.isChecked()
        save_config(self._config)
        self._apply_platform_visibility()
        # 隐藏平台时把它的筛选重置为「全部」，避免隐藏条件下还在过滤
        if not self._config["show_pixiv"] and self.filter_pixiv.currentText() != "全部":
            self.filter_pixiv.setCurrentText("全部")
        if not self._config["show_chichipui"] and self.filter_chichipui.currentText() != "全部":
            self.filter_chichipui.setCurrentText("全部")
        self._refresh_table()

    def _on_pixiv_enabled_toggled(self, checked):
        self._config["pixiv_enabled"] = bool(checked)
        save_config(self._config)
        if not checked:
            conn = sqlite3.connect(DB_PATH)
            try:
                voided = void_pixiv_unfinished(conn)
            finally:
                conn.close()
            self._log(f"Pixiv 投稿已关闭：{voided} 条未完成的 Pixiv 记录（pending/uploading）已置为 error；chichi-pui 状态未改动。")
        else:
            self._log("Pixiv 投稿已开启。")
        self._refresh_table()

    # ── 筛选变更 ──
    def _on_filter_changed(self):
        self._pixiv_filter = self.filter_pixiv.currentText()
        self._chichipui_filter = self.filter_chichipui.currentText()
        self._current_page = 1  # 重置到第一页
        self._refresh_table()

    # ── 每页数量变更 ──
    def _on_per_page_changed(self, val):
        self._per_page = val
        self._current_page = 1
        self._refresh_table()

    # ── 翻页 ──
    def _go_prev_page(self):
        if self._current_page > 1:
            self._current_page -= 1
            self._refresh_table()

    def _go_next_page(self):
        total_pages = max(1, (self._total_count + self._per_page - 1) // self._per_page)
        if self._current_page < total_pages:
            self._current_page += 1
            self._refresh_table()

    # ── 拖拽支持 ──
    def dragEnterEvent(self, event: QDragEnterEvent):
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event: QDropEvent):
        urls = event.mimeData().urls()
        added = 0
        skipped = 0
        skipped_reasons = []
        for url in urls:
            path = url.toLocalFile()
            if not os.path.isfile(path):
                continue
            ext = os.path.splitext(path)[1].lower()
            if ext == ".json":
                # 直接拖入结果 JSON：定位它对应的交付图并入队（携带该 JSON 作为元数据）
                result = add_json_to_queue(path)
                if result["ok"]:
                    added += 1
                    self._log(f"[+] {os.path.basename(path)} → {result['uuid']}")
                else:
                    skipped += 1
                    self._log(f"[!] {os.path.basename(path)}: {result['message']}")
                    if result.get("error") in ("missing_metadata", "invalid_metadata",
                                               "ambiguous_image", "mismatched_pairing"):
                        skipped_reasons.append(f"{os.path.basename(path)}: {result['message']}")
                continue
            if ext not in (".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif"):
                continue
            result = add_to_queue(path)
            if result["ok"]:
                added += 1
                self._log(f"[+] {os.path.basename(path)} → {result['uuid']}")
            else:
                skipped += 1
                self._log(f"[!] {os.path.basename(path)}: {result['message']}")
                if result.get("error") in ("missing_metadata", "invalid_metadata"):
                    skipped_reasons.append(f"{os.path.basename(path)}: {result['message']}")
        self._current_page = 1
        self._refresh_table()
        self._log(f"拖拽完成：成功 {added}，跳过 {skipped}")
        if skipped_reasons:
            QMessageBox.warning(self, "有文件未加入发布队列",
                                "以下文件未加入发布队列：\n\n" + "\n".join(skipped_reasons))

    # ── 表格刷新 ──
    def _refresh_table(self):
        # 临时断开信号，避免 setItem 触发持久化
        self.table.cellChanged.disconnect(self._on_cell_changed)

        # 构建筛选条件
        status_map = STATUS_VALUES
        conditions = []
        params = []
        if self._pixiv_filter != "全部":
            conditions.append("pixiv_status = ?")
            params.append(status_map.get(self._pixiv_filter, self._pixiv_filter))
        if self._chichipui_filter != "全部":
            conditions.append("chichipui_status = ?")
            params.append(status_map.get(self._chichipui_filter, self._chichipui_filter))
        where = ("WHERE " + " AND ".join(conditions)) if conditions else ""

        conn = sqlite3.connect(DB_PATH)
        conn.row_factory = sqlite3.Row

        # 查询总数
        row = conn.execute(f"SELECT COUNT(*) as cnt FROM publish_queue {where}", params).fetchone()
        self._total_count = row["cnt"]

        # 计算总页数，修正当前页
        total_pages = max(1, (self._total_count + self._per_page - 1) // self._per_page)
        if self._current_page > total_pages:
            self._current_page = total_pages

        # 分页查询
        offset = (self._current_page - 1) * self._per_page
        rows = conn.execute(
            f"SELECT * FROM publish_queue {where} ORDER BY created_at DESC LIMIT ? OFFSET ?",
            params + [self._per_page, offset],
        ).fetchall()
        conn.close()

        # 更新翻页按钮和标签
        self.btn_prev.setEnabled(self._current_page > 1)
        self.btn_next.setEnabled(self._current_page < total_pages)
        self.page_label.setText(f"第 {self._current_page} 页 / 共 {total_pages} 页 (共 {self._total_count} 条)")

        self.table.setRowCount(len(rows))
        for i, r in enumerate(rows):
            keys = set(r.keys())
            raw_p = r["pixiv_status"] if "pixiv_status" in keys else r["status"] if "status" in keys else "pending"
            raw_c = r["chichipui_status"] if "chichipui_status" in keys else "pending"
            for col, status in ((0, raw_p), (1, raw_c)):
                status_item = QTableWidgetItem(STATUS_LABELS.get(status, status))
                if status == "error":
                    status_item.setToolTip(r["error_message"] or "发布错误")
                self.table.setItem(i, col, status_item)
            # UUID
            uuid_item = QTableWidgetItem(r["uuid"])
            uuid_item.setFlags(uuid_item.flags() & ~Qt.ItemFlag.ItemIsEditable)
            self.table.setItem(i, 2, uuid_item)
            img_item = QTableWidgetItem(r["image_path"])
            img_item.setData(Qt.ItemDataRole.ToolTipRole, r["image_path"])
            self.table.setItem(i, 3, img_item)
            # MD5
            md5_item = QTableWidgetItem(r["image_md5"] or "")
            md5_item.setFlags(md5_item.flags() & ~Qt.ItemFlag.ItemIsEditable)
            self.table.setItem(i, 4, md5_item)
            self.table.setItem(i, 5, QTableWidgetItem(r["json_path"] or "(无)"))
            # 创建时间
            time_item = QTableWidgetItem(r["created_at"])
            time_item.setFlags(time_item.flags() & ~Qt.ItemFlag.ItemIsEditable)
            self.table.setItem(i, 6, time_item)
            # 分组（多图同稿）：显示 group_id，悬浮看组内顺序与同组张数
            group_value = str(r["group_id"] or "") if "group_id" in keys else ""
            order_value = r["group_order"] if "group_order" in keys else 0
            group_item = QTableWidgetItem(group_value)
            if group_value:
                group_item.setToolTip(f"分组 {group_value} · 组内顺序 {order_value}")
            self.table.setItem(i, 7, group_item)
            for col, platform in enumerate(VALID_PLATFORM, start=8):
                stamp = r[f"{platform}_published_at"]
                local = ""
                if stamp:
                    try:
                        dt = datetime.fromisoformat(stamp.replace("Z", "+00:00"))
                        local = dt.astimezone().strftime("%Y-%m-%d %H:%M:%S")
                    except (ValueError, OverflowError, OSError):
                        local = stamp
                published = QTableWidgetItem(local)
                published.setToolTip(stamp or "")
                published.setFlags(published.flags() & ~Qt.ItemFlag.ItemIsEditable)
                self.table.setItem(i, col, published)

        self.table.cellChanged.connect(self._on_cell_changed)

    # ── 清除已上传 ──
    def _clear_uploaded(self):
        pixiv_on = bool(self._config.get("pixiv_enabled", False))
        if pixiv_on:
            question = "确定要清除两个平台都已上传的记录吗？"
            sql = "DELETE FROM publish_queue WHERE pixiv_status = 'uploaded' AND chichipui_status = 'uploaded'"
            done_msg = "已清除两个平台都已上传的记录。"
        else:
            question = "Pixiv 投稿已关闭：确定要清除 chichi-pui 已上传、Pixiv 为 error/uploaded 的记录吗？"
            sql = ("DELETE FROM publish_queue WHERE chichipui_status = 'uploaded' "
                   "AND pixiv_status IN ('uploaded', 'error')")
            done_msg = "已清除 chichi-pui 已上传的记录（Pixiv 投稿关闭）。"
        reply = QMessageBox.question(
            self, "确认", question,
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
        )
        if reply != QMessageBox.StandardButton.Yes:
            return
        conn = sqlite3.connect(DB_PATH)
        conn.execute(sql)
        conn.commit()
        conn.close()
        self._current_page = 1
        self._refresh_table()
        self._log(done_msg)

    # ── 删除选中 ──
    def _delete_selected(self):
        selected = self.table.selectionModel().selectedRows()
        if not selected:
            QMessageBox.information(self, "提示", "请先选中要删除的行。")
            return
        reply = QMessageBox.question(
            self, "确认", f"确定要删除选中的 {len(selected)} 条记录吗？",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
        )
        if reply != QMessageBox.StandardButton.Yes:
            return
        conn = sqlite3.connect(DB_PATH)
        for idx in selected:
            uuid_item = self.table.item(idx.row(), 2)
            if uuid_item:
                conn.execute("DELETE FROM publish_queue WHERE uuid = ?", [uuid_item.text()])
        conn.commit()
        conn.close()
        self._current_page = 1
        self._refresh_table()
        self._log(f"删除 {len(selected)} 条记录。")

    # ── 右键菜单 ──
    def _on_context_menu(self, pos):
        item = self.table.itemAt(pos)
        if not item:
            return
        row = item.row()
        path_item = self.table.item(row, 3)
        image_path = path_item.text() if path_item else ""
        if not image_path or not os.path.isfile(image_path):
            return

        menu = QMenu(self.table)
        open_img = menu.addAction("打开图片")
        open_dir = menu.addAction("打开所在文件夹")
        action = menu.exec(self.table.viewport().mapToGlobal(pos))

        if action == open_img:
            os.startfile(image_path)
        elif action == open_dir:
            # 打开文件夹并选中该文件
            subprocess.Popen(['explorer', '/select,', image_path])

    # ── 悬浮预览 ──
    def _on_cell_hover(self, row: int, col: int):
        if col != 3:
            QToolTip.hideText()
            return
        image_path = self.table.item(row, col).text()
        if not image_path or not os.path.isfile(image_path):
            QToolTip.hideText()
            return
        tip = self._tooltip_cache.get(image_path)
        if tip is None:
            pixmap = QPixmap(image_path)
            if pixmap.isNull():
                self._tooltip_cache[image_path] = ""
                QToolTip.hideText()
                return
            scaled = pixmap.scaled(
                QSize(720, 720),
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
            ba = QByteArray()
            buf = QBuffer(ba)
            buf.open(QIODevice.OpenModeFlag.WriteOnly)
            scaled.save(buf, "PNG")
            b64 = ba.toBase64().data().decode()
            tip = f'<img src="data:image/png;base64,{b64}" style="max-width:720px;max-height:720px;">'
            self._tooltip_cache[image_path] = tip
        if tip:
            QToolTip.showText(QCursor.pos(), tip, self.table)
        else:
            QToolTip.hideText()

    # ── 单元格编辑回调 ──
    def _on_cell_changed(self, row: int, col: int):
        """双击编辑状态列或图片路径/JSON路径后自动持久化到数据库。"""
        uuid_item = self.table.item(row, 2)
        if not uuid_item:
            return
        item_uuid = uuid_item.text()
        new_value = self.table.item(row, col).text().strip()
        status_reverse = STATUS_VALUES

        if col in (0, 1):
            db_status = status_reverse.get(new_value, new_value)
            conn = sqlite3.connect(DB_PATH)
            try:
                item = conn.execute("SELECT image_path FROM publish_queue WHERE uuid = ?", [item_uuid]).fetchone()
                if item and db_status in ("pending", "uploading") and not os.path.isfile(item[0]):
                    mark_queue_file_error(conn, item_uuid, "图片文件不存在：" + item[0])
                    self._log(f"[{item_uuid[:8]}] 图片不存在，保持错误状态；恢复文件后再设为待上传。")
                else:
                    column = "pixiv_status" if col == 0 else "chichipui_status"
                    conn.execute(f"UPDATE publish_queue SET {column} = ?, updated_at = datetime('now','localtime') WHERE uuid = ?", [db_status, item_uuid])
                    conn.execute("UPDATE publish_queue SET error_message = '' WHERE uuid = ? AND pixiv_status <> 'error' AND chichipui_status <> 'error'", [item_uuid])
                    conn.commit()
                    self._log(f"[{item_uuid[:8]}] {'Pixiv' if col == 0 else 'Chichi-pui'} → {new_value}")
            finally:
                conn.close()
            self._refresh_table()
        elif col == 3:  # 图片路径
            conn = sqlite3.connect(DB_PATH)
            conn.execute("UPDATE publish_queue SET image_path = ?, updated_at = datetime('now','localtime') WHERE uuid = ?",
                         [new_value, item_uuid])
            conn.commit()
            conn.close()
            self._log(f"[{item_uuid[:8]}] 图片路径已更新")
        elif col == 5:  # JSON路径
            conn = sqlite3.connect(DB_PATH)
            conn.execute("UPDATE publish_queue SET json_path = ?, updated_at = datetime('now','localtime') WHERE uuid = ?",
                         [new_value, item_uuid])
            conn.commit()
            conn.close()
            self._log(f"[{item_uuid[:8]}] JSON路径已更新")
        elif col == 7:  # 分组
            conn = sqlite3.connect(DB_PATH)
            try:
                conn.execute("UPDATE publish_queue SET group_id = ?, updated_at = datetime('now','localtime') WHERE uuid = ?",
                             [new_value, item_uuid])
                conn.commit()
                members = conn.execute(
                    "SELECT COUNT(*) FROM publish_queue WHERE group_id = ? AND group_id <> ''",
                    [new_value]).fetchone()[0]
            finally:
                conn.close()
            self._log(f"[{item_uuid[:8]}] 分组 → {new_value or '(无)'}"
                      + (f"（同组共 {members} 条）" if new_value else ""))

    # ── 服务器启停 ──
    def _toggle_server(self):
        if self._server and self._server.is_alive():
            self._stop_server()
        else:
            self._start_server()

    def _start_server(self):
        conn = sqlite3.connect(DB_PATH)
        try:
            missing = check_pending_files(conn)
        finally:
            conn.close()
        if missing:
            self._log(f"启动检查：{len(missing)} 条缺图记录已标为错误。")
            self._refresh_table()
        port = self.port_spin.value()
        self._server = FlaskServerThread(port)
        self._server.start()
        self.btn_start.setText("停止 Server")
        self.status_label.setText(f"● 运行中 (port {port})")
        self._log(f"Server 已启动: http://127.0.0.1:{port}/api/queue")

    def _stop_server(self):
        if self._server:
            self._server.stop()
        self._server = None
        self.btn_start.setText("启动 Server")
        self.status_label.setText("● 未启动")
        self._log("Server 已停止。")

    def _on_port_changed(self, val):
        self._config["port"] = val
        save_config(self._config)
        if self._server and self._server.is_alive():
            self._log("端口已更改，请重启 Server 生效。")

    def _append_log(self, msg: str):
        self.log_text.appendPlainText(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}")

    def _log(self, msg: str):
        self._signal.log_signal.emit(msg)

    def closeEvent(self, event):
        # 托盘挂载时点关闭 = 隐藏到托盘（Flask 线程继续），完全退出走托盘菜单落到这里
        tray = getattr(self, "_tray", None)
        if tray is not None and tray.handle_close_event(event):
            return
        self._stop_server()
        event.accept()


def main():
    app = QApplication(sys.argv)

    # 单实例守卫：已有实例在运行时先唤起它，再询问是否仍要启动新实例
    listen_single_instance = None
    from PyQt6.QtWidgets import QMessageBox
    from utils.single_instance import already_running, notify_running_instance, start_listen
    if already_running("publish"):
        notify_running_instance("publish")
        answer = QMessageBox.question(
            None, "图片发布 Server",
            "检测到发布 Server 已在运行，已尝试唤起已有窗口。\n是否仍要启动新实例？",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No)
        if answer != QMessageBox.StandardButton.Yes:
            sys.exit(0)
    else:
        listen_single_instance = start_listen

    window = PublishServerWindow()
    window.show()

    from utils.tray_manager import attach_tray
    tray = attach_tray(window, title="图片发布 Server", letter="PS", color="#2e9e6b")
    if listen_single_instance is not None:
        listen_single_instance("publish", tray.show_window)

    sys.exit(app.exec())


# ── 冒烟测试 ─────────────────────────────────────────────
def smoke_test():
    """无 GUI 冒烟测试：验证数据库、入队、API 核心逻辑"""
    import tempfile

    # 用临时数据库，避免污染真实数据
    global DB_PATH, CONFIG_FILE
    original_db = DB_PATH
    original_config = CONFIG_FILE
    DB_PATH = os.path.join(tempfile.gettempdir(), "publish_smoke_test.db")
    tmpdir = tempfile.mkdtemp()
    CONFIG_FILE = os.path.join(tmpdir, "config.json")
    save_config({"port": DEFAULT_PORT, "pixiv_enabled": True})

    errors = []

    try:
        # 1. 建表
        init_db()
        print("[PASS] init_db")

        # 2. 模拟入队（构造假图片和假 JSON）
        img_path = os.path.join(tmpdir, "aaabbb_000001-test.jpg")
        json_path = os.path.join(tmpdir, "20260708-000000-aaabbb-test.json")
        # 生成最小合法 PNG（1x1 红色像素），QPixmap 能正确加载
        import struct, zlib as _zlib
        def _make_minimal_png(w=1, h=1, r=255, g=0, b=0):
            sig = b'\x89PNG\r\n\x1a\n'
            ihdr_data = struct.pack('>IIBBBBB', w, h, 8, 2, 0, 0, 0)
            ihdr = b'\x00\x00\x00\x0dIHDR' + ihdr_data
            ihdr += struct.pack('>I', _zlib.crc32(b'IHDR' + ihdr_data) & 0xFFFFFFFF)
            raw = b'\x00' + bytes([r, g, b]) * w
            for _ in range(1, h):
                raw += b'\x00' + bytes([r, g, b]) * w
            idat_data = _zlib.compress(raw)
            idat = struct.pack('>I', len(idat_data)) + b'IDAT' + idat_data
            idat += struct.pack('>I', _zlib.crc32(b'IDAT' + idat_data) & 0xFFFFFFFF)
            iend = b'\x00\x00\x00\x00IEND'
            iend += struct.pack('>I', _zlib.crc32(b'IEND') & 0xFFFFFFFF)
            return sig + ihdr + idat + iend
        with open(img_path, "wb") as f:
            f.write(_make_minimal_png())
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump({"prompt": "test prompt"}, f)

        result = add_to_queue(img_path)
        assert result["ok"], f"add_to_queue failed: {result['message']}"
        item_uuid = result["uuid"]
        print(f"[PASS] add_to_queue → {item_uuid}")

        # 3. 验证数据库字段
        conn = sqlite3.connect(DB_PATH)
        conn.row_factory = sqlite3.Row
        row = conn.execute("SELECT * FROM publish_queue WHERE uuid = ?", [item_uuid]).fetchone()
        assert row is not None, "record not found"
        assert row["pixiv_status"] == "pending", f"pixiv_status: {row['pixiv_status']}"
        assert row["chichipui_status"] == "pending", f"chichipui_status: {row['chichipui_status']}"
        assert row["image_md5"], "md5 empty"
        conn.close()
        print("[PASS] DB fields check")

        # 4. 测试 API（通过 Flask test client）
        with flask_app.test_client() as client:
            # 列表
            resp = client.get("/api/queue?pixiv_status=pending")
            data = resp.get_json()
            assert data["total"] >= 1, "list empty"
            print(f"[PASS] GET /api/queue (total={data['total']})")

            # latest-pending
            resp = client.get("/api/queue/latest-pending?platform=pixiv")
            data = resp.get_json()
            assert data["code"] == 0, f"expected code=0, got {data}"
            assert data["data"]["uuid"] == item_uuid, "uuid mismatch"
            print("[PASS] GET /api/queue/latest-pending?platform=pixiv")

            resp = client.get("/api/queue/latest-pending?platform=chichipui")
            data = resp.get_json()
            assert data["code"] == 0
            assert data["data"]["uuid"] == item_uuid
            print("[PASS] GET /api/queue/latest-pending?platform=chichipui")

            # get by uuid
            resp = client.get(f"/api/queue/{item_uuid}")
            data = resp.get_json()
            assert "image_base64" in data, "missing image_base64"
            print("[PASS] GET /api/queue/{uuid}")

            # get image blob
            resp = client.get(f"/api/queue/{item_uuid}/image")
            assert resp.status_code == 200, f"image status: {resp.status_code}"
            assert resp.content_type.startswith("image/"), f"content_type: {resp.content_type}"
            print("[PASS] GET /api/queue/{uuid}/image")

            # 更新 pixiv 状态
            resp = client.put(
                f"/api/queue/{item_uuid}/status",
                json={"platform": "pixiv", "status": "uploaded"},
            )
            data = resp.get_json()
            assert data["code"] == 0, f"update failed: {data}"
            assert data["platform"] == "pixiv"
            print("[PASS] PUT /api/queue/{uuid}/status (pixiv=uploaded)")

            # 验证 pixiv 已更新但 chichipui 未变
            resp = client.get(f"/api/queue/{item_uuid}")
            data = resp.get_json()
            assert data["pixiv_status"] == "uploaded"
            assert data["chichipui_status"] == "pending"
            print("[PASS] 双状态独立验证")

            # 更新 chichipui 状态
            resp = client.put(
                f"/api/queue/{item_uuid}/status",
                json={"platform": "chichipui", "status": "uploading"},
            )
            assert resp.get_json()["code"] == 0
            print("[PASS] PUT /api/queue/{uuid}/status (chichipui=uploading)")

            # 非法状态
            resp = client.put(
                f"/api/queue/{item_uuid}/status",
                json={"platform": "pixiv", "status": "invalid"},
            )
            assert resp.status_code == 400
            print("[PASS] 非法 status 返回 400")

            # 非法平台
            resp = client.put(
                f"/api/queue/{item_uuid}/status",
                json={"platform": "invalid", "status": "pending"},
            )
            assert resp.status_code == 400
            print("[PASS] 非法 platform 返回 400")

            # ===== 悬浮预览工具链自测 =====
            print("\n--- 悬浮预览工具链自测 ---")

            # 确保 QApplication 实例存在（QPixmap 依赖）
            _app = QApplication.instance()
            if _app is None:
                _app = QApplication(sys.argv)
            print(f"[PASS] QApplication 实例: {_app}")

            # 测试 QPixmap 缩放 + base64 转换链路
            pixmap = QPixmap(img_path)
            assert not pixmap.isNull(), "QPixmap 加载失败"
            print(f"[PASS] QPixmap 加载: {pixmap.width()}x{pixmap.height()}")

            scaled = pixmap.scaled(QSize(720, 720), Qt.AspectRatioMode.KeepAspectRatio,
                                    Qt.TransformationMode.SmoothTransformation)
            assert max(scaled.width(), scaled.height()) <= 720, "缩放后超出 720px 限制"
            print(f"[PASS] 缩放: {scaled.width()}x{scaled.height()} (max 720)")

            ba = QByteArray()
            buf = QBuffer(ba)
            buf.open(QIODevice.OpenModeFlag.WriteOnly)
            scaled.save(buf, "PNG")
            b64 = ba.toBase64().data().decode()
            assert len(b64) > 100, "base64 过短"
            assert b64.startswith("iVBOR"), f"不是 PNG base64: {b64[:20]}..."
            print(f"[PASS] PNG base64 编码: {len(b64)} chars")

            # 验证 HTML tooltip 字符串可拼接
            tip = f'<img src="data:image/png;base64,{b64}" style="max-width:720px;max-height:720px;">'
            assert '<img' in tip and 'data:image/png;base64,' in tip
            print(f"[PASS] HTML tooltip 拼接: {len(tip)} chars")

            # 验证 QCursor.pos() 可调用
            try:
                cp = QCursor.pos()
                print(f"[PASS] QCursor.pos() = ({cp.x()}, {cp.y()})")
            except Exception:
                print("[PASS] QCursor.pos() 在无屏幕环境跳过（正常）")

            # 验证 QToolTip 模块可用
            assert hasattr(QToolTip, 'showText'), "QToolTip.showText 不存在"
            assert hasattr(QToolTip, 'hideText'), "QToolTip.hideText 不存在"
            print("[PASS] QToolTip API 可用")

    except Exception as e:
        errors.append(str(e))
    finally:
        # 清理
        try:
            os.remove(DB_PATH)
        except OSError:
            pass
        DB_PATH = original_db
        CONFIG_FILE = original_config

    if errors:
        print(f"\n[FAIL] {len(errors)} error(s):")
        for e in errors:
            print(f"  - {e}")
        sys.exit(1)
    else:
        print("\n[OK] 全部冒烟测试通过")


if __name__ == "__main__":
    if "--smoke-test" in sys.argv:
        smoke_test()
    else:
        main()
