"""单图与整组投稿共用的状态回写规则。"""

import re
from datetime import datetime, timezone


PLATFORMS = ("pixiv", "chichipui")
STATUSES = ("pending", "uploading", "uploaded", "error")


def status_update(data):
    """校验后返回按 UUID 执行的 SQL 和公共参数，整组复用同一时间。"""
    if not isinstance(data, dict) or "status" not in data:
        raise ValueError("missing status")
    platform = data.get("platform", "pixiv")
    if platform not in PLATFORMS:
        raise ValueError("invalid platform, use pixiv or chichipui")
    status = data["status"]
    if status not in STATUSES:
        raise ValueError("invalid status")

    fields = f"{platform}_status = ?, updated_at = ?"
    args = [status, datetime.now().strftime("%Y-%m-%d %H:%M:%S")]
    if "published_at" in data:
        if status != "uploaded" or "platform" not in data:
            raise ValueError("published_at requires explicit platform and status uploaded")
        raw = data["published_at"]
        try:
            if not isinstance(raw, str) or not re.fullmatch(
                r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}"
                r"(?:\.[0-9]{3})?(?:Z|[+-](?:[01][0-9]|2[0-3]):[0-5][0-9])", raw
            ):
                raise ValueError
            stamp = datetime.fromisoformat(raw.replace("Z", "+00:00")).astimezone(timezone.utc)
        except (ValueError, OverflowError):
            raise ValueError("invalid published_at, use new Date().toISOString()") from None
        fields += f", {platform}_published_at = ?"
        args.append(stamp.isoformat(timespec="milliseconds").replace("+00:00", "Z"))
    return f"UPDATE publish_queue SET {fields} WHERE uuid = ?", args
