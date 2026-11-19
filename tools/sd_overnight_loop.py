# -*- coding: utf-8 -*-
"""SD-WebUI 通宵挂机生图循环（百合少女主题，每张 prompt 随机重组）。

复用 tools/sd_batch_gen.py 的项目内 sd-webui 请求模式：
  build_payload()  -> conf/config-sd.json 的 current_sd_group / fixed_prompt /
                      fixed_negative_prompt / webui_extra_payload
  负向模板          -> data/negative_prompts/common-negative.txt
  save_images()    -> data/<YYYYMMDD>/<子目录>/<prefix>_<时间戳ms>_<idx>.png

每次迭代从要素池各随机抽 1 项拼成全新 prompt（互动姿态 / 双人外形 / 服装 /
场景季节 / 光照天气 / 构图镜头 / 情绪细节），并追加 anima 系画质 tag；
比例加权随机。断连自动退避重试，WebUI 重启后自愈继续。

用法:
    python tools/sd_overnight_loop.py                        # 无限循环
    python tools/sd_overnight_loop.py --max-count 2          # 冒烟测试
    python tools/sd_overnight_loop.py --output-subdir mydir  # 自定义子目录
"""
import argparse
import json
import os
import random
import re
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sd_batch_gen import (  # noqa: E402
    BASE_DIR,
    DEFAULT_NEG_TEMPLATE_FILE,
    build_payload,
    load_config,
    log,
    save_images,
)

import requests  # noqa: E402

ARTIST_FILE = os.path.join(BASE_DIR, "prompts", "sd-batch", "overnight-artists.txt")
ARTIST_WEIGHT = 1.2

QUALITY_TAIL = "best quality, amazing quality, very aesthetic, absurdres, beautiful detailed eyes, detailed background"

INTERACTIONS = [
    "two girls standing face to face holding both hands, foreheads touching, loving gaze",
    "one girl hugging the other from behind, chins resting, giggling",
    "cheek to cheek, gentle smiles, eyes closed",
    "sharing one umbrella in the rain, shoulders touching",
    "sitting back to back reading one book together",
    "one girl sleeping on the other's lap, soft stroking of hair",
    "sharing earphones on a train bench, heads leaning together",
    "princess carry, surprised laugh, petals swirling",
    "slow dance in an empty classroom after school, hands clasped",
    "sharing a long scarf, breath visible in cold air",
    "one girl giving a headpat, the other puffing her cheeks",
    "whispering a secret behind one hand, both blushing",
    "leaning on the shoulder, watching the sunset in silence",
    "sharing one oversized jacket, sleeves too long",
    "pillow fight on a bed, feathers in the air, laughing",
    "sharing a single ice cream with two spoons",
    "watering flowers together in a garden, gloves and aprons",
    "pinky promise under a starry sky",
    "one girl combing the other's long hair by a window",
    "riding a tandem bicycle down a country road",
    "hiding from sudden rain under a shrine eave, knees together",
    "sharing a bench with ice cream cones in a summer park",
    "spinning together in a flower field, skirts flaring",
    "forehead bump after winning a match, high fives turned clasp",
    "one girl fixing the other's ribbon, standing very close",
    "sharing a kotatsu with mandarins, snow outside the window",
    "arms linked walking down a shopping street, window shopping",
    "on hands and knees facing each other over a kotatsu, nose to nose, giggling",
]

GIRL_LOOKS = [
    "silver long straight hair with blue eyes", "black twin-tails with ribbon, amber eyes",
    "pink short bob with green eyes", "blonde wavy long hair with honey eyes",
    "blue side-tail hair with violet eyes", "purple hime cut with lavender eyes",
    "brown ponytail with brown eyes", "red hair in twin buns with teal eyes",
    "green long hair with golden eyes", "white hair with braids and grey eyes",
    "orange shoulder-length hair with green eyes", "ash-brown messy bob with red eyes",
    "long wavy lavender hair with pink eyes", "dark blue bob with cyan eyes",
    "chestnut half-up hair with dark green eyes", "platinum short hair with gold eyes",
]

OUTFITS = [
    "school uniforms with loose ties", "sailor uniforms with pleated skirts",
    "matching white summer dresses", "frilled gothic lolita dresses",
    "knitted sweaters and long skirts", "yukatas with floral patterns",
    "formal kimonos with obi sashes", "winter coats and mufflers",
    "idol stage costumes with ribbons", "miko shrine outfits",
    "twin maid dresses with aprons", "oversized hoodies and shorts",
    "tennis outfits with visors", "elegant evening gowns",
    "raincoats and rain boots", "pajamas with fluffy slippers",
    "cheongsam dresses with embroidery", "cafe waitress uniforms",
]

LOCATIONS = [
    "cherry blossom park with falling petals in spring",
    "beach shoreline at low tide", "school rooftop at dusk",
    "snowy old street with paper lanterns", "lavender field in full bloom",
    "autumn park with maple leaves swirling", "cozy library between tall shelves",
    "cafe by a large window with rain outside", "empty train car in the evening",
    "shrine courtyard on new year's morning", "fireworks festival at night",
    "small flower shop full of bouquets", "bamboo forest path with dappled light",
    "seaside cliff with wind-blown grass", "sunflower field under blue sky",
    "christmas market with warm string lights", "campfire at a lakeside campsite",
    "greenhouse full of tropical plants", "old stone bridge over a stream",
    "tatami room with a round window", "night street after rain with neon reflections",
    "observatory dome under a projected galaxy", "wheat field at golden hour",
    "flower garden greenhouse, glass roof", "hilltop with one big tree and clouds",
]

LIGHTING = [
    "golden hour backlight, rim light on hair", "soft morning sunlight through curtains",
    "moonlight with blue tones", "warm lantern glow", "dappled sunlight through leaves",
    "overcast soft diffused light", "candlelight, warm intimate tones",
    "aurora glowing in the night sky", "fireworks light flickering on faces",
    "neon city lights, colorful reflections", "twilight purple sky",
    "bright noon sunlight, crisp shadows", "fireplace glow, cozy warm light",
]

COMPOSITIONS = [
    "medium shot", "wide shot, full body", "close-up of two faces",
    "seen from above", "seen from behind, looking back", "low angle shot",
    "silhouette against bright background", "over-the-shoulder framing",
    "symmetrical composition, centered", "dutch angle, dynamic",
]

MOODS = [
    "gentle smiles", "shy blush, sideways glances", "laughing together heartily",
    "peaceful, quiet atmosphere", "sparkling eyes, excited",
    "melancholic but tender", "playful and mischievous", "deeply in love, dreamy",
]

EXTRAS = [
    "wind blowing hair", "petals drifting in the air", "light bokeh background",
    "floating light particles", "soft depth of field", "sparkles in the air",
    "leaves swirling", "sweat drop and blush stickers avoided, natural expressions",
]

SIZES = [
    (1216, 832, 3), (832, 1216, 3), (1024, 1024, 2), (1824, 1024, 1), (1024, 1824, 1),
]


def load_artists() -> list[str]:
    if not os.path.isfile(ARTIST_FILE):
        return []
    with open(ARTIST_FILE, "r", encoding="utf-8") as f:
        return [line.strip() for line in f
                if line.strip() and not line.strip().startswith("#")]


def build_prompt(rng: random.Random, artists: list[str]) -> str:
    parts = [
        "2girls, yuri",
    ]
    if artists:
        parts.append(f"({rng.choice(artists)}:{ARTIST_WEIGHT})")
    parts += [
        rng.choice(INTERACTIONS),
        f"one girl with {rng.choice(GIRL_LOOKS)}",
        f"the other girl with {rng.choice(GIRL_LOOKS)}",
        f"wearing {rng.choice(OUTFITS)}",
        rng.choice(LOCATIONS),
        rng.choice(LIGHTING),
        rng.choice(COMPOSITIONS),
        rng.choice(MOODS),
        rng.choice(EXTRAS),
        QUALITY_TAIL,
    ]
    return ", ".join(parts)


def pick_size(rng: random.Random) -> tuple[int, int]:
    total = sum(w for _, _, w in SIZES)
    roll = rng.uniform(0, total)
    upto = 0
    for w, h, weight in SIZES:
        upto += weight
        if roll <= upto:
            return w, h
    return 1216, 832


def health_ok(sd_url: str) -> bool:
    try:
        resp = requests.get(f"{sd_url}/internal/ping", timeout=10)
        return resp.status_code == 200
    except Exception:  # noqa: BLE001
        return False


def main() -> int:
    parser = argparse.ArgumentParser(description="SD-WebUI 通宵挂机生图循环（百合少女）")
    parser.add_argument("--output-subdir", default="sd-overnight-yuri")
    parser.add_argument("--prefix", default="yuri")
    parser.add_argument("--sd-group", default="", help="覆盖 current_sd_group")
    parser.add_argument("--interval", type=float, default=2.0, help="两次请求之间的间隔秒")
    parser.add_argument("--max-count", type=int, default=0, help="0 = 无限循环")
    parser.add_argument("--timeout", type=int, default=600)
    parser.add_argument("--seed", type=int, default=None, help="要素池随机种子（默认真随机）")
    args = parser.parse_args()

    rng = random.Random(args.seed)
    config = load_config()
    sd_url = str(config.get("sd_url", "http://127.0.0.1:7860")).rstrip("/")
    group = args.sd_group or config.get("current_sd_group", "Default")
    model = config.get("sd_config_groups", {}).get(group, {}).get("sd_model", "")
    log(f"=== SD-WebUI 通宵挂机: {sd_url} | 配置组: {group} | 模型: {model}")
    log(f"=== 输出: data/<今天>/{args.output_subdir}/ | 无限循环={args.max_count == 0}")

    if os.path.isfile(DEFAULT_NEG_TEMPLATE_FILE):
        with open(DEFAULT_NEG_TEMPLATE_FILE, "r", encoding="utf-8") as f:
            neg_text = f.read().strip()
    else:
        neg_text = ""
        log(f"警告：负向模板不存在: {DEFAULT_NEG_TEMPLATE_FILE}")

    manifest_dir = os.path.join(BASE_DIR, "data", time.strftime("%Y%m%d"), args.output_subdir)
    os.makedirs(manifest_dir, exist_ok=True)
    manifest_path = os.path.join(manifest_dir, "manifest.jsonl")

    count = 0
    consecutive_failures = 0
    while args.max_count <= 0 or count < args.max_count:
        if not health_ok(sd_url):
            consecutive_failures += 1
            wait = min(60 * consecutive_failures, 600)
            log(f"[{time.strftime('%H:%M:%S')}] WebUI 不在线，{wait}s 后重试（连续第 {consecutive_failures} 次）")
            time.sleep(wait)
            continue

        artists = load_artists()
        prompt = build_prompt(rng, artists)
        width, height = pick_size(rng)
        payload = build_payload(config, prompt, neg_text, width, height, group_name=group)
        payload["seed"] = -1
        payload["batch_size"] = 1

        artist_note = ""
        if artists:
            m = re.match(r"\((.+):\d", prompt.split(", ", 2)[2])
            artist_note = f" | 画师: {m.group(1)}" if m else ""
        label = prompt[:90].replace("\n", " ")
        log(f"[{time.strftime('%H:%M:%S')}] #{count + 1} {width}x{height}{artist_note} | {label}...")
        start = time.time()
        try:
            resp = requests.post(f"{sd_url}/sdapi/v1/txt2img", json=payload, timeout=args.timeout)
            resp.raise_for_status()
            images_b64 = resp.json().get("images", [])
            if not images_b64:
                raise RuntimeError("返回 images 为空")
            saved = save_images(images_b64, prefix=args.prefix, output_subdir=args.output_subdir,
                                start_idx=count)
            elapsed = time.time() - start
            count += 1
            consecutive_failures = 0
            record = {
                "index": count,
                "time": time.strftime("%Y-%m-%d %H:%M:%S"),
                "elapsed_sec": round(elapsed, 1),
                "size": f"{width}x{height}",
                "group": group,
                "model": model,
                "prompt": prompt,
                "negative_prompt": payload.get("negative_prompt", ""),
                "files": saved,
            }
            with open(manifest_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
            for path in saved:
                log(f"    已保存 ({elapsed:.1f}s): {path}")
            time.sleep(args.interval)
        except Exception as exc:  # noqa: BLE001
            consecutive_failures += 1
            wait = min(30 * consecutive_failures, 600)
            log(f"    [错误] {exc} -> {wait}s 后继续（连续失败 {consecutive_failures} 次）")
            time.sleep(wait)

    log(f"=== 结束，共 {count} 张 ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
