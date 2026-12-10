"""H3 image-to-video with extra LoRA: build the graph, submit, poll, download the mp4.

Unlike remote_edit.py (which samples 5 frames and keeps the first as a still), this
runs a real clip: length is snapped to the model's 17k+5 grid (5, 22, 39, ... 124 = ~5 s,
209 = ~8.7 s at 24 fps).

Usage:
  python run_i2v.py --image a.png --prompt-file p.txt --lora dialectical-love-i2v-mh3.safetensors \
      --seconds 5 --width 832 --height 544 --seed 42 --tag test1
"""
import argparse
import json
import shlex
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
import uuid

SCRIPTS = Path(r"C:\Users\ashsu\Documents\ChatGPT\video-maker\skills\h3-remote-image-edit\scripts")
sys.path.insert(0, str(SCRIPTS))

import remote_edit as re  # noqa: E402
from workflow import MODEL, ENCODER, VAE, node  # noqa: E402

SKILL = SCRIPTS.parent
TURBO = "minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors"
AUDIO_VAE = "minimax_h3_audio_vae_fp32.safetensors"
GRID = 17


def snap_frames(seconds, fps=24):
    want = max(5, round(seconds * fps))
    k = round((want - 5) / GRID)
    return 5 + GRID * k


def build_graph(image_name, prompt, width, height, length, seed, lora, strength, prefix,
                steps=8, sampler="euler", with_audio=False):
    g = {
        "1": node("UNETLoader", unet_name=MODEL, weight_dtype="default"),
        "2": node("CLIPLoader", clip_name=ENCODER, type="minimax", device="default"),
        "3": node("VAELoader", vae_name=VAE),
        "4": node("LoraLoaderModelOnly", model=["1", 0], lora_name=TURBO, strength_model=1.0),
        "5": node("LoraLoaderModelOnly", model=["4", 0], lora_name=lora, strength_model=strength),
        "6": node("MiniMaxH3SigmaShift", model=["5", 0], shift_video=12.0, shift_audio=3.0),
        "7": node("MiniMaxH3ImageToVideo", clip=["2", 0], vae=["3", 0], prompt=prompt,
                  width=width, height=height, length=length, first_frame=["21", 0]),
        "8": node("RandomNoise", noise_seed=seed),
        "9": node("KSamplerSelect", sampler_name=sampler),
        "10": node("BasicScheduler", model=["6", 0], scheduler="simple", steps=steps, denoise=1.0),
        "11": node("BasicGuider", model=["6", 0], conditioning=["7", 0]),
        "12": node("SamplerCustomAdvanced", noise=["8", 0], guider=["11", 0], sampler=["9", 0],
                   sigmas=["10", 0], latent_image=["7", 1]),
        "13": node("VAEDecode", samples=["12", 0], vae=["3", 0]),
        "14": node("CreateVideo", images=["13", 0], fps=24),
        "15": node("SaveVideo", video=["14", 0], filename_prefix=prefix, format="auto"),
        "20": node("LoadImage", image=image_name),
        "21": node("ImageScale", image=["20", 0], upscale_method="lanczos",
                   width=width, height=height, crop="center"),
    }
    if with_audio:
        g["24"] = node("VAELoader", vae_name=AUDIO_VAE)
        g["23"] = node("VAEDecodeAudio", samples=["12", 0], vae=["24", 0])
        g["14"]["inputs"]["audio"] = ["23", 0]
    return g


def find_media(history, node_id="15"):
    out = {}
    for key in ("videos", "gifs", "images"):
        items = history.get("outputs", {}).get(node_id, {}).get(key) or []
        if items:
            out[key] = items
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--prompt-file", required=True)
    ap.add_argument("--lora", required=True)
    ap.add_argument("--strength", type=float, default=1.0)
    ap.add_argument("--seconds", type=float, default=5.0)
    ap.add_argument("--width", type=int, default=832)
    ap.add_argument("--height", type=int, default=544)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--steps", type=int, default=8)
    ap.add_argument("--sampler", default="euler")
    ap.add_argument("--audio", action="store_true")
    ap.add_argument("--tag", default="i2v")
    ap.add_argument("--output-dir", default=r"D:\tools\video-maker\outputs\h3-video")
    ap.add_argument("--config", default=str(SKILL / "server.json"))
    a = ap.parse_args()

    config = json.loads(Path(a.config).read_text(encoding="utf-8"))
    image = Path(a.image).expanduser().resolve(strict=True)
    prompt = Path(a.prompt_file).read_text(encoding="utf-8-sig").strip()
    length = snap_frames(a.seconds)

    job_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:8]
    directory = Path(a.output_dir).resolve() / f"{a.tag}-{job_id}"
    directory.mkdir(parents=True, exist_ok=False)

    remote = re.Remote(config)
    try:
        name = f"image-edit/{job_id}/1{image.suffix.lower()}"
        digest = remote.put_verified(image, config["runtime"] + "/input/" + name)
        prefix = f"video/{a.tag}/{job_id}"
        graph = build_graph(name, prompt, a.width, a.height, length, a.seed, a.lora,
                            a.strength, prefix, a.steps, a.sampler, a.audio)
        graph_path = directory / "api.json"
        re.save_json(graph_path, graph)
        remote_graph = config["runtime"] + "/image-edit/jobs/" + job_id + "/api.json"
        remote.put_verified(graph_path, remote_graph)
        print(f"frames={length} ({length/24:.2f}s) res={a.width}x{a.height} steps={a.steps} "
              f"lora={a.lora}@{a.strength} audio={a.audio}")
        print("validate:", validate(remote, config, remote_graph), end="")

        job = {"id": job_id, "server": config, "graph": str(graph_path), "inputs": [{"local": str(image),
               "remote_input": name, "sha256": digest}], "width": a.width, "height": a.height,
               "length": length, "lora": a.lora, "tag": a.tag, "state": "submitting"}
        re.save_json(directory / "job.json", job)

        t0 = time.time()
        result = remote.api("/prompt", {"prompt": graph, "client_id": job_id,
                                        "extra_data": {"h3_i2v_job": job_id}})
        if result.get("node_errors") or not result.get("prompt_id"):
            re.save_json(directory / "submission-error.json", result)
            raise SystemExit("rejected: see submission-error.json")
        pid = result["prompt_id"]
        job.update(state="submitted", prompt_id=pid)
        re.save_json(directory / "job.json", job)
        print("PROMPT_ID", pid, flush=True)

        while time.time() - t0 < 3600:
            hist = remote.api("/history/" + pid).get(pid)
            if hist:
                re.save_json(directory / "history.json", hist)
                if hist["status"]["status_str"] != "success":
                    job["state"] = "failed"
                    re.save_json(directory / "job.json", job)
                    raise SystemExit("inference failed: read history.json")
                media = find_media(hist)
                print("outputs:", json.dumps(media, ensure_ascii=False)[:800])
                fetched = []
                with remote.client.open_sftp() as sftp:
                    for key, items in media.items():
                        for idx, item in enumerate(items, 1):
                            sub = item.get("subfolder", "")
                            src = f"{config['output']}/{sub}/{item['filename']}" if sub else \
                                  f"{config['output']}/{item['filename']}"
                            dst = directory / f"{a.tag}-{key}-{idx:02d}{Path(item['filename']).suffix}"
                            sftp.get(src, str(dst))
                            fetched.append({"local": str(dst), "remote": src,
                                            "bytes": dst.stat().st_size})
                size = None
                for f in fetched:
                    size = f["bytes"]
                job.update(state="downloaded", elapsed=round(time.time() - t0, 1), files=fetched)
                re.save_json(directory / "job.json", job)
                print(f"done in {time.time()-t0:.0f}s, {size} bytes")
                print("JOB_DIRECTORY", directory)
                return
            time.sleep(10)
        raise SystemExit("timeout waiting for the clip")
    finally:
        remote.close()


def validate(remote, config, graph_path):
    import shlex as _sh
    runtime = config["runtime"]
    args = [runtime + "/venv/bin/python", runtime + "/image-edit/server_validate.py",
            runtime, str(graph_path)]
    return remote.run(" ".join(map(_sh.quote, args)))


if __name__ == "__main__":
    main()
