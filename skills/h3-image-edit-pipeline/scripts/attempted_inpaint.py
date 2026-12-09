"""Inpaint-style H3 edit: only the masked area is repainted, the rest keeps the input.

Pipeline: LoadImage -> ImageScale -> RepeatImageBatch(5) -> VAEEncode -> SetLatentNoiseMask
          -> SamplerCustomAdvanced(guided by MiniMaxH3ReferenceToVideo) -> VAEDecode -> SaveImage
"""
import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
import uuid

SCRIPTS = Path(os.environ.get("H3_REMOTE_SCRIPTS", Path.home() / ".config" / "h3-image-edit" / "scripts"))
sys.path.insert(0, str(SCRIPTS))

import remote_edit as re  # noqa: E402
from workflow import MODEL, ENCODER, VAE, LORA, canvas, node  # noqa: E402

SKILL = SCRIPTS.parent
LENGTH = 5


def build_graph(image_name, mask_name, prompt, width, height, seed, prefix, grow=12):
    g = {
        "1": node("UNETLoader", unet_name=MODEL, weight_dtype="default"),
        "2": node("CLIPLoader", clip_name=ENCODER, type="minimax", device="default"),
        "3": node("VAELoader", vae_name=VAE),
        "4": node("LoraLoaderModelOnly", model=["1", 0], lora_name=LORA, strength_model=1.0),
        "5": node("MiniMaxH3SigmaShift", model=["4", 0], shift_video=12.0, shift_audio=3.0),
        "6": node("MiniMaxH3ReferenceToVideo", clip=["2", 0], vae=["3", 0], prompt=prompt,
                  width=width, height=height, length=LENGTH, ref_image_size="match"),
        "7": node("RandomNoise", noise_seed=seed),
        "8": node("KSamplerSelect", sampler_name="euler"),
        "9": node("BasicScheduler", model=["5", 0], scheduler="simple", steps=8, denoise=1.0),
        "10": node("BasicGuider", model=["5", 0], conditioning=["6", 0]),
        "11": node("SamplerCustomAdvanced", noise=["7", 0], guider=["10", 0], sampler=["8", 0],
                   sigmas=["9", 0], latent_image=["35", 0]),
        "12": node("VAEDecode", samples=["11", 0], vae=["3", 0]),
        "13": node("ImageFromBatch", image=["12", 0], batch_index=0, length=1),
        "14": node("SaveImage", images=["13", 0], filename_prefix=prefix),
        "20": node("LoadImage", image=image_name),
        "21": node("ImageScale", image=["20", 0], upscale_method="lanczos", width=width, height=height, crop="center"),
        "22": node("RepeatImageBatch", image=["21", 0], amount=LENGTH),
        "24": node("LoadImageMask", image=mask_name, channel="red"),
        "25": node("GrowMask", mask=["24", 0], expand=grow, tapered_corners=True),
        "33": node("VAEEncode", pixels=["22", 0], vae=["3", 0]),
        "35": node("SetLatentNoiseMask", samples=["33", 0], mask=["25", 0]),
    }
    g["6"]["inputs"]["ref_images.ref_image_1"] = ["20", 0]
    return g


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--mask", required=True)
    ap.add_argument("--prompt-file", required=True)
    ap.add_argument("--output-dir", default=r"D:\tools\video-maker\outputs\h3-nsfw-test\jobs")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--grow", type=int, default=12)
    ap.add_argument("--width", type=int)
    ap.add_argument("--height", type=int)
    ap.add_argument("--config", default=str(SKILL / "server.json"))
    a = ap.parse_args()

    config = json.loads(Path(a.config).read_text(encoding="utf-8"))
    image = Path(a.image).expanduser().resolve(strict=True)
    mask = Path(a.mask).expanduser().resolve(strict=True)
    prompt = Path(a.prompt_file).read_text(encoding="utf-8-sig").strip()
    if not prompt:
        raise SystemExit("empty prompt")

    from PIL import Image, ImageOps
    with Image.open(image) as im:
        im.verify()
    with Image.open(image) as im:
        oriented = ImageOps.exif_transpose(im)
        width, height = canvas(oriented.width, oriented.height, 2.0)
    if a.width and a.height:
        width, height = a.width, a.height

    job_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:8]
    directory = Path(a.output_dir).resolve() / job_id
    directory.mkdir(parents=True, exist_ok=False)

    remote = re.Remote(config)
    try:
        img_name = f"image-edit/{job_id}/1{image.suffix.lower()}"
        mask_name = f"image-edit/{job_id}/mask{mask.suffix.lower()}"
        inputs = []
        for local, name in ((image, img_name), (mask, mask_name)):
            digest = remote.put_verified(local, config["runtime"] + "/input/" + name)
            inputs.append({"local": str(local), "remote_input": name, "sha256": digest})

        graph = build_graph(img_name, mask_name, prompt, width, height, a.seed,
                            "image-edit/" + job_id + "/inpaint", a.grow)
        graph_path = directory / "api.json"
        re.save_json(graph_path, graph)
        remote_graph = config["runtime"] + "/image-edit/jobs/" + job_id + "/api.json"
        remote.put_verified(graph_path, remote_graph)
        job = {"id": job_id, "server": config, "remote_graph": remote_graph, "inputs": inputs,
               "width": width, "height": height, "state": "prepared", "mode": "inpaint",
               "grow": a.grow}
        re.save_json(directory / "job.json", job)

        args = [config["runtime"] + "/venv/bin/python", config["runtime"] + "/image-edit/server_validate.py",
                config["runtime"], job["remote_graph"]]
        import shlex
        print(remote.run(" ".join(map(shlex.quote, args))), end="")

        result = remote.api("/prompt", {"prompt": graph, "client_id": job_id,
                                        "extra_data": {"h3_image_edit_job": job_id}})
        if result.get("node_errors") or not result.get("prompt_id"):
            re.save_json(directory / "submission-error.json", result)
            raise SystemExit("rejected: see submission-error.json")
        job.update(state="submitted", prompt_id=result["prompt_id"])
        re.save_json(directory / "job.json", job)
        print("PROMPT_ID", job["prompt_id"])

        re.wait(remote, directory, 1800)
    finally:
        remote.close()
    print("JOB_DIRECTORY", directory)


if __name__ == "__main__":
    main()
