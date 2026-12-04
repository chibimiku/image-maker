"""H3-Image editing tests: one reference in, one edit out (same weights as the style experiments)."""
import json
import sys
import time
from pathlib import Path

import generate as api

ROOT = Path(__file__).resolve().parent
api.URL = "http://127.0.0.1:8191"
api.ROOT = ROOT / "style-routing-runtime"

CHAR = "h3edit-character.png"
DRESS = "h3edit-dress.png"
SEED = 48126541
W, H = 1664, 2496

KEEP = ("Keep the same character: identical face, eye colour, hair colour and hairstyle, body type and skin tone. "
        "Keep the anime illustration rendering of <Picture 1>: same line weight, cel shading and palette. "
        "No text, no watermark, no extra limbs. ")

TASKS = {
    "e01-expression": KEEP + "Change only her facial expression to a startled, wide-eyed look with slightly parted lips. "
                            "Keep her pose, framing, camera angle and background unchanged.",
    "e02-running": KEEP + "Change her from standing to running: a full running stride with one leg forward and one back, arms "
                          "swinging, hair and skirt trailing with the motion. She stays in the same outdoor setting.",
    "e03-profile": KEEP + "Change the camera to a full side profile view of her: pure left-facing profile, nose and chin "
                          "silhouette clearly separated from the background, same pose and outfit.",
    "e04-kneel-sword": KEEP + "Change her pose: she kneels on one knee, both hands resting on the pommel of a long sword whose "
                              "tip is planted in the ground in front of her, head slightly lowered.",
    "e05-climb-pillar": KEEP + "Add a tall weathered stone pillar beside her and change her into climbing it: both hands gripping "
                               "the pillar, one foot braced against its surface, body stretched upward.",
    "e06-walk-door": KEEP + "Change the scene so she walks away from the camera toward a distant door standing in the landscape; "
                            "show her from behind at a distance, the door small in the background.",
    "e07-golem-attack": KEEP + "An ice golem attacks her: a hulking figure of translucent blue ice and frost lunges at her from the "
                               "right, shards flying; she turns to face it, guard up, still standing.",
    "e08-knocked-down": KEEP + "The ice golem has knocked her down: she lies on the ground on her side, one arm raised to shield "
                               "herself, the ice golem looming over her, frost and shards around them.",
    "e09-dress-swap": KEEP + "Replace only her outfit with the dress from <Picture 2>: same cut, layers, trims and decoration as "
                             "that dress, fitted to her body. <Picture 2> provides the dress design only - do not draw the person "
                             "or the background from <Picture 2>, and keep the anime style of <Picture 1>.",
}


TASKS.update({
    "e03b-profile-strict": KEEP + "Change the camera to a pure left profile: only one eye is visible, the far eye and far cheek are hidden, "
                                  "the nose, lips and chin form a clear silhouette against the background, the ear is centred on the head.",
    "e06b-walk-away": KEEP + "Wide establishing shot: she is a small figure in the lower third of the frame, seen from behind, walking away "
                             "from the camera toward a distant door that stands in the upper middle of the frame; a long empty stretch of "
                             "landscape lies between her and the door, and she occupies less than a fifth of the frame height.",
})

def node(class_type, **inputs):
    return {"class_type": class_type, "inputs": inputs}


def graph_for(case):
    prompt = TASKS[case]
    g = {
        "1": node("UNETLoader", unet_name="minimax_h3_image_pruned_w4a8.safetensors", weight_dtype="default"),
        "2": node("CLIPLoader", clip_name="qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors", type="minimax", device="default"),
        "3": node("VAELoader", vae_name="minimax_h3_image_vae_fp16.safetensors"),
        "4": node("MiniMaxH3ImageConditioning", clip=["2", 0], prompt=prompt, width=W, height=H,
                  vae=["3", 0], **{"images.image_1": ["9", 0]}),
        "5": node("ConditioningZeroOut", conditioning=["4", 0]),
        "6": node("KSampler", model=["1", 0], seed=SEED, steps=6, cfg=1.0, sampler_name="euler",
                  scheduler="simple", positive=["4", 0], negative=["5", 0], latent_image=["4", 1], denoise=1.0),
        "7": node("VAEDecode", samples=["6", 0], vae=["3", 0]),
        "8": node("SaveImage", images=["7", 0], filename_prefix="h3edit-" + case.replace("-", "_")),
        "9": node("LoadImage", image=CHAR),
    }
    if case == "e09-dress-swap":
        g["10"] = node("LoadImage", image=DRESS)
        g["4"]["inputs"]["images.image_2"] = ["10", 0]
    return g


def main():
    api.wait_for_server()
    cases = sys.argv[1:] or list(TASKS)
    for case in cases:
        target = api.ROOT / ("h3edit-" + case.replace("-", "_") + ".result.json")
        if target.exists():
            print(target.read_text(), flush=True)
            continue
        try:
            result = api.generate("h3edit-" + case.replace("-", "_"), graph_for(case))
        except Exception as error:
            (api.ROOT / (case + ".error.txt")).write_text(str(error) + "\n")
            print(case, repr(error), flush=True)
        else:
            target.write_text(json.dumps(result, indent=2) + "\n")
            print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
