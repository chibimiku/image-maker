"""Style-similarity evaluation modelled on how LoRA style models are judged.

The community metrics this follows:
  * CLIP-I / CLIP style similarity - cosine of CLIP image embeddings (DreamBooth CLIP-I;
    the S_style term used in NP-LoRA style/subject fusion)
  * style nearest-neighbour rank - the CSD idea ("Measuring Style Similarity in Diffusion
    Models", contrastive style descriptor over a CLIP-L/14 backbone): the candidate is
    projected into the same space as a bank of other artists' work and we ask whether it
    lands closer to the target artist than to the others (rank + margin)
  * Gram-matrix style distance - the classic neural-style-transfer statistic, also the
    style term inside ArtFID (Gram matrices over deep features, here a cached ResNet50)
  * palette distance - Lab histogram chi-square, keeps the "did the picture get tinted"
    question separate from the structure question
  * fidelity - LPIPS and SSIM against the content reference, so style gain can be traded
    against identity/composition loss instead of being read alone

Outputs: lora-style-score.json, lora-styleboard.md, lora-style-pareto.png
"""
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

ROOT = Path(__file__).resolve().parent
TINKLE = Path(r"D:\code\image-maker\data\style-ref\tinkle-fullbody-candidate.png")
STYLE_REF_DIR = Path(r"D:\code\image-maker\data\style-ref")
SOURCE = ROOT / "tinkle-viewer-facing-source.png"

SKIP_TOKENS = ("head-mask", "sheet-", "grid-", "comparison", "detail", "panel", "mask-preview")
NOT_ARTIST = ("dall-e", "iris-test", "cute-lingerie", "water-ink", "tinkle")   # excluded from the artist bank
TINKLE_BANK = ("tinkle-fullbody-candidate.png", "tinkle-test.png")


# ------------------------------------------------------------------ image helpers
def load_rgb(path, size=None):
    with Image.open(path) as im:
        im = im.convert("RGB")
        if size:
            im = im.resize(size, Image.LANCZOS)
        return np.asarray(im, dtype=np.float32) / 255.0


def lab_hist(arr, bins=(12, 8, 8)):
    r, g, b = arr[..., 0], arr[..., 1], arr[..., 2]
    x = (r * 0.4124 + g * 0.3576 + b * 0.1805) / 0.9505
    y = r * 0.2126 + g * 0.7152 + b * 0.0722
    z = (r * 0.0193 + g * 0.1192 + b * 0.9505) / 1.0888
    xyz = np.stack([x, y, z], -1)
    d = 6 / 29
    f = np.where(xyz > d ** 3, np.cbrt(xyz), xyz / (3 * d * d) + 4 / 29)
    L = 116 * f[..., 1] - 16
    a = 500 * (f[..., 0] - f[..., 1])
    bb = 200 * (f[..., 1] - f[..., 2])
    hist, _ = np.histogramdd(
        np.stack([L.ravel(), a.ravel(), bb.ravel()], -1),
        bins=bins, range=[(0, 100), (-60, 60), (-60, 60)])
    hist = hist / max(hist.sum(), 1)
    return hist


def chi2(p, q):
    m = (p + q) / 2
    mask = m > 0
    return float(((p[mask] - q[mask]) ** 2 / m[mask]).sum())


def ssim(a, b):
    from scipy.ndimage import uniform_filter
    g1 = a @ np.array([.299, .587, .114], dtype=np.float32)
    g2 = b @ np.array([.299, .587, .114], dtype=np.float32)
    mu1, mu2 = uniform_filter(g1, 11), uniform_filter(g2, 11)
    s11 = uniform_filter(g1 * g1, 11) - mu1 * mu1
    s22 = uniform_filter(g2 * g2, 11) - mu2 * mu2
    s12 = uniform_filter(g1 * g2, 11) - mu1 * mu2
    c1, c2 = .01 ** 2, .03 ** 2
    m = ((2 * mu1 * mu2 + c1) * (2 * s12 + c2)) / ((mu1 ** 2 + mu2 ** 2 + c1) * (s11 + s22 + c2))
    return float(m.mean())


# ------------------------------------------------------------------ models
class Models:
    def __init__(self):
        import clip
        import lpips
        from torchvision import models as tvm
        from torchvision import transforms as tvt
        self.clip_model, self.clip_pre = clip.load("ViT-L/14", device="cpu")
        self.lpips = lpips.LPIPS(net="alex", verbose=False).eval()
        self.resnet = tvm.resnet50(weights=tvm.ResNet50_Weights.IMAGENET1K_V1).eval()
        self.feats = {}
        for name, module in self.resnet.named_modules():
            if name in ("layer2", "layer3", "layer4"):
                module.register_forward_hook(self._hook(name))
        self.norm = tvt.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        self.dino = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14", trust_repo=True).eval()
        self.dino_norm = tvt.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])

    def _hook(self, name):
        def fn(_m, _i, out):
            self.feats[name] = out.detach()
        return fn

    def clip_embed(self, arr):
        with torch.no_grad():
            im = Image.fromarray((np.clip(arr, 0, 1) * 255).astype(np.uint8))
            t = self.clip_pre(im).unsqueeze(0)
            e = self.clip_model.encode_image(t)
            return F.normalize(e, dim=-1).squeeze(0).numpy()

    def dino_embed(self, arr):
        im = Image.fromarray((np.clip(arr, 0, 1) * 255).astype(np.uint8)).resize((224, 224), Image.LANCZOS)
        t = torch.from_numpy(np.asarray(im, dtype=np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0)
        t = self.dino_norm(t)
        with torch.no_grad():
            e = self.dino(t)
        return F.normalize(e, dim=-1).squeeze(0).numpy()

    def gram(self, arr):
        """multi-layer Gram signature of a 224px version of the picture"""
        im = Image.fromarray((np.clip(arr, 0, 1) * 255).astype(np.uint8)).resize((224, 224), Image.LANCZOS)
        t = torch.from_numpy(np.asarray(im, dtype=np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0)
        t = self.norm(t)
        with torch.no_grad():
            self.feats.clear()
            self.resnet(t)
            sig = {}
            for k, f in self.feats.items():
                c, h, w = f.shape[1], f.shape[2], f.shape[3]
                flat = f.reshape(c, h * w)
                g = flat @ flat.t() / (h * w)
                sig[k] = (g / (g.norm() + 1e-8)).numpy()
        return sig

    def lpips_dist(self, a, b):
        def t(x):
            return torch.from_numpy(np.ascontiguousarray(x)).permute(2, 0, 1).unsqueeze(0) * 2 - 1
        with torch.no_grad():
            ta = F.interpolate(t(a), size=(384, 256), mode="bilinear", align_corners=False)
            tb = F.interpolate(t(b), size=(384, 256), mode="bilinear", align_corners=False)
            return float(self.lpips(ta, tb).item())


def gram_distance(sig_a, sig_b):
    return float(np.mean([np.linalg.norm(sig_a[k] - sig_b[k]) for k in sig_a]))


# ------------------------------------------------------------------ candidate list
def candidates():
    out = [("Source", SOURCE)]
    seen = set()
    for path in sorted(ROOT.glob("*.png")):
        name = path.name
        if any(t in name for t in SKIP_TOKENS):
            continue
        if not name.startswith(("style-routing-", "tinkle-viewer-")):
            continue
        label = name.replace("style-routing-", "").replace("_00001_", "").replace(".png", "")
        label = label.replace("-composite", " [comp]")
        if label in ("h34-crop-panel",):
            continue
        if label in seen:
            continue
        seen.add(label)
        out.append((label, path))
    return out


def artist_bank():
    bank = []
    for path in sorted(STYLE_REF_DIR.glob("*")):
        if path.suffix.lower() not in (".png", ".jpg", ".jpeg"):
            continue
        name = path.name
        if any(t in name.lower() for t in NOT_ARTIST):
            continue
        bank.append((path.stem, path))
    return bank


def main():
    models = Models()
    base_hw = (1664, 2496)
    base = load_rgb(SOURCE)
    tink = load_rgb(TINKLE)

    # anchors
    tink_clip = models.clip_embed(tink)
    base_clip = models.clip_embed(base)
    tink_gram = models.gram(tink)
    base_gram = models.gram(base)
    tink_lab = lab_hist(tink)
    base_lab = lab_hist(base)
    HEAD = (420, 0, 1560, 1500)
    base_head_clip = models.clip_embed(load_rgb(SOURCE)[HEAD[1]:HEAD[3], HEAD[0]:HEAD[2]])
    tink_head = load_rgb(TINKLE)
    th = int(tink_head.shape[0] * 0.60)
    tink_head_clip = models.clip_embed(tink_head[:th])
    base_dino = models.dino_embed(base)
    tink_dino = models.dino_embed(tink)
    base_head_dino = models.dino_embed(load_rgb(SOURCE)[HEAD[1]:HEAD[3], HEAD[0]:HEAD[2]])
    tink_head_dino = models.dino_embed(tink_head[:th])

    # artist bank embeddings
    bank = []
    for name, path in artist_bank():
        try:
            arr = load_rgb(path)
        except Exception:
            continue
        bank.append((name, models.clip_embed(arr)))
    print("artist bank:", len(bank), [n for n, _ in bank[:6]], "...")
    bank_sims_tinkle = {n: float(e @ tink_clip) for n, e in bank}
    best_other = max(bank_sims_tinkle.values())

    rows = {}
    for label, path in candidates():
        arr = load_rgb(path, base_hw)
        emb = models.clip_embed(arr)
        sig = models.gram(arr)
        hist = lab_hist(arr)
        hh = (420, 0, 1560, 1500)
        crop = arr[hh[1]:hh[3], hh[0]:hh[2]]
        head_clip = models.clip_embed(crop)
        head_dino = models.dino_embed(crop)
        d_dino = models.dino_embed(arr)
        dd = d_dino - base_dino
        rd = tink_dino - base_dino
        dino_dcos = float(dd @ rd / (np.linalg.norm(dd) * np.linalg.norm(rd) + 1e-8))
        delta = emb - base_clip
        ref_delta = tink_clip - base_clip
        cos_delta = float(delta @ ref_delta / (np.linalg.norm(delta) * np.linalg.norm(ref_delta) + 1e-8))
        d_t = gram_distance(sig, tink_gram)
        d_b = gram_distance(sig, base_gram)
        sims = {n: float(emb @ e) for n, e in bank}
        tinkle_sim = float(emb @ tink_clip)
        tinkle_rank = 1 + sum(1 for v in sims.values() if v > tinkle_sim)
        raw_native = load_rgb(path)
        rows[label] = {
            "file": path.name,
            "clip_l_style_sim_tinkle": round(float(emb @ tink_clip), 4),
            "clip_l_sim_base": round(float(emb @ base_clip), 4),
            "clip_l_tinkle_rank_in_bank": tinkle_rank,
            "clip_l_bank_size": len(bank),
            "clip_l_margin_over_best_other": round(tinkle_sim - max(sims.values()), 4),
            "gram_dist_tinkle": round(d_t, 4),
            "gram_dist_base": round(d_b, 4),
            "gram_toward_tinkle": round((gram_distance(base_gram, tink_gram) - d_t)
                                        / gram_distance(base_gram, tink_gram), 4),
            "clip_style_delta_cos": round(cos_delta, 4),
            "clip_head_sim_tinkle": round(float(head_clip @ tink_head_clip), 4),
            "dinov2_style_delta_cos": round(dino_dcos, 4),
            "dinov2_head_sim_tinkle": round(float(head_dino @ tink_head_dino), 4),
            "lab_chi2_tinkle": round(chi2(hist, tink_lab), 4),
            "lab_chi2_base": round(chi2(hist, base_lab), 4),
            "lab_toward_tinkle": round((chi2(base_lab, tink_lab) - chi2(hist, tink_lab))
                                       / max(chi2(base_lab, tink_lab), 1e-8), 4),
            "lpips_base": round(models.lpips_dist(arr, base), 4) if label != "Source" else 0.0,
            "ssim_base": round(ssim(arr, base), 4),
            "native_size": list(raw_native.shape[:2]),
        }
        r = rows[label]
        print(f"{label:28s} dCos={r['clip_style_delta_cos']:+.4f} head={r['clip_head_sim_tinkle']:.4f} "
              f"gramToward={r['gram_toward_tinkle']:+.3f} dinoCos={r['dinov2_style_delta_cos']:+.4f} "
              f"dinoHead={r['dinov2_head_sim_tinkle']:.4f} lpips={r['lpips_base']:.4f}")

    # anchors in the same table
    rows["TinkleArt"] = {
        "file": TINKLE.name,
        "clip_l_style_sim_tinkle": 1.0, "clip_l_sim_base": round(float(tink_clip @ base_clip), 4),
        "clip_l_tinkle_rank_in_bank": 1, "clip_l_bank_size": len(bank),
        "clip_l_margin_over_best_other": round(1.0 - best_other, 4),
        "gram_dist_tinkle": 0.0, "gram_dist_base": round(gram_distance(tink_gram, base_gram), 4),
        "lab_chi2_tinkle": 0.0, "lab_chi2_base": round(chi2(tink_lab, base_lab), 4),
        "lpips_base": None, "ssim_base": None, "native_size": list(tink.shape[:2]),
    }
    (ROOT / "lora-style-score.json").write_text(json.dumps({
        "method": {
            "clip_l_style_sim": "cosine of CLIP ViT-L/14 image embeddings against the tinkle artwork (CLIP-I style term); content-dominated, kept only as a reference",
            "clip_style_delta_cos": "cos(emb(cand)-emb(base), emb(tinkle)-emb(base)) - direction of the change in CLIP-L space, content normalised",
            "clip_head_sim_tinkle": "cosine between head-crop CLIP-L embeddings (style-bearing region, same framing for every candidate)",
            "dinov2_style_delta_cos": "same delta direction measured with DINOv2 ViT-S/14 CLS features (self-supervised, texture-leaning)",
            "dinov2_head_sim_tinkle": "DINOv2 cosine between head crops",
            "gram_toward_tinkle": "relative reduction of the ResNet50 Gram distance to tinkle, measured against the base picture",
            "lab_toward_tinkle": "same normalisation for the Lab histogram chi-square distance",
            "clip_l_tinkle_rank": "rank of tinkle inside a bank of other artists' illustrations in the same CLIP space (CSD-style relative judgement)",
            "gram_dist_tinkle": "mean Frobenius distance between normalised Gram matrices at ResNet50 layer2/3/4 (neural-style / ArtFID style term)",
            "lab_chi2_tinkle": "chi-square distance of Lab 3D histograms",
            "lpips_base": "perceptual fidelity to the content reference",
        },
        "bank": sorted(bank_sims_tinkle, key=lambda k: -bank_sims_tinkle[k]),
        "rows": rows,
    }, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("wrote lora-style-score.json with", len(rows), "rows")


if __name__ == "__main__":
    main()
