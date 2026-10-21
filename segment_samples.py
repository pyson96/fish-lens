"""
SAM fish outlines for a few samples per species of the crop classifier dataset.

Each sample in output/classifier_crops/samples.csv already has the fish box (cx0..cy1, crop-image pixels),
so that box is the SAM prompt directly (no DINOv2 rough box). Per species, samples come from different
groups (iNat aquarium/location group, coex video) so they are different individuals as far as we can tell.
Coral-scene classes (scene=True, whole-frame box) are skipped.

Usage:
    python segment_samples.py --out F:/data/fish [--per-species 2]

Output per sample (<out>/<Species_name>/<k>_<crop stem>_*):
    _contour.png   outline drawn on the crop (upscaled so the long side is >= --draw-size)
    _mask.png      binary mask at the crop's own resolution
plus <out>/index.csv (species, source, paths, box, SAM score, fish area).
"""

import argparse
import random
import shutil
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image

from segment_fish import draw_contour, load_sam, sam_mask, save_png

ROOT = Path(__file__).resolve().parent
SAMPLES = ROOT / "output" / "classifier_crops" / "samples.csv"


def pick(df: pd.DataFrame, k: int, seed: int) -> pd.DataFrame:
    rng = random.Random(seed)
    rows = []
    for _, g in df.groupby("species", sort=True):
        ok = g[~g["no_box"]]
        pool = ok[~ok["scene"]] if (~ok["scene"]).sum() >= 1 else ok
        pool = pool if len(pool) else g
        groups = sorted(pool["group"].unique())
        rng.shuffle(groups)
        chosen = [pool[pool["group"] == grp].sample(1, random_state=rng.randrange(1 << 30)).index[0]
                  for grp in groups[:k]]
        rest = pool.index.difference(chosen).tolist()  # fewer groups than k: fill from the same groups
        chosen += rng.sample(rest, min(k - len(chosen), len(rest)))
        rows += chosen
    return df.loc[rows]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--per-species", type=int, default=2)
    ap.add_argument("--draw-size", type=int, default=1024, help="min long side of the contour image")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    df = pd.read_csv(SAMPLES, keep_default_na=False)
    df["no_box"] = df["no_box"].astype(str) == "True"
    df["scene"] = df["scene"].astype(str) == "True"
    scene = set(df.loc[df["scene"], "species"])  # coral-scene video labels: whole-frame boxes, not fish
    df = df[~df["species"].isin(scene)]
    sel = pick(df, args.per_species, args.seed)
    print(f"skipped scene classes {sorted(scene)} | {df['species'].nunique()} species -> {len(sel)} samples")

    processor, sam = load_sam(device)
    out = Path(args.out)
    for sp in scene:  # outputs of an earlier run that still included them
        shutil.rmtree(out / sp.replace(" ", "_"), ignore_errors=True)
    records = []
    for i, (k, r) in enumerate(zip(sel.groupby("species").cumcount() + 1, sel.itertuples())):
        img = Image.open(ROOT / r.crop_path).convert("RGB")
        w, h = img.size
        box = [float(r.cx0), float(r.cy0), float(r.cx1), float(r.cy1)]
        if r.no_box:
            box = [0.0, 0.0, float(w), float(h)]
        mask, score = sam_mask(img, box, processor, sam, device)

        s = max(1.0, args.draw_size / max(w, h))
        big = img.resize((round(w * s), round(h * s)), Image.LANCZOS)
        big_mask = (cv2.resize(mask.astype(np.float32), big.size, interpolation=cv2.INTER_LINEAR) > 0.5).astype(np.uint8)
        d = out / r.species.replace(" ", "_")
        d.mkdir(parents=True, exist_ok=True)
        stem = f"{k}_{Path(r.crop_path).stem}"
        save_png(d / f"{stem}_contour.png", draw_contour(big, big_mask, thickness=max(2, round(big.width / 300))))
        save_png(d / f"{stem}_mask.png", mask * 255)
        records.append(dict(species=r.species, korean_name=r.common_name, source=r.source, group=r.group,
                            crop_path=r.crop_path, contour=(d / f"{stem}_contour.png").relative_to(out).as_posix(),
                            mask=(d / f"{stem}_mask.png").relative_to(out).as_posix(), width=w, height=h,
                            box_x0=box[0], box_y0=box[1], box_x1=box[2], box_y1=box[3], no_box=r.no_box,
                            sam_score=round(score, 4), fish_area=round(float(mask.mean()), 4)))
        if (i + 1) % 20 == 0:
            print(f"  {i + 1}/{len(sel)}")
    idx = pd.DataFrame(records)
    idx.to_csv(out / "index.csv", index=False, encoding="utf-8-sig")
    print(f"saved {len(idx)} samples to {out} | SAM score median {idx['sam_score'].median():.3f}, "
          f"min {idx['sam_score'].min():.3f}")


if __name__ == "__main__":
    main()
