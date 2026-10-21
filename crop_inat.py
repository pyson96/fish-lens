"""
Detect the fish in every iNaturalist aquarium photo and save a crop per photo (step 1 of the crop pipeline).

OWLv2 (open vocabulary, fish / eel / seahorse / ray queries, score >= 0.3) -> candidate boxes.
The label is known at training time, so among the 3 best boxes by the label-free main-box rule
(fish_crop.main_box_index) the one the existing DINOv2 classifier finds most like the labelled species is
used; if none looks like it (p < 0.05) the main-box rule decides. No box -> the whole photo.

Usage:
    python crop_inat.py
Outputs:
    dataset/inat_aquarium_crops/<Species>/<photo>.jpg      chosen box + 20% margin per side
    output/inat_aquarium/crops/boxes.csv                    every box, the choice and why, box inside the crop
"""

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

import fish_crop as F
from extract_frames import Models

ROOT = Path(__file__).resolve().parent
META = ROOT / "output" / "inat_aquarium" / "linear_probe" / "metadata_all.csv"
CROPS = ROOT / "dataset" / "inat_aquarium_crops"
OUT = ROOT / "output" / "inat_aquarium" / "crops"
QUERIES = ["a photo of a fish", "a photo of an eel", "a photo of a seahorse", "a photo of a stingray"]
N_CAND = 3
MIN_P_LABEL = 0.05
BATCH = 8


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    meta = pd.read_csv(META, usecols=["image_path", "species", "place_group"])
    device = torch.device("cuda")
    models = Models(device)
    cls_species = [l["species"] for l in models.labels]
    rows = []
    pool = ThreadPoolExecutor(4)
    batches = [meta.iloc[i:i + BATCH] for i in range(0, len(meta), BATCH)]
    nxt = pool.map(lambda b: [F.load_rgb(ROOT / p) for p in b["image_path"]], batches)
    for chunk, imgs in tqdm(zip(batches, nxt), total=len(batches), desc="detect"):
        dets = models.detect(imgs, QUERIES)
        for r, img, (bx, sc) in zip(chunk.itertuples(), imgs, dets):
            w, h = img.size
            main = F.main_box_index(bx, sc, w, h)
            choice, method, p_choice, p_main = main, "main" if main >= 0 else "none", np.nan, np.nan
            if main >= 0 and r.species in cls_species:
                area = (bx[:, 2] - bx[:, 0]) * (bx[:, 3] - bx[:, 1]) / (w * h)
                cand = np.argsort(-(sc * np.sqrt(area)))[:N_CAND]
                crops = [img.crop(tuple(int(v) for v in F.expand_box(bx[c], w, h))) for c in cand]
                _, probs = models.embed(crops)
                p = probs[:, cls_species.index(r.species)]
                p_main = float(p[0])
                if p.max() >= MIN_P_LABEL:
                    choice, method, p_choice = int(cand[p.argmax()]), "label", float(p.max())
            box = bx[choice].tolist() if choice >= 0 else [0.0, 0.0, float(w), float(h)]
            c = F.expand_box(box, w, h, F.SAVE_PAD)
            c = [int(np.floor(c[0])), int(np.floor(c[1])), int(np.ceil(c[2])), int(np.ceil(c[3]))]
            dest = CROPS / Path(r.image_path).parent.name / (Path(r.image_path).stem + ".jpg")
            dest.parent.mkdir(parents=True, exist_ok=True)
            img.crop(tuple(c)).save(dest, quality=95)
            rows.append(dict(
                image_path=r.image_path, species=r.species, place_group=r.place_group, width=w, height=h,
                n_boxes=len(bx), boxes=json.dumps([[round(float(v), 1) for v in b] + [round(float(s), 3)]
                                                   for b, s in zip(bx, sc)]),
                chosen=choice, method=method, changed_from_main=bool(choice != main),
                p_label_chosen=p_choice, p_label_main=p_main,
                x0=box[0], y0=box[1], x1=box[2], y1=box[3],
                crop_path=str(dest.relative_to(ROOT).as_posix()),
                cx0=box[0] - c[0], cy0=box[1] - c[1], cx1=box[2] - c[0], cy1=box[3] - c[1]))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "boxes.csv", index=False, encoding="utf-8")
    print(f"{len(df)} photos | no box: {(df['method'] == 'none').mean():.1%} | "
          f"label-aware choice differs from main-box rule: {df['changed_from_main'].mean():.1%} | "
          f"boxes per photo: median {df['n_boxes'].median():.0f}, >1: {(df['n_boxes'] > 1).mean():.1%}")


if __name__ == "__main__":
    main()
