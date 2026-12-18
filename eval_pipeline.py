"""
Which deployable pipeline classifies best? Label-free box choice and full-photo / crop ensembles, measured on the
detector's validation iNat photos (fold 0 aquarium groups) with heads trained without them.

Strategies (all use the on-device detector's boxes, score >= its threshold, top 3 by fish_crop.main_box_index's rule)
    full        current model: whole photo, Resize 256 / CenterCrop 224, full-photo head
    main        crop head on the main box
    maxconf     crop head on each of the top-3 boxes, keep the most confident one
    full+main   mean of the two probability vectors
    full+maxconf
    oracle      OWLv2 box chosen with the label (the training crops): an upper bound, not deployable

Usage:
    python eval_pipeline.py
Output:
    output/detector/dinov2_vits14_336/pipeline_strategies.json
"""

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from tqdm import tqdm

import fish_crop as F
from backbones import load_backbone
from predict import DETECTOR_DIR, Detector
from data_sites import inat_photos
from train_crop_classifier import NORM, inat_full_embeddings
from train_detector import prepare, split

ROOT = Path(__file__).resolve().parent
N_BOX = 3


def fit(X, y):
    c = LogisticRegression(C=10.0, max_iter=3000, class_weight="balanced")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return c.fit(X, y)


def proba(clf, X, n):
    p = np.zeros((len(X), n))
    p[:, clf.classes_] = clf.predict_proba(X)
    return p


@torch.inference_mode()
def main():
    device = torch.device("cuda")
    samples = pd.read_csv(ROOT / "output" / "classifier_crops" / "samples.csv", low_memory=False)
    views = np.load(ROOT / "output" / "classifier_crops" / "views.npy")
    species = sorted(samples["species"].unique())
    n = len(species)
    y = samples["species"].map({s: i for i, s in enumerate(species)}).to_numpy()
    # the detector's own index (no new videos added here): val_photos are the fold-0 iNat photos either way
    _, val_photos = split(prepare(add_new=False))
    is_val = samples["image_path"].isin(val_photos).to_numpy()
    inat = (samples["source"] == "inat").to_numpy()
    crop_head = fit(views[~is_val, 0].astype(np.float32), y[~is_val])

    full = inat_full_embeddings(samples.loc[inat, "image_path"])
    full_all = np.zeros((len(samples), full.shape[1]), np.float32)
    full_all[inat] = full
    tr_full = inat & ~is_val
    full_head = fit(full_all[tr_full], y[tr_full])

    bb = load_backbone("dinov2_vits14", device)
    det = Detector(bb.model, device)
    te = np.flatnonzero(is_val)
    P = {k: [] for k in ("full", "main", "maxconf", "full+main", "full+maxconf", "oracle")}
    n_boxes = []
    now = inat_photos(samples["image_path"].dropna())  # where a photo moved to another species folder is
    for i in tqdm(te, desc="val photos"):
        img = F.load_rgb(ROOT / now[samples.at[i, "image_path"]])
        _, boxes, scores = det(img)
        w, h = img.size
        order = np.argsort(-(scores * np.sqrt((boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1]) / (w * h))))[:N_BOX] \
            if len(boxes) else []
        crops = [F.classifier_input(img, boxes[j]) for j in order] or [F.classifier_input(img, None)]
        n_boxes.append(len(order))
        x = torch.stack([NORM(c) for c in crops]).to(device)
        e = bb.model(x).float()
        pc = proba(crop_head, (e / e.norm(dim=1, keepdim=True)).cpu().numpy(), n)
        pf = proba(full_head, full_all[i:i + 1], n)[0]
        best = pc[pc.max(1).argmax()]
        P["full"].append(pf)
        P["main"].append(pc[0])
        P["maxconf"].append(best)
        P["full+main"].append((pf + pc[0]) / 2)
        P["full+maxconf"].append((pf + best) / 2)
        P["oracle"].append(proba(crop_head, views[i:i + 1, 0].astype(np.float32), n)[0])
    res = {}
    yt = y[te]
    for k, v in P.items():
        top = np.argsort(-np.stack(v), 1)
        res[k] = dict(top1=float((top[:, 0] == yt).mean()), top5=float((top[:, :5] == yt[:, None]).any(1).mean()))
        print(f"  {k:14s} top1 {res[k]['top1']:.3f}  top5 {res[k]['top5']:.3f}")
    nb = np.array(n_boxes)
    res["photos"] = int(len(te))
    res["detector_boxes_per_photo"] = {"0": float((nb == 0).mean()), "1": float((nb == 1).mean()), "2+": float((nb >= 2).mean())}
    print(f"  photos {len(te)} | detector boxes: none {res['detector_boxes_per_photo']['0']:.1%}, "
          f"one {res['detector_boxes_per_photo']['1']:.1%}, 2+ {res['detector_boxes_per_photo']['2+']:.1%}")
    (DETECTOR_DIR / "pipeline_strategies.json").write_text(json.dumps(res, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
