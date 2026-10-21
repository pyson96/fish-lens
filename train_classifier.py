"""
Train the final linear classifier on ALL aquarium photos and save it for inference.

Frozen backbone (not saved; loaded from its official weights) -> L2-normalized embedding
-> linear head (saved here). Uses the embedding cache written by linear_probe.py.

Usage:
    python train_classifier.py                       # DINOv2 ViT-S/14, C=10
    python train_classifier.py --backbone pe_core_g14 --C 30
Outputs (output/classifier/<backbone>/):
    head.pt       torch state_dict of nn.Linear(dim, n_species): weight [n, dim], bias [n]
    labels.json   class index -> species / family / common name
    config.json   backbone, preprocessing, training settings, training metrics
"""

import argparse
import json
import warnings

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression

import analyze_dinov2 as A
from backbones import BACKBONES, DEFAULT_BACKBONE, output_root


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--backbone", choices=list(BACKBONES), default=DEFAULT_BACKBONE)
    parser.add_argument("--C", type=float, default=10.0, help="value chosen by the aquarium-grouped CV")
    args = parser.parse_args()

    cache = output_root(A.ROOT, args.backbone) / "inat_aquarium" / "linear_probe"
    if not (cache / "embeddings_all.npy").exists():
        raise SystemExit(f"no embedding cache in {cache} - run: python linear_probe.py --backbone {args.backbone}")
    emb = np.load(cache / "embeddings_all.npy")
    meta = pd.read_csv(cache / "metadata_all.csv")
    X = emb / np.linalg.norm(emb, axis=1, keepdims=True)
    species = sorted(meta["species"].unique())
    y = meta["species"].map({s: i for i, s in enumerate(species)}).to_numpy()
    print(f"{BACKBONES[args.backbone]['label']}: {X.shape[0]} images, {len(species)} species, dim {X.shape[1]}, C={args.C}")

    clf = LogisticRegression(C=args.C, max_iter=3000, class_weight="balanced")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        clf.fit(X, y)
    assert list(clf.classes_) == list(range(len(species)))
    train_top1 = float((clf.predict(X) == y).mean())

    out = A.ROOT / "output" / "classifier" / args.backbone
    out.mkdir(parents=True, exist_ok=True)
    head = torch.nn.Linear(X.shape[1], len(species))
    with torch.no_grad():
        head.weight.copy_(torch.from_numpy(clf.coef_).float())
        head.bias.copy_(torch.from_numpy(clf.intercept_).float())
    torch.save(head.state_dict(), out / "head.pt")

    first = meta.drop_duplicates("species").set_index("species")
    labels = [{"index": i, "species": s, "family": first.loc[s, "family"], "common_name": first.loc[s, "korean_name"],
               "train_images": int((y == i).sum())} for i, s in enumerate(species)]
    (out / "labels.json").write_text(json.dumps(labels, indent=2, ensure_ascii=False), encoding="utf-8")

    spec = BACKBONES[args.backbone]
    bb_cfg = {"key": args.backbone, "label": spec["label"], "source": spec["source"]}
    bb_cfg.update({"torch_hub": list(spec["hub"])} if "hub" in spec else {"timm": spec["timm"]})
    cv = json.loads((cache / "linear_probe_results.json").read_text(encoding="utf-8"))
    config = {
        "backbone": bb_cfg,
        "embedding_dim": int(X.shape[1]),
        "num_classes": len(species),
        "preprocessing": "see backbones.load_backbone(key).transforms['crop'] (DINOv2: RGB -> Resize(256, bicubic) "
                         "-> CenterCrop(224) -> Normalize(ImageNet mean/std))",
        "embedding_postprocess": "L2-normalize the backbone embedding before the linear head",
        "head": "logits = head(x); probabilities = softmax(logits)",
        "training": {"images": int(X.shape[0]), "C": args.C, "class_weight": "balanced",
                     "solver": "sklearn LogisticRegression (multinomial, lbfgs)", "train_top1": train_top1},
        "expected_accuracy_split_by_aquarium": {k: cv["split_by_aquarium"][k] for k in ("top1", "top5", "macro_f1")},
    }
    (out / "config.json").write_text(json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8")

    # Saved head must reproduce sklearn's probabilities exactly (up to float32 rounding)
    with torch.no_grad():
        p_torch = torch.softmax(head(torch.from_numpy(X).float()), dim=1).numpy()
    p_sk = clf.predict_proba(X)
    print(f"train top-1 {train_top1:.4f} | max |p_torch - p_sklearn| = {np.abs(p_torch - p_sk).max():.2e} | "
          f"argmax agreement {(p_torch.argmax(1) == p_sk.argmax(1)).mean():.4f}")
    for f in ("head.pt", "labels.json", "config.json"):
        print(f"saved {(out / f).relative_to(A.ROOT).as_posix()}  ({(out / f).stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
