"""
Distil OWLv2's fish boxes into the on-device detector (fish_detector.py) and measure the whole pipeline.

Data   iNat photos with every OWLv2 box (crop_inat.py) + coex video frames with every OWLv2 box
       (extract_frames.py pass-1 cache, boxes flagged 'huge' dropped, every 2nd frame that has a detection),
       all letterboxed to DET_SIZE and cached as JPEG.
Split  validation = the iNat aquarium groups of fold 0 of train_crop_classifier's CV + every 7th coex video
Train  frozen DINOv2 ViT-S/14 @ 336, head only; CenterNet focal loss + L1 on log size / offset at box centers;
       horizontal flip, zoom-out, brightness/contrast jitter
Eval   detector: main box (fish_crop.main_box_index) IoU vs OWLv2's main box, box recall/precision @ IoU 0.5
       pipeline on the validation iNat photos, classifier trained without them:
           full photo (current model) | OWLv2 label-aware crop (training crops) | OWLv2 main box | this detector

Usage:
    python train_detector.py
Outputs:
    output/detector/dinov2_vits14_336/{head.pt, config.json, eval.json}
"""

import json
import random
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as Fn
from PIL import Image, ImageEnhance
from sklearn.model_selection import StratifiedGroupKFold
from tqdm import tqdm

import fish_crop as F
from backbones import load_backbone
from fish_detector import GRID, PATCH, TOP_K, DetHead, decode, patch_tokens

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "output" / "detector" / "dinov2_vits14_336"
DATA = ROOT / "output" / "detector" / "data"
S = F.DET_SIZE
EPOCHS, BATCH, LR = 14, 32, 1e-3
SEED = 42


# ----------------------------------------------------------------------------------------------- data

def on_disk(items):
    """The items without the iNat photos that were deleted from dataset/inat_aquarium after the index was built (a photo
    moved to another species folder stays: image_path is its key, data_sites.inat_photos says where it is)."""
    from data_sites import inat_photos
    now = inat_photos(it["image_path"] for it in items if it["source"] == "inat")
    return [it for it in items if it["source"] != "inat" or it["image_path"] in now]


def prepare(add_new: bool = True):
    """Letterbox every training image once; boxes in letterbox pixels. Incremental: coex videos that are not in
    the index yet (e.g. a new session in video_labels.csv) are added, everything else is reused.
    add_new=False: the index as it is, nothing is decoded or written (eval_pipeline.py only needs the split)."""
    index = DATA / "index.json"
    items = json.loads(index.read_text(encoding="utf-8")) if index.exists() else []
    if not add_new:
        if not items:
            raise SystemExit(f"{index.relative_to(ROOT).as_posix()} is missing: run train_detector.py first")
        return on_disk(items)
    (DATA / "inat").mkdir(parents=True, exist_ok=True)
    (DATA / "coex").mkdir(parents=True, exist_ok=True)
    if not any(it["source"] == "inat" for it in items):
        items += prepare_inat()
    items += prepare_coex({it["group"] for it in items if it["source"] == "coex"})
    index.write_text(json.dumps(items), encoding="utf-8")
    return on_disk(items)


def prepare_inat():
    boxes = pd.read_csv(ROOT / "output" / "inat_aquarium" / "crops" / "boxes.csv")

    def one(r):
        img = F.load_rgb(ROOT / r.image_path)
        lb, s, (ox, oy) = F.letterbox(img, S)
        dst = DATA / "inat" / f"{Path(r.image_path).parent.name}_{Path(r.image_path).stem}.jpg"
        lb.save(dst, quality=92)
        tb = json.loads(r.boxes)
        bx = [[b[0] * s + ox, b[1] * s + oy, b[2] * s + ox, b[3] * s + oy] for b in tb]
        return dict(path=dst.relative_to(ROOT).as_posix(), boxes=bx, scores=[b[4] for b in tb], source="inat",
                    image_path=r.image_path,
                    group="inat_" + str(r.place_group))

    with ThreadPoolExecutor(6) as pool:
        return list(tqdm(pool.map(one, boxes.itertuples()), total=len(boxes), desc="letterbox iNat"))


def prepare_coex(done_videos):
    import data_sites as sites
    from extract_frames import iter_frames, slug
    items = []
    labels = sites.read_labels()  # every site's sessions (coex, busan, internet video in the common folder)
    todo = [r for r in labels[(labels["species"] != "") & (labels["group"] != "coral")].itertuples()
            if f"{r.session}_{slug(Path(r.file).stem)}" not in done_videos]
    for r in tqdm(todo, desc="coex frames"):
        cache = sites.session_out(r.session) / "cache"
        stem = Path(r.file).stem
        det = pd.read_csv(cache / f"{stem}.csv")
        if det.empty:  # no detections in the video (iter_frames would read every frame)
            continue
        det = det[~det["huge"].astype(bool)]
        frames = sorted(det["frame"].unique())[::2]
        by = det.groupby("frame")
        vid = f"{r.session}_{slug(stem)}"
        for fi, bgr in iter_frames(sites.video_dir(r.site, r.session) / r.file, 1, wanted=set(frames)):
            img = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            lb, s, (ox, oy) = F.letterbox(img, S)
            dst = DATA / "coex" / f"{vid}_f{fi:06d}.jpg"
            lb.save(dst, quality=92)
            g = by.get_group(fi)
            bx = [[x0 * s + ox, y0 * s + oy, x1 * s + ox, y1 * s + oy] for x0, y0, x1, y1 in g[["x0", "y0", "x1", "y1"]].to_numpy()]
            items.append(dict(path=dst.relative_to(ROOT).as_posix(), boxes=bx, scores=g["score"].tolist(),
                              source="coex", group=vid))
    return items


def split(items):
    """fold-0 test groups of train_crop_classifier's StratifiedGroupKFold over iNat + every 7th coex video."""
    samples = pd.read_csv(ROOT / "output" / "classifier_crops" / "samples.csv", low_memory=False)
    inat = samples[samples["source"] == "inat"].reset_index(drop=True)
    if inat.empty:
        raise SystemExit("output/classifier_crops/samples.csv holds no iNat photos: the classifier was trained with "
                         "--sites that leave out inat, and the validation photos here are iNat photos. Train it with "
                         "inat (train_crop_classifier.py, or --sites coex inat / busan inat) before this script.")
    species = sorted(samples["species"].unique())
    y = inat["species"].map({s: i for i, s in enumerate(species)}).to_numpy()
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    _, te = next(cv.split(np.arange(len(inat)), y, inat["group"].to_numpy()))
    val_groups = set(inat.loc[te, "group"])
    vids = sorted({it["group"] for it in items if it["source"] == "coex"})
    val_groups |= set(vids[::7])
    return val_groups, set(inat.loc[te, "image_path"])


def targets(boxes):
    heat = np.zeros((GRID, GRID), np.float32)
    reg = np.zeros((4, GRID, GRID), np.float32)  # log w, log h, offset x, offset y
    mask = np.zeros((GRID, GRID), np.float32)
    yy, xx = np.mgrid[0:GRID, 0:GRID]
    for x0, y0, x1, y1 in sorted(boxes, key=lambda b: -(b[2] - b[0]) * (b[3] - b[1])):  # small boxes win shared cells
        w, h = x1 - x0, y1 - y0
        if w < 2 or h < 2:
            continue
        cx, cy = (x0 + x1) / 2 / PATCH, (y0 + y1) / 2 / PATCH
        ix, iy = min(GRID - 1, int(cx)), min(GRID - 1, int(cy))
        sx, sy = max(0.5, w / PATCH / 6), max(0.5, h / PATCH / 6)
        heat = np.maximum(heat, np.exp(-((xx - ix) ** 2 / (2 * sx ** 2) + (yy - iy) ** 2 / (2 * sy ** 2))))
        heat[iy, ix] = 1.0
        reg[:, iy, ix] = [np.log(w / S), np.log(h / S), cx - ix, cy - iy]
        mask[iy, ix] = 1.0
    return heat, reg, mask


def augment(img, boxes, rng):
    boxes = [list(b) for b in boxes]
    if rng.random() < 0.5:
        img = img.transpose(Image.FLIP_LEFT_RIGHT)
        boxes = [[S - b[2], b[1], S - b[0], b[3]] for b in boxes]
    if rng.random() < 0.4:  # zoom out: shrink and place somewhere on a mean-color canvas
        z = rng.uniform(0.55, 0.95)
        n = int(S * z)
        ox, oy = rng.randint(0, S - n), rng.randint(0, S - n)
        canvas = Image.new("RGB", (S, S), F.MEAN_RGB)
        canvas.paste(img.resize((n, n), Image.BILINEAR), (ox, oy))
        img = canvas
        boxes = [[b[0] * z + ox, b[1] * z + oy, b[2] * z + ox, b[3] * z + oy] for b in boxes]
    img = ImageEnhance.Brightness(img).enhance(rng.uniform(0.75, 1.25))
    img = ImageEnhance.Contrast(img).enhance(rng.uniform(0.75, 1.25))
    return img, boxes


class Data(torch.utils.data.Dataset):
    def __init__(self, items, train):
        self.items, self.train = items, train
        self.rng = random.Random(SEED)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        it = self.items[i]
        img = Image.open(ROOT / it["path"]).convert("RGB")
        boxes = it["boxes"]
        if self.train:
            img, boxes = augment(img, boxes, random.Random(hash((i, time.time_ns()))))
        heat, reg, mask = targets(boxes)
        return torch.from_numpy(F.to_array(img)), torch.from_numpy(heat), torch.from_numpy(reg), torch.from_numpy(mask)


def loss_fn(out, heat_t, reg_t, mask):
    heat_logit, size, offset = out
    p = torch.sigmoid(heat_logit[:, 0]).clamp(1e-4, 1 - 1e-4)
    pos = heat_t.eq(1).float()
    neg_w = (1 - heat_t) ** 4
    focal = -(pos * (1 - p) ** 2 * torch.log(p) + (1 - pos) * neg_w * p ** 2 * torch.log(1 - p)).sum()
    n = pos.sum().clamp(min=1)
    m = mask.unsqueeze(1)
    l_size = (Fn.l1_loss(size, reg_t[:, :2], reduction="none") * m).sum() / n
    l_off = (Fn.l1_loss(torch.sigmoid(offset), reg_t[:, 2:], reduction="none") * m).sum() / n
    return focal / n + l_size + l_off


# ----------------------------------------------------------------------------------------------- eval

def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


@torch.inference_mode()
def predict_boxes(bb, head, items, device):
    preds = []
    for i in range(0, len(items), 64):
        x = torch.stack([torch.from_numpy(F.to_array(Image.open(ROOT / it["path"]).convert("RGB"))) for it in items[i:i + 64]]).to(device)
        with torch.autocast("cuda", dtype=torch.float16):
            tok = patch_tokens(bb.model, x)
        boxes, scores = decode(*head(tok.float()))
        preds += list(zip(boxes.cpu().numpy(), scores.cpu().numpy()))
    return preds


def det_metrics(items, preds, thr):
    ious, tp, fp, fn = [], 0, 0, 0
    for it, (bx, sc) in zip(items, preds):
        keep = sc >= thr
        bx, sc = bx[keep], sc[keep]
        t = it["boxes"]
        tm = F.main_box_index(t, it["scores"], S, S)
        sm = F.main_box_index(bx, sc, S, S)
        if tm >= 0:
            ious.append(iou(t[tm], bx[sm]) if sm >= 0 else 0.0)
        matched = set()
        for b in bx:
            j = max(range(len(t)), key=lambda k: iou(b, t[k]), default=None)
            if j is not None and iou(b, t[j]) >= 0.5 and j not in matched:
                tp += 1
                matched.add(j)
            else:
                fp += 1
        fn += len(t) - len(matched)
    ious = np.array(ious)
    return dict(thr=thr, main_iou_median=float(np.median(ious)), main_iou_ge_0_5=float((ious >= 0.5).mean()),
                recall=tp / max(1, tp + fn), precision=tp / max(1, tp + fp))


# ----------------------------------------------------------------------------------------------- main

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    torch.manual_seed(SEED)
    items = prepare()
    val_groups, val_photos = split(items)
    train = [it for it in items if it["group"] not in val_groups]
    val = [it for it in items if it["group"] in val_groups]
    print(f"detector data: train {len(train)} / val {len(val)} images "
          f"(val: {sum(it['source'] == 'inat' for it in val)} iNat, {sum(it['source'] == 'coex' for it in val)} coex frames)")

    bb = load_backbone("dinov2_vits14", device)
    head = DetHead(bb.dim).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=LR, weight_decay=1e-4)
    loader = torch.utils.data.DataLoader(Data(train, True), batch_size=BATCH, shuffle=True, num_workers=4,
                                         persistent_workers=True, drop_last=True)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, total_steps=EPOCHS * len(loader), pct_start=0.1)
    for ep in range(EPOCHS):
        head.train()
        tot, t0 = 0.0, time.time()
        for x, heat, reg, mask in loader:
            x, heat, reg, mask = x.to(device), heat.to(device), reg.to(device), mask.to(device)
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                tok = patch_tokens(bb.model, x)
            loss = loss_fn(head(tok.float()), heat, reg, mask)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item()
        head.eval()
        m = det_metrics(val[::4], predict_boxes(bb, head, val[::4], device), 0.3)
        print(f"  epoch {ep + 1:2d}/{EPOCHS}: loss {tot / len(loader):.3f}  val main IoU median {m['main_iou_median']:.3f} "
              f"(>=0.5: {m['main_iou_ge_0_5']:.3f})  R {m['recall']:.3f} P {m['precision']:.3f}  ({time.time() - t0:.0f}s)", flush=True)
    torch.save(head.state_dict(), OUT / "head.pt")

    preds = predict_boxes(bb, head, val, device)
    sweep = [det_metrics(val, preds, t) for t in (0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5)]
    for m in sweep:
        print(f"  thr {m['thr']:.2f}: main IoU median {m['main_iou_median']:.3f} (>=0.5 {m['main_iou_ge_0_5']:.3f})  "
              f"recall {m['recall']:.3f}  precision {m['precision']:.3f}")
    best = max(sweep, key=lambda m: 2 * m["recall"] * m["precision"] / max(1e-9, m["recall"] + m["precision"]))
    thr = best["thr"]
    pipeline = pipeline_eval(bb, val, preds, thr, val_photos, device)
    config = {"backbone": "dinov2_vits14", "input_size": S, "grid": GRID, "top_k": TOP_K, "score_threshold": thr,
              "input": "fish_crop.letterbox(photo, 336): aspect kept, ImageNet-mean bars, values in [0, 1]",
              "output": "boxes [1, K, 4] x0,y0,x1,y1 in letterbox pixels (subtract offset, divide by scale for the photo), "
                        "scores [1, K]; keep score >= threshold; main box = fish_crop.main_box_index",
              "teacher": "OWLv2 base patch16 ensemble, score >= 0.3",
              "train_images": len(train), "val_images": len(val), "epochs": EPOCHS}
    (OUT / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    (OUT / "eval.json").write_text(json.dumps({"threshold_sweep": sweep, "chosen": best, "pipeline": pipeline}, indent=2),
                                   encoding="utf-8")
    print(f"saved {OUT.relative_to(ROOT).as_posix()}/head.pt (threshold {thr})")


@torch.inference_mode()
def pipeline_eval(bb, val, preds, thr, val_photos, device):
    """Classify the validation iNat photos with a head trained without them, crop by crop source."""
    from sklearn.linear_model import LogisticRegression
    import warnings
    from data_sites import inat_photos
    from train_crop_classifier import NORM
    samples = pd.read_csv(ROOT / "output" / "classifier_crops" / "samples.csv", low_memory=False)
    views = np.load(ROOT / "output" / "classifier_crops" / "views.npy")
    species = sorted(samples["species"].unique())
    cid = {s: i for i, s in enumerate(species)}
    y = samples["species"].map(cid).to_numpy()
    is_val = samples["image_path"].isin(val_photos).to_numpy()
    tr = np.flatnonzero(~is_val)
    def fit(X, yy):
        c = LogisticRegression(C=10.0, max_iter=3000, class_weight="balanced")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return c.fit(X, yy)
    clfs = {"jitter views": fit(views[tr].reshape(-1, views.shape[2]).astype(np.float32), np.repeat(y[tr], views.shape[1])),
            "canonical only": fit(views[tr, 0].astype(np.float32), y[tr])}

    boxes_csv = pd.read_csv(ROOT / "output" / "inat_aquarium" / "crops" / "boxes.csv").set_index("image_path")
    vi = {it["image_path"]: (it, p) for it, p in zip(val, preds) if it["source"] == "inat"}
    te = np.flatnonzero(is_val)
    now = inat_photos(samples["image_path"].dropna())
    inputs = {"owlv2_label_aware (training crops)": [], "owlv2_main_box": [], "student_main_box": [], "whole_photo_letterbox": []}
    for i in te:
        r = samples.iloc[i]
        img = F.load_rgb(ROOT / now[r["image_path"]])
        w, h = img.size
        lb_s = S / max(w, h)
        ox, oy = (S - round(w * lb_s)) // 2, (S - round(h * lb_s)) // 2
        b = boxes_csv.loc[r["image_path"]]
        tb = json.loads(b["boxes"])
        tm = F.main_box_index([t[:4] for t in tb], [t[4] for t in tb], w, h)
        inputs["owlv2_label_aware (training crops)"].append(F.classifier_input(img, [b["x0"], b["y0"], b["x1"], b["y1"]]))
        inputs["owlv2_main_box"].append(F.classifier_input(img, tb[tm][:4] if tm >= 0 else None))
        it, (pb, ps) = vi[r["image_path"]]
        keep = ps >= thr
        pb, ps = pb[keep], ps[keep]
        pb = (pb - np.array([ox, oy, ox, oy])) / lb_s
        sm = F.main_box_index(pb, ps, w, h)
        inputs["student_main_box"].append(F.classifier_input(img, pb[sm] if sm >= 0 else None))
        inputs["whole_photo_letterbox"].append(F.classifier_input(img, None))
    res = {}
    n = len(species)
    for k, ims in inputs.items():
        embs = []
        for j in range(0, len(ims), 128):
            x = torch.stack([NORM(im) for im in ims[j:j + 128]]).to(device)
            e = bb.model(x).float()
            embs.append((e / e.norm(dim=1, keepdim=True)).cpu().numpy())
        X = np.concatenate(embs)
        for name, clf in clfs.items():
            proba = np.zeros((len(X), n))
            proba[:, clf.classes_] = clf.predict_proba(X)
            top = np.argsort(-proba, 1)
            res[f"{k} | {name}"] = dict(top1=float((top[:, 0] == y[te]).mean()),
                                        top5=float((top[:, :5] == y[te][:, None]).any(1).mean()))
    ev = json.loads((ROOT / "output" / "classifier_crops" / "eval.json").read_text(encoding="utf-8"))
    res["full_photo_current_model (E0 fold 0)"] = {k: ev["folds"]["E0_full_photo"][0][k] for k in ("top1", "top5")}
    res["n_photos"] = int(len(te))
    print("\npipeline on the validation iNat photos (classifier trained without them):")
    for k, v in res.items():
        if k != "n_photos":
            print(f"  {k:55s} top1 {v['top1']:.3f}  top5 {v['top5']:.3f}")
    return res


if __name__ == "__main__":
    main()
