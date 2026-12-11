"""
What do the convolutional feature maps of the frozen ResNet-50 respond to?
(Zeiler & Fergus, "Visualizing and Understanding Convolutional Networks", ECCV 2014 - adapted to a ResNet-50)

explain_classes.py explains a CLASS score of the DINOv2 classifier, explain_features.py the internal units of the
ViT (which has no DeconvNet). This script is the CNN counterpart: it takes ONE feature map (channel) of the ResNet-50,
finds the images that excite it most - whatever their species - and projects the selected activation back to the
input pixels through the network's own operations (resnet_deconv.py):

    selected activation -> [max unpooling with the recorded switches] -> backward ReLU -> transposed convolution
                        -> ... through every BatchNorm and both branches of every residual block ... -> RGB

It is a ResNet-50-adapted DeconvNet-style feature projection, not a reproduction of the paper's network: the paper's
model has no BatchNorm and no skip connections, and only one max pooling exists here (the stem's).

What is computed
    top-K images (Fig. 2)  per channel: the K images with the highest activation (max over positions) and, for each,
                           the projection of that activation. pure = by activation only; diverse = the best image
                           of each video / aquarium group. Shown: projection and image patch inside the neuron's
                           receptive field, and the whole input with that field.
    --method               deconv (max(g, 0) at every ReLU), backprop (the gradient: g * (forward input > 0)),
                           guided (both conditions), all = the three side by side on the same image, activation,
                           start signal and display scaling.
    --target / --init      neuron = one activation (default: the maximum) / map = the whole channel;
                           activation = the reverse pass starts from the observed values (the paper), unit = from 1
    --occlusion (Fig. 6)   a window slides over the input (default 42 px, step 14 px: the 16 x 16 positions and the
                           letterbox-colour fill of explain_classes.py). A: change of the feature (max / sum / mean /
                           the fixed neuron); B: change of the species' probability, logit and log-odds, prediction.
    --deletion             the 20% most relevant 14-px regions (by |projection|, by the two occlusion maps) are
                           replaced by the blurred image; against random regions (repeated) and the least relevant
                           ones; measured on the feature AND on the class log-odds; --del-curve: 5..70%.
    --species (Fig. 6)     per species: its top-scoring crops, the strongest feature map of the deepest requested
                           layer for each crop (largest max activation), projection, both occlusion maps, deletion.
    --pairs N / --pair A B two species the classifier confuses (N = the N most confused pairs of the held-out
                           evaluation): channels both excite, channels one excites more, and - at the last layer -
                           the channels the head uses to tell them apart, with projections on images of both.
    background             per channel: share of the activation inside the detector box / in the letterbox bars, how
                           often its maximum lies in the box / in the bars (a box is not a mask: it contains water
                           and coral too), each next to its chance level = what a feature that ignores the image
                           would score. A neuron counts as "in the box" when the centre pixel of its receptive
                           field is. Images on which the map is zero everywhere have no maximum and are left out.

Indexing
    --layers     conv1 (stem, before the max pooling), layer1 .. layer4 (torchvision names), or all
    --blocks     ZERO-based Bottleneck index inside a stage, as in torchvision (layer3.5 = model.layer3[5]).
                 Default: the last block = the stage output. "all" = every block.
    --channels   ZERO-based feature-map index ("0-31", "all" = default)
    --position   ZERO-based "row,col" on the feature map (row 0 = top); default = where the channel is highest
    --act        post = after the ReLU (default; what the next layer reads), pre = the ReLU's input

Passes over the images
    1 ranking   one forward pass for every requested point at once; a running top-K per channel (pure and diverse),
                per-channel and per-class statistics. Cached (cache/rank_*.npz) and resumable (--resume).
    2 panels    only the selected images, only the requested channels: reverse projections, occlusion, deletion.

Usage:
    python explain_resnet_features.py --layers layer1                           # every channel of layer1
    python explain_resnet_features.py --layers layer3 --channels 123            # DeconvNet projection (default)
    python explain_resnet_features.py --layers layer3 --channels 123 --method all
    python explain_resnet_features.py --layers layer3 --channels 123 --occlusion --deletion
    python explain_resnet_features.py --species "Amphiprion ocellaris"
    python explain_resnet_features.py --layers all --top-k 9
    python explain_resnet_features.py --pairs 12                                # the 12 most confused species pairs
    python explain_resnet_features.py --split val --layers layer4 --channels 0-63   # unseen photos, refit head
    python explain_resnet_features.py --selftest                                # acceptance checks on a small subset
Outputs: output/resnet50_visualization/   (--split val / test / train: the same under val/, test/, train/)
    index.html, summary.csv, config.json
    conv1/, layer1/ .. layer4/block_B/cNNNN[_pre][_map]_<pure|diverse>.{jpg,json}   Fig. 2 panel and numbers
                                                                           (+ _methods.jpg: the three reverse rules)
    feature_maps/, deconvnet/, backpropagation/, guided_backpropagation/   raw activation maps / signed projections
    occlusion/, deletion/, species/, pairs/, overview/, cache/             (backbone_comparison/: train_crop_backbone.py)
"""

import argparse
import hashlib
import html
import json
import os
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as nnf
from PIL import Image, ImageDraw, ImageFilter
from tqdm import tqdm

import fish_crop as F
from backbones import output_root
from explain_classes import content_rect, korean_names, log_odds, pick
from explain_features import clip_text, compact, finalize, flush, font, guarded, new_pools, parse_ints, push, records, to_x
from resnet_deconv import KEY, RULES, STAGES, Net

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "output" / "resnet50_visualization"
CLS = ROOT / "output" / "classifier" / "resnet50_crop"
WORK = ROOT / "output" / "classifier_crops"  # samples.csv: read, never written
VIEWS = output_root(ROOT, KEY) / "classifier_crops" / "views.npy"
TILE, GAP, LABEL_W = 112, 4, 124
WARM, COOL = (255, 72, 24), (40, 120, 255)
METHOD_DIR = dict(deconv="deconvnet", backprop="backpropagation", guided="guided_backpropagation")
STATS = 2  # version of the pass-1 statistics: a cache of another version is recomputed
CHANCE = ("act_in_box", "act_in_pad", "max_in_box", "max_in_pad")  # order of the chance levels in the rank cache
METHOD_LABEL = dict(deconv="DeconvNet", backprop="Backprop", guided="Guided BP")
MEASURES = ("max", "sum", "mean", "neuron")
SPLITS = ("train", "val", "test")


# ----------------------------------------------------------------------------------------------- data

def split_of(df, val_fold, test_fold):
    """train / val / test of every row of the FULL samples.csv. The project has no fixed test set: the splits are
    the iNat folds of train_crop_classifier.evaluate (by aquarium group). val = fold 0 (the validation photos of
    eval_pipeline.py), test = fold 1, train = everything else (every coex / web crop included)."""
    from train_crop_backbone import inat_folds
    fold = inat_folds(df)
    return np.where(fold == val_fold, "val", np.where(fold == test_fold, "test", "train"))


def load_samples(a):
    """The analysis set: rows of samples.csv whose crop is on the disk, sorted by group so that a group is one run of
    rows (the diverse ranking needs that). Returns (frame, signature of exactly these inputs)."""
    df = pd.read_csv(WORK / "samples.csv", low_memory=False)
    df["row"] = np.arange(len(df))
    df["y"] = pd.factorize(df["species"], sort=True)[0]
    df["split"] = split_of(df, a.val_fold, a.test_fold)
    keep = np.array([(ROOT / p).exists() for p in df["crop_path"]])
    if not keep.all():
        print(f"samples.csv: {int((~keep).sum())} of {len(df)} crops are no longer on the disk, skipped", flush=True)
    if a.split != "all":
        keep &= (df["split"] == a.split).to_numpy()
    if a.source:
        keep &= df["source"].isin(a.source).to_numpy()
    df = df[keep]
    if a.max_images and len(df) > a.max_images:
        df = df.iloc[np.sort(np.random.default_rng(a.seed).choice(len(df), a.max_images, replace=False))]
    if not len(df):
        raise SystemExit("no images in this split / source")
    df = df.sort_values("group", kind="stable").reset_index(drop=True)
    text = "\n".join(f"{p}|{x0:.2f}|{y0:.2f}|{x1:.2f}|{y1:.2f}" for p, x0, y0, x1, y1 in
                     zip(df["crop_path"], df["cx0"], df["cy0"], df["cx1"], df["cy1"]))
    return df, hashlib.sha1(f"{KEY}|{F.CLS_SIZE}|{text}".encode()).hexdigest()[:10]


def load_head(a, dev, root):
    """dict(W, B, species, cid, desc, lo). 'all' = resnet50_crop/head.pt (it was trained on every crop). For train /
    val / test the head is refit on the train rows only, so that val / test images are unseen by it; cached.
    lo = log-odds of every class for every row of samples.csv from the cached canonical views (NaN: crop gone)."""
    species = [x["species"] for x in json.loads((CLS / "labels.json").read_text(encoding="utf-8"))]
    views = np.load(VIEWS, mmap_mode="r")
    if a.split == "all":
        sd = torch.load(CLS / "head.pt", map_location=dev, weights_only=True)
        desc = "resnet50_crop/head.pt (trained on every crop on the disk)"
    else:
        df = pd.read_csv(WORK / "samples.csv", low_memory=False)
        on = np.array([(ROOT / p).exists() for p in df["crop_path"]])
        tr = on & (split_of(df, a.val_fold, a.test_fold) == "train")
        key = hashlib.sha1(("\n".join(df["crop_path"][tr]) + f"|{a.val_fold}|{a.test_fold}").encode()).hexdigest()
        f = root / "cache" / f"head_train_v{a.val_fold}_t{a.test_fold}.pt"
        sd = torch.load(f, map_location=dev, weights_only=True) if f.exists() else None
        if sd is None or sd["key"] != key:
            from train_crop_classifier import fit
            print("fitting a head on the train rows only ...", flush=True)
            y = pd.factorize(df["species"], sort=True)[0]
            clf = fit(np.asarray(views[tr, 0], np.float32), y[tr])
            W = np.zeros((len(species), views.shape[2]), np.float32)
            B = np.full(len(species), -30.0, np.float32)  # a class without a train row: never predicted
            W[clf.classes_], B[clf.classes_] = clf.coef_, clf.intercept_
            f.parent.mkdir(parents=True, exist_ok=True)
            torch.save(dict(weight=torch.from_numpy(W), bias=torch.from_numpy(B), key=key), f)
            sd = torch.load(f, map_location=dev, weights_only=True)
        desc = f"head refit on the train rows only (iNat folds {a.val_fold} and {a.test_fold} held out)"
    W, B = sd["weight"].float(), sd["bias"].float()
    if len(species) != len(B) or views.shape[2] != W.shape[1]:
        raise SystemExit("head.pt, labels.json and the cached views do not belong together: run train_crop_backbone.py")
    e = torch.from_numpy(np.asarray(views[:, 0], np.float32)).to(dev)
    lo = log_odds(e @ W.T + B).cpu().numpy()
    lo[np.asarray(e.abs().sum(1).cpu()) == 0] = np.nan
    return dict(W=W, B=B, species=species, cid={s: i for i, s in enumerate(species)}, desc=desc, lo=lo)


def load_item(rec):
    """-> (uint8 [S, S, 3]: the crop head's input (fish_crop rule), geometry [8] in its pixels: the image content
    without the letterbox bars x0 y0 x1 y1, the detector box x0 y0 x1 y1). As explain_classes.py computes them."""
    path, x0, y0, x1, y1 = rec
    src = F.load_rgb(ROOT / path)
    box = [x0, y0, x1, y1]
    q = F.expand_box(box, *src.size)
    qx, qy = int(q[0]), int(q[1])
    s, l, t, nw, nh = content_rect(int(np.ceil(q[2])) - qx, int(np.ceil(q[3])) - qy)
    geom = [l, t, l + nw, t + nh, (x0 - qx) * s + l, (y0 - qy) * s + t, (x1 - qx) * s + l, (y1 - qy) * s + t]
    return np.asarray(F.classifier_input(src, box)), np.asarray(geom, np.float32)


def rect_masks(geom, S, dev):
    """geometry [B, 8] -> (content, box) [B, 1, S, S]: the fraction of every pixel inside the image content / inside
    the detector box (clipped to the content)."""
    g = torch.as_tensor(np.asarray(geom), dtype=torch.float32, device=dev)
    e = torch.arange(S, dtype=torch.float32, device=dev)[None]

    def cover(lo, hi):
        return (torch.minimum(e + 1, hi[:, None]) - torch.maximum(e, lo[:, None])).clamp(0, 1)

    cont = cover(g[:, 1], g[:, 3])[:, :, None] * cover(g[:, 0], g[:, 2])[:, None, :]
    box = cover(g[:, 5], g[:, 7])[:, :, None] * cover(g[:, 4], g[:, 6])[:, None, :]
    return cont[:, None], (box * cont)[:, None]


def cells(net, point, m):
    """Pixel mask [B, 1, S, S] -> [B, 1, H, W]: its mean over the stride x stride pixels around every neuron of `point`.
    Neuron (r, c) is centred on pixel (r * stride, c * stride), so its square starts half a stride before that pixel;
    the part of a square outside the image does not count."""
    _, j, c0 = net.geo[point]
    j, h = int(j), int(round(j / 2 - c0))
    pad = (h, 0, h, 0)
    out = nnf.avg_pool2d(nnf.pad(m, pad), j) / nnf.avg_pool2d(nnf.pad(torch.ones_like(m[:1]), pad), j)
    if not 0 <= h < j or tuple(out.shape[-2:]) != tuple(net.shapes[point][1:]):
        raise SystemExit(f"{point}: the neurons do not lie on a regular {j}-pixel grid of this input size")
    return out


def centres(net, point, m):
    """Pixel mask [B, 1, S, S] -> [B, 1, H, W]: its value at the centre pixel of every neuron's receptive field."""
    _, j, c0 = net.geo[point]
    return m[:, :, int(round(c0))::int(j), int(round(c0))::int(j)]


def batches(df, pos, bs, desc):
    """(positions, uint8 inputs, geometry) in order. Decoding runs on every core, one batch ahead of the GPU."""
    recs = records(df, pos)
    with ThreadPoolExecutor(os.cpu_count() or 4) as pool, tqdm(total=len(recs), desc=desc, unit="img") as bar:
        nxt = pool.map(load_item, recs[:bs])
        for k in range(0, len(recs), bs):
            cur = list(nxt)
            if k + bs < len(recs):
                nxt = pool.map(load_item, recs[k + bs:k + 2 * bs])
            yield pos[k:k + bs], np.stack([c[0] for c in cur]), np.stack([c[1] for c in cur])
            bar.update(len(cur))


class Loader:
    """Decoded inputs and their geometry by position in the analysis set. need() decodes what is missing on every
    core; the store is emptied before it would pass `limit` images (never while a call's images are collected)."""

    def __init__(self, df, dev, limit=3000):
        self.df, self.dev, self.limit, self.kept = df, dev, limit, {}

    def need(self, pos):
        new = [p for p in dict.fromkeys(int(p) for p in pos) if p not in self.kept]
        if len(self.kept) + len(new) > self.limit:
            self.kept.clear()
            new = list(dict.fromkeys(int(p) for p in pos))
        if new:
            with ThreadPoolExecutor(os.cpu_count() or 4) as pool:
                for p, item in zip(new, pool.map(load_item, records(self.df, new))):
                    self.kept[p] = item

    def u8(self, pos):
        self.need(pos)
        return np.stack([self.kept[int(p)][0] for p in pos])

    def geom(self, pos):
        self.need(pos)
        return np.stack([self.kept[int(p)][1] for p in pos])

    def x(self, pos):
        return to_x(self.u8(pos), self.dev)


def pick_k(idx, score, groups, k):
    """explain_classes.pick for any k: the best image of every group first, then the second best of every group."""
    order = idx[np.argsort(-score[idx])]
    seen, ranked = {}, []
    for pos, i in enumerate(order):
        n = seen[groups[i]] = seen.get(groups[i], -1) + 1
        ranked.append((n, pos, i))
    return [int(i) for _, _, i in sorted(ranked)[:k]]


# ----------------------------------------------------------------------------------------------- pass 1: ranking

def point_name(point, act):
    return point if act == "post" else f"{point}_pre"


def new_state(C, n_cls, keep, dev):
    """explain_features' running top-K pools (pure and diverse) + per-class and box statistics of one point."""
    def z(*shape):
        return torch.zeros(*shape, dtype=torch.float64, device=dev)

    st = new_pools(C, keep, dev)
    st.update(cls_n=z(n_cls), cls_s1=z(n_cls, C), cls_s2=z(n_cls, C), box_share=z(C), pad_share=z(C), box_cnt=z(C),
              max_box=z(C), max_pad=z(C), area_box=z(1), area_pad=z(1), chance=z(4))
    return st


def collect(net, df, sig, points, act, keep, a, out, n_cls, stop_after=None):
    """Pass 1 for `points` in ONE forward pass per batch. Every reduction happens where the feature map is read, so
    no activation tensor outlives its batch. Returns {point: arrays}, or None when stopped (stop_after batches)."""
    dev, cache, S = net.dev, out / "cache", net.size
    cache.mkdir(parents=True, exist_ok=True)
    names = [point_name(p, act) for p in points]
    ck = cache / f"collect_{sig}_{act}.pt"
    st, pos = None, 0
    if a.resume and ck.exists():
        z = torch.load(ck, map_location=dev, weights_only=True)
        if z["points"] == names and z["keep"] == keep and z["n"] == len(df) and z.get("stats") == STATS:
            st, pos = z["state"], z["pos"]
            print(f"resuming the ranking pass at image {pos} / {len(df)}", flush=True)
    if st is None:
        st = {p: new_state(net.shapes[p][0], n_cls, keep, dev) for p in points}
    gid = torch.as_tensor(pd.factorize(df["group"])[0], device=dev)
    yy = torch.as_tensor(df["y"].to_numpy(), device=dev)
    last, red, cur, box = max(points, key=net.order.get), {}, {}, [a.batch]

    def masks(point):  # of the current batch, per neuron: box / letterbox share of its cell, box / bars at its centre
        key = net.geo[point][1:]
        if key not in cur["cells"]:
            bm, pm = cells(net, point, cur["box"]).flatten(1), 1 - cells(net, point, cur["cont"]).flatten(1)
            bc = centres(net, point, cur["box"]).flatten(1) > 0.5
            pc = centres(net, point, cur["cont"]).flatten(1) < 0.5
            # what a feature that does not look at the image would score: uniform activation, maximum anywhere
            chance = torch.stack([bm.mean(1), pm.mean(1), bc.float().mean(1), pc.float().mean(1)], 1).double().sum(0)
            cur["cells"][key] = (bm, pm, bc, pc, chance)
        return cur["cells"][key]

    def reducer(point):
        def fn(t):
            flat = t.float().flatten(2)
            v, p = flat.max(2)
            part = flat if act == "post" else flat.clamp_min(0)  # the positive part carries the "where" statistics
            mass = part.sum(2)
            bm, pm, bc, pc, chance = masks(point)
            # a map that is zero everywhere has no maximum (argmax would report position 0, a letterbox corner)
            live = mass > 0
            share = lambda m: torch.where(live, torch.bmm(part, m[:, :, None])[:, :, 0] / mass.clamp_min(1e-20),
                                          torch.zeros_like(mass)).double().sum(0)
            red[point] = dict(
                v=v, p=p, avg=flat.mean(2), s1=flat.sum(2).double().sum(0),
                s2=(torch.linalg.vector_norm(flat, dim=2).double() ** 2).sum(0), share=share(bm), pshare=share(pm),
                live=live.double().sum(0), mbox=(bc.gather(1, p) & live).double().sum(0),
                mpad=(pc.gather(1, p) & live).double().sum(0), chance=chance)
        return fn

    taps = {(p, act): reducer(p) for p in points}

    def save(pos):
        tmp = ck.with_suffix(".tmp")
        torch.save(dict(points=names, keep=keep, n=len(df), pos=pos, state=st, stats=STATS), tmp)
        tmp.replace(ck)

    with torch.inference_mode():
        t_save, n_batch = time.time(), 0
        for idx, arr, geom in batches(df, np.arange(pos, len(df)), a.batch, f"pass 1: ranking {len(points)} points"):
            parts = []

            def step(lo, hi):
                cont, bx = rect_masks(geom[lo:hi], S, dev)
                cur.update(cont=cont, box=bx, cells={})
                net.forward(to_x(arr[lo:hi], dev), stop=last, taps=taps)
                area = (bx.sum((1, 2, 3)) / cont.sum((1, 2, 3)).clamp_min(1)).double().sum()
                parts.append((idx[lo:hi], dict(red), area, (1 - cont.mean((1, 2, 3))).double().sum()))
            guarded(step, len(idx), box)
            for ids, r, area_box, area_pad in parts:  # the state changes only after the forward pass succeeded
                ii = torch.as_tensor(ids, device=dev)
                one = torch.ones(len(ids), dtype=torch.float64, device=dev)
                for p in points:
                    s, q = st[p], r[p]
                    push(s, q["v"], q["p"], q["avg"], ii, gid[ii], keep)
                    v = q["v"].double()
                    s["n"] += len(ids)
                    s["s1"] += q["s1"]
                    s["s2"] += q["s2"]
                    s["c1"] += v.sum(0)
                    s["c2"] += (v * v).sum(0)
                    s["cls_n"].index_add_(0, yy[ii], one)
                    s["cls_s1"].index_add_(0, yy[ii], v)
                    s["cls_s2"].index_add_(0, yy[ii], v * v)
                    s["box_share"] += q["share"]
                    s["pad_share"] += q["pshare"]
                    s["chance"] += q["chance"]
                    s["box_cnt"] += q["live"]
                    s["max_box"] += q["mbox"]
                    s["max_pad"] += q["mpad"]
                    s["area_box"] += area_box
                    s["area_pad"] += area_pad
            n_batch += 1
            if stop_after and n_batch >= stop_after:
                save(int(idx[-1]) + 1)
                return None
            if time.time() - t_save > a.save_every:
                save(int(idx[-1]) + 1)
                t_save = time.time()
    res = {}
    for p, name in zip(points, names):
        s = st[p]
        flush(s, keep)
        C, H, W = net.shapes[p]
        r = finalize(s, H * W)  # mu / sd over every position; the "cls" slots hold the per-image maximum here
        r["max_mu"], r["max_sd"] = r.pop("cls_mu"), r.pop("cls_sd")
        n, cn, on = max(s["n"], 1), s["cls_n"].clamp_min(1)[:, None], s["box_cnt"].clamp_min(1)
        cm = s["cls_s1"] / cn
        r.update(cls_n=s["cls_n"].cpu().numpy(), cls_mean=cm.float().cpu().numpy(),
                 cls_sd=(s["cls_s2"] / cn - cm ** 2).clamp_min(0).sqrt().float().cpu().numpy(),
                 box_share=(s["box_share"] / on).float().cpu().numpy(),
                 pad_share=(s["pad_share"] / on).float().cpu().numpy(),
                 live=(s["box_cnt"] / n).float().cpu().numpy(), max_in_box=(s["max_box"] / on).float().cpu().numpy(),
                 max_in_pad=(s["max_pad"] / on).float().cpu().numpy(), chance=(s["chance"] / n).float().cpu().numpy(),
                 box_area=np.float32(s["area_box"].item() / n), pad_area=np.float32(s["area_pad"].item() / n),
                 stats=np.int64(STATS))
        np.savez(cache / f"rank_{sig}_{name}.npz", **r)
        res[p] = r
    ck.unlink(missing_ok=True)
    return res


def ensure_ranks(net, df, sig, points, act, keep, a, out, n_cls):
    """Rankings of every point: from the cache when it holds these exact inputs, else one pass for all the others."""
    res, todo = {}, []
    for p in points:
        f = out / "cache" / f"rank_{sig}_{point_name(p, act)}.npz"
        if f.exists() and not a.fresh:
            z = dict(np.load(f))
            if z["pure_score"].shape[0] >= keep and int(z["n_images"]) == len(df) and int(z.get("stats", 0)) == STATS:
                res[p] = z
                continue
        todo.append(p)
    if todo:
        res.update(collect(net, df, sig, todo, act, keep, a, out, n_cls))
    else:
        print(f"pass 1: rankings of {len(points)} points from the cache", flush=True)
    return res


# ----------------------------------------------------------------------------------------------- perturbations

def occ_windows(S, win, stride, dev):
    """[N, S, S] occlusion windows in input pixels, one per stride x stride cell (row-major), centred on the cell and
    clipped at the border. win 42 / stride 14 = the windows of explain_classes.py (3 x 3 patches around each of the
    16 x 16 patches). Returns (windows, cells per side)."""
    G, m = -(-S // stride), (win - stride) // 2
    wins = torch.zeros(G * G, S, S, device=dev)
    for k in range(G * G):
        r, c = divmod(k, G)
        wins[k, max(0, r * stride - m):r * stride - m + win, max(0, c * stride - m):c * stride - m + win] = 1
    return wins, G


def blurred(u8, radius, dev):
    """The input, Gaussian-blurred (the deletion fill of explain_classes.py) -> [1, 3, S, S] in [0, 1]."""
    return to_x(np.array(Image.fromarray(u8).filter(ImageFilter.GaussianBlur(radius)))[None], dev)


def fill_of(kind, u8, radius, dev):
    if kind == "blur":
        return blurred(u8, radius, dev)
    rgb = dict(mean=F.MEAN_RGB, gray=(128, 128, 128), zero=(0, 0, 0))[kind]
    return torch.tensor(rgb, device=dev).float().view(1, 3, 1, 1) / 255


@torch.inference_mode()
def measure(net, head, xs, point, act, ch, pos, y, bs):
    """Perturbed inputs xs [N, 3, S, S] -> the feature (MEASURES of channel ch at `point`; pos = the fixed neuron)
    [N, 4] and the class outputs for class y: probability, logit, log-odds [N], predicted class [N]."""
    acts, lgs = [], []

    def step(lo, hi):
        got = {}
        e = net.forward(xs[lo:hi], taps={(point, act): lambda t: got.__setitem__("m", t[:, ch].flatten(1).float())})
        m = got["m"]
        ac = torch.stack([m.max(1).values, m.sum(1), m.mean(1), m[:, pos]], 1)
        lg = nnf.normalize(e.float(), dim=1) @ head["W"].T + head["B"]
        acts.append(ac)
        lgs.append(lg)
    guarded(step, len(xs), [bs])
    lg = torch.cat(lgs)
    return dict(act=torch.cat(acts), prob=lg.softmax(1)[:, y], logit=lg[:, y], lo=log_odds(lg)[:, y], pred=lg.argmax(1))


def occlude(net, head, x, fill, wins, G, point, act, ch, pos, y, mi, bs):
    """Experiments A and B on one image x [1, 3, S, S]: every window is filled, the feature and the class outputs are
    measured again. *_map [G, G] = the value with the occluder at that position (the paper's Fig. 6 b / d);
    rel_* [S, S] = mean drop over the windows that cover a pixel (the relevance map of explain_classes.py)."""
    m = wins[:, None]
    r = measure(net, head, torch.cat([x, x * (1 - m) + fill * m]), point, act, ch, pos, y, bs)
    cover = wins.sum(0).clamp_min(1)

    def rel(drop):
        return ((drop.view(-1, 1, 1) * wins).sum(0) / cover).cpu().numpy()

    a0, a1 = r["act"][0], r["act"][1:]
    return dict(
        base_act=a0.cpu().numpy(), act_map=a1.view(G, G, -1).cpu().numpy(),
        base=dict(prob=float(r["prob"][0]), logit=float(r["logit"][0]), lo=float(r["lo"][0]), pred=int(r["pred"][0])),
        prob_map=r["prob"][1:].view(G, G).cpu().numpy(), logit_map=r["logit"][1:].view(G, G).cpu().numpy(),
        lo_map=r["lo"][1:].view(G, G).cpu().numpy(), pred_map=r["pred"][1:].view(G, G).cpu().numpy(),
        rel_feat=rel(a0[mi] - a1[:, mi]), rel_cls=rel(r["lo"][0] - r["lo"][1:]))


def region_mean(px, region):
    """[S, S] -> [S / region, S / region]: mean over every region x region pixel cell."""
    return nnf.avg_pool2d(torch.as_tensor(np.asarray(px), dtype=torch.float32)[None, None], region)[0, 0].numpy()


def projection_relevance(p, region):
    """Signed projection [3, S, S] -> relevance of every region: absolute value, summed over R, G, B, averaged over
    the region's pixels. No further normalization: only the order of the regions is used."""
    return region_mean(np.abs(p).sum(0), region)


def delete_test(net, head, x, blur, rankings, valid, fracs, n_random, rng, region, point, act, ch, pos, y, bs):
    """Deletion test on one image. rankings {name: relevance [R, R]}; valid: flat indices of the regions inside the
    image content (letterbox bars are never deleted and never count). For every fraction: the top-k regions of each
    ranking, its bottom-k, and n_random random sets of k valid regions - the same area in every case - are replaced
    by the blurred image. Ties (regions of equal relevance, e.g. 0 outside a small receptive field) are ordered at
    random. Returns rows (ranking, kind, frac, feature and class values before / after)."""
    R, nv = x.shape[-1] // region, len(valid)
    sets = []
    for name, s in rankings.items():
        tie = rng.permutation(nv)
        order = valid[tie][np.argsort(-np.asarray(s).ravel()[valid][tie], kind="stable")]
        for f in fracs:
            k = max(1, round(f * nv))
            sets += [(name, "top", f, order[:k]), (name, "bottom", f, order[-k:])]
    for f in fracs:
        k = max(1, round(f * nv))
        sets += [("random", "random", f, rng.choice(valid, k, replace=False)) for _ in range(n_random)]
    mm = torch.zeros(len(sets), R * R, device=net.dev)
    for i, s in enumerate(sets):
        mm[i, torch.as_tensor(s[3], device=net.dev)] = 1
    mm = mm.view(-1, 1, R, R).repeat_interleave(region, -1).repeat_interleave(region, -2)
    r = measure(net, head, torch.cat([x, x * (1 - mm) + blur * mm]), point, act, ch, pos, y, bs)
    ac, lo, pred = r["act"].cpu().numpy(), r["lo"].cpu().numpy(), r["pred"].cpu().numpy()
    rows = []
    for i, (name, kind, f, st) in enumerate(sets):
        row = dict(ranking=name, kind=kind, frac=f, regions=len(st), lo=float(lo[0]), lo_after=float(lo[i + 1]),
                   lo_drop=float(lo[0] - lo[i + 1]), pred=int(pred[0]), pred_after=int(pred[i + 1]))
        for j, mname in enumerate(MEASURES):
            row[f"feat_{mname}"] = float(ac[0, j])
            row[f"feat_{mname}_after"] = float(ac[i + 1, j])
        rows.append(row)
    return rows


def deletion_summary(tab, mi, pct):
    """Per-image rows -> means over the images. feat = relative drop of the chosen feature measure (1 = gone),
    cls = drop of the class log-odds. random: mean over the random sets, sd = spread between the sets (per image,
    then averaged)."""
    m = MEASURES[mi]
    tab = tab.assign(feat_drop=(tab[f"feat_{m}"] - tab[f"feat_{m}_after"]) / tab[f"feat_{m}"].abs().clip(lower=1e-9))
    out = dict(pct=pct, measure=m, images=int(tab["image"].nunique()), rankings={}, curve={})
    for f, tf in tab.groupby("frac"):
        rnd = tf[tf["kind"] == "random"].groupby("image")[["feat_drop", "lo_drop"]].agg(["mean", "std"])
        cur = dict(random=dict(feat=float(rnd["feat_drop"]["mean"].mean()), feat_sd=float(rnd["feat_drop"]["std"].mean()),
                               cls=float(rnd["lo_drop"]["mean"].mean()), cls_sd=float(rnd["lo_drop"]["std"].mean())))
        for (name, kind), g in tf[tf["kind"] != "random"].groupby(["ranking", "kind"]):
            cur.setdefault(name, {})[kind] = dict(feat=float(g["feat_drop"].mean()), cls=float(g["lo_drop"].mean()))
        out["curve"][f"{f:g}"] = cur
        if abs(f - pct) < 1e-9:
            out["random"] = cur["random"]
            out["rankings"] = {k: v for k, v in cur.items() if k != "random"}
            # images where the top regions hurt more than the random ones (feature / class)
            piv = tf.groupby(["image", "ranking", "kind"])[["feat_drop", "lo_drop"]].mean()
            for name in out["rankings"]:
                top = piv.xs((name, "top"), level=("ranking", "kind"))
                rd = piv.xs(("random", "random"), level=("ranking", "kind"))
                out["rankings"][name]["images_top_gt_random"] = dict(feat=int((top["feat_drop"] > rd["feat_drop"]).sum()),
                                                                     cls=int((top["lo_drop"] > rd["lo_drop"]).sum()))
    return out


def deletion_plot(path, summ, title):
    """Deletion curves: x = share of the valid regions replaced by blur, y = drop (mean over the images)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    have = {f.name for f in font_manager.fontManager.ttflist}
    for name in ("Malgun Gothic", "NanumGothic"):  # the title may hold a Korean species name
        if name in have:
            plt.rcParams.update({"font.family": name, "axes.unicode_minus": False})
            break
    fr = sorted(summ["curve"], key=float)
    xs = [float(f) * 100 for f in fr]
    names = [k for k in summ["curve"][fr[0]] if k != "random"]
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.3), dpi=110)
    for ax, key, lab in zip(axes, ("feat", "cls"), (f"feature ({summ['measure']}): relative drop", "class log-odds: drop")):
        for n, name in enumerate(names):
            col = f"C{n}"
            ax.plot(xs, [summ["curve"][f][name]["top"][key] for f in fr], color=col, lw=1.6, marker="o", ms=3,
                    label=f"{name}: most relevant")
            ax.plot(xs, [summ["curve"][f][name]["bottom"][key] for f in fr], color=col, lw=1, ls=":", label=f"{name}: least")
        mu = np.array([summ["curve"][f]["random"][key] for f in fr])
        sd = np.array([summ["curve"][f]["random"][key + "_sd"] for f in fr])
        ax.plot(xs, mu, color="0.3", lw=1.4, ls="--", label="random (mean, band = sd of sets)")
        ax.fill_between(xs, mu - sd, mu + sd, color="0.6", alpha=0.3)
        ax.axvline(summ["pct"] * 100, color="0.8", lw=0.8)
        ax.set_xlabel("regions replaced by blur (%)")
        ax.set_ylabel(lab)
        ax.grid(True, color="#e6e6e6", lw=0.6)
    fig.suptitle(title, fontsize=9)
    fig.tight_layout(rect=(0, 0.17, 1, 1))
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=7, frameon=False)
    fig.savefig(path)
    plt.close(fig)


def rank_corr(a, b):
    """Spearman correlation of two maps over the same regions (NaN when one of them is constant)."""
    from scipy.stats import rankdata
    if np.ptp(a) == 0 or np.ptp(b) == 0:
        return float("nan")
    return float(np.corrcoef(rankdata(a), rankdata(b))[0, 1])


def compare_methods(P, methods, init, sbox, box):
    """Numbers to go with the pictures of the reverse rules: medians over the images of a panel, taken inside the
    receptive field. scale = 99.9th percentile of |projection|; half_mass_area = smallest share of the pixels that
    holds half of |projection| (small = concentrated, which says nothing about faithfulness); in_box = share of
    |projection| inside the detector box; positive = share of positive values; rank_corr = Spearman correlation of
    |projection| between two rules over the pixels."""
    from scipy.stats import rankdata
    S, out, ranks = box.shape[-1], {}, {}
    num = lambda v: float(v) if np.isfinite(v) else None
    for m in methods:
        rows = []
        for k, p in enumerate(P[(m, init)]):
            x0, y0, x1, y1 = (0, 0, S, S) if sbox[k] is None else [min(max(int(v), 0), S) for v in sbox[k]]
            sub = np.abs(p[:, y0:y1, x0:x1]).sum(0).astype(np.float64)
            tot = float(sub.sum())
            ok = tot > 0 and np.isfinite(tot) and np.ptp(sub) > 0
            ranks.setdefault(m, []).append(rankdata(sub.ravel()) if ok else None)
            if ok:
                order = np.sort(sub.ravel())[::-1]
                half = (int(np.searchsorted(np.cumsum(order), 0.5 * tot)) + 1) / order.size
                rows.append([proj_scale(p, sbox[k]), half, float((sub * box[k][y0:y1, x0:x1]).sum() / tot),
                             float((p[:, y0:y1, x0:x1] > 0).mean())])
        med = np.median(np.array(rows), 0) if rows else [np.nan] * 4
        out[m] = dict(zip(("scale", "half_mass_area", "in_box", "positive"), map(num, med)), images=len(rows))
    out["rank_corr"] = {}
    for i, m in enumerate(methods):
        for n in methods[i + 1:]:
            v = [np.corrcoef(u, w)[0, 1] for u, w in zip(ranks[m], ranks[n]) if u is not None and w is not None]
            out["rank_corr"][f"{m}|{n}"] = num(np.median(v)) if v else None
    return out


def top_iou(a, b, frac):
    k = max(1, round(frac * len(a)))
    ta, tb = set(np.argsort(-a, kind="stable")[:k].tolist()), set(np.argsort(-b, kind="stable")[:k].tolist())
    return len(ta & tb) / len(ta | tb)


# ----------------------------------------------------------------------------------------------- drawing

def proj_scale(p, box=None):
    """Display scale of one signed projection: the 99.9th percentile of |value|, inside `box` when given (a single
    neuron's projection is zero outside its receptive field; the whole image would make the percentile ~0)."""
    if box is not None:
        x0, y0, x1, y1 = box
        p = p[:, max(y0, 0):y1, max(x0, 0):x1]
    return max(float(np.quantile(np.abs(p), 0.999)), 1e-30) if p.size else 1e-30


def signed_u8(p, scale):
    """Signed projection [3, H, W] -> uint8 [H, W, 3] on neutral gray: 0 -> 128, +scale -> white, -scale -> black.
    R, G and B keep their own values, so colour differences survive. Nothing else is done to the values."""
    return (np.clip(0.5 + 0.5 * p / scale, 0, 1).transpose(1, 2, 0) * 255).round().astype(np.uint8)


def crop_pad(arr, box, fill):
    """arr [H, W, 3] cut to box [x0, y0, x1, y1); what lies outside the image gets `fill`."""
    x0, y0, x1, y1 = box
    H, W = arr.shape[:2]
    out = np.empty((y1 - y0, x1 - x0, 3), np.uint8)
    out[:] = fill
    a0, b0, a1, b1 = max(x0, 0), max(y0, 0), min(x1, W), min(y1, H)
    if a1 > a0 and b1 > b0:
        out[b0 - y0:b1 - y0, a0 - x0:a1 - x0] = arr[b0:b1, a0:a1]
    return out


def to_tile(arr, size=TILE):
    """Small crops are enlarged pixel by pixel (no smoothing that the model did not see)."""
    small = arr.shape[0] * 2 <= size
    return np.asarray(Image.fromarray(arr).resize((size, size), Image.NEAREST if small else Image.LANCZOS))


def mark_rf(arr, box, size=TILE, det=None):
    """The whole input with a receptive field (white / black frame) and, optionally, the detector box (yellow)."""
    im = Image.fromarray(arr).resize((size, size), Image.BICUBIC)
    k, S = size / arr.shape[0], arr.shape[0]
    d = ImageDraw.Draw(im)
    if det is not None:
        d.rectangle([det[0] * k, det[1] * k, det[2] * k - 1, det[3] * k - 1], outline=(255, 220, 0))
    if box is not None:
        x0, y0, x1, y1 = [min(max(v, 0), S) * k for v in box]
        d.rectangle([x0 - 1, y0 - 1, x1, y1], outline=(0, 0, 0))
        d.rectangle([x0, y0, x1 - 1, y1 - 1], outline=(255, 255, 255))
    return np.asarray(im)


def heat(arr, m, scale, size=TILE):
    """Dimmed gray input with a map blended in (nearest-neighbour: one cell of the picture = one cell of the map):
    positive -> warm, negative -> cool, opacity = |value| / scale."""
    base = np.asarray(Image.fromarray(arr).resize((size, size), Image.BICUBIC), np.float32)
    gray = base.mean(-1, keepdims=True) * 0.5 + 24
    v = np.asarray(Image.fromarray((np.asarray(m, np.float32) / scale)).resize((size, size), Image.NEAREST))
    ap, an = np.clip(v, 0, 1)[..., None], np.clip(-v, 0, 1)[..., None]
    return (gray * (1 - ap - an) + np.asarray(WARM, np.float32) * ap + np.asarray(COOL, np.float32) * an).astype(np.uint8)


def view_box(net, point, box):
    """What a tile shows for a neuron: its receptive field while that is smaller than the input, else the input."""
    return box if net.geo[point][0] < net.size else None


def proj_tile(p, scale, vbox):
    u = signed_u8(p, scale)
    return to_tile(u if vbox is None else crop_pad(u, vbox, 128))


def image_tile(u8, vbox):
    return to_tile(u8 if vbox is None else crop_pad(u8, vbox, F.MEAN_RGB))


def grid_panel(title, grids, caps, cols=3):
    """Fig. 2 layout: several cols x cols grids side by side, cell n of every grid = the n-th ranked image.
    grids [(heading, [tiles])]; caps: two text lines per image, drawn under the cells of the last grid."""
    f, small = font(13), font(11)
    n = len(grids[0][1])
    rows = -(-n // cols)
    gw, cap = cols * (TILE + GAP) - GAP, 28
    W = max(len(grids) * (gw + 20) - 20 + 16, 1000)
    H = 22 * len(title) + 20 + rows * (TILE + GAP + cap) + 6
    im = Image.new("RGB", (W, H), (255, 255, 255))
    d = ImageDraw.Draw(im)
    for i, line in enumerate(title):
        d.text((8, 4 + 20 * i), clip_text(line, W - 16, f), font=f, fill=(0, 0, 0) if i == 0 else (70, 70, 70))
    y0 = 22 * len(title) + 2
    for g, (heading, tiles) in enumerate(grids):
        gx = 8 + g * (gw + 20)
        d.text((gx, y0), clip_text(heading, gw, small), font=small, fill=(0, 0, 0))
        for k, t in enumerate(tiles):
            x, y = gx + (k % cols) * (TILE + GAP), y0 + 18 + (k // cols) * (TILE + GAP + cap)
            im.paste(Image.fromarray(t), (x, y))
            if g == len(grids) - 1:
                d.text((x, y + TILE), clip_text(caps[k][0], TILE, small), font=small, fill=(0, 0, 0))
                d.text((x, y + TILE + 13), clip_text(caps[k][1], TILE, small), font=small, fill=(90, 90, 90))
            else:
                d.text((x + 2, y + 1), str(k + 1), font=small, fill=(255, 255, 255), stroke_width=1, stroke_fill=(0, 0, 0))
    return im


def sheet(title, rows, caps=None, foot=None, heads=None):
    """Rows = views, columns = images (the same image in every column). caps: two lines per column under the first
    row; foot: text lines per column under the last row; heads: one line per column above the first row."""
    f, small = font(13), font(11)
    K = len(rows[0][1])
    cap = 28 if caps else 0
    nf = max((len(x) for x in foot), default=0) if foot else 0
    W = max(LABEL_W + K * (TILE + GAP) + 8, 1000)
    H = 22 * len(title) + 6 + (15 if heads else 0) + len(rows) * (TILE + GAP) + cap + 13 * nf + 8
    im = Image.new("RGB", (W, H), (255, 255, 255))
    d = ImageDraw.Draw(im)
    for i, line in enumerate(title):
        d.text((8, 4 + 20 * i), clip_text(line, W - 16, f), font=f, fill=(0, 0, 0) if i == 0 else (70, 70, 70))
    y = 22 * len(title) + 6
    if heads:
        for k, line in enumerate(heads):
            d.text((LABEL_W + k * (TILE + GAP), y - 2), clip_text(line, TILE, small), font=small, fill=(0, 0, 0))
        y += 15
    for n, (label, cells) in enumerate(rows):
        for i, part in enumerate(label.split("\n")):
            d.text((8, y + TILE // 2 - 8 * (label.count("\n") + 1) + 15 * i), clip_text(part, LABEL_W - 12, small),
                   font=small, fill=(0, 0, 0))
        for k, cell in enumerate(cells):
            im.paste(Image.fromarray(cell), (LABEL_W + k * (TILE + GAP), y))
        y += TILE + GAP
        if n == 0 and caps:
            for k, (l1, l2) in enumerate(caps):
                x = LABEL_W + k * (TILE + GAP)
                d.text((x, y - 3), clip_text(l1, TILE, small), font=small, fill=(0, 0, 0))
                d.text((x, y + 10), clip_text(l2, TILE, small), font=small, fill=(90, 90, 90))
            y += cap
    if foot:
        for k, lines in enumerate(foot):
            for i, line in enumerate(lines):
                d.text((LABEL_W + k * (TILE + GAP), y + 13 * i), clip_text(line, TILE, small), font=small, fill=(40, 40, 40))
    return im


# ----------------------------------------------------------------------------------------------- one panel
# `c` is the run's context (see run()): arguments, model, image set, rankings, head, loader, counters.

def point_parts(point):
    layer, _, b = point.partition(".")
    return layer, int(b or 0)


def feature_id(point, act, ch, target="neuron"):
    return f"{point_name(point, act)}_c{ch:04d}{'_map' if target == 'map' else ''}"


def feature_base(out, point, act, ch, sel, target="neuron"):
    """<layer>/block_<b>/cNNNN[_pre][_map]_<pure|diverse>: one panel per feature map, read point, target and ranking."""
    layer, b = point_parts(point)
    tag = ("_pre" if act == "pre" else "") + ("_map" if target == "map" else "")
    return (out / layer if layer == "conv1" else out / layer / f"block_{b}") / f"c{ch:04d}{tag}_{sel}"


def point_text(net, point, act):
    where = "the ReLU's input (pre-ReLU)" if act == "pre" else "after the ReLU (post-ReLU)"
    if point == "conv1":
        return f"conv1 -> bn1, {where}, before the max pooling"
    return f"Bottleneck {point}{' = stage output' if point in net.stage_out.values() else ''}: bn3 + skip, {where}"


def project(c, rec, ch, at):
    """{(method, start signal): signed projection [K, 3, S, S]} of one recorded forward pass: the same images,
    activations and start signal for every method; only the ReLU rule of the reverse pass differs."""
    P = {}
    for init in c.inits:
        seed = c.net.seed(rec.tap, ch, at, c.a.target, init)
        for m in c.methods:
            g = c.net.reverse(rec, seed, m).float()
            c.stats["nonfinite"] += int((~torch.isfinite(g)).sum())
            P[(m, init)] = g.cpu().numpy()
    return P


def image_rows(c, pos, point, amap, at, chans, geom, cont, box, P0):
    """The numbers of every image of a panel. amap [K, H, W]: the selected channel on each image, at [K]: the neuron
    (flat index), chans [K], cont / box [K, S, S], P0 [K, 3, S, S]: the primary projection."""
    net, df, S = c.net, c.df, c.net.size
    H, W = amap.shape[1:]
    tb, tc = (torch.as_tensor(np.asarray(v), dtype=torch.float32)[:, None] for v in (box, cont))
    share = cells(net, point, tb)[:, 0].numpy()  # per neuron: the part of its cell inside the detector box
    at_box, at_cont = centres(net, point, tb)[:, 0].numpy(), centres(net, point, tc)[:, 0].numpy()
    out = []
    for k, p in enumerate(pos):
        r = df.iloc[p]
        rr, cc = divmod(int(at[k]), W)
        rf = net.rf_box(point, rr, cc)
        x0, y0, x1, y1 = [min(max(v, 0), S) for v in rf]
        m = np.clip(amap[k], 0, None)
        bx, ct = share[k], at_cont[k]
        pk = np.abs(P0[k]).sum(0)
        tot = float(pk.sum())
        d = dict(rank=k + 1, row=int(r["row"]), crop_path=r["crop_path"], species=r["species"],
                 korean=c.names.get(r["species"], ""), family=r["family"] if isinstance(r["family"], str) else "",
                 group=r["group"], source=r["source"], split=r["split"], channel=int(chans[k]),
                 max=float(amap[k].max()), mean=float(amap[k].mean()), value=float(amap[k].flat[int(at[k])]),
                 pos=[rr, cc], rf=[x0, y0, x1, y1], rf_full=rf, in_box=float(at_box[k].flat[int(at[k])]),
                 in_content=float(ct.flat[int(at[k])]), act_in_box=float((m * bx).sum() / max(float(m.sum()), 1e-30)),
                 box_area=float(box[k].sum() / max(float(cont[k].sum()), 1.0)), box_input=float(box[k].mean()),
                 proj_l1=tot)
        if tot > 0 and np.isfinite(tot):
            d.update(proj_in_rf=float(pk[y0:y1, x0:x1].sum() / tot), proj_in_box=float((pk * box[k]).sum() / tot),
                     proj_in_content=float((pk * cont[k]).sum() / tot))
            if c.a.target == "neuron":
                c.stats["rf_leak"] = max(c.stats["rf_leak"], 1 - d["proj_in_rf"])
        out.append(d)
    return out


def perturb(c, point, u8, x, cont, chans, at, ys, P, rows, occ=True, dele=True):
    """Occlusion (experiments A and B) and the deletion test for every image of a panel; the feature map and the
    neuron stay the ones selected on the untouched image. -> (occlusion results or None, deletion table or None)."""
    a, net, h, dev = c.a, c.net, c.head(), c.net.dev
    res, tabs = [], []
    for k in range(len(u8)):
        ch, pos, y = int(chans[k]), int(at[k]), int(ys[k])
        o = None
        if occ:
            o = occlude(net, h, x[k:k + 1], fill_of(a.occ_fill, u8[k], a.del_blur, dev), c.wins, c.G, point, a.act,
                        ch, pos, y, c.mi, a.batch)
            res.append(o)
        if dele:
            ranks = {m: projection_relevance(P[(m, c.inits[0])][k], a.region) for m in c.methods}
            if o is not None:
                ranks.update(occ_feature=region_mean(o["rel_feat"], a.region), occ_class=region_mean(o["rel_cls"], a.region))
            valid = np.flatnonzero(region_mean(cont[k], a.region).ravel() > 0.5)
            rng = np.random.default_rng([a.seed, int(rows[k]), ch])
            for r in delete_test(net, h, x[k:k + 1], blurred(u8[k], a.del_blur, dev), ranks, valid, c.fracs,
                                 a.del_random, rng, a.region, point, a.act, ch, pos, y, a.batch):
                tabs.append(dict(image=k, row=int(rows[k]), channel=ch, valid_regions=len(valid), **r))
    return (res or None), (pd.DataFrame(tabs) if tabs else None)


def occ_stats(c, o, p0, cont, box):
    """One image: what the occlusion did to the feature (experiment A) and to the class (B), and how the two maps and
    the projection relate (C). Correlations are Spearman over the regions inside the image content."""
    a, h = c.a, c.head()
    valid = np.flatnonzero(region_mean(cont, a.region).ravel() > 0.5)
    base = float(o["base_act"][c.mi])
    fmap = base - o["act_map"][..., c.mi]
    lmap = o["base"]["lo"] - o["lo_map"]
    rf, rc, rp, rb = (region_mean(v, a.region).ravel()[valid] for v in (o["rel_feat"], o["rel_cls"], np.abs(p0).sum(0), box))
    share = lambda v: float((np.clip(v, 0, None) * rb).sum() / max(float(np.clip(v, 0, None).sum()), 1e-30))
    s = dict(feat=base, feat_all={m: float(v) for m, v in zip(MEASURES, o["base_act"])},
             feat_max_drop=float(fmap.max()), feat_max_rel_drop=float(fmap.max() / max(abs(base), 1e-9)),
             feat_drop_at=[int(v) for v in np.unravel_index(fmap.argmax(), fmap.shape)],
             prob=o["base"]["prob"], logit=o["base"]["logit"], lo=o["base"]["lo"], pred=o["base"]["pred"],
             pred_species=h["species"][o["base"]["pred"]], prob_min=float(o["prob_map"].min()),
             lo_max_drop=float(lmap.max()), lo_drop_at=[int(v) for v in np.unravel_index(lmap.argmax(), lmap.shape)],
             pred_changed=int((o["pred_map"] != o["base"]["pred"]).sum()), positions=int(o["pred_map"].size),
             corr_feat_cls=rank_corr(rf, rc), iou_feat_cls=top_iou(rf, rc, a.del_pct),
             corr_proj_feat=rank_corr(rp, rf), corr_proj_cls=rank_corr(rp, rc),
             feat_in_box=share(rf), cls_in_box=share(rc), box_area=float(rb.mean()))
    return s, fmap, lmap


def del_lines(tab, k, mi, pct, name):
    """Caption lines for image k: change of the feature (relative) and of the class log-odds after deleting the top
    regions of ranking `name`, and after deleting as many random regions (mean of the random sets)."""
    t = tab[(tab["image"] == k) & np.isclose(tab["frac"], pct)]
    m = MEASURES[mi]
    fd = (t[f"feat_{m}"] - t[f"feat_{m}_after"]) / t[f"feat_{m}"].abs().clip(lower=1e-9)
    top, rnd = (t["ranking"] == name) & (t["kind"] == "top"), t["kind"] == "random"
    return [f"del {pct:.0%}: feat {-fd[top].mean():+.0%}", f"  random {-fd[rnd].mean():+.0%}",
            f"del {pct:.0%}: lo {-t.loc[top, 'lo_drop'].mean():+.2f}", f"  random {-t.loc[rnd, 'lo_drop'].mean():+.2f}"]


def add_perturbation(c, rec, name, folder, title, u8, geom, cont, box, top, P0, occ, tab, caps):
    """Write the occlusion sheet (Fig. 6 layout), the raw maps, the deletion table and curve; fill the record."""
    a, out = c.a, c.out
    foot = [[] for _ in top]
    if tab is not None:
        d = out / "deletion"
        d.mkdir(parents=True, exist_ok=True)
        tab = tab.assign(species=[top[i]["species"] for i in tab["image"]])
        tab.round(6).to_csv(d / f"{name}.csv", index=False, encoding="utf-8-sig")
        summ = deletion_summary(tab, c.mi, a.del_pct)
        summ.update(csv=f"deletion/{name}.csv", region=a.region, blur=a.del_blur, random_sets=a.del_random,
                    head=c.head()["desc"], primary=c.methods[0])
        if len(summ["curve"]) > 1:
            deletion_plot(d / f"{name}.png", summ, title[0])
            summ["plot"] = f"deletion/{name}.png"
        rec["deletion"] = summ
        for k in range(len(top)):
            foot[k] = del_lines(tab, k, c.mi, a.del_pct, c.methods[0])
    if occ is not None:
        d = out / folder
        d.mkdir(parents=True, exist_ok=True)
        stats, fmaps, lmaps = [], [], []
        for k, o in enumerate(occ):
            s, fm, lm = occ_stats(c, o, P0[k], cont[k], box[k])
            stats.append(s)
            fmaps.append(fm)
            lmaps.append(lm)
            foot[k] = [f"feat {s['feat']:.3g} max {-s['feat_max_rel_drop']:+.0%}",
                       f"lo {s['lo']:.2f} max {-s['lo_max_drop']:+.2f}",
                       f"corr f/c {s['corr_feat_cls']:.2f}" + ("" if s["pred"] == top[k].get("y", s["pred"]) else " WRONG")] + foot[k]
        sb = [t["rf_full"] if a.target == "neuron" else None for t in top]
        rows = [("input\nreceptive field (white)\ndetector box (yellow)",
                 [mark_rf(u8[k], t["rf_full"], det=geom[k][4:]) for k, t in enumerate(top)]),
                (f"{METHOD_LABEL[c.methods[0]]}\nprojection\n(whole input)",
                 [to_tile(signed_u8(P0[k], proj_scale(P0[k], sb[k]))) for k in range(len(top))]),
                (f"feature ({MEASURES[c.mi]})\ndrop when occluded\nwarm = lower",
                 [heat(u8[k], fm, max(float(np.abs(fm).max()), 1e-12)) for k, fm in enumerate(fmaps)]),
                ("class log-odds\ndrop when occluded\nwarm = lower",
                 [heat(u8[k], lm, max(float(np.abs(lm).max()), 1e-12)) for k, lm in enumerate(lmaps)])]
        im = sheet(title, rows, caps, foot)
        im.save(d / f"{name}.jpg", quality=88)
        np.savez_compressed(
            d / f"{name}.npz", rows=np.array([t["row"] for t in top]), measures=np.array(MEASURES),
            base_act=np.stack([o["base_act"] for o in occ]), act_map=np.stack([o["act_map"] for o in occ]),
            prob_map=np.stack([o["prob_map"] for o in occ]), logit_map=np.stack([o["logit_map"] for o in occ]),
            lo_map=np.stack([o["lo_map"] for o in occ]), pred_map=np.stack([o["pred_map"] for o in occ]),
            rel_feature=np.stack([o["rel_feat"] for o in occ]).astype(np.float32),
            rel_class=np.stack([o["rel_cls"] for o in occ]).astype(np.float32))
        mean = lambda key: float(np.nanmean([s[key] for s in stats])) if np.isfinite([s[key] for s in stats]).any() else None
        rec["occlusion"] = dict(
            window=a.occ_window, stride=a.occ_stride, fill=a.occ_fill, positions=c.G ** 2, measure=MEASURES[c.mi],
            head=c.head()["desc"], panel=f"{folder}/{name}.jpg", panel_size=list(im.size), raw=f"{folder}/{name}.npz",
            images=stats, pred_changed=int(sum(s["pred_changed"] for s in stats)),
            **{k: mean(k) for k in ("feat_max_rel_drop", "lo_max_drop", "corr_feat_cls", "iou_feat_cls",
                                    "corr_proj_feat", "corr_proj_cls", "feat_in_box", "cls_in_box", "box_area")})


def do_feature(c, point, ch, sel):
    """One feature map: its top-K images, the projections, the Fig. 2 panel, and what else the run asks for.
    Returns a function that draws and writes the files (run on a worker thread when nothing else follows)."""
    a, net, df, dev, S = c.a, c.net, c.df, c.net.dev, c.net.size
    rk = c.ranks[point]
    pool = "div" if sel == "diverse" else "pure"
    pos = [int(p) for p in rk[f"{pool}_img"][:a.top_k, ch] if p >= 0]
    if not pos:
        return None
    K, (C, H, W) = len(pos), net.shapes[point]
    score = rk[f"{pool}_score"][:K, ch]
    u8, geom = c.loader.u8(pos), c.loader.geom(pos)
    x = to_x(u8, dev)
    ys = df["y"].to_numpy()[pos]
    with torch.inference_mode():
        rec = net.record(x, point, a.act)
        amap = rec.tap[:, ch].float()
        if c.position is None:
            at = amap.flatten(1).argmax(1)
        else:
            if not (c.position[0] < H and c.position[1] < W):
                raise SystemExit(f"--position {c.position}: {point} has rows 0..{H - 1} and columns 0..{W - 1}")
            at = torch.full((K,), c.position[0] * W + c.position[1], device=dev)
        P = project(c, rec, ch, at)
        cont, box = (m[:, 0].cpu().numpy() for m in rect_masks(geom, S, dev))
        contrib = None
        if point == net.last and a.act == "post" and c.head_ok:
            # the embedding is the spatial mean of this very layer: channel ch's share of the class logit is exact
            h = c.head()
            e = nnf.normalize(rec.tap.float().mean((2, 3)), dim=1)
            w = h["W"][torch.as_tensor(ys, device=dev)] * e
            contrib = (w[:, ch].cpu().numpy(), (w.sum(1) + h["B"][torch.as_tensor(ys, device=dev)]).cpu().numpy(),
                       ((w > w[:, ch:ch + 1]).sum(1) + 1).cpu().numpy())
    del rec
    amap, at = amap.cpu().numpy(), at.cpu().numpy()
    c.stats["max_map_deviation"] = max(c.stats["max_map_deviation"],
                                       float(np.abs(amap.reshape(K, -1).max(1) - score).max()))
    key0 = (c.methods[0], c.inits[0])
    top = image_rows(c, pos, point, amap, at, [ch] * K, geom, cont, box, P[key0])
    for k, t in enumerate(top):
        t["y"] = int(ys[k])
        if contrib is not None:
            t.update(logit_contribution=float(contrib[0][k]), logit=float(contrib[1][k]), contribution_rank=int(contrib[2][k]))
    layer, b = point_parts(point)
    rf, jump, _ = net.geo[point]
    rec_ = dict(
        kind="feature", id=feature_id(point, a.act, ch, a.target), layer=layer, block=b, point=point, act=a.act,
        read_at=point_text(net, point, a.act), stage_output=point in net.stage_out.values(), channel=ch, select=sel,
        top_k=a.top_k, split=a.split, signature=c.sig, images_in_set=len(df), shape=[C, H, W],
        receptive_field=int(rf), stride=int(jump), target=a.target, init=list(c.inits), methods=list(c.methods),
        position="maximum" if c.position is None else list(c.position), vis_norm=a.vis_norm,
        dataset_mean=float(rk["mu"][ch]), dataset_std=float(rk["sd"][ch]), max_mean=float(rk["max_mu"][ch]),
        max_std=float(rk["max_sd"][ch]),
        background=dict(act_in_box=float(rk["box_share"][ch]), act_in_pad=float(rk["pad_share"][ch]),
                        max_in_box=float(rk["max_in_box"][ch]), max_in_pad=float(rk["max_in_pad"][ch]),
                        live=float(rk["live"][ch]), chance=dict(zip(CHANCE, map(float, rk["chance"]))),
                        box_area=float(rk["box_area"]), pad_area=float(rk["pad_area"])),
        top=top)
    base = feature_base(c.out, point, a.act, ch, sel, a.target)
    vb = [view_box(net, point, t["rf_full"]) for t in top]
    sbox = [t["rf_full"] if a.target == "neuron" else None for t in top]
    scale = {key: [proj_scale(v[k], sbox[k]) for k in range(K)] for key, v in P.items()}
    if len(c.methods) > 1:
        rec_["methods_compared"] = dict(compare_methods(P, list(c.methods), key0[1], sbox, box), init=key0[1])
    what = "one neuron" if a.target == "neuron" else "whole feature map"
    title = [f"ResNet-50 | {point} ({'stage output, ' if rec_['stage_output'] else ''}{a.act}-ReLU) | channel {ch} | "
             f"top-{K} {'one per group' if sel == 'diverse' else 'by activation'} | {METHOD_LABEL[key0[0]]}-style "
             f"projection: {what}, {key0[1]} start",
             f"feature map {C} x {H} x {W} | receptive field {int(rf)} px, stride {int(jump)} px | set: {a.split}, "
             f"{len(df)} images | max per image: mean {rec_['max_mean']:.3g} sd {rec_['max_std']:.3g}"]
    caps = [(f"{t['rank']}. {t['korean'] or t['species']}", f"{t['max']:.3g} r{t['pos'][0]} c{t['pos'][1]} {t['split']}")
            for t in top]
    heavy = c.do_occ or c.do_del
    if heavy:
        occ, tab = perturb(c, point, u8, x, cont, [ch] * K, at, ys, P, [t["row"] for t in top], c.do_occ, c.do_del)
        add_perturbation(c, rec_, f"{rec_['id']}_{sel}", "occlusion", title, u8, geom, cont, box, top, P[key0], occ,
                         tab, caps)

    def write():
        base.parent.mkdir(parents=True, exist_ok=True)
        rel = lambda p: p.relative_to(c.out).as_posix()
        name, patch = f"{METHOD_LABEL[key0[0]]} projection", "receptive field" if vb[0] is not None else "whole input"
        grids = []
        if a.vis_norm in ("image", "both"):
            grids.append((f"{name} ({patch}; scale per image)",
                          [proj_tile(P[key0][k], scale[key0][k], vb[k]) for k in range(K)]))
        if a.vis_norm in ("shared", "both"):
            sh = max(scale[key0])
            grids.append((f"{name} ({patch}; one scale for all: {sh:.3g})",
                          [proj_tile(P[key0][k], sh, vb[k]) for k in range(K)]))
        if vb[0] is not None:
            grids.append(("image patch (receptive field)", [image_tile(u8[k], vb[k]) for k in range(K)]))
        grids.append(("input 224 x 224: receptive field (white), detector box (yellow)",
                      [mark_rf(u8[k], top[k]["rf_full"], det=geom[k][4:]) for k in range(K)]))
        im = grid_panel(title, grids, caps)
        im.save(base.with_suffix(".jpg"), quality=88)
        rec_.update(panel=rel(base.with_suffix(".jpg")), panel_size=list(im.size))
        if len(P) > 1:
            amax = max(float(np.abs(amap).max()), 1e-12)
            rows = [("input\n+ receptive field", [mark_rf(u8[k], top[k]["rf_full"]) for k in range(K)]),
                    (f"activation map\n(channel {ch})\nscale 0..{amax:.3g}", [heat(u8[k], amap[k], amax) for k in range(K)])]
            if vb[0] is not None:
                rows.append(("image patch\n(receptive field)", [image_tile(u8[k], vb[k]) for k in range(K)]))
            for init in c.inits:  # the label gives the median display scale: the methods differ by orders of magnitude
                keys = [(m, init) for m in RULES if m in c.methods]
                if a.vis_norm in ("image", "both"):
                    rows += [(f"{METHOD_LABEL[m]}\n{i} start\nscale/tile ~{np.median(scale[(m, i)]):.2g}",
                              [proj_tile(P[(m, i)][k], scale[(m, i)][k], vb[k]) for k in range(K)]) for m, i in keys]
                if a.vis_norm in ("shared", "both"):
                    sh = [max(scale[key][k] for key in keys) for k in range(K)]
                    rows += [(f"{METHOD_LABEL[m]}\n{i} start\nshared ~{np.median(sh):.2g}",
                              [proj_tile(P[(m, i)][k], sh[k], vb[k]) for k in range(K)]) for m, i in keys]
            sheet_file = base.with_name(base.name + "_methods.jpg")
            note = "same images, same activation, same start signal; only the rule at each ReLU differs. Sharper is " \
                   "not more faithful."
            if a.vis_norm != "image":
                note += " shared = one scale per image for the three methods: the weaker ones fade to gray."
            if len(c.inits) > 1 and a.target == "neuron":
                note += " One neuron: activation start = unit start x the activation value (same picture per tile)."
            im2 = sheet([title[0].split(" | " + METHOD_LABEL[key0[0]])[0] + f" | reverse rules compared: {what}", note],
                        rows, caps)
            im2.save(sheet_file, quality=88)
            rec_.update(methods_sheet=rel(sheet_file), methods_size=list(im2.size))
        if c.save_raw:
            raw = {}
            d = c.out / "feature_maps"
            d.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(d / f"{rec_['id']}_{sel}.npz", maps=amap, pos=at, score=score,
                                rows=np.array([t["row"] for t in top]))
            raw["feature_maps"] = f"feature_maps/{rec_['id']}_{sel}.npz"
            for m in c.methods:
                d = c.out / METHOD_DIR[m]
                d.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(d / f"{rec_['id']}_{sel}.npz", pos=at, rows=np.array([t["row"] for t in top]),
                                    **{f"projection_{i}_start": P[(m, i)] for i in c.inits})
                raw[m] = f"{METHOD_DIR[m]}/{rec_['id']}_{sel}.npz"
            rec_["raw"] = raw
        base.with_suffix(".json").write_text(json.dumps(rec_, indent=1, ensure_ascii=False), encoding="utf-8")
    return write, heavy


def do_species(c, name):
    """Fig. 6 for one species: its top-scoring crops (one per group first); for each crop the strongest feature map
    of the chosen layer = the channel with the largest maximum on that crop (--strongest z: largest relative to the
    channel's usual maximum). That channel and its neuron stay fixed through occlusion and deletion."""
    a, net, df, dev, S, h = c.a, c.net, c.df, c.net.dev, c.net.size, c.head()
    cid = h["cid"].get(name)
    idx = np.flatnonzero(df["species"].to_numpy() == name)
    if cid is None or not len(idx):
        print(f"{name}: not a class of the head, or no image in this set - skipped", flush=True)
        return None
    lo = h["lo"][df["row"].to_numpy(), cid]
    pos = pick_k(idx, lo, df["group"].to_numpy(), a.top_k)
    point, K = c.sp_point, len(pos)
    u8, geom = c.loader.u8(pos), c.loader.geom(pos)
    x = to_x(u8, dev)
    with torch.inference_mode():
        rec = net.record(x, point, a.act)
        mx, arg = rec.tap.float().flatten(2).max(2)
        if a.strongest == "z":
            rk = c.ranks[point]
            mx = (mx - torch.as_tensor(rk["max_mu"], device=dev)) / torch.as_tensor(rk["max_sd"], device=dev).clamp_min(1e-6)
        chans = mx.argmax(1)
        b = torch.arange(K, device=dev)
        at, amap = arg[b, chans], rec.tap[b, chans].float()
        P = project(c, rec, chans, at)
        cont, box = (m[:, 0].cpu().numpy() for m in rect_masks(geom, S, dev))
    del rec
    amap, at, chans = amap.cpu().numpy(), at.cpu().numpy(), chans.cpu().numpy()
    key0 = (c.methods[0], c.inits[0])
    top = image_rows(c, pos, point, amap, at, chans, geom, cont, box, P[key0])
    for t, p in zip(top, pos):
        t.update(y=int(cid), cached_log_odds=float(lo[p]))
    occ, tab = perturb(c, point, u8, x, cont, chans, at, [cid] * K, P, [t["row"] for t in top])
    kor = c.names.get(name, "")
    rec_ = dict(kind="species", id=f"species_{cid:03d}", species=name, korean=kor, index=int(cid),
                family=top[0]["family"], crops=int(len(idx)), groups=int(df["group"].iloc[idx].nunique()), point=point,
                act=a.act, read_at=point_text(net, point, a.act), strongest=a.strongest, split=a.split, signature=c.sig,
                top_k=a.top_k, target=a.target, init=list(c.inits), methods=list(c.methods), top=top)
    title = [f"ResNet-50 | {kor} {name} | top-{K} crops by class score (one per group first) | per crop: the strongest "
             f"feature map of {point} ({a.strongest}), {METHOD_LABEL[key0[0]]}-style projection",
             f"occlusion {a.occ_window} px / step {a.occ_stride} px, fill {a.occ_fill} | deletion {a.del_pct:.0%} of "
             f"{a.region}-px regions -> blur | set: {a.split} | head: {h['desc']}"]
    caps = [(f"{t['rank']}. lo {t['cached_log_odds']:.2f} {t['split']}", f"ch {t['channel']} act {t['max']:.3g}") for t in top]
    fname = f"{cid:03d}_{name.replace(' ', '_').replace('/', '_')}"
    add_perturbation(c, rec_, fname, "species", title, u8, geom, cont, box, top, P[key0], occ, tab, caps)
    o = rec_["occlusion"]
    rec_.update(panel=o["panel"], panel_size=o["panel_size"],
                correct=int(sum(s["pred"] == cid for s in o["images"])))
    if c.save_raw:
        d = c.out / METHOD_DIR[key0[0]]
        d.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(d / f"species_{fname}.npz", channels=chans, pos=at, rows=np.array([t["row"] for t in top]),
                            **{f"projection_{m}_{i}_start": v for (m, i), v in P.items()})
        rec_["raw"] = {key0[0]: f"{METHOD_DIR[key0[0]]}/species_{fname}.npz"}
    (c.out / "species" / f"{fname}.json").write_text(json.dumps(rec_, indent=1, ensure_ascii=False), encoding="utf-8")
    return rec_


def do_pair(c, A, B, count=None):
    """Two species side by side at one layer. Channels are chosen from the per-image maxima of the two species:
    both = high for both (z against the whole set), A>B / B>A = the largest standardized difference, and - at the
    last layer, whose spatial mean IS the embedding - head A>B / B>A = the channels that contribute most to
    logit(A) - logit(B) through the trained head. Each row: projections and patches of images of both species."""
    a, net, df, dev, h = c.a, c.net, c.df, c.net.dev, c.head()
    point, rk = c.sp_point, c.ranks[c.sp_point]
    sp, groups = df["species"].to_numpy(), df["group"].to_numpy()
    idx = {s: np.flatnonzero(sp == s) for s in (A, B)}
    if A not in h["cid"] or B not in h["cid"] or min(len(v) for v in idx.values()) == 0:
        print(f"{A} / {B}: no image of one of them in this set - skipped", flush=True)
        return None
    ia, ib = h["cid"][A], h["cid"][B]
    mx = {}
    with torch.inference_mode():
        for s, ii in idx.items():
            vs = []
            for lo in range(0, len(ii), a.batch):
                got = {}
                net.forward(c.loader.x(ii[lo:lo + a.batch]), stop=point,
                            taps={(point, a.act): lambda t: got.__setitem__("v", t.float().flatten(2).max(2).values)})
                vs.append(got["v"].cpu())
            mx[s] = torch.cat(vs).numpy()
    mu, sd = rk["max_mu"], np.maximum(rk["max_sd"], 1e-6)
    mA, mB = mx[A].mean(0), mx[B].mean(0)
    zA, zB = (mA - mu) / sd, (mB - mu) / sd
    dp = (mA - mB) / np.sqrt((mx[A].var(0) + mx[B].var(0)) / 2 + 1e-12)
    n = a.pair_channels
    sets = [("both", np.argsort(-np.minimum(zA, zB))[:n]), ("A>B", np.argsort(-dp)[:n]), ("B>A", np.argsort(dp)[:n])]
    head_view = None
    if point == net.last and a.act == "post":
        views = np.load(VIEWS, mmap_mode="r")
        eA, eB = (np.asarray(views[np.sort(df["row"].to_numpy()[idx[s]]), 0], np.float32).mean(0) for s in (A, B))
        diff = (h["W"][ia] - h["W"][ib]).cpu().numpy()
        cA, cB = diff * eA, -diff * eB  # per-channel share of logit(A) - logit(B) on A images, and of B - A on B images
        bias = float(h["B"][ia] - h["B"][ib])
        sets += [("head A>B", np.argsort(-cA)[:n]), ("head B>A", np.argsort(-cB)[:n])]
        head_view = dict(logit_gap_on_A=float(cA.sum() + bias), logit_gap_on_B=float(cB.sum() - bias),
                         top_A=[[int(i), float(cA[i])] for i in np.argsort(-cA)[:10]],
                         top_B=[[int(i), float(cB[i])] for i in np.argsort(-cB)[:10]],
                         rank_corr_activation_difference_vs_contribution=rank_corr(dp, cA))
    kA, kB = (c.names.get(s) or s for s in (A, B))
    rows, chans, m0, i0 = [], [], c.methods[0], c.inits[0]
    for kind, sel in sets:
        for ch in (int(v) for v in sel):
            pos = sum(([int(idx[s][j]) for j in pick_k(np.arange(len(idx[s])), mx[s][:, ch], groups[idx[s]], a.pair_images)]
                       for s in (A, B)), [])
            u8 = c.loader.u8(pos)
            with torch.inference_mode():
                rec = net.record(to_x(u8, dev), point, a.act)
                amap = rec.tap[:, ch].float()
                at = amap.flatten(1).argmax(1)
                g = net.reverse(rec, net.seed(rec.tap, ch, at, a.target, i0), m0).float().cpu().numpy()
            c.stats["nonfinite"] += int((~np.isfinite(g)).sum())
            cells, at = [], at.cpu().numpy()
            for k in range(len(pos)):
                rf = net.rf_box(point, *divmod(int(at[k]), net.shapes[point][2]))
                vb = view_box(net, point, rf)
                cells += [proj_tile(g[k], proj_scale(g[k], rf if a.target == "neuron" else None), vb), image_tile(u8[k], vb)]
            # a species with fewer images than columns: gray cells
            want = 4 * a.pair_images
            nA = 2 * min(a.pair_images, len(idx[A]))
            blank = np.full((TILE, TILE, 3), 235, np.uint8)
            cells = cells[:nA] + [blank] * (2 * a.pair_images - nA) + cells[nA:]
            cells += [blank] * (want - len(cells))
            rows.append((f"{kind}\nch {ch}  d' {dp[ch]:+.2f}\nz {zA[ch]:.1f} / {zB[ch]:.1f}", cells))
            chans.append(dict(kind=kind, channel=ch, z_A=float(zA[ch]), z_B=float(zB[ch]), d_prime=float(dp[ch]),
                              mean_max_A=float(mA[ch]), mean_max_B=float(mB[ch]),
                              rows_A=[int(df["row"].iloc[p]) for p in pos[:nA // 2]],
                              rows_B=[int(df["row"].iloc[p]) for p in pos[nA // 2:]]))
    cases, oof = [], c.oof()
    if oof is not None:  # held-out predictions of train_crop_backbone.py (G5): which images were taken for the other
        pred = pd.Series(oof["G5_resnet50"].to_numpy(), index=oof["row"].to_numpy())
        z = lambda v, chs: float(((v[:, chs] - mu[chs]) / sd[chs]).mean()) if len(v) else None
        cs = {k: s for k, s in sets}
        for s, own, other in ((A, ia, ib), (B, ib, ia)):
            pr = pred.reindex(df["row"].to_numpy()[idx[s]]).to_numpy()
            for case, m in (("correct", pr == own), ("taken for the other", pr == other)):
                cases.append(dict(species=s, case=case, images=int(m.sum()), z_on_A_channels=z(mx[s][m], cs["A>B"]),
                                  z_on_B_channels=z(mx[s][m], cs["B>A"]), z_on_shared_channels=z(mx[s][m], cs["both"])))
    heads = sum(([f"{nm} projection", f"{nm} image"] for nm in [kA] * a.pair_images + [kB] * a.pair_images), [])
    title = [f"ResNet-50 | {kA} (A) vs {kB} (B) | {point} ({a.act}-ReLU) | {METHOD_LABEL[m0]}-style projection of the "
             f"channel's maximum on each image",
             f"z = mean per-image maximum of the species, in sd of the whole set | d' = standardized difference A - B | "
             f"images: {len(idx[A])} of A, {len(idx[B])} of B | set: {a.split}"]
    im = sheet(title, rows, heads=heads)
    d = c.out / "pairs"
    d.mkdir(parents=True, exist_ok=True)
    fname = f"{ia:03d}_{ib:03d}_{A.replace(' ', '_').replace('/', '_')}__{B.replace(' ', '_').replace('/', '_')}"
    im.save(d / f"{fname}.jpg", quality=88)
    rec_ = dict(kind="pair", id=f"pair_{ia:03d}_{ib:03d}", A=A, B=B, korean_A=c.names.get(A, ""), korean_B=c.names.get(B, ""),
                index_A=int(ia), index_B=int(ib), images_A=int(len(idx[A])), images_B=int(len(idx[B])), confusions=count,
                point=point, act=a.act, split=a.split, signature=c.sig, method=m0, init=i0, target=a.target,
                channels=chans, cases=cases, head_view=head_view, panel=f"pairs/{fname}.jpg", panel_size=list(im.size),
                channels_above_set_mean_both=int(((zA > 1) & (zB > 1)).sum()),
                channels_d_gt_1=int((np.abs(dp) > 1).sum()))
    (d / f"{fname}.json").write_text(json.dumps(rec_, indent=1, ensure_ascii=False), encoding="utf-8")
    return rec_


def overview(out, net, point, act, sel, target, n, seed, chans=None):
    """The paper's Fig. 2 at a glance: n feature maps of one point drawn at random, each as its 3 x 3 top-9
    projections (left) next to the 3 x 3 image patches (right; the whole inputs where the receptive field is larger
    than the image). The tiles are cut from the panels that exist already. -> path, or None without panels."""
    C = net.shapes[point][0]
    which = f"channels {min(chans)}..{max(chans)} as given with --channels" if chans else f"drawn at random (seed {seed})"
    if chans is None:
        chans = sorted(np.random.default_rng(seed).choice(C, min(n, C), replace=False).tolist())
    cell, cols, f = TILE // 2, 4, font(11)
    bw, bh = 6 * cell + 8, 3 * cell + 16
    rows = -(-len(chans) // cols)
    im = Image.new("RGB", (cols * (bw + 14) + 6, 44 + rows * (bh + 8)), (255, 255, 255))
    d, found, kinds = ImageDraw.Draw(im), 0, ""
    for i, ch in enumerate(chans):
        base = feature_base(out, point, act, ch, sel, target)
        if not base.with_suffix(".json").exists():
            continue
        rec = json.loads(base.with_suffix(".json").read_text(encoding="utf-8"))
        panel = Image.open(base.with_suffix(".jpg")).convert("RGB")
        n_proj = 2 if rec["vis_norm"] == "both" else 1  # grids of the panel: projection(s), [patch], input
        kinds = f"{METHOD_LABEL[rec['methods'][0]]} projection | " + \
            ("image patch = receptive field" if rec["receptive_field"] < net.size else "input with the detector box")
        x0, y0 = 10 + (i % cols) * (bw + 14), 44 + (i // cols) * (bh + 8)
        d.text((x0, y0), f"channel {ch}   max {rec['top'][0]['max']:.3g}   "
                         f"{len({t['species'] for t in rec['top']})} species / {len({t['group'] for t in rec['top']})} groups",
               font=f, fill=(0, 0, 0))
        for side, g in enumerate((0, n_proj)):
            gx = 8 + g * (3 * (TILE + GAP) - GAP + 20)
            for k in range(len(rec["top"])):
                x, y = gx + (k % 3) * (TILE + GAP), 46 + 18 + (k // 3) * (TILE + GAP + 28)
                tile = panel.crop((x, y, x + TILE, y + TILE)).resize((cell, cell), Image.BOX)
                im.paste(tile, (x0 + side * (3 * cell + 8) + (k % 3) * cell, y0 + 15 + (k // 3) * cell))
        found += 1
    if not found:
        return None
    d.text((8, 4), f"ResNet-50 | {point} ({act}-ReLU) | {len(chans)} feature maps, {which} | top-9 "
                   f"{'one per group' if sel == 'diverse' else 'by activation'}", font=font(13), fill=(0, 0, 0))
    d.text((8, 24), f"each block: left = {kinds} (same order, row by row)", font=font(13), fill=(70, 70, 70))
    (out / "overview").mkdir(parents=True, exist_ok=True)
    path = out / "overview" / f"{point_name(point, act)}{'_map' if target == 'map' else ''}_{sel}.jpg"
    im.save(path, quality=88)
    return path


# ----------------------------------------------------------------------------------------------- report

PAGE = """<!doctype html><html lang="ko"><meta charset="utf-8">
<meta name="viewport" content="width=device-width"><title>ResNet-50 feature map 반응 패턴</title>
<style>body{font:15px/1.5 system-ui;margin:24px auto;max-width:1560px;padding:0 16px}
article{margin:26px 0;border-top:1px solid #ccc}h2{font-size:18px;margin:10px 0 0}h2 small{font-weight:400;color:#555}
p{margin:2px 0 8px;color:#444}img{max-width:100%;height:auto;display:block;margin:4px 0}#bar{position:sticky;top:0;
background:#fff;padding:8px 0;border-bottom:1px solid #ddd;display:flex;flex-wrap:wrap;gap:8px;align-items:center;z-index:2}
select,input,button{font:inherit;padding:4px 8px}input[type=text]{width:170px}table{border-collapse:collapse;font-size:13px}
td,th{border:1px solid #ddd;padding:2px 7px;text-align:right}td.l,th.l{text-align:left}details{margin:6px 0}
.note li{margin:2px 0}a{color:#0b57d0}.warn{color:#a33}</style>
<h1>ResNet-50 feature map 반응 패턴 (DeconvNet 방식 투영)</h1>
<p>고정된 ResNet-50 안의 <b>feature map(채널) 하나</b>가 어떤 이미지 패턴에 반응하는지 보여 줍니다. 이미지는 <b>어종과 무관하게 그 채널의
activation이 높은 순서</b>로 골랐고, 선택한 activation을 네트워크의 연산을 거꾸로 따라 입력 픽셀까지 되돌려 그렸습니다
(Zeiler &amp; Fergus 2014의 DeconvNet을 ResNet-50에 맞춘 것이며, 논문의 정확한 재현은 아닙니다).
DINOv2 쪽 분석: <a href="../class_patterns/index.html">어종별 반응 패턴</a> · <a href="../feature_patterns/index.html">DINOv2 내부 feature</a>
@@LINKS@@@@OVERVIEW@@</p>
<details class="note"><summary>읽는 법과 한계</summary><ul>
<li><b>번호</b>: layer·block 이름은 torchvision 모듈 이름 그대로입니다(layer3.5 = <code>model.layer3[5]</code>, block은 0부터). 채널 번호와
feature map 위의 (행, 열)도 0부터 셉니다. post-ReLU = ReLU 뒤 값, pre-ReLU = ReLU에 들어가는 값.</li>
<li><b>투영 패널</b>: 회색 = 0, 밝은 쪽 = 양, 어두운 쪽 = 음. R·G·B 값을 그대로 두어 색 차이가 남습니다. 필터·엠보싱 같은 후처리는 없고,
값의 척도만 맞췄습니다(기본: 이미지마다 |값|의 99.9 백분위, "one scale" = 패널 전체 같은 척도).</li>
<li><b>수용영역</b>: 뉴런 하나가 볼 수 있는 입력 범위입니다. 224px보다 작으면 그 범위만 잘라 확대해 보여 주고(논문 Fig. 2 방식),
layer3 뒤쪽·layer4처럼 224px 이상이면 입력 전체를 보여 줍니다. 흰 네모 = 수용영역, 노란 네모 = 검출 박스.</li>
<li><b>순수 순위</b>는 activation이 높은 이미지 그대로, <b>그룹 분산</b>은 촬영 그룹(영상·수족관)마다 가장 높은 1장만 씁니다.</li>
<li><b>DeconvNet / Backprop / Guided BP</b>는 같은 이미지·같은 activation·같은 시작 신호에서 ReLU를 거꾸로 지나는 규칙만 다릅니다.
Backprop은 실제 gradient이고, DeconvNet은 forward에서 꺼져 있던 뉴런도 통과시킵니다. <b>더 선명하다고 더 충실한 설명은 아닙니다.</b></li>
<li><b>occlusion</b>: 입력의 창(기본 42px, 14px 간격, 16×16 위치)을 레터박스 색으로 가렸을 때 그 채널의 activation과 어종 점수가
얼마나 떨어지는지입니다. 채널과 뉴런 위치는 가리기 전 이미지에서 정한 것을 끝까지 고정합니다.</li>
<li><b>deletion</b>: 14px 영역을 중요도 순으로 20%만큼 흐리게 바꿨을 때의 변화입니다. 같은 면적의 무작위 영역(여러 번 반복)·가장 덜 중요한
영역과 비교합니다. 그 교란에 대한 민감도이지, 그 영역만의 독립적인 인과 효과를 증명하지는 않습니다.</li>
<li><b>배경</b>: 검출 박스는 마스크가 아니라서 박스 안에도 물·산호가 들어 있습니다. '박스 안 비율'은 박스 면적 비율과 같이 봐야 합니다.</li>
<li>activation이 높다고 분류에 중요한 것은 아닙니다. 채널 하나가 여러 패턴에 반응할 수 있고, 여기 이미지는 대부분 분류 헤드의 학습 crop입니다
(백본은 ImageNet으로만 학습됐고 이 데이터를 본 적이 없습니다).</li></ul>
<table><tr><th class="l">읽는 위치</th><th>feature map (C×H×W)</th><th>수용영역(px)</th><th>간격(px)</th></tr>@@ARCH@@</table></details>
<div id="bar"><select id="ty"><option value="f">feature map</option><option value="s">어종별 (Fig. 6)</option>
<option value="p">비슷한 어종 쌍</option></select>
<select id="lay"><option value="">모든 layer</option></select><select id="blk"><option value="">모든 block</option></select>
<select id="sel"><option value="">순위 방식 전체</option><option value="pure">순수 순위</option><option value="diverse">그룹 분산</option></select>
<select id="spl"><option value="">모든 split</option></select>
<select id="mth"><option value="">방법 전체</option><option value="deconv">DeconvNet</option><option value="backprop">Backprop</option>
<option value="guided">Guided BP</option><option value="cmp">3가지 비교 있음</option></select>
<input type="text" id="ix" placeholder="채널: 123, 10-40">
<input type="text" id="q" placeholder="어종(한글명·학명) 검색"><input type="text" id="g" placeholder="촬영 그룹 검색">
<select id="sort"><option value="id">layer·채널순</option><option value="mx">최대 activation 큰 순</option>
<option value="z">표준화 최대값(z) 큰 순</option><option value="mk">top-K 평균 activation 큰 순</option>
<option value="of">occlusion: feature 감소 큰 순</option><option value="ol">occlusion: 어종 점수 감소 큰 순</option>
<option value="oc">occlusion: feature↔어종 지도 상관 큰 순</option>
<option value="df">deletion: feature (중요−무작위) 큰 순</option><option value="dc">deletion: 어종 점수 (중요−무작위) 큰 순</option>
<option value="bgl">박스 안 비율 낮은 순 (배경 반응)</option><option value="bgh">박스 안 비율 높은 순</option>
<option value="pad">레터박스 여백에서 최대인 비율 큰 순</option>
<option value="ns">어종 수 적은 순</option><option value="nsd">어종 수 많은 순</option></select>
<label><input type="checkbox" id="ho"> occlusion</label><label><input type="checkbox" id="hd"> deletion</label>
<button id="prev">◀</button><span id="pg"></span><button id="next">▶</button></div>
<p id="count"></p><div id="list"></div>
<script>const D=@@DATA@@,SP=@@SPECIES@@,PER=20;let page=0,view=[];
const $=i=>document.getElementById(i),esc=s=>String(s==null?'':s).replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
const fx=(v,n=2)=>v==null||isNaN(v)?'–':(+v).toFixed(n),pc=v=>v==null||isNaN(v)?'–':(100*v).toFixed(0)+'%',
 sg=v=>v==null||isNaN(v)?'–':(v>=0?'+':'')+(+v).toFixed(2);
const ML={deconv:'DeconvNet',backprop:'Backprop',guided:'Guided BP',occ_feature:'occlusion(feature)',occ_class:'occlusion(어종)'};
const nm=i=>esc(SP[i][1]||SP[i][0]),sci=i=>'<i>'+esc(SP[i][0])+'</i>';
D.forEach(d=>{d.q=(d.t==='f'?d.top.map(t=>SP[t[0]].join(' ')).join(' '):d.t==='s'?SP[d.si].join(' '):SP[d.A].join(' ')+' '+SP[d.B].join(' ')).toLowerCase();
 d.g=d.t==='p'?'':d.top.map(t=>t[1]).join(' ').toLowerCase()});
const uniq=k=>[...new Set(D.map(d=>d[k]).filter(v=>v!=null))];
uniq('L').sort().forEach(v=>$('lay').add(new Option(v,v)));uniq('b').sort((a,b)=>a-b).forEach(v=>$('blk').add(new Option('block '+v,v)));
uniq('sp').sort().forEach(v=>$('spl').add(new Option('split '+v,v)));
if(!D.some(d=>d.t==='f'))$('ty').value=D.some(d=>d.t==='s')?'s':'p';
function idx(txt){const p=txt.split(/[ ,]+/).filter(Boolean).map(s=>s.split('-').map(Number));
 return p.length?i=>p.some(r=>r.length>1?i>=r[0]&&i<=r[1]:i===r[0]):null}
const R=d=>d.del&&d.del.r[d.del.pr];
const KEY={mx:d=>d.mx,z:d=>d.z,mk:d=>d.mk,of:d=>d.occ&&d.occ.f,ol:d=>d.occ&&d.occ.l,oc:d=>d.occ&&d.occ.r,
 df:d=>R(d)&&R(d)[0]-d.del.rnd[0],dc:d=>R(d)&&R(d)[2]-d.del.rnd[2],bgl:d=>d.bg&&d.bg[0]!=null?-d.bg[0]:null,
 bgh:d=>d.bg&&d.bg[0],pad:d=>d.bg&&d.bg[2],ns:d=>d.ns!=null?-d.ns:null,nsd:d=>d.ns};
function apply(){const ty=$('ty').value,L=$('lay').value,b=$('blk').value,s=$('sel').value,sp=$('spl').value,m=$('mth').value,
 q=$('q').value.trim().toLowerCase(),g=$('g').value.trim().toLowerCase(),ix=idx($('ix').value);
 view=D.filter(d=>d.t===ty&&(!L||d.L===L)&&(!b||String(d.b)===b)&&(!s||d.t!=='f'||d.s===s)&&(!sp||d.sp===sp)
  &&(!m||(m==='cmp'?!!d.cmp:(d.ms||[]).includes(m)))&&(!ix||d.t!=='f'||ix(d.c))&&(!q||d.q.includes(q))&&(!g||d.g.includes(g))
  &&(!$('ho').checked||d.occ)&&(!$('hd').checked||d.del));
 const key=KEY[$('sort').value];if(key){view=view.filter(d=>{const v=key(d);return v!=null&&v!==false&&!isNaN(v)});view.sort((x,y)=>key(y)-key(x))}
 page=0;draw()}
function occLine(d){if(!d.occ)return'';const o=d.occ;return `<br>occlusion ${o.win}px / ${o.st}px 간격: feature(${o.ms}) 최대 감소 ${pc(o.f)} · 어종 log-odds 최대 감소 ${fx(o.l)} · 예측이 바뀐 위치 ${o.ch}곳 · 지도 상관 feature↔어종 ${fx(o.r)}, 투영↔feature ${fx(o.pf)}, 투영↔어종 ${fx(o.pc)} · 어종 근거의 박스 안 비율 ${pc(o.ib)} (박스 면적 ${pc(o.ba)})`}
function delLine(d){if(!d.del)return'';const x=d.del;
 return `<br>deletion ${pc(x.pct)} (feature ${x.m}: 상대 감소 / 어종: log-odds 감소) — `+Object.entries(x.r).map(([k,v])=>`${ML[k]||k}: 중요 ${pc(v[0])} / ${sg(v[2])}, 비중요 ${pc(v[1])} / ${sg(v[3])}`).join(' | ')+` | 무작위 ${pc(x.rnd[0])} ± ${pc(x.rnd[1])} / ${sg(x.rnd[2])} ± ${fx(x.rnd[3])}`}
function imgs(d){let h=`<img loading="lazy" width="${d.w}" height="${d.h}" src="${esc(d.p)}">`;
 if(d.cmp)h+=`<img loading="lazy" width="${d.cw}" height="${d.chh}" src="${esc(d.cmp)}">`;
 if(d.occ&&d.occ.p&&d.occ.p!==d.p)h+=`<img loading="lazy" width="${d.occ.w}" height="${d.occ.h}" src="${esc(d.occ.p)}">`;
 if(d.del&&d.del.png)h+=`<img loading="lazy" src="${esc(d.del.png)}">`;return h}
function links(d){const a=[];(d.raw||[]).forEach(r=>a.push(`<a href="${esc(r)}">${esc(r.split('/')[0])} raw(.npz)</a>`));
 if(d.occ&&d.occ.raw)a.push(`<a href="${esc(d.occ.raw)}">occlusion raw(.npz)</a>`);if(d.del)a.push(`<a href="${esc(d.del.csv)}">deletion CSV</a>`);
 if(d.js)a.push(`<a href="${esc(d.js)}">수치(.json)</a>`);return a.length?'<p>'+a.join(' · ')+'</p>':''}
function cardF(d){const K=d.top.length,hc=d.top[0][8]!=null;
 let h=`<article><h2>${esc(d.pt)} · 채널 ${d.c} <small>(${d.a==='pre'?'pre-ReLU':'post-ReLU'} · ${d.s==='diverse'?'그룹 분산':'순수 순위'} top-${K} · split ${esc(d.sp)} · ${d.ms.map(m=>ML[m]).join(', ')} · ${d.tg==='neuron'?'뉴런 1개':'feature map 전체'} · ${d.ini.join('+')} 시작)</small></h2>`;
 h+=`<p>최대 activation ${fx(d.mx)} (z ${fx(d.z,1)}) · top-${K} 평균 ${fx(d.mk)} · 이미지별 최대값의 집합 평균 ${fx(d.mu)} / 표준편차 ${fx(d.sd)} · 어종 ${d.ns}종 · 그룹 ${d.ng}개 · 수용영역 ${d.rf}px`;
 h+=`<br>배경(괄호 = 이미지를 보지 않는 feature의 기대값): activation 중 검출 박스 안 ${pc(d.bg[0])} (${pc(d.bg[6])}), 레터박스 여백 ${pc(d.bg[5])} (${pc(d.bg[7])}) · 최대 위치가 박스 안 ${pc(d.bg[1])} (${pc(d.bg[8])}), 여백 ${pc(d.bg[2])} (${pc(d.bg[9])}) · 켜지는 이미지 ${pc(d.bg[10])}${d.bg[4]!=null?' · top 이미지 투영의 박스 안 비율 '+pc(d.bg[4])+' (박스가 입력에서 차지하는 면적 '+pc(d.bg[11])+')':''}`;
 h+=occLine(d)+delLine(d)+'</p>'+imgs(d);
 h+=`<details><summary>이미지별 수치</summary><table><tr><th>#</th><th class="l">한글명</th><th class="l">학명</th><th class="l">그룹</th><th>split</th><th>최대</th><th>평균</th><th>위치 (행,열)</th><th>박스 안</th>${hc?'<th>logit 기여</th><th>기여 순위</th>':''}</tr>`;
 d.top.forEach((t,i)=>{h+=`<tr><td>${i+1}</td><td class="l">${esc(SP[t[0]][1])}</td><td class="l">${sci(t[0])}</td><td class="l">${esc(t[1])}</td><td>${esc(t[6])}</td><td>${fx(t[2])}</td><td>${fx(t[3],3)}</td><td>${t[4]},${t[5]}</td><td>${pc(t[7])}</td>${hc?`<td>${sg(t[8])}</td><td>${t[9]}</td>`:''}</tr>`});
 return h+'</table>'+links(d)+'</details></article>'}
function cardS(d){let h=`<article><h2>${nm(d.si)} ${sci(d.si)} <small>(${esc(d.pt)} · split ${esc(d.sp)} · crop ${d.n}장 · 그룹 ${d.ng}개 · 표시 ${d.top.length}장 중 정답 ${d.ok}장)</small></h2><p>`;
 h+=(occLine(d)+delLine(d)).replace(/^<br>/,'')+'</p>'+imgs(d);
 h+=`<details><summary>이미지별 수치</summary><table><tr><th>#</th><th class="l">그룹</th><th>split</th><th>log-odds</th><th>가장 강한 채널</th><th>activation</th><th>위치</th><th>예측</th><th>feature 최대 감소</th><th>log-odds 최대 감소</th><th>지도 상관</th></tr>`;
 d.top.forEach((t,i)=>{h+=`<tr><td>${i+1}</td><td class="l">${esc(t[1])}</td><td>${esc(t[2])}</td><td>${fx(t[3])}</td><td>${t[4]}</td><td>${fx(t[5])}</td><td>${t[6]},${t[7]}</td><td class="l">${t[8]===d.si?'정답':'<span class="warn">'+nm(t[8])+'</span>'}</td><td>${pc(t[9])}</td><td>${fx(t[10])}</td><td>${fx(t[11])}</td></tr>`});
 return h+'</table>'+links(d)+'</details></article>'}
function cardP(d){let h=`<article><h2>${nm(d.A)} (A) ↔ ${nm(d.B)} (B) <small>(${sci(d.A)} / ${sci(d.B)} · ${esc(d.pt)} · split ${esc(d.sp)}${d.n!=null?' · 서로 헷갈린 횟수 '+d.n:''})</small></h2>`;
 h+=`<p>이미지 A ${d.na}장, B ${d.nb}장 · 두 종 모두 평소보다 높은 채널(z&gt;1) ${d.both}개 · 차이가 큰 채널(|d'|&gt;1) ${d.dd}개`;
 if(d.hv)h+=`<br>헤드 기준: A 이미지에서 logit(A)−logit(B) = ${sg(d.hv.logit_gap_on_A)}, B 이미지에서 logit(B)−logit(A) = ${sg(d.hv.logit_gap_on_B)} · activation 차이(d')와 logit 기여의 순위 상관 ${fx(d.hv.rank_corr_activation_difference_vs_contribution)}`;
 h+='</p>'+imgs(d)+`<details><summary>채널·오분류 수치</summary><table><tr><th class="l">종류</th><th>채널</th><th>z (A)</th><th>z (B)</th><th>d'</th></tr>`;
 d.ch.forEach(c=>{h+=`<tr><td class="l">${esc(c[0])}</td><td>${c[1]}</td><td>${fx(c[2])}</td><td>${fx(c[3])}</td><td>${sg(c[4])}</td></tr>`});h+='</table>';
 if(d.cs.length){h+=`<table><tr><th class="l">어종</th><th class="l">held-out 예측</th><th>이미지</th><th>A&gt;B 채널 z</th><th>B&gt;A 채널 z</th><th>공통 채널 z</th></tr>`;
  d.cs.forEach(c=>{h+=`<tr><td class="l">${nm(c[0])}</td><td class="l">${c[1]==='correct'?'정답':'상대 종으로 오분류'}</td><td>${c[2]}</td><td>${fx(c[3])}</td><td>${fx(c[4])}</td><td>${fx(c[5])}</td></tr>`});h+='</table>'}
 return h+links(d)+'</details></article>'}
function draw(){const n=Math.max(1,Math.ceil(view.length/PER));page=Math.min(Math.max(page,0),n-1);
 $('count').textContent=`${view.length}개 패널 (이 종류 전체 ${D.filter(d=>d.t===$('ty').value).length}개)`;$('pg').textContent=`${page+1} / ${n}`;
 $('list').innerHTML=view.slice(page*PER,page*PER+PER).map(d=>d.t==='f'?cardF(d):d.t==='s'?cardS(d):cardP(d)).join('')}
['ty','lay','blk','sel','spl','mth','sort','ho','hd'].forEach(i=>$(i).onchange=apply);['ix','q','g'].forEach(i=>$(i).oninput=apply);
$('prev').onclick=()=>{page--;draw();scrollTo(0,0)};$('next').onclick=()=>{page++;draw();scrollTo(0,0)};apply()</script></html>"""


def scan(root):
    """Every record under root and under its split folders -> [(path prefix, record, json path relative to root)]."""
    out = []
    for sub in ("",) + SPLITS:
        base = root / sub if sub else root
        files = sorted(base.glob("conv1/c*.json")) + sorted(base.glob("layer*/block_*/c*.json")) \
            + sorted(base.glob("species/*.json")) + sorted(base.glob("pairs/*.json"))
        out += [(f"{sub}/" if sub else "", json.loads(p.read_text(encoding="utf-8")), p.relative_to(root).as_posix())
                for p in files]
    return out


def write_report(root, net):
    """summary.csv + index.html from every result under `root` (earlier runs and the split folders included)."""
    species, data, rows = {}, [], []
    sid = lambda s, k: species.setdefault((s, k or ""), len(species))
    mean = lambda v: float(np.mean(v)) if len(v) else None
    for pre, r, js in scan(root):
        P = lambda p: pre + p if p else None
        o, dl = r.get("occlusion"), r.get("deletion")
        occ = dict(f=o["feat_max_rel_drop"], l=o["lo_max_drop"], r=o["corr_feat_cls"], pf=o["corr_proj_feat"],
                   pc=o["corr_proj_cls"], ib=o["cls_in_box"], ba=o["box_area"], ch=o["pred_changed"], win=o["window"],
                   st=o["stride"], ms=o["measure"], p=P(o["panel"]), w=o["panel_size"][0], h=o["panel_size"][1],
                   raw=P(o["raw"])) if o else None
        dele = dict(pct=dl["pct"], m=dl["measure"], pr=dl["primary"], png=P(dl.get("plot")), csv=P(dl["csv"]),
                    rnd=[dl["random"][k] for k in ("feat", "feat_sd", "cls", "cls_sd")],
                    r={k: [v["top"]["feat"], v["bottom"]["feat"], v["top"]["cls"], v["bottom"]["cls"]]
                       for k, v in dl["rankings"].items()}) if dl else None
        layer, block = point_parts(r["point"])
        row = dict(kind=r["kind"], id=r["id"], split=r["split"], point=r["point"], layer=layer, block=block, act=r["act"])
        if r["kind"] == "feature":
            top, bg = r["top"], r["background"]
            mx, mk = top[0]["max"], mean([t["max"] for t in top])
            z = (mx - r["max_mean"]) / max(r["max_std"], 1e-12)
            ns, ng = len({t["species"] for t in top}), len({t["group"] for t in top})
            pib = mean([t["proj_in_box"] for t in top if "proj_in_box" in t])
            data.append(dict(
                t="f", id=r["id"], L=layer, b=block, pt=r["point"], a=r["act"], c=r["channel"], s=r["select"],
                sp=r["split"], p=P(r["panel"]), w=r["panel_size"][0], h=r["panel_size"][1], mx=mx, mk=mk, z=z,
                mu=r["max_mean"], sd=r["max_std"], ns=ns, ng=ng, rf=r["receptive_field"], ms=r["methods"],
                tg=r["target"], ini=r["init"], cmp=P(r.get("methods_sheet")), cw=r.get("methods_size", [0, 0])[0],
                chh=r.get("methods_size", [0, 0])[1], occ=occ, **{"del": dele},
                bg=[bg["act_in_box"], bg["max_in_box"], bg["max_in_pad"], bg["box_area"], pib, bg["act_in_pad"],
                    *(bg["chance"][k] for k in CHANCE), bg["live"], mean([t["box_input"] for t in top])],
                raw=[P(v) for v in r.get("raw", {}).values()], js=js,
                top=[[sid(t["species"], t["korean"]), t["group"], t["max"], t["mean"], *t["pos"], t["split"],
                      t["in_box"], t.get("logit_contribution"), t.get("contribution_rank")] for t in top]))
            row.update(channel=r["channel"], select=r["select"], images=len(top), methods="+".join(r["methods"]),
                       target=r["target"], init="+".join(r["init"]), receptive_field=r["receptive_field"],
                       max_activation=mx, mean_top_max=mk, z_max=z, max_mean=r["max_mean"], max_std=r["max_std"],
                       dataset_mean=r["dataset_mean"], dataset_std=r["dataset_std"], n_species=ns, n_groups=ng,
                       top_species=top[0]["species"], top_korean=top[0]["korean"], top_group=top[0]["group"],
                       species="; ".join(dict.fromkeys(t["species"] for t in top)),
                       crop_paths="; ".join(t["crop_path"] for t in top),
                       splits="; ".join(f"{k}:{sum(t['split'] == k for t in top)}" for k in SPLITS),
                       act_in_box=bg["act_in_box"], act_in_pad=bg["act_in_pad"], max_in_box=bg["max_in_box"],
                       max_in_pad=bg["max_in_pad"], live=bg["live"],
                       **{f"chance_{k}": bg["chance"][k] for k in CHANCE}, box_area=bg["box_area"], proj_in_box=pib,
                       top_box_input=mean([t["box_input"] for t in top]),
                       **{f"{m}_{k}": v[k] for m, v in r.get("methods_compared", {}).items() if m in METHOD_DIR
                          for k in ("scale", "half_mass_area", "in_box")},
                       **{f"rank_corr_{k.replace('|', '_')}": v
                          for k, v in r.get("methods_compared", {}).get("rank_corr", {}).items()},
                       logit_contribution=mean([t["logit_contribution"] for t in top if "logit_contribution" in t]))
        elif r["kind"] == "species":
            top, im = r["top"], o["images"]
            data.append(dict(
                t="s", id=r["id"], L=layer, b=block, pt=r["point"], sp=r["split"], si=sid(r["species"], r["korean"]),
                n=r["crops"], ng=r["groups"], ok=r["correct"], ms=r["methods"], p=P(r["panel"]), w=r["panel_size"][0],
                h=r["panel_size"][1], occ=occ, **{"del": dele}, bg=[o["cls_in_box"], None, None, o["box_area"], None],
                raw=[P(v) for v in r.get("raw", {}).values()], js=js,
                top=[[0, t["group"], t["split"], s["lo"], t["channel"], t["max"], *t["pos"],
                      sid(s["pred_species"], korean_cached(s["pred_species"])), s["feat_max_rel_drop"], s["lo_max_drop"],
                      s["corr_feat_cls"]] for t, s in zip(top, im)]))
            row.update(species=r["species"], korean=r["korean"], images=len(top), crops=r["crops"], groups=r["groups"],
                       correct=r["correct"], methods="+".join(r["methods"]), cls_in_box=o["cls_in_box"],
                       box_area=o["box_area"],
                       strongest_channels="; ".join(str(t["channel"]) for t in top))
        else:
            data.append(dict(
                t="p", id=r["id"], L=layer, b=block, pt=r["point"], sp=r["split"], A=sid(r["A"], r["korean_A"]),
                B=sid(r["B"], r["korean_B"]), n=r["confusions"], na=r["images_A"], nb=r["images_B"], ms=[r["method"]],
                both=r["channels_above_set_mean_both"], dd=r["channels_d_gt_1"], hv=r["head_view"], p=P(r["panel"]),
                w=r["panel_size"][0], h=r["panel_size"][1], js=js,
                ch=[[x["kind"], x["channel"], x["z_A"], x["z_B"], x["d_prime"]] for x in r["channels"]],
                cs=[[sid(x["species"], korean_cached(x["species"])), x["case"], x["images"], x["z_on_A_channels"],
                     x["z_on_B_channels"], x["z_on_shared_channels"]] for x in r["cases"]]))
            row.update(species=f"{r['A']} | {r['B']}", korean=f"{r['korean_A']} | {r['korean_B']}",
                       confusions=r["confusions"], images=r["images_A"] + r["images_B"],
                       channels="; ".join(f"{x['kind']}:{x['channel']}" for x in r["channels"]))
        if o:
            row.update({f"occ_{k}": o[k] for k in ("feat_max_rel_drop", "lo_max_drop", "corr_feat_cls", "iou_feat_cls",
                                                   "corr_proj_feat", "corr_proj_cls", "feat_in_box", "cls_in_box",
                                                   "pred_changed")}, occ_window=o["window"], occ_stride=o["stride"],
                       occ_measure=o["measure"])
        if dl:
            row.update(del_pct=dl["pct"], del_measure=dl["measure"], del_random_feat=dl["random"]["feat"],
                       del_random_feat_sd=dl["random"]["feat_sd"], del_random_cls=dl["random"]["cls"],
                       del_random_cls_sd=dl["random"]["cls_sd"])
            for k, v in dl["rankings"].items():
                row.update({f"del_{k}_feat_top": v["top"]["feat"], f"del_{k}_feat_bottom": v["bottom"]["feat"],
                            f"del_{k}_cls_top": v["top"]["cls"], f"del_{k}_cls_bottom": v["bottom"]["cls"]})
        row["panel"] = pre + r["panel"]
        rows.append(row)
    pd.DataFrame(rows).round(5).to_csv(root / "summary.csv", index=False, encoding="utf-8-sig")
    d = net.describe()
    arch = "".join(f"<tr><td class='l'>{html.escape(p)}{' (stage 출력)' if p in d['stage_output'].values() else ''}</td>"
                   f"<td>{' × '.join(map(str, v['shape']))}</td><td>{v['receptive_field']}</td><td>{v['stride']}</td></tr>"
                   for p, v in d["points"].items())
    cmp_dir = root / "backbone_comparison"
    links = "".join(f' · <a href="backbone_comparison/{f}">{t}</a>' for f, t in
                    (("comparison.txt", "DINOv2 ↔ ResNet-50 분류 성능 비교"), ("confusion_G5.png", "혼동 행렬"))
                    if (cmp_dir / f).exists())
    sheets = [(p.relative_to(root).as_posix(), f"{sub + ' ' if sub else ''}{p.stem.replace('_', ' ')}")
              for sub in ("",) + SPLITS for p in sorted((root / sub / "overview").glob("*.jpg"))]
    ov = "<br>한눈에 보기 (layer마다 무작위로 뽑은 feature map, 논문 Fig. 2 방식): " + " · ".join(
        f'<a href="{html.escape(h)}">{html.escape(t)}</a>' for h, t in sheets) if sheets else ""
    dump = lambda v: json.dumps(v, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/").replace("NaN", "null")
    page = PAGE.replace("@@DATA@@", dump(compact(data))).replace("@@SPECIES@@", dump([list(k) for k in species])) \
        .replace("@@ARCH@@", arch).replace("@@LINKS@@", links).replace("@@OVERVIEW@@", ov)
    (root / "index.html").write_text(page, encoding="utf-8")
    return len(rows)


_korean = {}


def korean_cached(species):
    if not _korean:
        _korean.update(korean_names())
    return _korean.get(species, "")


# ----------------------------------------------------------------------------------------------- run

CONVENTIONS = dict(
    layers="conv1 = the stem (conv1 -> bn1 -> ReLU, before the max pooling); layer1..layer4 = torchvision stages",
    blocks="ZERO-based Bottleneck index as in torchvision: layer3.5 = model.layer3[5]; the last block of a stage is "
           "the stage output",
    channels="zero-based index of the feature map (channel dimension of the tensor)",
    position="(row, col) zero-based on the feature map, flat index = row * width + col; the neuron's centre is at "
             "input pixel (row * stride, col * stride)",
    act="post = after the ReLU, pre = the ReLU's input (conv1: bn1 output; a block: bn3 output + skip)",
    pure="top-K images by max-over-positions activation",
    diverse="best image of each group, top-K groups (explain_classes.pick)",
    projection="signed, per unit of input pixel value in [0, 1]; ReLU rule per method, see resnet_deconv.py",
    relevance="|projection| summed over RGB, mean per region (14 px by default), letterbox regions excluded, "
              "descending, ties in random order",
    input="fish_crop.classifier_input(crop, box) -> [0, 1] -> ImageNet normalization (as explain_classes.py)",
    splits="val = iNat fold 0, test = iNat fold 1 of train_crop_classifier's StratifiedGroupKFold, train = the rest")


def fingerprint(net):
    h = hashlib.sha1()
    for t in net.model.state_dict().values():  # parameters and buffers: BatchNorm running statistics included
        h.update(t.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def hooks_left(net):
    return sum(len(m._forward_hooks) + len(m._forward_pre_hooks) + len(m._backward_hooks) for m in net.model.modules())


def confused_pairs(root, n):
    """The n species pairs the ResNet-50 head confuses most on held-out units (train_crop_backbone.py, G5)."""
    f = root / "backbone_comparison" / "confusion_pairs.csv"
    if not f.exists():
        raise SystemExit(f"--pairs needs {f} (python train_crop_backbone.py)")
    t = pd.read_csv(f)
    t = t[(t["protocol"] == "G5") & (t["backbone"] == KEY)]
    t = t.assign(pair=[" | ".join(sorted(v)) for v in zip(t["true"], t["pred"])])  # A taken for B + B taken for A
    cnt = t.groupby("pair")["count"].sum().sort_values(ascending=False, kind="stable")
    return [(*k.split(" | "), int(v)) for k, v in cnt.head(n).items()]


def exact_float32():
    """On RTX GPUs cuDNN runs float32 convolutions in TF32 unless told otherwise (PyTorch's default): about 1e-3
    relative error, and a value then depends on the batch it was computed in. This analysis compares values between
    passes (ranked score / recomputed map, occluded / untouched neuron), so it runs in true float32."""
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False


def split_agreement(a, root, net):
    """Do the same feature maps respond to the same species in photos the head never saw, taken in other aquaria?
    Per stage output, from the ranking caches of --split train / val / test: a species' profile = the mean per-image
    maximum of every channel over its images, in sd of the train set, minus the mean profile of the compared species
    of that split (what all of them share - photo style, water - is thereby removed). For species with at least
    --min-images images on both sides: correlation of the train profile with the val / test profile of the same
    species, with those of the other species, and how often the own species is the best match."""
    points, names = ["conv1", *net.stage_out.values()], sorted(pd.read_csv(WORK / "samples.csv", usecols=["species"])["species"].unique())
    kor, ranks = korean_names(), {}
    for sp in SPLITS:
        df, sig = load_samples(SimpleNamespace(**{**vars(a), "split": sp, "source": None, "max_images": 0}))
        for p in points:
            f = root / sp / "cache" / f"rank_{sig}_{point_name(p, a.act)}.npz"
            if not f.exists():
                raise SystemExit(f"--compare-splits: no rankings of {p} for split {sp} (run --split {sp} --layers all)")
            ranks[sp, p] = dict(np.load(f))
    rows, per = [], []
    for p in points:
        tr = ranks["train", p]
        mu, sd, C = tr["max_mu"], np.maximum(tr["max_sd"], 1e-6), len(tr["max_mu"])
        k = max(1, C // 20)
        for sp in ("val", "test"):
            o = ranks[sp, p]
            both = np.flatnonzero((tr["cls_n"] >= a.min_images) & (o["cls_n"] >= a.min_images))
            A, B = ((v["cls_mean"][both] - mu) / sd for v in (tr, o))
            A, B = A - A.mean(0), B - B.mean(0)
            corr = np.corrcoef(A, B)[:len(both), len(both):]  # [train species, val / test species]
            same = np.diag(corr)
            other = (corr.sum(0) - same) / (len(both) - 1)
            best = corr.argmax(0)
            top = [len(set(np.argsort(-A[i])[:k]) & set(np.argsort(-B[i])[:k])) / k for i in range(len(both))]
            rows.append(dict(point=p, split=sp, species=len(both), channels=C, images_train=int(tr["cls_n"][both].sum()),
                             images_split=int(o["cls_n"][both].sum()), corr_same_species=float(np.median(same)),
                             corr_other_species=float(np.median(other)),
                             own_species_is_best_match=float((best == np.arange(len(both))).mean()),
                             chance_best_match=1 / len(both), top_channels=k, top_channel_overlap=float(np.mean(top)),
                             chance_overlap=k / C, corr_of_channel_means=float(np.corrcoef(mu, o["max_mu"])[0, 1])))
            per += [dict(point=p, split=sp, species=names[c], korean=kor.get(names[c], ""), images_train=int(tr["cls_n"][c]),
                         images_split=int(o["cls_n"][c]), corr_same=float(same[i]), corr_other=float(other[i]),
                         best_match=names[both[best[i]]], top_channel_overlap=float(top[i])) for i, c in enumerate(both)]
    t = pd.DataFrame(rows)
    t.round(4).to_csv(root / "generalization.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(per).round(4).to_csv(root / "generalization_species.csv", index=False, encoding="utf-8-sig")
    print(t.round(3).to_string(index=False))
    print(f"-> {root / 'generalization.csv'}, {root / 'generalization_species.csv'}")
    return t


def run(a, root, net=None):
    """One invocation: rankings -> feature panels -> species panels -> pairs -> checks -> report."""
    exact_float32()
    t0, timing = time.time(), {}
    out = root if a.split == "all" else root / a.split
    out.mkdir(parents=True, exist_ok=True)
    dev = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device)
    torch.manual_seed(a.seed)
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    net = net or Net(dev)
    if a.compare_splits:
        split_agreement(a, root, net)
    if a.report_only or a.compare_splits:
        print(f"report: {write_report(root, net)} panels -> {root / 'index.html'}")
        return {}
    pairs = [tuple(p) + (None,) for p in (a.pair or [])] + (confused_pairs(root, a.pairs) if a.pairs else [])
    feature_mode = bool(a.layers) or not (a.species or pairs)
    layers = ["conv1", *STAGES] if not a.layers or "all" in a.layers else a.layers
    points = []
    for L in layers:
        if L == "conv1":
            points.append(L)
            continue
        nb = len(net.stages[L])
        bl = [nb - 1] if not a.blocks else list(range(nb)) if a.blocks == ["all"] else \
            parse_ints(a.blocks, 0, nb - 1, f"{L} block")
        points += [f"{L}.{b}" for b in bl]
    points = sorted(dict.fromkeys(points), key=net.order.get)
    sp_point = points[-1] if a.layers else net.last  # species / pairs: the deepest requested point
    if not feature_mode:
        points = []
    methods = ["deconv", "backprop", "guided"] if a.method == "all" else [a.method]
    inits = ("activation", "unit") if a.init == "both" else (a.init,)
    if (a.occlusion or a.deletion) and feature_mode and not a.channels and not a.allow_all:
        raise SystemExit("--occlusion / --deletion run for the channels named with --channels "
                         "(add --allow-all to run them for every channel)")
    if net.size % a.region:
        raise SystemExit(f"--region {a.region}: must divide the input size {net.size}")
    if a.occ_window < a.occ_stride or (a.occ_window - a.occ_stride) % 2:
        raise SystemExit("--occ-window must be --occ-stride plus an even number of pixels (windows are centred on cells)")
    position = None
    if a.position:
        try:
            position = tuple(int(v) for v in a.position.split(","))
            assert len(position) == 2 and min(position) >= 0
        except (ValueError, AssertionError):
            raise SystemExit(f"--position {a.position}: expected 'row,col' (zero-based)")
    fracs = sorted({round(float(v), 4) for v in [a.del_pct, *(a.del_curve or [])]})
    if not all(0 < f < 1 for f in fracs):
        raise SystemExit("--del-pct / --del-curve: fractions between 0 and 1")
    df, sig = load_samples(a)
    n_cls = int(pd.read_csv(WORK / "samples.csv", usecols=["species"])["species"].nunique())
    image_set = f"{len(df)} images ({a.split}{', ' + '+'.join(a.source) if a.source else ''})"
    print(f"{image_set}, {df['group'].nunique()} groups, {df['species'].nunique()} species | signature {sig} | "
          f"{len(points)} points | {dev}", flush=True)
    cfg_path = out / "config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else {}
    if cfg.get("signature", sig) != sig and any(out.glob("layer*")):  # a channel has one panel per folder
        raise SystemExit(f"{out} holds the results of another image set ({cfg.get('image_set')}): "
                         f"give this one its own folder with --out")
    head, oof = {}, {}

    def get_head():
        if not head:
            head.update(load_head(a, dev, root))
        return head

    def get_oof():
        f = root / "backbone_comparison" / "oof_predictions.csv"
        if "t" not in oof:
            oof["t"] = pd.read_csv(f, usecols=["row", "G5_resnet50"]) if f.exists() else None
        return oof["t"]

    need_occ = a.occlusion or bool(a.species)
    wins, G = occ_windows(net.size, a.occ_window, a.occ_stride, dev) if need_occ else (None, 0)
    c = SimpleNamespace(
        a=a, out=out, root=root, net=net, df=df, sig=sig, names=korean_names(), loader=Loader(df, dev),
        methods=methods, inits=inits, position=position, sp_point=sp_point, head=get_head, oof=get_oof,
        head_ok=(CLS / "head.pt").exists() and VIEWS.exists(), do_occ=a.occlusion, do_del=a.deletion, wins=wins, G=G,
        mi=MEASURES.index(a.occ_measure or ("neuron" if a.target == "neuron" else "sum")), fracs=fracs,
        save_raw=a.save_raw if a.save_raw is not None else bool(a.channels) or not feature_mode,
        stats=dict(max_map_deviation=0.0, nonfinite=0, rf_leak=0.0))
    if (need_occ or a.deletion or pairs) and not c.head_ok:
        raise SystemExit(f"no ResNet-50 head ({CLS / 'head.pt'}): run train_crop_backbone.py first")

    fp0 = fingerprint(net)
    probe = c.loader.x(list(range(min(16, len(df)))))
    with torch.inference_mode():
        emb0 = net.forward(probe)

    t = time.time()
    need = list(points)
    if (a.species and a.strongest == "z" or pairs) and sp_point not in need:
        need.append(sp_point)
    c.ranks = ensure_ranks(net, df, sig, sorted(need, key=net.order.get), a.act, max(a.top_k, 16), a, out, n_cls) \
        if need else {}
    timing["pass1_ranking_s"] = round(time.time() - t, 1)

    def done(point, ch, sel):  # --resume: this channel already has everything this run would produce
        p = feature_base(out, point, a.act, ch, sel, a.target).with_suffix(".json")
        if not (a.resume and p.exists()):
            return False
        old = json.loads(p.read_text(encoding="utf-8"))
        return (old["signature"] == sig and old["top_k"] == a.top_k and set(methods) <= set(old["methods"])
                and list(inits) == old["init"] and old["target"] == a.target
                and (not a.occlusion or "occlusion" in old) and (not a.deletion or "deletion" in old))

    sels = ["pure", "diverse"] if a.select == "both" else [a.select]
    jobs, n_all = [], 0
    for point in points:
        C = net.shapes[point][0]
        chans = list(range(C)) if not a.channels or a.channels == ["all"] else \
            parse_ints(a.channels, 0, C - 1, f"{point} channel index")
        for sel in sels:
            n_all += len(chans)
            jobs += [(point, ch, sel) for ch in chans if not done(point, ch, sel)]
    if n_all > len(jobs):
        print(f"--resume: {n_all - len(jobs)} panels already done", flush=True)
    if jobs:
        t = time.time()
        workers = ThreadPoolExecutor(min(8, os.cpu_count() or 4))
        bar = tqdm(total=len(jobs), desc="pass 2: feature panels", unit="ch")
        for k0 in range(0, len(jobs), 32):
            chunk, pending = jobs[k0:k0 + 32], []
            want = [c.ranks[p][f"{'div' if s == 'diverse' else 'pure'}_img"][:a.top_k, ch] for p, ch, s in chunk]
            want = np.unique(np.concatenate(want))
            c.loader.need(want[want >= 0])  # decoded once, on every core
            for point, ch, sel in chunk:
                res = do_feature(c, point, ch, sel)
                if res is None:
                    bar.update(1)
                elif res[1]:  # occlusion / deletion were computed: finish here
                    res[0]()
                    bar.update(1)
                else:  # drawing and writing in parallel
                    pending.append(workers.submit(res[0]))
                    pending[-1].add_done_callback(lambda _: bar.update(1))
            for fu in pending:
                fu.result()
        workers.shutdown()
        bar.close()
        timing["pass2_panels_s"] = round(time.time() - t, 1)

    if a.overview and feature_mode:  # the requested channels when --channels names them, else a random draw
        pick_ch = lambda p: None if not a.channels or a.channels == ["all"] else \
            parse_ints(a.channels, 0, net.shapes[p][0] - 1, "channel")[:a.overview]
        made = [overview(out, net, p, a.act, s, a.target, a.overview, a.seed, pick_ch(p)) for p in points for s in sels]
        print(f"overview sheets: {sum(v is not None for v in made)} -> {out / 'overview'}", flush=True)

    species_drawn = 0  # panels made by this run (a resumed run skips the finished ones)
    if a.species:
        t = time.time()
        (out / "species").mkdir(parents=True, exist_ok=True)
        names = sorted(df["species"].unique()) if a.species == ["all"] else a.species
        for name in tqdm(names, desc="species (Fig. 6)", unit="sp"):
            cid = get_head()["cid"].get(name)
            f = out / "species" / f"{cid:03d}_{name.replace(' ', '_').replace('/', '_')}.json" if cid is not None else None
            if a.resume and f is not None and f.exists() and json.loads(f.read_text(encoding="utf-8"))["signature"] == sig:
                continue
            do_species(c, name)
            species_drawn += 1
        timing["species_s"] = round(time.time() - t, 1)
    if pairs:
        t = time.time()
        for A, B, count in tqdm(pairs, desc="species pairs", unit="pair"):
            do_pair(c, A, B, count)
        timing["pairs_s"] = round(time.time() - t, 1)

    # nothing may have changed: the weights and BatchNorm statistics, and the embedding of the same images
    stats = c.stats
    with torch.inference_mode():
        stats["embedding_change"] = float((net.forward(probe) - emb0).abs().max())
        stats["model_forward_error"] = float((net.model((probe - net.mean) / net.std) - emb0).abs().max())
    stats["weights_unchanged"] = fingerprint(net) == fp0
    stats["no_parameter_requires_grad"] = not any(p.requires_grad for p in net.model.parameters())
    stats["eval_mode"] = not any(m.training for m in net.model.modules())
    stats["hooks_left"] = hooks_left(net)
    if not stats["weights_unchanged"] or stats["embedding_change"] > 1e-5 or stats["hooks_left"]:
        raise SystemExit(f"the model changed during the analysis: {stats}")
    n_panels = write_report(root, net)
    timing["total_s"] = round(time.time() - t0, 1)
    if dev.type == "cuda":
        timing["gpu_peak_allocated_mb"] = round(torch.cuda.max_memory_allocated() / 2 ** 20)
        timing["gpu"] = torch.cuda.get_device_name(0)
    if cfg_path.exists():
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    cfg.update(signature=sig, image_set=image_set, architecture=net.describe(), conventions=CONVENTIONS)
    cfg["runs"] = (cfg.get("runs", []) + [dict(
        at=datetime.now().astimezone().isoformat(timespec="seconds"),
        args={k: (str(v) if isinstance(v, Path) else v) for k, v in vars(a).items()}, signature=sig, images=len(df),
        groups=int(df["group"].nunique()), species=int(df["species"].nunique()), points=points,
        feature_panels=len(jobs), species_panels=species_drawn, pairs=len(pairs), timing=timing,
        checks=stats)])[-40:]
    cfg_path.write_text(json.dumps(cfg, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    print(f"\n{len(jobs)} feature panels, {n_panels} panels in the report | max |map max - ranked score| "
          f"{stats['max_map_deviation']:.2e} | non-finite projection values {stats['nonfinite']} | projection outside "
          f"the receptive field {stats['rf_leak']:.1e} | weights unchanged: {stats['weights_unchanged']} | "
          f"embedding change {stats['embedding_change']:.1e} | hooks left {stats['hooks_left']}")
    print("timing:", json.dumps(timing))
    print(f"report: {root / 'index.html'}")
    return dict(stats=stats, timing=timing, ranks=c.ranks, df=df, sig=sig, head=head)


# ----------------------------------------------------------------------------------------------- self test

def snapshot(paths):
    """{file: sha1} of the files and {file: (size, modification time)} of everything under the directories."""
    out = {}
    for p in paths:
        if p.is_dir():
            out.update({q: (q.stat().st_size, q.stat().st_mtime_ns) for q in p.rglob("*") if q.is_file()})
        elif p.exists():
            h = hashlib.sha1()
            with open(p, "rb") as f:
                for part in iter(lambda: f.read(1 << 22), b""):
                    h.update(part)
            out[p] = h.hexdigest()
    return out


def selftest(a):
    """Acceptance checks: the reverse operators on small examples against torch.autograd, then the whole pipeline on
    a small subset of the real crops. Everything is written under <out>/selftest."""
    import explain_classes as ec
    import resnet_deconv as rd
    from backbones import load_backbone
    from explain_features import val_mask
    from train_crop_backbone import inat_folds

    out = a.out / "selftest"
    if (out / "selftest.json").exists() or (out / "config.json").exists():
        shutil.rmtree(out)  # an earlier self test: this one starts empty (its crops may no longer be the same set)
    out.mkdir(parents=True, exist_ok=True)
    base = ROOT / "output" / "classifier" / "dinov2_vits14_crop"
    guard = [ROOT / f for f in ("explain_classes.py", "explain_features.py", "fish_crop.py", "eval_pipeline.py")] \
        + [WORK / f for f in ("samples.csv", "views.npy", "eval.json")] \
        + [base / f for f in ("head.pt", "head_full.pt", "labels.json", "config.json")] \
        + [CLS / "head.pt", CLS / "labels.json", VIEWS, ROOT / "output" / "class_patterns", ROOT / "output" / "feature_patterns"]
    before = snapshot(guard)
    checks = []

    def check(name, ok, detail=""):
        checks.append(dict(check=name, ok=bool(ok), detail=str(detail)))
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail != "" else ""), flush=True)

    dev = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device)
    exact_float32()
    f64, gen = torch.float64, torch.Generator().manual_seed(0)
    rnd = lambda *shape: torch.randn(*shape, dtype=f64, generator=gen)
    rel = lambda got, ref: float((got - ref).abs().max() / ref.abs().max().clamp_min(1e-300))

    print("reverse operators on small examples (float64)")
    conv = torch.nn.Conv2d(1, 1, (1, 2), bias=False).double().requires_grad_(False)
    conv.weight.copy_(torch.tensor([-1.0, 1.0], dtype=f64).view(1, 1, 1, 2))
    x = torch.tensor([1.0, 3.0, 6.0], dtype=f64).view(1, 1, 1, 3)
    y = nnf.conv2d(x, conv.weight)
    back = rd.conv_t(y, conv, x.shape)
    check("worked example: [1, 3, 6] * [-1, 1] = [2, 3]; transposed convolution of [2, 3] = [-2, -1, 3]",
          y.flatten().tolist() == [2.0, 3.0] and back.flatten().tolist() == [-2.0, -1.0, 3.0],
          f"forward {y.flatten().tolist()}, transposed {back.flatten().tolist()}")
    worst, same_shape, cases = 0.0, True, [  # in, out, kernel, stride, padding, dilation, groups, height
        (3, 8, 7, 2, 3, 1, 1, 32), (3, 8, 7, 2, 3, 1, 1, 31), (4, 6, 3, 2, 1, 1, 1, 14), (4, 6, 3, 2, 1, 1, 1, 15),
        (4, 8, 1, 2, 0, 1, 1, 14), (4, 8, 1, 2, 0, 1, 1, 15), (4, 8, 3, 1, 2, 2, 2, 9), (6, 6, 3, 2, 1, 1, 3, 10)]
    for ci, co, k, s, p, d, groups, size in cases:
        conv = torch.nn.Conv2d(ci, co, k, s, p, d, groups, bias=False).double().requires_grad_(False)
        xi = rnd(2, ci, size, size + 3).requires_grad_(True)
        yo = conv(xi)
        g = rnd(*yo.shape)
        (ref,) = torch.autograd.grad((yo * g).sum(), xi)
        mine = rd.conv_t(g, conv, xi.shape)
        same_shape &= mine.shape == xi.shape
        worst = max(worst, rel(mine, ref))
    check("transposed convolution = autograd of the convolution (7x7 / 3x3 / 1x1, stride 2, padding, dilation, groups; "
          "even and odd sizes, i.e. with and without output_padding); its output has the convolution's input shape",
          worst < 1e-12 and same_shape, f"{len(cases)} layers, largest relative difference {worst:.1e}")
    bn = torch.nn.BatchNorm2d(5).double().eval().requires_grad_(False)
    for t, v in ((bn.weight, rnd(5)), (bn.bias, rnd(5)), (bn.running_mean, rnd(5)), (bn.running_var, rnd(5).abs() + 0.1)):
        t.copy_(v)
    xi, g = rnd(2, 5, 4, 6).requires_grad_(True), rnd(2, 5, 4, 6)
    (ref,) = torch.autograd.grad((bn(xi) * g).sum(), xi)
    err = rel(rd.bn_t(g, bn), ref)
    check("BatchNorm reverse g * gamma / sqrt(running_var + eps) = autograd of eval-mode BatchNorm", err < 1e-12,
          f"relative difference {err:.1e}; scales of this example {[round(float(v), 2) for v in bn.weight / (bn.running_var + bn.eps).sqrt()]}")
    xi = torch.zeros(1, 1, 5, 5, dtype=f64)
    xi[0, 0, 1, 1] = 1  # the maximum of the four 3 x 3 windows that overlap on it
    yo, idx = nnf.max_pool2d(xi, 3, 2, 1, return_indices=True)
    one = rd.unpool(torch.ones_like(yo), idx, xi.shape)
    xi = rnd(2, 3, 11, 12).requires_grad_(True)
    yo, idx = nnf.max_pool2d(xi, 3, 2, 1, return_indices=True)
    g = rnd(*yo.shape)
    (ref,) = torch.autograd.grad((yo * g).sum(), xi)
    mine = rd.unpool(g, idx, xi.shape)
    shared = int((rd.unpool(torch.ones_like(g), idx, xi.shape) > 1).sum())
    check("max unpooling, overlapping 3x3 / stride-2 windows: signals that share a switch are added (= the gradient of "
          "max pooling), the input size is restored",
          float(one[0, 0, 1, 1]) == 4 and float(one.sum()) == 9 and mine.shape == xi.shape and rel(mine, ref) < 1e-12
          and shared > 0, f"one maximum shared by 4 windows receives {float(one[0, 0, 1, 1]):g} of 9 unit signals; random "
                          f"example: {shared} positions are the switch of several windows, difference {rel(mine, ref):.1e}")
    g, fwd = torch.tensor([-2.0, -1.0, 3.0, 4.0]), torch.tensor([1.0, -1.0, -1.0, 2.0])
    want = dict(backprop=[-2.0, 0.0, 0.0, 4.0], deconv=[0.0, 0.0, 3.0, 4.0], guided=[0.0, 0.0, 0.0, 4.0])
    got = {r: rd.relu_rule(g, fwd > 0, r).tolist() for r in RULES}
    xr = fwd.clone().requires_grad_(True)
    auto = {r: torch.autograd.grad((rd.RuleReLU.apply(xr, r) * g).sum(), xr)[0].tolist() for r in RULES}
    check("backward ReLU rules on signal [-2, -1, 3, 4] with forward input [1, -1, -1, 2]: backprop [-2, 0, 0, 4], "
          "deconv [0, 0, 3, 4], guided [0, 0, 0, 4]", got == want and auto == want, f"{got}")

    print("architecture (real crops)")
    net = Net(dev)
    m, fp0 = net.model, fingerprint(net)
    sub = SimpleNamespace(**{**vars(a), **dict(
        max_images=a.max_images or 600, split="all", source=None, layers=["all"], blocks=None, channels=["5", "37"],
        position=None, act="post", method="all", target="neuron", init="both", vis_norm="both", top_k=9, select="both",
        occlusion=True, occ_window=42, occ_stride=14, occ_fill="mean", occ_measure=None, deletion=True, del_pct=0.2,
        del_curve=[0.1, 0.4], region=14, species=None, pairs=0, pair=None, save_raw=True, allow_all=False, fresh=True,
        resume=False, report_only=False, selftest=False, overview=12, compare_splits=False)})
    df, sig = load_samples(sub)
    two = df["species"].value_counts().index[:2].tolist()
    sub.species, sub.pair = two[:1], [two]
    loader = Loader(df, dev)
    x = loader.x(np.linspace(0, len(df) - 1, 8).astype(int).tolist())
    d = net.describe()
    want = {"conv1": (64, 112, 112), "layer1.2": (256, 56, 56), "layer2.3": (512, 28, 28), "layer3.5": (1024, 14, 14),
            "layer4.2": (2048, 7, 7)}
    check("feature maps of a 224 px input (from a real forward pass): conv1 64x112x112, layer1 256x56x56, layer2 "
          "512x28x28, layer3 1024x14x14, layer4 2048x7x7; embedding 2048",
          all(net.shapes[p] == s for p, s in want.items()) and net.dim == 2048
          and list(net.stage_out.values()) == list(want)[1:],
          f"{d['parameters']:,} parameters, {d['buffers']:,} buffer values, Bottleneck blocks {d['blocks']}")
    got, mine, hooks = {}, {}, []

    def keep(name):  # cloned at once: the stem's ReLU works in place on the very tensor bn1 returned
        return lambda mod, i, o: got.__setitem__(name, o.detach().clone())

    def module(point):
        return m.relu if point == "conv1" else getattr(m, point_parts(point)[0])[point_parts(point)[1]]

    hooks += [m.bn1.register_forward_hook(keep("conv1/pre")), m.maxpool.register_forward_hook(keep("pool"))]
    hooks += [module(p).register_forward_hook(keep(f"{p}/post")) for p in net.points]
    with torch.inference_mode():
        ref = m((x - net.mean) / net.std)
        n_hooks = hooks_left(net)
        for h in hooks:
            h.remove()
        emb = net.forward(x, taps={(p, act): (lambda t, k=f"{p}/{act}": mine.__setitem__(k, t))
                                   for p in net.points for act in ("post", "pre")})
        worst = max(float((mine[k] - v).abs().max()) for k, v in got.items() if k != "pool")
        pre_ok = all(torch.equal(mine[f"{p}/pre"].clamp_min(0), mine[f"{p}/post"]) for p in net.points)
        steps, t_ = [], {}
        net.forward(x, stop="layer1.0", taps={("conv1", "post"): lambda t: t_.__setitem__("a", t)}, rec=steps)
        st, a1, mp = steps[0], t_["a"], m.maxpool
        pooled = a1.flatten(2).gather(2, st["pool_idx"].flatten(2)).view_as(st["pool_idx"])
        pool_ref = nnf.max_pool2d(a1, mp.kernel_size, mp.stride, mp.padding)
        back = rd.unpool(torch.ones_like(pooled), st["pool_idx"], st["pool_in"])
        alone = float((net.forward(x[3:4]) - emb[3:4]).abs().max())
    check("the taps of the explicit forward pass read what forward hooks on the torchvision modules read (bn1, relu, "
          "maxpool, all 16 Bottlenecks); pre-ReLU taps are the ReLU's input; the hooks are removed afterwards",
          worst < 1e-3 and pre_ok and float((emb - ref).abs().max()) < 1e-3 and n_hooks == len(hooks) == 19
          and hooks_left(net) == 0 and float((pool_ref - got["pool"]).abs().max()) < 1e-3,
          f"{len(got)} hooked tensors, largest difference {worst:.1e}, embedding {float((emb - ref).abs().max()):.1e}, "
          f"hooks left {hooks_left(net)}")
    check("max pooling switches: the recorded index of every window points at its maximum; unpooling restores "
          "64x112x112 and keeps every signal",
          torch.equal(pooled, pool_ref) and tuple(back.shape) == tuple(a1.shape) == (8, 64, 112, 112)
          and float(back.sum()) == pooled.numel(),
          f"{float((back > 1).float().mean()):.1%} of the positions are the switch of several windows; "
          f"{float((pooled == 0).float().mean()):.1%} of the windows are all zero (their switch is their first position)")
    check("a feature value does not depend on the other images of the batch (BatchNorm uses its running statistics)",
          alone < 1e-3, f"largest embedding difference {alone:.1e}")

    print("reverse pass against torch.autograd (float64 copy of the network, real crops)")
    net64 = Net(dev, dtype=f64)
    x64 = x[:3].double()
    err, both = 0.0, True
    for point in ("layer1.1", "layer2.0"):  # identity skip / 1x1 stride-2 projection skip
        L, b = point_parts(point)
        blk, prev, inp = net64.stages[L][b], net64.points[net64.order[point] - 1], {}
        with torch.inference_mode():
            r = net64.record(x64, point)
            net64.forward(x64, stop=prev, taps={(prev, "post"): lambda t: inp.__setitem__("h", t)})
        h = inp["h"].clone().requires_grad_(True)  # a clone made outside inference mode may enter a graph
        o = blk(h)  # the torchvision module itself
        seed = rnd(*o.shape).to(dev)
        (ref,) = torch.autograd.grad((o * seed).sum(), h)
        main = lambda t: blk.bn3(blk.conv3(nnf.relu(blk.bn2(blk.conv2(nnf.relu(blk.bn1(blk.conv1(t))))))))
        skip = lambda t: t if blk.downsample is None else blk.downsample(t)
        (g_main,) = torch.autograd.grad((nnf.relu(main(h) + skip(h).detach()) * seed).sum(), h)
        (g_skip,) = torch.autograd.grad((nnf.relu(main(h).detach() + skip(h)) * seed).sum(), h)
        with torch.inference_mode():
            mine_ = net64.reverse(SimpleNamespace(steps=[r.steps[-1]], act="post"), seed, "backprop")
        err = max(err, rel(mine_, ref), rel(mine_, g_main + g_skip))
        both &= float(g_main.abs().max()) > 0 and float(g_skip.abs().max()) > 0 and mine_.shape == h.shape
    check("one Bottleneck reversed (layer1.1: identity skip; layer2.0: 1x1 stride-2 convolution + BatchNorm skip) = "
          "autograd of the torchvision block = main-branch signal + skip-branch signal", err < 1e-10 and both,
          f"largest relative difference {err:.1e}")
    worst, finite, shape_ok, n = dict.fromkeys(RULES, 0.0), True, True, 0
    for point in ("conv1", "layer1.0", "layer1.2", "layer2.0", "layer2.3", "layer3.5", "layer4.2"):
        for act in ("post", "pre"):
            with torch.inference_mode():
                r = net64.record(x64, point, act)
                ch = int(r.tap.flatten(2).max(2).values.sum(0).argmax())
                pos = r.tap[:, ch].flatten(1).argmax(1)
            for target, init in (("neuron", "activation"), ("neuron", "unit"), ("map", "activation")):
                seed_fn = lambda tp: net64.seed(tp, ch, pos, target, init)
                for rule in RULES:
                    with torch.inference_mode():
                        g = net64.reverse(r, seed_fn(r.tap), rule)
                    ref, _ = net64.reverse_autograd(x64, point, act, seed_fn, rule)
                    worst[rule] = max(worst[rule], rel(g, ref))
                    finite &= bool(torch.isfinite(g).all())
                    shape_ok &= g.shape == x64.shape
                    n += 1
    check("whole reverse pass (pooling switches, BatchNorm, residual sums, transposed convolutions) = autograd with the "
          "same ReLU rule: backprop, deconv and guided; conv1 .. layer4.2, post- and pre-ReLU, one neuron and whole map, "
          "activation and unit start", max(worst.values()) < 1e-9,
          f"{n} projections, largest relative difference " + ", ".join(f"{k} {v:.1e}" for k, v in worst.items()))
    check("projections have the shape of the RGB input and no NaN / Inf", finite and shape_ok,
          f"{tuple(g.shape)} for an input of {tuple(x64.shape)}")
    del net64
    w32 = 0.0
    for point in ["conv1", *net.stage_out.values()]:
        with torch.inference_mode():
            r = net.record(x[:3], point)
            ch = int(r.tap.flatten(2).max(2).values.sum(0).argmax())
            pos = r.tap[:, ch].flatten(1).argmax(1)
        for rule in RULES:
            with torch.inference_mode():
                g = net.reverse(r, net.seed(r.tap, ch, pos), rule)
            ref, _ = net.reverse_autograd(x[:3], point, "post", lambda tp: net.seed(tp, ch, pos), rule)
            w32 = max(w32, rel(g, ref))
    check("the same in float32, the precision the analysis runs in", w32 < 1e-2, f"largest relative difference {w32:.1e}")
    xr, cap = x[:3].clone().requires_grad_(True), {}
    hk = m.layer3[5].register_forward_hook(lambda mod, i, o: cap.__setitem__("o", o))
    m((xr - net.mean) / net.std)
    hk.remove()
    o = cap["o"]
    ch = int(o.flatten(2).max(2).values.sum(0).argmax())
    pos = o[:, ch].flatten(1).argmax(1)
    (gr,) = torch.autograd.grad(o.flatten(2)[torch.arange(3, device=dev), ch, pos].sum(), xr)
    try:
        with torch.inference_mode():
            net.reverse_autograd(x[:1], "layer1.0", "post", lambda tp: net.seed(tp, 0, torch.zeros(1, dtype=torch.long, device=dev)),
                                 "backprop")
        refused = False
    except RuntimeError:
        refused = True
    with torch.inference_mode():
        r = net.record(x[:3], "layer3.5")
        unit = net.seed(r.tap, ch, pos, "neuron", "unit")
        err = rel(net.reverse(r, unit, "backprop"), gr)
        seed = net.seed(r.tap, ch, pos)
        P = {rule: net.reverse(r, seed, rule) for rule in RULES}
        blind = SimpleNamespace(act=r.act, steps=[
            dict(s, masks=tuple(torch.zeros_like(v) for v in s["masks"])) if s["kind"] == "block"
            else dict(s, mask=torch.zeros_like(s["mask"])) for s in r.steps])
        off = {rule: net.reverse(blind, seed, rule) for rule in RULES}
        val = r.tap.flatten(2)[torch.arange(3, device=dev), ch, pos].view(3, 1, 1, 1)
        homog = max(rel(val * net.reverse(r, unit, rule), P[rule]) for rule in RULES)
        zero = max(float(net.reverse(r, torch.zeros_like(seed), rule).abs().max()) for rule in RULES)
    check("the backprop rule gives the input gradient of the unmodified torchvision model (hook on layer3[5], autograd)",
          err < 1e-2, f"relative difference {err:.1e}")
    check("the autograd reference refuses to run under inference_mode / no_grad; the analysis itself needs no graph",
          refused)
    check("DeconvNet does not use the forward ReLU pattern (same projection with every ReLU mask switched off), "
          "backprop and guided backprop do (projection 0); the three projections differ",
          rel(off["deconv"], P["deconv"]) < 1e-5 and float(off["backprop"].abs().max()) == 0
          and float(off["guided"].abs().max()) == 0 and rel(P["deconv"], P["backprop"]) > 1e-3
          and rel(P["guided"], P["backprop"]) > 1e-3 and rel(P["guided"], P["deconv"]) > 1e-3,
          "largest |value| " + ", ".join(f"{k} {float(v.abs().max()):.2e}" for k, v in P.items())
          + f"; deconv with masks off: relative difference {rel(off['deconv'], P['deconv']):.1e}")
    check("a projection is a function of the seed only through the network: 0 for a zero seed, and the activation "
          "start = the activation value x the unit start (one neuron)", zero == 0 and homog < 1e-4,
          f"zero seed -> {zero:g}; relative difference {homog:.1e}")
    leak, moved, boxes = 0.0, 0.0, []
    with torch.inference_mode():
        for point in ("conv1", "layer1.2", "layer2.3"):
            C, H, W = net.shapes[point]
            rr, cc = H // 2, W // 3
            at = torch.full((2,), rr * W + cc, device=dev)
            x0, y0, x1, y1 = [min(max(v, 0), net.size) for v in net.rf_box(point, rr, cc)]
            r = net.record(x[:2], point, "pre")
            g = net.reverse(r, net.seed(r.tap, 5, at, "neuron", "unit"), "backprop")
            inside = torch.zeros_like(g, dtype=torch.bool)
            inside[:, :, y0:y1, x0:x1] = True
            leak = max(leak, float(g[~inside].abs().max()))
            x2 = torch.where(inside, x[:2], torch.rand_like(x[:2]))  # every pixel outside the field replaced
            v2 = net.record(x2, point, "pre").tap.flatten(2)[:, 5, at[0]]
            moved = max(moved, float((v2 - r.tap.flatten(2)[:, 5, at[0]]).abs().max()))
            nz = g.abs().sum((0, 1)) > 0
            ys, xs = nz.any(1).nonzero().flatten(), nz.any(0).nonzero().flatten()
            boxes.append((point, [x0, y0, x1, y1], [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]))
    check("receptive field and position convention: neuron (row, col) is centred on pixel (row * stride, col * stride); "
          "its projection is 0 outside rf_box, the neuron ignores every pixel outside it, and for conv1 the support is "
          "exactly the 7x7 box", leak == 0 and moved < 1e-3 and boxes[0][1] == boxes[0][2]
          and all(b[0] <= s[0] and b[1] <= s[1] and s[2] <= b[2] and s[3] <= b[3] for _, b, s in boxes),
          "; ".join(f"{p} box {b} support {s}" for p, b, s in boxes) + f"; change of the neuron {moved:.1e}")

    print("ranking")
    n, width, keep_ = 700, 37, 9
    score = torch.randn(n, width, generator=torch.Generator().manual_seed(0))
    gs = np.sort(np.random.default_rng(0).integers(0, 40, n))  # 40 groups, some longer than a batch
    s = new_pools(width, keep_, torch.device("cpu"))
    for lo in range(0, n, 64):
        sl = slice(lo, lo + 64)
        push(s, score[sl], torch.zeros_like(score[sl], dtype=torch.long), score[sl], torch.arange(n)[sl],
             torch.as_tensor(gs[sl]), keep_)
    flush(s, keep_)
    check("running top-K = full sort (synthetic scores)",
          all(s["pure"]["img"][:, f].tolist() == score[:, f].topk(keep_).indices.tolist() for f in range(width)))
    check("running group-diversified top-K = explain_classes.pick() (synthetic scores, groups cross batches)",
          all(s["div"]["img"][:, f].tolist() == [int(i) for i in pick(np.arange(n), score[:, f].numpy(), gs)]
              for f in range(width)))

    res = run(sub, out, net)
    ranks, groups, yy = res["ranks"], df["group"].to_numpy(), df["y"].to_numpy()
    full, arg = {p: [] for p in ranks}, {p: [] for p in ranks}

    def brute(p):
        def fn(mod, i, o):
            v, ix = o.flatten(2).max(2)
            full[p].append(v.float().cpu())
            arg[p].append(ix.cpu())
        return fn

    hooks = [module(p).register_forward_hook(brute(p)) for p in ranks]
    with torch.inference_mode():
        for _, arr, _ in batches(df, np.arange(len(df)), 100, "brute force (hooks on the torchvision modules)"):
            m((to_x(arr, dev) - net.mean) / net.std)
    for h in hooks:
        h.remove()
    full, arg = ({p: torch.cat(v).numpy() for p, v in t.items()} for t in (full, arg))
    geom = loader.geom(np.arange(len(df)))
    ok_p = ok_d = ok_s = ok_m = ok_b = True
    cls = int(np.bincount(yy).argmax())
    for p, rk in ranks.items():
        C, H, W = net.shapes[p]
        j = int(net.geo[p][1])
        for f in range(0, C, 7):
            col = full[p][:, f]
            ok_s &= bool(np.all(np.diff(rk["pure_score"][:9, f]) <= 0))
            ok_p &= np.allclose(rk["pure_score"][:9, f], np.sort(col)[::-1][:9], rtol=1e-3, atol=1e-3)
            ok_p &= np.allclose(col[rk["pure_img"][:9, f]], rk["pure_score"][:9, f], rtol=1e-3, atol=1e-3)
            ok_d &= np.allclose(rk["div_score"][:9, f], [col[i] for i in pick(np.arange(len(df)), col, groups)],
                                rtol=1e-3, atol=1e-3)
            ok_d &= len(set(groups[rk["div_img"][:9, f]])) == 9
            # the pixel under the maximum, against the detector box (clipped to the image content), by hand
            px, py = (arg[p][:, f] % W) * j + 0.5, (arg[p][:, f] // W) * j + 0.5
            inb = (px > np.maximum(geom[:, 4], geom[:, 0])) & (px < np.minimum(geom[:, 6], geom[:, 2])) \
                & (py > np.maximum(geom[:, 5], geom[:, 1])) & (py < np.minimum(geom[:, 7], geom[:, 3]))
            on = col > 0  # a map that is zero everywhere has no maximum: not counted
            ok_b &= abs(float(inb[on].mean() if on.any() else 0.0) - float(rk["max_in_box"][f])) < 0.01
            ok_b &= abs(float(on.mean()) - float(rk["live"][f])) < 0.005
        ok_m &= np.allclose(rk["max_mu"], full[p].mean(0), rtol=1e-3, atol=1e-3)
        ok_m &= np.allclose(rk["max_sd"], full[p].std(0), rtol=1e-2, atol=1e-3)
        ok_m &= np.allclose(rk["cls_mean"][cls], full[p][yy == cls].mean(0), rtol=1e-3, atol=1e-3)
    check("pipeline top-9 = brute force over the subset with hooks on the torchvision modules; scores sorted",
          ok_p and ok_s, f"{len(df)} images, {len(ranks)} points: {', '.join(ranks)}")
    check("pipeline group-diversified top-9 = explain_classes.pick(), 9 different groups", ok_d,
          f"{df['group'].nunique()} groups, largest {df['group'].value_counts().iloc[0]} images")
    check("per-channel statistics (mean / sd of the per-image maximum, per-class mean) = brute force", ok_m)
    check("background statistic: share of the images with a non-zero map whose maximum lies in the detector box = "
          "computed by hand from the box coordinates; maps that are zero everywhere are not counted", ok_b,
          "; ".join(f"{p}: chance {float(rk['chance'][2]):.3f}, median {float(np.median(rk['max_in_box'])):.3f}, "
                    f"median live {float(np.median(rk['live'])):.3f}" for p, rk in ranks.items()))
    check("activation maps of the panels reproduce the ranked maximum", res["stats"]["max_map_deviation"] < 1e-3,
          f"max |map max - score| {res['stats']['max_map_deviation']:.1e}")
    pts, n_cls, opt = ["layer1.2", "layer4.2"], int(yy.max()) + 1, dict(batch=64, save_every=1e9)
    r1 = collect(net, df, sig, pts, "post", 16, SimpleNamespace(resume=False, **opt), out / "resume_a", n_cls)
    collect(net, df, sig, pts, "post", 16, SimpleNamespace(resume=False, **opt), out / "resume_b", n_cls, stop_after=2)
    r2 = collect(net, df, sig, pts, "post", 16, SimpleNamespace(resume=True, **opt), out / "resume_b", n_cls)
    check("interrupted + resumed ranking pass = uninterrupted ranking pass",
          all(np.array_equal(r1[p][k], r2[p][k]) if k.endswith(("_img", "_patch"))
              else np.allclose(r1[p][k], r2[p][k], rtol=1e-4, atol=1e-5) for p in pts for k in r1[p]))
    again = run(SimpleNamespace(**{**vars(sub), "fresh": False, "resume": True}), out, net)
    last = json.loads((out / "config.json").read_text(encoding="utf-8"))["runs"][-1]
    check("--resume: rankings come from the cache and finished panels are skipped",
          last["feature_panels"] == 0 and again["timing"]["pass1_ranking_s"] < 5,
          f"second run: {last['feature_panels']} panels recomputed, ranking {again['timing']['pass1_ranking_s']} s")
    small = Loader(df, dev, limit=8)  # a small store that has to be emptied between these calls
    calls = [[0, 1, 2, 3, 4, 5], [4, 5, 6, 7, 8], [8, 0, 9], list(range(12)), [11, 3]]
    check("input store: emptied between calls, every image of a call is the image on the disk",
          all(np.array_equal(small.u8(c_), np.stack([load_item(r)[0] for r in records(df, c_)])) for c_ in calls))

    print("classification")
    hd = res["head"]
    W_, B_ = hd["W"], hd["B"]
    idx = np.arange(min(256, len(df)))
    rows = df["row"].to_numpy()[idx]
    with torch.inference_mode():
        e = torch.cat([net.forward(loader.x(idx[lo:lo + 64])) for lo in range(0, len(idx), 64)]).float()
        lg = nnf.normalize(e, dim=1) @ W_.T + B_
        cached_e = torch.from_numpy(np.asarray(np.load(VIEWS, mmap_mode="r")[rows, 0], np.float32)).to(dev)
        cached = cached_e @ W_.T + B_
        cos = (nnf.normalize(e, dim=1) * nnf.normalize(cached_e, dim=1)).sum(1)
        agree = float((lg.argmax(1) == cached.argmax(1)).float().mean())
    check("embeddings: finite, 2048-d = spatial mean of layer4.2; the live embedding equals the cached training view",
          bool(torch.isfinite(e).all()) and e.shape[1] == net.dim == 2048 and float(cos.min()) > 0.999,
          f"cosine to the cache {float(cos.min()):.5f} .. 1 (the cache is float16), norm of the cached views "
          f"{float(cached_e.norm(dim=1).min()):.4f} .. {float(cached_e.norm(dim=1).max()):.4f}")
    check("classification equals the training cache (views.npy + resnet50_crop/head.pt)", agree >= 0.99,
          f"same prediction on {agree:.1%} of {len(idx)} images, largest logit difference {float((lg - cached).abs().max()):.3f}")
    lab_r, lab_d = (json.loads((p / "labels.json").read_text(encoding="utf-8")) for p in (CLS, base))
    samples = pd.read_csv(WORK / "samples.csv", low_memory=False)
    names = sorted(samples["species"].unique())
    check("class names and indices: resnet50_crop/labels.json = dinov2_vits14_crop/labels.json = sorted species of "
          "samples.csv", [v["species"] for v in lab_r] == [v["species"] for v in lab_d] == names
          and [v["index"] for v in lab_r] == [v["index"] for v in lab_d] == list(range(len(names))),
          f"{len(names)} classes")
    sp, vm, gr_ = split_of(samples, 0, 1), val_mask(samples), samples["group"].to_numpy()
    parts = {k: set(gr_[sp == k]) for k in SPLITS}
    cmp_file, ev = OUT / "backbone_comparison" / "comparison.json", json.loads((WORK / "eval.json").read_text(encoding="utf-8"))
    e1 = json.loads(cmp_file.read_text(encoding="utf-8"))["summary"]["dinov2_vits14"]["E1"]["top1"][0] if cmp_file.exists() else None
    check("splits: fold 0 of the iNat folds = the validation photos of explain_features / eval_pipeline; no group in "
          "two splits; the DINOv2 head re-evaluated on these folds reproduces eval.json",
          np.array_equal(inat_folds(samples) == 0, vm) and np.array_equal(sp == "val", vm)
          and not (parts["val"] & parts["test"] or parts["val"] & parts["train"] or parts["test"] & parts["train"])
          and e1 is not None and abs(e1 - ev["summary"]["E1_crop"]["top1"][0]) < 5e-4,
          f"train {int((sp == 'train').sum())} / val {int((sp == 'val').sum())} / test {int((sp == 'test').sum())} rows; "
          f"DINOv2 E1 top-1 here {e1} vs eval.json {ev['summary']['E1_crop']['top1'][0]}")
    sd = torch.load(CLS / "head.pt", map_location="cpu", weights_only=True)
    met = json.loads((CLS / "metrics.json").read_text(encoding="utf-8"))
    cfg_cls = json.loads((CLS / "config.json").read_text(encoding="utf-8"))
    check("the linear head was trained: 215 x 2048 weights, finite, far above chance on held-out folds",
          tuple(sd["weight"].shape) == (len(names), 2048) and bool(torch.isfinite(sd["weight"]).all())
          and met["evaluation"]["E1"]["top1"][0] > 10 / len(names),
          f"training accuracy {cfg_cls['training']['training_accuracy']:.4f}, E1 top-1 {met['evaluation']['E1']['top1'][0]:.4f}, "
          f"G5 top-1 {met['evaluation']['G5']['top1'][0]:.4f}")
    fp_train = (met.get("benchmark") or {}).get("frozen", {}).get("state_sha1")
    check("frozen backbone: every parameter and BatchNorm running statistic is what it was when the embeddings were "
          "made, and unchanged by every analysis above; eval mode; nothing requires a gradient",
          fingerprint(net) == fp0 == fp_train and not any(p.requires_grad for p in m.parameters())
          and not any(mod.training for mod in m.modules()), f"sha1 of the state {fp0[:12]}")

    print("occlusion and deletion")
    w0 = torch.zeros(ec.GRID ** 2, ec.GRID, ec.GRID)
    for k in range(ec.GRID ** 2):  # the windows of explain_classes.main()
        r_, c_ = divmod(k, ec.GRID)
        w0[k, max(0, r_ - ec.WIN // 2):r_ + ec.WIN // 2 + 1, max(0, c_ - ec.WIN // 2):c_ + ec.WIN // 2 + 1] = 1
    w0 = w0.repeat_interleave(ec.P, -1).repeat_interleave(ec.P, -2)
    wins, G = occ_windows(net.size, 42, 14, dev)
    fill = fill_of("mean", None, 12, dev)
    check("default occlusion = explain_classes.py: 42 px windows every 14 px, 16 x 16 = 256 positions, letterbox-colour fill",
          torch.equal(w0.to(dev), wins) and G == 16 and len(wins) == 256
          and torch.allclose(fill.flatten() * 255, torch.tensor(F.MEAN_RGB, device=dev).float()))
    point, ch = "layer2.3", 37
    C, H, W = net.shapes[point]
    p0 = int(ranks[point]["pure_img"][0, ch])
    u8, x1 = loader.u8([p0]), loader.x([p0])
    y1 = int(yy[p0])
    with torch.inference_mode():
        r = net.record(x1, point)
        pos = int(r.tap[0, ch].flatten().argmax())
        proj = net.reverse(r, net.seed(r.tap, ch, torch.tensor([pos], device=dev)), "deconv")[0].float().cpu().numpy()
        lg = nnf.normalize(net.forward(x1).float(), dim=1) @ W_.T + B_
    o = occlude(net, hd, x1, fill, wins, G, point, "post", ch, pos, y1, MEASURES.index("neuron"), 64)
    bx0, by0, bx1, by1 = [min(max(v, 0), net.size) for v in net.rf_box(point, *divmod(pos, W))]
    touch = wins[:, by0:by1, bx0:bx1].flatten(1).any(1).view(G, G).cpu().numpy()
    drop = o["base_act"][3] - o["act_map"][..., 3]
    check("feature occlusion (A): the selected channel and neuron stay fixed; windows outside the neuron's receptive "
          "field leave it unchanged, windows inside change it",
          (~touch).any() and float(np.abs(drop[~touch]).max()) < 1e-4 and float(np.abs(drop[touch]).max()) > 1e-4
          and abs(float(o["base_act"][3]) - float(r.tap[0, ch].flatten()[pos])) < 1e-4,
          f"{point} channel {ch}: activation {float(o['base_act'][3]):.3f}, {int(touch.sum())} of {touch.size} windows touch "
          f"the field, largest change outside {float(np.abs(drop[~touch]).max()) if (~touch).any() else float('nan'):.1e}, "
          f"largest drop inside {float(drop[touch].max()):.3f}")
    k = int(np.argmax(o["base"]["lo"] - o["lo_map"]))
    with torch.inference_mode():
        mk = wins[k][None, None]
        got_ = {}
        e1_ = net.forward(x1 * (1 - mk) + fill * mk,
                          taps={(point, "post"): lambda t: got_.__setitem__("v", float(t[0, ch].flatten()[pos]))})
        lg1 = nnf.normalize(e1_.float(), dim=1) @ W_.T + B_
    check("classification occlusion (B): probability, logit, log-odds and prediction of the batch = one image at a "
          "time through the head; log-odds = explain_classes.log_odds",
          abs(o["base"]["logit"] - float(lg[0, y1])) < 1e-3 and abs(o["base"]["prob"] - float(lg.softmax(1)[0, y1])) < 1e-4
          and abs(o["base"]["lo"] - float(log_odds(lg)[0, y1])) < 1e-3 and o["base"]["pred"] == int(lg.argmax())
          and abs(float(o["lo_map"].flat[k]) - float(log_odds(lg1)[0, y1])) < 1e-3
          and abs(float(o["act_map"].reshape(-1, 4)[k, 3]) - got_["v"]) < 1e-3 and o["rel_cls"].shape == (net.size, net.size),
          f"log-odds {o['base']['lo']:.3f} -> {float(o['lo_map'].flat[k]):.3f} at the most harmful position "
          f"(row {k // G}, col {k % G}); differences: logit {abs(o['base']['logit'] - float(lg[0, y1])):.1e}, probability "
          f"{abs(o['base']['prob'] - float(lg.softmax(1)[0, y1])):.1e}, log-odds {abs(o['base']['lo'] - float(log_odds(lg)[0, y1])):.1e}, "
          f"occluded log-odds {abs(float(o['lo_map'].flat[k]) - float(log_odds(lg1)[0, y1])):.1e}, occluded feature "
          f"{abs(float(o['act_map'].reshape(-1, 4)[k, 3]) - got_['v']):.1e}")
    cont = rect_masks(loader.geom([p0]), net.size, dev)[0][0, 0].cpu().numpy()
    valid = np.flatnonzero(region_mean(cont, 14).ravel() > 0.5)
    rank = dict(deconv=projection_relevance(proj, 14), occ_class=region_mean(o["rel_cls"], 14))
    args = (net, hd, x1, blurred(u8[0], 12, dev), rank, valid)
    tail = (14, point, "post", ch, pos, y1, 64)
    t1 = pd.DataFrame(delete_test(*args, [0.1, 0.2], 4, np.random.default_rng([42, 1]), *tail))
    t2 = pd.DataFrame(delete_test(*args, [0.1, 0.2], 4, np.random.default_rng([42, 1]), *tail))
    t3 = pd.DataFrame(delete_test(*args, [1.0], 2, np.random.default_rng(0), *tail))
    num = t1.select_dtypes("number").columns
    check("deletion: every set of one fraction covers the same number of regions (top / bottom / random), letterbox "
          "regions are never used, the same seed gives the same table, and deleting everything gives one result",
          all(set(g_["regions"]) == {max(1, round(f * len(valid)))} and len(g_) == 2 * len(rank) + 4 for f, g_ in t1.groupby("frac"))
          and np.allclose(t1[num], t2[num], atol=1e-4) and t3["lo_after"].std() < 1e-4 and t1["lo"].nunique() == 1,
          f"{len(valid)} of {(net.size // 14) ** 2} regions inside the image; 20%: log-odds drop top "
          f"{t1[(t1.frac == 0.2) & (t1.ranking == 'deconv') & (t1.kind == 'top')]['lo_drop'].iloc[0]:+.3f}, random "
          f"{t1[(t1.frac == 0.2) & (t1.kind == 'random')]['lo_drop'].mean():+.3f}")

    print("integration and outputs")
    st = again["stats"]
    check("nothing changed: weights and BatchNorm statistics, the embedding of the same images, no hook left",
          st["weights_unchanged"] and res["stats"]["weights_unchanged"] and st["embedding_change"] == 0
          and st["hooks_left"] == 0 and hooks_left(net) == 0 and st["no_parameter_requires_grad"] and st["eval_mode"],
          f"embedding change {st['embedding_change']:.1e}, model forward vs explicit forward {st['model_forward_error']:.1e}")
    fid = feature_id("layer3.5", "post", 37)
    base_f = feature_base(out, "layer3.5", "post", 37, "pure")
    files = [out / "index.html", out / "summary.csv", out / "config.json",
             feature_base(out, "conv1", "post", 5, "pure").with_suffix(".jpg"), base_f.with_suffix(".jpg"),
             base_f.with_name(base_f.name + "_methods.jpg"), feature_base(out, "layer4.2", "post", 37, "diverse").with_suffix(".json"),
             out / "feature_maps" / f"{fid}_pure.npz", out / "deconvnet" / f"{fid}_pure.npz",
             out / "backpropagation" / f"{fid}_pure.npz", out / "guided_backpropagation" / f"{fid}_pure.npz",
             out / "occlusion" / f"{fid}_pure.jpg", out / "occlusion" / f"{fid}_pure.npz", out / "deletion" / f"{fid}_pure.csv",
             out / "deletion" / f"{fid}_pure.png", *out.glob("species/*.jpg"), *out.glob("pairs/*.jpg")]
    files.append(overview(out, net, "layer2.3", "post", "diverse", "neuron", 2, a.seed, chans=[5, 37]))
    summary = pd.read_csv(out / "summary.csv")
    check("HTML, CSV, panels, method comparison, raw tensors, occlusion, deletion, species and pair outputs written",
          all(p.exists() and p.stat().st_size > 0 for p in files) and len(list(out.glob("species/*.jpg"))) == 1
          and len(list(out.glob("pairs/*.jpg"))) == 1 and sorted(summary["kind"].value_counts().to_dict().items())
          == [("feature", 20), ("pair", 1), ("species", 1)],
          f"{len(files)} files checked, summary.csv {len(summary)} rows")
    z, fm = np.load(out / "deconvnet" / f"{fid}_pure.npz"), np.load(out / "feature_maps" / f"{fid}_pure.npz")
    pr = z["projection_activation_start"]
    check("raw projections of real crops: [9, 3, 224, 224] float32, finite, non-zero; raw feature maps [9, 14, 14]; "
          "no NaN / Inf anywhere in the run; nothing outside the receptive field",
          pr.shape == (9, 3, 224, 224) and pr.dtype == np.float32 and bool(np.isfinite(pr).all()) and float(np.abs(pr).max()) > 0
          and fm["maps"].shape == (9, 14, 14) and res["stats"]["nonfinite"] == 0 and res["stats"]["rf_leak"] < 1e-5,
          f"largest |value| {float(np.abs(pr).max()):.3g}, share outside the receptive field {res['stats']['rf_leak']:.1e}")
    bb = load_backbone("dinov2_vits14", dev)
    hd_d = torch.load(base / "head.pt", map_location=dev, weights_only=True)
    with torch.inference_mode():
        ed = torch.cat([bb.model((loader.x(idx[lo:lo + 64]) - net.mean) / net.std) for lo in range(0, 64, 64)]).float()
        live = (nnf.normalize(ed, dim=1) @ hd_d["weight"].T + hd_d["bias"]).argmax(1)
        cached_d = torch.from_numpy(np.asarray(np.load(WORK / "views.npy", mmap_mode="r")[rows[:64], 0], np.float32)).to(dev)
        agree_d = float((live == (cached_d @ hd_d["weight"].T + hd_d["bias"]).argmax(1)).float().mean())
    check("DINOv2 still works as before: 384-d embedding, its head predicts what its cached views predict",
          bb.dim == 384 and ed.shape[1] == 384 and agree_d >= 0.98, f"same prediction on {agree_d:.1%} of 64 crops")
    after = snapshot(guard)
    changed = [p.relative_to(ROOT).as_posix() for p in set(before) | set(after) if before.get(p) != after.get(p)]
    check("existing files untouched: explain_classes.py, explain_features.py, fish_crop.py, samples.csv, the DINOv2 "
          "views / head / labels / eval.json, class_patterns/ and feature_patterns/ (every file), the ResNet-50 head",
          not changed, f"{len(before)} files compared" + (f"; changed: {changed[:5]}" if changed else ""))
    bad = [c_ for c_ in checks if not c_["ok"]]
    report = dict(at=datetime.now().astimezone().isoformat(timespec="seconds"), images=len(df), device=str(dev),
                  gpu=torch.cuda.get_device_name(0) if dev.type == "cuda" else None,
                  passed=len(checks) - len(bad), failed=len(bad), checks=checks)
    (out / "selftest.json").write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"\nself test: {len(checks) - len(bad)} passed, {len(bad)} failed -> {out / 'selftest.json'}")
    raise SystemExit(1 if bad else 0)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--layers", nargs="+", choices=["conv1", *STAGES, "all"],
                    help="conv1 (stem), layer1 .. layer4, or all (default when neither --species nor --pairs is given)")
    ap.add_argument("--blocks", nargs="+",
                    help="ZERO-based Bottleneck indices inside every requested stage, ranges (0-2) or 'all' "
                         "(default: the last block = the stage output)")
    ap.add_argument("--channels", nargs="+", help="ZERO-based feature-map indices, ranges (0-31) or 'all' (default)")
    ap.add_argument("--position", help="'row,col' (zero-based) of the neuron to project and to measure "
                                       "(default: where the channel is highest on each image)")
    ap.add_argument("--act", choices=["post", "pre"], default="post", help="read the feature map after / before its ReLU")
    ap.add_argument("--method", choices=["deconv", "backprop", "guided", "all"], default="deconv",
                    help="ReLU rule of the reverse pass; all = the three on the same images (comparison sheet)")
    ap.add_argument("--target", choices=["neuron", "map"], default="neuron",
                    help="project one activation (the maximum, or --position) or the whole feature map")
    ap.add_argument("--init", choices=["activation", "unit", "both"], default="activation",
                    help="start of the reverse pass: the observed activation values (the paper) or 1")
    ap.add_argument("--vis-norm", choices=["image", "shared", "both"], default="image",
                    help="display scale of the projections: per image, or one scale for the whole panel")
    ap.add_argument("--top-k", type=int, default=9)
    ap.add_argument("--select", choices=["pure", "diverse", "both"], default="pure",
                    help="pure = the top images by activation; diverse = the best image of each video / aquarium group")
    ap.add_argument("--diverse", "--group-diverse", dest="select", action="store_const", const="diverse", default="pure",
                    help="same as --select diverse")
    ap.add_argument("--split", choices=["all", *SPLITS], default="all",
                    help="all = every crop of samples.csv (head.pt); val / test = iNat folds 0 / 1 with a head refit on "
                         "the train rows; train = the rest, same refit head. Results go to <out>/<split>/")
    ap.add_argument("--val-fold", type=int, default=0)
    ap.add_argument("--test-fold", type=int, default=1)
    ap.add_argument("--source", nargs="+", choices=["inat", "coex", "web"])
    ap.add_argument("--max-images", type=int, default=0, help="random subset of the split (0 = all)")
    ap.add_argument("--batch", type=int, default=64, help="halved automatically on a CUDA out-of-memory error")
    ap.add_argument("--device", default="auto", help="auto, cuda, cuda:1, cpu")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--resume", action="store_true",
                    help="continue an interrupted ranking pass and skip the panels that are already done")
    ap.add_argument("--fresh", action="store_true", help="ignore the cached rankings")
    ap.add_argument("--save-every", type=float, default=60, help="seconds between checkpoints of the ranking pass")
    ap.add_argument("--save-raw", action=argparse.BooleanOptionalAction,
                    help="save raw feature maps and signed projections (.npz, float32). Default: only when --channels, "
                         "--species or --pairs narrows the run")
    ap.add_argument("--allow-all", action="store_true", help="allow --occlusion / --deletion without --channels")
    ap.add_argument("--occlusion", action="store_true", help="Fig. 6: feature (A) and class (B) occlusion sensitivity")
    ap.add_argument("--occ-window", type=int, default=42, help="occluder size in pixels")
    ap.add_argument("--occ-stride", type=int, default=14, help="distance between occluder positions in pixels")
    ap.add_argument("--occ-fill", choices=["mean", "gray", "zero", "blur"], default="mean",
                    help="mean = the letterbox colour (ImageNet mean)")
    ap.add_argument("--occ-measure", choices=MEASURES,
                    help="feature value that the maps and the deletion test follow (default: neuron for --target "
                         "neuron, sum for --target map; all four are saved)")
    ap.add_argument("--deletion", action="store_true")
    ap.add_argument("--del-pct", type=float, default=0.2, help="share of the regions inside the image that is deleted")
    ap.add_argument("--del-curve", type=float, nargs="*",
                    help="more shares for a deletion curve (no value: 0.05 0.1 0.2 0.3 0.5 0.7)")
    ap.add_argument("--del-blur", type=float, default=12, help="radius of the Gaussian blur that replaces a region")
    ap.add_argument("--del-random", type=int, default=5, help="random region sets per image and share")
    ap.add_argument("--region", type=int, default=14, help="side of a deletion region in pixels")
    ap.add_argument("--species", nargs="+", help="scientific names (or 'all'): Fig. 6 panel per species")
    ap.add_argument("--strongest", choices=["max", "z"], default="max",
                    help="--species: the strongest feature map of a crop by raw maximum, or relative to the channel's "
                         "usual maximum")
    ap.add_argument("--pairs", type=int, default=0,
                    help="compare the N species pairs the ResNet-50 head confuses most (held-out units, G5)")
    ap.add_argument("--pair", nargs=2, action="append", metavar=("A", "B"), help="compare these two species")
    ap.add_argument("--pair-channels", type=int, default=3, help="channels per kind (both, A>B, B>A, head A>B, head B>A)")
    ap.add_argument("--pair-images", type=int, default=3, help="images per species and channel")
    ap.add_argument("--overview", type=int, default=0, metavar="N",
                    help="also write one sheet per layer with N feature maps (Fig. 2 at a glance): the first N of "
                         "--channels, or N drawn at random; cut from the panels of this and earlier runs")
    ap.add_argument("--compare-splits", action="store_true",
                    help="after --split train / val / test --layers all: do the species' channel profiles of unseen "
                         "photos match the train ones? -> generalization.csv")
    ap.add_argument("--min-images", type=int, default=5, help="--compare-splits: images a species needs on both sides")
    ap.add_argument("--report-only", action="store_true", help="rebuild index.html / summary.csv from the existing results")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.del_curve is not None and not a.del_curve:
        a.del_curve = [0.05, 0.1, 0.2, 0.3, 0.5, 0.7]
    if a.top_k < 1 or a.batch < 1 or a.val_fold == a.test_fold:
        raise SystemExit("--top-k and --batch must be positive, --val-fold and --test-fold different")
    if a.selftest:
        selftest(a)
    run(a, a.out)


if __name__ == "__main__":
    main()
