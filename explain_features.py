"""
What do the internal features of the frozen DINOv2 backbone respond to? (Zeiler & Fergus, ECCV 2014 - for a ViT)

explain_classes.py explains a CLASS score (occlusion maps). This script explains INTERNAL UNITS, whatever the species:

    token feature d of block l   output of blocks[l], [B, 1 + R + N, 384]: coordinate d of the N spatial patch tokens
                                 (the residual stream). --norm none = as it flows on to the next block;
                                 --norm final = after the model's last LayerNorm (get_intermediate_layers(norm=True))
    MLP neuron j of block l      output of blocks[l].mlp.act, [B, 1 + R + N, 1536]: after GELU, before fc2

CLS (and register tokens, when a model has them: R) are never part of a spatial map; the CLS value is reported apart.

Not a DeconvNet. The paper maps a CNN feature back to pixels through unpooling switches and transposed filters; a ViT
has neither. What is computed instead, each from the model's own forward / backward pass:
    activation map     the feature on the 16 x 16 patch grid (positive and negative part apart, one scale per panel)
    top-K images       the images where the feature is highest (max over the patches), whatever their label;
                       pure = by activation only, --diverse = the best image of each video / aquarium group
    --gradient         d activation / d input pixels: local sensitivity of ONE activation, not a reconstruction
    --maximize         an input optimized to raise the activation (jitter + total variation + blur): a pattern that
                       works under these constraints, not a training image and not "the meaning" of the unit
                       (MLP neurons: the GELU input is ascended, the activation is reported)
    --ablation         the feature is replaced inside the block (0 or its dataset mean), every later block is run
                       again, and the drop of the species' log-odds (crop head) is compared with random features:
                       sensitivity to an intervention that can leave the data distribution, not a causal proof

Indexing
    --blocks     ONE-based: block 1 = model.blocks[0], block 12 = the last block
    --features   ZERO-based tensor index: 0..383 for token features, 0..1535 for MLP neurons ("0-31", "all")
    --patch      ZERO-based "row,col" on the patch grid, row 0 = top, col 0 = left (pixels [14 row, 14 row + 14))

Passes over the images
    1 ranking   one forward pass for every requested block at once; a running top-K per feature (pure and diverse)
                and the per-feature mean / std. Cached per block (cache/rank_*.npz) and resumable (--resume).
    2 maps      only the images that were selected, only the features that are drawn.
    gradients, activation maximization and ablation run for the features named with --features (--allow-all lifts it).

Usage:
    python explain_features.py --blocks 8 --mode token --top-k 9        # all 384 token features of block 8
    python explain_features.py --blocks 8 --features 123 --gradient --maximize --ablation
    python explain_features.py --blocks 8 --mode mlp --features 123 --diverse
    python explain_features.py --blocks all --mode token                # 12 x 384 panels
    python explain_features.py --selftest                               # acceptance checks on a small subset
Outputs: output/feature_patterns/
    index.html, summary.csv, config.json
    block_XX/{token_features,mlp_neurons}/<f|n>NNNN_<pure|diverse>.{jpg,json,npz}   panel, numbers, raw maps/gradients
    activation_maximization/, feature_ablation/, cache/
"""

import argparse
import hashlib
import html
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as nnf
from PIL import Image, ImageDraw, ImageFont
from tqdm import tqdm

import fish_crop as F
from backbones import IMAGENET_MEAN, IMAGENET_STD, load_backbone
from explain_classes import korean_names, log_odds, pick

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "output" / "feature_patterns"
CLS = ROOT / "output" / "classifier" / "dinov2_vits14_crop"
WORK = ROOT / "output" / "classifier_crops"
KEY = "dinov2_vits14"
TILE, GAP, LABEL_W = 128, 4, 78
WARM, COOL = (255, 72, 24), (40, 120, 255)
GRAD_VIEWS = ("signed", "abs", "gxi", "pos", "neg")
GRAD_LABEL = dict(signed="grad", abs="|grad|", gxi="grad x in", pos="grad +", neg="grad -")
SCOPES, REPL = ("patch", "cls", "all"), ("zero", "mean")
HOT = np.stack([np.clip(np.linspace(0, 3, 256) - k, 0, 1) for k in range(3)], 1)  # black - red - yellow - white


# ----------------------------------------------------------------------------------------------- model

class Hooks:
    """Forward hooks that are always removed again."""

    def __init__(self):
        self.handles = []

    def add(self, module, fn):
        self.handles.append(module.register_forward_hook(fn))

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        for h in self.handles:
            h.remove()
        self.handles.clear()


class Net:
    """The frozen backbone (backbones.load_backbone: eval mode, no parameter requires a gradient) and the two places
    where features are read. Every dimension comes from the loaded model and is checked with a real forward pass."""

    def __init__(self, dev, norm="none", size=F.CLS_SIZE):
        self.model = m = load_backbone(KEY, dev).model
        self.dev, self.norm, self.size = dev, norm, size
        self.blocks = ([b for chunk in m.blocks for b in chunk if not isinstance(b, torch.nn.Identity)]
                       if getattr(m, "chunked_blocks", False) else list(m.blocks))
        mlp = self.blocks[0].mlp
        if not all(hasattr(mlp, k) for k in ("fc1", "act", "fc2")):
            raise SystemExit(f"{type(mlp).__name__}: an fc1 -> act -> fc2 MLP is expected")
        self.dim, self.hidden, self.patch = m.embed_dim, mlp.fc1.out_features, int(m.patch_size)
        self.n_reg = int(getattr(m, "num_register_tokens", 0))
        self.pre = 1 + self.n_reg  # tokens in front of the spatial ones: CLS, then the registers
        self.grid = size // self.patch
        self.n_patch = self.grid ** 2
        self.mean = torch.tensor(IMAGENET_MEAN, device=dev).view(1, 3, 1, 1)
        self.std = torch.tensor(IMAGENET_STD, device=dev).view(1, 3, 1, 1)
        seen = {}
        with Hooks() as hk, torch.inference_mode():
            hk.add(self.blocks[-1], lambda m_, i, o: seen.__setitem__("block_output", tuple(o.shape)))
            hk.add(self.blocks[-1].mlp.act, lambda m_, i, o: seen.__setitem__("mlp_hidden", tuple(o.shape)))
            seen["embedding"] = tuple(self.embed(torch.zeros(2, 3, size, size, device=dev)).shape)
        tokens = self.pre + self.n_patch
        self.shapes = dict(block_output=(2, tokens, self.dim), mlp_hidden=(2, tokens, self.hidden),
                           embedding=(2, self.dim))
        if seen != self.shapes:
            raise SystemExit(f"tensor shapes {seen} do not match the model attributes {self.shapes}")

    def width(self, kind):
        return self.hidden if kind == "mlp" else self.dim

    def module(self, kind, b):
        return self.blocks[b].mlp.act if kind == "mlp" else self.blocks[b]

    def read(self, kind, o):
        """Hook output -> feature tensor [B, tokens, width]."""
        return self.model.norm(o) if kind == "token" and self.norm == "final" else o

    def upto(self, x01, last):
        """The model's own modules on an image in [0, 1], stopped after block `last` (zero-based)."""
        x = self.model.prepare_tokens_with_masks((x01 - self.mean) / self.std)
        for blk in self.blocks[:last + 1]:
            x = blk(x)
        return x

    def embed(self, x01):
        """The classifier's embedding: CLS token after every block and the final LayerNorm."""
        return self.model((x01 - self.mean) / self.std)

    def feat(self, x01, kind, b, before=False):
        """[B, tokens, width] at one point. Later blocks cannot change it, so they are not run.
        before (MLP neurons; an optimization objective, never a reported value): the INPUT of the activation
        function instead of its output. GELU has its minimum (-0.17) at an input of -0.75 and falls towards it from
        the left, so gradient ascent on the output would push a neuron that starts below -0.75 further down, to an
        output of -0.0: switched off for good. The input has no such trap, and above -0.75 raising it raises the
        output."""
        got = []
        with Hooks() as hk:
            hk.add(self.module(kind, b), lambda m_, i, o: got.append(i[0] if before and kind == "mlp" else o))
            self.upto(x01, b)
        return got[0] if before and kind == "mlp" else self.read(kind, got[0])

    def describe(self):
        mlp = self.blocks[0].mlp
        return dict(model=type(self.model).__name__, backbone=KEY, input=self.size, patch=self.patch, grid=self.grid,
                    blocks=len(self.blocks), embed_dim=self.dim, mlp_hidden=self.hidden,
                    tokens=dict(cls=1, register=self.n_reg, spatial=self.n_patch),
                    shapes_batch_of_2={k: list(v) for k, v in self.shapes.items()},
                    mlp=" -> ".join(f"{k}: {type(getattr(mlp, k)).__name__}" for k in ("fc1", "act", "fc2")))


def fingerprint(net):
    h = hashlib.sha1()
    for t in net.model.state_dict().values():
        h.update(t.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def point_text(kind, norm):
    if kind == "mlp":
        return "MLP hidden neuron: blocks[b].mlp.act output (after GELU, before fc2)"
    return "token feature: blocks[b] output (residual stream), " + (
        "after the model's final LayerNorm" if norm == "final" else "before any final normalization (pre-norm)")


def tag(kind, norm):
    return "mlp" if kind == "mlp" else "token_ln" if norm == "final" else "token"


def feature_id(kind, norm, b, f):
    return f"b{b + 1:02d}_{tag(kind, norm)}_{f:04d}"


def feature_path(out, kind, norm, b, f, sel):
    name = f"{'n' if kind == 'mlp' else 'f'}{f:04d}{'_ln' if tag(kind, norm) == 'token_ln' else ''}_{sel}"
    return out / f"block_{b + 1:02d}" / ("mlp_neurons" if kind == "mlp" else "token_features") / name


# ----------------------------------------------------------------------------------------------- data

def val_mask(df):
    """iNat photos of fold 0 of train_crop_classifier's StratifiedGroupKFold: the validation photos of
    eval_pipeline.py / train_detector.split."""
    from sklearn.model_selection import StratifiedGroupKFold
    inat = np.flatnonzero(df["source"] == "inat")
    y = pd.factorize(df["species"], sort=True)[0]
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    _, te = next(cv.split(inat, y[inat], df["group"].to_numpy()[inat]))
    m = np.zeros(len(df), bool)
    m[inat[te]] = True
    return m


def load_samples(a):
    """The analysis set: rows of samples.csv (the crops the head was trained on), sorted by group so that a group is
    one run of rows (the diverse ranking needs that). Returns (frame, signature of exactly these inputs)."""
    df = pd.read_csv(WORK / "samples.csv", low_memory=False)
    df["row"] = np.arange(len(df))
    keep = np.array([(ROOT / p).exists() for p in df["crop_path"]])
    if not keep.all():  # crops removed by hand since the head was trained
        print(f"samples.csv: {int((~keep).sum())} of {len(df)} crops are no longer on the disk, skipped", flush=True)
    if a.split != "all":
        val = val_mask(df)
        keep &= val if a.split == "val" else ~val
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


def load_head(split, dev, out):
    """dict(W, B, species of every class, cid, desc). 'all' = the deployed crop head. For train / val the head is
    refit without the validation photos (eval_pipeline.py's rule) so that 'val' images are unseen by it; cached."""
    def pack(sd, species, desc):
        return dict(W=sd["weight"], B=sd["bias"], species=species, cid={s: i for i, s in enumerate(species)}, desc=desc)

    if split == "all":
        species = [x["species"] for x in json.loads((CLS / "labels.json").read_text(encoding="utf-8"))]
        return pack(torch.load(CLS / "head.pt", map_location=dev, weights_only=True), species,
                    "head.pt (the deployed crop head; it was trained on every crop)")
    df = pd.read_csv(WORK / "samples.csv", low_memory=False)
    species = sorted(df["species"].unique())
    key = hashlib.sha1("\n".join(df["crop_path"]).encode()).hexdigest()
    f = out / "cache" / "head_without_val.pt"
    sd = torch.load(f, map_location=dev, weights_only=True) if f.exists() else None
    if sd is None or sd["key"] != key:
        from train_crop_classifier import fit
        print("fitting a head without the validation photos ...", flush=True)
        y = df["species"].map({s: i for i, s in enumerate(species)}).to_numpy()
        val = val_mask(df)
        X = np.load(WORK / "views.npy", mmap_mode="r")[:, 0].astype(np.float32)
        clf = fit(X[~val], y[~val])
        W = np.zeros((len(species), X.shape[1]), np.float32)
        B = np.full(len(species), -30.0, np.float32)  # a class with no training photo left: never predicted
        W[clf.classes_], B[clf.classes_] = clf.coef_, clf.intercept_
        f.parent.mkdir(parents=True, exist_ok=True)
        torch.save(dict(weight=torch.from_numpy(W), bias=torch.from_numpy(B), key=key), f)
        sd = torch.load(f, map_location=dev, weights_only=True)
    return pack(sd, species, "head refit without the fold-0 validation photos (not the deployed head)")


def load_input(rec):
    """uint8 [S, S, 3]: the crop head's input (fish_crop rule, as in explain_classes.py)."""
    path, x0, y0, x1, y1 = rec
    return np.asarray(F.classifier_input(F.load_rgb(ROOT / path), [x0, y0, x1, y1]))


def to_x(arr, dev):
    """uint8 [n, S, S, 3] -> float [n, 3, S, S] in [0, 1] (= fish_crop.to_array)."""
    return torch.from_numpy(np.ascontiguousarray(arr)).to(dev).permute(0, 3, 1, 2).float() / 255


def records(df, pos):
    return df.iloc[pos][["crop_path", "cx0", "cy0", "cx1", "cy1"]].to_numpy().tolist()


def input_loader(df, dev, limit=512):
    """-> load_x(positions): float inputs [n, 3, S, S]. Decoded crops are kept (about `limit` of them): the top images
    of a feature are needed again by the gradient, the ablation and the panel."""
    kept = {}

    def load_x(pos):
        if len(kept) + len(pos) > limit:  # evict before the call, never while its images are being collected
            kept.clear()
        for p in pos:
            if p not in kept:
                kept[p] = load_input(records(df, [p])[0])
        return to_x(np.stack([kept[p] for p in pos]), dev)
    return load_x


def batches(df, pos, bs, desc):
    """(positions, uint8 inputs) in order. Decoding runs on every core, one batch ahead of the GPU."""
    recs = records(df, pos)
    with ThreadPoolExecutor(os.cpu_count() or 4) as pool, tqdm(total=len(recs), desc=desc, unit="img") as bar:
        nxt = pool.map(load_input, recs[:bs])
        for k in range(0, len(recs), bs):
            cur = list(nxt)
            if k + bs < len(recs):
                nxt = pool.map(load_input, recs[k + bs:k + 2 * bs])
            yield pos[k:k + bs], np.stack(cur)
            bar.update(len(cur))


def guarded(fn, n, box):
    """fn(lo, hi) over [0, n) in chunks of box[0]; a CUDA out-of-memory error halves the chunk and retries."""
    lo = 0
    while lo < n:
        hi = min(n, lo + box[0])
        try:
            fn(lo, hi)
        except torch.cuda.OutOfMemoryError:
            if box[0] == 1:
                raise
            torch.cuda.empty_cache()
            box[0] = max(1, box[0] // 2)
            print(f"CUDA out of memory: batch size -> {box[0]}", flush=True)
            continue
        lo = hi


# ----------------------------------------------------------------------------------------------- pass 1: ranking

def merge(pool, cand, keep):
    """Rows of pool and cand ([*, width] each) -> the `keep` highest scores of every feature."""
    top, ix = torch.cat([pool["score"], cand["score"]]).topk(keep, dim=0)
    return {k: top if k == "score" else torch.cat([pool[k], cand[k]]).gather(0, ix) for k in pool}


def group_best(score, ginv, m):
    """score [B, width], group number of every row in [0, m) -> [m, width] row with the highest score."""
    B, width = score.shape
    ix = ginv[:, None].expand(B, width)
    best = torch.full((m, width), -torch.inf, device=score.device).scatter_reduce(0, ix, score, "amax")
    row = torch.arange(B, device=score.device)[:, None].expand(B, width)
    row = torch.where(score == best[ginv], row, B)
    return torch.full((m, width), B, device=score.device).scatter_reduce(0, ix, row, "amin")


def new_pools(width, keep, dev):
    def ranking():
        return dict(score=torch.full((keep, width), -torch.inf, device=dev),
                    img=torch.full((keep, width), -1, device=dev),
                    patch=torch.zeros((keep, width), dtype=torch.long, device=dev),
                    avg=torch.zeros((keep, width), device=dev))

    def total():
        return torch.zeros(width, dtype=torch.float64, device=dev)

    return dict(pure=ranking(), div=ranking(), carry=None, n=0, s1=total(), s2=total(), c1=total(), c2=total())


def push(s, score, patch, avg, img, gid, keep):
    """One batch into the running rankings of one point. score / patch / avg [B, width]: max over the patches, its
    position, mean over the patches; img, gid [B]: image position and group number (rows of a group are adjacent).
    pure = the top images. div = the top groups, each by its best image - explain_classes.pick() without holding
    every score: a group is ranked once its last row has passed; until then its best row waits in `carry`."""
    B, width = score.shape
    cand = dict(score=score, img=img[:, None].expand(B, width), patch=patch, avg=avg)
    s["pure"] = merge(s["pure"], cand, keep)
    ug, ginv = torch.unique_consecutive(gid, return_inverse=True)
    rows = group_best(score, ginv, len(ug))
    cg = {k: v.gather(0, rows) for k, v in cand.items()}
    c = s["carry"]
    if c is not None and c["gid"] == int(ug[0]):  # the waiting group goes on in this batch
        win = c["score"] > cg["score"][0]
        for k in cg:
            cg[k][0] = torch.where(win, c[k], cg[k][0])
    elif c is not None:
        cg = {k: torch.cat([c[k][None], v]) for k, v in cg.items()}
    if len(cg["score"]) > 1:
        s["div"] = merge(s["div"], {k: v[:-1] for k, v in cg.items()}, keep)
    s["carry"] = dict(gid=int(ug[-1]), **{k: v[-1].clone() for k, v in cg.items()})


def flush(s, keep):
    if s["carry"] is not None:
        s["div"] = merge(s["div"], {k: v[None] for k, v in s["carry"].items() if k != "gid"}, keep)
        s["carry"] = None


def finalize(s, n_patch):
    n, nt = s["n"], s["n"] * n_patch
    mu, cmu = s["s1"] / nt, s["c1"] / n
    out = dict(mu=mu, sd=(s["s2"] / nt - mu ** 2).clamp_min(0).sqrt(), cls_mu=cmu,
               cls_sd=(s["c2"] / n - cmu ** 2).clamp_min(0).sqrt())
    out = {k: v.float().cpu().numpy() for k, v in out.items()}
    for p in ("pure", "div"):
        for k, v in s[p].items():
            out[f"{p}_{k}"] = v.cpu().numpy()
    out["n_images"] = np.int64(n)
    return out


def collect(net, df, sig, points, keep, a, out, stop_after=None):
    """Pass 1 for `points` [(kind, block)] in ONE forward pass per batch. Per-image reductions happen inside the hooks,
    so no activation tensor outlives its batch. Returns {point: arrays}, or None when stopped (stop_after batches)."""
    dev, cache = net.dev, out / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    names = [f"{tag(k, net.norm)}_b{b + 1:02d}" for k, b in points]
    ck = cache / f"collect_{sig}.pt"
    st, pos = None, 0
    if a.resume and ck.exists():
        z = torch.load(ck, map_location=dev, weights_only=True)
        if z["points"] == names and z["keep"] == keep and z["n"] == len(df):
            st, pos = z["state"], z["pos"]
            print(f"resuming the ranking pass at image {pos} / {len(df)}", flush=True)
    if st is None:
        st = {n: new_pools(net.width(k), keep, dev) for n, (k, b) in zip(names, points)}
    gid = torch.as_tensor(pd.factorize(df["group"])[0], device=dev)
    last, red, box = max(b for _, b in points), {}, [a.batch]

    def reducer(name, kind):
        def fn(m, i, o):
            f = net.read(kind, o).float()
            sp, cl = f[:, net.pre:], f[:, 0].double()
            v, p = sp.max(1)
            red[name] = (v, p, sp.mean(1), sp.sum(1).double().sum(0), (sp * sp).sum(1).double().sum(0),
                         cl.sum(0), (cl * cl).sum(0))
        return fn

    def save(pos):
        tmp = ck.with_suffix(".tmp")
        torch.save(dict(points=names, keep=keep, n=len(df), pos=pos, state=st), tmp)
        tmp.replace(ck)

    with Hooks() as hk, torch.inference_mode():
        for name, (kind, b) in zip(names, points):
            hk.add(net.module(kind, b), reducer(name, kind))
        t_save, n_batch = time.time(), 0
        for idx, arr in batches(df, np.arange(pos, len(df)), a.batch, f"pass 1: ranking {len(points)} points"):
            parts = []

            def step(lo, hi):
                net.upto(to_x(arr[lo:hi], dev), last)
                parts.append((idx[lo:hi], dict(red)))
            guarded(step, len(idx), box)
            for ids, r in parts:  # the state changes only after the forward pass succeeded
                ii = torch.as_tensor(ids, device=dev)
                for name in names:
                    v, p, avg, s1, s2, c1, c2 = r[name]
                    s = st[name]
                    push(s, v, p, avg, ii, gid[ii], keep)
                    s["n"] += len(ids)
                    s["s1"] += s1
                    s["s2"] += s2
                    s["c1"] += c1
                    s["c2"] += c2
            n_batch += 1
            if stop_after and n_batch >= stop_after:
                save(int(idx[-1]) + 1)
                return None
            if time.time() - t_save > a.save_every:
                save(int(idx[-1]) + 1)
                t_save = time.time()
    res = {}
    for name, pt in zip(names, points):
        flush(st[name], keep)
        res[pt] = finalize(st[name], net.n_patch)
        np.savez(cache / f"rank_{sig}_{name}.npz", **res[pt])
    ck.unlink(missing_ok=True)
    return res


def ensure_ranks(net, df, sig, points, keep, a, out):
    """Rankings of every point: from the cache when it holds these exact inputs, else one pass for all the others."""
    res, todo = {}, []
    for kind, b in points:
        f = out / "cache" / f"rank_{sig}_{tag(kind, net.norm)}_b{b + 1:02d}.npz"
        if f.exists() and not a.fresh:
            z = dict(np.load(f))
            if z["pure_score"].shape[0] >= keep and int(z["n_images"]) == len(df):
                res[(kind, b)] = z
                continue
        todo.append((kind, b))
    if todo:
        res.update(collect(net, df, sig, todo, keep, a, out))
    else:
        print(f"pass 1: rankings of {len(points)} points from the cache", flush=True)
    return res


# ----------------------------------------------------------------------------------------------- pass 2: maps

@torch.inference_mode()
def collect_maps(net, df, want, bs):
    """want {point: (features [n], image positions [n, K], -1 = none)} ->
    maps {point: [n, K, N]}, cls {point: [n, K]} (NaN where there is no image), tiles uint8, {position: tile number}."""
    plan = {}
    for pt, (feats, img) in want.items():
        flat = img.reshape(-1)
        slot = np.flatnonzero(flat >= 0)
        o = np.argsort(flat[slot], kind="stable")
        plan[pt] = (flat[slot][o], np.repeat(feats, img.shape[1])[slot][o], slot[o],
                    np.full((flat.size, net.n_patch), np.nan, np.float32), np.full(flat.size, np.nan, np.float32))
    need = np.unique(np.concatenate([p[0] for p in plan.values()]))
    tiles = np.zeros((len(need), TILE, TILE, 3), np.uint8)
    cur, box, last = {}, [bs], max(b for _, b in want)

    def gather(pt):
        def fn(m, i, o):
            bi, fi, sl = cur[pt]
            if len(sl):
                f = net.read(pt[0], o)
                plan[pt][3][sl] = f[bi, net.pre:, fi].float().cpu().numpy()
                plan[pt][4][sl] = f[bi, 0, fi].float().cpu().numpy()
        return fn

    with Hooks() as hk:
        for pt in want:
            hk.add(net.module(*pt), gather(pt))
        k = 0
        for idx, arr in batches(df, need, bs, f"pass 2: maps of {sum(len(v[0]) for v in want.values())} features"):
            for j, im in enumerate(arr):
                tiles[k + j] = np.asarray(Image.fromarray(im).resize((TILE, TILE), Image.BICUBIC))
            k += len(arr)

            def step(lo, hi):
                for pt, (im, fe, sl, _, _) in plan.items():
                    i0, i1 = np.searchsorted(im, [idx[lo], idx[hi - 1] + 1])
                    cur[pt] = (torch.as_tensor(np.searchsorted(idx[lo:hi], im[i0:i1]), device=net.dev),
                               torch.as_tensor(fe[i0:i1], device=net.dev), sl[i0:i1])
                net.upto(to_x(arr[lo:hi], net.dev), last)
            guarded(step, len(idx), box)
    maps = {pt: plan[pt][3].reshape(*want[pt][1].shape, net.n_patch) for pt in want}
    cls = {pt: plan[pt][4].reshape(want[pt][1].shape) for pt in want}
    return maps, cls, tiles, {int(p): i for i, p in enumerate(need)}


# ----------------------------------------------------------------------------------------------- gradient

def gradients(net, kind, b, f, x01, patch):
    """d activation[image, patch, f] / d input pixels, one target per image. x01 [K, 3, S, S] in [0, 1], patch [K].
    The target is an internal activation, never a class logit. Only the input gets a gradient (the parameters are
    frozen), and one backward pass serves the batch: an image's activation does not depend on the other images."""
    if not torch.is_grad_enabled() or torch.is_inference_mode_enabled():
        raise RuntimeError("gradient analysis needs autograd: torch.no_grad() / torch.inference_mode() is active")
    x = x01.detach().clone().requires_grad_(True)
    act = net.feat(x, kind, b)[torch.arange(len(x), device=x.device), net.pre + patch, f]
    (g,) = torch.autograd.grad(act.sum(), x)
    return g.detach(), act.detach()


def grad_view(g, x, view):
    """One gradient [3, S, S] as an image (uint8 [S, S, 3]). Every view is scaled by this image's own 99.9th
    percentile, so brightness compares positions inside a tile, not tiles; the raw gradient is in the .npz."""
    def q(v):
        return max(float(np.quantile(np.abs(v), 0.999)), 1e-20)

    if view == "abs":
        h = np.abs(g).sum(0)
        return (HOT[(np.clip(h / q(h), 0, 1) * 255).astype(np.uint8)] * 255).astype(np.uint8)
    if view == "gxi":  # gradient x (input - mean color): the letterbox fill is the zero of the model's input
        v = (g * (x - np.asarray(IMAGENET_MEAN, np.float32)[:, None, None])).sum(0)
        t = np.clip(v / q(v), -1, 1)[..., None]
        al = np.sqrt(np.abs(t))  # opacity = sqrt(|value|): small contributions stay visible
        return (127.5 * (1 - al) + np.where(t > 0, WARM, COOL) * al).astype(np.uint8)
    s = np.clip(g / q(g), -1, 1).transpose(1, 2, 0)
    im = 0.5 + 0.5 * s if view == "signed" else np.clip(s, 0, 1) if view == "pos" else np.clip(-s, 0, 1)
    return (im * 255).astype(np.uint8)


def grad_stats(g, patch, net):
    """Share of the gradient's L1 mass inside the target patch and inside the 3 x 3 patches around it."""
    m, P = np.abs(g).sum(0), net.patch
    r, c = divmod(int(patch), net.grid)
    tot = max(float(m.sum()), 1e-30)
    return tuple(float(m[max(0, r - k) * P:(r + k + 1) * P, max(0, c - k) * P:(c + k + 1) * P].sum() / tot)
                 for k in (0, 1))


# ----------------------------------------------------------------------------------------------- activation max.

def maximize(net, kind, b, f, a, sd, seed, init=None, patch=None):
    """Optimize the INPUT so that feature f grows; the model stays frozen (no parameter is given to the optimizer).
    image = sigmoid(z); every step: random shift of the image (jitter), loss = -objective / sd + tv * total
    variation + l2 * mean((image - 0.5)^2); every `am_blur_every` steps z is Gaussian-blurred (high frequencies
    out). objective = the activation; for an MLP neuron the GELU input (Net.feat(before=True)) unless --am-raw.
    Target: mean over the spatial patches (patch None) or one patch [R]. `init` [R, 3, S, S] or None = noise.
    Returns final images [R, 3, S, S], curve [steps + 1, R] of the activation itself on the un-shifted image,
    snapshots."""
    from torchvision.transforms.functional import gaussian_blur
    dev, R = net.dev, a.am_runs
    gen = torch.Generator().manual_seed(seed)
    if init is None:
        z = (torch.randn(R, 3, net.size, net.size, generator=gen) * a.am_noise).to(dev)
    else:
        z = torch.logit(init.to(dev).clamp(0.02, 0.98))
    z.requires_grad_(True)
    opt = torch.optim.Adam([z], lr=a.am_lr)

    def value(img, before=False):
        v = net.feat(img, kind, b, before)[:, net.pre:, f]
        return v.mean(1) if patch is None else v[torch.arange(R, device=dev), patch]

    curve, snaps = [], {}
    snap_at = set(np.linspace(0, a.am_steps, 6).round().astype(int).tolist())
    for step in range(a.am_steps + 1):
        with torch.no_grad():
            img = torch.sigmoid(z)
            curve.append(value(img).cpu())
            if step in snap_at:
                snaps[step] = img.cpu()
        if step == a.am_steps:
            break
        dy, dx = torch.randint(-a.am_jitter, a.am_jitter + 1, (2,), generator=gen).tolist()
        img = torch.sigmoid(z)
        act = value(torch.roll(img, (dy, dx), (2, 3)), before=not a.am_raw)
        tv = (img[..., 1:, :] - img[..., :-1, :]).abs().mean((1, 2, 3)) + \
             (img[..., :, 1:] - img[..., :, :-1]).abs().mean((1, 2, 3))
        loss = (-act / sd + a.am_tv * tv + a.am_l2 * ((img - 0.5) ** 2).mean((1, 2, 3))).sum()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if a.am_blur > 0 and (step + 1) % a.am_blur_every == 0 and step + 1 < a.am_steps:
            with torch.no_grad():
                z.copy_(gaussian_blur(z, 5, a.am_blur))
    return torch.sigmoid(z).detach().cpu(), torch.stack(curve).numpy(), snaps


def save_am(out, rec, final, curve, snaps, natural):
    """final.png (lossless strip of the runs), steps.jpg (rows = runs, columns = snapshots), curve.png, .json."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    d = out / "activation_maximization"
    d.mkdir(parents=True, exist_ok=True)

    def u8(t):
        return (t.permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)

    def small(t):
        return np.asarray(Image.fromarray(u8(t)).resize((112, 112), Image.BICUBIC))

    name = f"{rec['id']}_{rec['target']}_{rec['init']}"
    Image.fromarray(np.concatenate([u8(t) for t in final], 1)).save(d / f"{name}_final.png")
    steps = sorted(snaps)
    sheet = np.concatenate([np.concatenate([small(snaps[s][r]) for s in steps], 1) for r in range(len(final))], 0)
    Image.fromarray(sheet).save(d / f"{name}_steps.jpg", quality=90)
    fig, ax = plt.subplots(figsize=(5.2, 3.0), dpi=110)
    for r in range(curve.shape[1]):
        ax.plot(curve[:, r], lw=1.4, label=f"run {r + 1}")
    ax.axhline(natural[0], color="0.4", ls="--", lw=1, label=natural[1])
    ax.set_xlabel("iteration")
    ax.set_ylabel(f"activation ({rec['target']})")
    ax.set_title(f"block {rec['block']} {rec['kind']} {rec['index']} - on the un-shifted image", fontsize=9)
    ax.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(d / f"{name}_curve.png")
    plt.close(fig)
    rec.update(final=f"activation_maximization/{name}_final.png", curve=f"activation_maximization/{name}_curve.png",
               steps_image=f"activation_maximization/{name}_steps.jpg", snapshot_steps=steps)
    (d / f"{name}.json").write_text(json.dumps(rec, indent=1, ensure_ascii=False), encoding="utf-8")


# ----------------------------------------------------------------------------------------------- ablation

def ablate(net, W, B, kind, b, sets, x, tgt, mu, cls_mu, bs):
    """Replace features INSIDE the network and run everything after them again.
    sets: feature-index lists (sets[0] = the selected features, the others = random baselines).
    For every set x image x scope (patch tokens / CLS token / both) x replacement (0 / dataset mean of that token
    type) the hook on the point's own module rewrites its output; block l's remaining operations and all later
    blocks, the final norm and the head are then computed from the modified tensor by the model's normal forward.
    Register tokens (none in this model) are left as they are.
    Returns log-odds / prediction without the edit [n], with it [sets, n, scope, repl], and the largest change of the
    un-edited logits measured after the hooks are gone (0 = inference is back to normal)."""
    dev, n, S = net.dev, len(x), len(sets)
    mask = torch.zeros(S, net.width(kind), dtype=torch.bool, device=dev)
    for s, fs in enumerate(sets):
        mask[s, list(fs)] = True
    shape = (S, n, len(SCOPES), len(REPL))
    js, ji, jc, jr = [torch.as_tensor(v.reshape(-1), device=dev) for v in np.indices(shape)]
    vp, vc = torch.stack([torch.zeros_like(mu), mu]), torch.stack([torch.zeros_like(cls_mu), cls_mu])
    lo, pred, cur = torch.empty(len(js), device=dev), torch.empty(len(js), dtype=torch.long, device=dev), {}

    def head(e):
        return nnf.normalize(e.float(), dim=1) @ W.T + B

    def edit(m, i, o):
        o = o.clone()
        o[:, net.pre:] = torch.where(cur["mp"][:, None], cur["vp"][:, None], o[:, net.pre:])
        o[:, 0] = torch.where(cur["mc"], cur["vc"], o[:, 0])
        return o

    with torch.inference_mode():
        lg0 = head(net.embed(x))
        with Hooks() as hk:
            hk.add(net.module(kind, b), edit)

            def step(a0, a1):
                m, scope = mask[js[a0:a1]], jc[a0:a1]
                cur.update(mp=m & (scope != 1)[:, None], mc=m & (scope != 0)[:, None],
                           vp=vp[jr[a0:a1]], vc=vc[jr[a0:a1]])
                lg = head(net.embed(x[ji[a0:a1]]))
                lo[a0:a1] = log_odds(lg).gather(1, tgt[ji[a0:a1]][:, None])[:, 0]
                pred[a0:a1] = lg.argmax(1)
            guarded(step, len(js), [bs])
        restored = (head(net.embed(x)) - lg0).abs().max().item()
        lo0 = log_odds(lg0).gather(1, tgt[:, None])[:, 0]
    return (lo0.cpu().numpy(), lg0.argmax(1).cpu().numpy(), lo.view(shape).cpu().numpy(),
            pred.view(shape).cpu().numpy(), restored)


def ablation_table(lo0, pred0, lo, pred):
    """-> (summary {scope_repl: ...}, per-image rows). drop = log-odds before - after (positive: the edit hurts).
    rand_* = the same edit on the random sets; rand_ge = share of them with a drop at least as large."""
    drop = lo0[None, :, None, None] - lo
    summ, rows = {}, []
    for c, scope in enumerate(SCOPES):
        for r, rp in enumerate(REPL):
            sel, rnd = drop[0, :, c, r], drop[1:, :, c, r]
            per_set = rnd.mean(1)
            summ[f"{scope}_{rp}"] = dict(drop=float(sel.mean()), rand_mean=float(per_set.mean()),
                                         rand_std=float(per_set.std()), rand_ge=float((per_set >= sel.mean()).mean()),
                                         pred_changed=int((pred[0, :, c, r] != pred0).sum()), images=int(len(lo0)))
            for i in range(len(lo0)):
                rows.append(dict(image=i, scope=scope, replace=rp, log_odds=float(lo0[i]),
                                 log_odds_ablated=float(lo[0, i, c, r]), drop=float(sel[i]),
                                 rand_mean=float(rnd[:, i].mean()), rand_std=float(rnd[:, i].std()),
                                 rand_ge=float((rnd[:, i] >= sel[i]).mean()), pred=int(pred0[i]),
                                 pred_ablated=int(pred[0, i, c, r])))
    return summ, rows


# ----------------------------------------------------------------------------------------------- panels

_fonts = threading.local()


def font(size=12):
    cache = _fonts.__dict__.setdefault("f", {})
    if size not in cache:
        for name in ("malgun.ttf", "NanumGothic.ttf", "arial.ttf", "DejaVuSans.ttf"):
            try:
                cache[size] = ImageFont.truetype(name, size)
                break
            except OSError:
                continue
        else:
            cache[size] = ImageFont.load_default()
    return cache[size]


def clip_text(s, w, f):
    if f.getlength(s) <= w:
        return s
    while s and f.getlength(s + "..") > w:
        s = s[:-1]
    return s + ".."


def heat(tile, m, scale, color):
    """Dimmed gray tile with a map [G, G] blended in: opacity = value / scale (one scale for the whole panel).
    Nearest-neighbour upsampling: a cell of the picture is exactly one patch token."""
    a = np.asarray(Image.fromarray(np.clip(m / scale, 0, 1).astype(np.float32)).resize((TILE, TILE), Image.NEAREST))
    gray = tile.mean(-1, keepdims=True) * 0.5 + 24
    return (gray * (1 - a[..., None]) + np.asarray(color, np.float32) * a[..., None]).astype(np.uint8)


def mark(tile, r, c, grid):
    """The patch of the maximum: token (r, c) covers pixels [r P, (r + 1) P) x [c P, (c + 1) P) of the input."""
    im = Image.fromarray(tile)
    k = TILE / grid
    d = ImageDraw.Draw(im)
    d.rectangle([c * k - 2, r * k - 2, (c + 1) * k + 1, (r + 1) * k + 1], outline=(0, 0, 0))
    d.rectangle([c * k - 1, r * k - 1, (c + 1) * k, (r + 1) * k], outline=(255, 255, 255))
    return np.asarray(im)


def panel(rec, tiles, maps, grid, grads=None, xs=None, views=(), size=TILE):
    """Rows = views, columns = the top images in rank order (the same image in every row).
    tiles None = gradient rows only, at `size` pixels (the full-resolution gradient sheet)."""
    top, K = rec["top"], len(rec["top"])
    rows = []
    if tiles is not None:
        maps = np.asarray(maps).reshape(K, grid, grid)  # token = row * grid + col
        rows.append(("image", [mark(t, *p["patch"], grid) for t, p in zip(tiles, top)]))
        rows.append(("act +", [heat(t, m, rec["scale"], WARM) for t, m in zip(tiles, maps)]))
        if rec["kind"] == "token":  # after GELU an MLP neuron is never below -0.17: no negative row
            rows.append(("act -", [heat(t, -m, rec["scale"], COOL) for t, m in zip(tiles, maps)]))
    if grads is not None:
        def fit(u):
            return u if u.shape[0] == size else np.asarray(Image.fromarray(u).resize((size, size), Image.LANCZOS))
        rows += [(GRAD_LABEL[v], [fit(grad_view(g, x, v)) for g, x in zip(grads, xs)]) for v in views]
    f, small = font(13), font(11)
    cap = 30 if tiles is not None else 0
    abl = rec.get("ablation", {}).get("images") if tiles is not None else None
    W = max(LABEL_W + K * (size + GAP), 940 if tiles is not None else 0)
    H = 24 + len(rows) * (size + GAP) + cap + (46 if abl else 0)
    im = Image.new("RGB", (W, H), (255, 255, 255))
    d = ImageDraw.Draw(im)
    title = [f"Block {rec['block']:02d}", f"MLP neuron {rec['index']}" if rec["kind"] == "mlp" else
             f"token feature {rec['index']} | {'after final LayerNorm' if rec['norm'] == 'final' else 'pre-norm'}",
             f"top-{K} {'one per group' if rec['select'] == 'diverse' else 'by activation'}",
             f"color scale 0..{rec['scale']:.3g}", f"set mean {rec['dataset_mean']:.3g} sd {rec['dataset_std']:.3g}"]
    if grads is not None:
        title.append(f"grad of: {rec['gradient']['target']}")
    d.text((4, 3), " | ".join(title), font=f, fill=(0, 0, 0))
    y = 24
    for n, (label, cells) in enumerate(rows):
        d.text((4, y + size // 2 - 8), label, font=f, fill=(0, 0, 0))
        for k, cell in enumerate(cells):
            im.paste(Image.fromarray(cell), (LABEL_W + k * (size + GAP), y))
        y += size + GAP
        if n == 0 and cap:
            for k, p in enumerate(top):
                x = LABEL_W + k * (size + GAP)
                d.text((x, y - 3), clip_text(p["korean"] or p["species"], size, small), font=small, fill=(0, 0, 0))
                d.text((x, y + 10), f"max {p['max']:.3g} r{p['patch'][0]} c{p['patch'][1]}", font=small,
                       fill=(90, 90, 90))
            y += cap
    if abl:
        d.text((4, y), "ablation", font=f, fill=(0, 0, 0))
        d.text((4, y + 15), "d log-odds", font=small, fill=(90, 90, 90))
        d.text((4, y + 28), "(random)", font=small, fill=(90, 90, 90))
        for k, r in enumerate(abl):
            x = LABEL_W + k * (size + GAP)
            for n, s in enumerate(SCOPES):
                d.text((x, y + 14 * n), f"{s} {r[s]:+.2f} ({r[s + '_rand']:+.2f})", font=small,
                       fill=(170, 30, 0) if r["changed"] and s == "all" else (0, 0, 0))
    return im


# ----------------------------------------------------------------------------------------------- report

PAGE = """<!doctype html><html lang="ko"><meta charset="utf-8">
<meta name="viewport" content="width=device-width"><title>DINOv2 내부 feature 반응 패턴</title>
<style>body{font:15px/1.5 system-ui;margin:24px auto;max-width:1300px;padding:0 16px}
article{margin:26px 0;border-top:1px solid #ccc}h2{font-size:18px;margin:10px 0 0}h2 small{font-weight:400;color:#555}
p{margin:2px 0 8px;color:#444}img{max-width:100%;height:auto}#bar{position:sticky;top:0;background:#fff;padding:8px 0;
border-bottom:1px solid #ddd;display:flex;flex-wrap:wrap;gap:8px;align-items:center;z-index:2}
select,input,button{font:inherit;padding:4px 8px}input[type=text]{width:190px}table{border-collapse:collapse;font-size:13px}
td,th{border:1px solid #ddd;padding:2px 7px;text-align:right}td.l,th.l{text-align:left}.am{display:flex;flex-wrap:wrap;
gap:10px;align-items:flex-start;margin:6px 0}.am figure{margin:0}.am figcaption{font-size:12px;color:#555}
details{margin:6px 0}.note li{margin:2px 0}a{color:#0b57d0}.warn{color:#a33}</style>
<h1>DINOv2 내부 feature 반응 패턴</h1>
<p>고정된 DINOv2 ViT-S/14 백본 안의 <b>feature 하나</b>가 어떤 이미지 패턴에 반응하는지 보여 줍니다. 카드 하나가 Transformer Block 하나의
feature 하나이고, 이미지는 <b>어종과 무관하게 그 feature의 activation이 높은 순서</b>로 골랐습니다
(어종 점수로 고르는 <a href="../class_patterns/index.html">어종별 반응 패턴</a>과 다릅니다).</p>
<details class="note"><summary>읽는 법과 한계</summary><ul>
<li><b>token feature</b> = Block 출력(residual stream)의 한 좌표(0~@@DIM1@@), <b>MLP neuron</b> = Block 안 MLP의 GELU 뒤·두 번째 Linear 앞
hidden 유닛(0~@@HID1@@). Block 번호는 1부터, feature·neuron 번호와 패치 (행, 열)은 0부터 셉니다.</li>
<li><b>image</b>: 분류기 입력(224×224), 흰 네모 = activation이 최대인 패치. <b>act +</b> / <b>act −</b>: 패치 격자(@@GRID@@×@@GRID@@) 위의 양·음
activation. 색 농도는 카드 안의 모든 이미지가 같은 척도(카드 제목의 color scale)를 씁니다. CLS 토큰은 지도에 없습니다.</li>
<li><b>순수 순위</b>는 activation이 높은 이미지 그대로, <b>그룹 분산</b>은 촬영 그룹(영상·수족관)마다 가장 높은 1장만 씁니다.
같은 영상의 거의 같은 프레임이 줄을 채우는 것을 막습니다.</li>
<li><b>grad</b> 행은 선택한 activation 하나를 입력 픽셀로 미분한 값입니다(회색 = 0). 국소 민감도이지 이미지 복원이 아니며,
DeconvNet과 수학적으로 같지 않습니다. 밝기는 이미지마다 따로 정규화했습니다.</li>
<li><b>Activation Maximization</b> 이미지는 주어진 정규화 조건에서 activation을 키우는 입력일 뿐, 학습 이미지의 복원도
그 유닛의 유일한 의미도 아닙니다.</li>
<li><b>ablation</b>은 그 feature를 Block 안에서 0(또는 평균)으로 바꾸고 이후 Block을 모두 다시 계산했을 때 해당 어종 log-odds가
얼마나 떨어지는지입니다. 괄호 안은 같은 Block의 무작위 feature를 같은 방식으로 바꿨을 때의 평균입니다. 분포 밖 표현이 생길 수
있으므로 '개입에 대한 민감도'로 읽어야 합니다. 마지막 Block에서는 패치 토큰을 바꿔도 CLS에 전달될 경로가 없어 0입니다.</li>
<li>activation이 높다고 분류에 중요한 것은 아닙니다. 패치 위치의 activation이 그 패치 픽셀에서만 온 것도 아닙니다
(self-attention이 다른 토큰의 정보를 섞습니다). feature 하나가 여러 개념에 반응할 수 있고, residual stream의 좌표는
MLP neuron과 달리 특별한 기준축이 아닙니다.</li>
<li>이미지는 모두 분류 헤드의 학습 crop입니다(백본은 이 데이터로 학습한 적이 없습니다). 보지 못한 이미지에서도 같다는
뜻은 아닙니다. 선명하고 보기 좋은 패턴이 곧 충실한 설명도 아닙니다.</li></ul></details>
<div id="bar"><select id="kind"><option value="">token + MLP</option><option value="token">token feature</option>
<option value="mlp">MLP neuron</option></select>
<select id="blk"><option value="">모든 Block</option></select>
<select id="sel"><option value="">순위 방식 전체</option><option value="pure">순수 순위</option><option value="diverse">그룹 분산</option></select>
<input type="text" id="ix" placeholder="번호: 123, 10-40">
<input type="text" id="q" placeholder="어종(한글명·학명) 검색">
<select id="sort"><option value="id">Block·번호순</option><option value="mx">최대 activation 큰 순</option>
<option value="z">표준화 최대값(z) 큰 순</option><option value="mk">top-K 평균 activation 큰 순</option>
<option value="ab">ablation 점수 하락 큰 순 (patch+CLS)</option><option value="abp">ablation 점수 하락 큰 순 (patch)</option>
<option value="abx">ablation: 무작위 대비 큰 순</option><option value="ns">어종 수 적은 순</option>
<option value="nsd">어종 수 많은 순</option><option value="amg">Activation Max. 증가 큰 순</option></select>
<label><input type="checkbox" id="hg"> gradient</label><label><input type="checkbox" id="ha"> act. max.</label>
<label><input type="checkbox" id="hb"> ablation</label>
<button id="prev">◀</button><span id="pg"></span><button id="next">▶</button></div>
<p id="count"></p><div id="list"></div>@@JOINT@@
<script>const D=@@DATA@@,SP=@@SPECIES@@,PER=20;let page=0,view=[];
const $=i=>document.getElementById(i),esc=s=>String(s).replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
const fx=(v,n=2)=>v==null?'':(+v).toFixed(n),sg=v=>v==null?'':(v>=0?'+':'')+(+v).toFixed(2);
D.forEach(d=>{d.q=d.t.map(t=>SP[t[0]].join(' ')).join(' ').toLowerCase()});
[...new Set(D.map(d=>d.b))].sort((a,b)=>a-b).forEach(b=>$('blk').add(new Option('Block '+b,b)));
function idx(txt){const p=txt.split(/[ ,]+/).filter(Boolean).map(s=>s.split('-').map(Number));
 return p.length?i=>p.some(r=>r.length>1?i>=r[0]&&i<=r[1]:i===r[0]):null}
const A=(d,k)=>d.ab?d.ab[k]:null,KEY={mx:d=>d.mx,z:d=>d.z,mk:d=>d.mk,ab:d=>A(d,'all_zero')&&A(d,'all_zero').drop,
 abp:d=>A(d,'patch_zero')&&A(d,'patch_zero').drop,abx:d=>A(d,'all_zero')&&A(d,'all_zero').drop-A(d,'all_zero').rand_mean,
 ns:d=>-d.ns,nsd:d=>d.ns,amg:d=>d.am.length?Math.max(...d.am.map(m=>m.gain)):null};
function apply(){const k=$('kind').value,b=$('blk').value,s=$('sel').value,q=$('q').value.trim().toLowerCase(),ix=idx($('ix').value);
 view=D.filter(d=>(!k||d.k===k)&&(!b||d.b==b)&&(!s||d.s===s)&&(!ix||ix(d.i))&&(!q||d.q.includes(q))&&(!$('hg').checked||d.g)
  &&(!$('ha').checked||d.am.length)&&(!$('hb').checked||d.ab));
 const key=KEY[$('sort').value];if(key){view=view.filter(d=>key(d)!=null);view.sort((x,y)=>key(y)-key(x))}page=0;draw()}
function card(d){const unit=d.k==='mlp'?'MLP neuron':'token feature',nm=d.k==='mlp'?'GELU 뒤':d.n==='final'?'최종 LayerNorm 뒤':'pre-norm';
 let h=`<article><h2>Block ${String(d.b).padStart(2,'0')} · ${unit} ${d.i} <small>(${nm} · ${d.s==='diverse'?'그룹 분산':'순수 순위'} top-${d.t.length})</small></h2>`;
 h+=`<p>최대 activation ${fx(d.mx)} (z ${fx(d.z,1)}) · top-${d.t.length} 평균 ${fx(d.mk)} · 분석 집합 평균 ${fx(d.mu)} / 표준편차 ${fx(d.sd)} · 어종 ${d.ns}종 · 그룹 ${d.ng}개`;
 if(d.ab){const a=d.ab;h+=`<br>ablation(0으로 교체, top 이미지 평균 log-odds 하락): patch ${sg(a.patch_zero.drop)} (무작위 ${sg(a.patch_zero.rand_mean)}) · CLS ${sg(a.cls_zero.drop)} (${sg(a.cls_zero.rand_mean)}) · patch+CLS ${sg(a.all_zero.drop)} (${sg(a.all_zero.rand_mean)}) · 예측 변경 ${a.all_zero.pred_changed}/${a.all_zero.images}`;
  if(d.abs)h+=`<br>무작위 이미지 ${d.abs.all_zero.images}장: patch+CLS ${sg(d.abs.all_zero.drop)} (무작위 ${sg(d.abs.all_zero.rand_mean)})`}
 h+=`</p><img loading="lazy" width="${d.w}" height="${d.h}" src="${esc(d.p)}">`;
 d.am.forEach(m=>{h+=`<div class="am"><figure><img loading="lazy" src="${esc(m.final)}"><figcaption>Activation Maximization 결과 (${m.target==='mean'?'전체 패치 평균':'패치 r'+m.patch[0]+' c'+m.patch[1]}, 시작: ${m.init==='noise'?'무작위 노이즈':'기존 이미지'}, ${m.steps} step, TV ${m.tv}, blur ${m.blur}) · activation ${fx(m.a0)} → ${fx(m.a1)}</figcaption></figure><figure><img loading="lazy" src="${esc(m.curve)}"><figcaption><a href="${esc(m.steps_image)}">중간 과정 이미지</a></figcaption></figure></div>`});
 h+=`<details><summary>이미지별 수치</summary><table><tr><th>#</th><th class="l">한글명</th><th class="l">학명</th><th class="l">그룹</th><th>최대</th><th>평균</th><th>CLS</th><th>패치 (행,열)</th>${d.g?'<th>grad 패치 내 비율</th>':''}${d.ab?'<th>Δ patch</th><th>Δ CLS</th><th>Δ patch+CLS</th><th>무작위</th><th>예측</th>':''}</tr>`;
 d.t.forEach((t,i)=>{h+=`<tr><td>${i+1}</td><td class="l">${esc(SP[t[0]][1])}</td><td class="l"><i>${esc(SP[t[0]][0])}</i></td><td class="l">${esc(t[1])}</td><td>${fx(t[2])}</td><td>${fx(t[3])}</td><td>${fx(t[4])}</td><td>${t[5]},${t[6]}</td>${d.g?`<td>${fx(d.gi[i],3)}</td>`:''}${d.ab?`<td>${sg(d.abi[i][0])}</td><td>${sg(d.abi[i][1])}</td><td>${sg(d.abi[i][2])}</td><td>${sg(d.abi[i][3])}</td><td>${d.abi[i][4]?'<span class="warn">바뀜</span>':'유지'}</td>`:''}</tr>`});
 h+=`</table><p>${d.g?`<a href="${esc(d.g)}">gradient 원본 크기</a> · `:''}<a href="${esc(d.raw)}">raw 데이터(.npz)</a>${d.abc?` · <a href="${esc(d.abc)}">ablation CSV</a>`:''}</p></details></article>`;return h}
function draw(){const n=Math.max(1,Math.ceil(view.length/PER));page=Math.min(Math.max(page,0),n-1);
 $('count').textContent=`${view.length}개 패널 (전체 ${D.length}개)`;$('pg').textContent=`${page+1} / ${n}`;
 $('list').innerHTML=view.slice(page*PER,page*PER+PER).map(card).join('')}
['kind','blk','sel','sort','hg','ha','hb'].forEach(i=>$(i).onchange=apply);['ix','q'].forEach(i=>$(i).oninput=apply);
$('prev').onclick=()=>{page--;draw();scrollTo(0,0)};$('next').onclick=()=>{page++;draw();scrollTo(0,0)};apply()</script></html>"""

JOINT_HEAD = ("<h2>여러 feature 동시 ablation</h2><table><tr><th class='l'>Block · 종류</th><th class='l'>feature</th>"
              "<th>이미지</th><th>Δ patch</th><th>Δ CLS</th><th>Δ patch+CLS</th><th>무작위 집합 (patch+CLS)</th>"
              "<th>예측 변경</th></tr>")


def compact(o):
    """Floats to 4 decimals, for the data embedded in the page."""
    if isinstance(o, dict):
        return {k: compact(v) for k, v in o.items()}
    if isinstance(o, list):
        return [compact(v) for v in o]
    return round(o, 4) if isinstance(o, float) else o


def write_report(out, net):
    """summary.csv + index.html from every result under `out` (results of earlier runs included)."""
    recs = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(out.glob("block_*/*/*.json"))]
    ams = {}
    for p in sorted((out / "activation_maximization").glob("*.json")):
        r = json.loads(p.read_text(encoding="utf-8"))
        ams.setdefault(r["id"], []).append(r)
    mean = lambda v: float(np.mean(v))
    species, data, rows = {}, [], []
    for r in recs:
        top, am, ab, g = r["top"], ams.get(r["id"], []), r.get("ablation"), r.get("gradient")
        for t in top:
            species.setdefault((t["species"], t["korean"]), len(species))
        mx, mk = top[0]["max"], mean([t["max"] for t in top])
        z = (mx - r["dataset_mean"]) / max(r["dataset_std"], 1e-12)
        ns, ng = len({t["species"] for t in top}), len({t["group"] for t in top})
        data.append(dict(
            id=r["id"], b=r["block"], k=r["kind"], n=r["norm"], i=r["index"], s=r["select"], p=r["panel"],
            w=r["panel_size"][0], h=r["panel_size"][1], mx=mx, mk=mk, z=z, mu=r["dataset_mean"], sd=r["dataset_std"],
            ns=ns, ng=ng, raw=r["raw"], g=g["sheet"] if g else None,
            gi=[x["in_patch"] for x in g["images"]] if g else None,
            t=[[species[(t["species"], t["korean"])], t["group"], t["max"], t["mean"], t["cls"], *t["patch"]]
               for t in top],
            am=[dict(final=m["final"], curve=m["curve"], steps_image=m["steps_image"], target=m["target"],
                     init=m["init"], patch=m["patch_rc"], steps=m["steps"], tv=m["tv"], blur=m["blur"],
                     a0=mean(m["initial"]),
                     a1=mean(m["final_activation"]), gain=mean(m["final_activation"]) - mean(m["initial"])) for m in am],
            ab=ab["top"] if ab else None, abs=ab.get("sample") if ab else None, abc=ab["csv"] if ab else None,
            abi=[[x["patch"], x["cls"], x["all"], x["all_rand"], x["changed"]] for x in ab["images"]] if ab else None))
        row = dict(id=r["id"], block=r["block"], kind=r["kind"], norm=r["norm"], index=r["index"], select=r["select"],
                   images=len(top), max_activation=mx, mean_top_max=mk, mean_top_mean=mean([t["mean"] for t in top]),
                   dataset_mean=r["dataset_mean"], dataset_std=r["dataset_std"], z_max=z, n_species=ns, n_groups=ng,
                   top_species=top[0]["species"], top_korean=top[0]["korean"], top_group=top[0]["group"],
                   species="; ".join(dict.fromkeys(t["species"] for t in top)),
                   grad_in_patch=mean([x["in_patch"] for x in g["images"]]) if g else None,
                   grad_in_3x3=mean([x["in_3x3"] for x in g["images"]]) if g else None)
        for m in am:
            k = f"am_{m['target']}_{m['init']}"
            row[f"{k}_initial"], row[f"{k}_final"] = mean(m["initial"]), mean(m["final_activation"])
        for name in ("top", "sample") if ab else ():
            for k, v in (ab.get(name) or {}).items():
                row.update({f"abl_{name}_{k}_drop": v["drop"], f"abl_{name}_{k}_rand": v["rand_mean"],
                            f"abl_{name}_{k}_rand_std": v["rand_std"], f"abl_{name}_{k}_pred_changed": v["pred_changed"]})
        row["panel"] = r["panel"]
        rows.append(row)
    pd.DataFrame(rows).round(5).to_csv(out / "summary.csv", index=False, encoding="utf-8-sig")
    joint = ""
    for p in sorted((out / "feature_ablation").glob("joint_*.json")):
        j = json.loads(p.read_text(encoding="utf-8"))
        s = j["summary"]
        joint += (f"<tr><td class='l'>Block {j['block']:02d} · {html.escape(j['kind'])}</td>"
                  f"<td class='l'>{html.escape(', '.join(map(str, j['features'])))}</td><td>{s['all_zero']['images']}</td>"
                  f"<td>{s['patch_zero']['drop']:+.3f}</td><td>{s['cls_zero']['drop']:+.3f}</td>"
                  f"<td>{s['all_zero']['drop']:+.3f}</td>"
                  f"<td>{s['all_zero']['rand_mean']:+.3f} ± {s['all_zero']['rand_std']:.3f}</td>"
                  f"<td>{s['all_zero']['pred_changed']}</td></tr>")
    dump = lambda o: json.dumps(o, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    page = PAGE.replace("@@DATA@@", dump(compact(data))).replace("@@SPECIES@@", dump([list(k) for k in species])) \
        .replace("@@JOINT@@", JOINT_HEAD + joint + "</table>" if joint else "") \
        .replace("@@DIM1@@", str(net.dim - 1)).replace("@@HID1@@", str(net.hidden - 1)).replace("@@GRID@@", str(net.grid))
    (out / "index.html").write_text(page, encoding="utf-8")
    return len(recs)


# ----------------------------------------------------------------------------------------------- one feature
# `c` is the run's context (see run()): arguments, model, image set, rankings, head, counters.

def feature_record(c, kind, b, f, pos, mp, cl):
    """The numbers of one feature and of its top images. pos: image positions, mp [K, N] maps, cl [K] CLS values."""
    rk, grid = c.ranks[(kind, b)], c.net.grid
    score, at = rk[f"{c.pool}_score"][:len(pos), f], rk[f"{c.pool}_patch"][:len(pos), f]
    top = []
    for k, p in enumerate(pos):
        r = c.df.iloc[p]
        top.append(dict(rank=k + 1, row=int(r["row"]), crop_path=r["crop_path"], species=r["species"],
                        korean=c.names.get(r["species"], ""), family=r["family"] if isinstance(r["family"], str) else "",
                        group=r["group"], source=r["source"], max=float(score[k]), mean=float(mp[k].mean()),
                        min=float(mp[k].min()), cls=float(cl[k]), patch=list(divmod(int(at[k]), grid))))
    c.stats["max_map_deviation"] = max(c.stats["max_map_deviation"], float(np.abs(mp.max(1) - score).max()))
    return dict(id=feature_id(kind, c.a.norm, b, f), block=b + 1, kind=kind, norm=c.a.norm if kind == "token" else "",
                index=f, select=c.sel, top_k=c.a.top_k, point=point_text(kind, c.a.norm), signature=c.sig,
                split=c.a.split, images_in_set=len(c.df), dataset_mean=float(rk["mu"][f]),
                dataset_std=float(rk["sd"][f]), cls_mean=float(rk["cls_mu"][f]), cls_std=float(rk["cls_sd"][f]),
                scale=max(float(np.abs(mp).max()), 1e-12), top=top)


def keep_earlier(c, rec, base):
    """Gradient / ablation results that an earlier run stored for the same feature and the same images stay in the
    record (and in the panel) unless this run computes them again. Returns the stored gradients, or None."""
    js, npz = base.with_suffix(".json"), base.with_suffix(".npz")
    if not js.exists():
        return None
    old = json.loads(js.read_text(encoding="utf-8"))
    if old["signature"] != c.sig or [t["row"] for t in old["top"]] != [t["row"] for t in rec["top"]]:
        return None
    if "ablation" in old and not c.a.ablation:
        rec["ablation"] = old["ablation"]
    if "gradient" in old and not c.a.gradient and npz.exists():
        z = np.load(npz)
        if "grad" in z:
            rec["gradient"] = old["gradient"]
            return z["grad"]
    return None


def add_gradient(c, rec, kind, b, f, x, base):
    """Input gradient of the feature at one patch of every top image (--patch, else the patch of its maximum)."""
    net, top = c.net, rec["top"]
    pt = torch.as_tensor([c.patch if c.patch is not None else p["patch"][0] * net.grid + p["patch"][1] for p in top],
                         device=net.dev)
    g, act = gradients(net, kind, b, f, x, pt)
    c.stats["gradient_nonfinite"] += int((~torch.isfinite(g)).sum())
    g = g.cpu().numpy()
    images = []
    for k in range(len(top)):
        in_patch, in_3x3 = grad_stats(g[k], int(pt[k]), net)
        images.append(dict(patch=int(pt[k]), patch_rc=list(divmod(int(pt[k]), net.grid)), activation=float(act[k]),
                           l1=float(np.abs(g[k]).sum()), in_patch=in_patch, in_3x3=in_3x3))
    target = "patch of the maximum" if c.patch is None else f"patch r{c.patch // net.grid} c{c.patch % net.grid} (manual)"
    rec["gradient"] = dict(target=target, images=images,
                           sheet=base.with_name(base.name + "_grad.jpg").relative_to(c.out).as_posix(),
                           note="d activation / d input pixel, pixels in [0, 1]; the views are scaled per image")
    return g


def add_maximization(c, rec, kind, b, f, pos):
    """Activation maximization of the feature; the result is stored on its own (activation_maximization/)."""
    a, net, rk, top, R = c.a, c.net, c.ranks[(kind, b)], rec["top"], c.a.am_runs
    init = tp = None
    if a.am_init == "image":  # run r starts from the r-th ranked image
        init = c.load_x([pos[min(r, len(pos) - 1)] for r in range(R)])
    if a.am_target == "patch":  # --patch, else the start image's own maximum, else (noise) the centre patch
        own = [top[min(r, len(top) - 1)]["patch"] for r in range(R)] if init is not None else [[net.grid // 2] * 2] * R
        tp = torch.as_tensor([c.patch if c.patch is not None else r_ * net.grid + c_ for r_, c_ in own], device=net.dev)
    sd = max(float(rk["sd"][f]), 1e-6)
    final, curve, snaps = maximize(net, kind, b, f, a, sd, a.seed + 7919 * f + b, init, tp)
    am = dict(id=rec["id"], block=b + 1, kind=kind, norm=rec["norm"], index=f, target=a.am_target, init=a.am_init,
              patch_rc=list(divmod(int(tp[0]), net.grid)) if tp is not None else None, steps=a.am_steps, lr=a.am_lr,
              tv=a.am_tv, l2=a.am_l2, blur=a.am_blur, blur_every=a.am_blur_every, jitter=a.am_jitter, runs=R,
              loss="-objective / dataset_std + tv * TV + l2 * mean((image - 0.5)^2)", dataset_std=sd,
              objective="activation" if kind == "token" or a.am_raw else "GELU input of the neuron (the reported "
              "values are the activation, after GELU)",
              initial=curve[0].tolist(), final_activation=curve[-1].tolist(), best=curve.max(0).tolist())
    natural = (float(rk["pure_score"][0, f]), "highest in the image set (any patch)") if tp is not None else \
        (float(rk["pure_avg"][0, f]), "mean over patches of the top-1 image")
    am["natural_reference"] = dict(value=natural[0], what=natural[1])
    save_am(c.out, am, final, curve, snaps, natural)
    c.stats["am"].append((rec["id"], float(curve[0].mean()), float(curve[-1].mean())))


def add_ablation(c, rec, kind, b, f, x):
    """Ablation of the feature against random features of the same block: on its top images (the panel's columns)
    and, with --ablate-sample, on random images of the set."""
    a, net, h, top = c.a, c.net, c.head(), rec["top"]
    rng = np.random.default_rng(a.seed + 104729 * (b + 1) + f + (10 ** 6 if kind == "mlp" else 0))
    others = np.setdiff1d(np.arange(net.width(kind)), [f])
    sets = [[f]] + [[int(v)] for v in rng.choice(others, min(a.ablate_random, len(others)), replace=False)]

    def measure(x, species, row_of, name):
        y = torch.as_tensor([h["cid"][s] for s in species], device=net.dev)
        lo0, p0, lo, pr, restored = ablate(net, h["W"], h["B"], kind, b, sets, x, y, *c.means[(kind, b)], a.batch)
        c.stats["restored"].append(restored)
        summ, rows = ablation_table(lo0, p0, lo, pr)
        for r in rows:
            r.update(set=name, row=int(row_of[r["image"]]), species=species[r["image"]],
                     pred_species=h["species"][r["pred"]], pred_ablated_species=h["species"][r["pred_ablated"]])
        return summ, rows, lo0, restored

    summ, rows, lo0, restored = measure(x, [t["species"] for t in top], [t["row"] for t in top], "top")
    cell = {(r["image"], r["scope"]): r for r in rows if r["replace"] == "zero"}
    rec["ablation"] = dict(top=summ, head=h["desc"], random_features=len(sets) - 1, restored_max_logit_change=restored,
                           images=[dict(log_odds=float(lo0[i]), pred=cell[i, "all"]["pred_species"],
                                        changed=cell[i, "all"]["pred"] != cell[i, "all"]["pred_ablated"],
                                        **{s: cell[i, s]["drop"] for s in SCOPES},
                                        **{s + "_rand": cell[i, s]["rand_mean"] for s in SCOPES})
                                   for i in range(len(top))])
    if c.sample is not None:
        pos, sx = c.sample
        rec["ablation"]["sample"], more, _, _ = measure(sx, c.df["species"].iloc[pos].tolist(),
                                                        c.df["row"].iloc[pos].tolist(), "sample")
        rows += more
    csv = c.out / "feature_ablation" / f"{rec['id']}_{c.sel}.csv"
    csv.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).round(5).to_csv(csv, index=False, encoding="utf-8-sig")
    rec["ablation"]["csv"] = csv.relative_to(c.out).as_posix()


def joint_ablation(c, kind, b, fs):
    """Several features of one block at once, against random sets of the same size, on the sample images."""
    a, net, h, (pos, sx) = c.a, c.net, c.head(), c.sample
    others = np.setdiff1d(np.arange(net.width(kind)), fs)
    if len(others) < len(fs):
        print(f"block {b + 1} {kind}: too many features for random sets of the same size, no joint ablation")
        return
    rng = np.random.default_rng(a.seed + b)
    sets = [fs.tolist()] + [rng.choice(others, len(fs), replace=False).tolist() for _ in range(a.ablate_random)]
    y = torch.as_tensor([h["cid"][s] for s in c.df["species"].iloc[pos]], device=net.dev)
    lo0, p0, lo, pr, restored = ablate(net, h["W"], h["B"], kind, b, sets, sx, y, *c.means[(kind, b)], a.batch)
    c.stats["restored"].append(restored)
    summ, rows = ablation_table(lo0, p0, lo, pr)
    d = c.out / "feature_ablation"
    d.mkdir(parents=True, exist_ok=True)
    name = f"joint_b{b + 1:02d}_{tag(kind, a.norm)}_{hashlib.sha1(str(fs.tolist()).encode()).hexdigest()[:8]}"
    pd.DataFrame(rows).round(5).to_csv(d / f"{name}.csv", index=False, encoding="utf-8-sig")
    info = dict(block=b + 1, kind=tag(kind, a.norm), features=fs.tolist(), summary=summ, random_sets=len(sets) - 1,
                head=h["desc"], restored_max_logit_change=restored)
    (d / f"{name}.json").write_text(json.dumps(info, indent=1), encoding="utf-8")


def write_feature(c, rec, tix, mp, cl, grads, xs, base):
    """Panel (.jpg), numbers (.json) and raw arrays (.npz) of one feature; with gradients also the full-size sheet."""
    net = c.net
    base.parent.mkdir(parents=True, exist_ok=True)
    im = panel(rec, c.tiles[tix], mp, net.grid, grads, xs, c.views)
    rec.update(panel=base.with_suffix(".jpg").relative_to(c.out).as_posix(), panel_size=list(im.size),
               raw=base.with_suffix(".npz").relative_to(c.out).as_posix())
    im.save(base.with_suffix(".jpg"), quality=86)
    raw = dict(maps=mp.reshape(len(mp), net.grid, net.grid), cls=cl, rows=np.array([t["row"] for t in rec["top"]]))
    if grads is not None:
        raw.update(grad=grads, grad_patch=np.array([g["patch"] for g in rec["gradient"]["images"]]))
        sheet = panel(rec, None, None, net.grid, grads, xs, GRAD_VIEWS, net.size)
        sheet.save(c.out / rec["gradient"]["sheet"], quality=90)
    np.savez_compressed(base.with_suffix(".npz"), **raw)
    base.with_suffix(".json").write_text(json.dumps(rec, indent=1, ensure_ascii=False), encoding="utf-8")


# ----------------------------------------------------------------------------------------------- run

def parse_ints(tokens, lo, hi, what):
    out = []
    for t in tokens:
        a0, _, a1 = str(t).partition("-")
        out += range(int(a0), int(a1 or a0) + 1)
    bad = [v for v in out if not lo <= v <= hi]
    if bad:
        raise SystemExit(f"{what} {bad[:5]} outside {lo}..{hi}")
    return sorted(set(out))


def parse_patch(text, grid):
    try:
        r, c = [int(v) for v in text.split(",")]
    except ValueError:
        raise SystemExit(f"--patch {text}: expected 'row,col'")
    if not (0 <= r < grid and 0 <= c < grid):
        raise SystemExit(f"--patch {text}: row and col are 0..{grid - 1}")
    return r * grid + c


CONVENTIONS = dict(
    blocks="CLI block numbers are one-based (block 1 = model.blocks[0]); files and reports use the same numbers",
    features="feature / neuron indices are zero-based tensor indices",
    patch="(row, col) zero-based on the patch grid; token = row * grid + col; pixels [row * patch, (row + 1) * patch)",
    token=point_text("token", "none"), token_ln=point_text("token", "final"), mlp=point_text("mlp", ""),
    pure="top-K images by max-over-patches activation",
    diverse="best image of each group, top-K groups (explain_classes.pick)",
    input="fish_crop.classifier_input(crop, box) -> [0, 1] -> ImageNet normalization (as explain_classes.py)")


def run(a, out, net=None):
    """One invocation: rankings -> maps -> (gradient / activation maximization / ablation) -> panels -> report."""
    t0, timing = time.time(), {}
    out.mkdir(parents=True, exist_ok=True)
    dev = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device)
    torch.manual_seed(a.seed)
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    net = net or Net(dev, a.norm)
    net.norm = a.norm
    if a.report_only:
        print(f"report: {write_report(out, net)} panels -> {out / 'index.html'}")
        return {}
    heavy = a.gradient or a.maximize or a.ablation
    if heavy and not a.features and not a.allow_all:
        raise SystemExit("--gradient / --maximize / --ablation run for the features named with --features "
                         "(add --allow-all to run them for every feature)")
    if a.ablation and a.ablate_random < 2:
        raise SystemExit("--ablate-random: at least 2 random features are needed for the baseline")
    if a.ablation and a.norm == "final" and a.mode != "mlp":
        print("--norm final: no ablation of token features (the normalized intermediate token is not a variable of the "
              "forward pass; use --norm none)", flush=True)
    kinds = ["token", "mlp"] if a.mode == "both" else [a.mode]
    blocks = list(range(len(net.blocks))) if a.blocks == ["all"] else \
        [b - 1 for b in parse_ints(a.blocks, 1, len(net.blocks), "block")]
    feats = {k: np.arange(net.width(k)) if not a.features or a.features == ["all"] else
             np.array(parse_ints(a.features, 0, net.width(k) - 1, f"{k} feature index")) for k in kinds}
    points = [(k, b) for k in kinds for b in blocks]
    df, sig = load_samples(a)
    image_set = f"{len(df)} images ({a.split}{', ' + '+'.join(a.source) if a.source else ''})"
    print(f"{image_set}, {df['group'].nunique()} groups, {df['species'].nunique()} species | signature {sig} | "
          f"{len(points)} points | {dev}", flush=True)
    cfg_path = out / "config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else {}
    if cfg.get("signature", sig) != sig and any(out.glob("block_*")):  # a feature has one panel per folder
        raise SystemExit(f"{out} holds the results of another image set ({cfg.get('image_set')}): "
                         f"give this one its own folder with --out")
    head = {}
    c = SimpleNamespace(
        a=a, out=out, net=net, df=df, sig=sig, names=korean_names(), sel="diverse" if a.diverse else "pure",
        pool="div" if a.diverse else "pure", patch=parse_patch(a.patch, net.grid) if a.patch else None, sample=None,
        views=GRAD_VIEWS if "all" in a.grad_views else tuple(v for v in GRAD_VIEWS if v in a.grad_views),
        head=lambda: head or head.update(load_head(a.split, dev, out)) or head,
        stats=dict(max_map_deviation=0.0, gradient_nonfinite=0, am=[], restored=[]))

    fp0 = fingerprint(net)
    probe = to_x(np.stack([load_input(r) for r in records(df, np.arange(min(16, len(df))))]), dev)
    with torch.inference_mode():
        emb0 = net.embed(probe)

    t = time.time()
    c.ranks = ensure_ranks(net, df, sig, points, max(a.top_k, 16), a, out)
    c.means = {pt: (torch.as_tensor(r["mu"], device=dev), torch.as_tensor(r["cls_mu"], device=dev))
               for pt, r in c.ranks.items()}
    timing["pass1_ranking_s"] = round(time.time() - t, 1)

    def am_missing(k, b, f):
        name = f"{feature_id(k, a.norm, b, f)}_{a.am_target}_{a.am_init}.json"
        return not (out / "activation_maximization" / name).exists()

    def done(k, b, f):  # --resume: this feature already has everything this run would produce
        p = feature_path(out, k, a.norm, b, f, c.sel).with_suffix(".json")
        if not (a.resume and p.exists()):
            return False
        old = json.loads(p.read_text(encoding="utf-8"))
        return (old["signature"] == sig and old["top_k"] == a.top_k and not (a.maximize and am_missing(k, b, f))
                and (not a.gradient or "gradient" in old)
                and (not a.ablation or "ablation" in old or k == "token" and a.norm == "final"))

    want, skipped = {}, 0
    for k, b in points:
        fs = np.array([f for f in feats[k] if not done(k, b, f)], dtype=np.int64)
        skipped += len(feats[k]) - len(fs)
        if len(fs):
            want[(k, b)] = (fs, c.ranks[(k, b)][f"{c.pool}_img"][:a.top_k, fs].T.copy())
    if skipped:
        print(f"--resume: {skipped} features already done", flush=True)
    total = sum(len(v[0]) for v in want.values())
    if total:
        t = time.time()
        maps, cls_act, c.tiles, tile_at = collect_maps(net, df, want, a.batch)
        timing["pass2_maps_s"] = round(time.time() - t, 1)
        load_x, spent = input_loader(df, dev), {}

        def timed(key, fn, *args):
            t = time.time()
            res = fn(*args)
            spent[key] = spent.get(key, 0.0) + time.time() - t
            return res

        c.load_x = load_x
        if a.ablation and a.ablate_sample:
            pos = np.sort(np.random.default_rng(a.seed).choice(len(df), min(a.ablate_sample, len(df)), replace=False))
            c.sample = (pos, load_x(pos.tolist()))
        workers, futures = ThreadPoolExecutor(min(8, os.cpu_count() or 4)), []
        bar = tqdm(total=total, desc="features", unit="feat")
        for (kind, b), (fs, img) in want.items():
            ablatable = not (kind == "token" and a.norm == "final")
            for j, f in enumerate(fs.tolist()):
                pos = [int(p) for p in img[j] if p >= 0]
                mp, cl = maps[(kind, b)][j, :len(pos)], cls_act[(kind, b)][j, :len(pos)]
                base = feature_path(out, kind, a.norm, b, f, c.sel)
                rec = feature_record(c, kind, b, f, pos, mp, cl)
                grads = keep_earlier(c, rec, base)
                if a.gradient:
                    grads = timed("gradient", add_gradient, c, rec, kind, b, f, load_x(pos), base)
                if a.maximize and (not a.resume or am_missing(kind, b, f)):
                    timed("maximize", add_maximization, c, rec, kind, b, f, pos)
                if a.ablation and ablatable:
                    timed("ablation", add_ablation, c, rec, kind, b, f, load_x(pos))
                tix = [tile_at[p] for p in pos]
                if heavy or grads is not None:
                    xs = load_x(pos).cpu().numpy() if grads is not None else None
                    write_feature(c, rec, tix, mp, cl, grads, xs, base)
                    bar.update(1)
                else:  # panels only: drawn and written in parallel
                    futures.append(workers.submit(write_feature, c, rec, tix, mp, cl, None, None, base))
                    futures[-1].add_done_callback(lambda _: bar.update(1))
            if a.ablation and a.ablate_joint and len(fs) > 1 and c.sample is not None and ablatable:
                timed("ablation", joint_ablation, c, kind, b, fs)
        for fu in futures:
            fu.result()
        workers.shutdown()
        bar.close()
        timing.update({f"{k}_s": round(v, 1) for k, v in spent.items()})

    # nothing may have changed: the weights, and the embedding of the same images
    stats = c.stats
    with torch.inference_mode():
        stats["embedding_change"] = float((net.embed(probe) - emb0).abs().max())
    stats["weights_unchanged"] = fingerprint(net) == fp0
    stats["no_parameter_requires_grad"] = not any(p.requires_grad for p in net.model.parameters())
    if not stats["weights_unchanged"] or stats["embedding_change"] > 1e-5:
        raise SystemExit(f"the model changed during the analysis: {stats}")
    n_panels = write_report(out, net)
    timing["total_s"] = round(time.time() - t0, 1)
    if dev.type == "cuda":
        timing["gpu_peak_allocated_mb"] = round(torch.cuda.max_memory_allocated() / 2 ** 20)
        timing["gpu"] = torch.cuda.get_device_name(0)
    if cfg_path.exists():  # read again: another run into this folder may have finished in the meantime
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    cfg.update(signature=sig, image_set=image_set, architecture=net.describe(), conventions=CONVENTIONS)
    cfg["runs"] = (cfg.get("runs", []) + [dict(
        at=datetime.now().astimezone().isoformat(timespec="seconds"),
        args={k: v for k, v in vars(a).items() if k != "out"}, signature=sig, images=len(df),
        groups=int(df["group"].nunique()), species=int(df["species"].nunique()), features_processed=total,
        timing=timing, checks={k: v for k, v in stats.items() if k != "am"})])[-40:]
    cfg_path.write_text(json.dumps(cfg, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    print(f"\n{total} features processed, {n_panels} panels in the report | max |map max - ranked score| "
          f"{stats['max_map_deviation']:.2e} | weights unchanged: {stats['weights_unchanged']} | embedding change "
          f"{stats['embedding_change']:.1e}")
    if a.gradient:
        print(f"gradient: non-finite values {stats['gradient_nonfinite']}")
    for i, a0, a1 in stats["am"]:
        print(f"activation maximization {i}: {a0:.3f} -> {a1:.3f}")
    if stats["restored"]:
        print(f"ablation: largest logit change after removing the hooks {max(stats['restored']):.1e}")
    print("timing:", json.dumps(timing))
    print(f"report: {out / 'index.html'}")
    return dict(stats=stats, timing=timing, ranks=c.ranks, df=df, sig=sig)


# ----------------------------------------------------------------------------------------------- self test

def selftest(a):
    """Acceptance checks on a small subset; everything is written under <out>/selftest."""
    out = a.out / "selftest"
    src = ROOT / "explain_classes.py"
    sha = hashlib.sha1(src.read_bytes()).hexdigest()
    checks = []

    def check(name, ok, detail=""):
        checks.append(dict(check=name, ok=bool(ok), detail=str(detail)))
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail != "" else ""), flush=True)

    dev = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device)
    net = Net(dev, "none")
    m, G, P, L = net.model, net.grid, net.patch, len(net.blocks)
    mid = L // 2 - 1
    sub = SimpleNamespace(**{**vars(a), "max_images": a.max_images or 300, "blocks": ["1", str(mid + 1), str(L)],
                             "mode": "both", "features": ["5", "123"], "top_k": 9, "diverse": False, "norm": "none",
                             "fresh": True, "resume": False, "gradient": False, "maximize": False, "ablation": False,
                             "selftest": False, "report_only": False, "split": "all", "source": None, "patch": None})
    df, sig = load_samples(sub)
    x = to_x(np.stack([load_input(r) for r in records(df, np.arange(12))]), dev)

    print("architecture")
    check("tensor shapes follow the loaded model", True,
          f"{net.describe()['shapes_batch_of_2']}, {L} blocks, grid {G}x{G}")
    with torch.inference_mode():
        xn = (x - net.mean) / net.std
        ref = m.get_intermediate_layers(xn, n=L, return_class_token=True, norm=False)
        refn = m.get_intermediate_layers(xn, n=L, return_class_token=True, norm=True)
        ok = True
        for b in range(L):
            o = net.feat(x, "token", b)
            ok &= torch.allclose(o[:, net.pre:], ref[b][0], atol=1e-4) and torch.allclose(o[:, 0], ref[b][1], atol=1e-4)
            ok &= torch.allclose(m.norm(o)[:, net.pre:], refn[b][0], atol=1e-4)
            ok &= net.feat(x, "mlp", b).shape == (len(x), net.pre + net.n_patch, net.hidden)
        check("spatial tokens = get_intermediate_layers (CLS / register tokens excluded), all blocks", ok,
              f"{net.pre} leading token(s) dropped, {net.n_patch} spatial")
        # token index <-> pixels: change one patch of pixels, only that token of the patch embedding moves
        r0, c0 = 3, 11
        x2 = x[:1].clone()
        x2[:, :, r0 * P:(r0 + 1) * P, c0 * P:(c0 + 1) * P] += 0.3
        d = (m.patch_embed((x2 - net.mean) / net.std) - m.patch_embed((x[:1] - net.mean) / net.std)).abs().sum(-1)[0]
        moved = d.nonzero().flatten().tolist()
        check("token r*grid+c covers pixels [r*P,(r+1)*P) x [c*P,(c+1)*P)", moved == [r0 * G + c0],
              f"pixels of patch (row {r0}, col {c0}) changed -> tokens {moved} changed")
        alone = (net.feat(x, "mlp", mid)[3] - net.feat(x[3:4], "mlp", mid)[0]).abs().max().item()
        check("a feature value does not depend on the other images of the batch", alone < 1e-3,
              f"max difference {alone:.1e}")
        h = load_head("all", dev, out)
        W, B = h["W"], h["B"]
        rows = df["row"].to_numpy()[:256]
        xx = to_x(np.stack([load_input(r) for r in records(df, np.arange(len(rows)))]), dev)
        lg = nnf.normalize(net.embed(xx), dim=1) @ W.T + B
        views = np.load(WORK / "views.npy", mmap_mode="r")[rows, 0].astype(np.float32)
        cached = torch.from_numpy(views).to(dev) @ W.T + B
        agree = (lg.argmax(1) == cached.argmax(1)).float().mean().item()
        check("classification equals the training cache (views.npy + head.pt)", agree >= 0.99,
              f"same prediction on {agree:.1%} of {len(rows)} images, max logit difference "
              f"{(lg - cached).abs().max():.3f} (the cache was embedded in float16)")
    one_hot = np.zeros((1, G * G), np.float32)  # through panel(), with the flat [K, N] maps the pipeline passes
    one_hot[0, r0 * G + c0] = 1
    fake = dict(top=[dict(patch=[r0, c0], korean="", species="x", max=1.0)], kind="mlp", norm="", scale=1.0, block=1,
                index=0, select="pure", dataset_mean=0.0, dataset_std=1.0)
    drawn = np.asarray(panel(fake, np.zeros((1, TILE, TILE, 3), np.uint8), one_hot, G))
    y0 = 24 + TILE + GAP + 30  # header, image row, captions
    ys, xs = np.nonzero(drawn[y0:y0 + TILE, LABEL_W:LABEL_W + TILE, 0] > 128)
    k = TILE // G
    check("panel: a map cell is drawn on the pixels of its patch",
          (ys.min(), ys.max() + 1, xs.min(), xs.max() + 1) == (r0 * k, (r0 + 1) * k, c0 * k, (c0 + 1) * k),
          f"token {r0 * G + c0} -> tile rows {ys.min()}..{ys.max()}, cols {xs.min()}..{xs.max()}")

    print("ranking")
    n, width, keep = 700, 37, 9
    score = torch.randn(n, width, generator=torch.Generator().manual_seed(0))
    gs = np.sort(np.random.default_rng(0).integers(0, 40, n))  # 40 groups, some longer than a batch
    s = new_pools(width, keep, torch.device("cpu"))
    for lo in range(0, n, 64):
        sl = slice(lo, lo + 64)
        push(s, score[sl], torch.zeros_like(score[sl], dtype=torch.long), score[sl], torch.arange(n)[sl],
             torch.as_tensor(gs[sl]), keep)
    flush(s, keep)
    ok_p = all(s["pure"]["img"][:, f].tolist() == score[:, f].topk(keep).indices.tolist() for f in range(width))
    ok_d = all(s["div"]["img"][:, f].tolist() == [int(i) for i in pick(np.arange(n), score[:, f].numpy(), gs)]
               for f in range(width))
    check("running top-K = full sort (synthetic scores)", ok_p)
    check("running group-diversified top-K = explain_classes.pick() (synthetic, groups cross batches)", ok_d)

    res = run(sub, out, net)
    ranks, df = res["ranks"], res["df"]
    groups = df["group"].to_numpy()
    ok_p = ok_d = ok_s = True
    with torch.inference_mode():
        for kind, b in ranks:
            full = torch.cat([net.feat(to_x(arr, dev), kind, b)[:, net.pre:].max(1).values.cpu()
                              for _, arr in batches(df, np.arange(len(df)), 100, f"brute force {kind} b{b + 1}")])
            rk = ranks[(kind, b)]
            for f in range(0, net.width(kind), 7):
                col = full[:, f].numpy()
                ok_s &= bool(np.all(np.diff(rk["pure_score"][:9, f]) <= 0))
                ok_p &= np.allclose(rk["pure_score"][:9, f], np.sort(col)[::-1][:9], rtol=1e-3, atol=1e-3)
                want = [col[i] for i in pick(np.arange(len(df)), col, groups)]
                ok_d &= np.allclose(rk["div_score"][:9, f], want, rtol=1e-3, atol=1e-3)
                ok_d &= len(set(groups[rk["div_img"][:9, f]])) == 9
    check("pipeline top-9 = brute force over the subset, scores sorted", ok_p and ok_s,
          f"{len(df)} images, {len(ranks)} points")
    check("pipeline group-diversified top-9 = explain_classes.pick(), 9 different groups", ok_d,
          f"{df['group'].nunique()} groups, largest {df['group'].value_counts().iloc[0]} images")
    check("activation maps reproduce the ranked maximum", res["stats"]["max_map_deviation"] < 1e-3,
          f"max |map max - score| {res['stats']['max_map_deviation']:.1e}")
    # an interrupted ranking pass that is resumed gives the same result
    pts = [("token", mid), ("mlp", L - 1)]
    opt = dict(batch=64, save_every=1e9)
    r1 = collect(net, df, sig, pts, 16, SimpleNamespace(resume=False, **opt), out / "resume_a")
    collect(net, df, sig, pts, 16, SimpleNamespace(resume=False, **opt), out / "resume_b", stop_after=2)
    r2 = collect(net, df, sig, pts, 16, SimpleNamespace(resume=True, **opt), out / "resume_b")
    same = all(np.array_equal(r1[p][k], r2[p][k]) if "img" in k else np.allclose(r1[p][k], r2[p][k], rtol=1e-4, atol=1e-5)
               for p in pts for k in r1[p])
    check("interrupted + resumed ranking = uninterrupted ranking", same)
    lx = input_loader(df, dev, limit=8)  # a small cache that has to be emptied between these calls
    calls = [[0, 1, 2, 3, 4, 5], [4, 5, 6, 7, 8], [8, 0, 9], list(range(12)), [11, 3]]
    check("input cache: emptied between calls, every image of a call is the image on the disk",
          all(torch.equal(lx(p), to_x(np.stack([load_input(r) for r in records(df, p)]), dev)) for p in calls))

    print("gradient / activation maximization / ablation")
    kind, b, f = "token", mid, 123
    pt = torch.as_tensor(ranks[(kind, b)]["pure_patch"][:4, f], device=dev)
    xi = to_x(np.stack([load_input(r) for r in records(df, ranks[(kind, b)]["pure_img"][:4, f])]), dev)
    gr, act = gradients(net, kind, b, f, xi, pt)
    g1, _ = gradients(net, kind, b, f, xi[1:2], pt[1:2])
    check("input gradients: finite, non-zero, same as one image at a time",
          bool(torch.isfinite(gr).all()) and float(gr.abs().sum()) > 0
          and torch.allclose(gr[1], g1[0], rtol=1e-3, atol=1e-6),
          f"L1 per image {[round(float(v), 3) for v in gr.abs().sum((1, 2, 3))]}")
    with torch.inference_mode():  # finite differences along the gradient direction
        d, errs = gr[:1] / gr[:1].norm(), []
        value = lambda img: float(net.feat(img, kind, b)[0, net.pre + pt[0], f])
        for eps in (0.02, 0.05, 0.1):
            slope = (value(xi[:1] + eps * d) - value(xi[:1] - eps * d)) / (2 * eps)
            errs.append(abs(slope / float(gr[:1].norm()) - 1))
    check("gradient agrees with finite differences of the same activation", min(errs) < 0.05,
          f"relative error {min(errs):.3%}")
    try:
        with torch.inference_mode():
            gradients(net, kind, b, f, xi[:1], pt[:1])
        refused = False
    except RuntimeError:
        refused = True
    check("gradient analysis refuses to run under inference_mode / no_grad", refused)

    full = SimpleNamespace(**{**vars(sub), "blocks": [str(mid + 1), str(L)], "features": ["123"], "fresh": False,
                              "gradient": True, "maximize": True, "ablation": True, "am_steps": 48, "am_runs": 2,
                              "ablate_random": 6, "ablate_sample": 16})
    st = run(full, out, net)["stats"]
    check("gradient outputs contain no NaN / Inf", st["gradient_nonfinite"] == 0)
    check("activation maximization raises the activation above 0 (every feature, also an MLP neuron that starts "
          "switched off)", all(a1 > max(a0, 0) for _, a0, a1 in st["am"]),
          "; ".join(f"{i}: {a0:.2f} -> {a1:.2f}" for i, a0, a1 in st["am"]))
    check("inference is back to normal after each ablation (hooks removed)", max(st["restored"]) == 0.0,
          f"largest logit change {max(st['restored']):.1e} over {len(st['restored'])} experiments")
    # an ablation in the middle really goes through the later blocks: equal to running them by hand
    xa, fa = xi[:3], [123]
    y = torch.zeros(3, dtype=torch.long, device=dev)
    z = torch.zeros(net.dim, device=dev)
    with torch.inference_mode():
        t = net.upto(xa, mid).clone()
        t[:, net.pre:, fa] = 0
        for blk in net.blocks[mid + 1:]:
            t = blk(t)
        by_hand = log_odds(nnf.normalize(m.norm(t)[:, 0], dim=1) @ W.T + B)[:, 0].cpu().numpy()
    lo0, _, lo, _, _ = ablate(net, W, B, "token", mid, [fa, []], xa, y, z, z, 64)
    check("mid-block ablation = later blocks recomputed by hand", np.allclose(lo[0, :, 0, 0], by_hand, atol=1e-4),
          f"log-odds {[round(float(v), 3) for v in lo0]} -> {[round(float(v), 3) for v in lo[0, :, 0, 0]]}")
    check("an empty edit leaves the output untouched", np.allclose(lo[1], lo0[:, None, None], atol=1e-5))
    _, _, last, _, _ = ablate(net, W, B, "token", L - 1, [fa], xa, y, z, z, 64)
    check("last block: patch-token ablation cannot reach the CLS embedding (drop 0), CLS ablation can",
          np.allclose(last[0, :, 0, 0], lo0, atol=1e-5) and not np.allclose(last[0, :, 1, 0], lo0, atol=1e-5),
          f"patch {np.abs(last[0, :, 0, 0] - lo0).max():.1e}, cls {np.abs(last[0, :, 1, 0] - lo0).max():.3f}")

    print("invariants and outputs")
    check("model weights unchanged, no parameter requires a gradient",
          res["stats"]["weights_unchanged"] and st["weights_unchanged"] and st["no_parameter_requires_grad"])
    check("embedding of the same images unchanged after all analyses", st["embedding_change"] == 0.0,
          f"{st['embedding_change']:.1e}")
    am_dir, abl_dir = out / "activation_maximization", out / "feature_ablation"
    files = [out / "index.html", out / "summary.csv", out / "config.json",
             feature_path(out, "token", "none", mid, 123, "pure").with_suffix(".jpg"),
             feature_path(out, "mlp", "none", L - 1, 123, "pure").with_suffix(".npz"),
             am_dir / f"{feature_id('token', 'none', mid, 123)}_mean_noise_final.png",
             abl_dir / f"{feature_id('mlp', 'none', L - 1, 123)}_pure.csv"]
    check("HTML, CSV and image outputs written", all(p.exists() and p.stat().st_size > 0 for p in files),
          f"{len(pd.read_csv(out / 'summary.csv'))} rows in summary.csv")
    check("explain_classes.py untouched (same file hash; only log_odds / pick / korean_names are imported)",
          hashlib.sha1(src.read_bytes()).hexdigest() == sha, sha[:12])
    bad = [c for c in checks if not c["ok"]]
    report = dict(at=datetime.now().astimezone().isoformat(timespec="seconds"), images=len(df),
                  passed=len(checks) - len(bad), failed=len(bad), checks=checks)
    (out / "selftest.json").write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"\nself test: {len(checks) - len(bad)} passed, {len(bad)} failed -> {out / 'selftest.json'}")
    raise SystemExit(1 if bad else 0)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--blocks", nargs="+", default=["all"], help="ONE-based block numbers, ranges (3-6) or 'all'")
    ap.add_argument("--mode", choices=["token", "mlp", "both"], default="token")
    ap.add_argument("--features", nargs="+",
                    help="ZERO-based feature / neuron indices, ranges (0-31) or 'all' (default)")
    ap.add_argument("--top-k", type=int, default=9)
    ap.add_argument("--diverse", "--group-diverse", action="store_true",
                    help="group-diversified top-K (one image per video / aquarium group), not the pure activation rank")
    ap.add_argument("--norm", choices=["none", "final"], default="none",
                    help="token features: block output as is (pre-norm), or after the model's final LayerNorm")
    ap.add_argument("--split", choices=["all", "train", "val"], default="all",
                    help="all = every crop of samples.csv (deployed head); val = fold-0 iNat photos with a head refit "
                         "without them; train = the rest, same refit head")
    ap.add_argument("--source", nargs="+", choices=["inat", "coex", "web"])
    ap.add_argument("--max-images", type=int, default=0, help="random subset of the split (0 = all)")
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--resume", action="store_true",
                    help="continue an interrupted ranking pass and skip the features that are already done")
    ap.add_argument("--fresh", action="store_true", help="ignore the cached rankings")
    ap.add_argument("--save-every", type=float, default=60, help="seconds between checkpoints of the ranking pass")
    ap.add_argument("--allow-all", action="store_true",
                    help="allow --gradient / --maximize / --ablation without --features")
    ap.add_argument("--patch", help="manual target patch 'row,col' (zero-based) for --gradient and --am-target patch")
    ap.add_argument("--gradient", action="store_true")
    ap.add_argument("--grad-views", nargs="+", choices=GRAD_VIEWS + ("all",), default=["all"],
                    help="gradient rows of the panel: signed RGB on gray, |grad| heat, gradient x input, + part, - part")
    ap.add_argument("--maximize", action="store_true")
    ap.add_argument("--am-target", choices=["mean", "patch"], default="mean")
    ap.add_argument("--am-init", choices=["noise", "image"], default="noise", help="image = start from the top images")
    ap.add_argument("--am-steps", type=int, default=256)
    ap.add_argument("--am-lr", type=float, default=0.05)
    ap.add_argument("--am-runs", type=int, default=3, help="independent starts (random seeds / top images)")
    ap.add_argument("--am-tv", type=float, default=1.0, help="total-variation weight")
    ap.add_argument("--am-l2", type=float, default=0.1, help="weight of mean((image - 0.5)^2)")
    ap.add_argument("--am-blur", type=float, default=0.5, help="sigma of the periodic Gaussian blur (0 = off)")
    ap.add_argument("--am-blur-every", type=int, default=4)
    ap.add_argument("--am-jitter", type=int, default=8, help="random shift per step, pixels")
    ap.add_argument("--am-noise", type=float, default=0.3, help="std of the initial noise (logit space)")
    ap.add_argument("--am-raw", action="store_true",
                    help="MLP neurons: ascend the GELU output itself (default: the GELU input, so that a neuron "
                         "that starts switched off is not pushed further off)")
    ap.add_argument("--ablation", action="store_true")
    ap.add_argument("--ablate-random", type=int, default=20, help="random features (or sets) for the baseline")
    ap.add_argument("--ablate-sample", type=int, default=64, help="random images besides the top-K ones (0 = none)")
    ap.add_argument("--ablate-joint", action="store_true", help="also ablate all --features of a block together")
    ap.add_argument("--report-only", action="store_true",
                    help="rebuild index.html / summary.csv from the existing results")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        selftest(a)
    run(a, a.out)


if __name__ == "__main__":
    main()
