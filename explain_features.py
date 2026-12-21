"""
What do the internal features of the frozen DINOv2 backbone respond to? (Zeiler & Fergus, ECCV 2014 - for a ViT)

explain_classes.py explains a CLASS score (occlusion maps). This script explains INTERNAL UNITS, whatever the species:

    token feature d of block l   output of blocks[l], [B, 1 + R + N, 384]: coordinate d of the N spatial patch tokens
                                 (the residual stream). --norm none = as it flows on to the next block;
                                 --norm final = after the model's last LayerNorm (get_intermediate_layers(norm=True))
    MLP neuron j of block l      output of blocks[l].mlp.act, [B, 1 + R + N, 1536]: after GELU, before fc2

CLS (and register tokens, when a model has them: R) are never part of a spatial map; the CLS value is reported apart.

Not a DeconvNet. The paper maps a CNN feature back to pixels through unpooling switches and transposed filters; a ViT
has neither. What is computed instead, each from the model's own forward / backward pass (nothing is an image filter
laid over the picture):
    activation map     the feature on the 16 x 16 patch grid (positive and negative part apart, one scale per panel)
    top-K images       the images where the feature is highest (max over the patches), whatever their label;
                       pure = by activation only, --diverse = the best image of each video / aquarium group
  for ONE activation of each top image - feature f at one patch (its maximum, or --patch) - in pixel space:
    --guided           guided projection: a picture in the style of Guided Backprop (the clear row of
                       explain_resnet_features.py). WHERE comes from the plain gradient, the SHAPE inside a patch from
                       a backward pass with the guided rule; see guided_projection(). The shape is largely the
                       photo's own outline (measured: edge_cos), so it shows which parts of the image drive the
                       feature, not a template of the feature
    --smoothgrad       (= --gradient) the input gradient averaged over noisy copies of the image (signed mean, and the
                       mean magnitude, which is something else); the plain gradient is kept beside it (--raw-gradient
                       = only that). Sensitivity of the activation to pixels, not a reconstruction
    --feature-mask     a continuous mask optimized so that the masked image keeps the activation with as little of the
                       image as possible; then measured: what the region alone keeps (sufficiency), what removing it
                       costs (necessity), against random regions of the same area and smoothness, a silhouette and
                       other content inside the same mask, and other replacement images
    --occlusion        input occlusion of the SAME activation (explain_classes.py's sliding window, for a unit)
    --controls         letterbox color / boundary blur, shifted content, background or detector box removed
    --maximize         an input optimized to raise the activation (pixel or Fourier parameters, one or several
                       resolutions, jitter / total variation / L2 / blur): a pattern that works under these
                       constraints, not a training image and not "the meaning" of the unit
                       (MLP neurons: the GELU input is ascended, the activation after GELU is reported)
  and inside the network:
    --ablation         the feature is replaced inside the block (0 or its dataset mean), every later block is run
                       again, and the drop of the species' log-odds (crop head) is compared with random features:
                       sensitivity to an intervention that can leave the data distribution, not a causal proof

Indexing
    --blocks     ONE-based: block 1 = model.blocks[0], block 12 = the last block
    --features   ZERO-based tensor index: 0..383 for token features, 0..1535 for MLP neurons ("0-31", "all")
    --pick N     instead of --features: the N features of every block whose top images stand out most
    --patch      ZERO-based "row,col" on the patch grid, row 0 = top, col 0 = left (pixels [14 row, 14 row + 14))

Passes over the images
    1 ranking   one forward pass for every requested block at once; a running top-K per feature (pure and diverse)
                and the per-feature mean / std. Cached per block (cache/rank_*.npz) and resumable (--resume).
    1b          for the features of a pixel-space analysis: their distribution over the whole set (per image, per
                patch position), the reference every "natural" value in the report is taken from. Cached.
    2 maps      only the images that were selected, only the features that are drawn.
    the pixel-space analyses, activation maximization and ablation run for the features named with --features
    (--allow-all lifts it), on their top-K images only.

Usage:
    python explain_features.py --blocks 8 --mode token --top-k 9        # all 384 token features of block 8
    python explain_features.py --blocks 8 --features 68 --diverse --smoothgrad --feature-mask --occlusion
    python explain_features.py --blocks 4 8 12 --mode mlp --pick 8 --diverse --guided   # clear pictures
    python explain_features.py --blocks 8 --mode mlp --features 123 --maximize --am-target patch --am-param fourier
    python explain_features.py --blocks 1 4 8 12 --mode mlp --features 123 --diverse --smoothgrad --feature-mask \
        --occlusion --controls --maximize --ablation                    # everything, side by side
    python explain_features.py --selftest                               # acceptance checks on a small subset
Outputs: output/feature_patterns_v2/   (output/feature_patterns/ holds the results of the first version; it is read
                                        for its cached rankings and never written unless --out names it)
    index.html, summary.csv, config.json
    block_XX/{token_features,mlp_neurons}/<f|n>NNNN_<pure|diverse>.{jpg,json,npz}   panel, numbers, activation maps
    raw_gradient/, smoothgrad/           full-size sheets and the raw tensors (.npz)
    guided_projection/                   <id>_<sel>.jpg = projections beside the image regions they belong to (the
                                         layout of the paper), _methods.jpg = beside the plain gradient, .npz
    feature_mask/, extracted_patterns/   one result per (feature, baseline, resolution): masks, curves, steps, numbers
    internal_occlusion/, activation_maximization/, feature_ablation/
    comparison/                          the panel at full resolution, agreement of the methods, controls
    cache/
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
from explain_classes import content_rect, korean_names, log_odds, pick

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "output" / "feature_patterns_v2"
OLD = ROOT / "output" / "feature_patterns"  # the first version's results: only its cached rankings are read
CLS = ROOT / "output" / "classifier" / "dinov2_vits14_crop"
WORK = ROOT / "output" / "classifier_crops"
KEY = "dinov2_vits14"
TILE, GAP, LABEL_W = 128, 4, 96
WARM, COOL = (255, 72, 24), (40, 120, 255)
GRAD_VIEWS = ("signed", "abs", "gxi", "pos", "neg")   # of one signed gradient (raw, or the SmoothGrad mean)
SG_VIEWS = GRAD_VIEWS + ("mag",)                      # mag: the mean of the gradient magnitudes, not |mean|
GRAD_LABEL = dict(signed="signed", abs="|.| of mean", gxi="x input", pos="+ part", neg="- part", mag="mean of |.|")
BASELINES = ("mean", "blur", "gray")
MASK_WEIGHTS = dict(region=(300.0, 0.5), blend=(1.0, 2.0))  # default (--mask-area, --mask-tv) of each --mask-mode
STATUS = ("ok", "no_reduction", "not_met", "no_margin")
MEANC = np.asarray(IMAGENET_MEAN, np.float32)[:, None, None]  # the zero of the model's normalized input
SCOPES, REPL = ("patch", "cls", "all"), ("zero", "mean")
GUIDED = dict(edge_sigma=1.5, window_share=0.7, window_min=56, window_step=2, frac=(0.01, 0.1))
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
        self.fill = torch.tensor(F.MEAN_RGB, device=dev).float().view(1, 3, 1, 1) / 255  # fish_crop's letterbox color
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

    def at(self, x01, kind, b, f, patch):
        """activation[image, patch[image], f]: ONE number per image, the target of every pixel-space analysis.
        patch [B] counts spatial tokens (row * grid + col); it is given, never re-chosen from the input at hand."""
        return self.feat(x01, kind, b)[torch.arange(len(x01), device=x01.device), self.pre + patch, f]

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


def file_sha(path):
    return hashlib.sha1(Path(path).read_bytes()).hexdigest() if Path(path).exists() else None


def short_key(conf):
    """Six hex digits of a configuration: results of different settings get different file names."""
    return hashlib.sha1(json.dumps(conf, sort_keys=True, default=str).encode()).hexdigest()[:6]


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
    if not len(inat):
        raise SystemExit("samples.csv holds no iNat photos (train_crop_classifier.py --sites without inat): the "
                         "validation photos are iNat photos. Train the classifier with inat first.")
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
    """Rankings of every point: from a cache that holds these exact inputs (this folder's, else the folders of
    --rank-cache, which are only read), else one pass for all the others. A cached ranking is checked against the
    model when its features are drawn: the activation maps have to reproduce the ranked maximum (run())."""
    res, todo = {}, []
    for kind, b in points:
        name = f"rank_{sig}_{tag(kind, net.norm)}_b{b + 1:02d}.npz"
        for f in [d / name for d in [out / "cache"] + [Path(d) for d in a.rank_cache]]:
            if f.exists() and not a.fresh:
                z = dict(np.load(f))
                if z["pure_score"].shape[0] >= keep and int(z["n_images"]) == len(df):
                    res[(kind, b)] = z
                    break
        else:
            todo.append((kind, b))
    if todo:
        res.update(collect(net, df, sig, todo, keep, a, out))
    else:
        print(f"pass 1: rankings of {len(points)} points from the cache", flush=True)
    return res


DIST_KEYS = ("img_max", "img_mean", "pos_max", "pos_mean", "pos_sd")


def ensure_dist(net, df, sig, want, a, out):
    """Pass 1b: the natural distribution of selected features over the WHOLE image set, in the definitions the
    analyses use - per image the max and the mean over the spatial patches (img_max, img_mean [n_images]); per patch
    position the max / mean / sd over the images (pos_max, pos_mean, pos_sd [N]). want {point: feature indices}.
    Cached per point (cache/dist_*.npz); features are added as they are asked for. -> {point: {feature: arrays}}"""
    dev, cache = net.dev, out / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    res, todo = {}, {}
    for pt, fs in want.items():
        f = cache / f"dist_{sig}_{tag(pt[0], net.norm)}_b{pt[1] + 1:02d}.npz"
        res[pt] = {}
        if f.exists() and not a.fresh:
            z = np.load(f)
            if int(z["n_images"]) == len(df):
                res[pt] = {int(i): {k: z[k][j] for k in DIST_KEYS} for j, i in enumerate(z["features"])}
        miss = [int(i) for i in fs if int(i) not in res[pt]]
        if miss:
            todo[pt] = (f, torch.as_tensor(miss, device=dev))
    if not todo:
        return res
    red, acc, box = {}, {pt: dict(img_max=[], img_mean=[], pos_max=None, s1=0, s2=0) for pt in todo}, [a.batch]

    def reducer(pt, idx):
        def fn(m, i, o):
            v = net.read(pt[0], o)[:, net.pre:, idx].float()  # [B, N, features]
            red[pt] = (v.amax(1), v.mean(1), v.amax(0), v.double().sum(0), (v.double() ** 2).sum(0))
        return fn

    with Hooks() as hk, torch.inference_mode():
        for pt, (_, idx) in todo.items():
            hk.add(net.module(*pt), reducer(pt, idx))
        last = max(b for _, b in todo)
        n_feat = sum(len(v[1]) for v in todo.values())
        for idx, arr in batches(df, np.arange(len(df)), a.batch, f"pass 1b: distribution of {n_feat} features"):
            parts = []

            def step(lo, hi):
                net.upto(to_x(arr[lo:hi], dev), last)
                parts.append(dict(red))
            guarded(step, len(idx), box)
            for r in parts:
                for pt, (mx, mean, pmx, s1, s2) in r.items():
                    d = acc[pt]
                    d["img_max"].append(mx.cpu())
                    d["img_mean"].append(mean.cpu())
                    d["pos_max"] = pmx if d["pos_max"] is None else torch.maximum(d["pos_max"], pmx)
                    d["s1"], d["s2"] = d["s1"] + s1, d["s2"] + s2
    n = len(df)
    for pt, (f, idx) in todo.items():
        d = acc[pt]
        mu = d["s1"] / n
        new = dict(img_max=torch.cat(d["img_max"]).T, img_mean=torch.cat(d["img_mean"]).T, pos_max=d["pos_max"].T,
                   pos_mean=mu.T, pos_sd=(d["s2"] / n - mu ** 2).clamp_min(0).sqrt().T)
        for j, i in enumerate(idx.tolist()):
            res[pt][i] = {k: new[k][j].float().cpu().numpy() for k in DIST_KEYS}
        order = sorted(res[pt])
        np.savez(f, features=np.array(order), n_images=np.int64(n),
                 **{k: np.stack([res[pt][i][k] for i in order]) for k in DIST_KEYS})
    return res


def dist_summary(d, sd):
    """Numbers of one feature's natural distribution for the record. position_r2: share of the variance over all
    patches of all images that the patch POSITION alone accounts for (1 = the value is a function of where the patch
    is, 0 = the position says nothing)."""
    q = lambda v, p: float(np.quantile(v, p))
    return dict(image_max=dict(mean=float(d["img_max"].mean()), p50=q(d["img_max"], .5), p90=q(d["img_max"], .9),
                               p99=q(d["img_max"], .99), max=float(d["img_max"].max())),
                image_mean=dict(mean=float(d["img_mean"].mean()), sd=float(d["img_mean"].std()),
                                p99=q(d["img_mean"], .99), max=float(d["img_mean"].max())),
                position_r2=float(d["pos_mean"].var() / max(sd ** 2, 1e-30)),
                position_of_highest_mean=list(divmod(int(d["pos_mean"].argmax()), int(round(len(d["pos_mean"]) ** .5)))))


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
    act = net.at(x, kind, b, f, patch)
    (g,) = torch.autograd.grad(act.sum(), x)
    return g.detach(), act.detach()


def measure(net, kind, b, f, x, patch, bs=128):
    """Net.at without a gradient, in chunks (a CUDA out-of-memory error halves the chunk). -> [len(x)]"""
    out = torch.empty(len(x), device=x.device)

    def step(lo, hi):
        out[lo:hi] = net.at(x[lo:hi], kind, b, f, patch[lo:hi])
    with torch.no_grad():
        guarded(step, len(x), [bs])
    return out


def smoothgrad(net, kind, b, f, x01, patch, n, sigma, bs, seed):
    """SmoothGrad (Smilkov et al., 2017) of ONE internal activation per image: the input gradient at n copies of the
    image with Gaussian noise (std sigma for pixels in [0, 1], the copy clamped to [0, 1]). Every copy is asked for
    the same activation - the block, feature and patch of the clean image; the patch is not chosen again. Returns
        mean [K, 3, S, S]   the average of the signed gradients
        mag  [K, 3, S, S]   the average of the gradient magnitudes: |.| before the average, so >= |mean| everywhere
        act  [n, K]         the activation of every noisy copy
    Copy i takes its noise from generator(seed, i), whatever the batch: --smooth-batch does not change the result.
    n = 1 and sigma = 0 is the plain gradient."""
    K, dev = len(x01), x01.device
    tot, mag, acts, cur = torch.zeros_like(x01), torch.zeros_like(x01), torch.empty(n, K, device=dev), {}

    def noise(i):
        if i not in cur:
            cur.clear()
            cur[i] = torch.randn(x01.shape, generator=torch.Generator().manual_seed(seed * 100003 + i)).to(dev) * sigma
        return cur[i]

    def step(lo, hi):
        j = torch.arange(lo, hi, device=dev)
        i, k = j // K, j % K
        xn = x01[k]
        if sigma > 0:
            xn = (xn + torch.cat([noise(s)[k[i == s]] for s in i.unique().tolist()])).clamp(0, 1)
        g, act = gradients(net, kind, b, f, xn, patch[k])
        tot.index_add_(0, k, g)  # the sums change only after the backward pass succeeded
        mag.index_add_(0, k, g.abs())
        acts[i, k] = act
    guarded(step, n * K, [bs])
    return tot / n, mag / n, acts


def q999(v):
    return max(float(np.quantile(np.abs(v), 0.999)), 1e-20)


def grad_field(g, x, view, mag=None):
    """The quantity a gradient view draws. g [3, S, S]: a signed gradient (a plain one, or a SmoothGrad mean);
    mag [3, S, S]: the mean gradient magnitude (view 'mag' only)."""
    if view == "abs":
        return np.abs(g).sum(0)
    if view == "mag":
        return mag.sum(0)
    if view == "gxi":  # gradient x (input - mean color): the letterbox fill is the zero of the model's input
        return (g * (x - MEANC)).sum(0)
    return g


def grad_draw(v, view, scale):
    """A field of grad_field as an image (uint8 [S, S, 3]), value / scale clipped to [-1, 1]; 0 = neutral gray in
    the signed views, where a brighter channel is a positive and a darker one a negative gradient of that channel."""
    if view in ("abs", "mag"):
        return (HOT[(np.clip(v / scale, 0, 1) * 255).astype(np.uint8)] * 255).astype(np.uint8)
    if view == "gxi":
        t = np.clip(v / scale, -1, 1)[..., None]
        al = np.sqrt(np.abs(t))  # opacity = sqrt(|value|): small contributions stay visible
        return (127.5 * (1 - al) + np.where(t > 0, WARM, COOL) * al).astype(np.uint8)
    t = np.clip(v / scale, -1, 1).transpose(1, 2, 0)
    im = 0.5 + 0.5 * t if view == "signed" else np.clip(t, 0, 1) if view == "pos" else np.clip(-t, 0, 1)
    return (im * 255).astype(np.uint8)


def grad_row(gs, xs, view, mags=None, shared=False, scale=None):
    """A row of gradient tiles. Every tile is scaled by its own 99.9th percentile (brightness then compares
    positions inside a tile, not tiles); shared = one scale for the row; scale = that scale, given.
    Returns (tiles, the shared scale or None)."""
    fields = [grad_field(g, x, view, None if mags is None else mags[k]) for k, (g, x) in enumerate(zip(gs, xs))]
    if shared and scale is None:
        scale = q999(np.stack(fields))
    return [grad_draw(v, view, scale or q999(v)) for v in fields], scale


def grad_stats(g, patch, net):
    """Share of a map's L1 mass inside the target patch and inside the 3 x 3 patches around it. g [3, S, S]."""
    m, P = np.abs(g).sum(0), net.patch
    r, c = divmod(int(patch), net.grid)
    tot = max(float(m.sum()), 1e-30)
    return tuple(float(m[max(0, r - k) * P:(r + k + 1) * P, max(0, c - k) * P:(c + k + 1) * P].sum() / tot)
                 for k in (0, 1))


def pool(v, P):
    """[K, S, S] -> [K, G * G]: the sum over the pixels of every patch."""
    K, S, _ = v.shape
    return v.reshape(K, S // P, P, S // P, P).sum((2, 4)).reshape(K, -1)


DELETE = dict(cell=8, frac=0.1, random=10)


def deletion(net, kind, b, f, x, patch, maps, rng, frac=None):
    """Which saliency map points at pixels the activation needs? The input is cut into cells of `cell` pixels; the
    `frac` (DELETE) of them that hold the most saliency are replaced by the letterbox color and the activation is measured
    again (a real forward pass), next to `random` random sets of as many cells. maps {name: [K, S, S] >= 0}.
    Returns {name: activation after the deletion [K]} and 'random': [K, random]."""
    dev, K, cell = x.device, len(x), DELETE["cell"]
    n = net.size // cell
    k, names = max(1, round((frac or DELETE["frac"]) * n * n)), list(maps)
    sel = torch.zeros(K, len(names) + DELETE["random"], n * n, dtype=torch.bool, device=dev)
    for j, name in enumerate(names):
        sal = torch.as_tensor(maps[name], device=dev).reshape(K, n, cell, n, cell).sum((2, 4)).reshape(K, -1)
        sel[:, j].scatter_(1, sal.topk(k, 1).indices, True)
    for j in range(DELETE["random"]):
        for i in range(K):
            sel[i, len(names) + j, torch.as_tensor(rng.choice(n * n, k, replace=False), device=dev)] = True
    V = sel.shape[1]
    m = sel.view(-1, 1, n, n).float().repeat_interleave(cell, -1).repeat_interleave(cell, -2)
    out = measure(net, kind, b, f, x.repeat_interleave(V, 0) * (1 - m) + net.fill * m, patch.repeat_interleave(V))
    out = out.view(K, V).cpu().numpy()
    return {**{name: out[:, j] for j, name in enumerate(names)}, "random": out[:, len(names):]}


# ----------------------------------------------------------------------------------------------- guided projection

class GuidedGELU(torch.autograd.Function):
    """GELU forward; backward the rule of Guided Backprop (Springenberg et al., 2015) instead of GELU's derivative:
    only positive signals pass, and only through units whose input is positive."""

    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x)
        return nnf.gelu(x)

    @staticmethod
    def backward(ctx, g):
        return g.clamp_min(0) * (ctx.saved_tensors[0] > 0)


def frozen_norm(ln, x):
    """A LayerNorm whose scale (1 / sd of the token) is a constant of the backward pass."""
    x = x - x.mean(-1, keepdim=True)
    return x / (x.pow(2).mean(-1, keepdim=True) + ln.eps).sqrt().detach() * ln.weight + ln.bias


def frozen_attention(at, x):
    """Self-attention whose weights are constants of the backward pass: the signal goes back through the values only,
    to the tokens the model attended to."""
    B, N, C = x.shape
    q, k, v = at.qkv(x).reshape(B, N, 3, at.num_heads, C // at.num_heads).permute(2, 0, 3, 1, 4).unbind(0)
    w = ((q * at.scale) @ k.transpose(-2, -1)).softmax(-1).detach()
    return at.proj((w @ v).transpose(1, 2).reshape(B, N, C))


def guided_feat(net, x01, kind, b):
    """Net.feat with the three backward rules above. The forward values are the model's own (self test)."""
    t = net.model.prepare_tokens_with_masks((x01 - net.mean) / net.std)
    for i, blk in enumerate(net.blocks[:b + 1]):
        t = t + blk.ls1(frozen_attention(blk.attn, frozen_norm(blk.norm1, t)))
        h = GuidedGELU.apply(blk.mlp.fc1(frozen_norm(blk.norm2, t)))
        if kind == "mlp" and i == b:
            return h
        t = t + blk.ls2(blk.mlp.fc2(h))
    return frozen_norm(net.model.norm, t) if net.norm == "final" else t


def guided_gradient(net, kind, b, f, x01, patch):
    """The input "gradient" of activation[image, patch, f] under the guided rules. -> (g [K, 3, S, S], activation)"""
    x = x01.detach().clone().requires_grad_(True)
    act = guided_feat(net, x, kind, b)[torch.arange(len(x), device=x.device), net.pre + patch, f]
    (g,) = torch.autograd.grad(act.sum(), x)
    return g.detach(), act.detach()


def edges(x):
    """The image's own outlines, no network involved (image - Gaussian blur): the control for the projection's shape."""
    return x - baseline_of(x, "blur", GUIDED["edge_sigma"], None)


def patch_mass(g, P):
    """[K, 3, S, S] -> [K, 1, G, G]: the L1 mass of every patch."""
    return nnf.avg_pool2d(g.abs().sum(1, keepdim=True), P) * P * P


def shift_offsets(n, P):
    """n offsets (pixels) spread evenly over one patch, symmetric around 0."""
    return [int(np.floor((i + 0.5) * P / n - P / 2 + 0.5)) for i in range(n)]


def guided_projection(net, kind, b, f, x01, patch, n, bs):
    """A clear picture of what drives ONE activation per image. A ViT has no ReLU / pooling network to run backwards,
    and the guided rule alone is not to be trusted here: in the deep blocks it puts its mass on patches the
    activation does not need. So the two questions are answered by two backward passes:
        where   the share of the PLAIN gradient's L1 mass in every patch (the model's true derivative)
        shape   the guided gradient inside the patch, scaled to that share
    and both are averaged over n x n shifts of the image by less than a patch, every map shifted back: the 14-pixel
    grid of the patch embedding averages out, the image's structure stays. A shift counts with the activation it
    leaves at the target patch (the patch stays the same, its content moves by up to half a patch). Returns
        map   [K, 3, S, S]  the projection (relative values; its mass per patch is the plain gradient's)
        edge  [K, 3, S, S]  the same 'where' filled with the image's own outlines instead: the control for 'shape'
        act   [n * n, K]    the activation at every shift"""
    K, dev, P, S = len(x01), x01.device, net.patch, net.size
    off, m = shift_offsets(n, P), P // 2 + 1
    pad = nnf.pad(x01, (m,) * 4, mode="replicate")
    tot, edge, acts = torch.zeros_like(x01), torch.zeros_like(x01), torch.zeros(n * n, K, device=dev)
    near = lambda v: nnf.interpolate(v, size=(S, S), mode="nearest")

    def step(lo, hi):
        j = torch.arange(lo, hi, device=dev)
        i, k = j // K, j % K
        at = [(m - off[s // n], m - off[s % n]) for s in i.tolist()]
        xs = torch.stack([pad[q, :, y:y + S, x:x + S] for q, (y, x) in zip(k.tolist(), at)])
        raw, act = gradients(net, kind, b, f, xs, patch[k])
        where = patch_mass(raw, P)
        where = where / where.sum((2, 3), keepdim=True).clamp_min(1e-30) * act.clamp_min(0).view(-1, 1, 1, 1)
        for out, shape in ((tot, guided_gradient(net, kind, b, f, xs, patch[k])[0]), (edge, edges(xs))):
            g = nnf.pad(shape * near(where / patch_mass(shape, P).clamp_min(1e-30)), (m,) * 4)
            back = torch.stack([g[q, :, 2 * m - y:2 * m - y + S, 2 * m - x:2 * m - x + S] for q, (y, x) in enumerate(at)])
            out.index_add_(0, k, back)
        acts[i, k] = act
    guarded(step, n * n * K, [bs])
    return dict(map=tot / n ** 2, edge=edge / n ** 2, act=acts)


def mass_window(m, P):
    """The smallest square window (sides are multiples of the patch size) that holds GUIDED['window_share'] of a map's
    mass; of several, the one centred best on the map (its weighted median). m [S, S] >= 0 -> (x0, y0, side). A
    compact pattern is enlarged by it; a spread one keeps the whole image."""
    S, tot = len(m), float(m.sum())
    if tot <= 0:
        return 0, 0, S
    cy, cx = (int(np.searchsorted(m.sum(ax, dtype=np.float64).cumsum(), tot / 2)) for ax in (1, 0))
    c = np.pad(m.astype(np.float64).cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    for side in range(GUIDED["window_min"], S, P):
        o = np.unique(np.r_[np.arange(0, S - side + 1, GUIDED["window_step"]), S - side])
        w = c[np.ix_(o + side, o + side)] - c[np.ix_(o, o + side)] - c[np.ix_(o + side, o)] + c[np.ix_(o, o)]
        if w.max() >= GUIDED["window_share"] * tot:
            far = (o[:, None] + side / 2 - cy) ** 2 + (o[None] + side / 2 - cx) ** 2
            y, x = np.unravel_index(int(np.where(w >= GUIDED["window_share"] * tot, far, np.inf).argmin()), w.shape)
            return int(o[x]), int(o[y]), side
    return 0, 0, S


def cut(tile, win, size):
    """The window (x0, y0, side) of a tile at the input resolution, enlarged to size x size."""
    x, y, n = win
    return np.asarray(Image.fromarray(tile[y:y + n, x:x + n]).resize((size, size), Image.LANCZOS))


def outline(tile, win):
    """The window drawn on a tile at the input resolution (nothing when it is the whole image)."""
    x, y, n = win
    if n >= len(tile):
        return tile
    im = Image.fromarray(tile)
    ImageDraw.Draw(im).rectangle([x, y, x + n - 1, y + n - 1], outline=(255, 220, 0))
    return np.asarray(im)


def guided_tiles(arr):
    """Projections [K, 3, S, S] -> uint8 tiles, 0 = neutral gray, every tile on its own scale (99.5th percentile of
    |value|: a little more contrast than the gradient rows, so that thin outlines stay visible)."""
    return [grad_draw(v, "signed", max(float(np.quantile(np.abs(v), 0.995)), 1e-20)) for v in arr]


# ----------------------------------------------------------------------------------------------- feature mask

def baseline_of(x, name, sigma, fill):
    """The image that replaces what a mask (or an occluder) takes away. 'mean': the letterbox color of the
    preprocessing (fish_crop.MEAN_RGB); 'gray': 0.5; 'blur': the image itself, Gaussian-blurred (sigma pixels)."""
    if name == "blur":
        from torchvision.transforms.functional import gaussian_blur
        return gaussian_blur(x, 2 * int(3 * sigma) + 1, sigma)
    return (fill if name == "mean" else torch.full_like(fill, 0.5)).expand_as(x)


def tv2(m):
    """Total variation of masks [n, 1, H, W]: mean absolute difference of neighbours, both directions. -> [n]"""
    return ((m[..., 1:, :] - m[..., :-1, :]).abs().mean((1, 2, 3))
            + (m[..., :, 1:] - m[..., :, :-1]).abs().mean((1, 2, 3)))


def up(m, size):
    """A mask at the input resolution: bilinear (smooth, stays inside [0, 1]). A lower-resolution mask does not get
    finer by this - its resolution is the one it was optimized at."""
    return m if m.shape[-1] == size else nnf.interpolate(m, size=(size, size), mode="bilinear", align_corners=False)


def smooth(m, sigma):
    """Gaussian blur of masks [n, 1, r, r], sigma in THEIR cells (reflecting border; stays inside [0, 1]). A mask
    that has passed it cannot hold structure much finer than sigma: a lone cell is spread to a faint spot."""
    if sigma <= 0:
        return m
    from torchvision.transforms.functional import gaussian_blur
    return gaussian_blur(m, 2 * min(int(np.ceil(3 * sigma)), m.shape[-1] - 1) + 1, sigma)


def mask_of(z, a, S):
    """logits [n, 1, r, r] -> (mask at r x r, mask at the input size): sigmoid, Gaussian blur of --mask-smooth input
    pixels, bilinear upsampling."""
    low = smooth(torch.sigmoid(z), a.mask_smooth * z.shape[-1] / S)
    return low, up(low, S)


def mask_target(a0, ab, rho):
    """The activation a masked image has to keep, and the margin (original - baseline) that scales the loss.
    a0 > 0:  rho * a0 + (1 - rho) * max(ab, 0)   at least rho of the original activation AND at least rho of the
                                                 way up from the baseline activation (the stricter of the two)
    a0 <= 0: ab + rho * (a0 - ab)                only 'of the way up from the baseline' has a meaning
    Without a margin (original not above the baseline) there is nothing to keep: no mask is fitted."""
    return torch.where(a0 > 0, rho * a0 + (1 - rho) * ab.clamp_min(0), ab + rho * (a0 - ab)), a0 - ab


def mask_defaults(a):
    """--mask-area / --mask-tv left out: the weights of the mode (the two terms mean different things per mode)."""
    w = MASK_WEIGHTS[a.mask_mode]
    a.mask_area, a.mask_tv = w[0] if a.mask_area is None else a.mask_area, w[1] if a.mask_tv is None else a.mask_tv
    if a.mask_mode == "region" and not all(0 < q < 0.9 for q in a.mask_areas):
        raise SystemExit("--mask-areas: every budget must lie in (0, 0.9)")
    return a


def mask_stages(a):
    return [r for r in (28, 56, 112) if r < a.mask_res] + [a.mask_res] if a.mask_multiscale else [a.mask_res]


def mask_tag(a):
    return f"{a.mask_mode}_{a.mask_baseline}_r{a.mask_res}{'ms' if a.mask_multiscale else ''}"


def fit_region(net, kind, b, f, x, base, patch, target, margin, ab, a, gen):
    """Feature mask optimization, mode 'region' (after Fong, Patrick & Vedaldi 2019, "extremal perturbations"): for
    every image [n] and every area budget of --mask-areas one mask is optimized, all in one batch; the frozen model
    sees masked = x * mask + base * (1 - mask) and the ONLY optimized tensor is the mask logits z.
        mask = blur(sigmoid(z)) at mask_res x mask_res (Gaussian, --mask-smooth input pixels), bilinear to the input
        loss = -min(rel, 1) + area * ramp * mean((sort(mask) - template_a)^2) + tv * TV(mask)
        rel  = (activation - baseline activation) / margin     of the fixed (block, feature, patch)
    template_a: the sorted values of a mask that is 1 on a share `a` of its cells and 0 elsewhere. Matching it fixes
    the area AND makes the mask binary, which the plain area penalty of mode 'blend' does not: there a mask of 0.1
    everywhere - the whole image at a tenth of its contrast - is the cheapest answer. The blur is what makes the
    binary mask a REGION: without it the optimizer scatters single cells over the image (a sparse dot pattern that
    drives the feature but shows no part of the fish); blurred, a lone cell is faint, and only a blob wider than the
    blur reaches 1. The reward stops at the original activation: nothing is gained by exceeding it. `ramp` grows
    from 0 to 1 over the first quarter of the steps, so the model's gradient orders the cells before the area term
    commits them. Of the last fifth of the iterates (the area has settled by then) the one with the highest
    activation is kept per budget. Per image the mask of the smallest budget whose measured activation is at or
    above the target is returned; if no budget reaches it, the mask with the highest activation is returned and
    `met` is False.
    Returns the keys of fit_blend plus by_area: nominal [A], area / act [n, A] of every budget's final mask."""
    dev, n, S, stages = x.device, len(x), net.size, mask_stages(a)
    budgets = torch.tensor(sorted(a.mask_areas), device=dev)
    A, rep = len(budgets), lambda t: t.repeat_interleave(len(budgets), 0)
    X, B, P, MG, AB = rep(x), rep(base), rep(patch), rep(margin), rep(ab)

    def template(r):  # [n * A, r * r]: zeros, then round(a r^2) ones
        cells = torch.arange(r * r, device=dev)[None]
        return (cells >= ((1 - budgets) * r * r).round()[:, None]).float().repeat(n, 1)

    bounds = np.linspace(0, a.mask_steps, len(stages) + 1).round().astype(int)
    z = (torch.randn(n * A, 1, stages[0], stages[0], generator=gen) * 0.01).to(dev).requires_grad_(True)
    opt, tmpl, ramp, stage = torch.optim.Adam([z], lr=a.mask_lr), template(stages[0]), max(1, a.mask_steps // 4), 0
    acts, areas, snaps = [], [], {}
    keep, keep_act = torch.zeros(n * A, 1, S, S, device=dev), torch.full((n * A,), -torch.inf, device=dev)
    keep_step, keep_loss = torch.zeros(n * A, dtype=torch.long, device=dev), torch.zeros(n * A, device=dev)
    snap_at = set(np.linspace(0, a.mask_steps, 6).round().astype(int).tolist())
    for step in range(a.mask_steps + 1):
        if stage + 1 < len(stages) and step == bounds[stage + 1]:  # the next resolution starts from this mask
            stage += 1
            z = nnf.interpolate(z.detach(), size=(stages[stage],) * 2, mode="bilinear", align_corners=False)
            opt, tmpl = torch.optim.Adam([z.requires_grad_(True)], lr=a.mask_lr), template(stages[stage])
        low, m = mask_of(z, a, S)
        act = net.at(X * m + B * (1 - m), kind, b, f, P)
        fit = ((low.flatten(1).sort(1).values - tmpl) ** 2).mean(1)
        loss = -((act - AB) / MG).clamp(max=1) + a.mask_area * min(1.0, step / ramp) * fit + a.mask_tv * tv2(m)
        with torch.no_grad():
            acts.append(act.detach())
            areas.append(m.mean((1, 2, 3)))
            if step in snap_at:
                snaps[step] = (m.detach()[:, 0] * 255).round().byte().cpu()
            if step >= 0.8 * a.mask_steps:
                high = act > keep_act
                keep[high], keep_act = m.detach()[high], torch.where(high, act.detach(), keep_act)
                keep_step, keep_loss = torch.where(high, step, keep_step), torch.where(high, loss.detach(), keep_loss)
        if step == a.mask_steps:
            break
        opt.zero_grad(set_to_none=True)
        loss.sum().backward()
        opt.step()
    M = keep.half().float()
    got = measure(net, kind, b, f, X * M + B * (1 - M), P).view(n, A)  # of the stored (float16) masks
    met = got >= target[:, None]
    q = torch.where(met.any(1), met.float().argmax(1), got.argmax(1))  # the smallest budget that does it
    pick = torch.arange(n, device=dev) * A + q
    return dict(mask=M[pick], met=met.any(1), act=torch.stack(acts)[:, pick], area=torch.stack(areas)[:, pick],
                step=keep_step[pick], loss=keep_loss[pick],
                snaps={st: v[pick.cpu()] for st, v in snaps.items()},
                by_area=dict(nominal=budgets, area=M.mean((1, 2, 3)).view(n, A), act=got))


def fit_blend(net, kind, b, f, x, base, patch, target, margin, a):
    """Feature mask optimization, mode 'blend': the area is free and penalized by its mean.
        mask = blur(sigmoid(z)) at mask_res x mask_res, bilinear to the input size      1 = keep, 0 = baseline
        masked = x * mask + base * (1 - mask)
        loss = act * hinge(target - activation(masked)) / margin + area * mean(mask) + tv * TV(mask)
    hinge(s) = max(s, 0) ('linear') or its square ('squared'); the activation is the one of the fixed (block,
    feature, patch). --mask-multiscale: the logits start at 28 x 28 and are upsampled stage by stage up to mask_res.
    The loss alone decides nothing: of all iterates, the one with the smallest area whose activation is at or above
    the target (measured, with a slack of 0.1% of the margin) is returned; if none is, the iterate with the highest
    activation is returned and `met` is False. Returns mask [n, 1, S, S] (float16 values), met [n], the histories
    act / area [steps + 1, n], the step of the returned iterate, the loss of the last iterate, mask snapshots.
    Nothing in this loss asks for a REGION: mean(mask) is as small for a faint copy of the whole image as for a
    small part of it at full strength, and the model often keeps the activation for the faint copy (mode 'region')."""
    dev, n, S, stages = x.device, len(x), net.size, mask_stages(a)
    bounds = np.linspace(0, a.mask_steps, len(stages) + 1).round().astype(int)
    z = torch.full((n, 1, stages[0], stages[0]), float(a.mask_init), device=dev, requires_grad=True)
    opt = torch.optim.Adam([z], lr=a.mask_lr)
    best_area, top_act = torch.full((n,), torch.inf, device=dev), torch.full((n,), -torch.inf, device=dev)
    best, top = torch.zeros(n, 1, S, S, device=dev), torch.zeros(n, 1, S, S, device=dev)
    best_step, top_step = torch.zeros(n, dtype=torch.long, device=dev), torch.zeros(n, dtype=torch.long, device=dev)
    acts, areas, snaps, stage = [], [], {}, 0
    snap_at = set(np.linspace(0, a.mask_steps, 6).round().astype(int).tolist())
    for step in range(a.mask_steps + 1):
        if stage + 1 < len(stages) and step == bounds[stage + 1]:  # the next resolution starts from this mask
            stage += 1
            z = nnf.interpolate(z.detach(), size=(stages[stage],) * 2, mode="bilinear", align_corners=False)
            opt = torch.optim.Adam([z.requires_grad_(True)], lr=a.mask_lr)
        m = mask_of(z, a, S)[1]
        act = net.at(x * m + base * (1 - m), kind, b, f, patch)
        area = m.mean((1, 2, 3))
        short = torch.relu(target - act) / margin
        loss = a.mask_act * (short if a.mask_hinge == "linear" else short ** 2) + a.mask_area * area + a.mask_tv * tv2(m)
        with torch.no_grad():
            acts.append(act.detach())
            areas.append(area.detach())
            good = (act >= target + 1e-3 * margin) & (area < best_area)
            best_area, best_step = torch.where(good, area, best_area), torch.where(good, step, best_step)
            best[good] = m.detach()[good]
            high = act > top_act
            top_act, top_step = torch.where(high, act, top_act), torch.where(high, step, top_step)
            top[high] = m.detach()[high]
            if step in snap_at:
                snaps[step] = (m.detach()[:, 0] * 255).round().byte().cpu()
        if step == a.mask_steps:
            break
        opt.zero_grad(set_to_none=True)
        loss.sum().backward()
        opt.step()
    met = torch.isfinite(best_area)
    return dict(mask=torch.where(met[:, None, None, None], best, top).half().float(), met=met, act=torch.stack(acts),
                area=torch.stack(areas), step=torch.where(met, best_step, top_step), loss=loss.detach(), snaps=snaps)


def moved_masks(M, n, gen):
    """n copies of one mask [1, S, S], each flipped / transposed at random and rolled by a random offset (wrapping
    round the image): the same values, shape and smoothness, in another place."""
    out = []
    for _ in range(n):
        fh, fv, tr = torch.randint(0, 2, (3,), generator=gen).tolist()
        m = M.flip(-1) if fh else M
        m = m.flip(-2) if fv else m
        m = m.transpose(-1, -2) if tr else m
        out.append(torch.roll(m, torch.randint(0, M.shape[-1], (2,), generator=gen).tolist(), (-2, -1)))
    return torch.stack(out)


def blob_masks(M, n, gen, sigmas=(4, 8, 16, 32)):
    """n masks with exactly the values of M [1, S, S] (the same area, the same histogram) laid out by the rank
    order of Gaussian-blurred noise; of the blurs tried, the one whose masks have the total variation closest to
    M's is used. Random regions of comparable smoothness - in general several blobs, not one connected region.
    Returns (masks [n, 1, S, S], sigma of the blur)."""
    from torchvision.transforms.functional import gaussian_blur
    S, vals, want = M.shape[-1], M.flatten().sort().values, tv2(M[None]).item()
    noise, best = torch.randn(n, 1, S, S, generator=gen).to(M.device), None
    for sg in sigmas:
        rank = gaussian_blur(noise, 2 * int(3 * sg) + 1, sg).flatten(1).argsort(1).argsort(1)
        cand = vals[rank].view(n, 1, S, S)
        d = abs(tv2(cand).mean().item() - want)
        if best is None or d < best[0]:
            best = (d, cand, sg)
    return best[1], best[2]


def u8img(xs):
    """float [K, 3, S, S] in [0, 1] (numpy) -> uint8 [K, S, S, 3]"""
    return (np.clip(xs, 0, 1).transpose(0, 2, 3, 1) * 255).round().astype(np.uint8)


def mask_views(xs, M, base):
    """Pictures of masks, numpy. xs, base [K, 3, S, S] in [0, 1], M [K, S, S] -> uint8 tiles [K, S, S, 3]:
    mask, overlay, pattern = the kept pixels on NEUTRAL GRAY (for the eye only: the model never saw it), and the two
    images the model was given: kept = x M + base (1 - M), removed = x (1 - M) + base M."""
    m = M[:, None].astype(np.float32)
    return dict(mask=u8img(np.repeat(m, 3, 1)), overlay=u8img(xs * (0.3 + 0.7 * m)),
                pattern=u8img(xs * m + 0.5 * (1 - m)), kept=u8img(xs * m + base * (1 - m)),
                removed=u8img(xs * (1 - m) + base * m))


def small_tiles(tiles, size=112):
    """uint8 tiles at `size` pixels: thumbnails kept beside the raw arrays, for the sheets that compare blocks."""
    return np.stack([np.asarray(Image.fromarray(t).resize((size, size), Image.LANCZOS)) for t in tiles])


def mean_sd(v):
    return [float(np.mean(v)), float(np.std(v))]


def pct(v, digits=0):
    return "n/a" if v is None or not np.isfinite(v) else f"{100 * v:.{digits}f}%"


def avg(rows, *path):
    """Mean of a (nested) number over the rows that have it; None when no row does."""
    vals = []
    for r in rows:
        for k in path:
            r = None if r is None else r.get(k) if isinstance(r, dict) else r[k]
        if r is not None and np.isfinite(r):
            vals.append(float(r))
    return float(np.mean(vals)) if vals else None


def add_mask(c, rec, kind, b, f, x, tg, pos):
    """Feature mask optimization on the top images, then what the masks are worth: every number below is the
    activation of the same (block, feature, patch) in a real forward pass of the image that is described."""
    a, net, K, S, dev, pt, a0 = c.a, c.net, len(x), c.net.size, c.net.dev, tg["pt"], tg["a0"]
    sd, name = max(rec["dataset_std"], 1e-12), f"{rec['id']}_{c.sel}_{mask_tag(a)}_{short_key(c.conf['mask'])}"
    bases = {n: baseline_of(x, n, a.mask_blur_sigma, net.fill) for n in BASELINES}
    ab = {n: measure(net, kind, b, f, v, pt) for n, v in bases.items()}
    base = bases[a.mask_baseline]
    target, margin = mask_target(a0, ab[a.mask_baseline], a.mask_retention)
    live = margin > a.min_margin * sd
    idx, T, nan = live.nonzero().flatten(), a.mask_steps + 1, float("nan")
    M, met = torch.zeros(K, 1, S, S, device=dev), torch.zeros(K, dtype=torch.bool, device=dev)
    h_act, h_area = torch.full((T, K), nan, device=dev), torch.full((T, K), nan, device=dev)
    loss_last, at_step, snaps = torch.full((K,), nan, device=dev), torch.zeros(K, dtype=torch.long, device=dev), {}
    seen = c.stats["mask_range"]

    gen = torch.Generator().manual_seed(a.seed + 7907 * (b + 1) + f)
    budgets = sorted(a.mask_areas) if a.mask_mode == "region" else []
    by_area = np.full((2, K, len(budgets)), np.nan, np.float32)  # measured area, activation of every budget's mask

    def chunk(lo, hi):  # a CUDA out-of-memory error halves the number of images optimized together
        j = idx[lo:hi]
        if a.mask_mode == "region":
            r = fit_region(net, kind, b, f, x[j], base[j], pt[j], target[j], margin[j], ab[a.mask_baseline][j], a, gen)
            by_area[0, j.cpu().numpy()], by_area[1, j.cpu().numpy()] = \
                r["by_area"]["area"].cpu().numpy(), r["by_area"]["act"].cpu().numpy()
        else:
            r = fit_blend(net, kind, b, f, x[j], base[j], pt[j], target[j], margin[j], a)
        M[j], met[j], h_act[:, j], h_area[:, j], loss_last[j], at_step[j] = \
            r["mask"], r["met"], r["act"], r["area"], r["loss"], r["step"]
        seen[0], seen[1] = min(seen[0], float(r["mask"].min())), max(seen[1], float(r["mask"].max()))
        for st, v in r["snaps"].items():
            snaps.setdefault(st, torch.zeros(K, S, S, dtype=torch.uint8))[j.cpu()] = v
    guarded(chunk, len(idx), [max(len(idx), 1)])

    others = c.load_x(np.random.default_rng(a.seed + f).choice(len(c.df), a.mask_other, replace=False).tolist())
    geo = geometry(c, pos)
    area0 = float(torch.sigmoid(torch.tensor(float(a.mask_init)))) if a.mask_mode == "blend" else 1.0
    rows, n_r = [], a.mask_random
    for k in range(K):
        row = dict(rank=k + 1, status="no_margin", activation=float(a0[k]),
                   baseline_activation=float(ab[a.mask_baseline][k]), margin_in_sd=float(margin[k] / sd))
        rows.append(row)
        if not live[k]:
            continue
        m, xk, bk, mg, abk, o = M[k:k + 1], x[k:k + 1], base[k:k + 1], float(margin[k]), \
            float(ab[a.mask_baseline][k]), float(a0[k])
        shift = moved_masks(M[k], n_r, gen)
        blob, blob_sigma = blob_masks(M[k], n_r, gen)
        color = (xk * m).sum((2, 3), keepdim=True) / m.sum().clamp_min(1e-6)  # mean color of what the mask keeps
        mix = lambda mm, src=xk, bg=bk: src * mm + bg * (1 - mm)
        parts = [mix(m), mix(1 - m), mix(shift), mix(1 - shift), mix(blob), mix(1 - blob),
                 mix(m, color.expand_as(xk)), mix(m, others)]
        parts += [v for n in BASELINES for v in (mix(m, xk, bases[n][k:k + 1]), mix(1 - m, xk, bases[n][k:k + 1]))]
        v = measure(net, kind, b, f, torch.cat(parts), pt[k].expand(sum(len(q) for q in parts))).cpu().numpy()
        cut = np.cumsum([0] + [len(q) for q in parts])
        keep, gone, k_shift, g_shift, k_blob, g_blob, sil, oth, *cross = [v[cut[i]:cut[i + 1]] for i in range(len(parts))]
        rel, lost = lambda t: (t - abk) / mg, lambda t: (o - t) / mg
        short = max(float(target[k]) - float(keep[0]), 0) / mg
        row.update(
            status="not_met" if keep[0] < float(target[k]) else "ok" if float(m.mean()) < 0.9 * area0 else "no_reduction",
            target=float(target[k]), masked_activation=float(keep[0]), removed_activation=float(gone[0]),
            retention=float(keep[0] / o) if o > a.min_margin * sd else None, retention_rel=float(rel(keep[0])),
            drop=float(o - gone[0]), drop_rel=float(lost(gone[0])), area=float(m.mean()),
            area_05=float((m > 0.5).float().mean()), tv=float(tv2(m)), selected_step=int(at_step[k]),
            loss_last=float(loss_last[k]),
            loss_selected=float(a.mask_act * (short if a.mask_hinge == "linear" else short ** 2)
                                + a.mask_area * float(m.mean()) + a.mask_tv * float(tv2(m)))
            if a.mask_mode == "blend" else float(loss_last[k]),  # region: the loss of the returned iterate
            random_shift=dict(keep_rel=mean_sd(rel(k_shift)), drop_rel=mean_sd(lost(g_shift))),
            random_blob=dict(keep_rel=mean_sd(rel(k_blob)), drop_rel=mean_sd(lost(g_blob)), blur_sigma=blob_sigma),
            silhouette_rel=float(rel(sil[0])), other_content_rel=mean_sd(rel(oth)), baselines={})
        r0, c0 = divmod(int(pt[k]), net.grid)  # where the region lies
        mass, P = float(m.sum().clamp_min(1e-9)), net.patch
        C, Bx = rect_mask(geo[k]["content"], S, dev), rect_mask(geo[k]["box"], S, dev)
        ys, xs_ = torch.meshgrid(torch.arange(S, device=dev) + 0.5, torch.arange(S, device=dev) + 0.5, indexing="ij")
        cy, cx = float((m[0, 0] * ys).sum() / mass), float((m[0, 0] * xs_).sum() / mass)
        row.update(at_target=float(m[0, 0, r0 * P:(r0 + 1) * P, c0 * P:(c0 + 1) * P].mean()),
                   centroid_to_target_px=float(np.hypot(cy - (r0 + 0.5) * P, cx - (c0 + 0.5) * P)),
                   in_content=float((m * C).sum() / mass), content_share=float(C.mean()),
                   in_box=float((m * Bx).sum() / mass), box_share=float(Bx.mean()))
        if budgets:  # what every area budget reached: the sufficiency curve of this image
            row["by_area"] = [dict(budget=float(q), area=float(by_area[0, k, i]), retention_rel=float(rel(by_area[1, k, i])))
                              for i, q in enumerate(budgets)]
        for n, kp, gn in zip(BASELINES, cross[::2], cross[1::2]):
            mn = o - float(ab[n][k])  # the margin towards THIS replacement
            usable = mn > a.min_margin * sd
            row["baselines"][n] = dict(baseline_activation=float(ab[n][k]),
                                       keep_rel=float((kp[0] - float(ab[n][k])) / mn) if usable else None,
                                       drop_rel=float((o - gn[0]) / mn) if usable else None)
    done = [r for r in rows if r["status"] in ("ok", "no_reduction")]
    summ = dict(images=K, **{s_: sum(r["status"] == s_ for r in rows) for s_ in STATUS},
                area=avg(done, "area"), retention=avg(done, "retention"), retention_rel=avg(done, "retention_rel"),
                drop_rel=avg(done, "drop_rel"), silhouette_rel=avg(done, "silhouette_rel"),
                at_target=avg(done, "at_target"), centroid_to_target_px=avg(done, "centroid_to_target_px"),
                in_content=avg(done, "in_content"), content_share=avg(done, "content_share"),
                in_box=avg(done, "in_box"), box_share=avg(done, "box_share"),
                other_content_rel=avg(done, "other_content_rel", 0),
                random_shift_keep_rel=avg(done, "random_shift", "keep_rel", 0),
                random_shift_drop_rel=avg(done, "random_shift", "drop_rel", 0),
                random_blob_keep_rel=avg(done, "random_blob", "keep_rel", 0),
                random_blob_drop_rel=avg(done, "random_blob", "drop_rel", 0),
                keep_above_random=sum(r["retention_rel"] > max(r["random_shift"]["keep_rel"][0],
                                                               r["random_blob"]["keep_rel"][0]) for r in done),
                drop_above_random=sum(r["drop_rel"] > max(r["random_shift"]["drop_rel"][0],
                                                          r["random_blob"]["drop_rel"][0]) for r in done),
                not_met_retention_rel=avg([r for r in rows if r["status"] == "not_met"], "retention_rel"),
                **{f"{n}_{q}": avg(done, "baselines", n, q) for n in BASELINES for q in ("keep_rel", "drop_rel")})
    stages = mask_stages(a)
    info = dict(
        id=rec["id"], select=c.sel, variant=name, block=b + 1, kind=kind, index=f, config=c.conf["mask"],
        mode=a.mask_mode, baseline=a.mask_baseline, optimized_resolution=stages[-1], stages=stages,
        rendered_resolution=S, budgets=budgets, smooth_sigma_px=a.mask_smooth,
        upsampling="bilinear" if stages[-1] != S else "none (the mask is optimized pixel by pixel)",
        resolution_note=f"the mask was optimized on a {stages[-1]} x {stages[-1]} grid ({S / stages[-1]:.3g} px per "
                        f"cell) and blurred with sigma {a.mask_smooth:g} px: its outline is no sharper than that, "
                        "whatever the size it is drawn at",
        target_rule="a0 > 0: rho a0 + (1 - rho) max(ab, 0); else ab + rho (a0 - ab)   [a0 original, ab baseline]",
        loss="-min(rel, 1) + mask_area * ramp * mean((sort(mask) - template_a)^2) + mask_tv * TV(mask), one mask per "
             "area budget a; returned: the mask of the smallest budget whose measured activation reaches the target"
        if a.mask_mode == "region" else
        f"mask_act * {'max(target - a, 0)' if a.mask_hinge == 'linear' else 'max(target - a, 0)^2'} / margin + "
        "mask_area * mean(mask) + mask_tv * TV(mask); returned: the smallest-area iterate at or above the target",
        relative="_rel = (activation - baseline activation) / (original - baseline activation); drop_rel = (original "
                 "- activation) / the same margin. retention = masked / original, given only for a positive original",
        random="shift = the mask itself flipped / rolled to a random place; blob = its values rearranged by blurred "
               f"noise of matching total variation; {n_r} of each, [mean, sd]",
        controls="silhouette = the mask filled with the mean color of what it keeps (same outline, no pattern); "
                 f"other_content = {a.mask_other} random images of the set seen through the same mask",
        where="at_target = mean mask value over the target patch; centroid_to_target_px = distance from the mask's "
              "centre of mass to the centre of the target patch; in_content / in_box = share of the mask's mass inside "
              "the image content / the detector box, to be read against content_share / box_share (what a mask laid "
              "out at random would give). Mask cells over the letterbox change nothing when the baseline is 'mean'",
        summary=summ, images=rows, patches=pt.tolist(), rows=[t["row"] for t in rec["top"]])
    d, cpu = c.out / "feature_mask", lambda t: t.cpu().numpy()
    d.mkdir(parents=True, exist_ok=True)
    (c.out / "extracted_patterns").mkdir(parents=True, exist_ok=True)
    xs, bn, Mn, steps = cpu(x), cpu(base), cpu(M[:, 0]).astype(np.float16), sorted(snaps)
    v = mask_views(xs, Mn, bn)
    caps = lambda fn: [fn(r) if r["status"] != "no_margin" else ["no margin"] for r in rows]
    tiles = [mark(t, *divmod(q, net.grid), net.grid) for t, q in zip(u8img(xs), pt.tolist())]
    title = (f"Block {b + 1:02d} {kind} {f} | feature mask ({a.mask_mode}): baseline {a.mask_baseline}, optimized at {stages[-1]} x "
             f"{stages[-1]}{' (multi-scale ' + '-'.join(map(str, stages)) + ')' if len(stages) > 1 else ''}, blur sigma "
             f"{a.mask_smooth:g} px, shown at {S} x {S} | target {a.mask_retention:.0%} | {a.mask_steps} steps")
    sheet(title, [
        ("image", tiles, [[t["korean"] or t["species"], f"act {r['activation']:.3g}"] for t, r in zip(rec["top"], rows)]),
        ("mask", v["mask"], caps(lambda r: [f"area {pct(r['area'])}", r["status"]])),
        ("overlay", v["overlay"], None),
        ("pattern\n(gray bg,\ndisplay only)", v["pattern"], None),
        ("kept\n(model input)", v["kept"], caps(lambda r: [f"keeps {pct(r['retention_rel'])}",
                                                           f"random {pct(r['random_shift']['keep_rel'][0])}"])),
        ("removed\n(model input)", v["removed"], caps(lambda r: [f"loses {pct(r['drop_rel'])}",
                                                               f"random {pct(r['random_shift']['drop_rel'][0])}"])),
    ], S).save(d / f"{name}.jpg", quality=88)
    sheet(f"Block {b + 1:02d} {kind} {f} | kept pixels on neutral gray (display only; the model input used the "
          f"{a.mask_baseline} baseline)", [("image", tiles, None), ("pattern", v["pattern"], None)], S) \
        .save(c.out / "extracted_patterns" / f"{name}.jpg", quality=90)
    info.update(sheet=f"feature_mask/{name}.jpg", patterns=f"extracted_patterns/{name}.jpg",
                raw=f"feature_mask/{name}.npz", snapshot_steps=steps)
    if steps:
        sheet(f"masked model input at steps {steps} (columns) | rows = top images",
              [(f"#{k + 1}", [mask_views(xs[k:k + 1], snaps[st][k:k + 1].numpy() / 255, bn[k:k + 1])["kept"][0]
                              for st in steps], None) for k in range(K)], 112).save(d / f"{name}_steps.jpg", quality=88)
        mask_curves(d / f"{name}_curve.png", (cpu(h_act) - cpu(ab[a.mask_baseline])) / cpu(margin), cpu(h_area),
                    a.mask_retention, title, rows if budgets else None)
        info.update(steps_image=f"feature_mask/{name}_steps.jpg", curve=f"feature_mask/{name}_curve.png")
    np.savez_compressed(d / f"{name}.npz", mask=Mn, act_history=cpu(h_act), area_history=cpu(h_area),
                        snapshot_steps=np.array(steps), rows=np.array(info["rows"]), patches=np.array(info["patches"]),
                        snapshot_masks=np.stack([snaps[st].numpy() for st in steps]) if steps else np.zeros(0),
                        original=cpu(a0), baseline=cpu(ab[a.mask_baseline]), target=cpu(target),
                        budgets=np.array(budgets), budget_area=by_area[0], budget_activation=by_area[1],
                        image_small=small_tiles(tiles), pattern_small=small_tiles(v["pattern"]))
    (d / f"{name}.json").write_text(json.dumps(info, indent=1, ensure_ascii=False), encoding="utf-8")
    rec["mask"] = info
    c.stats["mask"].append((name, summ))
    return Mn


def mask_curves(path, rel, area, rho, title, rows=None):
    """Retention (baseline-relative) and retained area against the iteration, one line per image (mode 'region':
    of the returned budget's run) - and, with rows, what every area budget reached."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3 if rows else 2, figsize=(14.2 if rows else 9.6, 3.1), dpi=110)
    a1, a2 = axes[:2]
    for k, r in enumerate(rows or []):
        if "by_area" in r:
            axes[2].plot([q["area"] for q in r["by_area"]], [q["retention_rel"] for q in r["by_area"]], "o-", ms=3, lw=1.1)
    if rows:
        axes[2].axhline(rho, color="0.4", ls="--", lw=1)
        axes[2].set_xscale("log")
        axes[2].set_xlabel("area of the final mask, per budget")
        axes[2].set_ylabel("retention reached")
    for k in range(rel.shape[1]):
        if np.isfinite(rel[:, k]).any():
            a1.plot(rel[:, k], lw=1.1, label=f"#{k + 1}")
            a2.plot(area[:, k], lw=1.1)
    a1.axhline(rho, color="0.4", ls="--", lw=1)
    a1.set_ylim(min(-0.1, float(np.nanmin(rel))) if np.isfinite(rel).any() else -0.1, 1.3)
    a1.set_xlabel("iteration")
    a1.set_ylabel("(act - baseline) / (original - baseline)")
    a2.set_xlabel("iteration")
    a2.set_ylabel("retained area = mean(mask)")
    a2.set_ylim(0, 1)
    a1.legend(fontsize=6, frameon=False, ncol=3)
    fig.suptitle(title[:120], fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


# ----------------------------------------------------------------------------------------------- occlusion, controls

def occlusion_windows(grid, win, dev):
    """explain_classes.py's occluders: one window per patch, win x win patches around it, clipped at the border.
    -> [N, G, G] (1 = covered)"""
    w = torch.zeros(grid * grid, grid, grid, device=dev)
    for k in range(grid * grid):
        r, c = divmod(k, grid)
        w[k, max(0, r - win // 2):r + win // 2 + 1, max(0, c - win // 2):c + win // 2 + 1] = 1
    return w


@torch.no_grad()
def occlude(net, kind, b, f, x, patch, a0, win, base, bs):
    """Input occlusion for an INTERNAL activation: the window is filled with `base`, the activation of the same
    (block, feature, patch) is read again. drop = original - occluded, per window [K, N]; a patch's value in the map
    [K, G, G] = the mean drop of the windows that cover it (explain_classes.py's rule, there for a class score).
    Not feature ablation: here the INPUT is changed and an internal activation is read."""
    wins = occlusion_windows(net.grid, win, x.device)
    px = wins.repeat_interleave(net.patch, -1).repeat_interleave(net.patch, -2)[:, None]
    out, box = torch.empty(len(x), len(wins), device=x.device), [bs]
    for k in range(len(x)):
        def step(lo, hi):
            out[k, lo:hi] = net.at(x[k:k + 1] * (1 - px[lo:hi]) + base[k:k + 1] * px[lo:hi], kind, b, f,
                                   patch[k].expand(hi - lo))
        guarded(step, len(wins), box)
    drop = a0[:, None] - out
    return (drop[:, :, None, None] * wins).sum(1) / wins.sum(0), drop


def add_occlusion(c, rec, kind, b, f, x, tg):
    a, net, G = c.a, c.net, c.net.grid
    maps, drop = occlude(net, kind, b, f, x, tg["pt"], tg["a0"], a.occ_window,
                         baseline_of(x, a.occ_fill, a.mask_blur_sigma, net.fill), a.batch)
    maps, images = maps.cpu().numpy(), []
    for k, p in enumerate(tg["pt"].tolist()):
        r, col = divmod(p, G)
        at = divmod(int(maps[k].argmax()), G)
        pos_part, mg = np.clip(maps[k], 0, None), float(tg["margin"][k]) if tg["live"][k] else None
        images.append(dict(
            max_drop=float(maps[k].max()), max_at=list(at), distance_to_target=max(abs(at[0] - r), abs(at[1] - col)),
            target_drop=float(maps[k, r, col]), min_drop=float(maps[k].min()),
            max_drop_rel=float(maps[k].max() / mg) if mg else None,
            target_drop_rel=float(maps[k, r, col] / mg) if mg else None,
            positive_in_3x3=float(pos_part[max(0, r - 1):r + 2, max(0, col - 1):col + 2].sum()
                                  / max(pos_part.sum(), 1e-30))))
    name = f"{rec['id']}_{c.sel}"
    d = c.out / "internal_occlusion"
    d.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(d / f"{name}.npz", drop_map=maps, window_drop=drop.cpu().numpy(),
                        rows=np.array([t["row"] for t in rec["top"]]), patches=tg["pt"].cpu().numpy())
    rec["occlusion"] = dict(
        config=c.conf["occlusion"], patches=tg["pt"].tolist(), images=images, raw=f"internal_occlusion/{name}.npz",
        what=f"a {a.occ_window} x {a.occ_window}-patch window of the {a.occ_fill} fill slides over the input; drop = "
             "activation - occluded activation of the same (block, feature, patch); _rel = drop / (activation - "
             "activation of an all-fill image); distance in patches (Chebyshev) from the largest drop to the target",
        summary=dict(max_drop_rel=avg(images, "max_drop_rel"), target_drop_rel=avg(images, "target_drop_rel"),
                     distance_to_target=avg(images, "distance_to_target"),
                     positive_in_3x3=avg(images, "positive_in_3x3")))
    return maps


def geometry(c, pos):
    """Per image: the content rectangle (everything outside it is letterbox fill) and the detector box, in input
    pixels [x0, y0, x1, y1] - the arithmetic of fish_crop.classifier_input and explain_classes.content_rect.
    The box is the only 'fish region' there is: no segmentation mask and no anatomical annotation exist."""
    out = []
    for p in pos:
        r = c.df.iloc[p]
        w, h = F.load_rgb(ROOT / r["crop_path"]).size
        box = [float(r[k]) for k in ("cx0", "cy0", "cx1", "cy1")]
        q = F.expand_box(box, w, h)
        qx, qy = int(np.floor(q[0])), int(np.floor(q[1]))
        s, left, top, nw, nh = content_rect(int(np.ceil(q[2])) - qx, int(np.ceil(q[3])) - qy)
        fb = [(box[0] - qx) * s + left, (box[1] - qy) * s + top, (box[2] - qx) * s + left, (box[3] - qy) * s + top]
        out.append(dict(content=[left, top, left + nw, top + nh],
                        box=[int(np.clip(round(v), 0, F.CLS_SIZE)) for v in fb]))
    return out


def rect_mask(rect, S, dev):
    m = torch.zeros(1, 1, S, S, device=dev)
    m[..., rect[1]:rect[3], rect[0]:rect[2]] = 1
    return m


SHIFTS = dict(shift_up=(-1, 0), shift_down=(1, 0), shift_left=(0, -1), shift_right=(0, 1))
CONTROL_ROWS = ("original", "bars_gray", "bars_edge_blur", "shift_down", "no_background", "no_fish")


@torch.no_grad()
def add_controls(c, rec, kind, b, f, x, tg, pos):
    """Does the activation depend on the letterbox, on WHERE things are, on the background, or on the boxed fish?
    Each condition changes the input in one controlled way and reads the same feature again:
        bars_gray / black / white   the letterbox bars in another color (images that have bars)
        bars_edge_blur              a band of +-7 px along the content / bar boundary is blurred
        shift_*                     the whole input moved by one patch (vacated strip = letterbox color); read at the
                                    SAME patch (`rel`) and at the patch that moved with the content (`rel_moved`)
        no_background(_blur)        everything outside the detector box replaced (letterbox color / blurred image)
        no_fish(_blur)              the detector box replaced
        no_random                   a rectangle of the box's size at a random place inside the content, replaced
    rel = (activation - all-fill activation) / (original - all-fill activation) at the target patch."""
    from torchvision.transforms.functional import gaussian_blur
    a, net, S, P, G, dev = c.a, c.net, c.net.size, c.net.patch, c.net.grid, c.net.dev
    geo, rng, rows, shots = geometry(c, pos), np.random.default_rng(a.seed + 13 * (b + 1) + f), [], {}
    for k, g in enumerate(geo):
        x1, p = x[k:k + 1], int(tg["pt"][k])
        r0, c0 = divmod(p, G)
        C, B = rect_mask(g["content"], S, dev), rect_mask(g["box"], S, dev)
        bars, blur, soft = 1 - C, baseline_of(x1, "blur", a.mask_blur_sigma, net.fill), gaussian_blur(x1, 25, 4.0)
        edge = nnf.max_pool2d(C, 15, 1, 7) - (1 - nnf.max_pool2d(bars, 15, 1, 7))  # dilated - eroded content
        has_bars = float(bars.mean()) > 0.01
        cond = dict(original=x1, all_fill=net.fill.expand_as(x1))
        for nm, v in (("bars_gray", 0.5), ("bars_black", 0.0), ("bars_white", 1.0)):
            cond[nm] = x1 * C + v * bars
        cond["bars_edge_blur"] = x1 * (1 - edge) + soft * edge
        for nm, (dy, dx) in SHIFTS.items():
            sh = torch.roll(x1, (dy * P, dx * P), (2, 3)).clone()
            if dy:  # the strip that wrapped round is not content: letterbox color
                (sh[:, :, :P] if dy > 0 else sh[:, :, -P:]).copy_(net.fill.expand(1, 3, P, S))
            if dx:
                (sh[:, :, :, :P] if dx > 0 else sh[:, :, :, -P:]).copy_(net.fill.expand(1, 3, S, P))
            cond[nm] = sh
        cond.update(no_background=x1 * B + net.fill * (1 - B), no_background_blur=x1 * B + blur * (1 - B),
                    no_fish=x1 * (1 - B) + net.fill * B, no_fish_blur=x1 * (1 - B) + blur * B)
        bw, bh = g["box"][2] - g["box"][0], g["box"][3] - g["box"][1]
        cx0, cy0, cx1, cy1 = g["content"]
        for j in range(a.control_random):
            rx = int(rng.integers(cx0, max(cx0, cx1 - bw) + 1))
            ry = int(rng.integers(cy0, max(cy0, cy1 - bh) + 1))
            R = rect_mask([rx, ry, min(rx + bw, S), min(ry + bh, S)], S, dev)
            cond[f"no_random_{j}"] = x1 * (1 - R) + net.fill * R
        fm = net.feat(torch.cat(list(cond.values())), kind, b)[:, net.pre:, f].cpu().numpy()  # [conditions, N]
        vals = dict(zip(cond, fm))
        a0, ab = float(vals["original"][p]), float(vals["all_fill"][p])
        mg = a0 - ab if a0 - ab > a.min_margin * max(rec["dataset_std"], 1e-12) else None
        rel = lambda t: float((t - ab) / mg) if mg else None
        centre = (c0 * P + P / 2, r0 * P + P / 2)
        inside = lambda q: bool(q[0] <= centre[0] < q[2] and q[1] <= centre[1] < q[3])
        info = dict(rank=k + 1, row=rec["top"][k]["row"], species=rec["top"][k]["species"], patch_r=r0, patch_c=c0,
                    original_activation=a0, all_fill_activation=ab, has_margin=mg is not None,
                    patch_in_content=inside(g["content"]), patch_in_box=inside(g["box"]),
                    bars_share=float(bars.mean()), box_share=float(B.mean()))
        mine = {}
        for nm in cond:
            if nm.startswith("no_random_") or nm == "all_fill" or (nm.startswith("bars_") and not has_bars):
                continue
            mine[nm] = dict(info, condition=nm, activation=float(vals[nm][p]), rel=rel(vals[nm][p]),
                            max=float(vals[nm].max()), max_r=int(vals[nm].argmax() // G),
                            max_c=int(vals[nm].argmax() % G))
            if nm in SHIFTS:
                r1, c1 = r0 + SHIFTS[nm][0], c0 + SHIFTS[nm][1]
                mine[nm]["rel_moved"] = rel(vals[nm][r1 * G + c1]) if 0 <= r1 < G and 0 <= c1 < G else None
        rnd = np.array([vals[f"no_random_{j}"][p] for j in range(a.control_random)])
        mine["no_random"] = dict(info, condition="no_random", activation=float(rnd.mean()),
                                 rel=rel(rnd.mean()), rel_std=float(rnd.std() / mg) if mg else None)
        rows += mine.values()
        for nm in CONTROL_ROWS:
            shots.setdefault(nm, []).append((u8img(cond[nm].cpu().numpy())[0], mine.get(nm)))
    per_image = list({q["rank"]: q for q in rows}.values())
    of = lambda *names: [q for q in rows if q["condition"] in names]
    summ = {nm: avg(of(nm), "rel") for nm in dict.fromkeys(q["condition"] for q in rows) if nm != "original"}
    summ.update(shift_same_patch=avg(of(*SHIFTS), "rel"), shift_moved_patch=avg(of(*SHIFTS), "rel_moved"),
                images=len(geo), images_with_bars=sum(q["bars_share"] > 0.01 for q in per_image),
                images_with_margin=sum(q["has_margin"] for q in per_image),
                all_fill_activation=avg(per_image, "all_fill_activation"),
                activation={nm: avg(of(nm), "activation") for nm in dict.fromkeys(q["condition"] for q in rows)},
                patch_in_box=sum(q["patch_in_box"] for q in per_image),
                patch_in_content=sum(q["patch_in_content"] for q in per_image))
    name, d = f"{rec['id']}_{c.sel}_controls", c.out / "comparison"
    d.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).round(5).to_csv(d / f"{name}.csv", index=False, encoding="utf-8-sig")

    def cap(q, nm):
        if q is None:
            return ["no bars"]
        return [f"act {q['activation']:.3g}", f"rel {pct(q['rel'])}" + (
            f" | moved {pct(q.get('rel_moved'))}" if nm in SHIFTS else "")]
    sheet(f"Block {b + 1:02d} {kind} {f} | controlled inputs | rel = share of (original - all-fill activation) left at "
          f"the target patch", [(nm.replace("_", "\n", 1), [t for t, _ in shots[nm]], [cap(q, nm) for _, q in shots[nm]])
                                for nm in CONTROL_ROWS], TILE).save(d / f"{name}.jpg", quality=86)
    rec["controls"] = dict(config=c.conf["controls"], patches=tg["pt"].tolist(), summary=summ,
                           csv=f"comparison/{name}.csv", sheet=f"comparison/{name}.jpg",
                           region="the fish region is the detector box (approximate: no segmentation, no anatomy)")


def add_agreement(c, rec, mp, arr):
    """How far the maps of the methods agree, per image: Spearman rank correlation over the N patches, every map
    reduced to the patch grid (pixel maps summed per patch). Agreement is not correctness - the maps answer
    different questions (where the feature is high / which pixels move it / which pixels suffice / which hurt)."""
    from scipy.stats import spearmanr
    P, K = c.net.patch, len(mp)
    maps = dict(activation=np.asarray(mp).reshape(K, -1))
    if "gradient" in arr:
        maps["raw_gradient"] = pool(np.abs(arr["gradient"]).sum(1), P)
    if "smoothgrad" in arr:
        maps["smoothgrad"] = pool(np.abs(arr["smoothgrad"]["mean"]).sum(1), P)
        maps["smoothgrad_magnitude"] = pool(arr["smoothgrad"]["mag"].sum(1), P)
    if "mask" in arr:
        maps["mask"] = pool(arr["mask"].astype(np.float32), P)
    if "occlusion" in arr:
        maps["occlusion"] = arr["occlusion"].reshape(K, -1)
    names, rows = list(maps), []
    if len(names) < 2:
        return
    for k in range(K):
        row = dict(rank=k + 1)
        for i, n1 in enumerate(names):
            for n2 in names[i + 1:]:
                u, v = maps[n1][k], maps[n2][k]
                row[f"{n1}~{n2}"] = float(spearmanr(u, v).statistic) if np.ptp(u) > 0 and np.ptp(v) > 0 else None
        rows.append(row)
    d = c.out / "comparison"
    d.mkdir(parents=True, exist_ok=True)
    csv = d / f"{rec['id']}_{c.sel}_agreement.csv"
    pd.DataFrame(rows).round(4).to_csv(csv, index=False, encoding="utf-8-sig")
    rec["agreement"] = dict(what="Spearman rank correlation over the patches, mean over the top images",
                            mean={k: avg(rows, k) for k in rows[0] if k != "rank"},
                            csv=csv.relative_to(c.out).as_posix())


# ----------------------------------------------------------------------------------------------- activation max.

class Canvas:
    """The optimized input of activation maximization at one resolution: logits z [R, 3, r, r], image = sigmoid(z)
    resized to the model's input size (bilinear).
        pixel     the logits are the parameters
        fourier   the parameters are the coefficients of the 2-D real FFT of z, each divided by
                  scale(w) = 1 / max(|w|, 1 / r)^decay (|w| in cycles per pixel; the scale normalized to RMS 1).
                  The same images can be reached; one optimizer step moves a low frequency further than a high one.
                  (irfft2 ignores the redundant half of the Hermitian-symmetric coefficients; they are just unused.)
    Both start from the same logits z0, so a pixel run and a Fourier run of one seed start from the same image."""

    def __init__(self, z0, param, decay):
        self.param, self.r = param, z0.shape[-1]
        if param == "fourier":
            fy = torch.fft.fftfreq(self.r, device=z0.device)[:, None]
            fx = torch.fft.rfftfreq(self.r, device=z0.device)[None]
            sc = (fy ** 2 + fx ** 2).sqrt().clamp_min(1 / self.r) ** -decay
            self.scale = (sc / sc.pow(2).mean().sqrt())[..., None]
        self.p = self.encode(z0).clone().requires_grad_(True)

    def encode(self, z):
        return z if self.param == "pixel" else torch.view_as_real(torch.fft.rfft2(z, norm="ortho")) / self.scale

    def logits(self):
        if self.param == "pixel":
            return self.p
        return torch.fft.irfft2(torch.view_as_complex(self.p * self.scale), s=(self.r, self.r), norm="ortho")

    def image(self, size):
        im = torch.sigmoid(self.logits())
        return im if self.r == size else nnf.interpolate(im, size=(size, size), mode="bilinear", align_corners=False)

    def put(self, z):
        with torch.no_grad():
            self.p.copy_(self.encode(z))


def am_value(net, kind, b, f, img, patch, before=False):
    """What activation maximization is about, one number per image: feature f at the fixed patch (local target) or
    its mean over the spatial patches (global target); CLS / register tokens are in neither.
    before: the GELU input of an MLP neuron - an optimization objective, never a reported activation."""
    v = net.feat(img, kind, b, before)[:, net.pre:, f]
    return v.mean(1) if patch is None else v[torch.arange(len(img), device=img.device), patch]


def maximize(net, kind, b, f, a, sd, seed, init=None, patch=None):
    """Optimize the INPUT so that feature f grows; the model stays frozen (the optimizer holds the canvas only).
    Every step: random shift of the image (jitter), loss = -objective / sd + tv * total variation + l2 *
    mean((image - 0.5)^2); every `am_blur_every` steps the logits are Gaussian-blurred (am_blur 0 = never).
    objective = the activation; for an MLP neuron the GELU input unless --am-raw (see Net.feat).
    --am-scales r1 r2 ...: the canvas starts at r1 x r1 and is upsampled stage by stage (the image the model sees
    is always resized to its input size, so the target patch keeps its place). `init` [R, 3, S, S], or None =
    noise (am_noise) / near-gray (am_init gray: logits of std 0.01). Target: one patch [R] (local), or patch None =
    the mean over the spatial patches (global).
    Returns final images [R, 3, S, S], curve [steps + 1, R] of the ACTIVATION (after GELU) on the un-shifted
    image, snapshots {step: images}."""
    from torchvision.transforms.functional import gaussian_blur
    dev, R, S, scales = net.dev, a.am_runs, net.size, [int(v) for v in a.am_scales]
    gen = torch.Generator().manual_seed(seed)
    if init is None:
        z = (torch.randn(R, 3, scales[0], scales[0], generator=gen) * (0.01 if a.am_init == "gray" else a.am_noise)).to(dev)
    else:
        z = torch.logit(init.to(dev).clamp(0.02, 0.98))
        if scales[0] != S:
            z = nnf.interpolate(z, size=(scales[0],) * 2, mode="bilinear", align_corners=False, antialias=True)
    bounds = np.linspace(0, a.am_steps, len(scales) + 1).round().astype(int)
    cv = Canvas(z, a.am_param, a.am_decay)
    opt, stage = torch.optim.Adam([cv.p], lr=a.am_lr), 0
    curve, snaps = [], {}
    snap_at = set(np.linspace(0, a.am_steps, 6).round().astype(int).tolist())
    for step in range(a.am_steps + 1):
        if stage + 1 < len(scales) and step == bounds[stage + 1]:  # the next resolution starts from this image
            stage += 1
            z = nnf.interpolate(cv.logits().detach(), size=(scales[stage],) * 2, mode="bilinear", align_corners=False)
            cv = Canvas(z, a.am_param, a.am_decay)
            opt = torch.optim.Adam([cv.p], lr=a.am_lr)
        with torch.no_grad():
            img = cv.image(S)
            curve.append(am_value(net, kind, b, f, img, patch).cpu())
            if step in snap_at:
                snaps[step] = img.cpu()
        if step == a.am_steps:
            break
        dy, dx = torch.randint(-a.am_jitter, a.am_jitter + 1, (2,), generator=gen).tolist()
        img = cv.image(S)
        act = am_value(net, kind, b, f, torch.roll(img, (dy, dx), (2, 3)), patch, before=not a.am_raw)
        tv = (img[..., 1:, :] - img[..., :-1, :]).abs().mean((1, 2, 3)) + \
             (img[..., :, 1:] - img[..., :, :-1]).abs().mean((1, 2, 3))
        loss = (-act / sd + a.am_tv * tv + a.am_l2 * ((img - 0.5) ** 2).mean((1, 2, 3))).sum()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if a.am_blur > 0 and (step + 1) % a.am_blur_every == 0 and step + 1 < a.am_steps:
            cv.put(gaussian_blur(cv.logits().detach(), 5, a.am_blur))
    return cv.image(S).detach().cpu(), torch.stack(curve).numpy(), snaps


def save_am(out, rec, final, curve, snaps, natural):
    """final.png (lossless strip of the runs), steps.jpg (rows = runs, columns = snapshots, the first = the start
    image), curve.png, .npz (float images, curve). natural: the same measurement on the real images of the set."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    d = out / "activation_maximization"
    d.mkdir(parents=True, exist_ok=True)

    def u8(t):
        return (t.permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)

    def small(t):
        return np.asarray(Image.fromarray(u8(t)).resize((112, 112), Image.BICUBIC))

    name = rec["name"]
    Image.fromarray(np.concatenate([u8(t) for t in final], 1)).save(d / f"{name}_final.png")
    steps = sorted(snaps)
    grid = np.concatenate([np.concatenate([small(snaps[s][r]) for s in steps], 1) for r in range(len(final))], 0)
    Image.fromarray(grid).save(d / f"{name}_steps.jpg", quality=90)
    fig, ax = plt.subplots(figsize=(5.6, 3.2), dpi=110)
    for r in range(curve.shape[1]):
        ax.plot(curve[:, r], lw=1.4, label=f"run {r + 1}")
    ax.axhspan(natural["mean"] - natural["sd"], natural["mean"] + natural["sd"], color="0.88", lw=0,
               label="real images: mean +- sd")
    ax.axhline(natural["max"], color="0.35", ls="--", lw=1, label="real images: max")
    ax.set_xlabel("iteration")
    ax.set_ylabel(f"activation ({'one patch' if rec['target'] == 'patch' else 'mean over patches'})")
    ax.set_title(f"block {rec['block']} {rec['kind']} {rec['index']} | {rec['param']}"
                 f"{' ' + '-'.join(map(str, rec['scales'])) if len(rec['scales']) > 1 else ''} | on the un-shifted "
                 f"image\nreal images measured the same way: {natural['label']}", fontsize=8)
    ax.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(d / f"{name}_curve.png")
    plt.close(fig)
    np.savez_compressed(d / f"{name}.npz", final=final.numpy(), curve=curve, snapshot_steps=np.array(steps),
                        initial=snaps[0].numpy())
    rec.update(final=f"activation_maximization/{name}_final.png", curve=f"activation_maximization/{name}_curve.png",
               steps_image=f"activation_maximization/{name}_steps.jpg", snapshot_steps=steps,
               raw=f"activation_maximization/{name}.npz")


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


def heat(tile, m, scale, color=None):
    """Dimmed gray tile with a map [G, G] blended in: opacity = value / scale (one scale for the whole panel).
    color None = both signs: positive values warm, negative values cool.
    Nearest-neighbour upsampling: a cell of the picture is exactly one patch token."""
    size = tile.shape[0]
    big = lambda v: np.asarray(Image.fromarray(v.astype(np.float32)).resize((size, size), Image.NEAREST))[..., None]
    a = big(np.clip((np.abs(m) if color is None else m) / scale, 0, 1))
    col = np.where(big(m) > 0, np.float32(WARM), np.float32(COOL)) if color is None else np.asarray(color, np.float32)
    gray = tile.mean(-1, keepdims=True) * 0.5 + 24
    return (gray * (1 - a) + col * a).astype(np.uint8)


def mark(tile, r, c, grid):
    """A patch on a tile: token (r, c) covers pixels [r P, (r + 1) P) x [c P, (c + 1) P) of the input."""
    im = Image.fromarray(tile)
    k = tile.shape[0] / grid
    d = ImageDraw.Draw(im)
    d.rectangle([c * k - 2, r * k - 2, (c + 1) * k + 1, (r + 1) * k + 1], outline=(0, 0, 0))
    d.rectangle([c * k - 1, r * k - 1, (c + 1) * k, (r + 1) * k], outline=(255, 255, 255))
    return np.asarray(im)


def sheet(title, rows, size=TILE, min_width=0):
    """One picture: a title line, then rows of square tiles with a label at the left. A column is one top image in
    every row. rows: (label, tiles, captions) - tiles: uint8 [h, w, 3] each (resized to `size`), or None for a row
    of text only; captions: None, or per tile a list of lines (a string, or (string, color)) drawn under the row."""
    f, small = font(13), font(11)
    n = max(len(r[1] if r[1] is not None else r[2]) for r in rows)
    depth = [max((len(cp) for cp in r[2]), default=0) if r[2] else 0 for r in rows]
    W = max(LABEL_W + n * (size + GAP), int(f.getlength(title)) + 12, min_width)
    H = 24 + sum((size + GAP if r[1] is not None else 0) + (13 * k + 4 if k else 0) for r, k in zip(rows, depth))
    im = Image.new("RGB", (W, H), (255, 255, 255))
    d = ImageDraw.Draw(im)
    d.text((4, 3), title, font=f, fill=(0, 0, 0))
    y = 24
    for (label, tiles, caps), k in zip(rows, depth):
        parts = label.split("\n")
        ly = y + size // 2 - 8 * len(parts) if tiles is not None else y - 3
        for j, part in enumerate(parts):
            d.text((4, ly + 15 * j), part, font=f if j == 0 else small, fill=(0, 0, 0) if j == 0 else (90, 90, 90))
        if tiles is not None:
            for i, t in enumerate(tiles):
                if t.shape[0] != size:
                    t = np.asarray(Image.fromarray(t).resize((size, size), Image.LANCZOS))
                im.paste(Image.fromarray(t), (LABEL_W + i * (size + GAP), y))
            y += size + GAP
        if k:
            for i, cp in enumerate(caps):
                for j, line in enumerate(cp):
                    text, color = line if isinstance(line, tuple) else (line, (0, 0, 0) if j == 0 else (90, 90, 90))
                    d.text((LABEL_W + i * (size + GAP), y - 3 + 13 * j), clip_text(text, size, small), font=small,
                           fill=color)
            y += 13 * k + 4
    return im


def panel(rec, tiles, maps, grid, arr=None, xs=None, views=("signed",), shared=False, am=None):
    """The picture of one feature: rows = views, columns = its top images in rank order (the same image in every
    row). tiles: the inputs at the size the panel is drawn in. arr: the arrays of the pixel-space analyses that
    exist for exactly these images - gradient [K, 3, S, S], smoothgrad dict(mean, mag), mask [K, S, S] with base
    [K, 3, S, S], occlusion [K, G, G] - and xs the inputs at full resolution (numpy), which they are drawn from.
    am: (tiles, captions) of one activation-maximization result; its columns are runs, not the top images."""
    top, K, arr, size = rec["top"], len(rec["top"]), arr or {}, tiles[0].shape[0]
    maps = np.asarray(maps).reshape(K, grid, grid)  # token = row * grid + col
    tg = rec.get("target")
    rows = [("image", [mark(t, *p, grid) for t, p in zip(tiles, tg["patch_rc"] if tg else [p["patch"] for p in top])],
             [[p["korean"] or p["species"], f"max {p['max']:.3g} r{p['patch'][0]} c{p['patch'][1]}"] for p in top]),
            ("act +", [heat(t, m, rec["scale"], WARM) for t, m in zip(tiles, maps)], None)]
    if rec["kind"] == "token":  # after GELU an MLP neuron is never below -0.17: no negative row
        rows.append(("act -", [heat(t, -m, rec["scale"], COOL) for t, m in zip(tiles, maps)], None))
    scale = None
    if "gradient" in arr:
        cells, scale = grad_row(arr["gradient"], xs, "signed", shared=shared)
        rows.append(("raw grad\nsigned", cells, [[f"3x3 share {pct(i['in_3x3'])}"] for i in rec["gradient"]["images"]]))
    if "smoothgrad" in arr:
        sg, info = arr["smoothgrad"], rec["smoothgrad"]
        for n, v in enumerate(views):
            cells, _ = grad_row(sg["mean"], xs, v, sg["mag"], shared, scale if v == "signed" else None)
            rows.append((f"SmoothGrad\n{GRAD_LABEL[v]}", cells, None if n else [
                [f"3x3 share {pct(i['in_3x3'])}", f"cos(raw) {i['cos_raw']:.2f}"] for i in info["images"]]))
    if "guided" in arr:
        gp, cells = rec["guided"], guided_tiles(arr["guided"])
        wins = [i["window"] for i in gp["images"]]
        rows += [("guided\nprojection", cells, [["1% deleted:", f"loses {pct(i['drop_rel']['guided'][0])}"]
                                                if i["drop_rel"] else ["no margin"] for i in gp["images"]]),
                 ("image,\nwindow of\nthe pattern", [cut(t, w, size) for t, w in zip(u8img(xs), wins)], None),
                 ("projection,\nsame window", [cut(t, w, size) for t, w in zip(cells, wins)],
                  [[f"{w[2]} x {w[2]} px"] for w in wins])]
    if "mask" in arr:
        mk, v = rec["mask"], mask_views(xs, arr["mask"], arr["base"])
        cap = lambda fn: [fn(r) if r["status"] != "no_margin" else ["no margin"] for r in mk["images"]]
        res = mk["optimized_resolution"]
        if all(r["status"] == "no_margin" for r in mk["images"]):  # nothing to keep: no mask was fitted
            rows.append((f"mask\n{mk['baseline']} baseline", None,
                         [["no margin:", f"act {r['activation']:.3g}", f"fill {r['baseline_activation']:.3g}"]
                          for r in mk["images"]]))
        else:
            rows += [(f"mask\n{res} x {res}\n{mk['baseline']} baseline", v["mask"],
                      cap(lambda r: [f"area {pct(r['area'])}", r["status"]])),
                     ("pattern\n(gray bg:\ndisplay only)", v["pattern"], cap(lambda r: [
                         f"keeps {pct(r['retention_rel'])}", f"random {pct(r['random_shift']['keep_rel'][0])}"])),
                     ("removed\n(model input)", v["removed"], cap(lambda r: [
                         f"loses {pct(r['drop_rel'])}", f"random {pct(r['random_shift']['drop_rel'][0])}"]))]
    if "occlusion" in arr:
        oc = arr["occlusion"]
        sc = max(float(np.abs(oc).max()), 1e-12)
        rows.append(("occlusion\ndrop of the\nactivation", [heat(t, m, sc) for t, m in zip(tiles, oc)],
                     [[(f"max {pct(i['max_drop_rel'])}" if i["max_drop_rel"] is not None else
                        f"max {i['max_drop']:.2g} (abs)") + f" r{i['max_at'][0]} c{i['max_at'][1]}"]
                      for i in rec["occlusion"]["images"]]))
    if am:
        rows.append(("act. max.\n(synthetic,\ncolumns = runs)", am[0], am[1]))
    abl = rec.get("ablation", {}).get("images")
    if abl:
        rows.append(("ablation\nd log-odds\n(random)", None, [
            [(f"{s} {r[s]:+.2f} ({r[s + '_rand']:+.2f})", (170, 30, 0) if r["changed"] and s == "all" else (0, 0, 0))
             for s in SCOPES] for r in abl]))
    title = [f"Block {rec['block']:02d}", f"MLP neuron {rec['index']}" if rec["kind"] == "mlp" else
             f"token feature {rec['index']} | {'after final LayerNorm' if rec['norm'] == 'final' else 'pre-norm'}",
             f"top-{K} {'one per group' if rec['select'] == 'diverse' else 'by activation'}",
             f"color scale 0..{rec['scale']:.3g}", f"set mean {rec['dataset_mean']:.3g} sd {rec['dataset_std']:.3g}"]
    if tg:
        title.append(f"pixel-space target: {tg['what']}" + (", one scale per row" if shared else ""))
    return sheet(" | ".join(title), rows, size, 940)


# ----------------------------------------------------------------------------------------------- report

PAGE = """<!doctype html><html lang="ko"><meta charset="utf-8">
<meta name="viewport" content="width=device-width"><title>DINOv2 내부 feature 반응 패턴</title>
<style>body{font:15px/1.5 system-ui;margin:24px auto;max-width:1340px;padding:0 16px}
article{margin:26px 0;border-top:1px solid #ccc}h2{font-size:18px;margin:10px 0 0}h2 small{font-weight:400;color:#555}
p{margin:2px 0 8px;color:#444}img{max-width:100%;height:auto}#bar{position:sticky;top:0;background:#fff;padding:8px 0;
border-bottom:1px solid #ddd;display:flex;flex-wrap:wrap;gap:8px;align-items:center;z-index:2}
select,input,button{font:inherit;padding:4px 8px}input[type=text]{width:170px}table{border-collapse:collapse;font-size:13px;
margin:4px 0}td,th{border:1px solid #ddd;padding:2px 7px;text-align:right}td.l,th.l{text-align:left}.am{display:flex;
flex-wrap:wrap;gap:10px;align-items:flex-start;margin:6px 0}.am figure{margin:0}.am figcaption{font-size:12px;color:#555;
max-width:680px}details{margin:6px 0}.note li{margin:2px 0}a{color:#0b57d0}.warn{color:#a33}.m{font-size:13px;color:#333;
margin:3px 0}.m b{color:#000}.scroll{overflow-x:auto}</style>
<h1>DINOv2 내부 feature 반응 패턴</h1>
<p>고정된 DINOv2 ViT-S/14 백본 안의 <b>feature 하나</b>가 어떤 이미지 패턴에 반응하는지 보여 줍니다. 카드 하나가 Transformer Block 하나의
feature 하나이고, 이미지는 <b>어종과 무관하게 그 feature의 activation이 높은 순서</b>로 골랐습니다
(어종 점수로 고르는 <a href="../class_patterns/index.html">어종별 반응 패턴</a>과 다릅니다).
모든 그림과 수치는 모델의 실제 forward / backward 계산에서 나온 것이며, 윤곽선 필터 같은 이미지 효과는 쓰지 않았습니다.</p>
<details class="note"><summary>읽는 법과 한계</summary><ul>
<li><b>token feature</b> = Block 출력(residual stream)의 한 좌표(0~@@DIM1@@), <b>MLP neuron</b> = Block 안 MLP의 GELU 뒤·두 번째 Linear 앞
hidden 유닛(0~@@HID1@@). Block 번호는 1부터, feature·neuron 번호와 패치 (행, 열)은 0부터 셉니다.</li>
<li><b>image</b>: 분류기 입력(224×224), 흰 네모 = 분석 대상 패치(기본: activation이 최대인 패치). <b>act +</b> / <b>act −</b>: 패치
격자(@@GRID@@×@@GRID@@) 위의 양·음 activation. 카드 안의 모든 이미지가 같은 색 척도를 씁니다. CLS 토큰은 지도에 없습니다.</li>
<li><b>순수 순위</b>는 activation이 높은 이미지 그대로, <b>그룹 분산</b>은 촬영 그룹(영상·수족관)마다 가장 높은 1장만 씁니다.</li>
<li>아래 네 가지는 모두 <b>같은 activation 하나</b>(그 feature의 대상 패치 값)를 설명합니다.
 <ul><li><b>raw grad</b>: 그 activation을 입력 픽셀로 미분한 값(회색 = 0, 밝으면 +, 어두우면 −). <b>SmoothGrad</b>: 노이즈를 더한 복사본들의
 gradient를 부호째 평균한 것. 'mean of |.|'는 크기를 먼저 구해 평균한 것으로 서로 다른 양입니다. 둘 다 국소 민감도이지 복원이 아닙니다.
 SmoothGrad가 깨끗해 보인다고 더 충실한 것은 아니므로, 각 지도가 가리킨 상위 10% 셀을 지웠을 때 activation이 얼마나 떨어지는지를 함께 적었습니다.</li>
 <li><b>guided projection</b>: 그 activation을 켠 이미지 부분을 선명하게 그린 것. <u>어느 패치인지</u>는 실제 gradient의 패치별 비율에서,
 <u>패치 안의 모양</u>은 양의 신호만 통과시키는 guided 역전파에서 가져오고, 이미지를 한 패치 안에서 조금씩 옮겨 평균 내 14px 격자를 없앴습니다.
 선의 모양은 상당 부분 <u>사진 자체의 윤곽선</u>입니다('윤곽선 유사도'가 1에 가까울수록 그렇습니다). 따라서 '이 feature가 이미지의 어디에 반응했는가'로
 읽어야 하며, feature가 기억하는 무늬의 원형으로 읽으면 안 됩니다. 'window'는 패턴의 70%가 들어가는 가장 작은 정사각형입니다.</li>
 <li><b>mask</b>: 그 activation을 목표 비율만큼 유지하는 가장 작은 영역을 최적화로 찾은 것(흰색 = 남김). 기본 방식(영역)은 면적 예산마다
 이진에 가까운 마스크를 하나씩 최적화해, 목표를 지킨 것 중 가장 작은 예산의 마스크를 씁니다. 마스크는 표시된 해상도의 격자에서 최적화하고
 가우시안으로 흐린 뒤 224로 확대한 것이므로 윤곽은 그 해상도·흐림 폭보다 정확하지 않습니다. 흐림이 없으면 최적화는 흩어진 점 무늬를 내놓고,
 면적 평균만 벌점으로 주는 방식(혼합)은 이미지 전체를 옅게 만든 해를 내놓습니다. <b>pattern</b>: 남긴 픽셀을 중립 회색 위에 그린 것으로
 <u>보기 위한 그림</u>입니다(모델에 넣은 이미지가 아님). <b>removed</b>: 그 영역만 기준 이미지로 바꾼, <u>실제로 모델에 넣은</u> 이미지입니다.
 'keeps'는 남긴 영역만으로 유지된 비율(충분성), 'loses'는 그 영역을 없앴을 때 잃은 비율(필요성)이고, 'random'은 같은 모양·면적의 마스크를
 무작위 위치에 놓았을 때의 값입니다. 비율은 모두 (activation − 기준 이미지 activation) / (원본 − 기준 이미지 activation)입니다.</li>
 <li><b>occlusion</b>: 3×3 패치 창을 옮겨 가며 입력을 가렸을 때 그 activation이 떨어지는 정도(붉은색 = 하락, 푸른색 = 상승).
 내부 값을 바꾸는 ablation과 달리 <u>입력</u>을 바꾸고 <u>내부 activation</u>을 봅니다.</li></ul></li>
<li><b>act. max.</b> 이미지는 주어진 조건에서 activation을 키우도록 합성한 입력입니다. 열은 상위 이미지가 아니라 독립 실행(run)입니다.
실제 이미지 범위를 넘는 값이 흔하며, 학습 이미지의 복원도 그 유닛의 유일한 의미도 아닙니다. MLP neuron은 GELU 입력을 올리고, 표시하는 값은
항상 GELU 뒤 activation입니다.</li>
<li><b>ablation</b>은 그 feature를 Block 안에서 0(또는 평균)으로 바꾸고 이후 Block을 모두 다시 계산했을 때 해당 어종 log-odds가
얼마나 떨어지는지입니다. 괄호 안은 같은 Block의 무작위 feature. 분포 밖 표현이 생길 수 있어 '개입에 대한 민감도'로 읽어야 합니다.</li>
<li>어느 방법도 Zeiler &amp; Fergus의 DeconvNet과 수학적으로 같지 않습니다. activation이 높다고 분류에 중요한 것도 아니고, 패치 위치의
activation이 그 패치 픽셀에서만 온 것도 아닙니다(self-attention). 방법들이 같은 곳을 가리켜도 '눈 neuron' 같은 이름을 붙일 근거가 되려면
대조 실험(모양·밝기·위치를 따로 바꾼 입력)이 필요합니다.</li>
<li>이미지는 모두 분류 헤드의 학습 crop입니다(백본은 이 데이터로 학습한 적이 없습니다). 보지 못한 이미지에서도 같다는 뜻은 아닙니다.</li></ul></details>
<div id="bar"><select id="kind"><option value="">token + MLP</option><option value="token">token feature</option>
<option value="mlp">MLP neuron</option></select>
<select id="blk"><option value="">모든 Block</option></select>
<select id="sel"><option value="">순위 방식 전체</option><option value="pure">순수 순위</option><option value="diverse">그룹 분산</option></select>
<input type="text" id="ix" placeholder="번호: 123, 10-40">
<input type="text" id="q" placeholder="어종(한글명·학명) 검색">
<select id="sort"><option value="id">Block·번호순</option><option value="mx">최대 activation 큰 순</option>
<option value="z">표준화 최대값(z) 큰 순</option><option value="mk">top-K 평균 activation 큰 순</option>
<option value="mret">mask: 유지율 큰 순</option><option value="marea">mask: 목표를 지키며 남긴 면적 작은 순</option>
<option value="mat">mask: 대상 패치를 많이 덮는 순</option><option value="mdrop">mask: 패턴 제거 시 하락 큰 순</option><option value="mdrx">mask: 제거 하락 − 무작위 영역 제거 하락 큰 순</option>
<option value="amg">Activation Max. 증가 큰 순</option>
<option value="ab">ablation 점수 하락 큰 순 (patch+CLS)</option><option value="abp">ablation 점수 하락 큰 순 (patch)</option>
<option value="abx">ablation: 무작위 대비 큰 순</option><option value="ns">어종 수 적은 순</option>
<option value="nsd">어종 수 많은 순</option></select>
<label><input type="checkbox" id="hg"> guided</label>
<label><input type="checkbox" id="hs"> SmoothGrad</label><label><input type="checkbox" id="hm"> mask</label>
<label><input type="checkbox" id="ho"> occlusion</label><label><input type="checkbox" id="ha"> act. max.</label>
<label><input type="checkbox" id="hb"> ablation</label>
<button id="prev">◀</button><span id="pg"></span><button id="next">▶</button></div>
<p id="count"></p><div id="list"></div>@@LAYERS@@@@JOINT@@
<script>const D=@@DATA@@,SP=@@SPECIES@@,PER=20;let page=0,view=[];
const $=i=>document.getElementById(i),esc=s=>String(s).replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
const fx=(v,n=2)=>v==null?'–':(+v).toFixed(n),sg=v=>v==null?'–':(v>=0?'+':'')+(+v).toFixed(2),pc=v=>v==null?'–':(100*v).toFixed(0)+'%';
const lk=(u,t)=>u?`<a href="${esc(u)}">${t}</a>`:'';
D.forEach(d=>{d.q=d.t.map(t=>SP[t[0]].join(' ')).join(' ').toLowerCase()});
[...new Set(D.map(d=>d.b))].sort((a,b)=>a-b).forEach(b=>$('blk').add(new Option('Block '+b,b)));
function idx(txt){const p=txt.split(/[ ,]+/).filter(Boolean).map(s=>s.split('-').map(Number));
 return p.length?i=>p.some(r=>r.length>1?i>=r[0]&&i<=r[1]:i===r[0]):null}
const A=(d,k)=>d.ab?d.ab[k]:null,M=d=>d.m.length?d.m[0]:null,KEY={mx:d=>d.mx,z:d=>d.z,mk:d=>d.mk,
 ab:d=>A(d,'all_zero')&&A(d,'all_zero').drop,abp:d=>A(d,'patch_zero')&&A(d,'patch_zero').drop,
 abx:d=>A(d,'all_zero')&&A(d,'all_zero').drop-A(d,'all_zero').rand_mean,ns:d=>-d.ns,nsd:d=>d.ns,
 amg:d=>d.am.length?Math.max(...d.am.map(m=>m.gain)):null,mret:d=>M(d)&&M(d).ret,
 marea:d=>M(d)&&M(d).ok&&M(d).area!=null?-M(d).area:null,mdrop:d=>M(d)&&M(d).drop,mat:d=>M(d)&&M(d).at,
 mdrx:d=>M(d)&&M(d).drop!=null&&M(d).rd!=null?M(d).drop-M(d).rd:null};
function apply(){const k=$('kind').value,b=$('blk').value,s=$('sel').value,q=$('q').value.trim().toLowerCase(),ix=idx($('ix').value);
 view=D.filter(d=>(!k||d.k===k)&&(!b||d.b==b)&&(!s||d.s===s)&&(!ix||ix(d.i))&&(!q||d.q.includes(q))&&(!$('hg').checked||d.gp)&&(!$('hs').checked||d.sg)
  &&(!$('hm').checked||d.m.length)&&(!$('ho').checked||d.oc)&&(!$('ha').checked||d.am.length)&&(!$('hb').checked||d.ab));
 const key=KEY[$('sort').value];if(key){view=view.filter(d=>key(d)!=null);view.sort((x,y)=>key(y)-key(x))}page=0;draw()}
function masks(d){let h=`<div class="scroll"><table><tr><th class="l">mask (방식 · 기준 이미지 · 최적화 해상도)</th><th>목표 달성</th><th>남긴 면적</th>
<th>유지율</th><th>무작위 유지<br>(이동 / 재배치)</th><th>제거 시 하락</th><th>무작위 제거<br>(이동 / 재배치)</th><th>대상 패치 덮음<br>(중심 거리)</th>
<th>검출 박스 안<br>(박스 면적)</th><th>실루엣</th><th>다른 이미지</th>
<th>다른 기준 이미지로 유지<br>(mean / blur / gray)</th><th class="l">자료</th></tr>`;
 d.m.forEach(m=>{h+=`<tr><td class="l">${m.mode==='region'?'영역':'혼합'} · ${esc(m.base)} · ${m.res}×${m.res}${m.ms?' (multi-scale)':''}${m.smooth?' · 흐림 σ '+m.smooth+'px':''} · 목표 ${pc(m.rho)} · ${m.steps} step</td>
<td>${m.ok}/${m.n}${m.nr?` <span class="warn">축소 없음 ${m.nr}</span>`:''}${m.nm?` <span class="warn">미달 ${m.nm}</span>`:''}${m.nmg?` (여유 없음 ${m.nmg})`:''}</td>
<td>${pc(m.area)}</td><td>${pc(m.ret)}</td><td>${pc(m.rk)} / ${pc(m.bk)}</td><td>${pc(m.drop)}</td><td>${pc(m.rd)} / ${pc(m.bd)}</td>
<td>${pc(m.at)}${m.dist==null?'':' ('+fx(m.dist,0)+'px)'}</td><td>${pc(m.inbox)}${m.boxs==null?'':' ('+pc(m.boxs)+')'}</td>
<td>${pc(m.sil)}</td><td>${pc(m.oth)}</td><td>${pc(m.xb.mean)} / ${pc(m.xb.blur)} / ${pc(m.xb.gray)}</td>
<td class="l">${lk(m.sheet,'전체 그림')} ${lk(m.pat,'패턴')} ${lk(m.steps_image,'과정')} ${lk(m.curve,'곡선')} ${lk(m.raw,'npz')} ${lk(m.json,'json')}</td></tr>`});
 return h+`</table></div><p class="m">유지율·하락 = (activation − 기준 이미지 activation) / (원본 − 기준 이미지 activation), 목표를 달성한 이미지 평균.
 실루엣 = 마스크 안을 평균색으로 채운 것(윤곽만 같음), 다른 이미지 = 같은 마스크로 다른 이미지를 본 것. 이 두 값이 유지율에 가까우면
 내용이 아니라 마스크 윤곽이나 위치가 activation을 만든 것입니다. 대상 패치 덮음 = 대상 패치 위 마스크 값의 평균, 검출 박스 안 = 마스크 질량 중
 검출 박스 안에 있는 비율(괄호 안 박스 면적과 같으면 우연 수준).</p>`}
function card(d){const unit=d.k==='mlp'?'MLP neuron':'token feature',nm=d.k==='mlp'?'GELU 뒤':d.n==='final'?'최종 LayerNorm 뒤':'pre-norm';
 let h=`<article><h2>Block ${String(d.b).padStart(2,'0')} · ${unit} ${d.i} <small>(${nm} · ${d.s==='diverse'?'그룹 분산':'순수 순위'} top-${d.t.length})</small></h2>`;
 h+=`<p>최대 activation ${fx(d.mx)} (z ${fx(d.z,1)}) · top-${d.t.length} 평균 ${fx(d.mk)} · 분석 집합 평균 ${fx(d.mu)} / 표준편차 ${fx(d.sd)} · 어종 ${d.ns}종 · 그룹 ${d.ng}개`;
 if(d.ds)h+=`<br>전체 이미지에서 이미지별 최대값: 중앙값 ${fx(d.ds.p50)} · 99% ${fx(d.ds.p99)} · 최대 ${fx(d.ds.max)} · 패치 위치만으로 설명되는 분산 ${pc(d.ds.r2)}`;
 h+=`</p>`;
 if(d.tg)h+=`<p class="m"><b>픽셀 공간 분석의 대상</b>: 각 이미지에서 이 feature의 ${d.tg==='patch of the maximum'?'최대 패치':esc(d.tg)} 값 하나</p>`;
 if(d.gp){const s=d.gp,e=s.del;h+=`<p class="m"><b>guided projection</b> (이동 ${s.n}×${s.n}) · 상위 1% 셀 삭제 시 activation 하락: guided ${pc(e.guided[0])} / raw gradient ${pc(e.raw_gradient[0])} /
 윤곽선 대조 ${pc(e.outlines[0])} / 무작위 ${pc(e.random[0])} · 윤곽선 유사도 ${fx(s.edge)} · 질량 절반이 모인 면적 ${fx(100*s.half,1)}% · ${lk(s.methods,'방법 비교 보기')} · ${lk(s.raw,'npz')}</p>
 <img loading="lazy" src="${esc(s.sheet)}">`}
 if(d.sg){const s=d.sg,e=s.del;h+=`<p class="m"><b>SmoothGrad</b> (복사본 ${s.n}개, 노이즈 σ ${s.sigma}) · 대상 패치 주변 3×3 안의 비율: raw ${pc(s.in3r)} → SmoothGrad ${pc(s.in3)} ·
 raw와의 cosine ${fx(s.cos)} · 부호 일관성 ${fx(s.coh)} · 상위 10% 셀 삭제 시 activation 하락: raw ${pc(e.raw_gradient)} / SmoothGrad ${pc(e.smoothgrad)} /
 크기 평균 ${pc(e.smoothgrad_magnitude)} / 무작위 ${pc(e.random)} · ${lk(s.sheet,'SmoothGrad 전체 보기')} · ${lk(s.shared,'공통 척도')} · ${lk(d.g,'raw gradient 전체 보기')}</p>`}
 else if(d.g)h+=`<p class="m"><b>raw gradient</b> · ${lk(d.g,'전체 보기')}</p>`;
 if(d.m.length)h+=masks(d);
 if(d.oc)h+=`<p class="m"><b>내부 feature occlusion</b> (${d.oc.win}×${d.oc.win} 패치 창, ${esc(d.oc.fill)}) · 가장 큰 하락 ${d.oc.mx==null?fx(d.oc.mxa)+' (절대값; 기준 대비 여유 없음)':pc(d.oc.mx)} · 대상 패치를 가렸을 때 ${d.oc.tg==null?fx(d.oc.tga):pc(d.oc.tg)} ·
 가장 큰 하락 위치와 대상 패치의 거리 ${fx(d.oc.dist,1)} 패치 · 하락의 ${pc(d.oc.in3)}가 대상 3×3 안</p>`;
 if(d.ct){const c=d.ct;h+=`<p class="m"><b>통제 실험</b> (대상 패치에서 남은 비율) · 레터박스 색 회색/검정/흰색 ${pc(c.bars_gray)}/${pc(c.bars_black)}/${pc(c.bars_white)} (레터박스 있는 이미지 ${c.images_with_bars}/${c.images}) ·
 경계 blur ${pc(c.bars_edge_blur)} · 1패치 이동: 같은 위치 ${pc(c.shift_same_patch)} / 내용을 따라간 위치 ${pc(c.shift_moved_patch)} ·
 배경 제거 ${pc(c.no_background)} (blur ${pc(c.no_background_blur)}) · 검출 박스 제거 ${pc(c.no_fish)} (blur ${pc(c.no_fish_blur)}) · 같은 크기 무작위 사각형 제거 ${pc(c.no_random)} ·
 대상 패치가 박스 안 ${c.patch_in_box}/${c.images} · 대상 패치가 이미지 내용 안 ${c.patch_in_content}/${c.images}${c.activation?` · 비율을 낼 여유가 있는 이미지 ${c.images_with_margin}/${c.images} ·
 평균 activation(절대값): 원본 ${fx(c.activation.original)} / 전체가 기준색인 이미지 ${fx(c.all_fill_activation)} / 레터박스 회색 ${fx(c.activation.bars_gray)} / 배경 제거 ${fx(c.activation.no_background)} / 박스 제거 ${fx(c.activation.no_fish)}`:''} · ${lk(d.cts,'그림')} · ${lk(d.ctc,'CSV')}</p>`}
 if(d.ag){h+=`<p class="m"><b>방법 간 일치</b> (패치 격자에서의 Spearman 상관, 이미지 평균): `+Object.entries(d.ag).map(([k,v])=>`${esc(k)} ${fx(v)}`).join(' · ')+` · ${lk(d.agc,'CSV')}</p>`}
 if(d.ab){const a=d.ab;h+=`<p class="m"><b>ablation</b> (0으로 교체, top 이미지 평균 log-odds 하락): patch ${sg(a.patch_zero.drop)} (무작위 ${sg(a.patch_zero.rand_mean)}) · CLS ${sg(a.cls_zero.drop)} (${sg(a.cls_zero.rand_mean)}) · patch+CLS ${sg(a.all_zero.drop)} (${sg(a.all_zero.rand_mean)}) · 평균으로 교체 patch+CLS ${sg(a.all_mean.drop)} (${sg(a.all_mean.rand_mean)}) · 예측 변경 ${a.all_zero.pred_changed}/${a.all_zero.images}`;
  if(d.abs)h+=`<br>무작위 이미지 ${d.abs.all_zero.images}장: patch+CLS ${sg(d.abs.all_zero.drop)} (무작위 ${sg(d.abs.all_zero.rand_mean)}) · 평균으로 교체 ${sg(d.abs.all_mean.drop)} (${sg(d.abs.all_mean.rand_mean)})`;h+=`</p>`}
 h+=`<img loading="lazy" width="${d.w}" height="${d.h}" src="${esc(d.p)}">`;
 if(d.full)h+=`<p class="m">${lk(d.full,'이 패널을 원본 해상도(224px)로 보기')}</p>`;
 d.am.forEach(m=>{h+=`<div class="am"><figure><img loading="lazy" src="${esc(m.final)}"><figcaption>Activation Maximization — 대상: ${m.target==='mean'?'전체 패치 평균(global)':'패치 r'+m.patch[0]+' c'+m.patch[1]+' (local)'} · 시작: ${({noise:'무작위 노이즈',gray:'회색',image:'상위 이미지'})[m.init]} ·
 ${m.param==='fourier'?'Fourier 매개변수 (decay '+m.decay+')':'픽셀 매개변수'}${m.scales.length>1?' · 해상도 '+m.scales.join('→'):''} · ${m.steps} step · TV ${m.tv} · L2 ${m.l2} · blur ${m.blur} · jitter ${m.jitter}${m.rawobj?' · GELU 출력을 직접 최적화':''}<br>
 activation(${m.kind==='mlp'?'GELU 뒤':'feature 값'}) ${fx(m.a0)} → ${fx(m.a1)} (과정 중 최고 ${fx(m.best)}) · 같은 방식으로 잰 실제 이미지: 최대 ${fx(m.nat)}, 평균 ${fx(m.natm)}${m.re==null?'':' · 저장된 PNG를 다시 넣은 값 '+fx(m.re)}</figcaption></figure>
 <figure><img loading="lazy" src="${esc(m.curve)}"><figcaption>${lk(m.steps_image,'시작·중간 과정 이미지')} · ${lk(m.raw,'npz')} · ${lk(m.json,'json')}</figcaption></figure></div>`});
 h+=`<details><summary>이미지별 수치</summary><div class="scroll"><table><tr><th>#</th><th class="l">한글명</th><th class="l">학명</th><th class="l">그룹</th><th>최대</th><th>평균</th><th>CLS</th><th>최대 패치</th>
 ${d.sgi?'<th>3×3 비율 raw</th><th>SmoothGrad</th><th>cos</th><th>부호 일관성</th>':''}${d.mi?'<th>mask</th><th>면적</th><th>유지</th><th>무작위 유지</th><th>제거 하락</th><th>무작위 제거</th>':''}
 ${d.oci?'<th>occlusion 최대 하락</th><th>위치</th>':''}${d.ab?'<th>Δ patch</th><th>Δ CLS</th><th>Δ patch+CLS</th><th>무작위</th><th>예측</th>':''}</tr>`;
 d.t.forEach((t,i)=>{h+=`<tr><td>${i+1}</td><td class="l">${esc(SP[t[0]][1])}</td><td class="l"><i>${esc(SP[t[0]][0])}</i></td><td class="l">${esc(t[1])}</td><td>${fx(t[2])}</td><td>${fx(t[3])}</td><td>${fx(t[4])}</td><td>${t[5]},${t[6]}</td>
 ${d.sgi?`<td>${pc(d.sgi[i][0])}</td><td>${pc(d.sgi[i][1])}</td><td>${fx(d.sgi[i][2])}</td><td>${fx(d.sgi[i][3])}</td>`:''}
 ${d.mi?`<td class="l">${esc(d.mi[i][0])}</td><td>${pc(d.mi[i][1])}</td><td>${pc(d.mi[i][2])}</td><td>${pc(d.mi[i][3])}</td><td>${pc(d.mi[i][4])}</td><td>${pc(d.mi[i][5])}</td>`:''}
 ${d.oci?`<td>${d.oci[i][0]==null?fx(d.oci[i][3])+' (절대값)':pc(d.oci[i][0])}</td><td>${d.oci[i][1]},${d.oci[i][2]}</td>`:''}
 ${d.ab?`<td>${sg(d.abi[i][0])}</td><td>${sg(d.abi[i][1])}</td><td>${sg(d.abi[i][2])}</td><td>${sg(d.abi[i][3])}</td><td>${d.abi[i][4]?'<span class="warn">바뀜</span>':'유지'}</td>`:''}</tr>`});
 h+=`</table></div><p class="m">${lk(d.raw,'activation 지도(.npz)')} ${lk(d.gz,'· raw gradient(.npz)')} ${d.sg?lk(d.sg.raw,'· SmoothGrad(.npz)'):''} ${d.oc?lk(d.oc.raw,'· occlusion(.npz)'):''} ${lk(d.abc,'· ablation CSV')} ${lk(d.js,'· 전체 기록(json)')}</p></details></article>`;return h}
function draw(){const n=Math.max(1,Math.ceil(view.length/PER));page=Math.min(Math.max(page,0),n-1);
 $('count').textContent=`${view.length}개 패널 (전체 ${D.length}개)`;$('pg').textContent=`${page+1} / ${n}`;
 $('list').innerHTML=view.slice(page*PER,page*PER+PER).map(card).join('')}
['kind','blk','sel','sort','hg','hs','hm','ho','ha','hb'].forEach(i=>$(i).onchange=apply);['ix','q'].forEach(i=>$(i).oninput=apply);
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


def am_row(m):
    """One activation-maximization result for the page / am_summary.csv (results of the first version included)."""
    mean, nat, old = (lambda v: float(np.mean(v))), m.get("natural"), m.get("natural_reference", {})
    return dict(
        name=m.get("name", f"{m['id']}_{m['target']}_{m['init']}"), kind=m["kind"], final=m["final"], curve=m["curve"],
        steps_image=m["steps_image"], raw=m.get("raw"), json=f"activation_maximization/{m['name']}.json" if "name" in m else None,
        target=m["target"], init=m["init"], param=m.get("param", "pixel"), scales=m.get("scales", [224]),
        decay=m.get("decay"), patch=m["patch_rc"], steps=m["steps"], tv=m["tv"], l2=m["l2"], blur=m["blur"],
        jitter=m["jitter"], rawobj=bool(m.get("config", {}).get("raw")), a0=mean(m["initial"]),
        a1=mean(m["final_activation"]), best=mean(m["best"]), gain=mean(m["final_activation"]) - mean(m["initial"]),
        nat=nat["max"] if nat else old.get("value"), natm=nat["mean"] if nat else None,
        re=mean(m["reloaded_activation"]) if "reloaded_activation" in m else None)


def mask_row(m):
    s = m["summary"]
    return dict(v=m["variant"], mode=m.get("mode", "blend"), smooth=m.get("smooth_sigma_px"), at=s.get("at_target"),
                dist=s.get("centroid_to_target_px"), inbox=s.get("in_box"), boxs=s.get("box_share"),
                base=m["baseline"], res=m["optimized_resolution"], ms=len(m["stages"]) > 1,
                steps=m["config"]["steps"], rho=m["config"]["retention"], n=s["images"], ok=s["ok"],
                nr=s["no_reduction"], nm=s["not_met"], nmg=s["no_margin"], area=s["area"], ret=s["retention_rel"],
                drop=s["drop_rel"], rk=s["random_shift_keep_rel"], rd=s["random_shift_drop_rel"],
                bk=s["random_blob_keep_rel"], bd=s["random_blob_drop_rel"], sil=s["silhouette_rel"],
                oth=s["other_content_rel"], xb={n: s[f"{n}_keep_rel"] for n in BASELINES}, sheet=m["sheet"],
                steps_image=m.get("steps_image"), curve=m.get("curve"), pat=m["patterns"], raw=m["raw"],
                json=f"feature_mask/{m['variant']}.json")


def layer_sheets(out, recs):
    """comparison/layers_<kind>_<index>_<select>.jpg: the same feature INDEX in several blocks, one pair of rows per
    block (its own top images with the target patch, and what the feature mask keeps of them). The index is all
    these features share: coordinate i of the residual stream is one direction through all blocks, MLP neuron i of
    one block has nothing to do with neuron i of another. Returns [(kind, index, select, blocks, file)]."""
    groups, made = {}, []
    for r in recs:
        m = r.get("mask")
        if m and (out / m["raw"]).exists():
            groups.setdefault((r["kind"], r["norm"], r["index"], r["select"]), []).append(r)
    for (kind, norm, index, sel), rs in sorted(groups.items()):
        rows, blocks = [], []
        for r in sorted(rs, key=lambda r: r["block"]):
            z, m = np.load(out / r["mask"]["raw"]), r["mask"]
            if "pattern_small" not in z or len(z["pattern_small"]) != len(m["images"]):
                continue
            s = m["summary"]
            blocks.append(r["block"])
            rows.append((f"Block {r['block']:02d}\nimage", list(z["image_small"]),
                         [[f"act {i['activation']:.3g}"] for i in m["images"]]))
            rows.append((f"kept\nkeeps {pct(s['retention_rel'])}\nloses {pct(s['drop_rel'])}", list(z["pattern_small"]),
                         [[f"area {pct(i['area'])}", f"on target {pct(i['at_target'])}"] if i["status"] != "no_margin"
                          else ["no margin"] for i in m["images"]]))
        if len(blocks) < 2:
            continue
        name = f"comparison/layers_{tag(kind, norm)}_{index:04d}_{sel}.jpg"
        (out / "comparison").mkdir(parents=True, exist_ok=True)
        unit = "MLP neuron" if kind == "mlp" else "token feature"
        sheet(f"{unit} {index} in blocks {', '.join(map(str, blocks))} | top-{len(rs[0]['top'])} "
              f"{'one per group' if sel == 'diverse' else 'by activation'} of each block | kept = the feature mask's "
              f"region on neutral gray (display only) | on target = mean mask value over the target patch",
              rows, 112).save(out / name, quality=88)
        made.append((kind, index, sel, blocks, name))
    return made


def write_report(out, net):
    """summary.csv, mask_summary.csv, am_summary.csv and index.html from every result under `out` (results of
    earlier runs included)."""
    load = lambda p: json.loads(p.read_text(encoding="utf-8"))
    recs = [load(p) for p in sorted(out.glob("block_*/*/*.json"))]
    ams, masks = {}, {}
    for p in sorted((out / "activation_maximization").glob("*.json")):
        r = load(p)
        ams.setdefault(r["id"], []).append(r)
    for p in sorted((out / "feature_mask").glob("*.json")):
        r = load(p)
        masks.setdefault((r["id"], r["select"]), []).append(r)
    mean = lambda v: float(np.mean(v))
    species, data, rows, am_rows, mask_rows = {}, [], [], [], []
    for r in recs:
        top, am, ab = r["top"], [am_row(m) for m in ams.get(r["id"], [])], r.get("ablation")
        g, sg, oc, ct, ag, tg, ds = (r.get(k) for k in ("gradient", "smoothgrad", "occlusion", "controls",
                                                           "agreement", "target", "distribution"))
        now = [t["row"] for t in top]
        mv = sorted((m for m in masks.get((r["id"], r["select"]), []) if m["rows"] == now),  # the panel's one first
                    key=lambda m: m["variant"] != r.get("mask", {}).get("variant"))
        for t in top:
            species.setdefault((t["species"], t["korean"]), len(species))
        mx, mk = top[0]["max"], mean([t["max"] for t in top])
        z = (mx - r["dataset_mean"]) / max(r["dataset_std"], 1e-12)
        ns, ng = len({t["species"] for t in top}), len({t["group"] for t in top})
        sgd = sg and dict(n=sg["config"]["samples"], sigma=sg["config"]["noise"], in3=avg(sg["images"], "in_3x3"),
                          in3r=avg(g["images"], "in_3x3") if g else None, cos=avg(sg["images"], "cos_raw"),
                          coh=avg(sg["images"], "coherence"), **{"del": sg["deletion"]["mean"]}, sheet=sg["sheet"],
                          shared=sg["sheet_shared"], raw=sg["raw"])
        gp = r.get("guided")
        gpd = gp and dict(n=gp["config"]["shifts"], edge=avg(gp["images"], "edge_cos"),
                          half=avg(gp["images"], "half_mass_area"), **{"del": gp["deletion"]["mean"]},
                          sheet=gp["sheet"], methods=gp["sheet_methods"], raw=gp["raw"])
        ocd = oc and dict(win=oc["config"]["window"], fill=oc["config"]["fill"], mx=oc["summary"]["max_drop_rel"],
                          tg=oc["summary"]["target_drop_rel"], dist=oc["summary"]["distance_to_target"],
                          mxa=avg(oc["images"], "max_drop"), tga=avg(oc["images"], "target_drop"),
                          in3=oc["summary"]["positive_in_3x3"], raw=oc["raw"])
        shift = lambda i, k: (i.get("random_shift") or {}).get(k, [None])[0]
        data.append(dict(
            id=r["id"], b=r["block"], k=r["kind"], n=r["norm"], i=r["index"], s=r["select"], p=r["panel"],
            w=r["panel_size"][0], h=r["panel_size"][1], mx=mx, mk=mk, z=z, mu=r["dataset_mean"], sd=r["dataset_std"],
            ns=ns, ng=ng, raw=r["raw"], js=r["panel"][:-4] + ".json", full=r.get("full"),
            g=g.get("sheet") if g else None, gz=g.get("raw") if g else None, tg=tg["what"] if tg else None,
            ds=ds and dict(p50=ds["image_max"]["p50"], p99=ds["image_max"]["p99"], max=ds["image_max"]["max"],
                           r2=ds["position_r2"]),
            t=[[species[(t["species"], t["korean"])], t["group"], t["max"], t["mean"], t["cls"], *t["patch"]]
               for t in top],
            gp=gpd, sg=sgd, sgi=[[gi["in_3x3"], si["in_3x3"], si["cos_raw"], si["coherence"]]
                         for gi, si in zip(g["images"], sg["images"])] if sg and g else None,
            m=[mask_row(m) for m in mv],
            mi=[[i["status"], i.get("area"), i.get("retention_rel"), i.get("drop_rel"), shift(i, "keep_rel"),
                 shift(i, "drop_rel")] for i in mv[0]["images"]] if mv else None,
            oc=ocd, oci=[[i["max_drop_rel"], *i["max_at"], i["max_drop"]] for i in oc["images"]] if oc else None,
            ct=ct["summary"] if ct else None, cts=ct["sheet"] if ct else None, ctc=ct["csv"] if ct else None,
            ag=ag["mean"] if ag else None, agc=ag["csv"] if ag else None, am=am,
            ab=ab["top"] if ab else None, abs=ab.get("sample") if ab else None, abc=ab["csv"] if ab else None,
            abi=[[x["patch"], x["cls"], x["all"], x["all_rand"], x["changed"]] for x in ab["images"]] if ab else None))
        row = dict(id=r["id"], block=r["block"], kind=r["kind"], norm=r["norm"], index=r["index"], select=r["select"],
                   images=len(top), max_activation=mx, mean_top_max=mk, mean_top_mean=mean([t["mean"] for t in top]),
                   dataset_mean=r["dataset_mean"], dataset_std=r["dataset_std"], z_max=z, n_species=ns, n_groups=ng,
                   top_species=top[0]["species"], top_korean=top[0]["korean"], top_group=top[0]["group"],
                   species="; ".join(dict.fromkeys(t["species"] for t in top)))
        if ds:
            row.update(set_image_max_p50=ds["image_max"]["p50"], set_image_max_p99=ds["image_max"]["p99"],
                       set_image_max=ds["image_max"]["max"], position_r2=ds["position_r2"])
        if tg:
            row.update(target=tg["what"], target_margin_ok=int(np.sum(tg["margin_ok"])))
        if g:
            row.update(grad_in_patch=avg(g["images"], "in_patch"), grad_in_3x3=avg(g["images"], "in_3x3"))
        if sg:
            row.update(sg_samples=sgd["n"], sg_noise=sgd["sigma"], sg_in_patch=avg(sg["images"], "in_patch"),
                       sg_in_3x3=sgd["in3"], sg_cos_raw=sgd["cos"], sg_coherence=sgd["coh"],
                       **{f"deletion_{k}": v for k, v in sg["deletion"]["mean"].items()})
        if gp:
            row.update(guided_shifts=gpd["n"], guided_edge_cos=gpd["edge"], guided_half_mass_area=gpd["half"],
                       guided_in_3x3=avg(gp["images"], "in_3x3"),
                       **{f"guided_deletion{100 * q:g}pct_{n}": v[i] for n, v in gp["deletion"]["mean"].items()
                          for i, q in enumerate(gp["config"]["frac"])})
        if mv:
            s = mv[0]["summary"]
            row.update(mask_variant=mv[0]["variant"], mask_variants=len(mv),
                       **{f"mask_{k}": s[k] for k in (*STATUS, "area", "retention", "retention_rel", "drop_rel",
                                                      "random_shift_keep_rel", "random_shift_drop_rel",
                                                      "random_blob_keep_rel", "random_blob_drop_rel", "silhouette_rel",
                                                      "other_content_rel", "keep_above_random", "drop_above_random")},
                       **{f"mask_{k}": s.get(k) for k in ("at_target", "centroid_to_target_px", "in_content",
                                                          "content_share", "in_box", "box_share")},
                       mask_mode=mv[0].get("mode", "blend"))
        if oc:
            row.update({f"occ_{k}": v for k, v in oc["summary"].items()}, occ_max_drop=ocd["mxa"],
                       occ_target_drop=ocd["tga"])
        if ct:
            row.update({f"ctl_{k}": v for k, v in ct["summary"].items() if k != "activation"})
            row.update({f"ctl_act_{k}": v for k, v in ct["summary"].get("activation", {}).items()})
        if ag:
            row.update({f"agree_{k}": v for k, v in ag["mean"].items()})
        if am:
            best = max(am, key=lambda m: m["gain"])
            row.update(am_results=len(am), am_best=best["name"], am_best_initial=best["a0"], am_best_final=best["a1"],
                       am_best_natural_max=best["nat"])
        for name in ("top", "sample") if ab else ():
            for k, v in (ab.get(name) or {}).items():
                row.update({f"abl_{name}_{k}_drop": v["drop"], f"abl_{name}_{k}_rand": v["rand_mean"],
                            f"abl_{name}_{k}_rand_std": v["rand_std"], f"abl_{name}_{k}_pred_changed": v["pred_changed"]})
        row["panel"] = r["panel"]
        rows.append(row)
        mask_rows += [dict(id=r["id"], block=r["block"], kind=r["kind"], index=r["index"], select=r["select"],
                           variant=m["variant"], baseline=m["baseline"], resolution=m["optimized_resolution"],
                           stages="-".join(map(str, m["stages"])), **m["summary"],
                           **{f"cfg_{k}": v for k, v in m["config"].items() if k not in ("baseline", "resolution")})
                      for m in mv]
    for i, ms in ams.items():
        for m, r in zip(ms, map(am_row, ms)):
            am_rows.append(dict(id=i, block=m["block"], index=m["index"], **{k: v for k, v in r.items() if k not in (
                "final", "curve", "steps_image", "raw", "json", "rawobj", "scales", "patch")},
                scales="-".join(map(str, r["scales"])), patch=str(r["patch"]), gelu_output_ascended=r["rawobj"],
                lr=m["lr"], runs=m["runs"], blur_every=m["blur_every"], final_per_run=str(np.round(m["final_activation"], 4).tolist()),
                reloaded_per_run=str(np.round(m.get("reloaded_activation", []), 4).tolist())))
    for name, table in (("summary.csv", rows), ("mask_summary.csv", mask_rows), ("am_summary.csv", am_rows)):
        if table or name == "summary.csv":
            pd.DataFrame(table).round(5).to_csv(out / name, index=False, encoding="utf-8-sig")
    joint = ""
    for p in sorted((out / "feature_ablation").glob("joint_*.json")):
        j = load(p)
        s = j["summary"]
        joint += (f"<tr><td class='l'>Block {j['block']:02d} · {html.escape(j['kind'])}</td>"
                  f"<td class='l'>{html.escape(', '.join(map(str, j['features'])))}</td><td>{s['all_zero']['images']}</td>"
                  f"<td>{s['patch_zero']['drop']:+.3f}</td><td>{s['cls_zero']['drop']:+.3f}</td>"
                  f"<td>{s['all_zero']['drop']:+.3f}</td>"
                  f"<td>{s['all_zero']['rand_mean']:+.3f} ± {s['all_zero']['rand_std']:.3f}</td>"
                  f"<td>{s['all_zero']['pred_changed']}</td></tr>")
    dump = lambda o: json.dumps(o, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    layers = "".join(
        f"<li><a href='{html.escape(name)}'>{'MLP neuron' if kind == 'mlp' else 'token feature'} {index} · "
        f"{'그룹 분산' if sel == 'diverse' else '순수 순위'} · Block {', '.join(map(str, blocks))}</a></li>"
        for kind, index, sel, blocks, name in layer_sheets(out, recs))
    if layers:
        layers = ("<h2>Block 간 비교 (같은 번호의 feature)</h2><p>Block마다 그 feature의 상위 이미지와 feature mask가 남긴 영역을 "
                  "나란히 놓은 그림입니다. token feature는 residual stream의 같은 좌표이지만, MLP neuron은 Block마다 별개의 유닛이며 "
                  f"번호만 같습니다.</p><ul>{layers}</ul>")
    page = PAGE.replace("@@DATA@@", dump(compact(data))).replace("@@SPECIES@@", dump([list(k) for k in species])) \
        .replace("@@LAYERS@@", layers) \
        .replace("@@JOINT@@", JOINT_HEAD + joint + "</table>" if joint else "") \
        .replace("@@DIM1@@", str(net.dim - 1)).replace("@@HID1@@", str(net.hidden - 1)).replace("@@GRID@@", str(net.grid))
    (out / "index.html").write_text(page, encoding="utf-8")
    return len(recs)


# ----------------------------------------------------------------------------------------------- one feature
# `c` is the run's context (see run()): arguments, model, image set, rankings, head, counters.

PIXEL = ("gradient", "smoothgrad", "guided", "mask", "occlusion", "controls")  # analyses of ONE activation per top image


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
    rec = dict(id=feature_id(kind, c.a.norm, b, f), block=b + 1, kind=kind, norm=c.a.norm if kind == "token" else "",
               index=f, select=c.sel, top_k=c.a.top_k, point=point_text(kind, c.a.norm), signature=c.sig,
               split=c.a.split, images_in_set=len(c.df), dataset_mean=float(rk["mu"][f]),
               dataset_std=float(rk["sd"][f]), cls_mean=float(rk["cls_mu"][f]), cls_std=float(rk["cls_sd"][f]),
               scale=max(float(np.abs(mp).max()), 1e-12), top=top)
    if f in c.dist.get((kind, b), {}):
        rec["distribution"] = dist_summary(c.dist[(kind, b)][f], rec["dataset_std"])
    return rec


def target_patches(c, rec):
    """The patch of every top image that the pixel-space analyses are about: --patch, else the patch of its maximum."""
    g = c.net.grid
    return [c.patch if c.patch is not None else p["patch"][0] * g + p["patch"][1] for p in rec["top"]]


def target_of(c, rec, kind, b, f, x):
    """The ONE activation per top image that SmoothGrad, the mask, the occlusion and the controls all explain:
    feature f at a fixed patch. With it: the activation of the clean image there (a0), of an image that is nothing
    but letterbox color (ab), and whether a0 is far enough above ab (--min-margin dataset sd) for ratios of the two
    to mean anything."""
    net = c.net
    pt = torch.as_tensor(target_patches(c, rec), device=net.dev)
    a0, ab = measure(net, kind, b, f, x, pt), measure(net, kind, b, f, net.fill.expand_as(x), pt)
    live = a0 - ab > c.a.min_margin * max(rec["dataset_std"], 1e-12)
    if c.patch is None:  # the patch of the maximum: its activation is the ranked score
        dev = float((a0.cpu() - torch.tensor([t["max"] for t in rec["top"]])).abs().max())
        c.stats["target_deviation"] = max(c.stats["target_deviation"], dev)
    rec["target"] = dict(
        what="patch of the maximum" if c.patch is None else f"patch r{c.patch // net.grid} c{c.patch % net.grid} (manual)",
        patches=pt.tolist(), patch_rc=[list(divmod(p, net.grid)) for p in pt.tolist()], activation=a0.tolist(),
        fill_activation=ab.tolist(), margin_ok=live.tolist(), min_margin_sd=c.a.min_margin)
    return dict(pt=pt, a0=a0, ab=ab, margin=a0 - ab, live=live)


def keep_earlier(c, rec, base):
    """What an earlier run stored for the same feature and the same top images stays in the record (and so in the
    panel and the report) unless this run computes it again - a pixel-space result only when it was about the same
    patches. The arrays are read back from their files when the panel is drawn (load_arrays)."""
    js = base.with_suffix(".json")
    if not js.exists():
        return
    old = json.loads(js.read_text(encoding="utf-8"))
    if old["signature"] != c.sig or [t["row"] for t in old["top"]] != [t["row"] for t in rec["top"]]:
        return
    if "ablation" in old and not c.a.ablation:
        rec["ablation"] = old["ablation"]
    if old.get("target", {}).get("patches") != target_patches(c, rec):
        return
    rec.update({k: old[k] for k in PIXEL + ("target", "agreement") if k in old and k not in c.pixel})


def load_arrays(c, rec, arr, xs):
    """The arrays the panel draws that this run did not compute: from the files of the earlier run. Adds the
    baseline images of the mask (they are a function of the inputs)."""
    read = dict(gradient=lambda z: z["grad"], smoothgrad=lambda z: dict(mean=z["mean"], mag=z["mag"]),
                guided=lambda z: z["map"].astype(np.float32), mask=lambda z: z["mask"], occlusion=lambda z: z["drop_map"])
    for key, fn in read.items():
        if key in rec and key not in arr:
            path = c.out / rec[key]["raw"]
            if path.exists():
                arr[key] = fn(np.load(path))
            else:  # the file is gone: the record must not claim the result
                del rec[key]
    if "mask" in arr:
        mk = rec["mask"]
        arr["base"] = baseline_of(torch.from_numpy(xs), mk["baseline"], mk["config"]["blur_sigma"],
                                  c.net.fill.cpu()).numpy()


def marked(c, x, tg):
    """The inputs at full resolution with the target patch drawn in."""
    return [mark(t, *divmod(p, c.net.grid), c.net.grid) for t, p in zip(u8img(x.cpu().numpy()), tg["pt"].tolist())]


def add_gradient(c, rec, kind, b, f, x, tg):
    """The plain input gradient of the target activation of every top image (the comparison baseline of SmoothGrad)."""
    net, name, d = c.net, f"{rec['id']}_{c.sel}", c.out / "raw_gradient"
    g, act = gradients(net, kind, b, f, x, tg["pt"])
    c.stats["gradient_nonfinite"] += int((~torch.isfinite(g)).sum())
    g, xs, images = g.cpu().numpy(), x.cpu().numpy(), []
    for k, p in enumerate(tg["pt"].tolist()):
        in_patch, in_3x3 = grad_stats(g[k], p, net)
        images.append(dict(activation=float(act[k]), l1=float(np.abs(g[k]).sum()), in_patch=in_patch, in_3x3=in_3x3))
    d.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(d / f"{name}.npz", grad=g, patches=tg["pt"].cpu().numpy(),
                        rows=np.array([t["row"] for t in rec["top"]]))
    sheet(f"Block {b + 1:02d} {kind} {f} | plain input gradient of the activation at the marked patch | every tile on "
          f"its own scale", [("image", marked(c, x, tg), None)] + [
              (f"raw grad\n{GRAD_LABEL[v]}", grad_row(g, xs, v)[0], None) for v in GRAD_VIEWS], net.size) \
        .save(d / f"{name}.jpg", quality=90)
    rec["gradient"] = dict(config=c.conf["gradient"], patches=tg["pt"].tolist(), images=images,
                           sheet=f"raw_gradient/{name}.jpg", raw=f"raw_gradient/{name}.npz",
                           note="d activation / d input pixel, pixels in [0, 1], one image, no noise")
    return g


def add_smoothgrad(c, rec, kind, b, f, x, tg, g):
    """SmoothGrad of the same activation, the numbers that compare it with the plain gradient g, and the test of
    which of the maps points at pixels the activation needs (deletion: a real forward pass, not a look)."""
    a, net, name, d, pt = c.a, c.net, f"{rec['id']}_{c.sel}", c.out / "smoothgrad", tg["pt"]
    seed = a.seed + 9176 * (b + 1) + f
    mean, mag, acts = smoothgrad(net, kind, b, f, x, pt, a.smooth_samples, a.smooth_noise, a.smooth_batch, seed)
    c.stats["gradient_nonfinite"] += int((~torch.isfinite(mean)).sum() + (~torch.isfinite(mag)).sum())
    mean, mag, acts, xs, a0 = mean.cpu().numpy(), mag.cpu().numpy(), acts.cpu().numpy(), x.cpu().numpy(), tg["a0"].cpu().numpy()
    maps = dict(raw_gradient=np.abs(g).sum(1), smoothgrad=np.abs(mean).sum(1), smoothgrad_magnitude=mag.sum(1))
    after = deletion(net, kind, b, f, x, pt, maps, np.random.default_rng(seed))
    live, mg, images = tg["live"].cpu().numpy(), tg["margin"].cpu().numpy(), []
    for k, p in enumerate(pt.tolist()):
        (ip, i3), (mp_, m3) = grad_stats(mean[k], p, net), grad_stats(mag[k], p, net)
        rel = lambda v: float((a0[k] - v) / mg[k]) if live[k] else None
        images.append(dict(
            l1=float(np.abs(mean[k]).sum()), l1_magnitude=float(mag[k].sum()), in_patch=ip, in_3x3=i3,
            in_patch_magnitude=mp_, in_3x3_magnitude=m3,
            cos_raw=float((g[k] * mean[k]).sum() / max(np.linalg.norm(g[k]) * np.linalg.norm(mean[k]), 1e-30)),
            coherence=float(np.abs(mean[k]).sum() / max(mag[k].sum(), 1e-30)),
            noisy_activation=mean_sd(acts[:, k]), activation=float(a0[k]),
            deletion_drop_rel={n: rel(after[n][k]) for n in maps},
            deletion_random_drop_rel=[rel(after["random"][k].mean()),
                                      float(after["random"][k].std() / mg[k]) if live[k] else None]))
    d.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(d / f"{name}.npz", mean=mean, mag=mag, noisy_activation=acts, patches=pt.cpu().numpy(),
                        rows=np.array([t["row"] for t in rec["top"]]))
    tiles = marked(c, x, tg)
    title = (f"Block {b + 1:02d} {kind} {f} | SmoothGrad: {a.smooth_samples} noisy copies, noise sd {a.smooth_noise} "
             f"(pixels in [0, 1]), the activation at the marked patch")

    def rows_for(shared):
        raw, sc = grad_row(g, xs, "signed", shared=shared)
        out = [("image", tiles, None), ("raw grad\nsigned", raw, None)]
        for v in SG_VIEWS:  # signed views of the mean share the raw gradient's scale when scales are shared
            cells, _ = grad_row(mean, xs, v, mag, shared, sc if v in ("signed", "pos", "neg") else None)
            out.append((f"SmoothGrad\n{GRAD_LABEL[v]}", cells, None))
        return out
    sheet(title + " | every tile on its own scale", rows_for(False), net.size).save(d / f"{name}.jpg", quality=90)
    sheet(title + " | one scale per row; the signed rows on the raw gradient's scale", rows_for(True), net.size) \
        .save(d / f"{name}_shared.jpg", quality=90)
    rec["smoothgrad"] = dict(
        config=c.conf["smoothgrad"], patches=pt.tolist(), images=images, sheet=f"smoothgrad/{name}.jpg",
        sheet_shared=f"smoothgrad/{name}_shared.jpg", raw=f"smoothgrad/{name}.npz",
        note="mean = average of the signed gradients; magnitude = average of |gradient| (not |mean|); coherence = "
             "L1(mean) / L1(magnitude): 1 when every copy has the same sign everywhere; cos_raw = cosine between the "
             "plain gradient and the mean",
        deletion=dict(
            what=f"cells of {DELETE['cell']} px ranked by the map; the top {DELETE['frac']:.0%} replaced by the "
                 f"letterbox color; drop of the activation / (activation - all-fill activation); random = "
                 f"{DELETE['random']} random cell sets",
            mean={**{n: avg(images, "deletion_drop_rel", n) for n in maps},
                  "random": avg(images, "deletion_random_drop_rel", 0)}))
    return dict(mean=mean, mag=mag)


def paper_sheet(title, left, right, caps, cols=3, size=176):
    """Two blocks of tiles side by side, the layout of Zeiler & Fergus, fig. 2: the projections of the top images, and
    the regions of the images they belong to, in the same order."""
    n, f, small = len(left), font(13), font(11)
    rows, wide, high = -(-n // cols), cols * (size + GAP), size + GAP + 28
    im = Image.new("RGB", (max(2 * wide + 24, int(f.getlength(title[0])) + 12), 62 + rows * high), (255, 255, 255))
    d = ImageDraw.Draw(im)
    d.text((6, 4), title[0], font=f, fill=(0, 0, 0))
    d.text((6, 22), clip_text(title[1], im.width - 12, small), font=small, fill=(90, 90, 90))
    for x0, head, tiles in ((6, "guided projection (gray = 0, scale per tile)", left),
                            (6 + wide + 12, "the same region of the input", right)):
        d.text((x0, 42), head, font=small, fill=(0, 0, 0))
        for i, t in enumerate(tiles):
            x, y = x0 + i % cols * (size + GAP), 60 + i // cols * high
            im.paste(Image.fromarray(t), (x, y))
            if tiles is right:
                for j, line in enumerate(caps[i]):
                    d.text((x, y + size + 1 + 13 * j), clip_text(line, size, small), font=small,
                           fill=(0, 0, 0) if j == 0 else (90, 90, 90))
    return im


def add_guided(c, rec, kind, b, f, x, tg, g, mp):
    """The guided projection of the target activation of every top image, with the two numbers that say how to read
    it: the deletion test (does the picture point at pixels the activation needs?) and edge_cos (how much of its
    shape is the photo's own outline?). g: the plain gradient, mp [K, N]: the activation maps."""
    a, net, name, d, pt = c.a, c.net, f"{rec['id']}_{c.sel}", c.out / "guided_projection", tg["pt"]
    r = guided_projection(net, kind, b, f, x, pt, a.guided_shifts, a.smooth_batch)
    c.stats["gradient_nonfinite"] += int((~torch.isfinite(r["map"])).sum())
    P_, E_, xs = r["map"].cpu().numpy(), r["edge"].cpu().numpy(), x.cpu().numpy()
    maps = dict(raw_gradient=np.abs(g).sum(1), guided=np.abs(P_).sum(1), outlines=np.abs(E_).sum(1))
    after = [deletion(net, kind, b, f, x, pt, maps, np.random.default_rng(a.seed + f), q) for q in GUIDED["frac"]]
    a0, mg, live, images = *(tg[k].cpu().numpy() for k in ("a0", "margin", "live")), []
    for k, p in enumerate(pt.tolist()):
        m = maps["guided"][k]
        srt = np.sort(m.ravel())[::-1].astype(np.float64).cumsum()
        in_patch, in_3x3 = grad_stats(P_[k], p, net)
        images.append(dict(
            activation=float(a0[k]), empty=bool(m.max() <= 0), in_patch=in_patch, in_3x3=in_3x3,
            half_mass_area=float((srt < srt[-1] / 2).mean()), window=list(mass_window(m, net.patch)),
            edge_cos=float((P_[k] * E_[k]).sum() / max(np.linalg.norm(P_[k]) * np.linalg.norm(E_[k]), 1e-30)),
            shift_activation=float(r["act"][:, k].clamp_min(0).mean() / max(a0[k], 1e-12)) if a0[k] > 0 else None,
            drop_rel={n: [float((a0[k] - np.mean(z[n][k])) / mg[k]) for z in after] for n in (*maps, "random")}
            if live[k] else None))
    d.mkdir(parents=True, exist_ok=True)
    top = np.abs(P_).max((1, 2, 3), keepdims=True).clip(1e-30)
    P_ = (P_ / top).astype(np.float16).astype(np.float32)  # what is stored is what is drawn, now and in later runs
    np.savez_compressed(d / f"{name}.npz", map=P_.astype(np.float16), shift_activation=r["act"].cpu().numpy(),
                        patches=pt.cpu().numpy(), rows=np.array([t["row"] for t in rec["top"]]))
    drops = {n: [avg(images, "drop_rel", n, q) for q in range(len(GUIDED["frac"]))] for n in (*maps, "random")}
    cells, u8, wins = guided_tiles(P_), u8img(xs), [i["window"] for i in images]
    unit = f"Block {b + 1:02d} | {'MLP neuron' if kind == 'mlp' else 'token feature'} {f}"
    caps = [[f"{k + 1}. {t['korean'] or t['species']}", f"act {t['max']:.3g} r{t['patch'][0]} c{t['patch'][1]} | "
             f"{w[2]} px"] for k, (t, w) in enumerate(zip(rec["top"], wins))]
    paper_sheet([f"{unit} | top-{len(images)} {'one per group' if c.sel == 'diverse' else 'by activation'} | guided projection",
                 f"where = plain gradient, shape = guided backward pass, mean of {a.guided_shifts} x {a.guided_shifts} "
                 f"shifts | window = {GUIDED['window_share']:.0%} of the mass | outlines of the photo: cos {avg(images, 'edge_cos'):.2f}"],
                [cut(t, w, 176) for t, w in zip(cells, wins)], [cut(t, w, 176) for t, w in zip(u8, wins)], caps) \
        .save(d / f"{name}.jpg", quality=93)
    S = net.size
    sheet(f"{unit} | guided projection of the activation at the marked patch | every tile on its own scale", [
        ("image\n(window)", [outline(t, w) for t, w in zip(marked(c, x, tg), wins)], caps),
        ("act +", [heat(t, m, rec["scale"], WARM) for t, m in zip(u8, mp.reshape(len(u8), net.grid, net.grid))], None),
        ("raw grad\nsigned", grad_row(g, xs, "signed")[0], None), ("guided\nprojection", cells, None),
        ("image,\nwindow", [cut(t, w, S) for t, w in zip(u8, wins)], None),
        ("projection,\nwindow", [cut(t, w, S) for t, w in zip(cells, wins)], None)], S) \
        .save(d / f"{name}_methods.jpg", quality=90)
    rec["guided"] = dict(
        config=c.conf["guided"], patches=pt.tolist(), images=images, sheet=f"guided_projection/{name}.jpg",
        sheet_methods=f"guided_projection/{name}_methods.jpg", raw=f"guided_projection/{name}.npz",
        note="where = the plain gradient's L1 share per patch; shape = the gradient under the guided rules (GELU: "
             "positive signal, positive input; attention weights and LayerNorm scale constant); averaged over shifts "
             "of less than a patch. edge_cos = cosine with the photo's own outlines under the same 'where' (1 = the "
             "shape inside the patches is the photo's outline). .npz: every map divided by its largest |value|",
        deletion=dict(what=f"cells of {DELETE['cell']} px ranked by the map; the top {GUIDED['frac']} replaced by the "
                           f"letterbox color; drop of the activation / (activation - all-fill activation); outlines = "
                           f"the control map", mean=drops))
    return P_


def am_conf(c):
    a = c.a
    conf = dict(target=a.am_target, init=a.am_init, param=a.am_param, scales=[int(v) for v in a.am_scales],
                steps=a.am_steps, lr=a.am_lr, runs=a.am_runs, tv=a.am_tv, l2=a.am_l2, blur=a.am_blur,
                blur_every=a.am_blur_every, jitter=a.am_jitter, noise=a.am_noise, decay=a.am_decay, raw=a.am_raw,
                patch=a.patch, seed=a.seed)
    if a.am_init == "image":  # the start images are the top images of this selection
        conf.update(select=c.sel, top_k=a.top_k)
    return conf


def am_name(c, fid):
    a = c.a
    return (f"{fid}_{a.am_target}_{a.am_init}_{a.am_param}{'_ms' if len(a.am_scales) > 1 else ''}_"
            f"{short_key(c.conf['am'])}")


def add_maximization(c, rec, kind, b, f, pos):
    """Activation maximization of the feature; stored on its own (activation_maximization/), one result per setting."""
    a, net, top, R, G, S = c.a, c.net, rec["top"], c.a.am_runs, c.net.grid, c.net.size
    d = c.dist[(kind, b)][f]
    init = tp = None
    if a.am_init == "image":  # run r starts from the r-th ranked image
        init = c.load_x([pos[min(r, len(pos) - 1)] for r in range(R)])
    if a.am_target == "patch":  # --patch, else the start image's own maximum, else (noise / gray) the centre patch
        own = [top[min(r, len(top) - 1)]["patch"] for r in range(R)] if init is not None else [[G // 2] * 2] * R
        tp = torch.as_tensor([c.patch if c.patch is not None else r_ * G + c_ for r_, c_ in own], device=net.dev)
    sd = max(rec["dataset_std"], 1e-6)
    final, curve, snaps = maximize(net, kind, b, f, a, sd, a.seed + 7919 * f + b, init, tp)
    if tp is None:  # real images, measured the way the target is
        nat = dict(label="mean over the patches of one image", max=float(d["img_mean"].max()),
                   mean=float(d["img_mean"].mean()), sd=float(d["img_mean"].std()),
                   p99=float(np.quantile(d["img_mean"], 0.99)))
    else:
        ps = tp.tolist()
        nat = dict(label=f"the same patch (r{ps[0] // G} c{ps[0] % G}) of every image of the set",
                   max=float(d["pos_max"][ps[0]]), mean=float(d["pos_mean"][ps[0]]), sd=float(d["pos_sd"][ps[0]]),
                   per_run=[dict(patch_rc=list(divmod(p, G)), max=float(d["pos_max"][p]), mean=float(d["pos_mean"][p]),
                                 sd=float(d["pos_sd"][p])) for p in ps],
                   max_any_patch=float(d["img_max"].max()))
    gelu_in = kind == "mlp" and not a.am_raw
    am = dict(id=rec["id"], name=am_name(c, rec["id"]), block=b + 1, kind=kind, norm=rec["norm"], index=f,
              config=c.conf["am"], target=a.am_target, init=a.am_init, param=a.am_param,
              scales=[int(v) for v in a.am_scales], decay=a.am_decay if a.am_param == "fourier" else None,
              patch_rc=list(divmod(int(tp[0]), G)) if tp is not None else None,
              patches_rc=[list(divmod(p, G)) for p in tp.tolist()] if tp is not None else None,
              steps=a.am_steps, lr=a.am_lr, tv=a.am_tv, l2=a.am_l2, blur=a.am_blur, blur_every=a.am_blur_every,
              jitter=a.am_jitter, runs=R, dataset_std=sd,
              loss="-objective / dataset_std + tv * TV + l2 * mean((image - 0.5)^2)",
              objective="GELU input of the neuron (the reported values are the activation, after GELU)" if gelu_in
              else "the activation itself" + (" (after GELU)" if kind == "mlp" else ""),
              initial=curve[0].tolist(), final_activation=curve[-1].tolist(), best=curve.max(0).tolist(),
              best_step=curve.argmax(0).tolist(), natural=nat)
    save_am(c.out, am, final, curve, snaps, nat)
    # the stored 8-bit picture through the model again, measured the same way
    png = np.asarray(Image.open(c.out / am["final"]).convert("RGB")).reshape(S, R, S, 3).transpose(1, 0, 2, 3)
    with torch.no_grad():
        am["reloaded_activation"] = am_value(net, kind, b, f, to_x(png, net.dev), tp).tolist()
        if gelu_in:  # what was ascended, next to what is reported
            am["final_objective"] = am_value(net, kind, b, f, final.to(net.dev), tp, before=True).tolist()
    am["png_difference"] = float(np.abs(np.array(am["reloaded_activation"]) - curve[-1]).max())
    (c.out / "activation_maximization" / f"{am['name']}.json").write_text(
        json.dumps(am, indent=1, ensure_ascii=False), encoding="utf-8")
    c.am_done[rec["id"]] = am
    c.stats["am"].append((am["name"], float(curve[0].mean()), float(curve[-1].mean()), nat["max"],
                          am["png_difference"]))


def am_tiles(c, rec):
    """The final images of one activation-maximization result of this feature, for the panel: this run's, else the
    newest one stored. -> (tiles, captions), or None."""
    am = c.am_done.get(rec["id"])
    if am is None:
        files = sorted((c.out / "activation_maximization").glob(f"{rec['id']}_*.json"), key=lambda p: p.stat().st_mtime)
        am = json.loads(files[-1].read_text(encoding="utf-8")) if files else None
    if am is None or "name" not in am or not (c.out / am["final"]).exists():
        return None
    strip = np.asarray(Image.open(c.out / am["final"]).convert("RGB"))
    S = strip.shape[0]
    rec["am_in_panel"] = am["name"]
    what = f"{'one patch' if am['target'] == 'patch' else 'patch mean'}, {am['param']}, {am['init']}"
    return ([strip[:, r * S:(r + 1) * S] for r in range(strip.shape[1] // S)],
            [[f"run {r + 1}: {a0:.3g} -> {a1:.3g}", what] for r, (a0, a1) in
             enumerate(zip(am["initial"], am["final_activation"]))])


def add_ablation(c, rec, kind, b, f, x):
    """Ablation of the feature against random features of the same block: on its top images (the panel's columns)
    and, with --ablate-sample, on random images of the set."""
    a, net, h, top = c.a, c.net, c.head(), rec["top"]
    rng = np.random.default_rng(a.seed + 104729 * (b + 1) + f + (10 ** 6 if kind == "mlp" else 0))
    others = np.setdiff1d(np.arange(net.width(kind)), [f])
    sets = [[f]] + [[int(v)] for v in rng.choice(others, min(a.ablate_random, len(others)), replace=False)]

    def measure_(x, species, row_of, name):
        y = torch.as_tensor([h["cid"][s] for s in species], device=net.dev)
        lo0, p0, lo, pr, restored = ablate(net, h["W"], h["B"], kind, b, sets, x, y, *c.means[(kind, b)], a.batch)
        c.stats["restored"].append(restored)
        summ, rows = ablation_table(lo0, p0, lo, pr)
        for r in rows:
            r.update(set=name, row=int(row_of[r["image"]]), species=species[r["image"]],
                     pred_species=h["species"][r["pred"]], pred_ablated_species=h["species"][r["pred_ablated"]])
        return summ, rows, lo0, restored

    summ, rows, lo0, restored = measure_(x, [t["species"] for t in top], [t["row"] for t in top], "top")
    cell = {(r["image"], r["scope"]): r for r in rows if r["replace"] == "zero"}
    rec["ablation"] = dict(config=c.conf["ablation"], top=summ, head=h["desc"], random_features=len(sets) - 1,
                           restored_max_logit_change=restored,
                           images=[dict(log_odds=float(lo0[i]), pred=cell[i, "all"]["pred_species"],
                                        changed=cell[i, "all"]["pred"] != cell[i, "all"]["pred_ablated"],
                                        **{s: cell[i, s]["drop"] for s in SCOPES},
                                        **{s + "_rand": cell[i, s]["rand_mean"] for s in SCOPES})
                                   for i in range(len(top))])
    if c.sample is not None:
        pos, sx = c.sample
        rec["ablation"]["sample"], more, _, _ = measure_(sx, c.df["species"].iloc[pos].tolist(),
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


def write_feature(c, rec, tix, mp, cl, arr, x, base):
    """Panel (.jpg), numbers (.json) and activation maps (.npz) of one feature. With pixel-space results (x given):
    the arrays of earlier runs are read back, the agreement of the methods is computed, and the panel is also drawn
    at full resolution (comparison/)."""
    net, am, xs, shared = c.net, None, None, c.a.grad_norm == "shared"
    base.parent.mkdir(parents=True, exist_ok=True)
    if x is not None:
        xs = x.cpu().numpy()
        load_arrays(c, rec, arr, xs)
        if c.pixel:
            add_agreement(c, rec, mp, arr)
        am = am_tiles(c, rec)
    im = panel(rec, c.tiles[tix], mp, net.grid, arr, xs, c.views, shared, am)
    rec.update(panel=base.with_suffix(".jpg").relative_to(c.out).as_posix(), panel_size=list(im.size),
               raw=base.with_suffix(".npz").relative_to(c.out).as_posix())
    im.save(base.with_suffix(".jpg"), quality=86)
    if arr or am:
        full = c.out / "comparison" / f"{rec['id']}_{c.sel}.jpg"
        full.parent.mkdir(parents=True, exist_ok=True)
        panel(rec, u8img(xs), mp, net.grid, arr, xs, c.views, shared, am).save(full, quality=88)
        rec["full"] = full.relative_to(c.out).as_posix()
    np.savez_compressed(base.with_suffix(".npz"), maps=mp.reshape(len(mp), net.grid, net.grid), cls=cl,
                        rows=np.array([t["row"] for t in rec["top"]]))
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


def pick_features(rk, pool, K, n, grid):
    """The n features whose top-K images stand out most: the mean of their maxima in units of the feature's own sd
    over the set (z). A feature whose maxima sit on fewer than K / 2 different patches, or more than half of them in
    one row or one column of the grid (the image border, the edge of the letterbox), is left out: it follows the
    position, not the image. rk: the rankings of one point. -> indices, the clearest first"""
    score, at = rk[f"{pool}_score"][:K], rk[f"{pool}_patch"][:K]
    z = ((score - rk["mu"]) / np.maximum(rk["sd"], 1e-12)).mean(0)
    places = np.array([len(set(at[:, j].tolist())) for j in range(at.shape[1])])
    line = np.array([max(np.bincount(v).max() for v in divmod(at[:, j], grid)) for j in range(at.shape[1])])
    z[(places < len(score) / 2) | (line > len(score) / 2) | ~np.isfinite(z) | (score[0] <= 0)] = -np.inf
    order = np.argsort(-z, kind="stable")[:n]
    return order[np.isfinite(z[order])]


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
    input="fish_crop.classifier_input(crop, box) -> [0, 1] -> ImageNet normalization (as explain_classes.py)",
    pixel_space="Guided projection, SmoothGrad, feature mask, occlusion and controls explain ONE activation per top image: the feature "
                "at a fixed patch (its maximum, or --patch); `_rel` values are (activation - baseline activation) / "
                "(original - baseline activation)")


def run(a, out, net=None):
    """One invocation: rankings -> maps -> (pixel-space analyses / activation maximization / ablation) -> panels ->
    report."""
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
    pixel = [k for k, on in zip(PIXEL, (a.raw_gradient or a.smoothgrad or a.guided, a.smoothgrad, a.guided,
                                        a.feature_mask, a.occlusion, a.controls)) if on]
    heavy = bool(pixel) or a.maximize or a.ablation
    if a.pick and a.features:
        raise SystemExit("--pick chooses the features: give either --pick or --features")
    if heavy and not a.features and not a.pick and not a.allow_all:
        raise SystemExit("--guided / --smoothgrad / --raw-gradient / --feature-mask / --occlusion / --controls / --maximize / "
                         "--ablation run for the features named with --features (add --allow-all to run them for "
                         "every feature, or --pick N for the N clearest ones)")
    if a.guided and not 1 <= a.guided_shifts <= net.patch:
        raise SystemExit(f"--guided-shifts: 1..{net.patch}")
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
        views=SG_VIEWS if "all" in a.grad_views else tuple(v for v in SG_VIEWS if v in a.grad_views),
        head=lambda: head or head.update(load_head(a.split, dev, out)) or head, pixel=pixel, dist={}, am_done={},
        stats=dict(max_map_deviation=0.0, target_deviation=0.0, gradient_nonfinite=0, am=[], restored=[], mask=[],
                   mask_range=[1.0, 0.0]))
    c.conf = dict(
        gradient=dict(patch=a.patch),
        smoothgrad=dict(patch=a.patch, samples=a.smooth_samples, noise=a.smooth_noise, seed=a.seed),
        guided=dict(patch=a.patch, shifts=a.guided_shifts, **{k: list(v) if isinstance(v, tuple) else v
                                                              for k, v in GUIDED.items()}),
        mask=dict(patch=a.patch, mode=a.mask_mode, areas=sorted(a.mask_areas) if a.mask_mode == "region" else None,
                  baseline=a.mask_baseline, resolution=a.mask_res, multiscale=a.mask_multiscale, smooth=a.mask_smooth,
                  steps=a.mask_steps, lr=a.mask_lr, retention=a.mask_retention, act=a.mask_act, area=a.mask_area,
                  tv=a.mask_tv, hinge=a.mask_hinge, init=a.mask_init, blur_sigma=a.mask_blur_sigma,
                  random=a.mask_random, other=a.mask_other, min_margin=a.min_margin, seed=a.seed, top_k=a.top_k),
        occlusion=dict(patch=a.patch, window=a.occ_window, fill=a.occ_fill, blur_sigma=a.mask_blur_sigma),
        controls=dict(patch=a.patch, random=a.control_random, blur_sigma=a.mask_blur_sigma, min_margin=a.min_margin,
                      seed=a.seed),
        ablation=dict(random=a.ablate_random, sample=a.ablate_sample, seed=a.seed))
    c.conf["am"] = am_conf(c)

    fp0, head_sha = fingerprint(net), file_sha(CLS / "head.pt")
    probe = to_x(np.stack([load_input(r) for r in records(df, np.arange(min(16, len(df))))]), dev)
    with torch.inference_mode():
        emb0 = net.embed(probe)

    t = time.time()
    c.ranks = ensure_ranks(net, df, sig, points, max(a.top_k, 16), a, out)
    c.means = {pt: (torch.as_tensor(r["mu"], device=dev), torch.as_tensor(r["cls_mu"], device=dev))
               for pt, r in c.ranks.items()}
    timing["pass1_ranking_s"] = round(time.time() - t, 1)

    def am_missing(k, b, f):
        return not (out / "activation_maximization" / f"{am_name(c, feature_id(k, a.norm, b, f))}.json").exists()

    def done(k, b, f):  # --resume: this feature already has everything this run would produce, with these settings
        p = feature_path(out, k, a.norm, b, f, c.sel).with_suffix(".json")
        if not (a.resume and p.exists()):
            return False
        old = json.loads(p.read_text(encoding="utf-8"))
        asked = pixel + (["ablation"] if a.ablation and not (k == "token" and a.norm == "final") else [])
        return (old["signature"] == sig and old["top_k"] == a.top_k and not (a.maximize and am_missing(k, b, f))
                and all(old.get(key, {}).get("config") == c.conf[key] for key in asked))

    want, skipped = {}, 0
    for k, b in points:
        chosen = pick_features(c.ranks[(k, b)], c.pool, a.top_k, a.pick, net.grid) if a.pick else feats[k]
        if a.pick:
            print(f"--pick: block {b + 1} {k} {chosen.tolist()}", flush=True)
        fs = np.array([f for f in chosen if not done(k, b, f)], dtype=np.int64)
        skipped += len(chosen) - len(fs)
        if len(fs):
            want[(k, b)] = (fs, c.ranks[(k, b)][f"{c.pool}_img"][:a.top_k, fs].T.copy())
    if skipped:
        print(f"--resume: {skipped} features already done", flush=True)
    total = sum(len(v[0]) for v in want.values())
    if total:
        if heavy:  # the natural distribution of exactly these features, over the whole set
            t = time.time()
            c.dist = ensure_dist(net, df, sig, {pt: v[0] for pt, v in want.items()}, a, out)
            timing["pass1b_distribution_s"] = round(time.time() - t, 1)
        t = time.time()
        maps, cls_act, c.tiles, tile_at = collect_maps(net, df, want, a.batch)
        timing["pass2_maps_s"] = round(time.time() - t, 1)
        load_x, spent, seen = input_loader(df, dev), {}, {}

        def timed(key, n, fn, *args):
            t = time.time()
            res = fn(*args)
            spent[key] = spent.get(key, 0.0) + time.time() - t
            seen[key] = seen.get(key, 0) + n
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
                keep_earlier(c, rec, base)
                arr, n = {}, len(pos)
                x = load_x(pos) if heavy or any(k in rec for k in PIXEL) else None
                if pixel:
                    tg = timed("target", n, target_of, c, rec, kind, b, f, x)
                    if "gradient" in pixel:
                        arr["gradient"] = timed("raw_gradient", n, add_gradient, c, rec, kind, b, f, x, tg)
                    if a.smoothgrad:
                        arr["smoothgrad"] = timed("smoothgrad", n, add_smoothgrad, c, rec, kind, b, f, x, tg,
                                                  arr["gradient"])
                    if a.guided:
                        arr["guided"] = timed("guided", n, add_guided, c, rec, kind, b, f, x, tg, arr["gradient"], mp)
                    if a.feature_mask:
                        arr["mask"] = timed("feature_mask", n, add_mask, c, rec, kind, b, f, x, tg, pos)
                    if a.occlusion:
                        arr["occlusion"] = timed("occlusion", n, add_occlusion, c, rec, kind, b, f, x, tg)
                    if a.controls:
                        timed("controls", n, add_controls, c, rec, kind, b, f, x, tg, pos)
                if a.maximize and (not a.resume or am_missing(kind, b, f)):
                    timed("maximize", a.am_runs, add_maximization, c, rec, kind, b, f, pos)
                if a.ablation and ablatable:
                    timed("ablation", n, add_ablation, c, rec, kind, b, f, x)
                tix = [tile_at[p] for p in pos]
                if x is not None:
                    timed("panels", n, write_feature, c, rec, tix, mp, cl, arr, x, base)
                    bar.update(1)
                else:  # panels only: drawn and written in parallel
                    futures.append(workers.submit(write_feature, c, rec, tix, mp, cl, arr, None, base))
                    futures[-1].add_done_callback(lambda _: bar.update(1))
            if a.ablation and a.ablate_joint and len(fs) > 1 and c.sample is not None and ablatable:
                timed("ablation", len(c.sample[0]), joint_ablation, c, kind, b, fs)
        for fu in futures:
            fu.result()
        workers.shutdown()
        bar.close()
        timing.update({f"{k}_s": round(v, 1) for k, v in spent.items()})
        timing["images_processed"] = seen

    # nothing may have changed: the weights, the head file, and the embedding of the same images
    stats = c.stats
    with torch.inference_mode():
        stats["embedding_change"] = float((net.embed(probe) - emb0).abs().max())
    stats["weights_unchanged"] = fingerprint(net) == fp0
    stats["head_unchanged"] = file_sha(CLS / "head.pt") == head_sha
    stats["no_parameter_requires_grad"] = not any(p.requires_grad for p in net.model.parameters())
    if not stats["weights_unchanged"] or not stats["head_unchanged"] or stats["embedding_change"] > 1e-5:
        raise SystemExit(f"the model changed during the analysis: {stats}")
    if stats["max_map_deviation"] > 1e-2:
        raise SystemExit(f"the activation maps do not reproduce the ranked maxima (largest difference "
                         f"{stats['max_map_deviation']:.3g}): the cached ranking is not of this model and these "
                         f"images - run again with --fresh")
    n_panels = write_report(out, net)
    timing["total_s"] = round(time.time() - t0, 1)
    if dev.type == "cuda":
        timing["gpu_peak_allocated_mb"] = round(torch.cuda.max_memory_allocated() / 2 ** 20)
        timing["gpu"] = torch.cuda.get_device_name(0)
    if cfg_path.exists():  # read again: another run into this folder may have finished in the meantime
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    cfg.update(signature=sig, image_set=image_set, architecture=net.describe(), conventions=CONVENTIONS,
               checkpoints=dict(backbone=KEY, backbone_state_sha1=fp0, head=str((CLS / "head.pt").relative_to(ROOT)),
                                head_sha1=head_sha, samples_sha1=file_sha(WORK / "samples.csv")))
    cfg["runs"] = (cfg.get("runs", []) + [dict(
        at=datetime.now().astimezone().isoformat(timespec="seconds"),
        args={k: v for k, v in vars(a).items() if k != "out"}, signature=sig, images=len(df),
        groups=int(df["group"].nunique()), species=int(df["species"].nunique()), features_processed=total,
        timing=timing, checks={k: v for k, v in stats.items() if k not in ("am", "mask")})])[-80:]
    cfg_path.write_text(json.dumps(cfg, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    print(f"\n{total} features processed, {n_panels} panels in the report | max |map max - ranked score| "
          f"{stats['max_map_deviation']:.2e} | weights unchanged: {stats['weights_unchanged']} | head unchanged: "
          f"{stats['head_unchanged']} | embedding change {stats['embedding_change']:.1e}")
    if pixel:
        print(f"pixel-space target: largest |activation - ranked maximum| {stats['target_deviation']:.2e} | "
              f"non-finite gradient values {stats['gradient_nonfinite']}")
    for name, s in stats["mask"]:
        print(f"feature mask {name}: ok {s['ok']}/{s['images']} (no reduction {s['no_reduction']}, not met "
              f"{s['not_met']}, no margin {s['no_margin']}) | area {pct(s['area'])} | keeps {pct(s['retention_rel'])} "
              f"(random {pct(s['random_shift_keep_rel'])}) | removal loses {pct(s['drop_rel'])} (random "
              f"{pct(s['random_shift_drop_rel'])})")
    for name, a0, a1, nat, diff in stats["am"]:
        print(f"activation maximization {name}: {a0:.3f} -> {a1:.3f} (real images, same measure: max {nat:.3f}; "
              f"stored PNG differs by {diff:.1e})")
    if stats["restored"]:
        print(f"ablation: largest logit change after removing the hooks {max(stats['restored']):.1e}")
    print("timing:", json.dumps(timing))
    print(f"report: {out / 'index.html'}")
    return dict(stats=stats, timing=timing, ranks=c.ranks, df=df, sig=sig)


# ----------------------------------------------------------------------------------------------- self test

def tree_digest(root):
    """One hash of the names, sizes and modification times of every file under root."""
    h = hashlib.sha1()
    for p in sorted(root.rglob("*")):
        if p.is_file():
            st = p.stat()
            h.update(f"{p.relative_to(root).as_posix()}|{st.st_size}|{st.st_mtime_ns};".encode())
    return h.hexdigest()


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
                             "fresh": True, "resume": False, "smoothgrad": False, "raw_gradient": False,
                             "guided": False, "pick": 0, "feature_mask": False, "occlusion": False, "controls": False, "maximize": False,
                             "ablation": False, "selftest": False, "report_only": False, "split": "all",
                             "source": None, "patch": None, "mask_mode": "region", "mask_multiscale": False,
                             "mask_area": MASK_WEIGHTS["region"][0], "mask_tv": MASK_WEIGHTS["region"][1],
                             "mask_baseline": "mean", "mask_res": 56, "am_param": "pixel", "am_target": "mean",
                             "am_init": "noise", "am_scales": [224], "am_raw": False})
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

    print("input gradient / SmoothGrad")
    kind, b, f, S = "token", mid, 123, net.size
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
    s1, m1, a1 = smoothgrad(net, kind, b, f, xi, pt, 1, 0.0, 32, 42)
    check("SmoothGrad with one copy and no noise = the plain gradient",
          torch.allclose(s1, gr, rtol=1e-4, atol=1e-8) and torch.allclose(m1, gr.abs(), rtol=1e-4, atol=1e-8)
          and torch.allclose(a1[0], act, atol=1e-4), f"max difference {float((s1 - gr).abs().max()):.1e}")
    sa, ma, aa = smoothgrad(net, kind, b, f, xi, pt, 6, 0.02, 32, 42)
    sb, mb, _ = smoothgrad(net, kind, b, f, xi, pt, 6, 0.02, 1, 42)
    sc5, _, _ = smoothgrad(net, kind, b, f, xi, pt, 6, 0.02, 5, 42)
    tol = 1e-3 * float(sa.abs().max())
    worst = max(float((sa - sb).abs().max()), float((sa - sc5).abs().max()), float((ma - mb).abs().max()))
    check("SmoothGrad: copies in batches of 32 / 5 / 1 give the same result", worst < tol,
          f"max difference {worst:.1e} (largest value {float(sa.abs().max()):.1e})")
    so, _, _ = smoothgrad(net, kind, b, f, xi, pt, 6, 0.02, 32, 43)
    check("SmoothGrad: another seed gives another sample of the noise", float((sa - so).abs().max()) > tol)
    ratio = float(sa.abs().sum() / ma.sum())
    check("SmoothGrad: mean of magnitudes >= magnitude of the signed mean, and they differ",
          bool((ma + 1e-5 * float(ma.max()) >= sa.abs()).all()) and ratio < 0.999,  # float32 sums: a relative slack
          f"L1 of the signed mean / L1 of the mean magnitude = {ratio:.3f}; largest (|mean| - mean|.|) "
          f"{float((sa.abs() - ma).max()):.1e} of {float(ma.max()):.1e}")
    check("SmoothGrad: shapes [K, 3, S, S] and [copies, K], no NaN / Inf",
          sa.shape == xi.shape and ma.shape == xi.shape and aa.shape == (6, len(xi))
          and bool(torch.isfinite(sa).all() and torch.isfinite(ma).all() and torch.isfinite(aa).all()))
    other = (pt + 37) % net.n_patch  # the target patch is given, never chosen again from the input at hand
    _, _, ao = smoothgrad(net, kind, b, f, xi, other, 1, 0.0, 32, 42)
    with torch.no_grad():
        fm = net.feat(xi, kind, b)[:, net.pre:, f]
    rows4 = torch.arange(len(xi), device=dev)
    check("SmoothGrad explains the patch it is given, not the maximum of the copy",
          torch.allclose(ao[0], fm[rows4, other], atol=1e-4) and not torch.allclose(ao[0], fm.max(1).values, atol=1e-4),
          f"given patch {[round(float(v), 3) for v in ao[0]]}, maximum {[round(float(v), 3) for v in fm.max(1).values]}")

    print("guided projection")
    worst = 0.0
    with torch.no_grad():
        for k_, b_ in (("token", mid), ("mlp", mid), ("token", L - 1), ("mlp", L - 1)):
            ref_ = net.feat(xi, k_, b_)
            worst = max(worst, float((guided_feat(net, xi, k_, b_) - ref_).abs().max() / ref_.abs().max()))
        net.norm = "final"
        ref_ = net.feat(xi, "token", mid)
        worst = max(worst, float((guided_feat(net, xi, "token", mid) - ref_).abs().max() / ref_.abs().max()))
        net.norm = "none"
    check("guided projection: its forward pass computes the model's own activations (only the backward rules differ)",
          worst < 1e-4, f"largest relative difference {worst:.1e}")
    u = torch.tensor([-2.0, -0.5, 0.5, 2.0, 2.0], requires_grad=True)
    (gu,) = torch.autograd.grad(GuidedGELU.apply(u), u, torch.tensor([1.0, 1.0, 3.0, -1.0, 2.0]))
    check("guided projection: GELU passes a positive signal through a positive input unchanged, nothing else",
          gu.tolist() == [0.0, 0.0, 3.0, 0.0, 2.0], str(gu.tolist()))
    off = shift_offsets(7, P)
    check("guided projection: shifts are symmetric, include 0 and stay inside one patch",
          off == [-v for v in off[::-1]] and 0 in off and max(off) - min(off) < P and shift_offsets(1, P) == [0], str(off))
    one = guided_projection(net, kind, b, f, xi, pt, 1, 32)
    share = lambda v: patch_mass(v, P) / patch_mass(v, P).sum((2, 3), keepdim=True)
    gap = max(float((share(one[k_]) - share(gr)).abs().max()) for k_ in ("map", "edge"))
    check("guided projection: without shifts every patch holds the plain gradient's share of the mass (so does the "
          "outline control)", gap < 1e-4, f"largest difference of a patch's share {gap:.1e}")
    ga, gb = (guided_projection(net, kind, b, f, xi, pt, 3, n_) for n_ in (32, 5))
    gap = float((ga["map"] - gb["map"]).abs().max() / ga["map"].abs().max())
    check("guided projection: the batch size does not change the result; the unshifted copy has the target's activation",
          gap < 1e-2 and torch.allclose(ga["act"][4], act, atol=1e-3) and bool(torch.isfinite(ga["map"]).all()),
          f"largest difference {gap:.1e} of the largest value")
    # every shifted map is shifted back: the outlines of 7 x 7 shifted copies fall on those of the image itself. With
    # the maps left where the shifts put them they would not (the same average over copies of the outline image)
    cos_ = lambda u_, v_: float(nnf.cosine_similarity(u_.flatten(1), v_.flatten(1)).min())
    moved = sum(torch.roll(one["edge"], (dy_, dx_), (2, 3)) for dy_ in off for dx_ in off) / len(off) ** 2
    back, lost = cos_(guided_projection(net, kind, b, f, xi, pt, 7, 32)["edge"], one["edge"]), cos_(moved, one["edge"])
    check("guided projection: every shifted map is shifted back (outlines of the mean = outlines of the image)",
          back > 0.6 and back > lost + 0.3, f"cosine {back:.2f}; {lost:.2f} if the maps were not shifted back")
    m_ = np.zeros((S, S), np.float32)
    m_[150:170, 30:50] = 1
    wx, wy, wn = mass_window(m_, P)
    check("guided projection: the window is the smallest one that holds the pattern; a spread map keeps the image",
          wn == GUIDED["window_min"] and abs(wx + wn / 2 - 40) <= 2 and abs(wy + wn / 2 - 160) <= 2
          and mass_window(np.ones((S, S), np.float32), P)[2] >= 0.8 * S and mass_window(m_ * 0, P) == (0, 0, S),
          f"pattern x 30..50, y 150..170 -> window x {wx}, y {wy}, {wn} px")
    rk_ = ranks[(kind, b)]
    got_ = pick_features(rk_, "pure", 9, 12, G)
    z_ = ((rk_["pure_score"][:9] - rk_["mu"]) / rk_["sd"]).mean(0)
    check("--pick: sorted by the mean z of the top images, no feature whose maxima share a few positions",
          len(got_) == 12 and bool(np.all(np.diff(z_[got_]) <= 0))
          and all(len(set(rk_["pure_patch"][:9, j].tolist())) >= 4.5 for j in got_)
          and all(np.bincount(v).max() <= 4 for j in got_ for v in divmod(rk_["pure_patch"][:9, j], G)), str(got_.tolist()))

    print("feature mask")
    base = baseline_of(xi, "mean", sub.mask_blur_sigma, net.fill)
    a0, ab0 = measure(net, kind, b, f, xi, pt), measure(net, kind, b, f, base, pt)
    target, margin = mask_target(a0, ab0, 0.9)
    live = (margin > 0).nonzero().flatten()
    xm, bm, pm, tm, mm, abm = xi[live], base[live], pt[live], target[live], margin[live], ab0[live]
    fit_a = SimpleNamespace(**{**vars(sub), "mask_steps": 120})
    fp_before = fingerprint(net)
    r = fit_region(net, kind, b, f, xm, bm, pm, tm, mm, abm, fit_a, torch.Generator().manual_seed(0))
    M = r["mask"]
    check("mask: shape [K, 1, S, S], values inside [0, 1]",
          M.shape == (len(xm), 1, S, S) and 0 <= float(M.min()) and float(M.max()) <= 1 and len(live) > 0,
          f"{len(live)} images, range {float(M.min()):.3f}..{float(M.max()):.3f}")
    check("mask: only the mask is optimized (weights unchanged, no parameter and no input asks for a gradient)",
          fingerprint(net) == fp_before and not any(p.requires_grad for p in m.parameters())
          and not xm.requires_grad and xm.grad is None)
    check("mask: the retained area shrinks during the optimization", bool((r["area"][-1] < r["area"][0]).all()),
          f"mean(mask) {float(r['area'][0].mean()):.3f} -> {float(r['area'][-1].mean()):.3f}, returned "
          f"{[round(float(v), 3) for v in M.mean((1, 2, 3))]}")
    again = measure(net, kind, b, f, xm * M + bm * (1 - M), pm)
    met = r["met"]
    check("mask: the stored mask, put through the model again, meets the target wherever 'met' is reported",
          bool(met.any()) and bool((again[met] >= tm[met]).all()),
          f"met {int(met.sum())}/{len(xm)}; (activation - target) / margin "
          f"{[round(float(v), 3) for v in (again - tm) / mm]}")
    r2 = fit_region(net, kind, b, f, xm[:2], bm[:2], pm[:2], (a0[live] + 10 * mm)[:2], mm[:2], abm[:2],
                    SimpleNamespace(**{**vars(sub), "mask_steps": 20}), torch.Generator().manual_seed(0))
    check("mask: a target that cannot be reached is returned as not met", not bool(r2["met"].any()))
    blend_a = SimpleNamespace(**{**vars(sub), "mask_mode": "blend", "mask_area": MASK_WEIGHTS["blend"][0],
                                 "mask_tv": MASK_WEIGHTS["blend"][1], "mask_steps": 60})
    rb = fit_blend(net, kind, b, f, xm[:2], bm[:2], pm[:2], tm[:2], mm[:2], blend_a)
    Mb = rb["mask"]
    back = measure(net, kind, b, f, xm[:2] * Mb + bm[:2] * (1 - Mb), pm[:2])
    check("mask (mode blend): inside [0, 1]; the returned iterate meets the target wherever 'met' is reported",
          0 <= float(Mb.min()) and float(Mb.max()) <= 1 and bool((back[rb["met"]] >= tm[:2][rb["met"]]).all()),
          f"met {int(rb['met'].sum())}/2, area {[round(float(v), 3) for v in Mb.mean((1, 2, 3))]}")
    lone = torch.zeros(1, 1, 56, 56, device=dev)
    lone[..., 20, 20] = 1
    blob = torch.zeros(1, 1, 56, 56, device=dev)
    blob[..., 16:28, 16:28] = 1
    peak = lambda t: float(smooth(t, sub.mask_smooth * 56 / S).max())
    check("mask smoothing: a lone cell is faded, a blob wider than the blur keeps its full value",
          peak(lone) < 0.2 and peak(blob) > 0.95, f"peak after the blur: lone cell {peak(lone):.2f}, 12-cell blob {peak(blob):.2f}")

    print("internal feature occlusion")
    omap, odrop = occlude(net, kind, b, f, xi[:2], pt[:2], a0[:2], 3, base[:2], 128)
    r_, c_ = divmod(int(pt[0]), G)
    w = torch.zeros(1, 1, S, S, device=dev)
    w[..., max(0, r_ - 1) * P:(r_ + 2) * P, max(0, c_ - 1) * P:(c_ + 2) * P] = 1
    by_hand = float(a0[0] - measure(net, kind, b, f, xi[:1] * (1 - w) + base[:1] * w, pt[:1])[0])
    check("occlusion: the drop of a window = activation - activation of the input with that window filled, by hand",
          abs(float(odrop[0, int(pt[0])]) - by_hand) < 1e-4 and omap.shape == (2, G, G)
          and bool(torch.isfinite(omap).all()), f"window at the target patch: {float(odrop[0, int(pt[0])]):.4f} vs {by_hand:.4f}")

    print("all analyses through the pipeline")
    old_digest = tree_digest(OLD) if OLD.exists() and OLD.resolve() != a.out.resolve() else None
    full = SimpleNamespace(**{**vars(sub), "blocks": [str(mid + 1), str(L)], "features": ["123"], "fresh": False,
                              "smoothgrad": True, "guided": True, "guided_shifts": 3, "feature_mask": True, "occlusion": True, "controls": True,
                              "maximize": True, "ablation": True, "smooth_samples": 8, "mask_steps": 120,
                              "mask_random": 4, "mask_other": 4, "control_random": 4, "am_steps": 48, "am_runs": 2,
                              "ablate_random": 6, "ablate_sample": 16})
    st = run(full, out, net)["stats"]
    load = lambda p: json.loads(Path(p).read_text(encoding="utf-8"))
    recs = {(k_, b_): load(feature_path(out, k_, "none", b_, 123, "pure").with_suffix(".json"))
            for k_ in ("token", "mlp") for b_ in (mid, L - 1)}
    check("gradient outputs contain no NaN / Inf", st["gradient_nonfinite"] == 0)
    check("the pixel-space target is the ranked maximum", st["target_deviation"] < 1e-3, f"{st['target_deviation']:.1e}")
    check("every stored mask lies inside [0, 1]", 0 <= st["mask_range"][0] <= st["mask_range"][1] <= 1,
          f"{st['mask_range'][0]:.3f}..{st['mask_range'][1]:.3f}")
    gps = [r_["guided"] for r_ in recs.values()]
    stored = [np.load(out / g_["raw"])["map"] for g_ in gps]
    check("guided projection records: stored maps are finite, the deletion test covers map, controls and random cells",
          all(v.shape == (9, 3, S, S) and np.isfinite(v).all() and np.abs(v).max() <= 1 for v in stored)
          and all(set(g_["deletion"]["mean"]) == {"raw_gradient", "guided", "outlines", "random"} for g_ in gps)
          and all(-1 <= i_["edge_cos"] <= 1 for g_ in gps for i_ in g_["images"]))
    mks = [r_["mask"] for r_ in recs.values()]
    imgs = [i for mk in mks for i in mk["images"]]
    oks = [i for i in imgs if i["status"] == "ok"]
    check("mask records: one of the four statuses per image, the counts add up",
          all(i["status"] in STATUS for i in imgs)
          and all(sum(mk["summary"][s_] for s_ in STATUS) == mk["summary"]["images"] for mk in mks),
          ", ".join(f"{s_} {sum(i['status'] == s_ for i in imgs)}" for s_ in STATUS))
    check("mask records: 'ok' = the masked activation, measured on the stored mask, is at or above the target",
          len(oks) > 0 and all(i["masked_activation"] >= i["target"] for i in oks), f"{len(oks)} of {len(imgs)} images")
    check("mask records: ratios exist only where the activation has a margin above the baseline",
          all(("retention_rel" in i) == (i["status"] != "no_margin") for i in imgs))
    keep_more = sum(i["retention_rel"] > i["random_shift"]["keep_rel"][0] for i in oks)
    drop_more = sum(i["drop_rel"] > i["random_shift"]["drop_rel"][0] for i in oks)
    check("mask: the optimized region keeps more of the activation than the same region at random places",
          keep_more > len(oks) / 2, f"keeps more in {keep_more}/{len(oks)} images; its removal loses more than a random "
                                    f"region's in {drop_more}/{len(oks)} (reported, not required)")
    check("mask metadata: optimized and rendered resolution, upsampling, smoothing and area budgets are recorded",
          all(mk["optimized_resolution"] == full.mask_res and mk["rendered_resolution"] == S
              and mk["upsampling"] == "bilinear" and mk["smooth_sigma_px"] == full.mask_smooth
              and mk["budgets"] == sorted(full.mask_areas) and "resolution_note" in mk for mk in mks))
    z = np.load(out / mks[0]["raw"])
    check("mask .npz: mask [K, S, S], histories [steps + 1, K], activation of every area budget",
          z["mask"].shape == (9, S, S) and z["act_history"].shape == (full.mask_steps + 1, 9)
          and z["budget_activation"].shape == (9, len(full.mask_areas)))
    ct = pd.read_csv(out / recs[("token", mid)]["controls"]["csv"])
    orig = ct[ct["condition"] == "original"]
    check("controls: the unchanged input reproduces the target activation (rel = 1)",
          np.allclose(orig["rel"].dropna(), 1, atol=1e-4)
          and np.allclose(orig["activation"], recs[("token", mid)]["target"]["activation"], atol=1e-4),
          f"{len(orig)} images, {int(orig['rel'].notna().sum())} with a margin")
    check("occlusion, controls and agreement are stored for every feature",
          all(all(k_ in r_ for k_ in ("occlusion", "controls", "agreement", "smoothgrad", "guided", "gradient"))
              for r_ in recs.values()))

    print("resume")
    n_masks = len(list((out / "feature_mask").glob("*.json")))
    again_t = run(SimpleNamespace(**{**vars(full), "resume": True}), out, net)["timing"]
    check("--resume with the same settings computes nothing again",
          "feature_mask_s" not in again_t and len(list((out / "feature_mask").glob("*.json"))) == n_masks)
    one = {**vars(full), "blocks": [str(mid + 1)], "mode": "token"}
    started = time.time()
    run(SimpleNamespace(**{**one, "resume": True, "mask_res": 28}), out, net)
    new = load(feature_path(out, "token", "none", mid, 123, "pure").with_suffix(".json"))["mask"]
    check("--resume with another setting computes it again and keeps the earlier variant beside it",
          new["optimized_resolution"] == 28 and new["variant"] != recs[("token", mid)]["mask"]["variant"]
          and (out / recs[("token", mid)]["mask"]["sheet"]).exists()
          and (out / new["raw"]).stat().st_mtime >= started - 2, new["variant"])  # written by this run
    quiet = {**one, "smoothgrad": False, "guided": False, "occlusion": False, "controls": False, "maximize": False, "ablation": False}
    run(SimpleNamespace(**{**quiet, "mask_retention": 3.0, "mask_steps": 12}), out, net)
    s3 = load(feature_path(out, "token", "none", mid, 123, "pure").with_suffix(".json"))["mask"]
    check("mask: a target out of reach (300% of the activation) is reported as not_met, with what was reached",
          s3["summary"]["ok"] == 0 and s3["summary"]["not_met"] == 9 - s3["summary"]["no_margin"]
          and (s3["summary"]["not_met"] == 0 or s3["summary"]["not_met_retention_rel"] is not None),
          f"not met {s3['summary']['not_met']}, reached {pct(s3['summary']['not_met_retention_rel'])} of the activation")
    run(SimpleNamespace(**{**quiet, "min_margin": 1e9, "mask_steps": 12}), out, net)
    s4 = load(feature_path(out, "token", "none", mid, 123, "pure").with_suffix(".json"))["mask"]
    check("mask: no margin above the baseline -> no_margin, no mask is fitted and no ratio is given",
          s4["summary"]["no_margin"] == 9 and all("retention_rel" not in i for i in s4["images"])
          and float(np.load(out / s4["raw"])["mask"].max()) == 0 and s4["summary"]["retention_rel"] is None)

    print("activation maximization")
    z0 = torch.randn(2, 3, 64, 64, generator=torch.Generator().manual_seed(1)).to(dev) * 0.3
    same = float((Canvas(z0, "pixel", 1.0).image(S) - Canvas(z0, "fourier", 1.0).image(S)).abs().max())
    check("pixel and Fourier parameterizations start from the same image", same < 1e-4, f"max difference {same:.1e}")
    am_stats = list(st["am"])  # the run above: pixel, global target, noise start
    am_a = {**vars(full), "smoothgrad": False, "guided": False, "feature_mask": False, "occlusion": False, "controls": False,
            "ablation": False}
    for param, tgt, init, scales in (("fourier", "mean", "noise", [224]), ("pixel", "patch", "noise", [224]),
                                     ("fourier", "patch", "gray", [224]), ("fourier", "mean", "noise", [56, 112, 224]),
                                     ("pixel", "mean", "image", [224])):
        am_stats += run(SimpleNamespace(**{**am_a, "am_param": param, "am_target": tgt, "am_init": init,
                                           "am_scales": scales}), out, net)["stats"]["am"]
    grown = [s_ for s_ in am_stats if "_image_" not in s_[0]]
    check("activation maximization raises the activation: pixel and Fourier, global and local target, multi-scale "
          "(also an MLP neuron that starts switched off)",
          len(grown) == 20 and all(v1 > max(v0, 0) for _, v0, v1, _, _ in grown),
          "; ".join(f"{n_}: {v0:.2f} -> {v1:.2f}" for n_, v0, v1, _, _ in grown))
    ams = [load(p) for p in sorted((out / "activation_maximization").glob("*.json"))]
    check("a start from real images is optimized and reported too (no increase is required of it)",
          sum(m_["init"] == "image" for m_ in ams) == 4,
          "; ".join(f"{n_}: {v0:.2f} -> {v1:.2f}" for n_, v0, v1, _, _ in am_stats if "_image_" in n_))
    gelu = [m_ for m_ in ams if "final_objective" in m_ and m_["target"] == "patch"]  # one unit: GELU(input) = output
    check("MLP neurons, local target: the reported value is the activation after GELU (= GELU of the ascended input)",
          len(gelu) > 0 and all(np.allclose(nnf.gelu(torch.tensor(m_["final_objective"])).numpy(),
                                            m_["final_activation"], atol=2e-3) for m_ in gelu),
          f"{len(gelu)} results")
    worst = max(m_["png_difference"] / max(1.0, float(np.abs(m_["final_activation"]).max())) for m_ in ams)
    check("the stored PNG, read back and put through the model, reproduces the reported activation", worst < 0.05,
          f"largest difference {worst:.2%} of the activation (8-bit rounding)")
    ms = [m_ for m_ in ams if len(m_["scales"]) > 1]
    check("multi-scale result is at the input resolution; every result carries its natural reference",
          len(ms) == 4 and all(Image.open(out / m_["final"]).size == (2 * S, S) for m_ in ms)
          and all(m_["natural"]["max"] is not None for m_ in ams))

    print("feature ablation")
    check("inference is back to normal after each ablation (hooks removed)", max(st["restored"]) == 0.0,
          f"largest logit change {max(st['restored']):.1e} over {len(st['restored'])} experiments")
    # an ablation in the middle really goes through the later blocks: equal to running them by hand
    xa, fa = xi[:3], [123]
    y = torch.zeros(3, dtype=torch.long, device=dev)
    zero = torch.zeros(net.dim, device=dev)
    with torch.inference_mode():
        t = net.upto(xa, mid).clone()
        t[:, net.pre:, fa] = 0
        for blk in net.blocks[mid + 1:]:
            t = blk(t)
        by_hand = log_odds(nnf.normalize(m.norm(t)[:, 0], dim=1) @ W.T + B)[:, 0].cpu().numpy()
    lo0, _, lo, _, _ = ablate(net, W, B, "token", mid, [fa, []], xa, y, zero, zero, 64)
    check("mid-block ablation = later blocks recomputed by hand", np.allclose(lo[0, :, 0, 0], by_hand, atol=1e-4),
          f"log-odds {[round(float(v), 3) for v in lo0]} -> {[round(float(v), 3) for v in lo[0, :, 0, 0]]}")
    check("an empty edit leaves the output untouched", np.allclose(lo[1], lo0[:, None, None], atol=1e-5))
    _, _, last, _, _ = ablate(net, W, B, "token", L - 1, [fa], xa, y, zero, zero, 64)
    check("last block: patch-token ablation cannot reach the CLS embedding (drop 0), CLS ablation can",
          np.allclose(last[0, :, 0, 0], lo0, atol=1e-5) and not np.allclose(last[0, :, 1, 0], lo0, atol=1e-5),
          f"patch {np.abs(last[0, :, 0, 0] - lo0).max():.1e}, cls {np.abs(last[0, :, 1, 0] - lo0).max():.3f}")

    print("invariants and outputs")
    check("model weights unchanged, no parameter requires a gradient, head.pt unchanged",
          res["stats"]["weights_unchanged"] and st["weights_unchanged"] and st["no_parameter_requires_grad"]
          and st["head_unchanged"] and fingerprint(net) == fp_before)
    check("embedding of the same images unchanged after all analyses", st["embedding_change"] == 0.0,
          f"{st['embedding_change']:.1e}")
    hooks = sum(len(mod._forward_hooks) + len(mod._forward_pre_hooks) + len(mod._backward_hooks)
                for mod in m.modules())
    check("no hook is left on the model", hooks == 0, f"{hooks} hooks")
    r0_, am0 = recs[("token", mid)], [m_ for m_ in ams if m_["kind"] == "token"][0]
    files = [out / "index.html", out / "summary.csv", out / "mask_summary.csv", out / "am_summary.csv",
             out / "config.json", out / r0_["panel"], out / r0_["raw"], out / r0_["full"],
             out / r0_["gradient"]["sheet"], out / r0_["gradient"]["raw"], out / r0_["smoothgrad"]["sheet"],
             out / r0_["smoothgrad"]["sheet_shared"], out / r0_["smoothgrad"]["raw"], out / r0_["mask"]["sheet"],
             out / r0_["guided"]["sheet"], out / r0_["guided"]["sheet_methods"], out / r0_["guided"]["raw"],
             out / r0_["mask"]["patterns"], out / r0_["mask"]["raw"], out / r0_["mask"]["curve"],
             out / r0_["occlusion"]["raw"], out / r0_["controls"]["csv"], out / r0_["controls"]["sheet"],
             out / r0_["agreement"]["csv"], out / am0["final"], out / am0["curve"], out / am0["raw"],
             out / recs[("mlp", L - 1)]["ablation"]["csv"]]
    missing = [p.relative_to(out).as_posix() for p in files if not (p.exists() and p.stat().st_size > 0)]
    folders = ("raw_gradient", "smoothgrad", "guided_projection", "feature_mask", "extracted_patterns", "activation_maximization",
               "internal_occlusion", "feature_ablation", "comparison")
    check("HTML, CSV, images and raw tensors written; one folder per method",
          not missing and all((out / d_).is_dir() for d_ in folders),
          f"missing {missing}" if missing else f"{len(pd.read_csv(out / 'summary.csv'))} rows in summary.csv, "
          f"{len(pd.read_csv(out / 'mask_summary.csv'))} in mask_summary.csv, {len(pd.read_csv(out / 'am_summary.csv'))} "
          f"in am_summary.csv")
    cfg = load(out / "config.json")
    page = (out / "index.html").read_text(encoding="utf-8")
    check("config.json: checkpoint hashes, image-set signature and the arguments of every run; the page holds the "
          "mask / SmoothGrad / occlusion data",
          all(cfg["checkpoints"].get(k_) for k_ in ("backbone_state_sha1", "head_sha1", "samples_sha1"))
          and cfg["signature"] == sig and all("mask_mode" in r_["args"] for r_ in cfg["runs"])
          and '"sg":{' in page and '"gp":{' in page and '"oc":{' in page and '"mode":"region"' in page, f"{len(cfg['runs'])} runs recorded")
    check("explain_classes.py untouched (same file hash; content_rect / korean_names / log_odds / pick are imported)",
          hashlib.sha1(src.read_bytes()).hexdigest() == sha, sha[:12])
    if old_digest is None:
        check("results of the first version untouched", True, f"{OLD} not present: nothing to compare")
    else:
        check("results of the first version untouched (names, sizes and modification times of every file)",
              tree_digest(OLD) == old_digest, f"{OLD.relative_to(ROOT).as_posix()}: {old_digest[:12]}")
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
    ap.add_argument("--pick", type=int, default=0, metavar="N",
                    help="instead of --features: the N features of every block whose top images stand out most from "
                         "the rest of the set (mean z of the top-K maxima; features tied to a position are left out)")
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
    ap.add_argument("--rank-cache", type=Path, nargs="*", default=[OLD / "cache"],
                    help="folders whose cached rankings may be read (never written) when --out has none")
    ap.add_argument("--resume", action="store_true",
                    help="continue an interrupted ranking pass and skip the features that already have everything "
                         "this run would compute, with these settings")
    ap.add_argument("--fresh", action="store_true", help="ignore the cached rankings and distributions")
    ap.add_argument("--save-every", type=float, default=60, help="seconds between checkpoints of the ranking pass")
    ap.add_argument("--allow-all", action="store_true",
                    help="allow the pixel-space analyses / --maximize / --ablation without --features")
    ap.add_argument("--patch", help="manual target patch 'row,col' (zero-based) for the pixel-space analyses and "
                                    "--am-target patch (default: the patch of each image's maximum)")
    ap.add_argument("--min-margin", type=float, default=0.25,
                    help="ratios to (original - baseline activation) are given only when that margin exceeds this "
                         "many dataset sd of the feature; below it no mask is fitted")

    g = ap.add_argument_group("guided projection")
    g.add_argument("--guided", action="store_true",
                   help="a clear picture of the image parts that drive the target activation, in the style of Guided "
                        "Backprop (the plain gradient is computed and kept beside it)")
    g.add_argument("--guided-shifts", type=int, default=7,
                   help="N: the mean over N x N shifts of the image inside one patch (1 = no shifts: the 14-pixel grid "
                        "shows; 7 = steps of 2 pixels)")

    g = ap.add_argument_group("SmoothGrad / input gradient")
    g.add_argument("--smoothgrad", "--gradient", dest="smoothgrad", action="store_true",
                   help="SmoothGrad of the target activation (the plain gradient is computed and kept beside it)")
    g.add_argument("--raw-gradient", action="store_true", help="only the plain single-image input gradient")
    g.add_argument("--smooth-samples", type=int, default=50, help="noisy copies per image")
    g.add_argument("--smooth-noise", type=float, default=0.05,
                   help="noise sd, pixels in [0, 1] (0.02 .. 0.2 gave the same deletion score on the features tried; "
                        "the larger, the smoother the map and the further from the plain gradient)")
    g.add_argument("--smooth-batch", type=int, default=32,
                   help="noisy copies per backward pass (halved on a CUDA out-of-memory error; no effect on the result)")
    g.add_argument("--grad-views", nargs="+", choices=SG_VIEWS + ("all",), default=["signed"],
                   help="SmoothGrad rows of the panel: signed = signed mean (RGB on gray), abs = |mean| summed over "
                        "RGB, gxi = mean x (input - mean color), pos / neg = its parts, mag = mean of the gradient "
                        "magnitudes (magnitude aggregation). The full-size sheets always hold all of them")
    g.add_argument("--grad-norm", choices=["image", "shared"], default="image",
                   help="panel: every gradient tile on its own scale, or one scale per row (raw and SmoothGrad "
                        "signed rows then share the raw gradient's scale)")

    g = ap.add_argument_group("feature mask optimization")
    g.add_argument("--feature-mask", action="store_true")
    g.add_argument("--mask-mode", choices=["region", "blend"], default="region",
                   help="region = one binary region per area budget of --mask-areas, the smallest sufficient one is "
                        "kept; blend = one mask of free area with a penalty on mean(mask) (tends to fade the whole image)")
    g.add_argument("--mask-areas", type=float, nargs="+", default=[0.01, 0.02, 0.05, 0.1, 0.2, 0.4],
                   help="region: the area budgets (share of the image) tried for every image")
    g.add_argument("--mask-steps", type=int, default=300)
    g.add_argument("--mask-lr", type=float, default=0.05)
    g.add_argument("--mask-retention", type=float, default=0.9, help="share of the activation the mask must keep")
    g.add_argument("--mask-res", type=int, default=56, choices=[28, 56, 112, 224],
                   help="resolution the mask is optimized at (bilinear to 224 for the model)")
    g.add_argument("--mask-multiscale", action="store_true", help="start at 28 x 28 and refine up to --mask-res")
    g.add_argument("--mask-smooth", type=float, default=8.0,
                   help="sigma (input pixels) of the Gaussian every mask passes before it meets the image (0 = off): "
                        "the smallest structure a mask can hold, whatever --mask-res")
    g.add_argument("--mask-baseline", choices=BASELINES, default="mean",
                   help="what replaces masked-out pixels: mean = the letterbox color, blur = the blurred image, gray")
    g.add_argument("--mask-blur-sigma", type=float, default=10, help="sigma (pixels) of the blur baseline / fill")
    g.add_argument("--mask-area", type=float, default=None,
                   help=f"weight of the area term: region = distance to the budget's binary template (default "
                        f"{MASK_WEIGHTS['region'][0]}), blend = mean(mask) (default {MASK_WEIGHTS['blend'][0]})")
    g.add_argument("--mask-tv", type=float, default=None,
                   help=f"weight of the mask's total variation (default: region {MASK_WEIGHTS['region'][1]}, blend "
                        f"{MASK_WEIGHTS['blend'][1]})")
    g.add_argument("--mask-act", type=float, default=20.0, help="weight of the activation shortfall")
    g.add_argument("--mask-hinge", choices=["linear", "squared"], default="linear",
                   help="shortfall penalty: max(target - a, 0) / margin, or its square")
    g.add_argument("--mask-init", type=float, default=3.0, help="initial mask logit (3 -> the mask starts at 0.95)")
    g.add_argument("--mask-random", type=int, default=10, help="random regions of each kind per mask")
    g.add_argument("--mask-other", type=int, default=8, help="random images seen through each mask (outline control)")

    g = ap.add_argument_group("internal feature occlusion / controlled inputs")
    g.add_argument("--occlusion", action="store_true")
    g.add_argument("--occ-window", type=int, default=3, help="occluder size in patches (odd)")
    g.add_argument("--occ-fill", choices=BASELINES, default="mean")
    g.add_argument("--controls", action="store_true",
                   help="letterbox color / boundary blur, shifted content, background or detector box removed")
    g.add_argument("--control-random", type=int, default=10, help="random rectangles of the box's size")

    g = ap.add_argument_group("activation maximization")
    g.add_argument("--maximize", action="store_true")
    g.add_argument("--am-target", choices=["mean", "patch"], default="mean",
                   help="mean = global (mean over the spatial patches); patch = local (one fixed patch: --patch, the "
                        "start image's maximum, or the centre patch)")
    g.add_argument("--am-init", choices=["noise", "gray", "image"], default="noise",
                   help="gray = near-gray (logit sd 0.01); image = start from the top images")
    g.add_argument("--am-param", choices=["pixel", "fourier"], default="pixel")
    g.add_argument("--am-decay", type=float, default=1.0, help="fourier: frequency w is scaled by 1 / w^decay")
    g.add_argument("--am-scales", type=int, nargs="+", default=[224],
                   help="canvas resolutions, coarse to fine (56 112 224 = multi-scale); the steps are split evenly")
    g.add_argument("--am-steps", type=int, default=256)
    g.add_argument("--am-lr", type=float, default=0.05)
    g.add_argument("--am-runs", type=int, default=3, help="independent starts (random seeds / top images)")
    g.add_argument("--am-tv", type=float, default=1.0, help="total-variation weight")
    g.add_argument("--am-l2", type=float, default=0.1, help="weight of mean((image - 0.5)^2)")
    g.add_argument("--am-blur", type=float, default=0.5, help="sigma of the periodic Gaussian blur (0 = off)")
    g.add_argument("--am-blur-every", type=int, default=4)
    g.add_argument("--am-jitter", type=int, default=8, help="random shift per step, pixels (0 = off)")
    g.add_argument("--am-noise", type=float, default=0.3, help="std of the initial noise (logit space)")
    g.add_argument("--am-raw", action="store_true",
                   help="MLP neurons: ascend the GELU output itself (default: the GELU input, so that a neuron "
                        "that starts switched off is not pushed further off). The reported value is the GELU output "
                        "either way")

    g = ap.add_argument_group("feature ablation")
    g.add_argument("--ablation", action="store_true")
    g.add_argument("--ablate-random", type=int, default=20, help="random features (or sets) for the baseline")
    g.add_argument("--ablate-sample", type=int, default=64, help="random images besides the top-K ones (0 = none)")
    g.add_argument("--ablate-joint", action="store_true", help="also ablate all --features of a block together")
    ap.add_argument("--report-only", action="store_true",
                    help="rebuild index.html / summary.csv from the existing results")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    mask_defaults(a)
    if a.selftest:
        selftest(a)
    run(a, a.out)


if __name__ == "__main__":
    main()
