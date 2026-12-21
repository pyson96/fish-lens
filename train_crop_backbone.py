"""
Crop-classifier head for another frozen backbone (default: ResNet-50) on exactly the crops the deployed DINOv2 head
was trained on, and the comparison of the two backbones on identical rows, splits and recipe.

Nothing of the DINOv2 pipeline is written: samples.csv, views.npy and classifier/dinov2_vits14_crop are only read.

Samples   output/classifier_crops/samples.csv as it is (never rebuilt): the rows whose crop is still on the disk.
          Classes and class indices = sorted species of samples.csv = the deployed labels.json (checked).
Views     train_crop_classifier.embed_views(key=...): the same canonical input (fish_crop rule: box + 10%, letterbox
          224, bicubic, ImageNet mean / std) and the same 4 jittered views (row_rng: seeded by the crop path) as the
          DINOv2 cache, so the two backbones see the same pixels.
Model     frozen backbone in eval mode (BatchNorm uses its running statistics, nothing is updated) -> embedding
          -> L2 normalization -> logistic regression (train_crop_classifier.fit: C = 10, class_weight balanced)
          = one Linear layer on the normalized embedding. Final head: canonical view of every row (as head.pt).
Evaluation, the same for both backbones (DINOv2 from its cached views of the same rows)
    E1-E4   the experiments of train_crop_classifier.evaluate; the 5 folds are those of the full samples.csv
            (E0 and the photo head need whole-photo embeddings and are not part of this comparison)
    G5      held-out units: StratifiedGroupKFold(5) over the iNat photos (unit = aquarium group) and the video crops
            (unit = session + video label: numbered takes of one species on one day are one unit). Web photos are in
            training only (the project's rule); screenshots are left out (their footage is unknown, it can be the
            held-out video). Scored on the test rows whose species has training rows in that fold.
    R5      the same rows split at random (frames of one video on both sides): the leaky number, for contrast only
Benchmark   parameters, embedding size, latency (batch 1), throughput, peak GPU memory: normalization + backbone
            + L2 + head in fp32 on a GPU tensor (decoding and letterboxing are the same for both and not timed)

Usage:
    python train_crop_backbone.py                    # resnet50: embed (cached), evaluate, final head, benchmark
    python train_crop_backbone.py --no-eval          # embed + final head only
    python train_crop_backbone.py --c-grid 1 100     # also E1 / G5 with other C values (the recipe's C was chosen
                                                     # for DINOv2); reported apart, the head keeps C = 10
Outputs:
    output/backbones/<key>/classifier_crops/{views.npy, views.json}
    output/classifier/<key>_crop/{head.pt, labels.json, config.json, metrics.json}
    output/<key>_visualization/backbone_comparison/{comparison.json, comparison.txt, per_species.csv,
        confusion_<backbone>_<E1|G5>.csv, confusion_pairs.csv, confusion_G5.png, oof_predictions.csv}
"""

import argparse
import hashlib
import json
import time
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as nnf
from sklearn.metrics import confusion_matrix, f1_score, top_k_accuracy_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

import fish_crop as F
from backbones import BACKBONES, IMAGENET_MEAN, IMAGENET_STD, load_backbone, output_root
from train_crop_classifier import C, JITTER, N_AUG, SEED, embed_views, fit, scores

ROOT = Path(__file__).resolve().parent
BASE = "dinov2_vits14"
WORK = ROOT / "output" / "classifier_crops"
BASE_CLS = ROOT / "output" / "classifier" / "dinov2_vits14_crop"
PROTOCOLS = ("E1", "E2", "E3", "G5", "R5")


# ----------------------------------------------------------------------------------------------- rows and splits

def inat_folds(df: pd.DataFrame) -> np.ndarray:
    """Fold (0-4) of every iNat row, -1 for the others: the StratifiedGroupKFold of train_crop_classifier.evaluate.
    Give it the FULL samples.csv; the assignment then equals the one behind eval.json (fold 0 = the validation
    photos of eval_pipeline.py and explain_features.val_mask)."""
    y = pd.factorize(df["species"], sort=True)[0]
    inat = np.flatnonzero(df["source"] == "inat")
    if not len(inat):
        raise SystemExit("samples.csv holds no iNat photos (train_crop_classifier.py --sites without inat): the folds "
                         "are folds of iNat photos. Train the classifier with inat first.")
    fold = np.full(len(df), -1)
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    for k, (_, te) in enumerate(cv.split(inat, y[inat], df["group"].to_numpy()[inat])):
        fold[inat[te]] = k
    return fold


def load_rows() -> pd.DataFrame:
    """samples.csv + row (its line number), on_disk, y (class index), fold (iNat folds), unit (held-out unit)."""
    df = pd.read_csv(WORK / "samples.csv", low_memory=False)
    df["row"] = np.arange(len(df))
    df["on_disk"] = [(ROOT / p).exists() for p in df["crop_path"]]
    df["y"] = pd.factorize(df["species"], sort=True)[0]
    df["fold"] = inat_folds(df)
    video = (df["source"] == "coex") & (df["kind"] == "video")
    df["unit"] = df["group"].where(~video, df["group"].str.replace(r"_?\d+$", "", regex=True))
    return df


def signature(df: pd.DataFrame, key: str) -> str:
    text = "\n".join(f"{p}|{x0:.2f}|{y0:.2f}|{x1:.2f}|{y1:.2f}" for p, x0, y0, x1, y1 in
                     zip(df["crop_path"], df["cx0"], df["cy0"], df["cx1"], df["cy1"]))
    return hashlib.sha1(f"{key}|{F.CLS_SIZE}|{N_AUG}|{JITTER}|{SEED}|{text}".encode()).hexdigest()[:12]


def backbone_views(df: pd.DataFrame, key: str, device, re_embed: bool) -> np.ndarray:
    """[rows of samples.csv, 1 + N_AUG, dim] float16, L2-normalized; zeros where the crop is no longer on the disk.
    Indexed like the DINOv2 views.npy (by samples.csv line), stored apart under output/backbones/<key>/."""
    d = output_root(ROOT, key) / "classifier_crops"
    f, meta = d / "views.npy", d / "views.json"
    todo = df[df["on_disk"]]
    sig = signature(todo, key)
    if not re_embed and f.exists() and meta.exists() and json.loads(meta.read_text(encoding="utf-8"))["signature"] == sig:
        print(f"{key}: views from the cache ({f.relative_to(ROOT).as_posix()})", flush=True)
        return np.load(f)
    t = time.time()
    emb = embed_views(todo, N_AUG, device, key)
    full = np.zeros((len(df),) + emb.shape[1:], np.float16)
    full[todo["row"].to_numpy()] = emb
    d.mkdir(parents=True, exist_ok=True)
    tmp = d / "views_tmp.npy"
    np.save(tmp, full)
    tmp.replace(f)
    meta.write_text(json.dumps(dict(
        backbone=key, signature=sig, rows=len(df), embedded=len(todo), views=1 + N_AUG, dim=int(emb.shape[2]),
        seconds=round(time.time() - t, 1), index="line number of output/classifier_crops/samples.csv",
        missing="rows whose crop file is gone are all-zero (on_disk = False)",
        at=datetime.now().astimezone().isoformat(timespec="seconds")), indent=1), encoding="utf-8")
    return full


# ----------------------------------------------------------------------------------------------- evaluation

def metric(y, proba, n):
    pred = proba.argmax(1)
    return dict(top1=float((pred == y).mean()),
                top5=float(top_k_accuracy_score(y, proba, k=5, labels=np.arange(n))),
                macro_f1=float(f1_score(y, pred, average="macro", labels=np.unique(y))), n=int(len(y)))


def proba_of(clf, X, n):
    p = np.zeros((len(X), n))
    p[:, clf.classes_] = clf.predict_proba(X)
    return p


def evaluate(df, emb, name, c=C, only=PROTOCOLS):
    """-> (summary, oof {protocol: predicted class of every row, -1 = not tested}, leak {protocol: shared units})."""
    import train_crop_classifier as T
    old_c, T.C = T.C, c  # fit() reads the module constant
    try:
        return _evaluate(df, emb, name, only)
    finally:
        T.C = old_c


def _evaluate(df, emb, name, only):
    n = int(df["y"].max()) + 1
    y, ok, fold = df["y"].to_numpy(), df["on_disk"].to_numpy(), df["fold"].to_numpy()
    src, unit = df["source"].to_numpy(), df["unit"].to_numpy()
    inat, coex = ok & (src == "inat"), ok & (src == "coex")
    V = emb.shape[1]
    canon = emb[:, 0].astype(np.float32)
    allv = lambda idx: (emb[idx].reshape(-1, emb.shape[2]).astype(np.float32), np.repeat(y[idx], V))
    oof = {p: np.full(len(df), -1) for p in only}
    res, leak, t0 = {p: [] for p in only}, {}, time.time()

    def test(p, clf, te):
        pr = proba_of(clf, canon[te], n)
        oof[p][te] = pr.argmax(1)
        res[p].append(metric(y[te], pr, n))

    # E1-E3: iNat test photos, folds by aquarium group (coex crops are never test rows here)
    if {"E1", "E2", "E3"} & set(only):
        for k in range(5):
            tr, te = np.flatnonzero(inat & (fold != k)), np.flatnonzero(inat & (fold == k))
            leak.setdefault("E1-E3", 0)
            leak["E1-E3"] += len(set(unit[tr]) & set(unit[te]))
            if "E1" in only:
                test("E1", fit(canon[tr], y[tr]), te)
            if "E2" in only:
                test("E2", fit(*allv(tr)), te)
            if "E3" in only:
                test("E3", fit(*allv(np.concatenate([tr, np.flatnonzero(coex)]))), te)
            print(f"  {name} fold {k}: " + "  ".join(f"{p} top1 {res[p][-1]['top1']:.3f}" for p in ("E1", "E2", "E3")
                                                        if p in only) + f"  ({time.time() - t0:.0f}s)", flush=True)
    summary = {}
    # E4: trained on every iNat photo, tested on the video crops of the species both sources share
    if "E3" in only:
        shared = sorted(set(df.loc[inat, "species"]) & set(df.loc[coex, "species"]))
        te = np.flatnonzero(coex & df["species"].isin(shared).to_numpy())
        pr = proba_of(fit(*allv(np.flatnonzero(inat))), canon[te], n)
        oof["E4"] = np.full(len(df), -1)
        oof["E4"][te] = pr.argmax(1)
        summary["E4_inat_to_coex"] = dict(metric(y[te], pr, n), species=len(shared))
        print(f"  {name} E4: top1 {summary['E4_inat_to_coex']['top1']:.3f} on {len(te)} coex crops "
              f"({time.time() - t0:.0f}s)", flush=True)

    # G5 / R5: held-out units against a random split of the same rows; canonical view (the deployed head's recipe)
    kind = df["kind"].to_numpy()
    rows = np.flatnonzero(inat | (coex & (kind == "video")))
    web = np.flatnonzero(ok & (src == "web"))
    splits = dict(G5=StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED),
                  R5=StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED))
    for p in ("G5", "R5"):
        if p not in only:
            continue
        skipped, per_src = 0, {"inat": [], "coex": []}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # classes with fewer members than folds
            parts = list(splits[p].split(rows, y[rows], unit[rows]))
        leak[p] = 0
        for k, (tr, te) in enumerate(parts):
            tr, te = rows[tr], rows[te]
            leak[p] += len(set(unit[tr]) & set(unit[te]))
            seen = np.isin(y[te], np.unique(y[tr]))  # a species with one unit cannot be tested when it is held out
            skipped += int((~seen).sum())
            te = te[seen]
            clf = fit(canon[np.concatenate([tr, web])], y[np.concatenate([tr, web])])
            test(p, clf, te)
            for s in per_src:
                m = src[te] == s
                per_src[s].append(float((oof[p][te][m] == y[te][m]).mean()) if m.any() else np.nan)
            print(f"  {name} {p} fold {k}: top1 {res[p][-1]['top1']:.3f} on {len(te)} rows ({time.time() - t0:.0f}s)",
                  flush=True)
        tested = oof[p] >= 0
        summary[p + "_extra"] = dict(
            rows=int(len(rows)), tested=int(tested.sum()), not_testable=skipped,
            species_tested=int(len(np.unique(y[tested]))),
            pooled_top1=float((oof[p][tested] == y[tested]).mean()),
            top1_by_source={s: (float(np.nanmean(v)), float(np.nanstd(v))) for s, v in per_src.items()})
    for p in only:
        summary[p] = {m: (float(np.mean([f[m] for f in res[p]])), float(np.std([f[m] for f in res[p]])))
                      for m in ("top1", "top5", "macro_f1")}
        summary[p]["folds"] = res[p]
    return summary, oof, leak


# ----------------------------------------------------------------------------------------------- benchmark

def fingerprint(model) -> str:
    """Hash of every parameter and buffer (BatchNorm running statistics included)."""
    h = hashlib.sha1()
    for t in model.state_dict().values():
        h.update(t.detach().cpu().numpy().tobytes())
    return h.hexdigest()


@torch.inference_mode()
def benchmark(key, W, B, x01, device, runs=200, batch=64):
    """Normalization + backbone + L2 + head on real crops already on the GPU, fp32. x01 [>= batch, 3, S, S] in [0, 1]."""
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    bb = load_backbone(key, device)
    fp = fingerprint(bb.model)
    mean = torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1)
    W, B = W.to(device), B.to(device)
    weights = torch.cuda.memory_allocated() - base

    def run(x):
        return nnf.normalize(bb.model((x - mean) / std).float(), dim=1) @ W.T + B

    def timed(x, n):
        out = []
        for _ in range(n):
            torch.cuda.synchronize()
            t = time.perf_counter()
            run(x)
            torch.cuda.synchronize()
            out.append(time.perf_counter() - t)
        return np.array(out)

    timed(x01[:1], 30)
    torch.cuda.reset_peak_memory_stats()
    one = timed(x01[:1], runs)
    peak1 = torch.cuda.max_memory_allocated() - base
    timed(x01[:batch], 5)
    torch.cuda.reset_peak_memory_stats()
    many = timed(x01[:batch], 30)
    peak = torch.cuda.max_memory_allocated() - base
    pred = run(x01[:batch]).argmax(1).cpu().numpy()
    res = dict(
        backbone=key, label=BACKBONES[key]["label"], precision="fp32", gpu=torch.cuda.get_device_name(0),
        backbone_parameters=int(sum(p.numel() for p in bb.model.parameters())),
        head_parameters=int(W.numel() + B.numel()), embedding_dim=int(bb.dim),
        latency_ms_batch1=dict(median=float(np.median(one) * 1e3), p95=float(np.quantile(one, 0.95) * 1e3),
                               mean=float(one.mean() * 1e3), runs=runs),
        throughput_img_s=dict(batch=batch, value=float(batch / np.median(many)), batches=30),
        gpu_memory_mb=dict(weights=round(weights / 2 ** 20, 1), peak_batch1=round(peak1 / 2 ** 20, 1),
                           **{f"peak_batch{batch}": round(peak / 2 ** 20, 1)}),
        frozen=dict(no_parameter_requires_grad=not any(p.requires_grad for p in bb.model.parameters()),
                    every_module_in_eval_mode=not any(m.training for m in bb.model.modules()),
                    state_unchanged_after_inference=fingerprint(bb.model) == fp, state_sha1=fp))
    del bb
    torch.cuda.empty_cache()
    return res, pred


# ----------------------------------------------------------------------------------------------- outputs

def korean_names():
    from explain_classes import korean_names as kn
    return kn()


def write_comparison(out, df, keys, summ, oof, bench, grid):
    names = korean_names()
    species = sorted(df["species"].unique())
    y = df["y"].to_numpy()
    n = len(species)
    fam = df.drop_duplicates("species").set_index("species")["family"]
    per = pd.DataFrame(dict(index=np.arange(n), species=species, korean=[names.get(s, "") for s in species],
                            family=[fam[s] if isinstance(fam[s], str) else "" for s in species],
                            crops=np.bincount(y[df["on_disk"].to_numpy()], minlength=n),
                            units=df[df["on_disk"]].groupby("y")["unit"].nunique().reindex(range(n), fill_value=0).to_numpy()))
    pairs = []
    for p in ("E1", "G5"):
        for k in keys:
            if p not in oof[k]:
                continue
            t = oof[k][p] >= 0
            cm = confusion_matrix(y[t], oof[k][p][t], labels=np.arange(n))
            pd.DataFrame(cm, index=species, columns=species).to_csv(out / f"confusion_{k}_{p}.csv", encoding="utf-8-sig")
            tot = cm.sum(1)
            per[f"n_{p}"] = tot
            per[f"acc_{p}_{k}"] = np.where(tot > 0, cm.diagonal() / np.maximum(tot, 1), np.nan)
            off = cm.copy()
            np.fill_diagonal(off, 0)
            for i, j in zip(*np.nonzero(off)):
                pairs.append(dict(protocol=p, backbone=k, true=species[i], pred=species[j], count=int(off[i, j]),
                                  true_rows=int(tot[i]), rate=off[i, j] / tot[i],
                                  true_korean=names.get(species[i], ""), pred_korean=names.get(species[j], ""),
                                  same_family=bool(fam[species[i]] == fam[species[j]])))
    per.round(4).to_csv(out / "per_species.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(pairs).sort_values(["protocol", "backbone", "count"], ascending=[True, True, False]).round(4) \
        .to_csv(out / "confusion_pairs.csv", index=False, encoding="utf-8-sig")
    cols = dict(row=df["row"], crop_path=df["crop_path"], species=df["species"], source=df["source"], group=df["group"],
                unit=df["unit"], fold=df["fold"], y=y)
    for k in keys:
        for p, v in oof[k].items():
            cols[f"{p}_{k}"] = v
    pd.DataFrame(cols).to_csv(out / "oof_predictions.csv", index=False, encoding="utf-8-sig")

    if all("G5" in oof[k] for k in keys):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, len(keys), figsize=(7 * len(keys), 7), dpi=130)
        for ax, k in zip(np.atleast_1d(axes), keys):
            t = oof[k]["G5"] >= 0
            cm = confusion_matrix(y[t], oof[k]["G5"][t], labels=np.arange(n)).astype(float)
            ax.imshow(np.sqrt(cm / np.maximum(cm.sum(1, keepdims=True), 1)), cmap="magma", vmin=0, vmax=1)
            ax.set_title(f"{BACKBONES[k]['label']} - G5 held-out units\nrow-normalized (sqrt scale), "
                         f"top-1 {(oof[k]['G5'][t] == y[t]).mean():.3f}", fontsize=10)
            ax.set_xlabel("predicted class index")
            ax.set_ylabel("true class index")
        fig.tight_layout()
        fig.savefig(out / "confusion_G5.png")
        plt.close(fig)

    lab = {k: BACKBONES[k]["label"] for k in keys}
    lines = ["Crop classifier on frozen backbones: same rows, same splits, same recipe (logistic regression C=10, "
             "balanced, L2-normalized embedding)", "",
             f"rows on the disk {int(df['on_disk'].sum())} of {len(df)} | classes {n}", ""]
    rows = [("E1", "E1 iNat 5 folds by aquarium, canonical crop"), ("E2", "E2 + 4 jittered views in training"),
            ("E3", "E3 + every coex crop in training"), ("G5", "G5 held-out units (iNat + coex video)"),
            ("R5", "R5 the same rows split at random (leaky)")]
    lines.append(f"{'experiment':46s}{'backbone':26s}top1           top5           macro-F1")
    for p, text in rows:
        for k in keys:
            if p in summ[k]:
                s = summ[k][p]
                lines.append(f"{text:46s}{lab[k]:26s}" + "  ".join(f"{s[m][0]:.3f} ± {s[m][1]:.3f}"
                                                                   for m in ("top1", "top5", "macro_f1")))
    for k in keys:
        if "E4_inat_to_coex" in summ[k]:
            e = summ[k]["E4_inat_to_coex"]
            lines.append(f"{'E4 trained on iNat, tested on coex video crops':46s}{lab[k]:26s}{e['top1']:.3f}"
                         f"          {e['top5']:.3f}          {e['macro_f1']:.3f}   ({e['n']} crops, {e['species']} species)")
    for p in ("G5", "R5"):
        for k in keys:
            if p + "_extra" in summ[k]:
                e = summ[k][p + "_extra"]
                lines.append(f"{p} {lab[k]}: tested {e['tested']} of {e['rows']} rows, {e['species_tested']} species "
                             f"(not testable: {e['not_testable']} rows of single-unit species) | top1 iNat "
                             f"{e['top1_by_source']['inat'][0]:.3f}, coex video {e['top1_by_source']['coex'][0]:.3f}")
    if grid:
        lines += ["", "other C (the head keeps C=10):"]
        for (k, c), s in grid.items():
            lines.append(f"  {lab[k]:26s} C={c:<7g}" + "  ".join(f"{p} top1 {s[p]['top1'][0]:.3f} top5 {s[p]['top5'][0]:.3f}"
                                                                 for p in s if p in PROTOCOLS))
    if bench:
        lines += ["", f"{'backbone':26s}{'parameters':>12s}{'head':>9s}{'dim':>6s}{'ms / image':>12s}{'p95':>7s}"
                      f"{'img / s':>9s}{'weights MB':>12s}{'peak MB b1':>12s}{'peak MB b64':>13s}"]
        for k in keys:
            b = bench[k]
            m = b["gpu_memory_mb"]
            lines.append(f"{lab[k]:26s}{b['backbone_parameters']:>12,d}{b['head_parameters']:>9,d}{b['embedding_dim']:>6d}"
                         f"{b['latency_ms_batch1']['median']:>12.2f}{b['latency_ms_batch1']['p95']:>7.2f}"
                         f"{b['throughput_img_s']['value']:>9.0f}{m['weights']:>12.1f}{m['peak_batch1']:>12.1f}"
                         f"{m['peak_batch64']:>13.1f}")
        lines.append(f"  ({bench[keys[0]]['gpu']}, fp32, input already on the GPU; batch 64 for img / s)")
    text = "\n".join(lines)
    print("\n" + text)
    (out / "comparison.txt").write_text(text + "\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backbone", choices=[k for k in BACKBONES if k != BASE], default="resnet50")
    ap.add_argument("--no-eval", action="store_true")
    ap.add_argument("--no-benchmark", action="store_true")
    ap.add_argument("--re-embed", action="store_true")
    ap.add_argument("--c-grid", type=float, nargs="*", default=[], help="other C values for E1 / G5 (reported apart)")
    a = ap.parse_args()
    key = a.backbone
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_cls = ROOT / "output" / "classifier" / f"{key}_crop"
    out_cmp = ROOT / "output" / f"{key}_visualization" / "backbone_comparison"
    out_cls.mkdir(parents=True, exist_ok=True)
    out_cmp.mkdir(parents=True, exist_ok=True)
    guard = {p: p.stat().st_mtime_ns for p in (WORK / "samples.csv", WORK / "views.npy", BASE_CLS / "head.pt",
                                              BASE_CLS / "labels.json", BASE_CLS / "config.json")}

    df = load_rows()
    ok = df["on_disk"].to_numpy()
    species = sorted(df["species"].unique())
    base_labels = json.loads((BASE_CLS / "labels.json").read_text(encoding="utf-8"))
    if [x["species"] for x in base_labels] != species:
        raise SystemExit("samples.csv and dinov2_vits14_crop/labels.json name different classes")
    y = df["y"].to_numpy()
    if len(np.unique(y[ok])) != len(species):
        raise SystemExit("a class has no crop left on the disk")
    print(f"samples.csv: {len(df)} rows, {int(ok.sum())} on the disk, {len(species)} classes", flush=True)

    views = {key: backbone_views(df, key, device, a.re_embed)}
    base = np.load(WORK / "views.npy")
    if base.shape[:2] != views[key].shape[:2]:
        raise SystemExit(f"views.npy {base.shape} does not belong to samples.csv ({len(df)} rows)")
    views[BASE] = base
    keys = [BASE, key]
    norms = np.linalg.norm(views[key][ok, 0].astype(np.float32), axis=1)
    print(f"{key}: embedding dim {views[key].shape[2]}, L2 norm of the stored canonical views "
          f"{norms.min():.4f}..{norms.max():.4f}", flush=True)

    # final heads first (the evaluation below takes much longer): canonical view of every row on the disk, the recipe
    # of head.pt. The DINOv2 one is fit only to be benchmarked on the same rows - it is not saved; the deployed
    # head.pt stays as it is.
    heads = {}
    for k in keys:
        clf = fit(views[k][ok, 0].astype(np.float32), y[ok])
        if not np.array_equal(clf.classes_, np.arange(len(species))):
            raise SystemExit("the fitted head does not have every class")
        heads[k] = (torch.from_numpy(clf.coef_).float(), torch.from_numpy(clf.intercept_).float())
        acc = float((clf.predict(views[k][ok, 0].astype(np.float32)) == y[ok]).mean())
        print(f"{k}: final head fitted on {int(ok.sum())} rows, training accuracy {acc:.4f}", flush=True)
        if k == key:
            train_acc = acc
    W, B = heads[key]
    head = torch.nn.Linear(W.shape[1], W.shape[0])
    with torch.no_grad():
        head.weight.copy_(W)
        head.bias.copy_(B)
    torch.save(head.state_dict(), out_cls / "head.pt")
    counts = np.bincount(y[ok], minlength=len(species))
    labels = [dict(x, train_crops=int(counts[x["index"]]),
                   sources=sorted(df.loc[ok & (y == x["index"]), "source"].unique().tolist())) for x in base_labels]
    (out_cls / "labels.json").write_text(json.dumps(labels, indent=2, ensure_ascii=False), encoding="utf-8")

    bench = {}
    if not a.no_benchmark and device.type == "cuda":
        pos = np.random.default_rng(SEED).choice(np.flatnonzero(ok), 64, replace=False)
        x01 = torch.from_numpy(np.stack([F.to_array(F.classifier_input(
            F.load_rgb(ROOT / r.crop_path), [r.cx0, r.cy0, r.cx1, r.cy1])) for r in df.iloc[pos].itertuples()])).to(device)
        for k in keys:
            bench[k], pred = benchmark(k, *heads[k], x01, device)
            cached = (views[k][pos, 0].astype(np.float32) @ heads[k][0].numpy().T + heads[k][1].numpy()).argmax(1)
            bench[k]["live_prediction_equals_cached_embedding"] = float((pred == cached).mean())
            print(f"{k}: benchmark done, live prediction = cached-view prediction on "
                  f"{bench[k]['live_prediction_equals_cached_embedding']:.1%} of {len(pos)} crops", flush=True)

    summ, oof, leak, grid = {}, {}, {}, {}
    if not a.no_eval:
        for k in keys:
            summ[k], oof[k], leak[k] = evaluate(df, views[k], k)
        for c in a.c_grid:
            for k in keys:
                grid[(k, c)], _, _ = evaluate(df, views[k], f"{k} C={c:g}", c=c, only=("E1", "G5"))
        ref = json.loads((WORK / "eval.json").read_text(encoding="utf-8"))["summary"]
        same = {p: (summ[BASE][p]["top1"][0], ref[q]["top1"][0]) for p, q in
                (("E1", "E1_crop"), ("E2", "E2_crop_jitter"), ("E3", "E3_crop_jitter_plus_coex"))}
        print("DINOv2 here vs output/classifier_crops/eval.json (top1): " +
              ", ".join(f"{p} {v[0]:.4f} / {v[1]:.4f}" for p, v in same.items()), flush=True)

    spec = BACKBONES[key]
    config = {
        "backbone": {"key": key, "label": spec["label"], "source": spec["source"],
                     "torchvision": list(spec["torchvision"]) if "torchvision" in spec else None},
        "embedding_dim": int(W.shape[1]), "num_classes": len(species),
        "input": {"crop (head.pt)": "fish_crop.classifier_input(photo, box): box expanded by 10% per side (clamped), "
                                    "letterboxed to 224x224 with the ImageNet-mean color, bicubic; then ImageNet "
                                    "mean / std (the same input as dinov2_vits14_crop/head.pt)"},
        "backbone_state": "frozen, eval mode (BatchNorm running statistics are used and never updated)",
        "embedding_postprocess": "L2-normalize, then head; probabilities = softmax(logits)",
        "training": {"crops": int(ok.sum()), "rows_of_samples_csv": int(len(df)), "views_used": "canonical only",
                     "C": C, "class_weight": "balanced", "solver": "sklearn LogisticRegression (lbfgs), max_iter 3000",
                     "training_accuracy": train_acc,
                     "sources": df[ok].groupby("source").agg(crops=("species", "size"), species=("species", "nunique"),
                                                             groups=("group", "nunique")).reset_index().to_dict("records")},
        "note": "no photo head (head_full.pt): this head exists for the comparison with dinov2_vits14_crop/head.pt and "
                "for explain_resnet_features.py; it is not exported to the app",
        "trained_at": datetime.now().astimezone().isoformat(timespec="seconds"),
    }
    (out_cls / "config.json").write_text(json.dumps(config, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    untouched = all(p.stat().st_mtime_ns == t for p, t in guard.items())
    metrics = {"backbone": key, "rows": int(ok.sum()), "classes": len(species),
               "evaluation": summ.get(key), "evaluation_baseline_same_rows": summ.get(BASE),
               "c_grid": {f"{k}|C={c:g}": v for (k, c), v in grid.items()},
               "units_on_both_sides_of_a_split": leak.get(key),
               "benchmark": bench.get(key), "benchmark_baseline": bench.get(BASE),
               "dinov2_files_untouched": untouched,
               "at": datetime.now().astimezone().isoformat(timespec="seconds")}
    (out_cls / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False, default=float), encoding="utf-8")
    if summ:
        (out_cmp / "comparison.json").write_text(json.dumps(
            dict(backbones=keys, rows=int(ok.sum()), classes=len(species), summary=summ, leak=leak, benchmark=bench,
                 c_grid={f"{k}|C={c:g}": v for (k, c), v in grid.items()},
                 protocols=dict(E1="iNat photos, 5 folds by aquarium group, canonical crop",
                                E2="E1 + 4 jittered views of the training crops",
                                E3="E2 + every coex crop (5 views) in training",
                                E4="trained on all iNat photos (5 views), tested on coex video crops of shared species",
                                G5="held-out units over iNat + coex video crops, web in training, no screenshots",
                                R5="the rows of G5 split at random: frames of one video on both sides (leaky)")),
            indent=1, ensure_ascii=False, default=float), encoding="utf-8")
        write_comparison(out_cmp, df, keys, summ, oof, bench, grid)
    print(f"\nsaved {out_cls.relative_to(ROOT).as_posix()}/head.pt ({len(species)} classes, dim {W.shape[1]}) | "
          f"DINOv2 files untouched: {untouched}")
    if not untouched:
        raise SystemExit("a DINOv2 file changed while this script ran")


if __name__ == "__main__":
    main()
