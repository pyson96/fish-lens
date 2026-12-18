"""
Mine many more training crops from a session's videos with the trained models.

extract_frames.py keeps at most ~60 diverse crops per video (OWLv2 + tracklet verdicts). This script samples the
video densely and lets the trained pipeline confirm the target species box by box:
    frames @ --fps -> on-device detector (output/detector/dinov2_vits14_336) -> every box
    -> crop classifier (output/classifier/dinov2_vits14_crop, crop head) -> keep if p(label species) >= --min-p
    -> quality (not small / truncated / blurry) -> near-duplicate removal (DINOv2 cosine >= --dedup)
    -> dataset/<site>/frames/<Species>/<prefix>_f<frame>_t<90000+i>.jpg (site of the session: data_sites.py) (extract_frames' name format and
       box + 20% margin) + manifest.csv rows (verdict 'mined', selected), so train_crop_classifier.py,
       review_frames.py and normalize_frames.py treat them like any other video crop.
Species the classifier does not know cannot be confirmed and are skipped (their extract_frames crops stay).
--others P also keeps the video's OTHER fish (tank-mates, mixed tanks): a box whose top-1 species is not the label,
has p >= P and already has a frames/ folder is saved to that species' folder (normalize_frames.py then renames it
to the moved-crop format <session>_<Species>_m<k>_...). Videos labelled single_species=mixed (several species
filmed together, the label is only the main one) get their crops this way.
Run extract_frames.py on the session first (it writes the video meta and manifest this script extends).
Re-running replaces the previous mined crops of the processed videos; extract_frames.py re-runs leave them alone.

Usage:
    python mine_frames.py --session 261119
    python mine_frames.py --session 261119 --only Hippocampus_whitei.mp4 --min-p 0.8 --dry-run
    python mine_frames.py --session 261201 --others 0.9 --fps 10
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image
from tqdm import tqdm

import data_sites as S
import fish_crop as F
from extract_frames import (CROP_PAD, DATA, EDGE_PX, MIN_SIDE, MINED, ROOT, crop_prefixes, farthest_point,
                            iter_frames, pad_box, same_taxon, sharpness, slug, species_dir)
from predict import DEFAULT_CLASSIFIER, Detector, embed, load_classifier

BLUR_REL = 0.4   # crop sharpness < BLUR_REL * median of the video's confirmed crops -> blurry
MINED_TRACK = 90000  # mined crops are named like extract_frames crops, track id MINED_TRACK + box index in the frame


def iou_one(b, others):
    if not len(others):
        return np.zeros(0)
    o = np.asarray(others, dtype=np.float64)
    iw = np.clip(np.minimum(b[2], o[:, 2]) - np.maximum(b[0], o[:, 0]), 0, None)
    ih = np.clip(np.minimum(b[3], o[:, 3]) - np.maximum(b[1], o[:, 1]), 0, None)
    inter = iw * ih
    return inter / ((b[2] - b[0]) * (b[3] - b[1]) + (o[:, 2] - o[:, 0]) * (o[:, 3] - o[:, 1]) - inter + 1e-9)


class Pipeline:
    def __init__(self, device, det_thr=None):
        from train_crop_classifier import NORM
        self.norm, self.device = NORM, device
        self.bb, self.head, self.labels = load_classifier(DEFAULT_CLASSIFIER, device)
        self.det = Detector(self.bb.model, device)
        self.det_thr = self.det.threshold if det_thr is None else det_thr
        self.species = [l["species"] for l in self.labels]

    @torch.inference_mode()
    def detect(self, imgs):
        """-> per image: boxes [n, 4] in image pixels, scores [n]"""
        lbs = [F.letterbox(im, F.DET_SIZE) for im in imgs]
        x = torch.from_numpy(np.stack([F.to_array(lb) for lb, _, _ in lbs])).to(self.device)
        boxes, scores = self.det.model(x)
        boxes, scores = boxes.float().cpu().numpy(), scores.float().cpu().numpy()
        out = []
        for im, (_, s, (ox, oy)), b, sc in zip(imgs, lbs, boxes, scores):
            k = sc >= self.det_thr
            w, h = im.size
            out.append((np.clip((b[k] - np.array([ox, oy, ox, oy])) / s, 0, [w, h, w, h]), sc[k]))
        return out

    @torch.inference_mode()
    def classify(self, crops):
        """letterboxed classifier inputs -> (L2-normalized embeddings, softmax probabilities)"""
        embs, probs = [], []
        for i in range(0, len(crops), 64):
            e = embed(self.bb, torch.stack([self.norm(c) for c in crops[i:i + 64]]), self.device)
            embs.append(e.cpu().numpy())
            probs.append(torch.softmax(self.head(e), dim=1).cpu().numpy())
        return np.concatenate(embs), np.concatenate(probs)


def candidates(path: Path, label: str, pipe: Pipeline, fps_out: float, a, others_ok=frozenset()):
    """Every detector box of the sampled frames that the classifier confirms as `label` (column target = label),
    plus, with --others, boxes it confidently gives to another species of `others_ok` (target = that species)."""
    cap = cv2.VideoCapture(str(path))
    fps, n_frames = cap.get(cv2.CAP_PROP_FPS) or 30.0, int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    step = max(1, round(fps / fps_out))
    ok_idx = [i for i, s in enumerate(pipe.species) if same_taxon(s, label)]
    li = pipe.species.index(label)
    rows, embs, stats = [], [], dict(sampled=0, boxes=0, quality=0, confirmed=0)
    batch = []

    def flush():
        imgs = [b[1] for b in batch]
        crops, meta = [], []
        for (fi, im, bgr), (bx, sc) in zip(batch, pipe.detect(imgs)):
            w, h = im.size
            stats["boxes"] += len(bx)
            for b, s in zip(bx, sc):
                x0, y0, x1, y1 = b
                if min(x1 - x0, y1 - y0) < a.min_side:
                    continue
                if not a.allow_edge and (x0 <= EDGE_PX or y0 <= EDGE_PX or x1 >= w - EDGE_PX or y1 >= h - EDGE_PX):
                    continue
                stats["quality"] += 1
                crops.append(F.classifier_input(im, b))
                ix = [int(v) for v in b]
                meta.append(dict(frame=fi, x0=float(x0), y0=float(y0), x1=float(x1), y1=float(y1), score=float(s),
                                 sharp=sharpness(bgr[ix[1]:max(ix[3], ix[1] + 1), ix[0]:max(ix[2], ix[0] + 1)])))
        if crops:
            e, p = pipe.classify(crops)
            p_ok = p[:, ok_idx].sum(1)
            top = p.argmax(1)
            for m, ei, pi, ti, pl, pt in zip(meta, e, p_ok, top, p[:, li], p.max(1)):
                if pi >= a.min_p:
                    rows.append(dict(m, p=float(pl), p_taxon=float(pi), cls_top=pipe.species[ti], target=label))
                elif a.others and pt >= a.others and pipe.species[ti] in others_ok:
                    rows.append(dict(m, p=float(pt), p_taxon=float(pt), cls_top=pipe.species[ti], target=pipe.species[ti]))
                else:
                    continue
                embs.append(ei.astype(np.float16))
        batch.clear()

    for fi, bgr in tqdm(iter_frames(path, step), total=n_frames // step, desc=path.stem[:28], leave=False):
        stats["sampled"] += 1
        batch.append((fi, Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)), bgr))
        if len(batch) == a.batch:
            flush()
    if batch:
        flush()
    stats["confirmed"] = len(rows)
    df = pd.DataFrame(rows, columns=["frame", "x0", "y0", "x1", "y1", "score", "sharp", "p", "p_taxon", "cls_top", "target"])
    return df, (np.stack(embs).astype(np.float32) if embs else np.zeros((0, pipe.bb.dim), np.float32)), fps, stats


def select(df, emb, existing, a):
    """Drop blurry crops and boxes extract_frames already saved, then near-duplicates (best first)."""
    if not len(df):
        return np.array([], int), {}
    sharp, tgt = df["sharp"].to_numpy(), df["target"].to_numpy()
    keep = np.zeros(len(df), bool)
    for idx in df.groupby("target").indices.values():  # blur is relative to the same species' crops
        keep[idx] = sharp[idx] >= BLUR_REL * np.median(sharp[idx])
    n_sharp = int(keep.sum())
    for i in np.flatnonzero(keep):
        ex = existing.get(int(df.at[i, "frame"]), [])
        if len(ex) and iou_one(df.loc[i, ["x0", "y0", "x1", "y1"]].to_numpy(float), ex).max() > 0.5:
            keep[i] = False
    order = np.flatnonzero(keep)
    order = order[np.argsort(-(df["p_taxon"].to_numpy()[order] * df["score"].to_numpy()[order]))]
    by_target = {}
    for i in order:
        got = by_target.setdefault(tgt[i], [])
        if not got or (emb[got] @ emb[i]).max() < a.dedup:
            got.append(i)
    sel = []
    for got in by_target.values():
        got = np.array(got, int)
        if a.max_per_video and len(got) > a.max_per_video:
            got = got[farthest_point(emb[got], a.max_per_video)]
        sel += got.tolist()
    return np.sort(np.array(sel, int)), dict(sharp=n_sharp, new=int(len(order)), selected=len(sel))


def write_crops(path: Path, df: pd.DataFrame, sel, prefix: str, a):
    dests = {}
    by_frame = {}
    for i in sel:
        by_frame.setdefault(int(df.at[i, "frame"]), []).append(i)
    for fi, bgr in iter_frames(path, 1, wanted=set(by_frame)):
        h, w = bgr.shape[:2]
        for j, i in enumerate(by_frame[fi]):
            b = pad_box(df.loc[i, ["x0", "y0", "x1", "y1"]].tolist(), w, h, CROP_PAD)
            crop = bgr[b[1]:b[3], b[0]:b[2]]
            s = min(1.0, a.max_side / max(crop.shape[:2]))
            if s < 1:
                crop = cv2.resize(crop, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
            p = a.frames / species_dir(df.at[i, "target"]) / f"{prefix}_f{fi:06d}_t{MINED_TRACK + j}.jpg"
            p.parent.mkdir(parents=True, exist_ok=True)
            cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tofile(str(p))
            dests[i] = str(p.relative_to(ROOT))
    return dests


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--session", required=True)
    ap.add_argument("--only", nargs="*", help="process only these video files")
    ap.add_argument("--fps", type=float, default=6.0, help="frames sampled per second of video")
    ap.add_argument("--min-p", type=float, default=0.7, help="classifier probability of the label species (genus for 'sp.')")
    ap.add_argument("--others", type=float, default=0.0,
                    help="also keep other species' boxes with top-1 probability >= this (0 = label species only)")
    ap.add_argument("--det-thr", type=float, help="detector score threshold (default: the detector's own)")
    ap.add_argument("--dedup", type=float, default=0.95, help="drop a crop this similar (cosine) to a kept one")
    ap.add_argument("--max-per-video", type=int, default=0, help="0 = no cap")
    ap.add_argument("--min-side", type=int, default=MIN_SIDE)
    ap.add_argument("--allow-edge", action="store_true", help="keep boxes touching the frame border")
    ap.add_argument("--max-side", type=int, default=1024)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--dry-run", action="store_true", help="count only, write nothing")
    a = ap.parse_args()

    all_labels = S.read_labels()
    site = S.aquarium_site(a.session, all_labels)
    frames = a.frames = S.frames_dir(site)
    out = S.session_out(a.session)
    vdir = S.video_dir(site, a.session)
    if not (out / "manifest.csv").exists():
        raise SystemExit(f"{out / 'manifest.csv'} missing: run extract_frames.py --session {a.session} first")
    session_labels = all_labels[(all_labels["session"] == a.session) & (all_labels["species"] != "")]
    prefixes = crop_prefixes(session_labels)
    labels = session_labels[session_labels["file"].isin(a.only)] if a.only else session_labels
    man = pd.read_csv(out / "manifest.csv", keep_default_na=False, low_memory=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pipe = Pipeline(device, a.det_thr)
    # --others: only species that already have a frames/ folder (filmed at this aquarium)
    others_ok = {s for s in pipe.species if (frames / species_dir(s)).is_dir()} if a.others else set()
    report, new_rows, done = [], [], set()
    for r in tqdm(list(labels.itertuples()), desc="videos"):
        stem = Path(r.file).stem
        vid = f"{a.session}_{slug(stem)}"
        base = dict(file=r.file, species=r.species)
        if r.group == "coral":
            report.append(dict(base, note="scene mode (coral): skipped"))
            continue
        if not any(same_taxon(s, r.species) for s in pipe.species):
            report.append(dict(base, note="not a classifier species: skipped"))
            continue
        if not (out / "cache" / f"{stem}.json").exists():
            report.append(dict(base, note="no extract_frames cache: skipped"))
            continue
        ex = man[(man["video_id"] == vid) & (man["verdict"] != MINED) & (man["selected"].astype(str) == "True")]
        existing = {}
        for e in ex.itertuples():
            existing.setdefault(int(e.frame), []).append([float(e.x0), float(e.y0), float(e.x1), float(e.y1)])
        df, emb, fps, st = candidates(vdir / r.file, r.species, pipe, a.fps, a,
                                      {s for s in others_ok if not same_taxon(s, r.species)})
        sel, st2 = select(df, emb, existing, a)
        own = df["target"].to_numpy()[sel] == r.species if len(sel) else np.zeros(0, bool)
        other = pd.Series(df["target"].to_numpy()[sel][~own]).value_counts() if len(sel) else pd.Series(dtype=int)
        report.append(dict(base, sampled=st["sampled"], boxes=st["boxes"], ok_size=st["quality"],
                           confirmed=st["confirmed"], sharp=st2.get("sharp", 0), not_in_extract=st2.get("new", 0),
                           mined=int(own.sum()), others=int((~own).sum()), extract_frames=len(ex),
                           other_species="; ".join(f"{s} {n}" for s, n in other.items()),
                           p_med=round(float(df["p_taxon"].iloc[sel].median()), 3) if len(sel) else np.nan))
        if a.dry_run:
            continue
        # replace this video's previous mined crops
        old = man[(man["video_id"] == vid) & (man["verdict"] == MINED)]
        for d in old["dest"]:
            (ROOT / d).unlink(missing_ok=True)
        done.add(vid)
        if not len(sel):
            continue
        dests = write_crops(vdir / r.file, df, sel, prefixes[vid], a)
        m = df.iloc[sel].copy()
        m["dest"] = [dests.get(i, "") for i in sel]
        m = m[m["dest"] != ""]
        m.insert(0, "video_id", vid)
        m.insert(1, "species", m.pop("target"))
        m.insert(2, "t_sec", (m["frame"] / fps).round(2))
        m["fish_area"], m["overlap"], m["flags"], m["track"] = 0.0, 0.0, "", -1
        m["verdict"], m["selected"], m["human"] = MINED, True, ""
        m["reason"] = [f"p={p:.2f} top={t}" for p, t in zip(m["p"], m["cls_top"])]
        new_rows.append(m.drop(columns=["p", "p_taxon", "cls_top"]))

    rep = pd.DataFrame(report)
    pd.set_option("display.width", 250)
    print(rep.to_string(index=False))
    if "mined" in rep:
        print(f"\nmined crops: {int(rep['mined'].fillna(0).sum())} + {int(rep['others'].fillna(0).sum())} of other species "
              f"(extract_frames already had {int(rep['extract_frames'].fillna(0).sum())} for these videos)")
    if a.dry_run:
        return
    man = man[~(man["video_id"].isin(done) & (man["verdict"] == MINED))]
    man = pd.concat([man] + new_rows, ignore_index=True)
    man.to_csv(out / "manifest.csv", index=False, encoding="utf-8")
    rep.to_csv(out / "mined.csv", index=False, encoding="utf-8")
    print(f"manifest: {out / 'manifest.csv'} | report: {out / 'mined.csv'}")


if __name__ == "__main__":
    main()
