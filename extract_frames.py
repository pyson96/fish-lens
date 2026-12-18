"""
Extract diverse, clean training crops from aquarium videos (one labelled species per video).

Pass 1 (cached per video, GPU):
    decode @ --fps -> skip static frames -> OWLv2 open-vocabulary detection (query by group)
    -> per-crop quality flags -> DINOv2 ViT-S/14 embedding + classifier probabilities
    -> tracker (embedding + IoU, Hungarian) -> tracklets
Pass 2 (fast, re-runnable with other thresholds):
    tracklet verdict = keep / review / reject from
      (a) the video's main cluster (agglomerative clustering of tracklet embeddings, weighted by length)
      (b) prototypes of the OTHER species' main clusters across all videos
      (c) the existing classifier (only meaningful for its 100 species)
    -> farthest-point sampling of K crops per video among kept tracklets -> write crops,
       review crops, tracklet thumbnails, manifest.csv, tracks.csv, review.html
Coral-type groups (colonies, no individuals) use scene mode: whole frames, minus frames a fish dominates.

Usage:
    python extract_frames.py                          # session 261020, both passes
    python extract_frames.py --pass2-only --k 40      # re-decide / re-select from the cache
    python extract_frames.py --apply-review review_decisions_261020.json
    python extract_frames.py --session 261204 --det-thr 0.25 --static-diff 0.5 --main-min-score 0.3 --k 250 --k-per-sec 0  # YouTube
        (how 261204 was made; its crops now lie hand-sorted in the common folder, so it is no longer run)
    python extract_frames.py --session 261208 --fps 6 --k 100000 --k-per-sec 0 --dedup 0.93 --novel-labels --big-ok 0.1  # every crop that differs
The session's site (video_labels.csv `site`: coex | busan, see data_sites.py) decides <site> below:
dataset/coex_aquarium or dataset/busan_aquarium. Internet-video sessions of the common folder are not run.
Inputs:
    dataset/<site>/videos/<session>/*.mp4
    dataset/coex_aquarium/video_labels.csv     file -> species, rank, group, site (rows without species are skipped);
                                               single_species=1: every fish in the video is the label, so no
                                               other-species removal (quality flags still apply);
                                               single_species=mixed: several species filmed together and the label
                                               is only the main one, so nothing is kept automatically (tracklets
                                               go to review/; mine_frames.py --others sorts the fish by species)
    output/coex_aquarium/<session>/overrides.json   optional decisions made by looking at the crops (video ids):
        {"main_track": {video: [track, ...]},   the cluster(s) holding these tracklets are the label species
                                                (a tank-mate outnumbered it); also releases a held video
         "reject_track": {video: [track, ...]}, tracklets of another species inside the kept ones
         "only_track": {video: [track, ...]},   exactly these tracklets are the label species (mixed tank: the
                                                clusters could not separate it); every other tracklet is rejected
         "review_track": {video: [track, ...]}, like only_track but not sure: these go to review/, the rest is rejected
         "hold": [video, ...],                  cannot tell by eye: auto-kept crops go to review/_held/ for a human
         "trust_label": [video, ...],           the main cluster is the label although the classifier disagrees
         "skip": [video, ...]}                  nothing usable: select nothing
Outputs:
    dataset/<site>/frames/<Species>/<session>_<Species>[_k]_f<frame>_t<track>.jpg   training crops (auto keep);
        crops moved by hand to another species folder are labelled by that folder (train_crop_classifier.py)
    dataset/<site>/review/<Species>/...                                   crops of 'review' tracklets
    dataset/<site>/review/_rejected/<Species>/...                         crops of 'reject' tracklets
    output/coex_aquarium/<session>/{manifest.csv, tracks.csv, videos.csv, review.html, thumbs/, cache/}
"""

import argparse
import json
import re
import shutil
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torchvision
from PIL import Image
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import AgglomerativeClustering
from tqdm import tqdm

import data_sites as S

ROOT = Path(__file__).resolve().parent
DATA = S.COEX  # species tables (species.csv, video_labels.csv, ...); videos and crops: data_sites per session
OWL_ID = "google/owlv2-base-patch16-ensemble"
CLASSIFIER_KEY = "dinov2_vits14"

QUERIES = {
    "fish": ["a photo of a fish"],
    "eel": ["a photo of a fish", "a photo of an eel"],
    "jellyfish": ["a photo of a jellyfish"],
    "anemone": ["a photo of a sea anemone"],
    "coral": ["a photo of a fish"],  # scene mode: only used to drop frames a fish dominates
    "ray": ["a photo of a fish", "a photo of a stingray"],
    "shrimp": ["a photo of a shrimp"],
    "turtle": ["a photo of a turtle"],
    "frog": ["a photo of a frog"],
    "otter": ["a photo of an otter"],
    "penguin": ["a photo of a penguin"],
    "shark": ["a photo of a fish", "a photo of a shark"],
    "octopus": ["a photo of an octopus"],
    "crocodile": ["a photo of a crocodile"],
    "lizard": ["a photo of a lizard"],
    "salamander": ["a photo of a salamander"],
    "seal": ["a photo of a seal"],
    "seahorse": ["a photo of a fish", "a photo of a seahorse", "a photo of a pipefish"],
    "insect": ["a photo of an insect", "a photo of a water bug", "a photo of a beetle"],
    "starfish": ["a photo of a starfish"],
    "crab": ["a photo of a crab", "a photo of a hermit crab"],
    "lobster": ["a photo of a lobster"],
    "sea cucumber": ["a photo of a sea cucumber"],
    "cuttlefish": ["a photo of a cuttlefish", "a photo of a squid"],
    "flatfish": ["a photo of a fish", "a photo of a flatfish"],
    "mudskipper": ["a photo of a fish", "a photo of a mudskipper"],
    "seaweed": ["a photo of a fish"],  # scene mode, like coral
}
SCENE_GROUPS = {"coral", "seaweed"}

# pass 1
DET_THRESHOLD = 0.3
MAX_DETS = 12
STATIC_DIFF = 1.5          # mean abs diff (0-255) of 64x64 gray vs last processed frame -> skip
TRACK_MAX_GAP = 8          # sampled steps (2 s at 4 fps)
# cosine thresholds in the mean-centered embedding space (same fish, consecutive samples: median 0.87, p5 0.58;
# different species: p99 < 0.5)
TRACK_SIM, TRACK_SIM_IOU, TRACK_SIM_LAST, TRACK_SPLIT = 0.65, 0.5, 0.5, 0.45
# per-crop quality
MIN_SIDE = 64
EDGE_PX = 3
OVERLAP_IOA = 0.4
HUGE_AREA = 0.6
BLUR_REL = 0.4             # crop sharpness < BLUR_REL * video median -> blurry
CROP_PAD = 0.2             # saved crop = box + 20% margin per side (room for box-jitter augmentation)
SCENE_FISH_AREA = 0.15     # scene mode: drop frames where one fish box covers more than this
BIG_HUGE_SCORE = 0.5       # --big-ok: a frame-filling box needs at least this detector score to count
NOVEL_MAIN_P = 0.1         # --novel-labels: a classifier answer with at least this mean probability over the main cluster
MINED = "mined"            # manifest verdict of mine_frames.py crops (track ids >= 90000): kept across re-runs


def slug(s: str) -> str:
    return re.sub(r"[^0-9A-Za-z]+", "_", s).strip("_")


def species_dir(species: str) -> str:
    return slug(species)


def crop_prefixes(labels: pd.DataFrame) -> dict:
    """video_id -> saved-crop prefix <session>_<species folder>[_k]. File stems carry typos and suffixes, so crops
    are named after the label's folder instead, numbered when a session has several videos of one species."""
    out, seen = {}, {}
    # a video whose file stem already is the folder name keeps the unnumbered prefix
    order = sorted(labels.itertuples(), key=lambda r: slug(Path(r.file).stem) != species_dir(r.species))
    for r in order:
        key = (r.session, species_dir(r.species))
        seen[key] = seen.get(key, 0) + 1
        out[f"{r.session}_{slug(Path(r.file).stem)}"] = f"{r.session}_{key[1]}" + (f"_{seen[key]}" if seen[key] > 1 else "")
    return out


def iou_matrix(a, b):
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    return torchvision.ops.box_iou(torch.as_tensor(a, dtype=torch.float32),
                                   torch.as_tensor(b, dtype=torch.float32)).numpy()


def sharpness(bgr) -> float:
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    s = 224 / max(1, min(g.shape))
    g = cv2.resize(g, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    return float(cv2.Laplacian(g, cv2.CV_64F).var())


def pad_box(box, w, h, pad=CROP_PAD):
    x0, y0, x1, y1 = box
    dx, dy = (x1 - x0) * pad, (y1 - y0) * pad
    return [int(max(0, x0 - dx)), int(max(0, y0 - dy)), int(min(w, x1 + dx)), int(min(h, y1 + dy))]


def farthest_point(emb: np.ndarray, k: int, max_sim: float = 1.0) -> list[int]:
    """Greedy k-center on cosine distance, starting from the medoid. max_sim < 1 also stops as soon as every
    remaining crop has cosine >= max_sim to a selected one (near-duplicates), so fewer than k may come back."""
    n = len(emb)
    if n <= k and max_sim >= 1:
        return list(range(n))
    if n == 0:
        return []
    sims = emb @ emb.T
    sel = [int(sims.sum(1).argmax())]
    d = 1 - sims[sel[0]]
    for _ in range(min(k, n) - 1):
        i = int(d.argmax())
        if max_sim < 1 and d[i] <= 1 - max_sim:
            break
        sel.append(i)
        d = np.minimum(d, 1 - sims[i])
    return sel


def iter_frames(path: Path, step: int, wanted=None):
    """Yield (frame_idx, bgr) every `step` frames (or only `wanted` indices). Sequential grab -> stable indices."""
    cap = cv2.VideoCapture(str(path))
    i = 0
    last = max(wanted) if wanted else None
    while True:
        if last is not None and i > last:
            break
        if not cap.grab():
            break
        if (wanted is None and i % step == 0) or (wanted is not None and i in wanted):
            ok, fr = cap.retrieve()
            if ok:
                yield i, fr
        i += 1
    cap.release()


# ----------------------------------------------------------------------------------------------- models

class Models:
    def __init__(self, device):
        from transformers import Owlv2ForObjectDetection, Owlv2Processor
        from predict import load_classifier
        self.device = device
        self.proc = Owlv2Processor.from_pretrained(OWL_ID)
        self.owl = Owlv2ForObjectDetection.from_pretrained(OWL_ID, dtype=torch.float16).to(device).eval()
        self.bb, self.head, self.labels = load_classifier(CLASSIFIER_KEY, device)

    @torch.inference_mode()
    def detect(self, rgbs: list[Image.Image], queries: list[str]):
        inp = self.proc(text=[queries] * len(rgbs), images=rgbs, return_tensors="pt").to(self.device)
        inp["pixel_values"] = inp["pixel_values"].half()
        out = self.owl(**inp)
        sizes = [(max(im.size), max(im.size)) for im in rgbs]  # OWLv2 pads to a square (bottom/right)
        res = self.proc.post_process_grounded_object_detection(out, threshold=DET_THRESHOLD, target_sizes=sizes)
        dets = []
        for im, r in zip(rgbs, res):
            w, h = im.size
            boxes, scores = r["boxes"].float().cpu(), r["scores"].float().cpu()
            boxes[:, 0::2] = boxes[:, 0::2].clamp(0, w)
            boxes[:, 1::2] = boxes[:, 1::2].clamp(0, h)
            keep = torchvision.ops.nms(boxes, scores, 0.5)[:MAX_DETS]
            dets.append((boxes[keep].numpy(), scores[keep].numpy()))
        return dets

    @torch.inference_mode()
    def embed(self, crops: list[Image.Image]):
        """L2-normalized DINOv2 embeddings + classifier softmax, letterboxed (nothing cropped away)."""
        embs, probs = [], []
        for i in range(0, len(crops), 64):
            x = torch.stack([self.bb.transforms["pad"](c) for c in crops[i:i + 64]]).to(self.device)
            with torch.autocast(device_type=self.device.type, dtype=torch.float16, enabled=self.bb.amp):
                e = self.bb.model(x).float()
            e = e / e.norm(dim=1, keepdim=True)
            embs.append(e.cpu().numpy())
            probs.append(torch.softmax(self.head(e), dim=1).cpu().numpy())
        if not embs:
            return np.zeros((0, self.bb.dim), np.float32), np.zeros((0, len(self.labels)), np.float32)
        return np.concatenate(embs), np.concatenate(probs)


# ----------------------------------------------------------------------------------------------- pass 1

def track(frames: np.ndarray, boxes: np.ndarray, emb: np.ndarray, frame_step: int) -> np.ndarray:
    """Strict tracker (fragmenting is cheap, an identity switch contaminates a whole tracklet):
    Hungarian on (sim + 0.5 IoU); a link needs high similarity to both the track's running embedding
    and its last crop, or moderate similarity plus box overlap. Tracklets are then split wherever
    consecutive crops stop looking alike."""
    tid = np.full(len(frames), -1)
    tracks = []  # dict(id, emb, last_emb, box, last_frame)
    for f in sorted(set(frames.tolist())):
        idx = np.flatnonzero(frames == f)
        live = [t for t in tracks if f - t["last"] <= TRACK_MAX_GAP * frame_step]
        pairs = []
        if live and len(idx):
            sim = emb[idx] @ np.stack([t["emb"] for t in live]).T
            sim_last = emb[idx] @ np.stack([t["last_emb"] for t in live]).T
            iou = iou_matrix(boxes[idx], np.stack([t["box"] for t in live]))
            ok = (sim_last >= TRACK_SIM_LAST) & ((sim >= TRACK_SIM) | ((sim >= TRACK_SIM_IOU) & (iou >= 0.2)))
            score = np.where(ok, sim + 0.5 * iou, -10)
            r, c = linear_sum_assignment(-score)
            pairs = [(i, j) for i, j in zip(r, c) if ok[i, j]]
        matched = set()
        for i, j in pairs:
            d, t = idx[i], live[j]
            tid[d] = t["id"]
            e = 0.8 * t["emb"] + 0.2 * emb[d]
            t.update(emb=e / np.linalg.norm(e), last_emb=emb[d], box=boxes[d], last=f)
            matched.add(i)
        for i, d in enumerate(idx):
            if i not in matched:
                tracks.append(dict(id=len(tracks), emb=emb[d].copy(), last_emb=emb[d], box=boxes[d], last=f))
                tid[d] = tracks[-1]["id"]
    # split on appearance jumps
    out, nxt = tid.copy(), tid.max() + 1 if len(tid) else 0
    for t in np.unique(tid):
        m = np.flatnonzero(tid == t)
        m = m[np.argsort(frames[m], kind="stable")]
        for a_, b_ in zip(m[:-1], m[1:]):
            if emb[a_] @ emb[b_] < TRACK_SPLIT:
                out[m[m.tolist().index(b_):]] = nxt
                nxt += 1
    return out


def process_video(path: Path, group: str, models: Models, fps_out: float, cache: Path):
    cap = cv2.VideoCapture(str(path))
    fps, n_frames = cap.get(cv2.CAP_PROP_FPS) or 30.0, int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    step = max(1, round(fps / fps_out))
    queries = QUERIES[group]
    scene = group in SCENE_GROUPS

    rows, crops, last_small, n_static, n_sampled, size = [], [], None, 0, 0, None
    batch = []

    def flush():
        dets = models.detect([b[1] for b in batch], queries)
        for (fi, rgb, bgr), (bx, sc) in zip(batch, dets):
            h, w = bgr.shape[:2]
            if scene:
                fish_area = max([((b[2] - b[0]) * (b[3] - b[1])) / (w * h) for b in bx], default=0.0)
                rows.append(dict(frame=fi, x0=0, y0=0, x1=w, y1=h, score=1.0, sharp=sharpness(bgr),
                                 fish_area=fish_area, edge=False, small=False, huge=False, overlap=0.0))
                crops.append(rgb)
                continue
            for j, (b, s) in enumerate(zip(bx, sc)):
                x0, y0, x1, y1 = b
                ioa = 0.0
                for jj, o in enumerate(bx):
                    if jj == j:
                        continue
                    iw = max(0, min(x1, o[2]) - max(x0, o[0]))
                    ih = max(0, min(y1, o[3]) - max(y0, o[1]))
                    ioa = max(ioa, iw * ih / max(1e-6, (x1 - x0) * (y1 - y0)))
                ix = [int(v) for v in b]
                rows.append(dict(
                    frame=fi, x0=x0, y0=y0, x1=x1, y1=y1, score=float(s),
                    sharp=sharpness(bgr[ix[1]:max(ix[3], ix[1] + 1), ix[0]:max(ix[2], ix[0] + 1)]),
                    fish_area=0.0,
                    edge=bool(x0 <= EDGE_PX or y0 <= EDGE_PX or x1 >= w - EDGE_PX or y1 >= h - EDGE_PX),
                    small=bool(min(x1 - x0, y1 - y0) < MIN_SIDE),
                    huge=bool((x1 - x0) * (y1 - y0) > HUGE_AREA * w * h),
                    overlap=float(ioa)))
                crops.append(rgb.crop(tuple(pad_box(b, w, h, 0.1))))
        batch.clear()

    for fi, bgr in tqdm(iter_frames(path, step), total=n_frames // step, desc=path.stem[:28], leave=False):
        size = bgr.shape[1], bgr.shape[0]
        n_sampled += 1
        small = cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), (64, 64), interpolation=cv2.INTER_AREA).astype(np.float32)
        if last_small is not None and np.abs(small - last_small).mean() < STATIC_DIFF:
            n_static += 1
            continue
        last_small = small
        batch.append((fi, Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)), bgr))
        if len(batch) == 8:
            flush()
    if batch:
        flush()

    df = pd.DataFrame(rows, columns=["frame", "x0", "y0", "x1", "y1", "score", "sharp", "fish_area",
                                     "edge", "small", "huge", "overlap"])
    emb, probs = models.embed(crops)
    np.savez_compressed(cache / f"{path.stem}.npz", emb=emb.astype(np.float16), probs=probs.astype(np.float16))
    df.to_csv(cache / f"{path.stem}.csv", index=False)
    meta = dict(file=path.name, fps=fps, n_frames=n_frames, duration=n_frames / fps, step=step,
                width=size[0] if size else 0, height=size[1] if size else 0,
                sampled=n_sampled, static_skipped=n_static, detections=len(df), group=group)
    (cache / f"{path.stem}.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")


@torch.inference_mode()
def embed_video(path: Path, df: pd.DataFrame, bb, device, out_file: Path):
    """Decision embeddings with a stronger backbone (DINOv2 ViT-S keeps only the classifier role):
    re-decode the frames that have detections and embed the same crops."""
    by_frame = df.groupby("frame").groups
    emb = np.zeros((len(df), bb.dim), np.float32)
    buf, idx = [], []

    def flush():
        x = torch.stack(buf).to(device)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=bb.amp):
            e = bb.model(x).float()
        emb[idx] = (e / e.norm(dim=1, keepdim=True)).cpu().numpy()
        buf.clear()
        idx.clear()

    for fi, bgr in tqdm(iter_frames(path, 1, wanted=set(by_frame)), total=len(by_frame), desc=path.stem[:28], leave=False):
        h, w = bgr.shape[:2]
        rgb = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        for r in by_frame[fi]:
            buf.append(bb.transforms["pad"](rgb.crop(tuple(pad_box(df.loc[r, ["x0", "y0", "x1", "y1"]].tolist(), w, h, 0.1)))))
            idx.append(r)
            if len(buf) == bb.batch:
                flush()
    if buf:
        flush()
    np.save(out_file, emb.astype(np.float16))


# ----------------------------------------------------------------------------------------------- pass 2

def load_cache(cache: Path, stem: str, embed_key: str):
    df = pd.read_csv(cache / f"{stem}.csv")
    z = np.load(cache / f"{stem}.npz")
    meta = json.loads((cache / f"{stem}.json").read_text(encoding="utf-8"))
    emb = np.load(cache / f"{stem}.{embed_key}.npy").astype(np.float32) if embed_key != CLASSIFIER_KEY \
        else z["emb"].astype(np.float32)
    return df, emb, z["probs"].astype(np.float32), meta


def crop_flags(df: pd.DataFrame, scene: bool, frame_area: float = 0.0, big_ok: float = 0.0) -> pd.Series:
    """big_ok > 0 (animals filmed close-up: turtles, rays, octopus): a box covering at least that share of the frame
    is not 'truncated' for touching the border, and not 'huge' when the detector is confident about it."""
    med = df["sharp"].median() if len(df) else 0
    flags = pd.Series([""] * len(df), index=df.index, dtype=object)

    def add(mask, name):
        flags[mask] = flags[mask].map(lambda s: f"{s};{name}" if s else name)

    add(df["sharp"] < BLUR_REL * med, "blurry")
    if scene:
        add(df["fish_area"] > SCENE_FISH_AREA, "fish_dominant")
    else:
        big = np.zeros(len(df), bool)
        if big_ok and frame_area:
            big = ((df["x1"] - df["x0"]) * (df["y1"] - df["y0"]) / frame_area >= big_ok).to_numpy()
        add(df["edge"] & ~big, "truncated")
        add(df["small"], "small")
        add(df["huge"] & ~(big & (df["score"] >= BIG_HUGE_SCORE).to_numpy()), "huge")
        add(df["overlap"] > OVERLAP_IOA, "overlap")
    return flags


def same_taxon(a: str, b: str) -> bool:
    """Same label, or same genus where one side is only identified to genus ('Diodon sp.' vs 'Diodon liturosus')."""
    if a == b:
        return True
    ga, gb = a.split()[0], b.split()[0]
    return ga == gb and (a.endswith(" sp.") or b.endswith(" sp."))


def norm(v):
    return v / max(1e-8, np.linalg.norm(v))


def decide(videos: list[dict], cls_species: list[str], a):
    """Tracklet table with verdicts for every object-mode video."""
    # per-tracklet aggregates + main cluster per video
    tracks, protos = [], {}
    for v in videos:
        if v["scene"]:
            continue
        df, emb, probs = v["df"], v["emb"], v["probs"]
        usable = ~df["flags"].str.contains("huge")
        ids = sorted(df.loc[usable, "track"].unique())
        if not ids:
            v["main_proto"] = None
            continue
        T = []
        clean = (df["flags"] == "").to_numpy()
        for t in ids:
            m = (df["track"] == t).to_numpy() & usable.to_numpy()
            mc = m & clean if (m & clean).any() else m  # describe a tracklet by its clean crops when it has any
            T.append(dict(video=v["video_id"], track=int(t), n=int(m.sum()), n_clean=int((m & clean).sum()),
                          emb=norm(emb[mc].mean(0)), probs=probs[mc].mean(0),
                          score=float(df.loc[m, "score"].mean()),
                          t0=float(df.loc[m, "frame"].min() / v["meta"]["fps"]),
                          t1=float(df.loc[m, "frame"].max() / v["meta"]["fps"])))
        # The main species is the cluster with the most *usable evidence* (clean crops x detector confidence):
        # by raw detection count, glass reflections and blurry ghosts can outnumber the filmed fish.
        # --main-min-score m: a tracklet counts (score - m), so low-score junk (rocks, murky blobs in internet
        # footage) neither forms nor tips the main cluster; it still gets a verdict against the chosen prototype
        w = np.array([t["n_clean"] * max(0.0, t["score"] - a.main_min_score) for t in T])
        lab = np.full(len(T), -1)
        good = np.flatnonzero(w > 0)
        if len(good) > 1:
            lab[good] = AgglomerativeClustering(n_clusters=None, metric="cosine", linkage="average",
                                                distance_threshold=a.cluster_dist).fit_predict(
                np.stack([T[i]["emb"] for i in good]))
        elif len(good) == 1:
            lab[good] = 0
        if not len(good):
            v["main_proto"] = None
            for t in T:
                t.update(species=v["species"], in_main=False, cluster=-1)
            tracks += T
            continue
        if v["single"]:
            # labelled as single-species footage: every tracklet is the label, no intruder clusters
            lab[good] = 0
        E = np.stack([t["emb"] for t in T])
        mass = {c: w[lab == c].sum() for c in set(lab[good])}
        score = dict(mass)
        if v["species"] in cls_species:
            # the label is one of the classifier's species: prefer the cluster the classifier agrees with
            # (dim, blurry blobs or a dominant tank-mate can otherwise outweigh the filmed fish)
            li = cls_species.index(v["species"])
            for c in mass:
                pl = np.average([T[i]["probs"][li] for i in np.flatnonzero(lab == c)], weights=w[lab == c])
                score[c] = mass[c] * (pl + 0.1)
        main = max(score, key=score.get)
        seeds = {int(c) for t, c in zip(T, lab) if t["track"] in a.ov["main_track"].get(v["video_id"], ()) and c >= 0}
        if seeds:  # chosen by eye: the cluster(s) holding these tracklets are the label species
            main = min(seeds)
            lab[np.isin(lab, list(seeds))] = main
            mass = {c: w[lab == c].sum() for c in set(lab[good])}
        chosen = a.ov["only_track"].get(v["video_id"], set()) | a.ov["review_track"].get(v["video_id"], set())
        pick = np.array([t["track"] in chosen for t in T])
        mates = set()
        if pick.any():  # chosen by eye: exactly these tracklets are the label species, their cluster-mates are not
            mates = set(lab[pick & (lab >= 0)].tolist())
            main = int(lab.max()) + 1
            lab[pick] = main
            w[pick] = np.maximum(w[pick], 1e-3)
            mass = {c: w[lab == c].sum() for c in set(lab[lab >= 0])}
        proto = norm((E[lab == main] * w[lab == main, None]).sum(0))
        v["main_proto"], v["main_share"] = proto, mass[main] / w.sum()
        # how the classifier sees the main cluster: for a label it was never trained on (--novel-labels)
        v["main_probs"] = np.average(np.stack([t["probs"] for t in T])[lab == main], axis=0, weights=w[lab == main])
        # in-video intruders (often species never filmed on their own) for the crop-level guard
        v["local_protos"] = [norm((E[lab == c] * w[lab == c, None]).sum(0)) for c in mass if c != main and c not in mates]
        # what is left of the clusters the hand-picked tracklets were taken out of: close to them by construction
        v["mate_protos"] = [norm((E[lab == c] * w[lab == c, None]).sum(0)) for c in mass if c != main and c in mates]
        protos.setdefault(v["species"], []).append((proto, mass[main]))
        for t, c in zip(T, lab):
            t.update(species=v["species"], in_main=bool(c == main), cluster=int(c))
        tracks += T

    sp_proto = {s: norm(sum(p * m for p, m in lst)) for s, lst in protos.items()}
    sp_names = list(sp_proto)
    P = np.stack([sp_proto[s] for s in sp_names]) if sp_names else np.zeros((0, 1))
    vid_proto = {v["video_id"]: v.get("main_proto") for v in videos}
    main_probs = {v["video_id"]: v.get("main_probs") for v in videos}
    single = {v["video_id"] for v in videos if v["single"]}
    mixed = {v["video_id"] for v in videos if v.get("mixed")}
    cls_idx = {s: i for i, s in enumerate(cls_species)}

    for t in tracks:
        own = vid_proto[t["video"]]
        t["sim_own"] = float(t["emb"] @ own) if own is not None else 0.0
        sims = P @ t["emb"]
        others = [(sims[i], s) for i, s in enumerate(sp_names) if not same_taxon(s, t["species"])]
        so, s_name = max(others) if others else (0.0, "")
        t["sim_other"], t["other_species"] = float(so), s_name
        top = int(t["probs"].argmax())
        t["cls_top"], t["cls_top_p"] = cls_species[top], float(t["probs"][top])
        t["p_label"] = float(t["probs"][cls_idx[t["species"]]]) if t["species"] in cls_idx else np.nan

        reasons = []
        closer_other = t["sim_other"] - t["sim_own"] > a.other_margin
        cls_conflict = (t["cls_top"] != t["species"] and t["cls_top_p"] > a.cls_conf
                        and (t["species"] not in cls_idx or t["p_label"] < 0.05))
        if cls_conflict and a.novel_labels and t["species"] not in cls_idx and main_probs.get(t["video"]) is not None \
                and main_probs[t["video"]][top] >= NOVEL_MAIN_P:
            # the classifier cannot name this label, so it gives the whole main cluster some species it knows:
            # that answer is not evidence of an intruder (a tracklet it calls something else still is)
            cls_conflict = False
        if closer_other:
            reasons.append(f"closer_to:{s_name}")
        if cls_conflict:
            reasons.append(f"classifier:{t['cls_top']}")
        if not t["in_main"]:
            reasons.append("minor_cluster")
        if t["sim_own"] < a.keep_sim:
            reasons.append(f"low_sim:{t['sim_own']:.2f}")

        if t["n_clean"] == 0:
            verdict = "reject"
            reasons.insert(0, "no_usable_crops")
        elif t["video"] in single:
            verdict, reasons = "keep", ["single_species"]
        elif t["in_main"] and t["sim_own"] >= a.keep_sim and not closer_other and not cls_conflict:
            verdict = "keep"
        elif (not t["in_main"] and (t["sim_own"] < a.keep_sim or closer_other or cls_conflict)) \
                or t["sim_own"] < a.reject_sim or (closer_other and cls_conflict):
            verdict = "reject"
        else:
            verdict = "review"
        if t["track"] in a.ov["reject_track"].get(t["video"], ()):
            verdict = "reject"
            reasons.insert(0, "rejected_by_eye")
        only, maybe = a.ov["only_track"].get(t["video"]), a.ov["review_track"].get(t["video"])
        if only is not None or maybe is not None:
            if t["track"] in (only or ()) and t["n_clean"]:
                verdict, reasons = "keep", ["chosen_by_eye"]
            elif t["track"] in (maybe or ()) and t["n_clean"]:
                verdict, reasons = "review", ["candidate_by_eye"]
            else:
                verdict = "reject"
                reasons.insert(0, "not_chosen")
        if verdict == "keep" and t["video"] in mixed:
            verdict = "review"
            reasons.insert(0, "mixed_tank")
        t["verdict"], t["reason"] = verdict, ";".join(reasons)

    # crop-level guard: even inside a kept tracklet, a crop must itself look like the video's main species
    for v in videos:
        if v["scene"] or v.get("main_proto") is None:
            continue
        own = v["emb"] @ v["main_proto"]
        others = [P[i] for i, s in enumerate(sp_names) if not same_taxon(s, v["species"])]
        other = (v["emb"] @ np.stack(others).T).max(1) if others else np.full(len(own), -1.0)
        local = (v["emb"] @ np.stack(v["local_protos"]).T).max(1) if v["local_protos"] else np.full(len(own), -1.0)
        mate = (v["emb"] @ np.stack(v["mate_protos"]).T).max(1) if v["mate_protos"] else np.full(len(own), -1.0)
        v["df"]["sim_own"], v["df"]["sim_other"] = own.round(3), other.round(3)
        v["df"]["sim_local"] = np.maximum(local, mate).round(3)
        # other videos' species get a small margin (videos shot in the same tank share background, so their
        # prototypes are close anyway), and so do the former cluster-mates of hand-picked tracklets; the video's
        # other intruder clusters get a larger one
        v["df"]["crop_ok"] = True if v["single"] else (own >= a.crop_sim) & (own - other >= a.crop_margin) \
            & (own - local >= a.local_margin) & (own - mate >= a.crop_margin)
    return tracks


def write_outputs(videos, tracks, out: Path, a):
    frames_dir, review_dir = S.frames_dir(a.site), S.review_dir(a.site)
    thumbs = out / "thumbs"
    thumbs.mkdir(parents=True, exist_ok=True)
    for f in thumbs.glob("*.jpg"):
        if f.name.rsplit("_t", 1)[0] in {v["video_id"] for v in videos}:
            f.unlink()
    # previous auto outputs of these videos are regenerated: by name (current and legacy video-id prefixes) and by
    # the previous manifest's destinations (crops moved to another species folder by hand)
    vids = {v["video_id"] for v in videos}
    stale = vids | {v["prefix"] for v in videos}
    prev, mined = set(), set()
    if (out / "manifest.csv").exists():
        m = pd.read_csv(out / "manifest.csv", keep_default_na=False, low_memory=False)
        is_mined = m["verdict"] == MINED
        prev = {ROOT / d for d in m.loc[m["video_id"].isin(vids) & (m["dest"] != "") & ~is_mined, "dest"]}
        mined = {(ROOT / d).resolve() for d in m.loc[is_mined & (m["dest"] != ""), "dest"]}
    for d in (frames_dir, review_dir):
        for f in d.rglob("*.jpg") if d.exists() else []:
            if (f.name.rsplit("_f", 1)[0] in stale or f in prev) and f.resolve() not in mined:
                f.unlink()

    tmap = {(t["video"], t["track"]): t for t in tracks}
    manifest, video_rows = [], []
    for v in tqdm(videos, desc="writing crops"):
        df, emb, meta, sp = v["df"], v["emb"], v["meta"], v["species"]
        vt = [t for t in tracks if t["video"] == v["video_id"]]
        warning = video_warning(v, vt)
        # the label is a classifier species and the classifier rejects the chosen main cluster: the file may
        # be mislabelled or the main species misidentified -> hold every auto-kept crop for a human
        held = v["video_id"] in a.ov["hold"] or "classifier disagrees" in warning and not any(
            v["video_id"] in a.ov[k] for k in ("trust_label", "main_track", "only_track", "review_track"))
        if held:
            for t in vt:
                if t["verdict"] == "keep":
                    t["verdict"], t["reason"] = "review", ";".join(filter(None, [t["reason"], "video_label_check"]))
        df["verdict"] = "keep" if v["scene"] else [tmap.get((v["video_id"], int(t)), {}).get("verdict", "reject")
                                                    for t in df["track"]]
        clean = (df["flags"] == "").to_numpy()
        k = int(np.clip(round(meta["duration"] * a.k_per_sec), a.k_min, a.k)) if a.k_per_sec else a.k
        crop_ok = df["crop_ok"].to_numpy(bool) if "crop_ok" in df else np.ones(len(df), bool)
        auto_keep = [tmap[(v["video_id"], int(t))]["reason"].endswith("video_label_check")
                     if (v["video_id"], int(t)) in tmap else False for t in df["track"]] if held else False
        pool = np.flatnonzero(clean & crop_ok & ((df["verdict"] == "keep").to_numpy() | np.asarray(auto_keep)))
        if v["video_id"] in a.ov["skip"]:  # looked at: the label species is not usable in this video
            pool = pool[:0]
        sel = pool[farthest_point(v.get("dedup_emb", emb)[pool], k, a.dedup)] if len(pool) else np.array([], int)
        df["selected"] = False
        df.loc[df.index[sel], "selected"] = True
        df["dest"] = ""
        jobs = {}  # frame -> [(row, path, pad)]
        sp_dir = species_dir(sp)
        for r in sel:
            fr = int(df.at[r, "frame"])
            name = f"{v['prefix']}_f{fr:06d}_t{int(df.at[r, 'track'])}.jpg"
            p = (review_dir / "_held" if held else frames_dir) / sp_dir / name
            df.at[r, "dest"] = str(p.relative_to(ROOT))
            jobs.setdefault(fr, []).append((r, p, 0.0 if v["scene"] else CROP_PAD))
        # review / rejected tracklets: a few diverse crops each, so a human 'keep' can promote them
        thumb_rows = {}
        for t in sorted(df["track"].unique()) if not v["scene"] else []:
            m = np.flatnonzero((df["track"] == t).to_numpy())
            tr = tmap.get((v["video_id"], int(t)))
            if tr is None:
                continue
            cand = m[clean[m]] if clean[m].any() else m
            if tr["verdict"] != "keep" and not tr["reason"].endswith("video_label_check"):
                base = review_dir if tr["verdict"] == "review" else review_dir / "_rejected"
                for r in cand[farthest_point(emb[cand], 6)]:
                    fr = int(df.at[r, "frame"])
                    p = base / sp_dir / f"{v['prefix']}_f{fr:06d}_t{int(t)}.jpg"
                    df.at[r, "dest"] = str(p.relative_to(ROOT))
                    jobs.setdefault(fr, []).append((r, p, CROP_PAD))
            thumb_rows[int(t)] = list(m[farthest_point(emb[m], 4)])
            for r in thumb_rows[int(t)]:
                jobs.setdefault(int(df.at[r, "frame"]), []).append((r, None, 0.1))
        thumb_imgs = {}
        if jobs:
            for fi, bgr in iter_frames(v["path"], 1, wanted=set(jobs)):
                h, w = bgr.shape[:2]
                for r, p, pad in jobs[fi]:
                    b = pad_box(df.loc[r, ["x0", "y0", "x1", "y1"]].tolist(), w, h, pad)
                    crop = bgr[b[1]:b[3], b[0]:b[2]]
                    if p is None:
                        thumb_imgs[r] = crop
                        continue
                    p.parent.mkdir(parents=True, exist_ok=True)
                    s = min(1.0, a.max_side / max(crop.shape[:2]))
                    if s < 1:
                        crop = cv2.resize(crop, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
                    cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tofile(str(p))
        for t, rs in thumb_rows.items():
            ims = [cv2.resize(thumb_imgs[r], (max(1, int(thumb_imgs[r].shape[1] * 150 / thumb_imgs[r].shape[0])), 150))
                   for r in rs if r in thumb_imgs]
            if ims:
                cv2.imencode(".jpg", np.hstack(ims), [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tofile(
                    str(thumbs / f"{v['video_id']}_t{t}.jpg"))

        df.insert(0, "video_id", v["video_id"])
        df.insert(1, "species", sp)
        df.insert(2, "t_sec", (df["frame"].astype(float) / meta["fps"]).round(2))
        manifest.append(df.drop(columns=["edge", "small", "huge"]))
        video_rows.append(dict(
            video_id=v["video_id"], file=meta["file"], species=sp, group=meta["group"], mode="scene" if v["scene"] else "object",
            duration=round(meta["duration"], 1), sampled=meta["sampled"], static_skipped=meta["static_skipped"],
            detections=len(df), clean=int(clean.sum()), tracklets=len(vt),
            keep=sum(t["verdict"] == "keep" for t in vt), review=sum(t["verdict"] == "review" for t in vt),
            reject=sum(t["verdict"] == "reject" for t in vt), main_share=round(v.get("main_share", 1.0), 2),
            selected=int(df["selected"].sum()), held=held, warning=warning))

    man = pd.concat(manifest, ignore_index=True)
    man["human"] = ""
    tdf = pd.DataFrame([{k: v for k, v in t.items() if k not in ("emb", "probs")} for t in tracks])
    if len(tdf):
        tdf["human"] = ""
    vdf = pd.DataFrame(video_rows)
    # --only: the session's other videos keep their rows (and their hand edits); mine_frames.py rows always stay
    def keep(new, name, col):
        if not (out / name).exists():
            return new
        old = pd.read_csv(out / name, keep_default_na=False, low_memory=False)
        stay = ~old[col].isin(vids) | (old["verdict"] == MINED if "verdict" in old else False)
        return pd.concat([old[stay], new], ignore_index=True)

    man, tdf, vdf = keep(man, "manifest.csv", "video_id"), keep(tdf, "tracks.csv", "video"), keep(vdf, "videos.csv", "video_id")
    man.to_csv(out / "manifest.csv", index=False, encoding="utf-8")
    tdf.to_csv(out / "tracks.csv", index=False, encoding="utf-8")
    vdf.to_csv(out / "videos.csv", index=False, encoding="utf-8")
    write_html(out, vdf, tdf, man)
    return vdf[vdf["video_id"].isin(vids)], tdf[tdf["video"].isin(vids)] if len(tdf) else tdf


def video_warning(v, vt):
    w = []
    if not v["scene"]:
        if not vt:
            w.append("no detections")
        elif v.get("main_share", 1) < 0.3:
            w.append(f"main cluster only {v['main_share']:.0%} of detections")
        kp = [t["p_label"] for t in vt if t["in_main"] and not np.isnan(t["p_label"])]
        if kp and np.mean(kp) < 0.2 and not v["single"]:
            w.append(f"classifier disagrees with main cluster (p_label {np.mean(kp):.2f})")
    return "; ".join(w)


# ----------------------------------------------------------------------------------------------- review html

HTML = """<!doctype html><html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Frame Review __SESSION__</title><style>
:root{--bg:#fafafa;--fg:#1d1d1f;--mut:#6e6e73;--card:#fff;--line:#e3e3e8;--keep:#1f8a4c;--rev:#b26a00;--rej:#c0392b;--sel:#3478f6}
@media (prefers-color-scheme:dark){:root{--bg:#161618;--fg:#ececf0;--mut:#9a9aa2;--card:#202024;--line:#33333a}}
body{background:var(--bg);color:var(--fg);font:14px/1.45 system-ui,sans-serif;margin:0;padding:16px}
header{position:sticky;top:0;background:var(--bg);padding:8px 0;border-bottom:1px solid var(--line);z-index:2;display:flex;gap:12px;flex-wrap:wrap;align-items:center}
h2{margin:28px 0 4px;font-size:17px} .meta{color:var(--mut);font-size:12px} .warn{color:var(--rej);font-size:13px;font-weight:600}
.card{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:8px;margin:8px 0;display:flex;gap:12px;flex-wrap:wrap}
.card img{max-height:150px;max-width:100%;border-radius:4px} .info{min-width:220px;font-size:12px}
.b{display:inline-block;padding:1px 8px;border-radius:10px;color:#fff;font-weight:600}.keep{background:var(--keep)}.review{background:var(--rev)}.reject{background:var(--rej)}
label{margin-right:10px;cursor:pointer} .changed{outline:2px solid var(--sel)} button{padding:6px 14px;font-size:14px}
.grid{display:flex;flex-wrap:wrap;gap:4px;margin-top:6px} .grid img{width:110px;height:110px;object-fit:cover;border-radius:4px;cursor:pointer;border:3px solid transparent}
.grid img.x{opacity:.25;border-color:var(--rej)} .held{background:var(--rev);color:#fff;border-radius:10px;padding:1px 8px;font-size:12px}
</style></head><body>
<header><b>Session __SESSION__</b>
<label><input type="radio" name="f" value="crops" checked> 선택된 crop 점검</label>
<label><input type="radio" name="f" value="review"> review 트랙렛</label>
<label><input type="radio" name="f" value="nonkeep"> review+reject</label>
<label><input type="radio" name="f" value="all"> 전체 트랙렛</label>
<span id="cnt" class="meta"></span><button id="exp">결정 내보내기 (JSON)</button></header>
<p class="meta">crop 점검: 잘못된 crop을 클릭하면 제외 표시(다시 클릭하면 해제). 트랙렛: keep/reject를 고르면 그 트랙렛의 crop 전체에 적용.
'held' 영상은 라벨과 분류기가 어긋나 crop이 review/_held/에 보류됨 — 트랙렛 화면에서 keep하면 학습 폴더로 이동.</p>
<div id="root"></div>
<script>
const S="__SESSION__", V=__VIDEOS__, T=__TRACKS__, C=__CROPS__, dec={}, ex=new Set();
const vids=[...V].sort((a,b)=>(b.held-a.held)||(!!b.warning-!!a.warning));
function head(v){const h=document.createElement('div');
 h.innerHTML=`<h2>${v.species} <span class="meta">${v.file}</span> ${v.held?'<span class="held">held</span>':''}</h2><div class="meta">tracklets ${v.tracklets} · keep ${v.keep} · review ${v.review} · reject ${v.reject} · selected crops ${v.selected}</div>`+(v.warning?`<div class="warn">⚠ ${v.warning}</div>`:'');return h}
function render(){const f=document.querySelector('input[name=f]:checked').value, root=document.getElementById('root');root.innerHTML='';
 for(const v of vids){
  if(f==='crops'){const cs=C[v.video_id]||[];if(!cs.length)continue;root.appendChild(head(v));const g=document.createElement('div');g.className='grid';
   for(const c of cs){const i=document.createElement('img');i.loading='lazy';i.src=c.src;i.title=c.dest;if(ex.has(c.dest))i.className='x';
    i.onclick=()=>{ex.has(c.dest)?ex.delete(c.dest):ex.add(c.dest);i.className=ex.has(c.dest)?'x':'';count()};g.appendChild(i)}
   root.appendChild(g);continue}
  const ts=T.filter(t=>t.video===v.video_id&&(f==='all'||(f==='review'?t.verdict==='review':t.verdict!=='keep')));
  if(!ts.length)continue;root.appendChild(head(v));
  ts.sort((a,b)=>({review:0,reject:1,keep:2}[a.verdict]-{review:0,reject:1,keep:2}[b.verdict])||b.n-a.n);
  for(const t of ts){const k=t.video+'|'+t.track, cur=dec[k]||t.verdict, c=document.createElement('div');c.className='card'+(dec[k]&&dec[k]!==t.verdict?' changed':'');
   c.innerHTML=`<img loading="lazy" src="thumbs/${t.video}_t${t.track}.jpg"><div class="info"><span class="b ${t.verdict}">${t.verdict}</span> track ${t.track} · ${t.n} det · ${t.t0.toFixed(1)}–${t.t1.toFixed(1)}s<br>
   sim own ${t.sim_own.toFixed(2)} · other ${t.sim_other.toFixed(2)} (${t.other_species})<br>classifier: ${t.cls_top} ${t.cls_top_p.toFixed(2)}<br><span class="meta">${t.reason||''}</span><br>
   ${['keep','reject'].map(d=>`<label><input type="radio" name="${k}" value="${d}" ${cur===d?'checked':''}> ${d}</label>`).join('')}</div>`;
   c.querySelectorAll('input').forEach(i=>i.onchange=()=>{dec[k]=i.value;c.className='card'+(dec[k]!==t.verdict?' changed':'');count()});root.appendChild(c)}}
 count()}
function count(){const n=Object.entries(dec).filter(([k,d])=>{const t=T.find(t=>t.video+'|'+t.track===k);return t&&d!==t.verdict}).length;
 const r=T.filter(t=>t.verdict==='review'&&!dec[t.video+'|'+t.track]).length;
 document.getElementById('cnt').textContent=`트랙렛 변경 ${n} · 미결정 review ${r} · 제외 crop ${ex.size}`}
document.querySelectorAll('input[name=f]').forEach(i=>i.onchange=render);
document.getElementById('exp').onclick=()=>{const out=Object.entries(dec).map(([k,d])=>{const [video,track]=k.split('|');return {video,track:+track,decision:d}});
 const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([JSON.stringify({session:S,decisions:out,excluded_crops:[...ex]},null,1)],{type:'application/json'}));a.download=`review_decisions_${S}.json`;a.click()};
render();
</script></body></html>"""


def write_html(out: Path, vdf: pd.DataFrame, tdf: pd.DataFrame, man: pd.DataFrame):
    cols = ["video", "track", "n", "t0", "t1", "verdict", "reason", "sim_own", "sim_other", "other_species",
            "cls_top", "cls_top_p"]
    tj = tdf[cols].round(3).fillna("").to_dict("records") if len(tdf) else []
    up = "../" * len(out.relative_to(ROOT).parts)
    crops = {}
    for r in man[man["selected"]].itertuples():
        dest = r.dest.replace("\\", "/")
        crops.setdefault(r.video_id, []).append(dict(dest=dest, src=up + dest))
    html = (HTML.replace("__SESSION__", out.name)
            .replace("__VIDEOS__", vdf.to_json(orient="records", force_ascii=False))
            .replace("__TRACKS__", json.dumps(tj, ensure_ascii=False))
            .replace("__CROPS__", json.dumps(crops, ensure_ascii=False)))
    (out / "review.html").write_text(html, encoding="utf-8")


# ----------------------------------------------------------------------------------------------- apply review

def apply_review(path: Path):
    """Apply review.html's exported decisions: tracklet keep -> move its saved crops from review/ into frames/;
    tracklet reject or an excluded crop -> delete it from frames/ (and review/)."""
    d = json.loads(path.read_text(encoding="utf-8"))
    out = ROOT / "output" / "coex_aquarium" / d["session"]
    man = pd.read_csv(out / "manifest.csv", keep_default_na=False, dtype={"human": str})
    tdf = pd.read_csv(out / "tracks.csv", keep_default_na=False, dtype={"human": str})
    man["norm"] = man["dest"].str.replace("\\", "/", regex=False)
    moved = deleted = 0

    def drop(i, why):
        nonlocal deleted
        src = ROOT / man.at[i, "dest"]
        if src.exists():
            src.unlink()
            deleted += 1
        man.at[i, "dest"], man.at[i, "selected"], man.at[i, "human"] = "", False, why

    for x in d["decisions"]:
        tdf.loc[(tdf["video"] == x["video"]) & (tdf["track"] == x["track"]), "human"] = x["decision"]
        rows = (man["video_id"] == x["video"]) & (man["track"] == x["track"])
        man.loc[rows, "human"] = x["decision"]
        for i in man.index[rows & (man["dest"] != "")]:
            src = ROOT / man.at[i, "dest"]
            if not src.exists():
                continue
            if x["decision"] == "keep" and "review" in src.parts:
                dst = S.frames_dir(S.aquarium_site(d["session"])) / src.parent.name / src.name
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(src, dst)
                man.at[i, "dest"], man.at[i, "selected"] = str(dst.relative_to(ROOT)), True
                moved += 1
            elif x["decision"] == "reject":
                drop(i, "reject")
    for dest in d.get("excluded_crops", []):
        for i in man.index[man["norm"] == dest]:
            drop(i, "excluded_crop")
    man.drop(columns="norm").to_csv(out / "manifest.csv", index=False, encoding="utf-8")
    tdf.to_csv(out / "tracks.csv", index=False, encoding="utf-8")
    print(f"applied {len(d['decisions'])} tracklet decisions + {len(d.get('excluded_crops', []))} excluded crops: "
          f"{moved} crops promoted to frames/, {deleted} files deleted")



# ----------------------------------------------------------------------------------------------- main

def main():
    global DET_THRESHOLD, STATIC_DIFF
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--session", default="261020")
    ap.add_argument("--fps", type=float, default=4.0, help="sampling rate for detection")
    ap.add_argument("--only", nargs="*", help="process only these video files")
    ap.add_argument("--redo", action="store_true", help="ignore the pass-1 cache")
    ap.add_argument("--pass2-only", action="store_true")
    ap.add_argument("--embed-backbone", default="siglip2_so400m",
                    help="backbone for tracking / verdict embeddings (classifier probs always use dinov2_vits14)")
    ap.add_argument("--k", type=int, default=60, help="max crops per video")
    ap.add_argument("--k-min", type=int, default=20)
    ap.add_argument("--k-per-sec", type=float, default=1.5, help="K = clip(duration * this, k-min, k); 0 -> always k")
    ap.add_argument("--dedup", type=float, default=1.0,
                    help="selection also stops once every remaining crop has DINOv2 cosine >= this to a selected one; "
                         "with a large --k and --k-per-sec 0 this keeps every crop that differs from the others")
    ap.add_argument("--max-side", type=int, default=1024, help="downscale saved crops above this")
    ap.add_argument("--cluster-dist", type=float, default=0.5, help="cosine distance for tracklet clustering")
    ap.add_argument("--keep-sim", type=float, default=0.5)
    ap.add_argument("--crop-sim", type=float, default=0.4, help="per-crop similarity to the video prototype")
    ap.add_argument("--crop-margin", type=float, default=0.05,
                    help="a selected crop must be this much closer to its own prototype than to other videos' species")
    ap.add_argument("--local-margin", type=float, default=0.1,
                    help="... and this much closer than to the video's other (intruder) clusters")
    ap.add_argument("--reject-sim", type=float, default=0.2)
    ap.add_argument("--other-margin", type=float, default=0.05)
    ap.add_argument("--cls-conf", type=float, default=0.8)
    ap.add_argument("--big-ok", type=float, default=0.0,
                    help="a box covering at least this share of the frame is kept although it touches the border or "
                         "fills the frame (0.1 for close-up footage of large animals; 0 = off)")
    ap.add_argument("--overrides", type=Path,
                    help="decisions made by eye (default: output/coex_aquarium/<session>/overrides.json when it exists)")
    ap.add_argument("--novel-labels", action="store_true",
                    help="label species the classifier was not trained on: its usual (wrong) answer for the video's main "
                         "cluster is not a conflict; use when most of a session's species are new")
    ap.add_argument("--main-min-score", type=float, default=0.0,
                    help="main-cluster weight uses (detector score - this): 0.3 keeps low-score junk out of the choice")
    ap.add_argument("--apply-review", type=Path)
    ap.add_argument("--det-thr", type=float, default=DET_THRESHOLD, help="OWLv2 score threshold (pass 1: --redo to re-detect)")
    ap.add_argument("--static-diff", type=float, default=STATIC_DIFF,
                    help="skip a sampled frame whose 64x64 gray mean abs diff to the last processed one is below this "
                         "(pass 1; tripod footage such as YouTube clips needs ~0.5)")
    a = ap.parse_args()
    if a.apply_review:
        return apply_review(a.apply_review)
    DET_THRESHOLD, STATIC_DIFF = a.det_thr, a.static_diff

    all_labels = S.read_labels()
    a.site = S.aquarium_site(a.session, all_labels)
    vdir = S.video_dir(a.site, a.session)
    out = S.session_out(a.session)
    cache = out / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    labels = all_labels
    labels = labels[(labels["session"] == a.session) & (labels["species"] != "")]
    if a.only:
        labels = labels[labels["file"].isin(a.only)]
    missing = [f for f in labels["file"] if not (vdir / f).exists()]
    if missing:
        raise SystemExit(f"missing videos: {missing}")
    unlabeled = sorted(p.name for p in vdir.glob("*.mp4") if p.name not in set(labels["file"]))
    if unlabeled and not a.only:
        print(f"skipping {len(unlabeled)} unlabeled videos: {unlabeled}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if not a.pass2_only:
        todo = [r for r in labels.itertuples() if a.redo or not (cache / f"{Path(r.file).stem}.json").exists()]
        if todo:
            models = Models(device)
            for r in tqdm(todo, desc="pass 1"):
                process_video(vdir / r.file, r.group, models, a.fps, cache)
            del models
            torch.cuda.empty_cache()
        if a.embed_backbone != CLASSIFIER_KEY:
            todo = [r for r in labels.itertuples() if a.redo or not (cache / f"{Path(r.file).stem}.{a.embed_backbone}.npy").exists()]
            if todo:
                from backbones import load_backbone
                bb = load_backbone(a.embed_backbone, device)
                for r in tqdm(todo, desc=f"embed {a.embed_backbone}"):
                    stem = Path(r.file).stem
                    embed_video(vdir / r.file, pd.read_csv(cache / f"{stem}.csv"), bb, device,
                                cache / f"{stem}.{a.embed_backbone}.npy")
                del bb
                torch.cuda.empty_cache()

    cls_species = [x["species"] for x in json.loads(
        (ROOT / "output" / "classifier" / CLASSIFIER_KEY / "labels.json").read_text(encoding="utf-8"))]
    # Raw embeddings are anisotropic (any two aquarium crops score ~0.8 with SigLIP 2); subtracting the
    # session mean and re-normalizing spreads species apart. The mean is over every labelled video.
    loaded = {Path(r.file).stem: load_cache(cache, Path(r.file).stem, a.embed_backbone) for r in labels.itertuples()}
    session_labels = all_labels[(all_labels["session"] == a.session) & (all_labels["species"] != "")]
    stems = [Path(f).stem for f in session_labels["file"]]
    prefixes = crop_prefixes(session_labels)
    mean = np.concatenate([(loaded.get(s_) or load_cache(cache, s_, a.embed_backbone))[1] for s_ in stems
                           if (cache / (f"{s_}.{a.embed_backbone}.npy" if a.embed_backbone != CLASSIFIER_KEY
                                        else f"{s_}.npz")).exists()]).mean(0)
    videos = []
    for r in labels.itertuples():
        stem = Path(r.file).stem
        df, emb, probs, meta = loaded[stem]
        emb = emb - mean
        emb /= np.linalg.norm(emb, axis=1, keepdims=True) + 1e-8
        scene = r.group in SCENE_GROUPS
        df["flags"] = crop_flags(df, scene, meta["width"] * meta["height"], a.big_ok)
        df["track"] = np.arange(len(df)) if scene else track(
            df["frame"].to_numpy(), df[["x0", "y0", "x1", "y1"]].to_numpy(), emb, meta["step"])
        vid = f"{a.session}_{slug(stem)}"
        videos.append(dict(video_id=vid, prefix=prefixes[vid], path=vdir / r.file, species=r.species,
                           scene=scene, single=getattr(r, "single_species", "") == "1",
                           mixed=getattr(r, "single_species", "") == "mixed",
                           df=df, emb=emb, probs=probs, meta=meta,
                           # near-duplicate removal (--dedup) compares raw DINOv2 embeddings, like mine_frames.py
                           dedup_emb=np.load(cache / f"{stem}.npz")["emb"].astype(np.float32)))
    ov_path = a.overrides or out / "overrides.json"
    ov = json.loads(ov_path.read_text(encoding="utf-8")) if ov_path.exists() else {}
    a.ov = dict(main_track={k: set(x) for k, x in ov.get("main_track", {}).items()},
                reject_track={k: set(x) for k, x in ov.get("reject_track", {}).items()},
                only_track={k: set(x) for k, x in ov.get("only_track", {}).items()},
                review_track={k: set(x) for k, x in ov.get("review_track", {}).items()},
                trust_label=set(ov.get("trust_label", [])), skip=set(ov.get("skip", [])), hold=set(ov.get("hold", [])))
    known = {v["video_id"] for v in videos}
    unknown = sorted({k for x in a.ov.values() for k in x} - known)
    if unknown:
        print(f"WARNING overrides {ov_path}: video ids not in this run: {unknown}")
    if ov:
        print(f"overrides {ov_path}: " + ", ".join(f"{k} {len(x)}" for k, x in a.ov.items()))
    tracks = decide(videos, cls_species, a)
    vdf, tdf = write_outputs(videos, tracks, out, a)

    pd.set_option("display.width", 200)
    print(vdf[["file", "species", "mode", "detections", "tracklets", "keep", "review", "reject", "selected", "held",
               "warning"]].to_string(index=False))
    held = int(vdf.loc[vdf["held"], "selected"].sum())
    print(f"\ntracklets: {tdf['verdict'].value_counts().to_dict() if len(tdf) else {}} | "
          f"training crops: {int(vdf['selected'].sum()) - held} (+{held} held for review) | review page: {out / 'review.html'}")


if __name__ == "__main__":
    main()
