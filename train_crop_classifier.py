"""
Crop classifier (step 2 of the crop pipeline): evaluate against the full-photo baseline, then train the final head.

Samples (where the data lives: data_sites.py)
    iNat      dataset/inat_aquarium_crops (crop_inat.py), group = iNat aquarium/location group; the species is the
              folder its photo is in now (dataset/inat_aquarium/<Species>/: moved by hand -> that folder's species)
    coex      video crops (extract_frames.py / mine_frames.py), group = video, of every session in video_labels.csv:
                aquarium sites  dataset/coex_aquarium/frames, dataset/busan_aquarium/frames (manifest rows selected)
                common folder   dataset/inat_aquarium/<Species>/<session>_* (internet video, e.g. YouTube 261204)
              + hand-made screenshots dataset/inat_aquarium/<Species>/ss_*.png (whole image = the fish),
                group = species folder
    web       dataset/inat_aquarium/<Species>/<YYMMDD>_web_*.jpg (web_images.py, box in web_images.csv), training only
    uploads   <YYMMDD>_up_*, photos dropped on the review page (review_frames.py), in an aquarium site's frames/<Species>/
              (source coex) or the common folder (source web); box = the trained detector's, see upload_samples
              classes: every species folder holding such photos is a class, whatever its rank; to leave one out, take
              its photos out (a common-folder folder spelled the iNaturalist way trains as species_alias.csv says)
Views     every crop is embedded as the canonical classifier input (fish_crop rule: box + 10%, letterboxed)
          plus N_AUG jittered views (each side expanded 0-20% independently, random horizontal flip)
Model     frozen DINOv2 ViT-S/14 -> L2-normalized embedding -> logistic regression (C fixed, balanced)

Evaluation (same 5 StratifiedGroupKFold folds over iNat aquarium groups as linear_probe.py)
    E0  full photo (Resize 256 / CenterCrop 224, the current model)   -> full photo
    E1  crop, canonical view only                                      -> crop
    E2  crop + jittered views                                          -> crop
    E3  E2 + all coex video crops in every training fold               -> crop (iNat test photos)
    E4  domain shift: train on all iNat (E0 / E2 setup) -> coex video crops of the species both sources share

Usage:
    python train_crop_classifier.py            # evaluate + train final head
    python train_crop_classifier.py --no-eval
    python train_crop_classifier.py --until 261204   # only data collected up to 2026-12-04: coex sessions, dated
                                                      # screenshots, web photos and uploads after it are left out
Outputs:
    output/classifier/dinov2_vits14_crop/{head.pt, labels.json, config.json}
    output/classifier_crops/{samples.csv, views.npy, eval.json, eval_summary.txt}
    output/classifier_crops/upload_boxes.csv         the box found in every uploaded photo (kept between runs)
"""

import argparse
import hashlib
import json
import random
import re
import time
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torchvision.transforms as T
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, top_k_accuracy_score
from sklearn.model_selection import StratifiedGroupKFold
from tqdm import tqdm

import data_sites as S
import fish_crop as F
from backbones import IMAGENET_MEAN, IMAGENET_STD, load_backbone

ROOT = Path(__file__).resolve().parent
KEY = "dinov2_vits14"
OUT_KEY = "dinov2_vits14_crop"
WORK = ROOT / "output" / "classifier_crops"
N_AUG = 4
JITTER = 0.2
C = 10.0
SEED = 42
NORM = T.Compose([T.ToTensor(), T.Normalize(IMAGENET_MEAN, IMAGENET_STD)])


# ----------------------------------------------------------------------------------------------- samples

def species_info() -> tuple[pd.DataFrame, dict]:
    """Species table (data_sites.species_table: the label tables, the iNat classes, species.csv) and folder -> species."""
    info = S.species_table()
    return info, {S.slug(s): s for s in info.index}


def folder_species(folder: Path, by_dir: dict, alias: dict) -> str:
    """Species of the folder a photo is in: an aquarium site's frames/<Species>, or a common-folder <Species> (maybe
    spelled the iNaturalist way: species_alias.csv)."""
    name = S.common_class_dir(folder.name, alias) if folder.parent == S.COMMON else folder.name
    sp = by_dir.get(name)
    if sp is None:
        raise SystemExit(f"{folder.relative_to(ROOT).as_posix()}: species not in video_labels.csv / species_info.csv / "
                         f"species.csv")
    return sp


def photo_files(pattern: str) -> list[Path]:
    """Photos matching `pattern` in the common folder's species folders and (older layout) the aquarium sites' frames/."""
    bases = [S.COMMON, *(S.frames_dir(s) for s in S.SITES)]
    return sorted(p for b in bases if b.is_dir() for p in b.glob(f"*/{pattern}")
                  if p.suffix.lower() in S.EXTS and not p.parent.name.startswith("_"))


def collected_on(name: str) -> str | None:
    """YYMMDD a photo was collected on, from its name: screenshot ss_<Species>_YYYYMMDD_HHMMSS.png, web photo
    YYMMDD_web_<id>.jpg or uploaded photo YYMMDD_up_<name>; None when the name carries no date."""
    m = re.search(r"_(\d{8})_\d{6}\.", name) if name.startswith("ss_") else re.match(r"(\d{6})_(?:web|up)_", name)
    return None if m is None else m.group(1)[-6:]


def coex_samples(until: str | None = None) -> pd.DataFrame:
    """Video crops in training, of every session (source 'coex' = aquarium video, whatever the site). The species is
    the folder the crop is in (a crop moved by hand to another species folder takes that folder's label; a deleted crop
    is dropped); the box comes from the session's manifest.
        aquarium site (coex, busan)  manifest rows selected and in that site's frames/
        common folder (internet)     the session's crops lying in dataset/inat_aquarium/<Species>/, found by file name:
                                     the review page moves them in and out of it without touching the manifest
    until: YYMMDD, sessions named after it are left out (their crops stay where they are, they are only not read)."""
    labels = S.read_labels()
    info, by_dir = species_info()
    alias = S.aliases()
    rows = []
    for session in sorted(labels["session"].unique()):
        if until and session > until:
            continue
        out = S.session_out(session)
        man = pd.read_csv(out / "manifest.csv", keep_default_na=False, low_memory=False)
        if S.session_site(session, labels) == "common":
            by_name = {Path(r.dest.replace("\\", "/")).name: r for r in man[man["dest"] != ""].itertuples()}
            crops = [(p, by_name[p.name]) for p in sorted(S.COMMON.glob(f"*/{session}_*.jpg")) if p.name in by_name]
        else:
            man = man[(man["selected"].astype(str) == "True") & man["dest"].str.contains("frames")]
            crops = [(ROOT / r.dest.replace("\\", "/"), r) for r in man.itertuples()]
        lab = labels[labels["session"] == session].copy()
        lab["stem"] = lab["file"].map(lambda f: Path(f).stem)
        meta = {s: json.loads((out / "cache" / f"{s}.json").read_text(encoding="utf-8")) for s in lab["stem"]}
        by_vid = {f"{session}_{S.slug(s)}": (s, r) for s, r in zip(lab["stem"], lab.itertuples())}
        for path, r in crops:
            stem, lr = by_vid[r.video_id]
            w, h = meta[stem]["width"], meta[stem]["height"]
            box = [float(r.x0), float(r.y0), float(r.x1), float(r.y1)]
            scene = lr.group == "coral"
            pad = 0.0 if scene else 0.2
            dx, dy = (box[2] - box[0]) * pad, (box[3] - box[1]) * pad  # extract_frames.pad_box
            c0, c1 = int(max(0, box[0] - dx)), int(max(0, box[1] - dy))
            c2, c3 = int(min(w, box[2] + dx)), int(min(h, box[3] + dy))
            if not path.exists():
                continue
            sp = folder_species(path.parent, by_dir, alias)
            with Image.open(path) as im:
                sw, sh = im.size
            s = sw / (c2 - c0)  # saved crops above 1024 px were downscaled
            rows.append(dict(source="coex", crop_path=path.relative_to(ROOT).as_posix(), species=sp,
                             rank=info.at[sp, "rank"], family=info.at[sp, "family"], group=r.video_id, common_name="",
                             cx0=(box[0] - c0) * s, cy0=(box[1] - c1) * s, cx1=(box[2] - c0) * s,
                             cy1=(box[3] - c1) * s, scene=scene))
    return pd.DataFrame(rows)


def screenshot_samples(until: str | None = None) -> pd.DataFrame:
    """Hand-made screenshots dataset/inat_aquarium/<Species>/ss_*.png: already cropped to the fish, so the box is the
    whole image. The folder gives the species (data_sites.species_table).
    Group = species: the screenshots of a species usually come from the same footage.
    until: YYMMDD, screenshots dated after it are left out (an undated name is kept)."""
    info, by_dir = species_info()
    alias = S.aliases()
    rows = []
    for p in photo_files("ss_*"):
        if until and (collected_on(p.name) or "") > until:
            continue
        sp = folder_species(p.parent, by_dir, alias)
        with Image.open(p) as im:
            w, h = im.size
        rows.append(dict(source="coex", kind="screenshot", crop_path=p.relative_to(ROOT).as_posix(), species=sp,
                         rank=info.at[sp, "rank"], family=info.at[sp, "family"], group=f"ss_{S.slug(sp)}",
                         common_name="", cx0=0.0, cy0=0.0, cx1=float(w), cy1=float(h), scene=False))
    return pd.DataFrame(rows)


def web_samples(until: str | None = None) -> pd.DataFrame:
    """Internet photos dataset/inat_aquarium/<Species>/<YYMMDD>_web_<photo id>.jpg (web_images.py): the box inside the
    saved crop comes from dataset/coex_aquarium/web_images.csv, the species from the folder the file is in (deleted by
    hand on the review page -> respected). Training only: source 'web' is in no test fold.
    until: YYMMDD, photos fetched after it are left out."""
    reg_csv = S.COEX / "web_images.csv"
    if not reg_csv.exists():
        return pd.DataFrame()
    reg = pd.read_csv(reg_csv, dtype=str, keep_default_na=False).drop_duplicates("file").set_index("file")
    info, by_dir = species_info()
    alias = S.aliases()
    rows = []
    for p in photo_files("[0-9][0-9][0-9][0-9][0-9][0-9]_web_*.jpg"):
        if p.name not in reg.index or (until and collected_on(p.name) > until):
            continue
        sp = folder_species(p.parent, by_dir, alias)
        r = reg.loc[p.name]
        rows.append(dict(source="web", kind="web", crop_path=p.relative_to(ROOT).as_posix(), species=sp,
                         rank=info.at[sp, "rank"], family=info.at[sp, "family"], group=f"web_{S.slug(sp)}",
                         common_name="", cx0=float(r["cx0"]), cy0=float(r["cy0"]), cx1=float(r["cx1"]),
                         cy1=float(r["cy1"]), scene=False))
    return pd.DataFrame(rows)


UPLOAD_BOXES = WORK / "upload_boxes.csv"
SMALL_BOX, SMALL_SIDE = 0.15, 64  # of the photo's area; px, the shortest side web_images.py / extract_frames.py accept


def upload_box(pipe, img: Image.Image, species: str):
    """-> (box, "box" | "whole") of the labelled fish in an uploaded photo: the on-device detector's box with the highest
    confidence x sqrt(area) (fish_crop.main_box_index, the rule of the app); with several boxes also x p(species) of the
    current classifier, when it knows the species, so that a bigger tank-mate is not taken.
    "whole": the whole photo, as for the hand-made screenshots. Without a box, and instead of a box under SMALL_BOX of
    the photo unless its short side has SMALL_SIDE px and the classifier finds it more like the species than the whole
    photo. In a tight screenshot such a box is a fin, a bubble or a tank-mate (all 61 found in the 915 screenshots + 53
    uploads of 2026-12-17; 60 of them are dropped), in a photo of a whole tank it is mostly the fish (543 of 628
    such boxes in the iNat photos removed as fish_small are kept)."""
    w, h = img.size
    whole = [0.0, 0.0, float(w), float(h)]
    _, boxes, scores = pipe.det(img)
    if not len(boxes):
        return whole, "whole"
    k = pipe.species.index(species) if species in pipe.species else None
    if len(boxes) > 1 and k is not None:
        scores = scores * pipe.classify([F.classifier_input(img, b) for b in boxes])[1][:, k]
    b = boxes[F.main_box_index(boxes, scores, w, h)]
    if (b[2] - b[0]) * (b[3] - b[1]) < SMALL_BOX * w * h:
        if k is None or min(b[2] - b[0], b[3] - b[1]) < SMALL_SIDE:
            return whole, "whole"
        p_box, p_whole = pipe.classify([F.classifier_input(img, b), F.classifier_input(img, None)])[1][:, k]
        if p_box <= p_whole:
            return whole, "whole"
    return [round(float(v), 1) for v in b], "box"


def upload_samples(until: str | None = None) -> pd.DataFrame:
    """Photos dropped on the review page, <YYMMDD>_up_<name>: in an aquarium site's frames/<Species>/ (source coex, like
    the screenshots) or the common folder (source web: in no test fold, they may come from the internet). The folder
    gives the species. They are saved as dropped, a whole tank or a tight screenshot alike, so upload_box finds the fish
    once per photo content and species (UPLOAD_BOXES); a coral keeps the whole photo, as in the coral videos.
    until: YYMMDD, photos filed under a later date are left out."""
    files = [p for p in photo_files("[0-9][0-9][0-9][0-9][0-9][0-9]_up_*") if not until or collected_on(p.name) <= until]
    if not files:
        return pd.DataFrame()
    info, by_dir = species_info()
    alias = S.aliases()
    labels = S.read_labels()
    corals = set(labels.loc[labels["group"] == "coral", "species"])
    old = pd.read_csv(UPLOAD_BOXES, keep_default_na=False) if UPLOAD_BOXES.exists() else pd.DataFrame()
    known = {(r["sha1"], r["species"]): r for r in old.to_dict("records")}
    pipe, rows, found, used_keys = None, [], [], []
    for p in files:
        sp = folder_species(p.parent, by_dir, alias)
        key = (hashlib.sha1(p.read_bytes()).hexdigest(), sp)
        r = known.get(key)
        if r is None:
            img = F.load_rgb(p)
            if sp in corals:
                box, used = [0.0, 0.0, float(img.width), float(img.height)], "whole"
            else:
                if pipe is None:
                    from mine_frames import Pipeline
                    pipe = Pipeline(torch.device("cuda" if torch.cuda.is_available() else "cpu"))
                box, used = upload_box(pipe, img, sp)
            r = known[key] = dict(file=p.relative_to(ROOT).as_posix(), species=sp, sha1=key[0], width=img.width,
                                  height=img.height, used=used, x0=box[0], y0=box[1], x1=box[2], y1=box[3])
            found.append(r)
        used_keys.append(key)
        rows.append(dict(source="web" if p.parent.parent == S.COMMON else "coex", kind="upload",
                         crop_path=p.relative_to(ROOT).as_posix(), species=sp, rank=info.at[sp, "rank"],
                         family=info.at[sp, "family"], group=f"up_{S.slug(sp)}", common_name="", cx0=float(r["x0"]),
                         cy0=float(r["y0"]), cx1=float(r["x1"]), cy1=float(r["y1"]), scene=sp in corals))
    if found:
        UPLOAD_BOXES.parent.mkdir(parents=True, exist_ok=True)
        pd.concat([old, pd.DataFrame(found)], ignore_index=True).to_csv(UPLOAD_BOXES, index=False, encoding="utf-8")
    whole = sum(known[k]["used"] == "whole" for k in used_keys)
    print(f"uploaded photos: {len(rows)} ({len(found)} new), {whole} of them used whole | boxes: "
          f"{UPLOAD_BOXES.relative_to(ROOT).as_posix()}")
    return pd.DataFrame(rows)


def inat_full_embeddings(image_paths) -> np.ndarray:
    """L2-normalized full-photo embeddings (linear_probe.py) of these iNat photos, in this order."""
    full = np.load(ROOT / "output" / "inat_aquarium" / "linear_probe" / "embeddings_all.npy").astype(np.float32)
    meta = pd.read_csv(ROOT / "output" / "inat_aquarium" / "linear_probe" / "metadata_all.csv", usecols=["image_path"])
    full = full[pd.Series(np.arange(len(meta)), index=meta["image_path"])[list(image_paths)].to_numpy()]
    return full / np.linalg.norm(full, axis=1, keepdims=True)


def build_samples(until: str | None = None) -> pd.DataFrame:
    boxes = pd.read_csv(ROOT / "output" / "inat_aquarium" / "crops" / "boxes.csv")
    meta = pd.read_csv(ROOT / "output" / "inat_aquarium" / "linear_probe" / "metadata_all.csv",
                       usecols=["image_path", "family", "korean_name"])
    inat = boxes.merge(meta, on="image_path", how="left", validate="1:1")
    # a photo deleted from dataset/inat_aquarium/<Species>/ (manual review) leaves training with its crop;
    # one moved to another species folder stays, as that species (image_path stays its key in the iNat tables)
    now = S.inat_photos(inat["image_path"])
    inat = inat[inat["image_path"].isin(now)].copy()
    # class names follow the COEX video filenames: iNat names of the same species are renamed (merged) to them
    alias = pd.read_csv(ROOT / "dataset" / "coex_aquarium" / "species_alias.csv", dtype=str, keep_default_na=False)
    inat["species"] = inat["species"].replace(dict(zip(alias["alias"], alias["species"])))
    moved = [i for i, p in inat["image_path"].items() if now[p] != p]
    if moved:
        info, by_dir = species_info()
        sp = [folder_species((ROOT / now[p]).parent, by_dir, S.aliases()) for p in inat.loc[moved, "image_path"]]
        inat.loc[moved, "species"] = sp
        inat.loc[moved, "family"] = [info.at[s, "family"] for s in sp]
        inat.loc[moved, "korean_name"] = [info.at[s, "common_name"] for s in sp]
    inat = pd.DataFrame(dict(source="inat", crop_path=inat["crop_path"], image_path=inat["image_path"],
                             species=inat["species"], rank="species", family=inat["family"],
                             group="inat_" + inat["place_group"].astype(str), common_name=inat["korean_name"],
                             cx0=inat["cx0"], cy0=inat["cy0"], cx1=inat["cx1"], cy1=inat["cy1"], scene=False,
                             no_box=inat["method"] == "none"))
    coex = pd.concat([coex_samples(until).assign(kind="video"), screenshot_samples(until)], ignore_index=True)
    df = pd.concat([inat, coex, web_samples(until), upload_samples(until)], ignore_index=True)
    df["no_box"] = df["no_box"].fillna(False).astype(bool)
    return df


# ----------------------------------------------------------------------------------------------- views

def views_of(img: Image.Image, box, rng: random.Random, n_aug: int):
    out = [F.classifier_input(img, box)]
    w, h = img.size
    bw, bh = box[2] - box[0], box[3] - box[1]
    for _ in range(n_aug):
        j = [rng.uniform(0, JITTER) for _ in range(4)]
        b = [max(0, box[0] - j[0] * bw), max(0, box[1] - j[1] * bh), min(w, box[2] + j[2] * bw), min(h, box[3] + j[3] * bh)]
        v = F.classifier_input(img, b, pad=0.0)
        out.append(v.transpose(Image.FLIP_LEFT_RIGHT) if rng.random() < 0.5 else v)
    return out


def row_rng(crop_path: str) -> random.Random:
    """Jitter RNG of one crop, seeded by its path: a crop's views do not depend on the other rows, so cached
    views stay valid when crops are added or removed."""
    return random.Random(f"{SEED}:{crop_path}")


@torch.inference_mode()
def embed_views(df: pd.DataFrame, n_aug: int, device, key: str = KEY) -> np.ndarray:
    """[len(df), 1 + n_aug, dim] L2-normalized views. Decoding and view building run on every CPU core (the GPU
    otherwise waits on them); the backbone runs on the GPU in batches of 256 views.
    key: another backbone of backbones.BACKBONES (train_crop_backbone.py); the views themselves do not change."""
    import os
    from concurrent.futures import ThreadPoolExecutor
    bb = load_backbone(key, device)
    V = 1 + n_aug
    emb = np.zeros((len(df), V, bb.dim), np.float16)
    if not len(df):
        return emb
    buf, idx = [], []

    def flush():
        x = torch.stack(buf).to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=bb.amp):
            e = bb.model(x).float()
        e = (e / e.norm(dim=1, keepdim=True)).cpu().numpy()
        for (i, v), row in zip(idx, e):
            emb[i, v] = row
        buf.clear()
        idx.clear()

    def prepare(r):
        img = F.load_rgb(ROOT / r.crop_path)
        return [NORM(im) for im in views_of(img, [r.cx0, r.cy0, r.cx1, r.cy1], row_rng(r.crop_path), n_aug)]

    rows = list(df.itertuples())
    chunk = 256  # bounded read-ahead: decoding every row up front fills the RAM
    with ThreadPoolExecutor(os.cpu_count() or 4) as pool:
        pending = pool.map(prepare, rows[:chunk])
        bar = tqdm(total=len(rows), desc="embed views")
        for k in range(0, len(rows), chunk):
            done = list(pending)
            if k + chunk < len(rows):
                pending = pool.map(prepare, rows[k + chunk:k + 2 * chunk])  # next chunk decodes while the GPU runs
            for j, views in enumerate(done):
                for v, t in enumerate(views):
                    buf.append(t)
                    idx.append((k + j, v))
                if len(buf) >= 256:
                    flush()
            bar.update(len(done))
        bar.close()
    if buf:
        flush()
    return emb


VIEW_KEY = ["crop_path", "cx0", "cy0", "cx1", "cy1"]


def cached_views(df: pd.DataFrame, device, re_embed: bool) -> np.ndarray:
    """Views of every sample, reusing output/classifier_crops/views.npy for crops that did not change: same path,
    same box, file not modified since the cache was written. Only new or changed crops are embedded."""
    cache_csv, cache_npy = WORK / "samples.csv", WORK / "views.npy"
    V = 1 + N_AUG
    reuse = np.full(len(df), -1)
    old_emb, n_old = None, -1
    if not re_embed and cache_csv.exists() and cache_npy.exists():
        old_emb = np.load(cache_npy)  # in RAM, not memory-mapped: Windows cannot replace a mapped file below
        old = pd.read_csv(cache_csv, usecols=VIEW_KEY, low_memory=False)
        n_old = len(old)
        if old_emb.shape[0] == len(old) and old_emb.shape[1] == V:
            stamp = cache_npy.stat().st_mtime
            key = lambda d: list(zip(d["crop_path"], *(d[c].astype(float).round(2) for c in VIEW_KEY[1:])))
            pos = {k: i for i, k in enumerate(key(old))}
            for i, (k, path) in enumerate(zip(key(df), df["crop_path"])):
                j = pos.get(k)
                if j is not None:
                    f = ROOT / path
                    if f.exists() and f.stat().st_mtime < stamp:
                        reuse[i] = j
    hit = reuse >= 0
    todo = np.flatnonzero(~hit)
    print(f"views: {int(hit.sum())} crops from the cache, {len(todo)} to embed")
    if hit.all():
        emb = old_emb[reuse]
    else:
        new = embed_views(df.iloc[todo], N_AUG, device)
        emb = np.zeros((len(df),) + new.shape[1:], np.float16)
        if hit.any():
            emb[hit] = old_emb[reuse[hit]]
        emb[todo] = new
    del old_emb
    if not (hit.all() and np.array_equal(reuse, np.arange(n_old))):  # cache already holds exactly these rows
        tmp = cache_npy.with_name("views_tmp.npy")
        np.save(tmp, emb)
        tmp.replace(cache_npy)
        df.to_csv(cache_csv, index=False, encoding="utf-8")
    return emb


# ----------------------------------------------------------------------------------------------- eval

def fit(X, y):
    clf = LogisticRegression(C=C, max_iter=3000, class_weight="balanced")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        clf.fit(X, y)
    return clf


def scores(clf, X, y, n_classes):
    proba = np.zeros((len(X), n_classes))
    proba[:, clf.classes_] = clf.predict_proba(X)
    pred = proba.argmax(1)
    return dict(top1=float((pred == y).mean()),
                top5=float(top_k_accuracy_score(y, proba, k=5, labels=np.arange(n_classes))),
                macro_f1=float(f1_score(y, pred, average="macro", labels=np.unique(y)))), pred


def evaluate(df, emb, full_emb):
    species = sorted(df["species"].unique())
    cid = {s: i for i, s in enumerate(species)}
    y = df["species"].map(cid).to_numpy()
    n = len(species)
    inat = np.flatnonzero(df["source"] == "inat")
    coex = np.flatnonzero(df["source"] == "coex")
    V = emb.shape[1]
    canon = emb[:, 0].astype(np.float32)
    allv = lambda idx: (emb[idx].reshape(-1, emb.shape[2]).astype(np.float32), np.repeat(y[idx], V))

    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    res = {k: [] for k in ("E0_full_photo", "E1_crop", "E2_crop_jitter", "E3_crop_jitter_plus_coex")}
    t0 = time.time()
    for k, (tr, te) in enumerate(cv.split(inat, y[inat], df["group"].to_numpy()[inat])):
        tr, te = inat[tr], inat[te]
        s0, _ = scores(fit(full_emb[tr], y[tr]), full_emb[te], y[te], n)
        s1, _ = scores(fit(canon[tr], y[tr]), canon[te], y[te], n)
        Xa, ya = allv(tr)
        s2, _ = scores(fit(Xa, ya), canon[te], y[te], n)
        Xb, yb = allv(np.concatenate([tr, coex]))
        s3, _ = scores(fit(Xb, yb), canon[te], y[te], n)
        for key, s in zip(res, (s0, s1, s2, s3)):
            res[key].append(s)
        print(f"  fold {k}: " + "  ".join(f"{key.split('_')[0]} top1 {s['top1']:.3f}" for key, s in zip(res, (s0, s1, s2, s3)))
              + f"  ({time.time() - t0:.0f}s)", flush=True)

    # E4: domain shift to the coex videos for the species both sources share
    shared = sorted(set(df.loc[inat, "species"]) & set(df.loc[coex, "species"]))
    te = coex[df.loc[coex, "species"].isin(shared).to_numpy()]
    m_full = fit(full_emb[inat], y[inat])
    Xa, ya = allv(inat)
    m_crop = fit(Xa, ya)
    e4_full, _ = scores(m_full, canon[te], y[te], n)
    e4_crop, pred = scores(m_crop, canon[te], y[te], n)
    per_sp = pd.DataFrame({"species": df.loc[te, "species"].to_numpy(), "ok": pred == y[te]}) \
        .groupby("species")["ok"].agg(["mean", "size"]).round(3)
    summary = {k: {m: (float(np.mean([f[m] for f in v])), float(np.std([f[m] for f in v])))
                   for m in ("top1", "top5", "macro_f1")} for k, v in res.items()}
    summary["E4_coex_shared_species"] = {
        "species": shared, "n_crops": int(len(te)),
        "model_full_photo_on_coex_crops": e4_full, "model_crop_on_coex_crops": e4_crop,
        "per_species_crop_model": per_sp.reset_index().to_dict("records")}
    return summary, res


# ----------------------------------------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--no-eval", action="store_true")
    ap.add_argument("--re-embed", action="store_true")
    ap.add_argument("--until", metavar="YYMMDD", help="leave out data collected after this day (sessions under "
                                                      "review); the files stay where they are")
    a = ap.parse_args()
    if a.until and not re.fullmatch(r"\d{6}", a.until):
        ap.error("--until takes YYMMDD, e.g. 261204")
    WORK.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    df = build_samples(a.until)
    if a.until:
        video = df["kind"] == "video"
        print(f"data until {a.until}: coex sessions "
              f"{', '.join(sorted(df.loc[video, 'group'].str[:6].unique()))}")
    emb = cached_views(df, device, a.re_embed)
    counts = df.groupby("source").agg(crops=("species", "size"), species=("species", "nunique"), groups=("group", "nunique"))
    print(counts.to_string())
    print(f"classes: {df['species'].nunique()} | views per crop: {emb.shape[1]} | iNat photos without a box: "
          f"{df.loc[df['source'] == 'inat', 'no_box'].mean():.1%}")

    if not a.no_eval:
        # baseline embeddings: the current model's full-photo input, same photo order as linear_probe
        inat = (df["source"] == "inat").to_numpy()
        full = inat_full_embeddings(df.loc[inat, "image_path"])
        full_emb = np.zeros((len(df), full.shape[1]), np.float32)
        full_emb[inat] = full
        summary, folds = evaluate(df, emb, full_emb)
        (WORK / "eval.json").write_text(json.dumps({"summary": summary, "folds": folds, "C": C, "n_aug": N_AUG,
                                                    "jitter": JITTER}, indent=2, ensure_ascii=False), encoding="utf-8")
        lines = ["iNat test photos, 5 folds split by aquarium (mean ± std):",
                 "  experiment                      top1           top5           macro-F1"]
        for k, v in summary.items():
            if k.startswith("E4"):
                continue
            lines.append(f"  {k:30s}  " + "  ".join(f"{v[m][0]:.3f} ± {v[m][1]:.3f}" for m in ("top1", "top5", "macro_f1")))
        e4 = summary["E4_coex_shared_species"]
        lines += ["", f"E4 coex video crops of the {len(e4['species'])} shared species ({e4['n_crops']} crops), trained on iNat only:",
                  f"  full-photo model : top1 {e4['model_full_photo_on_coex_crops']['top1']:.3f}  "
                  f"top5 {e4['model_full_photo_on_coex_crops']['top5']:.3f}",
                  f"  crop model       : top1 {e4['model_crop_on_coex_crops']['top1']:.3f}  "
                  f"top5 {e4['model_crop_on_coex_crops']['top5']:.3f}",
                  *[f"    {r['species']:28s} {r['mean']:.3f} (n={r['size']})" for r in e4["per_species_crop_model"]]]
        print("\n".join(lines))
        (WORK / "eval_summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Final heads on everything. The jittered views did not help in any test (iNat crops, coex video crops, crops
    # from the on-device detector - eval_pipeline.py / train_detector.py), so the crop head uses the canonical view.
    # Deployed prediction = mean of two heads on the same backbone (eval_pipeline.py: best label-free strategy):
    #   head.pt       crop head  : classifier_input(photo, detector main box)
    #   head_full.pt  photo head : the whole photo, Resize 256 / CenterCrop 224 (the previous model's input);
    #                 coex video species have no clean whole frames (tank-mates in view), their crops stand in
    #                 as close-up photos
    species = sorted(df["species"].unique())
    cid = {s: i for i, s in enumerate(species)}
    y = df["species"].map(cid).to_numpy()
    out = ROOT / "output" / "classifier" / OUT_KEY
    out.mkdir(parents=True, exist_ok=True)
    full_X = emb[:, 0].astype(np.float32).copy()
    inat = (df["source"] == "inat").to_numpy()
    full_X[inat] = inat_full_embeddings(df.loc[inat, "image_path"])
    for name, X in (("head.pt", emb[:, 0].astype(np.float32)), ("head_full.pt", full_X)):
        clf = fit(X, y)
        head = torch.nn.Linear(X.shape[1], len(species))
        with torch.no_grad():
            head.weight.copy_(torch.from_numpy(clf.coef_).float())
            head.bias.copy_(torch.from_numpy(clf.intercept_).float())
        torch.save(head.state_dict(), out / name)
    first = df.drop_duplicates("species").set_index("species")
    labels = [{"index": i, "species": s, "family": first.loc[s, "family"] if isinstance(first.loc[s, "family"], str) else "",
               "common_name": first.loc[s, "common_name"] if isinstance(first.loc[s, "common_name"], str) else "",
               "train_crops": int((y == i).sum()),
               "sources": sorted(df.loc[df["species"] == s, "source"].unique().tolist())} for i, s in enumerate(species)]
    (out / "labels.json").write_text(json.dumps(labels, indent=2, ensure_ascii=False), encoding="utf-8")
    config = {
        "backbone": {"key": KEY, "torch_hub": ["facebookresearch/dinov2", KEY]},
        "embedding_dim": int(X.shape[1]), "num_classes": len(species),
        "input": {"crop (head.pt)": "fish_crop.classifier_input(photo, box): box expanded by 10% per side (clamped), "
                                    "letterboxed to 224x224 with the ImageNet-mean color, bicubic; box = detector main "
                                    "box, or the whole photo",
                  "photo (head_full.pt)": "whole photo: Resize(256, bicubic) -> CenterCrop(224)"},
        "prediction": "probabilities = (softmax(head(crop embedding)) + softmax(head_full(photo embedding))) / 2",
        "embedding_postprocess": "L2-normalize, then head; probabilities = softmax(logits)",
        "training": {"crops": int(len(df)), "views_used": "canonical only", "C": C,
                     "class_weight": "balanced", "sources": counts.reset_index().to_dict("records"),
                     "data_until": a.until, "coex_sessions": sorted(df.loc[df["kind"] == "video", "group"].str[:6].unique())},
        "evaluation": json.loads((WORK / "eval.json").read_text(encoding="utf-8"))["summary"]
        if (WORK / "eval.json").exists() else None,
        "evaluation_note": "E1-E3 test on label-aware crops (the box was chosen with the label): optimistic. The "
                           "deployable numbers are in output/detector/dinov2_vits14_336/pipeline_strategies.json",
    }
    config["trained_at"] = datetime.now().astimezone().isoformat(timespec="seconds")
    (out / "config.json").write_text(json.dumps(config, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    print(f"saved {out.relative_to(ROOT).as_posix()}/head.pt + head_full.pt ({len(species)} classes)")


if __name__ == "__main__":
    main()
