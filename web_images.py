"""
Add internet photos of a session's species to the training frames, checked by the trained models.

Source: iNaturalist (api.inaturalist.org), photos with a Creative Commons license only (attribution kept in the
registry). Captive observations first (aquarium look), then research-grade wild ones. Observations already in the
iNat training / test set (output/inat_aquarium/linear_probe/metadata_all.csv, dataset/inat_*) are skipped, so no
test photo leaks into training.
For every downloaded photo:
    on-device detector boxes (+ the whole photo) -> crop classifier -> the box with the highest p(label species)
    -> keep if p >= --min-p, or the label is in the classifier's top --top-k on a detector box (the iNat label is
       community-checked; the model, which knows these species mostly from aquarium video, must not object)
    -> near-duplicate removal -> at most --per-species diverse photos (farthest point)
    -> dataset/inat_aquarium/<Species>/<YYMMDD>_web_<photo id>.jpg       (common folder; box + 20% margin)
       dataset/coex_aquarium/web_images.csv                                registry: box inside the saved crop,
                                                                           license, attribution, p
<YYMMDD> is the collection date (today), so review_frames.py lists them under that date.
train_crop_classifier.py trains on them as source 'web' (training only, never in the iNat test folds); the folder
a file is in gives its species, so moving or deleting it on the review page is respected.

Usage:
    python web_images.py --session 261119
    python web_images.py --species "Hippocampus whitei" --per-species 60 --dry-run
"""

import argparse
import json
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

import fish_crop as F
import data_sites as S
from extract_frames import DATA, ROOT, farthest_point, same_taxon, species_dir
from mine_frames import Pipeline

API = "https://api.inaturalist.org/v1/observations"
UA = {"User-Agent": "fish-lens-dataset-builder/1.0"}
LICENSES = "cc0,cc-by,cc-by-nc,cc-by-sa,cc-by-nc-sa,cc-by-nd,cc-by-nc-nd"
REGISTRY = DATA / "web_images.csv"
RAW = ROOT / "output" / "web_images" / "raw"
COLUMNS = ["file", "species", "collected", "source", "photo_id", "observation_id", "url", "observation_url",
           "license", "attribution", "captive", "p", "rank", "box_kind", "cx0", "cy0", "cx1", "cy1"]


def api(params: dict) -> dict:
    url = API + "?" + urllib.parse.urlencode(params)
    for attempt in range(4):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
                return json.loads(r.read())
        except Exception:
            time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"iNaturalist API failed: {url}")


def taxon_id(species: str):
    """iNat taxon of a scientific name; iNat may file it under a synonym (Aonyx cinereus -> Lutra cinerea)."""
    rank = "species" if not species.endswith(" sp.") else "genus"
    q = species.removesuffix(" sp.")
    r = json.loads(urllib.request.urlopen(urllib.request.Request(
        "https://api.inaturalist.org/v1/taxa?" + urllib.parse.urlencode(dict(q=q, rank=rank, per_page=5)),
        headers=UA), timeout=60).read())
    time.sleep(1.1)
    hits = r["results"]
    exact = [t for t in hits if t["name"] == q] or [t for t in hits if t.get("matched_term", "").lower() == q.lower()]
    t = (exact or hits or [None])[0]
    return (t["id"], t["name"]) if t else (None, None)


def observations(species: str, want: int, seen_obs: set):
    """Candidate photos (first photo of each observation): captive first, then research-grade.
    Queried by iNat taxon id (descendants included), so synonyms and subspecies count; hybrids do not."""
    out = []
    tid, inat_name = taxon_id(species)
    if tid is None:
        return out, None
    for extra in ({"captive": "true"}, {"quality_grade": "research", "captive": "false"}):
        page = 1
        while len(out) < want:
            r = api(dict(taxon_id=tid, photos="true", photo_license=LICENSES, per_page=200, page=page,
                         order_by="votes", **extra))
            time.sleep(1.1)  # iNat asks for <= 1 request / s
            for o in r["results"]:
                if o["id"] in seen_obs or not o.get("taxon") or o["taxon"].get("rank") == "hybrid" \
                        or " × " in o["taxon"]["name"]:
                    continue
                ph = next((p for p in o.get("photos", []) if p.get("license_code")), None)
                if ph is None:
                    continue
                seen_obs.add(o["id"])
                out.append(dict(photo_id=ph["id"], observation_id=o["id"],
                                url=ph["url"].replace("/square.", "/large."),
                                observation_url=f"https://www.inaturalist.org/observations/{o['id']}",
                                license=ph["license_code"], attribution=ph.get("attribution", ""),
                                captive=bool(o.get("captive"))))
            if page * 200 >= r["total_results"] or not r["results"]:
                break
            page += 1
        if len(out) >= want:
            break
    return out[:want], inat_name


def download(c: dict, d: Path):
    p = d / f"{c['photo_id']}.jpg"
    if not p.exists():
        try:
            with urllib.request.urlopen(urllib.request.Request(c["url"], headers=UA), timeout=60) as r:
                data = r.read()
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(data)
        except Exception:
            return None
    return p


def known_inat():
    """observation ids / photo ids already used by the iNat datasets"""
    obs, photos = set(), set()
    meta = ROOT / "output" / "inat_aquarium" / "linear_probe" / "metadata_all.csv"
    if meta.exists():
        m = pd.read_csv(meta, usecols=["image_path", "observation_id"])
        obs |= set(pd.to_numeric(m["observation_id"], errors="coerce").dropna().astype(int))
        photos |= {Path(p).stem for p in m["image_path"]}
    for d in ("inat_aquarium", "inat_captive"):
        photos |= {p.stem for p in (ROOT / "dataset" / d).glob("*/*.jpg")}
    return obs, photos


@torch.inference_mode()
def best_box(pipe: Pipeline, img, label: str, min_side: int):
    """-> (p(label taxon), box, kind) of the detector box (or whole photo) the classifier finds most like `label`"""
    w, h = img.size
    _, boxes, _ = pipe.det(img)
    cands = [(b, "box") for b in boxes if min(b[2] - b[0], b[3] - b[1]) >= min_side] + [((0, 0, w, h), "whole")]
    e, p = pipe.classify([F.classifier_input(img, b) for b, _ in cands])
    ok = [i for i, s in enumerate(pipe.species) if same_taxon(s, label)]
    pl = p[:, ok].sum(1)
    i = int(pl.argmax())
    rank = int((p[i] > p[i, ok].max()).sum()) + 1
    return float(pl[i]), rank, list(map(float, cands[i][0])), cands[i][1], e[i]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--session", help="species of this session's videos (video_labels.csv)")
    ap.add_argument("--species", nargs="*", help="or these scientific names")
    ap.add_argument("--candidates", type=int, default=150, help="photos downloaded per species")
    ap.add_argument("--per-species", type=int, default=40, help="photos added per species at most")
    ap.add_argument("--min-p", type=float, default=0.5, help="accept: classifier probability of the label species ...")
    ap.add_argument("--top-k", type=int, default=3, help="... or the label within the top k on a detector box")
    ap.add_argument("--dedup", type=float, default=0.95)
    ap.add_argument("--min-side", type=int, default=64)
    ap.add_argument("--date", default=date.today().strftime("%y%m%d"), help="collection date prefix YYMMDD")
    ap.add_argument("--max-side", type=int, default=1024)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    labels = S.read_labels()
    alias, common = S.aliases(), S.common_folders()
    if a.species:
        species = a.species
    elif a.session:
        lab = labels[(labels["session"] == a.session) & (labels["species"] != "")]
        skip = sorted(lab.loc[lab["rank"] != "species", "species"].unique())
        if skip:
            print(f"not species rank, skipped (a web search would mix many species): {skip}")
        species = sorted(lab.loc[lab["rank"] == "species", "species"].unique())
    else:
        raise SystemExit("--session or --species")

    reg = pd.read_csv(REGISTRY, dtype=str, keep_default_na=False) if REGISTRY.exists() else pd.DataFrame(columns=COLUMNS)
    obs_seen, photos_seen = known_inat()
    obs_seen |= set(pd.to_numeric(reg["observation_id"], errors="coerce").dropna().astype(int))
    photos_seen |= set(reg["photo_id"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pipe = Pipeline(device)
    unknown = [s for s in species if not any(same_taxon(x, s) for x in pipe.species)]
    if unknown:
        print(f"not classifier species, skipped (cannot be checked): {unknown}")
    species = [s for s in species if s not in unknown]

    report, new_rows = [], []
    pool = ThreadPoolExecutor(8)
    for sp in tqdm(species, desc="species"):
        obs, inat_name = observations(sp, a.candidates, obs_seen)
        cands = [c for c in obs if str(c["photo_id"]) not in photos_seen]
        paths = list(pool.map(lambda c: download(c, RAW / species_dir(sp)), cands))
        acc, embs = [], []
        for c, p in zip(cands, paths):
            if p is None:
                continue
            try:
                img = F.load_rgb(p)
            except Exception:
                continue
            pl, rank, box, kind, e = best_box(pipe, img, sp, a.min_side)
            # the iNat label is community-checked; the model only has to agree (p) or at least not object (top-k on
            # a detected box): it knows these species mostly from aquarium video, so wild / hand-held photos score low
            if pl >= a.min_p or (rank <= a.top_k and kind == "box"):
                acc.append(dict(c, path=p, p=pl, rank=rank, box=box, box_kind=kind, size=img.size))
                embs.append(e)
        n_acc = len(acc)
        sel = []
        if acc:
            E = np.stack(embs)
            for i in np.argsort([-x["p"] for x in acc]):
                if not sel or (E[sel] @ E[i]).max() < a.dedup:
                    sel.append(int(i))
            if len(sel) > a.per_species:
                sel = [sel[j] for j in farthest_point(E[sel], a.per_species)]
        report.append(dict(species=sp, inat=inat_name if inat_name != sp else "", candidates=len(cands), downloaded=sum(p is not None for p in paths),
                           confirmed=n_acc, added=len(sel), p_ge_min=sum(acc[i]["p"] >= a.min_p for i in sel),
                           captive=sum(acc[i]["captive"] for i in sel),
                           p_med=round(float(np.median([acc[i]["p"] for i in sel])), 3) if sel else np.nan))
        if a.dry_run:
            continue
        for i in sel:
            x = acc[i]
            img = F.load_rgb(x["path"])
            w, h = img.size
            x0, y0, x1, y1 = x["box"]
            if x["box_kind"] == "whole":
                c = (0, 0, w, h)
            else:
                dx, dy = (x1 - x0) * F.SAVE_PAD, (y1 - y0) * F.SAVE_PAD
                c = (int(max(0, x0 - dx)), int(max(0, y0 - dy)), int(min(w, x1 + dx)), int(min(h, y1 + dy)))
            crop = img.crop(c)
            s = min(1.0, a.max_side / max(crop.size))
            if s < 1:
                crop = crop.resize((round(crop.width * s), round(crop.height * s)), resample=3)
            name = f"{a.date}_web_{x['photo_id']}.jpg"
            dst = S.COMMON / S.common_folder_for(species_dir(sp), common, alias) / name
            dst.parent.mkdir(parents=True, exist_ok=True)
            crop.save(dst, quality=95)
            new_rows.append(dict(file=name, species=sp, collected=a.date, source="inaturalist",
                                 photo_id=x["photo_id"], observation_id=x["observation_id"], url=x["url"],
                                 observation_url=x["observation_url"], license=x["license"],
                                 attribution=x["attribution"], captive=x["captive"], p=round(x["p"], 3), rank=x["rank"],
                                 box_kind=x["box_kind"],
                                 cx0=round((x0 - c[0]) * s, 1), cy0=round((y0 - c[1]) * s, 1),
                                 cx1=round((x1 - c[0]) * s, 1), cy1=round((y1 - c[1]) * s, 1)))

    rep = pd.DataFrame(report)
    pd.set_option("display.width", 200)
    print(rep.to_string(index=False))
    print(f"\nadded {int(rep['added'].sum()) if len(rep) else 0} photos" + (" (dry run)" if a.dry_run else ""))
    if not a.dry_run and new_rows:
        reg = pd.concat([reg, pd.DataFrame(new_rows).astype(str)], ignore_index=True)
        reg.to_csv(REGISTRY, index=False, encoding="utf-8")
        rep.to_csv(ROOT / "output" / "web_images" / f"report_{a.date}.csv", index=False, encoding="utf-8")
        print(f"registry: {REGISTRY}")


if __name__ == "__main__":
    main()
