"""
Make every file name in the aquarium sites' frames/<Species>/ (dataset/coex_aquarium, dataset/busan_aquarium:
data_sites.py) match its folder, in the formats training reads:
    video crops   <session>_<Species>[_k]_f<frame>_t<track>.jpg     (own video of the folder's label)
                  <session>_<Species>_m<k>_f<frame>_t<track>.jpg    (crop moved by hand from another video's folder)
    screenshots   ss_<Species>_<YYYYMMDD>_<HHMMSS>[_n].<ext>          ('스크린샷 2026-10-29 100157.png', any other name
                                                                     -> the file's modified time)
    web photos    <YYMMDD>_web_<photo id>.jpg                        (web_images.py; left as they are)
    uploads       <YYMMDD>_up_<file name>                            (review_frames.py; left as they are)
A moved video crop's manifest row is pointed at its new path, so train_crop_classifier.py labels it by the folder.
Folders without a species in video_labels.csv / species_info.csv / species.csv are reported (training would stop on them).

Usage:
    python normalize_frames.py            # dry run
    python normalize_frames.py --apply
"""

import argparse
import re
from collections import Counter
from datetime import datetime
from pathlib import Path

import pandas as pd

import data_sites as S
from extract_frames import crop_prefixes, slug, species_dir

ROOT = Path(__file__).resolve().parent
EXTS = {".jpg", ".jpeg", ".png"}
VID = re.compile(r"^(\d{6})_(.+)_f(\d{6})_t(\d+)\.jpg$")
WEB = re.compile(r"^\d{6}_web_\d+\.jpg$")
UP = re.compile(r"^\d{6}_up_")
SS = re.compile(r"^ss_(.+)_(\d{8})_(\d{6})(?:_\d+)?$")
KR = re.compile(r"^스크린샷 (\d{4})-(\d{2})-(\d{2}) (\d{6})")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--apply", action="store_true")
    a = ap.parse_args()

    labels = S.read_labels()
    labels = labels[labels["species"] != ""]
    known = {species_dir(s) for s in S.species_table().index}
    prefixes, own_dir = {}, {}
    for s, lab in labels.groupby("session"):
        prefixes.update(crop_prefixes(lab))
        own_dir.update({f"{s}_{slug(Path(r.file).stem)}": species_dir(r.species) for r in lab.itertuples()})

    # manifest rows by saved file name (names are unique per session)
    man, by_name = {}, {}
    for f in sorted((ROOT / "output" / "coex_aquarium").glob("*/manifest.csv")):
        m = pd.read_csv(f, keep_default_na=False, low_memory=False)
        man[f.parent.name] = m
        for i, d in zip(m.index, m["dest"]):
            if d:
                by_name[Path(d.replace("\\", "/")).name.lower()] = (f.parent.name, i)

    stats, changed, plan = Counter(), set(), {}
    for folder in sorted(p for s in S.SITES for p in S.frames_dir(s).iterdir() if p.is_dir()):
        FRAMES = folder.parent
        sp = folder.name
        if sp not in known:
            print(f"!! {sp}: no species in video_labels.csv / species_info.csv / species.csv")
            stats["unknown folder"] += 1
        taken = {p.name.lower() for p in folder.iterdir()}
        for p in sorted(folder.iterdir()):
            if p.suffix.lower() not in EXTS:
                continue
            new, row = None, None
            if WEB.match(p.name) or UP.match(p.name):  # named by date, labelled by folder (web_images.py, review page)
                continue
            m = VID.match(p.name)
            if m:
                session, mid, fr, tr = m[1], m[2], int(m[3]), int(m[4])
                row = by_name.get(p.name.lower())
                if row is None:
                    print(f"?? no manifest row: {p.relative_to(ROOT)}")
                    stats["video crop without manifest row"] += 1
                    continue
                if re.sub(r"_(m?\d+)$", "", mid) == sp:
                    mm = man[row[0]]
                    if (ROOT / mm.at[row[1], "dest"]).resolve() != p.resolve():  # moved back by hand
                        stats["manifest path fixed"] += 1
                        if a.apply:
                            mm.at[row[1], "dest"], mm.at[row[1], "selected"] = str(p.relative_to(ROOT)), True
                            changed.add(row[0])
                    continue
                vid = man[row[0]].at[row[1], "video_id"]
                if own_dir.get(vid) == sp:
                    new = f"{prefixes[vid]}_f{fr:06d}_t{tr}.jpg"
                else:
                    # moved by hand: one _m<k> per (video, folder), reusing a number already in the folder
                    used = dict(plan.get((session, sp), {}))
                    for q in folder.iterdir():
                        mq = re.match(rf"^{session}_{re.escape(sp)}_m(\d+)_f\d{{6}}_t\d+\.jpg$", q.name)
                        if mq and (hit := by_name.get(q.name.lower())):
                            used.setdefault(man[hit[0]].at[hit[1], "video_id"], int(mq[1]))
                    k = used.get(vid, max(used.values(), default=0) + 1)
                    plan.setdefault((session, sp), {})[vid] = k
                    new = f"{session}_{sp}_m{k}_f{fr:06d}_t{tr}.jpg"
                stats["video crop renamed"] += 1
            else:
                s = SS.match(p.stem)
                if s and s[1] == sp:
                    continue
                k = KR.match(p.stem)
                if s:
                    stamp = f"{s[2]}_{s[3]}"
                elif k:
                    stamp = f"{k[1]}{k[2]}{k[3]}_{k[4]}"
                else:
                    stamp = datetime.fromtimestamp(p.stat().st_mtime).strftime("%Y%m%d_%H%M%S")
                base, n = f"ss_{sp}_{stamp}", 1
                new = f"{base}{p.suffix.lower()}"
                while new.lower() in taken:
                    n += 1
                    new = f"{base}_{n}{p.suffix.lower()}"
                stats["screenshot renamed"] += 1
            taken.add(new.lower())
            dst = p.with_name(new)
            if stats["video crop renamed"] + stats["screenshot renamed"] <= 8:
                print(f"   {p.relative_to(FRAMES)} -> {new}")
            if a.apply:
                assert not dst.exists(), dst
                p.rename(dst)
                if row:
                    s_, i = row
                    mm = man[s_]
                    mm.at[i, "dest"], mm.at[i, "selected"] = str(dst.relative_to(ROOT)), True
                    if not mm.at[i, "human"]:
                        mm.at[i, "human"] = "moved_by_hand"
                    changed.add(s_)
    for s_ in changed:
        man[s_].to_csv(ROOT / "output" / "coex_aquarium" / s_ / "manifest.csv", index=False, encoding="utf-8")
    for k, v in sorted(stats.items()):
        print(f"{v:6d}  {k}")
    print("applied" if a.apply else "dry run (--apply to rename)")


if __name__ == "__main__":
    main()
