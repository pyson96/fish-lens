"""
Review page for the training photos (where they live: data_sites.py). The data selector picks the view:

COEX (/)              an aquarium site, dataset/coex_aquarium (부산 ?set=busan: dataset/busan_aquarium): every species
                      folder of frames/ with its training photos and, below them, the photos that are not in training
                      (review/, review/_held, review/_rejected, review/_deleted).
                          frames photo -> "삭제": moved to review/_deleted/<Species>/ (lower grid, can be restored)
                          lower photo  -> "frames로 이동": moved to frames/<Species>/
                      The manifest of the photo's session is updated, so train_crop_classifier.py uses exactly what
                      frames/ holds. The date selector narrows the page to one shooting session of that site: the
                      species in that session's videos and their photos from it.
자체수집 (?set=inat)  the common folder dataset/inat_aquarium (iNat downloads, screenshots, web photos, YouTube crops,
                      photos uploaded on this page) the same way: the photos of every species folder and, below them,
                      the photos taken out of it (dataset/_removed/<YYMMDD>/dataset/inat_aquarium/<Species>/, the reason
                      from that day's removed.csv). "삭제" moves a photo to today's _removed folder and logs it in
                      removed.csv (removed_by_hand), "되돌리기" moves it back. The date selector becomes a selector of
                      the removal reason.
전체 (?set=all)       all three, merged per training class (a common-folder folder that species_alias.csv renames joins
                      its class); every move goes where it goes in the photo's own view.

In every view
    "어종 옮기기"       moves the selected photos (either grid) to the species picked in a dialog that lists and searches
                        the scientific, Korean and English names (data_sites.species_table). A photo stays where it was
                        collected: COEX -> COEX frames/<Species>/, 부산 -> 부산 frames/<Species>/, 자체수집 -> dataset/
                        inat_aquarium/<Species>/ (the folder uploads for that class go to). A photo out of training stays
                        out of it, filed under the new species, unless "학습 사진으로 넣기" is checked in the dialog.
                        Training labels every photo by its folder, so nothing else has to be changed.
    "완전 삭제"         deletes the selected lower-grid photos from disk (COEX/부산: the manifest row gets dest "" and
                        human purged_by_hand, as extract_frames.py does for deleted crops; 자체수집: removed.csv keeps its
                        row as the record of the photo and why it left)
    sidebar checkboxes  "체크한 N종의 제외 사진 삭제" does the same for every lower-grid photo shown for the checked species
    "사진올리기"        check it next to a species name, then drop image files anywhere on the page: a dialog asks where to
                        put them (COEX, 부산 or 자체수집) and under which of that place's dates (or another date). They are
                        saved as <YYMMDD>_up_<file name> in COEX/부산 frames/<Species>/ or dataset/inat_aquarium/<folder>/,
                        so the date selector files them under that date (identical files are skipped, formats other than
                        JPEG/PNG are stored as JPEG). The 자체수집 folder is the one of the class's name, else the iNat
                        folder trained as it (species_alias.csv), else a new one.
                        train_crop_classifier.py trains on them; it finds the fish in them itself (upload_samples).
    Ctrl + mouse wheel  photo size in the grids (48-600 px, kept in the browser); big tiles get 480 px thumbnails

Usage:
    python review_frames.py            # http://localhost:8765 and http://<this PC's IP>:8765 on the local network
"""

import argparse
import json
import os
import re
import shutil
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import pandas as pd
from PIL import Image, ImageOps

import data_sites as S

ROOT = S.ROOT
VIEWS = ("coex", "busan", "inat", "all")  # aquarium sites, the common folder (자체수집), everything
POOLS = [p for site in S.SITES for p in S.review_pools(site)]  # every site's review pools
INAT = S.COMMON  # 자체수집 / 공통: iNat downloads, screenshots, web photos, YouTube crops, photos uploaded on this page
REMOVED = S.REMOVED  # <YYMMDD>/<path the photo had> + removed.csv (path, set, species, reason, ...)
INAT_SUB = ("dataset", "inat_aquarium")
THUMBS = ROOT / "output" / "coex_aquarium" / "review_thumbs"
THUMB_SIZES = (220, 480)  # px; the page asks for the bigger one when Ctrl + wheel makes the tiles big
EXTS = {".jpg", ".jpeg", ".png"}
MAX_UPLOAD = 100 << 20
UPLOADED = re.compile(r"\d{6}_up_")  # file name of a photo uploaded on this page: the date chosen for it + _up_
LOCK = threading.Lock()


def lan_ips() -> list[str]:
    import socket
    return sorted({i[4][0] for i in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET)} - {"127.0.0.1"})


def key(p: Path) -> str:
    return p.resolve().relative_to(ROOT).as_posix()


folder = S.slug  # species name -> its folder name (frames/<folder>, inat_aquarium/<folder>)


def site_of(p: Path):
    """Aquarium site whose folder holds p, or None."""
    return next((s for s, d in S.SITES.items() if p.is_relative_to(d)), None)


def images(d: Path) -> list[Path]:
    return sorted(p for p in d.iterdir() if p.suffix.lower() in EXTS) if d.is_dir() else []


class Manifests:
    """dest path -> (session, row) over every session's manifest.csv. The tables are held in memory and written back
    whole, so before every change `refresh` reads again what another program wrote meanwhile (rename_species.py,
    extract_frames.py, ...): without it this page would put its old copy back over their work."""

    def __init__(self):
        self.load()

    @staticmethod
    def files() -> dict:
        return {f.parent.name: f for f in sorted((ROOT / "output" / "coex_aquarium").glob("*/manifest.csv"))}

    def load(self):
        self.man, self.index, self.stamp = {}, {}, {}
        for s, f in self.files().items():
            self.stamp[s] = f.stat().st_mtime_ns
            m = pd.read_csv(f, keep_default_na=False, low_memory=False)
            self.man[s] = m
            for i, d in zip(m.index, m["dest"]):
                if d:
                    self.index[d.replace("\\", "/").lower()] = (s, i)

    def refresh(self) -> bool:
        """Read the manifests again when one was written, added or removed since this page read them."""
        now = {s: f.stat().st_mtime_ns for s, f in self.files().items()}
        if now == self.stamp:
            return False
        changed = sorted(s for s in set(now) | set(self.stamp) if now.get(s) != self.stamp.get(s))
        self.load()
        print(f"manifests read again (changed outside this page: {', '.join(changed)})", flush=True)
        return True

    def move(self, src: Path, dst: Path, selected: bool, human: str):
        hit = self.index.pop(key(src).lower(), None)
        if hit is None:  # screenshots have no manifest row
            return None
        s, i = hit
        m = self.man[s]
        m.at[i, "dest"], m.at[i, "selected"], m.at[i, "human"] = str(dst.relative_to(ROOT)), selected, human
        self.index[key(dst).lower()] = hit
        return s

    def relabel(self, old: str, dst: Path, selected: bool):
        """The photo at key `old` was moved to another species folder. The row's species stays the video's label:
        training reads the folder."""
        hit = self.index.pop(old.lower(), None)
        if hit is None:
            return None
        s, i = hit
        m = self.man[s]
        m.at[i, "dest"], m.at[i, "selected"] = str(dst.relative_to(ROOT)), selected
        if selected or not m.at[i, "human"]:  # an excluded photo keeps the note of why it is out
            m.at[i, "human"] = "moved_by_hand"
        self.index[key(dst).lower()] = hit
        return s

    def purge(self, k: str):
        """The photo at key `k` was deleted from disk: its row keeps no dest (as extract_frames.py's deleted crops)."""
        hit = self.index.pop(k.lower(), None)
        if hit is None:
            return None
        s, i = hit
        m = self.man[s]
        m.at[i, "dest"], m.at[i, "selected"], m.at[i, "human"] = "", False, "purged_by_hand"
        return s

    def save(self, sessions):
        for s in sessions:
            f = ROOT / "output" / "coex_aquarium" / s / "manifest.csv"
            self.man[s].to_csv(f, index=False, encoding="utf-8")
            self.stamp[s] = f.stat().st_mtime_ns  # this page's own write is not a change from outside


def species_names() -> list[dict]:
    """The species photos can be moved to, for the dialog: class folder, scientific name, Korean and English names (the
    COEX and 부산 names when they differ). Spellings that train as another species (species_alias.csv) are left out
    and only help the search (`alias`)."""
    alias, also = S.aliases(), {}
    for a, sp in alias.items():
        also.setdefault(sp, []).append(a.replace("_", " "))
    uniq = lambda *v: " / ".join(dict.fromkeys(x for x in v if x))
    return [dict(dir=folder(sp), sci=sp, ko=uniq(r["korean_name"], r["korean_name_coex"], r["korean_name_busan"]),
                 en=uniq(r["common_name"], r["common_name_coex"], r["common_name_busan"]), alias=" ".join(also.get(sp, [])))
            for sp, r in sorted(S.species_table().to_dict("index").items()) if folder(sp) not in alias]


def filmed(site: str) -> dict:
    """Shooting session of the site -> species folders of its videos, so a species without any saved photo still
    shows up."""
    lab = S.read_labels()
    lab = lab[lab["site"] == site]
    folders = lab["species"].map(folder)
    return {str(s): sorted(set(g)) for s, g in folders.groupby(lab["session"])}


def site_photos(site: str, shot: dict) -> dict:
    """Class folder of an aquarium site -> (its frames photos, its photos out of training)."""
    frames, pools = S.frames_dir(site), S.review_pools(site)
    names = sorted({d.name for base in [frames, *pools] if base.is_dir() for d in base.iterdir()
                    if d.is_dir() and not d.name.startswith("_")} | {n for v in shot.values() for n in v})
    return {n: ([key(p) for p in images(frames / n)], [key(p) for base in pools for p in images(base / n)])
            for n in names}


def own_photos():
    """자체수집 folder -> (photos in dataset/inat_aquarium/<folder>, photos taken out of it); removed photo -> reason."""
    why, rest = {}, {}
    for f in sorted(REMOVED.glob("*/removed.csv")):
        m = pd.read_csv(f, dtype=str, keep_default_na=False)
        why.update({f"{REMOVED.relative_to(ROOT).as_posix()}/{f.parent.name}/{p}": r for p, r in zip(m["path"], m["reason"])})
    for p in sorted(REMOVED.glob("*/" + "/".join(INAT_SUB) + "/*/*")):
        if p.suffix.lower() in EXTS:
            rest.setdefault(p.parent.name, []).append(key(p))
    kept = {d.name: [key(p) for p in images(d)] for d in INAT.iterdir() if d.is_dir() and not d.name.startswith("_")}
    sub = "/".join(INAT_SUB)
    return ({n: (kept.get(n, []), rest.get(n, [])) for n in sorted(set(kept) | set(rest))},
            {k: v for k, v in why.items() if sub in k})


def heading(which: str, cls: str, own: str, folders: list[str], alias: dict) -> dict:
    """Section of a species in one view. cls: its class folder (COEX/부산 frames/<cls>); own: its 자체수집 folder
    (자체수집 view: one section per folder); folders: further 자체수집 folders whose photos are shown in it."""
    if which == "inat":
        return dict(name=own, note=f"학습 클래스: {alias[own]}" if own in alias else "", own=own, cls=cls)
    other = sorted({*folders, own} - {cls})
    return dict(name=cls, note=f"자체수집 폴더: {', '.join(other)}" if other else "", own=own, cls=cls)


def listing(which: str) -> dict:
    """Page data of one view: coex, busan, inat (자체수집) or all."""
    alias, names, dirs = S.aliases(), species_names(), S.common_folders()
    own, why = own_photos()
    if which == "inat":
        out = [dict(heading(which, S.common_class_dir(n, alias), n, [], alias), frames=k, rest=r)
               for n, (k, r) in own.items()]
        return dict(set=which, species=out, filmed={}, why=why, names=names)
    shot, cls = {}, {}
    for site in [which] if which in S.SITES else list(S.SITES):
        sh = filmed(site)
        shot.update(sh)
        for n, (k, r) in site_photos(site, sh).items():
            c = cls.setdefault(n, dict(frames=[], rest=[], folders=[]))
            c["frames"] += k
            c["rest"] += r
    if which == "all":
        for f, (k, r) in own.items():
            c = cls.setdefault(S.common_class_dir(f, alias), dict(frames=[], rest=[], folders=[]))
            c["frames"] += k
            c["rest"] += r
            c["folders"].append(f)
    else:
        why = {}
    out = [dict(heading(which, n, S.common_folder_for(n, dirs, alias), c["folders"], alias), frames=c["frames"],
                rest=c["rest"]) for n, c in sorted(cls.items())]
    return dict(set=which, species=out, filmed=shot, why=why, names=names)


def removed_log(day: Path, add: list[dict], drop: set[str]):
    """Keep <day>/removed.csv in step with the photos moved into / out of that day's folder."""
    f = day / "removed.csv"
    m = pd.read_csv(f, dtype=str, keep_default_na=False) if f.exists() else \
        pd.DataFrame(columns=["path", "set", "species", "reason", "p_ok"])
    m = m[~m["path"].isin(drop)]
    if add:
        m = pd.concat([m, pd.DataFrame(add)], ignore_index=True).fillna("")
    m.to_csv(f, index=False, encoding="utf-8")


def removed_relabel(day: Path, paths: dict):
    """Photos of <day>'s _removed folder moved to another species: path in removed.csv -> its new path (the reason
    stays), or None for a photo that is back in training."""
    f = day / "removed.csv"
    if not f.exists():
        return
    m = pd.read_csv(f, dtype=str, keep_default_na=False)
    m = m[~m["path"].isin({p for p, new in paths.items() if new is None})]
    hit = m["path"].isin(paths)
    m.loc[hit, "path"] = m.loc[hit, "path"].map(paths)
    m.loc[hit, "species"] = m.loc[hit, "path"].map(lambda p: p.split("/")[-2])
    m.to_csv(f, index=False, encoding="utf-8")


def removed_own(src: Path) -> bool:
    """A 자체수집 photo taken out of training: <_removed>/<YYMMDD>/dataset/inat_aquarium/<Species>/<file>."""
    parts = src.relative_to(REMOVED).parts if src.is_relative_to(REMOVED) else ()
    return len(parts) == 5 and parts[1:3] == INAT_SUB


def apply_inat(src: Path, to_train: bool, log: dict):
    """Move a 자체수집 photo (delete: to today's _removed folder, restore: back to its species folder) -> where it went.
    `log`: _removed day folder -> (rows to add, paths to drop) for that day's removed.csv."""
    sp = src.parent.name
    if to_train:
        if not removed_own(src):
            raise ValueError("제외된 자체수집 사진이 아님")
        day, dst = REMOVED / src.relative_to(REMOVED).parts[0], INAT / sp / src.name
    else:
        if src.parent.parent != INAT:
            raise ValueError("자체수집 사진이 아님")
        day = REMOVED / time.strftime("%y%m%d")
        dst = day / src.relative_to(ROOT)
    if dst.exists():
        raise ValueError(f"이미 있음 ({key(dst)})")
    original = "/".join((*INAT_SUB, sp, src.name))
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(src), str(dst))
    add, drop = log.setdefault(day, ([], set()))
    if to_train:
        drop.add(original)
    else:
        add.append(dict(path=original, set="inat", species=sp, reason="removed_by_hand"))
    return dst


def apply(man: Manifests, delete: list[str], restore: list[str]):
    moved, errors, sessions, log = {}, [], set(), {}
    for rel, to_frames in [(r, False) for r in delete] + [(r, True) for r in restore]:
        src = (ROOT / rel).resolve()
        if src.is_file() and (src.is_relative_to(INAT) or src.is_relative_to(REMOVED)):
            try:
                moved[rel] = key(apply_inat(src, to_frames, log))
            except ValueError as e:
                errors.append(f"{e}: {rel}")
            continue
        site = site_of(src)
        if not src.is_file() or site is None:
            errors.append(f"없는 파일: {rel}")
            continue
        sp, frames, review = src.parent.name, S.frames_dir(site), S.review_dir(site)
        if to_frames:
            if not src.is_relative_to(review):
                errors.append(f"frames 밖이 아님: {rel}")
                continue
            dst = frames / sp / src.name
        else:
            if not src.is_relative_to(frames):
                errors.append(f"frames 사진이 아님: {rel}")
                continue
            dst = review / "_deleted" / sp / src.name
        if dst.exists():
            errors.append(f"이미 있음: {key(dst)}")
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(src), str(dst))
        s = man.move(src, dst, to_frames, "keep_by_hand" if to_frames else "removed_by_hand")
        if s:
            sessions.add(s)
        moved[rel] = key(dst)
    man.save(sessions)
    for day, (add, drop) in log.items():
        removed_log(day, add, drop)
    return dict(moved=moved, errors=errors)


def move_species(man: Manifests, paths: list[str], cls: str, to_train: bool, which: str) -> dict:
    """File photos under another species, each at the place it was collected (COEX, 부산, 자체수집). cls: class folder of
    species_names(). A photo in training stays in training; one out of it stays out (same review pool / _removed day)
    unless to_train. section: heading of the species in view `which`, for a page that does not show it yet."""
    if cls not in {n["dir"] for n in species_names()}:
        raise ValueError(f"모르는 어종: {cls}")
    alias = S.aliases()
    own = S.common_folder_for(cls, S.common_folders(), alias)
    moved, errors, same, sessions, days = {}, [], 0, set(), {}
    for rel in dict.fromkeys(paths):
        src = (ROOT / rel).resolve()
        if not src.is_file() or src.suffix.lower() not in EXTS:
            errors.append(f"없는 파일: {rel}")
            continue
        site, sp, base = site_of(src), src.parent.name, src.parent.parent
        out = removed_own(src)  # taken out of 자체수집
        if out or (base == INAT and not sp.startswith("_")):
            sp, name = S.common_class_dir(sp, alias), own
            dst = (INAT if to_train or not out else base) / name / src.name
        elif site and (base == S.frames_dir(site) or base in POOLS) and not sp.startswith("_"):
            out = base in POOLS
            dst = (S.frames_dir(site) if to_train else base) / cls / src.name
        else:
            errors.append(f"옮길 수 있는 사진이 아님: {rel}")
            continue
        if sp == cls and not (out and to_train):
            same += 1
            continue
        if UPLOADED.match(src.name):  # uploaded photos carry the name of the user's file: two may share it
            n = 1
            while dst.exists():
                dst, n = dst.with_name(f"{src.stem}_{n}{src.suffix}"), n + 1
        if dst.exists():
            errors.append(f"이미 있음: {key(dst)}")
            continue
        try:
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(src), str(dst))
        except OSError as e:
            errors.append(f"이동 실패 ({e.strerror}): {rel}")
            continue
        old, new = src.relative_to(ROOT).as_posix(), key(dst)
        moved[rel] = new
        for size in THUMB_SIZES:  # the thumbnails go along: a later photo at the old path must not show this one
            try:
                thumb_path(old, size).replace(thumb_path(new, size))
            except OSError:  # no thumbnail yet, or it is being sent to a browser right now
                pass
        if site:
            s = man.relabel(old, dst, to_train or not out)
            if s:
                sessions.add(s)
        elif out:
            day = REMOVED / src.relative_to(REMOVED).parts[0]
            days.setdefault(day, {})[src.relative_to(day).as_posix()] = None if to_train else dst.relative_to(day).as_posix()
    man.save(sessions)
    for day, paths_now in days.items():
        removed_relabel(day, paths_now)
    return dict(moved=moved, errors=errors, same=same, section=heading(which, cls, own, [], alias))


def purge(man: Manifests, paths: list[str]):
    """Delete photos of the lower grids (out of training) from disk; training photos are refused."""
    done, errors, sessions = [], [], set()
    for rel in paths:
        src = (ROOT / rel).resolve()
        if not (removed_own(src) or (src.parent.parent in POOLS and not src.parent.name.startswith("_"))):
            errors.append(f"제외 사진이 아님: {rel}")
            continue
        if not src.is_file():
            errors.append(f"없는 파일: {rel}")
            continue
        k = key(src)
        try:
            src.unlink()
        except OSError as e:
            errors.append(f"삭제 실패 ({e.strerror}): {rel}")
            continue
        s = man.purge(k)
        if s:
            sessions.add(s)
        for size in THUMB_SIZES:
            thumb_path(k, size).unlink(missing_ok=True)
        done.append(rel)
    man.save(sessions)
    return dict(purged=done, errors=errors)


def upload_dates(cls: str, own: str) -> dict:
    """The dates each place has, for the upload dialog: coex / busan / inat -> [date YYMMDD, training photos of this
    species, training photos of every species, what they are (자체수집)], oldest first. COEX / 부산: the shooting sessions;
    자체수집: the dates in the file names (YouTube session, web photos, screenshots, uploads)."""
    res = {}
    for place, base, name in [*((s, S.frames_dir(s), cls) for s in S.SITES), ("inat", INAT, own)]:
        days = {d: [0, 0, set()] for d in (filmed(place) if place in S.SITES else ())}
        for d in os.scandir(base) if base.is_dir() else ():
            if not d.is_dir() or d.name.startswith("_"):
                continue
            for f in os.scandir(d.path):
                m = re.match(r"(\d{6})_(up_|web_)?", f.name)
                ss = None if m or place in S.SITES else re.match(r"ss_.+_\d\d(\d{6})_\d{6}", f.name)
                if not (m or ss):
                    continue
                c = days.setdefault((m or ss)[1], [0, 0, set()])
                c[0] += d.name == name
                c[1] += 1
                c[2].add("스크린샷" if ss else {"up_": "올린 사진", "web_": "웹 사진"}.get(m[2], "영상"))
        res[place] = [[d, n, total, ", ".join(sorted(kinds)) if place == "inat" else ""]
                      for d, (n, total, kinds) in sorted(days.items())]
    return res


def save_upload(place: str, date: str, name: str, filename: str, data: bytes) -> dict:
    """Save an image dropped on the page into species folder <name> of a place (coex / busan: frames/, inat: 자체수집),
    filed under `date` (YYMMDD, the start of its file name)."""
    if place not in (*S.SITES, "inat"):
        raise ValueError(f"올릴 폴더를 골라야 함: {place}")
    try:
        if not re.fullmatch(r"\d{6}", date):
            raise ValueError
        time.strptime(date, "%y%m%d")
    except ValueError:
        raise ValueError(f"날짜가 아님: {date}")
    if not re.fullmatch(r"[0-9A-Za-z][0-9A-Za-z_]*", name):
        raise ValueError(f"어종 폴더 이름이 아님: {name}")
    try:
        im = Image.open(BytesIO(data))
        im.load()
    except Exception:
        raise ValueError("이미지로 열 수 없음")
    if im.format in ("JPEG", "MPO"):
        ext = ".jpg"
    elif im.format == "PNG":
        ext = ".png"
    else:  # webp, bmp, gif, tiff, ...: stored as JPEG like the rest of the dataset
        buf = BytesIO()
        ImageOps.exif_transpose(im).convert("RGB").save(buf, "JPEG", quality=95)
        data, ext = buf.getvalue(), ".jpg"
    d = (INAT if place == "inat" else S.frames_dir(place)) / name
    for p in images(d):
        if p.stat().st_size == len(data) and p.read_bytes() == data:
            return dict(path=key(p), skipped=True)
    stem = re.sub(r"[^\w-]+", "_", Path(filename).stem).strip("_")[:60] or "photo"
    base = f"{date}_up_{stem}"
    dst, n = d / f"{base}{ext}", 1
    while dst.exists():
        dst, n = d / f"{base}_{n}{ext}", n + 1
    d.mkdir(parents=True, exist_ok=True)
    dst.write_bytes(data)
    return dict(path=key(dst), skipped=False)


def thumb_path(rel: str, size: int) -> Path:
    return THUMBS / (rel.replace("/", "__") + ("" if size == THUMB_SIZES[0] else f".{size}") + ".jpg")


def thumb(rel: str, size: int = THUMB_SIZES[0]) -> bytes:
    src = (ROOT / rel).resolve()
    if not any(src.is_relative_to(b) for b in (*S.SITES.values(), INAT, REMOVED)) or not src.is_file():
        raise FileNotFoundError(rel)
    t = thumb_path(rel, size)
    if not t.exists() or t.stat().st_mtime < src.stat().st_mtime:
        t.parent.mkdir(parents=True, exist_ok=True)
        im = ImageOps.exif_transpose(Image.open(src)).convert("RGB")
        im.thumbnail((size, size))
        im.save(t, quality=80)
    return t.read_bytes()


PAGE = """<!doctype html><html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Frames Review</title><style>
:root{--bg:#fafafa;--fg:#1d1d1f;--mut:#6e6e73;--line:#e3e3e8;--del:#d93025;--add:#1e8e3e;--acc:#3478f6;--own:#e8a200}
@media (prefers-color-scheme:dark){:root{--bg:#161618;--fg:#ececf0;--mut:#9a9aa2;--line:#33333a}}
body{background:var(--bg);color:var(--fg);font:14px/1.4 system-ui,sans-serif;margin:0;padding:0 16px 40px 276px}
nav{position:fixed;left:0;top:0;bottom:0;width:260px;box-sizing:border-box;overflow-y:auto;border-right:1px solid var(--line);padding:0 8px 8px;background:var(--bg);z-index:4}
nav .top{position:sticky;top:0;z-index:1;background:var(--bg);padding:8px 0;margin-bottom:4px;border-bottom:1px solid var(--line);display:flex;flex-direction:column;gap:6px}
nav .top label{display:flex;align-items:center;gap:6px;font-size:12px;color:var(--mut);cursor:pointer}
nav .row{display:flex;align-items:center;gap:2px;scroll-margin-top:90px} nav .row input{flex:none;margin:0 2px;cursor:pointer}
nav a{flex:1;min-width:0;display:flex;justify-content:space-between;gap:8px;padding:4px 8px;border-radius:4px;color:var(--fg);text-decoration:none;font-size:13px}
nav a span:first-child{overflow-wrap:anywhere} nav a span:last-child{color:var(--mut);white-space:nowrap;font-size:12px}
nav a:hover{background:var(--line)} nav .on a{background:var(--acc);color:#fff} nav .on a span:last-child{color:#fff}
section{scroll-margin-top:56px}
@media (max-width:800px){body{padding-left:16px} nav{position:static;width:auto;max-height:240px;margin:0 -16px;border-right:0;border-bottom:1px solid var(--line)}}
header{position:sticky;top:0;z-index:2;background:var(--bg);border-bottom:1px solid var(--line);padding:10px 0;display:flex;gap:10px;flex-wrap:wrap;align-items:center}
button{font:inherit;padding:6px 12px;border-radius:6px;border:1px solid var(--line);background:var(--bg);color:var(--fg);cursor:pointer}
button.del{border-color:var(--del);color:var(--del)} button.add{border-color:var(--add);color:var(--add)}
button.purge{border-color:var(--del);background:var(--del);color:#fff} button:disabled{opacity:.45;cursor:default}
input,select{font:inherit;padding:6px 8px;border:1px solid var(--line);border-radius:6px;background:var(--bg);color:var(--fg)}
input[type=checkbox]{padding:0;width:15px;height:15px}
#msg{color:var(--mut)} #msg a{color:var(--acc)} #up{color:var(--acc);font-weight:600} h2{margin:28px 0 6px;font-size:17px} h3{margin:12px 0 4px;font-size:13px;color:var(--mut);font-weight:600}
h2 .upl{display:inline-flex;align-items:center;gap:4px;margin-left:12px;font-size:12px;font-weight:400;color:var(--mut);cursor:pointer;white-space:nowrap;vertical-align:middle}
h2 .upl:has(input:checked){color:var(--acc);font-weight:600}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(min(var(--tile,110px),100%),1fr));gap:4px;user-select:none;padding:4px;min-height:24px}
#zoom{color:var(--mut);font-size:12px;cursor:pointer;white-space:nowrap}
#box{position:absolute;display:none;border:1px solid var(--acc);background:rgba(52,120,246,.15);pointer-events:none;z-index:3}
#drop{position:fixed;inset:0;z-index:10;display:flex;align-items:center;justify-content:center;padding:40px;text-align:center;font-size:20px;font-weight:600;color:#fff;background:rgba(52,120,246,.6);outline:4px dashed #fff;outline-offset:-16px;pointer-events:none}
#drop.no{background:rgba(110,110,115,.8)} #drop[hidden]{display:none}
.grid img{box-sizing:border-box;width:100%;aspect-ratio:1;object-fit:cover;border-radius:4px;cursor:pointer;outline:3px solid transparent;outline-offset:-3px;background:var(--line)}
.all .grid img.own{border-bottom:4px solid var(--own)}
.grid img.moved{outline-color:var(--acc);opacity:1}
.f img.sel{outline-color:var(--del);opacity:.6} .r img{opacity:.8} .r img.sel{outline-color:var(--add);opacity:1}
dialog{box-sizing:border-box;padding:0;border:1px solid var(--line);border-radius:10px;background:var(--bg);color:var(--fg)}
dialog[open]{display:flex;flex-direction:column} dialog::backdrop{background:rgba(0,0,0,.5)}
dialog .pad{padding:12px 16px;display:flex;flex-direction:column;gap:8px;border-bottom:1px solid var(--line)}
dialog .top{display:flex;justify-content:space-between;align-items:center;gap:12px;font-size:16px}
dialog .pics{display:flex;gap:4px;align-items:center;color:var(--mut);font-size:12px} dialog .pics img{width:64px;height:64px;object-fit:cover;border-radius:4px;background:var(--line)}
#ud{width:min(620px,94vw);max-height:90vh} #udf{display:flex;flex-direction:column;min-height:0;overflow-y:auto}
#ud fieldset{border:0;margin:0;padding:12px 16px 4px;min-width:0} #ud legend{padding:0;font-weight:600;float:left;width:100%;margin-bottom:6px} #ud legend+*{clear:both}
#ud label{display:flex;align-items:center;gap:8px;padding:6px 8px;border-radius:6px;cursor:pointer} #ud label:hover{background:var(--line)} #ud label:has(input:checked){outline:1px solid var(--acc);outline-offset:-1px}
#ud label small{color:var(--mut);font-size:12px} #udplaces{display:grid;grid-template-columns:repeat(3,1fr);gap:6px} #udplaces label{border:1px solid var(--line)}
#ud input[type=radio]{margin:0;flex:none} #udlist .d{min-width:88px;font-variant-numeric:tabular-nums}
#ud .foot{position:sticky;bottom:0;display:flex;justify-content:space-between;align-items:center;gap:12px;padding:12px 16px;margin-top:8px;border-top:1px solid var(--line);background:var(--bg)}
#udto{color:var(--mut);font-size:12px;overflow-wrap:anywhere} #udgo{flex:none} #udgo:enabled{background:var(--acc);border-color:var(--acc);color:#fff}
#mv{width:min(860px,94vw);height:min(760px,90vh)}
#mvl{display:flex;align-items:center;gap:6px;cursor:pointer} #mvl[hidden]{display:none} #mvq{font-size:15px;padding:8px 10px}
#mv .r3{display:grid;grid-template-columns:1.2fr 1fr 1.2fr;gap:12px;padding:7px 16px} #mv .r3 span{overflow-wrap:anywhere}
#mv .cols{color:var(--mut);font-size:12px;overflow-y:hidden;scrollbar-gutter:stable;border-bottom:1px solid var(--line)}
#mvlist{flex:1;overflow-y:auto;scrollbar-gutter:stable;overscroll-behavior:contain} #mvlist .r3{cursor:pointer;border-bottom:1px solid var(--line)} #mvlist .r3[hidden]{display:none}
#mvlist .r3 span:first-child{font-style:italic} #mvlist .r3:hover{background:var(--line)} #mvlist .r3.act{background:var(--acc);color:#fff}
#mvnone{padding:24px 16px;color:var(--mut)} #mvnone[hidden]{display:none}
</style></head><body>
<nav id="nav" aria-label="어종 바로가기"><div class="top"><label><input type="checkbox" id="ckall"> 보이는 어종 모두 체크</label>
<button class="purge" id="bpurgesp" disabled>체크한 0종의 제외 사진 0장 삭제</button></div></nav>
<header><b>Frames Review</b><select id="set" aria-label="데이터"><option value="coex">COEX</option><option value="busan">부산</option><option value="inat">자체수집(공통)</option><option value="all">전체 (COEX + 부산 + 자체수집)</option></select><select id="date" aria-label="촬영 날짜"></select><input id="q" placeholder="폴더 이름 검색"><span id="info"></span><span id="zoom" title="Ctrl + 마우스 휠로 사진 크기 조절 · 클릭하면 기본 크기"></span>
<button class="del" id="bdel">선택한 frames 사진 삭제 (0)</button>
<button class="add" id="badd">선택한 제외 사진 frames로 이동 (0)</button>
<button id="bmove">선택한 사진 어종 옮기기 (0)</button>
<button class="purge" id="bpurge">선택한 제외 사진 완전 삭제 (0)</button><span id="up"></span><span id="msg"></span></header>
<dialog id="mv" aria-labelledby="mvt"><div class="pad"><div class="top"><b id="mvt"></b><button id="mvx">닫기</button></div>
<div id="mvpics" class="pics"></div>
<label id="mvl"><input type="checkbox" id="mvtrain"> <span></span></label>
<input id="mvq" type="search" placeholder="학명, 국명, 영명으로 검색" aria-label="어종 검색" autocomplete="off" role="combobox" aria-expanded="true" aria-controls="mvlist"></div>
<div class="r3 cols"><span>학명</span><span>국명</span><span>영명</span></div>
<div id="mvlist" role="listbox" aria-label="옮길 어종"><div id="mvnone" hidden>검색 결과가 없습니다</div></div></dialog>
<dialog id="ud" aria-labelledby="udt"><form id="udf"><div class="pad"><div class="top"><b id="udt"></b><button type="button" id="udx">닫기</button></div>
<div id="udpics" class="pics"></div></div>
<fieldset><legend>어느 폴더에 올릴까요?</legend><div id="udplaces"><label><input type="radio" name="udp" value="coex"> COEX</label><label><input type="radio" name="udp" value="busan"> 부산</label><label><input type="radio" name="udp" value="inat"> 자체수집</label></div></fieldset>
<fieldset><legend>어느 날짜로 넣을까요?</legend><div id="udlist"></div></fieldset>
<div class="foot"><span id="udto"></span><button id="udgo" disabled></button></div></form></dialog>
<div id="box"></div><div id="drop" hidden></div>
<p id="help" style="color:var(--mut)"></p>
<div id="root"></div>
<script>
const D=__DATA__, SET=D.set, ALL=SET==='all', sel=new Set(), IMG=new Map();
const $=id=>document.getElementById(id), root=$('root');
let cur='', upTo=null;
// shooting date = the <YYMMDD>_ prefix of a video crop; screenshots have none
const coexDate=p=>(p.split('/').pop().match(/^([0-9]{6})_/)||[,'ss'])[1];
// 자체수집 photos (dataset/inat_aquarium; removed ones under dataset/_removed/<day>/dataset/inat_aquarium): the selector
// filters the removed ones by the reason in removed.csv; photos still in the dataset ('*') always show
const isOwn=p=>p.includes('/inat_aquarium/');
const WHY={no_fish_box:'물고기 박스 없음',fish_small:'물고기가 작음',low_detector_score:'검출 점수 낮음',blurry:'흐림',
 removed_by_hand:'직접 삭제',video_review:'영상 crop 검토 대기',video_held:'영상 crop 보류',video_rejected:'영상 crop 자동 제외',caught_or_dead:'잡혔거나 죽은 개체',not_photo:'실제 사진이 아님','not_photo(old scene filter)':'실제 사진이 아님(이전 필터)'};
const dateOf=p=>isOwn(p)?(p.includes('/_removed/')?(D.why[p]||'removed_by_hand'):'*'):coexDate(p);
const isDate=d=>d==='ss'||/^[0-9]{6}$/.test(d);
const hid=d=>!!cur&&d!==cur&&d!=='*';
const SITE_HELP="삭제한 사진은 review/_deleted로 옮겨져 아래 '제외' 칸에 나타나며 다시 frames로 되돌릴 수 있습니다. 날짜를 고르면 그날 촬영한 어종과 그날 사진만 보이고, 숨겨진 사진의 선택은 해제됩니다.";
const T={coex:{top:'frames',del:'선택한 frames 사진 삭제',add:'선택한 제외 사진 frames로 이동',back:'frames로 이동',all:'전체 날짜',title:'COEX Review',help:SITE_HELP},
 busan:{top:'frames',del:'선택한 frames 사진 삭제',add:'선택한 제외 사진 frames로 이동',back:'frames로 이동',all:'전체 날짜',title:'부산 Review',help:SITE_HELP},
 inat:{top:'자체수집 사진',del:'선택한 자체수집 사진 삭제',add:'선택한 제외 사진 되돌리기',back:'되돌림',all:'전체 제외 사유',title:'자체수집 Review',
  help:"iNaturalist 사진, 스크린샷, 웹 사진, YouTube 영상 crop, 직접 올린 사진이 모인 공통 폴더입니다. 삭제한 사진은 dataset/_removed/<오늘 날짜>로 옮겨져 아래 '제외' 칸에 나타나며 다시 되돌릴 수 있습니다. 제외 사유를 고르면 그 사유로 빠진 사진만 '제외' 칸에 보입니다(사진에 마우스를 올리면 사유 표시). 학습은 dataset/inat_aquarium에 남아 있는 사진만 씁니다."},
 all:{top:'학습 사진',del:'선택한 학습 사진 삭제',add:'선택한 제외 사진 되돌리기',back:'되돌림',all:'전체 날짜·사유',title:'전체 Review',
  help:"COEX·부산 frames와 자체수집(dataset/inat_aquarium) 사진을 학습 클래스별로 합쳐 보여 줍니다. 아래쪽에 주황 줄이 있는 사진이 자체수집 사진입니다. 삭제·되돌리기는 사진마다 원래 자리(COEX·부산: 그 폴더의 review/_deleted, 자체수집: dataset/_removed)로 옮깁니다. 날짜는 COEX·부산 영상 사진을, 제외 사유는 자체수집에서 제외된 사진을 거릅니다."}}[SET];
const HELP="사진을 클릭하거나 드래그로 여러 장을 선택하고(선택된 사진에서 드래그를 시작하면 해제) 위 버튼을 누르면 바로 반영됩니다. "+T.help+
 " '어종 옮기기'는 선택한 사진을 고른 어종의 폴더로 옮깁니다(COEX 사진은 COEX, 부산 사진은 부산, 자체수집 사진은 자체수집 폴더 안에서). 제외 사진은 그 어종의 '제외' 칸으로 가고, 창에서 '학습 사진으로 넣기'를 체크하면 학습 사진이 됩니다."+
 " '완전 삭제'는 선택한 제외 사진을 디스크에서 지웁니다(되돌릴 수 없음). 왼쪽 목록에서 어종을 체크하면 그 어종들의 제외 사진(지금 보이는 것)을 한 번에 지울 수 있습니다."+
 " 어종 이름 옆 '사진올리기'를 체크하고 사진 파일을 이 페이지에 끌어다 놓으면 어느 폴더(COEX, 부산, 자체수집)의 어느 날짜로 올릴지 묻고, 그 어종 폴더에 저장합니다."+
 " Ctrl + 마우스 휠로 사진 크기를 바꿀 수 있습니다(위쪽 'n px'를 누르면 기본 크기).";
// Ctrl + mouse wheel (or touchpad pinch) outside the sidebar: tile size, kept in localStorage;
// tiles bigger than the 220 px thumbnails switch to 480 px ones
let tileSize=110, big=false;
const thumbSrc=p=>'/thumb?p='+encodeURIComponent(p)+(big?'&s=480':'');
function setTile(px){tileSize=Math.round(Math.min(600,Math.max(48,px||110)));document.body.style.setProperty('--tile',tileSize+'px');
 localStorage.setItem('tile',tileSize);$('zoom').textContent=`사진 ${tileSize}px`;
 const b=tileSize*devicePixelRatio>260;if(b!==big){big=b;for(const [p,i] of IMG)i.src=thumbSrc(p)}}
setTile(+localStorage.getItem('tile'));
addEventListener('wheel',e=>{if(!e.ctrlKey||e.target.closest('nav,dialog'))return;e.preventDefault();
 // keep the photo (or heading) under the pointer where it is while the grid reflows
 const a=e.target.closest('.grid img,h2,h3'),y0=a?a.getBoundingClientRect().top:0;
 setTile(tileSize*Math.exp(-e.deltaY*(e.deltaMode===1?33:e.deltaMode===2?400:1)*0.0015));
 if(a&&a.isConnected)scrollBy(0,a.getBoundingClientRect().top-y0)},{passive:false});
$('zoom').onclick=()=>setTile(110);
function tile(p){const i=document.createElement('img');i.loading='lazy';i.src=thumbSrc(p);i.dataset.p=p;
 const d=i.dataset.d=dateOf(p);i.title=isDate(d)||d==='*'?p:`${p} — ${WHY[d]||d}`;i.hidden=hid(d);i.draggable=false;
 if(isOwn(p))i.classList.add('own');IMG.set(p,i);return i}
function mark(i,on){on?sel.add(i.dataset.p):sel.delete(i.dataset.p);i.classList.toggle('sel',on)}
// drag: rectangle inside one grid; starting on a selected photo deselects, otherwise selects
const box=$('box');let drag=null,last=null;
document.addEventListener('pointerdown',e=>{const g=e.target.closest('.grid');if(!g||e.button!==0)return;
 const t=e.target.tagName==='IMG'?e.target:null;e.preventDefault();
 drag={g,x:e.pageX,y:e.pageY,on:t?!sel.has(t.dataset.p):true,start:t,moved:false,base:new Set(sel)};last=e});
function update(){if(!drag||!last)return;const x=last.clientX+scrollX,y=last.clientY+scrollY;
 if(!drag.moved&&Math.hypot(x-drag.x,y-drag.y)<6)return;drag.moved=true;
 const l=Math.min(x,drag.x),t=Math.min(y,drag.y),r=Math.max(x,drag.x),b=Math.max(y,drag.y);
 Object.assign(box.style,{display:'block',left:l+'px',top:t+'px',width:r-l+'px',height:b-t+'px'});
 for(const i of drag.g.children){if(i.hidden)continue;const q=i.getBoundingClientRect(),il=q.left+scrollX,it=q.top+scrollY;
  const hit=il<r&&il+q.width>l&&it<b&&it+q.height>t;mark(i,hit?drag.on:drag.base.has(i.dataset.p))}
 count()}
document.addEventListener('pointermove',e=>{if(drag){last=e;update()}});
document.addEventListener('pointerup',()=>{if(!drag)return;if(!drag.moved&&drag.start){mark(drag.start,!sel.has(drag.start.dataset.p));count()}
 box.style.display='none';drag=null});
setInterval(()=>{if(!drag||!drag.moved||!last)return;const m=70;
 if(last.clientY<m)scrollBy(0,-25);else if(last.clientY>innerHeight-m)scrollBy(0,25);else return;update()},30);
// sidebar: checkbox (bulk delete of the excluded photos) + link per species
const nav=$('nav'), links=new Map();
// before: the section that follows it (a species a photo is moved to may not be on the page yet)
function addSection(s,before=null){const sec=document.createElement('section');sec.dataset.name=s.name.toLowerCase();sec.id='sp-'+s.name;sec.dataset.own=s.own;sec.dataset.cls=s.cls;
 const row=document.createElement('div');row.className='row';
 const ck=document.createElement('input');ck.type='checkbox';ck.title='체크한 어종의 제외 사진을 한 번에 삭제';ck.onchange=countChecked;
 const a=document.createElement('a');a.href='#'+sec.id;a.title=s.name;a.innerHTML=`<span>${s.name}</span><span class="c">${s.frames.length} / ${s.rest.length}</span>`;
 row.append(ck,a);nav.insertBefore(row,before&&links.get(before));links.set(sec,row);
 sec.innerHTML=`<h2>${s.name}${s.note?` <small style="color:var(--mut);font-weight:400">${s.note}</small>`:''}`+
  `<label class="upl" title="체크한 뒤 사진 파일을 페이지에 끌어다 놓으면 폴더와 날짜를 골라 올립니다"><input type="checkbox" class="up"> 사진올리기</label></h2>`+
  `<h3>${T.top} <span class="nf">${s.frames.length}</span></h3><div class="grid f"></div><h3>제외 <span class="nr">${s.rest.length}</span></h3><div class="grid r"></div>`;
 sec.querySelector('.up').onchange=e=>setUp(e.target.checked?sec:null);
 const f=sec.querySelector('.f'), r=sec.querySelector('.r');s.frames.forEach(p=>f.appendChild(tile(p)));s.rest.forEach(p=>r.appendChild(tile(p)));root.insertBefore(sec,before);return sec}
for(const s of D.species)addSection(s);
function picked(cls){return [...sel].filter(p=>{const e=IMG.get(p);return e&&e.parentElement.classList.contains(cls)})}
function count(){$('bdel').textContent=`${T.del} (${picked('f').length})`;$('badd').textContent=`${T.add} (${picked('r').length})`;
 $('bpurge').textContent=`선택한 제외 사진 완전 삭제 (${picked('r').length})`;
 const n=picked('f').length+picked('r').length;$('bmove').textContent=`선택한 사진 어종 옮기기 (${n})`;$('bmove').disabled=!n}
function renum(sec){const f=sec.querySelectorAll('.f img:not([hidden])').length,r=sec.querySelectorAll('.r img:not([hidden])').length;
 sec.querySelector('.nf').textContent=f;sec.querySelector('.nr').textContent=r;links.get(sec).querySelector('.c').textContent=`${f} / ${r}`}
const checkedSecs=()=>[...links].filter(([,row])=>row.firstChild.checked).map(([sec])=>sec);
const shownRest=secs=>secs.flatMap(s=>[...s.querySelectorAll('.r img:not([hidden])')].map(i=>i.dataset.p));
function countChecked(){const s=checkedSecs(),n=shownRest(s).length;$('bpurgesp').textContent=`체크한 ${s.length}종의 제외 사진 ${n}장 삭제`;$('bpurgesp').disabled=!n}
$('ckall').onchange=e=>{for(const row of links.values())if(row.style.display!=='none')row.firstChild.checked=e.target.checked;countChecked()};
// highlight the species at the top of the viewport
const io=new IntersectionObserver(es=>{for(const e of es)if(e.isIntersecting){for(const row of links.values())row.classList.remove('on');
 const row=links.get(e.target);row.classList.add('on');row.scrollIntoView({block:'nearest'})}},{rootMargin:'-60px 0px -90% 0px'});
for(const s of links.keys())io.observe(s);
const setMsg=t=>{$('msg').textContent=t};
const errs=e=>e.length?` · 오류 ${e.length}: ${e.slice(0,3).join(', ')}`:'';
const post=(url,body)=>fetch(url,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)}).then(r=>r.json());
async function run(kind){const ps=picked(kind==='delete'?'f':'r');if(!ps.length)return;
 const res=await post('/apply',{[kind]:ps});
 for(const [o,n] of Object.entries(res.moved)){const e=IMG.get(o);sel.delete(o);if(!e)continue;
  const sec=e.closest('section'), to=sec.querySelector(kind==='delete'?'.r':'.f');to.prepend(tile(n));e.remove();IMG.delete(o);renum(sec)}
 summary();count();countChecked();
 setMsg(`${Object.keys(res.moved).length}장 ${kind==='delete'?'삭제':T.back}`+errs(res.errors))}
// excluded photos -> deleted from disk
async function purge(ps,what){if(!ps.length)return;
 if(!confirm(`${what} ${ps.length}장을 디스크에서 완전히 삭제합니다. 되돌릴 수 없습니다. 계속할까요?`))return;
 const res=await post('/purge',{paths:ps}),secs=new Set();
 for(const p of res.purged){const e=IMG.get(p);sel.delete(p);if(!e)continue;secs.add(e.closest('section'));e.remove();IMG.delete(p)}
 for(const s of secs)renum(s);summary();count();countChecked();
 setMsg(`${res.purged.length}장 완전 삭제`+errs(res.errors))}
$('bdel').onclick=()=>run('delete');$('badd').onclick=()=>run('restore');
$('bpurge').onclick=()=>purge(picked('r'),'선택한 제외 사진');
$('bpurgesp').onclick=()=>{const s=checkedSecs(),names=s.map(x=>x.id.slice(3));
 purge(shownRest(s),`체크한 ${s.length}종(${names.slice(0,5).join(', ')}${names.length>5?' 외':''})의 제외 사진`)};
// move the selected photos to another species: dialog with every species (학명, 국명, 영명); a click (or arrow keys +
// Enter) moves them at once, each inside the place it was collected at. The moved photos get a blue frame
const mv=$('mv'),mvq=$('mvq'),mvlist=$('mvlist'),norm=s=>s.toLowerCase().replace(/[\\s_.()-]+/g,'');
const showPics=(el,srcs,n)=>el.replaceChildren(...srcs.map(u=>{const i=document.createElement('img');i.src=u;i.alt='';return i}),...(n>srcs.length?[`외 ${n-srcs.length}장`]:[]));
let act=null;
const rows=D.names.map((s,k)=>{const e=document.createElement('div');e.className='r3';e.id='mvo'+k;e.setAttribute('role','option');
 for(const v of [s.sci,s.ko,s.en]){const c=document.createElement('span');c.textContent=v||'–';e.appendChild(c)}
 e.onclick=()=>moveTo(s);mvlist.appendChild(e);return {e,s,hay:[s.sci,s.ko,s.en,s.alias].map(norm).join('|')}});
function setAct(r){if(act){act.e.classList.remove('act');act.e.removeAttribute('aria-selected')}act=r;mvq.setAttribute('aria-activedescendant',r?r.e.id:'');
 if(r){r.e.classList.add('act');r.e.setAttribute('aria-selected','true');r.e.scrollIntoView({block:'nearest'})}}
function search(){const ws=mvq.value.split(/\\s+/).map(norm).filter(Boolean);let first=null;
 for(const r of rows){const hit=ws.every(w=>r.hay.includes(w));r.e.hidden=!hit;if(hit&&!first)first=r}
 $('mvnone').hidden=!!first;mvlist.scrollTop=0;setAct(ws.length?first:null)}
mvq.oninput=search;
mvq.onkeydown=e=>{if(e.isComposing||e.keyCode===229)return;  // Enter that ends a 한글 composition is not a choice
 if(e.key==='Enter'){e.preventDefault();if(act)moveTo(act.s)}
 else if(e.key==='ArrowDown'||e.key==='ArrowUp'){e.preventDefault();const v=rows.filter(r=>!r.e.hidden),i=v.indexOf(act);
  if(v.length)setAct(v[e.key==='ArrowDown'?Math.min(i+1,v.length-1):Math.max(i-1,0)])}};
$('mvx').onclick=()=>mv.close();mv.onclick=e=>{if(e.target===mv)mv.close()};
$('bmove').onclick=()=>{const f=picked('f'),r=picked('r'),ps=[...f,...r];if(!ps.length)return;
 $('mvt').textContent=`사진 ${ps.length}장을 옮길 어종 선택`;
 const pics=ps.slice(0,8).map(thumbSrc);
 showPics($('mvpics'),pics,ps.length);
 $('mvl').hidden=!r.length;$('mvtrain').checked=false;$('mvl').querySelector('span').textContent=`제외 사진 ${r.length}장을 학습 사진으로 넣기 (체크하지 않으면 옮긴 어종의 '제외' 칸으로)`;
 mvq.value='';mv.showModal();search();mvq.focus()};
async function moveTo(s){if(!mv.open)return;const ps=[...picked('f'),...picked('r')],train=$('mvtrain').checked;mv.close();
 setMsg(`${ps.length}장 옮기는 중…`);
 const res=await post('/move',{paths:ps,species:s.dir,train,set:SET});if(res.error){setMsg(res.error);return}
 for(const i of root.querySelectorAll('img.moved'))i.classList.remove('moved');
 const done=Object.entries(res.moved),touched=new Set();let sec=document.getElementById('sp-'+res.section.name);
 if(done.length&&!sec){sec=addSection({...res.section,frames:[],rest:[]},[...root.children].find(x=>x.id.slice(3)>res.section.name)||null);io.observe(sec)}
 for(const [o,n] of done.reverse()){const e=IMG.get(o);sel.delete(o);if(D.why[o]){D.why[n]=D.why[o];delete D.why[o]}
  if(e){touched.add(e.closest('section'));e.remove();IMG.delete(o)}
  const i=tile(n);i.classList.add('moved');sec.querySelector(/[/](_removed|review)[/]/.test(n)?'.r':'.f').prepend(i);
  noteDate(n,res.section.name)}
 fillDates();if(sec)touched.add(sec);for(const x of touched)renum(x);applyFilter();count();countChecked();
 setMsg(`${done.length}장 옮김 → ${s.sci}${s.ko?` (${s.ko})`:''}`+(res.same?` · 이미 이 어종인 사진 ${res.same}장은 그대로`:'')+errs(res.errors));
 if(done.length&&sec.style.display!=='none'){const a=document.createElement('a');a.href='#'+sec.id;a.textContent='보러 가기';$('msg').append(' ',a)}}
// upload: image files dropped anywhere on the page go to the species whose '사진올리기' is checked, after a dialog asked
// for the place and the date
function setUp(sec){upTo=sec;for(const c of root.querySelectorAll('.up'))c.checked=!!sec&&c.closest('section')===sec;
 $('up').textContent=sec?`사진올리기: ${sec.id.slice(3)}`:''}
const drop=$('drop');let depth=0;
const hasFiles=e=>!!e.dataTransfer&&[...e.dataTransfer.types].includes('Files');
addEventListener('dragenter',e=>{if(!hasFiles(e))return;e.preventDefault();depth++;drop.hidden=false;drop.classList.toggle('no',!upTo);
 drop.textContent=upTo?`${upTo.id.slice(3)}에 올리기 — 놓으면 폴더와 날짜를 고릅니다`:"먼저 어종 이름 옆의 '사진올리기'를 체크하세요"});
addEventListener('dragover',e=>{if(!hasFiles(e))return;e.preventDefault();e.dataTransfer.dropEffect='copy'});
addEventListener('dragleave',e=>{if(hasFiles(e)&&--depth<=0){depth=0;drop.hidden=true}});
addEventListener('drop',e=>{if(!hasFiles(e))return;e.preventDefault();depth=0;drop.hidden=true;
 if(ud.open||mv.open)return;if(upTo)askUpload(upTo,[...e.dataTransfer.files]);else setMsg("먼저 어종 이름 옆의 '사진올리기'를 체크하세요")});
const isImg=f=>f.type.startsWith('image/')||/[.](jpe?g|png|webp|bmp|gif|tiff?)$/i.test(f.name);
// the dialog starts at the last choice, else at the place of this view; the date selected on the page wins
const ud=$('ud'),PLACE={coex:'COEX',busan:'부산',inat:'자체수집'};let ask=null,lastUp=null;
const ymd=d=>`20${d.slice(0,2)}-${d.slice(2,4)}-${d.slice(4)}`;
const upDir=(sec,place)=>place==='inat'?`dataset/inat_aquarium/${sec.dataset.own}`:`dataset/${place}_aquarium/frames/${sec.dataset.cls}`;
async function askUpload(sec,files){const fs=files.filter(isImg);
 if(!fs.length){setMsg('올릴 이미지 파일이 없습니다 (폴더는 안의 사진들을 골라 끌어다 놓으세요)');return}
 const urls=fs.slice(0,8).map(f=>URL.createObjectURL(f)),a=ask={sec,fs,urls,dates:null,place:lastUp?lastUp.place:PLACE[SET]?SET:'',date:/^[0-9]{6}$/.test(cur)?cur:lastUp?lastUp.date:''};
 $('udt').textContent=`${sec.id.slice(3)}에 사진 ${fs.length}장 올리기`;$('udgo').textContent=`${fs.length}장 올리기`;showPics($('udpics'),urls,fs.length);
 for(const r of document.getElementsByName('udp'))r.checked=r.value===a.place;
 setMsg('');drawDates();ud.showModal();
 const dates=await fetch(`/dates?cls=${encodeURIComponent(sec.dataset.cls)}&own=${encodeURIComponent(sec.dataset.own)}`).then(r=>r.json());
 if(ask===a){a.dates=dates;drawDates()}}
function drawDates(){const list=$('udlist'),say=t=>{const p=document.createElement('p');p.style.cssText='color:var(--mut);margin:6px 8px';p.textContent=t;list.replaceChildren(p);$('udgo').disabled=true;$('udto').textContent=''};
 if(!ask.place)return say('폴더를 먼저 고르세요');if(!ask.dates)return say('날짜를 불러오는 중…');
 const ds=ask.dates[ask.place],row=(v,...x)=>{const l=document.createElement('label'),r=document.createElement('input');r.type='radio';r.name='udd';r.value=v;l.append(r,...x);return l};
 const el=(t,c,s)=>{const e=document.createElement(t);e.className=c;e.textContent=s;return e};
 if(!ds.some(x=>x[0]===ask.date))ask.date='';
 const other=document.createElement('input');other.type='date';other.id='udother';other.setAttribute('aria-label','다른 날짜');
 const t=new Date();other.max=`${t.getFullYear()}-${String(t.getMonth()+1).padStart(2,'0')}-${String(t.getDate()).padStart(2,'0')}`;other.min='2000-01-01';
 const last=row('other','다른 날짜',other);
 list.replaceChildren(...ds.map(([d,n,all,kind])=>row(d,el('span','d',ymd(d)),el('small','',`이 어종 ${n}장 · 전체 ${all}장${kind?` · ${kind}`:''}`))),last);
 for(const r of document.getElementsByName('udd'))r.checked=r.value===ask.date;
 other.oninput=()=>{last.firstChild.checked=true;upState()};last.firstChild.onchange=()=>other.focus();upState()}
// the chosen date -> button and target line
function upState(){const r=[...document.getElementsByName('udd')].find(x=>x.checked),o=$('udother');
 ask.date=!r?'':r.value==='other'?(o.value&&o.validity.valid?o.value.slice(2).replaceAll('-',''):''):r.value;
 const ok=!!(ask.place&&ask.date);$('udgo').disabled=!ok;
 $('udto').textContent=ok?`→ ${upDir(ask.sec,ask.place)}/${ask.date}_up_…`:ask.place?'날짜를 고르세요':''}
$('udplaces').onchange=e=>{ask.place=e.target.value;drawDates()};$('udlist').onchange=upState;
$('udx').onclick=()=>ud.close();ud.onclose=()=>{if(ask){ask.urls.forEach(URL.revokeObjectURL);ask=null;setMsg('사진올리기를 취소했습니다')}};
$('udf').onsubmit=e=>{e.preventDefault();const {sec,fs,place,date,urls}=ask;if(!place||!date)return;
 urls.forEach(URL.revokeObjectURL);ask=null;ud.close();lastUp={place,date};upload(sec,fs,place,date)};
async function upload(sec,fs,place,date){const show=ALL||SET===place;
 let n=0,skip=0,done=0;const err=[],q=[...fs];
 const one=async()=>{for(let f;(f=q.shift());){
  try{const r=await fetch(`/upload?set=${place}&date=${date}&folder=${encodeURIComponent(place==='inat'?sec.dataset.own:sec.dataset.cls)}&name=${encodeURIComponent(f.name)}`,{method:'POST',body:f}).then(r=>r.json());
   if(r.error)err.push(`${f.name}: ${r.error}`);else if(r.skipped)skip++;else{n++;if(show){sec.querySelector('.f').prepend(tile(r.path));noteDate(r.path,sec.id.slice(3));renum(sec)}}}
  catch(x){err.push(`${f.name}: ${x}`)}
  setMsg(`올리는 중 ${++done}/${fs.length}`)}};
 await Promise.all([one(),one(),one()]);fillDates();applyFilter();
 setMsg(`${n}장 올림 → ${PLACE[place]} ${ymd(date)} (${upDir(sec,place)})`+(n&&!show?` · ${PLACE[place]} 화면에서 보입니다`:'')+(skip?` · 이미 있는 사진 ${skip}장 건너뜀`:'')+errs(err))}
// date selector: species of the session's videos plus species that have a photo from it (자체수집: removal reason)
const byDate=new Map(Object.entries(D.filmed).map(([d,v])=>[d,new Set(v)]));
for(const s of D.species)for(const p of [...s.frames,...s.rest]){const d=dateOf(p);if(d==='*')continue;if(!byDate.has(d))byDate.set(d,new Set());byDate.get(d).add(s.name)}
const dateSel=$('date'),qIn=$('q'),setSel=$('set');
const dateName=d=>d==='ss'?'스크린샷':isDate(d)?`20${d.slice(0,2)}-${d.slice(2,4)}-${d.slice(4)}`:(WHY[d]||d);
setSel.value=SET;setSel.onchange=()=>{location.href=setSel.value==='coex'?location.pathname:'?set='+setSel.value};
$('help').textContent=HELP;document.title=T.title;document.body.classList.add(SET);
if(SET==='inat'||ALL)dateSel.setAttribute('aria-label',ALL?'촬영 날짜·제외 사유':'제외 사유');
// also after a move or an upload: a photo may open a date the page did not have
function noteDate(p,name){const d=dateOf(p);if(d==='*')return;if(!byDate.has(d))byDate.set(d,new Set());byDate.get(d).add(name)}
function fillDates(){dateSel.replaceChildren(new Option(`${T.all} (${links.size}종)`,''));
const keys=[...byDate.keys()].sort();
for(const [label,ds] of [['촬영 날짜',keys.filter(isDate)],['자체수집 제외 사유',keys.filter(d=>!isDate(d))]]){if(!ds.length)continue;
 let g=dateSel;if(ALL){g=document.createElement('optgroup');g.label=label;dateSel.appendChild(g)}
 for(const d of ds)g.appendChild(new Option(`${dateName(d)} (${byDate.get(d).size}종)`,d))}
dateSel.value=cur}
fillDates();
function summary(){let f=0,r=0,n=0;for(const s of root.children){if(s.style.display==='none')continue;n++;f+=+s.querySelector('.nf').textContent;r+=+s.querySelector('.nr').textContent}
 $('info').textContent=`${n}종 · ${T.top} ${f} · 제외 ${r}`}
function applyFilter(){const q=qIn.value.toLowerCase(),names=cur?byDate.get(cur):null;
 for(const s of root.children){const d=s.dataset.name.includes(q)&&(!names||names.has(s.id.slice(3)))?'':'none';s.style.display=d;links.get(s).style.display=d}
 summary()}
function setDate(d){cur=d;for(const i of root.querySelectorAll('img')){i.hidden=hid(i.dataset.d);if(i.hidden&&i.classList.contains('sel'))mark(i,false)}
 for(const s of root.children)renum(s);applyFilter();count();countChecked()}
dateSel.onchange=()=>{setDate(dateSel.value);const u=new URLSearchParams(SET==='coex'?{}:{set:SET});if(cur)u.set('date',cur);
 history.replaceState(null,'',u.toString()?'?'+u:location.pathname);scrollTo(0,0)};
qIn.oninput=applyFilter;
const d0=new URLSearchParams(location.search).get('date');if(d0&&byDate.has(d0)){dateSel.value=d0;setDate(d0)}else{applyFilter();count();countChecked()}
</script></body></html>"""


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default="0.0.0.0", help="0.0.0.0: also reachable from the local network")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args()
    man = Manifests()

    class H(BaseHTTPRequestHandler):
        def send(self, code, body: bytes, ctype):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def send_json(self, res: dict):
            self.send(200, json.dumps(res, ensure_ascii=False).encode("utf-8"), "application/json")

        def do_GET(self):
            u = urlparse(self.path)
            if u.path == "/":
                which = parse_qs(u.query).get("set", ["coex"])[0]
                try:
                    with LOCK:
                        data = json.dumps(listing(which if which in VIEWS else "coex"), ensure_ascii=False)
                except SystemExit as e:  # a label or species table that cannot be read (data_sites.py)
                    return self.send(500, str(e).encode("utf-8"), "text/plain; charset=utf-8")
                self.send(200, PAGE.replace("__DATA__", data).encode("utf-8"), "text/html; charset=utf-8")
            elif u.path == "/ping":  # rename_species.py asks whether this page reloads a manifest it rewrites
                self.send_json(dict(app="review_frames", reloads_manifests=True))
            elif u.path == "/dates":
                q = parse_qs(u.query)
                with LOCK:
                    res = upload_dates(q.get("cls", [""])[0], q.get("own", [""])[0])
                self.send_json(res)
            elif u.path == "/thumb":
                try:
                    q = parse_qs(u.query)
                    size = max(s for s in THUMB_SIZES if s <= int(q.get("s", ["0"])[0]) or s == THUMB_SIZES[0])
                    self.send(200, thumb(q["p"][0], size), "image/jpeg")
                except Exception:
                    self.send(404, b"", "text/plain")
            else:
                self.send(404, b"", "text/plain")

        def do_POST(self):
            u = urlparse(self.path)
            n = int(self.headers.get("Content-Length") or 0)
            if u.path == "/upload":
                q = parse_qs(u.query)
                if not 0 < n <= MAX_UPLOAD:
                    return self.send_json(dict(error=f"파일 크기 {n >> 20} MB (최대 {MAX_UPLOAD >> 20} MB)"))
                data = self.rfile.read(n)
                try:
                    with LOCK:
                        res = save_upload(*(q.get(k, [""])[0] for k in ("set", "date", "folder", "name")), data)
                except ValueError as e:
                    return self.send_json(dict(error=str(e)))
                return self.send_json(res)
            if u.path not in ("/apply", "/purge", "/move"):
                return self.send(404, b"", "text/plain")
            body = json.loads(self.rfile.read(n))
            with LOCK:
                man.refresh()
                if u.path == "/apply":
                    res = apply(man, body.get("delete", []), body.get("restore", []))
                    print(f"{len(res['moved'])} moved, {len(res['errors'])} errors", flush=True)
                elif u.path == "/move":
                    try:
                        res = move_species(man, body.get("paths", []), body.get("species", ""), bool(body.get("train")),
                                           body.get("set", "coex"))
                        print(f"{len(res['moved'])} moved to another species, {len(res['errors'])} errors", flush=True)
                    except (ValueError, SystemExit) as e:  # SystemExit: a species table that cannot be read
                        res = dict(error=str(e))
                else:
                    res = purge(man, body.get("paths", []))
                    print(f"{len(res['purged'])} deleted from disk, {len(res['errors'])} errors", flush=True)
            self.send_json(res)

        def log_message(self, *args):
            pass

    srv = ThreadingHTTPServer((a.host, a.port), H)
    url = f"http://localhost:{a.port}"
    ips = lan_ips() if a.host == "0.0.0.0" else []
    print(f"review page: {url}" + "".join(f"  http://{ip}:{a.port}" for ip in ips) + "  (Ctrl+C to stop)", flush=True)
    if not a.no_browser:
        webbrowser.open(url)
    srv.serve_forever()


if __name__ == "__main__":
    main()
