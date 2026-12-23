"""
Rename a species (= AI label, the training class) everywhere the data carries its name.

The scientific name is the label: the label tables, the species folders and the photo file names all spell it, and
training reads a photo's species from its folder. The species DB page (species_db_app.py) calls this from its
[라벨 동기화] button (label_sync.py), for the labels whose 학명 was edited in the list; it also runs by hand.

What changes (old -> new; folder <Old> -> <New> = data_sites.slug of the names)
    label tables   dataset/coex_aquarium/species.csv (학명), video_labels.csv, species_info.csv, web_images.csv (species),
                   species_alias.csv (spellings that pointed at old point at new; when old is an iNaturalist class name
                   (dataset/inat_aquarium/taxonomy.csv) it becomes an alias of new, so the iNat tables keep finding it)
    folders        dataset/{coex,busan}_aquarium/frames/<Old>, review/<Old>, review/{_held,_rejected,_deleted}/<Old>,
                   dataset/inat_aquarium/<Old>, dataset/_removed/*/dataset/inat_aquarium/<Old>
    file names     in every species folder of those places (a crop moved by hand lies in another species' folder):
                   video crops <session>_<Old>[_k]_f<frame>_t<track>.jpg and screenshots ss_<Old>_<date>_<time>.png
    videos         the label's videos whose file name is the old name, alone or with a number (Old.mp4, Old2.mp4,
                   Old_2.mp4, Old (3).mp4; also written with underscores): dataset/<site>/videos/<session>/ and
                   dataset/inat_aquarium/_videos/<session>/, video_labels.csv (file), and what is keyed by the video:
                   output/coex_aquarium/<session>/cache/<stem>.* (and "file" in its .json), thumbs/<video id>_t*.jpg,
                   the video ids in manifest.csv, tracks.csv, videos.csv, overrides.json and review.html, mined.csv.
                   So the hand decisions of overrides.json and the pass-1 cache stay valid, and extract_frames.py
                   names the crops as before. A video named otherwise (a typo, filmed under another name) keeps its name.
    bookkeeping    output/coex_aquarium/<session>/manifest.csv (species, dest), tracks.csv and videos.csv (species),
                   removed_crops.csv (file); dataset/_removed/*/removed.csv (path, species);
                   output/classifier_crops/views_pool.csv and upload_boxes.csv (paths: the cached embeddings and boxes
                   of the renamed photos stay valid); dataset/sealife_images/images.csv (original);
                   MySQL sealife_entry.species_csv_name (the AI 라벨 column) and sealife_image_info.original
What does not change
    videos on other machines or drives (a NAS copy keeps its file names)
    dataset/inat_aquarium_crops and the iNat tables (boxes.csv, metadata_all.csv, taxonomy.csv): keyed by the photo as
    it was downloaded; training finds a photo by its id in whatever folder it lies now
    trained models (output/classifier, output/onnx, the app): the class takes the new name at the next training
    reports and backups (output/*/..., dataset/_removed/<backup folders>); in review.html only the video ids and
    file names follow, so its thumbnails keep working

Refused: new is already a label (that would merge two classes), a folder, file or video of the new name exists,
the renamed videos would change the numbering of the crops (<session>_<Species>_<k>), or
review_frames.py is running in a version that does not reload the manifests it holds (it would write the old paths
back: restart it).

Every run that changes something leaves output/species_rename/<time>_<Old>__<New>/ with plan.json (every rename) and
the text files as they were (before/). Undo = the same command with the two names swapped.

Usage:
    python rename_species.py "Old name" "New name"            # dry run: what would change
    python rename_species.py "Old name" "New name" --apply
"""

import argparse
import csv
import io
import json
import os
import re
import shutil
import sys
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
SITE_DIRS = ("coex_aquarium", "busan_aquarium")
POOLS = ("_held", "_rejected", "_deleted")
EXTS = {".jpg", ".jpeg", ".png"}
# what follows <session>_<Species>_ in a crop's name: [video number, m<n> or OB marks] f<frame>_t<track>.<ext>.
# Strict on purpose: 261204_Labidochromis_caeruleus_yellow_lab_f000010_t3.jpg is not a crop of Labidochromis_caeruleus.
CROP_TAIL = r"(?:(?:\d+|m\d+|OB)_){0,2}f\d+_t\d+\.[A-Za-z]+"
BAD_CHARS = re.compile(r'[\t\r\n,"\\/:*?<>|]')
VIDEO_TAIL = re.compile(r"[^A-Za-z]*")  # what may follow the species name in a video's file stem: separators, a number
CACHE_TAIL = re.compile(r"\.csv|\.json|\.npz|\.[A-Za-z0-9_]+\.npy")  # output/coex_aquarium/<session>/cache/<stem><this>
REVIEW_PORT = 8765


class RenameError(Exception):
    pass


def slug(s: str) -> str:
    """Species name -> folder name (data_sites.slug)."""
    return re.sub(r"[^0-9A-Za-z]+", "_", s).strip("_")


def _col(path: Path, col: str, sep: str = ",") -> list[str]:
    if not path.is_file():
        return []
    d = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig", sep=sep)
    d.columns = [c.split("\n")[0].strip() for c in d.columns]  # species.csv headers carry a second line
    return [v.strip() for v in d[col]] if col in d else []


def label_tables(root: Path = ROOT) -> dict:
    """The names the label data knows: master (species.csv 학명), classes (every species a photo can be filed under,
    as data_sites.species_table), alias (spelling -> class), inat (iNaturalist class names)."""
    coex = root / "dataset" / "coex_aquarium"
    alias_csv = coex / "species_alias.csv"
    alias = dict(zip(_col(alias_csv, "alias"), _col(alias_csv, "species")))
    master = [s for s in _col(coex / "species.csv", "학명", "\t") if s]
    inat = [s for s in _col(root / "dataset" / "inat_aquarium" / "taxonomy.csv", "species") if s]
    classes = {*master, *_col(coex / "video_labels.csv", "species"), *_col(coex / "species_info.csv", "species"),
               *(alias.get(s, s) for s in inat)} - {""}
    return dict(master=set(master), classes=classes, alias=alias, inat=set(inat))


def label_lookup(root: Path = ROOT):
    """학명 -> the AI label (class) it is in the label data: itself, or through species_alias.csv; None = no such class."""
    t = label_tables(root)
    return lambda sci: (lambda c: c if c in t["classes"] else None)(t["alias"].get(sci, sci))


def species_bases(root: Path = ROOT) -> list[Path]:
    """Every folder whose sub-folders are species folders that follow the label's name."""
    out = []
    for site in SITE_DIRS:
        d = root / "dataset" / site
        out += [d / "frames", d / "review", *(d / "review" / p for p in POOLS)]
    out.append(root / "dataset" / "inat_aquarium")
    out += sorted((root / "dataset" / "_removed").glob("*/dataset/inat_aquarium"))
    return [b for b in out if b.is_dir()]


def rename_name(name: str, a: str, b: str) -> str:
    """File name with the species folder name a in it -> the same with b (video crop, screenshot); else unchanged."""
    m = re.fullmatch(rf"(\d{{6}})_{re.escape(a)}_({CROP_TAIL})", name)
    if m:
        return f"{m.group(1)}_{b}_{m.group(2)}"
    m = re.fullmatch(rf"ss_{re.escape(a)}_(\d{{8}}_\d{{6}}.*)", name)
    return f"ss_{b}_{m.group(1)}" if m else name


def video_file(file: str, old: str, new: str) -> str:
    """File name of a video labelled `old` -> its name once the label is `new`. Only a name that is the old name, alone
    or followed by a number / separators, changes: 'Old.mp4', 'Old2.mp4', 'Old_2.mp4', 'Old (3).mp4', and the same
    written the folder way ('Old_name2.mp4' -> slug(new) + '2.mp4'). Any other name (a typo, the name it was filmed
    under, a descriptive suffix) is returned as it is."""
    stem, ext = Path(file).stem, Path(file).suffix
    if stem.startswith(old) and VIDEO_TAIL.fullmatch(stem[len(old):]):
        return new + stem[len(old):] + ext
    a = slug(old).lower()
    for i in range(1, len(stem) + 1):
        if slug(stem[:i]).lower() == a:
            head, tail = stem[:i], stem[i:]
            if not VIDEO_TAIL.fullmatch(tail):
                return file
            return (slug(new) if "_" in head and " " not in head else new) + tail + ext
    return file


def crop_prefixes(rows) -> dict:
    """[(session, file, species)] of one session in table order -> {video id: crop prefix <session>_<folder>[_k]}, as
    extract_frames.crop_prefixes numbers the videos of a species: the video named like the folder first."""
    out, seen = {}, {}
    for session, file, species in sorted(rows, key=lambda r: slug(Path(r[1]).stem) != slug(r[2])):
        key = (session, slug(species))
        seen[key] = seen.get(key, 0) + 1
        out[f"{session}_{slug(Path(file).stem)}"] = f"{session}_{key[1]}" + (f"_{seen[key]}" if seen[key] > 1 else "")
    return out


def rename_path(path: str, a: str, b: str) -> str:
    """A photo path as the tables write it (either slash) -> where the photo is after the rename."""
    if not path or a not in path:
        return path
    back = "\\" in path
    parts = path.replace("\\", "/").split("/")
    if len(parts) >= 3 and parts[-2] == a and parts[-3] in ("frames", "review", "inat_aquarium", *POOLS):
        parts[-2] = b
    if len(parts) >= 3 and parts[-3] in ("frames", "review", "inat_aquarium", *POOLS):  # not inat_aquarium_crops, videos
        parts[-1] = rename_name(parts[-1], a, b)
    out = "/".join(parts)
    return out.replace("/", "\\") if back else out


def review_server(port: int = REVIEW_PORT) -> str:
    """off: review_frames.py is not running on this PC; ok: it reloads a manifest another program changed;
    old: it is a version that keeps its own copy and would write the old paths back."""
    if not port:
        return "off"
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/ping", timeout=3) as r:
            return "ok" if json.loads(r.read()).get("reloads_manifests") else "old"
    except urllib.error.HTTPError:
        return "old"
    except (OSError, ValueError):
        return "off"


@dataclass
class Plan:
    old: str
    new: str
    root: Path
    dirs: list = field(default_factory=list)      # (folder, folder after)
    files: list = field(default_factory=list)     # (file where it lies now, new name)
    texts: dict = field(default_factory=dict)     # file -> (bytes to write, cells changed)
    problems: list = field(default_factory=list)  # reasons not to do it
    notes: list = field(default_factory=list)
    photos: int = 0                               # photos in the renamed folders
    kind: str = "rename"                          # names: only tables are rewritten, old == new (label_sync.py)
    extra: dict = field(default_factory=dict)     # more for plan.json
    videos: list = field(default_factory=list)    # (session, file, new file name) of the label's renamed videos
    others: list = field(default_factory=list)    # (file where it lies now, new name): video files, cache, thumbs
    kept_videos: list = field(default_factory=list)  # session/file of the label's videos that keep their name
    origin: dict = field(default_factory=dict)    # rewritten file that is renamed first -> where it lies now

    @property
    def a(self):
        return slug(self.old)

    @property
    def b(self):
        return slug(self.new)

    def rel(self, p: Path) -> str:
        return p.relative_to(self.root).as_posix()

    def summary(self) -> dict:
        return dict(old=self.old, new=self.new, folder_old=self.a, folder_new=self.b,
                    dirs=[[self.rel(s), self.rel(d)] for s, d in self.dirs], photos=self.photos,
                    files=len(self.files), file_examples=[[s.name, n] for s, n in self.files[:3]],
                    videos=[list(v) for v in self.videos], kept_videos=self.kept_videos,
                    texts=[[self.rel(p), n] for p, (_, n) in self.texts.items()],
                    problems=self.problems, notes=self.notes)

    def nothing(self) -> bool:
        return not (self.dirs or self.files or self.texts or self.others)


def _same_entry(x: Path, y: Path) -> bool:
    return str(x).lower() == str(y).lower()  # Windows: a rename that only changes the case meets "itself"


def _edit_csv(plan: Plan, path: Path, change, sep: str = ",", always: bool = False):
    """Rewrite a comma-separated table with `change(table) -> cells changed`, every cell kept as the text it is.
    A table that names neither the old name nor its folder is not read, unless `always`."""
    if not path.is_file():
        return
    raw = path.read_bytes()
    if not always and plan.old.encode() not in raw and plan.a.encode() not in raw:
        return
    bom, crlf = raw.startswith(b"\xef\xbb\xbf"), b"\r\n" in raw[:1 << 16]
    d = pd.read_csv(io.BytesIO(raw), dtype=str, keep_default_na=False, encoding="utf-8-sig", sep=sep)
    write = lambda t: t.to_csv(index=False, sep=sep, lineterminator="\r\n" if crlf else "\n").encode(
        "utf-8-sig" if bom else "utf-8")
    same_format = write(d) == raw
    n = change(d)
    if n:
        plan.texts[path] = (write(d), int(n))
        if not same_format:
            plan.notes.append(f"{plan.rel(path)}: 표 형식(따옴표·줄바꿈)이 표준으로 정리됩니다")


def _swap(d: pd.DataFrame, col: str, old: str, new: str) -> int:
    if col not in d:
        return 0
    hit = d[col] == old
    d.loc[hit, col] = new
    return int(hit.sum())


def _edit_text(plan: Plan, path: Path, pairs: list, check=None):
    """Replace exact strings [(old, new)] in a text file (overrides.json, review.html). check(before, after) -> bool."""
    if not path.is_file():
        return
    raw = path.read_bytes()
    bom = raw.startswith(b"\xef\xbb\xbf")
    text = raw.decode("utf-8-sig")
    out, n = text, 0
    for x, y in pairs:
        n += out.count(x)
        out = out.replace(x, y)
    if not n:
        return
    if check is not None and not check(text, out):
        plan.problems.append(f"{plan.rel(path)}: 고친 결과를 확인하지 못했습니다")
        return
    plan.texts[path] = (out.encode("utf-8-sig" if bom else "utf-8"), n)


def _json_ids(v, ids: dict):
    """A parsed JSON value with every string / key that is an old video id replaced."""
    if isinstance(v, dict):
        return {ids.get(k, k): _json_ids(x, ids) for k, x in v.items()}
    if isinstance(v, list):
        return [_json_ids(x, ids) for x in v]
    return ids.get(v, v) if isinstance(v, str) else v


def _plan_videos(p: Plan, labels_csv: Path) -> dict:
    """The label's videos that follow the rename: files, cache, thumbs (p.videos, p.others, the cache .json in p.texts).
    -> {session: ({file: new file}, {video id: new video id})} for the tables."""
    if not labels_csv.is_file():
        return {}
    lab = pd.read_csv(labels_csv, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    if not {"session", "file", "species"} <= set(lab.columns):
        return {}
    site = lab["site"].replace("", "coex") if "site" in lab else pd.Series("coex", index=lab.index)
    out = {}
    for i in lab.index[lab["species"] == p.old]:
        session, file = lab.at[i, "session"], lab.at[i, "file"]
        new = video_file(file, p.old, p.new)
        if new == file:
            p.kept_videos.append(f"{session}/{file}")
            continue
        vdir = (p.root / "dataset" / "inat_aquarium" / "_videos" if site[i] == "common"
                else p.root / "dataset" / f"{site[i]}_aquarium" / "videos") / session
        p.videos.append((session, file, new))
        files, ids = out.setdefault(session, ({}, {}))
        files[file] = new
        if ((lab["session"] == session) & (lab["file"].str.lower() == new.lower()) & (lab.index != i)).any():
            p.problems.append(f"세션 {session} 에 이미 있는 영상 이름입니다: {new}")
        src, dst = vdir / file, vdir / new
        if src.is_file():
            if dst.exists() and not _same_entry(src, dst):
                p.problems.append(f"이미 있는 영상: {p.rel(dst)}")
            p.others.append((src, new))
        else:
            p.notes.append(f"영상 파일이 이 PC에 없어 기록만 바꿉니다: {session}/{file}")
        stem, stem2 = Path(file).stem, Path(new).stem
        old_id, new_id = f"{session}_{slug(stem)}", f"{session}_{slug(stem2)}"
        if old_id != new_id:
            ids[old_id] = new_id
        work = p.root / "output" / "coex_aquarium" / session
        if (work / "cache").is_dir():
            names = {f.name for f in os.scandir(work / "cache")}
            for name in sorted(names):
                if name.startswith(stem) and CACHE_TAIL.fullmatch(name[len(stem):]):
                    now = stem2 + name[len(stem):]
                    if now in names and now != name:
                        p.problems.append(f"이미 있는 파일: {p.rel(work / 'cache' / now)}")
                    p.others.append((work / "cache" / name, now))
                    if name == stem + ".json":  # the cached name of the video: extract_frames writes it to videos.csv
                        text = (work / "cache" / name).read_bytes().decode("utf-8")  # bytes: line ends stay
                        for ascii_ in (True, False):
                            x, y = json.dumps(file, ensure_ascii=ascii_), json.dumps(new, ensure_ascii=ascii_)
                            if x in text:
                                p.texts[work / "cache" / now] = (text.replace(x, y).encode("utf-8"), text.count(x))
                                p.origin[work / "cache" / now] = work / "cache" / name
                                break
        if old_id != new_id and (work / "thumbs").is_dir():
            tail = re.compile(re.escape(old_id) + r"(_t\d+\.jpg)")
            for f in os.scandir(work / "thumbs"):
                m = tail.fullmatch(f.name)
                if m:
                    p.others.append((Path(f.path), new_id + m.group(1)))
    # the crops of a session are numbered by the order of its videos: that order must not change with the names
    for session, (files, ids) in out.items():
        rows = [(r.session, r.file, r.species) for r in lab[(lab["session"] == session) & (lab["species"] != "")].itertuples()]
        before = crop_prefixes(rows)
        after = crop_prefixes([(s, files.get(f, f) if sp == p.old else f, p.new if sp == p.old else sp) for s, f, sp in rows])
        head, clash = f"{session}_{p.a}", []
        for (s, f, sp), old_id in zip(rows, [f"{r[0]}_{slug(Path(r[1]).stem)}" for r in rows]):
            new_id = ids.get(old_id, old_id) if sp == p.old else old_id
            want = before[old_id]
            if sp == p.old and (want == head or want.startswith(head + "_")):
                want = f"{session}_{p.b}" + want[len(head):]
            if after.get(new_id) != want:
                clash.append(f)
        if len(after) < len(before):
            p.problems.append(f"세션 {session}: 영상 이름을 바꾸면 같은 영상 번호(video id)가 둘이 됩니다")
        elif clash:
            p.problems.append(f"세션 {session}: 영상 이름을 바꾸면 crop 이름의 영상 순번이 달라집니다 ({', '.join(clash[:3])})")
    if p.kept_videos:
        p.notes.append(f"이름에 옛 학명이 없어 그대로 두는 영상 {len(p.kept_videos)}개: " + ", ".join(p.kept_videos[:4])
                       + (" …" if len(p.kept_videos) > 4 else ""))
    return out


def _map(d: pd.DataFrame, col: str, fn) -> int:
    if col not in d:
        return 0
    now = d[col].map(fn)
    n = int((now != d[col]).sum())
    d[col] = now
    return n


def master_rows(path: Path):
    """species.csv as it is written -> (header names without their second line, records)."""
    rows = list(csv.reader(io.StringIO(path.read_bytes().decode("utf-8-sig"), newline=""), delimiter="\t"))
    return [c.split("\n")[0].strip() for c in rows[0]], rows[1:]


def _edit_master_cells(plan: Plan, path: Path, sci: str, cells: dict):
    """species.csv is a hand-kept tab-separated sheet with quoted two-line headers: change cells {column: text} of the
    one row whose 학명 is `sci`, in place (the line is rewritten, everything else stays byte for byte). A row that is
    not there, or cells that already hold the text, change nothing."""
    if not path.is_file():
        return
    raw = path.read_bytes()
    bom = raw.startswith(b"\xef\xbb\xbf")
    text = raw.decode("utf-8-sig")
    rows = list(csv.reader(io.StringIO(text, newline=""), delimiter="\t"))
    head = [c.split("\n")[0].strip() for c in rows[0]]
    missing = [c for c in ("학명", *cells) if c not in head]
    if missing:
        plan.problems.append(f"{plan.rel(path)}: {', '.join(missing)} 컬럼을 찾을 수 없습니다")
        return
    i = head.index("학명")
    if not any(len(r) > i and r[i].strip() == sci for r in rows[1:]):
        return
    lines = text.splitlines(keepends=True)
    first = sum(c.count("\n") for c in rows[0]) + 1  # the header record takes this many lines
    hits, changed = 0, 0
    for k in range(first, len(lines)):
        body = lines[k].rstrip("\r\n")
        f = next(csv.reader([body], delimiter="\t"), []) if '"' in body else body.split("\t")
        if len(f) <= i or f[i].strip() != sci:
            continue
        hits += 1
        f += [""] * (len(head) - len(f))
        for col, value in cells.items():
            if f[head.index(col)].strip() != value:
                f[head.index(col)] = value
                changed += 1
        if any(ch in v for v in f for ch in '"\t\r\n'):
            buf = io.StringIO()
            csv.writer(buf, delimiter="\t", lineterminator="").writerow(f)
            line = buf.getvalue()
        else:
            line = "\t".join(f)
        lines[k] = line + lines[k][len(body):]
    if hits != 1:
        plan.problems.append(f"{plan.rel(path)}: 학명 '{sci}' 행을 한 곳으로 특정할 수 없습니다 ({hits}곳)")
        return
    if not changed:
        return
    out = "".join(lines)
    after = list(csv.reader(io.StringIO(out, newline=""), delimiter="\t"))
    want = [dict(zip(head, r + [""] * (len(head) - len(r)))) for r in rows[1:]]
    for r in want:
        if r["학명"].strip() == sci:
            r.update(cells)
    got = [dict(zip(head, r + [""] * (len(head) - len(r)))) for r in after[1:]]
    same = lambda x, y: all(x[c] == y[c] or (c in cells and x[c].strip() == y[c].strip()) for c in head)  # noqa: E731
    if after[0] != rows[0] or len(got) != len(want) or not all(same(x, y) for x, y in zip(got, want)):
        plan.problems.append(f"{plan.rel(path)}: 고친 결과를 확인하지 못했습니다")
        return
    plan.texts[path] = (out.encode("utf-8-sig" if bom else "utf-8"), changed)


def _edit_master(plan: Plan, path: Path):
    """The one 학명 cell of species.csv: old -> new."""
    _edit_master_cells(plan, path, plan.old, {"학명": plan.new})


def _edit_alias(plan: Plan, path: Path, inat: set):
    if not path.is_file():
        return
    raw = path.read_bytes()
    crlf = b"\r\n" in raw[:1 << 16]
    d = pd.read_csv(io.BytesIO(raw), dtype=str, keep_default_na=False, encoding="utf-8-sig")
    before = len(d)
    undo = bool(((d["alias"] == plan.new) & (d["species"] == plan.old)).any())  # new was a spelling of old: a rename back
    n = _swap(d, "species", plan.old, plan.new)
    d = d[d["alias"] != plan.new]  # the class's own name is not an alias of it
    n += before - len(d)
    if plan.old in inat and not undo and not (d["alias"] == plan.old).any():
        row = {c: "" for c in d.columns}
        row.update(alias=plan.old, species=plan.new)
        if "note" in d:
            row["note"] = f"iNat class name; renamed to {plan.new} on {datetime.now():%Y-%m-%d} (rename_species.py)"
        d = pd.concat([d, pd.DataFrame([row])], ignore_index=True)
        n += 1
    if n:
        plan.texts[path] = (d.to_csv(index=False, lineterminator="\r\n" if crlf else "\n").encode(
            "utf-8-sig" if raw.startswith(b"\xef\xbb\xbf") else "utf-8"), n)


def plan(old: str, new: str, root: Path = ROOT, review_port: int = REVIEW_PORT) -> Plan:
    """What renaming the label old to new changes under `root` (nothing is touched)."""
    old, new = " ".join(old.split()), " ".join(new.split())
    p = Plan(old, new, Path(root))
    t = label_tables(p.root)
    a, b = p.a, p.b
    bases = species_bases(p.root)
    if old == new:
        p.problems.append("이름이 같습니다")
        return p
    if not new or not b or BAD_CHARS.search(new):
        p.problems.append(f"새 이름 '{new}' 은(는) 라벨로 쓸 수 없습니다 (비어 있거나 , \" / \\ 같은 글자가 있음)")
        return p
    if old not in t["classes"] and not any((base / a).is_dir() for base in bases):
        p.problems.append(f"'{old}' 은(는) 라벨 데이터에 없는 이름입니다")
        return p
    if new in t["classes"] or new in t["alias"] and t["alias"][new] != old:
        p.problems.append(f"'{new}' 은(는) 이미 있는 라벨입니다 (두 라벨을 합치는 일은 하지 않습니다)")
    clash = sorted(c for c in t["classes"] | set(t["alias"]) if c not in (old, new) and slug(c).lower() == b.lower())
    if clash:
        p.problems.append(f"새 폴더 이름 {b} 이(가) 다른 라벨 {clash[0]} 의 폴더와 같습니다")
    if review_server(review_port) == "old":
        p.problems.append(f"이 PC에서 review 페이지(review_frames.py, 포트 {review_port})가 예전 버전으로 실행 중입니다. "
                          "그대로 두면 review 페이지가 옛 경로를 다시 써 넣으므로, review_frames.py를 재시작한 뒤 다시 하세요")

    # folders, then the file names inside every species folder
    if a != b:
        for base in bases:
            src, dst = base / a, base / b
            if src.is_dir():
                if dst.exists() and not _same_entry(src, dst):
                    p.problems.append(f"이미 있는 폴더: {p.rel(dst)}")
                p.dirs.append((src, dst))
                p.photos += sum(1 for f in os.scandir(src) if f.is_file() and Path(f.name).suffix.lower() in EXTS)
        for base in bases:
            for d in os.scandir(base):
                if not d.is_dir() or d.name.startswith("_"):
                    continue
                names = {f.name for f in os.scandir(d.path) if f.is_file()}
                for name in sorted(names):
                    now = rename_name(name, a, b)
                    if now != name:
                        if now in names or (now.lower() != name.lower() and now.lower() in {x.lower() for x in names}):
                            p.problems.append(f"이미 있는 파일: {p.rel(Path(d.path) / now)}")
                        p.files.append((Path(d.path) / name, now))

    # label tables; the label's videos take the new name with it
    coex = p.root / "dataset" / "coex_aquarium"
    vids = _plan_videos(p, coex / "video_labels.csv")

    def label_rows(d):
        mine, n = d["species"] == old, 0
        for i in d.index[mine] if vids else ():
            now = vids.get(d.at[i, "session"], ({}, {}))[0].get(d.at[i, "file"])
            if now:
                d.at[i, "file"], n = now, n + 1
        return n + _swap(d, "species", old, new)

    _edit_master(p, coex / "species.csv")
    _edit_csv(p, coex / "video_labels.csv", label_rows)
    for f in ("species_info.csv", "web_images.csv"):
        _edit_csv(p, coex / f, lambda d: _swap(d, "species", old, new))
    _edit_alias(p, coex / "species_alias.csv", t["inat"])

    # bookkeeping that points at the photos and the videos
    path_fn = lambda v: rename_path(v, a, b)
    for s in sorted((p.root / "output" / "coex_aquarium").glob("*/manifest.csv")):
        files, ids = vids.get(s.parent.name, ({}, {}))
        id_fn, file_fn, force = (lambda v: ids.get(v, v)), (lambda v: files.get(v, v)), bool(files)
        _edit_csv(p, s, lambda d: _map(d, "video_id", id_fn) + _swap(d, "species", old, new) + _map(d, "dest", path_fn), always=force)
        _edit_csv(p, s.parent / "tracks.csv", lambda d: _map(d, "video", id_fn) + _swap(d, "species", old, new), always=force)
        _edit_csv(p, s.parent / "videos.csv", lambda d: _map(d, "video_id", id_fn) + _map(d, "file", file_fn)
                  + _swap(d, "species", old, new), always=force)
        _edit_csv(p, s.parent / "mined.csv", lambda d: _map(d, "file", file_fn) + _swap(d, "species", old, new), always=force)
        _edit_csv(p, s.parent / "youtube.csv", lambda d: _swap(d, "species", old, new))
        _edit_csv(p, s.parent / "removed_crops.csv", lambda d: _map(d, "file", lambda v: rename_name(v, a, b)))
        if ids:
            quoted = [(json.dumps(x, ensure_ascii=e), json.dumps(y, ensure_ascii=e)) for x, y in ids.items() for e in (True, False)]
            quoted = list(dict.fromkeys(quoted))
            _edit_text(p, s.parent / "overrides.json", quoted,
                       lambda was, now: json.loads(now) == _json_ids(json.loads(was), ids))
        if files:  # the session's report: only its video ids and file names, so its thumbnails still show
            names = [(json.dumps(x, ensure_ascii=e), json.dumps(y, ensure_ascii=e)) for x, y in [*ids.items(), *files.items()]
                     for e in (True, False)]
            _edit_text(p, s.parent / "review.html", list(dict.fromkeys(names)))
    for f in sorted((p.root / "dataset" / "_removed").glob("*/removed.csv")):
        _edit_csv(p, f, lambda d: _map(d, "path", path_fn) + _swap(d, "species", a, b))
    work = p.root / "output" / "classifier_crops"
    _edit_csv(p, work / "views_pool.csv", lambda d: _map(d, "crop_path", path_fn))
    _edit_csv(p, work / "upload_boxes.csv", lambda d: _map(d, "file", path_fn) + _swap(d, "species", old, new))
    _edit_csv(p, p.root / "dataset" / "sealife_images" / "images.csv", lambda d: _map(d, "original", path_fn))
    return p


class Applied:
    """A rename that was carried out, with what it takes to take it back (rollback)."""

    def __init__(self, plan_: Plan, log: Path):
        self.plan, self.log, self.moved, self.written = plan_, log, [], []

    def rollback(self):
        for path in self.written:
            shutil.copyfile(self.log / "before" / self.plan.rel(path), path)
        for now, was in reversed(self.moved):
            os.rename(now, was)
        self.moved, self.written = [], []
        (self.log / "ROLLED_BACK.txt").write_text(f"taken back {datetime.now():%Y-%m-%d %H:%M:%S}\n", encoding="utf-8")


def apply(plan_: Plan) -> Applied:
    """Carry a plan out. All or nothing: when a step fails, everything done so far is taken back."""
    if plan_.problems:
        raise RenameError("; ".join(plan_.problems))
    name = f"{datetime.now():%y%m%d_%H%M%S}_{plan_.a}__{plan_.b if plan_.kind == 'rename' else plan_.kind}"
    log, n = plan_.root / "output" / "species_rename" / name, 1
    while log.exists():  # the same label twice within a second
        log, n = log.with_name(f"{name}_{n + 1}"), n + 1
    done = Applied(plan_, log)
    if plan_.nothing():
        return done
    (log / "before").mkdir(parents=True)
    (log / "plan.json").write_text(json.dumps(
        dict(plan_.summary(), kind=plan_.kind, at=datetime.now().isoformat(timespec="seconds"),
             files=[[plan_.rel(s), n] for s, n in plan_.files],
             others=[[plan_.rel(s), n] for s, n in plan_.others], **plan_.extra), ensure_ascii=False, indent=1),
        encoding="utf-8")
    for path in plan_.texts:  # a file that is renamed before it is rewritten is kept under its new name
        keep = log / "before" / plan_.rel(path)
        keep.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(plan_.origin.get(path, path), keep)
    tmp = None
    try:
        for src, name in [*plan_.files, *plan_.others]:
            dst = src.with_name(name)
            os.rename(src, dst)
            done.moved.append((dst, src))
        for src, dst in plan_.dirs:
            os.rename(src, dst)
            done.moved.append((dst, src))
        for path, (data, _) in plan_.texts.items():
            tmp = path.with_name(path.name + ".renaming")
            tmp.write_bytes(data)
            done.written.append(path)
            os.replace(tmp, path)
    except OSError as e:
        if tmp is not None:
            tmp.unlink(missing_ok=True)
        done.rollback()
        raise RenameError(f"이름을 바꾸는 중 실패해 모두 되돌렸습니다: {e}") from e
    return done


def db_links(cur, root: Path = ROOT) -> int:
    """MySQL sealife_entry.species_csv_name (the page's AI 라벨) = the class a NO's label data is filed under.
    A row whose 학명 names a class (itself, or a spelling in species_alias.csv) is that class. A row whose 학명 names
    none keeps the class it had: its 학명 was edited on the page and the label data has not followed yet (label_sync.py
    renames it) - unless the class is gone, or another row's 학명 names it (then that row holds it and this one has no
    label data). Returns the rows whose label changed."""
    t = label_tables(root)
    lookup = lambda sci: (lambda c: c if c in t["classes"] else None)(t["alias"].get(sci, sci))  # noqa: E731
    cur.execute("SELECT no, scientific_name, species_csv_name FROM sealife_entry")
    rows = [(no, " ".join(sci.split()), now or None) for no, sci, now in cur.fetchall()]
    held = {lookup(sci) for _, sci, _ in rows} - {None}
    todo = []
    for no, sci, now in rows:
        want = lookup(sci) or (now if now in t["classes"] and now not in held else None)
        if want != now:
            todo.append((want, no))
    for label, no in todo:
        cur.execute("UPDATE sealife_entry SET species_csv_name = %s WHERE no = %s", (label, no))
    return len(todo)


def db_sync(cur, plan_: Plan | None = None, root: Path = ROOT) -> int:
    """MySQL after a rename: the rows that carried the old label carry the new one, the stored photo paths follow, and
    every other AI 라벨 is checked against the label data as it is now (db_links). Returns the rows whose label changed."""
    n = 0
    if plan_ is not None and plan_.old != plan_.new:
        n = cur.execute("UPDATE sealife_entry SET species_csv_name = %s WHERE species_csv_name = %s", (plan_.new, plan_.old))
    if plan_ is not None and plan_.a != plan_.b:
        cur.execute("SELECT no, kind, original FROM sealife_image_info WHERE original LIKE %s", (f"%{plan_.a}%",))
        for no, kind, original in cur.fetchall():
            now = rename_path(original, plan_.a, plan_.b)
            if now != original:
                cur.execute("UPDATE sealife_image_info SET original = %s WHERE no = %s AND kind = %s", (now, no, kind))
    return n + db_links(cur, root)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("old", help="the label as it is now (scientific name)")
    ap.add_argument("new", help="the name it gets")
    ap.add_argument("--apply", action="store_true", help="do it (default: only show what would change)")
    ap.add_argument("--root", type=Path, default=ROOT, help="project folder whose data is renamed (default: this one)")
    ap.add_argument("--review-port", type=int, default=REVIEW_PORT, help="port of review_frames.py on this PC, 0 = do not check")
    ap.add_argument("--no-db", action="store_true", help="leave MySQL alone")
    a = ap.parse_args()
    sys.stdout.reconfigure(errors="replace")
    p = plan(a.old, a.new, a.root.resolve(), a.review_port)
    s = p.summary()
    print(f"{p.old} -> {p.new}   (folder {p.a} -> {p.b})")
    print(f"  folders {len(p.dirs)} ({p.photos} photos in them)")
    for src, dst in s["dirs"]:
        print(f"    {src} -> {dst.rsplit('/', 1)[-1]}")
    print(f"  file names {len(p.files)}" + "".join(f"\n    {x} -> {y}" for x, y in s["file_examples"])
          + ("\n    ..." if len(p.files) > 3 else ""))
    print(f"  videos {len(p.videos)}" + "".join(f"\n    {v[0]}/{v[1]} -> {v[2]}" for v in p.videos[:6])
          + ("\n    ..." if len(p.videos) > 6 else "") + f"\n  cache and thumbnail files of those videos {len(p.others) - sum(1 for x, _ in p.others if x.suffix.lower() == '.mp4')}")
    print(f"  tables {len(p.texts)}" + "".join(f"\n    {f}: {n} cells" for f, n in s["texts"]))
    for n in p.notes:
        print("  note:", n)
    if p.problems:
        raise SystemExit("NOT POSSIBLE:\n  " + "\n  ".join(p.problems))
    if not a.apply:
        print("dry run (--apply to do it)")
        return
    done = apply(p)
    print(f"renamed. log: {done.log.relative_to(p.root).as_posix() if not p.nothing() else '(nothing to change)'}")
    if not a.no_db:
        try:
            from build_species_db import connect
            con = connect()
            with con.cursor() as cur:
                n = db_sync(cur, p, p.root)
            con.commit()
            con.close()
            print(f"MySQL: AI 라벨 of {n} rows updated")
        except Exception as e:  # noqa: BLE001 — MySQL off: the web page brings the labels up to date when it starts
            print(f"MySQL not updated ({e}); species_db_app.py refreshes the AI 라벨 column when it starts")
    if review_server(a.review_port) == "ok":
        print("review page: reload it in the browser to see the new names")


if __name__ == "__main__":
    main()
