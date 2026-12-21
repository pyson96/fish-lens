"""
Where the photos and videos live, for every script that reads or writes them.

Aquarium sites, one folder each, same layout:
    dataset/coex_aquarium      COEX (씨라이프 코엑스)
    dataset/busan_aquarium     부산 아쿠아리움 (session 261208)
        videos/<session>/*.mp4
        frames/<Species>/                                       training crops of the videos (+ photos uploaded on
                                                                the review page, <YYMMDD>_up_*)
        review/<Species>/, review/{_held,_rejected,_deleted}/<Species>/    crops out of training
Common folder (공통, 자체수집) dataset/inat_aquarium: one folder per species of photos that are in training as they lie:
iNaturalist downloads (<photo id>.jpg), screenshots (ss_*), web photos (<YYMMDD>_web_*), crops of internet videos
(YouTube session 261204: 261204_*) and photos uploaded on the review page (<YYMMDD>_up_*). Photos taken out of it sit in
dataset/_removed/<YYMMDD>/dataset/inat_aquarium/<Species>/ (that day's removed.csv says why). Its folders may carry the
iNaturalist spelling of a species; species_alias.csv maps them to the class. Internet videos are kept in
dataset/inat_aquarium/_videos/<session>/.

dataset/coex_aquarium/video_labels.csv is the label table of every session. Its `site` column (coex | busan | common;
empty = coex) says where a session's videos and crops are. The species tables (species.csv, species_alias.csv,
species_info.csv) and web_images.csv stay in dataset/coex_aquarium, and every session's outputs (manifest.csv, cache/,
...) stay in output/coex_aquarium/<session>/, whatever the site.

Training can be limited to some of these (train_crop_classifier.py --sites): the data sets TRAIN_SETS = the two aquarium
sites and `inat`, the common folder (named as on the review page). A photo's set is the folder it lies in (train_set).
"""

import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
COEX = ROOT / "dataset" / "coex_aquarium"
BUSAN = ROOT / "dataset" / "busan_aquarium"
COMMON = ROOT / "dataset" / "inat_aquarium"
COMMON_VIDEOS = COMMON / "_videos"
REMOVED = ROOT / "dataset" / "_removed"
SITES = {"coex": COEX, "busan": BUSAN}  # aquarium sites: videos/, frames/, review pools
SITE_NAMES = {"coex": "COEX", "busan": "부산", "common": "공통"}
LABELS = COEX / "video_labels.csv"
ALIASES = COEX / "species_alias.csv"
POOLS = ("", "_held", "_rejected", "_deleted")  # review/<pool>/<Species>/
EXTS = {".jpg", ".jpeg", ".png"}
TRAIN_SETS = ("coex", "busan", "inat")  # what a training run can select: the aquarium sites, the common folder (자체수집)
_SET_OF_FOLDER = {COEX.name: "coex", BUSAN.name: "busan", COMMON.name: "inat",
                  COMMON.name + "_crops": "inat"}  # dataset/inat_aquarium_crops: the crops of the iNat photos (crop_inat.py)


def train_sets(names=None) -> list[str]:
    """--sites of a training script -> the data sets it names, in TRAIN_SETS order. Nothing or `all` = every set;
    `common` is another name of inat; sets may also be joined with + or , (coex+inat)."""
    names = [n for s in (names or ["all"]) for n in re.split(r"[+,\s]+", s.strip().lower()) if n]
    names = ["inat" if n == "common" else n for n in names]
    bad = sorted(set(names) - set(TRAIN_SETS) - {"all"})
    if bad or not names:
        raise SystemExit(f"--sites: unknown data set {bad} (choose from {', '.join(TRAIN_SETS)}, all)")
    return [s for s in TRAIN_SETS if s in names or "all" in names]


def train_set(path) -> str:
    """Data set (TRAIN_SETS) of a training photo, by where it lies. path: under the project folder, e.g.
    dataset/busan_aquarium/frames/<Species>/x.jpg -> busan."""
    parts = str(path).replace("\\", "/").split("/")
    if len(parts) < 3 or parts[0] != "dataset" or parts[1] not in _SET_OF_FOLDER:
        raise SystemExit(f"{path}: not in a training data folder (dataset/{{{', '.join(_SET_OF_FOLDER)}}}/)")
    return _SET_OF_FOLDER[parts[1]]


def slug(s: str) -> str:
    """Species name -> folder name (frames/<folder>, inat_aquarium/<folder>)."""
    return re.sub(r"[^0-9A-Za-z]+", "_", s).strip("_")


def read_labels() -> pd.DataFrame:
    """video_labels.csv with `site` filled in (empty = coex)."""
    lab = pd.read_csv(LABELS, dtype=str, keep_default_na=False)
    if "site" not in lab.columns:
        lab["site"] = ""
    lab["site"] = lab["site"].replace("", "coex")
    bad = set(lab["site"]) - set(SITES) - {"common"}
    if bad:
        raise SystemExit(f"{LABELS.name}: unknown site {sorted(bad)} (coex, busan or common)")
    return lab


def session_site(session: str, labels: pd.DataFrame | None = None) -> str:
    lab = read_labels() if labels is None else labels
    sites = set(lab.loc[lab["session"] == session, "site"])
    if len(sites) != 1:
        raise SystemExit(f"session {session}: site {sorted(sites) or 'unknown'} in {LABELS.name}")
    return sites.pop()


def session_train_set(session: str, labels: pd.DataFrame | None = None) -> str:
    """Data set (TRAIN_SETS) of a session's crops: its aquarium site, or inat for internet video (common folder)."""
    site = session_site(session, labels)
    return "inat" if site == "common" else site


def video_dir(site: str, session: str) -> Path:
    return (COMMON_VIDEOS if site == "common" else SITES[site] / "videos") / session


def frames_dir(site: str) -> Path:
    return SITES[site] / "frames"


def review_dir(site: str) -> Path:
    return SITES[site] / "review"


def review_pools(site: str) -> list[Path]:
    return [review_dir(site) / p if p else review_dir(site) for p in POOLS]


def session_out(session: str) -> Path:
    return ROOT / "output" / "coex_aquarium" / session


def aquarium_site(session: str, labels: pd.DataFrame | None = None) -> str:
    """Site of a session whose crops are written by extract_frames.py / mine_frames.py (not the common folder)."""
    site = session_site(session, labels)
    if site not in SITES:
        raise SystemExit(f"session {session} is internet video: its crops were sorted by hand into the common folder "
                         f"{COMMON.relative_to(ROOT).as_posix()}, which extract_frames.py / mine_frames.py do not write")
    return site


def aliases() -> dict:
    """Common-folder folder spelled the iNaturalist way -> the species (class) it is trained as."""
    a = pd.read_csv(ALIASES, dtype=str, keep_default_na=False)
    return {slug(x): s for x, s in zip(a["alias"], a["species"])}


def common_class_dir(folder: str, alias: dict | None = None) -> str:
    """Common-folder folder -> class folder name (species.csv spelling)."""
    alias = aliases() if alias is None else alias
    return slug(alias.get(folder, folder))


def common_folder_for(cls: str, existing, alias: dict | None = None) -> str:
    """Common-folder folder for photos of class folder `cls`: the folder of that name, else one spelled the iNaturalist
    way that is trained as it (Osphronemus_gourami -> Osphronemus_goramy), else a new folder of that name."""
    alias = aliases() if alias is None else alias
    cands = sorted(f for f in existing if common_class_dir(f, alias) == cls)
    return cls if cls in cands or not cands else cands[0]


def common_folders() -> list[str]:
    return sorted(d.name for d in COMMON.iterdir() if d.is_dir() and not d.name.startswith("_"))


def species_table() -> pd.DataFrame:
    """Every species a photo can be filed under, by scientific name: rank, family and the names. Rank and family come
    from video_labels.csv, then species_info.csv, then the iNat classes (taxonomy.csv), then species.csv (no family
    there: ""). The names are species.csv's; a species it does not list keeps the names of its own table."""
    from sync_species_names import NAME_COLS, master_names
    master = master_names()
    tax = pd.read_csv(COMMON / "taxonomy.csv", dtype=str, keep_default_na=False)
    al = pd.read_csv(ALIASES, dtype=str, keep_default_na=False)
    tax["species"] = tax["species"].replace(dict(zip(al["alias"], al["species"])))
    rest = pd.DataFrame(dict(species=master.index, family=""))
    rest["rank"] = ["family" if re.search(r"idae sp\.$", s) else "genus" if re.search(r" spp?\.$", s) else "species"
                    for s in rest["species"]]
    t = pd.concat([read_labels(), pd.read_csv(COEX / "species_info.csv", dtype=str, keep_default_na=False),
                   tax.assign(rank="species"), rest], ignore_index=True)
    t = t[t["species"] != ""].drop_duplicates("species").set_index("species")[["rank", "family", *NAME_COLS]].fillna("")
    hit = t.index.intersection(master.index)
    t.loc[hit, NAME_COLS] = master.loc[hit, NAME_COLS]
    return t


def inat_photos(image_paths) -> dict:
    """image_path of an iNat photo as downloaded (its key in boxes.csv, metadata_all.csv and the detector index) ->
    where the photo is now, for the photos still in the common folder. A photo moved by hand to another species folder
    is found by its file name (the photo id)."""
    image_paths = list(dict.fromkeys(image_paths))
    known = set(image_paths)
    moved = {p.name: p.relative_to(ROOT).as_posix() for p in COMMON.glob("*/*.jpg")
             if p.stem.isdigit() and not p.parent.name.startswith("_")
             and p.relative_to(ROOT).as_posix() not in known}
    out = {}
    for p in image_paths:
        now = p if (ROOT / p).exists() else moved.pop(p.rsplit("/", 1)[-1], None)
        if now:
            out[p] = now
    return out
