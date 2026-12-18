"""
Fetch YouTube clips of given species into a video session, so extract_frames.py / mine_frames.py can cut training
crops from them exactly like the aquarium phone videos.

For every species: yt-dlp searches YouTube (scientific name, scientific + English name, Korean name, English name),
the results are scored by title (genus + epithet, common name, Korean name, aquarium / diving words; fishing / cooking
words count against; a title that does not name the species is out) and duration, and the best --per-species videos
are downloaded, video only, H.264 mp4 <= --max-height, and cut to --clip seconds from the middle of the video (whole
video when it is short) into
    dataset/inat_aquarium/_videos/<session>/<Species_slug>.mp4, <Species_slug> (2).mp4, ...   (common folder)
and labelled in dataset/coex_aquarium/video_labels.csv (site = common, note = youtube url | title | cut),
single_species left empty
so extract_frames.py removes other species by its main-cluster logic. Videos up to --full-max seconds are downloaded
whole (fast) and cut locally with ffmpeg -c copy; longer ones are fetched as a range (slow). Species are processed by
--workers threads. Re-runnable: a species is topped up to --per-species videos, videos already in the session are not
fetched again, labels are written after every species. output/coex_aquarium/<session>/youtube.csv lists every
candidate and the choice.
Session 261204's crops were sorted by hand into the common folder's species folders. extract_frames.py and
mine_frames.py write only the aquarium sites' layout (frames/ + review pools), so they refuse a common-folder session.

ffmpeg: venv/Scripts/ffmpeg.exe, copied from the imageio-ffmpeg package on first use (pip install imageio-ffmpeg).

Targets CSV columns: species, rank, group, family, common_name, korean_name (extra columns are ignored).

Usage:
    python youtube_videos.py --session 261204 --targets output/youtube_targets_261204.csv --dry-run
    python youtube_videos.py --session 261204 --targets output/youtube_targets_261204.csv
    python youtube_videos.py --session 261204 --species "Coreoleuciscus splendidus" --per-species 3
"""

import argparse
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path

import pandas as pd

import data_sites as S
from extract_frames import DATA, ROOT, species_dir

LABELS = DATA / "video_labels.csv"
LABEL_COLS = ["session", "file", "species", "rank", "group", "family", "common_name", "korean_name", "note", "single_species",
              "site"]
CONTEXT = re.compile(r"aquarium|aquascape|tank|reef|diving|dive|underwater|snorkel|수족관|아쿠아리움|수조|어항|다이빙|수중|관상어|열대어", re.I)
BAD = re.compile(r"fishing|catch|cooking|cook|recipe|eating|mukbang|fillet|grill|낚시|요리|레시피|먹방|손질|조림|매운탕|구이|회뜨기|"
                 r"unboxing|언박싱|tutorial|how to draw|drawing|그리기|asmr|lego|toy|장난감|game|게임", re.I)
MIN_DUR, MAX_DUR, GOOD_DUR = 8, 1800, (20, 900)


def ffmpeg_dir() -> str | None:
    """Folder holding ffmpeg.exe for yt-dlp: the venv's Scripts/, filled from imageio-ffmpeg's binary if needed."""
    target = Path(sys.executable).parent / ("ffmpeg.exe" if sys.platform == "win32" else "ffmpeg")
    if not target.exists():
        try:
            import imageio_ffmpeg
            shutil.copy2(imageio_ffmpeg.get_ffmpeg_exe(), target)
        except Exception:  # noqa: BLE001
            return shutil.which("ffmpeg") and str(Path(shutil.which("ffmpeg")).parent)
    # yt-dlp's partial-download check (FFmpegFD.available) only looks at PATH, not at ffmpeg_location
    os.environ["PATH"] = str(target.parent) + os.pathsep + os.environ.get("PATH", "")
    return str(target.parent)


def tokens(s: str) -> list[str]:
    return [t for t in re.split(r"[^0-9a-z가-힣]+", (s or "").lower()) if t]


def score(entry: dict, species: str, common: str, korean: str) -> tuple[float, str]:
    """Title / duration score. The title must name the species: epithet, common name or Korean name (genus alone
    only for 'Genus sp.' labels), or the video is out (-99)."""
    title = (entry.get("title") or "").lower()
    dur = entry.get("duration")
    if not dur or dur < MIN_DUR or dur > MAX_DUR:
        return -99, "duration"
    sci = [t for t in tokens(re.sub(r"\(.*?\)", "", species)) if t not in {"sp", "var"}]
    s, why = 0.0, []
    if sci and sci[0] in title:
        s += 2; why.append("genus")
    if len(sci) > 1 and sci[1] in title:
        s += 2; why.append("epithet")
    ct = [t for t in tokens(common) if len(t) > 2 and t not in {"fish", "the", "and", "common"}]
    if ct and all(t in title for t in ct):
        s += 2; why.append("common")
    elif ct and any(t in title for t in ct):
        s += 0.5
    flat = title.replace(" ", "")
    kt = [t.replace(" ", "") for t in re.split(r"/", korean or "") if t.strip()]
    if kt and any(t.lower() in flat for t in kt):
        s += 2; why.append("korean")
    named = {"epithet", "common", "korean"} & set(why) or (len(sci) == 1 and "genus" in why)
    if not named:
        return -99, "no-name"
    if CONTEXT.search(title):
        s += 1; why.append("context")
    if BAD.search(title):
        s -= 3; why.append("bad-word")
    if GOOD_DUR[0] <= dur <= GOOD_DUR[1]:
        s += 1
    return s, "+".join(why)


def search(ydl, query: str, n: int, log) -> list[dict]:
    try:
        info = ydl.extract_info(f"ytsearch{n}:{query}", download=False)
    except Exception as e:  # noqa: BLE001
        log(f"  search failed ({query}): {str(e)[:120]}")
        return []
    return [e for e in (info or {}).get("entries", []) if e and e.get("id")]


def candidates(ydl, species: str, common: str, korean: str, n: int, log) -> pd.DataFrame:
    sci = re.sub(r"\(.*?\)", "", species).strip()
    queries = [sci, f"{sci} {common}".strip()]
    if korean and "/" not in korean:
        queries += [f"{korean} {sci.split()[0]}", korean]
    if common:
        queries.append(common)
    seen, rows = set(), []
    for q in queries:
        for e in search(ydl, q, n, log):
            if e["id"] in seen:
                continue
            seen.add(e["id"])
            sc, why = score(e, species, common, korean)
            rows.append(dict(species=species, query=q, id=e["id"], url=f"https://youtu.be/{e['id']}", title=e.get("title"),
                             duration=e.get("duration"), channel=e.get("channel") or e.get("uploader"), score=sc, why=why))
    df = pd.DataFrame(rows, columns=["species", "query", "id", "url", "title", "duration", "channel", "score", "why"])
    return df.sort_values("score", ascending=False).reset_index(drop=True)


def cut(duration: float, clip: float) -> tuple[float, float]:
    if duration <= clip + 10:
        return 0.0, float(duration)
    start = max(0.0, duration / 2 - clip / 2)
    return round(start, 1), round(start + clip, 1)


def download(url: str, dest_stem: Path, start: float, end: float, duration: float, a, ffmpeg: str | None, log) -> Path | None:
    """-> <dest_stem>.mp4 holding [start, end) of the video, or None."""
    from yt_dlp import YoutubeDL
    from yt_dlp.utils import download_range_func
    whole = duration <= a.full_max or not ffmpeg       # native download of the whole video, then a local cut
    needs_cut = end - start < duration - 1
    fmt = (f"bv*[vcodec^=avc1][height<={a.max_height}][ext=mp4]/bv*[vcodec^=avc1][height<={a.max_height}]/"
           f"bv*[height<={a.max_height}]/bv*/b")
    tmp = dest_stem.with_name(dest_stem.name + (".full" if whole and needs_cut else ""))
    opts = dict(format=fmt, outtmpl=str(tmp) + ".%(ext)s", quiet=True, noprogress=True, no_warnings=True,
                retries=3, fragment_retries=3, noplaylist=True,
                postprocessors=[{"key": "FFmpegVideoRemuxer", "preferedformat": "mp4"}])
    if ffmpeg:
        opts["ffmpeg_location"] = ffmpeg
    if not whole and needs_cut:
        opts["download_ranges"] = download_range_func(None, [(start, end)])

    def clean():
        for p in dest_stem.parent.glob(dest_stem.name + ".*"):
            p.unlink(missing_ok=True)

    try:
        with YoutubeDL(opts) as ydl:
            ydl.download([url])
    except Exception as e:  # noqa: BLE001
        log(f"  download failed {url}: {str(e)[:160]}")
        clean()
        return None
    files = sorted(tmp.parent.glob(tmp.name + ".*"), key=lambda p: p.suffix != ".mp4")
    if not files:
        return None
    got = files[0]
    for p in files[1:]:
        p.unlink(missing_ok=True)
    out = dest_stem.with_suffix(".mp4")
    if whole and needs_cut:
        exe = str(Path(ffmpeg) / ("ffmpeg.exe" if sys.platform == "win32" else "ffmpeg"))
        r = subprocess.run([exe, "-y", "-loglevel", "error", "-ss", f"{start:.2f}", "-i", str(got), "-t", f"{end - start:.2f}",
                            "-c", "copy", "-an", "-avoid_negative_ts", "make_zero", str(out)], capture_output=True, text=True)
        got.unlink(missing_ok=True)
        if r.returncode != 0 or not out.exists():
            log(f"  ffmpeg cut failed {url}: {r.stderr.strip()[:160]}")
            clean()
            return None
    elif got != out:
        got.rename(out)
    return out


def readable(path: Path) -> tuple[bool, float]:
    import cv2
    cap = cv2.VideoCapture(str(path))
    ok, _ = cap.read()
    n, fps = cap.get(cv2.CAP_PROP_FRAME_COUNT), cap.get(cv2.CAP_PROP_FPS) or 30
    cap.release()
    return ok, n / fps


def next_stem(vdir: Path, species: str) -> str:
    base = species_dir(species)
    n = len(list(vdir.glob(f"{base}.mp4"))) + len(list(vdir.glob(f"{base} (*).mp4")))
    return base if n == 0 else f"{base} ({n + 1})"


class State:
    """Shared between the species workers: the label table, the used video ids, one lock."""

    def __init__(self, labels: pd.DataFrame, used: set):
        self.labels, self.used, self.lock = labels, used, threading.Lock()

    def add_labels(self, rows: list[dict]):
        with self.lock:
            # every column kept (sync_species_names.py adds the per-aquarium name columns)
            self.labels = pd.concat([self.labels, pd.DataFrame(rows)], ignore_index=True).fillna("")
            self.labels.to_csv(LABELS, index=False, encoding="utf-8")


def fetch_species(i: int, n_total: int, r: dict, got: int, a, vdir: Path, ffmpeg: str | None, st: State):
    """Search + download for one species. -> (candidates df, label rows, videos the species now has)"""
    from yt_dlp import YoutubeDL
    lines = []
    log = lines.append
    sp = r["species"].strip()
    log(f"[{i}/{n_total}] {sp} ({r.get('korean_name', '')}){f' - has {got}' if got else ''}")
    ydl = YoutubeDL(dict(quiet=True, no_warnings=True, extract_flat=True, noprogress=True))
    cands = candidates(ydl, sp, r.get("common_name", ""), r.get("korean_name", ""), a.search_n, log)
    cands["chosen"] = ""
    rows = []
    for j, c in cands[cands["score"] >= a.min_score].iterrows():
        if got >= a.per_species:
            break
        with st.lock:
            if c["id"] in st.used:
                cands.loc[j, "chosen"] = "used"
                continue
            st.used.add(c["id"])
        start, end = cut(float(c["duration"]), a.clip)
        log(f"  {c['score']:4.1f} {c['duration']:6.0f}s {c['url']}  {c['title'][:70]}  [{c['why']}] cut {start}-{end}")
        if a.dry_run:
            cands.loc[j, "chosen"] = "dry"
            got += 1
            continue
        path = download(c["url"], vdir / next_stem(vdir, sp), start, end, float(c["duration"]), a, ffmpeg, log)
        if path is None:
            continue
        ok, dur = readable(path)
        if not ok:
            log(f"  {path.name}: OpenCV cannot read it, removed")
            path.unlink(missing_ok=True)
            continue
        cands.loc[j, "chosen"] = path.name
        got += 1
        rows.append(dict(session=a.session, file=path.name, species=sp, rank=r.get("rank", "species"),
                         group=r.get("group", "fish"), family=r.get("family", ""), common_name=r.get("common_name", ""),
                         korean_name=r.get("korean_name", ""), single_species="", site="common",
                         note=f"youtube {c['url']} | {c['title']} | cut {start:.0f}-{end:.0f}s of {c['duration']:.0f}s"))
        log(f"  -> {path.name} ({dur:.0f}s)")
        time.sleep(0.5)
    if rows:
        st.add_labels(rows)  # label right away, so an interrupted run loses nothing
    if not got:
        log("  no usable video")
    elif got < a.per_species:
        log(f"  only {got} videos")
    with st.lock:
        print("\n".join(lines), flush=True)
    return cands, rows, got


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--session", default=date.today().strftime("%y%m%d"))
    ap.add_argument("--targets", type=Path, help="CSV: species, rank, group, family, common_name, korean_name")
    ap.add_argument("--species", nargs="*", help="species names instead of / in addition to --targets (names from species.csv)")
    ap.add_argument("--per-species", type=int, default=10, help="videos per species, counting those already in the session")
    ap.add_argument("--clip", type=float, default=90, help="seconds kept from the middle of each video")
    ap.add_argument("--full-max", type=float, default=480, help="videos up to this long are downloaded whole and cut locally")
    ap.add_argument("--max-height", type=int, default=1080)
    ap.add_argument("--search-n", type=int, default=15, help="results per query")
    ap.add_argument("--min-score", type=float, default=2.0)
    ap.add_argument("--workers", type=int, default=3, help="species fetched in parallel")
    ap.add_argument("--dry-run", action="store_true", help="search and choose only")
    a = ap.parse_args()
    sys.stdout.reconfigure(line_buffering=True)

    rows = []
    if a.targets:
        rows += pd.read_csv(a.targets, dtype=str, keep_default_na=False).to_dict("records")
    if a.species:
        master = pd.read_csv(DATA / "species.csv", sep="\t", dtype=str, keep_default_na=False)
        for s in a.species:
            m = master[master["학명"].str.strip() == s]
            rows.append(dict(species=s, rank="genus" if s.endswith(" sp.") else "species", group="fish", family="",
                             common_name=m["영어이름"].iloc[0] if len(m) else "", korean_name=m["한국이름"].iloc[0] if len(m) else ""))
    if not rows:
        raise SystemExit("nothing to do: give --targets or --species")

    vdir = S.video_dir("common", a.session)
    out = S.session_out(a.session)
    vdir.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    labels = pd.read_csv(LABELS, dtype=str, keep_default_na=False)
    for c in LABEL_COLS:
        if c not in labels.columns:
            labels[c] = ""
    mine = labels[labels["session"] == a.session]
    have = mine.groupby("species").size().to_dict()                       # videos already in the session per species
    used = set(re.findall(r"youtu\.be/([\w-]+)", " ".join(mine["note"])))  # videos already downloaded
    if not a.dry_run:
        for p in vdir.iterdir():                                          # leftovers of an interrupted run
            if p.is_file() and p.name not in set(mine["file"]):
                print(f"removing unlabelled file {p.name}")
                p.unlink()
    ffmpeg = ffmpeg_dir()
    if not a.dry_run and not ffmpeg:
        print("no ffmpeg (pip install imageio-ffmpeg): clips cannot be cut, whole videos are kept")
    st = State(labels, used)

    todo = []
    for i, r in enumerate(rows, 1):
        sp = r["species"].strip()
        if have.get(sp, 0) >= a.per_species:
            print(f"[{i}/{len(rows)}] {sp}: {have[sp]} videos already in session {a.session}, skipped")
        else:
            todo.append((i, r, have.get(sp, 0)))
    with ThreadPoolExecutor(max_workers=max(1, a.workers)) as ex:
        results = list(ex.map(lambda t: fetch_species(t[0], len(rows), t[1], t[2], a, vdir, ffmpeg, st), todo))

    all_cands = [c for c, _, _ in results]
    new_rows = [row for _, rs, _ in results for row in rs]
    failed = [t[1]["species"] for t, (_, _, got) in zip(todo, results) if not got]
    short = [f"{t[1]['species']} ({got})" for t, (_, _, got) in zip(todo, results) if 0 < got < a.per_species]
    if all_cands:
        cands_df = pd.concat(all_cands, ignore_index=True)
        prev = out / "youtube.csv"
        if prev.exists() and not a.dry_run:
            old = pd.read_csv(prev, dtype=str, keep_default_na=False)
            old = old[~old["species"].isin(cands_df["species"])]
            if len(old):
                cands_df = pd.concat([old, cands_df], ignore_index=True)
        cands_df.to_csv(prev if not a.dry_run else out / "youtube_dry_run.csv", index=False, encoding="utf-8-sig")
    if new_rows:
        print(f"\n{len(new_rows)} videos -> {vdir}, {len(new_rows)} rows appended to {LABELS.name}")
    if short:
        print(f"fewer than {a.per_species} videos for {len(short)} species: {short}")
    if failed:
        print(f"no video for {len(failed)} species: {failed}")


if __name__ == "__main__":
    main()
