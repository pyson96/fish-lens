"""
Load the SEA LIFE full species list (씨라이프 전체생물목록 xlsx) into MySQL.

Input : dataset/261210_씨라이프_전체생물목록.xlsx, sheet '전체 해양생물 목록' (one row per NO). The '코엑스' and '부산' sheets
        repeat its per-site columns; they are only checked against it.
Output: MySQL database of .env (MYSQL_HOST, MYSQL_PORT, MYSQL_DATABASE, MYSQL_USER, MYSQL_PASSWORD). Every run drops and
        rebuilds the sealife_* tables, so run it again when a new list comes in (--xlsx).

Tables
    sealife_entry        one row per NO: scientific_name (학명), holding (보유 지점: 공통 | 코엑스 | 부산),
                         species_csv_name (the page's AI 라벨) = the AI label, the class its photos are trained as:
                         the name the label data files it under (species.csv, video_labels.csv, species_info.csv,
                         the iNat classes), same spelling or through species_alias.csv; NULL = no such class
                         (rename_species.label_lookup). After a 학명 edit on the page it keeps naming the class the
                         row had until the page's [라벨 동기화] renames that class (rename_species.db_links),
                         owned_image (보유 이미지) = the clearest photo of it taken at COEX / 부산, internet_image
                         (인터넷 대표 이미지) = a photo of the species from the internet or the common folder
                         (자체수집). Both hold the image file itself (JPEG / PNG bytes); NULL = no suitable photo.
                         image_rendered (이미지 렌더링 여부) = 1 when the row is marked 렌더링 완료 on the web page
                         distribution (분포), size_cm (크기(cm)), conservation_status (보존 등급), description (해설):
                         not in the xlsx, typed on the web page (WEB_COLS); NULL = empty
    sealife_image_info   one row per NO and kind (owned | internet): size and type of the stored image, where it came
                         from (source, licence, author, link, original file) and, for an empty one, why (note)
    sealife_entry_site   one row per NO and site (coex | busan) whose columns are filled: korean_name (국명),
                         english_name (영명), tanks (전시중인 수조, as written; '-' kept), status (수집여부)
    sealife_tank         every tank the list names: site, label (as written: '(1) 별빛바다', 'B2_05_상어탐험대', 'SN 1'),
                         number ((1) for COEX, 05 of B2_05_... for 부산), floor (B2 / B3, 부산), name
    sealife_entry_tank   NO x site x tank
    sealife_issue        where the list disagrees with itself or with species.csv (kind, detail)
    sealife_meta         source file, its sha256, build time
    sealife_edit_log     every change made on the web page (species_db_app.py): when, who, NO, field, old and new value
Views
    sealife_list           one wide row per NO, like the first sheet, + species_csv_name and the web-only columns
    sealife_tank_species   species per tank

Names stay as the list writes them. sealife_issue shows where species.csv differed at build time; the page's
[라벨 동기화] (label_sync.py) changes the label data to what the list says.

Images come from dataset/sealife_images/images.csv (no, scientific_name, kind, file, source, license, attribution, link,
original, note; `file` relative to that folder, empty = no suitable photo). A row is loaded when its NO still carries
that 학명. When the folder is not there, the images already in the database are kept (carried over the rebuild).

The web page (species_db_app.py) edits these tables. A rebuild puts the xlsx values back, so once sealife_edit_log has
rows this script stops unless --force is given; with --force the edited texts of the xlsx columns are lost. What the
xlsx does not hold is kept for every NO that still carries the same 학명: image_rendered and the web-only columns
(분포, 크기, 보존 등급, 해설). Rows added on the page are not in the xlsx and are gone after a rebuild. The log itself
is kept too, and the rebuild is written to it.

Usage:
    python build_species_db.py
    python build_species_db.py --xlsx dataset/<new list>.xlsx
    python build_species_db.py --force      # rebuild although the web page has edited the data
"""

import argparse
import hashlib
import io
import os
import re
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

import pandas as pd
import pymysql
from dotenv import load_dotenv
from PIL import Image

from data_sites import ALIASES
from rename_species import label_lookup
from sync_species_names import MASTER, master_names

ROOT = Path(__file__).resolve().parent
DEFAULT_XLSX = ROOT / "dataset" / "261210_씨라이프_전체생물목록.xlsx"
MAIN_SHEET = "전체 해양생물 목록"
SITES = {"coex": "코엑스", "busan": "부산"}  # site -> how the list names it (columns '국명(코엑스)', sheet '코엑스')
FIELDS = {"korean_name": "국명({})", "english_name": "영명({})", "tanks": "전시중인 수조({})", "status": "수집여부({})"}
HOLDING = {"공통": {"coex", "busan"}, "코엑스": {"coex"}, "부산": {"busan"}}
IMAGES = ROOT / "dataset" / "sealife_images"  # images.csv + the picked files
KINDS = {"owned": "owned_image", "internet": "internet_image"}  # images.csv kind -> sealife_entry column
INFO_COLS = ["mime", "width", "height", "bytes", "source", "license", "attribution", "link", "original", "note"]
MASTER_NAME = {("coex", "korean_name"): "korean_name_coex", ("coex", "english_name"): "common_name_coex",
               ("busan", "korean_name"): "korean_name_busan", ("busan", "english_name"): "common_name_busan"}

# sealife_entry columns the xlsx does not have: filled on the web page only (species_db_app.py), kept over a rebuild.
# name -> (MySQL type, label on the page, longest text the page accepts)
WEB_COLS = {
    "distribution": ("VARCHAR(500)", "분포", 500),
    "size_cm": ("VARCHAR(100)", "크기(cm)", 100),
    "conservation_status": ("VARCHAR(100)", "보존 등급", 100),
    "description": ("TEXT", "해설", 5000),
}
WEB_COLS_DDL = {c: f"{c} {t} NULL COMMENT '{label}: typed on the web page'" for c, (t, label, _) in WEB_COLS.items()}

LIST_VIEW = """CREATE OR REPLACE VIEW sealife_list AS
        SELECT e.no, e.scientific_name, e.holding, e.species_csv_name,
               e.owned_image IS NOT NULL AS has_owned_image, e.internet_image IS NOT NULL AS has_internet_image,
               e.image_rendered,
               c.korean_name AS korean_name_coex, c.english_name AS english_name_coex,
               c.tanks AS tanks_coex, c.status AS status_coex,
               b.korean_name AS korean_name_busan, b.english_name AS english_name_busan,
               b.tanks AS tanks_busan, b.status AS status_busan,
               """ + ", ".join(f"e.{c}" for c in WEB_COLS) + """
        FROM sealife_entry e
        LEFT JOIN sealife_entry_site c ON c.no = e.no AND c.site = 'coex'
        LEFT JOIN sealife_entry_site b ON b.no = e.no AND b.site = 'busan'"""

TABLES = ["sealife_image_info", "sealife_entry_tank", "sealife_tank", "sealife_entry_site", "sealife_issue", "sealife_entry", "sealife_meta"]
VIEWS = ["sealife_list", "sealife_tank_species"]
DDL = [
    """CREATE TABLE sealife_meta (
        k VARCHAR(50) PRIMARY KEY,
        v VARCHAR(500) NOT NULL
    ) COMMENT='source of the sealife_* tables'""",
    """CREATE TABLE sealife_entry (
        no SMALLINT UNSIGNED PRIMARY KEY COMMENT 'NO',
        scientific_name VARCHAR(100) NOT NULL COMMENT '학명, as in the list',
        holding VARCHAR(20) NOT NULL COMMENT '보유 지점: 공통 | 코엑스 | 부산',
        species_csv_name VARCHAR(100) NULL COMMENT 'AI 라벨: class in the label data (via species_alias.csv); NULL = none',
        owned_image MEDIUMBLOB NULL COMMENT '보유 이미지: clearest photo taken at COEX / 부산 (image file bytes)',
        internet_image MEDIUMBLOB NULL COMMENT '인터넷 대표 이미지: internet or 자체수집 photo (image file bytes)',
        image_rendered TINYINT(1) NOT NULL DEFAULT 0 COMMENT '이미지 렌더링 여부: 1 = 렌더링 완료',
        """ + "".join(f"{d},\n        " for d in WEB_COLS_DDL.values()) + """INDEX (scientific_name),
        INDEX (species_csv_name)
    ) COMMENT='씨라이프 전체생물목록: one row per NO'""",
    """CREATE TABLE sealife_entry_site (
        no SMALLINT UNSIGNED NOT NULL,
        site ENUM('coex','busan') NOT NULL,
        korean_name VARCHAR(100) NULL COMMENT '국명',
        english_name VARCHAR(150) NULL COMMENT '영명',
        tanks VARCHAR(255) NULL COMMENT '전시중인 수조, as written',
        status VARCHAR(60) NULL COMMENT '수집여부',
        PRIMARY KEY (no, site),
        INDEX (site, status),
        FOREIGN KEY (no) REFERENCES sealife_entry (no)
    ) COMMENT='per-site columns of an entry'""",
    """CREATE TABLE sealife_tank (
        tank_id SMALLINT UNSIGNED AUTO_INCREMENT PRIMARY KEY,
        site ENUM('coex','busan') NOT NULL,
        label VARCHAR(100) NOT NULL COMMENT 'as written in the list',
        floor VARCHAR(5) NULL COMMENT 'B2 / B3 (부산)',
        number SMALLINT UNSIGNED NULL COMMENT '(n) for COEX, 05 of B2_05_... for 부산',
        name VARCHAR(100) NOT NULL,
        UNIQUE (site, label)
    ) COMMENT='tanks named in the list'""",
    """CREATE TABLE sealife_entry_tank (
        no SMALLINT UNSIGNED NOT NULL,
        site ENUM('coex','busan') NOT NULL,
        tank_id SMALLINT UNSIGNED NOT NULL,
        PRIMARY KEY (no, site, tank_id),
        INDEX (tank_id),
        FOREIGN KEY (no, site) REFERENCES sealife_entry_site (no, site),
        FOREIGN KEY (tank_id) REFERENCES sealife_tank (tank_id)
    ) COMMENT='which tank an entry is shown in'""",
    """CREATE TABLE sealife_issue (
        id SMALLINT UNSIGNED AUTO_INCREMENT PRIMARY KEY,
        no SMALLINT UNSIGNED NULL,
        site ENUM('coex','busan') NULL,
        kind VARCHAR(40) NOT NULL,
        detail VARCHAR(500) NOT NULL,
        INDEX (kind),
        INDEX (no)
    ) COMMENT='where the list disagrees with itself or with species.csv'""",
    """CREATE TABLE sealife_image_info (
        no SMALLINT UNSIGNED NOT NULL,
        kind ENUM('owned','internet') NOT NULL COMMENT 'owned = owned_image, internet = internet_image',
        mime VARCHAR(20) NULL COMMENT 'image/jpeg | image/png; NULL = no image stored',
        width SMALLINT UNSIGNED NULL,
        height SMALLINT UNSIGNED NULL,
        bytes INT UNSIGNED NULL,
        source VARCHAR(40) NULL COMMENT 'COEX | 부산 | iNaturalist | YouTube | 자체수집',
        license VARCHAR(40) NULL,
        attribution VARCHAR(300) NULL,
        link VARCHAR(300) NULL,
        original VARCHAR(300) NULL COMMENT 'file it was copied from, when it was picked',
        note VARCHAR(300) NULL,
        PRIMARY KEY (no, kind),
        FOREIGN KEY (no) REFERENCES sealife_entry (no)
    ) COMMENT='where the images of sealife_entry came from; why one is empty'""",
    LIST_VIEW,
    """CREATE VIEW sealife_tank_species AS
        SELECT t.site, t.tank_id, t.label AS tank, t.floor, t.number, t.name AS tank_name,
               e.no, e.scientific_name, e.species_csv_name, s.korean_name, s.english_name, s.status
        FROM sealife_entry_tank et
        JOIN sealife_tank t ON t.tank_id = et.tank_id
        JOIN sealife_entry e ON e.no = et.no
        JOIN sealife_entry_site s ON s.no = et.no AND s.site = et.site""",
]

EDIT_LOG_DDL = """CREATE TABLE IF NOT EXISTS sealife_edit_log (
        id INT UNSIGNED AUTO_INCREMENT PRIMARY KEY,
        edited_at DATETIME NOT NULL,
        editor VARCHAR(50) NOT NULL COMMENT '수정자',
        no SMALLINT UNSIGNED NULL,
        field VARCHAR(40) NOT NULL,
        old_value TEXT NULL,
        new_value TEXT NULL,
        INDEX (no),
        INDEX (edited_at)
    ) COMMENT='changes made on the web page (kept across rebuilds)'"""


def add_web_columns(cur) -> list[str]:
    """Bring a database built before WEB_COLS (or before image_rendered) up to date without a rebuild: add the missing
    sealife_entry columns and put them in the sealife_list view. Returns the columns it added."""
    cur.execute("SHOW COLUMNS FROM sealife_entry")
    have = {r[0] for r in cur.fetchall()}
    todo = {"image_rendered": "image_rendered TINYINT(1) NOT NULL DEFAULT 0 COMMENT '이미지 렌더링 여부: 1 = 렌더링 완료'",
            **WEB_COLS_DDL}
    added = [c for c in todo if c not in have]
    for c in added:
        cur.execute(f"ALTER TABLE sealife_entry ADD {todo[c]}")
    if added:
        cur.execute(LIST_VIEW)
    return added


def species_csv_lookup():
    """학명 -> the species.csv 학명 it is (same spelling, or through species_alias.csv), None when not there."""
    master = master_names()
    alias = dict(pd.read_csv(ALIASES, dtype=str, keep_default_na=False)[["alias", "species"]].values)
    return lambda sci: sci if sci in master.index else alias.get(sci) if alias.get(sci) in master.index else None


def read_sheets(path: Path) -> dict[str, pd.DataFrame]:
    """Every sheet as strings, stripped, '' for empty cells, indexed by NO."""
    out = {}
    for name, d in pd.read_excel(path, sheet_name=None, dtype=str).items():
        d = d.fillna("").apply(lambda c: c.str.strip())
        d.columns = [str(c).strip() for c in d.columns]
        d["NO"] = d["NO"].astype(int)
        if d["NO"].duplicated().any():
            raise SystemExit(f"{path.name} [{name}]: NO listed twice: {d.loc[d['NO'].duplicated(), 'NO'].tolist()}")
        out[name] = d.set_index("NO", drop=False)
    if MAIN_SHEET not in out:
        raise SystemExit(f"{path.name}: no sheet '{MAIN_SHEET}' (sheets: {list(out)})")
    return out


def parse_tanks(site: str, text: str) -> list[dict]:
    """'(9) 바다왕국 (10) 물범해변' (COEX) / 'B2_05_상어탐험대, SN 1' (부산) -> one dict per tank. '-' / '' -> []."""
    if text in ("", "-"):
        return []
    if site == "coex":
        return [dict(label=f"({n}) {name.strip()}", floor=None, number=int(n), name=name.strip())
                for n, name in re.findall(r"\((\d+)\)\s*([^(]+)", text)]
    tanks = []
    for label in (t.strip() for t in text.split(",")):
        m = re.fullmatch(r"(B\d+)_(\d+)_(.+)", label)
        tanks.append(dict(label=label, floor=m[1], number=int(m[2]), name=m[3].strip()) if m else
                     dict(label=label, floor=None, number=None, name=label))
    return [t for t in tanks if t["label"]]


def build_rows(sheets: dict[str, pd.DataFrame]):
    """-> entries, entry_sites, tanks {(site, label): tank}, entry_tanks [(no, site, label)], issues"""
    main = sheets[MAIN_SHEET]
    master = master_names()
    csv_name_of, label_of = species_csv_lookup(), label_lookup()
    entries, entry_sites, tanks, entry_tanks, issues = [], [], {}, [], []

    def issue(no, site, kind, detail):
        issues.append((no, site, kind, detail))

    dup = main[main["학명"].duplicated(keep=False)]
    for no, r in main.iterrows():
        no, sci, holding = int(no), r["학명"], r["보유 지점"]
        csv_name = csv_name_of(sci)
        entries.append((no, sci, holding, label_of(sci)))  # the AI label: also a class species.csv does not list
        if csv_name is None:
            issue(no, None, "not_in_species_csv", f"{sci} is not in {MASTER.name}")
        elif csv_name != sci:
            issue(no, None, "scientific_name_alias", f"{sci} = {csv_name} in {MASTER.name} ({ALIASES.name})")
        for other in dup.index[(dup["학명"] == sci) & (dup.index != no)]:
            o = main.loc[other]
            name = next((o[FIELDS["korean_name"].format(ko)] for ko in SITES.values()
                         if o[FIELDS["korean_name"].format(ko)]), "")
            issue(no, None, "duplicate_scientific_name", f"{sci} is also NO {other} ({name})")
        held = HOLDING.get(holding)
        if held is None:
            issue(no, None, "unknown_holding", f"보유 지점 {holding!r} (expected one of {list(HOLDING)})")
        for site, ko in SITES.items():
            vals = {f: r[col.format(ko)] for f, col in FIELDS.items()}
            filled = any(vals.values())
            if held is not None and filled != (site in held):
                issue(no, site, "holding_mismatch",
                      f"보유 지점 {holding} but the {ko} columns are {'filled' if filled else 'empty'}")
            if not filled:
                continue
            entry_sites.append((no, site, *(vals[f] or None for f in FIELDS)))
            parsed = parse_tanks(site, vals["tanks"])
            if vals["tanks"] not in ("", "-") and not parsed:
                issue(no, site, "tank_unparsed", f"전시중인 수조({ko}) {vals['tanks']!r}")
            for t in parsed:
                tanks.setdefault((site, t["label"]), t)
                if (no, site, t["label"]) not in entry_tanks:
                    entry_tanks.append((no, site, t["label"]))
            if csv_name is not None:
                for f in ("korean_name", "english_name"):
                    want = master.at[csv_name, MASTER_NAME[site, f]]
                    if vals[f] and vals[f] != want:
                        issue(no, site, "name_differs_species_csv",
                              f"{FIELDS[f].format(ko)} {vals[f]!r}, {MASTER.name} {want!r}")

    for ko in SITES.values():  # the per-site sheets should repeat the first sheet's columns
        sheet = sheets.get(ko)
        if sheet is None:
            issue(None, None, "sheet_missing", f"no sheet '{ko}'")
            continue
        cols = [c for c in sheet.columns if c in main.columns and c != "NO"]
        for no in sorted(set(main.index) ^ set(sheet.index)):
            issue(int(no), None, "sheet_mismatch",
                  f"NO {no} is {'only in' if no in sheet.index else 'missing from'} sheet '{ko}'")
        both = main.index.intersection(sheet.index)
        for c in cols:
            for no in both[(main.loc[both, c] != sheet.loc[both, c]).values]:
                issue(int(no), None, "sheet_mismatch",
                      f"{c}: '{MAIN_SHEET}' {main.at[no, c]!r}, '{ko}' {sheet.at[no, c]!r}")
    return entries, entry_sites, tanks, entry_tanks, issues


def read_images(entries, issues):
    """images.csv -> [(no, kind, image bytes or None, info dict)] for the rows whose NO still carries that 학명."""
    sci = {no: s for no, s, *_ in entries}
    t = pd.read_csv(IMAGES / "images.csv", dtype=str, keep_default_na=False, encoding="utf-8-sig")
    out = []
    for r in t.to_dict("records"):
        no, kind = int(r["no"]), r["kind"]
        if sci.get(no) != r["scientific_name"] or kind not in KINDS:
            issues.append((no if no in sci else None, None, "image_not_loaded",
                           f"images.csv: NO {no} {r['scientific_name']!r} {kind!r} does not match the list"))
            continue
        info = {c: r.get(c) or None for c in INFO_COLS}
        data = None
        if r["file"]:
            f = IMAGES / r["file"]
            if not f.is_file():
                issues.append((no, None, "image_not_loaded", f"images.csv: {r['file']} is missing"))
                continue
            data = f.read_bytes()
            with Image.open(io.BytesIO(data)) as im:
                info.update(mime=Image.MIME[im.format], width=im.width, height=im.height, bytes=len(data))
        out.append((no, kind, data, info))
    return out


def kept_images(con, entries):
    """The images the database holds now, for the NOs that still carry the same 학명 (used when IMAGES is gone)."""
    sci = {no: s for no, s, *_ in entries}
    with con.cursor() as cur:
        cur.execute("SHOW TABLES LIKE 'sealife_image_info'")
        if not cur.fetchone():
            return []
        cur.execute("SELECT i.no, i.kind, e.scientific_name, " + ", ".join("i." + c for c in INFO_COLS)
                    + " FROM sealife_image_info i JOIN sealife_entry e ON e.no = i.no")
        infos = cur.fetchall()
        out = []
        for no, kind, name, *vals in infos:
            if sci.get(no) != name:
                continue
            cur.execute(f"SELECT {KINDS[kind]} FROM sealife_entry WHERE no = %s", (no,))
            out.append((no, kind, cur.fetchone()[0], dict(zip(INFO_COLS, vals))))
    return out


def _has_table(cur, name):
    return bool(cur.execute("SHOW TABLES LIKE %s", (name,)))


def connect():
    load_dotenv(ROOT / ".env")
    missing = [k for k in ("MYSQL_DATABASE", "MYSQL_USER", "MYSQL_PASSWORD") if not os.getenv(k)]
    if missing:
        raise SystemExit(f".env is missing {missing}")
    return pymysql.connect(host=os.getenv("MYSQL_HOST", "127.0.0.1"), port=int(os.getenv("MYSQL_PORT", "3306")),
                           user=os.getenv("MYSQL_USER"), password=os.getenv("MYSQL_PASSWORD"),
                           database=os.getenv("MYSQL_DATABASE"), charset="utf8mb4", autocommit=False)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--xlsx", type=Path, default=DEFAULT_XLSX)
    ap.add_argument("--force", action="store_true", help="rebuild although the web page has edited the data")
    a = ap.parse_args()
    sys.stdout.reconfigure(errors="replace")

    sheets = read_sheets(a.xlsx)
    entries, entry_sites, tanks, entry_tanks, issues = build_rows(sheets)
    try:
        src = a.xlsx.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        src = str(a.xlsx.resolve())
    meta = [("source", src), ("sheet", MAIN_SHEET), ("sha256", hashlib.sha256(a.xlsx.read_bytes()).hexdigest()),
            ("species_csv", MASTER.relative_to(ROOT).as_posix()), ("built_at", datetime.now().isoformat(timespec="seconds"))]

    con = connect()
    try:
        with con.cursor() as cur:
            cur.execute(EDIT_LOG_DDL)
            cur.execute("SELECT COUNT(*) FROM sealife_edit_log WHERE field <> 'rebuild'")
            edits = cur.fetchone()[0]
            if edits and not a.force:
                raise SystemExit(f"The web page has edited the data ({edits} rows in sealife_edit_log); a rebuild puts "
                                 "the xlsx values back. Run with --force to rebuild anyway.")
            keep_cols, kept = ["image_rendered", *WEB_COLS], []  # what the xlsx does not hold, by NO with the same 학명
            if _has_table(cur, "sealife_entry"):
                add_web_columns(cur)
                cur.execute(f"SELECT no, scientific_name, {', '.join(keep_cols)} FROM sealife_entry "
                            f"WHERE image_rendered = 1 OR COALESCE({', '.join(WEB_COLS)}) IS NOT NULL")
                now = {no: s for no, s, *_ in entries}
                kept = [(*vals, no) for no, name, *vals in cur.fetchall() if now.get(no) == name]
        from_folder = (IMAGES / "images.csv").is_file()
        images = read_images(entries, issues) if from_folder else kept_images(con, entries)
        meta.append(("images", f"{IMAGES.relative_to(ROOT).as_posix()}/images.csv" if from_folder
                     else "kept from the previous build (no images.csv)"))
        with con.cursor() as cur:
            for v in VIEWS:
                cur.execute(f"DROP VIEW IF EXISTS {v}")
            for t in TABLES:
                cur.execute(f"DROP TABLE IF EXISTS {t}")
            for stmt in DDL:
                cur.execute(stmt)
            cur.executemany("INSERT INTO sealife_meta (k, v) VALUES (%s, %s)", meta)
            cur.executemany("INSERT INTO sealife_entry (no, scientific_name, holding, species_csv_name) "
                            "VALUES (%s, %s, %s, %s)", entries)
            cur.executemany("INSERT INTO sealife_entry_site VALUES (%s, %s, %s, %s, %s, %s)", entry_sites)
            ids = {}
            for (site, label), t in tanks.items():
                cur.execute("INSERT INTO sealife_tank (site, label, floor, number, name) VALUES (%s, %s, %s, %s, %s)",
                            (site, label, t["floor"], t["number"], t["name"]))
                ids[site, label] = cur.lastrowid
            cur.executemany("INSERT INTO sealife_entry_tank VALUES (%s, %s, %s)",
                            [(no, site, ids[site, label]) for no, site, label in entry_tanks])
            for no, kind, data, info in images:
                if data is not None:
                    cur.execute(f"UPDATE sealife_entry SET {KINDS[kind]} = %s WHERE no = %s", (data, no))
                cur.execute("INSERT INTO sealife_image_info (no, kind, " + ", ".join(INFO_COLS) + ") VALUES (%s, %s"
                            + ", %s" * len(INFO_COLS) + ")", (no, kind, *(info[c] for c in INFO_COLS)))
            if kept:
                cur.executemany(f"UPDATE sealife_entry SET {', '.join(c + ' = %s' for c in keep_cols)} WHERE no = %s", kept)
            if edits:
                cur.execute("INSERT INTO sealife_edit_log (edited_at, editor, no, field, old_value, new_value) "
                            "VALUES (NOW(), 'build_species_db.py', NULL, 'rebuild', %s, %s)",
                            (f"{edits} web edits before the rebuild", f"rebuilt from {src}"))
            cur.executemany("INSERT INTO sealife_issue (no, site, kind, detail) VALUES (%s, %s, %s, %s)", issues)
        con.commit()
    finally:
        con.close()

    print(f"{a.xlsx.name} -> MySQL {os.getenv('MYSQL_DATABASE')} (sealife_*)")
    print(f"  entries {len(entries)} | per site " + ", ".join(f"{s} {n}" for s, n in Counter(r[1] for r in entry_sites).items())
          + f" | tanks {len(tanks)} | entry-tank links {len(entry_tanks)}")
    print("  images " + ", ".join(f"{k} {sum(1 for _, kk, d, _ in images if kk == k and d is not None)}" for k in KINDS)
          + f" ({meta[-1][1]})")
    print(f"  issues {len(issues)}: " + ", ".join(f"{k} {n}" for k, n in Counter(i[2] for i in issues).most_common()))
    for no, site, kind, detail in issues:
        print(f"    NO {no if no is not None else '-':>3} {site or '':5} {kind}: {detail}")


if __name__ == "__main__":
    main()
