"""
Fill the English / Korean names of the label files from the master species list, matched by scientific name.

Master list: dataset/coex_aquarium/species.csv (tab-separated; 한국이름, 영어이름, 학명, 보유처, ...)
Updated    : dataset/coex_aquarium/video_labels.csv and species_info.csv
             columns common_name, korean_name (= the COEX names) and the per-aquarium names
             korean_name_coex, common_name_coex, korean_name_busan, common_name_busan
             (species.csv 코엑스 국명 / 코엑스 영명 / 부산 국명 / 부산 영명; a species missing from one aquarium's
             list carries the other one's names there, so all four are always filled)
Species that are not in the master list keep their names (copied into the four per-aquarium columns) and are reported.
Run it after adding label rows for a new session; export_onnx.py takes the app's names from the same list.

Usage:
    python sync_species_names.py            # dry run
    python sync_species_names.py --apply
"""

import argparse
from pathlib import Path

import pandas as pd

DATA = Path(__file__).resolve().parent / "dataset" / "coex_aquarium"
MASTER = DATA / "species.csv"
TARGETS = ["video_labels.csv", "species_info.csv"]


PER_AQUARIUM = {"korean_name_coex": "코엑스 국명", "common_name_coex": "코엑스 영명",
                "korean_name_busan": "부산 국명", "common_name_busan": "부산 영명"}
NAME_COLS = ["common_name", "korean_name", *PER_AQUARIUM]


def master_names() -> pd.DataFrame:
    """scientific name -> common_name, korean_name, korean_name_coex, common_name_coex, korean_name_busan, common_name_busan"""
    m = pd.read_csv(MASTER, sep="\t", dtype=str, keep_default_na=False, encoding="utf-8-sig")
    m.columns = [c.split("\n")[0].strip() for c in m.columns]  # headers carry a second line in quotes
    m = m.rename(columns={"학명": "species", "영어이름": "common_name", "한국이름": "korean_name",
                          **{v: k for k, v in PER_AQUARIUM.items()}})
    for k, base in (("korean_name_coex", "korean_name"), ("common_name_coex", "common_name"),
                    ("korean_name_busan", "korean_name"), ("common_name_busan", "common_name")):
        if k not in m:
            m[k] = ""
        m[k] = m[k].where(m[k].str.strip() != "", m[base])
    m = m.apply(lambda c: c.str.strip())
    dup = m[m["species"].duplicated(keep=False)]["species"].unique()
    if len(dup):
        raise SystemExit(f"{MASTER.name}: scientific name listed twice: {list(dup)}")
    return m.set_index("species")[NAME_COLS]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--apply", action="store_true")
    a = ap.parse_args()
    names = master_names()
    for f in TARGETS:
        p = DATA / f
        crlf = b"\r\n" in p.read_bytes()[:4000]
        d = pd.read_csv(p, dtype=str, keep_default_na=False)
        hit = d["species"].isin(names.index)
        changed = 0
        for col in PER_AQUARIUM:  # new columns start from the row's own names (kept for species not in the master)
            if col not in d:
                d[col] = d["korean_name" if col.startswith("korean") else "common_name"]
                changed += len(d)
        for col in NAME_COLS:
            new = d.loc[hit, "species"].map(names[col])
            diff = hit & (d[col] != d["species"].map(names[col]).fillna(d[col]))
            for r in d[diff].drop_duplicates("species").itertuples():
                print(f"  {f}: {r.species}  {col}: {getattr(r, col)!r} -> {names.at[r.species, col]!r}")
            changed += int(diff.sum())
            d.loc[hit, col] = new
        missing = sorted(d.loc[~hit, "species"].unique())
        print(f"{f}: {changed} cells to change | not in {MASTER.name}: {missing}")
        if a.apply and changed:
            d.to_csv(p, index=False, encoding="utf-8", lineterminator="\r\n" if crlf else "\n")
    print("applied" if a.apply else "dry run (--apply to write)")


if __name__ == "__main__":
    main()
