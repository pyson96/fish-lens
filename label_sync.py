"""
Bring the label data in line with the species list in MySQL: the [라벨 동기화] button of the species DB page.

The list (sealife_* tables, edited on the page species_db_app.py) is the reference. A 학명, 국명 or 영명 edited there
is only saved in MySQL; this finds where the label data says something else and changes the label data.

What is compared, per AI label (sealife_entry.species_csv_name: the class a row's label data is filed under)
    학명          the label's name is not the row's 학명 -> the label is renamed everywhere (rename_species.py:
                  label tables, species folders, photo file names, the label's video files and what is keyed by
                  them, manifests)
    국명 / 영명   the names the label data holds are not the row's -> they are rewritten in
                  dataset/coex_aquarium/species.csv (한국이름, 영어이름, 코엑스 국명, 코엑스 영명, 부산 국명, 부산 영명)
                  and in video_labels.csv / species_info.csv (korean_name, common_name and the four *_coex / *_busan)
                  Only what the list fills in is compared. 한국이름 / 영어이름 follow the COEX names. Where the list
                  has no name for an aquarium, the label data's name for it follows the other aquarium's only when it
                  was a copy of it (so a Busan name kept by hand for a species the list holds at COEX only stays).
What is not: rows without a label (nothing is filed under them), 보유 지점, tanks, 수집여부 and the web-only columns
(the label data does not use them), species the label data has and the list does not.

Usage:
    python label_sync.py            # what differs now (changes nothing; the page applies it)
"""

import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

import pandas as pd

import rename_species as RS

ROOT = RS.ROOT
# name column of video_labels.csv / species_info.csv -> (species.csv column, what the page calls it)
NAMES = {
    "korean_name": ("한국이름", "한국이름"),
    "common_name": ("영어이름", "영어이름"),
    "korean_name_coex": ("코엑스 국명", "국명(코엑스)"),
    "common_name_coex": ("코엑스 영명", "영명(코엑스)"),
    "korean_name_busan": ("부산 국명", "국명(부산)"),
    "common_name_busan": ("부산 영명", "영명(부산)"),
}
GROUPS = (("korean_name", "korean_name_coex", "korean_name_busan"), ("common_name", "common_name_coex", "common_name_busan"))
TABLES = ("video_labels.csv", "species_info.csv")
ROWS_SQL = """SELECT e.no, e.scientific_name, e.species_csv_name, c.korean_name, c.english_name, b.korean_name, b.english_name
    FROM sealife_entry e
    LEFT JOIN sealife_entry_site c ON c.no = e.no AND c.site = 'coex'
    LEFT JOIN sealife_entry_site b ON b.no = e.no AND b.site = 'busan'
    WHERE e.species_csv_name IS NOT NULL AND e.species_csv_name <> '' ORDER BY e.no"""


class Stale(Exception):
    """What the user agreed to is no longer what differs."""


class LabelNames:
    """The names the label data holds for a label, read once."""

    def __init__(self, root: Path = ROOT):
        coex = Path(root) / "dataset" / "coex_aquarium"
        self.master = {}
        if (coex / "species.csv").is_file():
            head, rows = RS.master_rows(coex / "species.csv")
            for r in rows:
                d = {h: v.strip() for h, v in zip(head, r)}
                if d.get("학명"):
                    self.master.setdefault(d["학명"], d)
        self.tables = {f: pd.read_csv(coex / f, dtype=str, keep_default_na=False, encoding="utf-8-sig")
                       for f in TABLES if (coex / f).is_file()}

    def of(self, label: str) -> dict | None:
        """The six names as the code reads them (sync_species_names.master_names: an empty per-aquarium name is the
        general one); None when no table has a row for the label (an iNat-only class: there is nowhere to write)."""
        m = self.master.get(label)
        if m is not None:
            out = {k: m.get(col, "") for k, (col, _) in NAMES.items()}
        else:
            row = next((t[t["species"] == label].iloc[0] for t in self.tables.values() if (t["species"] == label).any()), None)
            if row is None:
                return None
            out = {k: str(row.get(k, "")).strip() for k in NAMES}
        for base, *sites in GROUPS:
            for k in sites:
                out[k] = out[k] or out[base]
        return out


def wanted(now: dict, kc: str, ec: str, kb: str, eb: str) -> dict:
    """The six names the label data should hold, given the list's 국명 / 영명 of COEX (kc, ec) and 부산 (kb, eb)."""
    out = dict(now)
    for (base, coex, busan), c, b in zip(GROUPS, (kc, ec), (kb, eb)):
        if not (c or b):
            continue  # the list gives no name of this kind
        if c:
            out[coex] = c
        elif now[coex] in ("", now[busan]):  # the label data repeated the Busan name there
            out[coex] = b
        if b:
            out[busan] = b
        elif now[busan] in ("", now[coex]):
            out[busan] = c
        out[base] = out[coex]
    return out


def _set_names(d: pd.DataFrame, label: str, want: dict) -> int:
    hit, n = d["species"] == label, 0
    for k, v in want.items():
        if k in d:
            n += int((hit & (d[k] != v)).sum())
            d.loc[hit, k] = v
    return n


def names_plan(root: Path, label: str, want: dict) -> RS.Plan:
    """The table edits that give `label` the names `want` (nothing is touched)."""
    p = RS.Plan(label, label, Path(root), kind="names", extra=dict(names=want))
    coex = p.root / "dataset" / "coex_aquarium"
    RS._edit_master_cells(p, coex / "species.csv", label, {NAMES[k][0]: v for k, v in want.items()})
    for f in TABLES:
        RS._edit_csv(p, coex / f, lambda d: _set_names(d, label, want))
    return p


def _clean(v) -> str:
    return " ".join((v or "").split())


def diff(cur, root: Path = ROOT, review_port: int = RS.REVIEW_PORT, plans: bool = True) -> list[dict]:
    """Where the label data differs from the list, one item per label. plans=False: only what differs (fast), without
    working out which folders, files and tables change."""
    root = Path(root)
    cur.execute(ROWS_SQL)
    groups = defaultdict(list)
    for no, sci, label, kc, ec, kb, eb in cur.fetchall():
        groups[label].append((no, _clean(sci), tuple(_clean(v) for v in (kc, ec, kb, eb))))
    held = LabelNames(root)
    out = []
    for label, rows in groups.items():
        item = dict(label=label, nos=[r[0] for r in rows], scientific_name=label, rename=None, names=[], tables=[],
                    problems=[], notes=[])
        targets = sorted({sci for _, sci, _ in rows})
        if targets != [label]:
            if len(targets) > 1:
                item["problems"].append("이 라벨을 쓰는 행들의 학명이 서로 다릅니다 ("
                                        + ", ".join(f"NO {no} {sci}" for no, sci, _ in rows)
                                        + "). 학명을 하나로 맞춘 뒤 동기화하세요")
            else:
                item["scientific_name"] = targets[0]
                if plans:
                    plan = RS.plan(label, targets[0], root, review_port)
                    item["rename"] = plan.summary()
                    item["problems"] += plan.problems
                    item["notes"] += plan.notes
                else:
                    item["rename"] = dict(old=label, new=targets[0])
        now = held.of(label)
        if now is not None:
            wants = {json.dumps(wanted(now, *names), ensure_ascii=False, sort_keys=True) for _, _, names in rows}
            if len(wants) > 1:
                item["notes"].append("이 라벨을 쓰는 행들(" + ", ".join(f"NO {no}" for no, *_ in rows)
                                     + ")의 국명·영명이 서로 달라 이름은 맞추지 않습니다")
            else:
                want = json.loads(wants.pop())
                changed = [k for k in NAMES if want[k] != now[k]]
                # 한국이름 / 영어이름 follow the COEX name: listed only when they change alone
                shown = [k for k in changed if not (k in ("korean_name", "common_name") and k + "_coex" in changed)]
                item["names"] = [dict(key=k, label=NAMES[k][1], old=now[k], new=want[k]) for k in shown]
                if changed and plans:
                    p = names_plan(root, label, want)
                    item["tables"] = [[p.rel(f), n] for f, (_, n) in p.texts.items()]
                    item["problems"] += p.problems
                    item["notes"] += p.notes
        if not (item["rename"] or item["names"] or item["problems"]):
            continue
        if not (item["rename"] or item["names"]):
            item["notes"] = []
        item["sig"] = hashlib.sha1(json.dumps(item, ensure_ascii=False, sort_keys=True).encode()).hexdigest()[:16]
        out.append(item)
    return sorted(out, key=lambda i: i["nos"][0])


def apply(cur, picks: list, applied: list, root: Path = ROOT, review_port: int = RS.REVIEW_PORT) -> list[dict]:
    """Carry out the items the user picked ([(label, sig)]). Every change of files goes into `applied` as it is made, so
    the caller can take all of them back (Applied.rollback, newest first) when the database does not take the rest.
    Raises Stale when an item is not what the user saw any more, RS.RenameError when one cannot be done.
    Returns what was done: per item label, nos, renamed (rename summary or None), names (as diff), tables."""
    root = Path(root)
    items = {i["label"]: i for i in diff(cur, root, review_port)}
    todo = []
    for label, sig in picks:
        item = items.get(label)
        if item is None or item["sig"] != sig:
            raise Stale(f"라벨 {label}: 확인한 뒤에 목록이나 라벨 데이터가 달라졌습니다")
        if item["problems"]:
            raise RS.RenameError(f"라벨 {label}: " + "; ".join(item["problems"]))
        todo.append(item)
    done = []
    for item in todo:
        label, result = item["label"], dict(label=item["label"], nos=item["nos"], renamed=None, names=item["names"], tables=[])
        if item["rename"]:
            # planned again here: an earlier item of this run has rewritten tables this one changes too
            plan = RS.plan(label, item["scientific_name"], root, review_port)
            applied.append(RS.apply(plan))
            RS.db_sync(cur, plan, root)
            result["renamed"], label = plan.summary(), plan.new
        if item["names"]:
            cur.execute(ROWS_SQL.replace("ORDER BY", "AND e.no = %s ORDER BY"), (item["nos"][0],))
            names = tuple(_clean(v) for v in cur.fetchone()[3:])
            now = LabelNames(root).of(label)
            p = names_plan(root, label, wanted(now, *names))
            applied.append(RS.apply(p))
            result["tables"] = [[p.rel(f), n] for f, (_, n) in p.texts.items()]
        done.append(result)
    RS.db_links(cur, root)
    return done


def main():
    from build_species_db import connect
    sys.stdout.reconfigure(errors="replace")
    con = connect()
    with con.cursor() as cur:
        items = diff(cur)
    con.rollback()
    con.close()
    for i in items:
        print(f"NO {', '.join(map(str, i['nos']))}  AI 라벨 {i['label']}")
        if i["rename"]:
            r = i["rename"]
            print(f"    학명 -> {r['new']}: folders {len(r['dirs'])} ({r['photos']} photos), file names {r['files']}, "
                  f"videos {len(r['videos'])}, tables {len(r['texts'])}")
        for n in i["names"]:
            print(f"    {n['label']}: {n['old']!r} -> {n['new']!r}")
        if i["tables"]:
            print("    " + ", ".join(f"{f.rsplit('/', 1)[-1]} {n} cells" for f, n in i["tables"]))
        for n in i["notes"]:
            print("    note:", n)
        for n in i["problems"]:
            print("    NOT POSSIBLE:", n)
    print(f"{len(items)} labels differ from the list (nothing changed; the page's [라벨 동기화] applies it)")


if __name__ == "__main__":
    main()
