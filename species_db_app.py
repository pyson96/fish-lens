"""
씨라이프 전체생물목록 DB 웹페이지 (FastAPI + MySQL, build_species_db.py가 만든 sealife_* 표).

기능
    - 목록 전체 컬럼 보기(검색·컬럼별 필터·정렬), 컬럼 숨기기
    - 행별 이미지(보유 이미지 / 인터넷 대표 이미지) 보기·다운로드
    - 엑셀 다운로드: 화면에 보이는 컬럼만, 머리글에 자동 필터
    - 내용 수정(글자 칸, 보유 지점, 이미지 렌더링 여부 체크) -> 수정한 칸에 표시, [저장]을 눌러야 DB 반영
      저장할 때 수정자 이름을 받고 수정이력에 남김 (이름은 브라우저마다 기억, 머리글에서 변경)
    - 분포 / 크기(cm) / 보존 등급 / 해설: xlsx에 없는 컬럼, 이 페이지에서만 입력 (해설은 줄여서 보이고 누르면 전체)
    - 머리글에 최근 수정 일시와 수정자, 수정이력 보기
    - [행 추가]: 새 행을 맨 위에 만들고 칸을 채운 뒤 [저장] (학명·보유 지점 필수, NO는 저장할 때 마지막 번호 + 1)
    - [라벨 동기화]: 목록(DB에 저장된 학명·국명·영명)과 라벨 데이터를 비교해 다른 곳을 보여 주고, 고른 것만 목록 기준으로
      라벨 데이터를 바꿈(label_sync.py): 학명이 다르면 라벨 표·어종 폴더·사진 파일 이름·영상 파일 이름(rename_species.py), 국명·영명이
      다르면 species.csv / video_labels.csv / species_info.csv 의 이름. 학명·국명·영명 수정 자체는 저장만 하고 라벨 데이터는
      이 버튼을 눌러야 바뀜. 이 서버가 도는 PC의 데이터만 바뀜

실행
    venv\\Scripts\\python.exe species_db_app.py                      # 이 PC와 내부망(예: http://172.30.1.66:8100)에서 접속, 로그인 없음
    venv\\Scripts\\python.exe species_db_app.py --host 127.0.0.1    # 이 PC에서만
    --review-port N   이 PC의 review_frames.py 포트(기본 8765; 0 = 확인 안 함). 예전 버전이 떠 있으면 라벨 이름 변경을 막음
    --data-root DIR   라벨 동기화가 고칠 프로젝트 폴더(기본: 이 폴더; 시험용)
MySQL이 꺼져 있으면: powershell -ExecutionPolicy Bypass -File D:\\mysql\\start.ps1
"""

import argparse
import socket
import io
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from urllib.parse import quote

import threading

import uvicorn
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, JSONResponse, Response
from openpyxl import Workbook
from openpyxl.drawing.image import Image as XLImage
from openpyxl.drawing.spreadsheet_drawing import AnchorMarker, TwoCellAnchor
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
from openpyxl.utils.units import pixels_to_EMU
from PIL import Image
from pydantic import BaseModel

import label_sync as LS
import rename_species as RS
from build_species_db import EDIT_LOG_DDL, HOLDING, SITES, WEB_COLS, add_web_columns, connect, parse_tanks

ROOT = Path(__file__).resolve().parent
PAGE = ROOT / "static" / "species_db.html"
KIND_COL = {"owned": "owned_image", "internet": "internet_image"}
KIND_KO = {"owned": "보유", "internet": "인터넷"}
# editable sealife_entry columns: max length (the WEB_COLS ones may be empty = NULL)
ENTRY_FIELDS = {"scientific_name": 100, "holding": 20, **{c: n for c, (_, _, n) in WEB_COLS.items()}}
RENDERED = {True: "완료", False: "미완료"}  # image_rendered as the page sends it and the log keeps it
SITE_FIELDS = {"korean_name": 100, "english_name": 150, "tanks": 255, "status": 60}  # sealife_entry_site columns

# key, label, kind (text | longtext | select | image | bool | info), Excel column width
COLUMNS = [
    ("no", "NO", "info", 6.9),
    ("scientific_name", "학명", "text", 29.9),
    ("holding", "보유 지점", "select", 12.6),
    ("korean_name_coex", "국명(코엑스)", "text", 28.9),
    ("english_name_coex", "영명(코엑스)", "text", 40.6),
    ("tanks_coex", "전시중인 수조(코엑스)", "text", 54.6),
    ("status_coex", "수집여부(코엑스)", "text", 21.6),
    ("korean_name_busan", "국명(부산)", "text", 25.6),
    ("english_name_busan", "영명(부산)", "text", 38.0),
    ("tanks_busan", "전시중인 수조(부산)", "text", 59.6),
    ("status_busan", "수집여부(부산)", "text", 29.9),
    ("distribution", "분포", "text", 36.0),
    ("size_cm", "크기(cm)", "text", 12.0),
    ("conservation_status", "보존 등급", "text", 16.0),
    ("description", "해설", "longtext", 60.0),
    ("species_csv_name", "AI 라벨", "info", 29.9),
    ("owned_image", "보유 이미지", "image", 23.0),
    ("owned_source", "보유 이미지 출처", "info", 16.0),
    ("internet_image", "인터넷 대표 이미지", "image", 23.0),
    ("internet_source", "인터넷 이미지 출처", "info", 44.0),
    ("internet_license", "인터넷 이미지 라이선스", "info", 44.0),
    ("image_rendered", "이미지 렌더링 여부", "bool", 18.0),
]
LABEL = {k: label for k, label, *_ in COLUMNS}
LABEL["rebuild"] = "DB 재생성"
LABEL["row_add"] = "행 추가"
LABEL["label_sync"] = "라벨 동기화: 학명"  # sealife_edit_log.field of what [라벨 동기화] changed in the label data
LABEL.update({f"label_sync_{k}": f"라벨 동기화: {name}" for k, (_, name) in LS.NAMES.items()})
DATA_ROOT = ROOT             # project folder whose label data [라벨 동기화] changes (--data-root)
REVIEW_PORT = RS.REVIEW_PORT  # review_frames.py on this PC (--review-port)
RENAMING = threading.Lock()   # one label rename at a time

app = FastAPI(title="씨라이프 전체생물목록 DB", docs_url=None, redoc_url=None)
thumbs: dict = {}  # (no, kind, px, bytes of the stored image) -> JPEG thumbnail


@contextmanager
def db():
    try:
        con = connect()
    except Exception as e:  # MySQL not running, wrong password, ...
        raise HTTPException(503, f"MySQL에 접속할 수 없습니다: {e}") from e
    try:
        yield con
        con.commit()
    except BaseException:
        con.rollback()
        raise
    finally:
        con.close()


ROWS_SQL = """
    SELECT e.no, e.scientific_name, e.holding, e.species_csv_name, e.image_rendered,
           e.distribution, e.size_cm, e.conservation_status, e.description,
           c.korean_name, c.english_name, c.tanks, c.status,
           b.korean_name, b.english_name, b.tanks, b.status,
           LENGTH(e.owned_image), o.width, o.height, o.mime, o.source, o.original, o.note,
           LENGTH(e.internet_image), i.width, i.height, i.mime, i.source, i.license, i.attribution, i.link, i.note
    FROM sealife_entry e
    LEFT JOIN sealife_entry_site c ON c.no = e.no AND c.site = 'coex'
    LEFT JOIN sealife_entry_site b ON b.no = e.no AND b.site = 'busan'
    LEFT JOIN sealife_image_info o ON o.no = e.no AND o.kind = 'owned'
    LEFT JOIN sealife_image_info i ON i.no = e.no AND i.kind = 'internet'
    ORDER BY e.no"""


def read_rows(con) -> list[dict]:
    with con.cursor() as cur:
        cur.execute(ROWS_SQL)
        out = []
        for r in cur.fetchall():
            (no, sci, holding, csvn, rendered, dist, size, cons, desc, kc, ec, tc, sc, kb, eb, tb, sb,
             ob, ow, oh, om, osrc, oorig, onote, ib, iw, ih, im, isrc, ilic, iattr, ilink, inote) = r
            s = lambda v: v or ""  # noqa: E731
            out.append({
                "no": no, "scientific_name": sci, "holding": holding, "species_csv_name": s(csvn),
                "korean_name_coex": s(kc), "english_name_coex": s(ec), "tanks_coex": s(tc), "status_coex": s(sc),
                "korean_name_busan": s(kb), "english_name_busan": s(eb), "tanks_busan": s(tb), "status_busan": s(sb),
                "distribution": s(dist), "size_cm": s(size), "conservation_status": s(cons), "description": s(desc),
                "owned_image": {"has": bool(ob), "bytes": ob or 0, "width": ow, "height": oh, "mime": s(om), "note": s(onote)},
                "owned_source": s(osrc) if ob else "",
                "owned_original": s(oorig) if ob else "",
                "internet_image": {"has": bool(ib), "bytes": ib or 0, "width": iw, "height": ih, "mime": s(im), "note": s(inote)},
                "internet_source": s(isrc) if ib else "",
                "internet_link": s(ilink) if ib else "",
                "internet_license": " / ".join(x for x in (s(ilic), s(iattr)) if x) if ib else "",
                "image_rendered": bool(rendered),
            })
    return out


@app.on_event("startup")
def ensure_tables():
    try:
        con = connect()
    except Exception as e:  # noqa: BLE001 — the page reports it on the first request
        print(f"MySQL에 접속할 수 없습니다 ({e}). D:\\mysql\\start.ps1 로 서버를 띄운 뒤 새로고침하세요.")
        return
    with con.cursor() as cur:
        cur.execute(EDIT_LOG_DDL)
        added = add_web_columns(cur)  # a database built before these columns existed
        relabeled = RS.db_links(cur, DATA_ROOT)  # the label data may have changed while this page was off
    con.commit()
    if added:
        print("sealife_entry 에 컬럼을 추가했습니다: " + ", ".join(added), flush=True)
    if relabeled:
        print(f"AI 라벨을 라벨 데이터에 맞췄습니다: {relabeled}행", flush=True)
    con.close()


@app.get("/")
def page():
    return FileResponse(PAGE, media_type="text/html; charset=utf-8", headers={"Cache-Control": "no-store"})


@app.get("/api/rows")
def api_rows():
    with db() as con:
        rows = read_rows(con)
        with con.cursor() as cur:
            cur.execute("SELECT k, v FROM sealife_meta")
            meta = dict(cur.fetchall())
            cur.execute("SELECT COUNT(*) FROM sealife_edit_log")
            meta["edits"] = cur.fetchone()[0]
            cur.execute("SELECT edited_at, editor FROM sealife_edit_log ORDER BY edited_at DESC, id DESC LIMIT 1")
            last = cur.fetchone()
            meta["last_edit"] = {"at": last[0].strftime("%Y-%m-%d %H:%M"), "editor": last[1]} if last else None
            try:  # labels whose 학명 / 국명 / 영명 the label data spells differently: shown on the [라벨 동기화] button
                meta["sync_pending"] = len(LS.diff(cur, DATA_ROOT, REVIEW_PORT, plans=False))
            except Exception:  # noqa: BLE001 — label tables missing or unreadable: the button still works and says why
                meta["sync_pending"] = None
    return {"columns": [{"key": k, "label": label, "kind": kind, "editable": kind in ("text", "longtext", "select", "bool")}
                        for k, label, kind, _ in COLUMNS],
            "holding": list(HOLDING), "rows": rows, "meta": meta}


def stored_image(con, no: int, kind: str):
    if kind not in KIND_COL:
        raise HTTPException(404, "kind는 owned 또는 internet")
    with con.cursor() as cur:
        cur.execute(f"SELECT e.{KIND_COL[kind]}, e.scientific_name, i.mime FROM sealife_entry e "
                    "LEFT JOIN sealife_image_info i ON i.no = e.no AND i.kind = %s WHERE e.no = %s", (kind, no))
        r = cur.fetchone()
    if not r or r[0] is None:
        raise HTTPException(404, "이미지가 없습니다")
    return r


def thumbnail(no: int, kind: str, data: bytes, px: int) -> bytes:
    key = (no, kind, px, len(data))
    if key not in thumbs:
        with Image.open(io.BytesIO(data)) as im:
            im = im.convert("RGB")
            im.thumbnail((px, px))
            buf = io.BytesIO()
            im.save(buf, "JPEG", quality=82)
        thumbs[key] = buf.getvalue()
    return thumbs[key]


@app.get("/api/image/{no}/{kind}")
def api_image(no: int, kind: str, thumb: int = Query(0, ge=0, le=1024), download: int = 0):
    with db() as con:
        data, sci, mime = stored_image(con, no, kind)
    if thumb:
        return Response(thumbnail(no, kind, data, thumb), media_type="image/jpeg",
                        headers={"Cache-Control": "private, max-age=300"})
    mime = mime or "image/jpeg"
    headers = {"Cache-Control": "no-store"}
    if download:
        ext = {"image/png": "png", "image/webp": "webp", "image/gif": "gif"}.get(mime, "jpg")
        name = f"{no:03d}_{sci.replace(' ', '_')}_{KIND_KO[kind]}.{ext}"
        headers["Content-Disposition"] = f"attachment; filename*=UTF-8''{quote(name)}"
    return Response(data, media_type=mime, headers=headers)


class Change(BaseModel):
    no: int
    field: str
    old: str
    new: str


class NewRow(BaseModel):
    fields: dict[str, str]  # column key (as Change.field) -> text; 학명 and 보유 지점 are required


class SaveBody(BaseModel):
    editor: str
    changes: list[Change] = []
    new_rows: list[NewRow] = []


class SyncPick(BaseModel):
    label: str
    sig: str  # of the item as /api/label_sync showed it


class SyncBody(BaseModel):
    editor: str
    items: list[SyncPick]


def editor_name(name: str) -> str:
    name = " ".join(name.split())
    if not name:
        raise HTTPException(400, "수정자 이름을 입력하세요")
    if len(name) > 50:
        raise HTTPException(400, "수정자 이름은 50자 이내로 입력하세요")
    return name


def split_field(field: str):
    """'scientific_name' -> ('entry', 'scientific_name', None); 'tanks_busan' -> ('site', 'tanks', 'busan');
    'image_rendered' -> ('flag', 'image_rendered', None)"""
    if field in ENTRY_FIELDS:
        return "entry", field, None
    if field == "image_rendered":
        return "flag", field, None
    col, _, site = field.rpartition("_")
    if col in SITE_FIELDS and site in SITES:
        return "site", col, site
    raise HTTPException(400, f"수정할 수 없는 항목입니다: {field}")


def current(cur, no: int, field: str) -> str:
    where, col, site = split_field(field)
    if where != "site":
        cur.execute(f"SELECT {col} FROM sealife_entry WHERE no = %s FOR UPDATE", (no,))
        r = cur.fetchone()
        if r is None:
            raise HTTPException(404, f"NO {no} 가 없습니다")
        if where == "flag":
            return RENDERED[bool(r[0])]
    else:
        cur.execute("SELECT 1 FROM sealife_entry WHERE no = %s FOR UPDATE", (no,))
        if cur.fetchone() is None:
            raise HTTPException(404, f"NO {no} 가 없습니다")
        cur.execute(f"SELECT {col} FROM sealife_entry_site WHERE no = %s AND site = %s", (no, site))
        r = cur.fetchone()
    return (r[0] if r else "") or ""


def relink_tanks(cur, no: int, site: str, text: str):
    cur.execute("DELETE FROM sealife_entry_tank WHERE no = %s AND site = %s", (no, site))
    for t in {t["label"]: t for t in parse_tanks(site, text)}.values():
        cur.execute("SELECT tank_id FROM sealife_tank WHERE site = %s AND label = %s", (site, t["label"]))
        r = cur.fetchone()
        if r is None:
            cur.execute("INSERT INTO sealife_tank (site, label, floor, number, name) VALUES (%s, %s, %s, %s, %s)",
                        (site, t["label"], t["floor"], t["number"], t["name"]))
            tank_id = cur.lastrowid
        else:
            tank_id = r[0]
        cur.execute("INSERT IGNORE INTO sealife_entry_tank (no, site, tank_id) VALUES (%s, %s, %s)", (no, site, tank_id))


def checked(row: str, field: str, value: str):
    """A value as it is stored (whitespace collapsed), checked against its column's rules.
    -> (where, column, site, text); `row` names the row in the error message."""
    where, col, site = split_field(field)
    new = " ".join(value.split())
    if where == "flag":
        if new not in RENDERED.values():
            raise HTTPException(400, f"{row} {LABEL[field]}: {' / '.join(RENDERED.values())} 중 하나여야 합니다")
    elif len(new) > (limit := ENTRY_FIELDS.get(col) or SITE_FIELDS[col]):
        raise HTTPException(400, f"{row} {LABEL[field]}: {limit}자 이내로 입력하세요 (지금 {len(new)}자)")
    if field == "scientific_name" and not new:
        raise HTTPException(400, f"{row}: 학명은 비울 수 없습니다")
    if field == "holding" and new not in HOLDING:
        raise HTTPException(400, f"{row}: 보유 지점은 {' / '.join(HOLDING)} 중 하나여야 합니다")
    return where, col, site, new


def store(cur, no: int, where: str, col: str, site, new: str):
    if where == "flag":
        cur.execute("UPDATE sealife_entry SET image_rendered = %s WHERE no = %s", (int(new == RENDERED[True]), no))
    elif where == "entry":
        value = "NULLIF(%s, '')" if col in WEB_COLS else "%s"  # an emptied web-only column is NULL again
        cur.execute(f"UPDATE sealife_entry SET {col} = {value} WHERE no = %s", (new, no))
    else:
        cur.execute("INSERT IGNORE INTO sealife_entry_site (no, site) VALUES (%s, %s)", (no, site))
        cur.execute(f"UPDATE sealife_entry_site SET {col} = NULLIF(%s, '') WHERE no = %s AND site = %s", (new, no, site))
        if col == "tanks":
            relink_tanks(cur, no, site, new)


@app.post("/api/save")
def api_save(body: SaveBody):
    """Edited cells and new rows -> MySQL and the edit log. The label data is not touched: a 학명, 국명 or 영명 changed
    here reaches it through [라벨 동기화] (/api/label_sync)."""
    editor = editor_name(body.editor)
    if not body.changes and not body.new_rows:
        raise HTTPException(400, "수정한 내용이 없습니다")
    now = datetime.now().replace(microsecond=0)
    log = "INSERT INTO sealife_edit_log (edited_at, editor, no, field, old_value, new_value) VALUES (%s, %s, %s, %s, %s, %s)"
    with RENAMING, db() as con, con.cursor() as cur:
        todo, conflicts = [], []
        for ch in body.changes:
            where, col, site, new = checked(f"NO {ch.no}", ch.field, ch.new)
            now_value = current(cur, ch.no, ch.field)
            if now_value != ch.old:
                conflicts.append({"no": ch.no, "field": ch.field, "label": LABEL[ch.field], "yours": new, "db": now_value})
            elif new != now_value:
                todo.append((ch.no, ch.field, where, col, site, now_value, new))
        fresh = []
        for k, row in enumerate(body.new_rows, 1):
            name = " ".join(row.fields.get("scientific_name", "").split())
            who = f"새 행 {k}" + (f" ({name})" if name else "")
            if not name:
                raise HTTPException(400, f"{who}: 학명을 입력하세요")
            if not row.fields.get("holding", "").strip():
                raise HTTPException(400, f"{who}: 보유 지점을 고르세요 ({' / '.join(HOLDING)})")
            fresh.append([(f, *checked(who, f, v)) for f, v in row.fields.items() if v.strip()])
        if conflicts:  # someone else saved these cells after this page loaded them
            con.rollback()
            return JSONResponse({"detail": "다른 사람이 먼저 수정한 항목이 있습니다. 새로고침 후 다시 수정하세요.",
                                 "conflicts": conflicts}, status_code=409)
        touched, added = set(), []
        for no, field, where, col, site, old, new in todo:
            store(cur, no, where, col, site, new)
            if where == "site":
                touched.add((no, site))
            cur.execute(log, (now, editor, no, field, old, new))
        if fresh:
            cur.execute("SELECT COALESCE(MAX(no), 0) FROM sealife_entry FOR UPDATE")
            no = cur.fetchone()[0]
        for values in fresh:  # a new row takes the next NO; its cells are logged as edits of empty cells
            no += 1
            given = {f: new for f, _, _, _, new in values}
            cur.execute("INSERT INTO sealife_entry (no, scientific_name, holding) VALUES (%s, %s, %s)",
                        (no, given["scientific_name"], given["holding"]))
            cur.execute(log, (now, editor, no, "row_add", "", given["scientific_name"]))
            for field, where, col, site, new in values:
                if field == "scientific_name" or (where == "flag" and new == RENDERED[False]):
                    continue
                store(cur, no, where, col, site, new)
                cur.execute(log, (now, editor, no, field, "", new))
            added.append({"no": no, "scientific_name": given["scientific_name"]})
        for no, site in touched:  # a site whose four columns are all empty has no row, as after a build
            cur.execute("SELECT COALESCE(korean_name, english_name, tanks, status) FROM sealife_entry_site "
                        "WHERE no = %s AND site = %s", (no, site))
            r = cur.fetchone()
            if r and r[0] is None:
                cur.execute("DELETE FROM sealife_entry_tank WHERE no = %s AND site = %s", (no, site))
                cur.execute("DELETE FROM sealife_entry_site WHERE no = %s AND site = %s", (no, site))
        cur.execute("DELETE t FROM sealife_tank t LEFT JOIN sealife_entry_tank et ON et.tank_id = t.tank_id "
                    "WHERE et.tank_id IS NULL")
        if added or any(f == "scientific_name" for _, f, *_ in todo):
            RS.db_links(cur, DATA_ROOT)  # which class each row's label data is filed under (the AI 라벨 column)
    return {"saved": len(todo), "added": added, "editor": editor, "at": now.isoformat(sep=" ")}


@app.get("/api/label_sync")
def api_label_sync():
    """Where the label data differs from the list as it is saved now (label_sync.diff). Changes no file."""
    with RENAMING, db() as con, con.cursor() as cur:
        RS.db_links(cur, DATA_ROOT)
        try:
            return {"items": LS.diff(cur, DATA_ROOT, REVIEW_PORT)}
        except (OSError, KeyError, ValueError) as e:
            raise HTTPException(500, f"라벨 데이터를 읽지 못했습니다: {e}") from e


@app.post("/api/label_sync")
def api_label_sync_apply(body: SyncBody):
    """Change the label data of the picked items to what the list says. Files cannot be rolled back with the
    transaction, so whatever was renamed or rewritten is taken back by hand when anything after it fails."""
    editor = editor_name(body.editor)
    if not body.items:
        raise HTTPException(400, "동기화할 항목을 고르세요")
    now = datetime.now().replace(microsecond=0)
    log = "INSERT INTO sealife_edit_log (edited_at, editor, no, field, old_value, new_value) VALUES (%s, %s, %s, %s, %s, %s)"
    applied = []
    with RENAMING, db() as con, con.cursor() as cur:
        try:
            RS.db_links(cur, DATA_ROOT)
            done = LS.apply(cur, [(i.label, i.sig) for i in body.items], applied, DATA_ROOT, REVIEW_PORT)
            for d in done:
                no = d["nos"][0]
                if d["renamed"]:
                    r = d["renamed"]
                    what = f"폴더 {len(r['dirs'])}개, 파일 이름 {r['files']}개, 영상 {len(r['videos'])}개, 표 {len(r['texts'])}개"
                    cur.execute(log, (now, editor, no, "label_sync", r["old"], f"{r['new']} ({what})"))
                for n in d["names"]:
                    cur.execute(log, (now, editor, no, "label_sync_" + n["key"], n["old"], n["new"]))
            con.commit()
        except BaseException as e:
            con.rollback()
            for a in reversed(applied):
                a.rollback()
            if isinstance(e, LS.Stale):
                raise HTTPException(409, f"{e}. 다시 [라벨 동기화]를 눌러 확인하세요.") from e
            if isinstance(e, RS.RenameError):
                raise HTTPException(409, str(e)) from e
            raise
    return {"synced": len(done), "renamed": sum(1 for d in done if d["renamed"]),
            "named": sum(1 for d in done if d["names"]), "editor": editor, "at": now.isoformat(sep=" ")}


@app.get("/api/history")
def api_history(no: int | None = None, limit: int = Query(2000, ge=1, le=20000)):
    with db() as con, con.cursor() as cur:
        cur.execute("SELECT l.id, l.edited_at, l.editor, l.no, e.scientific_name, l.field, l.old_value, l.new_value "
                    "FROM sealife_edit_log l LEFT JOIN sealife_entry e ON e.no = l.no "
                    + ("WHERE l.no = %s " if no is not None else "") + "ORDER BY l.id DESC LIMIT %s",
                    (no, limit) if no is not None else (limit,))
        return [{"id": i, "at": at.strftime("%Y-%m-%d %H:%M:%S"), "editor": ed, "no": n, "scientific_name": sci or "",
                 "field": f, "label": LABEL.get(f, f), "old": old or "", "new": new or ""}
                for i, at, ed, n, sci, f, old, new in cur.fetchall()]


THIN = Side(style="thin", color="FF999999")
BORDER = Border(left=THIN, right=THIN, top=THIN, bottom=THIN)
IMG_W, IMG_H = 150, 104  # largest picture drawn in a cell, px


@app.get("/api/export")
def api_export(cols: str = ""):
    """The whole list as xlsx: only the columns named in `cols` (the ones shown on the page), header auto-filter."""
    known = {k: (label, kind, width) for k, label, kind, width in COLUMNS}
    keys = [k for k in cols.split(",") if k in known] or list(known)
    with db() as con:
        rows = read_rows(con)
        pics = {}
        with con.cursor() as cur:
            for kind, col in KIND_COL.items():
                if col in keys:
                    cur.execute(f"SELECT no, {col} FROM sealife_entry WHERE {col} IS NOT NULL")
                    for no, data in cur.fetchall():
                        pics[no, col] = thumbnail(no, kind, data, 2 * IMG_W)

    wb = Workbook()
    ws = wb.active
    ws.title = "전체 해양생물 목록"
    head_font = Font(name="맑은 고딕", size=10, bold=True, color="FFFFFFFF")
    body_font = Font(name="맑은 고딕", size=10)
    for c, k in enumerate(keys, 1):
        cell = ws.cell(1, c, known[k][0])
        cell.font, cell.fill, cell.border = head_font, PatternFill("solid", fgColor="FF17465C"), BORDER
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        ws.column_dimensions[get_column_letter(c)].width = known[k][2]
    ws.row_dimensions[1].height = 24
    for r, row in enumerate(rows, 2):
        tall = False
        for c, k in enumerate(keys, 1):
            kind = known[k][1]
            if kind == "image":
                value = None if row[k]["has"] else ""
                data = pics.get((row["no"], k))
                if data:
                    with Image.open(io.BytesIO(data)) as im:
                        scale = min(IMG_W / im.width, IMG_H / im.height)
                        w, h = round(im.width * scale), round(im.height * scale)
                    pic = XLImage(io.BytesIO(data))
                    pic.width, pic.height = w, h
                    x0, y0 = pixels_to_EMU(5), pixels_to_EMU(4)
                    pic.anchor = TwoCellAnchor(  # "move and size with cells": hidden with its row by the filter
                        editAs="twoCell", _from=AnchorMarker(col=c - 1, colOff=x0, row=r - 1, rowOff=y0),
                        to=AnchorMarker(col=c - 1, colOff=x0 + pixels_to_EMU(w), row=r - 1, rowOff=y0 + pixels_to_EMU(h)))
                    ws.add_image(pic)
                    tall = True
            elif kind == "bool":
                value = "완료" if row[k] else "미완료"
            elif k == "internet_source":
                value = " ".join(x for x in (row[k], row["internet_link"]) if x)
            else:
                value = row[k]
            cell = ws.cell(r, c, value if value != "" else None)
            cell.font, cell.border = body_font, BORDER
            cell.alignment = Alignment(vertical="center", wrap_text=True,
                                       horizontal="center" if k in ("no", "holding", "image_rendered", "size_cm",
                                                                    "conservation_status") else None)
        if tall:
            ws.row_dimensions[r].height = (IMG_H + 8) * 0.75  # px -> pt
    ws.auto_filter.ref = f"A1:{get_column_letter(len(keys))}{len(rows) + 1}"
    freeze = keys.index("scientific_name") + 2 if "scientific_name" in keys[:3] else 1
    ws.freeze_panes = f"{get_column_letter(freeze)}2"
    buf = io.BytesIO()
    wb.save(buf)
    name = f"씨라이프_전체생물목록_{datetime.now():%y%m%d_%H%M}.xlsx"
    return Response(buf.getvalue(), media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    headers={"Content-Disposition": f"attachment; filename*=UTF-8''{quote(name)}",
                             "Cache-Control": "no-store"})


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default="0.0.0.0", help="0.0.0.0 = 모든 네트워크(내부망 포함), 127.0.0.1 = 이 PC에서만")
    ap.add_argument("--port", type=int, default=8100)
    ap.add_argument("--review-port", type=int, default=REVIEW_PORT,
                    help="이 PC의 review_frames.py 포트 (0 = 확인 안 함): 예전 버전이 떠 있으면 라벨 이름 변경을 막음")
    ap.add_argument("--data-root", type=Path, default=ROOT, help="라벨 동기화가 고칠 프로젝트 폴더 (기본: 이 폴더)")
    a = ap.parse_args()
    DATA_ROOT, REVIEW_PORT = a.data_root.resolve(), a.review_port
    if a.host == "0.0.0.0":
        hosts = ["127.0.0.1"] + sorted({i[4][0] for i in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET)}
                                       - {"127.0.0.1"})
    else:
        hosts = [a.host]
    print("씨라이프 전체생물목록 DB: " + "  ".join(f"http://{h}:{a.port}" for h in hosts), flush=True)
    uvicorn.run(app, host=a.host, port=a.port, log_level="warning")
