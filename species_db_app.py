"""
씨라이프 전체생물목록 DB 웹페이지 (FastAPI + MySQL, build_species_db.py가 만든 sealife_* 표).

기능
    - 목록 전체 컬럼 보기(검색·컬럼별 필터·정렬), 컬럼 숨기기
    - 행별 이미지(보유 이미지 / 인터넷 대표 이미지) 보기·다운로드
    - 엑셀 다운로드: 화면에 보이는 컬럼만, 머리글에 자동 필터
    - 이미지 렌더링 여부(완료) 체크 -> DB 반영
    - 내용 수정 -> [저장]에서 수정자 이름을 받아 DB 반영, 수정이력 보기 (이름은 브라우저마다 기억, 머리글에서 변경)

실행
    venv\\Scripts\\python.exe species_db_app.py                      # 이 PC와 내부망(예: http://172.30.1.66:8100)에서 접속, 로그인 없음
    venv\\Scripts\\python.exe species_db_app.py --host 127.0.0.1    # 이 PC에서만
MySQL이 꺼져 있으면: powershell -ExecutionPolicy Bypass -File D:\\mysql\\start.ps1
"""

import argparse
import socket
import io
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from urllib.parse import quote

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

from build_species_db import EDIT_LOG_DDL, HOLDING, SITES, connect, parse_tanks, species_csv_lookup

ROOT = Path(__file__).resolve().parent
PAGE = ROOT / "static" / "species_db.html"
KIND_COL = {"owned": "owned_image", "internet": "internet_image"}
KIND_KO = {"owned": "보유", "internet": "인터넷"}
ENTRY_FIELDS = {"scientific_name": 100, "holding": 20}  # editable sealife_entry columns: max length
SITE_FIELDS = {"korean_name": 100, "english_name": 150, "tanks": 255, "status": 60}  # sealife_entry_site columns

# key, label, kind (text | select | image | bool | info), Excel column width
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
    ("species_csv_name", "species.csv 학명", "info", 29.9),
    ("owned_image", "보유 이미지", "image", 23.0),
    ("owned_source", "보유 이미지 출처", "info", 16.0),
    ("internet_image", "인터넷 대표 이미지", "image", 23.0),
    ("internet_source", "인터넷 이미지 출처", "info", 44.0),
    ("internet_license", "인터넷 이미지 라이선스", "info", 44.0),
    ("image_rendered", "이미지 렌더링 여부", "bool", 18.0),
]
LABEL = {k: label for k, label, *_ in COLUMNS}
LABEL["rebuild"] = "DB 재생성"

app = FastAPI(title="씨라이프 전체생물목록 DB", docs_url=None, redoc_url=None)
csv_name_of = species_csv_lookup()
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
            (no, sci, holding, csvn, rendered, kc, ec, tc, sc, kb, eb, tb, sb,
             ob, ow, oh, om, osrc, oorig, onote, ib, iw, ih, im, isrc, ilic, iattr, ilink, inote) = r
            s = lambda v: v or ""  # noqa: E731
            out.append({
                "no": no, "scientific_name": sci, "holding": holding, "species_csv_name": s(csvn),
                "korean_name_coex": s(kc), "english_name_coex": s(ec), "tanks_coex": s(tc), "status_coex": s(sc),
                "korean_name_busan": s(kb), "english_name_busan": s(eb), "tanks_busan": s(tb), "status_busan": s(sb),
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
        if not cur.execute("SHOW COLUMNS FROM sealife_entry LIKE 'image_rendered'"):
            cur.execute("ALTER TABLE sealife_entry ADD image_rendered TINYINT(1) NOT NULL DEFAULT 0 "
                        "COMMENT '이미지 렌더링 여부: 1 = 렌더링 완료'")
    con.commit()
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
    return {"columns": [{"key": k, "label": label, "kind": kind, "editable": kind in ("text", "select")}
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


class SaveBody(BaseModel):
    editor: str
    changes: list[Change]


class RenderedBody(BaseModel):
    editor: str
    no: int
    value: bool


def editor_name(name: str) -> str:
    name = " ".join(name.split())
    if not name:
        raise HTTPException(400, "수정자 이름을 입력하세요")
    if len(name) > 50:
        raise HTTPException(400, "수정자 이름은 50자 이내로 입력하세요")
    return name


def split_field(field: str):
    """'scientific_name' -> ('entry', 'scientific_name', None); 'tanks_busan' -> ('site', 'tanks', 'busan')"""
    if field in ENTRY_FIELDS:
        return "entry", field, None
    col, _, site = field.rpartition("_")
    if col in SITE_FIELDS and site in SITES:
        return "site", col, site
    raise HTTPException(400, f"수정할 수 없는 항목입니다: {field}")


def current(cur, no: int, field: str) -> str:
    where, col, site = split_field(field)
    if where == "entry":
        cur.execute(f"SELECT {col} FROM sealife_entry WHERE no = %s FOR UPDATE", (no,))
        r = cur.fetchone()
        if r is None:
            raise HTTPException(404, f"NO {no} 가 없습니다")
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


@app.post("/api/save")
def api_save(body: SaveBody):
    editor = editor_name(body.editor)
    if not body.changes:
        raise HTTPException(400, "수정한 내용이 없습니다")
    now = datetime.now().replace(microsecond=0)
    with db() as con, con.cursor() as cur:
        todo, conflicts = [], []
        for ch in body.changes:
            where, col, site = split_field(ch.field)
            new = " ".join(ch.new.split())
            limit = ENTRY_FIELDS.get(col) or SITE_FIELDS[col]
            if len(new) > limit:
                raise HTTPException(400, f"NO {ch.no} {LABEL[ch.field]}: {limit}자 이내로 입력하세요")
            if ch.field == "scientific_name" and not new:
                raise HTTPException(400, f"NO {ch.no}: 학명은 비울 수 없습니다")
            if ch.field == "holding" and new not in HOLDING:
                raise HTTPException(400, f"NO {ch.no}: 보유 지점은 {' / '.join(HOLDING)} 중 하나여야 합니다")
            now_value = current(cur, ch.no, ch.field)
            if now_value != ch.old:
                conflicts.append({"no": ch.no, "field": ch.field, "label": LABEL[ch.field], "yours": new, "db": now_value})
            elif new != now_value:
                todo.append((ch.no, ch.field, where, col, site, now_value, new))
        if conflicts:  # someone else saved these cells after this page loaded them
            con.rollback()
            return JSONResponse({"detail": "다른 사람이 먼저 수정한 항목이 있습니다. 새로고침 후 다시 수정하세요.",
                                 "conflicts": conflicts}, status_code=409)
        touched = set()
        for no, field, where, col, site, old, new in todo:
            if where == "entry":
                cur.execute(f"UPDATE sealife_entry SET {col} = %s WHERE no = %s", (new, no))
                if col == "scientific_name":
                    cur.execute("UPDATE sealife_entry SET species_csv_name = %s WHERE no = %s", (csv_name_of(new), no))
            else:
                cur.execute("INSERT IGNORE INTO sealife_entry_site (no, site) VALUES (%s, %s)", (no, site))
                cur.execute(f"UPDATE sealife_entry_site SET {col} = NULLIF(%s, '') WHERE no = %s AND site = %s",
                            (new, no, site))
                if col == "tanks":
                    relink_tanks(cur, no, site, new)
                touched.add((no, site))
            cur.execute("INSERT INTO sealife_edit_log (edited_at, editor, no, field, old_value, new_value) "
                        "VALUES (%s, %s, %s, %s, %s, %s)", (now, editor, no, field, old, new))
        for no, site in touched:  # a site whose four columns are all empty has no row, as after a build
            cur.execute("SELECT COALESCE(korean_name, english_name, tanks, status) FROM sealife_entry_site "
                        "WHERE no = %s AND site = %s", (no, site))
            r = cur.fetchone()
            if r and r[0] is None:
                cur.execute("DELETE FROM sealife_entry_tank WHERE no = %s AND site = %s", (no, site))
                cur.execute("DELETE FROM sealife_entry_site WHERE no = %s AND site = %s", (no, site))
        cur.execute("DELETE t FROM sealife_tank t LEFT JOIN sealife_entry_tank et ON et.tank_id = t.tank_id "
                    "WHERE et.tank_id IS NULL")
    return {"saved": len(todo), "editor": editor, "at": now.isoformat(sep=" ")}


@app.post("/api/rendered")
def api_rendered(body: RenderedBody):
    editor = editor_name(body.editor)
    with db() as con, con.cursor() as cur:
        cur.execute("SELECT image_rendered FROM sealife_entry WHERE no = %s FOR UPDATE", (body.no,))
        r = cur.fetchone()
        if r is None:
            raise HTTPException(404, f"NO {body.no} 가 없습니다")
        if bool(r[0]) != body.value:
            cur.execute("UPDATE sealife_entry SET image_rendered = %s WHERE no = %s", (int(body.value), body.no))
            cur.execute("INSERT INTO sealife_edit_log (edited_at, editor, no, field, old_value, new_value) "
                        "VALUES (NOW(), %s, %s, 'image_rendered', %s, %s)",
                        (editor, body.no, "완료" if r[0] else "미완료", "완료" if body.value else "미완료"))
    return {"no": body.no, "image_rendered": body.value}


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
                                       horizontal="center" if k in ("no", "holding", "image_rendered") else None)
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
    a = ap.parse_args()
    if a.host == "0.0.0.0":
        hosts = ["127.0.0.1"] + sorted({i[4][0] for i in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET)}
                                       - {"127.0.0.1"})
    else:
        hosts = [a.host]
    print("씨라이프 전체생물목록 DB: " + "  ".join(f"http://{h}:{a.port}" for h in hosts), flush=True)
    uvicorn.run(app, host=a.host, port=a.port, log_level="warning")
