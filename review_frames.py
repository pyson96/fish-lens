"""
Review page for dataset/coex_aquarium/frames: every species folder with its training photos and, below them, the
photos that are not in training (review/, review/_held, review/_rejected, review/_deleted).
Click photos to select them, then:
    frames photo   -> "삭제": moved to review/_deleted/<Species>/ (shows up in the lower grid, can be restored)
    lower photo    -> "frames로 이동": moved to frames/<Species>/
The manifest of the photo's session is updated, so train_crop_classifier.py uses exactly what frames/ holds.
The date selector narrows the page to one shooting session: the species in that session's videos and their photos from it.

"iNat" in the data selector (or /?set=inat) shows dataset/inat_aquarium the same way: the photos of every species folder
and, below them, the photos taken out of it (dataset/_removed/<YYMMDD>/dataset/inat_aquarium/<Species>/, the reason from
that day's removed.csv). "삭제" moves a photo to today's _removed folder and logs it in removed.csv (removed_by_hand),
"되돌리기" moves it back; training skips iNat photos that are not in dataset/inat_aquarium. The date selector becomes a
selector of the removal reason.

Usage:
    python review_frames.py            # http://localhost:8765 and http://<this PC's IP>:8765 on the local network
"""

import argparse
import json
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

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "dataset" / "coex_aquarium"
FRAMES, REVIEW = DATA / "frames", DATA / "review"
POOLS = [REVIEW, REVIEW / "_held", REVIEW / "_rejected", REVIEW / "_deleted"]
INAT = ROOT / "dataset" / "inat_aquarium"
REMOVED = ROOT / "dataset" / "_removed"  # <YYMMDD>/<path the photo had> + removed.csv (path, set, species, reason, ...)
INAT_SUB = ("dataset", "inat_aquarium")
THUMBS = ROOT / "output" / "coex_aquarium" / "review_thumbs"
EXTS = {".jpg", ".jpeg", ".png"}
LOCK = threading.Lock()


def lan_ips() -> list[str]:
    import socket
    return sorted({i[4][0] for i in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET)} - {"127.0.0.1"})


def key(p: Path) -> str:
    return p.resolve().relative_to(ROOT).as_posix()


class Manifests:
    """dest path -> (session, row) over every session's manifest.csv."""

    def __init__(self):
        self.man, self.index = {}, {}
        for f in sorted((ROOT / "output" / "coex_aquarium").glob("*/manifest.csv")):
            s = f.parent.name
            m = pd.read_csv(f, keep_default_na=False, low_memory=False)
            self.man[s] = m
            for i, d in zip(m.index, m["dest"]):
                if d:
                    self.index[d.replace("\\", "/").lower()] = (s, i)

    def move(self, src: Path, dst: Path, selected: bool, human: str):
        hit = self.index.pop(key(src).lower(), None)
        if hit is None:  # screenshots have no manifest row
            return None
        s, i = hit
        m = self.man[s]
        m.at[i, "dest"], m.at[i, "selected"], m.at[i, "human"] = str(dst.relative_to(ROOT)), selected, human
        self.index[key(dst).lower()] = hit
        return s

    def save(self, sessions):
        for s in sessions:
            self.man[s].to_csv(ROOT / "output" / "coex_aquarium" / s / "manifest.csv", index=False, encoding="utf-8")


def filmed():
    """Shooting session -> species folders of its videos, so a species without any saved photo still shows up."""
    lab = pd.read_csv(DATA / "video_labels.csv", dtype=str, keep_default_na=False, encoding_errors="replace")
    folders = lab["species"].map(lambda s: re.sub(r"[^0-9A-Za-z]+", "_", s).strip("_"))
    return {str(s): sorted(set(g)) for s, g in folders.groupby(lab["session"])}


def listing():
    def files(d: Path):
        return sorted(p for p in d.iterdir() if p.suffix.lower() in EXTS) if d.is_dir() else []

    shot = filmed()
    names = sorted({d.name for base in [FRAMES, *POOLS] if base.is_dir() for d in base.iterdir()
                    if d.is_dir() and not d.name.startswith("_")} | {n for v in shot.values() for n in v})
    out = []
    for n in names:
        lower = [p for base in POOLS for p in files(base / n)]
        out.append(dict(name=n, frames=[key(p) for p in files(FRAMES / n)], rest=[key(p) for p in lower]))
    return dict(set="coex", species=out, filmed=shot, why={})


def listing_inat():
    """dataset/inat_aquarium folders (iNat names) with the photos removed from them and why."""
    alias = pd.read_csv(DATA / "species_alias.csv", dtype=str, keep_default_na=False)
    trained_as = {a.replace(" ", "_"): s for a, s in zip(alias["alias"], alias["species"])}
    why, rest = {}, {}
    for f in sorted(REMOVED.glob("*/removed.csv")):
        m = pd.read_csv(f, dtype=str, keep_default_na=False)
        why.update({f"{REMOVED.relative_to(ROOT).as_posix()}/{f.parent.name}/{p}": r for p, r in zip(m["path"], m["reason"])})
    for p in sorted(REMOVED.glob("*/" + "/".join(INAT_SUB) + "/*/*")):
        if p.suffix.lower() in EXTS:
            rest.setdefault(p.parent.name, []).append(key(p))
    kept = {d.name: sorted(key(p) for p in d.iterdir() if p.suffix.lower() in EXTS)
            for d in INAT.iterdir() if d.is_dir() and not d.name.startswith("_")}
    out = [dict(name=n, note=trained_as.get(n, ""), frames=kept.get(n, []), rest=rest.get(n, []))
           for n in sorted(set(kept) | set(rest))]
    return dict(set="inat", species=out, filmed={}, why={k: v for k, v in why.items() if "/".join(INAT_SUB) in k})


def removed_log(day: Path, add: list[dict], drop: set[str]):
    """Keep <day>/removed.csv in step with the photos moved into / out of that day's folder."""
    f = day / "removed.csv"
    m = pd.read_csv(f, dtype=str, keep_default_na=False) if f.exists() else         pd.DataFrame(columns=["path", "set", "species", "reason", "p_ok"])
    m = m[~m["path"].isin(drop)]
    if add:
        m = pd.concat([m, pd.DataFrame(add)], ignore_index=True).fillna("")
    m.to_csv(f, index=False, encoding="utf-8")


def apply_inat(src: Path, to_train: bool, log: dict):
    """Move an iNat photo (delete: to today's _removed folder, restore: back to its species folder) -> where it went.
    `log`: _removed day folder -> (rows to add, paths to drop) for that day's removed.csv."""
    sp = src.parent.name
    if to_train:
        parts = src.relative_to(REMOVED).parts if src.is_relative_to(REMOVED) else ()
        if len(parts) != 5 or parts[1:3] != INAT_SUB:  # <YYMMDD>/dataset/inat_aquarium/<Species>/<file>
            raise ValueError("제외된 iNat 사진이 아님")
        day, dst = REMOVED / parts[0], INAT / sp / src.name
    else:
        if src.parent.parent != INAT:
            raise ValueError("iNat 사진이 아님")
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
        if not src.is_file() or not src.is_relative_to(DATA):
            errors.append(f"없는 파일: {rel}")
            continue
        sp = src.parent.name
        if to_frames:
            if not src.is_relative_to(REVIEW):
                errors.append(f"frames 밖이 아님: {rel}")
                continue
            dst = FRAMES / sp / src.name
        else:
            if not src.is_relative_to(FRAMES):
                errors.append(f"frames 사진이 아님: {rel}")
                continue
            dst = REVIEW / "_deleted" / sp / src.name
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


def thumb(rel: str) -> bytes:
    src = (ROOT / rel).resolve()
    if not any(src.is_relative_to(b) for b in (DATA, INAT, REMOVED)) or not src.is_file():
        raise FileNotFoundError(rel)
    t = THUMBS / (rel.replace("/", "__") + ".jpg")
    if not t.exists() or t.stat().st_mtime < src.stat().st_mtime:
        t.parent.mkdir(parents=True, exist_ok=True)
        im = ImageOps.exif_transpose(Image.open(src)).convert("RGB")
        im.thumbnail((220, 220))
        im.save(t, quality=80)
    return t.read_bytes()


PAGE = """<!doctype html><html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Frames Review</title><style>
:root{--bg:#fafafa;--fg:#1d1d1f;--mut:#6e6e73;--line:#e3e3e8;--del:#d93025;--add:#1e8e3e}
@media (prefers-color-scheme:dark){:root{--bg:#161618;--fg:#ececf0;--mut:#9a9aa2;--line:#33333a}}
body{background:var(--bg);color:var(--fg);font:14px/1.4 system-ui,sans-serif;margin:0;padding:0 16px 40px 276px}
nav{position:fixed;left:0;top:0;bottom:0;width:260px;box-sizing:border-box;overflow-y:auto;border-right:1px solid var(--line);padding:8px;background:var(--bg);z-index:4}
nav a{display:flex;justify-content:space-between;gap:8px;padding:4px 8px;border-radius:4px;color:var(--fg);text-decoration:none;font-size:13px}
nav a span:first-child{overflow-wrap:anywhere} nav a span:last-child{color:var(--mut);white-space:nowrap;font-size:12px}
nav a:hover{background:var(--line)} nav a.on{background:#3478f6;color:#fff} nav a.on span:last-child{color:#fff}
section{scroll-margin-top:56px}
@media (max-width:800px){body{padding-left:16px} nav{position:static;width:auto;max-height:200px;margin:0 -16px;border-right:0;border-bottom:1px solid var(--line)}}
header{position:sticky;top:0;z-index:2;background:var(--bg);border-bottom:1px solid var(--line);padding:10px 0;display:flex;gap:10px;flex-wrap:wrap;align-items:center}
button{font:inherit;padding:6px 12px;border-radius:6px;border:1px solid var(--line);background:var(--bg);color:var(--fg);cursor:pointer}
button.del{border-color:var(--del);color:var(--del)} button.add{border-color:var(--add);color:var(--add)}
input,select{font:inherit;padding:6px 8px;border:1px solid var(--line);border-radius:6px;background:var(--bg);color:var(--fg)}
#msg{color:var(--mut)} h2{margin:28px 0 6px;font-size:17px} h3{margin:12px 0 4px;font-size:13px;color:var(--mut);font-weight:600}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(110px,1fr));gap:4px;user-select:none;padding:4px;min-height:24px}
#box{position:absolute;display:none;border:1px solid #3478f6;background:rgba(52,120,246,.15);pointer-events:none;z-index:3}
.grid img{width:100%;aspect-ratio:1;object-fit:cover;border-radius:4px;cursor:pointer;outline:3px solid transparent;outline-offset:-3px;background:var(--line)}
.f img.sel{outline-color:var(--del);opacity:.6} .r img{opacity:.8} .r img.sel{outline-color:var(--add);opacity:1}
</style></head><body>
<nav id="nav" aria-label="어종 바로가기"></nav>
<header><b>Frames Review</b><select id="set" aria-label="데이터"><option value="coex">COEX frames</option><option value="inat">iNat</option></select><select id="date" aria-label="촬영 날짜"></select><input id="q" placeholder="폴더 이름 검색"><span id="info"></span>
<button class="del" id="bdel">선택한 frames 사진 삭제 (0)</button>
<button class="add" id="badd">선택한 제외 사진 frames로 이동 (0)</button><span id="msg"></span></header>
<div id="box"></div>
<p id="help" style="color:var(--mut)">사진을 클릭하거나 드래그로 여러 장을 선택하고(선택된 사진에서 드래그를 시작하면 해제) 위 버튼을 누르면 바로 반영됩니다. 삭제한 사진은 review/_deleted로 옮겨져 아래 '제외' 칸에 나타나며 다시 frames로 되돌릴 수 있습니다. 날짜를 고르면 그날 촬영한 어종과 그날 사진만 보이고, 숨겨진 사진의 선택은 해제됩니다.</p>
<div id="root"></div>
<script>
const D=__DATA__, sel=new Set();
const root=document.getElementById('root');
let cur='';
// shooting date = the <YYMMDD>_ prefix of a video crop; screenshots have none
const coexDate=p=>(p.split('/').pop().match(/^(\d{6})_/)||[,'ss'])[1];
// iNat: the selector filters the removed photos by the reason in removed.csv; photos still in the dataset ('*') always show
const INAT=D.set==='inat', WHY={no_fish_box:'물고기 박스 없음',fish_small:'물고기가 작음',low_detector_score:'검출 점수 낮음',blurry:'흐림',
 removed_by_hand:'직접 삭제',caught_or_dead:'잡혔거나 죽은 개체',not_photo:'실제 사진이 아님','not_photo(old scene filter)':'실제 사진이 아님(이전 필터)'};
const dateOf=INAT?p=>p.includes('/_removed/')?(D.why[p]||'removed_by_hand'):'*':coexDate;
const hid=d=>!!cur&&d!==cur&&d!=='*';
const T=INAT?{top:'iNat 사진',del:'선택한 iNat 사진 삭제',add:'선택한 제외 사진 되돌리기',back:'되돌림',all:'전체 제외 사유',
  help:"사진을 클릭하거나 드래그로 여러 장을 선택하고(선택된 사진에서 드래그를 시작하면 해제) 위 버튼을 누르면 바로 반영됩니다. 삭제한 사진은 dataset/_removed/<오늘 날짜>로 옮겨져 아래 '제외' 칸에 나타나며 다시 되돌릴 수 있습니다. 제외 사유를 고르면 그 사유로 빠진 사진만 '제외' 칸에 보입니다(사진에 마우스를 올리면 사유 표시). 학습은 dataset/inat_aquarium에 남아 있는 사진만 씁니다."}
 :{top:'frames',del:'선택한 frames 사진 삭제',add:'선택한 제외 사진 frames로 이동',back:'frames로 이동',all:'전체 날짜'};
function tile(p){const i=document.createElement('img');i.loading='lazy';i.src='/thumb?p='+encodeURIComponent(p);i.dataset.p=p;
 i.dataset.d=dateOf(p);i.title=INAT&&i.dataset.d!=='*'?`${p} — ${WHY[i.dataset.d]||i.dataset.d}`:p;i.hidden=hid(i.dataset.d);i.draggable=false;return i}
function mark(i,on){on?sel.add(i.dataset.p):sel.delete(i.dataset.p);i.classList.toggle('sel',on)}
// drag: rectangle inside one grid; starting on a selected photo deselects, otherwise selects
const box=document.getElementById('box');let drag=null,last=null;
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
const nav=document.getElementById('nav'), links=new Map();
for(const s of D.species){const sec=document.createElement('section');sec.dataset.name=s.name.toLowerCase();sec.id='sp-'+s.name;
 const a=document.createElement('a');a.href='#'+sec.id;a.title=s.name;a.innerHTML=`<span>${s.name}</span><span class="c">${s.frames.length} / ${s.rest.length}</span>`;nav.appendChild(a);links.set(sec,a);
 sec.innerHTML=`<h2>${s.name}${s.note?` <small style="color:var(--mut);font-weight:400">학습 클래스: ${s.note}</small>`:''}</h2><h3>${T.top} <span class="nf">${s.frames.length}</span></h3><div class="grid f"></div><h3>제외 <span class="nr">${s.rest.length}</span></h3><div class="grid r"></div>`;
 const f=sec.querySelector('.f'), r=sec.querySelector('.r');s.frames.forEach(p=>f.appendChild(tile(p)));s.rest.forEach(p=>r.appendChild(tile(p)));root.appendChild(sec)}
function picked(cls){return [...sel].filter(p=>{const e=document.querySelector(`img[data-p="${CSS.escape(p)}"]`);return e&&e.parentElement.classList.contains(cls)})}
function count(){document.getElementById('bdel').textContent=`${T.del} (${picked('f').length})`;
 document.getElementById('badd').textContent=`${T.add} (${picked('r').length})`}
function renum(sec){const f=sec.querySelectorAll('.f img:not([hidden])').length,r=sec.querySelectorAll('.r img:not([hidden])').length;
 sec.querySelector('.nf').textContent=f;sec.querySelector('.nr').textContent=r;links.get(sec).querySelector('.c').textContent=`${f} / ${r}`}
// highlight the species at the top of the viewport
const io=new IntersectionObserver(es=>{for(const e of es)if(e.isIntersecting){for(const a of links.values())a.classList.remove('on');
 const a=links.get(e.target);a.classList.add('on');a.scrollIntoView({block:'nearest'})}},{rootMargin:'-60px 0px -90% 0px'});
for(const s of links.keys())io.observe(s);
async function run(kind){const ps=picked(kind==='delete'?'f':'r');if(!ps.length)return;
 const res=await fetch('/apply',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({[kind]:ps})}).then(r=>r.json());
 for(const [o,n] of Object.entries(res.moved)){const e=document.querySelector(`img[data-p="${CSS.escape(o)}"]`);sel.delete(o);if(!e)continue;
  const sec=e.closest('section'), to=sec.querySelector(kind==='delete'?'.r':'.f');const t=tile(n);to.prepend(t);e.remove();renum(sec)}
 summary();
 document.getElementById('msg').textContent=`${Object.keys(res.moved).length}장 ${kind==='delete'?'삭제':T.back}`+(res.errors.length?` · 오류 ${res.errors.length}: ${res.errors.slice(0,3).join(', ')}`:'');count()}
document.getElementById('bdel').onclick=()=>run('delete');document.getElementById('badd').onclick=()=>run('restore');
// date selector: species of the session's videos plus species that have a photo from it
const byDate=new Map(Object.entries(D.filmed).map(([d,v])=>[d,new Set(v)]));
for(const s of D.species)for(const p of [...s.frames,...s.rest]){const d=dateOf(p);if(d==='*')continue;if(!byDate.has(d))byDate.set(d,new Set());byDate.get(d).add(s.name)}
const dateSel=document.getElementById('date'),qIn=document.getElementById('q'),setSel=document.getElementById('set');
const dateName=d=>INAT?(WHY[d]||d):d==='ss'?'스크린샷':`20${d.slice(0,2)}-${d.slice(2,4)}-${d.slice(4)}`;
setSel.value=D.set;setSel.onchange=()=>{location.href=setSel.value==='inat'?'?set=inat':location.pathname};
if(INAT){document.getElementById('help').textContent=T.help;dateSel.setAttribute('aria-label','제외 사유');document.title='iNat Review'}
dateSel.add(new Option(`${T.all} (${D.species.length}종)`,''));
for(const d of [...byDate.keys()].sort())dateSel.add(new Option(`${dateName(d)} (${byDate.get(d).size}종)`,d));
function summary(){let f=0,r=0,n=0;for(const s of root.children){if(s.style.display==='none')continue;n++;f+=+s.querySelector('.nf').textContent;r+=+s.querySelector('.nr').textContent}
 document.getElementById('info').textContent=`${n}종 · ${T.top} ${f} · 제외 ${r}`}
function applyFilter(){const q=qIn.value.toLowerCase(),names=cur?byDate.get(cur):null;
 for(const s of root.children){const d=s.dataset.name.includes(q)&&(!names||names.has(s.id.slice(3)))?'':'none';s.style.display=d;links.get(s).style.display=d}
 summary()}
function setDate(d){cur=d;for(const i of root.querySelectorAll('img')){i.hidden=hid(i.dataset.d);if(i.hidden&&i.classList.contains('sel'))mark(i,false)}
 for(const s of root.children)renum(s);applyFilter();count()}
dateSel.onchange=()=>{setDate(dateSel.value);const u=new URLSearchParams(INAT?{set:'inat'}:{});if(cur)u.set('date',cur);
 history.replaceState(null,'',u.size?'?'+u:location.pathname);scrollTo(0,0)};
qIn.oninput=applyFilter;
const d0=new URLSearchParams(location.search).get('date');if(d0&&byDate.has(d0)){dateSel.value=d0;setDate(d0)}else{applyFilter();count()}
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

        def do_GET(self):
            u = urlparse(self.path)
            if u.path == "/":
                with LOCK:
                    inat = parse_qs(u.query).get("set") == ["inat"]
                    data = json.dumps(listing_inat() if inat else listing(), ensure_ascii=False)
                self.send(200, PAGE.replace("__DATA__", data).encode("utf-8"), "text/html; charset=utf-8")
            elif u.path == "/thumb":
                try:
                    self.send(200, thumb(parse_qs(u.query)["p"][0]), "image/jpeg")
                except Exception:
                    self.send(404, b"", "text/plain")
            else:
                self.send(404, b"", "text/plain")

        def do_POST(self):
            if self.path != "/apply":
                return self.send(404, b"", "text/plain")
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            with LOCK:
                res = apply(man, body.get("delete", []), body.get("restore", []))
            print(f"{len(res['moved'])} moved, {len(res['errors'])} errors", flush=True)
            self.send(200, json.dumps(res, ensure_ascii=False).encode("utf-8"), "application/json")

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
