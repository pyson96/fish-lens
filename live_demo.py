"""
Live camera / photo test page that answers exactly like the API: every photo goes through fish_api.predict_species
(the ONNX models of output/onnx/fish_lens, main box, crop + whole photo averaged, top-5). Uploaded photos are sent as
the original file bytes, not re-encoded, because JPEG compression alone can change a close top-1. The "업로드" menu
can instead compress the photo in the browser first (EXIF rotation applied, longer side shrunk, JPEG at the chosen
quality), the way a phone app would before sending to the server, so the two results can be compared on one photo.
    "모든 물고기 박스" -> every detected fish with the crop head's top-1, on the GPU (output/detector/dinov2_vits14_336 +
                  output/classifier/dinov2_vits14_crop); faster, but NOT what the API and the app answer
The models are loaded at start: restart this and the API after export_onnx.py.
A photo can also be uploaded, pasted (Ctrl+V) or dropped on the page instead of the camera.
Names: output/onnx/fish_lens/labels.json, as in the API.

Other devices on the local network: http://<this PC's IP>:8766 works for photos, but browsers allow the camera only
on https (or localhost), so the page is also served on https://<IP>:8767 with a self-signed certificate
(output/live_demo/, made with openssl; the browser warns once -> "Advanced" -> proceed).

Usage:
    python live_demo.py            # http://localhost:8766, https://<IP>:8767
"""

import argparse
import io
import json
import shutil
import ssl
import subprocess
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import torch
from fastapi import HTTPException, UploadFile
from PIL import Image, ImageOps, UnidentifiedImageError

import fish_api
import fish_crop as F
from predict import DEFAULT_CLASSIFIER, Detector, embed, load_classifier

ROOT = Path(__file__).resolve().parent
LOCK = threading.Lock()
CERT_DIR = ROOT / "output" / "live_demo"
OPENSSL = ["C:/Program Files/Git/usr/bin/openssl.exe", "C:/Program Files/Git/mingw64/bin/openssl.exe"]


def lan_ips() -> list[str]:
    import socket
    return sorted({i[4][0] for i in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET)} - {"127.0.0.1"})


def certificate(ips) -> tuple[Path, Path] | None:
    """Self-signed certificate for localhost and this PC's addresses (made again when an address changes)."""
    cert, key, names = CERT_DIR / "cert.pem", CERT_DIR / "key.pem", CERT_DIR / "names.txt"
    want = ",".join(["DNS:localhost", "IP:127.0.0.1"] + [f"IP:{ip}" for ip in ips])
    if cert.exists() and names.exists() and names.read_text() == want:
        return cert, key
    exe = shutil.which("openssl") or next((p for p in OPENSSL if Path(p).exists()), None)
    if exe is None:
        return None
    CERT_DIR.mkdir(parents=True, exist_ok=True)
    r = subprocess.run([exe, "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-days", "825", "-subj", "/CN=fish-lens",
                        "-keyout", str(key), "-out", str(cert), "-addext", f"subjectAltName={want}"], capture_output=True)
    if r.returncode != 0:
        print("openssl failed:", r.stderr.decode(errors="replace")[-300:], flush=True)
        return None
    names.write_text(want)
    return cert, key


def api_predict(data: bytes) -> dict:
    """The API's own endpoint function, called in-process."""
    r = fish_api.predict_species(image=UploadFile(io.BytesIO(data), filename="photo"), top_k=5)
    top = [dict(species=t.scientific_name, name=t.korean_name, p=t.confidence) for t in r.top5]
    fish = [dict(box=r.detection.box, det=r.detection.score, **top[0])] if r.detection.found else []
    return dict(fish=fish, top5=top, size=r.image_size)


class Model:  # only for the "all fish boxes" mode
    def __init__(self, device):
        from train_crop_classifier import NORM
        self.norm, self.device = NORM, device
        self.bb, self.head, self.labels = load_classifier(DEFAULT_CLASSIFIER, device)
        self.detector = Detector(self.bb.model, device)
        names = {l["species"]: fish_api._names(l)["korean_name"] for l in fish_api.LABELS}
        self.names = [names.get(l["species"]) or l.get("common_name") or "" for l in self.labels]

    @torch.inference_mode()
    def __call__(self, img: Image.Image):
        _, boxes, scores = self.detector(img)
        out = []
        if len(boxes):
            x = torch.stack([self.norm(F.classifier_input(img, b)) for b in boxes])
            prob = torch.softmax(self.head(embed(self.bb, x, self.device)), dim=1)
            p, i = prob.max(dim=1)
            for b, s, pi, ii in zip(boxes.tolist(), scores.tolist(), p.tolist(), i.tolist()):
                out.append(dict(box=[round(v, 1) for v in b], det=round(s, 3), p=round(pi, 3),
                                species=self.labels[ii]["species"], name=self.names[ii]))
        return out


PAGE = """<!doctype html><html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Fish Lens Live</title><style>
:root{--bg:#111214;--fg:#ececf0;--mut:#9a9aa2;--line:#33333a;--box:#22d3a6}
body{background:var(--bg);color:var(--fg);font:14px/1.4 system-ui,sans-serif;margin:0;padding:12px 16px}
header{display:flex;gap:10px;flex-wrap:wrap;align-items:center;margin-bottom:10px}
select,button{font:inherit;padding:6px 10px;border-radius:6px;border:1px solid var(--line);background:#1c1d21;color:var(--fg)}
button{cursor:pointer} #stat{color:var(--mut);font-variant-numeric:tabular-nums}
#wrap{position:relative;display:inline-block;max-width:100%} video,#im{display:block;max-width:100%;max-height:calc(100vh - 80px);background:#000}
body.drop{outline:3px dashed #22d3a6;outline-offset:-8px} #list{color:var(--mut);margin:8px 0 0;padding-left:22px} #list b{color:var(--fg)}
[hidden]{display:none!important}
canvas{position:absolute;left:0;top:0;width:100%;height:100%;pointer-events:none}
</style></head><body>
<header><b>Fish Lens Live</b><select id="cam" aria-label="카메라"></select><button id="go">시작</button>
<button id="up">사진 업로드</button><input type="file" id="file" accept="image/*" hidden>
<label>업로드 <select id="cmp" aria-label="업로드 사진 압축"><option value="">원본 그대로</option><option value="2048,0.9">압축 2048px · JPEG 90</option>
<option value="1280,0.85">압축 1280px · JPEG 85</option><option value="960,0.85">압축 960px · JPEG 85</option><option value="640,0.8">압축 640px · JPEG 80</option></select></label>
<label><input type="checkbox" id="all"> 모든 물고기 박스 (API와 다른 방식)</label><span id="stat">카메라를 고르고 시작을 누르거나, 사진을 업로드·붙여넣기(Ctrl+V)·끌어다 놓으세요</span></header>
<div id="wrap"><video id="v" autoplay muted playsinline></video><img id="im" alt="업로드한 사진" hidden><canvas id="c"></canvas></div>
<ol id="list"></ol>
<script>
const v=document.getElementById('v'),c=document.getElementById('c'),ctx=c.getContext('2d'),cam=document.getElementById('cam'),stat=document.getElementById('stat');
const grab=document.createElement('canvas'),MAX=960;let running=false,stream=null;
async function listCams(){const ds=(await navigator.mediaDevices.enumerateDevices()).filter(d=>d.kind==='videoinput');
 const cur=cam.value;cam.innerHTML='';ds.forEach((d,i)=>cam.add(new Option(d.label||`카메라 ${i+1}`,d.deviceId)));if(cur)cam.value=cur}
// some cameras refuse a requested size or format ("Could not start video source"): fall back to simpler requests
async function open(){if(stream){stream.getTracks().forEach(t=>t.stop());stream=null;v.srcObject=null;await new Promise(r=>setTimeout(r,300))}
 const id=cam.value?{deviceId:{exact:cam.value}}:{};let last;
 for(const c of [{...id,width:{ideal:1280},height:{ideal:720}},{...id},true]){
  try{stream=await navigator.mediaDevices.getUserMedia({video:c});break}catch(e){last=e;console.warn('camera',c,e)}}
 if(!stream)throw last;v.srcObject=stream;await v.play();await listCams()}
function draw(fish,sw,W=v.videoWidth,H=v.videoHeight){c.width=W;c.height=H;ctx.clearRect(0,0,c.width,c.height);const k=c.width/sw,fs=Math.max(14,c.width/50);
 ctx.font=`600 ${fs}px system-ui,sans-serif`;ctx.lineWidth=Math.max(2,c.width/400);
 for(const f of fish){const [x0,y0,x1,y1]=f.box.map(x=>x*k);ctx.strokeStyle='#22d3a6';ctx.strokeRect(x0,y0,x1-x0,y1-y0);
  const t=`${f.name||f.species} ${Math.round(f.p*100)}%`,tw=ctx.measureText(t).width+10,ty=y0-fs-6<0?y0:y0-fs-6;
  ctx.fillStyle='#22d3a6';ctx.fillRect(x0,ty,tw,fs+6);ctx.fillStyle='#000';ctx.fillText(t,x0+5,ty+fs)}}
async function loop(){while(running){if(!v.videoWidth){await new Promise(r=>setTimeout(r,100));continue}
 const s=Math.min(1,MAX/v.videoWidth);grab.width=Math.round(v.videoWidth*s);grab.height=Math.round(v.videoHeight*s);
 grab.getContext('2d').drawImage(v,0,0,grab.width,grab.height);const blob=await new Promise(r=>grab.toBlob(r,'image/jpeg',0.9));
 const t0=performance.now();
 try{const r=await fetch('/predict?all='+(document.getElementById('all').checked?1:0),{method:'POST',body:blob}).then(r=>r.json());
  if(!running)break;if(r.error)throw r.error;draw(r.fish,grab.width);showList(r);const ms=performance.now()-t0;
  stat.textContent=`물고기 ${r.fish.length} · 모델 ${r.ms}ms · 왕복 ${Math.round(ms)}ms (${(1000/ms).toFixed(1)} fps)`}
 catch(e){stat.textContent='오류: '+e;await new Promise(r=>setTimeout(r,1000))}}}
const go=document.getElementById('go'),im=document.getElementById('im'),list=document.getElementById('list');
function stopCam(){running=false;go.textContent='시작';if(stream){stream.getTracks().forEach(t=>t.stop());stream=null;v.srcObject=null}}
function showList(r){list.innerHTML='';for(const f of r.top5||[...r.fish].sort((a,b)=>b.p-a.p)){const li=document.createElement('li');
 li.innerHTML=`<b></b> ${f.species} · ${(f.p*100).toFixed(1)}%`+(r.top5?'':` (검출 ${Math.round(f.det*100)}%)`);li.firstChild.textContent=f.name||f.species;list.appendChild(li)}}
// photo: the original file is sent as it is, or compressed first (menu "업로드"); boxes are in the pixels of the
// EXIF-rotated photo that was sent (r.size), which keeps the original's aspect, so the overlay still lines up
const cmp=document.getElementById('cmp'),kb=n=>n>=1048576?(n/1048576).toFixed(1)+'MB':Math.round(n/1024)+'KB';
cmp.value=localStorage.getItem('cmp')??'';
async function compress(file){if(!cmp.value)return{blob:file,info:`원본 ${kb(file.size)}`};
 const [max,q]=cmp.value.split(',').map(Number),t=performance.now();
 const bm=await createImageBitmap(file,{imageOrientation:'from-image'}),s=Math.min(1,max/Math.max(bm.width,bm.height));
 const cv=document.createElement('canvas');cv.width=Math.round(bm.width*s);cv.height=Math.round(bm.height*s);
 const g=cv.getContext('2d');g.imageSmoothingQuality='high';g.drawImage(bm,0,0,cv.width,cv.height);bm.close();
 const blob=await new Promise(r=>cv.toBlob(r,'image/jpeg',q));
 return{blob,info:`압축 ${cv.width}×${cv.height} JPEG ${Math.round(q*100)} · ${kb(file.size)} → ${kb(blob.size)} (${Math.round(performance.now()-t)}ms)`}}
let last=null,seq=0;
async function photo(file){if(!file||!file.type.startsWith('image/'))return;stopCam();last=file;const n=++seq;
 im.src=URL.createObjectURL(file);im.hidden=false;v.hidden=true;c.width=c.width;list.innerHTML='';stat.textContent='판정 중…';
 let send;try{send=await compress(file)}catch(e){console.warn('compress',e);send={blob:file,info:`압축 실패 → 원본 ${kb(file.size)}`}}
 if(n!==seq)return;
 try{const t0=performance.now(),r=await fetch('/predict?all='+(document.getElementById('all').checked?1:0),{method:'POST',body:send.blob}).then(r=>r.json());
  if(n!==seq)return;if(r.error)throw r.error;draw(r.fish,r.size[0],...r.size);showList(r);
  stat.textContent=`물고기 ${r.fish.length} · 모델 ${r.ms}ms · 왕복 ${Math.round(performance.now()-t0)}ms · ${send.info}`+(r.fish.length?'':r.top5?' — 물고기를 찾지 못해 사진 전체로 판정했습니다':' — 검출된 물고기가 없습니다')}
 catch(e){if(n===seq)stat.textContent='오류: '+e}}
document.getElementById('all').onchange=()=>{if(!running&&!im.hidden&&last)photo(last)};
cmp.onchange=()=>{localStorage.setItem('cmp',cmp.value);if(!running&&!im.hidden&&last)photo(last)};
document.getElementById('up').onclick=()=>document.getElementById('file').click();
document.getElementById('file').onchange=e=>{photo(e.target.files[0]);e.target.value=''};
document.addEventListener('paste',e=>{const f=[...e.clipboardData.files].find(f=>f.type.startsWith('image/'));if(f){e.preventDefault();photo(f)}});
document.addEventListener('dragover',e=>{e.preventDefault();document.body.classList.add('drop')});
document.addEventListener('dragleave',e=>{if(!e.relatedTarget)document.body.classList.remove('drop')});
document.addEventListener('drop',e=>{e.preventDefault();document.body.classList.remove('drop');photo(e.dataTransfer.files[0])});
if(!window.isSecureContext)stat.textContent=`이 주소(http)에서는 브라우저가 카메라를 막습니다. 카메라는 https://${location.hostname}:8767 에서 쓰세요. 사진 업로드·붙여넣기는 여기서도 됩니다.`;
go.onclick=async e=>{if(running){stopCam();return}
 seq++;
 im.hidden=true;v.hidden=false;list.innerHTML='';
 try{await open()}catch(err){stat.textContent=`카메라를 열 수 없습니다 (${err.name}): ${err.message}`+(err.name==='NotReadableError'?' — 다른 프로그램(카카오톡 영상통화, 카메라 앱, 다른 브라우저 탭 등)이 카메라를 쓰고 있지 않은지 확인하세요':'');return}
 running=true;e.target.textContent='정지';loop()};
cam.onchange=()=>{if(running)open().catch(err=>stat.textContent='카메라를 열 수 없습니다: '+err.message)};
listCams();
</script></body></html>"""


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default="0.0.0.0", help="0.0.0.0: also reachable from the local network")
    ap.add_argument("--port", type=int, default=8766)
    ap.add_argument("--https-port", type=int, default=8767, help="0: no https server")
    ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = Model(device)
    print(f"{len(fish_api.LABELS)} classes, trained at {fish_api.PIPELINE.get('trained_at')}", flush=True)

    class H(BaseHTTPRequestHandler):
        def send(self, code, body: bytes, ctype):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path != "/":
                return self.send(404, b"", "text/plain")
            self.send(200, PAGE.encode("utf-8"), "text/html; charset=utf-8")

        def do_POST(self):
            if not self.path.startswith("/predict"):
                return self.send(404, b"", "text/plain")
            data = self.rfile.read(int(self.headers["Content-Length"]))
            t0 = time.perf_counter()
            try:
                with LOCK:
                    if "all=1" in self.path:
                        img = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")
                        res = dict(fish=model(img), size=list(img.size))
                    else:
                        res = api_predict(data)
            except HTTPException as e:
                res = dict(error=e.detail)
            except (UnidentifiedImageError, OSError):
                res = dict(error="이미지를 읽을 수 없습니다.")
            res["ms"] = round((time.perf_counter() - t0) * 1000)
            self.send(200, json.dumps(res, ensure_ascii=False).encode("utf-8"), "application/json")

        def log_message(self, *args):
            pass

    srv = ThreadingHTTPServer((a.host, a.port), H)
    url = f"http://localhost:{a.port}"
    ips = lan_ips() if a.host == "0.0.0.0" else []
    print(f"live page: {url}" + "".join(f"  http://{ip}:{a.port}" for ip in ips), flush=True)
    if a.https_port and (pair := certificate(ips)):
        tls = ThreadingHTTPServer((a.host, a.https_port), H)
        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        ctx.load_cert_chain(*map(str, pair))
        tls.socket = ctx.wrap_socket(tls.socket, server_side=True)
        threading.Thread(target=tls.serve_forever, daemon=True).start()
        print("camera from other devices (https):" + "".join(f"  https://{ip}:{a.https_port}" for ip in ips), flush=True)
    elif a.https_port:
        print("no openssl found: https (camera from other devices) is off", flush=True)
    print("(Ctrl+C to stop)", flush=True)
    if not a.no_browser:
        webbrowser.open(url)
    srv.serve_forever()


if __name__ == "__main__":
    main()
