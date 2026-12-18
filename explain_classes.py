"""
Which image patterns drive each class of the crop classifier (Zeiler & Fergus style panels, for a ViT).

Per class: the 9 training crops with the highest class score (spread over groups = videos / aquariums), and for each
an occlusion map: a 3x3-patch (42 px) window filled with the letterbox color slides over the 16x16 patch grid;
relevance = drop of log p/(1-p) of the class, averaged over the windows that cover the patch.
Only the crop head (head.pt) is explained, not the photo head. Crops are training images.

Check (deletion): the 20% most relevant patches are replaced by the BLURRED image (a different fill than the one
that made the map) and the score drop is compared with 20% random patches and the 20% least relevant ones.

Usage:   python explain_classes.py [--species "Amphiprion ocellaris" ...]
Outputs: output/class_patterns/{index.html, summary.csv, panels/*.jpg}
"""

import argparse
import html
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as nnf
from PIL import Image, ImageFilter

import fish_crop as F
from backbones import IMAGENET_MEAN, IMAGENET_STD, load_backbone

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "output" / "class_patterns"
CLS = ROOT / "output" / "classifier" / "dinov2_vits14_crop"
WORK = ROOT / "output" / "classifier_crops"
GRID, P, WIN, N = 16, 14, 3, 9
TILE, GAP = 160, 4


def log_odds(logits):
    """logits [..., C] -> log p/(1-p) of every class, exact: logit - logsumexp(other logits)."""
    n = logits.shape[-1]
    out = torch.empty_like(logits)
    for c in range(n):
        rest = torch.cat([logits[..., :c], logits[..., c + 1:]], -1)
        out[..., c] = logits[..., c] - rest.logsumexp(-1)
    return out


def pick(idx, score, groups):
    """Best crop of every group first, then the second best of every group, ..."""
    order = idx[np.argsort(-score[idx])]
    seen, ranked = {}, []
    for pos, i in enumerate(order):
        k = seen[groups[i]] = seen.get(groups[i], -1) + 1
        ranked.append((k, pos, i))
    return [i for _, _, i in sorted(ranked)[:N]]


def content_rect(w, h):
    s = F.CLS_SIZE / max(w, h)
    nw, nh = round(w * s), round(h * s)
    left, top = (F.CLS_SIZE - nw) // 2, (F.CLS_SIZE - nh) // 2
    return s, left, top, nw, nh


def rect_cover(x0, y0, x1, y1):
    """Fraction of every patch covered by a pixel rectangle."""
    e = np.arange(GRID) * P
    cx = np.clip(np.minimum(e + P, x1) - np.maximum(e, x0), 0, P) / P
    cy = np.clip(np.minimum(e + P, y1) - np.maximum(e, y0), 0, P) / P
    return np.outer(cy, cx)


def korean_names():
    """species -> Korean name, synced from species.csv by sync_species_names.py"""
    d = ROOT / "dataset" / "coex_aquarium"
    t = pd.concat([pd.read_csv(d / f, dtype=str, keep_default_na=False) for f in ("video_labels.csv", "species_info.csv")])
    return dict(zip(t["species"], t["korean_name"]))


def write_html(s):
    e = html.escape
    cards = "".join(
        f'<article data-k="{e((r.species + " " + r.korean + " " + r.family).lower())}"><h2>{e(r.korean or r.species)} '
        f'<i>{e(r.species)}</i></h2><p>{e(r.family)} · 학습 {r.crops}장 · 촬영 그룹 {r.groups}개'
        f'{" · <b>그룹 1개: 배경 의존 여부를 구분할 수 없음</b>" if r.groups == 1 else ""} · 점수 하락: 중요 20% '
        f'{r.drop_top:.2f} / 무작위 {r.drop_random:.2f} / 비중요 {r.drop_least:.2f}</p>'
        f'<img loading="lazy" width="1000" height="492" src="{e(r.panel)}"></article>' for r in s.itertuples())
    page = """<!doctype html><html lang="ko"><meta charset="utf-8">
<meta name="viewport" content="width=device-width"><title>어종별 반응 패턴</title>
<style>body{font:15px/1.5 system-ui;margin:24px auto;max-width:1060px;padding:0 16px}
article{margin:28px 0;border-top:1px solid #ccc}h2{font-size:18px;margin:10px 0 0}i{font-weight:400;color:#555}
p{margin:2px 0 8px;color:#444}img{max-width:100%;height:auto}input{font:inherit;padding:6px 10px;width:320px}</style>
<h1>어종별 반응 패턴</h1><p>왼쪽: 가렸을 때 해당 어종 점수가 떨어지는 영역만 표시(회색 = 영향 적음). 오른쪽: 같은 위치의 원본.
이미지는 학습 데이터 중 점수 상위이며, 왼쪽의 강도는 이미지마다 따로 정규화했습니다.
점수는 crop 헤드의 log-odds이고, 점수 하락은 해당 패치를 흐리게 바꿔 측정했습니다.</p>
<input id="q" placeholder="한글명·학명·과 검색">@@CARDS@@
<script>q.oninput=()=>document.querySelectorAll("article").forEach(a=>
a.hidden=!a.dataset.k.includes(q.value.trim().toLowerCase()))</script></html>"""
    (OUT / "index.html").write_text(page.replace("@@CARDS@@", cards), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--species", nargs="*")
    a = ap.parse_args()
    (OUT / "panels").mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    df = pd.read_csv(WORK / "samples.csv", low_memory=False)
    emb = np.load(WORK / "views.npy")[:, 0].astype(np.float32)
    have = np.array([(ROOT / p).exists() for p in df["crop_path"]])
    if not have.all():  # crops removed by hand since the head was trained
        print(f"samples.csv: {int((~have).sum())} of {len(df)} crops are no longer on the disk, skipped", flush=True)
        df, emb = df[have].reset_index(drop=True), emb[have]
    labels = json.loads((CLS / "labels.json").read_text(encoding="utf-8"))
    sd = torch.load(CLS / "head.pt", map_location=dev, weights_only=True)
    W, B = sd["weight"], sd["bias"]
    bb = load_backbone("dinov2_vits14", dev)
    mean = torch.tensor(IMAGENET_MEAN, device=dev).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=dev).view(3, 1, 1)

    @torch.inference_mode()
    def logits_of(x):
        out = []
        for b in x.split(256):
            with torch.autocast(dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
                e = bb.model((b - mean) / std)
            out.append(nnf.normalize(e.float(), dim=1) @ W.T + B)
        return torch.cat(out)

    def odds(logits, c):
        rest = torch.cat([logits[:, :c], logits[:, c + 1:]], 1)
        return logits[:, c] - rest.logsumexp(1)

    def up(m):
        return m.repeat_interleave(P, -1).repeat_interleave(P, -2)

    wins = torch.zeros(GRID * GRID, GRID, GRID, device=dev)
    for k in range(GRID * GRID):
        r, c = divmod(k, GRID)
        wins[k, max(0, r - WIN // 2):r + WIN // 2 + 1, max(0, c - WIN // 2):c + WIN // 2 + 1] = 1
    win_px = up(wins)[:, None]
    fill = torch.tensor(F.MEAN_RGB, device=dev).float().view(1, 3, 1, 1) / 255
    names = korean_names()
    all_lo = log_odds(torch.from_numpy(emb).to(dev) @ W.T + B).cpu().numpy()
    sp, groups = df["species"].to_numpy(), df["group"].to_numpy()
    rng = np.random.default_rng(42)
    rows = []
    for lab in labels:
        name, c = lab["species"], lab["index"]
        if a.species and name not in a.species:
            continue
        chosen = pick(np.flatnonzero(sp == name), all_lo[:, c], groups)
        panel = Image.new("RGB", (2 * 3 * (TILE + GAP) + 16, 3 * (TILE + GAP)), (255, 255, 255))
        res = []
        for j, i in enumerate(chosen):
            r = df.loc[i]
            src = F.load_rgb(ROOT / r.crop_path)
            box = [r.cx0, r.cy0, r.cx1, r.cy1]
            im = F.classifier_input(src, box)
            x = torch.from_numpy(F.to_array(im)).to(dev)[None]
            lg = logits_of(x)
            base = odds(lg, c)
            s = odds(logits_of(x * (1 - win_px) + fill * win_px), c)
            rel = (((base - s).view(-1, 1, 1) * wins).sum(0) / wins.sum(0)).cpu().numpy()
            # image content (no letterbox bars) and detector box on the patch grid
            q = F.expand_box(box, *src.size)
            qx, qy = int(q[0]), int(q[1])
            sc, l, t, nw, nh = content_rect(int(np.ceil(q[2])) - qx, int(np.ceil(q[3])) - qy)
            cont = rect_cover(l, t, l + nw, t + nh)
            inbox = rect_cover((box[0] - qx) * sc + l, (box[1] - qy) * sc + t,
                               (box[2] - qx) * sc + l, (box[3] - qy) * sc + t)
            pos = np.clip(rel, 0, None) * cont
            valid = np.flatnonzero(cont.ravel() > 0.5)
            k = max(1, round(0.2 * len(valid)))
            order = valid[np.argsort(-rel.ravel()[valid])]
            blur = torch.from_numpy(F.to_array(im.filter(ImageFilter.GaussianBlur(12)))).to(dev)[None]
            sets = [order[:k], order[-k:]] + [rng.choice(valid, k, replace=False) for _ in range(5)]
            mm = torch.zeros(len(sets), GRID * GRID, device=dev)
            for n_, st in enumerate(sets):
                mm[n_, torch.as_tensor(st, device=dev)] = 1
            mm = up(mm.view(-1, GRID, GRID))[:, None]
            d = (base - odds(logits_of(x * (1 - mm) + blur * mm), c)).cpu().numpy()
            res.append(dict(lo=base.item(), pred=lg.argmax().item(), top=d[0], least=d[1], rand=d[2:].mean(),
                            share=(pos * inbox).sum() / max(pos.sum(), 1e-9),
                            area=(cont * inbox).sum() / cont.sum()))
            # left: gray except where the class score depends on it; right: the classifier input itself
            hm = nnf.interpolate(torch.from_numpy(pos)[None, None].float(), size=(TILE, TILE), mode="bicubic",
                                 align_corners=False)[0, 0].numpy()
            al = np.clip(hm / max(np.quantile(pos[cont > 0.5], 0.95), 1e-6), 0, 1)[..., None]
            small = im.resize((TILE, TILE), Image.BICUBIC)
            rgb = np.asarray(small, np.float32)
            gx, gy = (j % 3) * (TILE + GAP), (j // 3) * (TILE + GAP)
            panel.paste(Image.fromarray((rgb * al + 128 * (1 - al)).astype(np.uint8)), (gx, gy))
            panel.paste(small, (3 * (TILE + GAP) + 16 + gx, gy))
        f = f"panels/{c:03d}_{name.replace(' ', '_').replace('/', '_')}.jpg"
        panel.save(OUT / f, quality=88)
        z = pd.DataFrame(res)
        rows.append(dict(index=c, species=name, korean=names.get(name, ""), family=lab["family"],
                         crops=lab["train_crops"], groups=int(df.loc[sp == name, "group"].nunique()),
                         scene=bool(df.loc[chosen, "scene"].astype(bool).any()), shown=len(chosen),
                         correct=int((z.pred == c).sum()), drop_top=z.top.mean(), drop_random=z["rand"].mean(),
                         drop_least=z.least.mean(), img_top_gt_random=int((z.top > z["rand"]).sum()),
                         in_box=z.share.mean(), box_area=z.area.mean(), panel=f))
        print(c, name, f"top {z.top.mean():.2f} rand {z['rand'].mean():.2f} least {z.least.mean():.2f}", flush=True)
    s = pd.DataFrame(rows)
    s.round(3).to_csv(OUT / "summary.csv", index=False, encoding="utf-8-sig")
    write_html(s)
    print(f"\n{len(s)} classes | shown crops {s.shown.sum()}, predicted correctly {s.correct.sum()}, "
          f"images top>random {s.img_top_gt_random.sum()}")
    print(s[["drop_top", "drop_random", "drop_least", "in_box", "box_area"]].mean().round(3).to_string())
    print("classes top>random:", int((s.drop_top > s.drop_random).sum()), "| single group:", int((s.groups == 1).sum()),
          "| scene:", int(s.scene.sum()), "| no korean name:", int((s.korean == "").sum()))
    print(s.sort_values("drop_top")[["species", "drop_top", "drop_random", "groups", "shown"]].head(12).to_string())


if __name__ == "__main__":
    main()
