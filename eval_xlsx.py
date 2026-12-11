"""
Score the exported ONNX pipeline (output/onnx/fish_lens, the same models fish_api.py serves) on a validation workbook
with embedded photos: one row per photo, the photo anchored in column B, the scientific name in column C, the Korean
name in column D. Writes a copy of the workbook with column F = top-1 correct (o/x) and column G = top-5 correct
(o/x), plus a CSV with every row's top-5 predictions.

A prediction is correct when its scientific name (after species_alias.csv) or its Korean name (spaces ignored)
matches the row. Rows without a photo get '이미지없음'; rows with several photos count as correct if any photo is.

Usage:
    python eval_xlsx.py                                   # 씨라이프_코엑스제공_생물사진목록.xlsx
    python eval_xlsx.py --xlsx other.xlsx --out output/other_평가.xlsx
"""

import argparse
import csv
import io
from collections import defaultdict
from pathlib import Path

import openpyxl
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parent


def norm(s) -> str:
    return " ".join(str(s or "").split()).lower()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--xlsx", type=Path, default=ROOT / "씨라이프_코엑스제공_생물사진목록.xlsx")
    ap.add_argument("--out", type=Path, help="scored workbook (default: output/<name>_평가.xlsx)")
    ap.add_argument("--image-col", type=int, default=2)
    ap.add_argument("--sci-col", type=int, default=3)
    ap.add_argument("--ko-col", type=int, default=4)
    a = ap.parse_args()
    out = a.out or ROOT / "output" / f"{a.xlsx.stem}_평가.xlsx"
    detail = out.with_name(out.stem.replace("_평가", "") + "_검증_상세.csv")

    import fish_api as A  # loads the ONNX sessions

    alias = {}
    with open(ROOT / "dataset/coex_aquarium/species_alias.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            alias[norm(r["alias"])] = norm(r["species"])
    canon = lambda s: alias.get(norm(s), norm(s))
    label_sci = [canon(l["species"]) for l in A.LABELS]
    label_ko = [norm(l.get("korean_name")).replace(" ", "") for l in A.LABELS]

    # openpyxl closes the image buffers once a workbook is saved: read the bytes from one copy, write another
    imgs = defaultdict(list)
    for im in openpyxl.load_workbook(a.xlsx).worksheets[0]._images:
        anchor = im.anchor._from
        if anchor.col == a.image_col - 1:
            imgs[anchor.row + 1].append(im._data())
    wb = openpyxl.load_workbook(a.xlsx)
    ws = wb.worksheets[0]
    ws.cell(1, 6, "top1 정답")
    ws.cell(1, 7, "top5 정답")

    rows, n = [], defaultdict(int)
    for row in range(2, ws.max_row + 1):
        sci, ko = ws.cell(row, a.sci_col).value, ws.cell(row, a.ko_col).value
        if not sci and not ko:
            continue
        gt_sci, gt_ko = canon(sci), norm(ko).replace(" ", "")
        in_classes = gt_sci in label_sci or (gt_ko and gt_ko in label_ko)
        if not imgs[row]:
            ws.cell(row, 6, "이미지없음")
            n["noimg"] += 1
            rows.append([row, sci, ko, in_classes, "", "", 0, "no image"])
            continue
        r1 = r5 = False
        top = probs = None
        for data in imgs[row]:
            with Image.open(io.BytesIO(data)) as pi:
                img = ImageOps.exif_transpose(pi).convert("RGB")
            _, _, probs = A.predict(img)
            top = probs.argsort()[::-1][:5]
            hit = [label_sci[i] == gt_sci or (gt_ko and label_ko[i] == gt_ko) for i in top]
            r1 |= hit[0]
            r5 |= any(hit)
        ws.cell(row, 6, "o" if r1 else "x")
        ws.cell(row, 7, "o" if r5 else "x")
        n["eval"] += 1
        n["top1"] += r1
        n["top5"] += r5
        n["in"] += bool(in_classes)
        n["top1_in"] += r1 and bool(in_classes)
        n["top5_in"] += r5 and bool(in_classes)
        rows.append([row, sci, ko, in_classes, "o" if r1 else "x", "o" if r5 else "x", len(imgs[row]),
                     " | ".join(f"{A.LABELS[i]['species']}({A.LABELS[i].get('korean_name', '')}) {probs[i]:.2f}" for i in top)])

    out.parent.mkdir(parents=True, exist_ok=True)
    wb.save(out)
    with open(detail, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["row", "학명", "한국명", "학습클래스포함", "top1", "top5", "이미지수", "예측top5"])
        w.writerows(rows)
    print(f"top1 {n['top1']}/{n['eval']} = {n['top1'] / max(1, n['eval']):.3f}, "
          f"top5 {n['top5']}/{n['eval']} = {n['top5'] / max(1, n['eval']):.3f}, no image: {n['noimg']}")
    if n["in"]:
        print(f"species the model knows ({n['in']} rows): top1 {n['top1_in'] / n['in']:.3f}, top5 {n['top5_in'] / n['in']:.3f}")
    print(f"saved {out}\n      {detail}")


if __name__ == "__main__":
    main()
