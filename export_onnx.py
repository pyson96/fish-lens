"""
Export the on-device models to ONNX and verify them against PyTorch.

Default: the crop pipeline (output/onnx/fish_lens/)
    detector.onnx    RGB [1, 3, 336, 336] in [0, 1], the photo letterboxed (mean-color bars)
                     -> DINOv2 ViT-S/14 patch tokens -> CenterNet head -> boxes [1, 10, 4], scores [1, 10]
    classifier.onnx  RGB [1, 3, 224, 224] in [0, 1], fish_crop.classifier_input of the main box
                     -> DINOv2 ViT-S/14 -> L2 normalize -> linear head -> softmax [1, n_classes]
    *_int8.onnx      dynamic int8 weights (MatMul/Gemm)
    labels.json, pipeline.json (the exact steps the app must reproduce + verification numbers)
--legacy: the previous single full-photo model (output/onnx/dinov2_vits14/model.onnx, Resize 256 / CenterCrop 224)

Usage:
    python export_onnx.py
    python export_onnx.py --legacy
"""

import json
import time
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic
from PIL import Image

from backbones import IMAGENET_MEAN, IMAGENET_STD, load_backbone

ROOT = Path(__file__).resolve().parent
KEY = "dinov2_vits14"
SIZE, RESIZE = 224, 256
CLS_DIR = ROOT / "output" / "classifier" / KEY
OUT = ROOT / "output" / "onnx" / KEY
TEST_IMAGES = ["골든 트레발리.png", "자이언트 그루퍼.png", "목탁수구리.png", "폼파노.png"]
N_CHECK = 300  # dataset photos used for the PyTorch-vs-ONNX agreement check


class FishClassifier(torch.nn.Module):
    def __init__(self, backbone, head):
        super().__init__()
        self.backbone, self.head = backbone, head
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1))

    def forward(self, image):  # image: [B, 3, 224, 224], RGB in [0, 1]
        emb = self.backbone((image - self.mean) / self.std)
        emb = emb / emb.norm(dim=1, keepdim=True)
        return torch.softmax(self.head(emb), dim=1)


def freeze_pos_embed(model, size):
    """DINOv2 interpolates its 518-px position embedding at every call; fix it for the app's input size."""
    n = (size // model.patch_size) ** 2
    with torch.no_grad():
        pe = model.interpolate_pos_encoding(torch.zeros(1, n + 1, model.embed_dim), size, size).clone()
    model.register_buffer("pos_embed_fixed", pe)
    model.interpolate_pos_encoding = lambda x, w, h: model.pos_embed_fixed


def preprocess(path, resample=Image.BICUBIC):
    """Same as training: shorter side -> 256, center crop 224, scale to [0, 1]. Returns [3, 224, 224] float32."""
    with Image.open(path) as img:
        return preprocess_img(img.convert("RGB"), resample)


def preprocess_img(img, resample=Image.BICUBIC):
    if True:
        w, h = img.size
        s = RESIZE / min(w, h)
        img = img.resize((max(RESIZE, round(w * s)), max(RESIZE, round(h * s))), resample)
        w, h = img.size
        left, top = round((w - SIZE) / 2), round((h - SIZE) / 2)
        img = img.crop((left, top, left + SIZE, top + SIZE))
        return (np.asarray(img, dtype=np.float32) / 255.0).transpose(2, 0, 1)


def main_legacy():
    OUT.mkdir(parents=True, exist_ok=True)
    labels = json.loads((CLS_DIR / "labels.json").read_text(encoding="utf-8"))
    bb = load_backbone(KEY, torch.device("cpu"))
    head = torch.nn.Linear(bb.dim, len(labels))
    head.load_state_dict(torch.load(CLS_DIR / "head.pt", map_location="cpu"))
    freeze_pos_embed(bb.model, SIZE)
    model = FishClassifier(bb.model, head).eval()

    # 1) export
    dummy = torch.rand(1, 3, SIZE, SIZE)
    fp32 = OUT / "model.onnx"
    torch.onnx.export(model, (dummy,), str(fp32), input_names=["image"], output_names=["probs"],
                      opset_version=18, dynamo=True, external_data=False)
    onnx.checker.check_model(str(fp32))
    int8 = OUT / "model_int8.onnx"
    # The exporter's intermediate value_info conflicts with the quantizer's shape inference; it is only
    # metadata, so quantize from a copy without it.
    m = onnx.load(str(fp32))
    del m.graph.value_info[:]
    tmp = OUT / "_model_noinfo.onnx"
    onnx.save(m, str(tmp))
    # MatMul/Gemm only: ONNX Runtime's CPU provider has no ConvInteger kernel, and the patch-embedding conv
    # (the only conv, ~0.2M params) stays fp32.
    quantize_dynamic(str(tmp), str(int8), weight_type=QuantType.QInt8, op_types_to_quantize=["MatMul", "Gemm"])
    tmp.unlink()
    print(f"exported {fp32.name} ({fp32.stat().st_size / 1e6:.1f} MB), {int8.name} ({int8.stat().st_size / 1e6:.1f} MB)")

    # 2) verify against PyTorch
    sess32 = ort.InferenceSession(str(fp32), providers=["CPUExecutionProvider"])
    sess8 = ort.InferenceSession(str(int8), providers=["CPUExecutionProvider"])
    run = lambda s, x: s.run(None, {"image": x[None]})[0][0]
    rng = np.random.default_rng(0)
    pool = sorted(p for p in (ROOT / "dataset" / "inat_aquarium").glob("*/*.jpg") if p.stem.isdigit())  # iNat photos
    check = [ROOT / p for p in TEST_IMAGES] + [pool[i] for i in rng.choice(len(pool), N_CHECK, replace=False)]

    stats = {"max_abs_fp32": 0.0, "top1_fp32": 0, "top1_int8": 0, "top5_int8_contains_top1": 0,
             "top1_bilinear": 0}
    t32 = t8 = 0.0
    for p in check:
        x = preprocess(p)
        with torch.no_grad():
            ref = model(torch.from_numpy(x)[None])[0].numpy()
        t = time.perf_counter(); o32 = run(sess32, x); t32 += time.perf_counter() - t
        t = time.perf_counter(); o8 = run(sess8, x); t8 += time.perf_counter() - t
        ob = run(sess32, preprocess(p, Image.BILINEAR))
        stats["max_abs_fp32"] = max(stats["max_abs_fp32"], float(np.abs(o32 - ref).max()))
        stats["top1_fp32"] += int(o32.argmax() == ref.argmax())
        stats["top1_int8"] += int(o8.argmax() == ref.argmax())
        stats["top5_int8_contains_top1"] += int(ref.argmax() in np.argsort(-o8)[:5])
        stats["top1_bilinear"] += int(ob.argmax() == ref.argmax())
    n = len(check)
    print(f"\nagreement with PyTorch on {n} images (4 test photos + {N_CHECK} dataset photos):")
    print(f"  fp32 ONNX : max |prob diff| {stats['max_abs_fp32']:.2e}, top-1 agreement {stats['top1_fp32'] / n:.3f}")
    print(f"  int8 ONNX : top-1 agreement {stats['top1_int8'] / n:.3f}, "
          f"PyTorch top-1 within int8 top-5 {stats['top5_int8_contains_top1'] / n:.3f}")
    print(f"  bilinear resize instead of bicubic (fp32): top-1 agreement {stats['top1_bilinear'] / n:.3f}")
    print(f"  CPU latency per image (this PC, 1 thread pool default): fp32 {t32 / n * 1000:.0f} ms, "
          f"int8 {t8 / n * 1000:.0f} ms")

    print("\ntest photos (fp32 ONNX / int8 ONNX top-1):")
    for p in TEST_IMAGES:
        x = preprocess(ROOT / p)
        o32, o8 = run(sess32, x), run(sess8, x)
        f = lambda o: f"{labels[int(o.argmax())]['species']} {o.max():.1%}"
        print(f"  {p}: {f(o32)} | {f(o8)}")

    # 3) app files
    (OUT / "labels.json").write_text(json.dumps(
        [{"index": l["index"], "species": l["species"], "common_name": l["common_name"], "family": l["family"]}
         for l in labels], indent=2, ensure_ascii=False), encoding="utf-8")
    (OUT / "preprocess.json").write_text(json.dumps({
        "input_name": "image", "input_shape": [1, 3, SIZE, SIZE], "input_dtype": "float32",
        "input_layout": "NCHW, RGB channel order",
        "steps": [
            "decode image, apply EXIF orientation, convert to RGB",
            f"resize so the SHORTER side is {RESIZE} px, keep aspect ratio (bicubic; bilinear is close - see log)",
            f"center crop {SIZE}x{SIZE}",
            "pixel value / 255.0 -> [0, 1] (ImageNet mean/std normalization is INSIDE the model)",
        ],
        "output_name": "probs", "output_shape": [1, len(labels)],
        "output": "softmax probabilities; index -> labels.json",
        "verification": {k: (v / n if k != "max_abs_fp32" else v) for k, v in stats.items()},
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    for f in ("model.onnx", "model_int8.onnx", "labels.json", "preprocess.json"):
        print(f"saved {(OUT / f).relative_to(ROOT).as_posix()} ({(OUT / f).stat().st_size:,} bytes)")



# ----------------------------------------------------------------------------------------------- crop pipeline

PIPE_OUT = ROOT / "output" / "onnx" / "fish_lens"
CROP_CLS = "dinov2_vits14_crop"


class EnsembleClassifier(torch.nn.Module):
    """Two inputs through one backbone: the detector crop (crop head) and the whole photo (photo head);
    output = mean of the two softmaxes (eval_pipeline.py's best label-free strategy)."""

    def __init__(self, backbone, head, head_full):
        super().__init__()
        self.backbone, self.head, self.head_full = backbone, head, head_full
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1))

    def forward(self, crop, photo):  # each [1, 3, 224, 224], RGB in [0, 1]
        emb = self.backbone((torch.cat([crop, photo]) - self.mean) / self.std)
        emb = emb / emb.norm(dim=1, keepdim=True)
        return (torch.softmax(self.head(emb[:1]), dim=1) + torch.softmax(self.head_full(emb[1:]), dim=1)) / 2


def export(model, dummy, path, inputs, outputs):
    dummy = dummy if isinstance(dummy, tuple) else (dummy,)
    torch.onnx.export(model, dummy, str(path), input_names=inputs, output_names=outputs,
                      opset_version=18, dynamo=True, external_data=False)
    onnx.checker.check_model(str(path))
    m = onnx.load(str(path))
    del m.graph.value_info[:]  # see main_legacy: only metadata, conflicts with the quantizer's shape inference
    tmp = path.with_name("_noinfo.onnx")
    onnx.save(m, str(tmp))
    int8 = path.with_name(path.stem + "_int8.onnx")
    quantize_dynamic(str(tmp), str(int8), weight_type=QuantType.QInt8, op_types_to_quantize=["MatMul", "Gemm"])
    tmp.unlink()
    print(f"exported {path.name} ({path.stat().st_size / 1e6:.1f} MB), {int8.name} ({int8.stat().st_size / 1e6:.1f} MB)")
    return int8


def onnx_pipeline(det_sess, cls_sess, img, threshold):
    """What the app does, in numpy + onnxruntime: the reference implementation of pipeline.json."""
    import fish_crop as F
    lb, s, (ox, oy) = F.letterbox(img, F.DET_SIZE)
    boxes, scores = det_sess.run(None, {"image": F.to_array(lb)[None]})
    boxes, scores = boxes[0], scores[0]
    keep = scores >= threshold
    w, h = img.size
    boxes = np.clip((boxes[keep] - np.array([ox, oy, ox, oy])) / s, 0, [w, h, w, h])
    i = F.main_box_index(boxes, scores[keep], w, h)
    box = boxes[i] if i >= 0 else None
    probs = cls_sess.run(None, {"crop": F.to_array(F.classifier_input(img, box))[None],
                                "photo": preprocess_img(img)[None]})[0][0]
    return box, probs


def write_app_labels(labels):
    """labels.json for the app (same schema as the previous one): English / Korean names from the master list
    dataset/coex_aquarium/species.csv (sync_species_names.py), then video_labels.csv / species_info.csv, then the
    previous classifier's labels (iNat species). No Korean name -> the key is left out and the app shows the English name.
    korean_name_coex / common_name_coex / korean_name_busan / common_name_busan carry both aquariums' names (always filled)."""
    import pandas as pd
    from sync_species_names import master_names
    master = master_names()
    old = {l["species"]: l for l in json.loads((CLS_DIR / "labels.json").read_text(encoding="utf-8"))}
    vl = pd.concat([pd.read_csv(ROOT / "dataset" / "coex_aquarium" / f, dtype=str, keep_default_na=False)
                    for f in ("video_labels.csv", "species_info.csv")])
    vl = vl.drop_duplicates("species").set_index("species")
    out = []
    for l in labels:
        s = l["species"]
        o = {"index": l["index"], "species": s, "common_name": "", "family": l["family"]}
        if s in old:
            o["common_name"] = old[s]["common_name"]
            if old[s].get("korean_name"):
                o["korean_name"], o["korean_name_source"] = old[s]["korean_name"], old[s].get("korean_name_source", "")
        if s in vl.index:
            o["common_name"] = vl.at[s, "common_name"] or o["common_name"]
            if vl.at[s, "korean_name"] and vl.at[s, "korean_name"] != o.get("korean_name"):
                o["korean_name"], o["korean_name_source"] = vl.at[s, "korean_name"], "video_labels"
        if s in master.index:
            o["common_name"] = master.at[s, "common_name"] or o["common_name"]
            if master.at[s, "korean_name"]:
                o["korean_name"], o["korean_name_source"] = master.at[s, "korean_name"], "species_csv"
        o["common_name"] = o["common_name"] or s
        for k in ("korean_name_coex", "common_name_coex", "korean_name_busan", "common_name_busan"):
            v = master.at[s, k] if s in master.index else (vl.at[s, k] if s in vl.index and k in vl.columns else "")
            o[k] = v or o.get(k.replace("_coex", "").replace("_busan", ""), "") or o["common_name"]
        out.append(o)
    (PIPE_OUT / "labels.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    return out


def main_pipeline():
    import fish_crop as F
    from fish_detector import DetHead, FishDetector
    from predict import DETECTOR_DIR, Detector, load_classifier
    from train_crop_classifier import NORM
    from train_detector import iou

    PIPE_OUT.mkdir(parents=True, exist_ok=True)
    cpu = torch.device("cpu")
    thr = json.loads((DETECTOR_DIR / "config.json").read_text(encoding="utf-8"))["score_threshold"]

    # 1) export (separate backbone copies: each gets its position embedding frozen for its own input size)
    bb_det = load_backbone("dinov2_vits14", cpu)
    head = DetHead(bb_det.dim)
    head.load_state_dict(torch.load(DETECTOR_DIR / "head.pt", map_location="cpu"))
    freeze_pos_embed(bb_det.model, F.DET_SIZE)
    det = FishDetector(bb_det.model, head).eval()
    det_int8 = export(det, torch.rand(1, 3, F.DET_SIZE, F.DET_SIZE), PIPE_OUT / "detector.onnx", ["image"], ["boxes", "scores"])

    bb_cls, cls_head, labels = load_classifier(CROP_CLS, cpu)
    freeze_pos_embed(bb_cls.model, F.CLS_SIZE)
    cls = EnsembleClassifier(bb_cls.model, cls_head, cls_head.full).eval()
    dummy = (torch.rand(1, 3, F.CLS_SIZE, F.CLS_SIZE), torch.rand(1, 3, F.CLS_SIZE, F.CLS_SIZE))
    cls_int8 = export(cls, dummy, PIPE_OUT / "classifier.onnx", ["crop", "photo"], ["probs"])

    # 2) verify the whole pipeline: ONNX (numpy reference) vs PyTorch (predict.py's Detector + classifier)
    sess = lambda p: ort.InferenceSession(str(p), providers=["CPUExecutionProvider"])
    d32, c32, d8, c8 = sess(PIPE_OUT / "detector.onnx"), sess(PIPE_OUT / "classifier.onnx"), sess(det_int8), sess(cls_int8)
    bb_ref, head_ref, _ = load_classifier(CROP_CLS, cpu)
    detector_ref = Detector(bb_ref.model, cpu)
    rng = np.random.default_rng(0)
    pool = sorted(p for p in (ROOT / "dataset" / "inat_aquarium").glob("*/*.jpg") if p.stem.isdigit())  # iNat photos
    photos = sorted(p for d in ("coex_aquarium", "busan_aquarium")  # unlabeled aquarium photos (not signs)
                    for p in (ROOT / "dataset" / d / "videos").glob("*/*.jpg"))
    tests = [ROOT / p for p in TEST_IMAGES]
    check = tests + photos + [pool[i] for i in rng.choice(len(pool), N_CHECK, replace=False)]
    st = dict(iou32=[], iou8=[], presence32=0, top1_32=0, top1_8=0, max_abs32=0.0)
    t32 = t8 = 0.0
    examples = []
    for p in check:
        img = F.load_rgb(p)
        with torch.no_grad():
            rbox, _, _ = detector_ref(img)
            e = bb_ref.model(torch.stack([NORM(F.classifier_input(img, rbox)), bb_ref.transforms["crop"](img)])).float()
            e = e / e.norm(dim=1, keepdim=True)
            p_ref = ((torch.softmax(head_ref(e[:1]), 1) + torch.softmax(head_ref.full(e[1:]), 1)) / 2)[0].numpy()
        t = time.perf_counter(); b32, o32 = onnx_pipeline(d32, c32, img, thr); t32 += time.perf_counter() - t
        t = time.perf_counter(); b8, o8 = onnx_pipeline(d8, c8, img, thr); t8 += time.perf_counter() - t
        if rbox is not None and b32 is not None:
            st["iou32"].append(iou(rbox, b32))
        if rbox is not None and b8 is not None:
            st["iou8"].append(iou(rbox, b8))
        st["presence32"] += int((rbox is None) == (b32 is None))
        st["top1_32"] += int(o32.argmax() == p_ref.argmax())
        st["top1_8"] += int(o8.argmax() == p_ref.argmax())
        st["max_abs32"] = max(st["max_abs32"], float(np.abs(o32 - p_ref).max()))
        if p in tests or p in photos:
            examples.append(dict(image=p.name, box=None if b32 is None else [round(float(v)) for v in b32],
                                 fp32=f"{labels[int(o32.argmax())]['species']} {o32.max():.1%}",
                                 int8=f"{labels[int(o8.argmax())]['species']} {o8.max():.1%}",
                                 pytorch=f"{labels[int(p_ref.argmax())]['species']} {p_ref.max():.1%}"))
    n = len(check)
    ver = {"photos": n, "main_box_iou_fp32_median": float(np.median(st["iou32"])),
           "main_box_iou_fp32_min": float(np.min(st["iou32"])),
           "main_box_iou_int8_median": float(np.median(st["iou8"])),
           "box_presence_agreement_fp32": st["presence32"] / n,
           "top1_agreement_fp32": st["top1_32"] / n, "top1_agreement_int8": st["top1_8"] / n,
           "max_abs_prob_diff_fp32": st["max_abs32"],
           "cpu_ms_per_photo_fp32": t32 / n * 1000, "cpu_ms_per_photo_int8": t8 / n * 1000}
    print(f"\nONNX pipeline vs PyTorch on {n} photos:")
    for k, v in ver.items():
        print(f"  {k}: {v:.4f}" if isinstance(v, float) else f"  {k}: {v}")
    print("examples (fp32 | int8 | PyTorch):")
    for e in examples:
        print(f"  {e['image']}: box {e['box']} | {e['fp32']} | {e['int8']} | {e['pytorch']}")

    # 3) app files
    write_app_labels(labels)
    D, Cs = F.DET_SIZE, F.CLS_SIZE
    cls_config = json.loads((ROOT / "output" / "classifier" / CROP_CLS / "config.json").read_text(encoding="utf-8"))
    (PIPE_OUT / "pipeline.json").write_text(json.dumps({
        "trained_at": cls_config.get("trained_at"),  # when the classifier was trained (shown by fish_api.py)
        "steps": [
            "decode the photo, apply EXIF orientation, convert to RGB (W x H)",
            f"DETECTOR INPUT: s = {D} / max(W, H); resize to (round(W*s), round(H*s)) bicubic; paste on a {D}x{D} "
            f"canvas filled with RGB {list(F.MEAN_RGB)} at left = ({D} - round(W*s)) // 2, top = ({D} - round(H*s)) // 2; "
            "pixel / 255 -> [0, 1], NCHW float32",
            "run detector.onnx -> boxes [1, 10, 4] (x0, y0, x1, y1 in canvas pixels), scores [1, 10]",
            f"keep scores >= {thr}; to photo pixels: (x - left) / s, (y - top) / s, clamp to the photo",
            "MAIN BOX: argmax of score * sqrt(box area / photo area); no box kept -> the whole photo",
            f"CLASSIFIER INPUT 'crop': grow the box by {F.EXPAND:.0%} of its width / height on every side, clamp; "
            f"crop floor(x0), floor(y0), ceil(x1), ceil(y1); letterbox exactly like the detector input but to {Cs}x{Cs}",
            f"CLASSIFIER INPUT 'photo': the whole photo, shorter side -> {RESIZE} px (bicubic, aspect kept), "
            f"center crop {SIZE}x{SIZE}, pixel / 255",
            "run classifier.onnx(crop, photo) -> probs [1, n_classes] = mean of the crop head's and the photo "
            "head's softmax (ImageNet normalization is inside the models)",
        ],
        "detector": {"file": "detector.onnx", "input": {"image": [1, 3, D, D]},
                     "outputs": {"boxes": [1, 10, 4], "scores": [1, 10]}, "score_threshold": thr},
        "classifier": {"file": "classifier.onnx", "inputs": {"crop": [1, 3, Cs, Cs], "photo": [1, 3, SIZE, SIZE]},
                       "output": {"probs": [1, len(labels)]}, "labels": "labels.json"},
        "reference_implementation": "export_onnx.onnx_pipeline (numpy + onnxruntime)",
        "verification": ver, "examples": examples,
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    for f in ("detector.onnx", "detector_int8.onnx", "classifier.onnx", "classifier_int8.onnx", "labels.json", "pipeline.json"):
        print(f"saved {(PIPE_OUT / f).relative_to(ROOT).as_posix()} ({(PIPE_OUT / f).stat().st_size:,} bytes)")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--legacy", action="store_true")
    main_legacy() if ap.parse_args().legacy else main_pipeline()
