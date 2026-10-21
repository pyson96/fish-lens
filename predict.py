"""
Predict fish species for images with a saved classifier (frozen backbone + linear head).

Default pipeline (classifier dinov2_vits14_crop):
    photo (EXIF-oriented) -> on-device detector (fish_detector, letterbox 336) -> main box
    -> fish_crop.classifier_input (box + 10%, letterbox 224) -> DINOv2 ViT-S/14 -> crop head -> softmax
    whole photo (Resize 256 / CenterCrop 224) -> the same backbone -> photo head -> softmax
    prediction = mean of the two (no box above the detector threshold -> crop input = whole photo, letterboxed)
Legacy (--classifier dinov2_vits14 or --no-detect with it): Resize 256 -> CenterCrop 224 of the whole photo.

Usage:
    python predict.py photo1.jpg photo2.png [--topk 5] [--save-crops out_dir]
    python predict.py photo.jpg --classifier dinov2_vits14          # previous full-photo model
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

import fish_crop as F
from backbones import load_backbone

ROOT = Path(__file__).resolve().parent
DETECTOR_DIR = ROOT / "output" / "detector" / "dinov2_vits14_336"
DEFAULT_CLASSIFIER = "dinov2_vits14_crop" if (ROOT / "output" / "classifier" / "dinov2_vits14_crop").exists() \
    else "dinov2_vits14"


def load_classifier(key: str, device: torch.device):
    d = ROOT / "output" / "classifier" / key
    labels = json.loads((d / "labels.json").read_text(encoding="utf-8"))
    cfg = json.loads((d / "config.json").read_text(encoding="utf-8")) if (d / "config.json").exists() else {}
    bb = load_backbone(cfg.get("backbone", {}).get("key", key), device)
    head = torch.nn.Linear(bb.dim, len(labels))
    head.load_state_dict(torch.load(d / "head.pt", map_location="cpu"))
    head.eval().to(device)
    if (d / "head_full.pt").exists():  # crop classifiers: second head on the whole photo, probabilities averaged
        head.full = torch.nn.Linear(bb.dim, len(labels))
        head.full.load_state_dict(torch.load(d / "head_full.pt", map_location="cpu"))
        head.full.eval().to(device)
    return bb, head, labels


def embed(bb, x, device):
    with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=bb.amp):
        e = bb.model(x.to(device)).float()
    return e / e.norm(dim=1, keepdim=True)


def crop_based(key: str) -> bool:
    return key.endswith("_crop")


class Detector:
    def __init__(self, backbone_model, device):
        from fish_detector import DetHead, FishDetector
        cfg = json.loads((DETECTOR_DIR / "config.json").read_text(encoding="utf-8"))
        head = DetHead(backbone_model.embed_dim)
        head.load_state_dict(torch.load(DETECTOR_DIR / "head.pt", map_location="cpu"))
        self.model = FishDetector(backbone_model, head.to(device)).eval()
        self.threshold, self.device = cfg["score_threshold"], device

    @torch.inference_mode()
    def __call__(self, img):
        """-> (main box in photo pixels or None, all kept boxes [n, 4], their scores [n])"""
        lb, s, (ox, oy) = F.letterbox(img, F.DET_SIZE)
        boxes, scores = self.model(torch.from_numpy(F.to_array(lb))[None].to(self.device))
        boxes, scores = boxes[0].float().cpu().numpy(), scores[0].float().cpu().numpy()
        keep = scores >= self.threshold
        boxes = (boxes[keep] - np.array([ox, oy, ox, oy])) / s
        w, h = img.size
        boxes = np.clip(boxes, 0, [w, h, w, h])
        i = F.main_box_index(boxes, scores[keep], w, h)
        return (boxes[i] if i >= 0 else None), boxes, scores[keep]


@torch.inference_mode()
def predict(paths, bb, head, labels, device, topk=5, detector=None, save_crops=None, letterbox_whole=False):
    """detector -> crop pipeline; letterbox_whole -> whole photo letterboxed; neither -> legacy center crop"""
    from train_crop_classifier import NORM
    results = []
    for p in paths:
        img = F.load_rgb(p)
        box = None
        if detector is not None or letterbox_whole:
            if detector is not None:
                box, _, _ = detector(img)
            x = F.classifier_input(img, box)
            if save_crops:
                Path(save_crops).mkdir(parents=True, exist_ok=True)
                x.save(Path(save_crops) / f"{Path(p).stem}_input.jpg")
            x = NORM(x)
        else:
            x = bb.transforms["crop"](img)
        prob = torch.softmax(head(embed(bb, x.unsqueeze(0), device)), dim=1)[0]
        if hasattr(head, "full") and detector is not None:
            prob = (prob + torch.softmax(head.full(embed(bb, bb.transforms["crop"](img).unsqueeze(0), device)), dim=1)[0]) / 2
        top = torch.topk(prob, min(topk, len(labels)))
        results.append((str(p), None if box is None else [round(float(v)) for v in box],
                        [(labels[i]["species"], labels[i].get("common_name", ""), float(v))
                         for v, i in zip(top.values.tolist(), top.indices.tolist())]))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("images", nargs="+")
    parser.add_argument("--classifier", default=DEFAULT_CLASSIFIER, help="directory name under output/classifier")
    parser.add_argument("--no-detect", action="store_true", help="classify the whole photo")
    parser.add_argument("--topk", type=int, default=5)
    parser.add_argument("--save-crops", help="write each classifier input image here")
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bb, head, labels = load_classifier(args.classifier, device)
    crop = crop_based(args.classifier)
    detector = Detector(bb.model, device) if crop and not args.no_detect else None
    for path, box, top in predict(args.images, bb, head, labels, device, args.topk, detector, args.save_crops,
                                  letterbox_whole=crop and args.no_detect):
        where = f"box {box}" if box is not None else ("no fish box -> whole photo" if detector else "whole photo")
        print(f"\n{path}  [{where}]")
        for rank, (sp, common, p) in enumerate(top, 1):
            print(f"  {rank}. {p:6.1%}  {sp}" + (f" ({common})" if common else ""))


if __name__ == "__main__":
    main()
