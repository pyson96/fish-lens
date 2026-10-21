"""
Outline the largest fish in an image.

1. DINOv2 patch features -> foreground/background (PCA + 2-means) -> largest component -> rough box
2. SAM (Segment Anything, ViT-H) with that box as the prompt -> precise mask
3. OpenCV contour drawn on an upscaled copy

Usage:
    python segment_fish.py "골든 트레발리.png" [--scale 4] [--out output/]
"""

import argparse
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from scipy import ndimage
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from transformers import SamModel, SamProcessor

from backbones import IMAGENET_MEAN, IMAGENET_STD

SAM_ID = "facebook/sam-vit-huge"


def rough_box(img: Image.Image, device, grid_w=64):
    """Largest foreground blob from DINOv2 patch features -> (x0, y0, x1, y1) in image pixels."""
    w, h = img.size
    gw, gh = grid_w, max(8, round(grid_w * h / w))
    x = torch.from_numpy(np.asarray(img.resize((gw * 14, gh * 14), Image.BICUBIC), np.float32) / 255)
    x = x.permute(2, 0, 1)[None]
    x = (x - torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1)) / torch.tensor(IMAGENET_STD).view(1, 3, 1, 1)
    model = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14", trust_repo=True).eval().to(device)
    with torch.inference_mode():
        f = model.forward_features(x.to(device))["x_norm_patchtokens"][0].float().cpu().numpy()
    f /= np.linalg.norm(f, axis=1, keepdims=True)
    lab = KMeans(2, n_init=10, random_state=0).fit_predict(PCA(3, random_state=0).fit_transform(f)).reshape(gh, gw)
    border = np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]])
    fg = ndimage.binary_fill_holes(lab != np.bincount(border).argmax())
    comp, n = ndimage.label(fg)
    big = comp == (np.argmax(ndimage.sum(fg, comp, range(1, n + 1))) + 1)
    ys, xs = np.nonzero(big)
    sx, sy = w / gw, h / gh
    return [float(xs.min() * sx), float(ys.min() * sy), float((xs.max() + 1) * sx), float((ys.max() + 1) * sy)]


def load_sam(device):
    return SamProcessor.from_pretrained(SAM_ID), SamModel.from_pretrained(SAM_ID).to(device).eval()


def _sam_run(img, box, point, processor, sam, device):
    kw = dict(input_points=[[[point]]], input_labels=[[[1]]]) if point else {}
    inputs = processor(img, input_boxes=[[list(map(float, box))]], return_tensors="pt", **kw).to(device)
    with torch.inference_mode():
        out = sam(**inputs, multimask_output=True)
    return inputs, out


def sam_mask(img: Image.Image, box, processor, sam, device, retry_below=0.95):
    """Box-prompted SAM mask (best of 3 by predicted IoU), largest component, holes filled -> (uint8 mask, score).
    If the best score is below retry_below, box + a positive point at the box center is tried too and the
    higher-scoring prompt wins (fixes e.g. a ray whose box prompt alone picked the background)."""
    inputs, out = _sam_run(img, box, None, processor, sam, device)
    if out.iou_scores.max() < retry_below:
        center = [(box[0] + box[2]) / 2, (box[1] + box[3]) / 2]
        inputs2, out2 = _sam_run(img, box, center, processor, sam, device)
        if out2.iou_scores.max() > out.iou_scores.max():
            inputs, out = inputs2, out2
    masks = processor.image_processor.post_process_masks(
        out.pred_masks.cpu(), inputs["original_sizes"].cpu(), inputs["reshaped_input_sizes"].cpu())[0][0]  # [3, H, W]
    scores = out.iou_scores[0, 0].float().cpu().numpy()
    best = int(scores.argmax())
    mask = masks[best].numpy().astype(np.uint8)
    n, lab = cv2.connectedComponents(mask)
    if n > 2:
        mask = (lab == 1 + np.argmax([(lab == i).sum() for i in range(1, n)])).astype(np.uint8)
    return ndimage.binary_fill_holes(mask).astype(np.uint8), float(scores[best])


def draw_contour(img: Image.Image, mask, thickness=3) -> np.ndarray:
    canvas = cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(canvas, contours, -1, (200, 0, 255), thickness=thickness, lineType=cv2.LINE_AA)
    return canvas


def save_png(path, array):
    cv2.imencode(".png", array)[1].tofile(str(path))  # handles non-ASCII paths


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("image")
    ap.add_argument("--scale", type=int, default=4, help="upscale factor for SAM input and the drawing")
    ap.add_argument("--out", default="output")
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    src = Image.open(args.image).convert("RGB")
    img = src.resize((src.width * args.scale, src.height * args.scale), Image.LANCZOS)
    box = rough_box(src, device)
    print(f"rough box (original px): {[round(v) for v in box]}")

    processor, sam = load_sam(device)
    mask, score = sam_mask(img, [v * args.scale for v in box], processor, sam, device)
    print(f"SAM predicted IoU: {score:.3f}")

    stem = Path(args.image).stem
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    save_png(out_dir / f"{stem}_contour_sam.png", draw_contour(img, mask))
    save_png(out_dir / f"{stem}_mask_sam.png", mask * 255)
    print(f"saved {out_dir / f'{stem}_contour_sam.png'} ({img.width}x{img.height}), fish area {mask.mean():.1%}")


if __name__ == "__main__":
    main()
