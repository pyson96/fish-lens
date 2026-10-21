"""
The one crop rule shared by dataset building, training, predict.py and the ONNX app spec.

    photo --(EXIF orientation, RGB)--> detector boxes (pixels of the oriented photo)
          --main_box()--> one box  (no box -> the whole photo)
          --expand_box(EXPAND)--> clamp to the photo --> crop
          --letterbox to a square with the ImageNet-mean color--> resize CLS_SIZE (bicubic) --> classifier

Training adds jitter around the same rule (random expansion / shift / flip), so a deployed detector that is
a few pixels off still produces inputs the classifier has seen.
"""

import numpy as np
from PIL import Image, ImageOps

from backbones import IMAGENET_MEAN

EXPAND = 0.10        # each side grows by 10% of the box width / height
SAVE_PAD = 0.20      # saved dataset crops keep 20% per side, the room for training-time jitter
CLS_SIZE = 224
DET_SIZE = 336       # detector input (DINOv2 ViT-S/14 -> 24 x 24 patches)
MEAN_RGB = tuple(int(round(m * 255)) for m in IMAGENET_MEAN)


def load_rgb(path) -> Image.Image:
    with Image.open(path) as img:
        return ImageOps.exif_transpose(img).convert("RGB")


def expand_box(box, w, h, pad=EXPAND):
    """Grow a box by `pad` x its size on every side, clamped to the image. Returns float [x0, y0, x1, y1]."""
    x0, y0, x1, y1 = [float(v) for v in box]
    dx, dy = (x1 - x0) * pad, (y1 - y0) * pad
    return [max(0.0, x0 - dx), max(0.0, y0 - dy), min(float(w), x1 + dx), min(float(h), y1 + dy)]


def letterbox(img: Image.Image, size: int, resample=Image.BICUBIC):
    """Fit the whole image into size x size (aspect kept, mean-color bars).
    Returns (image, scale, (left, top)) so that letterboxed = original * scale + offset."""
    w, h = img.size
    s = size / max(w, h)
    nw, nh = max(1, round(w * s)), max(1, round(h * s))
    canvas = Image.new("RGB", (size, size), MEAN_RGB)
    left, top = (size - nw) // 2, (size - nh) // 2
    canvas.paste(img.resize((nw, nh), resample), (left, top))
    return canvas, s, (left, top)


def classifier_input(img: Image.Image, box=None, pad=EXPAND, size=CLS_SIZE) -> Image.Image:
    """The classifier's input for `box` (None -> whole image): expanded crop, letterboxed to size x size."""
    w, h = img.size
    if box is None:
        crop = img
    else:
        x0, y0, x1, y1 = expand_box(box, w, h, pad)
        crop = img.crop((int(np.floor(x0)), int(np.floor(y0)), int(np.ceil(x1)), int(np.ceil(y1))))
    return letterbox(crop, size)[0]


def main_box_index(boxes, scores, w, h) -> int:
    """The 'main' fish without knowing the label: detector confidence x sqrt(relative area).
    -1 when there is no box."""
    if len(boxes) == 0:
        return -1
    b = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    area = np.clip(b[:, 2] - b[:, 0], 0, None) * np.clip(b[:, 3] - b[:, 1], 0, None) / float(w * h)
    return int(np.argmax(np.asarray(scores, dtype=np.float64) * np.sqrt(area)))


def to_array(img: Image.Image) -> np.ndarray:
    """[3, H, W] float32 in [0, 1] (ImageNet normalization happens inside the exported models)."""
    return (np.asarray(img, dtype=np.float32) / 255.0).transpose(2, 0, 1)
