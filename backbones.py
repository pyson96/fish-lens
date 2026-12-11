"""
Backbone registry: every model is used frozen (eval mode, no gradients) as an image -> embedding function.

Add a backbone by adding one entry to BACKBONES (torch.hub DINOv2, any timm model name, or a torchvision model).

    from backbones import load_backbone
    bb = load_backbone("siglip2_so400m", device)
    emb = bb.model(bb.transforms["crop"](img).unsqueeze(0).to(device))
"""

from dataclasses import dataclass, field

import torch
from PIL import Image
from torchvision import transforms as T

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

DEFAULT_BACKBONE = "dinov2_vits14"

BACKBONES = {
    "dinov2_vits14": dict(
        label="DINOv2 ViT-S/14",
        hub=("facebookresearch/dinov2", "dinov2_vits14"),
        source="Meta official weights via torch.hub (self-supervised, LVD-142M)",
        amp=False,
    ),
    "eva02_large": dict(
        label="EVA-02 Large/14 (CLIP)",
        timm="eva02_large_patch14_clip_224.merged2b",
        source="timm eva02_large_patch14_clip_224.merged2b (EVA-02-CLIP-L, Merged-2B image-text pairs)",
        amp=True,
    ),
    "siglip2_so400m": dict(
        label="SigLIP 2 So400m/14",
        timm="vit_so400m_patch14_siglip_224.v2_webli",
        source="timm vit_so400m_patch14_siglip_224.v2_webli (Google SigLIP 2, WebLI)",
        amp=True,
    ),
    "siglip2_giant": dict(
        label="SigLIP 2 Giant-opt/16",
        timm="vit_giantopt_patch16_siglip_256.v2_webli",
        source="timm vit_giantopt_patch16_siglip_256.v2_webli (Google SigLIP 2 g-opt, WebLI, 256 px)",
        amp=True, batch=16,
    ),
    "pe_core_g14": dict(
        label="PE-Core G/14 (448)",
        timm="vit_pe_core_gigantic_patch14_448.fb",
        source="timm vit_pe_core_gigantic_patch14_448.fb (Meta Perception Encoder Core G/14, 448 px)",
        amp=True, batch=8,
    ),
    "convnextv2_huge": dict(
        label="ConvNeXt V2 Huge (IN-22k ft, 384)",
        timm="convnextv2_huge.fcmae_ft_in22k_in1k_384",
        source="timm convnextv2_huge.fcmae_ft_in22k_in1k_384 (FCMAE pretrain + ImageNet-22k/1k fine-tune, 384 px)",
        amp=True, batch=32,
    ),
    # Swin V2 Huge has no public pretrained weights; Swin V2 Large is the largest released checkpoint.
    "swinv2_large": dict(
        label="Swin V2 Large (IN-22k ft, 256)",
        timm="swinv2_large_window12to16_192to256.ms_in22k_ft_in1k",
        source="timm swinv2_large_window12to16_192to256.ms_in22k_ft_in1k (ImageNet-22k pretrain + 1k fine-tune, 256 px)",
        amp=True, batch=64,
    ),
    # Optional, not part of the default comparison: ImageNet-22k/1k fine-tuned EVA-02 L at 448 px (4x tokens)
    "eva02_large_ft448": dict(
        label="EVA-02 Large/14 (IN-22k ft, 448)",
        timm="eva02_large_patch14_448.mim_m38m_ft_in22k_in1k",
        source="timm eva02_large_patch14_448.mim_m38m_ft_in22k_in1k",
        amp=True,
    ),
    # CNN counterpart of the crop classifier (train_crop_backbone.py) and the model of explain_resnet_features.py.
    # Not part of the default comparison (compare_backbones.py / run_backbones.sh name their backbones).
    "resnet50": dict(
        label="ResNet-50 (IN-1k V2)",
        torchvision=("resnet50", "IMAGENET1K_V2"),
        source="torchvision resnet50, ResNet50_Weights.IMAGENET1K_V2 (ImageNet-1k, supervised); fc -> Identity",
        amp=False,
    ),
}


@dataclass
class Backbone:
    key: str
    label: str
    source: str
    model: torch.nn.Module
    dim: int
    transforms: dict = field(default_factory=dict)  # "crop" (model's eval transform) / "pad" (no crop)
    transform_desc: dict = field(default_factory=dict)
    amp: bool = False
    batch: int = 64


def pad_to_square(img: Image.Image, fill_mean) -> Image.Image:
    """Letterbox to a square with the model's mean color, so nothing is cropped away."""
    w, h = img.size
    side = max(w, h)
    canvas = Image.new("RGB", (side, side), tuple(int(m * 255) for m in fill_mean))
    canvas.paste(img, ((side - w) // 2, (side - h) // 2))
    return canvas


def _interp(name: str):
    return {"bicubic": T.InterpolationMode.BICUBIC, "bilinear": T.InterpolationMode.BILINEAR}.get(
        name, T.InterpolationMode.BICUBIC)


def _make_transforms(size, mean, std, interpolation, crop_pct):
    resize_to = int(round(size / crop_pct))
    crop = T.Compose([
        T.Resize(resize_to, interpolation=_interp(interpolation)),
        T.CenterCrop(size),
        T.ToTensor(),
        T.Normalize(mean, std),
    ])
    pad = T.Compose([
        T.Lambda(lambda im: pad_to_square(im, mean)),
        T.Resize((size, size), interpolation=_interp(interpolation)),
        T.ToTensor(),
        T.Normalize(mean, std),
    ])
    desc = {
        "crop": f"RGB -> Resize({resize_to}, {interpolation}) -> CenterCrop({size}) -> Normalize(mean={mean}, std={std})",
        "pad": f"RGB -> pad to square (mean color) -> Resize({size}x{size}, {interpolation}) -> Normalize",
    }
    return {"crop": crop, "pad": pad}, desc


def load_backbone(key: str, device: torch.device) -> Backbone:
    if key not in BACKBONES:
        raise ValueError(f"unknown backbone '{key}'. choices: {list(BACKBONES)}")
    spec = BACKBONES[key]
    if "hub" in spec:
        model = torch.hub.load(*spec["hub"], trust_repo=True)
        dim = model.embed_dim
        tfms, desc = _make_transforms(224, IMAGENET_MEAN, IMAGENET_STD, "bicubic", 224 / 256)
    elif "torchvision" in spec:
        import torchvision.models as tvm
        name, tag = spec["torchvision"]
        weights = tvm.get_model_weights(name)[tag]
        model = tvm.get_model(name, weights=weights)
        model.fc = torch.nn.Identity()  # the ImageNet head goes: forward() returns the pooled embedding
        model.eval()
        with torch.no_grad():  # the embedding size is read from a real forward pass, not assumed
            dim = model(torch.zeros(1, 3, 224, 224)).shape[1]
        pre = weights.transforms()
        tfms, desc = _make_transforms(pre.crop_size[0], tuple(pre.mean), tuple(pre.std), pre.interpolation.value,
                                      pre.crop_size[0] / pre.resize_size[0])
    else:
        import timm
        model = timm.create_model(spec["timm"], pretrained=True, num_classes=0)  # num_classes=0 -> pooled embedding
        dim = model.num_features
        cfg = timm.data.resolve_model_data_config(model)
        size = cfg["input_size"][-1]
        tfms, desc = _make_transforms(size, tuple(cfg["mean"]), tuple(cfg["std"]), cfg["interpolation"],
                                      cfg.get("crop_pct", 1.0))
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    model.to(device)
    return Backbone(key=key, label=spec["label"], source=spec["source"], model=model, dim=dim,
                    transforms=tfms, transform_desc=desc, amp=spec["amp"] and device.type == "cuda",
                    batch=spec.get("batch", 64))


def output_root(root, key: str):
    """Default backbone keeps the original output/ layout; others go under output/backbones/<key>/."""
    return root / "output" if key == DEFAULT_BACKBONE else root / "output" / "backbones" / key
