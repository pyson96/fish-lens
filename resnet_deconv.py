"""
ResNet-50 as an explicit sequence of operations, and the reverse of each one: the operators behind
explain_resnet_features.py (a ResNet-50-adapted DeconvNet-style feature projection, after Zeiler & Fergus, ECCV 2014).

Forward    Net.forward() runs the torchvision model's own weights operation by operation (conv, BatchNorm with the
           running statistics, ReLU, max pooling with its switches, the residual sum) instead of calling the modules,
           so every intermediate value can be read and no hook or in-place ReLU is involved. The result is checked
           against the model's own forward pass when a Net is made.
Reverse    Net.reverse() sends a signal from a feature map back to the input pixels. No reverse network is trained:
           every step reuses what the forward pass used.
               convolution     conv_t   the transpose of the whole linear operator (F.conv_transpose2d with the same
                                        weight, stride, padding, dilation, groups; output_padding restores the size)
               BatchNorm       bn_t     its linear part: g * gamma / sqrt(running_var + eps)  (never skipped)
               max pooling     unpool   the recorded switches; windows overlap (3x3, stride 2), so signals that land
                                        on the same position are ADDED (scatter_add)
               residual sum             the signal goes down the main branch and the skip branch (identity, or the
                                        1x1 projection + BatchNorm), and the two are added at the block input
               ReLU            relu_rule, the only place where the three methods differ
                   backprop    g * (forward input > 0)                      the gradient
                   deconv      max(g, 0)                                    Zeiler & Fergus: forward mask not used
                   guided      max(g, 0) * (forward input > 0)              Springenberg et al.
               first layer              no ReLU after the last transposed convolution: the projection is signed
           With the backprop rule the result is exactly the gradient (self test: equal to torch.autograd).

Points (where a feature map is read), named like the torchvision modules
    conv1          the stem: conv1 -> bn1 -> ReLU, before the max pooling            64 x 112 x 112 at 224 px
    layerL.B       Bottleneck B (zero-based) of stage L = model.layerL[B]; the last block of a stage is the stage
                   output (layer1.2, layer2.3, layer3.5, layer4.2)       256x56x56, 512x28x28, 1024x14x14, 2048x7x7
    act            "post" = after the ReLU (what the next operation reads), "pre" = the value the ReLU receives
                   (conv1: bn1 output; a block: bn3 output + skip)
Positions      (row, col) zero-based on the feature map, flat index = row * width + col.
"""

from types import SimpleNamespace

import torch
import torch.nn.functional as nnf

import fish_crop as F
from backbones import IMAGENET_MEAN, IMAGENET_STD, load_backbone

KEY = "resnet50"
RULES = ("backprop", "deconv", "guided")
STAGES = ("layer1", "layer2", "layer3", "layer4")


def relu_rule(g, mask, rule):
    """A signal g passing a ReLU backwards. mask = (the ReLU's forward input > 0)."""
    if rule == "backprop":
        return g * mask
    if rule == "deconv":
        return g.clamp_min(0)
    if rule == "guided":
        return g.clamp_min(0) * mask
    raise ValueError(f"rule {rule!r}: one of {RULES}")


def conv_t(g, conv, in_shape):
    """Transpose of `conv` as a linear map (its vector-Jacobian product), spatial and channel connectivity included.
    in_shape: shape of the tensor the convolution read in the forward pass."""
    k, s, p, d = conv.kernel_size, conv.stride, conv.padding, conv.dilation
    op = tuple(in_shape[2 + i] - ((g.shape[2 + i] - 1) * s[i] - 2 * p[i] + d[i] * (k[i] - 1) + 1) for i in range(2))
    if min(op) < 0 or any(o >= max(s[i], d[i]) for i, o in enumerate(op)):
        raise ValueError(f"conv_t: no output_padding maps {tuple(g.shape)} back to {tuple(in_shape)}")
    return nnf.conv_transpose2d(g, conv.weight, None, s, p, op, conv.groups, d)


def bn_t(g, bn):
    """Transpose of BatchNorm in eval mode, y = gamma (x - mean) / sqrt(var + eps) + beta: the scale per channel."""
    return g * (bn.weight / torch.sqrt(bn.running_var + bn.eps)).view(1, -1, 1, 1)


def unpool(g, idx, in_shape):
    """Transpose of max pooling: every pooled value goes back to the position it was taken from (idx = the switches
    of F.max_pool2d(return_indices=True)). Overlapping windows can share a maximum; those signals are added."""
    B, C, H, W = in_shape
    out = torch.zeros(B, C, H * W, dtype=g.dtype, device=g.device)
    out.scatter_add_(2, idx.flatten(2), g.flatten(2))
    return out.view(B, C, H, W)


class RuleReLU(torch.autograd.Function):
    """ReLU whose backward pass follows relu_rule. Used only by the self test, to check the explicit reverse
    operators against automatic differentiation; the analysis itself never needs autograd."""

    @staticmethod
    def forward(ctx, x, rule):
        ctx.rule = rule
        ctx.save_for_backward(x)
        return x.clamp_min(0)

    @staticmethod
    def backward(ctx, g):
        (x,) = ctx.saved_tensors
        return relu_rule(g, x > 0, ctx.rule), None


def _conv(x, c):
    return nnf.conv2d(x, c.weight, c.bias, c.stride, c.padding, c.dilation, c.groups)


def _bn(x, b):
    return nnf.batch_norm(x, b.running_mean, b.running_var, b.weight, b.bias, False, 0.0, b.eps)


def _one(v):
    return v[0] if isinstance(v, (tuple, list)) else v


class Net:
    """The frozen ResNet-50 of backbones.load_backbone (eval mode, fc = Identity, no parameter requires a gradient)."""

    def __init__(self, dev, size=F.CLS_SIZE, dtype=torch.float32):
        bb = load_backbone(KEY, dev)
        self.model = m = bb.model.to(dtype)  # float64 only in the self test (rounding-free comparison with autograd)
        self.dev, self.size, self.dim, self.label = dev, size, bb.dim, bb.label
        if type(m).__name__ != "ResNet" or any(type(getattr(m, s)[0]).__name__ != "Bottleneck" for s in STAGES):
            raise SystemExit(f"{type(m).__name__}: a torchvision Bottleneck ResNet is expected")
        self.stages = {s: list(getattr(m, s)) for s in STAGES}
        for s, blocks in self.stages.items():
            for b, blk in enumerate(blocks):
                ds = blk.downsample
                ok = all(isinstance(getattr(blk, f"conv{i}"), torch.nn.Conv2d) and getattr(blk, f"conv{i}").bias is None
                         and isinstance(getattr(blk, f"bn{i}"), torch.nn.BatchNorm2d) for i in (1, 2, 3))
                ok &= ds is None or (len(ds) == 2 and isinstance(ds[0], torch.nn.Conv2d) and ds[0].bias is None
                                     and isinstance(ds[1], torch.nn.BatchNorm2d))
                if not ok:
                    raise SystemExit(f"{s}.{b}: conv-bn x 3 (+ conv-bn downsample) without bias is expected")
        self.points = ["conv1"] + [f"{s}.{b}" for s, blocks in self.stages.items() for b in range(len(blocks))]
        self.order = {p: i for i, p in enumerate(self.points)}
        self.stage_out = {s: f"{s}.{len(blocks) - 1}" for s, blocks in self.stages.items()}
        self.last = self.points[-1]
        self.mean = torch.tensor(IMAGENET_MEAN, device=dev, dtype=dtype).view(1, 3, 1, 1)
        self.std = torch.tensor(IMAGENET_STD, device=dev, dtype=dtype).view(1, 3, 1, 1)
        self.geo = self._geometry()
        # every shape comes from a real forward pass, and the explicit forward must reproduce the model's own
        shapes = {}
        with torch.inference_mode():
            x = torch.rand(2, 3, size, size, generator=torch.Generator().manual_seed(0)).to(dev, dtype)
            e = self.forward(x, taps={(p, "post"): (lambda t, p=p: shapes.__setitem__(p, tuple(t.shape[1:])))
                                      for p in self.points})
            ref = m((x - self.mean) / self.std)
        self.forward_error = float((e - ref).abs().max())
        if tuple(e.shape) != (2, self.dim) or not torch.allclose(e, ref, rtol=1e-4, atol=1e-4):
            raise SystemExit(f"explicit forward pass differs from the model's (max {self.forward_error:.2e})")
        self.shapes = shapes

    # ------------------------------------------------------------------------------------------- forward

    def forward(self, x01, stop=None, taps=None, rec=None, relu=nnf.relu):
        """The network on images in [0, 1]. Returns the embedding [B, dim], or None when stopped after point `stop`.
        taps  {(point, act): fn}: fn(tensor) is called with the feature maps at that point
        rec   a list: gets what the reverse pass needs (ReLU masks, pooling switches, input shapes), one entry per step
        relu  the activation function (the self test passes one with another backward rule)"""
        m, taps = self.model, taps or {}

        def tap(point, act, t):
            fn = taps.get((point, act))
            if fn is not None:
                fn(t)

        x = (x01 - self.mean) / self.std
        z = _bn(_conv(x, m.conv1), m.bn1)
        tap("conv1", "pre", z)
        a = relu(z)
        del z
        tap("conv1", "post", a)
        if rec is not None:
            rec.append(dict(kind="stem", in_shape=x.shape, mask=a > 0))
        if stop == "conv1":
            return None
        mp = m.maxpool
        h, idx = nnf.max_pool2d(a, mp.kernel_size, mp.stride, mp.padding, mp.dilation, mp.ceil_mode, return_indices=True)
        if rec is not None:
            rec[-1].update(pool_idx=idx, pool_in=a.shape)
        del a, idx
        for stage, blocks in self.stages.items():
            for b, blk in enumerate(blocks):
                point = f"{stage}.{b}"
                a1 = relu(_bn(_conv(h, blk.conv1), blk.bn1))
                a2 = relu(_bn(_conv(a1, blk.conv2), blk.bn2))
                s = _bn(_conv(a2, blk.conv3), blk.bn3)
                s = s + (h if blk.downsample is None else _bn(_conv(h, blk.downsample[0]), blk.downsample[1]))
                tap(point, "pre", s)
                out = relu(s)
                tap(point, "post", out)
                if rec is not None:  # a ReLU output is > 0 exactly where its input was
                    rec.append(dict(kind="block", blk=blk, shapes=(h.shape, a1.shape, a2.shape),
                                    masks=(a1 > 0, a2 > 0, s > 0)))
                del a1, a2, s
                h = out
                if stop == point:
                    return None
        return torch.flatten(nnf.adaptive_avg_pool2d(h, 1), 1)

    def record(self, x01, point, act="post"):
        """Forward pass up to `point` that keeps the switches and masks. -> steps (for reverse), tap [B, C, H, W]."""
        steps, got = [], {}
        self.forward(x01, stop=point, taps={(point, act): lambda t: got.__setitem__("tap", t)}, rec=steps)
        return SimpleNamespace(steps=steps, tap=got["tap"], point=point, act=act)

    # ------------------------------------------------------------------------------------------- reverse

    def reverse(self, rec, seed, rule):
        """seed [B, C, H, W] at rec.point (rec.act) -> signal at the input [B, 3, S, S], per unit of pixel value in
        [0, 1]. With rule 'backprop' this is the gradient of sum(seed * feature map) for a constant seed."""
        m, g, first = self.model, seed, True
        for r in reversed(rec.steps):
            if r["kind"] == "block":
                blk, (s_in, s_a1, s_a2), (m1, m2, m3) = r["blk"], r["shapes"], r["masks"]
                if not (first and rec.act == "pre"):
                    g = relu_rule(g, m3, rule)
                h = conv_t(bn_t(g, blk.bn3), blk.conv3, s_a2)
                h = conv_t(bn_t(relu_rule(h, m2, rule), blk.bn2), blk.conv2, s_a1)
                h = conv_t(bn_t(relu_rule(h, m1, rule), blk.bn1), blk.conv1, s_in)
                ds = blk.downsample
                g = h + (g if ds is None else conv_t(bn_t(g, ds[1]), ds[0], s_in))  # both branches meet at the input
            else:
                if "pool_idx" in r:
                    g = unpool(g, r["pool_idx"], r["pool_in"])
                if "pool_idx" in r or rec.act == "post":
                    g = relu_rule(g, r["mask"], rule)
                g = conv_t(bn_t(g, m.bn1), m.conv1, r["in_shape"])  # no ReLU after this one: the result is signed
                g = g / self.std  # transpose of the input normalization (x01 - mean) / std
            first = False
        return g

    def seed(self, tap, channel, pos, target="neuron", init="activation"):
        """The start of the reverse pass: everything is zero except the selection in `channel` (one index, or one per
        image [B]). target neuron: one position per image (pos [B], flat index); map: the whole channel.
        init activation: the observed values (as in the paper; a constant, cut from any graph); unit: 1."""
        tap = tap.detach()
        seed = torch.zeros_like(tap)
        b = torch.arange(len(tap), device=tap.device)
        if target == "neuron":
            sel = tap.flatten(2)[b, channel, pos]
            seed.view(*tap.shape[:2], -1)[b, channel, pos] = sel if init == "activation" else torch.ones_like(sel)
        else:
            seed[b, channel] = tap[b, channel] if init == "activation" else torch.ones_like(tap[b, channel])
        return seed

    def reverse_autograd(self, x01, point, act, seed_fn, rule):
        """The same projection by automatic differentiation (reference for the self test): the forward pass is run
        with a ReLU whose backward follows `rule`; pooling, BatchNorm, convolutions and the residual sum are
        differentiated by autograd as usual. seed_fn(tap) -> seed."""
        if not torch.is_grad_enabled() or torch.is_inference_mode_enabled():
            raise RuntimeError("reverse_autograd needs autograd: torch.no_grad() / torch.inference_mode() is active")
        x = x01.detach().clone().requires_grad_(True)
        got = {}
        self.forward(x, stop=point, taps={(point, act): lambda t: got.__setitem__("tap", t)},
                     relu=lambda t: RuleReLU.apply(t, rule))
        tap = got["tap"]
        (g,) = torch.autograd.grad((tap * seed_fn(tap).detach()).sum(), x)
        return g.detach(), tap.detach()

    # ------------------------------------------------------------------------------------------- geometry

    def _geometry(self):
        """{point: (receptive field in pixels, stride in pixels, pixel coordinate of the centre of neuron 0)} from the
        kernel / stride / padding / dilation of the modules along the main branch (the skip branch has the same
        centre and a smaller field)."""
        m = self.model

        def step(g, mod):
            k, s, p, d = (_one(getattr(mod, n)) for n in ("kernel_size", "stride", "padding", "dilation"))
            rf, j, c = g
            return rf + (k - 1) * d * j, j * s, c + ((k - 1) * d / 2 - p) * j

        g = step((1, 1, 0.0), m.conv1)
        geo = {"conv1": g}
        g = step(g, m.maxpool)
        for stage, blocks in self.stages.items():
            for b, blk in enumerate(blocks):
                for c in (blk.conv1, blk.conv2, blk.conv3):
                    g = step(g, c)
                geo[f"{stage}.{b}"] = g
        return geo

    def rf_box(self, point, row, col):
        """Receptive field of neuron (row, col) as pixel box [x0, y0, x1, y1) - not clipped to the image: the part
        outside is the zero padding the convolutions add."""
        rf, j, c = self.geo[point]
        h = (rf - 1) / 2
        cy, cx = c + row * j, c + col * j
        return [int(round(cx - h)), int(round(cy - h)), int(round(cx + h)) + 1, int(round(cy + h)) + 1]

    def describe(self):
        m = self.model
        blk = self.stages["layer1"][0]
        return dict(
            model=type(m).__name__, backbone=KEY, label=self.label, input=self.size, embedding_dim=self.dim,
            parameters=int(sum(p.numel() for p in m.parameters())),
            buffers=int(sum(b.numel() for b in m.buffers())),
            blocks={s: len(b) for s, b in self.stages.items()}, stage_output=self.stage_out,
            stem=f"conv1 {tuple(m.conv1.weight.shape)} stride {_one(m.conv1.stride)} -> bn1 -> ReLU -> maxpool "
                 f"{_one(m.maxpool.kernel_size)}x{_one(m.maxpool.kernel_size)} stride {_one(m.maxpool.stride)} "
                 f"padding {_one(m.maxpool.padding)}",
            bottleneck="conv1 1x1 -> bn1 -> ReLU -> conv2 3x3 (stride) -> bn2 -> ReLU -> conv3 1x1 -> bn3 -> + skip "
                       "(identity or 1x1 conv + bn) -> ReLU",
            relu_inplace_in_modules=bool(blk.relu.inplace), explicit_forward_max_error=self.forward_error,
            points={p: dict(module="conv1 + bn1 + relu" if p == "conv1" else p, shape=list(self.shapes[p]),
                            receptive_field=int(self.geo[p][0]), stride=int(self.geo[p][1])) for p in self.points})
