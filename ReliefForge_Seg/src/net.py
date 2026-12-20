"""Small stride-8 model. No encoder downloads. Auxiliary targets only for the groove task."""

from functools import lru_cache

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from scipy import ndimage as nd
from torch import nn

from base import check, item
from experiment import targets
from geometry import fields, flatten, norm


def compatible(r, mode, deploy=False):
    a, z = r["has_rgb"], r["has_z"]
    if mode == "rgb" or (mode == "distill" and deploy):
        return a
    if mode == "height":
        return z
    if mode in ("fusion", "distill"):
        return z and a and r.get("registered", False)
    return z or a


def sample(root, r, mode, labels=None, weak=False, deploy=False):
    check(compatible(r, mode, deploy), "Incompatible modality " + r["id"])
    q = item(root, r)
    h, w = r["shape"]
    x = np.zeros((9, h, w), np.float32)
    has_z = r["has_z"] and mode != "rgb" and not (deploy and mode == "distill")
    has_a = r["has_rgb"] and mode != "height" and (not has_z or r.get("registered", False))
    if has_a:
        x[:3] = np.array(Image.open(q / "rgb.png")).transpose(2, 0, 1) / 127.5 - 1
        x[7] = 1
    v = np.ones((h, w), bool)
    if has_z:
        with np.load(q / "geometry.npz", allow_pickle=False) as d:
            z = d["z"]
        v = np.isfinite(z)
        f = flatten(z)
        sm = nd.gaussian_filter(f, 1.4)
        channels = [
            f,
            nd.gaussian_gradient_magnitude(f, 1.4),
            nd.laplace(sm),
            nd.gaussian_filter(f, 16) - sm,
        ]
        for j, c in enumerate(channels):
            x[j + 3] = np.where(v, 2 * norm(c, v) - 1, 0)
        x[8] = v
    if deploy:
        return x, None, None
    if r["has_z"]:
        v = np.asarray(Image.open(q / "valid.png")) > 0
    kind, y = targets(root, r, labels, weak, v)
    return x, y, kind


def block(ci, co):
    return nn.Sequential(
        nn.Conv2d(ci, co, 3, padding=1, bias=False),
        nn.GroupNorm(4, co),
        nn.SiLU(),
        nn.Conv2d(co, co, 3, padding=1, bias=False),
        nn.GroupNorm(4, co),
        nn.SiLU(),
    )


class Compact(nn.Module):
    def __init__(self, n, geo):
        super().__init__()
        self.stemA = nn.Conv2d(3, 12, 3, padding=1)
        self.stemZ = nn.Conv2d(4, 12, 3, padding=1)
        self.enc = nn.ModuleList([block(12, 12), block(12, 24), block(24, 48), block(48, 72)])
        self.dec = nn.ModuleList([block(120, 48), block(72, 24), block(36, 12)])
        self.head = nn.Conv2d(12, n, 1)
        self.aux = nn.Conv2d(12, 5, 1) if geo else None

    def forward(self, x):
        a, b = x[:, 7:8], x[:, 8:9]
        h = (self.stemA(x[:, :3]) * a + self.stemZ(x[:, 3:7]) * b) / (a + b).clamp_min(1)
        skips = []
        for i, m in enumerate(self.enc):
            h = m(h)
            if i < 3:
                skips.append(h)
                h = F.max_pool2d(h, 2)
        for m, s in zip(self.dec, reversed(skips)):
            h = m(
                torch.cat(
                    (F.interpolate(h, s.shape[-2:], mode="bilinear", align_corners=False), s), 1
                )
            )
        logits = self.head(h)
        return torch.cat([logits, self.aux(h)], 1) if self.aux is not None else logits


def model(name, n):
    if name in ["unet", "geo", "edge"]:
        check(n == 1 or name == "unet", "VISION defect labels only supervise masks")
        return Compact(n, name != "unet")
    import segmentation_models_pytorch as smp

    cls = {"unetpp": smp.UnetPlusPlus, "deeplab": smp.DeepLabV3Plus, "segformer": smp.Segformer}[
        name
    ]
    return cls(
        encoder_name="mit_b0" if name == "segformer" else "resnet18",
        encoder_weights=None,
        in_channels=9,
        classes=n,
    )


def gf(y):
    f = fields(y == 1, y != 255)
    a = np.nan_to_num(f["theta_rad"])
    return np.stack(
        [
            f["boundary"],
            f["centerline"],
            np.minimum(f["distance_px"] / 16, 1),
            np.cos(2 * a),
            np.sin(2 * a),
        ]
    ).astype("f4")


def mask_loss(p, y, w):
    # w masks void regions. Soft Dice on positive channels, focal BCE on every observed pixel.
    u = torch.sigmoid(p)
    pt = torch.where(y > 0, u, 1 - u)
    bce = F.binary_cross_entropy_with_logits(p, y, reduction="none") * (1 - pt).square() * w
    axes = (2, 3)
    f = bce.sum(axes) / w.sum(axes).clamp_min(1)
    d = 1 - (2 * (w * u * y).sum(axes) + 1) / ((w * (u + y)).sum(axes) + 1)
    return f.mean() + 0.8 * (d * ((w * y).sum(axes) > 0)).mean()


def loss(p, lab, x, aux, name):
    n = lab.shape[1]
    m = p[:, :n]
    valid = (lab != 255).float()
    y = (lab == 1).float()
    L = mask_loss(m, y, valid)
    if name not in ["geo", "edge"]:
        return L
    q = p[:, 1:]
    # Exclude an artificial crop margin and neighbourhood of unknown regions.
    w = 1 - F.max_pool2d(1 - valid, 5, stride=1, padding=2)
    w[:, :, :3] = 0
    w[:, :, -3:] = 0
    w[:, :, :, :3] = 0
    w[:, :, :, -3:] = 0
    L = L + 0.20 * mask_loss(q[:, :1], aux[:, :1], w)
    if name == "edge":
        return L
    L = L + 0.20 * mask_loss(q[:, 1:2], aux[:, 1:2], w)
    area = (w * y).sum().clamp_min(1)
    dist = F.smooth_l1_loss(q[:, 2:3].sigmoid(), aux[:, 2:3], reduction="none", beta=0.1)
    orientation = 1 - (F.normalize(q[:, 3:], dim=1) * aux[:, 3:]).sum(1, keepdim=True)
    # Coupling: predicted skeleton should live inside the mask.
    u = m.sigmoid()
    outside = q[:, 1:2].sigmoid() * (1 - u)
    L = (
        L
        + 0.12 * (dist * w * y).sum() / area
        + 0.05 * (orientation * w * y).sum() / area
        + 0.05 * (outside * w).mean()
    )
    # Soft projected width and positive residual mass, averaged over both axes.
    # This regularises mask shape and is not an absolute metrology target.
    for a in [2, 3]:
        for weight in [w, w * x[:, 8:9] * x[:, 6:7].relu()]:
            den = weight.sum(a).clamp_min(1.0)
            L = L + 0.15 * ((weight * (u - y)).sum(a) / den).abs().mean()
    return L


def positions(n, k):
    return sorted(set(list(range(0, n - k + 1, max(1, k * 3 // 4))) + [n - k]))


@torch.no_grad()
def infer(net, x, k, device, n, extra=False):
    net.eval()
    h, w = x.shape[-2:]
    x = np.pad(x, ((0, 0), (0, max(0, k - h)), (0, max(0, k - w))), mode="edge")
    H, W = x.shape[-2:]
    s = np.maximum(0.08, np.hanning(k)).astype("f4")
    win = s[:, None] * s[None]
    denom = np.zeros((H, W), "f4")
    out = None
    for i in positions(H, k):
        for j in positions(W, k):
            a = torch.from_numpy(np.ascontiguousarray(x[None, :, i : i + k, j : j + k])).to(device)
            q = net(a)[0].float().cpu().numpy()
            if out is None:
                out = np.zeros((len(q) if extra else n, H, W), "f4")
            out[:, i : i + k, j : j + k] += q[: len(out)] * win
            denom[i : i + k, j : j + k] += win
    z = out[:, :h, :w] / denom[None, :h, :w]
    check(np.isfinite(z).all() and (denom > 0).all(), "Invalid tiled inference")
    z[:n] = 1 / (1 + np.exp(-np.clip(z[:n], -60, 60)))
    return z


class Patches:
    def __init__(self, root, rr, cfg, labels):
        self.rr = rr
        self.k = cfg["tile"]
        self.geo = cfg["model"] in ("geo", "edge")
        # Bound the cache by the largest full image in this training split.
        pixels = max(int(np.prod(r["shape"])) for r in rr)
        cache = max(1, min(len(rr), int(480 * 2**20 / (pixels * 44))))

        @lru_cache(maxsize=cache)
        def get(i):
            x, y, _ = sample(root, rr[i], cfg["mode"], labels, cfg["weak"])
            k = self.k
            h, w = x.shape[-2:]
            spec = ((0, 0), (0, max(0, k - h)), (0, max(0, k - w)))
            return np.pad(x, spec, mode="edge"), np.pad(y, spec, constant_values=255)

        self.get = get
        self.by = [[] for _ in range(cfg["n"])]
        for i, r in enumerate(rr):
            for j in r["positive_classes"]:
                self.by[j].append(i)
        self.active = [j for j, t in enumerate(self.by) if t]
        check(self.active, "No positive train pixels")

    def one(self, rng):
        k = self.k
        for _ in range(32):
            cls = int(rng.choice(self.active)) if rng.random() < 0.67 else None
            i = (
                int(rng.choice(self.by[cls]))
                if cls is not None
                else int(rng.integers(len(self.rr)))
            )
            x, y = self.get(i)
            h, w = x.shape[-2:]
            if cls is not None:
                rows, cols = np.nonzero(y[cls] == 1)
                p = rng.integers(len(rows))
                a, b = [
                    int(np.clip(u - rng.integers(k // 5, 4 * k // 5), 0, v - k))
                    for u, v in [(rows[p], h), (cols[p], w)]
                ]
            else:
                a = int(rng.integers(h - k + 1))
                b = int(rng.integers(w - k + 1))
            crop = y[:, a : a + k, b : b + k]
            if (crop != 255).any():
                break
        else:
            raise ValueError("No valid supervision in sampled patches")
        rot = rng.integers(4)
        flip = rng.choice([1, -1])

        def aug(a):
            return np.rot90(a, rot, axes=(-2, -1))[:, :, ::flip].copy()

        X, Y = aug(x[:, a : a + k, b : b + k]), aug(crop)
        return X, Y, gf(Y[0]) if self.geo else np.empty((0,), dtype="f4")

    def batch(self, rng, count, device):
        a = [self.one(rng) for _ in range(count)]
        return [torch.from_numpy(np.stack(xs)).to(device) for xs in zip(*a)]
