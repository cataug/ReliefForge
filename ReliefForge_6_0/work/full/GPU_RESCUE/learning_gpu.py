import os, random, time, traceback
import numpy as np, pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from surface import score, synth
from pathlib import Path


class Compact(nn.Module):
    def __init__(self, k, attention=False):
        super().__init__()

        def block(c, n):
            return nn.Sequential(
                nn.Conv2d(c, n, 3, padding=1),
                nn.GroupNorm(4, n),
                nn.SiLU(),
                nn.Conv2d(n, n, 3, padding=1),
                nn.GroupNorm(4, n),
                nn.SiLU(),
            )

        self.a = block(3, 24)
        self.b = block(24, 48)
        self.c = block(48, 96)
        self.d = block(144, 48)
        self.e = block(72, 24)
        self.f = nn.Conv2d(24, k, 1)
        self.g1 = nn.Conv2d(96, 48, 1) if attention else None
        self.g2 = nn.Conv2d(48, 24, 1) if attention else None

    def forward(self, x):
        a = self.a(x)
        b = self.b(F.max_pool2d(a, 2))
        c = self.c(F.max_pool2d(b, 2))

        def join(y, z, g):
            y = F.interpolate(y, size=z.shape[2:], mode="bilinear", align_corners=False)
            return torch.cat([y, z if g is None else z * torch.sigmoid(g(y))], 1)

        return self.f(self.e(join(self.d(join(c, b, self.g1)), a, self.g2)))


def model(m, k):
    if m in ["unet", "attention"]:
        return Compact(k, m == "attention")
    if m in ["segformer0", "segformer2"]:
        from transformers import SegformerConfig, SegformerForSemanticSegmentation

        config = SegformerConfig(
            num_labels=k,
            **(
                dict(hidden_sizes=[64, 128, 320, 512], depths=[3, 4, 6, 3])
                if m.endswith("2")
                else {}
            ),
        )
        return SegformerForSemanticSegmentation(config)
    if m in ["dinov2", "dinov3"]:
        import timm

        class Head(nn.Module):
            def __init__(self):
                super().__init__()
                name = {
                    "dinov2": "vit_small_patch14_dinov2.lvd142m",
                    "dinov3": "convnext_tiny.dinov3_lvd1689m",
                }[m]
                self.net = timm.create_model(
                    name,
                    pretrained=True,
                    features_only=True,
                    out_indices=(-1,),
                    **({"img_size": 224} if m == "dinov2" else {}),
                ).requires_grad_(False)
                self.decoder = nn.Sequential(
                    nn.Conv2d(self.net.feature_info.channels()[-1], 96, 1),
                    nn.GELU(),
                    nn.Conv2d(96, k, 1),
                )

            def forward(self, x):
                self.net.eval()
                return self.decoder(self.net(x)[-1])

        return Head()
    import segmentation_models_pytorch as smp

    if m == "convnext":
        return smp.Unet(
            encoder_name="tu-convnext_tiny", encoder_weights=None, classes=k
        )
    return getattr(smp, m)(encoder_name="resnet18", encoder_weights=None, classes=k)


def tile(src, i, seed, train=True):
    rng = np.random.default_rng(seed)
    if src is None:
        z, m, _, _ = synth(i, n=224)
        return np.stack([z] * 3).astype("float32"), m[None].astype("float32")
    with np.load(src) as f:
        x = f["image"]
        y = f["mask"]
    if train:
        ys, xs = np.where(y.any(0))
        if len(ys) and rng.random() < 0.65:
            j = rng.integers(len(ys))
            a, b = ys[j], xs[j]
        else:
            a, b = [rng.integers(n) for n in x.shape[:2]]
        a, b = [
            max(0, min(s - 224, u - rng.integers(30, 194)))
            for u, s in zip([a, b], x.shape)
        ]
        x = x[a : a + 224, b : b + 224]
        y = y[:, a : a + 224, b : b + 224]
    return (
        x.transpose(2, 0, 1).astype("float32") / 255.0
        - np.array([0.485, 0.456, 0.406], dtype="float32")[:, None, None]
    ) / 0.225, y.astype("float32")


def predict(net, x):
    o = net(x)
    return F.interpolate(
        o.logits if hasattr(o, "logits") else o,
        size=x.shape[-2:],
        mode="bilinear",
        align_corners=False,
    )


def run(root, out, quick):
    os.environ["HF_HUB_OFFLINE"] = "1"
    if not torch.cuda.is_available():
        raise RuntimeError("No CUDA. Run CPU study independently.")
    torch.set_num_threads(2)
    folder = out / "MODELS"
    folder.mkdir(exist_ok=True)
    jobs = []
    names = [
        "unet",
        "attention",
        "UnetPlusPlus",
        "FPN",
        "DeepLabV3Plus",
        "segformer0",
        "segformer2",
        "convnext",
        "dinov2",
        "dinov3",
    ]
    for task in ["synthetic", "vision"]:
        if task == "vision":
            v = pd.read_csv(out / "STATS/vision.csv")
            if v.groupby("digest").split.nunique().max() > 1:
                raise ValueError("split leakage")
        for m in names[: 1 if quick else None]:
            for seed in range(1 if quick else 3):
                jobs.append((task, m, seed))
    for j, (task, m, seed) in enumerate(jobs, 1):
        key = f"{task}_{m}_{seed}"
        path = folder / (key + ".csv")
        if path.exists():
            continue
        print(f"[GPU {j}/{len(jobs)}]", key)
        if torch.cuda.mem_get_info()[0] < 10 * 2**30:
            raise RuntimeError("GPU needs >=10 GiB free, rerun neural later")
        try:
            fit(task, m, seed, folder, path, quick)
            (folder / (key + ".error")).unlink(missing_ok=True)
        except Exception:
            (folder / (key + ".error")).write_text(traceback.format_exc())
            print(traceback.format_exc())
        torch.cuda.empty_cache()
    files = list(folder.glob("*.csv"))
    if files:
        pd.concat([pd.read_csv(p) for p in files]).to_csv(
            out / "STATS/neural.csv", index=False
        )
    if list(folder.glob("*.error")):
        raise RuntimeError("Incomplete training, inspect MODELS/*.error")


def fit(task, m, seed, folder, path, quick):
    random.seed(seed)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    torch.cuda.reset_peak_memory_stats()
    vision = task == "vision"
    k = 2 if vision else 1
    tr = (
        list(sorted((folder.parent / "VISION").glob("train_*.npz")))
        if vision
        else [None]
    )
    te = (
        list(sorted((folder.parent / "VISION").glob("val_*.npz")))
        if vision
        else [None] * (3 if quick else 64)
    )
    if not tr or not te:
        raise ValueError("missing data")
    net = model(m, k).cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=0.0003)
    checkpoint = path.with_suffix(".pt")
    start = 0
    if checkpoint.exists():
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        net.load_state_dict(state["net"])
        opt.load_state_dict(state["opt"])
        start = state["step"]
        rng.bit_generator.state = state["rng"]
        torch.set_rng_state(state["cpu"])
        if state.get("cuda") is not None:
            torch.cuda.set_rng_state(state["cuda"])
        print(
            "[RESUME GPU]",
            checkpoint.name,
            "step", start,
            flush=True
        )
    t = time.perf_counter()
    steps = 5 if quick else 1200
    for j in range(start, steps):
        x, y = tile(tr[rng.integers(len(tr))], 50000 + j, seed * 100000 + j)
        X = torch.from_numpy(x[None]).cuda()
        Y = torch.from_numpy(y[None]).cuda()

        if m == "DeepLabV3Plus":
            x2, y2 = tile(
                tr[rng.integers(len(tr))],
                90000 + j,
                seed * 100000 + 50000 + j
            )

            X = torch.cat([
                X,
                torch.from_numpy(x2[None]).cuda()
            ], dim=0)

            Y = torch.cat([
                Y,
                torch.from_numpy(y2[None]).cuda()
            ], dim=0)

        opt.zero_grad(set_to_none=True)
        logits = predict(net, X)
        p = logits.sigmoid()
        loss = (
            F.binary_cross_entropy_with_logits(
                logits, Y, pos_weight=X.new_tensor([12.0 if vision else 2.0])
            )
            + 1
            - (2 * (p * Y).sum() + 1) / (p.sum() + Y.sum() + 1)
        )
        if not torch.isfinite(loss):
            raise ValueError("nonfinite loss")
        loss.backward()
        opt.step()
        if (j + 1) % 50 == 0 or j + 1 == steps:
            print(m, j + 1, steps, float(loss.detach()))
            torch.save(
                dict(
                    net=net.state_dict(),
                    opt=opt.state_dict(),
                    step=j + 1,
                    rng=rng.bit_generator.state,
                    cpu=torch.get_rng_state(),
                    cuda=torch.cuda.get_rng_state(),
                ),
                checkpoint.with_suffix(".tmp"),
            )
            checkpoint.with_suffix(".tmp").replace(checkpoint)
    rows = []
    net.eval()
    with torch.no_grad():
        for i, src in enumerate(te):
            x, y = tile(src, 70000 + i, seed, False)
            h, w = y.shape[-2:]
            p = np.zeros_like(y)
            for u in range(0, h, 224):
                for v in range(0, w, 224):
                    X = torch.from_numpy(x[None, :, u : u + 224, v : v + 224]).cuda()
                    a, b = X.shape[-2:]
                    p[:, u : u + a, v : v + b] = (
                        predict(net, F.pad(X, (0, 224 - b, 0, 224 - a)))
                        .sigmoid()[0, :, :a, :b]
                        .cpu()
                        .numpy()
                    )
            for c in range(k):
                rows.append(
                    dict(
                        task=task,
                        method=m,
                        seed=seed,
                        uid=src.stem if vision else str(i),
                        channel=c,
                        seconds=time.perf_counter() - t,
                        vram=torch.cuda.max_memory_allocated(),
                        **score(p[c] > 0.5, y[c] > 0),
                    )
                )
    pd.DataFrame(rows).to_csv(path.with_suffix(".partial"), index=False)
    path.with_suffix(".partial").replace(path)
