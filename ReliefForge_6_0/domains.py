from study import *
import tarfile, io


def key(f):
    return re.sub(
        r"(?:rgb|height|color|topography|texture|depth|image|intensity)|[^a-z0-9]",
        "",
        str(f.with_suffix("")).lower(),
    )


def prep_micro(root, out, micro, rgb, quick):
    pairs = {}
    for f in rgb:
        pairs.setdefault(key(f), []).append(f)
    meta = {}
    for p in (root / "MicroTopo").rglob("*.csv"):
        try:
            a = pd.read_csv(p, sep=None, engine="python", encoding="utf-8-sig")
            for name in ["material", "process", "group"]:
                c = next((k for k in a if name in k.lower()), None)
                if c:
                    for col in a.select_dtypes(include="object"):
                        for uid, v in zip(a[col], a[c]):
                            if str(uid).lower().endswith(".npy"):
                                meta.setdefault(Path(str(uid)).name, {})[name] = v
        except (ValueError, UnicodeError):
            continue
    rows = []
    for f in rgb:
        a = np.load(f)
        if a.ndim != 3 or a.shape[-1] < 3:
            continue
        g = np.mean(a[..., :3], axis=2)
        r = segment(g)
        uid = f.stem + "_" + sha(f)[:10]
        write_mask(out / "RGB" / (uid + ".png"), r, np.isfinite(g))
        rows.append(dict(file=str(f), uid=uid, foreground=r.mean()))
    pd.DataFrame(rows).to_csv(out / "STATS/rgb.csv", index=False)
    rows = []
    for f in micro:
        r = dict(file=str(f), **meta.get(f.name, {}))
        matches = pairs.get(key(f), [])
        if len(matches) == 1:
            z = load(f)[0]
            g = np.mean(np.load(matches[0])[..., :3], axis=2)
            r["rgb"] = str(matches[0])
            if z.shape == g.shape:

                def gradient(a):
                    return np.hypot(*np.gradient(nd.gaussian_filter(fill(a), 1.5)))

                x = gradient(z)
                y = gradient(g)
                corr = lambda u, v: float(
                    np.corrcoef(u[::3, ::3].ravel(), v[::3, ::3].ravel())[0, 1]
                )
                c = corr(x, y)
                control = max(
                    corr(x, np.roll(y, d, axis=a)) for a in range(2) for d in [-12, 12]
                )
                r.update(
                    corr=c, control=control, screen=int(c > 0.15 and c - control > 0.05)
                )
                if r["screen"]:
                    a = segment(z)
                    b = segment(g)
                    for m, p in [
                        ("early", segment(z + (g - np.median(g)) / scale(g))),
                        ("union", a | b),
                        ("agreement", a & b),
                        ("guided", a | (b & nd.binary_dilation(a, iterations=2))),
                    ]:
                        r[m] = p.mean()
                        write_mask(
                            out / "FUSION" / m / (f.stem + "_" + sha(f)[:10] + ".png"),
                            p,
                            np.isfinite(z),
                        )
        rows.append(r)
    pd.DataFrame(rows).to_csv(out / "STATS/pair_screen.csv", index=False)


def vision(archive, out, quick):
    folder = out / "VISION"
    folder.mkdir(exist_ok=True)
    records = []
    scores = []
    with tarfile.open(archive, "r:*") as tar:
        files = {f.name: f for f in tar if f.isfile()}
        for name, f in files.items():
            if not name.lower().endswith(".json"):
                continue
            co = json.load(tar.extractfile(f))
            if not isinstance(co, dict) or "images" not in co or "categories" not in co:
                continue
            split = next(
                (s for s in ["inference", "train", "val"] if s in name.lower()), None
            )
            if not split:
                continue
            labels = {int(k["id"]): k["name"] for k in co["categories"]}
            ann = {}
            for a in co.get("annotations", []):
                ann.setdefault(a["image_id"], []).append(a)
            for x in co["images"][: 3 if quick else None]:
                nm = x["file_name"].replace("\\", "/").lstrip("./")
                cand = [
                    n
                    for n in files
                    if (n.endswith("/" + nm) or n == nm) and split in n.lower()
                ]
                if len(cand) != 1:
                    cand = [
                        n
                        for n in files
                        if Path(n).name == Path(nm).name and split in n.lower()
                    ]
                if len(cand) != 1:
                    raise ValueError(("Ambiguous COCO path", nm, cand[:4]))
                img = np.asarray(
                    Image.open(
                        io.BytesIO(tar.extractfile(files[cand[0]]).read())
                    ).convert("RGB")
                )
                h, w = img.shape[:2]
                if (w, h) != (x["width"], x["height"]):
                    raise ValueError(nm)
                masks = np.zeros((2, h, w), np.uint8)
                for a in ann.get(x["id"], []):
                    k = ["s_burr", "s_scratch"].index(labels[a["category_id"]])
                    seg = a.get("segmentation")
                    if not seg:
                        raise ValueError("Missing COCO segmentation " + nm)
                    if isinstance(seg, list):
                        q = Image.new("L", (w, h))
                        dr = ImageDraw.Draw(q)
                        for poly in seg:
                            dr.polygon(poly, fill=1)
                        masks[k] |= np.asarray(q)
                    else:
                        from pycocotools import mask

                        masks[k] |= mask.decode(
                            mask.frPyObjects(seg, h, w)
                            if isinstance(seg["counts"], list)
                            else seg
                        )
                uid = split + "_" + str(x["id"])
                g = img.mean(2)
                response = abs(g - nd.gaussian_filter(g, 4))
                p = clean(
                    response > max(otsu(response), np.percentile(response, 99.5)), 8
                )
                write_mask(folder / (uid + ".png"), p, np.ones_like(p))
                if split != "inference":
                    np.savez_compressed(folder / (uid + ".npz"), image=img, mask=masks)
                    scores.append(
                        dict(
                            uid=uid,
                            split=split,
                            method="contrast_union",
                            **score(p, masks.any(0)),
                        )
                    )
                records.append(
                    dict(
                        uid=uid,
                        split=split,
                        file=cand[0],
                        digest=hashlib.sha256(img.tobytes()).hexdigest(),
                        fraction=p.mean(),
                    )
                )
                if len(records) % 25 == 0:
                    print("VISION", len(records))
    d = pd.DataFrame(records)
    d.to_csv(out / "STATS/vision.csv", index=False)
    pd.DataFrame(scores).to_csv(out / "STATS/defects.csv", index=False)
    if not quick and d.split.value_counts().to_dict() != {
        "train": 50,
        "val": 49,
        "inference": 563,
    }:
        raise ValueError("Unexpected COCO split counts")
    if d.groupby("digest").split.nunique().max() > 1:
        raise ValueError("Duplicate pixels across splits")


def domains(root, out, micro, rgb, quick):
    if micro or rgb:
        prep_micro(root, out, micro, rgb, quick)
    archives = list((root / "VISION").rglob("*.gz"))
    if len(archives) == 1:
        vision(archives[0], out, quick)
    else:
        print("VISION unavailable or ambiguous")


def transfer(root, out, quick):
    # Train an extra-trees baseline to localize injected grooves, never using test backgrounds.
    from sklearn.ensemble import ExtraTreesClassifier

    data = pd.read_csv(out / "STATS/maps.csv")
    data = data[data.method == "full"].copy()
    a = out / "STATS/pair_screen.csv"
    if a.exists() and a.stat().st_size > 4:
        data = data.merge(pd.read_csv(a), how="left", on="file")
    for col in ["material", "process", "group"]:
        if col not in data:
            data[col] = None
    sample = []
    for i, r in enumerate(data.itertuples()):
        f = Path(r.file)
        ti = f.suffix == ".sur"
        family = f.stem.split("_")[0] if ti else r.group
        material = "Ti" if ti else r.material
        process = ("Laser" if f.stem.startswith("LA") else "EDM") if ti else r.process
        if not ti:
            for field, items in [
                (
                    "material",
                    ["Al2O3", "Aluminum", "PVC", "Nickel-plated-steel", "Steel"],
                ),
                (
                    "process",
                    "Circumferential-milling Face-milling Flat-lapping Grinding Honing Horizontal-milling Lapping Longitudinal-turning Milling Polishing Reaming Shot-peening Spark-erosion Surface-grinding Thermal-Spraying Turning".split(),
                ),
            ]:
                hits = [s for s in items if s.lower() in str(f).lower()]
                if hits:
                    if field == "material" and pd.isna(material):
                        material = max(hits, key=len)
                    if field == "process" and pd.isna(process):
                        process = max(hits, key=len)
        z = load(f)[0]
        z = z / scale(z)
        b, m, _, _ = synth(i + 30000, z)
        features = np.stack(
            [nd.gaussian_filter(b, s) - b for s in (1, 3, 7, 15)]
            + [nd.gaussian_laplace(b, 2), nd.grey_closing(b, size=17) - b],
            -1,
        )
        ix = np.random.default_rng(i).choice(b.size, 256, replace=False)
        sample.append(
            (
                features.reshape(-1, 6).astype("float32"),
                m,
                ix,
                dict(
                    file=r.file,
                    group=family,
                    process=process,
                    material=material,
                    domain="Ti" if ti else "Micro",
                ),
            )
        )
    rows = []
    for attr in ["group", "process", "material", "domain"]:
        levels = sorted(
            set(
                str(r[attr])
                for *_, r in sample
                if pd.notna(r[attr]) and (attr != "group" or r["domain"] == "Ti")
            )
        )
        for label in levels:
            base = [
                v
                for v in sample
                if (attr != "group" or v[3]["domain"] == "Ti") and pd.notna(v[3][attr])
            ]
            tr = [v for v in base if str(v[3][attr]) != label]
            te = [v for v in base if str(v[3][attr]) == label]
            if not tr:
                continue
            clf = ExtraTreesClassifier(
                n_estimators=8 if quick else 24,
                min_samples_leaf=4,
                random_state=42,
                n_jobs=1,
            )
            clf.fit(
                np.vstack([x[ix] for x, m, ix, r in tr]),
                np.concatenate([m.ravel()[ix] for x, m, ix, r in tr]),
            )
            for x, m, ix, r in te:
                p = clf.predict(x).reshape(m.shape)
                rows.append(
                    dict(
                        **r, scheme=attr, held=label, train_maps=len(tr), **score(p, m)
                    )
                )
    pd.DataFrame(rows).to_csv(out / "STATS/transfer.csv", index=False)
