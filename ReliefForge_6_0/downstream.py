from study import *


def test_real(ti, run, out, quick):
    # DP-selected rows, so these are conditional diagnostics only.
    records = []
    for f in ti:
        folder = run / f.stem
        if not (folder / "edges.csv").exists():
            continue
        mats = {
            k: np.asarray(Image.open(folder / (k + ".png"))) == 1
            for k in ["local_otsu", "local_refine", "seg2_dp"]
        }
        for k, m in [("MASKS", "rf6"), ("STRICT", "strict")]:
            mats[m] = (
                np.asarray(Image.open(out / k / (f.stem + "_" + sha(f)[:10] + ".png")))
                == 1
            )
        for row, l, r, ctx in itertools.islice(
            profiles(f, run, quick), 2 if quick else 24
        ):
            left = max(0, l - 18)
            right = min(len(row), r + 18)
            # Fixed DP support and fixed flanks for every method's evaluation only.
            gt = profile(row, l, r)
            for name, mask in mats.items():
                m = (mask if ctx["direction"] == "V" else mask.T)[
                    ctx["row"], left:right
                ]
                span = interval(m)
                if span:
                    u, v = np.array(span) + left
                    q = profile(row, u, v)
                else:
                    q = None
                usable = q is not None and q.max() > 1e-8
                if usable:
                    pool, ch = choose(q)
                for alg in ["quartic", "spline", "bern", "adaptive", "constrained"]:
                    pred = np.zeros_like(gt)
                    if usable:
                        j = {
                            "quartic": 0,
                            "spline": next(
                                i
                                for i, vv in enumerate(pool)
                                if vv[0]["method"] == "spline"
                            ),
                            "bern": next(
                                i
                                for i, vv in enumerate(pool)
                                if vv[0]["method"] == "bern"
                            ),
                            "adaptive": ch["unconstrained"],
                            "constrained": ch["full"],
                        }[alg]
                        p = pool[j][1]
                        if min(v, r) > max(u, l):
                            pred[max(l, u) - l : min(r, v) - l] = p[
                                max(l, u) - u : min(r, v) - u
                            ]
                    records.append(
                        dict(
                            **ctx,
                            method=name,
                            fit=alg,
                            usable=int(usable),
                            width_um=(v - u) * ctx["step"] if usable else 0,
                            **props(pred, gt),
                        )
                    )
    pd.DataFrame(records).to_csv(out / "STATS/conditional_real.csv", index=False)
