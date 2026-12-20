"""Profile-level out-of-specimen comparisons, deterministic CPU controls."""

from study import *


def learned(files, run, out, quick):
    from sklearn.decomposition import PCA
    from sklearn.neural_network import MLPRegressor
    from sklearn.model_selection import GroupKFold

    rows = []
    ys = []
    for f in files:
        if not (run / f.stem / "edges.csv").is_file():
            continue
        for line, l, r, ctx in itertools.islice(
            profiles(f, run, quick), 2 if quick else 24
        ):
            y = profile(line, l, r)
            ys.append(np.interp(np.linspace(0, 1, 64), np.linspace(0, 1, len(y)), y))
            rows.append(ctx)
    if len(set(r["group"] for r in rows)) < 5:
        return
    Y = np.array(ys)
    g = np.array([r["group"] for r in rows])
    results = []
    for fold, (tr, te) in enumerate(GroupKFold(5).split(Y, groups=g)):
        if set(g[tr]) & set(g[te]):
            raise ValueError("leakage")
        norm = max(1e-8, np.std(Y[tr]))
        for k in [4] if quick else [4, 8, 16, 32]:
            if k >= len(tr):
                continue
            for name in ["pca", "autoencoder"]:
                if name == "pca":
                    m = PCA(k, svd_solver="full").fit(Y[tr])
                    pred = m.inverse_transform(m.transform(Y[te]))
                else:
                    m = MLPRegressor(
                        hidden_layer_sizes=(k,),
                        activation="tanh",
                        solver="lbfgs",
                        random_state=42,
                        max_iter=150 if quick else 500,
                    )
                    m.fit(Y[tr] / norm, Y[tr] / norm)
                    pred = norm * m.predict(Y[te] / norm)
                for i, p in zip(te, pred):
                    results.append(
                        dict(
                            **rows[i],
                            method=name,
                            fold=fold,
                            k=k,
                            **props(np.maximum(p, 0), Y[i]),
                        )
                    )
    pd.DataFrame(results).to_csv(out / "STATS/learned_basis.csv", index=False)
