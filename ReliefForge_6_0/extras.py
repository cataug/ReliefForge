from study import *


def extras(out):
    data = []
    for i in range(500):
        z, t, a, meta = synth(240001 + i)
        raw = segment(z)
        for k, m in [("full", raw), ("strict", gated(raw))]:
            data.append(
                dict(case=i, method=k, detected=int(m.any()), **meta, **score(m, t))
            )
    df = pd.DataFrame(data)
    df.to_csv(out / "STATS/holdout_synthetic.csv", index=False)
    print("Independent procedural seeds, same generator")
    print(df.groupby(["negative", "method"])[["detected", "iou", "dice", "fpr"]].mean())
    f = out / "STATS/simulation.csv"
    if f.exists():
        a = pd.read_csv(f)
        a = a[(a.domain == "synthetic") & (a.negative == 0)]
        p = a.pivot(index="case", columns="method", values="iou")
        p = p.dropna()
        if len(p) >= 10:
            test = stats.friedmanchisquare(*p.to_numpy().T)
            (out / "STATS/friedman.json").write_text(
                json.dumps(
                    dict(
                        n=len(p),
                        methods=list(p),
                        stat=float(test.statistic),
                        p=float(test.pvalue),
                    )
                )
            )
