import numpy as np

from geometry import propose
from metrics import score
from run import METHODS


def make(seed=14, slope=0.025):
    y, x = np.indices((512, 512)) * 1.65
    d = lambda a: abs((a + 5) % 300 - 150)
    h = 1 - ((d(y - slope * x)) / 21) ** 2
    v = 1 - (d(x + slope * y) / 17) ** 2
    v[(y > 215) & (y < 265)] = -1
    depth = np.maximum(np.maximum(h, v), 0)
    z = (
        10.0
        + 0.003 * x
        - 0.001 * y
        - 6 * depth
        + np.random.default_rng(seed).normal(0, 0.15, x.shape)
    )
    z[50:70, 70:90] = np.nan
    return z.astype("f4"), (depth > 0).astype("u1")


if __name__ == "__main__":
    for i in [0, 0.025]:
        z, g = make(slope=i)
        obj, t, _ = propose(z, None, 1.65, 1.65, True)
        print(i, {k: round(score(obj[k], g, obj["valid"])["dice"], 3) for k in METHODS})
