"""Confirm disjoint folds, unique out-of-fold predictions, integrity and unknown pixels."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np
from PIL import Image

from base import check, item, read, sha, verify

root, nn = map(Path, sys.argv[1:3])
verify(root)
verify(nn)
plan = read(nn / "plan.json")
check(sha(root / "FILES.sha256") == plan["input"], "input mismatch")
rr = {r["id"]: r for r in read(root / "records.json")}
for name in plan["models"]:
    seen = set()
    for j in plan["which"]:
        p = nn / name / ("fold%d" % j)
        verify(p)
        groups = read(p / "plan.json")["splits"]
        a, b, c = [set(rr[k]["group"] for k in groups[role]) for role in ["train", "val", "test"]]
        check(not (a & b or b & c or a & c), "group overlap")
        check(
            set(read(p / "calibration.json")["used"]) <= set(groups["val"]), "invalid calibration"
        )
        for k in groups["test"]:
            check(k not in seen, "multiple predictions")
            seen.add(k)
            arr = np.array(Image.open(p / "predictions" / k / "groove.png"))
            v = np.array(Image.open(item(root, rr[k]) / "valid.png")) > 0
            check(
                arr.shape == v.shape
                and np.isin(arr, [0, 1, 255]).all()
                and np.array_equal(arr == 255, ~v),
                "wrong mask",
            )
    check(seen == {i for i in rr if rr[i]["domain"] == "ti"}, "incomplete Ti coverage")
    print("PASS", name, len(seen), "maps", len(plan["which"]), "folds")
