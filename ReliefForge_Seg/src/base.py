"""Small common routines. No downloads or global changes to the host."""

import contextlib
import csv
import fcntl
import hashlib
import io
import json
import platform
import re
import signal
import sys
import time
from pathlib import Path

import numpy as np
import scipy
from PIL import Image
from PIL import __version__ as pillow

ROOT = Path(__file__).resolve().parents[1]
REF = ROOT / "reference"


def check(a, msg):
    if not a:
        raise ValueError(msg)


def ident(t):
    s = re.sub("[^0-9A-Za-z._-]+", "_", str(t)).strip("._")[:110]
    check(bool(s), "empty or unsafe identifier")
    return s


def sha(p):
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for b in iter(lambda: f.read(1048576), b""):
            h.update(b)
    return h.hexdigest()


def digest(b):
    return hashlib.sha256(b).hexdigest()


def signature(x):
    return digest(json.dumps(x, sort_keys=True, ensure_ascii=False).encode())


def read(p):
    return json.loads(Path(p).read_text("utf8"))


def rows(p):
    with open(p, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def atomic(p, b):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    t = p.with_name("." + p.name + ".part")
    t.write_bytes(b if isinstance(b, bytes) else b.encode("utf8"))
    t.replace(p)


def js(p, d):
    atomic(p, json.dumps(d, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def table(p, rs):
    a = io.StringIO()
    w = csv.DictWriter(a, list(dict.fromkeys(k for r in rs for k in r)), lineterminator="\n")
    w.writeheader()
    w.writerows(rs)
    atomic(p, a.getvalue())


def npz(p, **d):
    b = io.BytesIO()
    np.savez_compressed(b, **d)
    atomic(p, b.getvalue())


def arrayfile(p):
    with np.load(p, allow_pickle=False) as d:
        return {k: d[k] for k in d.files}


def png(a):
    s = io.BytesIO()
    Image.fromarray(np.asarray(a)).save(s, format="PNG")
    return s.getvalue()


def pic(p, a):
    atomic(p, png(a))


def runtime():
    return dict(
        python=sys.version.split()[0],
        platform=platform.platform(),
        numpy=np.__version__,
        scipy=scipy.__version__,
        pillow=pillow,
    )


def log(*a):
    print(time.strftime("[%T]"), *a, flush=True)


def index(root):
    return {
        p.relative_to(root).as_posix(): sha(p)
        for p in sorted(root.rglob("*"))
        if p.is_file()
        and p.name != "FILES.sha256"
        and not p.name.endswith(".part")
        and "__pycache__" not in p.parts
    }


def seal(root):
    atomic(root / "FILES.sha256", "".join(h + "  " + p + "\n" for p, h in index(root).items()))


def verify(root):
    listed = {
        n: h
        for h, n in (s.split("  ", 1) for s in (root / "FILES.sha256").read_text().splitlines())
    }
    check(bool(listed) and listed == index(root), "File list or checksums differ: " + str(root))


def source_id():
    return signature({d: index(ROOT / d) for d in ["src", "reference"]})


@contextlib.contextmanager
def lock(d):
    d.mkdir(exist_ok=True, parents=True)
    with (d.parent / ("." + d.name + ".lock")).open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


@contextlib.contextmanager
def alarm(seconds):
    def fail(*_):
        raise TimeoutError("time limit reached")

    prev = signal.signal(signal.SIGALRM, fail)
    signal.alarm(int(seconds))
    try:
        yield
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, prev)


def safe_plan(d, plan):
    f = d / "plan.json"
    if f.exists():
        check(
            read(f) == plan, "Changed parameters, data or software. Choose a new output directory."
        )
    else:
        check(not any(d.iterdir()), "Output must be empty or a matching resumable run")
        js(f, plan)


def item(root, r):
    return root / "items" / r["id"]


def summary(x):
    return None if not x else float(np.mean(x))
