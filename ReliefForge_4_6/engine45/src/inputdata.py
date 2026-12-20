"""Find the released Ti6Al4V measurements without extracting or rewriting the data tree."""

import core as g
import os, hashlib, zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REF = ROOT / "reference"


def metadata():
    reg = {r["map_id"]: r for r in g.rows(REF / "inventory.csv")}
    groups = {r["specimen"]: r["family"] for r in g.rows(REF / "settings.csv")}
    original = {(r["id"], r["part"]): r for r in g.rows(REF / "v42_anchors.csv")}
    rows = {
        k: {v["id"]: v for v in L}
        for k, L in g.groups(g.rows(REF / "segments.csv"), "map_id").items()
    }
    g.require(
        len(rows) == 34 and len(original) == 852 and len(reg) == 46 and len(groups) == 17,
        "Reference inventory",
    )
    return reg, groups, original, rows


def fingerprint(blob):
    return hashlib.sha256(blob).hexdigest()


def scan(location, reg, exclude):
    location = location.expanduser().resolve()
    found = {}
    bad = []
    duplicates = []
    nmaps = {k.lower() + ".sur": k for k in reg}

    def add(name, n, reader, handle):
        sid = nmaps.get(name.lower())
        if not sid:
            return
        r = reg[sid]
        if (
            n != int(r["header_bytes"]) + 4 * int(r["nx"]) * int(r["ny"])
            or fingerprint(reader()) != r["sha256"]
        ):
            bad.append(dict(map_id=sid, location=str(handle)))
            return
        if sid in found:
            duplicates.append(sid)
        else:
            found[sid] = handle

    if location.is_file() and zipfile.is_zipfile(location):
        with zipfile.ZipFile(location) as z:
            for i, inf in enumerate(z.infolist()):
                name = inf.filename.replace("\\", "/").split("/")[-1]
                add(name, inf.file_size, lambda: z.read(inf), (location, i, inf.filename))
    else:
        g.require(location.is_dir(), "Choose an existing data directory or ZIP with LA-*.sur")
        skip = {p.resolve() for p in exclude}
        for parent, dirs, names in os.walk(location, followlinks=False):
            dirs[:] = sorted(
                d
                for d in dirs
                if not d.startswith(".")
                and d not in {"__pycache__", "node_modules"}
                and Path(parent, d).resolve() not in skip
            )
            for name in sorted(names):
                if name.lower() not in nmaps:
                    continue
                path = Path(parent, name)
                if path.is_file():
                    add(name, path.stat().st_size, path.read_bytes, path)
    missing = [k for k, r in reg.items() if r["role"] == "laser" and k not in found]
    g.require(
        not missing,
        "Missing/altered Ti6Al4V V1 laser maps ("
        + str(len(missing))
        + "): "
        + ", ".join(missing)
        + ". Use --data DIR or --data FILE.zip. Check SHA-256 against reference/inventory.csv.",
    )
    return found, dict(
        source=str(location),
        files={k: str(v) for k, v in sorted(found.items())},
        extra_matches=duplicates,
        hash_mismatches=bad,
        included=[k for k in sorted(found) if reg[k]["role"] == "laser"],
        excluded_SE=[k for k in sorted(found) if reg[k]["role"] != "laser"],
    )


def fetch(h, exp):
    if isinstance(h, tuple):
        with zipfile.ZipFile(h[0]) as z:
            obj = z.infolist()[h[1]]
            g.require(obj.filename == h[2] and obj.file_size < 2000000, "Archive changed")
            blob = z.read(obj)
    else:
        blob = h.read_bytes()
    g.require(fingerprint(blob) == exp, "Source file changed during calculation")
    return blob


def load(case, annot):
    from reviewcode import validate

    result = {}
    for role, code in [("A", "R01"), ("B", "R02")]:
        p = annot / ("RF42_" + role + "_" + code + "_34.json")
        result[role] = validate(p, role, code, case)
    return result
