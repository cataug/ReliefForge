"""Build an offline, read-only viewer from the exported numerical data."""
from pathlib import Path
import json
import core as g, verify, moo

def render(folder,st,geo,ps,base,manual,grid,boot,panels,robust):
    items={}
    for (s,k),p in ps.items():
        key=s+"|"+k
        item=dict(x=p["x_um"],z=p["z_um"],reason=p["reason"])
        if p["reason"]=="ok":
            item["target"]=[p["left_um"],p["right_um"],p["curve"]]
        if k=="full":
            item["human"]={role:[v["left_um"],v["right_um"],v["curve"]]
                          for (sid,role),v in manual.items() if sid==s}
        items[key]=item
    for p in geo:
        items[p["id"]+"|"+p["part"]]["selected"]=p
    for p in verify.rows(base/"selection.csv"):
        items[p["id"]+"|"+p["part"]]["old"]=p["configuration"]
    for p in grid:
        items[p["id"]+"|"+p["part"]].setdefault("grid",[]).append(
            [p[k] for k in ("configuration","basis","native","left_um","right_um",
                            "err_H_pct","err_W_pct","err_A_pct","F","G","S","eligible","front","chosen")])
    data=dict(summary=st,items=items,basis={b:moo.basis(b) for b in moo.BASES},sweep=robust,
              metrics=[p for p in panels if p["cohort"]=="strict_matched" and p["target"]=="transfer"])
    blob=json.dumps(g.pack(data),ensure_ascii=False,allow_nan=False,separators=(",",":")).replace("<","\\u003c")
    html=Path(__file__).with_name("atlas46.html").read_text(encoding="utf-8")
    g.write(folder/"RF46_Atlas.html",html.replace("@@ATLAS46@@",blob))
