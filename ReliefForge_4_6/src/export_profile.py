"""Read one accepted native model from exported tables. Output a physical profile as CSV."""
import argparse
import csv
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"engine45"/"src"))
import core as g, moo, measure as m
import numpy as np


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results",type=Path)
    selector=parser.add_mutually_exclusive_group(required=True)
    selector.add_argument("--first",action="store_true")
    selector.add_argument("--id")
    parser.add_argument("--part",choices=["full","A","B"],default="full")
    args=parser.parse_args()
    geom=g.rows(args.results/"geometry.csv")
    row=next((r for r in geom if r["part"]==args.part and
              (r["state"]=="ACCEPT" if args.first else r["id"]==args.id)),None)
    if row is None:
        parser.error("No matching profile")
    if row["state"]!="ACCEPT":
        parser.error("No compact model. State "+row["state"]+" in geometry.csv")
    p=next(r for r in g.rows(args.results/"profiles.csv")
           if r["part"]==args.part and r["id"]==row["id"])
    x=float(row["left_um"])+m.U*float(row["W"])
    depth=moo.basis(row["basis"])@np.asarray(json.loads(row["native"]),float)
    datum=float(row["ref_intercept_um"])+float(row["ref_slope"])*x
    observed=np.interp(x,float(p["left_um"])+float(p["width_um"])*m.U,
                       json.loads(p["curve"]),left=0,right=0)
    raw_x=np.asarray(json.loads(p["x_um"]))
    raw=np.interp(x,raw_x,np.array(json.loads(p["z_um"]),float),left=np.nan,right=np.nan)
    g.require(np.isclose(depth.max(),float(row["H_grid"])) and
              np.isclose(g.integral(depth,x),float(row["A_grid"])),"Profile replay failed")
    out=csv.writer(sys.stdout,lineterminator="\n")
    out.writerow(["id","part","x_um","x_map_um","measured_z_interp_um","target_depth_um",
                  "datum_um","model_depth_um","model_z_um"])
    for k,t in enumerate(x):
        out.writerow([row["id"],args.part,t,t+float(row["axis_um"]),
                      raw[k] if np.isfinite(raw[k]) else "",observed[k],
                      datum[k],depth[k],datum[k]-depth[k]])


if __name__=="__main__":
    main()
