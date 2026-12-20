"""Matched comparisons, family-level uncertainty and all-profile retention."""
import json, shutil, itertools
from collections import Counter
import numpy as np
import core as g, moo, evaluation as ev, baselines, verify, joint
import jobs46 as jobs, metrology as mt

CONTROLS=("moo","joint_geometry","fixed_spl5","fixed_bern5","spl5_pen3")
LABELS=tuple(mt.MODES)+tuple("sweep_"+str(k) for k in mt.SWEEP)+("reader_sensitivity",)
POLICY="mc_or_trace"
KEYS=ev.METS+["instability_um"]
TARGETS=("transfer","fit","human_A","human_B")
MAIN=["mc",*CONTROLS,"bs5_positive","poly4","zero"]

def manual_data(base):
    out={}
    for r in verify.rows(base/"manual.csv"):
        key=r["id"],r["reviewer"]
        for k in (*g.C_KEYS,*mt.FIELDS,"left_um","right_um","ref_intercept_um","ref_slope"):
            r[k]=float(r[k])
        r["curve"]=json.loads(r["curve"])
        out[key]=r
    return out

def legacy(base):
    result={target:{} for target in TARGETS}
    for path in ["paired","fixed_grid_pairs"]:
        for r in verify.rows(base/(path+".csv")):
            t=r.get("target","transfer")
            label=r["method"] if path=="paired" else "grid/"+r["method"]
            r.update(target=t,method=label)
            for k in KEYS if t=="transfer" else ev.METS:
                r[k]=float(r[k])
            result[t].setdefault(label,{})[r["id"]]=r
    g.require(len(result["transfer"])==44+54,"Missing comparisons")
    return result

def predictions(rows,ps):
    preds=[]
    for r in rows:
        meta={k:r[k] for k in ("id","part","specimen","family","map_id")}
        p=ps[r["id"],r["part"]]
        if r["state"]=="ACCEPT":
            q=moo.restore(r)
            preds.append(dict(meta,method=r["method"],**q))
        if r["method"]=="mc":
            if r["state"]!="ACCEPT":
                # The policy retains the full measured trace here. Its five-coordinate
                # projection is for the common diagnostic only, never the delivered fit.
                q={k:p[k] for k in joint.FIELDS+["curve"]}
            preds.append(dict(meta,method=POLICY,**q))
    return preds

def add_pairs(result,decisions,ps,base):
    manual=manual_data(base)
    data=dict(profiles=[dict(id=s,part=t,base=p,x_um=p["x_um"],z_um=p["z_um"],
                             family=p["family"],specimen=p["specimen"]) for (s,t),p in ps.items()],
              estimates=predictions(decisions,ps),status=g.rows(base/"status.csv"))
    targets=ev.endpoints(data,manual)
    points=ev.directional(data,targets)
    pairs=ev.paired_dirs(points)
    for r in pairs:
        result[r["target"]].setdefault(r["method"],{})[r["id"]]=r
    g.require(set(result["transfer"][POLICY])==set(result["transfer"]["moo"]),"Policy cohort")
    return points,pairs,manual

def balanced(src,ids,keys):
    blocks=g.groups([src[i] for i in sorted(ids)],"specimen")
    if not ids:
        return dict(n_ids=0,n_specimens=0,n_families=0)
    return dict(n_ids=len(ids),n_specimens=len(blocks),
                n_families=len({src[i]["family"] for i in ids}),
                **ev.avg([ev.avg(v,keys) for v in blocks.values()],keys))

def panels(result):
    summary=[]; records=[]
    for t,D in result.items():
        keys=KEYS if t=="transfer" else ev.METS
        base=set(D["moo"])
        old=set(baselines.ALL)
        mc=set(D.get("mc",{}))
        primary=[k for k in baselines.ALL if set(D[k])==base and k not in baselines.REFITS]
        panels=[("previous_sample",base,[POLICY,*primary]),
                ("strict_matched",mc,["mc",*primary]),
                ("all44_matched",mc.intersection(*(set(D[k]) for k in old)),["mc",*baselines.ALL])]
        if t=="transfer":
            panels+=[("grid54_matched",mc,["mc"]+["grid/"+c for c in moo.CODES])]
        if t.startswith("human"):
            nd={sid for sid in mc if not int(D["moo"][sid]["degenerate"])}
            panels.append(("strict_nondegenerate",nd,["mc",*primary]))
        for tag in LABELS:
            ids=set(D.get(tag,{}))
            panels.append(("paired_"+tag,ids,[tag,"moo"]))
            if tag!="mc":
                panels.append(("ablation_"+tag,mc & ids,["mc",tag]))
        for name,ids,models in panels:
            for tag in models:
                src=D.get(tag,{})
                g.require(ids<=set(src),"Unmatched cohort "+t+" "+tag)
                meta=dict(target=t,cohort=name,method=tag)
                summary.append(dict(meta,**balanced(src,ids,keys)))
                if name in ("strict_matched","previous_sample") and t=="transfer":
                    for spec,rr in g.groups([src[s] for s in sorted(ids)],"specimen").items():
                        records.append(dict(meta,specimen=spec,family=rr[0]["family"],n=len(rr),
                                            **ev.avg(rr,keys)))
    return summary,records

def inference(by_specimen):
    out=[]; family_rows=[]
    rows=[r for r in by_specimen if r["cohort"]=="strict_matched"]
    if not rows:
        return [],[]
    families=sorted({r["family"] for r in rows})
    groups=g.groups(rows,"method")
    fam={name:{k:ev.avg(v,ev.PRIMARY) for k,v in g.groups(rr,"family").items()}
         for name,rr in groups.items()}
    n=len(families)
    boot=np.random.default_rng(461219).integers(0,n,(20000,n))
    signs=np.array(list(itertools.product([-1,1],repeat=n)))
    for tag in CONTROLS:
        for metric in ev.PRIMARY:
            delta=np.array([fam["mc"][k][metric]-fam[tag][k][metric] for k in families])
            for f,d in zip(families,delta):
                family_rows.append(dict(family=f,control=tag,metric=metric,delta=d))
            lo,hi=np.percentile(delta[boot].mean(1),[2.5,97.5])
            p=float(np.mean(abs(signs@delta)>=abs(delta.sum())-1e-10))
            out.append(dict(control=tag,metric=metric,n_families=n,
                            delta=float(delta.mean()),lo=lo,hi=hi,wins=int((delta<-1e-10).sum()),p=p))
    last=0.
    for i,r in enumerate(sorted(out,key=lambda r:r["p"])):
        last=max(last,min(1.,(len(out)-i)*r["p"]))
        r["p_holm"]=last
    return out,family_rows

def robustness(decisions,result):
    stats=[]
    for tag in LABELS:
        group=[r for r in decisions if r["method"]==tag]
        states=Counter(r["state"] for r in group)
        ids=set(result["transfer"].get(tag,{}))
        row=dict(method=tag,profiles=len(group),accepted=states["ACCEPT"],
                 no_feasible=states["NO_FEASIBLE"],no_inner_cv=states["NO_INNER_CV"],
                 full=sum(r["state"]=="ACCEPT" and r["part"]=="full" for r in group),
                 paired=len(ids),human_both=len(set(result["human_A"].get(tag,{})) &
                                                set(result["human_B"].get(tag,{}))))
        for k in [tag,"moo"]:
            scores=balanced(result["transfer"].get(k,{}),ids,KEYS)
            label="chosen_" if k==tag else "old_"
            row.update({label+x:y for x,y in scores.items()})
        stats.append(row)
    return stats

def geometry(ps,decisions,status,boot):
    chosen={(r["id"],r["part"]):r for r in decisions if r["method"]=="mc"}
    ci={(r["id"],r["part"]):r for r in boot}
    rows=[]
    for (sid,t),p in sorted(ps.items()):
        r=dict(id=sid,part=t,map_id=p["map_id"],specimen=p["specimen"],family=p["family"],
               axis=p["axis"],axis_um=p["axis_um"],reason=p["reason"],qc43=status[sid])
        if (sid,t) not in chosen:
            g.require(p["reason"]!="ok","Missing decision")
            r.update(state="UNRESOLVED")
        else:
            c=chosen[sid,t]
            r.update(H_ref=p["depth_um"],W_ref=p["width_um"],A_ref=p["area_um2"])
            r.update(c)
            if c["state"]=="ACCEPT":
                u=ci[sid,t]
                r.update(left_map_um=p["axis_um"]+c["left_um"],right_map_um=p["axis_um"]+c["right_um"],
                         bootstrap_in=u["within"],bootstrap_valid=u["valid"],bootstrap_all=u["attempted"])
        rows.append(r)
    return rows

def compare_input(base,ps,decisions,grid,eps):
    old={(r["id"],r["part"]):r for r in verify.rows(base/"selection.csv")}
    sc={(r["id"],r["part"],r["configuration"]):r for r in grid}
    rr=[]
    for d in decisions:
        if d["method"]!="mc":
            continue
        sid,t=d["id"],d["part"]
        p=ps[sid,t]
        q=sc[sid,t,old[sid,t]["configuration"]]
        for method,r in [("moo",q),("mc",d)]:
            if method=="mc" and r["state"]!="ACCEPT":
                continue
            err=[r["err_"+k+"_pct"] for k in mt.DIM]
            rr.append(dict(id=sid,part=t,specimen=p["specimen"],family=p["family"],method=method,
                           mc_state=d["state"],configuration=r["configuration"],
                           in_tolerance=int(r["connected"] and np.all(np.array(err)<=np.array(eps)+mt.EPS)),
                           **{"err_"+k+"_pct":v for k,v in zip(mt.DIM,err)},
                           depth_ratio=r["H_grid"]/p["depth_um"],area_ratio=r["A_grid"]/p["area_um2"],
                           width_ratio=r["W"]/p["width_um"]))
    return rr

def summary_text(st,panels,robust,check):
    lines=["ReliefForge 4.6 | Ti6Al4V V1 | CPU",
           "H/W/A limits (%) = "+"/".join(f"{e:g}" for e in st["eps_pct"])+" | relative to the measured source proxy",
           f"Maps 34, windows 284, source measurable 168, unresolved 116. Compact full windows {st['n_full']}/168.",
           f"Strict profiles {st['n_accept']}/500. No feasible candidate {st['n_infeasible']}. Too few inner splits {st['n_no_cv']}.",
           f"Strict paired transfer {st['n_pairs']}/142. The all-44 matched comparison has {st['n_common']} pairs.",
           f"4.5 original selection within these limits {st['n_old_within']}/500. No rejected curve is counted as a compact fit.",
           f"Conditional refits within limits {st['n_draws_within']}/{st['n_draws']}, valid refits {st['n_valid_draws']}.",
           "Only the source has hard bounds. Held-out half and human marks were not used to select the main model."]
    for target,cohort,title in [
        ("transfer","strict_matched","Both halves accepted, matched IDs"),
        ("transfer","previous_sample","All eligible pairs, with measured trace on refusal"),
        ("human_A","strict_matched","Manual A, matched IDs"),
        ("human_B","strict_matched","Manual B, matched IDs")]:
        lines+=["",title,"method                 N     MAE_um       G      Dcoef_um   abs_H_um   abs_W_um  abs_A_um2"]
        for r in panels:
            if r["target"]==target and r["cohort"]==cohort and r["method"] in MAIN+[POLICY] and r["n_ids"]:
                v=[f"{r[k]:10.5f}" if k in r else "         -" for k in
                   [*ev.PRIMARY,"abs_depth_um","width_error_um","abs_area_um2"]]
                lines.append(f"{r['method']:21s} {r['n_ids']:3d} "+" ".join(v))
    lines+=["","Coverage and sensitivity (all numbers are counts)",
            "method                accepted/500     full/168     pairs/142"]
    lines += [f"{r['method']:23s}{r['accepted']:6d}       {r['full']:6d}        {r['paired']:6d}" for r in robust]
    lines+=["","Dcoef is disagreement between independently fitted C5 projections, not coefficient accuracy.",
            "The 101-point reserve is uncompressed. Inner F/G/S and outer scores are distinct.",
            "Automatic references and neighbouring halves share a map. No external accuracy or SOTA claim.",
            f"4.4 regression tolerance warnings: {check} (see runtime.json).",
            "Open RF46_Atlas.html. See comparisons.csv and sensitivity.csv for matched denominators."]
    return "\n".join(lines)+"\n"

def export(out,base,ps,emp,eps,names):
    from atlas46 import render
    folder=out/"results"
    folder.mkdir(exist_ok=True,parents=True)
    records={k:[] for k in ("grid","decisions","bootstrap")}
    (folder/"draws").mkdir(exist_ok=True)
    for name in sorted(names):
        data=jobs.load(out,name)
        for k in records:
            records[k].extend(data[k])
        source=jobs.paths(out,name)[1]
        dest=folder/"draws"/source.name
        if not dest.exists() or g.sha(dest)!=g.sha(source):
            tmp=dest.with_suffix(".tmp")
            shutil.copyfile(source,tmp)
            tmp.replace(dest)
    decisions,grid,boot=records["decisions"],records["grid"],records["bootstrap"]
    g.require(len(grid)==27000 and len(decisions)==500*len(LABELS),"Coverage defect")
    status={r["id"]:r["qc43"] for r in verify.rows(base/"status.csv") if r["part"]=="full"}
    geo=geometry(ps,decisions,status,boot)
    inp=compare_input(base,ps,decisions,grid,eps)
    result=legacy(base)
    points,pairs,manual=add_pairs(result,decisions,ps,base)
    panels_out,spec=panels(result)
    tests,byfam=inference(spec)
    robust=robustness(decisions,result)
    t=robust[0]
    common=next(r for r in panels_out if r["target"]=="transfer" and r["cohort"]=="all44_matched")
    st=dict(version="4.6.0",eps_pct=eps,n_full=t["full"],n_accept=t["accepted"],
            n_infeasible=t["no_feasible"],n_no_cv=t["no_inner_cv"],n_pairs=t["paired"],
            n_common=common["n_ids"],n_old_within=sum(r["in_tolerance"] for r in inp if r["method"]=="moo"),
            n_draws=sum(r["attempted"] for r in boot),n_valid_draws=sum(r["valid"] for r in boot),
            n_draws_within=sum(r["within"] for r in boot),n_human=t["human_both"],
            n_hwa_candidates=len(grid),n_methods_legacy=len(baselines.ALL))
    g.require(st["n_accept"]==len(boot) and sum(r["in_tolerance"] for r in inp if r["method"]=="mc")==len(boot),
              "Hard-bound violation")
    g.js(folder/"summary.json",st)
    g.js(folder/"sensitivity_readers.json",emp)
    g.js(folder/"draw_layout.json",dict(fields=joint.FIELDS,refit="one row per within-source resample",
        errors=["H_pct","W_pct","A_pct","connected"],
        flag={"0":"unresolved","1":"valid but outside limits","2":"valid and within limits"},
        conditional="configuration fixed. Use flags 1 and 2 for quantiles. Intervals exclude selection variability."))
    tables=dict(geometry=geo,candidates=grid,decisions=decisions,source_check=inp,
                scores=points,paired=pairs,comparisons=panels_out,by_specimen=spec,
                family_effects=byfam,tests=tests,sensitivity=robust,conditional=boot)
    empty_cols={"conditional":["id","part","configuration","attempted","valid","within"],
                "tests":["control","metric","n_families","delta","lo","hi","wins","p","p_holm"],
                "family_effects":["family","control","metric","delta"]}
    for name,values in tables.items():
        g.table(folder/(name+".csv"),values,cols=None if values else empty_cols[name])
    for name in ("profiles","ratings","manual"):
        shutil.copyfile(base/(name+".csv"),folder/(name+".csv"))
    # Self-contained copy of prior transfer inputs for re-aggregating every matched comparison.
    g.table(folder/"controls.csv",(dict(r,target=t,method=tag)
            for t,models in result.items() for tag,group in models.items()
            if tag in baselines.ALL or tag.startswith("grid/") for r in group.values()))
    drift=g.read(base/"summary.json")["frozen_controls"].get("control44_drift")
    check="unlogged in source" if drift is None else len(drift)
    g.write(folder/"SUMMARY.txt",summary_text(st,panels_out,robust,check))
    render(folder,st,geo,ps,base,manual,grid,boot,panels_out,robust)
    return st
