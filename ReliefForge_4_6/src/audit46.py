"""Audit exported results without importing the 4.6 estimator. NumPy, SciPy, legacy scalar replay."""
import math, json, statistics
from collections import defaultdict
from functools import lru_cache
import numpy as np
from scipy.interpolate import BSpline
from verify import rows,read,require,eq,grid,balanced,geom_metric,index
GOALS={"mc":"FGS","minus_H":"FGS","minus_W":"FGS","minus_A":"FGS","mc_F":"F",
       "mc_FG":"FG","mc_ber5":"FGS","mc_spl5":"FGS","reader_sensitivity":"FGS",
       **{"sweep_"+str(k):"FGS" for k in (2,5,10,15,20)}}
C5=["c%d_um"%i for i in range(1,6)]

@lru_cache(None)
def alternate_basis(tag,n):
    t=np.linspace(0,1,n)
    k=int(tag[-1])
    if tag.startswith("ber"):
        return np.array([math.comb(k+1,j)*(1-t)**(k+1-j)*t**j for j in range(1,k+1)])
    knots=np.r_[0.,0.,0.,np.linspace(0,1,k),1.,1.,1.]
    return BSpline(knots,np.eye(k+2),3)(t)[:,1:-1].T.copy()

def check_curve(v,x):
    tag=x["basis"]
    c=np.array(json.loads(x["native"]))
    require((c>=0).all() and len(c)==int(tag[-1]),"Invalid coefficient vector")
    y=c@alternate_basis(tag,101)
    yy=c@alternate_basis(tag,32769)
    width=float(x["right_um"])-float(x["left_um"])
    eq(width,x["W"],"Width")
    eq(y.max(),x["H_grid"],"Grid peak")
    eq(y.sum()*width/100,x["A_grid"],"Grid area")
    require(math.isclose(float(yy.max()),float(x["H_cont"]),rel_tol=1e-6,abs_tol=1e-7),"Peak")
    eq((yy[1:]+yy[:-1]).sum()/65536*width,x["A_cont"],"Spline area")
    require((yy[1:-1]>0).all(),"Disconnected support")
    for flag,k in zip("HWA",("depth_um","width_um","area_um2")):
        ref=float(v[k]); eq(ref,x[flag+"_ref"],k)
        vals=[x["W"]] if flag=="W" else [x[flag+"_cont"],x[flag+"_grid"]]
        err=100*max(abs(float(a)/ref-1.) for a in vals)
        eq(err,x["err_"+flag+"_pct"],"Error "+flag)
        require(err<=float(x["eps_"+flag+"_pct"])+1e-10,"Tolerance breach")
    B=alternate_basis("spl5",101).T
    cc=np.array([float(x[f]) for f in C5])
    grad=B.T@(B@cc-y)
    require(min(cc)>=0 and min(grad)>-1e-6 and np.max(abs(grad[cc>1e-8]),initial=0)<1e-6,"C5 KKT")
    return dict(x,curve=json.dumps(y.tolist()),width_um=width,area_um2=x["A_grid"],depth_um=x["H_grid"])

def check_choices(root,summary,prof):
    candidates=defaultdict(list)
    for r in rows(root/"candidates.csv"):
        candidates[r["id"],r["part"]].append(r)
    eligible={k for k in prof if prof[k]["reason"]=="ok"}
    require(set(candidates)==eligible and len(eligible)==500,"Eligible profiles")
    empirical=read(root/"sensitivity_readers.json")
    for f,b in empirical.items():
        require(f not in b["train_families"] and not set(b["train_specimens"])&set(b["test_specimens"]),
                "Reader holdout leakage")
    scenarios=defaultdict(dict)
    for r in rows(root/"decisions.csv"):
        k=r["id"],r["part"]
        require(r["method"] not in scenarios[k],"Duplicate sensitivity record")
        scenarios[k][r["method"]]=r
    require(set(scenarios)==eligible,"Decision identifiers")
    chosen={}
    for k,rr in candidates.items():
        require(len(rr)==len({r["configuration"] for r in rr})==54 and set(scenarios[k])==set(GOALS),
                "Missing rule or candidate")
        e=np.array([[float(r["err_"+d+"_pct"]) for d in "HWA"] for r in rr])
        f=np.array([[float(r[t]) if r[t] else np.nan for t in "FGS"] for r in rr])
        for method,r in scenarios[k].items():
            lim=summary["eps_pct"]
            if method.startswith("sweep_"):
                lim=[int(method.split("_")[1])]*3
            if method=="reader_sensitivity":
                lim=empirical[r["family"]]["eps_pct"]
            require(list(map(float,[r["eps_"+t+"_pct"] for t in "HWA"]))==lim,"Threshold drift")
            bounds=np.array(lim,float)
            if method.startswith("minus_"):
                bounds["HWA".index(method[-1])]=np.inf
            valid=(e<=bounds+1e-10).all(1)&np.array([a["connected"]=="1" for a in rr])
            if method in ("mc_ber5","mc_spl5"):
                valid &= np.array([a["basis"]==method[3:] for a in rr])
            require(valid.sum()==int(r["n_constraints_ok"]),"Constraint count")
            if int(r["cv_splits"])<2:
                valid[:]=False
            ids=np.flatnonzero(valid)
            require(len(ids)==int(r["n_eligible"]),"Eligibility")
            if method=="mc":
                require([int(a["eligible"]) for a in rr]==valid.astype(int).tolist(),"Eligibility mask")
            if not len(ids):
                reason="NO_INNER_CV" if int(r["cv_splits"])<2 else "NO_FEASIBLE"
                require(r["state"]==reason and not r["configuration"] and not r.get("native") and
                        not int(r["n_front"]),"Silent fallback")
                if method=="mc":
                    require(all(a["chosen"]==a["front"]=="0" for a in rr),"False acceptance")
                continue
            vals=f[ids,:len(GOALS[method])]
            require(np.isfinite(vals).all() and (vals>=0).all(),"Non-finite objective")
            # The positive sum term makes every dominated point strictly worse.
            mins=vals.min(0)
            regret=(vals-mins)/(mins+.01)
            scores=regret.max(1)+.01*regret.sum(1)
            i=int(ids[int(scores.argmin())])
            require(r["state"]=="ACCEPT" and r["configuration"]==rr[i]["configuration"],"Minimax replay")
            eq(float(min(scores)),r["regret"],"Regret")
            if method=="mc":
                require([j for j,a in enumerate(rr) if a["chosen"]=="1"]==[i],"Decision flag")
                front=[]
                for j,v in zip(ids,vals):
                    if not any((a<=v[0] and b<=v[1] and c<=v[2]) and (a<v[0] or b<v[1] or c<v[2])
                               for a,b,c in vals.tolist()):
                        front.append(j)
                require(len(front)==int(r["n_front"]) and i in front and
                        front==[j for j,a in enumerate(rr) if a["front"]=="1"],"Front replay")
                require(all(r[a]==rr[i][a] for a in ("native","left_um","right_um",*C5)),
                        "Selected coefficients")
                chosen[k]=check_curve(prof[k],r)
    geom={(r["id"],r["part"]):r for r in rows(root/"geometry.csv")}
    require(set(geom)==set(prof) and len(geom)==852,"All windows")
    for k,g in geom.items():
        if k in chosen:
            require(g["state"]=="ACCEPT" and g["configuration"]==chosen[k]["configuration"]
                    and g["native"]==chosen[k]["native"],"Delivery row")
        else:
            require(not g.get("native") and g["state"]!="ACCEPT","Rejected profile published")
    require(len(chosen)==summary["n_accept"] and sum(t=="full" for s,t in chosen)==summary["n_full"],
            "Accepted profiles")
    return chosen

def audit_refits(root,selected,st):
    rows_by={(r["id"],r["part"]):r for r in rows(root/"conditional.csv")}
    require(set(rows_by)==set(selected),"Missing conditional refits")
    matched=set()
    files=list((root/"draws").glob("*.npz"))
    require(len(files)==34,"Missing resampling archive")
    fields=read(root/"draw_layout.json")["fields"]
    totals=np.zeros(3,int)
    for path in files:
        with np.load(path,allow_pickle=False) as archive:
            groups={n.rsplit("__",1)[0] for n in archive.files}
            require(len(groups)*3==len(archive.files),"Bootstrap array count")
            for key in groups:
                k=tuple(key.split("__"))
                require(k in selected and k not in matched,"Unknown bootstrap key")
                matched.add(k)
                r=rows_by[k]
                d,flag,errors=[archive[key+"__"+a] for a in ("refit","flag","errors")]
                require(d.shape==(128,12) and errors.shape==(128,4) and flag.shape==(128,),"Draw shape")
                ok=np.isfinite(d).all(1)
                require(np.array_equal(ok,np.isfinite(errors).all(1)),"Error mask")
                passes=ok & (errors[:,3]==1) & (errors[:,:3]<=np.array(st["eps_pct"])+1e-10).all(1)
                require(np.array_equal(flag,ok.astype(int)+passes.astype(int)),"Bootstrap verdict")
                require(int(r["within"])==passes.sum() and int(r["valid"])==ok.sum(),"Valid draws")
                if ok.sum()>=20:
                    qs=np.quantile(d[ok],[.05,.5,.95],axis=0)
                    for tag,q in zip(("q05","q50","q95"),qs):
                        require(np.allclose(q,[float(r[tag+"_"+v]) for v in fields],atol=1e-10,rtol=1e-10),"Quantiles")
                    require(np.allclose(np.cov(d[ok].T),json.loads(r["covariance"])),"Covariance")
                totals+=[128,int(ok.sum()),int(passes.sum())]
    require(matched==set(selected) and list(totals)==[st[k] for k in ("n_draws","n_valid_draws","n_draws_within")],
            "Resampling totals")
    return list(map(int,totals))

def replay_scores(root,selected,ps,st):
    accepted={k for k in selected if k[1]=="A" and (k[0],"B") in selected}
    require(len(accepted)==st["n_pairs"],"Paired denominator")
    incoming={}
    for name in ("controls","paired"):
        for r in rows(root/(name+".csv")):
            key=r["target"],r["method"],r["id"]
            require(key not in incoming,"Duplicate pair")
            incoming[key]=r
    for sid,part in accepted:
        a,b=selected[sid,"A"],selected[sid,"B"]
        x,y=ps[sid,"A"],ps[sid,"B"]
        scores=incoming["transfer","mc",sid]
        eq(statistics.fmean(abs(float(a[f])-float(b[f])) for f in C5),scores["instability_um"],"C5")
        eq(.5*(geom_metric(a,y)+geom_metric(b,x)),scores["geom_rel"],"G")
        def diff(u,v):
            return statistics.fmean(abs(s-t) for s,t in zip(grid(u),grid(v)))
        eq(.5*(diff(a,y)+diff(b,x)),scores["mae_fixed_um"],"Shape")
    cohorts=defaultdict(dict)
    for (t,method,sid),r in incoming.items():
        cohorts[t,method][sid]=r
    require(len(cohorts["transfer","mc_or_trace"])==142,"Missing policy result")
    totals=0
    for r in rows(root/"comparisons.csv"):
        t,label,method=r["target"],r["cohort"],r["method"]
        if label not in ("strict_matched","previous_sample","all44_matched","grid54_matched"):
            continue
        ids=set(cohorts[t,"moo"]) if label=="previous_sample" else set(cohorts[t,"mc"])
        if label=="all44_matched":
            ids.intersection_update(*(set(cohorts[t,m]) for m in set(
                x[1] for x in cohorts if x[0]==t and x[1] not in GOALS and not x[1].startswith("grid/") and x[1]!="mc_or_trace")))
        require(len(ids)==int(r["n_ids"]),"Different matched samples")
        if not ids:
            continue
        for metric in ["mae_fixed_um","geom_rel","abs_depth_um","width_error_um","abs_area_um2"]+(
                ["instability_um"] if t=="transfer" else []):
            value=balanced([(cohorts[t,method][s]["specimen"],float(cohorts[t,method][s][metric])) for s in ids])
            eq(value,r[metric],metric)
        totals+=1
    tests=sorted(rows(root/"tests.csv"),key=lambda r:float(r["p"]))
    require(len(tests)==(15 if accepted else 0),"Multiple comparison count")
    running=0.
    for i,r in enumerate(tests):
        running=max(running,min(1.,(len(tests)-i)*float(r["p"])))
        eq(running,r["p_holm"],"Holm")
    return totals

def replay(folder,frozen=True):
    if frozen:
        require(index(folder)==(folder/"FILES.sha256").read_text(encoding="utf-8"),"Result inventory changed")
    summary=read(folder/"summary.json")
    ps={(r["id"],r["part"]):r for r in rows(folder/"profiles.csv")}
    selected=check_choices(folder,summary,ps)
    counts=audit_refits(folder,selected,summary)
    totals=replay_scores(folder,selected,ps,summary)
    require((folder/"RF46_Atlas.html").stat().st_size>100000,"Missing atlas")
    return dict(status="PASS",profiles=len(ps),grid=27000,decisions=500*len(GOALS),
                strict_accepted=len(selected),bootstrap=counts,matched_summaries=totals,
                transfer_pairs=summary["n_pairs"])
