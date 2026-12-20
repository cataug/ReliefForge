"""One independent job per Ti map. A profile is fitted without access to its validation target."""
import gzip, json, time
from collections import Counter
import numpy as np
import metrology as mt
import core as g, inputdata as io, moo, joint as jt, measure as m, uncertainty as uq, verify

def read_core(base):
    profiles = list(verify.rows(base/"profiles.csv"))
    for p in profiles:
        for k in ("x_um","z_um","support"):
            p[k]=json.loads(p[k])
        for k in ("start_um","stop_um","axis_um"):
            p[k]=float(p[k])
        p["n_transects"]=int(p["n_transects"])
        if p["reason"]=="ok":
            p["curve"]=json.loads(p["curve"])
            for k in (*mt.FIELDS,*g.C_KEYS,"left_um","right_um","ref_intercept_um","ref_slope"):
                p[k]=float(p[k])
            g.require(np.allclose(g.measures(np.array(p["curve"]),p["right_um"]-p["left_um"]),
                                  mt.get_ref(p),atol=1e-8,rtol=1e-8),"Base inconsistency")
    ps={(p["id"],p["part"]):p for p in profiles}
    g.require(len(ps)==len(profiles)==852,"Profile IDs")
    return ps

def empirical(ps,base):
    """Exploratory only. Weighted 75th percentile over other families of A/B mark differences."""
    marks=g.groups(list(verify.rows(base/"manual.csv")),"id")
    source=[]
    for sid,rr in marks.items():
        g.require(len(rr)==2 and {r["reviewer"] for r in rr}=={"A","B"},"Incomplete manual pair")
        if any(r["derived_status"]!="OK" for r in rr):
            continue
        a,b=np.array([mt.get_ref(r) for r in rr])
        ref=ps[sid,"full"]
        source.append((ref["family"],ref["specimen"],sid,200*abs(a-b)/(a+b)))
    out={}
    for held in sorted({p["family"] for p in ps.values()}):
        train=[r for r in source if r[0]!=held]
        counts=Counter(r[1] for r in train)
        test={p["specimen"] for p in ps.values() if p["family"]==held}
        g.require(len(counts)>=3 and test.isdisjoint(counts),"Empirical sensitivity overlap")
        eps=[]
        for i in range(3):
            values=sorted((r[3][i],1/counts[r[1]]) for r in train)
            threshold=0.75*len(counts)
            eps.append(float(values[int(np.searchsorted(np.cumsum([v[1] for v in values]),threshold-1e-12))][0]))
        mt.tolerance(eps)
        out[held]=dict(held=held,train_ids=[r[2] for r in train],train_specimens=sorted(counts),
                       train_families=sorted({r[0] for r in train}),test_specimens=sorted(test),
                       eps_pct=eps)
    return out

def sources(base,locations):
    ps=read_core(base)
    emp=empirical(ps,base)
    splits={(r["id"],r["part"]):int(r["cv_splits"]) for r in verify.rows(base/"selection.csv")}
    ct=g.groups(list(verify.rows(base/"candidate_objectives.csv")),lambda r:(r["id"],r["part"]))
    g.require(set(ct)==set(splits)=={k for k,p in ps.items() if p["reason"]=="ok"} and len(ct)==500,
              "4.5 grid and source mismatch")
    reg,_,_,names=io.metadata()
    jobs={}
    for name in sorted(names):
        subset=[(ps[k],ct[k],splits[k]) for k in ct if ps[k]["map_id"]==name]
        jobs[name]=dict(name=name,loc=locations[name],sha=reg[name]["sha256"],profiles=subset,
                        base=base)
    return ps,emp,jobs

def patch(p,z,h):
    x,mat,step,*_=m.patch_for(p,z,h)
    half=len(mat)//2
    raw={"full":mat,"A":mat[:half],"B":mat[half:]}[p["part"]]
    median,support=m.median(raw)
    g.require(np.array_equal(x,p["x_um"]) and np.allclose(median,np.array(p["z_um"],float),
              equal_nan=True) and np.allclose(p["support"],support),"Source pixels changed")
    v=m.vary(x,median,88,0)
    m.assert_same(v,p,p["id"])
    return x,raw

def bootstrap(src,pick,x,patch,archive,eps):
    """Conditional stability only. Reconstruct actual resampled goals, not fitted B-spline goals."""
    B=uq.REPS
    sid,part=src["id"],src["part"]
    prefix=sid+"__"+part+"__"
    train=archive[prefix+"bs5_positive"]
    joint=archive[prefix+"joint"]
    ii,block=uq.indices(len(patch),B,uq.stream(sid,part))
    # Frozen resampled edges and lines came from these exact same row resamples.
    keys=[0,1,3,4]
    mode,b,lam=moo.PARAMS[moo.CODES.index(pick["configuration"])]
    t=moo.GEOMETRY.index(mode)*.5
    ok=np.isfinite(train).all(axis=1)
    if t:
        ok &= np.isfinite(joint).all(axis=1)
    valid=np.flatnonzero(ok)
    obs=[]; refs=[]; pars=[]
    for start in range(0,len(valid),32):
        indexes=valid[start:start+32]
        sub=patch[ii[indexes]]
        zz=g.nanmed(sub,axis=1)
        zz[np.mean(np.isfinite(sub),axis=1)<.5]=np.nan
        for index,z in zip(indexes,zz):
            base=train[index,keys]
            par=base if not t else (1-t)*base+t*joint[index,keys]
            target=moo.trace(x,z,base)
            obs.append(target if not t else moo.trace(x,z,par))
            refs.append(g.measures(target,base[1]-base[0]))
            pars.append(par)
    draws=np.full((B,len(jt.FIELDS)),np.nan)
    errors=np.full((B,4),np.nan)
    flags=np.zeros(B,dtype=np.int8)  # 0 missing geometry, 1 refit outside, 2 admissible
    if len(obs):
        native,curves=moo.fit_many(np.array(obs),b,lam)
        common=moo.canonical(curves)
        for k,c,y,c5,ref,par in zip(valid,native,curves,common,refs,pars):
            L,R,a,s=par
            if min(ref)<=0:
                continue
            d=mt.descriptor(b,c,y,R-L,ref)
            draws[k]=[L,R,R-L,a,s,d["H_grid"],d["A_grid"],*c5]
            errors[k]=[*(d["err_"+key+"_pct"] for key in mt.DIM),d["connected"]]
            flags[k]=1+int(d["connected"] and all(d["err_"+key+"_pct"]<=limit+mt.EPS
                                                 for key,limit in zip(mt.DIM,eps)))
    use=draws[flags>0]
    row=dict(id=sid,part=part,configuration=pick["configuration"],block=block,
             attempted=B,valid=len(use),within=int((flags==2).sum()),weak=int(len(use)<.8*B),
             usable=int(len(use)>=20),within_fraction_all=float((flags==2).mean()))
    # Keep out-of-tolerance refits in the quantiles to avoid survivor bias.
    if len(use)>=20:
        for tag,v in zip(("q05","q50","q95"),np.quantile(use,[.05,.5,.95],axis=0)):
            row.update({tag+"_"+field:x for field,x in zip(jt.FIELDS,v)})
        row["covariance"]=np.cov(use,rowvar=False,ddof=1).tolist()
    return row,{prefix+"refit":draws,prefix+"flag":flags,prefix+"errors":errors}

def selection(p,rows,splits,eps,expert):
    screened=mt.screen(rows,p)
    pool=mt.Pool(screened,splits)
    rows_out=[]
    picked=None
    variants=[(k,k,eps) for k in mt.MODES]
    variants += [(f"sweep_{v}","mc",[v]*3) for v in mt.SWEEP]
    variants += [("reader_sensitivity","mc",expert)]
    for tag,mode,tol in variants:
        k,rec,eligible,front,cost=pool.decide(tol,mode)
        rec.update(method=tag,id=p["id"],part=p["part"],specimen=p["specimen"],
                   family=p["family"],map_id=p["map_id"])
        if k is not None:
            v=screened[k]
            rec.update({f:value for f,value in v.items() if f not in ("id","part","front","eligible","chosen","regret")})
        if tag=="mc":
            for j,r in enumerate(screened):
                r.update(eligible=int(eligible[j]),front=int(front[j]),regret=cost[j],chosen=int(j==k))
            picked=rec if k is not None else None
        rows_out.append(rec)
    return screened,rows_out,picked

def process(job,eps,empirical_limits,micro=False):
    t0=time.perf_counter()
    name=job["name"]
    z,h=g.read_sur(io.fetch(job["loc"],job["sha"]))
    data={"grid":[],"decisions":[],"bootstrap":[]}
    draws={}
    with np.load(job["base"]/"draws"/(name+".npz"),allow_pickle=False) as archive:
        for p,rows,splits in job["profiles"]:
            x,mat=patch(p,z,h)
            grid,all_results,selected=selection(p,rows,splits,eps,empirical_limits[p["family"]]["eps_pct"])
            data["grid"].extend(grid)
            data["decisions"].extend(all_results)
            if selected:
                b,arr=bootstrap(p,selected,x,mat,archive,eps)
                data["bootstrap"].append(b)
                draws.update(arr)
            if micro:
                break
    tm=dict(name=name,n_profiles=len(data["grid"])//54,n_accepted=len(data["bootstrap"]),
            seconds=round(time.perf_counter()-t0,4),peak_MiB=g.peak())
    return data,draws,tm

def paths(out,key):
    return [out/"units"/(key+ext) for ext in (".json.gz",".npz",".ok")]

def good(out,key):
    a,b,p=paths(out,key)
    try:
        return p.is_file() and a.is_file() and b.is_file() and g.read(p)==[g.sha(a),g.sha(b)]
    except (ValueError,OSError):
        return False

def run_one(job,out,eps,emp,timeout):
    name=job["name"]
    if good(out,name):
        return dict(name=name,status="reused")
    with g.alarm(timeout):
        data,draws,tm=process(job,eps,emp)
        a,b,p=paths(out,name)
        for path in (a,b):
            tmp=path.with_name(path.name+".part")
            with tmp.open("wb") as fp:
                if path==a:
                    blob=json.dumps(g.pack(data),allow_nan=False,separators=(",",":")).encode()
                    fp.write(gzip.compress(blob,compresslevel=3,mtime=0))
                else:
                    np.savez_compressed(fp,**draws)
            tmp.replace(path)
        g.js(p,[g.sha(a),g.sha(b)])
    return dict(status="done",**tm)

def load(out,name):
    g.require(good(out,name),"Damaged map "+name)
    with gzip.open(paths(out,name)[0],"rt",encoding="utf-8") as s:
        return json.load(s)
