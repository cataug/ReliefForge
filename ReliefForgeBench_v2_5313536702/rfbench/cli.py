import argparse
import copy
import importlib.metadata
import json
import os
import platform
import sys
import time
import traceback
from pathlib import Path

from . import __version__
from .core import atomic_json, csv_write, digest, file_hash, grouped_splits, log
from .data import prepare

DEFAULTS=dict(size=224,length=224,rank=9,epochs=80,patience=12,batch_size=4,workers=0,
    lr=.001,foundation_lr=.0001,foundation_tune="head",smooth=1e-5,amp=True,
    device="auto",cpu_threads=4,process_epochs=400,process_patience=50,process_lr=.003,
    physics_weight=.1,corruptions=True,seed=42,ensemble_members=3,train_fraction=1.,
    holdout_material=None,holdout_feature=None,holdout_tail="high",holdout_ratio=.2,
    extended=False,covariance="full")
MICRO=["unet","da2","da3","ours0","ours1","ours2","no_uncertainty","no_smooth"]
TI=["mean","ridge","svr","gpr","rf","xgb","mlp","polynomial4_mlp","huber_mlp",
    "physics_only","physics_residual_gpr","pgnn"]
REPR=["poly:5","cheb:5","pca:5","bspline:5","bspline:9","bspline:13"]


def source_hash():
    return digest({p.name:file_hash(p) for p in sorted(Path(__file__).parent.glob("*.py"))})


def plan(index,config,work):
    from .tabular import PHYSICAL
    jobs=[]
    splits={}
    source=source_hash()
    micro_models=["unet","da2","da3"]+[f"ours{k}" for k in range(config["ensemble_members"])]+["no_uncertainty","no_smooth"]
    ti_models=TI+(["chebyshev4_mlp","generic_l2","pgnn_coeff","physics_residual_svr"] if config["extended"] else [])
    specs=[("micro","micro",3,micro_models),("ti","ti",5,ti_models),
           ("vision","vision",5,["unet","segformer"]),
           ("representation","micro",3,REPR)]
    if index["datasets"].get("znse"):
        specs.extend([("znse_image","znse",3,micro_models),("znse_process","znse",3,ti_models),
                      ("paired","znse",3,["proxy_mse","proxy_uncertainty","proxy_physics","proxy_full"])])
    for block,dataset,folds,models in specs:
        records=index["datasets"][dataset]
        error=None
        try:
            if not records:raise ValueError(f"No usable {dataset} records")
            split=make_splits(records,folds,config,dataset)
            folds=len(split)
            splits[block]=split
        except ValueError as e:
            error=str(e)
        for fold in range(folds):
            for model in models:
                seed=config["seed"]+(int(model[-1]) if model.startswith("ours") else 0)
                job_id=f"{block}__{model.replace(':','_')}__f{fold}"
                entry=dict(id=job_id,block=block,dataset=dataset,model=model,fold=fold,seed=seed)
                if error:entry["blocked"]=error
                if model in PHYSICAL and not error:
                    from .tabular import physics_config,Blocked
                    try:physics_config(index["root"],dataset,records)
                    except Blocked as e:entry["blocked"]=str(e)
                if model.startswith("proxy") and not error:
                    cf=work/"crossfit"/f"f{fold}"/"targets.npz"
                    if not cf.exists():entry["blocked"]="Paired stage requires crossfit command first"
                physical=Path(index["root"])/"physics.json"
                physical_hash=file_hash(physical) if physical.exists() and model in PHYSICAL else None
                entry["signature"]=digest([entry,config,index["fingerprint"],source,physical_hash])
                jobs.append(entry)
    atomic_json(work/"splits.json",splits)
    atomic_json(work/"plan.json",dict(jobs=jobs,index_fingerprint=index["fingerprint"],config=config,source_hash=source))
    csv_write(work/"plan.csv",jobs)
    ready=sum("blocked" not in j for j in jobs)
    log(f"PLAN {len(jobs)} scheduled jobs, {ready} ready, {len(jobs)-ready} blocked")
    return jobs,splits


def make_splits(records,folds,config,dataset):
    import numpy as np
    groups=np.array([r["group"] for r in records])
    test_groups=None
    if config["holdout_material"] and dataset=="micro":
        test_groups=sorted({r["group"] for r in records if r["stratum"]==config["holdout_material"]})
    if config["holdout_feature"] and dataset in ("ti","znse"):
        name=config["holdout_feature"]
        if name not in records[0]["feature_names"]:raise ValueError(f"Unknown held-out feature: {name}")
        col=records[0]["feature_names"].index(name)
        values={r["group"]:r["features"][col] for r in records}
        levels=sorted(set(values.values()))
        k=max(1,int(np.ceil(len(levels)*config["holdout_ratio"])))
        selected=set(levels[-k:] if config["holdout_tail"]=="high" else levels[:k])
        test_groups=sorted(g for g in values if values[g] in selected)
    if test_groups is not None:
        if not test_groups:raise ValueError("Requested holdout has no specimens")
        pool=np.array(sorted(set(groups)-set(test_groups)))
        np.random.default_rng(config["seed"]).shuffle(pool)
        ncal=max(2,int(.15*len(pool)))
        nval=max(2,int(.18*len(pool)))
        if len(pool)-ncal-nval<3:raise ValueError("Not enough remaining groups for holdout fit")
        parts=dict(cal=pool[:ncal],val=pool[ncal:ncal+nval],train=pool[ncal+nval:],test=test_groups)
        split=[{k:np.flatnonzero(np.isin(groups,v)).tolist() for k,v in parts.items()}]
        split[0]["fold"]=0
    else:split=grouped_splits(records,folds,config["seed"])
    if not 0<config["train_fraction"]<=1:raise ValueError("--train-fraction must be in (0,1]")
    if config["train_fraction"]<1:
        for s in split:
            available=np.unique(groups[s["train"]])
            np.random.default_rng(config["seed"]+s["fold"]).shuffle(available)
            count=int(np.ceil(len(available)*config["train_fraction"]))
            if count<3:raise ValueError("Requested train fraction leaves fewer than three independent groups")
            selected=set(available[:count])
            s["train"]=[i for i in s["train"] if groups[i] in selected]
    return split


def run(index,config,work,blocks=None,models=None,max_jobs=None):
    from .engine import run_image,evaluate_saved,ensemble_outputs
    from .tabular import run_tabular,run_representation,Blocked
    jobs,splits=plan(index,config,work)
    attempted=0
    failure=False
    for job in jobs:
        if blocks and job["block"] not in blocks:continue
        if models and job["model"] not in models:continue
        if max_jobs is not None and attempted>=max_jobs:break
        out=work/"runs"/job["id"]
        out.mkdir(parents=True,exist_ok=True)
        status=out/"status.json"
        if status.exists():
            previous=json.loads(status.read_text())
            if previous.get("signature")!=job["signature"] and previous.get("status")!="BLOCKED":
                raise RuntimeError(f"Configuration/data/source changed for {job['id']}. Use a fresh --work directory; existing results are preserved.")
            if previous.get("status")=="DONE":
                log("CACHED "+job["id"])
                continue
        info=dict(job=job,signature=job["signature"],status="BLOCKED" if "blocked" in job else "RUNNING")
        if "blocked" in job:
            info["reason"]=job["blocked"]
            atomic_json(status,info)
            log(f"BLOCKED {job['id']}: {job['blocked']}")
            continue
        atomic_json(status,info)
        attempted+=1
        log(f"START {job['id']}")
        try:
            records=index["datasets"][job["dataset"]]
            split=splits[job["block"]][job["fold"]]
            if job["block"] in ("micro","vision","znse_image"):
                stats=run_image(records,split,job,config,work,out)
                if job["model"]=="unet" and job["block"]!="vision":
                    from .controls import run_controls
                    stats["auxiliary_cpu_fits"]=run_controls(records,split,config,out)
            elif job["block"]=="representation":
                stats=run_representation(records,split,job,config,out)
            else:stats=run_tabular(records,split,job,config,index,work,out)
            evaluate_saved(records,out,seg=job["block"]=="vision")
            info.update(status="DONE",**stats)
            atomic_json(status,info)
            log(f"DONE {job['id']}")
        except Blocked as e:
            info.update(status="BLOCKED",reason=str(e))
            atomic_json(status,info)
            log(f"BLOCKED {job['id']}: {e}")
        except KeyboardInterrupt:
            info.update(status="INTERRUPTED",reason="User interrupted; rerun the same command to resume")
            atomic_json(status,info)
            raise
        except Exception as e:
            failure=True
            info.update(status="FAILED",reason=f"{type(e).__name__}: {e}")
            atomic_json(status,info)
            (out/"traceback.txt").write_text(traceback.format_exc())
            log(f"FAILED {job['id']}: {e}; see {out/'traceback.txt'}")
        finally:
            import gc
            gc.collect()
            import torch
            if torch.cuda.is_available():torch.cuda.empty_cache()
    # Derived ensembles reuse already fitted members; no additional training jobs.
    for block in ("micro","znse_image"):
        if blocks and block not in blocks:continue
        for fold in range(len(splits.get(block,[]))):
            members=[work/"runs"/f"{block}__ours{k}__f{fold}" for k in range(config["ensemble_members"])]
            if not all((p/"status.json").exists() and json.loads((p/"status.json").read_text()).get("status")=="DONE" for p in members):continue
            out=work/"runs"/f"{block}__ensemble__f{fold}"
            ensemble_outputs(members,out)
            dataset="micro" if block=="micro" else "znse"
            evaluate_saved(index["datasets"][dataset],out)
            atomic_json(out/"status.json",dict(status="DONE",derived=True,model_fits=0,
                job=dict(id=out.name,block=block,model="ensemble",fold=fold)))
    return failure


def environment(work):
    packages={}
    for name in ("torch","torchvision","numpy","scipy","scikit-learn","transformers","xgboost","surfalize","depth-anything-3"):
        try:packages[name]=importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:packages[name]=None
    atomic_json(work/"environment.json",dict(python=sys.version,platform=platform.platform(),packages=packages,version=__version__))


def main():
    p=argparse.ArgumentParser(description="ReliefForge Bench: foreground, resumable grouped experiments")
    p.add_argument("command",choices=["all","adaptive","prepare","plan","run","report","crossfit","selftest"])
    p.add_argument("--root",type=Path,default=Path("/home/tahiti/ReliefForge"))
    p.add_argument("--work",type=Path)
    p.add_argument("--blocks",nargs="+")
    p.add_argument("--models",nargs="+")
    p.add_argument("--max-jobs",type=int)
    for name in ("epochs","batch_size","workers","size","length","rank","process_epochs","cpu_threads","ensemble_members"):
        p.add_argument("--"+name.replace("_","-"),dest=name,type=int)
    p.add_argument("--device",choices=["auto","cpu","cuda"])
    p.add_argument("--no-corruptions",action="store_true")
    p.add_argument("--train-fraction",type=float)
    p.add_argument("--physics-weight",type=float)
    p.add_argument("--smooth",type=float)
    p.add_argument("--holdout-material")
    p.add_argument("--holdout-feature")
    p.add_argument("--holdout-tail",choices=["low","high"])
    p.add_argument("--holdout-ratio",type=float)
    p.add_argument("--extended",action="store_true",default=None)
    p.add_argument("--covariance",choices=["full","diagonal"])
    p.add_argument("--cpu-target",type=float,default=80.)
    p.add_argument("--reserve-ram-gb",type=float,default=8.)
    p.add_argument("--gpu-start-gb",type=float,default=8.)
    p.add_argument("--gpu-reserve-gb",type=float,default=4.)
    p.add_argument("--gpu-limit-gb",type=float,default=12.)
    p.add_argument("--max-cpu-workers",type=int,default=32)
    p.add_argument("--min-cpu-workers",type=int,default=1)
    p.add_argument("--cpu-image-threads",type=int,default=2)
    p.add_argument("--poll-seconds",type=float,default=5.)
    p.add_argument("--reuse-work",type=Path)
    p.add_argument("--no-gpu",action="store_true")
    args=p.parse_args()
    if args.command=="selftest":
        from .selftest import main as tests
        tests()
        from .test_adaptive import main as adaptive_tests
        adaptive_tests()
        return
    if args.command=="adaptive":
        from threadpoolctl import threadpool_limits
        pool_limit=threadpool_limits(limits=1)
        try:os.nice(15)
        except OSError:pass
    work=(args.work or args.root/("experiments_adaptive_v2" if args.command=="adaptive" else "experiments_v1")).resolve()
    work.mkdir(parents=True,exist_ok=True)
    import fcntl
    lock=open(work/"run.lock","a+")
    try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:raise RuntimeError("This work directory already has a running process")
    config=DEFAULTS.copy()
    cp=work/"config.json"
    if cp.exists():config.update(json.loads(cp.read_text()))
    for key in DEFAULTS:
        value=getattr(args,key,None)
        if value is not None:config[key]=value
    if args.no_corruptions:config["corruptions"]=False
    if config["size"]%14:raise ValueError("--size must be a multiple of 14 for DA2/DA3")
    # Saving the config makes the same unqualified command resume the same settings.
    atomic_json(cp,config)
    environment(work)
    if args.command in ("all","prepare") or (args.command=="adaptive" and not (work/"index.json").exists()):
        index=prepare(args.root,work,config["size"],config["length"])
    else:
        ip=work/"index.json"
        if not ip.exists():raise ValueError("Run prepare or all first")
        index=json.loads(ip.read_text())
        if (index["size"],index["length"])!=(config["size"],config["length"]):
            raise ValueError("Cache resolution differs: use prepare with a fresh work directory")
    if args.command in ("all","plan"):plan(index,config,work)
    failed=False
    if args.command=="adaptive":
        from .adaptive import run_adaptive
        failed=run_adaptive(index,config,work,args)
    if args.command in ("all","run"):
        failed=run(index,config,work,args.blocks,args.models,args.max_jobs)
    if args.command=="crossfit":
        from .paired import crossfit
        crossfit(index,config,work)
    if args.command in ("all","run","report"):
        from .report import report
        report(work)
    if failed:raise SystemExit(2)


if __name__=="__main__":
    try:main()
    except KeyboardInterrupt:
        log("Interrupted. Checkpoints preserved; rerun the same command.")
        raise SystemExit(130)
