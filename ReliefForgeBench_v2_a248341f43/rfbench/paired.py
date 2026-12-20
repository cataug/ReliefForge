"""Specimen-out-of-fold image observations for an explicit matched-data experiment."""
import copy
import json
from pathlib import Path

import numpy as np
from sklearn.model_selection import KFold
from .core import digest, atomic_json, save_npz, log, grouped_splits
from .engine import run_image
from .tabular import Blocked


def crossfit(index,config,work):
    records=index["datasets"].get("znse",[])
    if not records:raise Blocked("ZnSe/observations.csv with matched images, metrology and process inputs is required")
    if not all(r.get("features") for r in records):raise Blocked("Process features are missing")
    from .cli import make_splits,source_hash
    splits=make_splits(records,3,config,"znse")
    cfg=dict(config,corruptions=False)
    groups=np.array([r["group"] for r in records])
    n,length=len(records),config["length"]
    for fold,outer in enumerate(splits):
        folder=work/"crossfit"/f"f{fold}"
        folder.mkdir(parents=True,exist_ok=True)
        signature=digest([index["fingerprint"],cfg,outer,source_hash()])
        done=folder/"complete.json"
        if done.exists() and json.loads(done.read_text()).get("signature")==signature:
            log(f"CACHED crossfit f{fold}")
            continue
        if done.exists():raise RuntimeError("Crossfit configuration changed: use a fresh work directory")
        pred=np.full((n,1,length),np.nan,dtype="float32")
        covariance=np.full((n,length,length),np.nan,dtype="float32")
        train_groups=np.unique(groups[outer["train"]])
        if len(train_groups)<9:raise Blocked("Cross-fitting requires at least nine process-fitting specimen groups")
        def fit_members(split,name):
            members=[]
            for k in range(config["ensemble_members"]):
                out=folder/(name+f"_member{k}")
                out.mkdir(exist_ok=True)
                job=dict(id=f"crossfit_f{fold}_{name}_m{k}",block="znse_image",model=f"ours{k}",
                         fold=fold,seed=config["seed"]+k)
                manifest=out/"complete.json"
                if manifest.exists():
                    if json.loads(manifest.read_text())["signature"]!=signature:
                        raise RuntimeError("Stale crossfit member")
                else:
                    stats=run_image(records,split,job,cfg,work,out)
                    atomic_json(manifest,dict(signature=signature,model_fits=1,
                        train_groups=sorted({records[i]["group"] for i in split["train"]}),
                        validation_groups=sorted({records[i]["group"] for i in split["val"]}),
                        target_groups=sorted({records[i]["group"] for i in split["test"]}),
                        **{k:v for k,v in stats.items() if k!='model_fits'}))
                members.append(out)
            return members
        def store(members,partition):
            ds=[np.load(p/f"{partition}.npz",allow_pickle=False) for p in members]
            means=np.stack([d["pred"][:,0] for d in ds])
            avg=means.mean(0)
            alea=np.mean([d["variance"][:,0] for d in ds],axis=0)
            for j,idx in enumerate(ds[0]["indices"]):
                dev=means[:,j]-avg[j]
                pred[idx,0]=avg[j]
                covariance[idx]=np.diag(alea[j])+dev.T@dev/len(ds)
        for inner,(a,b) in enumerate(KFold(3,shuffle=True,random_state=config["seed"]+fold).split(train_groups)):
            available=train_groups[a].copy()
            np.random.default_rng(100+fold+inner).shuffle(available)
            nv=max(2,int(.2*len(available)))
            fitting=available[nv:]
            if len(fitting)<3:raise Blocked("Insufficient independent fitting groups for inner image model")
            hold=np.flatnonzero(np.isin(groups,train_groups[b])).tolist()
            s=dict(train=np.flatnonzero(np.isin(groups,fitting)).tolist(),
                   val=np.flatnonzero(np.isin(groups,available[:nv])).tolist(),cal=hold,test=hold)
            assert not set(groups[s["train"]]) & set(groups[hold])
            members=fit_members(s,f"inner{inner}")
            store(members,"test")
        # For independent calibration and test observations, fit only on outer training groups.
        members=fit_members(outer,"outer")
        store(members,"cal")
        store(members,"test")
        save_npz(folder/"targets.npz",pred=pred,covariance=covariance,index_fingerprint=np.array(index["fingerprint"]))
        atomic_json(done,dict(signature=signature,image_member_fits=4*config["ensemble_members"],training_groups=len(train_groups),
            protocol="Specimen-cross-fitted proxies; metrology retained only as independent process validation/test targets"))
        log(f"DONE crossfit f{fold}")
