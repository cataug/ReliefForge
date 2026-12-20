import copy
import json
import math
import time
from collections import Counter
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import Dataset, DataLoader
from scipy.ndimage import gaussian_filter, binary_erosion, binary_dilation
from scipy.stats import spearmanr
from .core import (log, seed_all, atomic_json, save_npz, shape_metrics, group_mean,
                   csv_write, scalar_q, conformal_radius)
from .models import ProfileModel, SegmentationModel
from .data import arrays


def safe_checkpoint(path,state):
    temp=Path(path).with_suffix(".part")
    torch.save(state,temp)
    temp.replace(path)


class Images(Dataset):
    def __init__(self,records,indices,scale=1.,seg=False,augment=False,corruption=None):
        self.records,self.indices=records,list(indices)
        self.scale,self.seg,self.augment,self.corruption=scale,seg,augment,corruption

    def __len__(self):
        return len(self.indices)

    def __getitem__(self,k):
        idx=self.indices[k]
        with np.load(self.records[idx]["cache"],allow_pickle=False) as f:
            image=f["image"].astype("float32")/255
            y=f["mask"].astype("float32") if self.seg else f["y"].astype("float32")/self.scale
        if self.corruption:
            kind,level=self.corruption
            rng=np.random.default_rng(idx+level*100)
            if kind=="noise": image=np.clip(image+rng.normal(0,[.02,.06,.12][level-1],image.shape),0,1)
            if kind=="blur": image=gaussian_filter(image,([.6,1.2,2.4][level-1],)*2+(0,))
            if kind=="contrast": image=np.clip((image-.5)*[.7,.4,.2][level-1]+.5,0,1)
            if kind=="occlusion":
                n=int(image.shape[0]*[.1,.2,.35][level-1])
                a,b=rng.integers(0,image.shape[0]-n+1,size=2)
                image[a:a+n,b:b+n]=.5
        if self.augment and np.random.rand()<.5:
            image=image[:,::-1]
            y=y[...,::-1]
        if self.augment and np.random.rand()<.5:
            image=image[::-1]
            y=y[...,::-1,:] if self.seg else y[::-1]
        return torch.from_numpy(np.ascontiguousarray(image.transpose(2,0,1))).float(),torch.from_numpy(y.copy()),idx


def loader(dataset,config,shuffle=False,seed=42):
    generator=torch.Generator().manual_seed(seed)
    return DataLoader(dataset,batch_size=config["batch_size"],shuffle=shuffle,
                      num_workers=config["workers"],pin_memory=torch.cuda.is_available(),
                      generator=generator)


def seg_loss(logits,target):
    prob=logits.sigmoid()
    dice=1-(2*(prob*target).sum((2,3))+1)/(prob.sum((2,3))+target.sum((2,3))+1)
    return F.binary_cross_entropy_with_logits(logits,target,reduction="none").mean((1,2,3))+dice.mean(1)


def run_image(records,split,job,config,work,out,control=None):
    seed=job["seed"]
    seed_all(seed)
    torch.set_num_threads(config["cpu_threads"])
    device=torch.device(config["device"] if config["device"]!="auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
    if device.type=="cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but not available")
    seg=job["block"]=="vision"
    train,val=split["train"],split["val"]
    y=arrays([records[i] for i in train],"mask" if seg else "y")
    scale=1. if seg else max(float(np.median(np.sqrt((y**2).mean((-1,-2))))),1e-3)
    if seg:
        model=SegmentationModel(job["model"],work)
    else:
        model=ProfileModel(job["model"],config["length"],y.shape[1],work,
                           rank=config["rank"],tune=config["foundation_tune"])
    model.to(device)
    n_parameters=sum(p.numel() for p in model.parameters())
    lr=config["foundation_lr"] if job["model"] in ("da2","da3","segformer") else config["lr"]
    opt=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=lr,weight_decay=1e-4)
    amp=device.type=="cuda" and config["amp"]
    dtype=torch.bfloat16 if amp and torch.cuda.is_bf16_supported() else torch.float16
    scaler=torch.amp.GradScaler("cuda",enabled=amp and dtype==torch.float16)
    def context():
        return torch.autocast("cuda",dtype=dtype) if amp else nullcontext()
    counts=Counter(records[i]["group"] for i in train)
    w={i:len(train)/(len(counts)*counts[records[i]["group"]]) for i in train}
    train_ds=Images(records,train,scale,seg,augment=job["block"]=="micro" or seg)
    val_loader=loader(Images(records,val,scale,seg),config)
    last,best=out/"last.pt",out/"best.pt"
    start,best_score,bad=0,float("inf"),0
    started=time.time()
    previous_seconds=0.
    device_history=[]
    previous_peak=0.
    if last.exists():
        state=torch.load(last,map_location="cpu",weights_only=False)
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        if scaler.is_enabled() and state.get("scaler"):
            scaler.load_state_dict(state["scaler"])
        start,best_score,bad=state["epoch"]+1,state["best_score"],state["bad"]
        previous_seconds=state.get("elapsed_seconds",0.)
        device_history=state.get("device_history",[])
        previous_peak=state.get("peak_gpu_mib",0.)
        log(f"RESUME {job['id']} epoch {start}")
    device_history.append(dict(device=str(device),start_epoch=start,cpu_threads=config["cpu_threads"],amp=amp))
    if device.type=="cuda":torch.cuda.reset_peak_memory_stats(device)
    for epoch in range(start,config["epochs"]):
        if bad>=config["patience"]:break
        if control:
            control.update(stage="training",epoch=epoch,epochs=config["epochs"],device=str(device))
            control.check()
        seed_all(seed+epoch)
        model.train()
        total=0.
        for image,target,ids in loader(train_ds,config,True,seed+epoch):
            image,target=image.to(device),target.to(device)
            opt.zero_grad(set_to_none=True)
            with context():
                if seg: loss_i=seg_loss(model(image),target)
                else:
                    mu,variance=model(image)
                    if model.nll:
                        loss_i=.5*((target-mu).square()/variance+variance.log()).mean((1,2))
                    elif job["model"]=="no_uncertainty":loss_i=(mu-target).square().mean((1,2))
                    else:loss_i=F.smooth_l1_loss(mu,target,reduction="none").mean((1,2))
                    if model.project and job["model"]!="no_smooth":
                        loss_i=loss_i+config["smooth"]*torch.diff(mu,n=2,dim=-1).square().mean((1,2))*(config["length"]-1)**4
                weights=torch.tensor([w[int(i)] for i in ids],device=device)
                loss=(loss_i*weights).mean()
            if not torch.isfinite(loss):raise RuntimeError("Non-finite training loss")
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(),5.)
            scaler.step(opt)
            scaler.update()
            total+=loss.item()*len(ids)
        model.eval()
        errors,groups=[],[]
        with torch.no_grad():
            for image,target,ids in val_loader:
                image,target=image.to(device),target.to(device)
                with context():
                    if seg:err=seg_loss(model(image),target)
                    else:err=abs(model(image)[0]-target).mean((1,2))*scale
                errors.extend(err.float().cpu().numpy().tolist())
                groups.extend(records[int(i)]["group"] for i in ids)
        score=group_mean(errors,groups)
        if score<best_score:
            best_score,bad=score,0
            safe_checkpoint(best,dict(model=model.state_dict(),scale=scale,job=job,score=score))
        else:bad+=1
        safe_checkpoint(last,dict(model=model.state_dict(),optimizer=opt.state_dict(),
            scaler=scaler.state_dict(),epoch=epoch,best_score=best_score,bad=bad,
            elapsed_seconds=previous_seconds+time.time()-started,device_history=device_history,
            peak_gpu_mib=max(previous_peak,torch.cuda.max_memory_allocated(device)/2**20 if device.type=="cuda" else 0.)))
        log(f"{job['id']} epoch {epoch+1}/{config['epochs']} loss={total/len(train):.5f} val={score:.5f} best={best_score:.5f}")
        if control:
            control.update(stage="checkpoint",epoch=epoch+1,epochs=config["epochs"],device=str(device))
            if epoch+1<config["epochs"] and bad<config["patience"]:control.check()
    if control:control.update(stage="evaluation",device=str(device),epoch=config["epochs"])
    state=torch.load(best,map_location="cpu",weights_only=False)
    model.load_state_dict(state["model"])
    model.eval()
    latency=[]
    for partition in ("cal","test"):
        infer(model,records,split[partition],config,scale,device,seg,out/f"{partition}.npz",context,latency=latency)
    if not seg and config["corruptions"]:
        for kind in ("noise","blur","contrast","occlusion"):
            for level in (1,2,3):
                infer(model,records,split["test"],config,scale,device,seg,
                    out/f"corrupt_{kind}_{level}.npz",context,corruption=(kind,level))
    return dict(parameters=n_parameters,trainable=sum(p.numel() for p in model.parameters() if p.requires_grad),
        seconds=previous_seconds+time.time()-started,latency_ms=float(np.median(latency[1:] or latency))*1000,
        peak_gpu_mib=max(previous_peak,torch.cuda.max_memory_allocated(device)/2**20 if device.type=="cuda" else 0),
        model_fits=1,scale_um=scale,best_val=best_score,device_history=device_history)


def infer(model,records,indices,config,scale,device,seg,path,context=nullcontext,corruption=None,latency=None):
    preds,vars_,targets,ix=[],[],[],[]
    ds=Images(records,indices,scale,seg,corruption=corruption)
    with torch.no_grad():
        for image,target,ids in loader(ds,config):
            image=image.to(device)
            if device.type=="cuda":torch.cuda.synchronize()
            begin=time.perf_counter()
            with context():
                if seg:
                    mu=model(image).sigmoid()
                    variance=mu*(1-mu)
                else:mu,variance=model(image)
            if device.type=="cuda":torch.cuda.synchronize()
            if latency is not None:latency.append((time.perf_counter()-begin)/len(ids))
            preds.append(mu.float().cpu().numpy()*scale)
            vars_.append(variance.float().cpu().numpy()*scale**2)
            targets.append(target.numpy()*scale)
            ix.extend(ids.tolist())
    save_npz(path,pred=np.concatenate(preds),variance=np.concatenate(vars_),
             y=np.concatenate(targets),indices=np.array(ix))


def boundary_f1(y,p):
    a=y ^ binary_erosion(y)
    b=p ^ binary_erosion(p)
    if not a.any() and not b.any():return None
    precision=(b & binary_dilation(a,iterations=2)).sum()/max(b.sum(),1)
    recall=(a & binary_dilation(b,iterations=2)).sum()/max(a.sum(),1)
    return float(2*precision*recall/max(precision+recall,1e-12))


def evaluate_saved(records,out,seg=False):
    data=np.load(out/"test.npz",allow_pickle=False)
    rows=[]
    for k,idx in enumerate(data["indices"]):
        rec=records[int(idx)]
        y,p,v=data["y"][k],data["pred"][k],data["variance"][k]
        row=dict(id=rec["id"],group=rec["group"],stratum=rec.get("stratum",""))
        if seg:
            for c,name in enumerate(("burr","scratch")):
                truth,est=y[c]>.5,p[c]>.5
                inter=(truth & est).sum()
                union=(truth | est).sum()
                row["dice_"+name]=float(2*inter/(truth.sum()+est.sum())) if union else None
                row["iou_"+name]=float(inter/union) if union else None
                row["boundary_f1_"+name]=boundary_f1(truth,est)
                row["empty_correct_"+name]=int(not truth.any() and not est.any())
            for metric in ("dice","iou","boundary_f1"):
                vals=[row[metric+"_"+n] for n in ("burr","scratch") if row[metric+"_"+n] is not None]
                row["mean_"+metric]=float(np.mean(vals)) if vals else None
        else:
            row.update(shape_metrics(y,p,rec.get("span_um"),rec.get("groove",False)))
            row["uncertainty_um"]=float(np.sqrt(v).mean())
            row["gaussian_nll_um"]=float(.5*((y-p)**2/np.maximum(v,1e-8)+np.log(np.maximum(v,1e-8))).mean())
        rows.append(row)
    csv_write(out/"test_metrics.csv",rows)
    if not seg:
        calibrated_intervals(records,out)
        for path in out.glob("corrupt_*.npz"):
            d=np.load(path,allow_pickle=False)
            rr=[]
            for j,i in enumerate(d["indices"]):
                rec=records[int(i)]
                rr.append(dict(id=rec["id"],group=rec["group"],**shape_metrics(d["y"][j],d["pred"][j],rec.get("span_um"),rec.get("groove",False)),
                    uncertainty_um=float(np.sqrt(d["variance"][j]).mean())))
            csv_write(path.with_suffix(".csv"),rr)
    return rows


def calibrated_intervals(records,out):
    cal=np.load(out/"cal.npz",allow_pickle=False)
    test=np.load(out/"test.npz",allow_pickle=False)
    groove=all(records[int(i)].get("groove",False) for i in cal["indices"])
    # Fixed functional: groove depth or mean absolute profile deviation Ra.
    def qdist(d):
        rng=np.random.default_rng(567)
        samples=[]
        for _ in range(32):
            z=d["pred"]+rng.normal(size=d["pred"].shape)*np.sqrt(d["variance"])
            samples.append(scalar_q(z,groove))
        return scalar_q(d["y"],groove),scalar_q(d["pred"],groove),np.std(samples,axis=0)
    cy,cp,cs=qdist(cal)
    ty,tp,ts=qdist(test)
    groups=[records[int(i)]["group"] for i in cal["indices"]]
    # Fixed before calibration; no calibration-label-dependent scale selection.
    floor=1e-3
    output=[]
    for alpha in (.1,.05):
        radius=conformal_radius(cy,cp,cs,groups,alpha,floor)
        finite=np.isfinite(radius)
        for j,i in enumerate(test["indices"]):
            half=radius*(ts[j]+floor)
            output.append(dict(id=records[int(i)]["id"],group=records[int(i)]["group"],alpha=alpha,
                observable="depth_um" if groove else "Ra_um",finite=bool(finite),
                covered=bool(abs(ty[j]-tp[j])<=half) if finite else None,
                width_um=float(2*half) if finite else None,calibration_groups=len(set(groups))))
    csv_write(out/"intervals.csv",output)


def ensemble_outputs(member_dirs,out):
    out.mkdir(parents=True,exist_ok=True)
    for path in sorted(Path(member_dirs[0]).glob("*.npz")):
        if path.stem not in ("cal","test") and not path.stem.startswith("corrupt_"):
            continue
        members=[np.load(Path(d)/path.name,allow_pickle=False) for d in member_dirs]
        if not all(np.array_equal(d["indices"],members[0]["indices"]) for d in members):
            raise ValueError("Ensemble indices differ")
        means=np.stack([d["pred"] for d in members])
        var=np.mean([d["variance"] for d in members],axis=0)+means.var(axis=0)
        save_npz(out/path.name,pred=means.mean(0),variance=var,
                 y=members[0]["y"],indices=members[0]["indices"])
