#!/usr/bin/env python3
"""Audit saved ReliefForge pilot predictions. No training or benchmark edits.

Requires reliefforge_pilot.py and reliefforge_sanity_v2.py beside this script.
Default: CPU-only PR/threshold and group diagnostics. --train-gap additionally
loads saved MicroTopo weights for inference on TRAIN. No cal/test targets used.
Thresholds are selected on validation; tuned validation scores are exploratory.
"""
import argparse
import gc
import hashlib
import importlib
import json
import sys
import time
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0,str(Path(__file__).resolve().parent))
try:
    import reliefforge_pilot as pilot
except ImportError as error:
    raise SystemExit("Place this file beside reliefforge_pilot.py and reliefforge_sanity_v2.py") from error
base,np=pilot.base,pilot.np


def profile_summary(y,p,records,indices):
    rows=[]
    for k,i in enumerate(indices):
        a,b=y[k].astype(float),p[k].astype(float)
        c=base.shape_correlation(a,b);c=c[np.isfinite(c)]
        rows.append(dict(id=records[i]["id"],group=records[i]["group"],material=records[i].get("stratum",""),
            process=records[i].get("process",""),mae_um=float(abs(a-b).mean()),zero_mae_um=float(abs(a).mean()),
            target_rms_um=float(np.sqrt((a*a).mean())),pred_rms_um=float(np.sqrt((b*b).mean())),
            corr=float(c.mean()) if len(c) else float("nan")))
    grouped=[]
    for group in sorted({r["group"] for r in rows}):
        rr=[r for r in rows if r["group"]==group]
        row={k:rr[0][k] for k in ("group","material","process")}
        row["observations"]=len(rr)
        for key in ("mae_um","zero_mae_um","target_rms_um","pred_rms_um","corr"):
            a=np.array([r[key] for r in rr],float);a=a[np.isfinite(a)]
            row[key]=float(a.mean()) if len(a) else float("nan")
        row["skill0_pct"]=100*(1-row["mae_um"]/row["zero_mae_um"]) if row["zero_mae_um"] else float("nan")
        grouped.append(row)
    mae=float(np.mean([r["mae_um"] for r in grouped]));zero=float(np.mean([r["zero_mae_um"] for r in grouped]))
    corr=np.array([r["corr"] for r in grouped]);corr=corr[np.isfinite(corr)]
    return dict(mae_um=mae,zero_mae_um=zero,skill0_pct=100*(1-mae/zero) if zero else float("nan"),
                corr=float(corr.mean()) if len(corr) else float("nan"),groups=len(grouped)),grouped


def threshold_counts(items,c,thresholds):
    gt=[];tp=[];fp=[]
    for item in items:
        truth=item["y"][c].ravel();score=item["pred"][c].ravel()
        pos=np.sort(score[truth]);neg=np.sort(score[~truth])
        gt.append(len(pos));tp.append(len(pos)-np.searchsorted(pos,thresholds,side="right"))
        fp.append(len(neg)-np.searchsorted(neg,thresholds,side="right"))
    return np.array(gt),np.array(tp).T,np.array(fp).T


def dice_values(gt,tp,fp):
    denom=gt+tp+fp
    return np.divide(2*tp,denom,out=np.full_like(denom,np.nan,dtype=float),where=denom>0)


def macro_dice(a,b):
    values=np.stack([a,b]);count=np.isfinite(values).sum(0)
    row=np.divide(np.nansum(values,axis=0),count,out=np.full(count.shape,np.nan),where=count>0)
    row=row[np.isfinite(row)]
    return float(row.mean()) if len(row) else float("nan")


def class_metrics(gt,tp,fp):
    t,f,n=float(tp.sum()),float(fp.sum()),float(gt.sum())
    d=dice_values(gt,tp,fp);finite=d[np.isfinite(d)];positive=gt>0
    return dict(precision=t/(t+f) if t+f else 0.,recall=t/n if n else float("nan"),
        pixel_dice=2*t/(n+t+f) if n+t+f else float("nan"),
        image_dice=float(finite.mean()) if len(finite) else float("nan"),
        positive_image_dice=float(d[positive].mean()) if positive.any() else float("nan"),
        empty_image_fp=float((fp[~positive]>0).mean()) if (~positive).any() else float("nan"),
        foreground_pixels=int(n),predicted_pixels=int(t+f))


class Audit(base.FocusRun):
    def __init__(self,args):
        self.args=args;self.root=args.root.resolve();self.pilot=args.pilot.resolve()
        self.protocol=base.read(self.pilot/"protocol.json")
        if not self.protocol:
            raise ValueError("Pilot protocol.json unavailable")
        oldargs=self.protocol["args"];science=self.protocol["scientific"]
        self.args.fold=int(science["fold"])
        self.work=Path(oldargs.get("work") or self.root/"experiments_adaptive_v2").resolve()
        for name,key in (("index.json","index"),("splits.json","splits")):
            if hashlib.sha256((self.work/name).read_bytes()).hexdigest()!=science[key]:
                raise ValueError(f"Original {name} changed since this pilot")
        self.index=base.read(self.work/"index.json");self.splits=base.read(self.work/"splits.json")
        self.config=base.read(self.work/"config.json")
        self.out=self.root/"STATS"/datetime.now().astimezone().strftime("pilot_audit_%Y%m%d_%H%M%S_%f")
        self.out.mkdir(parents=True,exist_ok=False);self.logfile=(self.out/"report.txt").open("a",buffering=1)
        self.torch=None;self.errors=[]
        dirs=[Path(args.code_dir or oldargs["code_dir"])] if (args.code_dir or oldargs.get("code_dir")) else [
            self.root/"ReliefForgeBench_v2_5313536702",self.root/"ReliefForgeBench",*sorted(self.root.glob("ReliefForgeBench_v2_*"),reverse=True)]
        self.code=next((p.resolve() for p in dirs if (p/"rfbench/models.py").is_file()),None)
        if self.code:sys.path.insert(0,str(self.code))
        self.log("ReliefForge — saved pilot audit; NO TRAINING")
        self.log(f"Pilot: {self.pilot}\nOutput: {self.out}")
        self.log("All threshold tuning below uses validation only; it is not an independent test result.")

    def micro(self):
        records=self.index["datasets"]["micro"];val=self.split("micro")["val"]
        summaries=[]
        for name in ("micro_mse64","micro_relative_mse64"):
            file=self.pilot/name/"best_val.npz"
            if not file.exists():continue
            with np.load(file,allow_pickle=False) as d:
                y,p,indices=d["y"],d["pred"],d["indices"].astype(int).tolist()
            if set(indices)!=set(val):raise ValueError("Saved MicroTopo indices differ from validation")
            metrics,rows=profile_summary(y,p,records,indices)
            summaries.append(dict(model=name,partition="val",**metrics));base.write_csv(self.out/(name+"_val_groups.csv"),rows)
            self.log(f"{name}/VAL: MAE={metrics['mae_um']:.4f}, skill0={metrics['skill0_pct']:.2f}%, corr={metrics['corr']:.3f}")
            self.log("Largest validation-group errors (descriptive; groups are not removed):")
            for row in sorted(rows,key=lambda r:-r["mae_um"])[:5]:
                self.log(f"  {row['group']} [{row['material']}]: MAE={row['mae_um']:.3f}, zero={row['zero_mae_um']:.3f}, skill0={row['skill0_pct']:.1f}%")
            if self.args.train_gap:
                if self.code is None:raise ValueError("rfbench source required for --train-gap")
                science=self.protocol["scientific"]
                current={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (self.code/"rfbench").glob("*.py")}
                if current!=science["source"]:raise ValueError("Model source differs from pilot; refusing checkpoint inference")
                torch=self.torch_setup();state=torch.load(self.pilot/name/"best.pt",map_location="cpu",weights_only=False)
                ix=self.split("micro")["train"]
                with np.load(records[ix[0]]["cache"],allow_pickle=False) as d:first=d["y"]
                model=self.models.ProfileModel("no_uncertainty",first.shape[-1],first.shape[0],self.out,rank=int(science["rank"]))
                model.load_state_dict(state["model"],strict=True);device=self.device();model.to(device);model.eval()
                def infer(device):
                    truth,pred=[],[]
                    with torch.no_grad():
                        for k,i in enumerate(ix):
                            with np.load(records[i]["cache"],allow_pickle=False) as d:
                                image=d["image"];truth.append(d["y"])
                            x=torch.tensor(image.transpose(2,0,1).copy(),dtype=torch.float32,device=device)[None]/255
                            pred.append(model(x)[0][0].cpu().numpy()*float(state["scale"]))
                            if (k+1)%40==0:self.log(f"  {name}: TRAIN inference {k+1}/{len(ix)} on {device}")
                    return np.stack(truth),np.stack(pred)
                try:a,b=infer(device)
                except torch.cuda.OutOfMemoryError:
                    self.log("Inference allocator cap hit; continuing on CPU")
                    model.to("cpu");torch.cuda.empty_cache();a,b=infer("cpu")
                train_metrics,train_rows=profile_summary(a,b,records,ix)
                summaries.append(dict(model=name,partition="train",**train_metrics))
                base.write_csv(self.out/(name+"_train_groups.csv"),train_rows)
                self.log(f"{name}/TRAIN: MAE={train_metrics['mae_um']:.4f}, skill0={train_metrics['skill0_pct']:.2f}%, corr={train_metrics['corr']:.3f}")
                del model,state,a,b;gc.collect()
                if torch.cuda.is_available():torch.cuda.empty_cache()
        base.write_csv(self.out/"micro_train_val_summary.csv",summaries)

    def groove(self):
        from sklearn.metrics import precision_recall_curve
        folder=self.pilot/"groove_native_balanced";items=[]
        for file in sorted(folder.glob("best_val_*.npz")):
            with np.load(file,allow_pickle=False) as d:
                p,y,i=d["pred"],d["y"]>.5,int(d["index"])
            if p.shape!=y.shape or not np.isfinite(p).all() or p.min()<0 or p.max()>1:
                raise ValueError(f"Invalid saved segmentation: {file}")
            items.append(dict(index=i,pred=p,y=y))
        if not items:
            self.log("No saved native validation probabilities; Groove audit skipped.");return
        if sorted(r["index"] for r in items)!=sorted(self.split("vision")["val"]):
            raise ValueError("Saved native predictions do not match validation identities")
        candidates=[];class_rows=[]
        for c,label in enumerate(("burr","scratch")):
            self.log(f"[PR] {label}: exact pixel ranking across {len(items)} validation images")
            y=np.concatenate([r["y"][c].ravel() for r in items]);p=np.concatenate([r["pred"][c].ravel() for r in items])
            prevalence=float(y.mean());micro_opt=.5
            if y.any():
                precision,recall,threshold=precision_recall_curve(y,p)
                ap=float(-np.sum(np.diff(recall)*precision[:-1]))
                f1=np.divide(2*precision[:-1]*recall[:-1],precision[:-1]+recall[:-1],
                             out=np.zeros_like(threshold,dtype=float),where=precision[:-1]+recall[:-1]>0)
                # sklearn uses >= threshold; saved pilot masks use strict > threshold.
                micro_opt=float(np.nextafter(threshold[int(np.argmax(f1))],-np.inf))
                base.write_csv(self.out/("pr_"+label+"_sampled.csv"),[
                    dict(precision=float(precision[k]),recall=float(recall[k]))
                    for k in np.unique(np.linspace(0,len(precision)-1,min(1000,len(precision))).astype(int))])
                del precision,recall,threshold,f1
            else:ap=float("nan")
            row=dict(label=label,pixels=len(y),positive_pixels=int(y.sum()),prevalence=prevalence,
                     AP=ap,AP_over_constant=ap/prevalence if prevalence else float("nan"))
            class_rows.append(row);self.log(f"  {label}: AP={ap:.6f}, constant AP={prevalence:.6f}, lift={row['AP_over_constant']:.1f}x")
            candidates.append(np.unique(np.r_[.01,.05,.1,.2,.3,.4,.5,.6,.7,.8,.85,.9,.925,.95,.97,.98,.99,.995,.999,.9995,.9999,1.,micro_opt]))
            del y,p;gc.collect()
        base.write_csv(self.out/"groove_AP.csv",class_rows)
        counts=[threshold_counts(items,c,candidates[c]) for c in range(2)]
        grids=[]
        for c,label in enumerate(("burr","scratch")):
            gt,tps,fps=counts[c]
            for k,t in enumerate(candidates[c]):
                grids.append(dict(label=label,threshold=float(t),**class_metrics(gt,tps[k],fps[k])))
        base.write_csv(self.out/"groove_threshold_grid.csv",grids)
        joint=[]
        for a,t0 in enumerate(candidates[0]):
            for b,t1 in enumerate(candidates[1]):
                d0=dice_values(counts[0][0],counts[0][1][a],counts[0][2][a])
                d1=dice_values(counts[1][0],counts[1][1][b],counts[1][2][b])
                joint.append(dict(threshold_burr=float(t0),threshold_scratch=float(t1),
                    macro_dice=macro_dice(d0,d1),false_positive_pixels=int(counts[0][2][a].sum()+counts[1][2][b].sum()),a=a,b=b))
        best=max(joint,key=lambda r:(r["macro_dice"],-r["false_positive_pixels"]))
        base.write_csv(self.out/"groove_joint_validation_grid.csv",joint)
        i0=int(np.flatnonzero(candidates[0]==.5)[0]);i1=int(np.flatnonzero(candidates[1]==.5)[0])
        fixed=macro_dice(dice_values(counts[0][0],counts[0][1][i0],counts[0][2][i0]),dice_values(counts[1][0],counts[1][1][i1],counts[1][2][i1]))
        old=base.read(folder/"best_validation.json").get("val_dice")
        if old is not None and not np.isclose(fixed,old,rtol=1e-6,atol=1e-8):
            raise ValueError(f"Saved probability masks disagree with pilot summary: {fixed} versus {old}")
        self.log(f"Groove full-image macro Dice at 0.5: {fixed:.4f}")
        self.log(f"Best diagnostic VALIDATION grid: Dice={best['macro_dice']:.4f}, burr t={best['threshold_burr']:.6f}, scratch t={best['threshold_scratch']:.6f}")
        for c,label in enumerate(("burr","scratch")):
            gt,tp,fp=counts[c];k=best["a"] if c==0 else best["b"]
            m=class_metrics(gt,tp[k],fp[k])
            self.log(f"  tuned {label}: precision={m['precision']:.3f}, recall={m['recall']:.3f}, empty-image FP={m['empty_image_fp']:.3f}")
        base.write_json(self.out/"groove_validation_thresholds.json",dict(default_macro_dice=fixed,best=best,
            note="Selected on validation; not an independent performance estimate. No test data was scored."))

    def run(self):
        for label,func in (("micro",self.micro),("groove",self.groove)):
            try:func()
            except Exception as error:self.error(label,error)
        self.log(f"Errors: {len(self.errors)}\nOUTPUT: {self.out}")
        self.logfile.close();return 2 if self.errors else 0


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path("/home/tahiti/ReliefForge"));p.add_argument("--pilot",type=Path,required=True)
    p.add_argument("--code-dir",type=Path);p.add_argument("--train-gap",action="store_true")
    p.add_argument("--device",choices=("auto","cpu","cuda"),default="auto")
    p.add_argument("--gpu-start-gb",type=float,default=3.);p.add_argument("--gpu-reserve-gb",type=float,default=1.5);p.add_argument("--gpu-cap-gb",type=float,default=1.)
    return Audit(p.parse_args()).run()


if __name__=="__main__":
    raise SystemExit(main())
