#!/usr/bin/env python3
"""Three validation-only ReliefForge pilot fits. Requires reliefforge_sanity_v2.py
beside this file, the existing rfbench source/environment, and downloaded data.

Uses the original f0 train/val groups. No cal/test target or prediction is used.
Groove is trained on native positive/negative patches; validation tiles EVERY image
without GT-guided crop selection. These are feasibility results, not SOTA claims.
"""
import argparse
import gc
import hashlib
import importlib
import io
import json
import os
import sys
import tarfile
import time
from collections import Counter,defaultdict
from datetime import datetime
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parent))
try:
    import reliefforge_sanity_v2 as base
except ImportError as error:
    raise SystemExit("Place reliefforge_sanity_v2.py beside reliefforge_pilot.py and use .venv_rfbench/bin/python") from error
np,Image = base.np,base.Image
VERSION = "ReliefForge-validation-pilot-1.0"


def atomic_npz(path,**arrays):
    temp=path.with_suffix(".part")
    with temp.open("wb") as f:
        np.savez_compressed(f,**arrays)
    temp.replace(path)


def positions(length,patch,stride):
    last=max(0,length-patch)
    return sorted(set([*range(0,last+1,stride),last]))


class Pilot(base.FocusRun):
    def __init__(self,args):
        self.args=args
        self.root=args.root.expanduser().resolve()
        self.work=(args.work or self.root/"experiments_adaptive_v2").resolve()
        self.index=base.read(self.work/"index.json")
        self.config=base.read(self.work/"config.json")
        self.splits=base.read(self.work/"splits.json")
        if not self.index.get("datasets") or not self.splits:
            raise ValueError("index.json/splits.json unavailable; specify --work")
        candidates=[args.code_dir] if args.code_dir else [self.root/"ReliefForgeBench_v2_5313536702",self.root/"ReliefForgeBench",*sorted(self.root.glob("ReliefForgeBench_v2_*"),reverse=True)]
        self.code=next((p.resolve() for p in candidates if p and (p/"rfbench/models.py").is_file()),None)
        if self.code is None:
            raise ValueError("rfbench source unavailable; specify --code-dir")
        self.out=(args.resume.resolve() if args.resume else self.root/"PILOT"/datetime.now().astimezone().strftime(f"validation_f{args.fold}_%Y%m%d_%H%M%S_%f"))
        scientific=dict(fold=args.fold,seed=args.seed,rank=args.rank,micro_steps=args.micro_steps,vision_steps=args.vision_steps,
                        accumulate=args.accumulate,patch_size=args.patch_size,stride=args.stride,lr=args.lr,eval_every=args.eval_every,
                        index=hashlib.sha256((self.work/"index.json").read_bytes()).hexdigest(),
                        splits=hashlib.sha256((self.work/"splits.json").read_bytes()).hexdigest(),
                        dependency=hashlib.sha256(Path(base.__file__).read_bytes()).hexdigest(),
                        pilot_source=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                        source={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (self.code/"rfbench").glob("*.py")})
        signature=hashlib.sha256(json.dumps(scientific,sort_keys=True).encode()).hexdigest()
        if args.resume:
            old=base.read(self.out/"protocol.json")
            if old.get("signature")!=signature:
                raise ValueError("Resume protocol differs. Use the same settings or a new output directory.")
        self.out.mkdir(parents=True,exist_ok=bool(args.resume))
        self.logfile=(self.out/"report.txt").open("a",buffering=1)
        self.data,self.native,self.results,self.errors={}, {}, [], []
        self.torch=None
        self.force_cpu=False
        sys.path.insert(0,str(self.code))
        self.log(VERSION+" — VALIDATION ONLY")
        self.log(f"Read: {self.work}\nWrite: {self.out}")
        self.log("MicroTopo target remains the original five measured profiles. Variance/calibration are not evaluated in this mean-prediction pilot.")
        self.log("Groove validation covers full native images; crop coordinates depend on image dimensions, not validation masks.")
        base.write_json(self.out/"protocol.json",dict(version=VERSION,signature=signature,scientific=scientific,args=vars(args),
            script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))
        audit=[]
        for block in ("micro","vision"):
            if block not in self.splits:
                continue
            ss=self.split(block);records=self.index["datasets"][block]
            a={records[i]["group"] for i in ss["train"]};b={records[i]["group"] for i in ss["val"]}
            if a&b:
                raise ValueError(f"Group overlap in {block}")
            audit.append(dict(block=block,train_observations=len(ss["train"]),train_groups=len(a),val_observations=len(ss["val"]),val_groups=len(b)))
            self.log(f"{block}: train={len(ss['train'])}/{len(a)} groups, val={len(ss['val'])}/{len(b)} groups")
        base.write_csv(self.out/"split_audit.csv",audit)

    def cached(self,dataset,indices,key):
        values=[]
        allowed=set(self.split(dataset)["train"])|set(self.split(dataset)["val"])
        for i in indices:
            if i not in allowed:
                raise ValueError("Attempt to read a cal/test target")
            token=(dataset,i,key)
            if token not in self.data:
                with np.load(self.index["datasets"][dataset][i]["cache"],allow_pickle=False) as d:
                    self.data[token]=d[key]
            values.append(self.data[token])
        return np.stack(values)

    def prepare_native(self):
        if self.native:
            return
        records=self.index["datasets"]["vision"]
        ss=self.split("vision");allowed=set(ss["train"])|set(ss["val"])
        wanted={records[i]["source"]:i for i in allowed}
        decode=importlib.import_module("rfbench.data").decode_coco_mask
        archive=self.root/"VISION/Groove.tar.gz"
        self.log("Loading native Groove TRAIN/VAL images and original COCO masks")
        with tarfile.open(archive,"r:gz") as tar:
            members={m.name:m for m in tar.getmembers() if m.isfile()}
            for name in sorted(members):
                if not name.endswith(".coco.json"):
                    continue
                coco=json.load(tar.extractfile(members[name]))
                cats={int(c["id"]):c["name"] for c in coco.get("categories",[])}
                anns=defaultdict(list)
                for a in coco.get("annotations",[]):
                    anns[int(a["image_id"])].append(a)
                for item in coco.get("images",[]):
                    source=(Path(name).parent/Path(item["file_name"])).as_posix()
                    if source not in wanted:
                        hits=[s for s in wanted if Path(s).name==Path(item["file_name"]).name and Path(name).parent in Path(s).parents]
                        if len(hits)!=1:
                            continue
                        source=hits[0]
                    i=wanted[source]
                    if i in self.native:
                        raise ValueError(f"Duplicate native source resolution: {source}")
                    image=np.asarray(Image.open(io.BytesIO(tar.extractfile(members[source]).read())).convert("RGB"))
                    h,w=image.shape[:2]
                    if (h,w)!=(int(item["height"]),int(item["width"])):
                        raise ValueError(f"COCO dimensions mismatch: {source}")
                    mask=np.zeros((2,h,w),dtype="uint8")
                    for a in anns.get(int(item["id"]),[]):
                        c=("s_burr","s_scratch").index(cats[int(a["category_id"])])
                        mask[c]|=decode(a,h,w).astype("uint8")
                    self.native[i]=(image,mask)
        if set(self.native)!=allowed:
            raise ValueError(f"Missing native TRAIN/VAL images: {sorted(allowed-set(self.native))}")
        self.positive_images={c:[] for c in range(2)}
        self.foreground_coordinates={}
        for i in ss["train"]:
            for c in range(2):
                yy,xx=np.nonzero(self.native[i][1][c])
                if len(yy):
                    self.positive_images[c].append(i)
                    self.foreground_coordinates[(i,c)]=(yy,xx)
        self.log(f"Native Groove ready: {len(self.native)} images; no cal/test masks decoded")

    def train_patch(self,rng):
        ss=self.split("vision");train=ss["train"]
        # Half the draws are positive/class-balanced; the rest use true negative crops.
        positive=rng.random()<.5
        if positive:
            available=[c for c in range(2) if self.positive_images[c]]
            if not available:
                raise ValueError("No positive training masks")
            cls=int(rng.choice(available));choices=self.positive_images[cls]
            i=int(rng.choice(choices))
        else:
            i=int(rng.choice(train))
        image,mask=self.native[i];h,w=image.shape[:2];p=self.args.patch_size
        if positive:
            yy,xx=self.foreground_coordinates[(i,cls)];k=int(rng.integers(len(yy)))
            x=int(np.clip(xx[k]-p//2+rng.integers(-p//8,p//8+1),0,max(0,w-p)))
            y=int(np.clip(yy[k]-p//2+rng.integers(-p//8,p//8+1),0,max(0,h-p)))
        else:
            trials=[]
            for _ in range(12):
                x=int(rng.integers(max(1,w-p+1)));y=int(rng.integers(max(1,h-p+1)))
                count=int(mask[:,y:y+p,x:x+p].sum());trials.append((count,x,y))
                if count==0:
                    break
            _,x,y=min(trials)
        rgb=image[y:y+p,x:x+p].copy();target=mask[:,y:y+p,x:x+p].copy()
        dh,dw=p-rgb.shape[0],p-rgb.shape[1]
        rgb=np.pad(rgb,((0,dh),(0,dw),(0,0)),mode="edge")
        target=np.pad(target,((0,0),(0,dh),(0,dw)),mode="constant")
        if rng.random()<.5:
            rgb=rgb[:,::-1];target=target[:,:,::-1]
        if rng.random()<.5:
            rgb=rgb[::-1];target=target[:,::-1,:]
        return np.ascontiguousarray(rgb.transpose(2,0,1),dtype="float32")/255,np.ascontiguousarray(target,dtype="float32")

    def profile_metrics(self,y,p,indices):
        records=self.index["datasets"]["micro"];rows=[]
        for k,i in enumerate(indices):
            a,b=y[k],p[k];corr=base.shape_correlation(a,b);valid=corr[np.isfinite(corr)]
            ac,bc=a-a.mean(-1,keepdims=True),b-b.mean(-1,keepdims=True)
            rq=max(float(np.sqrt((ac*ac).mean())),1e-9)
            rows.append(dict(id=records[i]["id"],group=records[i]["group"],mae_um=float(abs(a-b).mean()),
                mse_um2=float(((a-b)**2).mean()),zero_mae_um=float(abs(a).mean()),corr=float(valid.mean()) if len(valid) else float("nan"),
                rq_ratio=float(np.sqrt((bc*bc).mean())/rq)))
        g=[r["group"] for r in rows];metric=lambda k:base.group_mean([r[k] for r in rows],g)
        mae,z=metric("mae_um"),metric("zero_mae_um")
        summary=dict(val_mae_um=mae,val_rmse_um=np.sqrt(metric("mse_um2")),skill0_pct=100*(1-mae/z) if z else float("nan"),
                     corr=metric("corr"),rq_ratio=metric("rq_ratio"),val_groups=len(set(g)))
        return summary,rows

    def val_profiles(self,model,device,scale):
        torch=self.torch;ix=self.split("micro")["val"]
        images=self.cached("micro",ix,"image");truth=self.cached("micro",ix,"y").astype("float32")
        model.eval();pred=[]
        with torch.no_grad():
            for image in images:
                x=torch.tensor(image.transpose(2,0,1).copy(),dtype=torch.float32,device=device)[None]/255
                pred.append(model(x)[0][0].cpu().numpy()*scale)
        p=np.stack(pred);metrics,rows=self.profile_metrics(truth,p,ix)
        return metrics,rows,(truth,p,ix)

    def tiled_predict(self,model,image,device):
        torch=self.torch;h,w=image.shape[:2];p=self.args.patch_size
        total=np.zeros((2,h,w),dtype="float32");count=np.zeros((h,w),dtype="uint32")
        model.eval()
        with torch.no_grad():
            for y in positions(h,p,self.args.stride):
                for x in positions(w,p,self.args.stride):
                    crop=image[y:y+p,x:x+p];hh,ww=crop.shape[:2]
                    crop=np.pad(crop,((0,p-hh),(0,p-ww),(0,0)),mode="edge")
                    tx=torch.tensor(crop.transpose(2,0,1).copy(),dtype=torch.float32,device=device)[None]/255
                    prob=model(tx).sigmoid()[0,:,:hh,:ww].cpu().numpy()
                    total[:,y:y+hh,x:x+ww]+=prob;count[y:y+hh,x:x+ww]+=1
        if (count==0).any():
            raise RuntimeError("Sliding-window inference left uncovered pixels")
        return total/count[None]

    def val_vision(self,model,device):
        rows=[];outputs={}
        for k,i in enumerate(self.split("vision")["val"]):
            image,mask=self.native[i];p=self.tiled_predict(model,image,device);outputs[i]=p
            row=dict(id=self.index["datasets"]["vision"][i]["id"],group=self.index["datasets"]["vision"][i]["group"])
            values=[]
            for c,label in enumerate(("burr","scratch")):
                a,b=mask[c]>.5,p[c]>.5;inter=int((a&b).sum());denom=int(a.sum()+b.sum())
                dice=2*inter/denom if denom else float("nan")
                row["dice_"+label]=dice
                row["dice_positive_"+label]=dice if a.any() else float("nan")
                row["empty_fp_"+label]=float(b.any()) if not a.any() else float("nan")
                row["predicted_area_"+label]=float(b.mean())
                if np.isfinite(dice):
                    values.append(dice)
            row["mean_dice"]=float(np.mean(values)) if values else float("nan")
            rows.append(row)
            if (k+1)%5==0:
                self.log(f"  Native validation: {k+1}/{len(self.split('vision')['val'])} full images tiled")
        g=[r["group"] for r in rows];metric=lambda key:base.group_mean([r[key] for r in rows],g)
        metrics=dict(val_dice=metric("mean_dice"),dice_positive_burr=metric("dice_positive_burr"),
            dice_positive_scratch=metric("dice_positive_scratch"),empty_fp_burr=metric("empty_fp_burr"),empty_fp_scratch=metric("empty_fp_scratch"))
        return metrics,rows,outputs

    def move_optimizer(self,optimizer,device):
        for state in optimizer.state.values():
            for k,v in state.items():
                if self.torch.is_tensor(v):
                    state[k]=v.to(device)

    def checkpoint(self,path,model,optimizer,best,step,best_score,elapsed,scale):
        temp=path.with_suffix(".part")
        self.torch.save(dict(model=model.state_dict(),optimizer=optimizer.state_dict(),best=best,step=step,
                             best_score=best_score,seconds=elapsed,scale=scale),temp)
        temp.replace(path)

    def train(self,name,kind,relative=False):
        torch=self.torch_setup();folder=self.out/name;folder.mkdir(exist_ok=True)
        done=base.read(folder/"result.json")
        if done.get("finished"):
            self.results.append(done);self.log(f"[REUSE] {name}");return
        torch.manual_seed(self.args.seed)
        if kind=="micro":
            train=self.split("micro")["train"];y=self.cached("micro",train,"y").astype("float32")
            scale=max(float(np.median(np.sqrt((y*y).mean((1,2))))),1e-3)
            yy=y/scale;xx=self.cached("micro",train,"image")
            groups=[self.index["datasets"]["micro"][i]["group"] for i in train]
            counts=Counter(groups);weights=np.array([1/counts[g] for g in groups],dtype="float32")
            model=self.models.ProfileModel("no_uncertainty",y.shape[-1],y.shape[1],self.out,rank=self.args.rank)
            limit=self.args.micro_steps
        else:
            self.prepare_native();scale=1.;model=self.models.UNet(2);limit=self.args.vision_steps
        device="cpu" if self.force_cpu else self.device();model.to(device)
        optimizer=torch.optim.AdamW(model.parameters(),lr=self.args.lr,weight_decay=1e-4)
        best=None;best_score=float("inf") if kind=="micro" else -float("inf")
        step0=0;previous=0.
        last=folder/"last.pt"
        if last.exists():
            saved=torch.load(last,map_location="cpu",weights_only=False)
            model.load_state_dict(saved["model"]);optimizer.load_state_dict(saved["optimizer"]);self.move_optimizer(optimizer,device)
            best,best_score,step0,previous=saved["best"],saved["best_score"],saved["step"],saved["seconds"]
            self.log(f"[RESUME] {name} step={step0}")
        self.log(f"[TRAIN] {name}: device={device}, updates={limit}, accumulate={self.args.accumulate}, no NLL/smoothing")
        started=time.monotonic();last_probe=started;history=[];best_metrics={}
        evaluate=lambda: self.val_profiles(model,device,scale) if kind=="micro" else self.val_vision(model,device)
        def validation(step):
            nonlocal best,best_score,best_metrics
            metrics,rows,payload=evaluate()
            value=metrics["val_mae_um"] if kind=="micro" else metrics["val_dice"]
            if not np.isfinite(value):
                raise ValueError("Validation selection metric is undefined; inspect foreground/targets")
            better=(value<best_score) if kind=="micro" else (value>best_score)
            self.log(f"[VAL] {name} step={step}: "+", ".join(f"{k}={v:.4f}" for k,v in metrics.items()))
            base.write_csv(folder/f"validation_step_{step}.csv",rows)
            history.append(dict(step=step,seconds=previous+time.monotonic()-started,**metrics))
            if better:
                best_score=value;best_metrics=dict(metrics,selected_step=step)
                best={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
                torch.save(dict(model=best,scale=scale,diagnostic_validation_pilot=True),folder/"best.pt")
                base.write_json(folder/"best_validation.json",best_metrics)
                base.write_csv(folder/"best_val_metrics.csv",rows)
                if kind=="micro":
                    a,b,ix=payload;atomic_npz(folder/"best_val.npz",y=a,pred=b,indices=np.array(ix))
                else:
                    for i,p in payload.items():
                        atomic_npz(folder/f"best_val_{self.index['datasets']['vision'][i]['id']}.npz",pred=p,y=self.native[i][1],index=i)
        if best is None:
            validation(step0)
        self.checkpoint(last,model,optimizer,best,step0,best_score,previous+time.monotonic()-started,scale)
        step=step0
        for step in range(step0+1,limit+1):
            if previous+time.monotonic()-started>=self.args.max_seconds:
                self.log(f"[TIME LIMIT] {name}");step-=1;break
            if device=="cpu" and not self.force_cpu and self.args.device=="auto" and time.monotonic()-last_probe>=5:
                last_probe=time.monotonic();admission=self.device()
                if admission=="cuda":
                    model.to(admission);self.move_optimizer(optimizer,admission);device=admission
                    self.log(f"[HANDOFF] {name}: CPU -> CUDA")
            rng=np.random.default_rng(self.args.seed+step*1009)
            model.train();optimizer.zero_grad(set_to_none=True);loss_value=0.
            for _ in range(self.args.accumulate):
                if kind=="micro":
                    k=int(rng.choice(len(train),p=weights/weights.sum()))
                    bx=xx[k].transpose(2,0,1).copy().astype("float32")/255;by=yy[k].copy()
                else:
                    bx,by=self.train_patch(rng)
                bx=torch.tensor(bx,device=device)[None];by=torch.tensor(by,device=device)[None]
                if kind=="micro":
                    mu=model(bx)[0];loss=(mu-by).square().mean()
                    if relative:
                        loss=loss/by.square().mean().clamp_min(.05**2)
                else:
                    logits=model(bx);loss=self.balanced_loss(logits,by)
                if not torch.isfinite(loss):
                    raise RuntimeError("Non-finite pilot loss")
                loss_value+=float(loss.detach().cpu())/self.args.accumulate
                (loss/self.args.accumulate).backward()
                del bx,by,loss
            torch.nn.utils.clip_grad_norm_(model.parameters(),5.);optimizer.step()
            if step==1 or step%25==0:
                self.log(f"  {name} update={step}/{limit} loss={loss_value:.5f} device={device}")
            if step%self.args.eval_every==0 or step==limit:
                validation(step)
            if step%25==0 or step==limit:
                self.checkpoint(last,model,optimizer,best,step,best_score,previous+time.monotonic()-started,scale)
        self.checkpoint(last,model,optimizer,best,step,best_score,previous+time.monotonic()-started,scale)
        model.load_state_dict(best)
        metrics,rows,payload=evaluate()
        base.write_csv(folder/"learning_curve.csv",history)
        result=dict(name=name,finished=True,partition="validation",updates=step,seconds=previous+time.monotonic()-started,
                    final_device=device,scale_um=scale,status="STEP_BUDGET" if step>=limit else "TIME_BUDGET",**metrics)
        result.update(base.read(folder/"best_validation.json"))
        base.write_json(folder/"result.json",result);self.results.append(result)
        base.write_csv(self.out/"summary.csv",self.results)
        self.log(f"[DONE] {name}: "+str(metrics))
        if not self.args.no_figures:
            self.figures(folder,name,kind,payload)
        del model,optimizer,best

    def baselines(self):
        if not self.index["datasets"].get("micro") or "micro" not in self.splits:
            return
        ss=self.split("micro");a=self.cached("micro",ss["train"],"y").astype("float32");b=self.cached("micro",ss["val"],"y").astype("float32")
        groups=[self.index["datasets"]["micro"][i]["group"] for i in ss["train"]];counts=Counter(groups)
        average=np.average(a,axis=0,weights=[1/counts[g] for g in groups])
        for name,p in (("micro_zero",np.zeros_like(b)),("micro_train_mean",np.broadcast_to(average,b.shape))):
            metrics,rows=self.profile_metrics(b,p,ss["val"])
            self.results.append(dict(name=name,partition="validation",**metrics));base.write_csv(self.out/(name+".csv"),rows)
            self.log(f"[BASELINE] {name}: MAE={metrics['val_mae_um']:.4f}")

    def figures(self,folder,name,kind,payload):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.rcParams.update({"font.family":"DejaVu Sans","font.size":14,"axes.labelsize":17,"axes.labelweight":"bold",
            "axes.titlesize":18,"axes.titleweight":"bold","figure.facecolor":base.BG,"axes.facecolor":base.PANEL,
            "axes.edgecolor":"black","xtick.color":"black","ytick.color":"black"})
        ix=self.split("micro" if kind=="micro" else "vision")["val"]
        chosen=sorted(ix,key=lambda i:hashlib.sha256(f"{self.args.seed}:{i}".encode()).hexdigest())[:3]
        for i in chosen:
            if kind=="micro":
                a,b,ids=payload;k=list(ids).index(i);path=a.shape[1]//2
                fig,ax=plt.subplots(figsize=(11,4.5));ax.plot(a[k,path],color="black",linewidth=2,label="Measured validation profile")
                ax.plot(b[k,path],color=plt.colormaps["viridis"](.2),linewidth=2,label="Predicted")
                ax.axhline(0,color=plt.colormaps["viridis"](.7),linestyle="--",label="Zero baseline")
                ax.set_xlabel("Prescribed sample index");ax.set_ylabel("Height ($\\mu$m)");ax.legend();ax.grid(color=base.GRID,alpha=.7)
            else:
                image,mask=self.native[i];pred=payload[i]>.5;fig,axes=plt.subplots(1,3,figsize=(15,5))
                colors=np.array([[.27,.12,.55],[.3,.75,.45]])
                for ax,m,title in zip(axes,(None,mask>.5,pred),("Validation RGB","Measured defects","Full-image tiled prediction")):
                    rgb=image.astype(float)/255
                    if m is not None:
                        for c in range(2):rgb[m[c]]=.35*rgb[m[c]]+.65*colors[c]
                    ax.imshow(rgb);ax.set_title(title);ax.axis("off")
            fig.suptitle("VALIDATION — "+name,weight="bold",fontsize=19);fig.tight_layout()
            for ext in ("png","pdf"):
                fig.savefig(folder/f"validation_{i}.{ext}",dpi=160,bbox_inches="tight",facecolor=base.BG)
            plt.close(fig)

    def run(self):
        self.stop_old();self.lock_stopped_queue();self.torch_setup();self.baselines()
        jobs=[]
        if self.index["datasets"].get("micro") and "micro" in self.splits:
            jobs.extend([("micro_mse64","micro",False),("micro_relative_mse64","micro",True)])
        if self.index["datasets"].get("vision") and "vision" in self.splits:
            jobs.append(("groove_native_balanced","vision",False))
        self.log(f"[PLAN] {len(jobs)} pilot fits; validation only; GPU allocator capped at {self.args.gpu_cap_gb:g} GiB")
        for name,kind,relative in jobs:
            retry=False
            try:
                self.train(name,kind,relative)
            except Exception as error:
                if isinstance(error,self.torch.cuda.OutOfMemoryError):
                    self.log(f"[OOM] {name}: retrying on CPU from last pilot checkpoint");retry=True
                else:
                    self.error(name,error)
            gc.collect()
            if self.torch.cuda.is_available():self.torch.cuda.empty_cache()
            if retry:
                self.force_cpu=True
                try:self.train(name,kind,relative)
                except Exception as error:self.error(name,error)
                self.force_cpu=False
        base.write_csv(self.out/"summary.csv",self.results)
        self.log("\nPILOT SUMMARY — validation, not test")
        for row in self.results:
            self.log(row["name"]+": "+", ".join(f"{k}={row[k]:.4f}" for k in
                ("val_mae_um","skill0_pct","corr","rq_ratio","val_dice","dice_positive_burr","dice_positive_scratch","empty_fp_burr","empty_fp_scratch") if k in row))
        self.log(f"Errors: {len(self.errors)}\nOUTPUT: {self.out}")
        base.write_json(self.out/"completion.json",dict(results=self.results,errors=self.errors))
        self.queue_lock.close();self.logfile.close()
        return 2 if self.errors else 0


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path("/home/tahiti/ReliefForge"));p.add_argument("--work",type=Path)
    p.add_argument("--code-dir",type=Path);p.add_argument("--resume",type=Path)
    p.add_argument("--stop-old",action="store_true");p.add_argument("--device",choices=("auto","cpu","cuda"),default="auto")
    p.add_argument("--gpu-start-gb",type=float,default=3.);p.add_argument("--gpu-reserve-gb",type=float,default=1.5);p.add_argument("--gpu-cap-gb",type=float,default=1.)
    p.add_argument("--fold",type=int,default=0);p.add_argument("--seed",type=int,default=42);p.add_argument("--rank",type=int,default=64)
    p.add_argument("--micro-steps",type=int,default=600);p.add_argument("--vision-steps",type=int,default=400)
    p.add_argument("--accumulate",type=int,default=4);p.add_argument("--eval-every",type=int,default=100)
    p.add_argument("--patch-size",type=int,default=128);p.add_argument("--stride",type=int,default=96)
    p.add_argument("--lr",type=float,default=.001);p.add_argument("--max-seconds",type=float,default=900.)
    p.add_argument("--no-figures",action="store_true")
    a=p.parse_args();a.audit_only=False
    if a.fold<0 or min(a.micro_steps,a.vision_steps,a.accumulate,a.eval_every,a.patch_size,a.stride)<1 or a.rank<4:
        p.error("Invalid fold/step/patch/rank settings")
    if a.stride>a.patch_size or a.patch_size<16 or min(a.lr,a.max_seconds,a.gpu_start_gb,a.gpu_reserve_gb,a.gpu_cap_gb)<=0:
        p.error("Stride must not exceed patch size; budgets and lr must be positive")
    try:return Pilot(a).run()
    except KeyboardInterrupt:
        print("Interrupted; last pilot checkpoints preserved. Resume using --resume OUTPUT_DIR with the same scientific settings.",flush=True)
        return 130


if __name__=="__main__":
    raise SystemExit(main())
