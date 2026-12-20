import inspect
import json
import time
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.svm import SVR
from sklearn.ensemble import RandomForestRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
from sklearn.multioutput import MultiOutputRegressor
import torch
from torch.nn import functional as F

from .core import Basis, log, seed_all, group_mean, save_npz, atomic_json
from .data import arrays
from .models import ProcessMLP


class Blocked(RuntimeError):
    pass


PHYSICAL={"physics_only","physics_residual_gpr","physics_residual_svr","pgnn","pgnn_coeff","proxy_physics","proxy_full"}


def physics_config(root,dataset,records):
    path=Path(root)/"physics.json"
    if not path.is_file():raise Blocked("No physics.json: physical units and beam calibration are unconfirmed")
    cfg=json.loads(path.read_text()).get(dataset)
    required=["radius_m","power_to_w","frequency_to_hz","speed_to_m_s"]
    if not cfg or not cfg.get("validated_regime") or any(not cfg.get(k) for k in required):
        raise Blocked("Physics calibration/regime not confirmed in physics.json")
    if not all(r.get("groove",False) for r in records):
        raise Blocked("Groove depth requires an independent unprocessed-surface datum; centred roughness is insufficient")
    return cfg


def physical_depth(x,names,cfg,delta_um,threshold):
    def col(key,default):
        field=cfg.get(key,default)
        if field not in names:raise Blocked(f"Missing physical feature {field}")
        return np.asarray(x[:,names.index(field)],float)
    p=col("power_feature","Power")*cfg["power_to_w"]
    f=col("frequency_feature","Frequency")*cfg["frequency_to_hz"]
    v=col("speed_feature","Scanning Speed")*cfg["speed_to_m_s"]
    passes=col("passes_feature","Repetitions")
    w=float(cfg["radius_m"])
    if np.any(p<=0) or np.any(f<=0) or np.any(v<=0):raise Blocked("Physical inputs must be positive")
    fluence=2*p/(np.pi*w*w*f)
    d=[]
    for a,b,c,n in zip(fluence,f,v,passes):
        half=int(np.ceil(5*w*b/c))
        if half>10000:raise Blocked("Unreasonable pulse overlap; verify SI conversion factors")
        distance=np.arange(-half,half+1)*c/b
        pulse_log=np.log(a/threshold)-2*(distance/w)**2
        d.append(delta_um*n*np.maximum(pulse_log,0).sum())
    return np.array(d)


def fit_prior(raw_x,y,records,train,cfg):
    names=records[0]["feature_names"]
    depth=np.maximum(-y.min(-1),0).mean(-1)
    def residual(u):
        return (physical_depth(raw_x[train],names,cfg,np.exp(u[0]),np.exp(u[1]))-depth[train])/max(depth[train].std(),1.)
    if cfg.get("delta_um") and cfg.get("threshold_j_m2"):
        pars=np.array([cfg["delta_um"],cfg["threshold_j_m2"]],float)
    else:
        initial=np.log([.01,1000.])
        fit=least_squares(residual,initial,bounds=(np.log([1e-8,1e-4]),np.log([1e4,1e10])),max_nfev=300)
        pars=np.exp(fit.x)
    pred_d=physical_depth(raw_x,names,cfg,*pars)
    unit=y[train]/np.maximum(depth[train,None,None],1e-3)
    template=np.mean(unit,axis=0)
    profile=pred_d[:,None,None]*template[None]
    return profile,dict(delta_um=float(pars[0]),threshold_j_m2=float(pars[1]))


def sklearn_model(name,value,features,seed):
    if name=="ridge":return Ridge(alpha=value)
    if name=="svr":return MultiOutputRegressor(SVR(C=value,kernel="rbf",epsilon=.02),n_jobs=1)
    if name=="gpr":
        kernel=ConstantKernel(1.,(.01,100.))*Matern(np.ones(features),(.1,100.),nu=2.5)+WhiteKernel(.01,(1e-6,1.))
        return GaussianProcessRegressor(kernel=kernel,alpha=1e-6,normalize_y=True,n_restarts_optimizer=0,random_state=seed)
    if name=="rf":return RandomForestRegressor(n_estimators=200,max_depth=value,min_samples_leaf=2,n_jobs=1,random_state=seed)
    if name=="xgb":
        from xgboost import XGBRegressor
        return MultiOutputRegressor(XGBRegressor(n_estimators=200,max_depth=value,learning_rate=.03,
            subsample=1.,colsample_bytree=1.,n_jobs=1,random_state=seed,objective="reg:squarederror"),n_jobs=1)
    raise ValueError(name)


def neural_fit(x,y,train,val,basis,config,seed,groups,loss_name="mse",prior_depth=None,cov=None,prior_coeff=None):
    seed_all(seed)
    torch.set_num_threads(config["cpu_threads"])
    model=ProcessMLP(x.shape[1],basis.rank)
    opt=torch.optim.AdamW(model.parameters(),lr=config["process_lr"],weight_decay=1e-4)
    tx=torch.tensor(x,dtype=torch.float32)
    ty=torch.tensor(y.reshape(len(y),-1),dtype=torch.float32)
    b=torch.tensor(basis.B,dtype=torch.float32)
    counts={g:sum(groups[i]==g for i in train) for g in set(groups[i] for i in train)}
    weight=torch.tensor([len(train)/(len(counts)*counts[groups[i]]) for i in train])
    precision=None
    if cov is not None:
        covariance=np.asarray(cov[train],np.float64)
        eye=np.eye(covariance.shape[-1])
        precision=torch.tensor(np.linalg.inv(covariance+1e-4*eye),dtype=torch.float32)
    best,best_state,bad=float("inf"),None,0
    for epoch in range(config["process_epochs"]):
        model.train()
        opt.zero_grad(set_to_none=True)
        coefficients=model(tx[train])
        pred=coefficients@b.T
        error=pred-ty[train]
        if precision is not None:
            terms=torch.einsum('bi,bij,bj->b',error,precision,error)/error.shape[-1]
        elif loss_name=="huber":terms=F.smooth_l1_loss(pred,ty[train],reduction="none").mean(-1)
        else:terms=error.square().mean(-1)
        loss=(terms*weight).mean()
        if loss_name in ("pgnn","proxy_physics","proxy_full"):
            if prior_depth is None:raise Blocked("Missing valid physical prior")
            depth=(-pred.min(-1).values).clamp_min(0)
            target=torch.tensor(prior_depth[train],dtype=torch.float32)
            loss=loss+config["physics_weight"]*F.smooth_l1_loss(depth,target)
        if loss_name=="pgnn_coeff":
            pc=torch.tensor(prior_coeff[train],dtype=torch.float32)
            loss=loss+config["physics_weight"]*F.smooth_l1_loss(coefficients,pc)
        if loss_name=="generic_l2":
            loss=loss+config["physics_weight"]*coefficients.square().mean()
        if loss_name.startswith("proxy"):
            loss=loss+config["smooth"]*torch.diff(pred,n=2,dim=-1).square().mean()*(pred.shape[-1]-1)**4
        if not torch.isfinite(loss):raise RuntimeError("Non-finite process loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),5.)
        opt.step()
        model.eval()
        with torch.no_grad():
            # Validation is always against independent measured profiles, supplied separately if proxies are used.
            reference=config.get("validation_y")
            target=ty[val] if reference is None else torch.tensor(reference[val].reshape(len(val),-1),dtype=torch.float32)
            err=abs(model(tx[val])@b.T-target).mean(-1).numpy()
            score=group_mean(err,[groups[i] for i in val])
        if score<best:
            best,best_state,bad=score,{k:v.detach().clone() for k,v in model.state_dict().items()},0
        else:bad+=1
        if bad>=config["process_patience"]:break
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():pred=(model(tx)@b.T).numpy()
    return pred,best_state


def run_tabular(records,split,job,config,index,work,out):
    import joblib
    start=time.time()
    seed_all(job["seed"])
    y=arrays(records)
    raw_x=np.array([r["features"] for r in records],float)
    train,val=split["train"],split["val"]
    groups=[r["group"] for r in records]
    scaler=StandardScaler().fit(raw_x[train])
    x=scaler.transform(raw_x)
    scale=max(float(np.median(np.sqrt((y[train]**2).mean((-1,-2))))),1e-3)
    name=job["model"]
    if y.shape[1]!=1:raise ValueError("Process regression currently requires one prescribed profile per observation")
    kind="poly" if name=="polynomial4_mlp" else "cheb" if name=="chebyshev4_mlp" else "bspline"
    basis=Basis(kind,5 if kind in ("poly","cheb") else config["rank"],config["length"])
    basis.fit(y[train].reshape(len(train),-1)/scale)
    prior,prior_meta=None,None
    if name in PHYSICAL:
        cfg=physics_config(index["root"],job.get("dataset",job["block"]),records)
        prior,prior_meta=fit_prior(raw_x,y,records,train,cfg)
    proxy=None
    cov=None
    target=y.copy()
    if name.startswith("proxy"):
        path=work/"crossfit"/f"f{job['fold']}"/"targets.npz"
        if not path.exists():raise Blocked("Run crossfit first: paired observations are needed")
        proxy=np.load(path,allow_pickle=False)
        if str(proxy["index_fingerprint"])!=index["fingerprint"]:raise Blocked("Stale cross-fitted targets")
        if not np.isfinite(proxy["pred"][train]).all():raise Blocked("Incomplete cross-fitted training observations")
        target[train]=proxy["pred"][train]
        if name in ("proxy_uncertainty","proxy_full"):
            cov=proxy["covariance"]/scale**2
            if config.get("covariance")=="diagonal":
                cov=np.stack([np.diag(np.diag(c)) for c in cov])
    z=(target-prior)/scale if name.startswith("physics_residual") else target/scale
    coefficients=basis.encode(z.reshape(len(z),-1))
    fits=0
    best=float("inf")
    best_model=None
    model_var=None
    if name in ("mean","physics_only"):
        pred=np.broadcast_to(y[train].mean(0),y.shape).copy() if name=="mean" else prior.copy()
        fits=1
    elif name in ("mlp","polynomial4_mlp","chebyshev4_mlp","huber_mlp","pgnn","pgnn_coeff","generic_l2") or name.startswith("proxy"):
        local=dict(config,validation_y=y/scale)
        pdepth=np.maximum(-prior.min(-1),0).mean(-1)/scale if prior is not None else None
        prediction,state=neural_fit(x,z,train,val,basis,local,job["seed"],groups,
            loss_name="huber" if name=="huber_mlp" else name,prior_depth=pdepth,cov=cov,
            prior_coeff=basis.encode(prior.reshape(len(prior),-1)/scale) if name=="pgnn_coeff" else None)
        pred=prediction.reshape(y.shape)*scale
        torch.save(dict(state=state,basis=basis.B,scaler=scaler,scale=scale),out/"model.pt")
        fits=1
    else:
        base=name.removeprefix("physics_residual_")
        grid=dict(ridge=[.1,1.,10.],svr=[1.,10.,100.],gpr=[None],rf=[3,None],xgb=[2,3])[base]
        for value in grid:
            model=sklearn_model(base,value,x.shape[1],job["seed"])
            kwargs={}
            counts={g:sum(groups[i]==g for i in train) for g in set(groups[i] for i in train)}
            if "sample_weight" in inspect.signature(model.fit).parameters:
                kwargs["sample_weight"]=np.array([1/counts[groups[i]] for i in train])
            model.fit(x[train],coefficients[train],**kwargs)
            fits+=1
            estimate=basis.decode(np.atleast_2d(model.predict(x[val]))).reshape(len(val),1,-1)*scale
            if prior is not None:estimate+=prior[val]
            score=group_mean(abs(estimate-y[val]).mean((1,2)),[groups[i] for i in val])
            if score<best:best,best_model=score,model
        pred=basis.decode(np.atleast_2d(best_model.predict(x))).reshape(y.shape)*scale
        if prior is not None:pred+=prior
        if base=="gpr":
            _,sd=best_model.predict(x,return_std=True)
            if sd.ndim==1:sd=np.repeat(sd[:,None],basis.rank,axis=1)
            model_var=(sd**2)@(basis.B**2).T*scale**2
            model_var=model_var[:,None]
        joblib.dump(dict(model=best_model,scaler=scaler,basis=basis,scale=scale),out/"model.joblib")
    residual=(y[train]-pred[train])**2
    floor=np.maximum(np.mean(residual,axis=0,keepdims=True),(.01*scale)**2)
    variance=np.broadcast_to(floor,y.shape).copy()
    if model_var is not None:variance+=model_var
    if proxy is not None:
        # Proxy uncertainty is observation noise, not a claim of process-model epistemic variance.
        atomic_json(out/"proxy_provenance.json",dict(source=str(work/"crossfit"/f"f{job['fold']}"),covariance_weighted=cov is not None))
    for partition in ("cal","test"):
        ix=split[partition]
        save_npz(out/f"{partition}.npz",pred=pred[ix],variance=variance[ix],y=y[ix],indices=np.array(ix))
    if prior_meta:atomic_json(out/"physical_parameters.json",prior_meta)
    return dict(seconds=time.time()-start,model_fits=fits,scale_um=scale,training_groups=len(set(groups[i] for i in train)),
                uncertainty_type="GPR_plus_training_residual" if model_var is not None else "training_residual_floor")


def run_representation(records,split,job,config,out):
    y=arrays(records).reshape(len(records),-1,config["length"])
    train=y[split["train"]].reshape(-1,config["length"])
    kind,rank=job["model"].split(":")
    basis=Basis(kind,int(rank),config["length"]).fit(train)
    smooth=0.
    if kind=="bspline":
        val=y[split["val"]].reshape(-1,config["length"])
        scores=[]
        for value in (0.,1.,100.):
            scores.append(np.mean(abs(basis.decode(basis.encode(val,value))-val)))
        smooth=(0.,1.,100.)[int(np.argmin(scores))]
    for partition in ("cal","test"):
        ix=split[partition]
        observed=y[ix].reshape(-1,config["length"])
        prediction=basis.decode(basis.encode(observed,smooth)).reshape(y[ix].shape)
        # Reconstruction uses the observed test curve; it is NOT a prospective prediction score.
        save_npz(out/f"{partition}.npz",pred=prediction,y=y[ix],variance=np.full_like(y[ix],1e-6),indices=np.array(ix))
    return dict(model_fits=1,smoothing=smooth,task="measured_profile_reconstruction_not_prediction")
