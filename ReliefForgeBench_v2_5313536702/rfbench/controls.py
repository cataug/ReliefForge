"""Cheap image controls, evaluated on the same untouched groups as neural predictors."""
from pathlib import Path
from collections import Counter
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from .data import arrays
from .core import group_mean, save_npz, atomic_json
from .engine import evaluate_saved


def run_controls(records,split,config,out):
    ys=arrays(records)
    x=[]
    for record in records:
        image=np.load(record["cache"],allow_pickle=False)["image"].astype("float32")/255
        grey=image.mean(-1)
        gy,gx=np.gradient(grey)
        n_paths=ys.shape[1]
        rows=[.5] if n_paths==1 else np.linspace(.15,.85,n_paths)
        pixel=np.linspace(0,image.shape[1]-1,ys.shape[-1])
        features=[]
        for pos in rows:
            iy=int(round(pos*(image.shape[0]-1)))
            channels=[np.interp(pixel,np.arange(image.shape[1]),image[iy,:,c]) for c in range(3)]
            channels.extend([np.interp(pixel,np.arange(image.shape[1]),gx[iy]),
                             np.interp(pixel,np.arange(image.shape[1]),gy[iy]),
                             np.linspace(-1,1,ys.shape[-1]),np.full(ys.shape[-1],2*pos-1)])
            features.append(np.stack(channels,-1))
        x.append(features)
    x=np.asarray(x)
    train,val=split["train"],split["val"]
    scaler=StandardScaler().fit(x[train].reshape(-1,x.shape[-1]))
    xx=scaler.transform(x.reshape(-1,x.shape[-1])).reshape(x.shape)
    counts=Counter(records[i]["group"] for i in train)
    weights=np.array([1/counts[records[i]["group"]] for i in train])
    average=np.average(ys[train],axis=0,weights=weights)
    pred_mean=np.broadcast_to(average,ys.shape).copy()
    best=float("inf")
    for alpha in (.1,1.,10.):
        model=Ridge(alpha=alpha)
        model.fit(xx[train].reshape(-1,xx.shape[-1]),ys[train].reshape(-1),
                  sample_weight=np.repeat(weights,ys.shape[1]*ys.shape[2]))
        pp=model.predict(xx[val].reshape(-1,xx.shape[-1])).reshape(ys[val].shape)
        score=group_mean(abs(pp-ys[val]).mean((1,2)),[records[i]["group"] for i in val])
        if score<best:best,best_model=score,model
    pred_ridge=best_model.predict(xx.reshape(-1,xx.shape[-1])).reshape(ys.shape)
    for name,pred in (("mean_image",pred_mean),("ridge_image",pred_ridge)):
        folder=out/"controls"/name
        folder.mkdir(parents=True,exist_ok=True)
        var=np.maximum(((pred[train]-ys[train])**2).mean(0),1e-6)
        for partition in ("cal","test"):
            ids=split[partition]
            save_npz(folder/f"{partition}.npz",y=ys[ids],pred=pred[ids],
                     variance=np.broadcast_to(var,ys[ids].shape).copy(),indices=np.array(ids))
        evaluate_saved(records,folder)
        atomic_json(folder/"stats.json",dict(model_fits=1 if name=="mean_image" else 3))
    return 4
