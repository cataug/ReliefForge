import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .core import Basis, atomic_json


class Block(nn.Sequential):
    def __init__(self, a, b):
        super().__init__(nn.Conv2d(a,b,3,padding=1), nn.GroupNorm(4,b), nn.SiLU(),
                         nn.Conv2d(b,b,3,padding=1), nn.GroupNorm(4,b), nn.SiLU())


class UNet(nn.Module):
    def __init__(self, channels=2, width=16):
        super().__init__()
        self.down = nn.ModuleList([Block(3,width), Block(width,width*2),
                                  Block(width*2,width*4), Block(width*4,width*8)])
        self.up = nn.ModuleList([Block(width*12,width*4), Block(width*6,width*2),
                                Block(width*3,width)])
        self.out = nn.Conv2d(width, channels, 1)

    def forward(self, x):
        skips=[]
        for k, layer in enumerate(self.down):
            x=layer(x)
            if k < 3:
                skips.append(x)
                x=F.avg_pool2d(x,2)
        for layer, skip in zip(self.up, reversed(skips)):
            x=F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            x=layer(torch.cat([x,skip],1))
        return self.out(x)


def hub_revision(repo, work):
    from huggingface_hub import HfApi
    import fcntl
    path=Path(work)/"model_revisions.json"
    with open(Path(work)/"model_revisions.lock","a+") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        data=json.loads(path.read_text()) if path.exists() else {}
        if repo not in data:
            data[repo]=HfApi().model_info(repo).sha
            atomic_json(path,data)
        return data[repo]


class FoundationDepth(nn.Module):
    def __init__(self, family, work, tune="head"):
        super().__init__()
        self.family=family
        if family=="da2":
            from transformers import AutoModelForDepthEstimation
            repo="depth-anything/Depth-Anything-V2-Small-hf"
            self.core=AutoModelForDepthEstimation.from_pretrained(repo, revision=hub_revision(repo,work))
        elif family=="da3":
            from huggingface_hub import hf_hub_download
            from safetensors.torch import load_file
            from depth_anything_3.cfg import create_object, load_config
            from depth_anything_3.registry import MODEL_REGISTRY
            self.core=create_object(load_config(MODEL_REGISTRY["da3-small"]))
            repo="depth-anything/DA3-SMALL"
            path=hf_hub_download(repo,"model.safetensors",revision=hub_revision(repo,work))
            state=load_file(path)
            # The official Hub checkpoint belongs to the outer API wrapper.
            if all(k.startswith("model.") for k in state):
                state={k[6:]:v for k,v in state.items()}
            incompatible=self.core.load_state_dict(state,strict=False)
            # Safetensors stores shared auxiliary LayerNorm parameters once.
            # Accept missing alias names only after checking object identity
            # against the canonical parameter that was actually loaded.
            allowed={f"head.scratch.output_conv2_aux.{i}.2.{p}" for i in (1,2,3) for p in ("weight","bias")}
            if incompatible.unexpected_keys or set(incompatible.missing_keys)-allowed:
                raise RuntimeError(f"Unexpected DA3 checkpoint mismatch: {incompatible}")
            params=dict(self.core.named_parameters(remove_duplicate=False))
            for key in incompatible.missing_keys:
                canonical="head.scratch.output_conv2_aux.0.2."+key.rsplit(".",1)[1]
                if canonical not in state or params[key] is not params[canonical]:
                    raise RuntimeError(f"DA3 missing parameter is not a loaded alias: {key}")
        else:
            raise ValueError(family)
        for name,p in self.core.named_parameters():
            p.requires_grad=tune=="all" or (tune=="head" and any(t in name for t in ("head","neck")))
        # A signed learned affine output adapts relative camera depth to surface height.
        self.affine=nn.Conv2d(1,1,1)
        nn.init.constant_(self.affine.weight,.01)
        nn.init.zeros_(self.affine.bias)
        self.register_buffer("mean",torch.tensor([.485,.456,.406])[None,:,None,None])
        self.register_buffer("std",torch.tensor([.229,.224,.225])[None,:,None,None])

    def forward(self,x):
        z=(x-self.mean)/self.std
        if self.family=="da2":
            d=self.core(pixel_values=z).predicted_depth[:,None]
        else:
            # Call the underlying differentiable model, NOT the inference-mode API.
            output=self.core(z[:,None],export_feat_layers=[],infer_gs=False)
            d=output["depth"]
            if d.ndim==3:
                d=d[:,None]
            if d.ndim==5:
                d=d[:,0]
        d=F.interpolate(d,size=x.shape[-2:],mode="bilinear",align_corners=False)
        return torch.cat([self.affine(d), torch.zeros_like(d)],1)


class ProfileModel(nn.Module):
    def __init__(self, name, length, paths, work, rank=9, tune="head"):
        super().__init__()
        self.paths,self.length=paths,length
        self.nll=name.startswith("ours") or name=="no_smooth"
        self.project=self.nll or name=="no_uncertainty"
        self.core=FoundationDepth(name,work,tune) if name in ("da2","da3") else UNet(2)
        b=Basis("bspline",rank,length).B.astype("float32")
        self.register_buffer("basis",torch.tensor(b))
        self.register_buffer("projector",torch.tensor(np.linalg.pinv(b).astype("float32")))

    def forward(self,x):
        dense=self.core(x)
        if self.paths==1:
            locations=torch.tensor([.5],device=x.device)
        else:
            locations=torch.linspace(.15,.85,self.paths,device=x.device)
        yy=(locations*(dense.shape[-2]-1)).round().long()
        mu=dense[:,0,yy,:]
        lv=dense[:,1,yy,:]
        mu=F.interpolate(mu,size=self.length,mode="linear",align_corners=True)
        lv=F.interpolate(lv,size=self.length,mode="linear",align_corners=True)
        if self.project:
            coeff=mu@self.projector.T
            mu=coeff@self.basis.T
        variance=F.softplus(lv)+1e-4 if self.nll else torch.full_like(mu,.05**2)
        return mu,variance


class SegmentationModel(nn.Module):
    def __init__(self,name,work):
        super().__init__()
        self.name=name
        if name=="unet":
            self.core=UNet(2)
        else:
            from transformers import SegformerForSemanticSegmentation
            repo="nvidia/segformer-b0-finetuned-ade-512-512"
            self.core=SegformerForSemanticSegmentation.from_pretrained(repo,
                revision=hub_revision(repo,work),num_labels=2,ignore_mismatched_sizes=True)

    def forward(self,x):
        if self.name=="unet":
            return self.core(x)
        mean=x.new_tensor([.485,.456,.406])[None,:,None,None]
        std=x.new_tensor([.229,.224,.225])[None,:,None,None]
        logits=self.core(pixel_values=(x-mean)/std).logits
        return F.interpolate(logits,size=x.shape[-2:],mode="bilinear",align_corners=False)


class ProcessMLP(nn.Module):
    def __init__(self,features,rank):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(features,32),nn.SiLU(),nn.Linear(32,32),
                               nn.SiLU(),nn.Linear(32,rank))

    def forward(self,x):
        return self.net(x)
