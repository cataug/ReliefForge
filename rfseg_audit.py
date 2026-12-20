#!/usr/bin/env python3
"""RF Seg audit. Python >=3.9, numpy, pandas, matplotlib. No training.
Optional --profiles long CSV: id,x_um,z_um,reference_z_um,reader,left_ref_um,right_ref_um.
Use the exact measured section and local coordinate frame of sections_1d.csv.
"""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'): os.environ[k]='1'
import argparse,io,re,json,itertools
from datetime import datetime
from pathlib import Path
import pandas as pd
import numpy as np
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--root',type=Path,default=Path('/home/tahiti/ReliefForge'))
p.add_argument('--dump',type=Path)
p.add_argument('--out',type=Path)
p.add_argument('--profiles',type=Path)
a=p.parse_args()
out=a.out or a.root/'STATS'/('SEG_AUDIT_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
out.mkdir(parents=True,exist_ok=False)
work=a.root/'ReliefForge_Seg/work'
log=[]
def say(x):
    log.append(str(x)); print(x,flush=True)
def save(t,name): t.to_csv(out/(name+'.csv'),index=False)
if a.dump:
    chunks=re.split(r'(?m)^========== .*?ReliefForge_Seg/work/(.*?) ==========\s*$',a.dump.read_text(encoding='utf-8-sig'))
    files=dict(zip(chunks[1::2],chunks[2::2]))
def load(k):
    s=files[k] if a.dump else (work/k).read_text(encoding='utf-8-sig')
    return json.loads(s) if k.endswith('.json') else pd.read_csv(io.StringIO(s))
base=load('ti34/sections_1d.csv')
frames=[base]; times=[]; folds=[]
for m in ('unet','geo'):
    for f in range(5):
        d=f'ti_oof/{m}/fold{f}/'
        z=load(d+'sections.csv')
        train=load(d+'training.csv'); inf=load(d+'inference.csv')
        if set(train.group)&set(inf.group) or set(z.group)!=set(inf.group) or set(z.method)!={m}: raise ValueError(d+' split')
        frames.append(z.assign(fold=f)); times.append(inf.assign(fold=f))
        folds.append(load(d+'section_summary.csv').assign(fold=f))
t=pd.concat(frames,ignore_index=True)
key=['id','reader','method']
if t.duplicated(key).any() or t.groupby('method').size().tolist()!=[68]*9 or t.groupby(['id','reader']).size().ne(9).any(): raise ValueError('Missing or duplicated section scores')
if t.groupby(['id','reader']).status.nunique().max()!=1 or t.id.nunique()!=34 or t.group.nunique()!=17: raise ValueError('Check labels and specimen IDs')
if t.groupby(['method','group']).fold.nunique().max()>1: raise ValueError('Repeated held-out specimen')
save(t,'sections'); save(pd.concat(folds),'folds')
tim=pd.concat(times)
save(tim.groupby('method').seconds.agg(['count','mean','median','max']).reset_index(),'inference_seconds')
g=t[t.status=='groove'].copy()
neg=t[t.status=='absent']
metrics=['interval_iou','edge_mae_um','width_ae_um']
if g.interval_iou.isna().any() or g.loc[g.present==1,metrics].isna().any().any(): raise ValueError('Incomplete measurements')
def grouped(q):
    return q.groupby(['method','reader','group'])[metrics].mean().groupby(level=[0,1]).mean()
ref=pd.concat([load(d+'/summary_1d.csv') for d in ['ti34','ti_oof']]).set_index(['method','reader'])
s=grouped(g)
if not np.allclose(s,ref.loc[s.index,metrics],atol=1e-8,rtol=0): raise ValueError('Mismatch with server summary')
save(ref.reset_index(),'reader_summary')
s=s.groupby(level=0).mean()
s['recall']=g.groupby('method').present.mean()
s['FPR']=neg.groupby('method').present.mean()
s=s.sort_values('interval_iou',ascending=False)
save(s.reset_index(),'summary')
say('34 maps / 17 specimens / 9 methods / all 54 reader metrics verified')
say(s.round(4).to_string())
save(g[(g.method=='mask')&(g.present==0)],'missed')
labels=t[t.method=='mask'].pivot(index='id',columns='reader',values='status')
ct=pd.crosstab(labels.A,labels.B)
ct.to_csv(out/'labels.csv')
pe=sum(labels.A.value_counts(normalize=True).mul(labels.B.value_counts(normalize=True),fill_value=0))
po=(labels.A==labels.B).mean()
say(f'Status agreement {po:.4f}, Cohen kappa {(po-pe)/(1-pe):.4f}')
rng=np.random.default_rng(42)
def stats(x):
    x=np.asarray(x,float); n=len(x)
    if n<2: return np.nan,np.nan,np.nan
    ci=np.quantile(rng.choice(x,(50000,n)).mean(1),[.025,.975])
    signs=1-2*((np.arange(2**n)[:,None]>>np.arange(n))&1)
    return ci[0],ci[1], np.mean(abs(signs@x)>=abs(x.sum())-1e-10)
def holm(p):
    v=np.asarray(p); order=np.argsort(v)
    r=np.empty_like(v)
    r[order]=np.minimum(1,np.maximum.accumulate(v[order]*np.arange(len(v),0,-1)))
    return r
rows=[]
for other in sorted(set(g.method)-{'mask'}):
    for metric in metrics:
        w=g.pivot(index=['group','id','reader'],columns='method',values=metric)[['mask',other]].dropna()
        # Pair both readers before inference, equal weight for each specimen
        w=w.groupby(level=[0,1]).filter(lambda q:len(q)==2)
        b=w.groupby(level=0).mean()
        delta=b['mask']-b[other]
        lo,hi,pv=stats(delta)
        rows.append(dict(control=other,metric=metric,sections=len(w)//2,specimens=len(b),RF=b['mask'].mean(),baseline=b[other].mean(),diff=delta.mean(),lo=lo,hi=hi,p=pv))
pairs=pd.DataFrame(rows)
pairs['holm24']=holm(pairs.p.fillna(1))
save(pairs,'paired')
say(pairs[pairs.control=='otsu'].round(5).to_string(index=False))
say('Holm < .05: '+str(pairs.loc[pairs.holm24<.05,['control','metric']].values.tolist()))
# Exploratory threshold sweep including all misses as failures
curves=[]
for m,v in g.groupby('method'):
    for tol in (1,2,3,5,10,20):
        passed=v.present.eq(1)&v.edge_mae_um.le(tol)
        curves.append(dict(method=m,tolerance_um=tol,success=passed.groupby(v.group).mean().mean()))
curves=pd.DataFrame(curves); save(curves,'detection_with_edge_tolerance')
if a.profiles:
    raw=pd.read_csv(a.profiles); effects=[]
    for (uid,reader),v in raw.groupby(['id','reader']):
        v=v.sort_values('x_um')
        x=v.x_um.to_numpy(); y=(v.reference_z_um-v.z_um).to_numpy()
        l,r=v.left_ref_um.iloc[0],v.right_ref_um.iloc[0]
        if not (l<r and np.all(np.diff(x)>0) and v.left_ref_um.eq(l).all() and v.right_ref_um.eq(r).all()): raise ValueError(uid)
        ok=np.isfinite(y)
        truth=(x>=l)&(x<=r)&ok
        def fit(L,R):
            use=(x>=L)&(x<=R)&ok
            if use.sum()<5:return None
            poly=np.polynomial.Polynomial.fit(x[use],y[use],4)
            return np.where((x>=L)&(x<=R),np.maximum(poly(x),0),0)
        refcurve=fit(l,r)
        for q in g[(g.id==uid)&(g.reader==reader)].itertuples():
            row=dict(id=uid,reader=reader,group=q.group,method=q.method,present=q.present)
            pred=fit(q.left_um,q.right_um) if q.present else None
            if pred is not None and refcurve is not None:
                err=lambda c:np.abs(c[truth]-np.maximum(y[truth],0)).mean()
                row.update(delta_mae=err(pred)-err(refcurve),depth_change=pred.max()-refcurve.max(),area_change=getattr(np,'trapezoid',None)(pred-refcurve,x) if hasattr(np,'trapezoid') else np.trapz(pred-refcurve,x))
            effects.append(row)
    if not effects:raise ValueError('No matching IDs for profiles')
    save(pd.DataFrame(effects),'quartic_fixed_reference')
else:say('Quartic sensitivity skipped: need aligned raw profiles and reference edges via --profiles.')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'figure.facecolor':'#FAF8F2','axes.facecolor':'#FFFDF8','font.size':13,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
def plotfile(fig,name):
    fig.tight_layout()
    for ext in ['png','pdf']: fig.savefig(out/(name+'.'+ext),dpi=240,bbox_inches='tight')
    plt.close(fig)
fig,axes=plt.subplots(1,3,figsize=(17,6))
for ax,k,title in zip(axes,metrics,['Interval IoU','Edge MAE (µm)','Width error (µm)']):
    q=pairs[pairs.metric==k].sort_values('control')
    ax.axvline(0,color='black',ls='--',lw=1)
    for i,r in enumerate(q.itertuples()):
        ax.plot([r.lo,r.hi],[i,i],color='#238387',lw=2)
        ax.scatter(r.diff,i,color='#482878',s=48,zorder=3)
    ax.set_yticks(range(len(q))); ax.set_yticklabels(q.control if ax==axes[0] else ['']*len(q))
    ax.set_title(title); ax.set_xlabel('ReliefForge − control')
fig.suptitle('Paired specimen differences with 95% bootstrap intervals',fontsize=18)
plotfile(fig,'paired')
fig,ax=plt.subplots(figsize=(11,6))
for i,(m,v) in enumerate(curves.groupby('method')):
    ax.plot(v.tolerance_um,v.success*100,'o-',label=m,lw=3 if m in ['otsu','mask'] else 1.4,color=plt.cm.viridis(i/10))
ax.set(xlabel='Allowed mean edge error (µm)',ylabel='Detected within tolerance (%)',ylim=(0,102))
ax.legend(loc='center left',bbox_to_anchor=(1,0.5)); ax.grid(alpha=.2)
plotfile(fig,'tolerance')
say('Exploratory paired two-sided exact sign flips of specimen differences, Holm across 24 tests. Percentile cluster bootstrap 50000, seed 42. IoU includes misses. Edge/width require joint detection. No 2D reference masks.')
(out/'SUMMARY.txt').write_text('\n'.join(log)+'\n')
print(out)
