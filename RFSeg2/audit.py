import csv,itertools
import numpy as np
from PIL import Image
def write(p,h,rows):
    with p.open('w',newline='') as f:
        w=csv.writer(f);w.writerow(h);w.writerows(rows)

def audit(src,out):
    with src.open(encoding='utf-8-sig') as f: rows=list(csv.DictReader(f))
    data={}
    for r in rows:
        if r['method'] in ['mask','otsu']:
            key=(r['id'],r['reader'])
            d=data.setdefault(key,{})
            if r['method'] in d:raise ValueError(key)
            d[r['method']]=r
    if len(data)!=68:raise ValueError('Expected 34 sections x 2 readers')
    selected=[]; files={}
    for key,d in sorted(data.items()):
        r,o=d['mask'],d['otsu']
        if r['status']!=o['status'] or r['group']!=o['group']:raise ValueError(key)
        h=r if int(r['present']) else o
        selected.append(list(h.values()))
        for name,v in [('RF1',r),('Otsu',o),('fallback',h)]:
            files.setdefault(name,[]).append(v)
    write(out/'fallback_sections.csv',list(rows[0]),selected)
    summaries=[];grouped={}
    for name,q in files.items():
        pos=[r for r in q if r['status']=='groove']
        neg=[r for r in q if r['status']=='absent']
        stats=[]
        for m in ['interval_iou','edge_mae_um','width_ae_um','within5']:
            groups={}
            for r in pos:
                if m=='within5':v=float(bool(r['edge_mae_um']) and float(r['edge_mae_um'])<=5)
                elif r[m]:v=float(r[m])
                else:continue
                groups.setdefault(r['group'],[]).append(v)
            grouped[name,m]={k:np.mean(v) for k,v in groups.items()}
            stats.append(np.mean(list(grouped[name,m].values())))
        summaries.append([name,*stats,np.mean([int(r['present']) for r in pos]),np.mean([int(r['present']) for r in neg])])
    ht=['method','iou','edge_cond','width_cond','within5','recall','FPR']
    write(out/'intervals.csv',ht,summaries)
    print('Historical intervals only | '+' '.join(ht))
    for row in summaries:print(row[0],*(f'{x:.4f}' for x in row[1:]))
    rng=np.random.default_rng(42); results=[]
    for base,m in itertools.product(['Otsu','RF1'],['interval_iou','within5']):
        a=grouped['fallback',m];b=grouped[base,m]
        d=np.array([a[k]-b[k] for k in sorted(a)])
        lo,hi=np.quantile(rng.choice(d,(50000,len(d))).mean(1),[.025,.975])
        pv=np.mean(abs(np.array(list(itertools.product([-1,1],repeat=len(d))))@d)>=abs(d.sum())-1e-10)
        results.append([base,m,len(d),d.mean(),lo,hi,pv])
    order=np.argsort([r[-1] for r in results]);adj=0
    for j,k in enumerate(order):
        adj=max(adj,min(1,(4-j)*results[k][-1]));results[k].append(adj)
    write(out/'exploratory.csv',['fallback_minus','metric','n_groups','diff','lo','hi','p','holm4'],results)

def evaluate(labels,out,records):
    byid={r['id']:r for r in records}
    score=[]; seen=set()
    with labels.open(encoding='utf-8-sig') as f:
        for row in csv.DictReader(f):
            uid=row['map']; reader=row['reader'];r=byid[uid]
            if (uid,reader) in seen:raise ValueError('Duplicate reader and map')
            seen.add((uid,reader))
            truth=np.asarray(Image.open(labels.parent/row['mask_path']))
            if truth.shape!=tuple(r['shape']) or not np.isin(truth,[0,1,255]).all():raise ValueError('Expected 0/1/255 mask')
            for m in ('local_otsu','local_refine','seg2_dp'):
                pred=np.asarray(Image.open(out/uid/(m+'.png')))
                valid=(truth!=255)&(pred!=255)
                if not valid.any():continue
                a,b=truth[valid]==1,pred[valid]==1
                tp=(a&b).sum();fp=(~a&b).sum();fn=(a&~b).sum()
                score.append([uid,r['group'],reader,m,tp,fp,fn,tp/(tp+fp+fn) if tp+fp+fn else np.nan,2*tp/(2*tp+fp+fn) if tp+fp+fn else np.nan])
    if not score:raise ValueError('No valid labelled pixels')
    write(out/'pixel.csv',['map','group','reader','method','tp','fp','fn','iou','dice'],score)
    summary=[]
    for reader,m in sorted(set((s[2],s[3]) for s in score)):
        g={}
        for s in score:
            if s[2:4]==[reader,m] and np.isfinite(s[-1]):g.setdefault(s[1],[]).append(s[-2:])
        if g:summary.append([reader,m,len(g),*np.mean([np.mean(v,0) for v in g.values()],0)])
    write(out/'pixel_summary.csv',['reader','method','n_groups','iou','dice'],summary)
