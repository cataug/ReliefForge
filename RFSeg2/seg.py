"""ReliefForge Seg 2.0. Ti6Al4V LA grid only, CPU."""
import os
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[key]='1'
import argparse, csv, hashlib, io, json, struct, warnings
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
import numpy as np
from scipy import ndimage as nd
from PIL import Image,ImageDraw
from audit import audit, evaluate, write
HERE=Path(__file__).resolve().parent

def read(path,r):
    b=path.read_bytes()
    if not b.startswith(b'DIGITAL SURF') or hashlib.sha256(b).hexdigest()!=r['source_sha']:
        raise ValueError(f'Wrong source {path}')
    bits,lo,hi,w,h,n,dx,dy,dz=struct.unpack_from('<hiiiii3f',b,98)
    if bits!=32 or n!=w*h or [h,w]!=r['shape'] or not np.allclose([dx,dy],[r['dx'],r['dy']]):
        raise ValueError('SUR header')
    z=np.frombuffer(b[-4*n:],'<i4').reshape(h,w).astype(float)
    z[(z<lo)|(z>hi)]=np.nan
    if np.isnan(z).sum()!=r['missing']:raise ValueError('SUR missing data')
    return (z-np.nanmedian(z))*dz

def smooth(a,sig):
    support=nd.gaussian_filter(np.isfinite(a).astype(float),sig)
    return np.divide(nd.gaussian_filter(np.nan_to_num(a),sig),support,
                     out=np.zeros_like(a),where=support>1e-5)

def otsu(z):
    v=z[np.isfinite(z)]
    if not len(v) or np.ptp(v)<1e-9:return np.inf
    h,e=np.histogram(v,bins=256)
    n=h.cumsum()[:-1]; s=(h*(e[1:]+e[:-1])/2).cumsum()
    score=(s[-1]*n-s[:-1]*len(v))**2/np.maximum(1,n*(len(v)-n))
    return e[1+score.argmax()]

def dp(states):
    # Candidate states are (left,right,unary cost). First state is absence.
    cost=states[0][:,2]; parents=[]
    for a,b in zip(states,states[1:]):
        delta=np.abs(a[:,None,:2]-b[None,:,:2]).sum(axis=2)
        trans=np.minimum(.045*delta,1.3)
        trans[0,:]=trans[:,0]=.8
        trans[0,0]=0
        total=cost[:,None]+trans
        parents.append(total.argmin(0))
        cost=b[:,2]+total.min(0)
    idx=[cost.argmin()]
    for p in parents[::-1]:idx.append(p[idx[-1]])
    return idx[::-1]

def solve(z,step,along,center,cross):
    axis=np.arange(z.shape[1])*step-center
    ix=np.flatnonzero(abs(axis)<=125)
    if len(ix)<12:return None
    x=axis[ix]; a=z[:,ix]
    # Remove map-scale tilt before extrapolating one-sided shoulders
    split=z.shape[1]//2
    delta=z[:,split:2*split]-z[:,:split]
    slope=np.nanmedian(delta)/(split*step) if np.isfinite(delta).any() else 0.
    a=a-slope*x
    # Two local shoulder medians. A single observed side implies a flat reference.
    pads=[(x>=-121)&(x<=-77),(x>=77)&(x<=121)]
    f=smooth(a,(4/along,1/step))
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning)
        sides=[np.nanmedian(np.where(p,a,np.nan),axis=1) for p in pads]
        counts=[np.isfinite(a[:,p]).sum(1) for p in pads]
        l,r=[np.where(n>=4,v,np.nan) for n,v in zip(counts,sides)]
        refok=np.isfinite(l)|np.isfinite(r)
        l,r=np.where(np.isfinite(l),l,r),np.where(np.isfinite(r),r,l)
        xl,xr=[np.median(x[p]) if p.any() else fallback for p,fallback in zip(pads,[-99,99])]
        ref=smooth(l,3/along)[:,None]+(smooth(r,3/along)-smooth(l,3/along))[:,None]*((x-xl)/(xr-xl))
        raw=ref-a
        noise=np.nanmedian(np.abs(np.diff(a,axis=1)[:,(pads[0]|pads[1])[1:]]),axis=1)
    noise=nd.median_filter(np.where(np.isfinite(noise),noise,.1),5)
    noise=np.maximum(.025,noise*1.35)
    d=ref-f
    valid=np.isfinite(a)
    cut=otsu(d[valid&refok[:,None]])
    levels=[d,smooth(np.where(valid,raw,np.nan),(9/along,3/step))]
    core=abs(x)<=45
    states=[]
    for j in range(len(d)):
        candidates={}; v=valid[j]; sig=noise[j]
        gate=refok[j] and (v&core&(raw[j]>2*sig)).sum()>=3

        base=np.nan_to_num(d[j])
        for h in levels:
            line=h[j]
            peak=np.max(line[core&v],initial=0)
            if peak<2.5*sig:continue
            for t in (cut,max(1.6*sig,.10*peak),max(2.4*sig,.30*peak)):
                binary=(line>max(sig,t)) & v
                changes=np.flatnonzero(np.diff(np.r_[False,binary,False]))
                for u,end in changes.reshape(-1,2):
                    b=end-1
                    if b-u<2 or x[u]>36 or x[b]<-36:continue
                    point=u+np.argmax(line[u:end])
                    for frac in (None,.09,.19):
                        left,right=u,b
                        if frac is not None:
                            threshold=max(sig*1.4,frac*line[point])
                            test=(line>threshold)&v
                            left=point;right=point
                            while left>0 and test[left-1]:left-=1
                            while right<len(x)-1 and test[right+1]:right+=1
                        W=x[right]-x[left]+step
                        if not 5<=W<=160:continue
                        inside=base[left:right+1]
                        outside=np.r_[base[max(0,left-4):left],base[right+1:right+5]]
                        if not len(outside):continue
                        amp=max(peak,sig)
                        contrast=(inside.mean()-outside.mean())/amp
                        edge=abs((base[left]+base[right])*.5/amp-.16)
                        score=1.5*contrast+.42*min(3,peak/(4*sig))-.012*abs(x[left]+x[right])-.42*edge-.75
                        candidates[left,right]=max(score,candidates.get((left,right),-1e9))
        # Never bridge a missing or unsupported row using continuity alone
        opts=[(0.,0.,0.)]
        if gate:
            opts.extend((x[u],x[b],-score) for (u,b),score in candidates.items())
        states.append(np.asarray(opts))

    ids=dp(states)
    outputs=np.zeros((3,*a.shape),np.uint8)
    rows=[]
    for j,(k,s) in enumerate(zip(ids,states)):
        outputs[0,j]=(d[j]>max(cut,noise[j])) & valid[j] & refok[j]
        for channel,i in [(1,s[:,2].argmin()),(2,k)]:
            if i:
                u,b,c=s[i]
                outputs[channel,j]=(x>=u)&(x<=b)&valid[j]
        if k:
            u,b,c=s[k]
            region=outputs[2,j].astype(bool)
            depth=np.maximum(raw[j,region],0)
            rows.append([j,j*along,center+u-step/2,center+b+step/2,b-u+step,
                         depth.max(),depth.sum()*step,-c,int(min([abs(j*along-q) for q in cross]+[999])<60),
                         int(not (counts[0][j]>=4 and counts[1][j]>=4))])
    return ix,outputs,rows

def masks(z,r):
    out=np.zeros((3,2,*z.shape),np.uint8); rows=[]
    for k,key in enumerate(('V','H')):
        other=('H','V')[k]
        for tr,center,*_ in r['tracks'][key]:
            res=solve(z if not k else z.T,r['dx' if not k else 'dy'],r['dy' if not k else 'dx'],center,
                      [v[1] for v in r['tracks'][other]])
            if res is None:continue
            ix,local,stats=res
            view=out[:,k] if not k else out[:,k].transpose(0,2,1)
            view[:,:,ix]|=local
            rows.extend([[r['id'],key,tr]+row for row in stats])
    out[:,:,~np.isfinite(z)]=255
    return out,rows

def process(args):
    p,r,folder=args
    z=read(p,r); layers,rows=masks(z,r)
    path=folder/r['id'];path.mkdir()
    np.savez_compressed(path/'directions.npz',V=layers[2,0],H=layers[2,1])
    write(path/'edges.csv',['map','direction','track','index','along_um','left_um','right_um','width_um','peak_depth_um','area_um2','local_score','near_crossing','one_sided'],rows)
    lo,hi=np.nanpercentile(z,[2,98])
    gray=(np.clip((np.nan_to_num(z)-lo)/max(1e-8,hi-lo),0,1)*255).astype('uint8')
    rgb=np.repeat(gray[:,:,None],3,2);rgb[~np.isfinite(z)]=[201,125,203]
    panel=Image.new('RGB',(1024,1100),'#faf8f2');dr=ImageDraw.Draw(panel)
    def tile(a,k,label):
        x,y=k%2*512,k//2*550
        panel.paste(Image.fromarray(a),(x,y+32));dr.text((x+8,y+7),label,fill='black')
    tile(rgb,0,r['id']+'   height   |   purple = missing')
    stats=[]
    for i,name in enumerate(['local_otsu','local_refine','seg2_dp']):
        mask=layers[i].max(axis=0)
        if not np.array_equal(mask==255,np.isnan(z)):raise ValueError('Missing pixel mismatch')
        Image.fromarray(mask).save(path/(name+'.png'))
        pic=rgb.copy()
        for d,color in [(0,[26,202,166]),(1,[255,159,55])]:
            m=layers[i,d]==1
            pic[m]=.4*pic[m]+.6*np.array(color)
            pic[m&~nd.binary_erosion(m)]=color
        pic[(layers[i]==1).all(axis=0)]=[248,239,83]
        tile(pic,i+1,name+'   V teal / H orange / both yellow')
        stats.append([r['id'],name,int((mask==1).sum()),int((mask==255).sum()),int(((layers[i]==1).all(axis=0)).sum())])
    panel.save(path/'preview.png')
    return stats

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=Path('/home/tahiti/ReliefForge'))
    p.add_argument('--jobs',type=int,default=2)
    p.add_argument('--out',type=Path)
    p.add_argument('--labels',type=Path,help='CSV in global map coordinates')
    p.add_argument('--intervals-only',action='store_true')
    a=p.parse_args()
    root=a.root.resolve()
    out=a.out or root/'STATS'/('RFSEG2_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    out.mkdir(parents=True,exist_ok=False)
    print('Output',out,flush=True)
    old=root/'ReliefForge_Seg/work/ti34'
    def source(name):
        f=old/name
        if not f.exists():f=HERE/'input'/name
        print('Reading',f,flush=True)
        return f
    audit(source('sections_1d.csv'),out)
    if a.intervals_only:return
    records=json.loads(source('records.json').read_text())
    if len(records)!=34 or len({i['id'] for i in records})!=34:raise ValueError('Expected Ti34 records')
    tasks=[]
    for r in records:
        f=root/'Ti6Al4V/Surfaces/sur'/(r['id']+'.sur')
        if not f.exists():f=next((root/'Ti6Al4V').rglob(r['id']+'.sur'),None)
        if not f:raise FileNotFoundError(r['id']+'.sur')
        tasks.append((f,r,out))
    stats=[]
    with ProcessPoolExecutor(max_workers=a.jobs) as ex:
        for i,s in enumerate(ex.map(process,tasks),1):
            stats+=s;print(f'[{i}/34] {s[0][0]} foreground={s[-1][2]}',flush=True)
    write(out/'maps.csv',['map','method','foreground','missing','both'],stats)
    html='<meta charset=utf-8><title>RF Seg 2</title><style>body{background:#faf8f2;text-align:center;font:18px sans-serif}img{max-width:98%}</style><h1>Ti6Al4V · Seg 2.0</h1><p>Local Otsu / local refinement / longitudinal DP. No ground truth.</p>'
    for r in records:html+=f'<h2>{r["id"]}</h2><img loading="lazy" src="{r["id"]}/preview.png">'
    (out/'atlas.html').write_text(html)
    if a.labels:evaluate(a.labels,out,records)
    else:print('No independent pixel masks. See labels_template.csv for optional 2D scoring.')
    print('DONE',out/'atlas.html')
if __name__=='__main__':main()
