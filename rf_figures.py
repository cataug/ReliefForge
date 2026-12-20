#!/usr/bin/env python3
"""ReliefForge publication figures. Reads saved results only. Python >=3.10."""
import os,sys,re,shutil,argparse,traceback
from pathlib import Path
from datetime import datetime
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.transforms import Bbox
p=argparse.ArgumentParser()
p.add_argument('--root',type=Path,default=Path('/home/tahiti/ReliefForge'))
p.add_argument('--log',type=Path,help='Preview using printed values, some tables truncated')
p.add_argument('--dpi',type=int,default=300)
p.add_argument('--svg',action='store_true')
p.add_argument('--only',nargs='+',type=int)
args=p.parse_args()
root=args.root.resolve()
final=root/'STATS/FINAL'
out=root/'FIGURES'/datetime.now().strftime('RF_%Y%m%d_%H%M%S_%f')
for sub in ['PNG','PDF','DATA']+(['SVG'] if args.svg else []):(out/sub).mkdir(parents=True)
print('OUTPUT',out,flush=True)
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':17,'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none','axes.unicode_minus':True})
cream='#FAF8F2'; ink='#101416'; panel='#FFFEFA'; grid='#D9DDD5'
cm=plt.get_cmap('viridis')
purple,blue,teal,green=[cm(k) for k in (.12,.32,.50,.70)]
names={'rf1_local':'RF1 + local','rf6':'RF6','mask':'RF1','unet':'U-Net','attention':'Attention','dinov2':'DINOv2','dinov3':'DINOv3','UnetPlusPlus':'U-Net++','segformer0':'SegFormer-B0','segformer2':'SegFormer-B2','convnext':'ConvNeXt','DeepLabV3Plus':'DeepLabV3+','pca':'PCA','rbf':'RBF','seg2_dp':'Seg2 DP','local_otsu':'Local Otsu','multiscale_log':'Multiscale LoG','adaptive_pchip':'Adaptive PCHIP','adaptive_bspline':'Adaptive B-spline','rf5':'RF5','mc':'MC','tchebycheff':'Tchebycheff'}
def label(x):
    s=str(x)
    return names.get(s,s.replace('_',' ')[:1].upper()+s.replace('_',' ')[1:])
keys={3:'Ti_1D',4:'Ti_consensus_paired',5:'simulation',6:'E06',7:'classes',8:'holdout_synthetic',9:'transfer',10:'reference',11:'basis',12:'learned_basis',13:'moo',14:'ablation',15:'conditional_real',16:'propagation',17:'perturb',18:'uncertainty',19:'calibration',20:'stress',21:'sweep',22:'scaling',25:'RF5'}
D={}
if args.log:
    text=args.log.read_text(errors='replace')
    for num,name in keys.items():
        chunk=re.split(r'(?m)^%02d\. '%num,text)[-1]
        chunk=re.split(r'(?m)^\d\d\. ',chunk)[0]
        rows=[]; extra={};header=[]
        for line in chunk.splitlines()[1:]:
            a=line.split()
            if not a or line.startswith(('=','...')):continue
            if a[0] in ['DOMAIN:','METRIC:','TASK:','CLASS:','STAGE:']:
                extra={a[0][:-1].lower():a[1].lower()} if a[0]!='STAGE:' else {}
                header=[];continue
            if a[0] in ['method','domain','stage','control','variant','shift','n']:
                header=a;continue
            if header and len(a)==len(header):rows.append(dict(zip(header,a),**extra))
        d=pd.DataFrame(rows)
        if num==25:d=d[d.stage.str.fullmatch('E5[0-8]',na=False)].copy()
        for k in d:
            try:d[k]=pd.to_numeric(d[k])
            except (TypeError,ValueError):pass
        D[name]=d
    source='Printed server report • rounded values • subsets where indicated'
else:
    run=final/(final/'LATEST.txt').read_text().strip()/'RF6'
    source=str(run)
    for k in keys.values():
        f={'E06':final/'E06_FINAL.csv','classes':final/'E06_BY_CLASS.csv','RF5':final/'RF5_FINAL.csv'}.get(k,run/(k+'.csv'))
        if f.exists():D[k]=pd.read_csv(f)
    if 'classes' in D:D['classes']=D['classes'].rename(columns={'label':'class'})
    if 'E06' not in D or 'classes' not in D:
        d=pd.read_csv(root/'ReliefForge_6_0/work/full/STATS/neural.csv')
        pos=d.recall.notna()
        d['class']=np.where(d.task=='synthetic','groove',np.where(d.channel==0,'burr','scratch'))
        d['iou_pos']=d.iou.where(pos);d['dice_pos']=d.dice.where(pos)
        d['fp_empty']=d.fpr.gt(0).astype(float).where(~pos & d.fpr.notna())
        a=d.groupby(['task','method','seed','class'])[['iou_pos','dice_pos','recall','fp_empty','fpr']].mean()
        D['classes']=a.groupby(level=[0,1,3]).mean().reset_index()
        b=a.groupby(level=[0,1,2]).mean().groupby(level=[0,1])
        D['E06']=b.mean().join(b.std().add_suffix('_sd')).reset_index()
book=PdfPages(out/'ReliefForge.pdf')
report=[]
def start(w,h,title,sub,foot):
    global fig,ax,labels,W,H
    W,H=w,h;labels=[]
    fig=plt.figure(figsize=(w,h),dpi=96,facecolor=cream)
    ax=fig.add_axes([0,0,1,1],xlim=(0,w),ylim=(h,0))
    ax.axis('off')
    ax.add_patch(Rectangle((.32,1.35),w-.64,h-2.04,fc=panel,ec=grid,lw=1))
    ax.add_patch(Rectangle((.35,.32),.10,.77,fc=teal,ec='none'))
    txt(.65,.50,title,27,'left',True)
    txt(.65,1.02,sub,16,'left')
    txt(.4,h-.35,foot,15,'left')
def txt(x,y,s,size=17,align='center',bold=False,box=False,color=ink):
    t=ax.text(x,y,str(s),fontsize=size,ha=align,va='center',color=color,weight='bold' if bold else 'normal',
              bbox=dict(boxstyle='round,pad=0.16',fc='#FFFEF8',ec='#C8D1C9',lw=.65,alpha=.96) if box else None,zorder=8)
    labels.append(t)
def fmt(x,n=3):
    return '—' if not np.isfinite(x) else f'{x:.{n}f}'.replace('-','−')
def segment(x,y,u,v,c=grid,l=1,**kw):
    ax.plot([x,u],[y,v],color=c,lw=l,solid_capstyle='round',**kw)
def verify():
    fig.canvas.draw();ren=fig.canvas.get_renderer()
    bb=[]
    for t in labels:
        obj=t.get_bbox_patch() or t
        bb.append(obj.get_window_extent(ren).padded(2))
    hits=set()
    for i,b in enumerate(bb):
        if b.x0<1 or b.y0<1 or b.x1>fig.bbox.width-1 or b.y1>fig.bbox.height-1:hits.add(i)
        for j,c in enumerate(bb[:i]):
            if b.overlaps(c):hits.update([i,j])
    return hits
def save(tag,df):
    for _ in range(18):
        bad=verify()
        if not bad:break
        for i in bad:
            t=labels[i]
            if t.get_fontsize()>15:t.set_fontsize(max(15,t.get_fontsize()-1))
        if all(labels[i].get_fontsize()<=15 for i in bad):
            fig.set_size_inches(fig.get_size_inches()*[1.07,1.035])
    if verify():raise RuntimeError('label overlap: '+str([labels[i].get_text() for i in verify()]))
    df.to_csv(out/'DATA'/(tag+'.csv'),index=True)
    fig.savefig(out/'PNG'/(tag+'.png'),dpi=args.dpi)
    fig.savefig(out/'PDF'/(tag+'.pdf'))
    if args.svg:fig.savefig(out/'SVG'/(tag+'.svg'))
    book.savefig(fig)
    report.append([tag,'OK',len(labels),min(t.get_fontsize() for t in labels),0])
    print('[OK]',tag,flush=True)
def matrix(d,title,sub,foot,headers=None,digits=3,common=False,cell=1.85,row=.65):
    a=d.to_numpy(float);n,m=a.shape
    L=max(2.85,.154*max(map(len,map(label,d.index)))+.87)
    w=max(13,L+cell*m+.54);pitch=(w-L-.5)/m
    start(w,2.95+n*row,title,sub,foot)
    for j,c in enumerate(headers or list(d.columns)):txt(L+(j+.5)*pitch,1.82,c,16,bold=True)
    for i,k in enumerate(d.index):
        y=2.2+(i+.5)*row;txt(L-.2,y,label(k),17,'right',k in ['full','consensus','rf5'])
        for j,x in enumerate(a[i]):
            z=a if common is True else a[:,j] if common is False else np.asarray(common)
            ok=z[np.isfinite(z)]
            q=(x-ok.min())/max(np.ptp(ok),1e-14) if len(ok) else 0
            ax.add_patch(Rectangle((L+j*pitch+.018,y-row/2+.015),pitch-.036,row-.03,
                fc=cm(.08+.84*np.clip(q,0,1)) if np.isfinite(x) else grid,ec='none'))
            txt(L+(j+.5)*pitch,y,fmt(x,digits if isinstance(digits,int) else digits[j]),17,box=True)
def lanes(d,title,sub,foot,headers,digits,errors=None,limits=None):
    n,m=d.shape;L=3.35;pitch=max(3.35,10.6/m);row=.58
    start(L+m*pitch+.37,3.04+n*row,title,sub,foot)
    for i,k in enumerate(d.index):
        y=2.25+(i+.5)*row
        if i%2==0:ax.add_patch(Rectangle((.37,y-row/2),W-.74,row,fc='#F1F4EC',ec='none'))
        txt(L-.22,y,label(k),17,'right',k in ('full','consensus','rf5'))
    for j,c in enumerate(d):
        x=L+pitch*j;span=pitch-1.42
        txt(x+pitch/2,1.82,headers[j],17,bold=True)
        a=d[c].to_numpy(float)
        e=np.zeros(n) if errors is None else errors[c].reindex(d.index).to_numpy(float)
        hi=limits[j] if limits else max(np.nanmax(a+e),1e-10)
        color=[purple,blue,teal,green][j%4]
        for i,v in enumerate(a):
            y=2.25+(i+.5)*row
            segment(x,y,x+span,y,'#CED6CD',2)
            if np.isfinite(v):
                q=x+span*v/hi
                segment(x,y,q,y,color,5)
                if e[i]>0:
                    h=span*e[i]/hi
                    segment(q-h,y,q+h,y,ink,2)
                    for xx in (q-h,q+h):segment(xx,y-.09,xx,y+.09,ink,1.6)
                ax.scatter(q,y,s=100,color=color,edgecolor=ink,zorder=4)
            txt(x+span+.69,y,fmt(v,digits[j]),16,box=True)
def forest(d,metric):
    d=d[d.metric==metric].sort_values('delta',ascending=False).set_index('control')
    edge=metric!='interval_iou'
    start(15,3.45+.56*len(d),'Consensus versus individual controls',
        'Boundary MAE  /  paired difference in µm  /  negative favors Consensus' if edge else 'Interval IoU  /  paired difference  /  positive favors Consensus',
        'Lines show 95% specimen bootstrap intervals. Holm correction covers 64 tests. Group counts vary by comparison.')
    lo=min(0,d.lo.min());hi=max(0,d.hi.max())
    f=lambda v:3.34+7.13*(v-lo)/(hi-lo)
    for x,s in [ (1.72,'Control'),(6.91,'Difference and 95% interval'),(11.34,'Δ'),(12.68,'Holm p'),(14,'n')]:txt(x,1.85,s,bold=True)
    segment(f(0),2.18,f(0),H-1.33,ink,1.4,ls='--')
    for i,(k,r) in enumerate(d.iterrows()):
        y=2.49+.56*i;c=teal if r.holm<.05 else blue
        txt(3.07,y,label(k),16,'right')
        segment(f(r.lo),y,f(r.hi),y,c,3)
        ax.scatter(f(r.delta),y,s=105,c=[c],marker='D' if r.holm<.05 else 'o',edgecolor=ink,zorder=5)
        for x,s in [(11.34,fmt(r.delta,2 if edge else 3)),(12.68,fmt(r.holm)),(14,int(r.groups))]:txt(x,y,s,16,box=True)
    for v in np.linspace(lo,hi,5):txt(f(v),H-1.02,fmt(v,2),15)
    return d
def curves(d,x,cols,heads,title,sub,foot,digits,log=False):
    start(15,7.15,title,sub,foot)
    for j,c in enumerate(cols):
        l=.93+7.22*j; txt(l+3.03,1.83,heads[j],19,bold=True)
        xx=d[x].to_numpy(float);yy=d[c].to_numpy(float)
        z=np.log10(yy) if log and j==0 else yy
        u=np.linspace(l,l+6,len(xx));v=5.45-2.73*(z-z.min())/max(np.ptp(z),1e-9)
        ax.fill_between(u,v,5.64,color=[teal,blue][j],alpha=.14)
        ax.plot(u,v,'o-',lw=3.4,ms=10,color=[teal,blue][j],mec=ink)
        for a,b,q,t in zip(u,v,xx,yy):
            segment(a,b+.13,a,5.68,grid,1.1,ls=':')
            txt(a,b-.32,fmt(t,digits[j]),16,box=True);txt(a,6.03,f'{q:g}',16)
def draw(i):
    if i==1:
        d=D['Ti_1D'].sort_values('interval_iou',ascending=False).set_index('method')[['interval_iou','within5','recall','FPR']]
        lanes(d,'Groove detection on titanium sections','Ti6Al4V   /   17 methods   /   mean of readers A and B',
              'Interval scores include missed grooves. FPR uses only four negative sections per reader.',
              ['Interval IoU ↑','Within 5 µm ↑','Recall ↑','FPR ↓'],[3]*4,limits=[1]*4)
    elif i in [2,3]:
        d=forest(D['Ti_consensus_paired'],'interval_iou' if i==2 else 'edge_mae_um')
    elif i==4:
        d=D['simulation'].pivot(index='method',columns='domain',values='iou_pos')
        a=d.synthetic.sort_values(ascending=False);b=d.injection.sort_values(ascending=False)
        start(14.4,2.95+.51*len(d),'How real backgrounds change the ranking',
              'Positive-mask IoU   /   classical methods and ablations   /   rank 1 at the top',
              'Injected masks describe the added signal only. Lines connect the same method across domains.')
        for x,s in [(2.6,'Synthetic'),(11.8,'Injected')]:txt(x,1.8,s,19,bold=True)
        for j,k in enumerate(a.index):
            h=b.index.get_loc(k);y=2.46+.51*j;z=2.46+.51*h
            c=cm(.1+.75*j/max(1,len(a)-1))
            segment(4.5,y,9.9,z,c,2.6,alpha=.83)
            for x,v in [(4.5,y),(9.9,z)]:ax.scatter(x,v,s=55,color=c,edgecolor=ink,zorder=3)
            txt(3.05,y,label(k),16,'right');txt(11.35,z,label(k),16,'left')
            txt(3.73,y,fmt(a[k]),16,box=True);txt(10.65,z,fmt(b[k]),16,box=True)
        d=d.loc[a.index]
    elif i in [5,6]:
        key='injection' if i==6 else 'synthetic'
        d=D['simulation'].query('domain==@key').set_index('method').sort_values('iou_pos',ascending=False)
        d=d[['iou_pos','boundary_f1','hd95_px','assd_px','fp_empty']]
        matrix(d,'Boundary fidelity on '+('injected grooves' if i==6 else 'synthetic grooves'),
            'Overlap, contour distances and false detections   /   color scaled separately within each column',
            'Distances use nonempty contour pairs. FP empty is the fraction of empty targets with a positive prediction.',
            ['IoU+ ↑','Boundary F1 ↑','HD95 (px) ↓','ASSD (px) ↓','FP empty ↓'],[3,3,2,2,3],row=.56,cell=2.32)
    elif i in [7,8]:
        task='vision' if i==8 else 'synthetic'
        a=D['E06'].query('task==@task').set_index('method').sort_values('iou_pos',ascending=False)
        d=a[['iou_pos','dice_pos','recall']].copy()
        e=d*0
        for c in ['iou_pos','dice_pos']:e[c]=a[c+'_sd']
        lanes(d,('VISION Groove' if i==8 else 'Synthetic grooves')+'   /   neural segmentation',
              'Ten architectures   /   three seeds   /   '+('equal weight for burr and scratch' if i==8 else '64 evaluation images per seed'),
              'IoU+ and Dice+ use positive masks. Whiskers show one seed SD for overlap scores. Recall shows means only.',
              ['IoU+ ↑','Dice+ ↑','Recall ↑'],[3]*3,errors=e)
        d=a
    elif i==9:
        a=D['classes'].query("task=='vision'") if 'task' in D['classes'] else D['classes']
        d=a.pivot(index='method',columns='class',values=['iou_pos','recall','fp_empty']).sort_values(('iou_pos','burr'),ascending=False)
        start(17.2,9.95,'Burr and scratch segmentation','VISION validation   /   purple squares = burr   /   teal circles = scratch',
             'The first pair uses a 0–0.20 scale. Recall and false alarms use 0–1. FP empty counts any foreground on an empty class mask.')
        for j,c in enumerate(['iou_pos','recall','fp_empty']):
            x=3+j*4.55
            txt(x+2.28,1.87,['IoU+ ↑','Recall ↑','FP empty ↓'][j],19,bold=True)
            for k,(m,r) in enumerate(d.iterrows()):
                y=2.62+.69*k
                if j==0:txt(x-.15,y,label(m),17,'right')
                u,v=r[c,'burr'],r[c,'scratch']
                f=lambda val:x+1.09+val*2.35/(.2 if j==0 else 1)
                segment(f(0),y,f(.2 if j==0 else 1),y,grid,1.5)
                segment(f(u),y-.07,f(v),y+.07,ink,2)
                for q,dy,xy,co,mk in [(u,-.07,x+.49,purple,'s'),(v,.07,x+4.04,teal,'o')]:
                    ax.scatter(f(q),y+dy,s=110,color=co,marker=mk,edgecolor=ink,zorder=4)
                    txt(xy,y,fmt(q),16,box=True,color=co)
    elif i==10:
        d=D['reference'].pivot(index='method',columns='domain',values=['mae','inside_mae'])
        d=d[[(m,t) for t in ['synthetic','injection'] for m in ['mae','inside_mae']]].sort_values(('mae','synthetic'))
        lanes(d,'Reference surface recovery','Mean absolute error   /   whole surface versus groove interior   /   lower is better',
              'Each track starts at zero and ends at the column maximum. Errors are expressed on the simulation scale.',
              ['Synthetic · all','Synthetic · inside','Injected · all','Injected · inside'],[3]*4)
    elif i==11:
        d=D['moo'].query("selection=='balanced'").set_index('method').sort_values('hv_fraction',ascending=False)
        d=d[['hv_fraction','igd_plus','feasible','first_feasible']]
        matrix(d,'Multiobjective search performance','Balanced selection   /   240 evaluations   /   15 specimen groups',
               'Each column has its own color range. HV is a fraction. The last column gives the mean first feasible evaluation.',
               ['HV ↑','IGD+ ↓','Feasible ↑','First feasible ↓'],[5,5,4,2],cell=2.55)
    elif i==12:
        a=D['moo'];cols=['shape','geometry','stability','complexity']
        d=a.pivot(index='method',columns='selection',values=cols)
        order=['balanced','compact','constrained']
        d=d[[(c,s) for c in cols for s in order]]
        start(16,3.55+.72*len(d),'Selection rules change the fitted solution',
              'Four objectives   /   smaller values are preferred   /   each objective uses one shared scale',
              'B = balanced, C = compact, R = constrained. Color ranges span all solvers and selection rules within an objective.')
        for i0,c in enumerate(cols):
            x=3.12+i0*3.13
            txt(x+1.53,1.8,'Sensitivity' if c=='stability' else label(c),18,bold=True)
            z=d[c].to_numpy()
            for j,s in enumerate(order):
                xx=x+.53+j*1.01
                txt(xx,2.35,'BCR'[j],16,bold=True)
                for k,v in enumerate(d[c,s]):
                    y=3.04+.72*k
                    if i0==j==0:txt(2.94,y,label(d.index[k]),17,'right')
                    ax.add_patch(Rectangle((xx-.49,y-.33),.98,.66,fc=cm(.08+.84*(v-z.min())/max(np.ptp(z),1e-12)),ec='none'))
                    txt(xx,y,fmt(v,3),15,box=True)
    elif i==13:
        a=D['ablation'].set_index('variant')[['nrmse','geometry','stability','compression']]
        d=a.div(a.loc['full']).drop(index='full')
        start(16.6,7.55,'Removing one objective at a time','Ratio to the complete model   /   vertical guides mark 1.00   /   logarithmic scale',
              'Bars to the right indicate an increase. Smaller errors and roughness are preferred. Larger compression is preferred.')
        for j,c in enumerate(d):
            x=3.30+j*3.23
            txt(x+1.57,1.91,['NRMSE','Geometry','Roughness','Compression'][j],17,bold=True)
            segment(x+.93,2.25,x+.93,6.53,ink,1.4)
            for k,(m,v) in enumerate(d[c].items()):
                y=2.73+.83*k
                if j==0:txt(3.12,y,label(m),17,'right')
                q=x+.93+np.log2(v)*.46
                co=purple if v<1 else teal
                segment(x+.93,y,q,y,co,10)
                ax.scatter(q,y,s=85,color=co,edgecolor=ink,zorder=5)
                txt(x+2.80,y,fmt(v,2),16,box=True)
    elif i in [14,15]:
        a=D['conditional_real'] if i==14 else D['propagation'].query("domain=='synthetic'")
        d=a.pivot(index='method',columns='fit',values='mae' if i==14 else 'nrmse')
        if i==15:d=d.dropna()
        d=d.sort_values('adaptive')
        matrix(d,'Segmentation and profile fitting' if i==14 else 'Propagation of segmentation errors',
               'Ti6Al4V   /   mean absolute error (µm)   /   15 groups' if i==14 else 'Synthetic grooves   /   normalized RMSE   /   methods with all five fits shown',
               'DP-selected intervals define the target. Values are conditional on usable fits.' if i==14 else 'The oracle uses known intervals. Errors are conditional on usable profiles. Lower is better.',
               [label(k) for k in d.columns],common=True,cell=2.03,row=.83)
    elif i==16:
        d=D['perturb'].sort_values('shift')
        curves(d,'shift',['drift','geometry'],['Profile drift (µm)','Geometry error'],'Sensitivity to misplaced boundaries',
               'Horizontal axis   /   absolute perturbation step in samples   /   15 specimen groups',
               'Step categories are equally spaced. Each panel spans the observed range of its own metric.',[2,3])
    elif i==17:
        d=D['uncertainty'].set_index('method')[[f'sd{k}' for k in range(1,6)]]
        start(14.5,9.95,'Uncertainty along the coefficient vector','Standard deviation estimates   /   common vertical scale from 0 to 4   /   15 specimen groups',
              'Lines connect coefficient positions within the same estimator. The vertical scale is repeated for each row.')
        for j in range(5):txt(4.05+2.25*j,1.85,'c'+str(j+1),18,bold=True)
        for k,(m,r) in enumerate(d.iterrows()):
            y=3.50+1.35*k
            txt(2.84,y-.56,label(m),18,'right')
            u=4.05+2.25*np.arange(5);v=y-r.to_numpy()*.216
            ax.fill_between(u,v,y,color=cm(.12+.14*k),alpha=.18)
            ax.plot(u,v,'o-',lw=3,color=cm(.12+.14*k),ms=9,mec=ink)
            for xx,yy,z in zip(u,v,r):txt(xx,yy-.32,fmt(z,2),16,box=True)
    elif i==18:
        d=D['uncertainty'].set_index('method').join(D['calibration'].set_index('method'),rsuffix='_cal')
        d=d[['joint_coverage','avg_width','simultaneous','width']].sort_values('width')
        lanes(d,'Cost of simultaneous coverage','Left pair   /   profile-level intervals                     Right pair   /   held-out specimen calibration',
              'Coverage units differ between pairs. Widths are on separate zero-based scales. Calibration uses 15 groups.',
              ['Joint coverage','Mean width','Group coverage','Mean width'],[3,2,3,2],limits=[1,d.avg_width.max(),1,d.width.max()])
    elif i==19:
        a=D['sweep'];d=a.pivot(index=['domain','factor'],columns='radius',values='iou_pos')
        d.index=[('Synthetic' if t=='synthetic' else 'Injected')+f'  {f:.2f}' for t,f in d.index]
        matrix(d,'Sensitivity to threshold and radius','Positive-mask IoU   /   rows give the threshold factor   /   columns give the radius multiplier',
              'Both domains use one color scale. Each cell represents a fixed parameter combination.',
              [f'Radius × {x:g}' for x in d.columns],4,common=True,row=.75)
    elif i==20:
        d=D['scaling'].sort_values('n')
        curves(d,'n',['seconds','mp_s'],['Runtime (s) · log scale','Throughput (MP/s)'],'Scaling with map resolution',
               'Square map side length in pixels   /   each step doubles the side length',
               'Labels show measured means. Runtime is plotted logarithmically and throughput on a linear scale.',[3,2],log=True)
    elif i==21:
        a=D['RF5'];d=a.pivot(index='method',columns='stage',values='mae_um')
        d=d.sort_values('E50')
        matrix(d,'Profile error across RF5 experiments','MAE (µm)   /   stage-specific comparisons   /   lower is better',
              'Blank cells indicate unavailable entries in the printed subset. Columns are scaled separately.' if args.log else
              'Blank cells indicate unavailable combinations. Each stage has its own color scale and evaluation protocol.',
              digits=2,cell=1.36)
    elif i==22:
        a=D['RF5'].query("stage=='E50'").set_index('method').sort_values('mae_um')
        d=a[['mae_um','depth_error','area_error','geometry_error']]
        lanes(d,'Shape accuracy and geometric fidelity','RF5   /   E50   /   '+('ten lowest reported MAEs' if args.log else 'specimen-balanced means'),
             'Each track spans zero to the column maximum. A low shape error can coexist with a large depth error.',
             ['MAE (µm)','Depth error','Area error','Geometry error'],[3,3,3,3])
    elif i==23:
        d=D['transfer'].copy();d.index=d.domain+' / '+d.scheme
        d=d[['units','iou_pos','dice_pos','recall','fp_empty']]
        matrix(d,'Transfer across surface backgrounds','Injected signal   /   rows identify the background and the grouping scheme',
            'MicroTopo has one recorded group. These scores describe added signals only. Colors scale by column.',
            ['Groups','IoU+','Dice+','Recall','FP empty'],[0,3,3,3,3],row=.72)
    elif i==24:
        a=D['stress'].query("domain=='injection' and stress in ['impulse','holes','rotation','blur']").sort_values(['stress','level'])
        d=a.set_index(a.stress+' '+a.level.map(lambda v:f'{v:g}'))[['iou_pos','dice_pos','recall','fpr']]
        lanes(d,'Stress tests on injected grooves','Noise, missing pixels, rotation and blur   /   '+('reported subset' if args.log else 'measured perturbation levels'),
              'Labels give the native perturbation level. Each track starts at zero and ends at its column maximum.',
              ['IoU+ ↑','Dice+ ↑','Recall ↑','Pixel FPR ↓'],[3]*4)
    elif i==25:
        d=D['holdout_synthetic'].set_index('method')[['iou_pos','dice_pos','recall','fp_empty']]
        a=D['simulation'].query("domain=='synthetic'").set_index('method').loc[d.index,d.columns]
        d=pd.concat([a,d],keys=['Main','Holdout'])
        d.index=[f'{t} / {s}' for t,s in d.index]
        lanes(d,'False alarms on synthetic holdout masks','Full and strict segmentation   /   main and holdout sets   /   common zero-to-one scale',
              'FP empty counts any foreground on a negative image. IoU+ and Dice+ use positive masks only.',
              ['IoU+ ↑','Dice+ ↑','Recall ↑','FP empty ↓'],[3]*4,limits=[1]*4)
    return d
titles='Ti_sections IoU_intervals Boundary_intervals Domain_ranks Synthetic_boundaries Injection_boundaries Synthetic_networks Vision_networks Defect_classes Reference_surface Search Selection Ablation Conditional_MAE Propagation Perturbations Coefficients Calibration Sensitivity Scaling RF5_stages RF5_geometry Transfer Stress Holdout'.split()
for i,n in enumerate(titles,1):
    if args.only and i not in args.only:continue
    tag=f'F{i:02d}_{n}'
    try:save(tag,draw(i))
    except Exception as e:
        traceback.print_exc()
        report.append([tag,repr(e),0,0,-1])
    finally:plt.close('all')
book.close()
pd.DataFrame(report,columns=['figure','status','labels','min_pt','overlaps']).to_csv(out/'CHECKS.csv',index=False)
(out/'SOURCE.txt').write_text(source+'\n'+str(args))
shutil.copy2(__file__,out/'rf_figures.py')
(out/'index.html').write_text('<meta charset=utf-8><title>ReliefForge</title><style>body{background:#faf8f2;font:20px sans-serif;margin:3%}img{width:100%;max-width:1450px}article{margin-bottom:3em}</style><a href="ReliefForge.pdf">PDF</a>'+''.join(f'<article><h3>{k}</h3><a href="PDF/{k}.pdf"><img loading="lazy" src="PNG/{k}.png"></a></article>' for k,s,*_ in report if s=='OK'))
(out.parent/'LATEST.txt').write_text(out.name+'\n')
print(sum(x[1]=='OK' for x in report),'/',len(report),out,flush=True)
if any(x[1]!='OK' for x in report):sys.exit(1)
