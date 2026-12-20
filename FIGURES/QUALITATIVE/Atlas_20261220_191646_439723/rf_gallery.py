#!/usr/bin/env python3
"""ReliefForge qualitative atlas and interactive empirical Pareto viewer."""
import argparse,sys,os,html,json,traceback,shutil
from pathlib import Path
from datetime import datetime
import numpy as np,pandas as pd
from scipy import ndimage as nd
from PIL import Image
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from matplotlib.patches import Patch,Rectangle
from matplotlib.ticker import MaxNLocator
from matplotlib.colors import LightSource
p=argparse.ArgumentParser()
p.add_argument('--root',type=Path,default=Path('/home/tahiti/ReliefForge'))
p.add_argument('--run',default='full')
p.add_argument('--maps',type=Path)
p.add_argument('--dpi',type=int,default=300)
p.add_argument('--svg',action='store_true')
a=p.parse_args()
root=a.root.resolve(); project=root/'ReliefForge_6_0';run=project/'work'/a.run
sys.path.insert(0,str(project))
import surface,approx
base=root/'FIGURES';stamp=datetime.now().strftime('Atlas_%Y%m%d_%H%M%S_%f')
Q=base/'QUALITATIVE'/stamp;P=base/'PARETO'/stamp
for directory in (Q,P):
    for sub in ['PNG','PDF','DATA']+(['SVG'] if a.svg else []):(directory/sub).mkdir(parents=True,exist_ok=True)
print('OUTPUT',Q,P,sep='\n',flush=True)
maps=a.maps or next((f for f in sorted((root/'STATS').glob('RFSEG2_*'),reverse=True) if (f/'LA-01_i/edges.csv').is_file()),root/'final_maps')
print('Source:',run,maps,flush=True)
def data(key):return pd.read_csv(run/'STATS'/f'{key}.csv',low_memory=False)
C='#FAF8F2';W='#FFFDF8';K='#11171A';cm=plt.get_cmap('viridis')
purple,blue,teal,lime=[cm(x) for x in [.09,.3,.53,.81]]
orange='#D15B27';gray='#D1D8D6'
bb=dict(boxstyle='round,pad=0.16',facecolor=W,edgecolor='#DDDCD1',alpha=.95)
mpl.rcParams.update({'font.size':16,'font.family':'DejaVu Sans','axes.titlesize':19,'axes.titleweight':'bold','axes.labelsize':17,'axes.labelcolor':K,'axes.edgecolor':K,'axes.spines.top':False,'axes.spines.right':False,'axes.facecolor':W,'figure.facecolor':C,'pdf.fonttype':42,'svg.fonttype':'none','xtick.labelsize':14,'ytick.labelsize':14,'legend.fontsize':15,'legend.frameon':False,'axes.titlepad':14})
index=[];errors=[];books={k:PdfPages(k/'Atlas.pdf') for k in (Q,P)}
def make(t,note,r=1,c=1,w=15,h=8,**kw):
    fig,ax=plt.subplots(r,c,figsize=(w,h),squeeze=False,layout='constrained',**kw)
    fig.get_layout_engine().set(w_pad=.26,h_pad=.24,wspace=.04,hspace=.04)
    fig.suptitle(t,fontsize=26,weight='bold',color=K)
    fig.supxlabel(note,fontsize=15,color=K)
    return fig,ax.flatten()
def axis(ax):
    ax.grid(color=gray,alpha=.64,ls=':',lw=1);ax.set_axisbelow(True)
    ax.xaxis.set_major_locator(MaxNLocator(5));ax.yaxis.set_major_locator(MaxNLocator(5))
def key(items):
    return [Patch(fc=c,label=t) for c,t in items]
def save(name,f,d=None):
    folder=Q if name.startswith('Q') else P
    for ax in f.axes:
        for tick in ax.get_xticklabels()+ax.get_yticklabels():
            tick.set_bbox(dict(facecolor=C,edgecolor='none',pad=.65,alpha=.9))
    for j in range(10):
        f.canvas.draw();ren=f.canvas.get_renderer()
        labels=[f._suptitle,f._supxlabel]
        for ax in f.axes:
            labels.extend(ax.texts)
            if ax.axison:labels.extend([ax.title,ax.xaxis.label,ax.yaxis.label]+[tick.label1 for axis0 in (ax.xaxis,ax.yaxis) for tick in axis0.get_major_ticks() if min(axis0.get_view_interval())-1e-8<=tick.get_loc()<=max(axis0.get_view_interval())+1e-8])
            if ax.get_legend():labels.extend(ax.get_legend().get_texts())
        boxes=[]
        for t in labels:
            if t is None or not t.get_visible() or not t.get_text():continue
            b=(t.get_bbox_patch() or t).get_window_extent(ren)
            boxes.append((b,t.get_text()))
        bad=[(s,t) for l,(b,s) in enumerate(boxes) for c,t in boxes[:l] if b.overlaps(c)]
        clip=[s for b,s in boxes if b.x0<0 or b.y0<0 or b.x1>f.bbox.width or b.y1>f.bbox.height]
        if not (bad or clip):break
        f.set_size_inches(f.get_size_inches()*[1.07,1.05])
    if bad or clip:raise ValueError((bad,clip))
    f.set_layout_engine('none')
    if d is not None:d.to_csv(folder/'DATA'/f'{name}.csv',index=False)
    for ext in ['png','pdf']+(['svg'] if a.svg else []):
        f.savefig(folder/ext.upper()/f'{name}.{ext}',dpi=a.dpi)
    books[folder].savefig(f,dpi=a.dpi)
    index.append((name,f._suptitle.get_text(),len(boxes)))
    print('[OK]',name,flush=True);plt.close(f)
def job(fn):
    try:fn()
    except Exception as e:
        errors.append((fn.__name__,str(e)));traceback.print_exc()
    finally:plt.close('all')
def src(uid):
    return root/'Ti6Al4V/Surfaces/sur'/f'{uid}.sur'
def info(uid):
    m=next((run/'MASKS').glob(uid+'_??????????.png'))
    rf=np.array(Image.open(m));lo=np.array(Image.open(maps/uid/'local_otsu.png'))
    valid=rf!=255
    assert np.array_equal(valid,lo!=255)
    if src(uid).is_file():
        if surface.sha(src(uid))[:10]!=m.stem[-10:]:raise ValueError('SUR hash mismatch')
        z,dx,dy=surface.load(src(uid))
        low,high=np.nanpercentile(z,[2,98]);z=np.clip((z-low)/(high-low),0,1)
    else:z=np.array(Image.open(maps/uid/'preview.png'))[32:544,:512,0].astype(float)/255
    z[~valid]=np.nan
    return z,lo==1,rf==1,(rf==1)&nd.binary_dilation(lo==1,iterations=2)
def terrain(z):
    ok=np.isfinite(z);u=surface.fill(z)
    shade=LightSource(azdeg=312,altdeg=49).hillshade(nd.gaussian_filter(u,.9),vert_exag=7)
    rgb=cm(.05+.9*u)[:,:,:3]*(.55+.58*shade[...,None])
    rgb[~ok]=[.78,.78,.76]
    return np.clip(rgb,0,1)
@job
def map_story():
    uid='LA-01_i';z,l,m,c=info(uid)
    f,axs=make('From surface relief to groove support  /  '+uid,
        'Height clipped at the 2nd and 98th percentiles. Contours are algorithmic estimates. Gray denotes missing data.',1,3,17,7.1)
    for ax,title in zip(axs,['Shaded height','RF6 boundary','Consensus boundary']):
        ax.imshow(terrain(z));ax.set_title(title);ax.axis('off')
    for ax,v in zip(axs[1:],[m,c]):
        ax.contour(v.astype(float),[.5],colors='white',linewidths=.72)
        ax.text(.04,.94,f'{v.sum()/np.isfinite(z).sum():.1%} of valid area',va='top',transform=ax.transAxes,bbox=bb,fontsize=16)
    save('Q01_support',f)
@job
def zoom():
    f,axs=make('Where the local support changes the mask',
      'Teal = retained RF6 pixels     •     Orange = removed by the local support rule     •     Light gray = unobserved',2,3,16,11.8)
    rows=[]
    for j,uid in enumerate(['LA-01_i','LA-04_i','LA-16_i']):
        z,l,m,c=info(uid);h=128
        y,x=np.unravel_index(nd.uniform_filter((m&~c).astype(float),h)[64:-64,64:-64].argmax(),(384,384))
        a,b=axs[j],axs[3+j]
        a.imshow(terrain(z));a.add_patch(Rectangle((x,y),h,h,fill=False,ec='white',lw=2.6))
        a.set_title(uid);a.axis('off')
        rgb=np.repeat((.18+.75*np.nan_to_num(z))[...,None],3,axis=-1)
        rgb[m&~c]=mpl.colors.to_rgb(orange);rgb[c]=teal[:3];rgb[~np.isfinite(z)]=.8
        b.imshow(rgb[y:y+h,x:x+h],interpolation='nearest');b.axis('off')
        b.set_title('128 px crop  /  max. disagreement',fontsize=15)
        rows.append(dict(uid=uid,left=x,top=y,size=h))
    save('Q02_disagreement',f,pd.DataFrame(rows))
@job
def tracks():
    uid='LA-01_i';d=pd.read_csv(maps/uid/'edges.csv')
    g=max((t for _,t in d.groupby(['direction','track'])),key=len).sort_values('index')
    f,axs=make(f'Following one groove  /  {uid}   ·   {g.direction.iloc[0]}{g.track.iloc[0]}',
       'Longest available DP track. Gaps indicate missing sections. The two boundaries share a physical coordinate system.',3,1,15,11,sharex=True)
    t=g.set_index('index').reindex(range(512));x=np.arange(512)*np.median(np.diff(g.along_um)/np.diff(g['index']))
    for ax in axs:axis(ax)
    axs[0].fill_between(x,t.left_um.values,t.right_um.values,color=teal,alpha=.3)
    for c,col in [('left_um',purple),('right_um',teal)]:axs[0].plot(x,t[c],lw=1.6,color=col)
    axs[0].set_ylabel('Edges (µm)')
    for a0,k,lab,col in zip(axs[1:],['width_um','peak_depth_um'],['Width (µm)','Depth (µm)'],[blue,teal]):
        a0.plot(x,t[k],color=col,lw=1.6);a0.fill_between(x,t[k].values,0,color=col,alpha=.16);a0.set_ylabel(lab)
    axs[-1].set_xlabel('Distance along track (µm)')
    save('Q03_track',f,g)
@job
def waterfall():
    uid='LA-07_i';z=info(uid)[0];f,aa=make('A stack of transverse sections  /  '+uid,
        'Every 12th row from 48 to 456. Height is percentile-scaled for display. Vertical offsets separate the sections.',1,1,15,10)
    ax=aa[0];ax.axis('off')
    for i,y in enumerate(range(48,457,12)):
        x=np.arange(512)+(34-i)*2.1;v=(34-i)*.205
        ax.fill_between(x,v+z[y],v-.1,color=C,zorder=2*i)
        ax.plot(x,v+z[y],lw=1.65,color=cm(.09+.69*i/34),zorder=2*i+1)
        if i%6==0:ax.text(x[-1]+8,v+.42,f'row {y}',bbox=bb,fontsize=15,zorder=200)
    ax.set_xlim(-4,646)
    save('Q04_waterfall',f)
@job
def relief():
    uid='LA-08_i';z,l,m,c=info(uid)
    f,aa=make('Relief and detected support  /  '+uid,
       'Oblique rendering of the central 256 × 256 px. Height exaggerated for display. White outlines mark Consensus.',1,2,16,8)
    for ax,mask,title in zip(aa,[False,True],['Surface topography','Consensus overlay']):
        a0=z[128:384,128:384];rgb=terrain(a0)
        if mask:rgb[(c&~nd.binary_erosion(c))[128:384,128:384]]=1
        for i in range(len(a0)):
            x=np.arange(256)-i*.48;v=-i*.57
            y=v+nd.gaussian_filter1d(np.nan_to_num(a0[i],nan=.5),1)*27
            ax.fill_between(x,y,v-1,color=C,lw=0,zorder=2*i)
            from matplotlib.collections import LineCollection
            xy=np.column_stack([x,y])
            ax.add_collection(LineCollection(np.stack((xy[:-1],xy[1:]),1),colors=rgb[i,:-1],linewidths=2.6,zorder=2*i+1))
        ax.set_rasterization_zorder(512)
        ax.title.set_zorder(520)
        ax.set(xlim=(-125,258),ylim=(-150,32));ax.set_title(title);ax.axis('off')
    save('Q05_oblique',f)
@job
def synthetic():
    a0=data('simulation');g=a0[(a0.domain=='synthetic')&(a0.method=='full')&(a0.negative==0)].sort_values('iou')
    f,axs=make('Synthetic grooves  /  error anatomy',
          'Teal = true positive     •     Orange = false negative     •     Violet = false positive     •     Examples by IoU quantile',2,3,15,10.8)
    rows=[]
    for j,q in enumerate([.1,.5,.9]):
        r=g.iloc[round(q*(len(g)-1))]
        z,t,_,_=surface.synth(int(r['case']));pred=surface.segment(z)
        val=surface.score(pred,t)['iou'];assert np.isclose(val,r.iou), (val,r.iou)
        axs[j].imshow(z,cmap='viridis');axs[j].contour(t,[.5],colors='white',linewidths=1.5)
        axs[j].set_title(f'P{int(q*100)}   /   case {int(r["case"])}')
        rgb=np.ones((*t.shape,3))*.94;rgb[pred&t]=teal[:3];rgb[t&~pred]=mpl.colors.to_rgb(orange);rgb[pred&~t]=purple[:3]
        axs[j+3].imshow(rgb,interpolation='nearest');axs[j+3].set_title(f'RF6   /   IoU {val:.3f}',bbox=bb)
        rows.append(r)
    for ax in axs:ax.axis('off')
    save('Q06_errors',f,pd.DataFrame(rows))
ids=['uid','direction','track','row']
B=data('basis')
B['cost']=1/B.compression
B=B.replace([np.inf,-np.inf],np.nan).dropna(subset=['cost','nrmse','geometry'])
def nd2(d,x,y):
    z=d.sort_values([x,y]).drop_duplicates([x,y])
    return z[z[y]<z[y].cummin().shift(fill_value=np.inf)]
def desc(t):return f'{t[0]}  ·  {t[1]}{t[2]}  ·  row {t[3]}'
cases=sorted(B.groupby(ids),key=lambda kv:(-round(kv[1].iloc[0].compression*kv[1].iloc[0].k),str(kv[0])))
t,g=cases[0]
@job
def measured():
    if not src(t[0]).exists():
        print('[Q07] saved fits only: no original SUR')
        n=round(g.iloc[0].k*g.iloc[0].compression)
        x=np.arange(n)*g.iloc[0].step
        f,axs=make('Fitted cross-sections  /  '+desc(t),'Saved spline coefficients on one DP interval. No measured curve is shown. Depth increases downwards.',1,1,14,7)
        ax=axs[0];axis(ax);rows={'distance_um':x}
        candidates=g[(g.method=='spline') & (g.lam==0)].sort_values('k')
        for r,col in zip([candidates.iloc[0],candidates.iloc[len(candidates)//2],candidates.iloc[-1]],[purple,teal,orange]):
            v=np.maximum(approx.basis('spline',np.linspace(-1,1,n),int(r.k))@np.array(json.loads(r.coef)),0)
            rows['k'+str(r.k)]=v
            ax.plot(x,v,color=col,lw=2.8,label=f'k = {r.k}    NRMSE {r.nrmse:.4f}')
        ax.set_xlabel('Distance across groove (µm)');ax.set_ylabel('Fitted depth (µm)');ax.invert_yaxis()
        ax.legend(loc='lower center',bbox_to_anchor=(.5,1.02),ncol=3)
        save('Q07_fits',f,pd.DataFrame(rows));return
    import study
    z,dx,dy=surface.load(src(t[0]));row=(z if t[1]=='V' else z.T)[int(t[3])]
    ed=pd.read_csv(maps/t[0]/'edges.csv')
    r=ed[(ed.direction==t[1])&(ed.track==t[2])&(ed['index']==t[3])].iloc[0]
    step=g.iloc[0].step
    l,u=np.rint(np.array([r.left_um,r.right_um])/step+.5).astype(int)
    y=study.profile(row,l,u);x=np.arange(len(y))*step
    f,axs=make('Measured section and model residuals  /  '+desc(t),
      'Longest profile in the saved candidate table. Positive depth is measured from the fitted shoulder line.',2,1,15,10,sharex=True)
    axs[0].plot(x,y,'o-',color=K,ms=4,lw=2,label='Measured')
    rows={'x_um':x,'depth_um':y}
    for model,col in [('poly',purple),('spline',teal),('bern',orange)]:
        sub=g[g.method==model]
        if sub.empty:continue
        r=sub.sort_values(['nrmse','k']).iloc[0]
        v=np.maximum(approx.basis(model,np.linspace(-1,1,len(y)),int(r.k))@np.array(json.loads(r.coef)),0)
        if not np.isclose(approx.props(v,y)['nrmse'],r.nrmse,atol=1e-5):raise ValueError('Saved fit differs from profile')
        rows[model]=v
        axs[0].plot(x,v,lw=2.5,color=col,label=f'{model} · k={int(r.k)}')
        axs[1].plot(x,v-y,color=col,lw=2);axs[1].fill_between(x,0,v-y,color=col,alpha=.1)
    for ax in axs:axis(ax)
    axs[0].legend(loc='lower center',bbox_to_anchor=(.5,1.02),ncol=4)
    axs[0].invert_yaxis();axs[0].set_ylabel('Depth (µm)');axs[1].set_ylabel('Fit − measured (µm)');axs[1].set_xlabel('Distance across groove (µm)')
    save('Q07_measured',f,pd.DataFrame(rows))
@job
def pareto():
    f,axs=make('Empirical Pareto fronts  /  '+desc(t),
        'Both axes minimized. Each front uses the saved fits of this section only. Steps show the best error within a budget.',1,2,16,8)
    d=g.copy()
    for ax,y,lab in zip(axs,['nrmse','geometry'],['Normalized RMSE','Geometry error']):
        front=nd2(d,'cost',y)
        d['front_'+y]=d.index.isin(front.index)
        ax.scatter(d.cost,d[y],s=75,c=[blue],alpha=.29,edgecolors='none')
        ax.step(front.cost,front[y],where='post',color=teal,lw=2.7)
        ax.scatter(front.cost,front[y],s=90,c=[lime],ec=K,zorder=4)
        ax.set_title(f'{lab}   /   {len(front)} distinct frontier points')
        ax.set_xlabel('Parameter count / profile length');ax.set_ylabel(lab)
        axis(ax)
        if d[y].min()>0 and d[y].max()>4*d[y].min():ax.set_yscale('log')
    save('P01_fronts',f,d)
@job
def paths():
    d=data('moo');cols=['shape','geometry','stability','complexity']
    k,x=max(d.groupby(ids+['seed']),key=lambda z:len(z[1].drop_duplicates(cols)))
    x=x.copy();x['nondominated']=approx.front(x[cols].values)
    f,axs=make('Four objectives on one groove  /  '+desc(k),
       f'Seed {k[4]}   ·   {int(x.evals.iloc[0])} evaluations per solver   ·   saved selections only   ·   each axis scaled from best to worst',1,1,15,8.5)
    ax=axs[0];u=np.arange(4);ax.set_xticks(u,['Shape','Geometry','Sensitivity','Complexity'])
    ax.set_ylim(-.19,1.19);ax.set_xlim(-.34,3.34)
    for side in ax.spines.values():side.set_visible(False)
    ax.set_yticks([])
    lo=x[cols].min();hi=x[cols].max()
    for i,c in enumerate(cols):
        ax.plot([i,i],[0,1],color=K,lw=1.2)
        for v,y0 in [(lo[c],-.105),(hi[c],1.105)]:ax.text(i,y0,f'{v:.4f}',ha='center',va='center',bbox=bb)
    for rule,col in [('balanced',teal),('compact',purple),('constrained',orange)]:
        y=(x.loc[x.selection==rule,cols]-lo)/(hi-lo).replace(0,1)
        for row in y.to_numpy():ax.plot(u,row,color=col,alpha=.24,lw=1.4)
        ax.plot(u,y.median(),'-o',color=col,ms=9,lw=3,label=rule.capitalize()+' median')
    ax.legend(loc='lower center',bbox_to_anchor=(.5,1),ncol=3)
    save('P02_objectives',f,x)
@job
def bands():
    d=data('perturb');f,axs=make('Which boundary errors matter most?',
      'Lines show medians across specimen means. Shading spans the interquartile range. Each step is one sample.',1,2,16,8.4)
    rows=[]
    for (dl,dr),lab,col in zip([(-1,1),(1,-1),(-1,-1),(1,1)],['Expand','Contract','Shift left','Shift right'],[teal,purple,orange,blue]):
        b=d[(d.dl==dl)&(d.dr==dr)].groupby(['group','shift'])[['nrmse','geometry']].mean().reset_index()
        rows.append(b.assign(mode=lab))
        for ax,c in zip(axs,['nrmse','geometry']):
            z=b.groupby('shift')[c].quantile([.25,.5,.75]).unstack()
            ax.fill_between(z.index.to_numpy(),z[.25].values,z[.75].values,color=col,alpha=.11)
            ax.plot(z.index,z[.5],'-o',lw=2.7,color=col,label=lab)
    for ax,title in zip(axs,['Normalized RMSE','Geometry error']):
        axis(ax);ax.set_xticks(sorted(d['shift'].unique()));ax.set_xlabel('Boundary displacement (samples)');ax.set_title(title);ax.set_ylim(bottom=0)
        ax.legend(ncol=2,loc='lower center',bbox_to_anchor=(.5,1.085))
    save('P03_bands',f,pd.concat(rows))
@job
def ridges():
    d=B.groupby(ids+['method'],as_index=False).nrmse.min()
    methods=d.groupby('method').nrmse.median().sort_values().index
    f,axs=make('Approximation error across sections',
       'Best saved NRMSE per family and section. Each density has unit peak. Descriptive in-sample fits only.',1,1,14,11)
    ax=axs[0];ax.spines['left'].set_visible(False)
    z=np.log10(np.maximum(d.nrmse,1e-7));grid=np.linspace(z.min()-.2,z.max()+.2,400)
    ax.set_yticks(range(len(methods)),methods[::-1]);ax.tick_params(axis='y',length=0,pad=14)
    for j,m in enumerate(methods[::-1]):
        v=z[d.method==m].values
        h=max(.07,1.06*v.std()*len(v)**(-.2));a0=np.exp(-.5*((grid[:,None]-v)/h)**2).mean(1)
        y=j+1.25*a0/a0.max();col=cm(.12+.68*j/len(methods))
        ax.fill_between(grid,j,y,color=col,alpha=.48);ax.plot(grid,y,color=col,lw=2)
        q=np.median(v);ax.scatter(q,np.interp(q,grid,y),s=54,c=[col],ec=K,zorder=5)
        ax.text(grid.max()+.15,j+.25,f'{np.median(d.loc[d.method==m,"nrmse"]):.4f}',bbox=bb,va='center',fontsize=15)
    ticks=np.arange(np.ceil(grid.min()),np.floor(grid.max())+1)
    ax.set_xticks(ticks,[f'{10.**x:g}' for x in ticks]);ax.set_xlim(grid.min(),grid.max()+.65);ax.set_xlabel('Normalized RMSE  /  log scale                                      Median')
    save('P04_ridges',f,d)
@job
def joint():
    e=data('simulation');e=e[(e.negative==0)&(e.domain=='synthetic')]
    f,axs=make('The same synthetic cases under two decision rules',
        'Each dot is one nonempty reference mask. The diagonal marks equal IoU. Color encodes groove depth in simulation units.',1,2,16,8)
    w=e.pivot(index='case',columns='method',values='iou')[['otsu','strict','full']].dropna()
    w=w.join(e.groupby('case').depth.first())
    for ax,m in zip(axs,['otsu','strict']):
        axis(ax);ax.plot([0,1],[0,1],'--',color=K,lw=1.4)
        sc=ax.scatter(w[m],w.full,c=np.log2(w.depth),cmap='viridis',s=49,alpha=.73,edgecolors=K,linewidths=.35)
        ax.set(xlim=(-.035,1.035),ylim=(-.035,1.035),xlabel=m.capitalize()+'  /  IoU',ylabel='Full RF6  /  IoU')
        ax.set_aspect('equal')
        ax.set_title(f'RF6 higher on {(w.full>w[m]).sum()} of {len(w)} cases')
    cb=f.colorbar(sc,ax=list(axs),shrink=.75);cb.set_label('Depth (log₂ units)')
    save('P05_paired',f,w.reset_index())
def explorer():
    cols=['method','k','lam','cost','nrmse','geometry','stability','depth_error','area_error']
    tables={desc(t):json.loads(d[cols].to_json(orient='records',double_precision=14)) for t,d in cases}
    text="""<!doctype html><meta charset=utf-8><title>ReliefForge | Pareto explorer</title>
<style>body{background:#faf8f2;color:#132321;font:18px system-ui;margin:3% auto;padding:0 3%;max-width:1180px}select,button{font:inherit;padding:7px;background:white;border:1px solid #bacdc7;border-radius:6px;margin:6px}svg{width:100%;background:#fffefa;border:1px solid #deddd5}circle{cursor:pointer}circle:hover{stroke:#111;stroke-width:3}#result{padding:16px;background:#dceedf;font-weight:600}small{color:#246759}h1{margin-bottom:5px}</style>
<small>RELIEFFORGE &nbsp; / &nbsp; SAVED FITS</small><h1>Explore the trade-offs</h1>
<p>Both objectives are minimized. Green points form the empirical Pareto front within one section. Select any point to inspect its fit.</p>
<div>Section <select id="sample"></select> <button id="next">Next section →</button></div>
<div>Horizontal <select id="xx"></select> Vertical <select id="yy"></select> <label><input id="filter" type="checkbox"> Depth and area errors ≤ 0.10</label></div>
<p id="info"></p><svg viewBox="0 0 1100 525" id="chart"></svg><div id="result"></div>
<p>Cost = parameter count divided by sample count. Roughness = normalized mean absolute second difference. Geometry = mean relative depth and area errors. Coincident points may represent several fits.</p>
<script>
const data=DATASET, el=id=>document.getElementById(id),keys=Object.keys(data),labels={cost:'Cost',nrmse:'NRMSE',geometry:'Geometry',stability:'Roughness',depth_error:'Depth error',area_error:'Area error'};
keys.forEach(k=>el('sample').add(new Option(k,k)));
for(let id of ['xx','yy'])Object.keys(labels).forEach(k=>el(id).add(new Option(labels[k],k)));
el('yy').value='nrmse';
function draw(){
 const x=el('xx').value,y=el('yy').value,all=data[el('sample').value],svg=el('chart');
 svg.replaceChildren();el('result').textContent='';
 if(x===y){el('info').textContent='Select different objectives.';return}
 const a=all.filter(r=>Number.isFinite(r[x])&&Number.isFinite(r[y])&&(!el('filter').checked||Math.max(r.depth_error,r.area_error)<=.10));
 if(!a.length){el('info').textContent='No feasible fits.';return}
 const best=a.filter(r=>!a.some(s=>s[x]<=r[x]&&s[y]<=r[y]&&(s[x]<r[x]||s[y]<r[y]))).sort((a,b)=>a[x]-b[x]);
 el('info').textContent=a.length+' of '+all.length+' fits displayed   •   '+best.length+' nondominated fits';
 const X=Math.max(1e-12,...a.map(r=>r[x]))*1.03,Y=Math.max(1e-12,...a.map(r=>r[y]))*1.03;
 const u=v=>114+v/X*928,v=q=>445-q/Y*405;
 function add(tag,attrs,t=''){let e=document.createElementNS('http://www.w3.org/2000/svg',tag);for(let k in attrs)e.setAttribute(k,attrs[k]);e.textContent=t;svg.append(e);return e}
 const fmt=x=>x==null?'—':Number(x.toPrecision(4)).toString();
 for(let i=0;i<6;i++){let p=X*i/5,q=Y*i/5;
 add('path',{d:'M'+u(p)+' 40 V445 M114 '+v(q)+' H1042',stroke:'#d6dfd8',fill:'none'});
 add('text',{x:u(p),y:474,'text-anchor':'middle'},fmt(p));add('text',{x:102,y:v(q)+6,'text-anchor':'end'},fmt(q))}
 add('text',{x:560,y:510,'text-anchor':'middle'},labels[x]+' ↓');add('text',{x:110,y:24},labels[y]+' ↓');
 add('path',{d:best.map((r,i)=>i?'H'+u(r[x])+' V'+v(r[y]):'M'+u(r[x])+' '+v(r[y])).join(' '),fill:'none',stroke:'#148575','stroke-width':3});
 function select(r){el('result').textContent=r.method+'  /  k = '+r.k+'  /  λ = '+r.lam+'  •  '+Object.keys(labels).map(k=>labels[k]+' '+fmt(r[k])).join('   ·   ')}
 for(const r of [...a.filter(r=>!best.includes(r)),...best]){
 let b=best.includes(r),e=add('circle',{cx:u(r[x]),cy:v(r[y]),r:b?8:6,fill:b?'#a7d943':'#51478c',opacity:b?1:.66,stroke:'#222'});
 e.onclick=()=>select(r);e.onmouseenter=()=>select(r)}
 select(best[0])
}
document.querySelectorAll('select,input').forEach(e=>e.onchange=draw);el('next').onclick=()=>{el('sample').selectedIndex=(el('sample').selectedIndex+1)%keys.length;draw()};draw()
</script>"""
    (P/'Explore.html').write_text(text.replace('DATASET',json.dumps(tables,allow_nan=False).replace('<','\\u003c')))
explorer()
for folder,kind in [(Q,'Q'),(P,'P')]:
    books[folder].close()
    items=[x for x in index if x[0].startswith(kind)]
    pd.DataFrame(items,columns=['id','title','checked_labels']).to_csv(folder/'CONTENTS.csv',index=False)
    (folder/'SOURCE.txt').write_text(f'RF6 {a.run}\n{run}\n{maps}\n'+str(errors))
    shutil.copyfile(__file__,folder/'rf_gallery.py')
    page='<meta charset=utf-8><title>ReliefForge</title><style>body{font:20px system-ui;background:#faf8f2;margin:3%}img{width:100%;max-width:1500px}a{color:#17665a}</style><h1>ReliefForge · '+html.escape(a.run)+'</h1><a href="Atlas.pdf">All figures (PDF)</a>'
    if folder==P:page+=' &nbsp; <a href="Explore.html">Interactive Pareto explorer</a>'
    for n,title,_ in items:page+=f'<h3>{n}</h3><a href="PDF/{n}.pdf"><img loading="lazy" src="PNG/{n}.png"></a>'
    (folder/'index.html').write_text(page)
    (folder.parent/'LATEST.txt').write_text(stamp+'\n')
print('Saved:',len(index),'Errors:',errors)
if errors:sys.exit(1)
