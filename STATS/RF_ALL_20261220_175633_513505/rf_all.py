"""Read-only aggregation. Python 3.10+, pandas, numpy."""
import sys,hashlib,html,shutil,itertools
from datetime import datetime
from pathlib import Path
import pandas as pd
import numpy as np
root=Path(sys.argv[1] if len(sys.argv)>1 else '/home/tahiti/ReliefForge').resolve()
run=root/'ReliefForge_6_0/work/full'
if not (run/'STATS').exists(): raise SystemExit('Missing '+str(run))
out=root/'STATS'/datetime.now().strftime('RF_ALL_%Y%m%d_%H%M%S_%f')
out.mkdir(parents=True)
pages=[]; inventory=[]; warnings=[]; long=[]
def put(name,d,show=0):
    d.to_csv(out/(name+'.csv'),index=False)
    if show: print('\n',name,'\n',d.head(show).round(5).to_string(index=False),flush=True)
    pages.append('<details><summary>'+html.escape(name)+f' ({len(d)})</summary>'+d.round(6).to_html(index=False,na_rep='—')+'</details>')
def load(p):
    d=pd.read_csv(p,low_memory=False)
    inventory.append(dict(path=str(p.relative_to(root)),rows=len(d),sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
    return d
def agg(name,d,keys,metrics,unit=None):
    k=keys.split(); ms=[c for c in metrics.split() if c in d and c not in k]
    if not ms: raise ValueError('no metrics')
    a=d.copy()
    for c in ms:
        a[c]=pd.to_numeric(a[c],errors='raise').replace([np.inf,-np.inf],np.nan)
    def group(df,cols): return df.groupby(cols,dropna=False,observed=True)
    raw=group(a,k)
    b=group(a,k+[unit])[ms].mean().reset_index() if unit else a
    g=group(b,k)
    mean=g[ms].mean()
    result=pd.concat([raw.size().rename('rows'),g.size().rename('units'),mean],axis=1).reset_index()
    put(name,result)
    for c in ms:
        z=pd.concat([raw.size().rename('rows'),raw[c].count().rename('valid_rows'),g[c].count().rename('valid_units'),mean[c].rename('mean'),g[c].std().rename('sd'),g[c].median().rename('median')],axis=1).reset_index()
        z['stratum']=z[k].astype(str).agg(' | '.join,axis=1)
        long.append(z.drop(columns=k).assign(block=name,dimensions=keys,metric=c,unit=unit or 'row'))
def pixel(d):
    d=d.copy()
    pos=d.recall.notna()
    if d.loc[pos,'iou'].isna().any(): raise ValueError('undefined positive IoU')
    d['iou_pos']=d.iou.where(pos)
    d['dice_pos']=d.dice.where(pos)
    d['fp_empty']=d.fpr.gt(0).astype(float).where(~pos & d.fpr.notna())
    return d
pix='iou_pos dice_pos recall fp_empty fpr iou dice precision mcc balanced_accuracy boundary_f1 hd95_px assd_px'
fit='usable mae rmse nrmse maxae depth_error area_error geometry r2 spectral stability compression width_ae_px'
spec={
'maps':('domain unit method','valid foreground components disagreement seconds',None),
'rgb':('domain','foreground',None),'pair_screen':('domain','screen corr control early union agreement guided',None),
'vision':('split','fraction',None),'defects':('split method',pix,None),
'simulation':('domain method',pix,None),'holdout_synthetic':('method',pix,None),
'stress':('domain stress level',pix,None),'sweep':('domain factor radius',pix,None),
'transfer':('domain scheme',pix,'group'),'reference':('domain method','mae inside_mae',None),
'propagation':('domain method fit',fit,None),'conditional_real':('method fit',fit,'group'),
'basis':('method k lam',fit,'group'),'learned_basis':('method',fit,'group'),
'ablation':('variant',fit,'group'),'perturb':('shift','drift '+fit,'group'),
'moo':('method selection','evals hv_fraction igd_plus feasible first_feasible shape geometry stability complexity','group'),
'uncertainty':('method','residual sd joint_coverage avg_width','group'),
'calibration':('method','simultaneous width q','group'),
'scaling':('n','seconds mp_s process_peak_mb repeat_equal',None)}
def sections(d):
    if d.duplicated(['id','reader','method']).any(): raise ValueError('duplicate section')
    put('Ti_status',d.groupby(['reader','status']).id.nunique().reset_index())
    a=[]
    for m in sorted(set(d.method)-{'consensus'}):
        for c in 'interval_iou within5 edge_mae_um width_ae_um'.split():
            s=d[d.method.isin(['consensus',m])].pivot(index=['group','id','reader'],columns='method',values=c).dropna()
            if 'consensus' not in s: raise ValueError('Consensus missing')
            b=s.groupby(level=0).mean()
            x=(b.consensus-b[m]).to_numpy(); n=len(x)
            if not 0<n<=20: raise ValueError('unexpected n '+str(n))
            v=np.array([0.])
            for t in x: v=np.r_[v+t,v-t]
            lo,hi=np.quantile(np.random.default_rng(42).choice(x,(50000,n)).mean(1),[.025,.975])
            a.append(dict(control=m,metric=c,sections=s.index.get_level_values('id').nunique(),groups=n,consensus=b.consensus.mean(),baseline=b[m].mean(),delta=x.mean(),lo=lo,hi=hi,p=(abs(v)>=abs(x.sum())-1e-10).mean()))
    t=pd.DataFrame(a).sort_values('p')
    t['holm']=(t.p*np.arange(len(t),0,-1)).cummax().clip(upper=1)
    put('Ti_consensus_paired',t,4)
def neural(d):
    methods='unet attention UnetPlusPlus FPN DeepLabV3Plus segformer0 segformer2 convnext dinov2 dinov3'.split()
    key=['task','method','seed','uid','channel']
    if d.duplicated(key).any() or d[key].isna().any().any(): raise ValueError('duplicate or null keys')
    if set(d.task)!= {'synthetic','vision'}: raise ValueError('tasks')
    for task,n,ch in [('synthetic',64,[0]),('vision',49,[0,1])]:
        x=d[d.task==task]
        ids=set(x.uid)
        if len(ids)!=n or set(map(tuple,x[key[1:]].values))!=set(itertools.product(methods,range(3),ids,ch)): raise ValueError(task+' incomplete grid')
        if x.recall.isna().groupby([x.uid,x.channel]).nunique().max()!=1: raise ValueError('inconsistent reference')
    d=pixel(d)
    d['label']=np.where(d.task=='synthetic','groove',np.where(d.channel==0,'burr','scratch'))
    put('E06_counts',d.groupby(['task','method','seed','label'])[pix.split()[:9]].count().reset_index())
    agg('E06_by_seed',d,'task label method seed',pix)
    agg('E06_by_class',d,'task label method',pix,'seed')
    agg('E06_pooled',d,'task method',pix,'seed')
    a=d.groupby(['task','method','seed','label'])[['iou_pos','dice_pos','recall','fp_empty','fpr']].mean()
    b=a.groupby(level=[0,1,2]).mean()
    g=b.groupby(level=[0,1])
    put('E06_macro',g.mean().join(g.std().add_suffix('_sd')).reset_index().sort_values(['task','iou_pos'],ascending=[True,False]),20)
paths=sorted((run/'STATS').glob('*.csv'))+sorted((run/'SECTIONS').glob('*.csv'))+[run/'coverage.csv']
seen=set()
for p in paths:
    name=p.stem
    try:
        d=load(p);seen.add(name)
        if name in spec:
            k,m,u=spec[name]
            if name=='uncertainty':
                import json
                m='joint_coverage avg_width'
                for col in ['sd','residual']:
                    v=pd.DataFrame(d[col].map(json.loads).tolist())
                    for j in v:
                        d[col+str(j+1)]=v[j]
                        m+=' '+col+str(j+1)
            if name=='maps':
                d['domain']=np.select([d.uid.str.startswith('LA-'),d.uid.str.startswith('SE-'),d.file.str.contains('micro',case=False)],['LA','SE','MicroTopo'],default='other')
            if name in ['rgb','pair_screen']: d['domain']='MicroTopo'
            if m==pix: d=pixel(d)
            agg(name,d,k,m,u)
            if name=='simulation': agg('simulation_shape',d,'domain shape method',pix)
        elif name=='neural': neural(d)
        elif name=='sections': sections(d)
        elif name=='readers': put('Ti_readers',d)
        elif name=='summary': put('Ti_1D',d,17)
        elif name=='coverage': put('coverage_source',d)
        elif name in ['paired','readers','failures','hash_groups','conditional_summary','neural_summary'] or name.startswith('paper_'): pass
        else: warnings.append('Inventory only '+str(p))
    except Exception as e: warnings.append(str(p)+' '+repr(e))
for k in sorted((set(spec)|{'neural','summary','sections'})-seen): warnings.append('Missing '+k)
put('sources',pd.DataFrame(inventory))

# Historical runs: inventory only, no double counting or mixing protocol versions.
history=[]
for pat in ['ReliefForge_*/work/*/results/*.csv','ReliefForge_Seg/work/*/summary*.csv','ReliefForge_5_0/STATS/*.csv','STATS/RFSEG2_*/*.csv','STATS/SEG_AUDIT_*/*.csv','experiments_adaptive_v2/**/metrics*.csv','AUTO_V48/**/summary*.csv','**/STATS/all_runs.csv']:
    for p in root.glob(pat):
        if p.is_file(): history.append(str(p.relative_to(root)))
for j,h in enumerate(sorted(set(history))):
    f=root/h
    try:
        cols=pd.read_csv(f,nrows=0).columns
        keys=[c for c in 'stage task dataset target subset split mode part reader method model'.split() if c in cols]
        ms=[c for c in 'mae_um geometry_error mae_fixed_um mae_union_um mae_norm_um abs_depth_um abs_area_um2 interval_iou edge_mae_um width_ae_um iou dice recall fpr'.split() if c in cols]
        if keys and ms:
            unit=next((c for c in ['specimen','group'] if c in cols),None)
            v=pd.read_csv(f,usecols=keys+ms+([unit] if unit else []),low_memory=False)
            agg('archive_'+str(j),v, ' '.join(keys),' '.join(ms),unit)
    except Exception as e: warnings.append(h+' '+repr(e))
if long: pd.concat(long,ignore_index=True).to_csv(out/'ALL_METRICS.csv',index=False)
put('historical_index',pd.DataFrame({'source':sorted(set(history))}).reset_index())
notes="""RF6 · Сводка по сохранённым результатам. Ti_1D — исходная сводка сечений A/B.
Ti_consensus_paired — поисковое сравнение на общих наблюдениях, разность Consensus минус контроль, одинаковый вес образцов, бутстрэп 95%, точный знаковый перестановочный тест, Holm по таблице. Границы и ширина условны.
E06_macro — сначала средние по изображениям в классе, затем по доступным классам, затем по seed. SD между seed. E06_pooled — исходное объединение каналов внутри seed.
iou_pos и dice_pos — только непустая эталонная маска. fp_empty — доля пустых эталонов с хотя бы одним ложным пикселем. fpr — пиксельная. Пустая ячейка означает отсутствие оценки. MCC и precision условны при пропусках.
ALL_METRICS.csv — среднее, SD и медиана по указанным единицам, с числом валидных строк и единиц. SD строк не является доверительным интервалом.
maps, rgb, pair_screen и vision описывают данные. transfer — инъекции. defects — объединение классов. conditional_real — условные алгоритмические цели. Профили, 1D и 2D не объединяются.
coverage_source — исходный журнал, может предшествовать E06. Исторические версии перечислены отдельно. Производные сводки, списки хешей и выборка ошибок повторно не учитываются."""
print('\n',notes,'\n',*warnings,sep='\n')
(out/'README.txt').write_text(notes+'\n'+'\n'.join(warnings))
(out/'index.html').write_text('<meta charset=utf-8><title>ReliefForge</title><style>body{background:#faf8f2;font:16px system-ui;margin:3%}details{overflow:auto;margin:10px;padding:10px;background:white}summary{cursor:pointer;color:#147973;font-weight:bold}td,th{padding:6px;border:0;border-bottom:1px solid #ddd}pre{white-space:pre-wrap}</style><h1>ReliefForge 6.0</h1><pre>'+html.escape(notes+'\n'+'\n'.join(warnings))+'</pre>'+''.join(pages))
shutil.copy2(__file__,out/'rf_all.py')
print('Warnings:',len(warnings),'\n',out/'index.html',flush=True)
print(shutil.make_archive(str(out),'zip',out))
