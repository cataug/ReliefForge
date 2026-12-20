#!/usr/bin/env python3
"""ReliefForge: descriptive statistics, per source. Never merges repeated reports."""
import os,sys,sqlite3,gzip,json,csv,hashlib,html,shutil,re,traceback
from pathlib import Path
from datetime import datetime
import numpy as np
import pandas as pd
root=Path(sys.argv[1] if len(sys.argv)>1 else '/home/tahiti/ReliefForge').resolve()
if not root.is_dir(): sys.exit('Missing project root')
final=root/'STATS/FINAL'
dest=final/datetime.now().strftime('run_%Y%m%d_%H%M%S_%f')
dest.mkdir(parents=True)
print('OUTPUT',dest,flush=True)
def rf6(run,out):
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

    if long: pd.concat(long,ignore_index=True).to_csv(out/'ALL_METRICS.csv',index=False)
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
    return warnings
expected='ReliefForgeBench_v2_5313536702 ReliefForgeBench_v2_a248341f43 experiments_adaptive_v2 PILOT PARETO_V3 ReliefForge_4_5 ReliefForge_4_6 TEST_V47 AUTO_V48 ReliefForge_5_0 ReliefForge_Seg RFSeg2 ReliefForge_6_0 RESCUE QUALITATIVE STATS'.split()
skip={'FINAL','__pycache__','node_modules','site-packages','venv','wandb-media'}
dims='stage experiment block task dataset domain split subset target protocol mode part method model architecture backbone algorithm solver family variant selection basis k rank lam fit scheme channel label reader seed fold status unit units negative direction stress level shift factor radius'.split()
exclude=set('index id uid case row col step epoch iteration batch pid key profile_id map_id track n seed fold x y dx dy width_px angle code'.split())
metric=re.compile(r'mae|mse|rmse|error|iou|dice|precision|recall|fpr|f1|auc|loss|corr|skill|stability|coverage|feasible|geometry|accuracy|mcc|specificity|drift|width|depth|sensitivity|compression|within|hypervolume|igd|hv_|^ap$|r2|spectral|detected|quality|score|disagreement|flat|ratio|runtime|seconds|foreground|usable|residual|(^|_)ae(_|$)',re.I)
files=[]; errors=[]; counts={}; preview={}; hashes={}; outputs=[]
fields='version source table sha256 role strata unit rows metric valid_rows valid_units mean sd median min max'.split()
fh=(dest/'ALL_METRICS.csv').open('w',newline='')
wr=csv.DictWriter(fh,fieldnames=fields);wr.writeheader()
def issue(src,msg):
    errors.append({'source':str(src),'issue':str(msg)[:500]})
def tables(p):
    name=p.name.lower().removesuffix('.gz')
    op=gzip.open if p.suffix.lower()=='.gz' else open
    if name.endswith(('.csv','.tsv','.txt','.log')):
        if name.endswith(('.txt','.log')):
            with op(p,'rt',errors='replace') as f:
                vals={}
                for line in f:
                    q=re.fullmatch(r'\s*([\w .%/-]{1,70})\s*[:=]\s*([-+\d.eE]+)\s*%?\s*',line)
                    if q:vals.setdefault(q[1],[]).append(float(q[2]))
                if vals:yield 'text_fields',pd.DataFrame({k:pd.Series(v) for k,v in vals.items()})
            return
        with op(p,'rt',encoding='utf-8-sig') as f:header=f.readline()
        sep='\t' if name.endswith('.tsv') else max([',',';','\t'],key=header.count)
        yield 'data',pd.read_csv(p,sep=sep,low_memory=False)
    elif name.endswith(('.jsonl','.ndjson')):yield 'data',pd.read_json(p,lines=True)
    elif name.endswith('.json'):
        with op(p,'rt') as f:x=json.load(f)
        def walk(v,k):
            if isinstance(v,dict):
                a=pd.json_normalize(v,sep='.')
                yield k,a
                for c in a:
                    z=a[c].iloc[0]
                    if isinstance(z,list) and z and isinstance(z[0],dict):yield from walk(z,k+'.'+c)
            elif isinstance(v,list) and v and isinstance(v[0],dict):yield k,pd.json_normalize(v,sep='.')
        yield from walk(x,'data')
    elif name.endswith(('.db','.sqlite','.sqlite3')):
        con=sqlite3.connect(p.resolve().as_uri()+'?mode=ro',uri=True)
        try:
            for (t,) in con.execute("select name from sqlite_master where type='table' and name not like 'sqlite_%'"):
                qt='"'+t.replace('"','""')+'"'
                cols=['"'+r[1].replace('"','""')+'"' for r in con.execute('pragma table_info('+qt+')') if 'BLOB' not in r[2].upper()]
                if cols:yield t,pd.read_sql_query('select '+','.join(cols)+' from '+qt,con)
        finally:con.close()
    elif name.endswith('.parquet'):yield 'data',pd.read_parquet(p)
    elif name.endswith('.xlsx'):yield from pd.read_excel(p,sheet_name=None).items()
    elif name.endswith('.npz'):
        with np.load(p,allow_pickle=False) as z:
            for k in z.files:
                if metric.search(k):
                    a=z[k]
                    if a.ndim<=1 and a.dtype.kind in 'biuf':yield k,pd.DataFrame({k:a.reshape(-1)})
def summarize(v,src,t,d,h,role):
    if d.empty:return 0
    d.columns=[str(c) for c in d.columns]
    simple={c.lower():c for c in d if '.' not in c}
    keys=[simple[c] for c in dims if c in simple and not isinstance(d[simple[c]].iloc[0],(dict,list))]
    unit=next((simple[c] for c in ['specimen','specimen_id','group','group_id'] if c in simple and d[simple[c]].notna().all()),None)
    ms={}
    for c in d:
        l=c.lower().split('.')[-1]
        if c in keys or c==unit or l in exclude or l.startswith('unnamed') or not metric.search(c):continue
        s=pd.to_numeric(d[c],errors='coerce').replace([np.inf,-np.inf],np.nan)
        if s.notna().any():ms[c]=s.astype(float)
    if not ms:return 0
    if len(d)==1:
        strata=json.dumps({c:str(d[c].iat[0]) for c in keys},ensure_ascii=False)
        for c,series in ms.items():
            val=series.iat[0]
            r=[v,src,t,h,role,strata,unit or 'row',1,c,1,1,val,'',val,val,val]
            wr.writerow(dict(zip(fields,r)))
            if len(preview[v])<24:preview[v].append([src,strata,c,1,round(val,6)])
        return len(ms)
    a=pd.DataFrame(ms)
    for c in keys+([unit] if unit else []):a[c]=d[c].astype(str)
    groups=a.groupby(keys,dropna=False,sort=False) if keys else [((),a)]
    n=0
    for vals,g in groups:
        if not isinstance(vals,tuple):vals=(vals,)
        strata=json.dumps(dict(zip(keys,vals)),ensure_ascii=False)
        b=g.groupby(unit)[list(ms)].mean() if unit else g[list(ms)]
        stats=[g[list(ms)].count(),b.count(),b.mean(),b.std(),b.median(),b.min(),b.max()]
        for c in ms:
            r=[v,src,t,h,role,strata,unit or 'row',len(g),c]+[s[c] if pd.notna(s[c]) else '' for s in stats]
            wr.writerow(dict(zip(fields,r)));n+=1
            if len(preview[v])<24:preview[v].append([src,strata,c,r[10],round(r[11],6) if r[11]!='' else ''])
    return n
def scan(v,base):
    print('[SCAN]',v,flush=True)
    preview[v]=[]
    rec=counts[v]=dict(version=v,files=0,scored_sources=0,metric_rows=0,errors=0,duplicates=0,other=0)
    if not base.is_dir():rec['status']='MISSING';return
    for folder,dirs,names in os.walk(base,onerror=lambda e:issue(v,e)):
        dirs[:]=sorted(q for q in dirs if not q.startswith('.') and q not in skip and not (base.name=='STATS' and q.startswith('RF_ALL_')))

        current = Path(folder)

        if v == "ReliefForge_5_0" and (base / "STATS/all_runs.csv").is_file():
            if current == base:
                dirs[:] = [
                    q for q in dirs
                    if q.lower() in ("stats", "data", "results", "reports")
                ]

        if v == "ReliefForge_6_0" and (base / "work/full/STATS").exists():
            dirs[:] = [
                q for q in dirs
                if q.lower() not in (
                    "cache", "models", "vision", "rgb",
                    "fusion", "gpu_rescue", "cpu_runner",
                    "figures", "masks"
                )
            ]

        if v == "ReliefForge_Seg":
            dirs[:] = [
                q for q in dirs
                if q.lower() not in ("items", "checkpoints")
            ]

        for name in sorted(names):

            p=Path(folder)/name
            if name.startswith('.') or p.is_symlink():continue
            if not name.lower().removesuffix('.gz').endswith(('.csv','.tsv','.json','.jsonl','.ndjson','.sqlite','.db','.sqlite3','.txt','.log','.parquet','.xlsx','.npz')):
                rec['other']+=1;continue
            src=str(p.relative_to(root));rec['files']+=1
            if rec['files']%500==0:print(' ',v,rec['files'],flush=True)
            role='summary' if re.search('summary|report|paired|paper_|aggregate|diagnostic',src,re.I) else 'table'
            if '/CACHE/' in src or '/items/' in src:role='shard'
            info=dict(version=v,source=src,role=role,rows=0,metrics=0,status='NO_METRICS')
            files.append(info)
            try:
                if p.suffix.lower()=='.npz' and not metric.search(p.stem) and any('/'+s+'/' in src for s in ['VISION','RGB','FUSION']):info['status']='INPUT';continue
                sha=hashlib.sha256()
                with p.open('rb') as f:
                    for part in iter(lambda:f.read(1048576),b''):sha.update(part)
                h=info['sha256']=sha.hexdigest()
                if h in hashes:
                    info['same_bytes_as']=hashes[h];rec['duplicates']+=1
                else:hashes[h]=src
                if p.stat().st_size > 1000000:
                    print("[TABLE]", src, round(p.stat().st_size/1048576,1), "MiB", flush=True)
                for t,d in tables(p):
                    info['rows']+=len(d)
                    n=summarize(v,src,t,d,h,role)
                    info['metrics']+=n;rec['metric_rows']+=n
                if info['metrics']:info['status']='OK';rec['scored_sources']+=1
            except Exception as e:
                info['status']='ERROR';issue(src,repr(e));rec['errors']+=1
    rec['status']='CHECK' if rec['errors'] else 'PARSED' if rec['scored_sources'] else 'NO_METRICS'
for pattern in ('ReliefForgeBench_v2_5*','ReliefForgeBench_v2_a*'):
    if any(p.is_dir() for p in root.glob(pattern)):expected=[k for k in expected if not k.startswith(pattern[:-1])]
for v in sorted(set(expected)|{p.name for p in root.iterdir() if p.is_dir() and not p.name.startswith('.') and p.name not in skip and p.name not in ['MicroTopo','Ti6Al4V','VISION']}):
    scan(v,root/v)
fh.close()
# Compact subset for direct inspection. Keep every seed and stratum separate.
with (dest/'ALL_METRICS.csv').open() as inp,(dest/'SUMMARY.csv').open('w',newline='') as fp:
    w=csv.DictWriter(fp,fieldnames=fields);w.writeheader()
    for r in csv.DictReader(inp):
        if r['role']=='summary' or (r['role']=='table' and r['rows']!='1' and re.search(r'/(stats|results|sections)/',r['source'],re.I)):
            w.writerow(r)
run=root/'ReliefForge_6_0/work/full'
if (run/'STATS').exists():
    try:
        for w in rf6(run,dest/'RF6'):issue('RF6',w)
    except Exception:issue('RF6',traceback.format_exc()[-490:])
else:issue('RF6','work/full not found')
cov=pd.DataFrame(counts.values())
cov.to_csv(dest/'COVERAGE.csv',index=False)
pd.DataFrame(files).to_csv(dest/'FILES.csv',index=False)
pd.DataFrame(errors,columns=['source','issue']).to_csv(dest/'ERRORS.csv',index=False)
print(cov.to_string(index=False))
note="""Описательная сводка. Каждая таблица и версия сохранены отдельно. ALL_METRICS содержит статистики по распознанным числовым метрикам. Для specimen/group сначала взято среднее внутри группы, иначе единица — строка. Для исходных сводок это статистика опубликованных значений. Не складывать таблицы и фрагменты, повторные экспорты и одинаковые хеши. Дубликаты помечены в FILES. PARSED означает, что найдены метрики, и не гарантирует завершение всех задач. NO_METRICS требует проверки. SUMMARY — выборка отчётов и групп из STATS, results и sections. Сырые наборы данных, веса, изображения и архивы не разбираются. Текстовые логи читаются только в формате ключ=число. Подробный анализ RF6 находится отдельно. Предпросмотр показывает первые 24 строки на папку."""
(dest/'README.txt').write_text(note)
page='<meta charset=utf-8><title>ReliefForge FINAL</title><style>body{background:#faf8f2;font:16px system-ui;margin:3%}details{overflow:auto;background:white;margin:10px;padding:12px}summary{cursor:pointer;color:#147973;font-weight:bold}td,th{padding:5px;border:0;border-bottom:1px solid #ddd}</style><h1>ReliefForge · FINAL</h1><p>'+note+'</p>'+cov.to_html(index=False)
for f in ['SUMMARY.csv','ALL_METRICS.csv','FILES.csv','ERRORS.csv','RF6/index.html']:
    if (dest/f).exists():page+=f'<a href="{f}">{f}</a> &nbsp; '
for v,x in preview.items():
    if x:page+='<details><summary>'+html.escape(v)+'</summary>'+pd.DataFrame(x,columns=['Source','Group','Metric','N','Mean']).to_html(index=False)+'</details>'
(dest/'index.html').write_text(page)
if Path(__file__).resolve()!= (dest/'rf_final.py').resolve():shutil.copyfile(__file__,dest/'rf_final.py')
archive=shutil.make_archive(str(dest),'zip',dest)
(final/'LATEST.txt').write_text(dest.name+'\n')
(final/'index.html').write_text('<meta charset=utf-8><meta http-equiv="refresh" content="0;url='+dest.name+'/index.html"><a href="'+dest.name+'/index.html">Open</a>')
print('Issues:',len(errors),'\n',dest/'index.html','\n',archive)
