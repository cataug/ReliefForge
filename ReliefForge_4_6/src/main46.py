"""ReliefForge 4.6. Source-constrained Pareto selection for Ti6Al4V V1."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
from contextlib import contextmanager
import argparse, fcntl, json, os, shutil, subprocess, sys, time, zipfile
ROOT=Path(__file__).resolve().parents[1]
ENGINE=ROOT/"engine45"
sys.path.insert(0,str(ENGINE/"src"))
import core as g, inputdata as io, verify, gates, runner
import metrology as mt, jobs46 as js, report46 as rp, audit46
VERSION="4.6.0"
DEFAULT_OUT=ROOT/"work"/"run01"
PILOT=gates.PILOT

def log_entry(out,r):
    path=out/"jobs.jsonl"
    before=path.read_text(encoding="utf-8") if path.exists() else ""
    g.write(path,before+json.dumps(g.pack(r),allow_nan=False)+"\n")

def dispatch(tasks,a,out,emp):
    def done(name,fn):
        try:
            r=fn()
        except Exception as exc:
            log_entry(out,dict(name=name,status="failed",error=str(exc)))
            raise
        log_entry(out,r)
        g.log("MC",name,r["status"],round(r.get("seconds",0.),2),"s",r.get("peak_MiB","-"),"MiB")
    if a.jobs==1:
        for name,job in tasks.items():
            done(name,lambda:js.run_one(job,out,a.eps,emp,a.timeout))
    else:
        with ProcessPoolExecutor(max_workers=a.jobs) as ex:
            futures={ex.submit(js.run_one,j,out,a.eps,emp,a.timeout):n for n,j in tasks.items()}
            for f in as_completed(futures):
                done(futures[f],f.result)
    g.require(all(js.good(out,n) for n in tasks),"Incomplete map jobs")

def provenance(base):
    g.log("Checking the RF45 source exports, old candidate grid and summary tables")
    g.require((base/"FILES.sha256").is_file(),"Expected 4.5 results/ with FILES.sha256, or omit --from45")
    replay=verify.replay(base)
    meta=g.read(base/"runtime.json")
    reg,_,_,names=io.metadata()
    g.require(meta["version"].startswith("4.5.") and
              meta["source_sha256"]=={k:reg[k]["sha256"] for k in names},"Prior map inventory differs")
    for p in runner.suite():
        if p.startswith("src/") and p!="src/runner.py":
            g.require(meta["reference_hashes"].get(p)==g.sha(ENGINE/p),"Changed 4.5 numerical code "+p)
    for sub in ("annotations","reference"):
        for p in (ENGINE/sub).glob("*"):
            if p.is_file():
                g.require(meta["reference_hashes"].get(p.relative_to(ENGINE).as_posix())==g.sha(p),
                          "Changed labels or reference table "+str(p))
    return dict(checks=replay,files_sha256=g.sha(base/"FILES.sha256"),
                engine_environment=meta["env"],prior_evaluation_sha=meta["reference_hashes"]["src/evaluation.py"],
                engine_drift=g.read(base/"summary.json")["frozen_controls"].get("control44_drift",None))

def scores_pilot(out,ps,base,names):
    data=[js.load(out,k) for k in names]
    rows=[r for d in data for r in d["decisions"]]
    result=rp.legacy(base)
    # Downstream evaluation is kept outside the single-source selection routine.
    import evaluation as ev
    preds=rp.predictions(rows,ps)
    ds=dict(profiles=[dict(id=s,part=t,base=p,x_um=p["x_um"],z_um=p["z_um"]) for (s,t),p in ps.items()],
            estimates=preds,status=g.rows(base/"status.csv"))
    scores=ev.paired_dirs(ev.directional(ds,ev.endpoints(ds,{})))
    for r in scores:
        if r["target"]=="transfer":
            result["transfer"].setdefault(r["method"],{})[r["id"]]=r
    stats={}
    for mode in ("mc","mc_F","mc_FG","minus_H","minus_W","minus_A",rp.POLICY):
        ids=set(result["transfer"].get(mode,{}))
        stats[mode]={tag:rp.balanced(result["transfer"].get(tag,{}),ids,ev.PRIMARY)
                     for tag in [mode,"moo","bs5_positive"]}
    g.require(len(rows)>0 and stats[rp.POLICY][rp.POLICY]["n_ids"]==10,"Pilot controls failed")
    return dict(status="PASS",maps=names,matched=stats,
                note="Feasibility test only. Technical success does not imply scientific superiority.")

def signature():
    return g.sha(ROOT/"FILES.sha256")

def make_bundle(out):
    target=out.parent/(out.name+"_return.zip")
    source=out/"results"
    files={p.relative_to(source).as_posix():p for p in sorted(source.rglob("*")) if p.is_file()}
    if not target.exists():
        part=target.with_suffix(".zip.part")
        with zipfile.ZipFile(part,"w",compression=zipfile.ZIP_DEFLATED,compresslevel=5) as z:
            for n,p in files.items():
                z.write(p,n)
        part.replace(target)
    with zipfile.ZipFile(target) as z:
        g.require(len(z.namelist())==len(files) and set(z.namelist())==set(files) and
                  all(z.read(n)==p.read_bytes() for n,p in files.items()),"Return ZIP mismatch")
    g.log("Result bundle",target)

def frozen_files(out):
    return {f.relative_to(out).as_posix():verify.sha(f) for f in sorted(out.rglob("*"))
            if f.is_file() and f!=out/"FROZEN.json"}

def verify_run(out):
    g.require((out/"FROZEN.json").is_file(),"No completed run. Continue with the same run command.")
    content=g.read(out/"FROZEN.json")
    g.require(content["source_manifest"]==signature(),"Different code release. Keep the matching ZIP.")
    g.require(content["files"]==frozen_files(out),"Frozen files changed. Preserve them and use a new --out.")
    verdict=audit46.replay(out/"results")
    g.require(verdict==g.read(out/"results/verification.json"),"Replay disagrees")
    make_bundle(out)
    g.log("VERIFY PASS",verdict)

@contextmanager
def lock(out):
    out.parent.mkdir(parents=True,exist_ok=True)
    with (out.parent/("."+out.name+".lock")).open("a") as f:
        try:
            fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError as e:
            raise ValueError("This directory is busy. Use status.") from e
        yield

def run(a):
    t0=time.perf_counter()
    out=a.out.expanduser().resolve()
    if a.command=="selftest":
        print(json.dumps(g.pack(dict(reference=gates.selftest(),metrology=mt.selftest())),indent=2))
        return
    if a.command=="check-results":
        v=audit46.replay(out)
        g.require(v==g.read(out/"verification.json"),"Replay disagrees")
        g.log("RESULTS PASS",v)
        return
    if a.command=="status":
        keys=io.metadata()[3].keys()
        prev=out.parent/(out.name+".engine45")
        if (prev/"units").is_dir():
            print("4.5 source jobs",sum((prev/"units"/(n+".ok")).exists() for n in keys),"/ 34")
        print("RF46",out,"MC units",sum(js.good(out,n) for n in keys),"/ 34")
        print("Frozen" if (out/"FROZEN.json").exists() else "Not frozen")
        if (out/"results/SUMMARY.txt").exists():
            print((out/"results/SUMMARY.txt").read_text(encoding="utf-8"))
        return
    g.require(out!=ROOT and all(ROOT/d not in [out,*out.parents]
              for d in ("engine45","src","tests",".venv")),"Unsafe output path")
    data=a.data.expanduser().resolve()
    with lock(out):
        if a.command=="verify":
            verify_run(out)
            return
        a.eps=mt.tolerance(a.eps).tolist()
        g.require(a.timeout>=1,"Positive map timeout required")
        g.require(data.exists(),"Missing --data location")
        prev=out.parent/(out.name+".engine45")
        base=a.from45.expanduser().resolve() if a.from45 else prev/"results"
        if a.from45 and not (base/"FILES.sha256").is_file() and (base/"results/FILES.sha256").is_file():
            base=base/"results"
        g.require(base!=out and out not in base.parents and base not in out.parents,
                  "Keep --out separate from 4.5 results")
        g.require(out not in data.parents and out!=data,"Keep raw maps outside the output directory")
        plan=dict(version=VERSION,source_manifest=signature(),eps_pct=a.eps,system=runner.environment(),
                  data=str(data),base=str(base),mode="cached" if a.from45 else "raw")
        if (out/"plan.json").exists():
            g.require(plan==g.read(out/"plan.json"),"Options, code, environment or inputs changed. Choose a new --out.")
        else:
            g.require(not out.exists() or not any(out.iterdir()),"Choose an empty --out")
            g.require(not (out.parent/(out.name+"_return.zip")).exists(),"Use a new --out to keep existing result ZIP")
        if (out/"FROZEN.json").exists():
            verify_run(out)
            return
        required=420 if a.from45 else 1050
        g.require(shutil.disk_usage(out.parent).free>=required*1024**2,f"Allow {required} MiB on the working volume")
        g.log("Prepare","CPU workers",a.jobs,"H W A (%)",a.eps)
        with g.alarm(max(150,a.timeout)):
            test=mt.selftest()
            prevcheck=gates.selftest()
            locations,scanned=io.scan(data,io.metadata()[0],[out,prev,ENGINE])
        if not a.from45:
            g.log("Running bundled 4.5 numerical engine on 34 original maps")
            cmd=["bash",str(ENGINE/"run.sh"),"run","--data",str(data),"--out",str(prev),
                 "--jobs",str(a.jobs),"--timeout",str(a.timeout)]
            subprocess.run(cmd,check=True,env={**os.environ,"PYTHON":sys.executable})
        with g.alarm(max(240,a.timeout)):
            hist=provenance(base)
            if (out/"prior.json").exists():
                g.require(g.read(out/"prior.json")==hist,"4.5 files changed. Use a new --out.")
            out.mkdir(parents=True,exist_ok=True)
            g.js(out/"plan.json",plan)
            g.js(out/"prior.json",hist)
            g.js(out/"inputs.json",scanned)
            ps,emp,jobs=js.sources(base,locations)
            (out/"units").mkdir(exist_ok=True)
            one=jobs[PILOT[0]]
            first,_,micro=js.process(one,a.eps,emp,micro=True)
            g.require(len(first["grid"])==54 and len(first["decisions"])==len(rp.LABELS),"Micro failed")
            g.log("Real micro",micro)
            g.js(out/"preflight.json",dict(micro=micro,tests=test,reference=prevcheck))
        if a.command=="micro":
            return
        dispatch({k:jobs[k] for k in PILOT},a,out,emp)
        pilot=scores_pilot(out,ps,base,PILOT)
        g.js(out/"pilot.json",pilot)
        g.log("Pilot PASS; strict paired results",pilot["matched"]["mc"])
        if a.command=="pilot":
            return
        dispatch({k:j for k,j in jobs.items() if k not in PILOT},a,out,emp)
        folder=out/"results"
        with g.alarm(max(300,a.timeout)):
            g.require(verify.index(base)==(base/"FILES.sha256").read_text() and
                      g.sha(base/"FILES.sha256")==hist["files_sha256"],"4.5 changed during computation")
            g.log("34/34 maps. Computing matched comparisons and rendering atlas")
            t=rp.export(out,base,ps,emp,a.eps,jobs)
            runtime=dict(version=VERSION,eps_pct=a.eps,mode=plan["mode"],env=plan["system"],
                         manifest=signature(),protocol_sha256=g.sha(ROOT/"PROTOCOL_RU.md"),
                         input_hashes={k:j["sha"] for k,j in jobs.items()},jobs=a.jobs,
                         micro=micro,prior=hist,pilot=pilot,bootstrap_seed=441218,stats_seed=461219)
            g.log("Independent verification",t)
            v=audit46.replay(folder,False)
            g.js(folder/"verification.json",v)
            records=[json.loads(line) for line in (out/"jobs.jsonl").read_text().splitlines() if line.strip()]
            runtime.update(parent_peak_MiB=g.peak(),worker_max_MiB=max(r.get("peak_MiB",0.) for r in records),
                           seconds_before_pack=time.perf_counter()-t0)
            g.js(folder/"runtime.json",runtime)
            g.write(folder/"FILES.sha256",verify.index(folder))
            g.js(out/"FROZEN.json",dict(files=frozen_files(out),source_manifest=signature()))
            make_bundle(out)
            g.log("Internal checks PASS",v)
            print((folder/"SUMMARY.txt").read_text(encoding="utf-8"))
            g.log("FINISHED",folder,"elapsed",round(time.perf_counter()-t0,1),"s")

def parse():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("command",choices=["run","status","verify","micro","pilot","selftest","check-results"],nargs="?",default="run")
    cli.add_argument("--data",type=Path,default=ROOT.parent,help="Directory or ZIP containing 34 LA-*.sur")
    cli.add_argument("--from45",type=Path,help="Optional, frozen 4.5 results directory. Raw SUR still required.")
    cli.add_argument("--out",type=Path,default=DEFAULT_OUT)
    cli.add_argument("--jobs",type=int,choices=range(1,9),default=2)
    cli.add_argument("--timeout",type=int,default=240,help="Timeout in seconds for each map job")
    cli.add_argument("--eps",type=float,nargs=3,metavar=("H","W","A"),default=[5.,5.,5.],
                     help="Relative tolerances in percent. Default research scenario: 5 5 5.")
    return cli.parse_args()

if __name__=="__main__":
    try:
        run(parse())
    except KeyboardInterrupt:
        print("Interrupted. Completed maps are retained. Run the same command to continue.",file=sys.stderr)
        raise SystemExit(130)
