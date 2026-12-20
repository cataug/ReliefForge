"""Foreground adaptive task queue with conservative admission and checkpoint handoff."""
import fcntl
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

from .core import atomic_json,log
from .resources import Probe,Limits

NEURAL={"micro","vision","znse_image"}
LEGACY_SOURCE="33d94dc2ef35492f2b78c2ed4f570d2a8dee15df70281f4f5835265ff52727b0"
SCHEDULER_V2_SOURCE="4b2a313a116f08db4e5b0e9aca68639824f6ea61cc25f84dd875972f2e79e9d3"
RUNTIME_FIELDS={"device","cpu_threads","workers"}


def read_json(path,default=None):
    try:return json.loads(Path(path).read_text())
    except (OSError,ValueError):return {} if default is None else default


def upgrade_scheduler_outputs(previous,index,config,jobs,work):
    """Carry forward verified v2 tasks when only scheduling policy was updated."""
    if (previous.get("source_hash")!=SCHEDULER_V2_SOURCE
        or previous.get("index_fingerprint")!=index["fingerprint"]
        or previous.get("config")!=config):return 0
    old_jobs={j["id"]:j for j in previous.get("jobs",[])}
    updated=0
    for job in jobs:
        if job["model"].startswith(("physics","pgnn","proxy")):continue
        old_job=old_jobs.get(job["id"],{})
        if {k:v for k,v in old_job.items() if k!="signature"}!={k:v for k,v in job.items() if k!="signature"}:continue
        path=Path(work)/"runs"/job["id"]/"status.json"
        status=read_json(path)
        if status.get("signature")!=old_job.get("signature") or not status:continue
        status.update(signature=job["signature"],job=job,scheduler_upgraded_from=SCHEDULER_V2_SOURCE)
        atomic_json(path,status)
        updated+=1
    if updated:log(f"PRESERVED {updated} compatible v2 task states after scheduling-only update")
    return updated


def reuse_previous(source,index,config,jobs,splits,work):
    """Copy only compatible stopped v1 outputs; never mutate the previous run."""
    if not source or not (Path(source)/"plan.json").exists():return 0
    source=Path(source).resolve()
    if source==work.resolve():return 0
    with open(source/"run.lock","a+") as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            log(f"REUSE deferred: {source} still has a running manager")
            return 0
        old=read_json(source/"plan.json")
        if old.get("source_hash")!=LEGACY_SOURCE:
            log("REUSE skipped: previous code version is not the verified v1")
            return 0
        previous_config=old.get("config",{})
        keys=set(config)|set(previous_config)
        if any(config.get(k)!=previous_config.get(k) for k in keys-RUNTIME_FIELDS):
            log("REUSE skipped: scientific settings differ")
            return 0
        old_index=read_json(source/"index.json")
        old_splits=read_json(source/"splits.json")
        count=0
        for job in jobs:
            if "blocked" in job:continue
            if job["model"].startswith(("physics","pgnn","proxy")):continue
            target=work/"runs"/job["id"]
            if (target/"status.json").exists():continue
            prior=source/"runs"/job["id"]
            status=read_json(prior/"status.json")
            if status.get("status") not in ("DONE","INTERRUPTED"):continue
            block,dataset=job["block"],job["dataset"]
            before=old_index.get("datasets",{}).get(dataset,[])
            after=index["datasets"][dataset]
            def stable(rows):
                fields=("id","group","fingerprint","features","feature_names","span_um","groove","stratum")
                return [{k:r.get(k) for k in fields} for r in rows]
            if stable(before)!=stable(after):continue
            try:
                if old_splits[block][job["fold"]]!=splits[block][job["fold"]]:continue
            except (KeyError,IndexError):continue
            if status["status"]=="DONE" and not (prior/"test_metrics.csv").exists():continue
            if status["status"]=="INTERRUPTED" and not (prior/"last.pt").exists():continue
            shutil.copytree(prior,target)
            status.update(signature=job["signature"],job=job,adopted_from=str(prior))
            atomic_json(target/"status.json",status)
            count+=1
        revisions=source/"model_revisions.json"
        if revisions.exists() and not (work/"model_revisions.json").exists():
            shutil.copy2(revisions,work/"model_revisions.json")
        log(f"REUSED {count} compatible completed/checkpointed tasks; previous outputs preserved")
        return count


@dataclass
class Running:
    job:dict
    process:object
    device:str
    threads:int
    started:float
    paused:bool=False
    handoff:str|None=None
    requested_at:float=0.
    terminated:bool=False


class Scheduler:
    def __init__(self,index,config,work,jobs,splits,limits,probe=None,max_jobs=None):
        self.index,self.config,self.work=index,config,Path(work)
        self.jobs,self.splits,self.limits=jobs,splits,limits
        self.probe=probe or Probe(no_gpu=limits.no_gpu)
        self.pending=[]
        self.active={}
        self.started=set()
        self.failed=False
        self.max_jobs=max_jobs
        self.gpu_streak=0
        self.cooldown={}
        self.preferred_gpu=None
        self.preferred_since=0.
        self.stop=False
        self.last_log=0.
        self.last_snapshot=None
        self.last_complete=-1

    def prepare(self):
        for job in self.jobs:
            out=self.work/"runs"/job["id"]
            out.mkdir(parents=True,exist_ok=True)
            status=read_json(out/"status.json")
            if status and status.get("signature")!=job["signature"] and status.get("status")!="BLOCKED":
                raise RuntimeError(f"Changed data/config/source for {job['id']}; use a fresh --work")
            if status.get("status")=="DONE":continue
            if "blocked" in job:
                atomic_json(out/"status.json",dict(job=job,signature=job["signature"],status="BLOCKED",reason=job["blocked"]))
                continue
            self.pending.append(job)
        # Finish quick CPU comparisons first while admitting neural CPU jobs in spare slots.
        self.pending.sort(key=lambda j:(j["block"] in NEURAL,j["fold"],j["id"]))

    def send(self,running,sig):
        if running.process.poll() is not None:return False
        try:
            if os.getpgid(running.process.pid)!=running.process.pid:return False
            os.killpg(running.process.pid,sig)
            return True
        except ProcessLookupError:return False

    def request_handoff(self,running,device):
        if running.handoff:return
        if running.paused:
            self.send(running,signal.SIGCONT)
            running.paused=False
        running.handoff=device
        running.requested_at=time.monotonic()
        self.send(running,signal.SIGUSR1)
        log(f"HANDOFF requested {running.job['id']} {running.device} -> {device}; saving completed epoch")

    def start(self,job,device,threads,snapshot):
        limits=self.limits
        request=dict(work=str(self.work),job=job,device=device,threads=threads,
            gpu_start_mib=limits.gpu_start_mib,gpu_reserve_mib=limits.gpu_reserve_mib,
            gpu_limit_mib=limits.gpu_limit_mib)
        path=self.work/"dispatch"/(job["id"]+".json")
        atomic_json(path,request)
        env=os.environ.copy()
        for name in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS","BLIS_NUM_THREADS"):
            env[name]=str(threads)
        env["CUDA_VISIBLE_DEVICES"]=snapshot.gpu["uuid"] if device=="cuda" else ""
        process=subprocess.Popen([sys.executable,"-u","-m","rfbench.adaptive_worker",str(path)],
            env=env,start_new_session=True,cwd=str(Path(__file__).resolve().parent.parent))
        self.active[job["id"]]=Running(job,process,device,threads,time.monotonic())
        self.pending.remove(job)
        self.started.add(job["id"])
        log(f"START {job['id']} on {device.upper()} threads={threads} pid={process.pid}")

    def reap(self):
        now=time.monotonic()
        for key,r in list(self.active.items()):
            code=r.process.poll()
            if code is None:continue
            status_path=self.work/"runs"/key/"status.json"
            status=read_json(status_path)
            state=status.get("status")
            del self.active[key]
            if state=="DONE":
                if self.preferred_gpu==key:self.preferred_gpu=None
                continue
            if state=="BLOCKED":continue
            resumable=state in ("YIELDED","RETRY_CPU","INTERRUPTED") or r.handoff is not None
            if resumable and not self.stop:
                if state=="RETRY_CPU" or (r.device=="cuda" and r.handoff!="cuda"):
                    self.cooldown[key]=now+600
                if r.handoff=="cuda":self.preferred_gpu=key;self.preferred_since=now
                self.pending.insert(0,r.job)
                continue
            if self.stop:
                status.update(job=r.job,signature=r.job["signature"],status="INTERRUPTED",reason="Adaptive supervisor stopped")
            else:
                self.failed=True
                status.update(job=r.job,signature=r.job["signature"],status="FAILED",reason=status.get("reason",f"worker exited {code}"))
            atomic_json(status_path,status)

    def throttle(self,snapshot):
        now=time.monotonic()
        limit=self.limits
        if self.preferred_gpu and not limit.can_start_gpu(snapshot) and now-self.preferred_since>30:
            log(f"GPU became busy; {self.preferred_gpu} returns to CPU queue")
            self.preferred_gpu=None
        cpu=[r for r in self.active.values() if r.device=="cpu"]
        if snapshot.cpu>limit.cpu_pause:
            candidates=[r for r in cpu if not r.paused and not r.handoff]
            running=sum(not r.paused for r in cpu)
            if candidates and running>limit.min_cpu_workers:
                r=max(candidates,key=lambda r:r.threads)
                self.send(r,signal.SIGSTOP)
                r.paused=True
                log(f"THROTTLE {r.job['id']}; total CPU {snapshot.cpu:.0%}")
            elif candidates and running<=limit.min_cpu_workers:
                for r in candidates:
                    if r.threads>1 and r.job["block"] in NEURAL:
                        self.request_handoff(r,"cpu")
        if snapshot.available_mib<limit.ram_reserve(snapshot):
            candidates=[r for r in cpu if not r.handoff]
            if candidates:
                r=candidates[-1]
                if r.job["block"] in NEURAL:self.request_handoff(r,"cpu")
                else:
                    if r.paused:self.send(r,signal.SIGCONT);r.paused=False
                    r.handoff="cpu";r.requested_at=time.monotonic();r.terminated=True
                    self.send(r,signal.SIGTERM)
                    log(f"REQUEUE {r.job['id']} to restore host RAM reserve")
        for r in self.active.values():
            if r.device=="cuda" and snapshot.gpu and snapshot.gpu["free_mib"]<limit.gpu_reserve_mib:
                self.request_handoff(r,"cpu")
            if r.handoff and time.monotonic()-r.requested_at>120 and not r.terminated:
                # Only this supervisor's own worker group is eligible for termination.
                self.send(r,signal.SIGTERM);r.terminated=True
                log(f"STOP {r.job['id']} after handoff timeout; last completed checkpoint retained")

    def dispatch(self,snapshot):
        now=time.monotonic()
        limit=self.limits
        gpu_active=any(r.device=="cuda" for r in self.active.values())
        gpu_reserved=any(r.handoff=="cuda" for r in self.active.values())
        if not gpu_active:
            self.gpu_streak=self.gpu_streak+1 if limit.can_start_gpu(snapshot) else 0
        else:self.gpu_streak=0
        can_add=lambda j:self.max_jobs is None or j["id"] in self.started or len(self.started)<self.max_jobs
        if not gpu_active and not gpu_reserved and self.gpu_streak>=limit.gpu_stable_samples:
            candidates=[r for r in self.active.values() if r.device=="cpu" and r.job["block"] in NEURAL
                and not r.handoff and self.cooldown.get(r.job["id"],0)<=now
                and read_json(self.work/"runs"/r.job["id"]/"progress.json").get("stage") in ("training","checkpoint")]
            if candidates and self.preferred_gpu is None:
                self.request_handoff(candidates[0],"cuda")
                return
            queued=[j for j in self.pending if j["block"] in NEURAL and can_add(j) and self.cooldown.get(j["id"],0)<=now]
            if queued:
                job=next((j for j in queued if j["id"]==self.preferred_gpu),queued[0])
                self.start(job,"cuda",min(2,max(1,int(snapshot.cores))),snapshot)
                self.preferred_gpu=None
                self.gpu_streak=0
        # Account for workers that have started but whose CPU/RSS use is not visible yet.
        recent=[r for r in self.active.values() if now-r.started<max(10.,2*limit.poll) and not r.paused]
        reserved_threads=sum(r.threads for r in recent if r.device=="cpu")
        reserved_ram=sum(1536 if r.job["block"] in NEURAL else 768 for r in recent)
        paused=[r for r in self.active.values() if r.device=="cpu" and r.paused and not r.handoff]
        def active_cpu_count():
            return sum(r.device=="cpu" and not r.paused for r in self.active.values())
        for r in paused:
            neural=r.job["block"] in NEURAL
            normal=(snapshot.cpu<limit.cpu_target-.05
                    and limit.can_start_cpu(snapshot,r.threads,reserved_threads,reserved_ram,neural=neural))
            keepalive=(active_cpu_count()<limit.min_cpu_workers
                       and limit.can_keepalive_cpu(snapshot,reserved_ram,neural=neural))
            if normal or keepalive:
                self.send(r,signal.SIGCONT);r.paused=False;r.started=now
                reserved_threads+=r.threads
                log(f"RESUME CPU {r.job['id']}"+(" (minimum-progress worker)" if not normal else ""))
                if not normal and r.threads>1 and neural:self.request_handoff(r,"cpu")
        cpu_count=sum(r.device=="cpu" for r in self.active.values())
        for job in list(self.pending):
            if cpu_count>=limit.max_cpu_workers:break
            if not can_add(job) or job["id"]==self.preferred_gpu:continue
            neural=job["block"] in NEURAL
            threads=min(limit.cpu_image_threads,max(1,int(limit.cpu_budget(snapshot,reserved_threads)))) if neural else 1
            normal=limit.can_start_cpu(snapshot,threads,reserved_threads,reserved_ram,neural)
            keepalive=(active_cpu_count()<limit.min_cpu_workers
                       and limit.can_keepalive_cpu(snapshot,reserved_ram,neural))
            if not normal and not keepalive:continue
            if not normal:
                threads=1
                log(f"KEEPALIVE {job['id']}: total CPU {snapshot.cpu:.0%}; one low-priority CPU thread")
            self.start(job,"cpu",threads,snapshot)
            reserved_threads+=threads
            reserved_ram+=1536 if neural else 768
            cpu_count+=1

    def heartbeat(self,snapshot,force=False):
        now=time.monotonic()
        data=dict(cpu_percent=round(snapshot.cpu*100,1),effective_cores=snapshot.cores,
            minimum_cpu_workers=self.limits.min_cpu_workers,
            available_ram_gib=round(snapshot.available_mib/1024,2),gpu=snapshot.gpu,
            pending=len(self.pending),active=[dict(job=r.job["id"],pid=r.process.pid,device=r.device,
                threads=r.threads,paused=r.paused,handoff=r.handoff) for r in self.active.values()])
        atomic_json(self.work/"scheduler_state.json",data)
        if force or now-self.last_log>=15:
            g=snapshot.gpu
            gpu=f"{g['free_mib']/1024:.1f} GiB free / {g['util']:.0%} busy" if g else "unavailable"
            log(f"RESOURCES CPU={snapshot.cpu:.0%}/{self.limits.cpu_target:.0%} RAM_available={snapshot.available_mib/1024:.1f} GiB GPU={gpu}; workers={len(self.active)} queued={len(self.pending)}")
            self.last_log=now

    def shutdown(self):
        self.stop=True
        log("Stopping adaptive queue; checkpointing owned workers")
        for r in self.active.values():
            if r.paused:self.send(r,signal.SIGCONT);r.paused=False
            self.send(r,signal.SIGUSR1)
        deadline=time.monotonic()+30
        try:
            while self.active and time.monotonic()<deadline:
                self.reap()
                if self.active:time.sleep(.25)
        except KeyboardInterrupt:pass
        for r in self.active.values():self.send(r,signal.SIGTERM)
        deadline=time.monotonic()+10
        while self.active and time.monotonic()<deadline:
            self.reap()
            if self.active:time.sleep(.1)
        for r in self.active.values():self.send(r,signal.SIGKILL)
        for r in self.active.values():r.process.wait()
        self.reap()

    def run(self):
        self.prepare()
        try:
            while self.pending or self.active:
                self.reap()
                if self.max_jobs is not None and len(self.started)>=self.max_jobs and not self.active:break
                if not self.pending and not self.active:break
                snapshot=self.probe.snapshot()
                self.last_snapshot=snapshot
                self.throttle(snapshot)
                self.dispatch(snapshot)
                self.heartbeat(snapshot)
                time.sleep(self.limits.poll)
        except BaseException:
            self.shutdown()
            raise
        return self.failed


def run_adaptive(index,config,work,args):
    from .cli import plan,run
    from .report import report
    limits=Limits(cpu_target=args.cpu_target/100,reserve_ram_mib=args.reserve_ram_gb*1024,
        gpu_start_mib=args.gpu_start_gb*1024,gpu_reserve_mib=args.gpu_reserve_gb*1024,
        gpu_limit_mib=args.gpu_limit_gb*1024,cpu_image_threads=args.cpu_image_threads,
        max_cpu_workers=args.max_cpu_workers,min_cpu_workers=args.min_cpu_workers,
        poll=args.poll_seconds,no_gpu=args.no_gpu)
    if not 0<limits.cpu_target<.90:raise ValueError("--cpu-target must be between 0 and 90 percent")
    if limits.poll<1:raise ValueError("Polling faster than one second is not supported")
    if limits.max_cpu_workers<1 or limits.cpu_image_threads<1:raise ValueError("CPU worker/thread limits must be positive")
    if not 0<=limits.min_cpu_workers<=limits.max_cpu_workers:raise ValueError("Minimum CPU workers must be between zero and maximum")
    if limits.reserve_ram_mib<=0 or limits.gpu_reserve_mib<=0 or limits.gpu_limit_mib<1024:
        raise ValueError("Memory reserves must be positive and GPU cap at least 1 GiB")
    if limits.gpu_start_mib<limits.gpu_reserve_mib+2048:raise ValueError("GPU start threshold must exceed reserve by 2 GiB")
    previous=read_json(Path(work)/"plan.json")
    jobs,splits=plan(index,config,work)
    upgrade_scheduler_outputs(previous,index,config,jobs,work)
    jobs=[j for j in jobs if (not args.blocks or j["block"] in args.blocks) and (not args.models or j["model"] in args.models)]
    source=args.reuse_work
    if source is None:
        source=next((Path(index["root"])/name for name in ("experiments_cpu_v1","experiments_v1")
                     if (Path(index["root"])/name/"plan.json").exists()),None)
    reuse_previous(source,index,config,jobs,splits,work)
    log(f"ADAPTIVE CPU target {limits.cpu_target:.0%}; RAM reserve {args.reserve_ram_gb:g} GiB; GPU admission {args.gpu_start_gb:g} GiB free for {limits.gpu_stable_samples} samples")
    scheduler=Scheduler(index,config,work,jobs,splits,limits,max_jobs=args.max_jobs)
    failed=False
    try:failed=scheduler.run()
    finally:
        # All subprocesses have exited before a single process derives ensembles/reports.
        run(index,config,work,args.blocks,args.models,max_jobs=0)
        report(work)
    return failed
