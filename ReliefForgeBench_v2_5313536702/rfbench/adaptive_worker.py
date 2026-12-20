"""One isolated task. Resource policy stays in the foreground supervisor."""
import ctypes
import fcntl
import json
import os
import signal
import sys
import time
import traceback
from pathlib import Path

from .core import atomic_json,log
from .control import Control,YieldTraining


def execute(request_path):
    request=json.loads(Path(request_path).read_text())
    work=Path(request["work"])
    job=request["job"]
    out=work/"runs"/job["id"]
    out.mkdir(parents=True,exist_ok=True)
    lock=open(out/"worker.lock","a+")
    try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:return 80
    # Prevent orphaned workers after a supervisor crash; completed epochs remain saved.
    parent=os.getppid()
    try:
        ctypes.CDLL(None).prctl(1,signal.SIGKILL)
        if os.getppid()!=parent:return 130
    except (AttributeError,OSError):pass
    try:os.setpriority(os.PRIO_PROCESS,0,19)
    except OSError:pass
    control=Control(out/"progress.json")
    control.install()
    def terminate(*unused):raise InterruptedError("supervisor stopped worker")
    signal.signal(signal.SIGTERM,terminate)
    config=json.loads((work/"config.json").read_text())
    config.update(device=request["device"],cpu_threads=request["threads"],workers=0)
    index=json.loads((work/"index.json").read_text())
    splits=json.loads((work/"splits.json").read_text())
    status=out/"status.json"
    old=json.loads(status.read_text()) if status.exists() else {}
    if old.get("status")=="DONE":return 0
    info=dict(job=job,signature=job["signature"],status="RUNNING",pid=os.getpid(),
              device=request["device"],runtime_threads=request["threads"],started=time.time(),
              nice=os.getpriority(os.PRIO_PROCESS,0))
    atomic_json(status,info)
    try:
        import torch
        torch.set_num_threads(request["threads"])
        if request["device"]=="cuda":
            if not torch.cuda.is_available():raise YieldTraining("CUDA is unavailable to worker")
            free,total=torch.cuda.mem_get_info()
            if free/2**20<request["gpu_start_mib"]:
                raise YieldTraining("GPU headroom changed before model initialization")
            limit=min(request["gpu_limit_mib"]*2**20,free-request["gpu_reserve_mib"]*2**20)
            if limit<=0:raise YieldTraining("GPU reserve unavailable")
            torch.cuda.set_per_process_memory_fraction(min(.95,limit/total))
        from .engine import run_image,evaluate_saved
        from .tabular import run_tabular,run_representation,Blocked
        records=index["datasets"][job["dataset"]]
        split=splits[job["block"]][job["fold"]]
        if job["block"] in ("micro","vision","znse_image"):
            stats=run_image(records,split,job,config,work,out,control=control)
            if job["model"]=="unet" and job["block"]!="vision":
                from .controls import run_controls
                stats["auxiliary_cpu_fits"]=run_controls(records,split,config,out)
        elif job["block"]=="representation":stats=run_representation(records,split,job,config,out)
        else:stats=run_tabular(records,split,job,config,index,work,out)
        evaluate_saved(records,out,seg=job["block"]=="vision")
        info.update(status="DONE",**stats)
        atomic_json(status,info)
        log(f"DONE {job['id']} device={request['device']}")
        return 0
    except YieldTraining as e:
        info.update(status="YIELDED",reason=str(e))
        atomic_json(status,info)
        log(f"CHECKPOINT HANDOFF {job['id']} ({request['device']}): {e}")
        return 75
    except (KeyboardInterrupt,InterruptedError) as e:
        info.update(status="INTERRUPTED",reason=str(e))
        atomic_json(status,info)
        return 130
    except Exception as e:
        from .tabular import Blocked
        oom="out of memory" in str(e).lower()
        state="BLOCKED" if isinstance(e,Blocked) else "RETRY_CPU" if oom and request["device"]=="cuda" else "FAILED"
        info.update(status=state,reason=f"{type(e).__name__}: {e}")
        atomic_json(status,info)
        (out/"traceback.txt").write_text(traceback.format_exc())
        log(f"{state} {job['id']}: {e}")
        return 76 if state=="RETRY_CPU" else 2


if __name__=="__main__":
    raise SystemExit(execute(sys.argv[1]))
