"""Read-only Linux resource snapshots. No external process is controlled here."""
import math
import os
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path


def read(path):
    try:return Path(path).read_text().strip()
    except (OSError,ValueError):return ""


def effective_cores():
    cores=float(len(os.sched_getaffinity(0)) if hasattr(os,"sched_getaffinity") else os.cpu_count() or 1)
    quota=read("/sys/fs/cgroup/cpu.max").split()
    if len(quota)==2 and quota[0]!="max":cores=min(cores,int(quota[0])/int(quota[1]))
    return max(.1,cores)


@dataclass
class Snapshot:
    cpu:float
    cores:float
    available_mib:float
    total_mib:float
    gpu:dict|None=None


class Probe:
    def __init__(self,gpu_index=0,no_gpu=False):
        self.gpu_index,self.no_gpu=gpu_index,no_gpu
        self.previous=None
        self.previous_quota=None

    def snapshot(self):
        allowed=os.sched_getaffinity(0) if hasattr(os,"sched_getaffinity") else None
        total,idle=0,0
        for line in read("/proc/stat").splitlines():
            a=line.split()
            if not a or not a[0].startswith("cpu") or not a[0][3:].isdigit():continue
            if allowed is not None and int(a[0][3:]) not in allowed:continue
            values=list(map(int,a[1:9]))
            total+=sum(values)
            idle+=values[3] # iowait is conservatively counted as unavailable capacity.
        now=time.monotonic()
        cpu=1. if self.previous is None else 1-(idle-self.previous[1])/max(1,total-self.previous[0])
        self.previous=(total,idle)
        cores=effective_cores()
        usage=next((int(a.split()[1]) for a in read("/sys/fs/cgroup/cpu.stat").splitlines() if a.startswith("usage_usec ")),None)
        if usage is not None and self.previous_quota is not None:
            c=(usage-self.previous_quota[0])/1e6/max(.001,now-self.previous_quota[1])/cores
            cpu=max(cpu,c)
        if usage is not None:self.previous_quota=(usage,now)
        mem={a.split(':')[0]:int(a.split()[1])/1024 for a in read("/proc/meminfo").splitlines() if ':' in a}
        physical=mem.get("MemTotal",0.)
        available=mem.get("MemAvailable",mem.get("MemFree",0.))
        maximum=read("/sys/fs/cgroup/memory.max")
        current=read("/sys/fs/cgroup/memory.current")
        if maximum.isdigit() and current.isdigit():
            physical=min(physical,int(maximum)/2**20)
            available=min(available,max(0,int(maximum)-int(current))/2**20)
        return Snapshot(min(1.,max(0.,cpu)),cores,available,physical,self.gpu())

    def gpu(self):
        if self.no_gpu:return None
        try:
            result=subprocess.run(["nvidia-smi","-i",str(self.gpu_index),
                "--query-gpu=uuid,memory.total,memory.free,utilization.gpu",
                "--format=csv,noheader,nounits"],capture_output=True,text=True,timeout=3)
            if result.returncode:return None
            uuid,total,free,util=result.stdout.strip().splitlines()[0].split(",")
            return dict(uuid=uuid.strip(),total_mib=float(total),free_mib=float(free),util=float(util)/100)
        except (OSError,ValueError,subprocess.TimeoutExpired,IndexError):return None


@dataclass
class Limits:
    cpu_target:float=.80
    cpu_pause:float=.90
    reserve_ram_mib:float=8192.
    gpu_start_mib:float=8192.
    gpu_reserve_mib:float=4096.
    gpu_limit_mib:float=12288.
    gpu_start_util:float=.60
    gpu_stable_samples:int=3
    cpu_image_threads:int=2
    max_cpu_workers:int=32
    min_cpu_workers:int=1
    poll:float=5.
    no_gpu:bool=False

    def ram_reserve(self,snapshot):
        # Retain the requested 8 GiB on this 62 GiB host; adapt on smaller cgroups.
        return min(self.reserve_ram_mib,snapshot.total_mib*.25)

    def can_start_gpu(self,snapshot):
        g=snapshot.gpu
        return bool(g and g["free_mib"]>=self.gpu_start_mib
                    and g["util"]<=self.gpu_start_util
                    and snapshot.available_mib>=self.ram_reserve(snapshot)+2048)

    def cpu_budget(self,snapshot,startup_threads=0):
        return max(0.,(self.cpu_target-snapshot.cpu)*snapshot.cores-startup_threads)

    def can_start_cpu(self,snapshot,threads=1,startup_threads=0,startup_ram=0,neural=False):
        needed_ram=1536 if neural else 768
        return (self.cpu_budget(snapshot,startup_threads)>=max(.5,threads-.1)
                and snapshot.available_mib-startup_ram>=self.ram_reserve(snapshot)+needed_ram)

    def can_keepalive_cpu(self,snapshot,startup_ram=0,neural=False):
        needed_ram=1536 if neural else 768
        return snapshot.available_mib-startup_ram>=self.ram_reserve(snapshot)+needed_ram
