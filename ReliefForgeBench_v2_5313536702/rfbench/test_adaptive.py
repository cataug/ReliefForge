import copy
import json
import signal
import tempfile
import time
import unittest
from pathlib import Path

import numpy as np
import torch

from .adaptive import (Scheduler,Running,reuse_previous,LEGACY_SOURCE,
                       upgrade_scheduler_outputs,SCHEDULER_V2_SOURCE)
from .resources import Snapshot,Limits,Probe
from .control import Control,YieldTraining
from .core import atomic_json,digest,grouped_splits
from .cli import DEFAULTS,plan
from .selftest import fixtures
from .engine import run_image


class StaticProbe:
    def __init__(self,snapshot):self.value=snapshot
    def snapshot(self):return self.value


class LiveProcess:
    pid=987654
    def poll(self):return None


class AdaptiveTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(prefix="rf_adaptive_test_")
        self.work=Path(self.temp.name)
        self.cfg=dict(DEFAULTS,size=28,length=28,epochs=3,patience=5,batch_size=2,workers=0,
            device="cpu",cpu_threads=1,process_epochs=4,corruptions=False)
        torch.set_num_threads(1)

    def tearDown(self):self.temp.cleanup()

    def test_cpu_admission_counts_recent_starts(self):
        limits=Limits()
        s=Snapshot(.5,16,20000,32000)
        self.assertTrue(limits.can_start_cpu(s,threads=2))
        self.assertFalse(limits.can_start_cpu(s,threads=2,startup_threads=4))

    def test_cpu_denies_external_saturation(self):
        self.assertFalse(Limits().can_start_cpu(Snapshot(.95,64,55000,62000)))

    def test_ram_reserve_is_enforced(self):
        s=Snapshot(.1,32,8500,64000)
        self.assertFalse(Limits().can_start_cpu(s,neural=True))
        s.available_mib=12000
        self.assertTrue(Limits().can_start_cpu(s,neural=True))

    def test_small_cgroup_ram_reserve_scales(self):
        self.assertEqual(Limits().ram_reserve(Snapshot(.1,2,3000,4000)),1000)

    def test_occupied_a100_is_not_admitted(self):
        s=Snapshot(.1,32,55000,64000,dict(uuid="GPU-test",free_mib=2291,total_mib=40960,util=.87))
        self.assertFalse(Limits().can_start_gpu(s))

    def test_idle_but_memory_reserved_is_not_admitted(self):
        s=Snapshot(.1,32,55000,64000,dict(uuid="GPU-test",free_mib=2291,total_mib=40960,util=0.))
        self.assertFalse(Limits().can_start_gpu(s))

    def test_gpu_free_waits_for_three_samples_then_handoffs(self):
        limits=Limits()
        job=dict(id="neural",block="micro")
        scheduler=Scheduler({},self.cfg,self.work,[],{},limits)
        running=Running(job,LiveProcess(),"cpu",2,time.monotonic()-30)
        scheduler.active[job["id"]]=running
        atomic_json(self.work/"runs/neural/progress.json",dict(stage="training",epoch=1))
        sent=[]
        scheduler.send=lambda worker,sig:sent.append((worker.job["id"],sig)) or True
        snapshot=Snapshot(.3,32,55000,64000,dict(uuid="GPU-test",free_mib=35000,total_mib=40960,util=.1))
        scheduler.dispatch(snapshot);scheduler.dispatch(snapshot)
        self.assertIsNone(running.handoff)
        scheduler.dispatch(snapshot)
        self.assertEqual(running.handoff,"cuda")
        self.assertIn(("neural",signal.SIGUSR1),sent)

    def test_external_cpu_pressure_pauses_only_owned_worker(self):
        scheduler=Scheduler({},self.cfg,self.work,[],{},Limits())
        r=Running(dict(id="mine",block="ti"),LiveProcess(),"cpu",1,time.monotonic())
        scheduler.active["mine"]=r
        keeper=Running(dict(id="keeper",block="ti"),LiveProcess(),"cpu",1,time.monotonic())
        scheduler.active["keeper"]=keeper
        sent=[]
        scheduler.send=lambda worker,sig:sent.append((worker.job["id"],sig)) or True
        scheduler.throttle(Snapshot(.98,32,55000,64000))
        self.assertTrue(r.paused)
        self.assertFalse(keeper.paused)
        self.assertEqual(sent,[("mine",signal.SIGSTOP)])

    def test_user_busy_snapshot_starts_exactly_one_cpu_thread(self):
        scheduler=Scheduler({},self.cfg,self.work,[],{},Limits())
        scheduler.pending=[dict(id=f"pending{i}",block="micro") for i in range(3)]
        starts=[]
        def start(job,device,threads,snapshot):
            starts.append((device,threads))
            scheduler.active[job["id"]]=Running(job,LiveProcess(),device,threads,time.monotonic())
            scheduler.pending.remove(job)
        scheduler.start=start
        snapshot=Snapshot(.94,32,54.4*1024,62*1024,dict(uuid="GPU-test",free_mib=2291,total_mib=40960,util=.92))
        scheduler.dispatch(snapshot)
        self.assertEqual(starts,[("cpu",1)])
        self.assertEqual(len(scheduler.pending),2)

    def test_minimum_worker_does_not_bypass_ram_reserve(self):
        scheduler=Scheduler({},self.cfg,self.work,[],{},Limits())
        scheduler.pending=[dict(id="waiting",block="ti")]
        scheduler.start=lambda *args:self.fail("Worker must not start without RAM reserve")
        scheduler.dispatch(Snapshot(.94,32,4000,64000))
        self.assertEqual(len(scheduler.pending),1)

    def test_last_one_thread_worker_survives_external_cpu_pressure(self):
        scheduler=Scheduler({},self.cfg,self.work,[],{},Limits())
        r=Running(dict(id="progress",block="ti"),LiveProcess(),"cpu",1,time.monotonic())
        scheduler.active["progress"]=r
        scheduler.send=lambda *args:self.fail("Minimum worker must not be stopped by CPU utilization alone")
        scheduler.throttle(Snapshot(.94,32,55000,64000))
        self.assertFalse(r.paused)

    def test_scheduling_only_update_keeps_completed_task(self):
        old_job=dict(id="ti__ridge__f0",block="ti",dataset="ti",model="ridge",fold=0,signature="old")
        new_job=dict(old_job,signature="new")
        previous=dict(source_hash=SCHEDULER_V2_SOURCE,index_fingerprint="same",config=self.cfg,jobs=[old_job])
        path=self.work/"runs"/old_job["id"]/"status.json"
        atomic_json(path,dict(status="DONE",signature="old",job=old_job))
        metrics=path.parent/"test_metrics.csv";metrics.write_text("mae_um\n1.0\n")
        self.assertEqual(upgrade_scheduler_outputs(previous,dict(fingerprint="same"),self.cfg,[new_job],self.work),1)
        self.assertEqual(json.loads(path.read_text())["signature"],"new")
        self.assertEqual(metrics.read_text(),"mae_um\n1.0\n")
        self.assertEqual(upgrade_scheduler_outputs(previous,dict(fingerprint="changed"),self.cfg,[new_job],self.work),0)

    def test_gpu_disappearing_after_handoff_does_not_strand_job(self):
        scheduler=Scheduler({},self.cfg,self.work,[],{},Limits())
        scheduler.preferred_gpu="saved_epoch"
        scheduler.preferred_since=time.monotonic()-31
        snapshot=Snapshot(.2,16,55000,64000,dict(uuid="GPU-test",free_mib=2291,total_mib=40960,util=.87))
        scheduler.throttle(snapshot)
        self.assertIsNone(scheduler.preferred_gpu)

    def test_checkpoint_handoff_preserves_optimizer_trajectory(self):
        records=fixtures(self.work,18)
        split=grouped_splits(records,3)[0]
        job=dict(id="handoff",block="micro",model="ours0",seed=42,fold=0)
        full=self.work/"full";full.mkdir()
        moved=self.work/"moved";moved.mkdir()
        run_image(records,split,job,self.cfg,self.work,full)
        class AfterEpoch(Control):
            def update(self,**values):
                super().update(**values)
                if values.get("stage")=="checkpoint" and values.get("epoch")==1:self.request()
        control=AfterEpoch(moved/"progress.json")
        with self.assertRaises(YieldTraining):run_image(records,split,job,self.cfg,self.work,moved,control=control)
        last=torch.load(moved/"last.pt",map_location="cpu",weights_only=False)
        self.assertEqual(last["epoch"],0)
        run_image(records,split,job,self.cfg,self.work,moved)
        a=torch.load(full/"last.pt",map_location="cpu",weights_only=False)
        b=torch.load(moved/"last.pt",map_location="cpu",weights_only=False)
        for key in a["model"]:torch.testing.assert_close(a["model"][key],b["model"][key],atol=1e-6,rtol=1e-6)
        self.assertEqual(len(b["device_history"]),2)

    def test_real_parallel_subprocess_workers_finish(self):
        records=fixtures(self.work,18)
        index=dict(root=str(self.work),size=28,length=28,datasets=dict(micro=records,ti=[],ti_edm=[],vision=[],znse=[]),fingerprint=digest(records))
        atomic_json(self.work/"index.json",index)
        atomic_json(self.work/"config.json",self.cfg)
        jobs,splits=plan(index,self.cfg,self.work)
        jobs=[j for j in jobs if j["block"]=="micro" and j["fold"]==0 and j["model"] in ("ours0","no_uncertainty")]
        limits=Limits(max_cpu_workers=2,cpu_image_threads=1,poll=.1,no_gpu=True)
        scheduler=Scheduler(index,self.cfg,self.work,jobs,splits,limits,StaticProbe(Snapshot(.1,8,20000,32000)))
        self.assertFalse(scheduler.run())
        self.assertEqual(len(scheduler.started),2)
        for job in jobs:
            status=json.loads((self.work/"runs"/job["id"]/"status.json").read_text())
            self.assertEqual(status["status"],"DONE")
            self.assertEqual(status["device"],"cpu")

    def test_v1_reuse_checks_data_and_scientific_settings(self):
        records=[dict(id="x",group="g",fingerprint="sha",cache="new-path")]
        index=dict(datasets=dict(ti=records))
        splits=dict(ti=[dict(train=[0],val=[],cal=[],test=[],fold=0)])
        job=dict(id="ti__ridge__f0",block="ti",dataset="ti",model="ridge",fold=0,signature="new")
        old=self.work/"old";old.mkdir()
        out=self.work/"new";out.mkdir()
        cfg=dict(self.cfg,device="auto",cpu_threads=4)
        atomic_json(old/"plan.json",dict(source_hash=LEGACY_SOURCE,config=self.cfg))
        atomic_json(old/"index.json",dict(datasets=dict(ti=[dict(records[0],cache="old-path")])))
        atomic_json(old/"splits.json",splits)
        previous=old/"runs"/job["id"];previous.mkdir(parents=True)
        atomic_json(previous/"status.json",dict(status="INTERRUPTED"))
        (previous/"last.pt").write_bytes(b"checkpoint")
        self.assertEqual(reuse_previous(old,index,cfg,[job],splits,out),1)
        self.assertTrue((previous/"last.pt").exists())
        self.assertEqual((out/"runs"/job["id"]/"last.pt").read_bytes(),b"checkpoint")
        out2=self.work/"bad";out2.mkdir()
        self.assertEqual(reuse_previous(old,index,dict(cfg,epochs=99),[job],splits,out2),0)


def main():
    result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(AdaptiveTests))
    if not result.wasSuccessful():raise SystemExit(1)


if __name__=="__main__":main()
