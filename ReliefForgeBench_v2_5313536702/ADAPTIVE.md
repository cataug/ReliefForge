# Adaptive foreground execution

```bash
bash /home/tahiti/ReliefForge/rfbench.sh adaptive \
  --root /home/tahiti/ReliefForge
```

The supervisor polls Linux CPU counters, available RAM/cgroup limits, and
`nvidia-smi`. It starts independent experiment jobs in separate processes.
CPU workers cannot see CUDA; the GPU worker is explicitly assigned the detected
GPU UUID. BLAS/PyTorch thread counts are bounded per worker. Workers run with
low CPU priority. Logs remain visible in the current terminal.

## Default resource policy

| Resource | Default |
|---|---|
| Total CPU target, including other workloads | 80% |
| Throttle own CPU workers when total usage exceeds | 90% |
| Resume paused CPU workers when capacity returns | below 75%, with thread budget |
| Concurrent CPU jobs | dynamically admitted, maximum 32 |
| Minimum progress under external CPU saturation | 1 low-priority worker, 1 thread, RAM permitting |
| CPU-only job | 1 thread |
| CPU image-training job | up to 2 threads |
| Available host RAM retained | 8 GiB; scales down on small cgroups |
| GPU admission | free VRAM >=8 GiB, GPU use <=60%, 3 consecutive samples |
| Concurrent GPU jobs | 1 |
| PyTorch GPU allocator cap | 12 GiB |
| Free VRAM reserve during execution | 4 GiB |
| Probe interval | 5 seconds |

CPU utilization is measured on allowed CPUs and checked against CPU quotas.
Newly started workers are charged against the budget before their load becomes
visible, preventing launch bursts. RAM admission also reserves startup memory.
CPU-only comparisons are prioritized; neural models also run on spare CPU
capacity while CUDA is unavailable.

Version 2.0.1 avoids a queue-wide stall when other programs keep CPU usage
above 80%. One worker continues in one CPU/BLAS thread at lowest CPU priority.
Its admission is an explicit exception to the CPU target, not to the RAM
reserve. Excess workers are paused under pressure; the last one-thread
worker remains runnable. If a last image worker was using two threads, it
checkpoints and requeues with one. `--min-cpu-workers 0` restores strict idle
waiting; the default is `--min-cpu-workers 1`.

At the shown A100 state (2291 MiB free, 87% GPU utilization), the GPU is not
admitted. CPU jobs run only when the sampled CPU and memory budgets permit.
A zero-utilization GPU with VRAM still reserved by vLLM is also not admitted.
No foreign GPU process is stopped, signalled or unloaded.

## Automatic device handoff

When the GPU passes its stability checks, the supervisor requests a handoff
from a running CPU image job. At the end of the current completed epoch it
saves model, optimizer, scaler, stopping counters and elapsed time, then exits.
A CUDA worker reloads that checkpoint and continues with the next epoch.
The dataset split, learning rate, batch size and number of epochs remain fixed.
If there is no suitable CPU image job, a queued neural job starts directly on CUDA.
Classical regressors and reconstruction jobs continue on CPU.

If VRAM headroom disappears, the GPU worker is requested to checkpoint and
return to the CPU queue. A CUDA OOM also requeues the task on CPU, with a GPU
cooldown. It may repeat an unfinished epoch after an OOM or forced termination;
completed epochs and completed jobs are retained. Device/precision history is
recorded in checkpoints and final job metadata. Cross-device floating-point
results are not promised to be bitwise identical.

Admission and allocator limits reduce contention; sampled free memory is not
a reservation against another program allocating VRAM between probes. The
supervisor controls only subprocess groups it created. Resource pressure
pauses its own CPU workers; low RAM causes their checkpoint/requeue. A handoff
that exceeds 120 seconds is terminated, retaining the latest completed epoch.
Ctrl+C requests checkpoints and allows 30 seconds for graceful stopping before
terminating remaining owned workers. An unexpected supervisor death prevents
its workers from being left running unattended.

## Resume and reuse

Repeat the same command. The supervisor resumes interrupted tasks, reuses
completed outputs and regenerates ensembles/reports after workers finish.
One supervisor holds the work-directory lock. Per-job locks prevent duplicate
execution even if a second worker is accidentally started.

By default, verified v1 results are imported from an existing stopped
`experiments_cpu_v1` or `experiments_v1`. Imports check the original code hash,
dataset fingerprints, exact split membership and all scientific settings.
Changes to device/thread count are allowed. Physical and proxy tasks are
conservatively rerun. Prior files are copied, never moved or overwritten.
If the old manager is still active, reuse is deferred; stop that old terminal
with Ctrl+C before starting the new adaptive run to avoid redundant work.

## Adjust runtime limits without changing model hyperparameters

```bash
bash /home/tahiti/ReliefForge/rfbench.sh adaptive \
  --cpu-target 80 --reserve-ram-gb 8 \
  --max-cpu-workers 16 --cpu-image-threads 2 \
  --gpu-start-gb 8 --gpu-reserve-gb 4 --gpu-limit-gb 12
```

`--no-gpu` disables GPU admission. `--blocks`, `--models`, `--max-jobs` retain
their usual meaning; a migrated task counts as one scheduled task.
`--reuse-work /path/to/old/work` selects the previous v1 work explicitly.
Scientific changes still require a fresh work directory.

`scheduler_state.json` shows current resource measurements, pending jobs,
worker PIDs, devices, pause states and requested handoffs. Each task retains
`progress.json`, checkpoints, predictions and final `status.json`.

Automatic checks exercise occupied GPU rejection, three-sample admission,
CPU pressure throttling, RAM reserves, startup accounting, compatible v1
reuse, exact CPU checkpoint continuation, and real concurrent subprocess jobs.
CUDA policy decisions are simulated in tests; live migration on the user's
A100 must be verified during the actual run.
