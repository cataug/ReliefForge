# Validation performed during package creation

## Adaptive v2

- The original 11 numerical/data tests passed with cooperative handoff support.
- 16 additional adaptive tests passed: CPU/RAM admission, startup budgeting,
  occupied/VRAM-reserved GPU rejection, stable GPU admission and handoff requests,
  own-worker CPU throttling, checkpoint/optimizer trajectory continuity,
  real parallel isolated CPU workers and guarded reuse of v1 outputs.
- The reported saturated-host snapshot (94% CPU, 2.2 GiB free VRAM, GPU 92%
  busy) admits exactly one single-thread CPU worker. The final such worker
  remains runnable under CPU pressure; the RAM reserve is still enforced.
- Verified v2 completed-task states survive this scheduling-only hotfix.
- The real CPU subprocess integration ran two neural jobs concurrently and
  saved their measured-profile predictions. GPU admission/handoff decisions
  were tested with simulated GPU snapshots; this runtime has no CUDA device.
- A complete CLI adaptive smoke run with real resource probes dispatched two
  CPU workers, respected the task limit and generated the final report.
- The GPU allocator cap and real CPU-to-CUDA handoff require observation on
  the target A100. No claim of live-GPU validation is made here.

## v1 baseline validation

- 11 offline automated tests passed: basis reconstruction, specimen separation,
  nested fitting fractions, conformal finite-sample ranks, physical metrics,
  MicroTopo unit conversion before arithmetic, COCO duplicate handling,
  optimizer checkpoint resumption, ensemble total variance, physical-prior
  gating, and tabular fit/predict.
- Actual local data: 32 MicroTopo pairs, 34 Ti laser profiles (17 groups),
  and 12 EDM profiles (6 groups). SUR lateral calibration was recovered.
- A two-epoch/ten-step CPU integration run at 56-pixel resolution completed
  81 scheduled jobs: 18 image jobs, 45 tabular jobs, 18 reconstruction jobs.
  It generated held-out predictions, metrics, derived ensembles and reports.
  This checks execution, not scientific accuracy or the claimed model ranking.
- Official DA2-S, DA3-S and SegFormer-B0 checkpoints were downloaded; forward
  and backward gradients were checked on CPU. DA3 shared auxiliary parameter
  aliases are explicitly validated when loading safetensors.
- Synthetic matched-data integration executed specimen cross-fitting and the
  four proxy-target objectives, plus coefficient-prior, residual-SVR and L2
  controls. Independent group assignments and proxy covariance are persisted.
- Full-resolution CUDA training and the user's complete 304-measurement
  subset have not been run in this environment. Those are actual experiments
  to execute with the supplied launcher.
