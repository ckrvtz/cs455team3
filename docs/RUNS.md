# Real training runs

Instructions and records for the long serial runs (ROADMAP P5.2) and the
serial-vs-CUDA benchmark comparison (ROADMAP_CUDA.md B6.4), the fixed-budget
comparison and the full-dataset CUDA runs (B6.5), and the procedure for the
cluster runs (ROADMAP_MPI.md M5; written in M4.2). A run is recorded
here only after its `log.csv` or bench CSV is committed; nothing below is
estimated unless it says so.

## P5.2: first `small` run (20M train tokens)

**Status:** completed on a teammate machine (2026-11-18, results below).
Final val loss 2.6455 (ppl 14.1). Plateau criterion: 2 of 3 met; criterion
2 missed (see below). **Plateau accepted by the team** (`docs/DECISIONS.md`,
"P5.2 verdict"); P5.2 is done.

### What it is

- Preset `configs/small.cfg`: 2 layers, 128 wide, 4 heads, T=256, B=32
  (8,192 tokens/step), 1,709,568 parameters (tied), peak lr 1e-3 with 200
  warmup steps and cosine decay to 1e-4.
- Data: the first 19,999,905 train tokens (93,024 stories) via
  `prepare_data --max_tokens 20000000`; validation is the official file
  (4,667,152 tokens), of which the fixed first 20 batches (163,840 tokens)
  are evaluated.
- `max_steps=2400`: one epoch of the subset is 2,441 steps, so no training
  sequence is seen twice. Validation every 100 steps, checkpoints every 250.

### Commands

```bash
make
mkdir -p data/p52
bin/prepare_data --max_tokens 20000000 --out_dir data/p52
grep -E "train_tokens|vocab_hash" data/p52/meta.txt     # expect 19999905 and 4de4b6c3947630ff
bin/train_serial --config configs/small.cfg --train_data data/p52/train.bin --val_data data/p52/val.bin --run_name small_p52
```

Run the last command under `nohup`, `tmux`/`screen` or a batch job: it is
long. If it stops for any reason, rerun the same command with
`--resume runs/small_p52/ckpt_latest.bin` appended; the run continues from
the last checkpoint and is bit-identical to an uninterrupted one
(`log.csv` rows after the checkpoint are replaced).

Afterwards:

```bash
python3 dev_only/plot_log.py runs/small_p52/curves.svg runs/small_p52/log.csv
```

Send back `runs/small_p52/log.csv` and `runs/small_p52/manifest.txt` (small
text files) and keep `runs/small_p52/ckpt_latest.bin` locally (21 MB,
gitignored; Phase 6 generation starts from it).

### Expected cost (estimate)

Measured on this project's cloud container (Intel Xeon @ 2.30GHz with AVX-512, release
float build, warm page cache, pilot below): 3.8 s/step, and about 1.5 s per
validation batch. The estimate is therefore 2,400 × 3.8 s ≈ 2.5 h of steps
plus 24 evaluations × 20 batches × 1.5 s ≈ 12 min, about **2.7 h**. Other
machines differ; the first steps are slower while the token file enters the
page cache.

### Pilot (run here, 2026-11-18)

The production command with `--run_name p52_pilot --max_steps 20
--warmup_steps 5 --eval_every 10 --ckpt_every 10 --val_batches 4`:

| step | train loss | val loss |
|---|---|---|
| init | | 9.2382 |
| 1 | 9.2461 | |
| 10 | 8.0812 | 7.9299 |
| 20 | 7.4608 | 7.4273 |

3.8 s/step, checkpoints 84–108 ms. Resuming in place from `ckpt_10.bin`
reproduced `ckpt_20.bin` byte for byte, and `plot_log.py` rendered the log.
These are pipeline checks only, not results.

### Plateau criterion (fixed before the run)

The run's loss is called a defensible plateau if, on the logged validation
evaluations:

1. val loss falls by less than 0.05 nats over the last 500 steps
   (steps 1900 → 2400), and
2. the final train/val gap (mean train loss over the last 100 steps minus
   final val loss) is within ±0.1 nats (single epoch, so no overfitting is
   expected), and
3. no NaN/Inf and no val increase larger than 0.02 between consecutive
   evaluations after step 500.

If (1) fails, the loss was still improving and the next step is a longer
run on more data (up to the 50M tokens P5.2 allows), not a different
reading of the curve. ROADMAP §10 expects roughly 2–3 nats for truncated
serial runs; a loss stuck near 6–7 would be a failure.

### Results (run completed 2026-11-18)

- **Files:** `docs/runs/small_p52/log.csv` and `manifest.txt` (as returned
  by the teammate who ran it) and `curves.svg`
  (`python3 dev_only/plot_log.py docs/runs/small_p52/curves.svg docs/runs/small_p52/log.csv`).
- **Machine** (from the manifest): Intel Core i7-6820HQ @ 2.70GHz (AVX2, 8
  logical cores, 1 used), 15.9 GB RAM, g++ 16.2.1 (Red Hat), release float
  build. The git hash `1688a7fdf399` is a local commit that is not on the
  shared branch.
- **Data and config:** 19,999,905 train tokens (2,441 steps per epoch) and
  `configs/small.cfg` as committed, i.e. 2,400 steps.
- **Timing:** median step 3,948 ms and 2,075 tok/s (log rows from step 50
  on). Not a benchmark: `log.csv` timings are interval means without the
  §12 protocol.

| Step | 100 | 200 | 300 | 500 | 1000 | 1500 | 1900 | 2000 | 2200 | 2400 |
|---|---|---|---|---|---|---|---|---|---|---|
| val loss | 5.9065 | 4.2254 | 3.8845 | 3.4452 | 2.9691 | 2.7711 | 2.6934 | 2.6760 | 2.6582 | **2.6455** |
| val ppl | 367.4 | 68.4 | 48.6 | 31.3 | 19.5 | 16.0 | 14.8 | 14.5 | 14.3 | **14.1** |

**Plateau criterion** (as fixed before the run):

| Criterion | Measured | Result |
|---|---|---|
| 1. val falls < 0.05 nats over steps 1900 → 2400 | 2.6934 → 2.6455: 0.0479 | met (margin 0.002) |
| 2. mean train loss over the last 100 steps − final val within ±0.1 | 2.7516 − 2.6455 = +0.106 | **not met** (by 0.006) |
| 3. no NaN/Inf; no val increase > 0.02 after step 500 | none; val decreased at every evaluation | met |

Criterion 2 notes, recorded but not used to reinterpret the result:
- **Sampling:** `log.csv` keeps one training loss every 10 steps. The "mean
  over the last 100 steps" is therefore the mean of 10 single-step losses
  (steps 2310–2400, range 2.563–2.860), not of all 100 steps.
- **Direction:** the gap is val *below* train, the opposite of overfitting.

Whether the run is a defensible plateau (P5.2 DoD) is left to the team. A
more precise train-loss measure would be `evaluate()` over fixed training
batches using the final checkpoint.

**Cross-machine reproducibility:** steps 1–260 of this run match the
clean-clone verification run (Xeon @ 2.30GHz with AVX-512, g++ 13.3.0,
2026-11-18, P7.3), bit for bit in the printed digits. That is 108 logged
values (train loss, val loss, lr, grad norm), all identical to 9 significant
digits.

### Supplementary train/val gap measurement (team decision after criterion 2 missed)

- **Method,** fixed before computing:
  - the final checkpoint (step 2400);
  - the first 20 batches of `data/p52/train.bin` in file order (163,840
    tokens: same size and rule as the validation set);
  - the same `evaluate()` pass, via `bin/eval_loss`;
  - pass mark |train_eval − final val| ≤ 0.1.
- **Sanity check:** the same tool on `data/p52/val.bin` reproduced the run's
  final val_loss exactly (2.64546051), on a different machine.

| Measurement | Loss | Gap to final val 2.6455 | Result |
|---|---|---|---|
| Final model, first 20 train batches | 2.8296 | +0.184 | **not met** |

**Diagnostic** (decided after seeing the miss; it does not replace the
result above): the same checkpoint on 100 batches (819,200 tokens) of each
file.

| Batches | Train loss | Val loss | Gap |
|---|---|---|---|
| 20 (the fixed sets) | 2.8296 | 2.6455 | +0.184 |
| 100 | 2.7815 | 2.7668 | +0.015 |

- **Reading:** the fixed 20-batch validation set (the first 640 sequences of
  the official validation file) is about 0.12 nats easier than the first
  100 batches. So the gap in criterion 2 comes from that slice, not from a
  train/val difference in the model.
- **Consequence:** a longer run would lower train loss further and is
  unlikely to close a gap of this sign.
- **Other implication:** the logged `val_loss` of every run (always on the
  same 20 batches) underestimates the broader validation loss of this model
  by about 0.12. It remains comparable across runs and builds, which is
  its purpose.
- **Status:** plateau accepted by the team on this evidence (`docs/DECISIONS.md`, "P5.2 verdict").

### Generation and prompt samples from the final checkpoint (P6.1, P6.2)

- **Greedy:** `bin/generate --ckpt runs/small_p52/ckpt_latest.bin --vocab_map
  data/p52/vocab_map.txt --prompt "Once upon a time" --greedy 1 --max_new 80`
  gives byte-identical output on repeated runs: "Once upon a time, there was
  a little girl named Lily. She loved to play outside in the park. One day,
  she saw a big, shiny rock. She wanted to play with it, but it was too big
  and it was too fast. ..."
- **Sampled** (temperature 0.8, seeds 1–3): fluent TinyStories-style text,
  mostly grammatical, with occasional errors ("there was a big, a little
  girl"; "Lily … He was three years old") and weak long-range consistency.
- **Fixed prompts:** `docs/runs/small_p52/samples_2400.txt`, from `bin/eval`
  (byte-identical on rerun). The factual and reasoning prompts are mostly
  answered wrongly ("opened the pot", "now she had a big spoon"), which the
  rubric's sense scale is meant to capture.
- **Scoring pilot (P6.3):** this file is the pilot set. Two raters (`ck`,
  `vl`) scored it in `eval/scores.csv`: all 30 score pairs within ±1, maximum
  difference 1, so the rubric passes (`docs/DECISIONS.md`, 2026-12-03).

## B6.4: serial vs CUDA benchmarks on the M2000M machine

### What it is

The three ROADMAP §12 workloads, run on one machine with both builds, so
that a speedup compares that machine's CPU and GPU (ROADMAP_CUDA.md §7):

| Workload | Preset | Steps (3 warmup discarded) | B × T |
|---|---|---|---|
| W-A | `small` | 50 | 32 × 256 |
| W-B | `base` | 20 | 32 × 256 |
| W-C | `smoke` | 200 | 4 × 32 |

- **Runs:** 3 per workload and build.
- **Spread:** each run's median within ±3% of the mean of the three
  (B6.4).
- **CUDA attention is full-tile:** cuBLAS computes the whole T × T product
  and the row kernels mask it. The serial build computes only the causal
  triangle, so on attention the CUDA build does about twice the serial
  arithmetic (ROADMAP_CUDA.md §5.6).
- **CSVs:**
  - CUDA: `bench/cuda_W-*.csv` (§7).
  - Serial on this machine's CPU: `bench/serial_i7-6820HQ_W-*.csv`. The
    existing `bench/serial_W-*.csv` are the reference Xeon's and are not
    reused.

### Commands (on the M2000M machine)

From a committed, clean checkout, so that every row's `git_hash` has no
`-dirty` suffix. Run with the laptop on AC power and nothing else running.
The GPU also drives the desktop.

```bash
git status --short        # must print nothing
make clean && make && make BACKEND=cuda NVCC_CCBIN=/opt/gcc-14/bin/g++-14
nvidia-smi                # record: idle, clocks, memory used
nvidia-smi -q -d CLOCK    # record the SM clock state
cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor   # record (ROADMAP §12)
for W in W-C W-A W-B; do
  VERSION=cuda BIN=bin/cuda-float scripts/bench.sh $W
  TAG=i7-6820HQ scripts/bench.sh $W
done
scripts/speedup.sh bench/serial_i7-6820HQ bench/cuda W-A W-B W-C
```

- **Cost** (estimate from the P5.2 log's 3.95 s/step and ROADMAP §13's FLOP
  ratio, not measured):
  - serial W-A: about 11 min for 3 runs;
  - serial W-B: about 3× longer per step than W-A, so roughly 15 min;
  - each CUDA workload: under a minute.
- **`scripts/speedup.sh`:**
  - It uses the last 3 rows of each CSV.
  - It refuses rows whose workload, machine or commit differ, or whose
    version is wrong.
  - It exits with status 2 if a spread exceeds ±3% or any row comes from a
    dirty build. Rerun that workload; rows are appended, so the last 3
    rows are always the newest invocation.
- **Commit** the six CSVs and their `.manifest.txt` files. Paste the
  script's output into the results below with the GPU state recorded
  above.

### Results

Run 2026-12-03 (20:22–20:45 local) with the commands above. The table is
the `scripts/speedup.sh bench/serial_i7-6820HQ bench/cuda W-A W-B W-C`
output (exit 0: every spread within ±3%, no dirty rows).

- **Machine:**
  - CPU: Intel Core i7-6820HQ @ 2.70GHz, 8 threads, 15 GB, Fedora,
    g++ 16.2.1. `intel_pstate` governor `powersave` (its dynamic default),
    turbo on, AC power, load average 0.3 at the start.
  - GPU: Quadro M2000M (sm_50, 4 GB), driver 580.178.04, nvcc 12.9
    (V12.9.86, host compiler g++ 14), CUDA runtime 12.9.
- **GPU state:**
  - Before: idle, P8, SM 135 MHz, 47 °C, 5 MiB used (gnome-shell only).
  - After: P8, 41 °C.
  - The GPU also drives the desktop; no other compute process ran.
- **Code commit:** `e20ad74bbe22`, clean checkout. Both builds were rebuilt
  from scratch (`make clean`), with 0 warnings.
- **Attention:** CUDA full-tile (cuBLAS strided-batched GEMMs, masked).
  Serial computes the causal triangle only.
- **Wall time for 3 runs:**

  | Workload | Serial | CUDA |
  |---|---|---|
  | W-C | 20 s | 4 s |
  | W-A | 600 s | 33 s |
  | W-B | 696 s | 32 s |

| Workload | Serial median ms (spread) | CUDA median ms (spread) | Speedup | Serial tok/s | CUDA tok/s | Throughput | Peak MB serial / CUDA | Rows |
|---|---|---|---|---|---|---|---|---|
| W-A (small, B=32, T=256, 50 steps) | 3987.2 (±1.3%) | 210.5 (±0.0%) | **18.9×** | 2055 | 38913 | 18.9× | 1375.3 / 1268.0 | `bench/serial_i7-6820HQ_W-A.csv` lines 2-4; `bench/cuda_W-A.csv` lines 2-4 |
| W-B (base, B=32, T=256, 20 steps) | 11463.0 (±0.4%) | 496.4 (±0.1%) | **23.1×** | 715 | 16503 | 23.1× | 2102.3 / 2050.4 | `bench/serial_i7-6820HQ_W-B.csv` lines 2-4; `bench/cuda_W-B.csv` lines 2-4 |
| W-C (smoke, B=4, T=32, 200 steps) | 27.7 (±1.0%) | 2.9 (±0.2%) | **9.4×** | 4616 | 43461 | 9.4× | 129.4 / 20.3 | `bench/serial_i7-6820HQ_W-C.csv` lines 2-4; `bench/cuda_W-C.csv` lines 2-4 |

- **Speedups are for one machine:** they compare the i7-6820HQ's CPU,
  running the serial build on one core, with its M2000M. They are not
  comparable with the reference Xeon's `bench/serial_W-*.csv`.
- **Peak MB is measured differently per build:** for serial it is the
  process's peak resident set size (`ru_maxrss`); for CUDA it is
  `dev_peak_bytes()`, device memory requested through `dev_malloc` only
  (D-B8).
- **Attention work is not equal:** the CUDA attention does about twice the
  serial build's arithmetic (full tile against triangle). The speedups
  include that handicap.

### Post-B6.2 re-run (CUDA side only)

**The results above are the B6.4 record and are unchanged.** This is a
separate re-run of the CUDA side after the B6.2 kernel optimizations
(`08b71fe`), 2026-12-03, 22:15 local, on the same machine.

- **CSVs:** new tagged files, so the original `bench/cuda_W-*.csv` are
  untouched:

  ```bash
  VERSION=cuda TAG=post-b62 BIN=bin/cuda-float scripts/bench.sh W-C   # then W-A, W-B
  scripts/speedup.sh bench/serial_i7-6820HQ bench/cuda_post-b62 W-A W-B W-C
  ```

  The rows are in `bench/cuda_post-b62_W-*.csv`, with their manifests.
- **The serial side is the B6.4 rows** (`bench/serial_i7-6820HQ_W-*.csv`,
  `e20ad74`), not rerun. The only source files changed between `e20ad74`
  and `08b71fe` are `src/ops/softmax_xent_cuda.cu` and
  `src/ops/attention_cuda.cu`, which are CUDA-only. So those rows still
  measure the current serial code.
- **Build:** CUDA float rebuilt from scratch at clean `08b71fe`, 0
  warnings.
- **GPU before the run:** idle, P8, 46 °C, 5 MiB used. After: P0, 67 °C.
- **Wall time:** W-C 4 s, W-A 29 s, W-B 29 s.
- **One condition differs from the B6.4 run: the CPU governor.** It read
  `performance` (B6.4: `powersave`); it was not changed in this session. AC
  power, load average 0.9.
  - It affects only the CUDA rows' host side, since the serial rows were
    not rerun here. They were re-run on `performance` later (next
    subsection).
  - The W-A and W-B steps are GPU-bound (B6.1: GPU busy for the whole
    step).
  - W-C (2.5 ms per step) may be more sensitive to the host.
- **Attention:** CUDA full-tile; serial is the causal triangle.

`scripts/speedup.sh` output, exit 0 (every spread within ±3%, no dirty rows):

| Workload | Serial median ms (spread) | CUDA median ms (spread) | Speedup | Serial tok/s | CUDA tok/s | Throughput | Peak MB serial / CUDA | Rows |
|---|---|---|---|---|---|---|---|---|
| W-A (small, B=32, T=256, 50 steps) | 3987.2 (±1.3%) | 182.0 (±0.1%) | **21.9×** | 2055 | 45000 | 21.9× | 1375.3 / 1268.0 | `bench/serial_i7-6820HQ_W-A.csv` lines 2-4 (e20ad74bbe22); `bench/cuda_post-b62_W-A.csv` lines 2-4 (08b71feb56df) |
| W-B (base, B=32, T=256, 20 steps) | 11463.0 (±0.4%) | 458.6 (±0.1%) | **25.0×** | 715 | 17863 | 25.0× | 2102.3 / 2050.4 | `bench/serial_i7-6820HQ_W-B.csv` lines 2-4 (e20ad74bbe22); `bench/cuda_post-b62_W-B.csv` lines 2-4 (08b71feb56df) |
| W-C (smoke, B=4, T=32, 200 steps) | 27.7 (±1.0%) | 2.5 (±1.0%) | **11.2×** | 4616 | 51623 | 11.2× | 129.4 / 20.3 | `bench/serial_i7-6820HQ_W-C.csv` lines 2-4 (e20ad74bbe22); `bench/cuda_post-b62_W-C.csv` lines 2-4 (08b71feb56df) |

**Change against the B6.4 record** (CUDA medians):

| Workload | B6.4 CUDA ms | Post-B6.2 CUDA ms | B6.4 speedup | Post-B6.2 speedup |
|---|---|---|---|---|
| W-A | 210.5 | 182.0 (−13.5%) | 18.9× | 21.9× |
| W-B | 496.4 | 458.6 (−7.6%) | 23.1× | 25.0× |
| W-C | 2.9 | 2.5 | 9.4× | 11.2× |

- **W-A:** 182.0 ms is the post-B6.2 W-A figure that `docs/PROFILE_CUDA.md`
  (B6.2) cites. B6.2's own bench runs are not quoted: their CSVs were not
  committed.
- **W-B:** a larger absolute saving than W-A (37.8 against 28.5 ms) but a
  smaller relative one. This is likely because the softmax-xent cost
  depends on N × V, which is the same in both presets, while base's other
  ops are larger. Not profiled for W-B.

### Serial re-run with the CPU governor on `performance` (2026-12-04)

**Done.** The serial rows re-run on the same laptop with the CPU governor on
`performance`, the setting the post-B6.2 CUDA rows ran under, so both sides
of a speedup now share one CPU setting.
- **A separate entry:** `TAG=i7-6820HQ-performance` wrote
  `bench/serial_i7-6820HQ-performance_W-*.csv` and their manifests. The B6.4
  serial CSVs (`powersave`) and both earlier speedup tables stay as
  committed.
- **Commit `08b71fe`**, a clean worktree, rebuilt from scratch, 0 warnings.
  Its serial code equals the B6.4 rows' `e20ad74` (`git diff e20ad74 08b71fe`
  touches only CUDA files and profiling scripts), and it is the commit of the
  post-B6.2 CUDA rows. HEAD was not used: the Phase M commits since then
  change `src/train/train.cpp`, `src/comm/comm_serial.cpp` and the Makefile.
- **Conditions:** all 8 cores on `performance` before and after, AC power,
  idle desktop after a reboot (load 0.66 at the start of W-C), thermal
  throttle counts 0. 11:43–12:04 EST.

Commands (in the `08b71fe` worktree; `DATA` points at the main checkout's
`data/train.bin`):

```bash
cat /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor   # 8 x performance
make clean && make
for W in W-C W-A W-B; do TAG=i7-6820HQ-performance scripts/bench.sh $W; done
scripts/speedup.sh bench/serial_i7-6820HQ-performance bench/cuda_post-b62 W-A W-B W-C
```

**Serial medians, `performance` vs `powersave`** (same serial code, same
i7-6820HQ; median of the three runs' `median_step_ms`):

| Workload | `powersave` (B6.4, `e20ad74`) | `performance` (`08b71fe`) | Change |
|---|---|---|---|
| W-A | 3987.2 ms | 3763.7 ms (±0.2%) | −5.6% |
| W-B | 11463.0 ms | 10983.6 ms (±0.3%) | −4.2% |
| W-C | 27.73 ms | 25.55 ms (±0.1%) | −7.9% |

**Speedups, both sides on `performance` at `08b71fe`** (`scripts/speedup.sh`,
exit 0; CUDA rows `bench/cuda_post-b62_W-*.csv`; i7-6820HQ, Quadro M2000M,
driver 580.178.04; CUDA attention full-tile cuBLAS, serial the causal
triangle only):

| Workload | Serial median ms (spread) | CUDA median ms (spread) | Speedup |
|---|---|---|---|
| W-A (small, B=32, T=256, 50 steps) | 3763.7 (±0.2%) | 182.0 (±0.1%) | **20.7×** |
| W-B (base, B=32, T=256, 20 steps) | 10983.6 (±0.3%) | 458.6 (±0.1%) | **24.0×** |
| W-C (smoke, B=4, T=32, 200 steps) | 25.5 (±0.1%) | 2.5 (±1.0%) | **10.3×** |

- These replace the post-B6.2 speedups (21.9×, 25.0×, 11.2×) as the
  like-for-like figures; those paired `performance` CUDA rows with
  `powersave` serial rows, and stay recorded above.
- Serial `peak_mem_MB` is the process's maximum RSS (`ru_maxrss`). It reads
  higher than in B6.4 at the same code (W-A 1594.6–1594.7 vs
  1375.0–1375.3 MB, W-C 262.1 vs 129.4–129.7 MB); not investigated, and not
  used by any speedup.
- An earlier attempt the same morning, before the reboot, measured W-A
  4627 ms with a busy desktop; it was discarded and not committed
  (DECISIONS).

## B6.5: fixed-budget comparison and full-dataset CUDA runs

Everything here runs on the M2000M machine, with the full train set
(`data/train.bin`: 463,833,312 tokens, 56,620 steps per epoch at 32 × 256,
as printed by `train_serial`) and the official validation file. Use one
`prepare_data` output for every run, so all runs share one vocabulary.

**Run 2026-12-03/04** at `9682972` (clean build, 0 warnings) on the
i7-6820HQ with the Quadro M2000M, driver 580.178.04, nvcc 12.9.86. Both
builds use cuBLAS full-tile attention (the model's path; causal-tile is
`bench_attention` only, B6.3); serial computes only the causal triangle.
The CPU governor read `performance` throughout (B6.4: `powersave`).

### 1. Fixed wall-clock budget: serial vs CUDA (ROADMAP §12, ROADMAP_CUDA.md §7)

**What:** train `small` for the same number of minutes with each build.
Record the tokens consumed and the final val loss.
- **Budget:** 30 minutes per build, the example in §7, chosen here; change
  it only with a DECISIONS entry.
- **How the budget stops the run:** `max_minutes` (a config key, B6.5).
  - The run stops after the first step at which the step loop's wall time
    reaches the budget.
  - That step gets the final validation and checkpoint. They run after the
    budget is reached and are not counted against it, so the console's
    `done: ... s` exceeds 30 min by the last step plus that validation and
    checkpoint.
  - The console prints `time budget of 30 min reached at step k of N`.
- **Schedule:**
  - The lr schedule (200 warmup steps, then cosine) spans `max_steps`, not
    the budget.
  - Set each build's `max_steps` to the steps it can run in the budget, so
    that both builds finish their cosine:
    `max_steps = floor(0.97 × 1,800,000 ms / W-A median step ms)`.
  - Take the W-A median from the CSV that matches the code being run, on
    this machine: `bench/serial_i7-6820HQ_W-A.csv` for serial, and
    `bench/cuda_post-b62_W-A.csv` for CUDA (the kernels after B6.2), the
    median of the three runs' `median_step_ms`. For CUDA that is 182.045 ms,
    so G = 9,591. (`bench/cuda_W-A.csv` is the pre-B6.2 record, 210.520 ms;
    G = 8,293 from it would end the cosine after about 25 min on the current
    kernels.)
  - The 3% margin allows for logging. If the budget still ends the run
    first, the run reports where it stopped.
- **Validation only at the end** (`--eval_every` = `max_steps`): every
  in-budget validation would cost the slower build a larger share of its
  minutes. **Checkpoint only at the end** (`--ckpt_every 0`).
- **Order:** run the two builds one after the other, never at the same
  time, on an otherwise idle machine with AC power.

```bash
make clean && make && make BACKEND=cuda NVCC_CCBIN=/opt/gcc-14/bin/g++-14
S=...   # serial max_steps from the formula above
G=...   # CUDA max_steps from the formula above
bin/train_serial --config configs/small.cfg --run_name budget30_serial --max_minutes 30 --max_steps $S --eval_every $S --ckpt_every 0
bin/cuda-float/train_cuda --config configs/small.cfg --run_name budget30_cuda --max_minutes 30 --max_steps $G --eval_every $G --ckpt_every 0
```

**Record**, from each run's `log.csv` (last row) and console:
- the last step;
- `tokens_seen`;
- the final `val_loss` and `val_ppl`;
- whether the budget stopped the run;
- the `done:` wall time.

Commit both `log.csv` and `manifest.txt` under `docs/runs/budget30_*`.

| Build | max_steps | Last step | Stopped by budget | tokens_seen | Final val loss (ppl) | Ratio of tokens (CUDA ÷ serial) |
|---|---|---|---|---|---|---|
| serial (i7-6820HQ) | 437 | 437 | no (`done:` 1743.2 s) | 3,579,904 | 3.6920 (40.13) | |
| CUDA (M2000M) | 9,591 | 9,591 | no (`done:` 1742.3 s) | 78,569,472 | 2.2588 (9.57) | 21.95× |

- **max_steps:** S = floor(0.97 × 1,800,000 / 3987.240) = 437 from
  `bench/serial_i7-6820HQ_W-A.csv`. G = floor(0.97 × 1,800,000 / 182.045)
  = 9,591 from **`bench/cuda_post-b62_W-A.csv`**, not `bench/cuda_W-A.csv`
  (210.520 ms, G = 8,293): the B6.4 CSV predates B6.2, and the budget is
  meant to fill 97% of 30 min with the build as it is now (DECISIONS).
- Both runs reached `max_steps` inside the budget, so both finished their
  cosine schedule; neither printed `time budget ... reached`.
- Measured step time: median of the logged `step_ms`, serial 3888.3 ms,
  CUDA 181.4 ms.
- Files: `docs/runs/budget30_serial/`, `docs/runs/budget30_cuda/`
  (`log.csv`, `manifest.txt`, `curves.svg`).

### 2. Full-dataset CUDA `small` run (one epoch)

```bash
bin/cuda-float/train_cuda --config configs/small.cfg --run_name cuda_small_full --max_steps 56620 --log_every 50 --eval_every 500 --ckpt_every 2000
```

- **Length:** one epoch, 56,620 steps.
- **Time (measured):** `small` 2 h 54 min (10,435.8 s); `base` 7 h 16 min
  (26,164.2 s). Both are inside the ROADMAP_CUDA §7 planning ranges.
- **Logging:** `log_every 50` keeps `log.csv` small enough to commit (about
  1,100 rows). Validation runs on the fixed 20 val batches every 500 steps;
  a checkpoint is written every 2,000 steps.
- **If it stops**, rerun the same command with
  `--resume runs/cuda_small_full/ckpt_latest.bin`. CUDA runs are
  bit-identical on one GPU (D-B3), so the resumed run equals an
  uninterrupted one (B5.4 checked cross-build resume).
- **`base`, if time allows** (about 2 GB of device memory at B = 32; the
  ROADMAP_CUDA §7 estimate is 5–10 h for an epoch):

  ```bash
  bin/cuda-float/train_cuda --config configs/base.cfg --run_name cuda_base_full --max_steps 56620 --log_every 50 --eval_every 500 --ckpt_every 2000
  ```

  Check `base.cfg`'s placeholders (`warmup_steps=200`, `lr=6e-4`) before
  starting; they are the ROADMAP §2.3 starting points.

Afterwards (the plot is a dev-only tool, as in P5.2):

```bash
python3 dev_only/plot_log.py runs/cuda_small_full/curves.svg runs/cuda_small_full/log.csv
mkdir -p docs/runs/cuda_small_full && cp runs/cuda_small_full/{log.csv,manifest.txt,curves.svg} docs/runs/cuda_small_full/
```

| Run | Steps | Tokens | Wall time | Median step ms | Final val loss (ppl) | Best val loss (step) |
|---|---|---|---|---|---|---|
| `cuda_small_full` | 56,620 | 463,831,040 | 10,435.8 s (2 h 54 min) | 181.6 | 2.0375 (7.67) | 2.0363 (56,500) |
| `cuda_base_full` | 56,620 | 463,831,040 | 26,164.2 s (7 h 16 min) | 455.3 | 1.6451 (5.18) | 1.6448 (55,500) |

- Median step ms: the median of the logged `step_ms` rows (every 50 steps).
- `base` used `configs/base.cfg` unchanged (`lr=6e-4`, `warmup_steps=200`,
  the ROADMAP §2.3 starting points, not tuned); peak device memory about
  2.1 GB of 4 GB (`nvidia-smi`).
- Files: `docs/runs/cuda_small_full/`, `docs/runs/cuda_base_full/`
  (`log.csv`, `manifest.txt`, `curves.svg`, `samples_56620.txt`).

### 3. Prompt samples and scoring

```bash
bin/cuda-float/eval --ckpt runs/cuda_small_full/ckpt_56620.bin
cp runs/cuda_small_full/samples_56620.txt docs/runs/cuda_small_full/
```

For `base` (same prompts, same seeds; the checkpoint carries its config):

```bash
bin/cuda-float/eval --ckpt runs/cuda_base_full/ckpt_56620.bin
cp runs/cuda_base_full/samples_56620.txt docs/runs/cuda_base_full/
```

- **Vocabulary:** `eval` uses the default `data/vocab_map.txt`, which
  belongs to the full-data `prepare_data` run. Do not pass the P5.2 subset's
  `data/p52/vocab_map.txt`.
- **Scoring:** two raters score the 10 temperature-0.8 completions with
  `eval/RUBRIC.md`, appending rows to `eval/scores.csv` with milestone
  **`cuda-small-step56620`** (`cuda-base-step56620` for `base`).
- **Record** the samples file and its `# prompts:` hash line (RUBRIC), and
  the means per dimension in the table below.

| Milestone | Raters | Grammar | Consistency | Sense | Samples file |
|---|---|---|---|---|---|
| `serial-small-step2400` (P6.3, for reference) | ck, vl | 2.3, 2.3 | 2.3, 2.5 | 2.1, 2.1 | `docs/runs/small_p52/samples_2400.txt` |
| `cuda-small-step56620` | not yet scored | | | | `docs/runs/cuda_small_full/samples_56620.txt` (`# prompts: eval/prompts.txt \| 10 prompts \| fnv1a64 51700c15ae06f2f6`) |
| `cuda-base-step56620` | not yet scored | | | | `docs/runs/cuda_base_full/samples_56620.txt` (same `# prompts:` hash) |

## Cluster runs (M5)

The procedure for the cluster session (ROADMAP_MPI.md M5.1–M5.7), written in
M4.2 before the cluster was available. The cluster session ran it on the
two-laptop cluster `m2000m-2n` (hostfile mode, no Slurm; DECISIONS M5.1):
M5.2–M5.4 are recorded in DECISIONS and `docs/PROFILE_MPI.md`, M5.5 in §5
below. The `sbatch` lines stay as written for a Slurm cluster; on
`m2000m-2n` the same jobs ran with `bash` (`scripts/slurm/README.md`).

- **How commands are marked.**
  - Commands marked **cluster only** need Slurm or cluster hardware, and
    `<...>` placeholders come from `scripts/slurm/cluster.env`.
  - Every other command was dry-run in the development container (M4.1,
    M4.2), and the numbers in its comments come from that run. They were
    run again on the M2000M machine, with the same printed values (M4.2
    verification, DECISIONS); step counts of the budget-stopped jobs depend
    on the machine.
- **Jobs.** They are in `scripts/slurm/`; their variables are listed in
  each job's header comment, and submitting is covered in
  `scripts/slurm/README.md`.
- **Results.** They are recorded here (runs) and in `docs/DECISIONS.md`
  (verification), only from committed files.

### 0. Before the session

- **Team questions** (ROADMAP_MPI.md §3). Their facts come from M5.1/M5.4
  and the team decides them; the procedure below uses placeholders until
  then:
  - **T-M3:** the official scaling grid;
  - **T-M4:** the large-dataset preset and token budget;
  - **T-M5:** the default attention mode of the cluster CUDA runs.
- **Causal-tile attention.** The causal-tile builds and rows (D-M17) are
  the `ATTENTION=causal` builds of M3.6 (`bin/cuda-causal-float/`,
  `bin/mpi-cuda-causal-float/`; versions `cuda_causal`, `mpi_cuda_causal`).
  Every other CUDA row is full-tile cuBLAS, and every table names its mode.
- **Data.** The token files go onto the cluster by the M4.3 procedure
  (`scripts/slurm/README.md` section 2: download and prepare there, or
  copy from the M2000M machine; both end with a SHA-256 check against
  reference values, and a size check).
  - Use one `prepare_data` output for everything (the same
    `vocab_map.txt`), as in B6.5.
  - `DATA_DIR` must hold `train.bin` and `val.bin`.
  - Link `data` to it so `scripts/bench.sh` and `make equiv` find them.
- **Code.** Run on a pushed commit with a clean tree. Every job header
  prints the commit (`-dirty` if not clean).
  - A code change made during the session is verified at V1/V2 in the
    container before it is trusted on the cluster (CLAUDE.md §2).
  - Parameters (`cluster.env`, job variables) change before code.

### 1. Job order

Each step starts only when the one before it passed; a failure is fixed
first.

| Step | Task | Jobs | Gate to go on |
|---|---|---|---|
| 1 | M5.1 | `bash scripts/slurm/survey.sh`, then `--private` to fill `cluster.env` (login node) | `cluster.env` complete; survey facts in DECISIONS |
| 2 | M5.2 | `build.sbatch` on a CPU node, then `BUILD_SET=cuda` on a GPU node | all builds, 0 warnings |
| 3 | M5.2 | `test.sbatch`: 1 node, then 2 nodes; `TEST_SET=cuda` on a GPU node (float and `REAL=double` suites) | every suite green; TF32 confirmed off (D-M14) |
| 4 | M5.3 | `equiv.sbatch`: 1 node and 2 nodes at np 2, 4, 8; `EQUIV_SET=mpi_cuda` at np = GPUs | §10 protocol PASS in every configuration |
| 5 | M5.3 | determinism: two identical `train.sbatch` jobs; the `sync_check_every=1` run (§3 below) | bit-identical; no sync-check abort |
| 6 | M5.4 | `bench.sbatch`: CPU (exclusive, largest allocation), the placement comparison, GPU | CSVs committed; T-M3/T-M5 facts to the team |
| 7 | M5.5 | fixed-budget runs of the four versions (§4 below) | table below filled |
| 8 | M5.6 | large-dataset run(s) with the T-M4 preset (§5 below), samples, scoring | table below filled |
| 9 | M5.7 | README, the "MPI Complete" gate | gate ticked |

Submission (**cluster only**; add `-A <ACCOUNT> --qos <QOS>` where the
cluster uses them):

```bash
sbatch -p <PARTITION_CPU> scripts/slurm/build.sbatch
sbatch -p <PARTITION_GPU> --gres=<GPU_GRES> --export=ALL,BUILD_SET=cuda scripts/slurm/build.sbatch
sbatch -p <PARTITION_CPU> -N 1 -n 4 scripts/slurm/test.sbatch
sbatch -p <PARTITION_CPU> -N 2 -n 4 scripts/slurm/test.sbatch
sbatch -p <PARTITION_GPU> -N 1 -n <GPUs> --gres=<GPU_GRES> --export=ALL,TEST_SET=cuda scripts/slurm/test.sbatch
sbatch -p <PARTITION_CPU> -N 1 -n 8 scripts/slurm/equiv.sbatch
sbatch -p <PARTITION_CPU> -N 2 -n 8 scripts/slurm/equiv.sbatch
sbatch -p <PARTITION_GPU> -N 1 -n <GPUs> --gres=<GPU_GRES> --export=ALL,EQUIV_SET=mpi_cuda scripts/slurm/equiv.sbatch
```

The same jobs, dry-run in the container (M4.1), with no Slurm:

```bash
CLUSTER_ENV=scripts/slurm/cluster.env.local BUILD_SET=cpu JOBS=4 bash scripts/slurm/build.sbatch
CLUSTER_ENV=scripts/slurm/cluster.env.local MPI_TEST_NP=2 bash scripts/slurm/test.sbatch
CLUSTER_ENV=scripts/slurm/cluster.env.local EQUIV_NPS=2 EQUIV_PRESETS=smoke bash scripts/slurm/equiv.sbatch
```

### 2. Naming

**Bench CSVs** (ROADMAP_MPI.md §7 item 2):
`bench/<version>_<TAG>_<workload>[_np<N>_<strong|weak>].csv`, plus
`bench/allreduce_<version>_<TAG>.csv`. `bench.sh` writes a
`.manifest.txt` beside each CSV.

- **Versions:** `serial`, `cuda`, `mpi`, `mpi_cuda`, and the causal-tile
  builds `cuda_causal` and `mpi_cuda_causal` (M3.6).
- **TAG:** one series per submission, so that `scripts/speedup.sh`, which
  reads the last rows of a file, never mixes geometries.
  - `<CLUSTER_NAME>` (bench.sbatch's default): the main series. This is
    the CPU job with the largest allocation, ranks packed (one node first,
    then more nodes), and the GPU job.
  - `<CLUSTER_NAME>-spread`: the §7 item 6 placement comparison
    (`BENCH_PLACEMENT=spread`, one rank per node).
  - `<CLUSTER_NAME>-gpunode`: serial re-run on a GPU node's CPU, only if
    it differs from the CPU nodes' (the ablation compares one machine's
    CPU and GPU, as B6.4 did).
- **machine_id:** written by `bench.sbatch`; it states the geometry of
  every row:
  `<cluster>:<nodes>n x <ranks per node>r:<CPU>[:<GPU>:<driver>]`.
- **Rows:** never edited or deleted after a run (ROADMAP §12). A
  repeated measurement appends, and the DECISIONS entry names the rows it
  uses.

**Training runs:**
- **Run names.** `RUN_NAME` is `cl_<purpose>_<preset>_<version>_np<N>`,
  with `<purpose>`:
  - `budget<M>` for M5.5 (`M` = minutes);
  - `full` for M5.6;
  - `deta`/`detb` for the determinism pair;
  - `sync` for the sync-check run.

  Examples: `cl_budget30_small_mpi_np8`, `cl_full_large_mpi_cuda_np4`.
- **Where they live.** The run is written to `RUNS_DIR/<RUN_NAME>/` on the
  cluster and committed to `docs/runs/<RUN_NAME>/` (see §6).
- **Milestones.** `eval/scores.csv` milestones follow `eval/RUBRIC.md`
  (`<version>-<preset>-step<step>`). Cluster runs use the version
  `<version>@<cluster>`, for example
  `mpi_cuda@<CLUSTER_NAME>-large-step28310`, so they never collide with an
  M2000M milestone of the same preset and step. `<cluster>` is
  `CLUSTER_NAME` with any `-` written as `_`.

### 3. Determinism and the sync check (M5.3)

- **Determinism (D-M10):** two jobs with the same build, seed, world size
  and geometry must give bit-identical results.
  - Compare the deterministic columns of `log.csv` (`step` …
    `grad_norm`, columns 1–7; the rest are timings) and the final
    checkpoint.
  - The time budget must not end these runs: give a large `TRAIN_MINUTES`
    and a fixed `max_steps`.
- **Sync check:** a 200-step `small` run with `sync_check_every=1`. Every
  rank's params are hashed after every step; the run aborts on a mismatch
  (D-M11).

**Cluster only** (np 8 on one node; repeat with `-N 2` and `_2n` in the run
names):

```bash
sbatch -p <PARTITION_CPU> -N 1 -n 8 --export=ALL,RUN_NAME=cl_deta_small_mpi_np8,TRAIN_CONFIG=configs/small.cfg,TRAIN_MINUTES=60,TRAIN_ARGS="--max_steps 200 --batch_size 4" scripts/slurm/train.sbatch
sbatch -p <PARTITION_CPU> -N 1 -n 8 --export=ALL,RUN_NAME=cl_detb_small_mpi_np8,TRAIN_CONFIG=configs/small.cfg,TRAIN_MINUTES=60,TRAIN_ARGS="--max_steps 200 --batch_size 4" scripts/slurm/train.sbatch
sbatch -p <PARTITION_CPU> -N 1 -n 8 --export=ALL,RUN_NAME=cl_sync_small_mpi_np8,TRAIN_CONFIG=configs/small.cfg,TRAIN_MINUTES=60,TRAIN_ARGS="--max_steps 200 --batch_size 4 --sync_check_every 1" scripts/slurm/train.sbatch
```

`--batch_size 4` keeps the global batch at 32 (4 × 8 ranks).

Dry-run in the container, on `smoke` at np 2: both runs reached step 200,
and the two comparisons below printed "identical".

```bash
for r in cl_deta_smoke_mpi_np2 cl_detb_smoke_mpi_np2; do CLUSTER_ENV=scripts/slurm/cluster.env.local RUN_NAME=$r TRAIN_CONFIG=configs/smoke.cfg TRAIN_MINUTES=30 TRAIN_ARGS="--max_steps 200 --sync_check_every 1" bash scripts/slurm/train.sbatch; done
D=runs/slurm-dryrun
cut -d, -f1-7 $D/cl_deta_smoke_mpi_np2/log.csv | cmp - <(cut -d, -f1-7 $D/cl_detb_smoke_mpi_np2/log.csv) && echo "log.csv columns 1-7 identical"
cmp $D/cl_deta_smoke_mpi_np2/ckpt_latest.bin $D/cl_detb_smoke_mpi_np2/ckpt_latest.bin && echo "ckpt_latest.bin identical"
```

On the M2000M machine the same pair also ran on the GPU build, with two
ranks sharing the one GPU, and both comparisons printed "identical":

```bash
for r in cl_deta_smoke_mpi_cuda_np2 cl_detb_smoke_mpi_cuda_np2; do CLUSTER_ENV=scripts/slurm/cluster.env.local TRAIN_VERSION=mpi_cuda RUN_NAME=$r TRAIN_CONFIG=configs/smoke.cfg TRAIN_MINUTES=30 TRAIN_ARGS="--max_steps 200 --sync_check_every 1" bash scripts/slurm/train.sbatch; done
```

If the cluster pair differs:
1. Pin OpenMPI's allreduce algorithm in `cluster.env` (D-M10:
   `OMPI_MCA_coll_tuned_use_dynamic_rules=1`,
   `OMPI_MCA_coll_tuned_allreduce_algorithm=<n>`).
2. Record it in DECISIONS.
3. Repeat the pair.

### 4. Choosing `max_steps` and `max_minutes`

#### Fixed-budget runs (M5.5, ROADMAP_MPI.md §7 item 8)

This is the B6.5 procedure, applied per version on the cluster.

- **Budget.** All four versions train `small` for the same `M` minutes
  (`TRAIN_MINUTES=M`; B6.5 used 30). The budget is fixed before the
  first run and recorded in DECISIONS.
- **Global batch.** The global batch stays 32, as in every strong-scaling
  row, so the lr is unchanged (§7 item 9). MPI runs pass
  `--batch_size $((32 / N))`. A run at another global batch states its lr.
- **max_steps.** Each version's `max_steps` is set so its cosine finishes
  inside the budget: `floor(0.97 × M × 60,000 / W-A median ms)`.
  - The median comes from that version's committed cluster CSV at the
    world size used: the median of the last three rows' `median_step_ms`.
  - For `mpi` and `mpi_cuda`, use the `_np<N>_strong` CSV of the chosen
    world size N: the fastest row of the T-M3 table, or the team's choice.
- **Validation and checkpoints.** Validation only at the end
  (`--eval_every <max_steps>`). Checkpoint only at the end
  (`--ckpt_every 0`; the budget stop still writes one).
- **Order.** One run after another on exclusive nodes.
  - Never resume a budget run: a resumed job would get `M` more minutes.
    Submit with `--no-requeue`.
  - If a run is interrupted, delete its run directory and run it again.
  - Give the job `--time` = M + 20 minutes (start-up, data staging, final
    validation).

Dry-run in the container: B6.5's numbers from the committed M2000M CSVs.
The two `awk` lines print 9591 and 437, B6.5's G and S.

```bash
MS=$(tail -n 3 bench/cuda_post-b62_W-A.csv | cut -d, -f7 | sort -g | sed -n 2p)   # 182.045
awk -v ms="$MS" -v min=30 'BEGIN { print int(0.97 * min * 60000 / ms) }'
MS=$(tail -n 3 bench/serial_i7-6820HQ_W-A.csv | cut -d, -f7 | sort -g | sed -n 2p)  # 3987.240
awk -v ms="$MS" -v min=30 'BEGIN { print int(0.97 * min * 60000 / ms) }'
```

**Cluster only**. `S`, `C`, `P` and `Q` are the four `max_steps` from the
formula. `N` is the MPI world size and `G` the GPU count.

```bash
sbatch -p <PARTITION_CPU> --exclusive --no-requeue -N 1 -n 1 --time=<M+20> --export=ALL,TRAIN_VERSION=serial,RUN_NAME=cl_budget<M>_small_serial_np1,TRAIN_CONFIG=configs/small.cfg,TRAIN_MINUTES=<M>,TRAIN_ARGS="--max_steps <S> --eval_every <S> --ckpt_every 0" scripts/slurm/train.sbatch
sbatch -p <PARTITION_GPU> --exclusive --no-requeue -N 1 -n 1 --gres=<GPU_GRES> --time=<M+20> --export=ALL,TRAIN_VERSION=cuda,RUN_NAME=cl_budget<M>_small_cuda_np1,TRAIN_CONFIG=configs/small.cfg,TRAIN_MINUTES=<M>,TRAIN_ARGS="--max_steps <C> --eval_every <C> --ckpt_every 0" scripts/slurm/train.sbatch
sbatch -p <PARTITION_CPU> --exclusive --no-requeue -N <nodes> -n <N> --time=<M+20> --export=ALL,TRAIN_VERSION=mpi,RUN_NAME=cl_budget<M>_small_mpi_np<N>,TRAIN_CONFIG=configs/small.cfg,TRAIN_MINUTES=<M>,TRAIN_ARGS="--max_steps <P> --eval_every <P> --ckpt_every 0 --batch_size <32/N>" scripts/slurm/train.sbatch
sbatch -p <PARTITION_GPU> --exclusive --no-requeue -N 1 -n <G> --gres=<GPU_GRES> --time=<M+20> --export=ALL,TRAIN_VERSION=mpi_cuda,RUN_NAME=cl_budget<M>_small_mpi_cuda_np<G>,TRAIN_CONFIG=configs/small.cfg,TRAIN_MINUTES=<M>,TRAIN_ARGS="--max_steps <Q> --eval_every <Q> --ckpt_every 0 --batch_size <32/G>" scripts/slurm/train.sbatch
```

A CUDA build in the T-M5 attention mode replaces `cuda`/`mpi_cuda` with
the causal binaries once M3.6 exists.

#### Large-dataset runs (M5.6)

The preset, epochs and global batch come from T-M4. Runs are split across
jobs and resumed (`train.sbatch`).

- **max_steps** = epochs × steps per epoch. Steps per epoch =
  `floor(floor((train_tokens − 1) / T) / gB)` (`src/data/dataset.cpp`).
  - The authoritative value is the `# steps_per_epoch:` line that `train`
    writes to `manifest.txt` for the run's global batch.
  - `max_steps` is fixed before the first job, because the cosine spans
    it, and never changed between jobs.
- **max_minutes** is per job, not per run. `train.sbatch` sets it to the
  job's minutes left minus `TRAIN_MARGIN_MIN`.
  - The default margin of 10 min covers start-up, the final validation and
    the checkpoint. Raise it for presets whose validation takes longer.
  - Submit with the partition's longest `--time` (from the survey).
- **Jobs needed** = ceil(max_steps × step ms / 60,000 / (job minutes −
  margin)), with the step ms from the matching bench CSV.
  `TRAIN_AUTO_REQUEUE=1` requeues the job after each time-budget stop;
  otherwise resubmit by hand.
- **ckpt_every** is set so that a crash loses at most about 15 minutes:
  `floor(15 × 60,000 / step ms)`. Log every 50 steps and validate every
  500 (as B6.5), so `log.csv` stays small enough to commit.
- **Same settings in every job.** Keep the same `TRAIN_VERSION`,
  `TRAIN_CONFIG`, `TRAIN_ARGS`, `RUN_NAME`, rank count, geometry and
  `DATA_DIR`.
  - The checkpoint enforces only the seed, T and global batch. It does not
    record the training file (DECISIONS, M4.1), so a changed `DATA_DIR`
    would resume silently on other data.
  - A job finding the run complete exits 0.

Dry-run in the container:
- B6.5's full `small` epoch on the M2000M as the example. The first line
  prints 56620; the fourth prints 4943; the fifth prints "172 min of
  steps, 1 jobs", against B6.5's measured 2 h 54 min.
- The `grep` prints the manifest line of a dry-run run (1811848 at
  gB 8, T 32), which the second `awk` reproduces.

```bash
awk -v tok=463833312 -v t=256 -v gb=32 'BEGIN { printf "%d\n", int(int((tok - 1) / t) / gb) }'
grep steps_per_epoch runs/slurm-dryrun/smoke-mpi-np2/manifest.txt
awk -v tok=463833312 -v t=32 -v gb=8 'BEGIN { printf "%d\n", int(int((tok - 1) / t) / gb) }'
awk -v ms=182.045 'BEGIN { print int(15 * 60000 / ms) }'
awk -v steps=56620 -v ms=182.045 -v job=480 -v margin=10 'BEGIN { m = steps * ms / 60000; n = m / (job - margin); printf "%.0f min of steps, %d jobs\n", m, (n == int(n)) ? n : int(n) + 1 }'
CLUSTER_ENV=scripts/slurm/cluster.env.local TRAIN_CONFIG=configs/smoke.cfg TRAIN_MINUTES=0.05 TRAIN_ARGS="--max_steps 100000 --eval_every 1000 --val_batches 4" bash scripts/slurm/train.sbatch
```

The last command is the resumable job itself. Run twice, the first job
stopped on its budget at step 98 with a checkpoint and the second resumed
98 → 204 (M4.1).

**Cluster only** (`<P>` = max_steps, `<K>` = ckpt_every, `<B>` = per-rank
batch):

```bash
sbatch -p <PARTITION_GPU> -N 1 -n <G> --gres=<GPU_GRES> --time=<partition max> --export=ALL,TRAIN_VERSION=mpi_cuda,RUN_NAME=cl_full_<preset>_mpi_cuda_np<G>,TRAIN_CONFIG=configs/<preset>.cfg,TRAIN_AUTO_REQUEUE=1,TRAIN_ARGS="--max_steps <P> --batch_size <B> --log_every 50 --eval_every 500 --ckpt_every <K>" scripts/slurm/train.sbatch
bin/mpi-cuda-float/eval --ckpt <RUNS_DIR>/cl_full_<preset>_mpi_cuda_np<G>/ckpt_<P>.bin
```

- **Placement.** Run `eval` inside a job on a GPU node, or with any build
  after copying the checkpoint back.
- **Vocabulary.** It reads `data/vocab_map.txt`, which must belong to the
  same `prepare_data` output as the token files.
- **Preset placeholders.** Set the preset's placeholder keys (`max_steps`,
  `warmup_steps`, `eval_every`, `ckpt_every`; see the config header) on
  the command line, and state the lr in the record.

### 5. Recording

#### Fixed-budget table (M5.5)

**Run 2026-12-06** on `m2000m-2n` (two laptops, each an i7-6820HQ and a
Quadro M2000M with driver 580.178.04; one 100 Mb/s wired link; Open MPI
5.0.9 with the TCP path pinned, `--bind-to core`), clean builds at
`b4e0908`, 10:08–15:05, one run after another on idle nodes. Budget **30
minutes** per run (`TRAIN_MINUTES=30`), `small` and `base`; global batch 32
in every run (MPI: `--batch_size 32/N`), so the presets' lr and warmup
(200 steps) are unchanged. `max_steps` = floor(0.97 × 1,800,000 / W-A or
W-B median ms) from the M5.4 strong-scaling rows of the same version and
geometry (DECISIONS). GPU runs use causal-tile attention (T-M5); serial
and `mpi` compute the causal triangle.

| Preset | Version | World (geometry) | B per rank | max_steps | Last step | Stopped by budget | tokens_seen | Final val loss (ppl) | Median step ms | Tokens ÷ serial |
|---|---|---|---|---|---|---|---|---|---|---|
| small | serial | 1 | 32 | 461 | 461 | no (`done:` 1750.8 s) | 3,776,512 | 3.6567 (38.73) | 3722.9 | 1.00× |
| small | mpi | 4 (1n × 4r) | 8 | 1,427 | 1,427 | no (1753.5 s) | 11,689,984 | 2.9058 (18.28) | 1220.5 | 3.10× |
| small | mpi | 8 (2n × 4r) | 4 | 1,115 | 1,115 | no (1754.3 s) | 9,134,080 | 3.0492 (21.10) | 1568.5 | 2.42× |
| small | mpi_cuda_causal | 2 (2n × 1r) | 16 | 2,551 | 2,551 | no (1748.9 s) | 20,897,792 | 2.6249 (13.80) | 684.0 | 5.53× |
| small | cuda_causal | 1 | 32 | 11,198 | 11,198 | no (1751.0 s) | 91,734,016 | **2.2286 (9.29)** | 156.3 | 24.29× |
| base | serial | 1 | 32 | 157 | 157 | no (1809.4 s) † | 1,286,144 | 4.2880 (72.82) | 10978.8 | 1.00× |
| base | mpi | 4 (1n × 4r) | 8 | 501 | 501 | no (1763.2 s) | 4,104,192 | 3.3237 (27.76) | 3466.5 | 3.19× |
| base | mpi | 8 (2n × 4r) | 4 | 350 | 350 | no (1752.9 s) | 2,867,200 | 3.6006 (36.62) | 4970.9 | 2.23× |
| base | mpi_cuda_causal | 2 (2n × 1r) | 16 | 541 | 541 | no (1747.8 s) | 4,431,872 | 3.2625 (26.11) | 3226.9 | 3.45× |
| base | cuda_causal | 1 | 32 | 4,334 | 4,334 | no (1748.5 s) | 35,504,128 | **2.0556 (7.81)** | 402.8 | 27.61× |
| large | cuda_causal | 1 | 32 | 1,935 | 1,935 | no (1781.6 s) | 15,851,520 | 2.2327 (9.33) | 901.4 | — |
| huge | cuda_causal | 1 | 24 | 1,338 | 1,338 | no (1817.7 s) † | 8,220,672 | 2.4357 (11.42) ‡ | 1303.6 | — |

- **Every run reached `max_steps` inside the budget** (no `time budget ...
  reached` line), so every cosine schedule completed. † Serial `base`'s
  `done:` includes the final validation after the last step (157 steps ×
  about 11.0 s = about 1724 s of training).
- **`large` and `huge`** (added 2026-12-09, plan B4): run on node b's
  M2000M (driver 580.178.04, `b4e0908` binaries), 01:23–02:24, one after
  the other. `max_steps` = floor(0.97 × 1,800,000 / node b bench median:
  901.877 ms `large`, 1,304.352 ms `huge`); `huge` at gB 24 (its memory
  limit, T-M4) with lr 4e-4 (M5.6 sweep). **Warmup 200 / 267 steps**, M5.5's
  1.6 M warmup tokens, instead of the configs' 500 / 667 (DECISIONS). No
  serial row exists for these presets. † `huge`'s `done:` includes the final
  validation (1,338 × 1.3036 s ≈ 1,744 s of training). ‡ `huge`'s val set is
  the first 480 val chunks (gB 24), not 640. **Reading:** at 30 minutes, the
  bigger models see fewer tokens and do worse: `base` 2.056 < `small` 2.229
  < `large` 2.233 < `huge` 2.436 (one GPU each). After a full epoch the
  order reverses (M5.6).
- **Serial `base` ends inside warmup:** 157 steps < 200 warmup steps, so
  its lr never reached the peak and never decayed. The presets' warmup was
  kept for every version (one recipe, as B6.5); serial `base` is therefore
  limited by its schedule as well as its tokens.
- **Reading:** at a fixed budget the val loss follows the tokens seen. One
  GPU sees 24–28× the serial tokens and reaches the lowest loss of each
  preset; `base` on one GPU (2.056) beats `small` on one GPU (2.229).
  `mpi` np 8 across the link sees fewer tokens than np 4 on one node, and
  two GPUs across the link fewer than one GPU (M5.4: the 100 Mb/s
  allreduce dominates). The two-GPU `small` run held the link's fast level
  (684.0 ms, M5.4 median 684.2); `base` the slower level (3226.9 ms, M5.4
  median 3221.6).
- **Step times** match the M5.4 bench medians within 0.5% for every
  parallel run (largest: `mpi` np 4 `base`, 3466.5 vs 3481.2 ms). Serial
  trained 1.7% (`small`, 3722.9 vs 3786.6 ms) and 1.0% (`base`, 10978.8
  vs 11088.1 ms) faster than its bench rows.
- **Files:** `docs/runs/m55_budget30_<version>[_np<N>]_<preset>/`
  (`log.csv`, `manifest.txt`, `curves.svg`). In the committed manifests
  the cluster's private `out_dir` line reads `out_dir=<RUNS_DIR>`; nothing
  else was changed. The run names differ from §2's `cl_budget<M>_...`
  pattern (DECISIONS).

#### Large-dataset table (M5.6)

**Runs started 2026-12-06** (T-M4, DECISIONS): two single-GPU
`cuda_causal` runs at the same time on `m2000m-2n`, one per node (Quadro
M2000M, driver 580.178.04; binaries built at `b4e0908`). One epoch of the
full train set (463,833,312 tokens) each.

| Run | Node | Preset, gB, lr (warmup) | Steps | Tokens | Jobs | Wall time (sum of `done:`) | Median step ms | Final val loss (ppl) | Best val loss (step) |
|---|---|---|---|---|---|---|---|---|---|
| `cl_full_large_cuda_causal_np1` | a | `large`, 32, 5e-4 (500) | 56,620 | 463,831,040 | 1 | 51,903.7 s (14 h 25 min) | 901.3 | **1.4787 (4.39)** | 1.4783 (56,500) |
| `cl_full_huge_cuda_causal_np1` | b | `huge`, 24, 4e-4 (667; lr from the sweep, DECISIONS) | 75,493 | 463,828,992 | 2 (stowed, resumed) | 106,910.9 s (29 h 42 min): 57,426 s first job (launch to stop, no `done:`) + 49,484.9 s `done:` | 1,304.0 | **1.3598 (3.90)**\* | 1.3598 (75,493)\* |

- **`large`:** 17:47 on 12-06 to 08:13 on 12-07, exit 0; reached
  `max_steps` inside its 1,080-minute budget. Validation every 500 steps
  (114 evals), a checkpoint every 988 steps (about 15.1 min apart; 1.1 s
  each on node a's local disk). Files: `docs/runs/cl_full_large_cuda_causal_np1/`
  (`log.csv`, `manifest.txt`, `curves.svg`, `samples_56620.txt`).
- **`huge`:** first job 19:23:44 on 12-06; **stowed** (stopped with
  SIGTERM, exit 143) at 11:20:50 on 12-07, right after the checkpoint at
  step 40,592, to free node b; **resumed** 17:34:30 on 12-07 from
  `ckpt_latest.bin` (byte-identical to `ckpt_40592.bin`), same node,
  checkout, binary and settings; `train.sbatch` dropped the `log.csv` rows
  after the checkpoint (none: the last row was 40,550). Finished 07:19:20 on
  12-08, exit 0, reached `max_steps` inside its 2,100-minute budget.
  Validation every 500 steps (151 evals), a checkpoint every 688 steps
  (about 15 min apart; 64.3 s median each, written over node b's 100 Mb/s
  link to node a's disk; included in the wall time, not in step ms). Median
  step 1,304.0 ms (bench 1,304.4 ms, `bench/cuda_causal_m2000m-2n-nodeb_huge_B24.csv`).
  Files: `docs/runs/cl_full_huge_cuda_causal_np1/` (`log.csv`,
  `manifest.txt` from the resumed job, `curves.svg`, `samples_75493.txt`).
  Samples: `bin/cuda-causal-float/eval --ckpt <RUNS_DIR>/cl_full_huge_cuda_causal_np1/ckpt_75493.bin`
  on node b's GPU (52 s, most of it reading the checkpoint over NFS), the
  B6.5 prompts and settings; milestone
  **`cuda_causal@m2000m_2n-huge-step75493`**, not yet scored.
- \***`huge`'s val set is smaller:** validation uses the first
  `val_batches × gB` chunks, so `huge` at gB 24 is scored on the first 480
  val chunks (122,880 tokens), `large` and the other presets at gB 32 on the
  first 640. The two val losses are not on the same set; state this next
  to any comparison.
- **Samples** (`bin/cuda-causal-float/eval --ckpt <RUNS_DIR>/cl_full_large_cuda_causal_np1/ckpt_56620.bin`,
  on node a's GPU, 12 s): `samples_56620.txt`, `# prompts: eval/prompts.txt
  | 10 prompts | fnv1a64 51700c15ae06f2f6`, the same prompts and settings
  as the B6.5 samples. In the committed copies, the manifest's `out_dir`
  and the samples' `# checkpoint:` path read `<RUNS_DIR>` in place of the
  cluster's private run directory; nothing else was changed.
- **Scoring:** two raters score the 10 temperature-0.8 completions with
  `eval/RUBRIC.md`, milestone **`cuda_causal@m2000m_2n-large-step56620`**
  (§2). Not yet scored.

How to fill the columns:
- Last step, `tokens_seen`, final val loss and ppl: the last row of
  `log.csv` (`tail -n 1 log.csv | cut -d, -f1,2,4,5`).
- Median step ms: the median of the logged `step_ms` (column 9):
  `tail -n +2 log.csv | cut -d, -f9 | sort -g | awk '{ a[NR] = $1 } END { print a[int((NR + 1) / 2)] }'`.
- Stopped by budget: the console's `time budget ... reached` line.

All three commands were dry-run on a container run. On the cluster, the
wall time of a resumed run is the sum of its jobs' `done:` lines.

#### Second epochs (`docs/EPOCH2.md`)

A second pass over the same train set, resumed from the epoch-1 final
checkpoint with a fresh cosine: `--warmup_steps E1 --max_steps 2·E1 --lr
<restart peak>` (no warmup ramp; the loader continues into epoch 1 with its
next permutation). The restart peak comes from a 2,000-step sweep
(DECISIONS). Same node, binary (`b4e0908`) and checkout (`7de348d`) as epoch 1.

| Run | Node | Restart peak (`warmup_steps`) | Steps | Tokens (both epochs) | Wall time (`done:`) | Median step ms (epoch 2) | Epoch-1 val | Epoch-2 final val (ppl) | Gain | Best val (step) |
|---|---|---|---|---|---|---|---|---|---|---|
| `cl_ep2_large_cuda_causal_np1` | a | 1e-4 (56,620) | 56,621–113,240 | 927,662,080 | 52,149.8 s (14 h 29 min) | 905.2 | 1.4787 | **1.4352 (4.20)** | −0.0435 | 1.4352 (113,240) |
| `cl_ep2_base_cuda_causal_np1` | b | 1.27e-4 (56,620) | 56,621–113,240 | 927,662,080 | 23,332.7 s (6 h 29 min) | 400.4 | 1.6451 | **1.6031 (4.97)** | −0.0420 | 1.6029 (112,500) |
| `cl_ep2_small_cuda_causal_np1` | b | 2.12e-4 (56,620) | 56,621–113,240 | 927,662,080 | 8,961.5 s (2 h 29 min) | 155.2 | 2.0375 | **2.0029 (7.41)** | −0.0346 | 2.0022 (112,500) |
| `cl_ep2_huge_cuda_causal_np1` (epoch 1 + 53,460/75,493 of epoch 2) | a | 8.5e-5 (75,493) | 75,494–128,953 | 792,287,232 | 70,921.0 s (19 h 42 min) | 1305.2 | 1.3598 ‡ | **1.3175 (3.73)** ‡ | −0.0423 | 1.3172 (128,500) |

- **`large`:** 20:15:37 on 12-07 to 10:44:50 on 12-08, exit 0, inside its
  1,000-minute budget. Val rose to 1.5036 (step 58,500) after the restart,
  fell below epoch 1's 1.4787 at step 80,500, and was flat for the last
  ~1,500 steps (1.4355 → 1.4352). `log.csv` holds both epochs. Files:
  `docs/runs/cl_ep2_large_cuda_causal_np1/` (`log.csv`, `manifest.txt`,
  `curves.svg`, `samples_113240.txt`; the private run directory reads
  `<RUNS_DIR>`). Samples on node a's GPU (12 s); milestone
  **`cuda_causal@m2000m_2n-large-ep2-step113240`**, not yet scored.
- **`base`:** 13:45:12 to about 20:15 on 12-08, inside its 450-minute
  budget; epoch 1 is `cuda_base_full` (B6, node a's local runs, staged into
  `<RUNS_DIR>` with matching sha256; its checkpoint predates the data hashes,
  so the resume warns, as expected). Val rose to 1.6748 (step 58,500) after
  the restart and went below epoch 1's 1.6451 at step 82,500. The job log's
  last line does not record the exit status (a quoting slip in the launch
  command wrote `$?` literally); the `done: 113240 steps` line and
  `train.sbatch`'s "at step 113240 of 113240" show it completed. Files:
  `docs/runs/cl_ep2_base_cuda_causal_np1/` (`log.csv`, `manifest.txt`,
  `curves.svg`, `samples_113240.txt`). Samples on node b's GPU; milestone
  **`cuda_causal@m2000m_2n-base-ep2-step113240`**, not yet scored.
- **`small`:** 22:38:35 on 12-08 to 01:07:59 on 12-09, exit 0, inside its
  180-minute budget; epoch 1 is `cuda_small_full` (B6), staged like `base`.
  Val rose to 2.0697 (step 58,500) after the restart and went below epoch
  1's 2.0375 at step 86,000. Files: `docs/runs/cl_ep2_small_cuda_causal_np1/`
  (`log.csv`, `manifest.txt`, `curves.svg`, `samples_113240.txt`). Samples
  on node b's GPU; milestone **`cuda_causal@m2000m_2n-small-ep2-step113240`**,
  not yet scored.
- **`huge`** (partial epoch 2): 11:33:17 on 12-08 to 07:15:21 on 12-09,
  inside its 1,331-minute budget. Only K = 53,460 of epoch 2's 75,493 steps
  fit before the 12-09 deadline, so the cosine ran from 8.5e-5 to its floor
  over those 53,460 steps (`--max_steps 128953`); the model saw about 71% of
  the train set a second time. ‡ Val is on the first 480 val chunks (gB 24),
  like epoch 1, not the 640 of the gB 32 rows. Val rose to 1.3878 (step
  81,000) after the restart and went below epoch 1's 1.3598 at step 100,000.
  The job log's exit line is literal (the same quoting slip as `base`); the
  `done: 128953 steps` line and `train.sbatch`'s "at step 128953 of 128953"
  show it completed. Files: `docs/runs/cl_ep2_huge_cuda_causal_np1/`
  (`log.csv`, `manifest.txt`, `curves.svg`, `samples_128953.txt`). Samples
  on node a's GPU; milestone **`cuda_causal@m2000m_2n-huge-ep2-step128953`**,
  not yet scored.

### 6. What to copy back

Copy back only public facts: no account names, user names or host names
(CLAUDE.md §1.7). The job logs (`slurm-*.out`) print host names, so quote
lines from them; never commit them.

| From | To | Task |
|---|---|---|
| `survey.sh` report (default mode, already scrubbed); cluster OpenMPI version | DECISIONS; THIRD_PARTY | M5.1 |
| job-header lines: commit, `cluster:`, `slurm:` geometry, CPU, compiler, OpenMPI, nvcc, GPU, driver, compute capability | DECISIONS (each M5.2–M5.4 entry) | all |
| `== ... passed, ... failed` summaries of build/test jobs; TF32 check | DECISIONS | M5.2 |
| `runs/equiv-<B>/report_np<np>_<nodes>n.txt` tables; determinism `cmp` results; sync-check run outcome | DECISIONS | M5.3 |
| `bench/*_<TAG>_*.csv` and their `.manifest.txt`, `bench/allreduce_*_<TAG>.csv`, as written | `bench/` (committed unchanged) | M5.4 |
| tables computed from those CSVs | `docs/PROFILE_MPI.md`, speedup tables | M5.4 |
| `RUNS_DIR/<RUN_NAME>/{log.csv,manifest.txt}` and the curve plot | `docs/runs/<RUN_NAME>/`; the tables above | M5.5, M5.6 |
| `samples_<step>.txt` from `eval` | `docs/runs/<RUN_NAME>/`; scores in `eval/scores.csv` | M5.6 |

- **speedup.sh, scaling.sh.** Since M5.4, `scripts/speedup.sh` also reads
  the cluster `machine_id` form and MPI versions (`VERSION`, `SUFFIX`;
  same cluster and CPU model required), and `scripts/scaling.sh` prints
  the strong and weak scaling tables (§7 items 4, 5). The commands are in
  `docs/PROFILE_MPI.md`.
- **Never copy back:** checkpoints (except temporarily, for `eval`),
  `cluster.env`, whole `slurm-*.out` files, or container or oversubscribed
  timings.

After copying a run's directory back to `RUNS_DIR` here, plot it and stage
it for commit. This was dry-run on a container run; the copy into
`docs/runs/` was removed again, since container runs are never committed.

```bash
RUNS_DIR=runs/slurm-dryrun RUN=cl_deta_smoke_mpi_np2
python3 dev_only/plot_log.py "$RUNS_DIR/$RUN/curves.svg" "$RUNS_DIR/$RUN/log.csv"
mkdir -p "docs/runs/$RUN" && cp "$RUNS_DIR/$RUN"/{log.csv,manifest.txt,curves.svg} "docs/runs/$RUN/"
```
