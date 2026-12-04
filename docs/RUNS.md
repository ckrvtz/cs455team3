# Real training runs

Instructions and records for the long serial runs (ROADMAP P5.2) and the
serial-vs-CUDA benchmark comparison (ROADMAP_CUDA.md B6.4), the fixed-budget
comparison and the full-dataset CUDA runs (B6.5). A run is recorded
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
