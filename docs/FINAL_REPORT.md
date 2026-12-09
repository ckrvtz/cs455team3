# TinyStories Transformer: Four Implementations Compared

As of 2026-12-09. Draft for the final presentation; the team's story scores for `base`, `large` and `huge` are still pending. Markdown copy of the team's Claude Doc; edit the doc, then re-export here.

## Preface: the model

A **transformer language model** reads a sequence of tokens (pieces of words) and, at every position, predicts a probability for each possible next token. Training shows it real text and nudges its weights so that the actual next token becomes more likely. Generation runs it repeatedly: predict, sample a token, append it, predict again.

**How it works.** Each token starts as a vector of numbers (an *embedding*) plus a vector for its position. The vectors then pass through a stack of identical *blocks*. Each block has two parts, and each part adds its result back onto its input (a *residual* connection):

- **Attention** lets every position gather information from earlier positions. Each position forms a query, a key and a value; the match between its query and each earlier key decides how much of that position's value it takes. *Causal* masking hides later positions, so the model cannot see the token it must predict. Several *heads* do this in parallel, each looking for different relations.
- **The MLP** (a two-layer feed-forward network) then transforms each position on its own.

After the last block, a final projection gives a score for each word in the vocabulary, and a softmax turns the scores into probabilities. The training loss is the cross-entropy: the negative log-probability of the true next token, averaged over all positions.

**This project's model** is a GPT-2-style decoder written from scratch in C++ and CUDA, with no machine-learning framework:

- **Tokens.** A C++ reimplementation of the GPT-Neo byte-level BPE tokenizer, checked token for token against the reference. The vocabulary has 10,000 entries: `<unk>`, an end-of-story token, and the 9,998 most frequent tokens in the TinyStories training text. Sequences are 256 tokens long.
- **Layers.** Learned token and position embeddings; then per block: LayerNorm → one fused projection to queries, keys and values → causal multi-head attention (head size 32) → output projection → residual add; LayerNorm → linear layer to 4× the width → GELU → linear layer back → residual add. A final LayerNorm and an output layer that shares its weights with the token embedding ("tied") produce the scores.
- **Sizes.** The presets differ only in depth and width: `small` 2 blocks × 128 wide (1.7 M parameters), `base` 4 × 256 (5.8 M), `large` 6 × 384 (14.6 M), `huge` 8 × 512 (30.5 M).
- **Learning.** Every backward pass (the gradient of the loss with respect to each weight) is written by hand, next to its forward op, and checked against finite differences and float64 PyTorch reference files. Weights are updated with AdamW, with gradient clipping and a warm-up then cosine learning-rate schedule.
- **One model, four builds.** The math is a small set of kernels (embedding, LayerNorm, matmul, attention, GELU, residual, softmax + cross-entropy, AdamW) behind one interface. Serial C++ and CUDA each implement that interface, and MPI adds one gradient average per step. Everything above the kernels, from the model wiring to the training loop, is the same code in every build, which is what makes the comparisons below like for like.

The code guide (`docs/CODE_GUIDE.md`) walks through each of these pieces file by file.

**The pipeline at a glance.** The flow chart traces one path through the code, from the raw TinyStories text to generated and scored stories. It has five stages: tokenizing the dataset, setting up a run, the training step loop (with the layers inside `model_forward`), the run outputs, and the generation and evaluation loop. Each box names the function or file in the repository that does the work.

![Flow chart of the project: dataset ingestion and tokenization, run setup, the training-step loop with the model's layer stack, run outputs, and the generation and evaluation loop](report_figures/model_pipeline.png)

## Summary

One GPU is the fastest way to train this model on our hardware. It trains the `base` model 27.5× faster than one CPU core on the same laptop. MPI across four cores of one laptop gives 3.2×. Across our two laptops, the 100 Mb/s link makes both MPI builds slower than they are inside one node.

- **All four builds compute the same model.** Every build passes the same test suite. Each MPI build agrees with serial under the ROADMAP §10 tolerances (worst step-0 loss rel error 4.0e-10, worst gradient rel-L2 2.6e-06, limits 1e-4 and 1e-3).
- **Serial + MPI** scales well inside one laptop: 3.1× (`small`) and 3.2× (`base`) at 4 ranks. Spreading 8 ranks over both laptops drops it to 2.4× and 2.2×, because communication takes 61–65% of each step.
- **CUDA + MPI** across the two laptops runs at 0.13–0.23× of one GPU. The gradient allreduce over the link (0.6–3.0 s per step) costs more than the GPU's whole step (0.16–0.40 s).
- **On a gigabit link** (estimate): two GPUs would run `small` about 1.34× faster than one GPU and `base` at about 0.98× of one GPU. Communication would still not be hidden behind compute. Eight CPU ranks across both laptops would reach about 5.2–5.3× serial, against 2.2–2.4× measured.
- **Large-dataset runs:** the cluster therefore trains its biggest models as two independent one-GPU runs, one per laptop. After one epoch `large` reached val loss 1.4787 and `huge` 1.3598 (on a smaller validation set); a second epoch took `large` to 1.4352.

## Setup

Every number below comes from committed benchmark CSVs and run logs on one hardware type: an Intel Core i7-6820HQ laptop (4 cores) with an NVIDIA Quadro M2000M (4 GB, sm_50, driver 580.178.04).

- **Cluster:** two such laptops joined by one 100 Mb/s wired link (about 11.8 MB/s of TCP payload), running Open MPI 5.0.9 and nvcc 12.9. Jobs start through `mpirun` over ssh from a hostfile; there is no Slurm.
- **Model:** a GPT-style decoder trained on TinyStories, vocabulary 10,000, context 256, tied output head.
- **Workloads** (ROADMAP §12): W-A = `small` (2 layers, width 128, 1.71 M params); W-B = `base` (4 layers, width 256, 5.79 M params). Global batch 32. Each benchmark discards 3 warm-up steps and reports the median of 3 runs.
- **Scaling modes:** strong scaling keeps the global batch at 32 (32/N per rank). Weak scaling keeps 32 per rank.

| Build | What runs | Attention |
| --- | --- | --- |
| serial | one CPU core | computes only the causal lower triangle |
| CUDA | one GPU; cuBLAS for the matrix products, own kernels for the rest | full tile (cuBLAS) or causal tile |
| serial + MPI | one rank per CPU core | causal triangle |
| CUDA + MPI | one rank per GPU, gradients staged through host memory | full tile or causal tile |

## Correctness

The four builds train the same model to within float rounding: every parallel build passed the serial-equivalence protocol at every world size tried.

- **One suite for every build:** 36 tests on the CPU builds and 39 on the CUDA builds. They cover a finite-difference gradient check in double precision (limit 1e-6), PyTorch float64 golden files (the float `tiny` case: loss rel error 8.4e-9), initial loss ≈ ln(10000), overfit-one-batch, causality, exact parameter counts and bit-exact checkpoint resume.
- **Same results on the cluster:** each suite passed on both laptops, in float and double, as did the multi-rank MPI tests at 2, 4 and 8 ranks.
- **Equivalence protocol** (ROADMAP §10, `make equiv`): it compares serial at global batch 32 with each parallel build at the same global batch on `smoke` and `small`. Limits: step-0 loss rel < 1e-4, per-tensor gradient rel-L2 < 1e-3, validation loss after 100 steps within 1%. Each report also checks resume in both directions (serial → parallel and back).

| Comparison | Geometry | Worst step-0 loss rel | Worst grad rel-L2 | Worst 100-step val rel | Result |
| --- | --- | --- | --- | --- | --- |
| serial vs CUDA | 1 GPU | 1.2e-09 | 2.4e-06 | 3.4e-03 | PASS |
| serial vs serial + MPI | 2, 4 ranks (1 node); 2, 4, 8 ranks (2 nodes) | 0 | 1.9e-06 | 4.3e-07 | PASS |
| serial vs CUDA + MPI (full tile) | 2 GPUs, one per node | 1.2e-09 | 2.6e-06 | 1.0e-06 | PASS |
| serial vs CUDA + MPI (causal tile) | 2 GPUs, one per node | 1.2e-09 | 2.6e-06 | 1.0e-06 | PASS |

- **Determinism:** two `small` runs of 200 steps on 8 ranks across both laptops gave bit-identical logs and checkpoints, and so did two 2-GPU CUDA + MPI runs.
- **Rank agreement:** a per-step hash check found all ranks holding bit-identical parameters after every step.
- **Singleton MPI = serial:** a 1-rank MPI run is bit-identical to the serial build, because the size-1 collectives do nothing.

## Serial vs CUDA on one laptop

On one laptop, the GPU runs a training step 24–28× faster than one CPU core: 155.9 ms against 3786.6 ms for `small`.

| Build | Attention | W-A `small` step (ms) | Speedup | W-B `base` step (ms) | Speedup |
| --- | --- | --- | --- | --- | --- |
| serial | causal triangle | 3786.6 | 1.0× | 11088.1 | 1.0× |
| CUDA | full tile (cuBLAS) | 170.5 | 22.2× | 449.0 | 24.7× |
| CUDA | causal tile | 155.9 | 24.3× | 402.8 | 27.5× |

These rows were measured on cluster node a. The earlier Phase B benchmark on the same model of laptop gave 20.7× (W-A) and 24.0× (W-B), before the causal-tile kernels existed.

- **Same 30 minutes of training (`small`, B6.5):** CUDA saw 21.95× the tokens of serial (78.6 M against 3.6 M). It reached val loss 2.2588 against 3.6920.
- **One full epoch on one GPU (463.8 M tokens):** `small` reached val loss 2.0375 in 2 h 54 min, and `base` reached 1.6451 in 7 h 16 min. Serial would need an estimated 60 h (56,620 steps × 3.79 s) for one `small` epoch at its measured step time, so no serial epoch was run.
- **Where the GPU time goes** (W-A profile): matrix products 44.6%, softmax/cross-entropy over the 10,000-word vocabulary 28.2%, attention 15.2%. The kernel optimizations of B6.2 cut the step by 13.5%.
- **Causal-tile attention** skips the masked upper triangle. It cuts the step by 8.6% (`small`) and 10.3% (`base`) against full-tile cuBLAS.

## MPI scaling and the four-version ablation

MPI helps inside one laptop and hurts across two: serial + MPI reaches 3.2× on 4 cores of one node, but drops to 2.2× with 8 ranks over both.

![Speedup over one CPU core by build and geometry](report_figures/mpi_scaling.png)

Speedup over one CPU core, strong scaling at global batch 32 (cluster node a, i7-6820HQ + Quadro M2000M); medians of 3 runs, `bench/*_m2000m-2n_*.csv` (M5.4), `docs/PROFILE_MPI.md` §4.4.

| Build | Ranks (geometry) | W-A `small` step (ms) | W-A speedup | W-B `base` step (ms) | W-B speedup | Comm share of `base` step |
| --- | --- | --- | --- | --- | --- | --- |
| serial | 1 CPU core | 3786.6 | 1.0× | 11088.1 | 1.0× | 0% |
| serial + MPI | 2 ranks, 1 node | 2067.2 | 1.8× | 5940.4 | 1.9× | 0% |
| serial + MPI | 4 ranks, 1 node | 1222.8 | 3.1× | 3481.2 | 3.2× | 1% |
| serial + MPI | 8 ranks, 2 nodes × 4 | 1565.9 | 2.4× | 4985.1 | 2.2× | 65% |
| serial + MPI | 2 ranks, 2 nodes × 1 | 2495.9 | 1.5× | 7581.5 | 1.5× | |
| CUDA (causal tile) | 1 GPU | 155.9 | 24.3× | 402.8 | 27.5× | 0% |
| CUDA + MPI (causal tile) | 2 GPUs, 2 nodes × 1 | 684.2 | 5.5× | 3221.6 | 3.4× | 94% |

- **Inside one node** the allreduce goes through shared memory and costs 0–1% of a step. Strong-scaling efficiency is 91–93% at 2 ranks and 77–79% at 4. The loss at 4 ranks is compute: four ranks share one laptop's memory bandwidth and turbo budget.
- **Across the 100 Mb/s link** the allreduce moves at the link's rate. A `base` gradient (23.1 MB) takes 2.0 s between two GPUs and 3.2 s among 8 CPU ranks, against 0.1–0.4 s of GPU compute per step.
- **Weak scaling** (32 sequences per rank) hides part of the cost for CPU ranks: efficiency 65–66% at 8 ranks. For CUDA + MPI it is 12–18% at 2 GPUs.
- **MPI costs nothing at one rank:** the 1-rank MPI builds run within 0.8% (CPU) and 0.1% (GPU) of the non-MPI builds.
- **Cross-node timings are bimodal:** some runs alternate between two speed levels, up to ±22% (one CUDA + MPI full-tile file). The 3.4× bars come from causal-tile files without this spread.

## Projection: MPI on a gigabit link

At gigabit speed, two GPUs would likely have trained `small` about 1.3× faster than one GPU. `base` would have run at about the same speed as one GPU. These are estimates calculated from the measured data, not measurements.

**Model.** The step is compute followed by the allreduce, with no overlap. The allreduce moves at the link's rate: across nodes, message size alone set its time, from `smoke` to `full` (`docs/PROFILE_MPI.md` §4.5).

```latex
t_{step}(BW) = t_{compute} + \frac{S}{BW_{eff}}, \qquad t_{compute} = t_{step}^{measured} - t_{comm}^{measured}
```

| Input (2 GPUs, one per node, causal tile) | W-A `small` | W-B `base` |
| --- | --- | --- |
| Gradient size S | 6.8 MB | 23.1 MB |
| Measured step / its comm (strong, gB 32) | 684.2 / 628.6 ms | 3221.6 / 3014.0 ms |
| Compute per step (B 16 per GPU) | 55.6 ms | 207.6 ms |
| Bare allreduce at 100 Mb/s (fast level) | 603.6 ms | 2038.4 ms |
| Effective bandwidth at 100 Mb/s | 11.27 MB/s | 11.33 MB/s |
| One GPU, same workload (B 32) | 155.9 ms | 402.8 ms |

**Two scenarios.** In the *ideal* case gigabit runs at the same 96% efficiency as the measured 100 Mb/s link: 10× the bandwidth, about 113 MB/s. In the *conservative* case it gives only 5× (about 57 MB/s), allowing for TCP overhead and the host staging copies, which do not speed up with the link.

| Projection (strong scaling, gB 32) | W-A ideal | W-A conservative | W-B ideal | W-B conservative |
| --- | --- | --- | --- | --- |
| Allreduce per step | 60.4 ms | 120.7 ms | 203.8 ms | 407.7 ms |
| Step time (measured at 100 Mb/s) | 116.0 ms (684.2) | 176.3 ms (684.2) | 411.4 ms (3221.6) | 615.3 ms (3221.6) |
| Speedup over one GPU (measured) | **1.34×** (0.23×) | 0.88× (0.23×) | **0.98×** (0.13×) | 0.65× (0.13×) |
| Speedup over serial (measured) | 32.6× (5.5×) | 21.5× (5.5×) | 27.0× (3.4×) | 18.0× (3.4×) |

- **Break-even bandwidth:** two GPUs beat one only when S / BW < (one-GPU step − compute). For `small` that is 6.8 MB / 100.3 ms = 68 MB/s (about 540 Mb/s of payload), which gigabit clears. For `base` it is 23.1 MB / 195.2 ms = 118 MB/s (about 950 Mb/s), the full payload rate of gigabit. A larger model moves more gradient bytes per unit of compute, so it needs a faster link.
- **Weak scaling** (32 sequences per GPU, global batch 64) would hide more of the cost. Throughput over one GPU would be 2 × t₁ / (t₁ + S/BW): 1.44× (`small`) and 1.33× (`base`) ideal; 1.13× and 0.99× conservative. That run trains at a larger batch, so its loss is not directly comparable.
- **Limits of the estimate:**
  - Compute is the measured step minus the measured communication time. That time includes the device–host staging copies, so the ideal case is an upper bound.
  - Whether gigabit TCP would show the same bimodal timings is unknown.
  - The 8-rank serial + MPI projection below uses the same two scenarios.

### Serial + MPI, 8 ranks (2 nodes × 4)

At gigabit speed, 8 CPU ranks across both laptops would likely have reached 5.2–5.3× serial (ideal) or 4.5–4.7× (conservative), against 2.2–2.4× measured. Unlike the GPU case, 8 ranks would then clearly beat 4 ranks on one node, because each CPU rank's compute is long compared with the transfer.

**Model.** The same scenarios: the link part of the allreduce scales by 10× (ideal) or 5× (conservative). The 8-rank allreduce also has a part inside each node. That part is held at the measured 4-rank one-node allreduce time, which does not use the link:

```latex
t_{comm}(BW) = t_{intra} + \frac{t_{8r}^{bare} - t_{intra}}{k}, \qquad k = 10 \text{ (ideal) or } 5 \text{ (conservative)}
```

| Input (8 ranks, strong scaling, gB 32) | W-A `small` | W-B `base` |
| --- | --- | --- |
| Measured step / its comm | 1565.9 / 956.3 ms | 4985.1 / 3231.1 ms |
| Compute per step (B 4 per rank) | 609.6 ms | 1754.0 ms |
| Bare 8-rank allreduce at 100 Mb/s | 959.1 ms | 3233.8 ms |
| Intra-node part (4 ranks, one node) | 12.6 ms | 46.9 ms |
| Link part | 946.5 ms | 3186.9 ms |
| 4 ranks on one node, measured step | 1222.8 ms | 3481.2 ms |

| Projection (strong scaling, gB 32) | W-A ideal | W-A conservative | W-B ideal | W-B conservative |
| --- | --- | --- | --- | --- |
| Allreduce per step | 107.3 ms | 201.9 ms | 365.6 ms | 684.3 ms |
| Step time (measured at 100 Mb/s) | 716.9 ms (1565.9) | 811.5 ms (1565.9) | 2119.6 ms (4985.1) | 2438.3 ms (4985.1) |
| Speedup over serial (measured) | **5.3×** (2.4×) | 4.7× (2.4×) | **5.2×** (2.2×) | 4.5× (2.2×) |
| Speedup over 4 ranks on one node (measured) | **1.71×** (0.78×) | 1.51× (0.78×) | **1.64×** (0.70×) | 1.43× (0.70×) |
| Strong-scaling efficiency (measured) | 66% (30%) | 58% (30%) | 65% (28%) | 57% (28%) |

- **Weak scaling** (32 sequences per rank): with the same model, efficiency at 8 ranks would rise from 65% to 76% (`small`) and from 66% to 79% (`base`) in the ideal case, and to 75% and 77% in the conservative case. This approaches the one-node 4-rank values (78% and 81%), which are limited by four ranks sharing one laptop.
- **Consistency check:** the bare 8-rank allreduce times match the communication time inside the training steps within 0.3%. Compute at 8 ranks (B 4) is half of compute at 4 ranks (B 8), as expected.
- **Limits:** Open MPI's default allreduce was not node-aware on this cluster (`docs/PROFILE_MPI.md` §4.5). The model assumes the same algorithm at gigabit, and a node-aware algorithm would do better. As with the GPU projection, these are estimates, not measurements.

## Same 30 minutes of training

Given the same 30 minutes, a single GPU trains to the lowest loss: `base` reaches val loss 2.056 on one GPU against 4.288 on one CPU core.

| Preset | Build | Ranks (geometry) | Tokens seen | Tokens ÷ serial | Final val loss (ppl) |
| --- | --- | --- | --- | --- | --- |
| small | serial | 1 | 3,776,512 | 1.00× | 3.6567 (38.73) |
| small | serial + MPI | 4 (1 node) | 11,689,984 | 3.10× | 2.9058 (18.28) |
| small | serial + MPI | 8 (2 nodes × 4) | 9,134,080 | 2.42× | 3.0492 (21.10) |
| small | CUDA + MPI | 2 GPUs (2 nodes × 1) | 20,897,792 | 5.53× | 2.6249 (13.80) |
| small | CUDA | 1 GPU | 91,734,016 | 24.29× | **2.2286 (9.29)** |
| base | serial | 1 | 1,286,144 | 1.00× | 4.2880 (72.82) |
| base | serial + MPI | 4 (1 node) | 4,104,192 | 3.19× | 3.3237 (27.76) |
| base | serial + MPI | 8 (2 nodes × 4) | 2,867,200 | 2.23× | 3.6006 (36.62) |
| base | CUDA + MPI | 2 GPUs (2 nodes × 1) | 4,431,872 | 3.45× | 3.2625 (26.11) |
| base | CUDA | 1 GPU | 35,504,128 | 27.61× | **2.0556 (7.81)** |

- **Loss follows tokens seen.** Each run kept global batch 32 and the preset's learning-rate schedule, and every run finished its schedule within the 30 minutes.
- **Step times** matched the benchmark medians within 0.5% for every parallel run, so the benchmarks predict real training.
- **Serial `base` never left warm-up:** 157 steps against 200 warm-up steps. Its loss is limited by the schedule as well as by its tokens.
- **Bigger beats longer on the GPU:** in the same 30 minutes, `base` on one GPU (2.056) beat `small` on one GPU (2.229).
- **Conditions:** the cluster on 2026-12-06, GPU runs with causal-tile attention (CUDA and CUDA + MPI). The run files are in `docs/runs/m55_budget30_*`.

## One-epoch runs on the full dataset

The `large` (14.6 M parameters) and `huge` (30.5 M) runs each finished one epoch on one GPU, with val loss 1.4787 and 1.3598. `huge` is validated on a smaller set (below), so the two are close to like for like, not exactly.

Every run below saw one epoch of the full training set (463.8 M tokens) on one Quadro M2000M. The cluster ran `large` and `huge` as two independent one-GPU runs, one per laptop, because two GPUs across the link were slower than one.

| Preset | Parameters | Global batch, peak lr | Steps | Wall time | Median step (ms) | Final val loss (ppl) | Where |
| --- | --- | --- | --- | --- | --- | --- | --- |
| small | 1,709,568 | 32, 1e-3 | 56,620 | 2 h 54 min | 181.6 | 2.0375 (7.67) | M2000M laptop, full-tile (B6.5) |
| base | 5,785,088 | 32, 6e-4 | 56,620 | 7 h 16 min | 455.3 | 1.6451 (5.18) | M2000M laptop, full-tile (B6.5) |
| large | 14,585,856 | 32, 5e-4 | 56,620 | 14 h 25 min | 901.3 | 1.4787 (4.39) | cluster node a, causal-tile (M5.6) |
| huge | 30,471,168 | 24, 4e-4 | 75,493 | 29 h 42 min | 1,304.0 | 1.3598 (3.90)\* | cluster node b, causal-tile (M5.6) |

- **`huge` runs at global batch 24,** because batch 32 does not fit in 4 GB and the code has no gradient accumulation. Its learning rate came from a 30-minute sweep (4e-4 led 3.46e-4 and 3e-4 at every evaluation).
- **\*`huge` is validated on 480 val chunks, the others on 640.** Validation uses the first 20 batches at the run's global batch, so at batch 24 it covers the first 480 chunks (122,880 tokens) instead of 640. Its val losses are not on exactly the same set as the other rows.
- **`huge` ran in two jobs.** It was stopped right after the checkpoint at step 40,592 to free node b, and resumed from that checkpoint the same day with no steps lost. The wall time is the sum of both jobs and includes about 64 s per checkpoint, written every 688 steps over the 100 Mb/s link. Its best val loss is the final one (1.3598 at step 75,493, over 151 evaluations).
- **A second epoch for `large`.** It resumed from the one-epoch checkpoint with a fresh cosine schedule from a peak lr of 1e-4, chosen by a 2,000-step sweep (`docs/EPOCH2.md`). 56,620 more steps took 14 h 29 min (median step 905.2 ms) and lowered val loss from 1.4787 to 1.4352 (ppl 4.39 → 4.20). The same sweep for `huge` recommends a peak of 8.5e-5; that second epoch has not been run.

## Loss curves

The curves show the two findings of the tables above over the whole of each run. At a fixed number of tokens a bigger model is always lower, and the build only decides how many tokens fit into the time. A third chart follows `large` into its second epoch.

![Validation loss against tokens seen for the one-epoch runs](report_figures/val_loss_vs_tokens.png)

Source: `docs/runs/{small_p52, cuda_small_full, cuda_base_full, cl_full_large_cuda_causal_np1, cl_full_huge_cuda_causal_np1}/log.csv, val_loss rows`; one-epoch runs shown every 1,000 steps plus the last.

- **Size helps at every point, not only at the end.** At 20.5 M tokens validation loss is 2.586 for `small`, 2.235 for `base` and 2.107 for `large`. `base` reaches `small`'s one-epoch result (2.0375) after 41.0 M tokens, and `large` after 28.7 M. `large` reaches `base`'s one-epoch result (1.6451) after 184.3 M tokens, 40% of the epoch.
- **`huge` is below `large` all the way.** At the 37 token counts where both were evaluated, `huge`'s val loss\* is 0.10–0.13 lower (2.219 against 2.350 at 12.3 M tokens; 1.360 against 1.479 at 454.7 M). It reaches `large`'s one-epoch result (1.4787) after 251.9 M tokens, 54% of the epoch, and `base`'s (1.6451) after 92.2 M.
- **The curves flatten as the learning rate decays.** Over the second half of the epoch each run still gains 0.11–0.14, but over the last 10% only 0.005–0.011.
- **The serial `small` curve is not like for like.** The P5.2 run trained on the 20 M-token subset with a 2,400-step schedule, so its learning rate had decayed by the end. It finishes at 2.6455 after 19.7 M tokens; CUDA `small` was at 2.586 after 20.5 M tokens of the full data, still near its peak learning rate.

![Validation loss of large through its second epoch](report_figures/large_second_epoch.png)

Source: `docs/runs/cl_ep2_large_cuda_causal_np1/log.csv, val_loss rows`; from step 40,000, every 500 steps.

- **The restart costs about 196 M tokens.** The fresh schedule starts at a higher learning rate than the end of epoch 1, so val loss rises to 1.5036 (step 58,500) and falls back below 1.4787 only at step 80,500, 195.6 M tokens into the second epoch.
- **A bigger model gained more than a second pass.** The second epoch of `large` (14 h 29 min) lowered val loss by 0.044. `huge`'s single epoch (29 h 42 min) ended 0.119 below `large`'s first, on its smaller validation set\*. The last 1,500 steps of epoch 2 gained only 0.0003 (1.4355 → 1.4352).

![Training loss of base over 30 minutes by build](report_figures/base_30min_by_build.png)

Source: `docs/runs/m55_budget30_*_base/log.csv`; train_loss averaged per minute of summed step_ms; final val_loss and tokens_seen.

- **Every build computes the same curve.** At the 16 logged steps that all five runs share (steps 1–150, all in warm-up at the same learning rate), their training losses agree to within 4.2 × 10⁻⁹ relative. The curves separate only because each build fits a different number of steps into 30 minutes, and each run's schedule was set to end within the budget.
- **One GPU passes the serial 30-minute loss in under two minutes.** Its training loss averages 4.05 over its second minute; one CPU core ends at 4.38 after 28.7 minutes.
- **Crossing the 100 Mbps link costs more than the extra ranks add:** 8 cores on 2 nodes end at val 3.601, above 4 cores on one node (3.324), and 2 GPUs on 2 nodes end at 3.262, far above one GPU (2.056).
- Training loss is measured on each step's batch and is noisy, so the chart shows its mean over each minute. These runs measured validation loss only at the end; it is shown beside each line.

## Story quality scores

Two team raters score the temperature-0.8 completions of 10 fixed prompts per model, 0–5 on grammar, consistency and sense (`eval/RUBRIC.md`, `eval/scores.csv`). In the scoring pilot, 30 of 30 score pairs agreed within ±1. The team has scored the serial and CUDA `small` models so far; the larger models are pending.

| Model (milestone) | Val loss | Grammar (mean of 2 raters) | Consistency | Sense | Pairs within ±1 |
| --- | --- | --- | --- | --- | --- |
| serial `small`, step 2,400 | 2.6455 | 2.30 | 2.40 | 2.10 | 30 of 30 |
| CUDA `small`, one epoch | 2.0375 | 4.10 | 3.00 | 2.95 | 30 of 30 |
| CUDA `base`, one epoch | 1.6451 |  |  |  |  |
| CUDA `large`, one epoch | 1.4787 |  |  |  |  |
| CUDA `large`, two epochs | 1.4352 |  |  |  |  |
| CUDA `huge`, one epoch | 1.3598\* |  |  |  |  |

Between the two `small` models, the drop in val loss from 2.6455 to 2.0375 came with much better grammar (2.30 → 4.10) and better consistency and sense (+0.60 and +0.85).

**A third rater, for reference.** Claude Opus (rater `CO`) also scored every samples file under the same rubric. These scores are not one of the two team ratings. Its scores for serial and CUDA `small` were made after the team's scores for those files were visible, so they are not independent. The last column counts the factual and reasoning prompts (4–10) whose completion gives the expected answer (fridge, stars, umbrella, two apples, melted, her ball, a ladder or stick).

| Model (milestone) | Val loss | Grammar (`CO`) | Consistency | Sense | Expected answer, prompts 4–10 |
| --- | --- | --- | --- | --- | --- |
| serial `small`, step 2,400 | 2.6455 | 2.4 | 1.8 | 1.5 | 0 of 7 |
| CUDA `small`, one epoch | 2.0375 | 3.8 | 2.7 | 2.5 | 1 of 7 |
| CUDA `base`, one epoch | 1.6451 | 4.5 | 3.9 | 3.4 | 3 of 7 |
| CUDA `large`, one epoch | 1.4787 | 4.8 | 4.2 | 4.1 | 7 of 7 |
| CUDA `large`, two epochs | 1.4352 | 4.4 | 3.7 | 3.5 | 6 of 7 |
| CUDA `huge`, one epoch | 1.3598\* | 4.7 | 3.8 | 3.3 | 6 of 7 |

On these scores, quality follows val loss from serial `small` up to `large`: each lower loss raised all three scores. `large` after two epochs and `huge` score a little below `large` after one, although their val losses are lower. With one sample per prompt and 10 prompts, differences of a few tenths are within sample-to-sample variation, so this does not show that quality got worse.

## Design decisions behind the numbers

Two choices shaped the results most. All four builds were held to the same math, so they could be compared exactly. Communication was kept simple, so the 100 Mb/s link's cost shows in full.

| Decision | Why | Effect on the results |
| --- | --- | --- |
| An honest serial baseline: one core, cache-blocked matmul, compiler auto-vectorization, no threads, BLAS or fast-math | Serial is the denominator of every speedup | The speedups compare against reasonable CPU code, not a naive loop. Serial attention computes only the causal triangle, which helps serial. |
| One op interface (`ops.h`) and flat 64-byte-aligned buffers shared by all four builds | Swap the backend or the communication layer without touching the model | Every build runs the same test suite and the equivalence protocol. The gradients go out in one allreduce of one contiguous buffer. |
| cuBLAS only for matrix products; every other kernel is our own | Project rule: the model code is bespoke | Matrix products are 44.6% of GPU time and the rest is our kernels. The B6.2 tuning of those kernels cut the step by 13.5%. |
| FP32 only (no TF32 or fast-math) and no floating-point atomics | Reproducibility and agreement with serial | Same-seed runs are bit-identical on one GPU and across 8 ranks. The CUDA results match serial to about 1e-9 in loss. |
| Causal-tile attention for the cluster's GPU runs (T-M5) | Skips the masked half of the attention products | Steps 8.6–10.3% faster than full-tile cuBLAS. |
| Synchronous data parallelism: one broadcast at start-up, one gradient allreduce per step, no overlap, bucketing or compression | Simple, deterministic, and exactly equivalent to serial | Communication is fully exposed. Across the link it takes 61–94% of each step. |
| Device gradients staged through one host buffer | The cluster's Open MPI has no CUDA support | Adds two copies per step. These are small next to the link time, so pinned memory was never proposed. |
| Strong scaling at a fixed global batch of 32 | Keeps the optimization, and so the loss, comparable | At 8 ranks each rank works on only 4 sequences, which lowers per-rank efficiency. |
| Each rank reads its own rows of the shared token file | No training data crosses the network | The link carries only gradients and the start-up parameter broadcast. |
| Open MPI pinned to TCP over the wired interface | The default transport sent traffic over Wi-Fi | The first benchmark run was redone. Its MPI rows are kept but superseded. |
| No gradient accumulation | Not in the project scope | `huge` trains at global batch 24, the largest that fits in 4 GB. |

## Limitations and open items

The MPI results describe a two-laptop cluster on a 100 Mb/s link. A faster interconnect would change the cross-node picture, which is the main limit on these conclusions.

- **Two nodes only:** cross-node scaling was measured at 2 nodes. Faster links, more nodes and newer GPUs were not tested.
- **Bimodal cross-node timings:** some cross-node files spread by up to ±22%, beyond the ±3% target. They are recorded as a known deviation.
- **Ideas outside the project rules:** a node-aware allreduce, overlapping communication with backward, or gradient compression could reduce the link cost. Each would need approval.
- **Pending:**
  - [x] the `huge` one-epoch run and its row in the one-epoch table;
  - [ ] the two-rater story scores for `base`, `large` and `huge`, and whether they follow val loss;
  - [ ] optional: `huge`'s partial second epoch (the sweep recommends a peak lr of 8.5e-5);
  - [ ] the team's sign-off of the MPI Complete gate, after the scores.
- **Sources in the repository:** `docs/PROFILE_MPI.md`, `docs/RUNS.md`, `docs/PROFILE_CUDA.md`, `docs/DECISIONS.md`, and the CSVs under `bench/`.
