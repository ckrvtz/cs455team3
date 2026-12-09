# Decision log (append-only)

Format: date, change, reason, impact on other builds (CUDA / MPI / CUDA+MPI).

## 2026-11-17: Build system layout (P0.1)

- **Change:** `Makefile` maps `BACKEND`/`COMM`/`REAL` to `-DTSLM_BACKEND_*`,
  `-DTSLM_COMM_*`, `-DTSLM_REAL_*` (plus `MODE=release|debug`). New header
  `include/tslm/build_config.h` (not in the ROADMAP §5 list) validates them
  and `#error`s on unsupported combinations. Make itself rejects unknown
  values. Each configuration builds into `build/<mode>-<backend>-<comm>-<real>/`;
  release float apps go to `bin/`, other mode/precision builds to
  `bin/<mode>-<real>/`. `apps/train.cpp` becomes `train_{serial,cuda,mpi,mpi_cuda}`.
  Library sources named `*_cpu.cpp`, `*_cuda.cpp`, `*_serial.cpp`, `*_mpi.cpp`
  are compiled only when that backend/comm is selected.
- **Reason:** compile-time selection with build-time failures (ROADMAP §4.1).
  Separate build directories keep `REAL=double` and debug objects from
  mixing with release objects.
- **Impact:** Phase B/C/D each remove their `#error` guard in
  `build_config.h` and add their toolchain to the Makefile (nvcc for `.cu`,
  mpicxx for `COMM=mpi`). Phase A currently compiles every configuration with
  `$(CXX)`, so the `#error` messages show up even where nvcc/mpicxx are not installed.
- Also: `.gitignore` (GitHub C++ template) ignored `Makefile`. That line was
  removed, and `data/ runs/ bin/ build/ dist/` were added.

## 2026-11-17: Config format and error handling (P0.2)

- **Change:** `CHECK(cond, fmt, ...)` lives in `include/tslm/check.h` (the §5
  header list includes it) and is re-exported by `common.h`. `CUDA_CHECK` and
  `MPI_CHECK` are compile-time `static_assert` failures in builds without
  that backend until Phases B and C implement them. Config keys (one table in
  `src/common/config.cpp`): model `vocab_size max_seq_len n_layer n_embd
  n_head tie_embeddings`; train `run_name out_dir train_data val_data seed
  batch_size seq_len max_steps warmup_steps lr min_lr_frac weight_decay beta1
  beta2 adam_eps grad_clip log_every eval_every val_batches ckpt_every`.
  Precedence: defaults < `--config <file>` < `--key value`. Unknown and
  duplicate keys, and malformed or non-finite values, are errors. Full-line
  `#` comments are allowed; inline comments are not (paths may contain `#`).
- **Reason:** ROADMAP P0.2 / CLAUDE.md §9. The serialized form uses `%.17g`, so
  configs round-trip bit-exactly. P4.2 should write any extra `manifest.txt`
  metadata (git hash, compiler, CPU) as `#` comment lines, so that a manifest
  stays loadable with `--config`.
- **Placeholders (to tune, not spec):** `max_steps`, `eval_every`,
  `ckpt_every`, `val_batches` in all presets, and `smoke`'s `lr=1e-3` and
  `warmup_steps=20` (the 200-step default would cover its whole run).
- **Impact:** none on CUDA/MPI beyond removing the `CUDA_CHECK`/`MPI_CHECK`
  stubs in their phases. `ModelConfig` is all plain `int`, so it can be
  shared with nvcc code and the checkpoint header.

## 2026-11-17: `make dist` excludes PDFs

- **Change:** `make dist` excludes every `*.pdf`, such as the reference paper
  and the proposal, and its tarball check rejects any PDF that slips through.
- **Reason:** team decision. The reference documents are not part of the submission.
- **Impact:** none on any build.

## 2026-11-17: RNG seeding, runtime shims, test harness (P0.3)

- **Change:**
  - **RNG seeding:** `Rng(seed, stream)` sets
    `key = mix64(seed) ^ mix64(stream*0x9E3779B97F4A7C15 + 0xD1B54A32D192ED03)`,
    then fills the four xoshiro256** state words with four `splitmix64` steps
    from `key`.
  - **`normal()`:** Box–Muller with `u1 = 1 - uniform()` in (0,1], keeping
    the cosine branch only and caching nothing, so the RNG state is exactly
    the 4 words.
  - **`uniform_int`:** rejection sampling, so there is no modulo bias.
  - **Contract signatures:** `comm_init(int* argc, char*** argv)` takes
    pointers, as `MPI_Init` does. `backend.h` copies and memsets are untyped
    byte counts (like `cudaMemcpy`). `dev_malloc` returns 64-byte-aligned
    memory and aborts on failure.
  - **`PhaseTimer`:** phases `data, fwd, bwd, comm, opt` (the log.csv
    columns). Only one phase can be open at a time, and `begin`/`end` call
    `dev_sync()`.
  - **Test harness:** `tests/test.h` provides
    `TEST/TEST_MAIN/EXPECT_*/ASSERT_*` and a fork-based `dies_with_abort`
    (POSIX). The P0.1/P0.2 tests were moved onto it.
- **Reason:** ROADMAP §4.2, §4.6, P0.3. The known-answer values in
  `tests/test_rng.cpp` were recorded once. They were cross-checked against an
  independent from-the-definition implementation and the published
  splitmix64/xoshiro256** reference outputs.
- **Impact:** CUDA (Phase B) implements the same `backend.h` signatures with
  device calls; `dev_sync()` becomes `cudaDeviceSynchronize`. MPI (Phase C)
  implements `comm.h` in `comm_mpi.cpp`. Changing the seeding formula would
  change every initialization and data order, so treat it as frozen once
  golden files exist (P2.6).
- **Not yet assigned:** the `zero` step in §9 has no log.csv column. P4.2
  must decide which phase it is charged to (suggest `bwd`).

## 2026-11-17: Parameter and activation layouts (P0.4)

- **Change:** `layout.h` defines the flat buffers.
  - **Parameter tensors:** one tensor per layer per weight, named
    `wte, wpe, h<l>.{ln1_g, ln1_b, qkv_w, qkv_b, proj_w, proj_b, ln2_g, ln2_b,
    fc_w, fc_b, fcproj_w, fcproj_b}, lnf_g, lnf_b[, head_w]`, in that order.
  - **Padding:** each offset is rounded up to **16 elements**, not 16 floats'
    worth of bytes. In the double build that is 128 B, still 64-byte aligned.
    The padded length is then the same in every build.
  - **Weight decay:** applies to `wte` and every 2-D weight matrix except
    `wpe`. The untied `head_w` also decays (§2.3 lists the tied set; an untied
    head is the same kind of matrix).
  - **Activation arena:** holds the forward and saved-for-backward tensors
    from §6.2. The per-layer list and its names are in `layout.h`.
- **Reason:** ROADMAP §4.3, §6.2, P0.4. Per-layer named tensors map
  one-to-one to PyTorch parameter names for the golden files (P2.6/P3.7).
- **Measured** (`make test`): `base` B=32 T=256 arena = 386,293,760 elements
  ≈ 1473.6 MB float; `small` ≈ 841.3 MB; `smoke` ≈ 10.1 MB. This matches the
  §13 estimate of about 1.5–2 GB once backward scratch is added.
- **Impact:** layout is a contract. P3.5 appends backward scratch tensors
  (activation gradients, attention scratch) to `make_act_layout`; appending
  entries keeps existing offsets and this API. Checkpoints (P4.3) store
  `params/m/v` in this order, so reordering tensors would break checkpoint
  compatibility in all four builds.

## 2026-11-17: Pinned data sources (P1.1)

- **Change:** `scripts/download_data.sh` fetches the original TinyStories
  train/valid text (`roneneldan/TinyStories` @ `f54c09fd…`) and the GPT-Neo
  `vocab.json`/`merges.txt` (`EleutherAI/gpt-neo-125m` @ `21def018…`). Both
  are pinned by commit, and each file is checked against a SHA-256. Files go
  into `$DATA_DIR` (default `data/`). Existing files are kept if their
  checksum matches; a wrong checksum is an error. Interrupted downloads
  resume from `<file>.part`.
- **Reason:** ROADMAP §7.1, D3/D4. Pinning means every team member and all
  four builds tokenize the same bytes, so `prepare_data` output, coverage and
  validation loss are comparable.
- **Checksums:** dataset SHA-256s are the LFS hashes Hugging Face publishes.
  The tokenizer files are not in LFS. Their SHA-256s were computed after
  confirming `git hash-object` equals the blob ids listed at the pinned revision.
- **Impact:** none on the code. Cluster users can set `DATA_DIR` to scratch
  storage.

## 2026-11-17: Tokenizer implementation and golden fixtures (P1.2)

- **Change:**
  - **Character classes:** following §7.2, non-ASCII counts as a letter
    unless it is in an explicit table of Unicode whitespace, number and
    non-letter ranges (punctuation, symbols, emoji, marks, format
    characters), in `src/data/tokenizer.cpp`.
  - **Invalid UTF-8:** each invalid byte is one "other" character, so
    encoding stays lossless.
  - **Special tokens:** not recognized by `encode()`; `prepare_data`
    inserts EOS id 50256 itself.
  - **Golden file:** `tests/golden/tokenizer_cases.txt` has 304 cases (hand
    edge cases plus a seeded TinyStories sample) with expected ids **and**
    HF pre-token byte lengths.
  - **Subset fixture:** `make test` uses a committed subset
    `vocab`/`merges` fixture (`tokenizer_{vocab,merges}_subset.*`, about
    62 KB) so it needs no download. It also reruns the cases on the full
    files when `data/` has them.
- **Reason:** CLAUDE.md §6 forbids tests that need downloads, and the full
  vocab and merges files (1.35 MB) exceed the golden-file size target. The
  subset (only the merges applied to the golden cases, in original order) is
  exact for those inputs. The generator verifies this by re-tracing BPE
  against HF.
- **Why pre-token lengths are checked:** GPT-2 merges never cross pre-token
  boundaries, so many character-class errors leave ids unchanged.
  Deliberately breaking five table entries left every id check passing, but
  the pre-token check caught all five.
- **Offline validation** (scratchpad, not committed): C++ ids identical to HF
  on the whole validation file (21,990 stories, 4,702,514 tokens) and on
  every train story containing non-ASCII (130,115 stories, 27,164,705
  tokens). Pre-token splits were also identical on the latter.
- **Impact:** none on CUDA/MPI (host-only). `dev_only/requirements.txt` pins
  `tokenizers==0.21.1` for regenerating golden files.

## 2026-11-17: prepare_data details (P1.3)

- **Token file header:** §7.3 lists `magic(4) + u32 version + u32
  vocab_size + u64 num_tokens + 8 reserved` = 28 bytes but calls the header
  32 bytes. The extra 4 bytes are taken as natural-alignment padding before
  the u64, which is the layout a C struct with those fields has:
  `num_tokens` at offset 16, reserved at 24..31, bytes 12..15 zero. Every
  field is little-endian and written byte by byte. Spelled out in
  `include/tslm/token_file.h` (frozen).
- **Story splitting:** input is split on the literal `<|endoftext|>`. Each
  story is trimmed of leading/trailing ASCII whitespace (the files put `\n`
  on both sides of every separator) and empty stories are skipped. One EOS
  (new id 1) follows every story.
- **Truncation:** `--max_tokens N` keeps whole stories while the running
  total, EOS included, stays ≤ N. `--max_stories N` keeps the first N
  non-empty stories. Both apply to train only.
- **Vocab fill:** if fewer than V-2 distinct tokens occur in train,
  zero-count tokens fill the rest by the same (count desc, GPT id asc) order.
  `vocab_size` is an option (default 10,000) so tests can use a tiny V.
- **Hashes:** `meta.txt` hashes are 64-bit FNV-1a. The vocab hash covers the
  GPT ids in new-id order (u32 LE, `<unk>` = 0xFFFFFFFF). The output hashes
  cover the whole `.bin` files.
- **Impact:** the loader (P1.4) reads `num_tokens` at offset 16. CUDA/MPI
  builds read the same files unchanged.

## 2026-11-18: DataLoader details (P1.4)

- **Change:**
  - **Fisher–Yates direction:** `epoch_permutation` uses
    `for i = n-1 down to 1: j = rng.uniform_int(i+1); swap(perm[i], perm[j])`
    with `Rng(seed, 100 + epoch)`. That order is frozen by a known-answer
    test, and every build (CUDA/MPI) must reproduce it.
  - **Resume state:** `{epoch, step}` is the global position (same on every
    rank). An epoch rolls over lazily, so `{e, steps_per_epoch}` and
    `{e+1, 0}` serve the same next batch.
  - **Token validation:** every token is checked against the header's
    `vocab_size` as it is copied.
  - **POSIX `mmap`:** the token file is mapped with POSIX `mmap`, which is
    host-only and available on Linux/macOS clusters.
- **Reason:** ROADMAP §7.4, §4.5. With the state and permutation defined
  globally, a 4×8 sharded run serves the same rows as a serial batch of 32,
  which the sharding-equivalence test checks.
- **Impact:** Phase C ranks open the same file with `(rank, world_size)`.
  The checkpoint (P4.3) stores `LoaderState`.

## 2026-11-18: Gradient zeroing is timed under `bwd` (resolves the open `zero` phase question)

- **Change:** each training step zeroes `grads` once, as its **first** action
  (CLAUDE.md §4.7 order: `zero_grads → forward → backward →
  comm_allreduce_avg → clip → AdamW`). The time is charged to `Phase::Bwd`
  (`t.begin(Bwd); zero(grads); t.end(Bwd);`). `PhaseTimer` sums repeated
  begin/end pairs, so `bwd_ms` = zeroing + backward. Any activation-gradient
  buffers that backward accumulates into (P3.5) are zeroed under `bwd` as
  well. ROADMAP §9's separate `t.zero` phase, placed between forward and
  backward, is superseded: there is no `zero` phase and no `zero_ms` column.
- **Reason:** `log.csv`, the bench CSV and `PhaseTimer` (data, fwd, bwd,
  comm, opt) stay frozen and unchanged. The phase columns still sum to
  `step_ms`, so benchmarks stay honest. Zeroing exists only because backward
  accumulates (`+=`), so it belongs with backward. Running it before forward
  instead of after is numerically identical, because forward never touches
  `grads`.
- **Impact:** none on loss, gradients or parameters. All four builds must
  time zeroing the same way, so their `bwd_ms` values stay comparable. If
  P3.5/P7.2 profiling shows activation-gradient zeroing is a significant part
  of `bwd_ms`, record the split in `docs/PROFILE.md` instead of adding a
  column. Making backward overwrite on first write instead of zeroing would
  change the `+=` convention and needs approval.

## 2026-11-18: ops.h conventions (P2.1)

- **Change:** `include/tslm/ops.h` is created with the four P2.1 forward
  signatures, copied exactly from ROADMAP §8. Later tasks add the remaining
  §8 functions as they implement them, so no declared op lacks a definition.
  - **Aliasing:** output buffers must not overlap input buffers in any op.
    That leaves CUDA kernels free to reorder.
  - **File layout:** CPU kernels go in one file per op family,
    `src/ops/<family>_cpu.cpp`. The `_cpu` suffix means only `BACKEND=cpu`
    compiles them.
  - **LayerNorm numerics:** two passes (mean, then centered sum of squares),
    accumulated in double. `mean`/`rstd` are rounded to `real_t` once, and
    those rounded values are both used for the normalization and saved for
    backward.
- **Reason:** CLAUDE.md §4.2 and §5. The double accumulation and the
  consistent saved statistics help the float32-vs-float64 golden tolerances
  (§10).
- **Impact:** CUDA `ops_cuda.cu` (Phase B) implements the same signatures
  under the same no-overlap rule. Its LayerNorm reductions may reorder sums,
  which the §10 equivalence tolerances allow.

## 2026-11-18: Model API types (P2.5), APPROVED 2026-11-18 (option A)

- **Change** relative to the ROADMAP §8 Model API sketch:
  1. **Loss type:** `model_forward` returns **`double`** (the sketch says
     `float`). The value is the host-side mean of a double `sum_reduce`.
  2. **Logits type:** `model_logits` returns **`const real_t*`** (the sketch
     says `const float*`).
  3. **Struct visibility:** `struct Model` is defined in `model.h` instead of
     being opaque, so the training loop and optimizer can reach the
     `params`/`grads`/`m`/`v` pointers and layouts. The sketch already lists
     those members.
  4. **Device tokens:** `tokens`/`targets` passed to `model_forward` are
     device buffers (host memory in the CPU build). Per §9, the loop
     `copy_h2d`s them during the data phase.
  5. **`model_summary()`:** added, so apps can print parameter counts and the
     activation arena in MB at startup (P2.5 DoD).
- **Reason:**
  1. CLAUDE.md §5 requires double for loss accumulations, and the P3.6
     `REAL=double` finite-difference gradcheck needs a double-precision loss.
     A `float` return would cap it near 1e-7 relative.
  2. In the `REAL=double` build the logits are doubles, so a `float*` cannot
     point at them.
  - In the release float build both types hold exactly the same values as
    the sketch's.
- **Impact:** CUDA/MPI builds use the same signatures. `model_logits` is a
  device pointer there, so generation must `copy_d2h` the last-position
  slice. No file format changes.
- **Init (§2.3) as implemented:** tensors are classified by name suffix
  (`_b` → 0, `_g` → 1, `proj_w`/`fcproj_w` → N(0, 0.02/√(2L)), other 2-D
  weights → N(0, 0.02)). Tensor *i* uses `Rng(seed, i)`, as §4.6 requires.
- **Measured:** fresh `base` model on `data/val.bin` (seed 1337, 2×4×256
  tokens): initial loss **9.2641**, versus ln(10000) = 9.2103 (DoD ±0.15).

## 2026-11-18: Golden data format and forward golden cases (P2.6)

- **Change:**
  - **TSGD format:** golden tensors use a new named-tensor container
    (`include/tslm/tensor_file.h`): little-endian; `f32`/`f64`/`i32`/`i64`.
  - **`dump_init`:** the app writes the config, the seed, the
    `model_init_weights` params as f32 (optionally × `--scale`), and a batch
    drawn from `Rng(seed, 900000)`. That stream is kept apart from the init
    streams (tensor index) and the data streams (100 + epoch).
  - **`gen_golden.py`:** `dev_only/gen_golden.py` re-implements the model in
    float64 PyTorch 2.5.1 and writes the loss, per-position losses and
    logits.
  - **Committed cases:** `tiny` (§10 config, tied, standard init) and
    `tiny_untied_x10` (untied, weights × 10). Recipe in
    `tests/golden/README.md`.
- **Reason:** ROADMAP §10. At standard init the logits are nearly uniform, so
  loss is a weak signal. Deliberately dropping the attention 1/√hs scale
  changed the `tiny` loss by only 9.2e-6 relative (inside the §10 1e-5 loss
  tolerance) but moved its logits by 7.6e-4 relative L2, and the ×10 case
  by 1.2e-2 in loss. So `test_golden` also checks per-position losses and
  logits rel-L2 (< 1e-5), in addition to the §10 loss criterion.
- **Measured (`make test`):**

  | Build | `tiny` loss rel err | `tiny_untied_x10` loss rel err | Logits rel-L2 (worst) |
  |---|---|---|---|
  | float | 8.4e-9 | 3.1e-8 | 4.6e-7 |
  | double | 0 | 3.4e-16 | 9.2e-16 |

- **Tooling note:** `download.pytorch.org` (CPU wheel) is not allowed in the
  cloud environment, so the PyPI wheel was installed together with its CUDA
  runtime packages (~2.5 GB). PyTorch remains offline/dev-only: `make`,
  tests and `make dist` never use it.
- **Impact:** P3.7 extends `gen_golden.py` with gradients and AdamW steps on
  the same cases. CUDA/MPI builds compare against the same files.

## 2026-11-18: Model API types approved (resolves the P2.5 open question)

- **Change:** the team approved option A. `model_forward` returns `double`
  and `model_logits` returns `const real_t*`, as implemented in P2.5. These
  signatures supersede the `float` / `const float*` sketch in ROADMAP §8.
- **Reason:** the P3.6 gradient check (§10: central differences, ε = 1e-5,
  rel err < 1e-6, `REAL=double`) needs a double-precision loss. A `float`
  loss would give about 1e-2 error in the numeric gradients. In the
  double build the logits are doubles, so the pointer must be `real_t*`.
  Option C (raising ε) was rejected: it would loosen the §10 test.
- **Impact:** none on the float builds' values, training, `log.csv`,
  checkpoints or file formats. CUDA/MPI implement the same signatures:
  `model_forward` returns a host double, and `model_logits` is a device
  pointer (generation copies the last-position row to the host).

## 2026-11-18: GELU evaluated as x·σ(2u) instead of 0.5·x·(1+tanh u) (P3.1)

- **Change:** `gelu_forward`/`gelu_backward` evaluate the §6.3 tanh-GELU
  through the exact identity 1 + tanh(u) = 2σ(2u):
  `out = x·σ(2u)` and `d/dx = s + 2x·s·(1−s)·k0·(1+3k1x²)`, with `s = σ(2u)`
  and `1−s = σ(−2u)` computed directly.
- **Reason:** the literal `1 + tanh(u)` cancels badly when tanh(u) ≈ −1
  (x below about −4). In the `REAL=double` build, GELU and its derivative
  near x = −6 were only accurate to about 1e-7 relative. The P3.1
  finite-difference check (§10, rel err < 1e-6) failed there at 1.25e-4.
  With the σ form the worst error is 8.7e-10. The function is unchanged
  (same math, same §6.3 definition), so the backward is still its exact
  derivative.
- **Impact:** forward values change only at the rounding level. All
  forward tests still pass, including the PyTorch golden (loss rel err 0 /
  1.1e-16 in double). Note for CUDA (Phase B): use the same σ form; a
  literal-tanh kernel would agree only within the §10 equivalence
  tolerances, not bit for bit. Also, gradient checks of elementwise ops
  evaluate only the perturbed element's term of the scalar loss; that is
  mathematically identical and avoids rounding noise from unrelated terms.

## 2026-11-18: README.md written early and kept current every task

- **Change:** `README.md` exists now (after P3.1) rather than first appearing
  in P7.3. CLAUDE.md §2 and §11 now require every task that changes anything
  a user runs or configures to update the README in the same change. The
  README may only list commands that have actually been run, its Status line
  tracks phase milestones, and the §2 final report says what changed in it.
- **Reason:** teammates need working build, data and tool instructions
  during development, not only at hand-off. Updating the README task by task
  keeps it accurate, rather than reconstructing it from memory at the end.
- **Impact:** ROADMAP P7.3 changes from writing the README to completing
  it: adding exact reproduction commands for a smoke run, a `small` run and
  a benchmark, the machine spec table, and the clean-clone timing in its DoD.
  The ROADMAP edit itself is proposed separately. No effect on code, formats
  or the CUDA/MPI builds.

## 2026-11-18: Gradient check uses a 4th-order 5-point finite difference (for P3.6), approved

- **Change:** the full-model gradient check (P3.6, ROADMAP §10 "Gradcheck"
  row) estimates each numeric derivative with the 4th-order central stencil
  `f'(x) ≈ [−f(x+2h) + 8f(x+h) − 8f(x−h) + f(x−2h)] / (12h)` with **h = 1e-3**.
  This replaces the 2-point central difference with ε = 1e-5. The **pass
  criterion is unchanged:** every sampled entry (up to 20 random per tensor
  plus first and last) must have
  `|a − n| / max(|a|, |n|, 1e-8) < 1e-6` in the `REAL=double` build.
  - The test also prints, per tensor, the worst relative error, the gradient
    magnitude where it occurred, and the classic 2-point estimate, for
    diagnosis.
  - An entry that still fails is reported as a failure, never auto-passed,
    even if it is below the measured noise floor. Such cases are resolved
    case by case with the P3.7 PyTorch-autograd golden comparison.
    Noise-aware acceptance (an absolute noise-floor pass) is not adopted;
    it would need separate approval.
- **Reason:** the 2-point difference has ~1e-10 absolute error (truncation
  ε²|f'''|/6 plus rounding u·|L|/ε, with L ≈ ln 32 for the §10 model), so
  gradient entries below ~1e-4 cannot be checked to 1e-6 even when the
  backward is exact. That was observed in P3.3 and P3.4 (e.g. a 2.6e-7
  gradient differing from its finite difference by 6e-12, the noise level).
  The 5-point stencil (truncation O(h⁴), rounding ~1.5·u·|L|/h) is about 100×
  more accurate (~1e-12 absolute), making entries down to ~1e-6 checkable at
  the unchanged criterion. It costs twice the forward passes per entry,
  which is negligible for the tiny gradcheck model.
- **Rejected alternatives:** noise-aware acceptance (loosens the criterion for
  small entries); a smaller-magnitude objective (no longer checks the real
  loss end to end); threshold-based sampling (silently skips small-gradient
  tensors); a `REAL=long double` build (new build mode, not portable,
  no CUDA analogue).
- **Impact:** test methodology only; no code contracts, formats or tolerances
  change. P3.7 (golden autograd, per-tensor rel-L2 < 1e-4) remains the exact
  backstop for small gradients. CUDA/MPI builds use the §10 cross-version
  equivalence protocol, not this check. The per-op FD tests (P3.1–P3.4) keep
  their 2-point differences; they all pass, and switch to this stencil only
  if one of them needs it. The ROADMAP §10 "Gradcheck" row was updated to
  name the new method.

## 2026-11-18: Backward buffers and model_backward wiring (P3.5)

- **Change:**
  - **Activation layout:** `make_act_layout` appends 8 backward buffers
    **after** all forward tensors, so forward offsets are unchanged. They are
    shared by all layers: `d_logits [N,V]`, `d_x`/`d_ln`/`d_atty [N,C]`,
    `d_qkv [N,3C]`, `d_fch_gelu`/`d_fch [N,4C]`, `att_scratch [B,NH,T,T]`.
    `ActLayout` gains matching index fields, additive as planned in the
    P0.4 entry.
  - **New arena sizes at B=32, T=256** (from `make test`): `base` 1962.1 MB
    (was 1473.6), `small` 1241.8 MB, `smoke` 15.2 MB at B=4, T=32. `base`
    stays within the §13 estimate of 1.5–2 GB. `d_logits` gets its own
    buffer rather than reusing `logits`, so `model_logits()` stays valid
    after backward. Reusing it would save ~330 MB at `base` if ever needed.
  - **`model_backward(Model*)`:** uses the last forward's saved activations
    and its tokens/targets pointers, which `Model` keeps. The caller must
    keep those buffers alive until backward has run.
  - **Residual handling:** one `d_x` buffer carries the residual-stream
    gradient top to bottom. Each residual add needs no extra op: `d_x` is
    the branch's `dout`, and the branch's LayerNorm backward then adds back
    into `d_x`.
  - **Zeroing:** activation-gradient buffers are zeroed inside
    `model_backward` right before each accumulating write. That time counts
    toward `bwd`, per the zero-phase decision. Parameter gradients
    accumulate and are zeroed by the training loop.
  - **Tied head:** `grads[wte]` receives the head contribution (matmul
    backward) and then the embedding contribution.
- **Testing notes for P3.6:**
  1. **Stencil evaluation order:** the 5-point stencil is evaluated
     differences-first, `[8(L(h)−L(−h)) − (L(2h)−L(−2h))]/(12h)`. Subtracting
     nearly equal losses is exact, so an entry the loss does not depend on
     (e.g. untied `wte` rows of absent tokens) yields exactly 0. The summed
     form `−L(2h)+8L(h)−8L(−h)+L(−2h)` left ~1e-13 of rounding, which failed
     the 1e-8 floor.
  2. **Key-bias gradients are structurally zero.** The key-bias slice of
     every `qkv_b` has exactly zero true gradient: shifting all keys equally
     changes every score of a query by the same amount, and softmax ignores
     that. Finite differences cannot confirm 0 to the §10 floor (loss
     rounding alone is ~1e-15). Measured: |d key-bias| / max|d q/v-bias| is
     ≤ 7e-17 in double and ≤ 2e-8 in float. These entries are verified by a
     direct check (`structurally_zero_gradients`) and excluded from FD
     sampling. P3.6 should treat them the same way, as a documented
     structural-zero case under the "case by case" clause of the gradcheck
     decision.
- **Impact:** CUDA/MPI use the same layout, so the arena grows the same way
  on device. `model_backward` calls only `ops::` functions.

## 2026-11-18: Gradcheck structural-zero exception for key biases (for P3.6), approved

- **Change:** the full-model gradcheck (P3.6) samples `qkv_b` only from its
  query `[0, C)` and value `[2C, 3C)` slices. The tensor's first index
  (query) and last index (value) are still checked, as §10 requires. It
  adds a **mandatory direct check** per layer, in the `REAL=double` build:
  `max |d key-bias| ≤ 1e-12 · max |d query/value-bias|`, reported per layer.
  If it fails, gradcheck fails. The ROADMAP §10 "Gradcheck" row was updated
  to match.
- **Reason:** the key-bias slice `[C, 2C)` has an exactly zero true gradient.
  Adding the same vector to every key adds the same amount to all of a
  query's scores, which softmax ignores. Finite differences cannot confirm
  0 to the §10 floor (1e-8 relative, i.e. 1e-14 absolute): the perturbation
  changes only forward rounding (~1e-15 in L), which gives ~1e-13 of
  numeric noise after dividing by 12h. That would fail the criterion even
  with a correct backward. The direct check is far stricter than FD could
  be: P3.5 measured ≤ 7e-17 in double (`structurally_zero_gradients`).
  This is the "case by case" resolution named in the gradcheck-stencil
  decision above.
- **Closed list:** the key-bias slice is the **only** exemption. Adding
  another requires (1) a mathematical proof that the gradient is
  structurally zero, (2) a direct check of it, and (3) team approval
  recorded here. Every other sampled entry must pass the §10 criterion;
  no generic noise-floor or tiny-gradient pass is allowed (rejected in the
  stencil decision).
- **Rejected alternatives:** a generic absolute tolerance for tiny
  gradients (hides real small-gradient bugs); removing key biases from the
  model (changes the §2.1/§2.2 contract, parameter counts and PyTorch
  equivalence); relying on P3.7 alone (per-tensor rel-L2 could hide a
  key-bias error); accepting recurring reported failures (trains people to
  ignore gradcheck).
- **Impact:** test methodology only; no code, contract or format change.
  P3.7's per-tensor comparison against PyTorch autograd still covers
  `qkv_b` as a whole.

## 2026-11-18: Gradcheck configuration: h = 3e-4 on init weights ×3 (P3.6), approved

- **Change:** the full-model gradcheck runs on the §10 tiny model with init
  weights **×3** and stencil step **h = 3e-4**. This amends the h = 1e-3 of
  the stencil decision above. The **pass criterion is unchanged**: rel err
  < 1e-6, floor 1e-8, every sampled entry, plus the key-bias check. The
  ROADMAP §10 row was updated. Implemented in `run_gradcheck`
  (`include/tslm/gradcheck.h`), the `gradcheck` app and
  `tests/test_gradcheck.cpp`.
- **Reason:** measured in the `REAL=double` build, 10 seeds per
  configuration:
  - **Standard init (×1) never passes, at any step size** (0/10 tied and
    untied, at h = 1e-3 and 3e-4). Some gradients there are ~1e-7 (e.g.
    layer-0 LayerNorm biases), below the 5-point stencil's rounding noise
    (~1.5·u·|L|/h ≈ 6e-13 at h = 1e-3), so they cannot be confirmed to 1e-6.
  - **h = 1e-3 also fails on strongly curved entries through truncation.**
    E.g. seed 99, `h1.proj_b`: rel err 1.75e-4 / 2.19e-6 / 1.8e-8 at
    h = 3e-3 / 1e-3 / 3e-4. That is the O(h⁴) scaling; the analytic value is
    correct, as smaller h and the 2-point estimate both converge to it.
  - **h = 3e-4 with ×3 passed 10/10 seeds tied and 10/10 untied**, worst rel
    err 1.5e-7 / 2.2e-7. Default seed 1337: worst 3.1e-8 tied, key-bias
    ratios ≤ 8e-17.
  - At ×3, attention is non-uniform and gradients sit well above the noise
    floor, while the same code is tested.
- **Not lost:** standard-init gradients are still covered exactly by the
  P3.7 PyTorch-autograd golden comparison (no FD noise).
- **Mutation evidence:** gradcheck failed on each of four planted backward
  bugs: a dropped LayerNorm term (52 tensors failing across the tied and
  untied runs), a missing attention dQ scale (36), a wrong GELU derivative
  factor (48), and the wrong LN-1 input in `model_backward` (30).
- **Impact:** test configuration only; no code contracts or formats change.

## 2026-11-18: Backward golden data (P3.7)

- **Change:**
  - **Generator:** `dev_only/gen_golden.py` now builds every parameter as a
    float64 leaf tensor, runs autograd on the mean loss, and adds
    `grad.<name>` for every parameter to `<case>_fwd.bin`.
  - **Regenerated files:** both committed cases (`tiny`, `tiny_untied_x10`)
    were regenerated with PyTorch 2.5.1 from the unchanged `_init.bin`
    inputs. Their `loss`/`losses`/`logits` tensors are **bit-identical** to
    the previous files (checked tensor by tensor). Only gradients were
    added, and the files grew from ~4 KB to 63–67 KB.
  - **Test:** `tests/test_golden.cpp` compares every parameter gradient,
    with per-tensor rel-L2 < 1e-4 (§10).
  - **AdamW:** the "after 5 AdamW steps" part of the §10 golden row belongs
    to P4.1 (which implements AdamW) and is added there.
- **Reason:** ROADMAP §10, P3.7. This regeneration was done with the
  generator, not by hand-editing the golden files (CLAUDE.md §2), because
  the generator gained an output, not because a test failed.
- **Measured** (worst per-tensor gradient rel-L2, limit 1e-4):

  | Build | `tiny` | `tiny_untied_x10` |
  |---|---|---|
  | float | 2.6e-7 | 5.7e-6 |
  | debug (float) | 4.0e-7 | 2.9e-5 |
  | double | 6.1e-16 | 7.6e-14 |

  The double-build `tiny` result confirms the standard-init gradients that
  the finite-difference gradcheck cannot resolve.
- **Impact:** CUDA/MPI builds compare against the same files (cross-version
  protocol, §10).

## 2026-11-18: AdamW golden trajectory; key-bias exception extended (P4.1), approved

- **Change:**
  - **Generator:** `dev_only/gen_golden.py` takes an optional third output,
    `<case>_adamw.bin`. It runs 5 steps of `torch.optim.AdamW` (float64)
    from the same init weights and batch: decay group = 2-D weights except
    `wpe`, global-norm clip 1.0, and the §2.3 schedule set by hand each step.
    It writes the hyperparameters, the per-step loss, the pre-clip grad norm,
    the lr, and every final parameter. Golden settings: lr 1e-3,
    min_lr_frac 0.1, warmup 2, max_steps 5, betas (0.9, 0.95), eps 1e-8,
    wd 0.1. Files: `tests/golden/tiny_adamw.bin` (58 KB) and
    `tiny_untied_x10_adamw.bin` (62 KB). The `_fwd.bin` files are unchanged.
  - **Test:** `tests/test_golden.cpp` runs the C++ step loop
    (`clip_grad_norm` → `lr_at` → `adamw_update`) and checks:
    - step losses rel < 1e-5;
    - grad norms rel < 1e-4;
    - lr rel < 1e-14;
    - final params per-tensor rel-L2 < 1e-4.
  - **Key-bias exception extended:** the structural-zero exception above
    (gradcheck, 2026-11-18) is extended to this one comparison, and the
    closed list stays closed otherwise. For each `qkv_b`, only the query and
    value slices go through the rel-L2 check. The key slice `[C, 2C)` must
    instead satisfy `max|value| ≤ steps · lr` (= 5e-3), the largest
    distance Adam can move a parameter from 0 in 5 steps.
  - **Golden lr is 1e-3, not 1e-2.**
- **Reasons:**
  - **Key slice:** its true gradient is exactly 0 (softmax shift
    invariance), so PyTorch's float64 values stay at ~1e-15. Our float
    gradient is rounding noise of ~1e-9, and Adam normalizes it by
    `sqrt(v)`, which turns noise into steps of size ~lr. A rel-L2 against
    ~0 cannot pass and says nothing about correctness.
  - **Golden lr:** at lr 1e-2 the ×10-weight untied case diverges
    chaotically in float: the step-5 loss rel error was 2.5e-4, and several
    biases sat at 1.1–1.5e-4. At 1e-3 the trajectory is well conditioned,
    so the comparison tests the optimizer, not float sensitivity.
- **Measured** (`make test`, `make debug`, `make test REAL=double`; worst
  values):

  | Build | case | step loss rel | grad-norm rel | params rel-L2 | key max \|value\| |
  |---|---|---|---|---|---|
  | float | tiny | 1.0e-8 | 5.7e-8 | 9.44e-7 | 6.8e-7 |
  | float | untied_x10 | 6.7e-7 | 3.7e-5 | 1.71e-5 | 3.8e-4 |
  | debug | tiny | 8.4e-9 | 4.8e-8 | 6.61e-7 | 4.4e-7 |
  | debug | untied_x10 | 4.2e-7 | 1.6e-5 | 1.41e-5 | 5.1e-4 |
  | double | tiny | 1.3e-16 | 1.5e-15 | 8.92e-16 | 5.7e-16 |
  | double | untied_x10 | 5.3e-15 | 2.0e-13 | 5.86e-14 | 8.5e-13 |

  The double build matches PyTorch to rounding on every tensor, including
  the key slice. This validates the update rule, the clip, the decay mask
  and the schedule exactly.
- **Mutation evidence:** the golden AdamW tests failed on each of four
  planted bugs:
  - dropped second-moment bias correction;
  - decay applied to every tensor;
  - cosine without the min-lr floor;
  - clip returning the post-clip norm.
- **Impact:** CUDA/MPI builds compare against the same files with the same
  key-slice rule. The `adamw_step` signature in `ops.h` is new (not a change
  to an existing contract).

## 2026-11-18: Training loop details (P4.2)

- **log.csv rows:** written at step 1, every `log_every` steps, and at the
  last step.
  - `train_loss`, `lr` and `grad_norm` are that step's values: deterministic,
    so builds can be compared row by row (`%.9g`).
  - The timing columns and `tok_per_s` are per-step means over the steps
    since the previous row; `step_ms` is the wall time of the whole step.
  - `tokens_seen` and `tok_per_s` count global tokens (B·T·world_size).
  - The frozen columns are unchanged.
- **Step body:** follows §9 with zeroing timed under `bwd` (decision above).
  - The loss is averaged over ranks under `comm`
    (`comm_allreduce_sum_double` / size).
  - `check_step_finite` aborts on a non-finite loss before the optimizer and
    on a non-finite grad norm after it (`clip_grad_norm` already refuses a
    non-finite norm before scaling).
  - After init, params are `comm_broadcast` from rank 0 (no-op in serial).
- **manifest.txt:** metadata lines start with `#`, so the config parser
  ignores them, followed by `config_to_text`. The manifest is therefore a
  valid `--config` file that reproduces the run (checked by a test and by
  hand).
  - Recorded: UTC date, git hash, build, compiler and flags, device, CPU
    model, cores, RAM, world size, parameter summary, train tokens and
    steps per epoch.
  - The Makefile passes the git hash (`-dirty` when tracked files differ
    from HEAD) and the flags to `src/train/manifest.cpp` only, through a
    stamp file, so a new commit recompiles one object.
- **Existing run directory:** files are overwritten, with a warning.
  Resuming is P4.3.
- **Not yet produced:** validation (P4.4) and checkpoints (P4.3) are not
  implemented. The loop leaves `val_loss`/`val_ppl` empty and writes no
  checkpoint files, and it says so in its startup log instead of failing,
  so the `smoke` preset (`eval_every=50`) can run. P4.3/P4.4 replace that
  notice.
- **Measured** (`bin/train_serial --config configs/smoke.cfg`, real
  `data/train.bin`, release float, this container's 4-core Xeon @ 2.10GHz):
  - first run: 54.5 s wall, of which 5.7 s user CPU; `data_ms` dominated
    (page-cache misses on the 927 MB mmapped file);
  - immediate rerun: 5.0 s, `data_ms` ≈ 0.03 ms/step;
  - both runs: loss 9.2202 → 6.2963, with identical loss/lr/grad_norm
    columns.
- **Impact:** CUDA/MPI builds use the same loop file; only the
  backend/comm shims differ.

## 2026-11-18: Checkpoint format and resume (P4.3)

- **Format** (`include/tslm/checkpoint.h`, version 1): a 128-byte
  little-endian header, then `params`, `m`, `v` as flat padded host buffers
  (§9).
  - **Header contents:** magic `TSCK`, version, ModelConfig, `step`,
    `tokens_seen`, loader `{epoch, step}`, `num_params`,
    `num_params_padded`.
  - **Additions beyond the §9 list:**
    - `real_bytes`: payload element size, 4 or 8;
    - `seed`, `global_batch` and `seq_len`: the loader position means
      nothing without them;
    - an FNV-1a 64 checksum of the payload;
    - 16 reserved zero bytes.
- **Why `real_bytes`:** the production builds are all float32, but the
  `REAL=double` build must be able to save and resume its own runs exactly.
  - A file with the other element size is converted on load: exact for
    float → double, rounded for double → float. A log line says so.
  - Both directions are tested: the float build loads a double file, and
    the double build loads a float file.
- **Why seed / T / global batch:** resuming with any of them changed would
  silently continue on a different data order, so a mismatch aborts.
  Model-config and parameter-count mismatches abort too.
- **Writing:**
  - The payload streams through a fixed 64 KB stack buffer
    (`copy_d2h`/`copy_h2d`), so no allocation happens in the loop and the
    code works on device pointers.
  - Each file is written to `<path>.tmp` and renamed.
  - `ckpt_<step>.bin` and `ckpt_latest.bin` are written as two full saves of
    identical bytes.
  - Saving happens after the step's timing (`step_ms` excludes I/O), rank 0
    only, followed by `comm_barrier`.
  - Cadence: every `ckpt_every` steps and always at `max_steps`
    (`ckpt_every=0`: only at the end).
- **Resume:** a new config key `resume` (checkpoint path; empty = fresh run).
  - It is a config key rather than an app-only flag, so a resumed run's
    manifest records it and reproduces the run.
  - Everything except params, m, v, step, tokens and loader position comes
    from the run's config. This lets `max_steps` be extended; a changed
    schedule is the user's choice.
  - In the same run directory, `log.csv` keeps rows up to the checkpoint
    step, and later rows (to be rerun) are dropped.
  - The AdamW step count is the checkpoint step. Training uses no randomness
    besides the loader permutation, which is a pure function of
    (seed, epoch).
- **Measured** (release float):
  - `tests/test_checkpoint.cpp`: resuming from step 10 of a 20-step run
    reproduces `ckpt_20.bin` byte for byte, both in a new directory and in
    place, crossing an epoch boundary at step 15. `log.csv` loss/lr/grad_norm
    are identical.
  - `configs/smoke.cfg` on real data: resuming from `ckpt_100.bin` gave a
    `ckpt_200.bin` byte-identical (`cmp`) to an uninterrupted run. The smoke
    checkpoint is 4,005,632 bytes; save time 13–18 ms for two files.
- **Mutation evidence:** the tests failed on each of five planted bugs:
  - loader state not restored;
  - AdamW step count off by one after resume;
  - `v` not saved;
  - checksum not verified;
  - old `log.csv` rows not dropped.
- **Impact:** all four builds read and write this format. Phase C ranks each
  load the same file (no broadcast needed); Phase B/D stream through the
  same `copy_*` calls.

## 2026-11-18: Validation pass (P4.4)

- **Fixed validation set:**
  - **What it is:** §9 says "first `val_batches` chunks", but the key is
    named for batches. It is read as the first `val_batches` *batches*:
    chunks `[0, val_batches·gB)` of `val_data` in file order, unshuffled.
  - **Batching:** batch i is chunks `[i·gB, (i+1)·gB)`, and rank r takes
    rows `[r·B, (r+1)·B)`, as in training (§4.5). The same tokens are used
    at every evaluation and in every build.
  - **Loader:** `DataLoader::fixed_batch` reads it without touching the
    shuffle state. A file too small for `val_batches` aborts at startup.
- **Loss:** `val_loss` = (sum of batch-mean losses over batches and ranks) /
  (val_batches · world_size). This equals the mean over all positions,
  because every rank-batch has B·T positions. Sums are in double, combined
  with `comm_allreduce_sum_double`. `val_ppl` = exp(`val_loss`).
- **Cadence:**
  - Validation runs every `eval_every` steps and at `max_steps`, after the
    step's timing, so `step_ms` excludes it (as with checkpoints).
  - Validation steps always get a `log.csv` row; `val_*` stay empty on
    other rows.
  - A fresh run also evaluates once before step 1 and prints the result to
    the console only. There is no step-0 row, because `train_loss` has no
    value there and the columns are fixed.
  - It is forward only and touches no params, grads or optimizer state.
    Tests show the training columns are identical whether validation runs
    every step or only at the end.
- **Measured:**
  - Fresh V = 10000 model on synthetic data (`tests/test_eval.cpp`, seeds 1,
    2, 1337): 9.21337, 9.21537, 9.20814 vs ln(10000) = 9.21034; the test
    bound is ±0.05.
  - `bin/train_serial --config configs/smoke.cfg` on real `data/val.bin`
    (8 batches, 1024 tokens): 9.2164 at init, then 7.8005 / 6.5740 /
    6.2122 / 6.1346 at steps 50 / 100 / 150 / 200. The train-loss column is
    unchanged from P4.2 (6.2963 at step 200).
- **Mutation evidence:** the tests failed on each of five planted bugs:
  - wrong mean divisor;
  - missing rank offset in `fixed_batch`;
  - `val_ppl` not exponentiated;
  - no validation at the last step;
  - every validation batch reading batch 0.
- **Impact:** the CUDA and MPI builds use the same loop and loader, so the
  val loss is comparable across builds (the §10 cross-version check: within
  1% after 100 steps).

## 2026-11-18: Overfit and smoke tests; smoke preset tuned; 100k fixture (P4.5), approved

- **Change:**
  - **`tests/test_smoke.cpp`** runs both §10 rows in `make test`, using
    `configs/smoke.cfg` loaded from disk. Only data paths and the output
    dir are overridden, plus steps and cadence for the overfit test.
  - **Smoke data:** the §10 "~1M-token subset" is replaced by a committed
    real-data fixture (approved), `tests/fixtures/smoke_train.bin` and
    `smoke_val.bin` (208 KB):
    - train: `prepare_data --max_tokens 100000`, 99,958 tokens, 522 stories;
    - val: the first 4,097 tokens of the matching `val.bin`, i.e. exactly
      the 32 fixed validation batches.

    It is regenerated byte-identically by the command in
    `tests/fixtures/README.md`. `dev_only/truncate_tokens.py` cuts the val
    file, offline only.
  - **ROADMAP §10** smoke row amended; the TinyStories THIRD_PARTY row
    records the redistributed excerpt (CDLA-Sharing-1.0).
  - **`smoke.cfg`:** `lr` 1e-3 → 1e-2 and `val_batches` 8 → 32. Its comment
    had marked these as placeholders to tune in P4.5.
- **Reason:**
  - CLAUDE.md §6 forbids tests that need the dataset, and a 1M subset
    (2 MB of tokens) is too large to commit.
  - 200 steps × 4 × 32 reads only 25,600 tokens, so 100k is never repeated
    within an epoch, and the subset is still real text.
  - At lr 1e-3 neither §10 criterion holds (measured below). 32 validation
    batches (4,096 tokens) make the val estimate less noisy at negligible
    cost.
- **Criteria as implemented:**
  - **Overfit:** a token file with exactly one global batch (the first 4
    chunks of the fixture, written at test time), 300 steps, train loss
    < 0.1.
  - **Smoke:** `val_loss` at steps 50/100/150/200 decreases "coarsely",
    meaning each may exceed the previous by at most 0.05; it must fall by
    more than 0.3 overall and end below 6.0. Wall time must be under 60 s,
    asserted in release builds only (the -O0 sanitizer build is not the
    timed configuration; the time is printed in all builds).
- **Measured** (release float, this container):

  | lr | smoke val at 50 / 100 / 150 / 200 (100k fixture) | overfit loss at 300 |
  |---|---|---|
  | 1e-3 | 7.85 / 6.60 / 6.21 / 6.13 (1M subset, 8 val batches) | 1.9766 |
  | 3e-3 | 6.19 / 6.12 / 6.07 / 6.04 (1M subset, 8 val batches) | 0.0061 |
  | 1e-2 | 6.2771 / 6.0214 / 5.7996 / 5.7444 | 0.0002 |

  - At lr 1e-2 on a real 1M subset, val ended at 5.76 (8 val batches), so
    the 100k fixture is representative.
  - `make test` times at lr 1e-2: smoke 6.4 s, overfit 7.6 s.
- **Mutation evidence:**
  - Restoring lr 1e-3 fails both tests.
  - Disabling gradient clipping does not fail them: the smoke run barely
    clips, and clipping is covered exactly by `test_optim`, the golden AdamW
    test and the reference-loop test.
- **Sanitizer build:**
  - A debug (-O0 + ASan/UBSan) step takes about 1.2 s; the 300-step overfit
    run alone took 377 s. So `make debug` runs a 10-step version of both
    tests (validation and checkpoint included) that checks only finite,
    decreasing losses, and the test prints that it did.
  - The §10 criteria are asserted in the release and `REAL=double` builds.
    Double measured: overfit 0.0002; smoke val 6.2771 / 6.0214 / 5.7999 /
    5.7434.
  - Times: `make test` 21 s, `make debug` 95 s, `make test REAL=double` 32 s.
- **`tests/test_config.cpp`** pins each preset's lr. The smoke value was
  updated 1e-3 → 1e-2 together with the preset; it is a deliberate retune,
  not a weakened test.
- **Full dataset:** `bin/train_serial --config configs/smoke.cfg` on the
  full `data/` now ends at val 5.7001 (step 200).
- **Impact:** the smoke preset is also benchmark workload W-C (§12). Its lr
  changes the numbers, not the cost per step.

## 2026-11-18: Sign-off tests for determinism, causality, resume, param counts (P5.1)

- **Coverage map** (the four P5.1 layers of ROADMAP §10, all in `make test`):

  | Layer | §10 criterion | Test |
  |---|---|---|
  | Param count | each preset matches §2.2 | `test_layout.cpp` `param_counts_match_roadmap` (base/small tied and untied exactly; smoke from the formula), since P0.4 |
  | Determinism | 2 runs × 20 steps: log losses bit-identical, final param checksum identical | `test_signoff.cpp` `determinism_two_runs` (new) |
  | Resume | 20 = 10 + checkpoint + 10, bit-identical params | `test_signoff.cpp` `resume_matches_uninterrupted` (new, smoke scale); `test_checkpoint.cpp` (tiny model, both directories) |
  | Causality | perturb token t; logits at positions < t unchanged | `test_signoff.cpp` `causality_full_model` (new, full model); `test_attention.cpp` (op level) |

- **Determinism and resume:** both run the `smoke` preset on the committed
  real-data fixture with `log_every=1`.
  - **Determinism:** every numeric `log.csv` column (step, tokens,
    train/val loss, ppl, lr, grad norm) must match. The final checkpoint
    must be byte-identical, and the FNV-1a of the final params is printed.
  - **Second run:** it runs in a forked child whose heap is dirtied first:
    2,000 blocks filled with 0xA5, every other one freed.
- **Why dirty the heap:** a plain `fork()` copies the parent's heap, so the
  child allocates at the same addresses as the parent. A planted bug that
  scaled lr by a buffer address passed without the dirtying and failed with
  it (measured). This catches address dependence and reads of reused small
  heap blocks. Uninitialized reads of fresh `mmap` pages (always zero) are
  not caught; that would need MemorySanitizer, which is not in the
  toolchain.
- **Causality:** a 2-layer model, tied and untied, perturbing batch row 0 at
  t ∈ {0, 1, 7, 15}.
  - Logits at positions < t must be bit-identical (`memcmp`).
  - Position t must change.
  - Batch row 1 must be bit-identical.
  - A planted one-token look-ahead in attention forward fails it.
- **Debug build:** determinism runs 2 × 6 steps and resume runs 6 = 3 + 3
  (a smoke step takes ~1.2 s under -O0 + sanitizers); causality is
  unchanged.
- **Measured** (this container): `test_signoff` takes 2.2 s in release.
  Final params FNV-1a, identical in both runs of each build:

  | Build | FNV-1a |
  |---|---|
  | release float | `0d80323551e3bb51` |
  | double | `a212a0f0162c37b2` |
  | debug, 6 steps | `3f1add97f2972ba6` |

  - The release value was reproduced from a from-scratch rebuild of
    `build/release-cpu-serial-float` and by three separate executions.
  - The very first test binary printed `3a787b8b4853b93d` (both runs
    agreeing) before a later rebuild. Its linked objects cannot be
    reconstructed, so that value is not used.
  - The checksum is a per-binary reference: different compilers or flags may
    legitimately round differently. The test requires only run-to-run
    equality.
- **Full suite:** `make test` 22 s, `make debug` 122 s,
  `make test REAL=double` 31 s; 27/27 in each.
- **Impact:** these tests are the §10 reference that Phases B–D must pass
  unchanged on their own builds.

## 2026-11-18: P5.2 run setup; run executed off-container (approved)

- **Change:**
  - **`configs/small.cfg` run values** (they had been placeholders "set in
    P5.2"):
    - `max_steps` 5000 → 2400: one epoch of the 20M-token subset is 2,441
      steps, so no sequence repeats.
    - `eval_every` 250 → 100.
    - `ckpt_every` 1000 → 250.

    Model and optimizer values are unchanged.
  - **Data:** `prepare_data --max_tokens 20000000` gives 19,999,905 tokens
    and 93,024 stories, with train coverage 99.8957%, val coverage 99.8648%
    and vocab hash `4de4b6c3947630ff`.
  - **`dev_only/plot_log.py`:** draws SVG curves from `log.csv` using the
    standard library only, so no plotting dependency (e.g. matplotlib) is
    added.
  - **`docs/RUNS.md`:** exact commands, a resume recipe, and the plateau
    criterion, fixed before the run.
- **Where it runs (approved):** the full run executes on a teammate machine
  or the cluster, not in this cloud container.
  - Measured here: 3.8 s/step warm, which puts the run at about 2.7 h
    including validation.
  - This container is reclaimed when idle and caps one background command
    at 2 h.
  - The returned `log.csv` is then plotted and assessed against the
    criterion. Results are recorded only from that file.
- **Pilot (here):** the production command shortened to 20 steps.
  - Loss 9.2461 → 7.4608; val 9.2382 at init, then 7.9299 / 7.4273.
  - Resuming in place from step 10 reproduced `ckpt_20.bin` byte for byte.
  - It validates the pipeline only.
- **Impact:** none on code or formats. The `small` preset is also benchmark
  workload W-A, which uses fixed step counts, so `max_steps` there is
  overridden.

## 2026-11-18: Generation app and sampling rules (P6.1)

- **Library:** `include/tslm/generate.h`, `src/train/generate.cpp`.
  - `sample_token` is host-side (§4.8). Its rules:
    - `<unk>` is excluded unless `--allow_unk 1`, since it decodes to no
      text.
    - Greedy takes the argmax, with ties going to the lowest id.
    - Otherwise: top-k (ties ranked by lower id), then
      softmax(logit / temperature) in double, accumulated in id order, and
      one `Rng::uniform()` draw.
  - `generate_ids` runs `model_forward` with B = 1 over a sliding window of
    the last `max_seq_len` tokens (no KV cache, a Phase A non-goal). It
    copies the last row of logits to the host and stops at EOS (not
    returned) or `max_new`.
  - Randomness uses only `Rng(seed, SAMPLING_STREAM = 1000000)`, a stream
    separate from init (0..#tensors) and data order (100 + epoch), so a run
    with the same options and seed is reproducible.
- **App:** `apps/generate.cpp`.
  - The model shape comes from the checkpoint header.
  - The prompt is encoded by our BPE, mapped to vocab ids (unknown → `<unk>`
    with a warning) and prefixed with EOS, which precedes every story in the
    training stream.
  - Output is the prompt plus the decoded continuation.
- **Known gap:** nothing ties a checkpoint to its `vocab_map.txt`; only the
  size is checked. A mismatched map would decode wrong words silently. A
  real fix (a vocab hash in the checkpoint or manifest) would be a format
  change and needs the contract process. For now it is documented in the
  app header and README.
- **DoD status:**
  - **Reproducible greedy output:** met and tested. Two runs give identical
    tokens, and each token equals the argmax of a direct forward over the
    window, including a context longer than `max_seq_len`.
  - **Grammatical continuations on `small`:** pending the P5.2 checkpoint.
    The smoke model (333k params, 200 steps) yields word salad, as
    expected.
- **Measured** (`tests/test_generate.cpp`): sampled frequencies over 200k
  draws match softmax(l/0.7) within 5 standard errors.
- **Mutation evidence:** the tests failed on each of four planted bugs:
  - a window over the first tokens instead of the last;
  - greedy ties going to the higher id;
  - temperature multiplied instead of divided;
  - EOS returned.

## 2026-11-18: Correction: release-float numbers recorded from a stale build (P4.5, P5.1)

- **What happened:**
  - Between P4.4 and P5.1, the incremental release-float build linked an
    object file that did not match its committed source.
  - The most likely cause: one of the mutation checks (plant a bug, build,
    restore the file with `cp`) left an object compiled from a mutated
    variant that `make` did not rebuild.
  - Its numerics differed from a fresh build only in the last bits. It
    passed every tolerance-based test (gradcheck, golden, smoke criteria),
    so nothing flagged it.
  - It disappeared in P5.1, when a mutation check forced
    `src/ops/attention_cpu.cpp` to recompile. That is consistent with the
    stale object being `attention_cpu.o`, but this was not proven.
- **Evidence (2026-11-18):**
  - The P4.5 commit (`a9e214c`) built from scratch in a separate worktree
    gives the same smoke result as today's build: train 6.1013, val 5.6889.
    The training code has not changed since P4.4, and the current binary
    reproduces itself byte for byte.
  - A from-scratch `build/release-cpu-serial-float` gives the values in the
    table below.
  - The lr 1e-3 smoke numbers recorded in P4.2–P4.4 (train 6.2963, val
    6.1346) reproduce exactly. The difference only shows at lr 1e-2, where
    small rounding differences are amplified over 200 steps.
- **Corrected values** (release float; every other recorded number was
  checked and still holds):

  | Record | Recorded | From a clean build |
  |---|---|---|
  | P4.5: `train_serial --config configs/smoke.cfg` on full `data/`, step 200 | train 6.0728, val 5.7001 | train 6.1013, val 5.6889 |
  | P4.5: `test_smoke` val at step 200 (fixture) | 5.7444 | 5.7445 (steps 50/100/150 unchanged: 6.2771 / 6.0214 / 5.7996) |
  | P5.1: first `test_signoff` final-params FNV-1a | `3a787b8b4853b93d` (already marked unusable) | `0d80323551e3bb51` (as recorded later in P5.1) |

  - All §10 criteria still pass with the same margins.
  - Unaffected and re-verified from scratch builds today:
    - double: smoke val 5.7434, overfit 0.0002, FNV `a212a0f0162c37b2`;
    - debug: FNV `3f1add97f2972ba6`;
    - release overfit: 0.0002.
  - `docs/STATUS.md` quotes "val loss 5.70" for the full-data smoke run. It
    will read 5.69 at its next requested update; STATUS is updated only on
    request.
- **Procedure from now on:**
  1. After a mutation check, restore the file and then `touch` it, so
     `make` always recompiles the restored source.
  2. Before recording any number in DECISIONS, RUNS or a CSV, rebuild the
     configuration that produced it from scratch (`rm -rf build/<tag>`, or
     `make clean`), and record the number from that build.
- **Impact:** no code change. The earlier entries stay as written
  (append-only log); this entry supersedes their affected numbers.

## 2026-11-18: Fixed prompt set, eval app and samples file layout (P6.2)

- **`eval/prompts.txt`:** 10 prompts written for this project in the style
  of the TinyStories paper examples (none copied):
  - 3 story openers;
  - 3 factual (fridge, night sky, rain);
  - 2 reasoning (counting, melting);
  - 2 consistency (who has which ball; dad helping with a stuck kite).

  The format is `<id> TAB <category> TAB <text>` with `#` comments, chosen
  so the text can contain quotes and commas. The file is frozen: its
  FNV-1a 64 is written into every samples file.
- **`bin/eval`:** for every prompt, one greedy and one temperature-0.8
  completion with seed 1337, at most 120 tokens, stopping at EOS.
  - These settings are compile-time constants, not options, so every run
    and build uses the same ones (the DoD's "stable across versions").
  - Output goes to `samples_<step>.txt` next to the checkpoint (§9 run
    outputs).
- **Layout:** fixed by `include/tslm/samples.h` and pinned by an exact
  expected string in `tests/test_samples.cpp`.
  - A 6-line `#` header: format version, checkpoint and step, model, build,
    prompts path/count/hash, settings.
  - Then per prompt a `=== prompt <id> [<category>] ===` block with greedy
    and sampled sections, each showing the prompt plus continuation.
  - There is no date or timing, so the file is byte-reproducible; the
    smoke checkpoint gave identical files on two runs.
  - Changes to the layout go through the contract process.
- **Shared code:** prompt encoding and decoding moved from
  `apps/generate.cpp` into `TextCodec` (`include/tslm/text_codec.h`) so
  `generate` and `eval` encode prompts identically. `generate` output is
  unchanged (checked on the smoke checkpoint).
- **Not yet meaningful:** the content of the completions. It needs the P5.2
  `small` checkpoint, since the smoke model produces newlines and word
  salad. Scoring is P6.3.
- **Mutation evidence:** the tests failed on each of two planted bugs: a
  dropped prompt-id ordering check, and a dropped "stopped at EOS" marker.

## 2026-11-18: Scoring template and rubric (P6.3); pilot pending

- **Change:**
  - **`eval/scores.csv`:** a header-only template with the §6 P6.3 columns,
    `milestone,prompt_id,grammar,consistency,sense,rater,notes`. The header
    is pinned by `tests/test_samples.cpp` (D6: format stays stable).
  - **`eval/RUBRIC.md`:**
    - anchored 0–5 scales for grammar, consistency and sense;
    - scoring rules and illustrative examples (written for the rubric, not
      model output);
    - a milestone naming convention (`<version>-<preset>-step<step>`);
    - a pilot procedure.
- **Which completion is scored:** the temperature-0.8 one. The CSV has no
  greedy/sampled column, and the specified format was kept rather than
  extended. Greedy completions of small models tend to loop, which would
  mostly measure the decoding rule; they remain in the samples files for
  build comparisons.
- **Pilot criterion:** the DoD says "agree within ±1". It is made concrete
  as: at least 27 of the 30 score pairs (10 prompts × 3 dimensions) differ
  by ≤ 1, and none by more than 2. On failure, the raters refine the
  anchors and re-pilot on a different samples file.
- **DoD status: pending.** The pilot needs two human raters and samples from
  a trained checkpoint (the P5.2 `small` run, still to be executed). No
  scores have been entered, and none were produced by the assistant.

## 2026-11-18: Bench app, prewarm rule and first serial benchmarks (P7.1)

- **What is timed:** `bin/bench` times exactly the training step.
  `train_step()` was extracted from `train_run` and is shared by both.
  This was verified behaviour-preserving: identical smoke values and
  final-params checksum `0d80323551e3bb51`.
- **Per run:**
  - prewarm the training token file;
  - fresh model from the seed;
  - `max_steps` steps, the first 3 discarded;
  - one CSV row in the frozen §12 columns.
- **Definitions:**
  - `steps` = total steps run (warmup included). All versions use the same
    definition, so speedups compare like with like.
  - `median_step_ms` / `mean_step_ms` are taken over the measured steps.
  - `tok_per_s` = global tokens per step / median step.
  - Phase columns are per-step means over the measured steps.
  - `peak_mem_MB` = process peak RSS (`ru_maxrss`).
  - `machine_id` = "CPU model | cores | RAM", with commas replaced.
- **Prewarm adopted** (the ROADMAP P7.1 proposal): a §12 line was added
  saying every version reads the whole token file once before the first
  step. The read is recorded in `bench/<version>_<workload>.manifest.txt`.
- **Results** (`bench/serial_W-C.csv`, `bench/serial_W-A.csv`):
  - Conditions: clean release build of commit `e777b9f` on this container
    (Intel Xeon @ 2.30GHz, 4 cores, 16 GB); 3 runs each.

  | Workload | median_step_ms per run | max deviation from mean | range | tok/s |
  |---|---|---|---|---|
  | W-C (smoke, 200 steps, B=4, T=32) | 19.851 / 20.287 / 20.078 | 1.10% | 2.20% | 6309–6448 |
  | W-A (small, 50 steps, B=32, T=256) | 3640.001 / 3623.407 / 3567.132 | 1.19% | 2.04% | 2251–2297 |

  - DoD "reproducible within ±3% across 3 runs" is met for both.
  - W-A per-step phase means: forward about 1.40 s, backward 2.16–2.24 s,
    optimizer about 7.6 ms, data about 0.13 ms.
  - The serial attention computes only the causal lower triangle (see
    `docs/PROFILE.md`), so a version that computes the full tile does about
    2× the attention arithmetic. Comparisons must say which it uses.
  - W-B (base) was not run; the §14 gate requires only W-A and W-C.
- **Host note:** this container moved between CPUs during the session. It
  was "Xeon @ 2.10GHz" until about 05:30 UTC and "Xeon @ 2.30GHz with
  AVX-512" from about 12:00 UTC. These benchmarks are on the 2.30GHz host
  only, from a build compiled there.

## 2026-11-18: Update to the stale-build correction: likely cause was a CPU change; Makefile target stamp

- **Revised cause** of the release-float discrepancy in "Correction:
  release-float numbers recorded from a stale build":
  - The cause recorded there (an object left over from a mutation check) is
    probably wrong.
  - The container moved between hosts during the session: "Intel Xeon @
    2.10GHz" in every manifest up to 05:30 UTC, then "Intel Xeon @ 2.30GHz"
    with AVX-512 (`-march=native` defines `__AVX512F__`,
    `__tune_graniterapids__`) from about 12:00 UTC.
  - The release objects had been compiled on the first host, and `make` kept
    reusing them on the second, because nothing in the build depended on the
    CPU.
  - P5.1's first test binary (checksum `3a787b8b4853b93d`) ran with those
    objects. The checksum became `0d80323551e3bb51` exactly when a mutation
    check forced `attention_cpu.o` to recompile on the new host.
  - The P4.5 values (5.7444; 6.0728 / 5.7001) were produced with
    first-host objects as well.
  - This fits the timeline better than a mutation leftover. Neither cause
    can now be proven, because the first host is gone.
  - The corrected numbers in that entry stand: they come from clean builds
    on the current host.
- **What it means:** with `-march=native`, results are bit-reproducible per
  binary, and per (compiler, flags, CPU) build. They are not guaranteed
  across CPUs. Recorded numbers must name the machine; bench rows and
  manifests already do.
- **Makefile change:** a code-generation target stamp.
  - `TARGET_ID` is a checksum of `$(CXX) $(CXXFLAGS) -dM -E` (the
    compiler's predefined macros under the actual flags, which include the
    ISA and tuning macros that `-march=native` selects). It is kept in
    `build/<tag>/target.stamp` and rewritten only when it changes.
  - Every object depends on the stamp, so a different CPU, compiler or flag
    set rebuilds everything.
  - Verified: an unchanged host gives a no-op rebuild; overwriting the stamp
    (a simulated CPU change) recompiled all 39 library and app objects; a
    second run was again a no-op.
  - This needs only the compiler, no `/proc/cpuinfo`, so it works on Linux
    and macOS hosts alike.
- **`docs/RUNS.md`:** the P5.2 pilot's 3.8 s/step was measured on the
  2.30GHz AVX-512 host (it ran at 12:16 UTC), not the 2.10GHz one. The
  machine description there was corrected.
- **Procedure:** the two rules from the correction entry still hold (touch
  after restoring a mutated file; clean rebuild before recording numbers).
  The stamp is an additional safeguard, not a replacement.

## 2026-11-18: README completed and verified from a clean clone (P7.3)

- **Change:** `README.md` gained:
  - a quick start (clone to evaluated smoke model);
  - three reproduction recipes (smoke run, the P5.2 `small` run,
    benchmarks);
  - the reference-machine table;
  - a verification note.

  The golden-data section now points to `tests/golden/README.md` for the
  regeneration commands instead of listing an abbreviated, non-runnable
  `...` command.
- **Verification method:** a script ran every README command in README order
  in a fresh `git clone https://github.com/ckrvtz/cs455team3.git`, on the
  reference machine (Xeon @ 2.30GHz AVX-512, 4 cores, 16 GB, Ubuntu 24.04.5,
  g++ 13.3.0, GNU Make 4.3).
  - The clone needed one extra step that is not in the README,
    `git checkout claude/wizardly-einstein-0ilutz`, because the work is not
    yet merged to the default branch.
  - The two `small`-run training commands were run until they proved
    themselves: the first to its step-250 checkpoint, the resume to step
    260. Then they were stopped.
- **Log** (status, seconds, command):

```
  OK 1s :: git clone https://github.com/ckrvtz/cs455team3.git
  OK 0s :: git checkout claude/wizardly-einstein-0ilutz
  OK 16s :: make
  OK 47s :: make test
  OK 31s :: scripts/download_data.sh
  OK 35s :: bin/prepare_data
  OK 6s :: bin/train_serial --config configs/smoke.cfg
  OK 0s :: bin/generate --ckpt runs/smoke/ckpt_latest.bin --prompt "Once upon a time" --temperature 0.8 --top_k 50 --seed 7
  OK 2s :: bin/eval --ckpt runs/smoke/ckpt_latest.bin
  OK 147s :: make debug
  OK 70s :: make test REAL=double
  OK 0s :: make dist
  OK 4s :: make REAL=double
  OK 0s :: bin/release-double/gradcheck
  OK 0s :: bin/release-double/gradcheck --tie_embeddings 0
  OK 0s :: bin/inspect_data --n 3
  OK 2s :: bin/train_serial --config configs/smoke.cfg --max_steps 50 --run_name try1
  OK 6s :: bin/train_serial --config configs/smoke.cfg --ckpt_every 100
  OK 3s :: bin/train_serial --config configs/smoke.cfg --ckpt_every 100 --resume runs/smoke/ckpt_100.bin
  OK 1s :: bin/generate --ckpt runs/smoke/ckpt_latest.bin --prompt "Once upon a time" --greedy 1 --max_new 40
  OK 0s :: bin/generate --ckpt runs/smoke/ckpt_latest.bin --prompt "Once upon a time" --temperature 0.8 --top_k 50 --seed 7
  OK 2s :: bin/eval --ckpt runs/smoke/ckpt_latest.bin
  OK 0s :: mkdir -p data/p52
  OK 2s :: bin/prepare_data --max_tokens 20000000 --out_dir data/p52
  OK(stopped after: checkpoint runs/small_p52/ckpt_250.bin (+ ckpt_latest.bin), 74 ms) 1006s :: bin/train_serial --config configs/small.cfg --train_data data/p52/train.bin --val_data data/p52/val.bin --run_name small_p52
  OK(stopped after: step    260/2400 | loss 4.0684 | lr 9.983e-04 | gnorm 0.979 | 3696.8 m) 40s :: bin/train_serial --config configs/small.cfg --train_data data/p52/train.bin --val_data data/p52/val.bin --run_name small_p52 --resume runs/small_p52/ckpt_latest.bin
  OK 0s :: python3 dev_only/plot_log.py runs/small_p52/curves.svg runs/small_p52/log.csv
  OK 16s :: bin/eval --ckpt runs/small_p52/ckpt_latest.bin --vocab_map data/p52/vocab_map.txt
  OK 18s :: make clean && make
  OK 13s :: scripts/bench.sh W-C
  OK 557s :: scripts/bench.sh W-A
  FAIL(141) 63s :: scripts/profile.sh
  OK 0s :: python3 dev_only/plot_log.py curves.svg runs/small_p52/log.csv
  TOTAL 2088s
```

- **Results:**
  - 32 of 33 commands passed. The one failure was `scripts/profile.sh`,
    exit 141 (SIGPIPE): gprof was piped into `head -45` under
    `set -o pipefail`. It had passed in the working copy only because
    gprof's output happened to fit in the pipe buffer.
  - Fix: the script uses `sed -n '1,45p'`, which reads all input. It passed
    twice in the clone afterwards. Its numbers agree with the committed
    profile within run-to-run noise (matmul backward 55.6% vs 56.9%), so the
    committed profile and `docs/PROFILE.md` were not regenerated.
  - Quick start: 138 s of machine time.
- **Observed on the way** (an early indication, not a P5.2 result): at step
  200 of the `small` run, val loss was 4.2254. The step-250 samples were
  TinyStories-like fragments; greedy decoding looped ("I'm sorry, ..."), as
  RUBRIC.md anticipates.
- **DoD:** every README command was verified in that run, and a teammate's
  attended time is the quick start plus starting the unattended jobs. The
  "under 30 min" part is a statement about a person's time, so it can only
  be confirmed by a teammate repeating it.

## 2026-11-18: CUDA/MPI hand-off notes (P7.4)

- **`docs/HANDOFF.md`:** one paragraph for each of the 18 `ops.h` functions
  (checked mechanically against the header). Each covers shapes and layout,
  overwrite vs accumulate, the special cases the serial tests rely on, and
  a tolerance against serial. The special cases include:
  - repeated-token accumulation;
  - the tied-`wte` gradient that must never be overwritten;
  - the exact-zero causal upper triangle of `att`;
  - the key-bias structural zero;
  - the stable GELU form;
  - double reductions for the loss and the clip norm;
  - AdamW bias corrections computed once in double.
- **Tolerances:** the per-op tolerances are marked PROPOSED (serial accuracy
  plus room for reordered float sums), for Phase B to confirm or revise.
  The binding criteria remain the ROADMAP §10 cross-version protocol and the
  unchanged serial test suite.
- **Memory per preset:** for both head variants, computed with
  `make_param_layout` / `make_act_layout` (float):
  - `small` B=32, T=256: 1,267.9 MB tied;
  - `base`: 2,050.4 MB tied;
  - `smoke`: 20.3 MB tied.

  Logits, probs and d_logits are 312.5 MB each for `small` and `base`.
- **Not a contract change:** `ops.h` is unchanged; this document describes
  it.

## 2026-11-18: CUDA and MPI build stubs (P7.5)

- **Change:**
  - **`src/ops/ops_cuda.cu`:** an `#error` stub listing every `ops.h`
    function Phase B must implement, and the backend file it also needs.
  - **`src/comm/comm_mpi.cpp`:** an `#error` stub with the MPI mapping of
    each `comm.h` call.

  In both, the `#error` comes before any include, so a missing CUDA or MPI
  installation is never what gets reported.
- **Makefile:**
  - `NVCC ?= nvcc` and `MPICXX ?= mpicxx`.
  - `BACKEND=cuda` adds `src/*/*_cuda.cu` to the library, compiled by
    `$(NVCC)` with the -D/-I flags (not g++'s `-MMD`/`-march`/warning
    flags).
  - `COMM=mpi` compiles everything with `$(MPICXX)`.
  - If the tool is not on PATH, make stops before compiling, with one
    message naming the tool, how to point at it, and the stub to read.
    `clean` and `dist` still work.
- **Verified here** (no CUDA or MPI installed):
  - `make BACKEND=cuda`, `make COMM=mpi` and both together stop with the
    toolchain message.
  - With stand-in tools (`MPICXX=g++`; an `nvcc` wrapper running
    `g++ -x c++`), the build stops at the existing `build_config.h` guards
    ("not supported yet (Phase B/C)").
  - Compiling the stubs alone through the real rules, including the new
    `.cu` rule, stops at each stub's own `#error`.
  - Default builds never reference the stubs.
- **Kept:** the `build_config.h` guards stay until each phase lands. Each
  phase removes its own guard and replaces its stub.

## 2026-11-18: P5.2 `small` run results; cross-machine bit-identity (evidence on the stale-build cause)

- **Run:** executed by a teammate on an Intel Core i7-6820HQ (AVX2) with
  g++ 16.2.1. `log.csv` and `manifest.txt` are committed in
  `docs/runs/small_p52/`, with `curves.svg`. Details and tables are in
  `docs/RUNS.md`.
- **Results:**
  - final val loss 2.6455 (ppl 14.1) after 2,400 steps (19.66M tokens);
  - val decreased at every one of the 24 evaluations;
  - no non-finite values.
- **Plateau criterion** (fixed before the run): criteria 1 and 3 met;
  criterion 2 (train − val gap within ±0.1) **not met**, +0.106.
  - The gap is val below train, and its train side is a mean of only 10
    logged single-step losses. Both facts are recorded but do not change
    the result.
  - **The P5.2 DoD ("a loss plateau you can defend") is left to the team.**
    Options:
    - accept it with the caveat above;
    - measure train loss properly with `evaluate()` on fixed training
      batches from the final checkpoint;
    - run longer on more data (P5.2 allows up to 50M tokens).
- **Cross-machine bit-identity:** the 108 logged values for steps 1–260
  (train loss, val loss, lr, grad norm) are identical, to all printed
  digits, to the clean-clone verification run of P7.3. That run used a Xeon
  @ 2.30GHz with AVX-512 and g++ 13.3.0, from a from-scratch build.
- **Consequence for "Update to the stale-build correction":** that entry
  attributed the release-float discrepancy to object files compiled for a
  previous CPU. The bit-identity above shows that this code gives the same
  results across a different CPU generation, ISA width (AVX2 vs AVX-512) and
  compiler major version. That makes the CPU-change explanation much less
  likely.
  - The earlier explanation, an object left over from a mutation check (see
    "Correction: release-float numbers recorded from a stale build"), is
    again the more plausible one.
  - Neither can be proven now. The corrected numbers and both safeguards
    still stand: the clean-rebuild procedure, and the target stamp, which
    still prevents mixing objects from different compilers or flags.

## 2026-11-18: P5.2 supplementary gap measurement; P6.1 generation check; samples for the P6.3 pilot

- **Supplementary measurement** (chosen by the team after criterion 2
  missed; method fixed before computing):
  - **Tool:** a new `bin/eval_loss` (a thin app around the tested
    `evaluate()`), which reproduced the run's final val_loss exactly
    (2.64546051) from the returned checkpoint on this machine.
  - **Result:** final model on the first 20 train batches = 2.8296. Gap to
    final val = +0.184 > 0.1: **not met**.
- **Diagnostic** (after the miss, recorded as such): on 100 batches each,
  train 2.7815 vs val 2.7668 (gap +0.015). The fixed 20-batch validation
  slice is about 0.12 easier than the broader validation set, so the
  criterion-2 gap is a property of that slice, not of the model.
- **Recommendation to the team:**
  - Accept the plateau with this evidence, rather than start a longer run
    (which would lower train loss and is unlikely to close a val-below-train
    gap).
  - If the criterion is used again, define it on more batches, or on
    `evaluate()` of fixed train and val batches of equal size.
  - Verdict pending.
- **P6.1:** greedy generation from the final checkpoint is byte-identical
  across runs, and the continuations are mostly grammatical TinyStories-style
  text (`docs/RUNS.md`). Both DoD points are met.
- **P6.2/P6.3:** `docs/runs/small_p52/samples_2400.txt` is the pilot set
  (11 KB, byte-identical on rerun). The pilot itself needs two human raters.
- **Checkpoint:** `runs/small_p52/ckpt_latest.bin` (20.5 MB) stays
  gitignored.

## 2026-11-18: P5.2 verdict: plateau accepted (team decision)

- **Decision:** the team accepts the P5.2 `small` run as a defensible loss
  plateau. P5.2 is done.
- **Basis** (all recorded in `docs/RUNS.md` and the two preceding entries):
  - The final val loss is 2.6455 (ppl 14.1), inside the 2–3 range ROADMAP
    §10 expects for truncated serial runs. Val decreased at every one of the
    24 evaluations.
  - Plateau criteria 1 (val drop < 0.05 over the last 500 steps: 0.0479)
    and 3 (no NaN, no val increase > 0.02) were met.
  - Criterion 2 (train/val gap within ±0.1) was not met: +0.106 as
    originally defined, and +0.184 with the pre-specified supplementary
    measurement on 20 fixed training batches. On 100 batches of each file
    the gap is +0.015. The miss comes from the fixed 20-batch validation
    slice being about 0.12 easier than the broader validation set; it is not
    a train/val difference in the model. A longer run would not address it.
  - The misses stay on the record; they are not reinterpreted as passes.
- **Follow-up for future plateau checks:** define the gap on `evaluate()` of
  equal-sized fixed train and val sets of at least 100 batches each (e.g.
  `bin/eval_loss --batches 100`). Do not use the mean of logged single-step
  losses against the 20-batch validation slice.
- **Status of related tasks:**
  - P6.1 is done (see the previous entry).
  - The P6.3 two-rater pilot is still pending (`docs/runs/small_p52/samples_2400.txt`).
  - P5.3 (Serial Complete review) can proceed once the pilot is recorded.

## 2026-11-18: Phase B team decisions (ROADMAP_CUDA.md §3: D-B1, D-B2, D-B8, D-B9, D-B11)

- **D-B1, target GPU:** an NVIDIA Quadro M2000M, driver 580.178.04
  (`nvidia-smi` reports CUDA 13.0, the newest runtime this driver supports),
  CUDA Toolkit `nvcc` 12.9.
  - **Implications** (from NVIDIA's published specifications; each is
    confirmed on the machine in B0.1 with `cudaGetDeviceProperties`):
    - Maxwell GM107, compute capability **5.0**: build `-arch=sm_50`.
    - 640 CUDA cores in 5 SMs, about 1.4 TFLOP/s FP32 peak.
    - FP64 at 1/32 of the FP32 rate.
    - 4 GB GDDR5, about 80 GB/s.
    - 48 KB shared memory per block.
    - No tensor cores (TF32 and FP16 tensor paths do not exist).
  - **Toolkit:** CUDA 13.0 removed offline compilation for GPUs below
    compute capability 7.5 (Maxwell, Pascal, Volta), per NVIDIA's CUDA 13.0
    release notes. Builds therefore use **nvcc 12.9**, which still targets
    sm_50 (with a deprecation warning that the Makefile silences with
    `-Wno-deprecated-gpu-targets`). The toolkit must not be upgraded to
    13.x for this GPU. Driver 580 runs 12.9-built code.
  - **Memory:** `base` at B=32 needs 2,050 MB (HANDOFF) plus the CUDA
    context and cuBLAS workspace, which fits in 4 GB. If the GPU also drives
    a display, less is free and a kernel time limit (watchdog) may apply.
  - **Double build:** the `REAL=double` gradcheck build runs on the GPU at
    the 1/32 FP64 rate. That is acceptable for the tiny gradcheck model.
- **D-B2, cuBLAS for the matrix products:** approved, with citation (added to
  `THIRD_PARTY.md`).
  - Used for `matmul_forward`/`matmul_backward` (SGEMM, or DGEMM in the
    double build) and the batched products inside the attention ops
    (strided-batched GEMM). Every other kernel is written for this project.
  - `docs/HANDOFF.md`'s matmul note ("cuBLAS SGEMM ... is the expected
    implementation") stands.
  - **Determinism:** NVIDIA documents cuBLAS results as bit-wise
    reproducible run to run for the same toolkit version, the same GPU
    architecture and SM count, and a single stream, except for routines that
    use atomics (not used here). D-B3 (no float atomics in our own kernels)
    still applies.
  - **The cuBLAS handle:** owned by `backend_cuda`, created at `dev_init`,
    reached by ops through an internal header. Ops create no handles.
- **D-B8, `backend.h` additions:** approved and implemented in this change,
  under the contract-change process.
  - `void dev_init(int local_rank)`: selects and initialises the device.
    Optional with one device; if called, it must come before any other
    `dev_*` call, once, with rank ≥ 0. CPU: checks only.
  - `size_t dev_peak_bytes()`: the high-water mark of bytes requested
    through `dev_malloc` and not yet freed. The CPU build keeps the size in a
    64-byte block header, so returned pointers stay 64-byte aligned.
  - Every app calls `dev_init(0)`: train, bench, eval_loss, generate, eval,
    gradcheck, dump_init.
  - Tests: `test_runtime` `dev_init_and_peak_bytes` (first in the file),
    covering the counter arithmetic, the peak, and the three misuse cases.
  - **Impact:** Phase B implements both in `backend_cuda.cu` (`cudaSetDevice`
    and the byte counter), and `bench` reports `dev_peak_bytes()` as
    `peak_mem_MB` in CUDA builds. Phase D passes the node-local rank. Serial
    results are unchanged: `make test` values are identical.
- **D-B9, gate waiver:** Phase B development may begin now.
  - Phase A's remaining items are the manual story evaluations of the P5.2
    samples (the P6.3 two-rater pilot), then the P5.3 Serial Complete
    review. P5.2 and P6.1 are done.
  - The Serial Complete sign-off is still required before B5.4 (the CUDA
    equivalence sign-off).
- **D-B11, kernel files:** one `.cu` file per op family, mirroring the serial
  `src/ops/*_cpu.cpp`: `embedding_cuda.cu`, `layernorm_cuda.cu`,
  `elementwise_cuda.cu`, `matmul_cuda.cu`, `attention_cuda.cu`,
  `softmax_xent_cuda.cu`, `optim_cuda.cu`, plus `src/ops/cuda_common.cuh`
  for shared device helpers. The P7.5 stub `src/ops/ops_cuda.cu` is removed
  in B0.2.
- `ROADMAP_CUDA.md` was updated to match. Its §3 now lists these as
  decided.

## 2026-11-18: CLAUDE.md updated for Phase B

- **Change:** the Phase B proposals (formerly
  `docs/proposals/CLAUDE_md_phase_B.md`, now removed) were applied to
  CLAUDE.md, adjusted to the team decisions above:
  - **Header:** current phase is Phase B (`ROADMAP_CUDA.md`); Phase A waits
    only on the P6.3 evaluations and P5.3 (D-B9).
  - **§1.4 and new §1.6 (CUDA rules):** cuBLAS approved for the matrix
    products only (D-B2); no other GPU libraries; FP32, no fast math or
    TF32 (D-B4); no float atomics (D-B3); the target M2000M with nvcc 12.9,
    never CUDA 13.x (D-B1). The former §1.6–1.7 are now §1.7–1.8, and the
    one reference to the old number (`.gitignore`) was updated.
  - **§2 workflow:** GPU verification ("NOT RUN ON A GPU" when no GPU is
    available); the measurement procedure from the stale-build correction;
    extra report items for CUDA tasks.
  - **§3 commands:** the planned CUDA targets (from B0.2), `make equiv`,
    `make MODE=profile`, the `CUDA_ARCH`/`NVCC`/`MPICXX` variables, and the
    nvcc flags and link libraries.
  - **§4 invariants 12–15:**
    - no allocation or host sync inside ops; the cuBLAS handle and scratch
      live only in `backend_cuda`;
    - `dev_init`/`dev_peak_bytes` (D-B8);
    - per-family `.cu` files (D-B11);
    - one test suite for every build (D-B7).
  - **§5 CUDA code style.**
  - **§6 equivalence testing.**
  - **§7 CUDA benchmark and profiling rules** (same-machine speedups,
    attention mode stated).
  - **§10 must-nots** (no GPU claims without output; no float atomics or
    other GPU libraries).
  - **§11 DoD item** for GPU verification.
  - **§13** now describes all phases, with Phase B current.
- **Reason:** the team decided ROADMAP_CUDA.md §3 (previous entry) and
  asked for the proposals to be applied.
- **Impact:** working rules only; no code or contract change.
  `ROADMAP_CUDA.md` §11 now points to CLAUDE.md, which wins if the two ever
  disagree.

## 2026-11-18: Pre-Phase-B cleanup

- **Docs aligned with the team decisions** (wording only; no contract
  change):
  - `ROADMAP.md` §4.2 now says the CUDA build implements `ops.h` in one `.cu`
    per op family (D-B11), not a single `ops_cuda.cu`.
  - `docs/HANDOFF.md` is addressed to the per-family files; its matmul and
    attention notes reference D-B2 (cuBLAS SGEMM and strided-batched GEMMs,
    full-tile attention).
  - `ROADMAP_CUDA.md` §1 test count: 155 cases (the D-B8 `dev_init` test
    added one).
- **Repo hygiene:** removed the placeholder `.gitkeep` files from
  `src/backend/`, `src/comm/` and `src/train/`, which now hold real files.
  `scripts/slurm/.gitkeep` stays until Phase C.
- **Deferred to B0.3:** the test helpers duplicated across 4–6 test files
  (`tmp_dir`, `ensure_comm`, `read_file`, `write_tokens`) move into a shared
  test header when B0.3 touches those files for `devbuf.h`.

## 2026-11-23: B0.2 CUDA build plumbing

- **Change** (ROADMAP_CUDA.md §4.1–§4.4, B0.2):
  - **Build guard:** `build_config.h` no longer rejects `BACKEND=cuda`.
    `BACKEND=cuda COMM=mpi` (Phase D) and `COMM=mpi` (Phase C) still
    `#error`.
  - **Error macros:** `check.h` implements `CUDA_CHECK` and `CUBLAS_CHECK`
    for CUDA builds. They report through `check_fail`, in the same format as
    `CHECK`. They expand to `cudaGetErrorString`/`cublasGetStatusString`, so
    `check.h` itself includes no CUDA header. Non-CUDA builds keep the
    `static_assert` stubs, and `CUBLAS_CHECK` gains one too.
  - **`src/backend/backend_cuda.cu`:** `cudaMalloc`, `cudaMemset` and
    `cudaMemcpy`, all on the default stream.
    - `dev_init` selects device `local_rank % count`, creates the context,
      the cuBLAS handle (default stream, `CUBLAS_DEFAULT_MATH`, host pointer
      mode) and an 8 KiB reduction scratch.
    - If `dev_init` was not called, the first `dev_*` call initialises
      device 0 the same way. The `dev_init` checks are the CPU backend's.
    - `dev_peak_bytes` counts `dev_malloc` requests through a host-side
      pointer-to-size table. The internal scratch is not counted.
  - **`src/backend/cuda_internal.h`:** the only way ops reach the cuBLAS
    handle and the scratch.
  - **Per-family stubs:** `src/ops/ops_cuda.cu` is replaced by the seven
    per-family files (D-B11). Each has the exact `ops.h` signatures and aborts
    with `not implemented: <op> (CUDA build; ROADMAP_CUDA.md task Bx.y)`.
  - **`src/ops/cuda_common.cuh`:** `CUDA_LAUNCH_CHECK()` (it also
    synchronises in `MODE=debug`), `ceil_div`, and the not-implemented abort.
    The reductions arrive with B1.2.
  - **Makefile:**
    - nvcc flags `-std=c++17 -arch=$(CUDA_ARCH) -Wno-deprecated-gpu-targets
      -Xcompiler -Wall,-Wextra`, plus `-O3 -lineinfo` in release.
    - Dependency files from nvcc (`-MMD -MP -MT`).
    - The link is done by `$(CXX)` with `-lcublas -lcudart` and an rpath to
      the toolkit's `lib64`.
    - The target stamp also hashes `nvcc --version`, `CUDA_ARCH` and the
      nvcc flags.
    - CUDA apps go to `bin/cuda-<real>/` in release and
      `bin/cuda-<mode>-<real>/` otherwise; serial stays in `bin/`.
    - New `make BACKEND=cuda sanitize` target: memcheck over every test
      binary.
    - CUDA manifests record `# nvcc:` and `# nvccflags:`.
  - **`bench`:** `peak_mem_MB` is `dev_peak_bytes()/2^20` in CUDA builds.
    CPU builds are unchanged (RSS).
  - **`dev_name()` in CUDA builds:** for example `Quadro M2000M (sm_50),
    driver 580.178.04 (CUDA 13.0), CUDA runtime 12.9`. The driver string is
    read from `/proc/driver/nvidia/version`, because NVML is not an approved
    dependency. It reads `driver unknown` if that file is missing.
  - **Tests:**
    - `test_build` `phase_a_is_cpu_serial` becomes
      `phase_b_backends_serial_comm`: the backend matches the build, and
      comm is serial.
    - `test_runtime` expects `dev_name()` to contain `(sm_` in CUDA builds
      and to equal `cpu` otherwise.
- **Choices within the roadmap:**
  - **`MODE=debug` (CUDA) uses `-G` without `-lineinfo`.** With both flags,
    nvcc warns that `-G` overrides `-lineinfo`, and the build must be
    warning-free. ROADMAP_CUDA §4.2 says `-G -lineinfo`.
  - **No ASan in CUDA builds:** host code in CUDA debug builds is `-O0 -g`
    without ASan/UBSan, as §4.2 says.
  - **`MODE=profile` with `BACKEND=cuda` stops with a message:** gprof is
    serial-only, and CUDA profiling uses nsys/ncu.
- **Verification so far:** compile-only.
  - Built in the GPU-less development container (Intel Xeon @ 2.30GHz) with
    Ubuntu's `nvidia-cuda-toolkit` package, nvcc 12.0.140, not the pinned
    12.9.
  - `make BACKEND=cuda`, `REAL=double` and `MODE=debug` all build every app
    with no warnings. The 30 test programs also compile.
  - A binary there stops at `dev_init` with "CUDA error 100: no
    CUDA-capable device is detected".
  - A scratch program linked against the CUDA library aborts with
    `not implemented: gelu_forward (CUDA build; ROADMAP_CUDA.md task B1.1)`.
  - **NOT RUN ON A GPU:** B0.2 stays open until it is built and run on the
    D-B1 machine with nvcc 12.9.
- **Impact:**
  - CPU builds: flags, stamp and objects are unchanged. Only `test_build`
    and `test_runtime` changed, and they are backend-aware.
  - Phase D: `dev_init(local_rank)` already maps ranks to devices.
  - **The CUDA tests fail until B0.3:** most tests still pass host memory
    to ops (B0.3 migrates them), and every op aborts until its B1–B4 task.
- **CLAUDE.md §3 updated** (on request, same day): the Phase B command
  block now describes the B0.2 build as it exists, including the debug flags
  (`-G` without `-lineinfo`), the `bin/cuda-*` directories, the profile
  refusal, the stamp and `COMPUTE_SANITIZER`. It marks `make equiv` as not
  implemented yet (B0.5).

## 2026-11-23: B0.1 GPU machine verification (D-B1)

- **Command** (fresh `build/gpu_check`, commit 1e591df plus the
  `NVCC_CCBIN` change below):
  `NVCC_CCBIN=/opt/gcc-14/bin/g++-14 scripts/gpu_check.sh`, exit 0,
  `RESULT: PASS`. The build line, with no compiler output:
  `nvcc -ccbin /opt/gcc-14/bin/g++-14 -std=c++17 -O3 -arch=sm_50 -lineinfo -Wno-deprecated-gpu-targets -Xcompiler -Wall,-Wextra scripts/gpu_check.cu -o build/gpu_check/gpu_check -lcublas`.
- **Machine:** Intel Core i7-6820HQ @ 2.70GHz (4C/8T, the P5.2 machine),
  16 GB RAM, Fedora Linux 44 (kernel 7.2.7, glibc 2.43), system g++ 16.2.1.
- **D-B1 rows, as measured:**

  | Item | D-B1 | Measured | |
  |---|---|---|---|
  | GPU | Quadro M2000M, cc 5.0 | Quadro M2000M, `compute_capability: 5.0` | ✓ |
  | Driver | 580.178.04 (CUDA 13.0) | 580.178.04; `nvidia-smi` CUDA 13.0; `cuda_driver_max_runtime: 13.0` | ✓ |
  | Toolkit | nvcc 12.9 | `release 12.9, V12.9.86` (12.9 Update 1); `cuda_runtime_version: 12.9` | ✓ |
  | SMs | 5 | `multiprocessors: 5` | ✓ |
  | Memory | 4 GB | `global_memory_MiB: 4035`, `free_memory_MiB: 3989`; `nvidia-smi` 4096 MiB total, 5 MiB used | ✓ |
  | Shared memory | 48 KB per block | `shared_memory_per_block_KiB: 48` | ✓ |
  | Bandwidth | ≈ 80 GB/s | `derived_peak_bandwidth_GBps: 80.2` (2,505 MHz × 128 bit, derived) | ✓ |
  | FP32 peak | ≈ 1.4 TFLOP/s | `derived_fp32_peak_GFLOPs: 1455` (1,137 MHz, derived) | ✓ |
  | cuBLAS | (to record) | `cublas_version: 120902`; `libcublas.so.12.9.2.10` | recorded in THIRD_PARTY |

- **Display and watchdog:** the GPU drives the desktop (`nvidia-smi` lists
  `/usr/bin/gnome-shell`, 1 MiB), but `kernel_exec_timeout: no`. Only
  5 MiB were in use, so the D-B1 memory budget (`base` B=32 ≈ 2,050 MB) has
  room.
- **Functional checks:** the 1M-element grid-stride kernel matches the host
  exactly (0 mismatches). `cublasSgemm` with the ROADMAP_CUDA §5.4
  forward mapping matches exactly on 37×19×23 (0 mismatches). The
  8192×128×10000 head GEMM is bit-wise identical across repeated runs
  (D-B3). Its time, 19.3–19.5 ms (≈ 1,080 GFLOP/s), is informational and
  not a benchmark.
- **CPU suite on this machine** (`make clean && make test`, system g++
  16.2.1): 0 compiler warnings, `30 passed, 0 failed` (155 cases).
- **Toolchain workarounds needed on this machine** (system setup, not
  repo code):
  1. **Host compiler.** nvcc 12.9 rejects gcc > 14 (`host_config.h`:
     "gcc versions later than 14 are not supported"). With
     `-allow-unsupported-compiler`, nvcc cannot parse gcc 16's
     `<type_traits>` either (`identifier "__is_pointer" is undefined`).
     Fedora 44 has no gcc 14 package, so GCC 14.3.0 was built from the GNU
     release tarball (signature checked against `gnu-keyring.gpg`) into
     `/opt/gcc-14`. Configure options: `--prefix=/opt/gcc-14
     --program-suffix=-14 --enable-languages=c,c++ --disable-multilib
     --disable-bootstrap --disable-libsanitizer CXXFLAGS="-O2 -std=gnu++11"
     CXXFLAGS_FOR_TARGET="-g -O2"`.
     - `-std=gnu++11` for the host tools: gcc 16 defaults to C++20, where
       `u8""` literals break `libcody`, and `libcody`'s configure accepts
       only C++11.
     - The target libraries keep their default flags.
     - `--disable-libsanitizer`: kernel 7.x headers no longer have
       `linux/scc.h`. The sanitizers stay available through the system
       gcc 16 for `make debug`.
  2. **glibc 2.43 vs CUDA 12.9 headers.** glibc ≥ 2.41 declares the C23
     functions `rsqrt`, `sinpi` and `cospi` (and their `f` variants)
     `noexcept(true)`. CUDA 12.9's `crt/math_functions.h` declares them
     without it, and nvcc fails with "exception specification is
     incompatible". The teammate patched the toolkit header, keeping
     `math_functions.h.orig`:

     ```
     F=/usr/local/cuda-12.9/targets/x86_64-linux/include/crt/math_functions.h
     sudo cp -p $F $F.orig && sudo sed -i -E 's/^(extern __DEVICE_FUNCTIONS_DECL__ __device_builtin__ (double|float) +(rsqrt|rsqrtf|sinpi|sinpif|cospi|cospif)\((double|float) x\));/\1 noexcept (true);/' $F
     ```

     This changes only host-side declarations, not device code.
- **Change:** `scripts/gpu_check.sh` takes `NVCC_CCBIN`, passed to nvcc as
  `-ccbin` and recorded in the report.
- **Impact:**
  - B0.2's Makefile needs the same host-compiler variable (proposed name
    `NVCC_CCBIN`, default empty). It is not added here.
  - Every teammate building CUDA on a distribution with gcc > 14 or
    glibc ≥ 2.41 needs both workarounds.
  - The serial build is unaffected.

## 2026-12-02: B0.2 verified on the M2000M machine

- **Machine:** Intel Core i7-6820HQ @ 2.70GHz, Quadro M2000M (sm_50), driver
  580.178.04 (`nvidia-smi` CUDA 13.0), nvcc `release 12.9, V12.9.86`,
  compute-sanitizer 2025.2.1.0. Host compilers: system g++ 16.2.1 for the
  `.cpp` files and the link, GCC 14.3.0 (`/opt/gcc-14`) for nvcc (B0.1).
- **Change 1: `NVCC_CCBIN`** (proposed in the B0.1 entry). Without it,
  `make BACKEND=cuda` stops on this machine with nvcc's "gcc versions later
  than 14 are not supported". The new Makefile variable (default empty)
  becomes `-ccbin <path>` at the front of `NVCCFLAGS`, so it also reaches
  the target stamp, `build_info.txt` and the manifest's `# nvccflags:` line.
  Host `.cpp` objects and the link keep `$(CXX)`.
- **Change 2: `make sanitize` fixes.** Both bugs made the target unusable:
  - compute-sanitizer exits 255 for any program that makes no CUDA call
    ("Target application terminated before first instrumented API call").
    The first run failed all 30 tests, including the host-only ones that
    pass (`test_rng`: `9 tests, 0 failed`). The target now passes
    `--require-cuda-init no`.
  - With that flag, a test that aborts *before* its first CUDA call (for
    example `test_matmul` at `not implemented: matmul_forward`) makes
    compute-sanitizer exit **0**: it only prints `========= Error: process
    didn't terminate successfully`. That run reported 18 passed, 9 of them
    falsely. The target now writes each test's output to
    `build/<tag>/tests/memcheck.log`, prints it, and fails the test on a
    non-zero exit or any `========= Error` line.
- **Commands and results** (`NVCC_CCBIN=/opt/gcc-14/bin/g++-14` on every
  CUDA command):
  - `make BACKEND=cuda`, `make BACKEND=cuda REAL=double` and
    `make BACKEND=cuda MODE=debug`, each from an empty `build/*-cuda-*`:
    exit 0, 0 compiler warnings, all 9 apps in `bin/cuda-float/`,
    `bin/cuda-double/` and `bin/cuda-debug-float/`.
  - `bin/cuda-float/train_cuda --config configs/smoke.cfg --train_data
    tests/fixtures/smoke_train.bin --val_data tests/fixtures/smoke_val.bin`
    (same for the double and debug builds): the device initialises and the
    manifest records `device: Quadro M2000M (sm_50), driver 580.178.04
    (CUDA 13.0), CUDA runtime 12.9`. Then it aborts (exit 134) at the
    first op with `not implemented: embedding_forward (CUDA build;
    ROADMAP_CUDA.md task B1.3)`. This is the B0.2 DoD.
  - `make BACKEND=cuda test`: `9 passed, 21 failed`. The failures are
    expected until B0.3 and B1–B4:
    - 16 abort at `not implemented: <op>`;
    - `test_eval`, `test_generate`, `test_model` and `test_model_backward`
      segfault (exit 139), reading device buffers from the host (B0.3);
    - `test_runtime` (2 of 8 cases), see the open issue below.
  - `make BACKEND=cuda sanitize` (fixed target): `9 passed, 21 failed`, the
    same tests as `make test`. Every one of the 12 tests that reached CUDA
    reports `ERROR SUMMARY: 0 errors`.
  - `make clean && make test` (CPU): 0 warnings, `30 passed, 0 failed`.
    Smoke val at steps 50/100/150/200 is 6.2771 / 6.0214 / 5.7996 /
    5.7445 and the tiny golden loss rel err is 8.43e-09, as recorded
    before. The CPU build is unchanged.
  - Not exercised: `bench` printing `dev_peak_bytes()`. `bench` stops at the
    first op until the kernels exist.
- **Open issue for B0.3: fork-based death tests after CUDA init.** A child
  forked from a process that has initialised CUDA cannot use CUDA.
  - Plain run: the child's first valid CUDA call fails with
    `initialization error` before the check under test fires.
  - Under compute-sanitizer: the child hangs in a futex. `make sanitize`
    then never finishes. The runs above killed those children after 90 s
    with a watchdog outside the repo.
  - **Affected now:** `test_runtime` `backend_misuse_aborts`
    (`dev_malloc` in the child) and `phase_timer_misuse_aborts` (the first
    `begin()` calls `dev_sync`).
  - **Later:** `dies_with_abort` is used in 17 test files, and the
    determinism test's second run is a forked child (ROADMAP_CUDA §10.3).
    Any of them that touches the device after the parent's `dev_init` will
    hit the same problem.
  - The code under test already checks before its CUDA call. The fix
    belongs to the harness (`tests/test.h`), for example fork+exec of the
    test binary into a single named case. It is a B0.3 design decision and
    is not made here.
- **Impact:** CPU builds unchanged. Teammates on gcc > 14 build CUDA with
  `NVCC_CCBIN=`. The B0.2 code itself (backend, stubs, flags) needed no
  change on the GPU.
- **CLAUDE.md §3 updated** (on request, same day): the variables line
  lists `NVCC_CCBIN` and the value the M2000M machine needs.

## 2026-12-03: B0.3 backend-agnostic tests

- **Change** (ROADMAP_CUDA.md §6.1, B0.3): tests no longer pass host memory
  to `ops::` and no longer read or write model buffers on the host.
  - **`tests/devbuf.h`:**
    - `DevBuf<T>`: `dev_malloc` plus `copy_h2d`, with `ptr()`, `size()`,
      `to_host()` and `upload()`; movable, freed in its destructor.
    - Free helpers for model buffers: `to_host(dev, n)`, `read_at`,
      `write_at`, `upload`.
  - **`tests/host_ops.h`:** host-array wrappers for `softmax_xent_*`,
    `sum_reduce`, `sumsq_reduce`, `scale_inplace` and `adamw_step`. Each
    copies every argument to device buffers, including the outputs' current
    contents, so NaN pre-fills and `+=` seeds reach the op. It then calls the
    op and copies the outputs back. They are used where the tests' hand
    cases and FD loops are written on host arrays.
  - **Migrated (17 files):**
    - op tests: `test_ops_forward`, `test_ops_backward`, `test_matmul`,
      `test_matmul_backward`, `test_attention`, `test_attention_backward`,
      `test_softmax_xent`, `test_softmax_xent_backward`, `test_optim`;
    - model and training tests: `test_model`, `test_model_backward`,
      `test_golden`, `test_checkpoint`, `test_eval`, `test_generate`,
      `test_signoff`, `test_train`.
  - **How the migrated tests use device memory:**
    - Token batches passed to `model_forward` are device buffers.
    - In `test_model_backward`, the batch outlives every `model_backward`
      call that reads it (`DevBatch`).
    - FD loops keep the perturbed values on the host and upload them for
      each forward. Single-parameter perturbations use `read_at`/`write_at`.
  - **Not migrated:** `test_tokenizer`, listed in ROADMAP_CUDA §2, touches
    no tensor memory, so it needed no change.
  - **Shared helpers:** `tests/test_util.h` holds the identical `tmp_dir`,
    `ensure_comm` and `read_file` that were copied in 4–6 test files (the
    2026-11-18 cleanup deferred this to B0.3). The `write_tokens` variants
    differ between files and stay local.
- **Verification** (Intel Xeon @ 2.30GHz, CPU builds rebuilt from scratch):
  - `make test`, `make test REAL=double` and `make debug`: 30 passed,
    0 failed each.
  - **Printed values match the previous commit:** every line of test
    output, apart from timings, matches the output of the previous commit
    (`71d8334`), built in a separate worktree. The only differences are the
    real-data checks, which that worktree skipped because it has no
    `data/`.
  - **Recorded values unchanged:**
    - smoke val 5.7445 (double 5.7434);
    - params FNV `0d80323551e3bb51` (double `a212a0f0162c37b2`, debug
      `3f1add97f2972ba6`).
  - **Audit grep:** `tests/` passes no host array to `ops::` and does not
    dereference, `memcmp` or `memcpy` `params`, `grads`, `m`, `v`, `acts`
    or `model_logits`. The one remaining direct op call,
    `ops::sumsq_reduce(m->grads, …)` in `test_optim`, already gets a device
    pointer.
  - **Mutation check:** making `DevBuf::to_host` skip its copy fails 5/5
    tests in both `test_ops_forward` and `test_attention`. The file was
    then restored and touched.
  - **CUDA build:** all 30 test programs compile warning-free with nvcc
    12.0 (compile-only). **NOT RUN ON A GPU.**
- **Child processes: fork + exec** (the open issue the 2026-12-02 B0.2 GPU
  entry assigned to B0.3):
  - **Problem:** `test::dies_with_abort` and `test_signoff`'s
    `train_in_child` ran code in a plain `fork()`ed child. A CUDA context
    created in the parent cannot be used in a forked child: plain runs
    fail with `initialization error`, and under compute-sanitizer the
    child hangs.
  - **Change (`tests/test.h`):** a new `test::run_in_child(fn, &stderr)`
    forks and then execs the same test binary (`/proc/self/exe`) with
    `TSLM_TEST_CHILD_CASE=<test name>` and `TSLM_TEST_CHILD_INDEX=<k>`, where
    k counts the child calls in that test case.
    - The exec'd binary runs only that test case, from the start. It skips
      child calls 0..k-1 (the parent already ran them), runs `fn` at call k,
      then `_exit(0)`. It is a fresh process with a fresh CUDA context;
      re-running the body up to call k rebuilds the state `fn` needs.
    - Until call k the child's stdout and stderr go to `/dev/null`, so the
      parent captures only `fn`'s output, as with the plain fork.
    - The environment is built before `fork`; the child calls only `dup2`,
      `close`, `execve` and `_exit` (the CUDA runtime starts threads).
    - A child that finishes the body without reaching call k exits 97, an
      unknown case name 98, a failed exec 127; the parent reports each as a
      test failure. So test bodies must be deterministic up to each child
      call. All current ones are.
    - `dies_with_abort` is `run_in_child` plus the SIGABRT check;
      `train_in_child` is `run_in_child` plus a clean-exit check.
  - **`test_signoff` `determinism_two_runs`:** the child run now comes
    first (`train_in_child(b)`, then `train_run(a)`), so the exec'd child
    does not repeat the parent's run before reaching its call. Both runs
    still have to match bit for bit, and the child still starts from a
    dirtied heap. `resume_matches_uninterrupted`'s child re-runs the
    uninterrupted run (it needs that run's checkpoint): identical output,
    one extra 20-step smoke run.
  - **Harness self-check** (scratch file, not committed): abort captured
    with the right stderr; state rebuilt across two calls in one test; a
    child that returns normally fails `dies_with_abort`; a body that skips
    the call in the child fails with "did not reach the call".
  - **Verified** on the same machine and builds as above, rebuilt from
    scratch after the change: 30/30 and 155 cases in release, double and
    debug, with the values listed above. CUDA build compile-only, nvcc
    12.0. **NOT RUN ON A GPU.**
- **Impact:** tests only; no library, contract or golden change. README:
  no user-facing change. Expected on the GPU until B1–B4: tests that reach
  an op abort with `not implemented: <op>`, but no more host reads of
  device memory and no fork failures.

## 2026-12-03: B0.4 reference kernels and op equivalence test

- **Change** (ROADMAP_CUDA.md §6.2 item 2, §8 B0.4):
  - **Reference kernels (Makefile, build rule only):**
    - `src/ops/*_cpu.cpp` are compiled a second time with `-Dops=ops_ref`
      into `build/<tag>/ref/libtslm_ref.a`. They use the same `$(CXX)` and
      flags as the CPU build, so `tslm::ops_ref::*` are the serial kernels.
    - Their declarations, `build/<tag>/ref/tslm_ref/ops_ref.h`, are
      generated from `include/tslm/ops.h` by sed renaming its namespace.
      `ops.h` is `#pragma once`, so it cannot be included a second time
      under the macro. The rule fails unless exactly one `namespace ops {`
      line was renamed.
    - No source or contract file changed.
  - **Where the reference is built:** §6.2 says "linked only into CUDA test
    binaries", but also that the test "passes trivially in the CPU build".
    To satisfy both, the reference is built in every configuration and
    linked only into `test_equiv_ops`.
  - **`tests/test_equiv_ops.cpp`:** one test per op family (10 tests,
    all 18 ops of `ops.h`, 30 compared outputs).
    - Inputs come from `Rng` with fixed seeds. Every `+=` output is seeded
      with non-zero values of about the size of its increment.
    - The reference runs on host arrays; the op under test runs on
      `DevBuf`s.
    - The op under test runs twice from identical inputs, and the two
      results must be bit-identical (D-B3).
    - Each output prints one row: its worst error, the shape where it
      occurred, and the tolerance.
    - Each family runs in a child process (`test::run_in_child`), so an op
      that aborts (a CUDA stub before its B1–B4 task) fails only its own
      test.
  - **Shape sweep:** the §6.2 values.
    - Element-wise ops, reductions and AdamW: n ∈ {1, 7, 64, 1000, 65537,
      8192·256, 8,345,088 (the untied base parameter count)}.
    - Embedding: V = 32 (forced repeats) and V = 10,000, up to the
      small/base batches (N = 8192, C = 128/256).
    - LayerNorm: N ∈ {1, 7, 64, 8192} × C ∈ {16, 32, 128, 256}.
    - Matmul: the qkv, projection and MLP shapes of smoke, small and base,
      plus the OC = 10,000 heads, × N ∈ {1, 7, 64, 8192}.
    - Attention: (C, NH) of the three presets × T ∈ {1, 7, 8, 32, 256}, and
      the full base batch (B = 32, T = 256, C = 256, NH = 8).
    - Softmax-xent: N ∈ {1, 7, 64, 1024, 8192} × V ∈ {32, 10000}.
  - **Caps on the sweep:**
    - Memory and time: the OC = 10,000 heads at N = 8192 run only for
      C = 256, the base head. Softmax-xent at N = 8192 runs only for V = 32;
      one [8192, 10000] tensor is 328 MB and that sweep holds about a dozen.
    - **Debug builds** (CPU `-O0` with ASan, CUDA `-G`) also skip cases
      whose work exceeds 2²⁵ elements or multiply-adds. This leaves out the
      large matmul and attention shapes, the same way `test_smoke` and
      `test_signoff` shorten their runs in debug builds. Without the cap
      the ASan run had not finished after 10 minutes; with it, it takes
      37.5 s.
    - Release builds, both CPU and CUDA, run the whole sweep.
- **Tolerances:** HANDOFF's proposed per-op values, adopted unchanged.
  - **Not yet confirmed:** confirming or revising them needs CUDA kernels,
    and this container has no GPU. The worst rel-L2 per op is measured as
    each B1–B4 kernel lands. Any revision is a DECISIONS entry with the
    measured value and the reason; none may be loosened to make a test pass
    (CLAUDE.md §6).
  - "rel-L2" = ‖got − ref‖₂ / ‖ref‖₂ in double (the absolute norm if
    ‖ref‖ = 0). "rel" = |got − ref| / |ref|.

  | op | outputs | tolerance |
  |---|---|---|
  | `embedding_forward` | out | bit-exact |
  | `embedding_backward` | dwte, dwpe | rel-L2 ≤ 1e-6 |
  | `layernorm_forward` | out, mean, rstd | rel-L2 ≤ 1e-6 each |
  | `layernorm_backward` | dinp, dgamma, dbeta | rel-L2 ≤ 1e-5 each |
  | `gelu_forward`, `gelu_backward` | out, dinp | rel-L2 ≤ 1e-6 |
  | `residual_forward`, `residual_backward` | out, da, db | bit-exact |
  | `matmul_forward`, `matmul_backward` | out, dinp, dW, dbias | rel-L2 ≤ 1e-5 each |
  | `attention_forward` | out, att | rel-L2 ≤ 1e-5; upper triangle of att exactly 0 |
  | `attention_backward` | dqkv: Q, K, V slices | rel-L2 ≤ 1e-5 each slice |
  | `softmax_xent_forward` | probs; losses | rel-L2 ≤ 1e-6; max per-element rel ≤ 1e-6 |
  | `softmax_xent_backward` | dlogits | rel-L2 ≤ 1e-6 |
  | `sum_reduce`, `sumsq_reduce` | value | rel ≤ 1e-12 |
  | `scale_inplace` | x | bit-exact |
  | `adamw_step` | p, m, v | rel-L2 ≤ 1e-6 each |

  - **Attention key slice:** at op level the K slice of `dqkv` is compared
    by rel-L2 like Q and V. HANDOFF's special bound for the "key slice" is
    about the key-*bias* gradient, the column sum of dK, which is
    structurally zero only at model level. The golden and gradcheck tests
    already handle it, and with random `dout` it is not zero here.
  - **Backward inputs:** each backward op reads the *reference* forward's
    saved values (`mean`/`rstd`, `att`, `probs`), so a backward row
    measures the backward kernel alone.
  - **Double builds** (`REAL=double`) use the same thresholds.
- **Verification** (Intel Xeon @ 2.30GHz; CPU builds from scratch):
  - `make test`, `make test REAL=double` and `make debug`: 31 passed,
    0 failed each, with no compiler warnings.
  - Every `test_equiv_ops` row is exactly 0 in the CPU builds.
  - Recorded values unchanged: smoke val 5.7445 (double 5.7434); params
    FNV `0d80323551e3bb51` (double `a212a0f0162c37b2`, debug
    `3f1add97f2972ba6`).
  - `make test` takes 50 s on an already-built tree; `test_equiv_ops`
    alone takes 34 s.
  - **Mutation checks:** each bug was planted in `tslm::ops` only, under
    `#ifndef ops`, so `ops_ref` kept the correct code. Each was caught:
    - GELU output × (1 + 2e-6): rel-L2 2.03e-6 > 1e-6 in all 7 cases;
    - `residual_backward` `da` overwritten instead of accumulated: error
      0.45–0.76;
    - `matmul_backward` dropping the last `dbias` column: error 3.7e-2;
    - `residual_forward` differing on every second call: "two runs
      differ";
    - `gelu_backward` calling `abort()` (like a CUDA stub): only
      `gelu_forward_backward` failed, and the other 9 tests ran and
      passed.

    The files were restored from copies and touched afterwards, and the
    suites above were run after the restore.
  - **CUDA build:** all 31 test programs compile warning-free with nvcc
    12.0 here; the reference objects are compiled by g++ with the CUDA
    build's flags.
    - Run here without a GPU, every sweep stops at `cudaGetDeviceCount`
      ("no CUDA-capable device is detected"). That is an environment
      failure, not a result.
    - **NOT RUN ON A GPU.** Expected on the M2000M until B1–B4: each family
      fails with `not implemented: <op>`.
- **Impact:** a new test and build rule; no library, contract or golden
  change. README: test count (31) and the `test_equiv_ops` note. The
  `make sanitize` racecheck/synccheck runs on `test_equiv_ops` remain B5.3.

## 2026-12-03: B0.3 verified on the M2000M machine

- **Machine:** Intel Core i7-6820HQ @ 2.70GHz, Quadro M2000M (sm_50), driver
  580.178.04 (CUDA 13.0), nvcc `release 12.9, V12.9.86`, compute-sanitizer
  2025.2.1.0. CUDA commands use `NVCC_CCBIN=/opt/gcc-14/bin/g++-14`.
- **Commit measured:** `9b04176` (B0.3) plus the `test_bench` change below,
  i.e. before B0.4 added `test_equiv_ops`. The counts below are for that
  30-program suite; B0.4's GPU run is recorded separately.
- **Change: `test_bench` `row_format_and_header` is backend-aware.** It
  expected `build_version() == "serial"` in every build. In the CUDA build
  `build_version()` correctly returns `cuda` (CLAUDE.md §7: CUDA bench rows
  record `version=cuda`), so the test failed on the GPU for a reason other
  than a missing kernel. It now expects `cuda` in CUDA builds and `serial`
  otherwise, in the style of `test_build`. It still checks one exact value.
- **CPU builds** (`make clean`, then `make test`, `make test REAL=double`,
  `make debug`): 0 warnings and `30 passed, 0 failed` each.
  - **Same output as before B0.3 on this machine:** the pre-B0.3 commit
    `36bddd4` was built in a separate worktree (with `data/` linked, so the
    real-data checks ran in both). Its test output was compared line by line
    with B0.3's, after removing compiler lines and timings. In all three
    builds, the only differences are the intended `det_a`/`det_b` order
    swap in `test_signoff` `determinism_two_runs`.
  - **Recorded values unchanged, and equal to the Xeon's:** smoke val
    6.2771 / 6.0214 / 5.7996 / 5.7445 (double 5.7999 / 5.7434 at steps 150
    and 200); params FNV `0d80323551e3bb51`, double `a212a0f0162c37b2`,
    debug `3f1add97f2972ba6`.
  - **Audit grep:** the hits for `params[`, `grads[` and `t.offset + k` in
    `test_model`, `test_model_backward` and `test_golden` index host
    vectors filled by `copy_d2h`. The only direct `ops::` call without
    `.ptr()` is `test_optim`'s `sumsq_reduce(m->grads, …)`, a device
    pointer.
- **CUDA builds on the GPU** (`make BACKEND=cuda test`, `REAL=double test`,
  `MODE=debug test`, each built from an empty `build/*-cuda-*`): 0 warnings,
  `10 passed, 20 failed` each.
  - The 20 failures are exactly 20 `not implemented: <op>` aborts
    (embedding B1.3, adamw B1.4, matmul B2.2, softmax_xent B3.2, attention
    B4.1). There are no other `FAIL` lines, no segfaults, no `initialization
    error`, and no child errors (exit 97/98/127).
  - Compared with B0.2 (`9 passed, 21 failed`): `test_runtime` passes
    (fork + exec), and `test_eval`, `test_generate`, `test_model` and
    `test_model_backward` reach their first op instead of segfaulting.
  - The passing tests: `test_build`, `test_config`, `test_dataset`,
    `test_layout`, `test_prepare`, `test_rng`, `test_runtime`,
    `test_samples`, `test_tokenizer`, `test_vocab_map`.
- **`make BACKEND=cuda sanitize`:** `10 passed, 20 failed`, the same set as
  `make test`. All 21 tests that reached CUDA report `ERROR SUMMARY:
  0 errors`. No child hung: the whole pass took about 2.6 minutes with no
  watchdog (B0.2's run needed one).
- **Impact:** tests only. The CUDA suite now fails only at unimplemented
  ops, so each B1–B4 kernel task can turn its tests green.

## 2026-12-03: B0.5 cross-version protocol tooling (`make equiv`)

- **Change** (ROADMAP_CUDA.md §6.2 item 4, §8 B0.5; ROADMAP §10):
  - **`dump_step`:** the app is `apps/dump_step.cpp`; the logic is in
    `src/train/dump_step.cpp`, declared in `include/tslm/dump_step.h`.
    - It runs exactly train_run's first step without the optimizer: host
      init, the loader's first batch (rank 0 of 1), zero grads, forward,
      backward.
    - It writes a TSGD file: `config`, `seed`, `tokens`, `targets`, `loss`
      (f64), and `grad.<name>` (f64) for every layout tensor.
    - Every build has its own copy (`bin/dump_step`,
      `bin/cuda-float/dump_step`, ...).
  - **`compare_tensors`:** the app is `apps/compare_tensors.cpp`; the logic
    is in `src/common/tensor_compare.cpp`, declared in
    `include/tslm/tensor_compare.h`. The first file is the reference
    (serial). The rules:
    - `loss`: rel < `--loss_rel` (default 1e-4);
    - `grad.*`: rel-L2 < `--grad_rel_l2` (default 1e-3);
    - every other tensor must be bit-identical, which proves that both runs
      had the same config, seed and batch;
    - a missing or extra name, a shape or dtype mismatch, or a NaN/inf
      fails.

    It prints a table and the worst gradient, and exits 0 only on PASS.
  - **`scripts/equiv.sh` and `make equiv`:** `EQUIV_B=cuda` (default) or
    `cpu`; `EQUIV_PRESETS` (default `smoke small`); `EQUIV_STEPS` (default
    100). For each preset:
    - the script builds what it needs;
    - it dumps and compares step 0;
    - it trains both builds for 100 steps (validation at the last step;
      run directories `runs/equiv/<preset>_{a,b}/`);
    - it checks that the final val losses agree within 1%.

    It writes `runs/equiv/report.txt` (date, commit, CPU, GPU and driver
    with `EQUIV_B=cuda`, every command) and exits non-zero if any row fails.
    `MAKEFLAGS` is cleared so an outer make's variables cannot change the
    two builds. `NVCC`, `NVCC_CCBIN` and `CUDA_ARCH` are passed to the CUDA
    build.
  - **`EQUIV_B=cpu` (serial vs serial):** the "CPU vs CPU" mode named in
    the B0.5 DoD. It runs the serial binaries twice, so every error must be
    exactly 0.
- **Decisions:**
  - **Gradients:** compared per layout tensor. The key-bias slice of
    `qkv_b`, structurally zero (HANDOFF), is part of the whole `qkv_b`
    tensor, whose norm is set by the Q and V slices, so its rounding noise
    cannot dominate. No special case is needed at this level.
  - **Batch:** the step-0 batch is the real loader's first batch, not
    random tokens. The protocol then runs on the preset's own data, and the
    dump's loss equals `log.csv` step 1's `train_loss`: smoke, 9.22524185
    in `log.csv` and 9.225242 in the dump (the same 128 tokens, both
    builds).
- **Tests:** `tests/test_equiv_tools.cpp` (7 tests).
  - The compare rules:
    - identical files give 0 everywhere;
    - loss at 0.9e-4 passes and at 1.1e-4 fails;
    - a gradient scaled by 1 + 0.9e-3 passes and by 1 + 1.1e-3 fails;
    - a flipped token bit fails;
    - missing, extra, a shape mismatch and NaN fail;
    - an empty comparison fails.
  - `dump_step` on the committed smoke fixture:
    - two dumps are byte-identical;
    - the loss is within 0.15 of ln V (9.225242);
    - the batch, loss and every gradient equal a hand-written
      forward/backward exactly;
    - a vocab mismatch aborts.
- **Verification** (Intel Xeon @ 2.30GHz):
  - CPU builds from scratch: `make test`, `make test REAL=double` and
    `make debug` each give 32 passed, 0 failed, with no compiler warnings.
    Smoke val 5.7445 (double 5.7434) and the params FNVs
    `0d80323551e3bb51` / `a212a0f0162c37b2` / `3f1add97f2972ba6` are
    unchanged. `make test` takes 51 s on a built tree.
  - **`make equiv EQUIV_B=cpu`:** PASS, every error exactly 0, 15 min 19 s
    wall (`small` runs at about 3.6 s/step here). The cold page cache of
    the 928 MB `data/train.bin` slowed the first run.

    | preset | check | a | b | error | bound |
    |---|---|---|---|---|---|
    | smoke | step-0 loss / worst grad rel-L2 (21 tensors) | | | 0 / 0 | 1e-4 / 1e-3 |
    | smoke | val after 100 steps | 6.02402437 | 6.02402437 | 0 | 1% |
    | small | step-0 loss / worst grad rel-L2 (33 tensors) | | | 0 / 0 | 1e-4 / 1e-3 |
    | small | val after 100 steps | 5.91067939 | 5.91067939 | 0 | 1% |

  - **Negative checks:**
    - `compare_tensors` on smoke vs small dumps: 32 of 33 rows fail
      ("missing"/"shape"), exit 1;
    - smoke seed 1337 vs seed 2: 19 of 21 rows fail (seed, batch, every
      gradient), exit 1.
  - **CUDA build:** `make BACKEND=cuda` builds `bin/cuda-float/dump_step`
    and `compare_tensors`, and all 32 test programs compile warning-free
    with nvcc 12.0 (compile-only).
  - **NOT RUN ON A GPU.** The B0.5 DoD asks for the CPU-vs-CPU run "on the
    GPU machine": that run is still to do there (`make equiv EQUIV_B=cpu`).
    Serial vs CUDA (`make equiv`) cannot pass before B1–B4; the CUDA
    `dump_step` stops at the first unimplemented op.
- **Impact:**
  - New apps, a script, a make target, two new non-contract headers and a
    test; no contract, format or golden change. TSGD is reused unchanged.
  - **README:** the cross-version section, test count 32, and the `make
    test` time.
  - **CLAUDE.md §3:** `make equiv` is no longer marked "not implemented
    yet".

## 2026-12-03: B0.4 verified on the M2000M machine

- **Machine:** Intel Core i7-6820HQ @ 2.70GHz, Quadro M2000M (sm_50), driver
  580.178.04 (CUDA 13.0), nvcc `release 12.9, V12.9.86`, compute-sanitizer
  2025.2.1.0. CUDA commands use `NVCC_CCBIN=/opt/gcc-14/bin/g++-14`.
  Commit measured: `99cb6a8` (B0.4 plus the B0.3 GPU verification).
- **CPU builds** (`make clean`, then `make test`, `make test REAL=double`,
  `make debug`): 0 warnings and `31 passed, 0 failed` each.
  - Every `test_equiv_ops` row is exactly 0 in all three builds (33 rows
    each, including `att_up`), and every repeat is bit-identical.
  - Recorded values unchanged: smoke val 5.7445 (double 5.7434); params
    FNV `0d80323551e3bb51`, double `a212a0f0162c37b2`, debug
    `3f1add97f2972ba6`.
  - **Timing on this machine:** `make test` on an already-built release
    tree takes 73 s, and `test_equiv_ops` alone 40.6 s (the Xeon: 50 s and
    34 s). The README said "under a minute"; it now gives the measured
    range.
  - **After rebasing onto B0.5** (`cb31367`, 32 test programs), the CPU
    release build was rebuilt from scratch: `32 passed, 0 failed`,
    0 warnings, every equivalence row 0, smoke val 5.7445, FNV
    `0d80323551e3bb51`. `make test` on the built tree took 73.3 s and
    `test_equiv_ops` 40.1 s (B0.5's Xeon figure: 51 s). The README range
    is 51–73 s. The CUDA runs above predate B0.5 and do not cover
    `test_equiv_tools` or `make equiv`.
- **CUDA builds on the GPU** (release, `REAL=double`, `MODE=debug`, each
  built from an empty `build/*-cuda-*`): 0 warnings. `make test` gives
  `10 passed, 21 failed` in each.
  - **`test_equiv_ops`:** `10 tests, 10 failed`. Each family's child
    process stops at its first stub, and each stops at a different op:
    gelu_forward B1.1, residual_forward B1.1, sum_reduce B1.2,
    scale_inplace B1.1, adamw_step B1.4, embedding_forward B1.3,
    layernorm_forward B3.1, matmul_forward B2.2, attention_forward B4.1,
    softmax_xent_forward B3.2. One family's abort does not stop the others.
    This is the B0.4 DoD ("runs in the CUDA build, failing on
    unimplemented ops").
  - **The other 20 failures** are the B0.3 set, unchanged. Each suite has
    exactly 30 `not implemented` aborts (20 programs + 10 families), no
    other `FAIL` line, no segfault and no child-process error.
- **`make BACKEND=cuda sanitize`:** `10 passed, 21 failed`, the same set as
  `make test`, in 188 s with nothing hung. All 22 programs that reached
  CUDA report `ERROR SUMMARY: 0 errors`.
- **Tolerances: still HANDOFF's proposed values, not yet confirmed.** No
  CUDA op exists, so there is no GPU worst-error row to compare against
  the thresholds. Each B1–B4 task records its op's worst rel-L2 on this
  GPU and confirms or revises its row (CLAUDE.md §6: no loosening to pass).
- **Impact:** no code change. README: the `make test` time.

## 2026-12-03: B1.2 deterministic reductions (`sum_reduce`, `sumsq_reduce`)

**Change.** `cuda::reduce_to_host<SQUARE>` in `src/ops/cuda_common.cuh`
backs both ops (ROADMAP_CUDA §5.1):
- **Pass 1:** `nb = min(ceil(n/4096), 1024)` blocks of 256 threads. Each
  block reduces one contiguous chunk in double: a per-thread strided sum,
  then a fixed warp-shuffle tree.
- **Pass 2:** one thread adds the `nb` partials in index order.
- **Result:** one 8-byte `cudaMemcpy` to the host.
- **Scratch:** the persistent scratch `backend_cuda` creates at `dev_init`
  (since B0.2); nothing is allocated per call.

**Why the launch shape depends on n only.** Not on the GPU or its SM count:
the result is then bit-identical across runs and across GPUs (D-B3), not
just on one device.

**Tolerance margin (expected, not yet measured on a GPU).** A host emulation
of the exact pass-1/pass-2 order, on the `test_equiv_ops` inputs (Rng 1003,
`0.5 + 2·N(0,1)`), predicts the `sumsq_reduce` row:
- rel 6.6e-13 at n = 8,345,088, against the HANDOFF bound 1e-12;
- the GPU order is within 6.3e-16 of the exact (binary128) sum;
- serial's index-order double sum is 6.6e-13 from it.

So nearly all the gap is serial's own rounding. In the float build each
square is exact in double, so FMA contraction does not change this. The
bound is kept. If the GPU run exceeds it, compare against an exact sum
before suspecting the kernel. Scratch emulation only, not committed.

## 2026-12-03: B0.5 verified on the M2000M machine

- **Machine:** Intel Core i7-6820HQ @ 2.70GHz, 16 GB, Quadro M2000M (sm_50),
  driver 580.178.04 (CUDA 13.0), nvcc `release 12.9, V12.9.86`,
  compute-sanitizer 2025.2.1.0. CUDA commands use
  `NVCC_CCBIN=/opt/gcc-14/bin/g++-14`. Commit measured: `606f015` (B0.5
  plus the B0.4 GPU verification).
- **`make equiv EQUIV_B=cpu` (the B0.5 DoD): PASS, every error exactly 0.**
  Exit 0, 1019 s wall. That time is inflated: the CUDA build, `make test`
  and `sanitize` below ran at the same time. The two 100-step `small` runs
  took 478.9 s and 434.7 s.

  | preset | check | a | b | error | bound |
  |---|---|---|---|---|---|
  | smoke | step-0 loss / worst grad rel-L2 (21 tensors) | | | 0 / 0 | 1e-4 / 1e-3 |
  | smoke | val after 100 steps | 6.02402437 | 6.02402437 | 0 | 1% |
  | small | step-0 loss / worst grad rel-L2 (33 tensors) | | | 0 / 0 | 1e-4 / 1e-3 |
  | small | val after 100 steps | 5.91067939 | 5.91067939 | 0 | 1% |

  Both val losses are bit-identical to the cloud Xeon's in the B0.5 entry.
  The smoke step-0 loss is 9.220186099 in both dumps.
- **Serial vs CUDA** (`make equiv NVCC_CCBIN=/opt/gcc-14/bin/g++-14
  EQUIV_PRESETS=smoke`): fails as expected. The report records `gpu:
  Quadro M2000M, 580.178.04`. The serial dump succeeds, then
  `bin/cuda-float/dump_step` aborts with `not implemented: embedding_forward
  (CUDA build; ROADMAP_CUDA.md task B1.3)` and make exits 2. The protocol
  run itself is B5.4.
- **CUDA build on the GPU** (release, from an empty `build/*-cuda-*`):
  0 warnings, and all 11 apps (including `dump_step` and `compare_tensors`)
  are in `bin/cuda-float/`.
  - `make BACKEND=cuda test`: `10 passed, 22 failed`, with exactly 31
    `not implemented` aborts (21 programs + 10 `test_equiv_ops` families).
    There is no other `FAIL`, segfault or child error.
  - `test_equiv_tools`: its 5 `compare_tensors` tests pass. The `dump_step`
    test stops at `embedding_forward` (B1.3).
  - `make BACKEND=cuda sanitize`: the same failing set, in 200 s. All 23
    programs that reached CUDA report `ERROR SUMMARY: 0 errors`.
- **CPU builds** (release rebuilt from scratch after the B0.4 rebase, see
  that entry; double and debug from scratch here): `32 passed, 0 failed`
  each, 0 warnings, every `test_equiv_ops` row 0. Smoke val 5.7445
  (double 5.7434) and the params FNVs `0d80323551e3bb51` /
  `a212a0f0162c37b2` / `3f1add97f2972ba6` are unchanged.
- **README:** the `make equiv` time now names both machines (15–17 min).
- **Impact:** no code change.

## 2026-12-03: B2.1 cuBLAS wrappers and a CUDA-only test program

**Change.** `src/ops/blas_cuda.cuh` holds two host-only row-major wrappers
(ROADMAP_CUDA §5.4), with S/D chosen at compile time:
- `gemm_rm(trans_a, trans_b, M, N, K, α, A, lda, B, ldb, β, C, ldc)`
  computes `C[M,N] = α·op(A)·op(B) + β·C`;
- `gemm_rm_strided_batched(..., stride_a, stride_b, stride_c, batch)` does
  the same for each matrix of a batch.

Each is one cuBLAS call that computes the column-major `Cᵀ = op(B)ᵀ·op(A)ᵀ`:
the operands are swapped and keep their own transpose flags. The three
matmul products then reproduce the §5.4 table. Shapes and leading
dimensions are checked on the host (CHECK, with the values) before the
call.

**New test, CUDA build only.** `tests/test_blas_cuda.cu` tests the wrappers
against a double host reference. It covers:
- 7 non-square shapes, including 1 in every dimension;
- all four transpose combinations;
- leading dimensions above the minimum;
- β = 0 with a NaN-filled C, β = 1 accumulation, and (α, β) = (0.5, −2);
- 3-matrix batches with gaps between them;
- the three §5.4 matmul products;
- a bit-identical repeat;
- a bad `lda` abort.

Padding and gaps must keep their bits.

The wrappers exist only in the CUDA build, so the Makefile adds
`tests/test_*_cuda.cu` to `TEST_BINS` only for `BACKEND=cuda` (compiled by
nvcc): 33 test programs in CUDA builds, 32 in CPU builds. This is not a
skip under D-B7: the CUDA build runs every CPU test and one more. The CPU
build has no cuBLAS code to test.

**Checked without a GPU (scratch, not committed).** The test was compiled
as C++ against a host stand-in for `cublas_v2.h` that implements cuBLAS's
documented column-major GEMM semantics, including its leading-dimension
validity rules:
- all 5 tests pass: worst rel-L2 2.0e-7 (float), 1.8e-16 (double);
- with the two operands' transpose flags swapped in `gemm_rm`, the
  stand-in rejects the call (INVALID_VALUE) and the program aborts;
- with M and N swapped in the batched call, every case fails, including
  the writes outside the product.

This checks the mapping and the test, not cuBLAS itself: the B2.1 DoD needs
the run on the GPU.

## 2026-12-03: B2.2 matmul on cuBLAS, deterministic dbias, `bench_matmul`

**Change.**
- **`matmul_forward`:** `gemm_rm` with β = 0 (§5.4 row 1), then a
  grid-stride bias-add kernel when `bias` is non-null.
- **`matmul_backward`:** two `gemm_rm` calls with β = 1 (§5.4 rows 2, 3),
  then `dbias` (when non-null) through
  `cuda::column_sum_accumulate` (`src/ops/cuda_common.cuh`), a two-stage
  column sum:
  - stage 1: `min(ceil(N/128), 64)` row chunks, each column summed over its
    chunk in row order in double, into a new backend scratch;
  - stage 2: one thread per column adds the chunks in order, then adds the
    total to `dbias` once.
  - No atomics. The order depends on (N, OC) only, so results are
    bit-identical across runs and GPUs.
- **Scratch:** `column_scratch()` (`src/backend/cuda_internal.h`) is
  `COLUMN_MAX_CHUNKS × COLUMN_MAX_COLS` = 64 × 4096 doubles (2 MiB), created
  at `dev_init` as §5.3 asks.
  - Wider inputs are reduced in 4096-column slabs, one after another, so
    there is no hard bound on OC.
  - The presets' widest bias is 4C = 1024 (base).
  - LayerNorm's dgamma/dbeta (B3) can reuse the scratch and the stage-2
    pattern.

**Expected dbias error (host emulation, not a GPU measurement).**
Emulating the stage-1/stage-2 order on N(0,1) inputs at the sweep's shapes
(N up to 8192; OC up to 1024, plus 5000 for two slabs):
- the result is within 2.5e-8 rel-L2 of the exact column sums;
- it is at most 1.7e-6 from serial (HANDOFF bound 1e-5);
- that 1.7e-6 is serial's own row-order float rounding.

**New dev tool: `bench_matmul`** (`apps/bench_matmul.cpp`,
`include/tslm/matmul_bench.h`, `src/train/matmul_bench.cpp`,
`tests/test_matmul_bench.cpp`).
- **Why:** the B2.2 DoD asks for cuBLAS GFLOP/s on the W-A head shape, and
  no existing tool times a single op (`bench` times whole training steps,
  which need every op).
- **What it does:** times one shape in any build (3 warmup, median of the
  repetitions, `dev_sync()` around each call) and appends a CSV row with
  the device, machine and git hash.
- **Reuse:** B2.3 (bespoke SGEMM vs cuBLAS) can use it too.
- **Status:** the GPU number is pending; `docs/PROFILE_CUDA.md` (new) holds
  the method and the empty result table.

Test count: 33 programs in CPU builds, 34 in CUDA builds.

## 2026-12-03: B1.1–B1.4 verified on the M2000M machine

- **Machine:** Intel Core i7-6820HQ @ 2.70GHz, Quadro M2000M (sm_50), driver
  580.178.04 (CUDA 13.0), nvcc `release 12.9, V12.9.86`, compute-sanitizer
  2025.2.1.0. CUDA commands use `NVCC_CCBIN=/opt/gcc-14/bin/g++-14`.
  Commit measured: `90e3f9b` (B1.1–B1.4 plus the B0.5 GPU verification).
  No code change was needed.
- **Builds:** release, `REAL=double` and `MODE=debug`, each from an empty
  `build/*-cuda-*`: 0 warnings.
- **`test_equiv_ops` on the GPU: the six B1 families pass**, and every
  repeat is bit-identical. Worst error over the shape sweep:

  | op | output | release float | double | debug float | tol |
  |---|---|---|---|---|---|
  | `gelu_forward` | out | 4.44e-09 | 3.72e-18 | 4.44e-09 | rel-L2 1e-6 |
  | `gelu_backward` | dinp | 1.57e-08 | 1.30e-17 | 1.74e-08 | rel-L2 1e-6 |
  | `residual_forward/backward` | out, da, db | 0 | 0 | 0 | exact |
  | `sum_reduce` | value | 3.57e-15 | 7.42e-14 | 3.57e-15 | rel 1e-12 |
  | `sumsq_reduce` | value | 6.62e-13 | 9.62e-14 | 6.62e-13 | rel 1e-12 |
  | `scale_inplace` | x | 0 | 0 | 0 | exact |
  | `adamw_step` | p / m / v | 6.55e-09 / 6.44e-08 / 7.30e-08 | 1.22e-17 / 1.46e-16 / 1.20e-16 | 0 / 0 / 0 | rel-L2 1e-6 |
  | `embedding_forward` | out | 0 | 0 | 0 | exact |
  | `embedding_backward` | dwte, dwpe | 0 | 0 | 0 | rel-L2 1e-6 |

  - **HANDOFF's tolerances for these ops are confirmed**, unchanged. The
    tightest margin is `sumsq_reduce`: 6.62e-13 against 1e-12. That is the
    value the B1.2 entry's host emulation predicted (6.6e-13), almost all of
    it serial's own index-order rounding.
  - **Why release adamw is not 0 but debug is:** nvcc contracts `a*b + c`
    into FMAs by default (`-fmad=true`), and `-G` disables that. g++ in
    ISO C++17 mode does not contract (`-ffp-contract=off`), so serial has
    no FMAs. **[Corrected in the B3.1–B4.2 GPU entry below: g++ does
    contract in C++ (release serial has FMAs), and debug matches because
    the debug reference is `-O0` without `-march=native`.]** FMA contraction is not a fast-math mode and D-B4 does not
    forbid it. It is noted here because bit-exact serial matches need it
    off. gelu differs in debug too, because CUDA's `expf`/`exp` and glibc's
    differ in the last bit.
- **DoD per task:**
  - **B1.1 (op unit tests in the CUDA build):** `test_ops_forward` and
    `test_ops_backward` abort at `layernorm_forward` (B3.1) before their
    gelu/residual cases run. To run those cases on the GPU, a scratch
    driver (not committed) included each test file unchanged with a
    `TEST_MAIN` that skips the cases named `layernorm`. It was compiled
    with the CUDA build's exact test flags, warning-free. Results, float
    and double:
    - `embedding_hand_case`, `gelu_hand_cases`, `residual_hand_case`: ok;
    - `embedding_backward_fd`, `gelu_backward_fd`, `residual_backward_fd`:
      ok. Worst FD rel err: float 4.96e-4 (gelu dinp, tol 2e-2); double
      1.04e-9 (tol 1e-6).
  - **B1.2:** rel ≤ 1e-12 (table), repeat bit-identical.
  - **B1.3:** in `test_equiv_ops`, V = 32 forces repeated tokens, and
    `dwte` is seeded with non-zero values (the tied head's gradient).
    Forward and both gradients are exactly 0 from serial in all three
    builds.
  - **B1.4:** `test_optim` passes in full in release, double and debug
    (5 tests, 0 failed). The equivalence row passes (table).
- **Bit-identical across processes (D-B3):** a scratch program (not
  committed) ran every B1 op on fixed inputs at base scale:
  - n = 8,345,088 for the element-wise ops, reductions and 5 AdamW steps;
  - the embedding with B = 32, T = 256, C = 256, V = 32, and a seeded
    `dwte`.

  It hashed every output (FNV-1a over the bits). Three separate processes
  gave identical hashes in float and in double, 13 hashes each.
- **Sanitizers:**
  - `make BACKEND=cuda sanitize` (memcheck): the failing set equals
    `make test`'s. All 23 programs that reached CUDA report 0 errors
    (188 s).
  - On the scratch program, a single process covering all B1 kernels:
    racecheck found 0 hazards, and synccheck and initcheck found 0 errors.
    Under each tool the output hashes equal the plain runs'.
- **Suites:** `make BACKEND=cuda test` gives `11 passed, 21 failed` in
  release, double and debug, and the failing set is the same in all three.
  - 11 passed: B0.5's 10, plus `test_optim`.
  - The 21 failures all stop at an unimplemented op: layernorm B3.1,
    matmul B2.2, softmax_xent B3.2, attention B4.1. There is no other
    `FAIL`, segfault or child error.
- **CPU:** `make test` from a fresh release build: `32 passed, 0 failed`,
  0 warnings, smoke val 5.7445, FNV `0d80323551e3bb51`.
- **README:** the B1 kernels are "verified on the M2000M" (was "awaiting
  the GPU run"), and the **Next** line no longer says the kernels are not
  written.

## 2026-12-03: B3.1 LayerNorm on CUDA

**Change.** `src/ops/layernorm_cuda.cu` (ROADMAP_CUDA §5.3):
- **Forward:** one warp per row, two passes (mean, then the centred sum of
  squares), both accumulated in double like serial. Each sum is lane-strided,
  then reduced by a fixed shuffle tree. `mean`/`rstd` are rounded to
  `real_t` once.
- **`dinp`:** one warp per row, with the two row means in double.
- **`dgamma`/`dbeta`:** the two-stage column reduction of B2.2, with a
  LayerNorm stage 1 that computes `real_t(dout·xhat)` and `dout` partials per
  (row chunk, column), in double.
  - The two partial sets share the backend column scratch, so a slab is
    2048 columns (base C = 256 needs one).
  - Stage 2 is B2.2's `column_final_kernel`.
- No atomics; every order depends on (N, C) only.

**Expected errors (host emulation without FMA, not a GPU measurement).**
Emulating the kernels' exact summation orders on the `test_equiv_ops`
input distributions (N ∈ {1, 7, 64, 8192}, C ∈ {16, 32, 128, 256}, plus
C = 300 and the two-slab C = 3000):
- out, mean, rstd and dinp are bit-identical to serial: the double sums
  round to the same `real_t` statistics;
- dgamma and dbeta are at most 1.9e-6 rel-L2 (bound 1e-5), serial's own
  row-order float rounding.

On the GPU, nvcc's default FMA contraction (B1 verification entry) will
add last-bit differences to out and dinp.

## 2026-12-03: B3.2 softmax + cross-entropy on CUDA; no FMA in its backward

**Change.** `src/ops/softmax_xent_cuda.cu` (ROADMAP_CUDA §5.5):
- **Forward:** one 256-thread block per row.
  - Pass 1: the row max, a block max-reduce (exact).
  - Pass 2: `e = expf(l − m)`, stored in `probs` and summed per thread in
    double, then reduced by the fixed `block_reduce_sum` tree.
  - Pass 3: `p = real_t(e / S)`, and the log-sum-exp loss in double.
  - Only the order of S differs from serial.
- **Backward:** one thread per element, as serial: `q = p` (or `p − 1` at
  the target), then `dlogits += q·(1/N)`.

**Decision: the backward product uses `__fmul_rn` / `__dmul_rn`**
(`cuda::real_mul_rn`, `cuda_common.cuh`).
- **Why:** nvcc contracts `d += q*invN` into `fma(q, invN, d)` by default
  (B1 verification entry). `test_softmax_xent_backward`'s
  `accumulates_exactly` asserts that two calls from zero give exactly twice
  one call. With an FMA the second call adds the unrounded product to the
  rounded one, which can differ from `2·once` in the last bit.
- **Why it is allowed:** `__fmul_rn` is the IEEE correctly-rounded multiply
  that CUDA documents as never merged into an FMA. It is not an approximate
  fast-math intrinsic like `__expf`/`__fdividef` (D-B4), and the build
  still has no `--use_fast_math`.
- **Effect:** with it, every backward update is serial's one rounded
  multiply and one rounded add, so backward is bit-exact against serial.
  The release SASS of the backward kernel is `FADD` (p − 1), `FMUL`,
  `FADD`, with no `FFMA`.
- **Scope:** used only here. Other kernels keep nvcc's default contraction
  within their tolerances.

## 2026-12-03: B4.1 attention forward on CUDA; separate attention equivalence sweeps

**Change.** `src/ops/attention_cuda.cu` (ROADMAP_CUDA §5.6, D-B5):
- **Scores:** one `gemm_rm_strided_batched` per batch row over the NH heads:
  `S = Q·Kᵀ`, with α = `real_t(1/√hs)` (serial's scale), Q and K with
  leading dimension 3C and head stride hs, and `att` with batch stride T·T.
- **Row kernel:** `causal_softmax_kernel`, one warp per `att` row.
  - The max over t2 ≤ t in real_t.
  - `e = expf(s − m)`, summed in double with per-lane sums and then the
    fixed `warp_reduce_sum` tree.
  - `att = real_t(e / S)` for t2 ≤ t, and **exactly 0** for t2 > t.
  - The upper triangle is always overwritten, so nothing from the full-tile
    scores can leak into it.
- **`out = att·V`:** a second strided-batched GEMM, with `out` leading
  dimension C. The masked zeros add exactly nothing, so positions < t do
  not depend on token t.
- **Expected error:** a host emulation (an fmaf chain per GEMM output, the
  kernel's lane order, base shapes B=4, T=256, C=256, NH=8; scratchpad only)
  predicts att rel-L2 1.8e-7 and out rel-L2 2.1e-7 against serial. The
  tolerance is 1e-5. This is a prediction, not a GPU measurement.

**Test change.** `tests/test_equiv_ops.cpp`'s `attention_forward_backward`
sweep is split into `attention_forward` and `attention_backward`.
- **Why:** one sweep ran both ops in one child process, so until B4.2 lands
  the forward rows could not pass in the CUDA build: the backward aborts
  the child.
- **Unchanged:** the cases, the seed (the forward sweep draws the same
  `dout` and `dqkv0` so its `qkv` stream stays the same), the rows and the
  tolerances.
- **Stricter:** the forward outputs now start as NaN instead of −7, so any
  element that is not written fails.

## 2026-12-03: B4.2 attention backward on CUDA

**Change.** `src/ops/attention_cuda.cu` (ROADMAP_CUDA §5.6). Per batch row,
four `gemm_rm_strided_batched` calls over the NH heads, around one row
kernel:
1. `datt = dY·Vᵀ` into `scratch`, with β = 0, so `scratch` is never read
   before it is written. `dV += attᵀ·dY` (β = 1).
2. `causal_softmax_backward_kernel`, one warp per row, in place in
   `scratch`.
   - `ds = real_t(Σ_{t2≤t} att·datt)`, summed in double: per-lane sums, then
     the fixed `warp_reduce_sum` tree.
   - `dpre = att·(datt − ds)` in real_t, as serial, and **exactly 0** for
     t2 > t. The full-tile `datt` values above the diagonal therefore never
     reach the gradients.
3. `dQ += α·dpre·K` and `dK += α·dpreᵀ·Q`, with α = 1/√hs and β = 1.
   - Serial rounds `g = dpre·scale` first; here the scale is the GEMM's α
     (§5.6), one rounding apart.

All four GEMMs are full-tile.

**Expected error (prediction, not a GPU measurement).** A host emulation in
the scratchpad, at B=4, T=256, C=256, NH=8:
- **Emulated as:** one fmaf chain per GEMM output, `α·acc + β·C` as one
  FMA, and the kernel's lane order.
- **Input:** a shared `att`, as `test_equiv_ops` uses.
- **Predicted rel-L2 against serial:** dQ 2.7e-7, dK 5.0e-7, dV 1.1e-7.
  The tolerance is 1e-5.

**Tests.** No test changes. The `attention_backward` rows in
`test_equiv_ops` (split out in B4.1) and `test_attention_backward` already
cover the op. The latter includes finite differences, the naive reference,
accumulation, NaN-filled scratch, and a zero query gradient at position 0.
That last check holds exactly here: `att[0,0] = 1`, so `ds = datt` and
`dpre = 0`.

## 2026-12-03: B2.1–B2.2 verified on the M2000M machine

- **Machine:** Intel Core i7-6820HQ @ 2.70GHz, Quadro M2000M (sm_50), driver
  580.178.04 (CUDA 13.0), nvcc `release 12.9, V12.9.86`, cuBLAS 12.9.2.10,
  compute-sanitizer 2025.2.1.0. CUDA commands use
  `NVCC_CCBIN=/opt/gcc-14/bin/g++-14`. Commit measured: `8697242` (B2.1,
  B2.2 and the B1 GPU verification). No code change was needed.
- **B2.1 DoD (`test_blas_cuda` on the GPU): passes**, 5/5 in release,
  `REAL=double`, `MODE=debug` and under memcheck.
  - Worst rel-L2: `gemm_rm` 7.55e-8 and the strided batch 1.23e-7 (tol
    1e-6); double 2.7e-16 / 2.9e-16 (tol 1e-13).
  - The three §5.4 matmul products: 6.3e-8, 6.6e-8, 4.2e-8.
  - The bit-identical repeat and the bad-`lda` abort pass.
- **B2.2 DoD:**
  - **Equivalence over the full sweep** (58 cases, with N = 1 and
    OC = 10,000), every repeat bit-identical:

    | output | release float | double | debug float (47 cases) | tol |
    |---|---|---|---|---|
    | out | 5.86e-07 | 1.11e-15 | 3.10e-07 | 1e-5 |
    | dinp | 2.29e-06 (N=1, C=32, OC=10000) | 3.44e-15 | 2.08e-06 | 1e-5 |
    | dW | 1.72e-06 | 3.14e-15 | 1.75e-06 | 1e-5 |
    | dbias | 1.82e-06 | 3.78e-15 | 1.68e-06 | 1e-5 |

    HANDOFF's 1e-5 for matmul is confirmed. `dbias` measured 1.82e-6. The
    B2.2 entry's host emulation predicted "at most 1.7e-6", on N(0,1)
    inputs rather than the test's; the bound still has a 5× margin.
  - **`test_matmul*` in the CUDA build:** `test_matmul` 5/5 (125-shape grid:
    0 bad elements), `test_matmul_backward` 4/4 (FD worst 5.8e-4 float,
    6.2e-9 double), `test_matmul_bench` 2/2. Same in all four
    configurations.
  - **cuBLAS GFLOP/s at the W-A head shape:** in `docs/PROFILE_CUDA.md`,
    from `bench/matmul_cuda.csv` (three runs after `make clean`, committed).
    Forward 19.071 ms = 1,099.6 GFLOP/s (75.6% of the derived 1,455 GFLOP/s
    peak); backward 47.213 ms = 888.4 GFLOP/s (61.1%). The three runs agree
    within 0.4%.
- **Bit-identical across processes (D-B3):** a scratch program (not
  committed) ran forward and backward with seeded `+=` outputs and hashed
  every output. Shapes:
  - both heads (C = 128 and 256, OC = 10,000);
  - base fc and fcproj with bias;
  - OC = 10,000 with bias, which takes `dbias` through three 4096-column
    slabs;
  - N = 1, and N = 7 × C = 300 × OC = 33.

  Three separate processes gave identical hashes, float and double (28 each).
- **Sanitizers:**
  - memcheck (`make BACKEND=cuda sanitize`): failing set equal to `make
    test`'s, 0 errors in all 25 programs that reached CUDA (213 s).
  - synccheck and initcheck on the scratch program: 0 errors; the hashes
    under each tool equal the plain runs'.
  - **racecheck:** at full size it did not finish in 25 minutes. cuBLAS's
    GEMMs are shared-memory-heavy, so this is a tool limit, not a hang in
    the code. On small shapes covering the same paths, it reports
    1 error + 3 warnings, **all inside cuBLAS's `sgemm_128x128x8_NT_vec`**.
    This project cannot change cuBLAS code; the outputs under racecheck
    still match the plain runs bit for bit. With `--kernel-name-exclude
    kns=sgemm`, our kernels (`bias_add_kernel`, `column_partials_kernel`,
    `column_final_kernel`) have 0 hazards. When B5.3 runs racecheck on
    `test_equiv_ops`, it will need the same exclusion, or it will flag
    cuBLAS.
- **Suites:** `make BACKEND=cuda test`: `15 passed, 19 failed` in release,
  double and debug, the same set each time. Every failure stops at
  layernorm (B3.1), softmax_xent (B3.2) or attention (B4.1), with no other
  `FAIL`. CPU `make clean && make test`: `33 passed, 0 failed`, 0 warnings,
  smoke val 5.7445, FNV `0d80323551e3bb51`.
- **README:** B2 kernels verified on the GPU (status lines); the matmul
  benchmark section gains the CUDA command (measured: about 4 s) and the
  result.

## 2026-12-03: B3.1–B4.2 verified on the M2000M machine; the whole CUDA suite passes

- **Machine:** Intel Core i7-6820HQ @ 2.70GHz, Quadro M2000M (sm_50), driver
  580.178.04 (CUDA 13.0), nvcc `release 12.9, V12.9.86`, cuBLAS 12.9.2.10,
  compute-sanitizer 2025.2.1.0. CUDA commands use
  `NVCC_CCBIN=/opt/gcc-14/bin/g++-14`. Commit measured: `15ca6de` (B3.1–B4.2
  and the B2 GPU verification). No code change was needed.
- **The whole CUDA suite passes on the GPU for the first time.** Each build
  ran from an empty `build/*-cuda-*`, with 0 compiler warnings:

  | command | result | wall |
  |---|---|---|
  | `make BACKEND=cuda test` | 34 passed, 0 failed | 248 s |
  | `make BACKEND=cuda REAL=double test` | 34 passed, 0 failed | 274 s |
  | `make BACKEND=cuda MODE=debug test` | 34 passed, 0 failed | 216 s |
  | `make BACKEND=cuda sanitize` (memcheck) | 34 passed, 0 failed; 0 errors in all 25 programs that reach CUDA | 330 s |

  CPU `make clean && make test`: `33 passed, 0 failed`, 0 warnings, smoke
  val 5.7445, FNV `0d80323551e3bb51`, every equivalence row 0.
- **Equivalence rows** (worst over the sweep; every repeat bit-identical):

  | op | output | release float | double | debug float | tol |
  |---|---|---|---|---|---|
  | `layernorm_forward` | out, mean, rstd | 0, 0, 0 | ≤ 7.9e-16 | 0, 0, 0 | rel-L2 1e-6 |
  | `layernorm_backward` | dinp | 0 | 6.9e-17 | 0 | rel-L2 1e-5 |
  | | dgamma / dbeta | 1.64e-6 / 2.39e-6 | 3.3e-15 / 3.4e-15 | 1.61e-6 / 2.39e-6 | rel-L2 1e-5 |
  | `softmax_xent_forward` | probs / losses (max rel) | 3.90e-8 / 1.19e-7 | 3.3e-15 / 1.0e-13 | same as release | 1e-6 / 1e-6 |
  | `softmax_xent_backward` | dlogits | 3.66e-8 | 9.3e-17 | **0** | rel-L2 1e-6 |
  | `attention_forward` | out / att | 2.02e-7 / 1.78e-7 | 4.4e-16 / 3.9e-16 | 2.02e-7 / 1.76e-7 | rel-L2 1e-5 |
  | | upper triangle of att | 0 (exact) | 0 | 0 | exact |
  | `attention_backward` | dQ / dK / dV | 2.73e-7 / 4.63e-7 / 2.71e-7 | ≤ 8.6e-16 | 2.75e-7 / 4.59e-7 / 2.82e-7 | rel-L2 1e-5 |

  - **HANDOFF's tolerances for these ops are confirmed**, unchanged. Every
    row of `test_equiv_ops` has now been measured on the GPU.
  - **Against the entries' host-emulation predictions:**
    - LayerNorm dgamma/dbeta: predicted ≤ 1.9e-6; dbeta measured 2.39e-6.
    - Attention: att 1.78e-7 (predicted 1.8e-7), out 2.02e-7 (2.1e-7),
      dQ 2.73e-7 (2.7e-7), dK 4.63e-7 (5.0e-7).
    - dV measured 2.71e-7, against a predicted 1.1e-7, at a different
      shape: the worst case is C=128/NH=4, the prediction was for
      C=256/NH=8.

    All of these are well inside their tolerances.
  - The debug sweep caps the large attention shapes (14 of 16 cases), as
    designed in B0.4.
- **DoD per task:**
  - **B3.1:** equivalence rows pass. `test_ops_backward`
    `layernorm_backward_fd` passes: FD worst dinp 2.8e-4, dgamma 8.2e-6,
    dbeta 3.9e-6 (tol 2e-2). All 4 cases of `test_ops_backward` and all of
    `test_ops_forward` pass.
  - **B3.2:** equivalence rows pass. `test_softmax_xent` passes 5/5 and
    `test_softmax_xent_backward` 7/7, including `accumulates_exactly`.
    Uniform logits: mean loss 9.210340500, against ln V = 9.210340372.
  - **B4.1:** equivalence passes, and the upper triangle is exactly 0.
    `test_attention` passes 5/5, including
    `softmax_rows_sum_to_one_and_mask_is_zero` (max |row sum − 1| 4.2e-8)
    and op-level `causality`.
  - **B4.2:** equivalence passes for dQ, dK and dV (dK by rel-L2, as the B0.4
    entry decided). `test_attention_backward` passes 3/3: FD worst 2.9e-3
    (tol 2e-2); against the naive reference ≤ 2.4e-7.
- **Model level on the GPU** (B5 owns these formally; recorded because the
  suite now runs them):
  - **Golden (float):**
    - `tiny`: loss rel err 4.1e-9, gradients worst 3.6e-7;
    - `tiny_untied_x10`: loss 1.2e-7, gradients worst **4.0e-5**
      (h1.qkv_w; tol 1e-4; CPU 5.7e-6);
    - AdamW ×5 params worst 3.4e-5.

    The `x10` gradient row has the smallest margin of any test (2.5×).
    Its ×10 weights make attention sharply peaked, which amplifies the
    full-tile GEMMs' last-bit differences.
  - **Golden (double):** loss rel err 0 on both cases.
  - **Gradient check** (CUDA double): PASS on both models, worst tensor
    rel 1.1e-8 (tol 1e-6).
  - **Smoke:**
    - val after 200 steps: float 5.7430 (serial 5.7445), in 0.8 s against
      serial's 7.7 s (test-harness timings, not a benchmark);
    - double 5.7434, equal to serial double.
  - **Overfit:** 9.2051 → 0.0002.
  - **Determinism:** FNV `ad04449c45aa4963` twice. **Resume:**
    bit-exact. **Full-model causality:** passes.
- **Bit-identical across processes (D-B3):** a scratch program (not
  committed) hashed every output of the B3/B4 ops. Shapes:
  - LayerNorm at N=8192 with C = 256 and C = 3000 (two column slabs);
  - softmax-xent at 1024×10,000 and 8192×32;
  - attention at the full base batch (B=32, T=256, C=256, NH=8) and at
    B=4, C=128, NH=4.

  Three processes gave identical hashes, float and double (24 each).
- **Sanitizers beyond memcheck** (the same scratch program):
  - synccheck and initcheck: 0 errors at full size and on small shapes.
  - racecheck (small shapes, with and without excluding cuBLAS `sgemm`):
    0 hazards in `layernorm_forward_kernel`, `layernorm_dinp_kernel`,
    `layernorm_param_partials_kernel`, `softmax_xent_forward_kernel`,
    `softmax_xent_backward_kernel`, `causal_softmax_kernel` and
    `causal_softmax_backward_kernel`.
  - Under every tool the hashes equal the plain runs'.
  - **Positive control:** a scratch block reduction with its
    `__syncthreads()` removed, built with the project's nvcc flags, gives
    "1 error" under racecheck, and 0 with it restored. The tool detects this
    hazard class on this GPU.
- **Correction: serial g++ does contract into FMAs** (my B1 verification
  entry said it does not; that sentence is now marked).
  - **Evidence:** g++ 16.2.1 with `-std=c++17 -O3 -march=native` compiles
    `float f(a,b,c){return a*b+c;}` to one `vfmadd132ss`.
  - The release CPU op objects contain FMA instructions: matmul 97,
    layernorm 36, attention 35, softmax_xent 13, optim 9, elementwise 5,
    embedding 0.
  - GCC's `-ffp-contract=off` default for ISO modes applies to C, not C++.
  - **Consequences:**
    - **Debug builds match serial exactly where the ops agree.** In
      `MODE=debug` the reference kernels are compiled `-O0 -g` without
      `-march=native`, so they cannot emit FMAs, and `-G` stops nvcc's.
      Hence adamw = 0 (B1) and dlogits = 0 (here) in debug.
    - **Release builds:** both sides fuse, in different places, so the
      rows carry last-bit differences.
    - **B3.2's "bit-exact against serial" holds only against an FMA-free
      serial.** With `__fmul_rn` the CUDA backward never fuses; the
      `-march=native` serial computes `d += p·invN` as one FMA. Hence
      release dlogits 3.66e-8, debug 0.
    - `accumulates_exactly` (the reason for `__fmul_rn`) passes in both
      builds.
  - **Not a rule violation:** FMA contraction is not `-ffast-math` (CLAUDE.md
    §1.5) and not a fast-math intrinsic (D-B4). The serial build's results
    already depend on it, and the recorded checksums are the same on the
    Xeon and this i7 (both have FMA).
  - **For B5.4 (`make equiv`):** serial and CUDA will differ in the last
    bits even where both compute the same expression.
- **README:** status lines (every kernel verified on the GPU; the whole
  CUDA suite passes), and the CUDA test commands with their measured times.

## 2026-12-03: B5.3 `make sanitize` adds synccheck and racecheck on `test_equiv_ops`

**Change.** `make BACKEND=cuda sanitize` (ROADMAP_CUDA §6 item 6) now runs
three stages. All three run, and the target fails at the end if any failed:
1. memcheck over every test binary, as before;
2. synccheck on `test_equiv_ops`, over the full sweep;
3. racecheck on `test_equiv_ops`, with `--racecheck-report all`, so
   warnings fail too.

A run fails on any of: a non-zero exit, a `========= Error` line, or a
non-zero `========= ... SUMMARY: <n>` line. The synccheck and racecheck runs
must also print at least one `SUMMARY: 0` line, so a missing summary fails.
memcheck gains the non-zero-summary check as well.

**Decision: racecheck excludes cuBLAS's GEMM kernels and runs a capped sweep.**
- **Exclusion** (`RACECHECK_EXCLUDE ?= kns=gemm`): the B2 verification
  entry found racecheck hazards (1 error, 3 warnings) only inside cuBLAS's
  `sgemm_128x128x8_NT_vec`. That is NVIDIA's code, which this project
  cannot change (D-B2), and its outputs under racecheck matched the plain
  runs bit for bit.
  - The exclusion is a name substring. None of the project's kernels has
    "gemm" in its name, so every kernel written for this project is still
    checked, including every kernel that uses shared memory (§4 item 6).
    **[Corrected in the B2.3 GPU entry below: B2.3's `gemm_tiled_kernel`
    matches the exclusion; `make sanitize` now racechecks it separately, in
    `test_matmul_tiled_cuda`.]**
  - `RACECHECK_EXCLUDE=` (empty) checks cuBLAS too, for the record.
- **Cap** (`RACECHECK_WORK_CAP ?= 33554432`, i.e. 2^25, the debug build's
  cap): racecheck at full size did not finish in 25 minutes in B2.
  - `test_equiv_ops` reads the cap from a new environment variable,
    `TSLM_EQUIV_WORK_CAP`. Only this racecheck run sets it; `make test` and
    the other sanitizer runs keep the full sweep. An invalid value aborts.
  - The capped sweep is the one the debug build already runs, which passed
    on the GPU in B3–B4.
  - It still covers multi-row-per-block iterations, the case where a
    missing barrier between rows would race. For example, the softmax-xent
    sweep includes N = 8192 at V = 32, which exceeds the kernel's
    4096-block grid.
  - `RACECHECK_WORK_CAP=1e18` runs the full sweep.

**Not a weakening of the suite (D-B7).** The full sweep still runs under
`make test`, memcheck and synccheck; only the racecheck run is capped.

**Verification so far (no GPU here).**
- The target's logic was exercised with a stand-in `compute-sanitizer`
  script:
  - clean summaries pass;
  - a racecheck hazard, a synccheck error and a missing summary each fail
    with the right label;
  - the cap and the exclusion reach the right command lines.
- On the CPU build, `TSLM_EQUIV_WORK_CAP=33554432` gives the debug sweep
  (attention 14 cases instead of 16), and an invalid value fails every
  sweep.
- CPU `make test`: 33/33.
- The GPU run of the new target is pending; B5.3 stays open until it is
  back.

## 2026-12-03: B5.4/B5.5 preparation: cross-build resume in `make equiv`, the B5 runner, bench names the GPU

Everything below was run on the cloud Xeon without a GPU (CPU: Intel(R)
Xeon(R) Processor @ 2.30GHz, 4 cores). **B5.4 and B5.5 stay open**: they
need the M2000M run, and B5.4 also needs the D-B9 serial sign-off.

**`scripts/equiv.sh`, stage 3: cross-build checkpoint resume**
(ROADMAP_CUDA §6.2 item 5).
- The stage-2 runs (100 steps) now also checkpoint at step 90
  (`--ckpt_every 90`). Writing a checkpoint does not change a run.
- Each build then resumes the other build's `ckpt_90.bin` and runs steps
  91–100 (`runs/equiv/<preset>_a2b`, `_b2a`, with `--log_every 1`).
- **Pass condition:** all 10 resumed steps have a finite train loss, and
  the final val loss is within 1% (the §10 bound) of both uninterrupted
  runs.
- `EQUIV_CKPT=0` skips the stage, and `EQUIV_STEPS` must exceed 10 when it
  runs.
- **Tooling check:** `EQUIV_B=cpu make equiv` gives `RESULT: PASS` for
  smoke and small. Every error is 0, including both resumes (val 6.02402437
  and 5.91067939). It took 17 min 59 s wall time, with CUDA builds running
  in parallel.

**`bench_machine_id()`** (`src/train/bench.cpp`, used by `apps/bench.cpp`).
- In a CUDA build it returns `default_machine_id()` + " | " + `dev_name()`,
  with commas replaced. CLAUDE.md §7 asks CUDA bench rows to name the GPU
  and driver.
- The CSV header is unchanged, so existing bench CSVs still append.
- `bench_matmul` keeps its separate `device` column.
- `test_bench` checks both builds' forms. A planted bug made it fail at
  `tests/test_bench.cpp:83`; the file was restored and touched.

**`scripts/b5_check.sh`:** one command for B5.1–B5.5 on the GPU machine,
with one report (`runs/b5/report.txt`). README "Phase B sign-off runner"
describes it.
- **Tooling mode:** `B5_BACKEND=cpu EQUIV_PRESETS=smoke scripts/b5_check.sh`
  passes in 3 min 32 s:
  - B5.1: 33/33, 56 s;
  - B5.2: 33/33 with gradcheck, 87 s;
  - B5.3: skipped (CUDA only);
  - B5.4: 9 s;
  - B5.5: train, generate ×2, eval, bench and gradcheck, 60 s.
- **Negative checks:** a failing stage is reported FAIL, later stages
  still run, and the exit status is 1. An unknown stage aborts with exit 2.

**B5.5 apps in the CUDA build:** `train_cuda`, `generate`, `eval`, `bench`
and the CUDA double `gradcheck` all compile warning-free (nvcc 12.0 here),
along with the release, double and debug CUDA test builds. All call
`dev_init`, and they copy logits, params and grads back with `copy_d2h`
(B0.3). They have not been run on a GPU. The README CUDA app commands are
added only after the M2000M run.

## 2026-12-03: P6.3 two-rater scoring pilot passes

- **Samples file:** `docs/runs/small_p52/samples_2400.txt` (P5.2 `small`
  checkpoint, step 2400; `bin/eval`). Each rater scored the 10
  temperature-0.8 completions independently, per `eval/RUBRIC.md`.
- **Raters:** `ck` and `vl`, 10 prompts each, 20 rows in `eval/scores.csv`
  (merged from `main`, commits `27edfba`, `3a15c15`, `5f272a0`).
- **Agreement:** all **30 of 30** score pairs (10 prompts × grammar,
  consistency, sense) differ by at most 1. The **maximum difference is 1**.
  The rubric passes at ≥ 27/30 within ±1 and no pair above 2, so it
  needs no change.
  - Pairs that differ by 1: prompt 3 sense; prompt 4 consistency; prompt 5
    grammar and consistency; prompt 9 grammar and sense. The other 24 pairs
    are equal.
  - Means (grammar / consistency / sense): `ck` 2.3 / 2.3 / 2.1, `vl` 2.3 /
    2.5 / 2.1.
- **Milestone label:** the rows use `serial-small-2400`, not
  `pilot-serial-small-2400` as the rubric's step 2 suggests. They are kept
  as they are and count twice:
  - as the pilot;
  - as the scored prompt evaluation of the serial milestone (ROADMAP §14,
    fourth box).

  No duplicate rows are added. Later milestones use their own milestone
  label.
- **Agreement computed with** this command over `eval/scores.csv`. It pairs
  rows by milestone and prompt and takes |ck − vl| per dimension. Some
  quoted notes contain commas, but notes is the last column, so a plain
  comma split still reads the first six fields correctly:

  ```bash
  awk -F, 'NR>1{k=$1","$2; if($6=="ck"){a[k,1]=$3;a[k,2]=$4;a[k,3]=$5;K[k]=1} else if($6=="vl"){b[k,1]=$3;b[k,2]=$4;b[k,3]=$5}} END{for(k in K)for(i=1;i<=3;i++){d=a[k,i]-b[k,i];if(d<0)d=-d;n++;if(d<=1)w++;if(d>m)m=d} printf "pairs %d, within +-1 %d, max diff %d\n",n,w,m}' eval/scores.csv
  ```

  Output: `pairs 30, within +-1 30, max diff 1`.
- **Effect on D-B9:** the manual story evaluations are done. The last Phase A
  item is the P5.3 Serial Complete review, which must be signed off before
  B5.4's result counts.

## 2026-12-03: B2.3 (optional) bespoke tiled SGEMM, for comparison only

**Change.** A tiled GEMM written for this project,
`src/ops/matmul_tiled_cuda.cu`, declared in `include/tslm/matmul_tiled.h`
(namespace `tslm::tiled`), with `tiled::matmul_forward/backward` on it.
Method and commands are in `docs/PROFILE_CUDA.md` (B2.3).

**Decisions:**
- **Not used by the model.** `ops::matmul_*` stay on cuBLAS (D-B2).
  - The tiled ops have the same signatures as the `ops.h` matmul, but live
    in their own namespace and header.
  - `ops.h` is unchanged, and `matmul_tiled.h` is not a contract header.
  - The header and the `.cu` exist only in CUDA builds. The `.cu` is
    compiled by the existing `src/*/*_cuda.cu` rule, so the Makefile is
    unchanged.
- **Own file, not part of `matmul_cuda.cu`.** It is not an `ops.h` family
  (D-B11 covers those), and keeping it apart leaves the model's matmul file
  as it was.
- **Same products as the cuBLAS ops.** The tiled ops make the same three
  GEMMs with the same β, and dbias uses the same `column_sum_accumulate`.
  The timings therefore compare like with like; the only difference is the
  order of each dot product (sequential FMA over ascending k).
- **Benchmark.** `bench_matmul --impl cublas|tiled`, default `cublas`.
  - Tiled rows have `version=cuda_tiled`. The CSV columns are unchanged.
  - Every other build refuses `--impl tiled` with
    `exists only in the CUDA build`.
  - `test_matmul_bench` tests both behaviours.
- **Tests:**
  - The new CUDA-only `test_matmul_tiled_cuda` gives 35 test programs in
    CUDA builds. The CPU build stays at 33.
  - `test_equiv_ops` adds the rows `tiled_matmul_fwd`/`tiled_matmul_bwd`, at
    the matmul tolerance (rel-L2 ≤ 1e-5).

**Status.** Compiled warning-free in the cloud dev container (nvcc 12.0,
compile only) in release, `REAL=double` and `MODE=debug`. `ptxas -v` there
reports 0 spills (float: 115–116 registers; double: 214). The CPU `make test`
passes (33/33). NOT RUN ON A GPU: equivalence, the new test and the GFLOP/s
table wait for the M2000M run.

## 2026-12-03: cluster presets `large`, `huge`, `full` (6, 8 and 10 layers)

**Change.** Three new configs for future cluster runs (Phases C and D):
`configs/large.cfg`, `configs/huge.cfg` and `configs/full.cfg`. They are
not yet used in any evaluation. ROADMAP §2.1 keeps its three locked
presets; these are additions on the user's request, not changes to them.

| Preset | L | C | NH | head size | Tied params | Untied params | Peak lr |
|---|---|---|---|---|---|---|---|
| `large` | 6 | 384 | 12 | 32 | 14,585,856 | 18,425,856 | 5e-4 |
| `huge` | 8 | 512 | 16 | 32 | 30,471,168 | 35,591,168 | 4e-4 |
| `full` | 10 | 640 | 20 | 32 | 55,800,320 | 62,200,320 | 3e-4 |

**Scaling choices:**
- **Width grows with depth**, by 128 per two layers, continuing
  small → base (2L/128d → 4L/256d).
- **Head size stays 32**, as in `small` and `base` (ROADMAP §2.1 chose 32
  for both), so NH = C / 32.
- **Unchanged:** MLP hidden 4C, V = 10,000, T = 256, tied head,
  B = 32 per rank (8,192 tokens per rank per step), and the §2.3 optimizer
  settings.
- **Peak lr** falls with width: 1e-3 (`small`), 6e-4 (`base`), then 5e-4,
  4e-4 and 3e-4. These are untuned starting points.
- **Placeholders:** `max_steps=10000`, `warmup_steps=500`,
  `eval_every=250`, `ckpt_every=500`, as base's header notes for its own
  values. They are to be set for a real run, which depends on the token
  budget and world size.

**Memory** (float, B = 32, T = 256, from `make_act_layout` as printed by
`test_layout`; details in `docs/HANDOFF.md`):
- arena 3,098.3 / 4,650.6 / 6,618.8 MB;
- device totals 3,320.9 / 5,115.6 / 7,470.2 MB (tied).

`huge` and `full` do not fit the 4 GB M2000M at B = 32. The configs keep
B = 32 so that every preset has the same per-rank batch; a smaller GPU uses
`--batch_size`. A change of B or world size changes the global batch, so
the lr may need retuning with it.

**Tests:**
- `test_config` `presets` checks each new file's L, C, NH, T, B and lr.
- `test_layout` checks the exact parameter counts (hand-computed from the
  §2.2 formula, both tied and untied) and the param and activation layout
  structure for the three presets.

**Checked:**
- `make test` passes.
- A 2-step serial run of each preset at B = 2 on `data/p52` (cloud
  container, Xeon @ 2.30GHz):
  - `large`: val at init 9.2733, loss 9.3105 → 8.6106;
  - `huge`: 9.3123, loss 9.2937 → 8.4560;
  - `full`: 9.3724, loss 9.3448 → 8.2316.

  Initial loss is above ln V = 9.2103 by a margin that grows with width;
  the likely cause is wider initial logits under N(0, 0.02) init with a
  tied head (not investigated). No GPU run yet.

## 2026-12-03: B5.1–B5.5 run on the M2000M machine: "CUDA matches serial"

**Machine:**
- GPU: Quadro M2000M (sm_50, 4096 MiB), driver 580.178.04 (CUDA 13.0);
- toolkit: nvcc 12.9 (V12.9.86) with `NVCC_CCBIN=/opt/gcc-14/bin/g++-14`;
- compute-sanitizer 2025.2.1.0;
- host: Intel Core i7-6820HQ @ 2.70GHz.

**Run:** code commit `2d9f89b`, after `make clean`, with
`NVCC_CCBIN=/opt/gcc-14/bin/g++-14 JOBS=8 scripts/b5_check.sh`.
- Every stage passed, `RESULT: PASS`, in 1,549 s in all.
- The report is in `runs/b5/report.txt` and the protocol report in
  `runs/equiv/report.txt` (gitignored).
- CPU suite first, same commit: `make test` 33/33, smoke val 5.7445, final
  params FNV-1a `0d80323551e3bb51` (unchanged).

| Stage | Command | Result | Wall time |
|---|---|---|---|
| B5.1 | `make BACKEND=cuda test` | 35 passed, 0 failed | 225 s |
| B5.2 | `make BACKEND=cuda REAL=double test` | 35 passed, 0 failed (gradcheck PASS) | 271 s |
| B5.3 | `make BACKEND=cuda sanitize` | memcheck 35/35; synccheck and racecheck on `test_equiv_ops` 0 errors, 0 hazards | 446 s |
| B5.4 | `make equiv` (serial vs CUDA) | PASS (table below) | 597 s |
| B5.5 | the CUDA apps | all ran, exit 0 | 10 s |

**B5.1–B5.2 notes:**
- `test_matmul_tiled_cuda` (B2.3) now runs on the GPU and passes.
  - Float: 216 cases, worst rel-L2 3.50e-7 (tolerance 1e-5); repeat
    bit-identical.
  - `test_equiv_ops` tiled rows, float: fwd out 6.39e-7, bwd dinp 5.17e-7,
    dW 3.75e-7, dbias 1.82e-6 (tolerance 1e-5). Double: ≤ 3.78e-15.
  - Its GFLOP/s table (B2.3, `docs/PROFILE_CUDA.md`) is still not measured.
- The other worst errors are unchanged from the B3.1–B4.2 entry. The
  tightest margin is still golden `tiny_untied_x10`: gradient rel-L2
  4.00e-5 against a tolerance of 1e-4.
- CUDA smoke test: val 5.7430 (release float) and 5.7434 (double). Both
  determinism runs are bit-identical (FNV-1a `ad04449c45aa4963` float,
  `378c7e5114568668` double).

**B5.3:** the first GPU run of the B5.3 target. Every run printed a `SUMMARY:
0` line. racecheck ran the capped sweep (`TSLM_EQUIV_WORK_CAP=33554432`) with
cuBLAS's GEMM kernels excluded (`kns=gemm`), as decided in the B5.3 entry.

**B5.4: the ROADMAP §10 protocol, serial (a) vs CUDA (b).** The table as
`scripts/equiv.sh` printed it:

| Preset | Check | Result | Bound |
|---|---|---|---|
| smoke | step-0 loss rel | 8.08e-10 | < 1e-4 |
| smoke | step-0 worst grad rel-L2 | 2.43e-6 (`h0.ln2_g`) | < 1e-3 |
| smoke | 100-step val: a 6.02402437, b 5.99991223 | rel 4.00e-3 | < 0.01 |
| smoke | resume a→b at step 90 (10/10 finite) | val 6.02402437; rel 0 vs a, 4.02e-3 vs b | < 0.01 |
| smoke | resume b→a at step 90 (10/10 finite) | val 5.99991222; rel 4.00e-3 vs a, 1.7e-9 vs b | < 0.01 |
| small | step-0 loss rel | 8.56e-10 | < 1e-4 |
| small | step-0 worst grad rel-L2 | 1.79e-6 (`h0.fc_w`) | < 1e-3 |
| small | 100-step val: a 5.91067939, b 5.91067939 | rel 0 (at the 9 digits logged) | < 0.01 |
| small | resume a→b at step 90 (10/10 finite) | val 5.91067939; rel 0 vs both | < 0.01 |
| small | resume b→a at step 90 (10/10 finite) | val 5.91067939; rel 0 vs both | < 0.01 |

- **The `small` val agreement is real agreement, not a copied run.** I
  checked it because smoke differs by 0.4%.
  - The CUDA run's manifest names the GPU.
  - It ran at 210 ms/step against serial's 3,961 ms.
  - Its log differs from serial's in the last digits: step-100 train loss
    5.98572737 vs 5.98572743, grad norm 1.16775179 vs 1.16775404.
  - The step-90 and step-100 checkpoints differ.
  - The val losses happen to agree to all 9 logged digits.
- **Why smoke drifts and small does not:** smoke peaks at lr 1e-2 (small:
  5e-4), and the CUDA 200-step run's train loss jumps to 9.39 at step 30. Its
  trajectory therefore amplifies the last-bit differences between the
  builds, while small's does not.
- The two builds' arithmetic differs only in the last bits: FMA placement
  (B3.1–B4.2 entry), cuBLAS summation order and the reduction trees.
- **Cross-build checkpoints work both ways** (ROADMAP_CUDA §6.2 item 5).
- **D-B9:** the P5.3 Serial Complete review is still not signed off. These
  are the B5.4 numbers; per D-B9, B5.4 is signed off ("CUDA matches serial")
  only after P5.3. If anything changes the serial build in P5.3, `make equiv`
  must be rerun.

**B5.5 apps** (B5.5 run, and the README commands rerun as written):
- `train_cuda` smoke preset: 200 steps in 1.4–1.6 s, 3.0 ms/step, val
  5.7166. Both runs gave the same value, as D-B3 requires (the serial
  200-step smoke app run: 5.7445).
- `generate`, greedy and sampled (`--temperature 0.8 --top_k 50`), and
  `eval` (10 prompts, `samples_200.txt`).
- `bench --config configs/small.cfg --max_steps 13`: two runs, median
  210.6 and 214.9 ms/step (≈ 38,900 and 38,100 tok/s), peak 1,268 MB. The
  `machine_id` names the GPU and driver.
  - **Full-tile attention.**
  - These are tooling checks, not B6 benchmarks: not ≥ 3 runs, and no CSV
    committed.
- `bin/cuda-double/gradcheck`: PASS, worst rel 1.08e-8 (`h1.ln1_g`).
- The run manifest records the device line.

**README:** CUDA sanitize time and stage list, the CUDA app commands,
`make equiv` serial-vs-CUDA result and time, the GPU command for
`b5_check.sh`, and the Status/Next line.

## 2026-12-03: B2.3 verified on the M2000M machine; tiled GEMM speed recorded

**Machine:**
- GPU: Quadro M2000M (sm_50), driver 580.178.04 (CUDA 13.0);
- toolkit: nvcc 12.9 (V12.9.86) with `NVCC_CCBIN=/opt/gcc-14/bin/g++-14`,
  cuBLAS 12.9.2.10;
- host: Intel Core i7-6820HQ.

The code was at commit `f7bd6e4`; the tiled GEMM is unchanged since
`1907fa8`.

**Correctness** (DoD: equivalence against `ops_ref`). After `make clean`,
`make BACKEND=cuda test` passes 35/35.
- `test_matmul_tiled_cuda`: 216 cases, worst rel-L2 3.50e-7 (tolerance
  1e-5); repeats bit-identical; a bad leading dimension aborts.
- `test_equiv_ops`, worst rel-L2 (tolerance 1e-5), every row repeat
  bit-identical:
  - `tiled_matmul_fwd` out 6.39e-7;
  - `tiled_matmul_bwd` dinp 5.17e-7, dW 3.75e-7, dbias 1.82e-6.
- The double build (B5.2 run, same code): ≤ 3.78e-15.
- Under the sanitizers, B5.3 run, same code:
  - memcheck is clean on `test_matmul_tiled_cuda`;
  - synccheck on `test_equiv_ops` (no exclusion) reports 0 errors.
- **Racecheck gap found.** `make sanitize`'s racecheck exclusion
  (`RACECHECK_EXCLUDE ?= kns=gemm`, B5.3 entry) is a substring match, so it
  also skips the tiled kernel, `gemm_tiled_kernel`. The B5.3 entry
  predates B2.3; its statement that no project kernel has "gemm" in its
  name is no longer true.
  - I checked the tiled kernel directly instead:
    `compute-sanitizer --tool racecheck --racecheck-report all
    --error-exitcode 99 build/release-cuda-serial-float/tests/test_matmul_tiled_cuda`.
  - No exclusion was needed: this test does not call cuBLAS.
  - Result: `RACECHECK SUMMARY: 0 hazards displayed (0 errors, 0
    warnings)`, all 3 tests passed, in 24 s.
  - **Fix (B5.3 follow-up, on the user's request):** `make sanitize` gains a
    fourth stage, racecheck on `test_matmul_tiled_cuda` with no kernel
    excluded and `--racecheck-report all`. It fails on the same conditions
    as stages 2–3.
  - **Rejected alternative: narrowing the exclusion to cuBLAS's kernel
    names.** That would mean listing cuBLAS's internal kernel names, which
    depend on the cuBLAS version and its heuristics. They could not be
    listed here: this nsys is not installed with toolkit 12.9. Stage 3's
    `kns=gemm` is unchanged.
  - **Checks:**
    - **Stand-in sanitizer:** a hazard reported only for the new stage
      fails the target (`FAILED: .../test_matmul_tiled_cuda(racecheck)`);
      with none, the target passes.
    - **Positive control:** with the tiled kernel's second
      `__syncthreads()` removed, the real racecheck reports WAR hazards on
      its shared tiles. The file was then restored and touched.
    - **Real run** (`make BACKEND=cuda sanitize`, M2000M): exit 0; memcheck
      35/35; synccheck clean on `test_equiv_ops`; racecheck 0 hazards on
      both `test_equiv_ops` and `test_matmul_tiled_cuda`.
    - **Duration:** the total wall time of this run was not captured (a
      shell alias broke the timer). It is about 7.8 min: the B5 run's 446 s
      plus the new stage's 24 s, measured on its own above.
- CPU `make test`: 33/33, smoke val 5.7445, FNV-1a `0d80323551e3bb51`.

**ptxas with nvcc 12.9:** float 112–116 registers, double 214–220, 0
spills. This is close to the nvcc 12.0 figures, and the occupancy is
unchanged: 2 blocks/SM in float, 1 in double.

**Speed:** `bench_matmul`, tiled and cuBLAS interleaved, 3 runs each, at
the W-A head shape. The rows are in `bench/matmul_tiled_cuda.csv`, and the
table is in `docs/PROFILE_CUDA.md` (B2.3).
- **Forward:** tiled 29.031 ms (722 GFLOP/s), cuBLAS 19.061 ms
  (1,100 GFLOP/s): **0.66×**.
- **Backward:** tiled 45.597 ms (920 GFLOP/s), cuBLAS 47.219 ms
  (888 GFLOP/s): **1.04×**. Every tiled run beat every cuBLAS run.
  - Which of the two GEMMs gives the gain is not measured (B6.1).
- **No change to D-B2:** the model keeps cuBLAS. Over forward + backward
  the tiled GEMM is slower (74.6 vs 66.3 ms).

## 2026-12-04: B6.4 preparation: machine-tagged bench CSVs and `scripts/speedup.sh`

**Change** (tooling only; no C++ change; the benchmarks themselves are
NOT RUN, since they need the M2000M machine):
- **`scripts/bench.sh` gains `TAG` and `MACHINE_ID`.**
  - `TAG=<machine>` writes `bench/<version>_<tag>_<workload>.csv`.
    Without it the serial re-run on the GPU machine's CPU would have
    appended to the reference Xeon's `bench/serial_W-*.csv`. B6.4 names
    the tagged form.
  - `MACHINE_ID` passes `--machine_id`.
  - The script now also checks `TAG` characters, the run count and the
    presence of `$BIN/bench`.
  - Defaults are unchanged: without `TAG` the file names are as before.
- **New `scripts/speedup.sh <serial_prefix> <cuda_prefix> [W ...]`:**
  - It uses the last 3 rows of each CSV, the newest `bench.sh`
    invocation, and names the files and line numbers in its table.
  - **Refusals (exit 1):**
    - the selected rows differ in version, workload, machine or commit;
    - the serial/CUDA versions are wrong;
    - the workloads differ (ROADMAP §12);
    - the CUDA `machine_id` is not the serial one plus `| <GPU>`, i.e.
      not the same machine (B6.4).
  - **Per side:**
    - the median of the run medians;
    - the spread, as the max deviation from the mean (the definition
      already used for the Xeon CSVs' ±1.2%);
    - the median tok/s.
  - Speedup = serial median ÷ CUDA median. The header states full-tile
    CUDA attention against the serial causal triangle.
  - Exit 2 (table still printed) if a spread exceeds ±3% or a row's
    `git_hash` ends in `-dirty`. Committed numbers must trace to a commit.
- **`docs/RUNS.md`:**
  - the B6.4 procedure for the GPU machine: clean committed checkout; record
    the GPU and CPU-governor state; `scripts/bench.sh` for W-C, W-A and W-B
    with both builds; then `scripts/speedup.sh`;
  - an empty results table.

**Checked here** (cloud Xeon, CPU build):
- `TAG=testcpu OUT_DIR=<scratch> scripts/bench.sh W-C 3` wrote three rows
  to `<scratch>/serial_testcpu_W-C.csv`.
- **Paired with synthetic CUDA rows** (scratch only, never committed: the
  serial rows with version `cuda`, `| FakeGPU` appended and times ÷ 7):
  - the table matched a hand computation (run medians 22.463, 22.950,
    22.452 → median 22.463, spread 1.45%);
  - each refusal case exited 1;
  - the spread and dirty-build cases exited 2.
- The committed `bench/serial_W-A.csv` reproduces its recorded median
  3,623.4 ms and ±1.2% spread through the script.
- `bench.sh` rejects a bad `TAG`, 0 runs, a missing binary and an unknown
  workload.

## 2026-12-04: B6.1 preparation: `nvprof` profile script and per-op attribution

**Tool decision: `nvprof`.** On the M2000M machine (reported by the
teammate):
- `nsys --version` fails: "Nsight Systems 2025.1.3 hasn't been installed with
  CUDA Toolkit 12.9";
- `nvprof --version` works.

Nsight Compute is not used: as far as we know it does not support sm_50,
and that has not been tested. ROADMAP_CUDA §7 names nsys/ncu; for this GPU,
nvprof takes their place. Like gprof, it is a dev-time tool, never called
by `make`, tests or `make dist`.

**Change** (tooling and docs only; no C++ change):
- **`scripts/profile_cuda.sh`:** W-A (`small`, B=32), shortened to 13 steps
  as in the serial profile, run three times:
  1. unprofiled, for the reference median;
  2. `nvprof` summary;
  3. `nvprof --print-gpu-trace --csv --demangling off --normalized-time-unit us`.

  It writes `docs/profile/cuda_W-A_nvprof.txt`: a header (command, git, GPU
  and driver, CPU, nvprof version, bench medians), then the per-op,
  per-family and per-kernel tables, then the nvprof summary verbatim. Work
  files go in `runs/profile_cuda/` (gitignored).
- **`scripts/nvprof_ops.awk`:** the per-op attribution.
  - **Our kernels** by name, with a quote-aware CSV split.
  - **Phase** from launch order on the single stream. Forward starts at
    `embedding_forward_kernel`, backward at `softmax_xent_backward_kernel`.
    A reduction is the loss in the forward and the grad norm after the
    backward.
  - **cuBLAS kernels** by grid z: 1 is matmul, NH is attention (batched
    over heads). This assumes cuBLAS puts the batch in grid z, so it is
    checked: the per-step launch counts must equal 3·(4L+1) = 27 matmul
    GEMMs and 6·B·L = 384 attention GEMMs for W-A. The output prints
    `attribution check: PASS/FAIL`; on FAIL only the per-kernel table is
    valid.
  - **Per-step normalisation** by the step count, checked by exactly one
    `adamw_kernel` launch per step. The 3 warmup steps launch the same
    kernels and so do not change the shares.
- **GPU busy ÷ unprofiled step:** the fraction of the step the GPU is busy.
  W-A makes 411 cuBLAS GEMM calls per step (from the code: 27 matmul, 384
  per-batch-row attention calls) and copies two scalars to the host, so this tells
  whether host overhead matters for B6.2.
- **`docs/PROFILE_CUDA.md`:** a B6.1 section with the method, the commands
  and empty result tables. The op table carries a serial-share column for
  reference.

**Checked here** (no GPU):
- `nvprof_ops.awk` on a synthetic trace in nvprof's CSV layout
  (`==PID==` lines, quoted header, units row, mangled names), following
  the model's launch order for L=1, B=2, NH=4 over 2 steps. Every per-op
  figure matched a hand sum, for example matmul forward 0.250 ms/step over
  5 launches. The attribution check passed.
- **Failure paths:**
  - one attention GEMM moved to z = 1 → check FAIL;
  - an out-of-order row → warning;
  - bad arguments or no header → exit 1.
- **`profile_cuda.sh` end to end** with the CPU `bench` (`BIN=bin`) and a
  stand-in `nvprof` that runs the command and writes the synthetic trace:
  the output file is assembled with every section. Its check reports FAIL,
  as it should, against W-A's expected 27/384.
- **Argument checks:** STEPS ≤ 3, a missing binary and a missing nvprof
  each stop the script.
- **Not verified:** nvprof's real output format on the GPU machine
  (columns are found by header name, so column order does not matter), and
  the grid-z assumption (the PASS/FAIL line checks it).

## 2026-12-04: B6.5 preparation: `max_minutes` wall-clock budget; run procedure

**Change:** a new training config key, `max_minutes` (double, default 0,
meaning no budget), and the B6.5 procedure in `docs/RUNS.md`. The runs
themselves are NOT RUN: they need the M2000M machine.

**Why a config key, not a hand-computed step count:**
- ROADMAP §12 defines the metric as running "each version for a fixed
  number of minutes".
- A step count derived from benchmark medians would not enforce the budget
  if the actual step time drifts (thermal limits, page cache, desktop load).
- With `max_minutes`, the budget is measured during the run itself.
- `max_steps` still sets the lr schedule. The procedure therefore sets each
  build's `max_steps` from its B6.4 W-A median, so both builds complete
  their cosine, and the budget is the hard stop.

**Semantics** (`include/tslm/train.h`):
- After each step the loop compares its own wall time (steps, validations,
  logging and checkpoints so far; not setup or the initial validation) with
  the budget.
- The first step at or over it becomes the last step. That step gets the
  usual final validation, log row and checkpoint, and
  `TrainSummary::stopped_by_time` is set.
- The console prints `time budget of <m> min reached at step k of N`.
- Every step up to the last is computed exactly as without a budget. Only
  the choice of last step depends on the clock.
- A resumed run starts a new budget.

**Contracts:** `log.csv` and the checkpoint format are unchanged. The key
appears in `manifest.txt` like every other config key, and older manifests
load with the default 0.

**Single process only until Phase C:** with several ranks, each would read
its own clock and they could stop at different steps, deadlocking the
gradient allreduce. `train_run` CHECK-fails if `max_minutes > 0` and the
world size is above 1. Phase C can lift this with a broadcast of rank 0's
decision.

**Budget for B6.5:** 30 minutes per build (the ROADMAP_CUDA §7 example),
with validation and checkpoint only at the end. More validations would
cost the slower serial build a larger share of its budget.

**Tests:**
- `test_config` `max_minutes`: default 0, parsed from the CLI, in
  `config_to_text`; −1, inf and NaN rejected.
- `test_checkpoint` `time_budget_stops_early`: a 1e-9-min budget stops a
  20-step tiny run at step 1, with the final validation in `log.csv` and
  `ckpt_1.bin`. That checkpoint is byte-identical to step 1 of a run whose
  60-min budget is never reached; that run goes to step 20 with
  `stopped_by_time` false.
- **Mutation checks**, each restored and `touch`ed:
  - ignoring the budget fails 4 assertions;
  - skipping the final checkpoint fails the `ckpt_1.bin` check.

  The second mutation first passed: running the test binary directly
  reused `ckpt_1.bin` from an earlier run in the same directory. The test
  now deletes its output files first, and the mutation is caught.

**Checked here** (cloud Xeon):
- `make test` 33/33; the CUDA build compiles warning-free.
- `bin/train_serial --config configs/small.cfg --run_name budget_check
  --max_minutes 0.25 --max_steps 100 --eval_every 100 --ckpt_every 0` on
  the full train set:
  - it printed "time budget of 0.25 min reached at step 2 of 100", validated,
    wrote `ckpt_2.bin`, and the manifest has `max_minutes=0.25`;
  - `done:` reported 43.3 s, because the final 20-batch validation runs
    after the budget;
  - the run also printed 56,620 steps per epoch for the full train set.

**`docs/RUNS.md` B6.5 procedure:**
1. the fixed-budget serial and CUDA `small` runs, with the `max_steps`
   formula;
2. the one-epoch CUDA `small` run, plus optional `base`;
3. `eval` and two-rater scoring as `cuda-small-step56620`.

Each has an empty results table. The full-data runs use the full
`data/vocab_map.txt`, not the P5.2 subset's.

## 2026-12-04: B6.3 (optional) causal-tile attention, `bench_attention`

**Change.**
- **Code:** a bespoke batched GEMM with causal modes, and
  `causal::attention_forward/backward` on it, in
  `src/ops/attention_causal_cuda.cu`, declared in
  `include/tslm/attention_causal.h` (namespace `tslm::causal`). Method and
  GPU commands are in `docs/PROFILE_CUDA.md` (B6.3).
- **Benchmark:** a new dev tool `bench_attention`
  (`apps/bench_attention.cpp`, `include/tslm/attention_bench.h`,
  `src/train/attention_bench.cpp`), in every build.

**Decisions:**
- **Not used by the model (D-B2).** As with the B2.3 tiled matmul:
  - the model's attention stays on cuBLAS full-tile;
  - `ops.h` is unchanged, and `attention_causal.h` is not a contract header;
  - the `.cu` exists only in CUDA builds, compiled by the existing
    `src/*/*_cuda.cu` rule.
- **Shared softmax kernels.** The two masked-softmax row kernels stay in
  `attention_cuda.cu`. Two launchers, `ops::detail::causal_softmax` and
  `causal_softmax_backward`, declared in the internal
  `src/ops/attention_softmax.cuh`, let both versions run the same kernels.
  - `ops::attention_*` behave exactly as before; only the launch moved into
    the launchers.
  - A timing difference between the versions is therefore the GEMMs alone.
- **What makes skipping safe.** Both row kernels read row t only at
  t2 ≤ t and write exact zeros above the diagonal. Hence:
  - an `att` or `datt` tile that `OUT_LOWER` never writes is never read and
    ends up 0;
  - `att` and `dpre` are exactly 0 above the diagonal, so the terms the
    `K_LE_ROW` and `K_GE_ROW` modes skip are exact zeros.
- **Exactness.** The `K_*` modes give the bits of `Mode::NONE`, because
  adding an exact 0 by FMA leaves the accumulator unchanged (an exactly zero
  sum could differ only in its sign). Against cuBLAS, only the summation
  order differs, so the tolerance is the attention one (rel-L2 ≤ 1e-5), not
  a looser one.
- **One launch over all heads.** Grid z = B·NH, with per-operand batch and
  head strides, where the cuBLAS version makes one call per batch row.
- **Tiles:** 64 rows; 32 or 64 columns (32 when N ≤ 32, i.e. the T × hs
  products at hs = 32); k-step 16; 256 threads, each with 4 × (BN/16)
  register accumulators in ascending-k FMA order (D-B3); rows padded by 2.
  These are chosen for simplicity and correctness, not tuned.
- **Benchmark.** `bench_attention --impl cublas|causal`, default `cublas`.
  - Times `attention_forward` and `attention_backward` at one shape: one
    W-A layer by default.
  - Writes its own CSV (`version,device,machine_id,git_hash,B,T,C,NH,
    warmup,reps,fwd_median_ms,bwd_median_ms`). Causal rows have
    `version=cuda_causal`.
  - Every other build refuses `--impl causal` with
    `exists only in the CUDA build`.
- **Tests:**
  - The new CUDA-only `test_attention_causal_cuda` and the new
    `test_attention_bench` (every build) give 37 test programs in CUDA
    builds and 34 in the CPU build (182 test cases).
  - `test_equiv_ops`: the attention sweeps became templates over the op, and
    the CUDA build adds the rows `causal_attention_forward` and
    `causal_attention_backward`. The existing `attention_forward` and
    `attention_backward` rows are unchanged.
  - `make sanitize` stage 4 now racechecks `test_attention_causal_cuda` as
    well as `test_matmul_tiled_cuda`, with no kernel excluded.

**Status.**
- **Built and checked here** (cloud dev container, nvcc 12.0, compile only):
  - all three CUDA configurations (release, `REAL=double`, `MODE=debug`)
    and every test binary compile warning-free;
  - `ptxas -v` reports 0 spills (float: 39–61 registers; double: up to 120);
  - `make test` passes 34/34, and `test_attention_bench` is clean under
    `MODE=debug` (ASan/UBSan).
- **Host simulation of the kernel's indexing:** a throwaway program
  (scratchpad, not committed) transcribed the kernel's load, store, compute
  and skip logic per barrier phase. It checked 768 problems against a
  direct triple loop (every mode and transpose, T up to 256, hs up to 100):
  - every shared-tile element is written exactly once per k-step;
  - no padding or skipped element changed;
  - 767 of the 768 problems were within rel-L2 1e-5. The other is a
    single-element sum of 100 terms at rel 1.5e-5: float rounding against
    a double reference, not an indexing error.
- **NOT RUN ON A GPU:** equivalence, the new test, sanitize and the timings
  wait for the M2000M run.

## 2026-12-04: B7.1 device-pointer readiness of `comm.h`; Phase D stages through host memory

**What was checked.** A new test, `tests/test_comm_device.cpp` (every
build), defines the `comm.h` functions itself: a fake 1-rank comm that
records every call. Because it defines every `comm_*` symbol, the linker
never takes `comm_serial.o` from `libtslm.a`, and the library's own
`train_step`, `train_run` and `run_bench` call the fake. It checks:
- `train_step` makes one `comm_allreduce_avg` per step, on `model->grads`
  with `num_params_padded` elements:
  - after backward (the grads are non-zero) and before AdamW (the params
    are unchanged);
  - followed by one `comm_allreduce_sum_double` on a host `double`.
- `train_run` and `run_bench` make one `comm_broadcast` from root 0, before
  the first step, of `num_params_padded` elements equal to the seed's
  initial weights; `train_run` then makes one allreduce per step.
- **Device memory:** in the CUDA build `cudaPointerGetAttributes` must report
  `cudaMemoryTypeDevice` for the grads and params pointers, and host memory
  for the loss pointer. In CPU builds the backend's device memory is host
  memory, so the pointer identity and contents checks carry the test.
- **The staging path itself,** in miniature (see the decision below):
  - five steps through the fake's host-staging mode (`copy_d2h`, the
    1-rank reduction, `copy_h2d`) give bit-identical params and losses to
    five steps with no staging;
  - one staging buffer serves the broadcast and every allreduce;
  - a mode that halves the buffer (a phantom zero-gradient second rank)
    makes the step's pre-clip grad norm exactly half, so clip and AdamW
    read what the collective wrote.

**Mutation checks** (each restored and `touch`ed):
- moving the allreduce after `adamw_update` in `train_step` fails 3
  assertions in 2 tests;
- broadcasting `num_params_padded - 1` elements in `run_bench` aborts the
  test at the fake's staging-size check.

**Decision: Phase D uses host staging by default, not CUDA-aware MPI.**
`comm_mpi.cpp`, under `BACKEND=cuda`, runs `copy_d2h` → `MPI_Allreduce`
(`MPI_IN_PLACE`, sum, then ÷ world size) → `copy_h2d`, through one host
buffer of `num_params_padded` reals allocated at the first collective
(ROADMAP_CUDA §9 item 2). Reasons:
- **Portability:** it works with any OpenMPI build. Whether the cluster's
  OpenMPI was built with CUDA support is not known yet.
- **Testable now:** the serial build exercises the same calls on device
  buffers (above), so Phase D only adds the MPI call between the copies.
- **One path for both MPI phases:** Phase C (`BACKEND=cpu`) calls MPI on
  host buffers directly, and Phase D adds only the two copies around it.
- **Cost (an estimate, not measured):** two copies of the gradient buffer
  per step. For `small` (1,709,568 params, about 6.8 MB) that is about
  14 MB per step. At several GB/s over PCIe that is a few ms, against the
  measured 210 ms CUDA `small` step on the M2000M (B5). Phase D must
  measure it: it is part of `comm_ms` in `bench`.
- **CUDA-aware MPI stays an optional switch.** Adopt it only after
  `ompi_info` and `MPIX_Query_cuda_support()` confirm support on the
  cluster and a §12 benchmark shows it faster.

**Not changed:**
- `comm.h`, `backend.h` and every other contract header. Pinned host memory
  for the staging buffer would need a `backend.h` addition; it is proposed
  in `docs/HANDOFF.md` for Phase D only if the copies measure as
  significant.
- No MPI code was written (Phase C/D scope).

**Build:** in CUDA builds the Makefile adds `-I$(CUDA_HOME)/include` to
`test_comm_device.o` only, for `cuda_runtime_api.h`; its link already has
`-lcudart`.

**Status.**
- `make test` passes 35/35 programs (186 cases), and `make test REAL=double`
  passes 35/35.
- `test_comm_device` is clean under `MODE=debug` (ASan/UBSan).
- The CUDA builds (release, `REAL=double`, `MODE=debug`; 38 test programs)
  compile warning-free here (nvcc 12.0, compile only).
- NOT RUN ON A GPU: the `cudaMemoryTypeDevice` checks run only on the
  M2000M.

HANDOFF has the Phase D notes.

## 2026-12-03: P5.3 Serial Complete gate signed off (ROADMAP §14)

Reviewed on the M2000M machine (Intel i7-6820HQ, 8 threads, 15 GB, Fedora,
g++ 16.2.1). Every box in ROADMAP §14 holds, so **Phase A is complete**.
Under D-B9 the B5.4 result ("CUDA matches serial", entry above) now counts.

**Clean-clone run.** On this machine, a fresh `git clone` of
`claude/wizardly-einstein-0ilutz` at `ec59a90` ran every serial README
command in README order: 43 commands, all exit 0, 73 min, 0 compiler
warnings.
- The 2.7 h `small` run and its `--resume` were each stopped once they had
  shown they work: the first at `ckpt_250.bin`, the resume at step 260.
- `make clean` ran last.
- The CUDA README commands were not rerun in the clone. They were run on
  this machine in B0–B5 and B2.3 (entries above).

| §14 box | Evidence |
|---|---|
| `make test` green incl. gradcheck, golden fwd/bwd/AdamW, determinism, resume, causality, param counts | Clone: `make test` 33/33 (smoke val 5.7445, params FNV-1a `0d80323551e3bb51`). `make debug` 33/33 (ASan/UBSan). `make test REAL=double` 33/33 (smoke val 5.7434). `bin/release-double/gradcheck` PASS, tied and `--tie_embeddings 0`. Golden tiny loss rel err 8.43e-09 (float), 0 (double). `make equiv EQUIV_B=cpu` PASS, every error 0. `B5_BACKEND=cpu … b5_check.sh` PASS |
| `smoke` and `small` runs complete; curves plotted; no NaNs | Clone smoke run: 200 steps, train 6.1013, val 5.6889, matching the P4.5 value. `small` (P5.2, run on this machine): `runs/small_p52/log.csv` is byte-identical to `docs/runs/small_p52/log.csv`: 241 rows, 0 non-finite values, final val 2.64546051 at step 2400. `ckpt_latest` == `ckpt_2400`. `docs/runs/small_p52/curves.svg` is committed, and `plot_log.py` ran in the clone |
| `generate` gives grammatical continuations from `small` | Greedy (`--max_new 80`, `--vocab_map data/p52/vocab_map.txt`) is byte-identical on repeat and to the RUNS.md P6.1 text ("Once upon a time, there was a little girl named Lily. She loved to play outside in the park…"). Sampled seeds 1–3 (T 0.8, top-k 50) are grammatical TinyStories prose with weak long-range consistency |
| Prompt evaluation scored, in `eval/scores.csv` | `bin/eval` regenerates `samples_2400.txt` byte-identical to the scored file. `eval/scores.csv` holds 20 `serial-small-2400` rows (10 per rater). P6.3 pilot: 30/30 pairs within ±1 |
| W-A, W-C benchmark CSVs with machine spec | `bench/serial_W-A.csv` and `bench/serial_W-C.csv` (3 rows each, `machine_id` cloud Xeon @ 2.30GHz, 4 cores, 16 GB) and their manifests (g++ 13.3.0, flags, prewarm). `scripts/bench.sh W-A`/`W-C` also ran in the clone (output to gitignored `runs/`; not recorded) |
| `ops.h`, `backend.h`, `comm.h` frozen; `HANDOFF.md` written | `ops.h` was last changed in P4.1, `comm.h` in P0.3 and `layout.h` in P3.5. `backend.h` changed once since, in D-B8 (`eba5da5`), through the contract-change process. `docs/HANDOFF.md` exists (P7.4) |
| Checkpoint and `log.csv` formats frozen | `LOG_CSV_HEADER` (`src/common/logging.cpp`) equals ROADMAP §9. `logging.cpp`, `checkpoint.h` and `checkpoint.cpp` are unchanged since P4.3 (`bbfedd8`). Resume works across builds (B5.4) |
| `THIRD_PARTY.md` complete; no Python outside `dev_only/`; `make dist` purity check | 0 tracked `.py`, `.ipynb` or `requirements*.txt` files outside `dev_only/`. Clone: `make dist` passed both purity checks and wrote `dist/tslm.tar.gz`. **Fixed in this review:** PyTorch 2.5.1 (`dev_only/gen_golden.py`, pinned in `dev_only/requirements.txt`) was missing from `THIRD_PARTY.md`, so it now has a row |
| README current, run from a clean clone; Status says Phase A complete | The clean-clone run above covers every serial command. The Status line now reads "Phase A is complete", and the P5.3 "Pending" item is removed |

**Notes.**
- The timings in the README (for example "smoke in about 5 s") are from
  the cloud Xeon. On this i7 the clone took 8 s for smoke and 73 min for
  the whole run. No README number was changed.
- The W-A/W-C CSVs name the cloud Xeon, as §14 requires. A same-machine
  serial baseline for the CUDA speedups is B6.4's job.

## 2026-12-03: B6.4 serial vs CUDA benchmarks on the M2000M machine

**Machine:** one laptop.
- CPU: i7-6820HQ @ 2.70GHz, 8 threads, 15 GB. g++ 16.2.1;
  `intel_pstate` `powersave` (dynamic), turbo on, AC power.
- GPU: Quadro M2000M (sm_50), driver 580.178.04 (CUDA 13.0), nvcc 12.9.86,
  CUDA runtime 12.9.

**Procedure:** exactly the `docs/RUNS.md` B6.4 commands.
- Clean checkout `e20ad74`; `make clean`, then both builds, 0 warnings.
- For each of W-C, W-A and W-B: `VERSION=cuda BIN=bin/cuda-float
  scripts/bench.sh`, then `TAG=i7-6820HQ scripts/bench.sh`, 3 runs each.
- The GPU was idle (P8, 47 °C) before. Wall time 23 min.

**Result** (`scripts/speedup.sh bench/serial_i7-6820HQ bench/cuda W-A W-B
W-C`, exit 0). Every spread is within ±3% and every row comes from
`e20ad74bbe22` without `-dirty`. CUDA attention is full-tile; serial is the
causal triangle.

| Workload | Serial median ms (spread) | CUDA median ms (spread) | Speedup |
|---|---|---|---|
| W-A | 3987.2 (±1.3%) | 210.5 (±0.0%) | 18.9× |
| W-B | 11463.0 (±0.4%) | 496.4 (±0.1%) | 23.1× |
| W-C | 27.7 (±1.0%) | 2.9 (±0.2%) | 9.4× |

**Notes.**
- **Consistent with earlier runs:**
  - The serial W-A median (3,987 ms) agrees with the P5.2 log's 3.95 s/step
    on this machine.
  - The CUDA W-A median (210.5 ms) agrees with the B5.5 tooling check's
    210 ms/step.
- **Not comparable with the Xeon:** the i7's serial W-A is 10% slower than
  the reference Xeon's 3,623 ms (`bench/serial_W-A.csv`). The two are
  different machines, and B6.4 speedups use only the i7 rows.
- **W-C is launch- and latency-bound:** B=4, T=32, 2.9 ms per step. Its
  9.4× says little about kernel throughput.
- **Peak MB columns differ in kind:** serial is `ru_maxrss`, CUDA is
  `dev_peak_bytes()` (`src/train/bench.cpp`).
- The CSVs and their manifests (12 files) are committed.

## 2026-12-03: B6.1 W-A profile on the M2000M; cuBLAS attribution by launch order

**Run:** `scripts/profile_cuda.sh` on the M2000M machine.
- GPU: Quadro M2000M, driver 580.178.04, nvprof 12.9.79. CPU: i7-6820HQ.
- `bin/cuda-float` was rebuilt from scratch at `f9914ea`, nvcc 12.9.86,
  0 warnings.
- The output, `docs/profile/cuda_W-A_nvprof.txt`, is committed. The
  analysis is in `docs/PROFILE_CUDA.md` (B6.1).

**The prepared attribution failed on the GPU** (first run, same binary):
- **Grid z:** cuBLAS's unbatched SGEMM kernels also use grid z (3, 4, 16,
  32, 64 for W-A's shapes), so "z = 1 is matmul, z = NH is attention" was
  wrong. Per step it counted 3 launches with z = 1 (27 expected) and 386
  with z = 4 (384 expected). The script's own check said FAIL, and 63.0 ms
  per step was left "unattributed".
- **AdamW:** the step check expected one `adamw_kernel` launch per step.
  `src/optim/optim.cpp` launches it once per parameter tensor, 28 per step
  for W-A, so it reported MISMATCH.

**Fix** (`scripts/nvprof_ops.awk`, `scripts/profile_cuda.sh`; tooling only,
no C++ change):
- **Attribution by launch order** (`src/ops/attention_cuda.cu`):
  - The B cuBLAS launches directly before and after `causal_softmax_kernel`,
    and the 2B before and after `causal_softmax_backward_kernel`, are
    attention.
  - Every other cuBLAS launch is a matmul GEMM.
  - A short or interrupted window counts as a violation.
  - The 27/384 count check stays, with 0 violations now also required.
- **AdamW:** expected launches = 12L + 4 per step (+1 untied), from
  `src/model/layout.cpp`. `profile_cuda.sh` derives it from the config and
  also passes B.
- **Checks:**
  - On the real trace: PASS (27.00 / 384.00, 0 violations; AdamW 28 per
    step). The cuBLAS total is unchanged by the re-split: 114.53 ms per step
    before and after.
  - **Failure paths, on edited copies of the real trace:**
    - one attention GEMM removed → FAIL, 1 violation;
    - a memset inserted after a softmax kernel → FAIL, 1 violation;
    - a wrong AdamW count → MISMATCH;
    - missing `-v batch`/`exp_adamw` → exit 1.
  - **Not rerun:** the B6.1-preparation synthetic trace. It is not in the
    repo.

**Result** (unprofiled median 210.730 ms; GPU busy 213.155 ms per step):

| Family | Share of GPU time |
|---|---|
| matmul | 44.6% (cuBLAS 90.257 ms) |
| softmax_xent | 28.2% (`softmax_xent_forward` alone 45.318 ms, 21.3%) |
| attention | 15.2% |
| everything else | under 4% each |

- The GPU is busy for the whole step, so host launch overhead is not a
  B6.2 target.
- **B6.2 candidates, in order:**
  1. `softmax_xent_forward`: about 2× the estimated bandwidth bound;
     FP64 sum/divide suspected, not measured.
  2. the attention GEMM call batching;
  3. the memsets;
  4. LayerNorm;
  5. `embedding_dwte`.

## 2026-12-03: B6.3 verified on the M2000M machine; causal-tile attention timed

**Machine:**
- GPU: Quadro M2000M (sm_50), driver 580.178.04 (CUDA 13.0).
- Toolkit: nvcc 12.9.86 (host compiler g++ 14).
- CPU: i7-6820HQ.

**Build:** clean checkout `e1e6186`. CUDA float and double were rebuilt
from scratch, 0 warnings.

**Correctness** (this closes the B6.3 entry's NOT RUN items):
- **Test suites:** `make BACKEND=cuda test` 38/38 (243 s);
  `make BACKEND=cuda REAL=double test` 38/38 (295 s).
- **`test_equiv_ops` causal rows**, worst rel-L2 over 16 cases (tolerance
  1e-5):
  - float: forward out 2.02e-07, att 1.78e-07; backward dQ 2.72e-07,
    dK 4.62e-07, dV 2.71e-07;
  - double: up to 8.64e-16;
  - att above the diagonal exactly 0, repeat bit-identical.
- **`test_attention_causal_cuda`** 5/5 in both builds:
  - `gemm_none_vs_host`: 64 cases, worst 1.831e-07;
  - 72 mode comparisons;
  - op-level causality, repeat bit-identity and argument aborts also pass.
- **`make BACKEND=cuda sanitize`** passed (540 s):
  - memcheck 38/38;
  - synccheck and racecheck on `test_equiv_ops` clean;
  - stage 4 racecheck, no kernel excluded: 0 hazards on
    `test_matmul_tiled_cuda` and `test_attention_causal_cuda`.
- **ptxas, nvcc 12.9:**
  - float 39–64 registers, double 60–120;
  - 0 spills in all 32 instantiations;
  - close to the nvcc 12.0 figures (39–61 / up to 120).

**Timing** (`bench/attention_cuda.csv`, 12 rows: 3 interleaved runs of
`bench_attention` with each `--impl` at each shape; median of the 3 runs,
spreads within ±1.1%):

| Shape | Op | cuBLAS full-tile ms | Causal-tile ms | Causal / full-tile speedup |
|---|---|---|---|---|
| W-A layer | forward | 6.461 | 4.390 | 1.47× |
| W-A layer | backward | 9.828 | 4.545 | 2.16× |
| base layer | forward | 12.000 | 8.704 | 1.38× |
| base layer | backward | 16.998 | 8.955 | 1.90× |

- Both columns include the shared softmax row kernels.
- The cuBLAS figures agree with the B6.1 profile: 6.48 / 9.71 ms per W-A
  layer.

**Not changed:**
- **D-B2 stands; the model keeps cuBLAS attention.** Over a W-A step, the
  measured gain would be about 2 × (2.07 + 5.28) = 14.7 ms of 210.7 ms
  (about 7%). That estimate comes from the per-layer table and was not
  measured in the training step.
- Adopting the causal-tile attention in the model would be a team decision
  (a D-B2/D-B5 change), so it is not part of B6.3.
- **Process note:** the first bench attempt failed because `make test`
  builds only the tests and not `bench_attention`. I built the apps with
  `make BACKEND=cuda` on the same clean tree, then reran the bench.

## 2026-12-03: B6.2 kernel optimizations on the M2000M: double divides removed

**Machine:** Quadro M2000M (sm_50), driver 580.178.04, nvcc 12.9.86;
CPU i7-6820HQ. Each candidate was measured on its own with
`scripts/profile_cuda.sh` (full table in `docs/PROFILE_CUDA.md`, B6.2).

**Kept:**
- **`softmax_xent_forward`** (`src/ops/softmax_xent_cuda.cu`):
  - The per-element double divide `real_t(double(e)/S)` becomes
    `e · real_t(1/S)`: the reciprocal once per row in double, then one
    rounded `real_t` multiply.
  - Pass 3 recomputes `exp(l − m)` instead of storing `e` in `probs` in
    pass 2.
  - Result: 45.478 → 19.006 ms per W-A step.
- **Attention forward softmax row kernel** (`src/ops/attention_cuda.cu`,
  shared with the B6.3 causal path): the same reciprocal change.
  5.834 → 2.660 ms per step.
- **W-A step:** 210.520 → 182.045 ms median (−13.5%), from the committed
  `bench/cuda_W-A.csv` (B6.4, `e20ad74`) and `bench/cuda_post-b62_W-A.csv`
  (`08b71fe`). (Corrected 2026-12-04: this entry first quoted bench runs
  whose CSVs were not committed; see the correction entry below.)

**Numerics decision:**
- probs and att now take two roundings (`real_t(1/S)`, then the product)
  instead of serial's one. They are within about 1 ulp of serial, not
  bit-identical.
- This is allowed by the HANDOFF tolerances (probs 1e-6, att 1e-5);
  measured: probs 4.25e-08, att 1.79e-07.
- The loss is unchanged: it still uses the double S.
- Determinism (D-B3) is unchanged: fixed reduction order, no atomics.
- No fast-math intrinsics (D-B4): `__fmul_rn` is a correctly rounded
  multiply.
- Serial is not touched.

**Rejected (measured, no gain, reverted):**
- row-structured `softmax_xent_backward` (14.759 → 15.035 ms);
- incremental-column `bias_add` (2.915 → 3.000 ms).

Their 64-bit `/` and `%` are not the bottleneck.

**Verified on the final code:**
- `make BACKEND=cuda test` 38/38 in float and `REAL=double`, 0 warnings;
- `make BACKEND=cuda sanitize` passed;
- `make equiv` PASS: smoke 100-step val rel 3.36e-03 (B5: 4.00e-03),
  small 1.69e-09, both cross-build resumes;
- `make test` (CPU) 35/35.

**Consequences:**
- **Speedups:** the B6.4 CSVs and speedup table are the pre-B6.2 record
  (CUDA W-A 210.5 ms). Re-running `scripts/bench.sh` for the CUDA build
  would give the post-B6.2 speedup; that is not done here.
- **Still open:** LayerNorm (double row statistics by design),
  `embedding_dwte` (bit-exact serial order, needs grouped positions) and
  the memsets.

## 2026-12-03: B6.4 CUDA side re-run after B6.2 (kept separately)

**What:** the CUDA benchmarks W-C, W-A, W-B re-run at clean `08b71fe` (after
the B6.2 softmax changes) on the M2000M machine.
- Build: CUDA float from scratch, 0 warnings.
- Hardware: Quadro M2000M, driver 580.178.04, nvcc 12.9.86; i7-6820HQ.

**Kept separately, nothing overwritten:**
- **New rows:** `TAG=post-b62` writes `bench/cuda_post-b62_W-*.csv` and
  their manifests.
- **The B6.4 record stays as committed:**
  - `bench/cuda_W-*.csv` and `bench/serial_i7-6820HQ_W-*.csv`;
  - the B6.4 table in `docs/RUNS.md` (W-A 18.9×, W-B 23.1×, W-C 9.4×).
- **Post-B6.2 results:** a new subsection in `docs/RUNS.md` below the B6.4
  results.

**Serial rows reused:** the B6.4 serial rows at `e20ad74`, not rerun.
- `git diff e20ad74 08b71fe` over `src include apps Makefile configs
  scripts/bench.sh` touches only `src/ops/softmax_xent_cuda.cu` and
  `src/ops/attention_cuda.cu`, which are CUDA-only.
- `scripts/speedup.sh` requires one commit within each file, not across the
  pair; its table names both commits.

**Result** (`scripts/speedup.sh bench/serial_i7-6820HQ bench/cuda_post-b62`,
exit 0, spreads within ±3%):

| Workload | CUDA median | Speedup now | B6.4 speedup |
|---|---|---|---|
| W-A | 182.0 ms | 21.9× | 18.9× |
| W-B | 458.6 ms | 25.0× | 23.1× |
| W-C | 2.5 ms | 11.2× | 9.4× |

**Condition difference:**
- The CPU governor read `performance`, where B6.4 recorded `powersave`.
  It was not changed in this session.
- It applies only to the CUDA rows' host side.
- W-A and W-B are GPU-bound (B6.1). W-C may be more sensitive to it.

## 2026-12-04: correction: B6.2 W-A step times cite committed CSVs; serial re-run on `performance` pending

**Correction.** The B6.2 entry and `docs/PROFILE_CUDA.md` quoted W-A step
times of 212.052 → 181.376 ms (−14.5%) and tokens/s of 38,632 → 45,166.
Those came from bench runs whose CSVs were never committed, which CLAUDE.md
§7 does not allow ("Never quote a number that is not in a committed CSV").
They are replaced by the committed figures:
- before: `bench/cuda_W-A.csv` (B6.4, clean `e20ad74`), median 210.520 ms,
  38,913 tok/s;
- after: `bench/cuda_post-b62_W-A.csv` (clean `08b71fe`), median 182.045 ms,
  45,000 tok/s;
- change: −13.5% (1.16×).

Only the B6.2 diff (`src/ops/softmax_xent_cuda.cu`,
`src/ops/attention_cuda.cu`) separates the two commits. The two sets of rows
ran on different days with different CPU governors (`powersave`, then
`performance`); W-A is GPU-bound (B6.1), so this should matter little, but
it was not measured. The per-op nvprof figures of B6.2 (45.478 → 19.006 ms,
5.834 → 2.660 ms) are unchanged: they are in the committed profiles under
`docs/profile/`. The 08b71fe commit message keeps the old figures; history
is not rewritten.

Edited: the B6.2 entry above, `docs/PROFILE_CUDA.md` (B6.2), and one line of
`docs/RUNS.md` (post-B6.2 re-run).

**Pending, for completeness: serial rows on `performance`.** The post-B6.2
speedups (21.9×, 25.0×, 11.2×) pair CUDA rows run under `performance` with
the B6.4 serial rows run under `powersave`. The serial workloads W-A, W-B
and W-C are to be re-run on the same laptop with the governor set to
`performance`, as a separate entry (`TAG=i7-6820HQ-performance`). The
existing CSVs and speedup tables stay unchanged. Procedure:
`docs/RUNS.md`, "Pending: serial re-run with the CPU governor on
`performance`". Status: NOT RUN.

## 2026-12-04: HANDOFF tolerances marked final; stub helper removed; B7.1 GPU check still pending

**B7.1 on the GPU: PENDING (NOT RUN ON A GPU).** This entry first claimed
that B7.1's device-pointer checks had passed on the GPU, inferred from the
later 38/38 CUDA suite runs of B6.3 and B6.2 at commits after B7.1. That
was an inference, not a recorded run of the check, and the team does not
accept it: no output shows `test_comm_device`'s `cudaMemoryTypeDevice`
checks passing on the M2000M. The claim is withdrawn (same day). B7.1 stays
open until a GPU run of `test_comm_device` (for example
`make BACKEND=cuda test`, with that program's output shown) is recorded
here.

**HANDOFF tolerances.** `docs/HANDOFF.md` ("How CUDA is checked") still
called the per-op tolerances "PROPOSED … pending GPU measurement". They
were confirmed unchanged on the GPU in the B1.1–B1.4, B2.1–B2.2 and
B3.1–B4.2 verification entries (every `test_equiv_ops` row measured), and
B6.2's re-measured softmax values still meet them. The paragraph now calls
them final and cites those entries. No tolerance value changed.

**Stub helper removed.** `src/ops/cuda_common.cuh` still defined
`not_implemented` and `TSLM_CUDA_NOT_IMPLEMENTED`, used by the B0.2
per-family stubs; its comment said "Removed with the last stub". No call
site remained (grep over `src`, `tests`, `include`). Both are removed, with
the file's header comment updated.
- Checked in the cloud container (no GPU; nvcc 12.0, not the pinned 12.9):
  `make BACKEND=cuda` and `make BACKEND=cuda REAL=double` from scratch, plus
  all 38 CUDA test programs compiled, exit 0, 0 warnings.
- NOT RUN ON A GPU. The change deletes unused code only, so behaviour
  cannot change; the next GPU suite run (B6.5 session or the gate sign-off)
  confirms it.

**Estimates for the open B6.2 candidates** (embedding backward, LayerNorm,
memsets, and causal-tile attention for comparison) are in
`docs/PROFILE_CUDA.md`, B6.2, labelled as estimates. Not measured.

## 2026-12-04: Phase M carries two CUDA speedups: token-grouped `embedding_backward` and a causal-tile attention build option

**Decision (team, 2026-12-04).** Of the open B6.2 candidates
(`docs/PROFILE_CUDA.md`, "Estimated gains of the open candidates"), two are
implemented in Phase M, before the cluster runs, so the cluster measures the
faster CUDA build:
- **D-M16, task M3.5:** a bit-exact `embedding_backward` that groups
  positions by token, replacing the column-owner `dwte` kernel (4.48 ms per
  W-A step in `docs/profile/cuda_W-A_nvprof_b62_after.txt`). It applies to
  every CUDA build.
- **D-M17, task M3.6:** the B6.3 causal-tile attention as a compile-time
  option, `ATTENTION=cublas|causal` (default `cublas`).

The details and rules are in `ROADMAP_MPI.md` §3 ("CUDA speedups carried
into Phase M") and tasks M3.5–M3.6.

**Not pursued:** LayerNorm (an estimated 1–3 ms per W-A step under the
double-statistics rule) and removing the `d_logits` memset (≈ 5.6 ms, but it
needs an `ops.h` change).

**Expected gains: ESTIMATES, not measured.** From the post-B6.2 profile and
the committed `bench/attention_cuda.csv` (measured before B6.2). One epoch is
56,620 steps; at the committed post-B6.2 medians that is 2.86 h for `small`
and 7.21 h for `base` (step time only).

| Change | `small` | `base` |
|---|---|---|
| `embedding_backward` (D-M16) | ≈ 4 ms/step, ≈ 3.7 min per epoch | ≈ 4 ms/step (not profiled for W-B), ≈ 3.7 min |
| causal-tile attention (D-M17) | ≈ 14.7 ms/step, ≈ 13.8 min per epoch | ≈ 45.4 ms/step, ≈ 43 min per epoch |

Both are re-measured in M3.5/M3.6 on the M2000M (B6.2 procedure: nvprof
before and after, committed bench CSVs) and on the cluster GPU in M5.4.

**Constraints kept:**
- **D-B2:** cuBLAS stays the default attention. The bespoke products are
  allowed by CLAUDE.md §1.6 (written for this project); making `causal` the
  default for the cluster runs is team question T-M5, decided from the M5.4
  measurements of both modes.
- **D-B3:** both stay deterministic. `embedding_backward` stays bit-exact vs
  serial (HANDOFF); its grouping is integer-only and stable, with no
  floating-point atomics.
- **CLAUDE.md §4.12:** no allocation in ops. The grouping scratch is created
  once in `dev_init` with fixed caps (CHECK failure beyond them), reached
  through `cuda_internal.h`, not a contract header.
- **CLAUDE.md §4.15 (one suite for every build):** the whole CUDA suite,
  the double build, `sanitize` and `make equiv` must pass in both attention
  modes.
- **Phase B results unchanged:** B6.1–B6.5 stay as recorded, on the kernels
  they measured. New bench rows go under new tags.
- **No contract change:** `ops.h` signatures and semantics, layouts and
  formats are untouched.

**Also (B6.5 procedure):** `docs/RUNS.md` now takes the CUDA budget-run
`max_steps` from `bench/cuda_post-b62_W-A.csv` (182.045 ms, G = 9,591), the
CSV that matches the kernels being run; it previously named the pre-B6.2
`bench/cuda_W-A.csv`. The user reports that the CUDA fixed-budget run used
G = 9,591 and ran for the full 30-minute budget. Its results are to be
recorded in `docs/RUNS.md` with its log.

## 2026-12-04: CLAUDE.md updated for Phase M

**Change.** Every proposal in `docs/CLAUDE_MD_PROPOSED_CHANGES.md` was
applied to `CLAUDE.md`, as approved by the user:
- header: the current phase is Phase M (`ROADMAP_MPI.md`); Phase B is
  implemented with its pending items in `ROADMAP_CUDA.md` §12;
- §1: new rule 7 (MPI rules: OpenMPI only, `<mpi.h>` only in
  `comm_mpi.cpp`, synchronous data parallelism, host staging, cluster
  specifics only in `scripts/slurm/`); the old rules 7 and 8 become 8 and
  9; the CUDA target bullet covers the cluster (D-M14, TF32 off);
- §2: MPI and cluster verification (V0–V4 and the three NOT-RUN labels),
  geometry/interconnect/OpenMPI version on MPI numbers, MPI report items;
- §3: the Phase M command block (each command marked with the task that
  adds it), MPI bin dirs, timeout and container-only launcher rules, and the
  variables `MPICXX`, `MPIRUN`, `MPIRUN_FLAGS`, `MPI_TEST_NP`,
  `MPI_TEST_TIMEOUT`, `EQUIV_NP`, `ATTENTION`;
- §4: rule 4 (MPI comm behaviour), rule 13 (`comm_init` then
  `dev_init(comm_local_rank())`, T-M1, D-M13), rule 15 (singleton and
  multi-rank suites), new rule 16 (rank discipline);
- §5 MPI code, §6 MPI equivalence, §7 MPI benchmarks, §9 (`cluster.env`,
  per-rank `batch_size`, `world_size` in the manifest), §10 four new
  must-nots, §11 MPI DoD line, §12 glossary, §13 Phase M replaces Phases
  C and D.

The header bullet names D-M1 ... D-M17 and T-M3 ... T-M5 (the proposal text
predated D-M16, D-M17 and T-M5). The proposals file was deleted, and
`ROADMAP_MPI.md` §11 now points to CLAUDE.md, as `ROADMAP_CUDA.md` §11 did
for Phase B.

**Reason.** Phase M starts with M0.1; the working agreement must state the
MPI rules before any MPI code lands.

**Impact on other builds.** None on code: no contract, test or tolerance
changes. The serial and CUDA rules are unchanged; the CUDA target bullet
only adds the cluster case.

## 2026-12-04: M0.1 container MPI toolchain: OpenMPI 4.1.6 installed

**Change.** OpenMPI was installed in the cloud development container, as
approved under T-M2 (`ROADMAP_MPI.md` §3), and the environment's setup
script now installs it for future sessions. No repository code changed;
nothing in the repo refers to the container's paths (the `mpicxx --showme`
paths below are recorded here only as a fact about the container).

**Machine.** Cloud development container: Intel(R) Xeon(R) Processor @
2.30GHz, 4 cores (`nproc`), root, Ubuntu 24.04, g++ 13.3.0
(Ubuntu 13.3.0-6ubuntu2~24.04.1). No GPU.

**Install.** `apt-get update -qq && apt-get install -y -qq openmpi-bin
libopenmpi-dev` (with `DEBIAN_FRONTEND=noninteractive`), exit status 0;
`dpkg -l` shows `openmpi-bin` and `libopenmpi-dev` 4.1.6-7ubuntu2.

**Recorded output** (the root-allow variables `OMPI_ALLOW_RUN_AS_ROOT=1`
and `OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1` were set for every `mpirun` and the
singleton; the container's hostname is replaced by `<host>`):

```
$ mpicxx --showme
g++ -I/usr/lib/x86_64-linux-gnu/openmpi/include -I/usr/lib/x86_64-linux-gnu/openmpi/include/openmpi -L/usr/lib/x86_64-linux-gnu/openmpi/lib -lmpi_cxx -lmpi
$ ompi_info --version
Open MPI v4.1.6

http://www.open-mpi.org/community/help/
$ timeout 60 mpirun -np 4 --oversubscribe hostname
<host>
<host>
<host>
<host>
(exit status 0)
$ mpicxx -std=c++17 -Wall -Wextra -Wpedantic -O2 -DOMPI_SKIP_MPICXX=1 hello_mpi.cpp -o hello_mpi
(no output, exit status 0)
$ timeout 60 ./hello_mpi
rank 0 of 1
(exit status 0)
$ timeout 60 mpirun -np 4 --oversubscribe ./hello_mpi     # output sorted
rank 0 of 4
rank 1 of 4
rank 2 of 4
rank 3 of 4
(exit status 0)
```

`hello_mpi.cpp` (scratchpad only, not committed) calls `MPI_Init`,
`MPI_Comm_rank`, `MPI_Comm_size`, prints, and calls `MPI_Finalize`.

**Finding for M0.3 (warning-free build).** Without `-DOMPI_SKIP_MPICXX=1`,
including `<mpi.h>` pulls in OpenMPI's deprecated C++ bindings
(`ompi/mpi/cxx/mpicxx.h`), and the same compile prints two
`-Wcast-function-type` warnings from `op_inln.h:121` and `op_inln.h:123`
under `-Wextra`. `comm_mpi.cpp` uses only the C API, so the MPI build must
define `OMPI_SKIP_MPICXX` (and, for portability to MPICH-based clusters,
`MPICH_SKIP_MPICXX`) before including `<mpi.h>`, in the source or in the
`COMM=mpi` flags. This is recorded here and left to M0.3.

**Environment setup script** (approved by the user in the approval prompt,
2026-12-04; personal environment `cs455team3`):

```
#!/bin/bash
# OpenMPI for Phase M (ROADMAP_MPI.md M0.1, approved T-M2).
set -e
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq
apt-get install -y -qq openmpi-bin libopenmpi-dev
```

Its commands were run in this session from the directory that holds the
checkout, and they succeeded (`mpirun --version` reports `mpirun (Open MPI)
4.1.6`). The script itself runs only when a fresh container is built, so it
is unproven until a new session starts on this environment.

**Other builds.** `make clean && make` is warning-free and `make test`
reports `35 passed, 0 failed` (release-cpu-serial-float) after the install;
the serial and CUDA builds do not use MPI. `THIRD_PARTY.md` has an OpenMPI
row (4.1.6, New BSD, use, approval).

**Verification level.** V2 for the toolchain itself (singleton and 4-rank
`mpirun` of a hello program in the container). The project has no MPI
build yet (M0.3), so no project code ran under MPI.

## 2026-12-04: Phase M decisions; `comm_local_rank()` added to `comm.h` (M0.2)

**Phase M decisions.** `ROADMAP_MPI.md` §3 holds the full text; this entry
records them as the decisions in force for Phase M (M0.2).

| ID | Decision (summary) |
|---|---|
| D-M1 | One phase (prefix `M`) replaces Phases C and D; the CPU MPI build leads, the CUDA MPI build follows the same `comm_mpi.cpp` with a compile-time staging branch. |
| D-M2 | Everything cluster-specific is a parameter (Makefile variables or `scripts/slurm/cluster.env`); nothing cluster-specific in code. |
| D-M3 | Data distribution is the rank-sharded loader (ROADMAP §4.5), not `MPI_Scatter`: every rank reads its own rows from the shared token file. |
| D-M4 | `comm_broadcast` = one `MPI_Bcast`; `comm_allreduce_avg` = in-place `MPI_Allreduce` SUM then host division by the world size; `comm_allreduce_sum_double` = in-place double SUM; world 1 returns without calling MPI; `CHECK(n <= INT_MAX)`. |
| D-M5 | `int comm_local_rank();` in `comm.h` (approved T-M1; made in this task, below). |
| D-M6 | Separate binary directories `bin/mpi-<real>/`, `bin/mpi-cuda-<real>/` (and `-<mode>-` variants). |
| D-M7 | Wall-clock budget across ranks: rank 0's clock decides, agreed by one `comm_allreduce_sum_double` per step when a budget is set; the world > 1 CHECK is removed (M1.3). |
| D-M8 | `MPI_ERRORS_RETURN` plus an `MPI_CHECK` macro local to `comm_mpi.cpp`; a CHECK failure on any rank aborts and the launcher ends the job. |
| D-M9 | Only rank 0 writes run files and progress output; launchers tag output by rank. |
| D-M10 | Same seed, build, world size and geometry ⇒ bit-identical runs; across world sizes the ROADMAP §10 tolerances apply. |
| D-M11 | `sync_check_every` config key (default 0): ranks hash their params and compare via `comm_allreduce_sum_double`; a mismatch is a CHECK failure. |
| D-M12 | Device buffers staged through one host buffer (B7.1); CUDA-aware MPI (M3.3) and pinned staging (M3.4) only after measurement. |
| D-M13 | One rank per GPU on the cluster (team decision); `dev_init(local_rank)` maps to `local_rank % device_count`. |
| D-M14 | The cluster CUDA toolkit and `CUDA_ARCH` follow the M5.1 survey; the CUDA rules are unchanged and TF32 must be confirmed off on Ampere or newer. |
| D-M15 | Two suites: the existing suite as singletons (`make COMM=mpi test`) and `tests/mpi/*` under `make COMM=mpi test-mpi` at `MPI_TEST_NP` (default `2 4`). |

Team decisions of 2026-12-04: **T-M1 approved** (the `comm_local_rank()`
contract addition; one GPU per rank expected on the cluster) and **T-M2
approved** (OpenMPI 4.1.6 in the container and in the environment setup
script; done in M0.1). **Still open:** T-M3 (strong-scaling global batch
and world sizes), T-M4 (cluster preset and token budget for the
large-dataset run) and T-M5 (default attention mode for the cluster CUDA
runs); no task decides them on its own. D-M16 and D-M17 (token-grouped
`embedding_backward`, `ATTENTION=causal`) have their own entry above
("Phase M carries two CUDA speedups...").

**Contract change (approved T-M1, D-M5).** `include/tslm/comm.h` gains
`int comm_local_rank();`: this process's rank among the ranks on its node,
in [0, ranks on node); 0 in the serial comm; valid only between
`comm_init` and `comm_finalize`. The header comment's stale "Phase C/D"
wording now says Phase M.

**Reason.** CLAUDE.md §4.13 and ROADMAP_CUDA B7.2 have every app call
`dev_init` with the node-local rank. Apps cannot compute it without
`<mpi.h>` (allowed only in `comm_mpi.cpp`) or launcher-specific
environment variables (cluster-specific code), so `comm_init` computes it
(in the MPI build with `MPI_Comm_split_type(..., MPI_COMM_TYPE_SHARED,
...)`, M0.3).

**Impact on the four builds.**
- Serial: `comm_serial.cpp` returns 0 under the same lifecycle CHECKs as
  `comm_rank()`. No behaviour change; apps still call `dev_init(0)` until
  M1.3 changes them to `dev_init(comm_local_rank())`.
- CUDA: none beyond the same header; `tests/test_comm_device.cpp`'s fake
  comm defines `comm_local_rank()` (returns 0) so its full replacement of
  the comm symbols still links.
- Serial + MPI, CUDA + MPI: `comm_mpi.cpp` (M0.3) must implement it, with
  the value cached at `comm_init` and no MPI call per query; the multi-rank
  checks (`0 <= local_rank < local_size`, distinct on one host,
  `local_rank == rank` on a single node) land with `tests/mpi/test_mpi_comm.cpp`.
- No change to checkpoints, `log.csv`, layouts, `ops.h` or `backend.h`.

**Tests.** `test_runtime`: `comm_serial_lifecycle_and_noops` checks
`comm_local_rank() == 0`; `comm_misuse_aborts` checks that a call before
`comm_init` and one after `comm_finalize` abort with the function's name.
Mutation checks (container, `make test`): returning 1 failed
`comm_serial_lifecycle_and_noops`; removing the lifecycle CHECK failed
`comm_misuse_aborts` (4 assertions); both restored and touched.

## 2026-12-04: M0.3 MPI build plumbing and `comm_mpi.cpp` skeleton

**Change** (ROADMAP_MPI.md M0.3, §4.2, §4.3; D-M4, D-M6, D-M8):
- `include/tslm/build_config.h`: the two `#error` guards on `COMM=mpi`
  are removed; every BACKEND × COMM × REAL combination compiles.
- `include/tslm/check.h`: no longer `#error`s in MPI builds. `MPI_CHECK`
  is defined only inside `src/comm/comm_mpi.cpp` (D-M8); elsewhere it is
  undefined in MPI builds (a use fails to compile) and stays a
  `static_assert` in serial builds. This header is not in the §4.1 file
  list, but the MPI build cannot compile with the old `#error`.
- `Makefile`:
  - `BIN_DIR` from a `bin_dir(MODE,BACKEND,COMM,REAL)` function (D-M6):
    `bin/` and `bin/<mode>-<real>/` for serial CPU (unchanged),
    `bin/cuda-…` (unchanged), `bin/mpi-…`, `bin/mpi-cuda-…`. On every make
    run, a check computes the directory of all 24 configurations and stops
    with `$(error)` if two share one.
  - `MPIRUN`, `MPIRUN_FLAGS`, `MPI_TEST_NP` (`2 4`), `MPI_TEST_TIMEOUT`
    (300) defined for `test-mpi` (M0.4); `MPICXX` as before.
  - The target stamp adds a checksum of `$(MPICXX) --showme` (`-show` for
    MPICH) and the first line of `ompi_info --version` in MPI builds.
  - `MODE=profile COMM=mpi` stops with `$(error)` (every rank would write
    the same `gmon.out`).
- `src/comm/comm_mpi.cpp` (replaces the P7.5 stub): `comm_init`
  (`MPI_Init`, `MPI_ERRORS_RETURN`, cached rank/size, node-local rank and
  size from `MPI_Comm_split_type(MPI_COMM_TYPE_SHARED)` with the world rank
  as key), `comm_rank/size/local_rank`, `comm_barrier`, `comm_finalize`
  are real, with the lifecycle CHECKs of `comm_serial.cpp`. The three data
  collectives check their arguments (including `n <= INT_MAX`), return at
  once with one rank, and otherwise abort with `not implemented: ... (M1.2)`.
  `OMPI_SKIP_MPICXX`/`MPICH_SKIP_MPICXX` are defined before `<mpi.h>`
  (the M0.1 finding).
- `tests/test_build.cpp` and `tests/test_bench.cpp` asserted the Phase B
  assumption that every compiling build is serial (`BUILD_COMM == "serial"`,
  `build_version() == "serial"` on CPU). They now expect the value of each
  build's macros (`mpi`, `mpi_cuda`); every build still checks one exact
  string, so the tests are not weaker. Renamed case:
  `phase_b_backends_serial_comm` → `backend_and_comm_match_macros`.

**Results** (container: Intel(R) Xeon(R) Processor @ 2.30GHz, 4 cores,
g++ 13.3.0, OpenMPI 4.1.6; no GPU; nvcc 12.0 for compile checks):
- `make clean && make`, then `make COMM=mpi`: warning-free; apps in
  `bin/mpi-float/` (`train_mpi` and the 12 others). `sha256sum -c` of
  `bin/train_serial` (and `bin/generate`) taken before the MPI build:
  `OK`, so the serial `bin/` is untouched.
- `make COMM=mpi test`: `35 passed, 0 failed` (release-cpu-mpi-float),
  singletons with no `mpirun` and no root-allow variables in the
  environment. Before the two test updates above it was 33 passed,
  2 failed (exactly those assertions).
- Serial `make test`: `35 passed, 0 failed`, with the recorded values
  (smoke val 5.7445; final params FNV-1a `0d80323551e3bb51`).
  `make test REAL=double`: `35 passed, 0 failed`.
- `make BACKEND=cuda` and `make BACKEND=cuda COMM=mpi`, apps and all 38
  test binaries: compile and link with no warning or error (V0;
  `bin/mpi-cuda-float/train_mpi_cuda`).
- Mutation checks (restored and touched afterwards):
  `comm_local_rank()` returning `g_local_rank + 1` failed
  `comm_serial_lifecycle_and_noops` in the MPI build; removing the size-1
  return from `comm_allreduce_avg` failed it too, and `test_train` aborted
  with `not implemented: comm_allreduce_avg with 1 ranks (M1.2)`, so the
  singleton suite exercises `comm_mpi.cpp`. A `bin_prefix` that maps CPU +
  MPI to `cuda-` stops make with "two configurations share an app
  directory".
- `make COMM=mpi MPICXX=no-such-mpicxx` stops with the one-line message.

**Not passing yet: `make COMM=mpi debug`** (not in M0.3's DoD, run to
see where it stands): 29 passed, 6 failed (`test_bench`,
`test_checkpoint`, `test_eval`, `test_signoff`, `test_smoke`,
`test_train`). Every failure is a LeakSanitizer report whose allocations
come from inside `MPI_Init` (`comm_mpi.cpp:104`, reached through
`test::ensure_comm()`, which never calls `comm_finalize`) or from PMIx /
libevent threads that OpenMPI starts; no allocation from our own code is
reported and UBSan reports no runtime errors. ROADMAP_MPI §4.2 plans a
reviewed `tests/mpi/lsan.supp` limited to MPI-internal frames for this; no
§8 task row owns it yet, so it is left open.

**Verification level.** V1 (the singleton suite through the MPI build).
NOT RUN UNDER MPIRUN: no project program has run with more than one rank
(the data collectives do not exist yet; `test-mpi` is M0.4). CUDA + MPI:
V0 only, NOT RUN ON A GPU.

## 2026-12-04: M0.4 multi-rank test harness; `comm_allreduce_sum_double` and the `lsan.supp` review moved into M0.4

**Scope changes (team decisions, 2026-12-04).**
- `comm_allreduce_sum_double` moves from M1.2 to M0.4. ROADMAP_MPI §6.2
  has `mpi_test.h` agree on pass/fail with that collective, but it aborted
  with more than one rank until M1.2, so M0.4's DoD ("a failure on rank 1
  only makes every rank report failure") could not be met. The user chose
  to implement it here, with its multi-rank cases and a mutation check
  (CLAUDE.md §6). `comm_broadcast` and `comm_allreduce_avg` stay in M1.2.
- The review of `tests/mpi/lsan.supp` (§4.2, owned by no task row) is
  assigned to M0.4 by the user.
ROADMAP_MPI.md M0.4 and M1.2 rows and §4.2 are updated to match.

**Change.**
- `src/comm/comm_mpi.cpp`: `comm_allreduce_sum_double` = one
  `MPI_Allreduce(MPI_IN_PLACE, p, n, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD)`
  through `MPI_CHECK`; world 1 or `n == 0` returns without calling MPI.
- `tests/mpi/mpi_test.h` (new): `MPI_TEST_CASE`, `MPI_EXPECT(cond, fmt,
  ...)`, `MPI_TEST_REQUIRE(cond)`, `MPI_TEST_MAIN()`. After each case one
  `comm_allreduce_sum_double` over a world-sized vector of per-rank failure
  counts gives every rank the same verdict and the failing ranks; rank 0
  prints the case lines and `N cases, M failed (world W)`; every rank exits
  with the same status, and ranks other than 0 print one stderr line when
  the program failed. Uses only `comm.h`. Registers `comm_size` as
  `test.h`'s `comm_size_hook()`.
- `tests/mpi/test_mpi_comm.cpp` (new): `MPI_TEST_REQUIRE(comm_size() >= 2)`;
  cases `rank_in_range`, `size_agrees_on_every_rank`,
  `ranks_are_distinct_and_cover_the_world`, `sum_double_n1`,
  `sum_double_n3_rank_dependent` (exact values plus a bit-identity check
  across ranks), `sum_double_n0_is_a_noop`.
- `tests/test.h`: an exec'd child's environment drops `OMPI_*`, `PMIX_*`,
  `PMI_*` and `SLURM_STEP_*` (besides the harness's own
  `TSLM_TEST_CHILD_*`); `run_in_child` CHECK-fails ("refusing to fork in a
  multi-rank MPI job") when `comm_size_hook()` is set and reports more than
  one rank. The hook is how `test.h` asks `comm_size()` without calling
  `comm.h` in programs that never call `comm_init`; no contract change.
  The check runs before the exec'd-child branch, so it holds at every
  nesting level. `tests/test_runtime.cpp` adds
  `run_in_child_scrubs_launcher_env_and_refuses_multi_rank`.
- `scripts/mpi_local.sh` (new): `timeout -k 10 $MPI_TIMEOUT $MPIRUN
  [--tag-output, and --oversubscribe outside Slurm, for OpenMPI's mpirun]
  $MPIRUN_FLAGS args`; OpenMPI's root-allow variables only when run as
  root; exit 124 with a `TIMEOUT` line when the timeout fires.
- `Makefile`: `make COMM=mpi test-mpi` builds `tests/mpi/test_mpi_*.cpp`
  (`*_cuda*` only with `BACKEND=cuda`) and runs each at every N in
  `MPI_TEST_NP` through `scripts/mpi_local.sh` with `MPI_TIMEOUT =
  $(MPI_TEST_TIMEOUT)`, reporting `TIMEOUT` or the exit status per program
  and world size; `make test-mpi` without `COMM=mpi` stops with one
  message. In `MODE=debug COMM=mpi`, `make test` and `make test-mpi` export
  `LSAN_OPTIONS=suppressions=tests/mpi/lsan.supp` and
  `ASAN_OPTIONS=fast_unwind_on_malloc=0`.
- `tests/mpi/lsan.supp` (new): `libmpi.so`, `libopen-pal.so`,
  `libopen-rte.so`, `libpmix.so`, `libevent_core`, `libevent_pthreads`,
  `libhwloc.so`, and OpenMPI's plugin directory `/openmpi/lib/openmpi3/`.

**`lsan.supp` review.** Before the file (M0.3 run), `make COMM=mpi debug`
failed 6 programs on leak reports only. Grouping every report by its
allocating frames: `hwloc_bitmap_alloc` (libhwloc, from
`orte_ess_base_proc_binding`), PMIx (`pmix_hash_fetch`,
`pmix_gds_shmem_fetch`), `opal_argv_append` (libopen-pal), the
`mca_coll_*`/`mca_osc_rdma` plugins, and stacks through `comm_init` →
`MPI_Init`. With the file, 3 programs still failed on one 9-byte `strdup`
leak whose stack the default unwinder cut to two frames (`<unknown
module>`, `_rtld_global`). Rerun with `fast_unwind_on_malloc=0` and no
suppressions, its stack is `strdup` ← (unloaded plugin) ← `libevent_core`
← `event_base_loop` ← thread start: OpenMPI's progress thread. With full
unwinding it is suppressed by `libevent_core`; the suppression counts of
one np-2 rank were libmpi.so 15 (9662 bytes), libopen-pal.so 3 (15),
libopen-rte.so 7 (384), libevent_core 31 (4854), libhwloc.so 395 (24103).
No suppressed report was checked to contain only our frames; instead a
planted `std::malloc(77)` in `comm_init` (after `MPI_Init`) was reported on
both ranks with the frame `tslm::comm_init(int*, char***)
src/comm/comm_mpi.cpp:108` and failed the target, so our own leaks still
surface. UBSan reported no runtime error in any run.

**Results** (container: Intel(R) Xeon(R) Processor @ 2.30GHz, 4 cores,
g++ 13.3.0, OpenMPI 4.1.6, launcher `mpirun` through
`scripts/mpi_local.sh`; 1 node × 2 and × 4 ranks; no timings recorded):
- `make COMM=mpi test-mpi`: `test_mpi_comm` 6 cases, 0 failed at world 2
  and at world 4; `2 passed, 0 failed`. Case lines come from rank 0 only.
- Planted failure on rank 1 only (`MPI_EXPECT(comm_rank() != 1, ...)`):
  rank 0 printed `[FAIL] planted_rank1_failure (failures on rank 1: 1)`;
  at np 4 ranks 1, 2 and 3 each printed `program failed` on stderr (at
  np 2, rank 1); every rank exited 1; target `0 passed, 2 failed`, make
  exit non-zero.
- Planted deadlock (rank 0 alone enters `comm_barrier`), np 2,
  `MPI_TEST_TIMEOUT=20`: `mpi_local.sh: TIMEOUT: killed after 20 s`,
  reported as `TIMEOUT after 20 s`, make returned after 22 s, and no
  `test_mpi_comm`/`mpirun`/`orted` process was left.
- Mutations of `comm_allreduce_sum_double`: `MPI_MAX` for `MPI_SUM` failed
  `sum_double_n1` and `sum_double_n3_rank_dependent` on every rank at np 2
  and 4; skipping the allreduce failed four cases. `MPI_TEST_NP=1`:
  `requirement comm_size() >= 2 does not hold at world 1`, program failed.
- `test.h` mutations: not scrubbing `OMPI_` and removing the refusal each
  failed the new `test_runtime` case.
- `make COMM=mpi debug`: `35 passed, 0 failed`; `make COMM=mpi MODE=debug
  test-mpi`: `2 passed, 0 failed`. Serial `make debug`: 35/35.
- After `make clean`: serial `make test` 35/35 (smoke val 5.7445, FNV-1a
  `0d80323551e3bb51`), `make test REAL=double` 35/35, `make COMM=mpi
  test` 35/35, all builds warning-free. `BACKEND=cuda` (38 test programs)
  and `BACKEND=cuda COMM=mpi` (38 + `test_mpi_comm`) compile and link with
  no warning (V0).

**Verification level.** V2 for the CPU MPI build (multi-rank under
`mpirun` in the container, np 2 and 4). CUDA + MPI: V0, NOT RUN ON A
GPU. NOT RUN ON THE CLUSTER (no cluster task yet).

## 2026-12-04: M0.5 cluster survey script and `cluster.env.example` (container dry run)

**Change** (ROADMAP_MPI.md M0.5, §4.7, §5; D-M2):
- `scripts/slurm/survey.sh` (new): prints every item of the §5 survey
  table: scheduler and version, partitions and limits, CPU (model, cores,
  sockets, memory, AVX2/AVX-512 flags), GPUs (name, memory, driver,
  compute capability), environment modules (`cuda`, `nvhpc`, `openmpi`,
  `mpi`, `gcc`), `nvcc`, host compilers and `mpicxx --showme`, OpenMPI
  version and CUDA support, `srun --mpi=list`, interconnect
  (`ibv_devinfo`, `ucx_info`, OpenMPI btl/pml/mtl), filesystems, outbound
  network to the dataset host, singleton `MPI_Init` (runs the built
  `test_runtime`), time zone and clock. Inside a Slurm allocation of ≥ 2
  tasks it launch-tests the project's `test_mpi_comm` with `srun -n 2` and
  `mpirun -np 2`; with ≥ 2 nodes it checks that the working directory is
  shared (a probe file, removed afterwards).
  - Read-only: it installs nothing. It writes only a temporary directory
    and that probe file. Every command has a timeout (`SURVEY_TIMEOUT`,
    default 60 s), and a missing tool prints `(not available: ...)`.
  - It compiles no MPI program of its own: `<mpi.h>` stays in
    `comm_mpi.cpp` (CLAUDE.md §1.7), so the launcher test uses
    `test_mpi_comm` (ROADMAP §5 mentioned "a hello program").
  - Privacy (CLAUDE.md §1.7, §10): the default report is for pasting into
    DECISIONS. It replaces the user name, `$HOME` and this host's names
    (whole words) with `<user>`, `<home>`, `<host>`, network-filesystem
    servers with `<network-fs>`, prints no node or user lists, and keeps
    only non-identifying `scontrol show partition` fields (no
    `AllowAccounts`, no `Nodes`). `--private` appends a section marked
    PRIVATE (user, host, node list, `sacctmgr` associations, `sinfo -N`)
    for filling `cluster.env`; it is never pasted.
- `scripts/slurm/cluster.env.example` (new): the 18 SURVEY parameters of
  §4.7 (`CLUSTER_NAME`, `MODULES`, `PARTITION_CPU`, `PARTITION_GPU`,
  `ACCOUNT`, `QOS`, `CORES_PER_NODE`, `GPUS_PER_NODE`, `GPU_GRES`,
  `CUDA_ARCH`, `NVCC`, `NVCC_CCBIN`, `MPICXX`, `LAUNCHER`,
  `LAUNCHER_FLAGS`, `DATA_DIR`, `RUNS_DIR`, `SCRATCH_LOCAL`), each
  `"__FILL_ME__"` with a comment, plus commented `OMPI_MCA_*` examples
  (D-M10). It sources cleanly under `set -u`.
- `.gitignore`: `/scripts/slurm/cluster.env` and
  `/scripts/slurm/cluster.env.local`. **Decision:** §4.7 allows committing
  `cluster.env` if it holds nothing private, but it always holds `ACCOUNT`
  (CLAUDE.md §1.7), so it is ignored from the start. Its non-private
  values (CUDA_ARCH, toolkit, launcher, ...) are recorded in DECISIONS at
  M5.1 instead.

**Checks** (container: Intel(R) Xeon(R) Processor @ 2.30GHz, 4 cores,
OpenMPI 4.1.6, ShellCheck 0.9.0; no Slurm, no GPU):
- `bash -n` and `shellcheck` clean for `survey.sh`,
  `cluster.env.example` (a file-level `shell=bash disable=SC2034`
  directive: its variables are used by the scripts that source it) and
  `scripts/mpi_local.sh`.
- Run A, the plain container (output below): exit 0.
- Run B, a `PATH` without `ompi_info`, `mpirun`, `mpicxx`, `nvcc`,
  `nvidia-smi`, `lscpu`, `curl`, `df`, `free`, `nproc`, `g++`,
  `ibv_devinfo`, `ucx_info` (and no Slurm): exit 0, 24 `(not available:
  ...)` lines and two `skipped` lines, every section still printed.
- Run C, **stub** Slurm commands (`sinfo`, `scontrol`, `squeue`,
  `sacctmgr`, and an `srun` that runs `scripts/mpi_local.sh -np 2`, or a
  command once per "node") with `SLURM_JOB_ID`, 2 nodes, 4 tasks, and
  `--private`: exit 0; both launch tests printed `6 cases, 0 failed
  (world 2)`; the shared-filesystem check printed `2 shared` and left no
  probe file. The stubs planted the host name, `$HOME` and an account
  name in their output: the public part contained none of them (host and
  home became `<host>`/`<home>`, the account was dropped with
  `AllowAccounts`); the account appeared only in the PRIVATE section.
  This exercises the script's logic only; it says nothing about a real
  scheduler.
- `make test`: `35 passed, 0 failed` (nothing built or tested changed).

**Container dry run (run A)** (the singleton probe's wall time is
omitted: container timings are not recorded):

```text
## Cluster survey (scripts/slurm/survey.sh, ROADMAP_MPI.md §5)

- date: 2026-12-04 06:28:50 UTC
- commit: 66a743a758ad
- host: <host> (names withheld; see --private)
- inside a Slurm job: no (login node or local machine)

### Scheduler and version

$ sinfo --version
(not available: sinfo not found)
$ squeue --version
(not available: squeue not found)

### Partitions and limits

$ sinfo -s -o %P %a %l %D %c %m %G
(not available: sinfo not found)
$ scontrol show partition | grep -oE '(PartitionName|State|MaxTime|DefaultTime|MaxNodes|TotalNodes|TotalCPUs|DefMemPerCPU|MaxMemPerNode|TRES)=[^ ]*' | paste -sd ' ' | sed 's/ PartitionName=/\nPartitionName=/g'
(not available: scontrol not found)

### CPU node: model, cores, sockets, memory

$ lscpu | grep -E '^(Architecture|Model name|Socket\(s\)|Core\(s\) per socket|Thread\(s\) per core|CPU\(s\)|NUMA node\(s\))'
Architecture:                            x86_64
CPU(s):                                  4
Model name:                              Intel(R) Xeon(R) Processor @ 2.30GHz
Thread(s) per core:                      1
Core(s) per socket:                      4
Socket(s):                               1
NUMA node(s):                            1
cpu flag avx2: yes
cpu flag avx512f: yes
$ nproc
4
$ free -g
               total        used        free      shared  buff/cache   available
Mem:              15           0          14           0           0          15
Swap:              0           0           0

### GPUs (compute capability -> CUDA_ARCH, D-M14)

$ nvidia-smi --query-gpu=name,memory.total,driver_version,compute_cap --format=csv
(not available: nvidia-smi not found)
$ nvidia-smi -L | sed -E 's/\(UUID: [^)]*\)//'
(not available: nvidia-smi not found)

### Environment modules (CUDA, MPI, compilers)

(not available: no environment-module system found)

### CUDA toolkit

$ nvcc --version
nvcc: NVIDIA (R) Cuda compiler driver
Copyright (c) 2005-2023 NVIDIA Corporation
Built on Fri_Jan__6_16:45:21_PST_2023
Cuda compilation tools, release 12.0, V12.0.140
Build cuda_12.0.r12.0/compiler.32267302_0

### Host compilers

$ g++ --version
g++ (Ubuntu 13.3.0-6ubuntu2~24.04.1) 13.3.0
Copyright (C) 2023 Free Software Foundation, Inc.
This is free software; see the source for copying conditions.  There is NO
warranty; not even for MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.
$ mpicxx --showme
g++ -I/usr/lib/x86_64-linux-gnu/openmpi/include -I/usr/lib/x86_64-linux-gnu/openmpi/include/openmpi -L/usr/lib/x86_64-linux-gnu/openmpi/lib -lmpi_cxx -lmpi
$ mpicxx --showme:version 2>/dev/null || mpicxx -show
mpicxx: Open MPI 4.1.6 (Language: C++)

### OpenMPI: version, CUDA support (D-M12, M3.3)

$ ompi_info --version
Open MPI v4.1.6

http://www.open-mpi.org/community/help/
$ ompi_info --parsable --all | grep -E 'mpi_built_with_cuda_support:value|^ompi:version:full'
ompi:version:full:4.1.6
mca:mpi:base:param:mpi_built_with_cuda_support:value:false
$ mpirun --version
mpirun (Open MPI) 4.1.6

Report bugs to http://www.open-mpi.org/community/help/

### PMI / launcher integration (LAUNCHER)

$ srun --mpi=list
(not available: srun not found)
(skipped: needs a Slurm allocation of >= 2 tasks and a built build/release-cpu-mpi-float/tests/mpi/test_mpi_comm)

### Interconnect

$ ibv_devinfo -l
(not available: ibv_devinfo not found)
$ ibv_devinfo | grep -E 'hca_id|transport|link_layer|state|active_width|active_speed'
(not available: ibv_devinfo not found)
$ ucx_info -v
(not available: ucx_info not found)
$ ompi_info | grep -i -E ' (btl|pml|mtl):'
                 MCA btl: ofi (MCA v2.1.0, API v3.1.0, Component v4.1.6)
                 MCA btl: openib (MCA v2.1.0, API v3.1.0, Component v4.1.6)
                 MCA btl: tcp (MCA v2.1.0, API v3.1.0, Component v4.1.6)
                 MCA btl: vader (MCA v2.1.0, API v3.1.0, Component v4.1.6)
                 MCA btl: self (MCA v2.1.0, API v3.1.0, Component v4.1.6)
                 MCA mtl: ofi (MCA v2.1.0, API v2.0.0, Component v4.1.6)
                 MCA mtl: psm2 (MCA v2.1.0, API v2.0.0, Component v4.1.6)
                 MCA mtl: psm (MCA v2.1.0, API v2.0.0, Component v4.1.6)
                 MCA pml: v (MCA v2.1.0, API v2.0.0, Component v4.1.6)
                 MCA pml: cm (MCA v2.1.0, API v2.0.0, Component v4.1.6)
                 MCA pml: ob1 (MCA v2.1.0, API v2.0.0, Component v4.1.6)
                 MCA pml: ucx (MCA v2.1.0, API v2.0.0, Component v4.1.6)
                 MCA pml: monitoring (MCA v2.1.0, API v2.0.0, Component v4.1.6)

### Filesystems and node-local scratch (D-M3)

$ df -hPT "$PWD" "$HOME" /tmp "${TMPDIR:-/tmp}" ${SLURM_TMPDIR:+"$SLURM_TMPDIR"} 2>/dev/null | awk 'NR == 1 || !seen[$0]++' | awk '{ if ($1 ~ /:/) $1 = "<network-fs>"; print }'
Filesystem     Type  Size  Used Avail Use% Mounted on
/dev/vda       ext4  252G   28G   12G  71% /
(shared-filesystem check skipped: needs a Slurm allocation of >= 2 nodes)

### Outbound network (dataset host)

$ curl -sS -o /dev/null -w 'huggingface.co: HTTP %{http_code}\n' --max-time 10 https://huggingface.co/
huggingface.co: HTTP 200

### Singleton MPI_Init (make COMM=mpi test runs every test this way)

$ build/release-cpu-mpi-float/tests/test_runtime
9 tests, 0 failed
(exit status 0, <wall time omitted>)

### Time zone and clock

$ date
Fri Dec  4 06:28:54 UTC 2026
$ timedatectl show -p Timezone -p NTPSynchronized 2>/dev/null || timedatectl status
System has not been booted with systemd as init system (PID 1). Can't operate.
Failed to connect to bus: Host is down
(exit status 1)
```

**Verification level.** Not applicable beyond the container dry run: the
script's purpose is the cluster. NOT RUN ON THE CLUSTER; M5.1 runs it
there and records its output here.

## 2026-12-04: M1.1 comm_mpi.cpp lifecycle, local rank and barrier verified across ranks

- **Change:** no behaviour change in `src/comm/comm_mpi.cpp` (init with
  `MPI_ERRORS_RETURN`, `MPI_CHECK`, the local rank from
  `MPI_Comm_split_type(MPI_COMM_TYPE_SHARED)` with key = world rank,
  `comm_barrier`, `comm_finalize` and the lifecycle CHECKs were already real
  from M0.3 and match ROADMAP_MPI §4.3; only the status comment changed).
  `tests/mpi/test_mpi_comm.cpp` gains five cases:
  `local_rank_in_range`; `local_ranks_number_each_node_in_world_order`
  (nodes told apart by a 52-bit FNV-1a hash of `gethostname()`, gathered
  through `comm_allreduce_sum_double`; on each node the local ranks must be
  0, 1, ... in world-rank order, which implies distinct and gap-free);
  `single_node_local_rank_equals_rank` (§4.4); `barrier_waits_for_the_last_rank`
  (each rank writes a marker file in `TSLM_TEST_TMPDIR`, the last rank after
  500 ms; after `comm_barrier` every marker must exist; a second barrier
  before cleanup); `barrier_repeated` (200 barriers, then a sum).
- **Decision:** the order of local ranks within a node (world-rank order) is
  tested as this implementation's documented choice, not only the
  distinctness the contract requires, so that a reversed or dropped split key
  is caught.
- **Checks (container: Intel Xeon @ 2.30GHz, 4 cores; OpenMPI 4.1.6, mpirun
  with --oversubscribe; one node):** after `rm -rf build/release-cpu-mpi-float`,
  `make COMM=mpi test` 35 passed, 0 failed (V1); `make COMM=mpi test-mpi`
  "11 cases, 0 failed (world 2)" and "(world 4)" (V2); `make COMM=mpi
  MODE=debug test-mpi` the same, no sanitizer reports; serial `make test` 35
  passed. Mutation checks, each restored and touched: split key `-g_rank`
  (caught by the ordering and single-node cases), `g_local_rank = 0` (caught
  by both), `comm_barrier` without `MPI_Barrier` (caught by the barrier case
  at np 2 and 4).
- **Not verifiable here:** the container is one node, so a split on the
  wrong communicator (local rank = world rank) is indistinguishable from the
  correct one; the multi-node half of the ordering case runs only on the
  cluster (V4, M5.2). The barrier case needs `TSLM_TEST_TMPDIR` on a
  filesystem every node sees (the M0.5 survey checks this). MPI error paths
  through `MPI_CHECK` cannot be triggered through `comm.h` (every bad
  argument is CHECKed before MPI is called); M2.2's `test_mpi_abort` covers
  the abort path. NOT RUN ON THE CLUSTER.

## 2026-12-04: M1.2 comm_broadcast and comm_allreduce_avg for host memory

- **Change:** `src/comm/comm_mpi.cpp` implements, with more than one rank,
  `comm_broadcast` as one `MPI_Bcast` and `comm_allreduce_avg` as one
  in-place `MPI_Allreduce(MPI_SUM)` followed by `p[i] = p[i] / real_t(world)`
  on the host in index order (D-M4). The datatype comes from `mpi_real_t()`:
  `if constexpr` on `std::is_same<real_t, double>`, with a `static_assert` that
  `real_t` is float or double. A function, not the `constexpr` variable §4.3
  describes, because OpenMPI's `MPI_FLOAT`/`MPI_DOUBLE` are casts of object
  addresses and not constant expressions. `n == 0` returns without an MPI call
  (as `comm_allreduce_sum_double` already did). In `BACKEND=cuda` builds both
  collectives still abort with "not implemented ... (host staging, M3.1)" at
  world > 1, since their pointers are device memory; `mpi_real_t` is
  `[[maybe_unused]]` there until M3.1.
- **Tests:** `tests/mpi/test_mpi_comm.cpp` gains seven cases (18 in all):
  broadcast from root 0 and from the last rank of rank-dependent data
  (bit-exact); `n = 0` no-ops for both collectives (including `nullptr`);
  `allreduce_avg_exact` (values `(rank + 1) * a_i` whose average
  `a_i (world + 1) / 2` is exact in float at np 2 and 4); bit-identical
  results on every rank for inexact sums (FNV hashes compared through
  `comm_allreduce_sum_double`); base's `num_params_padded` (5,785,088 reals)
  through both collectives, with exact expectations and a hash check.
- **Checks (container: Intel Xeon @ 2.30GHz, 4 cores; OpenMPI 4.1.6, mpirun
  with --oversubscribe; one node):** after removing
  `build/release-cpu-mpi-{float,double}`: `make COMM=mpi test` and `make
  COMM=mpi REAL=double test` 35 passed each (V1); `make COMM=mpi test-mpi` and
  `make COMM=mpi REAL=double test-mpi` "18 cases, 0 failed" at world 2 and 4
  (V2); `make COMM=mpi MODE=debug test-mpi` the same, no sanitizer reports;
  serial `make test` 35 passed; `make BACKEND=cuda COMM=mpi` in float and
  double compiles warning-free (V0, nvcc 12.0, no GPU). Mutation checks, each
  restored and touched: broadcast root forced to 0 (caught by
  `broadcast_from_last_rank` and the base-sized case), division removed and
  `MPI_MAX` for `MPI_SUM` (each caught by `allreduce_avg_exact` and the
  base-sized case), at np 2 and 4. NOT RUN ON THE CLUSTER; CUDA + MPI NOT RUN
  ON A GPU (staging is M3.1).

## 2026-12-04: M1.3 apps use the node-local rank; D-M7 budget agreement; output audit

- **Change:**
  - `apps/train.cpp`, `apps/bench.cpp`, `apps/eval_loss.cpp` call
    `dev_init(comm_local_rank())` (D-M5, CLAUDE.md §4.13) in place of
    `dev_init(0)`. These are the three apps that call `comm_init`; the
    single-process tools (generate, eval, gradcheck, dump_*, bench_matmul,
    bench_attention, ...) keep `dev_init(0)`.
  - `src/train/train.cpp`: the CHECK refusing `max_minutes` at world > 1 is
    removed. With `max_minutes > 0`, after each step every rank calls
    `comm_allreduce_sum_double` once on a stop flag (rank 0: 1.0 if its own
    budget is spent; other ranks 0.0), and all ranks stop when the sum is
    >= 1 (D-M7). `max_minutes` is the same on every rank, so the call is
    made by all ranks or none; at world 1 it is a no-op and the decision is
    unchanged. `include/tslm/train.h` and the README's time-budget bullet now
    describe the multi-rank behaviour.
- **Output audit (D-M9):** in `train_run`, every `log_info`/`log_warn` and
  every file write was already under `lead` (rank 0), and so were bench's CSV
  row, manifest and console lines and eval_loss's result line. Checked at
  run time too: `scripts/mpi_local.sh -np 4` on `test_mpi_train` printed 22
  lines, all from rank 0 (`[1,0]<stdout>`), none from ranks 1–3. One
  exception, not changed: `checkpoint_load` logs "converting to this build's
  real_t" on every rank when a checkpoint of the other precision is resumed.
  `checkpoint_load` is also used by apps that never call `comm_init`
  (generate, eval), so it cannot ask for the rank. It is one line per rank,
  in a resume that crosses `REAL` builds only.
- **Tests:** new `tests/mpi/test_mpi_train.cpp` (ROADMAP_MPI §6.2 case 4).
  Fixture: tiny model on a periodic stream written by rank 0, batch 2 per
  rank. It has three cases:
  - a 1e-9 min budget stops every rank at step 1, with `stopped_by_time`,
    the same `tokens_seen` and identical final losses;
  - a 60 min budget runs every rank to step 20, without `stopped_by_time`;
  - only rank 0's clock counts: with per-rank budgets (rank 0 spent and the
    others not, then the reverse) every rank stops at step 1, then at 20.
- **Checks (container: Intel Xeon @ 2.30GHz, 4 cores; OpenMPI 4.1.6, mpirun
  with --oversubscribe; one node):** after removing the MPI build
  directories:
  - `make COMM=mpi test` 35 passed (V1);
  - `make COMM=mpi test-mpi`, `make COMM=mpi REAL=double test-mpi` and
    `make COMM=mpi MODE=debug test-mpi`: test_mpi_comm 18/18 and
    test_mpi_train 3/3 at world 2 and 4 (V2);
  - serial `make test` and `make REAL=double test` 35 passed each, including
    `test_checkpoint`'s unchanged `time_budget_stops_early`;
  - `make BACKEND=cuda` and `make BACKEND=cuda COMM=mpi` compile
    warning-free (V0).
- **Mutation checks**, each restored and touched; each caught at np 2 and 4:
  - stop flag not allreduced: the ranks split and the job crashes, exit 139;
  - each rank reading its own clock: caught by `only_rank_0s_clock_counts`.
    The 1e-9 budget case alone does not catch it, because every clock is
    spent at step 1; that is why the per-rank-budget case was added;
  - `stopped_by_time` set on rank 0 only.
- **Not verifiable here:** `dev_init`'s argument is ignored by the CPU
  backend, so `comm_local_rank()` reaching the GPU selection is checked only
  in M3 (V3) and on the cluster (V4). The D-M13 warning when a node has more
  ranks than GPUs is not part of M1.3 and is not implemented. NOT RUN ON A
  GPU; NOT RUN ON THE CLUSTER.

## 2026-12-04: M1.4 sync_check_every (D-M11) and the expected-failure test programs

- **Change:**
  - New training config key `sync_check_every` (int, default 0 = off,
    validated >= 0) in `config.h`/`config.cpp`. `config_to_text` therefore
    writes one more line in every `manifest.txt`. Older manifests still load
    (the key defaults to 0); `log.csv` and checkpoints are unchanged.
  - `train_run` with `sync_check_every = k > 0`: after the initial broadcast
    and after every k-th step, each rank copies its params to a host scratch
    buffer and hashes them with the existing `fnv1a64`. The hash halves go in
    slots 2·rank and 2·rank+1, and one `comm_allreduce_sum_double` follows.
    Every rank then CHECK-fails, naming the step and the first differing rank,
    if any hash differs from rank 0's (ROADMAP_MPI §4.5). Both buffers are
    allocated once, before the loop.
  - `world_size` in `manifest.txt`: already recorded by `build_info_text` (manifest.cpp) as the
    metadata comment `# world_size: <n>`. Kept in that form, because a plain
    `world_size=<n>` line would be an unknown config key when the manifest is
    reloaded with `--config`.
- **Decision: expected-failure programs.** The DoD asks for a planted
  per-rank perturbation of params to be caught. A caught mismatch aborts
  every rank, and an abort cannot be asserted inside the multi-rank harness
  (no `run_in_child` under mpirun, D-M15). So `make test-mpi` now also runs
  `tests/mpi/xfail_mpi_*.cpp`. Each passes only if the launch exits non-zero,
  not by timeout, with the text of its `// expect-failure:` line in the
  output; the log goes to `$(BUILD_DIR)/tests/tmp/<name>.np<n>.log`. M2.2's
  abort test can use the same mechanism.
  - The perturbation is planted through the config, with no test-only code
    path in the library: in `xfail_mpi_sync_check.cpp` the last rank trains
    with twice the lr. Gradients are averaged as usual, so params first
    differ after step 1's AdamW update.
- **Tests:**
  - `test_config` `sync_check_every`: default, file and CLI parsing,
    round trip, negative value rejected, non-integers are parse errors.
  - `test_mpi_train` case (2) `params_agree_after_every_step`: 20 steps with
    `sync_check_every=1`, summaries agree across ranks, and rank 0's
    manifest holds `# world_size: <world>` and `sync_check_every=1`.
  - `xfail_mpi_sync_check`: aborts with "sync check failed after step 1:
    rank 1's params ..." at np 2 and "rank 3's" at np 4.
- **Checks (container: Intel Xeon @ 2.30GHz, 4 cores; OpenMPI 4.1.6, mpirun
  with --oversubscribe; one node).** The MPI build directories were removed
  first.
  - `make COMM=mpi test` and `make COMM=mpi REAL=double test`: 35 passed
    each (V1). `make COMM=mpi debug`: 35 passed.
  - `make COMM=mpi test-mpi`, also with `REAL=double` and `MODE=debug`: 6
    passed each (test_mpi_comm 18/18, test_mpi_train 4/4, the xfail program
    failing as expected, at world 2 and 4; V2).
  - Serial `make test` and `make REAL=double test`: 35 passed each.
  - `make BACKEND=cuda` and `make BACKEND=cuda COMM=mpi` compile
    warning-free (V0).
  - The README's 2-rank smoke command was run: 200 steps, with
    `# world_size: 2` and `sync_check_every=10` in its manifest. Container
    timings are not recorded.
- **Mutation checks** (each restored and touched):
  - Caught at np 2 and 4: hashes not allreduced (`test_mpi_train` aborts at
    the initial check, and the xfail program fails at step 0, not with the
    expected step-1 text); checks only after the broadcast, none in the loop
    (the xfail program exits 1 without the expected text).
  - Not caught: comparing only the high 32 bits, and hashing only the first
    element. The lr perturbation changes every parameter, so any partial
    hash differs too. The test checks that a divergence is detected, not
    that a single differing element would be. A finer perturbation would
    need a test-only code path, which the DoD rules out.
- NOT RUN ON A GPU; NOT RUN ON THE CLUSTER.
- **README correction:** the MPI bullet "Training needs a world of size 1 so
  far" was stale since M1.2. It is replaced by the multi-rank training
  command (run above), the `--sync_check_every` bullet and a note on the
  expected-failure programs.

## 2026-12-04: B6.5 fixed-budget comparison and full-dataset CUDA runs

**What:** the `docs/RUNS.md` B6.5 procedure, run at clean `9682972` (serial
and CUDA float rebuilt from scratch, 0 warnings) on the i7-6820HQ with the
Quadro M2000M, driver 580.178.04, nvcc 12.9.86. Results are in
`docs/RUNS.md` B6.5 and `docs/runs/{budget30_serial,budget30_cuda,cuda_small_full,cuda_base_full}/`.
- 30-min budget, `small`: serial 437 steps, 3,579,904 tokens, val 3.6920;
  CUDA 9,591 steps, 78,569,472 tokens (21.95×), val 2.2588. Neither run
  was stopped by the budget; both finished their cosine schedule.
- One epoch (56,620 steps): `small` val 2.0375 in 2 h 54 min; `base` val
  1.6451 in 7 h 16 min. Training attention is cuBLAS full-tile.

**Deviation: CUDA `max_steps` from the post-B6.2 benchmark.** The
procedure names `bench/cuda_W-A.csv` (210.520 ms, G = 8,293). That CSV
predates B6.2, which made the step 13.5% faster (committed CSVs, see the
B6.2 correction above), so it would have ended the run after about 25 of
the 30 minutes. G = 9,591 comes from the post-B6.2
median, 182.045 ms in `bench/cuda_post-b62_W-A.csv`, the build that ran.
The run took 1,742.3 s, so the 3% margin held. Serial is unaffected
(`bench/serial_i7-6820HQ_W-A.csv`, S = 437).

**`base` hyperparameters:** `configs/base.cfg` as committed (`lr=6e-4`,
`warmup_steps=200`, ROADMAP §2.3 starting points); not tuned.

**Condition:** the CPU governor read `performance` (B6.4: `powersave`), as
in the B6.4 re-run; not changed in this session. The serial budget run therefore
ran under `performance` with S taken from the `powersave` W-A CSV; its
logged median step (3888.3 ms) is 2.5% below that CSV's 3987.240 ms, and
it still finished inside the budget (1,743.2 s).

**Still open for B6.5's DoD:** the two-rater scores of both sample files
(milestones `cuda-small-step56620` and `cuda-base-step56620`) in
`eval/scores.csv`, which the team does by hand with `eval/RUBRIC.md`.

## 2026-12-04: M2.1 sharding equivalence (`test_mpi_shard`)

- **Change:** new `tests/mpi/test_mpi_shard.cpp` (ROADMAP_MPI §6.2, D-M3,
  ROADMAP §4.5/§10). Workload: `configs/smoke.cfg`'s model and seed on the
  committed `tests/fixtures/smoke_train.bin`, T = 32, global batch gB = 8
  (`MPI_TEST_REQUIRE(8 % world == 0)`, so B = 4 at np 2 and B = 2 at np 4).
  No library code changed.
- **Decision:** §6.2 says rank 0 builds the single-process reference. Here
  every rank builds it (model with batch gB, loader as rank 0 of world 1, no
  comm calls). It is deterministic and smoke-sized, and every rank can then
  compare by itself, with no rank-dependent collective.
- **Cases:**
  - `loader_rows_match_the_single_process_batch`: every x and y row is
    hashed (fnv1a64, 52 bits) into its global slot and gathered with
    `comm_allreduce_sum_double`. The hashes must equal the reference
    batch's, for steps 0 and 1 and for the last step of epoch 0 and step 0
    of epoch 1 (via `set_state`). The loader states must agree after the
    boundary.
  - `loss_and_grads_match_the_single_process_step`: zero grads, forward,
    backward, `comm_broadcast` of the init (as `train_run`),
    `comm_allreduce_avg` of the grads, and the loss summed over ranks and
    divided by world. Then loss rel < 1e-4 and the rel-L2 of all 16
    parameter tensors' grads < 1e-3. Rank 0 prints the worst values.
- **Measured** (container: Intel Xeon @ 2.30GHz, 4 cores; OpenMPI 4.1.6,
  mpirun with --oversubscribe; one node × np ranks; CPU, no attention mode
  involved):

  | build | np | loss (sharded = reference) | loss rel | worst grad rel-L2 (tensor) |
  |---|---|---|---|---|
  | release float | 2 | 9.220611662 | 0 | 3.589e-07 (h0.ln2_g) |
  | release float | 4 | 9.220611662 | 0 | 3.582e-07 (h0.ln2_g) |
  | release double | 2 | 9.220611666 | 1.927e-16 | 6.929e-16 (h0.ln1_b) |
  | release double | 4 | 9.220611666 | 1.927e-16 | 7.584e-16 (h0.ln1_b) |
  | debug float (-O0) | 2 | 9.220611665 | 0 | 2.802e-07 (h0.fcproj_w) |
  | debug float (-O0) | 4 | 9.220611665 | 0 | 3.132e-07 (h0.proj_b) |

  The grad differences are rounding-level: the batch's contributions are
  summed in a different order (per-rank partial sums, then the allreduce).
  They are three to four orders of magnitude below the §10 tolerance.
- **Checks:** after removing `build/release-cpu-mpi-{float,double}`:
  `make COMM=mpi test` 35 passed (V1); `make COMM=mpi test-mpi`, `make
  COMM=mpi REAL=double test-mpi` and `make COMM=mpi MODE=debug test-mpi` each
  "8 passed, 0 failed" at np 2 and 4 (V2): test_mpi_comm 18/18,
  test_mpi_shard 2/2, test_mpi_train 4/4, plus the expected failure.
- **Mutation checks**, each restored and touched; each caught at np 2 and 4:
  - the loader ignoring the rank (every rank takes rows 0..B): both cases
    fail; loss rel 5.0e-4 at np 2, grad rel-L2 up to 1.0;
  - the loader's step slice starting at step·B instead of step·gB: the rows
    case fails (step 0 is unaffected, so the grads case passes);
  - `comm_allreduce_avg` without the division: the grads case fails.
- NOT RUN ON THE CLUSTER. The CUDA + MPI variant follows in M3.

## 2026-12-04: B7.1 closed: `test_comm_device` on the M2000M

**Run:** `make clean`, then
`NVCC_CCBIN=/opt/gcc-14/bin/g++-14 JOBS=8 scripts/b5_check.sh` at clean
`3f588c8` (report header: `git: 3f588c8`, not dirty) on the i7-6820HQ with
the Quadro M2000M, driver 580.178.04, nvcc 12.9.86, compute-sanitizer
2025.2.1.0. This is also item 2 of ROADMAP_CUDA "Pending before sign-off".
The B5.5 bench row names `8931b97`: that commit (`eval/scores.csv` only,
two template rows) was made in the same checkout during the run, after the
build. `git diff --stat 3f588c8 8931b97` touches no code, so the tested
code is `3f588c8`.
`RESULT: PASS` (report `runs/b5/report.txt`, gitignored):

| Stage | Result | Wall time |
|---|---|---|
| B5.1 `make BACKEND=cuda test` | 38 passed, 0 failed | 278 s |
| B5.2 `make BACKEND=cuda REAL=double test` | 38 passed, 0 failed; gradcheck PASS | 319 s |
| B5.3 `make BACKEND=cuda sanitize` | memcheck 38/38; synccheck and racecheck clean | 564 s |
| B5.4 `make equiv` | PASS (smoke and small, both resume directions) | 648 s |
| B5.5 CUDA apps | all exit 0 | 11 s |

The build compiled with 0 compiler warnings (the report's only `warning:`
lines are the tests' own "overwriting the existing run" messages).

**`test_comm_device` on the GPU**, in each CUDA stage:
- float (B5.1), double (B5.2) and float under memcheck (B5.3, `ERROR
  SUMMARY: 0 errors`): `4 tests, 0 failed`:
  - `step_allreduces_device_grads`;
  - `staged_identity_is_bit_exact`;
  - `clip_reads_the_reduced_grads`;
  - `train_run_and_bench_broadcast_device_params`.
- So, on the M2000M, `cudaPointerGetAttributes` reports
  `cudaMemoryTypeDevice` for the grads passed to `comm_allreduce_avg` and
  the params passed to `comm_broadcast`, and host memory for the
  `comm_allreduce_sum_double` scalar.
- The host-staging path in miniature is bit-exact against no staging, and
  the clip reads what the collective wrote.

This replaces the withdrawn inference in the "B7.1 GPU check still
pending" entry with a recorded run. **B7.1 is done.** The B7.1 decision
(host staging, D-M12) is unchanged.

The same run re-confirms the suite, `sanitize` and `make equiv` after the
stub-helper removal in `src/ops/cuda_common.cuh`. The values B6.2
recorded are reproduced: `make equiv` 100-step val rel smoke 3.360e-03,
small 1.692e-09; `test_equiv_ops` `softmax_xent_forward` probs rel-L2
4.25e-08 (tol 1e-06) and `attention_forward` att 1.79e-07 (tol 1e-05).

## 2026-12-04: M2.2 multi-rank training, resume and abort tests

- **Change (tests only; no library code changed):**
  - `tests/mpi/mpi_train_util.h` (new): the shared fixture, which is
    `test_mpi_train`'s M1.3 fixture moved here: tiny model, a 241-token
    periodic stream written by rank 0, batch 2 per rank, 20 steps. It also
    has `det_columns` and `remove_run_dir`, and `RefRun`, a single-process
    reference at the same global batch. `RefRun` uses loader rank 0 of world
    1 and makes no comm call. It follows `train_step`'s order without the
    allreduce: zero, forward, backward, `lr_at`, `clip_grad_norm`,
    `adamw_update`. Its validation is `evaluate`'s mean without the
    allreduce.
  - `test_mpi_train` gains the §6.2 cases 1, 3, 5 and 6 (8 cases in all):
    - (1) two identical runs give identical `log.csv` values (timing
      columns excluded) and an identical `ckpt_20.bin`;
    - (3) only rank 0 writes run files. Each rank trains with its own
      `out_dir`, so a file from any other rank appears in that rank's
      directory. The directories are removed at the end. This case runs
      first: a second writer otherwise collides with rank 0 on a shared run
      directory in a later case and aborts there first;
    - (5) with validation every 5 steps, the final validation loss is
      bit-identical on every rank, and rank 0's log has 4 validation rows
      ending in it;
    - (6) against `RefRun`: step-1 loss rel < 1e-4, and validation after 20
      steps within 1% (ROADMAP §10).
  - `test_mpi_resume` (new):
    - (1) same world: `ckpt_20` and the steps 11–20 log values are identical
      to the uninterrupted run;
    - (2) across world sizes at the same gB: a `RefRun` checkpoint at step
      10 (written by rank 0; world 1, batch gB) is resumed by `world` ranks
      at batch gB/world. The final checkpoint's loader position, step,
      tokens_seen and gB equal the uninterrupted `world`-rank run's exactly,
      and validation is within 1%;
    - (3) the MPI build's `ckpt_20` loads with `checkpoint_load` into a model
      that uses no comm.
  - `xfail_mpi_abort` (the §6.2 `test_mpi_abort`): rank 1 CHECK-fails after
    `comm_init` while the others wait in `comm_barrier`. It must exit
    non-zero before the timeout with the planted message (D-M8).
- **Decisions:**
  - The abort test is an expected-failure program (M1.4's mechanism), named
    `xfail_mpi_abort` rather than `test_mpi_abort`, because `test_mpi_*`
    programs must pass.
  - Resume across world sizes runs within one launch: the world size cannot
    change inside a launch, so the single-process `RefRun` checkpoint stands
    in for "the other world size". np 2 → np 4 in two launches is left to
    M5.3 on the cluster.
  - Portability (case 3) is checked inside the MPI build. `checkpoint.cpp`
    has no COMM-dependent code; an MPI checkpoint read by the serial binary
    is left to M2.3's `make equiv EQUIV_B=mpi`.
- **Measured** (container: Intel Xeon @ 2.30GHz, 4 cores; OpenMPI 4.1.6,
  mpirun with --oversubscribe; one node × np ranks; CPU):

  | build | np (gB) | step-1 loss rel vs single process | val after 20 steps: MPI vs single process (rel) | cross-world resume val rel |
  |---|---|---|---|---|
  | release float | 2 (4) | 0 | 1.975103 vs 1.975103 (8.5e-09) | 1.0e-08 |
  | release float | 4 (8) | 0 | 1.900057 vs 1.900057 (0) | 7.4e-09 |
  | release double | 2 (4) | 3.8e-16 | 1.975104 (1.1e-16) | 0 |
  | release double | 4 (8) | 1.3e-16 | 1.900057 (0) | 1.2e-16 |
  | debug float | 2 / 4 | 0 / 0 | 2.8e-09 / 1.6e-08 | 8.5e-09 / 2.0e-08 |
- **Checks:** after removing `build/release-cpu-mpi-{float,double}`:
  - `make COMM=mpi test`: 35 passed (V1);
  - `make COMM=mpi test-mpi`, `make COMM=mpi REAL=double test-mpi` and
    `make COMM=mpi MODE=debug test-mpi`: each "12 passed, 0 failed" at np 2
    and 4 (V2). That is test_mpi_comm 18/18, test_mpi_resume 3/3,
    test_mpi_shard 2/2, test_mpi_train 8/8, and both expected failures;
  - serial `make test`: 35 passed;
  - each new program finished in about 1 s at np 4 (D-M15's limit is one
    minute; container time, not a result).
- **Mutation checks**, each restored and touched; each caught at np 2 and 4:
  - rank 1 also leading (`lead = rank <= 1`, so rank 1 writes logs,
    manifest and checkpoints): `only_rank_0_writes_run_files` reports "rank
    1 created .../rank1";
  - resuming one loader step past the checkpoint: both resume cases fail
    (the `ckpt_20` bytes, and the loader position);
  - the loader ignoring the rank: `test_mpi_train` (6), `test_mpi_resume`
    (2) and `test_mpi_shard` fail;
  - the abort program's rank 1 not failing: it exits 1 without the expected
    text, and the target fails.
- NOT RUN ON THE CLUSTER.

## 2026-12-04: M2.3 multi-rank `dump_step` and `make equiv EQUIV_B=mpi`

- **Change:**
  - `dump_step` (`src/train/dump_step.cpp`, `include/tslm/dump_step.h`) is a
    collective. Each rank:
    - loads its rows of the first global batch (loader rank `comm_rank()` of
      `comm_size()`);
    - runs zero, forward and backward;
    - applies `train_step`'s reductions: `comm_allreduce_avg(grads)`, then
      the loss summed with `comm_allreduce_sum_double` and divided by the
      world size.
  - The dump records the **global** batch. Every rank re-reads it from the
    shared file with a world-1 loader at batch gB; no data is sent between
    ranks. Each rank checks that its own rows are its slice, and the verdict
    is agreed so that all ranks fail together. `config` holds gB, and
    `tokens`/`targets` are [gB, T]. A serial dump at batch gB therefore
    compares exactly on everything but the loss and gradients. At world 1
    the file is unchanged.
  - `apps/dump_step.cpp` calls `comm_init` and `dev_init(comm_local_rank())`.
    Rank 0 alone writes the file and prints.
  - `tests/test_equiv_tools.cpp` calls `ensure_comm()` before `dump_step`,
    which now requires `comm_init`.
  - `tests/mpi/test_mpi_dump_step.cpp` (new, np 2 and 4) checks two things:
    - at gB 8 on the smoke fixture, the dump equals a single-process step,
      using `compare_tensor_files` with the §10 bounds;
    - every rank returns the same loss and gradient bits.
  - `scripts/equiv.sh`:
    - gains `EQUIV_B=mpi` (`bin/mpi-float/`) and `EQUIV_B=mpi_cuda`
      (`bin/mpi-cuda-float/`);
    - `EQUIV_NP` (default 4) and `EQUIV_GB` (default 32) set the sides. Side
      a is serial at batch gB; side b is `EQUIV_NP` ranks at gB / NP,
      launched by `scripts/mpi_local.sh` (`MPIRUN`, `MPIRUN_FLAGS`,
      `MPI_TIMEOUT` default 3600 s per launch). The script exits 2 if gB is
      not divisible by NP;
    - `smoke` uses the committed fixture, with `val_batches` = the number of
      global batches in `smoke_val.bin` (4 at gB 32);
    - output goes to `runs/equiv-<EQUIV_B>/`.
  - `make equiv` passes `EQUIV_NP`, `EQUIV_GB`, `MPIRUN` and `MPIRUN_FLAGS`
    to the script.
- **Decisions:**
  - The global batch in the dump is rebuilt on every rank from the shared
    file, not gathered. `comm.h` has no gather; adding one would be a
    contract change, and D-M3 keeps data off the wire.
  - In MPI mode, `smoke` uses the committed fixture instead of `data/`
    (ROADMAP_MPI §6.3), so the smoke protocol runs without the dataset. The
    serial-vs-CUDA modes are unchanged.
- **Measured:** `make clean`, then
  `make equiv EQUIV_B=mpi EQUIV_NP=4` (commit `594587e` plus this change,
  which was committed as `1c1e762` with the same source). Container: Intel
  Xeon Processor @ 2.10GHz, 4 cores; OpenMPI 4.1.6, mpirun with
  `--oversubscribe`; one node × 4 ranks; CPU; global batch 32 (serial 1 ×
  32, MPI 4 × 8). The report is `runs/equiv-mpi/report.txt` (not
  committed).

  | preset | step-0 loss rel (< 1e-4) | worst grad rel-L2 (< 1e-3) | val after 100 steps: serial / 4 ranks (rel, < 1%) | resume serial→4 ranks at 90: val (rel vs serial) | resume 4 ranks→serial at 90: val (rel vs serial) |
  |---|---|---|---|---|---|
  | smoke (fixture) | 0 | 6.718e-07 (`lnf_g`) | 5.87743694 / 5.87743817 (2.093e-07) | 5.87743694 (0) | 5.87743816 (2.076e-07) |
  | small (`data/`) | 0 | 1.669e-06 (`h1.ln2_g`) | 5.91067939 / 5.91067939 (0 at 9 digits) | 5.91067939 (0) | 5.91067939 (0) |

  - Every resumed run had 10 of 10 finite losses. Each run's manifest
    confirms the geometry: `world_size` 4 with `batch_size` 8 for side b and
    a→b, and 1 with 32 for side a and b→a.
  - The `small` train-loss columns differ between the two sides (step 100:
    5.98572739 vs 5.98572738), so the identical validation values are a
    9-digit coincidence of rounding-level differences, not the same run.
  - Smoke alone (`EQUIV_PRESETS=smoke`) also passed earlier with the same
    numbers, in 48 s wall. The full run took about 15.5 min, part of it
    while other builds ran. These are container timings, not results.
- **Checks:**
  - `test_mpi_dump_step` at np 2 / 4: worst grad rel-L2 vs the single
    process at gB 8, loss rel 0 in float:
    - float: 3.589e-07 / 3.582e-07;
    - double: 6.9e-16 / 7.6e-16, loss rel 1.9e-16;
    - debug: 2.8e-07 / 3.1e-07.
  - Suite totals:

    | build | singleton suite | `test-mpi` |
    |---|---|---|
    | `make COMM=mpi` (float) | 35/35 | 14 passed |
    | `make COMM=mpi REAL=double` | 35/35 | 14 passed |
    | `make COMM=mpi` debug | 35/35 | 14 passed |
    | serial `make test` | 35/35 | n/a |

  - Mutations in `dump_step.cpp`, each caught at np 4 (the file was then
    restored and touched):
    - no `comm_allreduce_avg`: grad rel-L2 1.57;
    - no division of the loss: loss rel 3.0;
    - every rank loading rank 0's rows: the row check aborts every rank;
    - the last rank alone perturbs one gradient after the reductions:
      `every_rank_returns_the_same_dump` fails on all ranks.
  - `shellcheck scripts/equiv.sh` reports only the pre-existing SC2015 note
    on the step-0 status line.
- **Verification level:** V2 (container, one node × 4 ranks).
  - NOT RUN ON THE CLUSTER.
  - `EQUIV_B=mpi_cuda` is NOT RUN ON A GPU. Its CUDA + MPI build still
    CHECK-fails in `comm_broadcast` until M3.1 adds host staging.

## 2026-12-04: B6.4 serial re-run on `performance`

**What:** the serial W-C, W-A, W-B benchmarks re-run with the CPU governor
on `performance`, closing the item left pending by the B6.2 correction
entry. Results, commands and the table are in `docs/RUNS.md`, "Serial
re-run with the CPU governor on `performance`"; CSVs
`bench/serial_i7-6820HQ-performance_W-*.csv` (i7-6820HQ, 3 runs each,
spreads ≤ ±0.3%).

**Commit `08b71fe`, not HEAD.** The procedure assumed the serial code was
unchanged at HEAD, but the Phase M commits since then change
`src/train/train.cpp`, `src/comm/comm_serial.cpp` and the Makefile. The
run used a clean worktree at `08b71fe`: its serial code equals B6.4's
`e20ad74`, and it is the post-B6.2 CUDA rows' commit. So the governor is the
only difference from B6.4, and `scripts/speedup.sh` pairs one commit.

**Result.** Serial is 4–8% faster on `performance` (W-A 3987.2 → 3763.7 ms,
W-B 11463.0 → 10983.6 ms, W-C 27.73 → 25.55 ms). Like-for-like speedups
against `bench/cuda_post-b62_W-*.csv` (Quadro M2000M, driver 580.178.04,
CUDA attention full-tile): **W-A 20.7×, W-B 24.0×, W-C 10.3×**. They
supersede 21.9×, 25.0×, 11.2× as the comparable figures; every earlier CSV
and table stays as committed.

**Discarded attempt.** The same run earlier that morning (before a
reboot) measured serial 16–19% *slower* than `powersave` (W-A 4627.2 ms).
No thermal throttling (counts 0, package ≤ 57 °C), same compiler and
flags, but an active desktop (`btop`, `gnome-shell`, load 0.5 before the
start), which lowers this CPU's single-core turbo; the serial `small`
steps in that morning's `make equiv` (about 4,610 ms) were equally slow,
while the B6.5 budget run the night before, also on `performance`, logged
3888 ms. ROADMAP §12 requires an idle machine, so those rows were not
committed. After a reboot with the desktop idle the run above was made.

**Also noted:** serial `peak_mem_MB` (`ru_maxrss`) reads higher than in
B6.4 at the same code (W-A 1594.6 vs 1375.3 MB); not investigated, not
used by any speedup.

**B6.4 is complete** (ROADMAP_CUDA §8 status table).

## 2026-12-04: M2.4 MPI bench tooling (`bench.sh` NP/SCALING/LAUNCH, `bench_allreduce`)

- **Change:**
  - `scripts/bench.sh` gains `NP`, `SCALING=strong|weak` and `LAUNCH`.
    With `NP` unset nothing changes.
    - With `NP`, `bench` runs under `LAUNCH` (default
      `scripts/mpi_local.sh -np $NP`, with `MPI_TIMEOUT` defaulting to
      3600 s), and `BIN`/`VERSION` default to `bin/mpi-float`/`mpi`.
    - The CSV is `<version>[_<tag>]_<W>_np<N>_<scaling>.csv`
      (ROADMAP_MPI §7 item 2).
  - `apps/bench_allreduce.cpp` plus its library side,
    `include/tslm/allreduce_bench.h` and `src/train/allreduce_bench.cpp`.
    - It times `comm_allreduce_avg` on each preset's `num_params_padded`
      buffer. The buffer is allocated through `backend.h`, so the CUDA +
      MPI build times the staging path.
    - It prints a table, and `--out` appends rows to a CSV with its own
      header.
  - Tests: `tests/test_allreduce_bench.cpp` (singleton; 36 programs in the
    suite now) and `tests/mpi/test_mpi_allreduce_bench.cpp` (np 2 and 4).
  - `docs/PROFILE_MPI.md`: the skeleton, with the method only and no
    numbers.
  - README: an "MPI benchmarks" section.
- **Decisions:**
  - **Strong-scaling batch:** ROADMAP_MPI M2.4 writes `32 / NP`. `bench.sh`
    uses the workload's own batch / NP, which is 32 / NP for W-A and W-B
    and 4 / NP for W-C, and CHECKs divisibility. Weak scaling gives each
    rank the workload's batch (§7 item 5).
  - **`LAUNCH` is a whole command prefix**, word-split, and the default
    includes `-np $NP`. This lets a Slurm job use `LAUNCH=srun`, where the
    allocation sets the rank count.
    - Because `LAUNCH` and `NP` can then disagree, every new row's `ranks`
      column must equal `NP`. Otherwise `bench.sh` deletes the row that
      `bench` just appended and fails.
    - A mismatched launch was checked to leave the CSV byte-identical.
  - **`bench_allreduce` timing:**
    - Each repetition is barrier, then a clock read around one
      `comm_allreduce_avg` on every rank.
    - The per-rank times are gathered outside the timed region, and the
      repetition counts the slowest rank. The median, min and max are over
      the repetitions after the warmup.
    - The buffer holds `k mod 16`, whose average is exact for any world
      size up to 2^20, so a wrong collective is caught by a CHECK at the
      end.
    - `algbw_GBps` = bytes / median, and 0 at world 1, where nothing is
      sent.
    - The six presets are read from `configs/` by name.
- **Checks:**
  - Mutations, each caught by `test_mpi_allreduce_bench` at np 2; both
    files were restored and touched:
    - `comm_allreduce_avg` without the division: the buffer CHECK fires;
    - no gathering of the per-rank times:
      `every_rank_reports_the_same_times` fails.
  - `bench.sh` error paths: `NP=3` on W-A (32 not divisible), an unknown
    `SCALING`, and the `LAUNCH`/`NP` mismatch.
  - Runs, to the scratchpad and `runs/` only:
    - W-C serial (unchanged path), at np 2 strong (2 × 2) and weak (2 × 4);
    - W-A at np 2 strong (2 × 16; global batch 32, `world_size: 2` in the
      manifest);
    - `bench_allreduce` at np 2 over all six presets.
  - The times are container times: not recorded, not quoted (§7 item 10).
  - Suites:

    | build | singleton suite | `test-mpi` |
    |---|---|---|
    | `make COMM=mpi` (float) | 36/36 | 16 passed |
    | `make COMM=mpi REAL=double` | 36/36 | 16 passed |
    | `make COMM=mpi` debug | 36/36 | 16 passed |
    | serial `make test` | 36/36 | n/a |

  - `make BACKEND=cuda` and `make BACKEND=cuda COMM=mpi` compile
    warning-free (nvcc 12.0, compile only).
  - `shellcheck scripts/bench.sh` is clean.
- **Verification level:** V2 (container, one node × 2 ranks).
  - NOT RUN ON THE CLUSTER.
  - `bench_allreduce` in the CUDA builds is NOT RUN ON A GPU. The CUDA +
    MPI collective needs M3.1's staging.

## 2026-12-04: `eval/scores.csv` milestone labels follow the RUBRIC convention

**Change:** the `milestone` column of `eval/scores.csv` now uses
`<version>-<preset>-step<step>` (`eval/RUBRIC.md`) throughout:
`serial-small-2400` → `serial-small-step2400` (the 20 P6.3 rows),
`cuda-small-56620` → `cuda-small-step56620` and `cuda-base-56620` →
`cuda-base-step56620` (the two template rows). Only that column changed;
every score, rater and note is byte-identical (checked by diffing columns
2–7). `docs/RUNS.md`'s scoring table uses the new serial label. Earlier
DECISIONS entries and `docs/STATUS.md` keep the old label as history.
**Why:** the B6.5 docs and ROADMAP_CUDA name the CUDA milestones
`cuda-<preset>-step<k>`; one convention for every milestone.

## 2026-12-04: M3.1 CUDA + MPI host staging (`comm_mpi.cpp`, `test_mpi_device_cuda`)

- **Change:**
  - `src/comm/comm_mpi.cpp`, CUDA builds (D-M12, ROADMAP_MPI §4.3):
    - `comm_broadcast`: the root does `copy_d2h` into one host
      `std::vector<real_t>`, then `MPI_Bcast` of that buffer; the other
      ranks then `copy_h2d`.
    - `comm_allreduce_avg`: `copy_d2h`, then the in-place `MPI_Allreduce`
      SUM and the division by the world size on the host, then `copy_h2d`.
      The allreduce and the division are the same code as the CPU build, so
      both average identically.
    - The buffer is sized by the first multi-rank device collective with
      n > 0, never reallocated, and freed in `comm_finalize`. A larger later
      request CHECK-fails, naming both sizes. The size-1 and n = 0
      short-circuits come first, so singleton runs never stage.
    - The "not implemented" CHECKs are gone. `mpi_real_t` lost its
      `[[maybe_unused]]`.
  - `tests/mpi/test_mpi_device_cuda.cpp` (new, CUDA builds only), three
    cases:
    - model params and grads are device pointers. A broadcast from rank 0
      gives every rank a seed-initialised model's params bit for bit, and a
      device allreduce of exact values gives the hand-computed average;
    - an inexact staged average equals a host reduction bit for bit at np 2
      (a + b = b + a). At np > 2 it is within rel 1e-6 of a double
      reference. Every rank holds identical bits;
    - smaller later requests reuse the buffer.
  - `tests/mpi/xfail_mpi_staging_cuda.cpp` (new, CUDA builds only): a
    request of 17 reals after one of 16 must abort with the staging
    message.
  - Makefile:
    - the `_cuda` filter now also applies to the xfail programs;
    - `test_mpi_device_cuda.o` gets the CUDA include path.
  - Device memory for the existing tests:
    - `tests/mpi/test_mpi_comm.cpp`: the real_t collective cases use
      `test::DevBuf` (host memory in CPU builds), and the base-sized case
      runs first among them;
    - `tests/mpi/test_mpi_allreduce_bench.cpp`: the small-preset case runs
      first;
    - `apps/bench_allreduce.cpp`: measures presets largest first.
  - README: the CUDA + MPI status.
- **Decision:** order the requests, keep the buffer rule.
  - D-M12 and §4.3 fix the staging buffer at the first request. In the apps
    that is `num_params_padded` (the broadcast), so every later request
    fits.
  - Test programs and `bench_allreduce` make several requests of different
    sizes in one process, so they now make their largest request first.
    The rule was not weakened (no growth, no reallocation), and the order
    is documented in each file.
- **Checks (container, CPU only; no GPU):**
  - CPU MPI build, the staging code not compiled in:

    | build | singleton suite | `test-mpi` (np 2, 4) |
    |---|---|---|
    | `make COMM=mpi` (float) | 36/36 | 16 passed |
    | `make COMM=mpi REAL=double` | not run | 16 passed |
    | `make COMM=mpi` debug | not run | 16 passed |
    | serial `make test` | 36/36 | n/a |

    The `_cuda` programs are correctly absent from these builds.
  - Compile only, warning-free, with nvcc 12.0, every app plus all 49 test
    and xfail binaries: `make BACKEND=cuda COMM=mpi` and
    `make BACKEND=cuda COMM=mpi REAL=double`; also `make BACKEND=cuda`.
  - The staging logic on the CPU, a scratch harness that was not
    committed:
    - `comm_mpi.cpp` was compiled with `-DTSLM_BACKEND_CUDA` and linked
      against the CPU backend, where `copy_d2h`/`copy_h2d` are memcpy;
    - `test_mpi_comm`, `test_mpi_shard`, `test_mpi_train`,
      `test_mpi_dump_step` and `test_mpi_allreduce_bench` all pass at np 2
      and 4;
    - `xfail_mpi_staging_cuda`'s logic aborts with "request of 17 reals
      exceeds the staging buffer of 16 reals";
    - two mutations in that harness, removing the non-root `copy_h2d` of
      the broadcast and the `copy_h2d` after the allreduce, each fail 3
      `test_mpi_comm` cases.
- **Verification level:** V0 (CUDA + MPI compiles), plus V2 for the CPU
  build and for the staging logic as above.
  - NOT RUN ON A GPU: `test_mpi_device_cuda`, the CUDA + MPI suite (a) and
    `test-mpi` at np 2 on the M2000M (V3) are open.
  - NOT RUN ON THE CLUSTER.

## 2026-12-04: CUDA Complete gate signed off (ROADMAP_CUDA §12)

**Signed off at `30aed7a`** on the M2000M machine: i7-6820HQ, Quadro
M2000M, driver 580.178.04, nvcc 12.9.86, compute-sanitizer 2025.2.1.0. Every
box in ROADMAP_CUDA §12 is ticked, with **one recorded exception**: the
two-rater scores of the B6.5 samples (`cuda-small-step56620`,
`cuda-base-step56620`) are pending. The samples are written and their
`eval/scores.csv` rows are templated. The team decided at sign-off to let
them stay pending; they do not block Phase M.

**Re-verified at the sign-off commit.** The Phase M commits since the last
full GPU run (`3f588c8`) changed shared code (`src/train/train.cpp`, the
comm layer, the Makefile; M2.1–M2.4), so the gate's checks were re-run at
HEAD from a clean build:
- `make clean`, then `NVCC_CCBIN=/opt/gcc-14/bin/g++-14 JOBS=8
  scripts/b5_check.sh`. Report header `git: 30aed7a` (not dirty),
  `RESULT: PASS`, 0 compiler warnings:

  | Stage | Result | Wall time |
  |---|---|---|
  | `make BACKEND=cuda test` | 39 passed, 0 failed | 253 s |
  | `make BACKEND=cuda REAL=double test` | 39 passed, 0 failed; gradcheck PASS | 300 s |
  | `make BACKEND=cuda sanitize` | memcheck 39/39; synccheck and racecheck clean; every `ERROR SUMMARY: 0 errors` | 540 s |
  | `make equiv` (serial vs CUDA) | PASS: step-0 loss rel smoke 8.081e-10, small 1.184e-09; worst grad rel-L2 2.421e-06, 1.795e-06; 100-step val rel 3.360e-03, 1.692e-09; both resume directions | 566 s |
  | CUDA apps | all exit 0 | 9 s |

- CPU build unchanged: `make test` (serial, from scratch) 36 passed, 0
  failed; `test_smoke` val 5.7445 and `test_signoff` final params FNV-1a
  `0d80323551e3bb51`, the recorded values.

**Phase B results** (each from its own entry above):
- Like-for-like speedups on the same laptop, both on `performance`: W-A
  20.7×, W-B 24.0×, W-C 10.3× (B6.4 serial re-run). CUDA attention is
  full-tile; serial computes only the causal triangle.
- B6.5: 21.95× the tokens of serial in 30 minutes. One-epoch val loss
  2.0375 (`small`) and 1.6451 (`base`).
- B7.1: device-pointer readiness of `comm.h`, host staging (D-M12).

**Docs at sign-off:**
- README Status and "CUDA build" line say complete; the B6.5 commands, as
  run, are under "Long runs".
- ROADMAP_CUDA §12 is ticked; ROADMAP_MPI §9 lets M3.5/M3.6 start; CLAUDE.md
  says Phase B is complete.
- ROADMAP_CUDA's B6.5 status row stays open until the scores are in.

## 2026-12-04: M3.1 verified on the M2000M machine (V3)

**Machine:** i7-6820HQ, Quadro M2000M (4096 MiB), driver 580.178.04 (CUDA
13.0), nvcc 12.9 V12.9.86, Open MPI v5.0.9 (`nvidia-smi`, `nvcc --version`,
`ompi_info --version`, all run on this machine). Commit `1d2b910`, clean
tree; the M3.1 code is `3ab69b7`, and the later commits change only docs.

**Checks (from `make clean`; every CUDA command with
`NVCC_CCBIN=/opt/gcc-14/bin/g++-14`):**

| Command | Result |
|---|---|
| `make BACKEND=cuda COMM=mpi` | exit 0, 0 warnings (15 s, `-j8`) |
| `make BACKEND=cuda COMM=mpi test` (suite (a), singletons on the GPU) | 39 passed, 0 failed (4 min 49 s) |
| `make BACKEND=cuda COMM=mpi MPI_TEST_NP=2 test-mpi` (two ranks sharing the GPU) | 10 passed, 0 failed (32 s) |
| `make test` (serial) | 36 passed, 0 failed |

- **`test_mpi_device_cuda` at np 2:**
  - `model_buffers_are_device_memory_and_round_trip`,
    `staged_allreduce_matches_a_host_reduction` and
    `smaller_requests_reuse_the_buffer`: 3 cases, 0 failed (world 2).
- **The other device-memory programs at np 2** pass: `test_mpi_comm`,
  `test_mpi_shard`, `test_mpi_train`, `test_mpi_resume`,
  `test_mpi_dump_step` and `test_mpi_allreduce_bench`. In the CUDA build
  their `real_t` buffers are device memory, so they go through the staging
  path.
- **`xfail_mpi_staging_cuda`** aborted as expected (exit 134): "request of
  17 reals exceeds the staging buffer of 16 reals".

**Mutation checks on the GPU** (each restored with `git checkout` and
`touch`ed, then np 2 re-run: 10 passed, 0 failed):

| Mutation in `src/comm/comm_mpi.cpp` | Failing programs at np 2 (failed / cases) |
|---|---|
| no `copy_h2d` after the staged allreduce | `test_mpi_device_cuda` 3/3, `test_mpi_comm` 3/18, `test_mpi_dump_step` 2/2, `test_mpi_resume` 2/3, `test_mpi_shard` 1/2 |
| no `copy_h2d` on the non-root ranks of the broadcast | `test_mpi_device_cuda` 2/3, `test_mpi_comm` 3/18 |

In the second row, `test_mpi_train` still passes. Every rank initialises
the same seed, so a missing broadcast leaves the params equal anyway; that
case is covered by `test_mpi_comm`'s broadcast-from-root-1 check.

**Status:** M3.1's DoD is met at V3. NOT RUN ON THE CLUSTER (V4, M5). Not
run here: np 4 on one GPU (not in the DoD), and the `REAL=double`
CUDA + MPI build (compile-checked in the container only).

## 2026-12-04: M4.1 cluster job scripts (`scripts/slurm/`)

**Change.** New: `scripts/slurm/common.sh`, `build.sbatch`, `test.sbatch`,
`equiv.sbatch`, `bench.sbatch`, `train.sbatch`, `README.md` (ROADMAP_MPI.md
§4.7). Main README: one bullet. No code, Makefile, contract or test change.

**Design choices** (within §4.7; none changes a contract):
- **Launching.** `common.sh` alone knows how ranks are launched:
  - `launch` runs `timeout … srun --label` or `scripts/mpi_local.sh` (mpirun with `--tag-output` and its own timeout);
  - the timeout is the job's time left (`squeue %L`) minus 2 min;
  - so cluster scripts never carry `--oversubscribe` or the root-allow variables.
  
  `make test-mpi` and `make equiv` always use mpirun. `LAUNCHER_FLAGS` reaches them only when `LAUNCHER=mpirun`.
- **Build cleaning is per configuration.** `build.sbatch` runs `rm -rf build/<tag>`, not `make clean`, which would delete every configuration's `bin/`. Any `warning:` line fails the configuration.
- **Placement.**
  - `test.sbatch` runs the multi-rank suite packed on one node and, with two or more nodes, again with `--map-by node`. `equiv.sbatch` uses `--map-by node` so every world size crosses nodes.
  - `bench.sbatch` places `np/nodes` ranks per node (`--map-by ppr:…:node`, or `srun -N`). It writes `MACHINE_ID` = `<cluster>:<nodes>n x <rpn>r:<CPU>[:<GPU>:<driver>]` with commas removed (§7 item 1). `BENCH_PLACEMENT=spread` gives §7 item 6's one-rank-per-node rows.
- **Where CSVs go.** `bench.sbatch` writes to `bench/` only inside a Slurm job; outside one it writes to `runs/bench_dryrun/`, so container rows can never be committed by mistake.
- **Training resume.** `train.sbatch` sets `max_minutes` = time left − `TRAIN_MARGIN_MIN` (default 10). It resumes from `RUNS_DIR/RUN_NAME/ckpt_latest.bin` and exits 0 when `log.csv` has reached the manifest's `max_steps`. `TRAIN_AUTO_REQUEUE=1` (opt-in) runs `scontrol requeue` after a budget stop that made progress.
- **Not yet.** The causal-tile rows (D-M17) are added to `bench.sbatch` with M3.6.

**Dry runs** (container: Xeon @ 2.10GHz, 4 cores, Open MPI 4.1.6, nvcc 12.0 compile-only, no GPU, no Slurm). Each ran with `CLUSTER_ENV=scripts/slurm/cluster.env.local`, a gitignored file with `LAUNCHER="mpirun"`, `DATA_DIR="$PWD/data"` and `RUNS_DIR="runs/slurm-dryrun"`, at np 2, at commit f278246 plus these files. Timings were not recorded.

| Job | Result |
|---|---|
| `bash -n`, `shellcheck -x` 0.9.0 on all eight scripts | clean |
| `build.sbatch` `BUILD_SET=cpu` | 3 built, 0 failed (serial, mpi-float, mpi-double) |
| `build.sbatch` `BUILD_SET=cuda` (compile only) | 3 built, 0 failed |
| mutation: an unused variable planted in `apps/inspect_data.cpp` | `build.sbatch`: 0 built, 3 failed (warnings); restored and `touch`ed, rebuilt clean |
| `test.sbatch` `MPI_TEST_NP=2` | serial 36/36, mpi 36/36, mpi double 36/36, test-mpi np 2 8/8: 4 steps passed |
| `equiv.sbatch` `EQUIV_NPS=2 EQUIV_PRESETS=smoke` | PASS (step-0 loss rel 0, worst grad rel-L2 6.209e-07, val rel 2.348e-07); `report_np2_1n.txt` kept |
| `bench.sbatch` W-C, 1 run, np 1 and 2, weak | 4 passed: serial, mpi np 1, mpi np 2, `bench_allreduce` np 2; rows in `runs/bench_dryrun/` with the `machine_id` above |
| `train.sbatch` smoke, `TRAIN_MINUTES=0.05`, twice | fresh run stopped by its budget at step 98 with a checkpoint; second job resumed 98 → 204 |
| the same with `TRAIN_VERSION=serial` | budget stop with a checkpoint |
| with `SCRATCH_LOCAL` set | data staged, run resumed |
| run already at `max_steps` | reported complete, exit 0 |

The error paths were also checked:
- a missing `cluster.env`, `__FILL_ME__` placeholders, a missing parameter, and a bad `BUILD_SET` each exit 2 with a message;
- with a fake `squeue`, the time parser handles `1-02:03:04`, `07:30:00`, `45:10` and `59`, and `UNLIMITED` stops `launch` with exit 2;
- the multi-node `mpirun` and `srun` flags were printed with `SLURM_JOB_NUM_NODES=2` and match the design.

**Found, not fixed (outside M4.1).** A checkpoint does not record which
training file it came from. Resuming a run on a different `train_data` goes
ahead silently; the loader state is applied to the new file.
`train.sbatch` keeps `DATA_DIR` fixed per run, but the check belongs in the
checkpoint/resume code (a contract change, so it needs approval).

**Status:** M4.1's DoD is met at V2 (container dry runs). NOT RUN ON THE
CLUSTER (V4, M5): Slurm itself (`sbatch`, `srun`, `squeue`, `scontrol
requeue`), multi-node placement and the CUDA jobs are untested.

## 2026-12-04: M3.2 serial vs CUDA + MPI on the M2000M machine (V3)

**Machine:** i7-6820HQ, Quadro M2000M, driver 580.178.04, nvcc 12.9
V12.9.86, Open MPI 5.0.9, CPU governor `performance`. One node × 2 ranks
sharing the one GPU (allowed for V3 only, D-M13). Clean commit `f278246`,
`make clean` first; every CUDA command with
`NVCC_CCBIN=/opt/gcc-14/bin/g++-14`.

**`make equiv EQUIV_B=mpi_cuda EQUIV_NP=2`: `RESULT: PASS`** (610 s; report
`runs/equiv-mpi_cuda/report.txt`, gitignored). Side a is serial at batch 32;
side b is `bin/mpi-cuda-float/` at 2 ranks × batch 16, the same global
batch of 32. 0 compiler warnings.

| Preset | Check | Result (bound) |
|---|---|---|
| smoke | step 0 | loss rel 4.043e-10 (< 1e-4); worst grad rel-L2 2.628e-06 (< 1e-3) |
| smoke | 100 steps | val a 5.87743698, b 5.87744289, rel 1.006e-06 (< 0.01) |
| smoke | resume a→b at 90 | 10/10 finite; val rel vs a 0, vs b 1.006e-06 |
| smoke | resume b→a at 90 | 10/10 finite; val rel vs a 1.004e-06, vs b 1.701e-09 |
| small | step 0 | loss rel 1.184e-09; worst grad rel-L2 1.778e-06 |
| small | 100 steps | val a 5.91067939, b 5.91067939, rel 0.000e+00 at the printed precision |
| small | resume a→b at 90 | 10/10 finite; val rel vs a 0, vs b 0 |
| small | resume b→a at 90 | 10/10 finite; val rel vs a 1.692e-09, vs b 1.692e-09 |

Notes on the inputs:
- `smoke` uses the committed fixture `tests/fixtures/smoke_*.bin` on the MPI
  sides (equiv.sh, M2.3), so its values differ from the single-GPU
  `make equiv`.
- `small` uses `data/`. Its step-0 loss rel equals the single-GPU B5.4
  value; the 2-rank gradient sum changes the worst grad rel-L2 slightly
  (1.778e-06 vs 1.795e-06).
- Cross-build resume works both ways: CUDA + MPI at np 2 resumes a serial
  checkpoint, and serial resumes the CUDA + MPI one.

**`make BACKEND=cuda COMM=mpi sanitize`: exit 0** (661 s):
- memcheck over suite (a): 39 passed, 0 failed;
- synccheck on `test_equiv_ops`, and racecheck on `test_equiv_ops`,
  `test_matmul_tiled_cuda` and `test_attention_causal_cuda`: passed;
- every `ERROR SUMMARY: 0 errors` and `RACECHECK SUMMARY: 0 hazards`.

`test_equiv_ops` skips its largest cases under the sanitizer
(`TSLM_EQUIV_WORK_CAP`), as in the single-GPU `make sanitize` (B5.3). As
the DoD allows, `compute-sanitizer mpirun ...` was not run.

Also: `make test` (serial) 36 passed, 0 failed.

**Status:** M3.2's DoD is met at V3. NOT RUN ON THE CLUSTER (V4).

## 2026-12-04: M4.2 cluster run procedure (`docs/RUNS.md` "Cluster runs (M5)")

**Change.** New `docs/RUNS.md` section "Cluster runs (M5)". It covers the
order of the M5 jobs with a gate for each step, naming, the determinism
and sync-check runs, how to choose `max_steps` and `max_minutes`, empty
tables for the M5.5 and M5.6 results, and what to copy back. No code,
script or contract change. It was reviewed against ROADMAP_MPI.md §7
(items 1–10) and §8 (M5.1–M5.7).

**Conventions set here** (documentation only; the team may change them
before M5):
- **Bench TAG.** One series per submission:
  - `<CLUSTER_NAME>` is the main series (largest CPU allocation packed,
    and the GPU job);
  - `<CLUSTER_NAME>-spread` is the §7 item 6 placement comparison;
  - `<CLUSTER_NAME>-gpunode` is serial on a GPU node, if its CPU differs.

  `scripts/speedup.sh` reads the last rows of a file, so one file never
  mixes geometries.
- **Run names.** `cl_<purpose>_<preset>_<version>_np<N>`, with purpose
  `budget<M>`, `full`, `deta`/`detb` or `sync`. Runs are committed under
  `docs/runs/<RUN_NAME>/`.
- **Score milestones.** Cluster runs extend `eval/RUBRIC.md`'s
  `<version>-<preset>-step<step>` with the version `<version>@<cluster>`
  (`-` in `CLUSTER_NAME` written as `_`), so they never collide with an
  M2000M milestone.
- **Fixed-budget runs (M5.5).**
  - They keep the global batch at 32 (MPI: `--batch_size 32/N`) so the lr
    is unchanged.
  - Each version's `max_steps` = floor(0.97 × M × 60,000 / its cluster W-A
    median ms) (the B6.5 rule).
  - Runs are never resumed (`--no-requeue`, `--time` = M + 20 min).
- **Large-dataset runs (M5.6).**
  - `max_steps` = epochs × the manifest's `steps_per_epoch`, fixed before
    the first job.
  - `max_minutes` is per job (`train.sbatch`).
  - `ckpt_every` = floor(15 × 60,000 / step ms); log every 50 steps,
    validate every 500.
  - All settings, including `DATA_DIR`, stay the same across jobs (the
    checkpoint does not record the training file; M4.1 entry).

**Dry runs** (container; outputs under `runs/`, not recorded as results):
- The `max_steps` formula on the committed M2000M CSVs reproduces B6.5's
  G = 9,591 (182.045 ms) and S = 437 (3,987.240 ms).
- The steps-per-epoch formula gives 56,620 (gB 32, T 256) and 1,811,848
  (gB 8, T 32). The second equals the dry-run manifest's
  `# steps_per_epoch:` line.
- The determinism pair (`train.sbatch`, smoke, np 2, 200 steps,
  `sync_check_every 1`) printed "log.csv columns 1-7 identical" and
  "ckpt_latest.bin identical".
- The plot, copy-back and `log.csv` extraction commands ran as written.
  The copy into `docs/runs/` was removed.

Every `sbatch` and `eval` line is marked cluster only.

**Status:** M4.2's DoD is met. NOT RUN ON THE CLUSTER.

## 2026-12-04: M4.3 data on the cluster (procedure)

**Change.** New section 2 "Data on the cluster (M4.3)" in
`scripts/slurm/README.md`; the following sections are renumbered 3–5. One
pointer each in `docs/RUNS.md` and `README.md`. No code or script change.

**The procedure**
- **Files in `DATA_DIR`:** `train.bin`, `val.bin`, `vocab_map.txt`,
  `meta.txt`, `vocab.json` and `merges.txt`. `eval` and the full-vocabulary
  tokenizer test also need the last two. `data/` in the checkout is a
  symlink to `DATA_DIR`.
- **Route A (download and prepare on the cluster):**
  `scripts/download_data.sh` on the login node, then `prepare_data` with
  explicit paths.
- **Route B (copy from the M2000M machine):** `SHA256SUMS` of the six
  files, `scp`, then `sha256sum -c`.
- **Reference check.** Both routes end with a check against reference
  SHA-256 values and the `meta.txt` hash lines. `meta.txt` records the
  input paths, so only its hash lines are compared.
- **Size check.** It covers:
  - 938,531,134 bytes for the six files;
  - 2,882,259,972 bytes while route A prepares;
  - checkpoints of 12 × padded params + 128 bytes (small 20.5 MB to full
    669.6 MB each; every `ckpt_<step>.bin` is kept);
  - one 937,000,992-byte copy per node in `SCRATCH_LOCAL`;
  - `df` against the cluster's own quota tool.

**Reference values.** These are the container's `prepare_data` output from
the pinned download:

| File | SHA-256 |
|---|---|
| `train.bin` | `9a1912fc…2f120b` |
| `val.bin` | `896bf1ed…a795` |
| `vocab_map.txt` | `8943c01e…bde3d` |

The full values are in the README; the `meta.txt` hash lines are
`vocab_hash_fnv1a64=dfbb9b66b38c31e0`, `train_bin_fnv1a64=8c13bedf6e94cb38`
and `val_bin_fnv1a64=4491c5cd732d6706`. The M2000M's `data/` has not been
hashed yet. The README asks for that before route B, since its B6.5 runs
must have used the same data (the same 463,833,312 train tokens are
recorded there).

**Dry runs (container).**
- Route A:
  - `download_data.sh` on the existing `data/` verified all four files
    and downloaded nothing.
  - `prepare_data` with route A's command into a scratch directory
    produced `train.bin`, `val.bin` and `vocab_map.txt` byte-identical to
    `data/` (`sha256sum -c` OK) and identical `meta.txt` hash lines.
- Route B: `cp` in place of `scp` into a scratch `DATA_DIR`, then
  `sha256sum -c SHA256SUMS`: six OK.
- The symlink and the free-space check ran as written.
- Not run: the network transfer, `srun`, and the quota tools.

**Status:** M4.3's DoD is met (procedure written; the copy and prepare
commands were dry-run locally). NOT RUN ON THE CLUSTER.

## 2026-12-04: M4.1 verified on the M2000M machine; two job-script fixes

**What:** the M4.1 job bodies run locally on the M2000M machine, outside
Slurm, through `LAUNCHER=mpirun`, adding the CUDA sets that the container
could not run.
- **Machine:** i7-6820HQ, Quadro M2000M, driver 580.178.04, nvcc 12.9.86,
  Open MPI 5.0.9.
- **Setup:** commit `554a171`, clean tree; a gitignored
  `scripts/slurm/cluster.env.local` with `GPUS_PER_NODE=1`,
  `CUDA_ARCH=sm_50`, `NVCC_CCBIN=/opt/gcc-14/bin/g++-14`,
  `LAUNCHER=mpirun`; `NP=2`.
- The commands are in `scripts/slurm/README.md`, "Local dry run". Outputs
  are under `runs/`; nothing here is a recorded result, and no timings are
  quoted.

| Job | Result |
|---|---|
| `bash -n`, all seven scripts and `cluster.env.example` | clean. `shellcheck` is not installed here (the container ran 0.9.0, clean) |
| `build.sbatch` `BUILD_SET=all` | 6 built, 0 failed (serial, mpi, mpi double, cuda, cuda+mpi, cuda+mpi double) |
| `test.sbatch` `TEST_SET=all`, np 2 | 7 steps passed. serial 36/36, mpi 36/36, mpi double 36/36, mpi `test-mpi` np 2 8/8; cuda 39/39, cuda+mpi 39/39, cuda+mpi `test-mpi` np 2 10/10 |
| `equiv.sbatch` `EQUIV_SET=all`, np 2, smoke | 2 passed. `mpi`: step-0 loss rel 0, worst grad rel-L2 6.075e-07, val rel 2.824e-07. `mpi_cuda`: 4.043e-10, 2.628e-06, 1.006e-06. Both resume directions ok; `report_np2_1n.txt` kept for each |
| `bench.sbatch`, all four versions, W-C, np 1 and 2, weak | before the fix: 6 passed, 2 failed (below); after: 8 passed, 0 failed. Rows in `runs/bench_dryrun/` with `machine_id` `m2000m-local:1n x <r>r:<CPU>[:Quadro M2000M:580.178.04]` and the right `ranks` |
| `train.sbatch` `TRAIN_VERSION=mpi_cuda`, np 2, smoke, twice | budget stop at step 301 with a checkpoint; the second job resumed 301 → 638 |
| `train.sbatch` `TRAIN_VERSION=cuda`, np 1 | budget stop at step 1018 with a checkpoint |

**Fix 1: `build.sbatch` missed nvcc warnings.** Its check grepped
`warning:` only.
- nvcc's front end writes `warning #177-D:`, and the nvcc/ptxas driver
  writes `warning :`.
- An unused variable planted in `src/ops/softmax_xent_cuda.cu` printed
  `warning #177-D`, yet the job reported "3 built, 0 failed".
- The pattern is now `[Ww]arning( #[0-9]+(-D)?)? ?:`. It matches all three
  forms and not the `-W…` flags.
- With the fix, the same mutation gives "0 built, 3 failed" for the three
  CUDA configurations. The file was restored (`git checkout`, `touch`), and
  `BUILD_SET=all` then built 6, 0 failed.
- The container's mutation was a g++ warning, which the old pattern caught.
- The earlier "0 warnings" claims made on this machine were re-scanned with
  the new pattern where the logs still exist. The gate's `b5_check` report
  (`30aed7a`) and the M3.1 and M3.2 build, suite, equiv and sanitize logs
  have 0 warnings in any form. The B6.x and B7.1 build logs are gone (the
  report was overwritten, and the scratch logs were lost in a reboot), so
  those claims were not re-checked. The gate run rebuilt the same CUDA
  sources warning-free, which covers the kernels they built.

**Fix 2: `bench.sbatch` single-process rows inherited `NP`.**
- The `serial` and `cuda` rows called `scripts/bench.sh` without clearing
  `NP`. With `NP=2` in the job's environment (as in this dry run), bench.sh
  launched 2 ranks.
- bench.sh then rejected each row (ranks 1, expected NP 2), so the job
  failed 2 of 8.
- The call now passes `NP= LAUNCH=`. Re-run with `NP=2` exported: 8
  passed, and the single-process rows have `ranks` 1.
- Under Slurm `NP` is normally unset, but a user's exported `NP` would
  have hit the same failure.

**Status:** M4.1's DoD (V2) was already met in the container; now also
dry-run on the GPU machine with the CUDA jobs. NOT RUN ON THE CLUSTER
(Slurm itself, multi-node placement, `srun`, requeue).

## 2026-12-04: M4.2 verified on the M2000M machine; one doc fix

**What:** the `docs/RUNS.md` "Cluster runs (M5)" section reviewed against
ROADMAP_MPI.md §7 (items 1–10) and §8 (M5.1–M5.7). Every command not
marked cluster only was re-run as written.
- **Machine:** i7-6820HQ, Quadro M2000M, driver 580.178.04, nvcc 12.9.86,
  Open MPI 5.0.9.
- **Setup:** commit `87f33b4`; the local `scripts/slurm/cluster.env.local`
  of the M4.1 verification. Outputs are under `runs/slurm-dryrun/`, not
  results.

| Command (section) | Printed | Doc claims |
|---|---|---|
| fixed-budget `max_steps`, CUDA and serial (§4) | `MS=182.045` → 9591; `MS=3987.240` → 437 | 9591, 437 |
| steps per epoch, full set gB 32 T 256 (§4) | 56620 | 56620 |
| `grep steps_per_epoch` of a fresh `smoke-mpi-np2` run; the matching `awk` | 1811848, 1811848 | 1811848 |
| `ckpt_every` for 182.045 ms | 4943 | 4943 |
| jobs needed | "172 min of steps, 1 jobs" | the same |
| `train.sbatch` smoke, budget 0.05 min, twice (§4) | stopped at 73, resumed 73 → 148 | container 98 → 204 (machine-dependent) |
| determinism pair, `mpi` np 2, `sync_check_every 1` (§3) | both at 200; "log.csv columns 1-7 identical", "ckpt_latest.bin identical" | the same |
| the pair with `TRAIN_VERSION=mpi_cuda`, two ranks on the GPU (added) | both at 200, no sync-check abort; both "identical" | new |
| §5 extraction: last row, median `step_ms` | `200,51200,5.56317355,260.648708`; 32.149 | runs as written |
| §6 plot and copy-back | `curves.svg` written; the copy into `docs/runs/` made, then removed | runs as written |

The §1 job lines (`build`, `test`, `equiv`) ran in the M4.1 verification
(previous entry), with all sets.

**Doc fix.** §4 said "the third prints 4943; the fourth prints '172 min…'".
In the five-command block those are the fourth and fifth lines (the third
prints 1811848); corrected.

**Also added to RUNS §3:** the `mpi_cuda` determinism command, as run here.
The "How commands are marked" note now says the commands were also run on
the M2000M.

**Review.**
- **§7:**
  - naming: items 1 and 2;
  - placement: item 6, the `-spread` series;
  - the fixed-budget procedure: items 8 and 9, global batch 32 and
    `max_steps` from each version's W-A median;
  - never quoting container or oversubscribed timings: item 10.

  Items 3–5 and 7 (the bench analysis) are left to M5.4, with the bench
  commands in `scripts/slurm/README.md`.
- **§8:** the job order and its gates follow M5.1–M5.7.
- **Observation, outside M4.2:** M5.2 asks for "all four builds (and
  `REAL=double`)". `test.sbatch` runs the CPU MPI double suite, but not a
  CUDA `REAL=double` suite. `build.sbatch` builds `BACKEND=cuda COMM=mpi
  REAL=double`. Left for the team to decide before M5.2.

**Status:** M4.2's DoD is met; now also dry-run on the M2000M, with a
CUDA + MPI determinism pair. NOT RUN ON THE CLUSTER.

## 2026-12-04: `test.sbatch` runs the CUDA `REAL=double` suite (team decision)

**Decision (team, 2026-12-04):** M5.2's "all four builds (and
`REAL=double`)" covers the CUDA builds too. The M4.2 verification above
had found that `test.sbatch` ran only the CPU MPI double suite, although
`build.sbatch` already built `BACKEND=cuda COMM=mpi REAL=double`.

**Change:**
- **`scripts/slurm/test.sbatch`:** the `cuda` set now also runs
  `make BACKEND=cuda COMM=mpi REAL=double test`, after the float singletons
  and before `test-mpi`. The double kernels and the full-model gradient
  check therefore run on the cluster GPU.
- **Docs:** the job's header comment, the `scripts/slurm/README.md` job
  table, `ROADMAP_MPI.md` (the `test.sbatch` row and M5.2) and
  `docs/RUNS.md` (job order step 3) now say so.
- No code or contract change.

**Run on the M2000M** (i7-6820HQ, Quadro M2000M, driver 580.178.04, nvcc
12.9.86, Open MPI 5.0.9; commit `71e0bd7` plus this change):
`CLUSTER_ENV=scripts/slurm/cluster.env.local TEST_SET=cuda CUDA_MPI_TEST_NP=2 bash scripts/slurm/test.sbatch`.
- `== test.sbatch: 4 steps passed, 0 failed`:

  | Step | Result |
  |---|---|
  | cuda | 39/39 |
  | cuda+mpi singletons | 39/39 |
  | cuda+mpi double singletons (new) | 39/39 |
  | cuda+mpi `test-mpi` np 2 | 10/10 |

- `test_gradcheck` in the double build: "gradcheck: PASS" for
  `gradcheck_tiny_tied` and `gradcheck_tiny_untied`.
- The log has 0 warning lines in the build.sbatch pattern.

**Status:** NOT RUN ON THE CLUSTER.

## 2026-12-04: M4.3 verified on the M2000M machine; its `data/` matches the reference

**What:** the `scripts/slurm/README.md` section 2 procedure, re-run on the
M2000M machine.
- **Machine:** i7-6820HQ, Fedora 44.
- **Setup:** commit `c0142f7`; scratch directories under `runs/`, deleted
  afterwards. `data/` was not changed.

**The open check from the M4.3 entry: the M2000M's `data/`.**
- `sha256sum -c` against the README's reference table: `OK` for
  `train.bin`, `val.bin`, `vocab_map.txt`, `vocab.json` and `merges.txt`.
- The `meta.txt` hash lines are identical: `dfbb9b66b38c31e0`,
  `8c13bedf6e94cb38`, `4491c5cd732d6706`.
- The token counts are identical: 463,833,312 train and 4,667,152 val.
- So the B6.5 runs used the reference data, and route B may copy from this
  machine.

| Step | Result |
|---|---|
| Route A 1: `DATA_DIR=data scripts/download_data.sh` | rc 0; all four inputs `[cached]` and verified against the pinned SHA-256 values; nothing downloaded |
| Route A 3: `prepare_data` with the README's command into a scratch `DATA_DIR` | rc 0, about 1 min. It printed val 4,667,152 tokens with 5,544 `<unk>` and 29,362 distinct GPT tokens |
| Route A 4: check | `sha256sum -c`: three `OK`; `meta.txt` hash lines identical |
| Route B 1–3: `SHA256SUMS`, `cp` in place of `scp`, `sha256sum -c` | six `OK`. The list was written into the scratch directory, not `data/` |
| `ln -s` link, then `sha256sum` through it | the five reference values |
| Free-space check | "space ok" |
| Size table | six files 938,531,134; the two `.txt` sources 1,943,728,838; `SCRATCH_LOCAL` copy 937,000,992. Checkpoints: smoke 4,005,632, small 20,514,944 (four runs), base 69,421,184 (`cuda_base_full`): all as in the table |

**Not run:** the network copy, `srun`, and the quota tools (`quota` is
installed here, but a laptop has no per-user quota to check).

**Status:** M4.3's DoD is met; now also verified on the M2000M. NOT RUN ON
THE CLUSTER.

## 2026-12-04: M3.5 token-grouped `embedding_backward` (D-M16), code; NOT RUN ON A GPU

**Change.**

| File | What |
|---|---|
| `src/ops/embedding_cuda.cu` | The column-owner `dwte` kernel is replaced; `dwpe` is unchanged. |
| `src/backend/cuda_internal.h`, `src/backend/backend_cuda.cu` | A 512 KiB scratch, `embedding_sort_scratch()`: `EMBEDDING_SORT_MAX_ROWS` = 65,536 uint64 keys, created once in `dev_init`. |
| `tests/test_equiv_ops.cpp` | The test changes listed below. |
| `docs/HANDOFF.md` | Tolerance note. |
| `docs/PROFILE_CUDA.md` | M3.5 measurement plan. |

No contract change: the `ops.h` signatures, layouts and file formats are
unchanged, and the serial and MPI builds are untouched.

**Deviation from D-M16's sketch (approved by the user, 2026-12-04, option 1
of three).**
- **The conflict.** D-M16 describes a scratch of "about N + V + 1 int32" and
  says "a larger N or V is a CHECK failure". `ops::embedding_backward(dwte,
  dwpe, dout, tokens, B, T, C)` receives no V, so a V-indexed histogram can
  be neither sized nor checked inside the op.
- **What was chosen.** The op sorts the unique 64-bit keys `(uint64(token)
  << 32) | n` (padded with `UINT64_MAX` to a power of two P ≥ max(N, 2))
  with a bitonic network:
  - a 2048-key shared-memory tile kernel;
  - global-memory merge stages for j ≥ tile;
  - a shared-memory merge kernel for the rest of each k.

  Then `dwte_segment_kernel` (grid N × ceil(C/128), 128 threads) lets the
  head of each token's run of rows accumulate `acc = dwte[v,c]; acc +=
  dout[n,c]` over its rows in increasing n, followed by one store. These are
  exactly serial's additions in serial's order.
- **D-M16's rules still hold.** The result is bit-exact. The grouping is
  integer-only and stable (the keys are unique, ordered by token then n).
  There are no atomics at all, nothing is allocated in the op, and the
  scratch is reached through `cuda_internal.h`. N > 65,536 is a CHECK
  failure naming the cap; there is no V limit.
- **The rejected options.**
  - A fixed V cap of 65,536: an out-of-range token could not be checked
    inside the op without a host sync, so it would write out of bounds
    silently.
  - Adding V to `ops.h`: a contract change affecting all builds, for no
    gain.

**Tolerance tightened, not loosened.** `test_equiv_ops` now checks
`embedding_backward` `dwte` and `dwpe` with `Row::EXACT`; the HANDOFF bound
is rel-L2 1e-6. The sweep gains:
- V = 1 (one segment of all N rows) and V = 2;
- N = 1025, 3000 and 4097 (padded sorts over one and several tiles, with
  global merges);
- N = 65,536 (exactly the cap).

New tests:
- `embedding_backward_tied_head`: dwte seeded with this build's head
  `matmul_backward` dW, then bit-exact vs serial, plus a repeat;
- `embedding_backward_scratch_cap` (CUDA only): 65,537 rows abort with "B*T
  = 65537 rows exceed the embedding sort scratch cap of 65536 rows".

**Verification in the container (V0; Xeon @ 2.10GHz, nvcc 12.0, no GPU).**
- **Compiles:** `make BACKEND=cuda` (float), `make BACKEND=cuda REAL=double`
  (both with all test binaries) and `make BACKEND=cuda COMM=mpi` are
  warning-free (0 `warning:` lines).
- **CPU suites:**
  - `make test`: 36 passed, 0 failed (the smoke values are unchanged: same
    suite);
  - `make test REAL=double`: 36 passed;
  - `make debug`: 36 passed;
  - `test_equiv_ops` (CPU build, both sides serial): the embedding rows are
    exact, 0.00e+00, 10 cases, and `dwte+hd` exact over 2 cases.
- **Host replay of the GPU algorithm** (a scratchpad program, not
  committed). It ran the exact launch schedule and stage logic serially,
  which is valid because the pairs of one stage are disjoint.
  - It covered 288 cases: N from 1 to 65,536 including non-powers of two and
    the tile edges 2047/2048/2049, V ∈ {1, 2, 32, 10000}, C ∈ {1, 3, 16}.
  - Keys were strictly sorted before N with padding after, and dwte was
    bit-identical to serial in every case.
  - Mutations, each caught: reversing the order within a token gave 163
    mismatches; flipping the bitonic direction rule crashed (padding keys
    sorted first).

**NOT RUN ON A GPU.** Left open until the M2000M (V3) output is back:
- `test_equiv_ops` bit-exact on the GPU;
- the CUDA suite in float and double;
- `sanitize` (including racecheck and synccheck on the shared-memory sort);
- `make equiv`;
- the before/after profile and bench CSVs (`docs/PROFILE_CUDA.md`, M3.5).

## 2026-12-04: M3.5 verified on the M2000M (V3)

**What:** the M3.5 kernel (`214de92`, tested at the merge `e35e46a`) run on
the GPU.
- **Machine:** Quadro M2000M (sm_50), driver 580.178.04, nvcc 12.9.86;
  i7-6820HQ, governor `performance`.
- **Builds:** clean, with `NVCC_CCBIN=/opt/gcc-14/bin/g++-14`; 0 compiler
  warnings in any build log.

**DoD checks**

| Check | Result |
|---|---|
| `test_equiv_ops` `embedding_backward` | `dwte` and `dwpe` exact, worst 0.00e+00 over 10 cases, repeat bit-identical, in float and double. `dwte+hd` (tied head) exact over 2 cases, repeat bit-identical |
| `embedding_backward_scratch_cap` | ok (65,537 rows hit the CHECK) |
| `make BACKEND=cuda test` | 39 passed, 0 failed |
| `make BACKEND=cuda REAL=double test` | 39 passed, 0 failed; gradcheck PASS, tied and untied |
| `make BACKEND=cuda sanitize` | memcheck 39 passed, 0 failed; synccheck on the full `test_equiv_ops` sweep passed; racecheck on `test_equiv_ops`, `test_matmul_tiled_cuda` and `test_attention_causal_cuda` passed, 0 hazards. Every `ERROR SUMMARY` is 0 errors |
| `make equiv` (serial vs CUDA, smoke and small) | PASS. These are the gate's values digit for digit (step-0 loss rel 8.081e-10 / 1.184e-09; worst grad rel-L2 2.421e-06 / 1.795e-06; 100-step val rel 3.360e-03 / 1.692e-09), as expected: both kernels are bit-exact vs serial |
| CPU `make test` | 36 passed, 0 failed |

**Measurement** (the B6.2 procedure; details in `docs/PROFILE_CUDA.md`,
M3.5):
- **Before:** `3cbf3f4` in a separate worktree.
- **After:** `e35e46a`.
- **Same conditions:** both clean builds, run back to back.
- **Profiles:** `docs/profile/cuda_W-A_nvprof_m35_{before,after}.txt`.
  `embedding_backward` went from 4.473 to 0.560 ms per W-A step.
- **CSVs:**
  - `bench/cuda_pre-m35_W-{A,B}.csv`;
  - `bench/cuda_post-m35_W-{A,B}.csv`;
  - `bench/cuda_pre-m35-repeat_W-{A,B}.csv`, the before binary re-run
    after the after rows (A-B-A), because the unchanged kernels had slowed
    by 0.4–1.4% between the runs.
- **Medians:**
  - W-A: 174.762 → 172.035 ms (repeat 175.695);
  - W-B: 453.584 → 452.314 ms (repeat 456.130).

  That is about 3 ms per step, between −1.27 and −3.82 ms depending on the
  "before" row.
- The B6.4 and post-B6.2 CSVs are unchanged.

**Tool fix.** `scripts/nvprof_ops.awk` attributed only the old
`embedding_dw(te|pe)_kernel` names. The four new kernels showed as "other
project kernel", so `embedding_backward` read 0.065 ms. They are now
matched as `embedding_cuda_cu.*(sort_tile|merge_global|merge_tile|dwte_segment)_kernel`,
which is anchored on the file so other files' kernels cannot match. The
after profile was regenerated with the fix, and the cuBLAS window check
still reads 0 violations, PASS. Its `git:` line reads `-dirty` only because
of this awk edit.

**Status:** M3.5's DoD is met at V3. The ROADMAP_MPI §12 gate item "M3.5
and M3.6 verified on a GPU" stays open until M3.6.

## 2026-12-04: M3.6 `ATTENTION=cublas|causal` build option (D-M17), code; NOT RUN ON A GPU

**Change.** A compile-time option makes the model's attention use the B6.3
causal-tile products.

| File | What |
|---|---|
| `Makefile` | `ATTENTION ?= cublas`; `causal` adds `-DTSLM_ATTENTION_CAUSAL` and `-causal` to the build tag, and `causal-` to the app directory prefix (`bin/cuda-causal-<real>/`, `bin/mpi-cuda-causal-<real>/`, `bin/cuda-causal-debug-float/`, ...). The target stamp records the mode. The app-directory uniqueness check now includes both modes. `ATTENTION=causal` with `BACKEND=cpu` is a `$(error)`, except for the goal `equiv`, whose script builds the serial side itself. `make equiv` passes `ATTENTION` through. |
| `src/ops/attention_cuda.cu` | Under `TSLM_ATTENTION_CAUSAL`, `ops::attention_forward/backward` call `causal::attention_*`; the cuBLAS bodies are compiled only in the default build. |
| `include/tslm/build_config.h`, `src/common/build_config.cpp` | `BUILD_ATTENTION` (`cublas`, `causal`, or `triangular` on CPU); an `#error` for the define without CUDA. CUDA builds append ` attention=cublas|causal` to `build_description()`. |
| `src/train/bench.cpp`, `apps/bench.cpp` | `build_version()` returns `cuda_causal` / `mpi_cuda_causal` in causal builds. `bench` refuses a `--version` whose `_causal` suffix disagrees with the build. |
| `apps/bench_attention.cpp` | In a causal build, `--impl` defaults to `causal`, `cublas` is refused (that build has no cuBLAS attention), and rows keep version `cuda_causal`. |
| `tests/test_build.cpp`, `tests/test_bench.cpp`, `tests/test_equiv_ops.cpp` | The mode reaches the code and the version. The new `attention_causal_build_wiring` test (causal builds only) checks that `ops::` out/att/dqkv are bit-identical to `causal::`. |
| `scripts/equiv.sh`, `scripts/speedup.sh`, `scripts/profile_cuda.sh` | `ATTENTION=causal` for `equiv` (side b only; output `runs/equiv-causal/`, `runs/equiv-mpi_cuda-causal/`) and `speedup` (expects `cuda_causal` rows; the table states the mode). `profile_cuda.sh` refuses causal binaries. |
| `scripts/slurm/*` | Versions `cuda_causal` and `mpi_cuda_causal` (`common.sh`), built by `build.sbatch` and benched by default with a GPU (`bench.sbatch`; no extra `bench_allreduce`); `TEST_ATTENTION` and `EQUIV_ATTENTION` in `test.sbatch` and `equiv.sbatch`; `TRAIN_VERSION=cuda_causal` in `train.sbatch`. |
| `README.md`, `scripts/slurm/README.md`, `docs/RUNS.md`, `docs/PROFILE_CUDA.md` | Usage, outputs and the measurement plan. |

**Decisions within D-M17.**
- **Manifest record.** The mode is recorded in the `# build:` line
  (`backend=cuda comm=serial real=float mode=release attention=causal`), not
  as an `attention=` config line. A manifest's non-`#` lines are a config
  that `--config` reloads, and an `attention` key there would be an unknown
  key. The same line reaches the eval and samples headers. CPU builds' build
  line is unchanged. The default CUDA build's line gains `attention=cublas`
  (text only).
- **Rebuild.** The target stamp now ends in `attention:<mode>`, so every
  existing configuration rebuilds once.
- **Untouched.** `bench_matmul` and `bench_allreduce` keep
  `build_version()`, so from a causal build their version carries `_causal`;
  their own work does not depend on the mode.
- **No contract change.** The `ops.h` signatures, layouts, log and
  checkpoint formats are unchanged, and checkpoints load in both modes.

**Verification in the container (V0).** OpenMPI 4.1.6, nvcc 12.0, no GPU;
results in the M3.6 report.

**Still open (V3, on the M2000M):**
- in `ATTENTION=causal`: the CUDA suite in float and double, `sanitize`,
  `make equiv` (smoke and small), `test-mpi` and `make equiv
  EQUIV_B=mpi_cuda` at np 2;
- the W-A and W-B CSVs of both modes;
- the model-level gain in `docs/PROFILE_CUDA.md`.

Until then: NOT RUN ON A GPU.

## 2026-12-04: Checkpoints record the train/val data hashes (contract change, approved)

**Problem.** A checkpoint recorded seed, batch, `seq_len` and the loader
position, but nothing about the data. A resume on another token file went
ahead silently: it continued a different run from the old position, and the
earlier M4.1 dry run hit exactly this case.

**Approval.** The user approved this change on 2026-12-04, with the design
that leaves every earlier checkpoint loadable and resumable.

**Change.**

| File | What |
|---|---|
| `include/tslm/checkpoint.h`, `src/train/checkpoint.cpp` | Header bytes 112..119 hold the train file's hash, 120..127 the val file's; 0 = not recorded. These were "reserved, zero", so every earlier checkpoint reads as "not recorded". The version stays 1. The hashes are not in `payload_hash`. |
| `include/tslm/dataset.h`, `src/data/dataset.cpp` | `DataLoader::content_hash()`: FNV-1a 64 over the whole mapped token file (header + tokens), the same value `prepare_data` writes to `meta.txt` as `train_bin_fnv1a64` / `val_bin_fnv1a64`. Checked on the reference `data/`: `8c13bedf6e94cb38` and `4491c5cd732d6706`, equal to its `meta.txt`. |
| `src/train/train.cpp` | Rank 0 hashes both files at start-up. One `comm_allreduce_sum_double` of 4 host doubles (each hash as two 32-bit halves, other ranks adding 0, so the sums are exact) gives every rank the values, so all ranks take the same resume decision before the parameter broadcast. Every rank makes the call, whatever its rank. Checkpoints record the hashes. |
| `src/train/train.cpp` (resume) | A recorded hash that differs from the current file stops the run with both values, unless `allow_data_change=1`, which logs a warning and continues. A zero (unrecorded) hash is not checked, with a warning from rank 0. |
| `include/tslm/config.h`, `src/common/config.cpp` | New key `allow_data_change` (0 or 1, default 0). |
| `src/train/manifest.cpp`, `include/tslm/train.h` | `# train_data_fnv1a64:` / `# val_data_fnv1a64:` lines in `manifest.txt`. |
| Tests | Listed below. |
| `README.md`, `ROADMAP.md` §9 | The resume data check and the new key. |

**Tests.**
- `test_checkpoint`:
  - the round trip of both fields;
  - the reserved-byte rejection case becomes "bytes 112..127 now load as the hashes";
  - new `resume_checks_data_hashes`:
    - the checkpoint and the manifest record `content_hash()`;
    - a copy at another path hashes the same, resumes, and is bit-exact;
    - other train data aborts, and so does other val data;
    - `allow_data_change=1` runs and records the new hash;
    - a checkpoint with bytes 112..127 zeroed (the pre-change format) resumes and reproduces `ckpt_20` byte for byte, and also resumes on other data, since nothing is recorded to check.
- `test_config`: the `allow_data_change` key.
- `test_comm_device`: the broadcast still precedes every step. In `train_run` it is now preceded only by the 4-value host-double hash exchange, which the test pins.
- `tests/mpi/test_mpi_resume.cpp` case (4): every rank's own hash equals the checkpoint's, and a pre-change checkpoint resumes bit-exact at np 2 and 4.
- New `tests/mpi/xfail_mpi_data_hash.cpp`: a resume on other data at np 2 and 4 stops every rank with the expected message (no timeout).
- `mpi_train_util.h`: `RefRun::save` records the hashes as `train_run` does.
- **Mutation checks**, each caught by `test_checkpoint`, then restored and touched:
  - the mismatch check disabled;
  - the train hash not recorded;
  - the low halves dropped from the hash exchange.

**Impact on the four builds.** Serial, CUDA, serial + MPI and CUDA + MPI
share `checkpoint.cpp` and `train.cpp`, so all four read and write the same
header. Old checkpoints load and resume in every build.

| Change | Effect |
|---|---|
| Old binaries | A binary built before this change rejects a new checkpoint ("nonzero reserved header bytes"); rebuild it. |
| `eval`, `generate`, `eval_loss` | Ignore the new fields. |
| `log.csv` format | Unchanged. |
| Payload and payload hash | Unchanged, so bit-exact resume is unaffected. |
| Bench | Does not hash: `run_bench` does not go through `train_run`. |
| Training start-up | Rank 0 reads both token files once more; the time is not recorded here. |
| Manifests | Gain two `#` lines and the `allow_data_change=0` config line. They still reload with `--config`. |

**Cluster use (M5.6).** Node-local staging copies the data to a new path in
each job. The hash is of the content, so those resumes pass, and a job
pointed at the wrong `DATA_DIR` stops at start-up instead of training on it.

## 2026-12-05: The cluster is two laptops without Slurm: hostfile mode (M5.1 prep); NOT RUN ON THE CLUSTER

**Reported by the user (unverified until the M5.1 survey):**
- two laptops on one LAN, each with an Intel i7-6820HQ, a Quadro M2000M and Fedora 44;
- no scheduler;
- a password-less MPI account, the same on both machines, reachable by ssh in both directions;
- identical `/etc/hosts` files.

The facts, and what each one means for operation, are in
`scripts/slurm/CLUSTER_INFO.md` (first written as `docs/CLUSTER_INFO.md`, then
moved at the user's request so that cluster specifics live only in
`scripts/slurm/`, CLAUDE.md §1.7). Host names and the account name stay out of the
repository (CLAUDE.md §1.7): they go in `scripts/slurm/hostfile` and
`cluster.env`, both gitignored.

**Decision (user, 2026-12-05): stay with hostfile mode, no Slurm.** Slurm could
be installed on the two machines. It would not remove any cross-node
requirement (shared filesystem, matching software, firewall, interface
choice), and it would add daemons, MUNGE and root administration.

**Changes (`scripts/slurm/`, `scripts/mpi_local.sh`):**
- **`cluster.env`:**
  - new parameter `HOSTFILE`: an OpenMPI hostfile, `""` on a Slurm cluster;
  - the Slurm-only parameters are `""` in hostfile mode;
  - `CORES_PER_NODE` and `GPUS_PER_NODE` are now validated.
- **`common.sh`, hostfile mode:**
  - requires `LAUNCHER=mpirun`, and that this node is listed in the hostfile;
  - `NODES` (default 1) and `NP` (default `CORES_PER_NODE` × `NODES`) give the geometry;
  - writes a per-job hostfile with this node first, so rank 0 and the run files stay here; it is removed when the job exits;
  - every `mpirun_flags` result carries `--hostfile` with that file;
  - `stage_data` copies to each node with one mpirun rank per node;
  - new `cluster_job` helper; the job header shows the hostfile geometry.
- **`mpi_local.sh`:** with `MPI_LOCAL_CLUSTER=1` (exported by `common.sh` in hostfile mode):
  - no `--oversubscribe`, so a launch beyond the slots fails;
  - every set `TSLM_*` variable and `NVIDIA_TF32_OVERRIDE` is forwarded with `-x`. Ranks launched over ssh do not inherit the environment, and the multi-rank tests need `TSLM_TEST_TMPDIR` on every rank.
- **Job bodies:** fixes for CUDA + MPI on more than one node, which apply under Slurm too. ROADMAP_MPI §4.7 expected only `launch` and the job header to change, so these are recorded here.
  - `test.sbatch` and `equiv.sbatch`: the default CUDA world size is the GPUs on this node × the job's nodes (it was the GPUs on this node).
  - `bench.sbatch`:
    - packed CUDA ranks take one GPU each per node, capped at the job's nodes (it packed by the job's tasks per node, which put 2 CUDA ranks on one GPU);
    - in hostfile mode, output goes to `bench/`.
  - `train.sbatch`: `mpi_cuda` defaults to one rank per GPU of the job's nodes, spread evenly over them.
- **`survey.sh --hostfile FILE`:**
  - per-node ssh probes: OS, CPU, GPU, tools on the non-interactive PATH, OpenMPI, firewalld, SELinux, the repository at the same path and commit, NTP, and the clock offset;
  - cross-node `mpirun`: `hostname`, `test_mpi_comm` at np 2 with one rank per node, and the shared-directory probe;
  - new sections: OS, network interfaces (name, state, speed, no addresses), firewall and SELinux;
  - redaction also covers the hostfile's node names and IPv4 addresses;
  - `SURVEY_MPIRUN_FLAGS` passes launcher flags.
- **`.gitignore`:** `/scripts/slurm/hostfile`.

**Verification (container: Xeon, 4 cores, OpenMPI 4.1.6; V2 on one node only):**
- **Lint:** `bash -n` and `shellcheck -x` are clean on every changed script.
- **`common.sh` in hostfile mode,** with test hostfiles:
  - `NODES=2` gives the per-job hostfile in the order this node, then the other;
  - spread gives `--map-by node`; `ppr 4 2` gives `--map-by ppr:2:node`;
  - `NODES=3` with 2 listed hosts stops with "NODES=3 but HOSTFILE lists 2 host(s)";
  - a hostfile that does not list this machine stops with a message;
  - the per-job hostfile is removed when the job exits.
- **`mpi_local.sh`:**
  - the launch line is `mpirun --tag-output -x TSLM_PROBE --hostfile <job hostfile> -np 2 ...`, and both ranks print `TSLM_PROBE=xyz`;
  - np 5 against `slots=4` fails with "not enough slots", with no oversubscription.
- **`CLUSTER_ENV=<one-node hostfile env> NODES=1 NP=4 TEST_SET=cpu bash scripts/slurm/test.sbatch`:** 4 steps passed, 0 failed:
  - `make test` 36/36;
  - `COMM=mpi test` 36/36;
  - `COMM=mpi REAL=double test` 36/36;
  - `test-mpi` at np 2 and 4 with `--hostfile`: 18/18.
- **Regression, the existing non-hostfile dry run:** `CLUSTER_ENV=scripts/slurm/cluster.env.local NP=2 TEST_SET=cpu bash scripts/slurm/test.sbatch` passed 4 steps, 0 failed (36/36, 36/36, 36/36, `test-mpi` np 2 9/9).
- **`survey.sh --hostfile`** with this container and a nonexistent second node (`SURVEY_TIMEOUT=20`):
  - exit 0, with every section present;
  - the unreachable node appears as `<node2>` with "password-less ssh to this node failed", and the cross-node `mpirun` launches fail with that reason;
  - neither host name appears in the report;
  - the new OS, interface and firewall sections print, or report the tool missing.
- **Unit check of `bench.sbatch` `nodes_for`:** `mpi_cuda` np 2 uses 2 nodes on a 2-node job and 1 node on a 1-node job; `mpi` np 8 at 4 tasks per node uses 2 nodes.

No timings were recorded. Cross-node behaviour (ssh launch, shared
filesystem, firewall) cannot be exercised in the container. NOT RUN ON THE
CLUSTER; the M5.1 survey with `--hostfile` is the first step there.

## 2026-12-04: M3.6 on the M2000M (V3): one known failure, recorded and left open (team decision)

**What:** the M3.6 `ATTENTION=causal` build (D-M17) run on the GPU.
- **Machine:** Quadro M2000M (sm_50), driver 580.178.04, nvcc 12.9.86;
  i7-6820HQ on `performance`; Open MPI 5.0.9.
- **Commit:**
  - The tests ran on `9663525`, the M3.6 commit before an accidental
    commit was removed from the branch (force-push, 2026-12-04).
  - `3b4f7bc` is the same M3.6 change on the cleaned branch.
    `git diff 9663525 3b4f7bc` only removes the four files of that
    accidental commit, none of them a build input.
  - The bench rows were re-measured from scratch at `3b4f7bc` (below).
- **Build:** `NVCC_CCBIN=/opt/gcc-14/bin/g++-14`; 0 compiler warnings in
  every build log.

**Checks** (the runtime `warning: overwriting the existing run` lines are
not compiler warnings):

| Check | Result |
|---|---|
| `make BACKEND=cuda test` (cublas, regression) | 39 passed, 0 failed |
| `make BACKEND=cuda ATTENTION=causal test` | **38 passed, 1 failed:** `test_golden`, below. `attention_causal_build_wiring` ok; gradcheck PASS |
| `make BACKEND=cuda ATTENTION=causal REAL=double test` | 39 passed, 0 failed; gradcheck PASS (tied, untied) |
| `make equiv ATTENTION=causal` (smoke, small) | PASS: step-0 loss rel 8.081e-10 / 1.184e-09; worst grad rel-L2 2.421e-06 / 1.795e-06; 100-step val rel 3.360e-03 / 1.692e-09; both resume directions |
| `make BACKEND=cuda COMM=mpi ATTENTION=causal test` | 38 passed, 1 failed (the same `test_golden` case) |
| `… test-mpi MPI_TEST_NP=2` | 10 passed, 0 failed |
| `make equiv EQUIV_B=mpi_cuda EQUIV_NP=2 ATTENTION=causal` | PASS: step-0 loss rel 4.043e-10 / 1.184e-09; worst grad rel-L2 2.628e-06 / 1.778e-06; 100-step val rel 1.006e-06 / 0; both resume directions |
| `make BACKEND=cuda ATTENTION=causal sanitize` | memcheck 38 passed, 1 failed (the same `test_golden` assertion; 0 memcheck errors in every summary); synccheck on `test_equiv_ops` passed; racecheck on `test_equiv_ops`, `test_matmul_tiled_cuda` and `test_attention_causal_cuda` passed, 0 hazards |

**Bit-identical to cuBLAS at the model shapes.**
- At smoke and small on this GPU, the causal build's step-0 gradient dumps
  (`runs/equiv-causal/*_b.tsgd`) are byte-identical to the cublas build's
  (`runs/equiv/*_b.tsgd`, from the M3.5 run). The deterministic columns of
  the 100-step `log.csv` are identical too.
- So for these products cuBLAS's sm_50 kernels evidently use the same
  ascending-k FMA chain per element.
- The golden case below is the exception (T = 8, hs = 8). There cuBLAS
  presumably chooses a different algorithm.

**The failure.** `test_golden` `tiny_untied_x10`, float causal builds only:
gradient rel-L2 1.08e-4 (h1.ln1_g), 1.04e-4 (h1.ln1_b), 1.08e-4
(h1.qkv_w) and 1.03e-4 (h1.qkv_b), against 1e-4. The AdamW ×5 variant
fails its grad-norm check at 1.7e-4.
- **Context:** the cuBLAS build reads 3.98e-5 and serial 5.7e-6. The double
  causal build matches the float64 golden to 7.3e-14.
- **Diagnosis.** No defect; float rounding in the causal GEMM, amplified by
  this deliberately ill-conditioned case (the B4 entry already called it the
  tightest margin, 2.5× under cuBLAS). Experiments, each restored with
  `git checkout` and `touch`, then rebuilt from scratch:
  - per-BK partial sums: 1.08e-4, unchanged (at T = 8 every dot product
    fits in one k step);
  - descending k: 9.31e-5;
  - even/odd two accumulators: 6.79e-5;
  - double accumulation: 5.44e-5.

  Equally valid summation orders thus move the result between 0.68× and
  1.08× of the tolerance, and double accumulation brings it near cuBLAS.
  The remaining 4–5e-5 is shared with the cublas build (float storage,
  shared kernels).
- **Options considered:**
  1. record the failure and leave M3.6 open;
  2. the two-accumulator order (rejected: chosen by trial to pass, with a
     thin 1.47× margin that another GPU or compiler could lose);
  3. a causal-only tolerance for this case (needs team approval);
  4. double accumulation (5.44e-5; FP64 runs at about 1/32 rate on
     Maxwell, so it likely cancels causal mode's gain; not measured).

**Decision (user, 2026-12-04): option 1.**
- No kernel, test or tolerance change.
- M3.6 stays open with this one known failure in the float causal builds.
- `ATTENTION=cublas` stays the default, and its suite passes 39/39.
- The README states the known failure.
- **Option 3** stays available as a proposal for the T-M5 discussion: if
  the team picks causal for the cluster, it decides then between a
  causal-only tolerance on `tiny_untied_x10` (for example 2e-4, with this
  evidence) and a kernel change.
- The MPI Complete gate item "M3.5 and M3.6 verified on a GPU" stays open.

**Measurement** (rebuilt from scratch at `3b4f7bc`, A-B-A; details in
`docs/PROFILE_CUDA.md`, M3.6):
- **Rows:** `bench/cuda_m36_W-{A,B}.csv`, `bench/cuda_causal_W-{A,B}.csv`
  and `bench/cuda_m36-repeat_W-{A,B}.csv`.
- **Medians:**

  | Workload | cublas | causal | repeat (cublas) |
  |---|---|---|---|
  | W-A | 171.971 | 157.240 | 171.826 ms |
  | W-B | 452.784 | 406.166 | 452.711 ms |

  That is 1.09× and 1.11× for causal.
- **Speedup over serial** (`scripts/speedup.sh` against
  `bench/serial_i7-6820HQ-performance`): W-A 21.9× (cublas) / 23.9×
  (causal), W-B 24.3× / 27.0×.
- **Discarded rows:** a first set of rows measured at `9663525` was deleted
  before commit, because that commit left the branch history. Its numbers
  are not quoted.

**Status:** V3 reached for every M3.6 check except the known `test_golden`
failure above. Left open by decision.

## 2026-12-04: Checkpoint data hashes and hostfile prep verified on the M2000M (CUDA, CUDA + MPI, V3)

**What:** the user's two verification commands, run on the M2000M at
`595aea6`.
- **Code under test:** that commit holds `defafa9` (checkpoints record the
  train/val data hashes), `726978a` and `02ec657` (hostfile mode), on top of
  M3.6.
- **Later commits:** `36846bc` and `8c8ccc2` only move and de-duplicate
  `CLUSTER_INFO.md` and change a path in two comments; no build input
  changed, so the results also stand for them.
- **Machine:** Quadro M2000M (sm_50), driver 580.178.04, nvcc 12.9.86;
  i7-6820HQ; Open MPI 5.0.9.

| Command | Result |
|---|---|
| `make BACKEND=cuda NVCC_CCBIN=/opt/gcc-14/bin/g++-14 test` | 39 passed, 0 failed (5.5 min) |
| `make BACKEND=cuda COMM=mpi NVCC_CCBIN=/opt/gcc-14/bin/g++-14 test test-mpi MPI_TEST_NP=2` | singletons 39 passed, 0 failed. `test-mpi` np 2: 11 passed, 0 failed, including the new `xfail_mpi_data_hash` (it stopped with "pass --allow_data_change 1 if that is intended") and `test_mpi_resume`'s data-hash cases (7.5 min) |

- **Compiler warnings:** none (145 compile commands in the second log).
- **The only "warning:" lines** are the checkpoint tests' own runtime
  messages: the `allow_data_change=1` resume on other data, and the
  pre-change checkpoint that "does not record its train and val data".
- **Not run here:** np 4 (`MPI_TEST_NP` was 2 by request), the serial and CPU
  MPI suites, and anything on the two-laptop cluster. NOT RUN ON THE CLUSTER.

## 2026-12-05: Hostfile mode: node recognition by address, job logs, one job at a time; NOT RUN ON THE CLUSTER

Follow-ups to the hostfile-mode entry above, made before the cluster
session starts.

**Node recognition.** `common.sh`'s `is_this_host` matched hostfile names
only against `hostname`. The hostfile uses the `/etc/hosts` names, and a
Fedora machine's own hostname may differ from them (for example its
default, `fedora`), so every job would have stopped with "not listed".
- **The fix.** A hostfile name now also counts as this node when it
  resolves (`getent ahosts`, so `/etc/hosts` counts) to a loopback address
  or to one of this machine's addresses (`hostname -I`, `ip -o addr`).
- **The survey.** It uses the same test to skip probing itself over ssh.

**Operating practice** (`scripts/slurm/README.md` §4 and §6,
`scripts/slurm/CLUSTER_INFO.md` §2):
- every job runs through `tee` into `runs/jobs/` (gitignored), with
  `pipefail`, since nothing writes a `slurm-*.out`;
- jobs run inside `tmux` (or under `nohup`), so an ssh disconnect does not
  kill them;
- one job at a time across both laptops, since there is no `--exclusive`.

**Verification (container):**
- `shellcheck -x` is clean.
- **`common.sh`,** with `NODES=2` hostfiles:
  - this container listed by its IP address: accepted, and listed first in
    the job hostfile;
  - `runsc`, an `/etc/hosts` alias of this container that differs from its
    hostname `vm`: accepted. The previous code (stashed) rejects the same
    hostfile with "not listed", so the bug was real.
  - a foreign address (`10.255.255.1`), an unresolvable name, and
    `ip6-localhost` (not defined in this container): rejected.
- **`survey.sh --hostfile`** with `runsc` and a nonexistent node:
  - prints "(<node1> is this node: not probed)";
  - reports the other node's ssh failure;
  - exit 0, and no host name appears in the report.
- **Logging pattern:** `set -o pipefail; ... bash scripts/slurm/test.sbatch 2>&1 | tee runs/jobs/test-<date>.log` with a failing job (`NODES=3`, 2 hosts listed) returns exit 2 and writes the log.

**Team decisions.** T-M3 and T-M4 are not changed here, but their wording
assumes an allocation:
- T-M3's weak scaling "up to the largest allocation the cluster grants"
  is fixed at 8 CPU ranks or 2 GPU ranks here;
- T-M4's "fits the allocation" has no job time limit to fit. The cap is
  how long the team is willing to occupy both laptops.

The team should restate both in these terms when it decides them.

## 2026-12-04: M5.1 cluster survey: two laptops in hostfile mode (V4 for the survey only)

**What:** M5.1 on the team cluster.
- **Run:** `scripts/slurm/survey.sh --hostfile` from a checkout that both
  nodes share, as the MPI account, on node a. Node a is the Phase B M2000M
  machine.
- **Flags:** `SURVEY_MPIRUN_FLAGS="--prefix /usr/lib64/openmpi --mca
  btl_tcp_if_include <ip>/24"`.
- **Commit:** `f19c89d`.
- **Private part:** the `--private` report filled `scripts/slurm/cluster.env`
  (gitignored) and stays on the cluster. Host names, addresses, the account
  and the shared path are not recorded here.

**Setup done in this session.** Without it the first survey pass (as a
personal account, with no shared directory) could not launch across the
nodes.
- **By the user, with sudo** (choices made 2026-12-04):
  - an NFS v4.2 export of one directory from node a, mounted at the same
    path on node b, holding the checkout, the data and `RUNS_DIR`;
  - on node b, the runfile CUDA 12.9.0 (nvcc 12.9.41, cuBLAS 12.9.0.13)
    replaced with node a's RPMs (`cuda-toolkit-12-9` 12.9.2: nvcc 12.9.86,
    cuBLAS 12.9.2.10, cudart 12.9.79);
  - `/opt/gcc-14/bin/g++-14` on node b, linked to the GCC 14 RPM;
  - hostnames set on both. Underscores are not allowed, so they differ
    from the `/etc/hosts` names; the jobs find their node by address.
- **By the assistant, as the MPI account (no sudo):**
  - host keys added by name to the account's `known_hosts` on both nodes,
    each scanned key checked against the host's own public key. ssh then
    works in all four directions; the keys were already authorized;
  - the checkout cloned into the shared directory;
  - the data copied in by M4.3 route B: six `sha256sum -c` OK. Node b reads
    the reference hashes through NFS;
  - `cluster.env` and `hostfile` written.

**Checks on the cluster, as the MPI account in the shared checkout:**

| Check | Result |
|---|---|
| `make COMM=mpi` and `make COMM=mpi test-mpi` (node a, both world sizes on one node) | 18 passed, 0 failed (np 2 and 4) |
| `make COMM=mpi test` (node a) | 36 passed, 0 failed |
| `test_mpi_comm` across the nodes (survey, `--map-by node`, np 2) | 18 cases, 0 failed, world 2 |
| `mpirun ... hostname` across the nodes | both nodes answer |
| shared working directory (survey probe file) | shared on both nodes |
| repository on node b | same path, same commit |

**Decisions:**
- **`CUDA_ARCH`** = `sm_50` (compute capability 5.0 on both GPUs, D-M14).
- **Toolkit.** CUDA 12.9 (nvcc 12.9.86, cuBLAS 12.9.2.10) at
  `/usr/local/cuda-12.9` on both nodes, the same as Phase B.
  - `NVCC_CCBIN=/opt/gcc-14/bin/g++-14`, which is GCC 14.3.0 on node a and
    14.3.1 on node b. Builds run on node a, in the shared checkout.
  - TF32 does not exist on Maxwell, so the D-M14 TF32 check is met
    trivially.
- **Launcher.** `mpirun` in hostfile mode (no Slurm), with
  `LAUNCHER_FLAGS="--prefix /usr/lib64/openmpi --mca btl_tcp_if_include
  <ip>/24"`.
  - `--prefix` is needed because OpenMPI's `prted` is not on the account's
    non-interactive PATH on node a.
  - `btl_tcp_if_include` is needed because Wi-Fi is up beside the wired
    link on both nodes.
  - `cluster.env` also exports the PATH (OpenMPI, CUDA) for the local
    tools.
  - `MPICXX` and `NVCC` are full paths.
  - `CORES_PER_NODE=4` and `GPUS_PER_NODE=1`.
  - `CLUSTER_NAME="m2000m-2n"`.
- **Data placement (D-M3).** `DATA_DIR` is the shared NFS directory on
  node a, read directly (`SCRATCH_LOCAL=""`). `RUNS_DIR` is in the same
  shared directory.
  - A training step reads only its rows of the token file.
  - Revisit if M5.2/M5.4 show NFS reads in `data_ms` on node b.
- **OpenMPI:** 5.0.9 (`openmpi-5.0.9-4.fc44`) on both nodes, not built with
  CUDA support, so M3.3 (CUDA-aware MPI) does not apply. Recorded in
  THIRD_PARTY.md.

**Facts for the team's T-M3 and T-M4 discussion.** The team decides; the
allreduce times below are estimates, not measurements.
- **World sizes.** CPU MPI: up to 8 ranks (2 nodes × 4 cores). CUDA + MPI:
  up to 2 ranks (one GPU per node).
- **Interconnect: 100 Mb/s, an accepted limitation (user, 2026-12-04).**
  One wired link, full duplex on both ends.
  - Three cables gave the same 100 Mb/s: the Cat6 crossover the survey ran
    on, a straight-through Cat6 and a Cat5e.
  - `ethtool`: both NICs advertise 1000baseT/Full, but each sees its link
    partner advertise only 10/100. That is the NIC's downshift when the two
    pairs gigabit needs fail. With three cables failing alike, the likely
    cause is a jack or dock on one laptop, not yet located.
  - A one-off diagnostic, 200 MB copied over ssh, ran at about 92 Mb/s with
    each cable tried. It is not a recorded measurement.
  - The team moves on at 100 Mb/s. Every M5.4 communication result and
    cross-node timing states that the interconnect is 100 Mb/s Ethernet.
  - **Cable for the rest of cluster operation (user, 2026-12-04):** the Cat6
    crossover cable. It is the cable the survey ran on, so every cluster
    result from M5.2 on uses the same link.
  - **ESTIMATE, not measured:** at 100 Mb/s (about 12.5 MB/s), one
    cross-node allreduce of `small`'s gradients (about 6.8 MB, §7) takes
    roughly 0.5 s. That is small beside a serial W-A step (3,763.7 ms,
    `bench/serial_i7-6820HQ-performance_W-A.csv`) but about 3× a CUDA W-A
    step (172.0 ms, `bench/cuda_m36_W-A.csv`).
  - So cross-node CUDA + MPI is likely to be communication-bound. M5.4
    measures it with `bench_allreduce`.
- **Memory.** 4 GB GPU memory per node, the same HANDOFF limits as
  Phase B. RAM: 15 GiB (node a) and 31 GiB (node b).
- **Disk.** 430 GB free on node a's `/home` filesystem, which holds the
  shared directory.
- **Data.** The full prepared train set (463,833,312 tokens) is already in
  `DATA_DIR`, and node a reaches huggingface.co (HTTP 200).

**Found, not fixed (outside M5.1):**
1. **The survey's public report leaks two private values.**
   - The cross-node `hostname` test prints the remote node's real hostname.
     The survey redacts the hostfile's names, not the machine's hostname.
   - A CIDR in `SURVEY_MPIRUN_FLAGS` (`<ip>/24`) is echoed unredacted.
   - Both are redacted by hand below.
   - When the survey runs as an account named like a path component (the
     first pass ran as `cuda`), its user-name redaction also rewrites paths
     such as `/usr/local/cuda`.
2. **The data link is not gitignored.** `.gitignore`'s `/data/` matches
   only a directory, so the `data` symlink that M4.3 asks for is listed as
   untracked in the shared checkout. `scripts/slurm/README.md` says the
   link is gitignored.

**Status:** M5.1's DoD (the DECISIONS entry with the survey output) is met.
The survey and the cross-node `test_mpi_comm` ran on the cluster (V4 for
these). The cluster jobs themselves (`build`/`test`/`equiv`/`bench`/`train`
.sbatch) start with M5.2. NOT RUN ON THE CLUSTER for those.

**The survey (public report, the two values above redacted by hand):**

```text
## Cluster survey (scripts/slurm/survey.sh, ROADMAP_MPI.md §5)

- date: 2026-12-05 01:30:58 UTC
- commit: f19c89d1fd4a
- host: <host> (names withheld; see --private)
- inside a Slurm job: no (login node or local machine)
- hostfile: 2 node(s) (names withheld)

### Operating system

$ sed -n "s/^PRETTY_NAME=//p" /etc/os-release | tr -d "\""; uname -r
Fedora Linux 44 (Workstation Edition)
7.2.7-200.fc44.x86_64

### Scheduler and version

$ sinfo --version
(not available: sinfo not found)
$ squeue --version
(not available: squeue not found)

### Partitions and limits

$ sinfo -s -o %P %a %l %D %c %m %G
(not available: sinfo not found)
$ scontrol show partition | grep -oE '(PartitionName|State|MaxTime|DefaultTime|MaxNodes|TotalNodes|TotalCPUs|DefMemPerCPU|MaxMemPerNode|TRES)=[^ ]*' | paste -sd ' ' | sed 's/ PartitionName=/\nPartitionName=/g'
(not available: scontrol not found)

### CPU node: model, cores, sockets, memory

$ lscpu | grep -E '^(Architecture|Model name|Socket\(s\)|Core\(s\) per socket|Thread\(s\) per core|CPU\(s\)|NUMA node\(s\))'
Architecture:                            x86_64
CPU(s):                                  8
Model name:                              Intel(R) Core(TM) i7-6820HQ CPU @ 2.70GHz
Thread(s) per core:                      2
Core(s) per socket:                      4
Socket(s):                               1
CPU(s) scaling MHz:                      82%
NUMA node(s):                            1
cpu flag avx2: yes
cpu flag avx512f: no
$ nproc
8
$ free -g
               total        used        free      shared  buff/cache   available
Mem:              15           5           1           2          11          10
Swap:              7           0           7

### GPUs (compute capability -> CUDA_ARCH, D-M14)

$ nvidia-smi --query-gpu=name,memory.total,driver_version,compute_cap --format=csv
name, memory.total [MiB], driver_version, compute_cap
Quadro M2000M, 4096 MiB, 580.178.04, 5.0
$ nvidia-smi -L | sed -E 's/\(UUID: [^)]*\)//'
GPU 0: Quadro M2000M 

### Environment modules (CUDA, MPI, compilers)

$ module avail cuda
$ module avail nvhpc
$ module avail openmpi
$ module avail mpi
---------------------------- /usr/share/modulefiles ----------------------------
mpi/openmpi-x86_64  
$ module avail gcc
$ module list
No Modulefiles Currently Loaded.

### CUDA toolkit

$ nvcc --version
nvcc: NVIDIA (R) Cuda compiler driver
Copyright (c) 2005-2025 NVIDIA Corporation
Built on Tue_May_27_02:21:03_PDT_2025
Cuda compilation tools, release 12.9, V12.9.86
Build cuda_12.9.r12.9/compiler.36037853_0

### Host compilers

$ g++ --version
g++ (GCC) 16.2.1 20260819 (Red Hat 16.2.1-2)
Copyright (C) 2026 Free Software Foundation, Inc.
This is free software; see the source for copying conditions.  There is NO
warranty; not even for MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.
$ mpicxx --showme
g++ -I/usr/include/openmpi-x86_64 -L/usr/lib64/openmpi/lib -Wl,-rpath -Wl,/usr/lib64/openmpi/lib -Wl,--enable-new-dtags -lmpi
$ mpicxx --showme:version 2>/dev/null || mpicxx -show
mpicxx: Open MPI 5.0.9 (Language: C++)

### OpenMPI: version, CUDA support (D-M12, M3.3)

$ ompi_info --version
Open MPI v5.0.9

https://www.open-mpi.org/community/help/
$ ompi_info --parsable --all | grep -E 'mpi_built_with_cuda_support:value|^ompi:version:full'
ompi:version:full:5.0.9
mca:mpi:base:param:mpi_built_with_cuda_support:value:false
$ mpirun --version
mpirun (Open MPI) 5.0.9

Report bugs to https://www.open-mpi.org/community/help/

### PMI / launcher integration (LAUNCHER)

$ srun --mpi=list
(not available: srun not found)
$ mpirun --hostfile scripts/slurm/hostfile --map-by node -np 2 -x TSLM_TEST_TMPDIR --prefix /usr/lib64/openmpi --mca btl_tcp_if_include <ip>/24 build/release-cpu-mpi-float/tests/mpi/test_mpi_comm
  [ ok ] rank_in_range
  [ ok ] size_agrees_on_every_rank
  [ ok ] ranks_are_distinct_and_cover_the_world
  [ ok ] local_rank_in_range
  [ ok ] local_ranks_number_each_node_in_world_order
  [ ok ] single_node_local_rank_equals_rank
  [ ok ] barrier_waits_for_the_last_rank
  [ ok ] barrier_repeated
  [ ok ] sum_double_n1
  [ ok ] sum_double_n3_rank_dependent
  [ ok ] sum_double_n0_is_a_noop
  [ ok ] base_sized_buffers_round_trip
  [ ok ] broadcast_from_root_0
  [ ok ] broadcast_from_last_rank
  [ ok ] broadcast_n0_is_a_noop
  [ ok ] allreduce_avg_exact
  [ ok ] allreduce_avg_n0_is_a_noop
  [ ok ] allreduce_avg_inexact_is_identical_on_every_rank
18 cases, 0 failed (world 2)
$ mpirun --hostfile scripts/slurm/hostfile --map-by node -np 2 --prefix /usr/lib64/openmpi --mca btl_tcp_if_include <ip>/24 hostname
<host>
<node2>

### Network interfaces (name, state, speed in Mb/s; no addresses)

enp0s31f6 up 100
lo unknown ?
wlp2s0 up ?

### Firewall and SELinux (cross-node MPI needs open TCP ports between the nodes)

$ systemctl is-active firewalld
inactive
(exit status 3)
$ firewall-cmd --state; firewall-cmd --get-active-zones
Waiting on dbus connection...
not running
Waiting on dbus connection...
FirewallD is not running
(exit status 252)
$ getenforce
Enforcing

### Interconnect

$ ibv_devinfo -l
(not available: ibv_devinfo not found)
$ ibv_devinfo | grep -E 'hca_id|transport|link_layer|state|active_width|active_speed'
(not available: ibv_devinfo not found)
$ ucx_info -v
# Library version: 1.19.0
# Library path: /lib64/libucs.so.0
# API headers version: 1.19.0
# Git branch '', revision 
# Configured with: --build=x86_64-redhat-linux-gnu --host=x86_64-redhat-linux-gnu --program-prefix= --disable-dependency-tracking --prefix=/usr --exec-prefix=/usr --bindir=/usr/bin --sbindir=/usr/bin --sysconfdir=/etc --datadir=/usr/share --includedir=/usr/include --libdir=/usr/lib64 --libexecdir=/usr/libexec --localstatedir=/var --runstatedir=/run --sharedstatedir=/var/lib --mandir=/usr/share/man --infodir=/usr/share/info --disable-optimizations --disable-logging --disable-debug --disable-assertions --disable-params-check --without-java --with-rocm=/usr --enable-cma --without-cuda --without-gdrcopy --with-verbs --with-mlx5 --without-efa --without-knem --with-rdmacm --without-xpmem --without-fuse3 --without-ugni --without-mad
$ ompi_info | grep -i -E ' (btl|pml|mtl):'
                 MCA btl: self (MCA v2.1.0, API v3.3.0, Component v5.0.9)
                 MCA btl: ofi (MCA v2.1.0, API v3.3.0, Component v5.0.9)
                 MCA btl: sm (MCA v2.1.0, API v3.3.0, Component v5.0.9)
                 MCA btl: tcp (MCA v2.1.0, API v3.3.0, Component v5.0.9)
                 MCA btl: uct (MCA v2.1.0, API v3.3.0, Component v5.0.9)
                 MCA btl: usnic (MCA v2.1.0, API v3.3.0, Component v5.0.9)
                 MCA mtl: ofi (MCA v2.1.0, API v2.0.0, Component v5.0.9)
                 MCA mtl: psm2 (MCA v2.1.0, API v2.0.0, Component v5.0.9)
                 MCA pml: cm (MCA v2.1.0, API v2.1.0, Component v5.0.9)
                 MCA pml: monitoring (MCA v2.1.0, API v2.1.0, Component v5.0.9)
                 MCA pml: ob1 (MCA v2.1.0, API v2.1.0, Component v5.0.9)
                 MCA pml: ucx (MCA v2.1.0, API v2.1.0, Component v5.0.9)
                 MCA pml: v (MCA v2.1.0, API v2.1.0, Component v5.0.9)

### Filesystems and node-local scratch (D-M3)

$ df -hPT "$PWD" "$HOME" /tmp "${TMPDIR:-/tmp}" ${SLURM_TMPDIR:+"$SLURM_TMPDIR"} 2>/dev/null | awk 'NR == 1 || !seen[$0]++' | awk '{ if ($1 ~ /:/) $1 = "<network-fs>"; print }'
Filesystem     Type   Size  Used Avail Use% Mounted on
/dev/sda3      btrfs  475G   44G  430G  10% /
/dev/sda3      btrfs  475G   44G  430G  10% /home
tmpfs          tmpfs  7.8G   19M  7.8G   1% /tmp
$ mpirun --hostfile <hostfile> --map-by ppr:1:node -np 2 test -r <probe in working directory>
      2 shared

### Outbound network (dataset host)

$ curl -sS -o /dev/null -w 'huggingface.co: HTTP %{http_code}\n' --max-time 10 https://huggingface.co/
huggingface.co: HTTP 200

### Singleton MPI_Init (make COMM=mpi test runs every test this way)

$ build/release-cpu-mpi-float/tests/test_runtime
9 tests, 0 failed
(exit status 0, 13 s wall)

### Time zone and clock

$ date
Fri Dec  4 20:31:42 EST 2026
$ timedatectl show -p Timezone -p NTPSynchronized 2>/dev/null || timedatectl status
Timezone=America/New_York
NTPSynchronized=yes

### Nodes of the hostfile (over ssh, non-interactive)

this node: repository commit f19c89d1fd4a
(<node1> is this node: not probed)

$ ssh <node2> (probe script)
os: Fedora Linux 44 (Workstation Edition), kernel 7.2.5-200.fc44.x86_64
cpu: Intel(R) Core(TM) i7-6820HQ CPU @ 2.70GHz; 4 cores, 8 threads
memory: 31 GiB
gpu: Quadro M2000M, 4096 MiB, 580.178.04, 5.0
nvcc: /usr/local/cuda/bin/nvcc
g++: /usr/bin/g++
mpirun: /usr/lib64/openmpi/bin/mpirun
mpicxx: /usr/lib64/openmpi/bin/mpicxx
prted: /usr/lib64/openmpi/bin/prted
orted: not on the non-interactive PATH
ompi_info: /usr/lib64/openmpi/bin/ompi_info
nvcc version: Build cuda_12.9.r12.9/compiler.36037853_0
g++ version: g++ (GCC) 16.2.1 20260819 (Red Hat 16.2.1-2)
openmpi: Open MPI v5.0.9
firewalld: inactive
selinux: Enforcing
repository at the same path: yes, commit f19c89d1fd4a
ntp synchronized: yes
clock: 1796434303.442553361
clock offset vs this node: +0.440 s (ssh round trip 0.884 s)
```

## 2026-12-04: M5.2 builds and test suites on the cluster (V4)

**What:** M5.2 on the two-laptop cluster (M5.1 entry), in hostfile mode,
as the MPI account in the shared checkout.
- **Machine:** both nodes are an i7-6820HQ (4 cores) with a Quadro M2000M
  (sm_50, 4 GB), driver 580.178.04.
- **Toolchain:** nvcc 12.9.86 (build 36037853_0), g++ 16.2.1, Open MPI
  5.0.9, launcher `mpirun`.
- **Interconnect:** 100 Mb/s Ethernet, Cat6 crossover.
- **Logs:** `runs/jobs/` in the shared checkout (not committed).

**Two script bugs found and fixed** (each committed on its own):
1. **`890a31d`, `common.sh`:** every one-node hostfile job died at start-up
   with exit 141. `head -n 0` broke the pipe under `set -o pipefail`.
   Checked on node a: 300/300 clean at each of NODES=1 and 2; the old code
   failed 300/300 at NODES=1. Re-verified in the container (below).
2. **`ce9311d`, `test.sbatch`:** on a one-GPU node, a one-node job ran the
   CUDA multi-rank suite at np 1, which every program refuses (9/11
   "failed").
   - The step is now reported as SKIPPED, with the reason, and runs in the
     NODES=2 job. A hand-set `CUDA_MPI_TEST_NP` is still run.
   - Checked with a stub `make`; the real runs are below.

**build.sbatch** (`BUILD_SET=all`, on node a, at `890a31d`): **8 built,
0 failed**, every configuration from clean and warning-free:
- serial;
- `COMM=mpi`;
- `COMM=mpi REAL=double`;
- `BACKEND=cuda`;
- `BACKEND=cuda COMM=mpi`;
- `BACKEND=cuda COMM=mpi REAL=double`;
- `BACKEND=cuda ATTENTION=causal`;
- `BACKEND=cuda COMM=mpi ATTENTION=causal`.

The fix in `ce9311d` touches only the job script, not the sources.

**test.sbatch** (at `ce9311d`; a, b = the two nodes):

| Step | 1 node, a (`NODES=1 NP=4`) | 1 node, b (`NODES=1 NP=4`) | 2 nodes (`NODES=2 NP=8 MPI_TEST_NP="2 4 8"`) |
|---|---|---|---|
| `make test` (serial) | 36/36 | 36/36 | 36/36 |
| `make COMM=mpi test` | 36/36 | 36/36 | 36/36 |
| `make COMM=mpi REAL=double test` | 36/36 | 36/36 | 36/36 |
| `make COMM=mpi test-mpi`, ranks packed | np 2 4: 18/18 | np 2 4: 18/18 | np 2 4 8: 23 passed, 4 failed (all at np 8; see below) |
| `make COMM=mpi test-mpi`, spread across nodes (`--map-by node`) | n/a | n/a | np 2 4 8: 23 passed, 4 failed (all at np 8) |
| `make BACKEND=cuda test` | 39/39 | 39/39 | 39/39 |
| `make BACKEND=cuda COMM=mpi test` | 39/39 | 39/39 | 39/39 |
| `make BACKEND=cuda COMM=mpi REAL=double test` | 39/39 | 39/39 | 39/39 |
| `make BACKEND=cuda COMM=mpi test-mpi`, one rank per GPU, one per node | skipped (1 GPU) | skipped (1 GPU) | np 2: **11/11** |

- **Suite (b) at np 2 and 4:** every program passes, packed and across
  the nodes. The 23 passes are 18 at np 2/4, plus 5 programs at np 8.
- **Times:** one-node job a: 21:31 to 21:52; one-node job b: 21:52 to
  22:12; two-node job: 22:12 to 22:39.

**World 8 is outside the multi-rank suite's range** (found, not fixed).
At np 8, four programs abort (exit 134): `test_mpi_train`,
`test_mpi_resume`, `xfail_mpi_data_hash` and `xfail_mpi_sync_check`.
- **Cause:** the training loop's input check refuses to start, correctly:
  `val_batches=2 needs 32 chunks of T=8 at global batch 16; ... has 30`.
- The fixture token files these tests generate are sized for world ≤ 4,
  the default `MPI_TEST_NP="2 4"` that M5.2 runs. 8 was added in this
  session to try the largest CPU world (2 nodes × 4 cores).
- **Proposed (the team decides):** size the fixture by the world size, or
  have the programs refuse world > 4 as "unsupported configuration" (as
  they do for world 1). Either is a test change, verified in the container
  first.
- The full 8-rank training path is exercised next by M5.3/M5.4, on the
  real data.

**TF32 check (D-M14):** not applicable, and confirmed off.
- Both GPUs are compute capability 5.0; TF32 needs 8.0 or newer.
- The cuBLAS handle is set to `CUBLAS_DEFAULT_MATH`
  (`src/backend/backend_cuda.cu:69`).
- `NVIDIA_TF32_OVERRIDE` is unset on both nodes.

**Status:** M5.2's DoD is met at the suite's world sizes: real output
recorded, failures fixed.
- **V4** for all four builds and both suites, within one node and across
  two; CUDA MPI at one rank per GPU.
- **Closed 2026-12-05:** the container re-verification of `890a31d` and
  `ce9311d` (V2), below.

**Container re-check of `890a31d` and `ce9311d`** (2026-12-05, at
`1713d78`; container Xeon, 4 cores, OpenMPI 4.1.6; no GPU):
- **Lint:** `bash -n` and `shellcheck -x` are clean on `common.sh`, every
  `*.sbatch`, `survey.sh` and `mpi_local.sh`.
- **`890a31d`, stress test.** `common.sh` was sourced 300 times per case,
  with a hostfile listing another host first, a comment line, this
  container, a blank line and a third host:

  | Code | NODES=1 | NODES=2 | NODES=3 |
  |---|---|---|---|
  | old (`890a31d^`) | **161/300 failed, all exit 141** | 0/300 | 0/300 |
  | new | 0/300 | 0/300 | 0/300 |

  - The container reproduces the bug as a race. That is why the
    2026-12-05 one-node dry run passed by chance. The cluster nodes failed
    every time.
  - The new job hostfile is this node first, then the other hosts in the
    listed order, without the comment or blank lines, `NODES` lines in all.
- **`ce9311d`, stub test.** A stub `nvidia-smi` reports one GPU and a stub
  `make` echoes each call. `TEST_SET=cuda TEST_ATTENTION="cublas causal"`:
  - hostfile `NODES=1`: both multi-rank steps SKIPPED with the reason;
    "6 steps passed, 0 failed, 2 skipped"; exit 0;
  - hostfile `NODES=2 NP=2`: both run `test-mpi MPI_TEST_NP=2` with
    `--hostfile <job hostfile> --map-by node`; 8 passed, 0 skipped;
  - `NODES=1 CUDA_MPI_TEST_NP=1` (set by hand): run at np 1, not skipped;
  - plain mode (no hostfile): skipped, as at `NODES=1`;
  - a failing step together with a skip: "2 passed, 1 failed, 1 skipped",
    FAILED and SKIPPED both listed, exit 1.
- **Real runs** (`TEST_SET=cpu`):
  - hostfile mode, `NODES=1 NP=4` (the configuration the bug killed):
    4 steps passed, 0 failed, 0 skipped. `make test` 36/36,
    `COMM=mpi test` 36/36, `COMM=mpi REAL=double test` 36/36, and
    `test-mpi` np 2 and 4 with `--hostfile` 18/18.
  - plain `cluster.env.local`, `NP=2`: 4 steps passed, 0 failed, 0 skipped
    (36/36, 36/36, 36/36, `test-mpi` np 2 9/9).
- **Not covered:** the real CUDA steps, which need a GPU. They ran on the
  cluster (the table above).

Level reached for the two fixes: V2 in the container and V4 on the cluster.

## 2026-12-05: M5.3 equivalence, determinism and the sync check on the cluster (V4)

**What:** M5.3 on the two-laptop cluster (M5.1 entry), at commit `8e31c39`.
- **Run as:** the MPI account in the shared checkout, launched from node a
  in hostfile mode, one job at a time, from 2026-12-04 22:43 to
  2026-12-05 00:43 (local).
- **Machine:** each node an i7-6820HQ (4 cores) with a Quadro M2000M,
  driver 580.178.04.
- **Toolchain:** Open MPI 5.0.9 (`mpirun`), nvcc 12.9.86.
- **Interconnect:** 100 Mb/s Ethernet, Cat6 crossover.
- **Logs:** `runs/jobs/m53-*.log` and `runs/equiv-mpi{,_cuda}/` in the
  shared checkout; the runs are in `RUNS_DIR` (not committed).

**Geometry.** Each node has 4 cores (`slots=4`) and the cluster jobs never
oversubscribe, so np 8 exists only across both nodes. The roadmap's "np 2,
4, 8 across 1 and 2 nodes" therefore ran as:
- np 2 and 4 on one node, ranks packed;
- np 2, 4 and 8 across both nodes, `--map-by node` (the ranks alternate
  between the nodes).

### Equivalence (ROADMAP §10, `equiv.sbatch`)

Serial at global batch 32 against each MPI build at the same global batch,
presets `smoke` and `small`, 100 steps. The step-0 loss and gradient
errors come from `compare_tensors` (bounds: loss rel < 1e-4, every
gradient rel-L2 < 1e-3). The final val loss of each build (`val a`,
`val b`) must agree within 1%.

| B | np | nodes | ranks × B | smoke loss rel | smoke worst grad rel-L2 | smoke val rel | small loss rel | small worst grad rel-L2 | small val rel | result |
|---|---|---|---|---|---|---|---|---|---|---|
| mpi | 2 | 1 | 2 × 16 | 0 | 6.075e-07 | 2.824e-07 | 0 | 1.632e-06 | 1.692e-09 | PASS |
| mpi | 4 | 1 | 4 × 8 | 0 | 7.134e-07 | 1.923e-07 | 0 | 1.650e-06 | 0 | PASS |
| mpi | 2 | 2 | 2 × 16 | 0 | 6.075e-07 | 2.824e-07 | 0 | 1.632e-06 | 1.692e-09 | PASS |
| mpi | 4 | 2 | 4 × 8 | 0 | 7.048e-07 | 8.847e-08 | 0 | 1.640e-06 | 0 | PASS |
| mpi | 8 | 2 | 8 × 4 | 0 | 6.882e-07 | 4.271e-07 | 0 | 1.858e-06 | 1.692e-09 | PASS |
| mpi_cuda | 2 | 2 | 2 × 16 (one rank per GPU) | 4.043e-10 | 2.628e-06 | 1.006e-06 | 1.184e-09 | 1.778e-06 | 0 | PASS |

- **Worst values:** loss rel 1.184e-09; per-tensor gradient rel-L2
  2.628e-06; val rel 1.006e-06.
- **Validation losses:** serial `small` 5.91067939 and `smoke` 5.87743698
  in every row.
- **Cross-build resume:** in every report, serial → MPI and MPI → serial
  from step 90 gave 10/10 finite steps and a val loss within the 1% bound
  of both uninterrupted runs.
- **Sample report:** the summary of the np 8, two-node report:

```text
== ROADMAP §10 protocol: serial (gB 32) vs mpi (8 ranks x B 4)
smoke  step-0  loss rel 0.000e+00  (< 1e-4)  worst grad rel-L2 6.882e-07  (< 1e-3)  ok
smoke  100 steps  val a 5.87743698  b 5.87743949  rel 4.271e-07  (< 0.01)  ok
smoke  resume a->b at 90  10/10 finite  val 5.87743698  rel vs a 0.000e+00  vs b 4.271e-07  (< 0.01)  ok
smoke  resume b->a at 90  10/10 finite  val 5.87743949  rel vs a 4.271e-07  vs b 0.000e+00  (< 0.01)  ok
small  step-0  loss rel 0.000e+00  (< 1e-4)  worst grad rel-L2 1.858e-06  (< 1e-3)  ok
small  100 steps  val a 5.91067939  b 5.9106794  rel 1.692e-09  (< 0.01)  ok
small  resume a->b at 90  10/10 finite  val 5.91067939  rel vs a 0.000e+00  vs b 1.692e-09  (< 0.01)  ok
small  resume b->a at 90  10/10 finite  val 5.9106794  rel vs a 1.692e-09  vs b 0.000e+00  (< 0.01)  ok
RESULT: PASS
```

### Determinism (D-M10) and the sync check (D-M11), `train.sbatch`

Each check is a `small` run of 200 steps at global batch 32, seed 1337,
following `docs/RUNS.md` §3. The two-node runs carry `_2n` in their names.

| Run(s) | Build | Geometry | Check | Result |
|---|---|---|---|---|
| `cl_deta_small_mpi_np8_2n`, `cl_detb_small_mpi_np8_2n` | mpi, `--batch_size 4` | 2 nodes × 4 ranks | `log.csv` columns 1–7 and `ckpt_latest.bin` (20,514,944 bytes) compared with `cmp` | **bit-identical** (both reached step 200) |
| `cl_sync_small_mpi_np8_2n` | mpi, `--batch_size 4 --sync_check_every 1` | 2 nodes × 4 ranks | every rank's params hashed after every step | **no mismatch**; reached step 200 |
| `cl_deta_small_mpi_cuda_np2_2n`, `cl_detb_small_mpi_cuda_np2_2n` (not required by M5.3) | mpi_cuda, `--batch_size 16 --sync_check_every 1` | 2 nodes × 1 rank (one per GPU) | the same `cmp` pair, plus the sync check | **bit-identical**; no mismatch |

- The manifests record `world_size` 8 and 2.
- No "mismatch", "CHECK failed" or "abort" appears in any of the five
  logs.
- OpenMPI's allreduce algorithm did not need pinning (RUNS.md §3, step 1
  of "if the cluster pair differs").

**Not recorded:** the runs' step times. They come from a 100 Mb/s link,
in runs that were not benchmarks; M5.4 measures timings.

**Status:** M5.3's DoD is met. The §10 protocol passed in every
configuration the cluster can run, and the numbers are above. Verification
level V4.

## 2026-12-05: The multi-rank test fixtures now run at world 8; summary of the M5.2 fixes

**What:** the M5.2 entry found that four multi-rank programs aborted at
np 8: `test_mpi_train`, `test_mpi_resume`, `xfail_mpi_data_hash` and
`xfail_mpi_sync_check`. Their generated token files had 30 chunks of T = 8,
but validation at world 8 needs `val_batches × batch_size × world` =
2 × 2 × 8 = 32 chunks.
- **The fix (a test change only):** each fixture file now holds
  `max(30, val_batches × batch_size × world)` chunks.
  - In `tests/mpi/mpi_train_util.h`, the new `fixture_chunks()` serves
    `tokens_file()`, which `test_mpi_train` and `test_mpi_resume` use.
  - The two xfail programs have their own writers, with the same formula.
  - Worlds up to 7 keep the old 241-token, 30-chunk files byte for byte,
    so the np 2 and np 4 results recorded so far are unaffected.
- **Alternative not taken:** refusing world > 4 as an unsupported
  configuration. The fix makes world 8, the cluster's largest CPU world,
  testable instead.
- **Unchanged:** no source file under `src/`, no tolerance and no test
  expectation.

**Verified on the M2000M machine** (node a of the cluster, own checkout;
container-style local launch with oversubscription, so V2-equivalent, no
timings):

| Command | Result |
|---|---|
| `make COMM=mpi test-mpi MPI_TEST_NP="2 4 8"` | 27 passed, 0 failed (M5.2: 23 passed, 4 failed) |
| the same at np 8 with `fixture_chunks()` mutated back to a fixed 30 (then restored and touched) | 7 passed, 2 failed: `test_mpi_train`, `test_mpi_resume` abort as before |
| `make test` / `make COMM=mpi test` | 36/36 / 36/36 |
| `make BACKEND=cuda COMM=mpi test-mpi MPI_TEST_NP=2` (two ranks sharing the GPU) | 11 passed, 0 failed |

The xfail programs at np 8 now fail for the intended reason:
- `xfail_mpi_sync_check` on `CHECK failed: hash_of(r) == hash_of(0)`;
- `xfail_mpi_data_hash` on `CHECK failed: tc.allow_data_change == 1`.

Neither fails on the old chunk check any more.

**Summary of the fixes found by M5.2:**

| Commit | File(s) | Problem | Fix | Verified |
|---|---|---|---|---|
| `890a31d` | `scripts/slurm/common.sh` | every one-node hostfile job died at start-up with exit 141 (`head -n 0` broke a pipe under `set -o pipefail`) | one `awk` reads all of its input and counts the lines | node a: 300/300 at each of NODES=1 and 2, the old code 300/300 failures at NODES=1; then every M5.2/M5.3 job |
| `ce9311d` | `scripts/slurm/test.sbatch`, `scripts/slurm/README.md` | one-node jobs on a one-GPU node ran the CUDA multi-rank suite at np 1, which every program refuses | the step is reported as SKIPPED with the reason; it runs in the NODES=2 job | stub `make` at NODES=1/2; the M5.2 jobs |
| this entry's commit | `tests/mpi/mpi_train_util.h`, `tests/mpi/test_mpi_train.cpp` (comment), `tests/mpi/xfail_mpi_data_hash.cpp`, `tests/mpi/xfail_mpi_sync_check.cpp` | four multi-rank programs aborted at np 8 (fixture too small) | fixture sized by the world size | the table above |

**Container re-verification (2026-12-05, at `c056f9d`; Xeon, 4 cores,
OpenMPI 4.1.6; np 8 oversubscribed, so no timings):**
- **`890a31d` and `ce9311d`:** see the M5.2 entry's container re-check.
- **The np 8 fixture fix:**

  | Command | Result |
  |---|---|
  | `make COMM=mpi test-mpi MPI_TEST_NP="2 4 8"` | 27 passed, 0 failed |
  | `make COMM=mpi REAL=double test-mpi MPI_TEST_NP="2 4 8"` | 27 passed, 0 failed |
  | `make test` / `make COMM=mpi test` | 36/36 / 36/36 |
  | `fixture_chunks()` mutated to return 30, `make COMM=mpi test-mpi MPI_TEST_NP=8` | 7 passed, 2 failed: `test_mpi_train` and `test_mpi_resume` abort on every rank with "val_batches=2 needs 32 chunks of T=8 at global batch 16; ... has 30" |
  | restored and touched, the same command | 9 passed, 0 failed |

  - The rebuilds of the changed tests had no compiler warnings. The
    "warning:" lines in the logs are the tests' own runtime messages
    (overwriting a run, a legacy checkpoint).
  - At np 8 the xfail programs fail for the intended reasons, in both
    builds: the data-hash mismatch, and the sync check on rank 7. No chunk
    check fires.

**Still open:**
- Run the np 8 suite on the cluster across both nodes:
  `NODES=2 NP=8 MPI_TEST_NP="2 4 8" bash scripts/slurm/test.sbatch`.
  NOT RUN ON THE CLUSTER for this fix.

## 2026-12-05: T-M3 decided: the official scaling grid (TEAM DECISION)

**Decision (confirmed by the user for the team, 2026-12-05):** the
proposed T-M3 default is adopted unchanged. It is restated for the
two-laptop cluster, as the M5.1-era hostfile entry asked:

| | CPU (`mpi`) | GPU (`mpi_cuda`) |
|---|---|---|
| Strong scaling: gB = 32 for W-A and W-B, B = 32 / world | world 1, 2, 4, 8 (B = 32, 16, 8, 4) | world 1, 2 (B = 32, 16) |
| Weak scaling: B = 32 per rank, gB = 32 × world | up to world 8 | up to world 2 |

- **"The largest allocation the cluster grants"** is fixed here at 8 CPU
  ranks (2 nodes × 4 physical cores; the cluster jobs never oversubscribe
  the hyperthreads) or 2 GPU ranks (one per node, D-M13). World 8 always
  spans both nodes, over the 100 Mb/s link.
- `bench.sbatch`'s defaults already produce this grid (BENCH_NPS: powers of
  two up to the job's tasks or GPUs; strong scaling skips sizes that do not
  divide 32). No script change is needed.
- `ROADMAP_MPI.md` §3 now lists T-M3 as decided. CLAUDE.md's list of open
  team questions is updated to T-M4 and T-M5.

**Facts checked before adopting:**
- **Strong scaling:** 32 divides by every world size, and M5.3 passed the
  §10 equivalence at np 2, 4, 8 (CPU) and np 2 (GPU) on this cluster.
- **GPU weak scaling:** each GPU holds W-B (`base`) at batch 32. Phase B
  benchmarked it on this M2000M (`bench/cuda_m36_W-B.csv`).
- **CPU weak scaling memory**, 4 ranks per node at batch 32. One serial
  rank measured on node a (`/usr/bin/time -v`, one training step plus one
  validation batch, not a benchmark):
  - `base`: 2,126,564 KB peak resident, activation arena 1962.1 MB;
  - `small`: 1,312,192 KB peak resident, activation arena 1241.8 MB.

  W-B weak scaling at world 8 therefore needs about 8.5 GB per node. Node b
  (31 GiB) has ample room. Node a (15 GiB; about 9 GiB available with the
  desktop session and a test job running) fits, with little to spare:
  nothing else large may run on node a during that benchmark.

**Still open:** T-M4 (M5.6) and T-M5 (decided from M5.4's measurements;
the causal-mode `make equiv` on the cluster is still to run for it).

## 2026-12-05: The np 8 fixture fix on the cluster (V4)

The two-node check left open by the fixture-fix entry above: `NODES=2 NP=8
MPI_TEST_NP="2 4 8" bash scripts/slurm/test.sbatch`.
- **Run:** as the MPI account in the shared checkout at `6984e6f`, from
  node a, 01:02 to 01:27 local.
- **Toolchain:** Open MPI 5.0.9, nvcc 12.9.86, Quadro M2000M with driver
  580.178.04 on each node.

| Step | Result |
|---|---|
| `make test`, `make COMM=mpi test`, `make COMM=mpi REAL=double test` | 36/36 each |
| `make COMM=mpi test-mpi`, np 2 4 8, ranks packed | **27 passed, 0 failed** (M5.2: 23 passed, 4 failed) |
| `make COMM=mpi test-mpi`, np 2 4 8, across both nodes (`--map-by node`) | **27 passed, 0 failed** (M5.2: 23 passed, 4 failed) |
| `make BACKEND=cuda test`, `make BACKEND=cuda COMM=mpi test`, `make BACKEND=cuda COMM=mpi REAL=double test` | 39/39 each |
| `make BACKEND=cuda COMM=mpi test-mpi`, np 2 (one rank per GPU) | 11/11 |

`== test.sbatch: 9 steps passed, 0 failed, 0 skipped`.
- **Packed at np 8:** with 4 slots per node, the 8 ranks fill node a and
  then node b.
- **Levels reached:** all three M5.2 fixes are now verified at V2 (the
  container re-checks above) and at V4. The multi-rank suite runs at every
  world size of the T-M3 grid.

## 2026-12-05: M5.4 scaling, allreduce and ablation benchmarks on the cluster (V4)

ROADMAP_MPI.md M5.4: strong and weak scaling of both MPI builds,
`bench_allreduce`, and the four-version ablation on the cluster's own CPU
and GPU, the CUDA rows in both attention modes. Tables and analysis:
`docs/PROFILE_MPI.md` §4.

- **Machine:** cluster `m2000m-2n`, two laptops with an i7-6820HQ and a
  Quadro M2000M (driver 580.178.04, nvcc 12.9.86) each; one 100 Mb/s wired
  link; Open MPI 5.0.9, `mpirun` over ssh, `--bind-to core`; ranks fill
  node a first (np 8 = 2n × 4r).
- **Build:** clean release builds at `dd3fec1`; every row has `git_hash`
  `dd3fec1cf066`. Bench env `CLUSTER_ENV` adds `--bind-to core` and
  `DATA_DIR=data` to `cluster.env`.
- **Runs:**
  - first run 02:51–07:47 (`bench.sbatch` grid 42/0, build 8/0, placement
    3/0): its serial and `cuda[_causal]` rows are used; its MPI rows are
    superseded (transport, below);
  - wired re-run 11:20–15:40: `NODES=2 NP=8 BENCH_VERSIONS="mpi mpi_cuda
    mpi_cuda_causal" bash scripts/slurm/bench.sbatch`
    (`== bench.sbatch: 36 passed, 0 failed`), then the placement job
    `NP=2 BENCH_PLACEMENT=spread TAG=m2000m-2n-spread` (3 passed, 0 failed).
- **Rows used:** `bench/serial_m2000m-2n_W-*.csv` and
  `bench/cuda[_causal]_m2000m-2n_W-*.csv` lines 2-4; every
  `*_m2000m-2n[-spread]_W-*_np<N>_<strong|weak>.csv` lines 5-7, except
  `mpi_cuda_causal_m2000m-2n_W-B_np2_strong.csv` lines 8-10;
  `bench/allreduce_mpi_m2000m-2n.csv` lines 20-37, the `mpi_cuda` and
  `-spread` allreduce files lines 8-13.

**Results** (strong scaling at global batch 32 unless stated):

| | W-A | W-B |
|---|---|---|
| serial (1 core) | 3786.6 ms | 11088.1 ms |
| `cuda`, full-tile cuBLAS | 22.2× | 24.7× |
| `cuda_causal`, causal-tile | 24.3× | 27.5× |
| `mpi` np 2 / 4 (one node) | 1.8× / 3.1× | 1.9× / 3.2× |
| `mpi` np 8 (2n × 4r) | 2.4×, comm 61% of the step | 2.2×, comm 65% |
| `mpi` weak efficiency np 2 / 4 / 8 | 91% / 78% / 65% | 94% / 81% / 66% |
| `mpi_cuda` np 2 (2n × 1r) vs np 1 | 0.25× | 0.14× (bimodal) |
| `mpi_cuda_causal` np 2 vs np 1 | 0.23× | 0.13× |
| bare allreduce `base` np 2 / 4 / 8 | 17.4 / 46.9 / 3233.8 ms | |

- **Communication:** inside a node `comm_ms` is 0–1% of the step; the
  scaling loss at np 4 is compute (memory bandwidth, turbo). Across the
  100 Mb/s link the allreduce runs at the link rate (11.4 MB/s for two
  ranks); np 8 costs 1.59× the np 2 time for the same bytes (a flat, not
  node-aware, algorithm). Imbalance (`comm_ms` − bare collective) is within
  ±3 ms. Host staging of device buffers is below the measurement
  resolution: M3.4 is not proposed.
- **Placement:** packed 1n × 2r beats spread 2n × 1r by 1.2–1.3× at np 2.

**Transport finding (correction to M5.2 and M5.3).** Fedora's Open MPI
5.0.9 selects PML `cm` by default, which hands traffic to libfabric
(`ofi`). libfabric ignored `--mca btl_tcp_if_include <LAN>` and routed
cross-node traffic over **Wi-Fi** (byte counters during one `small` sweep:
Wi-Fi 170 MB each way, cable 0). From about 07:00 the Wi-Fi slowed about 5×,
which exposed it. Fixes:
- `cluster.env` on the nodes now sets `--mca pml ob1 --mca btl
  self,sm,tcp --mca btl_tcp_if_include <LAN CIDR>`; the probe after the
  fix sent 168 MB each way over the cable and 0 over Wi-Fi;
- Wi-Fi is off on node b; automatic updates and Energy-Efficient Ethernet
  are off on both nodes (user, 2026-12-05);
- `CLUSTER_INFO.md` §2 item 6 and `cluster.env.example` document the
  pitfall and the byte-counter check.

The cross-node runs of M5.2 and M5.3 therefore also went over Wi-Fi. Their
**correctness results stand** (the transport carries the same bytes; the
bit-identity, equivalence and sync checks do not depend on it); only their
wall times are not representative of the wired link. The superseded M5.4
rows stay in the CSVs (ROADMAP §12) and are listed in PROFILE_MPI.md §4.8.

**Deviation from ROADMAP §12 (TEAM DECISION, 2026-12-05).** With one rank
per node, the TCP allreduce time takes one of a few discrete levels (for
`base` about 2.04, 3.01 or 3.96 s), changing between and within launches.
Five GPU np 2 files (`mpi_cuda` strong W-B; `mpi_cuda` and
`mpi_cuda_causal` weak W-A and W-B, spreads ±19.9–22.9%) and the 2n × 1r
allreduce rows miss ±3%. The team chose to record them as measured, with
the per-run values and the levels in PROFILE_MPI.md §4.6, rather than tune
TCP and re-run; no conclusion depends on the level.

**Facts for T-M5** (still open): causal-tile is 8.6% (W-A) and 10.3% (W-B)
faster than full-tile at one GPU; across nodes the difference vanishes in
the link time. The causal-mode `make equiv` has not run on the cluster, and
the M3.6 causal golden failure remains open by decision.

**Tooling:** `scripts/scaling.sh` (new) prints the scaling tables;
`scripts/speedup.sh` takes `VERSION` and `SUFFIX` and accepts the cluster
`machine_id` form (same cluster and CPU model; serial must be 1n × 1r). The
B6.4 and M3.6 outputs are unchanged (regression-checked).

## 2026-12-05: T-M5 decided: the cluster's GPU runs use causal-tile attention (TEAM DECISION)

**Question** (ROADMAP_MPI.md §3, T-M5): which attention mode (D-M17) the
cluster CUDA runs use by default (M5.5, M5.6, the main ablation table). The
roadmap's rule: `causal` if it is faster on the cluster GPU and `make equiv`
passes in that mode; otherwise `cublas`.

**Evidence.**
- **Speed** (M5.4 entry above, cluster M2000M): causal-tile is 8.6% faster
  on W-A (155.9 vs 170.5 ms per step) and 10.3% on W-B (402.8 vs 449.0 ms)
  at one GPU. Across the two nodes the difference disappears in the link
  time (684.2 vs 691.9 ms at W-A np 2).
- **Correctness on the cluster** (`runs/jobs/tm5-*.log` in the shared
  checkout, at `a36c4b1`, 2026-12-05 17:22–18:02, node a; Open MPI 5.0.9,
  nvcc 12.9.86, Quadro M2000M with driver 580.178.04 on each node):

| Check | Result |
|---|---|
| `NODES=2 NP=2 TEST_SET=cuda TEST_ATTENTION=causal bash scripts/slurm/test.sbatch`: `make BACKEND=cuda ATTENTION=causal test` | 38 passed, 1 failed (`test_golden`, below) |
| … `make BACKEND=cuda COMM=mpi ATTENTION=causal test` | 38 passed, 1 failed (the same) |
| … `make BACKEND=cuda COMM=mpi ATTENTION=causal REAL=double test` | 39/39 |
| … `make BACKEND=cuda COMM=mpi ATTENTION=causal test-mpi`, np 2 (one rank per node's GPU) | 11/11 |
| `make equiv ATTENTION=causal` (serial vs one GPU) | PASS: step-0 loss rel 8.081e-10 / 1.184e-09 (smoke / small); worst grad rel-L2 2.421e-06 / 1.795e-06; 100-step val rel 3.360e-03 / 1.692e-09; both resume directions |
| `NODES=2 NP=2 EQUIV_SET=mpi_cuda EQUIV_ATTENTION=causal bash scripts/slurm/equiv.sbatch` | PASS: step-0 loss rel 4.043e-10 / 1.184e-09; worst grad rel-L2 2.628e-06 / 1.778e-06; val rel 1.006e-06 / 0; both resume directions |

- **The one failure** is the M3.6 case, with identical values: `test_golden`
  `tiny_untied_x10`, gradient rel-L2 1.08e-4 (h1.ln1_g), 1.04e-4
  (h1.ln1_b), 1.08e-4 (h1.qkv_w), 1.03e-4 (h1.qkv_b) against 1e-4, and the
  AdamW ×5 grad norm at 1.7e-4. The double causal build matches the case to
  7.31e-14; cuBLAS float reads 3.98e-5.

**Decision (user, for the team, 2026-12-05): `causal`.**
- The cluster's GPU runs use `cuda_causal` / `mpi_cuda_causal`
  (`TRAIN_VERSION`, bench versions); the cuBLAS rows of M5.4 become the
  supplementary rows of the ablation. The build default stays
  `ATTENTION=cublas` (D-B2), so every other build and command is unchanged.
- **Tolerance change (approved with the decision; M3.6 option 3).** In the
  float causal builds only (`TSLM_ATTENTION_CAUSAL` and not
  `TSLM_REAL_DOUBLE`), `test_golden` holds `tiny_untied_x10` to **2e-4**
  instead of 1e-4, for its per-tensor gradient rel-L2 and its AdamW
  pre-clip grad-norm check (`grad_tol` in `tests/test_golden.cpp`). Every
  other check of that case (loss, logits, per-position loss, the AdamW step
  losses and final params at 1e-4), every other case and every other build
  keep their tolerances. No golden file changes.
- **Why it is justified:** the case is a ×10-scaled stress case, chosen to
  be ill-conditioned; the excess is float summation order in the causal
  GEMM (M3.6: valid orders move it between 0.68× and 1.08× of 1e-4); the
  double build passes at 7.3e-14; at the model shapes the causal gradients
  are byte-identical to cuBLAS, and both `make equiv` protocols pass on the
  cluster. The margin at 2e-4 is 1.85× (gradients) and 1.18× (grad norm).
- **Mutation check:** a planted 3e-4 relative error in every gradient
  (`grads *= 1.0003` in `check_case`, causal float build) fails
  `tiny_untied_x10` at the new tolerance (worst 3.00e-4, tol 2e-4) and
  `tiny` at 1e-4: 5 tests, 2 failed. The file was restored and touched, and
  every suite re-run.
- **Local re-check** (development M2000M, driver 580.178.04, nvcc 12.9.86,
  after the restore): `make test` 36/36 (tiny_untied_x10 worst 5.68e-06,
  tol 1e-4); `make BACKEND=cuda test` 39/39 (3.98e-05, tol 1e-4);
  `make BACKEND=cuda ATTENTION=causal test` **39/39** (1.08e-04, tol 2e-4;
  grad norm 1.7e-04, tol 2e-4); `make BACKEND=cuda ATTENTION=causal
  REAL=double test` 39/39 (7.31e-14, tol 1e-4). 0 compiler warnings.
- **Cluster re-check (V4)** at `24d3938`, 22:12–22:27, `NODES=2 NP=2
  TEST_SET=cuda TEST_ATTENTION=causal bash scripts/slurm/test.sbatch`:
  `make BACKEND=cuda ATTENTION=causal test` **39/39**, `make BACKEND=cuda
  COMM=mpi ATTENTION=causal test` **39/39** (tiny_untied_x10 1.08e-04 and
  grad norm 1.7e-04, tol 2e-4), the `REAL=double` build 39/39 (7.31e-14),
  `test-mpi` np 2 11/11; `== test.sbatch: 4 steps passed, 0 failed, 0
  skipped`.
- **Impact on other builds:** none. Serial, cuBLAS (float and double),
  causal double and every MPI build compile the same tolerance as before;
  the change is test-only (no contract, kernel or golden file).

**What this closes.** M3.6's known failure (2026-12-04 entry, option 1) is
resolved by this decision. The MPI Complete gate item "M3.5 and M3.6
verified on a GPU ... T-M5 decided" has all its parts recorded; M5.7 ticks
the gate.

## 2026-12-06: M5.5 fixed-budget runs of the four versions on the cluster (V4)

ROADMAP_MPI.md M5.5 (§7 item 8): every version trains for the same 30
minutes; the table with tokens seen and val loss is in `docs/RUNS.md`
("Cluster runs", §5), the run files in `docs/runs/m55_budget30_*/`.

- **Choices (user, 2026-12-06):** 30 minutes per run, `small` and `base`
  both; `mpi` at np 4 (1n × 4r) and np 8 (2n × 4r); `cuda_causal` on one
  GPU and `mpi_cuda_causal` at np 2 (one GPU per node), per T-M5.
- **Machine and build:** `m2000m-2n` (i7-6820HQ and Quadro M2000M, driver
  580.178.04, per node; 100 Mb/s link), Open MPI 5.0.9 with the pinned TCP
  path and `--bind-to core` (`CLUSTER_ENV` as in M5.4), nvcc 12.9.86.
  `build.sbatch` (`BUILD_SET=all`) at `b4e0908`: 8 built, 0 failed; every
  manifest records `git: b4e0908aaa90`.
- **Run:** one chain on node a, 2026-12-06 10:06–15:05: the build, a
  20-step `smoke` dry run of each of the five versions (all exit 0), then
  the ten runs one after another through `scripts/slurm/train.sbatch`
  (`TRAIN_MINUTES=30`, `TRAIN_ARGS="--batch_size <32/N> --max_steps <S>
  --eval_every <S> --ckpt_every 0"`). All ten exited 0.
- **Global batch 32 everywhere** (strong-scaling geometry), so lr and
  warmup are the presets' (§7 item 9). `max_steps` = floor(0.97 ×
  1,800,000 / median), with the medians of the M5.4 rows of the same
  version and geometry:

| Version | W-A rows (median ms) → small | W-B rows (median ms) → base |
|---|---|---|
| serial | `serial_m2000m-2n_W-A.csv` 2-4 (3786.643) → 461 | `serial_m2000m-2n_W-B.csv` 2-4 (11088.101) → 157 |
| cuda_causal | `cuda_causal_m2000m-2n_W-A.csv` 2-4 (155.915) → 11,198 | `..._W-B.csv` 2-4 (402.805) → 4,334 |
| mpi np 4 | `mpi_m2000m-2n_W-A_np4_strong.csv` 5-7 (1222.841) → 1,427 | `..._W-B_np4_strong.csv` 5-7 (3481.187) → 501 |
| mpi np 8 | `mpi_m2000m-2n_W-A_np8_strong.csv` 5-7 (1565.861) → 1,115 | `..._W-B_np8_strong.csv` 5-7 (4985.094) → 350 |
| mpi_cuda_causal np 2 | `mpi_cuda_causal_m2000m-2n_W-A_np2_strong.csv` 5-7 (684.229) → 2,551 | `..._W-B_np2_strong.csv` 8-10 (3221.593) → 541 |

**Results** (final val loss; tokens seen ÷ serial):

| Version | small | base |
|---|---|---|
| serial | 3.6567 (1.00×) | 4.2880 (1.00×) |
| mpi np 4 | 2.9058 (3.10×) | 3.3237 (3.19×) |
| mpi np 8 | 3.0492 (2.42×) | 3.6006 (2.23×) |
| mpi_cuda_causal np 2 | 2.6249 (5.53×) | 3.2625 (3.45×) |
| cuda_causal | **2.2286** (24.29×) | **2.0556** (27.61×) |

Every run reached `max_steps` inside the budget. Parallel step times
match the M5.4 medians within 0.5%.

**Caught by the dry runs (no effect on the results).** The first chain
passed the presets' `batch_size=32` to every version. `batch_size` is per
rank, so the MPI runs would have trained at gB 128, 256 and 64, against
`max_steps` computed for gB 32. The dry runs' token counts showed it; the
chain was stopped 17 s into the first (serial) run, the trainer killed,
its run directory deleted, and the chain restarted with `--batch_size
32/N`. A check of the first MPI run (np 4, step 60: 491,520 tokens = 60 ×
32 × 256) confirmed gB 32.

**Deviations and notes.**
- **Serial `base` ends inside warmup** (157 < 200 steps): lr never
  reached its peak or decayed. The presets' warmup was kept for every
  version (one recipe, as B6.5), so serial `base` is limited by its
  schedule as well as its tokens. Stated in RUNS.md.
- **Run names** are `m55_budget30_<version>[_np<N>]_<preset>`, not RUNS.md
  §2's `cl_budget<M>_<preset>_<version>_np<N>`. They were kept, because
  renaming would contradict each manifest's `run_name`.
- **Redaction:** the committed manifests read `out_dir=<RUNS_DIR>` in
  place of the cluster's private run directory (CLAUDE.md §1.7); no other
  line was changed. `log.csv` files are as written.
- **`cuda_causal` through `mpirun`:** `train.sbatch` runs only `serial`
  and `cuda` directly; `cuda_causal` (one process) went through
  `scripts/mpi_local.sh -np 1`. It trains the same (the step time matches
  the bench), but the job script is inconsistent; reported as an open
  issue, not changed in this task.

## 2026-12-06: Facts for T-M4: the cluster presets on one cluster GPU

For the team's T-M4 decision (preset and token budget of the M5.6
large-dataset run; ROADMAP_MPI.md §3). Measured on node a's Quadro M2000M
(4 GB, driver 580.178.04), causal-tile attention (T-M5), at `b4e0908`,
2026-12-06 17:21–17:30, with `bin/cuda-causal-float/bench --config
configs/<preset>.cfg --max_steps 20 --batch_size <B> --version cuda_causal
--machine_id "<cluster form>"`, 3 runs each (the W-B protocol: 3 warmup
steps discarded, median of the runs).

| Preset | Params (tied) | Batch | Median step ms (3 runs) | Peak MB | tok/s | Steps per epoch | One epoch | Rows |
|---|---|---|---|---|---|---|---|---|
| small | 1,709,568 | 32 | 155.915 | 1268.0 | 52,542 | 56,620 | 2.5 h | `bench/cuda_causal_m2000m-2n_W-A.csv` 2-4 |
| base | 5,785,088 | 32 | 402.805 | 2050.4 | 20,337 | 56,620 | 6.3 h | `bench/cuda_causal_m2000m-2n_W-B.csv` 2-4 |
| large | 14,585,856 | 32 | 910.796 | 3321.0 | 8,990 | 56,620 | 14.3 h | `bench/cuda_causal_m2000m-2n_large.csv` 2-4 |
| huge | 30,471,168 | 32 | does not fit: `cudaMalloc` of 4,876,500,992 bytes failed | | | | | none |
| huge | 30,471,168 | 16 | 877.941 | 2790.3 | 4,666 | 113,240 | 27.6 h | `bench/cuda_causal_m2000m-2n_huge_B16.csv` 2-4 |
| full | 55,800,320 | 32 | does not fit: `cudaMalloc` of 6,940,360,704 bytes failed | | | | | none |
| full | 55,800,320 | 8 | 780.956 | 2506.2 | 2,623 | 226,481 | 49.1 h | `bench/cuda_causal_m2000m-2n_full_B8.csv` 2-4 |
| huge | 30,471,168 | 24 | 1308.005 | 3952.9 | 4,697 | 75,493 | 27.4 h | `bench/cuda_causal_m2000m-2n_huge_B24.csv` 2-4 |
| full | 55,800,320 | 12 | 1147.108 | 3333.5 | 2,678 | 150,987 | 48.1 h | `bench/cuda_causal_m2000m-2n_full_B12.csv` 2-4 |

- **Spreads:** every file within ±0.03%.
- **Epoch:** steps per epoch = floor(floor((463,833,312 − 1) / 256) / B),
  the full train set at T = 256; the epoch time is steps × median step,
  an estimate from the measured step time (validation and checkpoints add
  to it).
- **`huge` and `full`** fit only at a smaller global batch on one GPU. The
  code has no gradient accumulation, so they would train at gB 16 or 8,
  which changes the lr question (§7 item 9); their presets' lr was set for
  gB 32. The B 24 / B 12 rows were added the same evening, about
  17:31–17:34, with the same protocol and binaries (rows' `git_hash`
  `b4e0908aaa90`; the checkout was at `5451e51`, which changed no source);
  spreads within ±0.03%. Both fit, `huge` at B 24 with 3952.9 MB of the
  4096 MB card. Tokens per second barely change with
  the batch (`huge` 4,666 → 4,697; `full` 2,623 → 2,678), so the epoch
  time is set by the preset, not the batch.
- **Node b** (its own Quadro M2000M, driver 580.178.04, idle, 5 MiB in use
  before the runs), same protocol and binaries (`b4e0908aaa90`), about
  17:38–17:50, rows in
  `bench/cuda_causal_m2000m-2n-nodeb_<W-B|large|huge_B24|full_B12>.csv`
  lines 2-4: `base` B 32 400.893 ms (node a 402.805), `large` B 32
  901.877 ms (910.796), `huge` B 24 1304.352 ms (1308.005), `full` B 12
  1144.343 ms (1147.108); peak memory identical on both nodes. Node b is
  0.2–1.0% faster, so the two GPUs can run two independent single-GPU
  runs at the same time, with the epoch estimates above.
- **Two GPUs across the link do not help:** the M5.4 allreduce rows put a
  `large`-sized allreduce (58.3 MB) at 5.1–7.6 s per step across the
  100 Mb/s link (`bench/allreduce_mpi_cuda_m2000m-2n.csv` lines 8-13),
  against 0.91 s of compute on one GPU.

## 2026-12-06: T-M4 decided: `large` and `huge`, one GPU each (TEAM DECISION); M5.6 started

**Decision (user, for the team, 2026-12-06),** from the measured step times
in the T-M4 facts entry above:
- The large-dataset runs are **two single-GPU `cuda_causal` runs at the
  same time**, one per node. A `cuda_causal` run makes no MPI traffic, and
  both GPUs measured alike (node b 0.2–1.0% faster).
- **Node a: `large`, one epoch** of the full train set: gB 32, 56,620
  steps (about 14.3 h estimated), the preset's lr 5e-4 and warmup 500.
- **Node b: `huge` at gB 24,** one epoch (75,493 steps, about 27.4 h
  estimated). `huge` does not fit at gB 32 on 4 GB, and the code has no
  gradient accumulation. Its lr is chosen first by a sweep on node b
  (below); its warmup is 667 steps, the preset's 500 steps kept in tokens.
- The two runs differ in global batch; each record states its lr and gB
  (ROADMAP_MPI.md §7 item 9).

**Started 2026-12-06** at checkout `7de348d` (binaries built at `b4e0908`;
no source change since), `CLUSTER_ENV` as in M5.4/M5.5.

| Node | Run | Command (train.sbatch variables) | Started |
|---|---|---|---|
| a | `cl_full_large_cuda_causal_np1` | `NODES=1 TRAIN_VERSION=cuda_causal TRAIN_CONFIG=configs/large.cfg TRAIN_MINUTES=1080 LAUNCH_TIMEOUT=66000 TRAIN_ARGS="--max_steps 56620 --log_every 50 --eval_every 500 --ckpt_every 988"` | 17:47 |
| b | `cl_lrsweep_huge_cuda_causal_np1_lr<lr>`, lr 4e-4, 3.46e-4, 3e-4 in turn | `NODES=1 TRAIN_VERSION=cuda_causal TRAIN_CONFIG=configs/huge.cfg TRAIN_MINUTES=30 LAUNCH_TIMEOUT=2700 TRAIN_ARGS="--batch_size 24 --lr <lr> --warmup_steps 667 --max_steps 75493 --log_every 50 --eval_every 250 --ckpt_every 0"` | 17:48 |

- **ckpt_every** 988 = floor(15 × 60,000 / 910.796), RUNS.md §4.
- **The sweep** uses the full run's schedule shape (warmup 667, cosine
  over 75,493 steps), so at ~1,300 steps each run is just past its peak
  lr. The runs are compared on val loss at the last eval step all three
  reach. Short sweeps favour higher lr; the choice takes that into
  account and is recorded with the val losses before the `huge` run
  starts.
- **Launch timeout (found while preparing the runs):** outside Slurm,
  `launch_timeout` in `scripts/slurm/common.sh` returns 3600 s unless
  `LAUNCH_TIMEOUT` is set, even when `JOB_MINUTES` or `TRAIN_MINUTES`
  allows a longer run, so a long hostfile-mode `train.sbatch` run would be
  killed after one hour. Both runs set `LAUNCH_TIMEOUT` (checked on the
  running `timeout -k 10 66000` / `2700`). The script is not changed here;
  reported as an open issue.

## 2026-12-06: M5.6 `huge` lr chosen by the sweep (4e-4); the `huge` run started

**Sweep** on node b, 17:48–19:23 (`runs/jobs/m56-lrsweep-*.log`; run files
in `docs/runs/cl_lrsweep_huge_cuda_causal_np1_lr<lr>/`, `out_dir`
redacted). `huge`, gB 24, warmup 667, cosine over 75,493 steps, 30 min
each; every run stopped on its budget (`time budget of 30 min reached at
step 1343/1345 of 75493`), median step 1304.7–1307.2 ms. Val loss:

| Step | lr 4e-4 (preset) | lr 3.46e-4 (√ rule) | lr 3e-4 (linear rule) |
|---|---|---|---|
| 250 | **4.0825** | 4.1487 | 4.2223 |
| 500 | **3.3561** | 3.4121 | 3.4660 |
| 750 | **2.9415** | 2.9708 | 3.0129 |
| 1000 | **2.6797** | 2.7135 | 2.7540 |
| 1250 | **2.4963** | 2.5310 | 2.5648 |

**Choice: lr 4e-4.** It leads at every eval step by a steady margin
(0.035 over 3.46e-4 at step 1,250), so this is not the close call where
the plan was to step one value lower. The best value is the highest one
tried, and short sweeps favour higher lr; no value above the preset was
tried, because a higher lr is untested over 75,000 steps at gB 24 and a
late divergence would cost far more than a slightly low lr. The preset's
value is also the only one with a prior rationale (configs/huge.cfg).

**`huge` run started** on node b at 19:23 at checkout `7de348d` (binaries
`b4e0908`): `cl_full_huge_cuda_causal_np1`, `NODES=1
TRAIN_VERSION=cuda_causal TRAIN_CONFIG=configs/huge.cfg TRAIN_MINUTES=2100
LAUNCH_TIMEOUT=127800 TRAIN_ARGS="--batch_size 24 --lr 4e-4
--warmup_steps 667 --max_steps 75493 --log_every 50 --eval_every 500
--ckpt_every 688"` (ckpt_every = floor(15 × 60,000 / 1308.005)). Checked
on the running process: `timeout -k 10 127800`, 4003 MiB on node b's GPU.

**`large` at that time:** step 6,300 of 56,620, 902–909 ms per 20-row
block of `log.csv` (bench 910.8 ms; node a not slowed by node b's runs or
the shared disk), no GPU throttling on either node.

## 2026-12-07: M5.7: the MPI Complete gate checklist; launch timeout of hostfile-mode training; NOT SIGNED OFF

**Gate (ROADMAP_MPI.md §12): not signed off.** The checklist is ticked
with evidence for 10 of 12 items. Open:
- **Item 8:** the M5.6 `large` and `huge` runs are still training on the
  cluster, and their samples are not scored yet.
- **Item 9:** seven Phase B bench manifests
  (`bench/cuda_pre-m35{,-repeat}_W-{A,B}.manifest.txt`,
  `bench/serial_i7-6820HQ-performance_W-{A,B,C}.manifest.txt`) hold paths
  under the M2000M machine's home directory, which name its user. Committed
  bench files are never edited (ROADMAP §12), so redacting them needs a team
  decision. They are left as they are.
- **Sign-off:** the team's decision, after M5.6. The B6.5 sample scores
  from Phase B are also still pending.

**Local checks (container, Intel Xeon @ 2.30 GHz, Open MPI 4.1.6),** from
scratch (`rm -rf build/release-cpu-serial-float
build/release-cpu-mpi-float`):

| Check | Result |
|---|---|
| `make test` | 36 passed, 0 failed; smoke val 5.7445; `test_signoff` final params FNV-1a `0d80323551e3bb51` |
| `make COMM=mpi test` | 36 passed, 0 failed |
| `make COMM=mpi test-mpi` (np 2 4) | 18 passed, 0 failed |
| `make dist` | exit 0 (purity check passed; the tarball was deleted afterwards) |

**Launch timeout of `train.sbatch` outside Slurm (the open issue from the
T-M4 entry).** Before this change, `launch_timeout` returned 3600 s without
`LAUNCH_TIMEOUT`, so a long hostfile-mode run was killed after one hour.
The M5.6 runs set `LAUNCH_TIMEOUT` by hand and are not affected.
- **`train.sbatch`:** outside Slurm, without `LAUNCH_TIMEOUT`, it now
  exports `LAUNCH_TIMEOUT = (max_minutes + TRAIN_MARGIN_MIN) × 60`, rounded
  up to whole seconds. Under Slurm, or with `LAUNCH_TIMEOUT` set, nothing
  changes.
- **`common.sh` `launch_timeout`:** outside Slurm it now uses `JOB_MINUTES`
  × 60 (a positive whole number, else exit 2) before the 3600 s default.
- **`train.sbatch` with `TRAIN_VERSION=cuda_causal`:** it now runs the
  process directly under `timeout`, as `serial` and `cuda` do, instead of
  through `launch` (mpirun -np 1 of a non-MPI binary).
- **Checked in the container (V2):**
  - shellcheck clean;
  - `launch_timeout`: none → 3600; `JOB_MINUTES=120` → 7200; plus
    `LAUNCH_TIMEOUT=500` → 500; `JOB_MINUTES=1.5` → error;
  - `train.sbatch` `serial` `smoke`, `TRAIN_MINUTES=0.05`: `timeout -k 30
    603`, stopped on its budget at step 142, exit 0;
  - `mpi` at `NP=2`: `MPI_TIMEOUT=603`, stopped at step 124, exit 0;
  - `cuda_causal` with a temporary stub `train_cuda` (deleted afterwards),
    `TRAIN_MINUTES=1080`: `timeout -k 30 65400`, run directly; with
    `LAUNCH_TIMEOUT=500`: `timeout -k 30 500`.
  - **NOT RUN ON THE CLUSTER.** Do not pull this into the shared cluster
    checkout while the M5.6 runs are going.

**Docs:**
- **README:** Phase M status block; the cluster survey and jobs marked as
  run (M5.1–M5.6); the cluster presets line.
- **`scripts/slurm/README.md`:** status line; section 6 lists the commands
  as run on the cluster; the time-budget bullet.
- **`docs/HANDOFF.md`:** "Phase M final notes".
- **ROADMAP_MPI.md §12:** the checklist with evidence.

## 2026-12-07: M5.6 `large` run complete (V4); samples generated

`cl_full_large_cuda_causal_np1` on node a (Quadro M2000M, driver
580.178.04; `bin/cuda-causal-float/train_cuda` built at `b4e0908`):
- **Completed** at 08:13 on 12-07, exit 0: 56,620 steps (one epoch of the
  full train set), 463,831,040 tokens, `done:` 51,903.7 s (14 h 25 min),
  inside the 1,080-minute budget; median step 901.3 ms (bench 910.8 ms,
  `bench/cuda_causal_m2000m-2n_large.csv`).
- **Val loss:** final 1.4787 (ppl 4.39) at step 56,620; best 1.4783 at
  step 56,500 (114 evals, one every 500 steps).
- **Samples:** `bin/cuda-causal-float/eval --ckpt
  <RUNS_DIR>/cl_full_large_cuda_causal_np1/ckpt_56620.bin` on node a's GPU
  (12 s, while `huge` trained on node b), the B6.5 prompts and settings
  (`fnv1a64 51700c15ae06f2f6`). Scoring by two raters is pending
  (milestone `cuda_causal@m2000m_2n-large-step56620`).
- **Committed:** `docs/runs/cl_full_large_cuda_causal_np1/` (`log.csv` as
  written; `manifest.txt` and `samples_56620.txt` with the private run
  directory replaced by `<RUNS_DIR>` in their `out_dir` / `# checkpoint:`
  lines; `curves.svg` from `dev_only/plot_log.py`). The 58 checkpoints
  stay on the cluster.
- **`huge`** was at step 32,750 of 75,493 at 08:16, on pace for about
  01:00 on 12-08.

## 2026-12-08: M5.6 `huge` run complete (V4), after one stow and resume

`cl_full_huge_cuda_causal_np1` on node b (Quadro M2000M, driver
580.178.04; `bin/cuda-causal-float/train_cuda` built at `b4e0908`; shared
checkout kept at `7de348d` throughout):
- **Interruption:** the first job (launched 19:23:44 on 12-06) was stopped
  with SIGTERM (exit 143) at 11:20:50 on 12-07, right after the checkpoint
  at step 40,592, to free node b for a while. The trainer has no
  checkpoint-on-signal, so the stop was timed just after a checkpoint; no
  steps were lost. The first job therefore has no `done:` line.
- **Resume:** 17:34:30 on 12-07, same node, checkout, binary, data (FNV
  hashes checked by the trainer) and command, from `ckpt_latest.bin`
  (byte-identical to `ckpt_40592.bin`); `train.sbatch` added `--resume`.
  The resumed job's `manifest.txt` is the committed one.
- **Completed** at 07:19:20 on 12-08, exit 0: 75,493 steps (one epoch at
  gB 24), 463,828,992 tokens, inside the 2,100-minute budget. **Wall time
  106,910.9 s (29 h 42 min)** = 57,426 s for the first job (launch to stop,
  15 h 57 min) + 49,484.9 s `done:` for the resumed job. This includes 64.3 s
  (median) per checkpoint every 688 steps, written over node b's 100 Mb/s
  link. Median step 1,304.0 ms (bench 1,304.4 ms,
  `bench/cuda_causal_m2000m-2n-nodeb_huge_B24.csv`).
- **Val loss:** final 1.3598 (ppl 3.90) at step 75,493, which is also the
  best (151 evals, one every 500 steps). **Caveat:** at gB 24 the val set
  is the first 480 val chunks (`val_batches` 20 × 24), not the 640 used by
  `large` and the gB 32 runs. Its losses are not on the same set as
  `large`'s 1.4787 and are always reported with this note.
- **Committed:** `docs/runs/cl_full_huge_cuda_causal_np1/` (`log.csv` as
  written; `manifest.txt` with the private run directory replaced by
  `<RUNS_DIR>` in its `out_dir` and `resume` lines; `curves.svg` from
  `dev_only/plot_log.py`). The 110 checkpoints stay on the cluster.
- **Samples** (added 2026-12-08 10:59): `bin/cuda-causal-float/eval --ckpt
  <RUNS_DIR>/cl_full_huge_cuda_causal_np1/ckpt_75493.bin` on node b's GPU
  (52 s) after the restart sweep, the B6.5 prompts and settings
  (`fnv1a64 51700c15ae06f2f6`); `samples_75493.txt` with the `# checkpoint:`
  path redacted. Scoring by two raters pending (milestone
  `cuda_causal@m2000m_2n-huge-step75493`).

## 2026-12-08: second epoch of `large` (V4), and the `huge` restart sweep

Procedure: `docs/EPOCH2.md` (restart with a fresh cosine: `--warmup_steps
E1 --max_steps E1+K --lr <peak>`; no code change). All runs on the
`7de348d` checkout with the `b4e0908` binaries, `cuda_causal`, one GPU.

**`large` restart sweep** (node a, 2026-12-07 18:06–20:12; 2,000 steps from
`ckpt_56620.bin`, val at 58,620): control (5e-5 constant) 1.4794; 7.5e-5
1.4658; 1.5e-4 1.4739; 3e-4 1.4913. The lowest candidate won, and a short
sweep favors low peaks (EPOCH2 §5), so **1e-4** was chosen (user,
2026-12-07). The pre-flight (at 1.5e-4, before the sweep) passed: resume at 56,620, lr 1.5e-4 at 56,621.

**`large` epoch 2:** `cl_ep2_large_cuda_causal_np1` on node a, `TRAIN_ARGS="--lr
1e-4 --warmup_steps 56620 --max_steps 113240 --log_every 50 --eval_every 500
--ckpt_every 988"`, `TRAIN_MINUTES=1000`, `LAUNCH_TIMEOUT=61200`. 20:15:37
on 12-07 to 10:44:50 on 12-08, exit 0, `done:` 52,149.8 s (14 h 29 min),
median step 905.2 ms. **Val 1.4787 → 1.4352 (ppl 4.39 → 4.20), −0.0435**;
the restart bump peaked at 1.5036 (step 58,500), and val crossed below the
epoch-1 value at step 80,500. Samples on node a's GPU (12 s), milestone
`cuda_causal@m2000m_2n-large-ep2-step113240`. Files:
`docs/runs/cl_ep2_large_cuda_causal_np1/`.

**`huge` restart sweep** (node b, 2026-12-08). It ran unattended after epoch 1
ended (`runs/jobs/ep2_huge_chain.sh`, gitignored): a gate on a clean finish,
the pre-flight (1.2e-4, max 121,493; passed: resume at 75,493, lr 0.00012
at 75,494, steps increasing, loader epoch 1), then the sweep. The chain
stopped falsely after the pre-flight because its lr check read the
`log.csv` header row. The check was fixed, and the sweep alone ran from
07:37 to 10:43 (`EP2_ARGS="--batch_size 24"`, 2,000 steps from
`ckpt_75493.bin`, about 46.5 min per run). Val (480 chunks) at 77,493:
control (4e-5 constant) 1.3579; **6e-5 1.3457**; 1.2e-4 1.3537; 2.4e-4
1.3724 (epoch 1 ended at 1.3598). The lowest candidate won again;
EPOCH2 §5 rule → geometric middle of 6e-5 and 1.2e-4 = **8.5e-5
recommended** for `huge`'s partial epoch 2 (awaiting the user).

## 2026-12-08: second epoch of `base` (V4)

Procedure `docs/EPOCH2.md`; node b (Quadro M2000M, driver 580.178.04),
`7de348d` checkout, `b4e0908` binaries, `cuda_causal`, one GPU.
- **Staging:** epoch 1 (`cuda_base_full`, gB 32, 56,620 steps, val 1.6451)
  lives in node a's local runs. Its `log.csv` and `ckpt_56620.bin` were
  streamed into `<RUNS_DIR>/cuda_base_full` through the cluster account, and
  the sha256 hashes match. The data files are the same (meta FNV hashes, §3).
- **Pre-flight** at 1.8e-4: passed (resume at 56,620, lr 1.8e-4 at 56,621,
  loader epoch 1, steps increasing).
- **Sweep** (11:35–12:32, 2,000 steps each, val at 58,620): control (6e-5
  constant) 1.6462; **9e-5 1.6302**; 1.8e-4 1.6378; 3.6e-4 1.6533. The
  lowest candidate won, as for `large` and `huge`. The geometric middle of
  9e-5 and 1.8e-4 is **1.27e-4**, confirmed by the user.
- **Epoch 2:** `cl_ep2_base_cuda_causal_np1`, `TRAIN_CONFIG=configs/base.cfg
  TRAIN_MINUTES=450 LAUNCH_TIMEOUT=28200 TRAIN_ARGS="--lr 1.27e-4
  --warmup_steps 56620 --max_steps 113240 --log_every 50 --eval_every 500
  --ckpt_every 2234"`. It ran from 13:45:12 to about 20:15, `done:` 23,332.7 s
  (6 h 29 min), with a median step of 400.4 ms. **Val 1.6451 → 1.6031 (ppl
  5.18 → 4.97), −0.0420**; best 1.6029 at step 112,500. The restart bump
  peaked at 1.6748 (58,500), and val crossed below epoch 1's value at
  82,500.
- **Exit status not in the log:** the launch command's `echo "### exit $?"`
  was over-escaped and wrote the text literally. Completion is shown by
  `done: 113240 steps` and by `train.sbatch` reporting step 113240 of
  113240. The `huge` epoch-2 launch has the same slip; later launches use
  corrected quoting.
- **Samples:** `bin/cuda-causal-float/eval --ckpt
  <RUNS_DIR>/cl_ep2_base_cuda_causal_np1/ckpt_113240.bin` on node b,
  milestone `cuda_causal@m2000m_2n-base-ep2-step113240`.

## 2026-12-09: second epoch of `small` (V4)

Same procedure, node, checkout and binaries as `base` (entry above).
- **Staging:** `cuda_small_full` (epoch 1, gB 32, 56,620 steps, val 2.0375)
  was streamed into `<RUNS_DIR>/cuda_small_full`; the sha256 hashes match.
- **Pre-flight** at 3e-4: passed (lr 3e-4 at 56,621, loader epoch 1).
- **Sweep** (20:24–20:46 on 12-08, 2,000 steps each, val at 58,620): control
  (1e-4 constant) 2.0384; **1.5e-4 2.0185**; 3e-4 2.0239; 6e-4 2.0360. The
  lowest candidate won, the same pattern as on every preset. The geometric
  middle of 1.5e-4 and 3e-4 is **2.12e-4**, confirmed by the user.
- **Epoch 2:** `cl_ep2_small_cuda_causal_np1`, `TRAIN_CONFIG=configs/small.cfg
  TRAIN_MINUTES=180 LAUNCH_TIMEOUT=12000 TRAIN_ARGS="--lr 2.12e-4
  --warmup_steps 56620 --max_steps 113240 --log_every 50 --eval_every 500
  --ckpt_every 5773"`. It ran from 22:38:35 to 01:07:59, exit 0, `done:`
  8,961.5 s (2 h 29 min), with a median step of 155.2 ms. **Val 2.0375 →
  2.0029 (ppl 7.67 → 7.41), −0.0346**; best 2.0022 at step 112,500. The
  restart bump peaked at 2.0697 (58,500), and val crossed below epoch 1's
  value at 86,000.
- **Samples:** `bin/cuda-causal-float/eval --ckpt
  <RUNS_DIR>/cl_ep2_small_cuda_causal_np1/ckpt_113240.bin` on node b,
  milestone `cuda_causal@m2000m_2n-small-ep2-step113240`.
- **Gains across presets** (epoch 1 → epoch 2 val): `small` −0.0346, `base`
  −0.0420, `large` −0.0435. All three are below the ranges estimated before
  the runs (`small` 0.045–0.08, `base` and `large` 0.05–0.11).

## 2026-12-09: partial second epoch of `huge` (V4)

Procedure `docs/EPOCH2.md`; node a (Quadro M2000M, driver 580.178.04),
`7de348d` checkout, `b4e0908` binaries, `cuda_causal`, one GPU, gB 24.
- **Sweep:** EPOCH2 §5.2 and the 2026-12-08 `large` entry above: 6e-5 won
  (val 1.3457 at 77,493); the geometric middle with 1.2e-4 is **8.5e-5**,
  confirmed by the user.
- **Length:** a full epoch 2 (75,493 steps at about 1.305 s) did not fit
  before the 12-09 deadline, so K = 53,460 steps were run with the cosine
  scaled to them (`--max_steps 128953` = 75,493 + 53,460): a complete
  decay over about 71% of a second pass, not a cut-off full epoch.
- **Launch:** `cl_ep2_huge_cuda_causal_np1`, `TRAIN_CONFIG=configs/huge.cfg
  TRAIN_MINUTES=1331 LAUNCH_TIMEOUT=81060 TRAIN_ARGS="--batch_size 24 --lr
  8.5e-5 --warmup_steps 75493 --max_steps 128953 --log_every 50
  --eval_every 500 --ckpt_every 688"`.
- **Result:** 11:33:17 on 12-08 to 07:15:21 on 12-09, `done:` 70,921.0 s
  (19 h 42 min), median step 1305.2 ms. **Val (480 chunks) 1.3598 → 1.3175
  (ppl 3.90 → 3.73), −0.0423**; best 1.3172 at step 128,500. The restart
  bump peaked at 1.3878 (81,000), and val crossed below epoch 1's value at
  100,000. With 71% of an epoch, the gain is about the same as `base`
  (−0.0420) and `large` (−0.0435) got from a full one.
- **Exit status not in the log:** the launch has the over-escaped
  `### exit $?` line described in the `base` entry. Completion is shown by
  `done: 128953 steps` and by `train.sbatch` reporting step 128953 of
  128953.
- **Samples:** `bin/cuda-causal-float/eval --ckpt
  <RUNS_DIR>/cl_ep2_huge_cuda_causal_np1/ckpt_128953.bin` on node a,
  milestone `cuda_causal@m2000m_2n-huge-ep2-step128953`.
- **Files:** `docs/runs/cl_ep2_huge_cuda_causal_np1/`.

## 2026-12-09: 30-minute fixed-budget runs of `large` and `huge` (V4)

They complete the M5.5 fixed-budget table for the two cluster presets. Both
ran on node b (Quadro M2000M, driver 580.178.04), `cuda_causal`, one GPU,
with the `b4e0908` binaries and the `7de348d` checkout, one after the other
(`runs/jobs/b4_budget30.sh`, gitignored), from 01:23 to 02:24 on 12-09.
- **max_steps** = floor(0.97 × 1,800,000 / node b bench median ms), as in
  M5.5: `large` 1,935 (901.877 ms), `huge` 1,338 (1,304.352 ms,
  `bench/cuda_causal_m2000m-2n-nodeb_huge_B24.csv`).
- **Warmup deviation:** 200 steps for `large` and 267 for `huge`. Both are
  M5.5's 1.6 M warmup tokens (200 × 32 × 256 and 267 × 24 × 256), instead of
  the configs' 500 / 667, which would be 26% / 50% of a 30-minute run.
  The lr is the configs' (5e-4) for `large` and the M5.6 sweep's 4e-4 for
  `huge` at gB 24.
- **Results:** both exit 0 and reached `max_steps`; no budget stop.
  - `large`: `done:` 1781.6 s, val 2.2327 (ppl 9.33), median 901.4 ms.
  - `huge`: `done:` 1817.7 s including the final validation, val 2.4357
    (ppl 11.42) on the first 480 val chunks, median 1303.6 ms.
  - At this budget the order is `base` < `small` < `large` < `huge`: the
    larger models see fewer tokens.
- **Files:** `docs/runs/m55_budget30_cuda_causal_{large,huge}/` (`log.csv`,
  `manifest.txt` with `out_dir=<RUNS_DIR>`, `curves.svg`).
