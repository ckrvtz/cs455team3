# Code guide

**Project size:** 19,305 lines of code in 180 files: **core code** 7,569 (`include/`, `src/`, `apps/`), **tests** 9,124 (`tests/`, including `tests/mpi/`), **scripts** 2,612 (`scripts/`, `Makefile`, `dev_only/`). These count non-blank, non-comment lines in tracked source files. With comments and blank lines included the total is 26,821 (core 11,191, tests 11,603, scripts 4,027). Golden data, fixtures, configs and docs are not counted.

A walk through every file and every function in the repository: what each one does, and how it fits into the project. It is written for teammates and reviewers who know the goal of the project but not the code. Contracts and full detail stay in the file header comments and the roadmaps. This guide points to them and does not repeat them.

*As of 2026-12-07 (Phase M, after M5.7). Generated data files (`bench/`, `docs/runs/`, `docs/profile/`, `tests/golden/`, `tests/fixtures/`) are described per directory, not per file.*

## Contents

1. [Overview](#1-overview)
2. [Core library](#2-core-library-includetslm-and-srccommonbackendcommdata)
3. [Ops, model and optimizer](#3-ops-model-and-optimizer-srcops-srcmodel-srcoptim)
4. [Training, evaluation and tools](#4-training-evaluation-and-tools-srctrain-and-apps)
5. [Tests](#5-tests-tests)
6. [Scripts](#6-scripts-scripts)
7. [Configuration and evaluation data](#7-configuration-and-evaluation-data)
8. [Documentation and top-level files](#8-documentation-docs-and-top-level-files)
9. [Offline developer tools](#9-offline-developer-tools-dev_only)

## 1. Overview

### 1.1 What the project is
The project trains a small GPT-style language model (pre-LayerNorm decoder, tied embeddings, 10,000-token vocabulary) on the TinyStories dataset. The same model is trained in four builds, so their speed can be compared on equal terms:

| Build | Make command | Training binary | What changes |
| --- | --- | --- | --- |
| Serial | `make` | `bin/train_serial` | The reference: single-threaded C++17, cache-blocked and auto-vectorised, with no threads, BLAS or intrinsics. |
| CUDA | `make BACKEND=cuda` | `bin/cuda-float/train_cuda` | The ops run as CUDA kernels on one GPU, with cuBLAS for the matrix products only. |
| Serial + MPI | `make COMM=mpi` | `bin/mpi-float/train_mpi` | Data parallelism over CPU cores and nodes: one rank per core, gradients averaged with one `MPI_Allreduce` per step. |
| CUDA + MPI | `make BACKEND=cuda COMM=mpi` | `bin/mpi-cuda-float/train_mpi_cuda` | Data parallelism over GPUs: one rank per GPU, with device gradients staged through one host buffer. |

Other variables select further variants: `REAL=double` (the gradient-check build), `MODE=debug` (sanitizers), `MODE=profile` (gprof) and `ATTENTION=causal` (causal-tile attention in CUDA builds).

### 1.2 How one source tree makes four builds
The design keeps every difference between the builds behind three narrow interfaces, chosen at compile time by the Makefile:

- **`ops.h`** (the math). Every tensor computation is an `ops::` free function on raw pointers. The serial build compiles `src/ops/*_cpu.cpp`; the CUDA build compiles `src/ops/*_cuda.cu` instead.
- **`backend.h`** (memory). Every tensor buffer comes from `dev_malloc` and moves with `copy_h2d`/`copy_d2h`. Host memory in the CPU build, GPU memory in the CUDA build.
- **`comm.h`** (communication). `comm_broadcast` after init, and one `comm_allreduce_avg(grads)` per step. No-ops in the serial build, OpenMPI in the MPI build.

Everything above these interfaces is shared unchanged by all four builds: `model/`, `optim/`, `train/`, `data/` and `apps/`. Parameters, gradients and the AdamW moments each live in one flat buffer laid out by `layout.h`. That is why a checkpoint written by any build loads in any other.

### 1.3 One training step
```
DataLoader (host) ─ this rank's rows of the global batch ─► copy_h2d
zero grads ─► model_forward (ops::) ─► model_backward (ops::, accumulating)
─► comm_allreduce_avg(grads) ─► clip_grad_norm ─► adamw_update (ops::)
```
The order is fixed (CLAUDE.md §4.7). Every rank holds bit-identical parameters after every step, and the training loop never allocates.

### 1.4 Directory map
| Path | Contents | Section |
| --- | --- | --- |
| `include/tslm/` | Public headers: the contracts (`ops.h`, `backend.h`, `comm.h`, `layout.h`, checkpoint and log formats) and every module's API. | 2–4 |
| `src/common/` | Build tag, `CHECK`, config parsing, logging, tensor files. | 2 |
| `src/backend/` | CPU and CUDA memory backends. | 2 |
| `src/comm/` | Serial and MPI communication. | 2 |
| `src/data/` | Tokenizer, data preparation, token files, data loader. | 2 |
| `src/ops/` | Kernels: one CPU and one CUDA file per op family. | 3 |
| `src/model/`, `src/optim/` | Layout, model wiring, optimizer driver. | 3 |
| `src/train/` | Training loop, checkpoints, evaluation, generation, gradcheck, benchmarks. | 4 |
| `apps/` | Thin `main` programs, one per binary. | 4 |
| `tests/` | One suite for every build, plus multi-rank tests and test data. | 5 |
| `scripts/` | Benchmarks, equivalence, profiling, launchers and cluster jobs. | 6 |
| `configs/`, `eval/` | Model presets; prompts, rubric and scores. | 7 |
| `docs/`, top level | Roadmaps, decisions, profiles, runs, reports, build system. | 8 |
| `dev_only/` | Offline Python for golden files and plots (never part of the build). | 9 |
| `data/`, `runs/`, `bin/`, `build/` | Generated locally and gitignored. | — |

## 2. Core library: `include/tslm/` and `src/{common,backend,comm,data}/`

The headers in `include/tslm/` are the library's public interface. Each one starts with a comment that states its contract: shapes, file formats, and the semantics every build must keep. Functions are described once, next to the file that defines them. A header's entry lists only what is defined in the header itself (inline functions and classes).

### 2.1 Build selection, errors and basics

#### `include/tslm/common.h`
The first include of every project file. It defines `real_t`, the tensor element type: `float`, or `double` in the `REAL=double` gradient-check build. It also pulls in `CHECK`. It must stay plain C++17 so nvcc can compile it.

#### `include/tslm/build_config.h`
Turns the Makefile's macros into compile-time build selection. Exactly one of each pair must be set: `TSLM_BACKEND_CPU|CUDA`, `TSLM_COMM_SERIAL|MPI` and `TSLM_REAL_FLOAT|DOUBLE`, plus the optional `TSLM_ATTENTION_CAUSAL`. A missing or conflicting choice fails with `#error`. This is how one source tree produces the four builds with no runtime dispatch.

#### `src/common/build_config.cpp`
| Function | What it does |
| --- | --- |
| `build_description` | Returns a human-readable build tag such as `backend=cuda comm=mpi real=float mode=release attention=causal`. Manifests, eval output and sample headers record it, so every result names the build that produced it. |

#### `include/tslm/check.h`
Defines `CHECK(cond, fmt, ...)`, the project's always-on fatal assertion. On failure it prints the condition, file, line and a formatted message, then aborts. It also defines `CUDA_CHECK` and `CUBLAS_CHECK`, which compile only in CUDA builds, so a misplaced call cannot slip into the serial build. Host code only: kernels never call it.

#### `src/common/check.cpp`
| Function | What it does |
| --- | --- |
| `check_fail` | Out-of-line body of a failed `CHECK`: formats the message to stderr and calls `std::abort()`. Kept out of line so the macro stays small at every call site. |

### 2.2 Configuration and logging

#### `include/tslm/config.h`
Declares `ModelConfig` (vocabulary, context, layers, width, heads, tied head) and `TrainConfig` (data paths, batch, schedule, optimizer, logging, checkpoint and budget settings). Values are applied in order: defaults, then a `key=value` config file, then `--key value` overrides. Unknown keys are errors. The text form round-trips bit-exactly, so `manifest.txt` can be reloaded as a config.

#### `src/common/config.cpp`
| Function | What it does |
| --- | --- |
| `fields` | The single table that maps every config key to its type and storage. Parsing, validation and printing all walk it, so a new key is added in one place. |
| `fail` | Stores an error message for the caller and returns `false`; shared by the parsers. |
| `trim` | Strips surrounding whitespace from a key or value. |
| `parse_int`, `parse_u64`, `parse_double` | Strict number parsing: the whole string must be consumed and must not overflow. `"32x"` or `"1e999"` is rejected instead of silently truncated. |
| `format_value` | Prints one field. Doubles use `%.17g` so the printed config reparses to identical bits. |
| `config_set` | Sets one key from its string value, rejecting unknown keys and malformed values. |
| `config_parse_text` | Applies a whole `key=value` text: comments, blank lines and duplicate-key detection. |
| `config_load_file` | Reads a file and hands it to `config_parse_text`. |
| `config_parse_args` | Applies the command line: an optional `--config <path>` first, then each `--key value` override, each at most once. |
| `config_validate` | Range and consistency checks (width divisible by heads, `seq_len <= max_seq_len`, positive batch, lr range, ...). Bad settings fail before any memory is allocated. |
| `config_to_text` | Every key in a fixed order. This text is embedded in each run's `manifest.txt`. |
| `config_save_file` | Writes `config_to_text` to a file. |
| `config_from_args_or_die` | The usual app entry point: defaults, then arguments, then validation, aborting with a clear message on any error. |

#### `include/tslm/logging.h`
Console logging (`log_info`, `log_warn`) and the frozen 14-column `log.csv` format: the `LogRow` struct and the `CsvLog` writer class. Every build writes the same columns, so runs can be compared row by row.

#### `src/common/logging.cpp`
| Function | What it does |
| --- | --- |
| `log_info`, `log_warn` | printf-style messages to stdout or stderr (`warning:` prefix), flushed at once so progress shows promptly in job logs. |
| `fmt_opt` | Formats an optional value; NaN (not evaluated at this step) becomes an empty CSV field. |
| `format_log_row` | One `log.csv` row: `%.9g` for losses, lr and norms (enough to tell any two floats apart), `%.3f` for timings. |
| `CsvLog::open` | Creates or truncates `log.csv` and writes the header. |
| `CsvLog::open_resume` | Reopens a run's log on resume. Keeps the header and rows up to the checkpoint step, and drops later rows because those steps will be rerun. |
| `CsvLog::write` | Appends one row and flushes it, so an aborted run still keeps every logged row. |
| `CsvLog::close` | Closes the file. |

#### `include/tslm/timer.h`
Per-phase wall-clock timing for the training step. The phases are data, forward, backward, communication and optimizer, matching the `log.csv` and bench columns. `begin`/`end` call `dev_sync()` before reading the clock, so asynchronous GPU work is charged to the phase that launched it.

| Function | What it does |
| --- | --- |
| `phase_name` | The column name of a phase (`"fwd"`, `"comm"`, ...). |
| `now_seconds` | Seconds on the monotonic clock. |
| `PhaseTimer::reset` / `begin` / `end` / `ms` / `total_ms` / `check_phase` | Zero the accumulators, open or close one phase (nesting is a CHECK failure, so phases partition the step), read one phase or the total, and validate a phase index. |

#### `include/tslm/rng.h`
The project's own deterministic random numbers: xoshiro256** seeded by splitmix64, implemented from the published definitions (credited in `THIRD_PARTY.md`). Each `(seed, stream)` pair gives an independent sequence: one stream per parameter tensor, `100 + epoch` for data order, and a separate one for sampling. This is what makes same-seed runs bit-identical across builds.

| Function | What it does |
| --- | --- |
| `rotl64`, `mix64`, `splitmix64_next` | Bit rotation, the splitmix64 output mix, and one splitmix64 step, used to seed the generator. |
| `Rng::Rng(seed, stream)` | Derives the 256-bit state from the seed and stream. |
| `Rng::from_state` | Builds a generator from a raw state, for known-answer tests against the reference algorithm. |
| `Rng::next_u64` | One xoshiro256** output. |
| `Rng::uniform` | A uniform double in [0, 1) with 53 random bits. |
| `Rng::uniform_int` | A uniform integer in [0, n) without modulo bias (rejection sampling). |
| `Rng::normal` | A standard normal (Box-Muller in double, no cached value), plus a mean/stddev overload; used for weight initialization. |

### 2.3 Device memory: the backend shim

#### `include/tslm/backend.h`
The device-memory contract. All tensor memory (parameters, gradients, AdamW state, activations) is allocated and copied through these functions, never with `malloc` or `memcpy` in model or training code. That rule let the CUDA build swap in device memory without changing the model.

#### `src/backend/backend_cpu.cpp`
The CPU implementation: "device" memory is aligned host memory.

| Function | What it does |
| --- | --- |
| `check_copy_args` | Rejects null pointers and overlapping copy regions, matching `cudaMemcpy`'s rules so the CPU build catches the same mistakes. |
| `mark_used` | Records that the backend has been touched, so a late `dev_init` call is caught. |
| `dev_init` | Checks that it is called once, before any other `dev_*` call, with a valid local rank. There is no device to select on the CPU, but the order rule is the same as on the GPU. |
| `dev_peak_bytes` | High-water mark of bytes allocated through `dev_malloc`. |
| `dev_malloc`, `dev_free` | 64-byte-aligned allocation. A small header records each block's size for live-byte and peak accounting, and catches a double free. Aborts on failure. |
| `dev_memset` | Sets bytes. |
| `copy_h2d`, `copy_d2h`, `copy_d2d` | Copies named by direction. On the CPU they are all `memcpy`, but call sites still say which direction matters on a GPU. |
| `dev_sync` | No-op on the CPU. |
| `dev_name` | Returns `"cpu"`. Bench rows take the CPU model from the machine description instead. |

#### `src/backend/backend_cuda.cu`
The CUDA implementation. It also owns the only process-wide GPU state: the cuBLAS handle and the scratch buffers that ops use for deterministic reductions.

| Function | What it does |
| --- | --- |
| `init_device` | Selects the GPU (`local_rank % device_count`), creates the cuBLAS handle in plain FP32 math (no TF32), and allocates the scratch buffers once. |
| `mark_used` | Initializes device 0 on the first `dev_*` call if `dev_init` was not called. |
| `driver_version_string` | Reads the NVIDIA driver version from the kernel module, for `dev_name()` and bench rows. |
| `check_copy_args` | Same argument checks as the CPU backend. |
| `cublas_handle`, `reduce_scratch`, `column_scratch`, `embedding_sort_scratch` | Accessors used by the op kernels. They return resources created once at init, so no op allocates or creates handles. |
| `dev_init`, `dev_peak_bytes`, `dev_malloc`, `dev_free`, `dev_memset`, `copy_h2d`, `copy_d2h`, `copy_d2d`, `dev_sync`, `dev_name` | The `backend.h` contract on CUDA: `cudaMalloc`, `cudaMemcpy`, `cudaDeviceSynchronize` and so on, each wrapped in `CUDA_CHECK`. `dev_name` reports the GPU and driver. |

#### `src/backend/cuda_internal.h`
Internal CUDA-only header, included only by the backend and the `*_cuda.cu` kernels. It declares the four accessors above and the scratch sizes, for example the 1,024 partial sums of the two-pass reductions. Fixed scratch is what keeps every reduction deterministic without floating-point atomics.

### 2.4 Communication: the comm shim

#### `include/tslm/comm.h`
The collectives contract: init, rank, size, local rank, broadcast, average-allreduce, double sum-allreduce, barrier and finalize. Every inter-process operation goes through it, and `<mpi.h>` appears only in `comm_mpi.cpp`. Training calls exactly one broadcast after init and one gradient allreduce per step.

#### `src/comm/comm_serial.cpp`
The single-process implementation used by the serial and CUDA builds: rank 0, size 1, and every collective leaves the data unchanged.

| Function | What it does |
| --- | --- |
| `require_active` | CHECKs that the call comes between `comm_init` and `comm_finalize`, the same lifecycle rules as the MPI version. |
| `comm_init`, `comm_finalize` | Mark the comm active or finished. |
| `comm_rank`, `comm_size`, `comm_local_rank` | Always 0, 1 and 0. |
| `comm_broadcast`, `comm_allreduce_avg`, `comm_allreduce_sum_double` | Validate their arguments and return. With one process the data is already the answer. |
| `comm_barrier` | No-op. |

#### `src/comm/comm_mpi.cpp`
The OpenMPI implementation and the only file that includes `<mpi.h>`. Every MPI call goes through `MPI_CHECK`. With one rank every collective returns at once, so a singleton MPI run is bit-identical to serial. In CUDA builds, device buffers are staged through one host buffer.

| Function | What it does |
| --- | --- |
| `mpi_real_t` | `MPI_FLOAT` or `MPI_DOUBLE` to match `real_t`. |
| `staging_for` | Returns the host staging buffer for device data. The first request fixes its size; a larger later request is a CHECK failure, so nothing is allocated per step. |
| `require_active` | Lifecycle CHECK. |
| `check_real_args` | Shared argument checks, including MPI's `int` count limit. |
| `comm_init` | `MPI_Init`, sets `MPI_ERRORS_RETURN`, and caches the world rank and size plus the node-local rank (via a shared-memory communicator split). |
| `comm_rank`, `comm_size`, `comm_local_rank` | Return the cached values without calling MPI. |
| `comm_broadcast` | `MPI_Bcast` of the parameters from the root, staged through host memory in CUDA builds. |
| `comm_allreduce_avg` | In-place `MPI_Allreduce` SUM of the gradients, then division by the world size on the host in index order. This is the one collective per training step. |
| `comm_allreduce_sum_double` | Sums host doubles (loss and validation sums) across ranks; never staged. |
| `comm_barrier` | `MPI_Barrier`. |
| `comm_finalize` | Frees the staging buffer and calls `MPI_Finalize`. |

### 2.5 Data: tokenizer, preparation, token files and loader

#### `include/tslm/tokenizer.h`
The GPT-2/GPT-Neo byte-level BPE tokenizer, reimplemented for this project. It reads `vocab.json` and `merges.txt` as data, and pre-tokenization is a hand-written scanner (no `std::regex`). `decode(encode(s)) == s` for every byte string. The header also defines the inline `Tokenizer` accessors `vocab_size`, `num_merges` and `has_id`.

#### `src/data/tokenizer.cpp`
| Function | What it does |
| --- | --- |
| `utf8_decode` | Decodes one code point. Malformed bytes decode as an invalid code point one byte long, so scanning always advances and stays lossless. |
| `utf8_append` | Encodes a code point as UTF-8. |
| `classify` | Assigns a code point to letter, number, whitespace or other. ASCII is classified by definition; non-ASCII uses explicit Unicode range tables checked against golden cases. |
| `alphabet` | GPT-2's byte-to-unicode table, which maps every byte to a printable code point as written in the vocabulary files. |
| `alphabet_to_bytes` | Converts a token written in that alphabet back to raw bytes. |
| `printable` | Whether a byte maps to itself in that alphabet. |
| `read_file` | Reads a whole file into a string, with error reporting. |
| `gpt2_pretokenize` | Splits text into GPT-2 pieces: contractions, optional space plus letters, numbers or other symbols, and whitespace runs. The pieces concatenate back to the input. |
| `parse_json_string_int_object` | A small strict JSON parser for `vocab.json`'s flat `{"token": id}` object, including all escapes and surrogate pairs. |
| `Tokenizer::load`, `load_from_memory` | Builds the id-to-bytes tables and the merge-rank map, from files or (in tests) from strings. |
| `Tokenizer::token_bytes`, `find_token` | Raw bytes of an id, and the id of a byte string. |
| `Tokenizer::bpe` | Byte-pair merging of one piece: repeatedly merges the adjacent pair with the lowest rank. Results are cached per distinct piece, which makes tokenizing the full dataset feasible. |
| `Tokenizer::encode`, `decode` | Text to GPT-Neo ids and back. |

#### `include/tslm/prepare.h`
Dataset preparation in two passes. Pass 1 tokenizes the stories, appends EOS, and counts tokens in train only. The vocabulary is then fixed: `<unk>`, EOS and the 9,998 most frequent train tokens, ties broken by lower GPT id. Pass 2 remaps both splits into token files and writes `vocab_map.txt` and `meta.txt`. Train can be truncated by stories or tokens; validation never is.

#### `src/data/prepare.cpp`
| Function | What it does |
| --- | --- |
| `is_ascii_space`, `trim_ascii` | Trim each story of surrounding ASCII whitespace. |
| `open_or_die`, `write_or_die`, `close_or_die`, `rename_or_die` | File I/O wrappers that CHECK every step, so a full disk aborts loudly instead of leaving a corrupt file. |
| `write_text_atomic` | Writes `<name>.part`, then renames it, so a crash never leaves a half-written output. |
| `tokenize_split` | Pass 1 for one split: streams text in chunks, splits stories on `<|endoftext|>`, tokenizes each, and writes raw GPT ids with EOS to a temp file. For train it also fills the frequency histogram and applies the truncation options. |
| `remap_split` | Pass 2 for one split: maps GPT ids to the 10k vocabulary (unknown ones to `<unk>`), writes the token file, and counts coverage. |
| `escape_bytes` | Escapes token bytes for `vocab_map.txt`. |
| `hex64`, `fmt_double` | Formatting helpers for `meta.txt`. |
| `prepare_data` | Runs the whole pipeline and returns counts, coverage and content hashes. Its outputs are byte-identical on rerun. |

#### `include/tslm/token_file.h`
The frozen on-disk token file format: a 32-byte `TSTK` header (version, vocab size, token count) followed by little-endian `uint16` ids. Also defines FNV-1a 64, the content hash used in `meta.txt` and checkpoints.

#### `src/data/token_file.cpp`
| Function | What it does |
| --- | --- |
| `put_u32`, `put_u64`, `get_u32`, `get_u64` | Little-endian integer packing, byte by byte, so files are identical on any host. |
| `encode_token_header`, `decode_token_header` | Write the header, and parse and validate it (magic, version, zero padding, vocab size). |
| `fnv1a64` | Incremental 64-bit FNV-1a hash. |

#### `include/tslm/vocab_map.h`
Reads `vocab_map.txt` (new id, GPT id, escaped bytes) and decodes ids to text. Defines `UNK_ID = 0` and `EOS_ID = 1`.

#### `src/data/vocab_map.cpp`
| Function | What it does |
| --- | --- |
| `hexval`, `parse_i64` | Parse a hex digit of a `\xHH` escape, and a signed integer field. |
| `parse_vocab_map` | Strict parse: three tab-separated fields, ids in order, line 0 is `<unk>`. Errors name the line. |
| `load_vocab_map` | Reads the file and parses it. |
| `decode_ids` | Concatenates token bytes. Optional markers make EOS and `<unk>` visible in inspection tools. |

#### `include/tslm/text_codec.h`, `src/data/text_codec.cpp`
Converts text to vocabulary ids and back for generation and evaluation. It chains the tokenizer and the vocab map, and prefixes prompts with EOS because every training story follows an EOS.

| Function | What it does |
| --- | --- |
| `TextCodec::load` | Loads the vocab map, `vocab.json` and `merges.txt`, and builds the GPT-to-vocab id table. |
| `TextCodec::encode_prompt` | Text to vocab ids, with EOS first; counts tokens that fell outside the vocabulary (`<unk>`). |
| `TextCodec::decode` | Vocab ids to text: EOS prints as nothing, `<unk>` as `<unk>`. |

#### `include/tslm/dataset.h`
The `DataLoader` contract. The token stream is cut into `T+1`-token chunks; each epoch shuffles the chunks with a Fisher-Yates permutation from `Rng(seed, 100 + epoch)`. Rank `r` of `world` takes rows `[r*B, (r+1)*B)` of each global batch, so W ranks see exactly the batch one process with `W*B` would. No data is ever sent between ranks. The resume state is a global position, valid at any world size with the same global batch. The header also defines the loader's inline accessors (`state`, `epoch`, `steps_per_epoch`, `num_tokens`, `num_chunks`, `vocab_size`, `batch_size`, `seq_len`).

#### `src/data/dataset.cpp`
| Function | What it does |
| --- | --- |
| `epoch_permutation` | The chunk order of one epoch: Fisher-Yates with the epoch's own RNG stream, so the order depends only on (seed, epoch). |
| `DataLoader::close` | Unmaps the file. |
| `DataLoader::open` | Memory-maps the token file read-only, validates the header and size, and checks the batch, rank and world arguments. |
| `DataLoader::ensure_permutation` | Builds the current epoch's permutation when the epoch changes. |
| `DataLoader::content_hash` | FNV-1a of the whole file, the same value as `meta.txt`. Checkpoints record it so a resume on different data is caught. |
| `DataLoader::set_state` | Restores the loader position from a checkpoint. |
| `DataLoader::next_batch` | Fills this rank's `x`/`y` rows of the next global batch and advances, rolling over to the next epoch. |
| `DataLoader::fixed_batch` | Batch `index` in file order with no shuffle, for the fixed validation set. |
| `DataLoader::copy_chunk` | Copies one chunk into an input row and a shifted target row, checking every token against the vocabulary size. |

### 2.6 Tensor files and comparison

#### `include/tslm/tensor_file.h`
The `TSGD` named-tensor container used for golden test data and the cross-build dumps. Python writes it offline (`dev_only/`); C++ tests read it with no Python at test time.

#### `src/common/tensor_file.cpp`
| Function | What it does |
| --- | --- |
| `elem_size`, `load_le`, `store_le` | Element size of a dtype, and little-endian loads and stores. |
| `add_raw` | Appends a tensor, checking that the name is unique and the sizes agree. |
| `NamedTensor::numel`, `f`, `i` | Element count, and element access as double or int64 with a dtype check. |
| `TensorFile::find`, `get` | Look up a tensor by name (`get` CHECK-fails if it is missing). |
| `TensorFile::add_f32`, `add_f64`, `add_i32`, `add_i64` | Typed appends. |
| `save_tensor_file`, `load_tensor_file` | Write and strictly read the format. |

#### `include/tslm/tensor_compare.h`, `src/common/tensor_compare.cpp`
Compares two tensor files under the ROADMAP §10 cross-version rules: relative error for `loss`, relative L2 for `grad.*`, and bit equality for everything else (config, seed, tokens). `make equiv` uses it to show that each build computes the same step as serial.

| Function | What it does |
| --- | --- |
| `starts_with`, `is_float` | Name-prefix and dtype tests that pick the rule for each tensor. |
| `rel_l2` | `‖a−b‖₂ / ‖a‖₂` in double; infinite if either side holds a NaN or inf. |
| `compare_one` | Applies the right rule to one tensor pair and records pass or fail. |
| `compare_tensor_files` | Compares every tensor present in either file, reporting missing ones and shape mismatches. |
| `format_compare_result` | The aligned text table that the equivalence reports print. |

## 3. Ops, model and optimizer: `src/ops/`, `src/model/`, `src/optim/`

This is the numeric core. `ops.h` is the contract: every op is a free function in `tslm::ops` that takes raw `real_t*` pointers plus dimensions, never allocates, and works on host or device pointers. Each op family has one serial file (`*_cpu.cpp`) and one CUDA file (`*_cuda.cu`). The Makefile compiles exactly one of the two, so the model and training code never know which backend they run on. `model/` wires the ops into a transformer; `optim/` drives the optimizer ops.

### 3.1 Contract headers

#### `include/tslm/ops.h`
The kernel contract (a frozen header; changes go through `docs/DECISIONS.md`). It declares the forward ops (embedding, LayerNorm, matmul, attention, GELU, residual, softmax + cross-entropy), their backward ops, and the optimizer ops (`sumsq_reduce`, `scale_inplace`, `adamw_step`) plus `sum_reduce`. The rules: `*_forward` overwrites its outputs, `*_backward` accumulates (`+=`), outputs never overlap inputs, layouts are row-major, and large sizes are `size_t`. Each declaration's comment gives the shapes and math, so the CPU and CUDA files implement the same specification.

#### `include/tslm/layout.h`
Defines the flat memory layouts that make the four builds interchangeable. `ParamLayout` gives every named parameter (`wte`, `wpe`, per-layer `ln1_g` ... `fcproj_b`, `lnf_*`, and `head_w` when untied) an offset, size, shape and weight-decay flag inside one contiguous buffer; grads and the AdamW `m`/`v` use the same layout. `ActLayout` does the same for the activation arena at a capacity `B x T`. Every offset is a multiple of `LAYOUT_PAD_ELEMS = 16` elements (64 bytes for float), and padding is always zero. Checkpoints store these flat buffers, so all four builds can load each other's checkpoints. The header also defines `TensorDesc` and the per-layer index structs.

#### `include/tslm/model.h`
Declares the GPT-style pre-LayerNorm decoder and the `Model` struct. `Model` holds the config, the two layouts, the five device buffers (`params`, `grads`, `m`, `v`, `acts`) and the last batch's shape and token/target pointers. Inline `param(i)`, `grad(i)` and `act(i)` return a tensor's pointer from its layout index. The header comment gives the architecture, and the memory rule that nothing is allocated after `model_create`, so the training loop never allocates.

#### `include/tslm/optim.h`
Declares the host-side optimizer driver: the learning-rate schedule (linear warmup, then cosine decay to `min_lr_frac × lr`), global-norm clipping and the AdamW update over the flat buffers. The comment fixes the step order: `backward → comm_allreduce_avg(grads) → clip → AdamW`.

#### `include/tslm/matmul_tiled.h`
Declares `tslm::tiled::gemm_rm`, `matmul_forward` and `matmul_backward`, the bespoke tiled GEMM written for task B2.3 as a comparison against cuBLAS. The model does not use it (D-B2). CUDA builds only; callers guard it with `#if defined(TSLM_BACKEND_CUDA)`. It is used by `bench_matmul` and the equivalence tests.

#### `include/tslm/attention_causal.h`
Declares `tslm::causal::gemm_batched` (with its `Mode` enum) and `attention_forward`/`attention_backward`. This is the causal-tile attention of task B6.3, which skips the work above the causal diagonal. It is a comparison exercise, and the model uses it only in `ATTENTION=causal` builds (D-M17). CUDA builds only.

### 3.2 Serial ops (`src/ops/*_cpu.cpp`)

These are the reference implementations and the baseline that every speedup is measured against. They follow the serial purity rules: `-O3 -march=native` auto-vectorisation only, with no threads, intrinsics, BLAS or `-ffast-math`. Every sum has a fixed order, so serial runs are bit-reproducible. The CUDA equivalence tests compare against these same functions (built as `ops_ref`).

#### `src/ops/embedding_cpu.cpp`
Token plus position embedding: `out[b,t,:] = wte[token] + wpe[t]`. Memory-bound, with a contiguous inner loop over `C`.

| Function | What it does |
| --- | --- |
| `embedding_forward` | Writes `wte[tokens[n]] + wpe[n mod T]` for every row. Token ids are trusted, because the data loader has already checked them. |
| `embedding_backward` | Scatter-adds `dout` rows into `dwte[token]` in `(b, t)` order, so repeated tokens sum deterministically, and sums `dout` over the batch into `dwpe`. In the tied model, `dwte` already holds the output head's gradient, and this adds to it. |

#### `src/ops/layernorm_cpu.cpp`
LayerNorm over the last dimension (eps `1e-5`, biased variance). It uses two passes with double accumulators, mean first and then the centred sum of squares, to avoid the cancellation of the `E[x²] − E[x]²` form.

| Function | What it does |
| --- | --- |
| `layernorm_forward` | Computes and saves `mean` and `rstd` (rounded to `real_t` once), then writes `(x − mean)·rstd·γ + β`. Backward reuses exactly the saved statistics. |
| `layernorm_backward` | Accumulates `dinp = rstd·(g − mean(g) − x̂·mean(g·x̂))` with `g = dout·γ`, and the column sums into `dgamma` and `dbeta` in row order. |

#### `src/ops/matmul_cpu.cpp`
The linear layer `out = inp·Wᵀ + bias`, with `W` stored `[OC, C]` (PyTorch layout). This is the hot op of the serial build and its main honest optimisation. Each dot product uses `LANES` independent partial sums, so GCC vectorises it without `-ffast-math`. It also uses a 4×4 register tile and cache blocks NB=128, KC=256, OB=64, documented in `docs/PROFILE.md`.

| Function | What it does |
| --- | --- |
| `micro_kernel` | Template computing an `MR × NR` (4×4, or 4×1/1×4/1×1 at the edges) tile of outputs over one `KC` block with lane-parallel accumulators. The fixed lane and block order makes results bit-reproducible. |
| `matmul_forward` | Sets `out` to the bias (or 0), then walks the cache blocks and calls `micro_kernel` on every tile. |
| `matmul_backward` | Accumulates `dinp += dout·W`, `dW += doutᵀ·inp` and `dbias += Σ dout`. The loops are arranged so that the innermost loop is a contiguous axpy along an output row, which vectorises without changing any sum's order. |

#### `src/ops/attention_cpu.cpp`
Causal multi-head attention on the fused `qkv [B,T,3C]` buffer, saving the probabilities `att [B,NH,T,T]`. It works per `(b, h)` in three stages, scores → row softmax → `att·V`, mirroring the CUDA design. **It computes only the causal lower triangle**, about half the work of a full tile; the benchmarks note this when serial is compared with CUDA.

| Function | What it does |
| --- | --- |
| `lane_dot` | Dot product of two head vectors with `LANES` independent partial sums, as in matmul, so the score loop vectorises deterministically. |
| `attention_forward` | Stage 1 writes the scaled scores `Q·Kᵀ/√hs` into `att`. Stage 2 replaces them in place with the softmax: max subtracted, sum in double, and the upper triangle set to exact 0. Stage 3 writes `out = att·V`. |
| `attention_backward` | Stage A: `datt = dY·Vᵀ` into scratch, and `dV += attᵀ·dY`. Stage B: the softmax backward in place. Stage C: `dQ` and `dK` from it. Only the lower triangle is touched, and pre-softmax scores are never recomputed. |

#### `src/ops/elementwise_cpu.cpp`
GELU (tanh approximation) and the residual add, over flat arrays.

| Function | What it does |
| --- | --- |
| `sigmoid` | `1/(1+exp(−z))`. GELU is evaluated as `x·σ(2u)`, which is identical to `0.5x(1+tanh u)` but avoids the cancellation that limited the double-precision gradient check near `x = −6`. |
| `gelu_forward` | `out = x·σ(2u)`, `u = √(2/π)(x + 0.044715x³)`. |
| `gelu_backward` | Accumulates `dout` times the exact derivative of that function. |
| `residual_forward` | `out = a + b`. |
| `residual_backward` | `da += dout`, `db += dout`. |

#### `src/ops/softmax_xent_cpu.cpp`
The output softmax, the cross-entropy loss and the sum used for the mean loss.

| Function | What it does |
| --- | --- |
| `softmax_xent_forward` | Per row: subtract the max, sum the exponentials in double, write `probs`, and write the loss in log-sum-exp form, so it stays finite even when `probs[target]` underflows. |
| `softmax_xent_backward` | Accumulates the mean-loss gradient `(p − onehot)/N`. The target entry is computed as `(p_t − 1)·(1/N)` for accuracy. |
| `sum_reduce` | Sum of an array in double, in index order. The model divides it by `N` to get the mean loss. |

#### `src/ops/optim_cpu.cpp`
The element-wise optimizer ops that `optim.cpp` drives.

| Function | What it does |
| --- | --- |
| `sumsq_reduce` | `Σ x²` in double, in order: the squared global gradient norm. The zero padding adds nothing. |
| `scale_inplace` | `x *= s`, used to clip the gradients to `max_norm`. |
| `adamw_step` | Decoupled AdamW update of one tensor in place (`m`, `v`, bias correction, decay applied to the pre-step `p`). Algebraically identical to PyTorch's AdamW. |

### 3.3 CUDA ops (`src/ops/*_cuda.cu`, `*.cuh`)

Each `.cu` file implements the same `ops.h` functions as its serial twin (D-B11). cuBLAS is used only for the matrix products (D-B2); all other kernels were written for this project. They run in FP32 with no fast math or TF32 (D-B4) and with no floating-point atomics: every reduction has a fixed order (D-B3), so runs on one GPU are bit-identical. Each file's header comment states the launch configuration, tiling and reduction order, plus the HANDOFF tolerance against serial.

#### `src/ops/cuda_common.cuh`
Device helpers shared by every CUDA op file. It is kernel-internal and never included by host code.

| Function | What it does |
| --- | --- |
| `ceil_div` | Number of blocks needed to cover `n` items. |
| `elementwise_grid` | The standard grid for 256-thread grid-stride kernels, capped at `ELEMENTWISE_MAX_BLOCKS`. |
| `real_exp`, `real_sqrt` | `float`/`double` overloads of CUDA's accurate math functions, so kernels stay generic over `real_t` and never use the `__expf` intrinsics. |
| `real_mul_rn` | A correctly rounded multiply that nvcc may not fuse into an FMA. It is used where a kernel must reproduce serial's separate multiply and add exactly. |
| `reduce_num_blocks` | Block count for the two-pass full reduction. |
| `warp_reduce_sum` | Sum across a warp with a fixed shuffle-down tree. |
| `block_reduce_sum` | Sum across a block: each warp, then warp 0 over the warp sums in order. Fixed order. |
| `reduce_partials_kernel`, `reduce_final_kernel` | The two passes of the deterministic full reduction: per-block partial sums in double, then one block adds them in order. |
| `reduce_to_host` | Runs both passes into the backend's persistent scratch and copies the scalar back. This is the only device-to-host copy allowed inside ops. It backs `sum_reduce` and `sumsq_reduce`. |
| `column_num_chunks` | Number of row chunks for the column sum, a function of `N` only. |
| `column_partials_kernel`, `column_final_kernel` | The two stages of the deterministic column sum: per-chunk partials in double, then the chunks in order per column, added once to the output. |
| `column_sum_accumulate` | Host wrapper for those two stages: `dbias[o] += Σ_n dout[n,o]` without atomics. |

#### `src/ops/blas_cuda.cuh`
Row-major GEMM wrappers over cuBLAS, which is column-major. The header comment documents the mapping: a row-major `C = op(A)·op(B)` is computed as the column-major `Cᵀ = op(B)ᵀ·op(A)ᵀ` by swapping the operands.

| Function | What it does |
| --- | --- |
| `cublas_gemm` (×2), `cublas_gemm_strided_batched` (×2) | Overloads that pick `Sgemm`/`Dgemm` (and the strided-batched versions) at compile time from `real_t`. |
| `cublas_op` | Converts a transpose flag to `CUBLAS_OP_T`/`CUBLAS_OP_N`. |
| `check_gemm_rm_args` | Host CHECKs on dimensions and leading dimensions, shared with the tiled GEMMs. |
| `gemm_rm` | Row-major `C = α·op(A)·op(B) + β·C` on the backend's cuBLAS handle. With `β = 0`, `C` is overwritten; with `β = 1`, it accumulates. |
| `gemm_rm_strided_batched` | The same for a batch of matrices at fixed element strides, used for per-head attention. |

#### `src/ops/embedding_cuda.cu`
| Function | What it does |
| --- | --- |
| `embedding_forward_kernel`, `embedding_forward` | One thread per output element (grid-stride): `wte[token] + wpe[t]`. Bit-exact with serial. |
| `compare_exchange`, `pair_lo` | Bitonic-network primitives: index of a compare-exchange pair, and ordering of two keys. |
| `sort_tile_kernel`, `merge_global_kernel`, `merge_tile_kernel` | The bitonic sort of the `(token << 32 \| row)` keys: tiles of 2048 keys in shared memory, merge stages across tiles in global memory, then the in-tile stages. The network is data-independent, so the order is fully determined. |
| `dwte_segment_kernel` | One block per sorted position. A position that starts a token's segment walks that segment and adds the `dout` rows to `dwte[token]` in increasing row order, exactly serial's order, with no atomics (M3.5, D-M16). |
| `embedding_dwpe_kernel` | One thread per `(t, c)`: adds `dout` over `b = 0..B−1` in order into `dwpe`. |
| `embedding_backward` | Builds the keys, sorts them, and runs the two gradient kernels. The sort replaced the B6.1 column-owner kernel, which was latency-bound. |

#### `src/ops/layernorm_cuda.cu`
| Function | What it does |
| --- | --- |
| `warp_sum_all` | Warp sum broadcast to every lane, used for the row statistics. |
| `ln_grid` | Grid size for the warp-per-row kernels (8 rows per 256-thread block). |
| `layernorm_forward_kernel`, `layernorm_forward` | One warp per row: a two-pass mean and variance in double, `mean`/`rstd` rounded once, then the normalised output. |
| `layernorm_dinp_kernel` | One warp per row: the two row means in double, then each lane updates its columns of `dinp`. |
| `layernorm_param_partials_kernel` | Stage 1 of the deterministic `dgamma`/`dbeta` column sums: per-chunk partials in double. |
| `layernorm_backward` | Runs `dinp`, the partials, then `column_final_kernel` twice to add into `dgamma` and `dbeta`. |

#### `src/ops/matmul_cuda.cu`
| Function | What it does |
| --- | --- |
| `bias_add_kernel` | `out[n,o] += bias[o]`, grid-stride. |
| `matmul_forward` | One `gemm_rm` (`inp·Wᵀ`, `β = 0`), then the bias kernel. |
| `matmul_backward` | Two accumulating `gemm_rm` calls (`dinp`, `dW`) and `column_sum_accumulate` for `dbias`. |

#### `src/ops/attention_cuda.cu`
The model's attention in the default build. It uses full-tile cuBLAS products around a masked softmax written for this project, which does about 2× serial's triangular arithmetic. In `ATTENTION=causal` builds, `attention_forward`/`attention_backward` forward to `causal::` instead.

| Function | What it does |
| --- | --- |
| `warp_max_all`, `warp_sum_all` | Warp max and sum broadcast to all lanes (the max is exact in any order; the sum uses a fixed tree). |
| `causal_softmax_kernel` | One warp per `att` row: the max over `t2 ≤ t`, the exponentials, the sum in double, then `e·(1/sum)`, with exact 0 above the diagonal. |
| `causal_softmax_backward_kernel` | One warp per row: `dpre = att·(datt − Σ att·datt)` over the causal part, with 0 elsewhere. |
| `att_grid` | Grid size for the warp-per-row kernels. |
| `causal_softmax`, `causal_softmax_backward` | Host launchers (namespace `detail`), shared with the causal-tile file. |
| `attention_forward` | Per batch row: a strided-batched GEMM for `Q·Kᵀ·scale` over the heads, the masked softmax, then a strided-batched GEMM for `att·V`. |
| `attention_backward` | Batched GEMMs for `datt` and `dV`, the softmax backward, then GEMMs for `dQ` and `dK`, all accumulating into `dqkv`. |

#### `src/ops/attention_softmax.cuh`
Holds the masked-softmax kernels shared by the cuBLAS attention and the causal-tile attention. The kernels read only `t2 ≤ t` and write the whole row, so an upper tile that a causal GEMM skipped is never read stale.

#### `src/ops/attention_causal_cuda.cu`
Causal-tile attention (B6.3), used by the model only with `ATTENTION=causal` (D-M17). The products run on a batched GEMM written for this project. It skips output tiles above the diagonal (`OUT_LOWER`) or limits the `k` range (`K_LE_ROW`, `K_GE_ROW`), doing about 10/16 of the full-tile work at `T = 256`.

| Function | What it does |
| --- | --- |
| `real_fma` | `fmaf`/`fma` for `real_t`. |
| `load_slab`, `store_slab` | Load one `k`-step of an operand into registers (k-fast or m-fast pattern, zeros out of range), then store it into the padded shared-memory tile. |
| `gemm_tiled_batched_kernel` | 256 threads compute one 64×BN tile of one head's product, stepping `k` by 16 with register prefetch. Each output is one accumulator in ascending `k`, so the result is deterministic. |
| `launch`, `launch_mode` | Pick the template instance for the transpose flags, `Mode` and tile width `BN` (32 or 64), and launch over all `B·NH` heads at once. |
| `gemm_batched` | The public batched GEMM with the `gemm_rm` argument rules plus per-batch and per-head strides. |
| `attention_forward`, `attention_backward` | The same three stages as `attention_cuda.cu`, with every product on `gemm_batched` and the shared softmax kernels. |

#### `src/ops/matmul_tiled_cuda.cu`
The B2.3 tiled GEMM written for this project, a comparison against cuBLAS for the report. It is not used by the model.

| Function | What it does |
| --- | --- |
| `real_fma`, `lds4` | FMA for `real_t`, and a 4-element vector load from shared memory. |
| `load_slab`, `store_slab` | Register-prefetched global loads of one `BK = 8` step, then the store into the padded shared tile. |
| `gemm_tiled_kernel` | One 128×128 output tile per 256-thread block, 8×8 outputs per thread, accumulated in ascending `k`. Optional `β·C` and bias epilogue. |
| `gemm_rm` | Host launcher with the same argument rules as the cuBLAS wrapper. |
| `matmul_forward`, `matmul_backward` | The matmul ops on `gemm_rm` (bias fused in the epilogue; `dbias` by `column_sum_accumulate`), for `bench_matmul` and the equivalence tests. |

#### `src/ops/elementwise_cuda.cu`
| Function | What it does |
| --- | --- |
| `sigmoid` | Device version of the serial `σ`, using the accurate `exp`. |
| `gelu_forward_kernel`, `gelu_backward_kernel`, `residual_forward_kernel`, `residual_backward_kernel` | One element per thread per grid-stride iteration, the same math as serial. |
| `gelu_forward`, `gelu_backward`, `residual_forward`, `residual_backward` | Host launchers. `n == 0` launches nothing. |

#### `src/ops/softmax_xent_cuda.cu`
| Function | What it does |
| --- | --- |
| `block_reduce_max` | Block-wide max (exact in any order). |
| `softmax_xent_forward_kernel` | One block per row. Pass 1 finds the max; pass 2 sums the exponentials in double through the fixed block tree; pass 3 recomputes `e` and writes `probs = e·(1/S)`. Thread 0 writes the loss. The reciprocal and recompute replaced a per-element double divide, which cost 21.5 ms of 45.5 ms per step on the M2000M (B6.2). |
| `softmax_xent_backward_kernel` | One thread per logit: the `(p − onehot)·(1/N)` update using `real_mul_rn`, so it matches serial exactly. |
| `softmax_xent_forward`, `softmax_xent_backward` | Host launchers. |
| `sum_reduce` | `reduce_to_host` on the per-row losses. |

#### `src/ops/optim_cuda.cu`
| Function | What it does |
| --- | --- |
| `scale_inplace_kernel`, `scale_inplace` | `x *= s`, grid-stride; bit-exact with serial. |
| `adamw_kernel`, `adamw_step` | One thread per element. The bias corrections are computed once on the host in double, exactly as serial does. The only difference from serial is nvcc's FMA contraction (tolerance `1e-6`). |
| `sumsq_reduce` | `reduce_to_host` with squaring: the gradient norm for clipping. |

### 3.4 Model (`src/model/`)

#### `src/model/layout.cpp`
Builds the flat layouts. Tensors are appended in a fixed order, and each offset is rounded up to 16 elements, so the layout depends only on `(cfg, B, T)`. This is what lets every build read every checkpoint. A `Builder` helper class does the appending.

| Function | What it does |
| --- | --- |
| `round_up` | Rounds an offset up to a multiple of the padding. |
| `check_model` | Validates a `ModelConfig` through `config_validate` before any layout is made. |
| `find_in`, `ParamLayout::find`, `ActLayout::find` | Look up a tensor's index by name (−1 if absent). Tests, gradcheck and dump tools use them. |
| `make_param_layout` | Lays out `wte`, `wpe`, every layer's LayerNorm/QKV/projection/MLP tensors, the final LayerNorm and, if untied, `head_w`, with each weight matrix marked for decay. Gives the exact parameter counts checked by the tests (for example 5,785,088 for tied `base`). |
| `make_act_layout` | Lays out every forward activation (per layer: `ln1`, `qkv`, `att`, `atty`, ..., `res3`; then `lnf`, `logits`, `probs`, `losses`) and the backward scratch buffers, at capacity `B × T`. |

#### `src/model/model.cpp`
Creates, initialises and runs the model. It contains no tensor math: every computation is an `ops::` call, which is why the same file serves the CPU and CUDA builds unchanged.

| Function | What it does |
| --- | --- |
| `alloc_zeroed` | `dev_malloc` plus `dev_memset(0)`, so padding is always zero. |
| `ends_with` | Suffix test on tensor names, used to choose the init rule. |
| `model_create` | Builds both layouts and makes the five allocations (`params`, `grads`, `m`, `v`, `acts`), the only tensor allocations in a run. |
| `model_free` | Frees the five buffers and the descriptor. |
| `model_init_weights` | Host-side init from the project RNG: biases and LayerNorm β = 0, γ = 1, weights `N(0, 0.02)`, and the residual projections `proj_w`/`fcproj_w` scaled to `0.02/√(2L)`. It stages the values on the host and makes one `copy_h2d`. Identical across builds for a given seed. |
| `model_forward` | Embedding, then per layer: LN1 → QKV matmul → attention → projection → residual → LN2 → FC → GELU → FC-proj → residual. Then the final LN and the head matmul (`wte` when tied). With targets, it runs softmax + cross-entropy and returns the mean loss. |
| `model_backward` | The same chain in reverse. Each activation-gradient buffer is zeroed just before the op that accumulates into it. The tied head's gradient lands in `grads[wte]`, and the embedding backward adds to it last. |
| `model_logits` | Pointer to the last forward's logits, used by generation. |
| `model_act_bytes`, `model_param_bytes` | Sizes of the arena and of one parameter-sized buffer. |
| `model_summary` | One startup log line: shape, parameter counts, buffer sizes and device name. |

### 3.5 Optimizer (`src/optim/`)

#### `src/optim/optim.cpp`
The host-side optimizer driver. Each function is a thin loop around the `ops::` optimizer kernels, so it runs unchanged on the CPU and the GPU. It runs after `comm_allreduce_avg`, so every rank applies the identical update.

| Function | What it does |
| --- | --- |
| `lr_at` | Learning rate at a 1-based step: linear warmup to `lr`, then cosine decay to `min_lr_frac·lr` at `max_steps`, and flat after that. |
| `clip_grad_norm` | Global L2 norm via `sumsq_reduce`. If it exceeds `max_norm`, scales the gradients with `scale_inplace`. Fails loudly on a non-finite norm and returns the pre-clip norm for the log. |
| `adamw_update` | Calls `adamw_step` once per tensor, passing weight decay only for tensors whose layout flag says decay (the weight matrices, not biases, LayerNorm or `wpe`). |

## 4. Training, evaluation and tools: `src/train/` and `apps/`

`src/train/` holds the host-side drivers built on the model: the training loop, checkpoints, validation, generation, the gradient check, and the benchmark harnesses. They call only `model_*`, `optim`, `ops::` reductions and the `backend`/`comm` shims, so the same code serves all four builds. The apps in `apps/` are thin `main` functions: they parse arguments and call one of these drivers. Each app is built once per build into its own `bin/` directory (`bin/`, `bin/cuda-float/`, `bin/mpi-float/`, `bin/mpi-cuda-float/`).

### 4.1 Headers

#### `include/tslm/train.h`
Declares the training loop: `StepBuffers`, `StepResult`, `TrainSummary`, `train_step`, `train_run`, `check_step_finite`, and the run-directory and manifest helpers. The header comment is the specification of one step: data, then zero grads, forward, backward, `comm_allreduce_avg`, clip, AdamW. It also says which `log.csv` phase each part is timed under, and when validation, logging and checkpoints happen.

#### `include/tslm/checkpoint.h`
The frozen checkpoint format: a 128-byte little-endian header followed by the flat `params`, `m` and `v`. The header holds the model config, step, tokens seen, data-loader position, seed, global batch, sequence length, parameter counts, a payload FNV-1a hash and the train/val data hashes. Because the payload is the flat layout, any of the four builds can resume any other's checkpoint, at any world size with the same global batch. Declares `CheckpointInfo`, `checkpoint_save`, `checkpoint_read_info` and `checkpoint_load`.

#### `include/tslm/eval.h`
Declares `evaluate`: the validation loss on a fixed set of batches (the first `val_batches` batches of the validation file, in file order). Each rank evaluates its rows, and the result is combined with `comm_allreduce_sum_double`, so every build and world size measures the same quantity.

#### `include/tslm/generate.h`
Declares `SampleOptions`, `sample_token` and `generate_ids`: autoregressive sampling with a sliding window (there is no KV cache). Every sampling decision is made on the host from copied logits, with randomness from a dedicated RNG stream, so the same seed gives the same text in every build.

#### `include/tslm/gradcheck.h`
Declares `GradcheckOptions`, `default_gradcheck_options`, `run_gradcheck` and `format_gradcheck_report`. The comment documents the method: a tiny model at 3× init scale, sampled entries per tensor, a 5-point central difference, and the `1e-6` relative-error criterion in the `REAL=double` build.

#### `include/tslm/samples.h`
Declares the fixed prompt-file format and the stable `samples_<step>.txt` layout used for the manual story scoring. Each prompt gets one greedy and one temperature-0.8 completion with a fixed seed, so files from different builds and runs can be compared line by line.

#### `include/tslm/dump_step.h`
Declares `dump_step`: the step-0 loss and every parameter gradient for one global batch, written as a tensor file. It is the input to the cross-version equivalence protocol (serial vs CUDA vs MPI at the same global batch).

#### `include/tslm/bench.h`
Declares the frozen benchmark CSV (`BENCH_CSV_HEADER`), `BenchOptions`, `BenchResult` and the bench functions. The comment fixes the measurement rules: a page-cache prewarm, `BENCH_WARMUP_STEPS` discarded steps, the median step time, per-phase means, and peak memory (RSS on CPU, `dev_peak_bytes` on CUDA).

#### `include/tslm/matmul_bench.h`, `include/tslm/attention_bench.h`
Declare the op-level timing harnesses for matmul (B2.2/B2.3) and attention (B6.3). Each repetition is one op call bracketed by `dev_sync()`, after warmup repetitions are discarded. Each harness writes one CSV row. These are dev tools for the profiling docs, not part of training.

#### `include/tslm/allreduce_bench.h`
Declares the timing of the bare `comm_allreduce_avg` on a buffer of a preset's parameter count (M2.4). Each repetition is timed on every rank after a barrier, and the slowest rank's time counts. `docs/PROFILE_MPI.md` compares this with the `comm_ms` measured inside training steps.

### 4.2 Drivers (`src/train/`)

#### `src/train/train.cpp`
The training loop used by every `train_*` binary.

| Function | What it does |
| --- | --- |
| `check_step_finite` | Aborts with the step number if the loss or gradient norm is NaN or infinite (no silent continuation). |
| `file_exists`, `write_text_file` | Small checked file helpers for the run directory. |
| `sync_check` | The D-M11 rank-agreement check. Every rank hashes its params (FNV-1a), the hashes are exchanged in one `comm_allreduce_sum_double`, and all ranks abort together if any rank differs from rank 0. It runs every `sync_check_every` steps and after the initial broadcast. |
| `train_step` | One step in the fixed order: load this rank's rows of the global batch and copy them to the device, zero grads, `model_forward`, `model_backward`, `comm_allreduce_avg(grads)` and the loss average, LR from `lr_at`, `clip_grad_norm`, `adamw_update`. Each phase is timed for `log.csv`. `bench` uses the same function, so benchmarks time exactly the training step. |
| `train_run` | A whole run. It validates the config, opens the sharded train/val loaders, creates the model, and either initialises it (then `comm_broadcast`s the params) or resumes from a checkpoint (checking the seed, shape, global batch and data hashes). It writes the manifest and `log.csv` (rank 0 only) and loops `train_step`. Along the way it runs validation every `eval_every` steps, logs, writes checkpoints (`ckpt_<step>.bin` plus `ckpt_latest.bin`) and stops at `max_steps` or at the time budget. Rank 0's clock decides the budget, agreed by a collective (D-M7). |

#### `src/train/checkpoint.cpp`
Reads and writes the format of `checkpoint.h`.

| Function | What it does |
| --- | --- |
| `host_is_little_endian` | Guard: checkpoints assume a little-endian host. |
| `put_u32`, `put_u64`, `get_u32`, `get_u64` | Explicit little-endian field encoding. |
| `encode_header`, `decode_header` | Pack and unpack the 128-byte header, validating the magic, version, element size and header size. |
| `fail` | Stores an error message and returns `false`, for the loaders. |
| `checkpoint_save` | Writes the header, then streams `params`, `m` and `v` from the device through a host buffer while hashing them. It patches in the hash, then writes to `path.tmp` and renames, so a crash never leaves a half-written checkpoint. |
| `checkpoint_read_info` | Reads and validates only the header, for apps that need the model shape before creating a model. |
| `checkpoint_load` | Checks that the header matches the model, loads the payload into the device buffers, and verifies the payload hash. It returns the loader position and step so training resumes bit-exactly. |

#### `src/train/eval.cpp`
| Function | What it does |
| --- | --- |
| `evaluate` | Runs `model_forward` on the fixed validation batches, sums the batch means in double, combines ranks with `comm_allreduce_sum_double`, and returns the mean loss. It leaves params and optimizer state untouched. |

#### `src/train/generate.cpp`
| Function | What it does |
| --- | --- |
| `sample_token` | Chooses the next token from one row of logits: greedy argmax (ties to the lowest id), or top-k plus temperature sampling computed in double, in id order, with the project RNG. `<unk>` is excluded unless allowed. |
| `generate_ids` | The sampling loop: forward over the last `max_seq_len` tokens, copy the final logits to the host, sample, append, and stop at `max_new` or EOS. |

#### `src/train/gradcheck.cpp`
| Function | What it does |
| --- | --- |
| `ends_with` | Name-suffix helper. |
| `get_param`, `set_param` | Read or write one parameter element through the backend copies, so the check works on device buffers too. |
| `default_gradcheck_options` | The §10 tiny model and settings (seed 1337, scale 3, 20 samples, `h = 3e-4`). |
| `run_gradcheck` | Computes the analytic gradient, then for sampled entries of every tensor the 5-point finite difference of the loss. It records per-tensor worst relative errors, and checks that the key-bias slice of `qkv_b` has a structurally zero gradient. |
| `format_gradcheck_report` | The per-tensor table and PASS/FAIL line printed by `bin/gradcheck`. |

#### `src/train/samples.cpp`
| Function | What it does |
| --- | --- |
| `fail` | Error helper for the parsers. |
| `parse_prompts` | Parses the prompt file text (`id`, category, prompt), enforcing unique increasing ids and the four valid categories. |
| `load_prompts` | Reads the file and returns the prompts plus the file's FNV-1a hash, which is recorded in the samples header. |
| `format_samples` | Renders the stable `samples_<step>.txt` layout from the prompts and completions. |

#### `src/train/dump_step.cpp`
| Function | What it does |
| --- | --- |
| `dump_step` | Runs exactly the first training step without the optimizer: fresh model from the seed, this rank's rows of the first batch, forward, backward, `comm_allreduce_avg`. It returns the config, batch, loss and every gradient (widened to double) as a tensor file. In MPI builds every rank re-reads the global batch to prove its rows match. |

#### `src/train/manifest.cpp`
Builds the run directory and `manifest.txt`, so every result records its build, machine and config.

| Function | What it does |
| --- | --- |
| `run_dir` | `runs/<run_name>`. |
| `make_dirs` | `mkdir -p` with checks. |
| `cpu_model_name` | CPU model from `/proc/cpuinfo` (or `"unknown"`). |
| `build_git_hash` | The commit the binary was built from (passed in by the Makefile). |
| `utc_now` | ISO timestamp for the manifest. |
| `build_info_text` | Date, git hash, build tag, compiler and flags (and nvcc flags), device name, CPU, cores, RAM and world size. Shared by the manifest and the bench sidecar. |
| `manifest_text` | The full manifest: build info followed by the resolved config, which can be reloaded as a config file. |

#### `src/train/bench.cpp`
The fixed-workload benchmark of ROADMAP §12.

| Function | What it does |
| --- | --- |
| `median_of` | Median of the measured step times. |
| `format_bench_row`, `append_bench_row` | Render one CSV row, and append it (creating the file with the frozen header if needed). |
| `build_version` | The default `version` column from the build: `serial`, `cuda`, `mpi`, `mpi_cuda`, and `*_causal` for causal-tile builds. |
| `default_machine_id`, `bench_machine_id` | The default `machine_id` column: CPU model, cores and RAM, plus the device name in CUDA builds. Cluster runs pass `--machine_id` to add the geometry. |
| `prewarm_file` | Reads the training token file once so the timed steps do not hit a cold page cache. |
| `run_bench` | Creates a fresh model, runs `max_steps` steps with `train_step`, discards the warmup steps, and returns the median and mean step time, tokens/s, the per-phase means and peak memory. |

#### `src/train/matmul_bench.cpp`
| Function | What it does |
| --- | --- |
| `random_device_buffer` | Allocates a device (or host) buffer and fills it from the project RNG. |
| `time_reps` | Times repetitions of a call, each bracketed by `dev_sync()`. |
| `run_matmul_bench` | Times forward and backward at one shape, with cuBLAS or (`tiled`) the B2.3 GEMM, and reports ms and GFLOP/s. |
| `format_matmul_bench_row`, `append_matmul_bench_row` | The CSV row for `bench/matmul_*.csv`. |

#### `src/train/attention_bench.cpp`
| Function | What it does |
| --- | --- |
| `random_device_buffer` | Seeded random input buffer. |
| `median_ms` | Median of the timed repetitions. |
| `run_attention_bench` | Times the build's `ops::attention_*`, or `causal::attention_*` with `use_causal`, at one shape. |
| `format_attention_bench_row`, `append_attention_bench_row` | The CSV row for `bench/attention_*.csv`. |

#### `src/train/allreduce_bench.cpp`
| Function | What it does |
| --- | --- |
| `preset_num_params_padded` | Parameter count of a preset config, which sets the buffer size. |
| `run_allreduce_bench` | Barrier, timed `comm_allreduce_avg`, the slowest rank's time per repetition, and a final check that the buffer is unchanged. Reports median, min, max and algorithmic bandwidth. |
| `format_allreduce_bench_row`, `append_allreduce_bench_row` | The CSV row for `bench/allreduce_*.csv`. |

### 4.3 Apps (`apps/`)

The apps that can run under `mpirun` (`train`, `bench`, `bench_allreduce`, `dump_step`, `eval_loss`) call `comm_init`, then `dev_init(comm_local_rank())`, and `comm_finalize` at the end. Single-process tools that use the model call `dev_init(0)`; host-only tools (`prepare_data`, `inspect_data`, `compare_tensors`) need neither. Each app is a few dozen lines around one driver. Small `parse_*` helpers (`parse_int`, `parse_int_or_die`, `parse_double_or_die`, `parse_u64_or_die`, `parse_positive`, `split_commas`) parse app-specific flags strictly and exit with a message on bad input. Config keys go through `config.h` instead.

| App (`main`) | What it does |
| --- | --- |
| `apps/train.cpp` | The training app: `train_serial`, `train_cuda`, `train_mpi` or `train_mpi_cuda` depending on the build. It loads `--config` plus overrides and calls `train_run`. |
| `apps/prepare_data.cpp` | Builds `train.bin`, `val.bin`, `vocab_map.txt` and `meta.txt` from the TinyStories text with the C++ BPE tokenizer and the 10,000-token vocabulary (`prepare.cpp`). `--max_stories`/`--max_tokens` truncate the train set only. |
| `apps/inspect_data.cpp` | Prints a few decoded training sequences drawn through the real `DataLoader`, as a sanity check of the data pipeline. |
| `apps/generate.cpp` | Loads a checkpoint, encodes a prompt, and prints a sampled or greedy continuation (`generate_ids`). |
| `apps/eval.cpp` | Writes `samples_<step>.txt` for a checkpoint from the fixed prompt set (`eval/prompts.txt`), for the manual story scoring. |
| `apps/eval_loss.cpp` | Mean loss and perplexity of a checkpoint on fixed batches of any token file (the same pass as training's validation). Used for the train/val gap. |
| `apps/gradcheck.cpp` | Runs `run_gradcheck` (`REAL=double` build only) and exits 0 on PASS. |
| `apps/dump_init.cpp` | Writes a tiny model's init weights and a fixed batch to a tensor file. This is the input for the offline PyTorch golden generator in `dev_only/`. |
| `apps/dump_step.cpp` | Writes `dump_step`'s loss and gradients (rank 0 in MPI builds) for the equivalence protocol. |
| `apps/compare_tensors.cpp` | Compares two dumps under the §10 bounds (loss rel `1e-4`, per-tensor grad rel-L2 `1e-3` by default) and exits 0 only if every tensor passes. `make equiv` uses it. |
| `apps/bench.cpp` | One fixed-workload benchmark run, appending one row to the bench CSV and writing a manifest sidecar. `scripts/bench.sh` runs it 3×. |
| `apps/bench_matmul.cpp` | Op-level matmul timing (cuBLAS, or `--impl tiled`). |
| `apps/bench_attention.cpp` | Op-level attention timing (`--impl cublas` or `causal`). |
| `apps/bench_allreduce.cpp` | Times the bare gradient allreduce for each preset's size (largest first, so the CUDA staging buffer is sized once) and prints a table or CSV. |

## 5. Tests: `tests/`

There is one test suite for every build. `make test` builds each `tests/test_*.cpp` (and, in the CUDA build, `tests/test_*_cuda.cu`) as its own executable and runs it. Tests reach tensors only through `backend.h` (`devbuf.h`), so the same file runs on the CPU and on the GPU. In MPI builds the suite runs as single-process jobs (`make COMM=mpi test`), and the programs in `tests/mpi/` run under `mpirun` at 2 and 4 ranks (`make COMM=mpi test-mpi`). Each entry gives the file's purpose and the names of its test cases. A case's name states what it checks, and the file's header comment gives the method and tolerances. Small helpers inside a test file (random fills, reference implementations, fixture writers) are mentioned only where they are notable.

### 5.1 Harness, helpers, and unit and integration tests

The files are listed from the harness up through the layers they test.

#### `tests/test.h`
The project's own unit-test harness (no external framework). `TEST(name)` registers a case; `ASSERT_*`/`EXPECT_*` check values. `run_in_child` runs a case in a forked child, so death tests can check that a `CHECK` aborts with the right message. `TEST_MAIN()` runs every case and reports. Helpers: `registry`, `run_all`, `report`, `check_true`/`check_eq`/`check_near`, `current_failures`, `show`, and the child-process machinery (`run_in_child`, `run_child_case`, `exec_child`, `child_state`, `dies_with_abort`, `scrubbed_from_child`, `comm_size_hook`).

#### `tests/devbuf.h`
`DevBuf`, an RAII device buffer for tests. Tests never pass host memory to `ops::` or read model buffers directly, so the same test runs in every build. `upload`, `to_host`, `read_at` and `write_at` move data through `backend.h` copies.

#### `tests/host_ops.h`
Host-array wrappers for a few ops (`softmax_xent_forward`/`backward`, `sum_reduce`, `sumsq_reduce`, `scale_inplace`, `adamw_step`). Each copies its arguments to device buffers, calls the real op, and copies the outputs back, so hand-computed cases written on host arrays run unchanged on the GPU.

#### `tests/test_util.h`
Shared host helpers: `tmp_dir()` (the scratch directory set by `make test`), `ensure_comm()` (calls `comm_init` once per process) and `read_file()`.

#### `tests/test_build.cpp`
Checks that the Makefile's `BACKEND`/`COMM`/`REAL`/`ATTENTION` selection reaches the code consistently, and that `build_description()` matches it.

Test cases: `build_description_matches_constants`, `backend_and_comm_match_macros`, `attention_mode_matches_macro`.

#### `tests/test_config.cpp`
`common.h` and `config.h`: the preset files match the roadmap, unknown keys are errors, number parsing is strict, the precedence order holds, validation works, the manifest round-trips exactly, and `CHECK` aborts with file and line.

Test cases: `real_t`, `presets`, `defaults`, `parse_errors`, `cli`, `validate`, `sync_check_every`, `allow_data_change`, `max_minutes`, `manifest_round_trip`, `check_aborts`, `from_args_or_die`.

#### `tests/test_rng.cpp`
Known-answer tests for splitmix64 and xoshiro256**, stream and seed separation, and the uniform, integer and normal distributions.

Test cases: `splitmix64_known_answer`, `xoshiro256ss_raw_state_known_answer`, `seeded_known_answer_first_5`, `same_seed_same_stream_is_identical`, `streams_and_seeds_differ`, `uniform_range`, `uniform_int_bounds_and_balance`, `normal_mean_std_1e6`, `bad_arguments_abort`.

#### `tests/test_runtime.cpp`
The CPU backend (`dev_init`, alignment, copies, peak bytes, misuse aborts), the serial comm (lifecycle and no-op collectives), the `PhaseTimer`, and the rule that `run_in_child` refuses to run under a multi-rank launcher.

Test cases: `dev_init_and_peak_bytes`, `dev_malloc_alignment_and_zero_size`, `memset_and_copies_round_trip`, `backend_misuse_aborts`, `comm_serial_lifecycle_and_noops`, `comm_misuse_aborts`, `run_in_child_scrubs_launcher_env_and_refuses_multi_rank`, `phase_timer_accumulates`, `phase_timer_misuse_aborts`.

#### `tests/test_tokenizer.cpp`
The C++ BPE tokenizer: exact id equality with the offline Hugging Face golden cases (subset fixture always; full vocabulary when downloaded), the pre-tokenisation rules, byte round trips, and the JSON reader.

Test cases: `golden_cases_subset_fixture`, `golden_pretokenization`, `golden_cases_full_vocab_if_downloaded`, `pretokenize_rules`, `random_bytes_round_trip`, `json_reader`, `load_errors`.

#### `tests/test_prepare.cpp`
Token-file headers and `prepare_data` on tiny synthetic stories, compared byte for byte with a deliberately naive recomputation. Also vocab-map escaping, train-only truncation, determinism, and bad inputs.

Test cases: `token_header_round_trip_and_validation`, `prepare_matches_naive_oracle`, `vocab_map_escapes_token_bytes`, `max_stories_and_max_tokens_truncate_train_only`, `deterministic_and_chunk_size_independent`, `bad_inputs_abort`.

#### `tests/test_vocab_map.cpp`
Parsing `vocab_map.txt` and decoding ids back to text.

Test cases: `parse_and_decode`, `parse_errors`, `decode_out_of_range_aborts`, `real_vocab_map_if_present`.

#### `tests/test_dataset.cpp`
The `DataLoader`: the epoch permutation (known answer), chunk layout, no duplicate chunks within an epoch, determinism, **sharding equivalence** (4 ranks × 8 rows equals 1 × 32), resume position, and open errors.

Test cases: `epoch_permutation_known_answer`, `chunk_layout_and_counts`, `no_duplicate_chunks_within_epoch`, `determinism_for_fixed_seed`, `sharding_equivalence_4x8_vs_1x32`, `resume_reproduces_next_batches`, `open_errors`, `real_val_bin_if_present`.

#### `tests/test_layout.cpp`
Exact parameter counts for every preset, tied and untied (for example `base` tied = 5,785,088), 64-byte alignment, no overlaps, names, shapes, decay flags and activation sizes.

Test cases: `param_counts_match_roadmap`, `param_structure_all_presets`, `param_names_shapes_decay`, `layouts_are_deterministic`, `act_layout_structure_and_sizes`, `invalid_arguments_abort`.

#### `tests/test_ops_forward.cpp`
Hand-computed cases for the embedding, LayerNorm, GELU and residual forward ops, with outputs pre-filled with NaN to prove they are overwritten.

Test cases: `embedding_hand_case`, `layernorm_hand_cases`, `layernorm_random_row_properties`, `gelu_hand_cases`, `residual_hand_case`.

#### `tests/test_ops_backward.cpp`
Finite-difference checks of the embedding, LayerNorm, GELU and residual backward ops, plus calling each twice to prove it accumulates (`+=`).

Test cases: `embedding_backward_fd`, `layernorm_backward_fd`, `gelu_backward_fd`, `residual_backward_fd`.

#### `tests/test_matmul.cpp`
The blocked matmul against a naive double-precision triple loop, under a rigorous rounding-error bound: shape grid, cache-block boundaries, an exact integer case, and determinism.

Test cases: `matmul_vs_reference_grid`, `matmul_vs_reference_with_1024`, `matmul_block_boundaries`, `matmul_exact_integer_case`, `matmul_deterministic`.

#### `tests/test_matmul_backward.cpp`
matmul backward: finite differences, the blocked result against the reference, accumulation, and an exact integer case.

Test cases: `finite_differences_small_shapes`, `blocked_vs_reference`, `accumulates`, `exact_integer_case`.

#### `tests/test_attention.cpp`
Attention forward against a naive reference: softmax rows sum to 1, the masked entries are exactly 0, the first position, causality (later tokens do not change earlier outputs), and large-magnitude stability.

Test cases: `matches_naive_reference`, `softmax_rows_sum_to_one_and_mask_is_zero`, `first_position_exact`, `causality`, `large_magnitude_stable`.

#### `tests/test_attention_backward.cpp`
Attention backward: finite differences over every Q, K and V entry, comparison with a naive reference, accumulation, and that the scratch buffer is pure workspace.

Test cases: `finite_differences`, `vs_naive_reference`, `accumulates_and_scratch_is_workspace`.

#### `tests/test_softmax_xent.cpp`
Softmax + cross-entropy forward: uniform logits give `ln V`, hand cases, random rows, extreme values, and `sum_reduce` in double.

Test cases: `uniform_logits_give_ln_V`, `hand_cases`, `random_rows_vs_reference`, `extreme_values`, `sum_reduce_accumulates_in_double`.

#### `tests/test_softmax_xent_backward.cpp`
Cross-entropy backward: finite differences, hand cases, row properties (each row sums to 0), a large vocabulary, accuracy for a confident target, and exact accumulation.

Test cases: `finite_differences`, `wide_range_exact`, `hand_case`, `row_properties`, `uniform_large_vocab`, `confident_target_accuracy`, `accumulates_exactly`.

#### `tests/test_optim.cpp`
LR schedule key points, an AdamW hand case, `sumsq`/`scale`, clipping behaviour, and that weight decay is applied only to the decay-flagged tensors.

Test cases: `lr_schedule_key_points`, `adamw_step_hand_case`, `sumsq_and_scale`, `clip_grad_norm_behaviour`, `adamw_update_applies_decay_mask`.

#### `tests/test_model.cpp`
Model creation and init (rules, statistics, determinism), the forward pass against a naive double-precision reference model written in the test, runtime shapes below capacity, and an initial loss of about `ln(10000)`.

Test cases: `create_layouts_and_summary`, `init_rules_and_statistics`, `init_deterministic_and_seed_sensitive`, `forward_matches_naive_reference`, `runtime_shape_below_capacity`, `forward_without_targets`, `init_loss_random_tokens`, `init_loss_real_data_base_if_present`.

#### `tests/test_model_backward.cpp`
Backward wiring: sampled finite differences of every tensor, zero gradient on padding and structurally zero entries, the tied embedding summing both gradient paths, accumulation, and misuse aborts.

Test cases: `sampled_finite_differences`, `padding_and_unused_entries_are_zero`, `structurally_zero_gradients`, `tied_gradient_sums_both_paths`, `accumulates_and_leaves_params_unchanged`, `runtime_shape_below_capacity`, `misuse_aborts`.

#### `tests/test_gradcheck.cpp`
The full-model finite-difference gradient check on the tiny tied and untied models In the `REAL=double` build this is the §10 criterion (max rel err < 1e-6). The float build runs the same check as a smoke test with looser constants.

Test cases: `gradcheck_tiny_tied`, `gradcheck_tiny_untied`.

#### `tests/test_golden.cpp`
Forward, backward and 5 AdamW steps against float64 PyTorch golden files from `tests/golden/` (loss rel < 1e-5, grad rel-L2 < 1e-4), plus the tensor-file round trip. No Python runs at test time.

Test cases: `tensor_file_round_trip_and_errors`, `golden_forward_tiny_tied`, `golden_forward_tiny_untied_x10`, `golden_adamw_tiny_tied`, `golden_adamw_tiny_untied_x10`.

#### `tests/test_train.cpp`
The training loop on a synthetic token file: the frozen `log.csv` header and rows, the manifest reloading as a config, agreement with a hand-written reference loop, determinism, and aborts on non-finite values or a vocabulary mismatch.

Test cases: `train_writes_log_and_manifest`, `train_matches_reference_loop`, `train_is_deterministic`, `format_log_row_empty_val`, `non_finite_values_abort`, `vocab_mismatch_aborts`.

#### `tests/test_checkpoint.cpp`
Checkpoint round trip, refusal of corrupt, truncated or mismatched files, float↔double conversion, **bit-exact resume**, data-hash checks, and the time-budget stop.

Test cases: `save_load_round_trip`, `bad_files_are_refused`, `other_precision_converts`, `resume_is_bit_exact`, `resume_checks_data_hashes`, `time_budget_stops_early`, `resume_mismatches_abort`.

#### `tests/test_eval.cpp`
Fixed validation batches (file order, rank slices), `evaluate` matching a manual mean with no side effects, a fresh model at about `ln V`, and validation config checks.

Test cases: `fixed_batch_file_order_and_ranks`, `evaluate_matches_manual_mean_and_has_no_side_effects`, `fresh_model_val_loss_is_ln_v`, `train_validation_config_checks_and_isolation`.

#### `tests/test_smoke.cpp`
The ROADMAP §10 overfit test (one batch, loss < 0.1) and smoke-training test (val < 6.0 after 200 steps) on the committed real-data fixture.

Test cases: `overfit_one_batch`, `smoke_training`.

#### `tests/test_signoff.cpp`
The P5.1 sign-off layers at `smoke` scale: two runs are bit-identical, a resumed run matches an uninterrupted one, and full-model causality holds.

Test cases: `determinism_two_runs`, `resume_matches_uninterrupted`, `causality_full_model`.

#### `tests/test_generate.cpp`
Sampling (greedy ties, `<unk>` exclusion, top-k, the sampled distribution matching the softmax) and reproducible generation that matches a direct forward pass.

Test cases: `sample_greedy_ties_and_unk`, `sample_top_k_and_distribution`, `generate_reproducible_and_matches_forward`.

#### `tests/test_samples.cpp`
The committed `eval/prompts.txt` parses, malformed prompt files are rejected, the `samples_<step>.txt` layout is pinned by an exact string, and the `scores.csv` header is checked.

Test cases: `committed_prompts_parse`, `malformed_prompts_rejected`, `samples_layout_is_exact`, `scores_csv_header`.

#### `tests/test_bench.cpp`
The bench library: median, the frozen CSV column format, header creation and refusal, and a tiny timed workload.

Test cases: `median_of_values`, `row_format_and_header`, `append_creates_and_validates`, `run_bench_tiny_workload`.

#### `tests/test_matmul_bench.cpp`
`bench_matmul`'s library side: a tiny run fills every field, CSV handling, and `--impl tiled` (CUDA only; refused elsewhere).

Test cases: `tiny_run_fills_the_row`, `tiled_impl`, `csv_header_append_and_refusal`.

#### `tests/test_attention_bench.cpp`
`bench_attention`'s library side: a tiny run, `--impl causal` (CUDA only), bad shapes, and CSV handling.

Test cases: `tiny_run_fills_the_row`, `causal_impl`, `bad_shape_aborts`, `csv_header_append_and_refusal`.

#### `tests/test_allreduce_bench.cpp`
`bench_allreduce` at world 1: preset sizes match the layout, a tiny run fills the row, bad arguments abort, and CSV handling.

Test cases: `preset_sizes_match_the_layout`, `tiny_run_fills_the_row`, `bad_arguments_abort`, `csv_header_append_and_refusal`.

#### `tests/test_comm_device.cpp`
Device-pointer readiness of `comm.h` in every build. It defines a fake one-rank comm that records every call and can stage buffers through one host buffer as the MPI build does (or halve them, imitating a second rank). With it, the test checks that the training step allreduces the device grads, staging is bit-exact, clipping reads the reduced grads, and `train_run` and `bench` broadcast the device params. Its helpers (`comm_*`, `record`, `count_calls`, `only_call`, `stage`, `download`, `classify`, ...) implement and inspect that fake.

Test cases: `step_allreduces_device_grads`, `staged_identity_is_bit_exact`, `clip_reads_the_reduced_grads`, `train_run_and_bench_broadcast_device_params`.

#### `tests/test_equiv_ops.cpp`
Every `ops::` kernel of the build against the serial reference kernels `ops_ref` (the `*_cpu.cpp` files compiled a second time under another namespace), over a shape sweep with non-zero seeds for accumulating outputs. In the CUDA build this is the CUDA-vs-serial equivalence suite; in the CPU build every error must be exactly 0. Helpers: `run_sweep`, `matmul_sweep`, `attention_fwd_sweep`, `attention_bwd_sweep`, `rel_l2`, `max_rel`, `bit_equal`, random generators and work caps.

Test cases: `gelu_forward_backward`, `residual_forward_backward`, `sum_and_sumsq_reduce`, `scale_inplace`, `adamw_step`, `embedding_forward_backward`, `embedding_backward_tied_head`, `embedding_backward_scratch_cap`, `layernorm_forward_backward`, `matmul_forward_backward`, `matmul_tiled_forward_backward`, `attention_forward`, `attention_backward`, `causal_attention_forward`, `causal_attention_backward`, `attention_causal_build_wiring`, `softmax_xent_forward_backward`.

#### `tests/test_equiv_tools.cpp`
The cross-version protocol tools: `compare_tensor_files` rules (loss rel, grad rel-L2, exact for the rest, missing names, shapes, NaN) and `dump_step` determinism and agreement with a direct step.

Test cases: `compare_identical_files_pass_with_zero_error`, `compare_loss_rel_bound`, `compare_grad_rel_l2_bound`, `compare_other_tensors_must_be_identical`, `compare_missing_extra_shape_and_nan_fail`, `dump_step_is_deterministic_and_matches_a_direct_step`, `dump_step_rejects_vocab_mismatch`.

#### `tests/test_blas_cuda.cu`
CUDA only: the row-major cuBLAS wrappers against a host double reference for every transpose case, strided-batched GEMMs, the three matmul products, repeatability, and bad leading dimensions.

Test cases: `gemm_rm_all_cases`, `gemm_rm_strided_batched_all_cases`, `matmul_products`, `repeat_is_bit_identical`, `bad_leading_dimension_aborts`.

#### `tests/test_matmul_tiled_cuda.cu`
CUDA only: the B2.3 tiled GEMM against a host reference for all cases, repeatability, and argument checks.

Test cases: `all_cases`, `repeat_is_bit_identical`, `bad_leading_dimension_aborts`.

#### `tests/test_attention_causal_cuda.cu`
CUDA only: the causal-tile batched GEMM in each `Mode` against the unmasked product, forward causality, repeatability, and argument checks.

Test cases: `gemm_none_vs_host`, `modes_match_none`, `forward_is_causal`, `repeat_is_bit_identical`, `bad_arguments_abort`.

### 5.2 Multi-rank tests: `tests/mpi/`

These tests run only under `make COMM=mpi test-mpi`, at each world size in `MPI_TEST_NP` (default 2 and 4), with a timeout. Each failure is gathered across ranks, so every rank exits with the same status. The `xfail_mpi_*` programs must fail, with the text on their `expect-failure:` line in the output, before the timeout.

#### `tests/mpi/mpi_test.h`
The harness for the multi-rank programs. `MPI_TEST_CASE` registers a case; `MPI_TEST_REQUIRE` states a precondition such as a minimum world size. Failures are gathered across ranks, so every rank exits with the same status and no rank is left waiting in a collective. Helpers: `cases`, `run_all`, `expect`, `local_failures`, `gather_counts`, `describe`, `requirements`.

#### `tests/mpi/mpi_train_util.h`
Shared fixture for the multi-rank training tests: a tiny config, a periodic token file, `gather_world`, `world_tag` (separate files per world size), deterministic log columns, and run-directory cleanup.

#### `tests/mpi/test_mpi_comm.cpp`
`comm.h` across ranks: rank, size and local rank; barrier; `allreduce_sum_double`; broadcast from any root; `allreduce_avg` exact and bit-identical on every rank; zero-length calls; base-sized buffers.

Test cases: `rank_in_range`, `size_agrees_on_every_rank`, `ranks_are_distinct_and_cover_the_world`, `local_rank_in_range`, `local_ranks_number_each_node_in_world_order`, `single_node_local_rank_equals_rank`, `barrier_waits_for_the_last_rank`, `barrier_repeated`, `sum_double_n1`, `sum_double_n3_rank_dependent`, `sum_double_n0_is_a_noop`, `base_sized_buffers_round_trip`, `broadcast_from_root_0`, `broadcast_from_last_rank`, `broadcast_n0_is_a_noop`, `allreduce_avg_exact`, `allreduce_avg_n0_is_a_noop`, `allreduce_avg_inexact_is_identical_on_every_rank`.

#### `tests/mpi/test_mpi_shard.cpp`
Sharding equivalence: `world` ranks at batch gB/world read exactly the rows of the single-process batch and produce the same loss and averaged gradients.

Test cases: `loader_rows_match_the_single_process_batch`, `loss_and_grads_match_the_single_process_step`.

#### `tests/mpi/test_mpi_train.cpp`
`train_run` across ranks: only rank 0 writes files, runs are bit-identical, params agree after every step, the time budget stops every rank at the same step on rank 0's clock, validation agrees across ranks, and results match a single process at the same global batch.

Test cases: `only_rank_0_writes_run_files`, `two_runs_are_bit_identical`, `params_agree_after_every_step`, `budget_stops_every_rank_at_the_same_step`, `unreached_budget_runs_to_max_steps`, `only_rank_0s_clock_counts`, `validation_is_identical_on_every_rank`, `matches_a_single_process_run_at_the_same_global_batch`.

#### `tests/mpi/test_mpi_resume.cpp`
Resume at the same world size is bit-identical; a single-process checkpoint resumes under MPI and vice versa; data hashes are recorded and legacy checkpoints still resume.

Test cases: `resume_at_the_same_world_is_bit_identical`, `resume_from_a_single_process_checkpoint`, `mpi_checkpoint_loads_without_comm`, `data_hashes_recorded_and_legacy_checkpoints_resume`.

#### `tests/mpi/test_mpi_dump_step.cpp`
Multi-rank `dump_step` matches a single-process dump at the same global batch, and every rank returns the same dump.

Test cases: `matches_a_single_process_dump`, `every_rank_returns_the_same_dump`.

#### `tests/mpi/test_mpi_allreduce_bench.cpp`
`bench_allreduce` at world > 1: every rank reports the same times, and the row is consistent.

Test cases: `every_rank_reports_the_same_times`, `row_is_filled_and_consistent`.

#### `tests/mpi/test_mpi_device_cuda.cpp`
CUDA + MPI only: model buffers are device memory, the staged device allreduce matches a host reduction bit for bit, and smaller requests reuse the single staging buffer.

Test cases: `model_buffers_are_device_memory_and_round_trip`, `staged_allreduce_matches_a_host_reduction`, `smaller_requests_reuse_the_buffer`.

#### `tests/mpi/xfail_mpi_abort.cpp`
Expected-failure program: a `CHECK` planted on rank 1 must bring the whole job down promptly (non-zero exit before the timeout).

Test cases: `rank_1_aborts_and_the_job_ends`.

#### `tests/mpi/xfail_mpi_sync_check.cpp`
Expected-failure program: the last rank trains at twice the learning rate, so its params diverge after step 1 and must trip the D-M11 sync check on every rank.

Test cases: `perturbed_last_rank_is_caught`.

#### `tests/mpi/xfail_mpi_data_hash.cpp`
Expected-failure program: resuming on a changed data file must abort unless `--allow_data_change 1` is given.

Test cases: `resume_on_other_data_stops_every_rank`.

#### `tests/mpi/xfail_mpi_staging_cuda.cpp`
Expected-failure program (CUDA + MPI): a device request larger than the staging buffer must abort, since the buffer never grows (D-M12).

Test cases: `a_larger_second_request_aborts`.

### 5.3 Test data

#### `tests/fixtures/`
`smoke_train.bin` (the first 99,958 TinyStories train tokens) and `smoke_val.bin` (the first 4,097 tokens of the official validation file), made by our own pipeline. They let the smoke, overfit and sign-off tests run on real data without downloading the dataset. `README.md` records how they were made.

#### `tests/golden/`
Golden files, committed as plain data and never edited to make a test pass. `tiny_*_init.bin` come from `bin/dump_init`. `tiny_*_fwd.bin` and `tiny_*_adamw.bin` come from the offline float64 PyTorch reference (`dev_only/gen_golden.py`). `tokenizer_*` are the Hugging Face tokenizer cases and the vocabulary/merges subset they need (`dev_only/gen_tokenizer_golden.py`). `README.md` gives the regeneration commands.

#### `tests/mpi/lsan.supp`
LeakSanitizer suppressions for leaks inside the OpenMPI library, used only by `MODE=debug COMM=mpi` builds.

## 6. Scripts: `scripts/`

Shell tooling around the binaries. None of it is in the build or tests, except that `make equiv` calls `equiv.sh`. Every multi-rank launch goes through `mpi_local.sh` or `scripts/slurm/`, which add a timeout.

| File | What it does |
| --- | --- |
| `scripts/download_data.sh` | Downloads the original TinyStories train/validation text and the GPT-Neo `vocab.json`/`merges.txt` at pinned revisions into `data/` (or `DATA_DIR`). This is the input to `prepare_data`. |
| `scripts/mpi_local.sh` | Launches an MPI program on this machine under `timeout`. In the container (root) it adds the OpenMPI flags for running as root and oversubscribing. Those flags never appear in code or cluster scripts. |
| `scripts/bench.sh` | Runs a §12 reference workload (W-A `small` 50 steps, W-B `base` 20 steps, W-C `smoke` 200 steps) N times (default 3) with `bin/bench`, appending one row per run to `bench/<version>[_<tag>]_<workload>.csv`. Environment variables select the build, ranks and launcher. |
| `scripts/equiv.sh` | The ROADMAP §10 cross-version protocol, run by `make equiv`. It dumps step 0 from serial and from another build (`cuda`, `mpi`, `mpi_cuda`, or `cpu` as a self-check that must give zero error) at the same global batch, then checks them with `compare_tensors`. |
| `scripts/speedup.sh` | Builds a Markdown speedup table (serial vs CUDA, MPI or MPI+CUDA) from committed bench CSVs only, naming both machines. |
| `scripts/scaling.sh` | Builds a Markdown strong- or weak-scaling table for one MPI build from the committed per-world-size bench CSVs. |
| `scripts/profile.sh` | Dev-only gprof flat profile of the serial W-A step (`MODE=profile`) into `docs/profile/`. |
| `scripts/profile_cuda.sh` | Dev-only nvprof profile of the CUDA W-A step: an unprofiled reference run, then a GPU trace summarised per kernel by `nvprof_ops.awk`, into `docs/profile/`. |
| `scripts/nvprof_ops.awk` | Parses an nvprof GPU-trace CSV and totals the time per kernel per training step, for `profile_cuda.sh`. |
| `scripts/gpu_check.sh`, `scripts/gpu_check.cu` | B0.1 machine verification: builds a small CUDA program with the project's nvcc flags, runs it, and writes a report: versions, device properties, an exact check of a test kernel and of one row-major `cublasSgemm`, and a timed, bit-wise repeatability check at the W-A head shape. Not part of `make`. |
| `scripts/b5_check.sh` | Runs the Phase B sign-off stages on the GPU machine (the CUDA suite, the double suite with gradcheck, the sanitizers, `make equiv` with cross-build resume, and the apps in the CUDA build) and collects one report with each stage's status and output. |

### 6.1 Cluster jobs: `scripts/slurm/`

Everything cluster-specific lives here, parameterised by the gitignored `cluster.env`. The cluster session changes configuration, not code. The team's cluster has no scheduler, so the jobs run in "hostfile" mode with `bash` on a node. The same files also work as `sbatch` jobs on a Slurm cluster.

| File | What it does |
| --- | --- |
| `scripts/slurm/README.md` | How to use the jobs: setup, submission under Slurm and in hostfile mode, local dry runs, and what each job writes. |
| `scripts/slurm/CLUSTER_INFO.md` | Public facts about the team's two-node cluster (network, CPUs, GPUs, OpenMPI, the limits found in the M5.1 survey) and what each means for the jobs. Private facts (hosts, account) stay in gitignored files. |
| `scripts/slurm/cluster.env.example` | Template of every cluster parameter (launcher, modules, partitions, toolchain paths, `CUDA_ARCH`, hostfile, ranks per node). It is copied to `cluster.env` and filled from the survey. |
| `scripts/slurm/survey.sh` | Read-only survey of a cluster: nodes, CPUs, GPUs, drivers, toolchains, OpenMPI, interconnect. It prints a public report for `docs/DECISIONS.md` and, with `--private`, the values for `cluster.env`. |
| `scripts/slurm/common.sh` | Sourced by every job. It loads and validates `cluster.env` and prints a job header (date, commit, hosts, geometry). It is the only place that knows how to launch ranks (`srun`, or `mpirun` with the hostfile and mapping), and it applies the launch timeout. |
| `scripts/slurm/build.sbatch` | Clean release builds of the selected build set (serial, `COMM=mpi`, `COMM=mpi REAL=double`, CUDA, CUDA+MPI, and causal-tile variants). |
| `scripts/slurm/test.sbatch` | The test suites on the cluster: `make test`, the MPI singleton and double suites, and `test-mpi` with ranks packed on one node and spread across nodes. The CUDA set adds the CUDA suites. |
| `scripts/slurm/equiv.sbatch` | `make equiv` against the MPI builds at each world size on the cluster (V4 equivalence). |
| `scripts/slurm/bench.sbatch` | The ROADMAP_MPI §7 benchmark grid on exclusive nodes. It runs `bench.sh` for each version, workload, world size and scaling mode, plus `bench_allreduce`, and writes the CSVs under `bench/`. |
| `scripts/slurm/train.sbatch` | A resumable training run (serial, MPI, CUDA or MPI+CUDA, optionally causal-tile) from a config. It continues from `ckpt_latest.bin` when one exists. The launch timeout comes from the job's time limit or `JOB_MINUTES`. |
| `scripts/slurm/.gitkeep` | Keeps the directory in git. |

## 7. Configuration and evaluation data

### 7.1 `configs/`
`key=value` presets read by `config.h`; any key can be overridden on the command line with `--key value`. Each file's header comment gives the shape and the exact tied parameter count.

| File | What it is |
| --- | --- |
| `configs/smoke.cfg` | 1 layer, 32 wide, 2 heads, T=32, B=4. The CI-speed preset used by the smoke, overfit and sign-off tests and W-C. Learning rate tuned in P4.5. |
| `configs/small.cfg` | 2 layers, 128 wide, 4 heads, T=256, B=32 (1,709,568 params tied). The W-A benchmark and the P5.2 serial run (2,400 steps = one epoch of the 20M-token subset). |
| `configs/base.cfg` | 4 layers, 256 wide, 8 heads, T=256, B=32 (5,785,088 params tied). W-B and the main CUDA run. |
| `configs/large.cfg`, `configs/huge.cfg`, `configs/full.cfg` | Cluster presets added in Phase M (6L/384d, 8L/512d, 10L/640d; 14.6M, 30.5M and 55.8M params tied). Width grows with depth and the head size stays 32. |

### 7.2 `eval/`
| File | What it is |
| --- | --- |
| `eval/prompts.txt` | The fixed set of 10 prompts (story, factual, reasoning, consistency) that `bin/eval` completes for every checkpoint. |
| `eval/RUBRIC.md` | How to score the completions 0–5 on grammar, consistency and sense. |
| `eval/scores.csv` | The manual scores, one row per milestone, prompt and rater. |

## 8. Documentation: `docs/` and top-level files

| File | What it is |
| --- | --- |
| `README.md` | Entry point: the project, status, prerequisites, every build and test command, the apps, data preparation, configs, benchmarks and the docs list. Every command in it has been run. |
| `docs/CLAUDE.md` | The working agreement for LLM-assisted development: hard constraints (C++/CUDA/OpenMPI only, no Python in the deliverable, bespoke model code), workflow and verification levels, build commands, architecture invariants, style, testing and honesty rules. |
| `docs/ROADMAP.md` | The base specification and Phase A (serial) task list: architecture, presets, file formats, the ops contract, the testing protocol (§10) and the benchmark rules (§12). |
| `docs/ROADMAP_CUDA.md` | Phase B (single-GPU CUDA): design decisions D-B1…D-B12, the kernel designs, and the task list B0–B7. |
| `docs/ROADMAP_MPI.md` | Phase M (serial+MPI and CUDA+MPI): verification levels V0–V4, decisions D-M1…D-M17, the comm design, tests, cluster jobs, the task list M0–M5, and the MPI Complete gate. |
| `THIRD_PARTY.md` | Every external library, data source and published algorithm with its version, license, use and location: the xoshiro256**/splitmix64 RNGs, the TinyStories data, the GPT-Neo tokenizer files and the GPT-2 BPE scheme, cuBLAS, OpenMPI, and the dev-only `tokenizers` and PyTorch. There is no vendored code. |
| `Makefile` | The single build system. `BACKEND`, `COMM`, `REAL`, `MODE` and `ATTENTION` select one of the builds into its own `build/` and `bin/` directories. Targets: `test`, `test-mpi`, `debug`, `sanitize`, `equiv`, `dist` (refuses any Python file) and `clean`. It also builds the `ops_ref` reference copy for the equivalence tests and stamps every build with its compiler and flags. |
| `.gitignore` | Keeps `data/`, `runs/`, `bin/`, `build/`, `dist/` and the private cluster files (`cluster.env`, `hostfile`) out of git. |
| `TinyStories.pdf`, `project-proposal.pdf` | The TinyStories paper this project follows, and the team's project proposal. |
| `docs/STATUS.md` | A snapshot of what exists and what has been measured, updated only on request. |
| `docs/DECISIONS.md` | The dated log of every approved decision, contract change, measurement correction and gate result, with its reason and its impact on the other builds. |
| `docs/HANDOFF.md` | What each kernel must preserve when it is ported (semantics, numerics, tolerances against serial), for the CUDA and MPI phases, plus the Phase M final notes. |
| `docs/PROFILE.md` | The serial baseline's optimisations (blocking, lane sums) and its gprof profile. |
| `docs/PROFILE_CUDA.md` | CUDA profiling and the measured effect of each optimisation (the cuBLAS and tiled GEMMs, the B6.1 profile, the B6.2 kernel changes, the causal-tile attention and the M3.5 embedding sort). |
| `docs/PROFILE_MPI.md` | Communication analysis: allreduce cost vs message size, `comm_ms` inside steps, and the effect of the 100 Mbps link. |
| `docs/RUNS.md` | The record of every training run: config, machine, steps, losses, and where its logs and samples live. |
| `docs/FINAL_REPORT.md` | The final report comparing the four builds: a preface on the model, the gigabit-link projections, the one-epoch and second-epoch runs, loss curves, and story-quality scores. |
| `docs/CODE_GUIDE.md` | This guide. |

### 8.1 Committed results
| Directory | What it holds |
| --- | --- |
| `bench/` | Every benchmark CSV row and its manifest sidecar (`<version>[_<machine>]_<workload>.csv`), plus the `matmul_*`, `attention_*` and `allreduce_*` op-level CSVs. Every speedup in the docs is computed only from these files. |
| `docs/runs/<run>/` | A copy of each recorded run's `manifest.txt`, `log.csv`, loss curves (`curves.svg`) and, where taken, `samples_<step>.txt`. |
| `docs/profile/` | The raw gprof and nvprof outputs behind `PROFILE.md` and `PROFILE_CUDA.md`, including before/after pairs for B6.2 and M3.5. |
| `docs/report_figures/` | PNG images of the final report's figures: the pipeline flow chart and the four charts (MPI scaling, validation loss vs tokens, second epochs of every preset, 30-minute `base` by build), rendered from the team's Claude Doc; and `prompt8_comparison.html`, a standalone page comparing every trained model's completions and rater scores for evaluation prompt 8, with `prompt8_comparison.png` its full-page render; and `gpu_step_breakdown.png`, GPU time per `small` training step by operation across the CUDA kernel optimizations (the causal-tile bar estimated from bench step times); and `large_vs_huge_gpu_time.png`, validation and training loss of `large` over two epochs and `huge` over one against hours of training steps; and `model_scores_co.png`, rater CO's mean grammar, consistency and sense per model with which of prompts 4–10 got the expected answer. |

## 9. Offline developer tools: `dev_only/`

The only place Python is allowed. Nothing in `make`, the tests or any run script calls it; its outputs are committed as plain data. `make dist` refuses to package any Python file.

| File | What it does |
| --- | --- |
| `dev_only/gen_golden.py` | Reads a `dump_init` file, runs the same model in float64 PyTorch, and writes the reference forward loss, gradients and a 5-step AdamW trajectory to `tests/golden/`. |
| `dev_only/gen_tokenizer_golden.py` | Runs the Hugging Face GPT-Neo tokenizer on a set of test strings and writes the expected ids, pre-token splits, and the vocabulary/merges subset they need, to `tests/golden/`. |
| `dev_only/truncate_tokens.py` | Copies the first N tokens of a token file with a corrected header; it made `tests/fixtures/smoke_val.bin`. |
| `dev_only/plot_log.py` | Draws train/val loss curves from one or more `log.csv` files as an SVG (standard library only). It made the `curves.svg` files under `docs/runs/`. |
| `dev_only/requirements.txt` | Pinned `torch` and `tokenizers` versions for the two golden generators. |
