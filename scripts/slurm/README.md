# scripts/slurm: cluster jobs (Phase M)

Job scripts for the cluster session (ROADMAP_MPI.md §4.7, M4.1; used in M5).
Everything cluster-specific lives in `cluster.env`. A new cluster changes that
file, not the jobs.

**Status:** written and dry-run outside Slurm through `LAUNCHER=mpirun`, in
the development container (CPU sets) and on the M2000M machine (CPU and
CUDA sets, two ranks sharing the GPU; see "Local dry run" below), then run
on the team's two-node cluster in hostfile mode (section 6) for M5.1–M5.6
(V4, `docs/DECISIONS.md`). The M5.7 change to the launch timeout of
`train.sbatch` outside Slurm is checked in the container only (V2).

The team's cluster is two laptops on a LAN with no scheduler
(`scripts/slurm/CLUSTER_INFO.md`): it uses hostfile mode (section 6).

| File | What it does |
|---|---|
| `cluster.env.example` | Template of every cluster parameter. Copy it to `cluster.env` (gitignored) and fill it in. |
| `survey.sh` | Read-only survey of the cluster (M0.5, M5.1); it fills `cluster.env`. |
| `common.sh` | Sourced by every job. It loads `cluster.env` (refusing `__FILL_ME__`), runs `module load`, prints the job header (date, commit, host, Slurm or hostfile geometry, CPU, compilers, OpenMPI, nvcc, GPUs), and launches ranks with a timeout (`launch`). |
| `build.sbatch` | Clean release builds (`BUILD_SET=cpu`, `cuda`, `all` or `auto`): serial, `COMM=mpi`, `COMM=mpi REAL=double`, `BACKEND=cuda`, `BACKEND=cuda COMM=mpi`, `BACKEND=cuda COMM=mpi REAL=double`, and the causal-tile attention builds `BACKEND=cuda ATTENTION=causal`, `BACKEND=cuda COMM=mpi ATTENTION=causal` (D-M17). Any compiler warning fails the build. |
| `test.sbatch` | `make test`, `make COMM=mpi test`, `make COMM=mpi REAL=double test`, and `make COMM=mpi test-mpi` (ranks packed on one node, then spread across nodes when the job has two or more). The CUDA variants (`TEST_SET`): `make BACKEND=cuda test`, `make BACKEND=cuda COMM=mpi test`, `make BACKEND=cuda COMM=mpi REAL=double test` (double kernels and the gradient check on the GPU) and `test-mpi` at one rank per GPU (skipped, and reported as skipped, when the job has only one GPU: the suite needs two ranks; run it with `NODES=2`); `TEST_ATTENTION="cublas causal"` runs them in both attention modes (D-M17). |
| `equiv.sbatch` | `make equiv EQUIV_B=mpi` at np 2, 4, 8 and `EQUIV_B=mpi_cuda` at np = GPUs (`EQUIV_SET`). `EQUIV_ATTENTION="cublas causal"` checks `mpi_cuda` in both attention modes. Each report is kept as `runs/equiv-<B>[-causal]/report_np<np>_<nodes>n.txt`. |
| `bench.sbatch` | The ROADMAP_MPI.md §7 grid, on exclusive nodes. For each version, workload, world size and scaling mode it runs `scripts/bench.sh` with `BIN`, `VERSION`, `NP`, `SCALING`, `TAG`, `MACHINE_ID` and `LAUNCH` set, then runs `bench_allreduce`. With a GPU the default versions include `cuda_causal` and `mpi_cuda_causal`, so both attention modes are measured (M5.4). |
| `train.sbatch` | A resumable training run. `max_minutes` is the job's time left minus a margin. It resumes from `ckpt_latest.bin`, is `--requeue` friendly, and runs one rank per core (CPU) or per GPU (CUDA). `TRAIN_VERSION=cuda_causal` / `mpi_cuda_causal` trains with the causal-tile attention. |

Each job's header comment lists its variables. Set them in the environment
before `sbatch` (it exports the environment by default) or with
`--export=ALL,VAR=value`.

## 1. Fill `cluster.env`

```bash
bash scripts/slurm/survey.sh            # on a login node; read-only
cp scripts/slurm/cluster.env.example scripts/slurm/cluster.env
```

Without Slurm, run the survey with `--hostfile` instead (section 6).

Fill every value from the survey. Use `""` for a value that is genuinely
empty. `common.sh` refuses to run while any value still holds `__FILL_ME__`
or a parameter is missing.

- `CLUSTER_NAME` is a public label: letters, digits, `.`, `_` and `-` only. It becomes the bench `TAG` and the start of `machine_id`.
- `LAUNCHER` is `srun` or `mpirun`, whichever the survey's launcher test found working. `LAUNCHER_FLAGS` holds that launcher's flags:
  - for srun, for example `--mpi=pmix --cpu-bind=cores`;
  - for mpirun, for example `--bind-to core`.
- `make test-mpi` and `make equiv` always use OpenMPI's `mpirun`. With `LAUNCHER=srun`, `LAUNCHER_FLAGS` does not reach them.
- `DATA_DIR` holds the prepared data (section 2), readable from every node. `SCRATCH_LOCAL` (optional) is node-local scratch that the jobs copy them to first.
- `scripts/bench.sh` and `make equiv` (preset `small`) also read `data/`. Link it once: `ln -s "$DATA_DIR" data` (`data/` is gitignored).
- `RUNS_DIR` is where `train.sbatch` writes runs. It must be on a filesystem shared by the nodes.

`cluster.env` holds the account and may hold user or host names, so it is
gitignored and never committed (CLAUDE.md §1.7).

## 2. Data on the cluster (M4.3)

The jobs need these files in `DATA_DIR`, on a filesystem every node can
read:
- `train.bin`, `val.bin` (token files);
- `vocab_map.txt`, `meta.txt` (the vocabulary and its counts);
- `vocab.json`, `merges.txt` (GPT-Neo tokenizer data, read by `eval` and
  the full-vocabulary tokenizer test).

`data/` in the checkout links to `DATA_DIR`. Every machine must use one
`prepare_data` output, so val losses and samples compare across the
M2000M, the container and the cluster. Each route below ends with the
checks against the reference values.

There are two routes. Use A if the login node can reach huggingface.co (the
survey's network section says so); otherwise use B.

### Route A: download and prepare on the cluster

1. **Download (cluster only).** Run this on the login node or a data
   transfer node; compute nodes often have no internet.
   ```bash
   DATA_DIR=<DATA_DIR> scripts/download_data.sh
   ```
   It fetches about 1.96 GB, pinned and SHA-256 verified, and is
   idempotent. Rerun it after an interruption.
2. **Build the serial apps** with `build.sbatch`, or `make` on the login
   node if that is allowed.
3. **Tokenize** on one core, about a minute (README "Data"). Prefix the
   command with `srun -p <PARTITION_CPU> -n 1 --time=00:30:00` to run it in
   a job (cluster only):
   ```bash
   D=<DATA_DIR>
   bin/prepare_data --train_txt "$D/TinyStories-train.txt" --val_txt "$D/TinyStories-valid.txt" --vocab_json "$D/vocab.json" --merges_txt "$D/merges.txt" --out_dir "$D"
   ```
4. **Check** (below). `prepare_data` is deterministic, so the output must
   match the reference byte for byte.
   - `meta.txt` records the input paths, so compare only its hash lines
     (`grep fnv1a64 "$D/meta.txt"`), not the whole file.
   - Once checked, the two `.txt` sources (1.94 GB) may be deleted if the
     quota is tight; `download_data.sh` can fetch them again.

### Route B: copy the prepared files from the M2000M machine

1. **On the M2000M machine:**
   ```bash
   (cd data && sha256sum train.bin val.bin vocab_map.txt meta.txt vocab.json merges.txt > SHA256SUMS)
   ```
2. **Copy** with any copy tool the cluster allows (cluster only):
   ```bash
   scp data/{train.bin,val.bin,vocab_map.txt,meta.txt,vocab.json,merges.txt,SHA256SUMS} <user>@<login host>:<DATA_DIR>/
   ```
3. **On the cluster:**
   ```bash
   (cd <DATA_DIR> && sha256sum -c SHA256SUMS)
   ```
   Every line must say `OK`; then do the reference check below.

### Reference check and the `data` link

Both routes end with these values. They come from the container's
`prepare_data` output of the pinned download (M4.3); route A reproduced them
byte for byte.

| File | SHA-256 |
|---|---|
| `train.bin` | `9a1912fcb3730530313da39c51675e10154a8439bcdf7697d81a9d9dca2f120b` |
| `val.bin` | `896bf1ed53abf7821818c2372dc05ca0b60e27f18054b88c22b7d1c2a8faa795` |
| `vocab_map.txt` | `8943c01ef0dacabcae691264d2bad2800963b13d7a547da1825a2d66c22bde3d` |
| `vocab.json` | `03087853bc70c618b66e7c7a43e787d2db4c469416beac9a483e53dad1f72f27` |
| `merges.txt` | `1ce1664773c50f3e0cc8842619a93edc4624525b728b188a9e0be33b7726adc5` |

- `meta.txt` hash lines: `vocab_hash_fnv1a64=dfbb9b66b38c31e0`,
  `train_bin_fnv1a64=8c13bedf6e94cb38`, `val_bin_fnv1a64=4491c5cd732d6706`
  (463,833,312 train tokens; 4,667,152 val tokens).
- Before route B, confirm the M2000M's `data/` matches with `sha256sum
  data/train.bin data/val.bin data/vocab_map.txt`. If it differs, its
  B6.5 runs used other data: stop and record that. Checked on 2026-12-04
  (M4.3 verification): all five files and the `meta.txt` hash lines match,
  so the M2000M, the container and the cluster share one `prepare_data`
  output.

Link `data/` in the checkout to `DATA_DIR`. `scripts/bench.sh`, `make equiv`,
`eval` and the tokenizer test read `data/`. The link is gitignored.

```bash
ln -s <DATA_DIR> data
sha256sum data/train.bin data/val.bin data/vocab_map.txt data/vocab.json data/merges.txt
```

### Size check against the quota

| What | Bytes |
|---|---|
| Route B, or route A after deleting the `.txt` sources: the six files above | 938,531,134 |
| Route A while preparing: the above + the downloads (`TinyStories-train.txt`, `TinyStories-valid.txt`) | + 1,943,728,838 = 2,882,259,972 |
| One checkpoint in `RUNS_DIR` (12 × padded params + 128 bytes: params, m, v; checked on smoke, 4,005,632 bytes) | small 20,514,944 · base 69,421,184 · large 175,030,400 · huge 365,654,144 · full 669,603,968 |
| One copy in `SCRATCH_LOCAL` per node (`train.bin` + `val.bin`) | 937,000,992 |

- **Checkpoints add up.** `train` keeps every `ckpt_<step>.bin` as well as
  `ckpt_latest.bin`. A run needs (max_steps / ckpt_every + 2) × one
  checkpoint.
  - Delete intermediate `ckpt_<step>.bin` files you no longer need.
  - Keep `ckpt_latest.bin` and the final checkpoint.
- **Check free space** before copying or preparing. `need` is the row
  above (cluster: the route's total):
  ```bash
  need=1000000000; avail=$(df -PB1 "$DATA_DIR" | awk 'NR == 2 { print $4 }'); echo "need $need, available $avail"; [ "$avail" -gt "$need" ] && echo "space ok"
  ```
- **Per-user quotas.** `df` shows the filesystem's free space, not a
  per-user quota. Where the cluster has quotas, also check the cluster's
  own quota tool, for example `quota -s` or `lfs quota -h -u $USER <mount>`
  (cluster only). Record the limit, not the user name, in DECISIONS (M5.1).

**Dry-run in the container (M4.3).**
- Route A:
  - `download_data.sh` with `DATA_DIR` at the existing `data/` verified
    all four files and downloaded nothing.
  - `prepare_data` with the command above, writing into a scratch
    directory, matched the reference: `sha256sum -c` OK for `train.bin`,
    `val.bin` and `vocab_map.txt`, and the `meta.txt` hash lines were
    identical.
- Route B: the `SHA256SUMS` line, then the same file set copied with `cp`
  in place of `scp` into a scratch `DATA_DIR`, and `sha256sum -c` printed
  `OK` for all six files.
- The `ln -s` link and the free-space check ran as written.
- Not run here: the network copy itself, `srun`, and the quota tools.

**Re-run on the M2000M machine (M4.3 verification).** The same steps ran
here, with the same results:
- Route A: `download_data.sh` found all four files cached and verified
  them; `prepare_data` into a scratch directory took about a minute and
  matched the reference (`sha256sum -c` OK, `meta.txt` hash lines
  identical).
- Route B: `SHA256SUMS`, then `cp` and `sha256sum -c`, six `OK`.
- The link, the free-space check, and the smoke, small and base
  checkpoint sizes in the table also matched.

## 3. Submit

Always submit from the repository root. The jobs `cd` to `SLURM_SUBMIT_DIR`;
set `TSLM_ROOT` to submit from elsewhere. Add `-A <ACCOUNT>` and
`--qos <QOS>` when the cluster uses them. Order (M5.2 to M5.6):

```bash
sbatch -p <PARTITION_CPU> scripts/slurm/build.sbatch                       # BUILD_SET=auto: CPU builds (+ CUDA if nvcc is found)
sbatch -p <PARTITION_GPU> --gres=<GPU_GRES> --export=ALL,BUILD_SET=cuda scripts/slurm/build.sbatch
sbatch -p <PARTITION_CPU> -N 1 -n 4 scripts/slurm/test.sbatch               # suites, one node
sbatch -p <PARTITION_CPU> -N 2 -n 4 scripts/slurm/test.sbatch               # + multi-rank suite across 2 nodes
sbatch -p <PARTITION_GPU> -N 1 -n <GPUs> --gres=<GPU_GRES> --export=ALL,TEST_SET=cuda scripts/slurm/test.sbatch
sbatch -p <PARTITION_CPU> -N 1 -n 8 scripts/slurm/equiv.sbatch              # mpi at np 2, 4, 8, one node
sbatch -p <PARTITION_CPU> -N 2 -n 8 scripts/slurm/equiv.sbatch              # the same across 2 nodes
sbatch -p <PARTITION_GPU> -N 1 -n <GPUs> --gres=<GPU_GRES> --export=ALL,EQUIV_SET=mpi_cuda scripts/slurm/equiv.sbatch
sbatch -p <PARTITION_CPU> -N 1 -n <cores> scripts/slurm/bench.sbatch        # serial + mpi grid (exclusive)
sbatch -p <PARTITION_GPU> -N 1 -n <GPUs> --gres=<GPU_GRES> --export=ALL,BENCH_VERSIONS="cuda mpi_cuda" scripts/slurm/bench.sbatch
sbatch -p <PARTITION_CPU> -N 1 -n <cores> --time=08:00:00 --export=ALL,TRAIN_CONFIG=configs/small.cfg scripts/slurm/train.sbatch
```

These are templates (`<...>` comes from `cluster.env`) and have not been run
on a cluster.

- **Placement.** `-n` is one rank per physical core (CPU) or per GPU (CUDA, D-M13).
- **Bench placement.** For §7 item 6, also run `bench.sbatch` with `BENCH_PLACEMENT=spread` on `-N <np> -n <np>` (one rank per node).
- **Data.** `train.sbatch` and `bench.sbatch` read `DATA_DIR`, staged to `SCRATCH_LOCAL` when that is set.
- **Resuming a training run.**
  - Resubmit `train.sbatch` with the same `TRAIN_VERSION`, `TRAIN_CONFIG`, `RUN_NAME`, `TRAIN_ARGS` and rank count. It continues from `RUNS_DIR/RUN_NAME/ckpt_latest.bin`.
  - Once `log.csv` has reached `max_steps`, it reports the run complete and exits 0.
  - `TRAIN_AUTO_REQUEUE=1` requeues the job itself after a time-budget stop that made progress.

## 4. Where output lands

| Output | Where |
|---|---|
| Job log: header, every command (`$ ...`), summaries | `slurm-<job name>-<job id>.out` in the submit directory (`train.sbatch` appends across requeues). Hostfile mode: the terminal only, so tee it to `runs/jobs/` (section 6). |
| Build logs | `build/build-<mode>-<backend>-<comm>-<real>[-causal].log`. |
| Binaries | `bin/`, `bin/mpi-float/`, `bin/mpi-double/`, `bin/cuda-float/`, `bin/mpi-cuda-float/`, `bin/mpi-cuda-double/`, `bin/cuda-causal-float/`, `bin/mpi-cuda-causal-float/`. |
| Multi-rank test logs (expected failures) | `build/<tag>/tests/tmp/*.log`. |
| Equivalence reports | `runs/equiv-mpi/report_np<np>_<nodes>n.txt`, `runs/equiv-mpi_cuda/...`, `runs/equiv-mpi_cuda-causal/...`. |
| Bench CSVs | `bench/<version>_<CLUSTER_NAME>_<workload>[_np<N>_<scaling>].csv` and `bench/allreduce_<version>_<CLUSTER_NAME>.csv`. |
| Training runs | `RUNS_DIR/<RUN_NAME>/` (`log.csv`, `manifest.txt`, `ckpt_*.bin`). |

## 5. What to copy back

Copy back only public facts. Leave out account names, user names and host
names; the job header prints host names, so do not paste it whole.

- **`docs/DECISIONS.md`** (M5.2/M5.3 entries):
  - from each job header: commit, `cluster:`, `slurm:` geometry (nodes × tasks), CPU, g++/mpicxx/OpenMPI/nvcc versions, GPU name, driver, compute capability;
  - the summary lines (`== [<tag>] N passed, M failed`, `== build.sbatch: ...`, `== test.sbatch: ...`);
  - the equivalence tables from `report_np*.txt`.
- **Bench CSVs:** commit `bench/*_<CLUSTER_NAME>_*.csv` as written (ROADMAP §12: never edit rows). `docs/PROFILE_MPI.md` and `scripts/speedup.sh` read them (M5.4).
- **Training runs:** `log.csv` and `manifest.txt` of each run for `docs/RUNS.md` (M4.2, M5.5, M5.6). Copy checkpoints back only to generate samples; never commit them.

## 6. Cluster without Slurm (hostfile mode)

A cluster with no scheduler, where `mpirun` starts the ranks over ssh
(`scripts/slurm/CLUSTER_INFO.md` describes the team's two-node one), uses the same
jobs. In `cluster.env`:
- `LAUNCHER="mpirun"`;
- `HOSTFILE="scripts/slurm/hostfile"`: an OpenMPI hostfile, one line
  `<host> slots=<CORES_PER_NODE>` per node, gitignored;
- `""` for `PARTITION_CPU`, `PARTITION_GPU`, `ACCOUNT`, `QOS` and
  `GPU_GRES`.

The survey also probes the other nodes over ssh and launch-tests `mpirun`
across them (`SURVEY_MPIRUN_FLAGS` adds launcher flags before
`cluster.env` exists). `scripts/slurm/CLUSTER_INFO.md` §3 has the full
steps for the team's cluster:

```bash
bash scripts/slurm/survey.sh --hostfile scripts/slurm/hostfile > runs/survey.txt
```

Run each job with `bash` on a node the hostfile lists, from the repository
root:
- **Geometry.** `NODES` (default 1) and `NP` choose the geometry. NP
  defaults to `CORES_PER_NODE` × `NODES`; `mpi_cuda` training defaults to
  one rank per GPU.
- **Placement.** `common.sh` writes a per-job hostfile with this node first
  (rank 0 and the run files stay here), then the next `NODES - 1` listed
  nodes. Every `mpirun` gets `--hostfile` with it.
- **Launch flags.** Launches never add `--oversubscribe`, and they forward
  the `TSLM_*` variables (`-x`) to the remote ranks.
- **Time budget.** There is no job time limit: `train.sbatch` needs
  `JOB_MINUTES` (or `TRAIN_MINUTES`), and every launch still gets a
  timeout. `train.sbatch` sets it from its own budget (max_minutes plus
  `TRAIN_MARGIN_MIN`); other jobs use `JOB_MINUTES` × 60, else 3600 s.
  `LAUNCH_TIMEOUT` overrides either. `TRAIN_AUTO_REQUEUE` does nothing.
- **Bench output.** `bench.sbatch` writes to `bench/` as on a Slurm
  cluster.
- **Job log.** Nothing writes a `slurm-*.out` file. Run every job through
  `tee` into `runs/jobs/` (gitignored), with `pipefail` so the job's exit
  status survives the pipe. Section 5 says what to copy back from it.
- **Disconnects.** A job started from an ssh session dies when the session
  drops. Run jobs inside `tmux` (or under `nohup`) on the node that starts
  them.
- **No exclusivity.** Nothing stops two jobs from overlapping on the
  nodes. Run one job at a time (`scripts/slurm/CLUSTER_INFO.md` §2).

A job, run this way:

```bash
tmux new -s tslm                     # reattach later with: tmux attach -t tslm
mkdir -p runs/jobs
set -o pipefail
NODES=2 NP=4 bash scripts/slurm/test.sbatch 2>&1 | tee "runs/jobs/test-$(date +%Y%m%d-%H%M%S).log"
```

The jobs below are written without the `tee`, for brevity.

The jobs as run on the team's cluster in M5.2–M5.6 (`docs/DECISIONS.md`
has each one's output and the `CLUSTER_ENV` used):

```bash
BUILD_SET=all bash scripts/slurm/build.sbatch                     # once, in the shared checkout
NODES=1 NP=4 bash scripts/slurm/test.sbatch                       # suites, this node (M5.2)
NODES=2 NP=8 MPI_TEST_NP="2 4 8" bash scripts/slurm/test.sbatch   # + multi-rank suites across both nodes (M5.2)
NODES=2 NP=2 TEST_SET=cuda TEST_ATTENTION=causal bash scripts/slurm/test.sbatch      # CUDA suites, causal-tile (T-M5)
NODES=2 NP=2 EQUIV_SET=mpi_cuda EQUIV_ATTENTION=causal bash scripts/slurm/equiv.sbatch   # one rank per node's GPU (T-M5)
NODES=2 NP=8 BENCH_VERSIONS="mpi mpi_cuda mpi_cuda_causal" bash scripts/slurm/bench.sbatch   # the §7 grid (M5.4)
NODES=1 TRAIN_VERSION=cuda_causal TRAIN_CONFIG=configs/small.cfg TRAIN_MINUTES=30 bash scripts/slurm/train.sbatch   # M5.5
```

`equiv.sbatch` ran in M5.3 on one node (np 2, 4) and across both (np 2, 4, 8).
`train.sbatch` runs in M5.5/M5.6 added `TRAIN_ARGS` and, before the launch
timeout followed the run's budget, `LAUNCH_TIMEOUT`; the exact commands are
in the M5.5, T-M4 and M5.6 entries.

Cross-node runs have prerequisites: a shared filesystem at the same path,
matching software, OpenMPI reachable over ssh, the firewall and the network
interface. `scripts/slurm/CLUSTER_INFO.md` §2 lists them, with the checks
for each.

The job header prints the node names: never paste it whole (section 5).

## Local dry run (container, M4.1)

`CLUSTER_ENV` points the jobs at a container copy of `cluster.env`. Outside
Slurm the jobs run with `LAUNCHER=mpirun`, `NP` ranks (default 2), no
`module load`, and the CPU sets (no GPU is visible). The container's
`scripts/slurm/cluster.env.local` is gitignored. It sets:

- `CLUSTER_NAME="container"`;
- `LAUNCHER="mpirun"`, `LAUNCHER_FLAGS=""`;
- `CORES_PER_NODE="4"`, `GPUS_PER_NODE="0"`;
- `DATA_DIR="$PWD/data"`, `RUNS_DIR="runs/slurm-dryrun"`;
- `""` for everything else.

The dry runs of M4.1 (outputs under `runs/`; never recorded as results):

```bash
CLUSTER_ENV=scripts/slurm/cluster.env.local BUILD_SET=cpu JOBS=4 bash scripts/slurm/build.sbatch
CLUSTER_ENV=scripts/slurm/cluster.env.local MPI_TEST_NP=2 bash scripts/slurm/test.sbatch
CLUSTER_ENV=scripts/slurm/cluster.env.local EQUIV_NPS=2 EQUIV_PRESETS=smoke bash scripts/slurm/equiv.sbatch
CLUSTER_ENV=scripts/slurm/cluster.env.local BENCH_WORKLOADS=W-C BENCH_RUNS=1 BENCH_NPS="1 2" BENCH_SCALING=weak bash scripts/slurm/bench.sbatch
CLUSTER_ENV=scripts/slurm/cluster.env.local TRAIN_CONFIG=configs/smoke.cfg TRAIN_MINUTES=0.05 TRAIN_ARGS="--max_steps 100000 --eval_every 1000 --val_batches 4" bash scripts/slurm/train.sbatch
```

Running the last command again resumes the run from its `ckpt_latest.bin`.

On a machine with a GPU (the M2000M, M4.1 verification), the same copy sets
`GPUS_PER_NODE="1"`, `CUDA_ARCH="sm_50"`, `NVCC="nvcc"`,
`NVCC_CCBIN="/opt/gcc-14/bin/g++-14"` and `MPICXX="mpicxx"`, and the CUDA
sets run too. `CUDA_MPI_TEST_NP=2` and `CUDA_EQUIV_NPS=2` put two ranks on
the one GPU (V3 only, D-M13):

```bash
CLUSTER_ENV=scripts/slurm/cluster.env.local BUILD_SET=all JOBS=8 bash scripts/slurm/build.sbatch
CLUSTER_ENV=scripts/slurm/cluster.env.local TEST_SET=all MPI_TEST_NP=2 CUDA_MPI_TEST_NP=2 bash scripts/slurm/test.sbatch
CLUSTER_ENV=scripts/slurm/cluster.env.local EQUIV_SET=all EQUIV_NPS=2 CUDA_EQUIV_NPS=2 EQUIV_PRESETS=smoke bash scripts/slurm/equiv.sbatch
CLUSTER_ENV=scripts/slurm/cluster.env.local BENCH_VERSIONS="serial cuda mpi mpi_cuda" BENCH_WORKLOADS=W-C BENCH_RUNS=1 BENCH_NPS="1 2" BENCH_SCALING=weak bash scripts/slurm/bench.sbatch
CLUSTER_ENV=scripts/slurm/cluster.env.local NP=2 TRAIN_VERSION=mpi_cuda TRAIN_CONFIG=configs/smoke.cfg TRAIN_MINUTES=0.05 TRAIN_ARGS="--max_steps 100000 --eval_every 1000 --val_batches 4" bash scripts/slurm/train.sbatch
```
