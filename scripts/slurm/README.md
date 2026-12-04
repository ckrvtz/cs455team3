# scripts/slurm: cluster jobs (Phase M)

Job scripts for the cluster session (ROADMAP_MPI.md §4.7, M4.1; used in M5).
Everything cluster-specific lives in `cluster.env`. A new cluster changes that
file, not the jobs.

**Status:** written and dry-run in the development container only, through
`LAUNCHER=mpirun` (see "Local dry run" below). NOT RUN ON THE CLUSTER.

| File | What it does |
|---|---|
| `cluster.env.example` | Template of every cluster parameter. Copy it to `cluster.env` (gitignored) and fill it in. |
| `survey.sh` | Read-only survey of the cluster (M0.5, M5.1); it fills `cluster.env`. |
| `common.sh` | Sourced by every job. It loads `cluster.env` (refusing `__FILL_ME__`), runs `module load`, prints the job header (date, commit, host, Slurm geometry, CPU, compilers, OpenMPI, nvcc, GPUs), and launches ranks with a timeout (`launch`). |
| `build.sbatch` | Clean release builds (`BUILD_SET=cpu`, `cuda`, `all` or `auto`): serial, `COMM=mpi`, `COMM=mpi REAL=double`, `BACKEND=cuda`, `BACKEND=cuda COMM=mpi`, `BACKEND=cuda COMM=mpi REAL=double`. Any compiler warning fails the build. |
| `test.sbatch` | `make test`, `make COMM=mpi test`, `make COMM=mpi REAL=double test`, and `make COMM=mpi test-mpi` (ranks packed on one node, then spread across nodes when the job has two or more). The CUDA variants run at one rank per GPU (`TEST_SET`). |
| `equiv.sbatch` | `make equiv EQUIV_B=mpi` at np 2, 4, 8 and `EQUIV_B=mpi_cuda` at np = GPUs (`EQUIV_SET`). Each report is kept as `runs/equiv-<B>/report_np<np>_<nodes>n.txt`. |
| `bench.sbatch` | The ROADMAP_MPI.md §7 grid, on exclusive nodes. For each version, workload, world size and scaling mode it runs `scripts/bench.sh` with `BIN`, `VERSION`, `NP`, `SCALING`, `TAG`, `MACHINE_ID` and `LAUNCH` set, then runs `bench_allreduce`. |
| `train.sbatch` | A resumable training run. `max_minutes` is the job's time left minus a margin. It resumes from `ckpt_latest.bin`, is `--requeue` friendly, and runs one rank per core (CPU) or per GPU (CUDA). |

Each job's header comment lists its variables. Set them in the environment
before `sbatch` (it exports the environment by default) or with
`--export=ALL,VAR=value`.

## 1. Fill `cluster.env`

```bash
bash scripts/slurm/survey.sh            # on a login node; read-only
cp scripts/slurm/cluster.env.example scripts/slurm/cluster.env
```

Fill every value from the survey. Use `""` for a value that is genuinely
empty. `common.sh` refuses to run while any value still holds `__FILL_ME__`
or a parameter is missing.

- `CLUSTER_NAME` is a public label: letters, digits, `.`, `_` and `-` only. It becomes the bench `TAG` and the start of `machine_id`.
- `LAUNCHER` is `srun` or `mpirun`, whichever the survey's launcher test found working. `LAUNCHER_FLAGS` holds that launcher's flags:
  - for srun, for example `--mpi=pmix --cpu-bind=cores`;
  - for mpirun, for example `--bind-to core`.
- `make test-mpi` and `make equiv` always use OpenMPI's `mpirun`. With `LAUNCHER=srun`, `LAUNCHER_FLAGS` does not reach them.
- `DATA_DIR` holds `train.bin` and `val.bin`, readable from every node. `SCRATCH_LOCAL` (optional) is node-local scratch that the jobs copy them to first.
- `scripts/bench.sh` and `make equiv` (preset `small`) also read `data/`. Link it once: `ln -s "$DATA_DIR" data` (`data/` is gitignored).
- `RUNS_DIR` is where `train.sbatch` writes runs. It must be on a filesystem shared by the nodes.

`cluster.env` holds the account and may hold user or host names, so it is
gitignored and never committed (CLAUDE.md §1.7).

## 2. Submit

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

## 3. Where output lands

| Output | Where |
|---|---|
| Job log: header, every command (`$ ...`), summaries | `slurm-<job name>-<job id>.out` in the submit directory (`train.sbatch` appends across requeues). |
| Build logs | `build/build-<mode>-<backend>-<comm>-<real>.log`. |
| Binaries | `bin/`, `bin/mpi-float/`, `bin/mpi-double/`, `bin/cuda-float/`, `bin/mpi-cuda-float/`, `bin/mpi-cuda-double/`. |
| Multi-rank test logs (expected failures) | `build/<tag>/tests/tmp/*.log`. |
| Equivalence reports | `runs/equiv-mpi/report_np<np>_<nodes>n.txt`, `runs/equiv-mpi_cuda/...`. |
| Bench CSVs | `bench/<version>_<CLUSTER_NAME>_<workload>[_np<N>_<scaling>].csv` and `bench/allreduce_<version>_<CLUSTER_NAME>.csv`. |
| Training runs | `RUNS_DIR/<RUN_NAME>/` (`log.csv`, `manifest.txt`, `ckpt_*.bin`). |

## 4. What to copy back

Copy back only public facts. Leave out account names, user names and host
names; the job header prints host names, so do not paste it whole.

- **`docs/DECISIONS.md`** (M5.2/M5.3 entries):
  - from each job header: commit, `cluster:`, `slurm:` geometry (nodes × tasks), CPU, g++/mpicxx/OpenMPI/nvcc versions, GPU name, driver, compute capability;
  - the summary lines (`== [<tag>] N passed, M failed`, `== build.sbatch: ...`, `== test.sbatch: ...`);
  - the equivalence tables from `report_np*.txt`.
- **Bench CSVs:** commit `bench/*_<CLUSTER_NAME>_*.csv` as written (ROADMAP §12: never edit rows). `docs/PROFILE_MPI.md` and `scripts/speedup.sh` read them (M5.4).
- **Training runs:** `log.csv` and `manifest.txt` of each run for `docs/RUNS.md` (M4.2, M5.5, M5.6). Copy checkpoints back only to generate samples; never commit them.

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
