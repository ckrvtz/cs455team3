# Cluster information (Phase M, M5)

Facts about the team's cluster that matter for operating it, and what each
one means for the jobs in `scripts/slurm/`. It lives here, with the other
cluster specifics (CLAUDE.md §1.7). This file holds public facts
only. The private ones live in gitignored files (CLAUDE.md §1.7, §10):
- host names, addresses and the account name: `scripts/slurm/hostfile` and
  `scripts/slurm/cluster.env`;
- install paths: `scripts/slurm/cluster.env`.

**Status (2026-12-05):** reported by the user. Nothing here has been
verified yet. The M5.1 survey checks each fact, and every row then gets its
evidence (the DECISIONS entry with the survey output) or a correction.
NOT RUN ON THE CLUSTER.

## 1. Reported configuration

| Item | Reported | M5.1 check (`survey.sh --hostfile`) | Verified |
|---|---|---|---|
| Nodes | 2 laptops | the hostfile lists 2 nodes; both answer over ssh | pending |
| CPU | Intel Core i7-6820HQ on both. Intel's specification: 4 cores, 8 threads, AVX2, no AVX-512 | `lscpu`, cpu flags, per-node probe | pending |
| GPU | NVIDIA Quadro M2000M on both (Maxwell, compute capability 5.0 → `CUDA_ARCH=sm_50`, 4 GB) | `nvidia-smi` query on each node | pending |
| OS | Fedora 44 on both | `/etc/os-release` on each node | pending |
| Network | the two machines on one LAN | interface names, state and link speed; cross-node `mpirun` | pending |
| Scheduler | none: plain `mpirun` over ssh. Decided 2026-12-05: stay with hostfile mode, no Slurm (DECISIONS) | `sinfo` absent; the jobs run in hostfile mode | pending |
| Account | a password-less MPI account, the same on both machines, with ssh in both directions | `ssh -o BatchMode=yes` to every node | pending |
| Name resolution | identical `/etc/hosts` on both machines | the hostfile's names resolve on both nodes (the cross-node launch) | pending |
| Software | freely available tooling may be installed where missing | per-node probe: nvcc, g++, OpenMPI, firewalld | pending |

The Phase B "M2000M machine" has the same CPU and GPU. It recorded driver
580.178.04, nvcc 12.9.86, Open MPI 5.0.9, and a separate GCC 14 for nvcc's
host compiler (CLAUDE.md §3, `NVCC_CCBIN`). Whether it is one of the two
nodes is not known yet. The survey shows each node's versions.

## 2. What this means for running the jobs

### Launching: hostfile mode, no scheduler

- **Hostfile mode.** `cluster.env` sets `LAUNCHER="mpirun"` and
  `HOSTFILE="scripts/slurm/hostfile"`. The hostfile is an OpenMPI hostfile
  with one line per node, `<host> slots=4`, using the names in `/etc/hosts`.
  `PARTITION_CPU`, `PARTITION_GPU`, `ACCOUNT`, `QOS` and `GPU_GRES` are `""`.
- **Running a job.** Run the jobs with `bash`, not `sbatch`, on either node
  (`scripts/slurm/README.md`, "Cluster without Slurm"):
  - `NODES` (1 or 2) and `NP` choose the geometry;
  - the node you run on hosts rank 0 and the run files;
  - `common.sh` writes a per-job hostfile with this node first.
- **Time limits.** There is no job time limit. `train.sbatch` takes
  `JOB_MINUTES` (or `TRAIN_MINUTES`), and every launch gets a timeout
  (`LAUNCH_TIMEOUT`, default 3600 s).
- **Oversubscription.** Hostfile mode never adds `--oversubscribe`, so a
  launch that asks for more ranks than slots fails instead of running
  oversubscribed.

### Ranks and geometry

| Build | Ranks per node | Largest world | Notes |
|---|---|---|---|
| serial + MPI | 4 (one per physical core, not per hyper-thread) | 8 (2 × 4) | the T-M3 default world sizes {1, 2, 4, 8} fit |
| CUDA + MPI | 1 (one per GPU, D-M13) | 2 (2 × 1) | `dev_init(comm_local_rank())` is 0 on each node |

- **GPU memory.** The 4 GB GPU limits the presets and batch sizes that fit
  (the HANDOFF memory table). This is the same limit as Phase B.
- **CUDA toolkit.** The cluster GPUs are sm_50, so the CUDA rules of D-B1
  apply unchanged:
  - nvcc 12.9 (a CUDA 13 toolkit cannot target sm_50);
  - a host compiler nvcc 12.9 accepts (GCC ≤ 14) through `NVCC_CCBIN`;
  - TF32 does not exist on Maxwell, so the D-M14 TF32 check is trivially
    met.
- **`-march=native`.** The two CPUs are the same model, so a binary built
  on one node runs on the other.

### Requirements for cross-node runs

Each of these is checked by the survey, and each blocks a cross-node run
until it holds.

1. **The same paths on both nodes.** mpirun starts every rank with the same
   program path and working directory, so the checkout, `bin/`, the data and
   `RUNS_DIR` must exist at the same path on both nodes.
2. **A shared filesystem for the working directory.** Several things depend
   on it:
   - the multi-rank tests: rank 0 writes files that the other ranks read
     (`TSLM_TEST_TMPDIR`);
   - resume: every rank reads the same checkpoint;
   - `RUNS_DIR` must be shared (`scripts/slurm/README.md`).

   Copying the checkout to the second node with `rsync` is not enough for
   these.

   Recommended: export the checkout's parent directory from one node over
   NFS and mount it at the same path on the other. The survey's probe-file
   check shows whether the working directory is shared.

   Data can instead be staged to each node's local disk with
   `SCRATCH_LOCAL`, if NFS reads turn out slow.
3. **Matching software.** Both nodes need the same versions of:
   - the NVIDIA driver;
   - CUDA 12.9 and GCC 14 at the same paths (`NVCC`, `NVCC_CCBIN`);
   - OpenMPI (the same version on both nodes; mixed versions do not
     interoperate).
4. **OpenMPI on the non-interactive ssh PATH.** Fedora installs OpenMPI
   outside the default PATH (behind an environment module). The `mpirun`
   on one node starts its daemon on the other node over a non-interactive
   ssh, which loads no module. The survey's per-node probe shows whether
   the daemon is found. If it is not, either:
   - add OpenMPI's `--prefix <install dir>` to `LAUNCHER_FLAGS`; or
   - set the PATH in the MPI account's `~/.bashrc` on both nodes.
5. **Firewall.**
   - Fedora runs firewalld by default. OpenMPI's TCP transport and daemon
     use ports chosen at run time, so a default zone can stall or refuse
     cross-node launches.
   - Either put the LAN interface in a zone that allows the other node,
     or pin OpenMPI's port ranges and open them.
   - The survey records the firewalld state and the active zones on each
     node.
6. **The network interface.**
   - OpenMPI uses every interface that is up. A Wi-Fi link alongside
     Ethernet, or a virtual bridge (libvirt, containers), can slow or hang
     a cross-node run.
   - If the survey shows more than one interface up, keep MPI on the LAN
     link: add `--mca btl_tcp_if_include <interface or CIDR>` to
     `LAUNCHER_FLAGS` (and `SURVEY_MPIRUN_FLAGS` for the survey).
7. **The interconnect.**
   - Every collective crosses the LAN at the measured link speed.
   - The allreduce cost at 2 nodes is part of M5.4's communication analysis
     (`docs/PROFILE_MPI.md`).
   - Bench `machine_id` rows name the geometry (`2n x 4r`) and the cluster
     name.

### Laptop-specific practice for measurements

- **Power and sleep.** Keep both machines on AC power, with the same power
  profile and suspend on lid close disabled for the whole run. A node that
  sleeps kills the job; the launch timeout ends it.
- **Thermals.** Laptops throttle under sustained load. Run the §12 warm-up
  and the ≥ 3 timed runs as specified, close other applications, and read
  the per-run spread in the bench CSVs before trusting a median.
- **Display GPU.** If an M2000M also drives the display, desktop use takes
  GPU time and memory. Note it in DECISIONS if the survey shows a display
  attached to a node's GPU.
- **Clocks.** Keep NTP enabled on both nodes. The survey prints each
  remote node's clock offset. Clock skew affects log timestamps only: the
  time budget is decided on rank 0's clock (D-M7).

## 3. Running the survey (M5.1)

On one node, as the MPI account, in the shared checkout:

```bash
cp scripts/slurm/cluster.env.example scripts/slurm/cluster.env
printf '%s slots=4\n' <node-a> <node-b> > scripts/slurm/hostfile
make COMM=mpi && make COMM=mpi test-mpi
mkdir -p runs
bash scripts/slurm/survey.sh --hostfile scripts/slurm/hostfile > runs/survey.txt
bash scripts/slurm/survey.sh --hostfile scripts/slurm/hostfile --private > runs/survey_private.txt
```

- In the hostfile, `<node-a>` and `<node-b>` are the names from
  `/etc/hosts`.
- `make COMM=mpi test-mpi` builds the survey's `test_mpi_comm` and runs the
  multi-rank suite on this node.
- Load the OpenMPI module first if `mpirun` is not on the PATH.
  `SURVEY_MPIRUN_FLAGS` passes `--prefix` or `--mca` flags while
  `cluster.env` is not filled yet.
- `runs/survey.txt` (gitignored) is the public report for the DECISIONS entry. Review it
  before pasting.
- `runs/survey_private.txt` holds the node names, for `cluster.env` only. Never
  commit it.
- Then fill `cluster.env` from the two reports, and update section 1 above
  with the evidence.
