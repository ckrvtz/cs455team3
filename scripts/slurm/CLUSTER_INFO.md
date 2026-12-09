# Cluster information (Phase M, M5)

Facts about the team's cluster that matter for operating it, and what each
one means for the jobs in `scripts/slurm/`. It lives here, with the other
cluster specifics (CLAUDE.md §1.7). This file holds public facts
only. The private ones live in gitignored files (CLAUDE.md §1.7, §10):
- host names, addresses and the account name: `scripts/slurm/hostfile` and
  `scripts/slurm/cluster.env`;
- install paths: `scripts/slurm/cluster.env`.

**Status (2026-12-04, M5.1):** every row below was checked by the M5.1
survey (`docs/DECISIONS.md`, "M5.1 cluster survey"), run as the MPI account
in the shared checkout. Cross-node MPI works (`test_mpi_comm` at np 2, one
rank per node). The jobs themselves (M5.2 onward) have not run on the
cluster yet.

## 1. Reported configuration

| Item | Reported | M5.1 check (`survey.sh --hostfile`) | Verified |
|---|---|---|---|
| Nodes | 2 laptops | the hostfile lists 2 nodes; both answer over ssh | yes: both probed; `mpirun ... hostname` answers on both |
| CPU | Intel Core i7-6820HQ on both. Intel's specification: 4 cores, 8 threads, AVX2, no AVX-512 | `lscpu`, cpu flags, per-node probe | yes: 4 cores, 8 threads, avx2 yes, avx512f no, on both. Memory 15 GiB (node a) and 31 GiB (node b) |
| GPU | NVIDIA Quadro M2000M on both (Maxwell, compute capability 5.0 → `CUDA_ARCH=sm_50`, 4 GB) | `nvidia-smi` query on each node | yes: 4096 MiB, driver 580.178.04, compute capability 5.0 on both; no display attached to either GPU |
| OS | Fedora 44 on both | `/etc/os-release` on each node | yes: Fedora 44 Workstation; kernels 7.2.7 (a) and 7.2.5 (b) |
| Network | the two machines on one LAN | interface names, state and link speed; cross-node `mpirun` | yes: one wired link, **100 Mb/s** full duplex on both ends, an accepted limitation. A Cat6 crossover, a straight Cat6 and a Cat5e cable all gave 100 Mb/s. Both NICs advertise 1000baseT, but each sees its partner offer only 10/100: the gigabit pairs fail, most likely at a jack or dock on one laptop. The Cat6 crossover cable connects the nodes for the rest of cluster operation (user, 2026-12-04). Wi-Fi is also up on both, so MPI is pinned to the wired subnet (`btl_tcp_if_include`) |
| Scheduler | none: plain `mpirun` over ssh. Decided 2026-12-05: stay with hostfile mode, no Slurm (DECISIONS) | `sinfo` absent; the jobs run in hostfile mode | yes: no `sinfo`, `squeue` or `srun` |
| Account | a password-less MPI account, the same on both machines, with ssh in both directions | `ssh -o BatchMode=yes` to every node | yes: the same uid and gid on both; password-less ssh in all four directions (host keys added by name in M5.1) |
| Name resolution | identical `/etc/hosts` on both machines | the hostfile's names resolve on both nodes (the cross-node launch) | yes. The machines' own hostnames differ from the `/etc/hosts` names (hostnames cannot contain `_`); the jobs recognise their node by address |
| Software | freely available tooling may be installed where missing | per-node probe: nvcc, g++, OpenMPI, firewalld | yes, after alignment in M5.1: nvcc 12.9.86 and cuBLAS 12.9.2.10 (`cuda-toolkit-12-9` 12.9.2 RPMs) on both; GCC 14 at `/opt/gcc-14/bin/g++-14` on both (14.3.0 on a, 14.3.1 on b); Open MPI 5.0.9 (`openmpi-5.0.9-4.fc44`) on both; firewalld inactive and SELinux enforcing on both |

The Phase B "M2000M machine" is node a, the NFS server.

**Set up in M5.1** (`docs/DECISIONS.md` has the details):
- **Shared directory.** Node a exports one directory over NFS (v4.2), and
  node b mounts it at the same path. It holds the checkout, the data and
  `RUNS_DIR`.
- **Toolkits.** Node b's runfile CUDA 12.9.0 was replaced with node a's
  RPM packages, and `/opt/gcc-14/bin/g++-14` was linked to the GCC 14 RPM
  on node b.
- **PATH.** OpenMPI and nvcc are not on the MPI account's non-interactive
  ssh PATH on node a. `cluster.env` therefore exports the PATH, and
  `LAUNCHER_FLAGS` carries `--prefix` for the remote daemon.

## 2. What this means for running the jobs

### Launching: hostfile mode, no scheduler

The jobs run in hostfile mode, as `scripts/slurm/README.md` section 6
describes. For this cluster:
- `scripts/slurm/hostfile` has two lines, `<host> slots=4`, with the names
  from `/etc/hosts`;
- `NODES` is 1 or 2, and either laptop can start a job.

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
   - **That flag alone is not enough when OpenMPI is built with libfabric
     or UCX** (Fedora's Open MPI 5.0.9 is). Its default PML there is `cm`,
     which hands the traffic to libfabric (`ofi`). libfabric picks its own
     interface and ignores `btl_tcp_if_include`; on this cluster it used
     Wi-Fi (M5.4, DECISIONS). Pin the TCP path as well:
     `--mca pml ob1 --mca btl self,sm,tcp --mca btl_tcp_if_include <CIDR>`.
   - **Check it:** read the interfaces' byte counters
     (`/sys/class/net/<if>/statistics/{tx,rx}_bytes`) before and after a
     cross-node `bench_allreduce`. The bytes must appear on the LAN
     interface. `--mca pml_base_verbose 10` prints which PML was
     selected.
7. **The interconnect.**
   - Every collective crosses the LAN at the measured link speed.
   - The allreduce cost at 2 nodes is part of M5.4's communication analysis
     (`docs/PROFILE_MPI.md`).
   - Bench `machine_id` rows name the geometry (`2n x 4r`) and the cluster
     name.

### Operating practice (laptops, no scheduler)

- **One job at a time across both laptops.** Without a scheduler, nothing
  stops two jobs from sharing cores, GPUs or the LAN. A second job slows
  the first, and in `bench.sbatch` it corrupts the timings. Before
  starting a job, check that nothing is running on either laptop
  (`pgrep -a mpirun`, `nvidia-smi`).
- **Long jobs in `tmux`.** Install `tmux` on both laptops if it is missing,
  and start jobs inside it (`scripts/slurm/README.md` section 6).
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
