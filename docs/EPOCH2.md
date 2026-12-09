# Second-epoch restarts on the cluster (M5.6 follow-up)

How to continue a finished one-epoch run for a second epoch on one
M2000M (`cuda_causal`, one GPU, `m2000m-2n`), with a restart learning rate
chosen by a short sweep. Written for `large` (done first, 2026-12-07) and to
be repeated unchanged for `small` and `base`, and for a partial second epoch
of `huge` (§8). No code changes are involved;
everything uses existing trainer flags and `scripts/slurm/train.sbatch`.

Private values are never written here: `<RUNS_DIR>` is the cluster's run
directory (`RUNS_DIR` in `$CLUSTER_ENV`), node a / node b are the cluster
nodes, and every command runs as the cluster account in the shared checkout,
with `CLUSTER_ENV` set to the bench environment file (DECISIONS, M5.4).

## 1. Why it works, and the one catch

- **Data:** the loader rolls into epoch 2 by itself, with a new permutation
  (RNG stream 100 + epoch, ROADMAP §7.4). Resuming across an epoch boundary
  is bit-exact (`test_checkpoint`); the permutation has known-answer tests
  (`test_dataset`).
- **Resume checks:** seed, T and global batch must equal the checkpoint's,
  and the data hashes must match (checkpoints from before the data hashes
  resume with a warning only).
- **The catch: the lr schedule.** `lr_at` depends only on `lr`,
  `warmup_steps`, `max_steps` and `min_lr_frac`. Raising `max_steps` to
  2 × E1 alone (E1 = steps of epoch 1) puts the lr at step E1 + 1 back to
  about 55% of the old peak. Instead pass
  `--warmup_steps E1 --max_steps 2·E1 --lr <restart peak>`: epoch 2 is then
  a fresh cosine from the restart peak (no warmup ramp; the lr jumps from
  the old floor) down to `min_lr_frac` (0.1) × the restart peak.
  The epoch-2 manifest therefore shows `warmup_steps=E1`; say so wherever
  the run is recorded.
- **Expected lr values** for restart peak p: p at step E1 + 1,
  0.55 p at step 1.5 E1, 0.1 p at step 2 E1.

## 2. Per-preset values (one epoch = 56,620 steps at gB 32)

| Preset | Epoch-1 run (where) | Epoch-1 peak / floor lr | Sweep candidates | Control lr | `ckpt_every` | Epoch time | Sweep time (4 × 2,000 steps) |
|---|---|---|---|---|---|---|---|
| `large` | `cl_full_large_cuda_causal_np1` (`<RUNS_DIR>`) | 5e-4 / 5e-5 | 7.5e-5, 1.5e-4, 3e-4 | 5e-5 | 988 | 14.4 h (measured) | ≈ 2.1 h |
| `base` | `cuda_base_full` (B6.5, node a's local `runs/`, cuBLAS attention) | 6e-4 / 6e-5 | 9e-5, 1.8e-4, 3.6e-4 | 6e-5 | 2234 | ≈ 6.4 h | ≈ 1 h |
| `small` | `cuda_small_full` (B6.5, node a's local `runs/`, cuBLAS attention) | 1e-3 / 1e-4 | 1.5e-4, 3e-4, 6e-4 | 1e-4 | 5773 | ≈ 2.5 h | ≈ 0.4 h |
| `huge` (gB 24, `EP2_ARGS="--batch_size 24"`; E1 = 75,493) | `cl_full_huge_cuda_causal_np1` (`<RUNS_DIR>`) | 4e-4 / 4e-5 | 6e-5, 1.2e-4, 2.4e-4 | 4e-5 | 688 | ≈ 29.5 h (partial: §8) | ≈ 3.2 h |

- Every preset's epoch 1 is 56,620 steps except `huge` (75,493 at gB 24).
  Use the epoch-1 run's own batch: `huge` needs `EP2_ARGS="--batch_size 24"`
  in the environment of both scripts and `--batch_size 24` in the launch
  `TRAIN_ARGS`, or the resume check rejects the global batch (and B 32
  does not fit the GPU).
- Candidates are 0.15×, 0.3× and 0.6× the epoch-1 peak; the control stays at
  the epoch-1 floor (no restart).
- `ckpt_every` = floor(15 × 60,000 / bench ms) as in RUNS.md §4 (bench:
  155.9, 402.8, 910.8 ms; `bench/cuda_causal_m2000m-2n_{W-A,W-B,large}.csv`).
- Epoch times: 56,620 × bench ms × 1.015 (validation and checkpoints, as
  measured on the B6.5 runs); `large` is its measured wall time.
- `small`/`base` epoch 1 ran with cuBLAS attention on node a outside the
  cluster setup; epoch 2 uses the causal build like every cluster GPU run
  (T-M5). The parameter layout is the same, so the checkpoint loads as is.

## 3. Staging (`small` and `base` only)

Their checkpoints live in node a's local repo, which the cluster account
cannot read. Copy them into `<RUNS_DIR>` through the cluster account, from
the local repo:

```bash
for r in cuda_small_full cuda_base_full; do
  ssh <cluster account>@<node a> "mkdir -p <RUNS_DIR>/$r"
  for f in log.csv ckpt_56620.bin; do
    ssh <cluster account>@<node a> "cat > <RUNS_DIR>/$r/$f" < runs/$r/$f
  done
  sha256sum runs/$r/ckpt_56620.bin; ssh <cluster account>@<node a> "sha256sum <RUNS_DIR>/$r/ckpt_56620.bin"
done
```

The hashes must match. Their data is the same files as the cluster's
(`train_bin_fnv1a64=8c13bedf6e94cb38`, `val_bin_fnv1a64=4491c5cd732d6706`
in both `data/meta.txt`, checked 2026-12-07); the trainer's warning that the
checkpoint "does not record its train and val data" is expected.

## 4. Pre-flight (about 3 min)

`runs/jobs/ep2_preflight.sh` (Appendix A) copies the epoch-1 `log.csv`
and `ckpt_<E1>.bin` (as `ckpt_latest.bin`) into a scratch run
`cl_ep2pre_<preset>_cuda_causal_np1`, then runs `train.sbatch` twice with a
30-second budget and `--log_every 1 --eval_every 20 --ckpt_every 20`, the
second time resuming from the first trial's checkpoint.

```bash
CLUSTER_ENV=<bench env> runs/jobs/ep2_preflight.sh <preset> <epoch-1 run> <restart peak> 56620 113240
```

Pass when all of these hold:
1. The source checkpoint header reads step 56,620, loader epoch 0, loader
   step 56,620.
2. Trial 1: `resuming ... (log.csv at step 56620)`, exit 0, stopped on its
   time budget; its checkpoint reads loader epoch **1**, loader step = steps
   run, tokens = 463,831,040 + 8,192 × steps run.
3. Trial 2 resumes at trial 1's last step and continues the same counters.
4. `log.csv`: lr at step 56,621 equals the restart peak; no break in steps
   (the "not strictly increasing" count is 0); tokens continue.
5. No error lines.

Then delete the scratch run directory.

**`large`, 2026-12-07, peak 1.5e-4 (node a): passed.** Trial 1 stopped at
56,645 (epoch 1, step 25; 464,035,840 tokens), trial 2 at 56,669 (epoch 1,
step 49; 464,232,448 tokens); lr 1.5e-4 at step 56,621; 0 out-of-order
steps. Val went 1.4787 (end of epoch 1) → 1.4972 (step 56,640) → 1.5062
(step 56,669): the expected bump after the lr tripled.

## 5. Restart-lr sweep

`runs/jobs/ep2_sweep.sh` (Appendix B) runs, one after the other, the
control and each candidate. Every run resumes the epoch-1 checkpoint in its
own directory (`cl_ep2sweep_<preset>_cuda_causal_np1_{ctl,lr<lr>}`) and runs
a complete 2,000-step schedule: `--warmup_steps E1 --max_steps E1+2000
--lr <lr>` (cosine to 0.1 × lr), the control `--lr <floor> --min_lr_frac 1`
(constant). `--eval_every 250 --ckpt_every 0`; the final checkpoint of each
is deleted.

```bash
tmux new-session -d -s ep2s "CLUSTER_ENV=<bench env> runs/jobs/ep2_sweep.sh <preset> <epoch-1 run> 56620 2000 <control lr> <cand 1> <cand 2> <cand 3> > runs/jobs/ep2sweep-<preset>-<time>.log 2>&1 < /dev/null"
```

**Choosing the peak:**
- Compare the runs' val loss at step E1 + 2,000 (all annealed), plus the
  curve shape (size of the bump, recovery).
- The val set is 20 fixed batches; at the end of `large`'s epoch 1 it moved
  by about 0.0003 over 500 steps, so differences of 0.005 or more are real.
- **A short sweep favors a lower peak than the full epoch would** (measured
  on `large`, §5.1): the restart bump costs a large share of a 2,000-step
  run but little of a full epoch. The sweep's winner is therefore a lower
  bound. Rule: if the lowest candidate wins, take the geometric middle
  between it and the next candidate up; if a middle candidate wins, take the
  geometric middle between it and the one above. If the control wins, a
  restart is not worth it at this horizon; report that before launching.
- Record the sweep (table of val at each eval) in DECISIONS, and ask before
  launching the full epoch.

### 5.1 `large`, 2026-12-07 (node a, 18:06–20:12)

Val loss, epoch 1 ended at 1.4787:

| Run | Worst val (bump) | Val at 58,620 | Change |
|---|---|---|---|
| control 5e-5 constant | — | 1.4794 | +0.0007 |
| 7.5e-5 | 1.4863 | **1.4658** | −0.0129 |
| 1.5e-4 | 1.5165 | 1.4739 | −0.0048 |
| 3e-4 | 1.5788 | 1.4913 | +0.0126 |

The lowest candidate won, but 1.5e-4 was still falling faster at the end
(−0.0008 over the last 120 steps, against −0.0003). **Chosen: 1e-4**
(≈ the geometric middle of 7.5e-5 and 1.5e-4; user, 2026-12-07).

### 5.2 `huge`, 2026-12-08 (node b, 07:37–10:43)

Run unattended after epoch 1 (pre-flight at 1.2e-4 passed first),
`EP2_ARGS="--batch_size 24"`, about 46.5 min per run. Val on the first 480
val chunks (gB 24); epoch 1 ended at 1.3598:

| Run | Worst val (bump) | Val at 77,493 | Change | Last 243 steps |
|---|---|---|---|---|
| control 4e-5 constant | — | 1.3579 | −0.0019 | +0.0006 |
| 6e-5 | 1.3671 | **1.3457** | −0.0141 | −0.0014 |
| 1.2e-4 | 1.3989 | 1.3537 | −0.0061 | −0.0029 |
| 2.4e-4 | 1.4672 | 1.3724 | +0.0126 | −0.0059 |

Same pattern as `large`: the lowest candidate won, and the higher peaks were
still falling faster at the end. **Recommended: 8.5e-5** (the geometric
middle of 6e-5 and 1.2e-4, §5 rule), pending the user's confirmation.

### 5.3 `base`, 2026-12-08 (node b, 11:35–12:32)

Pre-flight at 1.8e-4 passed first (unattended chain, `runs/jobs/ep2_chain.sh`),
about 14 min per run. Epoch 1 ended at 1.6451:

| Run | Worst val (bump) | Val at 58,620 | Change | Last 370 steps |
|---|---|---|---|---|
| control 6e-5 constant | — | 1.6462 | +0.0011 | +0.0014 |
| 9e-5 | 1.6547 | **1.6302** | −0.0149 | −0.0028 |
| 1.8e-4 | 1.6862 | 1.6378 | −0.0073 | −0.0054 |
| 3.6e-4 | 1.7506 | 1.6533 | +0.0082 | −0.0107 |

Third preset with the same pattern: the lowest candidate won, and the
higher peaks were still falling faster. **Recommended: 1.27e-4** (the
geometric middle of 9e-5 and 1.8e-4, §5 rule), pending the user.

### 5.4 `small`, 2026-12-08 (node b, 20:24–20:46)

Pre-flight at 3e-4 passed first (`runs/jobs/ep2_chain.sh`), about 5.5 min
per run. Epoch 1 ended at 2.0375:

| Run | Worst val (bump) | Val at 58,620 | Change | Last 370 steps |
|---|---|---|---|---|
| control 1e-4 constant | 2.0389 | 2.0384 | +0.0009 | +0.0022 |
| 1.5e-4 | 2.0502 | **2.0185** | −0.0190 | −0.0025 |
| 3e-4 | 2.0861 | 2.0239 | −0.0136 | −0.0060 |
| 6e-4 | 2.1626 | 2.0360 | −0.0015 | −0.0122 |

Fourth preset with the same pattern. **Recommended: 2.12e-4** (the
geometric middle of 1.5e-4 and 3e-4, §5 rule), pending the user.

## 6. The second epoch

Set up the run directory so `train.sbatch` resumes it by itself (any later
interruption is the same command again):

```bash
. <bench env>   # for RUNS_DIR
D=$RUNS_DIR/cl_ep2_<preset>_cuda_causal_np1; mkdir -p $D
cp $RUNS_DIR/<epoch-1 run>/log.csv $D/
cp $RUNS_DIR/<epoch-1 run>/ckpt_56620.bin $D/ckpt_latest.bin
cmp $RUNS_DIR/<epoch-1 run>/ckpt_56620.bin $D/ckpt_latest.bin
```

Launch (node a for `large`; node b for `small`/`base` once `huge` is done):

```bash
T=$(date +%Y%m%d-%H%M%S); L=runs/jobs/ep2-<preset>-$T.log
tmux new-session -d -s ep2<p> "CLUSTER_ENV=<bench env> NODES=1 TRAIN_VERSION=cuda_causal TRAIN_CONFIG=configs/<preset>.cfg RUN_NAME=cl_ep2_<preset>_cuda_causal_np1 TRAIN_MINUTES=<min> LAUNCH_TIMEOUT=<s> TRAIN_ARGS=\"--lr <peak> --warmup_steps 56620 --max_steps 113240 --log_every 50 --eval_every 500 --ckpt_every <ckpt_every>\" bash scripts/slurm/train.sbatch > $L 2>&1 < /dev/null; echo \"### exit \$? \$(date +%T)\" >> $L"
```

| Preset | `TRAIN_MINUTES` | `LAUNCH_TIMEOUT` |
|---|---|---|
| `large` | 1000 | 61200 |
| `base` | 450 | 28200 |
| `small` | 180 | 12000 |

- `TRAIN_MINUTES` is about 1.15 × the epoch time; `LAUNCH_TIMEOUT` =
  (`TRAIN_MINUTES` + 10 + 10) × 60. Set it explicitly: the shared checkout's
  `train.sbatch` (`7de348d`, kept until `huge` finishes) falls back to 3600 s
  outside Slurm.
- **Check after a minute:** `resuming ... (log.csv at step 56620)`; lr at
  step 56,650 ≈ the peak; `nvidia-smi` as in epoch 1 (`large` 3,372 MiB);
  `timeout -k ... <LAUNCH_TIMEOUT>` in `ps`.
- **Check at step 84,930:** lr ≈ 0.55 × peak.
- Checkpoints: about 10 GB for `large`, under 2 GB for `small`/`base`.

## 7. After it finishes

- `log.csv` holds both epochs (rows 1–113,240). Copy `log.csv` and
  `manifest.txt` to `docs/runs/cl_ep2_<preset>_cuda_causal_np1/`, replacing
  the manifest's `out_dir` with `<RUNS_DIR>`; plot `curves.svg`
  (`dev_only/plot_log.py`).
- Samples: `bin/cuda-causal-float/eval --ckpt <RUNS_DIR>/cl_ep2_<preset>_cuda_causal_np1/ckpt_113240.bin`
  (same prompts and settings as B6.5), with the `# checkpoint:` path
  redacted to `<RUNS_DIR>`. Milestone for scoring:
  `cuda_causal@m2000m_2n-<preset>-ep2-step113240`.
- RUNS.md: one row per preset (epoch-1 val, epoch-2 val, gain, wall time,
  restart peak, `warmup_steps=56620` noted); DECISIONS: the entry with the
  sweep, the commands and the result. Grep every committed file for private
  names before committing.

## 8. A partial second epoch (any length K)

The restart works for any length: `--warmup_steps E1 --max_steps E1+K
--lr <peak>` runs a complete cosine in K steps. Used when a full epoch does
not fit before a deadline (`huge`, 2026-12-08).
- **Size K so the schedule finishes,** not the time budget: if the budget
  stops the run first, the lr never decays and most of the gain is lost.
  K = floor(0.9 × available seconds / measured s per step, including
  validation and checkpoints). `TRAIN_MINUTES` is only the safety stop: the
  minutes to the hard end; `LAUNCH_TIMEOUT` = (`TRAIN_MINUTES` + 20) × 60.
- **Pre-flight:** as §4 with `<max_steps>` = E1 + K.
- **Sweep:** as §5 (K = 2,000 is a short schedule either way).
- **Expected lr:** p at E1 + 1, 0.55 p at E1 + K/2, 0.1 p at E1 + K.
- Record it as "epoch 1 + K/E1 of epoch 2".

## Appendix A: `runs/jobs/ep2_preflight.sh`

```bash
#!/usr/bin/env bash
# Pre-flight for a second-epoch restart (docs/EPOCH2.md §4). Args: <preset> <src run> <peak lr> <warmup=epoch-1 steps> <max_steps=2x>
# EP2_ARGS: extra trainer flags for every trial (huge: "--batch_size 24")
set -euo pipefail
P=$1 SRC_RUN=$2 LR=$3 E1=$4 MAX=$5
cd "$(dirname "$0")/../.."
RUNS_DIR=$(. "$CLUSTER_ENV" >/dev/null 2>&1; echo "$RUNS_DIR")
SRC=$RUNS_DIR/$SRC_RUN; NAME=cl_ep2pre_${P}_cuda_causal_np1; D=$RUNS_DIR/$NAME
hdr() { od -A n -w32 -t u8 -j 40 -N 32 "$1" | awk '{printf "step %s tokens %s loader.epoch %s loader.step %s\n",$1,$2,$3,$4}'; }
echo "## source checkpoint"; hdr "$SRC/ckpt_$E1.bin"
rm -rf "$D"; mkdir -p "$D"; cp "$SRC/log.csv" "$D/log.csv"; cp "$SRC/ckpt_$E1.bin" "$D/ckpt_latest.bin"
cmp "$SRC/ckpt_$E1.bin" "$D/ckpt_latest.bin" && echo "copied, byte-identical"
for trial in 1 2; do
  echo "## trial $trial"
  NODES=1 TRAIN_VERSION=cuda_causal TRAIN_CONFIG=configs/$P.cfg RUN_NAME=$NAME TRAIN_MINUTES=0.5 LAUNCH_TIMEOUT=900 \
    TRAIN_ARGS="${EP2_ARGS:-} --lr $LR --warmup_steps $E1 --max_steps $MAX --log_every 1 --eval_every 20 --ckpt_every 20" \
    bash scripts/slurm/train.sbatch 2>&1 | grep -aE "^== |resumed from|allow_data|warn|rror|time budget|done:" | sed -E 's#/srv/[^ ]*#<path>#g; s/^\[1,0\]<stdout>: //'
  echo "exit ${PIPESTATUS[0]}"; hdr "$D/ckpt_latest.bin"
done
echo "## log.csv around the restart (step,tokens,train_loss,val_loss,lr)"
awk -F, -v e="$E1" '$1>=e-1 && $1<=e+3 {print $1,$2,$3,$4,$6}' "$D/log.csv"
echo "## epoch-2 rows: $(awk -F, -v e="$E1" '$1>e' "$D/log.csv" | wc -l), last: $(tail -1 "$D/log.csv" | cut -d, -f1,2,3,6)"
echo "## steps not strictly increasing: $(awk -F, 'NR>1 {if ($1<=p) n++; p=$1} END {print n+0}' "$D/log.csv")"
echo "## val rows in epoch 2:"; awk -F, -v e="$E1" '$1>e && $4!="" {print $1,$4,$6}' "$D/log.csv"
```

## Appendix B: `runs/jobs/ep2_sweep.sh`

```bash
#!/usr/bin/env bash
# Restart-lr sweep for a second epoch (docs/EPOCH2.md §5). Args: <preset> <src run> <epoch-1 steps> <K steps> <old floor lr> <lr>...
# Each run resumes the epoch-1 checkpoint and runs a complete K-step cosine from <lr> to 0.1 x <lr>;
# the control stays at the old floor lr (min_lr_frac 1).
# EP2_ARGS: extra trainer flags for every run (huge: "--batch_size 24")
set -uo pipefail
P=$1 SRC_RUN=$2 E1=$3 K=$4 FLOOR=$5; shift 5
cd "$(dirname "$0")/../.."
RUNS_DIR=$(. "$CLUSTER_ENV" >/dev/null 2>&1; echo "$RUNS_DIR")
SRC=$RUNS_DIR/$SRC_RUN
for lr in ctl "$@"; do
  NAME=cl_ep2sweep_${P}_cuda_causal_np1_$([ "$lr" = ctl ] && echo ctl || echo "lr$lr"); D=$RUNS_DIR/$NAME
  rm -rf "$D"; mkdir -p "$D"; cp "$SRC/log.csv" "$D/log.csv"; cp "$SRC/ckpt_$E1.bin" "$D/ckpt_latest.bin"
  if [ "$lr" = ctl ]; then a="--lr $FLOOR --min_lr_frac 1"; else a="--lr $lr"; fi
  echo "#### $NAME start $(date +%T)"
  NODES=1 TRAIN_VERSION=cuda_causal TRAIN_CONFIG=configs/$P.cfg RUN_NAME=$NAME TRAIN_MINUTES=$(( K * 2 / 60 + 15 )) LAUNCH_TIMEOUT=$(( K * 2 + 1800 )) \
    TRAIN_ARGS="${EP2_ARGS:-} $a --warmup_steps $E1 --max_steps $((E1 + K)) --log_every 50 --eval_every 250 --ckpt_every 0" \
    bash scripts/slurm/train.sbatch
  echo "#### $NAME exit $? $(date +%T)"
  rm -f "$D"/ckpt_*.bin   # the sweep keeps logs only (175 MB per checkpoint for large)
done
echo "#### sweep done $(date +%T)"
```
