#!/usr/bin/env bash
# scaling.sh: strong or weak scaling table of one MPI build from committed
# bench CSVs (ROADMAP_MPI.md §7 items 4 and 5, M5.4). Prints a Markdown table.
#
#   scripts/scaling.sh <prefix> <strong|weak> [workload ...]
#   scripts/scaling.sh bench/mpi_m2000m-2n strong W-A W-B
#   scripts/scaling.sh bench/mpi_cuda_m2000m-2n weak W-A W-B
#
# Reads <prefix>_<W>_np<N>_<scaling>.csv for every N found (bench.sbatch's
# file names, ROADMAP_MPI.md §7 item 2), in increasing N, and uses the last
# RUNS rows (default 3) of each file: the most recent scripts/bench.sh
# invocation. The np 1 file of the same scaling is the baseline ("speedup over
# world = 1 of the same build on the same cluster"). Every number printed
# comes from those rows; the table names the files and line numbers it used.
#
# Per file, the selected rows must share version, workload, machine_id and
# git_hash, and their ranks must equal N. Across the files of one workload:
# the same version, preset, T and steps, and the same cluster and CPU model
# in machine_id (<cluster>:<n>n x <r>r:<CPU>[:<GPU>:<driver>]); the
# geometry is printed per row. Strong scaling also requires the same global
# batch in every file; weak scaling requires global_batch = 32 x N.
#
# Per file:
#   median   median of the runs' median_step_ms (bench discards 3 warmup steps)
#   spread   max |run median - mean of run medians| / mean (target ±3%)
#   tok/s    median of the runs' tok_per_s
#   comm     median of the runs' comm_ms (rank 0's allreduce time per step,
#            including waits for slower ranks and, in CUDA builds, staging)
# Strong: speedup = median(np 1) / median(np N), efficiency = speedup / N,
#         comm share = comm / median.
# Weak:   efficiency = tok/s(N) / (N x tok/s(1)), comm share as above.
# Exit status 2 if any spread exceeds 3% or any row comes from a dirty build
# (the table is still printed); 1 on a usage or consistency error.
set -euo pipefail

usage() { sed -n '2,8p' "$0" >&2; exit 1; }
[[ $# -ge 2 ]] || usage
PREFIX=$1
SCALING=$2
shift 2
case "$SCALING" in strong|weak) ;; *) echo "scaling must be strong or weak (got '$SCALING')" >&2; exit 1 ;; esac
WORKLOADS=("$@")
[[ ${#WORKLOADS[@]} -gt 0 ]] || WORKLOADS=(W-A W-B)
RUNS=${RUNS:-3}
[[ "$RUNS" =~ ^[1-9][0-9]*$ ]] || { echo "RUNS must be a positive integer (got '$RUNS')" >&2; exit 1; }
HEADER="version,preset,global_batch,T,steps,ranks,median_step_ms,mean_step_ms,tok_per_s,data_ms,fwd_ms,bwd_ms,comm_ms,opt_ms,peak_mem_MB,machine_id,git_hash"

# summarize <csv>: one tab-separated line
#   lines version preset gb T steps ranks machine_id git_hash median spread tok_s comm_ms
summarize() {
  local f=$1
  [[ "$(head -n 1 "$f")" == "$HEADER" ]] || { echo "$f: first line is not the bench CSV header" >&2; exit 1; }
  local n
  n=$(($(wc -l < "$f") - 1))
  [[ $n -ge $RUNS ]] || { echo "$f: $n data rows, need the last $RUNS" >&2; exit 1; }
  awk -F, -v runs="$RUNS" -v n="$n" -v f="$f" '
    function die(msg) { print f ": " msg > "/dev/stderr"; bad = 1; exit 1 }
    function med(a, k,   i, j, t, b) {
      for (i = 1; i <= k; ++i) b[i] = a[i]
      for (i = 2; i <= k; ++i) { t = b[i]; for (j = i - 1; j >= 1 && b[j] > t; --j) b[j + 1] = b[j]; b[j + 1] = t }
      return (k % 2) ? b[(k + 1) / 2] : (b[k / 2] + b[k / 2 + 1]) / 2
    }
    NR == 1 { next }
    NR - 1 > n - runs {
      if (NF != 17) die("line " NR ": " NF " fields, expected 17")
      k++
      key = $1 "\t" $2 "\t" $3 "\t" $4 "\t" $5 "\t" $6 "\t" $16 "\t" $17
      if (k == 1) { first = NR; first_key = key }
      else if (key != first_key) die("line " NR ": the last " runs " rows differ in version, workload, machine_id or git_hash")
      ms[k] = $7 + 0; tok[k] = $9 + 0; comm[k] = $13 + 0
    }
    END {
      if (bad) exit 1
      sum = 0; for (i = 1; i <= k; ++i) sum += ms[i]; mean = sum / k
      sp = 0; for (i = 1; i <= k; ++i) { d = ms[i] - mean; if (d < 0) d = -d; if (d / mean > sp) sp = d / mean }
      printf "%d-%d\t%s\t%.3f\t%.4f\t%.1f\t%.3f\n", first, NR, first_key, med(ms, k), sp, med(tok, k), med(comm, k)
    }' "$f"
}

spread_fail=0
dirty=0
for W in "${WORKLOADS[@]}"; do
  files=()
  while IFS= read -r f; do files+=("$f"); done < <(
    for f in "${PREFIX}_${W}"_np*_"${SCALING}".csv; do
      [[ -f "$f" ]] || continue
      n=${f##*_np}; n=${n%_"${SCALING}".csv}
      [[ "$n" =~ ^[0-9]+$ ]] && printf '%s\t%s\n' "$n" "$f"
    done | sort -n | cut -f2)
  [[ ${#files[@]} -gt 0 ]] || { echo "$W: no ${PREFIX}_${W}_np<N>_${SCALING}.csv files" >&2; exit 1; }
  [[ "${files[0]}" == "${PREFIX}_${W}_np1_${SCALING}.csv" ]] || { echo "$W: no np 1 baseline (${PREFIX}_${W}_np1_${SCALING}.csv)" >&2; exit 1; }
  rows=()
  base_med="" base_tok="" ref=""
  for f in "${files[@]}"; do
    n=${f##*_np}; n=${n%_"${SCALING}".csv}
    out=$(summarize "$f")
    IFS=$'\t' read -r lines ver preset gb T steps ranks mid gh med sp tok comm <<< "$out"
    [[ "$ranks" == "$n" ]] || { echo "$f: rows have ranks $ranks, the file name says np $n" >&2; exit 1; }
    IFS=: read -r cl geo cpu _ <<< "$mid"
    [[ "$geo" =~ ^[0-9]+n\ x\ [0-9]+r$ ]] || { echo "$f: machine_id \"$mid\" is not in the cluster form <cluster>:<n>n x <r>r:<CPU>..." >&2; exit 1; }
    if [[ -z "$ref" ]]; then
      ref="$ver|$preset|$T|$steps|$cl|$cpu"
      ref_gb=$gb
      base_med=$med
      base_tok=$tok
      echo "${W} (${preset}, T=${T}, ${steps} steps), ${SCALING} scaling, version ${ver}; cluster ${cl}, CPU ${cpu}"
    else
      [[ "$ver|$preset|$T|$steps|$cl|$cpu" == "$ref" ]] || { echo "$f: version, workload, cluster or CPU differ from the np 1 file" >&2; exit 1; }
    fi
    if [[ "$SCALING" == strong ]]; then
      [[ "$gb" == "$ref_gb" ]] || { echo "$f: global batch $gb, the np 1 file has $ref_gb (strong scaling fixes it)" >&2; exit 1; }
    else
      [[ "$gb" == $((32 * n)) ]] || { echo "$f: global batch $gb, weak scaling needs 32 x $n" >&2; exit 1; }
    fi
    awk -v s="$sp" 'BEGIN { exit !(s > 0.03) }' && spread_fail=1
    [[ "$gh" == *-dirty ]] && dirty=1
    rows+=("$(awk -v n="$n" -v geo="$geo" -v gb="$gb" -v med="$med" -v sp="$sp" -v tok="$tok" -v comm="$comm" \
      -v bm="$base_med" -v bt="$base_tok" -v sc="$SCALING" -v f="$f" -v l="$lines" -v gh="$gh" '
      BEGIN {
        b = gb / n
        if (sc == "strong") {
          s = bm / med
          printf "| %d | %s | %d | %d | %.1f (±%.1f%%) | %.0f | **%.2f×** | %.0f%% | %.1f | %.0f%% | `%s` lines %s (%s) |",
            n, geo, gb, b, med, 100 * sp, tok, s, 100 * s / n, comm, 100 * comm / med, f, l, gh
        } else {
          printf "| %d | %s | %d | %d | %.1f (±%.1f%%) | %.0f | %.0f%% | %.1f | %.0f%% | `%s` lines %s (%s) |",
            n, geo, gb, b, med, 100 * sp, tok, 100 * tok / (n * bt), comm, 100 * comm / med, f, l, gh
        }
      }')")
  done
  echo
  if [[ "$SCALING" == strong ]]; then
    echo "| Ranks | Geometry | Global batch | B per rank | Median step ms (spread) | tok/s | Speedup vs np 1 | Efficiency | comm ms | Comm share | Rows |"
    echo "|---|---|---|---|---|---|---|---|---|---|---|"
  else
    echo "| Ranks | Geometry | Global batch | B per rank | Median step ms (spread) | tok/s | Efficiency | comm ms | Comm share | Rows |"
    echo "|---|---|---|---|---|---|---|---|---|---|"
  fi
  printf '%s\n' "${rows[@]}"
  echo
done
echo "Median of ${RUNS} runs per file; spread = max deviation of a run's median from the mean (target ±3%)."
if [[ $dirty -ne 0 ]]; then
  echo "some rows come from a build with uncommitted changes (git_hash ...-dirty): rerun from a clean commit" >&2
fi
if [[ $spread_fail -ne 0 ]]; then
  echo "spread above ±3% in at least one file: rerun it" >&2
fi
[[ $spread_fail -eq 0 && $dirty -eq 0 ]] || exit 2
