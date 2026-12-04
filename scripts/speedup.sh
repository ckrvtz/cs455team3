#!/usr/bin/env bash
# speedup.sh: serial vs CUDA speedup table from committed bench CSVs
# (ROADMAP_CUDA.md B6.4 and §7; ROADMAP §12). Prints a Markdown table.
#
#   scripts/speedup.sh <serial_prefix> <cuda_prefix> [workload ...]
#   scripts/speedup.sh bench/serial_i7-6820HQ bench/cuda W-A W-B W-C
#   ATTENTION=causal scripts/speedup.sh bench/serial_i7-6820HQ bench/cuda_causal W-A W-B
#
# ATTENTION (M3.6, ROADMAP_MPI.md D-M17): cublas (default) expects CUDA rows of
# version "cuda" (full-tile cuBLAS attention products); causal expects version
# "cuda_causal" (the ATTENTION=causal build, causal-tile products). The table
# states the mode either way.
#
# Reads <prefix>_<W>.csv for each workload (default W-A W-B W-C) and uses the
# last RUNS rows (default 3) of each file: the most recent scripts/bench.sh
# invocation. Every number printed comes from those rows; the table names the
# files and line numbers it used.
#
# Per file, the selected rows must share version, workload (preset,
# global_batch, T, steps, ranks), machine_id and git_hash. Across the pair:
#   - the serial rows have version "serial", the CUDA rows version "cuda"
#     (ATTENTION=causal: "cuda_causal");
#   - the workloads are identical (ROADMAP §12: same global batch and steps);
#   - same machine: the CUDA machine_id is the serial one plus " | <GPU>",
#     as bench writes them (B6.4: speedups compare one machine's CPU and GPU).
# Any violation stops the script with a message.
#
# Per version and workload:
#   median   the median of the runs' median_step_ms (the row's own median of
#            its timed steps, warmup discarded by bench);
#   spread   max |run median - mean of run medians| / mean, against ±3%
#            (ROADMAP_CUDA.md B6.4);
#   tok/s    the median of the runs' tok_per_s.
# Speedup = serial median / CUDA median; throughput ratio = CUDA tok/s /
# serial tok/s. Exit status 2 if any spread exceeds 3% or any row comes from a
# dirty build (git_hash ending in -dirty); the table is still printed. Exit
# status 1 on a usage or consistency error.
set -euo pipefail
usage() { echo "usage: scripts/speedup.sh <serial_prefix> <cuda_prefix> [W-A W-B W-C]" >&2; exit 1; }
[[ $# -ge 2 ]] || usage
SERIAL=$1
CUDA=$2
shift 2
WORKLOADS=("$@")
[[ ${#WORKLOADS[@]} -gt 0 ]] || WORKLOADS=(W-A W-B W-C)
RUNS=${RUNS:-3}
ATTENTION=${ATTENTION:-cublas}
case "$ATTENTION" in
  cublas) CUDA_VERSION=cuda
          ATT_LINE="Attention: CUDA full-tile (cuBLAS strided-batched GEMMs, masked; ATTENTION=cublas); serial computes the causal triangle only." ;;
  causal) CUDA_VERSION=cuda_causal
          ATT_LINE="Attention: CUDA causal-tile (bespoke batched GEMM skipping the tiles above the diagonal; ATTENTION=causal, D-M17); serial computes the causal triangle only." ;;
  *) echo "ATTENTION must be cublas or causal (got '$ATTENTION')" >&2; exit 1 ;;
esac
[[ "$RUNS" =~ ^[1-9][0-9]*$ ]] || { echo "RUNS must be a positive integer (got '$RUNS')" >&2; exit 1; }
HEADER="version,preset,global_batch,T,steps,ranks,median_step_ms,mean_step_ms,tok_per_s,data_ms,fwd_ms,bwd_ms,comm_ms,opt_ms,peak_mem_MB,machine_id,git_hash"

# summarize <csv> <version>: prints one tab-separated line
#   lines  workload  machine_id  git_hash  median  spread  tok_s  peak_MB
summarize() {
  local f=$1 want=$2
  [[ -f "$f" ]] || { echo "missing $f" >&2; exit 1; }
  [[ "$(head -n 1 "$f")" == "$HEADER" ]] || { echo "$f: first line is not the bench CSV header" >&2; exit 1; }
  local n
  n=$(($(wc -l < "$f") - 1))
  [[ $n -ge $RUNS ]] || { echo "$f: $n data rows, need the last $RUNS" >&2; exit 1; }
  awk -F, -v runs="$RUNS" -v n="$n" -v want="$want" -v f="$f" '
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
      if (k == 1) { first = NR; ver = $1; wl = $2 "," $3 "," $4 "," $5 "," $6; mid = $16; gh = $17 }
      else if ($1 != ver || $2 "," $3 "," $4 "," $5 "," $6 != wl || $16 != mid || $17 != gh)
        die("line " NR ": the last " runs " rows differ in version, workload, machine_id or git_hash")
      ms[k] = $7 + 0; tok[k] = $9 + 0; mem = $15
    }
    END {
      if (bad) exit 1
      if (ver != want) { print f ": version is \"" ver "\", expected \"" want "\"" > "/dev/stderr"; exit 1 }
      sum = 0; for (i = 1; i <= k; ++i) sum += ms[i]; mean = sum / k
      sp = 0; for (i = 1; i <= k; ++i) { d = ms[i] - mean; if (d < 0) d = -d; if (d / mean > sp) sp = d / mean }
      printf "%d-%d\t%s\t%s\t%s\t%.3f\t%.4f\t%.1f\t%s\n", first, NR, wl, mid, gh, med(ms, k), sp, med(tok, k), mem
    }' "$f"
}

serial_cpu=""
cuda_mid=""
rows=()
spread_fail=0
dirty=0
for W in "${WORKLOADS[@]}"; do
  sf="${SERIAL}_${W}.csv"
  cf="${CUDA}_${W}.csv"
  s_out=$(summarize "$sf" serial)
  c_out=$(summarize "$cf" "$CUDA_VERSION")
  IFS=$'\t' read -r s_lines s_wl s_mid s_gh s_med s_sp s_tok s_mem <<< "$s_out"
  IFS=$'\t' read -r c_lines c_wl c_mid c_gh c_med c_sp c_tok c_mem <<< "$c_out"
  [[ "$s_wl" == "$c_wl" ]] || { echo "$W: workloads differ: serial $s_wl, cuda $c_wl (preset,global_batch,T,steps,ranks)" >&2; exit 1; }
  [[ "$c_mid" == "$s_mid | "* ]] || { echo "$W: not the same machine: serial \"$s_mid\", cuda \"$c_mid\"" >&2; exit 1; }
  if [[ -n "$serial_cpu" && ( "$s_mid" != "$serial_cpu" || "$c_mid" != "$cuda_mid" ) ]]; then
    echo "$W: machine differs from the first workload's" >&2; exit 1
  fi
  serial_cpu=$s_mid
  cuda_mid=$c_mid
  for sp in "$s_sp" "$c_sp"; do
    awk -v s="$sp" 'BEGIN { exit !(s > 0.03) }' && spread_fail=1
  done
  [[ "$s_gh" == *-dirty || "$c_gh" == *-dirty ]] && dirty=1
  IFS=, read -r preset gb T steps ranks <<< "$s_wl"
  rows+=("$(awk -v W="$W" -v p="$preset" -v gb="$gb" -v T="$T" -v st="$steps" \
    -v sm="$s_med" -v ssp="$s_sp" -v stok="$s_tok" -v cm="$c_med" -v csp="$c_sp" -v ctok="$c_tok" \
    -v smem="$s_mem" -v cmem="$c_mem" -v sf="$sf" -v sl="$s_lines" -v cf="$cf" -v cl="$c_lines" -v sg="$s_gh" -v cg="$c_gh" '
    BEGIN {
      printf "| %s (%s, B=%s, T=%s, %s steps) | %.1f (±%.1f%%) | %.1f (±%.1f%%) | **%.1f×** | %.0f | %.0f | %.1f× | %s / %s | `%s` lines %s (%s); `%s` lines %s (%s) |",
        W, p, gb, T, st, sm, 100 * ssp, cm, 100 * csp, sm / cm, stok, ctok, ctok / stok, smem, cmem, sf, sl, sg, cf, cl, cg
    }')")
done

echo "Serial: ${serial_cpu}"
echo "CUDA:   ${cuda_mid}"
echo "$ATT_LINE"
echo "Median of ${RUNS} runs per side; spread = max deviation of a run's median from the mean (target ±3%)."
echo
echo "| Workload | Serial median ms (spread) | CUDA median ms (spread) | Speedup | Serial tok/s | CUDA tok/s | Throughput | Peak MB serial / CUDA | Rows |"
echo "|---|---|---|---|---|---|---|---|---|"
printf '%s\n' "${rows[@]}"
if [[ $dirty -ne 0 ]]; then
  echo >&2
  echo "some rows come from a build with uncommitted changes (git_hash ...-dirty): rerun from a clean commit" >&2
fi
if [[ $spread_fail -ne 0 ]]; then
  echo >&2
  echo "spread above ±3% on at least one side: rerun that workload (ROADMAP_CUDA.md B6.4)" >&2
fi
[[ $spread_fail -eq 0 && $dirty -eq 0 ]] || exit 2
