# nvprof_ops.awk: per-op GPU time table from an nvprof GPU trace
# (ROADMAP_CUDA.md B6.1; used by scripts/profile_cuda.sh). Dev-time only.
#
# Input: the --log-file of
#   nvprof --print-gpu-trace --csv --demangling off --normalized-time-unit us
# over a run of `steps` identical training steps. Columns are found by their
# header names ("Start", "Duration", "Grid Z", "Name"); a units row and the
# ==PID== lines are skipped. Mangled names (--demangling off) contain no
# commas, but fields are split quote-aware anyway.
#
# Variables (-v): steps (training steps in the run), nh (heads), batch (B),
# exp_mm and exp_att (expected cuBLAS GEMM launches per step for the matmul
# ops and for attention), exp_adamw (adamw_kernel launches per step: one per
# parameter tensor, src/optim/optim.cpp).
#
# Attribution:
# - Our kernels by name (the *_kernel names of src/ops/*_cuda.cu).
# - Phase from launch order, one stream: embedding_forward_kernel starts the
#   forward, softmax_xent_backward_kernel the backward, and a reduction after
#   the backward is the optimizer's grad norm (sum_reduce in the forward is
#   the loss). So reduce_* kernels and GEMMs split into forward/backward.
# - Every other kernel is cuBLAS, split between matmul and attention by
#   launch order (src/ops/attention_cuda.cu). attention_forward issues B
#   strided-batched GEMMs, causal_softmax_kernel, then B more;
#   attention_backward issues 2B, causal_softmax_backward_kernel, then 2B.
#   So the cuBLAS launches in those windows directly around a causal
#   softmax kernel are attention, and every other cuBLAS launch is a matmul
#   GEMM. A window that is short or interrupted by any other launch is
#   counted as a violation. Grid z cannot be used: on the M2000M (B6.1)
#   cuBLAS's non-batched GEMM kernels also use grid z (split over z = 3,
#   4, 16, 32, 64), so z = NH does not identify a batched call. The
#   per-step launch counts are checked against exp_mm and exp_att, and the
#   result is printed as "attribution check".
#
# Output (Markdown): per-op rows "op|family|launches/step|ms/step|share" on
# stdout as lines prefixed "OP\t", per-kernel rows prefixed "KERNEL\t", and
# summary lines prefixed "INFO\t". The shell script sorts and formats them.

function csv_split(line, out,   n, i, c, f, q) {
    n = 0; f = ""; q = 0
    for (i = 1; i <= length(line); ++i) {
        c = substr(line, i, 1)
        if (c == "\"") { q = !q; continue }
        if (c == "," && !q) { out[++n] = f; f = ""; continue }
        f = f c
    }
    out[++n] = f
    return n
}

function add(op, family, us) {
    op_us[op] += us; op_n[op] += 1; op_fam[op] = family
}

# Pending run of consecutive cuBLAS launches (not yet attributed).
function flush_matmul(   i) {
    for (i = 1; i <= npend; ++i) { mm_launch += 1; add("matmul_" pend_ph[i] ": cuBLAS GEMM", "matmul", pend_us[i]) }
    npend = 0
}
# A causal softmax kernel: the last k pending launches are attention, the
# rest matmul; the next k cuBLAS launches are attention too.
function attention_window(k, ph,   i, first) {
    if (npend < k) { violations += 1; first = 1 } else first = npend - k + 1
    for (i = 1; i < first; ++i) { mm_launch += 1; add("matmul_" pend_ph[i] ": cuBLAS GEMM", "matmul", pend_us[i]) }
    for (i = first; i <= npend; ++i) { att_launch += 1; add("attention_" ph ": cuBLAS batched GEMM", "attention", pend_us[i]) }
    npend = 0; att_after = k; att_after_ph = ph
}
# Any launch that is not cuBLAS: a pending run is matmul, and an open
# after-softmax window must already be complete.
function not_cublas() {
    if (att_after > 0) { violations += 1; att_after = 0 }
    flush_matmul()
}

BEGIN {
    if (steps < 1 || nh < 2 || batch < 1 || exp_adamw < 1) { print "nvprof_ops.awk: need -v steps>=1, nh>=2, batch>=1 and exp_adamw>=1" > "/dev/stderr"; bad_args = 1; exit 1 }
    phase = "init"; last_start = -1; unordered = 0
}

/^==[0-9]+==/ { next }

!have_header && /"Start"/ && /"Duration"/ && /"Name"/ {
    nf = csv_split($0, h)
    for (i = 1; i <= nf; ++i) col[h[i]] = i
    if (!("Grid Z" in col)) { print "nvprof_ops.awk: no \"Grid Z\" column" > "/dev/stderr"; exit 1 }
    have_header = 1
    next
}

have_header {
    nf = csv_split($0, r)
    dur = r[col["Duration"]]
    if (dur !~ /^[0-9.]+([eE][-+]?[0-9]+)?$/) next   # units row or blank
    us = dur + 0
    start = r[col["Start"]] + 0
    if (start < last_start) unordered = 1
    last_start = start
    name = r[col["Name"]]
    z = r[col["Grid Z"]]
    total_us += us

    # cuBLAS: every kernel that is neither ours nor a memcpy/memset row.
    if (name !~ /^\[CUDA mem/ && !(name ~ /_kernel/ && name ~ /tslm/)) {
        kern_us[name " (grid z=" z ")"] += us; kern_n[name " (grid z=" z ")"] += 1
        ph = (phase == "bwd" || phase == "opt") ? "backward" : "forward"
        if (att_after > 0) { att_launch += 1; att_after -= 1; add("attention_" att_after_ph ": cuBLAS batched GEMM", "attention", us); next }
        npend += 1; pend_us[npend] = us; pend_ph[npend] = ph
        next
    }
    if (name ~ /causal_softmax_backward_kernel/) { if (att_after > 0) { violations += 1; att_after = 0 }; attention_window(2 * batch, "backward") }
    else if (name ~ /causal_softmax_kernel/)     { if (att_after > 0) { violations += 1; att_after = 0 }; attention_window(batch, "forward") }
    else not_cublas()

    if (name ~ /^\[CUDA memset\]/)            { add("memset (grad zeroing, buffers)", "memory", us); next }
    if (name ~ /^\[CUDA memcpy HtoD\]/)       { add("memcpy HtoD (batch; params once at start)", "memory", us); next }
    if (name ~ /^\[CUDA memcpy DtoH\]/)       { add("memcpy DtoH (loss and grad-norm scalars)", "memory", us); next }
    if (name ~ /^\[CUDA memcpy/)              { add("memcpy (other)", "memory", us); next }

    kname = name
    kern_us[kname " (grid z=" z ")"] += us; kern_n[kname " (grid z=" z ")"] += 1

    if (name ~ /embedding_forward_kernel/)    { phase = "fwd"; add("embedding_forward", "embedding", us); next }
    if (name ~ /softmax_xent_backward_kernel/) { phase = "bwd"; add("softmax_xent_backward", "softmax_xent", us); next }
    if (name ~ /softmax_xent_forward_kernel/) { add("softmax_xent_forward", "softmax_xent", us); next }
    if (name ~ /embedding_dw(te|pe)_kernel/)  { add("embedding_backward", "embedding", us); next }
    # M3.5 (D-M16): the token-grouped dwte path (key sort, then segments).
    if (name ~ /embedding_cuda_cu.*(sort_tile|merge_global|merge_tile|dwte_segment)_kernel/) { add("embedding_backward", "embedding", us); next }
    if (name ~ /causal_softmax_backward_kernel/) { add("attention_backward: softmax row kernel", "attention", us); next }
    if (name ~ /causal_softmax_kernel/)       { add("attention_forward: softmax row kernel", "attention", us); next }
    if (name ~ /layernorm_forward_kernel/)    { add("layernorm_forward", "layernorm", us); next }
    if (name ~ /layernorm_(dinp|param_partials)_kernel/) { add("layernorm_backward", "layernorm", us); next }
    if (name ~ /gelu_forward_kernel/)         { add("gelu_forward", "gelu", us); next }
    if (name ~ /gelu_backward_kernel/)        { add("gelu_backward", "gelu", us); next }
    if (name ~ /residual_(forward|backward)_kernel/) { add("residual_forward + residual_backward", "residual", us); next }
    if (name ~ /bias_add_kernel/)             { add("matmul_forward: bias kernel", "matmul", us); next }
    if (name ~ /column_(partials|final)_kernel/) { add("matmul_backward: dbias kernels", "matmul", us); next }
    if (name ~ /reduce_(partials|final)_kernel/) {
        if (phase == "bwd" || phase == "opt") { phase = "opt"; add("sumsq_reduce (grad norm)", "optimizer", us) }
        else add("sum_reduce (loss)", "loss", us)
        next
    }
    if (name ~ /scale_inplace_kernel/)        { add("scale_inplace (grad clip)", "optimizer", us); next }
    if (name ~ /adamw_kernel/)                { adamw_launches += 1; add("adamw_step", "optimizer", us); next }
    if (name ~ /gemm_tiled_kernel/)           { add("tiled GEMM (B2.3; unexpected in the model)", "other", us); next }
    add("other project kernel: " name, "other", us)
}

END {
    if (bad_args) exit 1
    if (!have_header) { print "nvprof_ops.awk: no trace header found" > "/dev/stderr"; exit 1 }
    if (att_after > 0) violations += 1
    flush_matmul()
    for (op in op_us)
        printf "OP\t%.6f\t%s\t%s\t%.2f\t%.4f\n", op_us[op] / steps / 1000.0, op, op_fam[op], op_n[op] / steps, 100.0 * op_us[op] / total_us
    for (k in kern_us)
        printf "KERNEL\t%.6f\t%s\t%.2f\t%.4f\n", kern_us[k] / steps / 1000.0, k, kern_n[k] / steps, 100.0 * kern_us[k] / total_us
    printf "INFO\tsteps in the run: %d; adamw launches: %d%s\n", steps, adamw_launches, (adamw_launches == steps * exp_adamw ? sprintf(" (%d per step, one per parameter tensor, as expected)", exp_adamw) : sprintf(" (MISMATCH: expected %d per step, one per parameter tensor)", exp_adamw))
    printf "INFO\tGPU time per step (all kernels, memcpy and memset): %.3f ms\n", total_us / steps / 1000.0
    mm = mm_launch / steps; at = att_launch / steps
    ok = (mm == exp_mm && at == exp_att && violations == 0)
    printf "INFO\tattribution check: cuBLAS launches per step outside the causal-softmax windows: %.2f (expected %d matmul GEMMs), inside: %.2f (expected %d attention GEMMs); window violations: %d: %s\n", mm, exp_mm, at, exp_att, violations, ok ? "PASS" : "FAIL (the matmul/attention split of cuBLAS time is not verified)"
    if (unordered) printf "INFO\tWARNING: trace rows are not in start-time order; the phase split may be wrong\n"
}
