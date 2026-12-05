#!/usr/bin/env bash
# survey.sh: record the cluster facts Phase M needs (ROADMAP_MPI.md §5, M5.1).
#
#   bash scripts/slurm/survey.sh               # public report: paste into docs/DECISIONS.md
#   bash scripts/slurm/survey.sh --private     # + accounts and node names, for cluster.env only
#   bash scripts/slurm/survey.sh --hostfile scripts/slurm/hostfile [--private]
#                                              # a cluster without Slurm (scripts/slurm/CLUSTER_INFO.md)
#
# --hostfile FILE: an OpenMPI hostfile listing the nodes (gitignored; see
# cluster.env.example). Run the survey on one of the listed nodes. It then
# also probes every other listed node over ssh (OS, CPU, GPU, driver, nvcc,
# g++, OpenMPI and whether mpirun's daemon is on the non-interactive ssh
# PATH, firewall, the repository at the same path and commit, clock offset),
# and launch-tests mpirun across the nodes: `hostname` on every node, the
# project's test_mpi_comm at np 2 with one rank per node, and a probe file
# read on every node (is the working directory shared?). SURVEY_MPIRUN_FLAGS
# adds launcher flags to those runs (e.g. --prefix or --mca
# btl_tcp_if_include, while cluster.env does not exist yet).
#
# Run it from the repository root, on a login node and again on a compute
# node (the compute node is what counts for CPU, GPU and -march=native),
# e.g. inside an allocation of 2 nodes x 2 tasks:
#   salloc -N 2 -n 4 [-p <partition>] [-A <account>] then bash scripts/slurm/survey.sh
# With an allocation of at least 2 tasks it also launch-tests the project's
# own build/release-cpu-mpi-float/tests/mpi/test_mpi_comm with srun and
# mpirun; with 2 or more nodes it checks that the working directory is
# shared. Build first (make COMM=mpi && make COMM=mpi test-mpi builds it).
#
# Read-only: it installs nothing and changes no settings. It writes only to a
# temporary directory (removed at exit) and, in the shared-filesystem check,
# one probe file in the working directory (removed). Every probe degrades
# gracefully: a missing tool prints "(not available: ...)" and the survey
# goes on; each command has a timeout (SURVEY_TIMEOUT, default 60 s).
#
# Privacy (CLAUDE.md §1.7, §10): the public report replaces the user name,
# $HOME, this host's names, the hostfile's node names, IPv4 addresses and
# network-filesystem servers with <user>, <home>, <host>, <nodeN>, <ip> and
# <network-fs>, and never prints node lists, user lists or accounts. Review
# it before pasting anyway. --private appends a section
# marked "PRIVATE" with the account associations and node names, for filling
# scripts/slurm/cluster.env (gitignored); never paste that section.
set -u -o pipefail

T=${SURVEY_TIMEOUT:-60}
PRIVATE=0
HOSTFILE=""
usage() { echo "usage: bash scripts/slurm/survey.sh [--private] [--hostfile FILE]" >&2; exit 2; }
while [ $# -gt 0 ]; do
    case $1 in
        --private) PRIVATE=1 ;;
        --hostfile) [ $# -ge 2 ] || usage; HOSTFILE=$2; shift ;;
        -h|--help) sed -n '2,46p' "$0"; exit 0 ;;
        *) usage ;;
    esac
    shift
done
if [ -n "$HOSTFILE" ] && [ ! -r "$HOSTFILE" ]; then echo "survey.sh: hostfile $HOSTFILE is not readable" >&2; exit 2; fi
read -r -a MPIRUN_EXTRA <<< "${SURVEY_MPIRUN_FLAGS:-}"

ROOT=$(cd "$(dirname "$0")/../.." && pwd)
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT

USER_NAME=$(id -un 2>/dev/null || echo "")
HOST_SHORT=$(hostname -s 2>/dev/null || hostname 2>/dev/null || echo "")
HOST_FULL=$(hostname -f 2>/dev/null || echo "$HOST_SHORT")

have() { command -v "$1" >/dev/null 2>&1; }

# The hostfile's node names (first word of each line, comments removed).
NODES=()
if [ -n "$HOSTFILE" ]; then mapfile -t NODES < <(sed -e 's/#.*//' "$HOSTFILE" | awk 'NF { print $1 }'); fi

# Escape a literal for a sed regular expression.
sed_lit() { printf '%s' "$1" | sed 's/[][\.*^$/]/\\&/g'; }

# Public-report filter: private names become placeholders.
redact() {
    local args=()
    [ -n "${HOME:-}" ] && [ "${HOME}" != / ] && args+=(-e "s/$(sed_lit "$HOME")/<home>/g")
    [ -n "$HOST_FULL" ] && args+=(-e "s/\\b$(sed_lit "$HOST_FULL")\\b/<host>/g")
    [ -n "$HOST_SHORT" ] && args+=(-e "s/\\b$(sed_lit "$HOST_SHORT")\\b/<host>/g")
    [ -n "$USER_NAME" ] && [ ${#USER_NAME} -ge 3 ] && args+=(-e "s/\\b$(sed_lit "$USER_NAME")\\b/<user>/g")
    local i
    for i in "${!NODES[@]}"; do args+=(-e "s/\\b$(sed_lit "${NODES[i]}")\\b/<node$((i + 1))>/g"); done
    args+=(-e 's/\b\([0-9]\{1,3\}\.\)\{3\}[0-9]\{1,3\}\b/<ip>/g')
    if [ ${#args[@]} -gt 0 ]; then sed "${args[@]}"; else cat; fi
}

section() { printf '\n### %s\n\n' "$1"; }

# run TOOL CMD...: print the command and its (redacted) output; a missing
# tool or a failure is reported, never fatal.
run() {
    local out rc
    printf '$ %s\n' "$*"
    if ! have "$1"; then echo "(not available: $1 not found)"; return 0; fi
    out=$(timeout "$T" "$@" 2>&1); rc=$?
    [ -n "$out" ] && printf '%s\n' "$out" | redact
    [ $rc -eq 124 ] && echo "(timed out after ${T} s)"
    [ $rc -ne 0 ] && [ $rc -ne 124 ] && echo "(exit status $rc)"
    return 0
}

# run_sh TOOL 'pipeline': like run, for a shell pipeline that needs TOOL.
run_sh() {
    local tool=$1 cmd=$2 out rc
    printf '$ %s\n' "$cmd"
    if ! have "$tool"; then echo "(not available: $tool not found)"; return 0; fi
    out=$(timeout "$T" bash -c "$cmd" 2>&1); rc=$?
    [ -n "$out" ] && printf '%s\n' "$out" | redact
    [ $rc -eq 124 ] && echo "(timed out after ${T} s)"
    [ $rc -ne 0 ] && [ $rc -ne 124 ] && echo "(exit status $rc)"
    return 0
}

# Environment modules are a shell function, absent in non-interactive shells
# unless initialised.
init_modules() {
    type module >/dev/null 2>&1 && return 0
    local f
    for f in "${LMOD_PKG:+$LMOD_PKG/init/bash}" /usr/share/lmod/lmod/init/bash \
             "${MODULESHOME:+$MODULESHOME/init/bash}" /etc/profile.d/modules.sh /etc/profile.d/lmod.sh; do
        # shellcheck disable=SC1090  # the init file is found at run time
        [ -n "$f" ] && [ -r "$f" ] && . "$f" >/dev/null 2>&1 && type module >/dev/null 2>&1 && return 0
    done
    return 1
}

echo "## Cluster survey (scripts/slurm/survey.sh, ROADMAP_MPI.md §5)"
echo
echo "- date: $(date -u '+%Y-%m-%d %H:%M:%S UTC')"
echo "- commit: $(git -C "$ROOT" rev-parse --short=12 HEAD 2>/dev/null || echo unknown)"
echo "- host: <host> (names withheld; see --private)"
if [ -n "${SLURM_JOB_ID:-}" ]; then
    echo "- inside a Slurm job: yes (${SLURM_JOB_NUM_NODES:-?} node(s), ${SLURM_NTASKS:-?} task(s), ${SLURM_CPUS_ON_NODE:-?} CPU(s) on this node)"
else
    echo "- inside a Slurm job: no (login node or local machine)"
fi
if [ -n "$HOSTFILE" ]; then echo "- hostfile: ${#NODES[@]} node(s) (names withheld)"; fi

section "Operating system"
run_sh uname 'sed -n "s/^PRETTY_NAME=//p" /etc/os-release | tr -d "\""; uname -r'

section "Scheduler and version"
run sinfo --version
run_sh squeue 'squeue --version'

section "Partitions and limits"
# Partition, availability, time limit, node count, CPUs and memory per node,
# GRES: no node lists.
run sinfo -s -o "%P %a %l %D %c %m %G"
run_sh scontrol "scontrol show partition | grep -oE '(PartitionName|State|MaxTime|DefaultTime|MaxNodes|TotalNodes|TotalCPUs|DefMemPerCPU|MaxMemPerNode|TRES)=[^ ]*' | paste -sd ' ' | sed 's/ PartitionName=/\nPartitionName=/g'"

section "CPU node: model, cores, sockets, memory"
run_sh lscpu "lscpu | grep -E '^(Architecture|Model name|Socket\\(s\\)|Core\\(s\\) per socket|Thread\\(s\\) per core|CPU\\(s\\)|NUMA node\\(s\\))'"
# -march=native targets: the vector extensions the compute node offers.
for flag in avx2 avx512f; do
    if grep -qw "$flag" /proc/cpuinfo 2>/dev/null; then echo "cpu flag $flag: yes"; else echo "cpu flag $flag: no"; fi
done
run nproc
run free -g

section "GPUs (compute capability -> CUDA_ARCH, D-M14)"
run nvidia-smi --query-gpu=name,memory.total,driver_version,compute_cap --format=csv
run_sh nvidia-smi "nvidia-smi -L | sed -E 's/\\(UUID: [^)]*\\)//'"

section "Environment modules (CUDA, MPI, compilers)"
if init_modules; then
    for m in cuda nvhpc openmpi mpi gcc; do
        printf '$ module avail %s\n' "$m"
        module avail "$m" 2>&1 | redact || true
    done
    printf '$ module list\n'
    module list 2>&1 | redact || true
else
    echo "(not available: no environment-module system found)"
fi

section "CUDA toolkit"
run nvcc --version

section "Host compilers"
run g++ --version
run mpicxx --showme
run_sh mpicxx 'mpicxx --showme:version 2>/dev/null || mpicxx -show'

section "OpenMPI: version, CUDA support (D-M12, M3.3)"
run ompi_info --version
run_sh ompi_info "ompi_info --parsable --all | grep -E 'mpi_built_with_cuda_support:value|^ompi:version:full'"
run mpirun --version

section "PMI / launcher integration (LAUNCHER)"
run srun --mpi=list
# Paths relative to the repository root, so no absolute path is printed.
COMM_TEST="build/release-cpu-mpi-float/tests/mpi/test_mpi_comm"
if [ -n "${SLURM_JOB_ID:-}" ] && [ "${SLURM_NTASKS:-1}" -ge 2 ] && [ -x "$ROOT/$COMM_TEST" ]; then
    (cd "$ROOT" && run srun -n 2 "$COMM_TEST")
    (cd "$ROOT" && run mpirun -np 2 "$COMM_TEST")
elif [ ${#NODES[@]} -ge 2 ] && [ -x "$ROOT/$COMM_TEST" ]; then
    # Hostfile cluster: one rank per node; the test reads files rank 0
    # writes in TSLM_TEST_TMPDIR, so it also needs the shared directory.
    mkdir -p "$ROOT/build/release-cpu-mpi-float/tests/tmp"
    (cd "$ROOT" && export TSLM_TEST_TMPDIR=build/release-cpu-mpi-float/tests/tmp &&
        run mpirun --hostfile "$HOSTFILE" --map-by node -np 2 -x TSLM_TEST_TMPDIR "${MPIRUN_EXTRA[@]+"${MPIRUN_EXTRA[@]}"}" "$COMM_TEST")
else
    echo "(skipped: needs a Slurm allocation of >= 2 tasks, or --hostfile with >= 2 nodes, and a built $COMM_TEST)"
fi
if [ ${#NODES[@]} -ge 2 ]; then
    # mpirun starts its daemon on the other nodes over ssh: this shows the
    # launch works at all, and on which nodes the ranks land.
    run mpirun --hostfile "$HOSTFILE" --map-by node -np "${#NODES[@]}" "${MPIRUN_EXTRA[@]+"${MPIRUN_EXTRA[@]}"}" hostname
fi

section "Network interfaces (name, state, speed in Mb/s; no addresses)"
# OpenMPI's TCP transport uses every interface that is up unless told
# otherwise (btl_tcp_if_include); virtual bridges or a second link can stall
# or slow a cross-node run, so the LAN interface is recorded here.
for d in /sys/class/net/*; do
    [ -e "$d" ] || continue
    n=$(basename "$d")
    printf '%s %s %s\n' "$n" "$(cat "$d/operstate" 2>/dev/null || echo ?)" "$(cat "$d/speed" 2>/dev/null || echo ?)"
done | redact

section "Firewall and SELinux (cross-node MPI needs open TCP ports between the nodes)"
run_sh systemctl 'systemctl is-active firewalld'
run_sh firewall-cmd 'firewall-cmd --state; firewall-cmd --get-active-zones'
run getenforce

section "Interconnect"
run ibv_devinfo -l
run_sh ibv_devinfo "ibv_devinfo | grep -E 'hca_id|transport|link_layer|state|active_width|active_speed'"
run ucx_info -v
run_sh ompi_info "ompi_info | grep -i -E ' (btl|pml|mtl):'"

section "Filesystems and node-local scratch (D-M3)"
# Network filesystems show their server in the first column: withheld.
run_sh df "df -hPT \"\$PWD\" \"\$HOME\" /tmp \"\${TMPDIR:-/tmp}\" \${SLURM_TMPDIR:+\"\$SLURM_TMPDIR\"} 2>/dev/null | awk 'NR == 1 || !seen[\$0]++' | awk '{ if (\$1 ~ /:/) \$1 = \"<network-fs>\"; print }'"
if [ -n "${SLURM_JOB_ID:-}" ] && [ "${SLURM_JOB_NUM_NODES:-1}" -ge 2 ]; then
    probe=".survey_probe_$$"
    echo "probe $$" > "$probe"
    printf '$ srun -N %s --ntasks-per-node=1 test -r <probe in working directory>\n' "$SLURM_JOB_NUM_NODES"
    timeout "$T" srun -N "$SLURM_JOB_NUM_NODES" --ntasks-per-node=1 bash -c "test -r '$probe' && echo shared || echo NOT-SHARED" 2>&1 \
        | sort | uniq -c | redact
    rm -f "$probe"
elif [ ${#NODES[@]} -ge 2 ]; then
    probe=".survey_probe_$$"
    echo "probe $$" > "$probe"
    printf '$ mpirun --hostfile <hostfile> --map-by ppr:1:node -np %s test -r <probe in working directory>\n' "${#NODES[@]}"
    timeout "$T" mpirun --hostfile "$HOSTFILE" --map-by ppr:1:node -np "${#NODES[@]}" "${MPIRUN_EXTRA[@]+"${MPIRUN_EXTRA[@]}"}" \
        bash -c "test -r '$PWD/$probe' && echo shared || echo NOT-SHARED" 2>&1 | sort | uniq -c | redact
    rm -f "$probe"
else
    echo "(shared-filesystem check skipped: needs a Slurm allocation of >= 2 nodes, or --hostfile with >= 2 nodes)"
fi

section "Outbound network (dataset host)"
# The site's own HTTP status (a proxy's CONNECT reply would hide it in -I).
run_sh curl "curl -sS -o /dev/null -w 'huggingface.co: HTTP %{http_code}\n' --max-time 10 https://huggingface.co/"

section "Singleton MPI_Init (make COMM=mpi test runs every test this way)"
RUNTIME_TEST="$ROOT/build/release-cpu-mpi-float/tests/test_runtime"
if [ -x "$RUNTIME_TEST" ]; then
    printf '$ %s\n' "build/release-cpu-mpi-float/tests/test_runtime"
    start=$(date +%s)
    out=$(cd "$TMP" && TSLM_TEST_TMPDIR="$TMP" timeout 300 "$RUNTIME_TEST" 2>&1); rc=$?
    printf '%s\n' "$out" | tail -n 1 | redact
    echo "(exit status $rc, $(( $(date +%s) - start )) s wall)"
else
    echo "(skipped: build/release-cpu-mpi-float/tests/test_runtime not built; run make COMM=mpi test first)"
fi

section "Time zone and clock"
run date
run_sh timedatectl "timedatectl show -p Timezone -p NTPSynchronized 2>/dev/null || timedatectl status"

# The other nodes of the hostfile, over ssh (non-interactive, like mpirun's
# own daemon launch). One remote script per node; its output is redacted.
probe_node() {
    cat <<'PROBE'
root=$1
echo "os: $(sed -n 's/^PRETTY_NAME=//p' /etc/os-release | tr -d '"'), kernel $(uname -r)"
echo "cpu: $(lscpu | sed -n 's/^Model name: *//p'); $(lscpu | awk -F: '/^Socket\(s\)/{s=$2} /^Core\(s\) per socket/{c=$2} END{print s*c}') cores, $(nproc) threads"
echo "memory: $(free -g | awk '/^Mem:/{print $2}') GiB"
if command -v nvidia-smi >/dev/null 2>&1; then
    echo "gpu: $(nvidia-smi --query-gpu=name,memory.total,driver_version,compute_cap --format=csv,noheader 2>&1 | paste -sd ';')"
else echo "gpu: nvidia-smi not on the non-interactive PATH"; fi
for t in nvcc g++ mpirun mpicxx prted orted ompi_info; do
    if command -v $t >/dev/null 2>&1; then echo "$t: $(command -v $t)"; else echo "$t: not on the non-interactive PATH"; fi
done
command -v nvcc >/dev/null 2>&1 && echo "nvcc version: $(nvcc --version | tail -n 1)"
echo "g++ version: $(g++ --version 2>/dev/null | head -n 1)"
command -v ompi_info >/dev/null 2>&1 && echo "openmpi: $(ompi_info --version 2>/dev/null | head -n 1)"
echo "firewalld: $(systemctl is-active firewalld 2>/dev/null)"
echo "selinux: $(getenforce 2>/dev/null || echo n/a)"
if [ -d "$root" ]; then echo "repository at the same path: yes, commit $(git -C "$root" rev-parse --short=12 HEAD 2>/dev/null || echo '?')"
else echo "repository at the same path: NO"; fi
echo "ntp synchronized: $(timedatectl show -p NTPSynchronized --value 2>/dev/null || echo '?')"
echo "clock: $(date +%s.%N)"
PROBE
}
MY_ADDRS=" $(hostname -I 2>/dev/null) $(ip -o addr show 2>/dev/null | awk '{ sub(/\/.*/, "", $4); print $4 }' | tr '\n' ' ') "
if [ ${#NODES[@]} -ge 1 ]; then
    section "Nodes of the hostfile (over ssh, non-interactive)"
    echo "this node: repository commit $(git -C "$ROOT" rev-parse --short=12 HEAD 2>/dev/null || echo '?')"
    for i in "${!NODES[@]}"; do
        h=${NODES[i]}
        case $h in localhost|127.*) continue ;; esac
        if [ "$h" = "$HOST_SHORT" ] || [ "$h" = "$HOST_FULL" ] || [ "$h" = "$(hostname 2>/dev/null)" ]; then continue; fi
        # A /etc/hosts name of this machine (its hostname may differ).
        self=0
        for ip in $(getent ahosts "$h" 2>/dev/null | awk '{ print $1 }' | sort -u); do
            case $ip in 127.*|::1) self=1 ;; esac
            [[ $MY_ADDRS == *" $ip "* ]] && self=1
        done
        if [ $self = 1 ]; then echo "(<node$((i + 1))> is this node: not probed)"; continue; fi
        printf '\n$ ssh <node%s> (probe script)\n' $((i + 1))
        t0=$(date +%s.%N)
        out=$(timeout "$T" ssh -o BatchMode=yes -o ConnectTimeout=10 "$h" bash -s -- "$ROOT" < <(probe_node) 2>&1); rc=$?
        t1=$(date +%s.%N)
        printf '%s\n' "$out" | redact
        if [ $rc -ne 0 ]; then echo "(exit status $rc: password-less ssh to this node failed)"; continue; fi
        remote=$(printf '%s\n' "$out" | sed -n 's/^clock: //p')
        if [ -n "$remote" ]; then
            awk -v a="$t0" -v b="$t1" -v r="$remote" 'BEGIN { printf "clock offset vs this node: %+.3f s (ssh round trip %.3f s)\n", r - (a + b) / 2, b - a }'
        fi
    done
fi

if [ $PRIVATE -eq 1 ]; then
    printf '\n### PRIVATE: for scripts/slurm/cluster.env only. Do not paste or commit.\n\n'
    if [ ${#NODES[@]} -ge 1 ]; then echo "- hostfile nodes: ${NODES[*]}"; fi
    echo "- user: $USER_NAME"
    echo "- host: $HOST_FULL"
    echo "- job nodes: ${SLURM_JOB_NODELIST:-none}"
    printf '$ sacctmgr -nP show assoc user=%s format=account,partition,qos\n' "$USER_NAME"
    if have sacctmgr; then
        timeout "$T" sacctmgr -nP show assoc "user=$USER_NAME" format=account,partition,qos 2>&1 || true
    else
        echo "(not available: sacctmgr not found)"
    fi
    printf '$ sinfo -N -o "%%N %%P %%c %%m %%G"\n'
    if have sinfo; then timeout "$T" sinfo -N -o "%N %P %c %m %G" 2>&1 || true; else echo "(not available: sinfo not found)"; fi
fi
exit 0
