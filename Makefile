# TinyStories transformer LM: build for all four modes (ROADMAP §4.1, §5).
#
#   make                       release serial build  -> bin/train_serial, bin/<app>, ...
#   make test                  build + run every tests/test_*.cpp
#   make debug                 -O0 -g ASan/UBSan build, then run the tests under it
#   make test REAL=double      double-precision build (gradient checks)
#   make BACKEND=cuda          CUDA build (Phase B) -> bin/cuda-float/train_cuda, bin/cuda-float/<app>, ...
#   make BACKEND=cuda MODE=debug   nvcc -G and a device sync after every kernel launch
#   make BACKEND=cuda sanitize     run the tests under compute-sanitizer --tool memcheck
#   make equiv                 ROADMAP §10 serial vs CUDA (EQUIV_B=cpu: serial vs serial)
#   make equiv EQUIV_B=mpi     serial at gB EQUIV_GB vs EQUIV_NP MPI ranks (EQUIV_B=mpi_cuda: CUDA + MPI)
#   make COMM=mpi              serial + MPI (Phase M) -> bin/mpi-float/train_mpi, bin/mpi-float/<app>
#   make COMM=mpi test         the suite as singletons (an MPI world of size 1, no mpirun)
#   make COMM=mpi test-mpi     tests/mpi/test_mpi_*.cpp at np = MPI_TEST_NP, via scripts/mpi_local.sh,
#                              then the expected-failure programs tests/mpi/xfail_mpi_*.cpp
#   make BACKEND=cuda COMM=mpi CUDA + MPI -> bin/mpi-cuda-float/train_mpi_cuda (compile only until M3.1)
#                              NVCC=, NVCC_CCBIN= (nvcc host compiler), CUDA_ARCH= (default sm_50),
#                              MPICXX= select the tools
#   make BACKEND=cuda ATTENTION=causal   causal-tile attention products (D-M17) -> bin/cuda-causal-float/
#                              (COMM=mpi: bin/mpi-cuda-causal-float/); the default is ATTENTION=cublas
#   make dist                  submission tarball (fails if Python files remain)
#   make MODE=profile          dev-only gprof build (release flags + -pg) -> bin/profile-float/
#   make clean
#
# Selection is compile-time only: BACKEND/COMM/REAL become -D macros checked by
# include/tslm/build_config.h, which #errors on missing or conflicting ones;
# unsupported combinations stop here with $(error).
# Each configuration builds into its own build/<tag>/ directory, so switching
# REAL or MODE never mixes object files.

BACKEND ?= cpu
COMM    ?= serial
REAL    ?= float
MODE    ?= release
# CUDA attention products (ROADMAP_MPI.md D-M17, M3.6): cublas (the default,
# D-B2) or causal (the B6.3 causal-tile products of
# src/ops/attention_causal_cuda.cu). Compile-time only: causal becomes
# -DTSLM_ATTENTION_CAUSAL and is part of the configuration tag, the target
# stamp and the app directory (bin/cuda-causal-<real>/, bin/mpi-cuda-causal-<real>/).
ATTENTION ?= cublas

# ---- validate values (combinations are checked by #error in build_config.h)
ifeq ($(filter $(BACKEND),cpu cuda),)
$(error BACKEND must be cpu or cuda (got '$(BACKEND)'))
endif
ifeq ($(filter $(COMM),serial mpi),)
$(error COMM must be serial or mpi (got '$(COMM)'))
endif
ifeq ($(filter $(REAL),float double),)
$(error REAL must be float or double (got '$(REAL)'))
endif
ifeq ($(filter $(MODE),release debug profile),)
$(error MODE must be release, debug or profile (got '$(MODE)'))
endif
ifeq ($(filter $(ATTENTION),cublas causal),)
$(error ATTENTION must be cublas or causal (got '$(ATTENTION)'))
endif
# Serial attention already computes only the causal triangle, so the option
# exists only for CUDA builds. `make equiv ATTENTION=causal` is the exception:
# equiv builds the serial side itself without ATTENTION (scripts/equiv.sh).
ifeq ($(BACKEND)-$(ATTENTION),cpu-causal)
ifneq ($(filter-out clean dist equiv,$(or $(MAKECMDGOALS),all)),)
$(error ATTENTION=causal selects the causal-tile CUDA attention; it needs BACKEND=cuda (serial attention is already triangular))
endif
endif

# ---- toolchain and flags
CXX      ?= g++
NVCC     ?= nvcc
MPICXX   ?= mpicxx

# Phase B/M toolchains. BACKEND=cuda compiles src/*/*_cuda.cu with $(NVCC);
# COMM=mpi compiles and links every host file with the MPI wrapper $(MPICXX)
# (ROADMAP_MPI.md §4.2; the .cu files never include <mpi.h> and keep nvcc).
# A missing tool stops make here with one message, before anything compiles.
ifneq ($(if $(MAKECMDGOALS),$(filter-out clean dist,$(MAKECMDGOALS)),all),)
ifeq ($(BACKEND),cuda)
ifeq ($(shell command -v $(NVCC) 2>/dev/null),)
$(error BACKEND=cuda needs the CUDA compiler '$(NVCC)' (CUDA toolkit 12.x; 13.x cannot target sm_50), which was not found; set NVCC=/path/to/nvcc)
endif
endif
ifeq ($(COMM),mpi)
ifeq ($(shell command -v $(MPICXX) 2>/dev/null),)
$(error COMM=mpi needs the MPI compiler wrapper '$(MPICXX)' (OpenMPI), which was not found; set MPICXX=/path/to/mpicxx)
endif
CXX := $(MPICXX)
endif
endif

# gprof under MPI would have every rank write the same gmon.out; profile the
# serial build instead (scripts/profile.sh) and MPI runs with docs/PROFILE_MPI.md.
ifeq ($(MODE)-$(COMM),profile-mpi)
$(error MODE=profile is the serial gprof build; it is not supported with COMM=mpi)
endif

# Multi-rank launch (ROADMAP_MPI.md §4.2; used by `make test-mpi` from M0.4,
# `make equiv EQUIV_B=mpi` from M2.3). The container adds --oversubscribe and
# the root-allow environment through scripts/mpi_local.sh, never here.
MPIRUN           ?= mpirun
MPIRUN_FLAGS     ?=
MPI_TEST_NP      ?= 2 4
MPI_TEST_TIMEOUT ?= 300

CXXSTD   := -std=c++17
WARN     := -Wall -Wextra -Wpedantic
CPPFLAGS := -Iinclude -MMD -MP \
            -DTSLM_BACKEND_$(shell echo $(BACKEND) | tr a-z A-Z) \
            -DTSLM_COMM_$(shell echo $(COMM) | tr a-z A-Z) \
            -DTSLM_REAL_$(shell echo $(REAL) | tr a-z A-Z) \
            -DTSLM_BUILD_MODE='"$(MODE)"' \
            $(if $(filter causal,$(ATTENTION)),-DTSLM_ATTENTION_CAUSAL)

ifeq ($(MODE),release)
# -O3 -march=native only; -ffast-math is forbidden (CLAUDE.md §1.5).
OPTFLAGS := -O3 -march=native
LDSAN    :=
else ifeq ($(MODE),profile)
# Dev-time profiling only (P7.2, scripts/profile.sh): the release flags plus
# gprof instrumentation. Never used by make test or make dist.
OPTFLAGS := -O3 -march=native -pg
LDSAN    := -pg
else ifeq ($(BACKEND),cuda)
# CUDA debug: no ASan/UBSan (they are not mixed with the CUDA runtime; use
# `make BACKEND=cuda sanitize` for device memory errors).
OPTFLAGS := -O0 -g -fno-omit-frame-pointer
LDSAN    :=
else
OPTFLAGS := -O0 -g -fsanitize=address,undefined -fno-sanitize-recover=undefined -fno-omit-frame-pointer
LDSAN    := -fsanitize=address,undefined
endif

CXXFLAGS := $(CXXSTD) $(OPTFLAGS) $(WARN)
LDFLAGS  := $(LDSAN)
LDLIBS   :=

# ---- CUDA (BACKEND=cuda; ROADMAP_CUDA.md §4.2, D-B1, D-B4)
# nvcc compiles src/*/*_cuda.cu; host .cpp files keep $(CXX) and the flags
# above. No --use_fast_math (D-B4). Release keeps -lineinfo for profilers;
# MODE=debug uses -G (device debug info, which overrides -lineinfo: nvcc warns
# if both are given) and TSLM_CUDA_DEBUG_SYNC, which makes every kernel
# launch check synchronise (src/ops/cuda_common.cuh). Apps and tests are
# linked by $(CXX) against the toolkit's shared cuBLAS and runtime, with an
# rpath to the toolkit's lib64 so the binaries run without LD_LIBRARY_PATH.
# NVCC_CCBIN (default empty) is nvcc's host compiler (-ccbin): nvcc 12.9
# rejects gcc > 14, so a machine whose system gcc is newer points it at a
# gcc 14 (docs/DECISIONS.md, B0.1). It is part of NVCCFLAGS, so it reaches
# the target stamp and the manifest.
CUDA_ARCH  ?= sm_50
NVCC_CCBIN ?=
comma      := ,
ifeq ($(BACKEND),cuda)
ifeq ($(MODE),profile)
$(error MODE=profile is the serial gprof build; profile CUDA builds with nsys/ncu (docs/PROFILE_CUDA.md))
endif
NVCCFLAGS := $(if $(NVCC_CCBIN),-ccbin $(NVCC_CCBIN) )-std=c++17 -arch=$(CUDA_ARCH) -Wno-deprecated-gpu-targets -Xcompiler -Wall,-Wextra
ifeq ($(MODE),debug)
NVCCFLAGS += -O0 -g -G -DTSLM_CUDA_DEBUG_SYNC
else
NVCCFLAGS += -O3 -lineinfo
endif
CUDA_HOME   ?= $(patsubst %/bin/,%,$(dir $(realpath $(shell command -v $(NVCC) 2>/dev/null))))
CUDA_LIBDIR := $(wildcard $(CUDA_HOME)/lib64)
LDLIBS      += $(if $(CUDA_LIBDIR),-L$(CUDA_LIBDIR) -Wl$(comma)-rpath$(comma)$(CUDA_LIBDIR)) -lcublas -lcudart
NVCC_VERSION := $(shell $(NVCC) --version 2>/dev/null | grep -o 'release [0-9.]*, V[0-9.]*')
endif
COMPUTE_SANITIZER ?= compute-sanitizer
# make sanitize, racecheck run on test_equiv_ops (B5.3, docs/DECISIONS.md):
# cuBLAS's GEMM kernels are excluded by name (racecheck flags hazards inside
# cuBLAS sgemm, which this project cannot change), and the sweep is capped at
# the debug work cap, 2^25 (racecheck at full size is impractically slow).
# RACECHECK_EXCLUDE= (empty) checks every kernel; RACECHECK_WORK_CAP=1e18 runs
# the full sweep. The exclusion is a substring match, so it also skips our
# own gemm_tiled_kernel (B2.3) and gemm_tiled_batched_kernel (B6.3); sanitize
# stage 4 racechecks those with no exclusion in test_matmul_tiled_cuda and
# test_attention_causal_cuda, which call no cuBLAS.
RACECHECK_EXCLUDE  ?= kns=gemm
RACECHECK_WORK_CAP ?= 33554432

# ---- output locations
# ATTENTION=causal adds -causal (D-M17); the default tag is unchanged.
ATTN_TAG  := $(if $(filter causal,$(ATTENTION)),-causal)
CFG_TAG   := $(MODE)-$(BACKEND)-$(COMM)-$(REAL)$(ATTN_TAG)
BUILD_DIR := build/$(CFG_TAG)

# Code-generation target stamp: with -march=native the objects are specific
# to the CPU that compiled them, and make cannot see a CPU change by itself
# (this container moved between CPUs once; docs/DECISIONS.md). The stamp
# holds a checksum of the compiler's predefined macros under the actual flags
# (instruction-set and tuning macros such as __AVX512F__ and __tune_<cpu>__
# appear there). EVERY object depends on it (the %.o rule below), so a
# different CPU, compiler or flag set rebuilds everything. Defined here, before
# that rule, because make expands rule prerequisites when it reads them.
TARGET_ID    := $(shell $(CXX) $(CXXFLAGS) -dM -E -x c++ - </dev/null 2>/dev/null | cksum | cut -d' ' -f1)
# CUDA builds add the nvcc version, CUDA_ARCH and the nvcc flags, so a
# different toolkit or GPU target also rebuilds everything (ROADMAP_CUDA §4.2).
ifeq ($(BACKEND),cuda)
TARGET_ID    := $(TARGET_ID) $(shell $(NVCC) --version 2>/dev/null | cksum | cut -d' ' -f1) $(NVCCFLAGS)
endif
# MPI builds add the wrapper's underlying command line (--showme for OpenMPI,
# -show for MPICH) and the MPI library version, so a different MPI rebuilds
# everything (ROADMAP_MPI.md §4.2).
ifeq ($(COMM),mpi)
TARGET_ID    := $(TARGET_ID) mpi:$(shell { $(MPICXX) --showme 2>/dev/null || $(MPICXX) -show 2>/dev/null; \
                  ompi_info --version 2>/dev/null | head -n 1; } | cksum | cut -d' ' -f1)
endif
# The attention mode (D-M17) is in the tag already; record it in the stamp too.
TARGET_ID    := $(TARGET_ID) attention:$(ATTENTION)
TARGET_STAMP := $(BUILD_DIR)/target.stamp
# App directories (ROADMAP §4.1, ROADMAP_CUDA §4.2, ROADMAP_MPI D-M6). The
# release float serial CPU build puts apps in bin/; every other serial CPU
# mode/precision gets bin/<mode>-<real>/. The other builds never share a
# directory with it or with each other: bin/<prefix><real>/ for release and
# bin/<prefix><mode>-<real>/ otherwise, with the prefix cuda- (CUDA),
# mpi- (CPU + MPI) or mpi-cuda- (CUDA + MPI), followed by causal- with
# ATTENTION=causal (D-M17): bin/cuda-causal-float/, bin/mpi-cuda-causal-debug-double/.
# bin_dir(MODE,BACKEND,COMM,REAL,ATTENTION):
bin_prefix = $(if $(filter cuda-serial,$(1)-$(2)),cuda-,$(if $(filter cpu-mpi,$(1)-$(2)),mpi-,mpi-cuda-))$(if $(filter causal,$(3)),causal-)
bin_dir    = $(if $(filter cpu-serial,$(2)-$(3)),$(if $(filter release-float,$(1)-$(4)),bin,bin/$(1)-$(4)),bin/$(call bin_prefix,$(2),$(3),$(5))$(if $(filter release,$(1)),,$(1)-)$(4))
BIN_DIR   := $(call bin_dir,$(MODE),$(BACKEND),$(COMM),$(REAL),$(ATTENTION))
# Check, on every make run, that no two configurations (every MODE x BACKEND
# x COMM x REAL, and both attention modes of the CUDA builds, including ones
# make refuses) share an app directory.
ALL_CFGS     := $(foreach m,release debug profile,$(foreach b,cpu cuda,$(foreach c,serial mpi,$(foreach r,float double,$(m):$(b):$(c):$(r):cublas $(if $(filter cuda,$(b)),$(m):$(b):$(c):$(r):causal)))))
ALL_BIN_DIRS := $(foreach x,$(ALL_CFGS),$(call bin_dir,$(word 1,$(subst :, ,$(x))),$(word 2,$(subst :, ,$(x))),$(word 3,$(subst :, ,$(x))),$(word 4,$(subst :, ,$(x))),$(word 5,$(subst :, ,$(x)))))
ifneq ($(words $(ALL_BIN_DIRS)),$(words $(sort $(ALL_BIN_DIRS))))
$(error Makefile: two configurations share an app directory: $(ALL_BIN_DIRS))
endif

ifeq ($(BACKEND)-$(COMM),cpu-serial)
TRAIN_SUFFIX := serial
else ifeq ($(BACKEND)-$(COMM),cuda-serial)
TRAIN_SUFFIX := cuda
else ifeq ($(BACKEND)-$(COMM),cpu-mpi)
TRAIN_SUFFIX := mpi
else
TRAIN_SUFFIX := mpi_cuda
endif

# ---- sources
# Library = every src/*/*.cpp. Files named *_cpu/*_cuda/*_serial/*_mpi.cpp are
# implementation-specific and only compiled when their BACKEND/COMM is selected.
VARIANT_PATTERNS := %_cpu.cpp %_cuda.cpp %_serial.cpp %_mpi.cpp
ALL_LIB_SRCS     := $(wildcard src/*/*.cpp)
LIB_SRCS := $(filter-out $(VARIANT_PATTERNS),$(ALL_LIB_SRCS)) \
            $(filter %_$(BACKEND).cpp %_$(COMM).cpp,$(ALL_LIB_SRCS))
LIB_OBJS := $(LIB_SRCS:%.cpp=$(BUILD_DIR)/%.o)
# CUDA sources (*_cuda.cu) only in BACKEND=cuda builds, compiled by $(NVCC).
CU_SRCS  := $(if $(filter cuda,$(BACKEND)),$(wildcard src/*/*_cuda.cu))
LIB_OBJS += $(CU_SRCS:%.cu=$(BUILD_DIR)/%.o)
LIB      := $(BUILD_DIR)/libtslm.a

APP_SRCS := $(wildcard apps/*.cpp)
APP_BINS := $(foreach s,$(APP_SRCS),$(BIN_DIR)/$(if $(filter apps/train.cpp,$(s)),train_$(TRAIN_SUFFIX),$(basename $(notdir $(s)))))

TEST_SRCS := $(wildcard tests/test_*.cpp)
TEST_BINS := $(TEST_SRCS:tests/%.cpp=$(BUILD_DIR)/tests/%)
# Tests of CUDA-internal code (tests/test_*_cuda.cu, e.g. the cuBLAS wrappers,
# B2.1) exist only in BACKEND=cuda builds and are compiled by $(NVCC); see
# docs/DECISIONS.md (B2.1).
TEST_CU_SRCS := $(if $(filter cuda,$(BACKEND)),$(wildcard tests/test_*_cuda.cu))
TEST_BINS    += $(TEST_CU_SRCS:tests/%.cu=$(BUILD_DIR)/tests/%)
# Multi-rank programs (ROADMAP_MPI.md §6.2; MPI builds only): tests/mpi/
# test_mpi_*.cpp, with *_cuda* programs only in BACKEND=cuda builds.
MPI_TEST_SRCS := $(if $(filter mpi,$(COMM)),$(filter-out $(if $(filter cuda,$(BACKEND)),,tests/mpi/%_cuda.cpp),$(wildcard tests/mpi/test_mpi_*.cpp)))
MPI_TEST_BINS := $(MPI_TEST_SRCS:tests/%.cpp=$(BUILD_DIR)/tests/%)
# Expected-failure programs (M1.4): each tests/mpi/xfail_mpi_<name>.cpp must
# exit non-zero (not by timeout) with the text of its "// expect-failure:
# <text>" line in the launch output, e.g. a CHECK that must abort every rank.
MPI_XFAIL_SRCS := $(if $(filter mpi,$(COMM)),$(filter-out $(if $(filter cuda,$(BACKEND)),,tests/mpi/%_cuda.cpp),$(wildcard tests/mpi/xfail_mpi_*.cpp)))
MPI_XFAIL_BINS := $(MPI_XFAIL_SRCS:tests/%.cpp=$(BUILD_DIR)/tests/%)

# ASan/UBSan under MPI (MODE=debug COMM=mpi): OpenMPI's own allocations made
# inside MPI_Init and by its PMIx/libevent threads are reported as leaks. The
# reviewed suppression file names only MPI-internal libraries (see its
# header); never one of our frames. fast_unwind_on_malloc=0: the default
# frame-pointer unwinder loses the stack inside OpenMPI's dlopen'ed plugins
# and libevent thread (a 2-frame stack ending in _rtld_global), so no
# suppression can match it; the slower full unwinder records the real frames
# (docs/DECISIONS.md, M0.4).
ifeq ($(MODE)-$(COMM),debug-mpi)
SAN_ENV := LSAN_OPTIONS=suppressions=$(CURDIR)/tests/mpi/lsan.supp:print_suppressions=0 ASAN_OPTIONS=fast_unwind_on_malloc=0
endif

.PHONY: all test test-mpi debug sanitize equiv dist clean
# Keep intermediate objects (e.g. test .o files) so rebuilds stay incremental.
.SECONDARY:
.DEFAULT_GOAL := all

all: $(LIB) $(APP_BINS)

# Tests run from the repo root (golden files are referenced as tests/golden/...).
test: $(TEST_BINS)
	@mkdir -p $(BUILD_DIR)/tests/tmp; export TSLM_TEST_TMPDIR=$(BUILD_DIR)/tests/tmp $(SAN_ENV); \
	pass=0; fail=0; failed=""; \
	for t in $(TEST_BINS); do \
	  echo "== $$t"; \
	  if ./$$t; then pass=$$((pass+1)); else fail=$$((fail+1)); failed="$$failed $$t"; fi; \
	done; \
	echo "== [$(CFG_TAG)] $$pass passed, $$fail failed"; \
	if [ $$fail -ne 0 ]; then echo "FAILED:$$failed"; exit 1; fi

# The multi-rank suite (ROADMAP_MPI.md §4.2, D-M15): every program at every
# world size in MPI_TEST_NP, launched by scripts/mpi_local.sh (timeout
# MPI_TEST_TIMEOUT; on OpenMPI's mpirun --tag-output, plus --oversubscribe
# outside Slurm; the root-allow variables only when run as root). MPIRUN and
# MPIRUN_FLAGS pass through. A timeout (deadlock) is reported as TIMEOUT.
# Expected-failure programs follow at each world size; their output goes to
# $(BUILD_DIR)/tests/tmp/<name>_np<n>.log, and a pass prints the matching line.
test-mpi: $(MPI_TEST_BINS) $(MPI_XFAIL_BINS)
	@if [ "$(COMM)" != mpi ]; then echo "make test-mpi needs COMM=mpi"; exit 1; fi
	@if [ -z "$(MPI_TEST_BINS)" ]; then echo "make test-mpi: no tests/mpi/test_mpi_*.cpp programs"; exit 1; fi
	@mkdir -p $(BUILD_DIR)/tests/tmp; export TSLM_TEST_TMPDIR=$(BUILD_DIR)/tests/tmp $(SAN_ENV); \
	pass=0; fail=0; failed=""; \
	for n in $(MPI_TEST_NP); do \
	  for t in $(MPI_TEST_BINS); do \
	    echo "== $$t (np $$n)"; \
	    MPIRUN='$(MPIRUN)' MPIRUN_FLAGS='$(MPIRUN_FLAGS)' MPI_TIMEOUT=$(MPI_TEST_TIMEOUT) \
	      scripts/mpi_local.sh -np $$n ./$$t; rc=$$?; \
	    if [ $$rc -eq 0 ]; then pass=$$((pass+1)); \
	    else fail=$$((fail+1)); \
	      if [ $$rc -eq 124 ]; then failed="$$failed $$t(np $$n: TIMEOUT after $(MPI_TEST_TIMEOUT) s)"; \
	      else failed="$$failed $$t(np $$n: exit $$rc)"; fi; fi; \
	  done; \
	  for t in $(MPI_XFAIL_BINS); do \
	    name=$$(basename $$t); src=tests/mpi/$$name.cpp; log=$(BUILD_DIR)/tests/tmp/$$name.np$$n.log; \
	    exp=$$(sed -n 's|^// expect-failure: ||p' $$src | head -n 1); \
	    echo "== $$t (np $$n, expected to fail with: $$exp)"; \
	    MPIRUN='$(MPIRUN)' MPIRUN_FLAGS='$(MPIRUN_FLAGS)' MPI_TIMEOUT=$(MPI_TEST_TIMEOUT) \
	      scripts/mpi_local.sh -np $$n ./$$t > $$log 2>&1; rc=$$?; \
	    if [ -z "$$exp" ]; then fail=$$((fail+1)); failed="$$failed $$t(no expect-failure line in $$src)"; \
	    elif [ $$rc -eq 124 ]; then fail=$$((fail+1)); failed="$$failed $$t(np $$n: TIMEOUT after $(MPI_TEST_TIMEOUT) s)"; \
	    elif [ $$rc -ne 0 ] && grep -qF -- "$$exp" $$log; then pass=$$((pass+1)); \
	      echo "  [ ok ] failed as expected (exit $$rc): $$(grep -F -m 1 -- "$$exp" $$log)"; \
	    else fail=$$((fail+1)); failed="$$failed $$t(np $$n: exit $$rc without the expected failure, see $$log)"; \
	      tail -n 20 $$log; fi; \
	  done; \
	done; \
	echo "== [$(CFG_TAG) test-mpi, np $(MPI_TEST_NP)] $$pass passed, $$fail failed"; \
	if [ $$fail -ne 0 ]; then echo "FAILED:$$failed"; exit 1; fi

debug:
	$(MAKE) MODE=debug all test

# ROADMAP §10 cross-version protocol (B0.5; ROADMAP_CUDA §6.2): serial vs
# CUDA (EQUIV_B=cuda, the default; run on the GPU machine) or serial vs
# serial (EQUIV_B=cpu, a tooling check where every error must be 0). Builds
# what it needs itself; see scripts/equiv.sh. NVCC, NVCC_CCBIN and CUDA_ARCH
# reach the CUDA build. EQUIV_B=mpi / mpi_cuda (M2.3; ROADMAP_MPI §6.3):
# serial at global batch EQUIV_GB vs EQUIV_NP ranks at EQUIV_GB / EQUIV_NP,
# launched through scripts/mpi_local.sh with MPIRUN and MPIRUN_FLAGS.
# ATTENTION=causal (M3.6, D-M17) selects the causal-tile build for a CUDA
# side b (cuda, mpi_cuda); side a stays the serial build.
EQUIV_B  ?= cuda
EQUIV_NP ?= 4
EQUIV_GB ?= 32
equiv:
	EQUIV_B=$(EQUIV_B) EQUIV_NP=$(EQUIV_NP) EQUIV_GB=$(EQUIV_GB) MPIRUN=$(MPIRUN) MPIRUN_FLAGS="$(MPIRUN_FLAGS)" \
	  ATTENTION=$(ATTENTION) \
	  NVCC=$(NVCC) CUDA_ARCH=$(CUDA_ARCH) NVCC_CCBIN=$(NVCC_CCBIN) scripts/equiv.sh

# CUDA only (ROADMAP_CUDA §4.2, §6 item 6; B5.3):
#   1. every test binary under compute-sanitizer memcheck;
#   2. test_equiv_ops under synccheck (full sweep);
#   3. test_equiv_ops under racecheck (RACECHECK_EXCLUDE, RACECHECK_WORK_CAP
#      above; warnings count as failures too: --racecheck-report all);
#   4. test_matmul_tiled_cuda and test_attention_causal_cuda under racecheck
#      with no exclusion: the bespoke GEMMs of B2.3 and B6.3, which stage 3's
#      "gemm" exclusion skips (neither test calls cuBLAS).
# All four run; the target fails at the end if any failed.
# --require-cuda-init no: host-only tests (tokenizer, rng, config, ...) never
# call CUDA, and compute-sanitizer would otherwise fail them with exit 255.
# With that flag, compute-sanitizer 2025.2 exits 0 when a test aborts before
# its first CUDA call (it only prints "========= Error: process didn't
# terminate successfully"), so a run also fails on any "========= Error"
# line or any non-zero "... SUMMARY: <n>" line in its output, not only on a
# non-zero exit (docs/DECISIONS.md, B0.2). The synccheck and racecheck runs
# must also print at least one "SUMMARY: 0" line (one per process: the
# sweeps run in forked children).
sanitize: $(TEST_BINS)
	@if [ "$(BACKEND)" != cuda ]; then echo "make sanitize needs BACKEND=cuda (CPU builds: make debug)"; exit 1; fi
	@command -v $(COMPUTE_SANITIZER) >/dev/null || { echo "make sanitize: '$(COMPUTE_SANITIZER)' not found (set COMPUTE_SANITIZER=)"; exit 1; }
	@mkdir -p $(BUILD_DIR)/tests/tmp; export TSLM_TEST_TMPDIR=$(BUILD_DIR)/tests/tmp; \
	log=$(BUILD_DIR)/tests/sanitize.log; pass=0; fail=0; failed=""; \
	clean_log() { ! grep -q '^========= Error' $$log && ! grep -Eq '^=========.*SUMMARY: [1-9]' $$log; }; \
	for t in $(TEST_BINS); do \
	  echo "== $$t (memcheck)"; \
	  $(COMPUTE_SANITIZER) --tool memcheck --require-cuda-init no --error-exitcode 99 ./$$t > $$log 2>&1; rc=$$?; cat $$log; \
	  if [ $$rc -eq 0 ] && clean_log; then pass=$$((pass+1)); else fail=$$((fail+1)); failed="$$failed $$t"; fi; \
	done; \
	echo "== [$(CFG_TAG) memcheck] $$pass passed, $$fail failed"; \
	eq=$(BUILD_DIR)/tests/test_equiv_ops; \
	echo "== $$eq (synccheck, full sweep)"; \
	$(COMPUTE_SANITIZER) --tool synccheck --error-exitcode 99 ./$$eq > $$log 2>&1; rc=$$?; cat $$log; \
	if [ $$rc -eq 0 ] && clean_log && grep -q '^=========.*SUMMARY: 0' $$log; then res=passed; else res=FAILED; fail=$$((fail+1)); failed="$$failed $$eq(synccheck)"; fi; \
	echo "== [$(CFG_TAG) synccheck] test_equiv_ops $$res"; \
	echo "== $$eq (racecheck, TSLM_EQUIV_WORK_CAP=$(RACECHECK_WORK_CAP), excluded kernels: $(or $(RACECHECK_EXCLUDE),none))"; \
	TSLM_EQUIV_WORK_CAP=$(RACECHECK_WORK_CAP) $(COMPUTE_SANITIZER) --tool racecheck --racecheck-report all \
	  $(if $(RACECHECK_EXCLUDE),--kernel-name-exclude $(RACECHECK_EXCLUDE)) --error-exitcode 99 ./$$eq > $$log 2>&1; rc=$$?; cat $$log; \
	if [ $$rc -eq 0 ] && clean_log && grep -q '^=========.*SUMMARY: 0' $$log; then res=passed; else res=FAILED; fail=$$((fail+1)); failed="$$failed $$eq(racecheck)"; fi; \
	echo "== [$(CFG_TAG) racecheck] test_equiv_ops $$res"; \
	for tl in $(BUILD_DIR)/tests/test_matmul_tiled_cuda $(BUILD_DIR)/tests/test_attention_causal_cuda; do \
	  echo "== $$tl (racecheck, no kernels excluded)"; \
	  $(COMPUTE_SANITIZER) --tool racecheck --racecheck-report all --error-exitcode 99 ./$$tl > $$log 2>&1; rc=$$?; cat $$log; \
	  if [ $$rc -eq 0 ] && clean_log && grep -q '^=========.*SUMMARY: 0' $$log; then res=passed; else res=FAILED; fail=$$((fail+1)); failed="$$failed $$tl(racecheck)"; fi; \
	  echo "== [$(CFG_TAG) racecheck] $$(basename $$tl) $$res"; \
	done; \
	if [ $$fail -ne 0 ]; then echo "FAILED:$$failed"; exit 1; fi

# ---- build rules
$(BUILD_DIR)/%.o: %.cpp $(TARGET_STAMP)
	@mkdir -p $(dir $@)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -c $< -o $@

# nvcc gets the same -I/-D selection flags and its own NVCCFLAGS (above);
# -MT names the object in the .d file (nvcc would write only its basename).
$(BUILD_DIR)/%.o: %.cu $(TARGET_STAMP)
	@mkdir -p $(dir $@)
	$(NVCC) $(CPPFLAGS) -MT $@ $(NVCCFLAGS) -c $< -o $@

# ---- build facts for runs/<name>/manifest.txt (src/train/manifest.cpp only).
# The git hash ("-dirty" if tracked files differ from HEAD, "unknown" outside a
# git checkout) and the compiler flags go to that one object, so a new commit
# rebuilds only it. build_info.txt is rewritten only when the facts change and
# manifest.o depends on it.
GIT_HASH    := $(shell h=$$(git rev-parse --short=12 HEAD 2>/dev/null) || h=unknown; \
                 if [ "$$h" != unknown ] && ! git diff --quiet HEAD -- 2>/dev/null; then h=$$h-dirty; fi; echo $$h)
BUILD_INFO  := $(GIT_HASH) | $(CXX) $(CXXFLAGS)$(if $(NVCCFLAGS), | $(NVCC) $(NVCC_VERSION) $(NVCCFLAGS))
BUILD_STAMP := $(BUILD_DIR)/build_info.txt

# Skipped when the only goals are clean/dist (no build happens then).
ifneq ($(if $(MAKECMDGOALS),$(filter-out clean dist,$(MAKECMDGOALS)),all),)
$(shell mkdir -p $(BUILD_DIR); [ "$$(cat $(BUILD_STAMP) 2>/dev/null)" = '$(BUILD_INFO)' ] || printf '%s' '$(BUILD_INFO)' > $(BUILD_STAMP))
$(shell [ "$$(cat $(TARGET_STAMP) 2>/dev/null)" = '$(TARGET_ID)' ] || printf '%s' '$(TARGET_ID)' > $(TARGET_STAMP))
endif
MANIFEST_OBJ := $(BUILD_DIR)/src/train/manifest.o
$(MANIFEST_OBJ): $(BUILD_STAMP)
$(MANIFEST_OBJ): CPPFLAGS += -DTSLM_GIT_HASH='"$(GIT_HASH)"' -DTSLM_CXX='"$(CXX)"' -DTSLM_CXXFLAGS='"$(CXXFLAGS)"'
ifeq ($(BACKEND),cuda)
$(MANIFEST_OBJ): CPPFLAGS += -DTSLM_NVCC='"$(NVCC) $(NVCC_VERSION)"' -DTSLM_NVCCFLAGS='"$(NVCCFLAGS)"'
endif

$(LIB): $(LIB_OBJS)
	@mkdir -p $(dir $@)
	rm -f $@
	ar rcs $@ $^

$(BIN_DIR)/train_$(TRAIN_SUFFIX): $(BUILD_DIR)/apps/train.o $(LIB)
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) $(LDFLAGS) $^ $(LDLIBS) -o $@

$(BIN_DIR)/%: $(BUILD_DIR)/apps/%.o $(LIB)
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) $(LDFLAGS) $^ $(LDLIBS) -o $@

$(BUILD_DIR)/tests/%: $(BUILD_DIR)/tests/%.o $(LIB)
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) $(LDFLAGS) $^ $(LDLIBS) -o $@

# ---- reference kernels for tests/test_equiv_ops (B0.4; ROADMAP_CUDA §6.2).
# The serial kernels src/ops/*_cpu.cpp are compiled a second time, with the
# same compiler and flags as the CPU build plus -Dops=ops_ref, into
# build/<tag>/ref/: a build rule only, no source change. The resulting
# tslm::ops_ref::* are the serial kernels, in every build (in the CPU build
# they are the same code as tslm::ops, so the test passes trivially). Their
# declarations come from ops_ref.h, generated from include/tslm/ops.h by
# renaming its namespace (ops.h is #pragma once, so it cannot be included a
# second time under the macro); the rule fails unless exactly one namespace
# line was renamed. Linked only into test_equiv_ops.
REF_SRCS := $(wildcard src/ops/*_cpu.cpp)
REF_OBJS := $(REF_SRCS:%.cpp=$(BUILD_DIR)/ref/%.o)
REF_LIB  := $(BUILD_DIR)/ref/libtslm_ref.a
REF_HDR  := $(BUILD_DIR)/ref/tslm_ref/ops_ref.h

$(BUILD_DIR)/ref/%.o: %.cpp $(TARGET_STAMP)
	@mkdir -p $(dir $@)
	$(CXX) $(CPPFLAGS) -Dops=ops_ref $(CXXFLAGS) -c $< -o $@

$(REF_LIB): $(REF_OBJS)
	rm -f $@
	ar rcs $@ $^

$(REF_HDR): include/tslm/ops.h
	@mkdir -p $(dir $@)
	sed -e 's|^namespace ops {$$|namespace ops_ref {  // generated from include/tslm/ops.h (Makefile, B0.4)|' \
	    -e 's|^}  // namespace ops$$|}  // namespace ops_ref|' $< > $@.tmp
	@[ "$$(grep -c '^namespace ops_ref {' $@.tmp)" = 1 ] && ! grep -q '^namespace ops {' $@.tmp || \
	  { echo "ops_ref.h: expected exactly one 'namespace ops {' line in $<"; rm -f $@.tmp; exit 1; }
	mv $@.tmp $@

# test_comm_device (B7.1) asks the CUDA runtime whether the pointers handed to
# comm.h are device memory: its host compile needs the toolkit's headers
# (the link already has -lcudart).
ifeq ($(BACKEND),cuda)
$(BUILD_DIR)/tests/test_comm_device.o: CPPFLAGS += -I$(CUDA_HOME)/include
$(BUILD_DIR)/tests/mpi/test_mpi_device_cuda.o: CPPFLAGS += -I$(CUDA_HOME)/include
endif

$(BUILD_DIR)/tests/test_equiv_ops.o: CPPFLAGS += -I$(BUILD_DIR)/ref
$(BUILD_DIR)/tests/test_equiv_ops.o: $(REF_HDR)
$(BUILD_DIR)/tests/test_equiv_ops: $(BUILD_DIR)/tests/test_equiv_ops.o $(REF_LIB) $(LIB)
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) $(LDFLAGS) $^ $(LDLIBS) -o $@

# ---- submission tarball (ROADMAP §5): excludes dev_only/, data/, runs/ and
# build products, plus every *.pdf (the reference papers/proposal are not part
# of the submission); refuses to package if Python artifacts remain in the tree.
DIST_DIR     := dist
DIST_NAME    := tslm
DIST_EXCLUDE := ./.git ./dev_only ./data ./runs ./build ./bin ./$(DIST_DIR)
DIST_EXCLUDE_PATTERNS := '*.pdf'

dist:
	@bad=$$(find . \( $(foreach d,$(DIST_EXCLUDE),-path $(d) -o) -false \) -prune -o \
	         -type f \( -name '*.py' -o -name '*.ipynb' -o -name 'requirements*.txt' \) -print); \
	if [ -n "$$bad" ]; then echo "make dist: Python files outside dev_only/:"; echo "$$bad"; exit 1; fi
	@mkdir -p $(DIST_DIR)
	tar -czf $(DIST_DIR)/$(DIST_NAME).tar.gz $(foreach d,$(DIST_EXCLUDE),--exclude=$(d)) \
	    $(foreach p,$(DIST_EXCLUDE_PATTERNS),--exclude=$(p)) --transform 's,^\.,$(DIST_NAME),' .
	@if tar -tzf $(DIST_DIR)/$(DIST_NAME).tar.gz | grep -E '(\.py|\.ipynb|\.pdf|/requirements[^/]*\.txt)$$|/dev_only/'; then \
	  echo "make dist: forbidden files in tarball"; rm -f $(DIST_DIR)/$(DIST_NAME).tar.gz; exit 1; fi
	@echo "wrote $(DIST_DIR)/$(DIST_NAME).tar.gz"

clean:
	rm -rf build bin $(DIST_DIR)

-include $(LIB_OBJS:.o=.d) $(REF_OBJS:.o=.d) $(TEST_BINS:=.d) $(MPI_TEST_BINS:=.d) $(MPI_XFAIL_BINS:=.d) $(APP_SRCS:%.cpp=$(BUILD_DIR)/%.d)
