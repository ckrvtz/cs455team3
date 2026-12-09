// build_config.h: compile-time build selection (ROADMAP §4.1, CLAUDE.md §4.10).
//
// The Makefile passes exactly one macro from each group:
//   backend: TSLM_BACKEND_CPU   | TSLM_BACKEND_CUDA
//   comm:    TSLM_COMM_SERIAL   | TSLM_COMM_MPI
//   real:    TSLM_REAL_FLOAT    | TSLM_REAL_DOUBLE
// and, in CUDA builds with ATTENTION=causal only, TSLM_ATTENTION_CAUSAL
// (ROADMAP_MPI.md D-M17: ops::attention_* run the B6.3 causal-tile products).
// Missing or conflicting selections fail at build time
// with #error (never at runtime). Selection is compile-time only; there is no
// virtual dispatch. This header must stay nvcc-compatible plain C++17.
#pragma once

// ---- exactly one per group ------------------------------------------------
#if defined(TSLM_BACKEND_CPU) + defined(TSLM_BACKEND_CUDA) != 1
#error "tslm: define exactly one of TSLM_BACKEND_CPU / TSLM_BACKEND_CUDA (use the Makefile: BACKEND=cpu|cuda)"
#endif
#if defined(TSLM_COMM_SERIAL) + defined(TSLM_COMM_MPI) != 1
#error "tslm: define exactly one of TSLM_COMM_SERIAL / TSLM_COMM_MPI (use the Makefile: COMM=serial|mpi)"
#endif
#if defined(TSLM_REAL_FLOAT) + defined(TSLM_REAL_DOUBLE) != 1
#error "tslm: define exactly one of TSLM_REAL_FLOAT / TSLM_REAL_DOUBLE (use the Makefile: REAL=float|double)"
#endif
#if defined(TSLM_ATTENTION_CAUSAL) && !defined(TSLM_BACKEND_CUDA)
#error "tslm: TSLM_ATTENTION_CAUSAL needs TSLM_BACKEND_CUDA (use the Makefile: BACKEND=cuda ATTENTION=causal)"
#endif

// Every BACKEND x COMM x REAL combination is supported (the COMM=mpi guards
// were removed in M0.3, ROADMAP_MPI.md §4.2). Combinations the Makefile does
// not support (MODE=profile with BACKEND=cuda or COMM=mpi) stop make with
// $(error) before anything compiles.

namespace tslm {

#if defined(TSLM_BACKEND_CUDA)
constexpr const char* BUILD_BACKEND = "cuda";
#else
constexpr const char* BUILD_BACKEND = "cpu";
#endif

#if defined(TSLM_COMM_MPI)
constexpr const char* BUILD_COMM = "mpi";
#else
constexpr const char* BUILD_COMM = "serial";
#endif

#if defined(TSLM_REAL_DOUBLE)
constexpr bool REAL_IS_DOUBLE = true;
constexpr const char* BUILD_REAL = "double";
#else
constexpr bool REAL_IS_DOUBLE = false;
constexpr const char* BUILD_REAL = "float";
#endif

// Attention products of the CUDA builds (D-M17): "cublas" (default, D-B2) or
// "causal" (B6.3 causal-tile). CPU builds: "triangular" (serial attention
// computes only the causal triangle, attention_cpu.cpp).
#if defined(TSLM_ATTENTION_CAUSAL)
constexpr const char* BUILD_ATTENTION = "causal";
#elif defined(TSLM_BACKEND_CUDA)
constexpr const char* BUILD_ATTENTION = "cublas";
#else
constexpr const char* BUILD_ATTENTION = "triangular";
#endif

// Human-readable build tag, e.g. "backend=cpu comm=serial real=float mode=release";
// CUDA builds append " attention=cublas" or " attention=causal" (D-M17), so
// every manifest, eval and samples header records the mode.
// Intended for run manifests and benchmark CSVs.
const char* build_description();

}  // namespace tslm
