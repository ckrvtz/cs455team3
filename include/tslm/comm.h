// comm.h: collectives shim (ROADMAP §4.2, §4.5, CLAUDE.md §4.4).
//
// Every inter-process operation goes through these functions; <mpi.h> is
// included only in src/comm/comm_mpi.cpp (Phase M). The serial
// implementation (comm_serial.cpp) is one process: rank 0, size 1, and all
// collectives leave the data unchanged.
//
// Semantics (identical in every implementation):
//   comm_init(&argc, &argv)   once, before any other comm_* call. It takes
//                             pointers because MPI_Init may edit argv.
//   comm_rank(), comm_size()  this process's rank in [0, size), world size.
//   comm_local_rank()         this process's rank among the ranks on its
//                             node, in [0, ranks on node); 0 in the serial
//                             comm. Apps pass it to dev_init (CLAUDE.md
//                             §4.13). Added in Phase M (T-M1, D-M5).
//   comm_broadcast(p, n, root)          p[0..n) on every rank := root's p[0..n)
//   comm_allreduce_avg(p, n)            p[i] := (sum over ranks of p[i]) / size
//   comm_allreduce_sum_double(p, n)     p[i] := sum over ranks of p[i]
//                                       (host doubles: loss sums, sq norms)
//   comm_barrier()
//   comm_finalize()           once, at exit; no comm_* call afterwards.
// Every function except comm_init is valid only between comm_init and
// comm_finalize.
// real_t buffers may be device pointers in CUDA builds (Phase M, staged
// through one host buffer, B7.1).
// Step order (CLAUDE.md §4.7): zero_grads -> forward -> backward ->
// comm_allreduce_avg(grads) -> clip -> AdamW.
#pragma once

#include <cstddef>

#include "tslm/common.h"

namespace tslm {

void comm_init(int* argc, char*** argv);
int comm_rank();
int comm_size();
int comm_local_rank();
void comm_broadcast(real_t* data, size_t n, int root);
void comm_allreduce_avg(real_t* data, size_t n);
void comm_allreduce_sum_double(double* data, int n);
void comm_barrier();
void comm_finalize();

}  // namespace tslm
