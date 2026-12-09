// dump_step.h: one training step's loss and gradients, for the ROADMAP §10
// cross-version protocol (ROADMAP_CUDA.md §6.2 item 4, B0.5).
//
// dump_step(cfg) runs exactly what train_run's first step computes, without
// the optimizer update (B = cfg batch_size per rank, gB = B * comm_size()):
//   model_create(cfg.model, B, T); model_init_weights(seed)   (host init)
//   DataLoader(train_data, B, T, seed, comm_rank(), comm_size()).next_batch()
//   zero grads; loss = model_forward(batch); model_backward()
//   comm_allreduce_avg(grads); loss = sum over ranks / comm_size()
// and returns it as a TSGD tensor file (tensor_file.h):
//   config   i32 [8]   vocab_size, max_seq_len, n_layer, n_embd, n_head, tie, gB, T
//   seed     i64 [1]
//   tokens, targets i32 [gB,T]  the global batch (so two dumps prove the same
//                               input; with several ranks every rank re-reads
//                               it with a world-1 loader and checks its rows)
//   loss     f64 [1]            the step-0 mean loss over the global batch
//   grad.<name> f64 [shape]     every parameter tensor's gradient, in layout
//                               order (real_t widened to double, exactly)
// Two builds (serial, CUDA, MPI) at the same global batch therefore dump the
// same input and comparable outputs (an MPI run of W ranks at batch gB / W
// against a serial run at batch gB, ROADMAP_MPI.md §6.3); compare_tensor_files (tensor_compare.h)
// applies the §10 bounds. Host init and the host loader make the inputs
// identical by construction; only the device arithmetic differs.
#pragma once

#include "tslm/config.h"
#include "tslm/tensor_file.h"

namespace tslm {

// Requires comm_init and dev_init to have been called; a collective, so every
// rank calls it. Every rank returns the same file; the caller lets rank 0
// write it. CHECK-fails on an invalid config or an unreadable train_data file.
TensorFile dump_step(const Config& cfg);

}  // namespace tslm
