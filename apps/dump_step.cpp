// dump_step: write the step-0 loss and every gradient tensor of one training
// step (ROADMAP §10 cross-version protocol; ROADMAP_CUDA.md §6.2, B0.5).
//
//   bin/dump_step --out runs/equiv/smoke_a.tsgd --config configs/smoke.cfg [--key value ...]
//
// Every build has its own copy (bin/dump_step, bin/cuda-float/dump_step, ...);
// given the same config, seed and train_data they dump the same batch, and
// bin/compare_tensors checks the results. Format: include/tslm/dump_step.h.
//
// MPI builds (ROADMAP_MPI.md §6.3, M2.3): every rank computes its rows of the
// global batch; rank 0 writes the averaged loss and gradients:
//   scripts/mpi_local.sh -np 4 bin/mpi-float/dump_step --out ... --config configs/smoke.cfg --batch_size 8
#include "tslm/backend.h"
#include "tslm/comm.h"
#include "tslm/common.h"
#include "tslm/config.h"
#include "tslm/dump_step.h"
#include "tslm/tensor_file.h"

#include <cstdio>
#include <string>
#include <vector>

using namespace tslm;

int main(int argc, char** argv) {
    comm_init(&argc, &argv);
    dev_init(comm_local_rank());
    // --out is this app's only own option; everything else is a config key.
    std::string out;
    std::vector<const char*> args = {argv[0]};
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--out") {
            CHECK(i + 1 < argc, "missing value for '--out'");
            CHECK(out.empty(), "--out given twice");
            out = argv[++i];
        } else {
            args.push_back(argv[i]);
        }
    }
    CHECK(!out.empty(), "--out is required");
    const Config cfg = config_from_args_or_die(int(args.size()), args.data());
    const TensorFile tf = dump_step(cfg);
    if (comm_rank() == 0) {  // rank 0 alone writes run files (D-M9)
        std::string err;
        CHECK(save_tensor_file(out, tf, &err), "%s", err.c_str());
        std::printf("dump_step: device %s | ranks %d x batch %d | step-0 loss %.9f | %zu tensors -> %s\n",
                    dev_name(), comm_size(), cfg.train.batch_size, tf.get("loss").f(0), tf.tensors.size(),
                    out.c_str());
    }
    comm_finalize();
    return 0;
}
