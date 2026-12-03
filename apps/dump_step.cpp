// dump_step: write the step-0 loss and every gradient tensor of one training
// step (ROADMAP §10 cross-version protocol; ROADMAP_CUDA.md §6.2, B0.5).
//
//   bin/dump_step --out runs/equiv/smoke_a.tsgd --config configs/smoke.cfg [--key value ...]
//
// Every build has its own copy (bin/dump_step, bin/cuda-float/dump_step, ...);
// given the same config, seed and train_data they dump the same batch, and
// bin/compare_tensors checks the results. Format: include/tslm/dump_step.h.
#include "tslm/backend.h"
#include "tslm/common.h"
#include "tslm/config.h"
#include "tslm/dump_step.h"
#include "tslm/tensor_file.h"

#include <cstdio>
#include <string>
#include <vector>

using namespace tslm;

int main(int argc, char** argv) {
    dev_init(0);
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
    std::string err;
    CHECK(save_tensor_file(out, tf, &err), "%s", err.c_str());
    std::printf("dump_step: device %s | step-0 loss %.9f | %zu tensors -> %s\n", dev_name(),
                tf.get("loss").f(0), tf.tensors.size(), out.c_str());
    return 0;
}
