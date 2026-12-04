// test_mpi_resume.cpp: checkpoint and resume across ranks (ROADMAP_MPI.md
// §6.2, M2.2), run by `make COMM=mpi test-mpi` at np 2 and 4.
//
// On the mpi_train_util.h fixture (tiny model, batch_size 2 per rank, 20
// steps, global batch gB = 2 * world):
//   (1) same world: train 20 steps with checkpoints at 10 and 20; resuming
//       from ckpt_10 reproduces ckpt_20 byte for byte and the same log.csv
//       values for steps 11..20.
//   (2) across world sizes at the same gB: a checkpoint written at step 10 by
//       a single process (world 1, batch gB; mpi_train_util.h RefRun, saved by
//       rank 0) is resumed by `world` ranks with batch gB / world. The loader
//       resumes at the same global position: the final checkpoint's loader
//       state, step and tokens_seen equal those of an uninterrupted
//       `world`-rank run exactly, and its validation loss is within 1% of it
//       (ROADMAP §10; the two runs differ only in rounding). Within one launch
//       the world size cannot change, so the single process stands in for
//       "another world size".
//   (3) portability: the MPI build's ckpt_20 loads with checkpoint_load into
//       a model built without any comm (header: step 20, global batch gB,
//       T, seed), and case (2) shows the converse (a single-process
//       checkpoint resumes in the MPI build). checkpoint.cpp has no
//       COMM-dependent code, so the serial build reads the same bytes; a run
//       of the serial binary on an MPI checkpoint is left to M2.3's equiv.
//   (4) data hashes (2026-12-04 contract change): the checkpoint records the
//       token files' content hash, and every rank's own DataLoader agrees
//       with it; a checkpoint from before the change (bytes 112..127 zero)
//       resumes at `world` ranks and reproduces ckpt_20 byte for byte.
//       Resuming on other data aborts every rank: xfail_mpi_data_hash.cpp.
#include "mpi_test.h"

#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include "mpi_train_util.h"
#include "tslm/checkpoint.h"
#include "tslm/train.h"

using namespace tslm;

MPI_TEST_REQUIRE(comm_size() >= 2);

namespace {

Config tiny_config(const std::string& run_name) {
    Config c = mpitest::tiny_config("mpi_resume", run_name);
    c.train.ckpt_every = 10;
    return c;
}

// Rows of det_columns(log) for steps >= first (the header excluded).
std::string rows_from(const std::string& det, int first) {
    std::string out;
    size_t pos = det.find('\n') + 1;
    while (pos < det.size()) {
        const size_t nl = det.find('\n', pos);
        const std::string row = det.substr(pos, nl - pos);
        pos = nl + 1;
        if (!row.empty() && std::stoi(row.substr(0, row.find('|'))) >= first) out += row + "\n";
    }
    return out;
}

}  // namespace

// (1) Same world: 20 = 10 + checkpoint + resume 10, bit-identical.
MPI_TEST_CASE(resume_at_the_same_world_is_bit_identical) {
    const Config full = tiny_config("full");
    train_run(full);
    Config r = tiny_config("resumed");
    r.train.resume = run_dir(full) + "/ckpt_10.bin";
    const TrainSummary rs = train_run(r);
    MPI_EXPECT(rs.start_step == 11 && rs.steps == 20, "resumed run covered steps %d..%d", rs.start_step, rs.steps);
    if (comm_rank() == 0) {
        MPI_EXPECT(test::read_file(run_dir(r) + "/ckpt_20.bin") == test::read_file(run_dir(full) + "/ckpt_20.bin"),
                   "the resumed ckpt_20 differs from the uninterrupted run's");
        const std::string a = rows_from(mpitest::det_columns(test::read_file(run_dir(full) + "/log.csv")), 11);
        const std::string b = rows_from(mpitest::det_columns(test::read_file(run_dir(r) + "/log.csv")), 11);
        MPI_EXPECT(!a.empty() && a == b, "log.csv values for steps 11..20 differ:\n%s---\n%s", a.c_str(),
                   b.c_str());
    }
}

// (2) Across world sizes at the same global batch.
MPI_TEST_CASE(resume_from_a_single_process_checkpoint) {
    const Config base = tiny_config("xworld_full");
    const TrainSummary fs = train_run(base);

    mpitest::RefRun ref(base);
    ref.train_to(10);
    const std::string ck10 = test::tmp_dir() + "/mpi_resume_single_ckpt10_" + mpitest::world_tag() + ".bin";
    if (comm_rank() == 0) ref.save(ck10);
    comm_barrier();  // the file is complete before any rank reads it

    Config r = tiny_config("xworld_resumed");
    r.train.resume = ck10;
    const TrainSummary rs = train_run(r);
    MPI_EXPECT(rs.start_step == 11 && rs.steps == 20, "resumed run covered steps %d..%d", rs.start_step, rs.steps);
    MPI_EXPECT(rs.tokens_seen == fs.tokens_seen, "tokens_seen %llu, uninterrupted %llu",
               static_cast<unsigned long long>(rs.tokens_seen), static_cast<unsigned long long>(fs.tokens_seen));
    const double val_rel = std::fabs(rs.final_val_loss - fs.final_val_loss) / std::fabs(fs.final_val_loss);
    MPI_EXPECT(val_rel < 1e-2, "val after 20 steps %.9g vs uninterrupted %.9g: rel %.3e", rs.final_val_loss,
               fs.final_val_loss, val_rel);
    if (comm_rank() == 0) {
        CheckpointInfo a, b;
        std::string err;
        MPI_EXPECT(checkpoint_read_info(run_dir(base) + "/ckpt_20.bin", &a, &err), "%s", err.c_str());
        MPI_EXPECT(checkpoint_read_info(run_dir(r) + "/ckpt_20.bin", &b, &err), "%s", err.c_str());
        MPI_EXPECT(a.loader.epoch == b.loader.epoch && a.loader.step == b.loader.step,
                   "loader position after 20 steps: resumed (epoch %llu, step %llu), uninterrupted (%llu, %llu)",
                   static_cast<unsigned long long>(b.loader.epoch), static_cast<unsigned long long>(b.loader.step),
                   static_cast<unsigned long long>(a.loader.epoch), static_cast<unsigned long long>(a.loader.step));
        MPI_EXPECT(a.step == b.step && a.tokens_seen == b.tokens_seen && a.global_batch == b.global_batch,
                   "checkpoint headers differ: step %llu/%llu, tokens %llu/%llu, gB %u/%u",
                   static_cast<unsigned long long>(b.step), static_cast<unsigned long long>(a.step),
                   static_cast<unsigned long long>(b.tokens_seen), static_cast<unsigned long long>(a.tokens_seen),
                   b.global_batch, a.global_batch);
        std::printf("    single-process ckpt (gB %d) resumed at %d ranks x B %d: val after 20 steps %.6f vs "
                    "uninterrupted %.6f, rel %.3e (tol 1e-2)\n",
                    ref.global_batch(), comm_size(), base.train.batch_size, rs.final_val_loss, fs.final_val_loss,
                    val_rel);
        std::fflush(stdout);
    }
}

// (3) An MPI checkpoint loads in a process that uses no comm.
MPI_TEST_CASE(mpi_checkpoint_loads_without_comm) {
    const Config c = tiny_config("portable");
    train_run(c);
    if (comm_rank() == 0) {
        Model* m = model_create(c.model, 1, c.train.seq_len);
        CheckpointInfo info;
        std::string err;
        const bool ok = checkpoint_load(run_dir(c) + "/ckpt_20.bin", m, &info, &err);
        MPI_EXPECT(ok, "checkpoint_load: %s", err.c_str());
        MPI_EXPECT(info.step == 20 && info.global_batch == uint32_t(c.train.batch_size * comm_size()) &&
                       info.seq_len == uint32_t(c.train.seq_len) && info.seed == c.train.seed,
                   "header: step %llu, gB %u, T %u, seed %llu", static_cast<unsigned long long>(info.step),
                   info.global_batch, info.seq_len, static_cast<unsigned long long>(info.seed));
        model_free(m);
    }
}

// (4) The data hashes at world > 1.
MPI_TEST_CASE(data_hashes_recorded_and_legacy_checkpoints_resume) {
    const Config full = tiny_config("dh_full");
    train_run(full);
    CheckpointInfo info;
    std::string err;
    const std::string ck10 = run_dir(full) + "/ckpt_10.bin";
    MPI_EXPECT(checkpoint_read_info(ck10, &info, &err), "%s", err.c_str());
    DataLoader mine;
    MPI_EXPECT(mine.open(full.train.train_data, 1, full.train.seq_len, 1, 0, 1, &err), "%s", err.c_str());
    const uint64_t h = mine.content_hash();
    MPI_EXPECT(h != 0 && info.train_data_hash == h && info.val_data_hash == h,
               "rank %d: data hash %016llx; checkpoint train %016llx, val %016llx", comm_rank(),
               static_cast<unsigned long long>(h), static_cast<unsigned long long>(info.train_data_hash),
               static_cast<unsigned long long>(info.val_data_hash));

    const std::string legacy = test::tmp_dir() + "/mpi_resume_legacy_ckpt10_" + mpitest::world_tag() + ".bin";
    if (comm_rank() == 0) {
        std::string s = test::read_file(ck10);
        for (size_t i = 112; i < CKPT_HEADER_BYTES; ++i) s[i] = 0;
        std::FILE* f = std::fopen(legacy.c_str(), "wb");
        CHECK(f && std::fwrite(s.data(), 1, s.size(), f) == s.size() && std::fclose(f) == 0, "write %s",
              legacy.c_str());
    }
    comm_barrier();  // the file is complete before any rank reads it
    Config r = tiny_config("dh_legacy");
    r.train.resume = legacy;
    train_run(r);
    if (comm_rank() == 0)
        MPI_EXPECT(test::read_file(run_dir(r) + "/ckpt_20.bin") == test::read_file(run_dir(full) + "/ckpt_20.bin"),
                   "the ckpt_20 resumed from a legacy checkpoint differs from the uninterrupted run's");
}

MPI_TEST_MAIN()
