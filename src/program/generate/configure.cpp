#include "run.hpp"
#include "session_model.hpp"
#include "../cli/gpu.hpp"
#include "../cli/startup.hpp"

#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/log.hpp"
#include "basalt/model/adapter.hpp"
#include "basalt/models/builtin.hpp"
#include "basalt/program/gpu_select.hpp"
#include "basalt/program/options.hpp"

#include <cstdlib>
#include <cstring>
#include <memory>
#include <optional>
#include <vector>

namespace basalt::program::generate {

namespace cli = basalt::program::cli;

int run(int argc, char** argv) {
    basalt::models::register_builtin_models();
    std::unique_ptr<basalt::program::CommonOptions> options;
    const basalt::model::ModelAdapter* adapter = nullptr;
    if (const auto code = cli::start(argc, argv, options, adapter)) return *code;
    basalt::program::CommonOptions& common = *options;
    // ---- the GPUs: chosen before any CUDA call, which then sees only them, the main card as device 0
    std::vector<basalt::program::GpuCard> chosen_cards;
    if (const auto code = cli::select_gpus(common, chosen_cards, adapter)) return *code;
    // ---- where every loader reads from: the sections of the .basalt file
    if (const auto code = cli::prepare_model_process(common)) return *code;
    // Fast wide kernels in --serve mode (Q8_0 & Q6_K MMA, grouped Q8_0 attn_out, decode-width 2D-tiled mHC;
    // disabled under --reproducible / --diag* or BASALT_FAST_WIDE=0).
    const bool exact_diag = common.reproducible || common.diag_batch_check || common.diag_gpu_check ||
                            common.diag_gpu_same || common.diag_teacher || !common.diag_dump.empty() ||
                            !common.diag_logits.empty() || !common.diag_gpu_trace.empty() ||
                            !common.diag_gpu_ref.empty();
    bool fast_wide = common.serve && !exact_diag;
    if (const char* env = std::getenv("BASALT_FAST_WIDE"); env != nullptr && env[0] != '\0') {
        fast_wide = std::strcmp(env, "0") != 0 && std::strcmp(env, "false") != 0 && std::strcmp(env, "off") != 0;
    }
    basalt::kernels::native_mmvq_set_fast_wide(fast_wide);
    if (adapter == nullptr) {
        basalt::log::error("basalt generate", "--model FILE.basalt is required");
        return 2;
    }
    if (const std::optional<int> code = adapter->run(common, chosen_cards)) return *code;
    return run_session_model(common, *adapter);
}

}
