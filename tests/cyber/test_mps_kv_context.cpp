// SPDX-License-Identifier: MIT
// Provenance-Declaration: cyber-llama fork addition (module mps_kv_context; rights MIT-llama-fork; base LICENSE MIT, NOTICE.cyber.md).
// Focused live-context canary for the opt-in MPS KV seam. The test proves the
// shipped llama_context -> memory post_compute -> llama_kv_cache call path is
// reachable with host F16 KV tensors. It makes no quality or compression claim.

#include "cyber_llama/kv_seam_stats.h"
#include "llama.h"

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>

namespace {

std::string test_model_path() {
    if (const char * env = std::getenv("CYBER_LLAMA_TEST_MODEL");
        env != nullptr && *env != '\0') {
        return env;
    }
    return "/home/mike/.lmstudio/models/lmstudio-community/"
           "LFM2.5-1.2B-Instruct-GGUF/LFM2.5-1.2B-Instruct-Q8_0.gguf";
}

bool check(bool value, const char * label) {
    if (!value) std::fprintf(stderr, "FAIL: %s\n", label);
    return value;
}

} // namespace

int main() {
    const std::string model_path = test_model_path();
    std::ifstream model_file(model_path, std::ios::binary);
    if (!model_file.good()) {
        std::printf("NODATA:model-not-found:%s\n", model_path.c_str());
        return 0;
    }

    setenv("CYBER_LLAMA_KV_SEAM_CODEC", "mps", 1);
    setenv("CYBER_LLAMA_KV_SEAM_STRICT", "0", 1);
    setenv("CYBER_LLAMA_KV_SEAM_MAX_REL_ERROR", "0.05", 1);

    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0; // keep KV tensors host-backed for this seam canary
    llama_model * model = llama_model_load_from_file(model_path.c_str(), mp);
    if (!check(model != nullptr, "model load")) {
        llama_backend_free();
        return 1;
    }

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 128;
    cp.n_batch = 32;
    cp.n_ubatch = 32;
    cp.n_seq_max = 1;
    cp.n_threads = 2;
    cp.n_threads_batch = 2;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED; // v_trans=false
    cp.offload_kqv = false;
    cp.op_offload = false;
    llama_context * ctx = llama_init_from_model(model, cp);
    if (!check(ctx != nullptr, "context init")) {
        llama_model_free(model);
        llama_backend_free();
        return 1;
    }

    const llama_vocab * vocab = llama_model_get_vocab(model);
    llama_token bos = llama_vocab_bos(vocab);
    if (bos < 0) bos = 1;
    llama_batch batch = llama_batch_init(4, 0, 1);
    batch.n_tokens = 4;
    for (int32_t i = 0; i < batch.n_tokens; ++i) {
        batch.token[i] = i == 0 ? bos : static_cast<llama_token>(30 + i);
        batch.pos[i] = i;
        batch.n_seq_id[i] = 1;
        batch.seq_id[i][0] = 0;
        batch.logits[i] = i == batch.n_tokens - 1 ? 1 : 0;
    }
    const int32_t decode_rc = llama_decode(ctx, batch);
    llama_batch_free(batch);

    llama_cyber_kv_seam_stats stats{};
    const int32_t stats_rc = llama_cyber_internal::kv_seam_stats(ctx, &stats);
    bool ok = true;
    ok = check(decode_rc == 0, "llama_decode") && ok;
    ok = check(stats_rc == 0, "kv_seam_stats") && ok;
    ok = check(stats.enabled != 0, "MPS seam enabled in live context") && ok;
    ok = check(std::string(stats.codec_name) == "mps", "live codec is mps") && ok;
    ok = check(stats.transform_calls > 0, "KV post_compute transformed rows") && ok;
    std::printf("mps_context: enabled=%d codec=%s status=%s transforms=%llu "
                "fallbacks=%llu no_gain=%llu wire=%llu stock=%llu\n",
                stats.enabled, stats.codec_name, stats.status,
                static_cast<unsigned long long>(stats.transform_calls),
                static_cast<unsigned long long>(stats.fallback_calls),
                static_cast<unsigned long long>(stats.no_gain_calls),
                static_cast<unsigned long long>(stats.wire_bytes),
                static_cast<unsigned long long>(stats.stock_bytes));

    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return ok ? 0 : 1;
}
