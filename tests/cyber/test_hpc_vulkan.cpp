// SPDX-License-Identifier: MIT
// Provenance-Declaration: cyber-llama fork addition (commit 128a487c7, module hpc_vulkan; rights MIT-llama-fork; base LICENSE MIT, NOTICE.cyber.md).
// Origin: standard-engineering.
// Clean-room: authored for cyber-llama from published algorithms, standard mathematics, public specifications and concept-level design notes; no third-party or sibling-repository code copied (NOTICE.cyber.md section 2).
// Provenance note: author declaration observed on disk; not an independent legal attestation.
// Standalone C++17 unit test for the analytical Vulkan HPC profile solver.
// All inputs are synthetic; roofline fields are MODEL estimates, not measured
// receipts. No graphics device or network access is used.
#include "cyber_llama/hpc_vulkan.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <string>

namespace {

struct TestRunner {
    int passed = 0;
    int failed = 0;

    void check(bool cond, const char * expr, const char * file, int line,
               const std::string & msg = "") {
        if (cond) {
            ++passed;
        } else {
            ++failed;
            std::fprintf(stderr, "  [FAIL] %s:%d: %s%s%s\n",
                         file, line, expr, msg.empty() ? "" : " -- ", msg.c_str());
        }
    }
};

TestRunner g_tr;

#define CHECK(expr) g_tr.check((expr), #expr, __FILE__, __LINE__)
#define CHECK_MSG(expr, msg) g_tr.check((expr), #expr, __FILE__, __LINE__, (msg))

using cyber_llama::hpc::VulkanHpcProfile;
using cyber_llama::hpc::solve_vulkan_hpc_profile;

constexpr uint64_t kMiB = 1024ULL * 1024ULL;
constexpr uint64_t kGiB = 1024ULL * kMiB;

void test_default_single_session_profile() {
    const uint64_t weights = 1280ULL * kMiB;
    const uint64_t total   = 8ULL * kGiB;
    const uint64_t free_b  = 7ULL * kGiB;
    const VulkanHpcProfile p = solve_vulkan_hpc_profile(weights, 8192, 1, total, free_b, 8, 2);

    CHECK(p.n_ctx == 8192u);
    CHECK(p.n_batch == 512u);
    CHECK(p.n_ubatch == 256u); // single session and n_ctx < 16384
    CHECK(p.n_seq_max == 1u);
    CHECK(p.n_threads_decode == 4u);  // 8 physical / 2 CCX
    CHECK(p.n_threads_prefill == 8u); // all physical cores
    CHECK(p.kv_unified);
    CHECK(p.use_flash_attn);
    CHECK(p.use_q8_kv);
    CHECK(p.swa_full);
    CHECK(p.memory_priority_hint);
    CHECK(p.async_transfer_queue);

    const uint64_t by_frac = static_cast<uint64_t>(static_cast<double>(free_b) * 0.88);
    const uint64_t by_head = free_b - 512ULL * kMiB;
    CHECK(p.usable_vram_bytes == (by_frac < by_head ? by_frac : by_head));
    const uint64_t per_tok = weights / 220000ULL > 4096ULL ? weights / 220000ULL : 4096ULL;
    CHECK(p.estimated_kv_bytes == per_tok * 8192ULL);
    CHECK(p.estimated_compute_bytes == 256ULL * kMiB); // 128 + 128*(256/256)
    CHECK(p.fits_full_gpu_offload);

    CHECK(p.vulkan_device.find("RX 6600") != std::string::npos);
    CHECK(p.env_recommendations.find("GGML_VK_VISIBLE_DEVICES=0") != std::string::npos);
    CHECK(p.env_recommendations.find("GGML_VK_ENABLE_MEMORY_PRIORITY=1") != std::string::npos);
    CHECK(p.cli_args.find("-ngl 99") != std::string::npos);
    CHECK(p.cli_args.find("-c 8192") != std::string::npos);
    CHECK(p.cli_args.find("-b 512") != std::string::npos);
    CHECK(p.cli_args.find("-ub 256") != std::string::npos);
    CHECK(p.cli_args.find("-np 1") != std::string::npos);
    CHECK(p.cli_args.find("-fa on") != std::string::npos);
    CHECK(p.cli_args.find("-ctk q8_0") != std::string::npos);
    CHECK(p.cli_args.find("-ctv q8_0") != std::string::npos);
    CHECK(p.cli_args.find("--kv-unified") != std::string::npos);
    CHECK(p.cli_args.find("-t 4") != std::string::npos);
    CHECK(p.cli_args.find("-tb 8") != std::string::npos);
    CHECK(p.rationale.find("MODEL") != std::string::npos);
    CHECK(p.model_roofline_decode_tps > 0.0 && std::isfinite(p.model_roofline_decode_tps));
    CHECK(p.model_roofline_prefill_tps > 0.0 && std::isfinite(p.model_roofline_prefill_tps));
    CHECK(p.model_arithmetic_intensity_flops_per_byte > 0.0 &&
          std::isfinite(p.model_arithmetic_intensity_flops_per_byte));

    // Determinism: identical inputs give identical profile fields.
    const VulkanHpcProfile q = solve_vulkan_hpc_profile(weights, 8192, 1, total, free_b, 8, 2);
    CHECK(p.usable_vram_bytes == q.usable_vram_bytes);
    CHECK(p.estimated_kv_bytes == q.estimated_kv_bytes);
    CHECK(p.estimated_compute_bytes == q.estimated_compute_bytes);
    CHECK(p.cli_args == q.cli_args);
    CHECK(p.rationale == q.rationale);
    CHECK(p.model_roofline_decode_tps == q.model_roofline_decode_tps);
}

void test_parallel_and_long_context_profile() {
    const uint64_t weights = 1280ULL * kMiB;
    const uint64_t total   = 8ULL * kGiB;
    const uint64_t free_b  = 7ULL * kGiB;

    // parallel_sessions >= 2 -> n_ubatch 512, seq_max parallels, extra seq meta.
    const VulkanHpcProfile p = solve_vulkan_hpc_profile(weights, 8192, 4, total, free_b, 8, 2);
    CHECK(p.n_ubatch == 512u);
    CHECK(p.n_seq_max == 4u);
    const uint64_t per_tok = weights / 220000ULL > 4096ULL ? weights / 220000ULL : 4096ULL;
    const uint64_t kv = per_tok * 8192ULL + 3ULL * 64ULL * 1024ULL;
    CHECK(p.estimated_kv_bytes == kv);
    CHECK(p.estimated_compute_bytes == 384ULL * kMiB); // 128 + 128*(512/256)
    CHECK(p.cli_args.find("-ub 512") != std::string::npos);
    CHECK(p.cli_args.find("-np 4") != std::string::npos);

    // n_ctx >= 16384 alone also forces 512 ubatch.
    const VulkanHpcProfile long_ctx =
        solve_vulkan_hpc_profile(weights, 16384, 1, total, free_b, 8, 2);
    CHECK(long_ctx.n_ctx == 16384u);
    CHECK(long_ctx.n_ubatch == 512u);
    CHECK(long_ctx.estimated_compute_bytes == 384ULL * kMiB);
    CHECK(long_ctx.estimated_kv_bytes == per_tok * 16384ULL);
}

void test_zero_and_clamping_inputs() {
    // Zero-sized geometry is normalized to safe defaults.
    const VulkanHpcProfile p = solve_vulkan_hpc_profile(0, 0, 0, 0, 0, 0, 0);
    CHECK(p.n_ctx == 4096u);
    CHECK(p.n_seq_max == 1u);
    CHECK(p.n_ubatch == 256u);
    CHECK(p.n_threads_decode == 1u);
    CHECK(p.n_threads_prefill == 1u);
    CHECK(p.usable_vram_bytes == 0u);
    CHECK(!p.fits_full_gpu_offload);
    CHECK(p.model_roofline_decode_tps == 0.0);
    CHECK(p.model_roofline_prefill_tps == 0.0);
    CHECK(p.model_arithmetic_intensity_flops_per_byte == 0.0);
    CHECK(p.cli_args.find("-ngl 0") != std::string::npos);

    // vram_total only is consulted when free is unavailable.
    const uint64_t total = 4ULL * kGiB;
    const VulkanHpcProfile t = solve_vulkan_hpc_profile(64ULL * kMiB, 4096, 1, total, 0, 4, 1);
    const uint64_t by_frac = static_cast<uint64_t>(static_cast<double>(total) * 0.88);
    const uint64_t by_head = total - 512ULL * kMiB;
    CHECK(t.usable_vram_bytes == (by_frac < by_head ? by_frac : by_head));

    // Single CCX keeps decode on all physical cores.
    const VulkanHpcProfile one = solve_vulkan_hpc_profile(64ULL * kMiB, 4096, 1, total, 0, 6, 1);
    CHECK(one.n_threads_decode == 6u);
    CHECK(one.n_threads_prefill == 6u);

    // Fewer than 4 physical cores with 2 CCX also uses all cores.
    const VulkanHpcProfile few = solve_vulkan_hpc_profile(64ULL * kMiB, 4096, 1, total, total / 2, 3, 2);
    CHECK(few.n_threads_decode == 3u);
    CHECK(few.n_threads_prefill == 3u);
}

void test_vram_headroom_and_offload_boundary() {
    // free=700 MiB: 88% free = 616 MiB, headroom = 188 MiB -> headroom wins.
    const uint64_t free_b = 700ULL * kMiB;
    const VulkanHpcProfile p =
        solve_vulkan_hpc_profile(0, 4096, 1, 8ULL * kGiB, free_b, 8, 2);
    CHECK(p.usable_vram_bytes == 188ULL * kMiB);
    CHECK(p.usable_vram_bytes ==
          (static_cast<uint64_t>(static_cast<double>(free_b) * 0.88) < free_b - 512ULL * kMiB
                   ? static_cast<uint64_t>(static_cast<double>(free_b) * 0.88)
                   : free_b - 512ULL * kMiB));

    // free <= 512 MiB leaves zero usable VRAM.
    const VulkanHpcProfile low =
        solve_vulkan_hpc_profile(64ULL * kMiB, 4096, 1, 8ULL * kGiB, 512ULL * kMiB, 8, 2);
    CHECK(low.usable_vram_bytes == 0u);
    CHECK(!low.fits_full_gpu_offload);

    // Weight budget larger than usable VRAM: offload disabled (ngl 0), still MODEL roofline.
    // free=6 GiB -> usable=min(5.28 GiB, 5.5 GiB)=5.28 GiB < 6 GiB weights.
    const VulkanHpcProfile big =
        solve_vulkan_hpc_profile(6ULL * kGiB, 8192, 1, 8ULL * kGiB, 6ULL * kGiB, 8, 2);
    CHECK(big.usable_vram_bytes < 6ULL * kGiB);
    CHECK(!big.fits_full_gpu_offload);
    CHECK(big.cli_args.find("-ngl 0") != std::string::npos);
    CHECK(std::isfinite(big.model_roofline_decode_tps));
    CHECK(big.rationale.find("MODEL") != std::string::npos);

    // Exact boundary: appending one byte of weights can flip full-offload false.
    const VulkanHpcProfile base =
        solve_vulkan_hpc_profile(0, 4096, 1, 8ULL * kGiB, 8ULL * kGiB, 8, 2);
    CHECK(base.fits_full_gpu_offload);
    const VulkanHpcProfile over = solve_vulkan_hpc_profile(
            base.usable_vram_bytes, 4096, 1, 8ULL * kGiB, 8ULL * kGiB, 8, 2);
    CHECK(!over.fits_full_gpu_offload);

    // Saturation safety for huge weights: no wrap to a small "fits" total.
    const uint64_t huge = std::numeric_limits<uint64_t>::max();
    const VulkanHpcProfile sat =
        solve_vulkan_hpc_profile(huge, 4096, 4, huge, huge, 8, 2);
    CHECK(!sat.fits_full_gpu_offload);
    CHECK(sat.estimated_kv_bytes > 0u);
    CHECK(std::isfinite(sat.model_roofline_decode_tps));
    CHECK(sat.model_roofline_decode_tps >= 0.0);
}

} // namespace

int main() {
    test_default_single_session_profile();
    test_parallel_and_long_context_profile();
    test_zero_and_clamping_inputs();
    test_vram_headroom_and_offload_boundary();
    std::printf("hpc_vulkan: %d passed, %d failed\n", g_tr.passed, g_tr.failed);
    return g_tr.failed == 0 ? 0 : 1;
}
