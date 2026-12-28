// SPDX-License-Identifier: MIT
// Provenance-Declaration: cyber-llama fork addition (commit 128a487c7, module hpc_vulkan; rights MIT-llama-fork; base LICENSE MIT, NOTICE.cyber.md).
// Origin: standard-engineering.
// Clean-room: authored for cyber-llama from published algorithms, standard mathematics, public specifications and concept-level design notes; no third-party or sibling-repository code copied (NOTICE.cyber.md section 2).
// Provenance note: author declaration observed on disk; not an independent legal attestation.
#include "cyber_llama/hpc_vulkan.hpp"

#include <algorithm>
#include <cstdint>
#include <iomanip>
#include <limits>
#include <sstream>

namespace cyber_llama::hpc {

namespace {

constexpr uint64_t kMiB                   = 1024ULL * 1024ULL;
constexpr uint64_t kVramHeadroomBytes     = 512ULL * kMiB;
constexpr double   kFreeVramCapFraction   = 0.88;

// Analytical RX 6600 (RDNA2 NAVI23) hardware specifications (MODEL baseline).
constexpr double   kRx6600MemBwBytesPerS  = 224.0e9;   // 224 GB/s GDDR6 peak
constexpr double   kRx6600Fp32FlopsPerS   = 8.93e12;   // 8.93 TFLOP/s FP32 peak
constexpr double   kQ8BytesPerParam       = 1.0625;    // ~34 bytes / 32 weights

uint64_t saturating_add(uint64_t a, uint64_t b) noexcept {
    if (a > std::numeric_limits<uint64_t>::max() - b) {
        return std::numeric_limits<uint64_t>::max();
    }
    return a + b;
}

uint64_t saturating_mul(uint64_t a, uint64_t b) noexcept {
    if (a == 0u || b == 0u) {
        return 0u;
    }
    if (a > std::numeric_limits<uint64_t>::max() / b) {
        return std::numeric_limits<uint64_t>::max();
    }
    return a * b;
}

double bytes_to_mib(uint64_t bytes) noexcept {
    return static_cast<double>(bytes) / static_cast<double>(kMiB);
}

} // namespace

VulkanHpcProfile solve_vulkan_hpc_profile(
    uint64_t model_weights_bytes,
    uint32_t n_ctx,
    uint32_t parallel_sessions,
    uint64_t vram_total_bytes,
    uint64_t vram_free_bytes,
    uint32_t phys_cores,
    uint32_t ccx_count) {
    VulkanHpcProfile prof{};

    const uint32_t eff_ctx      = (n_ctx == 0u) ? 4096u : n_ctx;
    const uint32_t eff_parallel = std::max(1u, parallel_sessions);
    const uint32_t eff_phys     = std::max(1u, phys_cores);
    const uint32_t eff_ccx      = std::max(1u, ccx_count);

    prof.n_ctx     = eff_ctx;
    prof.n_batch   = 512u;
    prof.n_ubatch  = (eff_parallel >= 2u || eff_ctx >= 16384u) ? 512u : 256u;
    prof.n_seq_max = eff_parallel;

    // Zen+ dual-CCX tuning: single-CCX physical cores avoid cross-CCX L3 traffic
    // during memory-bound decode; all physical cores saturate compute-bound prefill.
    prof.n_threads_decode  = (eff_ccx >= 2u && eff_phys >= 4u)
        ? std::max(1u, eff_phys / eff_ccx)
        : eff_phys;
    prof.n_threads_prefill = eff_phys;

    // Verified RDNA2 Wave32 + parallel-session Vulkan flags.
    prof.kv_unified           = true;
    prof.use_flash_attn       = true;
    prof.use_q8_kv            = true;
    prof.swa_full             = true;
    prof.memory_priority_hint = true;
    prof.async_transfer_queue = true;

    // VRAM budget: honor both 512 MiB headroom and 88% free-VRAM cap.
    const uint64_t base_avail = (vram_free_bytes > 0u) ? vram_free_bytes : vram_total_bytes;
    const uint64_t cap88      = static_cast<uint64_t>(
        static_cast<double>(base_avail) * kFreeVramCapFraction);
    const uint64_t after_headroom = (base_avail > kVramHeadroomBytes)
        ? (base_avail - kVramHeadroomBytes)
        : 0u;
    prof.usable_vram_bytes = std::min(cap88, after_headroom);

    // MODEL KV estimate (Q8_0, unified buffer across parallel sessions):
    // Scaled to model weights (~5.6 KiB/tok at ~1.2 GiB Q8_0, matching the
    // observed ~153 MiB delta across 4K->32K on RX 6600).
    const uint64_t scaled_bytes_per_tok = std::max<uint64_t>(4096u, model_weights_bytes / 220000ULL);
    const uint64_t unified_kv_bytes     = saturating_mul(scaled_bytes_per_tok, eff_ctx);
    const uint64_t seq_meta_overhead    = saturating_mul(64ULL * 1024ULL, eff_parallel - 1u);
    prof.estimated_kv_bytes             = saturating_add(unified_kv_bytes, seq_meta_overhead);

    // MODEL Vulkan compute scratch buffer estimate (Wave32 FA + batch activation tile).
    const uint64_t ubatch_scratch = saturating_mul(
        128ULL * kMiB, static_cast<uint64_t>(prof.n_ubatch / 256u));
    prof.estimated_compute_bytes = saturating_add(128ULL * kMiB, ubatch_scratch);

    const uint64_t total_required = saturating_add(
        model_weights_bytes,
        saturating_add(prof.estimated_kv_bytes, prof.estimated_compute_bytes));
    prof.fits_full_gpu_offload = (prof.usable_vram_bytes > 0u) &&
                                 (total_required <= prof.usable_vram_bytes);

    // Analytical MODEL roofline (explicitly NOT a measured receipt).
    if (model_weights_bytes > 0u) {
        const double weights_d       = static_cast<double>(model_weights_bytes);
        const double params_est      = weights_d / kQ8BytesPerParam;
        const double flops_per_tok   = 2.0 * params_est;
        const double decode_bw_tps   = static_cast<double>(eff_parallel) * (kRx6600MemBwBytesPerS / weights_d);
        const double compute_cap_tps = kRx6600Fp32FlopsPerS / flops_per_tok;

        prof.model_arithmetic_intensity_flops_per_byte =
            (flops_per_tok * static_cast<double>(eff_parallel)) / weights_d;
        prof.model_roofline_decode_tps = std::min(decode_bw_tps, compute_cap_tps);

        const double prefill_bw_tps = static_cast<double>(prof.n_ubatch) * (kRx6600MemBwBytesPerS / weights_d);
        prof.model_roofline_prefill_tps = std::min(prefill_bw_tps, compute_cap_tps);
    } else {
        prof.model_arithmetic_intensity_flops_per_byte = 0.0;
        prof.model_roofline_decode_tps                 = 0.0;
        prof.model_roofline_prefill_tps                = 0.0;
    }

    prof.vulkan_device = "AMD Radeon RX 6600 (RADV NAVI23, Wave32, 0x1002:0x73ff)";

    prof.env_recommendations =
        "GGML_VK_VISIBLE_DEVICES=0 "
        "GGML_VK_ENABLE_MEMORY_PRIORITY=1 "
        "GGML_VK_ASYNC_USE_TRANSFER_QUEUE=1";

    {
        std::ostringstream cli;
        cli << "-ngl " << (prof.fits_full_gpu_offload ? 99 : 0)
            << " -c " << prof.n_ctx
            << " -b " << prof.n_batch
            << " -ub " << prof.n_ubatch
            << " -np " << prof.n_seq_max
            << " -fa " << (prof.use_flash_attn ? "on" : "off")
            << " -ctk " << (prof.use_q8_kv ? "q8_0" : "f16")
            << " -ctv " << (prof.use_q8_kv ? "q8_0" : "f16")
            << (prof.kv_unified ? " --kv-unified" : "")
            << " -t " << prof.n_threads_decode
            << " -tb " << prof.n_threads_prefill;
        prof.cli_args = cli.str();
    }

    {
        std::ostringstream rat;
        rat << std::fixed << std::setprecision(1)
            << "RDNA2 Wave32 + Zen+ CCX profile: "
            << "threads(decode=" << prof.n_threads_decode
            << ", prefill=" << prof.n_threads_prefill
            << ", ccx=" << eff_ccx << "); "
            << "batch=" << prof.n_batch << " ubatch=" << prof.n_ubatch
            << " seq_max=" << prof.n_seq_max
            << " kv_unified=1 q8_0_kv=1 flash_attn=1 swa_full=1; "
            << "VRAM usable=" << bytes_to_mib(prof.usable_vram_bytes)
            << " MiB (min of 88% free and free-512 MiB headroom), "
            << "required=" << bytes_to_mib(total_required)
            << " MiB (weights=" << bytes_to_mib(model_weights_bytes)
            << ", MODEL kv=" << bytes_to_mib(prof.estimated_kv_bytes)
            << ", MODEL compute=" << bytes_to_mib(prof.estimated_compute_bytes)
            << "), full_offload=" << (prof.fits_full_gpu_offload ? "true" : "false") << "; "
            << "MODEL roofline (RX 6600 224 GB/s GDDR6, 8.93 TFLOP/s FP32): "
            << "decode=" << prof.model_roofline_decode_tps << " tok/s, "
            << "prefill=" << prof.model_roofline_prefill_tps << " tok/s, "
            << "AI=" << std::setprecision(2)
            << prof.model_arithmetic_intensity_flops_per_byte << " FLOP/B "
            << "(classical analytical estimate; RDNA2 FP16/int8 shaders may differ). "
            << "GGML_VK_VISIBLE_DEVICES=0 isolates GPU0 from llvmpipe.";
        prof.rationale = rat.str();
    }

    return prof;
}

} // namespace cyber_llama::hpc
