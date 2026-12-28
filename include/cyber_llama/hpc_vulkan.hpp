// SPDX-License-Identifier: MIT
// Provenance-Declaration: cyber-llama fork addition (commit 128a487c7, module hpc_vulkan; rights MIT-llama-fork; base LICENSE MIT, NOTICE.cyber.md).
// Origin: standard-engineering.
// Clean-room: authored for cyber-llama from published algorithms, standard mathematics, public specifications and concept-level design notes; no third-party or sibling-repository code copied (NOTICE.cyber.md section 2).
// Provenance note: author declaration observed on disk; not an independent legal attestation.
#pragma once

#include <cstdint>
#include <string>

namespace cyber_llama::hpc {

// Verified Vulkan RDNA2 (RX 6600 Wave32) + Zen+ dual-CCX (Ryzen 7 2700X)
// runtime profile. Roofline fields are explicitly analytical MODEL estimates
// (not live measured receipts).
struct VulkanHpcProfile {
    uint32_t    n_ctx;
    uint32_t    n_batch;
    uint32_t    n_ubatch;
    uint32_t    n_seq_max;
    uint32_t    n_threads_decode;
    uint32_t    n_threads_prefill;
    bool        kv_unified;
    bool        use_flash_attn;
    bool        use_q8_kv;
    bool        swa_full;
    bool        memory_priority_hint;
    bool        async_transfer_queue;
    uint64_t    estimated_kv_bytes;
    uint64_t    estimated_compute_bytes;
    uint64_t    usable_vram_bytes;
    bool        fits_full_gpu_offload;
    std::string vulkan_device;
    std::string env_recommendations;
    std::string cli_args;
    std::string rationale;
    double      model_roofline_decode_tps;
    double      model_roofline_prefill_tps;
    double      model_arithmetic_intensity_flops_per_byte;
};

// Computes a deterministic Vulkan HPC profile honoring:
//   - Single-CCX physical cores for memory-bound decode, all physical cores
//     for compute-bound prefill.
//   - kv_unified=true, use_flash_attn=true, use_q8_kv=true, swa_full=true.
//   - n_batch=512, n_ubatch=512 when parallel_sessions>=2 or n_ctx>=16384,
//     else n_ubatch=256.
//   - GGML_VK_VISIBLE_DEVICES=0 to exclude software llvmpipe device.
//   - Usable VRAM = min(88% of available free VRAM, free VRAM - 512 MiB).
//   - Analytical MODEL roofline based on RX 6600 224 GB/s GDDR6 & 8.93 TFLOP/s FP32.
VulkanHpcProfile solve_vulkan_hpc_profile(
    uint64_t model_weights_bytes,
    uint32_t n_ctx,
    uint32_t parallel_sessions,
    uint64_t vram_total_bytes,
    uint64_t vram_free_bytes,
    uint32_t phys_cores,
    uint32_t ccx_count);

} // namespace cyber_llama::hpc
