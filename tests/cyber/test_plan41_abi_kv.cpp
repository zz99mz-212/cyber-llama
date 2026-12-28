// SPDX-License-Identifier: MIT
// Provenance-Declaration: cyber-llama fork addition (commit 128a487c7, module plan41_abi_kv; rights MIT-llama-fork; base LICENSE MIT, NOTICE.cyber.md).
// Origin: standard-engineering (ABI v8 long-horizon seam test).
// Clean-room: authored for cyber-llama from published algorithms, standard mathematics, public specifications and concept-level design notes; no third-party or sibling-repository code copied (NOTICE.cyber.md section 2).
// Provenance note: author declaration observed on disk; not an independent legal attestation.
// Plan 41 ABI v8 long-horizon seam test (additive over the 32-symbol v7 ABI
// and the 4-symbol v8 MPS-KV seam).
//
// Covers:
//   1. abi_version == 8, every legacy v1..v7 symbol still resolves, and the
//      v8 MPS-KV + long-horizon symbols resolve (47 total when --lib is given).
//   2. CKV2 ring lifecycle: create/destroy, push edge codes, duplicate ids,
//      hot restore, spill to CKV2, cold restore, pinned/Zone-A protection,
//      size-probe contract, undersized buffer fail-closed, missing turn.
//   3. Shadow speculative handle: create validation, commit accounting/AIMD,
//      rollback accounting, overflow fail-closed, stats, destroy.
//   4. Fail-closed NULL-handle controls for every hook.
//
// Standalone C++17, no test framework. Usage:
//   test_plan41_abi_kv [path/to/libllama.so]

#include "cyber_llama_ext.h"

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <dlfcn.h>
#include <limits>
#include <string>
#include <vector>

namespace {

int g_checks = 0;
int g_failures = 0;

#define CHECK(cond)                                                              \
    do {                                                                         \
        ++g_checks;                                                              \
        if (!(cond)) {                                                           \
            std::printf("FAIL %s:%d  %s\n", __FILE__, __LINE__, #cond);           \
            ++g_failures;                                                        \
        }                                                                        \
    } while (0)

#define CHECK_MSG(cond, msg)                                                     \
    do {                                                                         \
        ++g_checks;                                                              \
        if (!(cond)) {                                                           \
            std::printf("FAIL %s:%d  %s -- %s\n", __FILE__, __LINE__, #cond,      \
                        (msg));                                                  \
            ++g_failures;                                                        \
        }                                                                        \
    } while (0)

std::vector<uint8_t> make_blob(uint32_t seed, size_t n) {
    std::vector<uint8_t> out(n);
    uint64_t x = 0x9E3779B97F4A7C15ULL ^ (static_cast<uint64_t>(seed) << 32);
    for (size_t i = 0; i < n; ++i) {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        out[i] = static_cast<uint8_t>(x & 0xFFu);
    }
    return out;
}

void test_abi_symbols(const char* lib_path) {
    std::printf("[SECTION] abi_v8_long_horizon_symbols\n");
    if (lib_path == nullptr) {
        std::printf("  [SKIP] no --lib path supplied\n");
        return;
    }
    void* handle = dlopen(lib_path, RTLD_NOW | RTLD_LOCAL);
    if (!handle) {
        std::printf("  [SKIP] dlopen(%s) failed: %s\n", lib_path, dlerror());
        return;
    }
    using AbiFn = int32_t (*)(void);
    auto abi_fn = reinterpret_cast<AbiFn>(
            dlsym(handle, "cyber_llama_ext_abi_version"));
    CHECK(abi_fn != nullptr);
    if (abi_fn) {
        CHECK_MSG(abi_fn() == 8, "ABI version must be 8 (v8 is additive over v7)");
    }

    static const char* const kLegacy[32] = {
        "cyber_llama_ext_abi_version",
        "cyber_llama_probe_vulkan_vram",
        "cyber_llama_eval_soft_prefix_gpu",
        "cyber_llama_apply_latent_perturbation",
        "cyber_llama_spectral_entropy_logits",
        "cyber_llama_kv_compress_snapshot",
        "cyber_llama_kv_restore_snapshot",
        "cyber_llama_kv_health_telemetry",
        "cyber_llama_sample_basin_escape",
        "cyber_llama_configure_fast_vulkan_params",
        "cyber_llama_probe_cpu_ccx_topology",
        "cyber_llama_apply_ccx_thread_pinning",
        "cyber_llama_configure_hpc_context",
        "cyber_llama_configure_parallel_hpc",
        "cyber_llama_fork_shared_prefix",
        "cyber_llama_batched_parallel_decode",
        "cyber_llama_kv_compress_ckv2",
        "cyber_llama_kv_restore_ckv2",
        "cyber_llama_speculative_verify_step",
        "cyber_llama_parallel_tree_search",
        "cyber_llama_latent_think_loop",
        "cyber_llama_wilson_plaquette_score",
        "cyber_llama_sample_basin_escape_v2",
        "cyber_llama_sample_contrastive_mobilize",
        "cyber_llama_adaptive_speculative_step",
        "cyber_llama_apply_orthogonal_cvec",
        "cyber_llama_set_loop_config",
        "cyber_llama_get_loop_telemetry",
        "cyber_llama_decide_adaptive_depth",
        "cyber_llama_sample_loop_contrast",
        "cyber_llama_compute_vram_parallel_cap",
        "cyber_llama_check_sleep_window",
    };
    for (const char* sym : kLegacy) {
        CHECK_MSG(dlsym(handle, sym) != nullptr,
                  (std::string("legacy v1..v7 symbol missing: ") + sym).c_str());
    }
    static const char* const kV8[15] = {
        // v8 MPS-KV production seam (Plan 44).
        "cyber_llama_mps_kv_compress_block",
        "cyber_llama_mps_kv_restore_block",
        "cyber_llama_kv_compress_mps_snapshot",
        "cyber_llama_kv_restore_mps_snapshot",
        // v8 long-horizon CKV2 ring (Plan 41).
        "cyber_llama_ckv2_ring_create",
        "cyber_llama_ckv2_ring_destroy",
        "cyber_llama_ckv2_ring_push",
        "cyber_llama_ckv2_ring_spill",
        "cyber_llama_ckv2_ring_restore",
        "cyber_llama_ckv2_ring_get_stats",
        // v8 shadow speculative (Plan 41).
        "cyber_llama_shadow_spec_create",
        "cyber_llama_shadow_spec_destroy",
        "cyber_llama_shadow_spec_commit",
        "cyber_llama_shadow_spec_rollback",
        "cyber_llama_shadow_spec_get_stats",
    };
    for (const char* sym : kV8) {
        CHECK_MSG(dlsym(handle, sym) != nullptr,
                  (std::string("v8 symbol missing: ") + sym).c_str());
    }
    dlclose(handle);

    // The legacy v7 contract remains callable.
    int32_t loops = 0;
    CHECK(cyber_llama_decide_adaptive_depth(0.1, 0.05, 5.0, 1, 4, &loops) == 0);
    CHECK(loops >= 1 && loops <= 4);
}

void test_ring_fail_closed() {
    std::printf("[SECTION] ckv2_ring_fail_closed\n");
    // Frozen ABI v8 layouts.
    CHECK(sizeof(cyber_llama_ckv2_ring_stats) == 64);
    CHECK(sizeof(cyber_llama_shadow_spec_stats) == 80);
    cyber_llama_ckv2_ring_stats st{};
    uint32_t id = 0;
    size_t n = 0;
    uint8_t byte = 0;

    CHECK(cyber_llama_ckv2_ring_create(4, 32, nullptr) == -1);
    cyber_llama_ckv2_ring_destroy(nullptr); // NULL destroy is a no-op

    CHECK(cyber_llama_ckv2_ring_push(nullptr, 0, 1, 0, &byte, 1, &st) == -1);
    CHECK(cyber_llama_ckv2_ring_spill(nullptr, &id, 1, &n) == -1);
    CHECK(cyber_llama_ckv2_ring_restore(nullptr, 0, &byte, 1, &n, &st) == -1);
    CHECK(cyber_llama_ckv2_ring_get_stats(nullptr, &st) == -1);
    CHECK(cyber_llama_ckv2_ring_get_stats(nullptr, nullptr) == -1);
}

void test_ring_store_restore() {
    std::printf("[SECTION] ckv2_ring_store_restore_spill\n");
    cyber_llama_ckv2_ring* ring = nullptr;
    CHECK(cyber_llama_ckv2_ring_create(4, 32, &ring) == 0);
    CHECK(ring != nullptr);
    if (!ring) {
        return;
    }

    const std::vector<uint8_t> b0 = make_blob(0, 96);
    const std::vector<uint8_t> b1 = make_blob(1, 96);
    const std::vector<uint8_t> b2 = make_blob(2, 96);
    const std::vector<uint8_t> b3 = make_blob(3, 96);

    // Push edge codes.
    CHECK(cyber_llama_ckv2_ring_push(ring, 0, 0, 0, b0.data(), b0.size(), nullptr) == -2);
    CHECK(cyber_llama_ckv2_ring_push(ring, 0, 16, 0, nullptr, 4, nullptr) == -1);
    // Turn 0 is pinned; turns 1..3 are unpinned.
    CHECK(cyber_llama_ckv2_ring_push(ring, 0, 16, 1, b0.data(), b0.size(), nullptr) == 0);
    CHECK(cyber_llama_ckv2_ring_push(ring, 0, 16, 1, b0.data(), b0.size(), nullptr) == -3);
    CHECK(cyber_llama_ckv2_ring_push(ring, 1, 16, 0, b1.data(), b1.size(), nullptr) == 0);
    CHECK(cyber_llama_ckv2_ring_push(ring, 2, 16, 0, b2.data(), b2.size(), nullptr) == 0);
    CHECK(cyber_llama_ckv2_ring_push(ring, 3, 16, 0, b3.data(), b3.size(), nullptr) == 0);

    cyber_llama_ckv2_ring_stats st{};
    CHECK(cyber_llama_ckv2_ring_get_stats(ring, &st) == 0);
    CHECK(st.zone_a_tokens == 4u);
    CHECK(st.total_turns == 4u);
    CHECK(st.hot_tokens == 4u + 4u * 16u);
    CHECK(st.cold_turns == 0u);
    CHECK(st.pinned_turns == 1u);
    CHECK(st.zone_a_intact == 1u);
    CHECK(st.all_pinned_intact == 1u);

    // Hot restore is byte-exact.
    std::vector<uint8_t> out(96);
    size_t raw_bytes = 0;
    CHECK(cyber_llama_ckv2_ring_restore(
                  ring, 0, out.data(), out.size(), &raw_bytes, &st) == 0);
    CHECK(raw_bytes == b0.size());
    CHECK(out == b0);

    // Spill: budget 32 -> all three unpinned turns go cold, pinned stays hot.
    uint32_t spilled_ids[1] = {0xFFFFFFFFu};
    size_t spilled_count = 0;
    CHECK(cyber_llama_ckv2_ring_spill(ring, spilled_ids, 1, &spilled_count) == 0);
    CHECK(spilled_count == 3u);
    CHECK(spilled_ids[0] == 1u); // FIFO among unpinned turns
    CHECK(cyber_llama_ckv2_ring_get_stats(ring, &st) == 0);
    CHECK(st.cold_turns == 3u);
    CHECK(st.hot_tokens <= 32u);
    CHECK(st.all_pinned_intact == 1u);
    CHECK(st.cold_bytes > 0u);
    CHECK(st.cold_raw_bytes == 3u * 96u);

    // Cold restore is byte-exact for every spilled turn.
    const std::vector<uint8_t> expected[4] = {b0, b1, b2, b3};
    for (uint32_t t = 1; t <= 3; ++t) {
        std::vector<uint8_t> cold(96);
        size_t need = 0;
        CHECK(cyber_llama_ckv2_ring_restore(
                      ring, t, cold.data(), cold.size(), &need, nullptr) == 0);
        CHECK(need == expected[t].size());
        CHECK(cold == expected[t]);
    }

    // Size-probe contract.
    size_t need = 0;
    CHECK(cyber_llama_ckv2_ring_restore(ring, 1, nullptr, 0, &need, nullptr) == 0);
    CHECK(need == b1.size());
    const size_t blob_need = need;
    CHECK(cyber_llama_ckv2_ring_restore(ring, 1, nullptr, 8, &need, nullptr) == -1);
    std::vector<uint8_t> small(blob_need > 0 ? blob_need - 1 : 0);
    CHECK(cyber_llama_ckv2_ring_restore(
                  ring, 1, small.data(), small.size(), &need, nullptr) == -2);
    CHECK(need == b1.size());

    // Missing turn is typed, never a silent zero.
    std::vector<uint8_t> missing(8);
    CHECK(cyber_llama_ckv2_ring_restore(
                  ring, 999u, missing.data(), missing.size(), &need, &st) == -3);
    CHECK(st.last_codec_status == -7); // KvCodecStatus::MissingTurn

    cyber_llama_ckv2_ring_destroy(ring);
}

void test_ring_no_payload_and_pinned_budget() {
    std::printf("[SECTION] ckv2_ring_edge_budgets\n");

    // A turn with a token span but no raw payload spills to an empty cold wire;
    // restore must fail closed instead of returning an empty "success".
    cyber_llama_ckv2_ring* ring = nullptr;
    CHECK(cyber_llama_ckv2_ring_create(0, 0, &ring) == 0);
    if (!ring) {
        return;
    }
    CHECK(cyber_llama_ckv2_ring_push(ring, 7, 8, 0, nullptr, 0, nullptr) == 0);
    size_t spilled = 0;
    CHECK(cyber_llama_ckv2_ring_spill(ring, nullptr, 0, &spilled) == 0);
    CHECK(spilled == 1u);
    std::vector<uint8_t> out(8);
    size_t need = 0;
    cyber_llama_ckv2_ring_stats st{};
    CHECK(cyber_llama_ckv2_ring_restore(
                  ring, 7, out.data(), out.size(), &need, &st) == -3);
    CHECK(st.last_codec_status == -8); // KvCodecStatus::MissingPayload
    cyber_llama_ckv2_ring_destroy(ring);

    // Pinned turns are never evicted even when the budget is zero.
    ring = nullptr;
    CHECK(cyber_llama_ckv2_ring_create(0, 0, &ring) == 0);
    if (!ring) {
        return;
    }
    const std::vector<uint8_t> blob = make_blob(9, 32);
    CHECK(cyber_llama_ckv2_ring_push(ring, 11, 8, 1, blob.data(), blob.size(), nullptr) == 0);
    spilled = 0;
    CHECK(cyber_llama_ckv2_ring_spill(ring, nullptr, 0, &spilled) == 0);
    CHECK(spilled == 0u);
    std::vector<uint8_t> pinned(32);
    CHECK(cyber_llama_ckv2_ring_restore(
                  ring, 11, pinned.data(), pinned.size(), &need, nullptr) == 0);
    CHECK(pinned == blob);
    CHECK(cyber_llama_ckv2_ring_get_stats(ring, &st) == 0);
    CHECK(st.all_pinned_intact == 1u);
    cyber_llama_ckv2_ring_destroy(ring);

    // Spill argument validation.
    ring = nullptr;
    CHECK(cyber_llama_ckv2_ring_create(0, 0, &ring) == 0);
    if (ring) {
        uint32_t id = 0;
        CHECK(cyber_llama_ckv2_ring_spill(ring, nullptr, 1, &spilled) == -1);
        CHECK(cyber_llama_ckv2_ring_spill(ring, &id, 1, nullptr) == 0);
        cyber_llama_ckv2_ring_destroy(ring);
    }
}

void test_shadow_spec_fail_closed() {
    std::printf("[SECTION] shadow_spec_fail_closed\n");
    cyber_llama_shadow_spec_stats st{};
    CHECK(cyber_llama_shadow_spec_create(0, 1, 128, 6, nullptr) == -1);
    cyber_llama_shadow_spec_destroy(nullptr); // NULL destroy is a no-op
    CHECK(cyber_llama_shadow_spec_commit(nullptr, 1, 1, 1, &st) == -1);
    CHECK(cyber_llama_shadow_spec_rollback(nullptr, nullptr, &st) == -1);
    CHECK(cyber_llama_shadow_spec_get_stats(nullptr, &st) == -1);
    CHECK(cyber_llama_shadow_spec_get_stats(nullptr, nullptr) == -1);
}

void test_shadow_spec_commit_rollback() {
    std::printf("[SECTION] shadow_spec_commit_rollback\n");
    cyber_llama_shadow_spec* spec = nullptr;

    // Create validation mirrors ShadowSpeculativeState::init.
    CHECK(cyber_llama_shadow_spec_create(0, 0, 128, 6, &spec) == -1);  // same seq
    CHECK(spec == nullptr);
    CHECK(cyber_llama_shadow_spec_create(0, 1, -5, 6, &spec) == -1);   // negative prefix
    CHECK(cyber_llama_shadow_spec_create(0, 1, 128, 0, &spec) == -2);  // k < 1
    CHECK(cyber_llama_shadow_spec_create(0, 1, 128, 17, &spec) == -2); // k > 16
    CHECK(cyber_llama_shadow_spec_create(0, 1, 128, 6, &spec) == 0);
    CHECK(spec != nullptr);
    if (!spec) {
        return;
    }

    cyber_llama_shadow_spec_stats st{};
    CHECK(cyber_llama_shadow_spec_get_stats(spec, &st) == 0);
    CHECK(st.shadow_seq == 0);
    CHECK(st.work_seq == 1);
    CHECK(st.committed_pos == 128);
    CHECK(st.adaptive_k == 2);
    CHECK(st.max_draft_k == 6);

    // Commit validation.
    CHECK(cyber_llama_shadow_spec_commit(spec, -1, 0, 0, &st) == -1);
    CHECK(cyber_llama_shadow_spec_commit(spec, 2, 3, 1, &st) == -1); // accepted > drafted
    CHECK(cyber_llama_shadow_spec_commit(spec, 2, 1, -1, &st) == -1);
    CHECK(cyber_llama_shadow_spec_commit(spec, 0, 0, 0, &st) == 0);  // no-op step

    // Full acceptance grows k additively and commits emitted tokens.
    CHECK(cyber_llama_shadow_spec_commit(spec, 2, 2, 3, &st) == 0);
    CHECK(st.adaptive_k == 3);
    CHECK(st.committed_pos == 131);
    CHECK(st.rollbacks == 0u);
    CHECK(st.total_drafted == 2u);
    CHECK(st.total_accepted == 2u);
    CHECK(st.total_emitted == 3u);

    // Exact 50% acceptance still grows k but records a partial rollback.
    CHECK(cyber_llama_shadow_spec_commit(spec, 4, 2, 3, &st) == 0);
    CHECK(st.adaptive_k == 4);
    CHECK(st.committed_pos == 134);
    CHECK(st.rollbacks == 1u);
    CHECK(st.prefix_reprefills_avoided == 1u);

    // Multiplicative backoff below 50% acceptance.
    CHECK(cyber_llama_shadow_spec_commit(spec, 6, 1, 2, &st) == 0);
    CHECK(st.adaptive_k == 2);
    CHECK(st.committed_pos == 136);
    CHECK(st.rollbacks == 2u);

    // Position overflow fails closed and leaves state untouched.
    const int32_t huge = std::numeric_limits<int32_t>::max() - 136 + 1;
    CHECK(cyber_llama_shadow_spec_commit(spec, huge, 0, huge, &st) == -1);
    CHECK(cyber_llama_shadow_spec_get_stats(spec, &st) == 0);
    CHECK(st.committed_pos == 136);

    // Accounting-only rollback (no ctx): counters advance, no KV entries move.
    CHECK(cyber_llama_shadow_spec_rollback(spec, nullptr, &st) == 0);
    CHECK(st.rollbacks == 3u);
    CHECK(st.prefix_reprefills_avoided == 3u);
    CHECK(st.committed_pos == 136);

    cyber_llama_shadow_spec_destroy(spec);
}

} // namespace

int main(int argc, char** argv) {
    const char* lib_path = argc > 1 ? argv[1] : nullptr;
    std::printf("== cyber-llama Plan 41 ABI v8 long-horizon seam tests ==\n");

    test_abi_symbols(lib_path);
    test_ring_fail_closed();
    test_ring_store_restore();
    test_ring_no_payload_and_pinned_budget();
    test_shadow_spec_fail_closed();
    test_shadow_spec_commit_rollback();

    std::printf("\n%d checks, %d failures\n", g_checks, g_failures);
    if (g_failures == 0) {
        std::printf("PASS plan41_abi_kv\n");
        return 0;
    }
    std::printf("FAIL plan41_abi_kv\n");
    return 1;
}
