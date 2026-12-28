// SPDX-License-Identifier: MIT
// Provenance-Declaration: cyber-llama fork addition (commit 128a487c7, module mps_kv_abi_v8; rights MIT-llama-fork; base LICENSE MIT, NOTICE.cyber.md).
// Origin: standard-engineering (ABI v8 MPS-KV seam test).
// Clean-room: authored for cyber-llama from published algorithms, standard mathematics, public specifications and concept-level design notes; no third-party or sibling-repository code copied (NOTICE.cyber.md section 2).
// Provenance note: author declaration observed on disk; not an independent legal attestation.
// ABI v8 MPS-KV production seam test (additive over the 32-symbol v7 ABI).
//
// Covers:
//   1. abi_version == 8 and every legacy v1..v7 symbol still resolves, plus the
//      4 new v8 symbols (36 total).
//   2. Block-level MPS compress/restore: real codec, measured error bound,
//      judge-recomputed restore error, determinism, size-probe contract.
//   3. Matched CKV2 lane on identical bytes: typed fallback, lossless,
//      bit-exact restore.
//   4. Fail-closed controls: rank-1 cut-wire, tamper, non-finite input,
//      undersized buffer, null arguments.
//   5. Snapshot hooks fail closed without a context (the context path is the
//      exported production call path; no live model is required here).
//   6. Frozen ABI v8 struct layout and legacy v7 contract preservation.
//
// Standalone C++17, no test framework. Usage:
//   test_mps_kv_abi_v8 [path/to/libllama.so]

#include "cyber_llama_ext.h"

#include "cyber_llama/long_horizon_kv.hpp"
#include "cyber_llama/mps_kv.hpp"
#include "cyber_llama/mps_kv_seam.hpp"

#include <cmath>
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

constexpr uint32_t kTokens = 32;
constexpr uint32_t kDim = 16;
constexpr double   kMpsEps = 1.0e-3;
constexpr double   kTightEps = 1.0e-12;

std::vector<float> make_low_rank_block() {
    constexpr uint32_t kTrueRank = 3;
    const double svals[kTrueRank] = {4.0, 2.0, 1.0};
    uint64_t rng = 0x4408A11CEULL;
    auto next = [&rng]() {
        uint64_t z = (rng += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        z = z ^ (z >> 31);
        const double u = static_cast<double>(z >> 11) * (1.0 / 9007199254740992.0);
        return 2.0 * u - 1.0;
    };
    std::vector<double> left(kTokens * kTrueRank);
    std::vector<double> right(kTrueRank * kDim);
    for (double& v : left) v = next();
    for (double& v : right) v = next();
    std::vector<float> out(static_cast<size_t>(kTokens) * kDim, 0.0f);
    for (uint32_t i = 0; i < kTokens; ++i) {
        for (uint32_t j = 0; j < kDim; ++j) {
            double acc = 0.0;
            for (uint32_t k = 0; k < kTrueRank; ++k) {
                acc += left[static_cast<size_t>(i) * kTrueRank + k] * svals[k] *
                       right[static_cast<size_t>(k) * kDim + j];
            }
            out[static_cast<size_t>(i) * kDim + j] = static_cast<float>(acc);
        }
    }
    return out;
}

double frobenius(const std::vector<float>& v) {
    double acc = 0.0;
    for (float x : v) acc += static_cast<double>(x) * static_cast<double>(x);
    return std::sqrt(acc);
}

double frobenius_diff(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size()) return std::numeric_limits<double>::infinity();
    double acc = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double d = static_cast<double>(a[i]) - static_cast<double>(b[i]);
        acc += d * d;
    }
    return std::sqrt(acc);
}

bool bit_equal(const std::vector<float>& a, const std::vector<float>& b) {
    return a.size() == b.size() &&
           (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0);
}

cyber_llama_mps_kv_params mps_params() {
    cyber_llama_mps_kv_params p{};
    p.max_rank = 8;
    p.power_iters = 64;
    p.max_rel_error = kMpsEps;
    p.seed = 0x4408A11CEULL;
    p.min_tokens = 1;
    p.min_dim = 1;
    p.min_compression_ratio = 1.0;
    p.fallback_to_ckv2 = 0;
    return p;
}

cyber_llama_mps_kv_params ckv2_params() {
    cyber_llama_mps_kv_params p{};
    p.max_rank = 1;
    p.power_iters = 8;
    p.max_rel_error = kTightEps;
    p.seed = 0x4408A11CEULL;
    p.min_tokens = 1;
    p.min_dim = 1;
    p.min_compression_ratio = 1.0;
    p.fallback_to_ckv2 = 1;
    p.lossless_fallback = 0;
    return p;
}

void test_abi_symbols(const char* lib_path) {
    std::printf("[SECTION] abi_v8_symbols\n");
    void* handle = dlopen(lib_path, RTLD_NOW | RTLD_LOCAL);
    if (!handle) {
        std::printf("  [SKIP] dlopen(%s) failed: %s\n", lib_path, dlerror());
        return;
    }
    using AbiFn = int32_t (*)(void);
    auto abi_fn = reinterpret_cast<AbiFn>(dlsym(handle, "cyber_llama_ext_abi_version"));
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
    static const char* const kV8[4] = {
        "cyber_llama_mps_kv_compress_block",
        "cyber_llama_mps_kv_restore_block",
        "cyber_llama_kv_compress_mps_snapshot",
        "cyber_llama_kv_restore_mps_snapshot",
    };
    for (const char* sym : kV8) {
        CHECK_MSG(dlsym(handle, sym) != nullptr,
                  (std::string("v8 symbol missing: ") + sym).c_str());
    }
    dlclose(handle);
}

void test_frozen_layout_and_legacy_contract() {
    std::printf("[SECTION] frozen_layout_and_legacy_contract\n");
    CHECK(sizeof(cyber_llama_mps_kv_params) == 64);
    CHECK(sizeof(cyber_llama_mps_kv_stats) == 80);
    CHECK(offsetof(cyber_llama_mps_kv_params, max_rel_error) == 8);
    CHECK(offsetof(cyber_llama_mps_kv_params, seed) == 16);
    CHECK(offsetof(cyber_llama_mps_kv_params, dim) == 24);
    CHECK(offsetof(cyber_llama_mps_kv_params, min_compression_ratio) == 48);
    CHECK(offsetof(cyber_llama_mps_kv_stats, tokens) == 16);
    CHECK(offsetof(cyber_llama_mps_kv_stats, rel_frobenius_error) == 40);
    CHECK(offsetof(cyber_llama_mps_kv_stats, raw_bytes) == 64);

    /* Legacy v7 contract still works exactly as before. */
    int32_t loops = 0;
    CHECK(cyber_llama_decide_adaptive_depth(0.1, 0.05, 5.0, 1, 4, &loops) == 0);
    CHECK(loops >= 1 && loops <= 4);

    /* Legacy snapshot hooks remain fail-closed on null arguments. */
    CHECK(cyber_llama_kv_compress_ckv2(nullptr, 0, nullptr, 0, nullptr,
                                        nullptr, nullptr, nullptr) == -1);
    CHECK(cyber_llama_kv_restore_ckv2(nullptr, 0, nullptr, 0) == -1);
    CHECK(cyber_llama_kv_compress_snapshot(nullptr, 0, nullptr, 0, nullptr,
                                           nullptr, nullptr) == -1);
}

void test_block_mps_and_ckv2_lanes() {
    std::printf("[SECTION] block_mps_and_ckv2_lanes\n");
    const std::vector<float> block = make_low_rank_block();
    const double norm = frobenius(block);

    /* ---- MPS lane ------------------------------------------------------ */
    cyber_llama_mps_kv_params mp = mps_params();
    size_t wire_bytes = 0;
    cyber_llama_mps_kv_stats probe_stats{};
    CHECK(cyber_llama_mps_kv_compress_block(
                  block.data(), kTokens, kDim, &mp, nullptr, 0,
                  &wire_bytes, &probe_stats) == 0);
    CHECK(wire_bytes > 0);
    CHECK(probe_stats.codec == 1);
    CHECK(probe_stats.rank_used >= 1);
    CHECK(probe_stats.rel_frobenius_error <= kMpsEps + 1e-9);
    CHECK(probe_stats.lossless == 0);

    std::vector<uint8_t> wire(wire_bytes);
    cyber_llama_mps_kv_stats stats{};
    CHECK(cyber_llama_mps_kv_compress_block(
                  block.data(), kTokens, kDim, &mp, wire.data(), wire.size(),
                  &wire_bytes, &stats) == 0);
    wire.resize(wire_bytes);
    CHECK(stats.status == 0);
    CHECK(stats.codec == 1);
    CHECK(stats.tokens == kTokens && stats.dim == kDim);
    CHECK(stats.wire_bytes == wire.size());

    /* Determinism. */
    size_t wire2_bytes = 0;
    CHECK(cyber_llama_mps_kv_compress_block(
                  block.data(), kTokens, kDim, &mp, nullptr, 0,
                  &wire2_bytes, nullptr) == 0);
    std::vector<uint8_t> wire2(wire2_bytes);
    CHECK(cyber_llama_mps_kv_compress_block(
                  block.data(), kTokens, kDim, &mp, wire2.data(), wire2.size(),
                  &wire2_bytes, nullptr) == 0);
    CHECK(wire == wire2);

    std::vector<float> restored(block.size(), 0.0f);
    uint32_t out_tokens = 0;
    uint32_t out_dim = 0;
    cyber_llama_mps_kv_stats restore_stats{};
    CHECK(cyber_llama_mps_kv_restore_block(
                  wire.data(), wire.size(), restored.data(), restored.size(),
                  &out_tokens, &out_dim, &restore_stats) == 0);
    CHECK(out_tokens == kTokens);
    CHECK(out_dim == kDim);
    const double judge_err = frobenius_diff(block, restored) / norm;
    CHECK(std::isfinite(judge_err));
    CHECK_MSG(judge_err <= stats.rel_frobenius_error + 1e-6,
              "judge-measured error must not exceed the producer's reported bound");
    CHECK(judge_err <= kMpsEps + 1e-6);

    /* Size-probe contract. */
    CHECK(cyber_llama_mps_kv_compress_block(
                  block.data(), kTokens, kDim, &mp, nullptr, 16,
                  nullptr, nullptr) == -1);
    CHECK(cyber_llama_mps_kv_compress_block(
                  block.data(), kTokens, kDim, &mp, wire.data(),
                  wire.size() - 1, nullptr, nullptr) == -2);

    /* ---- CKV2 matched lane on identical bytes ------------------------- */
    cyber_llama_mps_kv_params cp = ckv2_params();
    size_t ckv2_bytes = 0;
    cyber_llama_mps_kv_stats cprobe{};
    CHECK(cyber_llama_mps_kv_compress_block(
                  block.data(), kTokens, kDim, &cp, nullptr, 0,
                  &ckv2_bytes, &cprobe) == 0);
    std::vector<uint8_t> ckv2_wire(ckv2_bytes);
    cyber_llama_mps_kv_stats cstats{};
    CHECK(cyber_llama_mps_kv_compress_block(
                  block.data(), kTokens, kDim, &cp, ckv2_wire.data(),
                  ckv2_wire.size(), &ckv2_bytes, &cstats) == 0);
    ckv2_wire.resize(ckv2_bytes);
    CHECK(cstats.codec == 0);
    CHECK(cstats.fallback_used == 1);
    CHECK(cstats.fallback_status < 0);
    CHECK(cstats.lossless == 1);
    CHECK(std::memcmp(ckv2_wire.data(), "CKV2", 4) == 0);

    std::vector<float> ckv2_restored(block.size(), 0.0f);
    uint32_t ct = 0;
    uint32_t cd = 0;
    cyber_llama_mps_kv_stats crest{};
    CHECK(cyber_llama_mps_kv_restore_block(
                  ckv2_wire.data(), ckv2_wire.size(), ckv2_restored.data(),
                  ckv2_restored.size(), &ct, &cd, &crest) == 0);
    CHECK(bit_equal(block, ckv2_restored));
    CHECK(crest.codec == 0);
    CHECK(crest.lossless == 1);

    std::printf("  mps wire=%zu rank=%u rel=%.3e judge=%.3e | ckv2 wire=%zu\n",
                wire.size(), stats.rank_used, stats.rel_frobenius_error,
                judge_err, ckv2_wire.size());
}

void test_fail_closed_controls() {
    std::printf("[SECTION] fail_closed_controls\n");
    const std::vector<float> block = make_low_rank_block();

    /* Rank-1 cut-wire with a tight budget and no fallback must be refused. */
    cyber_llama_mps_kv_params cut = ckv2_params();
    cut.fallback_to_ckv2 = 0;
    size_t bytes = 0;
    cyber_llama_mps_kv_stats cut_stats{};
    const int32_t cut_rc = cyber_llama_mps_kv_compress_block(
            block.data(), kTokens, kDim, &cut, nullptr, 0, &bytes, &cut_stats);
    CHECK(cut_rc < 0);
    CHECK(cut_stats.status == cut_rc);

    /* Non-finite input is rejected by the MPS lane without fallback. */
    std::vector<float> bad = block;
    bad[5] = std::numeric_limits<float>::quiet_NaN();
    cyber_llama_mps_kv_params strict = mps_params();
    strict.fallback_to_ckv2 = 0;
    CHECK(cyber_llama_mps_kv_compress_block(
                  bad.data(), kTokens, kDim, &strict, nullptr, 0,
                  &bytes, nullptr) == -10);

    /* Tamper: one flipped payload byte must fail closed on restore. */
    cyber_llama_mps_kv_params mp = mps_params();
    CHECK(cyber_llama_mps_kv_compress_block(
                  block.data(), kTokens, kDim, &mp, nullptr, 0,
                  &bytes, nullptr) == 0);
    std::vector<uint8_t> wire(bytes);
    CHECK(cyber_llama_mps_kv_compress_block(
                  block.data(), kTokens, kDim, &mp, wire.data(), wire.size(),
                  &bytes, nullptr) == 0);
    wire.back() ^= 0x01u;
    std::vector<float> sink(block.size(), 0.0f);
    CHECK(cyber_llama_mps_kv_restore_block(
                  wire.data(), wire.size(), sink.data(), sink.size(),
                  nullptr, nullptr, nullptr) < 0);

    /* Null / empty / undersized arguments. */
    CHECK(cyber_llama_mps_kv_compress_block(
                  nullptr, kTokens, kDim, &mp, nullptr, 0, nullptr, nullptr) == -1);
    CHECK(cyber_llama_mps_kv_compress_block(
                  block.data(), 0, kDim, &mp, nullptr, 0, nullptr, nullptr) == -1);
    CHECK(cyber_llama_mps_kv_compress_block(
                  block.data(), kTokens, 0, &mp, nullptr, 0, nullptr, nullptr) == -1);
    CHECK(cyber_llama_mps_kv_restore_block(
                  nullptr, 0, sink.data(), sink.size(), nullptr, nullptr,
                  nullptr) == -1);
    CHECK(cyber_llama_mps_kv_restore_block(
                  wire.data(), wire.size(), nullptr, 0, nullptr, nullptr,
                  nullptr) == -1);
}

void store_le_f32(uint8_t* p, float f) {
    uint32_t bits = 0;
    std::memcpy(&bits, &f, sizeof(bits));
    p[0] = static_cast<uint8_t>(bits & 0xFFu);
    p[1] = static_cast<uint8_t>((bits >> 8) & 0xFFu);
    p[2] = static_cast<uint8_t>((bits >> 16) & 0xFFu);
    p[3] = static_cast<uint8_t>((bits >> 24) & 0xFFu);
}

float load_le_f32(const uint8_t* p) {
    const uint32_t bits = static_cast<uint32_t>(p[0])
                        | (static_cast<uint32_t>(p[1]) << 8)
                        | (static_cast<uint32_t>(p[2]) << 16)
                        | (static_cast<uint32_t>(p[3]) << 24);
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

std::vector<uint8_t> floats_to_le(const std::vector<float>& v) {
    std::vector<uint8_t> out(v.size() * sizeof(float));
    for (size_t i = 0; i < v.size(); ++i) store_le_f32(out.data() + i * 4, v[i]);
    return out;
}

std::vector<float> le_to_floats(const std::vector<uint8_t>& raw) {
    std::vector<float> out(raw.size() / sizeof(float));
    for (size_t i = 0; i < out.size(); ++i) out[i] = load_le_f32(raw.data() + i * 4);
    return out;
}

void test_envelope_interop_with_kv_policy() {
    std::printf("[SECTION] envelope_interop_with_kv_policy\n");
    using cyber_llama::horizon::KvCodecBlockStats;
    using cyber_llama::horizon::KvCodecPolicy;
    using cyber_llama::horizon::KvCodecPolicyConfig;
    using cyber_llama::horizon::KvCodecStatus;

    const std::vector<float> block = make_low_rank_block();
    const std::vector<uint8_t> raw = floats_to_le(block);
    const double norm = frobenius(block);

    /* Seam -> policy restore. */
    cyber_llama_mps_kv_params mp = mps_params();
    size_t bytes = 0;
    CHECK(cyber_llama_mps_kv_compress_block(
                  block.data(), kTokens, kDim, &mp, nullptr, 0, &bytes, nullptr) == 0);
    std::vector<uint8_t> seam_wire(bytes);
    CHECK(cyber_llama_mps_kv_compress_block(
                  block.data(), kTokens, kDim, &mp, seam_wire.data(),
                  seam_wire.size(), &bytes, nullptr) == 0);
    seam_wire.resize(bytes);
    CHECK(std::memcmp(seam_wire.data(), "CMPS", 4) == 0);

    std::vector<uint8_t> policy_raw;
    KvCodecBlockStats policy_stats{};
    CHECK(cyber_llama::horizon::restore_kv_block_policy(
                  seam_wire.data(), seam_wire.size(), policy_raw,
                  &policy_stats) == KvCodecStatus::Ok);
    CHECK(policy_raw.size() == raw.size());
    const std::vector<float> policy_block = le_to_floats(policy_raw);
    const double policy_err = frobenius_diff(block, policy_block) / norm;
    CHECK(std::isfinite(policy_err));
    CHECK(policy_err <= kMpsEps + 1e-6);
    CHECK(policy_stats.codec == KvCodecPolicy::MpsLowRank);
    CHECK(policy_stats.rel_frobenius_error <= kMpsEps + 1e-9);

    /* Policy -> seam restore. */
    KvCodecPolicyConfig cfg{};
    cfg.codec = KvCodecPolicy::MpsLowRank;
    cfg.mps.max_rank = 8;
    cfg.mps.max_rel_error = kMpsEps;
    cfg.mps.power_iters = 64;
    cfg.mps.seed = 0x4408A11CEULL;
    cfg.mps.lossless_fallback = false;
    cfg.min_compression_ratio = 1.05;
    cfg.fallback_to_ckv2 = false;
    cfg.min_tokens = 1;
    cfg.min_dim = 1;
    CHECK(cyber_llama::horizon::validate_kv_codec_policy(cfg) == KvCodecStatus::Ok);
    std::vector<uint8_t> policy_wire;
    KvCodecBlockStats enc_stats{};
    CHECK(cyber_llama::horizon::compress_kv_block_policy(
                  cfg, raw.data(), raw.size(), kTokens, policy_wire,
                  &enc_stats) == KvCodecStatus::Ok);
    CHECK(std::memcmp(policy_wire.data(), "CMPS", 4) == 0);

    std::vector<float> seam_block;
    uint32_t st_tokens = 0;
    uint32_t st_dim = 0;
    CHECK(cyber_llama::mps::mps_kv_seam_restore_block(
                  policy_wire.data(), policy_wire.size(), seam_block,
                  &st_tokens, &st_dim, nullptr) == 0);
    CHECK(st_tokens == kTokens);
    CHECK(st_dim == kDim);
    const double seam_err = frobenius_diff(block, seam_block) / norm;
    CHECK(std::isfinite(seam_err));
    CHECK(seam_err <= kMpsEps + 1e-6);
}

void test_snapshot_hooks_fail_closed() {
    std::printf("[SECTION] snapshot_hooks_fail_closed\n");
    cyber_llama_mps_kv_params p = mps_params();
    CHECK(cyber_llama_kv_compress_mps_snapshot(
                  nullptr, 0, &p, nullptr, 0, nullptr, nullptr) == -1);
    const uint8_t dummy[8] = {0};
    CHECK(cyber_llama_kv_restore_mps_snapshot(
                  nullptr, 0, dummy, sizeof(dummy), nullptr) == -1);
    /* No params uses the documented safe default (CKV2 fallback). */
    CHECK(cyber_llama_kv_compress_mps_snapshot(
                  nullptr, 0, nullptr, nullptr, 0, nullptr, nullptr) == -1);
}

} // namespace

int main(int argc, char** argv) {
    const char* lib_path = argc > 1 ? argv[1] : "libllama.so";
    std::printf("== cyber-llama ABI v8 MPS-KV seam tests (lib=%s) ==\n", lib_path);

    test_abi_symbols(lib_path);
    test_frozen_layout_and_legacy_contract();
    test_block_mps_and_ckv2_lanes();
    test_envelope_interop_with_kv_policy();
    test_fail_closed_controls();
    test_snapshot_hooks_fail_closed();

    std::printf("\n%d checks, %d failures\n", g_checks, g_failures);
    if (g_failures == 0) {
        std::printf("PASS mps_kv_abi_v8\n");
        return 0;
    }
    std::printf("FAIL mps_kv_abi_v8\n");
    return 1;
}
