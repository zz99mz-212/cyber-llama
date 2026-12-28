// SPDX-License-Identifier: MIT
// Provenance-Declaration: cyber-llama fork addition (commit 128a487c7, module cyber_llama_suite; rights MIT-llama-fork; base LICENSE MIT, NOTICE.cyber.md).
// Origin: original-invention.
// Clean-room: authored for cyber-llama from published algorithms, standard mathematics, public specifications and concept-level design notes; no third-party or sibling-repository code copied (NOTICE.cyber.md section 2).
// Provenance note: author declaration observed on disk; not an independent legal attestation.
// Standalone C++17 unit + dlopen ABI v7 test suite for cyber-llama.
// Zero external test framework dependencies.
// Usage:
//   ./test_cyber_llama_suite [--lib <path/to/libllama.so>]

#include "cyber_llama/beyond_ar.hpp"
#include "cyber_llama/hpc_vulkan.hpp"
#include "cyber_llama/kv_engine.hpp"
#include "cyber_llama/native_physics.hpp"
#include "cyber_llama_ext.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <limits>
#include <string>
#include <vector>

namespace {

struct TestRunner {
    int passed = 0;
    int failed = 0;

    void check(bool cond, const char * expr, const char * file, int line, const std::string & msg = "") {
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

bool is_finite_double(double v) {
    return std::isfinite(v);
}

// Deterministic xorshift64 PRNG for reproducible tests.
struct XorShift64 {
    uint64_t state;
    explicit XorShift64(uint64_t seed) : state(seed ? seed : 0x9e3779b97f4a7c15ULL) {}
    uint64_t next_u64() {
        uint64_t x = state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        state = x;
        return x;
    }
    double next_signed() {
        return (static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0)) * 2.0 - 1.0;
    }
};

// Build a synthetic Q8_0-like interleaved buffer:
// repeated blocks of [2-byte fp16 scale][32 quantized int8 values].
std::vector<uint8_t> make_synthetic_q8_buffer(size_t n_blocks) {
    constexpr size_t kBlockBytes = 34; // 2-byte scale + 32 int8 quants
    std::vector<uint8_t> buf(n_blocks * kBlockBytes, 0);
    XorShift64 rng(0xC0FFEE1234ULL);
    for (size_t b = 0; b < n_blocks; ++b) {
        uint8_t * p = buf.data() + b * kBlockBytes;
        uint16_t scale = static_cast<uint16_t>(0x3800u + (b % 4u) * 0x0010u);
        p[0] = static_cast<uint8_t>(scale & 0xFFu);
        p[1] = static_cast<uint8_t>((scale >> 8) & 0xFFu);
        if ((b % 3u) == 0u) {
            for (size_t i = 0; i < 32; ++i) {
                p[2 + i] = (i % 8u == 0u)
                    ? static_cast<uint8_t>(static_cast<int8_t>((b + i) & 0x07u))
                    : 0u;
            }
        } else {
            int8_t val = static_cast<int8_t>((b * 3u) % 15u - 7);
            for (size_t i = 0; i < 32; ++i) {
                p[2 + i] = static_cast<uint8_t>(static_cast<int8_t>(
                    val + (i < 16 ? 0 : static_cast<int>(rng.next_u64() % 3u) - 1)));
            }
        }
    }
    return buf;
}

// Pack a Ghrr4x4 into 32 floats: 16 real floats followed by 16 imaginary floats.
void pack_ghrr_32(const cyber_llama::physics::Ghrr4x4 & m, float out[32]) {
    std::memcpy(out,      m.re, 16 * sizeof(float));
    std::memcpy(out + 16, m.im, 16 * sizeof(float));
}

// ============================================================================
// Layer 1: cyber_llama::kv
// ============================================================================
void test_kv_engine() {
    std::printf("[SECTION] cyber_llama::kv\n");

    // 1. CKV2 round-trip, ratio > 1.0, truncation, single-bit tamper across all 4 regions,
    //    and snapshot fail-closed size-probe/null checks.
    {
        const std::vector<uint8_t> raw = make_synthetic_q8_buffer(512);
        std::vector<uint8_t> wire;
        uint32_t codec_flags = 0;
        double ratio = 0.0;

        int32_t rc = cyber_llama::kv::ckv2_compress_bytes(
            raw.data(), raw.size(), wire, &codec_flags, &ratio);
        CHECK_MSG(rc == 0, "ckv2_compress_bytes failed");
        CHECK_MSG(wire.size() > cyber_llama::kv::kCkv2HeaderBytes, "CKV2 wire must include header + payload");
        CHECK_MSG(codec_flags != 0u, "CKV2 codec_flags must record used block mode(s)");
        const double computed_ratio = static_cast<double>(raw.size()) / static_cast<double>(wire.size());
        CHECK_MSG(computed_ratio > 1.0 && ratio > 1.0, "CKV2 ratio on synthetic Q8_0 buffer must exceed 1.0");

        // Verify header magic & version.
        CHECK(std::memcmp(wire.data(), cyber_llama::kv::kCkv2Magic, 4) == 0);

        // Round-trip decompression (0 byte diff).
        std::vector<uint8_t> restored;
        uint32_t dec_flags = 0;
        rc = cyber_llama::kv::ckv2_decompress_bytes(wire.data(), wire.size(), restored, &dec_flags);
        CHECK_MSG(rc == 0, "ckv2_decompress_bytes failed");
        CHECK_MSG(restored.size() == raw.size(), "CKV2 restored size mismatch");
        CHECK_MSG(std::memcmp(raw.data(), restored.data(), raw.size()) == 0,
                  "CKV2 round-trip must have 0 byte diff");

        // Truncation rejection.
        std::vector<uint8_t> sink;
        rc = cyber_llama::kv::ckv2_decompress_bytes(wire.data(), wire.size() - 1, sink, nullptr);
        CHECK_MSG(rc < 0, "CKV2 decompress must reject truncated wire buffer");
        rc = cyber_llama::kv::ckv2_decompress_bytes(wire.data(), cyber_llama::kv::kCkv2HeaderBytes - 1, sink, nullptr);
        CHECK_MSG(rc < 0, "CKV2 decompress must reject truncated header");

        // Single-bit tamper rejection across exact CKV2 regions:
        //   header prefix [0..40), raw_sha256 [40..72), wire_sha256 [72..104), payload [104..size).
        const size_t tamper_offsets[] = {
            0,                                          // magic
            4,                                          // version
            8,                                          // block_size
            16,                                         // raw_size
            24,                                         // payload_size
            32,                                         // codec_flags
            cyber_llama::kv::kCkv2RawShaOffset,         // raw_sha256 start
            cyber_llama::kv::kCkv2RawShaOffset + 15,    // raw_sha256 mid
            cyber_llama::kv::kCkv2RawShaOffset + 31,    // raw_sha256 end
            cyber_llama::kv::kCkv2WireShaOffset,        // wire_sha256 start
            cyber_llama::kv::kCkv2WireShaOffset + 15,   // wire_sha256 mid
            cyber_llama::kv::kCkv2WireShaOffset + 31,   // wire_sha256 end
            cyber_llama::kv::kCkv2HeaderBytes,          // payload block header
            cyber_llama::kv::kCkv2HeaderBytes + 5,      // payload data byte
            wire.size() - 1                             // payload tail byte
        };
        for (size_t off : tamper_offsets) {
            std::vector<uint8_t> tampered = wire;
            tampered[off] ^= 0x01u;
            std::vector<uint8_t> bad_out;
            rc = cyber_llama::kv::ckv2_decompress_bytes(tampered.data(), tampered.size(), bad_out, nullptr);
            CHECK_MSG(rc < 0, "CKV2 single-bit tamper must fail closed at offset " + std::to_string(off));
        }

        // Snapshot API fail-closed checks (size probe w/ null ctx, dst==null && dst_cap>0).
        size_t comp_b = 0, raw_b = 0;
        double snap_ratio = 0.0;
        uint32_t snap_flags = 0;
        CHECK(cyber_llama::kv::ckv2_compress_snapshot(
                  nullptr, 0, nullptr, 0, &comp_b, &raw_b, &snap_ratio, &snap_flags) < 0);
        CHECK(cyber_llama::kv::ckv2_compress_snapshot(
                  nullptr, 0, nullptr, 64, &comp_b, &raw_b, &snap_ratio, &snap_flags) < 0);
        CHECK(cyber_llama::kv::ckv2_restore_snapshot(nullptr, 0, wire.data(), wire.size()) < 0);
    }

    // 2. KvPrefixTree: hash_tokens / register_prefix / lookup hit & miss / refcount / stats.
    {
        cyber_llama::kv::KvPrefixTree tree;
        const std::vector<llama_token> prefix_a = {1, 42, 77, 108, 256};
        const std::vector<llama_token> prefix_b = {1, 42, 77, 999, 1024};

        const std::string hash_a1 = cyber_llama::kv::KvPrefixTree::hash_tokens(
            prefix_a.data(), static_cast<int32_t>(prefix_a.size()));
        const std::string hash_a2 = cyber_llama::kv::KvPrefixTree::hash_tokens(
            prefix_a.data(), static_cast<int32_t>(prefix_a.size()));
        const std::string hash_b  = cyber_llama::kv::KvPrefixTree::hash_tokens(
            prefix_b.data(), static_cast<int32_t>(prefix_b.size()));
        CHECK(hash_a1.size() == 64);
        CHECK(hash_a1 == hash_a2);
        CHECK(hash_a1 != hash_b);

        // Miss before registration.
        CHECK(tree.lookup(hash_a1) == nullptr);
        CHECK(tree.find(hash_a1) == nullptr);

        // Register hot node and verify lookup hit.
        CHECK(tree.register_prefix(hash_a1, static_cast<uint32_t>(prefix_a.size()), 0) == 0);
        const cyber_llama::kv::PrefixNode * hit = tree.lookup(hash_a1);
        CHECK(hit != nullptr);
        if (hit) {
            CHECK(hit->token_len == prefix_a.size());
            CHECK(hit->seq_id == 0);
            CHECK(hit->hits >= 1);
            CHECK(hit->ref_count == 1);
        }

        // Lookup miss on distinct prefix.
        CHECK(tree.lookup(hash_b) == nullptr);

        const cyber_llama::kv::PrefixTreeStats st = tree.stats();
        CHECK(st.total_nodes == 1);
        CHECK(st.hot_nodes == 1);
        CHECK(st.cold_nodes == 0);
        CHECK(st.total_hits >= 1);
        CHECK(st.total_misses >= 2);
    }

    // 3. KvSaliencePolicy: sink + anchor + recent retention & KL-drift check.
    {
        const uint32_t seq_len  = 64;
        const uint32_t k_sink   = 4;
        const uint32_t k_recent = 8;
        const std::vector<cyber_llama::kv::SalienceSpan> anchors = {
            {12, 16, "anchor_a"},
            {28, 32, "anchor_b"}
        };

        const cyber_llama::kv::SaliencePlan plan =
            cyber_llama::kv::KvSaliencePolicy::build_salience_plan(seq_len, k_sink, k_recent, anchors);
        CHECK(plan.seq_len == seq_len);
        CHECK(plan.retain_bitmap.size() == seq_len);
        CHECK(plan.all_sinks_retained);
        CHECK(plan.all_anchors_retained);
        CHECK(plan.all_recent_retained);
        CHECK(plan.retained_count + plan.evictable_count == seq_len);
        for (uint32_t i = 0; i < k_sink; ++i) {
            CHECK(plan.retain_bitmap[i] != 0);
        }
        for (uint32_t i = 12; i < 16; ++i) {
            CHECK(plan.retain_bitmap[i] != 0);
        }
        for (uint32_t i = 28; i < 32; ++i) {
            CHECK(plan.retain_bitmap[i] != 0);
        }
        for (uint32_t i = seq_len - k_recent; i < seq_len; ++i) {
            CHECK(plan.retain_bitmap[i] != 0);
        }

        // KL drift check: identical -> 0.0; small perturbation passes; huge shift fails (-5).
        const std::vector<float> full_logits = {4.0f, 2.0f, 1.0f, 0.5f, 0.0f, -1.0f, -2.0f, -3.0f};
        double kl = -1.0;
        CHECK(cyber_llama::kv::KvSaliencePolicy::verify_salience_kl_drift(
                  full_logits.data(), full_logits.data(),
                  static_cast<int32_t>(full_logits.size()), 0.05, &kl) == 0);
        CHECK(is_finite_double(kl) && std::abs(kl) < 1e-6);

        std::vector<float> shifted = full_logits;
        shifted[0] = -4.0f;
        shifted[7] = 5.0f;
        double kl_bad = 0.0;
        CHECK(cyber_llama::kv::KvSaliencePolicy::verify_salience_kl_drift(
                  full_logits.data(), shifted.data(),
                  static_cast<int32_t>(full_logits.size()), 0.05, &kl_bad) == -5);
        CHECK(is_finite_double(kl_bad) && kl_bad > 0.05);
    }
}

// ============================================================================
// Layer 3: cyber_llama::physics
// ============================================================================
void test_native_physics() {
    std::printf("[SECTION] cyber_llama::physics\n");

    // 1. GHRR 4x4 unitary bind/unbind: non-commutativity, exact unbinding, AVX2 vs scalar parity.
    {
        const float angles_a[4] = {0.2f, 0.7f, 1.3f, -0.4f};
        const float angles_b[4] = {1.1f, -0.6f, 0.3f, 0.9f};
        const auto A = cyber_llama::physics::ghrr_from_angles(angles_a, 0.85f);
        const auto B = cyber_llama::physics::ghrr_from_angles(angles_b, 0.75f);

        const auto ab_scalar = cyber_llama::physics::ghrr_bind(A, B, /*force_scalar=*/true);
        const auto ba_scalar = cyber_llama::physics::ghrr_bind(B, A, /*force_scalar=*/true);
        const auto ab_fast   = cyber_llama::physics::ghrr_bind(A, B, /*force_scalar=*/false);

        const double noncomm = cyber_llama::physics::ghrr_frobenius_diff(ab_scalar, ba_scalar);
        const double parity  = cyber_llama::physics::ghrr_frobenius_diff(ab_scalar, ab_fast);
        CHECK_MSG(noncomm > 1e-3, "GHRR 4x4 bind must be non-commutative");
        CHECK_MSG(parity <= 1e-5, "GHRR AVX2 vs scalar max_diff must be <= 1e-5");

        const auto recovered = cyber_llama::physics::ghrr_unbind(ab_fast, B, /*force_scalar=*/false);
        const double unbind_err = cyber_llama::physics::ghrr_frobenius_diff(recovered, A);
        CHECK_MSG(unbind_err < 1e-4, "GHRR 4x4 unbind error must be < 1e-4");
    }

    // 2. Wilson plaquette: quaternion (n_edges=4) and 4x4 complex (n_edges=32), flat vs contradictory + parity.
    {
        // Quaternion mode (n_edges = 4): (w, x, y, z)
        const float q_id[4]   = { 1.0f, 0.0f, 0.0f, 0.0f};
        const float q_flip[4] = {-1.0f, 0.0f, 0.0f, 0.0f};
        double tr_flat = 0.0, def_flat = 0.0;
        double tr_bad = 0.0, def_bad = 0.0;
        double tr_bad_s = 0.0, def_bad_s = 0.0;

        CHECK(cyber_llama::physics::wilson_plaquette_score(
                  q_id, q_id, q_id, q_id, 4, &tr_flat, &def_flat, true) == 0);
        CHECK_MSG(def_flat < 1e-5, "Quaternion flat loop defect must be < 1e-5");

        CHECK(cyber_llama::physics::wilson_plaquette_score(
                  q_id, q_id, q_id, q_flip, 4, &tr_bad, &def_bad, false) == 0);
        CHECK_MSG(def_bad > 0.25, "Quaternion contradictory loop defect must be > 0.25");

        CHECK(cyber_llama::physics::wilson_plaquette_score(
                  q_id, q_id, q_id, q_flip, 4, &tr_bad_s, &def_bad_s, true) == 0);
        CHECK(std::abs(def_bad - def_bad_s) <= 1e-5);
        CHECK(std::abs(tr_bad - tr_bad_s) <= 1e-5);

        // 4x4 complex unitary mode (n_edges = 32): 16 re + 16 im
        auto u_id_m = cyber_llama::physics::ghrr_identity();
        auto u_flip_m = u_id_m;
        for (int i = 0; i < 4; ++i) {
            u_flip_m.re[i * 4 + i] = -1.0f;
        }
        float u_id[32] = {};
        float u_flip[32] = {};
        pack_ghrr_32(u_id_m, u_id);
        pack_ghrr_32(u_flip_m, u_flip);

        double ctr_flat = 0.0, cdef_flat = 0.0;
        double ctr_bad = 0.0, cdef_bad = 0.0;
        double ctr_bad_s = 0.0, cdef_bad_s = 0.0;

        CHECK(cyber_llama::physics::wilson_plaquette_score(
                  u_id, u_id, u_id, u_id, 32, &ctr_flat, &cdef_flat, false) == 0);
        CHECK_MSG(cdef_flat < 1e-5, "4x4 complex flat loop defect must be < 1e-5");

        CHECK(cyber_llama::physics::wilson_plaquette_score(
                  u_id, u_id, u_id, u_flip, 32, &ctr_bad, &cdef_bad, false) == 0);
        CHECK_MSG(cdef_bad > 0.25, "4x4 complex contradictory loop defect must be > 0.25");

        CHECK(cyber_llama::physics::wilson_plaquette_score(
                  u_id, u_id, u_id, u_flip, 32, &ctr_bad_s, &cdef_bad_s, true) == 0);
        CHECK_MSG(std::abs(cdef_bad - cdef_bad_s) <= 1e-5, "Wilson 4x4 AVX2 vs scalar defect parity <= 1e-5");
        CHECK_MSG(std::abs(ctr_bad - ctr_bad_s) <= 1e-5, "Wilson 4x4 AVX2 vs scalar trace parity <= 1e-5");
    }

    // 3. Syntergic relaxation: monotonic energy drop across successive iterations.
    {
        constexpr uint32_t kRows = 4, kCols = 4;
        constexpr size_t kN = kRows * kCols;
        std::vector<float> phi(kN, 0.0f);
        std::vector<float> source(kN, 0.0f);
        XorShift64 rng(0x5177E061ULL);
        for (size_t i = 0; i < kN; ++i) {
            phi[i]    = static_cast<float>(rng.next_signed() * 2.0);
            source[i] = static_cast<float>(std::sin(static_cast<double>(i) * 0.4));
        }

        double prev_energy = std::numeric_limits<double>::infinity();
        for (int iter = 0; iter < 8; ++iter) {
            cyber_llama::physics::SyntergicResult res{};
            CHECK(cyber_llama::physics::relax_syntergic_field(
                      phi.data(), source.data(), kRows, kCols, 0.25f, 0.1f, 1, &res, false) == 0);
            CHECK(is_finite_double(res.energy_before) && is_finite_double(res.energy_after));
            CHECK_MSG(res.energy_after <= res.energy_before + 1e-6,
                      "Syntergic step must reduce or preserve energy");
            if (iter > 0) {
                CHECK_MSG(res.energy_after <= prev_energy + 1e-6,
                          "Syntergic energy must drop monotonically across iterations");
            }
            prev_energy = res.energy_after;
        }
    }

    // 4. Radix-2 FFT Wiener flatness: pure tone < 0.15 vs white noise > 0.50.
    {
        constexpr uint32_t N = 256;
        std::vector<float> tone(N, 0.0f);
        std::vector<float> noise(N, 0.0f);
        XorShift64 rng(0xBEEFFACEULL);
        constexpr double kPi = 3.14159265358979323846;
        for (uint32_t i = 0; i < N; ++i) {
            tone[i]  = static_cast<float>(std::sin(2.0 * kPi * 16.0 * static_cast<double>(i) / static_cast<double>(N)));
            noise[i] = static_cast<float>(rng.next_signed());
        }

        double flat_tone = 1.0, flat_noise = 0.0;
        CHECK(cyber_llama::physics::wiener_spectral_flatness(tone.data(), N, &flat_tone, false) == 0);
        CHECK(cyber_llama::physics::wiener_spectral_flatness(noise.data(), N, &flat_noise, false) == 0);
        CHECK_MSG(is_finite_double(flat_tone) && flat_tone < 0.15,
                  "Pure tone Wiener flatness must be < 0.15");
        CHECK_MSG(is_finite_double(flat_noise) && flat_noise > 0.50,
                  "White noise Wiener flatness must be > 0.50");
    }
}

// ============================================================================
// Layer 2: cyber_llama::beyond_ar
// ============================================================================
void test_beyond_ar() {
    std::printf("[SECTION] cyber_llama::beyond_ar\n");

    // 1. PromptLookupDrafter n-gram match & miss.
    {
        cyber_llama::beyond_ar::PromptLookupDrafter::Config cfg;
        cfg.min_ngram = 3;
        cfg.max_ngram = 5;
        cfg.max_draft = 4;
        cyber_llama::beyond_ar::PromptLookupDrafter drafter(cfg);

        const llama_token ctx_hit[]  = {10, 20, 30, 40, 50, 60, 70, 20, 30, 40};
        const llama_token ctx_miss[] = {10, 20, 30, 40, 50, 99, 88, 77};

        llama_token draft_hit[8] = {};
        const int32_t n_hit = drafter.propose(ctx_hit, 10, draft_hit, 8);
        CHECK_MSG(n_hit >= 2, "PromptLookupDrafter must match repeated n-gram");
        if (n_hit >= 2) {
            CHECK(draft_hit[0] == 50);
            CHECK(draft_hit[1] == 60);
        }

        llama_token draft_miss[8] = {};
        const int32_t n_miss = drafter.propose(ctx_miss, 8, draft_miss, 8);
        CHECK_MSG(n_miss == 0, "PromptLookupDrafter must miss on unseen n-gram");
    }

    // 2. sample_basin_escape_v2: KL budget adherence, kl==0 identity, echo suppression,
    //    bridge lift, -inf preservation, NaN/null fail-closed rejection.
    {
        constexpr int32_t kVocab = 16;
        std::vector<float> base_logits(kVocab, 0.0f);
        base_logits[1]  = 6.0f;  // dominant prompt echo token
        base_logits[2]  = 5.5f;  // secondary prompt echo token
        base_logits[5]  = 0.5f;  // bridge token
        base_logits[6]  = 0.2f;  // bridge token
        base_logits[15] = -std::numeric_limits<float>::infinity(); // masked token

        const llama_token prompt_tokens[]  = {1, 2};
        const llama_token bridge_tokens[]  = {5, 6};
        const float       bridge_weights[] = {1.0f, 0.8f};

        // (a) kl_budget_nats == 0 -> exact identity invariance.
        {
            std::vector<float> logits = base_logits;
            double h_before = 0.0, h_after = 0.0, w_flat = 0.0, kl = 0.0;
            int32_t trapped = 0;
            int32_t rc = cyber_llama::beyond_ar::sample_basin_escape_v2(
                logits.data(), kVocab,
                prompt_tokens, 2,
                bridge_tokens, bridge_weights, 2,
                2.0, 1.5, 0.0,
                &h_before, &h_after, &w_flat, &kl, &trapped);
            CHECK(rc == 0);
            for (int32_t i = 0; i < kVocab; ++i) {
                if (std::isinf(base_logits[i]) && base_logits[i] < 0.0f) {
                    CHECK(std::isinf(logits[i]) && logits[i] < 0.0f);
                } else {
                    CHECK_MSG(std::abs(logits[i] - base_logits[i]) <= 1e-6f,
                              "kl_budget_nats==0 must preserve logits identically");
                }
            }
            CHECK(is_finite_double(kl) && kl <= 1e-6);
        }

        // (b) Positive KL budget -> echo suppression, bridge lift, KL <= budget + 1e-6, -inf preserved.
        {
            std::vector<float> logits = base_logits;
            const double budget = 0.25;
            double h_before = 0.0, h_after = 0.0, w_flat = 0.0, kl = 0.0;
            int32_t trapped = 0;
            int32_t rc = cyber_llama::beyond_ar::sample_basin_escape_v2(
                logits.data(), kVocab,
                prompt_tokens, 2,
                bridge_tokens, bridge_weights, 2,
                2.5, 1.5, budget,
                &h_before, &h_after, &w_flat, &kl, &trapped);
            CHECK(rc == 0);
            CHECK(is_finite_double(h_before) && is_finite_double(h_after));
            CHECK(is_finite_double(w_flat) && w_flat >= 0.0 && w_flat <= 1.0);
            CHECK_MSG(is_finite_double(kl) && kl >= 0.0 && kl <= budget + 1e-6,
                      "KL divergence must stay within kl_budget_nats + 1e-6");
            CHECK_MSG(logits[1] < base_logits[1], "Echo token 1 must be suppressed");
            CHECK_MSG(logits[5] > base_logits[5], "Bridge token 5 must be lifted");
            CHECK_MSG(std::isinf(logits[15]) && logits[15] < 0.0f, "-inf masked logit must stay -inf");
        }

        // (c) Fail-closed negative checks: null logits, negative budget, NaN logit.
        {
            double h0 = 0.0, h1 = 0.0, wf = 0.0, kl = 0.0;
            int32_t tr = 0;
            CHECK(cyber_llama::beyond_ar::sample_basin_escape_v2(
                      nullptr, kVocab, prompt_tokens, 2, bridge_tokens, bridge_weights, 2,
                      1.0, 1.0, 0.2, &h0, &h1, &wf, &kl, &tr) < 0);

            std::vector<float> logits = base_logits;
            CHECK(cyber_llama::beyond_ar::sample_basin_escape_v2(
                      logits.data(), kVocab, prompt_tokens, 2, bridge_tokens, bridge_weights, 2,
                      1.0, 1.0, -0.1, &h0, &h1, &wf, &kl, &tr) < 0);

            logits[3] = std::numeric_limits<float>::quiet_NaN();
            CHECK(cyber_llama::beyond_ar::sample_basin_escape_v2(
                      logits.data(), kVocab, prompt_tokens, 2, bridge_tokens, bridge_weights, 2,
                      1.0, 1.0, 0.2, &h0, &h1, &wf, &kl, &tr) < 0);
        }
    }

    // 3. sample_contrastive_mobilize: differential lift vs basin, KL budget adherence,
    //    anti-echo -inf masking, banning-all fail-closed -4, existing -inf preservation,
    //    and NaN / invalid-arg rejection.
    {
        constexpr int32_t kVocab = 16;
        std::vector<float> base_main(kVocab, 0.0f);
        std::vector<float> base_basin(kVocab, 0.0f);
        base_main[2]  = 6.0f;  // shared attractor peak
        base_main[5]  = 4.5f;  // plausible token favored by main over basin
        base_main[6]  = 4.5f;  // plausible token favored by basin over main
        base_main[15] = -std::numeric_limits<float>::infinity(); // pre-existing masked token

        base_basin[2]  = 6.0f;
        base_basin[5]  = 1.0f; // main - basin = +3.5 (should lift)
        base_basin[6]  = 5.5f; // main - basin = -1.0 (should suppress relative to token 5)
        base_basin[15] = -std::numeric_limits<float>::infinity();

        // (a) Differential lift vs basin + KL budget adherence + existing -inf preserved.
        {
            std::vector<float> logits = base_main;
            const double budget = 0.5;
            double kl = -1.0, entropy_after = -1.0;
            int32_t masked = -1;
            int32_t rc = cyber_llama::beyond_ar::sample_contrastive_mobilize(
                logits.data(), base_basin.data(), kVocab,
                nullptr, 0,
                1.5, 0.01, budget,
                &kl, &entropy_after, &masked);
            CHECK(rc == 0);
            CHECK(is_finite_double(kl) && kl >= 0.0 && kl <= budget + 1e-6);
            CHECK(is_finite_double(entropy_after) && entropy_after >= 0.0);
            CHECK(masked == 0);
            CHECK_MSG((logits[5] - base_main[5]) > (logits[6] - base_main[6]),
                      "Contrastive mobilization must lift main-favored token 5 over basin-favored token 6");
            CHECK_MSG(std::isinf(logits[15]) && logits[15] < 0.0f,
                      "Pre-existing -inf masked logit must stay -inf");
        }

        // (b) Anti-echo -inf masking on banned tokens + existing -inf preservation.
        {
            std::vector<float> logits = base_main;
            const llama_token banned[] = {2, 3};
            const double budget = 0.5;
            double kl = -1.0, entropy_after = -1.0;
            int32_t masked = 0;
            int32_t rc = cyber_llama::beyond_ar::sample_contrastive_mobilize(
                logits.data(), base_basin.data(), kVocab,
                banned, 2,
                1.5, 0.01, budget,
                &kl, &entropy_after, &masked);
            CHECK(rc == 0);
            CHECK(masked >= 1);
            CHECK_MSG(std::isinf(logits[2]) && logits[2] < 0.0f, "Banned token 2 must be masked to -inf");
            CHECK_MSG(std::isinf(logits[3]) && logits[3] < 0.0f, "Banned token 3 must be masked to -inf");
            CHECK_MSG(std::isinf(logits[15]) && logits[15] < 0.0f, "Pre-existing -inf token 15 must stay -inf");
            CHECK(is_finite_double(kl) && kl >= 0.0);
            CHECK(is_finite_double(entropy_after) && entropy_after >= 0.0);
        }

        // (c) Banning all tokens fails closed with -4.
        {
            std::vector<float> logits = {1.0f, 2.0f, 3.0f, 4.0f};
            std::vector<float> basin  = {1.0f, 1.0f, 1.0f, 1.0f};
            const llama_token all_banned[] = {0, 1, 2, 3};
            double kl = 0.0, entropy_after = 0.0;
            int32_t masked = 0;
            CHECK_MSG(cyber_llama::beyond_ar::sample_contrastive_mobilize(
                          logits.data(), basin.data(), 4,
                          all_banned, 4,
                          1.5, 0.01, 0.5,
                          &kl, &entropy_after, &masked) == -4,
                      "Banning all tokens must fail closed with -4");
        }

        // (d) NaN rejection and invalid-argument checks.
        {
            double kl = 0.0, entropy_after = 0.0;
            int32_t masked = 0;
            std::vector<float> logits = base_main;
            std::vector<float> basin  = base_basin;

            CHECK(cyber_llama::beyond_ar::sample_contrastive_mobilize(
                      nullptr, basin.data(), kVocab, nullptr, 0,
                      1.5, 0.01, 0.5, &kl, &entropy_after, &masked) < 0);
            CHECK(cyber_llama::beyond_ar::sample_contrastive_mobilize(
                      logits.data(), nullptr, kVocab, nullptr, 0,
                      1.5, 0.01, 0.5, &kl, &entropy_after, &masked) < 0);
            CHECK(cyber_llama::beyond_ar::sample_contrastive_mobilize(
                      logits.data(), basin.data(), kVocab, nullptr, 0,
                      1.5, 0.01, -0.1, &kl, &entropy_after, &masked) < 0);

            logits[1] = std::numeric_limits<float>::quiet_NaN();
            CHECK(cyber_llama::beyond_ar::sample_contrastive_mobilize(
                      logits.data(), basin.data(), kVocab, nullptr, 0,
                      1.5, 0.01, 0.5, &kl, &entropy_after, &masked) < 0);

            logits = base_main;
            basin[1] = std::numeric_limits<float>::quiet_NaN();
            CHECK(cyber_llama::beyond_ar::sample_contrastive_mobilize(
                      logits.data(), basin.data(), kVocab, nullptr, 0,
                      1.5, 0.01, 0.5, &kl, &entropy_after, &masked) < 0);
        }
    }
}

// ============================================================================
// Layer 0: cyber_llama::hpc
// ============================================================================
void test_hpc_profile() {
    std::printf("[SECTION] cyber_llama::hpc\n");

    const uint64_t model_weights = 1280ULL * 1024ULL * 1024ULL; // ~1.25 GiB (LFM2.5-1.2B-Q8_0)
    const uint64_t vram_total    = 8ULL * 1024ULL * 1024ULL * 1024ULL; // 8 GiB RX 6600
    const uint64_t vram_free     = 7ULL * 1024ULL * 1024ULL * 1024ULL; // 7 GiB free
    const cyber_llama::hpc::VulkanHpcProfile profile =
        cyber_llama::hpc::solve_vulkan_hpc_profile(
            model_weights, 8192, 4, vram_total, vram_free, 8, 2);

    CHECK_MSG(profile.n_threads_decode == 4,  "2700X dual-CCX decode threads must be 4");
    CHECK_MSG(profile.n_threads_prefill == 8, "2700X physical-core prefill threads must be 8");
    CHECK_MSG(profile.kv_unified == true,     "kv_unified must be true for zero-copy Zone-A fork");
    CHECK_MSG(profile.use_q8_kv == true,      "RX 6600 profile must enable Q8_0 KV");
    CHECK_MSG(profile.use_flash_attn == true, "RX 6600 profile must enable Flash Attention");
    CHECK_MSG(profile.env_recommendations.find("GGML_VK_VISIBLE_DEVICES=0") != std::string::npos,
              "env_recommendations must include GGML_VK_VISIBLE_DEVICES=0");
}

// ============================================================================
// Layer 4: C ABI v7 dlopen symbol + fail-closed negative checks
// ============================================================================
void test_abi_v7_dlopen(const std::string & explicit_lib_path) {
    std::printf("[SECTION] C ABI v7 (dlopen)\n");

    const std::string lib_path = explicit_lib_path.empty()
        ? std::string("build/bin/libllama.so")
        : explicit_lib_path;

    void * handle = dlopen(lib_path.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!handle) {
        if (!explicit_lib_path.empty()) {
            CHECK_MSG(false, std::string("dlopen failed for explicit --lib ") + lib_path + ": " + dlerror());
        } else {
            std::printf("  [SKIP] %s not found (%s); pass --lib <path> once ABI v7 is built.\n",
                        lib_path.c_str(), dlerror());
        }
        return;
    }

    using AbiVerFn = int32_t (*)(void);
    auto abi_ver_fn = reinterpret_cast<AbiVerFn>(dlsym(handle, "cyber_llama_ext_abi_version"));
    if (!abi_ver_fn) {
        CHECK_MSG(false, "missing symbol cyber_llama_ext_abi_version");
        dlclose(handle);
        return;
    }

    const int32_t abi_ver = abi_ver_fn();
    if (abi_ver < 7 && explicit_lib_path.empty()) {
        std::printf("  [SKIP] %s reports ABI v%d (waiting for ABI v7+ rebuild).\n",
                    lib_path.c_str(), abi_ver);
        dlclose(handle);
        return;
    }
    // v7 is the locked baseline; v8 and later are additive, so a v8 library
    // must still satisfy every v7 contract checked below.
    CHECK_MSG(abi_ver >= 7, "cyber_llama_ext_abi_version() must be >= 7");

    // Verify all 32 locked ABI v7 symbols resolve.
    const char * kAllSymbols[32] = {
        // v1 (5)
        "cyber_llama_ext_abi_version",
        "cyber_llama_probe_vulkan_vram",
        "cyber_llama_eval_soft_prefix_gpu",
        "cyber_llama_apply_latent_perturbation",
        "cyber_llama_spectral_entropy_logits",
        // v2 (5)
        "cyber_llama_kv_compress_snapshot",
        "cyber_llama_kv_restore_snapshot",
        "cyber_llama_kv_health_telemetry",
        "cyber_llama_sample_basin_escape",
        "cyber_llama_configure_fast_vulkan_params",
        // v3 (3)
        "cyber_llama_probe_cpu_ccx_topology",
        "cyber_llama_apply_ccx_thread_pinning",
        "cyber_llama_configure_hpc_context",
        // v4 (3)
        "cyber_llama_configure_parallel_hpc",
        "cyber_llama_fork_shared_prefix",
        "cyber_llama_batched_parallel_decode",
        // v5 (7)
        "cyber_llama_kv_compress_ckv2",
        "cyber_llama_kv_restore_ckv2",
        "cyber_llama_speculative_verify_step",
        "cyber_llama_parallel_tree_search",
        "cyber_llama_latent_think_loop",
        "cyber_llama_wilson_plaquette_score",
        "cyber_llama_sample_basin_escape_v2",
        // v6 (3)
        "cyber_llama_sample_contrastive_mobilize",
        "cyber_llama_adaptive_speculative_step",
        "cyber_llama_apply_orthogonal_cvec",
        // v7 (6)
        "cyber_llama_set_loop_config",
        "cyber_llama_get_loop_telemetry",
        "cyber_llama_decide_adaptive_depth",
        "cyber_llama_sample_loop_contrast",
        "cyber_llama_compute_vram_parallel_cap",
        "cyber_llama_check_sleep_window"
    };

    for (const char * sym : kAllSymbols) {
        void * p = dlsym(handle, sym);
        CHECK_MSG(p != nullptr, std::string("missing ABI v7 symbol: ") + sym);
    }

    // Fail-closed null/invalid-arg checks on all 7 v5 functions.
    using KvCompressCkv2Fn = int32_t (*)(
        struct llama_context *, llama_seq_id, uint8_t *, size_t,
        size_t *, size_t *, double *, uint32_t *);
    using KvRestoreCkv2Fn = int32_t (*)(
        struct llama_context *, llama_seq_id, const uint8_t *, size_t);
    using SpecVerifyFn = int32_t (*)(
        struct llama_context *, llama_seq_id, llama_pos,
        const llama_token *, int32_t, llama_token *, int32_t *, llama_token *);
    using TreeSearchFn = int32_t (*)(
        struct llama_context *, llama_seq_id, llama_pos,
        const llama_token *, int32_t, int32_t,
        int32_t *, double *, llama_token *, int32_t *);
    using LatentThinkFn = int32_t (*)(
        struct llama_context *, const float *, size_t,
        int32_t, int32_t, int32_t, int32_t, double, double *, int32_t *);
    using WilsonFn = int32_t (*)(
        const float *, const float *, const float *, const float *,
        int32_t, double *, double *);
    using BasinV2Fn = int32_t (*)(
        float *, int32_t, const llama_token *, int32_t,
        const llama_token *, const float *, int32_t,
        double, double, double,
        double *, double *, double *, double *, int32_t *);

    if (auto fn = reinterpret_cast<KvCompressCkv2Fn>(dlsym(handle, "cyber_llama_kv_compress_ckv2"))) {
        size_t c = 0, r = 0; double ratio = 0.0; uint32_t flags = 0;
        CHECK(fn(nullptr, 0, nullptr, 0, &c, &r, &ratio, &flags) < 0);
        CHECK(fn(nullptr, 0, nullptr, 64, &c, &r, &ratio, &flags) < 0);
    }
    if (auto fn = reinterpret_cast<KvRestoreCkv2Fn>(dlsym(handle, "cyber_llama_kv_restore_ckv2"))) {
        const uint8_t dummy[8] = {};
        CHECK(fn(nullptr, 0, dummy, sizeof(dummy)) < 0);
        CHECK(fn(nullptr, 0, nullptr, 0) < 0);
    }
    if (auto fn = reinterpret_cast<SpecVerifyFn>(dlsym(handle, "cyber_llama_speculative_verify_step"))) {
        llama_token draft[2] = {1, 2}, acc[2] = {}, bonus = 0;
        int32_t n_acc = 0;
        CHECK(fn(nullptr, 0, 0, draft, 2, acc, &n_acc, &bonus) < 0);
        CHECK(fn(nullptr, 0, 0, nullptr, 0, acc, &n_acc, &bonus) < 0);
    }
    if (auto fn = reinterpret_cast<TreeSearchFn>(dlsym(handle, "cyber_llama_parallel_tree_search"))) {
        llama_token roots[2] = {1, 2}, best_toks[4] = {};
        double scores[2] = {};
        int32_t best = 0, n_best = 0;
        CHECK(fn(nullptr, 0, 0, roots, 2, 2, &best, scores, best_toks, &n_best) < 0);
        CHECK(fn(nullptr, 0, 0, nullptr, 0, 0, &best, scores, best_toks, &n_best) < 0);
    }
    if (auto fn = reinterpret_cast<LatentThinkFn>(dlsym(handle, "cyber_llama_latent_think_loop"))) {
        const float delta[4] = {0.1f, 0.2f, 0.3f, 0.4f};
        double rho = 0.0;
        int32_t steps = 0;
        CHECK(fn(nullptr, delta, 4, 4, 0, 1, 3, 0.5, &rho, &steps) < 0);
        CHECK(fn(nullptr, nullptr, 0, 0, 0, 0, 0, 0.0, &rho, &steps) < 0);
    }
    if (auto fn = reinterpret_cast<WilsonFn>(dlsym(handle, "cyber_llama_wilson_plaquette_score"))) {
        const float q_id[4] = {1.0f, 0.0f, 0.0f, 0.0f};
        double tr = 0.0, def = 0.0;
        CHECK(fn(nullptr, q_id, q_id, q_id, 4, &tr, &def) < 0);
        CHECK(fn(q_id, q_id, q_id, q_id, 7, &tr, &def) < 0); // invalid n_edges
        CHECK(fn(q_id, q_id, q_id, q_id, 4, nullptr, nullptr) < 0);
    }
    if (auto fn = reinterpret_cast<BasinV2Fn>(dlsym(handle, "cyber_llama_sample_basin_escape_v2"))) {
        float logits[4] = {1.0f, 2.0f, 3.0f, 4.0f};
        double h0 = 0.0, h1 = 0.0, wf = 0.0, kl = 0.0;
        int32_t trapped = 0;
        CHECK(fn(nullptr, 4, nullptr, 0, nullptr, nullptr, 0, 1.0, 1.0, 0.2, &h0, &h1, &wf, &kl, &trapped) < 0);
        CHECK(fn(logits, 0, nullptr, 0, nullptr, nullptr, 0, 1.0, 1.0, 0.2, &h0, &h1, &wf, &kl, &trapped) < 0);
        CHECK(fn(logits, 4, nullptr, 0, nullptr, nullptr, 0, 1.0, 1.0, -0.5, &h0, &h1, &wf, &kl, &trapped) < 0);
    }

    // Fail-closed null/invalid-arg checks on all 3 v6 functions.
    using ContrastiveMobilizeFn = int32_t (*)(
        float *, const float *, int32_t, const llama_token *, int32_t,
        double, double, double, double *, double *, int32_t *);
    using AdaptiveSpecStepFn = int32_t (*)(
        struct llama_context *, llama_seq_id, llama_pos,
        const llama_token *, int32_t, int32_t, int32_t *,
        llama_token *, int32_t *, int32_t *, int32_t *);
    using ApplyOrthoCvecFn = int32_t (*)(
        struct llama_context *, const float *, const float *, size_t,
        int32_t, int32_t, int32_t, double, double *, double *);

    if (auto fn = reinterpret_cast<ContrastiveMobilizeFn>(dlsym(handle, "cyber_llama_sample_contrastive_mobilize"))) {
        float logits_main[4] = {1.0f, 2.0f, 3.0f, 4.0f};
        const float logits_basin[4] = {1.0f, 1.0f, 1.0f, 1.0f};
        const llama_token all_banned[4] = {0, 1, 2, 3};
        double kl = 0.0, entropy_after = 0.0;
        int32_t masked = 0;
        CHECK(fn(nullptr, logits_basin, 4, nullptr, 0, 1.5, 0.01, 0.5, &kl, &entropy_after, &masked) < 0);
        CHECK(fn(logits_main, nullptr, 4, nullptr, 0, 1.5, 0.01, 0.5, &kl, &entropy_after, &masked) < 0);
        CHECK(fn(logits_main, logits_basin, 0, nullptr, 0, 1.5, 0.01, 0.5, &kl, &entropy_after, &masked) < 0);
        CHECK(fn(logits_main, logits_basin, 4, nullptr, 0, 1.5, 0.01, -0.5, &kl, &entropy_after, &masked) < 0);
        CHECK(fn(logits_main, logits_basin, 4, all_banned, 4, 1.5, 0.01, 0.5, &kl, &entropy_after, &masked) == -4);
    }
    if (auto fn = reinterpret_cast<AdaptiveSpecStepFn>(dlsym(handle, "cyber_llama_adaptive_speculative_step"))) {
        const llama_token history[2] = {1, 2};
        llama_token out_tokens[4] = {};
        int32_t adaptive_k = 2, n_emitted = 0, n_drafted = 0, n_accepted = 0;
        CHECK(fn(nullptr, 0, 0, history, 2, 4, &adaptive_k, out_tokens, &n_emitted, &n_drafted, &n_accepted) < 0);
        CHECK(fn(nullptr, 0, 0, nullptr, 0, 0, &adaptive_k, out_tokens, &n_emitted, &n_drafted, &n_accepted) < 0);
    }
    if (auto fn = reinterpret_cast<ApplyOrthoCvecFn>(dlsym(handle, "cyber_llama_apply_orthogonal_cvec"))) {
        const float specialist[4] = {0.1f, 0.2f, 0.3f, 0.4f};
        const float base_hidden[4] = {0.4f, 0.3f, 0.2f, 0.1f};
        double ortho_cosine = 0.0, applied_norm = 0.0;
        CHECK(fn(nullptr, specialist, base_hidden, 4, 4, 0, 1, 0.15, &ortho_cosine, &applied_norm) < 0);
        CHECK(fn(nullptr, nullptr, nullptr, 0, 0, 0, 0, 0.0, &ortho_cosine, &applied_norm) < 0);
    }

    // Fail-closed + differential checks on all 6 v7 functions.
    using SetLoopCfgFn = int32_t (*)(
        struct llama_context *, int32_t, int32_t, int32_t, int32_t, float, float, int32_t, int32_t);
    using GetLoopTelFn = int32_t (*)(
        struct llama_context *, int32_t *, int32_t *, int32_t *, int32_t *, int32_t *, uint64_t *);
    using DecideDepthFn = int32_t (*)(double, double, double, int32_t, int32_t, int32_t *);
    using LoopContrastFn = int32_t (*)(
        const float *, const float *, int32_t, double, double, double,
        float *, double *, double *, int32_t *);
    using VramCapFn = int32_t (*)(uint64_t, uint64_t, uint32_t, uint64_t, uint32_t, uint32_t *);
    using SleepWindowFn = int32_t (*)(int32_t, int32_t, int32_t, int32_t *, int32_t *, char *, size_t);

    if (auto fn = reinterpret_cast<SetLoopCfgFn>(dlsym(handle, "cyber_llama_set_loop_config"))) {
        CHECK(fn(nullptr, 1, 2, -1, -1, 0.35f, 0.65f, 1, 1) < 0);
    }
    if (auto fn = reinterpret_cast<GetLoopTelFn>(dlsym(handle, "cyber_llama_get_loop_telemetry"))) {
        int32_t m = 0, n = 0, s = 0, e = 0, sup = 0;
        uint64_t passes = 0;
        CHECK(fn(nullptr, &m, &n, &s, &e, &sup, &passes) < 0);
    }
    if (auto fn = reinterpret_cast<DecideDepthFn>(dlsym(handle, "cyber_llama_decide_adaptive_depth"))) {
        int32_t out_easy = 0, out_hard = 0, out_nan = 0;
        CHECK(fn(0.5, 0.1, 0.8, 1, 4, nullptr) < 0);
        CHECK(fn(0.2, 0.1, 0.9, 1, 4, &out_easy) == 0 && out_easy == 1);
        CHECK(fn(3.2, 0.8, 0.05, 1, 4, &out_hard) == 0 && out_hard > out_easy);
        CHECK(fn(std::numeric_limits<double>::quiet_NaN(), 0.5, 0.1, 2, 5, &out_nan) == 0 && out_nan == 2);
    }
    if (auto fn = reinterpret_cast<LoopContrastFn>(dlsym(handle, "cyber_llama_sample_loop_contrast"))) {
        const float deep[4] = {4.0f, 3.0f, 1.0f, -std::numeric_limits<float>::infinity()};
        const float shallow[4] = {2.0f, 4.0f, 1.0f, 0.0f};
        float out[4] = {};
        double kl = -1.0, ent = -1.0;
        int32_t changed = 0;
        CHECK(fn(nullptr, shallow, 4, 0.5, 0.05, 0.3, out, &kl, &ent, &changed) < 0);
        CHECK(fn(deep, shallow, 4, 0.5, 0.05, 0.3, out, &kl, &ent, &changed) == 0);
        CHECK(is_finite_double(kl) && kl >= 0.0 && kl <= 0.3 + 1e-6);
        CHECK(is_finite_double(ent) && ent >= 0.0);
        CHECK(std::isinf(out[3]) && out[3] < 0.0f);
    }
    if (auto fn = reinterpret_cast<VramCapFn>(dlsym(handle, "cyber_llama_compute_vram_parallel_cap"))) {
        uint32_t cap_hi = 0, cap_lo = 0;
        const uint64_t w = 1280ULL * 1024ULL * 1024ULL;
        CHECK(fn(w, 7ULL * 1024ULL * 1024ULL * 1024ULL, 8192u, 512ULL, 8u, nullptr) < 0);
        CHECK(fn(w, 7ULL * 1024ULL * 1024ULL * 1024ULL, 0u, 512ULL, 8u, &cap_hi) < 0);
        CHECK(fn(w, 7ULL * 1024ULL * 1024ULL * 1024ULL, 8192u, 512ULL, 8u, &cap_hi) == 0 && cap_hi >= 4u);
        CHECK(fn(w, 1024ULL * 1024ULL * 1024ULL, 8192u, 512ULL, 8u, &cap_lo) == 0 && cap_lo == 0u);
    }
    if (auto fn = reinterpret_cast<SleepWindowFn>(dlsym(handle, "cyber_llama_check_sleep_window"))) {
        const char * old_hr = std::getenv("CYBER_LLAMA_TEST_HOUR");
        const bool had_hr = old_hr != nullptr;
        const std::string saved_hr = had_hr ? old_hr : "";
        const char * old_allow = std::getenv("CYBER_LLAMA_ALLOW_SLEEP_WINDOW");
        const bool had_allow = old_allow != nullptr;
        const std::string saved_allow = had_allow ? old_allow : "";
        const char * old_dev = std::getenv("CYBER_LLAMA_DEV_MODE");
        const bool had_dev = old_dev != nullptr;
        const std::string saved_dev = had_dev ? old_dev : "";
        const char * old_dev_file = std::getenv("CYBER_LLAMA_DEV_MODE_FILE");
        const bool had_dev_file = old_dev_file != nullptr;
        const std::string saved_dev_file = had_dev_file ? old_dev_file : "";

        unsetenv("CYBER_LLAMA_DEV_MODE");
        setenv("CYBER_LLAMA_DEV_MODE_FILE", "/tmp/opencode/cyber_llama_suite_dev_mode_absent", 1);
        unsetenv("CYBER_LLAMA_ALLOW_SLEEP_WINDOW");
        int32_t hr = -1, in_win = 0;
        char reason[128] = {};

        setenv("CYBER_LLAMA_TEST_HOUR", "22", 1);
        CHECK(fn(-1, -1, 0, &hr, &in_win, reason, sizeof(reason)) == -7);
        CHECK(hr == 22 && in_win == 1 && std::strcmp(reason, "NODATA:local-model-forbidden-quiet-hours") == 0);
        CHECK(fn(-1, -1, 1, &hr, &in_win, reason, sizeof(reason)) == 0);
        CHECK(hr == 22 && in_win == 1 && std::strcmp(reason, "OK:sleep-window-override") == 0);

        // Quiet-hours dev-mode toggle (env) admits with distinct OK:dev-mode reason.
        setenv("CYBER_LLAMA_DEV_MODE", "1", 1);
        CHECK(fn(-1, -1, 0, &hr, &in_win, reason, sizeof(reason)) == 0);
        CHECK(hr == 22 && in_win == 1 && std::strcmp(reason, "OK:dev-mode") == 0);
        setenv("CYBER_LLAMA_DEV_MODE", "0", 1);
        CHECK(fn(-1, -1, 0, &hr, &in_win, reason, sizeof(reason)) == -7);
        CHECK(hr == 22 && in_win == 1 && std::strcmp(reason, "NODATA:local-model-forbidden-quiet-hours") == 0);
        unsetenv("CYBER_LLAMA_DEV_MODE");

        setenv("CYBER_LLAMA_TEST_HOUR", "14", 1);
        CHECK(fn(-1, -1, 0, &hr, &in_win, reason, sizeof(reason)) == 0);
        CHECK(hr == 14 && in_win == 0 && std::strcmp(reason, "OK") == 0);

        CHECK(fn(24, 9, 0, &hr, &in_win, reason, sizeof(reason)) < 0);

        if (had_hr) { setenv("CYBER_LLAMA_TEST_HOUR", saved_hr.c_str(), 1); } else { unsetenv("CYBER_LLAMA_TEST_HOUR"); }
        if (had_allow) { setenv("CYBER_LLAMA_ALLOW_SLEEP_WINDOW", saved_allow.c_str(), 1); } else { unsetenv("CYBER_LLAMA_ALLOW_SLEEP_WINDOW"); }
        if (had_dev) { setenv("CYBER_LLAMA_DEV_MODE", saved_dev.c_str(), 1); } else { unsetenv("CYBER_LLAMA_DEV_MODE"); }
        if (had_dev_file) { setenv("CYBER_LLAMA_DEV_MODE_FILE", saved_dev_file.c_str(), 1); } else { unsetenv("CYBER_LLAMA_DEV_MODE_FILE"); }
    }

    dlclose(handle);
}

} // namespace

int main(int argc, char ** argv) {
    std::string lib_path;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--lib") == 0 && i + 1 < argc) {
            lib_path = argv[++i];
        } else if (std::strcmp(argv[i], "--help") == 0) {
            std::printf("Usage: %s [--lib <path/to/libllama.so>]\n", argv[0]);
            return 0;
        }
    }

    test_kv_engine();
    test_native_physics();
    test_beyond_ar();
    test_hpc_profile();
    test_abi_v7_dlopen(lib_path);

    std::printf("\nSUMMARY: %d passed, %d failed\n", g_tr.passed, g_tr.failed);
    return g_tr.failed == 0 ? 0 : 1;
}
