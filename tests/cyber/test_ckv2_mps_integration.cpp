// SPDX-License-Identifier: MIT
// Provenance-Declaration: cyber-llama fork addition (commit 128a487c7, module ckv2_mps_integration; rights MIT-llama-fork; base LICENSE MIT, NOTICE.cyber.md).
// Origin: external-paper-method.
// Clean-room: authored for cyber-llama from published algorithms, standard mathematics, public specifications and concept-level design notes; no third-party or sibling-repository code copied (NOTICE.cyber.md section 2).
// Provenance note: author declaration observed on disk; not an independent legal attestation.
// Integration test: CKV2 default + opt-in MPS/TT-SVD KV codec policy seam
// and MultiTurnKvRing production-facing push/spill/restore paths.
//
// Standalone C++17 test with zero external framework dependencies.

#include "cyber_llama/kv_engine.hpp"
#include "cyber_llama/long_horizon_kv.hpp"
#include "cyber_llama/mps_kv.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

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

using cyber_llama::horizon::KvCodecBlockStats;
using cyber_llama::horizon::KvCodecPolicy;
using cyber_llama::horizon::KvCodecPolicyConfig;
using cyber_llama::horizon::KvCodecStatus;
using cyber_llama::horizon::MultiTurnKvRing;
using cyber_llama::horizon::MultiTurnKvStats;
using cyber_llama::horizon::TurnEntry;
using cyber_llama::mps::MpsKvConfig;

void store_le_f32(uint8_t * p, float f) {
    uint32_t bits = 0;
    std::memcpy(&bits, &f, sizeof(bits));
    p[0] = static_cast<uint8_t>(bits & 0xFFu);
    p[1] = static_cast<uint8_t>((bits >> 8) & 0xFFu);
    p[2] = static_cast<uint8_t>((bits >> 16) & 0xFFu);
    p[3] = static_cast<uint8_t>((bits >> 24) & 0xFFu);
}

float load_le_f32(const uint8_t * p) {
    const uint32_t bits = static_cast<uint32_t>(p[0])
                        | (static_cast<uint32_t>(p[1]) << 8)
                        | (static_cast<uint32_t>(p[2]) << 16)
                        | (static_cast<uint32_t>(p[3]) << 24);
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

std::vector<uint8_t> floats_to_le_bytes(const std::vector<float> & block) {
    std::vector<uint8_t> out(block.size() * sizeof(float));
    for (size_t i = 0; i < block.size(); ++i) {
        store_le_f32(out.data() + i * 4u, block[i]);
    }
    return out;
}

// Deterministic low-rank float KV block (same family as test_long_horizon_kv,
// parameterized per turn so each turn has a distinct payload).
std::vector<float> make_low_rank_kv_block(uint32_t tokens, uint32_t dim, uint32_t tag) {
    const double weights[4] = { 1.0, 0.5, 0.25, 0.125 };
    const double phase_t = 0.31 + 0.07 * static_cast<double>(tag % 7u);
    const double phase_d = 0.17 + 0.05 * static_cast<double>(tag % 5u);
    std::vector<float> block(static_cast<size_t>(tokens) * dim, 0.0f);
    for (uint32_t t = 0; t < tokens; ++t) {
        for (uint32_t d = 0; d < dim; ++d) {
            double v = 0.0;
            for (uint32_t r = 0; r < 4u; ++r) {
                v += weights[r]
                     * std::cos(static_cast<double>(t + 1u)
                                * static_cast<double>(r + 1u) * phase_t)
                     * std::sin(static_cast<double>(d + 1u)
                                * static_cast<double>(r + 1u) * phase_d + 0.2 * r);
            }
            block[static_cast<size_t>(t) * dim + d] = static_cast<float>(v);
        }
    }
    return block;
}

// Deterministic high-entropy float block for lossless-fallback controls.
std::vector<float> make_entropy_kv_block(uint32_t tokens, uint32_t dim, uint32_t tag) {
    uint64_t x = 0x9E3779B97F4A7C15ULL ^ (static_cast<uint64_t>(tag) * 0xD1B54A32D192ED03ULL);
    std::vector<float> block(static_cast<size_t>(tokens) * dim);
    for (float & v : block) {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        v = static_cast<float>((x % 20001u) - 10000u) / 10000.0f;
    }
    return block;
}

// Structured Q8_0-like raw KV blob for default CKV2 ring checks.
std::vector<uint8_t> make_structured_kv_blob(uint32_t turn_id, size_t n_blocks) {
    constexpr size_t kBlockBytes = 34;
    std::vector<uint8_t> buf(n_blocks * kBlockBytes, 0u);
    uint64_t h = 0x51A7C0DEULL ^ (static_cast<uint64_t>(turn_id) * 0x9E3779B97F4A7C15ULL);
    for (size_t b = 0; b < n_blocks; ++b) {
        uint8_t * p = buf.data() + b * kBlockBytes;
        const uint16_t scale = static_cast<uint16_t>(
                0x3800u + ((turn_id + static_cast<uint32_t>(b)) % 8u) * 0x0010u);
        p[0] = static_cast<uint8_t>(scale & 0xFFu);
        p[1] = static_cast<uint8_t>((scale >> 8) & 0xFFu);
        const int base = static_cast<int>((turn_id * 5u + b * 3u) % 21u) - 10;
        for (size_t i = 0; i < 32u; ++i) {
            if (((b + i) % 6u) == 0u) {
                p[2u + i] = 0u;
            } else {
                h ^= h << 13;
                h ^= h >> 7;
                h ^= h << 17;
                const int jitter = static_cast<int>(h % 3u) - 1;
                p[2u + i] = static_cast<uint8_t>(static_cast<int8_t>(base + jitter));
            }
        }
    }
    return buf;
}

double rel_frob_error(const std::vector<uint8_t> & a, const std::vector<uint8_t> & b) {
    if (a.size() != b.size() || (a.size() % 4u) != 0u) {
        return std::numeric_limits<double>::infinity();
    }
    double num = 0.0;
    double den = 0.0;
    for (size_t i = 0; i < a.size() / 4u; ++i) {
        const double av = static_cast<double>(load_le_f32(a.data() + i * 4u));
        const double bv = static_cast<double>(load_le_f32(b.data() + i * 4u));
        if (!std::isfinite(av) || !std::isfinite(bv)) {
            return std::numeric_limits<double>::infinity();
        }
        const double d = av - bv;
        num += d * d;
        den += av * av;
    }
    return std::sqrt(num) / std::max(std::sqrt(den), 1e-30);
}

KvCodecPolicyConfig make_mps_policy(uint32_t max_rank, double max_rel_error,
                                    uint32_t power_iters) {
    KvCodecPolicyConfig cfg;
    cfg.codec = KvCodecPolicy::MpsLowRank;
    cfg.mps.max_rank = max_rank;
    cfg.mps.max_rel_error = max_rel_error;
    cfg.mps.power_iters = power_iters;
    cfg.mps.seed = 0xCAFEBABE12345678ULL;
    cfg.mps.lossless_fallback = false;
    cfg.min_compression_ratio = 1.05;
    cfg.fallback_to_ckv2 = false;
    cfg.min_tokens = 1;
    cfg.min_dim = 1;
    return cfg;
}

void test_status_strings_and_policy_validation() {
    std::printf("[SECTION] status_strings_and_policy_validation\n");

    CHECK(std::strcmp(cyber_llama::horizon::kv_codec_status_reason(KvCodecStatus::Ok), "OK") == 0);
    CHECK(std::strcmp(cyber_llama::horizon::kv_codec_status_reason(KvCodecStatus::UnsupportedConfig),
                      "NODATA:unsupported-config") == 0);
    CHECK(std::strcmp(cyber_llama::horizon::kv_codec_status_reason(KvCodecStatus::InsufficientSamples),
                      "NODATA:insufficient-samples") == 0);
    CHECK(std::strcmp(cyber_llama::horizon::kv_codec_status_reason(KvCodecStatus::ErrorBoundNotMet),
                      "NODATA:mps-error-bound-not-met") == 0);
    CHECK(std::strcmp(cyber_llama::horizon::kv_codec_status_reason(KvCodecStatus::RatioNotImproved),
                      "NODATA:mps-ratio-not-improved") == 0);
    CHECK(std::strcmp(cyber_llama::horizon::kv_codec_status_reason(KvCodecStatus::MissingTurn),
                      "NODATA:missing-turn") == 0);
    CHECK(std::strcmp(cyber_llama::horizon::kv_codec_status_reason(KvCodecStatus::MalformedWire),
                      "NODATA:malformed-wire") == 0);
    CHECK(std::strcmp(cyber_llama::horizon::kv_codec_status_reason(KvCodecStatus::TamperDetected),
                      "NODATA:tamper-detected") == 0);

    CHECK(std::strcmp(cyber_llama::horizon::kv_codec_policy_name(KvCodecPolicy::Ckv2Lossless),
                      "ckv2-lossless") == 0);
    CHECK(std::strcmp(cyber_llama::horizon::kv_codec_policy_name(KvCodecPolicy::MpsLowRank),
                      "mps-lowrank") == 0);

    KvCodecPolicyConfig def;
    CHECK(def.codec == KvCodecPolicy::Ckv2Lossless);
    CHECK(cyber_llama::horizon::validate_kv_codec_policy(def) == KvCodecStatus::Ok);

    // Invalid MPS config is only rejected when MPS policy is active (default
    // CKV2 behavior stays unchanged even if unused MPS fields are nonsense).
    KvCodecPolicyConfig bad_mps = make_mps_policy(0u, 0.05, 16u);
    CHECK(cyber_llama::horizon::validate_kv_codec_policy(bad_mps) ==
          KvCodecStatus::UnsupportedConfig);
    KvCodecPolicyConfig ckv2_with_unused = def;
    ckv2_with_unused.mps.max_rank = 0u;
    CHECK(cyber_llama::horizon::validate_kv_codec_policy(ckv2_with_unused) ==
          KvCodecStatus::Ok);

    KvCodecPolicyConfig bad_codec = def;
    bad_codec.codec = static_cast<KvCodecPolicy>(99);
    CHECK(cyber_llama::horizon::validate_kv_codec_policy(bad_codec) ==
          KvCodecStatus::UnsupportedConfig);

    KvCodecPolicyConfig bad_ratio = make_mps_policy(4u, 0.05, 32u);
    bad_ratio.min_compression_ratio = 0.5;
    CHECK(cyber_llama::horizon::validate_kv_codec_policy(bad_ratio) ==
          KvCodecStatus::UnsupportedConfig);
    bad_ratio = make_mps_policy(4u, 0.05, 32u);
    bad_ratio.min_compression_ratio = std::numeric_limits<double>::quiet_NaN();
    CHECK(cyber_llama::horizon::validate_kv_codec_policy(bad_ratio) ==
          KvCodecStatus::UnsupportedConfig);

    KvCodecPolicyConfig bad_samples = make_mps_policy(4u, 0.05, 32u);
    bad_samples.min_tokens = 0u;
    CHECK(cyber_llama::horizon::validate_kv_codec_policy(bad_samples) ==
          KvCodecStatus::UnsupportedConfig);
    bad_samples = make_mps_policy(4u, 0.05, 32u);
    bad_samples.min_dim = 0u;
    CHECK(cyber_llama::horizon::validate_kv_codec_policy(bad_samples) ==
          KvCodecStatus::UnsupportedConfig);
}

void test_default_ckv2_policy_unchanged() {
    std::printf("[SECTION] default_ckv2_policy_unchanged (multi-turn hash identity)\n");

    MultiTurnKvRing ring;
    CHECK(ring.configure_codec_policy(KvCodecPolicyConfig{}) < 0); // uninitialized
    CHECK(ring.last_codec_status() == KvCodecStatus::InvalidArgument);

    CHECK(ring.init(16u, 48u) == 0);
    CHECK(ring.codec_policy().codec == KvCodecPolicy::Ckv2Lossless);
    CHECK(ring.last_codec_status() == KvCodecStatus::Ok);

    std::vector<std::vector<uint8_t>> blobs(4);
    std::vector<std::vector<uint8_t>> expected_wire(4);
    for (uint32_t t = 0; t < 4u; ++t) {
        blobs[t] = make_structured_kv_blob(t, 64u);
        CHECK(cyber_llama::kv::ckv2_compress_bytes(
                      blobs[t].data(), blobs[t].size(), expected_wire[t]) == 0);
        CHECK(ring.push_turn_kv(t, 16u, t == 1u, blobs[t]) == KvCodecStatus::Ok);
        CHECK(ring.find_turn(t) != nullptr);
        CHECK(ring.find_turn(t)->raw_sha256 ==
              cyber_llama::kv::sha256_hex(blobs[t].data(), blobs[t].size()));
    }

    std::vector<uint32_t> spilled;
    CHECK(ring.spill_cold_with_status(spilled) == KvCodecStatus::Ok);
    CHECK(spilled.size() == 2u);
    // Turn 1 is pinned, so FIFO spills unpinned turns 0 and 2.
    CHECK(spilled.size() == 2u && spilled[0] == 0u && spilled[1] == 2u);

    // Spilled wire bytes must be byte-identical to the pre-policy CKV2 codec.
    for (uint32_t id : spilled) {
        const TurnEntry * e = ring.find_turn(id);
        CHECK(e != nullptr);
        if (e) {
            CHECK(e->is_cold);
            CHECK(e->cold_codec == KvCodecPolicy::Ckv2Lossless);
            CHECK(e->cold_lossless);
            CHECK(e->cold_ckv2 == expected_wire[id]);
            CHECK(e->cold_raw_bytes == blobs[id].size());
        }
    }

    // Multi-turn push/restore hash identity for all 4 turns (hot + cold).
    for (uint32_t t = 0; t < 4u; ++t) {
        std::vector<uint8_t> restored;
        CHECK(ring.restore_turn_status(t, restored) == KvCodecStatus::Ok);
        CHECK(restored == blobs[t]);
    }

    const MultiTurnKvStats st = ring.stats();
    CHECK(st.codec_policy == KvCodecPolicy::Ckv2Lossless);
    CHECK(st.last_codec_status == KvCodecStatus::Ok);
    CHECK(st.mps_turns == 0u);
    CHECK(st.cold_turns == 2u);
    CHECK(st.cold_raw_bytes == blobs[0].size() + blobs[2].size());
    CHECK(st.cold_bytes < st.cold_raw_bytes);
    CHECK(st.cold_ratio > 1.0);

    // Missing turn is a typed NODATA, and legacy negative return is preserved.
    std::vector<uint8_t> missing;
    CHECK(ring.restore_turn(9999u, missing) < 0);
    CHECK(ring.last_codec_status() == KvCodecStatus::MissingTurn);
    CHECK(std::strcmp(ring.last_codec_reason(), "NODATA:missing-turn") == 0);
    CHECK(ring.restore_turn_status(9999u, missing) == KvCodecStatus::MissingTurn);

    // Hot raw tamper fails closed with typed TamperDetected.
    TurnEntry * hot = ring.find_turn_mut(3u);
    CHECK(hot != nullptr);
    if (hot) {
        const std::string saved = hot->raw_sha256;
        hot->raw_sha256[0] = (hot->raw_sha256[0] == '0') ? '1' : '0';
        std::vector<uint8_t> bad;
        CHECK(ring.restore_turn(3u, bad) < 0);
        CHECK(ring.last_codec_status() == KvCodecStatus::TamperDetected);
        CHECK(bad.empty());
        hot->raw_sha256 = saved;
        CHECK(ring.restore_turn(3u, bad) == 0);
        CHECK(bad == blobs[3]);
    }
}

void test_mps_policy_roundtrip_ratio_and_error() {
    std::printf("[SECTION] mps_policy_roundtrip_ratio_and_error (deterministic)\n");

    constexpr uint32_t kTokens = 16u;
    constexpr uint32_t kDim = 64u;
    constexpr double kPreRegisteredMaxRelError = 0.05;

    KvCodecPolicyConfig policy = make_mps_policy(6u, kPreRegisteredMaxRelError, 64u);
    CHECK(cyber_llama::horizon::validate_kv_codec_policy(policy) == KvCodecStatus::Ok);

    std::vector<std::vector<uint8_t>> raw(4);
    for (uint32_t t = 0; t < 4u; ++t) {
        raw[t] = floats_to_le_bytes(make_low_rank_kv_block(kTokens, kDim, t));
        CHECK(raw[t].size() == static_cast<size_t>(kTokens) * kDim * sizeof(float));
    }

    MultiTurnKvRing ring;
    CHECK(ring.init(16u, 48u) == 0);
    CHECK(ring.configure_codec_policy(policy) == 0);
    CHECK(ring.codec_policy().codec == KvCodecPolicy::MpsLowRank);

    for (uint32_t t = 0; t < 4u; ++t) {
        CHECK(ring.push_turn_kv(t, kTokens, false, raw[t]) == KvCodecStatus::Ok);
    }
    std::vector<uint32_t> spilled;
    CHECK(ring.spill_cold_with_status(spilled) == KvCodecStatus::Ok);
    CHECK(spilled.size() == 2u);
    CHECK(spilled.size() == 2u && spilled[0] == 0u && spilled[1] == 1u);

    for (uint32_t id : spilled) {
        const TurnEntry * e = ring.find_turn(id);
        CHECK(e != nullptr);
        if (!e) {
            continue;
        }
        CHECK(e->is_cold);
        CHECK(e->cold_codec == KvCodecPolicy::MpsLowRank);
        CHECK(!e->cold_lossless);
        CHECK(e->cold_ckv2.size() > 120u);
        CHECK(std::memcmp(e->cold_ckv2.data(), "CMPS", 4u) == 0);
        CHECK(e->cold_tokens == kTokens);
        CHECK(e->cold_dim == kDim);
        CHECK(e->cold_rank >= 1u && e->cold_rank <= 6u);
        CHECK(e->cold_rel_frobenius_error <= kPreRegisteredMaxRelError + 1e-12);
        CHECK(std::isfinite(e->cold_rel_frobenius_error));
        CHECK(e->cold_raw_bytes == raw[id].size());
        // Envelope memory ratio must beat the pre-registered 1.05x minimum.
        CHECK(static_cast<double>(raw[id].size()) /
                      static_cast<double>(e->cold_ckv2.size()) >= policy.min_compression_ratio);
    }

    for (uint32_t t = 0; t < 4u; ++t) {
        std::vector<uint8_t> restored;
        CHECK(ring.restore_turn_status(t, restored) == KvCodecStatus::Ok);
        CHECK(restored.size() == raw[t].size());
        if (restored.size() != raw[t].size()) {
            continue;
        }
        if (t >= 2u) {
            // Hot turns remain bit-exact.
            CHECK(restored == raw[t]);
        } else {
            // Cold lossy MPS turns stay within the explicit error bound.
            const double err = rel_frob_error(raw[t], restored);
            CHECK(std::isfinite(err));
            CHECK_MSG(err <= kPreRegisteredMaxRelError + 1e-6,
                      "cold MPS restore exceeds pre-registered error bound");
            const TurnEntry * e = ring.find_turn(t);
            CHECK(e != nullptr);
            if (e && std::isfinite(err)) {
                CHECK_MSG(std::fabs(err - e->cold_rel_frobenius_error) <= 1e-3,
                          "reported bound must match actual decode error");
            }
        }
    }

    const MultiTurnKvStats st = ring.stats();
    CHECK(st.codec_policy == KvCodecPolicy::MpsLowRank);
    CHECK(st.last_codec_status == KvCodecStatus::Ok);
    CHECK(st.mps_turns == 2u);
    CHECK(st.mps_lossless_turns == 0u);
    CHECK(st.cold_turns == 2u);
    CHECK(st.cold_raw_bytes == raw[0].size() + raw[1].size());
    CHECK(st.cold_bytes > 0u);
    CHECK(st.cold_ratio >= policy.min_compression_ratio);
    CHECK(st.max_rel_frobenius_error <= kPreRegisteredMaxRelError + 1e-12);
    CHECK(st.max_rel_frobenius_error > 0.0);
    CHECK(st.max_rank_used >= 1u && st.max_rank_used <= 6u);

    // Determinism across independent rings and repeated block calls.
    MultiTurnKvRing ring2;
    CHECK(ring2.init(16u, 48u) == 0);
    CHECK(ring2.configure_codec_policy(policy) == 0);
    for (uint32_t t = 0; t < 4u; ++t) {
        CHECK(ring2.push_turn_kv(t, kTokens, false, raw[t]) == KvCodecStatus::Ok);
    }
    std::vector<uint32_t> spilled2;
    CHECK(ring2.spill_cold_with_status(spilled2) == KvCodecStatus::Ok);
    CHECK(spilled2 == spilled);
    for (uint32_t id : spilled) {
        const TurnEntry * e1 = ring.find_turn(id);
        const TurnEntry * e2 = ring2.find_turn(id);
        CHECK(e1 && e2);
        if (e1 && e2) {
            CHECK(e1->cold_ckv2 == e2->cold_ckv2);
            CHECK(e1->cold_rank == e2->cold_rank);
            CHECK(e1->cold_rel_frobenius_error == e2->cold_rel_frobenius_error);
        }
        std::vector<uint8_t> r1, r2;
        CHECK(ring.restore_turn(id, r1) == 0);
        CHECK(ring2.restore_turn(id, r2) == 0);
        CHECK(r1 == r2);
    }
    const MultiTurnKvStats st2 = ring2.stats();
    CHECK(st2.cold_bytes == st.cold_bytes);
    CHECK(st2.cold_ratio == st.cold_ratio);
    CHECK(st2.mps_turns == st.mps_turns);
    CHECK(st2.max_rel_frobenius_error == st.max_rel_frobenius_error);
    CHECK(st2.max_rank_used == st.max_rank_used);

    // Direct block policy API deterministic + typed tamper rejection.
    std::vector<uint8_t> w1, w2;
    KvCodecBlockStats b1, b2;
    CHECK(cyber_llama::horizon::compress_kv_block_policy(
                  policy, raw[0].data(), raw[0].size(), kTokens, w1, &b1) == KvCodecStatus::Ok);
    CHECK(cyber_llama::horizon::compress_kv_block_policy(
                  policy, raw[0].data(), raw[0].size(), kTokens, w2, &b2) == KvCodecStatus::Ok);
    CHECK(w1 == w2);
    CHECK(b1.codec == KvCodecPolicy::MpsLowRank);
    CHECK(b1.rank_used == b2.rank_used);
    CHECK(b1.rel_frobenius_error == b2.rel_frobenius_error);
    CHECK(b1.compression_ratio == b2.compression_ratio);
    CHECK(!b1.lossless);

    // Flip envelope header/payload bytes: restore must fail closed typed.
    {
        std::vector<uint8_t> bad = w1;
        bad[8] ^= 0x01u; // flags byte: structural violation -> malformed
        std::vector<uint8_t> out;
        KvCodecBlockStats bs;
        CHECK(cyber_llama::horizon::restore_kv_block_policy(
                      bad.data(), bad.size(), out, &bs) == KvCodecStatus::MalformedWire);
        CHECK(out.empty());
    }
    {
        std::vector<uint8_t> bad = w1;
        bad[88] ^= 0x02u; // wire SHA-256 field inside envelope header
        std::vector<uint8_t> out;
        KvCodecBlockStats bs;
        CHECK(cyber_llama::horizon::restore_kv_block_policy(
                      bad.data(), bad.size(), out, &bs) == KvCodecStatus::TamperDetected);
        CHECK(out.empty());
    }
    {
        std::vector<uint8_t> bad = w1;
        bad[bad.size() - 1u] ^= 0x01u; // payload byte
        std::vector<uint8_t> out;
        KvCodecBlockStats bs;
        CHECK(cyber_llama::horizon::restore_kv_block_policy(
                      bad.data(), bad.size(), out, &bs) == KvCodecStatus::TamperDetected);
        CHECK(out.empty());
    }

    // Ring entry tamper: header/payload flip fails closed with typed reason.
    TurnEntry * victim = ring.find_turn_mut(spilled.front());
    CHECK(victim != nullptr);
    if (victim && victim->cold_ckv2.size() > 124u) {
        const size_t offsets[] = { 0u, 8u, 88u, victim->cold_ckv2.size() - 1u };
        for (size_t off : offsets) {
            victim->cold_ckv2[off] ^= 0x01u;
            std::vector<uint8_t> bad;
            CHECK(ring.restore_turn_status(spilled.front(), bad) != KvCodecStatus::Ok);
            CHECK(ring.last_codec_status() == KvCodecStatus::TamperDetected ||
                  ring.last_codec_status() == KvCodecStatus::MalformedWire);
            CHECK(std::strncmp(ring.last_codec_reason(), "NODATA:", 7u) == 0);
            CHECK(bad.empty());
            victim->cold_ckv2[off] ^= 0x01u; // restore
        }
        std::vector<uint8_t> good;
        CHECK(ring.restore_turn_status(spilled.front(), good) == KvCodecStatus::Ok);
    }
}

void test_mps_fallback_and_typed_nodata() {
    std::printf("[SECTION] mps_fallback_and_typed_nodata\n");

    constexpr uint32_t kTokens = 16u;
    constexpr uint32_t kDim = 64u;
    const std::vector<uint8_t> lowrank =
            floats_to_le_bytes(make_low_rank_kv_block(kTokens, kDim, 0u));

    // Unsupported MPS config rejected at configure time, prior policy kept.
    {
        MultiTurnKvRing ring;
        CHECK(ring.init(16u, 16u) == 0);
        KvCodecPolicyConfig bad = make_mps_policy(0u, 0.05, 32u);
        CHECK(ring.configure_codec_policy(bad) < 0);
        CHECK(ring.last_codec_status() == KvCodecStatus::UnsupportedConfig);
        CHECK(std::strcmp(ring.last_codec_reason(), "NODATA:unsupported-config") == 0);
        CHECK(ring.codec_policy().codec == KvCodecPolicy::Ckv2Lossless);
    }

    // Insufficient samples (min_tokens above turn token_len): fail closed and
    // leave the turn hot / data intact.
    {
        MultiTurnKvRing ring;
        CHECK(ring.init(16u, 16u) == 0);
        KvCodecPolicyConfig cfg = make_mps_policy(4u, 0.05, 32u);
        cfg.min_tokens = 32u;
        CHECK(ring.configure_codec_policy(cfg) == 0);
        CHECK(ring.push_turn_kv(0u, kTokens, false, lowrank) == KvCodecStatus::Ok);
        std::vector<uint32_t> spilled;
        CHECK(ring.spill_cold_with_status(spilled) == KvCodecStatus::InsufficientSamples);
        CHECK(spilled.empty());
        CHECK(ring.last_codec_status() == KvCodecStatus::InsufficientSamples);
        CHECK(std::strcmp(ring.last_codec_reason(), "NODATA:insufficient-samples") == 0);
        const TurnEntry * e = ring.find_turn(0u);
        CHECK(e && !e->is_cold);
        std::vector<uint8_t> restored;
        CHECK(ring.restore_turn_status(0u, restored) == KvCodecStatus::Ok);
        CHECK(restored == lowrank);
    }

    // Missing payload for MPS policy -> insufficient samples; raw not aligned
    // to float32 row-major -> unsupported config; both fail closed.
    {
        MultiTurnKvRing ring;
        CHECK(ring.init(16u, 16u) == 0);
        CHECK(ring.configure_codec_policy(make_mps_policy(4u, 0.05, 32u)) == 0);
        CHECK(ring.push_turn_kv(0u, kTokens, false) == KvCodecStatus::Ok); // no raw bytes
        std::vector<uint32_t> spilled;
        CHECK(ring.spill_cold_with_status(spilled) == KvCodecStatus::InsufficientSamples);
        CHECK(spilled.empty());
        CHECK(ring.find_turn(0u) && !ring.find_turn(0u)->is_cold);
    }
    {
        MultiTurnKvRing ring;
        CHECK(ring.init(16u, 16u) == 0);
        CHECK(ring.configure_codec_policy(make_mps_policy(4u, 0.05, 32u)) == 0);
        const std::vector<uint8_t> misaligned(10u, 0x5Au);
        CHECK(ring.push_turn_kv(0u, 4u, false, misaligned) == KvCodecStatus::Ok);
        std::vector<uint32_t> spilled;
        CHECK(ring.spill_cold_with_status(spilled) == KvCodecStatus::UnsupportedConfig);
        CHECK(spilled.empty());
        CHECK(std::strcmp(ring.last_codec_reason(), "NODATA:unsupported-config") == 0);
        std::vector<uint8_t> restored;
        CHECK(ring.restore_turn(0u, restored) == 0);
        CHECK(restored == misaligned);
    }

    // Missing turn typed NODATA.
    {
        MultiTurnKvRing ring;
        CHECK(ring.init(16u, 16u) == 0);
        std::vector<uint8_t> out;
        CHECK(ring.restore_turn_status(42u, out) == KvCodecStatus::MissingTurn);
        CHECK(std::strcmp(ring.last_codec_reason(), "NODATA:missing-turn") == 0);
        CHECK(out.empty());
    }

    // Direct missing/malformed wire inputs are typed NODATA and clear output.
    {
        std::vector<uint8_t> out;
        KvCodecBlockStats st;
        CHECK(cyber_llama::horizon::restore_kv_block_policy(
                      nullptr, 0u, out, &st) == KvCodecStatus::MissingPayload);
        CHECK(out.empty());
        const uint8_t junk[3] = { 'X', 'Y', 'Z' };
        CHECK(cyber_llama::horizon::restore_kv_block_policy(
                      junk, sizeof(junk), out, &st) == KvCodecStatus::MalformedWire);
        CHECK(out.empty());
        const uint8_t wrong_magic[120] = { 'N', 'O', 'P', 'E' };
        CHECK(cyber_llama::horizon::restore_kv_block_policy(
                      wrong_magic, sizeof(wrong_magic), out, &st) == KvCodecStatus::MalformedWire);
        CHECK(out.empty());
        const std::vector<uint8_t> ck = [&]() {
            std::vector<uint8_t> w;
            CHECK(cyber_llama::kv::ckv2_compress_bytes(
                          lowrank.data(), lowrank.size(), w) == 0);
            return w;
        }();
        CHECK(cyber_llama::horizon::restore_kv_block_policy(
                      ck.data(), ck.size() - 1u, out, &st) == KvCodecStatus::MalformedWire);
        CHECK(out.empty());
    }

    // High-entropy block: strict MPS bound fails closed (turn stays hot).
    const std::vector<uint8_t> entropy =
            floats_to_le_bytes(make_entropy_kv_block(kTokens, 16u, 7u));
    KvCodecPolicyConfig tight = make_mps_policy(1u, 0.0001, 8u);
    tight.min_dim = 1u;
    {
        MultiTurnKvRing ring;
        CHECK(ring.init(16u, 16u) == 0);
        CHECK(ring.configure_codec_policy(tight) == 0);
        CHECK(ring.push_turn_kv(0u, kTokens, false, entropy) == KvCodecStatus::Ok);
        std::vector<uint32_t> spilled;
        CHECK(ring.spill_cold_with_status(spilled) == KvCodecStatus::ErrorBoundNotMet);
        CHECK(spilled.empty());
        CHECK(std::strcmp(ring.last_codec_reason(), "NODATA:mps-error-bound-not-met") == 0);
        CHECK(ring.find_turn(0u) && !ring.find_turn(0u)->is_cold);
        std::vector<uint8_t> restored;
        CHECK(ring.restore_turn_status(0u, restored) == KvCodecStatus::Ok);
        CHECK(restored == entropy);
    }

    // Fallback control 1: explicit CKV2 fallback preserves bit-exact restore.
    {
        KvCodecPolicyConfig fb = tight;
        fb.fallback_to_ckv2 = true;
        MultiTurnKvRing ring;
        CHECK(ring.init(16u, 16u) == 0);
        CHECK(ring.configure_codec_policy(fb) == 0);
        CHECK(ring.push_turn_kv(0u, kTokens, false, entropy) == KvCodecStatus::Ok);
        std::vector<uint32_t> spilled;
        CHECK(ring.spill_cold_with_status(spilled) == KvCodecStatus::Ok);
        CHECK(spilled.size() == 1u && spilled[0] == 0u);
        const TurnEntry * e = ring.find_turn(0u);
        CHECK(e && e->is_cold);
        if (e) {
            CHECK(e->cold_codec == KvCodecPolicy::Ckv2Lossless);
            CHECK(e->cold_lossless);
            CHECK(e->cold_fallback_status == KvCodecStatus::ErrorBoundNotMet);
            CHECK(e->cold_ckv2.size() >= 4u);
            CHECK(std::memcmp(e->cold_ckv2.data(), "CKV2", 4u) == 0);
        }
        std::vector<uint8_t> restored;
        CHECK(ring.restore_turn_status(0u, restored) == KvCodecStatus::Ok);
        CHECK(restored == entropy);
        const MultiTurnKvStats st = ring.stats();
        CHECK(st.mps_turns == 0u);
        CHECK(st.cold_turns == 1u);

        // Direct block API reports fallback_used + reason status.
        std::vector<uint8_t> wire;
        KvCodecBlockStats bs;
        CHECK(cyber_llama::horizon::compress_kv_block_policy(
                      fb, entropy.data(), entropy.size(), kTokens, wire, &bs) == KvCodecStatus::Ok);
        CHECK(bs.fallback_used);
        CHECK(bs.codec == KvCodecPolicy::Ckv2Lossless);
        CHECK(bs.fallback_status == KvCodecStatus::ErrorBoundNotMet);
        CHECK(std::memcmp(wire.data(), "CKV2", 4u) == 0);
    }

    // Fallback control 2: MPS lossless raw fallback is bit-exact.
    {
        KvCodecPolicyConfig raw_fb = tight;
        raw_fb.mps.lossless_fallback = true;
        raw_fb.fallback_to_ckv2 = false;
        MultiTurnKvRing ring;
        CHECK(ring.init(16u, 16u) == 0);
        CHECK(ring.configure_codec_policy(raw_fb) == 0);
        CHECK(ring.push_turn_kv(0u, kTokens, false, entropy) == KvCodecStatus::Ok);
        std::vector<uint32_t> spilled;
        CHECK(ring.spill_cold_with_status(spilled) == KvCodecStatus::Ok);
        CHECK(spilled.size() == 1u && spilled[0] == 0u);
        const TurnEntry * e = ring.find_turn(0u);
        CHECK(e && e->is_cold);
        if (e) {
            CHECK(e->cold_codec == KvCodecPolicy::MpsLowRank);
            CHECK(e->cold_lossless);
            CHECK(e->cold_rank == 0u);
            CHECK(e->cold_rel_frobenius_error == 0.0);
            CHECK(e->cold_ckv2.size() > 120u);
            CHECK(std::memcmp(e->cold_ckv2.data(), "CMPS", 4u) == 0);
        }
        std::vector<uint8_t> restored;
        CHECK(ring.restore_turn_status(0u, restored) == KvCodecStatus::Ok);
        CHECK(restored == entropy); // bit-exact hash/bytes identity
        const MultiTurnKvStats st = ring.stats();
        CHECK(st.mps_turns == 1u);
        CHECK(st.mps_lossless_turns == 1u);
    }

    // Ratio control: lossy MPS meeting bound but not ratio fails closed.
    {
        KvCodecPolicyConfig no_ratio = make_mps_policy(6u, 0.05, 64u);
        no_ratio.min_compression_ratio = 100.0; // intentionally unreachable
        MultiTurnKvRing ring;
        CHECK(ring.init(16u, 16u) == 0);
        CHECK(ring.configure_codec_policy(no_ratio) == 0);
        CHECK(ring.push_turn_kv(0u, kTokens, false, lowrank) == KvCodecStatus::Ok);
        std::vector<uint32_t> spilled;
        CHECK(ring.spill_cold_with_status(spilled) == KvCodecStatus::RatioNotImproved);
        CHECK(spilled.empty());
        CHECK(std::strcmp(ring.last_codec_reason(), "NODATA:mps-ratio-not-improved") == 0);
        CHECK(ring.find_turn(0u) && !ring.find_turn(0u)->is_cold);
    }

    // Non-finite float input is rejected typed NODATA.
    {
        std::vector<float> badf = make_low_rank_kv_block(kTokens, kDim, 0u);
        badf[5] = std::numeric_limits<float>::quiet_NaN();
        const std::vector<uint8_t> badbytes = floats_to_le_bytes(badf);
        std::vector<uint8_t> wire;
        KvCodecBlockStats bs;
        CHECK(cyber_llama::horizon::compress_kv_block_policy(
                      make_mps_policy(4u, 0.05, 32u),
                      badbytes.data(), badbytes.size(), kTokens, wire, &bs) ==
              KvCodecStatus::NonFiniteInput);
        CHECK(wire.empty());
        CHECK(std::strcmp(cyber_llama::horizon::kv_codec_status_reason(bs.status),
                          "NODATA:non-finite-input") == 0);
    }
}

void test_block_policy_ckv2_match_and_trim() {
    std::printf("[SECTION] block_policy_ckv2_match\n");

    const std::vector<uint8_t> blob = make_structured_kv_blob(3u, 16u);
    std::vector<uint8_t> ref_wire;
    uint32_t ref_flags = 0u;
    double ref_ratio = 0.0;
    CHECK(cyber_llama::kv::ckv2_compress_bytes(
                  blob.data(), blob.size(), ref_wire, &ref_flags, &ref_ratio) == 0);

    KvCodecPolicyConfig ckv2;
    std::vector<uint8_t> wire;
    KvCodecBlockStats enc;
    CHECK(cyber_llama::horizon::compress_kv_block_policy(
                  ckv2, blob.data(), blob.size(), 16u, wire, &enc) == KvCodecStatus::Ok);
    CHECK(wire == ref_wire);
    CHECK(enc.codec == KvCodecPolicy::Ckv2Lossless);
    CHECK(enc.lossless);
    CHECK(enc.raw_bytes == blob.size());
    CHECK(enc.wire_bytes == ref_wire.size());
    CHECK(std::fabs(enc.compression_ratio - ref_ratio) < 1e-12);

    std::vector<uint8_t> out;
    KvCodecBlockStats dec;
    CHECK(cyber_llama::horizon::restore_kv_block_policy(
                  wire.data(), wire.size(), out, &dec) == KvCodecStatus::Ok);
    CHECK(out == blob);
    CHECK(dec.codec == KvCodecPolicy::Ckv2Lossless);
    CHECK(dec.lossless);
    CHECK(dec.raw_bytes == blob.size());
    CHECK(dec.wire_bytes == wire.size());
    CHECK(std::fabs(dec.compression_ratio - ref_ratio) < 1e-12);
}

} // namespace

int main() {
    std::printf("== CKV2/MPS KV policy integration tests ==\n");
    test_status_strings_and_policy_validation();
    test_default_ckv2_policy_unchanged();
    test_mps_policy_roundtrip_ratio_and_error();
    test_mps_fallback_and_typed_nodata();
    test_block_policy_ckv2_match_and_trim();
    std::printf("== SUMMARY: passed=%d failed=%d ==\n", g_tr.passed, g_tr.failed);
    return g_tr.failed == 0 ? 0 : 1;
}
