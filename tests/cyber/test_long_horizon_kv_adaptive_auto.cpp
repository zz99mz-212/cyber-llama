// SPDX-License-Identifier: MIT
// Provenance-Declaration: cyber-llama fork addition (commit 128a487c7, module long_horizon_kv_adaptive_auto; rights MIT-llama-fork; base LICENSE MIT, NOTICE.cyber.md).
// Origin: standard-engineering.
// Clean-room: authored for cyber-llama from published algorithms, standard mathematics, public specifications and concept-level design notes; no third-party or sibling-repository code copied (NOTICE.cyber.md section 2).
// Provenance note: author declaration observed on disk; not an independent legal attestation.
// R345 integration tests: the opt-in adaptive auto codec policy arm
// (KvCodecPolicy::AdaptiveAuto) in long_horizon_kv / MultiTurnKvRing.
//
// The arm performs a bounded per-block search over enabled candidate codecs,
// actually encoding, restoring and measuring every evaluated candidate, then
// selecting deterministically under a global relative-Frobenius error budget
// and a raw/wire ratio floor. Lossless CKV2 / exact raw fallbacks keep the arm
// usable when no lossy candidate is feasible.
//
// Standalone C++17, zero external test framework dependencies. Synthetic
// fixtures are proof obligations, not model-quality claims.

#include "cyber_llama/kv_engine.hpp"
#include "cyber_llama/kv_mixed_precision_codec.hpp"
#include "cyber_llama/kv_rot_entropy_codec.hpp"
#include "cyber_llama/long_horizon_kv.hpp"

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
                         file, line, expr, msg.empty() ? "" : " -- ",
                         msg.c_str());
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

using cyber_llama::horizon::kAdaptiveCandidateAstr;
using cyber_llama::horizon::kAdaptiveCandidateCkv2;
using cyber_llama::horizon::kAdaptiveCandidateDefault;
using cyber_llama::horizon::kAdaptiveCandidateKvmp4;
using cyber_llama::horizon::kAdaptiveCandidateKvmp8;
using cyber_llama::horizon::kAdaptiveCandidateKvql4;
using cyber_llama::horizon::kAdaptiveCandidateKvql8;
using cyber_llama::horizon::kAdaptiveCandidateKvre4;
using cyber_llama::horizon::kAdaptiveCandidateKvre8;
using cyber_llama::horizon::kAdaptiveCandidateRaw;
using cyber_llama::horizon::kAdaptiveCandidateShard;
using cyber_llama::horizon::kAdaptiveMaxCandidates;

// ---------------------------------------------------------------------------
// helpers
// ---------------------------------------------------------------------------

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

double rel_frob_error_bytes(const std::vector<uint8_t> & a,
                            const std::vector<uint8_t> & b) {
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

struct XorShift64 {
    uint64_t state;
    explicit XorShift64(uint64_t seed)
        : state(seed ? seed : 0x9E3779B97F4A7C15ULL) {}
    uint64_t next_u64() {
        uint64_t x = state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        state = x;
        return x;
    }
    double uniform() {
        return static_cast<double>(next_u64() >> 11) *
               (1.0 / 9007199254740992.0);
    }
    double gauss() {
        const double u1 = std::max(uniform(), 1e-12);
        const double u2 = uniform();
        return std::sqrt(-2.0 * std::log(u1)) *
               std::cos(6.283185307179586 * u2);
    }
};

// Low-rank smooth KV-like block.
std::vector<float> make_low_rank_kv(uint32_t tokens, uint32_t dim, uint32_t tag) {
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
                                * static_cast<double>(r + 1u) * phase_d
                                + 0.2 * r);
            }
            block[static_cast<size_t>(t) * dim + d] = static_cast<float>(v);
        }
    }
    return block;
}

// Captured-like sinusoidal block with occasional outliers.
std::vector<float> make_captured_kv(uint32_t tokens, uint32_t dim, uint32_t tag) {
    std::vector<float> v(static_cast<size_t>(tokens) * dim);
    for (uint32_t t = 0; t < tokens; ++t) {
        for (uint32_t d = 0; d < dim; ++d) {
            const double x = t * 0.17 + d * 0.09 + tag * 0.13;
            double val = 0.9 * std::sin(x) + 0.35 * std::cos(1.7 * x + 0.3) +
                         0.12 * std::sin(0.37 * x + static_cast<double>(t));
            if ((t * 31u + d * 7u + tag) % 89u == 0u) {
                val *= 3.5;
            }
            v[static_cast<size_t>(t) * dim + d] = static_cast<float>(val);
        }
    }
    return v;
}

// Sparse / outlier-heavy block.
std::vector<float> make_sparse_kv(uint32_t tokens, uint32_t dim, uint32_t tag) {
    std::vector<float> v(static_cast<size_t>(tokens) * dim, 0.0f);
    XorShift64 rng(0xABCDEF01ULL ^ static_cast<uint64_t>(tag));
    for (size_t i = 0; i < v.size(); ++i) {
        if ((i + tag) % 17u == 0u) {
            v[i] = static_cast<float>(rng.gauss() * 3.0);
        } else if ((i + tag) % 5u == 0u) {
            v[i] = static_cast<float>(rng.gauss() * 0.05);
        }
    }
    return v;
}

// Isotropic Gaussian block (no exploitable structure).
std::vector<float> make_isotropic_kv(uint32_t tokens, uint32_t dim, uint32_t tag) {
    std::vector<float> v(static_cast<size_t>(tokens) * dim);
    XorShift64 rng(0x1234567ULL ^ (static_cast<uint64_t>(tag) * 0x9E3779B9ULL));
    for (float & x : v) {
        x = static_cast<float>(rng.gauss());
    }
    return v;
}

// Deterministic Q8_0-like non-float blob (arbitrary bytes, not f32 aligned).
std::vector<uint8_t> make_q8_blob(uint32_t turn_id, size_t n_blocks) {
    constexpr size_t kBlockBytes = 34;
    std::vector<uint8_t> buf(n_blocks * kBlockBytes, 0u);
    uint64_t h = 0x51A7C0DEULL ^
                 (static_cast<uint64_t>(turn_id) * 0x9E3779B97F4A7C15ULL);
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
                p[2u + i] = static_cast<uint8_t>(
                        static_cast<int8_t>(base + jitter));
            }
        }
    }
    return buf;
}

bool starts_with(const std::vector<uint8_t> & wire, const char magic[4]) {
    return wire.size() >= 4u && std::memcmp(wire.data(), magic, 4u) == 0;
}

bool nodata_reason(KvCodecStatus st) {
    return std::strncmp(cyber_llama::horizon::kv_codec_status_reason(st),
                        "NODATA:", 7u) == 0;
}

KvCodecPolicyConfig make_auto_policy(
        double budget,
        uint32_t mask = kAdaptiveCandidateDefault,
        bool prefer_quality = true) {
    KvCodecPolicyConfig cfg;
    cfg.codec = KvCodecPolicy::AdaptiveAuto;
    cfg.max_relative_error = budget;
    cfg.adaptive_candidates = mask;
    cfg.adaptive_max_candidates = kAdaptiveMaxCandidates;
    cfg.adaptive_prefer_quality = prefer_quality;
    cfg.adaptive_min_ratio = 1.0;
    cfg.min_compression_ratio = 1.05;
    cfg.kvrot.block_size = 32u;
    cfg.kvrot.min_bits = 2u;
    cfg.kvrot.max_bits = 8u;
    cfg.kvmp.tile_size = 64u;
    return cfg;
}

// Encodes one block with a policy and returns the wire; type-fails otherwise.
std::vector<uint8_t> encode_block(const KvCodecPolicyConfig & cfg,
                                  const std::vector<uint8_t> & raw,
                                  uint32_t tokens,
                                  KvCodecBlockStats * stats = nullptr,
                                  KvCodecStatus * status = nullptr) {
    std::vector<uint8_t> wire;
    KvCodecBlockStats st;
    const KvCodecStatus rc = cyber_llama::horizon::compress_kv_block_policy(
            cfg, raw.data(), raw.size(), tokens, wire, &st);
    if (stats) *stats = st;
    if (status) *status = rc;
    if (rc != KvCodecStatus::Ok) {
        wire.clear();
    }
    return wire;
}

// ---------------------------------------------------------------------------
// tests
// ---------------------------------------------------------------------------

void test_policy_identity_and_validation() {
    std::printf("[SECTION] policy_identity_and_validation\n");

    CHECK(static_cast<uint8_t>(KvCodecPolicy::AdaptiveAuto) == 9u);
    CHECK(std::strcmp(cyber_llama::horizon::kv_codec_policy_name(
                              KvCodecPolicy::AdaptiveAuto),
                      "kv-adaptive-auto") == 0);
    CHECK(kAdaptiveCandidateDefault ==
          (kAdaptiveCandidateKvmp8 | kAdaptiveCandidateKvmp4 |
           kAdaptiveCandidateKvre8 | kAdaptiveCandidateKvre4 |
           kAdaptiveCandidateKvql8 | kAdaptiveCandidateKvql4 |
           kAdaptiveCandidateCkv2));

    const KvCodecPolicyConfig good = make_auto_policy(0.05);
    CHECK(cyber_llama::horizon::validate_kv_codec_policy(good) ==
          KvCodecStatus::Ok);
    // Default CKV2 arm remains the default and validates unchanged.
    CHECK(KvCodecPolicyConfig{}.codec == KvCodecPolicy::Ckv2Lossless);
    CHECK(cyber_llama::horizon::validate_kv_codec_policy(
                  KvCodecPolicyConfig{}) == KvCodecStatus::Ok);

    const auto invalid = [](KvCodecPolicyConfig cfg) {
        return cyber_llama::horizon::validate_kv_codec_policy(cfg) ==
               KvCodecStatus::UnsupportedConfig;
    };
    KvCodecPolicyConfig bad = good;

    bad = good;
    bad.adaptive_candidates = 0u;
    CHECK(invalid(bad));
    bad = good;
    bad.adaptive_candidates = 1u << 10; // unknown bit
    CHECK(invalid(bad));
    bad = good;
    bad.max_relative_error = -0.1;
    CHECK(invalid(bad));
    bad = good;
    bad.max_relative_error = 1.2;
    CHECK(invalid(bad));
    bad = good;
    bad.max_relative_error = std::numeric_limits<double>::quiet_NaN();
    CHECK(invalid(bad));
    bad = good;
    bad.adaptive_max_candidates = 0u;
    CHECK(invalid(bad));
    bad = good;
    bad.adaptive_max_candidates = kAdaptiveMaxCandidates + 1u;
    CHECK(invalid(bad));
    bad = good;
    bad.adaptive_min_ratio = 0.5;
    CHECK(invalid(bad));
    bad = good;
    bad.adaptive_min_ratio =
            std::numeric_limits<double>::quiet_NaN();
    CHECK(invalid(bad));
    bad = good;
    bad.adaptive_max_ratio = 0.5; // below the effective floor
    CHECK(invalid(bad));
    bad = good;
    bad.adaptive_max_ratio =
            std::numeric_limits<double>::infinity();
    CHECK(invalid(bad));
    bad = good;
    bad.adaptive_max_block_bytes = 1ull << 40; // above the 1 GiB policy cap
    CHECK(invalid(bad));
    bad = good;
    bad.adaptive_max_search_bytes = 1ull << 40;
    CHECK(invalid(bad));

    // An enabled candidate with an invalid base config fails closed.
    bad = good;
    bad.adaptive_candidates = kAdaptiveCandidateKvmp8;
    bad.kvmp.tile_size = 7u;
    CHECK(invalid(bad));
    bad = good;
    bad.adaptive_candidates = kAdaptiveCandidateAstr;
    bad.salience.assign(4u, 0.0f); // non-positive salience
    CHECK(invalid(bad));
    bad = good;
    bad.adaptive_candidates = kAdaptiveCandidateKvql4;
    bad.kvquant.rotate = true;
    bad.kvquant.block_size = 24u; // rotation requires a power-of-two block
    CHECK(invalid(bad));
    // Raw fallback needs a valid KVMP base too.
    bad = good;
    bad.adaptive_fallback_raw = true;
    bad.kvmp.tile_size = 7u;
    CHECK(invalid(bad));

    // Invalid policy is rejected and the prior ring policy preserved.
    MultiTurnKvRing ring;
    CHECK(ring.configure_codec_policy(good) < 0);
    CHECK(ring.last_codec_status() == KvCodecStatus::InvalidArgument);
    CHECK(ring.init(16u, 16u) == 0);
    CHECK(ring.configure_codec_policy(good) == 0);
    CHECK(ring.codec_policy().codec == KvCodecPolicy::AdaptiveAuto);
    bad = good;
    bad.adaptive_candidates = 0u;
    CHECK(ring.configure_codec_policy(bad) < 0);
    CHECK(ring.last_codec_status() == KvCodecStatus::UnsupportedConfig);
    CHECK(std::strcmp(ring.last_codec_reason(),
                      "NODATA:unsupported-config") == 0);
    CHECK(ring.codec_policy().codec == KvCodecPolicy::AdaptiveAuto);
}

void test_auto_selects_kvmp_at_tight_budget() {
    std::printf("[SECTION] auto_selects_kvmp_at_tight_budget\n");

    constexpr uint32_t kTokens = 16u;
    constexpr uint32_t kDim = 64u;
    const std::vector<uint8_t> raw =
            floats_to_le_bytes(make_low_rank_kv(kTokens, kDim, 1u));
    const KvCodecPolicyConfig cfg = make_auto_policy(0.003);
    CHECK(cyber_llama::horizon::validate_kv_codec_policy(cfg) ==
          KvCodecStatus::Ok);

    KvCodecBlockStats st;
    KvCodecStatus rc = KvCodecStatus::Ok;
    const std::vector<uint8_t> wire = encode_block(cfg, raw, kTokens, &st, &rc);
    CHECK(rc == KvCodecStatus::Ok);
    CHECK(!wire.empty());
    CHECK(st.auto_selected);
    CHECK(st.requested_codec == KvCodecPolicy::AdaptiveAuto);
    CHECK(st.codec == KvCodecPolicy::KvMixedPrecision);
    CHECK(st.auto_selected_codec == KvCodecPolicy::KvMixedPrecision);
    CHECK(st.auto_candidate_index == 0u); // KVMP8 is the first candidate
    CHECK(st.auto_candidates_evaluated == 7u); // default mask
    CHECK(st.auto_candidates_feasible >= 1u);
    CHECK(st.auto_plan_digest != 0u);
    CHECK(!st.lossless || st.rel_frobenius_error == 0.0);
    CHECK(st.rel_frobenius_error <= 0.003 + 1e-12);
    CHECK(st.wire_bytes == wire.size());
    CHECK(st.max_rel_error == 0.003);

    // Determinism: identical wire bytes and plan digest on repeat.
    KvCodecBlockStats st2;
    KvCodecStatus rc2 = KvCodecStatus::Ok;
    const std::vector<uint8_t> wire2 = encode_block(cfg, raw, kTokens, &st2, &rc2);
    CHECK(rc2 == KvCodecStatus::Ok);
    CHECK(wire2 == wire);
    CHECK(st2.auto_plan_digest == st.auto_plan_digest);
    CHECK(st2.auto_candidate_index == st.auto_candidate_index);

    // Restore identity and measured-error agreement.
    std::vector<uint8_t> back;
    KvCodecBlockStats rst;
    CHECK(cyber_llama::horizon::restore_kv_block_policy(
                  wire.data(), wire.size(), back, &rst) == KvCodecStatus::Ok);
    CHECK(back.size() == raw.size());
    CHECK(rst.codec == KvCodecPolicy::KvMixedPrecision);
    const double measured = rel_frob_error_bytes(raw, back);
    CHECK(std::isfinite(measured));
    CHECK(measured <= 0.003 + 1e-9);
    CHECK(std::fabs(measured - st.rel_frobenius_error) <= 1e-9);

    // The 4-bit KVMP descriptor can also win when the 8-bit ladder is excluded
    // and the budget matches a 4-bit-achievable error.
    {
        KvCodecPolicyConfig four = make_auto_policy(
                0.05, kAdaptiveCandidateKvmp4 | kAdaptiveCandidateCkv2);
        KvCodecBlockStats fst;
        KvCodecStatus frc = KvCodecStatus::Ok;
        const std::vector<uint8_t> fwire =
                encode_block(four, raw, kTokens, &fst, &frc);
        CHECK(frc == KvCodecStatus::Ok);
        CHECK(!fwire.empty());
        CHECK(fst.auto_selected);
        CHECK(fst.auto_candidates_evaluated == 2u);
        CHECK(fst.auto_selected_codec == KvCodecPolicy::KvMixedPrecision);
        CHECK(fst.auto_candidate_index == 0u); // KVMP4 descriptor
        CHECK(fst.rel_frobenius_error <= 0.05 + 1e-12);
        CHECK(fst.wire_bytes < 4096u);
    }
}

void test_auto_selects_kvre_or_kvql_at_8bit() {
    std::printf("[SECTION] auto_selects_kvre_or_kvql_at_8bit\n");

    constexpr uint32_t kTokens = 16u;
    constexpr uint32_t kDim = 64u;
    const KvCodecPolicyConfig cfg = make_auto_policy(0.01);

    // Smooth low-rank block: the 8-bit KVRE arm is the best under quality
    // preference at this budget.
    {
        const std::vector<uint8_t> raw =
                floats_to_le_bytes(make_low_rank_kv(kTokens, kDim, 1u));
        KvCodecBlockStats st;
        KvCodecStatus rc = KvCodecStatus::Ok;
        const std::vector<uint8_t> wire =
                encode_block(cfg, raw, kTokens, &st, &rc);
        CHECK(rc == KvCodecStatus::Ok);
        CHECK(st.auto_selected);
        CHECK(st.codec == KvCodecPolicy::KvRotEntropy);
        CHECK(st.auto_candidate_index == 2u); // KVRE8 descriptor
        CHECK(st.rel_frobenius_error <= 0.01 + 1e-12);
        CHECK(st.bits_used >= 2u && st.bits_used <= 8u);
        std::vector<uint8_t> back;
        CHECK(cyber_llama::horizon::restore_kv_block_policy(
                      wire.data(), wire.size(), back) == KvCodecStatus::Ok);
        CHECK(rel_frob_error_bytes(raw, back) <= 0.01 + 1e-9);
    }

    // Sparse/outlier block: the 8-bit KVQL arm wins under quality preference.
    {
        const std::vector<uint8_t> raw =
                floats_to_le_bytes(make_sparse_kv(kTokens, kDim, 3u));
        KvCodecBlockStats st;
        KvCodecStatus rc = KvCodecStatus::Ok;
        const std::vector<uint8_t> wire =
                encode_block(cfg, raw, kTokens, &st, &rc);
        CHECK(rc == KvCodecStatus::Ok);
        CHECK(st.auto_selected);
        CHECK(st.codec == KvCodecPolicy::KvQuantLadder);
        CHECK(st.auto_candidate_index == 4u); // KVQL8 descriptor
        CHECK(st.rel_frobenius_error <= 0.01 + 1e-12);
        std::vector<uint8_t> back;
        CHECK(cyber_llama::horizon::restore_kv_block_policy(
                      wire.data(), wire.size(), back) == KvCodecStatus::Ok);
        CHECK(rel_frob_error_bytes(raw, back) <= 0.01 + 1e-9);
    }
}

void test_auto_beats_fixed_arm_mixed() {
    std::printf("[SECTION] auto_beats_fixed_arm_mixed\n");

    constexpr uint32_t kTokens = 16u;
    constexpr uint32_t kDim = 64u;
    constexpr double kBudget = 0.05;
    std::vector<std::vector<uint8_t>> raws;
    raws.push_back(floats_to_le_bytes(make_low_rank_kv(kTokens, kDim, 1u)));
    raws.push_back(floats_to_le_bytes(make_captured_kv(kTokens, kDim, 2u)));
    raws.push_back(floats_to_le_bytes(make_sparse_kv(kTokens, kDim, 3u)));
    raws.push_back(floats_to_le_bytes(make_isotropic_kv(kTokens, kDim, 4u)));

    const KvCodecPolicyConfig cfg = make_auto_policy(
            kBudget,
            kAdaptiveCandidateKvmp8 | kAdaptiveCandidateKvmp4 |
            kAdaptiveCandidateKvre8 | kAdaptiveCandidateKvre4 |
            kAdaptiveCandidateKvql8 | kAdaptiveCandidateKvql4 |
            kAdaptiveCandidateAstr | kAdaptiveCandidateShard |
            kAdaptiveCandidateCkv2,
            /*prefer_quality=*/false);

    size_t auto_total = 0u;
    std::vector<KvCodecPolicy> chosen;
    for (const std::vector<uint8_t> & raw : raws) {
        KvCodecBlockStats st;
        KvCodecStatus rc = KvCodecStatus::Ok;
        const std::vector<uint8_t> wire =
                encode_block(cfg, raw, kTokens, &st, &rc);
        CHECK(rc == KvCodecStatus::Ok);
        CHECK(st.auto_selected);
        CHECK(st.rel_frobenius_error <= kBudget + 1e-12);
        CHECK(st.wire_bytes == wire.size());
        auto_total += wire.size();
        chosen.push_back(st.auto_selected_codec);
    }

    // At least two distinct codecs must have been selected: that is the
    // mixed-distribution signal the fixed arms cannot express.
    std::vector<KvCodecPolicy> distinct = chosen;
    std::sort(distinct.begin(), distinct.end());
    distinct.erase(std::unique(distinct.begin(), distinct.end()), distinct.end());
    CHECK_MSG(distinct.size() >= 2u, "auto must mix codecs across blocks");

    // Every fixed arm that satisfies the budget on every block is a valid
    // baseline; auto (bytes-first) must be no worse than the best of them.
    // Fixed arms get the same effective budget/config as the corresponding
    // auto candidate, so the comparison is honest.
    struct FixedArm {
        const char * name;
        KvCodecPolicy codec;
        uint8_t kvql_bits;
    };
    const FixedArm fixed_arms[] = {
        { "kvmp8", KvCodecPolicy::KvMixedPrecision, 0u },
        { "kvre8", KvCodecPolicy::KvRotEntropy,     0u },
        { "kvql8", KvCodecPolicy::KvQuantLadder,    8u },
        { "kvql4", KvCodecPolicy::KvQuantLadder,    4u },
        { "astr",  KvCodecPolicy::AstrSpectralTensor, 0u },
        { "shard", KvCodecPolicy::ShardKv,          0u },
        { "ckv2",  KvCodecPolicy::Ckv2Lossless,     0u },
    };
    size_t best_fixed = std::numeric_limits<size_t>::max();
    for (const FixedArm & arm : fixed_arms) {
        KvCodecPolicyConfig fixed = cfg;
        fixed.codec = arm.codec;
        fixed.kvmp.max_rel_error = kBudget;
        fixed.kvrot.bit_mode = cyber_llama::kvrotent::KvRotBitMode::Adaptive;
        fixed.kvrot.max_bits = 8u;
        fixed.kvrot.target_rel_error = kBudget;
        fixed.kvquant.bits = (arm.kvql_bits != 0u) ? arm.kvql_bits : 8u;
        fixed.astr.enforce_error_budget = true;
        fixed.astr.max_rel_error = kBudget;
        fixed.shardkv.max_rel_error = kBudget;
        size_t total = 0u;
        bool ok = true;
        for (const std::vector<uint8_t> & raw : raws) {
            KvCodecBlockStats st;
            KvCodecStatus rc = KvCodecStatus::Ok;
            const std::vector<uint8_t> wire =
                    encode_block(fixed, raw, kTokens, &st, &rc);
            if (rc != KvCodecStatus::Ok ||
                (!st.lossless &&
                 st.rel_frobenius_error > kBudget + 1e-12)) {
                ok = false;
                break;
            }
            total += wire.size();
        }
        if (ok) {
            best_fixed = std::min(best_fixed, total);
        }
    }
    CHECK(best_fixed != std::numeric_limits<size_t>::max());
    CHECK_MSG(auto_total <= best_fixed,
              "auto bytes must not exceed the best fixed arm at equal error");
    CHECK_MSG(auto_total < best_fixed,
              "mixed distributions must give auto a strict byte win");
}

void test_isotropic_honest_parity() {
    std::printf("[SECTION] isotropic_honest_parity\n");

    constexpr uint32_t kTokens = 16u;
    constexpr uint32_t kDim = 64u;
    const double budgets[] = { 0.001, 0.005, 0.05 };
    for (uint32_t tag = 0; tag < 3u; ++tag) {
        const std::vector<uint8_t> raw =
                floats_to_le_bytes(make_isotropic_kv(kTokens, kDim, tag));
        for (double budget : budgets) {
            const KvCodecPolicyConfig cfg = make_auto_policy(
                    budget, kAdaptiveCandidateDefault,
                    /*prefer_quality=*/false);
            KvCodecBlockStats st;
            KvCodecStatus rc = KvCodecStatus::Ok;
            const std::vector<uint8_t> wire =
                    encode_block(cfg, raw, kTokens, &st, &rc);
            CHECK(rc == KvCodecStatus::Ok);
            CHECK(st.auto_selected);

            // Honesty: a lossy pick never exceeds the budget or the ratio
            // floor, and the recorded error is the measured one.
            std::vector<uint8_t> back;
            CHECK(cyber_llama::horizon::restore_kv_block_policy(
                          wire.data(), wire.size(), back) ==
                  KvCodecStatus::Ok);
            const double measured = rel_frob_error_bytes(raw, back);
            if (st.lossless) {
                CHECK(back == raw);
                CHECK(st.rel_frobenius_error == 0.0);
            } else {
                CHECK(std::isfinite(measured));
                CHECK(measured <= budget + 1e-9);
                CHECK(st.rel_frobenius_error <= budget + 1e-12);
                CHECK(std::fabs(measured - st.rel_frobenius_error) <= 1e-9);
                CHECK(st.compression_ratio + 1e-12 >=
                      std::max(cfg.min_compression_ratio,
                               cfg.adaptive_min_ratio));
            }

            // Parity with the lossless arm: bytes-first auto can never be
            // larger than plain CKV2 (which is itself a candidate).
            std::vector<uint8_t> ckv2;
            CHECK(cyber_llama::kv::ckv2_compress_bytes(
                          raw.data(), raw.size(), ckv2) == 0);
            CHECK(wire.size() <= ckv2.size());
        }
    }
}

void test_unsatisfiable_budget_typed_and_fallback() {
    std::printf("[SECTION] unsatisfiable_budget_typed_and_fallback\n");

    constexpr uint32_t kTokens = 16u;
    constexpr uint32_t kDim = 64u;
    const std::vector<uint8_t> raw =
            floats_to_le_bytes(make_low_rank_kv(kTokens, kDim, 1u));

    KvCodecPolicyConfig impossible = make_auto_policy(
            0.0, kAdaptiveCandidateKvmp4 | kAdaptiveCandidateKvre4);
    impossible.kvmp.allow_raw_tiles = false;
    impossible.kvmp.allow_raw_fallback = false;
    impossible.kvmp.allow_bits[6] = false; // Raw32 ladder level
    impossible.kvrot.allow_raw_fallback = false;
    impossible.kvrot.lossless_raw = false;
    impossible.adaptive_max_ratio = 0.0;

    {
        KvCodecBlockStats st;
        KvCodecStatus rc = KvCodecStatus::Ok;
        const std::vector<uint8_t> wire =
                encode_block(impossible, raw, kTokens, &st, &rc);
        CHECK(rc == KvCodecStatus::ErrorBoundNotMet);
        CHECK(wire.empty());
        CHECK(st.status == KvCodecStatus::ErrorBoundNotMet);
        CHECK(nodata_reason(rc));
    }

    // Explicit CKV2 fallback is lossless and records the typed cause.
    {
        KvCodecPolicyConfig fb = impossible;
        fb.fallback_to_ckv2 = true;
        KvCodecBlockStats st;
        KvCodecStatus rc = KvCodecStatus::Ok;
        const std::vector<uint8_t> wire = encode_block(fb, raw, kTokens, &st, &rc);
        CHECK(rc == KvCodecStatus::Ok);
        CHECK(st.fallback_used);
        CHECK(st.fallback_status == KvCodecStatus::ErrorBoundNotMet);
        CHECK(st.codec == KvCodecPolicy::Ckv2Lossless);
        CHECK(st.lossless);
        CHECK(starts_with(wire, "CKV2"));
        std::vector<uint8_t> back;
        CHECK(cyber_llama::horizon::restore_kv_block_policy(
                      wire.data(), wire.size(), back) == KvCodecStatus::Ok);
        CHECK(back == raw);
    }

    // Exact raw-lane fallback is also lossless and self-describing.
    {
        KvCodecPolicyConfig fb = impossible;
        fb.adaptive_fallback_raw = true;
        KvCodecBlockStats st;
        KvCodecStatus rc = KvCodecStatus::Ok;
        const std::vector<uint8_t> wire = encode_block(fb, raw, kTokens, &st, &rc);
        CHECK(rc == KvCodecStatus::Ok);
        CHECK(st.fallback_used);
        CHECK(st.fallback_status == KvCodecStatus::ErrorBoundNotMet);
        CHECK(st.codec == KvCodecPolicy::KvMixedPrecision);
        CHECK(st.lossless);
        std::vector<uint8_t> back;
        CHECK(cyber_llama::horizon::restore_kv_block_policy(
                      wire.data(), wire.size(), back) == KvCodecStatus::Ok);
        CHECK(back == raw);
    }

    // Ratio floor failure is typed and can be caught by the CKV2 fallback.
    {
        KvCodecPolicyConfig ratio = make_auto_policy(
                0.05, kAdaptiveCandidateKvre8);
        ratio.min_compression_ratio = 1.0e6;
        KvCodecBlockStats st;
        KvCodecStatus rc = KvCodecStatus::Ok;
        const std::vector<uint8_t> wire =
                encode_block(ratio, raw, kTokens, &st, &rc);
        CHECK(rc == KvCodecStatus::RatioNotImproved);
        CHECK(wire.empty());
        CHECK(st.status == KvCodecStatus::RatioNotImproved);

        ratio.fallback_to_ckv2 = true;
        rc = KvCodecStatus::Ok;
        const std::vector<uint8_t> fwire =
                encode_block(ratio, raw, kTokens, &st, &rc);
        CHECK(rc == KvCodecStatus::Ok);
        CHECK(st.fallback_used);
        CHECK(st.fallback_status == KvCodecStatus::RatioNotImproved);
        CHECK(starts_with(fwire, "CKV2"));
    }

    // Non-finite / non-f32-aligned / empty inputs stay typed.
    {
        std::vector<uint8_t> bad = raw;
        store_le_f32(bad.data() + 8u,
                     std::numeric_limits<float>::infinity());
        KvCodecPolicyConfig cfg = make_auto_policy(
                0.05, kAdaptiveCandidateKvre8);
        KvCodecBlockStats st;
        KvCodecStatus rc = KvCodecStatus::Ok;
        CHECK(encode_block(cfg, bad, kTokens, &st, &rc).empty());
        CHECK(rc == KvCodecStatus::NonFiniteInput);

        const std::vector<uint8_t> weird(13u, 0xAAu);
        CHECK(encode_block(cfg, weird, kTokens, &st, &rc).empty());
        CHECK(rc == KvCodecStatus::UnsupportedConfig);

        CHECK(encode_block(cfg, raw, 0u, &st, &rc).empty());
        CHECK(rc == KvCodecStatus::InsufficientSamples);
    }

    // Arbitrary non-float bytes still work through the lossless CKV2 candidate.
    {
        const std::vector<uint8_t> blob = make_q8_blob(3u, 8u);
        const KvCodecPolicyConfig cfg = make_auto_policy(0.05);
        KvCodecBlockStats st;
        KvCodecStatus rc = KvCodecStatus::Ok;
        const std::vector<uint8_t> wire = encode_block(cfg, blob, 8u, &st, &rc);
        CHECK(rc == KvCodecStatus::Ok);
        CHECK(st.auto_selected);
        CHECK(st.lossless);
        CHECK(st.codec == KvCodecPolicy::Ckv2Lossless);
        std::vector<uint8_t> back;
        CHECK(cyber_llama::horizon::restore_kv_block_policy(
                      wire.data(), wire.size(), back) == KvCodecStatus::Ok);
        CHECK(back == blob);
    }
}

void test_work_budgets_and_candidate_cap() {
    std::printf("[SECTION] work_budgets_and_candidate_cap\n");

    constexpr uint32_t kTokens = 16u;
    constexpr uint32_t kDim = 64u;
    const std::vector<uint8_t> raw =
            floats_to_le_bytes(make_low_rank_kv(kTokens, kDim, 1u));

    // Candidate cap: exactly one candidate is evaluated.
    {
        KvCodecPolicyConfig cfg = make_auto_policy(0.05);
        cfg.adaptive_max_candidates = 1u;
        KvCodecBlockStats st;
        KvCodecStatus rc = KvCodecStatus::Ok;
        CHECK(!encode_block(cfg, raw, kTokens, &st, &rc).empty());
        CHECK(rc == KvCodecStatus::Ok);
        CHECK(st.auto_candidates_evaluated == 1u);
    }
    // Search byte budget: stops after the first candidate.
    {
        KvCodecPolicyConfig cfg = make_auto_policy(0.05);
        cfg.adaptive_max_search_bytes = 1u;
        KvCodecBlockStats st;
        KvCodecStatus rc = KvCodecStatus::Ok;
        CHECK(!encode_block(cfg, raw, kTokens, &st, &rc).empty());
        CHECK(rc == KvCodecStatus::Ok);
        CHECK(st.auto_candidates_evaluated == 1u);
    }
    // A candidate cap larger than the mask evaluates the whole mask.
    {
        KvCodecPolicyConfig cfg = make_auto_policy(
                0.05, kAdaptiveCandidateKvmp8 | kAdaptiveCandidateCkv2);
        KvCodecBlockStats st;
        KvCodecStatus rc = KvCodecStatus::Ok;
        CHECK(!encode_block(cfg, raw, kTokens, &st, &rc).empty());
        CHECK(rc == KvCodecStatus::Ok);
        CHECK(st.auto_candidates_evaluated == 2u);
    }
    // Per-block byte budget rejects oversized blocks typed.
    {
        KvCodecPolicyConfig cfg = make_auto_policy(0.05);
        cfg.adaptive_max_block_bytes = 16u;
        KvCodecBlockStats st;
        KvCodecStatus rc = KvCodecStatus::Ok;
        CHECK(encode_block(cfg, raw, kTokens, &st, &rc).empty());
        CHECK(rc == KvCodecStatus::UnsupportedConfig);
        CHECK(st.status == KvCodecStatus::UnsupportedConfig);
    }
}

void test_ring_identity_determinism() {
    std::printf("[SECTION] ring_identity_determinism\n");

    constexpr uint32_t kTokens = 16u;
    constexpr uint32_t kDim = 64u;
    std::vector<std::vector<uint8_t>> raw(4u);
    raw[0] = floats_to_le_bytes(make_low_rank_kv(kTokens, kDim, 11u));
    raw[1] = floats_to_le_bytes(make_sparse_kv(kTokens, kDim, 12u));
    raw[2] = floats_to_le_bytes(make_captured_kv(kTokens, kDim, 13u));
    raw[3] = floats_to_le_bytes(make_isotropic_kv(kTokens, kDim, 14u));

    const KvCodecPolicyConfig policy = make_auto_policy(
            0.05,
            kAdaptiveCandidateKvmp8 | kAdaptiveCandidateKvmp4 |
            kAdaptiveCandidateKvre8 | kAdaptiveCandidateKvre4 |
            kAdaptiveCandidateKvql8 | kAdaptiveCandidateKvql4 |
            kAdaptiveCandidateAstr | kAdaptiveCandidateCkv2,
            /*prefer_quality=*/false);

    MultiTurnKvRing ring;
    CHECK(ring.init(16u, 48u) == 0);
    CHECK(ring.configure_codec_policy(policy) == 0);
    for (uint32_t t = 0; t < 4u; ++t) {
        CHECK(ring.push_turn_kv(t, kTokens, false, raw[t]) ==
              KvCodecStatus::Ok);
    }
    std::vector<uint32_t> spilled;
    CHECK(ring.spill_cold_with_status(spilled) == KvCodecStatus::Ok);
    CHECK(spilled.size() == 2u);
    CHECK(spilled.size() == 2u && spilled[0] == 0u && spilled[1] == 1u);

    for (uint32_t id : spilled) {
        const TurnEntry * e = ring.find_turn(id);
        CHECK(e != nullptr);
        if (!e) continue;
        CHECK(e->is_cold);
        CHECK(e->cold_auto_selected);
        CHECK(e->cold_auto_candidates == 8u);
        CHECK(e->cold_auto_plan_digest != 0u);
        CHECK(e->cold_auto_selected_codec == e->cold_codec);
        CHECK(e->cold_auto_candidate_index < e->cold_auto_candidates);
        CHECK(e->cold_raw_bytes == raw[id].size());
        CHECK(e->cold_residual_bound_satisfied);

        // The ring wire is exactly the direct block-policy wire.
        KvCodecBlockStats direct;
        KvCodecStatus direct_rc = KvCodecStatus::Ok;
        const std::vector<uint8_t> direct_wire =
                encode_block(policy, raw[id], kTokens, &direct, &direct_rc);
        CHECK(direct_rc == KvCodecStatus::Ok);
        CHECK(e->cold_ckv2 == direct_wire);
        CHECK(e->cold_auto_plan_digest == direct.auto_plan_digest);

        std::vector<uint8_t> back;
        CHECK(ring.restore_turn_status(id, back) == KvCodecStatus::Ok);
        CHECK(back.size() == raw[id].size());
        if (e->cold_lossless) {
            CHECK(back == raw[id]);
        } else {
            const double err = rel_frob_error_bytes(raw[id], back);
            CHECK(std::isfinite(err));
            CHECK(err <= 0.05 + 1e-9);
            CHECK(std::fabs(err - e->cold_rel_frobenius_error) <= 1e-9);
        }
    }
    // Hot turns stay bit-exact.
    for (uint32_t t = 2u; t < 4u; ++t) {
        std::vector<uint8_t> back;
        CHECK(ring.restore_turn_status(t, back) == KvCodecStatus::Ok);
        CHECK(back == raw[t]);
    }

    const MultiTurnKvStats st = ring.stats();
    CHECK(st.codec_policy == KvCodecPolicy::AdaptiveAuto);
    CHECK(st.last_codec_status == KvCodecStatus::Ok);
    CHECK(st.auto_turns == 2u);
    CHECK(st.auto_candidates_evaluated == 16u);
    CHECK(st.auto_plan_changes == 2u); // distinct per-block plans
    CHECK(st.cold_turns == 2u);
    CHECK(st.cold_bytes > 0u);
    CHECK(st.cold_raw_bytes == raw[0].size() + raw[1].size());

    // Determinism across independent rings.
    MultiTurnKvRing ring2;
    CHECK(ring2.init(16u, 48u) == 0);
    CHECK(ring2.configure_codec_policy(policy) == 0);
    for (uint32_t t = 0; t < 4u; ++t) {
        CHECK(ring2.push_turn_kv(t, kTokens, false, raw[t]) ==
              KvCodecStatus::Ok);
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
            CHECK(e1->cold_auto_plan_digest == e2->cold_auto_plan_digest);
            CHECK(e1->cold_auto_selected_codec == e2->cold_auto_selected_codec);
            CHECK(e1->cold_rel_frobenius_error ==
                  e2->cold_rel_frobenius_error);
        }
        std::vector<uint8_t> r1, r2;
        CHECK(ring.restore_turn(id, r1) == 0);
        CHECK(ring2.restore_turn(id, r2) == 0);
        CHECK(r1 == r2);
    }
    const MultiTurnKvStats st2 = ring2.stats();
    CHECK(st2.cold_bytes == st.cold_bytes);
    CHECK(st2.auto_candidates_evaluated == st.auto_candidates_evaluated);
    CHECK(st2.auto_plan_changes == st.auto_plan_changes);
}

void test_tamper_and_metadata_mismatch() {
    std::printf("[SECTION] tamper_and_metadata_mismatch\n");

    constexpr uint32_t kTokens = 16u;
    constexpr uint32_t kDim = 64u;
    const std::vector<uint8_t> raw =
            floats_to_le_bytes(make_low_rank_kv(kTokens, kDim, 5u));
    const KvCodecPolicyConfig policy = make_auto_policy(0.05);

    MultiTurnKvRing ring;
    CHECK(ring.init(16u, 16u) == 0);
    CHECK(ring.configure_codec_policy(policy) == 0);
    CHECK(ring.push_turn_kv(0u, kTokens, false, raw) == KvCodecStatus::Ok);
    std::vector<uint32_t> spilled;
    CHECK(ring.spill_cold_with_status(spilled) == KvCodecStatus::Ok);
    CHECK(spilled.size() == 1u);

    TurnEntry * victim = ring.find_turn_mut(0u);
    CHECK(victim != nullptr);
    if (!victim) return;
    CHECK(victim->cold_auto_selected);

    // Wire tamper at header/payload/tail offsets fails closed with no output.
    {
        const std::vector<uint8_t> saved = victim->cold_ckv2;
        const size_t offsets[] = { 0u, 1u, 4u, 8u, 16u, 24u, 32u,
                                   saved.size() / 2u, saved.size() - 1u };
        for (size_t off : offsets) {
            victim->cold_ckv2[off] ^= 0x01u;
            std::vector<uint8_t> bad;
            const KvCodecStatus rc = ring.restore_turn_status(0u, bad);
            CHECK_MSG(rc != KvCodecStatus::Ok,
                      "tampered auto wire must fail closed");
            CHECK(bad.empty());
            CHECK(nodata_reason(rc));
            victim->cold_ckv2[off] ^= 0x01u;
        }
        victim->cold_ckv2.resize(saved.size() - 1u);
        {
            std::vector<uint8_t> bad;
            CHECK(ring.restore_turn_status(0u, bad) != KvCodecStatus::Ok);
            CHECK(bad.empty());
        }
        victim->cold_ckv2 = saved;
        victim->cold_ckv2.push_back(0u);
        {
            std::vector<uint8_t> bad;
            CHECK(ring.restore_turn_status(0u, bad) != KvCodecStatus::Ok);
            CHECK(bad.empty());
        }
        victim->cold_ckv2 = saved;
    }

    // Metadata mismatch: every recorded auto field is part of the identity.
    {
        const KvCodecPolicy saved_codec = victim->cold_codec;
        victim->cold_codec = (saved_codec == KvCodecPolicy::KvMixedPrecision)
                ? KvCodecPolicy::KvRotEntropy
                : KvCodecPolicy::KvMixedPrecision;
        std::vector<uint8_t> bad;
        CHECK(ring.restore_turn_status(0u, bad) ==
              KvCodecStatus::MetadataMismatch);
        CHECK(bad.empty());
        victim->cold_codec = saved_codec;

        const KvCodecPolicy saved_sel = victim->cold_auto_selected_codec;
        victim->cold_auto_selected_codec =
                (saved_sel == KvCodecPolicy::KvMixedPrecision)
                ? KvCodecPolicy::KvRotEntropy
                : KvCodecPolicy::KvMixedPrecision;
        CHECK(ring.restore_turn_status(0u, bad) ==
              KvCodecStatus::MetadataMismatch);
        CHECK(bad.empty());
        victim->cold_auto_selected_codec = saved_sel;

        const uint32_t saved_count = victim->cold_auto_candidates;
        victim->cold_auto_candidates = 0u;
        CHECK(ring.restore_turn_status(0u, bad) ==
              KvCodecStatus::MetadataMismatch);
        CHECK(bad.empty());
        victim->cold_auto_candidates = saved_count;

        const uint64_t saved_digest = victim->cold_auto_plan_digest;
        victim->cold_auto_plan_digest = 0u;
        CHECK(ring.restore_turn_status(0u, bad) ==
              KvCodecStatus::MetadataMismatch);
        CHECK(bad.empty());
        victim->cold_auto_plan_digest = saved_digest;

        const uint8_t saved_idx = victim->cold_auto_candidate_index;
        victim->cold_auto_candidate_index =
                static_cast<uint8_t>(victim->cold_auto_candidates);
        CHECK(ring.restore_turn_status(0u, bad) ==
              KvCodecStatus::MetadataMismatch);
        CHECK(bad.empty());
        victim->cold_auto_candidate_index = saved_idx;

        victim->cold_auto_selected = false; // presence inconsistency
        CHECK(ring.restore_turn_status(0u, bad) ==
              KvCodecStatus::MetadataMismatch);
        CHECK(bad.empty());
        victim->cold_auto_selected = true;

        const uint8_t saved_bits = victim->cold_bits;
        victim->cold_bits = static_cast<uint8_t>(saved_bits ^ 0x01u);
        CHECK(ring.restore_turn_status(0u, bad) ==
              KvCodecStatus::MetadataMismatch);
        CHECK(bad.empty());
        victim->cold_bits = saved_bits;

        const double saved_err = victim->cold_rel_frobenius_error;
        victim->cold_rel_frobenius_error = victim->cold_error_budget + 1.0;
        CHECK(ring.restore_turn_status(0u, bad) ==
              KvCodecStatus::MetadataMismatch);
        CHECK(bad.empty());
        victim->cold_rel_frobenius_error = saved_err;
    }

    // Metadata is intact again: restore succeeds.
    {
        std::vector<uint8_t> good;
        CHECK(ring.restore_turn_status(0u, good) == KvCodecStatus::Ok);
        CHECK(good.size() == raw.size());
        CHECK(rel_frob_error_bytes(raw, good) <= 0.05 + 1e-9);
    }

    // raw_sha256 tamper on a lossless auto turn (CKV2 chosen) is typed.
    {
        MultiTurnKvRing lring;
        CHECK(lring.init(16u, 16u) == 0);
        KvCodecPolicyConfig lossless = make_auto_policy(
                0.0, kAdaptiveCandidateCkv2);
        CHECK(lring.configure_codec_policy(lossless) == 0);
        CHECK(lring.push_turn_kv(0u, kTokens, false, raw) ==
              KvCodecStatus::Ok);
        std::vector<uint32_t> lspilled;
        CHECK(lring.spill_cold_with_status(lspilled) == KvCodecStatus::Ok);
        TurnEntry * lv = lring.find_turn_mut(0u);
        CHECK(lv != nullptr);
        if (lv) {
            CHECK(lv->cold_auto_selected);
            CHECK(lv->cold_codec == KvCodecPolicy::Ckv2Lossless);
            const std::string saved = lv->raw_sha256;
            lv->raw_sha256[0] = (lv->raw_sha256[0] == '0') ? '1' : '0';
            std::vector<uint8_t> bad;
            CHECK(lring.restore_turn_status(0u, bad) ==
                  KvCodecStatus::TamperDetected);
            CHECK(bad.empty());
            lv->raw_sha256 = saved;
            std::vector<uint8_t> good;
            CHECK(lring.restore_turn_status(0u, good) == KvCodecStatus::Ok);
            CHECK(good == raw);
        }
    }
}

void test_prior_arms_and_default_behavior_unchanged() {
    std::printf("[SECTION] prior_arms_and_default_behavior_unchanged\n");

    constexpr uint32_t kTokens = 16u;
    constexpr uint32_t kDim = 64u;
    const std::vector<uint8_t> raw =
            floats_to_le_bytes(make_low_rank_kv(kTokens, kDim, 6u));

    // Default CKV2 wire is byte-identical to the direct CKV2 encoder.
    {
        std::vector<uint8_t> direct;
        CHECK(cyber_llama::kv::ckv2_compress_bytes(
                      raw.data(), raw.size(), direct) == 0);
        KvCodecPolicyConfig def;
        KvCodecBlockStats st;
        KvCodecStatus rc = KvCodecStatus::Ok;
        const std::vector<uint8_t> wire = encode_block(def, raw, kTokens, &st, &rc);
        CHECK(rc == KvCodecStatus::Ok);
        CHECK(wire == direct);
        CHECK(st.codec == KvCodecPolicy::Ckv2Lossless);
        CHECK(!st.auto_selected);
        CHECK(st.auto_candidates_evaluated == 0u);
    }

    // A fixed KVMP arm produces exactly the same wire as the KVMP candidate
    // inside the auto search (the search does not alter the codec wire).
    {
        KvCodecPolicyConfig fixed = make_auto_policy(0.05);
        fixed.codec = KvCodecPolicy::KvMixedPrecision;
        fixed.kvmp.max_rel_error = 0.05;
        KvCodecBlockStats fst;
        KvCodecStatus frc = KvCodecStatus::Ok;
        const std::vector<uint8_t> fixed_wire =
                encode_block(fixed, raw, kTokens, &fst, &frc);
        CHECK(frc == KvCodecStatus::Ok);

        KvCodecPolicyConfig auto_cfg = fixed;
        auto_cfg.codec = KvCodecPolicy::AdaptiveAuto;
        auto_cfg.adaptive_candidates = kAdaptiveCandidateKvmp8;
        KvCodecBlockStats ast;
        KvCodecStatus arc = KvCodecStatus::Ok;
        const std::vector<uint8_t> auto_wire =
                encode_block(auto_cfg, raw, kTokens, &ast, &arc);
        CHECK(arc == KvCodecStatus::Ok);
        CHECK(ast.auto_selected);
        CHECK(ast.codec == KvCodecPolicy::KvMixedPrecision);
        CHECK(auto_wire == fixed_wire);
    }
}

} // namespace

int main() {
    std::printf("== horizon R345 adaptive auto KV policy arm tests ==\n");
    test_policy_identity_and_validation();
    test_auto_selects_kvmp_at_tight_budget();
    test_auto_selects_kvre_or_kvql_at_8bit();
    test_auto_beats_fixed_arm_mixed();
    test_isotropic_honest_parity();
    test_unsatisfiable_budget_typed_and_fallback();
    test_work_budgets_and_candidate_cap();
    test_ring_identity_determinism();
    test_tamper_and_metadata_mismatch();
    test_prior_arms_and_default_behavior_unchanged();
    std::printf("== SUMMARY: passed=%d failed=%d ==\n", g_tr.passed, g_tr.failed);
    return g_tr.failed == 0 ? 0 : 1;
}
