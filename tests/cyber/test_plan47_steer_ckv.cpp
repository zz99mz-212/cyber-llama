// SPDX-License-Identifier: MIT
// Provenance-Declaration: cyber-llama fork addition (commit 128a487c7, module plan47_steer_ckv; rights MIT-llama-fork; base LICENSE MIT, NOTICE.cyber.md).
// Origin: original-invention.
// Clean-room: authored for cyber-llama from published algorithms, standard mathematics, public specifications and concept-level design notes; no third-party or sibling-repository code copied (NOTICE.cyber.md section 2).
// Provenance note: author declaration observed on disk; not an independent legal attestation.
// Standalone C++17 unit test for Plan 47 L4/L6:
//   - latent-geometry principal-subspace steering (norm cap, hidden projection,
//     reorthogonalization, finite guards, typed fail-closed controls),
//   - the beyond_ar subspace cvec dense-layout seam (pure builder, no context),
//   - the rank-adaptive MPS policy (spectrum / effective dimension / token
//     budget, bounded rank, typed NODATA:rank-policy-* reasons),
//   - the long-horizon CKV policy hook (round-trip error/memory bound, CKV2
//     fallback control, typed rank-policy refusal, ring spill/restore).
// Zero external test framework dependencies.

#include "cyber_llama/beyond_ar.hpp"
#include "cyber_llama/latent_geometry.hpp"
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

using namespace cyber_llama::geometry;

uint64_t g_lcg = 0x123456789ABCDEF0ULL;
double next_unit() {
    g_lcg = g_lcg * 6364136223846793005ULL + 1442695040888963407ULL;
    return static_cast<double>(g_lcg >> 11) * (1.0 / 9007199254740992.0);
}
float next_val(float lo, float hi) {
    return static_cast<float>(lo + (hi - lo) * next_unit());
}

std::vector<float> make_lowrank_block(
        uint32_t tokens, uint32_t dim, uint32_t true_rank,
        const std::vector<float> & svals) {
    std::vector<float> left(static_cast<size_t>(tokens) * true_rank);
    std::vector<float> right(static_cast<size_t>(true_rank) * dim);
    for (float & v : left)  v = next_val(-1.0f, 1.0f);
    for (float & v : right) v = next_val(-1.0f, 1.0f);
    std::vector<float> a(static_cast<size_t>(tokens) * dim, 0.0f);
    for (uint32_t i = 0; i < tokens; ++i) {
        for (uint32_t j = 0; j < dim; ++j) {
            double s = 0.0;
            for (uint32_t k = 0; k < true_rank; ++k) {
                s += static_cast<double>(left[static_cast<size_t>(i) * true_rank + k]) *
                     static_cast<double>(svals[k]) *
                     static_cast<double>(right[static_cast<size_t>(k) * dim + j]);
            }
            a[static_cast<size_t>(i) * dim + j] = static_cast<float>(s);
        }
    }
    return a;
}

std::vector<uint8_t> to_bytes(const std::vector<float> & a) {
    std::vector<uint8_t> b(a.size() * sizeof(float));
    if (!a.empty()) {
        std::memcpy(b.data(), a.data(), b.size());
    }
    return b;
}

double rel_frob(const std::vector<float> & a, const std::vector<uint8_t> & out) {
    if (out.size() != a.size() * sizeof(float)) {
        return std::numeric_limits<double>::infinity();
    }
    std::vector<float> b(a.size());
    std::memcpy(b.data(), out.data(), out.size());
    double num = 0.0;
    double den = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double d = static_cast<double>(a[i]) - static_cast<double>(b[i]);
        num += d * d;
        den += static_cast<double>(a[i]) * static_cast<double>(a[i]);
    }
    return std::sqrt(num) / std::max(std::sqrt(den), 1e-30);
}

// ---------------------------------------------------------------------------
// 1. Geometry subspace steering
// ---------------------------------------------------------------------------
void test_subspace_steering() {
    constexpr uint32_t d = 6;
    const float basis[2 * d] = {1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
                                0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    const float hidden[d]    = {1.0f, 2.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    const float direction[d] = {3.0f, 4.0f, 5.0f, 0.0f, 0.0f, 0.0f};
    const double hidden_norm = std::sqrt(5.0);

    SubspaceSteerConfig cfg;
    cfg.max_norm_ratio = 0.05;

    SubspaceSteerResult res;
    std::vector<float> delta;
    CHECK(subspace_steer_direction(
                  direction, d, basis, 2u, hidden, d, cfg, delta, res) ==
          GeometryStatus::Ok);
    CHECK(res.effective_rank == 2u);
    CHECK(res.clamped);
    CHECK(res.dims == d && res.basis_count == 2u);
    CHECK(delta.size() == d && delta[2] == 0.0f && delta[3] == 0.0f &&
          delta[4] == 0.0f && delta[5] == 0.0f);
    double nrm = 0.0;
    for (float f : delta) nrm += static_cast<double>(f) * static_cast<double>(f);
    nrm = std::sqrt(nrm);
    CHECK(nrm > 0.0 && nrm <= 0.05 * hidden_norm + 1e-9);
    CHECK(std::fabs(res.norm_ratio - 0.05) < 1e-6);
    CHECK(res.max_hidden_cosine < 1e-6);
    CHECK(std::fabs(res.residual_fraction - std::sqrt(0.5)) < 1e-6);
    // Analytic delta: proj (3,4) minus 2.2*h = (0.8,-0.4), scaled to the cap.
    const double scale = 0.05 * hidden_norm / std::sqrt(0.8);
    CHECK(std::fabs(static_cast<double>(delta[0]) - 0.8 * scale) < 1e-6);
    CHECK(std::fabs(static_cast<double>(delta[1]) + 0.4 * scale) < 1e-6);

    // Determinism: bit-identical repeat.
    SubspaceSteerResult res2;
    std::vector<float> delta2;
    CHECK(subspace_steer_direction(
                  direction, d, basis, 2u, hidden, d, cfg, delta2, res2) ==
          GeometryStatus::Ok);
    CHECK(delta == delta2 && res.applied_norm == res2.applied_norm);

    // Without hidden projection the direction keeps its hidden component.
    SubspaceSteerConfig no_expel = cfg;
    no_expel.project_out_hidden = false;
    SubspaceSteerResult res3;
    std::vector<float> delta3;
    CHECK(subspace_steer_direction(
                  direction, d, basis, 2u, hidden, d, no_expel, delta3, res3) ==
          GeometryStatus::Ok);
    CHECK(res3.max_hidden_cosine > 0.9);
    CHECK(res3.projected_norm > res.projected_norm);

    // Disabled control: no-op, zero delta.
    SubspaceSteerConfig off = cfg;
    off.enabled = false;
    SubspaceSteerResult res_off;
    std::vector<float> delta_off;
    CHECK(subspace_steer_direction(
                  direction, d, basis, 2u, hidden, d, off, delta_off, res_off) ==
          GeometryStatus::Ok);
    CHECK(res_off.disabled);
    CHECK(delta_off.size() == d);
    bool all_zero = true;
    for (float f : delta_off) all_zero = all_zero && (f == 0.0f);
    CHECK(all_zero && res_off.applied_norm == 0.0);

    // Zero cap is a control, not a failure: clamped to zero.
    SubspaceSteerConfig zero_cap = cfg;
    zero_cap.max_norm_ratio = 0.0;
    SubspaceSteerResult res_cap;
    std::vector<float> delta_cap;
    CHECK(subspace_steer_direction(
                  direction, d, basis, 2u, hidden, d, zero_cap, delta_cap, res_cap) ==
          GeometryStatus::Ok);
    CHECK(res_cap.clamped && res_cap.applied_norm == 0.0);

    // Direction orthogonal to the subspace: typed no-op, never a silent steer.
    const float orthogonal_dir[d] = {0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f};
    SubspaceSteerResult res_zp;
    std::vector<float> delta_zp;
    CHECK(subspace_steer_direction(
                  orthogonal_dir, d, basis, 2u, hidden, d, cfg, delta_zp, res_zp) ==
          GeometryStatus::Ok);
    CHECK(res_zp.zero_projection && res_zp.applied_norm == 0.0);

    // Typed failures.
    const float zero_dir[d] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    SubspaceSteerResult res_bad;
    std::vector<float> delta_bad;
    CHECK(subspace_steer_direction(
                  zero_dir, d, basis, 2u, hidden, d, cfg, delta_bad, res_bad) ==
          GeometryStatus::Degenerate);
    CHECK(std::string(geometry_status_reason(GeometryStatus::Degenerate)) ==
          "NODATA:degenerate");

    float nan_dir[d] = {3.0f, 4.0f, 5.0f, 0.0f, 0.0f, 0.0f};
    nan_dir[0] = std::numeric_limits<float>::quiet_NaN();
    CHECK(subspace_steer_direction(
                  nan_dir, d, basis, 2u, hidden, d, cfg, delta_bad, res_bad) ==
          GeometryStatus::NonFiniteInput);
    CHECK(subspace_steer_direction(
                  nullptr, d, basis, 2u, hidden, d, cfg, delta_bad, res_bad) ==
          GeometryStatus::InvalidArgument);
    CHECK(subspace_steer_direction(
                  direction, d, basis, 2u, hidden, d - 1u, cfg, delta_bad, res_bad) ==
          GeometryStatus::InvalidArgument);
    CHECK(subspace_steer_direction(
                  direction, d, basis, 0u, hidden, d, cfg, delta_bad, res_bad) ==
          GeometryStatus::EmptyInput);
    // basis_count > dims is invalid (8 rows in R^6).
    std::vector<float> wide_basis(8u * d, 0.0f);
    CHECK(subspace_steer_direction(
                  direction, d, wide_basis.data(), 8u, hidden, d, cfg,
                  delta_bad, res_bad) == GeometryStatus::InvalidArgument);

    // Duplicate basis rows collapse to rank 1 instead of double counting.
    const float dup_basis[2 * d] = {1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
                                    1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    SubspaceSteerResult res_dup;
    std::vector<float> delta_dup;
    CHECK(subspace_steer_direction(
                  direction, d, dup_basis, 2u, hidden, d, cfg, delta_dup, res_dup) ==
          GeometryStatus::Ok);
    CHECK(res_dup.effective_rank == 1u);
}

// ---------------------------------------------------------------------------
// 2. beyond_ar subspace cvec dense-layout seam (pure builder, no context)
// ---------------------------------------------------------------------------
void test_beyond_ar_subspace_seam() {
    using cyber_llama::beyond_ar::SubspaceCvecResult;
    using cyber_llama::beyond_ar::subspace_cvec_build_dense;

    constexpr int32_t n_embd = 8;
    constexpr int32_t il_start = 1;
    constexpr int32_t il_end = 2;
    constexpr size_t len = 2u * static_cast<size_t>(n_embd);

    std::vector<float> basis(2u * n_embd, 0.0f);
    basis[0] = 1.0f;
    basis[n_embd + 1] = 1.0f;

    std::vector<float> direction(len, 0.0f);
    direction[0] = 3.0f; direction[1] = 4.0f;       // slice 0
    direction[n_embd + 0] = 1.0f;                   // slice 1

    std::vector<float> hidden(len, 0.0f);
    hidden[0] = 1.0f; hidden[1] = 2.0f;             // slice 0
    hidden[n_embd + 1] = 2.0f;                      // slice 1

    std::vector<float> dense;
    SubspaceCvecResult out;
    CHECK(subspace_cvec_build_dense(
                  basis.data(), 2u, direction.data(), hidden.data(), len,
                  n_embd, il_start, il_end, 0.1, dense, &out) == 0);
    CHECK(dense.size() == static_cast<size_t>(il_end) * n_embd);
    CHECK(out.effective_rank == 2u);
    CHECK(out.clamped);
    CHECK(out.max_hidden_cosine < 1e-6);
    // Slice 0 -> layer 1 at [0,8), slice 1 -> layer 2 at [8,16).
    CHECK(dense[0] > 0.0f && dense[1] < 0.0f);
    CHECK(dense[static_cast<size_t>(n_embd)] > 0.0f);
    double n0 = 0.0;
    for (int32_t i = 0; i < n_embd; ++i) {
        n0 += static_cast<double>(dense[i]) * static_cast<double>(dense[i]);
    }
    CHECK(std::sqrt(n0) <= 0.1 * std::sqrt(5.0) + 1e-6);
    double n1 = 0.0;
    for (int32_t i = 0; i < n_embd; ++i) {
        const double f = static_cast<double>(dense[static_cast<size_t>(n_embd) + i]);
        n1 += f * f;
    }
    CHECK(std::fabs(std::sqrt(n1) - 0.2) < 1e-6); // cap 0.1 * ||hidden||=2

    // Determinism.
    std::vector<float> dense2;
    CHECK(subspace_cvec_build_dense(
                  basis.data(), 2u, direction.data(), hidden.data(), len,
                  n_embd, il_start, il_end, 0.1, dense2, nullptr) == 0);
    CHECK(dense == dense2);

    // Fully orthogonalized-away direction is a hard failure (-4).
    std::vector<float> orth_dir(len, 0.0f);
    orth_dir[5] = 1.0f;
    orth_dir[n_embd + 5] = 1.0f;
    CHECK(subspace_cvec_build_dense(
                  basis.data(), 2u, orth_dir.data(), hidden.data(), len,
                  n_embd, il_start, il_end, 0.1, dense, &out) == -4);
    CHECK(dense.empty());

    // Invalid shapes/config.
    CHECK(subspace_cvec_build_dense(
                  basis.data(), 0u, direction.data(), hidden.data(), len,
                  n_embd, il_start, il_end, 0.1, dense, &out) == -2);
    CHECK(subspace_cvec_build_dense(
                  basis.data(), 2u, direction.data(), hidden.data(), len,
                  n_embd, il_start, 0, 0.1, dense, &out) == -2);
    CHECK(subspace_cvec_build_dense(
                  nullptr, 2u, direction.data(), hidden.data(), len,
                  n_embd, il_start, il_end, 0.1, dense, &out) == -1);
    std::vector<float> nan_dir = direction;
    nan_dir[0] = std::numeric_limits<float>::quiet_NaN();
    CHECK(subspace_cvec_build_dense(
                  basis.data(), 2u, nan_dir.data(), hidden.data(), len,
                  n_embd, il_start, il_end, 0.1, dense, &out) == -2);
}

// ---------------------------------------------------------------------------
// 3. Rank-adaptive MPS policy
// ---------------------------------------------------------------------------
void test_rank_policy() {
    using cyber_llama::mps::MpsRankDecision;
    using cyber_llama::mps::MpsRankPolicyConfig;
    using cyber_llama::mps::MpsRankPolicyStatus;
    using cyber_llama::mps::mps_choose_rank_from_effective_dim;
    using cyber_llama::mps::mps_choose_rank_from_spectrum;
    using cyber_llama::mps::mps_choose_rank_from_tokens;
    using cyber_llama::mps::mps_rank_policy_reason;

    CHECK(std::string(mps_rank_policy_reason(MpsRankPolicyStatus::Ok)) == "OK");
    CHECK(std::string(mps_rank_policy_reason(
                  MpsRankPolicyStatus::InsufficientTokens)) ==
          "NODATA:rank-policy-insufficient-tokens");

    MpsRankPolicyConfig cfg;
    cfg.min_rank = 1u;
    cfg.max_rank = 8u;
    cfg.max_rel_error = 0.2;
    cfg.max_rank_ratio = 1.0;
    CHECK(cyber_llama::mps::mps_rank_policy_config_valid(cfg));

    const double spec[3] = {6.0, 4.0, 2.5}; // energies 36, 16, 6.25
    MpsRankDecision dec = mps_choose_rank_from_spectrum(spec, 3u, cfg);
    CHECK(dec.status == MpsRankPolicyStatus::Ok);
    CHECK(dec.rank == 3u && dec.error_certified && dec.adaptive);
    CHECK(dec.rank <= dec.rank_cap && dec.rank_cap <= cfg.max_rank);
    CHECK(dec.predicted_rel_error <= cfg.max_rel_error);
    CHECK(dec.retained_energy_ratio > 0.999);

    MpsRankPolicyConfig loose = cfg;
    loose.max_rel_error = 0.35; // sqrt(6.25/58.25) = 0.327 <= 0.35
    dec = mps_choose_rank_from_spectrum(spec, 3u, loose);
    CHECK(dec.status == MpsRankPolicyStatus::Ok && dec.rank == 2u);

    MpsRankPolicyConfig tight = cfg;
    tight.max_rank = 2u;
    dec = mps_choose_rank_from_spectrum(spec, 3u, tight);
    CHECK(dec.status == MpsRankPolicyStatus::RankUnachievable);
    CHECK(std::string(mps_rank_policy_reason(dec.status)) ==
          "NODATA:rank-policy-unachievable");

    // Ratio cap binds on the block shape.
    MpsRankPolicyConfig ratio = cfg;
    ratio.tokens = 8u;
    ratio.dim = 8u;
    ratio.max_rank_ratio = 0.25; // cap = 2
    dec = mps_choose_rank_from_spectrum(spec, 3u, ratio);
    CHECK(dec.status == MpsRankPolicyStatus::RankUnachievable);
    CHECK(dec.rank_cap == 2u);

    // Unsorted spectrum is sorted on a copy; deterministic repeat.
    const double unsorted[3] = {2.5, 6.0, 4.0};
    const MpsRankDecision det1 = mps_choose_rank_from_spectrum(unsorted, 3u, cfg);
    const MpsRankDecision det2 = mps_choose_rank_from_spectrum(unsorted, 3u, cfg);
    CHECK(det1.status == MpsRankPolicyStatus::Ok && det1.rank == 3u);
    CHECK(det1.rank == det2.rank &&
          det1.predicted_rel_error == det2.predicted_rel_error);

    // Geometry effective dimension path.
    MpsRankPolicyConfig geom = cfg;
    geom.effective_dim = 2.3;
    dec = mps_choose_rank_from_effective_dim(2.3, geom);
    CHECK(dec.status == MpsRankPolicyStatus::Ok && dec.rank == 3u);
    CHECK(!dec.error_certified);
    geom.max_rank = 2u;
    dec = mps_choose_rank_from_effective_dim(2.3, geom);
    CHECK(dec.status == MpsRankPolicyStatus::Ok && dec.rank == 2u);
    dec = mps_choose_rank_from_effective_dim(0.0, geom);
    CHECK(dec.status == MpsRankPolicyStatus::NoSpectrum);

    // Token-budget path.
    MpsRankPolicyConfig tok = cfg;
    tok.max_rank = 8u;
    tok.max_rank_ratio = 0.5;
    dec = mps_choose_rank_from_tokens(16u, 12u, tok);
    CHECK(dec.status == MpsRankPolicyStatus::Ok);
    CHECK(dec.rank == 6u && dec.rank_cap == 6u);
    dec = mps_choose_rank_from_tokens(0u, 12u, tok);
    CHECK(dec.status == MpsRankPolicyStatus::InsufficientTokens);
    MpsRankPolicyConfig small = tok;
    small.max_rank = 32u;
    small.min_rank = 20u;
    dec = mps_choose_rank_from_tokens(16u, 12u, small);
    CHECK(dec.status == MpsRankPolicyStatus::InsufficientTokens);
    CHECK(std::string(mps_rank_policy_reason(dec.status)) ==
          "NODATA:rank-policy-insufficient-tokens");

    // Degenerate / empty / invalid.
    dec = mps_choose_rank_from_spectrum(nullptr, 0u, cfg);
    CHECK(dec.status == MpsRankPolicyStatus::NoSpectrum);
    const double zeros[2] = {0.0, 0.0};
    dec = mps_choose_rank_from_spectrum(zeros, 2u, cfg);
    CHECK(dec.status == MpsRankPolicyStatus::Degenerate);
    const double nan_spec[2] = {1.0, std::numeric_limits<double>::quiet_NaN()};
    dec = mps_choose_rank_from_spectrum(nan_spec, 2u, cfg);
    CHECK(dec.status == MpsRankPolicyStatus::Degenerate);
    MpsRankPolicyConfig invalid = cfg;
    invalid.max_rel_error = 0.0;
    CHECK(!cyber_llama::mps::mps_rank_policy_config_valid(invalid));
    dec = mps_choose_rank_from_spectrum(spec, 3u, invalid);
    CHECK(dec.status == MpsRankPolicyStatus::InvalidArgument);
}

// ---------------------------------------------------------------------------
// 4. Long-horizon CKV rank-adaptive hook
// ---------------------------------------------------------------------------
void test_ckv_rank_adaptive_hook() {
    using cyber_llama::horizon::KvCodecBlockStats;
    using cyber_llama::horizon::KvCodecPolicy;
    using cyber_llama::horizon::KvCodecPolicyConfig;
    using cyber_llama::horizon::KvCodecStatus;
    using cyber_llama::mps::MpsRankPolicyStatus;

    constexpr uint32_t tokens = 16u;
    constexpr uint32_t dim = 12u;
    const std::vector<float> block =
            make_lowrank_block(tokens, dim, 3u, {5.0f, 3.0f, 1.5f});
    const std::vector<uint8_t> raw = to_bytes(block);
    CHECK(!raw.empty());

    // Default fixed path is unchanged: no adaptive flag, no policy status.
    {
        KvCodecPolicyConfig cfg;
        cfg.codec = KvCodecPolicy::MpsLowRank;
        cfg.mps.max_rank = 8u;
        cfg.mps.max_rel_error = 1e-2;
        cfg.mps.power_iters = 48u;
        cfg.min_compression_ratio = 1.0;
        std::vector<uint8_t> wire;
        KvCodecBlockStats st;
        CHECK(cyber_llama::horizon::compress_kv_block_policy(
                      cfg, raw.data(), raw.size(), tokens, wire, &st) ==
              KvCodecStatus::Ok);
        CHECK(!st.rank_adaptive && st.rank_policy_status == MpsRankPolicyStatus::Ok);
        std::vector<uint8_t> back;
        CHECK(cyber_llama::horizon::restore_kv_block_policy(
                      wire.data(), wire.size(), back) == KvCodecStatus::Ok);
        CHECK(rel_frob(block, back) <= cfg.mps.max_rel_error + 1e-3);
    }

    KvCodecPolicyConfig pc;
    pc.codec = KvCodecPolicy::MpsLowRank;
    pc.mps.max_rank = 8u;
    pc.mps.max_rel_error = 1e-2;
    pc.mps.power_iters = 48u;
    pc.mps.lossless_fallback = false;
    pc.min_compression_ratio = 1.0;
    pc.fallback_to_ckv2 = false;
    pc.rank_adaptive = true;
    pc.rank_policy.max_rank = 4u;
    pc.rank_policy.max_rel_error = 0.05;
    pc.rank_policy.max_rank_ratio = 0.5;

    // Adaptive success: bounded rank, bounded error, bounded memory.
    {
        std::vector<uint8_t> wire;
        KvCodecBlockStats st;
        CHECK(cyber_llama::horizon::compress_kv_block_policy(
                      pc, raw.data(), raw.size(), tokens, wire, &st) ==
              KvCodecStatus::Ok);
        CHECK(st.rank_adaptive && st.rank_cap <= 4u);
        CHECK(st.rank_used >= 1u && st.rank_used <= st.rank_cap);
        CHECK(st.wire_bytes == wire.size() && st.wire_bytes < raw.size());
        std::vector<uint8_t> back;
        KvCodecBlockStats rst;
        CHECK(cyber_llama::horizon::restore_kv_block_policy(
                      wire.data(), wire.size(), back, &rst) == KvCodecStatus::Ok);
        CHECK(rel_frob(block, back) <= pc.rank_policy.max_rel_error + 1e-3);
    }

    // Rank cap 1 cannot meet the error bound: typed failure, no wire.
    {
        KvCodecPolicyConfig tight = pc;
        tight.rank_policy.max_rank = 1u;
        std::vector<uint8_t> wire;
        KvCodecBlockStats st;
        CHECK(cyber_llama::horizon::compress_kv_block_policy(
                      tight, raw.data(), raw.size(), tokens, wire, &st) ==
              KvCodecStatus::ErrorBoundNotMet);
        CHECK(wire.empty());
    }

    // Fallback control: impossible ratio -> lossless CKV2, exact restore.
    {
        KvCodecPolicyConfig fb = pc;
        fb.min_compression_ratio = 1.0e6;
        fb.fallback_to_ckv2 = true;
        std::vector<uint8_t> wire;
        KvCodecBlockStats st;
        CHECK(cyber_llama::horizon::compress_kv_block_policy(
                      fb, raw.data(), raw.size(), tokens, wire, &st) ==
              KvCodecStatus::Ok);
        CHECK(st.fallback_used && st.codec == KvCodecPolicy::Ckv2Lossless);
        CHECK(st.fallback_status == KvCodecStatus::RatioNotImproved);
        std::vector<uint8_t> back;
        CHECK(cyber_llama::horizon::restore_kv_block_policy(
                      wire.data(), wire.size(), back) == KvCodecStatus::Ok);
        CHECK(back == raw);
    }

    // Insufficient rank-policy data: typed NODATA, no silent guess.
    {
        KvCodecPolicyConfig bad = pc;
        bad.rank_policy.max_rank = 32u;
        bad.rank_policy.min_rank = 20u; // min(tokens, dim) = 12
        std::vector<uint8_t> wire;
        KvCodecBlockStats st;
        CHECK(cyber_llama::horizon::compress_kv_block_policy(
                      bad, raw.data(), raw.size(), tokens, wire, &st) ==
              KvCodecStatus::RankPolicyNoData);
        CHECK(wire.empty());
        CHECK(st.rank_policy_status == MpsRankPolicyStatus::InsufficientTokens);
        CHECK(std::string(cyber_llama::horizon::kv_codec_status_reason(
                      KvCodecStatus::RankPolicyNoData)) == "NODATA:rank-policy");

        bad.fallback_to_ckv2 = true;
        CHECK(cyber_llama::horizon::compress_kv_block_policy(
                      bad, raw.data(), raw.size(), tokens, wire, &st) ==
              KvCodecStatus::Ok);
        CHECK(st.fallback_used && st.codec == KvCodecPolicy::Ckv2Lossless);
    }

    // Invalid rank policy config is rejected at validation time.
    {
        KvCodecPolicyConfig bad = pc;
        bad.rank_policy.max_rel_error = 0.0;
        std::vector<uint8_t> wire;
        KvCodecBlockStats st;
        CHECK(cyber_llama::horizon::compress_kv_block_policy(
                      bad, raw.data(), raw.size(), tokens, wire, &st) ==
              KvCodecStatus::UnsupportedConfig);
        CHECK(wire.empty());
    }

    // Ring integration: adaptive MPS spill -> restore within the bound.
    {
        using cyber_llama::horizon::MultiTurnKvRing;
        MultiTurnKvRing ring;
        CHECK(ring.init(0u, 0u) == 0);
        CHECK(ring.configure_codec_policy(pc) == 0);
        CHECK(ring.append_turn(1u, tokens, false, raw) == 0);
        std::vector<uint32_t> spilled;
        CHECK(ring.spill_cold_with_status(spilled) == KvCodecStatus::Ok);
        CHECK(spilled.size() == 1u && spilled[0] == 1u);
        const auto st = ring.stats();
        CHECK(st.mps_turns == 1u && st.max_rank_used <= 4u);
        CHECK(st.max_rel_frobenius_error <= pc.rank_policy.max_rel_error + 1e-3);
        std::vector<uint8_t> back;
        CHECK(ring.restore_turn_status(1u, back) == KvCodecStatus::Ok);
        CHECK(rel_frob(block, back) <= pc.rank_policy.max_rel_error + 1e-3);
    }

    // Ring integration: CKV2 fallback is byte-exact.
    {
        using cyber_llama::horizon::MultiTurnKvRing;
        KvCodecPolicyConfig fb = pc;
        fb.min_compression_ratio = 1.0e6;
        fb.fallback_to_ckv2 = true;
        MultiTurnKvRing ring;
        CHECK(ring.init(0u, 0u) == 0);
        CHECK(ring.configure_codec_policy(fb) == 0);
        CHECK(ring.append_turn(2u, tokens, false, raw) == 0);
        std::vector<uint32_t> spilled;
        CHECK(ring.spill_cold_with_status(spilled) == KvCodecStatus::Ok);
        CHECK(spilled.size() == 1u);
        const auto * entry = ring.find_turn(2u);
        CHECK(entry != nullptr && entry->is_cold &&
              entry->cold_codec == KvCodecPolicy::Ckv2Lossless);
        std::vector<uint8_t> back;
        CHECK(ring.restore_turn_status(2u, back) == KvCodecStatus::Ok);
        CHECK(back == raw);
    }
}

} // namespace

int main() {
    test_subspace_steering();
    test_beyond_ar_subspace_seam();
    test_rank_policy();
    test_ckv_rank_adaptive_hook();

    std::printf("test_plan47_steer_ckv: %d passed, %d failed\n",
                g_tr.passed, g_tr.failed);
    return g_tr.failed == 0 ? 0 : 1;
}
