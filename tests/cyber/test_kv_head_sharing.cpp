// Standalone synthetic unit test for the classical cross-head/cross-layer KV
// basis-sharing prototype. Zero external test framework dependencies.
//
// All fixtures are synthetic (deterministic LCG), deliberately generated from
// shared latent token factors plus head-specific coefficients and noise. The
// code is classical CPU numerical linear algebra; no quantum claim is made.

#include "cyber_llama/kv_head_sharing.hpp"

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
                         file, line, expr,
                         msg.empty() ? "" : " -- ", msg.c_str());
        }
    }
};

TestRunner g_tr;

#define CHECK(expr) g_tr.check((expr), #expr, __FILE__, __LINE__)
#define CHECK_MSG(expr, msg) g_tr.check((expr), #expr, __FILE__, __LINE__, (msg))

using namespace cyber_llama::kvshare;

uint64_t g_lcg = 0x193C0FFEE1234567ULL;

double next_unit() {
    g_lcg = g_lcg * 6364136223846793005ULL + 1442695040888963407ULL;
    return static_cast<double>(g_lcg >> 11) * (1.0 / 9007199254740992.0);
}

float next_sym() {
    return static_cast<float>(next_unit() * 2.0 - 1.0);
}

struct Fixture {
    uint32_t heads = 0;
    uint32_t tokens = 0;
    uint32_t dim = 0;
    std::vector<float> blocks;
};

// Synthetic multi-head KV blocks:
//   A_h[t,d] = sum_k Z_group(h)[t,k] * C_h[k,d] + noise
// Clustered heads share the same latent token factors Z_g but have distinct
// head-specific coefficient matrices C_h and head-specific noise.
Fixture make_clustered_fixture(uint32_t H, uint32_t T, uint32_t D,
                               uint32_t latent_rank, uint32_t groups,
                               float noise_scale) {
    Fixture f;
    f.heads = H;
    f.tokens = T;
    f.dim = D;
    f.blocks.assign(static_cast<size_t>(H) * T * D, 0.0f);

    std::vector<float> Z(static_cast<size_t>(groups) * T * latent_rank);
    for (size_t i = 0; i < Z.size(); ++i) Z[i] = next_sym();

    for (uint32_t h = 0; h < H; ++h) {
        const uint32_t g = (groups <= 1) ? 0u : (h % groups);
        std::vector<float> C(static_cast<size_t>(latent_rank) * D);
        for (float & x : C) x = next_sym();
        for (uint32_t t = 0; t < T; ++t) {
            for (uint32_t d = 0; d < D; ++d) {
                double acc = 0.0;
                for (uint32_t k = 0; k < latent_rank; ++k) {
                    acc += static_cast<double>(
                            Z[(static_cast<size_t>(g) * T + t) * latent_rank + k]) *
                           static_cast<double>(C[static_cast<size_t>(k) * D + d]);
                }
                acc += static_cast<double>(noise_scale) * next_sym();
                f.blocks[(static_cast<size_t>(h) * T + t) * D + d] =
                        static_cast<float>(acc);
            }
        }
    }
    return f;
}

double rel_frobenius(const std::vector<float> & ref,
                     const std::vector<float> & got) {
    if (ref.size() != got.size()) return std::numeric_limits<double>::infinity();
    double se = 0.0;
    double sr = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double r = static_cast<double>(ref[i]);
        const double a = static_cast<double>(got[i]);
        se += (r - a) * (r - a);
        sr += r * r;
    }
    if (sr == 0.0) return se == 0.0 ? 0.0 : std::numeric_limits<double>::infinity();
    return std::sqrt(se / sr);
}

double head_rel_error(const Fixture & f, const std::vector<float> & rec,
                      uint32_t h) {
    const size_t n = static_cast<size_t>(f.tokens) * f.dim;
    const size_t off = static_cast<size_t>(h) * n;
    double se = 0.0;
    double sr = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double r = static_cast<double>(f.blocks[off + i]);
        const double a = static_cast<double>(rec[off + i]);
        se += (r - a) * (r - a);
        sr += r * r;
    }
    if (sr == 0.0) return se == 0.0 ? 0.0 : std::numeric_limits<double>::infinity();
    return std::sqrt(se / sr);
}

KvHeadSharingConfig base_cfg(uint32_t rank) {
    KvHeadSharingConfig cfg;
    cfg.rank = rank;
    cfg.max_rank = 0;
    cfg.num_clusters = 0;
    cfg.cluster_similarity_threshold = 0.55;
    cfg.max_cluster_rel_error = 0.05;
    cfg.max_head_rel_error = 0.08;
    cfg.lossless_fallback = true;
    return cfg;
}

bool is_lower_hex(const std::string & s) {
    return s.size() == 64 &&
           s.find_first_not_of("0123456789abcdef") == std::string::npos;
}

void test_clustered_heads_beat_independent_at_equal_bytes() {
    // Synthetic: 6 heads sharing one latent token-factor subspace (rank 3).
    const Fixture f = make_clustered_fixture(6, 24, 16, 3, 1, 0.004f);
    KvHeadSharingConfig cfg = base_cfg(3);
    cfg.max_cluster_rel_error = 0.04;
    cfg.max_head_rel_error = 0.06;

    std::vector<uint8_t> wire;
    KvShareStats st;
    CHECK(kv_share_compress(f.blocks.data(), f.heads, f.tokens, f.dim,
                            cfg, wire, &st) == 0);
    CHECK(!wire.empty());
    CHECK(st.shared_clusters == 1);
    CHECK(st.shared_heads == 6);
    CHECK(st.independent_fallback_heads == 0);
    CHECK(st.raw_fallback_heads == 0);
    CHECK(st.budget_ok);
    CHECK(st.rel_frobenius_error < 0.04);
    CHECK(std::isfinite(st.attention_logit_proxy_error));
    CHECK(st.attention_logit_proxy_error > 0.0);
    CHECK(st.wire_bytes == wire.size());
    CHECK(st.raw_bytes == static_cast<uint64_t>(f.heads) * f.tokens * f.dim * 4u);
    CHECK(st.memory_ratio < 1.0);
    CHECK(st.wire_bytes < st.raw_bytes);
    CHECK(std::fabs(st.memory_ratio -
                    static_cast<double>(st.wire_bytes) /
                            static_cast<double>(st.raw_bytes)) < 1e-12);

    std::vector<float> rec;
    uint32_t H = 0, T = 0, D = 0;
    CHECK(kv_share_decompress(wire.data(), wire.size(), rec, &H, &T, &D) == 0);
    CHECK(H == f.heads && T == f.tokens && D == f.dim);
    CHECK(rec.size() == f.blocks.size());
    const double exact_rel = rel_frobenius(f.blocks, rec);
    CHECK(std::fabs(exact_rel - st.rel_frobenius_error) < 1e-6);

    // Equal-byte control: independent per-head low-rank baseline constrained to
    // at most the shared wire size.
    KvShareComparison cmp;
    CHECK(kv_share_compare_independent(f.blocks.data(), f.heads, f.tokens,
                                       f.dim, cfg, &cmp) == 0);
    CHECK(cmp.valid);
    CHECK(cmp.shared_heads == 6);
    CHECK(cmp.shared_clusters == 1);
    CHECK(cmp.independent_fits_within_shared_bytes);
    CHECK(cmp.independent_rank >= 1);
    CHECK(cmp.independent_wire_bytes <= cmp.shared_wire_bytes);
    CHECK(cmp.shared_rel_error < cmp.independent_rel_error);
    CHECK(cmp.error_reduction > 0.0);
    CHECK(cmp.shared_wins);
    CHECK(std::isfinite(cmp.independent_logit_proxy_error));
}

void test_multi_cluster_budgets_and_decode_errors() {
    const Fixture f = make_clustered_fixture(6, 24, 16, 3, 2, 0.004f);
    KvHeadSharingConfig cfg = base_cfg(3);
    cfg.num_clusters = 2;
    cfg.max_cluster_rel_error = 0.03;
    cfg.max_head_rel_error = 0.05;

    std::vector<uint8_t> wire;
    KvShareStats st;
    CHECK(kv_share_compress(f.blocks.data(), f.heads, f.tokens, f.dim,
                            cfg, wire, &st) == 0);
    CHECK(st.shared_clusters == 2);
    CHECK(st.shared_heads == 6);
    CHECK(st.clusters.size() == 2);
    CHECK(st.budget_ok);
    for (const KvShareClusterStats & cs : st.clusters) {
        CHECK(cs.num_heads == 3);
        CHECK(cs.budget_ok);
        CHECK(cs.measured_rel_error <= cfg.max_cluster_rel_error + 1e-9);
        CHECK(cs.error_budget == cfg.max_cluster_rel_error);
    }
    CHECK(st.head_rel_errors.size() == f.heads);
    for (double e : st.head_rel_errors) {
        CHECK(e <= cfg.max_head_rel_error + 1e-9);
    }
    CHECK(st.max_head_rel_error <= cfg.max_head_rel_error + 1e-9);

    std::vector<float> rec;
    CHECK(kv_share_decompress(wire.data(), wire.size(), rec) == 0);
    for (uint32_t h = 0; h < f.heads; ++h) {
        const double e = head_rel_error(f, rec, h);
        CHECK(std::fabs(e - st.head_rel_errors[h]) < 1e-6);
        CHECK(e <= cfg.max_head_rel_error + 1e-9);
    }
}

void test_singleton_and_outlier_fallback() {
    // All-singleton clusters must fall back to independent per-head blocks,
    // never to a shared basis.
    {
        const Fixture f = make_clustered_fixture(4, 20, 12, 2, 1, 0.004f);
        KvHeadSharingConfig cfg = base_cfg(2);
        cfg.num_clusters = f.heads;
        cfg.max_cluster_rel_error = 0.10;
        cfg.max_head_rel_error = 0.20;
        std::vector<uint8_t> wire;
        KvShareStats st;
        CHECK(kv_share_compress(f.blocks.data(), f.heads, f.tokens, f.dim,
                                cfg, wire, &st) == 0);
        CHECK(st.shared_clusters == 0);
        CHECK(st.shared_heads == 0);
        CHECK(st.singleton_fallback_heads == f.heads);
        CHECK(st.independent_fallback_heads == f.heads);
        CHECK(st.raw_fallback_heads == 0);
        CHECK(st.budget_ok);
        for (uint8_t m : st.head_modes) {
            CHECK(m == static_cast<uint8_t>(KvShareMode::IndependentLowRank));
        }
        std::vector<float> rec;
        CHECK(kv_share_decompress(wire.data(), wire.size(), rec) == 0);
        CHECK(rec.size() == f.blocks.size());
        CHECK(rel_frobenius(f.blocks, rec) <= cfg.max_head_rel_error + 1e-9);
    }

    // Outlier inside an explicitly forced cluster: three latent heads plus one
    // full-rank noise head. The noise head is peeled off and stored raw when
    // its per-head budget cannot be met.
    {
        Fixture f = make_clustered_fixture(4, 24, 16, 2, 1, 0.004f);
        // Head 3 is deterministic dense high-rank noise.
        const size_t head_elems = static_cast<size_t>(f.tokens) * f.dim;
        for (size_t i = 0; i < head_elems; ++i) {
            f.blocks[static_cast<size_t>(3) * head_elems + i] = next_sym() * 0.5f;
        }
        KvHeadSharingConfig cfg = base_cfg(2);
        cfg.num_clusters = 1;
        cfg.max_cluster_rel_error = 0.04;
        cfg.max_head_rel_error = 0.02;
        cfg.lossless_fallback = true;

        std::vector<uint8_t> wire;
        KvShareStats st;
        CHECK(kv_share_compress(f.blocks.data(), f.heads, f.tokens, f.dim,
                                cfg, wire, &st) == 0);
        CHECK(st.shared_clusters == 1);
        CHECK(st.shared_heads == 3);
        CHECK(st.clusters.size() == 1);
        CHECK(st.clusters[0].num_heads == 3);
        CHECK(st.outlier_fallback_heads == 1);
        CHECK(st.raw_fallback_heads >= 1);
        CHECK(st.has_raw_fallback);
        CHECK(st.head_modes[3] == static_cast<uint8_t>(KvShareMode::LosslessRaw));
        for (uint32_t h = 0; h < 3; ++h) {
            CHECK(st.head_modes[h] == static_cast<uint8_t>(KvShareMode::SharedBasis));
            CHECK(st.head_rel_errors[h] <= cfg.max_head_rel_error + 1e-9);
        }
        CHECK(st.budget_ok);
        CHECK(st.raw_bytes > st.wire_bytes);

        std::vector<float> rec;
        CHECK(kv_share_decompress(wire.data(), wire.size(), rec) == 0);
        CHECK(rec.size() == f.blocks.size());
        CHECK(std::memcmp(rec.data() + static_cast<size_t>(3) * head_elems,
                          f.blocks.data() + static_cast<size_t>(3) * head_elems,
                          head_elems * sizeof(float)) == 0);
    }

    // Without lossless fallback, an unsatisfiable per-head budget fails closed
    // with typed RED/reason and clears the output buffer.
    {
        const Fixture f = make_clustered_fixture(2, 16, 12, 3, 1, 0.001f);
        KvHeadSharingConfig cfg = base_cfg(1);
        cfg.num_clusters = 1;
        cfg.max_cluster_rel_error = 0.001;
        cfg.max_head_rel_error = 0.001;
        cfg.lossless_fallback = false;
        std::vector<uint8_t> wire(17, 0xAA);
        KvShareStats st;
        const int32_t rc = kv_share_compress(f.blocks.data(), f.heads, f.tokens,
                                             f.dim, cfg, wire, &st);
        CHECK(rc == static_cast<int32_t>(KvShareStatus::ErrorBudgetUnsatisfiable));
        CHECK(wire.empty());
        CHECK(std::string(kv_share_status_reason(KvShareStatus::ErrorBudgetUnsatisfiable))
                      .rfind("RED:", 0) == 0);
    }
}

void test_rank_escalation_honors_cluster_budget() {
    const Fixture f = make_clustered_fixture(3, 24, 16, 3, 1, 0.002f);
    KvHeadSharingConfig cfg = base_cfg(1);
    cfg.max_rank = 3;
    cfg.num_clusters = 1;
    cfg.max_cluster_rel_error = 0.03;
    cfg.max_head_rel_error = 1.0;
    cfg.lossless_fallback = false; // rank escalation must satisfy the budget

    std::vector<uint8_t> wire;
    KvShareStats st;
    CHECK(kv_share_compress(f.blocks.data(), f.heads, f.tokens, f.dim,
                            cfg, wire, &st) == 0);
    CHECK(st.shared_clusters == 1);
    CHECK(st.shared_heads == 3);
    CHECK(st.clusters.size() == 1);
    CHECK(st.clusters[0].rank_used == 3);
    CHECK(st.clusters[0].measured_rel_error <= cfg.max_cluster_rel_error + 1e-9);
    CHECK(st.clusters[0].budget_ok);
    CHECK(st.budget_ok);
    std::vector<float> rec;
    CHECK(kv_share_decompress(wire.data(), wire.size(), rec) == 0);
    CHECK(rel_frobenius(f.blocks, rec) <= cfg.max_cluster_rel_error + 1e-9);
}

void test_invalid_nonfinite_tamper_truncation() {
    KvHeadSharingConfig cfg = base_cfg(2);
    CHECK(kv_share_config_valid(cfg));
    CHECK(std::string(kv_share_status_reason(KvShareStatus::Ok)) == "OK");
    CHECK(std::string(kv_share_status_reason(KvShareStatus::InvalidArgument))
                  .rfind("NODATA:", 0) == 0);
    CHECK(std::string(kv_share_status_reason(KvShareStatus::ChecksumMismatch))
                  .rfind("RED:", 0) == 0);
    CHECK(std::string(kv_share_status_reason(KvShareStatus::DigestMismatch))
                  .rfind("RED:", 0) == 0);

    KvHeadSharingConfig bad = cfg;
    bad.rank = 0;
    CHECK(!kv_share_config_valid(bad));
    bad = cfg;
    bad.max_rank = 1; // < rank
    CHECK(!kv_share_config_valid(bad));
    bad = cfg;
    bad.cluster_similarity_threshold = -0.1;
    CHECK(!kv_share_config_valid(bad));
    bad = cfg;
    bad.max_cluster_rel_error = std::numeric_limits<double>::quiet_NaN();
    CHECK(!kv_share_config_valid(bad));
    bad = cfg;
    bad.max_head_rel_error = 1.5;
    CHECK(!kv_share_config_valid(bad));

    const Fixture f = make_clustered_fixture(4, 16, 12, 2, 1, 0.004f);
    std::vector<uint8_t> wire;
    CHECK(kv_share_compress(nullptr, f.heads, f.tokens, f.dim, cfg, wire) ==
          static_cast<int32_t>(KvShareStatus::InvalidArgument));
    CHECK(wire.empty());

    KvHeadSharingConfig rank_too_large = base_cfg(5); // min(16,12) = 12? fine; use 13
    rank_too_large.rank = 13;
    CHECK(kv_share_compress(f.blocks.data(), f.heads, f.tokens, f.dim,
                            rank_too_large, wire) ==
          static_cast<int32_t>(KvShareStatus::ConfigInvalid));
    KvHeadSharingConfig too_many_clusters = base_cfg(2);
    too_many_clusters.num_clusters = f.heads + 1;
    CHECK(kv_share_compress(f.blocks.data(), f.heads, f.tokens, f.dim,
                            too_many_clusters, wire) ==
          static_cast<int32_t>(KvShareStatus::ConfigInvalid));

    std::vector<float> nonfinite = f.blocks;
    nonfinite[7] = std::numeric_limits<float>::quiet_NaN();
    CHECK(kv_share_compress(nonfinite.data(), f.heads, f.tokens, f.dim,
                            cfg, wire) ==
          static_cast<int32_t>(KvShareStatus::NonFiniteInput));
    CHECK(wire.empty());
    nonfinite[7] = std::numeric_limits<float>::infinity();
    CHECK(kv_share_compress(nonfinite.data(), f.heads, f.tokens, f.dim,
                            cfg, wire) ==
          static_cast<int32_t>(KvShareStatus::NonFiniteInput));

    // Produce a valid compressed wire and exercise every rejection path.
    CHECK(kv_share_compress(f.blocks.data(), f.heads, f.tokens, f.dim,
                            cfg, wire, nullptr) == 0);
    CHECK(wire.size() > kKvShareHeaderBytes + 4);

    std::vector<float> rec(3, 1.0f);
    CHECK(kv_share_decompress(nullptr, 0, rec) ==
          static_cast<int32_t>(KvShareStatus::InvalidArgument));
    CHECK(rec.empty());
    CHECK(kv_share_decompress(wire.data(), 0, rec) ==
          static_cast<int32_t>(KvShareStatus::TruncatedWire));
    CHECK(rec.empty());

    {
        std::vector<uint8_t> bad_wire = wire;
        bad_wire[0] ^= 0x01u;
        rec.assign(3, 1.0f);
        CHECK(kv_share_decompress(bad_wire.data(), bad_wire.size(), rec) ==
              static_cast<int32_t>(KvShareStatus::BadMagic));
        CHECK(rec.empty());
    }
    {
        std::vector<uint8_t> bad_wire = wire;
        bad_wire[4] = 9;
        CHECK(kv_share_decompress(bad_wire.data(), bad_wire.size(), rec) ==
              static_cast<int32_t>(KvShareStatus::UnsupportedVersion));
    }
    {
        std::vector<uint8_t> bad_wire = wire;
        bad_wire[kKvShareHeaderBytes + 3] ^= 0x40u;
        CHECK(kv_share_decompress(bad_wire.data(), bad_wire.size(), rec) ==
              static_cast<int32_t>(KvShareStatus::ChecksumMismatch));
    }
    {
        std::vector<uint8_t> bad_wire = wire;
        bad_wire[41] ^= 0x01u; // checksum field
        CHECK(kv_share_decompress(bad_wire.data(), bad_wire.size(), rec) ==
              static_cast<int32_t>(KvShareStatus::ChecksumMismatch));
    }
    {
        std::vector<uint8_t> bad_wire = wire;
        bad_wire[80] = 1; // reserved header byte
        CHECK(kv_share_decompress(bad_wire.data(), bad_wire.size(), rec) ==
              static_cast<int32_t>(KvShareStatus::MalformedPayload));
    }
    {
        std::vector<uint8_t> bad_wire = wire;
        bad_wire[48] ^= 0x01u; // header SHA field
        CHECK(kv_share_decompress(bad_wire.data(), bad_wire.size(), rec) ==
              static_cast<int32_t>(KvShareStatus::ChecksumMismatch) ||
              kv_share_decompress(bad_wire.data(), bad_wire.size(), rec) ==
              static_cast<int32_t>(KvShareStatus::DigestMismatch));
    }
    {
        std::vector<uint8_t> bad_wire(wire.begin(), wire.end() - 1);
        CHECK(kv_share_decompress(bad_wire.data(), bad_wire.size(), rec) ==
              static_cast<int32_t>(KvShareStatus::TruncatedWire));
    }
    {
        std::vector<uint8_t> bad_wire = wire;
        bad_wire.push_back(0);
        CHECK(kv_share_decompress(bad_wire.data(), bad_wire.size(), rec) ==
              static_cast<int32_t>(KvShareStatus::MalformedPayload));
    }
    {
        uint8_t short_header[32];
        std::memcpy(short_header, wire.data(), sizeof(short_header));
        CHECK(kv_share_decompress(short_header, sizeof(short_header), rec) ==
              static_cast<int32_t>(KvShareStatus::TruncatedWire));
    }
}

void test_lossless_fallback_and_determinism_receipt() {
    const Fixture f = make_clustered_fixture(4, 16, 12, 2, 1, 0.004f);

    // Zero budget forces lossless raw blocks; decode is bit-exact.
    {
        KvHeadSharingConfig cfg = base_cfg(2);
        cfg.num_clusters = 1;
        cfg.max_cluster_rel_error = 0.0;
        cfg.max_head_rel_error = 0.0;
        cfg.lossless_fallback = true;
        std::vector<uint8_t> wire;
        KvShareStats st;
        CHECK(kv_share_compress(f.blocks.data(), f.heads, f.tokens, f.dim,
                                cfg, wire, &st) == 0);
        CHECK(st.all_lossless_raw);
        CHECK(st.has_raw_fallback);
        CHECK(st.raw_fallback_heads == f.heads);
        CHECK(st.shared_clusters == 0);
        CHECK(st.rel_frobenius_error == 0.0);
        CHECK(st.max_abs_error == 0.0);
        CHECK(st.attention_logit_proxy_error == 0.0);
        CHECK(st.budget_ok);
        for (uint8_t m : st.head_modes) {
            CHECK(m == static_cast<uint8_t>(KvShareMode::LosslessRaw));
        }
        std::vector<float> rec;
        CHECK(kv_share_decompress(wire.data(), wire.size(), rec) == 0);
        CHECK(rec.size() == f.blocks.size());
        CHECK(std::memcmp(rec.data(), f.blocks.data(),
                          f.blocks.size() * sizeof(float)) == 0);
    }

    KvHeadSharingConfig cfg = base_cfg(2);
    cfg.num_clusters = 1;
    cfg.max_cluster_rel_error = 0.04;
    cfg.max_head_rel_error = 0.06;

    std::vector<uint8_t> w1, w2;
    KvShareStats s1, s2;
    CHECK(kv_share_compress(f.blocks.data(), f.heads, f.tokens, f.dim,
                            cfg, w1, &s1) == 0);
    CHECK(kv_share_compress(f.blocks.data(), f.heads, f.tokens, f.dim,
                            cfg, w2, &s2) == 0);
    CHECK(w1 == w2);
    CHECK(s1.rel_frobenius_error == s2.rel_frobenius_error);
    CHECK(s1.attention_logit_proxy_error == s2.attention_logit_proxy_error);
    CHECK(s1.head_modes == s2.head_modes);
    CHECK(s1.shared_clusters == s2.shared_clusters);

    std::vector<float> r1, r2;
    CHECK(kv_share_decompress(w1.data(), w1.size(), r1) == 0);
    CHECK(kv_share_decompress(w2.data(), w2.size(), r2) == 0);
    CHECK(r1 == r2);
    CHECK(rel_frobenius(f.blocks, r1) < 0.06);

    const KvShareReceipt rc1 = kv_share_receipt(w1.data(), w1.size());
    const KvShareReceipt rc2 = kv_share_receipt(w2.data(), w2.size());
    CHECK(rc1.valid && rc2.valid);
    CHECK(rc1.num_heads == f.heads);
    CHECK(rc1.tokens == f.tokens);
    CHECK(rc1.dim == f.dim);
    CHECK(rc1.wire_bytes == w1.size());
    CHECK(rc1.raw_bytes == static_cast<uint64_t>(f.blocks.size()) * 4u);
    CHECK(is_lower_hex(rc1.sha256_hex));
    CHECK(std::memcmp(rc1.digest, rc2.digest, 32) == 0);
    const std::string c1 = kv_share_receipt_canonical(rc1);
    const std::string c2 = kv_share_receipt_canonical(rc2);
    CHECK(c1 == c2);
    CHECK(c1.rfind("kvshare-receipt/v1", 0) == 0);
    CHECK(c1.find(rc1.sha256_hex) != std::string::npos);

    std::vector<uint8_t> tampered = w1;
    tampered[kKvShareHeaderBytes + 1] ^= 0x01u;
    const KvShareReceipt rc_bad = kv_share_receipt(tampered.data(), tampered.size());
    CHECK(!rc_bad.valid);
    CHECK(kv_share_receipt_canonical(rc_bad).find("invalid") != std::string::npos);

    // Different input yields a different digest.
    Fixture g = f;
    g.blocks[0] += 0.25f;
    std::vector<uint8_t> w3;
    CHECK(kv_share_compress(g.blocks.data(), g.heads, g.tokens, g.dim,
                            cfg, w3, nullptr) == 0);
    const KvShareReceipt rc3 = kv_share_receipt(w3.data(), w3.size());
    CHECK(rc3.valid);
    CHECK(std::memcmp(rc1.digest, rc3.digest, 32) != 0);

    // Independent control encoder also produces valid deterministic wire.
    std::vector<uint8_t> iw1, iw2;
    KvShareStats is1, is2;
    KvHeadSharingConfig icfg = cfg;
    icfg.lossless_fallback = true;
    icfg.max_head_rel_error = 0.9;
    CHECK(kv_share_compress_independent(f.blocks.data(), f.heads, f.tokens,
                                        f.dim, icfg, 2, iw1, &is1) == 0);
    CHECK(kv_share_compress_independent(f.blocks.data(), f.heads, f.tokens,
                                        f.dim, icfg, 2, iw2, &is2) == 0);
    CHECK(iw1 == iw2);
    CHECK(is1.shared_clusters == 0);
    CHECK(is1.independent_fallback_heads == f.heads);
    std::vector<float> irec;
    CHECK(kv_share_decompress(iw1.data(), iw1.size(), irec) == 0);
    CHECK(rel_frobenius(f.blocks, irec) < 0.2);
}

} // namespace

int main() {
    std::printf("kv_head_sharing (synthetic fixtures, classical CPU):\n");
    test_clustered_heads_beat_independent_at_equal_bytes();
    test_multi_cluster_budgets_and_decode_errors();
    test_singleton_and_outlier_fallback();
    test_rank_escalation_honors_cluster_budget();
    test_invalid_nonfinite_tamper_truncation();
    test_lossless_fallback_and_determinism_receipt();

    std::printf("kv_head_sharing: %d passed, %d failed\n",
                g_tr.passed, g_tr.failed);
    return g_tr.failed == 0 ? 0 : 1;
}
