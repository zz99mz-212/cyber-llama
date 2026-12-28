// SPDX-License-Identifier: MIT
// Provenance-Declaration: cyber-llama fork addition (commit 128a487c7, module str_kv_codec; rights MIT-llama-fork; base LICENSE MIT, NOTICE.cyber.md).
// Origin: original-invention (Plan 50 STR-KV adaptive spectral-tensor residual codec design).
// Clean-room: authored for cyber-llama from published algorithms, standard mathematics, public specifications and concept-level design notes; no third-party or sibling-repository code copied (NOTICE.cyber.md section 2).
// Provenance note: author declaration observed on disk; not an independent legal attestation.
// Standalone C++17 unit test for the STR-KV codec core (STRK v1, Plan 50).
//
// ALL FIXTURES ARE SYNTHETIC unless a row is explicitly labelled
// OBSERVED-CAPTURED (the optional read-only R214 KV extract evaluation).
// Classical CPU numerical linear algebra only: no quantum algorithm, no
// quantum speedup claim, no model-quality claim.
// Zero external test-framework dependencies.

#include "cyber_llama/str_kv_codec.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <string>
#include <vector>

#include "cyber_llama/kv_lloyd_max_codec.hpp"
#include "cyber_llama/kv_mixed_precision_codec.hpp"
#include "cyber_llama/kv_quant_ladder.hpp"
#include "cyber_llama/kv_rot_entropy_codec.hpp"
#include "cyber_llama/shard_kv.hpp"
#include "cyber_llama/spectral_tensor_kv.hpp"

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
            std::fprintf(stderr, "  [FAIL] %s:%d: %s%s%s\n", file, line, expr,
                         msg.empty() ? "" : " -- ", msg.c_str());
        }
    }
};

TestRunner g_tr;

#define CHECK(expr) g_tr.check((expr), #expr, __FILE__, __LINE__)
#define CHECK_MSG(expr, msg) g_tr.check((expr), #expr, __FILE__, __LINE__, (msg))

using namespace cyber_llama::strkv;

// -----------------------------------------------------------------------------
// Deterministic synthetic fixtures
// -----------------------------------------------------------------------------

uint64_t g_rng = 0x5EED1234ABCD9876ULL;

uint64_t next_u64() {
    g_rng += 0x9E3779B97F4A7C15ULL;
    uint64_t z = g_rng;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

float next_uni(float lo, float hi) {
    const double u = static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0);
    return static_cast<float>(static_cast<double>(lo) + static_cast<double>(hi - lo) * u);
}

float next_gauss() {
    // Box-Muller from two uniform splits; deterministic.
    double u1 = static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0);
    double u2 = static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0);
    if (u1 < 1e-12) u1 = 1e-12;
    return static_cast<float>(std::sqrt(-2.0 * std::log(u1)) *
                              std::cos(6.283185307179586 * u2));
}

void reseed(uint64_t s) { g_rng = s; }

std::vector<float> make_low_rank(uint32_t tokens, uint32_t dim, uint32_t rank,
                                 float noise) {
    std::vector<float> l(static_cast<size_t>(tokens) * rank);
    std::vector<float> r(static_cast<size_t>(rank) * dim);
    for (float & x : l) x = next_uni(-1.0f, 1.0f);
    for (float & x : r) x = next_uni(-1.0f, 1.0f);
    std::vector<float> a(static_cast<size_t>(tokens) * dim, 0.0f);
    for (uint32_t t = 0; t < tokens; ++t) {
        for (uint32_t d = 0; d < dim; ++d) {
            double s = 0.0;
            for (uint32_t k = 0; k < rank; ++k)
                s += static_cast<double>(l[static_cast<size_t>(t) * rank + k]) *
                     static_cast<double>(r[static_cast<size_t>(k) * dim + d]);
            a[static_cast<size_t>(t) * dim + d] = static_cast<float>(s);
        }
    }
    if (noise > 0.0f)
        for (float & x : a) x += noise * next_gauss();
    return a;
}

// A[t, i, j] = sum_{k<2} u_k[t] * M_k[i][j] with full 8x8 matrices.
std::vector<float> make_tensor_sum2(uint32_t tokens, uint32_t d1, uint32_t d2) {
    std::vector<float> u(2 * tokens), m0(d1 * d2), m1(d1 * d2);
    for (float & x : u) x = next_uni(-1.0f, 1.0f);
    for (float & x : m0) x = next_gauss();
    for (float & x : m1) x = next_gauss();
    std::vector<float> a(static_cast<size_t>(tokens) * d1 * d2, 0.0f);
    for (uint32_t t = 0; t < tokens; ++t)
        for (uint32_t i = 0; i < d1; ++i)
            for (uint32_t j = 0; j < d2; ++j)
                a[(static_cast<size_t>(t) * d1 + i) * d2 + j] =
                    u[t] * m0[i * d2 + j] + u[tokens + t] * m1[i * d2 + j];
    return a;
}

std::vector<float> make_gaussian(uint32_t n) {
    std::vector<float> v(n);
    for (float & x : v) x = next_gauss();
    return v;
}

std::vector<float> make_student_t(uint32_t n, uint32_t nu) {
    std::vector<float> v(n);
    for (float & x : v) {
        double chi = 0.0;
        for (uint32_t k = 0; k < nu; ++k) {
            const double g = next_gauss();
            chi += g * g;
        }
        x = static_cast<float>(next_gauss() / std::sqrt(chi / static_cast<double>(nu)));
    }
    return v;
}

std::vector<float> make_channel_outliers(uint32_t tokens, uint32_t dim) {
    // Low-rank signal plus a few moderate outliers: the base fits the smooth
    // part, the residual is outlier-sparse, so the exception ladder is
    // exercisable with a certificate that can actually hold.
    std::vector<float> a = make_low_rank(tokens, dim, 4, 0.0f);
    for (uint32_t i = 0; i < 4; ++i)
        a[(static_cast<size_t>(i) * 97) % a.size()] += 3.0f * (i % 2 == 0 ? 1.0f : -1.0f);
    return a;
}

double rel_error(const std::vector<float> & a, const std::vector<float> & b) {
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double d = static_cast<double>(a[i]) - static_cast<double>(b[i]);
        num += d * d;
        den += static_cast<double>(a[i]) * static_cast<double>(a[i]);
    }
    return den > 0.0 ? std::sqrt(num / den) : 0.0;
}

// Correct IEEE-754 binary16 round-trip (round-to-nearest-even), so the fp16
// matched control is a real half-precision arm rather than a truncation.
float fp16_roundtrip(float x) {
    uint32_t b = 0;
    std::memcpy(&b, &x, 4);
    const uint32_t hsign = (b >> 16) & 0x8000u; // half sign bit
    const int32_t e = static_cast<int32_t>((b >> 23) & 0xFFu) - 127;
    const uint32_t m = b & 0x7FFFFFu;
    uint32_t h = 0;
    if (e == 128) {
        h = hsign | 0x7C00u;
        if (m) h |= 0x200u;
    } else if (e > 15) {
        h = hsign | 0x7C00u; // overflow to infinity
    } else if (e >= -14) {
        uint32_t he = static_cast<uint32_t>(e + 15);
        uint32_t hm = m >> 13;
        const uint32_t rem = m & 0x1FFFu;
        if (rem > 0x1000u || (rem == 0x1000u && (hm & 1u))) {
            ++hm;
            if (hm == 0x400u) { hm = 0; ++he; }
        }
        h = he >= 31 ? (hsign | 0x7C00u) : (hsign | (he << 10) | hm);
    } else {
        const int32_t shift = -14 - e;
        const uint64_t mant = static_cast<uint64_t>(m) | 0x800000ull;
        if (shift > 24) {
            h = hsign;
        } else {
            const uint32_t sh = static_cast<uint32_t>(13 + shift);
            uint64_t hm = mant >> sh;
            const uint64_t rem = mant & ((1ull << sh) - 1ull);
            const uint64_t halfway = 1ull << (sh - 1);
            if (rem > halfway || (rem == halfway && (hm & 1u))) ++hm;
            h = hsign | static_cast<uint32_t>(hm);
        }
    }
    const uint32_t hs = h & 0x8000u;
    const uint32_t he = (h >> 10) & 0x1Fu;
    const uint32_t hm = h & 0x3FFu;
    uint32_t out = 0;
    if (he == 0) {
        if (hm == 0) {
            out = hs << 16;
        } else {
            int32_t e2 = -14;
            uint32_t mm = hm;
            while ((mm & 0x400u) == 0) { mm <<= 1; --e2; }
            mm &= 0x3FFu;
            out = (hs << 16) | (static_cast<uint32_t>(e2 + 127) << 23) | (mm << 13);
        }
    } else if (he == 31) {
        out = (hs << 16) | 0x7F800000u | (hm << 13);
    } else {
        out = (hs << 16) | ((he - 15 + 127) << 23) | (hm << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &out, 4);
    return f;
}

// Per-token symmetric integer quantization control (int8 = 127 levels,
// int4 = 7 levels), one f32 scale per token row.
std::vector<float> per_token_int(const std::vector<float> & a, uint32_t tokens,
                                 uint32_t dim, int levels) {
    std::vector<float> out(a.size(), 0.0f);
    for (uint32_t t = 0; t < tokens; ++t) {
        double mx = 0.0;
        for (uint32_t d = 0; d < dim; ++d)
            mx = std::max(mx, std::fabs(static_cast<double>(a[static_cast<size_t>(t) * dim + d])));
        const double scale = mx > 0.0 ? mx / levels : 0.0;
        for (uint32_t d = 0; d < dim; ++d) {
            const size_t i = static_cast<size_t>(t) * dim + d;
            if (scale <= 0.0) { out[i] = a[i]; continue; }
            double q = std::nearbyint(static_cast<double>(a[i]) / scale);
            q = std::min<double>(levels, std::max<double>(-levels, q));
            out[i] = static_cast<float>(q * scale);
        }
    }
    return out;
}

double per_token_int_ratio(uint32_t tokens, uint32_t dim, int bits) {
    const double raw = static_cast<double>(tokens) * dim * 4.0;
    const double coded = static_cast<double>(tokens) * dim * bits / 8.0 +
                         static_cast<double>(tokens) * 4.0;
    return raw / coded;
}

StrKvBlockView view_of(const std::vector<float> & data, uint32_t tokens,
                       uint32_t dim, uint16_t layer = 0, uint16_t head = 0,
                       StrKvKind kind = StrKvKind::Key, bool anchor = false,
                       const std::vector<float> * salience = nullptr) {
    StrKvBlockView b;
    b.data = data.data();
    b.tokens = tokens;
    b.dim = dim;
    b.layer = layer;
    b.head = head;
    b.kind = kind;
    b.final_anchor = anchor;
    b.salience = salience == nullptr ? nullptr : salience->data();
    return b;
}

bool decode_ok(const std::vector<uint8_t> & wire, const StrKvConfig & cfg,
               std::vector<StrKvDecodedBlock> & out, StrKvStats * stats = nullptr) {
    return str_kv_decode_blocks(wire.data(), wire.size(), cfg, out, stats) ==
           StrKvStatus::Ok;
}

void check_certificates(const std::vector<StrKvDecodedBlock> & blocks) {
    for (const StrKvDecodedBlock & b : blocks) {
        if (b.lossless) continue;
        CHECK(b.error_measured);
        CHECK(b.recorded_rel_error >= 0.0);
        CHECK(b.recorded_rel_error <= b.certified_rel_error + 1e-4 +
                                         1e-4 * b.certified_rel_error);
    }
}

// -----------------------------------------------------------------------------
// 1. Status, config, hashes
// -----------------------------------------------------------------------------

void test_status_config_hashes() {
    std::printf("[1] status/config/hashes\n");
    CHECK(std::string(str_kv_status_reason(StrKvStatus::Ok)) == "OK");
    CHECK(std::string(str_kv_status_reason(StrKvStatus::InvalidConfig)).rfind("NODATA:", 0) == 0);
    CHECK(std::string(str_kv_status_reason(StrKvStatus::ShaMismatch)).rfind("RED:", 0) == 0);
    CHECK(std::string(str_kv_status_reason(-8)) == "NODATA:kv-certificate-unsatisfiable");
    CHECK(std::string(str_kv_status_reason(-31)) == "NODATA:kv-basis-absent");
    CHECK(std::string(str_kv_status_reason(int32_t(StrKvStatus::CertificateViolation)))
              .rfind("RED:", 0) == 0);
    CHECK(std::string(str_kv_execution_class()).find("CLASSICAL") != std::string::npos);
    CHECK(std::string(str_kv_claim_notice()).find("quantum") != std::string::npos);

    StrKvConfig cfg;
    CHECK(str_kv_config_valid(cfg, nullptr));
    CHECK(std::string(str_kv_config_reason(cfg)) == "OK");
    {
        StrKvConfig bad = cfg;
        bad.max_rel_error = 2.0;
        CHECK(!str_kv_config_valid(bad, nullptr));
    }
    {
        StrKvConfig bad = cfg;
        bad.kv_split_k = 1.5;
        CHECK(!str_kv_config_valid(bad, nullptr));
    }
    {
        StrKvConfig bad = cfg;
        bad.tt_rank_ladder = {0u, 2u};
        CHECK(!str_kv_config_valid(bad, nullptr));
    }
    {
        StrKvConfig bad = cfg;
        bad.residual_block_size = 33;
        CHECK(!str_kv_config_valid(bad, nullptr));
    }
    {
        StrKvConfig bad = cfg;
        bad.drift_enabled = true;
        bad.drift_band = 0.0;
        CHECK(!str_kv_config_valid(bad, nullptr));
    }
    {
        StrKvConfig bad = cfg;
        bad.pca_basis = {1.0f, 0.0f, 0.0f};
        CHECK(!str_kv_config_valid(bad, nullptr));
    }
    {
        StrKvConfig bad = cfg;
        bad.tt_d0 = 8;
        CHECK(!str_kv_config_valid(bad, nullptr));
    }
    {
        StrKvConfig a = cfg;
        StrKvConfig b = cfg;
        b.max_rel_error = 0.02;
        CHECK(str_kv_config_digest(a) == str_kv_config_digest(cfg));
        CHECK(str_kv_config_digest(a) != str_kv_config_digest(b));
    }

    // Known hash vectors.
    CHECK(str_kv_fnv1a64(nullptr, 0) == 0xCBF29CE484222325ULL);
    CHECK(str_kv_sha256_hex(nullptr, 0) ==
          "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
    const char msg[] = "abc";
    CHECK(str_kv_sha256_hex(msg, 3) ==
          "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
}

// -----------------------------------------------------------------------------
// 2. Low-rank roundtrip, certificate, inspect, receipt, provenance
// -----------------------------------------------------------------------------

void test_low_rank_roundtrip() {
    std::printf("[2] low-rank roundtrip + certificate + receipt\n");
    reseed(0x101);
    const uint32_t T = 32, D = 64;
    const std::vector<float> a = make_low_rank(T, D, 4, 0.0f);
    StrKvConfig cfg;
    cfg.min_ratio = 1.0;
    cfg.max_rel_error = 1e-3; // declared error budget is the admission gate
    cfg.residual_codecs = {StrKvResidualCodec::Kvql};
    cfg.residual_bit_ladder = {2, 4, 6, 8};
    const StrKvBlockView b = view_of(a, T, D, 5, 2, StrKvKind::Key);

    std::vector<uint8_t> wire;
    StrKvStats st;
    CHECK(str_kv_encode_blocks({b}, cfg, wire, &st) == StrKvStatus::Ok);
    CHECK(st.blocks == 1);
    CHECK(st.ratio > 2.0);
    CHECK(st.rel_error_max < 1e-3);
    CHECK(st.cert_max >= st.rel_error_max - 1e-9);
    CHECK(st.certificate_violations == 0);
    CHECK(st.wire_bytes == wire.size());
    CHECK(st.header_bytes + st.table_bytes + st.payload_bytes == st.wire_bytes);
    CHECK(st.bits_per_element_all_in > 0.0);
    CHECK(st.raw_sha256.size() == 64);

    std::vector<StrKvDecodedBlock> out;
    StrKvStats dstats;
    CHECK(decode_ok(wire, cfg, out, &dstats));
    CHECK(out.size() == 1);
    if (out.size() == 1) {
        CHECK(out[0].layer == 5);
        CHECK(out[0].head == 2);
        CHECK(out[0].kind == StrKvKind::Key);
        CHECK(out[0].tokens == T);
        CHECK(out[0].dim == D);
        CHECK(out[0].data.size() == a.size());
        CHECK(rel_error(a, out[0].data) < 1e-3 + 1e-5);
        CHECK(!out[0].lossless);
    }
    check_certificates(out);
    CHECK(dstats.blocks == 1);
    CHECK(dstats.wire_bytes == wire.size());

    StrKvStats istats;
    CHECK(str_kv_inspect(wire.data(), wire.size(), &istats) == StrKvStatus::Ok);
    CHECK(istats.wire_bytes == wire.size());
    CHECK(istats.raw_bytes == a.size() * 4);

    // Receipt: wire digest and canonical receipt digest are reproducible.
    const StrKvReceipt r = str_kv_receipt(wire, st);
    CHECK(r.wire_sha256 == str_kv_sha256_hex(wire.data(), wire.size()));
    CHECK(r.receipt_sha256 == str_kv_sha256_hex(r.canonical.data(), r.canonical.size()));
    CHECK(r.canonical.rfind("STRKR1", 0) == 0);
    CHECK(r.canonical.find(r.wire_sha256) != std::string::npos);
    {
        StrKvReceipt other = r;
        other.blocks += 1;
        const std::string canonical = str_kv_receipt_canonical(other);
        CHECK(canonical != r.canonical);
    }

    // raw_sha256 provenance is available only to a judge holding the raw trace.
    CHECK(str_kv_verify_raw_provenance(wire.data(), wire.size(), a.data(), a.size()));
    std::vector<float> wrong = a;
    wrong[0] += 1.0f;
    CHECK(!str_kv_verify_raw_provenance(wire.data(), wire.size(), wrong.data(), wrong.size()));
    CHECK(!str_kv_verify_raw_provenance(wire.data(), wire.size(), a.data(), a.size() - 1));

    // Each spectral front-end is reachable when it is the only allowed one.
    for (uint8_t tx = 1; tx <= 3; ++tx) {
        StrKvConfig forced = cfg;
        forced.allow_identity = false;
        forced.allow_hadamard = (tx == 1 || tx == 3);
        forced.allow_dct_tokens = (tx == 2 || tx == 3);
        forced.allow_combined = (tx == 3);
        if (tx == 3) {
            forced.allow_hadamard = false;
            forced.allow_dct_tokens = false;
        }
        std::vector<uint8_t> fwire;
        StrKvStats fst;
        CHECK(str_kv_encode_blocks({b}, forced, fwire, &fst) == StrKvStatus::Ok);
        CHECK(fst.transform_counts[tx] == 1);
        std::vector<StrKvDecodedBlock> fout;
        CHECK(decode_ok(fwire, forced, fout));
    }
}

// -----------------------------------------------------------------------------
// 3. Budget selection, allocator, salience control
// -----------------------------------------------------------------------------

void test_budget_selection_and_allocator() {
    std::printf("[3] budget selection + allocator + salience control\n");
    reseed(0x202);
    const uint32_t T = 32, D = 64;
    const std::vector<float> a = make_low_rank(T, D, 8, 0.05f);
    const StrKvBlockView b = view_of(a, T, D, 1, 0, StrKvKind::Key);

    StrKvConfig loose;
    loose.min_ratio = 1.0;
    loose.max_rel_error = 0.10;
    loose.allow_raw_fallback = false;
    StrKvConfig tight = loose;
    tight.max_rel_error = 0.02;
    tight.allow_raw_fallback = true;

    std::vector<uint8_t> w1, w2;
    StrKvStats s1, s2;
    CHECK(str_kv_encode_blocks({b}, loose, w1, &s1) == StrKvStatus::Ok);
    CHECK(str_kv_encode_blocks({b}, tight, w2, &s2) == StrKvStatus::Ok);
    CHECK(s2.rel_error_max <= s1.rel_error_max + 1e-9);
    CHECK(s2.wire_bytes >= s1.wire_bytes);
    CHECK(s1.certificate_violations == 0);
    CHECK(s2.certificate_violations == 0);

    // Multiblock global byte budget.
    reseed(0x203);
    std::vector<float> k = make_low_rank(T, D, 4, 0.02f);
    std::vector<float> v = make_low_rank(T, D, 4, 0.02f);
    const std::vector<StrKvBlockView> blocks = {
        view_of(k, T, D, 2, 0, StrKvKind::Key),
        view_of(v, T, D, 2, 0, StrKvKind::Value),
    };
    StrKvConfig unbounded = loose;
    std::vector<uint8_t> wu;
    StrKvStats su;
    CHECK(str_kv_encode_blocks(blocks, unbounded, wu, &su) == StrKvStatus::Ok);

    StrKvConfig bounded = loose;
    bounded.total_byte_budget = su.payload_bytes + 2048;
    std::vector<uint8_t> wb;
    StrKvStats sb;
    const StrKvStatus bs = str_kv_encode_blocks(blocks, bounded, wb, &sb);
    CHECK(bs == StrKvStatus::Ok);
    if (bs == StrKvStatus::Ok) {
        CHECK(sb.payload_bytes <= bounded.total_byte_budget);
        CHECK(sb.byte_budget_used);
        CHECK(sb.allocator_upgrades >= 1);
    }

    // Direct allocator: skewed salience vs the uniform control. The rung costs
    // are heterogeneous so the salience-weighted greedy and the uniform
    // greedy make measurably different choices.
    std::vector<StrKvAllocCell> cells(4);
    for (int i = 0; i < 4; ++i) {
        cells[i].layer = 0;
        cells[i].head = static_cast<uint16_t>(i);
        cells[i].kind = (i < 2) ? StrKvKind::Key : StrKvKind::Value;
        cells[i].salience = (i % 2 == 0) ? 4.0 : 1.0;
        if (i % 2 == 0) {
            cells[i].rungs = {{100, 0.10}, {400, 0.02}};
        } else {
            cells[i].rungs = {{100, 0.10}, {200, 0.05}, {300, 0.02}};
        }
    }
    StrKvAllocConfig ac;
    ac.byte_budget = 900;
    ac.kv_split_k = 0.6;
    ac.salience_enabled = true;
    const StrKvAllocResult rs = str_kv_allocate(cells, ac);
    ac.salience_enabled = false;
    const StrKvAllocResult ru = str_kv_allocate(cells, ac);
    CHECK(rs.ok);
    CHECK(ru.ok);
    CHECK(!rs.uniform_control);
    CHECK(ru.uniform_control);
    CHECK(rs.total_bytes <= 900);
    CHECK(ru.total_bytes <= 900);
    CHECK(rs.k_bytes + rs.v_bytes == rs.total_bytes);
    CHECK(rs.chosen != ru.chosen);
    // Salience priority: the high-salience K cell is never worse than the
    // low-salience K cell under the salience arm.
    CHECK(cells[0].rungs[rs.chosen[0]].rel_error <=
          cells[1].rungs[rs.chosen[1]].rel_error + 1e-12);

    // Non-monotone measured curve: recorded, not trusted.
    std::vector<StrKvAllocCell> bad(1);
    bad[0].rungs = {{100, 0.10}, {200, 0.20}, {300, 0.05}};
    StrKvAllocConfig bac;
    bac.byte_budget = 1000;
    const StrKvAllocResult rb = str_kv_allocate(bad, bac);
    CHECK(rb.ok);
    CHECK(!rb.monotone);
    CHECK(rb.uniform_control); // non-monotone => uniform fallback is the control

    // Infeasible cheapest rung.
    std::vector<StrKvAllocCell> huge(1);
    huge[0].rungs = {{2000, 0.10}, {4000, 0.01}};
    StrKvAllocConfig hac;
    hac.byte_budget = 100;
    const StrKvAllocResult rh = str_kv_allocate(huge, hac);
    CHECK(!rh.ok);
    CHECK(std::string(rh.reason).rfind("NODATA:", 0) == 0);
}

// -----------------------------------------------------------------------------
// 4. TT vs rank-2 control, and the H1 Hadamard-invariance must-fail control
// -----------------------------------------------------------------------------

void test_tt_vs_matrix_control() {
    std::printf("[4] TT vs rank-2 control + H1 Hadamard invariance\n");
    reseed(0x303);
    const uint32_t T = 32, d1 = 8, d2 = 8;
    const uint32_t D = d1 * d2;
    const std::vector<float> a = make_tensor_sum2(T, d1, d2);
    const StrKvBlockView b = view_of(a, T, D, 0, 0, StrKvKind::Key);

    StrKvConfig tt;
    tt.allow_zero_base = false; // isolate the tensor-base comparison
    tt.allow_matrix = false;
    tt.allow_tt = true;
    tt.tt_rank_ladder = {1, 2, 4, 8};
    tt.max_tt_rank_pairs = 16;
    tt.tt_d0 = T;
    tt.tt_d1 = d1;
    tt.tt_d2 = d2;
    tt.min_ratio = 1.0;
    tt.max_rel_error = 0.02;
    tt.residual_bit_ladder = {2, 4};

    StrKvConfig mat;
    mat.allow_zero_base = false;
    mat.allow_tt = false;
    mat.allow_matrix = true;
    mat.matrix_rank_ladder = {16};
    mat.min_ratio = 1.0;
    mat.max_rel_error = 0.02;
    mat.residual_bit_ladder = {2, 4};

    std::vector<uint8_t> wtt, wmat;
    StrKvStats stt, smat;
    CHECK(str_kv_encode_blocks({b}, tt, wtt, &stt) == StrKvStatus::Ok);
    CHECK(str_kv_encode_blocks({b}, mat, wmat, &smat) == StrKvStatus::Ok);
    CHECK(stt.tt_blocks == 1);
    CHECK(stt.ratio > 1.2);
    CHECK(stt.rel_error_max <= 0.02 + 1e-6);
    CHECK(stt.certificate_violations == 0);
    // The multi-mode TT represents this tensor-structured block more compactly
    // than the 2-D control at (near-)equal error. If it does not, the tensor
    // claim is not supported and the check fails honestly.
    CHECK(smat.raw_blocks == 1 || stt.wire_bytes < wmat.size());
    CHECK(stt.rel_error_max <= smat.rel_error_max + 1e-5);
    std::printf("  tensor fixture: TT wire=%zu rel=%.3e | rank-16 matrix wire=%zu rel=%.3e\n",
                wtt.size(), stt.rel_error_max, wmat.size(), smat.rel_error_max);

    // H1 (must-fail): for a two-core TT (a matrix), an orthogonal right
    // rotation leaves singular values unchanged, so the TT truncation error
    // must be invariant. A nonzero difference means the SVD is wrong.
    reseed(0x304);
    const std::vector<float> r = make_low_rank(T, D, 8, 0.0f);
    const StrKvBlockView br = view_of(r, T, D, 0, 0, StrKvKind::Key);
    StrKvConfig idc;
    idc.allow_zero_base = false; // isolate the two-core TT invariance
    idc.allow_tt = false;
    idc.allow_matrix = true;
    idc.matrix_rank_ladder = {4};
    idc.allow_identity = false;
    idc.allow_hadamard = true;
    idc.allow_dct_tokens = false;
    idc.allow_combined = false;
    idc.min_ratio = 1.0;
    idc.max_rel_error = 1.0;
    idc.residual_bit_ladder = {8};
    StrKvConfig hc = idc;
    hc.allow_identity = true;
    hc.allow_hadamard = false;

    std::vector<uint8_t> wid, whad;
    StrKvStats sid, shad;
    CHECK(str_kv_encode_blocks({br}, idc, wid, &sid) == StrKvStatus::Ok);
    CHECK(str_kv_encode_blocks({br}, hc, whad, &shad) == StrKvStatus::Ok);
    CHECK(sid.matrix_blocks == 1);
    CHECK(shad.matrix_blocks == 1);
    const double diff = std::fabs(sid.e_tt_max - shad.e_tt_max);
    CHECK_MSG(diff < 1e-5, "Hadamard must not change 2-core TT truncation error");
    std::printf("  H1 two-core TT: e_tt identity=%.9f hadamard=%.9f diff=%.3e\n",
                sid.e_tt_max, shad.e_tt_max, diff);
}

// -----------------------------------------------------------------------------
// 5. Distribution suite and honest negatives
// -----------------------------------------------------------------------------

void test_distributions_and_honest_negatives() {
    std::printf("[5] distribution suite + honest negatives\n");
    const uint32_t T = 32, D = 64;

    StrKvConfig cfg;
    cfg.min_ratio = 1.0;
    cfg.max_rel_error = 0.05;
    cfg.residual_bit_ladder = {2, 4, 6, 8};
    cfg.residual_codecs = {StrKvResidualCodec::Kvql};

    // S1 full-rank Gaussian: no compression expected at a tight budget
    // (honest negative). With a loose 5% budget a Gaussian block is of course
    // compressible, so the control uses a strict declared error instead.
    reseed(0x401);
    {
        const std::vector<float> a = make_gaussian(T * D);
        StrKvConfig s1 = cfg;
        s1.max_rel_error = 1e-5;
        std::vector<uint8_t> wire;
        StrKvStats st;
        CHECK(str_kv_encode_blocks({view_of(a, T, D)}, s1, wire, &st) == StrKvStatus::Ok);
        CHECK_MSG(st.ratio <= 1.05 + 1e-9, "Gaussian full-rank must not claim a win");
        CHECK(st.raw_blocks >= 1);
        std::vector<StrKvDecodedBlock> out;
        CHECK(decode_ok(wire, s1, out));
    }

    // S2 heavy-tailed Student-t.
    reseed(0x402);
    {
        const std::vector<float> a = make_student_t(T * D, 3);
        std::vector<uint8_t> wire;
        StrKvStats st;
        const StrKvStatus s = str_kv_encode_blocks({view_of(a, T, D)}, cfg, wire, &st);
        CHECK(s == StrKvStatus::Ok);
        if (s == StrKvStatus::Ok) {
            std::vector<StrKvDecodedBlock> out;
            CHECK(decode_ok(wire, cfg, out));
            check_certificates(out);
            CHECK(st.certificate_violations == 0);
        }
    }

    // S3 per-channel outliers: the exception ladder must engage or certify.
    reseed(0x403);
    {
        const std::vector<float> a = make_channel_outliers(T, D);
        StrKvConfig oc = cfg;
        oc.max_rel_error = 0.5;
        oc.outlier_tau = 0.25;
        // Only an out-of-range KVRE bit width is offered as a residual rung, so
        // the residual stage cannot encode and the sparse exception is the
        // only certified non-raw path. This exercises F1 explicitly.
        oc.residual_codecs = {StrKvResidualCodec::Kvre};
        oc.residual_bit_ladder = {16};
        std::vector<uint8_t> wire;
        StrKvStats st;
        CHECK(str_kv_encode_blocks({view_of(a, T, D)}, oc, wire, &st) == StrKvStatus::Ok);
        CHECK(st.sparse_blocks >= 1);
        CHECK(st.sparse_pairs >= 1);
        std::vector<StrKvDecodedBlock> out;
        CHECK(decode_ok(wire, oc, out));
        check_certificates(out);
        CHECK(st.certificate_violations == 0);
    }

    // S9 degenerate zeros.
    reseed(0x404);
    {
        std::vector<float> a(T * D, 0.0f);
        std::vector<uint8_t> wire;
        StrKvStats st;
        CHECK(str_kv_encode_blocks({view_of(a, T, D)}, cfg, wire, &st) == StrKvStatus::Ok);
        std::vector<StrKvDecodedBlock> out;
        CHECK(decode_ok(wire, cfg, out));
        CHECK(out.size() == 1);
        if (out.size() == 1) {
            CHECK(out[0].lossless);
            bool zero = true;
            for (float x : out[0].data) if (x != 0.0f) zero = false;
            CHECK(zero);
        }
    }

    // S10 adversarial finite extremes: no overflow, finite decode.
    reseed(0x405);
    {
        std::vector<float> a(T * D);
        for (size_t i = 0; i < a.size(); ++i) a[i] = (i % 2 == 0) ? 1e30f : -1e30f;
        StrKvConfig ec = cfg;
        ec.max_rel_error = 0.5;
        std::vector<uint8_t> wire;
        StrKvStats st;
        const StrKvStatus s = str_kv_encode_blocks({view_of(a, T, D)}, ec, wire, &st);
        CHECK(s == StrKvStatus::Ok || s == StrKvStatus::ErrorBudgetUnsatisfiable ||
              s == StrKvStatus::NoGain);
        if (s == StrKvStatus::Ok) {
            std::vector<StrKvDecodedBlock> out;
            CHECK(decode_ok(wire, ec, out));
            for (const auto & blk : out)
                for (float x : blk.data) CHECK(std::isfinite(x));
        }
    }

    // S11 NaN/Inf injected: typed rejection.
    {
        std::vector<float> a(T * D, 1.0f);
        a[17] = std::numeric_limits<float>::quiet_NaN();
        std::vector<uint8_t> wire;
        CHECK(str_kv_encode_blocks({view_of(a, T, D)}, cfg, wire, nullptr) ==
              StrKvStatus::NonFiniteInput);
        a[17] = std::numeric_limits<float>::infinity();
        CHECK(str_kv_encode_blocks({view_of(a, T, D)}, cfg, wire, nullptr) ==
              StrKvStatus::NonFiniteInput);
    }

    // S5 block-sparse with low-rank blocks.
    reseed(0x406);
    {
        std::vector<float> a(T * D, 0.0f);
        for (uint32_t t = 0; t < T; t += 4)
            for (uint32_t d = 0; d < D; d += 8)
                if (((t / 4 + d / 8) % 10) == 0) {
                    std::vector<float> u(4), v(8);
                    for (float & x : u) x = next_gauss();
                    for (float & x : v) x = next_gauss();
                    for (uint32_t i = 0; i < 4; ++i)
                        for (uint32_t j = 0; j < 8; ++j)
                            a[static_cast<size_t>(t + i) * D + d + j] = u[i] * v[j];
                }
        std::vector<uint8_t> wire;
        StrKvStats st;
        CHECK(str_kv_encode_blocks({view_of(a, T, D)}, cfg, wire, &st) == StrKvStatus::Ok);
        CHECK(st.ratio > 1.05);
        std::vector<StrKvDecodedBlock> out;
        CHECK(decode_ok(wire, cfg, out));
        check_certificates(out);
    }

    // Shape sweep (including non-power-of-two and degenerate 1x1), all of
    // which must round-trip honestly.
    const uint32_t shapes[4][2] = {{7, 48}, {1, 1}, {64, 128}, {128, 64}};
    for (const auto & shp : shapes) {
        reseed(0x407 + shp[0] + shp[1]);
        const uint32_t T2 = shp[0], D2 = shp[1];
        const uint32_t r = std::min<uint32_t>(4, std::min(T2, D2));
        const std::vector<float> b2 = make_low_rank(T2, D2, r, 0.01f);
        StrKvConfig c2 = cfg;
        c2.residual_codecs = {StrKvResidualCodec::Kvql};
        std::vector<uint8_t> wire2;
        StrKvStats st2;
        const StrKvStatus s2 = str_kv_encode_blocks({view_of(b2, T2, D2)}, c2, wire2, &st2);
        CHECK(s2 == StrKvStatus::Ok);
        if (s2 == StrKvStatus::Ok) {
            std::vector<StrKvDecodedBlock> out2;
            CHECK(decode_ok(wire2, c2, out2));
            CHECK(st2.certificate_violations == 0);
            check_certificates(out2);
        }
    }
}

// -----------------------------------------------------------------------------
// 6. Guards: tamper, truncation, shape, non-finite, basis
// -----------------------------------------------------------------------------

void write_u32_test(uint8_t * p, uint32_t v) {
    for (int i = 0; i < 4; ++i) p[i] = static_cast<uint8_t>((v >> (8 * i)) & 0xFFu);
}
void write_u64_test(uint8_t * p, uint64_t v) {
    for (int i = 0; i < 8; ++i) p[i] = static_cast<uint8_t>((v >> (8 * i)) & 0xFFu);
}
uint32_t read_u32_test(const uint8_t * p) {
    return static_cast<uint32_t>(p[0]) | static_cast<uint32_t>(p[1]) << 8 |
           static_cast<uint32_t>(p[2]) << 16 | static_cast<uint32_t>(p[3]) << 24;
}

// Recomputes the per-block FNV and the envelope wire SHA after a deliberate
// payload mutation, so the mutation reaches the structural decoder.
void reseal_single_block(std::vector<uint8_t> & wire) {
    const size_t table = kStrKvHeaderBytes;
    const uint32_t off = read_u32_test(wire.data() + table + 20);
    const uint32_t len = read_u32_test(wire.data() + table + 24);
    const size_t payload_start = table + kStrKvBlockEntryBytes;
    const uint64_t fnv = str_kv_fnv1a64(wire.data() + payload_start + off, len);
    write_u64_test(wire.data() + table + 28, fnv);
    std::memset(wire.data() + kStrKvOffsetWireSha, 0, 32);
    uint8_t sha[32];
    str_kv_sha256(wire.data(), wire.size(), sha);
    std::memcpy(wire.data() + kStrKvOffsetWireSha, sha, 32);
}

void test_guards_tamper_and_basis() {
    std::printf("[6] guards: tamper/truncation/shape/non-finite/basis\n");
    reseed(0x501);
    const uint32_t T = 32, D = 64;
    const std::vector<float> a = make_low_rank(T, D, 4, 0.01f);
    StrKvConfig cfg;
    cfg.min_ratio = 1.0;
    std::vector<uint8_t> wire;
    CHECK(str_kv_encode_blocks({view_of(a, T, D)}, cfg, wire, nullptr) == StrKvStatus::Ok);

    std::vector<StrKvDecodedBlock> out;
    {
        std::vector<uint8_t> w = wire;
        w[0] ^= 0xFF;
        CHECK(str_kv_decode_blocks(w.data(), w.size(), cfg, out, nullptr) ==
              StrKvStatus::BadMagic);
    }
    {
        std::vector<uint8_t> w = wire;
        w[kStrKvOffsetVersion] = 9;
        CHECK(str_kv_decode_blocks(w.data(), w.size(), cfg, out, nullptr) ==
              StrKvStatus::UnsupportedVersion);
    }
    {
        std::vector<uint8_t> w = wire;
        w[kStrKvOffsetHeaderBytes] = 100;
        CHECK(str_kv_decode_blocks(w.data(), w.size(), cfg, out, nullptr) ==
              StrKvStatus::MalformedHeader);
    }
    {
        std::vector<uint8_t> w = wire;
        w[kStrKvOffsetReserved] = 1;
        CHECK(str_kv_decode_blocks(w.data(), w.size(), cfg, out, nullptr) ==
              StrKvStatus::MalformedHeader);
    }
    {
        std::vector<uint8_t> w = wire;
        w[kStrKvOffsetFlags + 1] |= 0x01; // unknown flag bit 8
        CHECK(str_kv_decode_blocks(w.data(), w.size(), cfg, out, nullptr) ==
              StrKvStatus::MalformedHeader);
    }
    {
        std::vector<uint8_t> w = wire;
        write_u32_test(w.data() + kStrKvOffsetBlockCount, 0xFFFFFFFFu);
        CHECK(str_kv_decode_blocks(w.data(), w.size(), cfg, out, nullptr) ==
              StrKvStatus::BlockTableInvalid);
    }
    {
        std::vector<uint8_t> w = wire;
        w[kStrKvOffsetWireBytes] ^= 1;
        const StrKvStatus s = str_kv_decode_blocks(w.data(), w.size(), cfg, out, nullptr);
        CHECK(s == StrKvStatus::TruncatedWire || s == StrKvStatus::TrailingBytes);
    }
    {
        std::vector<uint8_t> w = wire;
        w.pop_back();
        CHECK(str_kv_decode_blocks(w.data(), w.size(), cfg, out, nullptr) ==
              StrKvStatus::TruncatedWire);
    }
    {
        std::vector<uint8_t> w = wire;
        w.push_back(0);
        CHECK(str_kv_decode_blocks(w.data(), w.size(), cfg, out, nullptr) ==
              StrKvStatus::TrailingBytes);
    }
    {
        // Payload tamper: per-block FNV fails before the SHA.
        std::vector<uint8_t> w = wire;
        w.back() ^= 0x01;
        CHECK(str_kv_decode_blocks(w.data(), w.size(), cfg, out, nullptr) ==
              StrKvStatus::ChecksumMismatch);
    }
    {
        // Table tamper: offset/length inconsistency or SHA mismatch.
        std::vector<uint8_t> w = wire;
        w[kStrKvHeaderBytes + 24] ^= 0x01;
        const StrKvStatus s = str_kv_decode_blocks(w.data(), w.size(), cfg, out, nullptr);
        CHECK(s == StrKvStatus::BlockTableInvalid || s == StrKvStatus::ChecksumMismatch ||
              s == StrKvStatus::ShaMismatch);
    }
    {
        // Resealed payload with a NaN TT core value must be rejected, never
        // silently returned. Force a TT base (no zero base, no residual) so the
        // mutated bytes are guaranteed to be core values.
        StrKvConfig ttcfg;
        ttcfg.min_ratio = 1.0;
        ttcfg.max_rel_error = 1.0;
        ttcfg.allow_zero_base = false;
        ttcfg.allow_matrix = false;
        ttcfg.tt_rank_ladder = {2};
        ttcfg.residual_codecs.clear();
        ttcfg.residual_bit_ladder.clear();
        std::vector<uint8_t> tw;
        CHECK(str_kv_encode_blocks({view_of(a, T, D)}, ttcfg, tw, nullptr) == StrKvStatus::Ok);
        const size_t tstart = kStrKvHeaderBytes + kStrKvBlockEntryBytes;
        const uint32_t toff = read_u32_test(tw.data() + kStrKvHeaderBytes + 20);
        const float nan = std::numeric_limits<float>::quiet_NaN();
        uint32_t bits = 0;
        std::memcpy(&bits, &nan, 4);
        write_u32_test(tw.data() + tstart + toff + kStrKvSubHeaderBytes, bits);
        reseal_single_block(tw);
        CHECK(str_kv_decode_blocks(tw.data(), tw.size(), ttcfg, out, nullptr) ==
              StrKvStatus::DecodeNonFinite);
    }
    {
        // Resealed shape mismatch (dim field changed).
        std::vector<uint8_t> w = wire;
        const size_t payload_start = kStrKvHeaderBytes + kStrKvBlockEntryBytes;
        const uint32_t off = read_u32_test(w.data() + kStrKvHeaderBytes + 20);
        const uint32_t dim = read_u32_test(w.data() + payload_start + off + 4);
        write_u32_test(w.data() + payload_start + off + 4, dim + 1);
        reseal_single_block(w);
        CHECK(str_kv_decode_blocks(w.data(), w.size(), cfg, out, nullptr) ==
              StrKvStatus::ShapeMismatch);
    }
    {
        // Non-canonical table rank slot must be rejected before decode.
        std::vector<uint8_t> w = wire;
        w[kStrKvHeaderBytes + 8] = 7; // rank[2]
        CHECK(str_kv_decode_blocks(w.data(), w.size(), cfg, out, nullptr) ==
              StrKvStatus::BlockTableInvalid);
    }
    {
        // t0 + t_len overflow in the table is rejected before any decode.
        std::vector<uint8_t> w = wire;
        write_u32_test(w.data() + kStrKvHeaderBytes + 12, 0xFFFFFFFFu);
        CHECK(str_kv_decode_blocks(w.data(), w.size(), cfg, out, nullptr) ==
              StrKvStatus::BlockTableInvalid);
    }
    {
        // Resealed overflowing dimension must be rejected, never allocated.
        std::vector<uint8_t> w = wire;
        const size_t payload_start = kStrKvHeaderBytes + kStrKvBlockEntryBytes;
        const uint32_t off = read_u32_test(w.data() + kStrKvHeaderBytes + 20);
        write_u32_test(w.data() + payload_start + off + 4, 0xFFFFFFFFu);
        reseal_single_block(w);
        CHECK(str_kv_decode_blocks(w.data(), w.size(), cfg, out, nullptr) ==
              StrKvStatus::DecodeOverflow);
    }
    {
        // Non-finite salience is rejected at the boundary.
        std::vector<float> sal(T, 1.0f);
        sal[0] = std::numeric_limits<float>::quiet_NaN();
        std::vector<uint8_t> w;
        CHECK(str_kv_encode_blocks({view_of(a, T, D, 0, 0, StrKvKind::Key, false, &sal)},
                                   cfg, w, nullptr) == StrKvStatus::InvalidArgument);
    }
    {
        // Byte budget that cannot even hold the cheapest rung is typed.
        StrKvConfig tiny = cfg;
        tiny.total_byte_budget = 1;
        std::vector<uint8_t> w;
        CHECK(str_kv_encode_blocks({view_of(a, T, D)}, tiny, w, nullptr) ==
              StrKvStatus::ByteBudgetUnsatisfiable);
    }
    {
        // All-in wire cap.
        StrKvConfig capped = cfg;
        capped.max_wire_bytes = 100;
        std::vector<uint8_t> w;
        CHECK(str_kv_encode_blocks({view_of(a, T, D)}, capped, w, nullptr) ==
              StrKvStatus::LimitExceeded);
    }

    // ---- PCA basis is required at restore and content-addressed -----------
    const uint32_t dim = 32;
    std::vector<float> basis(static_cast<size_t>(dim) * dim, 0.0f);
    // Gram-Schmidt over deterministic vectors.
    for (uint32_t i = 0; i < dim; ++i) {
        std::vector<double> v(dim);
        for (double & x : v) x = static_cast<double>(next_uni(-1.0f, 1.0f));
        for (uint32_t j = 0; j < i; ++j) {
            double dot = 0.0;
            for (uint32_t k = 0; k < dim; ++k) dot += v[k] * basis[static_cast<size_t>(j) * dim + k];
            for (uint32_t k = 0; k < dim; ++k) v[k] -= dot * basis[static_cast<size_t>(j) * dim + k];
        }
        double nrm = 0.0;
        for (double x : v) nrm += x * x;
        nrm = std::sqrt(nrm);
        for (uint32_t k = 0; k < dim; ++k)
            basis[static_cast<size_t>(i) * dim + k] = static_cast<float>(v[k] / nrm);
    }
    reseed(0x502);
    const std::vector<float> pa = make_low_rank(16, dim, 3, 0.0f);
    StrKvConfig pcfg;
    pcfg.min_ratio = 1.0;
    pcfg.pca_basis = basis;
    pcfg.allow_identity = false;
    pcfg.allow_hadamard = false;
    pcfg.allow_dct_tokens = false;
    pcfg.allow_combined = false;
    std::vector<uint8_t> pwire;
    StrKvStats pst;
    CHECK(str_kv_encode_blocks({view_of(pa, 16, dim)}, pcfg, pwire, &pst) == StrKvStatus::Ok);
    CHECK(pst.transform_counts[static_cast<int>(StrKvTransform::PcaBasis)] == 1);
    {
        StrKvConfig no_basis = pcfg;
        no_basis.pca_basis.clear();
        CHECK(str_kv_decode_blocks(pwire.data(), pwire.size(), no_basis, out, nullptr) ==
              StrKvStatus::BasisAbsent);
    }
    {
        StrKvConfig wrong = pcfg;
        for (uint32_t i = 0; i < dim; ++i) wrong.pca_basis[static_cast<size_t>(i) * dim + i] *= -1.0f;
        CHECK(str_kv_decode_blocks(pwire.data(), pwire.size(), wrong, out, nullptr) ==
              StrKvStatus::BasisMismatch);
    }
    CHECK(str_kv_decode_blocks(pwire.data(), pwire.size(), pcfg, out, nullptr) ==
          StrKvStatus::Ok);

    // Oversized / inconsistent shape override is rejected by config or skips
    // the TT candidate honestly.
    {
        StrKvConfig bad = cfg;
        bad.tt_d0 = 3;
        bad.tt_d1 = 3;
        bad.tt_d2 = 3;
        std::vector<uint8_t> w;
        StrKvStats st;
        CHECK(str_kv_encode_blocks({view_of(a, T, D)}, bad, w, &st) == StrKvStatus::Ok);
        CHECK(st.blocks == 1);
    }
}

// -----------------------------------------------------------------------------
// 7. Determinism, proxy metrics, drift monitor
// -----------------------------------------------------------------------------

void test_determinism_proxy_drift() {
    std::printf("[7] determinism + attention proxy + drift monitor\n");
    reseed(0x601);
    const uint32_t T = 32, D = 64;
    const std::vector<float> a = make_low_rank(T, D, 6, 0.01f);
    StrKvConfig cfg;
    cfg.min_ratio = 1.0;
    std::vector<uint8_t> w1, w2;
    CHECK(str_kv_encode_blocks({view_of(a, T, D)}, cfg, w1, nullptr) == StrKvStatus::Ok);
    CHECK(str_kv_encode_blocks({view_of(a, T, D)}, cfg, w2, nullptr) == StrKvStatus::Ok);
    CHECK(w1 == w2);

    // Attention proxy: identical logits, then a perturbation satisfying the
    // Lemma 5 bound KL <= 2*max|dz|.
    std::vector<float> z(32);
    for (float & x : z) x = next_uni(-2.0f, 2.0f);
    StrKvAttentionProxy same = str_kv_attention_proxy(z.data(), z.data(), 32);
    CHECK(same.ok);
    CHECK(same.kl == 0.0);
    CHECK(same.topk_overlap[0] == 1.0);
    CHECK(std::fabs(same.cosine - 1.0) < 1e-9);
    std::vector<float> zh = z;
    zh[3] += 0.5f;
    StrKvAttentionProxy pert = str_kv_attention_proxy(z.data(), zh.data(), 32);
    CHECK(pert.ok);
    CHECK(pert.kl > 0.0);
    CHECK(pert.kl <= pert.kl_bound + 1e-9);
    CHECK(pert.topk_overlap[0] <= 1.0);
    CHECK(pert.cosine <= 1.0 + 1e-9);
    {
        std::vector<float> bad = z;
        bad[0] = std::numeric_limits<float>::infinity();
        CHECK(!str_kv_attention_proxy(z.data(), bad.data(), 32).ok);
        CHECK(str_kv_attention_proxy(nullptr, z.data(), 32).reason[0] == 'N');
    }

    // Drift monitor: stationary control stays quiet; injected drift trips
    // Upgrade then Disable deterministically.
    StrKvDriftConfig dc;
    dc.band = 0.02;
    dc.decay = 0.9;
    dc.hysteresis = 2;
    StrKvDriftMonitor mon(dc);
    const StrKvDriftKey key{1, 2, StrKvKind::Key};
    CHECK(mon.observe(key, 0.001) == StrKvDriftAction::None);
    CHECK(mon.observe(key, 0.001) == StrKvDriftAction::None);
    CHECK(!mon.disabled(key));
    CHECK(mon.observe(key, 0.5) == StrKvDriftAction::None);  // ema ~0.05, count 1
    CHECK(mon.observe(key, 0.5) == StrKvDriftAction::Upgrade);
    CHECK(mon.observe(key, 0.5) == StrKvDriftAction::None);
    CHECK(mon.observe(key, 0.5) == StrKvDriftAction::Disable);
    CHECK(mon.disabled(key));
    CHECK(mon.alarms() == 2);
    CHECK(mon.upgrades() == 1);
    CHECK(mon.disables() == 1);
    mon.reset();
    CHECK(!mon.disabled(key));

    // Codec-level drift ladder: tiny band + repeated key drives raw fallback.
    reseed(0x602);
    std::vector<StrKvBlockView> seq;
    std::vector<std::vector<float>> keep;
    for (int i = 0; i < 6; ++i) {
        keep.push_back(make_low_rank(T, D, 4, 0.01f));
        seq.push_back(view_of(keep.back(), T, D, 9, 0, StrKvKind::Value));
    }
    StrKvConfig dcfg;
    dcfg.min_ratio = 1.0;
    dcfg.drift_enabled = true;
    dcfg.drift_band = 1e-7;
    dcfg.drift_hysteresis = 2;
    std::vector<uint8_t> dwire;
    StrKvStats dst;
    CHECK(str_kv_encode_blocks(seq, dcfg, dwire, &dst) == StrKvStatus::Ok);
    CHECK(dst.drift_alarms >= 1);
    CHECK(dst.drift_upgrades >= 1);
    CHECK(dst.drift_disabled >= 1);
    CHECK(dst.raw_blocks >= 1);
    std::vector<StrKvDecodedBlock> dout;
    CHECK(decode_ok(dwire, dcfg, dout));
    CHECK(dout.size() == seq.size());
}

// -----------------------------------------------------------------------------
// 8. Multi-block, lossless-mixed, anchors, residual codecs
// -----------------------------------------------------------------------------

void test_multiblock_mixed_anchor_residuals() {
    std::printf("[8] multi-block + lossless-mixed + anchors + residual codecs\n");
    reseed(0x701);
    const uint32_t T = 32, D = 64;
    std::vector<std::vector<float>> keep;
    for (int i = 0; i < 4; ++i) keep.push_back(make_low_rank(T, D, 4, 0.01f));
    std::vector<StrKvBlockView> blocks = {
        view_of(keep[0], T, D, 0, 0, StrKvKind::Key),
        view_of(keep[1], T, D, 0, 0, StrKvKind::Value),
        view_of(keep[2], T, D, 1, 1, StrKvKind::Key),
        view_of(keep[3], T, D, 1, 1, StrKvKind::Value),
    };
    StrKvConfig cfg;
    cfg.min_ratio = 1.0;
    std::vector<uint8_t> wire;
    StrKvStats st;
    CHECK(str_kv_encode_blocks(blocks, cfg, wire, &st) == StrKvStatus::Ok);
    CHECK(st.blocks == 4);
    std::vector<StrKvDecodedBlock> out;
    CHECK(decode_ok(wire, cfg, out));
    CHECK(out.size() == 4);
    for (size_t i = 0; i < out.size() && i < 4; ++i) {
        CHECK(out[i].layer == blocks[i].layer);
        CHECK(out[i].head == blocks[i].head);
        CHECK(out[i].kind == blocks[i].kind);
        CHECK(rel_error(keep[i], out[i].data) < 0.05);
    }

    // Lossless-mixed: one compressible block and one exactly-raw (zero) block.
    reseed(0x702);
    std::vector<float> good = make_low_rank(T, D, 4, 0.0f);
    std::vector<float> zeros(T * D, 0.0f);
    std::vector<StrKvBlockView> mixed = {
        view_of(good, T, D, 0, 0, StrKvKind::Key),
        view_of(zeros, T, D, 0, 1, StrKvKind::Key),
    };
    std::vector<uint8_t> mwire;
    StrKvStats mst;
    CHECK(str_kv_encode_blocks(mixed, cfg, mwire, &mst) == StrKvStatus::Ok);
    CHECK(mst.lossless_mixed);
    CHECK(mst.raw_blocks >= 1);
    std::vector<StrKvDecodedBlock> mout;
    CHECK(decode_ok(mwire, cfg, mout));
    CHECK(mout.size() == 2);
    if (mout.size() == 2) {
        bool exact = true;
        for (float x : mout[1].data) if (x != 0.0f) exact = false;
        CHECK(exact);
        CHECK(mout[1].lossless);
    }

    // Anchor policy: ProtectFinal tightens eps for the final anchor row.
    reseed(0x703);
    const std::vector<float> anchor = make_low_rank(T, D, 8, 0.03f);
    StrKvConfig protect;
    protect.min_ratio = 1.0;
    protect.max_rel_error = 0.04;
    protect.anchor_policy = StrKvAnchorPolicy::ProtectFinal;
    StrKvConfig uniform = protect;
    uniform.anchor_policy = StrKvAnchorPolicy::Uniform;
    std::vector<uint8_t> pw, uw;
    StrKvStats ps, us;
    CHECK(str_kv_encode_blocks({view_of(anchor, T, D, 0, 0, StrKvKind::Key, true)},
                               protect, pw, &ps) == StrKvStatus::Ok);
    CHECK(str_kv_encode_blocks({view_of(anchor, T, D, 0, 0, StrKvKind::Key, true)},
                               uniform, uw, &us) == StrKvStatus::Ok);
    CHECK(ps.rel_error_max <= us.rel_error_max + 1e-9);
    CHECK(pw.size() >= uw.size());

    // Residual codecs compose end to end.
    reseed(0x704);
    const std::vector<float> noisy = make_low_rank(T, D, 6, 0.04f);
    const StrKvResidualCodec codecs[3] = {StrKvResidualCodec::Kvql,
                                         StrKvResidualCodec::Kvmp,
                                         StrKvResidualCodec::Kvre};
    for (StrKvResidualCodec codec : codecs) {
        StrKvConfig rc;
        rc.min_ratio = 1.0;
        rc.max_rel_error = 1.0;
        rc.residual_codecs = {codec};
        rc.residual_bit_ladder = {8};
        rc.allow_raw_fallback = false;
        // The base rank alone is not emitted while a residual search is
        // configured (Plan 50 S7), so the residual stage must be used.
        rc.tt_rank_ladder = {4};
        rc.matrix_rank_ladder = {4};
        std::vector<uint8_t> rwire;
        StrKvStats rst;
        const StrKvStatus s =
            str_kv_encode_blocks({view_of(noisy, T, D)}, rc, rwire, &rst);
        CHECK(s == StrKvStatus::Ok);
        if (s == StrKvStatus::Ok) {
            CHECK(rst.residual_blocks >= 1);
            if (codec == StrKvResidualCodec::Kvql) CHECK(rst.kvql_blocks >= 1);
            if (codec == StrKvResidualCodec::Kvmp) CHECK(rst.kvmp_blocks >= 1);
            if (codec == StrKvResidualCodec::Kvre) CHECK(rst.kvre_blocks >= 1);
            std::vector<StrKvDecodedBlock> rout;
            CHECK(decode_ok(rwire, rc, rout));
            check_certificates(rout);
        }
    }
}

// -----------------------------------------------------------------------------
// 8b. Cut-wire sensitivity checks + deterministic hostile-input fuzz
// -----------------------------------------------------------------------------

void test_cutwires_and_fuzz() {
    std::printf("[8b] cut-wires: over-bound reject, refusal, canonicality, fuzz\n");
    // fp16 control sanity on exact known values.
    CHECK(fp16_roundtrip(1.0f) == 1.0f);
    CHECK(fp16_roundtrip(0.5f) == 0.5f);
    CHECK(fp16_roundtrip(-1.0f) == -1.0f);
    CHECK(fp16_roundtrip(-0.02f) == -fp16_roundtrip(0.02f));
    CHECK(fp16_roundtrip(65504.0f) == 65504.0f);
    CHECK(std::isinf(fp16_roundtrip(1e8f)));
    CHECK(std::fabs(fp16_roundtrip(1.0f / 3.0f) - 0.333251953125f) < 1e-12f);
    reseed(0x801);
    const uint32_t T = 32, D = 64;
    const std::vector<float> a = make_low_rank(T, D, 4, 0.02f);
    StrKvConfig cfg;
    cfg.min_ratio = 1.0;
    cfg.max_rel_error = 0.05;
    std::vector<uint8_t> wire;
    StrKvStats st;
    CHECK(str_kv_encode_blocks({view_of(a, T, D)}, cfg, wire, &st) == StrKvStatus::Ok);
    CHECK(st.compressed_blocks + st.sparse_blocks >= 1);

    // CW_KV_01 / KG-KV-1: a stored certificate below the measured error must
    // be rejected by the decoder, never silently returned.
    {
        std::vector<uint8_t> w = wire;
        const size_t payload_start = kStrKvHeaderBytes + kStrKvBlockEntryBytes;
        const uint32_t off = read_u32_test(w.data() + kStrKvHeaderBytes + 20);
        // sub-header: ... e_tt(+20), residual(+24), measured(+28), cert(+32)
        write_u32_test(w.data() + payload_start + off + 32, 0u); // cert = 0
        reseal_single_block(w);
        std::vector<StrKvDecodedBlock> out;
        CHECK(str_kv_decode_blocks(w.data(), w.size(), cfg, out, nullptr) ==
              StrKvStatus::CertificateViolation);
    }

    // CW_KV_06 / KG-KV-4: no raw fallback + unsatisfiable bound => typed refusal.
    {
        StrKvConfig strict = cfg;
        strict.allow_raw_fallback = false;
        strict.max_rel_error = 1e-9;
        std::vector<uint8_t> w;
        StrKvStats s2;
        CHECK(str_kv_encode_blocks({view_of(a, T, D)}, strict, w, &s2) ==
              StrKvStatus::NoGain);
        CHECK(w.empty());
        CHECK(s2.fallback_refusal == 1);
        CHECK(s2.status == StrKvStatus::NoGain);
    }

    // Admission arms: the certificate gate is a strict subset of the measured
    // gate, so it can never produce a smaller envelope for the same block.
    {
        StrKvConfig cm = cfg;
        cm.admission = StrKvAdmission::Certificate;
        std::vector<uint8_t> wm, wc;
        StrKvStats sm, sc;
        CHECK(str_kv_encode_blocks({view_of(a, T, D)}, cfg, wm, &sm) == StrKvStatus::Ok);
        CHECK(str_kv_encode_blocks({view_of(a, T, D)}, cm, wc, &sc) == StrKvStatus::Ok);
        CHECK(wc.size() >= wm.size());
        CHECK(sc.ratio <= sm.ratio + 1e-12);
    }

    // Non-canonical raw table entry (residual bits set on a lossless block) is
    // rejected before any decode. A zero block always takes the exact raw path.
    {
        const std::vector<float> z(T * D, 0.0f);
        std::vector<uint8_t> rw;
        StrKvStats rs;
        CHECK(str_kv_encode_blocks({view_of(z, T, D)}, cfg, rw, &rs) == StrKvStatus::Ok);
        CHECK(rs.raw_blocks >= 1);
        std::vector<uint8_t> w = rw;
        w[kStrKvHeaderBytes + 10] = 4; // bits field of the first table entry
        std::memset(w.data() + kStrKvOffsetWireSha, 0, 32);
        uint8_t sha[32];
        str_kv_sha256(w.data(), w.size(), sha);
        std::memcpy(w.data() + kStrKvOffsetWireSha, sha, 32);
        std::vector<StrKvDecodedBlock> out;
        CHECK(str_kv_decode_blocks(w.data(), w.size(), cfg, out, nullptr) ==
              StrKvStatus::NonCanonical);
    }

    // Allocator unconstrained mode saturates the budget without wrapping.
    {
        std::vector<StrKvAllocCell> cells(2);
        cells[0].kind = StrKvKind::Key;
        cells[0].rungs = {{100, 0.2}, {200, 0.1}};
        cells[1].kind = StrKvKind::Value;
        cells[1].rungs = {{100, 0.2}, {300, 0.05}};
        StrKvAllocConfig ac;
        ac.byte_budget = 0;
        const StrKvAllocResult r = str_kv_allocate(cells, ac);
        CHECK(r.ok);
        CHECK(r.chosen[0] == 1);
        CHECK(r.chosen[1] == 1);
        CHECK(r.total_bytes == 500);
    }

    // Deterministic hostile-input fuzz: every single-byte mutation of a valid
    // envelope must fail closed, and random buffers must never be accepted.
    {
        reseed(0x802);
        uint32_t rejected = 0;
        for (size_t trial = 0; trial < 200; ++trial) {
            std::vector<uint8_t> w = wire;
            const size_t pos = static_cast<size_t>(next_u64() % w.size());
            w[pos] ^= static_cast<uint8_t>(1u + (next_u64() % 255));
            std::vector<StrKvDecodedBlock> out;
            if (str_kv_decode_blocks(w.data(), w.size(), cfg, out, nullptr) != StrKvStatus::Ok)
                ++rejected;
        }
        CHECK_MSG(rejected == 200, "every single-byte mutation must fail closed");
        for (size_t trial = 0; trial < 200; ++trial) {
            const size_t len = static_cast<size_t>(next_u64() % 300);
            std::vector<uint8_t> junk(len);
            for (uint8_t & x : junk) x = static_cast<uint8_t>(next_u64());
            std::vector<StrKvDecodedBlock> out;
            CHECK(str_kv_decode_blocks(junk.data(), junk.size(), cfg, out, nullptr) !=
                  StrKvStatus::Ok);
            StrKvStats ist;
            CHECK(str_kv_inspect(junk.data(), junk.size(), &ist) != StrKvStatus::Ok);
        }
    }
}

// -----------------------------------------------------------------------------
// 9. Optional read-only R214 captured-KV evaluation (KVEX0001 bundle)
// -----------------------------------------------------------------------------

// The R214 capture is a KVEX0001 bundle:
//   magic[8] "KVEX0001", u32 version, n_slots, n_cells, n_head_kv, head_dim,
//   v_trans, reserved = 0, then per slot: u32 attn_slot, rows, cols followed by
//   rows*cols f32 K and rows*cols f32 V (cols = n_head_kv * head_dim).
// Parsing it as two bare planes silently shifts K into the header and mixes
// the tail of K into V; the layout is therefore validated explicitly.
struct R214Slot {
    uint32_t attn_slot = 0;
    uint32_t rows = 0;
    uint32_t cols = 0;
    std::vector<float> keys;
    std::vector<float> values;
};

struct R214Capture {
    bool ok = false;
    const char * reason = "NODATA:r214-capture-absent";
    uint32_t slots = 0;
    uint32_t cells = 0;
    uint32_t heads = 0;
    uint32_t head_dim = 0;
    uint32_t v_trans = 0;
    std::vector<R214Slot> layers;
};

uint32_t r214_u32(const uint8_t * p) {
    return static_cast<uint32_t>(p[0]) | static_cast<uint32_t>(p[1]) << 8 |
           static_cast<uint32_t>(p[2]) << 16 | static_cast<uint32_t>(p[3]) << 24;
}

bool load_r214_extract(R214Capture & cap) {
    cap = R214Capture{};
    const char * env = std::getenv("STR_KV_R214_EXTRACT");
    const std::string path = env != nullptr ? std::string(env)
                                           : std::string("/tmp/opencode/r214/capture/kv_extract.bin");
    std::ifstream in(path, std::ios::binary);
    if (!in) return false;
    std::vector<uint8_t> bytes((std::istreambuf_iterator<char>(in)),
                              std::istreambuf_iterator<char>());
    if (bytes.size() < 8 + 7 * 4 || std::memcmp(bytes.data(), "KVEX0001", 8) != 0) {
        cap.reason = "NODATA:r214-capture-bad-magic";
        return false;
    }
    const uint8_t * p = bytes.data() + 8;
    const uint32_t version = r214_u32(p);
    cap.slots = r214_u32(p + 4);
    cap.cells = r214_u32(p + 8);
    cap.heads = r214_u32(p + 12);
    cap.head_dim = r214_u32(p + 16);
    cap.v_trans = r214_u32(p + 20);
    const uint32_t reserved = r214_u32(p + 24);
    if (version != 1 || reserved != 0 || cap.slots == 0 || cap.slots > 256 ||
        cap.cells == 0 || cap.heads == 0 || cap.head_dim == 0) {
        cap.reason = "NODATA:r214-capture-header-invalid";
        return false;
    }
    size_t off = 8 + 7 * 4;
    const uint64_t cols64 = static_cast<uint64_t>(cap.heads) * cap.head_dim;
    for (uint32_t s = 0; s < cap.slots; ++s) {
        if (off + 12 > bytes.size()) {
            cap.reason = "NODATA:r214-capture-truncated-slot";
            return false;
        }
        R214Slot sl;
        sl.attn_slot = r214_u32(bytes.data() + off);
        sl.rows = r214_u32(bytes.data() + off + 4);
        sl.cols = r214_u32(bytes.data() + off + 8);
        off += 12;
        if (sl.cols != cols64 || sl.rows != cap.cells) {
            cap.reason = "NODATA:r214-capture-slot-shape-mismatch";
            return false;
        }
        const uint64_t elems = static_cast<uint64_t>(sl.rows) * sl.cols;
        if (elems > (1ull << 26) || off + elems * 8ull > bytes.size()) {
            cap.reason = "NODATA:r214-capture-truncated-slot-data";
            return false;
        }
        sl.keys.resize(static_cast<size_t>(elems));
        sl.values.resize(static_cast<size_t>(elems));
        std::memcpy(sl.keys.data(), bytes.data() + off, static_cast<size_t>(elems) * 4);
        off += static_cast<size_t>(elems) * 4;
        std::memcpy(sl.values.data(), bytes.data() + off, static_cast<size_t>(elems) * 4);
        off += static_cast<size_t>(elems) * 4;
        cap.layers.push_back(std::move(sl));
    }
    if (off != bytes.size()) {
        cap.reason = "NODATA:r214-capture-trailing-bytes";
        return false;
    }
    cap.ok = true;
    cap.reason = "OK";
    return true;
}

// Extracts one [cells x head_dim] block for (slot, head, K/V) from a parsed
// KVEX0001 bundle. Slot rows are [cells, heads * head_dim] row-major.
std::vector<float> r214_block(const R214Capture & cap, bool value,
                              uint32_t slot, uint32_t head) {
    const R214Slot & L = cap.layers[slot];
    const std::vector<float> & src = value ? L.values : L.keys;
    std::vector<float> out(static_cast<size_t>(L.rows) * cap.head_dim);
    for (uint32_t t = 0; t < L.rows; ++t) {
        for (uint32_t d = 0; d < cap.head_dim; ++d) {
            out[static_cast<size_t>(t) * cap.head_dim + d] =
                src[static_cast<size_t>(t) * L.cols + static_cast<size_t>(head) * cap.head_dim + d];
        }
    }
    return out;
}

struct EvalRow {
    std::string name;
    double ratio = 0.0;
    double error = 1.0;
    double attn_kl = -1.0;
    double top1 = -1.0;
    size_t wire_bytes = 0;
    bool ok = false;
    std::vector<float> decoded;
};

// Aggregate captured-KV sweep over every (slot, head, K/V) block. Reports
// mean all-in ratio, mean relative error, synthetic-query attention KL and
// Pareto-frontier counts for STR-KV versus the fixed controls. Queries are
// seeded synthetic vectors (the public state API exposes no Q), so this is a
// captured-KV codec/attention proxy, never full-model quality.
void test_r214_aggregate(const R214Capture & cap) {
    struct Agg {
        uint32_t blocks = 0, ok = 0, frontier = 0, kl_n = 0;
        double ratio = 0.0, err = 0.0, kl = 0.0;
    };
    enum { kAggCodecs = 6 };
    const char * const names[kAggCodecs] = {"STRK", "fp16-raw", "KVQL-8", "KVQL-4",
                                            "KVRE-8", "KVMP-8"};
    Agg agg[2][kAggCodecs];

    // One STRK arm, reused by the matched table and the budget ladder.
    auto encode_strk = [](const std::vector<float> & block, uint32_t T, uint32_t D,
                          StrKvKind kind, double eps, double & ratio, double & err,
                          std::vector<float> & decoded) {
        StrKvConfig cfg;
        cfg.min_ratio = 1.0;
        cfg.max_rel_error = eps;
        cfg.residual_codecs = {StrKvResidualCodec::Kvql, StrKvResidualCodec::Kvmp,
                               StrKvResidualCodec::Kvre};
        cfg.residual_bit_ladder = {2, 4, 6, 8};
        std::vector<uint8_t> wire;
        StrKvStats st;
        if (str_kv_encode_blocks({view_of(block, T, D, 0, 0, kind)}, cfg, wire, &st) !=
            StrKvStatus::Ok)
            return false;
        ratio = st.ratio;
        err = st.rel_error_max;
        decoded.clear();
        std::vector<StrKvDecodedBlock> out;
        if (str_kv_decode_blocks(wire.data(), wire.size(), cfg, out, nullptr) ==
                StrKvStatus::Ok && out.size() == 1)
            decoded = out[0].data;
        return true;
    };

    uint64_t qs = 0x0BADC0DE12345678ULL;
    auto qnext = [&qs]() {
        qs += 0x9E3779B97F4A7C15ULL;
        uint64_t z = qs;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    };

    for (uint32_t slot = 0; slot < cap.slots; ++slot) {
        for (uint32_t head = 0; head < cap.heads; ++head) {
            for (int v = 0; v < 2; ++v) {
                const bool value = v == 1;
                const std::vector<float> block = r214_block(cap, value, slot, head);
                const uint32_t T = cap.cells, D = cap.head_dim;
                const StrKvKind kind = value ? StrKvKind::Value : StrKvKind::Key;
                std::vector<EvalRow> rows(kAggCodecs);
                for (int i = 0; i < kAggCodecs; ++i) rows[i].name = names[i];

                // STRK.
                {
                    double ratio = 0.0, err = 0.0;
                    std::vector<float> decoded;
                    if (encode_strk(block, T, D, kind, 0.05, ratio, err, decoded)) {
                        rows[0].ok = true;
                        rows[0].ratio = ratio;
                        rows[0].error = err;
                        rows[0].decoded = std::move(decoded);
                    }
                }
                // fp16 raw.
                rows[1].ok = true;
                rows[1].ratio = 2.0;
                rows[1].decoded.resize(block.size());
                for (size_t i = 0; i < block.size(); ++i)
                    rows[1].decoded[i] = fp16_roundtrip(block[i]);
                rows[1].error = rel_error(block, rows[1].decoded);
                // KVQL-8 / KVQL-4.
                for (int t = 0; t < 2; ++t) {
                    const uint8_t bits = t == 0 ? 8 : 4;
                    EvalRow & row = rows[2 + t];
                    cyber_llama::kvquant::KvQuantConfig qc;
                    qc.block_size = 32;
                    qc.bits = bits;
                    qc.rotate = true;
                    std::vector<uint8_t> wire;
                    cyber_llama::kvquant::KvQuantStats qst;
                    if (cyber_llama::kvquant::kv_quant_encode(block.data(), block.size(), qc,
                                                             wire, &qst) ==
                        cyber_llama::kvquant::KvQuantStatus::Ok) {
                        row.ok = true;
                        row.ratio = static_cast<double>(block.size() * 4) / wire.size();
                        row.error = qst.rel_frobenius_error;
                        cyber_llama::kvquant::kv_quant_decode(wire.data(), wire.size(),
                                                             row.decoded, &qst);
                    }
                }
                // KVRE-8.
                {
                    EvalRow & row = rows[4];
                    cyber_llama::kvrotent::KvRotConfig rc;
                    rc.block_size = 32;
                    rc.bits = 8;
                    rc.rotate = true;
                    std::vector<uint8_t> wire;
                    cyber_llama::kvrotent::KvRotStats rs;
                    if (cyber_llama::kvrotent::kv_rot_encode(block.data(), T, D, rc, wire, &rs) ==
                        cyber_llama::kvrotent::KvRotStatus::Ok) {
                        row.ok = true;
                        row.ratio = static_cast<double>(block.size() * 4) / wire.size();
                        row.error = rs.rel_frobenius_error;
                        uint32_t rr = 0, ww = 0;
                        cyber_llama::kvrotent::kv_rot_decode(wire.data(), wire.size(),
                                                            row.decoded, &rr, &ww, &rs);
                    }
                }
                // KVMP-8.
                {
                    EvalRow & row = rows[5];
                    cyber_llama::kvmp::KvMpConfig m;
                    m.tile_size = 64;
                    m.rotate = true;
                    m.allow_raw_tiles = true;
                    m.max_rel_error = 1.0;
                    for (uint32_t i = 0; i < cyber_llama::kvmp::kKvMpWidthLevels; ++i)
                        m.allow_bits[i] = false;
                    m.allow_bits[5] = true;
                    std::vector<uint8_t> wire;
                    cyber_llama::kvmp::KvMpStats ms;
                    if (cyber_llama::kvmp::kv_mp_encode(block.data(), block.size(), m, wire, &ms) ==
                        cyber_llama::kvmp::KvMpStatus::Ok) {
                        row.ok = true;
                        row.ratio = static_cast<double>(block.size() * 4) / wire.size();
                        row.error = ms.rel_frobenius_error;
                        cyber_llama::kvmp::kv_mp_decode(wire.data(), wire.size(),
                                                       row.decoded, &ms);
                    }
                }

                // Synthetic-query attention proxy for K blocks.
                std::vector<double> qsig;
                if (!value) {
                    qsig.resize(D);
                    for (double & x : qsig) {
                        const double u = static_cast<double>(qnext() >> 11) *
                                         (1.0 / 9007199254740992.0);
                        x = (u - 0.5) * 4.0;
                    }
                }
                for (int i = 0; i < kAggCodecs; ++i) {
                    EvalRow & row = rows[i];
                    if (!row.ok) continue;
                    Agg & A = agg[v][i];
                    ++A.blocks;
                    ++A.ok;
                    A.ratio += row.ratio;
                    A.err += row.error;
                    if (!value && row.decoded.size() == block.size()) {
                        std::vector<float> logits_full(T), logits_comp(T);
                        for (uint32_t t = 0; t < T; ++t) {
                            double af = 0.0, ac = 0.0;
                            for (uint32_t d = 0; d < D; ++d) {
                                af += qsig[d] * static_cast<double>(block[t * D + d]);
                                ac += qsig[d] * static_cast<double>(row.decoded[t * D + d]);
                            }
                            logits_full[t] = static_cast<float>(af);
                            logits_comp[t] = static_cast<float>(ac);
                        }
                        const StrKvAttentionProxy px =
                            str_kv_attention_proxy(logits_full.data(), logits_comp.data(), T);
                        if (px.ok) {
                            A.kl += px.kl;
                            ++A.kl_n;
                        }
                    }
                }
                // Frontier over (higher ratio, lower error).
                for (int i = 0; i < kAggCodecs; ++i) {
                    if (!rows[i].ok) continue;
                    bool dominated = false;
                    for (int j = 0; j < kAggCodecs; ++j) {
                        if (i == j || !rows[j].ok) continue;
                        const bool ge = rows[j].ratio >= rows[i].ratio;
                        const bool le = rows[j].error <= rows[i].error + 1e-12;
                        const bool strict = rows[j].ratio > rows[i].ratio ||
                                            rows[j].error < rows[i].error - 1e-12;
                        if (ge && le && strict) { dominated = true; break; }
                    }
                    if (!dominated) ++agg[v][i].frontier;
                }
            }
        }
    }

    const uint32_t total_blocks = cap.slots * cap.heads * 2;
    std::printf("  aggregate captured sweep (%u blocks = %u slots x %u heads x K/V; "
                "synthetic seeded queries for K; means over ok rows):\n",
                total_blocks, cap.slots, cap.heads);
    for (int v = 0; v < 2; ++v) {
        std::printf("    %s blocks:\n", v ? "V" : "K");
        for (int i = 0; i < kAggCodecs; ++i) {
            const Agg & A = agg[v][i];
            if (A.ok == 0) {
                std::printf("      %-9s NODATA\n", names[i]);
                continue;
            }
            std::printf("      %-9s ok=%u/%u mean_ratio=%.4f mean_rel=%.6f",
                        names[i], A.ok, A.blocks, A.ratio / A.ok, A.err / A.ok);
            if (A.kl_n > 0) std::printf(" mean_q_kl=%.4e", A.kl / A.kl_n);
            std::printf(" frontier=%u\n", A.frontier);
        }
    }
    // STRK error-budget ladder on K blocks: contextualises the fixed control
    // operating points above (KVQL-8 is one point; STRK moves along a grid).
    std::printf("  STRK K error-budget ladder (mean over %u blocks):\n", cap.slots * cap.heads);
    for (double eps : {0.02, 0.01, 0.005}) {
        double sr = 0.0, se = 0.0;
        uint32_t ok = 0;
        for (uint32_t slot = 0; slot < cap.slots; ++slot) {
            for (uint32_t head = 0; head < cap.heads; ++head) {
                const std::vector<float> block = r214_block(cap, false, slot, head);
                double ratio = 0.0, err = 0.0;
                std::vector<float> decoded;
                if (!encode_strk(block, cap.cells, cap.head_dim, StrKvKind::Key, eps,
                                 ratio, err, decoded))
                    continue;
                ++ok;
                sr += ratio;
                se += err;
            }
        }
        std::printf("    eps=%.3f ok=%u mean_ratio=%.4f mean_rel=%.6f\n", eps, ok, sr / ok,
                    se / ok);
    }

    CHECK(agg[0][0].ok == cap.slots * cap.heads);
    CHECK(agg[1][0].ok == cap.slots * cap.heads);
    CHECK(agg[0][0].frontier >= 1);
    CHECK(agg[1][0].frontier >= 1);
}

void test_r214_optional() {
    std::printf("[9] optional R214 captured-KV evaluation\n");
    R214Capture cap;
    if (!load_r214_extract(cap)) {
        std::printf("  %s (set STR_KV_R214_EXTRACT to enable)\n", cap.reason);
        CHECK_MSG(true, "NODATA:r214-capture-absent");
        return;
    }
    std::printf("  OBSERVED-CAPTURED: R214 KVEX0001 bundle, %u slots x %u cells x %u heads x %u dim "
                "(v_trans=%u); queries synthetic (seeded), no real Q, no model-quality claim\n",
                cap.slots, cap.cells, cap.heads, cap.head_dim, cap.v_trans);

    // Synthetic query for the attention-output proxy: the R214 capture carries
    // K/V only (the public state API exposes no Q), so q is a seeded vector.
    uint64_t qseed = 0x5232343051564531ULL;
    auto qnext = [&qseed]() {
        qseed += 0x9E3779B97F4A7C15ULL;
        uint64_t z = qseed;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    };
    std::vector<float> q(cap.head_dim);
    for (float & x : q) {
        const double u = static_cast<double>(qnext() >> 11) * (1.0 / 9007199254740992.0);
        x = static_cast<float>((u - 0.5) * 4.0);
    }

    for (int v = 0; v < 2; ++v) {
        const bool value = v == 1;
        const std::vector<float> block = r214_block(cap, value, 0, 0);
        const uint32_t T = cap.cells, D = cap.head_dim;
        std::vector<EvalRow> rows;
        size_t strk_wire = 0;

        // STR-KV.
        {
            StrKvConfig cfg;
            cfg.min_ratio = 1.0;
            cfg.max_rel_error = 0.05;
            cfg.residual_codecs = {StrKvResidualCodec::Kvql, StrKvResidualCodec::Kvmp,
                                   StrKvResidualCodec::Kvre};
            cfg.residual_bit_ladder = {2, 4, 6, 8};
            std::vector<uint8_t> wire;
            StrKvStats st;
            EvalRow row;
            row.name = "STRK";
            if (str_kv_encode_blocks({view_of(block, T, D, 0, 0,
                                             value ? StrKvKind::Value : StrKvKind::Key)},
                                     cfg, wire, &st) == StrKvStatus::Ok) {
                row.ok = true;
                row.ratio = st.ratio;
                row.error = st.rel_error_max;
                row.wire_bytes = wire.size();
                strk_wire = wire.size();
                std::vector<StrKvDecodedBlock> out;
                if (str_kv_decode_blocks(wire.data(), wire.size(), cfg, out, nullptr) ==
                        StrKvStatus::Ok && out.size() == 1) {
                    row.decoded = out[0].data;
                }
            }
            rows.push_back(std::move(row));
        }
        // Matched controls: fp32 raw, fp16 raw, int8/int4 per token.
        {
            EvalRow row;
            row.name = "fp32-raw";
            row.ok = true;
            row.ratio = 1.0;
            row.error = 0.0;
            row.decoded = block;
            row.wire_bytes = block.size() * 4;
            rows.push_back(std::move(row));
        }
        {
            EvalRow row;
            row.name = "fp16-raw";
            row.ok = true;
            row.ratio = 2.0;
            row.decoded.resize(block.size());
            for (size_t i = 0; i < block.size(); ++i) row.decoded[i] = fp16_roundtrip(block[i]);
            row.error = rel_error(block, row.decoded);
            row.wire_bytes = block.size() * 2;
            rows.push_back(std::move(row));
        }
        for (int bits : {8, 4}) {
            EvalRow row;
            row.name = "int" + std::to_string(bits) + "-tok";
            row.decoded = per_token_int(block, T, D, bits == 8 ? 127 : 7);
            row.error = rel_error(block, row.decoded);
            row.ratio = per_token_int_ratio(T, D, bits);
            row.ok = true;
            row.wire_bytes = static_cast<size_t>(std::llround(static_cast<double>(block.size() * 4) / row.ratio));
            rows.push_back(std::move(row));
        }
        // MPS-only matched control: the same pipeline with the multi-mode TT
        // and the zero base disabled, choosing the largest 2-D rank whose
        // all-in wire does not exceed the STRK wire (equal-or-fewer bytes).
        if (strk_wire > 0) {
            EvalRow best;
            best.name = "MPS-only";
            for (uint32_t r : {1u, 2u, 4u, 8u, 16u, 32u}) {
                StrKvConfig mc;
                mc.min_ratio = 1.0;
                mc.max_rel_error = 0.05;
                mc.residual_codecs = {StrKvResidualCodec::Kvql};
                mc.residual_bit_ladder = {2, 4, 6, 8};
                mc.allow_tt = false;
                mc.allow_zero_base = false;
                mc.matrix_rank_ladder = {r};
                std::vector<uint8_t> w;
                StrKvStats s2;
                if (str_kv_encode_blocks({view_of(block, T, D, 0, 0,
                                                 value ? StrKvKind::Value : StrKvKind::Key)},
                                         mc, w, &s2) != StrKvStatus::Ok) continue;
                if (w.size() > strk_wire) continue;
                if (!best.ok || w.size() > best.wire_bytes) {
                    best.ok = true;
                    best.ratio = s2.ratio;
                    best.error = s2.rel_error_max;
                    best.wire_bytes = w.size();
                    std::vector<StrKvDecodedBlock> out;
                    if (str_kv_decode_blocks(w.data(), w.size(), mc, out, nullptr) ==
                            StrKvStatus::Ok && out.size() == 1)
                        best.decoded = out[0].data;
                }
            }
            rows.push_back(std::move(best));
        }
        // KVQL 8 / 4 / 2.
        for (uint8_t bits : {8, 4, 2}) {
            EvalRow row;
            row.name = "KVQL-" + std::to_string(bits);
            cyber_llama::kvquant::KvQuantConfig qc;
            qc.block_size = 32;
            qc.bits = bits;
            qc.rotate = true;
            std::vector<uint8_t> wire;
            cyber_llama::kvquant::KvQuantStats qs;
            if (cyber_llama::kvquant::kv_quant_encode(block.data(), block.size(), qc, wire, &qs) ==
                cyber_llama::kvquant::KvQuantStatus::Ok) {
                row.ok = true;
                row.ratio = static_cast<double>(block.size() * 4) / wire.size();
                row.error = qs.rel_frobenius_error;
                cyber_llama::kvquant::kv_quant_decode(wire.data(), wire.size(), row.decoded, &qs);
            }
            rows.push_back(std::move(row));
        }
        // KVMP 8 / 4.
        for (uint8_t bits : {8, 4}) {
            EvalRow row;
            row.name = "KVMP-" + std::to_string(bits);
            cyber_llama::kvmp::KvMpConfig m;
            m.tile_size = 64;
            m.rotate = true;
            m.allow_raw_tiles = true;
            m.max_rel_error = 1.0;
            for (uint32_t i = 0; i < cyber_llama::kvmp::kKvMpWidthLevels; ++i)
                m.allow_bits[i] = false;
            m.allow_bits[bits == 8 ? 5 : 2] = true;
            std::vector<uint8_t> wire;
            cyber_llama::kvmp::KvMpStats ms;
            if (cyber_llama::kvmp::kv_mp_encode(block.data(), block.size(), m, wire, &ms) ==
                cyber_llama::kvmp::KvMpStatus::Ok) {
                row.ok = true;
                row.ratio = static_cast<double>(block.size() * 4) / wire.size();
                row.error = ms.rel_frobenius_error;
                cyber_llama::kvmp::kv_mp_decode(wire.data(), wire.size(), row.decoded, &ms);
            }
            rows.push_back(std::move(row));
        }
        // KVRE 8 / 4.
        for (uint8_t bits : {8, 4}) {
            EvalRow row;
            row.name = "KVRE-" + std::to_string(bits);
            cyber_llama::kvrotent::KvRotConfig rc;
            rc.block_size = 32;
            rc.bits = bits;
            rc.rotate = true;
            std::vector<uint8_t> wire;
            cyber_llama::kvrotent::KvRotStats rs;
            if (cyber_llama::kvrotent::kv_rot_encode(block.data(), T, D, rc, wire, &rs) ==
                cyber_llama::kvrotent::KvRotStatus::Ok) {
                row.ok = true;
                row.ratio = static_cast<double>(block.size() * 4) / wire.size();
                row.error = rs.rel_frobenius_error;
                uint32_t rr = 0, ww = 0;
                cyber_llama::kvrotent::kv_rot_decode(wire.data(), wire.size(), row.decoded,
                                                    &rr, &ww, &rs);
            }
            rows.push_back(std::move(row));
        }
        // ASTR.
        {
            EvalRow row;
            row.name = "ASTR";
            cyber_llama::astr::AstrConfig ac;
            ac.max_rank = 8;
            ac.max_rel_error = 0.05;
            ac.block_sizes = {8, 16, 32, 64};
            ac.bit_ladder = {0, 2, 4, 6, 8};
            std::vector<uint8_t> wire;
            cyber_llama::astr::AstrStats as;
            if (cyber_llama::astr::astr_kv_compress(block.data(), T, D, nullptr, ac, wire, &as) == 0) {
                row.ok = true;
                row.ratio = as.compression_ratio;
                row.error = as.rel_frobenius_error;
                uint32_t tt = 0, dd = 0;
                cyber_llama::astr::astr_kv_decompress(wire.data(), wire.size(), row.decoded,
                                                     &tt, &dd, &as);
            }
            rows.push_back(std::move(row));
        }
        // SHARD-KV.
        {
            EvalRow row;
            row.name = "SHARD";
            cyber_llama::shardkv::ShardKvConfig sc;
            sc.max_rank = 8;
            sc.target_residual_bits = 4.0;
            sc.max_rel_error = 0.05;
            sc.allow_lossless_fallback = true;
            std::vector<uint8_t> wire;
            cyber_llama::shardkv::ShardKvStats ss;
            if (cyber_llama::shardkv::shard_kv_encode(block.data(), T, D, nullptr, sc,
                                                     wire, &ss) ==
                cyber_llama::shardkv::ShardKvStatus::Ok) {
                row.ok = true;
                row.ratio = ss.compression_ratio;
                row.error = ss.rel_frobenius_error;
                uint32_t tt = 0, dd = 0;
                cyber_llama::shardkv::shard_kv_decode(wire.data(), wire.size(), row.decoded,
                                                     &tt, &dd, &ss);
            }
            rows.push_back(std::move(row));
        }
        // Lloyd-Max shared codebook, 6 bits.
        {
            EvalRow row;
            row.name = "Lloyd-6b";
            cyber_llama::kvlloyd::LloydConfig lc;
            lc.row_width = D;
            lc.levels = 64;
            lc.scope = cyber_llama::kvlloyd::LloydScope::Shared;
            lc.rotate = true;
            lc.exact_fallback = true;
            lc.max_rel_error = 0.05;
            std::vector<uint8_t> wire;
            cyber_llama::kvlloyd::LloydStats ls;
            if (cyber_llama::kvlloyd::lloyd_encode(block.data(), block.size(), lc, wire, &ls) ==
                cyber_llama::kvlloyd::LloydStatus::Ok) {
                row.ok = true;
                row.ratio = ls.compression_ratio;
                row.error = ls.rel_frobenius_error;
                cyber_llama::kvlloyd::lloyd_decode(wire.data(), wire.size(), row.decoded, &ls);
            }
            rows.push_back(std::move(row));
        }

        // Synthetic-query attention proxy on K blocks (no real Q exists).
        if (!value) {
            std::vector<float> logits_full(T);
            for (uint32_t t = 0; t < T; ++t) {
                double acc = 0.0;
                for (uint32_t d = 0; d < D; ++d)
                    acc += static_cast<double>(q[d]) * static_cast<double>(block[t * D + d]);
                logits_full[t] = static_cast<float>(acc);
            }
            for (EvalRow & r : rows) {
                if (!r.ok || r.decoded.size() != block.size()) continue;
                std::vector<float> logits_comp(T);
                for (uint32_t t = 0; t < T; ++t) {
                    double acc = 0.0;
                    for (uint32_t d = 0; d < D; ++d)
                        acc += static_cast<double>(q[d]) * static_cast<double>(r.decoded[t * D + d]);
                    logits_comp[t] = static_cast<float>(acc);
                }
                const StrKvAttentionProxy px =
                    str_kv_attention_proxy(logits_full.data(), logits_comp.data(), T);
                if (px.ok) {
                    r.attn_kl = px.kl;
                    r.top1 = px.topk_overlap[0];
                }
            }
        }

        std::printf("  %s block (raw %zu B):\n", value ? "V" : "K", block.size() * 4);
        uint32_t frontier = 0;
        for (const EvalRow & r : rows) {
            if (!r.ok) {
                std::printf("    %-9s NODATA\n", r.name.c_str());
                continue;
            }
            bool dominated = false;
            for (const EvalRow & qr : rows) {
                if (!qr.ok || &qr == &r) continue;
                const bool ge_bytes = qr.ratio >= r.ratio;
                const bool le_err = qr.error <= r.error + 1e-12;
                const bool strict = qr.ratio > r.ratio || qr.error < r.error - 1e-12;
                if (ge_bytes && le_err && strict) { dominated = true; break; }
            }
            if (!dominated) ++frontier;
            if (!value && r.attn_kl >= 0.0) {
                std::printf("    %-9s ratio=%.4f rel_error=%.6f q_kl=%.3e top1=%.2f%s\n",
                            r.name.c_str(), r.ratio, r.error, r.attn_kl, r.top1,
                            dominated ? "" : "  [frontier]");
            } else {
                std::printf("    %-9s ratio=%.4f rel_error=%.6f%s\n", r.name.c_str(), r.ratio,
                            r.error, dominated ? "" : "  [frontier]");
            }
        }
        std::printf("    Pareto frontier size=%u of %zu (higher ratio, lower error)\n",
                    frontier, rows.size());
        CHECK(frontier >= 1);
        bool strk_ok = false;
        for (const EvalRow & r : rows)
            if (r.name == "STRK" && r.ok && r.ratio >= 0.9) strk_ok = true;
        CHECK_MSG(strk_ok, "STRK must produce an honest row on captured KV");
        if (!value) {
            uint32_t kl_frontier = 0;
            for (const EvalRow & r : rows) {
                if (!r.ok || r.attn_kl < 0.0) continue;
                bool dominated = false;
                for (const EvalRow & qr : rows) {
                    if (!qr.ok || qr.attn_kl < 0.0 || &qr == &r) continue;
                    if (qr.ratio >= r.ratio && qr.attn_kl <= r.attn_kl + 1e-12 &&
                        (qr.ratio > r.ratio || qr.attn_kl < r.attn_kl - 1e-12)) {
                        dominated = true;
                        break;
                    }
                }
                if (!dominated) ++kl_frontier;
            }
            std::printf("    synthetic-query KL frontier size=%u (higher ratio, lower KL)\n",
                        kl_frontier);
            CHECK(kl_frontier >= 1);
        }
    }
    test_r214_aggregate(cap);
}

} // namespace

int main() {
    std::printf("STR-KV tests: SYNTHETIC fixtures (plus optional OBSERVED-CAPTURED R214); "
                "classical CPU; no quantum claim\n");
    test_status_config_hashes();
    test_low_rank_roundtrip();
    test_budget_selection_and_allocator();
    test_tt_vs_matrix_control();
    test_distributions_and_honest_negatives();
    test_guards_tamper_and_basis();
    test_determinism_proxy_drift();
    test_multiblock_mixed_anchor_residuals();
    test_cutwires_and_fuzz();
    test_r214_optional();
    std::printf("SUMMARY passed=%d failed=%d\n", g_tr.passed, g_tr.failed);
    return g_tr.failed == 0 ? 0 : 1;
}
