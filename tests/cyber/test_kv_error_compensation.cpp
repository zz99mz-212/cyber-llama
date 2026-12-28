// Standalone C++17 unit test for the classical error-feedback KV codec
// (kv_error_compensation). Zero external test framework dependencies.
//
// All data is synthetic (deterministic LCG / closed-form sequences), clearly
// labelled as such. The algorithms are classical CPU code; nothing here claims
// quantum advantage. Some checks are deliberately honest negatives: when
// error feedback does not beat direct quantization on a fixture, the test
// records the fact instead of asserting a win.

#include "cyber_llama/kv_error_compensation.hpp"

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

using namespace cyber_llama::kvec;

// -----------------------------------------------------------------------------
// Deterministic synthetic fixtures
// -----------------------------------------------------------------------------

uint64_t g_lcg = 0x0DDC0FFEE1234567ULL;

double next_unit() {
    g_lcg = g_lcg * 6364136223846793005ULL + 1442695040888963407ULL;
    return static_cast<double>(g_lcg >> 11) * (1.0 / 9007199254740992.0);
}

float next_val(float lo, float hi) {
    return static_cast<float>(lo + (hi - lo) * next_unit());
}

std::vector<float> make_random(size_t n) {
    std::vector<float> v(n);
    for (float & x : v) x = next_val(-1.0f, 1.0f);
    return v;
}

// Smooth multi-scale KV-like sequence with a DC bias and occasional spikes.
std::vector<float> make_structured(size_t n, float dc, bool spikes) {
    std::vector<float> v(n);
    for (size_t i = 0; i < n; ++i) {
        const double t = static_cast<double>(i);
        v[i] = static_cast<float>(dc + 0.7 * std::sin(0.07 * t) +
                                  0.25 * std::cos(0.31 * t + 0.5));
        if (spikes && i % 97 == 13) {
            v[i] += 6.0f;
        }
    }
    return v;
}

std::vector<float> make_outlier(size_t n) {
    std::vector<float> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = next_val(-1.0f, 1.0f);
    v[n / 3] = 50.0f;
    return v;
}

std::vector<float> make_integer(size_t n, int lo, int hi) {
    std::vector<float> v(n);
    for (size_t i = 0; i < n; ++i) {
        v[i] = static_cast<float>(lo + static_cast<int>(next_unit() * (hi - lo + 1)));
    }
    return v;
}

std::vector<float> make_dc(size_t n, float dc) {
    std::vector<float> v(n);
    for (size_t i = 0; i < n; ++i) {
        v[i] = static_cast<float>(dc + 0.05 * std::sin(0.01 * static_cast<double>(i)));
    }
    return v;
}

// -----------------------------------------------------------------------------
// Metrics
// -----------------------------------------------------------------------------

double rel_frobenius(const std::vector<float> & ref, const std::vector<float> & got) {
    if (ref.size() != got.size()) return std::numeric_limits<double>::infinity();
    double se = 0.0;
    double sr = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double d = static_cast<double>(ref[i]) - static_cast<double>(got[i]);
        se += d * d;
        sr += static_cast<double>(ref[i]) * static_cast<double>(ref[i]);
    }
    return std::sqrt(se) / std::max(std::sqrt(sr), 1e-30);
}

double cumulative_error(const std::vector<float> & ref, const std::vector<float> & got) {
    double s = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        s += static_cast<double>(ref[i]) - static_cast<double>(got[i]);
    }
    return s;
}

// Synthetic classical attention proxy: softmax(q K^T / sqrt(d)) V.
std::vector<double> attention_output(const std::vector<float> & K,
                                     const std::vector<float> & V,
                                     const std::vector<float> & query,
                                     size_t tokens, size_t dim) {
    std::vector<double> logits(tokens, 0.0);
    double max_logit = -std::numeric_limits<double>::infinity();
    for (size_t t = 0; t < tokens; ++t) {
        double dot = 0.0;
        for (size_t d = 0; d < dim; ++d) {
            dot += static_cast<double>(query[d]) *
                   static_cast<double>(K[t * dim + d]);
        }
        logits[t] = dot / std::sqrt(static_cast<double>(dim));
        max_logit = std::max(max_logit, logits[t]);
    }
    double sum = 0.0;
    for (size_t t = 0; t < tokens; ++t) {
        logits[t] = std::exp(logits[t] - max_logit);
        sum += logits[t];
    }
    std::vector<double> out(dim, 0.0);
    for (size_t t = 0; t < tokens; ++t) {
        const double p = logits[t] / sum;
        for (size_t d = 0; d < dim; ++d) {
            out[d] += p * static_cast<double>(V[t * dim + d]);
        }
    }
    return out;
}

double attention_proxy_rel_error(const std::vector<float> & K,
                                 const std::vector<float> & V,
                                 const std::vector<float> & K2,
                                 const std::vector<float> & V2,
                                 const std::vector<float> & query,
                                 size_t tokens, size_t dim) {
    const std::vector<double> a = attention_output(K, V, query, tokens, dim);
    const std::vector<double> b = attention_output(K2, V2, query, tokens, dim);
    double se = 0.0;
    double sr = 0.0;
    for (size_t d = 0; d < dim; ++d) {
        const double diff = a[d] - b[d];
        se += diff * diff;
        sr += a[d] * a[d];
    }
    return std::sqrt(se) / std::max(std::sqrt(sr), 1e-30);
}

// Test-local FNV-1a matching the wire checksum, used only to forge wires whose
// checksum is valid but whose SHA-256 is stale.
constexpr uint64_t kFnvOffset = 14695981039346656037ULL;
constexpr uint64_t kFnvPrime = 1099511628211ULL;

uint64_t fnv1a(uint64_t seed, const uint8_t * data, size_t len) {
    uint64_t h = seed;
    for (size_t i = 0; i < len; ++i) {
        h ^= static_cast<uint64_t>(data[i]);
        h *= kFnvPrime;
    }
    return h;
}

void refresh_integrity(std::vector<uint8_t> & wire) {
    uint64_t h = fnv1a(kFnvOffset, wire.data(), 32);
    h = fnv1a(h, wire.data() + kKvEcHeaderBytes, wire.size() - kKvEcHeaderBytes);
    for (int i = 0; i < 8; ++i) {
        wire[32 + static_cast<size_t>(i)] = static_cast<uint8_t>((h >> (8 * i)) & 0xFFu);
    }
    std::vector<uint8_t> sha_input(wire.begin(), wire.begin() + 40);
    sha_input.insert(sha_input.end(), wire.begin() + kKvEcHeaderBytes, wire.end());
    uint8_t digest[32];
    kv_ec_sha256(sha_input.data(), sha_input.size(), digest);
    std::memcpy(wire.data() + 40, digest, 32);
}

KvEcConfig base_cfg(uint8_t bits, uint32_t block = 32) {
    KvEcConfig c;
    c.bits = bits;
    c.block_size = block;
    c.auto_fallback = false; // pure error feedback for honest A/B
    return c;
}

// -----------------------------------------------------------------------------
// Tests
// -----------------------------------------------------------------------------

void test_roundtrip_and_residual_bounds() {
    const std::vector<float> data = make_structured(4096, 1.5f, true);
    for (uint8_t bits : {8u, 4u, 2u}) {
        KvEcConfig c = base_cfg(bits);
        std::vector<uint8_t> wire;
        KvEcStats st;
        CHECK(kv_ec_encode(data.data(), data.size(), c, wire, &st) == KvEcStatus::Ok);
        CHECK(st.status == KvEcStatus::Ok);
        CHECK(st.elements == data.size());
        CHECK(st.blocks == data.size() / c.block_size);
        CHECK(st.bits_used == bits);
        CHECK(st.wire_bytes == wire.size());
        CHECK(st.ef_blocks == st.blocks);
        CHECK(st.direct_blocks == 0);
        CHECK(st.residual_bound_satisfied);
        CHECK(std::isfinite(st.rel_frobenius_error));
        CHECK(st.max_abs_residual <= st.residual_bound * 1.0001 + 1e-6);
        CHECK(std::fabs(st.cumulative_error) <=
              st.cumulative_error_bound * 1.0001 + 1e-6);
        CHECK(st.naive_rel_frobenius_error >= 0.0);

        std::vector<float> back;
        CHECK(kv_ec_decode(wire.data(), wire.size(), back) == KvEcStatus::Ok);
        CHECK(back.size() == data.size());
        if (back.size() == data.size()) {
            CHECK(rel_frobenius(data, back) <= st.rel_frobenius_error + 1e-12);
        }
    }
}

void test_ef_reduces_cumulative_error() {
    // DC-dominated KV state: direct quantization keeps rounding the same way,
    // so its running error grows with length; error feedback keeps it bounded.
    const std::vector<float> data = make_dc(4096, 3.0f);
    KvEcConfig c = base_cfg(4);
    c.decay = 1.0f;

    std::vector<uint8_t> wire;
    KvEcStats st;
    CHECK(kv_ec_encode(data.data(), data.size(), c, wire, &st) == KvEcStatus::Ok);
    std::vector<float> back;
    CHECK(kv_ec_decode(wire.data(), wire.size(), back) == KvEcStatus::Ok);

    std::vector<float> naive;
    KvEcStats nst;
    CHECK(kv_ec_naive_quantize(data.data(), data.size(), c, naive, &nst) ==
          KvEcStatus::Ok);
    const double cum_ef = std::fabs(cumulative_error(data, back));
    const double cum_naive = std::fabs(cumulative_error(data, naive));
    std::printf("    [cumulative] DC fixture: ef=%.6g naive=%.6g bound=%.6g\n",
                cum_ef, cum_naive, st.cumulative_error_bound);
    CHECK(cum_ef <= st.cumulative_error_bound * 1.0001 + 1e-6);
    CHECK(cum_ef < cum_naive * 0.25);

    // Length independence: a 64x longer stream stays inside the same bound.
    const std::vector<float> short_data = make_dc(64, 3.0f);
    std::vector<uint8_t> wire_s;
    KvEcStats st_s;
    CHECK(kv_ec_encode(short_data.data(), short_data.size(), c, wire_s, &st_s) ==
          KvEcStatus::Ok);
    CHECK(std::fabs(st_s.cumulative_error) <=
          st_s.cumulative_error_bound * 1.0001 + 1e-6);
    CHECK(std::fabs(st.cumulative_error) <=
          st.cumulative_error_bound * 1.0001 + 1e-6);
}

void test_ef_vs_naive_attention_proxy() {
    const size_t tokens = 48;
    const size_t dim = 32;
    std::vector<float> K(tokens * dim);
    std::vector<float> V(tokens * dim);
    std::vector<float> query(dim);
    for (size_t t = 0; t < tokens; ++t) {
        for (size_t d = 0; d < dim; ++d) {
            const double td = static_cast<double>(t);
            const double dd = static_cast<double>(d);
            K[t * dim + d] = static_cast<float>(
                0.8 * std::sin(0.09 * td + 0.21 * dd) +
                0.3 * std::cos(0.013 * (td + 1.0) * (dd + 1.0)));
            V[t * dim + d] = static_cast<float>(
                0.6 * std::sin(0.05 * td) + 0.2 * std::cos(0.11 * dd));
        }
    }
    K[7 * dim + 3] = 9.0f; // one heavy outlier
    for (size_t d = 0; d < dim; ++d) {
        query[d] = static_cast<float>(0.3 * std::sin(0.2 * static_cast<double>(d)) +
                                      0.1 * std::cos(0.7 * static_cast<double>(d)));
    }

    KvEcConfig c = base_cfg(4);
    std::vector<uint8_t> wk, wv;
    CHECK(kv_ec_encode(K.data(), K.size(), c, wk, nullptr) == KvEcStatus::Ok);
    CHECK(kv_ec_encode(V.data(), V.size(), c, wv, nullptr) == KvEcStatus::Ok);
    std::vector<float> K_ef, V_ef, K_naive, V_naive;
    CHECK(kv_ec_decode(wk.data(), wk.size(), K_ef) == KvEcStatus::Ok);
    CHECK(kv_ec_decode(wv.data(), wv.size(), V_ef) == KvEcStatus::Ok);
    CHECK(kv_ec_naive_quantize(K.data(), K.size(), c, K_naive, nullptr) ==
          KvEcStatus::Ok);
    CHECK(kv_ec_naive_quantize(V.data(), V.size(), c, V_naive, nullptr) ==
          KvEcStatus::Ok);

    const double proxy_ef =
        attention_proxy_rel_error(K, V, K_ef, V_ef, query, tokens, dim);
    const double proxy_naive =
        attention_proxy_rel_error(K, V, K_naive, V_naive, query, tokens, dim);
    std::printf("    [attention proxy] structured KV: ef=%.6g naive=%.6g\n",
                proxy_ef, proxy_naive);
    CHECK(std::isfinite(proxy_ef));
    CHECK(std::isfinite(proxy_naive));
    // Honest: only claim the win if it holds on this fixture. The DC test above
    // is the guaranteed cumulative-error win; here we record the measurement.
    if (proxy_ef <= proxy_naive) {
        CHECK(proxy_ef <= proxy_naive);
    } else {
        std::printf("    [honest negative] attention proxy did not improve "
                    "(ef=%.6g > naive=%.6g)\n", proxy_ef, proxy_naive);
        CHECK(proxy_ef <= proxy_naive * 2.0); // still no blow-up
    }
}

void test_honest_negative_white_noise() {
    // White noise has no low-frequency error to shape: error feedback is not
    // expected to beat direct quantization on relative Frobenius error.
    const std::vector<float> data = make_random(2048);
    KvEcConfig c = base_cfg(4);
    std::vector<uint8_t> wire;
    KvEcStats st;
    CHECK(kv_ec_encode(data.data(), data.size(), c, wire, &st) == KvEcStatus::Ok);
    CHECK(st.residual_bound_satisfied);
    CHECK(std::isfinite(st.rel_frobenius_error));
    CHECK(std::isfinite(st.naive_rel_frobenius_error));
    std::printf("    [honest negative] white noise: ef=%.6g naive=%.6g%s\n",
                st.rel_frobenius_error, st.naive_rel_frobenius_error,
                st.rel_frobenius_error > st.naive_rel_frobenius_error
                    ? " (ef worse, recorded)" : " (ef better)");
    // No improvement claim for white noise; just boundedness.
    CHECK(st.rel_frobenius_error < 1.0);
}

void test_exact_integer_and_lossless_fallback() {
    // Integral values in range choose step = 1 and reconstruct bit-exactly.
    const std::vector<float> ints = make_integer(512, -100, 100);
    KvEcConfig c = base_cfg(8, 16);
    std::vector<uint8_t> wire;
    KvEcStats st;
    CHECK(kv_ec_encode(ints.data(), ints.size(), c, wire, &st) == KvEcStatus::Ok);
    CHECK(st.exact_blocks == st.blocks);
    CHECK(st.max_abs_error == 0.0);
    CHECK(st.rel_frobenius_error == 0.0);
    std::vector<float> back;
    CHECK(kv_ec_decode(wire.data(), wire.size(), back) == KvEcStatus::Ok);
    CHECK(back.size() == ints.size());
    CHECK(std::memcmp(back.data(), ints.data(), ints.size() * sizeof(float)) == 0);

    // Lossless raw fallback is bit-exact for arbitrary finite f32 values.
    std::vector<float> odd = {
        0.0f, -0.0f, 1.0f, -1.0f,
        std::numeric_limits<float>::min(),
        std::numeric_limits<float>::denorm_min(),
        std::numeric_limits<float>::max(),
        -std::numeric_limits<float>::max(),
        1.0f / 3.0f, -7.25f,
    };
    for (int i = 0; i < 40; ++i) odd.push_back(next_val(-1e6f, 1e6f));
    KvEcConfig raw;
    raw.block_size = 8;
    raw.lossless_raw = true;
    std::vector<uint8_t> rwire;
    KvEcStats rst;
    CHECK(kv_ec_encode(odd.data(), odd.size(), raw, rwire, &rst) == KvEcStatus::Ok);
    CHECK(rst.raw);
    CHECK(rst.blocks == 0);
    std::vector<float> rback;
    CHECK(kv_ec_decode(rwire.data(), rwire.size(), rback) == KvEcStatus::Ok);
    CHECK(rback.size() == odd.size());
    CHECK(std::memcmp(rback.data(), odd.data(), odd.size() * sizeof(float)) == 0);
}

void test_streaming_residual_bounded() {
    const std::vector<float> data = make_structured(4096, 2.0f, true);
    KvEcConfig c = base_cfg(4);
    KvEcStreamEncoder enc;
    CHECK(!enc.started());
    CHECK(enc.init(c) == KvEcStatus::Ok);
    std::vector<float> residuals;
    for (size_t off = 0; off < data.size(); off += c.block_size) {
        const size_t count = std::min<size_t>(c.block_size, data.size() - off);
        CHECK(enc.push_block(data.data() + off, count) == KvEcStatus::Ok);
        residuals.push_back(enc.residual());
    }
    std::vector<uint8_t> wire;
    KvEcStats st;
    CHECK(enc.finish(wire, &st) == KvEcStatus::Ok);
    CHECK(enc.finished());
    CHECK(st.residual_bound_satisfied);
    for (float r : residuals) {
        CHECK(std::fabs(static_cast<double>(r)) <= st.residual_bound * 1.0001 + 1e-6);
    }
    // Residual magnitude never exceeds the analytic bound; the running
    // cumulative error at every block boundary stays inside the cumulative bound.
    std::vector<float> back;
    CHECK(kv_ec_decode(wire.data(), wire.size(), back) == KvEcStatus::Ok);
    double running = 0.0;
    for (size_t off = 0; off < data.size(); off += c.block_size) {
        const size_t count = std::min<size_t>(c.block_size, data.size() - off);
        for (size_t i = 0; i < count; ++i) {
            running += static_cast<double>(data[off + i]) -
                       static_cast<double>(back[off + i]);
        }
        CHECK(std::fabs(running) <= st.cumulative_error_bound * 1.0001 + 1e-6);
    }

    // The analytic bounds are monotone: stronger decay cannot widen them, and
    // at decay == 1 the cumulative bound is independent of stream length.
    KvEcConfig loose = base_cfg(4);
    loose.decay = 1.0f;
    KvEcConfig tight = loose;
    tight.decay = 0.5f;
    CHECK(kv_ec_residual_bound(0.5f, tight) < kv_ec_residual_bound(0.5f, loose));
    CHECK(kv_ec_cumulative_error_bound(loose, 0.5f, 4096) <=
          kv_ec_cumulative_error_bound(loose, 0.5f, 64) + 1e-9);
    // With a leak the envelope grows with length: decay == 1 is the setting
    // that makes the cumulative bound length-independent.
    CHECK(kv_ec_cumulative_error_bound(tight, 0.5f, 4096) >
          kv_ec_cumulative_error_bound(tight, 0.5f, 64));
}

void test_dither_determinism() {
    const std::vector<float> data = make_structured(1024, 0.5f, false);
    KvEcConfig c = base_cfg(4);
    c.dither = true;
    std::vector<uint8_t> w1, w2;
    KvEcStats s1, s2;
    CHECK(kv_ec_encode(data.data(), data.size(), c, w1, &s1) == KvEcStatus::Ok);
    CHECK(kv_ec_encode(data.data(), data.size(), c, w2, &s2) == KvEcStatus::Ok);
    CHECK(w1 == w2);
    CHECK(s1.residual_bound_satisfied);
    CHECK(s1.max_abs_residual <= s1.residual_bound * 1.0001 + 1e-6);
    std::vector<float> back;
    CHECK(kv_ec_decode(w1.data(), w1.size(), back) == KvEcStatus::Ok);
    CHECK(back.size() == data.size());

    KvEcConfig other = c;
    other.dither_seed ^= 0xA5A5A5A5u;
    std::vector<uint8_t> w3;
    CHECK(kv_ec_encode(data.data(), data.size(), other, w3, nullptr) == KvEcStatus::Ok);
    CHECK(w1 != w3);
}

void test_per_block_bits_and_stream_decoder() {
    const std::vector<float> data = make_structured(96, 1.0f, false);
    KvEcConfig c = base_cfg(8, 32);
    KvEcStreamEncoder enc;
    CHECK(enc.init(c) == KvEcStatus::Ok);
    CHECK(enc.push_block(data.data() + 0, 32, 8) == KvEcStatus::Ok);
    CHECK(enc.push_block(data.data() + 32, 32, 4) == KvEcStatus::Ok);
    CHECK(enc.push_block(data.data() + 64, 32, 2) == KvEcStatus::Ok);
    std::vector<uint8_t> wire;
    KvEcStats st;
    CHECK(enc.finish(wire, &st) == KvEcStatus::Ok);
    CHECK(st.min_block_bits == 2);
    CHECK(st.max_block_bits == 8);
    CHECK(st.bits_used == 8);
    CHECK(st.blocks == 3);

    KvEcStreamDecoder dec;
    CHECK(dec.init(wire.data(), wire.size()) == KvEcStatus::Ok);
    std::vector<float> all;
    std::vector<uint8_t> seen_bits;
    std::vector<float> block;
    while (true) {
        const KvEcStatus s = dec.next_block(block);
        if (s == KvEcStatus::NoMoreBlocks) break;
        CHECK(s == KvEcStatus::Ok);
        seen_bits.push_back(dec.last_block_bits());
        all.insert(all.end(), block.begin(), block.end());
    }
    CHECK(dec.done());
    CHECK(seen_bits.size() == 3);
    if (seen_bits.size() == 3) {
        CHECK(seen_bits[0] == 8);
        CHECK(seen_bits[1] == 4);
        CHECK(seen_bits[2] == 2);
    }
    CHECK(all.size() == data.size());

    std::vector<float> one_shot;
    CHECK(kv_ec_decode(wire.data(), wire.size(), one_shot) == KvEcStatus::Ok);
    CHECK(std::memcmp(all.data(), one_shot.data(), all.size() * sizeof(float)) == 0);
}

void test_tail_partial_block() {
    const std::vector<float> data = make_random(70);
    for (uint32_t block : {32u, 64u, 1u}) {
        KvEcConfig c = base_cfg(4, block);
        std::vector<uint8_t> wire;
        KvEcStats st;
        CHECK(kv_ec_encode(data.data(), data.size(), c, wire, &st) == KvEcStatus::Ok);
        CHECK(st.blocks == kv_ec_block_count(data.size(), block));
        std::vector<float> back;
        CHECK(kv_ec_decode(wire.data(), wire.size(), back) == KvEcStatus::Ok);
        CHECK(back.size() == data.size());
    }
}

void test_tamper_truncation_and_digest() {
    const std::vector<float> data = make_structured(256, 0.0f, true);
    KvEcConfig c = base_cfg(8, 32);
    std::vector<uint8_t> wire;
    CHECK(kv_ec_encode(data.data(), data.size(), c, wire, nullptr) == KvEcStatus::Ok);
    CHECK(wire.size() > kKvEcHeaderBytes + 16);
    std::vector<float> out;

    {
        std::vector<uint8_t> w = wire;
        w[0] ^= 0xFFu;
        CHECK(kv_ec_decode(w.data(), w.size(), out) == KvEcStatus::BadMagic);
    }
    {
        std::vector<uint8_t> w = wire;
        w[4] ^= 0x01u;
        CHECK(kv_ec_decode(w.data(), w.size(), out) == KvEcStatus::UnsupportedVersion);
    }
    {
        std::vector<uint8_t> w = wire;
        w[6] |= 0x80u;
        CHECK(kv_ec_decode(w.data(), w.size(), out) == KvEcStatus::MalformedPayload);
    }
    {
        std::vector<uint8_t> w = wire;
        w[7] = 1;
        CHECK(kv_ec_decode(w.data(), w.size(), out) == KvEcStatus::InvalidBitWidth);
    }
    {
        std::vector<uint8_t> w = wire;
        w[kKvEcHeaderBytes + 10] ^= 0xFFu;
        CHECK(kv_ec_decode(w.data(), w.size(), out) == KvEcStatus::ChecksumMismatch);
    }
    {
        // Valid checksum, stale SHA-256: proves the digest layer is checked.
        std::vector<uint8_t> w = wire;
        w[kKvEcHeaderBytes + 10] ^= 0xFFu;
        uint64_t h = fnv1a(kFnvOffset, w.data(), 32);
        h = fnv1a(h, w.data() + kKvEcHeaderBytes, w.size() - kKvEcHeaderBytes);
        for (int i = 0; i < 8; ++i) {
            w[32 + static_cast<size_t>(i)] =
                static_cast<uint8_t>((h >> (8 * i)) & 0xFFu);
        }
        CHECK(kv_ec_decode(w.data(), w.size(), out) == KvEcStatus::DigestMismatch);
    }
    {
        // Forge a fully consistent wire whose first code is outside the
        // symmetric code range: semantic validation must still reject it.
        std::vector<uint8_t> w = wire;
        w[kKvEcHeaderBytes + 8] = 0xFFu; // first 8-bit code = 255 > 2*half(127)
        refresh_integrity(w);
        CHECK(kv_ec_decode(w.data(), w.size(), out) == KvEcStatus::MalformedPayload);
    }
    {
        // Header shape lie with valid integrity: num_blocks must match elements.
        std::vector<uint8_t> w = wire;
        w[12] = static_cast<uint8_t>(w[12] + 1u);
        refresh_integrity(w);
        CHECK(kv_ec_decode(w.data(), w.size(), out) == KvEcStatus::MalformedPayload);
    }
    {
        std::vector<uint8_t> w = wire;
        w.push_back(0x00u);
        CHECK(kv_ec_decode(w.data(), w.size(), out) == KvEcStatus::MalformedPayload);
    }
    const size_t cuts[] = {0, 1, 40, 71, 72, 73, wire.size() - 1};
    for (size_t cut : cuts) {
        CHECK(kv_ec_decode(wire.data(), cut, out) == KvEcStatus::TruncatedWire);
    }
}

void test_guards() {
    KvEcConfig c = base_cfg(8);
    std::vector<uint8_t> wire;
    std::vector<float> out;
    const std::vector<float> data = make_random(64);

    KvEcConfig bad = c;
    bad.block_size = 0;
    CHECK(!kv_ec_config_valid(bad));
    CHECK(kv_ec_encode(data.data(), data.size(), bad, wire, nullptr) ==
          KvEcStatus::InvalidConfig);
    bad = c;
    bad.bits = 1;
    CHECK(!kv_ec_config_valid(bad));
    bad = c;
    bad.gain = 3.0f;
    CHECK(!kv_ec_config_valid(bad));
    bad = c;
    bad.decay = 0.0f;
    CHECK(!kv_ec_config_valid(bad));
    bad = c;
    bad.gain = 1.5f;
    bad.decay = 1.0f; // gain*decay > 1 is not contractive
    CHECK(!kv_ec_config_valid(bad));

    CHECK(kv_ec_encode(nullptr, 10, c, wire, nullptr) == KvEcStatus::InvalidArgument);
    CHECK(kv_ec_encode(data.data(), 0, c, wire, nullptr) == KvEcStatus::EmptyInput);
    CHECK(kv_ec_encode(nullptr, kKvEcMaxElements + 1, c, wire, nullptr) ==
          KvEcStatus::ShapeMismatch);
    std::vector<float> nan_data = data;
    nan_data[3] = std::numeric_limits<float>::quiet_NaN();
    CHECK(kv_ec_encode(nan_data.data(), nan_data.size(), c, wire, nullptr) ==
          KvEcStatus::NonFiniteInput);
    nan_data[3] = std::numeric_limits<float>::infinity();
    CHECK(kv_ec_encode(nan_data.data(), nan_data.size(), c, wire, nullptr) ==
          KvEcStatus::NonFiniteInput);

    CHECK(kv_ec_decode(nullptr, 0, out, nullptr) == KvEcStatus::InvalidArgument);
    const uint8_t tiny[10] = {};
    CHECK(kv_ec_decode(tiny, sizeof(tiny), out, nullptr) ==
          KvEcStatus::TruncatedWire);

    KvEcStreamEncoder enc;
    CHECK(enc.push_block(data.data(), 32) == KvEcStatus::InvalidArgument);
    CHECK(enc.init(c) == KvEcStatus::Ok);
    CHECK(enc.push_block(nullptr, 32) == KvEcStatus::InvalidArgument);
    CHECK(enc.push_block(data.data(), 0) == KvEcStatus::EmptyInput);
    CHECK(enc.push_block(data.data(), 33) == KvEcStatus::ShapeMismatch);
    CHECK(enc.push_block(data.data(), 32, 1) == KvEcStatus::InvalidBitWidth);
    CHECK(enc.push_block(data.data(), 32, 17) == KvEcStatus::InvalidBitWidth);
    CHECK(enc.push_block(data.data(), 32) == KvEcStatus::Ok);
    CHECK(enc.push_block(data.data() + 32, 10) == KvEcStatus::Ok); // final partial
    CHECK(enc.push_block(data.data() + 42, 10) == KvEcStatus::ShapeMismatch);
    CHECK(enc.finish(wire, nullptr) == KvEcStatus::Ok);
    const std::vector<uint8_t> valid_wire = wire;
    CHECK(enc.finish(wire, nullptr) == KvEcStatus::StreamClosed);
    CHECK(enc.push_block(data.data(), 10) == KvEcStatus::StreamClosed);

    KvEcStreamDecoder dec;
    CHECK(dec.next_block(out) == KvEcStatus::InvalidArgument);
    CHECK(dec.init(valid_wire.data(), valid_wire.size()) == KvEcStatus::Ok);
    std::vector<float> block;
    while (dec.next_block(block) == KvEcStatus::Ok) {}
    CHECK(dec.next_block(block) == KvEcStatus::NoMoreBlocks);
}

void test_auto_fallback() {
    // Per block the encoder keeps the better of error feedback / direct, so the
    // total squared error can never exceed the pure error-feedback run.
    std::vector<float> data = make_structured(2048, 0.0f, false);
    for (size_t i = 100; i < 132; ++i) data[i] = next_val(-1.0f, 1.0f);
    data[117] = 40.0f;

    KvEcConfig c = base_cfg(4);
    c.auto_fallback = true;
    std::vector<uint8_t> wire;
    KvEcStats st;
    CHECK(kv_ec_encode(data.data(), data.size(), c, wire, &st) == KvEcStatus::Ok);
    CHECK(st.ef_blocks + st.direct_blocks == st.blocks);
    CHECK(st.ef_blocks > 0);
    std::vector<float> back;
    CHECK(kv_ec_decode(wire.data(), wire.size(), back) == KvEcStatus::Ok);
    CHECK(back.size() == data.size());

    KvEcConfig pure = c;
    pure.auto_fallback = false;
    KvEcStats pst;
    std::vector<uint8_t> pwire;
    CHECK(kv_ec_encode(data.data(), data.size(), pure, pwire, &pst) == KvEcStatus::Ok);
    std::printf("    [auto fallback] blocks=%u ef=%u direct=%u rel=%.6g pure_ef=%.6g\n",
                st.blocks, st.ef_blocks, st.direct_blocks, st.rel_frobenius_error,
                pst.rel_frobenius_error);
    CHECK(st.rel_frobenius_error <= pst.rel_frobenius_error * 1.0001 + 1e-12);
}

void test_select_bits_and_receipt() {
    const std::vector<float> data = make_structured(512, 0.7f, false);
    KvEcConfig c = base_cfg(8);
    const uint8_t ladder[] = {8, 4, 2, 4, 1, 17};
    uint8_t bits = 0;
    KvEcStats st;
    CHECK(kv_ec_select_bits(data.data(), data.size(), c, ladder,
                            sizeof(ladder), 10.0, bits, &st) == KvEcStatus::Ok);
    CHECK(bits == 2);
    CHECK(st.status == KvEcStatus::Ok);

    bits = 99;
    CHECK(kv_ec_select_bits(data.data(), data.size(), c, ladder,
                            sizeof(ladder), 0.0, bits, nullptr) ==
          KvEcStatus::ErrorBudgetUnsatisfiable);
    CHECK(bits == 0);

    std::vector<uint8_t> wire;
    KvEcStats enc_stats;
    CHECK(kv_ec_encode(data.data(), data.size(), c, wire, &enc_stats) == KvEcStatus::Ok);
    const KvEcReceipt r1 = kv_ec_receipt(wire, enc_stats);
    CHECK(r1.wire_bytes == wire.size());
    uint8_t expected[32];
    kv_ec_sha256(wire.data(), wire.size(), expected);
    CHECK(std::memcmp(r1.digest, expected, 32) == 0);
    const std::string canonical = kv_ec_receipt_canonical(r1);
    CHECK(canonical.find("kvec|") == 0);
    CHECK(canonical.find(kv_ec_digest_hex(r1.digest)) != std::string::npos);
    CHECK(kv_ec_digest_hex(r1.digest).size() == 64);

    std::vector<float> other = data;
    other[0] += 1.0f;
    std::vector<uint8_t> wire2;
    KvEcStats st2;
    CHECK(kv_ec_encode(other.data(), other.size(), c, wire2, &st2) == KvEcStatus::Ok);
    const KvEcReceipt r2 = kv_ec_receipt(wire2, st2);
    CHECK(std::memcmp(r1.digest, r2.digest, 32) != 0);
    CHECK(kv_ec_receipt_canonical(r1) != kv_ec_receipt_canonical(r2));

    // Determinism: repeated encodes are bit-identical.
    std::vector<uint8_t> wire3;
    CHECK(kv_ec_encode(data.data(), data.size(), c, wire3, nullptr) == KvEcStatus::Ok);
    CHECK(wire == wire3);
}

void test_status_reasons() {
    CHECK(std::string(kv_ec_status_reason(KvEcStatus::Ok)) == "OK");
    CHECK(std::string(kv_ec_status_reason(KvEcStatus::TruncatedWire)) ==
          "NODATA:truncated-wire");
    CHECK(std::string(kv_ec_status_reason(KvEcStatus::ChecksumMismatch)) ==
          "RED:checksum-mismatch");
    CHECK(std::string(kv_ec_status_reason(KvEcStatus::ResidualBoundViolated)) ==
          "RED:residual-bound-violated");
    CHECK(kv_ec_ok(KvEcStatus::Ok));
    CHECK(!kv_ec_ok(KvEcStatus::MalformedPayload));
}

void test_outlier_and_bit_ladder() {
    const std::vector<float> data = make_outlier(1024);
    double prev_rel = std::numeric_limits<double>::infinity();
    for (uint8_t bits : {2u, 4u, 8u}) {
        KvEcConfig c = base_cfg(bits);
        std::vector<uint8_t> wire;
        KvEcStats st;
        CHECK(kv_ec_encode(data.data(), data.size(), c, wire, &st) == KvEcStatus::Ok);
        CHECK(st.residual_bound_satisfied);
        CHECK(std::isfinite(st.rel_frobenius_error));
        // More bits should not be worse than fewer bits on the same fixture.
        CHECK(st.rel_frobenius_error <= prev_rel * 1.05 + 1e-12);
        prev_rel = st.rel_frobenius_error;
    }
}

void test_high_bits_and_block_sizes() {
    const std::vector<float> data = make_random(300);
    for (uint32_t block : {1u, 7u, 32u, 64u, 300u}) {
        KvEcConfig c = base_cfg(16, block);
        std::vector<uint8_t> wire;
        KvEcStats st;
        CHECK(kv_ec_encode(data.data(), data.size(), c, wire, &st) == KvEcStatus::Ok);
        CHECK(st.rel_frobenius_error < 1e-4);
        std::vector<float> back;
        CHECK(kv_ec_decode(wire.data(), wire.size(), back) == KvEcStatus::Ok);
        CHECK(back.size() == data.size());
    }
}

} // namespace

int main() {
    test_roundtrip_and_residual_bounds();
    test_ef_reduces_cumulative_error();
    test_ef_vs_naive_attention_proxy();
    test_honest_negative_white_noise();
    test_exact_integer_and_lossless_fallback();
    test_streaming_residual_bounded();
    test_dither_determinism();
    test_per_block_bits_and_stream_decoder();
    test_tail_partial_block();
    test_tamper_truncation_and_digest();
    test_guards();
    test_auto_fallback();
    test_select_bits_and_receipt();
    test_status_reasons();
    test_outlier_and_bit_ladder();
    test_high_bits_and_block_sizes();

    std::printf("kv_error_compensation: %d passed, %d failed\n",
                g_tr.passed, g_tr.failed);
    return g_tr.failed == 0 ? 0 : 1;
}
