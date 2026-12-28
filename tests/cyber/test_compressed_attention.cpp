// Standalone C++17 unit test for compressed-domain attention (R267).
// Zero external test framework dependencies.
//
// ALL fixtures in this file are SYNTHETIC. The implementation is classical CPU
// numerical linear algebra and scalar quantization; no quantum algorithm,
// quantum speedup or model-quality claim is made.

#include "cyber_llama/compressed_attention.hpp"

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
            std::fprintf(stderr, "  [FAIL] %s:%d: %s%s%s\n", file, line, expr,
                         msg.empty() ? "" : " -- ", msg.c_str());
        }
    }
};

TestRunner g_tr;

#define CHECK(expr) g_tr.check((expr), #expr, __FILE__, __LINE__)
#define CHECK_MSG(expr, msg) g_tr.check((expr), #expr, __FILE__, __LINE__, (msg))

using namespace cyber_llama::cattn;

// -----------------------------------------------------------------------------
// Deterministic synthetic data
// -----------------------------------------------------------------------------

uint64_t g_rng = 0xC0FFEE123456789ULL;

uint64_t next_u64() {
    g_rng += 0x9E3779B97F4A7C15ULL;
    uint64_t z = g_rng;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

float next_uni(float lo, float hi) {
    const double u = static_cast<double>(next_u64() >> 11) *
                     (1.0 / 9007199254740992.0);
    return static_cast<float>(static_cast<double>(lo) +
                             static_cast<double>(hi - lo) * u);
}

void reseed(uint64_t s) { g_rng = s; }

std::vector<float> make_lowrank_dense(uint32_t rows, uint32_t cols,
                                      uint32_t rank) {
    std::vector<float> L(static_cast<size_t>(rows) * rank);
    std::vector<float> R(static_cast<size_t>(rank) * cols);
    for (float & v : L) v = next_uni(-1.0f, 1.0f);
    for (float & v : R) v = next_uni(-1.0f, 1.0f);
    std::vector<float> A(static_cast<size_t>(rows) * cols, 0.0f);
    for (uint32_t i = 0; i < rows; ++i) {
        for (uint32_t j = 0; j < cols; ++j) {
            double acc = 0.0;
            for (uint32_t k = 0; k < rank; ++k) {
                acc += static_cast<double>(L[i * rank + k]) *
                       static_cast<double>(R[k * cols + j]);
            }
            A[static_cast<size_t>(i) * cols + j] = static_cast<float>(acc);
        }
    }
    return A;
}

std::vector<float> make_random_dense(uint32_t rows, uint32_t cols,
                                     float outlier = 0.0f) {
    std::vector<float> A(static_cast<size_t>(rows) * cols);
    for (float & v : A) v = next_uni(-1.0f, 1.0f);
    if (outlier != 0.0f && !A.empty()) A[A.size() / 3] = outlier;
    return A;
}

// Build a dense matrix from random TT cores so TT-SVD is well-conditioned.
std::vector<float> make_tt_dense(uint32_t d0, uint32_t d1, uint32_t cols,
                                 uint32_t r0, uint32_t r1) {
    std::vector<float> g0(static_cast<size_t>(d0) * r0);
    std::vector<float> g1(static_cast<size_t>(r0) * d1 * r1);
    std::vector<float> g2(static_cast<size_t>(r1) * cols);
    for (float & v : g0) v = next_uni(-0.8f, 0.8f);
    for (float & v : g1) v = next_uni(-0.8f, 0.8f);
    for (float & v : g2) v = next_uni(-0.8f, 0.8f);
    std::vector<float> A(static_cast<size_t>(d0) * d1 * cols, 0.0f);
    for (uint32_t a = 0; a < d0; ++a) {
        for (uint32_t b = 0; b < d1; ++b) {
            for (uint32_t d = 0; d < cols; ++d) {
                double acc = 0.0;
                for (uint32_t p = 0; p < r0; ++p) {
                    for (uint32_t q = 0; q < r1; ++q) {
                        acc += static_cast<double>(g0[a * r0 + p]) *
                               static_cast<double>(g1[(p * d1 + b) * r1 + q]) *
                               static_cast<double>(g2[q * cols + d]);
                    }
                }
                A[(static_cast<size_t>(a) * d1 + b) * cols + d] =
                    static_cast<float>(acc);
            }
        }
    }
    return A;
}

std::vector<float> make_queries(uint32_t nq, uint32_t dim_k) {
    std::vector<float> q(static_cast<size_t>(nq) * dim_k);
    for (float & v : q) v = next_uni(-1.0f, 1.0f);
    return q;
}

// -----------------------------------------------------------------------------
// Bounds / error checks
// -----------------------------------------------------------------------------

bool check_bounds_against_exact(const AttentionResult & r,
                                const AttentionResult & exact,
                                const std::string & tag) {
    bool ok = true;
    if (r.status != CaStatus::Ok || exact.status != CaStatus::Ok) return false;
    for (uint32_t qi = 0; qi < r.num_queries; ++qi) {
        double max_logit = 0.0;
        for (uint32_t j = 0; j < r.tokens; ++j) {
            const size_t idx = static_cast<size_t>(qi) * r.tokens + j;
            max_logit = std::max(max_logit,
                                 std::fabs(r.logits[idx] - exact.logits[idx]));
        }
        double l1_prob = 0.0;
        for (uint32_t j = 0; j < r.tokens; ++j) {
            const size_t idx = static_cast<size_t>(qi) * r.tokens + j;
            l1_prob += std::fabs(r.probs[idx] - exact.probs[idx]);
        }
        double l2_out = 0.0, max_abs_out = 0.0;
        for (uint32_t d = 0; d < r.dim_v; ++d) {
            const size_t idx = static_cast<size_t>(qi) * r.dim_v + d;
            const double diff = std::fabs(r.output[idx] - exact.output[idx]);
            max_abs_out = std::max(max_abs_out, diff);
            l2_out += diff * diff;
        }
        l2_out = std::sqrt(l2_out);
        bool b0 = max_logit <= r.logit_abs_error_bound[qi] + 1e-12;
        bool b1 = l1_prob <= r.prob_l1_error_bound[qi] + 1e-12;
        bool b2 = l2_out <= r.output_l2_error_bound[qi] + 1e-12;
        bool b3 = max_abs_out <= r.output_abs_error_bound[qi] + 1e-12;
        if (!(b0 && b1 && b2 && b3)) {
            ok = false;
            std::fprintf(stderr,
                         "  [BOUND FAIL %s] qi=%u logit=%.9g<=%.9g "
                         "probl1=%.9g<=%.9g outl2=%.9g<=%.9g abs=%.9g<=%.9g\n",
                         tag.c_str(), qi, max_logit,
                         r.logit_abs_error_bound[qi], l1_prob,
                         r.prob_l1_error_bound[qi], l2_out,
                         r.output_l2_error_bound[qi], max_abs_out,
                         r.output_abs_error_bound[qi]);
        }
        CHECK_MSG(b0, tag + ": logit error within bound");
        CHECK_MSG(b1, tag + ": prob L1 error within bound");
        CHECK_MSG(b2, tag + ": output L2 error within bound");
        CHECK_MSG(b3, tag + ": output max-abs error within bound");
    }
    return ok;
}

double max_output_l2_error(const AttentionResult & r,
                           const AttentionResult & exact) {
    double worst = 0.0;
    for (uint32_t qi = 0; qi < r.num_queries; ++qi) {
        double l2 = 0.0;
        for (uint32_t d = 0; d < r.dim_v; ++d) {
            const size_t idx = static_cast<size_t>(qi) * r.dim_v + d;
            const double diff = r.output[idx] - exact.output[idx];
            l2 += diff * diff;
        }
        worst = std::max(worst, std::sqrt(l2));
    }
    return worst;
}

bool results_close(const AttentionResult & a, const AttentionResult & b,
                   double tol) {
    if (a.logits.size() != b.logits.size() ||
        a.probs.size() != b.probs.size() ||
        a.output.size() != b.output.size()) {
        return false;
    }
    for (size_t i = 0; i < a.logits.size(); ++i) {
        if (std::fabs(a.logits[i] - b.logits[i]) > tol) return false;
    }
    for (size_t i = 0; i < a.probs.size(); ++i) {
        if (std::fabs(a.probs[i] - b.probs[i]) > tol) return false;
    }
    for (size_t i = 0; i < a.output.size(); ++i) {
        if (std::fabs(a.output[i] - b.output[i]) > tol) return false;
    }
    return true;
}

bool same_doubles(const std::vector<double> & a,
                  const std::vector<double> & b) {
    if (a.size() != b.size()) return false;
    return a.empty() ||
           std::memcmp(a.data(), b.data(), a.size() * sizeof(double)) == 0;
}

bool same_result_bits(const AttentionResult & a, const AttentionResult & b) {
    return a.status == b.status &&
           a.computation_mode == b.computation_mode &&
           a.num_queries == b.num_queries && a.tokens == b.tokens &&
           a.dim_k == b.dim_k && a.dim_v == b.dim_v &&
           a.scale == b.scale &&
           same_doubles(a.logits, b.logits) &&
           same_doubles(a.probs, b.probs) &&
           same_doubles(a.output, b.output) &&
           a.receipt_canonical == b.receipt_canonical &&
           a.receipt_sha256_hex == b.receipt_sha256_hex;
}

// -----------------------------------------------------------------------------
// Local KVQL wire builder (mirrors documented kv_quant_ladder wire layout)
// -----------------------------------------------------------------------------

void put_u16(std::vector<uint8_t> & b, size_t off, uint16_t v) {
    b[off] = static_cast<uint8_t>(v & 0xFFu);
    b[off + 1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
}

void put_u32(std::vector<uint8_t> & b, size_t off, uint32_t v) {
    for (int i = 0; i < 4; ++i) {
        b[off + static_cast<size_t>(i)] =
            static_cast<uint8_t>((v >> (8 * i)) & 0xFFu);
    }
}

void put_u64(std::vector<uint8_t> & b, size_t off, uint64_t v) {
    for (int i = 0; i < 8; ++i) {
        b[off + static_cast<size_t>(i)] =
            static_cast<uint8_t>((v >> (8 * i)) & 0xFFu);
    }
}

void push_f32(std::vector<uint8_t> & b, float v) {
    uint32_t bits = 0;
    std::memcpy(&bits, &v, sizeof(bits));
    for (int i = 0; i < 4; ++i) {
        b.push_back(static_cast<uint8_t>((bits >> (8 * i)) & 0xFFu));
    }
}

void fwht_norm(std::vector<double> & v) {
    const size_t n = v.size();
    for (size_t h = 1; h < n; h <<= 1) {
        for (size_t i = 0; i < n; i += h << 1) {
            for (size_t j = i; j < i + h; ++j) {
                const double a = v[j];
                const double b = v[j + h];
                v[j] = a + b;
                v[j + h] = a - b;
            }
        }
    }
    const double inv = 1.0 / std::sqrt(static_cast<double>(n));
    for (double & x : v) x *= inv;
}

struct WireBlockData {
    uint32_t scale = 0;
    uint32_t offset = 0;
    std::vector<uint8_t> codes;
};

uint64_t kvql_checksum(const std::vector<uint8_t> & header,
                       const std::vector<uint8_t> & payload) {
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < 32; ++i) {
        h ^= static_cast<uint64_t>(header[i]);
        h *= 1099511628211ULL;
    }
    for (uint8_t c : payload) {
        h ^= static_cast<uint64_t>(c);
        h *= 1099511628211ULL;
    }
    return h;
}

std::vector<uint8_t> build_kvql_wire(uint32_t rows, uint32_t cols,
                                     uint32_t block_size, uint8_t bits,
                                     bool rotated, bool asymmetric,
                                     const std::vector<float> & dense) {
    const uint32_t bpr = cols / block_size;
    const uint32_t total_blocks = rows * bpr;
    const size_t cbytes = (static_cast<size_t>(block_size) * bits + 7u) / 8u;
    const uint32_t qmax_sym = (1u << (bits - 1u)) - 1u;
    const uint32_t qmax_asym = (1u << bits) - 1u;
    std::vector<uint8_t> payload;
    std::vector<double> block(block_size, 0.0);
    for (uint32_t r = 0; r < rows; ++r) {
        for (uint32_t b = 0; b < bpr; ++b) {
            for (uint32_t i = 0; i < block_size; ++i) {
                block[i] = static_cast<double>(
                    dense[static_cast<size_t>(r) * cols + b * block_size + i]);
            }
            if (rotated) fwht_norm(block);
            float sf = 0.0f;
            float off = 0.0f;
            std::vector<uint32_t> codes(block_size, 0u);
            if (!asymmetric) {
                double mx = 0.0;
                for (double x : block) mx = std::max(mx, std::fabs(x));
                if (mx != 0.0) {
                    sf = std::nextafter(static_cast<float>(mx / qmax_sym),
                                        std::numeric_limits<float>::infinity());
                    for (uint32_t i = 0; i < block_size; ++i) {
                        double q = block[i] / static_cast<double>(sf);
                        long qi = q >= 0.0 ? static_cast<long>(std::floor(q + 0.5))
                                           : static_cast<long>(std::ceil(q - 0.5));
                        if (qi < -static_cast<long>(qmax_sym)) qi = -static_cast<long>(qmax_sym);
                        if (qi > static_cast<long>(qmax_sym)) qi = static_cast<long>(qmax_sym);
                        codes[i] = static_cast<uint32_t>(qi + static_cast<long>(qmax_sym));
                    }
                } else {
                    for (uint32_t i = 0; i < block_size; ++i) codes[i] = qmax_sym;
                }
            } else {
                double mn = block[0], mx = block[0];
                for (double x : block) {
                    mn = std::min(mn, x);
                    mx = std::max(mx, x);
                }
                off = static_cast<float>(mn);
                if (mx != mn) {
                    sf = std::nextafter(static_cast<float>(
                                            (mx - static_cast<double>(off)) / qmax_asym),
                                        std::numeric_limits<float>::infinity());
                    for (uint32_t i = 0; i < block_size; ++i) {
                        double q = (block[i] - static_cast<double>(off)) /
                                   static_cast<double>(sf);
                        if (q < 0.0) q = 0.0;
                        long qi = static_cast<long>(std::floor(q + 0.5));
                        if (qi > static_cast<long>(qmax_asym)) qi = static_cast<long>(qmax_asym);
                        codes[i] = static_cast<uint32_t>(qi);
                    }
                } else {
                    for (uint32_t i = 0; i < block_size; ++i) codes[i] = 0u;
                }
            }
            push_f32(payload, sf);
            if (asymmetric) push_f32(payload, off);
            std::vector<uint8_t> packed(cbytes, 0u);
            size_t bitpos = 0;
            for (uint32_t code : codes) {
                for (uint8_t bit = 0; bit < bits; ++bit) {
                    if ((code >> bit) & 1u) {
                        packed[bitpos >> 3] |=
                            static_cast<uint8_t>(1u << (bitpos & 7u));
                    }
                    ++bitpos;
                }
            }
            payload.insert(payload.end(), packed.begin(), packed.end());
        }
    }
    std::vector<uint8_t> header(40, 0u);
    std::memcpy(header.data(), "KVQL", 4);
    put_u16(header, 4, 1u);
    header[6] = static_cast<uint8_t>((rotated ? 1u : 0u) |
                                     (asymmetric ? 2u : 0u));
    header[7] = bits;
    put_u32(header, 8, block_size);
    put_u32(header, 12, rows * cols);
    put_u32(header, 16, total_blocks);
    put_u32(header, 20, 0u);
    put_u64(header, 24, payload.size());
    put_u64(header, 32, kvql_checksum(header, payload));
    std::vector<uint8_t> wire = header;
    wire.insert(wire.end(), payload.begin(), payload.end());
    return wire;
}

void rechecksum_kvql(std::vector<uint8_t> & wire) {
    if (wire.size() < 40) return;
    std::vector<uint8_t> header(wire.begin(), wire.begin() + 40);
    std::vector<uint8_t> payload(wire.begin() + 40, wire.end());
    put_u64(header, 32, kvql_checksum(header, payload));
    std::memcpy(wire.data(), header.data(), 40);
}

// -----------------------------------------------------------------------------
// Tests
// -----------------------------------------------------------------------------

void test_low_rank_attention_and_control() {
    reseed(0x1111ULL);
    const uint32_t T = 16, DK = 16, DV = 16, NQ = 3;
    const std::vector<float> K = make_lowrank_dense(T, DK, 4);
    const std::vector<float> V = make_lowrank_dense(T, DV, 4);
    const std::vector<float> Q = make_queries(NQ, DK);

    CompressedMatrix km, vm;
    CHECK(ca_factor_low_rank(K.data(), T, DK, 4, km) == CaStatus::Ok);
    CHECK(ca_factor_low_rank(V.data(), T, DV, 4, vm) == CaStatus::Ok);
    CHECK(km.kind == MatrixKind::LowRank);
    CHECK(km.frobenius_error_bound >= 0.0);
    CHECK(km.max_row_l2_error_bound >= 0.0);

    AttentionLayout layout;
    CHECK(ca_build_layout(km, vm, layout) == CaStatus::Ok);
    CHECK(ca_verify_layout_seal(layout));
    CHECK(layout.seal_sha256_hex.size() == 64);

    AttentionConfig cfg;
    AttentionResult direct, exact, control;
    CHECK(ca_attention(Q.data(), NQ, layout, cfg, direct) == CaStatus::Ok);
    CHECK(ca_attention_exact_reference(Q.data(), NQ, K.data(), V.data(), T,
                                       DK, DV, cfg, exact) == CaStatus::Ok);
    CHECK(ca_attention_decompress_control(Q.data(), NQ, layout, cfg, control)
          == CaStatus::Ok);
    CHECK(direct.reason == "OK");
    CHECK(direct.computation_mode == "direct");
    CHECK(control.computation_mode == "control");
    CHECK(exact.computation_mode == "exact");
    CHECK(direct.scale > 0.0 && std::isfinite(direct.scale));
    CHECK(direct.stats.materialized_kv == false);
    CHECK(direct.stats.kv_materialized_values == 0);
    CHECK(control.stats.materialized_kv == true);
    CHECK(control.stats.kv_materialized_values ==
          static_cast<uint64_t>(T) * (DK + DV));

    check_bounds_against_exact(direct, exact, "lowrank-direct");
    check_bounds_against_exact(control, exact, "lowrank-control");
    CHECK_MSG(results_close(direct, control, 1e-3),
              "lowrank direct and control agree");

    CHECK_MSG(direct.stats.total_bytes_touched <
                  control.stats.total_bytes_touched,
              "lowrank direct touches fewer bytes than decompress control");
    CHECK_MSG(direct.stats.mul_add_ops < control.stats.mul_add_ops,
              "lowrank direct uses fewer MAC ops than decompress control");
    CHECK(control.stats.decompress_mul_add_ops > 0);
    CHECK(direct.stats.decompress_mul_add_ops == 0);
    CHECK(direct.stats.factor_bytes_touched > 0);
    CHECK(direct.stats.dense_bytes_touched == 0);
    CHECK(control.stats.dense_bytes_touched > 0);

    // Probabilities normalize and are non-negative/finite.
    for (uint32_t qi = 0; qi < NQ; ++qi) {
        double sum = 0.0;
        for (uint32_t j = 0; j < T; ++j) {
            const double p = direct.probs[qi * T + j];
            CHECK(std::isfinite(p) && p >= 0.0);
            sum += p;
        }
        CHECK(std::fabs(sum - 1.0) < 1e-9);
        CHECK(direct.stats.normalization_max_residual < 1e-9);
    }
}

void test_tt_attention_and_control() {
    reseed(0x2222ULL);
    const uint32_t d0 = 4, d1 = 4, T = 16, DK = 16, DV = 16, NQ = 2;
    std::vector<float> K = make_tt_dense(d0, d1, DK, 3, 3);
    std::vector<float> V = make_tt_dense(d0, d1, DV, 3, 3);
    std::vector<float> Q = make_queries(NQ, DK);

    CompressedMatrix km, vm;
    CHECK(ca_factor_tt(K.data(), T, DK, d1, 3, 3, km) == CaStatus::Ok);
    CHECK(ca_factor_tt(V.data(), T, DV, d1, 3, 3, vm) == CaStatus::Ok);
    CHECK(km.kind == MatrixKind::TensorTrain);
    CHECK(km.tt.d0 == d0 && km.tt.d1 == d1 && km.tt.r0 == 3 && km.tt.r1 == 3);
    CHECK(km.frobenius_error_bound < 1e-3);
    CHECK(vm.frobenius_error_bound < 1e-3);

    // Fixed-rank TT decomposition/reconstruct sanity.
    std::vector<float> recon;
    CHECK(ca_decompress_matrix(km, recon) == CaStatus::Ok);
    CHECK(recon.size() == K.size());
    double err_sq = 0.0;
    for (size_t i = 0; i < K.size(); ++i) {
        const double d = static_cast<double>(K[i]) - static_cast<double>(recon[i]);
        err_sq += d * d;
    }
    CHECK(std::sqrt(err_sq) <= km.frobenius_error_bound + 1e-6);

    AttentionLayout layout;
    CHECK(ca_build_layout(km, vm, layout) == CaStatus::Ok);
    AttentionConfig cfg;
    AttentionResult direct, exact, control;
    CHECK(ca_attention(Q.data(), NQ, layout, cfg, direct) == CaStatus::Ok);
    CHECK(ca_attention_exact_reference(Q.data(), NQ, K.data(), V.data(), T,
                                       DK, DV, cfg, exact) == CaStatus::Ok);
    CHECK(ca_attention_decompress_control(Q.data(), NQ, layout, cfg, control)
          == CaStatus::Ok);
    check_bounds_against_exact(direct, exact, "tt-direct");
    check_bounds_against_exact(control, exact, "tt-control");
    CHECK(results_close(direct, control, 1e-3));
    CHECK(direct.stats.materialized_kv == false);
    CHECK_MSG(direct.stats.total_bytes_touched <
                  control.stats.total_bytes_touched,
              "TT direct touches fewer bytes than decompress control");
    CHECK_MSG(direct.stats.mul_add_ops < control.stats.mul_add_ops,
              "TT direct uses fewer MAC ops than decompress control");
}

void test_quant_rotated_and_monotonic() {
    reseed(0x3333ULL);
    const uint32_t T = 16, DK = 16, DV = 16, NQ = 2;
    std::vector<float> K = make_random_dense(T, DK, 6.0f);
    std::vector<float> V = make_random_dense(T, DV, -5.0f);
    std::vector<float> Q = make_queries(NQ, DK);
    AttentionConfig cfg;

    AttentionResult exact;
    CHECK(ca_attention_exact_reference(Q.data(), NQ, K.data(), V.data(), T,
                                       DK, DV, cfg, exact) == CaStatus::Ok);

    // Quantized rotated block attention (symmetric first, then asymmetric).
    for (int asym = 0; asym <= 1; ++asym) {
        CompressedMatrix km, vm;
        CHECK(ca_factor_quant_rotated(K.data(), T, DK, 16, 4, asym != 0, km)
              == CaStatus::Ok);
        CHECK(ca_factor_quant_rotated(V.data(), T, DV, 16, 4, asym != 0, vm)
              == CaStatus::Ok);
        CHECK(km.kind == MatrixKind::RotatedQuant);
        AttentionLayout layout;
        CHECK(ca_build_layout(km, vm, layout) == CaStatus::Ok);
        AttentionResult direct, control;
        CHECK(ca_attention(Q.data(), NQ, layout, cfg, direct) == CaStatus::Ok);
        CHECK(ca_attention_decompress_control(Q.data(), NQ, layout, cfg,
                                              control) == CaStatus::Ok);
        const std::string tag = asym ? "quant-asym" : "quant-sym";
        check_bounds_against_exact(direct, exact, tag + "-direct");
        check_bounds_against_exact(control, exact, tag + "-control");
        CHECK(results_close(direct, control, 2e-3));
        CHECK(direct.stats.materialized_kv == false);
        CHECK(control.stats.kv_materialized_values ==
              static_cast<uint64_t>(T) * (DK + DV));
        CHECK_MSG(direct.stats.total_bytes_touched <
                      control.stats.total_bytes_touched,
                  tag + ": direct touches fewer bytes than decompress control");
        CHECK_MSG(direct.stats.mul_add_ops < control.stats.mul_add_ops,
                  tag + ": direct uses fewer MAC ops than decompress control");
        CHECK(direct.stats.code_unpack_ops > 0);
    }

    // Bit-width error monotonicity: 2-bit > 4-bit > 8-bit (within tolerance).
    double err_by_bits[3] = {0.0, 0.0, 0.0};
    const uint8_t bits_ladder[3] = {2, 4, 8};
    for (int i = 0; i < 3; ++i) {
        CompressedMatrix km, vm;
        CHECK(ca_factor_quant_rotated(K.data(), T, DK, 16, bits_ladder[i],
                                      false, km) == CaStatus::Ok);
        CHECK(ca_factor_quant_rotated(V.data(), T, DV, 16, bits_ladder[i],
                                      false, vm) == CaStatus::Ok);
        AttentionLayout layout;
        CHECK(ca_build_layout(km, vm, layout) == CaStatus::Ok);
        AttentionResult direct;
        CHECK(ca_attention(Q.data(), NQ, layout, cfg, direct) == CaStatus::Ok);
        check_bounds_against_exact(direct, exact, "quant-bits");
        err_by_bits[i] = max_output_l2_error(direct, exact);
    }
    CHECK_MSG(err_by_bits[0] > err_by_bits[1],
              "2-bit quant error > 4-bit quant error");
    CHECK_MSG(err_by_bits[1] > err_by_bits[2],
              "4-bit quant error > 8-bit quant error");
    CHECK_MSG(err_by_bits[2] < 0.05, "8-bit quant error is small");
}

void test_rank_error_monotonic() {
    reseed(0x4444ULL);
    const uint32_t T = 16, DK = 16, DV = 16, NQ = 2;
    // Full-rank noisy matrix: truncation error must be non-increasing in rank.
    std::vector<float> M = make_random_dense(T, DK, 0.0f);
    const uint32_t ranks[4] = {1, 2, 4, 8};
    double prev_frob = std::numeric_limits<double>::infinity();
    for (uint32_t r : ranks) {
        CompressedMatrix fm;
        CHECK(ca_factor_low_rank(M.data(), T, DK, r, fm) == CaStatus::Ok);
        std::vector<float> recon;
        CHECK(ca_decompress_matrix(fm, recon) == CaStatus::Ok);
        double err_sq = 0.0;
        for (size_t i = 0; i < M.size(); ++i) {
            const double d = static_cast<double>(M[i]) -
                             static_cast<double>(recon[i]);
            err_sq += d * d;
        }
        const double frob = std::sqrt(err_sq);
        CHECK_MSG(frob <= prev_frob + 1e-5,
                  "low-rank reconstruction error non-increasing with rank");
        prev_frob = frob;
    }

    // Attention error on a full-rank fixture decreases with rank (rank 8 vs 1).
    std::vector<float> K = make_random_dense(T, DK, 0.0f);
    std::vector<float> V = make_random_dense(T, DV, 0.0f);
    std::vector<float> Q = make_queries(NQ, DK);
    AttentionConfig cfg;
    AttentionResult exact;
    CHECK(ca_attention_exact_reference(Q.data(), NQ, K.data(), V.data(), T,
                                       DK, DV, cfg, exact) == CaStatus::Ok);
    double errs[4] = {0.0, 0.0, 0.0, 0.0};
    for (int i = 0; i < 4; ++i) {
        CompressedMatrix km, vm;
        CHECK(ca_factor_low_rank(K.data(), T, DK, ranks[i], km) == CaStatus::Ok);
        CHECK(ca_factor_low_rank(V.data(), T, DV, ranks[i], vm) == CaStatus::Ok);
        AttentionLayout layout;
        CHECK(ca_build_layout(km, vm, layout) == CaStatus::Ok);
        AttentionResult direct;
        CHECK(ca_attention(Q.data(), NQ, layout, cfg, direct) == CaStatus::Ok);
        check_bounds_against_exact(direct, exact, "rank-ladder");
        errs[i] = max_output_l2_error(direct, exact);
    }
    CHECK_MSG(errs[3] <= errs[0] + 1e-3,
              "rank-8 attention error no worse than rank-1");
    CHECK_MSG(errs[3] < errs[0],
              "rank-8 attention is strictly better than rank-1 on noisy data");
}

void test_kvql_adapter_and_wire_guards() {
    reseed(0x5555ULL);
    const uint32_t T = 16, DK = 16, DV = 16, NQ = 2;
    std::vector<float> K = make_random_dense(T, DK, 4.0f);
    std::vector<float> V = make_random_dense(T, DV, -3.0f);
    std::vector<float> Q = make_queries(NQ, DK);
    const auto kwire = build_kvql_wire(T, DK, 16, 4, true, false, K);
    const auto vwire = build_kvql_wire(T, DV, 16, 4, true, true, V);

    CompressedMatrix km, vm;
    CHECK(ca_parse_kvql_wire(kwire.data(), kwire.size(), T, DK, km)
          == CaStatus::Ok);
    CHECK(ca_parse_kvql_wire(vwire.data(), vwire.size(), T, DV, vm)
          == CaStatus::Ok);
    CHECK(km.kind == MatrixKind::RotatedQuant);
    CHECK(km.quant.rotated && !km.quant.asymmetric && km.quant.bits == 4);
    CHECK(vm.quant.rotated && vm.quant.asymmetric);

    AttentionLayout layout;
    CHECK(ca_build_layout(km, vm, layout) == CaStatus::Ok);
    AttentionConfig cfg;
    AttentionResult direct, exact, control;
    CHECK(ca_attention(Q.data(), NQ, layout, cfg, direct) == CaStatus::Ok);
    CHECK(ca_attention_exact_reference(Q.data(), NQ, K.data(), V.data(), T,
                                       DK, DV, cfg, exact) == CaStatus::Ok);
    CHECK(ca_attention_decompress_control(Q.data(), NQ, layout, cfg, control)
          == CaStatus::Ok);
    check_bounds_against_exact(direct, exact, "kvql-direct");
    check_bounds_against_exact(control, exact, "kvql-control");
    CHECK(results_close(direct, control, 2e-3));
    CHECK(direct.stats.total_bytes_touched <
          control.stats.total_bytes_touched);
    CHECK(direct.stats.materialized_kv == false);

    // Adapter guards.
    CompressedMatrix bad;
    auto w = kwire;
    w[0] = 'X';
    CHECK(ca_parse_kvql_wire(w.data(), w.size(), T, DK, bad)
          == CaStatus::BadMagic);
    w = kwire;
    w[4] = 2; w[5] = 0;
    CHECK(ca_parse_kvql_wire(w.data(), w.size(), T, DK, bad)
          == CaStatus::UnsupportedVersion);
    w = kwire;
    w.pop_back();
    CHECK(ca_parse_kvql_wire(w.data(), w.size(), T, DK, bad)
          == CaStatus::TruncatedWire);
    w = kwire;
    w.push_back(0);
    CHECK(ca_parse_kvql_wire(w.data(), w.size(), T, DK, bad)
          == CaStatus::MalformedWire);
    w = kwire;
    w[40] ^= 0x01u;
    CHECK(ca_parse_kvql_wire(w.data(), w.size(), T, DK, bad)
          == CaStatus::ChecksumMismatch);
    w = kwire;
    w[20] = 0x7Fu;
    CHECK(ca_parse_kvql_wire(w.data(), w.size(), T, DK, bad)
          == CaStatus::MalformedWire);
    w = kwire;
    w[6] = static_cast<uint8_t>(w[6] | 0x04u); // raw flag, unsupported
    CHECK(ca_parse_kvql_wire(w.data(), w.size(), T, DK, bad)
          == CaStatus::UnsupportedFormat);
    // Invalid code value (bits=2 symmetric allows raw codes 0..2; 3 is invalid).
    const auto w2 = build_kvql_wire(T, DK, 16, 2, true, false, K);
    w = w2;
    // The first block starts with f32 scale (4 bytes); its next byte holds the
    // first 4 2-bit codes. Force code 0 to 3, then fix the checksum.
    w[44] = static_cast<uint8_t>((w[44] & ~0x03u) | 0x03u);
    rechecksum_kvql(w);
    CHECK(ca_parse_kvql_wire(w.data(), w.size(), T, DK, bad)
          == CaStatus::InvalidCode);
    CHECK(std::strcmp(ca_status_reason(CaStatus::BadMagic),
                      "RED:bad-magic") == 0);
    CHECK(std::strcmp(ca_status_reason(CaStatus::TruncatedWire),
                      "RED:truncated-wire") == 0);
    CHECK(std::strcmp(ca_status_reason(CaStatus::UnsupportedFormat),
                      "NODATA:unsupported-format") == 0);
}

void test_guards_tamper_and_receipts() {
    reseed(0x6666ULL);
    const uint32_t T = 8, DK = 8, DV = 8, NQ = 2;
    std::vector<float> K = make_lowrank_dense(T, DK, 3);
    std::vector<float> V = make_lowrank_dense(T, DV, 3);
    std::vector<float> Q = make_queries(NQ, DK);

    CompressedMatrix km, vm;
    CHECK(ca_factor_low_rank(K.data(), T, DK, 3, km) == CaStatus::Ok);
    CHECK(ca_factor_low_rank(V.data(), T, DV, 3, vm) == CaStatus::Ok);
    AttentionLayout layout;
    CHECK(ca_build_layout(km, vm, layout) == CaStatus::Ok);
    AttentionConfig cfg;
    AttentionResult direct;
    CHECK(ca_attention(Q.data(), NQ, layout, cfg, direct) == CaStatus::Ok);
    CHECK(ca_verify_attention_receipt(direct, layout, Q.data(), NQ));
    CHECK(direct.receipt_canonical.find("ca-receipt v1") == 0);
    CHECK(direct.receipt_canonical.find("mode=direct") != std::string::npos);
    CHECK(direct.receipt_sha256_hex.size() == 64);
    CHECK(direct.queries_sha256_hex.size() == 64);
    CHECK(direct.logits_sha256_hex.size() == 64);
    CHECK(direct.probs_sha256_hex.size() == 64);
    CHECK(direct.output_sha256_hex.size() == 64);
    CHECK(direct.bounds_sha256_hex.size() == 64);

    // Unsealed layout.
    AttentionLayout unsealed = layout;
    std::memset(unsealed.seal_sha256, 0, sizeof(unsealed.seal_sha256));
    unsealed.seal_sha256_hex.clear();
    AttentionResult bad;
    CHECK(ca_attention(Q.data(), NQ, unsealed, cfg, bad)
          == CaStatus::UnsealedLayout);
    CHECK(std::strncmp(bad.reason.c_str(), "RED:", 4) == 0);

    // Factor tamper without re-sealing.
    AttentionLayout tampered = layout;
    tampered.k.low_rank.u[0] += 0.25f;
    CHECK(ca_attention(Q.data(), NQ, tampered, cfg, bad)
          == CaStatus::SealMismatch);
    CHECK(ca_attention_decompress_control(Q.data(), NQ, tampered, cfg, bad)
          == CaStatus::SealMismatch);
    CHECK(!ca_verify_layout_seal(tampered));
    CHECK(!ca_verify_attention_receipt(direct, tampered, Q.data(), NQ));

    // Structural guards.
    AttentionLayout badshape = layout;
    badshape.k.cols += 1;
    CHECK(ca_attention(Q.data(), NQ, badshape, cfg, bad)
          != CaStatus::Ok);
    CHECK(std::strncmp(bad.reason.c_str(), "NODATA:", 7) == 0);

    CompressedMatrix v_bad = vm;
    v_bad.rows += 1;
    AttentionLayout l2;
    CHECK(ca_build_layout(km, v_bad, l2) != CaStatus::Ok);

    // Encoder/config guards.
    std::vector<float> nan_data = K;
    nan_data[0] = std::numeric_limits<float>::quiet_NaN();
    CompressedMatrix tmp;
    CHECK(ca_factor_low_rank(nan_data.data(), T, DK, 3, tmp)
          == CaStatus::NonFiniteInput);
    CHECK(ca_factor_low_rank(nullptr, T, DK, 3, tmp)
          == CaStatus::NullPointer);
    CHECK(ca_factor_low_rank(K.data(), 0, DK, 3, tmp)
          == CaStatus::EmptyInput);
    CHECK(ca_factor_low_rank(K.data(), T, DK, 0, tmp)
          == CaStatus::InvalidRank);
    CHECK(ca_factor_low_rank(K.data(), T, DK, 65, tmp)
          == CaStatus::InvalidRank);
    CHECK(ca_factor_quant_rotated(K.data(), T, DK, 12, 4, false, tmp)
          == CaStatus::InvalidConfig);
    CHECK(ca_factor_quant_rotated(K.data(), T, DK, 8, 1, false, tmp)
          == CaStatus::InvalidQuantBits);
    CHECK(ca_factor_quant_rotated(K.data(), T, DK, 8, 9, false, tmp)
          == CaStatus::InvalidQuantBits);
    // Overflow guard is reached before reading `dense`.
    float one = 1.0f;
    CHECK(ca_factor_low_rank(&one, 70000u, 70000u, 1, tmp)
          == CaStatus::ShapeOverflow);
    CHECK(ca_factor_tt(&one, 70000u, 70000u, 1, 1, 1, tmp)
          == CaStatus::ShapeOverflow);

    // Attention input guards.
    std::vector<float> badQ = Q;
    badQ[0] = std::numeric_limits<float>::infinity();
    CHECK(ca_attention(badQ.data(), NQ, layout, cfg, bad)
          == CaStatus::NonFiniteInput);
    CHECK(ca_attention(nullptr, NQ, layout, cfg, bad)
          == CaStatus::NullPointer);
    CHECK(ca_attention(Q.data(), 0, layout, cfg, bad)
          == CaStatus::EmptyInput);
    CHECK(ca_attention(Q.data(), kMaxQueries + 1, layout, cfg, bad)
          == CaStatus::ShapeOverflow);
    AttentionConfig bad_cfg;
    bad_cfg.scale = std::numeric_limits<double>::quiet_NaN();
    CHECK(ca_attention(Q.data(), NQ, layout, bad_cfg, bad)
          == CaStatus::InvalidConfig);
    bad_cfg.scale = -1.0;
    // Non-positive scale selects the default (documented <= 0).
    CHECK(ca_attention(Q.data(), NQ, layout, bad_cfg, bad) == CaStatus::Ok);

    // Result tamper is caught by receipt verification.
    AttentionResult r1 = direct;
    r1.logits[0] += 0.25;
    CHECK(!ca_verify_attention_receipt(r1, layout, Q.data(), NQ));
    AttentionResult r2 = direct;
    r2.probs[0] += 0.1;
    CHECK(!ca_verify_attention_receipt(r2, layout, Q.data(), NQ));
    AttentionResult r3 = direct;
    r3.output[0] += 0.25;
    CHECK(!ca_verify_attention_receipt(r3, layout, Q.data(), NQ));
    AttentionResult r4 = direct;
    r4.logit_abs_error_bound[0] += 1.0;
    CHECK(!ca_verify_attention_receipt(r4, layout, Q.data(), NQ));
    AttentionResult r5 = direct;
    r5.receipt_canonical += "tamper";
    CHECK(!ca_verify_attention_receipt(r5, layout, Q.data(), NQ));
    AttentionResult r6 = direct;
    r6.stats.mul_add_ops += 1;
    CHECK(!ca_verify_attention_receipt(r6, layout, Q.data(), NQ));
    std::vector<float> otherQ = Q;
    otherQ[0] += 0.5f;
    CHECK(!ca_verify_attention_receipt(direct, layout, otherQ.data(), NQ));

    // Status string typing.
    CHECK(std::strncmp(ca_status_reason(CaStatus::EmptyInput), "NODATA:", 7) == 0);
    CHECK(std::strncmp(ca_status_reason(CaStatus::ShapeMismatch), "NODATA:", 7) == 0);
    CHECK(std::strncmp(ca_status_reason(CaStatus::SealMismatch), "RED:", 4) == 0);
    CHECK(std::strncmp(ca_status_reason(CaStatus::OverflowLimit), "RED:", 4) == 0);
}

void test_determinism_and_mode_receipts() {
    reseed(0x7777ULL);
    const uint32_t T = 8, DK = 8, DV = 8, NQ = 2;
    std::vector<float> K = make_lowrank_dense(T, DK, 2);
    std::vector<float> V = make_lowrank_dense(T, DV, 2);
    std::vector<float> Q = make_queries(NQ, DK);
    CompressedMatrix km, vm;
    CHECK(ca_factor_low_rank(K.data(), T, DK, 2, km) == CaStatus::Ok);
    CHECK(ca_factor_low_rank(V.data(), T, DV, 2, vm) == CaStatus::Ok);
    AttentionLayout layout;
    CHECK(ca_build_layout(km, vm, layout) == CaStatus::Ok);
    AttentionConfig cfg;
    AttentionResult a, b, c, d;
    CHECK(ca_attention(Q.data(), NQ, layout, cfg, a) == CaStatus::Ok);
    CHECK(ca_attention(Q.data(), NQ, layout, cfg, b) == CaStatus::Ok);
    CHECK(same_result_bits(a, b));
    CHECK(a.receipt_sha256_hex == b.receipt_sha256_hex);
    CHECK(ca_attention_decompress_control(Q.data(), NQ, layout, cfg, c)
          == CaStatus::Ok);
    CHECK(ca_attention_decompress_control(Q.data(), NQ, layout, cfg, d)
          == CaStatus::Ok);
    CHECK(same_result_bits(c, d));
    CHECK(a.receipt_sha256_hex != c.receipt_sha256_hex);
    CHECK(ca_verify_attention_receipt(a, layout, Q.data(), NQ));
    CHECK(ca_verify_attention_receipt(c, layout, Q.data(), NQ));

    // K and V factor encoders deterministic (same input -> same seal).
    CompressedMatrix km2, vm2;
    CHECK(ca_factor_low_rank(K.data(), T, DK, 2, km2) == CaStatus::Ok);
    CHECK(ca_factor_low_rank(V.data(), T, DV, 2, vm2) == CaStatus::Ok);
    AttentionLayout layout2;
    CHECK(ca_build_layout(km2, vm2, layout2) == CaStatus::Ok);
    CHECK(layout.seal_sha256_hex == layout2.seal_sha256_hex);

    // Quantized rotated encoder deterministic too.
    reseed(0x8888ULL);
    std::vector<float> Kq = make_random_dense(T, DK, 3.0f);
    std::vector<float> Vq = make_random_dense(T, DV, -3.0f);
    CompressedMatrix qk1, qk2, qv1, qv2;
    CHECK(ca_factor_quant_rotated(Kq.data(), T, DK, 8, 4, false, qk1)
          == CaStatus::Ok);
    CHECK(ca_factor_quant_rotated(Kq.data(), T, DK, 8, 4, false, qk2)
          == CaStatus::Ok);
    CHECK(ca_factor_quant_rotated(Vq.data(), T, DV, 8, 4, false, qv1)
          == CaStatus::Ok);
    CHECK(ca_factor_quant_rotated(Vq.data(), T, DV, 8, 4, false, qv2)
          == CaStatus::Ok);
    AttentionLayout ql1, ql2;
    CHECK(ca_build_layout(qk1, qv1, ql1) == CaStatus::Ok);
    CHECK(ca_build_layout(qk2, qv2, ql2) == CaStatus::Ok);
    CHECK(ql1.seal_sha256_hex == ql2.seal_sha256_hex);
}

void test_honest_negatives_and_claims() {
    // Classical / synthetic honesty tags.
    CHECK(std::string(ca_execution_class()).find("CLASSICAL") != std::string::npos);
    const std::string notice = ca_claim_notice();
    CHECK(notice.find("SYNTHETIC") != std::string::npos);
    CHECK(notice.find("no quantum") != std::string::npos);

    reseed(0x9999ULL);
    const uint32_t T = 8, DK = 8, DV = 8, NQ = 1;
    std::vector<float> K = make_random_dense(T, DK, 0.0f);
    std::vector<float> V = make_random_dense(T, DV, 0.0f);
    std::vector<float> Q = make_queries(NQ, DK);
    AttentionConfig cfg;
    AttentionResult exact;
    CHECK(ca_attention_exact_reference(Q.data(), NQ, K.data(), V.data(), T,
                                       DK, DV, cfg, exact) == CaStatus::Ok);

    // Full-rank low-rank factor can exceed dense storage: compression is not
    // free, and direct does not claim to beat an exact dense input on bytes.
    CompressedMatrix km_full, vm_full;
    CHECK(ca_factor_low_rank(K.data(), T, DK, T, km_full) == CaStatus::Ok);
    CHECK(ca_factor_low_rank(V.data(), T, DV, T, vm_full) == CaStatus::Ok);
    const uint64_t factor_floats =
        km_full.low_rank.u.size() + km_full.low_rank.s.size() +
        km_full.low_rank.vt.size();
    CHECK_MSG(factor_floats > static_cast<uint64_t>(T) * DK,
              "full-rank factor storage can exceed dense K storage");
    AttentionLayout layout;
    CHECK(ca_build_layout(km_full, vm_full, layout) == CaStatus::Ok);
    AttentionResult direct, control;
    CHECK(ca_attention(Q.data(), NQ, layout, cfg, direct) == CaStatus::Ok);
    CHECK(ca_attention_decompress_control(Q.data(), NQ, layout, cfg, control)
          == CaStatus::Ok);
    // Accuracy is not magically better than decompress-then-attend.
    CHECK(results_close(direct, control, 1e-3));
    check_bounds_against_exact(direct, exact, "fullrank-direct");

    // Honest negative on tail behavior: a rank-1 compression of a random
    // full-rank matrix has a visibly non-trivial error and the bound reports it
    // rather than claiming exactness.
    CompressedMatrix km1, vm1;
    CHECK(ca_factor_low_rank(K.data(), T, DK, 1, km1) == CaStatus::Ok);
    CHECK(ca_factor_low_rank(V.data(), T, DV, 1, vm1) == CaStatus::Ok);
    AttentionLayout l1;
    CHECK(ca_build_layout(km1, vm1, l1) == CaStatus::Ok);
    AttentionResult r1;
    CHECK(ca_attention(Q.data(), NQ, l1, cfg, r1) == CaStatus::Ok);
    check_bounds_against_exact(r1, exact, "rank1-negative");
    CHECK(max_output_l2_error(r1, exact) > 1e-3);
    CHECK(r1.output_l2_error_bound[0] > 1e-3);
}

} // namespace

int main() {
    std::printf("compressed_attention tests: SYNTHETIC fixtures only; "
                "classical CPU; no quantum claim\n");
    test_low_rank_attention_and_control();
    test_tt_attention_and_control();
    test_quant_rotated_and_monotonic();
    test_rank_error_monotonic();
    test_kvql_adapter_and_wire_guards();
    test_guards_tamper_and_receipts();
    test_determinism_and_mode_receipts();
    test_honest_negatives_and_claims();
    std::printf("compressed_attention: %d passed, %d failed\n",
                g_tr.passed, g_tr.failed);
    return g_tr.failed == 0 ? 0 : 1;
}
