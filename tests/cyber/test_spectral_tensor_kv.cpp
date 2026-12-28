// Standalone C++17 unit test for the classical Adaptive Spectral-Tensor
// Residual KV codec (ASTR-KV).
//
// ALL FIXTURES ARE SYNTHETIC. This is classical CPU numerical linear algebra
// and scalar quantization: no quantum algorithm, no quantum speedup claim.
// Zero external test-framework dependencies.

#include "cyber_llama/spectral_tensor_kv.hpp"

#include <algorithm>
#include <chrono>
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

using namespace cyber_llama::astr;

// -----------------------------------------------------------------------------
// Deterministic synthetic fixture helpers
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
    const double u = static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0);
    return static_cast<float>(static_cast<double>(lo) + static_cast<double>(hi - lo) * u);
}

void reseed(uint64_t s) { g_rng = s; }

std::vector<float> make_lowrank(uint32_t tokens, uint32_t dim, uint32_t rank,
                                const std::vector<float> & amps) {
    std::vector<float> L(static_cast<size_t>(tokens) * rank);
    std::vector<float> R(static_cast<size_t>(rank) * dim);
    for (float & v : L) v = next_uni(-1.0f, 1.0f);
    for (float & v : R) v = next_uni(-1.0f, 1.0f);
    std::vector<float> A(static_cast<size_t>(tokens) * dim, 0.0f);
    for (uint32_t i = 0; i < tokens; ++i) {
        for (uint32_t j = 0; j < dim; ++j) {
            double s = 0.0;
            for (uint32_t k = 0; k < rank; ++k) {
                s += static_cast<double>(L[i * rank + k]) * amps[k] *
                     static_cast<double>(R[k * dim + j]);
            }
            A[i * dim + j] = static_cast<float>(s);
        }
    }
    return A;
}

std::vector<float> make_structured(uint32_t tokens, uint32_t dim) {
    // Anisotropic low-rank backbone + row-localized column spikes + mild noise.
    std::vector<float> A = make_lowrank(tokens, dim, 3, { 3.0f, 1.8f, 1.1f });
    for (uint32_t i = 0; i < tokens; ++i) {
        const uint32_t c0 = (i * 7u + 3u) % dim;
        const uint32_t c1 = (c0 + 1u) % dim;
        const uint32_t c2 = (c0 + 5u) % dim;
        A[i * dim + c0] += 2.2f;
        A[i * dim + c1] -= 1.4f;
        A[i * dim + c2] += 0.6f;
        for (uint32_t j = 0; j < dim; ++j) {
            A[i * dim + j] += next_uni(-0.05f, 0.05f);
        }
    }
    return A;
}

std::vector<float> make_hybrid_structured(uint32_t tokens, uint32_t dim) {
    // Dominant anisotropic rank-3 backbone (~95% energy) + dispersed
    // full-rank residual (~5% energy) with per-row localized bursts.
    std::vector<float> A = make_lowrank(tokens, dim, 3, { 12.0f, 10.0f, 8.0f });
    double base_sq = 0.0;
    for (float v : A) base_sq += static_cast<double>(v) * static_cast<double>(v);
    const double res_sq = base_sq * (0.05 / 0.95);
    const double sigma = std::sqrt(res_sq / (static_cast<double>(tokens) * dim) * 3.0);
    for (uint32_t i = 0; i < tokens; ++i) {
        for (uint32_t j = 0; j < dim; ++j) {
            A[i * dim + j] += static_cast<float>(sigma * next_uni(-1.0f, 1.0f));
        }
        const uint32_t c0 = (i * 13u + 5u) % dim;
        const uint32_t c1 = (c0 + 3u) % dim;
        A[i * dim + c0] += static_cast<float>(sigma * 2.0);
        A[i * dim + c1] -= static_cast<float>(sigma * 1.5);
    }
    return A;
}

std::vector<float> make_random(uint32_t tokens, uint32_t dim) {
    std::vector<float> A(static_cast<size_t>(tokens) * dim);
    for (float & v : A) v = next_uni(-1.0f, 1.0f);
    return A;
}

std::vector<float> make_high_entropy(uint32_t tokens, uint32_t dim) {
    // Finite floats with wide uniform exponent range and random mantissa bits;
    // byte histogram entropy approaches 8 bits/byte while remaining finite.
    std::vector<float> A(static_cast<size_t>(tokens) * dim);
    for (float & v : A) {
        const uint32_t r = static_cast<uint32_t>(next_u64() >> 32);
        const uint32_t sign = (r >> 31) & 1u;
        const uint32_t expo = 20u + (r % 220u); // finite exponent range
        const uint32_t mant = static_cast<uint32_t>(next_u64()) & 0x7FFFFFu;
        const uint32_t bits = (sign << 31) | (expo << 23) | mant;
        std::memcpy(&v, &bits, sizeof(v));
    }
    return A;
}

double rel_frob(const std::vector<float> & a, const std::vector<float> & b) {
    double num = 0.0;
    double den = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double d = static_cast<double>(a[i]) - static_cast<double>(b[i]);
        num += d * d;
        den += static_cast<double>(a[i]) * static_cast<double>(a[i]);
    }
    if (den <= 1e-60) return num <= 1e-60 ? 0.0 : 1.0;
    return std::sqrt(num / den);
}

double weighted_rel_frob(const std::vector<float> & a,
                         const std::vector<float> & b,
                         uint32_t tokens, uint32_t dim,
                         const std::vector<float> & w) {
    double num = 0.0;
    double den = 0.0;
    for (uint32_t i = 0; i < tokens; ++i) {
        for (uint32_t j = 0; j < dim; ++j) {
            const size_t idx = static_cast<size_t>(i) * dim + j;
            const double d = static_cast<double>(a[idx]) - static_cast<double>(b[idx]);
            num += static_cast<double>(w[i]) * d * d;
            den += static_cast<double>(w[i]) *
                   static_cast<double>(a[idx]) * static_cast<double>(a[idx]);
        }
    }
    if (den <= 1e-60) return num <= 1e-60 ? 0.0 : 1.0;
    return std::sqrt(num / den);
}

bool bit_identical(const std::vector<float> & a, const std::vector<float> & b) {
    if (a.size() != b.size()) return false;
    if (a.empty()) return true;
    return std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

// -----------------------------------------------------------------------------
// Independent test-local baselines (not the codec under test)
// -----------------------------------------------------------------------------

// Naive scalar quantization baseline: per-row symmetric max-abs scalar
// quantization with no spectral rotation and no low-rank core. The bit width
// is chosen so an 8-byte envelope + `tokens` f32 scales + packed codes fits
// inside the same total byte budget as the codec under test (generous: no
// SHA/checksum header).
double naive_quant_error(const std::vector<float> & A,
                         uint32_t tokens, uint32_t dim,
                         uint64_t budget_bytes) {
    const uint64_t elems = static_cast<uint64_t>(tokens) * dim;
    const uint64_t overhead = 8ULL + 4ULL * tokens;
    if (budget_bytes <= overhead) return 1.0;
    uint64_t bits = ((budget_bytes - overhead) * 8ULL) / elems;
    if (bits < 1u) return 1.0;
    if (bits >= 24u) return 0.0;
    const uint64_t levels = (1ULL << (bits - 1u));
    const double qmax = static_cast<double>(levels > 1 ? levels - 1 : 1);
    double num = 0.0;
    double den = 0.0;
    for (uint32_t i = 0; i < tokens; ++i) {
        double max_abs = 0.0;
        for (uint32_t j = 0; j < dim; ++j) {
            max_abs = std::max(max_abs,
                               std::fabs(static_cast<double>(A[i * dim + j])));
        }
        for (uint32_t j = 0; j < dim; ++j) {
            const double v = static_cast<double>(A[i * dim + j]);
            double rec = 0.0;
            if (max_abs > 0.0) {
                long q = std::lround((v / max_abs) * qmax);
                if (q > static_cast<long>(qmax)) q = static_cast<long>(qmax);
                if (q < -static_cast<long>(qmax)) q = -static_cast<long>(qmax);
                rec = (static_cast<double>(q) / qmax) * max_abs;
            }
            const double d = v - rec;
            num += d * d;
            den += v * v;
        }
    }
    return den <= 1e-60 ? 0.0 : std::sqrt(num / den);
}

// Test-local cyclic Jacobi symmetric eigendecomposition.
void test_jacobi(std::vector<double> & a, uint32_t n,
                 std::vector<double> & evals, std::vector<double> & V) {
    V.assign(static_cast<size_t>(n) * n, 0.0);
    for (uint32_t i = 0; i < n; ++i) V[i * n + i] = 1.0;
    for (uint32_t sweep = 0; sweep < 64; ++sweep) {
        double off = 0.0;
        for (uint32_t p = 0; p < n; ++p)
            for (uint32_t q = p + 1; q < n; ++q)
                off += a[p * n + q] * a[p * n + q];
        if (off < 1e-26) break;
        for (uint32_t p = 0; p < n; ++p) {
            for (uint32_t q = p + 1; q < n; ++q) {
                const double apq = a[p * n + q];
                if (std::fabs(apq) < 1e-300) continue;
                const double tau = (a[q * n + q] - a[p * n + p]) / (2.0 * apq);
                const double t = (tau >= 0.0 ? 1.0 : -1.0) /
                                 (std::fabs(tau) + std::sqrt(1.0 + tau * tau));
                const double cs = 1.0 / std::sqrt(1.0 + t * t);
                const double sn = t * cs;
                for (uint32_t r = 0; r < n; ++r) {
                    if (r == p || r == q) continue;
                    const double arp = a[r * n + p];
                    const double arq = a[r * n + q];
                    a[r * n + p] = cs * arp - sn * arq;
                    a[r * n + q] = sn * arp + cs * arq;
                    a[p * n + r] = a[r * n + p];
                    a[q * n + r] = a[r * n + q];
                }
                const double app = a[p * n + p];
                const double aqq = a[q * n + q];
                a[p * n + p] = cs * cs * app - 2.0 * sn * cs * apq + sn * sn * aqq;
                a[q * n + q] = sn * sn * app + 2.0 * sn * cs * apq + cs * cs * aqq;
                a[p * n + q] = 0.0;
                a[q * n + p] = 0.0;
                for (uint32_t r = 0; r < n; ++r) {
                    const double vrp = V[r * n + p];
                    const double vrq = V[r * n + q];
                    V[r * n + p] = cs * vrp - sn * vrq;
                    V[r * n + q] = sn * vrp + cs * vrq;
                }
            }
        }
    }
    evals.assign(n, 0.0);
    for (uint32_t i = 0; i < n; ++i) evals[i] = a[i * n + i];
}

// MPS-only baseline: raw-domain truncated SVD (no spectral transform, no
// residual), rank fitted generously to the same total byte budget.
double mps_only_error(const std::vector<float> & A,
                      uint32_t tokens, uint32_t dim,
                      uint64_t budget_bytes) {
    const uint32_t min_dim = std::min(tokens, dim);
    const uint64_t mps_overhead = 32ULL;
    if (budget_bytes <= mps_overhead) return 1.0;
    uint32_t rank = static_cast<uint32_t>(
        (budget_bytes - mps_overhead) / (4ULL * (tokens + dim)));
    if (rank > min_dim) rank = min_dim;
    if (rank == 0) return 1.0;
    if (rank >= min_dim) return 0.0;
    if (dim <= tokens) {
        std::vector<double> G(static_cast<size_t>(dim) * dim, 0.0);
        for (uint32_t a = 0; a < dim; ++a) {
            for (uint32_t b = 0; b < dim; ++b) {
                double s = 0.0;
                for (uint32_t i = 0; i < tokens; ++i) {
                    s += static_cast<double>(A[i * dim + a]) *
                         static_cast<double>(A[i * dim + b]);
                }
                G[a * dim + b] = s;
            }
        }
        std::vector<double> evals;
        std::vector<double> V;
        test_jacobi(G, dim, evals, V);
        std::vector<uint32_t> order(dim);
        for (uint32_t i = 0; i < dim; ++i) order[i] = i;
        std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
            return evals[a] > evals[b];
        });
        // Orthogonal projector columns of top-rank eigenvectors.
        std::vector<double> P(static_cast<size_t>(dim) * rank, 0.0);
        for (uint32_t c = 0; c < rank; ++c) {
            for (uint32_t r = 0; r < dim; ++r) {
                P[r * rank + c] = V[r * dim + order[c]];
            }
        }
        std::vector<double> coeff(static_cast<size_t>(tokens) * rank, 0.0);
        for (uint32_t i = 0; i < tokens; ++i)
            for (uint32_t c = 0; c < rank; ++c) {
                double s = 0.0;
                for (uint32_t a = 0; a < dim; ++a)
                    s += static_cast<double>(A[i * dim + a]) * P[a * rank + c];
                coeff[i * rank + c] = s;
            }
        double num = 0.0, den = 0.0;
        for (uint32_t i = 0; i < tokens; ++i) {
            for (uint32_t j = 0; j < dim; ++j) {
                double rec = 0.0;
                for (uint32_t c = 0; c < rank; ++c)
                    rec += coeff[i * rank + c] * P[j * rank + c];
                const double v = static_cast<double>(A[i * dim + j]);
                const double d = v - rec;
                num += d * d;
                den += v * v;
            }
        }
        return den <= 1e-60 ? 0.0 : std::sqrt(num / den);
    }
    // tokens < dim: eigen of A A^T.
    std::vector<double> G(static_cast<size_t>(tokens) * tokens, 0.0);
    for (uint32_t a = 0; a < tokens; ++a) {
        for (uint32_t b = 0; b < tokens; ++b) {
            double s = 0.0;
            for (uint32_t j = 0; j < dim; ++j) {
                s += static_cast<double>(A[a * dim + j]) *
                     static_cast<double>(A[b * dim + j]);
            }
            G[a * tokens + b] = s;
        }
    }
    std::vector<double> evals;
    std::vector<double> U;
    test_jacobi(G, tokens, evals, U);
    std::vector<uint32_t> order(tokens);
    for (uint32_t i = 0; i < tokens; ++i) order[i] = i;
    std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
        return evals[a] > evals[b];
    });
    std::vector<double> P(static_cast<size_t>(tokens) * rank, 0.0);
    for (uint32_t c = 0; c < rank; ++c)
        for (uint32_t r = 0; r < tokens; ++r)
            P[r * rank + c] = U[r * tokens + order[c]];
    double num = 0.0, den = 0.0;
    for (uint32_t i = 0; i < tokens; ++i) {
        for (uint32_t j = 0; j < dim; ++j) {
            double rec = 0.0;
            for (uint32_t c = 0; c < rank; ++c) {
                double dot = 0.0;
                for (uint32_t a = 0; a < tokens; ++a)
                    dot += P[a * rank + c] * static_cast<double>(A[a * dim + j]);
                rec += P[i * rank + c] * dot;
            }
            const double v = static_cast<double>(A[i * dim + j]);
            const double d = v - rec;
            num += d * d;
            den += v * v;
        }
    }
    return den <= 1e-60 ? 0.0 : std::sqrt(num / den);
}

// -----------------------------------------------------------------------------
// Wire forging helpers (using exposed public hash primitives)
// -----------------------------------------------------------------------------

uint32_t rd_u32(const std::vector<uint8_t> & w, size_t off) {
    return static_cast<uint32_t>(w[off]) |
           (static_cast<uint32_t>(w[off + 1]) << 8) |
           (static_cast<uint32_t>(w[off + 2]) << 16) |
           (static_cast<uint32_t>(w[off + 3]) << 24);
}

uint64_t rd_u64(const std::vector<uint8_t> & w, size_t off) {
    uint64_t v = 0;
    for (int i = 0; i < 8; ++i) v |= static_cast<uint64_t>(w[off + i]) << (8 * i);
    return v;
}

void wr_u32(std::vector<uint8_t> & w, size_t off, uint32_t v) {
    for (int i = 0; i < 4; ++i) w[off + i] = static_cast<uint8_t>((v >> (8 * i)) & 0xFFu);
}

void wr_u64(std::vector<uint8_t> & w, size_t off, uint64_t v) {
    for (int i = 0; i < 8; ++i) w[off + i] = static_cast<uint8_t>((v >> (8 * i)) & 0xFFu);
}

void rehash_wire(std::vector<uint8_t> & w) {
    if (w.size() < kAstrHeaderBytes) return;
    const uint64_t payload_bytes = rd_u64(w, 32);
    std::vector<uint8_t> buf;
    buf.insert(buf.end(), w.begin(), w.begin() + 48);
    buf.insert(buf.end(), w.begin() + 56, w.begin() + 64);
    buf.insert(buf.end(), w.begin() + kAstrHeaderBytes,
               w.begin() + kAstrHeaderBytes + static_cast<size_t>(payload_bytes));
    wr_u64(w, 48, astr_fnv1a64(buf.data(), buf.size()));
    std::vector<uint8_t> buf2;
    buf2.insert(buf2.end(), w.begin(), w.begin() + 64);
    buf2.insert(buf2.end(), w.begin() + kAstrHeaderBytes,
                w.begin() + kAstrHeaderBytes + static_cast<size_t>(payload_bytes));
    uint8_t sha[32];
    astr_sha256(buf2.data(), buf2.size(), sha);
    std::memcpy(w.data() + 64, sha, 32);
}

// -----------------------------------------------------------------------------
// Test sections
// -----------------------------------------------------------------------------

void test_status_hashes_config() {
    std::printf("[SECTION] status_hashes_config\n");
    CHECK(std::strcmp(astr_status_reason(AstrStatus::Ok), "OK") == 0);
    CHECK(std::strcmp(astr_status_reason(AstrStatus::InvalidArgument),
                      "NODATA:invalid-argument") == 0);
    CHECK(std::strcmp(astr_status_reason(AstrStatus::InvalidWeights),
                      "NODATA:invalid-weights") == 0);
    CHECK(std::strcmp(astr_status_reason(AstrStatus::ErrorBudgetUnsatisfiable),
                      "RED:error-budget-unsatisfiable") == 0);
    CHECK(std::strcmp(astr_status_reason(AstrStatus::ChecksumMismatch),
                      "RED:checksum-mismatch") == 0);
    CHECK(std::strcmp(astr_status_reason(AstrStatus::ShaMismatch),
                      "RED:sha256-mismatch") == 0);
    CHECK(std::strcmp(astr_status_reason(static_cast<int32_t>(AstrStatus::BadMagic)),
                      "RED:bad-magic") == 0);

    const std::string exec = astr_execution_class();
    CHECK(exec.find("CLASSICAL-CPU") != std::string::npos);
    CHECK(exec.find("spectral") != std::string::npos);

    // Known hash test vectors.
    const char * abc = "abc";
    uint8_t sha[32];
    astr_sha256(reinterpret_cast<const uint8_t *>(abc), 3, sha);
    CHECK(astr_sha256_hex(reinterpret_cast<const uint8_t *>(abc), 3) ==
          "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    CHECK(astr_fnv1a64(reinterpret_cast<const uint8_t *>(abc), 3) ==
          0xE71FA2190541574BULL);
    CHECK(astr_fnv1a64(nullptr, 0) == 14695981039346656037ULL);

    AstrConfig cfg;
    CHECK(astr_config_valid(cfg));

    cfg = AstrConfig{};
    cfg.max_rank = kAstrMaxRank + 1u;
    CHECK(!astr_config_valid(cfg));

    cfg = AstrConfig{};
    cfg.min_rank = 3u;
    cfg.max_rank = 2u;
    CHECK(!astr_config_valid(cfg));

    cfg = AstrConfig{};
    cfg.max_rel_error = std::numeric_limits<double>::quiet_NaN();
    CHECK(!astr_config_valid(cfg));

    cfg = AstrConfig{};
    cfg.max_rel_error = -0.1;
    CHECK(!astr_config_valid(cfg));

    cfg = AstrConfig{};
    cfg.max_rel_error = 1.5;
    CHECK(!astr_config_valid(cfg));

    cfg = AstrConfig{};
    cfg.target_ratio = 0.5;
    CHECK(!astr_config_valid(cfg));

    cfg = AstrConfig{};
    cfg.enforce_error_budget = false;
    cfg.target_ratio = 0.0;
    CHECK(!astr_config_valid(cfg));

    cfg = AstrConfig{};
    cfg.enforce_error_budget = false;
    cfg.target_ratio = 2.0;
    CHECK(astr_config_valid(cfg));

    cfg = AstrConfig{};
    cfg.block_sizes = { 8u, 12u };
    CHECK(!astr_config_valid(cfg));

    cfg = AstrConfig{};
    cfg.block_sizes.clear();
    CHECK(!astr_config_valid(cfg));

    cfg = AstrConfig{};
    cfg.bit_ladder = { 0u, 1u };
    CHECK(!astr_config_valid(cfg));

    cfg = AstrConfig{};
    cfg.bit_ladder.clear();
    CHECK(!astr_config_valid(cfg));

    cfg = AstrConfig{};
    cfg.svd_oversample = kAstrMaxOversample + 1u;
    CHECK(!astr_config_valid(cfg));

    cfg = AstrConfig{};
    cfg.svd_power_iters = kAstrMaxPowerIters + 1u;
    CHECK(!astr_config_valid(cfg));
}

void test_structured_roundtrip_and_guards() {
    std::printf("[SECTION] structured_roundtrip_and_encode_guards\n");
    reseed(101);
    const uint32_t tokens = 32, dim = 32;
    const std::vector<float> A = make_structured(tokens, dim);

    AstrConfig cfg;
    cfg.max_rel_error = 0.05;
    cfg.max_rank = 8;
    std::vector<uint8_t> wire;
    AstrStats st;
    CHECK(astr_kv_compress(A.data(), tokens, dim, nullptr, cfg, wire, &st) == 0);
    CHECK(!wire.empty());
    CHECK(std::memcmp(wire.data(), "ASTR", 4) == 0);
    CHECK(wire.size() >= kAstrHeaderBytes);
    CHECK(rd_u32(wire, 28) == kAstrHeaderBytes);
    CHECK(st.tokens == tokens && st.dim == dim);
    CHECK(!st.lossless);
    CHECK(st.spectral_used);
    CHECK(st.error_measured);
    CHECK(st.bound_ok);
    CHECK(st.candidates_evaluated > 0u);
    CHECK(st.rel_frobenius_error <= cfg.max_rel_error);
    CHECK(st.compression_ratio > 1.0);
    CHECK(st.wire_bytes == wire.size());
    CHECK(st.payload_bytes == wire.size() - kAstrHeaderBytes);
    CHECK(st.outlier_score <= cfg.outlier_score_threshold);
    CHECK(st.byte_entropy > 0.0);

    std::vector<float> out;
    uint32_t ot = 0, od = 0;
    AstrStats dst;
    CHECK(astr_kv_decompress(wire.data(), wire.size(), out, &ot, &od, &dst) == 0);
    CHECK(ot == tokens && od == dim);
    CHECK(out.size() == A.size());
    CHECK(dst.tokens == tokens && dst.dim == dim);
    CHECK(dst.rank_used == st.rank_used);
    CHECK(dst.block_size == st.block_size);
    CHECK(dst.bits_used == st.bits_used);
    CHECK(dst.padded_dim == st.padded_dim);
    CHECK(!dst.lossless && dst.spectral_used);
    CHECK(!dst.error_measured);
    CHECK(!dst.bound_ok);
    CHECK(dst.wire_bytes == wire.size());
    CHECK(dst.payload_bytes == st.payload_bytes);

    const double measured = rel_frob(A, out);
    CHECK_MSG(std::fabs(measured - st.rel_frobenius_error) < 1e-5,
              "reported error must match decoded reconstruction");
    CHECK(measured <= cfg.max_rel_error);

    // Encode input guards.
    std::vector<uint8_t> guard_out;
    AstrStats gst;
    CHECK(astr_kv_compress(nullptr, tokens, dim, nullptr, cfg, guard_out, &gst) ==
          static_cast<int32_t>(AstrStatus::InvalidArgument));
    CHECK(guard_out.empty());
    CHECK(astr_kv_compress(A.data(), 0u, dim, nullptr, cfg, guard_out, &gst) ==
          static_cast<int32_t>(AstrStatus::EmptyInput));
    CHECK(astr_kv_compress(A.data(), tokens, 0u, nullptr, cfg, guard_out, &gst) ==
          static_cast<int32_t>(AstrStatus::EmptyInput));
    CHECK(astr_kv_compress(A.data(), kAstrMaxTokens + 1u, 1u, nullptr, cfg,
                           guard_out, &gst) ==
          static_cast<int32_t>(AstrStatus::OverflowLimit));
    CHECK(astr_kv_compress(A.data(), 2048u, 1024u, nullptr, cfg, guard_out, &gst) ==
          static_cast<int32_t>(AstrStatus::OverflowLimit));

    std::vector<float> bad = A;
    bad[17] = std::numeric_limits<float>::quiet_NaN();
    CHECK(astr_kv_compress(bad.data(), tokens, dim, nullptr, cfg, guard_out, &gst) ==
          static_cast<int32_t>(AstrStatus::NonFiniteInput));
    bad = A;
    bad[9] = std::numeric_limits<float>::infinity();
    CHECK(astr_kv_compress(bad.data(), tokens, dim, nullptr, cfg, guard_out, &gst) ==
          static_cast<int32_t>(AstrStatus::NonFiniteInput));

    std::vector<float> badw(tokens, 1.0f);
    badw[2] = 0.0f;
    CHECK(astr_kv_compress(A.data(), tokens, dim, badw.data(), cfg, guard_out, &gst) ==
          static_cast<int32_t>(AstrStatus::InvalidWeights));
    badw[2] = -1.0f;
    CHECK(astr_kv_compress(A.data(), tokens, dim, badw.data(), cfg, guard_out, &gst) ==
          static_cast<int32_t>(AstrStatus::InvalidWeights));
    badw[2] = std::numeric_limits<float>::quiet_NaN();
    CHECK(astr_kv_compress(A.data(), tokens, dim, badw.data(), cfg, guard_out, &gst) ==
          static_cast<int32_t>(AstrStatus::InvalidWeights));

    AstrConfig badcfg;
    badcfg.max_rank = 1000u;
    CHECK(astr_kv_compress(A.data(), tokens, dim, nullptr, badcfg, guard_out, &gst) ==
          static_cast<int32_t>(AstrStatus::InvalidConfig));

    // Decode argument guards.
    std::vector<float> dout;
    CHECK(astr_kv_decompress(nullptr, 0, dout) ==
          static_cast<int32_t>(AstrStatus::TruncatedWire));
    CHECK(astr_kv_decompress(nullptr, 5, dout) ==
          static_cast<int32_t>(AstrStatus::InvalidArgument));
}

void test_ratio_and_error_sweeps() {
    std::printf("[SECTION] ratio_and_error_sweeps\n");
    reseed(202);
    const uint32_t tokens = 32, dim = 32;
    const std::vector<float> A = make_structured(tokens, dim);

    const double targets[] = { 1.5, 2.5, 4.0, 6.0 };
    std::vector<double> errors;
    std::vector<uint64_t> bytes;
    for (double target : targets) {
        AstrConfig cfg;
        cfg.enforce_error_budget = false;
        cfg.target_ratio = target;
        cfg.max_rank = 8;
        std::vector<uint8_t> wire;
        AstrStats st;
        const int32_t rc = astr_kv_compress(A.data(), tokens, dim, nullptr, cfg, wire, &st);
        CHECK_MSG(rc == 0, std::string("ratio target ") + std::to_string(target) +
                               " should be feasible: " + astr_status_reason(rc));
        if (rc != 0) continue;
        CHECK(st.compression_ratio >= target - 1e-9);
        std::vector<float> out;
        AstrStats dst;
        CHECK(astr_kv_decompress(wire.data(), wire.size(), out, nullptr, nullptr, &dst) == 0);
        const double measured = rel_frob(A, out);
        CHECK(std::fabs(measured - st.rel_frobenius_error) < 1e-5);
        errors.push_back(measured);
        bytes.push_back(wire.size());
        CHECK_MSG(wire.size() * target <= A.size() * sizeof(float) + 4u,
                  "wire size must satisfy target ratio");
    }
    CHECK(errors.size() == 4u);
    if (errors.size() == 4u) {
        for (size_t i = 1; i < errors.size(); ++i) {
            CHECK_MSG(errors[i] >= errors[i - 1] - 1e-9,
                      "error must not decrease as target ratio rises");
            CHECK_MSG(bytes[i] <= bytes[i - 1] + 1u,
                      "wire bytes should not grow at a higher target ratio");
        }
        CHECK_MSG(errors.back() > errors.front() + 1e-4,
                  "higher compression ratio should cost some error on structured data");
        std::printf("  ratio sweep measured errors:");
        for (size_t i = 0; i < errors.size(); ++i) {
            std::printf(" target=%.2f bytes=%llu err=%.6f", targets[i],
                        static_cast<unsigned long long>(bytes[i]), errors[i]);
        }
        std::printf("\n");
    }

    // Error-budget sweep: tighter bounds require at least as many bytes and
    // every selected block must satisfy its bound on the decoded output.
    const double bounds[] = { 0.25, 0.1, 0.05, 0.02 };
    uint64_t prev_bytes = 0;
    double prev_err = 2.0;
    for (double bound : bounds) {
        AstrConfig cfg;
        cfg.max_rel_error = bound;
        cfg.max_rank = 8;
        std::vector<uint8_t> wire;
        AstrStats st;
        const int32_t rc = astr_kv_compress(A.data(), tokens, dim, nullptr, cfg, wire, &st);
        CHECK_MSG(rc == 0, std::string("error bound ") + std::to_string(bound) +
                               " should be feasible: " + astr_status_reason(rc));
        if (rc != 0) continue;
        CHECK(st.bound_ok);
        CHECK(st.rel_frobenius_error <= bound);
        std::vector<float> out;
        CHECK(astr_kv_decompress(wire.data(), wire.size(), out) == 0);
        const double measured = rel_frob(A, out);
        CHECK(measured <= bound);
        CHECK(std::fabs(measured - st.rel_frobenius_error) < 1e-5);
        CHECK_MSG(wire.size() >= prev_bytes,
                  "tighter error bound must not shrink the wire");
        CHECK_MSG(measured <= prev_err + 1e-6,
                  "tighter error bound must not increase actual error");
        prev_bytes = wire.size();
        prev_err = measured;
        std::printf("  error sweep bound=%.3f bytes=%llu err=%.6f rank=%u bits=%u block=%u\n",
                    bound, static_cast<unsigned long long>(wire.size()), measured,
                    st.rank_used, st.bits_used, st.block_size);
    }
}

void test_hybrid_beats_baselines_and_honest_negative() {
    std::printf("[SECTION] hybrid_vs_baselines\n");
    reseed(303);
    const uint32_t tokens = 128, dim = 128;
    const std::vector<float> A = make_hybrid_structured(tokens, dim);

    AstrConfig cfg;
    cfg.enforce_error_budget = false;
    cfg.target_ratio = 5.0;
    cfg.max_rank = 10;
    std::vector<uint8_t> wire;
    AstrStats st;
    const int32_t rc = astr_kv_compress(A.data(), tokens, dim, nullptr, cfg, wire, &st);
    CHECK_MSG(rc == 0, std::string("hybrid structured encode: ") + astr_status_reason(rc));
    if (rc == 0) {
        std::vector<float> out;
        CHECK(astr_kv_decompress(wire.data(), wire.size(), out) == 0);
        const double e_astr = rel_frob(A, out);
        const double e_naive = naive_quant_error(A, tokens, dim, wire.size());
        const double e_mps = mps_only_error(A, tokens, dim, wire.size());
        std::printf("  hybrid structured matched-budget=%llu bytes: astr=%.6f naive=%.6f mps=%.6f "
                    "(rank=%u bits=%u block=%u)\n",
                    static_cast<unsigned long long>(wire.size()),
                    e_astr, e_naive, e_mps,
                    st.rank_used, st.bits_used, st.block_size);
        CHECK_MSG(e_astr < e_naive * 0.90,
                  "spectral+tensor+residual should beat naive scalar quant at matched bits");
        CHECK_MSG(e_astr < e_mps * 0.50,
                  "spectral+tensor+residual should beat MPS-only at matched bits");
        CHECK(std::fabs(e_astr - st.rel_frobenius_error) < 1e-5);
    }

    // Honest negative: on a pure low-rank block, an MPS-only raw-SVD baseline
    // given the same byte budget is at least as accurate as the hybrid codec.
    reseed(404);
    const uint32_t lt = 32, ld = 32;
    const std::vector<float> L = make_lowrank(lt, ld, 2, { 2.0f, 1.0f });
    AstrConfig lcfg;
    lcfg.enforce_error_budget = false;
    lcfg.target_ratio = 2.0;
    lcfg.max_rank = 8;
    std::vector<uint8_t> lwire;
    AstrStats lst;
    const int32_t lrc = astr_kv_compress(L.data(), lt, ld, nullptr, lcfg, lwire, &lst);
    CHECK_MSG(lrc == 0, std::string("pure low-rank encode: ") + astr_status_reason(lrc));
    if (lrc == 0) {
        std::vector<float> lout;
        CHECK(astr_kv_decompress(lwire.data(), lwire.size(), lout) == 0);
        const double e_astr = rel_frob(L, lout);
        const double e_mps = mps_only_error(L, lt, ld, lwire.size());
        const double e_naive = naive_quant_error(L, lt, ld, lwire.size());
        std::printf("  honest negative pure-lowrank budget=%llu bytes: astr=%.6e mps=%.6e naive=%.6e\n",
                    static_cast<unsigned long long>(lwire.size()), e_astr, e_mps, e_naive);
        CHECK_MSG(e_mps <= e_astr + 1e-4,
                  "honest negative: MPS-only must not be beaten on pure low-rank data");
        CHECK_MSG(!(e_astr < e_mps * 0.5),
                  "honest negative: hybrid does not claim a strict win on pure low-rank data");
    }
}

void test_lossless_fallback_and_outliers() {
    std::printf("[SECTION] lossless_fallback_outliers_entropy\n");
    reseed(505);
    const uint32_t tokens = 24, dim = 24;
    const std::vector<float> A = make_random(tokens, dim);

    // Forced lossless.
    AstrConfig fcfg;
    fcfg.force_lossless = true;
    std::vector<uint8_t> wire;
    AstrStats st;
    CHECK(astr_kv_compress(A.data(), tokens, dim, nullptr, fcfg, wire, &st) == 0);
    CHECK(st.lossless);
    CHECK(!st.spectral_used);
    CHECK(st.fallback_reason == AstrFallbackReason::ForcedLossless);
    CHECK(st.wire_bytes == kAstrHeaderBytes + 4u * A.size());
    CHECK(wire.size() == kAstrHeaderBytes + 4u * A.size());
    std::vector<uint8_t> wire2;
    AstrStats st2;
    CHECK(astr_kv_compress(A.data(), tokens, dim, nullptr, fcfg, wire2, &st2) == 0);
    CHECK(wire == wire2);
    std::vector<float> out;
    AstrStats dst;
    CHECK(astr_kv_decompress(wire.data(), wire.size(), out, nullptr, nullptr, &dst) == 0);
    CHECK(bit_identical(A, out));
    CHECK(dst.lossless);
    CHECK(dst.fallback_reason == AstrFallbackReason::ForcedLossless);
    CHECK(!dst.error_measured);

    // Exact error budget (max_rel_error == 0) forces exact raw fallback.
    AstrConfig ecfg;
    ecfg.max_rel_error = 0.0;
    ecfg.lossless_fallback = true;
    ecfg.max_rank = 4;
    std::vector<uint8_t> ewire;
    AstrStats est;
    CHECK(astr_kv_compress(A.data(), tokens, dim, nullptr, ecfg, ewire, &est) == 0);
    CHECK(est.lossless);
    CHECK(est.bound_ok);
    CHECK(est.rel_frobenius_error == 0.0);
    CHECK(est.fallback_reason == AstrFallbackReason::NoFeasibleCandidate);
    std::vector<float> eout;
    CHECK(astr_kv_decompress(ewire.data(), ewire.size(), eout) == 0);
    CHECK(bit_identical(A, eout));

    // Same exact budget with fallback disabled fails closed, typed RED.
    ecfg.lossless_fallback = false;
    std::vector<uint8_t> failwire;
    const int32_t rc = astr_kv_compress(A.data(), tokens, dim, nullptr, ecfg, failwire, &est);
    CHECK(rc == static_cast<int32_t>(AstrStatus::ErrorBudgetUnsatisfiable));
    CHECK(std::strcmp(astr_status_reason(rc), "RED:error-budget-unsatisfiable") == 0);
    CHECK(failwire.empty());

    // Extreme outlier triggers exact outlier fallback.
    reseed(606);
    std::vector<float> outlier = make_structured(tokens, dim);
    outlier[5 * dim + 5] = 20000.0f;
    AstrConfig ocfg;
    std::vector<uint8_t> owire;
    AstrStats ost;
    CHECK(astr_kv_compress(outlier.data(), tokens, dim, nullptr, ocfg, owire, &ost) == 0);
    CHECK(ost.outlier_score > ocfg.outlier_score_threshold);
    CHECK(ost.lossless);
    CHECK(ost.fallback_reason == AstrFallbackReason::OutlierScore);
    std::vector<float> oout;
    CHECK(astr_kv_decompress(owire.data(), owire.size(), oout) == 0);
    CHECK(bit_identical(outlier, oout));

    // High-entropy finite floats trigger exact entropy fallback when the
    // outlier detector is not the deciding trigger.
    reseed(707);
    const std::vector<float> H = make_high_entropy(tokens, dim);
    AstrConfig hcfg;
    hcfg.outlier_score_threshold = 1e30;
    std::vector<uint8_t> hwire;
    AstrStats hst;
    CHECK(astr_kv_compress(H.data(), tokens, dim, nullptr, hcfg, hwire, &hst) == 0);
    CHECK_MSG(hst.byte_entropy > hcfg.high_entropy_bits,
              "entropy fixture must exceed high_entropy_bits: " +
                  std::to_string(hst.byte_entropy));
    CHECK(hst.lossless);
    CHECK(hst.fallback_reason == AstrFallbackReason::HighEntropy);
    std::vector<float> hout;
    CHECK(astr_kv_decompress(hwire.data(), hwire.size(), hout) == 0);
    CHECK(bit_identical(H, hout));
    std::printf("  fallback diagnostics: outlier_score=%.3f entropy=%.4f\n",
                hst.outlier_score, hst.byte_entropy);
}

void test_wire_guards_and_tamper() {
    std::printf("[SECTION] wire_guards_truncation_tamper\n");
    reseed(808);
    const uint32_t tokens = 16, dim = 16;
    const std::vector<float> A = make_structured(tokens, dim);
    AstrConfig cfg;
    cfg.max_rel_error = 0.08;
    cfg.max_rank = 4;
    std::vector<uint8_t> wire;
    AstrStats st;
    CHECK(astr_kv_compress(A.data(), tokens, dim, nullptr, cfg, wire, &st) == 0);
    CHECK(!wire.empty());

    auto expect_fail = [&](const std::vector<uint8_t> & w, uint32_t expected,
                           const char * label) {
        std::vector<float> out;
        const int32_t rc = astr_kv_decompress(w.empty() ? nullptr : w.data(), w.size(), out);
        CHECK_MSG(rc == static_cast<int32_t>(expected),
                  std::string(label) + " expected " +
                      astr_status_reason(static_cast<AstrStatus>(expected)) +
                      " got " + astr_status_reason(rc));
        CHECK_MSG(out.empty(), std::string(label) + " must clear output on failure");
        CHECK(std::strncmp(astr_status_reason(rc), "RED:", 4) == 0);
    };

    // Truncation / trailing data.
    expect_fail(std::vector<uint8_t>(), static_cast<uint32_t>(AstrStatus::TruncatedWire),
                "empty");
    expect_fail(std::vector<uint8_t>(wire.begin(), wire.begin() + 3),
                static_cast<uint32_t>(AstrStatus::TruncatedWire), "magic-truncated");
    expect_fail(std::vector<uint8_t>(wire.begin(), wire.begin() + 95),
                static_cast<uint32_t>(AstrStatus::TruncatedWire), "header-truncated");
    expect_fail(std::vector<uint8_t>(wire.begin(), wire.end() - 1),
                static_cast<uint32_t>(AstrStatus::TruncatedWire), "payload-truncated");
    {
        std::vector<uint8_t> w = wire;
        w.push_back(0u);
        expect_fail(w, static_cast<uint32_t>(AstrStatus::PayloadSizeMismatch), "trailing");
    }

    // Field tamper without rehashing.
    {
        std::vector<uint8_t> w = wire;
        w[0] ^= 0x20u;
        expect_fail(w, static_cast<uint32_t>(AstrStatus::BadMagic), "bad-magic");
        w = wire;
        w[4] = 2u;
        expect_fail(w, static_cast<uint32_t>(AstrStatus::UnsupportedVersion), "version");
        w = wire;
        w[7] ^= 0x04u; // flags reserved bit
        expect_fail(w, static_cast<uint32_t>(AstrStatus::ChecksumMismatch), "flags-tamper");
        w = wire;
        w[26] ^= 0x01u; // reserved0
        expect_fail(w, static_cast<uint32_t>(AstrStatus::ChecksumMismatch), "reserved-tamper");
        w = wire;
        w[kAstrHeaderBytes + st.payload_bytes - 1u] ^= 0x01u;
        expect_fail(w, static_cast<uint32_t>(AstrStatus::ChecksumMismatch), "payload-tamper");
        w = wire;
        w[48] ^= 0x01u; // checksum field
        expect_fail(w, static_cast<uint32_t>(AstrStatus::ChecksumMismatch), "checksum-field");
        w = wire;
        w[64] ^= 0x01u; // SHA field itself
        expect_fail(w, static_cast<uint32_t>(AstrStatus::ShaMismatch), "sha-field");
    }

    // Forged-but-rehashed headers exercise semantic dimension/field guards.
    {
        std::vector<uint8_t> w = wire;
        w[6] = 2u; // unsupported codec
        rehash_wire(w);
        expect_fail(w, static_cast<uint32_t>(AstrStatus::UnsupportedCodec), "codec");

        w = wire;
        wr_u32(w, 28, 80u); // header_bytes != 96
        rehash_wire(w);
        expect_fail(w, static_cast<uint32_t>(AstrStatus::MalformedHeader), "header-bytes");

        w = wire;
        wr_u32(w, 8, 0u); // tokens = 0
        rehash_wire(w);
        expect_fail(w, static_cast<uint32_t>(AstrStatus::MalformedHeader), "zero-tokens");

        w = wire;
        wr_u32(w, 12, 0u); // dim = 0
        rehash_wire(w);
        expect_fail(w, static_cast<uint32_t>(AstrStatus::MalformedHeader), "zero-dim");

        w = wire;
        wr_u32(w, 8, kAstrMaxTokens + 1u);
        rehash_wire(w);
        expect_fail(w, static_cast<uint32_t>(AstrStatus::OverflowLimit), "token-limit");

        w = wire;
        wr_u32(w, 16, rd_u32(w, 16) + 8u); // padded_dim not multiple of block
        rehash_wire(w);
        expect_fail(w, static_cast<uint32_t>(AstrStatus::MalformedHeader), "padded-dim");

        w = wire;
        wr_u32(w, 8, 1u); // tokens = 1
        wr_u32(w, 12, 1u); // dim = 1
        w[20] = 8u; w[21] = 0u; // block_size = 8
        wr_u32(w, 16, 8u); // padded_dim = 8
        w[22] = 2u; w[23] = 0u; // rank = 2 > tokens
        w[24] = 0u;
        wr_u64(w, 32, 0u);
        wr_u64(w, 40, 4u);
        w.resize(kAstrHeaderBytes);
        rehash_wire(w);
        expect_fail(w, static_cast<uint32_t>(AstrStatus::DimensionMismatch), "rank>tokens");

        w = wire;
        w[24] = 1u; // invalid bits
        rehash_wire(w);
        expect_fail(w, static_cast<uint32_t>(AstrStatus::MalformedHeader), "bits");

        w = wire;
        wr_u32(w, 16, rd_u32(w, 16) + 8u);
        wr_u64(w, 32, rd_u64(w, 32) - 8u);
        w.resize(w.size() - 8u);
        rehash_wire(w);
        // padded_dim + payload inconsistency; header checked first.
        expect_fail(w, static_cast<uint32_t>(AstrStatus::MalformedHeader), "dim-payload");
    }

    // Payload size mismatch with valid hashes.
    {
        std::vector<uint8_t> w = wire;
        const uint64_t pb = rd_u64(w, 32);
        CHECK(pb >= 8u);
        wr_u64(w, 32, pb - 4u);
        w.resize(w.size() - 4u);
        rehash_wire(w);
        expect_fail(w, static_cast<uint32_t>(AstrStatus::PayloadSizeMismatch),
                    "payload-size-mismatch");
    }

    // Forged non-finite factor triggers decode non-finite guard.
    {
        std::vector<uint8_t> w = wire;
        CHECK(rd_u64(w, 32) >= 4u);
        wr_u32(w, kAstrHeaderBytes, 0x7FC00000u); // quiet NaN
        rehash_wire(w);
        expect_fail(w, static_cast<uint32_t>(AstrStatus::DecodeNonFinite), "nan-factor");
    }

    // Forged out-of-range residual code triggers malformed payload guard.
    {
        reseed(909);
        const std::vector<float> R = make_structured(tokens, dim);
        AstrConfig fcfg;
        fcfg.max_rel_error = 0.5;
        fcfg.max_rank = 0;
        fcfg.min_rank = 0;
        fcfg.block_sizes = { 8u };
        fcfg.bit_ladder = { 2u };
        fcfg.lossless_fallback = false;
        std::vector<uint8_t> fw;
        AstrStats fst;
        const int32_t frc = astr_kv_compress(R.data(), tokens, dim, nullptr, fcfg, fw, &fst);
        CHECK_MSG(frc == 0, std::string("2-bit residual fixture encode: ") +
                                astr_status_reason(frc));
        if (frc == 0) {
            CHECK(fst.bits_used == 2u);
            CHECK(fst.rank_used == 0u);
            std::vector<uint8_t> bad = fw;
            // Payload: per row/chunk scale f32 then one code byte (8 * 2 bits).
            const size_t first_code_offset = kAstrHeaderBytes + 4u;
            CHECK(bad.size() > first_code_offset);
            bad[first_code_offset] |= 0x03u; // low 2-bit code = 3 > 2*qmax = 2
            rehash_wire(bad);
            expect_fail(bad, static_cast<uint32_t>(AstrStatus::MalformedPayload), "code-range");
        }
    }
}

void test_determinism_receipts_and_salience() {
    std::printf("[SECTION] determinism_receipts_salience\n");
    reseed(1010);
    const uint32_t tokens = 32, dim = 32;
    const std::vector<float> A = make_structured(tokens, dim);
    AstrConfig cfg;
    cfg.max_rel_error = 0.06;
    cfg.max_rank = 8;

    std::vector<uint8_t> w1, w2;
    AstrStats s1, s2;
    CHECK(astr_kv_compress(A.data(), tokens, dim, nullptr, cfg, w1, &s1) == 0);
    CHECK(astr_kv_compress(A.data(), tokens, dim, nullptr, cfg, w2, &s2) == 0);
    CHECK(w1 == w2);
    CHECK(s1.rank_used == s2.rank_used);
    CHECK(s1.block_size == s2.block_size);
    CHECK(s1.bits_used == s2.bits_used);
    CHECK(s1.candidates_evaluated == s2.candidates_evaluated);
    CHECK(s1.rel_frobenius_error == s2.rel_frobenius_error);
    CHECK(w1.size() == s1.wire_bytes);

    std::vector<float> o1, o2;
    CHECK(astr_kv_decompress(w1.data(), w1.size(), o1) == 0);
    CHECK(astr_kv_decompress(w2.data(), w2.size(), o2) == 0);
    CHECK(bit_identical(o1, o2));

    const AstrReceipt r1 = astr_make_receipt(w1);
    const AstrReceipt r2 = astr_make_receipt(w1);
    CHECK(r1.status == AstrStatus::Ok);
    CHECK(r1.reason == "OK");
    CHECK(r1.wire_sha256_hex == astr_sha256_hex(w1.data(), w1.size()));
    CHECK(r1.wire_sha256_hex.size() == 64u);
    CHECK(r1.checksum == rd_u64(w1, 48));
    CHECK(r1.wire_bytes == w1.size());
    CHECK(r1.payload_bytes == w1.size() - kAstrHeaderBytes);
    CHECK(r1.tokens == tokens && r1.dim == dim);
    CHECK(r1.rank == s1.rank_used && r1.bits == s1.bits_used);
    CHECK(r1.block_size == s1.block_size);
    CHECK(!r1.lossless);
    CHECK(!r1.weighted);
    const std::string line1 = astr_receipt_line(r1);
    const std::string line2 = astr_receipt_line(r2);
    CHECK(line1 == line2);
    CHECK(line1.rfind("ASTR|status=OK|sha256=", 0) == 0);
    CHECK(line1.find("|rank=") != std::string::npos);
    CHECK(line1.find("|lossless=0|weighted=0|") != std::string::npos);

    std::vector<uint8_t> trunc(w1.begin(), w1.begin() + 20);
    const AstrReceipt rf = astr_make_receipt(trunc);
    CHECK(rf.status == AstrStatus::TruncatedWire);
    CHECK(rf.reason == "RED:truncated-wire");
    CHECK(astr_receipt_line(rf).find("status=RED:truncated-wire") != std::string::npos);

    // Salience weighting: two disjoint rank-1 row/column communities.
    // Unweighted low-rank prefers the larger non-salient energy; weighted
    // low-rank prefers the small but heavily weighted salient community.
    const uint32_t st = 32, sd = 16;
    std::vector<float> S(static_cast<size_t>(st) * sd, 0.0f);
    for (uint32_t i = 0; i < st; ++i) {
        if (i < 8u) {
            const float fi = 1.0f + 0.1f * static_cast<float>(i);
            for (uint32_t j = 0; j < 8u; ++j) {
                S[i * sd + j] = fi * 1.0f;
            }
        } else {
            for (uint32_t j = 8u; j < sd; ++j) {
                S[i * sd + j] = 2.0f;
            }
        }
    }
    std::vector<float> weights(st, 1.0f);
    for (uint32_t i = 0; i < 8u; ++i) weights[i] = 1000.0f;

    AstrConfig wcfg;
    wcfg.max_rel_error = 0.5;
    wcfg.max_rank = 1;
    wcfg.min_rank = 0;
    wcfg.block_sizes = { 8u };
    wcfg.bit_ladder = { 0u };
    wcfg.lossless_fallback = false;
    std::vector<uint8_t> ww, uw;
    AstrStats wst, ust;
    const int32_t wrc = astr_kv_compress(S.data(), st, sd, weights.data(), wcfg, ww, &wst);
    const int32_t urc = astr_kv_compress(S.data(), st, sd, nullptr, wcfg, uw, &ust);
    CHECK_MSG(wrc == 0, std::string("weighted salience encode: ") + astr_status_reason(wrc));
    CHECK_MSG(urc == 0, std::string("uniform salience encode: ") + astr_status_reason(urc));
    if (wrc == 0 && urc == 0) {
        CHECK(wst.weighted);
        CHECK(wst.bound_ok);
        CHECK(wst.rel_frobenius_error <= wcfg.max_rel_error);
        CHECK(wst.rank_used == 1u);
        CHECK(wst.bits_used == 0u);
        CHECK(!ust.weighted);
        CHECK(ust.bound_ok);
        CHECK(ust.rank_used == 1u);
        std::vector<float> wo, uo;
        AstrStats wdst, udst;
        CHECK(astr_kv_decompress(ww.data(), ww.size(), wo, nullptr, nullptr, &wdst) == 0);
        CHECK(astr_kv_decompress(uw.data(), uw.size(), uo, nullptr, nullptr, &udst) == 0);
        CHECK(wdst.weighted);
        CHECK(!udst.weighted);
        const double w_err_measured = weighted_rel_frob(S, wo, st, sd, weights);
        const double u_err_measured = weighted_rel_frob(S, uo, st, sd, weights);
        CHECK(std::fabs(w_err_measured - wst.rel_frobenius_error) < 1e-5);
        CHECK(w_err_measured <= wcfg.max_rel_error);
        CHECK_MSG(w_err_measured < u_err_measured * 0.5,
                  "salience-weighted encode should strongly reduce weighted error");
        std::printf("  salience weighted_err=%.6f uniform_encoded_weighted_err=%.6f "
                    "(wire weighted=%llu uniform=%llu)\n",
                    w_err_measured, u_err_measured,
                    static_cast<unsigned long long>(ww.size()),
                    static_cast<unsigned long long>(uw.size()));
    }

    // Determinism with weights too.
    std::vector<uint8_t> ww2;
    AstrStats wst2;
    CHECK(astr_kv_compress(S.data(), st, sd, weights.data(), wcfg, ww2, &wst2) == 0);
    CHECK(ww == ww2);
    CHECK(wst.rel_frobenius_error == wst2.rel_frobenius_error);
}

void test_kernel_dispatch_and_avx_parity() {
    using namespace cyber_llama::spectral_kernels;
    std::printf("[SECTION] kernel_dispatch_and_avx_parity\n");
    const bool avx = cpu_supports_avx2() && cpu_supports_fma() &&
                     avx2_kernel_compiled();
    reseed(4242);

    const uint32_t tokens = 32, dim = 32;
    const std::vector<float> A = make_structured(tokens, dim);
    AstrConfig cfg;
    cfg.max_rel_error = 0.06;
    cfg.max_rank = 8;

    std::vector<uint8_t> ws, wa, wauto;
    AstrStats ss, sa, sauto;
    const int32_t rcs = astr_kv_compress_with_kernel(
        A.data(), tokens, dim, nullptr, cfg, Kernel::Scalar, ws, &ss);
    const int32_t rca = astr_kv_compress_with_kernel(
        A.data(), tokens, dim, nullptr, cfg, Kernel::Avx2, wa, &sa);
    const int32_t rct = astr_kv_compress(
        A.data(), tokens, dim, nullptr, cfg, wauto, &sauto);
    CHECK_MSG(rcs == 0, std::string("scalar compress: ") + astr_status_reason(rcs));
    CHECK_MSG(rca == 0, std::string("avx2 compress: ") + astr_status_reason(rca));
    CHECK_MSG(rct == 0, std::string("auto compress: ") + astr_status_reason(rct));
    if (rcs == 0 && rca == 0 && rct == 0) {
        CHECK(ws == wa);
        CHECK(wauto == (avx ? wa : ws));
        CHECK(ss.padded_dim == sa.padded_dim);
        CHECK(ss.rank_used == sa.rank_used);
        CHECK(ss.block_size == sa.block_size);
        CHECK(ss.bits_used == sa.bits_used);
        CHECK(ss.lossless == sa.lossless);
        CHECK(ss.spectral_used == sa.spectral_used);
        CHECK(ss.weighted == sa.weighted);
        CHECK(ss.candidates_evaluated == sa.candidates_evaluated);
        CHECK(ss.wire_bytes == sa.wire_bytes);
        CHECK(ss.payload_bytes == sa.payload_bytes);
        CHECK(ss.rel_frobenius_error == sa.rel_frobenius_error);
        CHECK(ss.unweighted_rel_frobenius_error == sa.unweighted_rel_frobenius_error);
        CHECK(ss.compression_ratio == sa.compression_ratio);
        CHECK(sauto.wire_bytes == ss.wire_bytes);
        CHECK(!ss.lossless && ss.spectral_used && ss.block_size != 0);

        const AstrReceipt rs = astr_make_receipt(ws);
        const AstrReceipt ra = astr_make_receipt(wa);
        CHECK(rs.status == AstrStatus::Ok && ra.status == AstrStatus::Ok);
        CHECK(rs.wire_sha256_hex == ra.wire_sha256_hex);
        CHECK(rs.checksum == ra.checksum);
        CHECK(astr_receipt_line(rs) == astr_receipt_line(ra));

        std::vector<float> os, oa, os_from_a, oa_from_s;
        AstrStats ds, da, dsa, das;
        uint32_t ot = 0, od = 0;
        CHECK(astr_kv_decompress_with_kernel(
                  ws.data(), ws.size(), Kernel::Scalar, os, &ot, &od, &ds) == 0);
        CHECK(ot == tokens && od == dim);
        uint32_t ot2 = 0, od2 = 0;
        CHECK(astr_kv_decompress_with_kernel(
                  ws.data(), ws.size(), Kernel::Avx2, oa, &ot2, &od2, &da) == 0);
        CHECK(ot2 == tokens && od2 == dim);
        CHECK(astr_kv_decompress_with_kernel(
                  wa.data(), wa.size(), Kernel::Scalar, os_from_a) == 0);
        CHECK(astr_kv_decompress_with_kernel(
                  wa.data(), wa.size(), Kernel::Avx2, oa_from_s) == 0);
        CHECK(os.size() == static_cast<size_t>(tokens) * dim);
        CHECK(bit_identical(os, oa));
        CHECK(bit_identical(os, os_from_a));
        CHECK(bit_identical(oa, oa_from_s));
        CHECK(ds.tokens == tokens && ds.dim == dim && da.tokens == tokens);
        CHECK(ds.wire_bytes == ws.size() && da.wire_bytes == ws.size());
        CHECK(!ds.error_measured && !da.error_measured);
        CHECK(astr_make_receipt(wauto).status == AstrStatus::Ok);

        // Dispatch counters: scalar path reaches only the scalar kernel.
        spectral_dispatch_counters_reset();
        std::vector<uint8_t> wc;
        AstrStats sc;
        CHECK(astr_kv_compress_with_kernel(
                  A.data(), tokens, dim, nullptr, cfg, Kernel::Scalar, wc, &sc) == 0);
        DispatchStats cs = spectral_dispatch_counters();
        CHECK(wc == ws);
        CHECK(cs.calls > 0);
        CHECK(cs.scalar_calls == cs.calls);
        CHECK(cs.avx2_calls == 0 && cs.fallback_calls == 0 && cs.rejected == 0);

        // Decode calls the transform once per (token, column chunk).
        spectral_dispatch_counters_reset();
        std::vector<float> odump;
        CHECK(astr_kv_decompress_with_kernel(
                  wc.data(), wc.size(), Kernel::Scalar, odump) == 0);
        cs = spectral_dispatch_counters();
        const uint64_t expected_decode_calls =
            static_cast<uint64_t>(tokens) *
            (static_cast<uint64_t>(sc.padded_dim) / sc.block_size);
        CHECK(expected_decode_calls > 0);
        CHECK(cs.calls == expected_decode_calls);
        CHECK(cs.scalar_calls == expected_decode_calls);
        CHECK(cs.avx2_calls == 0 && cs.fallback_calls == 0 && cs.rejected == 0);

        // Explicit AVX2 decode (or scalar fallback on a non-AVX2 host).
        spectral_dispatch_counters_reset();
        CHECK(astr_kv_decompress_with_kernel(
                  wc.data(), wc.size(), Kernel::Avx2, odump) == 0);
        cs = spectral_dispatch_counters();
        CHECK(cs.calls == expected_decode_calls);
        CHECK(cs.avx2_calls == (avx ? expected_decode_calls : 0u));
        CHECK(cs.scalar_calls == (avx ? 0u : expected_decode_calls));
        CHECK(cs.fallback_calls == (avx ? 0u : expected_decode_calls));

        // Default entry point uses Auto dispatch through the same kernels.
        spectral_dispatch_counters_reset();
        std::vector<uint8_t> wd;
        CHECK(astr_kv_compress(
                  A.data(), tokens, dim, nullptr, cfg, wd, &sauto) == 0);
        cs = spectral_dispatch_counters();
        CHECK(wd == (avx ? wa : ws));
        CHECK(cs.calls > 0);
        CHECK(cs.avx2_calls == (avx ? cs.calls : 0u));
        CHECK(cs.scalar_calls == (avx ? 0u : cs.calls));
        CHECK(cs.fallback_calls == 0 && cs.rejected == 0);

        // Tamper / wire guards are kernel-independent.
        struct Tamper { std::vector<uint8_t> wire; AstrStatus want; };
        std::vector<Tamper> tampers;
        {
            std::vector<uint8_t> t = ws;
            t.back() ^= 0x01u;
            tampers.push_back({t, AstrStatus::ChecksumMismatch});
        }
        tampers.push_back({
            std::vector<uint8_t>(ws.begin(), ws.end() - 1),
            AstrStatus::TruncatedWire});
        {
            std::vector<uint8_t> t = ws;
            t[0] = 'X';
            tampers.push_back({t, AstrStatus::BadMagic});
        }
        {
            std::vector<uint8_t> t = ws;
            t[64] ^= 0x01u; // SHA field (not covered by FNV checksum)
            tampers.push_back({t, AstrStatus::ShaMismatch});
        }
        {
            std::vector<uint8_t> t = ws;
            t.push_back(0xABu);
            tampers.push_back({t, AstrStatus::PayloadSizeMismatch});
        }
        for (const Tamper & tp : tampers) {
            std::vector<float> o1, o2;
            const int32_t rc1 = astr_kv_decompress_with_kernel(
                tp.wire.data(), tp.wire.size(), Kernel::Scalar, o1);
            const int32_t rc2 = astr_kv_decompress_with_kernel(
                tp.wire.data(), tp.wire.size(), Kernel::Avx2, o2);
            CHECK(rc1 == static_cast<int32_t>(tp.want));
            CHECK(rc2 == static_cast<int32_t>(tp.want));
            CHECK(o1.empty() && o2.empty());
        }
    }

    // Ragged dim / padded blocks scalar-vs-AVX parity.
    {
        const uint32_t rt = 24, rd = 20;
        const std::vector<float> R = make_structured(rt, rd);
        AstrConfig rcfg;
        rcfg.max_rel_error = 0.4;
        rcfg.max_rank = 4;
        rcfg.block_sizes = { 8u, 16u, 32u };
        std::vector<uint8_t> rws, rwa;
        AstrStats rss, rsa;
        CHECK(astr_kv_compress_with_kernel(
                  R.data(), rt, rd, nullptr, rcfg, Kernel::Scalar, rws, &rss) == 0);
        CHECK(astr_kv_compress_with_kernel(
                  R.data(), rt, rd, nullptr, rcfg, Kernel::Avx2, rwa, &rsa) == 0);
        CHECK(rws == rwa);
        CHECK(!rss.lossless);
        CHECK(rss.padded_dim > rd);
        std::vector<float> ros, roa;
        CHECK(astr_kv_decompress_with_kernel(
                  rws.data(), rws.size(), Kernel::Scalar, ros) == 0);
        CHECK(astr_kv_decompress_with_kernel(
                  rwa.data(), rwa.size(), Kernel::Avx2, roa) == 0);
        CHECK(ros.size() == static_cast<size_t>(rt) * rd);
        CHECK(bit_identical(ros, roa));
    }

    // Weighted salience path low-rank (bits=0) parity too.
    {
        const uint32_t st = 32, sd = 16;
        std::vector<float> S(static_cast<size_t>(st) * sd, 0.0f);
        for (uint32_t i = 0; i < st; ++i) {
            if (i < 8u) {
                const float fi = 1.0f + 0.1f * static_cast<float>(i);
                for (uint32_t j = 0; j < 8u; ++j) S[i * sd + j] = fi;
            } else {
                for (uint32_t j = 8u; j < sd; ++j) S[i * sd + j] = 2.0f;
            }
        }
        std::vector<float> weights(st, 1.0f);
        for (uint32_t i = 0; i < 8u; ++i) weights[i] = 1000.0f;
        AstrConfig wcfg;
        wcfg.max_rel_error = 0.5;
        wcfg.max_rank = 1;
        wcfg.min_rank = 0;
        wcfg.block_sizes = { 8u };
        wcfg.bit_ladder = { 0u };
        wcfg.lossless_fallback = false;
        std::vector<uint8_t> wws, wwa;
        AstrStats wss, wsa;
        CHECK(astr_kv_compress_with_kernel(
                  S.data(), st, sd, weights.data(), wcfg, Kernel::Scalar,
                  wws, &wss) == 0);
        CHECK(astr_kv_compress_with_kernel(
                  S.data(), st, sd, weights.data(), wcfg, Kernel::Avx2,
                  wwa, &wsa) == 0);
        CHECK(wws == wwa);
        CHECK(wss.weighted && wsa.weighted);
        CHECK(wss.rel_frobenius_error == wsa.rel_frobenius_error);
        CHECK(wss.rank_used == wsa.rank_used);
        std::vector<float> wos, woa;
        CHECK(astr_kv_decompress_with_kernel(
                  wws.data(), wws.size(), Kernel::Scalar, wos) == 0);
        CHECK(astr_kv_decompress_with_kernel(
                  wwa.data(), wwa.size(), Kernel::Avx2, woa) == 0);
        CHECK(bit_identical(wos, woa));
    }
}

void test_kernel_perf_sanity() {
    using namespace cyber_llama::spectral_kernels;
    std::printf("[SECTION] kernel_perf_sanity\n");
    reseed(4343);
    const uint32_t tokens = 32, dim = 32;
    const std::vector<float> A = make_structured(tokens, dim);
    AstrConfig cfg;
    cfg.max_rel_error = 0.06;
    cfg.max_rank = 8;
    const int comp_iters = 4;
    const int dec_iters = 50;

    auto bench_compress = [&](Kernel k) {
        std::vector<uint8_t> w;
        AstrStats st;
        CHECK(astr_kv_compress_with_kernel(
                  A.data(), tokens, dim, nullptr, cfg, k, w, &st) == 0);
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < comp_iters; ++i) {
            CHECK(astr_kv_compress_with_kernel(
                      A.data(), tokens, dim, nullptr, cfg, k, w, &st) == 0);
        }
        const auto t1 = std::chrono::steady_clock::now();
        return std::chrono::duration<double>(t1 - t0).count() / comp_iters;
    };
    auto bench_decompress = [&](Kernel k, const std::vector<uint8_t> & w) {
        std::vector<float> out;
        CHECK(astr_kv_decompress_with_kernel(
                  w.data(), w.size(), k, out) == 0);
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < dec_iters; ++i) {
            CHECK(astr_kv_decompress_with_kernel(
                      w.data(), w.size(), k, out) == 0);
        }
        const auto t1 = std::chrono::steady_clock::now();
        return std::chrono::duration<double>(t1 - t0).count() / dec_iters;
    };

    std::vector<uint8_t> wire;
    AstrStats st;
    CHECK(astr_kv_compress_with_kernel(
              A.data(), tokens, dim, nullptr, cfg, Kernel::Scalar, wire, &st) == 0);
    const double tc_s = bench_compress(Kernel::Scalar);
    const double td_s = bench_decompress(Kernel::Scalar, wire);
    std::printf("  perf astr compress 32x32 scalar: %.3f ms/call, decompress: %.4f ms/call\n",
                tc_s * 1e3, td_s * 1e3);
    CHECK(tc_s < 1.0);
    CHECK(td_s < 0.5);
    if (cpu_supports_avx2() && cpu_supports_fma() && avx2_kernel_compiled()) {
        const double tc_a = bench_compress(Kernel::Avx2);
        const double td_a = bench_decompress(Kernel::Avx2, wire);
        std::printf("  perf astr compress 32x32 avx2:   %.3f ms/call, decompress: %.4f ms/call\n",
                    tc_a * 1e3, td_a * 1e3);
        CHECK(tc_a < 1.0);
        CHECK(td_a < 0.5);
        CHECK(tc_a <= tc_s * 8.0 + 0.02);
        CHECK(td_a <= td_s * 8.0 + 0.02);
    }
}

} // namespace

int main() {
    std::printf("ASTR-KV tests: SYNTHETIC fixtures only; classical CPU; no quantum claim\n");
    test_status_hashes_config();
    test_structured_roundtrip_and_guards();
    test_ratio_and_error_sweeps();
    test_hybrid_beats_baselines_and_honest_negative();
    test_lossless_fallback_and_outliers();
    test_wire_guards_and_tamper();
    test_determinism_receipts_and_salience();
    test_kernel_dispatch_and_avx_parity();
    test_kernel_perf_sanity();
    std::printf("SUMMARY passed=%d failed=%d\n", g_tr.passed, g_tr.failed);
    return g_tr.failed == 0 ? 0 : 1;
}
