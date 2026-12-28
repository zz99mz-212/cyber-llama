// Clean-room classical cross-head / cross-layer KV basis-sharing prototype.
//
// Deterministic CPU numerical code only: no quantum algorithm, no external
// dependency beyond the C++17 standard library, no llama/ggml dependency.

#include "cyber_llama/kv_head_sharing.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>
#include <utility>

namespace cyber_llama {
namespace kvshare {
namespace {

// -----------------------------------------------------------------------------
// Little-endian helpers
// -----------------------------------------------------------------------------

void put_u16_at(uint8_t * p, uint16_t v) {
    p[0] = static_cast<uint8_t>(v & 0xFFu);
    p[1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
}

void put_u32_at(uint8_t * p, uint32_t v) {
    p[0] = static_cast<uint8_t>(v & 0xFFu);
    p[1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
    p[2] = static_cast<uint8_t>((v >> 16) & 0xFFu);
    p[3] = static_cast<uint8_t>((v >> 24) & 0xFFu);
}

void put_u64_at(uint8_t * p, uint64_t v) {
    for (int i = 0; i < 8; ++i) {
        p[i] = static_cast<uint8_t>((v >> (8 * i)) & 0xFFu);
    }
}

uint16_t get_u16_at(const uint8_t * p) {
    return static_cast<uint16_t>(static_cast<uint16_t>(p[0]) |
                                 (static_cast<uint16_t>(p[1]) << 8));
}

uint32_t get_u32_at(const uint8_t * p) {
    return static_cast<uint32_t>(p[0]) |
           (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) |
           (static_cast<uint32_t>(p[3]) << 24);
}

uint64_t get_u64_at(const uint8_t * p) {
    uint64_t v = 0;
    for (int i = 0; i < 8; ++i) {
        v |= static_cast<uint64_t>(p[i]) << (8 * i);
    }
    return v;
}

uint32_t float_to_bits(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, sizeof(u));
    return u;
}

float bits_to_float(uint32_t u) {
    float x = 0.0f;
    std::memcpy(&x, &u, sizeof(x));
    return x;
}

void append_u8(std::vector<uint8_t> & v, uint8_t x) {
    v.push_back(x);
}

void append_u16(std::vector<uint8_t> & v, uint16_t x) {
    uint8_t b[2];
    put_u16_at(b, x);
    v.insert(v.end(), b, b + 2);
}

void append_u32(std::vector<uint8_t> & v, uint32_t x) {
    uint8_t b[4];
    put_u32_at(b, x);
    v.insert(v.end(), b, b + 4);
}

void append_f32(std::vector<uint8_t> & v, float x) {
    append_u32(v, float_to_bits(x));
}

bool take_u8(const uint8_t *& p, const uint8_t * end, uint8_t & out) {
    if (p >= end) return false;
    out = *p++;
    return true;
}

bool take_u16(const uint8_t *& p, const uint8_t * end, uint16_t & out) {
    if (static_cast<size_t>(end - p) < 2) return false;
    out = get_u16_at(p);
    p += 2;
    return true;
}

bool take_u32(const uint8_t *& p, const uint8_t * end, uint32_t & out) {
    if (static_cast<size_t>(end - p) < 4) return false;
    out = get_u32_at(p);
    p += 4;
    return true;
}

bool take_f32_vec(const uint8_t *& p, const uint8_t * end, uint64_t count,
                  std::vector<float> & out, KvShareStatus & status) {
    if (count > static_cast<uint64_t>((end - p) / 4)) {
        status = KvShareStatus::MalformedPayload;
        return false;
    }
    out.resize(static_cast<size_t>(count));
    for (uint64_t i = 0; i < count; ++i) {
        const float x = bits_to_float(get_u32_at(p));
        p += 4;
        if (!std::isfinite(x)) {
            status = KvShareStatus::NonFiniteDecoded;
            return false;
        }
        out[static_cast<size_t>(i)] = x;
    }
    status = KvShareStatus::Ok;
    return true;
}

// -----------------------------------------------------------------------------
// Self-contained SHA-256 (FIPS 180-4) and FNV-1a 64
// -----------------------------------------------------------------------------

struct Sha256Ctx {
    uint32_t state[8] = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u,
    };
    uint64_t total_bytes = 0;
    uint8_t  block[64] = {};
    size_t   block_len = 0;
};

uint32_t rotr32(uint32_t x, uint32_t n) {
    return (x >> n) | (x << (32u - n));
}

void sha256_compress(Sha256Ctx & ctx, const uint8_t block[64]) {
    static const uint32_t k[64] = {
        0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u,
        0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
        0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u,
        0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
        0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu,
        0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
        0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u,
        0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
        0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u,
        0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
        0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u,
        0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
        0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u,
        0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
        0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
        0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u,
    };

    uint32_t w[64];
    for (int i = 0; i < 16; ++i) {
        w[i] = (static_cast<uint32_t>(block[i * 4]) << 24) |
               (static_cast<uint32_t>(block[i * 4 + 1]) << 16) |
               (static_cast<uint32_t>(block[i * 4 + 2]) << 8) |
               static_cast<uint32_t>(block[i * 4 + 3]);
    }
    for (int i = 16; i < 64; ++i) {
        const uint32_t s0 = rotr32(w[i - 15], 7) ^ rotr32(w[i - 15], 18) ^ (w[i - 15] >> 3);
        const uint32_t s1 = rotr32(w[i - 2], 17) ^ rotr32(w[i - 2], 19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }

    uint32_t a = ctx.state[0];
    uint32_t b = ctx.state[1];
    uint32_t c = ctx.state[2];
    uint32_t d = ctx.state[3];
    uint32_t e = ctx.state[4];
    uint32_t f = ctx.state[5];
    uint32_t g = ctx.state[6];
    uint32_t h = ctx.state[7];

    for (int i = 0; i < 64; ++i) {
        const uint32_t S1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
        const uint32_t ch = (e & f) ^ ((~e) & g);
        const uint32_t temp1 = h + S1 + ch + k[i] + w[i];
        const uint32_t S0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
        const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        const uint32_t temp2 = S0 + maj;

        h = g;
        g = f;
        f = e;
        e = d + temp1;
        d = c;
        c = b;
        b = a;
        a = temp1 + temp2;
    }

    ctx.state[0] += a;
    ctx.state[1] += b;
    ctx.state[2] += c;
    ctx.state[3] += d;
    ctx.state[4] += e;
    ctx.state[5] += f;
    ctx.state[6] += g;
    ctx.state[7] += h;
}

void sha256_update(Sha256Ctx & ctx, const uint8_t * data, size_t len) {
    if (len == 0) return;
    ctx.total_bytes += static_cast<uint64_t>(len);
    size_t off = 0;
    if (ctx.block_len > 0) {
        const size_t need = 64 - ctx.block_len;
        const size_t take = (len < need) ? len : need;
        std::memcpy(ctx.block + ctx.block_len, data, take);
        ctx.block_len += take;
        off += take;
        if (ctx.block_len == 64) {
            sha256_compress(ctx, ctx.block);
            ctx.block_len = 0;
        }
    }
    while (len - off >= 64) {
        sha256_compress(ctx, data + off);
        off += 64;
    }
    if (off < len) {
        const size_t rem = len - off;
        std::memcpy(ctx.block, data + off, rem);
        ctx.block_len = rem;
    }
}

void sha256_final(Sha256Ctx & ctx, uint8_t out[32]) {
    const uint64_t bit_len = ctx.total_bytes * 8u;
    const uint8_t one = 0x80u;
    sha256_update(ctx, &one, 1);
    const uint8_t zero = 0x00u;
    while (ctx.block_len != 56) {
        sha256_update(ctx, &zero, 1);
    }
    uint8_t len_be[8];
    for (int i = 0; i < 8; ++i) {
        len_be[i] = static_cast<uint8_t>((bit_len >> (56 - 8 * i)) & 0xFFu);
    }
    sha256_update(ctx, len_be, 8);

    for (int i = 0; i < 8; ++i) {
        out[i * 4] = static_cast<uint8_t>((ctx.state[i] >> 24) & 0xFFu);
        out[i * 4 + 1] = static_cast<uint8_t>((ctx.state[i] >> 16) & 0xFFu);
        out[i * 4 + 2] = static_cast<uint8_t>((ctx.state[i] >> 8) & 0xFFu);
        out[i * 4 + 3] = static_cast<uint8_t>(ctx.state[i] & 0xFFu);
    }
}

void kvshare_sha256(const uint8_t * data, size_t len, uint8_t out[32]) {
    Sha256Ctx ctx;
    sha256_update(ctx, data, len);
    sha256_final(ctx, out);
}

constexpr uint64_t kFnvOffset = 14695981039346656037ULL;
constexpr uint64_t kFnvPrime  = 1099511628211ULL;

uint64_t fnv1a_update(uint64_t h, const uint8_t * data, size_t len) {
    for (size_t i = 0; i < len; ++i) {
        h ^= static_cast<uint64_t>(data[i]);
        h *= kFnvPrime;
    }
    return h;
}

// -----------------------------------------------------------------------------
// Deterministic symmetric Jacobi eigensolver (descending eigenvalues)
// -----------------------------------------------------------------------------

void jacobi_symmetric(std::vector<double> A, int n,
                      std::vector<double> & evals,
                      std::vector<double> & evecs) {
    evals.assign(static_cast<size_t>(n), 0.0);
    evecs.assign(static_cast<size_t>(n) * static_cast<size_t>(n), 0.0);
    for (int i = 0; i < n; ++i) {
        evecs[static_cast<size_t>(i) * n + i] = 1.0;
    }
    if (n == 1) {
        evals[0] = A[0];
        return;
    }

    const int max_sweeps = 80;
    for (int sweep = 0; sweep < max_sweeps; ++sweep) {
        double off_sq = 0.0;
        double diag_sum = 0.0;
        for (int i = 0; i < n; ++i) {
            diag_sum += std::fabs(A[static_cast<size_t>(i) * n + i]);
            for (int j = i + 1; j < n; ++j) {
                const double x = A[static_cast<size_t>(i) * n + j];
                off_sq += x * x;
            }
        }
        if (off_sq <= 1e-28 * (1.0 + diag_sum * diag_sum)) break;

        for (int p = 0; p < n - 1; ++p) {
            for (int q = p + 1; q < n; ++q) {
                const double apq = A[static_cast<size_t>(p) * n + q];
                if (apq == 0.0) continue;
                const double app = A[static_cast<size_t>(p) * n + p];
                const double aqq = A[static_cast<size_t>(q) * n + q];
                const double phi = 0.5 * std::atan2(2.0 * apq, app - aqq);
                const double c = std::cos(phi);
                const double s = std::sin(phi);

                for (int k = 0; k < n; ++k) {
                    if (k == p || k == q) continue;
                    const double akp = A[static_cast<size_t>(k) * n + p];
                    const double akq = A[static_cast<size_t>(k) * n + q];
                    const double nkp = c * akp + s * akq;
                    const double nkq = -s * akp + c * akq;
                    A[static_cast<size_t>(k) * n + p] = nkp;
                    A[static_cast<size_t>(p) * n + k] = nkp;
                    A[static_cast<size_t>(k) * n + q] = nkq;
                    A[static_cast<size_t>(q) * n + k] = nkq;
                }
                A[static_cast<size_t>(p) * n + p] = c * c * app + 2.0 * c * s * apq + s * s * aqq;
                A[static_cast<size_t>(q) * n + q] = s * s * app - 2.0 * c * s * apq + c * c * aqq;
                A[static_cast<size_t>(p) * n + q] = 0.0;
                A[static_cast<size_t>(q) * n + p] = 0.0;

                for (int k = 0; k < n; ++k) {
                    const double vkp = evecs[static_cast<size_t>(k) * n + p];
                    const double vkq = evecs[static_cast<size_t>(k) * n + q];
                    evecs[static_cast<size_t>(k) * n + p] = c * vkp + s * vkq;
                    evecs[static_cast<size_t>(k) * n + q] = -s * vkp + c * vkq;
                }
            }
        }
    }

    for (int i = 0; i < n; ++i) {
        evals[static_cast<size_t>(i)] = A[static_cast<size_t>(i) * n + i];
    }

    std::vector<int> order(static_cast<size_t>(n));
    std::iota(order.begin(), order.end(), 0);
    const std::vector<double> & evals_ref = evals;
    std::sort(order.begin(), order.end(), [&evals_ref](int a, int b) {
        if (evals_ref[static_cast<size_t>(a)] != evals_ref[static_cast<size_t>(b)]) {
            return evals_ref[static_cast<size_t>(a)] > evals_ref[static_cast<size_t>(b)];
        }
        return a < b;
    });

    std::vector<double> sorted_evals(static_cast<size_t>(n));
    std::vector<double> sorted_evecs(static_cast<size_t>(n) * static_cast<size_t>(n));
    for (int new_col = 0; new_col < n; ++new_col) {
        const int old_col = order[static_cast<size_t>(new_col)];
        sorted_evals[static_cast<size_t>(new_col)] = evals[static_cast<size_t>(old_col)];
        for (int row = 0; row < n; ++row) {
            sorted_evecs[static_cast<size_t>(row) * n + new_col] =
                    evecs[static_cast<size_t>(row) * n + old_col];
        }
    }
    evals.swap(sorted_evals);
    evecs.swap(sorted_evecs);
}

// Deterministic left singular vectors (first `rank` columns) of a tokens x dim
// float matrix. Uses the smaller Gram matrix and orthonormalizes fallback
// directions for zero singular values.
bool top_left_vectors_single(const float * A, uint32_t T, uint32_t D, uint32_t rank,
                             std::vector<float> & U_out) {
    const uint32_t n = (T <= D) ? T : D;
    if (n == 0 || rank == 0 || rank > n) return false;

    std::vector<double> G(static_cast<size_t>(n) * n, 0.0);
    if (T <= D) {
        for (uint32_t i = 0; i < T; ++i) {
            for (uint32_t j = 0; j < T; ++j) {
                double sum = 0.0;
                const float * ri = A + static_cast<size_t>(i) * D;
                const float * rj = A + static_cast<size_t>(j) * D;
                for (uint32_t d = 0; d < D; ++d) {
                    sum += static_cast<double>(ri[d]) * static_cast<double>(rj[d]);
                }
                G[static_cast<size_t>(i) * n + j] = sum;
            }
        }
    } else {
        for (uint32_t i = 0; i < D; ++i) {
            for (uint32_t j = 0; j < D; ++j) {
                double sum = 0.0;
                for (uint32_t t = 0; t < T; ++t) {
                    sum += static_cast<double>(A[static_cast<size_t>(t) * D + i]) *
                           static_cast<double>(A[static_cast<size_t>(t) * D + j]);
                }
                G[static_cast<size_t>(i) * n + j] = sum;
            }
        }
    }

    std::vector<double> evals;
    std::vector<double> evecs;
    jacobi_symmetric(std::move(G), static_cast<int>(n), evals, evecs);

    std::vector<double> U(static_cast<size_t>(T) * rank, 0.0);
    if (T <= D) {
        for (uint32_t t = 0; t < T; ++t) {
            for (uint32_t k = 0; k < rank; ++k) {
                U[static_cast<size_t>(t) * rank + k] =
                        evecs[static_cast<size_t>(t) * n + k];
            }
        }
    } else {
        for (uint32_t k = 0; k < rank; ++k) {
            std::vector<double> col(static_cast<size_t>(T), 0.0);
            double norm_sq = 0.0;
            for (uint32_t t = 0; t < T; ++t) {
                double sum = 0.0;
                for (uint32_t j = 0; j < D; ++j) {
                    sum += static_cast<double>(A[static_cast<size_t>(t) * D + j]) *
                           evecs[static_cast<size_t>(j) * n + k];
                }
                col[t] = sum;
                norm_sq += sum * sum;
            }
            double norm = std::sqrt(norm_sq);
            if (!(norm > 1e-12) || !std::isfinite(norm)) {
                // Deterministic orthonormal completion for zero singular value.
                bool found = false;
                for (uint32_t cand = 0; cand < T && !found; ++cand) {
                    std::vector<double> tmp(static_cast<size_t>(T), 0.0);
                    tmp[cand] = 1.0;
                    for (uint32_t prev = 0; prev < k; ++prev) {
                        double dot = 0.0;
                        for (uint32_t t = 0; t < T; ++t) {
                            dot += tmp[t] * U[static_cast<size_t>(t) * rank + prev];
                        }
                        for (uint32_t t = 0; t < T; ++t) {
                            tmp[t] -= dot * U[static_cast<size_t>(t) * rank + prev];
                        }
                    }
                    double nn = 0.0;
                    for (uint32_t t = 0; t < T; ++t) nn += tmp[t] * tmp[t];
                    nn = std::sqrt(nn);
                    if (nn > 1e-6 && std::isfinite(nn)) {
                        for (uint32_t t = 0; t < T; ++t) {
                            U[static_cast<size_t>(t) * rank + k] = tmp[t] / nn;
                        }
                        found = true;
                    }
                }
                if (!found) return false;
            } else {
                for (uint32_t t = 0; t < T; ++t) {
                    U[static_cast<size_t>(t) * rank + k] = col[t] / norm;
                }
            }
        }
    }

    U_out.resize(static_cast<size_t>(T) * rank);
    for (size_t i = 0; i < U_out.size(); ++i) {
        const float v = static_cast<float>(U[i]);
        if (!std::isfinite(v)) return false;
        U_out[i] = v;
    }
    return true;
}

// -----------------------------------------------------------------------------
// Reconstruction, coefficients, error metrics
// -----------------------------------------------------------------------------

bool compute_coeffs(const float * U, uint32_t T, uint32_t rank,
                    const float * A, uint32_t D, std::vector<float> & V) {
    V.resize(static_cast<size_t>(rank) * D);
    for (uint32_t k = 0; k < rank; ++k) {
        for (uint32_t d = 0; d < D; ++d) {
            double sum = 0.0;
            for (uint32_t t = 0; t < T; ++t) {
                sum += static_cast<double>(U[static_cast<size_t>(t) * rank + k]) *
                       static_cast<double>(A[static_cast<size_t>(t) * D + d]);
            }
            const float v = static_cast<float>(sum);
            if (!std::isfinite(v)) return false;
            V[static_cast<size_t>(k) * D + d] = v;
        }
    }
    return true;
}

bool reconstruct_uv(const float * U, uint32_t T, uint32_t rank,
                    const float * V, uint32_t D, float * out) {
    for (uint32_t t = 0; t < T; ++t) {
        for (uint32_t d = 0; d < D; ++d) {
            double sum = 0.0;
            for (uint32_t k = 0; k < rank; ++k) {
                sum += static_cast<double>(U[static_cast<size_t>(t) * rank + k]) *
                       static_cast<double>(V[static_cast<size_t>(k) * D + d]);
            }
            const float val = static_cast<float>(sum);
            if (!std::isfinite(val)) return false;
            out[static_cast<size_t>(t) * D + d] = val;
        }
    }
    return true;
}

struct HeadError {
    double ref_sq = 0.0;
    double diff_sq = 0.0;
    double max_abs = 0.0;
    double attn_ref_sq = 0.0;
    double attn_diff_sq = 0.0;

    double rel_frob() const {
        if (ref_sq > 0.0) return std::sqrt(diff_sq / ref_sq);
        if (diff_sq > 0.0) return std::numeric_limits<double>::infinity();
        return 0.0;
    }

    double attn_rel() const {
        if (attn_ref_sq > 0.0) return std::sqrt(attn_diff_sq / attn_ref_sq);
        if (attn_diff_sq > 0.0) return std::numeric_limits<double>::infinity();
        return 0.0;
    }

    void add(const HeadError & o) {
        ref_sq += o.ref_sq;
        diff_sq += o.diff_sq;
        if (o.max_abs > max_abs) max_abs = o.max_abs;
        attn_ref_sq += o.attn_ref_sq;
        attn_diff_sq += o.attn_diff_sq;
    }
};

HeadError measure_head(const float * ref, const float * rec, uint32_t T, uint32_t D) {
    HeadError e;
    const size_t n = static_cast<size_t>(T) * D;
    bool bit_exact = true;
    for (size_t i = 0; i < n; ++i) {
        const double r = static_cast<double>(ref[i]);
        const double a = static_cast<double>(rec[i]);
        const double diff = r - a;
        if (diff != 0.0) bit_exact = false;
        e.ref_sq += r * r;
        e.diff_sq += diff * diff;
        const double ad = std::fabs(diff);
        if (ad > e.max_abs) e.max_abs = ad;
    }

    // A bit-exact reconstruction has exactly zero proxy error: the reference
    // and reconstructed dot products are computed from identical operands.
    // Evaluating the proxy anyway would only add rounding noise, because the
    // compiler may contract one accumulation with FMA and not the other, so
    // two algebraically identical sums can differ by one ulp. Return the exact
    // value instead of that artifact.
    if (bit_exact) return e;

    // Attention-logit proxy: pairwise dot-product logits (scaled by 1/sqrt(D))
    // for a deterministic sample of up to 16 query rows against every key row.
    const uint32_t Q = (T < 16u) ? T : 16u;
    const double inv_sqrt_d = 1.0 / std::sqrt(static_cast<double>(D));
    for (uint32_t qi = 0; qi < Q; ++qi) {
        const uint32_t t = static_cast<uint32_t>(
                (static_cast<uint64_t>(qi) * T) / Q);
        const float * rq = ref + static_cast<size_t>(t) * D;
        const float * aq = rec + static_cast<size_t>(t) * D;
        for (uint32_t s = 0; s < T; ++s) {
            const float * rk = ref + static_cast<size_t>(s) * D;
            const float * ak = rec + static_cast<size_t>(s) * D;
            double rd = 0.0;
            double ad = 0.0;
            for (uint32_t d = 0; d < D; ++d) {
                rd += static_cast<double>(rq[d]) * static_cast<double>(rk[d]);
                ad += static_cast<double>(aq[d]) * static_cast<double>(ak[d]);
            }
            rd *= inv_sqrt_d;
            ad *= inv_sqrt_d;
            const double diff = rd - ad;
            e.attn_ref_sq += rd * rd;
            e.attn_diff_sq += diff * diff;
        }
    }
    return e;
}

// -----------------------------------------------------------------------------
// Clustering
// -----------------------------------------------------------------------------

double subspace_similarity(const std::vector<float> & Ua,
                           const std::vector<float> & Ub,
                           uint32_t T, uint32_t rank, bool zero_a, bool zero_b) {
    if (zero_a || zero_b) return 0.0;
    double sum = 0.0;
    for (uint32_t a = 0; a < rank; ++a) {
        for (uint32_t b = 0; b < rank; ++b) {
            double dot = 0.0;
            for (uint32_t t = 0; t < T; ++t) {
                dot += static_cast<double>(Ua[static_cast<size_t>(t) * rank + a]) *
                       static_cast<double>(Ub[static_cast<size_t>(t) * rank + b]);
            }
            sum += dot * dot;
        }
    }
    double sim = sum / static_cast<double>(rank);
    if (sim < 0.0) sim = 0.0;
    if (sim > 1.0) sim = 1.0;
    return sim;
}

double cluster_pair_similarity(const std::vector<std::vector<double>> & sim,
                               const std::vector<uint32_t> & A,
                               const std::vector<uint32_t> & B) {
    double sum = 0.0;
    size_t count = 0;
    for (uint32_t i : A) {
        for (uint32_t j : B) {
            sum += sim[static_cast<size_t>(i)][static_cast<size_t>(j)];
            ++count;
        }
    }
    return count ? sum / static_cast<double>(count) : 0.0;
}

std::vector<std::vector<uint32_t>> agglomerative_cluster(
        const std::vector<std::vector<double>> & sim,
        uint32_t num_heads,
        const KvHeadSharingConfig & cfg) {
    std::vector<std::vector<uint32_t>> clusters;
    clusters.reserve(num_heads);
    for (uint32_t h = 0; h < num_heads; ++h) {
        clusters.push_back(std::vector<uint32_t>{h});
    }

    const uint32_t target = (cfg.num_clusters == 0)
            ? 1u
            : std::min(cfg.num_clusters, num_heads);

    while (clusters.size() > 1) {
        if (cfg.num_clusters > 0 && clusters.size() <= target) break;

        double best_sim = -2.0;
        size_t best_a = 0;
        size_t best_b = 0;
        for (size_t a = 0; a < clusters.size(); ++a) {
            for (size_t b = a + 1; b < clusters.size(); ++b) {
                const double s = cluster_pair_similarity(sim, clusters[a], clusters[b]);
                if (s > best_sim + 1e-12) {
                    best_sim = s;
                    best_a = a;
                    best_b = b;
                }
            }
        }
        if (cfg.num_clusters == 0 &&
            best_sim + 1e-12 < cfg.cluster_similarity_threshold) {
            break;
        }
        std::vector<uint32_t> merged = clusters[best_a];
        merged.insert(merged.end(), clusters[best_b].begin(), clusters[best_b].end());
        std::sort(merged.begin(), merged.end());
        clusters[best_a] = std::move(merged);
        clusters.erase(clusters.begin() + static_cast<std::ptrdiff_t>(best_b));
    }
    return clusters;
}

// -----------------------------------------------------------------------------
// Encoded internal representation / wire finalization
// -----------------------------------------------------------------------------

struct HeadFit {
    bool zero_energy = false;
    std::vector<float> U; // tokens x rank
    std::vector<float> V; // rank x dim
    double indep_error = 0.0;
};

KvShareStatus precompute_head_fits(const float * blocks, uint32_t H, uint32_t T,
                                   uint32_t D, uint32_t rank,
                                   std::vector<HeadFit> & fits) {
    fits.resize(H);
    std::vector<float> recon(static_cast<size_t>(T) * D);
    for (uint32_t h = 0; h < H; ++h) {
        const float * A = blocks + static_cast<size_t>(h) * T * D;
        double energy = 0.0;
        for (size_t i = 0; i < static_cast<size_t>(T) * D; ++i) {
            energy += static_cast<double>(A[i]) * static_cast<double>(A[i]);
        }
        fits[h].zero_energy = (energy <= 0.0);
        if (!top_left_vectors_single(A, T, D, rank, fits[h].U)) {
            return KvShareStatus::NonFiniteDecoded;
        }
        if (!compute_coeffs(fits[h].U.data(), T, rank, A, D, fits[h].V)) {
            return KvShareStatus::NonFiniteDecoded;
        }
        if (!reconstruct_uv(fits[h].U.data(), T, rank, fits[h].V.data(), D, recon.data())) {
            return KvShareStatus::NonFiniteDecoded;
        }
        fits[h].indep_error = measure_head(A, recon.data(), T, D).rel_frob();
    }
    return KvShareStatus::Ok;
}

struct EncodedHead {
    bool assigned = false;
    uint8_t mode = 0;
    uint32_t cluster_id = kKvShareNoCluster;
    uint32_t rank = 0;
    std::vector<float> U;   // independent only
    std::vector<float> V;   // shared or independent
    std::vector<float> raw; // raw only
};

struct EncodedCluster {
    uint32_t count = 0;
    uint32_t rank = 0;
    std::vector<float> U; // tokens x rank
    double measured_rel_error = 0.0;
    double budget = 0.0;
    bool budget_ok = false;
};

struct SharedFit {
    std::vector<float> U;
    std::vector<std::vector<float>> V;
    std::vector<double> rel_errors;
    double aggregate_error = 0.0;
};

KvShareStatus fit_shared_cluster(const float * blocks, uint32_t T, uint32_t D,
                                 const std::vector<uint32_t> & members,
                                 uint32_t rank, SharedFit & out) {
    std::vector<double> G(static_cast<size_t>(T) * T, 0.0);
    for (uint32_t h : members) {
        const float * A = blocks + static_cast<size_t>(h) * T * D;
        for (uint32_t i = 0; i < T; ++i) {
            const float * ri = A + static_cast<size_t>(i) * D;
            for (uint32_t j = i; j < T; ++j) {
                const float * rj = A + static_cast<size_t>(j) * D;
                double sum = 0.0;
                for (uint32_t d = 0; d < D; ++d) {
                    sum += static_cast<double>(ri[d]) * static_cast<double>(rj[d]);
                }
                G[static_cast<size_t>(i) * T + j] += sum;
                if (i != j) G[static_cast<size_t>(j) * T + i] += sum;
            }
        }
    }

    std::vector<double> evals;
    std::vector<double> evecs;
    jacobi_symmetric(std::move(G), static_cast<int>(T), evals, evecs);

    out.U.resize(static_cast<size_t>(T) * rank);
    for (uint32_t t = 0; t < T; ++t) {
        for (uint32_t k = 0; k < rank; ++k) {
            const float v = static_cast<float>(evecs[static_cast<size_t>(t) * T + k]);
            if (!std::isfinite(v)) return KvShareStatus::NonFiniteDecoded;
            out.U[static_cast<size_t>(t) * rank + k] = v;
        }
    }

    out.V.resize(members.size());
    out.rel_errors.resize(members.size());
    std::vector<float> recon(static_cast<size_t>(T) * D);
    double total_ref_sq = 0.0;
    double total_diff_sq = 0.0;

    for (size_t mi = 0; mi < members.size(); ++mi) {
        const uint32_t h = members[mi];
        const float * A = blocks + static_cast<size_t>(h) * T * D;
        if (!compute_coeffs(out.U.data(), T, rank, A, D, out.V[mi])) {
            return KvShareStatus::NonFiniteDecoded;
        }
        if (!reconstruct_uv(out.U.data(), T, rank, out.V[mi].data(), D, recon.data())) {
            return KvShareStatus::NonFiniteDecoded;
        }
        const HeadError e = measure_head(A, recon.data(), T, D);
        out.rel_errors[mi] = e.rel_frob();
        total_ref_sq += e.ref_sq;
        total_diff_sq += e.diff_sq;
    }

    if (total_ref_sq > 0.0) {
        out.aggregate_error = std::sqrt(total_diff_sq / total_ref_sq);
    } else {
        out.aggregate_error = (total_diff_sq > 0.0) ? 1.0 : 0.0;
    }
    return KvShareStatus::Ok;
}

KvShareStatus finalize_wire_and_stats(
        const float * blocks, uint32_t H, uint32_t T, uint32_t D,
        const KvHeadSharingConfig & cfg, uint32_t base_rank,
        const std::vector<EncodedCluster> & clusters,
        const std::vector<EncodedHead> & heads,
        uint32_t singleton_fallback_heads,
        uint32_t outlier_fallback_heads,
        std::vector<uint8_t> & out_wire,
        KvShareStats * stats) {
    out_wire.clear();
    if (stats) *stats = KvShareStats{};

    const uint64_t total_elems = static_cast<uint64_t>(H) * T * D;
    if (total_elems > kKvShareMaxElements) return KvShareStatus::SizeOverflow;

    for (uint32_t h = 0; h < H; ++h) {
        if (!heads[h].assigned) return KvShareStatus::MalformedPayload;
    }
    for (const EncodedCluster & c : clusters) {
        if (c.rank == 0 || c.count == 0) return KvShareStatus::MalformedPayload;
    }

    // Build payload first so we know wire size and can validate bounds before
    // committing any output.
    std::vector<uint8_t> payload;
    uint64_t shared_basis_bytes = 0;
    uint64_t coefficient_bytes = 0;

    for (const EncodedCluster & c : clusters) {
        append_u32(payload, c.count);
        append_u32(payload, c.rank);
        if (c.U.size() != static_cast<size_t>(T) * c.rank) {
            return KvShareStatus::MalformedPayload;
        }
        shared_basis_bytes += static_cast<uint64_t>(c.U.size()) * 4u;
        for (float v : c.U) {
            if (!std::isfinite(v)) return KvShareStatus::NonFiniteDecoded;
            append_f32(payload, v);
        }
    }

    uint8_t flags = 0;
    uint32_t shared_heads = 0;
    uint32_t independent_heads = 0;
    uint32_t raw_heads = 0;

    for (uint32_t h = 0; h < H; ++h) {
        const EncodedHead & eh = heads[h];
        if (eh.mode > static_cast<uint8_t>(KvShareMode::LosslessRaw)) {
            return KvShareStatus::MalformedPayload;
        }
        append_u8(payload, eh.mode);
        append_u8(payload, 0);
        append_u16(payload, 0);
        append_u32(payload, eh.cluster_id);
        append_u32(payload, eh.rank);

        if (eh.mode == static_cast<uint8_t>(KvShareMode::SharedBasis)) {
            flags |= 0x01u;
            ++shared_heads;
            if (eh.cluster_id >= clusters.size()) return KvShareStatus::MalformedPayload;
            if (eh.rank != clusters[eh.cluster_id].rank) return KvShareStatus::MalformedPayload;
            if (eh.V.size() != static_cast<size_t>(eh.rank) * D) return KvShareStatus::MalformedPayload;
            coefficient_bytes += static_cast<uint64_t>(eh.V.size()) * 4u;
            for (float v : eh.V) {
                if (!std::isfinite(v)) return KvShareStatus::NonFiniteDecoded;
                append_f32(payload, v);
            }
        } else if (eh.mode == static_cast<uint8_t>(KvShareMode::IndependentLowRank)) {
            flags |= 0x02u;
            ++independent_heads;
            if (eh.cluster_id != kKvShareNoCluster || eh.rank == 0) {
                return KvShareStatus::MalformedPayload;
            }
            if (eh.U.size() != static_cast<size_t>(T) * eh.rank) return KvShareStatus::MalformedPayload;
            if (eh.V.size() != static_cast<size_t>(eh.rank) * D) return KvShareStatus::MalformedPayload;
            coefficient_bytes += static_cast<uint64_t>(eh.V.size()) * 4u;
            for (float v : eh.U) {
                if (!std::isfinite(v)) return KvShareStatus::NonFiniteDecoded;
                append_f32(payload, v);
            }
            for (float v : eh.V) {
                if (!std::isfinite(v)) return KvShareStatus::NonFiniteDecoded;
                append_f32(payload, v);
            }
        } else {
            flags |= 0x04u;
            ++raw_heads;
            if (eh.cluster_id != kKvShareNoCluster || eh.rank != 0) {
                return KvShareStatus::MalformedPayload;
            }
            if (eh.raw.size() != static_cast<size_t>(T) * D) return KvShareStatus::MalformedPayload;
            for (float v : eh.raw) {
                if (!std::isfinite(v)) return KvShareStatus::NonFiniteDecoded;
                append_f32(payload, v);
            }
        }
    }

    if (payload.size() > kKvShareMaxPayloadBytes ||
        static_cast<uint64_t>(payload.size()) > std::numeric_limits<uint32_t>::max()) {
        return KvShareStatus::SizeOverflow;
    }

    // Reconstruct exactly as the decoder will and measure all metrics.
    std::vector<float> recon(static_cast<size_t>(total_elems));
    for (uint32_t h = 0; h < H; ++h) {
        const float * ref = blocks + static_cast<size_t>(h) * T * D;
        float * dst = recon.data() + static_cast<size_t>(h) * T * D;
        const EncodedHead & eh = heads[h];
        if (eh.mode == static_cast<uint8_t>(KvShareMode::SharedBasis)) {
            const EncodedCluster & c = clusters[eh.cluster_id];
            if (!reconstruct_uv(c.U.data(), T, eh.rank, eh.V.data(), D, dst)) {
                return KvShareStatus::NonFiniteDecoded;
            }
        } else if (eh.mode == static_cast<uint8_t>(KvShareMode::IndependentLowRank)) {
            if (!reconstruct_uv(eh.U.data(), T, eh.rank, eh.V.data(), D, dst)) {
                return KvShareStatus::NonFiniteDecoded;
            }
        } else {
            std::memcpy(dst, eh.raw.data(), static_cast<size_t>(T) * D * sizeof(float));
        }
        (void)ref;
    }

    std::vector<HeadError> head_errors(H);
    HeadError total;
    for (uint32_t h = 0; h < H; ++h) {
        const float * ref = blocks + static_cast<size_t>(h) * T * D;
        const float * rec = recon.data() + static_cast<size_t>(h) * T * D;
        head_errors[h] = measure_head(ref, rec, T, D);
        total.add(head_errors[h]);
    }

    // Assemble wire buffer.
    const size_t wire_len = kKvShareHeaderBytes + payload.size();
    std::vector<uint8_t> wire(wire_len, 0);
    std::memcpy(wire.data(), kKvShareMagic, 4);
    put_u16_at(wire.data() + 4, kKvShareVersion);
    wire[6] = kKvShareCodecClassical;
    wire[7] = flags;
    put_u32_at(wire.data() + 8, H);
    put_u32_at(wire.data() + 12, T);
    put_u32_at(wire.data() + 16, D);
    put_u32_at(wire.data() + 20, static_cast<uint32_t>(clusters.size()));
    put_u32_at(wire.data() + 24, base_rank);
    put_u32_at(wire.data() + 28, static_cast<uint32_t>(payload.size()));
    put_u32_at(wire.data() + 32, float_to_bits(static_cast<float>(cfg.max_cluster_rel_error)));
    put_u32_at(wire.data() + 36, float_to_bits(static_cast<float>(cfg.max_head_rel_error)));
    if (!payload.empty()) {
        std::memcpy(wire.data() + kKvShareHeaderBytes, payload.data(), payload.size());
    }

    uint64_t checksum = kFnvOffset;
    checksum = fnv1a_update(checksum, wire.data(), 40);
    if (!payload.empty()) checksum = fnv1a_update(checksum, payload.data(), payload.size());
    put_u64_at(wire.data() + 40, checksum);

    uint8_t digest[32];
    {
        Sha256Ctx ctx;
        sha256_update(ctx, wire.data(), 48);
        if (!payload.empty()) sha256_update(ctx, payload.data(), payload.size());
        sha256_final(ctx, digest);
    }
    std::memcpy(wire.data() + 48, digest, 32);

    out_wire.swap(wire);

    if (stats) {
        KvShareStats & s = *stats;
        s.num_heads = H;
        s.tokens = T;
        s.dim = D;
        s.num_clusters = static_cast<uint32_t>(clusters.size());
        s.shared_clusters = static_cast<uint32_t>(clusters.size());
        s.shared_heads = shared_heads;
        s.singleton_fallback_heads = singleton_fallback_heads;
        s.outlier_fallback_heads = outlier_fallback_heads;
        s.independent_fallback_heads = independent_heads;
        s.raw_fallback_heads = raw_heads;
        s.raw_bytes = total_elems * 4u;
        s.wire_bytes = static_cast<uint64_t>(out_wire.size());
        s.shared_basis_bytes = shared_basis_bytes;
        s.coefficient_bytes = coefficient_bytes;
        s.memory_ratio = (s.raw_bytes > 0)
                ? static_cast<double>(s.wire_bytes) / static_cast<double>(s.raw_bytes)
                : 1.0;
        s.compression_ratio = (s.wire_bytes > 0)
                ? static_cast<double>(s.raw_bytes) / static_cast<double>(s.wire_bytes)
                : 1.0;
        s.rel_frobenius_error = total.rel_frob();
        s.max_abs_error = total.max_abs;
        s.attention_logit_proxy_error = total.attn_rel();
        s.all_lossless_raw = (raw_heads == H);
        s.has_raw_fallback = (raw_heads > 0);

        s.head_modes.resize(H);
        s.head_ranks.resize(H);
        s.head_rel_errors.resize(H);
        s.head_logit_proxy_errors.resize(H);
        double worst_head = 0.0;
        for (uint32_t h = 0; h < H; ++h) {
            s.head_modes[h] = heads[h].mode;
            s.head_ranks[h] = heads[h].rank;
            const double hr = head_errors[h].rel_frob();
            s.head_rel_errors[h] = hr;
            s.head_logit_proxy_errors[h] = head_errors[h].attn_rel();
            if (hr > worst_head) worst_head = hr;
        }
        s.max_head_rel_error = worst_head;

        bool budget_ok = true;
        const double tol = 1e-9;
        for (uint32_t h = 0; h < H; ++h) {
            if (!(s.head_rel_errors[h] <= cfg.max_head_rel_error + tol)) budget_ok = false;
        }
        s.clusters.resize(clusters.size());
        for (size_t ci = 0; ci < clusters.size(); ++ci) {
            const EncodedCluster & c = clusters[ci];
            KvShareClusterStats & cs = s.clusters[ci];
            cs.cluster_id = static_cast<uint32_t>(ci);
            cs.num_heads = c.count;
            cs.rank_used = c.rank;
            cs.error_budget = c.budget;
            cs.measured_rel_error = c.measured_rel_error;
            cs.budget_ok = c.budget_ok &&
                    (c.measured_rel_error <= c.budget + tol);
            if (!cs.budget_ok) budget_ok = false;
        }
        s.budget_ok = budget_ok;
    }
    return KvShareStatus::Ok;
}

KvShareStatus build_independent(const float * blocks, uint32_t H, uint32_t T,
                                uint32_t D, const KvHeadSharingConfig & cfg,
                                uint32_t rank, bool enforce_budget,
                                std::vector<uint8_t> & out_wire,
                                KvShareStats * stats) {
    std::vector<HeadFit> fits;
    KvShareStatus st = precompute_head_fits(blocks, H, T, D, rank, fits);
    if (st != KvShareStatus::Ok) return st;

    std::vector<EncodedHead> heads(H);
    for (uint32_t h = 0; h < H; ++h) {
        EncodedHead & eh = heads[h];
        eh.assigned = true;
        const bool in_budget = std::isfinite(fits[h].indep_error) &&
                (fits[h].indep_error <= cfg.max_head_rel_error + 1e-12);
        if (!enforce_budget || in_budget) {
            eh.mode = static_cast<uint8_t>(KvShareMode::IndependentLowRank);
            eh.cluster_id = kKvShareNoCluster;
            eh.rank = rank;
            eh.U = fits[h].U;
            eh.V = fits[h].V;
        } else if (cfg.lossless_fallback) {
            eh.mode = static_cast<uint8_t>(KvShareMode::LosslessRaw);
            eh.cluster_id = kKvShareNoCluster;
            eh.rank = 0;
            const float * A = blocks + static_cast<size_t>(h) * T * D;
            eh.raw.assign(A, A + static_cast<size_t>(T) * D);
        } else {
            return KvShareStatus::ErrorBudgetUnsatisfiable;
        }
    }

    std::vector<EncodedCluster> clusters;
    return finalize_wire_and_stats(blocks, H, T, D, cfg, rank, clusters, heads,
                                   0, 0, out_wire, stats);
}

// -----------------------------------------------------------------------------
// Header parsing / integrity checks
// -----------------------------------------------------------------------------

struct HeaderView {
    uint16_t version = 0;
    uint8_t  codec = 0;
    uint8_t  flags = 0;
    uint32_t num_heads = 0;
    uint32_t tokens = 0;
    uint32_t dim = 0;
    uint32_t num_clusters = 0;
    uint32_t base_rank = 0;
    uint32_t payload_bytes = 0;
    float    max_cluster_rel_error = 0.0f;
    float    max_head_rel_error = 0.0f;
    uint64_t checksum = 0;
};

KvShareStatus parse_header_checked(const uint8_t * wire, size_t wire_len,
                                   HeaderView & h) {
    if (wire == nullptr) return KvShareStatus::InvalidArgument;
    if (wire_len < 4) return KvShareStatus::TruncatedWire;
    if (std::memcmp(wire, kKvShareMagic, 4) != 0) return KvShareStatus::BadMagic;
    if (wire_len < kKvShareHeaderBytes) return KvShareStatus::TruncatedWire;

    h.version = get_u16_at(wire + 4);
    h.codec = wire[6];
    h.flags = wire[7];
    if (h.version != kKvShareVersion) return KvShareStatus::UnsupportedVersion;
    if (h.codec != kKvShareCodecClassical) return KvShareStatus::UnsupportedVersion;
    if ((h.flags & ~0x07u) != 0) return KvShareStatus::MalformedPayload;

    h.num_heads = get_u32_at(wire + 8);
    h.tokens = get_u32_at(wire + 12);
    h.dim = get_u32_at(wire + 16);
    h.num_clusters = get_u32_at(wire + 20);
    h.base_rank = get_u32_at(wire + 24);
    h.payload_bytes = get_u32_at(wire + 28);
    h.max_cluster_rel_error = bits_to_float(get_u32_at(wire + 32));
    h.max_head_rel_error = bits_to_float(get_u32_at(wire + 36));
    h.checksum = get_u64_at(wire + 40);

    for (size_t i = 80; i < kKvShareHeaderBytes; ++i) {
        if (wire[i] != 0) return KvShareStatus::MalformedPayload;
    }

    if (!std::isfinite(h.max_cluster_rel_error) ||
        h.max_cluster_rel_error < 0.0f || h.max_cluster_rel_error > 1.0f ||
        !std::isfinite(h.max_head_rel_error) ||
        h.max_head_rel_error < 0.0f || h.max_head_rel_error > 1.0f) {
        return KvShareStatus::MalformedPayload;
    }

    if (h.num_heads == 0 || h.num_heads > kKvShareMaxHeads ||
        h.tokens == 0 || h.tokens > kKvShareMaxTokens ||
        h.dim == 0 || h.dim > kKvShareMaxDim ||
        h.num_clusters > h.num_heads) {
        return KvShareStatus::MalformedPayload;
    }
    const uint32_t min_dim = (h.tokens < h.dim) ? h.tokens : h.dim;
    if (h.base_rank == 0 || h.base_rank > min_dim || h.base_rank > kKvShareMaxRank) {
        return KvShareStatus::MalformedPayload;
    }
    const uint64_t total_elems = static_cast<uint64_t>(h.num_heads) * h.tokens * h.dim;
    if (total_elems > kKvShareMaxElements) return KvShareStatus::MalformedPayload;
    if (static_cast<uint64_t>(h.payload_bytes) > kKvShareMaxPayloadBytes) {
        return KvShareStatus::MalformedPayload;
    }

    const size_t avail = wire_len - kKvShareHeaderBytes;
    if (h.payload_bytes > avail) return KvShareStatus::TruncatedWire;
    if (h.payload_bytes < avail) return KvShareStatus::MalformedPayload;

    const uint8_t * payload = wire + kKvShareHeaderBytes;
    uint64_t checksum = kFnvOffset;
    checksum = fnv1a_update(checksum, wire, 40);
    if (h.payload_bytes > 0) {
        checksum = fnv1a_update(checksum, payload, h.payload_bytes);
    }
    if (checksum != h.checksum) return KvShareStatus::ChecksumMismatch;

    uint8_t digest[32];
    {
        Sha256Ctx ctx;
        sha256_update(ctx, wire, 48);
        if (h.payload_bytes > 0) sha256_update(ctx, payload, h.payload_bytes);
        sha256_final(ctx, digest);
    }
    if (std::memcmp(digest, wire + 48, 32) != 0) {
        return KvShareStatus::DigestMismatch;
    }
    return KvShareStatus::Ok;
}

} // namespace

// -----------------------------------------------------------------------------
// Public status / config / execution-class
// -----------------------------------------------------------------------------

const char * kv_share_status_reason(KvShareStatus status) {
    switch (status) {
        case KvShareStatus::Ok:                       return "OK";
        case KvShareStatus::InvalidArgument:          return "NODATA:invalid-argument";
        case KvShareStatus::ConfigInvalid:            return "NODATA:invalid-config";
        case KvShareStatus::NonFiniteInput:           return "NODATA:non-finite-input";
        case KvShareStatus::ShapeMismatch:            return "NODATA:shape-mismatch";
        case KvShareStatus::SizeOverflow:             return "RED:size-overflow";
        case KvShareStatus::ErrorBudgetUnsatisfiable: return "RED:error-budget-unsatisfiable";
        case KvShareStatus::TruncatedWire:            return "RED:truncated-wire";
        case KvShareStatus::BadMagic:                 return "RED:bad-magic";
        case KvShareStatus::UnsupportedVersion:       return "RED:unsupported-version";
        case KvShareStatus::ChecksumMismatch:         return "RED:checksum-mismatch";
        case KvShareStatus::DigestMismatch:           return "RED:sha256-mismatch";
        case KvShareStatus::MalformedPayload:         return "RED:malformed-payload";
        case KvShareStatus::NonFiniteDecoded:         return "RED:non-finite-decoded";
    }
    return "RED:unknown-status";
}

bool kv_share_config_valid(const KvHeadSharingConfig & cfg) {
    if (cfg.rank == 0 || cfg.rank > kKvShareMaxRank) return false;
    if (cfg.max_rank != 0 &&
        (cfg.max_rank < cfg.rank || cfg.max_rank > kKvShareMaxRank)) {
        return false;
    }
    if (!std::isfinite(cfg.cluster_similarity_threshold) ||
        cfg.cluster_similarity_threshold < 0.0 ||
        cfg.cluster_similarity_threshold > 1.0) {
        return false;
    }
    if (!std::isfinite(cfg.max_cluster_rel_error) ||
        cfg.max_cluster_rel_error < 0.0 || cfg.max_cluster_rel_error > 1.0) {
        return false;
    }
    if (!std::isfinite(cfg.max_head_rel_error) ||
        cfg.max_head_rel_error < 0.0 || cfg.max_head_rel_error > 1.0) {
        return false;
    }
    return true;
}

const char * kv_share_execution_class() {
    return "classical-cpu-lowrank-shared-basis";
}

// -----------------------------------------------------------------------------
// Compress
// -----------------------------------------------------------------------------

int32_t kv_share_compress(
        const float * blocks,
        uint32_t num_heads,
        uint32_t tokens,
        uint32_t dim,
        const KvHeadSharingConfig & cfg,
        std::vector<uint8_t> & out_wire,
        KvShareStats * stats) {
    out_wire.clear();
    if (stats) *stats = KvShareStats{};
    if (blocks == nullptr) return static_cast<int32_t>(KvShareStatus::InvalidArgument);
    if (!kv_share_config_valid(cfg)) return static_cast<int32_t>(KvShareStatus::ConfigInvalid);

    if (num_heads == 0 || tokens == 0 || dim == 0) {
        return static_cast<int32_t>(KvShareStatus::InvalidArgument);
    }
    if (num_heads > kKvShareMaxHeads || tokens > kKvShareMaxTokens ||
        dim > kKvShareMaxDim) {
        return static_cast<int32_t>(KvShareStatus::SizeOverflow);
    }
    const uint64_t total_elems = static_cast<uint64_t>(num_heads) * tokens * dim;
    if (total_elems > kKvShareMaxElements) {
        return static_cast<int32_t>(KvShareStatus::SizeOverflow);
    }
    if (cfg.num_clusters > num_heads) {
        return static_cast<int32_t>(KvShareStatus::ConfigInvalid);
    }
    const uint32_t min_dim = (tokens < dim) ? tokens : dim;
    if (cfg.rank > min_dim) return static_cast<int32_t>(KvShareStatus::ConfigInvalid);
    const uint32_t max_rank = (cfg.max_rank == 0)
            ? cfg.rank
            : std::min(cfg.max_rank, min_dim);
    if (max_rank < cfg.rank) return static_cast<int32_t>(KvShareStatus::ConfigInvalid);

    for (size_t i = 0; i < static_cast<size_t>(total_elems); ++i) {
        if (!std::isfinite(blocks[i])) {
            return static_cast<int32_t>(KvShareStatus::NonFiniteInput);
        }
    }

    const uint32_t rank = cfg.rank;
    std::vector<HeadFit> fits;
    KvShareStatus st = precompute_head_fits(blocks, num_heads, tokens, dim, rank, fits);
    if (st != KvShareStatus::Ok) return static_cast<int32_t>(st);

    // Clustering features: pairwise token-subspace overlap in [0, 1].
    std::vector<std::vector<double>> sim(num_heads, std::vector<double>(num_heads, 0.0));
    for (uint32_t i = 0; i < num_heads; ++i) {
        sim[i][i] = fits[i].zero_energy ? 0.0 : 1.0;
        for (uint32_t j = i + 1; j < num_heads; ++j) {
            const double s = subspace_similarity(fits[i].U, fits[j].U, tokens, rank,
                                                 fits[i].zero_energy, fits[j].zero_energy);
            sim[i][j] = s;
            sim[j][i] = s;
        }
    }

    const std::vector<std::vector<uint32_t>> clusters_in =
            agglomerative_cluster(sim, num_heads, cfg);

    std::vector<EncodedHead> heads(num_heads);
    std::vector<EncodedCluster> clusters_out;
    clusters_out.reserve(clusters_in.size());
    uint32_t singleton_fallback_heads = 0;
    uint32_t outlier_fallback_heads = 0;

    auto assign_fallback = [&](uint32_t h, KvShareStatus & status) -> bool {
        EncodedHead & eh = heads[h];
        eh.assigned = true;
        eh.cluster_id = kKvShareNoCluster;
        const bool in_budget = std::isfinite(fits[h].indep_error) &&
                (fits[h].indep_error <= cfg.max_head_rel_error + 1e-12);
        if (in_budget) {
            eh.mode = static_cast<uint8_t>(KvShareMode::IndependentLowRank);
            eh.rank = rank;
            eh.U = fits[h].U;
            eh.V = fits[h].V;
            status = KvShareStatus::Ok;
            return true;
        }
        if (cfg.lossless_fallback) {
            eh.mode = static_cast<uint8_t>(KvShareMode::LosslessRaw);
            eh.rank = 0;
            const float * A = blocks + static_cast<size_t>(h) * tokens * dim;
            eh.raw.assign(A, A + static_cast<size_t>(tokens) * dim);
            status = KvShareStatus::Ok;
            return true;
        }
        status = KvShareStatus::ErrorBudgetUnsatisfiable;
        return false;
    };

    for (const std::vector<uint32_t> & members : clusters_in) {
        if (members.size() == 1) {
            ++singleton_fallback_heads;
            KvShareStatus ast = KvShareStatus::Ok;
            if (!assign_fallback(members[0], ast)) return static_cast<int32_t>(ast);
            continue;
        }

        std::vector<uint32_t> active = members;
        uint32_t cur_rank = rank;
        bool shared_done = false;

        while (active.size() >= 2) {
            SharedFit fit;
            st = fit_shared_cluster(blocks, tokens, dim, active, cur_rank, fit);
            if (st != KvShareStatus::Ok) return static_cast<int32_t>(st);

            // Peel off heads that individually exceed the per-head budget.
            std::vector<uint32_t> bad;
            for (size_t mi = 0; mi < active.size(); ++mi) {
                if (!std::isfinite(fit.rel_errors[mi]) ||
                    fit.rel_errors[mi] > cfg.max_head_rel_error + 1e-12) {
                    bad.push_back(active[mi]);
                }
            }
            if (!bad.empty()) {
                if (cur_rank < max_rank) {
                    ++cur_rank;
                    continue;
                }
                for (uint32_t bh : bad) {
                    KvShareStatus ast = KvShareStatus::Ok;
                    if (!assign_fallback(bh, ast)) return static_cast<int32_t>(ast);
                    ++outlier_fallback_heads;
                }
                std::vector<uint32_t> remaining;
                remaining.reserve(active.size());
                for (uint32_t ah : active) {
                    if (std::find(bad.begin(), bad.end(), ah) == bad.end()) {
                        remaining.push_back(ah);
                    }
                }
                active.swap(remaining);
                continue;
            }

            const bool cluster_ok =
                    std::isfinite(fit.aggregate_error) &&
                    fit.aggregate_error <= cfg.max_cluster_rel_error + 1e-12;
            if (cluster_ok) {
                const uint32_t cid = static_cast<uint32_t>(clusters_out.size());
                EncodedCluster ec;
                ec.count = static_cast<uint32_t>(active.size());
                ec.rank = cur_rank;
                ec.U = std::move(fit.U);
                ec.measured_rel_error = fit.aggregate_error;
                ec.budget = cfg.max_cluster_rel_error;
                ec.budget_ok = true;
                clusters_out.push_back(std::move(ec));

                for (size_t mi = 0; mi < active.size(); ++mi) {
                    const uint32_t h = active[mi];
                    EncodedHead & eh = heads[h];
                    eh.assigned = true;
                    eh.mode = static_cast<uint8_t>(KvShareMode::SharedBasis);
                    eh.cluster_id = cid;
                    eh.rank = cur_rank;
                    eh.V = std::move(fit.V[mi]);
                }
                shared_done = true;
                break;
            }

            if (cur_rank < max_rank) {
                ++cur_rank;
                continue;
            }
            break;
        }

        if (!shared_done) {
            for (uint32_t h : active) {
                KvShareStatus ast = KvShareStatus::Ok;
                if (!assign_fallback(h, ast)) return static_cast<int32_t>(ast);
                ++outlier_fallback_heads;
            }
        }
    }

    st = finalize_wire_and_stats(blocks, num_heads, tokens, dim, cfg, rank,
                                 clusters_out, heads, singleton_fallback_heads,
                                 outlier_fallback_heads, out_wire, stats);
    return static_cast<int32_t>(st);
}

// -----------------------------------------------------------------------------
// Decompress
// -----------------------------------------------------------------------------

int32_t kv_share_decompress(
        const uint8_t * wire,
        size_t wire_len,
        std::vector<float> & out_blocks,
        uint32_t * out_num_heads,
        uint32_t * out_tokens,
        uint32_t * out_dim,
        KvShareStats * stats) {
    out_blocks.clear();
    if (stats) *stats = KvShareStats{};
    if (wire == nullptr) return static_cast<int32_t>(KvShareStatus::InvalidArgument);

    HeaderView hv;
    KvShareStatus st = parse_header_checked(wire, wire_len, hv);
    if (st != KvShareStatus::Ok) return static_cast<int32_t>(st);

    const uint32_t H = hv.num_heads;
    const uint32_t T = hv.tokens;
    const uint32_t D = hv.dim;
    const uint32_t min_dim = (T < D) ? T : D;
    const uint64_t total_elems = static_cast<uint64_t>(H) * T * D;

    const uint8_t * p = wire + kKvShareHeaderBytes;
    const uint8_t * end = p + hv.payload_bytes;

    struct ParsedCluster {
        uint32_t count = 0;
        uint32_t rank = 0;
        std::vector<float> U;
    };
    struct ParsedHead {
        uint8_t mode = 0;
        uint32_t cluster_id = kKvShareNoCluster;
        uint32_t rank = 0;
        std::vector<float> U;
        std::vector<float> V;
        std::vector<float> raw;
    };

    std::vector<ParsedCluster> clusters(hv.num_clusters);
    for (uint32_t c = 0; c < hv.num_clusters; ++c) {
        uint32_t count = 0;
        uint32_t rank = 0;
        if (!take_u32(p, end, count) || !take_u32(p, end, rank)) {
            return static_cast<int32_t>(KvShareStatus::MalformedPayload);
        }
        if (count > H || rank > min_dim || rank > kKvShareMaxRank) {
            return static_cast<int32_t>(KvShareStatus::MalformedPayload);
        }
        if ((rank == 0) != (count == 0)) {
            return static_cast<int32_t>(KvShareStatus::MalformedPayload);
        }
        clusters[c].count = count;
        clusters[c].rank = rank;
        if (rank > 0) {
            const uint64_t n = static_cast<uint64_t>(T) * rank;
            KvShareStatus fst = KvShareStatus::Ok;
            if (!take_f32_vec(p, end, n, clusters[c].U, fst)) {
                return static_cast<int32_t>(fst);
            }
        }
    }

    std::vector<ParsedHead> heads(H);
    std::vector<uint32_t> cluster_used(hv.num_clusters, 0);
    uint8_t observed_flags = 0;

    for (uint32_t h = 0; h < H; ++h) {
        uint8_t mode = 0;
        uint8_t r0 = 0;
        uint16_t r1 = 0;
        uint32_t cluster_id = 0;
        uint32_t rank = 0;
        if (!take_u8(p, end, mode) || !take_u8(p, end, r0) ||
            !take_u16(p, end, r1) || !take_u32(p, end, cluster_id) ||
            !take_u32(p, end, rank)) {
            return static_cast<int32_t>(KvShareStatus::MalformedPayload);
        }
        if (r0 != 0 || r1 != 0) {
            return static_cast<int32_t>(KvShareStatus::MalformedPayload);
        }
        ParsedHead & ph = heads[h];
        ph.mode = mode;
        ph.cluster_id = cluster_id;
        ph.rank = rank;

        KvShareStatus fst = KvShareStatus::Ok;
        if (mode == static_cast<uint8_t>(KvShareMode::SharedBasis)) {
            observed_flags |= 0x01u;
            if (cluster_id >= hv.num_clusters) {
                return static_cast<int32_t>(KvShareStatus::MalformedPayload);
            }
            const ParsedCluster & pc = clusters[cluster_id];
            if (pc.rank == 0 || rank != pc.rank || rank > min_dim) {
                return static_cast<int32_t>(KvShareStatus::MalformedPayload);
            }
            if (!take_f32_vec(p, end, static_cast<uint64_t>(rank) * D, ph.V, fst)) {
                return static_cast<int32_t>(fst);
            }
            ++cluster_used[cluster_id];
        } else if (mode == static_cast<uint8_t>(KvShareMode::IndependentLowRank)) {
            observed_flags |= 0x02u;
            if (cluster_id != kKvShareNoCluster || rank == 0 ||
                rank > min_dim || rank > kKvShareMaxRank) {
                return static_cast<int32_t>(KvShareStatus::MalformedPayload);
            }
            if (!take_f32_vec(p, end, static_cast<uint64_t>(T) * rank, ph.U, fst)) {
                return static_cast<int32_t>(fst);
            }
            if (!take_f32_vec(p, end, static_cast<uint64_t>(rank) * D, ph.V, fst)) {
                return static_cast<int32_t>(fst);
            }
        } else if (mode == static_cast<uint8_t>(KvShareMode::LosslessRaw)) {
            observed_flags |= 0x04u;
            if (cluster_id != kKvShareNoCluster || rank != 0) {
                return static_cast<int32_t>(KvShareStatus::MalformedPayload);
            }
            if (!take_f32_vec(p, end, static_cast<uint64_t>(T) * D, ph.raw, fst)) {
                return static_cast<int32_t>(fst);
            }
        } else {
            return static_cast<int32_t>(KvShareStatus::MalformedPayload);
        }
    }

    if (p != end) return static_cast<int32_t>(KvShareStatus::MalformedPayload);
    if (observed_flags != hv.flags) {
        return static_cast<int32_t>(KvShareStatus::MalformedPayload);
    }
    for (uint32_t c = 0; c < hv.num_clusters; ++c) {
        if (clusters[c].count != cluster_used[c]) {
            return static_cast<int32_t>(KvShareStatus::MalformedPayload);
        }
    }

    std::vector<float> result(static_cast<size_t>(total_elems));
    for (uint32_t h = 0; h < H; ++h) {
        const ParsedHead & ph = heads[h];
        float * dst = result.data() + static_cast<size_t>(h) * T * D;
        if (ph.mode == static_cast<uint8_t>(KvShareMode::SharedBasis)) {
            const ParsedCluster & pc = clusters[ph.cluster_id];
            if (!reconstruct_uv(pc.U.data(), T, ph.rank, ph.V.data(), D, dst)) {
                return static_cast<int32_t>(KvShareStatus::NonFiniteDecoded);
            }
        } else if (ph.mode == static_cast<uint8_t>(KvShareMode::IndependentLowRank)) {
            if (!reconstruct_uv(ph.U.data(), T, ph.rank, ph.V.data(), D, dst)) {
                return static_cast<int32_t>(KvShareStatus::NonFiniteDecoded);
            }
        } else {
            std::memcpy(dst, ph.raw.data(), static_cast<size_t>(T) * D * sizeof(float));
        }
    }

    out_blocks.swap(result);
    if (out_num_heads) *out_num_heads = H;
    if (out_tokens) *out_tokens = T;
    if (out_dim) *out_dim = D;

    if (stats) {
        KvShareStats & s = *stats;
        s.num_heads = H;
        s.tokens = T;
        s.dim = D;
        s.num_clusters = hv.num_clusters;
        s.shared_clusters = hv.num_clusters;
        s.raw_bytes = total_elems * 4u;
        s.wire_bytes = static_cast<uint64_t>(wire_len);
        s.memory_ratio = (s.raw_bytes > 0)
                ? static_cast<double>(s.wire_bytes) / static_cast<double>(s.raw_bytes)
                : 1.0;
        s.compression_ratio = (s.wire_bytes > 0)
                ? static_cast<double>(s.raw_bytes) / static_cast<double>(s.wire_bytes)
                : 1.0;
        s.head_modes.resize(H);
        s.head_ranks.resize(H);
        for (uint32_t h = 0; h < H; ++h) {
            s.head_modes[h] = heads[h].mode;
            s.head_ranks[h] = heads[h].rank;
            if (heads[h].mode == static_cast<uint8_t>(KvShareMode::SharedBasis)) {
                ++s.shared_heads;
            } else if (heads[h].mode ==
                       static_cast<uint8_t>(KvShareMode::IndependentLowRank)) {
                ++s.independent_fallback_heads;
            } else {
                ++s.raw_fallback_heads;
            }
        }
        s.all_lossless_raw = (s.raw_fallback_heads == H);
        s.has_raw_fallback = (s.raw_fallback_heads > 0);
    }
    return static_cast<int32_t>(KvShareStatus::Ok);
}

// -----------------------------------------------------------------------------
// Independent control and equal-byte comparison
// -----------------------------------------------------------------------------

int32_t kv_share_compress_independent(
        const float * blocks,
        uint32_t num_heads,
        uint32_t tokens,
        uint32_t dim,
        const KvHeadSharingConfig & cfg,
        uint32_t rank,
        std::vector<uint8_t> & out_wire,
        KvShareStats * stats) {
    out_wire.clear();
    if (stats) *stats = KvShareStats{};
    if (blocks == nullptr) return static_cast<int32_t>(KvShareStatus::InvalidArgument);
    if (!kv_share_config_valid(cfg)) return static_cast<int32_t>(KvShareStatus::ConfigInvalid);
    if (num_heads == 0 || tokens == 0 || dim == 0) {
        return static_cast<int32_t>(KvShareStatus::InvalidArgument);
    }
    if (num_heads > kKvShareMaxHeads || tokens > kKvShareMaxTokens ||
        dim > kKvShareMaxDim) {
        return static_cast<int32_t>(KvShareStatus::SizeOverflow);
    }
    if (rank == 0 || rank > kKvShareMaxRank ||
        rank > ((tokens < dim) ? tokens : dim)) {
        return static_cast<int32_t>(KvShareStatus::ConfigInvalid);
    }
    const uint64_t total_elems = static_cast<uint64_t>(num_heads) * tokens * dim;
    if (total_elems > kKvShareMaxElements) {
        return static_cast<int32_t>(KvShareStatus::SizeOverflow);
    }
    for (size_t i = 0; i < static_cast<size_t>(total_elems); ++i) {
        if (!std::isfinite(blocks[i])) {
            return static_cast<int32_t>(KvShareStatus::NonFiniteInput);
        }
    }
    const KvShareStatus st = build_independent(blocks, num_heads, tokens, dim, cfg,
                                               rank, true, out_wire, stats);
    return static_cast<int32_t>(st);
}

int32_t kv_share_compare_independent(
        const float * blocks,
        uint32_t num_heads,
        uint32_t tokens,
        uint32_t dim,
        const KvHeadSharingConfig & cfg,
        KvShareComparison * comparison) {
    if (comparison == nullptr) {
        return static_cast<int32_t>(KvShareStatus::InvalidArgument);
    }
    *comparison = KvShareComparison{};

    std::vector<uint8_t> shared_wire;
    KvShareStats shared_stats;
    KvShareStatus st = static_cast<KvShareStatus>(
            kv_share_compress(blocks, num_heads, tokens, dim, cfg,
                              shared_wire, &shared_stats));
    if (st != KvShareStatus::Ok) return static_cast<int32_t>(st);

    KvShareComparison & out = *comparison;
    out.shared_wire_bytes = static_cast<uint64_t>(shared_wire.size());
    out.shared_rel_error = shared_stats.rel_frobenius_error;
    out.shared_logit_proxy_error = shared_stats.attention_logit_proxy_error;
    out.shared_heads = shared_stats.shared_heads;
    out.shared_clusters = shared_stats.shared_clusters;

    const uint32_t min_dim = (tokens < dim) ? tokens : dim;
    const uint32_t cap = std::min(min_dim, kKvShareMaxRank);
    auto independent_size = [&](uint32_t r) -> uint64_t {
        const uint64_t hh = static_cast<uint64_t>(num_heads);
        const uint64_t per_head_header = static_cast<uint64_t>(kKvShareHeadHeaderBytes) * hh;
        const uint64_t coeff_floats = hh * (static_cast<uint64_t>(tokens) + dim) * r;
        return static_cast<uint64_t>(kKvShareHeaderBytes) + per_head_header +
               coeff_floats * 4u;
    };

    uint32_t best_rank = 0;
    for (uint32_t r = 1; r <= cap; ++r) {
        if (independent_size(r) <= out.shared_wire_bytes) {
            best_rank = r;
        } else {
            break;
        }
    }
    out.independent_fits_within_shared_bytes = (best_rank > 0);
    const uint32_t use_rank = (best_rank > 0) ? best_rank : 1u;

    KvHeadSharingConfig baseline_cfg = cfg;
    baseline_cfg.lossless_fallback = false;

    std::vector<uint8_t> indep_wire;
    KvShareStats indep_stats;
    st = build_independent(blocks, num_heads, tokens, dim, baseline_cfg,
                           use_rank, false, indep_wire, &indep_stats);
    if (st != KvShareStatus::Ok) return static_cast<int32_t>(st);

    out.independent_wire_bytes = static_cast<uint64_t>(indep_wire.size());
    out.independent_rank = use_rank;
    out.independent_rel_error = indep_stats.rel_frobenius_error;
    out.independent_logit_proxy_error = indep_stats.attention_logit_proxy_error;
    out.error_reduction = out.independent_rel_error - out.shared_rel_error;
    out.shared_wins = out.independent_fits_within_shared_bytes &&
            out.shared_rel_error < out.independent_rel_error;
    out.valid = true;
    return static_cast<int32_t>(KvShareStatus::Ok);
}

// -----------------------------------------------------------------------------
// Receipt / digest
// -----------------------------------------------------------------------------

std::string kv_share_digest_hex(const uint8_t digest[32]) {
    static const char * hex = "0123456789abcdef";
    std::string out;
    out.resize(64);
    for (size_t i = 0; i < 32; ++i) {
        out[i * 2] = hex[(digest[i] >> 4) & 0x0Fu];
        out[i * 2 + 1] = hex[digest[i] & 0x0Fu];
    }
    return out;
}

KvShareReceipt kv_share_receipt(const uint8_t * wire, size_t wire_len) {
    KvShareReceipt r;
    if (wire == nullptr || wire_len < kKvShareHeaderBytes) return r;
    HeaderView hv;
    if (parse_header_checked(wire, wire_len, hv) != KvShareStatus::Ok) return r;

    r.valid = true;
    r.num_heads = hv.num_heads;
    r.tokens = hv.tokens;
    r.dim = hv.dim;
    r.num_clusters = hv.num_clusters;
    r.base_rank = hv.base_rank;
    r.raw_bytes = static_cast<uint64_t>(hv.num_heads) * hv.tokens * hv.dim * 4u;
    r.wire_bytes = static_cast<uint64_t>(wire_len);
    r.checksum = hv.checksum;
    kvshare_sha256(wire, wire_len, r.digest);
    r.sha256_hex = kv_share_digest_hex(r.digest);
    return r;
}

std::string kv_share_receipt_canonical(const KvShareReceipt & receipt) {
    if (!receipt.valid) return "kvshare-receipt/v1 invalid";
    std::string s = "kvshare-receipt/v1 valid=1";
    s += " heads=" + std::to_string(receipt.num_heads);
    s += " tokens=" + std::to_string(receipt.tokens);
    s += " dim=" + std::to_string(receipt.dim);
    s += " clusters=" + std::to_string(receipt.num_clusters);
    s += " base_rank=" + std::to_string(receipt.base_rank);
    s += " raw_bytes=" + std::to_string(receipt.raw_bytes);
    s += " wire_bytes=" + std::to_string(receipt.wire_bytes);
    s += " checksum=" + std::to_string(receipt.checksum);
    s += " sha256=" + receipt.sha256_hex;
    return s;
}

} // namespace kvshare
} // namespace cyber_llama
