// Adaptive Spectral-Tensor Residual KV codec (classical CPU reference).
// Clean-room C++17 implementation using only the standard library.
// No quantum algorithm, no quantum speedup claim, no external dependency.

#include "cyber_llama/spectral_tensor_kv.hpp"

#include <algorithm>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <limits>

namespace cyber_llama {
namespace astr {

// -----------------------------------------------------------------------------
// Status / reason strings
// -----------------------------------------------------------------------------

const char * astr_status_reason(AstrStatus status) {
    switch (status) {
        case AstrStatus::Ok:                       return "OK";
        case AstrStatus::InvalidArgument:          return "NODATA:invalid-argument";
        case AstrStatus::InvalidConfig:            return "NODATA:invalid-config";
        case AstrStatus::EmptyInput:               return "NODATA:empty-input";
        case AstrStatus::ShapeMismatch:            return "NODATA:shape-mismatch";
        case AstrStatus::NonFiniteInput:           return "NODATA:non-finite-input";
        case AstrStatus::InvalidWeights:           return "NODATA:invalid-weights";
        case AstrStatus::OverflowLimit:            return "RED:overflow-limit";
        case AstrStatus::ErrorBudgetUnsatisfiable: return "RED:error-budget-unsatisfiable";
        case AstrStatus::TargetRatioUnsatisfiable: return "RED:target-ratio-unsatisfiable";
        case AstrStatus::TruncatedWire:            return "RED:truncated-wire";
        case AstrStatus::BadMagic:                 return "RED:bad-magic";
        case AstrStatus::UnsupportedVersion:       return "RED:unsupported-version";
        case AstrStatus::UnsupportedCodec:         return "RED:unsupported-codec";
        case AstrStatus::MalformedHeader:          return "RED:malformed-header";
        case AstrStatus::PayloadSizeMismatch:      return "RED:payload-size-mismatch";
        case AstrStatus::ChecksumMismatch:         return "RED:checksum-mismatch";
        case AstrStatus::ShaMismatch:              return "RED:sha256-mismatch";
        case AstrStatus::MalformedPayload:         return "RED:malformed-payload";
        case AstrStatus::DimensionMismatch:        return "RED:dimension-mismatch";
        case AstrStatus::DecodeNonFinite:          return "RED:decode-non-finite";
        case AstrStatus::DecodeOverflow:           return "RED:decode-overflow";
        default:                                   return "RED:unknown-status";
    }
}

const char * astr_status_reason(int32_t rc) {
    return astr_status_reason(static_cast<AstrStatus>(rc));
}

const char * astr_fallback_reason_name(AstrFallbackReason reason) {
    switch (reason) {
        case AstrFallbackReason::None:                 return "none";
        case AstrFallbackReason::NoFeasibleCandidate:  return "no-feasible-candidate";
        case AstrFallbackReason::OutlierScore:         return "outlier-score";
        case AstrFallbackReason::HighEntropy:          return "high-entropy";
        case AstrFallbackReason::ForcedLossless:       return "forced-lossless";
        case AstrFallbackReason::CompressedNotSmaller: return "compressed-not-smaller";
        default:                                       return "unknown";
    }
}

const char * astr_execution_class() {
    return "CLASSICAL-CPU:adaptive-spectral-tensor-residual-kv";
}

// -----------------------------------------------------------------------------
// Little-endian helpers
// -----------------------------------------------------------------------------

namespace {

void push_u16(std::vector<uint8_t> & b, uint16_t v) {
    b.push_back(static_cast<uint8_t>(v & 0xFFu));
    b.push_back(static_cast<uint8_t>((v >> 8) & 0xFFu));
}

void push_u32(std::vector<uint8_t> & b, uint32_t v) {
    b.push_back(static_cast<uint8_t>(v & 0xFFu));
    b.push_back(static_cast<uint8_t>((v >> 8) & 0xFFu));
    b.push_back(static_cast<uint8_t>((v >> 16) & 0xFFu));
    b.push_back(static_cast<uint8_t>((v >> 24) & 0xFFu));
}

void push_u64(std::vector<uint8_t> & b, uint64_t v) {
    for (int i = 0; i < 8; ++i) {
        b.push_back(static_cast<uint8_t>((v >> (8 * i)) & 0xFFu));
    }
}

void push_f32(std::vector<uint8_t> & b, float f) {
    uint32_t bits = 0;
    static_assert(sizeof(bits) == sizeof(f), "float must be 32-bit");
    std::memcpy(&bits, &f, sizeof(bits));
    push_u32(b, bits);
}

uint16_t load_u16(const uint8_t * p) {
    return static_cast<uint16_t>(
        static_cast<uint16_t>(p[0]) |
        (static_cast<uint16_t>(p[1]) << 8));
}

uint32_t load_u32(const uint8_t * p) {
    return static_cast<uint32_t>(p[0])
         | (static_cast<uint32_t>(p[1]) << 8)
         | (static_cast<uint32_t>(p[2]) << 16)
         | (static_cast<uint32_t>(p[3]) << 24);
}

uint64_t load_u64(const uint8_t * p) {
    uint64_t v = 0;
    for (int i = 0; i < 8; ++i) {
        v |= static_cast<uint64_t>(p[i]) << (8 * i);
    }
    return v;
}

float load_f32(const uint8_t * p) {
    const uint32_t bits = load_u32(p);
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

// -----------------------------------------------------------------------------
// FNV-1a 64 and SHA-256 (self-contained, deterministic)
// -----------------------------------------------------------------------------

constexpr uint64_t kFnvOffset = 14695981039346656037ULL;
constexpr uint64_t kFnvPrime  = 1099511628211ULL;

inline uint64_t fnv_update(uint64_t h, const uint8_t * data, size_t len) {
    for (size_t i = 0; i < len; ++i) {
        h ^= static_cast<uint64_t>(data[i]);
        h *= kFnvPrime;
    }
    return h;
}

inline uint32_t rotr32(uint32_t x, uint32_t n) {
    return (x >> n) | (x << (32u - n));
}

struct Sha256Ctx {
    uint32_t h[8];
    uint64_t total_bytes;
    uint8_t  buf[64];
    size_t   buflen;
};

const uint32_t kShaK[64] = {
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
    0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
};

void sha256_init(Sha256Ctx & c) {
    c.h[0] = 0x6a09e667u; c.h[1] = 0xbb67ae85u;
    c.h[2] = 0x3c6ef372u; c.h[3] = 0xa54ff53au;
    c.h[4] = 0x510e527fu; c.h[5] = 0x9b05688cu;
    c.h[6] = 0x1f83d9abu; c.h[7] = 0x5be0cd19u;
    c.total_bytes = 0;
    c.buflen = 0;
}

void sha256_transform(Sha256Ctx & c, const uint8_t * block) {
    uint32_t w[64];
    for (int i = 0; i < 16; ++i) {
        w[i] = (static_cast<uint32_t>(block[i * 4]) << 24)
             | (static_cast<uint32_t>(block[i * 4 + 1]) << 16)
             | (static_cast<uint32_t>(block[i * 4 + 2]) << 8)
             | static_cast<uint32_t>(block[i * 4 + 3]);
    }
    for (int i = 16; i < 64; ++i) {
        const uint32_t s0 = rotr32(w[i - 15], 7) ^ rotr32(w[i - 15], 18) ^ (w[i - 15] >> 3);
        const uint32_t s1 = rotr32(w[i - 2], 17) ^ rotr32(w[i - 2], 19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint32_t a = c.h[0], b = c.h[1], cc = c.h[2], d = c.h[3];
    uint32_t e = c.h[4], f = c.h[5], g = c.h[6], h = c.h[7];
    for (int i = 0; i < 64; ++i) {
        const uint32_t S1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
        const uint32_t ch = (e & f) ^ ((~e) & g);
        const uint32_t t1 = h + S1 + ch + kShaK[i] + w[i];
        const uint32_t S0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
        const uint32_t maj = (a & b) ^ (a & cc) ^ (b & cc);
        const uint32_t t2 = S0 + maj;
        h = g; g = f; f = e; e = d + t1;
        d = cc; cc = b; b = a; a = t1 + t2;
    }
    c.h[0] += a; c.h[1] += b; c.h[2] += cc; c.h[3] += d;
    c.h[4] += e; c.h[5] += f; c.h[6] += g; c.h[7] += h;
}

void sha256_update(Sha256Ctx & c, const uint8_t * data, size_t len) {
    if (len == 0) return;
    c.total_bytes += static_cast<uint64_t>(len);
    size_t off = 0;
    if (c.buflen > 0) {
        const size_t take = std::min(len, 64 - c.buflen);
        std::memcpy(c.buf + c.buflen, data, take);
        c.buflen += take;
        off += take;
        if (c.buflen == 64) {
            sha256_transform(c, c.buf);
            c.buflen = 0;
        }
    }
    while (off + 64 <= len) {
        sha256_transform(c, data + off);
        off += 64;
    }
    if (off < len) {
        std::memcpy(c.buf, data + off, len - off);
        c.buflen = len - off;
    }
}

void sha256_final(Sha256Ctx & c, uint8_t out[32]) {
    const uint64_t bits = c.total_bytes * 8ULL;
    uint8_t pad[72];
    pad[0] = 0x80u;
    const size_t pad_zero = (c.buflen < 56) ? (56 - c.buflen - 1)
                                            : (120 - c.buflen - 1);
    if (pad_zero > 0) std::memset(pad + 1, 0, pad_zero);
    size_t plen = 1 + pad_zero;
    for (int i = 0; i < 8; ++i) {
        pad[plen + i] = static_cast<uint8_t>((bits >> (56 - 8 * i)) & 0xFFu);
    }
    plen += 8;
    sha256_update(c, pad, plen);
    for (int i = 0; i < 8; ++i) {
        out[i * 4]     = static_cast<uint8_t>((c.h[i] >> 24) & 0xFFu);
        out[i * 4 + 1] = static_cast<uint8_t>((c.h[i] >> 16) & 0xFFu);
        out[i * 4 + 2] = static_cast<uint8_t>((c.h[i] >> 8) & 0xFFu);
        out[i * 4 + 3] = static_cast<uint8_t>(c.h[i] & 0xFFu);
    }
}

std::string hex_of(const uint8_t * data, size_t len) {
    static const char * kHex = "0123456789abcdef";
    std::string s;
    s.reserve(len * 2);
    for (size_t i = 0; i < len; ++i) {
        s.push_back(kHex[(data[i] >> 4) & 0x0F]);
        s.push_back(kHex[data[i] & 0x0F]);
    }
    return s;
}

// -----------------------------------------------------------------------------
// Orthogonal spectral transform (normalized Walsh-Hadamard)
// -----------------------------------------------------------------------------

void wht_inplace(float * v, uint32_t n) {
    for (uint32_t len = 1; len < n; len <<= 1) {
        for (uint32_t i = 0; i < n; i += (len << 1)) {
            for (uint32_t j = 0; j < len; ++j) {
                const float a = v[i + j];
                const float b = v[i + j + len];
                v[i + j] = a + b;
                v[i + j + len] = a - b;
            }
        }
    }
    const float inv = 1.0f / std::sqrt(static_cast<float>(n));
    for (uint32_t i = 0; i < n; ++i) v[i] *= inv;
}

// Per-block WHT through the runtime-dispatched spectral_kernels FWHT (scalar
// oracle or AVX2/FMA), followed by the same 1/sqrt(N) scaling. The transform
// is computed out-of-place so a rejected/overflowing kernel call leaves the
// caller's buffer untouched and can fall back to the historical scalar path.
void wht_inplace_dispatch(float * v, uint32_t n,
                          spectral_kernels::Kernel kernel) {
    if (n >= spectral_kernels::kMinFwhtBlock &&
        n <= spectral_kernels::kMaxFwhtBlock &&
        n <= kAstrMaxBlockSize &&
        (n & (n - 1u)) == 0u) {
        alignas(32) float tmp[kAstrMaxBlockSize];
        spectral_kernels::DispatchReceipt receipt;
        const spectral_kernels::SpectralStatus st = spectral_kernels::fwht(
            v, tmp, n, n, /*normalize=*/false, kernel, &receipt);
        if (st == spectral_kernels::SpectralStatus::Ok) {
            const float inv = 1.0f / std::sqrt(static_cast<float>(n));
            for (uint32_t i = 0; i < n; ++i) {
                v[i] = tmp[i] * inv;
            }
            return;
        }
    }
    wht_inplace(v, n);
}

// -----------------------------------------------------------------------------
// Deterministic PRNG helper and small numerical linear algebra
// -----------------------------------------------------------------------------

uint64_t splitmix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

double det_uniform(uint64_t seed, uint64_t idx) {
    const uint64_t h = splitmix64(seed ^ (idx * 0xD6E8FEB86659FD93ULL));
    const double u = static_cast<double>(h >> 11) * (1.0 / 9007199254740992.0);
    return 2.0 * u - 1.0;
}

// Orthonormalize k columns (column-major k x rows) with modified Gram-Schmidt
// plus a deterministic reorthogonalization pass. Rank-deficient columns fall
// back to canonical basis vectors projected out of the prior columns.
void orthonormalize_columns(std::vector<double> & q, uint32_t rows, uint32_t k) {
    for (uint32_t c = 0; c < k; ++c) {
        double * col = q.data() + static_cast<size_t>(c) * rows;
        for (int pass = 0; pass < 2; ++pass) {
            for (uint32_t p = 0; p < c; ++p) {
                const double * prev = q.data() + static_cast<size_t>(p) * rows;
                double dot = 0.0;
                for (uint32_t i = 0; i < rows; ++i) dot += prev[i] * col[i];
                for (uint32_t i = 0; i < rows; ++i) col[i] -= dot * prev[i];
            }
        }
        double norm2 = 0.0;
        for (uint32_t i = 0; i < rows; ++i) norm2 += col[i] * col[i];
        if (!(norm2 > 1e-24)) {
            bool found = false;
            for (uint32_t attempt = 0; attempt < rows && !found; ++attempt) {
                const uint32_t idx = (c + attempt) % rows;
                std::fill(col, col + rows, 0.0);
                col[idx] = 1.0;
                for (int pass = 0; pass < 2; ++pass) {
                    for (uint32_t p = 0; p < c; ++p) {
                        const double * prev = q.data() + static_cast<size_t>(p) * rows;
                        double dot = 0.0;
                        for (uint32_t i = 0; i < rows; ++i) dot += prev[i] * col[i];
                        for (uint32_t i = 0; i < rows; ++i) col[i] -= dot * prev[i];
                    }
                }
                norm2 = 0.0;
                for (uint32_t i = 0; i < rows; ++i) norm2 += col[i] * col[i];
                if (norm2 > 1e-24) found = true;
            }
        }
        if (norm2 > 0.0) {
            const double inv = 1.0 / std::sqrt(norm2);
            for (uint32_t i = 0; i < rows; ++i) col[i] *= inv;
        } else {
            std::fill(col, col + rows, 0.0);
        }
    }
}

// Cyclic Jacobi eigendecomposition of a symmetric n x n matrix (row-major).
// On return evals[j] corresponds to eigenvector column j stored in
// V[row*n + j].
void jacobi_eigen_sym(
        std::vector<double> & a,
        uint32_t n,
        std::vector<double> & evals,
        std::vector<double> & V) {
    V.assign(static_cast<size_t>(n) * n, 0.0);
    for (uint32_t i = 0; i < n; ++i) V[i * n + i] = 1.0;
    for (uint32_t sweep = 0; sweep < 128; ++sweep) {
        double off = 0.0;
        double diag = 0.0;
        for (uint32_t p = 0; p < n; ++p) {
            diag += a[p * n + p] * a[p * n + p];
            for (uint32_t q = p + 1; q < n; ++q) {
                off += a[p * n + q] * a[p * n + q];
            }
        }
        if (off <= 1e-30 * (diag + 1e-300) || off == 0.0) break;
        for (uint32_t p = 0; p + 1 < n; ++p) {
            for (uint32_t q = p + 1; q < n; ++q) {
                const double apq = a[p * n + q];
                if (std::fabs(apq) <= 1e-300) continue;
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

// Weighted randomized SVD basis of rows x P matrix T (float) with row scales
// rw (double, sqrt(weight/mean_weight)). Produces up to `want_rank` factors:
//   u: tokens x r_out row-major (already multiplied by singular values and
//      divided by rw, i.e. factors in the unscaled T domain)
//   v: r_out x P row-major (right singular vectors)
void compute_svd_basis(
        const std::vector<float> & T,
        uint32_t tokens,
        uint32_t P,
        const std::vector<double> & rw,
        uint32_t want_rank,
        uint32_t oversample,
        uint32_t power_iters,
        uint64_t seed,
        std::vector<float> & u_out,
        std::vector<float> & v_out,
        uint32_t & r_out) {
    u_out.clear();
    v_out.clear();
    r_out = 0;
    const uint32_t min_dim = std::min(tokens, P);
    if (want_rank == 0 || min_dim == 0) return;
    const uint32_t k = std::min<uint32_t>(want_rank + oversample, min_dim);
    if (k == 0) return;

    std::vector<double> Y(static_cast<size_t>(tokens) * P, 0.0);
    for (uint32_t i = 0; i < tokens; ++i) {
        const double s = rw.empty() ? 1.0 : rw[i];
        for (uint32_t j = 0; j < P; ++j) {
            Y[static_cast<size_t>(i) * P + j] =
                static_cast<double>(T[static_cast<size_t>(i) * P + j]) * s;
        }
    }

    std::vector<double> Omega(static_cast<size_t>(P) * k, 0.0);
    for (uint32_t j = 0; j < P; ++j) {
        for (uint32_t c = 0; c < k; ++c) {
            const uint64_t idx = static_cast<uint64_t>(j) * 1000003ULL +
                                 static_cast<uint64_t>(c) + 1ULL;
            Omega[static_cast<size_t>(j) * k + c] = det_uniform(seed, idx);
        }
    }

    // Y0 = Y * Omega, column-major k x tokens.
    std::vector<double> Y0(static_cast<size_t>(k) * tokens, 0.0);
    for (uint32_t c = 0; c < k; ++c) {
        double * col = Y0.data() + static_cast<size_t>(c) * tokens;
        for (uint32_t i = 0; i < tokens; ++i) {
            double acc = 0.0;
            const double * yrow = Y.data() + static_cast<size_t>(i) * P;
            for (uint32_t j = 0; j < P; ++j) {
                acc += yrow[j] * Omega[static_cast<size_t>(j) * k + c];
            }
            col[i] = acc;
        }
    }

    std::vector<double> Q(static_cast<size_t>(k) * tokens, 0.0);
    std::vector<double> Z;
    std::vector<double> W;
    for (uint32_t iter = 0; iter < power_iters; ++iter) {
        Q = Y0;
        orthonormalize_columns(Q, tokens, k);
        Z.assign(static_cast<size_t>(k) * P, 0.0);
        for (uint32_t c = 0; c < k; ++c) {
            const double * qcol = Q.data() + static_cast<size_t>(c) * tokens;
            double * zcol = Z.data() + static_cast<size_t>(c) * P;
            for (uint32_t j = 0; j < P; ++j) {
                double acc = 0.0;
                for (uint32_t i = 0; i < tokens; ++i) {
                    acc += static_cast<double>(Y[static_cast<size_t>(i) * P + j]) * qcol[i];
                }
                zcol[j] = acc;
            }
        }
        W.assign(static_cast<size_t>(k) * tokens, 0.0);
        for (uint32_t c = 0; c < k; ++c) {
            const double * zcol = Z.data() + static_cast<size_t>(c) * P;
            double * wcol = W.data() + static_cast<size_t>(c) * tokens;
            for (uint32_t i = 0; i < tokens; ++i) {
                double acc = 0.0;
                const double * yrow = Y.data() + static_cast<size_t>(i) * P;
                for (uint32_t j = 0; j < P; ++j) acc += yrow[j] * zcol[j];
                wcol[i] = acc;
            }
        }
        Y0.swap(W);
    }
    Q = Y0;
    orthonormalize_columns(Q, tokens, k);

    // B = Q^T Y (k x P row-major).
    std::vector<double> B(static_cast<size_t>(k) * P, 0.0);
    for (uint32_t c = 0; c < k; ++c) {
        const double * qcol = Q.data() + static_cast<size_t>(c) * tokens;
        for (uint32_t j = 0; j < P; ++j) {
            double acc = 0.0;
            for (uint32_t i = 0; i < tokens; ++i) {
                acc += qcol[i] * static_cast<double>(Y[static_cast<size_t>(i) * P + j]);
            }
            B[static_cast<size_t>(c) * P + j] = acc;
        }
    }

    std::vector<double> G(static_cast<size_t>(k) * k, 0.0);
    for (uint32_t a = 0; a < k; ++a) {
        for (uint32_t b = a; b < k; ++b) {
            double acc = 0.0;
            const double * ba = B.data() + static_cast<size_t>(a) * P;
            const double * bb = B.data() + static_cast<size_t>(b) * P;
            for (uint32_t j = 0; j < P; ++j) acc += ba[j] * bb[j];
            G[static_cast<size_t>(a) * k + b] = acc;
            G[static_cast<size_t>(b) * k + a] = acc;
        }
    }
    std::vector<double> evals;
    std::vector<double> V;
    jacobi_eigen_sym(G, k, evals, V);

    std::vector<uint32_t> order(k);
    for (uint32_t i = 0; i < k; ++i) order[i] = i;
    std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
        if (evals[a] > evals[b]) return true;
        if (evals[a] < evals[b]) return false;
        return a < b;
    });

    r_out = std::min(want_rank, k);
    u_out.assign(static_cast<size_t>(tokens) * r_out, 0.0f);
    v_out.assign(static_cast<size_t>(r_out) * P, 0.0f);
    std::vector<double> vrow(P, 0.0);
    for (uint32_t c = 0; c < r_out; ++c) {
        const uint32_t eig = order[c];
        const double lambda = evals[eig];
        const double s = lambda > 0.0 ? std::sqrt(lambda) : 0.0;
        if (s > 0.0) {
            for (uint32_t j = 0; j < P; ++j) {
                double acc = 0.0;
                for (uint32_t a = 0; a < k; ++a) {
                    acc += B[static_cast<size_t>(a) * P + j] *
                           V[static_cast<size_t>(a) * k + eig];
                }
                vrow[j] = acc / s;
            }
        } else {
            std::fill(vrow.begin(), vrow.end(), 0.0);
        }
        for (uint32_t j = 0; j < P; ++j) {
            v_out[static_cast<size_t>(c) * P + j] = static_cast<float>(vrow[j]);
        }
        for (uint32_t i = 0; i < tokens; ++i) {
            double acc = 0.0;
            for (uint32_t a = 0; a < k; ++a) {
                acc += Q[static_cast<size_t>(a) * tokens + i] *
                       V[static_cast<size_t>(a) * k + eig];
            }
            const double scale = rw.empty() ? 1.0 : rw[i];
            const double val = (acc * s) / scale;
            u_out[static_cast<size_t>(i) * r_out + c] = static_cast<float>(val);
        }
    }
}

// -----------------------------------------------------------------------------
// Residual scalar quantization
// -----------------------------------------------------------------------------

constexpr double kNormEps = 1e-30;

uint32_t qmax_for_bits(uint8_t bits) {
    if (bits == 0) return 0;
    return (1u << (static_cast<unsigned>(bits) - 1u)) - 1u;
}

int quantize_scalar(float v, float scale, uint32_t qmax) {
    if (!(scale > 0.0f) || qmax == 0) return 0;
    const double x = (static_cast<double>(v) / static_cast<double>(scale)) *
                     static_cast<double>(qmax);
    long q = std::lround(x);
    if (q > static_cast<long>(qmax)) q = static_cast<long>(qmax);
    if (q < -static_cast<long>(qmax)) q = -static_cast<long>(qmax);
    return static_cast<int>(q);
}

float dequant_scalar(int q, uint32_t qmax, float scale) {
    if (qmax == 0 || scale == 0.0f) return 0.0f;
    return (static_cast<float>(q) / static_cast<float>(qmax)) * scale;
}

void pack_codes(
        std::vector<uint8_t> & out,
        const std::vector<int32_t> & qcodes,
        uint32_t count,
        uint8_t bits,
        uint32_t qmax) {
    const size_t start = out.size();
    const size_t bytes = static_cast<size_t>(count) * bits / 8u;
    out.resize(start + bytes, 0u);
    for (uint32_t j = 0; j < count; ++j) {
        const uint32_t code = static_cast<uint32_t>(qcodes[j] + static_cast<int32_t>(qmax));
        const uint32_t start_bit = j * bits;
        for (uint32_t b = 0; b < bits; ++b) {
            if ((code >> b) & 1u) {
                const uint32_t bit = start_bit + b;
                out[start + (bit >> 3)] |= static_cast<uint8_t>(1u << (bit & 7u));
            }
        }
    }
}

uint32_t read_code(const uint8_t * bytes, uint32_t j, uint8_t bits) {
    uint32_t code = 0;
    const uint32_t start_bit = j * bits;
    for (uint32_t b = 0; b < bits; ++b) {
        const uint32_t bit = start_bit + b;
        if (bytes[bit >> 3] & static_cast<uint8_t>(1u << (bit & 7u))) {
            code |= (1u << b);
        }
    }
    return code;
}

// -----------------------------------------------------------------------------
// Header / wire verification
// -----------------------------------------------------------------------------

constexpr uint8_t kCodecCompressed = 0;
constexpr uint8_t kCodecRaw        = 1;
constexpr uint8_t kFlagSpectral    = 0x01;
constexpr uint8_t kFlagWeighted    = 0x02;

struct HeaderInfo {
    uint8_t  codec = 0;
    uint8_t  flags = 0;
    uint32_t tokens = 0;
    uint32_t dim = 0;
    uint32_t padded_dim = 0;
    uint32_t block_size = 0;
    uint32_t rank = 0;
    uint8_t  bits = 0;
    uint8_t  fallback = 0;
    uint64_t payload_bytes = 0;
    uint64_t uncompressed_bytes = 0;
    uint64_t checksum = 0;
    uint8_t  sha[32];
};

uint64_t wire_checksum(const uint8_t * header, const uint8_t * payload) {
    uint64_t h = kFnvOffset;
    h = fnv_update(h, header, 48);
    h = fnv_update(h, header + 56, 8);
    h = fnv_update(h, payload, static_cast<size_t>(load_u64(header + 32)));
    return h;
}

void compute_sha256_header_payload(
        const uint8_t * header,
        const uint8_t * payload,
        uint8_t out[32]) {
    Sha256Ctx ctx;
    sha256_init(ctx);
    sha256_update(ctx, header, 64);
    sha256_update(ctx, payload, static_cast<size_t>(load_u64(header + 32)));
    sha256_final(ctx, out);
}

bool block_size_valid(uint32_t B) {
    return B == 8u || B == 16u || B == 32u || B == 64u;
}

bool bits_valid(uint8_t bits) {
    return bits == 0u || (bits >= 2u && bits <= 8u);
}

uint32_t ceil_padded_dim(uint32_t dim, uint32_t B) {
    return ((dim + B - 1u) / B) * B;
}

AstrStatus validate_header_semantics(
        const uint8_t * wire,
        size_t wire_len,
        HeaderInfo & h,
        bool & compressed_payload_ok) {
    compressed_payload_ok = false;
    if (wire_len < kAstrHeaderBytes) return AstrStatus::TruncatedWire;
    if (load_u32(wire + 28) != kAstrHeaderBytes) return AstrStatus::MalformedHeader;
    if (load_u16(wire + 26) != 0u) return AstrStatus::MalformedHeader;
    if (load_u64(wire + 56) != 0u) return AstrStatus::MalformedHeader;
    h.codec = wire[6];
    h.flags = wire[7];
    h.tokens = load_u32(wire + 8);
    h.dim = load_u32(wire + 12);
    h.padded_dim = load_u32(wire + 16);
    h.block_size = load_u16(wire + 20);
    h.rank = load_u16(wire + 22);
    h.bits = wire[24];
    h.fallback = wire[25];
    h.payload_bytes = load_u64(wire + 32);
    h.uncompressed_bytes = load_u64(wire + 40);
    h.checksum = load_u64(wire + 48);
    std::memcpy(h.sha, wire + 64, 32);

    if (h.codec != kCodecCompressed && h.codec != kCodecRaw) {
        return AstrStatus::UnsupportedCodec;
    }
    if ((h.flags & ~(kFlagSpectral | kFlagWeighted)) != 0u) {
        return AstrStatus::MalformedHeader;
    }
    if (h.tokens == 0u || h.dim == 0u) return AstrStatus::MalformedHeader;
    if (h.tokens > kAstrMaxTokens || h.dim > kAstrMaxDim) {
        return AstrStatus::OverflowLimit;
    }
    const uint64_t elems = static_cast<uint64_t>(h.tokens) * h.dim;
    if (elems > kAstrMaxElements) return AstrStatus::OverflowLimit;
    const uint64_t raw_bytes = elems * 4ULL;
    if (h.uncompressed_bytes != raw_bytes) return AstrStatus::MalformedHeader;
    if (h.fallback > 5u) return AstrStatus::MalformedHeader;

    if (h.codec == kCodecRaw) {
        if (h.flags != 0u || h.padded_dim != h.dim ||
            h.block_size != 0u || h.rank != 0u || h.bits != 0u) {
            return AstrStatus::MalformedHeader;
        }
        if (h.payload_bytes != raw_bytes) return AstrStatus::PayloadSizeMismatch;
        if (wire_len != kAstrHeaderBytes + raw_bytes) return AstrStatus::PayloadSizeMismatch;
        return AstrStatus::Ok;
    }

    // Compressed.
    if ((h.flags & kFlagSpectral) == 0u) return AstrStatus::MalformedHeader;
    if (!block_size_valid(h.block_size)) return AstrStatus::MalformedHeader;
    if (!bits_valid(h.bits)) return AstrStatus::MalformedHeader;
    const uint32_t expected_padded = ceil_padded_dim(h.dim, h.block_size);
    if (h.padded_dim != expected_padded) return AstrStatus::MalformedHeader;
    if (h.rank > kAstrMaxRank) return AstrStatus::MalformedHeader;
    if (h.rank > h.tokens || h.rank > h.padded_dim) {
        return AstrStatus::DimensionMismatch;
    }
    if (h.fallback != 0u) return AstrStatus::MalformedHeader;
    const uint32_t n_chunks = h.padded_dim / h.block_size;
    uint64_t expected = static_cast<uint64_t>(h.tokens) * h.rank * 4ULL +
                        static_cast<uint64_t>(h.rank) * h.padded_dim * 4ULL;
    if (h.bits > 0u) {
        const uint64_t chunk_bytes = static_cast<uint64_t>(h.block_size) * h.bits / 8ULL;
        expected += static_cast<uint64_t>(h.tokens) * n_chunks * (4ULL + chunk_bytes);
    }
    if (expected != h.payload_bytes) return AstrStatus::PayloadSizeMismatch;
    if (wire_len != kAstrHeaderBytes + h.payload_bytes) return AstrStatus::PayloadSizeMismatch;
    compressed_payload_ok = true;
    return AstrStatus::Ok;
}

AstrStatus verify_wire(
        const uint8_t * wire,
        size_t wire_len,
        HeaderInfo & h,
        size_t & payload_offset) {
    if (wire == nullptr && wire_len > 0) return AstrStatus::InvalidArgument;
    if (wire_len == 0) return AstrStatus::TruncatedWire;
    if (wire_len < 4) return AstrStatus::TruncatedWire;
    static const uint8_t kMagic[4] = { 'A', 'S', 'T', 'R' };
    if (std::memcmp(wire, kMagic, 4) != 0) return AstrStatus::BadMagic;
    if (wire_len < kAstrHeaderBytes) return AstrStatus::TruncatedWire;
    if (load_u16(wire + 4) != kAstrWireVersion) return AstrStatus::UnsupportedVersion;
    const uint64_t declared_payload = load_u64(wire + 32);
    const size_t avail_payload = wire_len - kAstrHeaderBytes;
    if (declared_payload > static_cast<uint64_t>(avail_payload)) {
        return AstrStatus::TruncatedWire;
    }
    if (declared_payload < static_cast<uint64_t>(avail_payload)) {
        return AstrStatus::PayloadSizeMismatch;
    }
    const uint8_t * payload = wire + kAstrHeaderBytes;
    const uint64_t stored_checksum = load_u64(wire + 48);
    if (wire_checksum(wire, payload) != stored_checksum) {
        return AstrStatus::ChecksumMismatch;
    }
    uint8_t digest[32];
    compute_sha256_header_payload(wire, payload, digest);
    if (std::memcmp(digest, wire + 64, 32) != 0) {
        return AstrStatus::ShaMismatch;
    }
    bool compressed_ok = false;
    const AstrStatus st = validate_header_semantics(wire, wire_len, h, compressed_ok);
    if (st != AstrStatus::Ok) return st;
    payload_offset = kAstrHeaderBytes;
    return AstrStatus::Ok;
}

// -----------------------------------------------------------------------------
// Config validation and block diagnostics
// -----------------------------------------------------------------------------

bool config_valid(const AstrConfig & cfg) {
    if (cfg.max_rank > kAstrMaxRank) return false;
    if (cfg.min_rank > cfg.max_rank) return false;
    if (!cfg.enforce_error_budget && !(cfg.target_ratio > 1.0)) return false;
    if (cfg.enforce_error_budget) {
        if (!std::isfinite(cfg.max_rel_error) ||
            cfg.max_rel_error < 0.0 || cfg.max_rel_error > 1.0) {
            return false;
        }
    }
    if (!std::isfinite(cfg.target_ratio) || cfg.target_ratio < 0.0) return false;
    if (cfg.target_ratio > 0.0 && cfg.target_ratio <= 1.0) return false;
    if (cfg.target_ratio > 1e9) return false;
    if (!std::isfinite(cfg.outlier_score_threshold) ||
        cfg.outlier_score_threshold < 0.0) return false;
    if (!std::isfinite(cfg.high_entropy_bits) ||
        cfg.high_entropy_bits < 0.0 || cfg.high_entropy_bits > 8.0) {
        return false;
    }
    if (cfg.block_sizes.empty() || cfg.block_sizes.size() > 16) return false;
    for (uint32_t B : cfg.block_sizes) {
        if (!block_size_valid(B)) return false;
    }
    if (cfg.bit_ladder.empty() || cfg.bit_ladder.size() > 16) return false;
    for (uint8_t bits : cfg.bit_ladder) {
        if (!bits_valid(bits)) return false;
    }
    if (cfg.svd_oversample > kAstrMaxOversample) return false;
    if (cfg.svd_power_iters > kAstrMaxPowerIters) return false;
    return true;
}

void compute_outlier_and_entropy(
        const float * block,
        uint64_t elems,
        double & outlier_score,
        double & byte_entropy) {
    double max_abs = 0.0;
    double sum_sq = 0.0;
    uint64_t hist[256];
    std::memset(hist, 0, sizeof(hist));
    for (uint64_t e = 0; e < elems; ++e) {
        const float v = block[e];
        const double av = std::fabs(static_cast<double>(v));
        if (av > max_abs) max_abs = av;
        sum_sq += static_cast<double>(v) * static_cast<double>(v);
        uint32_t bits = 0;
        std::memcpy(&bits, &v, sizeof(bits));
        for (int b = 0; b < 4; ++b) {
            hist[(bits >> (8 * b)) & 0xFFu] += 1;
        }
    }
    outlier_score = 0.0;
    if (elems > 1 && max_abs > 0.0) {
        double trimmed = sum_sq - max_abs * max_abs;
        if (trimmed < 0.0) trimmed = 0.0;
        const double denom = std::sqrt(trimmed / static_cast<double>(elems - 1));
        if (denom <= kNormEps * max_abs) {
            outlier_score = 1e12;
        } else {
            outlier_score = max_abs / denom;
        }
    }
    const double total_bytes = static_cast<double>(elems) * 4.0;
    byte_entropy = 0.0;
    if (total_bytes > 0.0) {
        for (int i = 0; i < 256; ++i) {
            if (hist[i] == 0) continue;
            const double p = static_cast<double>(hist[i]) / total_bytes;
            byte_entropy -= p * (std::log(p) / std::log(2.0));
        }
    }
}

double relative_error(double num, double den) {
    if (den <= kNormEps * kNormEps) {
        return (num <= kNormEps * kNormEps) ? 0.0 : 1.0;
    }
    return std::sqrt(num / den);
}

// -----------------------------------------------------------------------------
// Candidate evaluation / payload building
// -----------------------------------------------------------------------------

struct EvalResult {
    double weighted_error = 0.0;
    double unweighted_error = 0.0;
};

EvalResult evaluate_candidate(
        const float * A,
        uint32_t tokens,
        uint32_t dim,
        const std::vector<float> & T,
        const std::vector<float> & L,
        uint32_t P,
        uint32_t B,
        uint8_t bits,
        const std::vector<double> & wnorm,
        bool weighted,
        double den_w,
        double den_un,
        spectral_kernels::Kernel kernel) {
    const uint32_t n_chunks = P / B;
    const uint32_t qmax = qmax_for_bits(bits);
    std::vector<float> chunk(B, 0.0f);
    double num_w = 0.0;
    double num_un = 0.0;
    for (uint32_t i = 0; i < tokens; ++i) {
        for (uint32_t c = 0; c < n_chunks; ++c) {
            const uint32_t base = c * B;
            if (bits > 0u) {
                float scale = 0.0f;
                for (uint32_t jj = 0; jj < B; ++jj) {
                    const uint32_t col = base + jj;
                    const float e = T[static_cast<size_t>(i) * P + col] -
                                    L[static_cast<size_t>(i) * P + col];
                    const float ae = std::fabs(e);
                    if (ae > scale) scale = ae;
                }
                for (uint32_t jj = 0; jj < B; ++jj) {
                    const uint32_t col = base + jj;
                    const float e = T[static_cast<size_t>(i) * P + col] -
                                    L[static_cast<size_t>(i) * P + col];
                    const int q = quantize_scalar(e, scale, qmax);
                    const float val = dequant_scalar(q, qmax, scale);
                    chunk[jj] = L[static_cast<size_t>(i) * P + col] + val;
                }
            } else {
                for (uint32_t jj = 0; jj < B; ++jj) {
                    const uint32_t col = base + jj;
                    chunk[jj] = L[static_cast<size_t>(i) * P + col];
                }
            }
            wht_inplace_dispatch(chunk.data(), B, kernel);
            for (uint32_t jj = 0; jj < B; ++jj) {
                const uint32_t col = base + jj;
                if (col >= dim) break;
                const double orig = static_cast<double>(A[static_cast<size_t>(i) * dim + col]);
                const double recon = static_cast<double>(chunk[jj]);
                const double d = orig - recon;
                num_un += d * d;
                if (weighted) num_w += wnorm[i] * d * d;
            }
        }
    }
    EvalResult r;
    r.unweighted_error = relative_error(num_un, den_un);
    r.weighted_error = weighted ? relative_error(num_w, den_w) : r.unweighted_error;
    return r;
}

void append_compressed_payload(
        std::vector<uint8_t> & payload,
        const std::vector<float> & T,
        const std::vector<float> & L,
        const std::vector<float> & u,
        const std::vector<float> & v,
        uint32_t u_stride,
        uint32_t tokens,
        uint32_t P,
        uint32_t B,
        uint32_t rank,
        uint8_t bits) {
    payload.clear();
    const uint32_t n_chunks = P / B;
    const uint64_t expected = static_cast<uint64_t>(tokens) * rank * 4ULL +
                              static_cast<uint64_t>(rank) * P * 4ULL +
                              (bits > 0u
                                   ? static_cast<uint64_t>(tokens) * n_chunks *
                                         (4ULL + static_cast<uint64_t>(B) * bits / 8ULL)
                                   : 0ULL);
    payload.reserve(static_cast<size_t>(expected));
    for (uint32_t i = 0; i < tokens; ++i) {
        for (uint32_t k = 0; k < rank; ++k) {
            push_f32(payload, u[static_cast<size_t>(i) * u_stride + k]);
        }
    }
    for (uint32_t k = 0; k < rank; ++k) {
        for (uint32_t j = 0; j < P; ++j) {
            push_f32(payload, v[static_cast<size_t>(k) * P + j]);
        }
    }
    if (bits > 0u) {
        const uint32_t qmax = qmax_for_bits(bits);
        std::vector<int32_t> qcodes(B, 0);
        for (uint32_t i = 0; i < tokens; ++i) {
            for (uint32_t c = 0; c < n_chunks; ++c) {
                const uint32_t base = c * B;
                float scale = 0.0f;
                for (uint32_t jj = 0; jj < B; ++jj) {
                    const uint32_t col = base + jj;
                    const float e = T[static_cast<size_t>(i) * P + col] -
                                    L[static_cast<size_t>(i) * P + col];
                    const float ae = std::fabs(e);
                    if (ae > scale) scale = ae;
                }
                push_f32(payload, scale);
                for (uint32_t jj = 0; jj < B; ++jj) {
                    const uint32_t col = base + jj;
                    const float e = T[static_cast<size_t>(i) * P + col] -
                                    L[static_cast<size_t>(i) * P + col];
                    qcodes[jj] = quantize_scalar(e, scale, qmax);
                }
                pack_codes(payload, qcodes, B, bits, qmax);
            }
        }
    }
}

void append_raw_payload(std::vector<uint8_t> & payload, const float * block, uint64_t elems) {
    payload.clear();
    payload.reserve(static_cast<size_t>(elems * 4ULL));
    for (uint64_t e = 0; e < elems; ++e) {
        push_f32(payload, block[e]);
    }
}

void build_wire_from_payload(
        std::vector<uint8_t> & out,
        uint8_t codec,
        uint8_t flags,
        uint32_t tokens,
        uint32_t dim,
        uint32_t padded_dim,
        uint32_t block_size,
        uint32_t rank,
        uint8_t bits,
        uint8_t fallback_reason,
        const std::vector<uint8_t> & payload) {
    const uint64_t uncompressed = static_cast<uint64_t>(tokens) * dim * 4ULL;
    std::vector<uint8_t> header;
    header.reserve(kAstrHeaderBytes);
    header.push_back('A'); header.push_back('S');
    header.push_back('T'); header.push_back('R');
    push_u16(header, kAstrWireVersion);
    header.push_back(codec);
    header.push_back(flags);
    push_u32(header, tokens);
    push_u32(header, dim);
    push_u32(header, padded_dim);
    push_u16(header, static_cast<uint16_t>(block_size));
    push_u16(header, static_cast<uint16_t>(rank));
    header.push_back(bits);
    header.push_back(fallback_reason);
    push_u16(header, 0u); // reserved0
    push_u32(header, static_cast<uint32_t>(kAstrHeaderBytes));
    push_u64(header, static_cast<uint64_t>(payload.size()));
    push_u64(header, uncompressed);
    // Placeholder checksum (offset 48), reserved1, placeholder SHA (offset 64).
    push_u64(header, 0u);
    push_u64(header, 0u);
    header.resize(kAstrHeaderBytes, 0u);

    const uint64_t checksum = wire_checksum(header.data(), payload.data());
    for (int i = 0; i < 8; ++i) {
        header[48 + i] = static_cast<uint8_t>((checksum >> (8 * i)) & 0xFFu);
    }
    uint8_t sha[32];
    compute_sha256_header_payload(header.data(), payload.data(), sha);
    std::memcpy(header.data() + 64, sha, 32);

    out.clear();
    out.reserve(kAstrHeaderBytes + payload.size());
    out.insert(out.end(), header.begin(), header.end());
    out.insert(out.end(), payload.begin(), payload.end());
}

struct Candidate {
    bool valid = false;
    bool raw = false;
    uint32_t block_size = 0;
    uint32_t rank = 0;
    uint32_t bits = 0;
    uint32_t padded_dim = 0;
    double err_w = 0.0;
    double err_u = 0.0;
    double ratio = 0.0;
    uint64_t payload_bytes = 0;
    uint64_t wire_bytes = 0;
    AstrFallbackReason fallback = AstrFallbackReason::None;
    std::vector<uint8_t> payload;
};

bool candidate_better(const Candidate & candidate, const Candidate & best, bool ratio_mode) {
    if (!best.valid) return true;
    if (ratio_mode) {
        if (candidate.err_w < best.err_w) return true;
        if (candidate.err_w > best.err_w) return false;
        if (candidate.wire_bytes < best.wire_bytes) return true;
        if (candidate.wire_bytes > best.wire_bytes) return false;
    } else {
        if (candidate.wire_bytes < best.wire_bytes) return true;
        if (candidate.wire_bytes > best.wire_bytes) return false;
        if (candidate.err_w < best.err_w) return true;
        if (candidate.err_w > best.err_w) return false;
    }
    if (candidate.block_size != best.block_size) return candidate.block_size < best.block_size;
    if (candidate.rank != best.rank) return candidate.rank < best.rank;
    return candidate.bits < best.bits;
}

// -----------------------------------------------------------------------------
// Decode payload
// -----------------------------------------------------------------------------

AstrStatus decode_compressed_payload(
        const HeaderInfo & h,
        const uint8_t * payload,
        size_t payload_len,
        std::vector<float> & out,
        spectral_kernels::Kernel kernel) {
    const uint32_t tokens = h.tokens;
    const uint32_t dim = h.dim;
    const uint32_t P = h.padded_dim;
    const uint32_t B = h.block_size;
    const uint32_t rank = h.rank;
    const uint8_t bits = h.bits;
    const uint32_t n_chunks = P / B;
    const uint32_t chunk_bytes = static_cast<uint32_t>(static_cast<uint64_t>(B) * bits / 8ULL);
    const uint32_t qmax = qmax_for_bits(bits);

    const uint8_t * p = payload;
    const uint8_t * const end = payload + payload_len;
    auto read_f32 = [&](float & value) -> bool {
        if (static_cast<size_t>(end - p) < 4) return false;
        value = load_f32(p);
        p += 4;
        return true;
    };

    std::vector<float> u(static_cast<size_t>(tokens) * rank, 0.0f);
    for (size_t i = 0; i < u.size(); ++i) {
        if (!read_f32(u[i])) return AstrStatus::MalformedPayload;
        if (!std::isfinite(u[i])) return AstrStatus::DecodeNonFinite;
    }
    std::vector<float> v(static_cast<size_t>(rank) * P, 0.0f);
    for (size_t i = 0; i < v.size(); ++i) {
        if (!read_f32(v[i])) return AstrStatus::MalformedPayload;
        if (!std::isfinite(v[i])) return AstrStatus::DecodeNonFinite;
    }

    out.assign(static_cast<size_t>(tokens) * dim, 0.0f);
    std::vector<float> chunk(B, 0.0f);
    std::vector<int32_t> qcodes(B, 0);
    for (uint32_t i = 0; i < tokens; ++i) {
        for (uint32_t c = 0; c < n_chunks; ++c) {
            const uint32_t base = c * B;
            float scale = 0.0f;
            if (bits > 0u) {
                if (!read_f32(scale)) return AstrStatus::MalformedPayload;
                if (!std::isfinite(scale)) return AstrStatus::DecodeNonFinite;
                if (scale < 0.0f) return AstrStatus::MalformedPayload;
                if (static_cast<size_t>(end - p) < chunk_bytes) {
                    return AstrStatus::MalformedPayload;
                }
                for (uint32_t jj = 0; jj < B; ++jj) {
                    const uint32_t code = read_code(p, jj, bits);
                    if (code > 2u * qmax) return AstrStatus::MalformedPayload;
                    const int q = static_cast<int>(code) - static_cast<int>(qmax);
                    if (scale == 0.0f && q != 0) return AstrStatus::MalformedPayload;
                    qcodes[jj] = q;
                }
                p += chunk_bytes;
            }
            for (uint32_t jj = 0; jj < B; ++jj) {
                const uint32_t col = base + jj;
                float acc = 0.0f;
                for (uint32_t k = 0; k < rank; ++k) {
                    acc = acc + u[static_cast<size_t>(i) * rank + k] *
                                v[static_cast<size_t>(k) * P + col];
                }
                if (bits > 0u) {
                    const float val = dequant_scalar(qcodes[jj], qmax, scale);
                    chunk[jj] = acc + val;
                } else {
                    chunk[jj] = acc;
                }
            }
            wht_inplace_dispatch(chunk.data(), B, kernel);
            for (uint32_t jj = 0; jj < B; ++jj) {
                const uint32_t col = base + jj;
                if (col >= dim) break;
                const float val = chunk[jj];
                if (!std::isfinite(val)) return AstrStatus::DecodeNonFinite;
                out[static_cast<size_t>(i) * dim + col] = val;
            }
        }
    }
    if (p != end) return AstrStatus::MalformedPayload;
    return AstrStatus::Ok;
}

} // namespace

// -----------------------------------------------------------------------------
// Public hash helpers
// -----------------------------------------------------------------------------

uint64_t astr_fnv1a64(const uint8_t * data, size_t len) {
    if (data == nullptr && len > 0) return 0;
    return fnv_update(kFnvOffset, data, len);
}

void astr_sha256(const uint8_t * data, size_t len, uint8_t out[32]) {
    Sha256Ctx ctx;
    sha256_init(ctx);
    if (data != nullptr && len > 0) sha256_update(ctx, data, len);
    sha256_final(ctx, out);
}

std::string astr_sha256_hex(const uint8_t * data, size_t len) {
    uint8_t digest[32];
    astr_sha256(data, len, digest);
    return hex_of(digest, 32);
}

bool astr_config_valid(const AstrConfig & cfg) {
    return config_valid(cfg);
}

// -----------------------------------------------------------------------------
// Compress
// -----------------------------------------------------------------------------

int32_t astr_kv_compress(
        const float * block,
        uint32_t tokens,
        uint32_t dim,
        const float * weights,
        const AstrConfig & cfg,
        std::vector<uint8_t> & out,
        AstrStats * stats) {
    return astr_kv_compress_with_kernel(
        block, tokens, dim, weights, cfg, spectral_kernels::Kernel::Auto,
        out, stats);
}

int32_t astr_kv_compress_with_kernel(
        const float * block,
        uint32_t tokens,
        uint32_t dim,
        const float * weights,
        const AstrConfig & cfg,
        spectral_kernels::Kernel kernel,
        std::vector<uint8_t> & out,
        AstrStats * stats) {
    out.clear();
    if (stats != nullptr) *stats = AstrStats{};
    if (!config_valid(cfg)) return static_cast<int32_t>(AstrStatus::InvalidConfig);
    if (block == nullptr) return static_cast<int32_t>(AstrStatus::InvalidArgument);
    if (tokens == 0u || dim == 0u) return static_cast<int32_t>(AstrStatus::EmptyInput);
    if (tokens > kAstrMaxTokens || dim > kAstrMaxDim) {
        return static_cast<int32_t>(AstrStatus::OverflowLimit);
    }
    const uint64_t elems = static_cast<uint64_t>(tokens) * dim;
    if (elems > kAstrMaxElements) {
        return static_cast<int32_t>(AstrStatus::OverflowLimit);
    }

    for (uint64_t e = 0; e < elems; ++e) {
        if (!std::isfinite(block[e])) {
            return static_cast<int32_t>(AstrStatus::NonFiniteInput);
        }
    }

    const bool weighted = (weights != nullptr);
    std::vector<double> wnorm(static_cast<size_t>(tokens), 1.0);
    std::vector<double> rw(static_cast<size_t>(tokens), 1.0);
    if (weighted) {
        double maxw = 0.0;
        double sumw = 0.0;
        for (uint32_t i = 0; i < tokens; ++i) {
            const double w = static_cast<double>(weights[i]);
            if (!std::isfinite(w) || !(w > 0.0)) {
                return static_cast<int32_t>(AstrStatus::InvalidWeights);
            }
            if (w > maxw) maxw = w;
            sumw += w;
        }
        if (!(maxw > 0.0)) return static_cast<int32_t>(AstrStatus::InvalidWeights);
        const double meanw = sumw / static_cast<double>(tokens);
        for (uint32_t i = 0; i < tokens; ++i) {
            const double w = static_cast<double>(weights[i]);
            wnorm[i] = w / maxw;
            double s = std::sqrt(w / meanw);
            if (s < 1e-4) s = 1e-4;
            if (s > 1e4) s = 1e4;
            rw[i] = s;
        }
    }

    double den_un = 0.0;
    double den_w = 0.0;
    for (uint32_t i = 0; i < tokens; ++i) {
        double row_sq = 0.0;
        for (uint32_t j = 0; j < dim; ++j) {
            const double val = static_cast<double>(block[static_cast<size_t>(i) * dim + j]);
            row_sq += val * val;
        }
        den_un += row_sq;
        den_w += wnorm[i] * row_sq;
    }

    double outlier_score = 0.0;
    double byte_entropy = 0.0;
    compute_outlier_and_entropy(block, elems, outlier_score, byte_entropy);

    const uint64_t raw_bytes = elems * 4ULL;
    const uint64_t raw_wire_bytes = kAstrHeaderBytes + raw_bytes;
    const double raw_ratio = static_cast<double>(raw_bytes) /
                             static_cast<double>(raw_wire_bytes);

    AstrStats local;
    local.tokens = tokens;
    local.dim = dim;
    local.weighted = weighted;
    local.outlier_score = outlier_score;
    local.byte_entropy = byte_entropy;
    local.wire_bytes = 0;
    local.payload_bytes = 0;

    auto finish_raw = [&](AstrFallbackReason reason) -> int32_t {
        std::vector<uint8_t> payload;
        append_raw_payload(payload, block, elems);
        build_wire_from_payload(out, kCodecRaw, 0u, tokens, dim, dim, 0u, 0u, 0u,
                                static_cast<uint8_t>(reason), payload);
        local.padded_dim = dim;
        local.rank_used = 0;
        local.block_size = 0;
        local.bits_used = 0;
        local.lossless = true;
        local.spectral_used = false;
        local.weighted = weighted;
        local.error_measured = true;
        local.bound_ok = !cfg.enforce_error_budget || (0.0 <= cfg.max_rel_error);
        local.rel_frobenius_error = 0.0;
        local.unweighted_rel_frobenius_error = 0.0;
        local.wire_bytes = out.size();
        local.payload_bytes = payload.size();
        local.compression_ratio =
            static_cast<double>(raw_bytes) / static_cast<double>(out.size());
        local.fallback_reason = reason;
        if (stats != nullptr) *stats = local;
        return static_cast<int32_t>(AstrStatus::Ok);
    };

    if (cfg.force_lossless) {
        return finish_raw(AstrFallbackReason::ForcedLossless);
    }

    if (cfg.lossless_fallback && cfg.lossless_on_outlier_or_high_entropy &&
        cfg.target_ratio <= 1.0) {
        if (outlier_score > cfg.outlier_score_threshold) {
            return finish_raw(AstrFallbackReason::OutlierScore);
        }
        if (byte_entropy > cfg.high_entropy_bits) {
            return finish_raw(AstrFallbackReason::HighEntropy);
        }
    }

    std::vector<uint32_t> block_sizes = cfg.block_sizes;
    std::sort(block_sizes.begin(), block_sizes.end());
    block_sizes.erase(std::unique(block_sizes.begin(), block_sizes.end()), block_sizes.end());
    std::vector<uint8_t> bit_ladder = cfg.bit_ladder;
    std::sort(bit_ladder.begin(), bit_ladder.end());
    bit_ladder.erase(std::unique(bit_ladder.begin(), bit_ladder.end()), bit_ladder.end());

    const bool ratio_mode = cfg.target_ratio > 1.0;
    Candidate best;
    bool any_error_ok = false;
    bool any_ratio_ok = false;
    bool any_compressed_feasible = false;
    uint32_t candidates_evaluated = 0;

    for (uint32_t B : block_sizes) {
        const uint32_t P = ceil_padded_dim(dim, B);
        std::vector<float> T(static_cast<size_t>(tokens) * P, 0.0f);
        auto fill_T_original = [&]() {
            std::fill(T.begin(), T.end(), 0.0f);
            for (uint32_t i = 0; i < tokens; ++i) {
                for (uint32_t j = 0; j < dim; ++j) {
                    T[static_cast<size_t>(i) * P + j] =
                        block[static_cast<size_t>(i) * dim + j];
                }
            }
        };
        fill_T_original();
        bool bulk_ok = false;
        const size_t total = T.size();
        if (B >= spectral_kernels::kMinFwhtBlock &&
            B <= spectral_kernels::kMaxFwhtBlock &&
            B <= kAstrMaxBlockSize &&
            (B & (B - 1u)) == 0u &&
            total > 0 && total <= spectral_kernels::kMaxElements &&
            (total % B) == 0) {
            spectral_kernels::DispatchReceipt receipt;
            const spectral_kernels::SpectralStatus st = spectral_kernels::fwht(
                T.data(), T.data(), total, B, /*normalize=*/false, kernel,
                &receipt);
            if (st == spectral_kernels::SpectralStatus::Ok) {
                const float inv = 1.0f / std::sqrt(static_cast<float>(B));
                for (float & x : T) x *= inv;
                bulk_ok = true;
            }
        }
        if (!bulk_ok) {
            // Restore the untransformed tensor in case a rejected kernel call
            // wrote into earlier blocks before failing.
            fill_T_original();
            for (uint32_t i = 0; i < tokens; ++i) {
                for (uint32_t c = 0; c < P / B; ++c) {
                    wht_inplace(T.data() + static_cast<size_t>(i) * P + c * B, B);
                }
            }
        }

        const uint32_t rmax = std::min<uint32_t>(
            cfg.max_rank, std::min<uint32_t>(tokens, P));
        if (cfg.min_rank > rmax) continue;
        std::vector<float> u;
        std::vector<float> v;
        uint32_t r_out = 0;
        if (rmax > 0u) {
            compute_svd_basis(T, tokens, P, rw, rmax, cfg.svd_oversample,
                              cfg.svd_power_iters, cfg.seed, u, v, r_out);
        }
        const uint32_t rlimit = std::min(rmax, r_out);
        if (cfg.min_rank > rlimit) continue;

        std::vector<float> L(static_cast<size_t>(tokens) * P, 0.0f);
        if (rlimit > 0u) {
            // L starts at zero; rank loop accumulates one outer product per rank.
            for (uint32_t r = 0; r <= rlimit; ++r) {
                if (r > 0u) {
                    const uint32_t kcol = r - 1u;
                    for (uint32_t i = 0; i < tokens; ++i) {
                        const float uk = u[static_cast<size_t>(i) * r_out + kcol];
                        float * lrow = L.data() + static_cast<size_t>(i) * P;
                        const float * vrow = v.data() + static_cast<size_t>(kcol) * P;
                        for (uint32_t j = 0; j < P; ++j) {
                            lrow[j] = lrow[j] + uk * vrow[j];
                        }
                    }
                }
                if (r < cfg.min_rank) continue;
                for (uint8_t bits : bit_ladder) {
                    const EvalResult ev = evaluate_candidate(
                        block, tokens, dim, T, L, P, B, bits,
                        wnorm, weighted, den_w, den_un, kernel);
                    const uint32_t n_chunks = P / B;
                    const uint64_t payload_bytes =
                        static_cast<uint64_t>(tokens) * r * 4ULL +
                        static_cast<uint64_t>(r) * P * 4ULL +
                        (bits > 0u
                             ? static_cast<uint64_t>(tokens) * n_chunks *
                                   (4ULL + static_cast<uint64_t>(B) * bits / 8ULL)
                             : 0ULL);
                    Candidate cand;
                    cand.raw = false;
                    cand.block_size = B;
                    cand.rank = r;
                    cand.bits = bits;
                    cand.padded_dim = P;
                    cand.err_w = ev.weighted_error;
                    cand.err_u = ev.unweighted_error;
                    cand.payload_bytes = payload_bytes;
                    cand.wire_bytes = kAstrHeaderBytes + payload_bytes;
                    cand.ratio = static_cast<double>(raw_bytes) /
                                 static_cast<double>(cand.wire_bytes);
                    const bool error_ok = !cfg.enforce_error_budget ||
                                          (cand.err_w <= cfg.max_rel_error);
                    const bool ratio_ok = !ratio_mode || (cand.ratio >= cfg.target_ratio);
                    if (error_ok && ratio_ok) {
                        ++candidates_evaluated;
                        if (!cand.raw) any_compressed_feasible = true;
                        if (error_ok) any_error_ok = true;
                        if (ratio_ok) any_ratio_ok = true;
                        if (candidate_better(cand, best, ratio_mode)) {
                            cand.valid = true;
                            append_compressed_payload(
                                cand.payload, T, L, u, v, r_out, tokens, P, B, r, bits);
                            best = std::move(cand);
                        }
                    } else {
                        ++candidates_evaluated;
                        if (error_ok) any_error_ok = true;
                        if (ratio_ok) any_ratio_ok = true;
                    }
                }
            }
        } else {
            // rank range collapses to r == 0 (and min_rank == 0).
            for (uint8_t bits : bit_ladder) {
                const EvalResult ev = evaluate_candidate(
                    block, tokens, dim, T, L, P, B, bits,
                    wnorm, weighted, den_w, den_un, kernel);
                const uint32_t n_chunks = P / B;
                const uint64_t payload_bytes =
                    (bits > 0u
                         ? static_cast<uint64_t>(tokens) * n_chunks *
                               (4ULL + static_cast<uint64_t>(B) * bits / 8ULL)
                         : 0ULL);
                Candidate cand;
                cand.raw = false;
                cand.block_size = B;
                cand.rank = 0;
                cand.bits = bits;
                cand.padded_dim = P;
                cand.err_w = ev.weighted_error;
                cand.err_u = ev.unweighted_error;
                cand.payload_bytes = payload_bytes;
                cand.wire_bytes = kAstrHeaderBytes + payload_bytes;
                cand.ratio = static_cast<double>(raw_bytes) /
                             static_cast<double>(cand.wire_bytes);
                const bool error_ok = !cfg.enforce_error_budget ||
                                      (cand.err_w <= cfg.max_rel_error);
                const bool ratio_ok = !ratio_mode || (cand.ratio >= cfg.target_ratio);
                ++candidates_evaluated;
                if (error_ok) any_error_ok = true;
                if (ratio_ok) any_ratio_ok = true;
                if (error_ok && ratio_ok) {
                    any_compressed_feasible = true;
                    if (candidate_better(cand, best, ratio_mode)) {
                        cand.valid = true;
                        append_compressed_payload(
                            cand.payload, T, L, u, v, r_out, tokens, P, B, 0u, bits);
                        best = std::move(cand);
                    }
                }
            }
        }
    }

    if (cfg.lossless_fallback) {
        Candidate raw;
        raw.raw = true;
        raw.block_size = 0;
        raw.rank = 0;
        raw.bits = 0;
        raw.padded_dim = dim;
        raw.err_w = 0.0;
        raw.err_u = 0.0;
        raw.payload_bytes = raw_bytes;
        raw.wire_bytes = raw_wire_bytes;
        raw.ratio = raw_ratio;
        raw.fallback = AstrFallbackReason::NoFeasibleCandidate;
        const bool error_ok = !cfg.enforce_error_budget || (0.0 <= cfg.max_rel_error);
        const bool ratio_ok = !ratio_mode || (raw_ratio >= cfg.target_ratio);
        ++candidates_evaluated;
        if (error_ok) any_error_ok = true;
        if (ratio_ok) any_ratio_ok = true;
        if (error_ok && ratio_ok) {
            const bool compressed_feasible_before = any_compressed_feasible && best.valid && !best.raw;
            if (candidate_better(raw, best, ratio_mode)) {
                raw.valid = true;
                raw.fallback = compressed_feasible_before
                                   ? AstrFallbackReason::CompressedNotSmaller
                                   : AstrFallbackReason::NoFeasibleCandidate;
                best = std::move(raw);
            }
        }
    }

    if (!best.valid) {
        ++candidates_evaluated;
        AstrStatus st = AstrStatus::ErrorBudgetUnsatisfiable;
        if (ratio_mode) {
            if (!any_ratio_ok) st = AstrStatus::TargetRatioUnsatisfiable;
            else if (!any_error_ok) st = AstrStatus::ErrorBudgetUnsatisfiable;
            else st = AstrStatus::ErrorBudgetUnsatisfiable;
        }
        local.candidates_evaluated = candidates_evaluated;
        if (stats != nullptr) *stats = local;
        return static_cast<int32_t>(st);
    }

    if (best.raw) {
        local.candidates_evaluated = candidates_evaluated;
        std::vector<uint8_t> payload;
        append_raw_payload(payload, block, elems);
        build_wire_from_payload(out, kCodecRaw, 0u, tokens, dim, dim, 0u, 0u, 0u,
                                static_cast<uint8_t>(best.fallback), payload);
        local.padded_dim = dim;
        local.rank_used = 0;
        local.block_size = 0;
        local.bits_used = 0;
        local.lossless = true;
        local.spectral_used = false;
        local.weighted = weighted;
        local.error_measured = true;
        local.bound_ok = !cfg.enforce_error_budget || (0.0 <= cfg.max_rel_error);
        local.rel_frobenius_error = 0.0;
        local.unweighted_rel_frobenius_error = 0.0;
        local.wire_bytes = out.size();
        local.payload_bytes = payload.size();
        local.compression_ratio = static_cast<double>(raw_bytes) /
                                  static_cast<double>(out.size());
        local.fallback_reason = best.fallback;
        if (stats != nullptr) *stats = local;
        return static_cast<int32_t>(AstrStatus::Ok);
    }

    const uint8_t flags = static_cast<uint8_t>(kFlagSpectral |
                                               (weighted ? kFlagWeighted : 0u));
    build_wire_from_payload(out, kCodecCompressed, flags, tokens, dim,
                            best.padded_dim, best.block_size, best.rank, best.bits,
                            0u, best.payload);
    local.padded_dim = best.padded_dim;
    local.rank_used = static_cast<uint16_t>(best.rank);
    local.block_size = static_cast<uint16_t>(best.block_size);
    local.bits_used = static_cast<uint8_t>(best.bits);
    local.lossless = false;
    local.spectral_used = true;
    local.weighted = weighted;
    local.error_measured = true;
    local.bound_ok = !cfg.enforce_error_budget || (best.err_w <= cfg.max_rel_error);
    local.rel_frobenius_error = best.err_w;
    local.unweighted_rel_frobenius_error = best.err_u;
    local.wire_bytes = out.size();
    local.payload_bytes = best.payload.size();
    local.compression_ratio = static_cast<double>(raw_bytes) /
                              static_cast<double>(out.size());
    local.fallback_reason = AstrFallbackReason::None;
    local.candidates_evaluated = candidates_evaluated;
    if (stats != nullptr) *stats = local;
    return static_cast<int32_t>(AstrStatus::Ok);
}

// -----------------------------------------------------------------------------
// Decompress
// -----------------------------------------------------------------------------

int32_t astr_kv_decompress(
        const uint8_t * wire,
        size_t wire_len,
        std::vector<float> & out,
        uint32_t * out_tokens,
        uint32_t * out_dim,
        AstrStats * stats) {
    return astr_kv_decompress_with_kernel(
        wire, wire_len, spectral_kernels::Kernel::Auto, out,
        out_tokens, out_dim, stats);
}

int32_t astr_kv_decompress_with_kernel(
        const uint8_t * wire,
        size_t wire_len,
        spectral_kernels::Kernel kernel,
        std::vector<float> & out,
        uint32_t * out_tokens,
        uint32_t * out_dim,
        AstrStats * stats) {
    out.clear();
    if (stats != nullptr) *stats = AstrStats{};
    if (wire == nullptr && wire_len > 0) {
        return static_cast<int32_t>(AstrStatus::InvalidArgument);
    }
    HeaderInfo h;
    size_t payload_offset = 0;
    const AstrStatus vst = verify_wire(wire, wire_len, h, payload_offset);
    if (vst != AstrStatus::Ok) return static_cast<int32_t>(vst);
    const uint8_t * payload = wire + payload_offset;
    const size_t payload_len = wire_len - payload_offset;

    AstrStats local;
    local.tokens = h.tokens;
    local.dim = h.dim;
    local.padded_dim = h.padded_dim;
    local.rank_used = static_cast<uint16_t>(h.rank);
    local.block_size = static_cast<uint16_t>(h.block_size);
    local.bits_used = h.bits;
    local.lossless = (h.codec == kCodecRaw);
    local.spectral_used = (h.codec == kCodecCompressed);
    local.weighted = ((h.flags & kFlagWeighted) != 0u);
    local.wire_bytes = wire_len;
    local.payload_bytes = h.payload_bytes;
    local.compression_ratio = static_cast<double>(h.uncompressed_bytes) /
                              static_cast<double>(wire_len);
    local.error_measured = false;
    local.bound_ok = false;
    local.rel_frobenius_error = -1.0;
    local.unweighted_rel_frobenius_error = -1.0;
    local.fallback_reason = static_cast<AstrFallbackReason>(h.fallback);

    if (h.codec == kCodecRaw) {
        const uint64_t elems = static_cast<uint64_t>(h.tokens) * h.dim;
        out.resize(static_cast<size_t>(elems));
        for (uint64_t e = 0; e < elems; ++e) {
            const float v = load_f32(payload + e * 4ULL);
            if (!std::isfinite(v)) return static_cast<int32_t>(AstrStatus::DecodeNonFinite);
            out[static_cast<size_t>(e)] = v;
        }
        if (out_tokens != nullptr) *out_tokens = h.tokens;
        if (out_dim != nullptr) *out_dim = h.dim;
        if (stats != nullptr) *stats = local;
        return static_cast<int32_t>(AstrStatus::Ok);
    }

    const AstrStatus dst = decode_compressed_payload(h, payload, payload_len, out, kernel);
    if (dst != AstrStatus::Ok) {
        out.clear();
        return static_cast<int32_t>(dst);
    }
    if (out_tokens != nullptr) *out_tokens = h.tokens;
    if (out_dim != nullptr) *out_dim = h.dim;
    if (stats != nullptr) *stats = local;
    return static_cast<int32_t>(AstrStatus::Ok);
}

// -----------------------------------------------------------------------------
// Receipts
// -----------------------------------------------------------------------------

AstrReceipt astr_make_receipt(const std::vector<uint8_t> & wire) {
    AstrReceipt r;
    if (!wire.empty()) {
        r.wire_sha256_hex = astr_sha256_hex(wire.data(), wire.size());
    } else {
        r.wire_sha256_hex = astr_sha256_hex(nullptr, 0);
    }
    r.wire_bytes = static_cast<uint64_t>(wire.size());
    HeaderInfo h;
    size_t payload_offset = 0;
    const AstrStatus st = verify_wire(wire.empty() ? nullptr : wire.data(),
                                      wire.size(), h, payload_offset);
    r.status = st;
    r.reason = astr_status_reason(st);
    if (st == AstrStatus::Ok) {
        r.checksum = h.checksum;
        r.payload_bytes = h.payload_bytes;
        r.tokens = h.tokens;
        r.dim = h.dim;
        r.padded_dim = h.padded_dim;
        r.block_size = h.block_size;
        r.rank = h.rank;
        r.bits = h.bits;
        r.lossless = (h.codec == kCodecRaw);
        r.weighted = ((h.flags & kFlagWeighted) != 0u);
        r.fallback_reason = static_cast<AstrFallbackReason>(h.fallback);
    } else if (wire.size() >= kAstrHeaderBytes) {
        r.payload_bytes = load_u64(wire.data() + 32);
        r.tokens = load_u32(wire.data() + 8);
        r.dim = load_u32(wire.data() + 12);
        r.padded_dim = load_u32(wire.data() + 16);
        r.block_size = load_u16(wire.data() + 20);
        r.rank = load_u16(wire.data() + 22);
        r.bits = wire[24];
    }
    return r;
}

std::string astr_receipt_line(const AstrReceipt & receipt) {
    char buf[256];
    std::string line = "ASTR|status=";
    line += receipt.reason;
    line += "|sha256=";
    line += receipt.wire_sha256_hex;
    std::snprintf(buf, sizeof(buf),
                  "|wire_bytes=%llu|payload_bytes=%llu|checksum=%llu",
                  static_cast<unsigned long long>(receipt.wire_bytes),
                  static_cast<unsigned long long>(receipt.payload_bytes),
                  static_cast<unsigned long long>(receipt.checksum));
    line += buf;
    std::snprintf(buf, sizeof(buf),
                  "|tokens=%u|dim=%u|padded_dim=%u|block_size=%u|rank=%u|bits=%u",
                  receipt.tokens, receipt.dim, receipt.padded_dim,
                  receipt.block_size, receipt.rank, receipt.bits);
    line += buf;
    line += "|lossless=";
    line += receipt.lossless ? "1" : "0";
    line += "|weighted=";
    line += receipt.weighted ? "1" : "0";
    line += "|fallback=";
    line += astr_fallback_reason_name(receipt.fallback_reason);
    return line;
}

} // namespace astr
} // namespace cyber_llama
