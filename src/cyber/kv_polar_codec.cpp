// SPDX-License-Identifier: MIT
// Provenance-Declaration: cyber-llama fork addition (commit 128a487c7, module kv_polar_codec; rights MIT-llama-fork; base LICENSE MIT, NOTICE.cyber.md).
// Origin: original-invention (PolarTurboQuant (PTQ v1) KV codec design).
// Clean-room: authored for cyber-llama from published algorithms, standard mathematics, public specifications and concept-level design notes; no third-party or sibling-repository code copied (NOTICE.cyber.md section 2).
// Provenance note: author declaration observed on disk; not an independent legal attestation.
// PolarTurboQuant (PTQ v1) implementation.
//
// Clean-room, deterministic, classical CPU codec. See
// include/cyber_llama/kv_polar_codec.hpp for the full design and wire format.
// No quantum algorithm, quantum speedup, GPU or hardware claim is made; the
// AVX2 kernel is a CPU kernel and the GPU layout is layout readiness only.

#include "cyber_llama/kv_polar_codec.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <utility>

#if defined(__x86_64__)
#    include <immintrin.h>
#    if defined(__GNUC__) || defined(__clang__)
#        define PTQ_AVX2_TARGET __attribute__((target("avx2,fma")))
#        define PTQ_HAS_AVX2_TARGET 1
#    endif
#endif

namespace cyber_llama {
namespace ptq {

namespace {

// -----------------------------------------------------------------------------
// Little-endian accessors
// -----------------------------------------------------------------------------

uint16_t get_u16(const uint8_t * p) noexcept {
    return static_cast<uint16_t>(static_cast<uint16_t>(p[0]) |
                                 (static_cast<uint16_t>(p[1]) << 8));
}

uint32_t get_u32(const uint8_t * p) noexcept {
    return static_cast<uint32_t>(p[0]) |
           (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) |
           (static_cast<uint32_t>(p[3]) << 24);
}

uint64_t get_u64(const uint8_t * p) noexcept {
    return static_cast<uint64_t>(get_u32(p)) |
           (static_cast<uint64_t>(get_u32(p + 4)) << 32);
}

void put_u16(uint8_t * p, uint16_t v) noexcept {
    p[0] = static_cast<uint8_t>(v & 0xFFu);
    p[1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
}

void put_u32(uint8_t * p, uint32_t v) noexcept {
    p[0] = static_cast<uint8_t>(v & 0xFFu);
    p[1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
    p[2] = static_cast<uint8_t>((v >> 16) & 0xFFu);
    p[3] = static_cast<uint8_t>((v >> 24) & 0xFFu);
}

void put_u64(uint8_t * p, uint64_t v) noexcept {
    put_u32(p, static_cast<uint32_t>(v & 0xFFFFFFFFull));
    put_u32(p + 4, static_cast<uint32_t>((v >> 32) & 0xFFFFFFFFull));
}

// -----------------------------------------------------------------------------
// FNV-1a 64
// -----------------------------------------------------------------------------

constexpr uint64_t kFnvOffsetBasis = 14695981039346656037ULL;
constexpr uint64_t kFnvPrime       = 1099511628211ULL;

uint64_t fnv_update(uint64_t h, const uint8_t * data, size_t len) noexcept {
    for (size_t i = 0; i < len; ++i) {
        h ^= static_cast<uint64_t>(data[i]);
        h *= kFnvPrime;
    }
    return h;
}

// -----------------------------------------------------------------------------
// SHA-256 (FIPS 180-4), self-contained
// -----------------------------------------------------------------------------

struct Sha256 {
    uint32_t state[8];
    uint64_t total;
    uint8_t  buf[64];
    size_t   buf_len;

    void reset() {
        state[0] = 0x6a09e667u; state[1] = 0xbb67ae85u;
        state[2] = 0x3c6ef372u; state[3] = 0xa54ff53au;
        state[4] = 0x510e527fu; state[5] = 0x9b05688cu;
        state[6] = 0x1f83d9abu; state[7] = 0x5be0cd19u;
        total = 0;
        buf_len = 0;
    }

    static uint32_t rotr(uint32_t x, uint32_t n) {
        return (x >> n) | (x << (32u - n));
    }

    void block(const uint8_t * p) {
        static const uint32_t K[64] = {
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
            w[i] = (static_cast<uint32_t>(p[i * 4]) << 24) |
                   (static_cast<uint32_t>(p[i * 4 + 1]) << 16) |
                   (static_cast<uint32_t>(p[i * 4 + 2]) << 8) |
                   static_cast<uint32_t>(p[i * 4 + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = state[0], b = state[1], c = state[2], d = state[3];
        uint32_t e = state[4], f = state[5], g = state[6], h = state[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t s1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            const uint32_t ch = (e & f) ^ ((~e) & g);
            const uint32_t t1 = h + s1 + ch + K[i] + w[i];
            const uint32_t s0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t t2 = s0 + maj;
            h = g; g = f; f = e; e = d + t1;
            d = c; c = b; b = a; a = t1 + t2;
        }
        state[0] += a; state[1] += b; state[2] += c; state[3] += d;
        state[4] += e; state[5] += f; state[6] += g; state[7] += h;
    }

    void update(const uint8_t * data, size_t len) {
        total += static_cast<uint64_t>(len);
        while (len > 0) {
            const size_t take = std::min(len, sizeof(buf) - buf_len);
            std::memcpy(buf + buf_len, data, take);
            buf_len += take;
            data += take;
            len -= take;
            if (buf_len == sizeof(buf)) {
                block(buf);
                buf_len = 0;
            }
        }
    }

    void finish(uint8_t out[32]) {
        const uint64_t bit_len = total * 8ull;
        const uint8_t pad = 0x80;
        update(&pad, 1);
        const uint8_t zero = 0;
        while (buf_len != 56) {
            update(&zero, 1);
        }
        uint8_t len_be[8];
        for (int i = 0; i < 8; ++i) {
            len_be[i] = static_cast<uint8_t>((bit_len >> (56 - 8 * i)) & 0xFFu);
        }
        update(len_be, 8);
        for (int i = 0; i < 8; ++i) {
            out[i * 4]     = static_cast<uint8_t>((state[i] >> 24) & 0xFFu);
            out[i * 4 + 1] = static_cast<uint8_t>((state[i] >> 16) & 0xFFu);
            out[i * 4 + 2] = static_cast<uint8_t>((state[i] >> 8) & 0xFFu);
            out[i * 4 + 3] = static_cast<uint8_t>(state[i] & 0xFFu);
        }
    }
};

// -----------------------------------------------------------------------------
// bfloat16 (round-to-nearest-even)
// -----------------------------------------------------------------------------

uint16_t f32_to_bf16(float v) noexcept {
    uint32_t b;
    std::memcpy(&b, &v, sizeof(b));
    if ((b & 0x7F800000u) == 0x7F800000u && (b & 0x007FFFFFu) != 0) {
        // NaN: keep it quiet, do not round into infinity.
        return static_cast<uint16_t>((b >> 16) | 0x0040u);
    }
    const uint32_t lsb = (b >> 16) & 1u;
    b += 0x7FFFu + lsb;
    return static_cast<uint16_t>(b >> 16);
}

float bf16_to_f32(uint16_t v) noexcept {
    const uint32_t b = static_cast<uint32_t>(v) << 16;
    float f;
    std::memcpy(&f, &b, sizeof(f));
    return f;
}

// -----------------------------------------------------------------------------
// Deterministic pseudo-random stream (splitmix64) and polar factor
// -----------------------------------------------------------------------------

uint64_t splitmix64(uint64_t & state) noexcept {
    state += 0x9E3779B97F4A7C15ULL;
    uint64_t z = state;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

uint64_t rotation_state(uint32_t dim, uint32_t seed, uint32_t layer,
                        uint32_t head, uint32_t group) noexcept {
    uint64_t h = 0x50545131A5A5A5A5ULL;
    h ^= static_cast<uint64_t>(seed) * 0x9E3779B97F4A7C15ULL;
    h ^= (static_cast<uint64_t>(layer) + 1ull) * 0xC2B2AE3D27D4EB4FULL;
    h ^= (static_cast<uint64_t>(head) + 1ull) * 0x165667B19E3779F9ULL;
    h ^= (static_cast<uint64_t>(dim) + 1ull) * 0x27D4EB2F165667C5ULL;
    h ^= (static_cast<uint64_t>(group) + 1ull) * 0x9E3779B185EBCA87ULL;
    return h;
}

double next_signed_unit(uint64_t & state) noexcept {
    const uint64_t r = splitmix64(state) >> 11;
    return 2.0 * (static_cast<double>(r) * (1.0 / 9007199254740992.0)) - 1.0;
}

double spectral_norm_estimate(const double * g, uint32_t d) noexcept {
    std::vector<double> v(d, 1.0 / std::sqrt(static_cast<double>(d)));
    std::vector<double> u(d, 0.0);
    std::vector<double> w(d, 0.0);
    for (uint32_t it = 0; it < 12; ++it) {
        // u = G v
        double nu = 0.0;
        for (uint32_t i = 0; i < d; ++i) {
            double acc = 0.0;
            for (uint32_t j = 0; j < d; ++j) {
                acc += g[static_cast<size_t>(i) * d + j] * v[j];
            }
            u[i] = acc;
            nu += acc * acc;
        }
        nu = std::sqrt(nu);
        if (!(nu > 0.0)) return 0.0;
        for (uint32_t i = 0; i < d; ++i) u[i] /= nu;
        // w = G^T u
        double nw = 0.0;
        for (uint32_t j = 0; j < d; ++j) {
            double acc = 0.0;
            for (uint32_t i = 0; i < d; ++i) {
                acc += g[static_cast<size_t>(i) * d + j] * u[i];
            }
            w[j] = acc;
            nw += acc * acc;
        }
        nw = std::sqrt(nw);
        if (!(nw > 0.0)) return 0.0;
        for (uint32_t j = 0; j < d; ++j) v[j] = w[j] / nw;
    }
    double sigma2 = 0.0;
    for (uint32_t i = 0; i < d; ++i) {
        double acc = 0.0;
        for (uint32_t j = 0; j < d; ++j) {
            acc += g[static_cast<size_t>(i) * d + j] * v[j];
        }
        sigma2 += acc * acc;
    }
    return std::sqrt(sigma2);
}

// Computes the orthogonal polar factor of G (d x d, row-major) by a
// Newton-Schulz iteration after scaling G by an estimated spectral norm so
// every singular value starts in (0, 1]. The quintic form
//   A = X^T X,  X <- X (15/8 I - 10/8 A + 3/8 A^2)
// is used because it converges in few iterations on that interval while using
// only matrix multiplications (GPU-friendly). d is small (head_dim or a polar
// group), so the O(iterations * d^3) cost is bounded.
bool polar_factor(double * g, uint32_t d, uint32_t iterations) noexcept {
    const double sigma = spectral_norm_estimate(g, d);
    if (!(sigma > 0.0) || !std::isfinite(sigma)) {
        return false;
    }
    for (uint32_t i = 0; i < d * d; ++i) {
        g[i] /= sigma;
    }
    std::vector<double> a(static_cast<size_t>(d) * d);
    std::vector<double> a2(static_cast<size_t>(d) * d);
    std::vector<double> m(static_cast<size_t>(d) * d);
    std::vector<double> y(static_cast<size_t>(d) * d);
    for (uint32_t it = 0; it < iterations; ++it) {
        // A = X^T X
        double dev = 0.0;
        for (uint32_t i = 0; i < d; ++i) {
            for (uint32_t j = 0; j < d; ++j) {
                double acc = 0.0;
                for (uint32_t k = 0; k < d; ++k) {
                    acc += g[k * d + i] * g[k * d + j];
                }
                a[static_cast<size_t>(i) * d + j] = acc;
                const double target = (i == j) ? 1.0 : 0.0;
                dev = std::max(dev, std::fabs(acc - target));
            }
        }
        // Converged: X is orthogonal to double working precision.
        if (dev < 1e-12) {
            break;
        }
        // A2 = A A
        for (uint32_t i = 0; i < d; ++i) {
            for (uint32_t j = 0; j < d; ++j) {
                double acc = 0.0;
                for (uint32_t k = 0; k < d; ++k) {
                    acc += a[static_cast<size_t>(i) * d + k] *
                           a[static_cast<size_t>(k) * d + j];
                }
                a2[static_cast<size_t>(i) * d + j] = acc;
            }
        }
        // M = 15/8 I - 10/8 A + 3/8 A2
        for (uint32_t i = 0; i < d; ++i) {
            for (uint32_t j = 0; j < d; ++j) {
                const double aa = a[static_cast<size_t>(i) * d + j];
                const double bb = a2[static_cast<size_t>(i) * d + j];
                m[static_cast<size_t>(i) * d + j] =
                    (i == j ? 1.875 : 0.0) - 1.25 * aa + 0.375 * bb;
            }
        }
        // Y = X M
        for (uint32_t i = 0; i < d; ++i) {
            for (uint32_t j = 0; j < d; ++j) {
                double acc = 0.0;
                for (uint32_t k = 0; k < d; ++k) {
                    acc += g[static_cast<size_t>(i) * d + k] *
                           m[static_cast<size_t>(k) * d + j];
                }
                y[static_cast<size_t>(i) * d + j] = acc;
            }
        }
        std::copy(y.begin(), y.end(), g);
    }
    return true;
}

bool is_pow2(uint32_t v) noexcept {
    return v != 0 && (v & (v - 1)) == 0;
}

uint32_t polar_group_size(uint32_t dim) noexcept {
    if (dim % 16 == 0) return 16;
    if (dim % 8 == 0) return 8;
    if (dim % 4 == 0) return 4;
    if (dim % 2 == 0) return 2;
    return 0;
}

void build_polar_group(uint32_t g, uint32_t dim, uint32_t seed, uint32_t layer,
                       uint32_t head, uint32_t group, double * out) noexcept {
    std::vector<double> mat(static_cast<size_t>(g) * g);
    uint64_t st = rotation_state(dim, seed, layer, head, group);
    for (uint32_t i = 0; i < g * g; ++i) {
        mat[i] = next_signed_unit(st);
    }
    if (!polar_factor(mat.data(), g, 64)) {
        // Degenerate stream (never observed): deterministic identity.
        std::fill(mat.begin(), mat.end(), 0.0);
        for (uint32_t i = 0; i < g; ++i) mat[static_cast<size_t>(i) * g + i] = 1.0;
    }
    std::copy(mat.begin(), mat.end(), out);
}

// Bounded-cost polar construction used for BlockPolar and for Polar above
// kPtqMaxPolarDim: optional normalized Hadamard mixing for power-of-two dims,
// then one small polar factor per contiguous group (16, else 8, else 4, else
// 2, else an identity tail). Cost is O(d^2) for the Hadamard plus
// O(d * g^2 * iterations) for the groups, never O(d^3) at full dim.
void build_block_polar(uint32_t dim, uint32_t seed, uint32_t layer,
                       uint32_t head, std::vector<double> & r) {
    if (is_pow2(dim)) {
        const double inv = 1.0 / std::sqrt(static_cast<double>(dim));
        for (uint32_t i = 0; i < dim; ++i) {
            for (uint32_t j = 0; j < dim; ++j) {
                const uint32_t parity =
                    static_cast<uint32_t>(__builtin_popcount(i & j)) & 1u;
                r[static_cast<size_t>(i) * dim + j] = parity ? -inv : inv;
            }
        }
    } else {
        for (uint32_t i = 0; i < dim; ++i) {
            r[static_cast<size_t>(i) * dim + i] = 1.0;
        }
    }
    const uint32_t g = polar_group_size(dim);
    if (g >= 2) {
        std::vector<double> p(static_cast<size_t>(g) * g);
        std::vector<double> tmp(static_cast<size_t>(g) * dim);
        for (uint32_t start = 0; start + g <= dim; start += g) {
            build_polar_group(g, dim, seed, layer, head, start / g, p.data());
            // tmp = P * R[start..start+g, :]
            for (uint32_t i = 0; i < g; ++i) {
                for (uint32_t j = 0; j < dim; ++j) {
                    double acc = 0.0;
                    for (uint32_t k = 0; k < g; ++k) {
                        acc += p[static_cast<size_t>(i) * g + k] *
                               r[static_cast<size_t>(start + k) * dim + j];
                    }
                    tmp[static_cast<size_t>(i) * dim + j] = acc;
                }
            }
            for (uint32_t i = 0; i < g; ++i) {
                for (uint32_t j = 0; j < dim; ++j) {
                    r[static_cast<size_t>(start + i) * dim + j] =
                        tmp[static_cast<size_t>(i) * dim + j];
                }
            }
        }
    }
}

bool build_rotation(uint32_t dim, uint32_t seed, uint32_t layer, uint32_t head,
                    PtqRotation mode, std::vector<float> & out) {
    if (dim < 8 || dim > kPtqMaxDim || mode == PtqRotation::Auto) {
        return false;
    }
    std::vector<double> r(static_cast<size_t>(dim) * dim, 0.0);

    switch (mode) {
        case PtqRotation::Identity:
            for (uint32_t i = 0; i < dim; ++i) r[static_cast<size_t>(i) * dim + i] = 1.0;
            break;

        case PtqRotation::Hadamard: {
            if (!is_pow2(dim)) return false;
            const double inv = 1.0 / std::sqrt(static_cast<double>(dim));
            for (uint32_t i = 0; i < dim; ++i) {
                for (uint32_t j = 0; j < dim; ++j) {
                    const uint32_t parity = static_cast<uint32_t>(__builtin_popcount(i & j)) & 1u;
                    r[static_cast<size_t>(i) * dim + j] = parity ? -inv : inv;
                }
            }
            break;
        }

        case PtqRotation::Polar: {
            if (dim <= kPtqMaxPolarDim) {
                // Full d x d polar factor (cost guard: d <= 256).
                uint64_t st = rotation_state(dim, seed, layer, head, 0xFFFFFFFFu);
                for (uint32_t i = 0; i < dim * dim; ++i) {
                    r[i] = next_signed_unit(st);
                }
                if (!polar_factor(r.data(), dim, 64)) return false;
            } else {
                // Above the full-matrix guard: bounded block-polar
                // construction, documented in the header. Deterministic and
                // identical to what BlockPolar builds for the same key.
                build_block_polar(dim, seed, layer, head, r);
            }
            break;
        }

        case PtqRotation::BlockPolar:
            build_block_polar(dim, seed, layer, head, r);
            break;

        default:
            return false;
    }

    out.resize(static_cast<size_t>(dim) * dim);
    for (size_t i = 0; i < out.size(); ++i) {
        out[i] = static_cast<float>(r[i]);
    }
    return true;
}

// y = R x (R row-major orthogonal, dim x dim).
void rotate_forward(const std::vector<float> & r, const float * x, float * y,
                    uint32_t dim) {
    for (uint32_t i = 0; i < dim; ++i) {
        double acc = 0.0;
        const float * row = r.data() + static_cast<size_t>(i) * dim;
        for (uint32_t j = 0; j < dim; ++j) {
            acc += static_cast<double>(row[j]) * static_cast<double>(x[j]);
        }
        y[i] = static_cast<float>(acc);
    }
}

// x = R^T y.
void rotate_inverse(const std::vector<float> & r, const float * y, float * x,
                    uint32_t dim) {
    for (uint32_t j = 0; j < dim; ++j) {
        double acc = 0.0;
        for (uint32_t i = 0; i < dim; ++i) {
            acc += static_cast<double>(r[static_cast<size_t>(i) * dim + j]) *
                   static_cast<double>(y[i]);
        }
        x[j] = static_cast<float>(acc);
    }
}

// -----------------------------------------------------------------------------
// Bit packing (LSB-first)
// -----------------------------------------------------------------------------

void pack_codes(const uint8_t * codes, size_t count, uint8_t bits,
                std::vector<uint8_t> & out) {
    out.clear();
    if (bits == 8) {
        out.assign(codes, codes + count);
        return;
    }
    const size_t total_bits = count * bits;
    out.assign((total_bits + 7) / 8, 0);
    uint64_t acc = 0;
    unsigned acc_bits = 0;
    size_t oi = 0;
    for (size_t i = 0; i < count; ++i) {
        acc |= static_cast<uint64_t>(codes[i]) << acc_bits;
        acc_bits += bits;
        while (acc_bits >= 8) {
            out[oi++] = static_cast<uint8_t>(acc & 0xFFu);
            acc >>= 8;
            acc_bits -= 8;
        }
    }
    if (acc_bits > 0) {
        out[oi++] = static_cast<uint8_t>(acc & 0xFFu);
    }
}

// Returns false when the packed length is wrong or unused high bits are nonzero
// (non-canonical / tampered packing).
bool unpack_codes(const uint8_t * in, size_t in_len, size_t count, uint8_t bits,
                  uint8_t * out) {
    const size_t total_bits = count * bits;
    if (in_len != (total_bits + 7) / 8) {
        return false;
    }
    if (bits == 8) {
        std::memcpy(out, in, count);
        return true;
    }
    uint64_t acc = 0;
    unsigned acc_bits = 0;
    size_t ii = 0;
    const uint32_t mask = (1u << bits) - 1u;
    for (size_t i = 0; i < count; ++i) {
        while (acc_bits < bits) {
            acc |= static_cast<uint64_t>(in[ii++]) << acc_bits;
            acc_bits += 8;
        }
        out[i] = static_cast<uint8_t>(acc & mask);
        acc >>= bits;
        acc_bits -= bits;
    }
    // Any leftover bits in the accumulator must be zero.
    return acc == 0;
}

uint32_t get_code(const uint8_t * p, size_t index, uint8_t bits) noexcept {
    const size_t bit = index * bits;
    const size_t byte = bit >> 3;
    const unsigned off = static_cast<unsigned>(bit & 7u);
    uint32_t v = p[byte];
    if (off + bits > 8) {
        v |= static_cast<uint32_t>(p[byte + 1]) << 8;
    }
    return (v >> off) & ((1u << bits) - 1u);
}

// -----------------------------------------------------------------------------
// Scalar quantization helpers
// -----------------------------------------------------------------------------

int32_t round_half_away(double x) noexcept {
    double r = (x >= 0.0) ? std::floor(x + 0.5) : std::ceil(x - 0.5);
    if (r > 2147483520.0) r = 2147483520.0;
    if (r < -2147483520.0) r = -2147483520.0;
    return static_cast<int32_t>(r);
}

float dequant_value(uint32_t code, uint8_t bits, bool asymmetric, float scale,
                    float zero) noexcept {
    if (asymmetric) {
        return static_cast<float>(code) * scale + zero;
    }
    const int32_t qmax = static_cast<int32_t>((1u << (bits - 1)) - 1u);
    return static_cast<float>(static_cast<int32_t>(code) - qmax) * scale;
}

// Quantizes `count` values, writes packed codes, returns the relative
// Frobenius reconstruction error measured with the bf16-rounded metadata that
// the decoder will actually read.
double quantize_scalar(const float * v, uint32_t count, uint8_t bits, bool asymmetric,
                       std::vector<uint8_t> & codes, float & scale, float & zero) {
    const uint32_t levels = (1u << bits) - 1u;
    const int32_t qmax = static_cast<int32_t>((1u << (bits - 1)) - 1u);
    std::vector<uint8_t> raw(count);

    if (asymmetric) {
        float mn = v[0], mx = v[0];
        for (uint32_t i = 1; i < count; ++i) {
            mn = std::min(mn, v[i]);
            mx = std::max(mx, v[i]);
        }
        const double range = static_cast<double>(mx) - static_cast<double>(mn);
        double s = range > 0.0 ? range / static_cast<double>(levels) : 0.0;
        scale = bf16_to_f32(f32_to_bf16(static_cast<float>(s)));
        zero = bf16_to_f32(f32_to_bf16(mn));
        for (uint32_t i = 0; i < count; ++i) {
            int32_t c = 0;
            if (scale > 0.0f) {
                const double x = (static_cast<double>(v[i]) -
                                  static_cast<double>(zero)) /
                                 static_cast<double>(scale);
                c = round_half_away(x);
                c = std::max(0, std::min(static_cast<int32_t>(levels), c));
            }
            raw[i] = static_cast<uint8_t>(c);
        }
    } else {
        float amax = 0.0f;
        for (uint32_t i = 0; i < count; ++i) {
            amax = std::max(amax, std::fabs(v[i]));
        }
        const double s = amax > 0.0f
                             ? static_cast<double>(amax) / static_cast<double>(qmax)
                             : 0.0;
        scale = bf16_to_f32(f32_to_bf16(static_cast<float>(s)));
        zero = 0.0f;
        for (uint32_t i = 0; i < count; ++i) {
            int32_t c = 0;
            if (scale > 0.0f) {
                c = round_half_away(static_cast<double>(v[i]) /
                                    static_cast<double>(scale));
                c = std::max(-qmax, std::min(qmax, c));
            }
            raw[i] = static_cast<uint8_t>(c + qmax);
        }
    }

    double se = 0.0;
    double sr = 0.0;
    for (uint32_t i = 0; i < count; ++i) {
        const float dq = dequant_value(raw[i], bits, asymmetric, scale, zero);
        const double d = static_cast<double>(v[i]) - static_cast<double>(dq);
        se += d * d;
        sr += static_cast<double>(v[i]) * static_cast<double>(v[i]);
    }
    pack_codes(raw.data(), count, bits, codes);
    if (sr > 0.0) {
        return std::sqrt(se / sr);
    }
    return se > 0.0 ? 1.0 : 0.0;
}

// -----------------------------------------------------------------------------
// Block encoding
// -----------------------------------------------------------------------------

struct BlockEnc {
    uint8_t tag = kPtqTagScalar;
    uint8_t bits1 = 0;
    uint8_t bits2 = 0;
    bool asym = false;
    float scale1 = 0.0f;
    float zero1 = 0.0f;
    float scale2 = 0.0f;
    std::vector<uint8_t> codes; // packed, stages concatenated
    double rel_err = 0.0;
    double bound = 0.0;
};

uint64_t meta_bytes_for(const BlockEnc & b) noexcept {
    if (b.tag == kPtqTagRaw) return 1;
    uint64_t m = 1 + 2; // tag + scale1
    if (b.asym) m += 2;
    if (b.tag == kPtqTagResidual) m += 1 + 2;
    return m;
}

uint64_t code_bytes_for(uint32_t count, const BlockEnc & b) noexcept {
    if (b.tag == kPtqTagRaw) return static_cast<uint64_t>(count) * 4ull;
    uint64_t cb = (static_cast<uint64_t>(count) * b.bits1 + 7) / 8;
    if (b.tag == kPtqTagResidual) {
        cb += (static_cast<uint64_t>(count) * b.bits2 + 7) / 8;
    }
    return cb;
}

// Conservative allowance for the bf16 metadata rounding of a scale/zero pair:
// bf16 has an 8-bit significand, so |stored - exact| <= 2^-8 * |exact|, which
// is at most 2^-7 * |stored| for the stored value (a deliberately safe
// factor). The allowance also covers the rounding of the code grid endpoints.
double meta_round_allowance(float scale, float zero, uint8_t bits) noexcept {
    const double levels = static_cast<double>((1u << bits) - 1u);
    return std::ldexp(1.0, -7) *
           (std::fabs(static_cast<double>(scale)) * levels +
            std::fabs(static_cast<double>(zero)));
}

double block_error_bound(float scale1, float zero1, uint8_t bits1,
                         float scale2, uint8_t bits2, bool residual) noexcept {
    double bound = static_cast<double>(scale1) * 0.5 +
                   meta_round_allowance(scale1, zero1, bits1);
    if (residual) {
        bound += static_cast<double>(scale2) * 0.5 +
                 meta_round_allowance(scale2, 0.0f, bits2);
    }
    return bound;
}

BlockEnc make_raw(const float * v, uint32_t count) {
    BlockEnc b;
    b.tag = kPtqTagRaw;
    b.codes.resize(static_cast<size_t>(count) * 4);
    for (uint32_t i = 0; i < count; ++i) {
        uint32_t bits;
        std::memcpy(&bits, &v[i], sizeof(bits));
        put_u32(b.codes.data() + static_cast<size_t>(i) * 4, bits);
    }
    b.rel_err = 0.0;
    b.bound = 0.0;
    return b;
}

// -----------------------------------------------------------------------------
// Header parsing
// -----------------------------------------------------------------------------

struct HeaderView {
    uint8_t flags = 0;
    uint16_t dim = 0;
    uint16_t heads = 1;
    uint16_t block_size = 0;
    uint16_t layer = 0;
    uint16_t head = 0;
    uint8_t rotation_mode = 0;
    uint8_t quant_mode = 0;
    uint32_t seed = 0;
    uint32_t elements = 0;
    uint32_t rows = 0;
    uint32_t blocks = 0;
    uint32_t meta_bytes = 0;
    uint32_t code_bytes = 0;
    uint8_t bits_min = 0;
    uint8_t bits_max = 0;
    uint32_t residual_blocks = 0;
    uint64_t raw_bytes = 0;
    uint64_t wire_bytes = 0;
    uint64_t payload_bytes = 0;
    uint64_t padded_meta = 0;
    uint64_t code_offset = 0;
};

PtqStatus parse_header(const uint8_t * wire, size_t wire_len, HeaderView & hv) {
    if (wire == nullptr) {
        return PtqStatus::InvalidArgument;
    }
    if (wire_len < kPtqHeaderBytes) {
        return PtqStatus::TruncatedWire;
    }
    if (std::memcmp(wire + kPtqOffsetMagic, kPtqMagic, 4) != 0) {
        return PtqStatus::BadMagic;
    }
    if (get_u16(wire + kPtqOffsetVersion) != kPtqVersion ||
        get_u16(wire + kPtqOffsetHeaderBytes) != kPtqHeaderBytes) {
        return PtqStatus::UnsupportedVersion;
    }
    if (wire[kPtqOffsetCodec] != kPtqCodec) {
        return PtqStatus::UnsupportedCodec;
    }
    hv.flags = wire[kPtqOffsetFlags];
    if ((hv.flags & static_cast<uint8_t>(~kPtqKnownFlags)) != 0) {
        return PtqStatus::MalformedPayload;
    }
    if (get_u32(wire + kPtqOffsetReserved32) != 0 ||
        get_u64(wire + kPtqOffsetReserved1) != 0) {
        return PtqStatus::MalformedPayload;
    }
    hv.dim = get_u16(wire + kPtqOffsetDim);
    hv.heads = get_u16(wire + kPtqOffsetHeads);
    hv.block_size = get_u16(wire + kPtqOffsetBlockSize);
    hv.layer = get_u16(wire + kPtqOffsetLayer);
    hv.head = get_u16(wire + kPtqOffsetHead);
    hv.rotation_mode = wire[kPtqOffsetRotationMode];
    hv.quant_mode = wire[kPtqOffsetQuantMode];
    hv.seed = get_u32(wire + kPtqOffsetSeed);
    hv.elements = get_u32(wire + kPtqOffsetElements);
    hv.rows = get_u32(wire + kPtqOffsetRows);
    hv.blocks = get_u32(wire + kPtqOffsetBlocks);
    hv.meta_bytes = get_u32(wire + kPtqOffsetMetaBytes);
    hv.code_bytes = get_u32(wire + kPtqOffsetCodeBytes);
    hv.bits_min = wire[kPtqOffsetBitsMin];
    hv.bits_max = wire[kPtqOffsetBitsMax];
    hv.residual_blocks = get_u32(wire + kPtqOffsetResidual);
    hv.raw_bytes = get_u64(wire + kPtqOffsetRawBytes);
    hv.wire_bytes = get_u64(wire + kPtqOffsetWireBytes);
    hv.payload_bytes = get_u64(wire + kPtqOffsetPayloadBytes);

    if (hv.rotation_mode > static_cast<uint8_t>(PtqRotation::BlockPolar)) {
        return PtqStatus::MalformedPayload;
    }
    if (hv.quant_mode > static_cast<uint8_t>(PtqQuantMode::Asymmetric)) {
        return PtqStatus::MalformedPayload;
    }
    const bool header_asym =
        hv.quant_mode == static_cast<uint8_t>(PtqQuantMode::Asymmetric);
    if (((hv.flags & kPtqFlagAsymmetric) != 0) != header_asym) {
        return PtqStatus::MalformedPayload;
    }
    const bool header_rotated =
        hv.rotation_mode != static_cast<uint8_t>(PtqRotation::Identity);
    if (((hv.flags & kPtqFlagRotated) != 0) != header_rotated) {
        return PtqStatus::MalformedPayload;
    }
    const bool header_polar =
        hv.rotation_mode == static_cast<uint8_t>(PtqRotation::Polar) ||
        hv.rotation_mode == static_cast<uint8_t>(PtqRotation::BlockPolar);
    if (((hv.flags & kPtqFlagPolarMode) != 0) != header_polar) {
        return PtqStatus::MalformedPayload;
    }
    if (hv.dim < 8 || hv.dim > kPtqMaxDim ||
        hv.heads < 1 ||
        hv.block_size < 8 || hv.block_size > kPtqMaxBlockSize) {
        return PtqStatus::MalformedPayload;
    }
    if (static_cast<uint64_t>(hv.heads) * hv.dim * hv.dim > (1ull << 24)) {
        return PtqStatus::MalformedPayload;
    }
    if (hv.rows == 0 || hv.elements == 0 || hv.elements > kPtqMaxElements) {
        return PtqStatus::MalformedPayload;
    }
    if (static_cast<uint64_t>(hv.rows) * hv.dim * hv.heads != hv.elements) {
        return PtqStatus::MalformedPayload;
    }
    const uint64_t expect_blocks =
        (static_cast<uint64_t>(hv.elements) + hv.block_size - 1) / hv.block_size;
    if (hv.blocks == 0 || hv.blocks != expect_blocks) {
        return PtqStatus::MalformedPayload;
    }
    if (hv.bits_min > hv.bits_max || hv.bits_max > kPtqMaxBits) {
        return PtqStatus::MalformedPayload;
    }
    if (hv.residual_blocks > hv.blocks) {
        return PtqStatus::MalformedPayload;
    }
    if (hv.raw_bytes != static_cast<uint64_t>(hv.elements) * 4ull) {
        return PtqStatus::MalformedPayload;
    }
    if (hv.wire_bytes != wire_len) {
        return hv.wire_bytes > wire_len ? PtqStatus::TruncatedWire
                                        : PtqStatus::TrailingBytes;
    }
    if (hv.payload_bytes != wire_len - kPtqHeaderBytes) {
        return PtqStatus::MalformedPayload;
    }
    hv.padded_meta = (static_cast<uint64_t>(hv.meta_bytes) + kPtqCodeAlign - 1) /
                     kPtqCodeAlign * kPtqCodeAlign;
    if (hv.padded_meta + hv.code_bytes != hv.payload_bytes) {
        return PtqStatus::MalformedPayload;
    }
    hv.code_offset = kPtqHeaderBytes + hv.padded_meta;

    // Checksum: header with checksum and sha256 fields zeroed, then payload.
    uint8_t header[kPtqHeaderBytes];
    std::memcpy(header, wire, kPtqHeaderBytes);
    const uint64_t stored_checksum = get_u64(header + kPtqOffsetChecksum);
    std::memset(header + kPtqOffsetChecksum, 0, 8);
    std::memset(header + kPtqOffsetSha256, 0, 32);
    uint64_t h = fnv_update(kFnvOffsetBasis, header, kPtqHeaderBytes);
    h = fnv_update(h, wire + kPtqHeaderBytes, wire_len - kPtqHeaderBytes);
    if (h != stored_checksum) {
        return PtqStatus::ChecksumMismatch;
    }

    // SHA-256 over the same bytes.
    Sha256 sha;
    sha.reset();
    sha.update(header, kPtqHeaderBytes);
    sha.update(wire + kPtqHeaderBytes, wire_len - kPtqHeaderBytes);
    uint8_t digest[32];
    sha.finish(digest);
    if (std::memcmp(digest, wire + kPtqOffsetSha256, 32) != 0) {
        return PtqStatus::DigestMismatch;
    }
    return PtqStatus::Ok;
}

} // namespace

// -----------------------------------------------------------------------------
// Public: status / honesty
// -----------------------------------------------------------------------------

const char * ptq_status_reason(PtqStatus status) noexcept {
    switch (status) {
        case PtqStatus::Ok:                       return "OK";
        case PtqStatus::InvalidArgument:          return "NODATA:invalid-argument";
        case PtqStatus::ConfigInvalid:            return "NODATA:invalid-config";
        case PtqStatus::ShapeMismatch:            return "NODATA:shape-mismatch";
        case PtqStatus::NonFiniteInput:           return "NODATA:non-finite-input";
        case PtqStatus::SizeOverflow:             return "RED:size-overflow";
        case PtqStatus::TruncatedWire:            return "RED:truncated-wire";
        case PtqStatus::TrailingBytes:            return "RED:trailing-bytes";
        case PtqStatus::BadMagic:                 return "RED:bad-magic";
        case PtqStatus::UnsupportedVersion:       return "RED:unsupported-version";
        case PtqStatus::UnsupportedCodec:         return "RED:unsupported-codec";
        case PtqStatus::MalformedPayload:         return "RED:malformed-payload";
        case PtqStatus::ChecksumMismatch:         return "RED:checksum-mismatch";
        case PtqStatus::DigestMismatch:           return "RED:digest-mismatch";
        case PtqStatus::NonFiniteDecoded:         return "RED:non-finite-decoded";
        case PtqStatus::ErrorBudgetUnsatisfiable: return "NODATA:error-budget-unsatisfiable";
        case PtqStatus::QuantizerOverflow:        return "RED:quantizer-overflow";
    }
    return "RED:unknown-status";
}

const char * ptq_execution_class() noexcept {
    return "CLASSICAL_CPU_NO_QUANTUM_GPU_LAYOUT_READY";
}

// -----------------------------------------------------------------------------
// Public: rotation
// -----------------------------------------------------------------------------

const char * ptq_rotation_name(PtqRotation rotation) noexcept {
    switch (rotation) {
        case PtqRotation::Identity:   return "identity";
        case PtqRotation::Hadamard:   return "hadamard";
        case PtqRotation::Polar:      return "polar";
        case PtqRotation::BlockPolar: return "block-polar";
        case PtqRotation::Auto:       return "auto";
    }
    return "unknown";
}

PtqRotation ptq_resolve_rotation(PtqRotation requested, uint32_t dim) noexcept {
    if (requested != PtqRotation::Auto) {
        return requested;
    }
    if (dim <= 64) {
        return PtqRotation::Polar;
    }
    if (dim <= kPtqMaxPolarDim && !is_pow2(dim)) {
        return PtqRotation::Polar;
    }
    return PtqRotation::BlockPolar;
}

bool ptq_make_rotation(uint32_t dim, uint32_t seed, uint32_t layer, uint32_t head,
                       PtqRotation mode, std::vector<float> & out) {
    if (mode == PtqRotation::Auto) {
        mode = ptq_resolve_rotation(mode, dim);
    }
    if (mode == PtqRotation::Hadamard && !is_pow2(dim)) {
        return false;
    }
    return build_rotation(dim, seed, layer, head, mode, out);
}

// -----------------------------------------------------------------------------
// Public: config
// -----------------------------------------------------------------------------

bool ptq_config_valid(const PtqConfig & cfg, std::string * reason) noexcept {
    auto fail = [&](const char * why) {
        if (reason != nullptr) *reason = std::string("NODATA:") + why;
        return false;
    };
    if (cfg.dim < 8 || cfg.dim > kPtqMaxDim) return fail("invalid-dim");
    if (cfg.heads < 1 || cfg.heads > 65535u) return fail("invalid-heads");
    if (static_cast<uint64_t>(cfg.head_id) + cfg.heads > 65536ull) {
        return fail("invalid-head-tag");
    }
    // Materialized rotation budget: heads * dim * dim floats. This keeps a
    // hostile header/config from requesting a multi-GB allocation.
    if (static_cast<uint64_t>(cfg.heads) * cfg.dim * cfg.dim > (1ull << 24)) {
        return fail("rotation-memory-too-large");
    }
    if (cfg.block_size < 8 || cfg.block_size > kPtqMaxBlockSize) {
        return fail("invalid-block-size");
    }
    if (cfg.layer_id > 0xFFFFu) return fail("invalid-layer-tag");
    if (cfg.bits < 1 || cfg.bits > kPtqMaxBits) return fail("invalid-bits");
    if (cfg.min_bits < 1 || cfg.max_bits > kPtqMaxBits ||
        cfg.min_bits > cfg.max_bits) {
        return fail("invalid-bit-ladder");
    }
    if (cfg.residual_bits > 4) return fail("invalid-residual-bits");
    if (!(cfg.max_rel_error >= 0.0 && cfg.max_rel_error <= 1.0)) {
        return fail("invalid-error-budget");
    }
    const PtqRotation resolved = ptq_resolve_rotation(cfg.rotation, cfg.dim);
    if (resolved == PtqRotation::Hadamard && !is_pow2(cfg.dim)) {
        return fail("hadamard-requires-power-of-two-dim");
    }
    if (reason != nullptr) *reason = "OK";
    return true;
}

size_t ptq_block_count(size_t elements, uint32_t block_size) noexcept {
    if (block_size == 0) return 0;
    const uint64_t n = static_cast<uint64_t>(elements);
    if (n > std::numeric_limits<uint64_t>::max() -
                static_cast<uint64_t>(block_size - 1)) {
        return 0;
    }
    const uint64_t blocks = (n + block_size - 1) / block_size;
    if (blocks > std::numeric_limits<size_t>::max()) return 0;
    return static_cast<size_t>(blocks);
}

// -----------------------------------------------------------------------------
// Public: wire primitives
// -----------------------------------------------------------------------------

uint64_t ptq_fnv1a64(const uint8_t * data, size_t len) noexcept {
    return fnv_update(kFnvOffsetBasis, data, len);
}

void ptq_sha256(const uint8_t * data, size_t len, uint8_t out[32]) noexcept {
    Sha256 sha;
    sha.reset();
    if (len > 0) sha.update(data, len);
    sha.finish(out);
}

std::string ptq_digest_hex(const uint8_t digest[32]) {
    static const char * hex = "0123456789abcdef";
    std::string s(64, '0');
    for (size_t i = 0; i < 32; ++i) {
        s[2 * i]     = hex[(digest[i] >> 4) & 0xF];
        s[2 * i + 1] = hex[digest[i] & 0xF];
    }
    return s;
}

std::string ptq_sha256_hex(const void * data, size_t len) {
    uint8_t digest[32];
    ptq_sha256(static_cast<const uint8_t *>(data), len, digest);
    return ptq_digest_hex(digest);
}

uint16_t ptq_f32_to_bf16(float value) noexcept { return f32_to_bf16(value); }
float ptq_bf16_to_f32(uint16_t value) noexcept { return bf16_to_f32(value); }

// -----------------------------------------------------------------------------
// Public: quantization kernels
// -----------------------------------------------------------------------------

void ptq_dequant_block_scalar(const uint8_t * codes, size_t count, uint8_t bits,
                              bool asymmetric, float scale, float zero,
                              float * out) noexcept {
    const int32_t qmax = static_cast<int32_t>((1u << (bits - 1)) - 1u);
    for (size_t i = 0; i < count; ++i) {
        const uint32_t c = get_code(codes, i, bits);
        if (asymmetric) {
            out[i] = static_cast<float>(c) * scale + zero;
        } else {
            out[i] = static_cast<float>(static_cast<int32_t>(c) - qmax) * scale;
        }
    }
}

#if defined(__x86_64__) && defined(PTQ_HAS_AVX2_TARGET)
PTQ_AVX2_TARGET
void ptq_dequant_block_avx2(const uint8_t * codes, size_t count, uint8_t bits,
                            bool asymmetric, float scale, float zero,
                            float * out) noexcept {
    const int32_t qmax = static_cast<int32_t>((1u << (bits - 1)) - 1u);
    const __m256 vscale = _mm256_set1_ps(scale);
    const __m256 vzero = _mm256_set1_ps(zero);
    const __m256i vqmax = _mm256_set1_epi32(qmax);
    size_t i = 0;

    if (bits == 8) {
        for (; i + 8 <= count; i += 8) {
            const __m128i raw = _mm_loadl_epi64(reinterpret_cast<const __m128i *>(codes + i));
            __m256i c = _mm256_cvtepu8_epi32(raw);
            if (!asymmetric) c = _mm256_sub_epi32(c, vqmax);
            __m256 f = _mm256_cvtepi32_ps(c);
            f = _mm256_mul_ps(f, vscale);
            if (asymmetric) f = _mm256_add_ps(f, vzero);
            _mm256_storeu_ps(out + i, f);
        }
    } else if (bits == 4) {
        for (; i + 16 <= count; i += 16) {
            const __m128i raw = _mm_loadl_epi64(
                reinterpret_cast<const __m128i *>(codes + (i / 2)));
            const __m256i b = _mm256_cvtepu8_epi32(raw);
            const __m256i lo = _mm256_and_si256(b, _mm256_set1_epi32(0xF));
            const __m256i hi = _mm256_and_si256(_mm256_srli_epi32(b, 4),
                                               _mm256_set1_epi32(0xF));
            const __m256i u0 = _mm256_unpacklo_epi32(lo, hi);
            const __m256i u1 = _mm256_unpackhi_epi32(lo, hi);
            __m256i c0 = _mm256_permute2x128_si256(u0, u1, 0x20);
            __m256i c1 = _mm256_permute2x128_si256(u0, u1, 0x31);
            if (!asymmetric) {
                c0 = _mm256_sub_epi32(c0, vqmax);
                c1 = _mm256_sub_epi32(c1, vqmax);
            }
            __m256 f0 = _mm256_mul_ps(_mm256_cvtepi32_ps(c0), vscale);
            __m256 f1 = _mm256_mul_ps(_mm256_cvtepi32_ps(c1), vscale);
            if (asymmetric) {
                f0 = _mm256_add_ps(f0, vzero);
                f1 = _mm256_add_ps(f1, vzero);
            }
            _mm256_storeu_ps(out + i, f0);
            _mm256_storeu_ps(out + i + 8, f1);
        }
    }
    // Remaining codes (and other bit widths) use the scalar reference.
    if (i < count) {
        ptq_dequant_block_scalar(codes + (i * bits) / 8, count - i, bits,
                                 asymmetric, scale, zero, out + i);
    }
}
#elif defined(__x86_64__)
void ptq_dequant_block_avx2(const uint8_t *, size_t, uint8_t, bool, float, float,
                            float *) noexcept {
    // No target-attribute support on this compiler: the dispatcher never calls
    // this entry point, but the symbol exists for ABI stability.
}
#endif

bool ptq_avx2_available() noexcept {
#if defined(__x86_64__) && defined(PTQ_HAS_AVX2_TARGET)
    static const bool available = __builtin_cpu_supports("avx2") != 0;
    return available;
#else
    return false;
#endif
}

void ptq_dequant_block(const uint8_t * codes, size_t count, uint8_t bits,
                       bool asymmetric, float scale, float zero,
                       float * out) noexcept {
#if defined(__x86_64__) && defined(PTQ_HAS_AVX2_TARGET)
    if ((bits == 4 || bits == 8) && ptq_avx2_available()) {
        ptq_dequant_block_avx2(codes, count, bits, asymmetric, scale, zero, out);
        return;
    }
#endif
    ptq_dequant_block_scalar(codes, count, bits, asymmetric, scale, zero, out);
}

float ptq_block_absmax_scalar(const float * v, size_t count) noexcept {
    float m = 0.0f;
    for (size_t i = 0; i < count; ++i) {
        m = std::max(m, std::fabs(v[i]));
    }
    return m;
}

#if defined(__x86_64__) && defined(PTQ_HAS_AVX2_TARGET)
PTQ_AVX2_TARGET
float ptq_block_absmax_avx2(const float * v, size_t count) noexcept {
    const __m256 sign = _mm256_set1_ps(-0.0f);
    __m256 vmax = _mm256_setzero_ps();
    size_t i = 0;
    for (; i + 8 <= count; i += 8) {
        const __m256 x = _mm256_loadu_ps(v + i);
        const __m256 a = _mm256_andnot_ps(sign, x);
        vmax = _mm256_max_ps(vmax, a);
    }
    alignas(32) float lane[8];
    _mm256_store_ps(lane, vmax);
    float m = 0.0f;
    for (float x : lane) m = std::max(m, x);
    for (; i < count; ++i) m = std::max(m, std::fabs(v[i]));
    return m;
}
#elif defined(__x86_64__)
float ptq_block_absmax_avx2(const float * v, size_t count) noexcept {
    return ptq_block_absmax_scalar(v, count);
}
#endif

float ptq_block_absmax(const float * v, size_t count) noexcept {
#if defined(__x86_64__) && defined(PTQ_HAS_AVX2_TARGET)
    if (ptq_avx2_available()) {
        return ptq_block_absmax_avx2(v, count);
    }
#endif
    return ptq_block_absmax_scalar(v, count);
}

// -----------------------------------------------------------------------------
// Public: encode
// -----------------------------------------------------------------------------

PtqStatus ptq_encode(const float * data, size_t n, const PtqConfig & cfg,
                     std::vector<uint8_t> & wire, PtqStats * stats) {
    wire.clear();
    if (stats != nullptr) *stats = PtqStats{};
    auto fail = [&](PtqStatus s) {
        if (stats != nullptr) stats->status = s;
        return s;
    };

    if (data == nullptr || n == 0) return fail(PtqStatus::InvalidArgument);
    std::string reason;
    if (!ptq_config_valid(cfg, &reason)) return fail(PtqStatus::ConfigInvalid);
    if (n > kPtqMaxElements) return fail(PtqStatus::SizeOverflow);
    const uint64_t row_width = static_cast<uint64_t>(cfg.dim) * cfg.heads;
    if (row_width == 0 || static_cast<uint64_t>(n) % row_width != 0) {
        return fail(PtqStatus::ShapeMismatch);
    }
    const uint64_t rows64 = static_cast<uint64_t>(n) / row_width;
    if (rows64 == 0 || rows64 > 0xFFFFFFFFull) return fail(PtqStatus::SizeOverflow);

    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(data[i])) return fail(PtqStatus::NonFiniteInput);
    }

    const uint32_t dim = cfg.dim;
    const uint32_t heads = cfg.heads;
    const uint32_t rows = static_cast<uint32_t>(rows64);
    const uint32_t block_size = cfg.block_size;
    const uint64_t blocks64 = (static_cast<uint64_t>(n) + block_size - 1) / block_size;
    if (blocks64 == 0 || blocks64 > 0xFFFFFFFFull) return fail(PtqStatus::SizeOverflow);
    const uint32_t blocks = static_cast<uint32_t>(blocks64);

    const PtqRotation rotation = ptq_resolve_rotation(cfg.rotation, dim);
    std::vector<std::vector<float>> rotations(heads);
    for (uint32_t h = 0; h < heads; ++h) {
        if (!ptq_make_rotation(dim, cfg.rotation_seed, cfg.layer_id,
                               cfg.head_id + h, rotation, rotations[h])) {
            return fail(PtqStatus::ConfigInvalid);
        }
    }

    // R1: rotate every head segment of every row.
    std::vector<float> rotated(n);
    for (uint32_t row = 0; row < rows; ++row) {
        for (uint32_t h = 0; h < heads; ++h) {
            const size_t off = static_cast<size_t>(row) * row_width + h * dim;
            rotate_forward(rotations[h], data + off, rotated.data() + off, dim);
        }
    }

    // R2/R3: block search.
    std::vector<BlockEnc> enc;
    enc.reserve(blocks);
    const bool asymmetric = cfg.mode == PtqQuantMode::Asymmetric;
    const double target = cfg.max_rel_error;

    for (uint32_t bi = 0; bi < blocks; ++bi) {
        const uint32_t start = bi * block_size;
        const uint32_t count = static_cast<uint32_t>(
            std::min<uint64_t>(block_size, n - start));
        const float * v = rotated.data() + start;

        BlockEnc best_feasible;
        uint64_t bestf_bytes = std::numeric_limits<uint64_t>::max();
        double bestf_err = std::numeric_limits<double>::infinity();
        bool have_feasible = false;
        BlockEnc best_any;
        uint64_t besta_bytes = std::numeric_limits<uint64_t>::max();
        double besta_err = std::numeric_limits<double>::infinity();
        bool have_any = false;

        auto consider = [&](const BlockEnc & cand) {
            if (!std::isfinite(cand.rel_err)) return;
            const uint64_t bytes =
                meta_bytes_for(cand) + code_bytes_for(count, cand);
            if (!have_any || cand.rel_err < besta_err ||
                (cand.rel_err == besta_err && bytes < besta_bytes)) {
                have_any = true;
                besta_err = cand.rel_err;
                besta_bytes = bytes;
                best_any = cand;
            }
            if (cand.rel_err <= target + 1e-12) {
                if (!have_feasible || bytes < bestf_bytes ||
                    (bytes == bestf_bytes && cand.rel_err < bestf_err)) {
                    have_feasible = true;
                    bestf_bytes = bytes;
                    bestf_err = cand.rel_err;
                    best_feasible = cand;
                }
            }
        };

        const bool search_ladder = cfg.adaptive && cfg.enforce_error_budget;
        const uint8_t b_lo = search_ladder ? cfg.min_bits : cfg.bits;
        const uint8_t b_hi = search_ladder ? cfg.max_bits : cfg.bits;
        const uint8_t r_hi = cfg.residual_bits;

        for (uint8_t b1 = b_lo; b1 <= b_hi; ++b1) {
            BlockEnc c;
            c.tag = kPtqTagScalar;
            c.bits1 = b1;
            c.asym = asymmetric;
            c.rel_err = quantize_scalar(v, count, b1, asymmetric, c.codes,
                                        c.scale1, c.zero1);
            c.bound = block_error_bound(c.scale1, c.zero1, b1, 0.0f, 0, false);
            consider(c);
        }
        if (r_hi > 0) {
            for (uint8_t b1 = b_lo; b1 <= b_hi; ++b1) {
                std::vector<uint8_t> codes1;
                float s1 = 0.0f, z1 = 0.0f;
                quantize_scalar(v, count, b1, asymmetric, codes1, s1, z1);
                std::vector<float> recon1(count);
                for (uint32_t i = 0; i < count; ++i) {
                    recon1[i] = dequant_value(get_code(codes1.data(), i, b1), b1,
                                              asymmetric, s1, z1);
                }
                std::vector<float> res(count);
                for (uint32_t i = 0; i < count; ++i) res[i] = v[i] - recon1[i];
                for (uint8_t b2 = 1; b2 <= r_hi; ++b2) {
                    BlockEnc c;
                    c.tag = kPtqTagResidual;
                    c.bits1 = b1;
                    c.bits2 = b2;
                    c.asym = asymmetric;
                    c.scale1 = s1;
                    c.zero1 = z1;
                    std::vector<uint8_t> codes2;
                    float s2 = 0.0f, z2 = 0.0f;
                    quantize_scalar(res.data(), count, b2, false, codes2, s2, z2);
                    c.scale2 = s2;
                    c.codes = codes1;
                    c.codes.insert(c.codes.end(), codes2.begin(), codes2.end());
                    double se = 0.0, sr = 0.0;
                    for (uint32_t i = 0; i < count; ++i) {
                        const float dq = recon1[i] +
                            dequant_value(get_code(codes2.data(), i, b2), b2,
                                          false, s2, 0.0f);
                        const double d = static_cast<double>(v[i]) -
                                         static_cast<double>(dq);
                        se += d * d;
                        sr += static_cast<double>(v[i]) * static_cast<double>(v[i]);
                    }
                    c.rel_err = sr > 0.0 ? std::sqrt(se / sr)
                                        : (se > 0.0 ? 1.0 : 0.0);
                    c.bound = block_error_bound(s1, z1, b1, s2, b2, true);
                    consider(c);
                }
            }
        }

        if (cfg.enforce_error_budget && have_feasible) {
            enc.push_back(std::move(best_feasible));
        } else if (!cfg.enforce_error_budget && have_any) {
            enc.push_back(std::move(best_any));
        } else if (cfg.allow_raw_fallback) {
            enc.push_back(make_raw(v, count));
        } else {
            return fail(have_any ? PtqStatus::ErrorBudgetUnsatisfiable
                                : PtqStatus::QuantizerOverflow);
        }
    }

    // Serialize metadata + codes, collect facts.
    std::vector<uint8_t> meta;
    std::vector<uint8_t> codes;
    double max_bound = 0.0;
    double sum_bound_sq = 0.0;
    PtqStats st;
    st.elements = static_cast<uint32_t>(n);
    st.rows = rows;
    st.heads = heads;
    st.dim = dim;
    st.blocks = blocks;
    st.layer_id = cfg.layer_id;
    st.head_id = cfg.head_id;
    st.raw_bytes = static_cast<uint64_t>(n) * 4ull;
    st.rotation_used = rotation;
    st.rotated = rotation != PtqRotation::Identity;
    st.asymmetric = asymmetric;
    st.bits_min = 0xFF;
    st.bits_max = 0;
    for (uint32_t bi = 0; bi < blocks; ++bi) {
        const BlockEnc & b = enc[bi];
        const uint32_t start = bi * block_size;
        const uint32_t count = static_cast<uint32_t>(
            std::min<uint64_t>(block_size, n - start));
        uint8_t tagbits = static_cast<uint8_t>(
            (b.tag & 0x3u) | ((b.bits1 & 0xFu) << 2) |
            (b.tag == kPtqTagResidual ? (1u << 6) : 0u) |
            (b.asym ? (1u << 7) : 0u));
        meta.push_back(tagbits);
        if (b.tag != kPtqTagRaw) {
            const uint16_t s1 = f32_to_bf16(b.scale1);
            meta.push_back(static_cast<uint8_t>(s1 & 0xFFu));
            meta.push_back(static_cast<uint8_t>(s1 >> 8));
            if (b.asym) {
                const uint16_t z1 = f32_to_bf16(b.zero1);
                meta.push_back(static_cast<uint8_t>(z1 & 0xFFu));
                meta.push_back(static_cast<uint8_t>(z1 >> 8));
            }
            if (b.tag == kPtqTagResidual) {
                meta.push_back(b.bits2);
                const uint16_t s2 = f32_to_bf16(b.scale2);
                meta.push_back(static_cast<uint8_t>(s2 & 0xFFu));
                meta.push_back(static_cast<uint8_t>(s2 >> 8));
            }
        }
        codes.insert(codes.end(), b.codes.begin(), b.codes.end());
        max_bound = std::max(max_bound, b.bound);
        sum_bound_sq += static_cast<double>(count) * b.bound * b.bound;
        if (b.tag == kPtqTagRaw) {
            ++st.raw_blocks;
        } else if (b.tag == kPtqTagResidual) {
            ++st.residual_blocks;
            st.residual_used = true;
        } else {
            ++st.scalar_blocks;
        }
        if (b.tag != kPtqTagRaw) {
            ++st.bits_histogram[std::min<uint8_t>(b.bits1, 8)];
            st.bits_min = std::min<uint8_t>(st.bits_min, b.bits1);
            st.bits_max = std::max<uint8_t>(st.bits_max, b.bits1);
        }
    }
    if (st.raw_blocks > 0) st.raw_fallback_used = true;
    if (st.bits_min == 0xFF) st.bits_min = 0;

    const uint64_t padded_meta =
        (static_cast<uint64_t>(meta.size()) + kPtqCodeAlign - 1) / kPtqCodeAlign *
        kPtqCodeAlign;
    const uint64_t payload = padded_meta + codes.size();
    if (payload > kPtqMaxPayload) return fail(PtqStatus::SizeOverflow);
    const uint64_t wire_bytes = kPtqHeaderBytes + payload;
    if (wire_bytes > std::numeric_limits<size_t>::max()) return fail(PtqStatus::SizeOverflow);

    wire.assign(static_cast<size_t>(wire_bytes), 0);
    uint8_t * h = wire.data();
    std::memcpy(h + kPtqOffsetMagic, kPtqMagic, 4);
    put_u16(h + kPtqOffsetVersion, kPtqVersion);
    put_u16(h + kPtqOffsetHeaderBytes, static_cast<uint16_t>(kPtqHeaderBytes));
    h[kPtqOffsetCodec] = kPtqCodec;
    uint8_t flags = 0;
    if (st.rotated) flags |= kPtqFlagRotated;
    if (rotation == PtqRotation::Polar || rotation == PtqRotation::BlockPolar) {
        flags |= kPtqFlagPolarMode;
    }
    if (asymmetric) flags |= kPtqFlagAsymmetric;
    if (st.residual_used) flags |= kPtqFlagResidual;
    if (st.raw_fallback_used) flags |= kPtqFlagRawFallback;
    h[kPtqOffsetFlags] = flags;
    put_u16(h + kPtqOffsetDim, static_cast<uint16_t>(dim));
    put_u16(h + kPtqOffsetBlockSize, static_cast<uint16_t>(block_size));
    put_u16(h + kPtqOffsetLayer, static_cast<uint16_t>(cfg.layer_id));
    put_u16(h + kPtqOffsetHead, static_cast<uint16_t>(cfg.head_id));
    put_u16(h + kPtqOffsetHeads, static_cast<uint16_t>(heads));
    h[kPtqOffsetRotationMode] = static_cast<uint8_t>(rotation);
    h[kPtqOffsetQuantMode] = static_cast<uint8_t>(cfg.mode);
    put_u32(h + kPtqOffsetSeed, cfg.rotation_seed);
    put_u32(h + kPtqOffsetElements, static_cast<uint32_t>(n));
    put_u32(h + kPtqOffsetRows, rows);
    put_u32(h + kPtqOffsetBlocks, blocks);
    put_u32(h + kPtqOffsetMetaBytes, static_cast<uint32_t>(meta.size()));
    put_u32(h + kPtqOffsetCodeBytes, static_cast<uint32_t>(codes.size()));
    h[kPtqOffsetBitsMin] = st.bits_min;
    h[kPtqOffsetBitsMax] = st.bits_max;
    put_u32(h + kPtqOffsetResidual, st.residual_blocks);
    put_u64(h + kPtqOffsetRawBytes, st.raw_bytes);
    put_u64(h + kPtqOffsetWireBytes, wire_bytes);
    put_u64(h + kPtqOffsetPayloadBytes, payload);

    if (!meta.empty()) {
        std::memcpy(wire.data() + kPtqHeaderBytes, meta.data(), meta.size());
    }
    if (!codes.empty()) {
        std::memcpy(wire.data() + kPtqHeaderBytes + padded_meta, codes.data(),
                    codes.size());
    }

    uint64_t checksum = fnv_update(kFnvOffsetBasis, h, kPtqHeaderBytes);
    checksum = fnv_update(checksum, wire.data() + kPtqHeaderBytes,
                          wire.size() - kPtqHeaderBytes);
    // SHA-256 is defined over the header with BOTH the checksum and sha256
    // fields zeroed, so compute it before writing either field.
    uint8_t digest[32];
    ptq_sha256(wire.data(), wire.size(), digest);
    put_u64(h + kPtqOffsetChecksum, checksum);
    std::memcpy(h + kPtqOffsetSha256, digest, 32);

    // Exact decode-domain error metrics.
    std::vector<float> recon_y(n, 0.0f);
    for (uint32_t bi = 0; bi < blocks; ++bi) {
        const BlockEnc & b = enc[bi];
        const uint32_t start = bi * block_size;
        const uint32_t count = static_cast<uint32_t>(
            std::min<uint64_t>(block_size, n - start));
        if (b.tag == kPtqTagRaw) {
            for (uint32_t i = 0; i < count; ++i) {
                const uint32_t bits =
                    get_u32(b.codes.data() + static_cast<size_t>(i) * 4);
                std::memcpy(&recon_y[start + i], &bits, 4);
            }
        } else {
            const size_t c1 = (static_cast<size_t>(count) * b.bits1 + 7) / 8;
            ptq_dequant_block(b.codes.data(), count, b.bits1, b.asym, b.scale1,
                              b.zero1, recon_y.data() + start);
            if (b.tag == kPtqTagResidual) {
                std::vector<float> r2(count);
                ptq_dequant_block(b.codes.data() + c1, count, b.bits2, false,
                                  b.scale2, 0.0f, r2.data());
                for (uint32_t i = 0; i < count; ++i) {
                    recon_y[start + i] += r2[i];
                }
            }
        }
    }

    double max_abs_rotated = 0.0;
    for (size_t i = 0; i < n; ++i) {
        max_abs_rotated = std::max(
            max_abs_rotated,
            static_cast<double>(std::fabs(recon_y[i] - rotated[i])));
    }

    std::vector<float> recon_x(n);
    for (uint32_t row = 0; row < rows; ++row) {
        for (uint32_t h = 0; h < heads; ++h) {
            const size_t off = static_cast<size_t>(row) * row_width + h * dim;
            rotate_inverse(rotations[h], recon_y.data() + off,
                           recon_x.data() + off, dim);
        }
    }
    // The rotation pair R^T R is orthogonal but not bit-exact in f32. Measure
    // that round-trip once and fold it into the reported analytic bound so the
    // bound covers everything between the source and the decoded output
    // (quantization + metadata rounding + rotation rounding).
    double rotation_roundtrip = 0.0;
    {
        std::vector<float> tmp_rot(dim);
        std::vector<float> tmp_back(dim);
        for (uint32_t row = 0; row < rows; ++row) {
            for (uint32_t h = 0; h < heads; ++h) {
                const size_t off = static_cast<size_t>(row) * row_width + h * dim;
                rotate_forward(rotations[h], data + off, tmp_rot.data(), dim);
                rotate_inverse(rotations[h], tmp_rot.data(), tmp_back.data(), dim);
                for (uint32_t j = 0; j < dim; ++j) {
                    rotation_roundtrip = std::max(
                        rotation_roundtrip,
                        static_cast<double>(std::fabs(data[off + j] - tmp_back[j])));
                }
            }
        }
    }
    double se = 0.0, sr = 0.0, sae = 0.0, dot = 0.0, nr = 0.0, ng = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double d = static_cast<double>(data[i]) - static_cast<double>(recon_x[i]);
        se += d * d;
        sae += std::fabs(d);
        sr += static_cast<double>(data[i]) * static_cast<double>(data[i]);
        dot += static_cast<double>(data[i]) * static_cast<double>(recon_x[i]);
        nr += static_cast<double>(data[i]) * static_cast<double>(data[i]);
        ng += static_cast<double>(recon_x[i]) * static_cast<double>(recon_x[i]);
    }
    st.rel_frobenius_error = sr > 0.0 ? std::sqrt(se / sr) : (se > 0.0 ? 1.0 : 0.0);
    st.mae = static_cast<double>(sae) / static_cast<double>(n);
    st.max_abs_error = 0.0;
    for (size_t i = 0; i < n; ++i) {
        st.max_abs_error = std::max(st.max_abs_error,
            static_cast<double>(std::fabs(data[i] - recon_x[i])));
    }
    st.cosine = (nr > 0.0 && ng > 0.0) ? dot / std::sqrt(nr * ng) : 1.0;
    st.max_abs_error_bound = max_bound + rotation_roundtrip;
    st.max_abs_error_rotated = max_abs_rotated;
    {
        const double rot_se = rotation_roundtrip * std::sqrt(static_cast<double>(n));
        const double bound_sq = sum_bound_sq + rot_se * rot_se;
        st.rel_frobenius_error_bound =
            sr > 0.0 ? std::sqrt(bound_sq / sr)
                     : (bound_sq > 0.0 ? 1.0 : 0.0);
    }
    st.wire_bytes = wire.size();
    st.header_bytes = kPtqHeaderBytes;
    st.meta_bytes = meta.size();
    st.code_bytes = codes.size();
    st.padding_bytes = padded_meta - meta.size();
    st.memory_ratio = static_cast<double>(st.wire_bytes) /
                      static_cast<double>(st.raw_bytes);
    st.compression_ratio = static_cast<double>(st.raw_bytes) /
                           static_cast<double>(st.wire_bytes);
    st.bits_per_value = static_cast<double>(st.wire_bytes) * 8.0 /
                        static_cast<double>(n);
    st.error_metrics_valid = true;
    st.status = PtqStatus::Ok;
    if (stats != nullptr) *stats = st;
    return PtqStatus::Ok;
}

// -----------------------------------------------------------------------------
// Public: decode
// -----------------------------------------------------------------------------

PtqStatus ptq_decode(const uint8_t * wire, size_t wire_len,
                     std::vector<float> & out, PtqStats * stats) {
    out.clear();
    if (stats != nullptr) *stats = PtqStats{};
    auto fail = [&](PtqStatus s) {
        if (stats != nullptr) stats->status = s;
        return s;
    };

    HeaderView hv;
    PtqStatus ps = parse_header(wire, wire_len, hv);
    if (ps != PtqStatus::Ok) return fail(ps);

    // Padding must be zero.
    for (uint64_t i = hv.meta_bytes; i < hv.padded_meta; ++i) {
        if (wire[kPtqHeaderBytes + i] != 0) return fail(PtqStatus::MalformedPayload);
    }

    const uint32_t dim = hv.dim;
    const uint32_t block_size = hv.block_size;
    const bool wire_asym = hv.quant_mode == static_cast<uint8_t>(PtqQuantMode::Asymmetric);
    if (((hv.flags & kPtqFlagAsymmetric) != 0) != wire_asym) {
        return fail(PtqStatus::MalformedPayload);
    }

    const PtqRotation rotation = static_cast<PtqRotation>(hv.rotation_mode);
    std::vector<std::vector<float>> rotations(hv.heads);
    for (uint32_t h = 0; h < hv.heads; ++h) {
        if (!ptq_make_rotation(dim, hv.seed, hv.layer, hv.head + h, rotation,
                               rotations[h])) {
            return fail(PtqStatus::MalformedPayload);
        }
    }

    std::vector<float> rotated(hv.elements, 0.0f);
    const uint8_t * meta = wire + kPtqHeaderBytes;
    const uint8_t * codes = wire + hv.code_offset;
    size_t mo = 0;
    size_t co = 0;

    PtqStats st;
    st.elements = hv.elements;
    st.rows = hv.rows;
    st.dim = dim;
    st.heads = hv.heads;
    st.blocks = hv.blocks;
    st.layer_id = hv.layer;
    st.head_id = hv.head;
    st.raw_bytes = hv.raw_bytes;
    st.wire_bytes = hv.wire_bytes;
    st.header_bytes = kPtqHeaderBytes;
    st.meta_bytes = hv.meta_bytes;
    st.code_bytes = hv.code_bytes;
    st.padding_bytes = hv.padded_meta - hv.meta_bytes;
    st.memory_ratio = static_cast<double>(hv.wire_bytes) / static_cast<double>(hv.raw_bytes);
    st.compression_ratio = static_cast<double>(hv.raw_bytes) / static_cast<double>(hv.wire_bytes);
    st.bits_per_value = static_cast<double>(hv.wire_bytes) * 8.0 /
                        static_cast<double>(hv.elements);
    st.rotation_used = rotation;
    st.rotated = (hv.flags & kPtqFlagRotated) != 0;
    st.asymmetric = wire_asym;
    st.bits_min = 0xFF;
    st.bits_max = 0;

    for (uint32_t bi = 0; bi < hv.blocks; ++bi) {
        const uint32_t start = bi * block_size;
        const uint32_t count = static_cast<uint32_t>(
            std::min<uint64_t>(block_size, hv.elements - start));
        if (mo >= hv.meta_bytes) return fail(PtqStatus::MalformedPayload);
        const uint8_t tagbits = meta[mo++];
        const uint8_t tag = tagbits & 0x3u;
        const uint8_t bits1 = (tagbits >> 2) & 0xFu;
        const bool has_res = (tagbits & (1u << 6)) != 0;
        const bool asym = (tagbits & (1u << 7)) != 0;
        if (tag > kPtqTagRaw) return fail(PtqStatus::MalformedPayload);

        if (tag == kPtqTagRaw) {
            if (bits1 != 0 || has_res || asym) return fail(PtqStatus::MalformedPayload);
            const uint64_t need = static_cast<uint64_t>(count) * 4ull;
            if (co + need > hv.code_bytes) return fail(PtqStatus::MalformedPayload);
            for (uint32_t i = 0; i < count; ++i) {
                const uint32_t b = get_u32(codes + co + static_cast<size_t>(i) * 4);
                float f;
                std::memcpy(&f, &b, sizeof(f));
                if (!std::isfinite(f)) return fail(PtqStatus::NonFiniteDecoded);
                rotated[start + i] = f;
            }
            co += static_cast<size_t>(need);
            ++st.raw_blocks;
            continue;
        }

        if (bits1 < 1 || bits1 > kPtqMaxBits) return fail(PtqStatus::MalformedPayload);
        if (asym != wire_asym) return fail(PtqStatus::MalformedPayload);
        if (mo + 2 > hv.meta_bytes) return fail(PtqStatus::MalformedPayload);
        const float scale1 = bf16_to_f32(get_u16(meta + mo));
        mo += 2;
        float zero1 = 0.0f;
        if (asym) {
            if (mo + 2 > hv.meta_bytes) return fail(PtqStatus::MalformedPayload);
            zero1 = bf16_to_f32(get_u16(meta + mo));
            mo += 2;
            if (!std::isfinite(zero1)) return fail(PtqStatus::MalformedPayload);
        }
        uint8_t bits2 = 0;
        float scale2 = 0.0f;
        if (has_res) {
            if (tag != kPtqTagResidual) return fail(PtqStatus::MalformedPayload);
            if (mo + 3 > hv.meta_bytes) return fail(PtqStatus::MalformedPayload);
            bits2 = meta[mo++];
            if (bits2 < 1 || bits2 > kPtqMaxBits) return fail(PtqStatus::MalformedPayload);
            scale2 = bf16_to_f32(get_u16(meta + mo));
            mo += 2;
            if (!std::isfinite(scale2) || scale2 < 0.0f) {
                return fail(PtqStatus::MalformedPayload);
            }
            ++st.residual_blocks;
        } else if (tag == kPtqTagResidual) {
            return fail(PtqStatus::MalformedPayload);
        }
        if (!std::isfinite(scale1) || scale1 < 0.0f) {
            return fail(PtqStatus::MalformedPayload);
        }

        const size_t c1 = (static_cast<size_t>(count) * bits1 + 7) / 8;
        const size_t c2 = has_res
            ? (static_cast<size_t>(count) * bits2 + 7) / 8 : 0;
        if (co + c1 + c2 > hv.code_bytes) return fail(PtqStatus::MalformedPayload);

        std::vector<uint8_t> raw1(count);
        if (!unpack_codes(codes + co, c1, count, bits1, raw1.data())) {
            return fail(PtqStatus::MalformedPayload);
        }
        if (asym) {
            if (scale1 == 0.0f) {
                for (uint32_t i = 0; i < count; ++i) {
                    if (raw1[i] != 0) return fail(PtqStatus::MalformedPayload);
                }
            }
        } else {
            const uint32_t qmax = (1u << (bits1 - 1)) - 1u;
            for (uint32_t i = 0; i < count; ++i) {
                if (raw1[i] > 2u * qmax) return fail(PtqStatus::MalformedPayload);
                if (scale1 == 0.0f && raw1[i] != qmax) {
                    return fail(PtqStatus::MalformedPayload);
                }
            }
        }
        ptq_dequant_block(codes + co, count, bits1, asym, scale1, zero1,
                          rotated.data() + start);

        if (has_res) {
            std::vector<uint8_t> raw2(count);
            if (!unpack_codes(codes + co + c1, c2, count, bits2, raw2.data())) {
                return fail(PtqStatus::MalformedPayload);
            }
            const uint32_t qmax2 = (1u << (bits2 - 1)) - 1u;
            for (uint32_t i = 0; i < count; ++i) {
                if (raw2[i] > 2u * qmax2) return fail(PtqStatus::MalformedPayload);
                if (scale2 == 0.0f && raw2[i] != qmax2) {
                    return fail(PtqStatus::MalformedPayload);
                }
            }
            std::vector<float> r2(count);
            ptq_dequant_block(codes + co + c1, count, bits2, false, scale2, 0.0f,
                              r2.data());
            for (uint32_t i = 0; i < count; ++i) {
                rotated[start + i] += r2[i];
            }
        }
        co += c1 + c2;
        ++st.bits_histogram[std::min<uint8_t>(bits1, 8)];
        st.bits_min = std::min<uint8_t>(st.bits_min, bits1);
        st.bits_max = std::max<uint8_t>(st.bits_max, bits1);
    }

    if (mo != hv.meta_bytes) return fail(PtqStatus::MalformedPayload);
    if (co != hv.code_bytes) return fail(PtqStatus::MalformedPayload);
    if (((hv.flags & kPtqFlagResidual) != 0) != (st.residual_blocks > 0)) {
        return fail(PtqStatus::MalformedPayload);
    }
    if (((hv.flags & kPtqFlagRawFallback) != 0) != (st.raw_blocks > 0)) {
        return fail(PtqStatus::MalformedPayload);
    }
    if (hv.residual_blocks != st.residual_blocks) {
        return fail(PtqStatus::MalformedPayload);
    }
    if (st.bits_min == 0xFF) st.bits_min = 0;
    if (hv.bits_min != st.bits_min || hv.bits_max != st.bits_max) {
        return fail(PtqStatus::MalformedPayload);
    }

    // Inverse rotation, finiteness.
    out.resize(hv.elements);
    const uint64_t row_width = static_cast<uint64_t>(dim) * hv.heads;
    for (uint32_t row = 0; row < hv.rows; ++row) {
        for (uint32_t h = 0; h < hv.heads; ++h) {
            const size_t off = static_cast<size_t>(row) * row_width + h * dim;
            rotate_inverse(rotations[h], rotated.data() + off,
                           out.data() + off, dim);
            for (uint32_t j = 0; j < dim; ++j) {
                if (!std::isfinite(out[off + j])) {
                    out.clear();
                    return fail(PtqStatus::NonFiniteDecoded);
                }
            }
        }
    }

    st.rotated = rotation != PtqRotation::Identity;
    st.residual_used = st.residual_blocks > 0;
    st.raw_fallback_used = st.raw_blocks > 0;
    st.error_metrics_valid = false;
    st.status = PtqStatus::Ok;
    if (stats != nullptr) *stats = st;
    return PtqStatus::Ok;
}

// -----------------------------------------------------------------------------
// Public: spans
// -----------------------------------------------------------------------------

PtqStatus ptq_wire_spans(const uint8_t * wire, size_t wire_len, PtqSpans & out) {
    HeaderView hv;
    const PtqStatus ps = parse_header(wire, wire_len, hv);
    if (ps != PtqStatus::Ok) return ps;
    out.header_bytes = kPtqHeaderBytes;
    out.meta_offset = kPtqHeaderBytes;
    out.meta_bytes = hv.meta_bytes;
    out.padding_bytes = hv.padded_meta - hv.meta_bytes;
    out.code_offset = hv.code_offset;
    out.code_bytes = hv.code_bytes;
    out.wire_bytes = hv.wire_bytes;
    out.blocks = hv.blocks;
    out.block_size = hv.block_size;
    out.dim = hv.dim;
    out.heads = hv.heads;
    return PtqStatus::Ok;
}

} // namespace ptq
} // namespace cyber_llama
