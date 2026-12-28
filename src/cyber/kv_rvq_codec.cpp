// Clean-room deterministic classical CPU residual vector quantization (RVQ/VQ)
// codec for KV matrices. Standard C++17 library only; no quantum, GPU or
// accelerator claim. Deterministic: identical inputs/configuration produce
// bit-identical wire bytes.

#include "cyber_llama/kv_rvq_codec.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <utility>

namespace cyber_llama {
namespace kvrvq {

namespace {

// --- wire constants ---------------------------------------------------------

constexpr uint8_t kMagic[4] = {'K', 'V', 'R', 'Q'};
constexpr uint8_t kFlagRotated   = 1u << 0;
constexpr uint8_t kFlagLossless  = 1u << 1;
constexpr uint8_t kFlagAdaptive  = 1u << 2;
constexpr uint8_t kFlagHasRaw    = 1u << 3;
constexpr uint8_t kFlagCodebookF16 = 1u << 4;
constexpr uint8_t kFlagRowRotate = 1u << 5;
constexpr uint8_t kKnownFlags    = kFlagRotated | kFlagLossless | kFlagAdaptive |
                                   kFlagHasRaw | kFlagCodebookF16 | kFlagRowRotate;

constexpr uint64_t kFnvOffset = 14695981039346656037ULL;
constexpr uint64_t kFnvPrime  = 1099511628211ULL;

constexpr uint64_t kShaK[64] = {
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

struct Sha256Ctx {
    uint32_t h[8];
    uint64_t bitlen = 0;
    uint8_t buf[64];
    size_t buflen = 0;
};

inline uint32_t rotr32(uint32_t x, uint32_t n) {
    return (x >> n) | (x << (32u - n));
}

void sha256_init(Sha256Ctx & c) {
    c.h[0] = 0x6a09e667u; c.h[1] = 0xbb67ae85u;
    c.h[2] = 0x3c6ef372u; c.h[3] = 0xa54ff53au;
    c.h[4] = 0x510e527fu; c.h[5] = 0x9b05688cu;
    c.h[6] = 0x1f83d9abu; c.h[7] = 0x5be0cd19u;
    c.bitlen = 0;
    c.buflen = 0;
}

void sha256_compress(Sha256Ctx & c, const uint8_t block[64]) {
    uint32_t w[64];
    for (int i = 0; i < 16; ++i) {
        w[i] = (uint32_t(block[i * 4]) << 24) |
               (uint32_t(block[i * 4 + 1]) << 16) |
               (uint32_t(block[i * 4 + 2]) << 8) |
               uint32_t(block[i * 4 + 3]);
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
        const uint32_t temp1 = h + S1 + ch + kShaK[i] + w[i];
        const uint32_t S0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
        const uint32_t maj = (a & b) ^ (a & cc) ^ (b & cc);
        const uint32_t temp2 = S0 + maj;
        h = g; g = f; f = e; e = d + temp1;
        d = cc; cc = b; b = a; a = temp1 + temp2;
    }
    c.h[0] += a; c.h[1] += b; c.h[2] += cc; c.h[3] += d;
    c.h[4] += e; c.h[5] += f; c.h[6] += g; c.h[7] += h;
}

void sha256_update(Sha256Ctx & c, const uint8_t * data, size_t len) {
    if (!data || len == 0) return;
    c.bitlen += static_cast<uint64_t>(len) * 8ull;
    while (len > 0) {
        const size_t take = std::min(len, sizeof(c.buf) - c.buflen);
        std::memcpy(c.buf + c.buflen, data, take);
        c.buflen += take;
        data += take;
        len -= take;
        if (c.buflen == sizeof(c.buf)) {
            sha256_compress(c, c.buf);
            c.buflen = 0;
        }
    }
}

void sha256_final(Sha256Ctx & c, uint8_t out[32]) {
    const uint64_t bitlen = c.bitlen;
    c.buf[c.buflen++] = 0x80u;
    if (c.buflen > 56) {
        while (c.buflen < 64) c.buf[c.buflen++] = 0;
        sha256_compress(c, c.buf);
        c.buflen = 0;
    }
    while (c.buflen < 56) c.buf[c.buflen++] = 0;
    for (int i = 7; i >= 0; --i) {
        c.buf[c.buflen++] = static_cast<uint8_t>((bitlen >> (8 * i)) & 0xffu);
    }
    sha256_compress(c, c.buf);
    for (int i = 0; i < 8; ++i) {
        out[i * 4] = static_cast<uint8_t>((c.h[i] >> 24) & 0xffu);
        out[i * 4 + 1] = static_cast<uint8_t>((c.h[i] >> 16) & 0xffu);
        out[i * 4 + 2] = static_cast<uint8_t>((c.h[i] >> 8) & 0xffu);
        out[i * 4 + 3] = static_cast<uint8_t>(c.h[i] & 0xffu);
    }
}

void sha256_bytes(const uint8_t * data, size_t len, uint8_t out[32]) {
    Sha256Ctx c;
    sha256_init(c);
    sha256_update(c, data, len);
    sha256_final(c, out);
}

std::string hex32(const uint8_t d[32]) {
    static const char * hex = "0123456789abcdef";
    std::string s;
    s.resize(64);
    for (int i = 0; i < 32; ++i) {
        s[static_cast<size_t>(i) * 2] = hex[(d[i] >> 4) & 0xf];
        s[static_cast<size_t>(i) * 2 + 1] = hex[d[i] & 0xf];
    }
    return s;
}

// --- little-endian / bit helpers -------------------------------------------

void put_u16(std::vector<uint8_t> & b, uint16_t v) {
    b.push_back(static_cast<uint8_t>(v & 0xffu));
    b.push_back(static_cast<uint8_t>((v >> 8) & 0xffu));
}

void put_u32(std::vector<uint8_t> & b, uint32_t v) {
    for (int i = 0; i < 4; ++i) b.push_back(static_cast<uint8_t>((v >> (8 * i)) & 0xffu));
}

void put_f32(std::vector<uint8_t> & b, float f) {
    uint32_t bits = 0;
    std::memcpy(&bits, &f, sizeof(bits));
    put_u32(b, bits);
}

void write_u16(uint8_t * p, uint16_t v) {
    p[0] = static_cast<uint8_t>(v & 0xffu);
    p[1] = static_cast<uint8_t>((v >> 8) & 0xffu);
}

void write_u32(uint8_t * p, uint32_t v) {
    for (int i = 0; i < 4; ++i) p[i] = static_cast<uint8_t>((v >> (8 * i)) & 0xffu);
}

void write_u64(uint8_t * p, uint64_t v) {
    for (int i = 0; i < 8; ++i) p[i] = static_cast<uint8_t>((v >> (8 * i)) & 0xffu);
}

uint16_t get_u16(const uint8_t * p) {
    return static_cast<uint16_t>(uint16_t(p[0]) | (uint16_t(p[1]) << 8));
}

uint32_t get_u32(const uint8_t * p) {
    return uint32_t(p[0]) | (uint32_t(p[1]) << 8) |
           (uint32_t(p[2]) << 16) | (uint32_t(p[3]) << 24);
}

uint64_t get_u64(const uint8_t * p) {
    uint64_t v = 0;
    for (int i = 0; i < 8; ++i) v |= uint64_t(p[i]) << (8 * i);
    return v;
}

float get_f32(const uint8_t * p) {
    const uint32_t bits = get_u32(p);
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

inline bool is_pow2(uint32_t x) { return x >= 1u && (x & (x - 1u)) == 0u; }

inline uint8_t ceil_log2_u32(uint32_t k) {
    uint8_t bits = 0;
    uint32_t v = 1;
    while (v < k) {
        v <<= 1;
        ++bits;
    }
    return bits;
}

uint32_t read_bits_lsb(const uint8_t * p, size_t bitpos, uint32_t nbits) {
    uint32_t v = 0;
    for (uint32_t i = 0; i < nbits; ++i) {
        const size_t bp = bitpos + i;
        const uint32_t bit = (p[bp >> 3] >> (bp & 7u)) & 1u;
        v |= bit << i;
    }
    return v;
}

void write_bits_lsb(uint8_t * p, size_t bitpos, uint32_t nbits, uint32_t v) {
    for (uint32_t i = 0; i < nbits; ++i) {
        if ((v >> i) & 1u) {
            const size_t bp = bitpos + i;
            p[bp >> 3] = static_cast<uint8_t>(p[bp >> 3] | (1u << (bp & 7u)));
        }
    }
}

// --- binary16 ---------------------------------------------------------------

uint16_t f32_to_f16_bits(float f) {
    uint32_t x = 0;
    std::memcpy(&x, &f, sizeof(x));
    const uint32_t sign = (x >> 16) & 0x8000u;
    const uint32_t exp = (x >> 23) & 0xffu;
    const uint32_t mant = x & 0x7fffffu;
    if (exp == 0xffu) {
        if (mant == 0) return static_cast<uint16_t>(sign | 0x7c00u);
        return static_cast<uint16_t>(sign | 0x7e00u);
    }
    const int32_t e = static_cast<int32_t>(exp) - 127;
    if (e > 15) return static_cast<uint16_t>(sign | 0x7c00u);
    if (e >= -14) {
        uint32_t he = static_cast<uint32_t>(e + 15);
        uint32_t hm = mant >> 13;
        const uint32_t rem = mant & 0x1fffu;
        if (rem > 0x1000u || (rem == 0x1000u && (hm & 1u) != 0u)) {
            ++hm;
            if (hm == 0x400u) { hm = 0; ++he; }
        }
        if (he >= 31u) return static_cast<uint16_t>(sign | 0x7c00u);
        return static_cast<uint16_t>(sign | (he << 10) | hm);
    }
    const int32_t shift = -e - 1;
    if (shift >= 32) return static_cast<uint16_t>(sign);
    const uint32_t full = mant | 0x800000u;
    uint32_t q = full >> shift;
    const uint32_t rem_mask = (1u << shift) - 1u;
    const uint32_t rem = full & rem_mask;
    const uint32_t half = 1u << (shift - 1);
    if (rem > half || (rem == half && (q & 1u) != 0u)) ++q;
    if (q >= 0x400u) return static_cast<uint16_t>(sign | 0x0400u);
    return static_cast<uint16_t>(sign | q);
}

float f16_bits_to_f32(uint16_t h) {
    const uint32_t sign = (h & 0x8000u) ? 0x80000000u : 0u;
    const uint32_t exp = (h >> 10) & 0x1fu;
    const uint32_t mant = h & 0x3ffu;
    uint32_t bits = 0;
    if (exp == 0u) {
        if (mant == 0u) {
            bits = sign;
        } else {
            uint32_t m = mant;
            int32_t e = -14;
            while ((m & 0x400u) == 0u) { m <<= 1; --e; }
            m &= 0x3ffu;
            bits = sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13);
        }
    } else if (exp == 31u) {
        bits = sign | 0x7f800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

bool round_to_f16(double v, uint16_t & hbits, double & rounded) {
    if (!std::isfinite(v)) return false;
    const float vf = static_cast<float>(v);
    if (!std::isfinite(vf)) return false;
    uint16_t h = f32_to_f16_bits(vf);
    if ((h & 0x7c00u) == 0x7c00u) return false;
    if ((h & 0x7fffu) == 0u) h = 0u; // canonical +0
    const double r = static_cast<double>(f16_bits_to_f32(h));
    if (!std::isfinite(r)) return false;
    hbits = h;
    rounded = r;
    return true;
}

// --- deterministic PRNG / FWHT / k-means ------------------------------------

struct SplitMix64 {
    uint64_t state;
    explicit SplitMix64(uint64_t s) : state(s) {}
    uint64_t next() {
        uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }
    double unit() {
        return static_cast<double>(next() >> 11) * (1.0 / 9007199254740992.0);
    }
};

uint64_t mix_seed(uint64_t seed, uint64_t a, uint64_t b) {
    SplitMix64 r(seed ^ (a * 0xd1b54a32d192ed03ULL) ^ (b + 0x9e3779b97f4a7c15ULL));
    return r.next();
}

void fwht_normalized(double * p, size_t n) {
    for (size_t h = 1; h < n; h <<= 1) {
        for (size_t i = 0; i < n; i += (h << 1)) {
            for (size_t j = 0; j < h; ++j) {
                const double x = p[i + j];
                const double y = p[i + j + h];
                p[i + j] = x + y;
                p[i + j + h] = x - y;
            }
        }
    }
    const double inv = 1.0 / std::sqrt(static_cast<double>(n));
    for (size_t i = 0; i < n; ++i) p[i] *= inv;
}

double sq_dist(const double * a, const double * b, uint32_t dim) {
    double s = 0.0;
    for (uint32_t d = 0; d < dim; ++d) {
        const double diff = a[d] - b[d];
        s += diff * diff;
    }
    return s;
}

KvRvqStatus kmeans_impl(const double * samples, uint32_t n, uint32_t dim,
                        uint32_t k, uint32_t max_iters, double tolerance,
                        uint64_t seed, std::vector<double> & centroids,
                        uint32_t & iters_out, double & distortion_out) {
    centroids.assign(static_cast<size_t>(k) * dim, 0.0);
    iters_out = 0;
    distortion_out = 0.0;
    if (n == 0 || dim == 0 || k == 0 || k > 256) {
        return KvRvqStatus::InsufficientTraining;
    }
    if (max_iters < kKvRvqMinIters || max_iters > kKvRvqMaxIters) {
        return KvRvqStatus::InvalidArgument;
    }
    for (uint64_t i = 0; i < static_cast<uint64_t>(n) * dim; ++i) {
        if (!std::isfinite(samples[i])) return KvRvqStatus::NonFiniteInput;
    }

    if (k == 1) {
        for (uint32_t d = 0; d < dim; ++d) {
            double s = 0.0;
            for (uint32_t i = 0; i < n; ++i) s += samples[static_cast<size_t>(i) * dim + d];
            centroids[d] = s / static_cast<double>(n);
        }
        double dist = 0.0;
        for (uint32_t i = 0; i < n; ++i) {
            dist += sq_dist(samples + static_cast<size_t>(i) * dim, centroids.data(), dim);
        }
        iters_out = 1;
        distortion_out = dist;
        return KvRvqStatus::Ok;
    }

    SplitMix64 rng(seed);
    std::vector<double> mind(static_cast<size_t>(n), std::numeric_limits<double>::infinity());
    uint32_t first = static_cast<uint32_t>(rng.next() % n);
    std::memcpy(&centroids[0], samples + static_cast<size_t>(first) * dim,
                static_cast<size_t>(dim) * sizeof(double));
    for (uint32_t i = 0; i < n; ++i) {
        mind[i] = sq_dist(samples + static_cast<size_t>(i) * dim, centroids.data(), dim);
    }
    for (uint32_t c = 1; c < k; ++c) {
        double total = 0.0;
        for (uint32_t i = 0; i < n; ++i) total += mind[i];
        uint32_t chosen = 0;
        bool found = false;
        if (total > 0.0 && std::isfinite(total)) {
            const double target = rng.unit() * total;
            double running = 0.0;
            for (uint32_t i = 0; i < n; ++i) {
                running += mind[i];
                if (mind[i] > 0.0 && running > target) {
                    chosen = i;
                    found = true;
                    break;
                }
            }
            if (!found) {
                double best = 0.0;
                for (uint32_t i = 0; i < n; ++i) {
                    if (mind[i] > best) { best = mind[i]; chosen = i; found = true; }
                }
            }
        }
        if (!found) {
            chosen = (first + c) % n;
        }
        const double * src = samples + static_cast<size_t>(chosen) * dim;
        double * dst = &centroids[static_cast<size_t>(c) * dim];
        std::memcpy(dst, src, static_cast<size_t>(dim) * sizeof(double));
        for (uint32_t i = 0; i < n; ++i) {
            const double d2 = sq_dist(samples + static_cast<size_t>(i) * dim, dst, dim);
            if (d2 < mind[i]) mind[i] = d2;
        }
    }

    std::vector<uint32_t> assign(static_cast<size_t>(n), 0xffffffffu);
    std::vector<double> sums(static_cast<size_t>(k) * dim, 0.0);
    std::vector<uint32_t> counts(static_cast<size_t>(k), 0);
    double prev_dist = std::numeric_limits<double>::infinity();
    uint32_t iters = 0;
    for (uint32_t it = 0; it < max_iters; ++it) {
        ++iters;
        bool changed = false;
        double dist = 0.0;
        for (uint32_t i = 0; i < n; ++i) {
            const double * x = samples + static_cast<size_t>(i) * dim;
            uint32_t best = 0;
            double bestd = std::numeric_limits<double>::infinity();
            for (uint32_t c = 0; c < k; ++c) {
                const double d2 = sq_dist(x, &centroids[static_cast<size_t>(c) * dim], dim);
                if (d2 < bestd) { bestd = d2; best = c; }
            }
            if (assign[i] != best) { assign[i] = best; changed = true; }
            dist += bestd;
        }
        std::fill(sums.begin(), sums.end(), 0.0);
        std::fill(counts.begin(), counts.end(), 0u);
        for (uint32_t i = 0; i < n; ++i) {
            const uint32_t c = assign[i];
            ++counts[c];
            const double * x = samples + static_cast<size_t>(i) * dim;
            double * s = &sums[static_cast<size_t>(c) * dim];
            for (uint32_t d = 0; d < dim; ++d) s[d] += x[d];
        }
        for (uint32_t c = 0; c < k; ++c) {
            if (counts[c] == 0) continue;
            const double inv = 1.0 / static_cast<double>(counts[c]);
            double * dst = &centroids[static_cast<size_t>(c) * dim];
            const double * s = &sums[static_cast<size_t>(c) * dim];
            for (uint32_t d = 0; d < dim; ++d) dst[d] = s[d] * inv;
        }
        if (!changed) { prev_dist = dist; break; }
        if (tolerance > 0.0 && std::isfinite(prev_dist) && prev_dist > 0.0 &&
            (prev_dist - dist) <= tolerance * prev_dist) {
            prev_dist = dist;
            break;
        }
        prev_dist = dist;
    }
    iters_out = iters;

    double final_dist = 0.0;
    for (uint32_t i = 0; i < n; ++i) {
        const double * x = samples + static_cast<size_t>(i) * dim;
        double bestd = std::numeric_limits<double>::infinity();
        for (uint32_t c = 0; c < k; ++c) {
            const double d2 = sq_dist(x, &centroids[static_cast<size_t>(c) * dim], dim);
            if (d2 < bestd) bestd = d2;
        }
        final_dist += bestd;
    }
    distortion_out = final_dist;
    return KvRvqStatus::Ok;
}

// --- shared codebook / row reconstruction representation -------------------

struct CodebookSet {
    uint32_t stages = 0;
    uint32_t subquantizers = 0;
    uint32_t sub_dim = 0;
    uint32_t block_dim = 0;
    uint32_t blocks_per_row = 0;
    uint32_t row_width = 0;
    bool rotated = false;
    bool row_rotate = false;
    uint32_t padded_row_len = 0;
    uint16_t cb_size[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    uint8_t cb_bits[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    std::vector<double> cb[8];
    std::vector<uint16_t> cb16[8];

    const double * centroid(uint32_t s, uint32_t q, uint32_t code) const {
        return &cb[s][(static_cast<size_t>(q) * cb_size[s] + code) * sub_dim];
    }

    void add_code(uint32_t s, uint32_t block, uint32_t q, uint32_t code,
                  std::vector<double> & buf) const {
        const double * src = centroid(s, q, code);
        double * dst = &buf[static_cast<size_t>(block) * block_dim +
                            static_cast<size_t>(q) * sub_dim];
        for (uint32_t d = 0; d < sub_dim; ++d) dst[d] += src[d];
    }
};

bool finalize_row(const CodebookSet & cbs, std::vector<double> & buf,
                  float scale, float * out_row) {
    // Normalized FWHT is its own inverse (symmetric orthonormal matrix).
    if (cbs.rotated) {
        if (cbs.row_rotate) {
            fwht_normalized(buf.data(), cbs.padded_row_len);
        } else {
            for (uint32_t b = 0; b < cbs.blocks_per_row; ++b) {
                fwht_normalized(&buf[static_cast<size_t>(b) * cbs.block_dim], cbs.block_dim);
            }
        }
    }
    const double sc = static_cast<double>(scale);
    for (uint32_t i = 0; i < cbs.row_width; ++i) {
        const double v = buf[i] * sc;
        if (!std::isfinite(v)) return false;
        const float f = static_cast<float>(v);
        if (!std::isfinite(f)) return false;
        out_row[i] = f;
    }
    return true;
}

// --- wire building helpers -------------------------------------------------

std::vector<uint8_t> build_lossless_wire(const float * data, uint32_t rows, uint32_t width) {
    const uint64_t elements = static_cast<uint64_t>(rows) * width;
    const uint64_t payload_len = elements * 4ull;
    std::vector<uint8_t> wire;
    wire.reserve(kKvRvqHeaderBytes + static_cast<size_t>(payload_len) + kKvRvqTrailerBytes);
    wire.resize(kKvRvqHeaderBytes, 0);
    std::memcpy(wire.data(), kMagic, 4);
    write_u16(wire.data() + 4, kKvRvqWireVersion);
    wire[6] = kFlagLossless;
    wire[7] = 0;
    write_u32(wire.data() + 8, width);
    write_u32(wire.data() + 12, rows);
    write_u64(wire.data() + 32, payload_len);
    // payload: raw f32 bits in original row-major order
    for (uint64_t i = 0; i < elements; ++i) put_f32(wire, data[i]);
    // compute checksum over header[0..40) + payload
    uint64_t h = kFnvOffset;
    for (size_t i = 0; i < 40; ++i) {
        h ^= wire[i];
        h *= kFnvPrime;
    }
    for (size_t i = 0; i < static_cast<size_t>(payload_len); ++i) {
        h ^= wire[kKvRvqHeaderBytes + i];
        h *= kFnvPrime;
    }
    write_u64(wire.data() + 40, h);
    uint8_t digest[32];
    sha256_bytes(wire.data(), kKvRvqHeaderBytes + static_cast<size_t>(payload_len), digest);
    wire.insert(wire.end(), digest, digest + 32);
    return wire;
}

std::vector<uint8_t> build_quant_wire(const CodebookSet & cbs,
                                      const uint32_t rows,
                                      const std::vector<uint8_t> & plan_stages,
                                      const std::vector<uint8_t> & plan_raw,
                                      const std::vector<float> & plan_scale,
                                      const std::vector<uint16_t> & codes,
                                      const float * data,
                                      bool adaptive) {
    const uint32_t blocks = cbs.blocks_per_row;
    const uint32_t subq = cbs.subquantizers;
    const uint64_t nsamples = static_cast<uint64_t>(rows) * blocks;

    bool any_raw = false;
    for (uint32_t r = 0; r < rows; ++r) {
        if (plan_raw[r]) { any_raw = true; break; }
    }

    std::vector<uint8_t> payload;
    // 1. codebooks (binary16)
    for (uint32_t s = 0; s < cbs.stages; ++s) {
        const size_t n = static_cast<size_t>(subq) * cbs.cb_size[s] * cbs.sub_dim;
        for (size_t i = 0; i < n; ++i) put_u16(payload, cbs.cb16[s][i]);
    }
    // 2. row tags
    const uint32_t tag_bits = 1u + (adaptive ? 3u : 0u);
    const uint64_t tag_total_bits = static_cast<uint64_t>(rows) * tag_bits;
    const size_t tag_bytes = static_cast<size_t>((tag_total_bits + 7ull) / 8ull);
    std::vector<uint8_t> tags(tag_bytes, 0);
    for (uint32_t r = 0; r < rows; ++r) {
        uint32_t bits = plan_raw[r] ? 1u : 0u;
        if (adaptive) {
            const uint32_t st = plan_raw[r] ? 0u : static_cast<uint32_t>(plan_stages[r] - 1u);
            bits |= (st & 7u) << 1;
        }
        write_bits_lsb(tags.data(), static_cast<size_t>(r) * tag_bits, tag_bits, bits);
    }
    payload.insert(payload.end(), tags.begin(), tags.end());
    // 3. row payloads
    for (uint32_t r = 0; r < rows; ++r) {
        if (plan_raw[r]) {
            const float * row = data + static_cast<size_t>(r) * cbs.row_width;
            for (uint32_t i = 0; i < cbs.row_width; ++i) put_f32(payload, row[i]);
            continue;
        }
        put_f32(payload, plan_scale[r]);
        const uint32_t used = plan_stages[r];
        uint64_t total_bits = 0;
        for (uint32_t s = 0; s < used; ++s) {
            total_bits += static_cast<uint64_t>(blocks) * subq * cbs.cb_bits[s];
        }
        const size_t code_bytes = static_cast<size_t>((total_bits + 7ull) / 8ull);
        std::vector<uint8_t> row_bytes(code_bytes, 0);
        size_t bitpos = 0;
        for (uint32_t s = 0; s < used; ++s) {
            const uint32_t bits = cbs.cb_bits[s];
            if (bits == 0) continue;
            for (uint32_t b = 0; b < blocks; ++b) {
                const uint64_t idx = static_cast<uint64_t>(r) * blocks + b;
                for (uint32_t q = 0; q < subq; ++q) {
                    const uint16_t code =
                        codes[(static_cast<size_t>(s) * nsamples + idx) * subq + q];
                    write_bits_lsb(row_bytes.data(), bitpos, bits, code);
                    bitpos += bits;
                }
            }
        }
        payload.insert(payload.end(), row_bytes.begin(), row_bytes.end());
    }

    std::vector<uint8_t> wire;
    wire.reserve(kKvRvqHeaderBytes + payload.size() + kKvRvqTrailerBytes);
    wire.resize(kKvRvqHeaderBytes, 0);
    std::memcpy(wire.data(), kMagic, 4);
    write_u16(wire.data() + 4, kKvRvqWireVersion);
    uint8_t flags = kFlagCodebookF16;
    if (cbs.rotated) flags |= kFlagRotated;
    if (cbs.row_rotate) flags |= kFlagRowRotate;
    if (adaptive) flags |= kFlagAdaptive;
    if (any_raw) flags |= kFlagHasRaw;
    wire[6] = flags;
    wire[7] = static_cast<uint8_t>(cbs.stages);
    write_u32(wire.data() + 8, cbs.row_width);
    write_u32(wire.data() + 12, rows);
    write_u16(wire.data() + 16, static_cast<uint16_t>(cbs.sub_dim));
    write_u16(wire.data() + 18, static_cast<uint16_t>(cbs.subquantizers));
    write_u32(wire.data() + 20, cbs.blocks_per_row);
    uint32_t stage_bits_packed = 0;
    for (uint32_t s = 0; s < kKvRvqMaxStages; ++s) {
        stage_bits_packed |= static_cast<uint32_t>(cbs.cb_bits[s] & 0x0fu) << (4u * s);
    }
    write_u32(wire.data() + 24, stage_bits_packed);
    write_u64(wire.data() + 32, static_cast<uint64_t>(payload.size()));
    wire.insert(wire.end(), payload.begin(), payload.end());
    uint64_t h = kFnvOffset;
    for (size_t i = 0; i < 40; ++i) {
        h ^= wire[i];
        h *= kFnvPrime;
    }
    for (size_t i = 0; i < payload.size(); ++i) {
        h ^= wire[kKvRvqHeaderBytes + i];
        h *= kFnvPrime;
    }
    write_u64(wire.data() + 40, h);
    uint8_t digest[32];
    sha256_bytes(wire.data(), kKvRvqHeaderBytes + payload.size(), digest);
    wire.insert(wire.end(), digest, digest + 32);
    return wire;
}

// --- decode implementation -------------------------------------------------

KvRvqStatus decode_impl(const uint8_t * wire, size_t wire_len,
                        std::vector<float> & out,
                        KvRvqStats * stats,
                        const KvRvqLimits & limits) {
    out.clear();
    if (stats) *stats = KvRvqStats{};
    auto fail = [&](KvRvqStatus st) {
        out.clear();
        if (stats) stats->status = st;
        return st;
    };
    if (!wire || wire_len == 0) return fail(KvRvqStatus::EmptyInput);
    if (wire_len < sizeof(kMagic)) return fail(KvRvqStatus::TruncatedWire);
    if (std::memcmp(wire, kMagic, 4) != 0) return fail(KvRvqStatus::BadMagic);
    if (wire_len < kKvRvqHeaderBytes) return fail(KvRvqStatus::TruncatedWire);
    const uint16_t version = get_u16(wire + 4);
    if (version != kKvRvqWireVersion) return fail(KvRvqStatus::UnsupportedVersion);
    const uint8_t flags = wire[6];
    if ((flags & ~kKnownFlags) != 0) return fail(KvRvqStatus::MalformedHeader);
    const uint8_t stages = wire[7];
    const uint32_t row_width = get_u32(wire + 8);
    const uint32_t rows = get_u32(wire + 12);
    const uint16_t sub_dim = get_u16(wire + 16);
    const uint16_t subquantizers = get_u16(wire + 18);
    const uint32_t blocks_per_row = get_u32(wire + 20);
    const uint32_t stage_bits_packed = get_u32(wire + 24);
    uint16_t cb_size[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    uint8_t stage_bits[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (uint32_t s = 0; s < 8; ++s) {
        stage_bits[s] = static_cast<uint8_t>((stage_bits_packed >> (4u * s)) & 0x0fu);
        if (stage_bits[s] >= 1 && stage_bits[s] <= 8) {
            cb_size[s] = static_cast<uint16_t>(1u << stage_bits[s]);
        }
    }
    const uint64_t payload_len = get_u64(wire + 32);
    const uint64_t checksum = get_u64(wire + 40);
    for (size_t i = 28; i < 32; ++i) {
        if (wire[i] != 0) return fail(KvRvqStatus::MalformedHeader);
    }
    for (size_t i = 48; i < 64; ++i) {
        if (wire[i] != 0) return fail(KvRvqStatus::MalformedHeader);
    }
    if (rows == 0 || row_width == 0) return fail(KvRvqStatus::MalformedHeader);
    if (rows > limits.max_rows || row_width > limits.max_row_width) {
        return fail(KvRvqStatus::DecodeLimit);
    }
    const uint64_t elements = static_cast<uint64_t>(rows) * row_width;
    if (elements > limits.max_elements || elements > kKvRvqMaxElements) {
        return fail(KvRvqStatus::DecodeLimit);
    }
    if (payload_len > kKvRvqMaxWireBytes ||
        payload_len > limits.max_wire_bytes ||
        wire_len > limits.max_wire_bytes) {
        return fail(KvRvqStatus::DecodeLimit);
    }
    if (payload_len > static_cast<uint64_t>(wire_len)) return fail(KvRvqStatus::TruncatedWire);
    const uint64_t expected_len = payload_len + kKvRvqHeaderBytes + kKvRvqTrailerBytes;
    if (expected_len > static_cast<uint64_t>(wire_len)) return fail(KvRvqStatus::TruncatedWire);
    if (expected_len < static_cast<uint64_t>(wire_len)) return fail(KvRvqStatus::TrailingData);

    const bool lossless = (flags & kFlagLossless) != 0;
    const bool rotated = (flags & kFlagRotated) != 0;
    const bool row_rotate = (flags & kFlagRowRotate) != 0;
    const bool adaptive = (flags & kFlagAdaptive) != 0;
    const bool has_raw_rows = (flags & kFlagHasRaw) != 0;
    const bool cb_f16 = (flags & kFlagCodebookF16) != 0;

    const uint8_t * payload = wire + kKvRvqHeaderBytes;

    if (lossless) {
        if (stages != 0 || sub_dim != 0 || subquantizers != 0 || blocks_per_row != 0 ||
            rotated || row_rotate || adaptive || has_raw_rows || cb_f16 ||
            stage_bits_packed != 0) {
            return fail(KvRvqStatus::MalformedHeader);
        }
        if (payload_len != elements * 4ull) return fail(KvRvqStatus::MalformedPayload);
    } else {
        if (!cb_f16) return fail(KvRvqStatus::MalformedHeader);
        if (stages < 1 || stages > kKvRvqMaxStages) return fail(KvRvqStatus::MalformedHeader);
        if (sub_dim != 4 && sub_dim != 8 && sub_dim != 16) {
            return fail(KvRvqStatus::MalformedHeader);
        }
        if (subquantizers < 1 || subquantizers > kKvRvqMaxSubquantizers) {
            return fail(KvRvqStatus::MalformedHeader);
        }
        const uint64_t block_dim = static_cast<uint64_t>(sub_dim) * subquantizers;
        if (block_dim == 0 || block_dim > kKvRvqMaxRowWidth || block_dim > 0xffffffffull) {
            return fail(KvRvqStatus::MalformedHeader);
        }
        if (row_rotate && !rotated) return fail(KvRvqStatus::MalformedHeader);
        if (rotated && !row_rotate && !is_pow2(static_cast<uint32_t>(block_dim))) {
            return fail(KvRvqStatus::MalformedHeader);
        }
        const uint64_t expect_blocks =
            (static_cast<uint64_t>(row_width) + block_dim - 1ull) / block_dim;
        if (expect_blocks == 0 || expect_blocks != blocks_per_row ||
            expect_blocks > 0xffffffffull) {
            return fail(KvRvqStatus::MalformedHeader);
        }
        if (row_rotate) {
            const uint64_t padded = expect_blocks * block_dim;
            if (padded == 0 || padded > kKvRvqMaxRowWidth * 2ull ||
                !is_pow2(static_cast<uint32_t>(padded)) || padded > 0xffffffffull) {
                return fail(KvRvqStatus::MalformedHeader);
            }
        }
        for (uint32_t s = 0; s < 8; ++s) {
            if (s < stages) {
                if (stage_bits[s] < 1 || stage_bits[s] > 8) {
                    return fail(KvRvqStatus::MalformedHeader);
                }
            } else if (stage_bits[s] != 0) {
                return fail(KvRvqStatus::MalformedHeader);
            }
        }
    }

    // Checksum over header[0..40) || payload.
    {
        uint64_t h = kFnvOffset;
        for (size_t i = 0; i < 40; ++i) {
            h ^= wire[i];
            h *= kFnvPrime;
        }
        for (size_t i = 0; i < static_cast<size_t>(payload_len); ++i) {
            h ^= payload[i];
            h *= kFnvPrime;
        }
        if (h != checksum) return fail(KvRvqStatus::ChecksumMismatch);
    }
    // SHA-256 trailer over header[0..64) || payload.
    {
        uint8_t digest[32];
        Sha256Ctx sc;
        sha256_init(sc);
        sha256_update(sc, wire, kKvRvqHeaderBytes);
        sha256_update(sc, payload, static_cast<size_t>(payload_len));
        sha256_final(sc, digest);
        if (std::memcmp(digest, wire + kKvRvqHeaderBytes + payload_len, 32) != 0) {
            return fail(KvRvqStatus::DigestMismatch);
        }
    }

    KvRvqStats local;
    local.row_width = row_width;
    local.rows = rows;
    local.sub_dim = sub_dim;
    local.subquantizers = subquantizers;
    local.stages = stages;
    for (uint32_t s = 0; s < 8; ++s) {
        local.stage_cb_size[s] = cb_size[s];
        local.stage_cb_bits[s] = stage_bits[s];
    }
    local.rotated = rotated;
    local.row_rotated = row_rotate;
    local.adaptive_stages = adaptive;
    local.lossless = lossless;
    local.raw_bytes = elements * 4ull;
    local.wire_bytes = wire_len;
    local.payload_bytes = payload_len;

    if (lossless) {
        out.resize(static_cast<size_t>(elements));
        for (uint64_t i = 0; i < elements; ++i) {
            const float f = get_f32(payload + static_cast<size_t>(i * 4ull));
            if (!std::isfinite(f)) return fail(KvRvqStatus::NonFinitePayload);
            out[static_cast<size_t>(i)] = f;
        }
        local.raw_rows = rows;
        local.raw_row_bytes = payload_len;
        local.memory_ratio = local.raw_bytes > 0
            ? static_cast<double>(local.wire_bytes) / static_cast<double>(local.raw_bytes) : 1.0;
        local.compression_ratio = local.wire_bytes > 0
            ? static_cast<double>(local.raw_bytes) / static_cast<double>(local.wire_bytes) : 1.0;
        local.status = KvRvqStatus::Ok;
        if (stats) *stats = local;
        return KvRvqStatus::Ok;
    }

    const uint32_t block_dim = static_cast<uint32_t>(sub_dim) * subquantizers;
    local.block_dim = block_dim;
    local.blocks_per_row = blocks_per_row;
    local.codebooks = stages * subquantizers;

    CodebookSet cbs;
    cbs.stages = stages;
    cbs.subquantizers = subquantizers;
    cbs.sub_dim = sub_dim;
    cbs.block_dim = block_dim;
    cbs.blocks_per_row = blocks_per_row;
    cbs.row_width = row_width;
    cbs.rotated = rotated;
    cbs.row_rotate = row_rotate;
    cbs.padded_row_len = blocks_per_row * block_dim;
    for (uint32_t s = 0; s < stages; ++s) {
        cbs.cb_size[s] = cb_size[s];
        cbs.cb_bits[s] = stage_bits[s];
        const size_t n = static_cast<size_t>(subquantizers) * cb_size[s] * sub_dim;
        cbs.cb[s].assign(n, 0.0);
        cbs.cb16[s].assign(n, 0);
    }

    size_t off = 0;
    uint64_t expected_cb_bytes = 0;
    for (uint32_t s = 0; s < stages; ++s) {
        expected_cb_bytes += static_cast<uint64_t>(subquantizers) * cb_size[s] * sub_dim * 2ull;
    }
    if (expected_cb_bytes > payload_len) return fail(KvRvqStatus::MalformedPayload);
    for (uint32_t s = 0; s < stages; ++s) {
        const size_t n = static_cast<size_t>(subquantizers) * cb_size[s] * sub_dim;
        for (size_t i = 0; i < n; ++i) {
            if (off + 2 > static_cast<size_t>(payload_len)) {
                return fail(KvRvqStatus::MalformedPayload);
            }
            const uint16_t h = get_u16(payload + off);
            off += 2;
            if ((h & 0x7c00u) == 0x7c00u) return fail(KvRvqStatus::MalformedPayload);
            const float f = f16_bits_to_f32(h);
            if (!std::isfinite(f)) return fail(KvRvqStatus::MalformedPayload);
            cbs.cb16[s][i] = h;
            cbs.cb[s][i] = static_cast<double>(f);
        }
    }
    local.codebook_bytes = expected_cb_bytes;

    const uint32_t tag_bits = 1u + (adaptive ? 3u : 0u);
    const uint64_t tag_total_bits = static_cast<uint64_t>(rows) * tag_bits;
    const uint64_t tag_bytes64 = (tag_total_bits + 7ull) / 8ull;
    if (tag_bytes64 > static_cast<uint64_t>(payload_len) ||
        off > static_cast<size_t>(payload_len) ||
        tag_bytes64 > static_cast<uint64_t>(payload_len - off)) {
        return fail(KvRvqStatus::MalformedPayload);
    }
    const size_t tag_bytes = static_cast<size_t>(tag_bytes64);
    const uint8_t * tags = payload + off;
    // Validate row tag padding bits in the final byte are zero.
    if ((tag_total_bits & 7ull) != 0 && tag_bytes > 0) {
        const uint32_t used = static_cast<uint32_t>(tag_total_bits & 7ull);
        const uint8_t mask = static_cast<uint8_t>(0xffu << used);
        if ((tags[tag_bytes - 1] & mask) != 0) return fail(KvRvqStatus::NonCanonical);
    }
    std::vector<uint8_t> row_raw(rows, 0);
    std::vector<uint8_t> row_stages(rows, 0);
    bool any_raw = false;
    for (uint32_t r = 0; r < rows; ++r) {
        const size_t bp = static_cast<size_t>(r) * tag_bits;
        const uint32_t rawbit = (tags[bp >> 3] >> (bp & 7u)) & 1u;
        row_raw[r] = static_cast<uint8_t>(rawbit);
        if (rawbit) any_raw = true;
        if (adaptive) {
            uint32_t stbits = 0;
            for (uint32_t i = 0; i < 3; ++i) {
                const size_t p = bp + 1 + i;
                stbits |= ((tags[p >> 3] >> (p & 7u)) & 1u) << i;
            }
            if (rawbit) {
                if (stbits != 0) return fail(KvRvqStatus::NonCanonical);
                row_stages[r] = 0;
            } else {
                if (stbits >= stages) return fail(KvRvqStatus::NonCanonical);
                row_stages[r] = static_cast<uint8_t>(stbits + 1);
            }
        } else {
            row_stages[r] = rawbit ? 0 : stages;
        }
    }
    if (any_raw != has_raw_rows) return fail(KvRvqStatus::NonCanonical);
    local.row_tag_bytes = tag_bytes;
    off += tag_bytes;

    out.assign(static_cast<size_t>(elements), 0.0f);
    std::vector<double> buf(static_cast<size_t>(blocks_per_row) * block_dim, 0.0);
    uint64_t scale_bytes = 0;
    uint64_t code_bytes = 0;
    uint64_t raw_row_bytes = 0;
    uint32_t raw_rows = 0;

    for (uint32_t r = 0; r < rows; ++r) {
        float * out_row = out.data() + static_cast<size_t>(r) * row_width;
        if (row_raw[r]) {
            const uint64_t need = static_cast<uint64_t>(row_width) * 4ull;
            if (off > static_cast<size_t>(payload_len) ||
                need > static_cast<uint64_t>(payload_len - off)) {
                return fail(KvRvqStatus::MalformedPayload);
            }
            for (uint32_t i = 0; i < row_width; ++i) {
                const float f = get_f32(payload + off + static_cast<size_t>(i) * 4);
                if (!std::isfinite(f)) return fail(KvRvqStatus::NonFinitePayload);
                out_row[i] = f;
            }
            off += static_cast<size_t>(need);
            raw_row_bytes += need;
            ++raw_rows;
            continue;
        }
        if (off + 4 > static_cast<size_t>(payload_len)) {
            return fail(KvRvqStatus::MalformedPayload);
        }
        const float scale = get_f32(payload + off);
        off += 4;
        scale_bytes += 4;
        if (!std::isfinite(scale) || scale < 0.0f) {
            return fail(KvRvqStatus::MalformedPayload);
        }
        const uint32_t used = row_stages[r];
        if (used < 1 || used > stages) return fail(KvRvqStatus::MalformedPayload);
        uint64_t total_bits = 0;
        for (uint32_t s = 0; s < used; ++s) {
            total_bits += static_cast<uint64_t>(blocks_per_row) * subquantizers * cbs.cb_bits[s];
        }
        const uint64_t code_bytes64 = (total_bits + 7ull) / 8ull;
        if (code_bytes64 > static_cast<uint64_t>(payload_len) ||
            off > static_cast<size_t>(payload_len) ||
            code_bytes64 > static_cast<uint64_t>(payload_len - off)) {
            return fail(KvRvqStatus::MalformedPayload);
        }
        const size_t row_code_bytes = static_cast<size_t>(code_bytes64);
        const uint8_t * cp = payload + off;
        std::fill(buf.begin(), buf.end(), 0.0);
        size_t bitpos = 0;
        for (uint32_t s = 0; s < used; ++s) {
            const uint32_t bits = cbs.cb_bits[s];
            if (bits == 0) {
                // cb_size == 1, code is implicitly 0
                for (uint32_t b = 0; b < blocks_per_row; ++b) {
                    for (uint32_t q = 0; q < subquantizers; ++q) {
                        cbs.add_code(s, b, q, 0, buf);
                    }
                }
                continue;
            }
            for (uint32_t b = 0; b < blocks_per_row; ++b) {
                for (uint32_t q = 0; q < subquantizers; ++q) {
                    const uint32_t code = read_bits_lsb(cp, bitpos, bits);
                    bitpos += bits;
                    if (code >= cbs.cb_size[s]) return fail(KvRvqStatus::NonCanonical);
                    cbs.add_code(s, b, q, code, buf);
                }
            }
        }
        // trailing pad bits in the row's final code byte must be zero
        const size_t pad_bits = row_code_bytes * 8u - static_cast<size_t>(total_bits);
        for (size_t i = 0; i < pad_bits; ++i) {
            const size_t bp = static_cast<size_t>(total_bits) + i;
            if (((cp[bp >> 3] >> (bp & 7u)) & 1u) != 0) {
                return fail(KvRvqStatus::NonCanonical);
            }
        }
        off += row_code_bytes;
        code_bytes += code_bytes64;
        if (!finalize_row(cbs, buf, scale, out_row)) {
            return fail(KvRvqStatus::NonFinitePayload);
        }
    }
    if (off != static_cast<size_t>(payload_len)) return fail(KvRvqStatus::MalformedPayload);

    local.scale_bytes = scale_bytes;
    local.code_bytes = code_bytes;
    local.raw_row_bytes = raw_row_bytes;
    local.raw_rows = raw_rows;
    local.payload_bytes = payload_len;
    local.memory_ratio = local.raw_bytes > 0
        ? static_cast<double>(local.wire_bytes) / static_cast<double>(local.raw_bytes) : 1.0;
    local.compression_ratio = local.wire_bytes > 0
        ? static_cast<double>(local.raw_bytes) / static_cast<double>(local.wire_bytes) : 1.0;
    for (uint32_t r = 0; r < rows; ++r) {
        if (row_raw[r]) {
            local.stage_histogram[0] += 1;
        } else {
            const uint32_t used = row_stages[r];
            if (used >= 1 && used <= kKvRvqMaxStages) local.stage_histogram[used] += 1;
            if (adaptive && used < stages) local.rows_adaptive_truncated += 1;
        }
    }
    local.status = KvRvqStatus::Ok;
    if (stats) *stats = local;
    return KvRvqStatus::Ok;
}

} // namespace

// ============================================================================
// Public status / config / limits
// ============================================================================

const char * kv_rvq_status_reason(KvRvqStatus status) noexcept {
    switch (status) {
        case KvRvqStatus::Ok:                       return "OK";
        case KvRvqStatus::InvalidArgument:          return "NODATA:invalid-argument";
        case KvRvqStatus::InvalidConfig:            return "NODATA:invalid-config";
        case KvRvqStatus::EmptyInput:               return "NODATA:empty-input";
        case KvRvqStatus::ShapeMismatch:            return "NODATA:shape-mismatch";
        case KvRvqStatus::NonFiniteInput:           return "NODATA:non-finite-input";
        case KvRvqStatus::InsufficientTraining:     return "NODATA:insufficient-training";
        case KvRvqStatus::EncodeLimit:              return "NODATA:encode-limit";
        case KvRvqStatus::Overflow:                 return "RED:overflow";
        case KvRvqStatus::ErrorBudgetUnsatisfiable: return "NODATA:error-budget-unsatisfiable";
        case KvRvqStatus::TruncatedWire:            return "RED:truncated-wire";
        case KvRvqStatus::BadMagic:                 return "RED:bad-magic";
        case KvRvqStatus::UnsupportedVersion:       return "RED:unsupported-version";
        case KvRvqStatus::MalformedHeader:          return "RED:malformed-header";
        case KvRvqStatus::ChecksumMismatch:         return "RED:checksum-mismatch";
        case KvRvqStatus::DigestMismatch:           return "RED:digest-mismatch";
        case KvRvqStatus::MalformedPayload:         return "RED:malformed-payload";
        case KvRvqStatus::NonCanonical:             return "RED:non-canonical";
        case KvRvqStatus::TrailingData:             return "RED:trailing-data";
        case KvRvqStatus::DecodeLimit:              return "RED:decode-limit";
        case KvRvqStatus::NonFinitePayload:         return "RED:non-finite-payload";
    }
    return "RED:unknown-status";
}

bool kv_rvq_config_valid(const KvRvqConfig & cfg, std::string * reason) noexcept {
    auto fail = [&](const char * r) {
        if (reason) *reason = r;
        return false;
    };
    if (cfg.row_width < 1 || cfg.row_width > kKvRvqMaxRowWidth)
        return fail("row-width-out-of-range");
    if (cfg.sub_dim != 4 && cfg.sub_dim != 8 && cfg.sub_dim != 16)
        return fail("sub-dim-must-be-4-8-or-16");
    if (cfg.subquantizers < 1 || cfg.subquantizers > kKvRvqMaxSubquantizers)
        return fail("subquantizers-out-of-range");
    if (cfg.stages < 1 || cfg.stages > kKvRvqMaxStages)
        return fail("stages-out-of-range");
    if (cfg.bits < kKvRvqMinBits || cfg.bits > kKvRvqMaxBits)
        return fail("bits-out-of-range");
    if (!cfg.stage_bits.empty()) {
        if (cfg.stage_bits.size() != cfg.stages) return fail("stage-bits-size-mismatch");
        for (uint8_t b : cfg.stage_bits) {
            if (b < kKvRvqMinBits || b > kKvRvqMaxBits) return fail("stage-bits-out-of-range");
        }
    }
    const uint64_t block_dim = static_cast<uint64_t>(cfg.sub_dim) * cfg.subquantizers;
    if (block_dim == 0 || block_dim > kKvRvqMaxRowWidth) return fail("block-dim-out-of-range");
    if (cfg.row_rotate && !cfg.rotate) return fail("row-rotate-requires-rotate");
    if (cfg.rotate && !cfg.row_rotate && !is_pow2(static_cast<uint32_t>(block_dim)))
        return fail("rotate-requires-power-of-two-block");
    if (cfg.row_rotate) {
        const uint64_t blocks = (static_cast<uint64_t>(cfg.row_width) + block_dim - 1ull) / block_dim;
        const uint64_t padded = blocks * block_dim;
        if (padded == 0 || !is_pow2(static_cast<uint32_t>(padded)) ||
            padded > (1ull << 24)) {
            return fail("row-rotate-requires-power-of-two-padded-row");
        }
    }
    if (cfg.max_iters < kKvRvqMinIters || cfg.max_iters > kKvRvqMaxIters)
        return fail("max-iters-out-of-range");
    if (!std::isfinite(cfg.tolerance) || cfg.tolerance < 0.0)
        return fail("tolerance-out-of-range");
    if (!std::isfinite(cfg.row_max_rel_error) ||
        cfg.row_max_rel_error < 0.0 || cfg.row_max_rel_error > 1.0)
        return fail("row-max-rel-error-out-of-range");
    if (cfg.adaptive_stages) {
        if (!(cfg.row_max_rel_error > 0.0)) return fail("adaptive-requires-row-error-target");
    }
    if (!std::isfinite(cfg.max_rel_error) ||
        cfg.max_rel_error < 0.0 || cfg.max_rel_error > 1.0)
        return fail("max-rel-error-out-of-range");
    if (reason) reason->clear();
    return true;
}

bool kv_rvq_limits_valid(const KvRvqLimits & limits, std::string * reason) noexcept {
    auto fail = [&](const char * r) {
        if (reason) *reason = r;
        return false;
    };
    if (limits.max_rows == 0 || limits.max_rows > kKvRvqMaxRows) return fail("max-rows-out-of-range");
    if (limits.max_row_width == 0 || limits.max_row_width > kKvRvqMaxRowWidth)
        return fail("max-row-width-out-of-range");
    if (limits.max_elements == 0 || limits.max_elements > kKvRvqMaxElements)
        return fail("max-elements-out-of-range");
    if (limits.max_wire_bytes < kKvRvqMinWireBytes ||
        limits.max_wire_bytes > kKvRvqMaxWireBytes)
        return fail("max-wire-bytes-out-of-range");
    if (reason) reason->clear();
    return true;
}

// ============================================================================
// Public k-means / estimation
// ============================================================================

KvRvqStatus kv_rvq_train_kmeans(const double * samples, uint32_t n, uint32_t dim,
                                uint32_t k, uint32_t max_iters, double tolerance,
                                uint64_t seed, std::vector<double> & centroids,
                                uint32_t * iterations, double * distortion) {
    centroids.clear();
    if (iterations) *iterations = 0;
    if (distortion) *distortion = 0.0;
    if (!samples) return KvRvqStatus::InvalidArgument;
    if (n == 0 || dim == 0 || dim > 64 || k == 0 || k > 256) {
        return KvRvqStatus::InvalidArgument;
    }
    if (k > n) return KvRvqStatus::InsufficientTraining;
    if (max_iters < kKvRvqMinIters || max_iters > kKvRvqMaxIters) {
        return KvRvqStatus::InvalidArgument;
    }
    if (!std::isfinite(tolerance) || tolerance < 0.0) return KvRvqStatus::InvalidConfig;
    uint32_t it = 0;
    double dist = 0.0;
    const KvRvqStatus st = kmeans_impl(samples, n, dim, k, max_iters, tolerance,
                                       seed, centroids, it, dist);
    if (st != KvRvqStatus::Ok) {
        centroids.clear();
        return st;
    }
    if (iterations) *iterations = it;
    if (distortion) *distortion = dist;
    return KvRvqStatus::Ok;
}

KvRvqStatus kv_rvq_estimate_bytes(const KvRvqConfig & cfg, uint32_t rows,
                                  uint64_t & codebook_bytes,
                                  uint64_t & code_bytes,
                                  uint64_t & wire_bytes) {
    codebook_bytes = 0;
    code_bytes = 0;
    wire_bytes = 0;
    std::string why;
    if (!kv_rvq_config_valid(cfg, &why)) return KvRvqStatus::InvalidConfig;
    if (rows == 0 || rows > kKvRvqMaxRows) return KvRvqStatus::InvalidArgument;
    const uint64_t elements = static_cast<uint64_t>(rows) * cfg.row_width;
    if (elements > kKvRvqMaxElements) return KvRvqStatus::EncodeLimit;
    if (cfg.force_lossless) {
        const uint64_t payload = elements * 4ull;
        if (payload > kKvRvqMaxWireBytes - kKvRvqMinWireBytes) return KvRvqStatus::Overflow;
        wire_bytes = kKvRvqMinWireBytes + payload;
        if (wire_bytes > kKvRvqMaxWireBytes) return KvRvqStatus::EncodeLimit;
        return KvRvqStatus::Ok;
    }
    uint32_t sb[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (uint32_t s = 0; s < cfg.stages; ++s) {
        sb[s] = cfg.stage_bits.empty() ? cfg.bits : cfg.stage_bits[s];
    }
    const uint64_t block_dim = static_cast<uint64_t>(cfg.sub_dim) * cfg.subquantizers;
    const uint64_t blocks_per_row = (static_cast<uint64_t>(cfg.row_width) + block_dim - 1ull) / block_dim;
    if (blocks_per_row == 0 || blocks_per_row > 0xffffffffull) return KvRvqStatus::Overflow;
    uint64_t cb_bytes = 0;
    uint64_t row_bits_per_stage = 0;
    for (uint32_t s = 0; s < cfg.stages; ++s) {
        const uint64_t k = 1ull << sb[s];
        if (k < 2 || k > 256) return KvRvqStatus::Overflow;
        const uint64_t add_cb = static_cast<uint64_t>(cfg.subquantizers) * k *
                                cfg.sub_dim * 2ull;
        if (cb_bytes > UINT64_MAX - add_cb) return KvRvqStatus::Overflow;
        cb_bytes += add_cb;
        const uint64_t stage_row_bits = blocks_per_row * cfg.subquantizers * sb[s];
        if (row_bits_per_stage > UINT64_MAX - stage_row_bits) return KvRvqStatus::Overflow;
        row_bits_per_stage += stage_row_bits;
    }
    const uint64_t per_row_code_bytes = (row_bits_per_stage + 7ull) / 8ull;
    if (rows > 0 && per_row_code_bytes > UINT64_MAX / rows) return KvRvqStatus::Overflow;
    const uint64_t code_b = static_cast<uint64_t>(rows) * per_row_code_bytes;
    const uint64_t scale_b = static_cast<uint64_t>(rows) * 4ull;
    const uint32_t tag_bits = 1u + (cfg.adaptive_stages ? 3u : 0u);
    const uint64_t tag_b = (static_cast<uint64_t>(rows) * tag_bits + 7ull) / 8ull;
    if (cb_bytes > UINT64_MAX - code_b) return KvRvqStatus::Overflow;
    uint64_t payload = cb_bytes + code_b;
    if (payload > UINT64_MAX - scale_b) return KvRvqStatus::Overflow;
    payload += scale_b;
    if (payload > UINT64_MAX - tag_b) return KvRvqStatus::Overflow;
    payload += tag_b;
    if (payload > kKvRvqMaxWireBytes - kKvRvqMinWireBytes) return KvRvqStatus::EncodeLimit;
    codebook_bytes = cb_bytes;
    code_bytes = code_b;
    wire_bytes = kKvRvqMinWireBytes + payload;
    if (wire_bytes > kKvRvqMaxWireBytes) return KvRvqStatus::EncodeLimit;
    return KvRvqStatus::Ok;
}

// ============================================================================
// Encode
// ============================================================================

KvRvqStatus kv_rvq_encode(const float * data, size_t n, const KvRvqConfig & cfg,
                          std::vector<uint8_t> & wire,
                          KvRvqStats * stats) {
    wire.clear();
    if (stats) *stats = KvRvqStats{};
    auto fail = [&](KvRvqStatus st) {
        wire.clear();
        if (stats) stats->status = st;
        return st;
    };
    std::string why;
    if (!kv_rvq_config_valid(cfg, &why)) return fail(KvRvqStatus::InvalidConfig);
    if (!data) return fail(KvRvqStatus::InvalidArgument);
    if (n == 0) return fail(KvRvqStatus::EmptyInput);
    if (n % cfg.row_width != 0) return fail(KvRvqStatus::ShapeMismatch);
    const uint64_t rows64 = static_cast<uint64_t>(n) / cfg.row_width;
    if (rows64 == 0) return fail(KvRvqStatus::EmptyInput);
    if (rows64 > kKvRvqMaxRows) return fail(KvRvqStatus::EncodeLimit);
    const uint32_t rows = static_cast<uint32_t>(rows64);
    const uint64_t elements = static_cast<uint64_t>(rows) * cfg.row_width;
    if (elements > kKvRvqMaxElements) return fail(KvRvqStatus::EncodeLimit);
    for (uint64_t i = 0; i < elements; ++i) {
        if (!std::isfinite(data[i])) return fail(KvRvqStatus::NonFiniteInput);
    }

    if (cfg.force_lossless) {
        wire = build_lossless_wire(data, rows, cfg.row_width);
        std::vector<float> rec;
        KvRvqStats dst;
        const KvRvqStatus ds = decode_impl(wire.data(), wire.size(), rec, &dst, KvRvqLimits{});
        if (ds != KvRvqStatus::Ok) return fail(ds);
        dst.training_iterations = 0;
        dst.exact_fallback = false;
        double se = 0.0, sr = 0.0, sae = 0.0, maxe = 0.0;
        for (uint64_t i = 0; i < elements; ++i) {
            const double d = static_cast<double>(data[i]) - static_cast<double>(rec[i]);
            se += d * d;
            sr += static_cast<double>(data[i]) * static_cast<double>(data[i]);
            sae += std::fabs(d);
            if (std::fabs(d) > maxe) maxe = std::fabs(d);
        }
        dst.mse = se / static_cast<double>(elements);
        dst.rmse = std::sqrt(dst.mse);
        dst.mae = sae / static_cast<double>(elements);
        dst.max_abs_error = maxe;
        dst.rel_frobenius_error = (se == 0.0) ? 0.0 : std::sqrt(se) / std::max(std::sqrt(sr), 1e-30);
        dst.status = KvRvqStatus::Ok;
        if (stats) *stats = dst;
        return KvRvqStatus::Ok;
    }

    uint32_t stage_cfg_bits[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (uint32_t s = 0; s < cfg.stages; ++s) {
        stage_cfg_bits[s] = cfg.stage_bits.empty() ? cfg.bits : cfg.stage_bits[s];
    }
    const uint32_t block_dim = cfg.sub_dim * cfg.subquantizers;
    const uint32_t blocks_per_row =
        static_cast<uint32_t>((static_cast<uint64_t>(cfg.row_width) + block_dim - 1ull) / block_dim);
    if (blocks_per_row == 0) return fail(KvRvqStatus::EncodeLimit);
    const uint64_t nsamples64 = static_cast<uint64_t>(rows) * blocks_per_row;
    if (nsamples64 == 0 || nsamples64 > 0xfffffffeull) return fail(KvRvqStatus::EncodeLimit);
    const uint32_t nsamples = static_cast<uint32_t>(nsamples64);
    const uint64_t padded_elems = static_cast<uint64_t>(rows) * blocks_per_row * block_dim;
    if (padded_elems > 2ull * kKvRvqMaxElements) return fail(KvRvqStatus::EncodeLimit);

    CodebookSet cbs;
    cbs.stages = cfg.stages;
    cbs.subquantizers = cfg.subquantizers;
    cbs.sub_dim = cfg.sub_dim;
    cbs.block_dim = block_dim;
    cbs.blocks_per_row = blocks_per_row;
    cbs.row_width = cfg.row_width;
    cbs.rotated = cfg.rotate;
    cbs.row_rotate = cfg.row_rotate;
    cbs.padded_row_len = blocks_per_row * block_dim;

    for (uint32_t s = 0; s < cfg.stages; ++s) {
        const uint32_t k = 1u << stage_cfg_bits[s];
        cbs.cb_size[s] = static_cast<uint16_t>(k);
        cbs.cb_bits[s] = static_cast<uint8_t>(stage_cfg_bits[s]);
        cbs.cb[s].assign(static_cast<size_t>(cfg.subquantizers) * k * cfg.sub_dim, 0.0);
        cbs.cb16[s].assign(static_cast<size_t>(cfg.subquantizers) * k * cfg.sub_dim, 0);
    }

    // Working normalized / rotated / residual matrix (padded blocks).
    std::vector<double> work(static_cast<size_t>(padded_elems), 0.0);
    std::vector<float> scales(rows, 0.0f);
    for (uint32_t r = 0; r < rows; ++r) {
        const float * src = data + static_cast<size_t>(r) * cfg.row_width;
        double sum_sq = 0.0;
        for (uint32_t i = 0; i < cfg.row_width; ++i) {
            const double x = static_cast<double>(src[i]);
            sum_sq += x * x;
        }
        const double scale_d = std::sqrt(sum_sq / static_cast<double>(cfg.row_width));
        const float scale_f = static_cast<float>(scale_d);
        if (!std::isfinite(scale_f)) return fail(KvRvqStatus::EncodeLimit);
        scales[r] = scale_f;
        double * base = work.data() + static_cast<size_t>(r) * blocks_per_row * block_dim;
        if (scale_f > 0.0f) {
            const double inv = 1.0 / static_cast<double>(scale_f);
            for (uint32_t i = 0; i < cfg.row_width; ++i) {
                base[i] = static_cast<double>(src[i]) * inv;
            }
        }
        if (cfg.rotate) {
            if (cfg.row_rotate) {
                fwht_normalized(base, cbs.padded_row_len);
            } else {
                for (uint32_t b = 0; b < blocks_per_row; ++b) {
                    fwht_normalized(base + static_cast<size_t>(b) * block_dim, block_dim);
                }
            }
        }
    }

    std::vector<uint16_t> codes(static_cast<size_t>(cfg.stages) * nsamples * cfg.subquantizers, 0);
    std::vector<double> samples(static_cast<size_t>(nsamples) * cfg.sub_dim, 0.0);
    std::vector<double> centroids;
    std::vector<double> rounded(static_cast<size_t>(256) * cfg.sub_dim);
    std::vector<uint16_t> cb16_tmp;
    uint32_t total_iters = 0;

    for (uint32_t s = 0; s < cfg.stages; ++s) {
        const uint32_t k = cbs.cb_size[s];
        for (uint32_t q = 0; q < cfg.subquantizers; ++q) {
            // Gather samples for this stage/subquantizer position.
            for (uint32_t idx = 0; idx < nsamples; ++idx) {
                const double * src = &work[static_cast<size_t>(idx) * block_dim +
                                          static_cast<size_t>(q) * cfg.sub_dim];
                double * dst = &samples[static_cast<size_t>(idx) * cfg.sub_dim];
                std::memcpy(dst, src, static_cast<size_t>(cfg.sub_dim) * sizeof(double));
            }
            uint32_t iters = 0;
            double dist = 0.0;
            const KvRvqStatus ks = kmeans_impl(samples.data(), nsamples, cfg.sub_dim, k,
                                               cfg.max_iters, cfg.tolerance,
                                               mix_seed(cfg.seed, s + 1, q + 1),
                                               centroids, iters, dist);
            if (ks != KvRvqStatus::Ok) {
                return fail(ks == KvRvqStatus::NonFiniteInput ? KvRvqStatus::NonFiniteInput : ks);
            }
            total_iters += iters;
            const size_t ncoords = static_cast<size_t>(k) * cfg.sub_dim;
            if (rounded.size() < ncoords) rounded.resize(ncoords);
            cb16_tmp.assign(ncoords, 0);
            for (size_t i = 0; i < ncoords; ++i) {
                uint16_t h = 0;
                double rv = 0.0;
                if (!round_to_f16(centroids[i], h, rv)) return fail(KvRvqStatus::EncodeLimit);
                cb16_tmp[i] = h;
                rounded[i] = rv;
            }
            // Store codebook in q-major layout inside stage vector.
            const size_t q_off = static_cast<size_t>(q) * k * cfg.sub_dim;
            for (size_t i = 0; i < ncoords; ++i) {
                cbs.cb[s][q_off + i] = rounded[i];
                cbs.cb16[s][q_off + i] = cb16_tmp[i];
            }
            // Assign codes and subtract rounded centroids from residual.
            for (uint32_t idx = 0; idx < nsamples; ++idx) {
                double * vec = &work[static_cast<size_t>(idx) * block_dim +
                                     static_cast<size_t>(q) * cfg.sub_dim];
                uint32_t best = 0;
                double bestd = std::numeric_limits<double>::infinity();
                for (uint32_t c = 0; c < k; ++c) {
                    const double d2 = sq_dist(vec, &rounded[static_cast<size_t>(c) * cfg.sub_dim],
                                              cfg.sub_dim);
                    if (d2 < bestd) { bestd = d2; best = c; }
                }
                const size_t code_idx =
                    (static_cast<size_t>(s) * nsamples + idx) * cfg.subquantizers + q;
                codes[code_idx] = static_cast<uint16_t>(best);
                const double * cb = &rounded[static_cast<size_t>(best) * cfg.sub_dim];
                for (uint32_t d = 0; d < cfg.sub_dim; ++d) vec[d] -= cb[d];
            }
        }
    }

    // Row plan: adaptive stage prefix, per-row error target, per-row raw fallback.
    std::vector<uint8_t> plan_stages(rows, 0);
    std::vector<uint8_t> plan_raw(rows, 0);
    bool fallback_fired = false;
    const size_t row_padded = static_cast<size_t>(blocks_per_row) * block_dim;
    std::vector<double> row_buf(row_padded, 0.0);
    std::vector<double> final_buf(row_padded, 0.0);
    std::vector<float> rec_test(cfg.row_width, 0.0f);

    for (uint32_t r = 0; r < rows; ++r) {
        const float * row_src = data + static_cast<size_t>(r) * cfg.row_width;
        uint32_t used = cfg.stages;
        bool missed = false;
        if (cfg.adaptive_stages) {
            std::fill(row_buf.begin(), row_buf.end(), 0.0);
            bool found = false;
            for (uint32_t t = 1; t <= cfg.stages && !found; ++t) {
                const uint32_t st = t - 1;
                for (uint32_t b = 0; b < blocks_per_row; ++b) {
                    const uint64_t idx = static_cast<uint64_t>(r) * blocks_per_row + b;
                    for (uint32_t q = 0; q < cfg.subquantizers; ++q) {
                        const uint16_t code =
                            codes[(static_cast<size_t>(st) * nsamples + idx) * cfg.subquantizers + q];
                        cbs.add_code(st, b, q, code, row_buf);
                    }
                }
                final_buf = row_buf;
                if (!finalize_row(cbs, final_buf, scales[r], rec_test.data())) {
                    return fail(KvRvqStatus::EncodeLimit);
                }
                double se = 0.0, sr = 0.0;
                for (uint32_t i = 0; i < cfg.row_width; ++i) {
                    const double d = static_cast<double>(row_src[i]) - static_cast<double>(rec_test[i]);
                    se += d * d;
                    sr += static_cast<double>(row_src[i]) * static_cast<double>(row_src[i]);
                }
                const double rel = (se == 0.0) ? 0.0
                    : std::sqrt(se) / std::max(std::sqrt(sr), 1e-30);
                if (rel <= cfg.row_max_rel_error) {
                    used = t;
                    found = true;
                }
            }
            if (!found) {
                used = cfg.stages;
                missed = true;
            }
        }
        plan_stages[r] = static_cast<uint8_t>(used);
        if (missed) {
            if (!cfg.exact_fallback) return fail(KvRvqStatus::ErrorBudgetUnsatisfiable);
            plan_raw[r] = 1;
            plan_stages[r] = 0;
            fallback_fired = true;
            continue;
        }
        // Per-row size fallback (quantized scale+codes vs raw f32 row).
        uint64_t row_bits = 0;
        for (uint32_t s = 0; s < used; ++s) {
            row_bits += static_cast<uint64_t>(blocks_per_row) * cfg.subquantizers * cbs.cb_bits[s];
        }
        const uint64_t row_code_bytes = (row_bits + 7ull) / 8ull;
        const uint64_t quant_row_bytes = 4ull + row_code_bytes;
        const uint64_t raw_row_bytes = static_cast<uint64_t>(cfg.row_width) * 4ull;
        if (cfg.exact_fallback && quant_row_bytes >= raw_row_bytes) {
            plan_raw[r] = 1;
            plan_stages[r] = 0;
            fallback_fired = true;
        }
    }

    std::vector<uint8_t> quant_wire =
        build_quant_wire(cbs, rows, plan_stages, plan_raw, scales, codes, data, cfg.adaptive_stages);
    const uint64_t raw_wire_size = kKvRvqMinWireBytes + elements * 4ull;
    bool global_budget_miss = false;
    std::vector<float> rec;
    KvRvqStats dst;
    {
        const KvRvqStatus ds = decode_impl(quant_wire.data(), quant_wire.size(), rec, &dst,
                                           KvRvqLimits{});
        if (ds != KvRvqStatus::Ok) return fail(ds);
        double se = 0.0, sr = 0.0;
        for (uint64_t i = 0; i < elements; ++i) {
            const double d = static_cast<double>(data[i]) - static_cast<double>(rec[i]);
            se += d * d;
            sr += static_cast<double>(data[i]) * static_cast<double>(data[i]);
        }
        const double rel = (se == 0.0) ? 0.0
            : std::sqrt(se) / std::max(std::sqrt(sr), 1e-30);
        if (cfg.max_rel_error > 0.0 && rel > cfg.max_rel_error) global_budget_miss = true;
    }

    bool final_fallback = fallback_fired;
    if (cfg.exact_fallback &&
        (global_budget_miss || quant_wire.size() >= static_cast<size_t>(raw_wire_size))) {
        wire = build_lossless_wire(data, rows, cfg.row_width);
        final_fallback = true;
        rec.clear();
        dst = KvRvqStats{};
        const KvRvqStatus ds = decode_impl(wire.data(), wire.size(), rec, &dst, KvRvqLimits{});
        if (ds != KvRvqStatus::Ok) return fail(ds);
    } else if (global_budget_miss) {
        return fail(KvRvqStatus::ErrorBudgetUnsatisfiable);
    } else {
        wire = std::move(quant_wire);
    }

    double se = 0.0, sr = 0.0, sae = 0.0, maxe = 0.0;
    for (uint64_t i = 0; i < elements; ++i) {
        const double d = static_cast<double>(data[i]) - static_cast<double>(rec[i]);
        se += d * d;
        sr += static_cast<double>(data[i]) * static_cast<double>(data[i]);
        sae += std::fabs(d);
        if (std::fabs(d) > maxe) maxe = std::fabs(d);
    }
    dst.mse = se / static_cast<double>(elements);
    dst.rmse = std::sqrt(dst.mse);
    dst.mae = sae / static_cast<double>(elements);
    dst.max_abs_error = maxe;
    dst.rel_frobenius_error = (se == 0.0) ? 0.0
        : std::sqrt(se) / std::max(std::sqrt(sr), 1e-30);
    dst.training_iterations = total_iters;
    dst.exact_fallback = final_fallback;
    dst.status = KvRvqStatus::Ok;
    if (stats) *stats = dst;
    return KvRvqStatus::Ok;
}

// ============================================================================
// Decode
// ============================================================================

KvRvqStatus kv_rvq_decode(const uint8_t * wire, size_t wire_len,
                          std::vector<float> & out,
                          KvRvqStats * stats,
                          const KvRvqLimits & limits) {
    std::string why;
    if (!kv_rvq_limits_valid(limits, &why)) {
        out.clear();
        if (stats) *stats = KvRvqStats{};
        if (stats) stats->status = KvRvqStatus::DecodeLimit;
        return KvRvqStatus::DecodeLimit;
    }
    return decode_impl(wire, wire_len, out, stats, limits);
}

// ============================================================================
// Adaptive configuration search
// ============================================================================

KvRvqStatus kv_rvq_select_config(const float * data, size_t n,
                                 const KvRvqConfig & base,
                                 const KvRvqSearchSpace & space,
                                 const KvRvqBudget & budget,
                                 KvRvqConfig & chosen,
                                 std::vector<uint8_t> & wire,
                                 KvRvqStats * stats) {
    wire.clear();
    if (stats) *stats = KvRvqStats{};
    chosen = base;
    auto fail = [&](KvRvqStatus st) {
        wire.clear();
        if (stats) stats->status = st;
        return st;
    };
    std::string why;
    if (!kv_rvq_config_valid(base, &why)) return fail(KvRvqStatus::InvalidConfig);
    if (!data) return fail(KvRvqStatus::InvalidArgument);
    if (n == 0) return fail(KvRvqStatus::EmptyInput);
    if (n % base.row_width != 0) return fail(KvRvqStatus::ShapeMismatch);
    const uint64_t rows64 = static_cast<uint64_t>(n) / base.row_width;
    if (rows64 == 0 || rows64 > kKvRvqMaxRows) return fail(KvRvqStatus::InvalidArgument);
    if (!std::isfinite(budget.max_rel_error) || budget.max_rel_error < 0.0) {
        return fail(KvRvqStatus::InvalidArgument);
    }
    for (uint8_t rv : space.rotate) {
        if (rv > 1) return fail(KvRvqStatus::InvalidConfig);
    }
    if (rows64 * base.row_width > kKvRvqMaxElements) return fail(KvRvqStatus::EncodeLimit);

    std::vector<uint32_t> dims = space.sub_dims;
    std::vector<uint32_t> subqs = space.subquantizers;
    std::vector<uint32_t> stg = space.stages;
    std::vector<uint8_t> bits = space.bits;
    std::vector<uint8_t> rots = space.rotate;
    if (dims.empty()) dims.push_back(base.sub_dim);
    if (subqs.empty()) subqs.push_back(base.subquantizers);
    if (stg.empty()) stg.push_back(base.stages);
    if (bits.empty()) bits.push_back(base.bits);
    if (rots.empty()) rots.push_back(base.rotate ? 1u : 0u);

    auto sort_unique_u32 = [](std::vector<uint32_t> & v) {
        std::sort(v.begin(), v.end());
        v.erase(std::unique(v.begin(), v.end()), v.end());
    };
    auto sort_unique_u8 = [](std::vector<uint8_t> & v) {
        std::sort(v.begin(), v.end());
        v.erase(std::unique(v.begin(), v.end()), v.end());
    };
    sort_unique_u32(dims);
    sort_unique_u32(subqs);
    sort_unique_u32(stg);
    sort_unique_u8(bits);
    sort_unique_u8(rots);

    struct Candidate {
        KvRvqConfig cfg;
        uint64_t est_bytes = 0;
        std::string key;
    };
    std::vector<Candidate> cands;
    constexpr size_t kMaxCandidates = 4096;
    auto add_candidate = [&](const KvRvqConfig & c) -> KvRvqStatus {
        if (!kv_rvq_config_valid(c, &why)) return KvRvqStatus::InvalidConfig;
        uint64_t cb = 0, cd = 0, wb = 0;
        const KvRvqStatus est = kv_rvq_estimate_bytes(c, static_cast<uint32_t>(rows64), cb, cd, wb);
        if (est != KvRvqStatus::Ok) return est;
        char keybuf[256];
        std::string pat;
        if (c.stage_bits.empty()) {
            pat = "u"; pat.push_back(static_cast<char>('0' + c.bits));
        } else {
            pat = "p";
            for (uint8_t b : c.stage_bits) { pat.push_back(static_cast<char>('0' + b)); }
        }
        std::snprintf(keybuf, sizeof(keybuf), "%u|%u|%u|%u|%s|%d|%d",
                      c.row_width, c.sub_dim, c.subquantizers, c.stages,
                      pat.c_str(), c.rotate ? 1 : 0, c.adaptive_stages ? 1 : 0);
        const std::string key(keybuf);
        for (const Candidate & ex : cands) {
            if (ex.key == key) return KvRvqStatus::Ok;
        }
        if (cands.size() >= kMaxCandidates) return KvRvqStatus::InvalidConfig;
        Candidate cand;
        cand.cfg = c;
        cand.est_bytes = wb;
        cand.key = key;
        cands.push_back(std::move(cand));
        return KvRvqStatus::Ok;
    };

    for (uint32_t d : dims) {
        for (uint32_t sq : subqs) {
            for (uint32_t st : stg) {
                for (uint8_t rot : rots) {
                    for (uint8_t b : bits) {
                        KvRvqConfig c = base;
                        c.sub_dim = d;
                        c.subquantizers = sq;
                        c.stages = st;
                        c.bits = b;
                        c.stage_bits.clear();
                        c.rotate = (rot != 0);
                        const KvRvqStatus as = add_candidate(c);
                        if (as != KvRvqStatus::Ok) return fail(as);
                    }
                    for (const std::vector<uint8_t> & pat : space.stage_bit_patterns) {
                        if (pat.size() != st) continue;
                        KvRvqConfig c = base;
                        c.sub_dim = d;
                        c.subquantizers = sq;
                        c.stages = st;
                        c.bits = pat.empty() ? base.bits : pat[0];
                        c.stage_bits = pat;
                        c.rotate = (rot != 0);
                        const KvRvqStatus as = add_candidate(c);
                        if (as != KvRvqStatus::Ok) return fail(as);
                    }
                }
            }
        }
    }
    if (cands.empty()) return fail(KvRvqStatus::InvalidConfig);
    std::sort(cands.begin(), cands.end(), [](const Candidate & a, const Candidate & b) {
        if (a.est_bytes != b.est_bytes) return a.est_bytes < b.est_bytes;
        return a.key < b.key;
    });

    for (const Candidate & cand : cands) {
        KvRvqConfig c = cand.cfg;
        c.exact_fallback = false;
        c.force_lossless = false;
        c.max_rel_error = 0.0;
        std::vector<uint8_t> w;
        KvRvqStats st;
        const KvRvqStatus es = kv_rvq_encode(data, n, c, w, &st);
        if (es != KvRvqStatus::Ok) continue;
        if (budget.max_rel_error > 0.0 && st.rel_frobenius_error > budget.max_rel_error) {
            continue;
        }
        if (budget.max_wire_bytes > 0 && static_cast<uint64_t>(w.size()) > budget.max_wire_bytes) {
            continue;
        }
        chosen = c;
        wire = std::move(w);
        st.exact_fallback = false;
        if (stats) *stats = st;
        return KvRvqStatus::Ok;
    }
    chosen = base;
    return fail(KvRvqStatus::ErrorBudgetUnsatisfiable);
}

// ============================================================================
// Integrity primitives / receipt
// ============================================================================

uint64_t kv_rvq_fnv1a64(const uint8_t * data, size_t len) noexcept {
    uint64_t h = kFnvOffset;
    if (!data) return h;
    for (size_t i = 0; i < len; ++i) {
        h ^= static_cast<uint64_t>(data[i]);
        h *= kFnvPrime;
    }
    return h;
}

void kv_rvq_sha256(const uint8_t * data, size_t len, uint8_t out[32]) noexcept {
    sha256_bytes(data, len, out);
}

std::string kv_rvq_sha256_hex(const void * data, size_t len) {
    uint8_t digest[32];
    sha256_bytes(static_cast<const uint8_t *>(data), len, digest);
    return hex32(digest);
}

std::string kv_rvq_receipt_canonical(const KvRvqReceipt & r) {
    char buf[2048];
    std::snprintf(buf, sizeof(buf),
        "kvrvq-receipt/v1|rows=%u|row_width=%u|sub_dim=%u|subquantizers=%u|block_dim=%u|"
        "blocks_per_row=%u|stages=%u|cb=%u%c%u%c%u%c%u%c%u%c%u%c%u%c%u|"
        "bits=%u%c%u%c%u%c%u%c%u%c%u%c%u%c%u|"
        "codebooks=%u|raw_rows=%u|train_iters=%u|rot=%d|rowrot=%d|adaptive=%d|lossless=%d|fallback=%d|"
        "raw_bytes=%llu|cb_bytes=%llu|tag_bytes=%llu|scale_bytes=%llu|code_bytes=%llu|"
        "raw_row_bytes=%llu|payload_bytes=%llu|wire_bytes=%llu|compression=%.9f|rel_frob=%.9f|"
        "wire_sha256=%s",
        r.rows, r.row_width, r.sub_dim, r.subquantizers, r.block_dim, r.blocks_per_row,
        r.stages,
        r.stage_cb_size[0], ',', r.stage_cb_size[1], ',', r.stage_cb_size[2], ',',
        r.stage_cb_size[3], ',', r.stage_cb_size[4], ',', r.stage_cb_size[5], ',',
        r.stage_cb_size[6], ',', r.stage_cb_size[7],
        r.stage_cb_bits[0], ',', r.stage_cb_bits[1], ',', r.stage_cb_bits[2], ',',
        r.stage_cb_bits[3], ',', r.stage_cb_bits[4], ',', r.stage_cb_bits[5], ',',
        r.stage_cb_bits[6], ',', r.stage_cb_bits[7],
        r.codebooks, r.raw_rows, r.training_iterations,
        r.rotated ? 1 : 0, r.row_rotated ? 1 : 0,
        r.adaptive_stages ? 1 : 0, r.lossless ? 1 : 0,
        r.exact_fallback ? 1 : 0,
        static_cast<unsigned long long>(r.raw_bytes),
        static_cast<unsigned long long>(r.codebook_bytes),
        static_cast<unsigned long long>(r.row_tag_bytes),
        static_cast<unsigned long long>(r.scale_bytes),
        static_cast<unsigned long long>(r.code_bytes),
        static_cast<unsigned long long>(r.raw_row_bytes),
        static_cast<unsigned long long>(r.payload_bytes),
        static_cast<unsigned long long>(r.wire_bytes),
        r.compression_ratio, r.rel_frobenius_error, r.wire_sha256.c_str());
    return std::string(buf);
}

KvRvqReceipt kv_rvq_receipt(const std::vector<uint8_t> & wire, const KvRvqStats & stats) {
    KvRvqReceipt r;
    r.rows = stats.rows;
    r.row_width = stats.row_width;
    r.sub_dim = stats.sub_dim;
    r.subquantizers = stats.subquantizers;
    r.block_dim = stats.block_dim;
    r.blocks_per_row = stats.blocks_per_row;
    r.stages = stats.stages;
    for (int i = 0; i < 8; ++i) {
        r.stage_cb_size[i] = stats.stage_cb_size[i];
        r.stage_cb_bits[i] = stats.stage_cb_bits[i];
    }
    r.codebooks = stats.codebooks;
    r.raw_rows = stats.raw_rows;
    r.training_iterations = stats.training_iterations;
    r.rotated = stats.rotated;
    r.row_rotated = stats.row_rotated;
    r.adaptive_stages = stats.adaptive_stages;
    r.lossless = stats.lossless;
    r.exact_fallback = stats.exact_fallback;
    r.raw_bytes = stats.raw_bytes;
    r.codebook_bytes = stats.codebook_bytes;
    r.row_tag_bytes = stats.row_tag_bytes;
    r.scale_bytes = stats.scale_bytes;
    r.code_bytes = stats.code_bytes;
    r.raw_row_bytes = stats.raw_row_bytes;
    r.payload_bytes = stats.payload_bytes;
    r.wire_bytes = stats.wire_bytes;
    r.compression_ratio = stats.compression_ratio;
    r.rel_frobenius_error = stats.rel_frobenius_error;
    r.wire_sha256 = kv_rvq_sha256_hex(wire.data(), wire.size());
    r.canonical = kv_rvq_receipt_canonical(r);
    r.receipt_sha256 = kv_rvq_sha256_hex(r.canonical.data(), r.canonical.size());
    return r;
}

} // namespace kvrvq
} // namespace cyber_llama
