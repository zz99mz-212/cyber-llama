// Clean-room classical product/residual vector quantization for KV blocks.
//
// Coarse IVF k-means + subspace product quantization codebooks (deterministic
// seeded Lloyd), residual refinement stages, adaptive configuration search under
// max-error/memory budgets, a self-describing wire format with FNV checksum and
// SHA-256 payload digest, and a bit-exact lossless fallback.
//
// Purely classical CPU code on the C++17 standard library. Deterministic:
// identical inputs produce bit-identical wire bytes. No quantum claim.

#include "cyber_llama/kv_pq_codec.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <utility>

namespace cyber_llama {
namespace kvpq {

namespace {

// --- wire constants ----------------------------------------------------------

constexpr uint8_t  kMagic[4]        = { 'K', 'V', 'P', 'Q' };
constexpr uint16_t kWireVersion     = 1;
constexpr uint8_t  kFlagLossless    = 1u << 0;
constexpr uint8_t  kFlagResidual    = 1u << 1;
constexpr uint8_t  kFlagCoarse      = 1u << 2;
constexpr uint8_t  kKnownFlags      = kFlagLossless | kFlagResidual | kFlagCoarse;

constexpr uint32_t kMaxDim          = 4096;
constexpr uint32_t kMaxVectors      = 16u * 1024u * 1024u;
constexpr uint64_t kMaxElements     = 64ull * 1024ull * 1024ull;
constexpr uint32_t kMaxCoarse       = 65536;
constexpr uint8_t  kMinBits         = 1;
constexpr uint8_t  kMaxBits         = 8;
constexpr uint32_t kMaxResidual     = 3;
constexpr uint32_t kMaxIters        = 100;
constexpr uint64_t kMaxWireBytes    = 4ull * 1024ull * 1024ull * 1024ull; // 4 GiB
constexpr double   kNormEps         = 1e-30;

// --- little-endian helpers ---------------------------------------------------

void push_u32(std::vector<uint8_t> & b, uint32_t v) {
    b.push_back(static_cast<uint8_t>(v & 0xFFu));
    b.push_back(static_cast<uint8_t>((v >> 8) & 0xFFu));
    b.push_back(static_cast<uint8_t>((v >> 16) & 0xFFu));
    b.push_back(static_cast<uint8_t>((v >> 24) & 0xFFu));
}

void push_f32(std::vector<uint8_t> & b, float f) {
    uint32_t bits = 0;
    static_assert(sizeof(bits) == sizeof(f), "float must be 32-bit");
    std::memcpy(&bits, &f, sizeof(bits));
    push_u32(b, bits);
}

void write_u16(uint8_t * p, uint16_t v) {
    p[0] = static_cast<uint8_t>(v & 0xFFu);
    p[1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
}

void write_u32(uint8_t * p, uint32_t v) {
    p[0] = static_cast<uint8_t>(v & 0xFFu);
    p[1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
    p[2] = static_cast<uint8_t>((v >> 16) & 0xFFu);
    p[3] = static_cast<uint8_t>((v >> 24) & 0xFFu);
}

void write_u64(uint8_t * p, uint64_t v) {
    for (int i = 0; i < 8; ++i) {
        p[i] = static_cast<uint8_t>((v >> (8 * i)) & 0xFFu);
    }
}

uint16_t read_u16(const uint8_t * p) {
    return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
}

uint32_t read_u32(const uint8_t * p) {
    return static_cast<uint32_t>(p[0]) |
           (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) |
           (static_cast<uint32_t>(p[3]) << 24);
}

uint64_t read_u64(const uint8_t * p) {
    uint64_t v = 0;
    for (int i = 0; i < 8; ++i) {
        v |= static_cast<uint64_t>(p[i]) << (8 * i);
    }
    return v;
}

float read_f32(const uint8_t * p) {
    const uint32_t bits = read_u32(p);
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

// --- checked arithmetic ------------------------------------------------------

bool mul_u64(uint64_t a, uint64_t b, uint64_t & out) {
    if (a != 0 && b > std::numeric_limits<uint64_t>::max() / a) {
        return false;
    }
    out = a * b;
    return true;
}

bool add_u64(uint64_t a, uint64_t b, uint64_t & out) {
    if (b > std::numeric_limits<uint64_t>::max() - a) {
        return false;
    }
    out = a + b;
    return true;
}

// --- checksum ----------------------------------------------------------------

constexpr uint64_t kFnvOffsetBasis = 14695981039346656037ULL;
constexpr uint64_t kFnvPrime       = 1099511628211ULL;

uint64_t fnv1a64(uint64_t seed, const uint8_t * data, size_t len) {
    uint64_t h = seed;
    for (size_t i = 0; i < len; ++i) {
        h ^= static_cast<uint64_t>(data[i]);
        h *= kFnvPrime;
    }
    return h;
}

uint64_t wire_checksum(const uint8_t * header, const uint8_t * payload, size_t payload_len) {
    // The checksum field itself lives at [40..48): cover only the prefix.
    const uint64_t h = fnv1a64(kFnvOffsetBasis, header, 40);
    return fnv1a64(h, payload, payload_len);
}

// --- SHA-256 (FIPS 180-4), self-contained -------------------------------------

uint32_t rotr32(uint32_t x, int n) {
    return (x >> n) | (x << (32 - n));
}

void sha256_compress(uint32_t h[8], const uint8_t block[64]) {
    static const uint32_t K[64] = {
        0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u,
        0x923f82a4u, 0xab1c5ed5u, 0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u,
        0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u, 0xe49b69c1u, 0xefbe4786u,
        0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
        0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u,
        0x06ca6351u, 0x14292967u, 0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u,
        0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u, 0xa2bfe8a1u, 0xa81a664bu,
        0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
        0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au,
        0x5b9cca4fu, 0x682e6ff3u, 0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
        0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u,
    };

    uint32_t w[64];
    for (int i = 0; i < 16; ++i) {
        w[i] = (static_cast<uint32_t>(block[4 * i]) << 24) |
               (static_cast<uint32_t>(block[4 * i + 1]) << 16) |
               (static_cast<uint32_t>(block[4 * i + 2]) << 8) |
               static_cast<uint32_t>(block[4 * i + 3]);
    }
    for (int i = 16; i < 64; ++i) {
        const uint32_t s0 = rotr32(w[i - 15], 7) ^ rotr32(w[i - 15], 18) ^ (w[i - 15] >> 3);
        const uint32_t s1 = rotr32(w[i - 2], 17) ^ rotr32(w[i - 2], 19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }

    uint32_t a = h[0], b = h[1], c = h[2], d = h[3];
    uint32_t e = h[4], f = h[5], g = h[6], k = h[7];
    for (int i = 0; i < 64; ++i) {
        const uint32_t s1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
        const uint32_t ch = (e & f) ^ (~e & g);
        const uint32_t t1 = k + s1 + ch + K[i] + w[i];
        const uint32_t s0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
        const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        const uint32_t t2 = s0 + maj;
        k = g; g = f; f = e; e = d + t1;
        d = c; c = b; b = a; a = t1 + t2;
    }
    h[0] += a; h[1] += b; h[2] += c; h[3] += d;
    h[4] += e; h[5] += f; h[6] += g; h[7] += k;
}

void sha256_bytes(const uint8_t * data, size_t len, uint8_t out[32]) {
    uint32_t h[8] = { 0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
                      0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u };
    size_t i = 0;
    for (; i + 64 <= len; i += 64) {
        sha256_compress(h, data + i);
    }
    uint8_t tail[128] = {};
    const size_t rem = len - i;
    if (rem > 0) {
        std::memcpy(tail, data + i, rem);
    }
    tail[rem] = 0x80u;
    const size_t total = (rem + 1 + 8 <= 64) ? 64 : 128;
    const uint64_t bitlen = static_cast<uint64_t>(len) * 8ULL;
    for (int j = 0; j < 8; ++j) {
        tail[total - 1 - static_cast<size_t>(j)] =
            static_cast<uint8_t>((bitlen >> (8 * j)) & 0xFFu);
    }
    sha256_compress(h, tail);
    if (total == 128) {
        sha256_compress(h, tail + 64);
    }
    for (int j = 0; j < 8; ++j) {
        out[4 * j]     = static_cast<uint8_t>((h[j] >> 24) & 0xFFu);
        out[4 * j + 1] = static_cast<uint8_t>((h[j] >> 16) & 0xFFu);
        out[4 * j + 2] = static_cast<uint8_t>((h[j] >> 8) & 0xFFu);
        out[4 * j + 3] = static_cast<uint8_t>(h[j] & 0xFFu);
    }
}

// --- deterministic RNG -------------------------------------------------------

struct SplitMix64 {
    uint64_t state;

    explicit SplitMix64(uint64_t seed) : state(seed) {}

    uint64_t next() {
        uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }

    double unit() {
        return static_cast<double>(next() >> 11) * (1.0 / 9007199254740992.0);
    }
};

uint64_t mix_seed(uint64_t base, uint32_t stage, uint32_t subspace) {
    uint64_t z = base + 0x9E3779B97F4A7C15ULL * (static_cast<uint64_t>(stage) + 1u) +
                 0xD1B54A32D192ED03ULL * (static_cast<uint64_t>(subspace) + 1u);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

// --- geometry helpers --------------------------------------------------------

uint32_t ceil_log2_u32(uint32_t v) {
    uint32_t bits = 0;
    while ((1ull << bits) < static_cast<uint64_t>(v)) {
        ++bits;
    }
    return bits;
}

uint32_t subspace_dim(uint32_t dim, uint32_t m, uint32_t count) {
    const uint32_t base = dim / count;
    const uint32_t rem  = dim % count;
    return base + (m < rem ? 1u : 0u);
}

uint32_t subspace_offset(uint32_t dim, uint32_t m, uint32_t count) {
    const uint32_t base = dim / count;
    const uint32_t rem  = dim % count;
    return m * base + (m < rem ? m : rem);
}

bool all_finite(const float * p, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(p[i])) {
            return false;
        }
    }
    return true;
}

// --- k-means (deterministic seeded Lloyd) ------------------------------------

struct KMeansModel {
    std::vector<float> centroids; // k * d
    std::vector<uint32_t> assign; // n
};

double l2sq(const float * a, const float * b, uint32_t d) {
    double s = 0.0;
    for (uint32_t t = 0; t < d; ++t) {
        const double diff = static_cast<double>(a[t]) - static_cast<double>(b[t]);
        s += diff * diff;
    }
    return s;
}

uint32_t nearest_centroid(const float * x, const std::vector<float> & cent,
                          uint32_t k, uint32_t d) {
    uint32_t best = 0;
    double best_d = l2sq(x, &cent[0], d);
    for (uint32_t j = 1; j < k; ++j) {
        const double dj = l2sq(x, &cent[static_cast<size_t>(j) * d], d);
        if (dj < best_d) {
            best_d = dj;
            best = j;
        }
    }
    return best;
}

void kmeans_fit(const float * pts, uint32_t n, uint32_t d, uint32_t k,
                uint32_t max_iters, uint64_t seed, KMeansModel & model) {
    model.centroids.assign(static_cast<size_t>(k) * d, 0.0f);
    model.assign.assign(n, 0u);
    if (n == 0 || k == 0 || d == 0) {
        return;
    }

    SplitMix64 rng(seed);

    // k-means++ initialization with a deterministic RNG.
    std::vector<double> dist(n, 0.0);
    const uint32_t first = static_cast<uint32_t>(rng.next() % n);
    std::memcpy(&model.centroids[0], pts + static_cast<size_t>(first) * d,
                static_cast<size_t>(d) * sizeof(float));
    for (uint32_t i = 0; i < n; ++i) {
        dist[i] = l2sq(pts + static_cast<size_t>(i) * d, &model.centroids[0], d);
    }
    for (uint32_t j = 1; j < k; ++j) {
        double total = 0.0;
        for (uint32_t i = 0; i < n; ++i) {
            total += dist[i];
        }
        uint32_t pick = static_cast<uint32_t>(static_cast<uint64_t>(j) % n);
        if (total > 0.0) {
            const double target = rng.unit() * total;
            double acc = 0.0;
            pick = n - 1;
            for (uint32_t i = 0; i < n; ++i) {
                acc += dist[i];
                if (acc >= target) {
                    pick = i;
                    break;
                }
            }
        }
        float * cj = &model.centroids[static_cast<size_t>(j) * d];
        std::memcpy(cj, pts + static_cast<size_t>(pick) * d,
                    static_cast<size_t>(d) * sizeof(float));
        for (uint32_t i = 0; i < n; ++i) {
            const double dd = l2sq(pts + static_cast<size_t>(i) * d, cj, d);
            if (dd < dist[i]) {
                dist[i] = dd;
            }
        }
    }

    std::vector<uint32_t> prev(n, std::numeric_limits<uint32_t>::max());
    std::vector<double> sums(static_cast<size_t>(k) * d, 0.0);
    std::vector<uint32_t> counts(k, 0u);

    for (uint32_t it = 0; it < max_iters; ++it) {
        bool changed = false;
        for (uint32_t i = 0; i < n; ++i) {
            const uint32_t a =
                nearest_centroid(pts + static_cast<size_t>(i) * d, model.centroids, k, d);
            if (a != prev[i]) {
                changed = true;
            }
            model.assign[i] = a;
        }
        if (it > 0 && !changed) {
            break;
        }
        std::fill(sums.begin(), sums.end(), 0.0);
        std::fill(counts.begin(), counts.end(), 0u);
        for (uint32_t i = 0; i < n; ++i) {
            const uint32_t a = model.assign[i];
            ++counts[a];
            const float * x = pts + static_cast<size_t>(i) * d;
            double * s = &sums[static_cast<size_t>(a) * d];
            for (uint32_t t = 0; t < d; ++t) {
                s[t] += static_cast<double>(x[t]);
            }
        }
        for (uint32_t j = 0; j < k; ++j) {
            if (counts[j] == 0) {
                continue; // keep the initialized centre (deterministic)
            }
            float * c = &model.centroids[static_cast<size_t>(j) * d];
            const double * s = &sums[static_cast<size_t>(j) * d];
            const double inv = 1.0 / static_cast<double>(counts[j]);
            for (uint32_t t = 0; t < d; ++t) {
                c[t] = static_cast<float>(s[t] * inv);
            }
        }
        prev = model.assign;
    }
}

// --- bit packing -------------------------------------------------------------

class BitWriter {
public:
    void put(uint32_t v, uint32_t bits) {
        if (bits == 0) {
            return;
        }
        const uint64_t mask = (1ull << bits) - 1ull;
        acc_ |= (static_cast<uint64_t>(v) & mask) << count_;
        count_ += bits;
        while (count_ >= 8) {
            buf_.push_back(static_cast<uint8_t>(acc_ & 0xFFu));
            acc_ >>= 8;
            count_ -= 8;
        }
    }

    std::vector<uint8_t> finish() {
        if (count_ > 0) {
            buf_.push_back(static_cast<uint8_t>(acc_ & 0xFFu));
            acc_ = 0;
            count_ = 0;
        }
        return std::move(buf_);
    }

private:
    std::vector<uint8_t> buf_;
    uint64_t acc_ = 0;
    uint32_t count_ = 0;
};

class BitReader {
public:
    BitReader(const uint8_t * data, size_t len) : data_(data), len_(len) {}

    bool get(uint32_t bits, uint32_t & out) {
        if (bits == 0) {
            out = 0;
            return true;
        }
        uint64_t v = 0;
        for (uint32_t i = 0; i < bits; ++i) {
            const size_t byte = bitpos_ >> 3;
            if (byte >= len_) {
                return false;
            }
            const uint32_t off = static_cast<uint32_t>(bitpos_ & 7u);
            v |= static_cast<uint64_t>((data_[byte] >> off) & 1u) << i;
            ++bitpos_;
        }
        out = static_cast<uint32_t>(v);
        return true;
    }

    bool padding_zero() const {
        const size_t used_bytes = static_cast<size_t>((bitpos_ + 7) / 8);
        if (used_bytes != len_) {
            return false;
        }
        for (size_t b = bitpos_; b < len_ * 8; ++b) {
            if (((data_[b >> 3] >> (b & 7u)) & 1u) != 0u) {
                return false;
            }
        }
        return true;
    }

private:
    const uint8_t * data_;
    size_t len_;
    size_t bitpos_ = 0;
};

// --- model -------------------------------------------------------------------

struct PqModel {
    uint32_t dim = 0;
    uint32_t vectors = 0;
    uint32_t coarse_k = 0;
    uint32_t subquantizers = 0;
    uint8_t  bits = 0;
    uint32_t stages = 0;

    std::vector<float> coarse;            // coarse_k * dim
    std::vector<uint32_t> coarse_code;    // vectors
    std::vector<std::vector<float>> subq; // [stage * M + m] -> (1 << bits) * sd
    std::vector<std::vector<uint32_t>> codes; // [stage][vector * M + m]

    uint32_t coarse_bits() const { return ceil_log2_u32(coarse_k); }
};

void train_model(const float * data, uint32_t vectors, const KvPqConfig & cfg,
                 PqModel & model) {
    const uint32_t dim = cfg.dim;
    const uint32_t M = cfg.subquantizers;
    const uint32_t stages = cfg.residual_stages + 1;
    const uint32_t ksub = 1u << cfg.subq_bits;

    model.dim = dim;
    model.vectors = vectors;
    model.coarse_k = cfg.coarse_centroids;
    model.subquantizers = M;
    model.bits = cfg.subq_bits;
    model.stages = stages;

    KMeansModel coarse_model;
    kmeans_fit(data, vectors, dim, cfg.coarse_centroids, cfg.max_iters, cfg.seed,
               coarse_model);
    model.coarse = std::move(coarse_model.centroids);
    model.coarse_code = std::move(coarse_model.assign);

    // Residual after the coarse stage.
    std::vector<float> resid(static_cast<size_t>(vectors) * dim);
    for (uint32_t i = 0; i < vectors; ++i) {
        const float * c = &model.coarse[static_cast<size_t>(model.coarse_code[i]) * dim];
        const float * x = data + static_cast<size_t>(i) * dim;
        float * r = &resid[static_cast<size_t>(i) * dim];
        for (uint32_t t = 0; t < dim; ++t) {
            r[t] = x[t] - c[t];
        }
    }

    model.subq.resize(static_cast<size_t>(stages) * M);
    model.codes.resize(stages);
    for (uint32_t s = 0; s < stages; ++s) {
        model.codes[s].assign(static_cast<size_t>(vectors) * M, 0u);
        for (uint32_t m = 0; m < M; ++m) {
            const uint32_t sd = subspace_dim(dim, m, M);
            const uint32_t off = subspace_offset(dim, m, M);
            std::vector<float> sub(static_cast<size_t>(vectors) * sd);
            for (uint32_t i = 0; i < vectors; ++i) {
                const float * r = &resid[static_cast<size_t>(i) * dim + off];
                float * dst = &sub[static_cast<size_t>(i) * sd];
                std::memcpy(dst, r, static_cast<size_t>(sd) * sizeof(float));
            }
            KMeansModel km;
            kmeans_fit(sub.data(), vectors, sd, ksub, cfg.max_iters,
                       mix_seed(cfg.seed, s, m), km);
            model.subq[static_cast<size_t>(s) * M + m] = std::move(km.centroids);
            for (uint32_t i = 0; i < vectors; ++i) {
                const uint32_t code = km.assign[i];
                model.codes[s][static_cast<size_t>(i) * M + m] = code;
                const float * c = &model.subq[static_cast<size_t>(s) * M + m]
                                      [static_cast<size_t>(code) * sd];
                float * r = &resid[static_cast<size_t>(i) * dim + off];
                for (uint32_t t = 0; t < sd; ++t) {
                    r[t] -= c[t];
                }
            }
        }
    }
}

void reconstruct(const PqModel & model, std::vector<float> & out) {
    const uint32_t dim = model.dim;
    const uint32_t M = model.subquantizers;
    out.assign(static_cast<size_t>(model.vectors) * dim, 0.0f);
    for (uint32_t i = 0; i < model.vectors; ++i) {
        float * o = &out[static_cast<size_t>(i) * dim];
        const float * c = &model.coarse[static_cast<size_t>(model.coarse_code[i]) * dim];
        for (uint32_t t = 0; t < dim; ++t) {
            o[t] = c[t];
        }
        for (uint32_t s = 0; s < model.stages; ++s) {
            for (uint32_t m = 0; m < M; ++m) {
                const uint32_t sd = subspace_dim(dim, m, M);
                const uint32_t off = subspace_offset(dim, m, M);
                const uint32_t code = model.codes[s][static_cast<size_t>(i) * M + m];
                const float * sc = &model.subq[static_cast<size_t>(s) * M + m]
                                        [static_cast<size_t>(code) * sd];
                for (uint32_t t = 0; t < sd; ++t) {
                    o[off + t] += sc[t];
                }
            }
        }
    }
}

void measure_error(const float * data, const std::vector<float> & rec, size_t n,
                   double & rel, double & mae, double & max_abs) {
    double se = 0.0;
    double sr = 0.0;
    double sa = 0.0;
    double mx = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double d = static_cast<double>(data[i]) - static_cast<double>(rec[i]);
        const double ad = std::fabs(d);
        se += d * d;
        sr += static_cast<double>(data[i]) * static_cast<double>(data[i]);
        sa += ad;
        if (ad > mx) {
            mx = ad;
        }
    }
    rel = std::sqrt(se) / std::max(std::sqrt(sr), kNormEps);
    mae = sa / static_cast<double>(n);
    max_abs = mx;
}

// --- payload ----------------------------------------------------------------

std::vector<uint8_t> build_quantized_payload(const PqModel & model) {
    std::vector<uint8_t> payload;
    for (float f : model.coarse) {
        push_f32(payload, f);
    }
    for (const std::vector<float> & book : model.subq) {
        for (float f : book) {
            push_f32(payload, f);
        }
    }
    BitWriter bw;
    const uint32_t coarse_bits = model.coarse_bits();
    for (uint32_t i = 0; i < model.vectors; ++i) {
        bw.put(model.coarse_code[i], coarse_bits);
        for (uint32_t s = 0; s < model.stages; ++s) {
            for (uint32_t m = 0; m < model.subquantizers; ++m) {
                bw.put(model.codes[s][static_cast<size_t>(i) * model.subquantizers + m],
                       model.bits);
            }
        }
    }
    const std::vector<uint8_t> codes = bw.finish();
    payload.insert(payload.end(), codes.begin(), codes.end());
    return payload;
}

std::vector<uint8_t> build_raw_payload(const float * data, size_t n) {
    std::vector<uint8_t> payload;
    payload.reserve(n * sizeof(float));
    for (size_t i = 0; i < n; ++i) {
        push_f32(payload, data[i]);
    }
    return payload;
}

std::vector<uint8_t> build_wire(bool lossless, uint32_t dim, uint32_t vectors,
                                uint32_t coarse_k, uint32_t subquantizers,
                                uint8_t bits, uint32_t stages,
                                const std::vector<uint8_t> & payload) {
    std::vector<uint8_t> wire(kKvPqHeaderBytes + payload.size(), 0u);
    uint8_t * h = wire.data();
    std::memcpy(h, kMagic, 4);
    write_u16(h + 4, kWireVersion);
    uint8_t flags = 0;
    if (lossless) {
        flags |= kFlagLossless;
    } else {
        flags |= kFlagCoarse;
        if (stages > 1) {
            flags |= kFlagResidual;
        }
    }
    h[6] = flags;
    h[7] = 0;
    write_u32(h + 8, dim);
    write_u32(h + 12, vectors);
    write_u32(h + 16, coarse_k);
    write_u32(h + 20, subquantizers);
    h[24] = bits;
    h[25] = static_cast<uint8_t>(stages);
    write_u16(h + 26, 0);
    write_u32(h + 28, 0);
    write_u64(h + 32, static_cast<uint64_t>(payload.size()));
    write_u64(h + 40, wire_checksum(h, payload.data(), payload.size()));
    sha256_bytes(payload.data(), payload.size(), h + 48);
    if (!payload.empty()) {
        std::memcpy(h + kKvPqHeaderBytes, payload.data(), payload.size());
    }
    return wire;
}

// --- byte estimation --------------------------------------------------------

KvPqStatus estimate_quantized(const KvPqConfig & cfg, uint32_t vectors,
                              uint64_t & codebook_bytes, uint64_t & code_bytes,
                              uint64_t & wire_bytes) {
    const uint32_t stages = cfg.residual_stages + 1;
    uint64_t coarse_floats = 0;
    uint64_t sub_floats = 0;
    uint64_t t = 0;
    if (!mul_u64(cfg.coarse_centroids, cfg.dim, coarse_floats)) {
        return KvPqStatus::Overflow;
    }
    const uint64_t ksub = 1ull << cfg.subq_bits;
    for (uint32_t m = 0; m < cfg.subquantizers; ++m) {
        const uint64_t sd = subspace_dim(cfg.dim, m, cfg.subquantizers);
        if (!mul_u64(ksub, sd, t) || !add_u64(sub_floats, t, sub_floats)) {
            return KvPqStatus::Overflow;
        }
    }
    // The coarse book is stored once; every PQ stage carries its own M books.
    if (!mul_u64(sub_floats, stages, sub_floats) ||
        !add_u64(coarse_floats, sub_floats, sub_floats) ||
        !mul_u64(sub_floats, sizeof(float), codebook_bytes)) {
        return KvPqStatus::Overflow;
    }

    const uint64_t coarse_bits = ceil_log2_u32(cfg.coarse_centroids);
    uint64_t bits_per_vec = coarse_bits;
    if (!mul_u64(stages, cfg.subquantizers, t) ||
        !mul_u64(t, cfg.subq_bits, t) ||
        !add_u64(bits_per_vec, t, bits_per_vec)) {
        return KvPqStatus::Overflow;
    }
    uint64_t total_bits = 0;
    if (!mul_u64(vectors, bits_per_vec, total_bits) ||
        total_bits > std::numeric_limits<uint64_t>::max() - 7ull) {
        return KvPqStatus::Overflow;
    }
    code_bytes = (total_bits + 7ull) / 8ull;

    if (!add_u64(kKvPqHeaderBytes, codebook_bytes, wire_bytes) ||
        !add_u64(wire_bytes, code_bytes, wire_bytes) ||
        wire_bytes > kMaxWireBytes) {
        return KvPqStatus::Overflow;
    }
    return KvPqStatus::Ok;
}

KvPqStatus estimate_raw(uint32_t dim, uint32_t vectors, uint64_t & wire_bytes) {
    uint64_t payload = 0;
    if (!mul_u64(vectors, dim, payload) || !mul_u64(payload, sizeof(float), payload) ||
        !add_u64(kKvPqHeaderBytes, payload, wire_bytes) || wire_bytes > kMaxWireBytes) {
        return KvPqStatus::Overflow;
    }
    return KvPqStatus::Ok;
}

// --- stats helpers ----------------------------------------------------------

void set_status(KvPqStats * stats, KvPqStatus status) {
    if (stats != nullptr) {
        stats->status = status;
    }
}

void fill_wire_stats(KvPqStats & st, const std::vector<uint8_t> & wire, size_t n) {
    st.wire_bytes = static_cast<uint64_t>(wire.size());
    st.raw_bytes = static_cast<uint64_t>(n) * sizeof(float);
    st.memory_ratio = st.raw_bytes > 0
        ? static_cast<double>(st.wire_bytes) / static_cast<double>(st.raw_bytes)
        : 1.0;
}

} // namespace

// -----------------------------------------------------------------------------
// Status
// -----------------------------------------------------------------------------

const char * kv_pq_status_reason(KvPqStatus status) {
    switch (status) {
        case KvPqStatus::Ok:                       return "OK";
        case KvPqStatus::InvalidArgument:          return "NODATA:invalid-argument";
        case KvPqStatus::ShapeMismatch:            return "NODATA:shape-mismatch";
        case KvPqStatus::NonFiniteInput:           return "NODATA:nonfinite-input";
        case KvPqStatus::EmptyInput:               return "NODATA:empty-input";
        case KvPqStatus::InsufficientTraining:     return "NODATA:insufficient-training";
        case KvPqStatus::TruncatedWire:            return "NODATA:truncated-wire";
        case KvPqStatus::BadMagic:                 return "RED:bad-magic";
        case KvPqStatus::UnsupportedVersion:       return "RED:unsupported-version";
        case KvPqStatus::ChecksumMismatch:         return "RED:checksum-mismatch";
        case KvPqStatus::DigestMismatch:           return "RED:digest-mismatch";
        case KvPqStatus::MalformedPayload:         return "RED:malformed-payload";
        case KvPqStatus::Overflow:                 return "RED:overflow";
        case KvPqStatus::ErrorBudgetUnsatisfiable: return "RED:error-budget-unsatisfiable";
        case KvPqStatus::MemoryBudgetExceeded:     return "RED:memory-budget-exceeded";
    }
    return "NODATA:unknown-status";
}

// -----------------------------------------------------------------------------
// Configuration
// -----------------------------------------------------------------------------

bool kv_pq_config_valid(const KvPqConfig & cfg) {
    return cfg.dim >= 1 && cfg.dim <= kMaxDim &&
           cfg.coarse_centroids >= 1 && cfg.coarse_centroids <= kMaxCoarse &&
           cfg.subquantizers >= 1 && cfg.subquantizers <= cfg.dim &&
           cfg.subq_bits >= kMinBits && cfg.subq_bits <= kMaxBits &&
           cfg.residual_stages <= kMaxResidual &&
           cfg.max_iters >= 1 && cfg.max_iters <= kMaxIters &&
           std::isfinite(cfg.exact_fallback_max_rel_error) &&
           cfg.exact_fallback_max_rel_error >= 0.0;
}

// -----------------------------------------------------------------------------
// Estimation
// -----------------------------------------------------------------------------

KvPqStatus kv_pq_estimate_bytes(const KvPqConfig & cfg, uint32_t vectors,
                                uint64_t & codebook_bytes,
                                uint64_t & code_bytes,
                                uint64_t & wire_bytes) {
    codebook_bytes = 0;
    code_bytes = 0;
    wire_bytes = 0;
    if (!kv_pq_config_valid(cfg) || vectors == 0) {
        return KvPqStatus::InvalidArgument;
    }
    if (cfg.force_lossless) {
        return estimate_raw(cfg.dim, vectors, wire_bytes);
    }
    return estimate_quantized(cfg, vectors, codebook_bytes, code_bytes, wire_bytes);
}

// -----------------------------------------------------------------------------
// Encode
// -----------------------------------------------------------------------------

KvPqStatus kv_pq_encode(const float * data, size_t n, const KvPqConfig & cfg,
                        std::vector<uint8_t> & wire, KvPqStats * stats) {
    wire.clear();
    if (stats != nullptr) {
        *stats = KvPqStats{};
    }
    if (n == 0) {
        set_status(stats, KvPqStatus::EmptyInput);
        return KvPqStatus::EmptyInput;
    }
    if (data == nullptr) {
        set_status(stats, KvPqStatus::InvalidArgument);
        return KvPqStatus::InvalidArgument;
    }
    if (!kv_pq_config_valid(cfg)) {
        set_status(stats, KvPqStatus::InvalidArgument);
        return KvPqStatus::InvalidArgument;
    }
    if (n % cfg.dim != 0) {
        set_status(stats, KvPqStatus::ShapeMismatch);
        return KvPqStatus::ShapeMismatch;
    }
    if (static_cast<uint64_t>(n) > kMaxElements) {
        set_status(stats, KvPqStatus::Overflow);
        return KvPqStatus::Overflow;
    }
    if (!all_finite(data, n)) {
        set_status(stats, KvPqStatus::NonFiniteInput);
        return KvPqStatus::NonFiniteInput;
    }

    const uint32_t vectors = static_cast<uint32_t>(n / cfg.dim);
    if (vectors == 0 || vectors > kMaxVectors) {
        set_status(stats, KvPqStatus::Overflow);
        return KvPqStatus::Overflow;
    }
    const uint32_t ksub = 1u << cfg.subq_bits;
    if (cfg.coarse_centroids > vectors || ksub > vectors) {
        set_status(stats, KvPqStatus::InsufficientTraining);
        return KvPqStatus::InsufficientTraining;
    }

    uint64_t est_codebook = 0;
    uint64_t est_codes = 0;
    uint64_t est_wire = 0;
    if (!cfg.force_lossless) {
        const KvPqStatus es =
            estimate_quantized(cfg, vectors, est_codebook, est_codes, est_wire);
        if (es != KvPqStatus::Ok) {
            set_status(stats, es);
            return es;
        }
    }

    KvPqStats st;
    st.dim = cfg.dim;
    st.vectors = vectors;
    st.raw_bytes = static_cast<uint64_t>(n) * sizeof(float);

    if (cfg.force_lossless) {
        const std::vector<uint8_t> payload = build_raw_payload(data, n);
        wire = build_wire(true, cfg.dim, vectors, 0, 0, 0, 0, payload);
        st.lossless = true;
        st.coarse_bits = 0;
        fill_wire_stats(st, wire, n);
        st.status = KvPqStatus::Ok;
        if (stats != nullptr) {
            *stats = st;
        }
        return KvPqStatus::Ok;
    }

    PqModel model;
    train_model(data, vectors, cfg, model);

    std::vector<float> rec;
    reconstruct(model, rec);
    double rel = 0.0;
    double mae = 0.0;
    double max_abs = 0.0;
    measure_error(data, rec, n, rel, mae, max_abs);

    const std::vector<uint8_t> payload = build_quantized_payload(model);
    wire = build_wire(false, cfg.dim, vectors, cfg.coarse_centroids,
                      cfg.subquantizers, cfg.subq_bits, cfg.residual_stages + 1,
                      payload);

    bool fallback = false;
    if (cfg.exact_fallback) {
        const uint64_t raw_wire = kKvPqHeaderBytes + static_cast<uint64_t>(n) * sizeof(float);
        if (cfg.exact_fallback_max_rel_error > 0.0 &&
            rel > cfg.exact_fallback_max_rel_error) {
            fallback = true;
        } else if (static_cast<uint64_t>(wire.size()) >= raw_wire) {
            fallback = true;
        }
    }

    if (fallback) {
        const std::vector<uint8_t> raw = build_raw_payload(data, n);
        wire = build_wire(true, cfg.dim, vectors, 0, 0, 0, 0, raw);
        st.lossless = true;
        st.exact_fallback = true;
        fill_wire_stats(st, wire, n);
        st.status = KvPqStatus::Ok;
        if (stats != nullptr) {
            *stats = st;
        }
        return KvPqStatus::Ok;
    }

    st.coarse_centroids = cfg.coarse_centroids;
    st.subquantizers = cfg.subquantizers;
    st.subq_bits = cfg.subq_bits;
    st.residual_stages = static_cast<uint8_t>(cfg.residual_stages);
    st.coarse_bits = model.coarse_bits();
    st.codebook_bytes = est_codebook;
    st.code_bytes = est_codes;
    st.rel_frobenius_error = rel;
    st.mae = mae;
    st.max_abs_error = max_abs;
    fill_wire_stats(st, wire, n);
    st.status = KvPqStatus::Ok;
    if (stats != nullptr) {
        *stats = st;
    }
    return KvPqStatus::Ok;
}

// -----------------------------------------------------------------------------
// Decode
// -----------------------------------------------------------------------------

KvPqStatus kv_pq_decode(const uint8_t * wire, size_t wire_len,
                        std::vector<float> & out, KvPqStats * stats) {
    out.clear();
    if (stats != nullptr) {
        *stats = KvPqStats{};
    }
    auto fail = [stats](KvPqStatus s) {
        set_status(stats, s);
        return s;
    };

    if (wire == nullptr || wire_len < kKvPqHeaderBytes) {
        return fail(KvPqStatus::TruncatedWire);
    }
    if (std::memcmp(wire, kMagic, 4) != 0) {
        return fail(KvPqStatus::BadMagic);
    }
    if (read_u16(wire + 4) != kWireVersion) {
        return fail(KvPqStatus::UnsupportedVersion);
    }
    const uint8_t flags = wire[6];
    if ((flags & static_cast<uint8_t>(~kKnownFlags)) != 0u || wire[7] != 0u ||
        read_u16(wire + 26) != 0u || read_u32(wire + 28) != 0u) {
        return fail(KvPqStatus::MalformedPayload);
    }

    const uint32_t dim = read_u32(wire + 8);
    const uint32_t vectors = read_u32(wire + 12);
    const uint32_t coarse_k = read_u32(wire + 16);
    const uint32_t M = read_u32(wire + 20);
    const uint8_t bits = wire[24];
    const uint32_t stages = wire[25];
    if (dim == 0 || dim > kMaxDim || vectors == 0 || vectors > kMaxVectors) {
        return fail(KvPqStatus::MalformedPayload);
    }
    const uint64_t elements = static_cast<uint64_t>(vectors) * dim;
    if (elements > kMaxElements) {
        return fail(KvPqStatus::Overflow);
    }

    const uint64_t payload_bytes = read_u64(wire + 32);
    const uint64_t available = static_cast<uint64_t>(wire_len - kKvPqHeaderBytes);
    if (payload_bytes > available) {
        return fail(KvPqStatus::TruncatedWire);
    }
    if (payload_bytes < available) {
        return fail(KvPqStatus::MalformedPayload);
    }
    const uint8_t * payload = wire + kKvPqHeaderBytes;
    if (read_u64(wire + 40) != wire_checksum(wire, payload, static_cast<size_t>(payload_bytes))) {
        return fail(KvPqStatus::ChecksumMismatch);
    }
    uint8_t digest[32];
    sha256_bytes(payload, static_cast<size_t>(payload_bytes), digest);
    if (std::memcmp(digest, wire + 48, 32) != 0) {
        return fail(KvPqStatus::DigestMismatch);
    }

    KvPqStats st;
    st.dim = dim;
    st.vectors = vectors;
    st.raw_bytes = elements * sizeof(float);
    st.wire_bytes = static_cast<uint64_t>(wire_len);
    st.memory_ratio = static_cast<double>(st.wire_bytes) / static_cast<double>(st.raw_bytes);

    if ((flags & kFlagLossless) != 0u) {
        if (flags != kFlagLossless || coarse_k != 0 || M != 0 || bits != 0 || stages != 0) {
            return fail(KvPqStatus::MalformedPayload);
        }
        if (payload_bytes != elements * sizeof(float)) {
            return fail(KvPqStatus::MalformedPayload);
        }
        std::vector<float> result(static_cast<size_t>(elements));
        for (uint64_t i = 0; i < elements; ++i) {
            const float v = read_f32(payload + i * 4);
            if (!std::isfinite(v)) {
                return fail(KvPqStatus::MalformedPayload);
            }
            result[static_cast<size_t>(i)] = v;
        }
        out.swap(result);
        st.lossless = true;
        st.status = KvPqStatus::Ok;
        if (stats != nullptr) {
            *stats = st;
        }
        return KvPqStatus::Ok;
    }

    if ((flags & kFlagCoarse) == 0u ||
        ((flags & kFlagResidual) != 0u) != (stages > 1) ||
        coarse_k == 0 || coarse_k > kMaxCoarse ||
        M == 0 || M > dim ||
        bits < kMinBits || bits > kMaxBits ||
        stages < 1 || stages > 1u + kMaxResidual) {
        return fail(KvPqStatus::MalformedPayload);
    }

    // Expected payload shape (also guards against header/payload disagreement).
    const uint64_t ksub = 1ull << bits;
    uint64_t coarse_floats = 0;
    uint64_t sub_floats = 0;
    uint64_t t = 0;
    if (!mul_u64(coarse_k, dim, coarse_floats)) {
        return fail(KvPqStatus::Overflow);
    }
    for (uint32_t m = 0; m < M; ++m) {
        const uint64_t sd = subspace_dim(dim, m, M);
        if (!mul_u64(ksub, sd, t) || !add_u64(sub_floats, t, sub_floats)) {
            return fail(KvPqStatus::Overflow);
        }
    }
    if (!mul_u64(sub_floats, stages, sub_floats) ||
        !add_u64(coarse_floats, sub_floats, sub_floats) ||
        !mul_u64(sub_floats, sizeof(float), sub_floats)) {
        return fail(KvPqStatus::Overflow);
    }
    const uint32_t coarse_bits = ceil_log2_u32(coarse_k);
    uint64_t bits_per_vec = coarse_bits;
    if (!mul_u64(stages, M, t) || !mul_u64(t, bits, t) || !add_u64(bits_per_vec, t, bits_per_vec)) {
        return fail(KvPqStatus::Overflow);
    }
    uint64_t total_bits = 0;
    if (!mul_u64(vectors, bits_per_vec, total_bits) ||
        total_bits > std::numeric_limits<uint64_t>::max() - 7ull) {
        return fail(KvPqStatus::Overflow);
    }
    const uint64_t code_bytes = (total_bits + 7ull) / 8ull;
    uint64_t expected = 0;
    if (!add_u64(sub_floats, code_bytes, expected) || expected != payload_bytes) {
        return fail(KvPqStatus::MalformedPayload);
    }

    // Codebook.
    PqModel model;
    model.dim = dim;
    model.vectors = vectors;
    model.coarse_k = coarse_k;
    model.subquantizers = M;
    model.bits = bits;
    model.stages = stages;
    size_t pos = 0;
    auto read_book = [&](size_t count, std::vector<float> & book) -> bool {
        book.resize(count);
        for (size_t i = 0; i < count; ++i) {
            book[i] = read_f32(payload + pos * 4);
            if (!std::isfinite(book[i])) {
                return false;
            }
            ++pos;
        }
        return true;
    };
    if (!read_book(static_cast<size_t>(coarse_k) * dim, model.coarse)) {
        return fail(KvPqStatus::MalformedPayload);
    }
    model.subq.resize(static_cast<size_t>(stages) * M);
    for (uint32_t s = 0; s < stages; ++s) {
        for (uint32_t m = 0; m < M; ++m) {
            const size_t sd = subspace_dim(dim, m, M);
            if (!read_book(static_cast<size_t>(ksub) * sd,
                           model.subq[static_cast<size_t>(s) * M + m])) {
                return fail(KvPqStatus::MalformedPayload);
            }
        }
    }

    // Codes.
    BitReader br(payload + pos * 4, static_cast<size_t>(code_bytes));
    model.coarse_code.assign(vectors, 0u);
    model.codes.resize(stages);
    for (uint32_t s = 0; s < stages; ++s) {
        model.codes[s].assign(static_cast<size_t>(vectors) * M, 0u);
    }
    for (uint32_t i = 0; i < vectors; ++i) {
        uint32_t code = 0;
        if (!br.get(coarse_bits, code) || code >= coarse_k) {
            return fail(KvPqStatus::MalformedPayload);
        }
        model.coarse_code[i] = code;
        for (uint32_t s = 0; s < stages; ++s) {
            for (uint32_t m = 0; m < M; ++m) {
                if (!br.get(bits, code) || code >= ksub) {
                    return fail(KvPqStatus::MalformedPayload);
                }
                model.codes[s][static_cast<size_t>(i) * M + m] = code;
            }
        }
    }
    if (!br.padding_zero()) {
        return fail(KvPqStatus::MalformedPayload);
    }

    reconstruct(model, out);
    for (float v : out) {
        if (!std::isfinite(v)) {
            out.clear();
            return fail(KvPqStatus::MalformedPayload);
        }
    }

    st.coarse_centroids = coarse_k;
    st.subquantizers = M;
    st.subq_bits = bits;
    st.residual_stages = static_cast<uint8_t>(stages - 1);
    st.coarse_bits = coarse_bits;
    st.codebook_bytes = sub_floats;
    st.code_bytes = code_bytes;
    st.status = KvPqStatus::Ok;
    if (stats != nullptr) {
        *stats = st;
    }
    return KvPqStatus::Ok;
}

// -----------------------------------------------------------------------------
// Adaptive configuration search
// -----------------------------------------------------------------------------

KvPqStatus kv_pq_select_config(const float * data, size_t n,
                               const KvPqConfig & base,
                               const KvPqSearchSpace & space,
                               const KvPqBudget & budget,
                               KvPqConfig & chosen,
                               std::vector<uint8_t> & wire,
                               KvPqStats * stats) {
    wire.clear();
    chosen = KvPqConfig{};
    if (stats != nullptr) {
        *stats = KvPqStats{};
    }
    if (!kv_pq_config_valid(base) || n == 0 || data == nullptr ||
        (budget.max_rel_error <= 0.0 && budget.max_wire_bytes == 0) ||
        (space.coarse_centroids.empty() && space.subquantizers.empty() &&
         space.subq_bits.empty() && space.residual_stages.empty())) {
        set_status(stats, KvPqStatus::InvalidArgument);
        return KvPqStatus::InvalidArgument;
    }
    if (static_cast<uint64_t>(n) > kMaxElements) {
        set_status(stats, KvPqStatus::Overflow);
        return KvPqStatus::Overflow;
    }
    const uint32_t vectors = static_cast<uint32_t>(n / base.dim);
    if (n % base.dim != 0 || vectors == 0) {
        set_status(stats, KvPqStatus::ShapeMismatch);
        return KvPqStatus::ShapeMismatch;
    }
    if (!all_finite(data, n)) {
        set_status(stats, KvPqStatus::NonFiniteInput);
        return KvPqStatus::NonFiniteInput;
    }

    const std::vector<uint32_t> coarse_list = space.coarse_centroids.empty()
        ? std::vector<uint32_t>{ base.coarse_centroids } : space.coarse_centroids;
    const std::vector<uint32_t> subq_list = space.subquantizers.empty()
        ? std::vector<uint32_t>{ base.subquantizers } : space.subquantizers;
    const std::vector<uint8_t> bits_list = space.subq_bits.empty()
        ? std::vector<uint8_t>{ base.subq_bits } : space.subq_bits;
    const std::vector<uint32_t> stage_list = space.residual_stages.empty()
        ? std::vector<uint32_t>{ base.residual_stages } : space.residual_stages;

    struct Candidate {
        KvPqConfig cfg;
        uint64_t wire_bytes;
    };
    std::vector<Candidate> candidates;
    for (uint32_t ck : coarse_list) {
        for (uint32_t m : subq_list) {
            for (uint8_t b : bits_list) {
                for (uint32_t s : stage_list) {
                    KvPqConfig c = base;
                    c.dim = base.dim;
                    c.coarse_centroids = ck;
                    c.subquantizers = m;
                    c.subq_bits = b;
                    c.residual_stages = s;
                    c.exact_fallback = false;
                    c.force_lossless = false;
                    if (!kv_pq_config_valid(c)) {
                        continue;
                    }
                    if (ck > vectors || (1u << b) > vectors) {
                        continue;
                    }
                    uint64_t cb = 0;
                    uint64_t cd = 0;
                    uint64_t total = 0;
                    if (estimate_quantized(c, vectors, cb, cd, total) != KvPqStatus::Ok) {
                        continue;
                    }
                    // De-duplicate identical configurations.
                    bool seen = false;
                    for (const Candidate & prev : candidates) {
                        if (prev.cfg.coarse_centroids == c.coarse_centroids &&
                            prev.cfg.subquantizers == c.subquantizers &&
                            prev.cfg.subq_bits == c.subq_bits &&
                            prev.cfg.residual_stages == c.residual_stages) {
                            seen = true;
                            break;
                        }
                    }
                    if (!seen) {
                        candidates.push_back(Candidate{ c, total });
                    }
                }
            }
        }
    }
    if (candidates.empty()) {
        set_status(stats, KvPqStatus::InsufficientTraining);
        return KvPqStatus::InsufficientTraining;
    }
    std::sort(candidates.begin(), candidates.end(),
              [](const Candidate & a, const Candidate & b) {
                  if (a.wire_bytes != b.wire_bytes) {
                      return a.wire_bytes < b.wire_bytes;
                  }
                  if (a.cfg.coarse_centroids != b.cfg.coarse_centroids) {
                      return a.cfg.coarse_centroids < b.cfg.coarse_centroids;
                  }
                  if (a.cfg.subquantizers != b.cfg.subquantizers) {
                      return a.cfg.subquantizers < b.cfg.subquantizers;
                  }
                  if (a.cfg.subq_bits != b.cfg.subq_bits) {
                      return a.cfg.subq_bits < b.cfg.subq_bits;
                  }
                  return a.cfg.residual_stages < b.cfg.residual_stages;
              });

    bool error_met_memory_missed = false;
    for (const Candidate & cand : candidates) {
        std::vector<uint8_t> trial;
        KvPqStats trial_stats;
        if (kv_pq_encode(data, n, cand.cfg, trial, &trial_stats) != KvPqStatus::Ok) {
            continue;
        }
        const bool memory_ok = budget.max_wire_bytes == 0 ||
            static_cast<uint64_t>(trial.size()) <= budget.max_wire_bytes;
        const bool error_ok = budget.max_rel_error <= 0.0 ||
            trial_stats.rel_frobenius_error <= budget.max_rel_error;
        if (error_ok && memory_ok) {
            chosen = cand.cfg;
            wire = std::move(trial);
            if (stats != nullptr) {
                *stats = trial_stats;
            }
            return KvPqStatus::Ok;
        }
        if (error_ok) {
            error_met_memory_missed = true;
        }
    }

    set_status(stats, error_met_memory_missed ? KvPqStatus::MemoryBudgetExceeded
                                             : KvPqStatus::ErrorBudgetUnsatisfiable);
    return error_met_memory_missed ? KvPqStatus::MemoryBudgetExceeded
                                   : KvPqStatus::ErrorBudgetUnsatisfiable;
}

// -----------------------------------------------------------------------------
// Receipt
// -----------------------------------------------------------------------------

KvPqReceipt kv_pq_receipt(const std::vector<uint8_t> & wire,
                         const KvPqStats & stats) {
    KvPqReceipt r;
    r.dim = stats.dim;
    r.vectors = stats.vectors;
    r.coarse_centroids = stats.coarse_centroids;
    r.subquantizers = stats.subquantizers;
    r.subq_bits = stats.subq_bits;
    r.residual_stages = stats.residual_stages;
    r.lossless = stats.lossless;
    r.wire_bytes = static_cast<uint64_t>(wire.size());
    r.rel_frobenius_error = stats.rel_frobenius_error;
    sha256_bytes(wire.data(), wire.size(), r.digest);
    return r;
}

std::string kv_pq_digest_hex(const uint8_t digest[32]) {
    static const char kHex[] = "0123456789abcdef";
    std::string s;
    s.resize(64);
    for (size_t i = 0; i < 32; ++i) {
        s[2 * i]     = kHex[(digest[i] >> 4) & 0xFu];
        s[2 * i + 1] = kHex[digest[i] & 0xFu];
    }
    return s;
}

std::string kv_pq_receipt_canonical(const KvPqReceipt & receipt) {
    char buf[512];
    std::snprintf(buf, sizeof(buf),
                  "kvpq-receipt/v1|dim=%u|vectors=%u|coarse=%u|subq=%u|bits=%u|"
                  "residual=%u|lossless=%d|wire=%llu|relfe=%.9g|sha256=%s",
                  receipt.dim, receipt.vectors, receipt.coarse_centroids,
                  receipt.subquantizers, static_cast<unsigned>(receipt.subq_bits),
                  static_cast<unsigned>(receipt.residual_stages),
                  receipt.lossless ? 1 : 0,
                  static_cast<unsigned long long>(receipt.wire_bytes),
                  receipt.rel_frobenius_error,
                  kv_pq_digest_hex(receipt.digest).c_str());
    return std::string(buf);
}

} // namespace kvpq
} // namespace cyber_llama
