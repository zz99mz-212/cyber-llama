// Clean-room deterministic lattice / vector-quantization KV codec (R205).
//
// Classical CPU numerical code only: no quantum algorithm, speedup or hardware
// claim is made.  See include/cyber_llama/kv_lattice_codec.hpp for the wire
// format and the design rationale.

#include "cyber_llama/kv_lattice_codec.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>

namespace cyber_llama {
namespace kvlattice {
namespace {

// -----------------------------------------------------------------------------
// Byte helpers
// -----------------------------------------------------------------------------

void write_u16(uint8_t * p, uint16_t v) {
    p[0] = static_cast<uint8_t>(v & 0xFFu);
    p[1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
}

void write_u32(uint8_t * p, uint32_t v) {
    for (int i = 0; i < 4; ++i) {
        p[i] = static_cast<uint8_t>((v >> (8 * i)) & 0xFFu);
    }
}

void write_u64(uint8_t * p, uint64_t v) {
    for (int i = 0; i < 8; ++i) {
        p[i] = static_cast<uint8_t>((v >> (8 * i)) & 0xFFu);
    }
}

uint16_t read_u16(const uint8_t * p) {
    return static_cast<uint16_t>(static_cast<uint16_t>(p[0]) |
                                 (static_cast<uint16_t>(p[1]) << 8));
}

uint32_t read_u32(const uint8_t * p) {
    uint32_t v = 0;
    for (int i = 0; i < 4; ++i) {
        v |= static_cast<uint32_t>(p[i]) << (8 * i);
    }
    return v;
}

uint64_t read_u64(const uint8_t * p) {
    uint64_t v = 0;
    for (int i = 0; i < 8; ++i) {
        v |= static_cast<uint64_t>(p[i]) << (8 * i);
    }
    return v;
}

uint32_t f32_bits(float f) {
    uint32_t b = 0;
    std::memcpy(&b, &f, sizeof(b));
    return b;
}

float bits_f32(uint32_t b) {
    float f = 0.0f;
    std::memcpy(&f, &b, sizeof(f));
    return f;
}

bool all_finite(const float * p, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(p[i])) {
            return false;
        }
    }
    return true;
}

bool is_pow2(uint32_t v) { return v != 0 && (v & (v - 1u)) == 0; }

// -----------------------------------------------------------------------------
// Checksum (FNV-1a 64)
// -----------------------------------------------------------------------------

constexpr uint64_t kFnvOffsetBasis = 14695981039346656037ULL;
constexpr uint64_t kFnvPrime = 1099511628211ULL;

uint64_t fnv1a64(uint64_t seed, const uint8_t * data, size_t len) {
    uint64_t h = seed;
    for (size_t i = 0; i < len; ++i) {
        h ^= static_cast<uint64_t>(data[i]);
        h *= kFnvPrime;
    }
    return h;
}

uint64_t wire_checksum(const uint8_t * header48, const std::vector<uint8_t> & payload) {
    uint64_t h = fnv1a64(kFnvOffsetBasis, header48, 48);
    return fnv1a64(h, payload.data(), payload.size());
}

// -----------------------------------------------------------------------------
// SHA-256 (FIPS 180-4), self-contained
// -----------------------------------------------------------------------------

uint32_t rotr32(uint32_t x, int n) { return (x >> n) | (x << (32 - n)); }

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
        k = g;
        g = f;
        f = e;
        e = d + t1;
        d = c;
        c = b;
        b = a;
        a = t1 + t2;
    }
    h[0] += a;
    h[1] += b;
    h[2] += c;
    h[3] += d;
    h[4] += e;
    h[5] += f;
    h[6] += g;
    h[7] += k;
}

void sha256_bytes(const uint8_t * data, size_t len, uint8_t out[32]) {
    uint32_t h[8] = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
                    0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};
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
        out[4 * j] = static_cast<uint8_t>((h[j] >> 24) & 0xFFu);
        out[4 * j + 1] = static_cast<uint8_t>((h[j] >> 16) & 0xFFu);
        out[4 * j + 2] = static_cast<uint8_t>((h[j] >> 8) & 0xFFu);
        out[4 * j + 3] = static_cast<uint8_t>(h[j] & 0xFFu);
    }
}

// -----------------------------------------------------------------------------
// Hadamard rotation
// -----------------------------------------------------------------------------

void fwht_normalized(double * v, size_t n) {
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
    for (size_t i = 0; i < n; ++i) {
        v[i] *= inv;
    }
}

// -----------------------------------------------------------------------------
// Lattice nearest-point quantizers
// -----------------------------------------------------------------------------

int argmax_abs8(const double r[8]) {
    int k = 0;
    for (int i = 1; i < 8; ++i) {
        if (std::fabs(r[i]) > std::fabs(r[k])) {
            k = i;
        }
    }
    return k;
}

// Keeps llround() inside its domain for hostile or non-finite public input.
double sanitize(double v) {
    if (!std::isfinite(v)) {
        return 0.0;
    }
    return std::max(-1e9, std::min(1e9, v));
}

int argmax_abs4(const double r[4]) {
    int k = 0;
    for (int i = 1; i < 4; ++i) {
        if (std::fabs(r[i]) > std::fabs(r[k])) {
            k = i;
        }
    }
    return k;
}

void nearest_e8(const double in[8], double out[8], bool & half) {
    int64_t f[8];
    double r[8];
    int64_t sum = 0;
    for (int i = 0; i < 8; ++i) {
        f[i] = static_cast<int64_t>(std::llround(sanitize(in[i])));
        r[i] = sanitize(in[i]) - static_cast<double>(f[i]);
        sum += f[i];
    }
    if (sum & 1) {
        const int k = argmax_abs8(r);
        f[k] += (r[k] >= 0.0) ? 1 : -1;
    }

    int64_t g[8];
    double rr[8];
    int64_t sum2 = 0;
    for (int i = 0; i < 8; ++i) {
        g[i] = static_cast<int64_t>(std::llround(sanitize(in[i]) - 0.5));
        rr[i] = sanitize(in[i]) - (static_cast<double>(g[i]) + 0.5);
        sum2 += g[i];
    }
    if ((sum2 & 1) == 0) {
        const int k = argmax_abs8(rr);
        g[k] += (rr[k] >= 0.0) ? 1 : -1;
    }

    double err_d8 = 0.0;
    double err_coset = 0.0;
    for (int i = 0; i < 8; ++i) {
        const double d0 = in[i] - static_cast<double>(f[i]);
        const double d1 = in[i] - (static_cast<double>(g[i]) + 0.5);
        err_d8 += d0 * d0;
        err_coset += d1 * d1;
    }
    if (err_coset < err_d8) {
        half = true;
        for (int i = 0; i < 8; ++i) {
            out[i] = static_cast<double>(g[i]) + 0.5;
        }
    } else {
        half = false;
        for (int i = 0; i < 8; ++i) {
            out[i] = static_cast<double>(f[i]);
        }
    }
}

void nearest_d4(const double in[4], double out[4]) {
    int64_t f[4];
    double r[4];
    int64_t sum = 0;
    for (int i = 0; i < 4; ++i) {
        f[i] = static_cast<int64_t>(std::llround(sanitize(in[i])));
        r[i] = sanitize(in[i]) - static_cast<double>(f[i]);
        sum += f[i];
    }
    if (sum & 1) {
        const int k = argmax_abs4(r);
        f[k] += (r[k] >= 0.0) ? 1 : -1;
    }
    for (int i = 0; i < 4; ++i) {
        out[i] = static_cast<double>(f[i]);
    }
}

void nearest_z8(const double in[8], double out[8]) {
    for (int i = 0; i < 8; ++i) {
        out[i] = static_cast<double>(std::llround(sanitize(in[i])));
    }
}

// -----------------------------------------------------------------------------
// Bit packing
// -----------------------------------------------------------------------------

uint32_t mask_bits(int bits) {
    return bits >= 32 ? 0xFFFFFFFFu : ((1u << bits) - 1u);
}

int64_t sign_extend(uint32_t code, int bits) {
    const uint32_t sign = 1u << (bits - 1);
    if (code & sign) {
        return static_cast<int64_t>(code) - (static_cast<int64_t>(1) << bits);
    }
    return static_cast<int64_t>(code);
}

struct BitWriter {
    std::vector<uint8_t> & out;
    uint64_t acc = 0;
    int nbits = 0;

    explicit BitWriter(std::vector<uint8_t> & dst) : out(dst) {}

    void put(uint32_t value, int bits) {
        acc |= (static_cast<uint64_t>(value) & mask_bits(bits)) << nbits;
        nbits += bits;
        while (nbits >= 8) {
            out.push_back(static_cast<uint8_t>(acc & 0xFFu));
            acc >>= 8;
            nbits -= 8;
        }
    }

    void put_signed(int64_t value, int bits) {
        put(static_cast<uint32_t>(static_cast<uint64_t>(value) & mask_bits(bits)), bits);
    }

    void flush() {
        if (nbits > 0) {
            out.push_back(static_cast<uint8_t>(acc & 0xFFu));
        }
        acc = 0;
        nbits = 0;
    }
};

struct BitReader {
    const uint8_t * data;
    size_t len;
    size_t bitpos = 0;
    bool ok = true;

    BitReader(const uint8_t * p, size_t n) : data(p), len(n) {}

    uint32_t get(int bits) {
        uint32_t v = 0;
        for (int i = 0; i < bits; ++i) {
            const size_t byte = bitpos >> 3;
            if (byte >= len) {
                ok = false;
                return 0;
            }
            const uint32_t bit = (static_cast<uint32_t>(data[byte]) >> (bitpos & 7)) & 1u;
            v |= bit << i;
            ++bitpos;
        }
        return v;
    }

    int64_t get_signed(int bits) { return sign_extend(get(bits), bits); }

    size_t bytes_consumed() const { return (bitpos + 7) / 8; }
};

// -----------------------------------------------------------------------------
// Block quantization
// -----------------------------------------------------------------------------

struct QuantEval {
    bool overflow = true;
    double sse = 0.0;
    float scale = 0.0f;
    std::vector<double> q;    // lattice point (in lattice units), block_size
    std::vector<uint8_t> half; // per E8 group parity flag
    std::vector<int16_t> codes; // scalar codes, count entries
};

int64_t coord_limit(uint8_t bits) {
    return (static_cast<int64_t>(1) << (bits - 1)) - 1;
}

int64_t coord_low(uint8_t bits) {
    return -(static_cast<int64_t>(1) << (bits - 1));
}

// Quantizes every group of `block_size` (already zero-padded) values at `scale`
// and reports whether any integer coordinate left the signed range.
bool quantize_groups(const double * x, uint32_t block_size, KvLatticeKind kind,
                     uint8_t bits, double scale,
                     std::vector<double> & q, std::vector<uint8_t> & half) {
    const int dim = static_cast<int>(kv_lattice_kind_dim(kind));
    const uint32_t groups = block_size / static_cast<uint32_t>(dim);
    const int64_t lo = coord_low(bits);
    const int64_t hi = coord_limit(bits);
    q.assign(block_size, 0.0);
    half.assign(groups, 0);
    for (uint32_t g = 0; g < groups; ++g) {
        const double * src = x + static_cast<size_t>(g) * static_cast<size_t>(dim);
        if (kind == KvLatticeKind::E8) {
            double in8[8];
            double out8[8];
            for (int i = 0; i < 8; ++i) {
                in8[i] = src[i] / scale;
            }
            bool is_half = false;
            nearest_e8(in8, out8, is_half);
            for (int i = 0; i < 8; ++i) {
                const int64_t t = static_cast<int64_t>(
                    std::llround(is_half ? out8[i] - 0.5 : out8[i]));
                if (t < lo || t > hi) {
                    return false;
                }
                q[static_cast<size_t>(g) * 8 + static_cast<size_t>(i)] = out8[i];
            }
            half[g] = is_half ? 1u : 0u;
        } else if (kind == KvLatticeKind::D4) {
            double in4[4];
            double out4[4];
            for (int i = 0; i < 4; ++i) {
                in4[i] = src[i] / scale;
            }
            nearest_d4(in4, out4);
            for (int i = 0; i < 4; ++i) {
                const int64_t t = static_cast<int64_t>(std::llround(out4[i]));
                if (t < lo || t > hi) {
                    return false;
                }
                q[static_cast<size_t>(g) * 4 + static_cast<size_t>(i)] = out4[i];
            }
        } else {
            double in8[8];
            double out8[8];
            for (int i = 0; i < 8; ++i) {
                in8[i] = src[i] / scale;
            }
            nearest_z8(in8, out8);
            for (int i = 0; i < 8; ++i) {
                const int64_t t = static_cast<int64_t>(std::llround(out8[i]));
                if (t < lo || t > hi) {
                    return false;
                }
                q[static_cast<size_t>(g) * 8 + static_cast<size_t>(i)] = out8[i];
            }
        }
    }
    return true;
}

double sse_of(const double * x, const std::vector<double> & q, uint32_t count,
              double scale) {
    double sse = 0.0;
    for (uint32_t i = 0; i < count; ++i) {
        const double d = x[i] - scale * q[i];
        sse += d * d;
    }
    return sse;
}

QuantEval eval_lattice(const double * x, uint32_t count, uint32_t block_size,
                       KvLatticeKind kind, uint8_t bits) {
    QuantEval best;
    best.overflow = true;
    double max_abs = 0.0;
    for (uint32_t i = 0; i < count; ++i) {
        max_abs = std::max(max_abs, std::fabs(x[i]));
    }
    if (max_abs == 0.0) {
        best.overflow = false;
        best.sse = 0.0;
        best.scale = 0.0f;
        best.q.assign(block_size, 0.0);
        best.half.assign(block_size / kv_lattice_kind_dim(kind), 0);
        return best;
    }

    const double range = static_cast<double>(coord_limit(bits));
    const double base = max_abs / range;
    static const double kMultipliers[] = {1.0, 1.2, 0.85, 1.5, 0.7, 2.0, 0.5, 3.0};
    double best_sse = std::numeric_limits<double>::infinity();
    std::vector<double> q;
    std::vector<uint8_t> half;

    for (double m : kMultipliers) {
        double scale = base * m;
        if (!(scale > 0.0) || !std::isfinite(scale)) {
            continue;
        }
        float fs = static_cast<float>(scale);
        double s = static_cast<double>(fs);
        if (!(s > 0.0) || !std::isfinite(s)) {
            continue;
        }
        if (!quantize_groups(x, block_size, kind, bits, s, q, half)) {
            continue;
        }
        for (int it = 0; it < 2; ++it) {
            double dot_xq = 0.0;
            double dot_qq = 0.0;
            for (uint32_t i = 0; i < count; ++i) {
                dot_xq += x[i] * q[i];
                dot_qq += q[i] * q[i];
            }
            if (!(dot_qq > 1e-30)) {
                break;
            }
            const double refined = dot_xq / dot_qq;
            if (!(refined > 0.0) || !std::isfinite(refined)) {
                break;
            }
            const float rfs = static_cast<float>(refined);
            const double rs = static_cast<double>(rfs);
            if (!(rs > 0.0) || rs == s) {
                break;
            }
            std::vector<double> nq;
            std::vector<uint8_t> nhalf;
            if (!quantize_groups(x, block_size, kind, bits, rs, nq, nhalf)) {
                break;
            }
            q.swap(nq);
            half.swap(nhalf);
            s = rs;
            fs = rfs;
        }
        const double sse = sse_of(x, q, count, s);
        if (sse < best_sse) {
            best_sse = sse;
            best.overflow = false;
            best.sse = sse;
            best.scale = fs;
            best.q = q;
            best.half = half;
        }
    }
    return best;
}

QuantEval eval_scalar(const double * x, uint32_t count, uint8_t bits) {
    QuantEval ev;
    ev.overflow = false;
    double max_abs = 0.0;
    for (uint32_t i = 0; i < count; ++i) {
        max_abs = std::max(max_abs, std::fabs(x[i]));
    }
    const int64_t hi = coord_limit(bits);
    const int64_t lo = coord_low(bits);
    ev.codes.assign(count, 0);
    if (max_abs == 0.0) {
        ev.sse = 0.0;
        ev.scale = 0.0f;
        return ev;
    }
    double scale = max_abs / static_cast<double>(hi);
    float fs = static_cast<float>(scale);
    double s = static_cast<double>(fs);
    if (!(s > 0.0) || !std::isfinite(s)) {
        ev.overflow = true;
        return ev;
    }
    auto quantize_at = [&](double sc) {
        double sse = 0.0;
        for (uint32_t i = 0; i < count; ++i) {
            int64_t c = static_cast<int64_t>(std::llround(x[i] / sc));
            c = std::max(lo, std::min(hi, c));
            ev.codes[i] = static_cast<int16_t>(c);
            const double d = x[i] - sc * static_cast<double>(c);
            sse += d * d;
        }
        return sse;
    };
    double best_sse = quantize_at(s);
    for (int it = 0; it < 2; ++it) {
        double dot_xc = 0.0;
        double dot_cc = 0.0;
        for (uint32_t i = 0; i < count; ++i) {
            dot_xc += x[i] * static_cast<double>(ev.codes[i]);
            dot_cc += static_cast<double>(ev.codes[i]) * static_cast<double>(ev.codes[i]);
        }
        if (!(dot_cc > 1e-30)) {
            break;
        }
        const double refined = dot_xc / dot_cc;
        if (!(refined > 0.0) || !std::isfinite(refined)) {
            break;
        }
        const float rfs = static_cast<float>(refined);
        const double rs = static_cast<double>(rfs);
        if (!(rs > 0.0) || rs == s) {
            break;
        }
        std::vector<int16_t> trial(count, 0);
        std::vector<int16_t> saved = ev.codes;
        ev.codes = trial;
        const double trial_sse = quantize_at(rs);
        if (trial_sse < best_sse) {
            best_sse = trial_sse;
            s = rs;
            fs = rfs;
        } else {
            ev.codes = saved;
            break;
        }
    }
    ev.scale = fs;
    ev.sse = best_sse;
    return ev;
}

// -----------------------------------------------------------------------------
// Record serialization / block choice
// -----------------------------------------------------------------------------

struct BlockChoice {
    uint8_t tag = kKvLatticeTagRaw;
    uint8_t bits = 0;
    float scale = 0.0f;
    double rel_error = 0.0;
    std::vector<double> q;
    std::vector<uint8_t> half;
    std::vector<int16_t> codes;
};

size_t lattice_payload_bytes(uint32_t block_size, KvLatticeKind kind, uint8_t bits) {
    const uint32_t dim = kv_lattice_kind_dim(kind);
    const uint32_t groups = block_size / dim;
    const uint64_t bits_per_group =
        static_cast<uint64_t>(dim) * bits + (kind == KvLatticeKind::E8 ? 1ull : 0ull);
    return static_cast<size_t>((static_cast<uint64_t>(groups) * bits_per_group + 7ull) / 8ull);
}

size_t scalar_payload_bytes(uint32_t count, uint8_t bits) {
    return static_cast<size_t>((static_cast<uint64_t>(count) * bits + 7ull) / 8ull);
}

void serialize_record(std::vector<uint8_t> & out, const BlockChoice & choice,
                      uint32_t block_size, uint32_t count) {
    const size_t start = out.size();
    out.resize(start + kKvLatticeRecordPrefix, 0);
    uint8_t * p = out.data() + start;
    p[0] = choice.tag;
    p[1] = 0;
    p[2] = choice.bits;
    p[3] = 0;
    write_u16(p + 4, static_cast<uint16_t>(count));
    write_u16(p + 6, 0);
    write_u32(p + 8, f32_bits(choice.scale));
    write_u32(p + 12, f32_bits(static_cast<float>(choice.rel_error)));

    if (choice.tag == kKvLatticeTagRaw) {
        // The raw f32 payload is appended bit-exactly by the caller.
        return;
    }

    BitWriter bw(out);
    if (choice.tag == kKvLatticeTagScalar) {
        for (uint32_t i = 0; i < count; ++i) {
            bw.put_signed(choice.codes[i], choice.bits);
        }
    } else {
        const KvLatticeKind kind = (choice.tag == kKvLatticeTagE8)
                                       ? KvLatticeKind::E8
                                       : (choice.tag == kKvLatticeTagD4)
                                             ? KvLatticeKind::D4
                                             : KvLatticeKind::Integer;
        const uint32_t dim = kv_lattice_kind_dim(kind);
        p[1] = static_cast<uint8_t>(dim);
        const uint32_t groups = block_size / dim;
        for (uint32_t g = 0; g < groups; ++g) {
            for (uint32_t i = 0; i < dim; ++i) {
                const double v = choice.q[static_cast<size_t>(g) * dim + i];
                const int64_t t = static_cast<int64_t>(
                    std::llround(kind == KvLatticeKind::E8 && choice.half[g]
                                     ? v - 0.5
                                     : v));
                bw.put_signed(t, choice.bits);
            }
            if (kind == KvLatticeKind::E8) {
                bw.put(choice.half[g], 1);
            }
        }
    }
    bw.flush();
}

// Reconstructs the rotated-domain values a record represents.
bool decode_record_values(const uint8_t * rec, size_t rec_len, uint32_t block_size,
                          std::vector<double> & recon, KvLatticeStatus & err) {
    recon.clear();
    const uint8_t tag = rec[0];
    const uint8_t dim = rec[1];
    const uint8_t bits = rec[2];
    const uint8_t flags = rec[3];
    const uint32_t count = read_u16(rec + 4);
    const uint16_t reserved = read_u16(rec + 6);
    const float scale = bits_f32(read_u32(rec + 8));
    if (flags != 0 || reserved != 0) {
        err = KvLatticeStatus::MalformedPayload;
        return false;
    }
    if (count == 0 || count > block_size) {
        err = KvLatticeStatus::MalformedPayload;
        return false;
    }
    if (!std::isfinite(scale) || scale < 0.0f) {
        err = KvLatticeStatus::MalformedPayload;
        return false;
    }
    const size_t payload = rec_len - kKvLatticeRecordPrefix;
    if (tag == kKvLatticeTagRaw) {
        if (bits != 0 || dim != 0 || scale != 0.0f) {
            err = KvLatticeStatus::MalformedPayload;
            return false;
        }
        if (payload != static_cast<size_t>(count) * 4u) {
            err = KvLatticeStatus::MalformedPayload;
            return false;
        }
        recon.resize(count);
        for (uint32_t i = 0; i < count; ++i) {
            recon[i] = static_cast<double>(bits_f32(read_u32(rec + kKvLatticeRecordPrefix + 4u * i)));
            if (!std::isfinite(recon[i])) {
                err = KvLatticeStatus::NonFiniteDecoded;
                return false;
            }
        }
        return true;
    }
    if (tag == kKvLatticeTagScalar) {
        if (dim != 0 || bits < kKvLatticeMinCoordBits || bits > kKvLatticeMaxCoordBits) {
            err = KvLatticeStatus::MalformedPayload;
            return false;
        }
        if (payload != scalar_payload_bytes(count, bits)) {
            err = KvLatticeStatus::MalformedPayload;
            return false;
        }
        BitReader br(rec + kKvLatticeRecordPrefix, payload);
        recon.assign(block_size, 0.0);
        bool nonzero = false;
        for (uint32_t i = 0; i < count; ++i) {
            const int64_t c = br.get_signed(bits);
            if (c != 0) {
                nonzero = true;
            }
            recon[i] = static_cast<double>(scale) * static_cast<double>(c);
        }
        if (!br.ok) {
            err = KvLatticeStatus::TruncatedWire;
            return false;
        }
        if (scale == 0.0f && nonzero) {
            err = KvLatticeStatus::MalformedPayload;
            return false;
        }
        return true;
    }
    if (tag > kKvLatticeTagZ8) {
        err = KvLatticeStatus::MalformedPayload;
        return false;
    }
    const KvLatticeKind kind = (tag == kKvLatticeTagE8)
                                   ? KvLatticeKind::E8
                                   : (tag == kKvLatticeTagD4) ? KvLatticeKind::D4
                                                              : KvLatticeKind::Integer;
    if (dim != kv_lattice_kind_dim(kind)) {
        err = KvLatticeStatus::MalformedPayload;
        return false;
    }
    if (bits < kKvLatticeMinCoordBits || bits > kKvLatticeMaxCoordBits) {
        err = KvLatticeStatus::MalformedPayload;
        return false;
    }
    const size_t expected = lattice_payload_bytes(block_size, kind, bits);
    if (payload != expected) {
        err = KvLatticeStatus::MalformedPayload;
        return false;
    }
    BitReader br(rec + kKvLatticeRecordPrefix, payload);
    recon.assign(block_size, 0.0);
    bool nonzero = false;
    const uint32_t groups = block_size / dim;
    for (uint32_t g = 0; g < groups; ++g) {
        int64_t t[8] = {0};
        int64_t sum = 0;
        for (uint32_t i = 0; i < dim; ++i) {
            t[i] = br.get_signed(bits);
            sum += t[i];
        }
        uint32_t half = 0;
        if (kind == KvLatticeKind::E8) {
            half = br.get(1);
            // E8 = D8 (even integer sum) union (D8 + 1/2) (odd sum).
            if (((sum & 1) != 0) != (half != 0)) {
                err = KvLatticeStatus::MalformedPayload;
                return false;
            }
        } else if (kind == KvLatticeKind::D4) {
            if ((sum & 1) != 0) {
                err = KvLatticeStatus::MalformedPayload;
                return false;
            }
        }
        for (uint32_t i = 0; i < dim; ++i) {
            double v = static_cast<double>(t[i]) + (half != 0 ? 0.5 : 0.0);
            if (v != 0.0) {
                nonzero = true;
            }
            recon[static_cast<size_t>(g) * dim + i] = static_cast<double>(scale) * v;
        }
    }
    if (!br.ok) {
        err = KvLatticeStatus::TruncatedWire;
        return false;
    }
    if (scale == 0.0f && nonzero) {
        err = KvLatticeStatus::MalformedPayload;
        return false;
    }
    for (double v : recon) {
        if (!std::isfinite(v)) {
            err = KvLatticeStatus::NonFiniteDecoded;
            return false;
        }
    }
    return true;
}

uint32_t tag_kind(KvLatticeKind kind) {
    switch (kind) {
        case KvLatticeKind::E8: return kKvLatticeTagE8;
        case KvLatticeKind::D4: return kKvLatticeTagD4;
        case KvLatticeKind::Integer: return kKvLatticeTagZ8;
        default: return kKvLatticeTagZ8;
    }
}

} // namespace

// -----------------------------------------------------------------------------
// Public helpers
// -----------------------------------------------------------------------------

const char * kv_lattice_status_reason(KvLatticeStatus status) noexcept {
    switch (status) {
        case KvLatticeStatus::Ok: return "OK";
        case KvLatticeStatus::InvalidArgument: return "NODATA:invalid-argument";
        case KvLatticeStatus::ConfigInvalid: return "NODATA:config-invalid";
        case KvLatticeStatus::ShapeMismatch: return "NODATA:shape-mismatch";
        case KvLatticeStatus::NonFiniteInput: return "NODATA:non-finite-input";
        case KvLatticeStatus::SizeOverflow: return "RED:size-overflow";
        case KvLatticeStatus::TruncatedWire: return "NODATA:truncated-wire";
        case KvLatticeStatus::TrailingBytes: return "NODATA:trailing-bytes";
        case KvLatticeStatus::BadMagic: return "NODATA:bad-magic";
        case KvLatticeStatus::UnsupportedVersion: return "NODATA:unsupported-version";
        case KvLatticeStatus::UnsupportedCodec: return "NODATA:unsupported-codec";
        case KvLatticeStatus::MalformedPayload: return "NODATA:malformed-payload";
        case KvLatticeStatus::ChecksumMismatch: return "RED:checksum-mismatch";
        case KvLatticeStatus::DigestMismatch: return "RED:digest-mismatch";
        case KvLatticeStatus::NonFiniteDecoded: return "NODATA:non-finite-decoded";
        case KvLatticeStatus::ErrorBudgetUnsatisfiable:
            return "RED:error-budget-unsatisfiable";
        case KvLatticeStatus::QuantizerOverflow: return "RED:quantizer-overflow";
    }
    return "NODATA:unknown-status";
}

uint32_t kv_lattice_kind_dim(KvLatticeKind kind) noexcept {
    switch (kind) {
        case KvLatticeKind::E8: return 8;
        case KvLatticeKind::D4: return 4;
        case KvLatticeKind::Integer: return 8;
        case KvLatticeKind::Auto: return 8;
    }
    return 8;
}

const char * kv_lattice_kind_name(KvLatticeKind kind) noexcept {
    switch (kind) {
        case KvLatticeKind::E8: return "E8";
        case KvLatticeKind::D4: return "D4";
        case KvLatticeKind::Integer: return "Z8";
        case KvLatticeKind::Auto: return "auto";
    }
    return "auto";
}

void kv_lattice_nearest_e8(const double in[8], double out[8]) noexcept {
    bool half = false;
    nearest_e8(in, out, half);
}

void kv_lattice_nearest_d4(const double in[4], double out[4]) noexcept {
    nearest_d4(in, out);
}

void kv_lattice_nearest_z8(const double in[8], double out[8]) noexcept {
    nearest_z8(in, out);
}

bool kv_lattice_hadamard(float * v, size_t n) noexcept {
    if (v == nullptr || n == 0 || (n & (n - 1)) != 0) {
        return false;
    }
    std::vector<double> tmp(n);
    for (size_t i = 0; i < n; ++i) {
        tmp[i] = static_cast<double>(v[i]);
    }
    fwht_normalized(tmp.data(), n);
    for (size_t i = 0; i < n; ++i) {
        v[i] = static_cast<float>(tmp[i]);
    }
    return true;
}

bool kv_lattice_is_e8_point(const double p[8]) noexcept {
    bool all_int = true;
    bool all_half = true;
    double sum = 0.0;
    for (int i = 0; i < 8; ++i) {
        const double frac = p[i] - std::floor(p[i]);
        if (std::fabs(frac) > 1e-9) {
            all_int = false;
        }
        if (std::fabs(frac - 0.5) > 1e-9) {
            all_half = false;
        }
        sum += p[i];
    }
    if (!all_int && !all_half) {
        return false;
    }
    const int64_t parity = static_cast<int64_t>(std::llround(sum)) & 1;
    if (all_int) {
        return parity == 0;
    }
    // half-integer coset: the coordinate sum is odd.
    return parity != 0;
}

bool kv_lattice_is_d4_point(const double p[4]) noexcept {
    int64_t sum = 0;
    for (int i = 0; i < 4; ++i) {
        if (std::fabs(p[i] - std::round(p[i])) > 1e-9) {
            return false;
        }
        sum += static_cast<int64_t>(std::llround(p[i]));
    }
    return (sum & 1) == 0;
}

void kv_lattice_sha256(const uint8_t * data, size_t len, uint8_t out[32]) {
    sha256_bytes(data, len, out);
}

std::string kv_lattice_digest_hex(const uint8_t digest[32]) {
    static const char * hex = "0123456789abcdef";
    std::string s;
    s.resize(64);
    for (int i = 0; i < 32; ++i) {
        s[static_cast<size_t>(2 * i)] = hex[(digest[i] >> 4) & 0x0F];
        s[static_cast<size_t>(2 * i + 1)] = hex[digest[i] & 0x0F];
    }
    return s;
}

bool kv_lattice_config_valid(const KvLatticeConfig & cfg) noexcept {
    if (cfg.block_size < 8 || cfg.block_size > kKvLatticeMaxBlockSize) {
        return false;
    }
    if (cfg.block_size % 8 != 0) {
        return false;
    }
    if (cfg.rotate && !is_pow2(cfg.block_size)) {
        return false;
    }
    if (cfg.min_coord_bits < kKvLatticeMinCoordBits ||
        cfg.max_coord_bits > kKvLatticeMaxCoordBits ||
        cfg.min_coord_bits > cfg.max_coord_bits) {
        return false;
    }
    if (cfg.lattice != KvLatticeKind::E8 && cfg.lattice != KvLatticeKind::D4 &&
        cfg.lattice != KvLatticeKind::Integer && cfg.lattice != KvLatticeKind::Auto) {
        return false;
    }
    if (!std::isfinite(cfg.max_rel_error) || cfg.max_rel_error < 0.0 ||
        cfg.max_rel_error > 1.0) {
        return false;
    }
    return true;
}

size_t kv_lattice_block_count(size_t elements, uint32_t block_size) noexcept {
    if (block_size == 0) {
        return 0;
    }
    if (elements > static_cast<size_t>(std::numeric_limits<uint32_t>::max())) {
        return 0;
    }
    const uint64_t n = static_cast<uint64_t>(elements);
    const uint64_t b = static_cast<uint64_t>(block_size);
    return static_cast<size_t>((n + b - 1) / b);
}

// -----------------------------------------------------------------------------
// Encode
// -----------------------------------------------------------------------------

namespace {

KvLatticeStatus encode_impl(const float * data, size_t n, const KvLatticeConfig & cfg,
                            std::vector<uint8_t> & wire, KvLatticeStats * stats) {
    if (stats != nullptr) {
        *stats = KvLatticeStats();
    }
    wire.clear();
    auto fail = [&](KvLatticeStatus s) {
        wire.clear();
        if (stats != nullptr) {
            stats->status = s;
        }
        return s;
    };
    if (data == nullptr && n > 0) {
        return fail(KvLatticeStatus::InvalidArgument);
    }
    if (n == 0) {
        return fail(KvLatticeStatus::InvalidArgument);
    }
    if (n > kKvLatticeMaxElements) {
        return fail(KvLatticeStatus::SizeOverflow);
    }
    if (!kv_lattice_config_valid(cfg)) {
        return fail(KvLatticeStatus::ConfigInvalid);
    }
    if (!all_finite(data, n)) {
        return fail(KvLatticeStatus::NonFiniteInput);
    }
    const size_t blocks = kv_lattice_block_count(n, cfg.block_size);
    if (blocks == 0 || blocks > static_cast<size_t>(std::numeric_limits<uint32_t>::max())) {
        return fail(KvLatticeStatus::SizeOverflow);
    }

    std::vector<KvLatticeKind> kinds;
    if (cfg.lattice == KvLatticeKind::Auto) {
        kinds = {KvLatticeKind::E8, KvLatticeKind::D4, KvLatticeKind::Integer};
    } else {
        kinds = {cfg.lattice};
    }

    std::vector<uint8_t> payload;
    payload.reserve(static_cast<size_t>(n) * 2);

    double total_sse = 0.0;
    double total_norm = 0.0;
    double total_abs = 0.0;
    double max_abs_err = 0.0;
    double max_block_rel = 0.0;
    uint64_t quantized_count = 0;
    uint64_t bits_weighted = 0;
    uint8_t min_bits = 255;
    uint8_t max_bits = 0;

    std::vector<double> orig(cfg.block_size);
    std::vector<double> rot(cfg.block_size);
    std::vector<double> recon(cfg.block_size);

    for (size_t b = 0; b < blocks; ++b) {
        const size_t offset = b * cfg.block_size;
        const uint32_t count = static_cast<uint32_t>(
            std::min<size_t>(cfg.block_size, n - offset));
        for (uint32_t i = 0; i < cfg.block_size; ++i) {
            orig[i] = (i < count) ? static_cast<double>(data[offset + i]) : 0.0;
        }
        rot = orig;
        if (cfg.rotate && cfg.block_size > 1) {
            fwht_normalized(rot.data(), cfg.block_size);
        }

        // Exact error of a candidate measured after inverting the rotation.
        // For a full block this equals the rotated-domain error; the final
        // partial block is zero padded before the rotation, so only an exact
        // reconstruction reports the error the decoder will actually produce.
        auto exact_rot_rel = [&](uint8_t tag, const std::vector<double> & q,
                                 const std::vector<int16_t> & codes,
                                 float scale) -> double {
            std::vector<double> rec(cfg.block_size, 0.0);
            if (tag == kKvLatticeTagScalar) {
                for (uint32_t i = 0; i < count; ++i) {
                    rec[i] = static_cast<double>(scale) * static_cast<double>(codes[i]);
                }
            } else {
                for (uint32_t i = 0; i < cfg.block_size; ++i) {
                    rec[i] = static_cast<double>(scale) * q[i];
                }
            }
            if (cfg.rotate && cfg.block_size > 1) {
                fwht_normalized(rec.data(), cfg.block_size);
            }
            double sse = 0.0;
            double norm = 0.0;
            for (uint32_t i = 0; i < count; ++i) {
                const double d = orig[i] - rec[i];
                sse += d * d;
                norm += orig[i] * orig[i];
            }
            return (norm > 0.0)
                       ? std::sqrt(sse / norm)
                       : (sse > 0.0 ? std::numeric_limits<double>::infinity() : 0.0);
        };
        auto candidate_rel = [&](const QuantEval & ev, uint8_t tag) -> double {
            if (count == cfg.block_size) {
                double norm = 0.0;
                for (uint32_t i = 0; i < count; ++i) {
                    norm += rot[i] * rot[i];
                }
                return (norm > 0.0)
                           ? std::sqrt(ev.sse / norm)
                           : (ev.sse > 0.0 ? std::numeric_limits<double>::infinity() : 0.0);
            }
            return exact_rot_rel(tag, ev.q, ev.codes, ev.scale);
        };

        BlockChoice choice;
        bool have = false;

        // Evaluate every allowed (kind, bits) candidate; keep the smallest
        // record that meets the error budget, tie-breaking on lower error.
        size_t best_bytes = std::numeric_limits<size_t>::max();
        double best_err = std::numeric_limits<double>::infinity();
        for (KvLatticeKind kind : kinds) {
            for (uint8_t bits = cfg.min_coord_bits; bits <= cfg.max_coord_bits; ++bits) {
                QuantEval ev = eval_lattice(rot.data(), count, cfg.block_size, kind, bits);
                if (ev.overflow) {
                    continue;
                }
                const double rel = candidate_rel(ev, static_cast<uint8_t>(tag_kind(kind)));
                if (rel > cfg.max_rel_error + 1e-12) {
                    continue;
                }
                const size_t bytes = kKvLatticeRecordPrefix +
                                     lattice_payload_bytes(cfg.block_size, kind, bits);
                if (bytes < best_bytes || (bytes == best_bytes && rel < best_err)) {
                    best_bytes = bytes;
                    best_err = rel;
                    choice.tag = static_cast<uint8_t>(tag_kind(kind));
                    choice.bits = bits;
                    choice.scale = ev.scale;
                    choice.q = ev.q;
                    choice.half = ev.half;
                    choice.codes.clear();
                    have = true;
                }
            }
        }

        if (!have) {
            // No lattice candidate met the budget: try the scalar ladder, then
            // fall back to an exact raw record if enabled.
            size_t scalar_bytes = std::numeric_limits<size_t>::max();
            double scalar_err = std::numeric_limits<double>::infinity();
            for (uint8_t bits = cfg.min_coord_bits; bits <= cfg.max_coord_bits; ++bits) {
                QuantEval ev = eval_scalar(rot.data(), count, bits);
                if (ev.overflow) {
                    continue;
                }
                const double rel = candidate_rel(ev, kKvLatticeTagScalar);
                if (rel > cfg.max_rel_error + 1e-12) {
                    continue;
                }
                const size_t bytes = kKvLatticeRecordPrefix + scalar_payload_bytes(count, bits);
                if (bytes < scalar_bytes || (bytes == scalar_bytes && rel < scalar_err)) {
                    scalar_bytes = bytes;
                    scalar_err = rel;
                    choice.tag = kKvLatticeTagScalar;
                    choice.bits = bits;
                    choice.scale = ev.scale;
                    choice.codes = ev.codes;
                    choice.q.clear();
                    choice.half.clear();
                    have = true;
                }
            }
            if (!have) {
                if (!cfg.lossless_fallback) {
                    return fail(KvLatticeStatus::ErrorBudgetUnsatisfiable);
                }
                choice.tag = kKvLatticeTagRaw;
                choice.bits = 0;
                choice.scale = 0.0f;
                choice.q.clear();
                choice.half.clear();
                choice.codes.clear();
                have = true;
            }
        }

        // Reconstruct in the rotated domain, invert the rotation, and measure
        // the exact error against the original (padded) block.
        if (choice.tag == kKvLatticeTagRaw) {
            for (uint32_t i = 0; i < count; ++i) {
                recon[i] = orig[i];
            }
        } else if (choice.tag == kKvLatticeTagScalar) {
            for (uint32_t i = 0; i < count; ++i) {
                recon[i] = static_cast<double>(choice.scale) *
                           static_cast<double>(choice.codes[i]);
            }
            for (uint32_t i = count; i < cfg.block_size; ++i) {
                recon[i] = 0.0;
            }
        } else {
            for (uint32_t i = 0; i < cfg.block_size; ++i) {
                recon[i] = static_cast<double>(choice.scale) * choice.q[i];
            }
        }
        if (cfg.rotate && cfg.block_size > 1 && choice.tag != kKvLatticeTagRaw) {
            fwht_normalized(recon.data(), cfg.block_size);
        }

        double block_sse = 0.0;
        double block_norm = 0.0;
        double block_abs = 0.0;
        double block_max_abs = 0.0;
        for (uint32_t i = 0; i < count; ++i) {
            const double d = orig[i] - recon[i];
            block_sse += d * d;
            block_abs += std::fabs(d);
            block_norm += orig[i] * orig[i];
            block_max_abs = std::max(block_max_abs, std::fabs(d));
        }
        double block_rel = (block_norm > 0.0)
                               ? std::sqrt(block_sse / block_norm)
                               : (block_sse > 0.0 ? std::numeric_limits<double>::infinity() : 0.0);
        // Defensive honesty gate: no non-raw record may exceed the budget.
        if (choice.tag != kKvLatticeTagRaw && block_rel > cfg.max_rel_error + 1e-9) {
            if (!cfg.lossless_fallback) {
                return fail(KvLatticeStatus::ErrorBudgetUnsatisfiable);
            }
            choice.tag = kKvLatticeTagRaw;
            choice.bits = 0;
            choice.scale = 0.0f;
            choice.q.clear();
            choice.half.clear();
            choice.codes.clear();
            for (uint32_t i = 0; i < count; ++i) {
                recon[i] = orig[i];
            }
            block_sse = 0.0;
            block_abs = 0.0;
            block_max_abs = 0.0;
            block_rel = 0.0;
        }
        choice.rel_error = block_rel;
        max_block_rel = std::max(max_block_rel, block_rel);
        max_abs_err = std::max(max_abs_err, block_max_abs);
        total_sse += block_sse;
        total_norm += block_norm;
        total_abs += block_abs;

        if (choice.tag == kKvLatticeTagScalar || choice.tag <= kKvLatticeTagZ8) {
            quantized_count += count;
            bits_weighted += static_cast<uint64_t>(choice.bits) * count;
            min_bits = std::min(min_bits, choice.bits);
            max_bits = std::max(max_bits, choice.bits);
        }

        // Serialize.
        const size_t rec_start = payload.size();
        serialize_record(payload, choice, cfg.block_size, count);
        if (choice.tag == kKvLatticeTagRaw) {
            payload.resize(rec_start + kKvLatticeRecordPrefix + static_cast<size_t>(count) * 4u);
            uint8_t * p = payload.data() + rec_start + kKvLatticeRecordPrefix;
            for (uint32_t i = 0; i < count; ++i) {
                write_u32(p + 4u * i, f32_bits(data[offset + i]));
            }
        }
    }

    // Container header.
    std::vector<uint8_t> wire_out(kKvLatticeHeaderBytes, 0);
    uint8_t * h = wire_out.data();
    std::memcpy(h, kKvLatticeMagic, 4);
    write_u16(h + 4, kKvLatticeVersion);
    h[6] = kKvLatticeCodec;
    uint8_t flags = 0;
    if (cfg.rotate) {
        flags |= kKvLatticeFlagRotated;
    }
    uint32_t raw_blocks = 0;
    uint32_t scalar_blocks = 0;
    // Recount from the payload records by walking them.
    {
        size_t pos = 0;
        for (size_t b = 0; b < blocks; ++b) {
            const uint8_t tag = payload[pos];
            const uint8_t bits = payload[pos + 2];
            const uint32_t cnt = read_u16(payload.data() + pos + 4);
            size_t body = 0;
            if (tag == kKvLatticeTagRaw) {
                body = static_cast<size_t>(cnt) * 4u;
            } else if (tag == kKvLatticeTagScalar) {
                body = scalar_payload_bytes(cnt, bits);
            } else {
                const KvLatticeKind kind = (tag == kKvLatticeTagE8)
                                               ? KvLatticeKind::E8
                                               : (tag == kKvLatticeTagD4)
                                                     ? KvLatticeKind::D4
                                                     : KvLatticeKind::Integer;
                body = lattice_payload_bytes(cfg.block_size, kind, bits);
            }
            if (tag == kKvLatticeTagRaw) {
                ++raw_blocks;
            } else if (tag == kKvLatticeTagScalar) {
                ++scalar_blocks;
            }
            pos += kKvLatticeRecordPrefix + body;
        }
    }
    if (raw_blocks > 0) {
        flags |= kKvLatticeFlagRawFallback;
    }
    if (scalar_blocks > 0) {
        flags |= kKvLatticeFlagScalarFallback;
    }
    h[7] = flags;
    write_u32(h + 8, cfg.block_size);
    write_u32(h + 12, static_cast<uint32_t>(n));
    write_u32(h + 16, static_cast<uint32_t>(blocks));
    write_u32(h + 20, cfg.layer_id);
    h[24] = static_cast<uint8_t>(cfg.lattice);
    h[25] = cfg.min_coord_bits;
    h[26] = cfg.max_coord_bits;
    h[27] = 0;
    write_u32(h + 28, f32_bits(static_cast<float>(cfg.max_rel_error)));
    write_u32(h + 32, static_cast<uint32_t>(payload.size()));
    write_u32(h + 36, static_cast<uint32_t>(payload.size()));
    write_u32(h + 40, raw_blocks);
    write_u32(h + 44, scalar_blocks);
    write_u64(h + 48, wire_checksum(h, payload));
    write_u64(h + 56, 0);
    {
        uint8_t digest[32];
        std::vector<uint8_t> buf(64 + payload.size());
        std::memcpy(buf.data(), h, 64);
        if (!payload.empty()) {
            std::memcpy(buf.data() + 64, payload.data(), payload.size());
        }
        sha256_bytes(buf.data(), buf.size(), digest);
        std::memcpy(h + 64, digest, 32);
    }
    wire_out.insert(wire_out.end(), payload.begin(), payload.end());
    wire.swap(wire_out);

    if (stats != nullptr) {
        KvLatticeStats st;
        st.elements = static_cast<uint32_t>(n);
        st.blocks = static_cast<uint32_t>(blocks);
        st.layer_id = cfg.layer_id;
        st.rotated = cfg.rotate;
        st.error_metrics_available = true;
        st.lattice_blocks = static_cast<uint32_t>(blocks) - raw_blocks - scalar_blocks;
        st.scalar_blocks = scalar_blocks;
        st.raw_blocks = raw_blocks;
        // Lattice-kind counters from the records.
        {
            size_t pos = 0;
            for (size_t b = 0; b < blocks; ++b) {
                const uint8_t tag = payload[pos];
                const uint8_t bits = payload[pos + 2];
                const uint32_t cnt = read_u16(payload.data() + pos + 4);
                size_t body = 0;
                if (tag == kKvLatticeTagRaw) {
                    body = static_cast<size_t>(cnt) * 4u;
                } else if (tag == kKvLatticeTagScalar) {
                    body = scalar_payload_bytes(cnt, bits);
                } else {
                    const KvLatticeKind kind = (tag == kKvLatticeTagE8)
                                                   ? KvLatticeKind::E8
                                                   : (tag == kKvLatticeTagD4)
                                                         ? KvLatticeKind::D4
                                                         : KvLatticeKind::Integer;
                    body = lattice_payload_bytes(cfg.block_size, kind, bits);
                    if (tag == kKvLatticeTagE8) {
                        ++st.e8_blocks;
                    } else if (tag == kKvLatticeTagD4) {
                        ++st.d4_blocks;
                    } else {
                        ++st.z8_blocks;
                    }
                }
                pos += kKvLatticeRecordPrefix + body;
            }
        }
        st.min_bits_used = (min_bits == 255) ? 0 : min_bits;
        st.max_bits_used = max_bits;
        st.mean_bits_used = quantized_count > 0
                                ? static_cast<double>(bits_weighted) /
                                      static_cast<double>(quantized_count)
                                : 0.0;
        st.raw_bytes = static_cast<uint64_t>(n) * sizeof(float);
        st.wire_bytes = wire.size();
        st.payload_bytes = payload.size();
        st.bits_per_element = static_cast<double>(wire.size()) * 8.0 /
                              static_cast<double>(n);
        st.memory_ratio = st.raw_bytes > 0
                              ? static_cast<double>(wire.size()) /
                                    static_cast<double>(st.raw_bytes)
                              : 1.0;
        st.rel_frobenius_error = (total_norm > 0.0)
                                     ? std::sqrt(total_sse / total_norm)
                                     : (total_sse > 0.0 ? std::numeric_limits<double>::infinity() : 0.0);
        st.max_block_rel_error = max_block_rel;
        st.mae = static_cast<double>(total_abs) / static_cast<double>(n);
        st.max_abs_error = max_abs_err;
        st.lossless_fallback_used = raw_blocks > 0;
        st.status = KvLatticeStatus::Ok;
        *stats = st;
    }
    return KvLatticeStatus::Ok;
}

} // namespace

KvLatticeStatus kv_lattice_encode(const float * data, size_t n,
                                 const KvLatticeConfig & cfg,
                                 std::vector<uint8_t> & wire,
                                 KvLatticeStats * stats) {
    return encode_impl(data, n, cfg, wire, stats);
}

// -----------------------------------------------------------------------------
// Decode
// -----------------------------------------------------------------------------

KvLatticeStatus kv_lattice_decode(const uint8_t * wire, size_t wire_len,
                                 std::vector<float> & out,
                                 KvLatticeStats * stats) {
    if (stats != nullptr) {
        *stats = KvLatticeStats();
    }
    out.clear();
    auto fail = [&](KvLatticeStatus s) {
        out.clear();
        if (stats != nullptr) {
            stats->status = s;
        }
        return s;
    };
    if (wire == nullptr || wire_len < kKvLatticeHeaderBytes) {
        return fail(KvLatticeStatus::TruncatedWire);
    }
    const uint8_t * h = wire;
    if (std::memcmp(h, kKvLatticeMagic, 4) != 0) {
        return fail(KvLatticeStatus::BadMagic);
    }
    if (read_u16(h + 4) != kKvLatticeVersion) {
        return fail(KvLatticeStatus::UnsupportedVersion);
    }
    if (h[6] != kKvLatticeCodec) {
        return fail(KvLatticeStatus::UnsupportedCodec);
    }
    const uint8_t flags = h[7];
    if ((flags & static_cast<uint8_t>(~kKvLatticeKnownFlags)) != 0) {
        return fail(KvLatticeStatus::MalformedPayload);
    }
    const uint32_t block_size = read_u32(h + 8);
    const uint32_t elements = read_u32(h + 12);
    const uint32_t num_blocks = read_u32(h + 16);
    const uint32_t layer_id = read_u32(h + 20);
    const uint8_t requested = h[24];
    const uint8_t min_bits = h[25];
    const uint8_t max_bits = h[26];
    const float max_rel = bits_f32(read_u32(h + 28));
    const uint32_t payload_bytes = read_u32(h + 32);
    const uint32_t records_bytes = read_u32(h + 36);
    const uint32_t raw_blocks = read_u32(h + 40);
    const uint32_t scalar_blocks = read_u32(h + 44);
    if (h[27] != 0) {
        return fail(KvLatticeStatus::MalformedPayload);
    }
    if (read_u64(h + 56) != 0) {
        return fail(KvLatticeStatus::MalformedPayload);
    }
    if (block_size < 8 || block_size > kKvLatticeMaxBlockSize || block_size % 8 != 0) {
        return fail(KvLatticeStatus::ShapeMismatch);
    }
    if ((flags & kKvLatticeFlagRotated) != 0 && !is_pow2(block_size)) {
        return fail(KvLatticeStatus::ShapeMismatch);
    }
    if (elements == 0 || elements > kKvLatticeMaxElements) {
        return fail(KvLatticeStatus::SizeOverflow);
    }
    if (min_bits < kKvLatticeMinCoordBits || max_bits > kKvLatticeMaxCoordBits ||
        min_bits > max_bits) {
        return fail(KvLatticeStatus::MalformedPayload);
    }
    if (!std::isfinite(max_rel) || max_rel < 0.0f || max_rel > 1.0f) {
        return fail(KvLatticeStatus::MalformedPayload);
    }
    if (!(requested == 0 || requested == 1 || requested == 2 || requested == 255)) {
        return fail(KvLatticeStatus::MalformedPayload);
    }
    const uint64_t expected_blocks =
        (static_cast<uint64_t>(elements) + block_size - 1) / block_size;
    if (expected_blocks == 0 || expected_blocks > 0xFFFFFFFFull ||
        static_cast<uint64_t>(num_blocks) != expected_blocks) {
        return fail(KvLatticeStatus::ShapeMismatch);
    }
    const uint64_t covered = static_cast<uint64_t>(block_size) * num_blocks;
    if (covered < elements || covered - elements >= block_size) {
        return fail(KvLatticeStatus::ShapeMismatch);
    }
    if (payload_bytes > kKvLatticeMaxPayload || records_bytes != payload_bytes) {
        return fail(KvLatticeStatus::SizeOverflow);
    }
    if (wire_len < kKvLatticeHeaderBytes ||
        payload_bytes != wire_len - kKvLatticeHeaderBytes) {
        return fail((wire_len - kKvLatticeHeaderBytes) > payload_bytes
                        ? KvLatticeStatus::TrailingBytes
                        : KvLatticeStatus::TruncatedWire);
    }
    if (raw_blocks + scalar_blocks > num_blocks) {
        return fail(KvLatticeStatus::MalformedPayload);
    }
    const uint8_t * payload = wire + kKvLatticeHeaderBytes;
    if (read_u64(h + 48) != wire_checksum(h, std::vector<uint8_t>(payload, payload + payload_bytes))) {
        return fail(KvLatticeStatus::ChecksumMismatch);
    }
    {
        std::vector<uint8_t> buf(64 + payload_bytes);
        std::memcpy(buf.data(), h, 64);
        std::memcpy(buf.data() + 64, payload, payload_bytes);
        uint8_t digest[32];
        sha256_bytes(buf.data(), buf.size(), digest);
        if (std::memcmp(digest, h + 64, 32) != 0) {
            return fail(KvLatticeStatus::DigestMismatch);
        }
    }

    out.reserve(elements);
    size_t pos = 0;
    KvLatticeStats st;
    st.elements = elements;
    st.blocks = num_blocks;
    st.layer_id = layer_id;
    st.rotated = (flags & kKvLatticeFlagRotated) != 0;
    st.wire_bytes = wire_len;
    st.payload_bytes = payload_bytes;
    st.raw_bytes = static_cast<uint64_t>(elements) * sizeof(float);

    std::vector<double> recon;
    for (uint32_t b = 0; b < num_blocks; ++b) {
        const uint32_t expected_count =
            static_cast<uint32_t>(std::min<uint64_t>(block_size,
                                                     static_cast<uint64_t>(elements) -
                                                         static_cast<uint64_t>(b) * block_size));
        if (pos + kKvLatticeRecordPrefix > payload_bytes) {
            return fail(KvLatticeStatus::TruncatedWire);
        }
        const uint8_t * rec = payload + pos;
        const uint8_t tag = rec[0];
        const uint8_t bits = rec[2];
        const uint32_t count = read_u16(rec + 4);
        if (count != expected_count) {
            return fail(KvLatticeStatus::MalformedPayload);
        }
        size_t body = 0;
        if (tag == kKvLatticeTagRaw) {
            body = static_cast<size_t>(count) * 4u;
        } else if (tag == kKvLatticeTagScalar) {
            body = scalar_payload_bytes(count, bits);
        } else if (tag <= kKvLatticeTagZ8) {
            const KvLatticeKind kind = (tag == kKvLatticeTagE8)
                                           ? KvLatticeKind::E8
                                           : (tag == kKvLatticeTagD4)
                                                 ? KvLatticeKind::D4
                                                 : KvLatticeKind::Integer;
            body = lattice_payload_bytes(block_size, kind, bits);
        } else {
            return fail(KvLatticeStatus::MalformedPayload);
        }
        if (body > payload_bytes - pos - kKvLatticeRecordPrefix) {
            return fail(KvLatticeStatus::TruncatedWire);
        }
        KvLatticeStatus rerr = KvLatticeStatus::Ok;
        if (!decode_record_values(rec, kKvLatticeRecordPrefix + body, block_size,
                                  recon, rerr)) {
            return fail(rerr);
        }
        if (tag == kKvLatticeTagRaw) {
            // Raw records are original-domain f32 and are never rotated.
            if (recon.size() != count) {
                return fail(KvLatticeStatus::MalformedPayload);
            }
            for (uint32_t i = 0; i < count; ++i) {
                const float f = static_cast<float>(recon[i]);
                if (!std::isfinite(f)) {
                    return fail(KvLatticeStatus::NonFiniteDecoded);
                }
                out.push_back(f);
            }
        } else {
            if (recon.size() != block_size) {
                return fail(KvLatticeStatus::MalformedPayload);
            }
            std::vector<double> vals = recon;
            if (st.rotated) {
                fwht_normalized(vals.data(), block_size);
            }
            for (uint32_t i = 0; i < count; ++i) {
                const float f = static_cast<float>(vals[i]);
                if (!std::isfinite(f)) {
                    return fail(KvLatticeStatus::NonFiniteDecoded);
                }
                out.push_back(f);
            }
        }
        if (tag == kKvLatticeTagRaw) {
            ++st.raw_blocks;
        } else if (tag == kKvLatticeTagScalar) {
            ++st.scalar_blocks;
        } else {
            ++st.lattice_blocks;
            if (tag == kKvLatticeTagE8) {
                ++st.e8_blocks;
            } else if (tag == kKvLatticeTagD4) {
                ++st.d4_blocks;
            } else {
                ++st.z8_blocks;
            }
        }
        if (tag != kKvLatticeTagRaw) {
            st.min_bits_used = (st.min_bits_used == 0)
                                   ? bits
                                   : std::min<uint8_t>(st.min_bits_used, bits);
            st.max_bits_used = std::max<uint8_t>(st.max_bits_used, bits);
        }
        pos += kKvLatticeRecordPrefix + body;
    }
    if (pos != payload_bytes) {
        return fail(KvLatticeStatus::MalformedPayload);
    }
    if (out.size() != elements) {
        return fail(KvLatticeStatus::MalformedPayload);
    }
    st.bits_per_element = static_cast<double>(wire_len) * 8.0 /
                          static_cast<double>(elements);
    st.memory_ratio = st.raw_bytes > 0
                          ? static_cast<double>(wire_len) / static_cast<double>(st.raw_bytes)
                          : 1.0;
    st.lossless_fallback_used = st.raw_blocks > 0;
    st.error_metrics_available = false;
    st.status = KvLatticeStatus::Ok;
    if (stats != nullptr) {
        *stats = st;
    }
    return KvLatticeStatus::Ok;
}

// -----------------------------------------------------------------------------
// Adaptive rate
// -----------------------------------------------------------------------------

KvLatticeStatus kv_lattice_select_rate(const float * data, size_t n,
                                      const KvLatticeConfig & cfg,
                                      const uint8_t * ladder, size_t ladder_len,
                                      double max_rel_error,
                                      uint8_t & bits_out,
                                      KvLatticeStats * stats) {
    bits_out = 0;
    if (stats != nullptr) {
        *stats = KvLatticeStats();
        stats->status = KvLatticeStatus::InvalidArgument;
    }
    if (!kv_lattice_config_valid(cfg)) {
        if (stats != nullptr) {
            stats->status = KvLatticeStatus::ConfigInvalid;
        }
        return KvLatticeStatus::ConfigInvalid;
    }
    if (data == nullptr || n == 0 || ladder == nullptr || ladder_len == 0 ||
        !std::isfinite(max_rel_error) || max_rel_error < 0.0 || max_rel_error > 1.0) {
        return KvLatticeStatus::InvalidArgument;
    }
    std::vector<uint8_t> widths(ladder, ladder + ladder_len);
    std::sort(widths.begin(), widths.end());
    widths.erase(std::unique(widths.begin(), widths.end()), widths.end());

    std::vector<uint8_t> wire;
    for (uint8_t w : widths) {
        if (w < cfg.min_coord_bits || w > cfg.max_coord_bits) {
            continue;
        }
        KvLatticeConfig c = cfg;
        c.min_coord_bits = w;
        c.max_coord_bits = w;
        c.lossless_fallback = false;
        KvLatticeStats st;
        const KvLatticeStatus s = encode_impl(data, n, c, wire, &st);
        if (s != KvLatticeStatus::Ok) {
            continue;
        }
        if (st.rel_frobenius_error <= max_rel_error + 1e-12) {
            bits_out = w;
            if (stats != nullptr) {
                *stats = st;
            }
            return KvLatticeStatus::Ok;
        }
    }
    if (stats != nullptr) {
        stats->status = KvLatticeStatus::ErrorBudgetUnsatisfiable;
    }
    return KvLatticeStatus::ErrorBudgetUnsatisfiable;
}

// -----------------------------------------------------------------------------
// Receipts
// -----------------------------------------------------------------------------

KvLatticeReceipt kv_lattice_receipt(const std::vector<uint8_t> & wire,
                                    const KvLatticeStats & stats) {
    KvLatticeReceipt r;
    r.elements = stats.elements;
    r.blocks = stats.blocks;
    r.layer_id = stats.layer_id;
    r.min_bits_used = stats.min_bits_used;
    r.max_bits_used = stats.max_bits_used;
    r.lattice_blocks = stats.lattice_blocks;
    r.scalar_blocks = stats.scalar_blocks;
    r.raw_blocks = stats.raw_blocks;
    r.rotated = stats.rotated;
    r.wire_bytes = wire.size();
    r.bits_per_element = stats.bits_per_element;
    r.rel_frobenius_error = stats.rel_frobenius_error;
    sha256_bytes(wire.data(), wire.size(), r.digest);
    return r;
}

std::string kv_lattice_receipt_canonical(const KvLatticeReceipt & receipt) {
    char buf[512];
    std::snprintf(buf, sizeof(buf),
                  "KVLQ elements=%u|blocks=%u|layer=%u|bits=[%u,%u]|rotated=%d|"
                  "lattice=%u|scalar=%u|raw=%u|wire=%llu|bpe=%.9g|relfe=%.9g|sha256=%s",
                  receipt.elements, receipt.blocks, receipt.layer_id,
                  static_cast<unsigned>(receipt.min_bits_used),
                  static_cast<unsigned>(receipt.max_bits_used),
                  receipt.rotated ? 1 : 0, receipt.lattice_blocks,
                  receipt.scalar_blocks, receipt.raw_blocks,
                  static_cast<unsigned long long>(receipt.wire_bytes),
                  receipt.bits_per_element, receipt.rel_frobenius_error,
                  kv_lattice_digest_hex(receipt.digest).c_str());
    return std::string(buf);
}

} // namespace kvlattice
} // namespace cyber_llama
