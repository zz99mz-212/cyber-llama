// SPDX-License-Identifier: MIT
// Provenance-Declaration: cyber-llama fork addition (commit 128a487c7, module sptk_codec; rights MIT-llama-fork; base LICENSE MIT, NOTICE.cyber.md).
// Origin: workspace-inspired-concept.
// Clean-room: authored for cyber-llama from published algorithms, standard mathematics, public specifications and concept-level design notes; no third-party or sibling-repository code copied (NOTICE.cyber.md section 2).
// Provenance note: author declaration observed on disk; not an independent legal attestation.
// Clean-room deterministic SPTK / VW-LRC KV codec prototype (R245).
//
// CLASSICAL CPU numerical code only: no plasma physics, no quantum algorithm,
// no quantum speedup and no hardware claim is made.  The "Vlasov"/"plasma"
// vocabulary in the design note is a mathematical analogy (a normalized energy
// density over a mode lattice); here everything is linear algebra, statistics
// and bit packing.  All test fixtures are synthetic except the explicitly
// labelled read-only R214 KVEX capture.
//
// See include/cyber_llama/sptk_codec.hpp for the method summary and the exact
// wire format.

#include "cyber_llama/sptk_codec.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace cyber_llama {
namespace sptk {
namespace {

// -----------------------------------------------------------------------------
// Constants
// -----------------------------------------------------------------------------

constexpr double kPi = 3.14159265358979323846;
constexpr double kEps = 1e-12;

constexpr uint8_t kFlagTail      = 1u << 0;
constexpr uint8_t kFlagBase      = 1u << 1;
constexpr uint8_t kFlagEf        = 1u << 2;
constexpr uint8_t kFlagRle       = 1u << 3;
constexpr uint8_t kFlagTransform = 1u << 4;
constexpr uint8_t kFlagRaw       = 1u << 5;
constexpr uint8_t kFlagSearch    = 1u << 6;
constexpr uint8_t kKnownFlags    = kFlagTail | kFlagBase | kFlagEf | kFlagRle |
                                  kFlagTransform | kFlagRaw | kFlagSearch;

constexpr uint8_t kTagZero   = 0;
constexpr uint8_t kTagE8     = 1;
constexpr uint8_t kTagD4     = 2;
constexpr uint8_t kTagZ8     = 3;
constexpr uint8_t kTagScalar = 4;

constexpr uint8_t kRungMask = 0x0F; // bits nibble, tag in the high nibble

// DCT is O(rows^2): bounded on purpose.
constexpr uint32_t kMaxDctRows = 256;
constexpr uint32_t kMaxSpectralDim = 4096;

// -----------------------------------------------------------------------------
// Little-endian byte helpers
// -----------------------------------------------------------------------------

void put_u16(uint8_t * p, uint16_t v) {
    p[0] = static_cast<uint8_t>(v & 0xFFu);
    p[1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
}

void put_u32(uint8_t * p, uint32_t v) {
    for (int i = 0; i < 4; ++i) {
        p[i] = static_cast<uint8_t>((v >> (8 * i)) & 0xFFu);
    }
}

void put_u64(uint8_t * p, uint64_t v) {
    for (int i = 0; i < 8; ++i) {
        p[i] = static_cast<uint8_t>((v >> (8 * i)) & 0xFFu);
    }
}

uint16_t get_u16(const uint8_t * p) {
    return static_cast<uint16_t>(uint32_t(p[0]) | (uint32_t(p[1]) << 8));
}

uint32_t get_u32(const uint8_t * p) {
    return uint32_t(p[0]) | (uint32_t(p[1]) << 8) | (uint32_t(p[2]) << 16) |
           (uint32_t(p[3]) << 24);
}

uint64_t get_u64(const uint8_t * p) {
    uint64_t v = 0;
    for (int i = 7; i >= 0; --i) {
        v = (v << 8) | uint64_t(p[i]);
    }
    return v;
}

uint32_t float_bits(float f) {
    uint32_t x = 0;
    std::memcpy(&x, &f, sizeof(x));
    return x;
}

float bits_float(uint32_t x) {
    float f = 0.0f;
    std::memcpy(&f, &x, sizeof(f));
    return f;
}

// -----------------------------------------------------------------------------
// IEEE-754 binary16 conversion (deterministic, round-to-nearest-even)
// -----------------------------------------------------------------------------

uint16_t f32_to_f16_bits(float f) {
    const uint32_t x = float_bits(f);
    const uint32_t sign = (x >> 16) & 0x8000u;
    const uint32_t exp = (x >> 23) & 0xFFu;
    const uint32_t mant = x & 0x7FFFFFu;
    if (exp == 0xFFu) {
        return static_cast<uint16_t>(sign | 0x7C00u | (mant ? 0x200u : 0u));
    }
    const int e = static_cast<int>(exp) - 127 + 15;
    if (e >= 31) {
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    if (e <= 0) {
        if (e < -10) {
            return static_cast<uint16_t>(sign);
        }
        uint32_t m = mant | 0x800000u;
        const int shift = 14 - e;
        uint32_t out = m >> shift;
        const uint32_t rem = m & ((1u << shift) - 1u);
        const uint32_t halfway = 1u << (shift - 1);
        if (rem > halfway || (rem == halfway && (out & 1u))) {
            ++out;
        }
        return static_cast<uint16_t>(sign | out);
    }
    uint32_t m = mant >> 13;
    const uint32_t rem = mant & 0x1FFFu;
    uint32_t out = sign | (uint32_t(e) << 10) | m;
    if (rem > 0x1000u || (rem == 0x1000u && (m & 1u))) {
        ++out;
    }
    return static_cast<uint16_t>(out);
}

float f16_bits_to_f32(uint16_t h) {
    const uint32_t sign = (uint32_t(h) & 0x8000u) << 16;
    const uint32_t exp = (uint32_t(h) >> 10) & 0x1Fu;
    const uint32_t mant = uint32_t(h) & 0x3FFu;
    uint32_t x = 0;
    if (exp == 0) {
        if (mant == 0) {
            x = sign;
        } else {
            uint32_t m = mant;
            int p = 9;
            while (p > 0 && !(m & (1u << p))) {
                --p;
            }
            const uint32_t e2 = static_cast<uint32_t>(p - 24 + 127);
            x = sign | (e2 << 23) | ((m << (10 - p)) & 0x3FFu) << 13;
        }
    } else if (exp == 31) {
        x = sign | 0x7F800000u | (mant << 13);
    } else {
        x = sign | ((exp - 15 + 127) << 23) | (mant << 13);
    }
    return bits_float(x);
}

// True iff `v` survives the fp16 round trip as a finite, non-underflowed value.
bool f16_representable(double v, uint16_t & bits_out) {
    if (!std::isfinite(v)) {
        return false;
    }
    const float f = static_cast<float>(v);
    if (!std::isfinite(f)) {
        return false;
    }
    const uint16_t bits = f32_to_f16_bits(f);
    const float back = f16_bits_to_f32(bits);
    if (!std::isfinite(back)) {
        return false;
    }
    if (f != 0.0f && back == 0.0f) {
        return false; // underflow
    }
    bits_out = bits;
    return true;
}

// Finite-only variant: underflow to zero is allowed (the reconstruction error
// is measured and charged to the certificate).  Overflow is always rejected.
bool f16_finite(double v, uint16_t & bits_out) {
    if (!std::isfinite(v)) {
        return false;
    }
    const float f = static_cast<float>(v);
    if (!std::isfinite(f)) {
        return false;
    }
    const uint16_t bits = f32_to_f16_bits(f);
    if (!std::isfinite(f16_bits_to_f32(bits))) {
        return false;
    }
    bits_out = bits;
    return true;
}

// -----------------------------------------------------------------------------
// SHA-256 (FIPS 180-4, clean-room)
// -----------------------------------------------------------------------------

uint32_t rotr32(uint32_t x, int n) {
    return (x >> n) | (x << (32 - n));
}

void sha256_compress(uint32_t st[8], const uint8_t block[64]) {
    static const uint32_t k[64] = {
        0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu,
        0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u, 0xd807aa98u, 0x12835b01u,
        0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u,
        0xc19bf174u, 0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu,
        0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau, 0x983e5152u,
        0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u,
        0x06ca6351u, 0x14292967u, 0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu,
        0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
        0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u,
        0xd6990624u, 0xf40e3585u, 0x106aa070u, 0x19a4c116u, 0x1e376c08u,
        0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu,
        0x682e6ff3u, 0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
        0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u};
    uint32_t w[64];
    for (int i = 0; i < 16; ++i) {
        w[i] = (uint32_t(block[4 * i]) << 24) | (uint32_t(block[4 * i + 1]) << 16) |
               (uint32_t(block[4 * i + 2]) << 8) | uint32_t(block[4 * i + 3]);
    }
    for (int i = 16; i < 64; ++i) {
        const uint32_t s0 = rotr32(w[i - 15], 7) ^ rotr32(w[i - 15], 18) ^ (w[i - 15] >> 3);
        const uint32_t s1 = rotr32(w[i - 2], 17) ^ rotr32(w[i - 2], 19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint32_t a = st[0], b = st[1], c = st[2], d = st[3];
    uint32_t e = st[4], f = st[5], g = st[6], h = st[7];
    for (int i = 0; i < 64; ++i) {
        const uint32_t s1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
        const uint32_t ch = (e & f) ^ (~e & g);
        const uint32_t t1 = h + s1 + ch + k[i] + w[i];
        const uint32_t s0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
        const uint32_t mj = (a & b) ^ (a & c) ^ (b & c);
        const uint32_t t2 = s0 + mj;
        h = g;
        g = f;
        f = e;
        e = d + t1;
        d = c;
        c = b;
        b = a;
        a = t1 + t2;
    }
    st[0] += a;
    st[1] += b;
    st[2] += c;
    st[3] += d;
    st[4] += e;
    st[5] += f;
    st[6] += g;
    st[7] += h;
}

void sha256_bytes(const uint8_t * data, size_t len, uint8_t out[32]) {
    uint32_t st[8] = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
                     0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};
    size_t i = 0;
    for (; i + 64 <= len; i += 64) {
        sha256_compress(st, data + i);
    }
    const size_t rem = len - i;
    uint8_t tail[128] = {};
    if (rem > 0) {
        std::memcpy(tail, data + i, rem);
    }
    tail[rem] = 0x80u;
    const size_t blocks = (rem + 1 + 8 <= 64) ? 1 : 2;
    const uint64_t bits = uint64_t(len) * 8u;
    for (int b = 0; b < 8; ++b) {
        tail[blocks * 64 - 1 - b] = static_cast<uint8_t>((bits >> (8 * b)) & 0xFFu);
    }
    for (size_t j = 0; j < blocks; ++j) {
        sha256_compress(st, tail + 64 * j);
    }
    for (int j = 0; j < 8; ++j) {
        out[4 * j + 0] = static_cast<uint8_t>((st[j] >> 24) & 0xFFu);
        out[4 * j + 1] = static_cast<uint8_t>((st[j] >> 16) & 0xFFu);
        out[4 * j + 2] = static_cast<uint8_t>((st[j] >> 8) & 0xFFu);
        out[4 * j + 3] = static_cast<uint8_t>(st[j] & 0xFFu);
    }
}

// Streaming SHA-256 over one or more spans.
struct ShaStream {
    uint32_t st[8] = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
                      0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};
    uint8_t buf[64] = {};
    size_t used = 0;
    uint64_t total = 0;

    void push(const uint8_t * d, size_t n) {
        total += n;
        while (n > 0) {
            const size_t take = std::min(n, 64 - used);
            std::memcpy(buf + used, d, take);
            used += take;
            d += take;
            n -= take;
            if (used == 64) {
                sha256_compress(st, buf);
                used = 0;
            }
        }
    }

    void finish(uint8_t out[32]) {
        const uint64_t bits = total * 8u;
        uint8_t pad[128] = {};
        const size_t padlen = (used + 1 + 8 <= 64) ? (64 - used) : (128 - used);
        pad[0] = 0x80u;
        for (int i = 0; i < 8; ++i) {
            pad[padlen - 1 - i] = static_cast<uint8_t>((bits >> (8 * i)) & 0xFFu);
        }
        push(pad, padlen);
        for (int j = 0; j < 8; ++j) {
            out[4 * j + 0] = static_cast<uint8_t>((st[j] >> 24) & 0xFFu);
            out[4 * j + 1] = static_cast<uint8_t>((st[j] >> 16) & 0xFFu);
            out[4 * j + 2] = static_cast<uint8_t>((st[j] >> 8) & 0xFFu);
            out[4 * j + 3] = static_cast<uint8_t>(st[j] & 0xFFu);
        }
    }
};

uint64_t fnv1a64(const uint8_t * data, size_t len) {
    uint64_t h = 0xCBF29CE484222325ull;
    for (size_t i = 0; i < len; ++i) {
        h ^= uint64_t(data[i]);
        h *= 0x100000001B3ull;
    }
    return h;
}

std::string hex32(const uint8_t digest[32]) {
    static const char * kHex = "0123456789abcdef";
    std::string s(64, '0');
    for (int i = 0; i < 32; ++i) {
        s[2 * i] = kHex[(digest[i] >> 4) & 0xFu];
        s[2 * i + 1] = kHex[digest[i] & 0xFu];
    }
    return s;
}

// -----------------------------------------------------------------------------
// Basic statistics
// -----------------------------------------------------------------------------

double median_inplace(std::vector<double> & v) {
    if (v.empty()) {
        return 0.0;
    }
    const size_t mid = v.size() / 2;
    std::nth_element(v.begin(), v.begin() + static_cast<long>(mid), v.end());
    double m = v[mid];
    if ((v.size() & 1u) == 0) {
        std::nth_element(v.begin(), v.begin() + static_cast<long>(mid - 1), v.begin() + static_cast<long>(mid));
        m = 0.5 * (m + v[mid - 1]);
    }
    return m;
}

// Median absolute deviation about the median.
double mad_scale(const std::vector<double> & abs_values) {
    if (abs_values.empty()) {
        return 0.0;
    }
    std::vector<double> tmp = abs_values;
    return median_inplace(tmp);
}

// Excess kurtosis over the values whose `exclude_mask` entry is zero.
double excess_kurtosis(const std::vector<double> & values,
                       const uint8_t * exclude_mask) {
    double n = 0.0, mean = 0.0;
    for (size_t i = 0; i < values.size(); ++i) {
        if (exclude_mask && exclude_mask[i]) {
            continue;
        }
        mean += values[i];
        n += 1.0;
    }
    if (n < 2.0) {
        return 0.0;
    }
    mean /= n;
    double m2 = 0.0, m4 = 0.0;
    for (size_t i = 0; i < values.size(); ++i) {
        if (exclude_mask && exclude_mask[i]) {
            continue;
        }
        const double d = values[i] - mean;
        const double d2 = d * d;
        m2 += d2;
        m4 += d2 * d2;
    }
    m2 /= n;
    m4 /= n;
    if (!(m2 > 0.0)) {
        return 0.0;
    }
    return m4 / (m2 * m2) - 3.0;
}

bool is_power_of_two(uint32_t v) {
    return v != 0 && (v & (v - 1)) == 0;
}

// -----------------------------------------------------------------------------
// Orthogonal transforms (double precision, normalized)
// -----------------------------------------------------------------------------

void fwht_inplace(double * v, uint32_t n) {
    for (uint32_t h = 1; h < n; h <<= 1) {
        for (uint32_t i = 0; i < n; i += (h << 1)) {
            for (uint32_t j = i; j < i + h; ++j) {
                const double a = v[j];
                const double b = v[j + h];
                v[j] = a + b;
                v[j + h] = a - b;
            }
        }
    }
    const double norm = 1.0 / std::sqrt(static_cast<double>(n));
    for (uint32_t i = 0; i < n; ++i) {
        v[i] *= norm;
    }
}

void dct2_inplace(double * v, uint32_t n) {
    std::vector<double> out(n, 0.0);
    for (uint32_t k = 0; k < n; ++k) {
        double acc = 0.0;
        for (uint32_t i = 0; i < n; ++i) {
            acc += v[i] * std::cos(kPi * (2.0 * i + 1.0) * k / (2.0 * n));
        }
        const double alpha = (k == 0) ? std::sqrt(1.0 / n) : std::sqrt(2.0 / n);
        out[k] = alpha * acc;
    }
    std::copy(out.begin(), out.end(), v);
}

void dct3_inplace(double * v, uint32_t n) {
    std::vector<double> out(n, 0.0);
    for (uint32_t i = 0; i < n; ++i) {
        double acc = 0.0;
        for (uint32_t k = 0; k < n; ++k) {
            const double alpha = (k == 0) ? std::sqrt(1.0 / n) : std::sqrt(2.0 / n);
            acc += alpha * v[k] * std::cos(kPi * (2.0 * i + 1.0) * k / (2.0 * n));
        }
        out[i] = acc;
    }
    std::copy(out.begin(), out.end(), v);
}

void transform_forward_d(const float * in, uint32_t rows, uint32_t cols,
                         SptkTransform t, std::vector<double> & out) {
    out.resize(size_t(rows) * cols);
    for (size_t i = 0; i < out.size(); ++i) {
        out[i] = double(in[i]);
    }
    if (t == SptkTransform::Identity) {
        return;
    }
    // Hadamard along rows (channel axis).
    for (uint32_t i = 0; i < rows; ++i) {
        fwht_inplace(out.data() + size_t(i) * cols, cols);
    }
    if (t == SptkTransform::Hadamard2D) {
        std::vector<double> col(rows);
        for (uint32_t j = 0; j < cols; ++j) {
            for (uint32_t i = 0; i < rows; ++i) {
                col[i] = out[size_t(i) * cols + j];
            }
            fwht_inplace(col.data(), rows);
            for (uint32_t i = 0; i < rows; ++i) {
                out[size_t(i) * cols + j] = col[i];
            }
        }
    } else { // DctTokenHadamard
        std::vector<double> col(rows);
        for (uint32_t j = 0; j < cols; ++j) {
            for (uint32_t i = 0; i < rows; ++i) {
                col[i] = out[size_t(i) * cols + j];
            }
            dct2_inplace(col.data(), rows);
            for (uint32_t i = 0; i < rows; ++i) {
                out[size_t(i) * cols + j] = col[i];
            }
        }
    }
}

void transform_inverse_d(const std::vector<double> & in, uint32_t rows,
                         uint32_t cols, SptkTransform t,
                         std::vector<double> & out) {
    out = in;
    if (t == SptkTransform::Identity) {
        return;
    }
    if (t == SptkTransform::Hadamard2D) {
        std::vector<double> col(rows);
        for (uint32_t j = 0; j < cols; ++j) {
            for (uint32_t i = 0; i < rows; ++i) {
                col[i] = out[size_t(i) * cols + j];
            }
            fwht_inplace(col.data(), rows);
            for (uint32_t i = 0; i < rows; ++i) {
                out[size_t(i) * cols + j] = col[i];
            }
        }
        for (uint32_t i = 0; i < rows; ++i) {
            fwht_inplace(out.data() + size_t(i) * cols, cols);
        }
    } else { // DctTokenHadamard
        std::vector<double> col(rows);
        for (uint32_t j = 0; j < cols; ++j) {
            for (uint32_t i = 0; i < rows; ++i) {
                col[i] = out[size_t(i) * cols + j];
            }
            dct3_inplace(col.data(), rows);
            for (uint32_t i = 0; i < rows; ++i) {
                out[size_t(i) * cols + j] = col[i];
            }
        }
        for (uint32_t i = 0; i < rows; ++i) {
            fwht_inplace(out.data() + size_t(i) * cols, cols);
        }
    }
}

bool transform_supported(uint32_t rows, uint32_t cols, SptkTransform t) {
    if (rows == 0 || cols == 0 || rows > kMaxSpectralDim || cols > kMaxSpectralDim) {
        return false;
    }
    if (!is_power_of_two(rows) || !is_power_of_two(cols)) {
        return false;
    }
    if (t == SptkTransform::DctTokenHadamard && rows > kMaxDctRows) {
        return false;
    }
    return true;
}

// -----------------------------------------------------------------------------
// Low-rank base: deterministic subspace iteration with MGS
// -----------------------------------------------------------------------------

void mgs_orthonormalize(std::vector<double> & m, uint32_t rows, uint32_t cols) {
    for (uint32_t j = 0; j < cols; ++j) {
        for (int pass = 0; pass < 2; ++pass) {
            for (uint32_t k = 0; k < j; ++k) {
                double dot = 0.0;
                for (uint32_t i = 0; i < rows; ++i) {
                    dot += m[size_t(i) * cols + j] * m[size_t(i) * cols + k];
                }
                for (uint32_t i = 0; i < rows; ++i) {
                    m[size_t(i) * cols + j] -= dot * m[size_t(i) * cols + k];
                }
            }
        }
        double norm = 0.0;
        for (uint32_t i = 0; i < rows; ++i) {
            const double x = m[size_t(i) * cols + j];
            norm += x * x;
        }
        norm = std::sqrt(norm);
        if (norm > 1e-12) {
            for (uint32_t i = 0; i < rows; ++i) {
                m[size_t(i) * cols + j] /= norm;
            }
        } else {
            // Deterministic completion with a standard basis vector.
            for (uint32_t i = 0; i < rows; ++i) {
                m[size_t(i) * cols + j] = (i == (j % rows)) ? 1.0 : 0.0;
            }
            for (uint32_t k = 0; k < j; ++k) {
                double dot = 0.0;
                for (uint32_t i = 0; i < rows; ++i) {
                    dot += m[size_t(i) * cols + j] * m[size_t(i) * cols + k];
                }
                for (uint32_t i = 0; i < rows; ++i) {
                    m[size_t(i) * cols + j] -= dot * m[size_t(i) * cols + k];
                }
            }
            double nn = 0.0;
            for (uint32_t i = 0; i < rows; ++i) {
                nn += m[size_t(i) * cols + j] * m[size_t(i) * cols + j];
            }
            nn = std::sqrt(nn);
            if (nn > 1e-12) {
                for (uint32_t i = 0; i < rows; ++i) {
                    m[size_t(i) * cols + j] /= nn;
                }
            }
        }
        // Deterministic sign: first non-negligible entry positive.
        for (uint32_t i = 0; i < rows; ++i) {
            const double x = m[size_t(i) * cols + j];
            if (std::fabs(x) > 1e-12) {
                if (x < 0.0) {
                    for (uint32_t q = 0; q < rows; ++q) {
                        m[size_t(q) * cols + j] = -m[size_t(q) * cols + j];
                    }
                }
                break;
            }
        }
    }
}

void matmul_a_v(const std::vector<double> & a, uint32_t rows, uint32_t cols,
                const std::vector<double> & v, uint32_t r,
                std::vector<double> & out) {
    out.assign(size_t(rows) * r, 0.0);
    for (uint32_t i = 0; i < rows; ++i) {
        for (uint32_t j = 0; j < cols; ++j) {
            const double x = a[size_t(i) * cols + j];
            if (x == 0.0) {
                continue;
            }
            for (uint32_t q = 0; q < r; ++q) {
                out[size_t(i) * r + q] += x * v[size_t(j) * r + q];
            }
        }
    }
}

void matmul_at_v(const std::vector<double> & a, uint32_t rows, uint32_t cols,
                 const std::vector<double> & u, uint32_t r,
                 std::vector<double> & out) {
    out.assign(size_t(cols) * r, 0.0);
    for (uint32_t i = 0; i < rows; ++i) {
        for (uint32_t j = 0; j < cols; ++j) {
            const double x = a[size_t(i) * cols + j];
            if (x == 0.0) {
                continue;
            }
            for (uint32_t q = 0; q < r; ++q) {
                out[size_t(j) * r + q] += x * u[size_t(i) * r + q];
            }
        }
    }
}

// Returns the actual rank (0 when the block is numerically zero).
uint32_t pca_lowrank(const std::vector<double> & a, uint32_t rows,
                     uint32_t cols, uint32_t rank,
                     std::vector<double> & u_out,
                     std::vector<double> & c_out,
                     std::vector<double> & v_out) {
    uint32_t r = std::min(std::min(rank, rows), cols);
    r = std::min(r, kSptkMaxBaseRank);
    if (r == 0) {
        return 0;
    }
    double total = 0.0;
    for (double x : a) {
        total += x * x;
    }
    if (!(total > 0.0)) {
        return 0;
    }
    // Deterministic init: the r largest-norm columns.
    std::vector<std::pair<double, uint32_t>> col_norm(cols);
    for (uint32_t j = 0; j < cols; ++j) {
        double s = 0.0;
        for (uint32_t i = 0; i < rows; ++i) {
            const double x = a[size_t(i) * cols + j];
            s += x * x;
        }
        col_norm[j] = {-s, j}; // ascending by -norm = descending norm
    }
    std::sort(col_norm.begin(), col_norm.end());
    std::vector<double> v(size_t(cols) * r, 0.0);
    for (uint32_t q = 0; q < r; ++q) {
        v[size_t(col_norm[q].second) * r + q] = 1.0;
    }
    std::vector<double> u;
    for (int iter = 0; iter < 16; ++iter) {
        matmul_a_v(a, rows, cols, v, r, u);
        mgs_orthonormalize(u, rows, r);
        matmul_at_v(a, rows, cols, u, r, v);
        mgs_orthonormalize(v, cols, r);
    }
    matmul_a_v(a, rows, cols, v, r, u);
    mgs_orthonormalize(u, rows, r);
    // C = U^T A V  (r x r)
    std::vector<double> av;
    matmul_a_v(a, rows, cols, v, r, av);
    std::vector<double> c(size_t(r) * r, 0.0);
    for (uint32_t i = 0; i < rows; ++i) {
        for (uint32_t q = 0; q < r; ++q) {
            const double x = u[size_t(i) * r + q];
            if (x == 0.0) {
                continue;
            }
            for (uint32_t p = 0; p < r; ++p) {
                c[size_t(q) * r + p] += x * av[size_t(i) * r + p];
            }
        }
    }
    u_out = std::move(u);
    v_out = std::move(v);
    c_out = std::move(c);
    return r;
}

void reconstruct_base(const std::vector<double> & u, const std::vector<double> & c,
                      const std::vector<double> & v, uint32_t rows, uint32_t cols,
                      uint32_t r, std::vector<double> & out) {
    out.assign(size_t(rows) * cols, 0.0);
    if (r == 0) {
        return;
    }
    std::vector<double> uc(size_t(rows) * r, 0.0); // U * C
    for (uint32_t i = 0; i < rows; ++i) {
        for (uint32_t q = 0; q < r; ++q) {
            const double x = u[size_t(i) * r + q];
            if (x == 0.0) {
                continue;
            }
            for (uint32_t p = 0; p < r; ++p) {
                uc[size_t(i) * r + p] += x * c[size_t(q) * r + p];
            }
        }
    }
    for (uint32_t i = 0; i < rows; ++i) {
        for (uint32_t j = 0; j < cols; ++j) {
            double s = 0.0;
            for (uint32_t p = 0; p < r; ++p) {
                s += uc[size_t(i) * r + p] * v[size_t(j) * r + p];
            }
            out[size_t(i) * cols + j] = s;
        }
    }
}

// -----------------------------------------------------------------------------
// Bit packing
// -----------------------------------------------------------------------------

struct BitWriter {
    std::vector<uint8_t> bytes;
    uint64_t bits = 0;

    void put(uint32_t value, unsigned nbits) {
        for (unsigned i = 0; i < nbits; ++i) {
            if ((bits & 7u) == 0u) {
                bytes.push_back(0);
            }
            if ((value >> i) & 1u) {
                bytes.back() |= static_cast<uint8_t>(1u << (bits & 7u));
            }
            ++bits;
        }
    }
};

struct BitReader {
    const uint8_t * data = nullptr;
    size_t len = 0;
    uint64_t bit = 0;
    bool ok = true;

    uint32_t get(unsigned nbits) {
        uint32_t v = 0;
        for (unsigned i = 0; i < nbits; ++i) {
            if (bit >= uint64_t(len) * 8u) {
                ok = false;
                return 0;
            }
            const uint8_t b = data[bit >> 3];
            if ((b >> (bit & 7u)) & 1u) {
                v |= (1u << i);
            }
            ++bit;
        }
        return v;
    }

    bool padding_zero() {
        while ((bit & 7u) != 0u) {
            if (bit >= uint64_t(len) * 8u) {
                return true;
            }
            if ((data[bit >> 3] >> (bit & 7u)) & 1u) {
                return false;
            }
            ++bit;
        }
        return true;
    }
};

int64_t sign_extend(uint32_t v, unsigned nbits) {
    if (nbits == 0) {
        return 0;
    }
    const uint32_t sign = 1u << (nbits - 1);
    if (v & sign) {
        return int64_t(v) - (int64_t(1) << nbits);
    }
    return int64_t(v);
}

// -----------------------------------------------------------------------------
// Varint / byte RLE
// -----------------------------------------------------------------------------

void put_varint(std::vector<uint8_t> & out, uint32_t v) {
    while (v >= 0x80u) {
        out.push_back(static_cast<uint8_t>(v | 0x80u));
        v >>= 7;
    }
    out.push_back(static_cast<uint8_t>(v));
}

bool get_varint(const uint8_t *& p, const uint8_t * end, uint32_t & v) {
    uint32_t out = 0;
    int shift = 0;
    for (int i = 0; i < 5; ++i) {
        if (p >= end) {
            return false;
        }
        const uint8_t b = *p++;
        out |= uint32_t(b & 0x7Fu) << shift;
        if ((b & 0x80u) == 0) {
            if (i > 0 && b == 0) {
                return false; // overlong
            }
            v = out;
            return true;
        }
        shift += 7;
    }
    return false;
}

void rle_pack(const std::vector<uint8_t> & in, std::vector<uint8_t> & out) {
    out.clear();
    uint8_t size[4];
    put_u32(size, static_cast<uint32_t>(in.size()));
    out.insert(out.end(), size, size + 4);
    size_t i = 0;
    while (i < in.size()) {
        size_t run = 1;
        while (run < 65535 && i + run < in.size() && in[i + run] == in[i]) {
            ++run;
        }
        out.push_back(static_cast<uint8_t>(run & 0xFFu));
        out.push_back(static_cast<uint8_t>((run >> 8) & 0xFFu));
        out.push_back(in[i]);
        i += run;
    }
}

bool rle_unpack(const uint8_t * p, size_t len, size_t expected,
                std::vector<uint8_t> & out) {
    if (len < 4) {
        return false;
    }
    if (get_u32(p) != expected) {
        return false;
    }
    out.clear();
    out.reserve(expected);
    size_t off = 4;
    while (off < len) {
        if (off + 3 > len) {
            return false;
        }
        const uint16_t run = static_cast<uint16_t>(uint32_t(p[off]) | (uint32_t(p[off + 1]) << 8));
        const uint8_t value = p[off + 2];
        off += 3;
        if (run == 0 || out.size() + run > expected) {
            return false;
        }
        out.insert(out.end(), run, value);
    }
    return out.size() == expected;
}

// -----------------------------------------------------------------------------
// Lattice nearest-point (Conway-Sloane constructions)
// -----------------------------------------------------------------------------

void fix_parity(int64_t * n, const double * target, uint32_t dim) {
    int64_t sum = 0;
    for (uint32_t i = 0; i < dim; ++i) {
        sum += n[i];
    }
    if ((sum & 1) == 0) {
        return;
    }
    uint32_t best = 0;
    double best_err = -1.0;
    for (uint32_t i = 0; i < dim; ++i) {
        const double err = std::fabs(target[i] - double(n[i]));
        if (err > best_err) {
            best_err = err;
            best = i;
        }
    }
    n[best] += (target[best] >= double(n[best])) ? 1 : -1;
}

void d8_nearest(const double in[8], int64_t n[8]) {
    for (uint32_t i = 0; i < 8; ++i) {
        n[i] = static_cast<int64_t>(std::llround(in[i]));
    }
    fix_parity(n, in, 8);
}

void e8_nearest(const double in[8], int64_t n[8], int & coset) {
    int64_t a[8];
    d8_nearest(in, a);
    double target[8];
    int64_t b[8];
    for (uint32_t i = 0; i < 8; ++i) {
        target[i] = in[i] - 0.5;
        b[i] = static_cast<int64_t>(std::llround(target[i]));
    }
    fix_parity(b, target, 8);
    double da = 0.0;
    double db = 0.0;
    for (uint32_t i = 0; i < 8; ++i) {
        const double ea = in[i] - double(a[i]);
        const double eb = in[i] - (double(b[i]) + 0.5);
        da += ea * ea;
        db += eb * eb;
    }
    if (db < da) {
        for (uint32_t i = 0; i < 8; ++i) {
            n[i] = b[i];
        }
        coset = 1;
    } else {
        for (uint32_t i = 0; i < 8; ++i) {
            n[i] = a[i];
        }
        coset = 0;
    }
}

void d4_nearest(const double in[4], int64_t n[4]) {
    for (uint32_t i = 0; i < 4; ++i) {
        n[i] = static_cast<int64_t>(std::llround(in[i]));
    }
    fix_parity(n, in, 4);
}

// -----------------------------------------------------------------------------
// Header
// -----------------------------------------------------------------------------

struct Header {
    uint8_t codec = 0;
    uint8_t flags = 0;
    uint8_t lattice = 0;
    uint8_t transform = 0;
    uint32_t rows = 0;
    uint32_t cols = 0;
    uint32_t elements = 0;
    uint32_t base_rank = 0;
    uint32_t tail_count = 0;
    uint32_t group_size = 0;
    uint32_t num_groups = 0;
    uint32_t avg_bits_q8 = 0;
    uint32_t layer_id = 0;
    uint16_t ef_gain_q16 = 0;
    uint64_t payload_bytes = 0;
    uint64_t raw_bytes = 0;
};

void build_header(uint8_t h[kSptkHeaderBytes], const Header & hd,
                  const uint8_t raw_sha[32], const uint8_t * payload,
                  size_t payload_len) {
    std::memset(h, 0, kSptkHeaderBytes);
    std::memcpy(h, kSptkMagic, 4);
    put_u16(h + 4, kSptkVersion);
    h[6] = hd.codec;
    h[7] = hd.flags;
    put_u32(h + 8, hd.rows);
    put_u32(h + 12, hd.cols);
    put_u32(h + 16, hd.elements);
    put_u32(h + 20, hd.base_rank);
    put_u32(h + 24, hd.tail_count);
    put_u32(h + 28, hd.group_size);
    put_u32(h + 32, hd.num_groups);
    put_u32(h + 36, hd.avg_bits_q8);
    h[40] = hd.lattice;
    h[41] = hd.transform;
    put_u16(h + 42, 0);
    put_u16(h + 44, hd.ef_gain_q16);
    put_u16(h + 46, 0);
    put_u64(h + 48, hd.payload_bytes);
    put_u64(h + 56, hd.raw_bytes);
    std::memcpy(h + 72, raw_sha, 32);
    put_u32(h + 136, hd.layer_id);
    put_u16(h + 140, static_cast<uint16_t>(kSptkHeaderBytes));
    put_u16(h + 142, 0);
    // Checksum excludes both digest fields: header[0..64) || header[136..144)
    // || payload.
    uint64_t chk = 0xCBF29CE484222325ull;
    auto feed = [&chk](const uint8_t * d, size_t n) {
        for (size_t i = 0; i < n; ++i) {
            chk ^= uint64_t(d[i]);
            chk *= 0x100000001B3ull;
        }
    };
    feed(h, 64);
    feed(h + 136, 8);
    feed(payload, payload_len);
    put_u64(h + 64, chk);
    // Wire SHA over the header with its own field zeroed, then the payload.
    ShaStream stream;
    stream.push(h, kSptkHeaderBytes);
    stream.push(payload, payload_len);
    uint8_t digest[32];
    stream.finish(digest);
    std::memcpy(h + 104, digest, 32);
}

SptkStatus parse_header(const uint8_t * wire, size_t wire_len, Header & hd,
                        uint8_t raw_sha[32]) {
    if (wire == nullptr) {
        return SptkStatus::InvalidArgument;
    }
    if (wire_len < kSptkHeaderBytes) {
        return SptkStatus::TruncatedWire;
    }
    if (std::memcmp(wire, kSptkMagic, 4) != 0) {
        return SptkStatus::BadMagic;
    }
    if (get_u16(wire + 4) != kSptkVersion) {
        return SptkStatus::UnsupportedVersion;
    }
    hd.codec = wire[6];
    hd.flags = wire[7];
    if (hd.codec > kSptkCodecRaw) {
        return SptkStatus::UnsupportedCodec;
    }
    if ((hd.flags & ~kKnownFlags) != 0) {
        return SptkStatus::MalformedHeader;
    }
    if (get_u16(wire + 140) != kSptkHeaderBytes) {
        return SptkStatus::MalformedHeader;
    }
    if (get_u16(wire + 42) != 0 || get_u16(wire + 142) != 0 ||
        get_u16(wire + 46) != 0) {
        return SptkStatus::MalformedHeader;
    }
    hd.rows = get_u32(wire + 8);
    hd.cols = get_u32(wire + 12);
    hd.elements = get_u32(wire + 16);
    hd.base_rank = get_u32(wire + 20);
    hd.tail_count = get_u32(wire + 24);
    hd.group_size = get_u32(wire + 28);
    hd.num_groups = get_u32(wire + 32);
    hd.avg_bits_q8 = get_u32(wire + 36);
    hd.lattice = wire[40];
    hd.transform = wire[41];
    hd.ef_gain_q16 = get_u16(wire + 44);
    hd.payload_bytes = get_u64(wire + 48);
    hd.raw_bytes = get_u64(wire + 56);
    hd.layer_id = get_u32(wire + 136);

    if (hd.rows == 0 || hd.cols == 0 || hd.rows > kSptkMaxRows ||
        hd.cols > kSptkMaxCols) {
        return SptkStatus::MalformedHeader;
    }
    const uint64_t elems = uint64_t(hd.rows) * hd.cols;
    if (elems > kSptkMaxElements) {
        return SptkStatus::SizeOverflow;
    }
    if (hd.elements != elems) {
        return SptkStatus::MalformedHeader;
    }
    if (hd.raw_bytes != elems * 4u) {
        return SptkStatus::MalformedHeader;
    }
    if (hd.payload_bytes > wire_len - kSptkHeaderBytes) {
        return SptkStatus::TruncatedWire;
    }
    if (hd.payload_bytes < wire_len - kSptkHeaderBytes) {
        return SptkStatus::TrailingBytes;
    }
    if (hd.payload_bytes > kSptkMaxPayloadBytes) {
        return SptkStatus::SizeOverflow;
    }
    if (hd.transform > 2 || hd.lattice > 3) {
        return SptkStatus::MalformedHeader;
    }
    if (hd.ef_gain_q16 == 0) {
        return SptkStatus::MalformedHeader;
    }
    if (hd.codec == kSptkCodecRaw) {
        if (hd.base_rank != 0 || hd.tail_count != 0 || hd.num_groups != 0 ||
            hd.group_size != 0 || hd.avg_bits_q8 != 0) {
            return SptkStatus::MalformedHeader;
        }
        if (hd.payload_bytes != elems * 4u) {
            return SptkStatus::MalformedHeader;
        }
    } else {
        if (hd.group_size == 0 || hd.group_size > kSptkMaxGroupSize ||
            (hd.group_size % sptk_lattice_dim(SptkLattice(hd.lattice))) != 0) {
            return SptkStatus::MalformedHeader;
        }
        const uint64_t groups =
            (elems + hd.group_size - 1) / hd.group_size;
        if (hd.num_groups != groups) {
            return SptkStatus::MalformedHeader;
        }
        if (hd.base_rank > std::min(std::min(hd.rows, hd.cols), kSptkMaxBaseRank)) {
            return SptkStatus::MalformedHeader;
        }
        if (hd.tail_count > hd.elements) {
            return SptkStatus::MalformedHeader;
        }
        if (hd.avg_bits_q8 > 8u * kSptkMaxCoordBits + 8u) {
            return SptkStatus::MalformedHeader;
        }
    }
    std::memcpy(raw_sha, wire + 72, 32);
    // Checksum.
    uint64_t chk = 0xCBF29CE484222325ull;
    auto feed = [&chk](const uint8_t * d, size_t n) {
        for (size_t i = 0; i < n; ++i) {
            chk ^= uint64_t(d[i]);
            chk *= 0x100000001B3ull;
        }
    };
    feed(wire, 64);
    feed(wire + 136, 8);
    feed(wire + kSptkHeaderBytes, wire_len - kSptkHeaderBytes);
    if (chk != get_u64(wire + 64)) {
        return SptkStatus::ChecksumMismatch;
    }
    // Wire SHA over the header with its own field zeroed, then the payload.
    uint8_t tmp[kSptkHeaderBytes];
    std::memcpy(tmp, wire, kSptkHeaderBytes);
    std::memset(tmp + 104, 0, 32);
    ShaStream stream;
    stream.push(tmp, kSptkHeaderBytes);
    stream.push(wire + kSptkHeaderBytes, wire_len - kSptkHeaderBytes);
    uint8_t digest[32];
    stream.finish(digest);
    if (std::memcmp(digest, wire + 104, 32) != 0) {
        return SptkStatus::DigestMismatch;
    }
    return SptkStatus::Ok;
}

// -----------------------------------------------------------------------------
// Phase-space energy density
// -----------------------------------------------------------------------------

SptkStatus phase_space_impl(const std::vector<double> & coeffs, uint32_t rows,
                            uint32_t cols, const SptkPhaseSpaceParams & params,
                            SptkPhaseSpaceDiagnostics * out,
                            uint8_t * tail_mask) {
    if (out == nullptr || rows == 0 || cols == 0) {
        return SptkStatus::InvalidArgument;
    }
    *out = SptkPhaseSpaceDiagnostics{};
    const size_t n = size_t(rows) * cols;
    for (double x : coeffs) {
        if (!std::isfinite(x)) {
            return SptkStatus::NonFiniteInput;
        }
    }
    double total = 0.0;
    for (double x : coeffs) {
        total += x * x;
    }
    if (!(total > 0.0) || !std::isfinite(total)) {
        out->available = false;
        out->nodata_reason = "phase-space-degenerate";
        return SptkStatus::Ok;
    }
    std::vector<double> rho(n, 0.0);
    for (size_t i = 0; i < n; ++i) {
        rho[i] = (coeffs[i] * coeffs[i]) / total;
    }
    std::vector<double> g(rows, 0.0); // token marginal
    std::vector<double> f(cols, 0.0); // channel marginal
    for (uint32_t k = 0; k < rows; ++k) {
        for (uint32_t j = 0; j < cols; ++j) {
            const double p = rho[size_t(k) * cols + j];
            g[k] += p;
            f[j] += p;
        }
    }
    double kt2 = 0.0, kt0 = 0.0, kd2 = 0.0, kd0 = 0.0;
    for (uint32_t k = 0; k < rows; ++k) {
        kt2 += double(k) * double(k) * g[k];
        kt0 += g[k];
    }
    for (uint32_t j = 0; j < cols; ++j) {
        kd2 += double(j) * double(j) * f[j];
        kd0 += f[j];
    }
    const double kappa_t = (kt0 > 0.0) ? std::sqrt(kt2 / kt0) : 0.0;
    const double kappa_d = (kd0 > 0.0) ? std::sqrt(kd2 / kd0) : 0.0;
    double pr = 0.0, ent = 0.0;
    for (double p : rho) {
        pr += p * p;
        if (p > 0.0) {
            ent -= p * std::log2(p);
        }
    }
    pr = (pr > 0.0) ? 1.0 / pr : 0.0;
    if (kappa_t < 1e-6 || kappa_d < 1e-6) {
        out->available = false;
        out->nodata_reason = "phase-space-degenerate";
        out->kappa_token = kappa_t;
        out->kappa_channel = kappa_d;
        out->participation_ratio = pr;
        out->entropy_bits = ent;
        return SptkStatus::Ok;
    }
    // Fitted isotropic Maxwellian reference, refined on the bulk (robust fit):
    // the moments are recomputed excluding the current tail so a planted tail
    // cannot inflate its own reference.  Deterministic, at most 3 rounds.
    std::vector<double> rho_m(n, 0.0);
    std::vector<uint8_t> mask(n, 0);
    double kt = kappa_t;
    double kd = kappa_d;
    double max_rho = 0.0;
    for (double p : rho) max_rho = std::max(max_rho, p);
    double sum_m = 0.0;
    uint32_t tail_cells = 0;
    for (int round = 0; round < 3; ++round) {
        double max_m = 0.0;
        sum_m = 0.0;
        for (uint32_t k = 0; k < rows; ++k) {
            for (uint32_t j = 0; j < cols; ++j) {
                const double u = double(k) / kt;
                const double v = double(j) / kd;
                const double m = std::exp(-0.5 * (u * u + v * v)) / (2.0 * kPi);
                rho_m[size_t(k) * cols + j] = m;
                max_m = std::max(max_m, m);
                sum_m += m;
            }
        }
        if (!(max_m > 0.0)) {
            break;
        }
        const double rho_scale = max_rho / max_m;
        const double floor_p = params.floor_scale / double(n);
        tail_cells = 0;
        std::fill(mask.begin(), mask.end(), 0);
        for (uint32_t k = 0; k < rows; ++k) {
            for (uint32_t j = 0; j < cols; ++j) {
                const size_t idx = size_t(k) * cols + j;
                const bool is_tail =
                    rho[idx] >= params.tau_tail * rho_m[idx] * rho_scale &&
                    rho[idx] >= floor_p;
                if (is_tail) {
                    ++tail_cells;
                    mask[idx] = 1;
                }
            }
        }
        if (round == 2) {
            break;
        }
        // Recompute the moments from the unmasked bulk.
        double nt2 = 0.0, nt0 = 0.0, nd2 = 0.0, nd0 = 0.0;
        for (uint32_t k = 0; k < rows; ++k) {
            for (uint32_t j = 0; j < cols; ++j) {
                if (mask[size_t(k) * cols + j]) continue;
                const double p = rho[size_t(k) * cols + j];
                nt2 += double(k) * double(k) * p;
                nt0 += p;
                nd2 += double(j) * double(j) * p;
                nd0 += p;
            }
        }
        if (!(nt0 > 0.0) || !(nd0 > 0.0)) {
            break;
        }
        const double nkt = std::sqrt(nt2 / nt0);
        const double nkd = std::sqrt(nd2 / nd0);
        if (nkt < 1e-6 || nkd < 1e-6) {
            break;
        }
        kt = nkt;
        kd = nkd;
    }
    if (tail_mask) {
        std::memcpy(tail_mask, mask.data(), n);
    }
    double tail_energy = 0.0;
    for (size_t i = 0; i < n; ++i) {
        if (mask[i]) tail_energy += rho[i];
    }
    // chi^2 against the normalized Maxwellian reference.
    double chi2 = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double m = std::max(rho_m[i] / sum_m, 1e-12);
        const double d = rho[i] - rho_m[i] / sum_m;
        chi2 += d * d / m;
    }
    // Tail-subtracted matrix and collective (top-r) energy.
    std::vector<double> sub(n, 0.0);
    for (size_t i = 0; i < n; ++i) {
        if (!mask[i]) {
            sub[i] = coeffs[i];
        }
    }
    double sub_energy = 0.0;
    for (double x : sub) {
        sub_energy += x * x;
    }
    double coll_energy = 0.0;
    uint32_t coll_rank = 0;
    if (sub_energy > 0.0 && params.collective_rank > 0) {
        std::vector<double> u, c, v;
        coll_rank = pca_lowrank(sub, rows, cols, params.collective_rank, u, c, v);
        for (double x : c) {
            coll_energy += x * x;
        }
    }
    std::vector<double> kbefore(n, 0.0);
    for (size_t i = 0; i < n; ++i) {
        kbefore[i] = coeffs[i];
    }
    const double kb = excess_kurtosis(kbefore, nullptr);
    const double ka = excess_kurtosis(kbefore, mask.data());
    out->available = true;
    out->nodata_reason = nullptr;
    out->kappa_token = kappa_t;
    out->kappa_channel = kappa_d;
    out->participation_ratio = pr;
    out->entropy_bits = ent;
    out->maxwell_chi2 = chi2;
    out->kurtosis_before = kb;
    out->kurtosis_after = ka;
    out->tail_energy_fraction = tail_energy;
    out->collective_energy_fraction = (sub_energy > 0.0) ? coll_energy / sub_energy : 0.0;
    out->tail_cells = tail_cells;
    out->collective_rank = coll_rank;
    return SptkStatus::Ok;
}

// -----------------------------------------------------------------------------
// Candidate encoding
// -----------------------------------------------------------------------------

struct Candidate {
    SptkTransform transform = SptkTransform::Hadamard2D;
    SptkLattice lattice = SptkLattice::E8;
    uint32_t rank = 0;
    uint8_t bits = 4;
    bool ef = true;
};

struct UnitRecord {
    uint8_t bits = 0;
    uint8_t tag = kTagZero;
    uint16_t scale_f16 = 0;
};

struct EncodedBlock {
    SptkStats stats;
    std::vector<uint8_t> wire;
    double norm_a = 0.0;
    double meas_abs = 0.0;
};

void fill_error_stats(EncodedBlock & out, const float * a, const std::vector<float> & recon,
                      uint32_t rows, uint32_t cols) {
    SptkStats & st = out.stats;
    const size_t n = size_t(rows) * cols;
    double num = 0.0, den = 0.0, mae = 0.0, maxa = 0.0, dot = 0.0;
    double nrm = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double x = a[i];
        const double y = recon[i];
        const double d = x - y;
        num += d * d;
        den += x * x;
        mae += std::fabs(d);
        maxa = std::max(maxa, std::fabs(d));
        dot += x * y;
        nrm += y * y;
    }
    const double nf = std::sqrt(num);
    const double df = std::sqrt(den);
    st.rel_frobenius_error = (df > 0.0) ? nf / df : 0.0;
    st.mae = (n > 0) ? mae / double(n) : 0.0;
    st.max_abs_error = maxa;
    st.cosine = (df > 0.0 && std::sqrt(nrm) > 0.0) ? dot / (df * std::sqrt(nrm)) : 0.0;
    out.norm_a = df;
    out.meas_abs = nf;
}

SptkStatus encode_candidate(const float * a, uint32_t rows, uint32_t cols,
                            const SptkConfig & cfg, const Candidate & cand,
                            EncodedBlock & out) {
    const size_t n = size_t(rows) * cols;
    out = EncodedBlock{};
    SptkStats & st = out.stats;
    st.transform = cand.transform;
    st.lattice = cand.lattice;
    st.ef_used = cand.ef;
    st.group_size = cfg.group_size;

    if (!transform_supported(rows, cols, cand.transform)) {
        return SptkStatus::UnsupportedShape;
    }
    std::vector<double> ahat;
    transform_forward_d(a, rows, cols, cand.transform, ahat);
    st.transformed = (cand.transform != SptkTransform::Identity);

    // S2 diagnostics + tail mask.
    SptkPhaseSpaceParams ps_params;
    ps_params.tau_tail = cfg.tau_tail;
    ps_params.collective_rank = cfg.collective_rank;
    std::vector<uint8_t> ps_mask(n, 0);
    SptkPhaseSpaceDiagnostics ps;
    const SptkStatus ps_status = phase_space_impl(ahat, rows, cols, ps_params, &ps, ps_mask.data());
    if (ps_status != SptkStatus::Ok) {
        return ps_status;
    }
    st.phase_space_available = ps.available;

    // S3 base.
    std::vector<double> u, c, v, base;
    uint32_t rank = 0;
    if (cfg.enable_base && cand.rank > 0) {
        rank = pca_lowrank(ahat, rows, cols, cand.rank, u, c, v);
    }
    std::vector<uint16_t> u16, v16, c16;
    bool base_fp16_ok = true;
    if (rank > 0) {
        u16.resize(size_t(rows) * rank);
        v16.resize(size_t(cols) * rank);
        c16.resize(size_t(rank) * rank);
        for (size_t i = 0; i < u16.size() && base_fp16_ok; ++i) {
            base_fp16_ok = f16_finite(u[i], u16[i]);
        }
        for (size_t i = 0; i < v16.size() && base_fp16_ok; ++i) {
            base_fp16_ok = f16_finite(v[i], v16[i]);
        }
        for (size_t i = 0; i < c16.size() && base_fp16_ok; ++i) {
            base_fp16_ok = f16_finite(c[i], c16[i]);
        }
        if (!base_fp16_ok) {
            rank = 0; // base is optional; drop it rather than overflow metadata
        }
    }
    if (rank > 0) {
        std::vector<double> ud(u.size()), cd(c.size()), vd(v.size());
        for (size_t i = 0; i < u.size(); ++i) ud[i] = f16_bits_to_f32(u16[i]);
        for (size_t i = 0; i < v.size(); ++i) vd[i] = f16_bits_to_f32(v16[i]);
        for (size_t i = 0; i < c.size(); ++i) cd[i] = f16_bits_to_f32(c16[i]);
        reconstruct_base(ud, cd, vd, rows, cols, rank, base);
    } else {
        base.assign(n, 0.0);
    }
    double base_err = 0.0;
    if (rank > 0) {
        std::vector<double> base_exact;
        reconstruct_base(u, c, v, rows, cols, rank, base_exact);
        for (size_t i = 0; i < n; ++i) {
            const double d = base_exact[i] - base[i];
            base_err += d * d;
        }
        base_err = std::sqrt(base_err);
    }

    // S4 suprathermal exceptions on the residual.
    std::vector<double> resid(n, 0.0);
    for (size_t i = 0; i < n; ++i) {
        resid[i] = ahat[i] - base[i];
    }
    std::vector<uint32_t> tail_idx;
    std::vector<uint16_t> tail_val;
    double tail_err = 0.0;
    if (cfg.enable_tail) {
        std::vector<double> absv(n);
        for (size_t i = 0; i < n; ++i) {
            absv[i] = std::fabs(resid[i]);
        }
        const double mad = mad_scale(absv);
        const double thermal = 1.4826 * mad;
        if (thermal > 0.0) {
            const double thr = cfg.tau_out * thermal;
            const size_t max_tail = std::min<size_t>(n / 8u + 1u, 4096u);
            struct Cand {
                uint32_t idx;
                double mag;
                uint8_t prio;
            };
            std::vector<Cand> cands;
            for (size_t i = 0; i < n; ++i) {
                if (absv[i] > thr) {
                    cands.push_back({static_cast<uint32_t>(i), absv[i],
                                     ps_mask[i] ? uint8_t(0) : uint8_t(1)});
                }
            }
            std::sort(cands.begin(), cands.end(), [](const Cand & x, const Cand & y) {
                if (x.prio != y.prio) return x.prio < y.prio;
                if (x.mag != y.mag) return x.mag > y.mag;
                return x.idx < y.idx;
            });
            if (cands.size() > max_tail) {
                cands.resize(max_tail);
            }
            std::sort(cands.begin(), cands.end(), [](const Cand & x, const Cand & y) {
                return x.idx < y.idx;
            });
            for (const Cand & cd : cands) {
                uint16_t h = 0;
                if (!f16_representable(resid[cd.idx], h)) {
                    continue;
                }
                tail_idx.push_back(cd.idx);
                tail_val.push_back(h);
                const double back = f16_bits_to_f32(h);
                tail_err += (resid[cd.idx] - back) * (resid[cd.idx] - back);
            }
            tail_err = std::sqrt(tail_err);
            for (size_t i = 0; i < tail_idx.size(); ++i) {
                resid[tail_idx[i]] = 0.0;
            }
        }
    }

    // Sensitivity weights mapped to the spectral domain.
    std::vector<double> weight(n, 1.0);
    if (cfg.sensitivity) {
        std::vector<double> shat;
        transform_forward_d(cfg.sensitivity, rows, cols, cand.transform, shat);
        double mean = 0.0;
        for (size_t i = 0; i < n; ++i) {
            weight[i] = shat[i] * shat[i];
            mean += weight[i];
        }
        mean /= double(n);
        if (mean > 0.0) {
            for (size_t i = 0; i < n; ++i) {
                weight[i] /= mean;
                weight[i] = std::min(4.0, std::max(0.25, weight[i]));
            }
        } else {
            std::fill(weight.begin(), weight.end(), 1.0);
        }
    }

    // S5 allocation.
    const uint32_t G = cfg.group_size;
    const uint32_t num_groups = static_cast<uint32_t>((n + G - 1) / G);
    std::vector<SptkAllocGroup> agroups(num_groups);
    for (uint32_t gidx = 0; gidx < num_groups; ++gidx) {
        const size_t off = size_t(gidx) * G;
        const uint32_t cnt = static_cast<uint32_t>(std::min<size_t>(G, n - off));
        double var = 0.0, wsum = 0.0;
        for (uint32_t i = 0; i < cnt; ++i) {
            var += resid[off + i] * resid[off + i];
            wsum += weight[off + i];
        }
        agroups[gidx].variance = (cnt > 0) ? var / cnt : 0.0;
        agroups[gidx].weight = (cnt > 0) ? wsum / cnt : 1.0;
        agroups[gidx].size = cnt;
    }
    std::vector<uint8_t> bits(num_groups, 0);
    const double budget = double(cfg.avg_bits) * double(n);
    const SptkStatus alloc_status =
        sptk_reverse_waterfill(agroups.data(), agroups.size(), budget,
                               cfg.min_coord_bits, cfg.max_coord_bits,
                               bits.data(), nullptr, nullptr);
    if (alloc_status != SptkStatus::Ok) {
        return alloc_status;
    }
    for (uint8_t & b : bits) {
        if (b == 1) {
            b = 0; // a 1-bit symmetric rung is illegal
        }
    }
    st.base_rank = rank;
    st.base_used = rank > 0;
    st.tail_count = static_cast<uint32_t>(tail_idx.size());
    st.tail_used = !tail_idx.empty();
    st.groups = num_groups;

    // S6 lattice residual with bounded error feedback.
    std::vector<UnitRecord> records(num_groups);
    BitWriter bw;
    const uint32_t subdim = sptk_lattice_dim(cand.lattice);
    const double d = cand.ef ? double(cfg.ef_gain) : 0.0;
    uint32_t clipped = 0;
    double cumulative = 0.0;
    // Error-feedback carry vector, carried across allocation units in scan
    // order (the same discipline as a streaming KVEC chain).
    std::vector<double> evec(subdim, 0.0);
    for (uint32_t gidx = 0; gidx < num_groups; ++gidx) {
        const size_t off = size_t(gidx) * G;
        const uint32_t cnt = static_cast<uint32_t>(std::min<size_t>(G, n - off));
        const uint8_t b = bits[gidx];
        UnitRecord & rec = records[gidx];
        if (b < 2) {
            rec = UnitRecord{};
            continue;
        }
        double maxabs = 0.0;
        bool all_zero = true;
        for (uint32_t i = 0; i < cnt; ++i) {
            const double x = resid[off + i];
            maxabs = std::max(maxabs, std::fabs(x));
            if (x != 0.0) {
                all_zero = false;
            }
        }
        if (all_zero) {
            rec = UnitRecord{};
            continue;
        }
        const uint32_t qmax = (1u << (b - 1)) - 1u;
        double scale = maxabs / double(qmax);
        bool done = false;
        bool was_clipped = false;
        double final_carry = 0.0;
        uint16_t scale_h = 0;
        std::vector<int64_t> coords;
        std::vector<uint8_t> cosets;
        for (int attempt = 0; attempt < 8 && !done; ++attempt) {
            if (!(scale > 0.0) || !std::isfinite(scale)) {
                return SptkStatus::QuantizerOverflow;
            }
            if (!f16_representable(scale, scale_h)) {
                return SptkStatus::QuantizerOverflow;
            }
            coords.assign(G, 0);
            cosets.assign(G / std::max<uint32_t>(subdim, 1), 0);
            std::vector<double> evec_try = evec;
            bool ok = true;
            bool clip = false;
            double max_coord = 0.0;
            uint32_t cidx = 0;
            for (uint32_t b0 = 0; b0 < G; b0 += subdim) {
                double y[8] = {0, 0, 0, 0, 0, 0, 0, 0};
                for (uint32_t i = 0; i < subdim; ++i) {
                    const size_t src = off + b0 + i;
                    const double x = (b0 + i < cnt) ? resid[src] : 0.0;
                    y[i] = x + evec_try[i];
                }
                int coset = 0;
                int64_t nn[8] = {0, 0, 0, 0, 0, 0, 0, 0};
                if (cand.lattice == SptkLattice::E8 && subdim == 8) {
                    double yn[8];
                    for (uint32_t i = 0; i < 8; ++i) yn[i] = y[i] / scale;
                    e8_nearest(yn, nn, coset);
                } else if (cand.lattice == SptkLattice::D4 && subdim == 4) {
                    double yn[4];
                    for (uint32_t i = 0; i < 4; ++i) yn[i] = y[i] / scale;
                    d4_nearest(yn, nn);
                } else if (cand.lattice == SptkLattice::Z8 && subdim == 8) {
                    for (uint32_t i = 0; i < 8; ++i) {
                        nn[i] = static_cast<int64_t>(std::llround(y[i] / scale));
                    }
                } else {
                    ok = false;
                    break;
                }
                for (uint32_t i = 0; i < subdim; ++i) {
                    max_coord = std::max(max_coord, std::fabs(double(nn[i])));
                    if (nn[i] > int64_t(qmax) || nn[i] < -int64_t(qmax)) {
                        ok = false;
                    }
                    const double q = (double(nn[i]) + 0.5 * coset) * scale;
                    const double err = y[i] - q;
                    if (std::fabs(err) > 2.0 * scale) {
                        clip = true;
                    }
                    evec_try[i] = d * err;
                    coords[b0 + i] = nn[i];
                }
                if (!ok) {
                    break;
                }
                if (coset != 0) {
                    cosets[cidx] = 1;
                }
                ++cidx;
            }
            if (ok && !clip) {
                done = true;
                evec = evec_try;
                final_carry = 0.0;
                for (double e : evec) final_carry += e;
            } else {
                was_clipped = was_clipped || clip;
                if (!ok && max_coord > double(qmax)) {
                    scale *= std::max(1.01, (max_coord / double(qmax)) * 1.02);
                } else {
                    scale *= 1.25;
                }
            }
        }
        if (!done) {
            // Scalar last resort on the same unit (per-element carry chain).
            rec.bits = b;
            rec.tag = kTagScalar;
            double e_carry = evec.empty() ? 0.0 : evec[0];
            for (uint32_t i = 0; i < cnt; ++i) {
                const double y = resid[off + i] + d * e_carry;
                int64_t q = static_cast<int64_t>(std::llround(y / scale));
                q = std::max<int64_t>(-int64_t(qmax), std::min<int64_t>(int64_t(qmax), q));
                const double dq = double(q) * scale;
                e_carry = y - dq;
                coords[i] = q;
            }
            if (!evec.empty()) {
                evec[0] = e_carry;
            }
            if (was_clipped) {
                ++clipped;
            }
            if (!f16_representable(scale, scale_h)) {
                return SptkStatus::QuantizerOverflow;
            }
            rec.scale_f16 = scale_h;
            for (uint32_t i = 0; i < G; ++i) {
                const uint32_t mask = (1u << b) - 1u;
                bw.put(static_cast<uint32_t>(coords[i]) & mask, b);
            }
            cumulative += e_carry;
            continue;
        }
        rec.bits = b;
        rec.tag = static_cast<uint8_t>(1u + static_cast<uint32_t>(cand.lattice));
        rec.scale_f16 = scale_h;
        if (was_clipped) {
            ++clipped;
        }
        {
            uint32_t coset_index = 0;
            for (uint32_t b0 = 0; b0 < G; b0 += subdim) {
                for (uint32_t i = 0; i < subdim; ++i) {
                    const uint32_t mask = (1u << b) - 1u;
                    bw.put(static_cast<uint32_t>(coords[b0 + i]) & mask, b);
                }
                if (rec.tag == kTagE8) {
                    bw.put(cosets[coset_index], 1);
                }
                ++coset_index;
            }
        }
        cumulative += final_carry;
    }

    // S7 optional byte RLE over the coordinate stream.
    const std::vector<uint8_t> packed = bw.bytes;
    std::vector<uint8_t> rle;
    bool use_rle = false;
    if (cfg.entropy_rle) {
        rle_pack(packed, rle);
        use_rle = rle.size() < packed.size();
    }
    const std::vector<uint8_t> & coord_bytes = use_rle ? rle : packed;

    // Assemble the payload.
    std::vector<uint8_t> payload;
    if (rank > 0) {
        for (uint16_t h : u16) {
            payload.push_back(static_cast<uint8_t>(h & 0xFFu));
            payload.push_back(static_cast<uint8_t>(h >> 8));
        }
        for (uint16_t h : v16) {
            payload.push_back(static_cast<uint8_t>(h & 0xFFu));
            payload.push_back(static_cast<uint8_t>(h >> 8));
        }
        for (uint16_t h : c16) {
            payload.push_back(static_cast<uint8_t>(h & 0xFFu));
            payload.push_back(static_cast<uint8_t>(h >> 8));
        }
    }
    if (!tail_idx.empty()) {
        uint8_t cnt[4];
        put_u32(cnt, static_cast<uint32_t>(tail_idx.size()));
        payload.insert(payload.end(), cnt, cnt + 4);
        uint32_t prev = 0;
        for (size_t i = 0; i < tail_idx.size(); ++i) {
            const uint32_t delta = (i == 0) ? tail_idx[i] : tail_idx[i] - prev - 1;
            put_varint(payload, delta);
            prev = tail_idx[i];
        }
        for (uint16_t h : tail_val) {
            payload.push_back(static_cast<uint8_t>(h & 0xFFu));
            payload.push_back(static_cast<uint8_t>(h >> 8));
        }
    }
    for (const UnitRecord & rec : records) {
        payload.push_back(rec.bits);
        payload.push_back(rec.tag);
        payload.push_back(static_cast<uint8_t>(rec.scale_f16 & 0xFFu));
        payload.push_back(static_cast<uint8_t>(rec.scale_f16 >> 8));
    }
    payload.insert(payload.end(), coord_bytes.begin(), coord_bytes.end());

    // Header.
    Header hd;
    hd.codec = kSptkCodecCompressed;
    hd.flags = 0;
    if (!tail_idx.empty()) hd.flags |= kFlagTail;
    if (rank > 0) hd.flags |= kFlagBase;
    if (cand.ef) hd.flags |= kFlagEf;
    if (use_rle) hd.flags |= kFlagRle;
    if (st.transformed) hd.flags |= kFlagTransform;
    hd.rows = rows;
    hd.cols = cols;
    hd.elements = static_cast<uint32_t>(n);
    hd.base_rank = rank;
    hd.tail_count = static_cast<uint32_t>(tail_idx.size());
    hd.group_size = G;
    hd.num_groups = num_groups;
    const double avg_bits = double(bw.bits) / double(n);
    hd.avg_bits_q8 = static_cast<uint32_t>(std::llround(avg_bits * 8.0));
    hd.lattice = static_cast<uint8_t>(cand.lattice);
    hd.transform = static_cast<uint8_t>(cand.transform);
    hd.ef_gain_q16 = static_cast<uint16_t>(
        std::max<long>(1, std::min<long>(65535, std::lround(double(cfg.ef_gain) * 65535.0))));
    hd.payload_bytes = payload.size();
    hd.raw_bytes = uint64_t(n) * 4u;
    hd.layer_id = cfg.layer_id;

    std::vector<uint8_t> raw32(n * 4u);
    for (size_t i = 0; i < n; ++i) {
        uint32_t x = float_bits(a[i]);
        raw32[4 * i + 0] = static_cast<uint8_t>(x & 0xFFu);
        raw32[4 * i + 1] = static_cast<uint8_t>((x >> 8) & 0xFFu);
        raw32[4 * i + 2] = static_cast<uint8_t>((x >> 16) & 0xFFu);
        raw32[4 * i + 3] = static_cast<uint8_t>((x >> 24) & 0xFFu);
    }
    uint8_t raw_sha[32];
    sha256_bytes(raw32.data(), raw32.size(), raw_sha);

    std::vector<uint8_t> wire(kSptkHeaderBytes + payload.size(), 0);
    build_header(wire.data(), hd, raw_sha, payload.data(), payload.size());
    std::memcpy(wire.data() + kSptkHeaderBytes, payload.data(), payload.size());

    // Reconstruct exactly what the decoder will produce (spectral domain).
    std::vector<double> ahat_hat(n, 0.0);
    if (rank > 0) {
        for (size_t i = 0; i < n; ++i) ahat_hat[i] = base[i];
    }
    for (size_t i = 0; i < tail_idx.size(); ++i) {
        ahat_hat[tail_idx[i]] += f16_bits_to_f32(tail_val[i]);
    }
    {
        BitReader br{packed.data(), packed.size(), 0, true};
        for (uint32_t gidx = 0; gidx < num_groups; ++gidx) {
            const UnitRecord & rec = records[gidx];
            const size_t off = size_t(gidx) * G;
            const double scale = f16_bits_to_f32(rec.scale_f16);
            if (rec.bits == 0 || rec.tag == kTagZero) {
                continue;
            }
            if (rec.tag == kTagScalar) {
                for (uint32_t i = 0; i < G; ++i) {
                    const uint32_t code = br.get(rec.bits);
                    int64_t q = sign_extend(code, rec.bits);
                    if (off + i < n) ahat_hat[off + i] += double(q) * scale;
                }
            } else {
                const uint32_t sd = (rec.tag == kTagD4) ? 4u : 8u;
                uint32_t cidx = 0;
                for (uint32_t b0 = 0; b0 < G; b0 += sd) {
                    int64_t nn[8] = {0, 0, 0, 0, 0, 0, 0, 0};
                    for (uint32_t i = 0; i < sd; ++i) {
                        nn[i] = sign_extend(br.get(rec.bits), rec.bits);
                    }
                    int coset = 0;
                    if (rec.tag == kTagE8) {
                        coset = static_cast<int>(br.get(1));
                    }
                    for (uint32_t i = 0; i < sd; ++i) {
                        if (off + b0 + i < n) {
                            ahat_hat[off + b0 + i] +=
                                (double(nn[i]) + 0.5 * coset) * scale;
                        }
                    }
                    ++cidx;
                }
            }
        }
        if (!br.ok) {
            return SptkStatus::MalformedPayload;
        }
    }

    std::vector<double> recon_d;
    transform_inverse_d(ahat_hat, rows, cols, cand.transform, recon_d);
    std::vector<float> recon(n);
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(recon_d[i])) {
            return SptkStatus::NonFiniteDecoded;
        }
        recon[i] = static_cast<float>(recon_d[i]);
    }
    fill_error_stats(out, a, recon, rows, cols);
    // Certificate: e_cert = ||base_exact - base_stored||
    //                     + ||tail_exact - tail_stored||
    //                     + ||resid - resid_hat||
    // and by the triangle inequality e_cert >= e_meas.
    double residual_err = 0.0;
    {
        std::vector<double> tail_stored(n, 0.0);
        for (size_t i = 0; i < tail_idx.size(); ++i) {
            tail_stored[tail_idx[i]] = f16_bits_to_f32(tail_val[i]);
        }
        for (size_t i = 0; i < n; ++i) {
            const double rhat = ahat_hat[i] - base[i] - tail_stored[i];
            const double d2 = resid[i] - rhat;
            residual_err += d2 * d2;
        }
        residual_err = std::sqrt(residual_err);
    }
    const double cert = base_err + tail_err + residual_err;
    st.certificate = cert;
    st.certificate_satisfied =
        cert + 1e-6 * std::max(1.0, out.norm_a) >= out.meas_abs;
    st.rows = rows;
    st.cols = cols;
    st.elements = static_cast<uint32_t>(n);
    st.ef_clipped_groups = clipped;
    st.cumulative_residual = cumulative;
    st.min_bits_used = 255;
    st.max_bits_used = 0;
    uint32_t nonzero = 0;
    for (const UnitRecord & rec : records) {
        if (rec.bits > 0 && rec.tag != kTagZero) {
            st.min_bits_used = std::min<uint8_t>(st.min_bits_used, rec.bits);
            st.max_bits_used = std::max<uint8_t>(st.max_bits_used, rec.bits);
            ++nonzero;
        }
    }
    if (nonzero == 0) {
        st.min_bits_used = 0;
    }
    st.avg_bits = avg_bits;
    st.rle_used = use_rle;
    st.search_used = cfg.search;
    st.payload_bytes = payload.size();
    st.wire_bytes = wire.size();
    st.raw_bytes = uint64_t(n) * 4u;
    st.bits_per_element_all_in = double(wire.size()) * 8.0 / double(n);
    st.compression_ratio = double(st.raw_bytes) / double(st.wire_bytes);
    st.memory_ratio = double(st.wire_bytes) / double(st.raw_bytes);
    st.status = SptkStatus::Ok;
    sha256_bytes(wire.data(), wire.size(), st.digest);
    out.wire = std::move(wire);
    return SptkStatus::Ok;
}

SptkStatus build_raw_wire(const float * a, uint32_t rows, uint32_t cols,
                          const SptkConfig & cfg, bool searched,
                          EncodedBlock & out) {
    const size_t n = size_t(rows) * cols;
    out = EncodedBlock{};
    SptkStats & st = out.stats;
    std::vector<uint8_t> payload(n * 4u);
    for (size_t i = 0; i < n; ++i) {
        const uint32_t x = float_bits(a[i]);
        payload[4 * i + 0] = static_cast<uint8_t>(x & 0xFFu);
        payload[4 * i + 1] = static_cast<uint8_t>((x >> 8) & 0xFFu);
        payload[4 * i + 2] = static_cast<uint8_t>((x >> 16) & 0xFFu);
        payload[4 * i + 3] = static_cast<uint8_t>((x >> 24) & 0xFFu);
    }
    uint8_t raw_sha[32];
    sha256_bytes(payload.data(), payload.size(), raw_sha);
    Header hd;
    hd.codec = kSptkCodecRaw;
    hd.flags = kFlagRaw | (searched ? kFlagSearch : 0);
    hd.rows = rows;
    hd.cols = cols;
    hd.elements = static_cast<uint32_t>(n);
    hd.transform = static_cast<uint8_t>(SptkTransform::Identity);
    hd.lattice = static_cast<uint8_t>(SptkLattice::Scalar);
    hd.ef_gain_q16 = static_cast<uint16_t>(
        std::max<long>(1, std::min<long>(65535, std::lround(double(cfg.ef_gain) * 65535.0))));
    if (hd.ef_gain_q16 == 0) {
        hd.ef_gain_q16 = 65535;
    }
    hd.payload_bytes = payload.size();
    hd.raw_bytes = uint64_t(n) * 4u;
    hd.layer_id = cfg.layer_id;
    std::vector<uint8_t> wire(kSptkHeaderBytes + payload.size(), 0);
    build_header(wire.data(), hd, raw_sha, payload.data(), payload.size());
    std::memcpy(wire.data() + kSptkHeaderBytes, payload.data(), payload.size());

    st.lossless = true;
    st.raw_fallback = true;
    st.search_used = searched;
    st.transform = SptkTransform::Identity;
    st.lattice = SptkLattice::Scalar;
    st.raw_bytes = uint64_t(n) * 4u;
    st.payload_bytes = payload.size();
    st.wire_bytes = wire.size();
    st.bits_per_element_all_in = double(wire.size()) * 8.0 / double(n);
    st.compression_ratio = double(st.raw_bytes) / double(st.wire_bytes);
    st.memory_ratio = double(st.wire_bytes) / double(st.raw_bytes);
    st.cosine = 1.0;
    st.certificate = 0.0;
    st.certificate_satisfied = true;
    st.status = SptkStatus::Ok;
    st.rows = rows;
    st.cols = cols;
    st.elements = static_cast<uint32_t>(n);
    sha256_bytes(wire.data(), wire.size(), st.digest);
    out.wire = std::move(wire);
    return SptkStatus::Ok;
}

bool candidate_less(const EncodedBlock & a, const Candidate & ca,
                    const EncodedBlock & b, const Candidate & cb) {
    if (a.wire.size() != b.wire.size()) return a.wire.size() < b.wire.size();
    if (ca.rank != cb.rank) return ca.rank < cb.rank;
    if (ca.bits != cb.bits) return ca.bits < cb.bits;
    if (ca.transform != cb.transform) return ca.transform < cb.transform;
    if (ca.lattice != cb.lattice) return ca.lattice < cb.lattice;
    return ca.ef < cb.ef;
}

// -----------------------------------------------------------------------------
// Payload decode (shared by the public decoder)
// -----------------------------------------------------------------------------

SptkStatus decode_payload(const uint8_t * wire, size_t wire_len, const Header & hd,
                          std::vector<float> & out, SptkStats & st) {
    const size_t n = size_t(hd.rows) * hd.cols;
    if (hd.codec == kSptkCodecRaw) {
        out.resize(n);
        std::memcpy(out.data(), wire + kSptkHeaderBytes, n * 4u);
        for (float x : out) {
            if (!std::isfinite(x)) {
                out.clear();
                return SptkStatus::NonFiniteDecoded;
            }
        }
        uint8_t raw_sha[32];
        sha256_bytes(wire + kSptkHeaderBytes, n * 4u, raw_sha);
        if (std::memcmp(raw_sha, wire + 72, 32) != 0) {
            out.clear();
            return SptkStatus::DigestMismatch;
        }
        return SptkStatus::Ok;
    }

    const uint8_t * p = wire + kSptkHeaderBytes;
    const uint8_t * end = wire + wire_len;
    const uint32_t rank = hd.base_rank;
    std::vector<double> u, c, v;
    if (hd.flags & kFlagBase) {
        if (rank == 0) {
            return SptkStatus::MalformedPayload;
        }
        const size_t need = (size_t(hd.rows) * rank + size_t(hd.cols) * rank +
                             size_t(rank) * rank) * 2u;
        if (size_t(end - p) < need) {
            return SptkStatus::TruncatedWire;
        }
        u.resize(size_t(hd.rows) * rank);
        v.resize(size_t(hd.cols) * rank);
        c.resize(size_t(rank) * rank);
        auto read16 = [&p](std::vector<double> & dst) {
            for (double & x : dst) {
                const uint16_t h = static_cast<uint16_t>(uint32_t(p[0]) | (uint32_t(p[1]) << 8));
                p += 2;
                x = f16_bits_to_f32(h);
            }
        };
        read16(u);
        read16(v);
        read16(c);
    } else if (rank != 0) {
        return SptkStatus::MalformedPayload;
    }
    std::vector<std::pair<uint32_t, double>> tail;
    if (hd.flags & kFlagTail) {
        if (hd.tail_count == 0 || size_t(end - p) < 4) {
            return SptkStatus::MalformedPayload;
        }
        const uint32_t cnt = get_u32(p);
        p += 4;
        if (cnt != hd.tail_count) {
            return SptkStatus::MalformedPayload;
        }
        uint32_t prev = 0;
        for (uint32_t i = 0; i < cnt; ++i) {
            uint32_t delta = 0;
            if (!get_varint(p, end, delta)) {
                return SptkStatus::MalformedPayload;
            }
            uint32_t idx = (i == 0) ? delta : prev + 1u + delta;
            if (idx >= hd.elements || (i > 0 && idx <= prev)) {
                return SptkStatus::MalformedPayload;
            }
            prev = idx;
            tail.emplace_back(idx, 0.0);
        }
        if (size_t(end - p) < size_t(cnt) * 2u) {
            return SptkStatus::TruncatedWire;
        }
        for (uint32_t i = 0; i < cnt; ++i) {
            const uint16_t h = static_cast<uint16_t>(uint32_t(p[0]) | (uint32_t(p[1]) << 8));
            p += 2;
            const float f = f16_bits_to_f32(h);
            if (!std::isfinite(f)) {
                return SptkStatus::NonFiniteDecoded;
            }
            tail[i].second = f;
        }
    } else if (hd.tail_count != 0) {
        return SptkStatus::MalformedPayload;
    }
    const uint32_t G = hd.group_size;
    std::vector<UnitRecord> records(hd.num_groups);
    if (size_t(end - p) < size_t(hd.num_groups) * 4u) {
        return SptkStatus::TruncatedWire;
    }
    uint64_t expected_bits = 0;
    const uint32_t subdim = sptk_lattice_dim(SptkLattice(hd.lattice));
    for (uint32_t g = 0; g < hd.num_groups; ++g) {
        UnitRecord rec;
        rec.bits = p[0];
        rec.tag = p[1];
        rec.scale_f16 = static_cast<uint16_t>(uint32_t(p[2]) | (uint32_t(p[3]) << 8));
        p += 4;
        if (rec.bits > kSptkMaxCoordBits) {
            return SptkStatus::MalformedPayload;
        }
        if (rec.tag > kTagScalar) {
            return SptkStatus::MalformedPayload;
        }
        if (rec.bits == 0 || rec.tag == kTagZero) {
            if (rec.bits != 0 || rec.tag != kTagZero) {
                return SptkStatus::MalformedPayload;
            }
            if (rec.scale_f16 != 0) {
                return SptkStatus::MalformedPayload;
            }
            records[g] = rec;
            continue;
        }
        if (rec.bits < kSptkMinNonzeroBits) {
            return SptkStatus::MalformedPayload;
        }
        const float scale = f16_bits_to_f32(rec.scale_f16);
        if (!std::isfinite(scale) || !(scale > 0.0f)) {
            return SptkStatus::MalformedPayload;
        }
        if (rec.tag == kTagD4) {
            if (subdim != 4 || (G % 4u) != 0) {
                return SptkStatus::MalformedPayload;
            }
            expected_bits += uint64_t(G) * rec.bits;
        } else if (rec.tag == kTagE8 || rec.tag == kTagZ8) {
            if (subdim != 8 || (G % 8u) != 0) {
                return SptkStatus::MalformedPayload;
            }
            expected_bits += uint64_t(G) * rec.bits + ((rec.tag == kTagE8) ? (G / 8u) : 0u);
        } else { // scalar
            expected_bits += uint64_t(G) * rec.bits;
        }
        records[g] = rec;
    }
    const size_t expected_bytes = static_cast<size_t>((expected_bits + 7u) / 8u);
    std::vector<uint8_t> coords;
    if (hd.flags & kFlagRle) {
        if (!rle_unpack(p, size_t(end - p), expected_bytes, coords)) {
            return SptkStatus::MalformedPayload;
        }
    } else {
        if (size_t(end - p) != expected_bytes) {
            return (size_t(end - p) < expected_bytes) ? SptkStatus::TruncatedWire
                                                      : SptkStatus::TrailingBytes;
        }
        coords.assign(p, end);
    }

    std::vector<double> ahat(n, 0.0);
    if (rank > 0) {
        std::vector<double> base;
        reconstruct_base(u, c, v, hd.rows, hd.cols, rank, base);
        for (size_t i = 0; i < n; ++i) ahat[i] = base[i];
    }
    for (const auto & tv : tail) {
        ahat[tv.first] += tv.second;
    }
    {
        BitReader br{coords.data(), coords.size(), 0, true};
        for (uint32_t g = 0; g < hd.num_groups; ++g) {
            const UnitRecord & rec = records[g];
            const size_t off = size_t(g) * G;
            if (rec.bits == 0 || rec.tag == kTagZero) {
                continue;
            }
            const double scale = f16_bits_to_f32(rec.scale_f16);
            if (rec.tag == kTagScalar) {
                for (uint32_t i = 0; i < G; ++i) {
                    const int64_t q = sign_extend(br.get(rec.bits), rec.bits);
                    if (off + i < n) ahat[off + i] += double(q) * scale;
                }
            } else {
                const uint32_t sd = (rec.tag == kTagD4) ? 4u : 8u;
                for (uint32_t b0 = 0; b0 < G; b0 += sd) {
                    int64_t nn[8] = {0, 0, 0, 0, 0, 0, 0, 0};
                    for (uint32_t i = 0; i < sd; ++i) {
                        nn[i] = sign_extend(br.get(rec.bits), rec.bits);
                    }
                    int coset = 0;
                    if (rec.tag == kTagE8) {
                        coset = static_cast<int>(br.get(1));
                    }
                    for (uint32_t i = 0; i < sd; ++i) {
                        if (off + b0 + i < n) {
                            ahat[off + b0 + i] += (double(nn[i]) + 0.5 * coset) * scale;
                        }
                    }
                }
            }
        }
        if (!br.ok || !br.padding_zero()) {
            return SptkStatus::MalformedPayload;
        }
    }
    std::vector<double> recon;
    transform_inverse_d(ahat, hd.rows, hd.cols, SptkTransform(hd.transform), recon);
    out.resize(n);
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(recon[i])) {
            out.clear();
            return SptkStatus::NonFiniteDecoded;
        }
        out[i] = static_cast<float>(recon[i]);
    }
    st.lossless = false;
    return SptkStatus::Ok;
}

} // namespace

// -----------------------------------------------------------------------------
// Public: status / names
// -----------------------------------------------------------------------------

const char * sptk_status_reason(SptkStatus status) noexcept {
    switch (status) {
    case SptkStatus::Ok: return "OK";
    case SptkStatus::InvalidArgument: return "NODATA:invalid-argument";
    case SptkStatus::InvalidConfig: return "NODATA:invalid-config";
    case SptkStatus::ShapeMismatch: return "NODATA:shape-mismatch";
    case SptkStatus::NonFiniteInput: return "RED:non-finite-input";
    case SptkStatus::SizeOverflow: return "RED:size-overflow";
    case SptkStatus::TruncatedWire: return "NODATA:truncated-wire";
    case SptkStatus::TrailingBytes: return "RED:trailing-bytes";
    case SptkStatus::BadMagic: return "NODATA:bad-magic";
    case SptkStatus::UnsupportedVersion: return "NODATA:unsupported-version";
    case SptkStatus::UnsupportedCodec: return "NODATA:unsupported-codec";
    case SptkStatus::MalformedHeader: return "RED:malformed-header";
    case SptkStatus::MalformedPayload: return "RED:malformed-payload";
    case SptkStatus::ChecksumMismatch: return "RED:checksum-mismatch";
    case SptkStatus::DigestMismatch: return "RED:digest-mismatch";
    case SptkStatus::NonFiniteDecoded: return "RED:non-finite-decoded";
    case SptkStatus::ErrorBudgetUnsatisfiable: return "NODATA:kv-certificate-unsatisfiable";
    case SptkStatus::QuantizerOverflow: return "RED:quantizer-overflow";
    case SptkStatus::ResidualBoundViolated: return "RED:residual-bound-violated";
    case SptkStatus::UnsupportedShape: return "NODATA:kv-basis-absent";
    case SptkStatus::AllocationFailed: return "RED:allocation-failed";
    }
    return "RED:unknown-status";
}

const char * sptk_execution_class() noexcept {
    return "classical-cpu";
}

const char * sptk_transform_name(SptkTransform transform) noexcept {
    switch (transform) {
    case SptkTransform::Hadamard2D: return "hadamard2d";
    case SptkTransform::DctTokenHadamard: return "dct-token-hadamard-channel";
    case SptkTransform::Identity: return "identity";
    }
    return "unknown";
}

const char * sptk_lattice_name(SptkLattice lattice) noexcept {
    switch (lattice) {
    case SptkLattice::E8: return "e8";
    case SptkLattice::D4: return "d4";
    case SptkLattice::Z8: return "z8";
    case SptkLattice::Scalar: return "scalar";
    case SptkLattice::Auto: return "auto";
    }
    return "unknown";
}

uint32_t sptk_lattice_dim(SptkLattice lattice) noexcept {
    switch (lattice) {
    case SptkLattice::D4: return 4;
    case SptkLattice::E8:
    case SptkLattice::Z8:
    case SptkLattice::Scalar: return 8;
    case SptkLattice::Auto: return 8;
    }
    return 8;
}

// -----------------------------------------------------------------------------
// Public: configuration
// -----------------------------------------------------------------------------

bool sptk_config_valid(const SptkConfig & cfg, std::string * reason) {
    auto fail = [reason](const char * why) {
        if (reason) {
            *reason = std::string("NODATA:") + why;
        }
        return false;
    };
    if (cfg.transform > SptkTransform::Identity) {
        return fail("invalid-transform");
    }
    if (cfg.lattice > SptkLattice::Scalar && cfg.lattice != SptkLattice::Auto) {
        return fail("invalid-lattice");
    }
    if (cfg.base_rank > kSptkMaxBaseRank) {
        return fail("invalid-base-rank");
    }
    if (cfg.group_size == 0 || cfg.group_size > kSptkMaxGroupSize ||
        (cfg.group_size % 4u) != 0) {
        return fail("invalid-group-size");
    }
    if (cfg.group_size % sptk_lattice_dim(cfg.lattice == SptkLattice::Auto
                                             ? SptkLattice::E8
                                             : cfg.lattice) != 0) {
        return fail("group-size-not-multiple-of-lattice-dim");
    }
    if (cfg.avg_bits > kSptkMaxCoordBits || cfg.avg_bits < 2) {
        return fail("invalid-avg-bits");
    }
    if (cfg.min_coord_bits > cfg.max_coord_bits ||
        cfg.max_coord_bits > kSptkMaxCoordBits) {
        return fail("invalid-bit-ladder");
    }
    if (!std::isfinite(cfg.max_rel_error) || cfg.max_rel_error < 0.0 ||
        cfg.max_rel_error > 1.0) {
        return fail("invalid-error-budget");
    }
    if (!(cfg.ef_gain > 0.0f) || cfg.ef_gain > 1.0f) {
        return fail("invalid-ef-gain");
    }
    if (!std::isfinite(cfg.tau_out) || cfg.tau_out <= 0.0 ||
        !std::isfinite(cfg.tau_tail) || cfg.tau_tail <= 0.0) {
        return fail("invalid-tail-threshold");
    }
    if (cfg.collective_rank > kSptkMaxBaseRank) {
        return fail("invalid-collective-rank");
    }
    return true;
}

size_t sptk_group_count(size_t elements, uint32_t group_size) noexcept {
    if (group_size == 0) {
        return 0;
    }
    if (elements > size_t(kSptkMaxElements)) {
        return 0;
    }
    return (elements + group_size - 1) / group_size;
}

// -----------------------------------------------------------------------------
// Public: transforms
// -----------------------------------------------------------------------------

SptkStatus sptk_transform_2d(const float * in, uint32_t rows, uint32_t cols,
                             SptkTransform transform, float * out) {
    if (in == nullptr || out == nullptr || rows == 0 || cols == 0) {
        return SptkStatus::InvalidArgument;
    }
    if (uint64_t(rows) * cols > kSptkMaxElements) {
        return SptkStatus::SizeOverflow;
    }
    for (size_t i = 0; i < size_t(rows) * cols; ++i) {
        if (!std::isfinite(in[i])) {
            return SptkStatus::NonFiniteInput;
        }
    }
    if (!transform_supported(rows, cols, transform)) {
        return SptkStatus::UnsupportedShape;
    }
    std::vector<double> d;
    transform_forward_d(in, rows, cols, transform, d);
    for (size_t i = 0; i < d.size(); ++i) {
        out[i] = static_cast<float>(d[i]);
    }
    return SptkStatus::Ok;
}

SptkStatus sptk_inverse_transform_2d(const float * in, uint32_t rows,
                                    uint32_t cols, SptkTransform transform,
                                    float * out) {
    if (in == nullptr || out == nullptr || rows == 0 || cols == 0) {
        return SptkStatus::InvalidArgument;
    }
    if (uint64_t(rows) * cols > kSptkMaxElements) {
        return SptkStatus::SizeOverflow;
    }
    for (size_t i = 0; i < size_t(rows) * cols; ++i) {
        if (!std::isfinite(in[i])) {
            return SptkStatus::NonFiniteInput;
        }
    }
    if (!transform_supported(rows, cols, transform)) {
        return SptkStatus::UnsupportedShape;
    }
    std::vector<double> d(size_t(rows) * cols);
    for (size_t i = 0; i < d.size(); ++i) {
        d[i] = double(in[i]);
    }
    std::vector<double> r;
    transform_inverse_d(d, rows, cols, transform, r);
    for (size_t i = 0; i < r.size(); ++i) {
        out[i] = static_cast<float>(r[i]);
    }
    return SptkStatus::Ok;
}

// -----------------------------------------------------------------------------
// Public: phase space
// -----------------------------------------------------------------------------

SptkStatus sptk_phase_space_from_coeffs(
    const float * coeffs, uint32_t rows, uint32_t cols,
    const SptkPhaseSpaceParams & params,
    SptkPhaseSpaceDiagnostics * out, uint8_t * tail_mask) {
    if (coeffs == nullptr || out == nullptr || rows == 0 || cols == 0) {
        return SptkStatus::InvalidArgument;
    }
    if (uint64_t(rows) * cols > kSptkMaxElements) {
        return SptkStatus::SizeOverflow;
    }
    std::vector<double> d(size_t(rows) * cols);
    for (size_t i = 0; i < d.size(); ++i) {
        d[i] = double(coeffs[i]);
    }
    return phase_space_impl(d, rows, cols, params, out, tail_mask);
}

SptkStatus sptk_phase_space(const float * a, uint32_t rows, uint32_t cols,
                            SptkTransform transform,
                            const SptkPhaseSpaceParams & params,
                            SptkPhaseSpaceDiagnostics * out,
                            uint8_t * tail_mask) {
    if (a == nullptr || out == nullptr || rows == 0 || cols == 0) {
        return SptkStatus::InvalidArgument;
    }
    if (!transform_supported(rows, cols, transform)) {
        return SptkStatus::UnsupportedShape;
    }
    std::vector<double> ahat;
    transform_forward_d(a, rows, cols, transform, ahat);
    return phase_space_impl(ahat, rows, cols, params, out, tail_mask);
}

// -----------------------------------------------------------------------------
// Public: water-filling
// -----------------------------------------------------------------------------

SptkStatus sptk_reverse_waterfill(const SptkAllocGroup * groups,
                                  size_t n_groups, double total_bits,
                                  uint8_t b_min, uint8_t b_max,
                                  uint8_t * bits_out,
                                  double * nu_out, double * used_bits_out) {
    if (groups == nullptr || bits_out == nullptr || n_groups == 0 ||
        !std::isfinite(total_bits) || total_bits < 0.0 || b_min > b_max ||
        b_max > 32) {
        return SptkStatus::InvalidArgument;
    }
    double min_bits = 0.0, max_bits = 0.0;
    bool any_variance = false;
    double max_wv = 0.0;
    for (size_t g = 0; g < n_groups; ++g) {
        if (!std::isfinite(groups[g].variance) || groups[g].variance < 0.0 ||
            !std::isfinite(groups[g].weight) || groups[g].weight < 0.0 ||
            groups[g].size == 0) {
            return SptkStatus::InvalidArgument;
        }
        min_bits += double(groups[g].size) * b_min;
        max_bits += double(groups[g].size) * b_max;
        if (groups[g].variance > 0.0 && groups[g].weight > 0.0) {
            any_variance = true;
            max_wv = std::max(max_wv, groups[g].weight * groups[g].variance);
        }
    }
    if (total_bits < min_bits - 1e-9) {
        return SptkStatus::ErrorBudgetUnsatisfiable;
    }
    if (!any_variance) {
        for (size_t g = 0; g < n_groups; ++g) {
            bits_out[g] = b_min;
        }
        if (nu_out) *nu_out = 0.0;
        if (used_bits_out) *used_bits_out = min_bits;
        return SptkStatus::Ok;
    }
    // Bisection on log(nu): sum n_g b_g(nu) is non-increasing in nu.
    double lo = -80.0, hi = 80.0; // log2 domain
    double nu = 0.0;
    for (int it = 0; it < 200; ++it) {
        const double mid = 0.5 * (lo + hi);
        const double lognu = mid;
        double sum = 0.0;
        for (size_t g = 0; g < n_groups; ++g) {
            const double wv = groups[g].weight * groups[g].variance;
            double b = b_min;
            if (wv > 0.0) {
                const double l2 = std::log2(wv) - lognu;
                b = std::min<double>(b_max, std::max<double>(b_min, 0.5 * l2));
            }
            sum += double(groups[g].size) * b;
        }
        if (sum > total_bits) {
            lo = mid;
        } else {
            hi = mid;
        }
        nu = std::exp2(mid);
    }
    nu = std::exp2(0.5 * (lo + hi));
    // Floor the continuous solution, then greedy integer refinement.
    std::vector<uint8_t> bits(n_groups, 0);
    double used = 0.0;
    for (size_t g = 0; g < n_groups; ++g) {
        const double wv = groups[g].weight * groups[g].variance;
        double b = b_min;
        if (wv > 0.0 && nu > 0.0) {
            b = std::min<double>(b_max, std::max<double>(b_min, 0.5 * std::log2(wv / nu)));
        }
        const uint8_t bi = static_cast<uint8_t>(std::floor(b + 1e-9));
        bits[g] = std::min<uint8_t>(std::max<uint8_t>(bi, b_min), b_max);
        used += double(groups[g].size) * bits[g];
    }
    while (true) {
        double best_gain = 0.0;
        size_t best = n_groups;
        for (size_t g = 0; g < n_groups; ++g) {
            if (bits[g] >= b_max) {
                continue;
            }
            const double wv = groups[g].weight * groups[g].variance;
            if (!(wv > 0.0)) {
                continue;
            }
            const double gain = 0.75 * wv * std::exp2(-2.0 * double(bits[g]));
            if (gain > best_gain || (gain == best_gain && best == n_groups)) {
                best_gain = gain;
                best = g;
            }
        }
        if (best == n_groups) {
            break;
        }
        if (used + double(groups[best].size) > total_bits + 1e-9) {
            break;
        }
        bits[best] = static_cast<uint8_t>(bits[best] + 1u);
        used += double(groups[best].size);
    }
    for (size_t g = 0; g < n_groups; ++g) {
        bits_out[g] = bits[g];
    }
    if (nu_out) *nu_out = nu;
    if (used_bits_out) *used_bits_out = used;
    return SptkStatus::Ok;
}

// -----------------------------------------------------------------------------
// Public: monodromy / subharmonic detector
// -----------------------------------------------------------------------------

SptkMonodromyResult sptk_monodromy(const double * profiles, uint32_t period,
                                   uint32_t stages, double eta) {
    SptkMonodromyResult res;
    res.period = period;
    res.stages = stages;
    if (profiles == nullptr || period == 0 || stages == 0 ||
        !std::isfinite(eta)) {
        return res;
    }
    std::vector<double> mu(stages, 1.0);
    for (uint32_t s = 0; s < stages; ++s) {
        double prod = 1.0;
        for (uint32_t l = 0; l < period; ++l) {
            prod *= (1.0 + eta * profiles[size_t(l) * stages + s]);
        }
        mu[s] = prod;
    }
    res.rho = 0.0;
    res.min_plus_one = std::numeric_limits<double>::infinity();
    for (double m : mu) {
        res.rho = std::max(res.rho, std::fabs(m));
        res.min_plus_one = std::min(res.min_plus_one, std::fabs(m + 1.0));
    }
    res.stable = res.rho <= 1.0 + 1e-6 && res.min_plus_one >= 0.15;
    return res;
}

double sptk_subharmonic_fraction(const double * sequence, size_t n,
                                uint32_t period) {
    if (sequence == nullptr || n < period || period < 2 || (period & 1u) != 0) {
        return 0.0;
    }
    double total = 0.0;
    double half = 0.0;
    for (uint32_t k = 1; k < period; ++k) {
        double re = 0.0, im = 0.0;
        for (size_t t = 0; t < n; ++t) {
            const double ang = 2.0 * kPi * double(k) * double(t) / double(period);
            re += sequence[t] * std::cos(ang);
            im -= sequence[t] * std::sin(ang);
        }
        const double mag2 = re * re + im * im;
        total += mag2;
        if (k == period / 2) {
            half = mag2;
        }
    }
    return (total > 0.0) ? half / total : 0.0;
}

// -----------------------------------------------------------------------------
// Public: attention bound
// -----------------------------------------------------------------------------

SptkStatus sptk_attention_bound(const float * q, const float * k,
                                const float * k_hat, uint32_t tokens,
                                uint32_t dim, SptkAttentionBound * out) {
    if (q == nullptr || k == nullptr || k_hat == nullptr || out == nullptr ||
        tokens == 0 || dim == 0) {
        return SptkStatus::InvalidArgument;
    }
    double qn = 0.0;
    for (uint32_t j = 0; j < dim; ++j) {
        if (!std::isfinite(q[j])) return SptkStatus::NonFiniteInput;
        qn += double(q[j]) * q[j];
    }
    qn = std::sqrt(qn);
    double delta = 0.0;
    double rel = 0.0;
    for (uint32_t t = 0; t < tokens; ++t) {
        double dk2 = 0.0, k2 = 0.0, dot = 0.0;
        for (uint32_t j = 0; j < dim; ++j) {
            const double kk = k[size_t(t) * dim + j];
            const double kh = k_hat[size_t(t) * dim + j];
            if (!std::isfinite(kk) || !std::isfinite(kh)) {
                return SptkStatus::NonFiniteInput;
            }
            const double d = kh - kk;
            dk2 += d * d;
            k2 += kk * kk;
            dot += double(q[j]) * d;
        }
        delta = std::max(delta, std::fabs(dot));
        if (k2 > 0.0) {
            rel = std::max(rel, std::sqrt(dk2 / k2));
        }
    }
    out->delta = delta;
    out->rel_key_error = rel;
    out->kl_bound = 0.5 * delta * delta;
    out->tv_bound = std::sqrt(0.5 * out->kl_bound);
    out->l1_bound = std::sqrt(2.0 * out->kl_bound);
    (void)qn;
    return SptkStatus::Ok;
}

SptkStatus sptk_attention_kl(const float * q, const float * k,
                             const float * k_hat, uint32_t tokens,
                             uint32_t dim, double * kl_out) {
    if (q == nullptr || k == nullptr || k_hat == nullptr || kl_out == nullptr ||
        tokens == 0 || dim == 0) {
        return SptkStatus::InvalidArgument;
    }
    std::vector<double> z(tokens), zh(tokens);
    double zmax = -std::numeric_limits<double>::infinity();
    double zhmax = zmax;
    for (uint32_t t = 0; t < tokens; ++t) {
        double a = 0.0, b = 0.0;
        for (uint32_t j = 0; j < dim; ++j) {
            a += double(q[j]) * k[size_t(t) * dim + j];
            b += double(q[j]) * k_hat[size_t(t) * dim + j];
        }
        if (!std::isfinite(a) || !std::isfinite(b)) {
            return SptkStatus::NonFiniteInput;
        }
        z[t] = a;
        zh[t] = b;
        zmax = std::max(zmax, a);
        zhmax = std::max(zhmax, b);
    }
    double sz = 0.0, szh = 0.0;
    for (uint32_t t = 0; t < tokens; ++t) {
        sz += std::exp(z[t] - zmax);
        szh += std::exp(zh[t] - zhmax);
    }
    double kl = 0.0;
    for (uint32_t t = 0; t < tokens; ++t) {
        const double lp = (z[t] - zmax) - std::log(sz);
        const double lq = (zh[t] - zhmax) - std::log(szh);
        const double p = std::exp(lp);
        if (p > 0.0) {
            kl += p * (lp - lq);
        }
    }
    *kl_out = std::max(0.0, kl);
    return SptkStatus::Ok;
}

// -----------------------------------------------------------------------------
// Public: hashing
// -----------------------------------------------------------------------------

uint64_t sptk_fnv1a64(const uint8_t * data, size_t len) noexcept {
    return fnv1a64(data, len);
}

void sptk_sha256(const uint8_t * data, size_t len, uint8_t out[32]) {
    sha256_bytes(data, len, out);
}

std::string sptk_sha256_hex(const void * data, size_t len) {
    uint8_t digest[32];
    sha256_bytes(static_cast<const uint8_t *>(data), len, digest);
    return hex32(digest);
}

std::string sptk_digest_hex(const uint8_t digest[32]) {
    return hex32(digest);
}

// -----------------------------------------------------------------------------
// Public: encode / decode
// -----------------------------------------------------------------------------

SptkStatus sptk_encode(const float * a, uint32_t rows, uint32_t cols,
                       const SptkConfig & cfg, std::vector<uint8_t> & wire,
                       SptkStats * stats) {
    wire.clear();
    if (stats) {
        *stats = SptkStats{};
    }
    auto fail = [&](SptkStatus s) {
        if (stats) {
            stats->status = s;
        }
        wire.clear();
        return s;
    };
    if (a == nullptr || rows == 0 || cols == 0) {
        return fail(SptkStatus::InvalidArgument);
    }
    if (rows > kSptkMaxRows || cols > kSptkMaxCols) {
        return fail(SptkStatus::SizeOverflow);
    }
    const uint64_t elems64 = uint64_t(rows) * cols;
    if (elems64 > kSptkMaxElements) {
        return fail(SptkStatus::SizeOverflow);
    }
    for (size_t i = 0; i < size_t(elems64); ++i) {
        if (!std::isfinite(a[i])) {
            return fail(SptkStatus::NonFiniteInput);
        }
    }
    std::string reason;
    if (!sptk_config_valid(cfg, &reason)) {
        return fail(SptkStatus::InvalidConfig);
    }

    EncodedBlock raw;
    if (build_raw_wire(a, rows, cols, cfg, cfg.search, raw) != SptkStatus::Ok) {
        return fail(SptkStatus::AllocationFailed);
    }

    // Candidate grid (bounded, deterministic).
    std::vector<Candidate> cands;
    auto push = [&cands](const Candidate & c) {
        for (const Candidate & e : cands) {
            if (e.transform == c.transform && e.lattice == c.lattice &&
                e.rank == c.rank && e.bits == c.bits && e.ef == c.ef) {
                return;
            }
        }
        cands.push_back(c);
    };
    const SptkLattice lat0 = (cfg.lattice == SptkLattice::Auto) ? SptkLattice::E8 : cfg.lattice;
    const SptkLattice lat1 = (cfg.lattice == SptkLattice::Auto) ? SptkLattice::D4 : cfg.lattice;
    const uint8_t bits_lo = static_cast<uint8_t>(std::max<int>(2, int(cfg.avg_bits) - 2));
    const uint8_t bits_hi = static_cast<uint8_t>(std::min<int>(kSptkMaxCoordBits, int(cfg.avg_bits) + 2));
    const uint32_t rank_candidates[2] = {0, cfg.base_rank};
    const SptkTransform tr_candidates[2] = {
        cfg.transform,
        cfg.search ? SptkTransform::Identity : cfg.transform};
    const SptkLattice lat_candidates[2] = {lat0, lat1};
    const uint8_t bit_candidates[3] = {cfg.avg_bits, bits_lo, bits_hi};
    // Primary candidate first, then the grid.
    push(Candidate{cfg.transform, lat0, cfg.base_rank, cfg.avg_bits, cfg.error_feedback});
    for (uint8_t b : bit_candidates) {
        for (uint32_t rk : rank_candidates) {
            for (int ti = 0; ti < 2; ++ti) {
                for (int li = 0; li < 2; ++li) {
                    if (!cfg.search && (b != cfg.avg_bits || rk != cfg.base_rank ||
                                        ti != 0 || li != 0)) {
                        continue;
                    }
                    push(Candidate{tr_candidates[ti], lat_candidates[li], rk, b,
                                   cfg.error_feedback});
                    if (cands.size() >= kSptkMaxSearchCandidates) {
                        break;
                    }
                }
                if (cands.size() >= kSptkMaxSearchCandidates) break;
            }
            if (cands.size() >= kSptkMaxSearchCandidates) break;
        }
        if (cands.size() >= kSptkMaxSearchCandidates) break;
    }

    bool have_best = false;
    EncodedBlock best;
    Candidate best_cand;
    for (const Candidate & cand : cands) {
        EncodedBlock enc;
        const SptkStatus s = encode_candidate(a, rows, cols, cfg, cand, enc);
        if (s != SptkStatus::Ok) {
            continue;
        }
        if (!enc.stats.certificate_satisfied) {
            continue;
        }
        if (enc.stats.rel_frobenius_error > cfg.max_rel_error + 1e-12) {
            continue;
        }
        if (!have_best || candidate_less(enc, cand, best, best_cand)) {
            best = std::move(enc);
            best_cand = cand;
            have_best = true;
        }
    }

    if (have_best && best.wire.size() < raw.wire.size()) {
        wire = std::move(best.wire);
        if (stats) {
            *stats = best.stats;
        }
        return SptkStatus::Ok;
    }
    if (cfg.lossless_fallback) {
        wire = std::move(raw.wire);
        if (stats) {
            *stats = raw.stats;
        }
        return SptkStatus::Ok;
    }
    return fail(SptkStatus::ErrorBudgetUnsatisfiable);
}

SptkStatus sptk_decode(const uint8_t * wire, size_t wire_len,
                       std::vector<float> & out, SptkStats * stats) {
    out.clear();
    if (stats) {
        *stats = SptkStats{};
    }
    auto fail = [&](SptkStatus s) {
        if (stats) {
            stats->status = s;
        }
        out.clear();
        return s;
    };
    Header hd;
    uint8_t raw_sha[32];
    const SptkStatus hs = parse_header(wire, wire_len, hd, raw_sha);
    if (hs != SptkStatus::Ok) {
        return fail(hs);
    }
    SptkStats st;
    st.rows = hd.rows;
    st.cols = hd.cols;
    st.elements = hd.elements;
    st.transform = SptkTransform(hd.transform);
    st.lattice = SptkLattice(hd.lattice);
    st.group_size = hd.group_size;
    st.groups = hd.num_groups;
    st.base_rank = hd.base_rank;
    st.tail_count = hd.tail_count;
    st.payload_bytes = hd.payload_bytes;
    st.raw_bytes = hd.raw_bytes;
    st.wire_bytes = wire_len;
    st.bits_per_element_all_in = double(wire_len) * 8.0 / double(hd.elements);
    st.compression_ratio = double(hd.raw_bytes) / double(wire_len);
    st.memory_ratio = double(wire_len) / double(hd.raw_bytes);
    st.lossless = (hd.codec == kSptkCodecRaw);
    st.raw_fallback = (hd.flags & kFlagRaw) != 0;
    st.transformed = (hd.flags & kFlagTransform) != 0;
    st.tail_used = (hd.flags & kFlagTail) != 0;
    st.base_used = (hd.flags & kFlagBase) != 0;
    st.ef_used = (hd.flags & kFlagEf) != 0;
    st.rle_used = (hd.flags & kFlagRle) != 0;
    st.search_used = (hd.flags & kFlagSearch) != 0;
    st.avg_bits = double(hd.avg_bits_q8) / 8.0;
    st.certificate = 0.0;
    st.certificate_satisfied = true;
    const SptkStatus ds = decode_payload(wire, wire_len, hd, out, st);
    if (ds != SptkStatus::Ok) {
        return fail(ds);
    }
    st.status = SptkStatus::Ok;
    sha256_bytes(wire, wire_len, st.digest);
    if (stats) {
        *stats = st;
    }
    return SptkStatus::Ok;
}

// -----------------------------------------------------------------------------
// Public: canonical receipt
// -----------------------------------------------------------------------------

std::string sptk_stats_canonical(const SptkStats & stats) {
    char buf[1024];
    const std::string digest = sptk_digest_hex(stats.digest);
    std::snprintf(
        buf, sizeof(buf),
        "SPTK1 rows=%u cols=%u elements=%u codec=%s transform=%s lattice=%s "
        "base_rank=%u tail=%u group=%u groups=%u min_bits=%u max_bits=%u "
        "avg_bits=%.4f raw_bytes=%llu payload_bytes=%llu wire_bytes=%llu "
        "bpw=%.6f ratio=%.6f rel_frob=%.9f mae=%.9f max_abs=%.9f cosine=%.9f "
        "cert=%.9f cert_ok=%d ef_clipped=%u digest=%s",
        stats.rows, stats.cols, stats.elements,
        stats.lossless ? "raw" : "compressed",
        sptk_transform_name(stats.transform),
        sptk_lattice_name(stats.lattice),
        stats.base_rank, stats.tail_count, stats.group_size, stats.groups,
        unsigned(stats.min_bits_used), unsigned(stats.max_bits_used),
        stats.avg_bits,
        static_cast<unsigned long long>(stats.raw_bytes),
        static_cast<unsigned long long>(stats.payload_bytes),
        static_cast<unsigned long long>(stats.wire_bytes),
        stats.bits_per_element_all_in, stats.compression_ratio,
        stats.rel_frobenius_error, stats.mae, stats.max_abs_error,
        stats.cosine, stats.certificate, stats.certificate_satisfied ? 1 : 0,
        stats.ef_clipped_groups, digest.c_str());
    return std::string(buf);
}

} // namespace sptk
} // namespace cyber_llama
