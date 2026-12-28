// Clean-room deterministic learned-dictionary / sparse-coding KV codec.
// Classical CPU numerical code, C++17 standard library only, no quantum claim.

#include "cyber_llama/kv_dictionary_codec.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <numeric>
#include <utility>

namespace cyber_llama {
namespace kvdict {

namespace {

// --- wire constants ----------------------------------------------------------

constexpr uint8_t kDictFlagSvd        = 1u << 0;
constexpr uint8_t kDictFlagKmeans     = 1u << 1;
constexpr uint8_t kDictFlagRefined    = 1u << 2;
constexpr uint8_t kDictFlagNormalized = 1u << 3;
constexpr uint8_t kDictKnownFlags     = kDictFlagSvd | kDictFlagKmeans |
                                        kDictFlagRefined | kDictFlagNormalized;

constexpr uint8_t kCodecFlagDictEmbedded = 1u << 0;
constexpr uint8_t kRawRecordHeader       = 0x80u;
constexpr size_t  kSparsePrefixBytes     = 6;
constexpr size_t  kRawPrefixBytes        = 1;
constexpr uint16_t kF16MaxFinite         = 0x7BFFu;

constexpr uint64_t kFnvOffsetBasis = 14695981039346656037ULL;
constexpr uint64_t kFnvPrime       = 1099511628211ULL;

constexpr double kEps = 1e-30;

// --- little-endian helpers ---------------------------------------------------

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

void push_f32(std::vector<uint8_t> & b, float f) {
    uint32_t bits = 0;
    static_assert(sizeof(bits) == sizeof(f), "float must be 32-bit");
    std::memcpy(&bits, &f, sizeof(bits));
    push_u32(b, bits);
}

uint32_t f32_to_bits(float f) {
    uint32_t bits = 0;
    std::memcpy(&bits, &f, sizeof(bits));
    return bits;
}

float bits_to_f32(uint32_t bits) {
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(bits));
    return f;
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
    return bits_to_f32(read_u32(p));
}

// --- FNV-1a 64 ---------------------------------------------------------------

uint64_t fnv1a_update(uint64_t h, const uint8_t * data, size_t len) {
    for (size_t i = 0; i < len; ++i) {
        h ^= static_cast<uint64_t>(data[i]);
        h *= kFnvPrime;
    }
    return h;
}

// --- self-contained FIPS 180-4 SHA-256 --------------------------------------

void sha256_compress(uint32_t h[8], const uint8_t block[64]) {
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
        0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
    };

    uint32_t w[64];
    for (int i = 0; i < 16; ++i) {
        w[i] = (static_cast<uint32_t>(block[4 * i]) << 24) |
               (static_cast<uint32_t>(block[4 * i + 1]) << 16) |
               (static_cast<uint32_t>(block[4 * i + 2]) << 8) |
               static_cast<uint32_t>(block[4 * i + 3]);
    }
    for (int i = 16; i < 64; ++i) {
        const uint32_t s0 = (w[i - 15] >> 7 | w[i - 15] << 25) ^
                            (w[i - 15] >> 18 | w[i - 15] << 14) ^
                            (w[i - 15] >> 3);
        const uint32_t s1 = (w[i - 2] >> 17 | w[i - 2] << 15) ^
                            (w[i - 2] >> 19 | w[i - 2] << 13) ^
                            (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }

    uint32_t a = h[0], b = h[1], c = h[2], d = h[3];
    uint32_t e = h[4], f = h[5], g = h[6], hh = h[7];
    for (int i = 0; i < 64; ++i) {
        const uint32_t s1 = (e >> 6 | e << 26) ^ (e >> 11 | e << 21) ^
                            (e >> 25 | e << 7);
        const uint32_t ch = (e & f) ^ (~e & g);
        const uint32_t t1 = hh + s1 + ch + k[i] + w[i];
        const uint32_t s0 = (a >> 2 | a << 30) ^ (a >> 13 | a << 19) ^
                            (a >> 22 | a << 10);
        const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        const uint32_t t2 = s0 + maj;
        hh = g;
        g = f;
        f = e;
        e = d + t1;
        d = c;
        c = b;
        b = a;
        a = t1 + t2;
    }
    h[0] += a; h[1] += b; h[2] += c; h[3] += d;
    h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
}

void sha256_update_state(uint32_t h[8], const uint8_t * data, size_t len,
                         uint8_t tail[64], size_t & tail_len,
                         uint64_t & total_len) {
    total_len += static_cast<uint64_t>(len);
    while (len > 0) {
        const size_t take = std::min<size_t>(len, 64 - tail_len);
        std::memcpy(tail + tail_len, data, take);
        tail_len += take;
        data += take;
        len -= take;
        if (tail_len == 64) {
            sha256_compress(h, tail);
            tail_len = 0;
        }
    }
}

void sha256_finalize(uint32_t h[8], uint8_t tail[64], size_t tail_len,
                     uint64_t total_len, uint8_t out[32]) {
    const uint64_t bit_len = total_len * 8ULL;
    const uint8_t pad = 0x80u;
    sha256_update_state(h, &pad, 1, tail, tail_len, total_len);
    const uint8_t zero = 0;
    while (tail_len != 56) {
        sha256_update_state(h, &zero, 1, tail, tail_len, total_len);
    }
    uint8_t len_bytes[8];
    for (int i = 0; i < 8; ++i) {
        len_bytes[i] =
            static_cast<uint8_t>((bit_len >> (56 - 8 * i)) & 0xFFu);
    }
    sha256_update_state(h, len_bytes, 8, tail, tail_len, total_len);
    for (int i = 0; i < 8; ++i) {
        const uint32_t v = h[i];
        out[4 * i + 0] = static_cast<uint8_t>((v >> 24) & 0xFFu);
        out[4 * i + 1] = static_cast<uint8_t>((v >> 16) & 0xFFu);
        out[4 * i + 2] = static_cast<uint8_t>((v >> 8) & 0xFFu);
        out[4 * i + 3] = static_cast<uint8_t>(v & 0xFFu);
    }
}

void sha256_two_parts(const uint8_t * a, size_t na, const uint8_t * b,
                      size_t nb, uint8_t out[32]) {
    uint32_t h[8] = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u
    };
    uint8_t tail[64] = {};
    size_t tail_len = 0;
    uint64_t total_len = 0;
    if (na > 0 && a != nullptr) {
        sha256_update_state(h, a, na, tail, tail_len, total_len);
    }
    if (nb > 0 && b != nullptr) {
        sha256_update_state(h, b, nb, tail, tail_len, total_len);
    }
    sha256_finalize(h, tail, tail_len, total_len, out);
}

// --- IEEE-754 binary16 conversion (deterministic, clamped finite) ------------

uint16_t f32_to_f16(float f) {
    const uint32_t bits = f32_to_bits(f);
    const uint16_t sign = static_cast<uint16_t>((bits >> 16) & 0x8000u);
    const uint32_t exp = (bits >> 23) & 0xFFu;
    uint32_t mant = bits & 0x7FFFFFu;
    if (exp == 0xFFu) {
        return static_cast<uint16_t>(sign | kF16MaxFinite);
    }
    int32_t e = static_cast<int32_t>(exp) - 127 + 15;
    if (e >= 31) {
        return static_cast<uint16_t>(sign | kF16MaxFinite);
    }
    if (e <= 0) {
        if (e < -10) {
            return sign;
        }
        mant |= 0x800000u;
        const uint32_t shift = static_cast<uint32_t>(14 - e);
        const uint32_t half = 1u << (shift - 1);
        uint32_t m = mant >> shift;
        const uint32_t rem = mant & ((1u << shift) - 1u);
        if (rem > half || (rem == half && (m & 1u) != 0u)) {
            ++m;
        }
        return static_cast<uint16_t>(sign | static_cast<uint16_t>(m));
    }
    uint32_t m = mant >> 13;
    const uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (m & 1u) != 0u)) {
        ++m;
        if (m == 1024u) {
            m = 0;
            ++e;
            if (e >= 31) {
                return static_cast<uint16_t>(sign | kF16MaxFinite);
            }
        }
    }
    return static_cast<uint16_t>(sign |
                                 (static_cast<uint16_t>(e) << 10) |
                                 static_cast<uint16_t>(m));
}

float f16_to_f32(uint16_t h) {
    const uint32_t sign = (static_cast<uint32_t>(h & 0x8000u)) << 16;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x3FFu;
    uint32_t out = 0;
    if (exp == 0) {
        if (mant == 0) {
            out = sign;
        } else {
            int32_t e = -14;
            while ((mant & 0x400u) == 0u) {
                mant <<= 1;
                --e;
            }
            mant &= 0x3FFu;
            out = sign | (static_cast<uint32_t>(e + 127) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        out = sign | 0x7F800000u | (mant << 13);
    } else {
        out = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    return bits_to_f32(out);
}

// --- bit packing -------------------------------------------------------------

struct BitPacker {
    std::vector<uint8_t> bytes;
    uint8_t cur = 0;
    int used = 0;

    void push(uint32_t value, uint32_t nbits) {
        for (uint32_t i = 0; i < nbits; ++i) {
            const uint8_t bit = static_cast<uint8_t>((value >> i) & 1u);
            cur = static_cast<uint8_t>(cur | (bit << used));
            ++used;
            if (used == 8) {
                bytes.push_back(cur);
                cur = 0;
                used = 0;
            }
        }
    }

    void finish() {
        if (used > 0) {
            bytes.push_back(cur);
            cur = 0;
            used = 0;
        }
    }
};

struct BitReader {
    const uint8_t * data = nullptr;
    size_t total_bits = 0;
    size_t pos = 0;

    bool read(uint32_t nbits, uint32_t & out) {
        if (nbits == 0) {
            out = 0;
            return true;
        }
        if (nbits > 32 || pos + nbits > total_bits) {
            return false;
        }
        uint32_t value = 0;
        for (uint32_t i = 0; i < nbits; ++i) {
            const size_t bitpos = pos + i;
            const uint32_t bit =
                static_cast<uint32_t>((data[bitpos >> 3] >> (bitpos & 7)) & 1u);
            value |= bit << i;
        }
        pos += nbits;
        out = value;
        return true;
    }

    bool remaining_padding_zero() const {
        for (size_t bit = pos; bit < total_bits; ++bit) {
            if (((data[bit >> 3] >> (bit & 7)) & 1u) != 0u) {
                return false;
            }
        }
        return true;
    }
};

uint32_t ceil_log2_u32(uint32_t n) {
    if (n <= 1) {
        return 0;
    }
    uint32_t bits = 0;
    uint32_t v = n - 1;
    while (v > 0) {
        ++bits;
        v >>= 1;
    }
    return bits;
}

uint32_t bits_mask(uint32_t bits) {
    return bits >= 32 ? 0xFFFFFFFFu : ((1u << bits) - 1u);
}

uint32_t encode_twos(int32_t code, uint8_t bits) {
    const int64_t mod = 1LL << bits;
    int64_t v = code;
    if (v < 0) {
        v += mod;
    }
    return static_cast<uint32_t>(v) & bits_mask(bits);
}

int32_t decode_twos(uint32_t raw, uint8_t bits) {
    const uint32_t sign_bit = 1u << (bits - 1);
    if ((raw & sign_bit) != 0u) {
        return static_cast<int32_t>(static_cast<int64_t>(raw) - (1LL << bits));
    }
    return static_cast<int32_t>(raw);
}

// --- numeric helper ----------------------------------------------------------

double round_half_away(double x) {
    if (x >= 0.0) {
        return std::floor(x + 0.5);
    }
    return -std::floor(-x + 0.5);
}

int32_t quantize_signed(double v, double scale, int32_t qmax) {
    if (!(scale > 0.0)) {
        return 0;
    }
    double q = round_half_away(v / scale);
    if (q > static_cast<double>(qmax)) {
        q = static_cast<double>(qmax);
    }
    if (q < -static_cast<double>(qmax)) {
        q = -static_cast<double>(qmax);
    }
    return static_cast<int32_t>(q);
}

// Quantizes a positive scale to binary16 and returns the value the decoder
// will see.  A non-zero max_abs never rounds down to a zero scale.
double make_f16_scale(double max_abs, int32_t qmax, uint16_t & out_h) {
    if (!(max_abs > 0.0) || !(qmax > 0)) {
        out_h = 0;
        return 0.0;
    }
    const double raw = max_abs / static_cast<double>(qmax);
    uint16_t h = f32_to_f16(static_cast<float>(raw));
    if ((h & 0x7FFFu) == 0u) {
        h = 1u;
    }
    out_h = h;
    return static_cast<double>(f16_to_f32(h));
}

// --- linear algebra ----------------------------------------------------------

double dot_vec(const double * a, const double * b, uint32_t n) {
    double s = 0.0;
    for (uint32_t i = 0; i < n; ++i) {
        s += a[i] * b[i];
    }
    return s;
}

// Solves the small symmetric normal equations G c = b using Gauss-Jordan
// elimination with partial pivoting and a tiny ridge.  Deterministic.
bool solve_least_squares(const double * atoms, uint32_t num_atoms, uint32_t dim,
                         const std::vector<uint32_t> & support,
                         const double * x, std::vector<double> & coeff) {
    const size_t t = support.size();
    if (t == 0 || t > 64) {
        return false;
    }
    std::vector<double> a(t * t, 0.0);
    std::vector<double> b(t, 0.0);
    double max_diag = 0.0;
    for (size_t i = 0; i < t; ++i) {
        if (support[i] >= num_atoms) {
            return false;
        }
        const double * ai = atoms + static_cast<size_t>(support[i]) * dim;
        b[i] = dot_vec(ai, x, dim);
        for (size_t j = 0; j < t; ++j) {
            const double * aj = atoms + static_cast<size_t>(support[j]) * dim;
            const double v = dot_vec(ai, aj, dim);
            a[i * t + j] = v;
            if (i == j && v > max_diag) {
                max_diag = v;
            }
        }
    }
    const double ridge = 1e-9 * std::max(1e-12, max_diag);
    for (size_t i = 0; i < t; ++i) {
        a[i * t + i] += ridge;
    }
    for (size_t col = 0; col < t; ++col) {
        size_t pivot = col;
        double best = std::fabs(a[col * t + col]);
        for (size_t row = col + 1; row < t; ++row) {
            const double v = std::fabs(a[row * t + col]);
            if (v > best) {
                best = v;
                pivot = row;
            }
        }
        if (!(best > 1e-18)) {
            return false;
        }
        if (pivot != col) {
            for (size_t j = 0; j < t; ++j) {
                std::swap(a[col * t + j], a[pivot * t + j]);
            }
            std::swap(b[col], b[pivot]);
        }
        const double piv = a[col * t + col];
        for (size_t j = col; j < t; ++j) {
            a[col * t + j] /= piv;
        }
        b[col] /= piv;
        for (size_t row = 0; row < t; ++row) {
            if (row == col) {
                continue;
            }
            const double factor = a[row * t + col];
            if (factor == 0.0) {
                continue;
            }
            for (size_t j = col; j < t; ++j) {
                a[row * t + j] -= factor * a[col * t + j];
            }
            b[row] -= factor * b[col];
        }
    }
    coeff.assign(b.begin(), b.end());
    return true;
}

void compute_residual(const double * atoms, uint32_t dim,
                      const std::vector<uint32_t> & support,
                      const std::vector<double> & coeff,
                      const double * x, std::vector<double> & residual) {
    residual.assign(x, x + dim);
    for (size_t j = 0; j < support.size(); ++j) {
        const double * atom = atoms + static_cast<size_t>(support[j]) * dim;
        const double c = coeff[j];
        for (uint32_t i = 0; i < dim; ++i) {
            residual[i] -= c * atom[i];
        }
    }
}

// Deterministic bounded OMP.  Returns support and coefficients for the final
// support; also reports the number of iterations performed.
bool omp_unquantized(const double * atoms, uint32_t num_atoms, uint32_t dim,
                     const double * x, uint32_t max_sparse_atoms,
                     std::vector<uint32_t> & support,
                     std::vector<double> & coeff,
                     std::vector<double> * residual_out = nullptr) {
    support.clear();
    coeff.clear();
    if (num_atoms == 0 || dim == 0) {
        return false;
    }
    std::vector<uint8_t> selected(num_atoms, 0);
    std::vector<double> residual(x, x + dim);
    double norm_x2 = dot_vec(x, x, dim);
    const uint32_t cap = std::min(max_sparse_atoms, num_atoms);
    for (uint32_t iter = 0; iter < cap; ++iter) {
        uint32_t best_idx = 0;
        double best_abs = -1.0;
        bool found = false;
        for (uint32_t k = 0; k < num_atoms; ++k) {
            if (selected[k] != 0) {
                continue;
            }
            const double * atom = atoms + static_cast<size_t>(k) * dim;
            const double v = std::fabs(dot_vec(atom, residual.data(), dim));
            if (!found || v > best_abs) {
                found = true;
                best_abs = v;
                best_idx = k;
            }
        }
        if (!found) {
            break;
        }
        selected[best_idx] = 1;
        support.push_back(best_idx);
        std::vector<double> new_coeff;
        if (!solve_least_squares(atoms, num_atoms, dim, support, x, new_coeff)) {
            support.pop_back();
            selected[best_idx] = 0;
            break;
        }
        coeff = new_coeff;
        compute_residual(atoms, dim, support, coeff, x, residual);
        if (dot_vec(residual.data(), residual.data(), dim) <=
            1e-28 * std::max(1.0, norm_x2)) {
            break;
        }
    }
    if (residual_out != nullptr) {
        *residual_out = residual;
    }
    return !support.empty();
}

// --- deterministic symmetric Jacobi eigen-decomposition ----------------------

void jacobi_eigen(const std::vector<double> & matrix, uint32_t n,
                  std::vector<double> & evals, std::vector<double> & evecs) {
    std::vector<double> a = matrix;
    evecs.assign(static_cast<size_t>(n) * n, 0.0);
    for (uint32_t i = 0; i < n; ++i) {
        evecs[static_cast<size_t>(i) * n + i] = 1.0;
    }
    const uint32_t max_sweeps = 40;
    for (uint32_t sweep = 0; sweep < max_sweeps; ++sweep) {
        double max_off = 0.0;
        for (uint32_t p = 0; p < n; ++p) {
            for (uint32_t q = p + 1; q < n; ++q) {
                const double v = std::fabs(a[static_cast<size_t>(p) * n + q]);
                if (v > max_off) {
                    max_off = v;
                }
            }
        }
        if (!(max_off > 1e-13)) {
            break;
        }
        for (uint32_t p = 0; p < n; ++p) {
            for (uint32_t q = p + 1; q < n; ++q) {
                const double apq = a[static_cast<size_t>(p) * n + q];
                if (std::fabs(apq) <= 1e-18) {
                    continue;
                }
                const double app = a[static_cast<size_t>(p) * n + p];
                const double aqq = a[static_cast<size_t>(q) * n + q];
                const double theta = 0.5 * (aqq - app) / apq;
                double t = 1.0 / (std::fabs(theta) +
                                  std::sqrt(theta * theta + 1.0));
                if (theta < 0.0) {
                    t = -t;
                }
                const double c = 1.0 / std::sqrt(t * t + 1.0);
                const double s = t * c;
                const double tau = s / (1.0 + c);
                const double h = t * apq;
                a[static_cast<size_t>(p) * n + p] = app - h;
                a[static_cast<size_t>(q) * n + q] = aqq + h;
                a[static_cast<size_t>(p) * n + q] = 0.0;
                a[static_cast<size_t>(q) * n + p] = 0.0;
                for (uint32_t j = 0; j < n; ++j) {
                    if (j == p || j == q) {
                        continue;
                    }
                    const double g = a[static_cast<size_t>(j) * n + p];
                    const double hh = a[static_cast<size_t>(j) * n + q];
                    const double new_g = g - s * (hh + g * tau);
                    const double new_h = hh + s * (g - hh * tau);
                    a[static_cast<size_t>(j) * n + p] = new_g;
                    a[static_cast<size_t>(p) * n + j] = new_g;
                    a[static_cast<size_t>(j) * n + q] = new_h;
                    a[static_cast<size_t>(q) * n + j] = new_h;
                }
                for (uint32_t j = 0; j < n; ++j) {
                    const double g = evecs[static_cast<size_t>(j) * n + p];
                    const double hh = evecs[static_cast<size_t>(j) * n + q];
                    evecs[static_cast<size_t>(j) * n + p] =
                        g - s * (hh + g * tau);
                    evecs[static_cast<size_t>(j) * n + q] =
                        hh + s * (g - hh * tau);
                }
            }
        }
    }
    evals.assign(n, 0.0);
    for (uint32_t i = 0; i < n; ++i) {
        evals[i] = a[static_cast<size_t>(i) * n + i];
    }
}

// --- dictionary atom helpers -------------------------------------------------

double atom_norm2(const double * a, uint32_t dim) {
    return dot_vec(a, a, dim);
}

void canonicalize_vector(std::vector<double> & v) {
    // Deterministic sign: largest-magnitude component (first on ties) > 0.
    size_t best = 0;
    double best_abs = -1.0;
    for (size_t i = 0; i < v.size(); ++i) {
        const double a = std::fabs(v[i]);
        if (a > best_abs) {
            best_abs = a;
            best = i;
        }
    }
    if (best < v.size() && v[best] < 0.0) {
        for (double & x : v) {
            x = -x;
        }
    }
}

bool normalize_vector(std::vector<double> & v, uint32_t dim) {
    const double n2 = atom_norm2(v.data(), dim);
    if (!(n2 > 0.0) || !std::isfinite(n2)) {
        return false;
    }
    const double inv = 1.0 / std::sqrt(n2);
    for (double & x : v) {
        x *= inv;
    }
    return true;
}

double cosine_abs(const std::vector<double> & a, const std::vector<double> & b,
                  uint32_t dim) {
    const double na2 = atom_norm2(a.data(), dim);
    const double nb2 = atom_norm2(b.data(), dim);
    if (!(na2 > 0.0) || !(nb2 > 0.0)) {
        return 0.0;
    }
    const double d = std::fabs(dot_vec(a.data(), b.data(), dim));
    return d / std::sqrt(na2 * nb2);
}

// Appends atoms to `out` respecting count cap and optional de-duplication.
void append_atoms(std::vector<std::vector<double>> & out,
                  const std::vector<std::vector<double>> & candidates,
                  uint32_t max_atoms, uint32_t dim, bool normalize,
                  bool deduplicate, double min_energy,
                  uint32_t * added_count = nullptr) {
    uint32_t added = 0;
    for (const std::vector<double> & cand : candidates) {
        if (out.size() >= max_atoms) {
            break;
        }
        std::vector<double> v = cand;
        const double n2 = atom_norm2(v.data(), dim);
        if (!(n2 > min_energy) || !std::isfinite(n2)) {
            continue;
        }
        if (normalize) {
            if (!normalize_vector(v, dim)) {
                continue;
            }
        }
        canonicalize_vector(v);
        bool dup = false;
        if (deduplicate) {
            for (const std::vector<double> & e : out) {
                if (cosine_abs(v, e, dim) > 1.0 - 1e-6) {
                    dup = true;
                    break;
                }
            }
        }
        if (dup) {
            continue;
        }
        // If not normalizing, canonical sign still applies.
        out.push_back(std::move(v));
        ++added;
    }
    if (added_count != nullptr) {
        *added_count = added;
    }
}

// Solves A * X = B for X (K x cols), A is K x K.  Deterministic Gauss-Jordan
// with partial pivoting.
bool solve_multi_linear(uint32_t k, uint32_t cols, std::vector<double> a,
                        const std::vector<double> & b, std::vector<double> & x) {
    if (k == 0) {
        return false;
    }
    // Work on augmented [A | B].
    const uint32_t width = k + cols;
    std::vector<double> aug(static_cast<size_t>(k) * width, 0.0);
    for (uint32_t r = 0; r < k; ++r) {
        for (uint32_t c = 0; c < k; ++c) {
            aug[static_cast<size_t>(r) * width + c] =
                a[static_cast<size_t>(r) * k + c];
        }
        for (uint32_t c = 0; c < cols; ++c) {
            aug[static_cast<size_t>(r) * width + k + c] =
                b[static_cast<size_t>(r) * cols + c];
        }
    }
    for (uint32_t col = 0; col < k; ++col) {
        uint32_t pivot = col;
        double best = std::fabs(aug[static_cast<size_t>(col) * width + col]);
        for (uint32_t r = col + 1; r < k; ++r) {
            const double v = std::fabs(aug[static_cast<size_t>(r) * width + col]);
            if (v > best) {
                best = v;
                pivot = r;
            }
        }
        if (!(best > 1e-14)) {
            return false;
        }
        if (pivot != col) {
            for (uint32_t c = 0; c < width; ++c) {
                std::swap(aug[static_cast<size_t>(col) * width + c],
                          aug[static_cast<size_t>(pivot) * width + c]);
            }
        }
        const double piv = aug[static_cast<size_t>(col) * width + col];
        for (uint32_t c = col; c < width; ++c) {
            aug[static_cast<size_t>(col) * width + c] /= piv;
        }
        for (uint32_t r = 0; r < k; ++r) {
            if (r == col) {
                continue;
            }
            const double f = aug[static_cast<size_t>(r) * width + col];
            if (f == 0.0) {
                continue;
            }
            for (uint32_t c = col; c < width; ++c) {
                aug[static_cast<size_t>(r) * width + c] -=
                    f * aug[static_cast<size_t>(col) * width + c];
            }
        }
    }
    x.assign(static_cast<size_t>(k) * cols, 0.0);
    for (uint32_t r = 0; r < k; ++r) {
        for (uint32_t c = 0; c < cols; ++c) {
            x[static_cast<size_t>(r) * cols + c] =
                aug[static_cast<size_t>(r) * width + k + c];
        }
    }
    return true;
}

// --- sparse record packing ---------------------------------------------------

struct SparseCandidate {
    bool valid = false;
    uint32_t atom_count = 0;
    uint8_t coeff_bits = 0;
    uint8_t residual_bits = 0;
    std::vector<uint8_t> record;
    double rel_error = 0.0;
    double block_se = 0.0;
    double block_sr = 0.0;
    double block_abs = 0.0;
    double block_max_abs = 0.0;
};

// Pack a sparse record given the dictionary atom count.
std::vector<uint8_t> build_sparse_record(uint32_t num_atoms, uint32_t dim,
                                         const std::vector<uint32_t> & support,
                                         const std::vector<int32_t> & coeff_codes,
                                         const std::vector<int32_t> & res_codes,
                                         uint8_t coeff_bits,
                                         uint8_t residual_bits,
                                         uint16_t coeff_scale_h,
                                         uint16_t residual_scale_h) {
    std::vector<uint8_t> out;
    out.reserve(kSparsePrefixBytes + dim);
    out.push_back(static_cast<uint8_t>(support.size() & 0x3Fu));
    out.push_back(static_cast<uint8_t>((residual_bits << 4) | coeff_bits));
    push_u16(out, coeff_scale_h);
    push_u16(out, residual_scale_h);
    BitPacker bp;
    const uint32_t index_bits = ceil_log2_u32(num_atoms);
    for (uint32_t idx : support) {
        bp.push(idx, index_bits);
    }
    for (int32_t code : coeff_codes) {
        bp.push(encode_twos(code, coeff_bits), coeff_bits);
    }
    for (int32_t code : res_codes) {
        bp.push(encode_twos(code, residual_bits), residual_bits);
    }
    bp.finish();
    out.insert(out.end(), bp.bytes.begin(), bp.bytes.end());
    return out;
}

// --- dictionary blob helpers -------------------------------------------------

KvDictStatus serialize_dictionary_internal(const KvDictDictionary & dict,
                                           std::vector<uint8_t> & wire) {
    if (!kv_dict_dictionary_valid(dict)) {
        return KvDictStatus::InvalidDictionary;
    }
    const uint64_t atoms_count =
        static_cast<uint64_t>(dict.dim) * static_cast<uint64_t>(dict.num_atoms);
    if (atoms_count > kKvDictMaxElements) {
        return KvDictStatus::SizeOverflow;
    }
    const uint64_t atoms_bytes = atoms_count * 4ULL;
    if (atoms_bytes > kKvDictMaxPayloadBytes) {
        return KvDictStatus::SizeOverflow;
    }

    std::vector<uint8_t> header(kKvDictDictHeaderBytes, 0);
    std::memcpy(header.data(), kKvDictDictMagic, 4);
    write_u16(header.data() + 4, kKvDictDictVersion);
    header[6] = kKvDictDictCodec;
    uint8_t flags = 0;
    if (dict.train_svd_atoms_used > 0) {
        flags |= kDictFlagSvd;
    }
    if (dict.train_kmeans_atoms_used > 0) {
        flags |= kDictFlagKmeans;
    }
    if (dict.train_refine_iters_used > 0) {
        flags |= kDictFlagRefined;
    }
    // Verify unit norms to set the normalized flag.
    bool all_unit = true;
    for (uint32_t k = 0; k < dict.num_atoms; ++k) {
        double n2 = 0.0;
        for (uint32_t i = 0; i < dict.dim; ++i) {
            const double v = static_cast<double>(
                dict.atoms[static_cast<size_t>(k) * dict.dim + i]);
            n2 += v * v;
        }
        if (std::fabs(n2 - 1.0) > 1e-4) {
            all_unit = false;
            break;
        }
    }
    if (all_unit) {
        flags |= kDictFlagNormalized;
    }
    header[7] = flags;
    write_u32(header.data() + 8, dict.dim);
    write_u32(header.data() + 12, dict.num_atoms);
    write_u32(header.data() + 16, dict.layer_id);
    write_u32(header.data() + 20, dict.train_max_atoms);
    write_u32(header.data() + 24, dict.train_max_iterations);
    write_u32(header.data() + 28, dict.train_seed);
    write_u32(header.data() + 32, dict.train_svd_atoms_used);
    write_u32(header.data() + 36, dict.train_kmeans_iters_used);
    write_u32(header.data() + 40, dict.train_refine_iters_used);
    write_u32(header.data() + 44, dict.train_kmeans_atoms_used);
    write_u64(header.data() + 48, atoms_bytes);

    std::vector<uint8_t> payload;
    payload.reserve(static_cast<size_t>(atoms_bytes));
    for (float a : dict.atoms) {
        push_f32(payload, a);
    }
    uint64_t checksum = fnv1a_update(kFnvOffsetBasis, header.data(), 56);
    checksum = fnv1a_update(checksum, payload.data(), payload.size());
    write_u64(header.data() + 56, checksum);
    uint8_t digest[32];
    sha256_two_parts(header.data(), 64, payload.data(), payload.size(),
                     digest);
    std::memcpy(header.data() + 64, digest, 32);
    wire.clear();
    wire.reserve(header.size() + payload.size());
    wire.insert(wire.end(), header.begin(), header.end());
    wire.insert(wire.end(), payload.begin(), payload.end());
    return KvDictStatus::Ok;
}

KvDictStatus deserialize_dictionary_internal(const uint8_t * wire,
                                             size_t wire_len,
                                             KvDictDictionary & out) {
    out = KvDictDictionary{};
    if (wire == nullptr) {
        return KvDictStatus::InvalidArgument;
    }
    if (wire_len < kKvDictDictHeaderBytes) {
        return KvDictStatus::TruncatedWire;
    }
    if (std::memcmp(wire, kKvDictDictMagic, 4) != 0) {
        return KvDictStatus::BadMagic;
    }
    if (read_u16(wire + 4) != kKvDictDictVersion) {
        return KvDictStatus::UnsupportedVersion;
    }
    if (wire[6] != kKvDictDictCodec) {
        return KvDictStatus::MalformedPayload;
    }
    if ((wire[7] & static_cast<uint8_t>(~kDictKnownFlags)) != 0u) {
        return KvDictStatus::MalformedPayload;
    }
    const uint32_t dim = read_u32(wire + 8);
    const uint32_t num_atoms = read_u32(wire + 12);
    if (dim == 0 || dim > kKvDictMaxDim) {
        return KvDictStatus::MalformedPayload;
    }
    if (num_atoms == 0 || num_atoms > kKvDictMaxAtoms) {
        return KvDictStatus::MalformedPayload;
    }
    const uint32_t layer_id = read_u32(wire + 16);
    const uint32_t max_atoms = read_u32(wire + 20);
    const uint32_t max_iters = read_u32(wire + 24);
    const uint32_t seed = read_u32(wire + 28);
    const uint32_t svd_used = read_u32(wire + 32);
    const uint32_t kmeans_iters = read_u32(wire + 36);
    const uint32_t refine_iters = read_u32(wire + 40);
    const uint32_t kmeans_atoms_used = read_u32(wire + 44);
    const uint64_t atoms_bytes = read_u64(wire + 48);
    const uint64_t expected_bytes =
        static_cast<uint64_t>(dim) * static_cast<uint64_t>(num_atoms) * 4ULL;
    if (atoms_bytes != expected_bytes || atoms_bytes > kKvDictMaxPayloadBytes) {
        return KvDictStatus::MalformedPayload;
    }
    const uint64_t total = static_cast<uint64_t>(kKvDictDictHeaderBytes) +
                           atoms_bytes;
    if (wire_len < total) {
        return KvDictStatus::TruncatedWire;
    }
    if (wire_len > total) {
        return KvDictStatus::TrailingBytes;
    }
    if (max_atoms == 0 || max_atoms > kKvDictMaxAtoms ||
        max_iters > kKvDictMaxIterations ||
        refine_iters > kKvDictMaxRefineIters ||
        svd_used > max_atoms || kmeans_atoms_used > max_atoms) {
        return KvDictStatus::MalformedPayload;
    }
    const uint8_t * payload = wire + kKvDictDictHeaderBytes;
    const uint64_t checksum =
        fnv1a_update(fnv1a_update(kFnvOffsetBasis, wire, 56), payload,
                     static_cast<size_t>(atoms_bytes));
    if (checksum != read_u64(wire + 56)) {
        return KvDictStatus::ChecksumMismatch;
    }
    uint8_t digest[32];
    sha256_two_parts(wire, 64, payload,
                     static_cast<size_t>(atoms_bytes), digest);
    if (std::memcmp(digest, wire + 64, 32) != 0) {
        return KvDictStatus::DigestMismatch;
    }

    KvDictDictionary dict;
    dict.dim = dim;
    dict.num_atoms = num_atoms;
    dict.layer_id = layer_id;
    dict.train_seed = seed;
    dict.train_max_atoms = max_atoms;
    dict.train_max_iterations = max_iters;
    dict.train_svd_atoms_used = svd_used;
    dict.train_kmeans_atoms_used = kmeans_atoms_used;
    dict.train_kmeans_iters_used = kmeans_iters;
    dict.train_refine_iters_used = refine_iters;
    dict.atoms.resize(static_cast<size_t>(dim) * num_atoms);
    for (size_t i = 0; i < dict.atoms.size(); ++i) {
        const uint32_t bits = read_u32(payload + 4 * i);
        const float v = bits_to_f32(bits);
        if (!std::isfinite(v)) {
            return KvDictStatus::NonFiniteDecoded;
        }
        dict.atoms[i] = v;
    }
    if (!kv_dict_dictionary_valid(dict)) {
        return KvDictStatus::MalformedPayload;
    }
    out = std::move(dict);
    return KvDictStatus::Ok;
}

// --- encode helpers ----------------------------------------------------------

bool finite_floats(const float * data, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(data[i])) {
            return false;
        }
    }
    return true;
}

struct CandidateWorkspace {
    std::vector<double> atoms; // num_atoms * dim, widened from float
    std::vector<double> x;
    std::vector<double> residual;
    std::vector<double> atom_recon;
    std::vector<int32_t> coeff_codes;
    std::vector<int32_t> res_codes;
};

SparseCandidate evaluate_candidate(
    const KvDictDictionary & dict, const KvDictCodecConfig & cfg,
    CandidateWorkspace & ws, const double * x,
    const std::vector<uint32_t> & support,
    const std::vector<double> & coeff, uint8_t residual_bits) {
    SparseCandidate c;
    const uint32_t dim = dict.dim;
    const uint32_t num_atoms = dict.num_atoms;
    const uint32_t t = static_cast<uint32_t>(support.size());
    if (t == 0 || t > num_atoms) {
        return c;
    }
    uint16_t coeff_scale_h = 0;
    uint16_t residual_scale_h = 0;

    double max_coeff = 0.0;
    for (double v : coeff) {
        const double a = std::fabs(v);
        if (a > max_coeff) {
            max_coeff = a;
        }
    }
    const int32_t coeff_qmax =
        (1 << (static_cast<int>(cfg.coefficient_bits) - 1)) - 1;
    const double coeff_scale =
        make_f16_scale(max_coeff, coeff_qmax, coeff_scale_h);
    ws.coeff_codes.resize(t);
    for (uint32_t j = 0; j < t; ++j) {
        ws.coeff_codes[j] =
            quantize_signed(coeff[j], coeff_scale, coeff_qmax);
    }

    // Atom reconstruction using the *quantized* coefficients and float atoms
    // exactly as the decoder will see them.
    ws.atom_recon.assign(dim, 0.0);
    for (uint32_t j = 0; j < t; ++j) {
        const double qc = static_cast<double>(ws.coeff_codes[j]) * coeff_scale;
        const size_t base = static_cast<size_t>(support[j]) * dim;
        for (uint32_t i = 0; i < dim; ++i) {
            ws.atom_recon[i] += qc * static_cast<double>(dict.atoms[base + i]);
        }
    }

    // Residual = original - quantized atom reconstruction.
    double max_res = 0.0;
    ws.residual.resize(dim);
    for (uint32_t i = 0; i < dim; ++i) {
        const double r = static_cast<double>(x[i]) - ws.atom_recon[i];
        ws.residual[i] = r;
        const double a = std::fabs(r);
        if (a > max_res) {
            max_res = a;
        }
    }
    const int32_t res_qmax =
        (1 << (static_cast<int>(residual_bits) - 1)) - 1;
    const double res_scale =
        make_f16_scale(max_res, res_qmax, residual_scale_h);
    ws.res_codes.resize(dim);
    double se = 0.0;
    double sr = 0.0;
    double abs_sum = 0.0;
    double max_abs = 0.0;
    for (uint32_t i = 0; i < dim; ++i) {
        const int32_t code =
            quantize_signed(ws.residual[i], res_scale, res_qmax);
        ws.res_codes[i] = code;
        const double decoded =
            ws.atom_recon[i] +
            static_cast<double>(code) * res_scale;
        float decoded_f = static_cast<float>(decoded);
        if (!std::isfinite(decoded_f)) {
            return c; // candidate invalid; caller may fall back to raw
        }
        const double orig = static_cast<double>(x[i]);
        const double diff = orig - static_cast<double>(decoded_f);
        se += diff * diff;
        sr += orig * orig;
        const double ad = std::fabs(diff);
        abs_sum += ad;
        if (ad > max_abs) {
            max_abs = ad;
        }
    }
    const double rel =
        std::sqrt(se) / std::max(std::sqrt(sr), kEps);
    const uint32_t index_bits = ceil_log2_u32(num_atoms);
    const uint64_t payload_bits =
        static_cast<uint64_t>(t) * (index_bits + cfg.coefficient_bits) +
        static_cast<uint64_t>(dim) * residual_bits;
    const uint64_t record_bytes =
        kSparsePrefixBytes + (payload_bits + 7ULL) / 8ULL;
    if (cfg.max_bits_per_element != 0 &&
        record_bytes * 8ULL >
            static_cast<uint64_t>(cfg.max_bits_per_element) * dim) {
        return c;
    }

    c.valid = true;
    c.atom_count = t;
    c.coeff_bits = cfg.coefficient_bits;
    c.residual_bits = residual_bits;
    c.record = build_sparse_record(
        num_atoms, dim, support, ws.coeff_codes, ws.res_codes,
        cfg.coefficient_bits, residual_bits, coeff_scale_h,
        residual_scale_h);
    c.rel_error = rel;
    c.block_se = se;
    c.block_sr = sr;
    c.block_abs = abs_sum;
    c.block_max_abs = max_abs;
    return c;
}

bool better_candidate(const SparseCandidate & cand,
                      const SparseCandidate & best) {
    if (!cand.valid) {
        return false;
    }
    if (!best.valid) {
        return true;
    }
    if (cand.record.size() != best.record.size()) {
        return cand.record.size() < best.record.size();
    }
    if (cand.rel_error != best.rel_error) {
        return cand.rel_error < best.rel_error;
    }
    if (cand.atom_count != best.atom_count) {
        return cand.atom_count < best.atom_count;
    }
    return cand.residual_bits < best.residual_bits;
}

} // namespace

// =============================================================================
// Status rendering
// =============================================================================

const char * kv_dict_status_reason(KvDictStatus status) noexcept {
    switch (status) {
        case KvDictStatus::Ok:                       return "OK";
        case KvDictStatus::InvalidArgument:          return "NODATA:invalid-argument";
        case KvDictStatus::ConfigInvalid:            return "NODATA:config-invalid";
        case KvDictStatus::InvalidDictionary:        return "NODATA:dictionary-invalid";
        case KvDictStatus::ShapeMismatch:            return "NODATA:shape-mismatch";
        case KvDictStatus::NonFiniteInput:           return "NODATA:nonfinite-input";
        case KvDictStatus::DegenerateTraining:       return "NODATA:degenerate-training";
        case KvDictStatus::SizeOverflow:             return "RED:size-overflow";
        case KvDictStatus::ErrorBudgetUnsatisfiable: return "RED:error-budget-unsatisfiable";
        case KvDictStatus::TruncatedWire:            return "RED:truncated-wire";
        case KvDictStatus::TrailingBytes:            return "RED:trailing-bytes";
        case KvDictStatus::BadMagic:                 return "RED:bad-magic";
        case KvDictStatus::UnsupportedVersion:       return "RED:unsupported-version";
        case KvDictStatus::ChecksumMismatch:         return "RED:checksum-mismatch";
        case KvDictStatus::DigestMismatch:           return "RED:digest-mismatch";
        case KvDictStatus::MalformedPayload:         return "RED:malformed-payload";
        case KvDictStatus::NonFiniteDecoded:         return "RED:nonfinite-decoded";
    }
    return "NODATA:unknown-status";
}

// =============================================================================
// SHA-256 / digest API
// =============================================================================

void kv_dict_sha256_bytes(const uint8_t * data, size_t len, uint8_t out[32]) {
    sha256_two_parts(data, len, nullptr, 0, out);
}

std::string kv_dict_digest_hex(const uint8_t digest[32]) {
    static const char * hex = "0123456789abcdef";
    std::string s;
    s.reserve(64);
    for (int i = 0; i < 32; ++i) {
        s.push_back(hex[(digest[i] >> 4) & 0x0Fu]);
        s.push_back(hex[digest[i] & 0x0Fu]);
    }
    return s;
}

// =============================================================================
// Config / dictionary validation
// =============================================================================

bool kv_dict_train_config_valid(const KvDictTrainConfig & cfg) noexcept {
    if (cfg.max_atoms == 0 || cfg.max_atoms > kKvDictMaxAtoms) {
        return false;
    }
    if (cfg.svd_atoms > cfg.max_atoms || cfg.kmeans_atoms > cfg.max_atoms) {
        return false;
    }
    if (cfg.svd_atoms + cfg.kmeans_atoms == 0) {
        return false;
    }
    if (cfg.svd_atoms + cfg.kmeans_atoms > cfg.max_atoms) {
        return false;
    }
    if (cfg.max_iterations > kKvDictMaxIterations) {
        return false;
    }
    if (cfg.refine_iterations > kKvDictMaxRefineIters) {
        return false;
    }
    if (cfg.max_sparse_atoms == 0 || cfg.max_sparse_atoms > cfg.max_atoms) {
        return false;
    }
    if (cfg.max_train_blocks == 0 ||
        cfg.max_train_blocks > kKvDictMaxTrainBlocks) {
        return false;
    }
    if (!std::isfinite(cfg.min_atom_energy) ||
        !(cfg.min_atom_energy > 0.0) || !(cfg.min_atom_energy < 1.0)) {
        return false;
    }
    return true;
}

bool kv_dict_dictionary_valid(const KvDictDictionary & dict) noexcept {
    if (dict.dim == 0 || dict.dim > kKvDictMaxDim) {
        return false;
    }
    if (dict.num_atoms == 0 || dict.num_atoms > kKvDictMaxAtoms) {
        return false;
    }
    const uint64_t count =
        static_cast<uint64_t>(dict.dim) * static_cast<uint64_t>(dict.num_atoms);
    if (count > kKvDictMaxElements) {
        return false;
    }
    if (dict.atoms.size() != static_cast<size_t>(count)) {
        return false;
    }
    for (uint32_t k = 0; k < dict.num_atoms; ++k) {
        double n2 = 0.0;
        for (uint32_t i = 0; i < dict.dim; ++i) {
            const float v = dict.atoms[static_cast<size_t>(k) * dict.dim + i];
            if (!std::isfinite(v)) {
                return false;
            }
            const double d = static_cast<double>(v);
            n2 += d * d;
        }
        if (!(n2 > 0.0) || !std::isfinite(n2)) {
            return false;
        }
    }
    if (dict.train_max_atoms > kKvDictMaxAtoms) {
        return false;
    }
    if (dict.train_max_iterations > kKvDictMaxIterations) {
        return false;
    }
    if (dict.train_refine_iters_used > kKvDictMaxRefineIters) {
        return false;
    }
    return true;
}

bool kv_dict_config_valid(const KvDictCodecConfig & cfg) noexcept {
    if (cfg.max_sparse_atoms == 0 || cfg.max_sparse_atoms > kKvDictMaxAtoms) {
        return false;
    }
    if (cfg.coefficient_bits < kKvDictMinBits ||
        cfg.coefficient_bits > kKvDictMaxBits) {
        return false;
    }
    if (cfg.min_residual_bits < kKvDictMinBits ||
        cfg.min_residual_bits > kKvDictMaxBits ||
        cfg.max_residual_bits < kKvDictMinBits ||
        cfg.max_residual_bits > kKvDictMaxBits ||
        cfg.min_residual_bits > cfg.max_residual_bits) {
        return false;
    }
    if (!std::isfinite(cfg.max_rel_error) ||
        cfg.max_rel_error < 0.0 || cfg.max_rel_error > 1.0) {
        return false;
    }
    if (cfg.max_bits_per_element > 64) {
        return false;
    }
    return true;
}

// =============================================================================
// Dictionary training
// =============================================================================

KvDictStatus kv_dict_train_dictionary(const float * train, size_t n_train,
                                      uint32_t dim,
                                      const KvDictTrainConfig & cfg,
                                      KvDictDictionary & out,
                                      KvDictTrainStats * stats) {
    if (stats != nullptr) {
        *stats = KvDictTrainStats{};
    }
    out = KvDictDictionary{};
    if (train == nullptr) {
        return KvDictStatus::InvalidArgument;
    }
    if (!kv_dict_train_config_valid(cfg)) {
        if (stats != nullptr) stats->status = KvDictStatus::ConfigInvalid;
        return KvDictStatus::ConfigInvalid;
    }
    if (dim == 0 || dim > kKvDictMaxDim) {
        if (stats != nullptr) stats->status = KvDictStatus::ShapeMismatch;
        return KvDictStatus::ShapeMismatch;
    }
    if (n_train == 0) {
        if (stats != nullptr) stats->status = KvDictStatus::ShapeMismatch;
        return KvDictStatus::ShapeMismatch;
    }
    if (n_train > kKvDictMaxElements ||
        static_cast<uint64_t>(n_train) > kKvDictMaxElements) {
        if (stats != nullptr) stats->status = KvDictStatus::SizeOverflow;
        return KvDictStatus::SizeOverflow;
    }
    if (static_cast<uint64_t>(n_train) >
        kKvDictMaxElements / static_cast<uint64_t>(dim)) {
        if (stats != nullptr) stats->status = KvDictStatus::SizeOverflow;
        return KvDictStatus::SizeOverflow;
    }
    const uint64_t total_in = static_cast<uint64_t>(n_train) * dim;
    if (!finite_floats(train, static_cast<size_t>(total_in))) {
        if (stats != nullptr) stats->status = KvDictStatus::NonFiniteInput;
        return KvDictStatus::NonFiniteInput;
    }

    // Deterministic evenly-spaced subsample capped at max_train_blocks.
    const uint32_t n_use =
        static_cast<uint32_t>(std::min<size_t>(n_train, cfg.max_train_blocks));
    std::vector<double> x(static_cast<size_t>(n_use) * dim, 0.0);
    for (uint32_t s = 0; s < n_use; ++s) {
        const size_t src =
            (static_cast<size_t>(s) * n_train) / n_use;
        for (uint32_t i = 0; i < dim; ++i) {
            x[static_cast<size_t>(s) * dim + i] =
                static_cast<double>(train[src * dim + i]);
        }
    }

    std::vector<std::vector<double>> atoms_vec;
    uint32_t svd_used = 0;

    // --- deterministic SVD atoms from the training covariance -------------
    const uint32_t svd_request = std::min(cfg.svd_atoms, dim);
    if (svd_request > 0) {
        std::vector<double> cov(static_cast<size_t>(dim) * dim, 0.0);
        const double inv_n = 1.0 / static_cast<double>(n_use);
        for (uint32_t s = 0; s < n_use; ++s) {
            const double * row = x.data() + static_cast<size_t>(s) * dim;
            for (uint32_t i = 0; i < dim; ++i) {
                const double ri = row[i];
                if (ri == 0.0) continue;
                for (uint32_t j = i; j < dim; ++j) {
                    cov[static_cast<size_t>(i) * dim + j] += ri * row[j];
                }
            }
        }
        for (uint32_t i = 0; i < dim; ++i) {
            for (uint32_t j = i; j < dim; ++j) {
                const double v =
                    cov[static_cast<size_t>(i) * dim + j] * inv_n;
                cov[static_cast<size_t>(i) * dim + j] = v;
                cov[static_cast<size_t>(j) * dim + i] = v;
            }
        }
        std::vector<double> evals;
        std::vector<double> evecs;
        jacobi_eigen(cov, dim, evals, evecs);
        std::vector<uint32_t> order(dim);
        std::iota(order.begin(), order.end(), 0u);
        std::stable_sort(order.begin(), order.end(),
                         [&](uint32_t a, uint32_t b) {
                             if (evals[a] != evals[b]) {
                                 return evals[a] > evals[b];
                             }
                             return a < b;
                         });
        std::vector<std::vector<double>> svd_candidates;
        for (uint32_t oi = 0; oi < svd_request; ++oi) {
            const uint32_t col = order[oi];
            if (!(evals[col] > 1e-14)) {
                continue;
            }
            std::vector<double> v(dim);
            for (uint32_t r = 0; r < dim; ++r) {
                v[r] = evecs[static_cast<size_t>(r) * dim + col];
            }
            canonicalize_vector(v);
            svd_candidates.push_back(std::move(v));
        }
        uint32_t added = 0;
        append_atoms(atoms_vec, svd_candidates, cfg.max_atoms, dim,
                     cfg.normalize_atoms, cfg.deduplicate_atoms,
                     cfg.min_atom_energy, &added);
        svd_used = added;
    }

    // --- deterministic farthest-point k-means centroids --------------------
    uint32_t kmeans_used = 0;
    uint32_t kmeans_iters_used = 0;
    const uint32_t k_request =
        std::min<uint32_t>(cfg.kmeans_atoms, n_use);
    if (k_request > 0) {
        std::vector<double> centroids(static_cast<size_t>(k_request) * dim, 0.0);
        std::vector<double> min_dist(static_cast<size_t>(n_use),
                                     std::numeric_limits<double>::max());
        uint32_t actual_k = 0;
        // First centroid: largest squared norm sample, smallest index tie.
        uint32_t first = 0;
        double best_norm = -1.0;
        for (uint32_t s = 0; s < n_use; ++s) {
            const double n2 = dot_vec(x.data() + static_cast<size_t>(s) * dim,
                                      x.data() + static_cast<size_t>(s) * dim,
                                      dim);
            if (n2 > best_norm) {
                best_norm = n2;
                first = s;
            }
        }
        if (best_norm > cfg.min_atom_energy) {
            std::memcpy(centroids.data(),
                        x.data() + static_cast<size_t>(first) * dim,
                        sizeof(double) * dim);
            actual_k = 1;
            for (uint32_t s = 0; s < n_use; ++s) {
                const double * row = x.data() + static_cast<size_t>(s) * dim;
                std::vector<double> diff(dim);
                for (uint32_t i = 0; i < dim; ++i) {
                    diff[i] = row[i] - centroids[i];
                }
                min_dist[s] = dot_vec(diff.data(), diff.data(), dim);
            }
            for (uint32_t c = 1; c < k_request; ++c) {
                uint32_t pick = 0;
                double best_d = -1.0;
                for (uint32_t s = 0; s < n_use; ++s) {
                    if (min_dist[s] > best_d) {
                        best_d = min_dist[s];
                        pick = s;
                    }
                }
                if (!(best_d > cfg.min_atom_energy)) {
                    break;
                }
                std::memcpy(centroids.data() + static_cast<size_t>(c) * dim,
                            x.data() + static_cast<size_t>(pick) * dim,
                            sizeof(double) * dim);
                ++actual_k;
                const double * newc =
                    centroids.data() + static_cast<size_t>(c) * dim;
                for (uint32_t s = 0; s < n_use; ++s) {
                    const double * row =
                        x.data() + static_cast<size_t>(s) * dim;
                    double d2 = 0.0;
                    for (uint32_t i = 0; i < dim; ++i) {
                        const double d = row[i] - newc[i];
                        d2 += d * d;
                    }
                    if (d2 < min_dist[s]) {
                        min_dist[s] = d2;
                    }
                }
            }
            // Lloyd iterations.
            std::vector<uint32_t> assign(n_use, 0);
            std::vector<uint32_t> prev_assign(n_use, 0xFFFFFFFFu);
            for (uint32_t iter = 0; iter < cfg.max_iterations; ++iter) {
                std::vector<double> sums(static_cast<size_t>(actual_k) * dim,
                                         0.0);
                std::vector<uint32_t> counts(actual_k, 0);
                bool changed = false;
                for (uint32_t s = 0; s < n_use; ++s) {
                    const double * row =
                        x.data() + static_cast<size_t>(s) * dim;
                    uint32_t best_c = 0;
                    double best_d = std::numeric_limits<double>::max();
                    for (uint32_t c = 0; c < actual_k; ++c) {
                        const double * cen =
                            centroids.data() + static_cast<size_t>(c) * dim;
                        double d2 = 0.0;
                        for (uint32_t i = 0; i < dim; ++i) {
                            const double d = row[i] - cen[i];
                            d2 += d * d;
                        }
                        if (d2 < best_d) {
                            best_d = d2;
                            best_c = c;
                        }
                    }
                    assign[s] = best_c;
                    if (assign[s] != prev_assign[s]) {
                        changed = true;
                    }
                    ++counts[best_c];
                    double * sum =
                        sums.data() + static_cast<size_t>(best_c) * dim;
                    for (uint32_t i = 0; i < dim; ++i) {
                        sum[i] += row[i];
                    }
                }
                for (uint32_t c = 0; c < actual_k; ++c) {
                    if (counts[c] == 0) {
                        continue;
                    }
                    const double inv = 1.0 / static_cast<double>(counts[c]);
                    double * cen =
                        centroids.data() + static_cast<size_t>(c) * dim;
                    const double * sum =
                        sums.data() + static_cast<size_t>(c) * dim;
                    for (uint32_t i = 0; i < dim; ++i) {
                        cen[i] = sum[i] * inv;
                    }
                }
                prev_assign = assign;
                ++kmeans_iters_used;
                if (!changed) {
                    break;
                }
            }
            std::vector<std::vector<double>> km_candidates;
            for (uint32_t c = 0; c < actual_k; ++c) {
                std::vector<double> v(dim);
                std::memcpy(v.data(),
                            centroids.data() + static_cast<size_t>(c) * dim,
                            sizeof(double) * dim);
                km_candidates.push_back(std::move(v));
            }
            uint32_t added = 0;
            append_atoms(atoms_vec, km_candidates, cfg.max_atoms, dim,
                         cfg.normalize_atoms, cfg.deduplicate_atoms,
                         cfg.min_atom_energy, &added);
            kmeans_used = added;
        }
    }

    if (atoms_vec.empty()) {
        if (stats != nullptr) stats->status = KvDictStatus::DegenerateTraining;
        return KvDictStatus::DegenerateTraining;
    }

    // --- bounded MOD-style dictionary refinement ---------------------------
    uint32_t refine_iters_used = 0;
    if (cfg.refine_iterations > 0) {
        for (uint32_t iter = 0; iter < cfg.refine_iterations; ++iter) {
            const uint32_t k = static_cast<uint32_t>(atoms_vec.size());
            if (k == 0) {
                break;
            }
            std::vector<double> atoms_flat(static_cast<size_t>(k) * dim);
            for (uint32_t a = 0; a < k; ++a) {
                std::memcpy(atoms_flat.data() + static_cast<size_t>(a) * dim,
                            atoms_vec[a].data(), sizeof(double) * dim);
            }
            std::vector<double> codes(static_cast<size_t>(n_use) * k, 0.0);
            for (uint32_t s = 0; s < n_use; ++s) {
                const double * row =
                    x.data() + static_cast<size_t>(s) * dim;
                std::vector<uint32_t> support;
                std::vector<double> coeff;
                if (!omp_unquantized(atoms_flat.data(), k, dim, row,
                                     cfg.max_sparse_atoms, support, coeff) ||
                    support.size() != coeff.size()) {
                    continue;
                }
                for (size_t j = 0; j < support.size(); ++j) {
                    if (support[j] < k) {
                        codes[static_cast<size_t>(s) * k + support[j]] =
                            coeff[j];
                    }
                }
            }
            std::vector<double> gram(static_cast<size_t>(k) * k, 0.0);
            std::vector<double> rhs(static_cast<size_t>(k) * dim, 0.0);
            for (uint32_t s = 0; s < n_use; ++s) {
                const double * c =
                    codes.data() + static_cast<size_t>(s) * k;
                const double * row =
                    x.data() + static_cast<size_t>(s) * dim;
                for (uint32_t a = 0; a < k; ++a) {
                    if (c[a] == 0.0) {
                        continue;
                    }
                    double * rhsa =
                        rhs.data() + static_cast<size_t>(a) * dim;
                    for (uint32_t i = 0; i < dim; ++i) {
                        rhsa[i] += c[a] * row[i];
                    }
                    for (uint32_t b = 0; b < k; ++b) {
                        gram[static_cast<size_t>(a) * k + b] += c[a] * c[b];
                    }
                }
            }
            double trace = 0.0;
            for (uint32_t a = 0; a < k; ++a) {
                trace += gram[static_cast<size_t>(a) * k + a];
            }
            const double ridge =
                1e-9 * std::max(1e-12 * static_cast<double>(k), trace /
                                static_cast<double>(k));
            for (uint32_t a = 0; a < k; ++a) {
                gram[static_cast<size_t>(a) * k + a] += ridge;
            }
            std::vector<double> solved;
            if (!solve_multi_linear(k, dim, gram, rhs, solved)) {
                break;
            }
            bool any_update = false;
            for (uint32_t a = 0; a < k; ++a) {
                std::vector<double> cand(dim);
                std::memcpy(cand.data(),
                            solved.data() + static_cast<size_t>(a) * dim,
                            sizeof(double) * dim);
                const double n2 = atom_norm2(cand.data(), dim);
                if (!(n2 > cfg.min_atom_energy) || !std::isfinite(n2)) {
                    continue;
                }
                if (cfg.normalize_atoms) {
                    if (!normalize_vector(cand, dim)) {
                        continue;
                    }
                }
                canonicalize_vector(cand);
                atoms_vec[a] = std::move(cand);
                any_update = true;
            }
            ++refine_iters_used;
            if (!any_update) {
                break;
            }
        }
        // Optional post-refinement de-duplication / cap.
        if (cfg.deduplicate_atoms) {
            std::vector<std::vector<double>> dedup;
            append_atoms(dedup, atoms_vec, cfg.max_atoms, dim,
                         cfg.normalize_atoms, true, cfg.min_atom_energy);
            atoms_vec = std::move(dedup);
        }
    }

    if (atoms_vec.empty()) {
        if (stats != nullptr) stats->status = KvDictStatus::DegenerateTraining;
        return KvDictStatus::DegenerateTraining;
    }
    const uint32_t actual_atoms = static_cast<uint32_t>(atoms_vec.size());
    const uint32_t svd_final = std::min(svd_used, actual_atoms);
    const uint32_t kmeans_final =
        actual_atoms >= svd_final
            ? std::min(kmeans_used, actual_atoms - svd_final)
            : 0;

    // --- mean training relative error (unquantized OMP) -------------------
    std::vector<double> atoms_flat(static_cast<size_t>(actual_atoms) * dim);
    for (uint32_t a = 0; a < actual_atoms; ++a) {
        std::memcpy(atoms_flat.data() + static_cast<size_t>(a) * dim,
                    atoms_vec[a].data(), sizeof(double) * dim);
    }
    double err_sum = 0.0;
    for (uint32_t s = 0; s < n_use; ++s) {
        const double * row = x.data() + static_cast<size_t>(s) * dim;
        std::vector<uint32_t> support;
        std::vector<double> coeff;
        omp_unquantized(atoms_flat.data(), actual_atoms, dim, row,
                        cfg.max_sparse_atoms, support, coeff);
        std::vector<double> residual;
        compute_residual(atoms_flat.data(), dim, support, coeff, row, residual);
        double se = 0.0;
        double sr = 0.0;
        for (uint32_t i = 0; i < dim; ++i) {
            se += residual[i] * residual[i];
            sr += row[i] * row[i];
        }
        err_sum += std::sqrt(se) / std::max(std::sqrt(sr), kEps);
    }
    const double mean_err =
        n_use > 0 ? err_sum / static_cast<double>(n_use) : 0.0;

    KvDictDictionary dict;
    dict.dim = dim;
    dict.num_atoms = actual_atoms;
    dict.layer_id = cfg.layer_id;
    dict.train_seed = cfg.seed;
    dict.train_max_atoms = cfg.max_atoms;
    dict.train_max_iterations = cfg.max_iterations;
    dict.train_svd_atoms_used = svd_final;
    dict.train_kmeans_atoms_used = kmeans_final;
    dict.train_kmeans_iters_used = kmeans_iters_used;
    dict.train_refine_iters_used = refine_iters_used;
    dict.atoms.resize(static_cast<size_t>(actual_atoms) * dim);
    for (uint32_t a = 0; a < actual_atoms; ++a) {
        for (uint32_t i = 0; i < dim; ++i) {
            dict.atoms[static_cast<size_t>(a) * dim + i] =
                static_cast<float>(atoms_vec[a][i]);
        }
    }
    if (!kv_dict_dictionary_valid(dict)) {
        if (stats != nullptr) stats->status = KvDictStatus::DegenerateTraining;
        return KvDictStatus::DegenerateTraining;
    }
    out = std::move(dict);
    if (stats != nullptr) {
        stats->dim = dim;
        stats->samples_used = n_use;
        stats->atoms = actual_atoms;
        stats->svd_atoms_used = svd_final;
        stats->kmeans_atoms_used = kmeans_final;
        stats->kmeans_iterations_used = kmeans_iters_used;
        stats->refine_iterations_used = refine_iters_used;
        stats->train_rel_error = mean_err;
        stats->status = KvDictStatus::Ok;
    }
    return KvDictStatus::Ok;
}

// =============================================================================
// Dictionary serialization
// =============================================================================

KvDictStatus kv_dict_serialize_dictionary(const KvDictDictionary & dict,
                                          std::vector<uint8_t> & wire) {
    wire.clear();
    return serialize_dictionary_internal(dict, wire);
}

KvDictStatus kv_dict_deserialize_dictionary(const uint8_t * wire,
                                            size_t wire_len,
                                            KvDictDictionary & out) {
    return deserialize_dictionary_internal(wire, wire_len, out);
}

// =============================================================================
// Encoder
// =============================================================================

KvDictStatus kv_dict_encode(const KvDictDictionary & dict,
                            const float * blocks, size_t num_blocks,
                            const KvDictCodecConfig & cfg,
                            std::vector<uint8_t> & wire,
                            KvDictStats * stats) {
    wire.clear();
    if (stats != nullptr) {
        *stats = KvDictStats{};
    }
    if (!kv_dict_config_valid(cfg)) {
        if (stats != nullptr) stats->status = KvDictStatus::ConfigInvalid;
        return KvDictStatus::ConfigInvalid;
    }
    if (!kv_dict_dictionary_valid(dict)) {
        if (stats != nullptr) stats->status = KvDictStatus::InvalidDictionary;
        return KvDictStatus::InvalidDictionary;
    }
    if (blocks == nullptr) {
        if (stats != nullptr) stats->status = KvDictStatus::InvalidArgument;
        return KvDictStatus::InvalidArgument;
    }
    if (num_blocks == 0 || num_blocks > kKvDictMaxBlocks) {
        if (stats != nullptr) {
            stats->status = num_blocks == 0 ? KvDictStatus::ShapeMismatch
                                            : KvDictStatus::SizeOverflow;
        }
        return num_blocks == 0 ? KvDictStatus::ShapeMismatch
                               : KvDictStatus::SizeOverflow;
    }
    if (num_blocks > kKvDictMaxElements / static_cast<size_t>(dict.dim)) {
        if (stats != nullptr) stats->status = KvDictStatus::SizeOverflow;
        return KvDictStatus::SizeOverflow;
    }
    const uint64_t elements =
        static_cast<uint64_t>(num_blocks) * dict.dim;
    if (elements > kKvDictMaxElements) {
        if (stats != nullptr) stats->status = KvDictStatus::SizeOverflow;
        return KvDictStatus::SizeOverflow;
    }
    if (!finite_floats(blocks, static_cast<size_t>(elements))) {
        if (stats != nullptr) stats->status = KvDictStatus::NonFiniteInput;
        return KvDictStatus::NonFiniteInput;
    }

    std::vector<uint8_t> dict_wire;
    KvDictStatus ds = serialize_dictionary_internal(dict, dict_wire);
    if (ds != KvDictStatus::Ok) {
        if (stats != nullptr) stats->status = ds;
        return ds;
    }
    if (dict_wire.size() > kKvDictMaxPayloadBytes) {
        if (stats != nullptr) stats->status = KvDictStatus::SizeOverflow;
        return KvDictStatus::SizeOverflow;
    }

    const uint32_t dim = dict.dim;
    const uint32_t num_atoms = dict.num_atoms;
    CandidateWorkspace ws;
    ws.atoms.resize(static_cast<size_t>(dim) * num_atoms);
    for (size_t i = 0; i < ws.atoms.size(); ++i) {
        ws.atoms[i] = static_cast<double>(dict.atoms[i]);
    }
    ws.x.resize(dim);
    ws.residual.resize(dim);
    ws.atom_recon.resize(dim);

    std::vector<uint8_t> records;
    records.reserve(static_cast<size_t>(num_blocks) * (kSparsePrefixBytes + dim));
    double sum_se_d = 0.0;
    double sum_sr_d = 0.0;
    double sum_abs = 0.0;
    double max_abs_err = 0.0;
    double max_block_rel = 0.0;
    uint32_t sparse_blocks = 0;
    uint32_t raw_blocks = 0;
    uint32_t ood_fallback_blocks = 0;
    uint32_t max_support = 0;
    uint64_t total_support = 0;
    uint64_t residual_bits_sum = 0;

    for (uint32_t b = 0; b < num_blocks; ++b) {
        const float * block = blocks + static_cast<size_t>(b) * dim;
        for (uint32_t i = 0; i < dim; ++i) {
            ws.x[i] = static_cast<double>(block[i]);
        }
        const double block_sr = dot_vec(ws.x.data(), ws.x.data(), dim);
        sum_sr_d += block_sr;

        // OMP support grows one atom at a time; each prefix is evaluated
        // against the adaptive residual-bit ladder.
        std::vector<uint8_t> selected(num_atoms, 0);
        std::vector<uint32_t> support;
        std::vector<double> coeff;
        std::vector<double> residual = ws.x;
        SparseCandidate best;
        const uint32_t cap = std::min(cfg.max_sparse_atoms, num_atoms);
        for (uint32_t iter = 0; iter < cap; ++iter) {
            uint32_t pick = 0;
            double pick_abs = -1.0;
            bool found = false;
            for (uint32_t k = 0; k < num_atoms; ++k) {
                if (selected[k] != 0) continue;
                const double * atom =
                    ws.atoms.data() + static_cast<size_t>(k) * dim;
                const double v =
                    std::fabs(dot_vec(atom, residual.data(), dim));
                if (!found || v > pick_abs) {
                    found = true;
                    pick_abs = v;
                    pick = k;
                }
            }
            if (!found) {
                break;
            }
            selected[pick] = 1;
            support.push_back(pick);
            std::vector<double> new_coeff;
            if (!solve_least_squares(ws.atoms.data(), num_atoms, dim, support,
                                     ws.x.data(), new_coeff)) {
                support.pop_back();
                selected[pick] = 0;
                break;
            }
            coeff = std::move(new_coeff);
            compute_residual(ws.atoms.data(), dim, support, coeff,
                             ws.x.data(), residual);
            for (uint8_t rb = cfg.min_residual_bits;
                 rb <= cfg.max_residual_bits; ++rb) {
                SparseCandidate cand = evaluate_candidate(
                    dict, cfg, ws, ws.x.data(), support, coeff, rb);
                if (!cand.valid) {
                    continue;
                }
                if (cand.rel_error <= cfg.max_rel_error &&
                    better_candidate(cand, best)) {
                    best = std::move(cand);
                }
            }
            if (dot_vec(residual.data(), residual.data(), dim) <=
                1e-28 * std::max(1.0, block_sr)) {
                break;
            }
        }

        if (best.valid) {
            records.insert(records.end(), best.record.begin(),
                           best.record.end());
            ++sparse_blocks;
            total_support += best.atom_count;
            if (best.atom_count > max_support) {
                max_support = best.atom_count;
            }
            residual_bits_sum += best.residual_bits;
            sum_se_d += best.block_se;
            sum_abs += best.block_abs;
            if (best.block_max_abs > max_abs_err) {
                max_abs_err = best.block_max_abs;
            }
            const double block_rel =
                std::sqrt(best.block_se) /
                std::max(std::sqrt(best.block_sr), kEps);
            if (block_rel > max_block_rel) {
                max_block_rel = block_rel;
            }
        } else {
            if (!cfg.lossless_fallback) {
                wire.clear();
                if (stats != nullptr) {
                    *stats = KvDictStats{};
                    stats->dim = dict.dim;
                    stats->blocks = static_cast<uint32_t>(num_blocks);
                    stats->num_atoms = num_atoms;
                    stats->layer_id = dict.layer_id;
                    stats->status = KvDictStatus::ErrorBudgetUnsatisfiable;
                }
                return KvDictStatus::ErrorBudgetUnsatisfiable;
            }
            records.push_back(kRawRecordHeader);
            for (uint32_t i = 0; i < dim; ++i) {
                push_f32(records, block[i]);
            }
            ++raw_blocks;
            ++ood_fallback_blocks;
        }
    }

    const uint64_t dict_bytes = dict_wire.size();
    const uint64_t record_bytes = records.size();
    const uint64_t payload_bytes = dict_bytes + record_bytes;
    if (dict_bytes > UINT32_MAX || record_bytes > UINT32_MAX ||
        payload_bytes > UINT32_MAX ||
        payload_bytes > kKvDictMaxPayloadBytes) {
        wire.clear();
        if (stats != nullptr) stats->status = KvDictStatus::SizeOverflow;
        return KvDictStatus::SizeOverflow;
    }

    std::vector<uint8_t> header(kKvDictHeaderBytes, 0);
    std::memcpy(header.data(), kKvDictMagic, 4);
    write_u16(header.data() + 4, kKvDictVersion);
    header[6] = kKvDictCodecClassical;
    header[7] = kCodecFlagDictEmbedded;
    write_u32(header.data() + 8, dim);
    write_u32(header.data() + 12, static_cast<uint32_t>(num_blocks));
    write_u32(header.data() + 16, num_atoms);
    write_u32(header.data() + 20, dict.layer_id);
    write_u32(header.data() + 24, static_cast<uint32_t>(dict_bytes));
    write_u32(header.data() + 28, static_cast<uint32_t>(record_bytes));
    write_u32(header.data() + 32, static_cast<uint32_t>(payload_bytes));
    write_u32(header.data() + 36,
              f32_to_bits(static_cast<float>(cfg.max_rel_error)));
    write_u32(header.data() + 40, cfg.max_sparse_atoms);
    header[44] = cfg.coefficient_bits;
    header[45] = cfg.min_residual_bits;
    header[46] = cfg.max_residual_bits;
    header[47] = cfg.lossless_fallback ? 1u : 0u;
    write_u32(header.data() + 48, cfg.max_bits_per_element);

    std::vector<uint8_t> payload;
    payload.reserve(static_cast<size_t>(payload_bytes));
    payload.insert(payload.end(), dict_wire.begin(), dict_wire.end());
    payload.insert(payload.end(), records.begin(), records.end());

    uint64_t checksum = fnv1a_update(kFnvOffsetBasis, header.data(), 64);
    checksum = fnv1a_update(checksum, payload.data(), payload.size());
    write_u64(header.data() + 64, checksum);
    uint8_t digest[32];
    sha256_two_parts(header.data(), 72, payload.data(), payload.size(),
                     digest);
    std::memcpy(header.data() + 72, digest, 32);

    wire.reserve(kKvDictHeaderBytes + payload.size());
    wire.insert(wire.end(), header.begin(), header.end());
    wire.insert(wire.end(), payload.begin(), payload.end());

    if (stats != nullptr) {
        KvDictStats st;
        st.dim = dim;
        st.blocks = static_cast<uint32_t>(num_blocks);
        st.num_atoms = num_atoms;
        st.layer_id = dict.layer_id;
        st.sparse_blocks = sparse_blocks;
        st.raw_blocks = raw_blocks;
        st.ood_fallback_blocks = ood_fallback_blocks;
        st.max_support_used = max_support;
        st.total_support_atoms = total_support;
        st.mean_support_atoms =
            sparse_blocks > 0
                ? static_cast<double>(total_support) / sparse_blocks
                : 0.0;
        st.mean_residual_bits =
            sparse_blocks > 0
                ? static_cast<double>(residual_bits_sum) / sparse_blocks
                : 0.0;
        st.raw_bytes = elements * 4ULL;
        st.wire_bytes = wire.size();
        st.dictionary_bytes = dict_bytes;
        st.payload_bytes = payload_bytes;
        st.bits_per_element =
            elements > 0
                ? (static_cast<double>(wire.size()) * 8.0 /
                   static_cast<double>(elements))
                : 0.0;
        st.memory_ratio =
            st.raw_bytes > 0
                ? static_cast<double>(st.wire_bytes) /
                      static_cast<double>(st.raw_bytes)
                : 1.0;
        st.rel_frobenius_error =
            std::sqrt(sum_se_d) / std::max(std::sqrt(sum_sr_d), kEps);
        st.max_block_rel_error = max_block_rel;
        st.mae = elements > 0
                     ? sum_abs / static_cast<double>(elements)
                     : 0.0;
        st.max_abs_error = max_abs_err;
        st.lossless_fallback_used = raw_blocks > 0;
        st.status = KvDictStatus::Ok;
        *stats = st;
    }
    return KvDictStatus::Ok;
}

// =============================================================================
// Decoder
// =============================================================================

KvDictStatus kv_dict_decode(const uint8_t * wire, size_t wire_len,
                            std::vector<float> & out,
                            KvDictStats * stats) {
    out.clear();
    if (stats != nullptr) {
        *stats = KvDictStats{};
    }
    if (wire == nullptr) {
        if (stats != nullptr) stats->status = KvDictStatus::InvalidArgument;
        return KvDictStatus::InvalidArgument;
    }
    if (wire_len < kKvDictHeaderBytes) {
        if (stats != nullptr) stats->status = KvDictStatus::TruncatedWire;
        return KvDictStatus::TruncatedWire;
    }
    if (std::memcmp(wire, kKvDictMagic, 4) != 0) {
        if (stats != nullptr) stats->status = KvDictStatus::BadMagic;
        return KvDictStatus::BadMagic;
    }
    if (read_u16(wire + 4) != kKvDictVersion) {
        if (stats != nullptr) stats->status = KvDictStatus::UnsupportedVersion;
        return KvDictStatus::UnsupportedVersion;
    }
    if (wire[6] != kKvDictCodecClassical) {
        if (stats != nullptr) stats->status = KvDictStatus::MalformedPayload;
        return KvDictStatus::MalformedPayload;
    }
    if (wire[7] != kCodecFlagDictEmbedded) {
        if (stats != nullptr) stats->status = KvDictStatus::MalformedPayload;
        return KvDictStatus::MalformedPayload;
    }
    for (size_t i = 52; i < 64; ++i) {
        if (wire[i] != 0) {
            if (stats != nullptr) stats->status = KvDictStatus::MalformedPayload;
            return KvDictStatus::MalformedPayload;
        }
    }
    const uint32_t dim = read_u32(wire + 8);
    const uint32_t num_blocks = read_u32(wire + 12);
    const uint32_t num_atoms = read_u32(wire + 16);
    const uint32_t layer_id = read_u32(wire + 20);
    const uint32_t dictionary_bytes = read_u32(wire + 24);
    const uint32_t block_records_bytes = read_u32(wire + 28);
    const uint32_t payload_bytes = read_u32(wire + 32);
    const uint32_t max_sparse_atoms = read_u32(wire + 40);
    const uint8_t coeff_bits_hdr = wire[44];
    const uint8_t min_rb_hdr = wire[45];
    const uint8_t max_rb_hdr = wire[46];
    const uint8_t lossless_fallback_hdr = wire[47];
    const uint32_t max_bits_hdr = read_u32(wire + 48);
    if (dim == 0 || dim > kKvDictMaxDim) {
        if (stats != nullptr) stats->status = KvDictStatus::MalformedPayload;
        return KvDictStatus::MalformedPayload;
    }
    if (num_blocks == 0 || num_blocks > kKvDictMaxBlocks) {
        if (stats != nullptr) stats->status = KvDictStatus::MalformedPayload;
        return KvDictStatus::MalformedPayload;
    }
    if (num_atoms == 0 || num_atoms > kKvDictMaxAtoms) {
        if (stats != nullptr) stats->status = KvDictStatus::MalformedPayload;
        return KvDictStatus::MalformedPayload;
    }
    if (dictionary_bytes < kKvDictDictHeaderBytes ||
        block_records_bytes == 0) {
        if (stats != nullptr) stats->status = KvDictStatus::MalformedPayload;
        return KvDictStatus::MalformedPayload;
    }
    if (static_cast<uint64_t>(dictionary_bytes) +
            static_cast<uint64_t>(block_records_bytes) !=
        static_cast<uint64_t>(payload_bytes)) {
        if (stats != nullptr) stats->status = KvDictStatus::MalformedPayload;
        return KvDictStatus::MalformedPayload;
    }
    if (payload_bytes > kKvDictMaxPayloadBytes) {
        if (stats != nullptr) stats->status = KvDictStatus::SizeOverflow;
        return KvDictStatus::SizeOverflow;
    }
    if (max_sparse_atoms == 0 || max_sparse_atoms > kKvDictMaxAtoms ||
        max_sparse_atoms > num_atoms ||
        coeff_bits_hdr < kKvDictMinBits ||
        coeff_bits_hdr > kKvDictMaxBits ||
        min_rb_hdr < kKvDictMinBits || min_rb_hdr > kKvDictMaxBits ||
        max_rb_hdr < kKvDictMinBits || max_rb_hdr > kKvDictMaxBits ||
        min_rb_hdr > max_rb_hdr ||
        lossless_fallback_hdr > 1 || max_bits_hdr > 64) {
        if (stats != nullptr) stats->status = KvDictStatus::MalformedPayload;
        return KvDictStatus::MalformedPayload;
    }
    if (num_blocks > kKvDictMaxElements / static_cast<uint64_t>(dim)) {
        if (stats != nullptr) stats->status = KvDictStatus::SizeOverflow;
        return KvDictStatus::SizeOverflow;
    }
    const uint64_t elements =
        static_cast<uint64_t>(num_blocks) * static_cast<uint64_t>(dim);
    if (elements > kKvDictMaxElements) {
        if (stats != nullptr) stats->status = KvDictStatus::SizeOverflow;
        return KvDictStatus::SizeOverflow;
    }
    const uint64_t total_wire = static_cast<uint64_t>(kKvDictHeaderBytes) +
                                static_cast<uint64_t>(payload_bytes);
    if (static_cast<uint64_t>(wire_len) < total_wire) {
        if (stats != nullptr) stats->status = KvDictStatus::TruncatedWire;
        return KvDictStatus::TruncatedWire;
    }
    if (static_cast<uint64_t>(wire_len) > total_wire) {
        if (stats != nullptr) stats->status = KvDictStatus::TrailingBytes;
        return KvDictStatus::TrailingBytes;
    }

    const uint8_t * payload = wire + kKvDictHeaderBytes;

    // Integrity checks.
    {
        const uint64_t checksum =
            fnv1a_update(fnv1a_update(kFnvOffsetBasis, wire, 64), payload,
                         payload_bytes);
        if (checksum != read_u64(wire + 64)) {
            if (stats != nullptr) stats->status = KvDictStatus::ChecksumMismatch;
            return KvDictStatus::ChecksumMismatch;
        }
    }
    {
        uint8_t digest[32];
        sha256_two_parts(wire, 72, payload, payload_bytes, digest);
        if (std::memcmp(digest, wire + 72, 32) != 0) {
            if (stats != nullptr) stats->status = KvDictStatus::DigestMismatch;
            return KvDictStatus::DigestMismatch;
        }
    }

    KvDictDictionary dict;
    KvDictStatus dstat = deserialize_dictionary_internal(
        payload, dictionary_bytes, dict);
    if (dstat != KvDictStatus::Ok) {
        if (stats != nullptr) stats->status = dstat;
        return dstat;
    }
    if (dict.dim != dim || dict.num_atoms != num_atoms ||
        dict.layer_id != layer_id) {
        if (stats != nullptr) stats->status = KvDictStatus::MalformedPayload;
        return KvDictStatus::MalformedPayload;
    }

    const uint8_t * rec = payload + dictionary_bytes;
    const size_t rec_len = block_records_bytes;
    size_t pos = 0;
    out.reserve(static_cast<size_t>(elements));
    uint32_t sparse_blocks = 0;
    uint32_t raw_blocks = 0;
    uint32_t max_support = 0;
    uint64_t total_support = 0;
    uint64_t residual_bits_sum = 0;
    const uint32_t index_bits = ceil_log2_u32(num_atoms);

    for (uint32_t b = 0; b < num_blocks; ++b) {
        if (pos >= rec_len) {
            out.clear();
            if (stats != nullptr) stats->status = KvDictStatus::MalformedPayload;
            return KvDictStatus::MalformedPayload;
        }
        const uint8_t header_byte = rec[pos++];
        if ((header_byte & 0x80u) != 0u) {
            if (header_byte != kRawRecordHeader ||
                pos + static_cast<size_t>(dim) * 4 > rec_len) {
                out.clear();
                if (stats != nullptr) {
                    stats->status = KvDictStatus::MalformedPayload;
                }
                return KvDictStatus::MalformedPayload;
            }
            for (uint32_t i = 0; i < dim; ++i) {
                const float v = read_f32(rec + pos + 4 * i);
                if (!std::isfinite(v)) {
                    out.clear();
                    if (stats != nullptr) {
                        stats->status = KvDictStatus::NonFiniteDecoded;
                    }
                    return KvDictStatus::NonFiniteDecoded;
                }
                out.push_back(v);
            }
            pos += static_cast<size_t>(dim) * 4;
            ++raw_blocks;
            continue;
        }
        if ((header_byte & 0x40u) != 0u) {
            out.clear();
            if (stats != nullptr) stats->status = KvDictStatus::MalformedPayload;
            return KvDictStatus::MalformedPayload;
        }
        const uint32_t atom_count = header_byte & 0x3Fu;
        if (atom_count == 0 || atom_count > max_sparse_atoms ||
            atom_count > num_atoms || pos + 5 > rec_len) {
            out.clear();
            if (stats != nullptr) stats->status = KvDictStatus::MalformedPayload;
            return KvDictStatus::MalformedPayload;
        }
        const uint8_t bits_byte = rec[pos++];
        const uint8_t coeff_bits = bits_byte & 0x0Fu;
        const uint8_t residual_bits = (bits_byte >> 4) & 0x0Fu;
        if (coeff_bits < kKvDictMinBits || coeff_bits > kKvDictMaxBits ||
            residual_bits < kKvDictMinBits ||
            residual_bits > kKvDictMaxBits) {
            out.clear();
            if (stats != nullptr) stats->status = KvDictStatus::MalformedPayload;
            return KvDictStatus::MalformedPayload;
        }
        const uint16_t coeff_scale_h = read_u16(rec + pos);
        const uint16_t residual_scale_h = read_u16(rec + pos + 2);
        pos += 4;
        if ((coeff_scale_h & 0x8000u) != 0u ||
            (residual_scale_h & 0x8000u) != 0u) {
            out.clear();
            if (stats != nullptr) stats->status = KvDictStatus::MalformedPayload;
            return KvDictStatus::MalformedPayload;
        }
        const float coeff_scale_f = f16_to_f32(coeff_scale_h);
        const float residual_scale_f = f16_to_f32(residual_scale_h);
        if (!std::isfinite(coeff_scale_f) ||
            !std::isfinite(residual_scale_f) ||
            coeff_scale_f < 0.0f || residual_scale_f < 0.0f) {
            out.clear();
            if (stats != nullptr) stats->status = KvDictStatus::MalformedPayload;
            return KvDictStatus::MalformedPayload;
        }
        const double coeff_scale = static_cast<double>(coeff_scale_f);
        const double residual_scale = static_cast<double>(residual_scale_f);

        const uint64_t payload_bits =
            static_cast<uint64_t>(atom_count) *
                (index_bits + coeff_bits) +
            static_cast<uint64_t>(dim) * residual_bits;
        const uint64_t bytes_needed = (payload_bits + 7ULL) / 8ULL;
        if (bytes_needed > rec_len - pos) {
            out.clear();
            if (stats != nullptr) stats->status = KvDictStatus::MalformedPayload;
            return KvDictStatus::MalformedPayload;
        }
        BitReader br;
        br.data = rec + pos;
        br.total_bits = static_cast<size_t>(bytes_needed) * 8;
        std::vector<uint32_t> support(atom_count);
        std::vector<uint8_t> seen(num_atoms, 0);
        for (uint32_t j = 0; j < atom_count; ++j) {
            uint32_t idx = 0;
            if (!br.read(index_bits, idx) || idx >= num_atoms ||
                seen[idx] != 0) {
                out.clear();
                if (stats != nullptr) {
                    stats->status = KvDictStatus::MalformedPayload;
                }
                return KvDictStatus::MalformedPayload;
            }
            seen[idx] = 1;
            support[j] = idx;
        }
        std::vector<int32_t> coeff_codes(atom_count);
        for (uint32_t j = 0; j < atom_count; ++j) {
            uint32_t raw = 0;
            if (!br.read(coeff_bits, raw)) {
                out.clear();
                if (stats != nullptr) {
                    stats->status = KvDictStatus::MalformedPayload;
                }
                return KvDictStatus::MalformedPayload;
            }
            coeff_codes[j] = decode_twos(raw, coeff_bits);
            if (coeff_scale == 0.0 && coeff_codes[j] != 0) {
                out.clear();
                if (stats != nullptr) {
                    stats->status = KvDictStatus::MalformedPayload;
                }
                return KvDictStatus::MalformedPayload;
            }
        }
        std::vector<int32_t> res_codes(dim);
        for (uint32_t i = 0; i < dim; ++i) {
            uint32_t raw = 0;
            if (!br.read(residual_bits, raw)) {
                out.clear();
                if (stats != nullptr) {
                    stats->status = KvDictStatus::MalformedPayload;
                }
                return KvDictStatus::MalformedPayload;
            }
            res_codes[i] = decode_twos(raw, residual_bits);
            if (residual_scale == 0.0 && res_codes[i] != 0) {
                out.clear();
                if (stats != nullptr) {
                    stats->status = KvDictStatus::MalformedPayload;
                }
                return KvDictStatus::MalformedPayload;
            }
        }
        if (!br.remaining_padding_zero()) {
            out.clear();
            if (stats != nullptr) stats->status = KvDictStatus::MalformedPayload;
            return KvDictStatus::MalformedPayload;
        }
        for (uint32_t i = 0; i < dim; ++i) {
            double acc = 0.0;
            for (uint32_t j = 0; j < atom_count; ++j) {
                const double qc =
                    static_cast<double>(coeff_codes[j]) * coeff_scale;
                const double atom_v = static_cast<double>(
                    dict.atoms[static_cast<size_t>(support[j]) * dim + i]);
                acc += qc * atom_v;
            }
            acc += static_cast<double>(res_codes[i]) * residual_scale;
            const float v = static_cast<float>(acc);
            if (!std::isfinite(v)) {
                out.clear();
                if (stats != nullptr) {
                    stats->status = KvDictStatus::NonFiniteDecoded;
                }
                return KvDictStatus::NonFiniteDecoded;
            }
            out.push_back(v);
        }
        pos += static_cast<size_t>(bytes_needed);
        ++sparse_blocks;
        total_support += atom_count;
        if (atom_count > max_support) {
            max_support = atom_count;
        }
        residual_bits_sum += residual_bits;
    }
    if (pos != rec_len) {
        out.clear();
        if (stats != nullptr) stats->status = KvDictStatus::MalformedPayload;
        return KvDictStatus::MalformedPayload;
    }

    if (stats != nullptr) {
        KvDictStats st;
        st.dim = dim;
        st.blocks = num_blocks;
        st.num_atoms = num_atoms;
        st.layer_id = layer_id;
        st.sparse_blocks = sparse_blocks;
        st.raw_blocks = raw_blocks;
        st.ood_fallback_blocks = raw_blocks;
        st.max_support_used = max_support;
        st.total_support_atoms = total_support;
        st.mean_support_atoms =
            sparse_blocks > 0
                ? static_cast<double>(total_support) / sparse_blocks
                : 0.0;
        st.mean_residual_bits =
            sparse_blocks > 0
                ? static_cast<double>(residual_bits_sum) / sparse_blocks
                : 0.0;
        st.raw_bytes = elements * 4ULL;
        st.wire_bytes = wire_len;
        st.dictionary_bytes = dictionary_bytes;
        st.payload_bytes = payload_bytes;
        st.bits_per_element =
            elements > 0
                ? (static_cast<double>(wire_len) * 8.0 /
                   static_cast<double>(elements))
                : 0.0;
        st.memory_ratio =
            st.raw_bytes > 0
                ? static_cast<double>(st.wire_bytes) /
                      static_cast<double>(st.raw_bytes)
                : 1.0;
        // Decode has no reference; error metrics remain zero.
        st.lossless_fallback_used = raw_blocks > 0;
        st.status = KvDictStatus::Ok;
        *stats = st;
    }
    return KvDictStatus::Ok;
}

// =============================================================================
// Receipts
// =============================================================================

KvDictReceipt kv_dict_receipt(const std::vector<uint8_t> & wire,
                              const KvDictStats & stats) {
    KvDictReceipt r;
    r.dim = stats.dim;
    r.blocks = stats.blocks;
    r.num_atoms = stats.num_atoms;
    r.layer_id = stats.layer_id;
    r.svd_atoms_used = 0;
    r.kmeans_atoms_used = 0;
    r.kmeans_iters_used = 0;
    r.refine_iters_used = 0;
    r.train_seed = 0;
    r.sparse_blocks = stats.sparse_blocks;
    r.raw_blocks = stats.raw_blocks;
    r.raw_bytes = stats.raw_bytes;
    r.wire_bytes = wire.size();
    r.dictionary_bytes = stats.dictionary_bytes;
    r.bits_per_element = stats.bits_per_element;
    r.rel_frobenius_error = stats.rel_frobenius_error;
    if (!wire.empty()) {
        kv_dict_sha256_bytes(wire.data(), wire.size(), r.digest);
    }
    if (wire.size() >= kKvDictHeaderBytes) {
        const uint32_t dict_bytes = read_u32(wire.data() + 24);
        if (dict_bytes >= kKvDictDictHeaderBytes &&
            static_cast<uint64_t>(dict_bytes) <=
                static_cast<uint64_t>(wire.size()) - kKvDictHeaderBytes) {
            kv_dict_sha256_bytes(wire.data() + kKvDictHeaderBytes, dict_bytes,
                                 r.dictionary_digest);
            const uint8_t * d = wire.data() + kKvDictHeaderBytes;
            if (std::memcmp(d, kKvDictDictMagic, 4) == 0) {
                r.svd_atoms_used = read_u32(d + 32);
                r.kmeans_iters_used = read_u32(d + 36);
                r.refine_iters_used = read_u32(d + 40);
                r.kmeans_atoms_used = read_u32(d + 44);
                r.train_seed = read_u32(d + 28);
            }
        }
    }
    return r;
}

std::string kv_dict_receipt_canonical(const KvDictReceipt & receipt) {
    char buf[640];
    std::snprintf(
        buf, sizeof(buf),
        "kvdict-receipt/v1|dim=%u|blocks=%u|atoms=%u|layer=%u|svd=%u|katoms=%u|"
        "kiters=%u|refine=%u|seed=%u|sparse=%u|raw=%u|raw_bytes=%llu|wire=%llu|"
        "dict=%llu|bits=%.9g|relfe=%.9g|sha256=%s|dict_sha256=%s",
        static_cast<unsigned>(receipt.dim),
        static_cast<unsigned>(receipt.blocks),
        static_cast<unsigned>(receipt.num_atoms),
        static_cast<unsigned>(receipt.layer_id),
        static_cast<unsigned>(receipt.svd_atoms_used),
        static_cast<unsigned>(receipt.kmeans_atoms_used),
        static_cast<unsigned>(receipt.kmeans_iters_used),
        static_cast<unsigned>(receipt.refine_iters_used),
        static_cast<unsigned>(receipt.train_seed),
        static_cast<unsigned>(receipt.sparse_blocks),
        static_cast<unsigned>(receipt.raw_blocks),
        static_cast<unsigned long long>(receipt.raw_bytes),
        static_cast<unsigned long long>(receipt.wire_bytes),
        static_cast<unsigned long long>(receipt.dictionary_bytes),
        receipt.bits_per_element,
        receipt.rel_frobenius_error,
        kv_dict_digest_hex(receipt.digest).c_str(),
        kv_dict_digest_hex(receipt.dictionary_digest).c_str());
    return std::string(buf);
}

KvDictDictionaryReceipt kv_dict_dictionary_receipt(
    const std::vector<uint8_t> & wire) {
    KvDictDictionaryReceipt r;
    if (!wire.empty()) {
        kv_dict_sha256_bytes(wire.data(), wire.size(), r.digest);
    }
    if (wire.size() >= kKvDictDictHeaderBytes &&
        std::memcmp(wire.data(), kKvDictDictMagic, 4) == 0 &&
        read_u16(wire.data() + 4) == kKvDictDictVersion) {
        r.dim = read_u32(wire.data() + 8);
        r.num_atoms = read_u32(wire.data() + 12);
        r.layer_id = read_u32(wire.data() + 16);
        r.train_max_atoms = read_u32(wire.data() + 20);
        r.train_max_iterations = read_u32(wire.data() + 24);
        r.train_seed = read_u32(wire.data() + 28);
        r.svd_atoms_used = read_u32(wire.data() + 32);
        r.kmeans_iters_used = read_u32(wire.data() + 36);
        r.refine_iters_used = read_u32(wire.data() + 40);
        r.kmeans_atoms_used = read_u32(wire.data() + 44);
        r.atoms_bytes = read_u64(wire.data() + 48);
    }
    return r;
}

std::string kv_dict_dictionary_receipt_canonical(
    const KvDictDictionaryReceipt & receipt) {
    char buf[512];
    std::snprintf(
        buf, sizeof(buf),
        "kvdict-dict/v1|dim=%u|atoms=%u|layer=%u|seed=%u|max_atoms=%u|"
        "max_iters=%u|svd=%u|katoms=%u|kiters=%u|refine=%u|bytes=%llu|"
        "sha256=%s",
        static_cast<unsigned>(receipt.dim),
        static_cast<unsigned>(receipt.num_atoms),
        static_cast<unsigned>(receipt.layer_id),
        static_cast<unsigned>(receipt.train_seed),
        static_cast<unsigned>(receipt.train_max_atoms),
        static_cast<unsigned>(receipt.train_max_iterations),
        static_cast<unsigned>(receipt.svd_atoms_used),
        static_cast<unsigned>(receipt.kmeans_atoms_used),
        static_cast<unsigned>(receipt.kmeans_iters_used),
        static_cast<unsigned>(receipt.refine_iters_used),
        static_cast<unsigned long long>(receipt.atoms_bytes),
        kv_dict_digest_hex(receipt.digest).c_str());
    return std::string(buf);
}

} // namespace kvdict
} // namespace cyber_llama
