// Clean-room deterministic compressed-domain attention / logit computation.
// See include/cyber_llama/compressed_attention.hpp for the math, bounds,
// invariants and honesty notice. Classical CPU, C++17 standard library only.

#include "cyber_llama/compressed_attention.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace cyber_llama {
namespace cattn {
namespace {

constexpr double   kDblEps        = 2.2204460492503130808472633361816e-16;
constexpr uint64_t kFnvOffsetBasis = 14695981039346656037ULL;
constexpr uint64_t kFnvPrime       = 1099511628211ULL;
constexpr uint64_t kMaxAttentionEntries = 1ull << 22;
constexpr double   kFpSlackFactor  = 1e-4; // conservative dense/float rounding slack

// -----------------------------------------------------------------------------
// Little-endian helpers
// -----------------------------------------------------------------------------

void push_u8(std::vector<uint8_t> & out, uint8_t v) { out.push_back(v); }

void push_u32(std::vector<uint8_t> & out, uint32_t v) {
    for (int i = 0; i < 4; ++i) {
        out.push_back(static_cast<uint8_t>((v >> (8 * i)) & 0xFFu));
    }
}

void push_u64(std::vector<uint8_t> & out, uint64_t v) {
    for (int i = 0; i < 8; ++i) {
        out.push_back(static_cast<uint8_t>((v >> (8 * i)) & 0xFFu));
    }
}

void push_f32(std::vector<uint8_t> & out, float v) {
    uint32_t bits = 0;
    std::memcpy(&bits, &v, sizeof(bits));
    push_u32(out, bits);
}

void push_f64(std::vector<uint8_t> & out, double v) {
    uint64_t bits = 0;
    std::memcpy(&bits, &v, sizeof(bits));
    push_u64(out, bits);
}

uint16_t read_u16(const uint8_t * p) {
    return static_cast<uint16_t>(p[0]) |
           static_cast<uint16_t>(static_cast<uint16_t>(p[1]) << 8);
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

uint64_t double_bits(double v) {
    uint64_t bits = 0;
    std::memcpy(&bits, &v, sizeof(bits));
    return bits;
}

std::string hex_u64(uint64_t v) {
    static const char * digits = "0123456789abcdef";
    std::string s(16, '0');
    for (int i = 15; i >= 0; --i) {
        s[static_cast<size_t>(i)] = digits[v & 0xFu];
        v >>= 4;
    }
    return s;
}

bool is_pow2(uint32_t v) { return v != 0 && (v & (v - 1u)) == 0u; }

uint32_t log2_u32(uint32_t v) {
    uint32_t n = 0;
    while (v > 1u) {
        v >>= 1u;
        ++n;
    }
    return n;
}

bool checked_mul_u64(uint64_t a, uint64_t b, uint64_t & out) {
    if (a != 0 && b > std::numeric_limits<uint64_t>::max() / a) {
        return false;
    }
    out = a * b;
    return true;
}

bool all_finite_f(const std::vector<float> & v) {
    for (float x : v) {
        if (!std::isfinite(x)) return false;
    }
    return true;
}

// -----------------------------------------------------------------------------
// FNV-1a 64 and SHA-256 (FIPS 180-4), self-contained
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
        k = g; g = f; f = e; e = d + t1;
        d = c; c = b; b = a; a = t1 + t2;
    }
    h[0] += a; h[1] += b; h[2] += c; h[3] += d;
    h[4] += e; h[5] += f; h[6] += g; h[7] += k;
}

void sha256_bytes(const uint8_t * data, size_t len, uint8_t out[32]) {
    uint32_t h[8] = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
                     0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};
    size_t pos = 0;
    while (len - pos >= 64) {
        sha256_compress(h, data + pos);
        pos += 64;
    }
    const size_t rem = len - pos;
    uint8_t tail[128];
    std::memset(tail, 0, sizeof(tail));
    if (rem > 0) {
        std::memcpy(tail, data + pos, rem);
    }
    tail[rem] = 0x80u;
    const size_t total = (rem + 1 + 8 <= 64) ? 64u : 128u;
    const uint64_t bitlen = static_cast<uint64_t>(len) * 8ull;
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

std::string digest_hex(const uint8_t digest[32]) {
    static const char * digits = "0123456789abcdef";
    std::string s(64, '0');
    for (int i = 0; i < 32; ++i) {
        s[static_cast<size_t>(2 * i)] = digits[(digest[i] >> 4) & 0xFu];
        s[static_cast<size_t>(2 * i + 1)] = digits[digest[i] & 0xFu];
    }
    return s;
}

// -----------------------------------------------------------------------------
// Normalized Walsh-Hadamard transform (orthonormal, symmetric/self-inverse)
// -----------------------------------------------------------------------------

void fwht_normalized(std::vector<double> & v) {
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

uint64_t fwht_op_proxy(uint32_t block_size, uint32_t blocks) {
    return static_cast<uint64_t>(block_size) * log2_u32(block_size) * blocks;
}

// -----------------------------------------------------------------------------
// Packed code helpers
// -----------------------------------------------------------------------------

size_t block_code_bytes(uint32_t block_size, uint8_t bits) {
    return (static_cast<size_t>(block_size) * bits + 7u) / 8u;
}

void pack_block_codes(uint8_t * dst, size_t dst_len,
                      const std::vector<uint32_t> & codes, uint8_t bits) {
    std::memset(dst, 0, dst_len);
    size_t bitpos = 0;
    for (uint32_t code : codes) {
        for (uint8_t b = 0; b < bits; ++b) {
            if ((code >> b) & 1u) {
                const size_t byte_index = bitpos >> 3;
                const uint8_t mask = static_cast<uint8_t>(1u << (bitpos & 7u));
                if (byte_index < dst_len) dst[byte_index] |= mask;
            }
            ++bitpos;
        }
    }
}

struct BitReader {
    const uint8_t * p = nullptr;
    size_t len = 0;
    size_t bitpos = 0;
    bool read(uint8_t bits, uint32_t & out) {
        if (bits == 0 || static_cast<uint64_t>(bitpos) + bits >
                             static_cast<uint64_t>(len) * 8u) {
            return false;
        }
        uint32_t v = 0;
        for (uint8_t b = 0; b < bits; ++b) {
            const size_t byte_index = bitpos >> 3;
            const uint32_t bit = (p[byte_index] >> (bitpos & 7u)) & 1u;
            v |= bit << b;
            ++bitpos;
        }
        out = v;
        return true;
    }
};

CaStatus unpack_block_codes(const uint8_t * src, size_t src_len,
                            uint32_t count, uint8_t bits,
                            uint32_t max_raw,
                            std::vector<uint32_t> & out) {
    out.assign(count, 0);
    BitReader br;
    br.p = src;
    br.len = src_len;
    for (uint32_t i = 0; i < count; ++i) {
        uint32_t code = 0;
        if (!br.read(bits, code)) return CaStatus::MalformedWire;
        if (code > max_raw) return CaStatus::InvalidCode;
        out[i] = code;
    }
    return CaStatus::Ok;
}

long round_half_away(double x) {
    return x >= 0.0 ? static_cast<long>(std::floor(x + 0.5))
                    : static_cast<long>(std::ceil(x - 0.5));
}

// -----------------------------------------------------------------------------
// Status / typed absence
// -----------------------------------------------------------------------------

// -----------------------------------------------------------------------------
// Validation
// -----------------------------------------------------------------------------

CaStatus validate_matrix_impl(const CompressedMatrix & m, uint32_t rows,
                              uint32_t cols) {
    if (rows == 0 || cols == 0) return CaStatus::EmptyInput;
    if (m.rows != rows || m.cols != cols) return CaStatus::ShapeMismatch;
    if (rows > kMaxRows || cols > kMaxCols) return CaStatus::ShapeOverflow;
    uint64_t elems = 0;
    if (!checked_mul_u64(rows, cols, elems) || elems > kMaxElements) {
        return CaStatus::ShapeOverflow;
    }
    if (!std::isfinite(m.frobenius_error_bound) ||
        !std::isfinite(m.max_row_l2_error_bound) ||
        !std::isfinite(m.max_abs_error_bound)) {
        return CaStatus::NonFiniteInput;
    }
    if (m.frobenius_error_bound < 0.0 || m.max_row_l2_error_bound < 0.0 ||
        m.max_abs_error_bound < 0.0) {
        return CaStatus::InvalidConfig;
    }
    switch (m.kind) {
        case MatrixKind::LowRank: {
            const LowRankData & lr = m.low_rank;
            if (lr.rank == 0 || lr.rank > kMaxRank ||
                lr.rank > std::min(rows, cols)) {
                return CaStatus::InvalidRank;
            }
            uint64_t nr = 0, rc = 0;
            if (!checked_mul_u64(rows, lr.rank, nr) || nr > kMaxFactorValues ||
                !checked_mul_u64(lr.rank, cols, rc) || rc > kMaxFactorValues) {
                return CaStatus::ShapeOverflow;
            }
            if (lr.u.size() != static_cast<size_t>(nr) ||
                lr.s.size() != static_cast<size_t>(lr.rank) ||
                lr.vt.size() != static_cast<size_t>(rc)) {
                return CaStatus::ShapeMismatch;
            }
            if (!all_finite_f(lr.u) || !all_finite_f(lr.s) ||
                !all_finite_f(lr.vt)) {
                return CaStatus::NonFiniteInput;
            }
            for (float sv : lr.s) {
                if (sv < 0.0f) return CaStatus::InvalidScale;
            }
            return CaStatus::Ok;
        }
        case MatrixKind::TensorTrain: {
            const TtData & tt = m.tt;
            if (tt.d0 == 0 || tt.d1 == 0) return CaStatus::ShapeMismatch;
            uint64_t dr = 0;
            if (!checked_mul_u64(tt.d0, tt.d1, dr) || dr != rows) {
                return CaStatus::ShapeMismatch;
            }
            if (tt.r0 == 0 || tt.r1 == 0 || tt.r0 > kMaxRank ||
                tt.r1 > kMaxRank) {
                return CaStatus::InvalidRank;
            }
            uint64_t d1c = 0;
            if (!checked_mul_u64(tt.d1, cols, d1c)) return CaStatus::ShapeOverflow;
            if (tt.r0 > tt.d0 || static_cast<uint64_t>(tt.r0) > d1c ||
                static_cast<uint64_t>(tt.r1) > cols) {
                return CaStatus::InvalidRank;
            }
            uint64_t r0d1 = 0;
            if (!checked_mul_u64(tt.r0, tt.d1, r0d1)) return CaStatus::ShapeOverflow;
            if (static_cast<uint64_t>(tt.r1) > r0d1) return CaStatus::InvalidRank;
            uint64_t n0 = 0, n1 = 0, n2 = 0;
            if (!checked_mul_u64(tt.d0, tt.r0, n0) ||
                !checked_mul_u64(r0d1, tt.r1, n1) ||
                !checked_mul_u64(tt.r1, cols, n2)) {
                return CaStatus::ShapeOverflow;
            }
            if (n0 > kMaxFactorValues || n1 > kMaxFactorValues ||
                n2 > kMaxFactorValues) {
                return CaStatus::ShapeOverflow;
            }
            if (tt.g0.size() != static_cast<size_t>(n0) ||
                tt.g1.size() != static_cast<size_t>(n1) ||
                tt.g2.size() != static_cast<size_t>(n2)) {
                return CaStatus::ShapeMismatch;
            }
            if (!all_finite_f(tt.g0) || !all_finite_f(tt.g1) ||
                !all_finite_f(tt.g2)) {
                return CaStatus::NonFiniteInput;
            }
            return CaStatus::Ok;
        }
        case MatrixKind::RotatedQuant: {
            const RotatedQuantData & q = m.quant;
            if (q.bits < kMinQuantBits || q.bits > kMaxQuantBits) {
                return CaStatus::InvalidQuantBits;
            }
            if (q.block_size == 0 || q.block_size > kMaxBlockSize) {
                return CaStatus::InvalidConfig;
            }
            if (q.rotated && !is_pow2(q.block_size)) {
                return CaStatus::InvalidConfig;
            }
            uint64_t bpr = (static_cast<uint64_t>(cols) + q.block_size - 1u) /
                           q.block_size;
            uint64_t padded = 0;
            if (!checked_mul_u64(bpr, q.block_size, padded) ||
                padded != q.padded_cols) {
                return CaStatus::ShapeMismatch;
            }
            uint64_t total_blocks = 0;
            if (!checked_mul_u64(rows, bpr, total_blocks) ||
                total_blocks > kMaxQuantBlocks) {
                return CaStatus::ShapeOverflow;
            }
            const uint64_t cbytes = block_code_bytes(q.block_size, q.bits);
            uint64_t code_total = 0;
            if (!checked_mul_u64(total_blocks, cbytes, code_total) ||
                code_total > kMaxFactorValues) {
                return CaStatus::ShapeOverflow;
            }
            if (q.scales.size() != static_cast<size_t>(total_blocks) ||
                q.offsets.size() != static_cast<size_t>(total_blocks) ||
                q.codes.size() != static_cast<size_t>(code_total)) {
                return CaStatus::ShapeMismatch;
            }
            if (!all_finite_f(q.scales) || !all_finite_f(q.offsets)) {
                return CaStatus::NonFiniteInput;
            }
            for (float s : q.scales) {
                if (s < 0.0f) return CaStatus::InvalidScale;
            }
            if (!q.asymmetric) {
                for (float off : q.offsets) {
                    if (off != 0.0f) return CaStatus::InvalidScale;
                }
            }
            return CaStatus::Ok;
        }
        default:
            return CaStatus::UnsupportedFormat;
    }
}

CaStatus validate_layout_structure(const AttentionLayout & layout) {
    if (layout.tokens == 0 || layout.dim_k == 0 || layout.dim_v == 0) {
        return CaStatus::EmptyInput;
    }
    if (layout.tokens > kMaxRows || layout.dim_k > kMaxCols ||
        layout.dim_v > kMaxCols) {
        return CaStatus::ShapeOverflow;
    }
    CaStatus st = validate_matrix_impl(layout.k, layout.tokens, layout.dim_k);
    if (st != CaStatus::Ok) return st;
    st = validate_matrix_impl(layout.v, layout.tokens, layout.dim_v);
    if (st != CaStatus::Ok) return st;
    return CaStatus::Ok;
}

void append_matrix_canonical(std::vector<uint8_t> & out,
                             const CompressedMatrix & m) {
    push_u8(out, static_cast<uint8_t>(m.kind));
    push_u32(out, m.rows);
    push_u32(out, m.cols);
    push_f64(out, m.frobenius_error_bound);
    push_f64(out, m.max_row_l2_error_bound);
    push_f64(out, m.max_abs_error_bound);
    switch (m.kind) {
        case MatrixKind::LowRank:
            push_u32(out, m.low_rank.rank);
            for (float v : m.low_rank.u) push_f32(out, v);
            for (float v : m.low_rank.s) push_f32(out, v);
            for (float v : m.low_rank.vt) push_f32(out, v);
            break;
        case MatrixKind::TensorTrain:
            push_u32(out, m.tt.d0);
            push_u32(out, m.tt.d1);
            push_u32(out, m.tt.r0);
            push_u32(out, m.tt.r1);
            for (float v : m.tt.g0) push_f32(out, v);
            for (float v : m.tt.g1) push_f32(out, v);
            for (float v : m.tt.g2) push_f32(out, v);
            break;
        case MatrixKind::RotatedQuant:
            push_u32(out, m.quant.block_size);
            push_u32(out, m.quant.padded_cols);
            push_u8(out, m.quant.bits);
            push_u8(out, m.quant.rotated ? 1u : 0u);
            push_u8(out, m.quant.asymmetric ? 1u : 0u);
            for (float v : m.quant.scales) push_f32(out, v);
            for (float v : m.quant.offsets) push_f32(out, v);
            out.insert(out.end(), m.quant.codes.begin(), m.quant.codes.end());
            break;
    }
}

void serialize_layout(const AttentionLayout & layout, std::vector<uint8_t> & out) {
    out.clear();
    static const char magic[4] = {'C', 'A', 'L', 'A'};
    out.insert(out.end(), magic, magic + 4);
    push_u32(out, 1u);
    push_u32(out, layout.tokens);
    push_u32(out, layout.dim_k);
    push_u32(out, layout.dim_v);
    append_matrix_canonical(out, layout.k);
    append_matrix_canonical(out, layout.v);
}

void compute_layout_seal(const AttentionLayout & layout, uint8_t out[32]) {
    std::vector<uint8_t> bytes;
    serialize_layout(layout, bytes);
    sha256_bytes(bytes.data(), bytes.size(), out);
}

// -----------------------------------------------------------------------------
// Deterministic dense SVD (Gram matrix + cyclic Jacobi eigendecomposition)
// -----------------------------------------------------------------------------

void jacobi_eigen_symmetric(std::vector<double> A, uint32_t n,
                            std::vector<double> & eigvals,
                            std::vector<double> & eigvec) {
    eigvec.assign(static_cast<size_t>(n) * n, 0.0);
    for (uint32_t i = 0; i < n; ++i) eigvec[i * n + i] = 1.0;
    const uint32_t max_sweeps = 100;
    for (uint32_t sweep = 0; sweep < max_sweeps; ++sweep) {
        double max_off = 0.0;
        double max_diag = 0.0;
        for (uint32_t i = 0; i < n; ++i) {
            max_diag = std::max(max_diag, std::fabs(A[i * n + i]));
            for (uint32_t j = i + 1; j < n; ++j) {
                max_off = std::max(max_off, std::fabs(A[i * n + j]));
            }
        }
        if (max_off <= 1e-14 * std::max(1.0, max_diag)) break;
        for (uint32_t p = 0; p < n; ++p) {
            for (uint32_t q = p + 1; q < n; ++q) {
                const double apq = A[p * n + q];
                if (std::fabs(apq) <= 1e-18 * std::max(1.0, max_diag)) continue;
                const double app = A[p * n + p];
                const double aqq = A[q * n + q];
                const double tau = (aqq - app) / (2.0 * apq);
                const double sign = (tau >= 0.0) ? 1.0 : -1.0;
                const double t = sign / (std::fabs(tau) + std::sqrt(1.0 + tau * tau));
                const double c = 1.0 / std::sqrt(1.0 + t * t);
                const double s = t * c;
                for (uint32_t k = 0; k < n; ++k) {
                    const double akp = A[k * n + p];
                    const double akq = A[k * n + q];
                    A[k * n + p] = c * akp - s * akq;
                    A[k * n + q] = s * akp + c * akq;
                }
                for (uint32_t k = 0; k < n; ++k) {
                    const double apk = A[p * n + k];
                    const double aqk = A[q * n + k];
                    A[p * n + k] = c * apk - s * aqk;
                    A[q * n + k] = s * apk + c * aqk;
                }
                for (uint32_t k = 0; k < n; ++k) {
                    const double qkp = eigvec[k * n + p];
                    const double qkq = eigvec[k * n + q];
                    eigvec[k * n + p] = c * qkp - s * qkq;
                    eigvec[k * n + q] = s * qkp + c * qkq;
                }
            }
        }
    }
    eigvals.resize(n);
    for (uint32_t i = 0; i < n; ++i) eigvals[i] = A[i * n + i];
}

struct DenseSvd {
    uint32_t rank = 0;
    std::vector<double> u;   // rows x rank
    std::vector<double> s;   // rank
    std::vector<double> vt;  // rank x cols
};

void low_rank_svd_dense(const std::vector<double> & A, uint32_t rows,
                        uint32_t cols, uint32_t rank, DenseSvd & out) {
    out.rank = rank;
    out.u.assign(static_cast<size_t>(rows) * rank, 0.0);
    out.s.assign(rank, 0.0);
    out.vt.assign(static_cast<size_t>(rank) * cols, 0.0);
    if (rank == 0) return;
    if (rows <= cols) {
        std::vector<double> G(static_cast<size_t>(rows) * rows, 0.0);
        for (uint32_t i = 0; i < rows; ++i) {
            for (uint32_t k = 0; k < rows; ++k) {
                double acc = 0.0;
                for (uint32_t j = 0; j < cols; ++j) {
                    acc += A[static_cast<size_t>(i) * cols + j] *
                           A[static_cast<size_t>(k) * cols + j];
                }
                G[static_cast<size_t>(i) * rows + k] = acc;
            }
        }
        std::vector<double> vals, vec;
        jacobi_eigen_symmetric(G, rows, vals, vec);
        std::vector<uint32_t> order(rows);
        for (uint32_t i = 0; i < rows; ++i) order[i] = i;
        std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
            if (vals[a] != vals[b]) return vals[a] > vals[b];
            return a < b;
        });
        double largest = 0.0;
        for (uint32_t i = 0; i < rows; ++i) {
            largest = std::max(largest, std::sqrt(std::max(0.0, vals[i])));
        }
        for (uint32_t a = 0; a < rank; ++a) {
            const uint32_t idx = order[a];
            const double sv = std::sqrt(std::max(0.0, vals[idx]));
            if (sv <= 1e-12 * std::max(1.0, largest)) {
                for (uint32_t i = 0; i < rows; ++i) out.u[i * rank + a] = 0.0;
                out.s[a] = 0.0;
                for (uint32_t j = 0; j < cols; ++j) out.vt[a * cols + j] = 0.0;
                continue;
            }
            for (uint32_t i = 0; i < rows; ++i) {
                out.u[i * rank + a] = vec[i * rows + idx];
            }
            out.s[a] = sv;
            for (uint32_t j = 0; j < cols; ++j) {
                double acc = 0.0;
                for (uint32_t i = 0; i < rows; ++i) {
                    acc += out.u[i * rank + a] *
                           A[static_cast<size_t>(i) * cols + j];
                }
                out.vt[a * cols + j] = acc / sv;
            }
        }
    } else {
        std::vector<double> G(static_cast<size_t>(cols) * cols, 0.0);
        for (uint32_t i = 0; i < cols; ++i) {
            for (uint32_t k = 0; k < cols; ++k) {
                double acc = 0.0;
                for (uint32_t j = 0; j < rows; ++j) {
                    acc += A[static_cast<size_t>(j) * cols + i] *
                           A[static_cast<size_t>(j) * cols + k];
                }
                G[static_cast<size_t>(i) * cols + k] = acc;
            }
        }
        std::vector<double> vals, vec;
        jacobi_eigen_symmetric(G, cols, vals, vec);
        std::vector<uint32_t> order(cols);
        for (uint32_t i = 0; i < cols; ++i) order[i] = i;
        std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
            if (vals[a] != vals[b]) return vals[a] > vals[b];
            return a < b;
        });
        double largest = 0.0;
        for (uint32_t i = 0; i < cols; ++i) {
            largest = std::max(largest, std::sqrt(std::max(0.0, vals[i])));
        }
        for (uint32_t a = 0; a < rank; ++a) {
            const uint32_t idx = order[a];
            const double sv = std::sqrt(std::max(0.0, vals[idx]));
            if (sv <= 1e-12 * std::max(1.0, largest)) {
                out.s[a] = 0.0;
                for (uint32_t j = 0; j < cols; ++j) out.vt[a * cols + j] = 0.0;
                for (uint32_t i = 0; i < rows; ++i) out.u[i * rank + a] = 0.0;
                continue;
            }
            for (uint32_t j = 0; j < cols; ++j) {
                out.vt[a * cols + j] = vec[j * cols + idx];
            }
            out.s[a] = sv;
            for (uint32_t i = 0; i < rows; ++i) {
                double acc = 0.0;
                for (uint32_t j = 0; j < cols; ++j) {
                    acc += A[static_cast<size_t>(i) * cols + j] *
                           out.vt[a * cols + j];
                }
                out.u[i * rank + a] = acc / sv;
            }
        }
    }
}

CaStatus validate_dense_input(const float * dense, uint32_t rows,
                              uint32_t cols, uint64_t & elems_out) {
    if (dense == nullptr) return CaStatus::NullPointer;
    if (rows == 0 || cols == 0) return CaStatus::EmptyInput;
    if (rows > kMaxRows || cols > kMaxCols) return CaStatus::ShapeOverflow;
    if (!checked_mul_u64(rows, cols, elems_out) || elems_out > kMaxElements) {
        return CaStatus::ShapeOverflow;
    }
    for (uint64_t i = 0; i < elems_out; ++i) {
        if (!std::isfinite(dense[i])) return CaStatus::NonFiniteInput;
    }
    return CaStatus::Ok;
}

void measure_factor_error(const std::vector<double> & dense_d,
                          const CompressedMatrix & m,
                          std::vector<double> & recon_row_buf,
                          CompressedMatrix & out) {
    const uint32_t rows = m.rows;
    const uint32_t cols = m.cols;
    double frob_sq = 0.0;
    double max_row_sq = 0.0;
    double max_abs = 0.0;
    recon_row_buf.assign(cols, 0.0);
    for (uint32_t i = 0; i < rows; ++i) {
        std::fill(recon_row_buf.begin(), recon_row_buf.end(), 0.0);
        if (m.kind == MatrixKind::LowRank) {
            const LowRankData & lr = m.low_rank;
            for (uint32_t a = 0; a < lr.rank; ++a) {
                const double us = static_cast<double>(lr.u[i * lr.rank + a]) *
                                  static_cast<double>(lr.s[a]);
                if (us == 0.0) continue;
                for (uint32_t d = 0; d < cols; ++d) {
                    recon_row_buf[d] +=
                        us * static_cast<double>(lr.vt[a * cols + d]);
                }
            }
        } else if (m.kind == MatrixKind::TensorTrain) {
            const TtData & tt = m.tt;
            const uint32_t a0 = i / tt.d1;
            const uint32_t b0 = i % tt.d1;
            std::vector<double> coeff(tt.r1, 0.0);
            for (uint32_t q = 0; q < tt.r1; ++q) coeff[q] = 0.0;
            for (uint32_t p = 0; p < tt.r0; ++p) {
                const double g0v = static_cast<double>(tt.g0[a0 * tt.r0 + p]);
                for (uint32_t b = 0; b < tt.d1; ++b) {
                    if (b != b0) continue;
                    for (uint32_t q = 0; q < tt.r1; ++q) {
                        const double g1v = static_cast<double>(
                            tt.g1[(p * tt.d1 + b) * tt.r1 + q]);
                        coeff[q] += g0v * g1v;
                    }
                }
            }
            for (uint32_t q = 0; q < tt.r1; ++q) {
                if (coeff[q] == 0.0) continue;
                for (uint32_t d = 0; d < cols; ++d) {
                    recon_row_buf[d] += coeff[q] *
                        static_cast<double>(tt.g2[q * cols + d]);
                }
            }
        }
        double row_sq = 0.0;
        for (uint32_t d = 0; d < cols; ++d) {
            const double diff =
                dense_d[static_cast<size_t>(i) * cols + d] - recon_row_buf[d];
            const double ad = std::fabs(diff);
            max_abs = std::max(max_abs, ad);
            row_sq += diff * diff;
        }
        frob_sq += row_sq;
        max_row_sq = std::max(max_row_sq, row_sq);
    }
    out.frobenius_error_bound = std::sqrt(frob_sq) + 1e-12;
    out.max_row_l2_error_bound = std::sqrt(max_row_sq) + 1e-12;
    out.max_abs_error_bound = max_abs + 1e-12;
}

// -----------------------------------------------------------------------------
// Matrix bounds (deterministic worst-case reconstruction bounds)
// -----------------------------------------------------------------------------

struct MatrixBoundInfo {
    double row_err_l2 = 0.0;
    double max_abs_err = 0.0;
    double max_row_l2_recon = 0.0;
};

double quant_block_eps(float scale, float offset, bool asymmetric) {
    return 0.5 * static_cast<double>(scale) +
           kFpSlackFactor * (1.0 + static_cast<double>(scale) +
                             (asymmetric ? std::fabs(static_cast<double>(offset)) : 0.0));
}

CaStatus compute_matrix_bounds(const CompressedMatrix & m,
                               MatrixBoundInfo & info,
                               AttentionStats * stats) {
    info = MatrixBoundInfo{};
    const uint32_t rows = m.rows;
    const uint32_t cols = m.cols;
    if (m.kind == MatrixKind::LowRank) {
        const LowRankData & lr = m.low_rank;
        info.row_err_l2 = std::max(m.frobenius_error_bound,
                                   m.max_row_l2_error_bound);
        info.max_abs_err = std::max(m.max_abs_error_bound, info.row_err_l2);
        std::vector<double> nv(lr.rank, 0.0);
        for (uint32_t a = 0; a < lr.rank; ++a) {
            double sq = 0.0;
            for (uint32_t d = 0; d < cols; ++d) {
                const double v = static_cast<double>(lr.vt[a * cols + d]);
                sq += v * v;
            }
            nv[a] = std::sqrt(sq);
        }
        double max_row = 0.0;
        for (uint32_t j = 0; j < rows; ++j) {
            double bound = 0.0;
            for (uint32_t a = 0; a < lr.rank; ++a) {
                bound += std::fabs(static_cast<double>(lr.u[j * lr.rank + a]) *
                                   static_cast<double>(lr.s[a])) * nv[a];
            }
            max_row = std::max(max_row, bound);
        }
        info.max_row_l2_recon = max_row;
        if (stats != nullptr) {
            stats->factor_bytes_touched +=
                (lr.u.size() + lr.s.size() + lr.vt.size()) * sizeof(float);
            stats->mul_add_ops +=
                static_cast<uint64_t>(lr.rank) * cols +
                static_cast<uint64_t>(rows) * lr.rank;
        }
        if (!std::isfinite(info.row_err_l2) ||
            !std::isfinite(info.max_row_l2_recon)) {
            return CaStatus::OverflowLimit;
        }
        return CaStatus::Ok;
    }
    if (m.kind == MatrixKind::TensorTrain) {
        const TtData & tt = m.tt;
        info.row_err_l2 = std::max(m.frobenius_error_bound,
                                   m.max_row_l2_error_bound);
        info.max_abs_err = std::max(m.max_abs_error_bound, info.row_err_l2);
        std::vector<double> ng2(tt.r1, 0.0);
        for (uint32_t q = 0; q < tt.r1; ++q) {
            double sq = 0.0;
            for (uint32_t d = 0; d < cols; ++d) {
                const double v = static_cast<double>(tt.g2[q * cols + d]);
                sq += v * v;
            }
            ng2[q] = std::sqrt(sq);
        }
        double max_row = 0.0;
        for (uint32_t a = 0; a < tt.d0; ++a) {
            for (uint32_t b = 0; b < tt.d1; ++b) {
                double bound = 0.0;
                for (uint32_t q = 0; q < tt.r1; ++q) {
                    double coeff = 0.0;
                    for (uint32_t p = 0; p < tt.r0; ++p) {
                        coeff += static_cast<double>(tt.g0[a * tt.r0 + p]) *
                                 static_cast<double>(
                                     tt.g1[(p * tt.d1 + b) * tt.r1 + q]);
                    }
                    bound += std::fabs(coeff) * ng2[q];
                }
                max_row = std::max(max_row, bound);
            }
        }
        info.max_row_l2_recon = max_row;
        if (stats != nullptr) {
            stats->factor_bytes_touched +=
                (tt.g0.size() + tt.g1.size() + tt.g2.size()) * sizeof(float);
            stats->mul_add_ops +=
                static_cast<uint64_t>(tt.r1) * cols +
                static_cast<uint64_t>(tt.d0) * tt.d1 * tt.r0 * tt.r1;
        }
        if (!std::isfinite(info.row_err_l2) ||
            !std::isfinite(info.max_row_l2_recon)) {
            return CaStatus::OverflowLimit;
        }
        return CaStatus::Ok;
    }
    const RotatedQuantData & q = m.quant;
    const uint32_t bs = q.block_size;
    const uint32_t bpr = q.padded_cols / bs;
    double max_row_err = 0.0;
    double max_recon_abs = 0.0;
    const uint32_t qmax_sym = (1u << (q.bits - 1u)) - 1u;
    const uint32_t qmax_asym = (1u << q.bits) - 1u;
    for (uint32_t r = 0; r < rows; ++r) {
        double row_sq = 0.0;
        for (uint32_t b = 0; b < bpr; ++b) {
            const uint64_t idx = static_cast<uint64_t>(r) * bpr + b;
            const double sf = static_cast<double>(q.scales[idx]);
            const double off = q.asymmetric ? static_cast<double>(q.offsets[idx]) : 0.0;
            const double eps = quant_block_eps(q.scales[idx], q.offsets[idx],
                                               q.asymmetric);
            row_sq += static_cast<double>(bs) * eps * eps;
            double block_abs = 0.0;
            if (!q.asymmetric) {
                block_abs = std::fabs(sf * static_cast<double>(qmax_sym));
            } else {
                block_abs = std::max(std::fabs(off),
                                     std::fabs(sf * static_cast<double>(qmax_asym) + off));
            }
            max_recon_abs = std::max(max_recon_abs, block_abs);
        }
        max_row_err = std::max(max_row_err, std::sqrt(row_sq));
    }
    info.row_err_l2 = max_row_err + m.max_row_l2_error_bound;
    info.max_abs_err = info.row_err_l2 + m.max_abs_error_bound;
    info.max_row_l2_recon =
        std::sqrt(static_cast<double>(q.padded_cols)) * max_recon_abs;
    if (stats != nullptr) {
        stats->factor_bytes_touched +=
            q.scales.size() * sizeof(float) +
            (q.asymmetric ? q.offsets.size() * sizeof(float) : 0u);
        stats->mul_add_ops += static_cast<uint64_t>(rows) * bpr;
    }
    if (!std::isfinite(info.row_err_l2) ||
        !std::isfinite(info.max_row_l2_recon)) {
        return CaStatus::OverflowLimit;
    }
    return CaStatus::Ok;
}

double logit_bound_for_query(const CompressedMatrix & k,
                             const MatrixBoundInfo & kb,
                             const double * q_d, uint32_t dim_k,
                             double attn_scale, uint32_t tokens) {
    if (k.kind == MatrixKind::LowRank || k.kind == MatrixKind::TensorTrain) {
        double normq_sq = 0.0;
        for (uint32_t d = 0; d < dim_k; ++d) normq_sq += q_d[d] * q_d[d];
        const double normq = std::sqrt(normq_sq);
        const double round_slack =
            kFpSlackFactor * normq * (1.0 + kb.max_row_l2_recon);
        return std::fabs(attn_scale) *
                   (normq * kb.row_err_l2 + round_slack) +
               1e-12 * (1.0 + kb.max_row_l2_recon);
    }
    const RotatedQuantData & qt = k.quant;
    const uint32_t bs = qt.block_size;
    const uint32_t bpr = qt.padded_cols / bs;
    std::vector<double> l1(bpr, 0.0);
    std::vector<double> block(bs, 0.0);
    for (uint32_t b = 0; b < bpr; ++b) {
        std::fill(block.begin(), block.end(), 0.0);
        for (uint32_t i = 0; i < bs; ++i) {
            const uint32_t col = b * bs + i;
            if (col < dim_k) block[i] = q_d[col];
        }
        if (qt.rotated) fwht_normalized(block);
        double l1v = 0.0;
        for (uint32_t i = 0; i < bs; ++i) {
            l1v += std::fabs(block[i]);
        }
        l1[b] = l1v;
    }
    double max_row_bound = 0.0;
    for (uint32_t r = 0; r < tokens; ++r) {
        double bound = 0.0;
        for (uint32_t b = 0; b < bpr; ++b) {
            const uint64_t idx = static_cast<uint64_t>(r) * bpr + b;
            const double eps = quant_block_eps(qt.scales[idx], qt.offsets[idx],
                                               qt.asymmetric);
            bound += eps * l1[b];
        }
        max_row_bound = std::max(max_row_bound, bound);
    }
    return std::fabs(attn_scale) * max_row_bound +
           1e-12 * (1.0 + kb.max_row_l2_recon);
}

void output_bounds_from_logit(const MatrixBoundInfo & vb, double logit_bound,
                              uint32_t tokens, double & prob_l1,
                              double & out_l2, double & out_abs) {
    double e = std::max(0.0, logit_bound);
    double tv = 1.0 - std::exp(-2.0 * e);
    if (!(tv >= 0.0)) tv = 0.0;
    prob_l1 = 2.0 * tv + 1e-12 * (1.0 + static_cast<double>(tokens));
    const double round_slack =
        kFpSlackFactor * (1.0 + vb.max_row_l2_recon);
    out_l2 = prob_l1 * vb.max_row_l2_recon +
             vb.row_err_l2 + round_slack +
             1e-12 * (1.0 + vb.max_row_l2_recon);
    out_abs = out_l2;
}

// -----------------------------------------------------------------------------
// Direct logits / output
// -----------------------------------------------------------------------------

CaStatus compute_logits_direct(const CompressedMatrix & k, const float * q,
                               uint32_t tokens, uint32_t dim_k,
                               double attn_scale, std::vector<double> & logits,
                               AttentionStats & st) {
    logits.assign(tokens, 0.0);
    if (k.kind == MatrixKind::LowRank) {
        const LowRankData & lr = k.low_rank;
        const uint32_t r = lr.rank;
        std::vector<double> t(r, 0.0);
        for (uint32_t a = 0; a < r; ++a) {
            double dot = 0.0;
            for (uint32_t d = 0; d < dim_k; ++d) {
                dot += static_cast<double>(lr.vt[a * dim_k + d]) *
                       static_cast<double>(q[d]);
            }
            t[a] = static_cast<double>(lr.s[a]) * dot;
        }
        st.factor_bytes_touched +=
            (static_cast<uint64_t>(r) * dim_k + r) * sizeof(float);
        st.mul_add_ops += static_cast<uint64_t>(r) * dim_k + r;
        for (uint32_t j = 0; j < tokens; ++j) {
            double acc = 0.0;
            for (uint32_t a = 0; a < r; ++a) {
                acc += static_cast<double>(lr.u[j * r + a]) * t[a];
            }
            logits[j] = attn_scale * acc;
        }
        st.factor_bytes_touched +=
            static_cast<uint64_t>(tokens) * r * sizeof(float);
        st.mul_add_ops += static_cast<uint64_t>(tokens) * r + tokens;
        for (double v : logits) {
            if (!std::isfinite(v)) return CaStatus::NonFiniteOutput;
        }
        return CaStatus::Ok;
    }
    if (k.kind == MatrixKind::TensorTrain) {
        const TtData & tt = k.tt;
        std::vector<double> c2(tt.r1, 0.0);
        for (uint32_t qidx = 0; qidx < tt.r1; ++qidx) {
            double dot = 0.0;
            for (uint32_t d = 0; d < dim_k; ++d) {
                dot += static_cast<double>(tt.g2[qidx * dim_k + d]) *
                       static_cast<double>(q[d]);
            }
            c2[qidx] = dot;
        }
        std::vector<double> h(static_cast<size_t>(tt.r0) * tt.d1, 0.0);
        for (uint32_t p = 0; p < tt.r0; ++p) {
            for (uint32_t b = 0; b < tt.d1; ++b) {
                double acc = 0.0;
                for (uint32_t qidx = 0; qidx < tt.r1; ++qidx) {
                    acc += static_cast<double>(
                               tt.g1[(p * tt.d1 + b) * tt.r1 + qidx]) *
                           c2[qidx];
                }
                h[static_cast<size_t>(p) * tt.d1 + b] = acc;
            }
        }
        for (uint32_t a = 0; a < tt.d0; ++a) {
            for (uint32_t b = 0; b < tt.d1; ++b) {
                double acc = 0.0;
                for (uint32_t p = 0; p < tt.r0; ++p) {
                    acc += static_cast<double>(tt.g0[a * tt.r0 + p]) *
                           h[static_cast<size_t>(p) * tt.d1 + b];
                }
                logits[static_cast<size_t>(a) * tt.d1 + b] = attn_scale * acc;
            }
        }
        st.factor_bytes_touched +=
            (tt.g2.size() + tt.g1.size() + tt.g0.size()) * sizeof(float);
        st.mul_add_ops +=
            static_cast<uint64_t>(tt.r1) * dim_k +
            static_cast<uint64_t>(tt.r0) * tt.d1 * tt.r1 +
            static_cast<uint64_t>(tt.d0) * tt.d1 * tt.r0 + tokens;
        for (double v : logits) {
            if (!std::isfinite(v)) return CaStatus::NonFiniteOutput;
        }
        return CaStatus::Ok;
    }
    const RotatedQuantData & qt = k.quant;
    const uint32_t bs = qt.block_size;
    const uint32_t bpr = qt.padded_cols / bs;
    const uint32_t padded = qt.padded_cols;
    const uint32_t qmax_sym = (1u << (qt.bits - 1u)) - 1u;
    const uint32_t qmax_asym = (1u << qt.bits) - 1u;
    const uint32_t max_raw = qt.asymmetric ? qmax_asym : 2u * qmax_sym;
    const size_t cbytes = block_code_bytes(bs, qt.bits);

    std::vector<double> qrot(padded, 0.0);
    std::vector<double> sumq(bpr, 0.0);
    std::vector<double> block(bs, 0.0);
    for (uint32_t b = 0; b < bpr; ++b) {
        std::fill(block.begin(), block.end(), 0.0);
        for (uint32_t i = 0; i < bs; ++i) {
            const uint32_t col = b * bs + i;
            if (col < dim_k) block[i] = static_cast<double>(q[col]);
        }
        if (qt.rotated) fwht_normalized(block);
        double sqsum = 0.0;
        for (uint32_t i = 0; i < bs; ++i) {
            qrot[b * bs + i] = block[i];
            sqsum += block[i];
        }
        sumq[b] = sqsum;
    }
    if (qt.rotated) {
        st.mul_add_ops += fwht_op_proxy(bs, bpr);
    }
    st.factor_bytes_touched +=
        qt.codes.size() + qt.scales.size() * sizeof(float) +
        (qt.asymmetric ? qt.offsets.size() * sizeof(float) : 0u);
    std::vector<uint32_t> codes;
    for (uint32_t j = 0; j < tokens; ++j) {
        double acc = 0.0;
        for (uint32_t b = 0; b < bpr; ++b) {
            const uint64_t idx = static_cast<uint64_t>(j) * bpr + b;
            const uint8_t * src = qt.codes.data() + idx * cbytes;
            const CaStatus ust = unpack_block_codes(src, cbytes, bs, qt.bits,
                                                    max_raw, codes);
            if (ust != CaStatus::Ok) return ust;
            st.code_unpack_ops += bs;
            const double sf = static_cast<double>(qt.scales[idx]);
            double dot = 0.0;
            for (uint32_t i = 0; i < bs; ++i) {
                const double qv = qt.asymmetric
                    ? static_cast<double>(codes[i])
                    : static_cast<double>(codes[i]) - static_cast<double>(qmax_sym);
                dot += qrot[b * bs + i] * qv;
            }
            acc += sf * dot;
            if (qt.asymmetric) acc += static_cast<double>(qt.offsets[idx]) * sumq[b];
            st.mul_add_ops += bs + 2u;
        }
        logits[j] = attn_scale * acc;
        st.mul_add_ops += 1u;
        if (!std::isfinite(logits[j])) return CaStatus::NonFiniteOutput;
    }
    return CaStatus::Ok;
}

CaStatus compute_output_direct(const CompressedMatrix & v,
                               const std::vector<double> & probs,
                               uint32_t tokens, uint32_t dim_v,
                               std::vector<double> & out,
                               AttentionStats & st) {
    out.assign(dim_v, 0.0);
    if (v.kind == MatrixKind::LowRank) {
        const LowRankData & lr = v.low_rank;
        const uint32_t r = lr.rank;
        std::vector<double> coeff(r, 0.0);
        for (uint32_t a = 0; a < r; ++a) {
            double acc = 0.0;
            for (uint32_t j = 0; j < tokens; ++j) {
                acc += probs[j] *
                       static_cast<double>(lr.u[j * r + a]);
            }
            coeff[a] = static_cast<double>(lr.s[a]) * acc;
        }
        for (uint32_t d = 0; d < dim_v; ++d) {
            double acc = 0.0;
            for (uint32_t a = 0; a < r; ++a) {
                acc += coeff[a] * static_cast<double>(lr.vt[a * dim_v + d]);
            }
            out[d] = acc;
        }
        st.factor_bytes_touched +=
            (lr.u.size() + lr.s.size() + lr.vt.size()) * sizeof(float);
        st.mul_add_ops +=
            static_cast<uint64_t>(tokens) * r + r +
            static_cast<uint64_t>(r) * dim_v;
        for (double val : out) {
            if (!std::isfinite(val)) return CaStatus::NonFiniteOutput;
        }
        return CaStatus::Ok;
    }
    if (v.kind == MatrixKind::TensorTrain) {
        const TtData & tt = v.tt;
        std::vector<double> h(static_cast<size_t>(tt.r0) * tt.d1, 0.0);
        for (uint32_t a = 0; a < tt.d0; ++a) {
            for (uint32_t b = 0; b < tt.d1; ++b) {
                const double pv = probs[static_cast<size_t>(a) * tt.d1 + b];
                for (uint32_t p = 0; p < tt.r0; ++p) {
                    h[static_cast<size_t>(p) * tt.d1 + b] +=
                        pv * static_cast<double>(tt.g0[a * tt.r0 + p]);
                }
            }
        }
        std::vector<double> c(tt.r1, 0.0);
        for (uint32_t p = 0; p < tt.r0; ++p) {
            for (uint32_t b = 0; b < tt.d1; ++b) {
                const double hv = h[static_cast<size_t>(p) * tt.d1 + b];
                for (uint32_t q = 0; q < tt.r1; ++q) {
                    c[q] += hv * static_cast<double>(
                        tt.g1[(p * tt.d1 + b) * tt.r1 + q]);
                }
            }
        }
        for (uint32_t d = 0; d < dim_v; ++d) {
            double acc = 0.0;
            for (uint32_t q = 0; q < tt.r1; ++q) {
                acc += c[q] * static_cast<double>(tt.g2[q * dim_v + d]);
            }
            out[d] = acc;
        }
        st.factor_bytes_touched +=
            (tt.g0.size() + tt.g1.size() + tt.g2.size()) * sizeof(float);
        st.mul_add_ops +=
            static_cast<uint64_t>(tt.d0) * tt.d1 * tt.r0 +
            static_cast<uint64_t>(tt.r0) * tt.d1 * tt.r1 +
            static_cast<uint64_t>(tt.r1) * dim_v;
        for (double val : out) {
            if (!std::isfinite(val)) return CaStatus::NonFiniteOutput;
        }
        return CaStatus::Ok;
    }
    const RotatedQuantData & qt = v.quant;
    const uint32_t bs = qt.block_size;
    const uint32_t bpr = qt.padded_cols / bs;
    const uint32_t padded = qt.padded_cols;
    const uint32_t qmax_sym = (1u << (qt.bits - 1u)) - 1u;
    const uint32_t qmax_asym = (1u << qt.bits) - 1u;
    const uint32_t max_raw = qt.asymmetric ? qmax_asym : 2u * qmax_sym;
    const size_t cbytes = block_code_bytes(bs, qt.bits);

    std::vector<double> y(padded, 0.0);
    std::vector<uint32_t> codes;
    for (uint32_t j = 0; j < tokens; ++j) {
        const double pj = probs[j];
        for (uint32_t b = 0; b < bpr; ++b) {
            const uint64_t idx = static_cast<uint64_t>(j) * bpr + b;
            const uint8_t * src = qt.codes.data() + idx * cbytes;
            const CaStatus ust = unpack_block_codes(src, cbytes, bs, qt.bits,
                                                    max_raw, codes);
            if (ust != CaStatus::Ok) return ust;
            st.code_unpack_ops += bs;
            const double sf = static_cast<double>(qt.scales[idx]);
            const double w = pj * sf;
            const double woff = qt.asymmetric
                ? pj * static_cast<double>(qt.offsets[idx]) : 0.0;
            for (uint32_t i = 0; i < bs; ++i) {
                const double qv = qt.asymmetric
                    ? static_cast<double>(codes[i])
                    : static_cast<double>(codes[i]) - static_cast<double>(qmax_sym);
                y[b * bs + i] += w * qv + woff;
            }
            st.mul_add_ops += bs + (qt.asymmetric ? bs : 0u) + 2u;
        }
    }
    std::vector<double> block(bs, 0.0);
    for (uint32_t b = 0; b < bpr; ++b) {
        for (uint32_t i = 0; i < bs; ++i) block[i] = y[b * bs + i];
        if (qt.rotated) fwht_normalized(block);
        for (uint32_t i = 0; i < bs; ++i) {
            const uint32_t col = b * bs + i;
            if (col < dim_v) out[col] = block[i];
        }
    }
    if (qt.rotated) st.mul_add_ops += fwht_op_proxy(bs, bpr);
    st.factor_bytes_touched +=
        qt.codes.size() + qt.scales.size() * sizeof(float) +
        (qt.asymmetric ? qt.offsets.size() * sizeof(float) : 0u);
    for (double val : out) {
        if (!std::isfinite(val)) return CaStatus::NonFiniteOutput;
    }
    return CaStatus::Ok;
}

// -----------------------------------------------------------------------------
// Dense decompression / dense attention
// -----------------------------------------------------------------------------

CaStatus decompress_matrix_internal(const CompressedMatrix & m,
                                    std::vector<float> & out,
                                    AttentionStats * st) {
    const uint32_t rows = m.rows;
    const uint32_t cols = m.cols;
    uint64_t elems = 0;
    if (!checked_mul_u64(rows, cols, elems)) return CaStatus::ShapeOverflow;
    out.assign(static_cast<size_t>(elems), 0.0f);
    uint64_t ops = 0;
    if (m.kind == MatrixKind::LowRank) {
        const LowRankData & lr = m.low_rank;
        const uint32_t r = lr.rank;
        std::vector<double> us(r, 0.0);
        for (uint32_t j = 0; j < rows; ++j) {
            for (uint32_t a = 0; a < r; ++a) {
                us[a] = static_cast<double>(lr.u[j * r + a]) *
                        static_cast<double>(lr.s[a]);
            }
            for (uint32_t d = 0; d < cols; ++d) {
                double acc = 0.0;
                for (uint32_t a = 0; a < r; ++a) {
                    acc += us[a] * static_cast<double>(lr.vt[a * cols + d]);
                }
                out[static_cast<size_t>(j) * cols + d] = static_cast<float>(acc);
            }
        }
        ops = static_cast<uint64_t>(rows) * cols * r +
              static_cast<uint64_t>(rows) * r;
        if (st != nullptr) {
            st->factor_bytes_touched +=
                (lr.u.size() + lr.s.size() + lr.vt.size()) * sizeof(float);
        }
    } else if (m.kind == MatrixKind::TensorTrain) {
        const TtData & tt = m.tt;
        std::vector<double> coeff(tt.r1, 0.0);
        for (uint32_t a = 0; a < tt.d0; ++a) {
            for (uint32_t b = 0; b < tt.d1; ++b) {
                for (uint32_t q = 0; q < tt.r1; ++q) {
                    double acc = 0.0;
                    for (uint32_t p = 0; p < tt.r0; ++p) {
                        acc += static_cast<double>(tt.g0[a * tt.r0 + p]) *
                               static_cast<double>(
                                   tt.g1[(p * tt.d1 + b) * tt.r1 + q]);
                    }
                    coeff[q] = acc;
                }
                const uint32_t row = a * tt.d1 + b;
                for (uint32_t d = 0; d < cols; ++d) {
                    double acc = 0.0;
                    for (uint32_t q = 0; q < tt.r1; ++q) {
                        acc += coeff[q] *
                               static_cast<double>(tt.g2[q * cols + d]);
                    }
                    out[static_cast<size_t>(row) * cols + d] =
                        static_cast<float>(acc);
                }
            }
        }
        ops = static_cast<uint64_t>(rows) * tt.r0 * tt.r1 +
              static_cast<uint64_t>(rows) * tt.r1 * cols;
        if (st != nullptr) {
            st->factor_bytes_touched +=
                (tt.g0.size() + tt.g1.size() + tt.g2.size()) * sizeof(float);
        }
    } else {
        const RotatedQuantData & qt = m.quant;
        const uint32_t bs = qt.block_size;
        const uint32_t bpr = qt.padded_cols / bs;
        const uint32_t padded = qt.padded_cols;
        const uint32_t qmax_sym = (1u << (qt.bits - 1u)) - 1u;
        const uint32_t qmax_asym = (1u << qt.bits) - 1u;
        const uint32_t max_raw = qt.asymmetric ? qmax_asym : 2u * qmax_sym;
        const size_t cbytes = block_code_bytes(bs, qt.bits);
        std::vector<double> y(bs, 0.0);
        std::vector<uint32_t> codes;
        for (uint32_t r = 0; r < rows; ++r) {
            for (uint32_t b = 0; b < bpr; ++b) {
                const uint64_t idx = static_cast<uint64_t>(r) * bpr + b;
                const uint8_t * src = qt.codes.data() + idx * cbytes;
                const CaStatus ust = unpack_block_codes(src, cbytes, bs,
                                                        qt.bits, max_raw, codes);
                if (ust != CaStatus::Ok) return ust;
                const double sf = static_cast<double>(qt.scales[idx]);
                const double off = qt.asymmetric
                    ? static_cast<double>(qt.offsets[idx]) : 0.0;
                for (uint32_t i = 0; i < bs; ++i) {
                    const double qv = qt.asymmetric
                        ? static_cast<double>(codes[i])
                        : static_cast<double>(codes[i]) - static_cast<double>(qmax_sym);
                    y[i] = sf * qv + off;
                }
                if (qt.rotated) fwht_normalized(y);
                for (uint32_t i = 0; i < bs; ++i) {
                    const uint32_t col = b * bs + i;
                    if (col < cols) {
                        out[static_cast<size_t>(r) * cols + col] =
                            static_cast<float>(y[i]);
                    }
                }
                if (st != nullptr) st->code_unpack_ops += bs;
            }
        }
        ops = static_cast<uint64_t>(rows) * padded *
                  (qt.asymmetric ? 2u : 1u) +
              (qt.rotated ? fwht_op_proxy(bs, bpr * rows) : 0u);
        if (st != nullptr) {
            st->factor_bytes_touched +=
                qt.codes.size() + qt.scales.size() * sizeof(float) +
                (qt.asymmetric ? qt.offsets.size() * sizeof(float) : 0u);
        }
    }
    if (!all_finite_f(out)) return CaStatus::NonFiniteOutput;
    if (st != nullptr) {
        st->decompress_mul_add_ops += ops;
        st->mul_add_ops += ops;
        st->dense_bytes_touched += elems * sizeof(float);
        st->kv_materialized_values += elems;
        st->materialized_kv = true;
    }
    return CaStatus::Ok;
}

CaStatus softmax_row(const double * logits, double * probs, uint32_t tokens,
                     double & residual, uint64_t & exp_ops) {
    double mx = logits[0];
    for (uint32_t j = 1; j < tokens; ++j) {
        if (!std::isfinite(logits[j])) return CaStatus::NonFiniteOutput;
        mx = std::max(mx, logits[j]);
    }
    if (!std::isfinite(mx)) return CaStatus::NonFiniteOutput;
    double sum = 0.0;
    for (uint32_t j = 0; j < tokens; ++j) {
        const double e = std::exp(logits[j] - mx);
        if (!std::isfinite(e)) return CaStatus::NonFiniteOutput;
        probs[j] = e;
        sum += e;
    }
    exp_ops += tokens;
    if (!std::isfinite(sum) || !(sum > 0.0)) return CaStatus::NormalizationError;
    double sump = 0.0;
    for (uint32_t j = 0; j < tokens; ++j) {
        probs[j] /= sum;
        if (!std::isfinite(probs[j]) || probs[j] < 0.0) {
            return CaStatus::NonFiniteOutput;
        }
        sump += probs[j];
    }
    if (!std::isfinite(sump)) return CaStatus::NormalizationError;
    residual = std::fabs(sump - 1.0);
    if (residual > 1e-6) return CaStatus::NormalizationError;
    return CaStatus::Ok;
}

CaStatus dense_attention_core(const float * queries, uint32_t num_queries,
                              const float * dense_k, const float * dense_v,
                              uint32_t tokens, uint32_t dim_k, uint32_t dim_v,
                              double attn_scale, AttentionResult & out,
                              AttentionStats & st) {
    const uint64_t qtokens = static_cast<uint64_t>(num_queries) * tokens;
    const uint64_t qout = static_cast<uint64_t>(num_queries) * dim_v;
    out.logits.assign(static_cast<size_t>(qtokens), 0.0);
    out.probs.assign(static_cast<size_t>(qtokens), 0.0);
    out.output.assign(static_cast<size_t>(qout), 0.0);
    double max_residual = 0.0;
    for (uint32_t qi = 0; qi < num_queries; ++qi) {
        const float * qp = queries + static_cast<size_t>(qi) * dim_k;
        double * lrow = out.logits.data() + static_cast<size_t>(qi) * tokens;
        double * prow = out.probs.data() + static_cast<size_t>(qi) * tokens;
        for (uint32_t j = 0; j < tokens; ++j) {
            const float * kp = dense_k + static_cast<size_t>(j) * dim_k;
            double acc = 0.0;
            for (uint32_t d = 0; d < dim_k; ++d) {
                acc += static_cast<double>(kp[d]) * static_cast<double>(qp[d]);
            }
            lrow[j] = acc * attn_scale;
            if (!std::isfinite(lrow[j])) return CaStatus::NonFiniteOutput;
        }
        st.mul_add_ops += static_cast<uint64_t>(tokens) * dim_k + tokens;
        st.dense_bytes_touched +=
            static_cast<uint64_t>(tokens) * dim_k * sizeof(float);
        double residual = 0.0;
        CaStatus sst = softmax_row(lrow, prow, tokens, residual, st.exp_ops);
        if (sst != CaStatus::Ok) return sst;
        max_residual = std::max(max_residual, residual);
        double * orow = out.output.data() + static_cast<size_t>(qi) * dim_v;
        for (uint32_t d = 0; d < dim_v; ++d) {
            double acc = 0.0;
            for (uint32_t j = 0; j < tokens; ++j) {
                acc += prow[j] *
                       static_cast<double>(
                           dense_v[static_cast<size_t>(j) * dim_v + d]);
            }
            orow[d] = acc;
            if (!std::isfinite(orow[d])) return CaStatus::NonFiniteOutput;
        }
        st.mul_add_ops += static_cast<uint64_t>(tokens) * dim_v;
        st.dense_bytes_touched +=
            static_cast<uint64_t>(tokens) * dim_v * sizeof(float);
    }
    st.normalization_max_residual = max_residual;
    return CaStatus::Ok;
}

// -----------------------------------------------------------------------------
// Receipts / hashing
// -----------------------------------------------------------------------------

std::string hash_floats_le(const float * data, uint64_t count) {
    std::vector<uint8_t> bytes;
    bytes.reserve(static_cast<size_t>(count) * 4u);
    for (uint64_t i = 0; i < count; ++i) push_f32(bytes, data[i]);
    uint8_t digest[32];
    sha256_bytes(bytes.empty() ? nullptr : bytes.data(), bytes.size(), digest);
    return digest_hex(digest);
}

std::string hash_doubles_le(const std::vector<double> & data) {
    std::vector<uint8_t> bytes;
    bytes.reserve(data.size() * 8u);
    for (double v : data) push_f64(bytes, v);
    uint8_t digest[32];
    sha256_bytes(bytes.empty() ? nullptr : bytes.data(), bytes.size(), digest);
    return digest_hex(digest);
}

void fail_result(AttentionResult & out, CaStatus st) {
    const std::string reason = ca_status_reason(st);
    out = AttentionResult{};
    out.status = st;
    out.reason = reason;
}

void finalize_result(AttentionResult & out, const AttentionLayout * layout,
                     const float * queries, uint32_t num_queries,
                     bool is_exact) {
    out.status = CaStatus::Ok;
    out.reason = "OK";
    if (is_exact) {
        out.computation_mode = "exact";
        out.layout_seal_hex = "none";
    } else if (out.stats.materialized_kv) {
        out.computation_mode = "control";
        out.layout_seal_hex = layout != nullptr ? layout->seal_sha256_hex : "none";
    } else {
        out.computation_mode = "direct";
        out.layout_seal_hex = layout != nullptr ? layout->seal_sha256_hex : "none";
    }
    out.queries_sha256_hex =
        hash_floats_le(queries, static_cast<uint64_t>(num_queries) * out.dim_k);
    out.logits_sha256_hex = hash_doubles_le(out.logits);
    out.probs_sha256_hex = hash_doubles_le(out.probs);
    out.output_sha256_hex = hash_doubles_le(out.output);
    {
        std::vector<double> all_bounds;
        all_bounds.reserve(out.logit_abs_error_bound.size() +
                           out.prob_l1_error_bound.size() +
                           out.output_l2_error_bound.size() +
                           out.output_abs_error_bound.size());
        all_bounds.insert(all_bounds.end(),
                          out.logit_abs_error_bound.begin(),
                          out.logit_abs_error_bound.end());
        all_bounds.insert(all_bounds.end(),
                          out.prob_l1_error_bound.begin(),
                          out.prob_l1_error_bound.end());
        all_bounds.insert(all_bounds.end(),
                          out.output_l2_error_bound.begin(),
                          out.output_l2_error_bound.end());
        all_bounds.insert(all_bounds.end(),
                          out.output_abs_error_bound.begin(),
                          out.output_abs_error_bound.end());
        out.bounds_sha256_hex = hash_doubles_le(all_bounds);
    }
    const uint64_t terms =
        static_cast<uint64_t>(num_queries) *
        (2u * out.tokens + out.dim_v + 4u);
    const uint64_t reads =
        static_cast<uint64_t>(num_queries) * (2u * out.tokens);
    out.stats.result_bytes_touched = (terms + reads) * sizeof(double);
    out.stats.total_bytes_touched =
        out.stats.factor_bytes_touched + out.stats.dense_bytes_touched +
        out.stats.query_bytes_touched + out.stats.result_bytes_touched;
    out.receipt_canonical = ca_receipt_canonical(out);
    out.receipt_sha256_hex = ca_sha256_hex(
        reinterpret_cast<const uint8_t *>(out.receipt_canonical.data()),
        out.receipt_canonical.size());
}

double max_bound_value(const std::vector<double> & bounds) {
    double m = 0.0;
    for (double v : bounds) m = std::max(m, v);
    return m;
}

} // namespace

// -----------------------------------------------------------------------------
// Public status / hashing / notice
// -----------------------------------------------------------------------------

const char * ca_status_reason(CaStatus status) noexcept {
    switch (status) {
        case CaStatus::Ok:                 return "OK";
        case CaStatus::NullPointer:        return "RED:null-pointer";
        case CaStatus::InvalidArgument:    return "RED:invalid-argument";
        case CaStatus::EmptyInput:         return "NODATA:empty-input";
        case CaStatus::ShapeMismatch:      return "NODATA:shape-mismatch";
        case CaStatus::InvalidConfig:      return "NODATA:invalid-config";
        case CaStatus::InvalidQuantBits:   return "NODATA:invalid-quant-bits";
        case CaStatus::UnsupportedFormat:  return "NODATA:unsupported-format";
        case CaStatus::ShapeOverflow:      return "RED:shape-overflow";
        case CaStatus::NonFiniteInput:     return "RED:non-finite-input";
        case CaStatus::InvalidRank:        return "RED:invalid-rank";
        case CaStatus::InvalidScale:       return "RED:invalid-scale";
        case CaStatus::InvalidCode:        return "RED:invalid-code";
        case CaStatus::OverflowLimit:      return "RED:overflow-limit";
        case CaStatus::TruncatedWire:      return "RED:truncated-wire";
        case CaStatus::BadMagic:           return "RED:bad-magic";
        case CaStatus::UnsupportedVersion: return "RED:unsupported-version";
        case CaStatus::ChecksumMismatch:   return "RED:checksum-mismatch";
        case CaStatus::MalformedWire:      return "RED:malformed-wire";
        case CaStatus::UnsealedLayout:     return "RED:unsealed-layout";
        case CaStatus::SealMismatch:       return "RED:seal-mismatch";
        case CaStatus::NormalizationError: return "RED:normalization-error";
        case CaStatus::NonFiniteOutput:    return "RED:non-finite-output";
        case CaStatus::DecompressFailed:   return "RED:decompress-failed";
        case CaStatus::DigestMismatch:     return "RED:digest-mismatch";
    }
    return "RED:unknown-status";
}

const char * ca_status_reason(int32_t rc) noexcept {
    return ca_status_reason(static_cast<CaStatus>(rc));
}

const char * ca_execution_class() noexcept {
    return "CLASSICAL-CPU:compressed-domain-attention";
}

const char * ca_claim_notice() noexcept {
    return "SYNTHETIC fixtures only; classical CPU prototype; no quantum algorithm or speedup claim";
}

uint64_t ca_fnv1a64(const uint8_t * data, size_t len) noexcept {
    uint64_t h = kFnvOffsetBasis;
    for (size_t i = 0; i < len; ++i) {
        h ^= static_cast<uint64_t>(data[i]);
        h *= kFnvPrime;
    }
    return h;
}

void ca_sha256(const uint8_t * data, size_t len, uint8_t out[32]) {
    sha256_bytes(data, len, out);
}

std::string ca_sha256_hex(const uint8_t * data, size_t len) {
    uint8_t digest[32];
    sha256_bytes(data, len, digest);
    return digest_hex(digest);
}

// -----------------------------------------------------------------------------
// Factor construction
// -----------------------------------------------------------------------------

CaStatus ca_factor_low_rank(const float * dense, uint32_t rows, uint32_t cols,
                            uint32_t rank, CompressedMatrix & out) {
    out = CompressedMatrix{};
    uint64_t elems = 0;
    CaStatus st = validate_dense_input(dense, rows, cols, elems);
    if (st != CaStatus::Ok) return st;
    if (rank == 0 || rank > kMaxRank || rank > std::min(rows, cols)) {
        return CaStatus::InvalidRank;
    }
    std::vector<double> A(static_cast<size_t>(elems), 0.0);
    for (uint64_t i = 0; i < elems; ++i) A[i] = static_cast<double>(dense[i]);
    DenseSvd svd;
    low_rank_svd_dense(A, rows, cols, rank, svd);

    out.kind = MatrixKind::LowRank;
    out.rows = rows;
    out.cols = cols;
    out.low_rank.rank = rank;
    out.low_rank.u.resize(static_cast<size_t>(rows) * rank);
    out.low_rank.s.resize(rank);
    out.low_rank.vt.resize(static_cast<size_t>(rank) * cols);
    for (size_t i = 0; i < out.low_rank.u.size(); ++i) {
        out.low_rank.u[i] = static_cast<float>(svd.u[i]);
    }
    for (uint32_t a = 0; a < rank; ++a) {
        out.low_rank.s[a] = static_cast<float>(svd.s[a]);
    }
    for (size_t i = 0; i < out.low_rank.vt.size(); ++i) {
        out.low_rank.vt[i] = static_cast<float>(svd.vt[i]);
    }
    if (!all_finite_f(out.low_rank.u) || !all_finite_f(out.low_rank.s) ||
        !all_finite_f(out.low_rank.vt)) {
        out = CompressedMatrix{};
        return CaStatus::NonFiniteOutput;
    }
    for (float sv : out.low_rank.s) {
        if (sv < 0.0f) {
            out = CompressedMatrix{};
            return CaStatus::InvalidScale;
        }
    }
    std::vector<double> recon;
    measure_factor_error(A, out, recon, out);
    return CaStatus::Ok;
}

CaStatus ca_factor_tt(const float * dense, uint32_t rows, uint32_t cols,
                      uint32_t d1, uint32_t rank0, uint32_t rank1,
                      CompressedMatrix & out) {
    out = CompressedMatrix{};
    uint64_t elems = 0;
    CaStatus st = validate_dense_input(dense, rows, cols, elems);
    if (st != CaStatus::Ok) return st;
    if (d1 == 0 || rows % d1 != 0) return CaStatus::ShapeMismatch;
    const uint32_t d0 = rows / d1;
    if (d0 == 0) return CaStatus::ShapeMismatch;
    if (rank0 == 0 || rank1 == 0 || rank0 > kMaxRank || rank1 > kMaxRank) {
        return CaStatus::InvalidRank;
    }
    const uint64_t d1cols = static_cast<uint64_t>(d1) * cols;
    if (rank0 > d0 || static_cast<uint64_t>(rank0) > d1cols) {
        return CaStatus::InvalidRank;
    }
    const uint64_t r0d1 = static_cast<uint64_t>(rank0) * d1;
    if (static_cast<uint64_t>(rank1) > r0d1 ||
        static_cast<uint64_t>(rank1) > cols) {
        return CaStatus::InvalidRank;
    }
    uint64_t m1_elems = 0, m2_elems = 0, g0_elems = 0, g1_elems = 0, g2_elems = 0;
    if (!checked_mul_u64(d0, d1cols, m1_elems) ||
        !checked_mul_u64(r0d1, cols, m2_elems) ||
        !checked_mul_u64(d0, rank0, g0_elems) ||
        !checked_mul_u64(r0d1, rank1, g1_elems) ||
        !checked_mul_u64(rank1, cols, g2_elems) ||
        m1_elems > kMaxElements || m2_elems > kMaxElements ||
        g0_elems > kMaxFactorValues || g1_elems > kMaxFactorValues ||
        g2_elems > kMaxFactorValues) {
        return CaStatus::ShapeOverflow;
    }
    std::vector<double> dense_d(static_cast<size_t>(elems), 0.0);
    for (uint64_t i = 0; i < elems; ++i) dense_d[i] = static_cast<double>(dense[i]);

    // Stage 1: A reshaped [d0, d1*cols] -> U0 S0 Vt0, G0 = U0 S0.
    std::vector<double> M1(static_cast<size_t>(m1_elems), 0.0);
    for (uint32_t a = 0; a < d0; ++a) {
        for (uint32_t b = 0; b < d1; ++b) {
            const size_t dst_row = a;
            const size_t src_row = static_cast<size_t>(a) * d1 + b;
            for (uint32_t d = 0; d < cols; ++d) {
                M1[dst_row * d1cols + static_cast<size_t>(b) * cols + d] =
                    dense_d[src_row * cols + d];
            }
        }
    }
    DenseSvd sv1;
    low_rank_svd_dense(M1, d0, static_cast<uint32_t>(d1cols), rank0, sv1);
    std::vector<double> G0(static_cast<size_t>(g0_elems), 0.0);
    for (uint32_t a = 0; a < d0; ++a) {
        for (uint32_t p = 0; p < rank0; ++p) {
            G0[a * rank0 + p] = sv1.u[a * rank0 + p] * sv1.s[p];
        }
    }
    // M2: reshape Vt0 [rank0, d1*cols] -> [rank0*d1, cols].
    std::vector<double> M2(static_cast<size_t>(m2_elems), 0.0);
    for (uint32_t p = 0; p < rank0; ++p) {
        for (uint32_t b = 0; b < d1; ++b) {
            const size_t row = static_cast<size_t>(p) * d1 + b;
            for (uint32_t d = 0; d < cols; ++d) {
                M2[row * cols + d] = sv1.vt[p * d1cols +
                                             static_cast<size_t>(b) * cols + d];
            }
        }
    }
    DenseSvd sv2;
    low_rank_svd_dense(M2, static_cast<uint32_t>(r0d1), cols, rank1, sv2);
    std::vector<double> G1(static_cast<size_t>(g1_elems), 0.0);
    for (uint32_t p = 0; p < rank0; ++p) {
        for (uint32_t b = 0; b < d1; ++b) {
            const size_t row = static_cast<size_t>(p) * d1 + b;
            for (uint32_t q = 0; q < rank1; ++q) {
                G1[row * rank1 + q] = sv2.u[row * rank1 + q] * sv2.s[q];
            }
        }
    }
    std::vector<double> G2(static_cast<size_t>(g2_elems), 0.0);
    for (size_t i = 0; i < G2.size(); ++i) G2[i] = sv2.vt[i];

    out.kind = MatrixKind::TensorTrain;
    out.rows = rows;
    out.cols = cols;
    out.tt.d0 = d0;
    out.tt.d1 = d1;
    out.tt.r0 = rank0;
    out.tt.r1 = rank1;
    out.tt.g0.resize(static_cast<size_t>(g0_elems));
    out.tt.g1.resize(static_cast<size_t>(g1_elems));
    out.tt.g2.resize(static_cast<size_t>(g2_elems));
    for (size_t i = 0; i < out.tt.g0.size(); ++i) out.tt.g0[i] = static_cast<float>(G0[i]);
    for (size_t i = 0; i < out.tt.g1.size(); ++i) out.tt.g1[i] = static_cast<float>(G1[i]);
    for (size_t i = 0; i < out.tt.g2.size(); ++i) out.tt.g2[i] = static_cast<float>(G2[i]);
    if (!all_finite_f(out.tt.g0) || !all_finite_f(out.tt.g1) ||
        !all_finite_f(out.tt.g2)) {
        out = CompressedMatrix{};
        return CaStatus::NonFiniteOutput;
    }
    std::vector<double> recon;
    measure_factor_error(dense_d, out, recon, out);
    return CaStatus::Ok;
}

CaStatus ca_factor_quant_rotated(const float * dense, uint32_t rows,
                                 uint32_t cols, uint32_t block_size,
                                 uint8_t bits, bool asymmetric,
                                 CompressedMatrix & out) {
    out = CompressedMatrix{};
    uint64_t elems = 0;
    CaStatus st = validate_dense_input(dense, rows, cols, elems);
    if (st != CaStatus::Ok) return st;
    if (bits < kMinQuantBits || bits > kMaxQuantBits) {
        return CaStatus::InvalidQuantBits;
    }
    if (block_size == 0 || block_size > kMaxBlockSize ||
        !is_pow2(block_size)) {
        return CaStatus::InvalidConfig;
    }
    const uint64_t bpr = (static_cast<uint64_t>(cols) + block_size - 1u) /
                         block_size;
    uint64_t padded = 0, total_blocks = 0;
    if (!checked_mul_u64(bpr, block_size, padded) ||
        !checked_mul_u64(rows, bpr, total_blocks) ||
        total_blocks > kMaxQuantBlocks) {
        return CaStatus::ShapeOverflow;
    }
    const uint64_t cbytes = block_code_bytes(block_size, bits);
    uint64_t code_total = 0;
    if (!checked_mul_u64(total_blocks, cbytes, code_total) ||
        code_total > kMaxFactorValues) {
        return CaStatus::ShapeOverflow;
    }
    out.kind = MatrixKind::RotatedQuant;
    out.rows = rows;
    out.cols = cols;
    out.quant.block_size = block_size;
    out.quant.padded_cols = static_cast<uint32_t>(padded);
    out.quant.bits = bits;
    out.quant.rotated = true;
    out.quant.asymmetric = asymmetric;
    out.quant.scales.assign(static_cast<size_t>(total_blocks), 0.0f);
    out.quant.offsets.assign(static_cast<size_t>(total_blocks), 0.0f);
    out.quant.codes.assign(static_cast<size_t>(code_total), 0u);

    const uint32_t qmax_sym = (1u << (bits - 1u)) - 1u;
    const uint32_t qmax_asym = (1u << bits) - 1u;
    double frob_sq = 0.0;
    double max_row_sq = 0.0;
    double max_abs_rot = 0.0;
    std::vector<double> block(block_size, 0.0);
    std::vector<uint32_t> codes(block_size, 0u);
    for (uint32_t r = 0; r < rows; ++r) {
        double row_sq = 0.0;
        for (uint32_t b = 0; b < static_cast<uint32_t>(bpr); ++b) {
            const uint64_t idx = static_cast<uint64_t>(r) * bpr + b;
            std::fill(block.begin(), block.end(), 0.0);
            for (uint32_t i = 0; i < block_size; ++i) {
                const uint32_t col = b * block_size + i;
                if (col < cols) {
                    block[i] = static_cast<double>(
                        dense[static_cast<size_t>(r) * cols + col]);
                }
            }
            if (out.quant.rotated) fwht_normalized(block);
            float sf = 0.0f;
            float off = 0.0f;
            if (!asymmetric) {
                double maxab = 0.0;
                for (double v : block) maxab = std::max(maxab, std::fabs(v));
                if (maxab == 0.0) {
                    sf = 0.0f;
                    for (uint32_t i = 0; i < block_size; ++i) codes[i] = qmax_sym;
                } else {
                    const double exact = maxab / static_cast<double>(qmax_sym);
                    sf = std::nextafter(static_cast<float>(exact),
                                        std::numeric_limits<float>::infinity());
                    if (!std::isfinite(sf) || sf < 0.0f) {
                        out = CompressedMatrix{};
                        return CaStatus::InvalidScale;
                    }
                    for (uint32_t i = 0; i < block_size; ++i) {
                        double q = block[i] / static_cast<double>(sf);
                        if (q > static_cast<double>(qmax_sym)) q = qmax_sym;
                        if (q < -static_cast<double>(qmax_sym)) q = -double(qmax_sym);
                        long qi = round_half_away(q);
                        if (qi < -static_cast<long>(qmax_sym)) qi = -static_cast<long>(qmax_sym);
                        if (qi > static_cast<long>(qmax_sym)) qi = static_cast<long>(qmax_sym);
                        codes[i] = static_cast<uint32_t>(qi + static_cast<long>(qmax_sym));
                    }
                }
                off = 0.0f;
            } else {
                double mn = block[0], mx = block[0];
                for (double v : block) {
                    mn = std::min(mn, v);
                    mx = std::max(mx, v);
                }
                off = static_cast<float>(mn);
                const double off_d = static_cast<double>(off);
                if (mx == mn) {
                    sf = 0.0f;
                    for (uint32_t i = 0; i < block_size; ++i) codes[i] = 0u;
                } else {
                    double exact = (mx - off_d) / static_cast<double>(qmax_asym);
                    if (exact < 0.0) exact = 0.0;
                    sf = std::nextafter(static_cast<float>(exact),
                                        std::numeric_limits<float>::infinity());
                    if (!std::isfinite(sf) || sf < 0.0f) {
                        out = CompressedMatrix{};
                        return CaStatus::InvalidScale;
                    }
                    for (uint32_t i = 0; i < block_size; ++i) {
                        double q = (block[i] - off_d) / static_cast<double>(sf);
                        if (q < 0.0) q = 0.0;
                        if (q > static_cast<double>(qmax_asym)) q = qmax_asym;
                        long qi = round_half_away(q);
                        if (qi < 0) qi = 0;
                        if (qi > static_cast<long>(qmax_asym)) qi = static_cast<long>(qmax_asym);
                        codes[i] = static_cast<uint32_t>(qi);
                    }
                }
            }
            out.quant.scales[idx] = sf;
            out.quant.offsets[idx] = off;
            pack_block_codes(out.quant.codes.data() + idx * cbytes,
                             static_cast<size_t>(cbytes), codes, bits);
            for (uint32_t i = 0; i < block_size; ++i) {
                double recon = asymmetric
                    ? static_cast<double>(sf) * static_cast<double>(codes[i]) +
                          static_cast<double>(off)
                    : static_cast<double>(sf) *
                          (static_cast<double>(codes[i]) -
                           static_cast<double>(qmax_sym));
                const double err = block[i] - recon;
                row_sq += err * err;
                frob_sq += err * err;
                max_abs_rot = std::max(max_abs_rot, std::fabs(err));
            }
        }
        max_row_sq = std::max(max_row_sq, row_sq);
    }
    out.frobenius_error_bound = std::sqrt(frob_sq) + 1e-12;
    out.max_row_l2_error_bound = std::sqrt(max_row_sq) + 1e-12;
    out.max_abs_error_bound =
        std::sqrt(static_cast<double>(padded)) * max_abs_rot + 1e-12;
    if (!all_finite_f(out.quant.scales) || !all_finite_f(out.quant.offsets)) {
        out = CompressedMatrix{};
        return CaStatus::NonFiniteOutput;
    }
    return CaStatus::Ok;
}

CaStatus ca_parse_kvql_wire(const uint8_t * wire, size_t wire_len,
                            uint32_t rows, uint32_t cols,
                            CompressedMatrix & out) {
    out = CompressedMatrix{};
    if (wire == nullptr) return CaStatus::NullPointer;
    if (rows == 0 || cols == 0) return CaStatus::EmptyInput;
    uint64_t elements64 = 0;
    if (!checked_mul_u64(rows, cols, elements64) ||
        elements64 > kMaxElements || rows > kMaxRows || cols > kMaxCols) {
        return CaStatus::ShapeOverflow;
    }
    if (wire_len < 40u) return CaStatus::TruncatedWire;
    if (std::memcmp(wire, "KVQL", 4) != 0) return CaStatus::BadMagic;
    const uint16_t version = read_u16(wire + 4);
    if (version != 1) return CaStatus::UnsupportedVersion;
    const uint8_t flags = wire[6];
    if ((flags & ~0x0Fu) != 0u) return CaStatus::MalformedWire;
    const bool rotated = (flags & 0x01u) != 0u;
    const bool asymmetric = (flags & 0x02u) != 0u;
    const bool raw = (flags & 0x04u) != 0u;
    const bool codebook = (flags & 0x08u) != 0u;
    if (raw || codebook) return CaStatus::UnsupportedFormat;
    const uint8_t bits = wire[7];
    if (bits < kMinQuantBits || bits > kMaxQuantBits) {
        return CaStatus::InvalidQuantBits;
    }
    const uint32_t block_size = read_u32(wire + 8);
    const uint32_t elements = read_u32(wire + 12);
    const uint32_t num_blocks = read_u32(wire + 16);
    if (read_u32(wire + 20) != 0u) return CaStatus::MalformedWire;
    const uint64_t payload_bytes = read_u64(wire + 24);
    const uint64_t stored_checksum = read_u64(wire + 32);
    if (wire_len < 40u) return CaStatus::TruncatedWire;
    const uint64_t available = static_cast<uint64_t>(wire_len) - 40u;
    if (payload_bytes > available) return CaStatus::TruncatedWire;
    if (payload_bytes < available) return CaStatus::MalformedWire;
    if (elements != static_cast<uint32_t>(elements64)) {
        return CaStatus::ShapeMismatch;
    }
    if (block_size == 0 || block_size > kMaxBlockSize) {
        return CaStatus::InvalidConfig;
    }
    if (rotated && !is_pow2(block_size)) return CaStatus::InvalidConfig;
    if (cols % block_size != 0u) return CaStatus::UnsupportedFormat;
    const uint64_t bpr = cols / block_size;
    const uint64_t total_blocks = static_cast<uint64_t>(rows) * bpr;
    if (total_blocks > kMaxQuantBlocks ||
        total_blocks != static_cast<uint64_t>(num_blocks)) {
        return CaStatus::ShapeMismatch;
    }
    const uint64_t cbytes = block_code_bytes(block_size, bits);
    const uint64_t per_block = 4u + (asymmetric ? 4u : 0u) + cbytes;
    uint64_t expected_payload = 0;
    if (!checked_mul_u64(total_blocks, per_block, expected_payload) ||
        expected_payload != payload_bytes) {
        return CaStatus::MalformedWire;
    }
    uint64_t checksum = kFnvOffsetBasis;
    for (size_t i = 0; i < 32; ++i) {
        checksum ^= static_cast<uint64_t>(wire[i]);
        checksum *= kFnvPrime;
    }
    for (uint64_t i = 0; i < payload_bytes; ++i) {
        checksum ^= static_cast<uint64_t>(wire[40 + i]);
        checksum *= kFnvPrime;
    }
    if (checksum != stored_checksum) return CaStatus::ChecksumMismatch;

    out.kind = MatrixKind::RotatedQuant;
    out.rows = rows;
    out.cols = cols;
    out.quant.block_size = block_size;
    out.quant.padded_cols = cols;
    out.quant.bits = bits;
    out.quant.rotated = rotated;
    out.quant.asymmetric = asymmetric;
    out.quant.scales.assign(static_cast<size_t>(total_blocks), 0.0f);
    out.quant.offsets.assign(static_cast<size_t>(total_blocks), 0.0f);
    out.quant.codes.assign(static_cast<size_t>(total_blocks * cbytes), 0u);
    const uint32_t qmax_sym = (1u << (bits - 1u)) - 1u;
    const uint32_t qmax_asym = (1u << bits) - 1u;
    const uint32_t max_raw = asymmetric ? qmax_asym : 2u * qmax_sym;
    size_t pos = 40;
    std::vector<uint32_t> tmp;
    for (uint64_t idx = 0; idx < total_blocks; ++idx) {
        const float sf = read_f32(wire + pos);
        pos += 4u;
        if (!std::isfinite(sf) || sf < 0.0f) return CaStatus::InvalidScale;
        float off = 0.0f;
        if (asymmetric) {
            off = read_f32(wire + pos);
            pos += 4u;
            if (!std::isfinite(off)) return CaStatus::InvalidScale;
        }
        const uint8_t * src = wire + pos;
        if (unpack_block_codes(src, static_cast<size_t>(cbytes), block_size,
                               bits, max_raw, tmp) != CaStatus::Ok) {
            return CaStatus::InvalidCode;
        }
        std::memcpy(out.quant.codes.data() + idx * cbytes, src,
                    static_cast<size_t>(cbytes));
        pos += static_cast<size_t>(cbytes);
        out.quant.scales[idx] = sf;
        out.quant.offsets[idx] = off;
    }
    if (pos != 40u + static_cast<size_t>(payload_bytes)) {
        return CaStatus::MalformedWire;
    }
    return CaStatus::Ok;
}

// -----------------------------------------------------------------------------
// Layout sealing / decompression public helpers
// -----------------------------------------------------------------------------

CaStatus ca_build_layout(const CompressedMatrix & k, const CompressedMatrix & v,
                         AttentionLayout & out) {
    out = AttentionLayout{};
    CaStatus st = validate_matrix_impl(k, k.rows, k.cols);
    if (st != CaStatus::Ok) return st;
    st = validate_matrix_impl(v, v.rows, v.cols);
    if (st != CaStatus::Ok) return st;
    if (k.rows != v.rows) return CaStatus::ShapeMismatch;
    out.tokens = k.rows;
    out.dim_k = k.cols;
    out.dim_v = v.cols;
    out.k = k;
    out.v = v;
    return ca_seal_layout(out);
}

CaStatus ca_seal_layout(AttentionLayout & layout) {
    CaStatus st = validate_layout_structure(layout);
    if (st != CaStatus::Ok) return st;
    uint8_t digest[32];
    compute_layout_seal(layout, digest);
    std::memcpy(layout.seal_sha256, digest, 32);
    layout.seal_sha256_hex = digest_hex(digest);
    return CaStatus::Ok;
}

bool ca_verify_layout_seal(const AttentionLayout & layout,
                           std::string * expected_hex) {
    if (validate_layout_structure(layout) != CaStatus::Ok) return false;
    uint8_t digest[32];
    compute_layout_seal(layout, digest);
    const std::string hex = digest_hex(digest);
    if (expected_hex != nullptr) *expected_hex = hex;
    if (layout.seal_sha256_hex != hex) return false;
    return std::memcmp(layout.seal_sha256, digest, 32) == 0;
}

CaStatus ca_decompress_matrix(const CompressedMatrix & m,
                              std::vector<float> & out) {
    CaStatus st = validate_matrix_impl(m, m.rows, m.cols);
    if (st != CaStatus::Ok) return st;
    return decompress_matrix_internal(m, out, nullptr);
}

// -----------------------------------------------------------------------------
// Attention entry points
// -----------------------------------------------------------------------------

CaStatus ca_attention(const float * queries, uint32_t num_queries,
                      const AttentionLayout & layout,
                      const AttentionConfig & config,
                      AttentionResult & out) {
    out = AttentionResult{};
    if (queries == nullptr) {
        fail_result(out, CaStatus::NullPointer);
        return out.status;
    }
    if (num_queries == 0) {
        fail_result(out, CaStatus::EmptyInput);
        return out.status;
    }
    if (num_queries > kMaxQueries) {
        fail_result(out, CaStatus::ShapeOverflow);
        return out.status;
    }
    CaStatus st = validate_layout_structure(layout);
    if (st != CaStatus::Ok) {
        fail_result(out, st);
        return out.status;
    }
    uint64_t qentries = 0, qtokens = 0, qout = 0;
    if (!checked_mul_u64(num_queries, layout.dim_k, qentries) ||
        !checked_mul_u64(num_queries, layout.tokens, qtokens) ||
        !checked_mul_u64(num_queries, layout.dim_v, qout) ||
        qentries > kMaxElements || qtokens > kMaxAttentionEntries ||
        qout > kMaxAttentionEntries) {
        fail_result(out, CaStatus::ShapeOverflow);
        return out.status;
    }
    for (uint64_t i = 0; i < qentries; ++i) {
        if (!std::isfinite(queries[i])) {
            fail_result(out, CaStatus::NonFiniteInput);
            return out.status;
        }
    }
    if (!std::isfinite(config.scale)) {
        fail_result(out, CaStatus::InvalidConfig);
        return out.status;
    }
    double attn_scale = config.scale;
    if (attn_scale <= 0.0) {
        attn_scale = 1.0 / std::sqrt(static_cast<double>(layout.dim_k));
    }
    if (!(attn_scale > 0.0) || !std::isfinite(attn_scale)) {
        fail_result(out, CaStatus::InvalidConfig);
        return out.status;
    }
    // Seal guards.
    const bool unsealed =
        layout.seal_sha256_hex.empty() &&
        layout.seal_sha256[0] == 0u && layout.seal_sha256[31] == 0u;
    if (unsealed) {
        fail_result(out, CaStatus::UnsealedLayout);
        return out.status;
    }
    if (!ca_verify_layout_seal(layout)) {
        fail_result(out, CaStatus::SealMismatch);
        return out.status;
    }

    AttentionStats st_attn;
    MatrixBoundInfo kb, vb;
    st = compute_matrix_bounds(layout.k, kb, &st_attn);
    if (st != CaStatus::Ok) {
        fail_result(out, st);
        return out.status;
    }
    st = compute_matrix_bounds(layout.v, vb, &st_attn);
    if (st != CaStatus::Ok) {
        fail_result(out, st);
        return out.status;
    }
    out.num_queries = num_queries;
    out.tokens = layout.tokens;
    out.dim_k = layout.dim_k;
    out.dim_v = layout.dim_v;
    out.scale = attn_scale;
    out.logits.assign(static_cast<size_t>(qtokens), 0.0);
    out.probs.assign(static_cast<size_t>(qtokens), 0.0);
    out.output.assign(static_cast<size_t>(qout), 0.0);
    out.logit_abs_error_bound.assign(num_queries, 0.0);
    out.prob_l1_error_bound.assign(num_queries, 0.0);
    out.output_l2_error_bound.assign(num_queries, 0.0);
    out.output_abs_error_bound.assign(num_queries, 0.0);
    st_attn.query_bytes_touched =
        static_cast<uint64_t>(qentries) * sizeof(float);
    double max_residual = 0.0;
    std::vector<double> qd(layout.dim_k, 0.0);
    for (uint32_t qi = 0; qi < num_queries; ++qi) {
        const float * qp = queries + static_cast<size_t>(qi) * layout.dim_k;
        for (uint32_t d = 0; d < layout.dim_k; ++d) {
            qd[d] = static_cast<double>(qp[d]);
        }
        std::vector<double> lrow, orow;
        st = compute_logits_direct(layout.k, qp, layout.tokens, layout.dim_k,
                                   attn_scale, lrow, st_attn);
        if (st != CaStatus::Ok) {
            fail_result(out, st);
            return out.status;
        }
        double * lptr = out.logits.data() + static_cast<size_t>(qi) * layout.tokens;
        double * pptr = out.probs.data() + static_cast<size_t>(qi) * layout.tokens;
        for (uint32_t j = 0; j < layout.tokens; ++j) lptr[j] = lrow[j];
        double residual = 0.0;
        st = softmax_row(lptr, pptr, layout.tokens, residual, st_attn.exp_ops);
        if (st != CaStatus::Ok) {
            fail_result(out, st);
            return out.status;
        }
        max_residual = std::max(max_residual, residual);
        std::vector<double> prow(pptr, pptr + layout.tokens);
        st = compute_output_direct(layout.v, prow, layout.tokens, layout.dim_v,
                                   orow, st_attn);
        if (st != CaStatus::Ok) {
            fail_result(out, st);
            return out.status;
        }
        double * optr = out.output.data() + static_cast<size_t>(qi) * layout.dim_v;
        for (uint32_t d = 0; d < layout.dim_v; ++d) optr[d] = orow[d];

        const double logit_bound = logit_bound_for_query(
            layout.k, kb, qd.data(), layout.dim_k, attn_scale, layout.tokens);
        double prob_l1 = 0.0, out_l2 = 0.0, out_abs = 0.0;
        output_bounds_from_logit(vb, logit_bound, layout.tokens,
                                 prob_l1, out_l2, out_abs);
        if (!std::isfinite(logit_bound) || !std::isfinite(prob_l1) ||
            !std::isfinite(out_l2) || !std::isfinite(out_abs)) {
            fail_result(out, CaStatus::OverflowLimit);
            return out.status;
        }
        out.logit_abs_error_bound[qi] = logit_bound;
        out.prob_l1_error_bound[qi] = prob_l1;
        out.output_l2_error_bound[qi] = out_l2;
        out.output_abs_error_bound[qi] = out_abs;
    }
    st_attn.normalization_max_residual = max_residual;
    out.stats = st_attn;
    finalize_result(out, &layout, queries, num_queries, false);
    return out.status;
}

CaStatus ca_attention_decompress_control(const float * queries,
                                         uint32_t num_queries,
                                         const AttentionLayout & layout,
                                         const AttentionConfig & config,
                                         AttentionResult & out) {
    out = AttentionResult{};
    if (queries == nullptr) {
        fail_result(out, CaStatus::NullPointer);
        return out.status;
    }
    if (num_queries == 0) {
        fail_result(out, CaStatus::EmptyInput);
        return out.status;
    }
    if (num_queries > kMaxQueries) {
        fail_result(out, CaStatus::ShapeOverflow);
        return out.status;
    }
    CaStatus st = validate_layout_structure(layout);
    if (st != CaStatus::Ok) {
        fail_result(out, st);
        return out.status;
    }
    uint64_t qentries = 0, qtokens = 0, qout = 0;
    if (!checked_mul_u64(num_queries, layout.dim_k, qentries) ||
        !checked_mul_u64(num_queries, layout.tokens, qtokens) ||
        !checked_mul_u64(num_queries, layout.dim_v, qout) ||
        qentries > kMaxElements || qtokens > kMaxAttentionEntries ||
        qout > kMaxAttentionEntries) {
        fail_result(out, CaStatus::ShapeOverflow);
        return out.status;
    }
    for (uint64_t i = 0; i < qentries; ++i) {
        if (!std::isfinite(queries[i])) {
            fail_result(out, CaStatus::NonFiniteInput);
            return out.status;
        }
    }
    if (!std::isfinite(config.scale)) {
        fail_result(out, CaStatus::InvalidConfig);
        return out.status;
    }
    double attn_scale = config.scale;
    if (attn_scale <= 0.0) {
        attn_scale = 1.0 / std::sqrt(static_cast<double>(layout.dim_k));
    }
    if (!(attn_scale > 0.0) || !std::isfinite(attn_scale)) {
        fail_result(out, CaStatus::InvalidConfig);
        return out.status;
    }
    const bool unsealed =
        layout.seal_sha256_hex.empty() &&
        layout.seal_sha256[0] == 0u && layout.seal_sha256[31] == 0u;
    if (unsealed) {
        fail_result(out, CaStatus::UnsealedLayout);
        return out.status;
    }
    if (!ca_verify_layout_seal(layout)) {
        fail_result(out, CaStatus::SealMismatch);
        return out.status;
    }

    AttentionStats st_attn;
    MatrixBoundInfo kb, vb;
    st = compute_matrix_bounds(layout.k, kb, &st_attn);
    if (st != CaStatus::Ok) {
        fail_result(out, st);
        return out.status;
    }
    st = compute_matrix_bounds(layout.v, vb, &st_attn);
    if (st != CaStatus::Ok) {
        fail_result(out, st);
        return out.status;
    }
    std::vector<float> dense_k, dense_v;
    st = decompress_matrix_internal(layout.k, dense_k, &st_attn);
    if (st != CaStatus::Ok) {
        fail_result(out, st == CaStatus::NonFiniteOutput
                             ? CaStatus::DecompressFailed : st);
        return out.status;
    }
    st = decompress_matrix_internal(layout.v, dense_v, &st_attn);
    if (st != CaStatus::Ok) {
        fail_result(out, st == CaStatus::NonFiniteOutput
                             ? CaStatus::DecompressFailed : st);
        return out.status;
    }
    st_attn.materialized_kv = true;
    st_attn.query_bytes_touched =
        static_cast<uint64_t>(qentries) * sizeof(float);
    out.num_queries = num_queries;
    out.tokens = layout.tokens;
    out.dim_k = layout.dim_k;
    out.dim_v = layout.dim_v;
    out.scale = attn_scale;
    st = dense_attention_core(queries, num_queries, dense_k.data(),
                              dense_v.data(), layout.tokens, layout.dim_k,
                              layout.dim_v, attn_scale, out, st_attn);
    if (st != CaStatus::Ok) {
        fail_result(out, st);
        return out.status;
    }
    out.logit_abs_error_bound.assign(num_queries, 0.0);
    out.prob_l1_error_bound.assign(num_queries, 0.0);
    out.output_l2_error_bound.assign(num_queries, 0.0);
    out.output_abs_error_bound.assign(num_queries, 0.0);
    std::vector<double> qd(layout.dim_k, 0.0);
    for (uint32_t qi = 0; qi < num_queries; ++qi) {
        const float * qp = queries + static_cast<size_t>(qi) * layout.dim_k;
        for (uint32_t d = 0; d < layout.dim_k; ++d) {
            qd[d] = static_cast<double>(qp[d]);
        }
        const double logit_bound = logit_bound_for_query(
            layout.k, kb, qd.data(), layout.dim_k, attn_scale, layout.tokens);
        double prob_l1 = 0.0, out_l2 = 0.0, out_abs = 0.0;
        output_bounds_from_logit(vb, logit_bound, layout.tokens,
                                 prob_l1, out_l2, out_abs);
        if (!std::isfinite(logit_bound) || !std::isfinite(prob_l1) ||
            !std::isfinite(out_l2) || !std::isfinite(out_abs)) {
            fail_result(out, CaStatus::OverflowLimit);
            return out.status;
        }
        out.logit_abs_error_bound[qi] = logit_bound;
        out.prob_l1_error_bound[qi] = prob_l1;
        out.output_l2_error_bound[qi] = out_l2;
        out.output_abs_error_bound[qi] = out_abs;
    }
    out.stats = st_attn;
    finalize_result(out, &layout, queries, num_queries, false);
    return out.status;
}

CaStatus ca_attention_exact_reference(const float * queries,
                                      uint32_t num_queries,
                                      const float * dense_k,
                                      const float * dense_v,
                                      uint32_t tokens,
                                      uint32_t dim_k,
                                      uint32_t dim_v,
                                      const AttentionConfig & config,
                                      AttentionResult & out) {
    out = AttentionResult{};
    if (queries == nullptr || dense_k == nullptr || dense_v == nullptr) {
        fail_result(out, CaStatus::NullPointer);
        return out.status;
    }
    if (num_queries == 0 || tokens == 0 || dim_k == 0 || dim_v == 0) {
        fail_result(out, CaStatus::EmptyInput);
        return out.status;
    }
    if (num_queries > kMaxQueries || tokens > kMaxRows ||
        dim_k > kMaxCols || dim_v > kMaxCols) {
        fail_result(out, CaStatus::ShapeOverflow);
        return out.status;
    }
    uint64_t qentries = 0, qtokens = 0, qout = 0, kentries = 0, ventries = 0;
    if (!checked_mul_u64(num_queries, dim_k, qentries) ||
        !checked_mul_u64(num_queries, tokens, qtokens) ||
        !checked_mul_u64(num_queries, dim_v, qout) ||
        !checked_mul_u64(tokens, dim_k, kentries) ||
        !checked_mul_u64(tokens, dim_v, ventries) ||
        qentries > kMaxElements || qtokens > kMaxAttentionEntries ||
        qout > kMaxAttentionEntries || kentries > kMaxElements ||
        ventries > kMaxElements) {
        fail_result(out, CaStatus::ShapeOverflow);
        return out.status;
    }
    for (uint64_t i = 0; i < qentries; ++i) {
        if (!std::isfinite(queries[i])) {
            fail_result(out, CaStatus::NonFiniteInput);
            return out.status;
        }
    }
    for (uint64_t i = 0; i < kentries; ++i) {
        if (!std::isfinite(dense_k[i])) {
            fail_result(out, CaStatus::NonFiniteInput);
            return out.status;
        }
    }
    for (uint64_t i = 0; i < ventries; ++i) {
        if (!std::isfinite(dense_v[i])) {
            fail_result(out, CaStatus::NonFiniteInput);
            return out.status;
        }
    }
    if (!std::isfinite(config.scale)) {
        fail_result(out, CaStatus::InvalidConfig);
        return out.status;
    }
    double attn_scale = config.scale;
    if (attn_scale <= 0.0) {
        attn_scale = 1.0 / std::sqrt(static_cast<double>(dim_k));
    }
    if (!(attn_scale > 0.0) || !std::isfinite(attn_scale)) {
        fail_result(out, CaStatus::InvalidConfig);
        return out.status;
    }
    AttentionStats st_attn;
    st_attn.query_bytes_touched =
        static_cast<uint64_t>(qentries) * sizeof(float);
    out.num_queries = num_queries;
    out.tokens = tokens;
    out.dim_k = dim_k;
    out.dim_v = dim_v;
    out.scale = attn_scale;
    CaStatus st = dense_attention_core(queries, num_queries, dense_k, dense_v,
                                       tokens, dim_k, dim_v, attn_scale,
                                       out, st_attn);
    if (st != CaStatus::Ok) {
        fail_result(out, st);
        return out.status;
    }
    out.logit_abs_error_bound.assign(num_queries, 0.0);
    out.prob_l1_error_bound.assign(num_queries, 0.0);
    out.output_l2_error_bound.assign(num_queries, 0.0);
    out.output_abs_error_bound.assign(num_queries, 0.0);
    out.stats = st_attn;
    finalize_result(out, nullptr, queries, num_queries, true);
    return out.status;
}

// -----------------------------------------------------------------------------
// Receipt / verification
// -----------------------------------------------------------------------------

std::string ca_receipt_canonical(const AttentionResult & result) {
    std::string s;
    s.reserve(768);
    s += "ca-receipt v1";
    s += " mode=" + result.computation_mode;
    s += " status=" + std::to_string(static_cast<int32_t>(result.status));
    s += " reason=" + result.reason;
    s += " nq=" + std::to_string(result.num_queries);
    s += " tokens=" + std::to_string(result.tokens);
    s += " dim_k=" + std::to_string(result.dim_k);
    s += " dim_v=" + std::to_string(result.dim_v);
    s += " scale_bits=" + hex_u64(double_bits(result.scale));
    s += " layout_seal=" + result.layout_seal_hex;
    s += " queries_sha=" + result.queries_sha256_hex;
    s += " logits_sha=" + result.logits_sha256_hex;
    s += " probs_sha=" + result.probs_sha256_hex;
    s += " output_sha=" + result.output_sha256_hex;
    s += " bounds_sha=" + result.bounds_sha256_hex;
    s += " factor_bytes=" + std::to_string(result.stats.factor_bytes_touched);
    s += " dense_bytes=" + std::to_string(result.stats.dense_bytes_touched);
    s += " query_bytes=" + std::to_string(result.stats.query_bytes_touched);
    s += " result_bytes=" + std::to_string(result.stats.result_bytes_touched);
    s += " total_bytes=" + std::to_string(result.stats.total_bytes_touched);
    s += " mul_add_ops=" + std::to_string(result.stats.mul_add_ops);
    s += " decompress_ops=" + std::to_string(result.stats.decompress_mul_add_ops);
    s += " exp_ops=" + std::to_string(result.stats.exp_ops);
    s += " code_unpack_ops=" + std::to_string(result.stats.code_unpack_ops);
    s += " kv_materialized=" + std::to_string(result.stats.kv_materialized_values);
    s += " materialized_flag=" + std::string(result.stats.materialized_kv ? "1" : "0");
    s += " norm_residual_bits=" + hex_u64(
        double_bits(result.stats.normalization_max_residual));
    s += " max_logit_bound_bits=" + hex_u64(
        double_bits(max_bound_value(result.logit_abs_error_bound)));
    s += " max_prob_bound_bits=" + hex_u64(
        double_bits(max_bound_value(result.prob_l1_error_bound)));
    s += " max_output_l2_bound_bits=" + hex_u64(
        double_bits(max_bound_value(result.output_l2_error_bound)));
    return s;
}

bool ca_verify_attention_receipt(const AttentionResult & result,
                                 const AttentionLayout & layout,
                                 const float * queries,
                                 uint32_t num_queries) {
    if (result.status != CaStatus::Ok || queries == nullptr) return false;
    if (result.num_queries != num_queries) return false;
    if (result.computation_mode == "direct" ||
        result.computation_mode == "control") {
        if (!ca_verify_layout_seal(layout)) return false;
        if (result.layout_seal_hex != layout.seal_sha256_hex) return false;
        if (layout.tokens != result.tokens || layout.dim_k != result.dim_k ||
            layout.dim_v != result.dim_v) {
            return false;
        }
    }
    const uint64_t qentries = static_cast<uint64_t>(num_queries) * result.dim_k;
    const uint64_t qtokens = static_cast<uint64_t>(num_queries) * result.tokens;
    const uint64_t qout = static_cast<uint64_t>(num_queries) * result.dim_v;
    if (result.logits.size() != qtokens || result.probs.size() != qtokens ||
        result.output.size() != qout ||
        result.logit_abs_error_bound.size() != num_queries ||
        result.prob_l1_error_bound.size() != num_queries ||
        result.output_l2_error_bound.size() != num_queries ||
        result.output_abs_error_bound.size() != num_queries) {
        return false;
    }
    if (hash_floats_le(queries, qentries) != result.queries_sha256_hex) {
        return false;
    }
    if (hash_doubles_le(result.logits) != result.logits_sha256_hex) return false;
    if (hash_doubles_le(result.probs) != result.probs_sha256_hex) return false;
    if (hash_doubles_le(result.output) != result.output_sha256_hex) return false;
    {
        std::vector<double> all_bounds;
        all_bounds.reserve(result.logit_abs_error_bound.size() +
                           result.prob_l1_error_bound.size() +
                           result.output_l2_error_bound.size() +
                           result.output_abs_error_bound.size());
        all_bounds.insert(all_bounds.end(),
                          result.logit_abs_error_bound.begin(),
                          result.logit_abs_error_bound.end());
        all_bounds.insert(all_bounds.end(),
                          result.prob_l1_error_bound.begin(),
                          result.prob_l1_error_bound.end());
        all_bounds.insert(all_bounds.end(),
                          result.output_l2_error_bound.begin(),
                          result.output_l2_error_bound.end());
        all_bounds.insert(all_bounds.end(),
                          result.output_abs_error_bound.begin(),
                          result.output_abs_error_bound.end());
        if (hash_doubles_le(all_bounds) != result.bounds_sha256_hex) {
            return false;
        }
    }
    const std::string canonical = ca_receipt_canonical(result);
    if (canonical != result.receipt_canonical) return false;
    const std::string digest = ca_sha256_hex(
        reinterpret_cast<const uint8_t *>(canonical.data()), canonical.size());
    return digest == result.receipt_sha256_hex;
}

} // namespace cattn
} // namespace cyber_llama
