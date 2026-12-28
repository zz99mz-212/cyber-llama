// Clean-room deterministic block FP8 / microscaling KV codec (PROTOTYPE).
//
// Purely CLASSICAL CPU numerical code (C++17 standard library only). No
// quantum algorithm, quantum speedup, GPU or accelerator claim is made. All
// rotation is an orthonormal Walsh-Hadamard transform; given identical inputs
// and configuration the wire bytes are bit-identical.

#include "cyber_llama/kv_fp8_codec.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <utility>

namespace cyber_llama {
namespace kvfp8 {

namespace {

// --- wire constants ----------------------------------------------------------

constexpr uint8_t  kMagic[4] = { 'K', 'V', 'F', '8' };
constexpr uint8_t  kFlagRotated          = 1u << 0;
constexpr uint8_t  kFlagRaw              = 1u << 1;
constexpr uint8_t  kFlagAdaptiveScale    = 1u << 2;
constexpr uint8_t  kFlagAdaptiveBlock    = 1u << 3;
constexpr uint8_t  kKnownFlags           = kFlagRotated | kFlagRaw |
                                           kFlagAdaptiveScale | kFlagAdaptiveBlock;
constexpr uint8_t  kFormatE4M3           = 0;
constexpr uint8_t  kFormatE5M2           = 1;
constexpr uint8_t  kRoundNearestEven     = 0;
constexpr uint8_t  kRoundNearestAway     = 1;
constexpr uint8_t  kRoundTowardZero      = 2;
constexpr uint8_t  kSatClamp             = 0;
constexpr uint8_t  kSatError             = 1;
constexpr uint16_t kHeaderBytes16        = 64;

// --- little-endian helpers ---------------------------------------------------

void push_i16(std::vector<uint8_t> & b, int16_t v) {
    const uint16_t u = static_cast<uint16_t>(v);
    b.push_back(static_cast<uint8_t>(u & 0xFFu));
    b.push_back(static_cast<uint8_t>((u >> 8) & 0xFFu));
}

void push_f32(std::vector<uint8_t> & b, float f) {
    uint32_t bits = 0;
    std::memcpy(&bits, &f, sizeof(bits));
    for (int i = 0; i < 4; ++i) {
        b.push_back(static_cast<uint8_t>((bits >> (8 * i)) & 0xFFu));
    }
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

int16_t read_i16(const uint8_t * p) {
    return static_cast<int16_t>(read_u16(p));
}

float read_f32(const uint8_t * p) {
    const uint32_t bits = read_u32(p);
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

// --- FNV-1a 64 ---------------------------------------------------------------

constexpr uint64_t kFnvOffset = 0xcbf29ce484222325ULL;
constexpr uint64_t kFnvPrime  = 0x00000100000001B3ULL;

uint64_t fnv_update(uint64_t h, const uint8_t * data, size_t len) {
    for (size_t i = 0; i < len; ++i) {
        h ^= static_cast<uint64_t>(data[i]);
        h *= kFnvPrime;
    }
    return h;
}

// Checksum covers header[0..48) || header[56..64) || meta || payload.
uint64_t compute_checksum(const uint8_t * hdr,
                          const uint8_t * meta, size_t meta_len,
                          const uint8_t * payload, size_t payload_len) {
    uint64_t h = fnv_update(kFnvOffset, hdr, 48);
    h = fnv_update(h, hdr + 56, 8);
    h = fnv_update(h, meta, meta_len);
    h = fnv_update(h, payload, payload_len);
    return h;
}

// --- SHA-256 ----------------------------------------------------------------

uint32_t rotr32(uint32_t x, uint32_t n) { return (x >> n) | (x << (32 - n)); }

void sha256_raw(const uint8_t * data, size_t len, uint8_t out[32]) {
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
    uint32_t h[8] = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u,
    };

    const uint64_t bitlen = static_cast<uint64_t>(len) * 8ull;
    const size_t total = ((len + 9u + 63u) / 64u) * 64u;
    for (size_t off = 0; off < total; off += 64) {
        uint8_t block[64];
        for (size_t i = 0; i < 64; ++i) {
            const size_t idx = off + i;
            if (idx < len) {
                block[i] = data[idx];
            } else if (idx == len) {
                block[i] = 0x80u;
            } else if (idx >= total - 8) {
                block[i] = static_cast<uint8_t>(
                    (bitlen >> (8 * (total - 1 - idx))) & 0xFFu);
            } else {
                block[i] = 0;
            }
        }
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = (static_cast<uint32_t>(block[4 * i]) << 24) |
                   (static_cast<uint32_t>(block[4 * i + 1]) << 16) |
                   (static_cast<uint32_t>(block[4 * i + 2]) << 8) |
                   static_cast<uint32_t>(block[4 * i + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr32(w[i - 15], 7) ^ rotr32(w[i - 15], 18) ^
                                (w[i - 15] >> 3);
            const uint32_t s1 = rotr32(w[i - 2], 17) ^ rotr32(w[i - 2], 19) ^
                                (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = h[0], b = h[1], c = h[2], d = h[3];
        uint32_t e = h[4], f = h[5], g = h[6], hh = h[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t S1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
            const uint32_t ch = (e & f) ^ (~e & g);
            const uint32_t t1 = hh + S1 + ch + K[i] + w[i];
            const uint32_t S0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t t2 = S0 + maj;
            hh = g; g = f; f = e; e = d + t1;
            d = c; c = b; b = a; a = t1 + t2;
        }
        h[0] += a; h[1] += b; h[2] += c; h[3] += d;
        h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
    }
    for (int i = 0; i < 8; ++i) {
        out[4 * i]     = static_cast<uint8_t>((h[i] >> 24) & 0xFFu);
        out[4 * i + 1] = static_cast<uint8_t>((h[i] >> 16) & 0xFFu);
        out[4 * i + 2] = static_cast<uint8_t>((h[i] >> 8) & 0xFFu);
        out[4 * i + 3] = static_cast<uint8_t>(h[i] & 0xFFu);
    }
}

std::string to_hex(const uint8_t * bytes, size_t len) {
    static const char kHex[] = "0123456789abcdef";
    std::string s;
    s.reserve(len * 2);
    for (size_t i = 0; i < len; ++i) {
        s.push_back(kHex[bytes[i] >> 4]);
        s.push_back(kHex[bytes[i] & 0x0Fu]);
    }
    return s;
}

// --- format helpers ----------------------------------------------------------

bool format_valid(KvFp8Format format) {
    const uint8_t f = static_cast<uint8_t>(format);
    return f == kFormatE4M3 || f == kFormatE5M2;
}

bool rounding_valid(KvFp8Rounding rounding) {
    const uint8_t r = static_cast<uint8_t>(rounding);
    return r <= kRoundTowardZero;
}

bool overflow_valid(KvFp8Overflow overflow) {
    const uint8_t o = static_cast<uint8_t>(overflow);
    return o <= kSatError;
}

int max_positive_code(KvFp8Format format) {
    return (format == KvFp8Format::E5M2) ? 0x7B : 0x7E;
}

double fp8_code_to_double(KvFp8Format format, uint8_t code) {
    const bool neg = (code & 0x80u) != 0;
    const uint32_t mag = code & 0x7Fu;
    double v = 0.0;
    if (format == KvFp8Format::E5M2) {
        const uint32_t e = (mag >> 2) & 0x1Fu;
        const uint32_t m = mag & 0x3u;
        if (e == 0) {
            v = static_cast<double>(m) * std::ldexp(1.0, -16);
        } else {
            v = (1.0 + static_cast<double>(m) / 4.0) * std::ldexp(1.0, static_cast<int>(e) - 15);
        }
    } else {
        const uint32_t e = (mag >> 3) & 0x0Fu;
        const uint32_t m = mag & 0x7u;
        if (e == 0) {
            v = static_cast<double>(m) * std::ldexp(1.0, -9);
        } else {
            v = (1.0 + static_cast<double>(m) / 8.0) * std::ldexp(1.0, static_cast<int>(e) - 7);
        }
    }
    return neg ? -v : v;
}

bool is_power_of_two_u32(uint32_t v) {
    return v != 0 && (v & (v - 1u)) == 0;
}

bool valid_block_size(uint32_t v) {
    return is_power_of_two_u32(v) &&
           v >= kKvFp8MinBlockSize && v <= kKvFp8MaxBlockSize;
}

// Base microscale exponent: puts max_abs / 2^e in (max_finite/2, max_finite].
// Both FP8 formats have max finite = 1.75 * 2^kf.
int base_exponent(double max_abs, KvFp8Format format) {
    int exp = 0;
    const double frac = std::frexp(max_abs, &exp); // max_abs = frac * 2^exp
    const int k = exp - 1;                         // max_abs = (2*frac) * 2^k
    const int kf = (format == KvFp8Format::E5M2) ? 15 : 8;
    int e = k - kf;
    if (2.0 * frac > 1.75) e += 1;
    return e;
}

// --- Hadamard rotation -------------------------------------------------------

// Orthonormal FWHT; self-inverse (H^T = H, H^2 = I). Caller guarantees n is a
// power of two. Double arithmetic keeps forward/inverse parity deterministic.
void fwht_orthonormal(double * x, size_t n) {
    for (size_t len = 1; len < n; len <<= 1) {
        for (size_t i = 0; i < n; i += (len << 1)) {
            for (size_t j = 0; j < len; ++j) {
                const double u = x[i + j];
                const double v = x[i + j + len];
                x[i + j]       = u + v;
                x[i + j + len] = u - v;
            }
        }
    }
    const double scale = 1.0 / std::sqrt(static_cast<double>(n));
    for (size_t i = 0; i < n; ++i) x[i] *= scale;
}

// Reconstruct one block exactly as decode does. Returns false if a sentinel
// code is seen (sentinel_out) or a value is non-finite in float (overflow_out).
bool reconstruct_block(KvFp8Format format, const uint8_t * codes,
                       size_t count, int exponent, bool rotate_full,
                       double * scratch, float * out,
                       bool & sentinel_out, bool & overflow_out) {
    sentinel_out = false;
    overflow_out = false;
    if (exponent < kKvFp8MinExponent || exponent > kKvFp8MaxExponent) {
        overflow_out = true;
        return false;
    }
    for (size_t i = 0; i < count; ++i) {
        if (kv_fp8_is_sentinel(format, codes[i])) {
            sentinel_out = true;
            return false;
        }
        const double raw = fp8_code_to_double(format, codes[i]);
        scratch[i] = std::ldexp(raw, exponent);
        if (!std::isfinite(scratch[i])) {
            overflow_out = true;
            return false;
        }
    }
    if (rotate_full) {
        if (count == 0 || !is_power_of_two_u32(static_cast<uint32_t>(count))) {
            overflow_out = true;
            return false;
        }
        fwht_orthonormal(scratch, count);
    }
    for (size_t i = 0; i < count; ++i) {
        const double v = scratch[i];
        if (!std::isfinite(v)) {
            overflow_out = true;
            return false;
        }
        const float f = static_cast<float>(v);
        if (!std::isfinite(f)) {
            overflow_out = true;
            return false;
        }
        out[i] = f;
    }
    return true;
}

// Encode one scaled value into FP8, additionally keeping the reconstructed
// float32 finite. Near FLT_MAX a rounded FP8 magnitude (e.g. 256*2^120) can
// exceed FLT_MAX; under clamp policy that value is clamped to the next lower
// representable magnitude (and counted saturated), under error policy it is a
// typed overflow. This keeps every wire emitted by encode decodable to finite
// float32.
KvFp8Status encode_scaled_value(KvFp8Format format, double scaled_value,
                                int exponent, KvFp8Rounding rounding,
                                KvFp8Overflow overflow, uint8_t & code_out,
                                bool & saturated_out) {
    KvFp8Status s = kv_fp8_encode_scalar(format, scaled_value, rounding,
                                         overflow, code_out, saturated_out);
    if (s != KvFp8Status::Ok) return s;
    const double fmax = static_cast<double>(std::numeric_limits<float>::max());
    double rec = std::ldexp(fp8_code_to_double(format, code_out), exponent);
    if (std::isfinite(rec) && std::fabs(rec) <= fmax) return KvFp8Status::Ok;
    if (overflow == KvFp8Overflow::ErrorOnOverflow) {
        return KvFp8Status::Overflow;
    }
    const uint8_t sign = static_cast<uint8_t>(code_out & 0x80u);
    int mag = static_cast<int>(code_out & 0x7Fu);
    while (mag > 0) {
        --mag;
        if (kv_fp8_is_sentinel(format, static_cast<uint8_t>(mag))) continue;
        rec = std::ldexp(fp8_code_to_double(format, static_cast<uint8_t>(mag)), exponent);
        if (std::isfinite(rec) && std::fabs(rec) <= fmax) {
            code_out = static_cast<uint8_t>(sign | static_cast<uint8_t>(mag));
            saturated_out = true;
            return KvFp8Status::Ok;
        }
    }
    code_out = sign;
    saturated_out = true;
    return KvFp8Status::Ok;
}

// --- shape / block helpers ---------------------------------------------------

struct Shape {
    uint32_t rows = 0;
    uint32_t row_width = 0;
};

bool count_blocks_checked(uint64_t rows, uint64_t row_width, uint64_t block_size,
                          uint64_t & blocks, uint64_t & blocks_per_row) {
    if (block_size == 0) return false;
    blocks_per_row = (row_width + block_size - 1) / block_size;
    if (blocks_per_row == 0) return false;
    if (rows > std::numeric_limits<uint64_t>::max() / blocks_per_row) return false;
    blocks = rows * blocks_per_row;
    return true;
}

// --- header / wire assembly --------------------------------------------------

void fill_header(uint8_t * hdr, KvFp8Format format, uint8_t flags,
                 uint32_t block_size, KvFp8Rounding rounding,
                 KvFp8Overflow overflow, uint64_t elements, uint64_t blocks,
                 uint64_t meta_bytes, uint64_t payload_bytes,
                 uint32_t rows, uint32_t row_width) {
    std::memset(hdr, 0, kKvFp8HeaderBytes);
    std::memcpy(hdr, kMagic, 4);
    write_u16(hdr + 4, kKvFp8WireVersion);
    hdr[6] = static_cast<uint8_t>(format);
    hdr[7] = flags;
    write_u16(hdr + 8, static_cast<uint16_t>(block_size));
    write_u16(hdr + 10, kHeaderBytes16);
    hdr[12] = static_cast<uint8_t>(rounding);
    hdr[13] = static_cast<uint8_t>(overflow);
    // [14..16) reserved0 = 0
    write_u64(hdr + 16, elements);
    write_u64(hdr + 24, blocks);
    write_u64(hdr + 32, meta_bytes);
    write_u64(hdr + 40, payload_bytes);
    // [48..56) checksum filled after assembly
    write_u32(hdr + 56, rows);
    write_u32(hdr + 60, row_width);
}

void seal_wire(std::vector<uint8_t> & wire,
               const std::vector<uint8_t> & meta,
               const std::vector<uint8_t> & payload) {
    const size_t meta_off = kKvFp8HeaderBytes;
    const size_t payload_off = meta_off + meta.size();
    wire.resize(payload_off + payload.size());
    if (!meta.empty()) std::memcpy(wire.data() + meta_off, meta.data(), meta.size());
    if (!payload.empty()) std::memcpy(wire.data() + payload_off, payload.data(), payload.size());
    const uint64_t checksum = compute_checksum(wire.data(), wire.data() + meta_off,
                                               meta.size(), wire.data() + payload_off,
                                               payload.size());
    write_u64(wire.data() + 48, checksum);
    uint8_t digest[32];
    sha256_raw(wire.data(), wire.size(), digest);
    wire.insert(wire.end(), digest, digest + 32);
}

KvFp8Status fail_with(KvFp8Stats * stats, KvFp8Status status) {
    if (stats != nullptr) {
        *stats = KvFp8Stats();
        stats->status = status;
    }
    return status;
}

KvFp8Status encode_raw_lane(const float * data, size_t n,
                            const KvFp8Config & cfg, const Shape & shape,
                            std::vector<uint8_t> & wire, KvFp8Stats & st) {
    if (n > cfg.max_elements || n > kKvFp8HardMaxElements) {
        return KvFp8Status::EncodeLimit;
    }
    const uint64_t payload_bytes = static_cast<uint64_t>(n) * 4ull;
    const uint64_t total = static_cast<uint64_t>(kKvFp8HeaderBytes) +
                           payload_bytes + static_cast<uint64_t>(kKvFp8TrailerBytes);
    if (total > cfg.max_wire_bytes || total > kKvFp8HardMaxWireBytes) {
        return KvFp8Status::EncodeLimit;
    }

    std::vector<uint8_t> payload;
    payload.reserve(static_cast<size_t>(payload_bytes));
    for (size_t i = 0; i < n; ++i) push_f32(payload, data[i]);

    wire.assign(kKvFp8HeaderBytes, 0);
    fill_header(wire.data(), cfg.format, kFlagRaw, 0, cfg.rounding, cfg.overflow,
                static_cast<uint64_t>(n), 0, 0, payload_bytes,
                shape.rows, shape.row_width);
    const std::vector<uint8_t> no_meta;
    seal_wire(wire, no_meta, payload);

    st = KvFp8Stats();
    st.status = KvFp8Status::Ok;
    st.elements = static_cast<uint64_t>(n);
    st.rows = shape.rows;
    st.row_width = shape.row_width;
    st.blocks = 0;
    st.raw_bytes = static_cast<uint64_t>(n) * 4ull;
    st.wire_bytes = wire.size();
    st.meta_bytes = 0;
    st.payload_bytes = payload_bytes;
    st.error_metrics_valid = true;
    st.rel_frobenius_error = 0.0;
    st.mae = 0.0;
    st.max_abs_error = 0.0;
    st.memory_ratio = static_cast<double>(st.wire_bytes) /
                      static_cast<double>(st.raw_bytes);
    st.saturated_codes_valid = true;
    st.saturated_codes = 0;
    st.format = cfg.format;
    st.rounding = cfg.rounding;
    st.overflow = cfg.overflow;
    st.block_size = 0;
    st.rotated = false;
    st.raw_fallback = true;
    st.adaptive_scale = false;
    st.adaptive_block_size = false;
    return KvFp8Status::Ok;
}

// Encode one quantized candidate for a fixed block size.
KvFp8Status encode_candidate(const float * data, size_t n,
                             const KvFp8Config & cfg, const Shape & shape,
                             uint32_t block_size, bool adaptive_block_flag,
                             std::vector<uint8_t> & wire, KvFp8Stats & st) {
    const uint64_t elements = static_cast<uint64_t>(n);
    if (elements > cfg.max_elements || elements > kKvFp8HardMaxElements) {
        return KvFp8Status::EncodeLimit;
    }
    uint64_t blocks = 0;
    uint64_t bpr = 0;
    if (!count_blocks_checked(shape.rows, shape.row_width, block_size, blocks, bpr)) {
        return KvFp8Status::EncodeLimit;
    }
    if (blocks == 0 || blocks > kKvFp8HardMaxBlocks) {
        return KvFp8Status::EncodeLimit;
    }
    const uint64_t meta_bytes64 = blocks * 2ull;
    const uint64_t payload_bytes64 = elements;
    const uint64_t total64 = static_cast<uint64_t>(kKvFp8HeaderBytes) +
                             meta_bytes64 + payload_bytes64 +
                             static_cast<uint64_t>(kKvFp8TrailerBytes);
    if (total64 > cfg.max_wire_bytes || total64 > kKvFp8HardMaxWireBytes ||
        meta_bytes64 > kKvFp8HardMaxWireBytes || payload_bytes64 > kKvFp8HardMaxWireBytes) {
        return KvFp8Status::EncodeLimit;
    }

    std::vector<uint8_t> meta;
    std::vector<uint8_t> payload;
    meta.reserve(static_cast<size_t>(meta_bytes64));
    payload.reserve(static_cast<size_t>(payload_bytes64));

    std::vector<double> scratch(block_size);
    std::vector<double> scratch2(block_size);
    std::vector<float> out_block(block_size);
    std::vector<uint8_t> tmp_codes(block_size);
    std::vector<uint8_t> best_codes(block_size);

    double sse = 0.0;
    double sse_orig = 0.0;
    double sum_abs = 0.0;
    double max_abs_err = 0.0;
    uint64_t saturated_total = 0;

    for (uint64_t r = 0; r < shape.rows; ++r) {
        const uint64_t row_start = r * static_cast<uint64_t>(shape.row_width);
        for (uint64_t b = 0; b < bpr; ++b) {
            const uint64_t offset_in_row = b * static_cast<uint64_t>(block_size);
            const size_t count = static_cast<size_t>(std::min<uint64_t>(
                block_size, static_cast<uint64_t>(shape.row_width) - offset_in_row));
            const size_t start = static_cast<size_t>(row_start + offset_in_row);
            const bool full = (count == block_size);
            const bool rotate_block = cfg.rotate && full;

            for (size_t i = 0; i < count; ++i) {
                scratch[i] = static_cast<double>(data[start + i]);
            }
            if (rotate_block) fwht_orthonormal(scratch.data(), count);
            double max_abs = 0.0;
            for (size_t i = 0; i < count; ++i) {
                const double a = std::fabs(scratch[i]);
                if (a > max_abs) max_abs = a;
            }

            int chosen_exp = 0;
            uint64_t chosen_sat = 0;
            if (max_abs == 0.0) {
                chosen_exp = 0;
                for (size_t i = 0; i < count; ++i) {
                    uint8_t code = 0;
                    bool sat = false;
                    const KvFp8Status s = encode_scaled_value(
                        cfg.format, scratch[i], chosen_exp, cfg.rounding,
                        cfg.overflow, code, sat);
                    if (s != KvFp8Status::Ok) return s;
                    best_codes[i] = code;
                    if (sat) ++chosen_sat;
                }
            } else {
                const int base_e = base_exponent(max_abs, cfg.format);
                if (!cfg.adaptive_scale) {
                    chosen_exp = base_e;
                    for (size_t i = 0; i < count; ++i) {
                        uint8_t code = 0;
                        bool sat = false;
                        const KvFp8Status s = encode_scaled_value(
                            cfg.format, std::ldexp(scratch[i], -chosen_exp),
                            chosen_exp, cfg.rounding, cfg.overflow, code, sat);
                        if (s != KvFp8Status::Ok) return s;
                        best_codes[i] = code;
                        if (sat) ++chosen_sat;
                    }
                } else {
                    // Deterministic order: nearest delta first, then smaller
                    // exponent, so equal-SSE ties keep the nearest/smaller e.
                    static const int kDeltas[4] = { 0, -1, 1, -2 };
                    bool found = false;
                    double best_sse = std::numeric_limits<double>::infinity();
                    for (int di = 0; di < 4; ++di) {
                        const int e = base_e + kDeltas[di];
                        if (e < kKvFp8MinExponent || e > kKvFp8MaxExponent) continue;
                        bool candidate_ok = true;
                        uint64_t cand_sat = 0;
                        for (size_t i = 0; i < count; ++i) {
                            uint8_t code = 0;
                            bool sat = false;
                            const KvFp8Status s = encode_scaled_value(
                                cfg.format, std::ldexp(scratch[i], -e), e,
                                cfg.rounding, cfg.overflow, code, sat);
                            if (s == KvFp8Status::Overflow) {
                                candidate_ok = false;
                                break;
                            }
                            if (s != KvFp8Status::Ok) return s;
                            tmp_codes[i] = code;
                            if (sat) ++cand_sat;
                        }
                        if (!candidate_ok) continue;
                        double cand_sse = 0.0;
                        for (size_t i = 0; i < count; ++i) {
                            const double rec = std::ldexp(
                                fp8_code_to_double(cfg.format, tmp_codes[i]), e);
                            const double d = rec - scratch[i];
                            cand_sse += d * d;
                        }
                        if (!found || cand_sse < best_sse) {
                            found = true;
                            best_sse = cand_sse;
                            chosen_exp = e;
                            chosen_sat = cand_sat;
                            for (size_t i = 0; i < count; ++i) best_codes[i] = tmp_codes[i];
                        }
                    }
                    if (!found) return KvFp8Status::Overflow;
                }
            }

            push_i16(meta, static_cast<int16_t>(chosen_exp));
            payload.insert(payload.end(), best_codes.begin(),
                           best_codes.begin() + static_cast<long>(count));
            saturated_total += chosen_sat;

            bool sentinel = false;
            bool overflow = false;
            if (!reconstruct_block(cfg.format, best_codes.data(), count, chosen_exp,
                                   rotate_block, scratch2.data(), out_block.data(),
                                   sentinel, overflow)) {
                return overflow ? KvFp8Status::Overflow : KvFp8Status::MalformedPayload;
            }
            for (size_t i = 0; i < count; ++i) {
                const double orig = static_cast<double>(data[start + i]);
                const double rec = static_cast<double>(out_block[i]);
                const double d = rec - orig;
                sse += d * d;
                sse_orig += orig * orig;
                const double ad = std::fabs(d);
                sum_abs += ad;
                if (ad > max_abs_err) max_abs_err = ad;
            }
        }
    }

    if (meta.size() != meta_bytes64 || payload.size() != payload_bytes64) {
        return KvFp8Status::EncodeLimit;
    }

    uint8_t flags = 0;
    if (cfg.rotate) flags |= kFlagRotated;
    if (cfg.adaptive_scale) flags |= kFlagAdaptiveScale;
    if (adaptive_block_flag) flags |= kFlagAdaptiveBlock;

    wire.assign(kKvFp8HeaderBytes, 0);
    fill_header(wire.data(), cfg.format, flags, block_size, cfg.rounding,
                cfg.overflow, elements, blocks, meta_bytes64, payload_bytes64,
                shape.rows, shape.row_width);
    seal_wire(wire, meta, payload);

    st = KvFp8Stats();
    st.status = KvFp8Status::Ok;
    st.elements = elements;
    st.rows = shape.rows;
    st.row_width = shape.row_width;
    st.blocks = blocks;
    st.raw_bytes = elements * 4ull;
    st.wire_bytes = wire.size();
    st.meta_bytes = meta_bytes64;
    st.payload_bytes = payload_bytes64;
    st.error_metrics_valid = true;
    st.rel_frobenius_error = std::sqrt(sse) / std::max(std::sqrt(sse_orig), 1e-30);
    st.mae = sum_abs / static_cast<double>(n);
    st.max_abs_error = max_abs_err;
    st.memory_ratio = static_cast<double>(st.wire_bytes) /
                      static_cast<double>(st.raw_bytes);
    st.saturated_codes_valid = true;
    st.saturated_codes = saturated_total;
    st.format = cfg.format;
    st.rounding = cfg.rounding;
    st.overflow = cfg.overflow;
    st.block_size = block_size;
    st.rotated = cfg.rotate;
    st.raw_fallback = false;
    st.adaptive_scale = cfg.adaptive_scale;
    st.adaptive_block_size = adaptive_block_flag;
    return KvFp8Status::Ok;
}

} // namespace

// -----------------------------------------------------------------------------
// Public status / names / primitives
// -----------------------------------------------------------------------------

const char * kv_fp8_status_reason(KvFp8Status status) noexcept {
    switch (status) {
        case KvFp8Status::Ok:                       return "OK";
        case KvFp8Status::InvalidArgument:          return "NODATA:invalid-argument";
        case KvFp8Status::InvalidConfig:            return "NODATA:invalid-config";
        case KvFp8Status::EmptyInput:               return "NODATA:empty-input";
        case KvFp8Status::NonFiniteInput:           return "NODATA:non-finite-input";
        case KvFp8Status::ShapeMismatch:            return "NODATA:shape-mismatch";
        case KvFp8Status::Overflow:                 return "NODATA:overflow";
        case KvFp8Status::ErrorBudgetUnsatisfiable: return "NODATA:error-budget-unsatisfiable";
        case KvFp8Status::EncodeLimit:              return "NODATA:encode-limit";
        case KvFp8Status::TruncatedWire:            return "RED:truncated-wire";
        case KvFp8Status::BadMagic:                 return "RED:bad-magic";
        case KvFp8Status::UnsupportedVersion:       return "RED:unsupported-version";
        case KvFp8Status::MalformedHeader:          return "RED:malformed-header";
        case KvFp8Status::ChecksumMismatch:         return "RED:checksum-mismatch";
        case KvFp8Status::ShaMismatch:              return "RED:sha-mismatch";
        case KvFp8Status::MalformedPayload:         return "RED:malformed-payload";
        case KvFp8Status::NonCanonical:             return "RED:non-canonical";
        case KvFp8Status::DecodeSentinel:           return "RED:decode-sentinel";
        case KvFp8Status::DecodeOverflow:           return "RED:decode-overflow";
        case KvFp8Status::TrailingBytes:            return "RED:trailing-bytes";
        case KvFp8Status::GuardViolation:           return "RED:guard-violation";
        case KvFp8Status::DecodeRange:              return "RED:decode-range";
        case KvFp8Status::WireShapeMismatch:        return "RED:shape-mismatch";
        case KvFp8Status::NonFinitePayload:         return "RED:non-finite-payload";
        case KvFp8Status::DecodeLimit:              return "RED:decode-limit";
    }
    return "NODATA:unknown-status";
}

const char * kv_fp8_format_name(KvFp8Format format) noexcept {
    return (format == KvFp8Format::E5M2) ? "E5M2" : "E4M3";
}

const char * kv_fp8_rounding_name(KvFp8Rounding rounding) noexcept {
    switch (rounding) {
        case KvFp8Rounding::NearestEven:         return "rne";
        case KvFp8Rounding::NearestAwayFromZero: return "rna";
        case KvFp8Rounding::TowardZero:          return "rtz";
    }
    return "unknown";
}

const char * kv_fp8_overflow_name(KvFp8Overflow overflow) noexcept {
    switch (overflow) {
        case KvFp8Overflow::ClampMaxFinite: return "clamp";
        case KvFp8Overflow::ErrorOnOverflow: return "error";
    }
    return "unknown";
}

const char * kv_fp8_execution_class() noexcept { return "CLASSICAL_CPU_NO_QUANTUM"; }

double kv_fp8_max_finite(KvFp8Format format) noexcept {
    return (format == KvFp8Format::E5M2) ? 57344.0 : 448.0;
}

bool kv_fp8_is_sentinel(KvFp8Format format, uint8_t code) noexcept {
    if (format == KvFp8Format::E5M2) {
        return (code & 0x7Cu) == 0x7Cu; // exponent field 31: Inf/NaN
    }
    return (code & 0x7Fu) == 0x7Fu;     // 0x7F / 0xFF NaN sentinel
}

bool kv_fp8_decode_scalar(KvFp8Format format, uint8_t code,
                          double & value_out) noexcept {
    if (!format_valid(format)) return false;
    if (kv_fp8_is_sentinel(format, code)) return false;
    value_out = fp8_code_to_double(format, code);
    return true;
}

KvFp8Status kv_fp8_encode_scalar(KvFp8Format format, double value,
                                 KvFp8Rounding rounding,
                                 KvFp8Overflow overflow,
                                 uint8_t & code_out,
                                 bool & saturated_out) noexcept {
    saturated_out = false;
    if (!format_valid(format) || !rounding_valid(rounding) || !overflow_valid(overflow)) {
        return KvFp8Status::InvalidArgument;
    }
    if (!std::isfinite(value)) return KvFp8Status::NonFiniteInput;

    const bool neg = std::signbit(value);
    const uint8_t sign_bit = neg ? 0x80u : 0x00u;
    const double a = std::fabs(value);
    if (a == 0.0) {
        code_out = sign_bit;
        return KvFp8Status::Ok;
    }
    const double maxf = kv_fp8_max_finite(format);
    if (a > maxf) {
        if (overflow == KvFp8Overflow::ErrorOnOverflow) {
            return KvFp8Status::Overflow;
        }
        code_out = static_cast<uint8_t>(sign_bit |
                                        static_cast<uint8_t>(max_positive_code(format)));
        saturated_out = true;
        return KvFp8Status::Ok;
    }

    const int max_code = max_positive_code(format);
    int lo = 0;
    int hi = max_code;
    while (lo < hi) {
        const int mid = (lo + hi + 1) / 2;
        if (fp8_code_to_double(format, static_cast<uint8_t>(mid)) <= a) {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    int mag = lo;
    const double vlo = fp8_code_to_double(format, static_cast<uint8_t>(lo));
    if (vlo != a) {
        const int up = lo + 1;
        const double vhi = fp8_code_to_double(format, static_cast<uint8_t>(up));
        const double dlo = a - vlo;
        const double dhi = vhi - a;
        bool choose_hi = false;
        switch (rounding) {
            case KvFp8Rounding::TowardZero:
                choose_hi = false;
                break;
            case KvFp8Rounding::NearestAwayFromZero:
                choose_hi = (dlo >= dhi);
                break;
            case KvFp8Rounding::NearestEven:
            default:
                if (dlo < dhi) {
                    choose_hi = false;
                } else if (dhi < dlo) {
                    choose_hi = true;
                } else {
                    choose_hi = ((lo & 1) != 0); // tie -> even code
                }
                break;
        }
        if (choose_hi) mag = up;
    }
    code_out = static_cast<uint8_t>(sign_bit | static_cast<uint8_t>(mag));
    return KvFp8Status::Ok;
}

// -----------------------------------------------------------------------------
// Config validation / helpers
// -----------------------------------------------------------------------------

bool kv_fp8_config_valid(const KvFp8Config & cfg, std::string * reason) {
    auto deny = [&](const char * why) {
        if (reason != nullptr) *reason = std::string("NODATA:invalid-config:") + why;
        return false;
    };
    if (!format_valid(cfg.format)) return deny("format");
    if (!rounding_valid(cfg.rounding)) return deny("rounding");
    if (!overflow_valid(cfg.overflow)) return deny("overflow");
    if (!valid_block_size(cfg.block_size)) return deny("block-size");
    if (cfg.adaptive_block_size) {
        if (cfg.block_size_ladder.empty() ||
            cfg.block_size_ladder.size() > kKvFp8MaxBlockSizeLadder) {
            return deny("block-size-ladder-size");
        }
        for (uint32_t bs : cfg.block_size_ladder) {
            if (!valid_block_size(bs)) return deny("block-size-ladder-entry");
        }
    }
    if (!std::isfinite(cfg.max_rel_error) || cfg.max_rel_error < 0.0) {
        return deny("max-rel-error");
    }
    if (cfg.max_elements == 0 || cfg.max_elements > kKvFp8HardMaxElements) {
        return deny("max-elements");
    }
    if (cfg.max_wire_bytes < kKvFp8HeaderBytes + kKvFp8TrailerBytes ||
        cfg.max_wire_bytes > kKvFp8HardMaxWireBytes) {
        return deny("max-wire-bytes");
    }
    return true;
}

size_t kv_fp8_block_count(size_t elements, uint32_t block_size) {
    if (elements == 0 || !valid_block_size(block_size)) return 0;
    if (elements > std::numeric_limits<size_t>::max() - (block_size - 1)) return 0;
    return (elements + block_size - 1) / block_size;
}

// -----------------------------------------------------------------------------
// Encode / decode
// -----------------------------------------------------------------------------

KvFp8Status kv_fp8_encode(const float * data, size_t n, const KvFp8Config & cfg,
                          std::vector<uint8_t> & wire,
                          KvFp8Stats * stats) {
    wire.clear();
    std::string why;
    if (!kv_fp8_config_valid(cfg, &why)) {
        return fail_with(stats, KvFp8Status::InvalidConfig);
    }
    if (n == 0) return fail_with(stats, KvFp8Status::EmptyInput);
    if (data == nullptr) return fail_with(stats, KvFp8Status::InvalidArgument);
    if (static_cast<uint64_t>(n) > cfg.max_elements ||
        static_cast<uint64_t>(n) > kKvFp8HardMaxElements) {
        return fail_with(stats, KvFp8Status::EncodeLimit);
    }

    Shape shape;
    if (cfg.row_width == 0) {
        if (n > std::numeric_limits<uint32_t>::max()) {
            return fail_with(stats, KvFp8Status::EncodeLimit);
        }
        shape.rows = 1;
        shape.row_width = static_cast<uint32_t>(n);
    } else {
        if (n % static_cast<size_t>(cfg.row_width) != 0) {
            return fail_with(stats, KvFp8Status::ShapeMismatch);
        }
        const size_t rows = n / static_cast<size_t>(cfg.row_width);
        if (rows == 0 || rows > std::numeric_limits<uint32_t>::max()) {
            return fail_with(stats, KvFp8Status::ShapeMismatch);
        }
        shape.rows = static_cast<uint32_t>(rows);
        shape.row_width = cfg.row_width;
    }

    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(data[i])) {
            return fail_with(stats, KvFp8Status::NonFiniteInput);
        }
    }

    if (cfg.force_raw) {
        KvFp8Stats st;
        const KvFp8Status s = encode_raw_lane(data, n, cfg, shape, wire, st);
        if (s != KvFp8Status::Ok) {
            wire.clear();
            return fail_with(stats, s);
        }
        if (stats != nullptr) *stats = st;
        return KvFp8Status::Ok;
    }

    std::vector<uint32_t> sizes;
    if (cfg.adaptive_block_size) {
        sizes = cfg.block_size_ladder;
        std::sort(sizes.begin(), sizes.end());
        sizes.erase(std::unique(sizes.begin(), sizes.end()), sizes.end());
    } else {
        sizes.push_back(cfg.block_size);
    }

    bool have_best = false;
    KvFp8Status last_failure = KvFp8Status::EncodeLimit;
    std::vector<uint8_t> best_wire;
    KvFp8Stats best_stats;
    for (uint32_t bs : sizes) {
        std::vector<uint8_t> cand_wire;
        KvFp8Stats cand_stats;
        const KvFp8Status s = encode_candidate(data, n, cfg, shape, bs,
                                               cfg.adaptive_block_size,
                                               cand_wire, cand_stats);
        if (s != KvFp8Status::Ok) {
            if (s == KvFp8Status::EncodeLimit) {
                last_failure = s;
                continue;
            }
            return fail_with(stats, s);
        }
        if (cfg.max_rel_error > 0.0 &&
            cand_stats.rel_frobenius_error > cfg.max_rel_error) {
            last_failure = KvFp8Status::ErrorBudgetUnsatisfiable;
            continue;
        }
        bool better = false;
        if (!have_best) {
            better = true;
        } else if (cand_wire.size() < best_wire.size()) {
            better = true;
        } else if (cand_wire.size() == best_wire.size()) {
            if (cand_stats.rel_frobenius_error < best_stats.rel_frobenius_error) {
                better = true;
            } else if (cand_stats.rel_frobenius_error == best_stats.rel_frobenius_error &&
                       bs < best_stats.block_size) {
                better = true;
            }
        }
        if (better) {
            have_best = true;
            best_wire = std::move(cand_wire);
            best_stats = cand_stats;
        }
    }

    if (!have_best) {
        if (cfg.allow_raw_fallback) {
            KvFp8Stats st;
            const KvFp8Status s = encode_raw_lane(data, n, cfg, shape, wire, st);
            if (s != KvFp8Status::Ok) {
                wire.clear();
                return fail_with(stats, s);
            }
            if (stats != nullptr) *stats = st;
            return KvFp8Status::Ok;
        }
        return fail_with(stats, last_failure == KvFp8Status::EncodeLimit
                                    ? KvFp8Status::EncodeLimit
                                    : KvFp8Status::ErrorBudgetUnsatisfiable);
    }

    wire = std::move(best_wire);
    if (stats != nullptr) *stats = best_stats;
    return KvFp8Status::Ok;
}

KvFp8Status kv_fp8_decode(const uint8_t * wire, size_t wire_len,
                          std::vector<float> & out,
                          KvFp8Stats * stats) {
    out.clear();
    auto fail = [&](KvFp8Status s) {
        out.clear();
        return fail_with(stats, s);
    };

    if (wire == nullptr) return fail(KvFp8Status::InvalidArgument);
    if (wire_len < kKvFp8HeaderBytes + kKvFp8TrailerBytes) {
        return fail(KvFp8Status::TruncatedWire);
    }
    if (wire_len > kKvFp8HardMaxWireBytes) return fail(KvFp8Status::GuardViolation);

    const uint8_t * hdr = wire;
    if (std::memcmp(hdr, kMagic, 4) != 0) return fail(KvFp8Status::BadMagic);
    if (read_u16(hdr + 4) != kKvFp8WireVersion) {
        return fail(KvFp8Status::UnsupportedVersion);
    }
    const uint8_t format_byte = hdr[6];
    if (format_byte != kFormatE4M3 && format_byte != kFormatE5M2) {
        return fail(KvFp8Status::MalformedHeader);
    }
    const KvFp8Format format = static_cast<KvFp8Format>(format_byte);
    const uint8_t flags = hdr[7];
    if ((flags & static_cast<uint8_t>(~kKnownFlags)) != 0) {
        return fail(KvFp8Status::NonCanonical);
    }
    const uint32_t block_size = read_u16(hdr + 8);
    if (read_u16(hdr + 10) != kHeaderBytes16) {
        return fail(KvFp8Status::MalformedHeader);
    }
    if (hdr[12] > kRoundTowardZero) return fail(KvFp8Status::MalformedHeader);
    if (hdr[13] > kSatError) return fail(KvFp8Status::MalformedHeader);
    if (read_u16(hdr + 14) != 0) return fail(KvFp8Status::NonCanonical);

    const uint64_t elements = read_u64(hdr + 16);
    const uint64_t blocks = read_u64(hdr + 24);
    const uint64_t meta_bytes = read_u64(hdr + 32);
    const uint64_t payload_bytes = read_u64(hdr + 40);
    const uint64_t checksum = read_u64(hdr + 48);
    const uint64_t rows = read_u32(hdr + 56);
    const uint64_t row_width = read_u32(hdr + 60);

    if (elements == 0) return fail(KvFp8Status::GuardViolation);
    if (elements > kKvFp8HardMaxElements) return fail(KvFp8Status::GuardViolation);
    if (rows == 0 || row_width == 0) return fail(KvFp8Status::WireShapeMismatch);
    if (rows * row_width != elements) return fail(KvFp8Status::WireShapeMismatch);

    const bool raw_lane = (flags & kFlagRaw) != 0;
    if (raw_lane) {
        if ((flags & static_cast<uint8_t>(~kFlagRaw)) != 0) {
            return fail(KvFp8Status::NonCanonical);
        }
        if (block_size != 0) return fail(KvFp8Status::MalformedHeader);
        if (blocks != 0 || meta_bytes != 0) return fail(KvFp8Status::MalformedHeader);
        if (payload_bytes != elements * 4ull) return fail(KvFp8Status::MalformedHeader);
    } else {
        if (!valid_block_size(block_size)) return fail(KvFp8Status::MalformedHeader);
        uint64_t expected_blocks = 0;
        uint64_t bpr = 0;
        if (!count_blocks_checked(rows, row_width, block_size,
                                  expected_blocks, bpr)) {
            return fail(KvFp8Status::GuardViolation);
        }
        if (blocks != expected_blocks) return fail(KvFp8Status::WireShapeMismatch);
        if (blocks == 0 || blocks > kKvFp8HardMaxBlocks) {
            return fail(KvFp8Status::GuardViolation);
        }
        if (meta_bytes != blocks * 2ull) return fail(KvFp8Status::MalformedHeader);
        if (payload_bytes != elements) return fail(KvFp8Status::MalformedHeader);
    }

    if (meta_bytes > kKvFp8HardMaxWireBytes ||
        payload_bytes > kKvFp8HardMaxWireBytes) {
        return fail(KvFp8Status::GuardViolation);
    }
    const uint64_t expected_total = static_cast<uint64_t>(kKvFp8HeaderBytes) +
                                    meta_bytes + payload_bytes +
                                    static_cast<uint64_t>(kKvFp8TrailerBytes);
    if (expected_total > kKvFp8HardMaxWireBytes) {
        return fail(KvFp8Status::GuardViolation);
    }
    if (static_cast<uint64_t>(wire_len) < expected_total) {
        return fail(KvFp8Status::TruncatedWire);
    }
    if (static_cast<uint64_t>(wire_len) > expected_total) {
        return fail(KvFp8Status::TrailingBytes);
    }

    const uint8_t * meta = wire + kKvFp8HeaderBytes;
    const uint8_t * payload = meta + static_cast<size_t>(meta_bytes);

    const uint64_t got_checksum = compute_checksum(
        hdr, meta, static_cast<size_t>(meta_bytes), payload,
        static_cast<size_t>(payload_bytes));
    if (got_checksum != checksum) return fail(KvFp8Status::ChecksumMismatch);

    uint8_t digest[32];
    sha256_raw(wire, wire_len - kKvFp8TrailerBytes, digest);
    if (std::memcmp(digest, wire + (wire_len - kKvFp8TrailerBytes), 32) != 0) {
        return fail(KvFp8Status::ShaMismatch);
    }

    const uint32_t rounding_u8 = hdr[12];
    const uint32_t saturation_u8 = hdr[13];
    const uint32_t bpr_u32 = raw_lane
        ? 0u
        : static_cast<uint32_t>((row_width + block_size - 1) / block_size);

    KvFp8Stats st;
    st.elements = elements;
    st.rows = rows;
    st.row_width = row_width;
    st.blocks = blocks;
    st.raw_bytes = elements * 4ull;
    st.wire_bytes = wire_len;
    st.meta_bytes = meta_bytes;
    st.payload_bytes = payload_bytes;
    st.error_metrics_valid = false;
    st.rel_frobenius_error = 0.0;
    st.mae = 0.0;
    st.max_abs_error = 0.0;
    st.memory_ratio = static_cast<double>(st.wire_bytes) /
                      static_cast<double>(st.raw_bytes);
    st.saturated_codes_valid = false;
    st.saturated_codes = 0;
    st.format = format;
    st.rounding = static_cast<KvFp8Rounding>(rounding_u8);
    st.overflow = static_cast<KvFp8Overflow>(saturation_u8);
    st.block_size = block_size;
    st.rotated = (flags & kFlagRotated) != 0;
    st.raw_fallback = raw_lane;
    st.adaptive_scale = (flags & kFlagAdaptiveScale) != 0;
    st.adaptive_block_size = (flags & kFlagAdaptiveBlock) != 0;

    if (raw_lane) {
        std::vector<float> tmp(static_cast<size_t>(elements));
        for (size_t i = 0; i < tmp.size(); ++i) {
            const float f = read_f32(payload + 4 * i);
            if (!std::isfinite(f)) return fail(KvFp8Status::NonFinitePayload);
            tmp[i] = f;
        }
        out = std::move(tmp);
        if (stats != nullptr) *stats = st;
        return KvFp8Status::Ok;
    }

    // Validate every exponent before allocating output.
    for (uint64_t b = 0; b < blocks; ++b) {
        const int e = read_i16(meta + 2 * b);
        if (e < kKvFp8MinExponent || e > kKvFp8MaxExponent) {
            return fail(KvFp8Status::DecodeRange);
        }
    }

    std::vector<float> result(static_cast<size_t>(elements));
    std::vector<double> scratch(block_size);
    const bool do_rotate = (flags & kFlagRotated) != 0;
    size_t payload_off = 0;
    uint64_t block_index = 0;
    for (uint64_t r = 0; r < rows; ++r) {
        const uint64_t row_start = r * row_width;
        for (uint32_t b = 0; b < bpr_u32; ++b) {
            const uint64_t offset_in_row = static_cast<uint64_t>(b) * block_size;
            const size_t count = static_cast<size_t>(std::min<uint64_t>(
                block_size, row_width - offset_in_row));
            const int exp = read_i16(meta + 2 * block_index);
            const bool rotate_block = do_rotate && (count == block_size);
            bool sentinel = false;
            bool overflow = false;
            if (!reconstruct_block(format, payload + payload_off, count, exp,
                                   rotate_block, scratch.data(),
                                   result.data() + row_start + offset_in_row,
                                   sentinel, overflow)) {
                if (sentinel) return fail(KvFp8Status::DecodeSentinel);
                return fail(KvFp8Status::DecodeOverflow);
            }
            payload_off += count;
            ++block_index;
        }
    }
    if (payload_off != elements || block_index != blocks) {
        return fail(KvFp8Status::MalformedPayload);
    }

    out = std::move(result);
    if (stats != nullptr) *stats = st;
    return KvFp8Status::Ok;
}

// -----------------------------------------------------------------------------
// Public wire primitives / receipt
// -----------------------------------------------------------------------------

uint64_t kv_fp8_fnv1a64(const uint8_t * data, size_t len) noexcept {
    return fnv_update(kFnvOffset, data, len);
}

void kv_fp8_sha256(const uint8_t * data, size_t len, uint8_t out[32]) noexcept {
    sha256_raw(data, len, out);
}

std::string kv_fp8_hex_digest(const uint8_t digest[32]) {
    return to_hex(digest, 32);
}

std::string kv_fp8_sha256_hex(const void * data, size_t len) {
    uint8_t digest[32];
    sha256_raw(static_cast<const uint8_t *>(data), len, digest);
    return to_hex(digest, 32);
}

KvFp8Receipt kv_fp8_receipt(const std::vector<uint8_t> & wire,
                            const KvFp8Stats & stats) {
    KvFp8Receipt r;
    r.format = stats.format;
    r.rounding = stats.rounding;
    r.overflow = stats.overflow;
    r.elements = stats.elements;
    r.rows = stats.rows;
    r.row_width = stats.row_width;
    r.blocks = stats.blocks;
    r.raw_bytes = stats.raw_bytes;
    r.wire_bytes = stats.wire_bytes;
    r.meta_bytes = stats.meta_bytes;
    r.payload_bytes = stats.payload_bytes;
    r.block_size = stats.block_size;
    r.rotated = stats.rotated;
    r.raw_fallback = stats.raw_fallback;
    r.adaptive_scale = stats.adaptive_scale;
    r.adaptive_block_size = stats.adaptive_block_size;
    r.error_metrics_valid = stats.error_metrics_valid;
    r.saturated_codes_valid = stats.saturated_codes_valid;
    r.saturated_codes = stats.saturated_codes;
    r.rel_frobenius_error = stats.rel_frobenius_error;
    r.memory_ratio = stats.memory_ratio;
    r.sha256 = kv_fp8_sha256_hex(wire.data(), wire.size());
    r.canonical = kv_fp8_receipt_canonical(r);
    r.receipt_sha256 = kv_fp8_sha256_hex(r.canonical.data(), r.canonical.size());
    return r;
}

std::string kv_fp8_receipt_canonical(const KvFp8Receipt & receipt) {
    char buf[640];
    std::snprintf(
        buf, sizeof(buf),
        "kvfp8 v%u fmt=%s rnd=%s ovf=%s elements=%llu rows=%llu row_width=%llu "
        "blocks=%llu raw=%llu wire=%llu meta=%llu payload=%llu block_size=%u "
        "rot=%d rawlane=%d adscale=%d adblock=%d satcodes=%s%llu err=%s%.9g "
        "ratio=%.6f sha=%s",
        static_cast<unsigned>(receipt.version),
        kv_fp8_format_name(receipt.format),
        kv_fp8_rounding_name(receipt.rounding),
        kv_fp8_overflow_name(receipt.overflow),
        static_cast<unsigned long long>(receipt.elements),
        static_cast<unsigned long long>(receipt.rows),
        static_cast<unsigned long long>(receipt.row_width),
        static_cast<unsigned long long>(receipt.blocks),
        static_cast<unsigned long long>(receipt.raw_bytes),
        static_cast<unsigned long long>(receipt.wire_bytes),
        static_cast<unsigned long long>(receipt.meta_bytes),
        static_cast<unsigned long long>(receipt.payload_bytes),
        receipt.block_size,
        receipt.rotated ? 1 : 0,
        receipt.raw_fallback ? 1 : 0,
        receipt.adaptive_scale ? 1 : 0,
        receipt.adaptive_block_size ? 1 : 0,
        receipt.saturated_codes_valid ? "" : "NODATA:",
        static_cast<unsigned long long>(receipt.saturated_codes),
        receipt.error_metrics_valid ? "" : "NODATA:",
        receipt.rel_frobenius_error,
        receipt.memory_ratio,
        receipt.sha256.c_str());
    std::string s(buf);
    for (char & c : s) {
        if (c == ',') c = '.';
    }
    return s;
}

// -----------------------------------------------------------------------------
// Matched int8 / KVQL-style scalar quantizer control
// -----------------------------------------------------------------------------

KvFp8Status kv_fp8_control_roundtrip(const float * data, size_t n, uint8_t bits,
                                     uint32_t block_size, bool rotate,
                                     KvFp8ControlStats * stats) {
    auto fail = [&](KvFp8Status s) {
        if (stats != nullptr) {
            *stats = KvFp8ControlStats();
            stats->status = s;
        }
        return s;
    };
    if (stats != nullptr) *stats = KvFp8ControlStats();
    if (data == nullptr) return fail(KvFp8Status::InvalidArgument);
    if (n == 0) return fail(KvFp8Status::EmptyInput);
    if (static_cast<uint64_t>(n) > kKvFp8HardMaxElements) {
        return fail(KvFp8Status::EncodeLimit);
    }
    if (bits < 2 || bits > 8) return fail(KvFp8Status::InvalidConfig);
    if (!valid_block_size(block_size)) return fail(KvFp8Status::InvalidConfig);
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(data[i])) return fail(KvFp8Status::NonFiniteInput);
    }

    const int qmax = (1 << (bits - 1)) - 1;
    const uint64_t blocks = (static_cast<uint64_t>(n) + block_size - 1) / block_size;
    std::vector<double> scratch(block_size);
    std::vector<double> scratch2(block_size);
    std::vector<int> codes(block_size);

    double sse = 0.0;
    double sse_orig = 0.0;
    double sum_abs = 0.0;
    double max_abs_err = 0.0;

    for (size_t start = 0; start < n; start += block_size) {
        const size_t count = std::min<size_t>(block_size, n - start);
        const bool full = (count == block_size);
        const bool rotate_block = rotate && full;
        for (size_t i = 0; i < count; ++i) {
            scratch[i] = static_cast<double>(data[start + i]);
        }
        if (rotate_block) fwht_orthonormal(scratch.data(), count);
        double max_abs = 0.0;
        for (size_t i = 0; i < count; ++i) {
            const double a = std::fabs(scratch[i]);
            if (a > max_abs) max_abs = a;
        }

        const double scale = (max_abs > 0.0)
            ? max_abs / static_cast<double>(qmax)
            : 0.0;
        for (size_t i = 0; i < count; ++i) {
            if (scale == 0.0) {
                codes[i] = 0;
                scratch2[i] = 0.0;
                continue;
            }
            const double x = scratch[i] / scale;
            const double ax = std::fabs(x);
            double fl = std::floor(ax);
            const double frac = ax - fl;
            if (frac > 0.5) {
                fl += 1.0;
            } else if (frac == 0.5) {
                // round-half-to-even on magnitude
                const long long fi = static_cast<long long>(fl);
                if ((fi & 1LL) != 0) fl += 1.0;
            }
            long long q = static_cast<long long>(fl);
            if (q > qmax) q = qmax;
            if (x < 0.0) q = -q;
            codes[i] = static_cast<int>(q);
            scratch2[i] = static_cast<double>(q) * scale;
        }
        if (rotate_block) fwht_orthonormal(scratch2.data(), count);
        for (size_t i = 0; i < count; ++i) {
            const double orig = static_cast<double>(data[start + i]);
            const double rec = static_cast<double>(static_cast<float>(scratch2[i]));
            const double d = rec - orig;
            sse += d * d;
            sse_orig += orig * orig;
            const double ad = std::fabs(d);
            sum_abs += ad;
            if (ad > max_abs_err) max_abs_err = ad;
        }
    }

    KvFp8ControlStats st;
    st.status = KvFp8Status::Ok;
    st.elements = n;
    st.blocks = blocks;
    st.raw_bytes = static_cast<uint64_t>(n) * 4ull;
    const uint64_t code_bytes = (static_cast<uint64_t>(n) * bits + 7ull) / 8ull;
    st.wire_bytes = 40ull + code_bytes + 4ull * blocks;
    st.bits = bits;
    st.block_size = block_size;
    st.rotated = rotate;
    st.rel_frobenius_error = std::sqrt(sse) / std::max(std::sqrt(sse_orig), 1e-30);
    st.mae = sum_abs / static_cast<double>(n);
    st.max_abs_error = max_abs_err;
    st.memory_ratio = static_cast<double>(st.wire_bytes) /
                      static_cast<double>(st.raw_bytes);
    if (stats != nullptr) *stats = st;
    return KvFp8Status::Ok;
}

} // namespace kvfp8
} // namespace cyber_llama
