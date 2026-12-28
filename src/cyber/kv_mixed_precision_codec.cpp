// Clean-room deterministic mixed-precision KV codec (PROTOTYPE).
//
// Purely CLASSICAL CPU code (C++17 standard library only). No quantum
// algorithm, quantum speedup, GPU or accelerator claim is made. Rotation is an
// orthonormal Walsh-Hadamard transform, so L2 reconstruction error is identical
// in the original and rotated domains. Given identical inputs the wire bytes are
// bit-identical.

#include "cyber_llama/kv_mixed_precision_codec.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <queue>
#include <utility>

namespace cyber_llama {
namespace kvmp {

namespace {

// --- wire constants ----------------------------------------------------------

constexpr uint8_t  kMagic[4]      = { 'K', 'V', 'M', 'P' };
constexpr uint8_t  kFlagRotated   = 1u << 0;
constexpr uint8_t  kFlagRaw       = 1u << 1;
constexpr uint8_t  kFlagRice      = 1u << 2; // informational: some tile used Rice
constexpr uint8_t  kFlagTileBound = 1u << 3;
constexpr uint8_t  kFlagPackedWidths = 1u << 4; // v2 only
constexpr uint8_t  kFlagScaleElision = 1u << 5; // v2 only
constexpr uint8_t  kKnownFlags    = kFlagRotated | kFlagRaw | kFlagRice | kFlagTileBound;
constexpr uint8_t  kKnownFlagsV2  = kKnownFlags | kFlagPackedWidths | kFlagScaleElision;
constexpr uint32_t kInvalidBytes  = 0xFFFFFFFFu;

constexpr uint8_t  kBitsByLevel[10] = { 2, 3, 4, 5, 6, 8, 32, 10, 12, 16 };
constexpr uint8_t  kMaxLevel       = 9;
constexpr uint8_t  kLevelW10       = 7;
constexpr uint8_t  kLevelW12       = 8;
constexpr uint8_t  kLevelW16       = 9;

bool level_allowed(const KvMpConfig & cfg, uint8_t level) {
    if (level < kKvMpWidthLevels) {
        return cfg.allow_bits[level] && (level != 6 || cfg.allow_raw_tiles);
    }
    if (cfg.wire_version < kKvMpWireVersionExtended) return false;
    if (level == kLevelW10) return cfg.allow_w10;
    if (level == kLevelW12) return cfg.allow_w12;
    if (level == kLevelW16) return cfg.allow_w16;
    return false;
}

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
    for (int i = 0; i < 8; ++i) p[i] = static_cast<uint8_t>((v >> (8 * i)) & 0xFFu);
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
    for (int i = 0; i < 8; ++i) v |= static_cast<uint64_t>(p[i]) << (8 * i);
    return v;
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

// Checksum covers header[0..48) || header[56..64) || meta || payload, i.e. the
// header with the checksum field itself excluded.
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

void sha256(const uint8_t * data, size_t len, uint8_t out[32]) {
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
                block[i] = static_cast<uint8_t>((bitlen >> (8 * (total - 1 - idx))) & 0xFFu);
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
            const uint32_t s0 = rotr32(w[i - 15], 7) ^ rotr32(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const uint32_t s1 = rotr32(w[i - 2], 17) ^ rotr32(w[i - 2], 19) ^ (w[i - 2] >> 10);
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

// --- binary16 (IEEE half) ----------------------------------------------------

float f16_to_f32(uint16_t h) {
    const uint32_t s = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t e = (h >> 10) & 0x1Fu;
    uint32_t m = h & 0x3FFu;
    uint32_t x = 0;
    if (e == 0) {
        if (m == 0) {
            x = s;
        } else {
            int p = 0;
            while (m >> (p + 1)) ++p;
            const uint32_t exp = static_cast<uint32_t>(p - 24 + 127);
            const uint32_t frac = (m << (23 - p)) & 0x7FFFFFu;
            x = s | (exp << 23) | frac;
        }
    } else if (e == 31) {
        x = s | 0x7F800000u | (m << 13);
    } else {
        x = s | ((e + 112u) << 23) | (m << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &x, sizeof(f));
    return f;
}

// Round-to-nearest-even float32 -> binary16. Returns false when the value is
// not representable (overflow or underflow to zero), so callers can fall back.
bool f32_to_f16(float f, uint16_t & out) {
    uint32_t x = 0;
    std::memcpy(&x, &f, sizeof(x));
    const uint32_t s = (x >> 16) & 0x8000u;
    const uint32_t exp = (x >> 23) & 0xFFu;
    const uint32_t m = x & 0x7FFFFFu;
    if (exp == 0xFFu) return false;
    if (exp == 0) {
        if (m == 0) { out = static_cast<uint16_t>(s); return true; }
        return false; // float subnormal underflows binary16
    }
    const int32_t e = static_cast<int32_t>(exp) - 127;
    if (e > 15) return false;
    if (e >= -14) {
        uint32_t mant = m >> 13;
        const uint32_t rem = m & 0x1FFFu;
        if (rem > 0x1000u || (rem == 0x1000u && (mant & 1u))) ++mant;
        const uint32_t bits = (static_cast<uint32_t>(e + 15) << 10) + mant;
        if (bits >= 0x7C00u) return false;
        out = static_cast<uint16_t>(s | bits);
        return true;
    }
    if (e < -25) return false;
    const uint32_t sig = (1u << 23) | m;
    const uint32_t shift = static_cast<uint32_t>(-(e + 1));
    if (shift == 0 || shift >= 32) return false;
    uint32_t q = sig >> shift;
    const uint32_t rem = sig & ((1u << shift) - 1u);
    const uint32_t halfway = 1u << (shift - 1);
    if (rem > halfway || (rem == halfway && (q & 1u))) ++q;
    if (q == 0) return false;
    if (q >= 0x400u) { out = static_cast<uint16_t>(s | 0x0400u); return true; }
    out = static_cast<uint16_t>(s | q);
    return true;
}

// --- orthonormal FWHT -------------------------------------------------------

// In-place orthonormal Walsh-Hadamard transform of a power-of-two block.
// H is symmetric with H^2 = n I, so scaling by 1/sqrt(n) makes it its own
// inverse and preserves the L2 norm exactly (in exact arithmetic).
void fwht_orthonormal(float * v, uint32_t n) {
    for (uint32_t h = 1; h < n; h <<= 1) {
        for (uint32_t i = 0; i < n; i += (h << 1)) {
            for (uint32_t j = i; j < i + h; ++j) {
                const float a = v[j];
                const float b = v[j + h];
                v[j] = a + b;
                v[j + h] = a - b;
            }
        }
    }
    const float s = 1.0f / std::sqrt(static_cast<float>(n));
    for (uint32_t i = 0; i < n; ++i) v[i] *= s;
}

// --- bit packing ------------------------------------------------------------

struct BitWriter {
    std::vector<uint8_t> & out;
    uint64_t acc = 0;
    uint32_t nbits = 0;

    explicit BitWriter(std::vector<uint8_t> & o) : out(o) {}

    void put(uint32_t value, uint32_t n) {
        if (n == 0) return;
        acc |= static_cast<uint64_t>(value) << nbits;
        nbits += n;
        while (nbits >= 8) {
            out.push_back(static_cast<uint8_t>(acc & 0xFFu));
            acc >>= 8;
            nbits -= 8;
        }
    }
    void finish() {
        if (nbits > 0) {
            out.push_back(static_cast<uint8_t>(acc & 0xFFu));
            acc = 0;
            nbits = 0;
        }
    }
};

struct BitReader {
    const uint8_t * data;
    size_t nbytes;
    uint64_t bitpos = 0;

    BitReader(const uint8_t * d, size_t n) : data(d), nbytes(n) {}

    bool get_bit(uint32_t & b) {
        if (bitpos >= static_cast<uint64_t>(nbytes) * 8ull) return false;
        b = (data[bitpos >> 3] >> (bitpos & 7u)) & 1u;
        ++bitpos;
        return true;
    }
    bool get(uint32_t & v, uint32_t n) {
        v = 0;
        for (uint32_t i = 0; i < n; ++i) {
            uint32_t b = 0;
            if (!get_bit(b)) return false;
            v |= b << i;
        }
        return true;
    }
    size_t consumed_bytes() const { return static_cast<size_t>((bitpos + 7u) / 8u); }
    bool padding_zero() const {
        const size_t used = static_cast<size_t>(bitpos);
        const size_t end = consumed_bytes() * 8u;
        for (size_t i = used; i < end; ++i) {
            if (((data[i >> 3] >> (i & 7u)) & 1u) != 0) return false;
        }
        return true;
    }
};

int32_t sign_extend(uint32_t u, uint32_t bits) {
    const uint32_t sign = 1u << (bits - 1);
    return static_cast<int32_t>((u ^ sign) - sign);
}

// --- geometry ---------------------------------------------------------------

struct Geometry {
    uint32_t rows = 0;
    uint32_t row_width = 0;
    uint32_t tile_size = 0;
    uint32_t tiles_per_row = 0;
    uint64_t elements = 0;
    uint64_t tiles = 0;
};

bool is_pow2(uint32_t v) { return v != 0 && (v & (v - 1)) == 0; }

KvMpStatus make_geometry(uint64_t n, uint32_t row_width_cfg, uint32_t tile_size,
                         uint64_t max_elements, uint64_t max_tiles,
                         Geometry & g) {
    if (n == 0) return KvMpStatus::EmptyInput;
    if (n > max_elements) return KvMpStatus::EncodeLimit;
    if (n > 0xFFFFFFFFull) return KvMpStatus::ShapeMismatch;
    if (!is_pow2(tile_size) || tile_size < kKvMpMinTileSize || tile_size > kKvMpMaxTileSize) {
        return KvMpStatus::InvalidConfig;
    }
    uint32_t row_width = 0;
    uint64_t rows = 0;
    if (row_width_cfg == 0) {
        row_width = static_cast<uint32_t>(n);
        rows = 1;
    } else {
        row_width = row_width_cfg;
        if (row_width == 0 || n % row_width != 0) return KvMpStatus::ShapeMismatch;
        rows = n / row_width;
    }
    if (rows == 0 || rows > 0xFFFFFFFFull) return KvMpStatus::ShapeMismatch;
    const uint64_t tpr = (static_cast<uint64_t>(row_width) + tile_size - 1) / tile_size;
    if (tpr == 0) return KvMpStatus::ShapeMismatch;
    if (rows > max_tiles / tpr) return KvMpStatus::EncodeLimit;
    const uint64_t tiles = rows * tpr;
    if (tiles > max_tiles) return KvMpStatus::EncodeLimit;
    g.rows = static_cast<uint32_t>(rows);
    g.row_width = row_width;
    g.tile_size = tile_size;
    g.tiles_per_row = static_cast<uint32_t>(tpr);
    g.elements = n;
    g.tiles = tiles;
    return KvMpStatus::Ok;
}

void tile_location(const Geometry & g, uint64_t t, uint64_t & base, uint32_t & count) {
    const uint64_t row = t / g.tiles_per_row;
    const uint32_t ti = static_cast<uint32_t>(t % g.tiles_per_row);
    const uint32_t col = ti * g.tile_size;
    count = std::min(g.tile_size, g.row_width - col);
    base = row * g.row_width + col;
}

// --- per-tile evaluation ----------------------------------------------------

struct LevelEval {
    bool valid = false;
    uint32_t bytes = 0;
    double sse = 0.0;
    double max_err = 0.0;
    uint16_t scale_bits = 0;
    uint8_t bits = 0;
    uint8_t mode = 0; // 0 fixed, 1 rice, 2 raw
    uint8_t rice_k = 0;
};

int32_t quantize_value(float v, float scale, int32_t qmax) {
    if (!(scale > 0.0f)) return 0;
    const float q = v / scale;
    float r = q >= 0.0f ? std::floor(q + 0.5f) : std::ceil(q - 0.5f);
    if (r > static_cast<float>(qmax)) r = static_cast<float>(qmax);
    if (r < static_cast<float>(-qmax)) r = static_cast<float>(-qmax);
    return static_cast<int32_t>(r);
}

uint32_t zigzag(int32_t c) {
    return c >= 0 ? static_cast<uint32_t>(c) * 2u
                  : static_cast<uint32_t>(-c) * 2u - 1u;
}

void eval_tile(const float * data, const Geometry & g, uint64_t t, uint8_t level,
               bool rotate, bool allow_entropy,
               std::vector<float> & scratch, std::vector<int32_t> & codes,
               LevelEval & out) {
    out = LevelEval{};
    uint64_t base = 0;
    uint32_t count = 0;
    tile_location(g, t, base, count);
    const float * src = data + base;

    if (level == 6) {
        out.valid = true;
        out.bytes = count * 4u;
        out.bits = 32;
        out.mode = 2;
        return;
    }

    const uint8_t bits = kBitsByLevel[level];
    const int32_t qmax = (static_cast<int32_t>(1) << (bits - 1)) - 1;
    const bool full = (count == g.tile_size);

    scratch.resize(g.tile_size);
    std::copy(src, src + count, scratch.begin());
    if (full && rotate) {
        fwht_orthonormal(scratch.data(), g.tile_size);
    } else {
        std::fill(scratch.begin() + count, scratch.end(), 0.0f);
    }

    float max_abs = 0.0f;
    for (uint32_t i = 0; i < count; ++i) {
        max_abs = std::max(max_abs, std::fabs(scratch[i]));
    }
    const float scale = qmax > 0 ? max_abs / static_cast<float>(qmax) : 0.0f;
    uint16_t sb = 0;
    if (scale > 0.0f && !f32_to_f16(scale, sb)) return;
    const float sq = f16_to_f32(sb);
    if (max_abs > 0.0f && !(sq > 0.0f)) return;

    codes.resize(count);
    double sse = 0.0;
    double maxerr = 0.0;
    for (uint32_t i = 0; i < count; ++i) {
        const int32_t c = quantize_value(scratch[i], scale, qmax);
        codes[i] = c;
        const double e = static_cast<double>(scratch[i]) - static_cast<double>(c) * static_cast<double>(sq);
        sse += e * e;
        maxerr = std::max(maxerr, std::fabs(e));
    }

    out.valid = true;
    out.bits = bits;
    out.scale_bits = sb;
    out.sse = sse;
    out.max_err = maxerr;

    const uint32_t fixed_bytes = static_cast<uint32_t>((static_cast<uint64_t>(count) * bits + 7u) / 8u);
    out.bytes = fixed_bytes;
    out.mode = 0;

    if (allow_entropy) {
        uint8_t best_k = 0;
        uint64_t best_bits = std::numeric_limits<uint64_t>::max();
        for (uint8_t k = 0; k <= bits; ++k) {
            uint64_t total = 0;
            for (uint32_t i = 0; i < count; ++i) {
                total += static_cast<uint64_t>(zigzag(codes[i]) >> k) + 1u + k;
            }
            if (total < best_bits) {
                best_bits = total;
                best_k = k;
            }
        }
        const uint32_t rice_bytes = static_cast<uint32_t>(1u + (best_bits + 7u) / 8u);
        if (rice_bytes < fixed_bytes) {
            out.mode = 1;
            out.rice_k = best_k;
            out.bytes = rice_bytes;
        }
    }
}

void append_tile(const float * data, const Geometry & g, uint64_t t,
                 const LevelEval & ev, const std::vector<int32_t> & codes,
                 std::vector<uint8_t> & payload) {
    uint64_t base = 0;
    uint32_t count = 0;
    tile_location(g, t, base, count);

    if (ev.mode == 2) {
        for (uint32_t i = 0; i < count; ++i) push_f32(payload, data[base + i]);
        return;
    }
    if (ev.mode == 0) {
        BitWriter bw(payload);
        const uint32_t mask = (1u << ev.bits) - 1u;
        for (uint32_t i = 0; i < count; ++i) {
            bw.put(static_cast<uint32_t>(codes[i]) & mask, ev.bits);
        }
        bw.finish();
        return;
    }
    payload.push_back(ev.rice_k);
    BitWriter bw(payload);
    for (uint32_t i = 0; i < count; ++i) {
        const uint32_t zz = zigzag(codes[i]);
        const uint32_t q = zz >> ev.rice_k;
        for (uint32_t u = 0; u < q; ++u) bw.put(1, 1);
        bw.put(0, 1);
        if (ev.rice_k > 0) bw.put(zz & ((1u << ev.rice_k) - 1u), ev.rice_k);
    }
    bw.finish();
}

// --- width metadata ---------------------------------------------------------

uint8_t width_code(uint8_t level, bool rice, uint16_t version) {
    const uint8_t rice_bit = version >= kKvMpWireVersionExtended ? 0x10u : 0x08u;
    return static_cast<uint8_t>(level | (rice ? rice_bit : 0u));
}

void build_width_rle(const std::vector<uint8_t> & level_of,
                     const std::vector<uint8_t> & mode_of,
                     uint16_t version,
                     std::vector<uint8_t> & rle) {
    rle.clear();
    size_t i = 0;
    while (i < level_of.size()) {
        const uint8_t code = width_code(level_of[i], mode_of[i] == 1, version);
        size_t run = 1;
        while (i + run < level_of.size() && run < 255) {
            const uint8_t next = width_code(level_of[i + run], mode_of[i + run] == 1, version);
            if (next != code) break;
            ++run;
        }
        rle.push_back(code);
        rle.push_back(static_cast<uint8_t>(run));
        i += run;
    }
}

// v2 packed form: 5 bits per tile (level 0..15 | rice << 4), LSB-first.
void build_width_packed(const std::vector<uint8_t> & level_of,
                        const std::vector<uint8_t> & mode_of,
                        std::vector<uint8_t> & packed) {
    packed.clear();
    packed.reserve((level_of.size() * 5u + 7u) / 8u);
    uint64_t acc = 0;
    uint32_t nbits = 0;
    for (size_t i = 0; i < level_of.size(); ++i) {
        const uint8_t code = static_cast<uint8_t>(level_of[i] | (mode_of[i] == 1 ? 0x10u : 0u));
        acc |= static_cast<uint64_t>(code) << nbits;
        nbits += 5;
        while (nbits >= 8) {
            packed.push_back(static_cast<uint8_t>(acc & 0xFFu));
            acc >>= 8;
            nbits -= 8;
        }
    }
    if (nbits > 0) packed.push_back(static_cast<uint8_t>(acc & 0xFFu));
}

// --- exact raw lane ---------------------------------------------------------

KvMpStatus encode_raw(const float * data, size_t n, const Geometry & g,
                      std::vector<uint8_t> & wire, KvMpStats & stats) {
    const uint64_t payload_bytes = static_cast<uint64_t>(n) * 4ull;
    uint8_t hdr[kKvMpHeaderBytes] = {};
    std::memcpy(hdr, kMagic, 4);
    write_u16(hdr + 4, kKvMpWireVersion);
    hdr[6] = kFlagRaw;
    write_u16(hdr + 8, static_cast<uint16_t>(g.tile_size));
    write_u16(hdr + 10, static_cast<uint16_t>(kKvMpHeaderBytes));
    write_u32(hdr + 12, g.rows);
    write_u32(hdr + 16, g.row_width);
    write_u32(hdr + 20, 0);
    write_u64(hdr + 24, g.elements);
    write_u64(hdr + 32, payload_bytes);
    write_u64(hdr + 40, 0);
    write_u32(hdr + 56, 0);

    std::vector<uint8_t> payload;
    payload.reserve(static_cast<size_t>(payload_bytes));
    for (size_t i = 0; i < n; ++i) push_f32(payload, data[i]);

    write_u64(hdr + 48, compute_checksum(hdr, nullptr, 0, payload.data(), payload.size()));

    wire.clear();
    wire.reserve(kKvMpHeaderBytes + payload.size() + kKvMpShaBytes);
    wire.insert(wire.end(), hdr, hdr + kKvMpHeaderBytes);
    wire.insert(wire.end(), payload.begin(), payload.end());
    uint8_t digest[32];
    sha256(wire.data(), wire.size(), digest);
    wire.insert(wire.end(), digest, digest + 32);

    stats = KvMpStats{};
    stats.status = KvMpStatus::Ok;
    stats.elements = g.elements;
    stats.rows = g.rows;
    stats.row_width = g.row_width;
    stats.tiles = 0;
    stats.raw_bytes = static_cast<uint64_t>(n) * 4ull;
    stats.wire_bytes = wire.size();
    stats.meta_bytes = 0;
    stats.payload_bytes = payload.size();
    stats.error_metrics_valid = true;
    stats.rel_frobenius_error = 0.0;
    stats.mae = 0.0;
    stats.max_abs_error = 0.0;
    stats.memory_ratio = static_cast<double>(stats.wire_bytes) / static_cast<double>(stats.raw_bytes);
    stats.rotated = false;
    stats.raw_fallback = true;
    return KvMpStatus::Ok;
}

// --- mixed-precision encoder ------------------------------------------------

struct LevelCost {
    double sse = 0.0;
    uint32_t bytes = kInvalidBytes;
    float max_err = 0.0f;
};

struct Upgrade {
    double eff = 0.0;
    uint64_t tile = 0;
    uint8_t from = 0;
    uint8_t to = 0;
};

struct UpgradeLess {
    bool operator()(const Upgrade & a, const Upgrade & b) const {
        if (a.eff != b.eff) return a.eff < b.eff; // max-heap on efficiency
        if (a.tile != b.tile) return a.tile > b.tile; // smaller tile first
        return a.to > b.to;
    }
};

KvMpStatus encode_mixed(const float * data, size_t n, const KvMpConfig & cfg,
                        const Geometry & g,
                        std::vector<uint8_t> & wire, KvMpStats & stats) {
    std::vector<double> tile_energy(g.tiles, 0.0);
    double total_energy = 0.0;
    for (uint64_t t = 0; t < g.tiles; ++t) {
        uint64_t base = 0;
        uint32_t count = 0;
        tile_location(g, t, base, count);
        double e = 0.0;
        for (uint32_t i = 0; i < count; ++i) {
            const double v = static_cast<double>(data[base + i]);
            e += v * v;
        }
        tile_energy[t] = e;
        total_energy += e;
    }

    std::vector<float> scratch(g.tile_size);
    std::vector<int32_t> codes;
    codes.reserve(g.tile_size);

    std::vector<std::array<LevelCost, kMaxLevel + 1>> levels(g.tiles);
    for (uint64_t t = 0; t < g.tiles; ++t) {
        for (uint8_t L = 0; L <= kMaxLevel; ++L) {
            LevelCost & lc = levels[t][L];
            if (!level_allowed(cfg, L)) continue;
            LevelEval ev;
            eval_tile(data, g, t, L, cfg.rotate, cfg.allow_entropy, scratch, codes, ev);
            if (!ev.valid) continue;
            lc.sse = ev.sse;
            lc.bytes = ev.bytes;
            lc.max_err = static_cast<float>(ev.max_err);
        }
    }

    std::vector<uint8_t> level_of(g.tiles, 0);
    std::vector<uint8_t> min_level(g.tiles, 0);
    std::vector<double> cur_sse(g.tiles, 0.0);
    std::vector<uint32_t> cur_bytes(g.tiles, 0);

    for (uint64_t t = 0; t < g.tiles; ++t) {
        uint8_t L = 0;
        while (L <= kMaxLevel && levels[t][L].bytes == kInvalidBytes) ++L;
        if (L > kMaxLevel) return KvMpStatus::ErrorBudgetUnsatisfiable;

        const double sse_budget =
            cfg.max_tile_rel_error > 0.0
                ? cfg.max_tile_rel_error * cfg.max_tile_rel_error * tile_energy[t]
                : std::numeric_limits<double>::infinity();
        const double abs_budget = cfg.max_abs_error > 0.0
                ? cfg.max_abs_error
                : std::numeric_limits<double>::infinity();
        while ((levels[t][L].sse > sse_budget ||
                static_cast<double>(levels[t][L].max_err) > abs_budget) &&
               static_cast<uint32_t>(L) + 1u <= kMaxLevel) {
            uint8_t nxt = static_cast<uint8_t>(L + 1);
            while (nxt <= kMaxLevel && levels[t][nxt].bytes == kInvalidBytes) {
                ++nxt;
            }
            if (nxt > kMaxLevel) break;
            L = nxt;
        }
        if (levels[t][L].sse > sse_budget ||
            static_cast<double>(levels[t][L].max_err) > abs_budget) {
            return KvMpStatus::ErrorBudgetUnsatisfiable;
        }
        min_level[t] = L;
        level_of[t] = L;
        cur_sse[t] = levels[t][L].sse;
        cur_bytes[t] = levels[t][L].bytes;
    }

    const double global_budget = cfg.max_rel_error * cfg.max_rel_error * total_energy;
    double global_sse = 0.0;
    uint64_t payload_total = 0;
    for (uint64_t t = 0; t < g.tiles; ++t) {
        global_sse += cur_sse[t];
        payload_total += cur_bytes[t];
    }

    std::priority_queue<Upgrade, std::vector<Upgrade>, UpgradeLess> pq;
    auto push_next = [&](uint64_t t) {
        const uint8_t cur = level_of[t];
        double best_eff = -1.0;
        uint8_t best_to = cur;
        for (uint8_t j = static_cast<uint8_t>(cur + 1); j <= kMaxLevel; ++j) {
            if (levels[t][j].bytes == kInvalidBytes) continue;
            const double ds = cur_sse[t] - levels[t][j].sse;
            if (ds <= 0.0) continue;
            const int64_t db = static_cast<int64_t>(levels[t][j].bytes) -
                               static_cast<int64_t>(cur_bytes[t]);
            const double eff = db <= 0 ? std::numeric_limits<double>::infinity()
                                       : ds / static_cast<double>(db);
            if (eff > best_eff) { best_eff = eff; best_to = j; }
        }
        if (best_to != cur) pq.push(Upgrade{best_eff, t, cur, best_to});
    };
    for (uint64_t t = 0; t < g.tiles; ++t) push_next(t);

    const double tiny = global_budget * 1e-9 + 1e-30;
    while (global_sse > global_budget + tiny && !pq.empty()) {
        const Upgrade u = pq.top();
        pq.pop();
        if (level_of[u.tile] != u.from) continue;
        global_sse -= cur_sse[u.tile] - levels[u.tile][u.to].sse;
        const int64_t delta = static_cast<int64_t>(levels[u.tile][u.to].bytes) -
                              static_cast<int64_t>(cur_bytes[u.tile]);
        payload_total = delta >= 0 ? payload_total + static_cast<uint64_t>(delta)
                                   : payload_total - static_cast<uint64_t>(-delta);
        cur_sse[u.tile] = levels[u.tile][u.to].sse;
        cur_bytes[u.tile] = levels[u.tile][u.to].bytes;
        level_of[u.tile] = u.to;
        push_next(u.tile);
    }
    if (global_sse > global_budget + tiny) return KvMpStatus::ErrorBudgetUnsatisfiable;

    // Optional deterministic refinement: spend the remaining error slack on
    // byte-saving downgrades. Never applied for the default allocator (0), so
    // the legacy wire is untouched.
    if (cfg.allocator == 1) {
        const bool scale_elision_planned =
            cfg.wire_version >= kKvMpWireVersionExtended && cfg.compact_metadata;
        auto wire_cost = [&](uint64_t t, uint8_t L) -> int64_t {
            const uint32_t b = levels[t][L].bytes;
            if (b == kInvalidBytes) return -1;
            // v1 stores one fp16 scale per tile (raw included); v2 compact
            // stores scales only for non-raw tiles.
            const int64_t scale = (scale_elision_planned && L == 6) ? 0 : 2;
            return static_cast<int64_t>(b) + scale;
        };
        for (;;) {
            double best_score = -1.0;
            uint64_t best_tile = 0;
            uint8_t best_to = 0;
            int64_t best_saved = 0;
            double best_dsse = 0.0;
            bool found = false;
            for (uint64_t t = 0; t < g.tiles; ++t) {
                const uint8_t cur = level_of[t];
                const int64_t cur_cost = wire_cost(t, cur);
                for (uint8_t j = min_level[t]; j < cur; ++j) {
                    const int64_t cost = wire_cost(t, j);
                    if (cost < 0) continue;
                    const int64_t saved = cur_cost - cost;
                    if (saved <= 0) continue;
                    const double dsse = levels[t][j].sse - cur_sse[t];
                    if (dsse < 0.0) continue;
                    if (global_sse + dsse > global_budget * (1.0 + 1e-12) + tiny) continue;
                    const double score = dsse <= 0.0
                            ? std::numeric_limits<double>::infinity()
                            : static_cast<double>(saved) / dsse;
                    if (!found || score > best_score ||
                        (score == best_score && (saved > best_saved ||
                         (saved == best_saved && t < best_tile)))) {
                        found = true;
                        best_score = score;
                        best_tile = t;
                        best_to = j;
                        best_saved = saved;
                        best_dsse = dsse;
                    }
                }
            }
            if (!found) break;
            global_sse += best_dsse;
            payload_total -= static_cast<uint64_t>(levels[best_tile][level_of[best_tile]].bytes -
                                                   levels[best_tile][best_to].bytes);
            cur_sse[best_tile] = levels[best_tile][best_to].sse;
            cur_bytes[best_tile] = levels[best_tile][best_to].bytes;
            level_of[best_tile] = best_to;
        }
    }

    // Emit payload and collect scales / modes.
    std::vector<uint8_t> mode_of(g.tiles, 0);
    std::vector<uint16_t> scales(g.tiles, 0);
    std::vector<uint8_t> payload;
    payload.reserve(static_cast<size_t>(payload_total));
    for (uint64_t t = 0; t < g.tiles; ++t) {
        LevelEval ev;
        eval_tile(data, g, t, level_of[t], cfg.rotate, cfg.allow_entropy, scratch, codes, ev);
        if (!ev.valid) return KvMpStatus::ErrorBudgetUnsatisfiable;
        mode_of[t] = ev.mode;
        scales[t] = ev.scale_bits;
        append_tile(data, g, t, ev, codes, payload);
    }
    if (payload.size() != payload_total) return KvMpStatus::EncodeLimit;

    const bool v2 = cfg.wire_version >= kKvMpWireVersionExtended;
    std::vector<uint8_t> width_blob;
    build_width_rle(level_of, mode_of, cfg.wire_version, width_blob);
    bool packed_widths = false;
    if (v2 && cfg.compact_metadata) {
        std::vector<uint8_t> packed;
        build_width_packed(level_of, mode_of, packed);
        if (packed.size() < width_blob.size()) {
            width_blob.swap(packed);
            packed_widths = true;
        }
    }
    const bool scale_elision = v2 && cfg.compact_metadata;
    size_t scale_entries = g.tiles;
    if (scale_elision) {
        scale_entries = 0;
        for (uint64_t t = 0; t < g.tiles; ++t) scale_entries += level_of[t] == 6 ? 0u : 1u;
    }

    std::vector<uint8_t> meta;
    meta.reserve(4 + width_blob.size() + 2 * scale_entries);
    push_u32(meta, static_cast<uint32_t>(width_blob.size()));
    meta.insert(meta.end(), width_blob.begin(), width_blob.end());
    for (uint64_t t = 0; t < g.tiles; ++t) {
        if (scale_elision && level_of[t] == 6) continue;
        push_u16(meta, scales[t]);
    }

    const uint64_t wire_bytes = kKvMpHeaderBytes + meta.size() + payload.size() + kKvMpShaBytes;
    if (wire_bytes > cfg.max_wire_bytes) return KvMpStatus::EncodeLimit;

    uint8_t hdr[kKvMpHeaderBytes] = {};
    std::memcpy(hdr, kMagic, 4);
    write_u16(hdr + 4, cfg.wire_version);
    hdr[6] = static_cast<uint8_t>((cfg.rotate ? kFlagRotated : 0u) |
                                  (cfg.max_tile_rel_error > 0.0 || cfg.max_abs_error > 0.0
                                       ? kFlagTileBound : 0u));
    bool rice_used = false;
    for (uint64_t t = 0; t < g.tiles; ++t) rice_used = rice_used || mode_of[t] == 1;
    if (rice_used) hdr[6] |= kFlagRice;
    if (packed_widths) hdr[6] |= kFlagPackedWidths;
    if (scale_elision) hdr[6] |= kFlagScaleElision;
    write_u16(hdr + 8, static_cast<uint16_t>(g.tile_size));
    write_u16(hdr + 10, static_cast<uint16_t>(kKvMpHeaderBytes));
    write_u32(hdr + 12, g.rows);
    write_u32(hdr + 16, g.row_width);
    write_u32(hdr + 20, g.tiles_per_row);
    write_u64(hdr + 24, g.elements);
    write_u64(hdr + 32, payload.size());
    write_u64(hdr + 40, meta.size());
    write_u32(hdr + 56, static_cast<uint32_t>(g.tiles));
    write_u64(hdr + 48, compute_checksum(hdr, meta.data(), meta.size(),
                                        payload.data(), payload.size()));

    wire.clear();
    wire.reserve(static_cast<size_t>(wire_bytes));
    wire.insert(wire.end(), hdr, hdr + kKvMpHeaderBytes);
    wire.insert(wire.end(), meta.begin(), meta.end());
    wire.insert(wire.end(), payload.begin(), payload.end());
    uint8_t digest[32];
    sha256(wire.data(), wire.size(), digest);
    wire.insert(wire.end(), digest, digest + 32);

    // Exact decode-domain statistics via one reconstruction pass.
    double sum_sse = 0.0;
    double sum_abs = 0.0;
    double max_abs = 0.0;
    uint32_t width_counts[kKvMpWidthLevels] = { 0, 0, 0, 0, 0, 0, 0 };
    uint32_t w10_tiles = 0;
    uint32_t w12_tiles = 0;
    uint32_t w16_tiles = 0;
    uint32_t rice_tiles = 0;
    uint32_t raw_tiles = 0;
    for (uint64_t t = 0; t < g.tiles; ++t) {
        LevelEval ev;
        eval_tile(data, g, t, level_of[t], cfg.rotate, cfg.allow_entropy, scratch, codes, ev);
        if (level_of[t] < kKvMpWidthLevels) {
            ++width_counts[level_of[t]];
        } else if (level_of[t] == kLevelW10) {
            ++w10_tiles;
        } else if (level_of[t] == kLevelW12) {
            ++w12_tiles;
        } else {
            ++w16_tiles;
        }
        if (ev.mode == 1) ++rice_tiles;
        if (ev.mode == 2) ++raw_tiles;
        if (ev.mode == 2) continue;
        uint64_t base = 0;
        uint32_t count = 0;
        tile_location(g, t, base, count);
        const double sq = static_cast<double>(f16_to_f32(ev.scale_bits));
        const bool full = (count == g.tile_size);
        if (full && cfg.rotate) {
            for (uint32_t i = 0; i < count; ++i) {
                scratch[i] = static_cast<float>(static_cast<double>(codes[i]) * sq);
            }
            fwht_orthonormal(scratch.data(), g.tile_size);
            for (uint32_t i = 0; i < count; ++i) {
                const double e = static_cast<double>(data[base + i]) -
                                 static_cast<double>(scratch[i]);
                sum_sse += e * e;
                sum_abs += std::fabs(e);
                max_abs = std::max(max_abs, std::fabs(e));
            }
        } else {
            for (uint32_t i = 0; i < count; ++i) {
                const double rec = static_cast<double>(codes[i]) * sq;
                const double e = static_cast<double>(data[base + i]) - rec;
                sum_sse += e * e;
                sum_abs += std::fabs(e);
                max_abs = std::max(max_abs, std::fabs(e));
            }
        }
    }

    stats = KvMpStats{};
    stats.status = KvMpStatus::Ok;
    stats.elements = g.elements;
    stats.rows = g.rows;
    stats.row_width = g.row_width;
    stats.tiles = g.tiles;
    stats.raw_bytes = static_cast<uint64_t>(n) * 4ull;
    stats.wire_bytes = wire.size();
    stats.meta_bytes = meta.size();
    stats.payload_bytes = payload.size();
    stats.error_metrics_valid = true;
    stats.rel_frobenius_error =
        total_energy > 0.0 ? std::sqrt(sum_sse / total_energy) : (sum_sse > 0.0 ? 1.0 : 0.0);
    stats.mae = static_cast<double>(n) > 0.0 ? sum_abs / static_cast<double>(n) : 0.0;
    stats.max_abs_error = max_abs;
    stats.memory_ratio = static_cast<double>(stats.wire_bytes) / static_cast<double>(stats.raw_bytes);
    for (uint32_t i = 0; i < kKvMpWidthLevels; ++i) stats.width_counts[i] = width_counts[i];
    stats.rice_tiles = rice_tiles;
    stats.raw_tiles = raw_tiles;
    stats.rotated = cfg.rotate;
    stats.raw_fallback = false;
    stats.wire_version = cfg.wire_version;
    stats.w10_tiles = w10_tiles;
    stats.w12_tiles = w12_tiles;
    stats.w16_tiles = w16_tiles;
    stats.width_meta_bytes = static_cast<uint32_t>(width_blob.size());
    stats.scale_bytes = static_cast<uint32_t>(2 * scale_entries);
    stats.packed_widths = packed_widths;
    stats.scale_elision = scale_elision;
    return KvMpStatus::Ok;
}

} // namespace

// =============================================================================
// Public API
// =============================================================================

const char * kv_mp_status_reason(KvMpStatus status) noexcept {
    switch (status) {
        case KvMpStatus::Ok:                      return "OK";
        case KvMpStatus::InvalidArgument:         return "NODATA:invalid-argument";
        case KvMpStatus::InvalidConfig:           return "NODATA:invalid-config";
        case KvMpStatus::EmptyInput:              return "NODATA:empty-input";
        case KvMpStatus::NonFiniteInput:          return "NODATA:non-finite-input";
        case KvMpStatus::ShapeMismatch:           return "NODATA:shape-mismatch";
        case KvMpStatus::ErrorBudgetUnsatisfiable:return "NODATA:error-budget-unsatisfiable";
        case KvMpStatus::EncodeLimit:             return "NODATA:encode-limit";
        case KvMpStatus::TruncatedWire:           return "RED:truncated-wire";
        case KvMpStatus::BadMagic:                return "RED:bad-magic";
        case KvMpStatus::UnsupportedVersion:      return "RED:unsupported-version";
        case KvMpStatus::MalformedHeader:         return "RED:malformed-header";
        case KvMpStatus::ChecksumMismatch:        return "RED:checksum-mismatch";
        case KvMpStatus::ShaMismatch:             return "RED:sha-mismatch";
        case KvMpStatus::MalformedPayload:        return "RED:malformed-payload";
        case KvMpStatus::NonCanonical:            return "RED:non-canonical";
        case KvMpStatus::ExpandedBomb:            return "RED:expanded-bomb";
        case KvMpStatus::GuardViolation:          return "RED:guard-violation";
        case KvMpStatus::TrailingBytes:           return "RED:trailing-bytes";
        case KvMpStatus::DecodeOverflow:          return "RED:decode-overflow";
        case KvMpStatus::DecodeRange:             return "RED:decode-range";
    }
    return "RED:unknown-status";
}

uint8_t kv_mp_width_bits(KvMpWidth width) noexcept {
    switch (width) {
        case KvMpWidth::W2:    return 2;
        case KvMpWidth::W3:    return 3;
        case KvMpWidth::W4:    return 4;
        case KvMpWidth::W5:    return 5;
        case KvMpWidth::W6:    return 6;
        case KvMpWidth::W8:    return 8;
        case KvMpWidth::Raw32: return 32;
        case KvMpWidth::W10:   return 10;
        case KvMpWidth::W12:   return 12;
        case KvMpWidth::W16:   return 16;
    }
    return 0;
}

const char * kv_mp_width_name(KvMpWidth width) noexcept {
    switch (width) {
        case KvMpWidth::W2:    return "w2";
        case KvMpWidth::W3:    return "w3";
        case KvMpWidth::W4:    return "w4";
        case KvMpWidth::W5:    return "w5";
        case KvMpWidth::W6:    return "w6";
        case KvMpWidth::W8:    return "w8";
        case KvMpWidth::Raw32: return "raw32";
        case KvMpWidth::W10:   return "w10";
        case KvMpWidth::W12:   return "w12";
        case KvMpWidth::W16:   return "w16";
    }
    return "unknown";
}

bool kv_mp_config_valid(const KvMpConfig & cfg, std::string * reason) {
    auto fail = [&](const char * r) {
        if (reason != nullptr) *reason = std::string("NODATA:") + r;
        return false;
    };
    if (!is_pow2(cfg.tile_size) || cfg.tile_size < kKvMpMinTileSize ||
        cfg.tile_size > kKvMpMaxTileSize) {
        return fail("tile-size");
    }
    if (!(cfg.max_rel_error >= 0.0) || !(cfg.max_rel_error <= 1.0)) return fail("max-rel-error");
    if (!(cfg.max_tile_rel_error >= 0.0) || !(cfg.max_tile_rel_error <= 1.0)) {
        return fail("max-tile-rel-error");
    }
    if (!(cfg.max_abs_error >= 0.0) || !std::isfinite(cfg.max_abs_error)) {
        return fail("max-abs-error");
    }
    if (cfg.max_elements == 0 || cfg.max_elements > kKvMpHardMaxElements) {
        return fail("max-elements");
    }
    if (cfg.max_wire_bytes == 0 || cfg.max_wire_bytes > kKvMpHardMaxWireBytes) {
        return fail("max-wire-bytes");
    }
    if (cfg.wire_version != kKvMpWireVersion &&
        cfg.wire_version != kKvMpWireVersionExtended) {
        return fail("wire-version");
    }
    if (cfg.wire_version == kKvMpWireVersion &&
        (cfg.compact_metadata || cfg.allow_w10 || cfg.allow_w12 || cfg.allow_w16)) {
        return fail("v2-feature-needs-wire-v2");
    }
    if (cfg.allocator > 1) return fail("allocator");
    bool any = false;
    for (uint32_t i = 0; i < kKvMpWidthLevels; ++i) {
        any = any || (cfg.allow_bits[i] && (i != 6 || cfg.allow_raw_tiles));
    }
    any = any || (cfg.wire_version == kKvMpWireVersionExtended &&
                  (cfg.allow_w10 || cfg.allow_w12 || cfg.allow_w16));
    if (!any) return fail("no-width-levels");
    if (reason != nullptr) *reason = "OK";
    return true;
}

size_t kv_mp_tile_count(size_t elements, uint32_t row_width, uint32_t tile_size,
                        size_t * tiles_per_row) {
    Geometry g;
    if (make_geometry(elements, row_width, tile_size, kKvMpHardMaxElements,
                      kKvMpHardMaxTiles, g) != KvMpStatus::Ok) {
        if (tiles_per_row != nullptr) *tiles_per_row = 0;
        return 0;
    }
    if (tiles_per_row != nullptr) *tiles_per_row = g.tiles_per_row;
    return static_cast<size_t>(g.tiles);
}

KvMpStatus kv_mp_encode(const float * data, size_t n, const KvMpConfig & cfg,
                        std::vector<uint8_t> & wire, KvMpStats * stats) {
    wire.clear();
    if (stats != nullptr) *stats = KvMpStats{};
    auto fail = [&](KvMpStatus s) {
        if (stats != nullptr) stats->status = s;
        return s;
    };

    std::string reason;
    if (!kv_mp_config_valid(cfg, &reason)) return fail(KvMpStatus::InvalidConfig);
    if (n == 0) return fail(KvMpStatus::EmptyInput);
    if (data == nullptr) return fail(KvMpStatus::InvalidArgument);

    Geometry g;
    const KvMpStatus gs = make_geometry(n, cfg.row_width, cfg.tile_size,
                                        cfg.max_elements, kKvMpHardMaxTiles, g);
    if (gs != KvMpStatus::Ok) return fail(gs);

    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(data[i])) return fail(KvMpStatus::NonFiniteInput);
    }

    KvMpStats mixed_stats;
    std::vector<uint8_t> mixed_wire;
    const KvMpStatus ms = encode_mixed(data, n, cfg, g, mixed_wire, mixed_stats);

    KvMpStats raw_stats;
    std::vector<uint8_t> raw_wire;
    const KvMpStatus rs = encode_raw(data, n, g, raw_wire, raw_stats);

    if (ms == KvMpStatus::Ok) {
        if (cfg.allow_raw_fallback && rs == KvMpStatus::Ok &&
            raw_wire.size() <= mixed_wire.size()) {
            wire = std::move(raw_wire);
            if (stats != nullptr) *stats = raw_stats;
            return KvMpStatus::Ok;
        }
        // Enforce the max-abs bound on the true decode-domain error.
        if (cfg.max_abs_error > 0.0 && mixed_stats.max_abs_error > cfg.max_abs_error * (1.0 + 1e-9)) {
            if (cfg.allow_raw_fallback && rs == KvMpStatus::Ok) {
                wire = std::move(raw_wire);
                if (stats != nullptr) *stats = raw_stats;
                return KvMpStatus::Ok;
            }
            return fail(KvMpStatus::ErrorBudgetUnsatisfiable);
        }
        if (cfg.max_rel_error >= 0.0 && mixed_stats.rel_frobenius_error > cfg.max_rel_error * (1.0 + 1e-9)) {
            if (cfg.allow_raw_fallback && rs == KvMpStatus::Ok) {
                wire = std::move(raw_wire);
                if (stats != nullptr) *stats = raw_stats;
                return KvMpStatus::Ok;
            }
            return fail(KvMpStatus::ErrorBudgetUnsatisfiable);
        }
        if (mixed_wire.size() > cfg.max_wire_bytes) return fail(KvMpStatus::EncodeLimit);
        wire = std::move(mixed_wire);
        if (stats != nullptr) *stats = mixed_stats;
        return KvMpStatus::Ok;
    }

    if (cfg.allow_raw_fallback && rs == KvMpStatus::Ok && raw_wire.size() <= cfg.max_wire_bytes) {
        wire = std::move(raw_wire);
        if (stats != nullptr) *stats = raw_stats;
        return KvMpStatus::Ok;
    }
    return fail(ms);
}

KvMpStatus kv_mp_decode(const uint8_t * wire, size_t wire_len,
                        std::vector<float> & out,
                        KvMpStats * stats) {
    out.clear();
    if (stats != nullptr) *stats = KvMpStats{};
    auto fail = [&](KvMpStatus s) {
        out.clear();
        if (stats != nullptr) stats->status = s;
        return s;
    };

    if (wire == nullptr) return fail(KvMpStatus::InvalidArgument);
    if (wire_len < kKvMpHeaderBytes + kKvMpShaBytes) return fail(KvMpStatus::TruncatedWire);
    if (wire_len > kKvMpHardMaxWireBytes) return fail(KvMpStatus::GuardViolation);

    const uint8_t * hdr = wire;
    if (std::memcmp(hdr, kMagic, 4) != 0) return fail(KvMpStatus::BadMagic);
    const uint16_t version = read_u16(hdr + 4);
    if (version != kKvMpWireVersion && version != kKvMpWireVersionExtended) {
        return fail(KvMpStatus::UnsupportedVersion);
    }
    const bool v2 = version >= kKvMpWireVersionExtended;
    const uint8_t flags = hdr[6];
    if ((flags & ~(v2 ? kKnownFlagsV2 : kKnownFlags)) != 0) return fail(KvMpStatus::MalformedHeader);
    if (hdr[7] != 0) return fail(KvMpStatus::MalformedHeader);
    const uint16_t tile_size = read_u16(hdr + 8);
    const uint16_t header_bytes = read_u16(hdr + 10);
    if (header_bytes != kKvMpHeaderBytes) return fail(KvMpStatus::MalformedHeader);
    const uint32_t rows = read_u32(hdr + 12);
    const uint32_t row_width = read_u32(hdr + 16);
    const uint32_t tiles_per_row = read_u32(hdr + 20);
    const uint64_t elements = read_u64(hdr + 24);
    const uint64_t payload_bytes = read_u64(hdr + 32);
    const uint64_t meta_bytes = read_u64(hdr + 40);
    const uint64_t stored_checksum = read_u64(hdr + 48);
    const uint32_t tiles32 = read_u32(hdr + 56);
    if (read_u32(hdr + 60) != 0) return fail(KvMpStatus::MalformedHeader);

    if (elements == 0) return fail(KvMpStatus::MalformedHeader);
    if (elements > kKvMpHardMaxElements) return fail(KvMpStatus::ExpandedBomb);
    if (rows == 0 || row_width == 0) return fail(KvMpStatus::ShapeMismatch);
    if (static_cast<uint64_t>(rows) * static_cast<uint64_t>(row_width) != elements) {
        return fail(KvMpStatus::ShapeMismatch);
    }

    const uint64_t body = static_cast<uint64_t>(kKvMpHeaderBytes) + meta_bytes + payload_bytes;
    if (body > kKvMpHardMaxWireBytes) return fail(KvMpStatus::ExpandedBomb);
    const uint64_t need = body + kKvMpShaBytes;
    if (static_cast<uint64_t>(wire_len) < need) return fail(KvMpStatus::TruncatedWire);
    if (static_cast<uint64_t>(wire_len) > need) return fail(KvMpStatus::TrailingBytes);

    const uint8_t * meta = wire + kKvMpHeaderBytes;
    const uint8_t * payload = meta + meta_bytes;
    const uint64_t checksum = compute_checksum(hdr, meta, static_cast<size_t>(meta_bytes),
                                               payload, static_cast<size_t>(payload_bytes));
    if (checksum != stored_checksum) return fail(KvMpStatus::ChecksumMismatch);

    uint8_t digest[32];
    sha256(wire, static_cast<size_t>(need) - kKvMpShaBytes, digest);
    if (std::memcmp(digest, wire + need - kKvMpShaBytes, kKvMpShaBytes) != 0) {
        return fail(KvMpStatus::ShaMismatch);
    }

    KvMpStats st;
    st.elements = elements;
    st.rows = rows;
    st.row_width = row_width;
    st.raw_bytes = elements * 4ull;
    st.wire_bytes = wire_len;
    st.meta_bytes = meta_bytes;
    st.payload_bytes = payload_bytes;

    if ((flags & kFlagRaw) != 0) {
        // The exact raw lane is a v1 construct and is emitted as v1 even when
        // a v2 mixed wire was requested; a v2 raw lane is non-canonical.
        if (v2) return fail(KvMpStatus::NonCanonical);
        if ((flags & ~(kFlagRaw)) != 0) return fail(KvMpStatus::NonCanonical);
        if (tiles_per_row != 0 || tiles32 != 0 || meta_bytes != 0) {
            return fail(KvMpStatus::NonCanonical);
        }
        if (payload_bytes != elements * 4ull) return fail(KvMpStatus::MalformedHeader);
        out.resize(static_cast<size_t>(elements));
        for (uint64_t i = 0; i < elements; ++i) {
            uint32_t bits = read_u32(payload + 4 * i);
            float f = 0.0f;
            std::memcpy(&f, &bits, sizeof(f));
            if (!std::isfinite(f)) return fail(KvMpStatus::DecodeRange);
            out[i] = f;
        }
        st.tiles = 0;
        st.error_metrics_valid = true; // exact lane
        st.rel_frobenius_error = 0.0;
        st.mae = 0.0;
        st.max_abs_error = 0.0;
        st.memory_ratio = static_cast<double>(st.wire_bytes) / static_cast<double>(st.raw_bytes);
        st.raw_fallback = true;
        if (stats != nullptr) *stats = st;
        return KvMpStatus::Ok;
    }

    if (!is_pow2(tile_size) || tile_size < kKvMpMinTileSize || tile_size > kKvMpMaxTileSize) {
        return fail(KvMpStatus::MalformedHeader);
    }
    const uint64_t tpr_expect =
        (static_cast<uint64_t>(row_width) + tile_size - 1) / tile_size;
    if (tiles_per_row != tpr_expect) return fail(KvMpStatus::MalformedHeader);
    if (rows > kKvMpHardMaxTiles / tpr_expect) return fail(KvMpStatus::ExpandedBomb);
    const uint64_t tiles = static_cast<uint64_t>(rows) * tpr_expect;
    if (tiles != tiles32) return fail(KvMpStatus::MalformedHeader);
    if (tiles > kKvMpHardMaxTiles) return fail(KvMpStatus::ExpandedBomb);
    const bool packed_widths = v2 && (flags & kFlagPackedWidths) != 0;
    const bool scale_elision = v2 && (flags & kFlagScaleElision) != 0;

    std::vector<uint8_t> level_of(static_cast<size_t>(tiles), 0);
    std::vector<uint8_t> rice_of(static_cast<size_t>(tiles), 0);
    uint64_t widths_bytes = 0;
    {
        if (meta_bytes < 4) return fail(KvMpStatus::MalformedHeader);
        widths_bytes = read_u32(meta);
        if (widths_bytes > meta_bytes - 4ull) return fail(KvMpStatus::MalformedHeader);
        const uint8_t * wb = meta + 4;
        if (!v2) {
            if (meta_bytes != 4ull + widths_bytes + 2ull * tiles) {
                return fail(KvMpStatus::MalformedHeader);
            }
            if (widths_bytes > 2ull * tiles) return fail(KvMpStatus::MalformedHeader);
            const uint64_t min_runs = (tiles + 254ull) / 255ull;
            if (widths_bytes < 2ull * min_runs) return fail(KvMpStatus::MalformedHeader);
            if (widths_bytes % 2ull != 0) return fail(KvMpStatus::MalformedHeader);
            uint64_t filled = 0;
            for (size_t p = 0; p < widths_bytes; p += 2) {
                const uint8_t code = wb[p];
                const uint8_t run = wb[p + 1];
                if (run == 0) return fail(KvMpStatus::NonCanonical);
                if ((code & 0xF0u) != 0) return fail(KvMpStatus::NonCanonical);
                const uint8_t level = code & 7u;
                const bool rice = (code & 8u) != 0;
                if (level >= kKvMpWidthLevels) return fail(KvMpStatus::NonCanonical);
                if (level == 6 && rice) return fail(KvMpStatus::NonCanonical);
                if (filled + run > tiles) return fail(KvMpStatus::MalformedHeader);
                for (uint8_t i = 0; i < run; ++i) {
                    level_of[filled] = level;
                    rice_of[filled] = rice ? 1u : 0u;
                    ++filled;
                }
            }
            if (filled != tiles) return fail(KvMpStatus::MalformedHeader);
        } else if (!packed_widths) {
            if (widths_bytes % 2ull != 0) return fail(KvMpStatus::MalformedHeader);
            const uint64_t min_runs = (tiles + 254ull) / 255ull;
            if (widths_bytes < 2ull * min_runs) return fail(KvMpStatus::MalformedHeader);
            uint64_t filled = 0;
            uint8_t prev_code = 0xFFu;
            uint8_t prev_run = 0;
            for (size_t p = 0; p < widths_bytes; p += 2) {
                const uint8_t code = wb[p];
                const uint8_t run = wb[p + 1];
                if (run == 0) return fail(KvMpStatus::NonCanonical);
                if ((code & 0xE0u) != 0) return fail(KvMpStatus::NonCanonical);
                const uint8_t level = code & 0x0Fu;
                const bool rice = (code & 0x10u) != 0;
                if (level > kMaxLevel) return fail(KvMpStatus::NonCanonical);
                if (level == 6 && rice) return fail(KvMpStatus::NonCanonical);
                if (code == prev_code && prev_run != 255) return fail(KvMpStatus::NonCanonical);
                if (filled + run > tiles) return fail(KvMpStatus::MalformedHeader);
                for (uint8_t i = 0; i < run; ++i) {
                    level_of[filled] = level;
                    rice_of[filled] = rice ? 1u : 0u;
                    ++filled;
                }
                prev_code = code;
                prev_run = run;
            }
            if (filled != tiles) return fail(KvMpStatus::MalformedHeader);
        } else {
            const uint64_t expect = (static_cast<uint64_t>(tiles) * 5ull + 7ull) / 8ull;
            if (widths_bytes != expect) return fail(KvMpStatus::MalformedHeader);
            uint64_t bitpos = 0;
            for (uint64_t t = 0; t < tiles; ++t) {
                uint32_t code = 0;
                for (uint32_t b = 0; b < 5; ++b, ++bitpos) {
                    code |= static_cast<uint32_t>((wb[bitpos >> 3] >> (bitpos & 7u)) & 1u) << b;
                }
                const uint8_t level = code & 0x0Fu;
                const bool rice = (code & 0x10u) != 0;
                if (level > kMaxLevel) return fail(KvMpStatus::NonCanonical);
                if (level == 6 && rice) return fail(KvMpStatus::NonCanonical);
                level_of[t] = level;
                rice_of[t] = rice ? 1u : 0u;
            }
            for (; bitpos < widths_bytes * 8ull; ++bitpos) {
                if (((wb[bitpos >> 3] >> (bitpos & 7u)) & 1u) != 0) {
                    return fail(KvMpStatus::NonCanonical);
                }
            }
            // The encoder only picks the packed form when strictly smaller
            // than the canonical RLE form of the same codes.
            uint64_t rle_len = 0;
            for (uint64_t t = 0; t < tiles;) {
                uint64_t run = 1;
                const uint8_t code = static_cast<uint8_t>(level_of[t] | (rice_of[t] ? 0x10u : 0u));
                while (t + run < tiles && run < 255) {
                    const uint8_t next =
                        static_cast<uint8_t>(level_of[t + run] | (rice_of[t + run] ? 0x10u : 0u));
                    if (next != code) break;
                    ++run;
                }
                rle_len += 2;
                t += run;
            }
            if (!(widths_bytes < rle_len)) return fail(KvMpStatus::NonCanonical);
        }
    }

    uint64_t raw_count = 0;
    for (uint64_t t = 0; t < tiles; ++t) raw_count += level_of[t] == 6 ? 1u : 0u;
    const uint64_t scale_entries = scale_elision ? tiles - raw_count : tiles;
    if (meta_bytes != 4ull + widths_bytes + 2ull * scale_entries) {
        return fail(KvMpStatus::MalformedHeader);
    }

    const uint8_t * scales = meta + 4 + widths_bytes;
    std::vector<uint16_t> scale_bits(static_cast<size_t>(tiles), 0);
    uint64_t scale_index = 0;
    for (uint64_t t = 0; t < tiles; ++t) {
        uint16_t s = 0;
        if (!(scale_elision && level_of[t] == 6)) {
            s = read_u16(scales + 2 * scale_index);
            ++scale_index;
        }
        if ((s & 0x8000u) != 0) return fail(KvMpStatus::NonCanonical);
        if (((s >> 10) & 0x1Fu) == 31u) return fail(KvMpStatus::MalformedPayload);
        if (level_of[t] == 6 && s != 0) return fail(KvMpStatus::NonCanonical);
        scale_bits[t] = s;
    }

    out.resize(static_cast<size_t>(elements));
    std::vector<float> scratch(tile_size);
    size_t off = 0;
    uint32_t width_counts[kKvMpWidthLevels] = { 0, 0, 0, 0, 0, 0, 0 };
    uint32_t w10_tiles = 0;
    uint32_t w12_tiles = 0;
    uint32_t w16_tiles = 0;
    uint32_t rice_tiles = 0;
    uint32_t raw_tiles = 0;
    const bool rotated = (flags & kFlagRotated) != 0;

    for (uint64_t t = 0; t < tiles; ++t) {
        uint64_t base = 0;
        uint32_t count = 0;
        tile_location(Geometry{ rows, row_width, tile_size,
                                static_cast<uint32_t>(tpr_expect), elements, tiles },
                      t, base, count);
        const uint8_t level = level_of[t];
        if (level < kKvMpWidthLevels) {
            ++width_counts[level];
        } else if (level == kLevelW10) {
            ++w10_tiles;
        } else if (level == kLevelW12) {
            ++w12_tiles;
        } else {
            ++w16_tiles;
        }
        const uint16_t sb = scale_bits[t];

        if (level == 6) {
            ++raw_tiles;
            if (payload_bytes - off < static_cast<uint64_t>(count) * 4ull) {
                return fail(KvMpStatus::TruncatedWire);
            }
            for (uint32_t i = 0; i < count; ++i) {
                uint32_t bits = read_u32(payload + off + 4ull * i);
                float f = 0.0f;
                std::memcpy(&f, &bits, sizeof(f));
                if (!std::isfinite(f)) return fail(KvMpStatus::DecodeRange);
                out[base + i] = f;
            }
            off += static_cast<size_t>(count) * 4u;
            continue;
        }

        const uint8_t bits = kBitsByLevel[level];
        const int32_t qmax = (static_cast<int32_t>(1) << (bits - 1)) - 1;
        const float scale = f16_to_f32(sb);
        if (!(scale >= 0.0f) || !std::isfinite(scale)) return fail(KvMpStatus::MalformedPayload);

        std::vector<int32_t> codes(count);
        if (rice_of[t] == 0) {
            const size_t need_b = (static_cast<size_t>(count) * bits + 7u) / 8u;
            if (payload_bytes - off < need_b) return fail(KvMpStatus::TruncatedWire);
            BitReader br(payload + off, need_b);
            for (uint32_t i = 0; i < count; ++i) {
                uint32_t u = 0;
                if (!br.get(u, bits)) return fail(KvMpStatus::TruncatedWire);
                const int32_t c = sign_extend(u, bits);
                if (c < -qmax || c > qmax) return fail(KvMpStatus::DecodeRange);
                codes[i] = c;
            }
            if (!br.padding_zero()) return fail(KvMpStatus::NonCanonical);
            off += need_b;
        } else {
            ++rice_tiles;
            if (payload_bytes - off < 1) return fail(KvMpStatus::TruncatedWire);
            const uint8_t k = payload[off++];
            if (k > bits) return fail(KvMpStatus::NonCanonical);
            BitReader br(payload + off, static_cast<size_t>(payload_bytes - off));
            const uint32_t max_q = 1u << bits;
            for (uint32_t i = 0; i < count; ++i) {
                uint32_t q = 0;
                for (;;) {
                    uint32_t b = 0;
                    if (!br.get_bit(b)) return fail(KvMpStatus::TruncatedWire);
                    if (b == 0) break;
                    if (++q > max_q) return fail(KvMpStatus::ExpandedBomb);
                }
                uint32_t rem = 0;
                if (k > 0 && !br.get(rem, k)) return fail(KvMpStatus::TruncatedWire);
                const uint32_t zz = (q << k) | rem;
                const int32_t c = (zz & 1u) != 0
                        ? -static_cast<int32_t>((zz + 1u) >> 1)
                        : static_cast<int32_t>(zz >> 1);
                if (c < -qmax || c > qmax) return fail(KvMpStatus::DecodeRange);
                codes[i] = c;
            }
            if (!br.padding_zero()) return fail(KvMpStatus::NonCanonical);
            off += br.consumed_bytes();
        }
        if (scale == 0.0f) {
            for (uint32_t i = 0; i < count; ++i) {
                if (codes[i] != 0) return fail(KvMpStatus::MalformedPayload);
            }
        }

        const bool full = (count == tile_size);
        if (full && rotated) {
            for (uint32_t i = 0; i < count; ++i) scratch[i] = static_cast<float>(codes[i]) * scale;
            fwht_orthonormal(scratch.data(), tile_size);
            for (uint32_t i = 0; i < count; ++i) {
                if (!std::isfinite(scratch[i])) return fail(KvMpStatus::DecodeOverflow);
                out[base + i] = scratch[i];
            }
        } else {
            for (uint32_t i = 0; i < count; ++i) {
                const float v = static_cast<float>(codes[i]) * scale;
                if (!std::isfinite(v)) return fail(KvMpStatus::DecodeOverflow);
                out[base + i] = v;
            }
        }
    }

    if (off != payload_bytes) return fail(KvMpStatus::TrailingBytes);

    for (uint32_t i = 0; i < kKvMpWidthLevels; ++i) st.width_counts[i] = width_counts[i];
    st.tiles = tiles;
    st.rice_tiles = rice_tiles;
    st.raw_tiles = raw_tiles;
    st.rotated = rotated;
    st.raw_fallback = false;
    st.memory_ratio = static_cast<double>(st.wire_bytes) / static_cast<double>(st.raw_bytes);
    st.wire_version = version;
    st.w10_tiles = w10_tiles;
    st.w12_tiles = w12_tiles;
    st.w16_tiles = w16_tiles;
    st.width_meta_bytes = static_cast<uint32_t>(widths_bytes);
    st.scale_bytes = static_cast<uint32_t>(2 * scale_entries);
    st.packed_widths = packed_widths;
    st.scale_elision = scale_elision;
    if (stats != nullptr) *stats = st;
    return KvMpStatus::Ok;
}

uint64_t kv_mp_fnv1a64(const uint8_t * data, size_t len) {
    return fnv_update(kFnvOffset, data, len);
}

std::string kv_mp_sha256_hex(const void * data, size_t len) {
    uint8_t digest[32];
    sha256(static_cast<const uint8_t *>(data), len, digest);
    return to_hex(digest, sizeof(digest));
}

KvMpReceipt kv_mp_receipt(const std::vector<uint8_t> & wire, const KvMpStats & stats) {
    KvMpReceipt r;
    if (stats.wire_version != 0) r.version = stats.wire_version;
    r.elements = stats.elements;
    r.rows = stats.rows;
    r.row_width = stats.row_width;
    r.tiles = stats.tiles;
    r.raw_bytes = stats.raw_bytes;
    r.wire_bytes = stats.wire_bytes;
    r.meta_bytes = stats.meta_bytes;
    r.payload_bytes = stats.payload_bytes;
    for (uint32_t i = 0; i < kKvMpWidthLevels; ++i) r.width_counts[i] = stats.width_counts[i];
    r.rice_tiles = stats.rice_tiles;
    r.raw_tiles = stats.raw_tiles;
    r.rotated = stats.rotated;
    r.raw_fallback = stats.raw_fallback;
    r.error_metrics_valid = stats.error_metrics_valid;
    r.rel_frobenius_error = stats.rel_frobenius_error;
    r.w10_tiles = stats.w10_tiles;
    r.w12_tiles = stats.w12_tiles;
    r.w16_tiles = stats.w16_tiles;
    r.sha256 = kv_mp_sha256_hex(wire.data(), wire.size());
    r.canonical = kv_mp_receipt_canonical(r);
    r.receipt_sha256 = kv_mp_sha256_hex(r.canonical.data(), r.canonical.size());
    return r;
}

std::string kv_mp_receipt_canonical(const KvMpReceipt & receipt) {
    char buf[512];
    std::snprintf(buf, sizeof(buf),
                  "kvmp v%u elements=%llu rows=%llu row_width=%llu tiles=%llu "
                  "raw=%llu wire=%llu meta=%llu payload=%llu "
                  "w2=%u w3=%u w4=%u w5=%u w6=%u w8=%u raw_tiles=%u rice=%u "
                  "rot=%d rawlane=%d err=%s%.9g sha=%s",
                  static_cast<unsigned>(receipt.version),
                  static_cast<unsigned long long>(receipt.elements),
                  static_cast<unsigned long long>(receipt.rows),
                  static_cast<unsigned long long>(receipt.row_width),
                  static_cast<unsigned long long>(receipt.tiles),
                  static_cast<unsigned long long>(receipt.raw_bytes),
                  static_cast<unsigned long long>(receipt.wire_bytes),
                  static_cast<unsigned long long>(receipt.meta_bytes),
                  static_cast<unsigned long long>(receipt.payload_bytes),
                  receipt.width_counts[0], receipt.width_counts[1],
                  receipt.width_counts[2], receipt.width_counts[3],
                  receipt.width_counts[4], receipt.width_counts[5],
                  receipt.raw_tiles, receipt.rice_tiles,
                  receipt.rotated ? 1 : 0, receipt.raw_fallback ? 1 : 0,
                  receipt.error_metrics_valid ? "" : "NODATA:",
                  receipt.rel_frobenius_error,
                  receipt.sha256.c_str());
    std::string s(buf);
    // Locale-independent decimal point.
    for (char & c : s) {
        if (c == ',') c = '.';
    }
    // v2 receipts append the extended-rung counters; the v1 canonical string
    // is byte-identical to what earlier releases produced.
    if (receipt.version >= kKvMpWireVersionExtended) {
        char ext[128];
        std::snprintf(ext, sizeof(ext), " w10=%u w12=%u w16=%u",
                      receipt.w10_tiles, receipt.w12_tiles, receipt.w16_tiles);
        s += ext;
    }
    return s;
}

const char * kv_mp_execution_class() noexcept {
    return "CLASSICAL_CPU_NO_QUANTUM";
}

} // namespace kvmp
} // namespace cyber_llama
