// Clean-room deterministic outlier-aware channel-splitting KV block codec.
//
// Purely classical CPU code on the C++17 standard library. Deterministic:
// identical inputs produce bit-identical wire bytes. No quantum claim.
//
// Top-k outlier channels/coordinates are stored at high precision (binary32,
// or binary16 with a per-channel binary32 fallback) and the dense remainder is
// rotated (normalized Hadamard) and block-quantized with an error-budgeted bit
// allocation plus an exact binary32 escape for over-budget blocks.

#include "cyber_llama/kv_outlier_codec.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <utility>

namespace cyber_llama {
namespace kvoutlier {

namespace {

// --- wire constants ----------------------------------------------------------

constexpr uint8_t  kMagic[4]       = { 'K', 'V', 'O', 'C' };
constexpr uint16_t kWireVersion    = 1;
constexpr uint8_t  kFlagRotate     = 1u << 0;
constexpr uint8_t  kFlagAdaptive   = 1u << 1;
constexpr uint8_t  kFlagFallback   = 1u << 2;
constexpr uint8_t  kKnownFlags     = kFlagRotate | kFlagAdaptive | kFlagFallback;

constexpr uint8_t  kMetaRaw       = 0x80;
constexpr uint8_t  kMetaBitsMask  = 0x7f;

constexpr size_t kOffMagic       = 0;
constexpr size_t kOffVersion     = 4;
constexpr size_t kOffFlags       = 6;
constexpr size_t kOffMode        = 7;
constexpr size_t kOffRows        = 8;
constexpr size_t kOffWidth       = 12;
constexpr size_t kOffK           = 16;
constexpr size_t kOffBlockSize   = 20;
constexpr size_t kOffMinBits     = 24;
constexpr size_t kOffMaxBits     = 25;
constexpr size_t kOffBaseBits    = 26;
constexpr size_t kOffPrecision   = 27;
constexpr size_t kOffDenseBlocks = 28;
constexpr size_t kOffPayload     = 32;
constexpr size_t kOffReserved    = 36;
constexpr size_t kOffChecksum    = 40;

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

// --- FNV-1a 64 ---------------------------------------------------------------

uint64_t fnv1a64(const uint8_t * data, size_t len, uint64_t seed) {
    uint64_t h = seed;
    for (size_t i = 0; i < len; ++i) {
        h ^= static_cast<uint64_t>(data[i]);
        h *= 1099511628211ull;
    }
    return h;
}

constexpr uint64_t kFnvOffsetBasis = 0xcbf29ce484222325ull;

// --- SHA-256 (FIPS 180-4), self-contained ------------------------------------

inline uint32_t rotr32(uint32_t x, uint32_t n) {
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
        w[i] = (static_cast<uint32_t>(block[i * 4]) << 24) |
               (static_cast<uint32_t>(block[i * 4 + 1]) << 16) |
               (static_cast<uint32_t>(block[i * 4 + 2]) << 8) |
               static_cast<uint32_t>(block[i * 4 + 3]);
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

void sha256_bytes(const uint8_t * data, size_t len, uint8_t out[32]) {
    uint32_t h[8] = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u,
    };
    size_t i = 0;
    for (; i + 64 <= len; i += 64) {
        sha256_compress(h, data + i);
    }
    uint8_t tail[128] = {};
    const size_t rest = len - i;
    if (rest > 0) {
        std::memcpy(tail, data + i, rest);
    }
    tail[rest] = 0x80;
    const size_t tail_len = (rest + 1 + 8 > 64) ? 128 : 64;
    const uint64_t bit_len = static_cast<uint64_t>(len) * 8ull;
    for (int j = 0; j < 8; ++j) {
        tail[tail_len - 1 - j] = static_cast<uint8_t>((bit_len >> (8 * j)) & 0xFFu);
    }
    sha256_compress(h, tail);
    if (tail_len == 128) {
        sha256_compress(h, tail + 64);
    }
    for (int j = 0; j < 8; ++j) {
        out[j * 4]     = static_cast<uint8_t>((h[j] >> 24) & 0xFFu);
        out[j * 4 + 1] = static_cast<uint8_t>((h[j] >> 16) & 0xFFu);
        out[j * 4 + 2] = static_cast<uint8_t>((h[j] >> 8) & 0xFFu);
        out[j * 4 + 3] = static_cast<uint8_t>(h[j] & 0xFFu);
    }
}

// --- IEEE-754 binary16 <-> binary32 -----------------------------------------

uint16_t f32_to_f16(float x) {
    uint32_t bits = 0;
    std::memcpy(&bits, &x, sizeof(bits));
    const uint32_t sign = (bits >> 16) & 0x8000u;
    const uint32_t exp = (bits >> 23) & 0xFFu;
    const uint32_t mant = bits & 0x7FFFFFu;
    if (exp == 0xFFu) {
        // Inputs are validated finite; saturate defensively.
        return static_cast<uint16_t>(sign | 0x7C00u | (mant != 0 ? 0x0200u : 0u));
    }
    const int32_t e = static_cast<int32_t>(exp) - 127 + 15;
    if (e >= 31) {
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    if (e <= 0) {
        if (e < -10) {
            return static_cast<uint16_t>(sign);
        }
        uint32_t m = mant | 0x800000u;
        const uint32_t shift = static_cast<uint32_t>(14 - e);
        uint32_t half = m >> shift;
        const uint32_t rem = m & ((1u << shift) - 1u);
        const uint32_t halfway = 1u << (shift - 1);
        if (rem > halfway || (rem == halfway && (half & 1u))) {
            ++half;
        }
        return static_cast<uint16_t>(sign | half);
    }
    uint32_t half = sign | (static_cast<uint32_t>(e) << 10) | (mant >> 13);
    const uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (half & 1u))) {
        ++half;
    }
    return static_cast<uint16_t>(half);
}

float f16_to_f32(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x3FFu;
    uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            int32_t e = -14;
            while ((mant & 0x400u) == 0) {
                mant <<= 1;
                --e;
            }
            mant &= 0x3FFu;
            bits = sign | (static_cast<uint32_t>(e + 127) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp - 15 + 127) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

bool f16_representable(float x) {
    return std::isfinite(x) && std::fabs(x) <= 65504.0f;
}

// --- Hadamard rotation -------------------------------------------------------

bool is_power_of_two(uint32_t n) {
    return n != 0 && (n & (n - 1)) == 0;
}

// In-place normalized Walsh-Hadamard transform. Self-inverse for power-of-two n.
void hadamard_inplace(float * v, uint32_t n) {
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
    const float scale = 1.0f / std::sqrt(static_cast<float>(n));
    for (uint32_t i = 0; i < n; ++i) {
        v[i] *= scale;
    }
}

// --- bit packing -------------------------------------------------------------

void pack_codes(const std::vector<uint32_t> & codes, uint8_t bits, std::vector<uint8_t> & out) {
    const size_t nbits = codes.size() * static_cast<size_t>(bits);
    out.assign((nbits + 7) / 8, 0);
    size_t bitpos = 0;
    for (uint32_t code : codes) {
        for (uint8_t b = 0; b < bits; ++b) {
            if ((code >> b) & 1u) {
                out[bitpos >> 3] |= static_cast<uint8_t>(1u << (bitpos & 7u));
            }
            ++bitpos;
        }
    }
}

void unpack_codes(const uint8_t * in, size_t count, uint8_t bits,
                  std::vector<uint32_t> & codes) {
    codes.assign(count, 0);
    size_t bitpos = 0;
    for (size_t i = 0; i < count; ++i) {
        uint32_t c = 0;
        for (uint8_t b = 0; b < bits; ++b) {
            c |= static_cast<uint32_t>((in[bitpos >> 3] >> (bitpos & 7u)) & 1u) << b;
            ++bitpos;
        }
        codes[i] = c;
    }
}

// --- dense block quantization ------------------------------------------------

struct QuantResult {
    uint8_t  bits = 0;
    float    scale = 0.0f;
    double   se = 0.0;
    double   sr = 0.0;
    double   abs_sum = 0.0;
    double   max_abs = 0.0;
    double   rel = 0.0;
    std::vector<uint8_t> packed;
};

uint32_t qmax_for(uint8_t bits) {
    return (1u << (bits - 1)) - 1u;
}

QuantResult quantize_block(const float * src, uint32_t count, uint32_t block_size,
                           bool rotate, uint8_t bits) {
    QuantResult r;
    r.bits = bits;
    std::vector<float> work(block_size, 0.0f);
    std::memcpy(work.data(), src, static_cast<size_t>(count) * sizeof(float));
    if (rotate) {
        hadamard_inplace(work.data(), block_size);
    }
    float max_abs = 0.0f;
    bool nonfinite = false;
    for (uint32_t i = 0; i < block_size; ++i) {
        if (!std::isfinite(work[i])) nonfinite = true;
        max_abs = std::max(max_abs, std::fabs(work[i]));
    }
    if (nonfinite || !std::isfinite(max_abs)) {
        // Rotation overflow on extreme magnitudes: never accept a NaN block.
        r.scale = 0.0f;
        r.rel = std::numeric_limits<double>::infinity();
        return r;
    }
    const uint32_t qmax = qmax_for(bits);
    const float scale = max_abs > 0.0f ? max_abs / static_cast<float>(qmax) : 0.0f;
    r.scale = scale;

    std::vector<uint32_t> codes(block_size, qmax);
    for (uint32_t i = 0; i < block_size; ++i) {
        int32_t q = 0;
        if (scale > 0.0f) {
            long lq = std::lround(static_cast<double>(work[i]) / static_cast<double>(scale));
            if (lq > static_cast<long>(qmax)) lq = static_cast<long>(qmax);
            if (lq < -static_cast<long>(qmax)) lq = -static_cast<long>(qmax);
            q = static_cast<int32_t>(lq);
        }
        codes[i] = static_cast<uint32_t>(q + static_cast<int32_t>(qmax));
    }
    pack_codes(codes, bits, r.packed);

    std::vector<float> deq(block_size);
    for (uint32_t i = 0; i < block_size; ++i) {
        deq[i] = static_cast<float>(static_cast<int32_t>(codes[i]) -
                                   static_cast<int32_t>(qmax)) * scale;
    }
    if (rotate) {
        hadamard_inplace(deq.data(), block_size);
    }
    for (uint32_t i = 0; i < count; ++i) {
        const double d = static_cast<double>(deq[i]) - static_cast<double>(src[i]);
        r.se += d * d;
        r.sr += static_cast<double>(src[i]) * static_cast<double>(src[i]);
        const double ad = std::fabs(d);
        r.abs_sum += ad;
        r.max_abs = std::max(r.max_abs, ad);
    }
    r.rel = std::sqrt(r.se) / std::max(std::sqrt(r.sr), kEps);
    if (!std::isfinite(r.rel)) {
        r.rel = std::numeric_limits<double>::infinity();
    }
    return r;
}

// --- wire reader -------------------------------------------------------------

class WireReader {
public:
    WireReader(const uint8_t * p, size_t n) : p_(p), n_(n) {}

    bool ok() const { return ok_; }
    size_t pos() const { return pos_; }
    size_t remaining() const { return ok_ ? n_ - pos_ : 0; }

    bool need(size_t n) {
        if (!ok_ || n > n_ - pos_) {
            ok_ = false;
            return false;
        }
        return true;
    }

    uint8_t u8() {
        if (!need(1)) return 0;
        return p_[pos_++];
    }

    uint16_t u16() {
        if (!need(2)) return 0;
        const uint16_t v = read_u16(p_ + pos_);
        pos_ += 2;
        return v;
    }

    uint32_t u32() {
        if (!need(4)) return 0;
        const uint32_t v = read_u32(p_ + pos_);
        pos_ += 4;
        return v;
    }

    float f32() {
        const uint32_t bits = u32();
        float f = 0.0f;
        std::memcpy(&f, &bits, sizeof(f));
        return f;
    }

    const uint8_t * take(size_t n) {
        if (!need(n)) return nullptr;
        const uint8_t * q = p_ + pos_;
        pos_ += n;
        return q;
    }

private:
    const uint8_t * p_;
    size_t n_;
    size_t pos_ = 0;
    bool ok_ = true;
};

// Sequential iterator over the non-outlier flat positions (row-major).
class DenseCursor {
public:
    DenseCursor(uint64_t total, uint32_t width, bool channel_mode,
                const std::vector<uint8_t> & channel_flag,
                const std::vector<uint32_t> & indices)
        : total_(total), width_(width), channel_mode_(channel_mode),
          channel_flag_(channel_flag), indices_(indices) {}

    uint64_t next() {
        while (flat_ < total_) {
            bool selected = false;
            if (channel_mode_) {
                selected = channel_flag_[flat_ % width_] != 0;
            } else {
                selected = oi_ < indices_.size() && indices_[oi_] == flat_;
                if (selected) ++oi_;
            }
            ++flat_;
            if (!selected) return flat_ - 1;
        }
        return total_;
    }

    uint64_t consumed() const { return consumed_; }
    void mark_consumed() { ++consumed_; }

private:
    uint64_t total_;
    uint32_t width_;
    bool channel_mode_;
    const std::vector<uint8_t> & channel_flag_;
    const std::vector<uint32_t> & indices_;
    uint64_t flat_ = 0;
    size_t oi_ = 0;
    uint64_t consumed_ = 0;
};

KvOutlierStatus fail(KvOutlierStatus status, KvOutlierStats * stats,
                     std::vector<uint8_t> & wire) {
    wire.clear();
    if (stats) {
        *stats = KvOutlierStats{};
        stats->status = status;
    }
    return status;
}

} // namespace

// -----------------------------------------------------------------------------
// Public status / config helpers
// -----------------------------------------------------------------------------

const char * kv_outlier_status_reason(KvOutlierStatus status) {
    switch (status) {
        case KvOutlierStatus::Ok:                       return "OK";
        case KvOutlierStatus::InvalidArgument:          return "NODATA:invalid-argument";
        case KvOutlierStatus::InvalidConfig:            return "NODATA:invalid-config";
        case KvOutlierStatus::ShapeMismatch:            return "NODATA:shape-mismatch";
        case KvOutlierStatus::NonFiniteInput:           return "NODATA:non-finite-input";
        case KvOutlierStatus::Overflow:                 return "NODATA:overflow";
        case KvOutlierStatus::EmptyInput:               return "NODATA:empty-input";
        case KvOutlierStatus::ErrorBudgetUnsatisfiable: return "NODATA:error-budget-unsatisfiable";
        case KvOutlierStatus::TruncatedWire:            return "RED:truncated-wire";
        case KvOutlierStatus::BadMagic:                 return "RED:bad-magic";
        case KvOutlierStatus::UnsupportedVersion:       return "RED:unsupported-version";
        case KvOutlierStatus::ChecksumMismatch:         return "RED:checksum-mismatch";
        case KvOutlierStatus::DigestMismatch:           return "RED:digest-mismatch";
        case KvOutlierStatus::MalformedPayload:         return "RED:malformed-payload";
    }
    return "NODATA:unknown-status";
}

const char * kv_outlier_select_mode_name(KvOutlierSelectMode mode) {
    switch (mode) {
        case KvOutlierSelectMode::Channel:    return "channel";
        case KvOutlierSelectMode::Coordinate: return "coordinate";
    }
    return "invalid";
}

bool kv_outlier_config_valid(const KvOutlierConfig & cfg, uint32_t width) {
    if (cfg.block_size < 1 || cfg.block_size > kKvOutlierMaxBlockSize) return false;
    if (cfg.rotate && !is_power_of_two(cfg.block_size)) return false;
    if (cfg.min_bits < kKvOutlierMinBits || cfg.min_bits > kKvOutlierMaxBits) return false;
    if (cfg.max_bits < cfg.min_bits || cfg.max_bits > kKvOutlierMaxBits) return false;
    if (cfg.base_bits < cfg.min_bits || cfg.base_bits > cfg.max_bits) return false;
    if (!std::isfinite(cfg.target_rel_error) || cfg.target_rel_error < 0.0) return false;
    if (cfg.select_mode != KvOutlierSelectMode::Channel &&
        cfg.select_mode != KvOutlierSelectMode::Coordinate) {
        return false;
    }
    if (cfg.outlier_precision != KvOutlierPrecision::F32 &&
        cfg.outlier_precision != KvOutlierPrecision::F16) {
        return false;
    }
    if (width != 0 && cfg.select_mode == KvOutlierSelectMode::Channel &&
        width > kKvOutlierMaxChannelId) {
        return false;
    }
    return true;
}

// -----------------------------------------------------------------------------
// Primitives
// -----------------------------------------------------------------------------

void kv_outlier_sha256(const uint8_t * data, size_t len, uint8_t out[32]) {
    static const uint8_t empty = 0;
    sha256_bytes(data != nullptr ? data : &empty, len, out);
}

uint64_t kv_outlier_fnv1a64(const uint8_t * data, size_t len) {
    static const uint8_t empty = 0;
    return fnv1a64(data != nullptr ? data : &empty, len, kFnvOffsetBasis);
}

KvOutlierStatus kv_outlier_reseal(std::vector<uint8_t> & wire) {
    if (wire.size() < kKvOutlierHeaderBytes + kKvOutlierDigestBytes) {
        return KvOutlierStatus::TruncatedWire;
    }
    const size_t payload_end = wire.size() - kKvOutlierDigestBytes;
    const size_t payload_len = payload_end - kKvOutlierHeaderBytes;
    uint64_t checksum = fnv1a64(wire.data(), kOffChecksum, kFnvOffsetBasis);
    checksum = fnv1a64(wire.data() + kKvOutlierHeaderBytes, payload_len, checksum);
    write_u64(wire.data() + kOffChecksum, checksum);
    sha256_bytes(wire.data(), payload_end, wire.data() + payload_end);
    return KvOutlierStatus::Ok;
}

// -----------------------------------------------------------------------------
// Receipts
// -----------------------------------------------------------------------------

KvOutlierReceipt kv_outlier_receipt(const std::vector<uint8_t> & wire,
                                    const KvOutlierStats & stats) {
    KvOutlierReceipt r;
    r.rows = stats.rows;
    r.width = stats.width;
    r.outlier_count = stats.outlier_count;
    r.wire_bytes = wire.size();
    r.raw_bytes = stats.raw_bytes;
    r.memory_ratio = stats.raw_bytes != 0
                         ? static_cast<double>(wire.size()) / static_cast<double>(stats.raw_bytes)
                         : 1.0;
    r.rel_frobenius_error = stats.rel_frobenius_error;
    kv_outlier_sha256(wire.data(), wire.size(), r.digest);
    return r;
}

std::string kv_outlier_digest_hex(const uint8_t digest[32]) {
    static const char * hex = "0123456789abcdef";
    std::string s;
    s.reserve(64);
    for (int i = 0; i < 32; ++i) {
        s.push_back(hex[(digest[i] >> 4) & 0xFu]);
        s.push_back(hex[digest[i] & 0xFu]);
    }
    return s;
}

std::string kv_outlier_receipt_canonical(const KvOutlierReceipt & receipt) {
    char buf[512];
    std::snprintf(buf, sizeof(buf),
                  "rows=%u|width=%u|k=%u|wire=%llu|raw=%llu|ratio=%.9g|relfe=%.9g|sha256=%s",
                  receipt.rows, receipt.width, receipt.outlier_count,
                  static_cast<unsigned long long>(receipt.wire_bytes),
                  static_cast<unsigned long long>(receipt.raw_bytes),
                  receipt.memory_ratio, receipt.rel_frobenius_error,
                  kv_outlier_digest_hex(receipt.digest).c_str());
    return std::string(buf);
}

// -----------------------------------------------------------------------------
// Selection helpers
// -----------------------------------------------------------------------------

void kv_outlier_channel_energy(const float * data, size_t rows, size_t width,
                               std::vector<double> & energy) {
    if (width == 0 || width > kKvOutlierMaxWidth) {
        energy.clear();
        return;
    }
    energy.assign(width, 0.0);
    if (data == nullptr || rows == 0 || rows > kKvOutlierMaxRows) {
        return;
    }
    if (static_cast<uint64_t>(rows) * static_cast<uint64_t>(width) > kKvOutlierMaxElements) {
        return;
    }
    for (size_t r = 0; r < rows; ++r) {
        const float * row = data + r * width;
        for (size_t c = 0; c < width; ++c) {
            const double v = static_cast<double>(row[c]);
            energy[c] += v * v;
        }
    }
}

std::vector<uint16_t> kv_outlier_select_channels(const float * data, size_t rows,
                                                 size_t width, uint32_t k) {
    std::vector<uint16_t> selected;
    if (width == 0 || width > kKvOutlierMaxChannelId) {
        return selected;
    }
    std::vector<double> energy;
    kv_outlier_channel_energy(data, rows, width, energy);
    if (energy.size() != width) {
        return selected;
    }
    std::vector<uint32_t> order(width);
    for (uint32_t i = 0; i < width; ++i) order[i] = i;
    std::sort(order.begin(), order.end(), [&energy](uint32_t a, uint32_t b) {
        if (energy[a] != energy[b]) return energy[a] > energy[b];
        return a < b;
    });
    const uint32_t limit = std::min<uint32_t>(k, static_cast<uint32_t>(width));
    for (uint32_t i = 0; i < limit; ++i) {
        if (energy[order[i]] <= 0.0) break;
        selected.push_back(static_cast<uint16_t>(order[i]));
    }
    std::sort(selected.begin(), selected.end());
    return selected;
}

// -----------------------------------------------------------------------------
// Encode
// -----------------------------------------------------------------------------

KvOutlierStatus kv_outlier_encode_block(const float * data, size_t rows, size_t width,
                                        const KvOutlierConfig & cfg,
                                        std::vector<uint8_t> & wire,
                                        KvOutlierStats * stats) {
    if (stats) *stats = KvOutlierStats{};
    wire.clear();

    if (data == nullptr) {
        return fail(KvOutlierStatus::InvalidArgument, stats, wire);
    }
    if (rows == 0 || width == 0) {
        return fail(KvOutlierStatus::EmptyInput, stats, wire);
    }
    if (rows > kKvOutlierMaxRows || width > kKvOutlierMaxWidth) {
        return fail(KvOutlierStatus::Overflow, stats, wire);
    }
    const uint64_t total = static_cast<uint64_t>(rows) * static_cast<uint64_t>(width);
    if (total > kKvOutlierMaxElements) {
        return fail(KvOutlierStatus::Overflow, stats, wire);
    }
    if (!kv_outlier_config_valid(cfg, static_cast<uint32_t>(width))) {
        return fail(KvOutlierStatus::InvalidConfig, stats, wire);
    }
    for (uint64_t i = 0; i < total; ++i) {
        if (!std::isfinite(data[i])) {
            return fail(KvOutlierStatus::NonFiniteInput, stats, wire);
        }
    }

    const bool channel_mode = cfg.select_mode == KvOutlierSelectMode::Channel;

    // --- selection ---
    std::vector<uint32_t> indices;          // ascending ids (channel or flat)
    std::vector<uint8_t> channel_flag;      // channel mode only
    if (channel_mode) {
        std::vector<double> energy;
        kv_outlier_channel_energy(data, rows, width, energy);
        std::vector<uint32_t> order(width);
        for (uint32_t i = 0; i < width; ++i) order[i] = static_cast<uint32_t>(i);
        std::sort(order.begin(), order.end(), [&energy](uint32_t a, uint32_t b) {
            if (energy[a] != energy[b]) return energy[a] > energy[b];
            return a < b;
        });
        const uint32_t limit = std::min<uint32_t>(cfg.outlier_k, static_cast<uint32_t>(width));
        for (uint32_t i = 0; i < limit; ++i) {
            if (energy[order[i]] <= 0.0) break;
            indices.push_back(order[i]);
        }
        std::sort(indices.begin(), indices.end());
        channel_flag.assign(width, 0);
        for (uint32_t idx : indices) channel_flag[idx] = 1;
    } else {
        // Bounded top-k by magnitude, deterministic (magnitude desc, index asc).
        // `better` orders candidates by quality, so the heap top is the worst
        // kept candidate and is replaced when a better one arrives.
        using Cand = std::pair<float, uint32_t>;
        std::vector<Cand> heap;
        heap.reserve(static_cast<size_t>(
            std::min<uint64_t>(cfg.outlier_k, std::min<uint64_t>(total, 4096))));
        auto better = [](const Cand & a, const Cand & b) {
            if (a.first != b.first) return a.first > b.first;
            return a.second < b.second;
        };
        for (uint64_t i = 0; i < total; ++i) {
            const float mag = std::fabs(data[i]);
            if (mag <= 0.0f) continue;
            const Cand cand{mag, static_cast<uint32_t>(i)};
            if (heap.size() < static_cast<size_t>(cfg.outlier_k)) {
                heap.push_back(cand);
                std::push_heap(heap.begin(), heap.end(), better);
            } else if (!heap.empty() && better(cand, heap.front())) {
                std::pop_heap(heap.begin(), heap.end(), better);
                heap.back() = cand;
                std::push_heap(heap.begin(), heap.end(), better);
            }
        }
        indices.reserve(heap.size());
        for (const Cand & c : heap) indices.push_back(c.second);
        std::sort(indices.begin(), indices.end());
    }

    const uint32_t k = static_cast<uint32_t>(indices.size());
    const uint64_t dense_total =
        channel_mode ? total - static_cast<uint64_t>(k) * rows : total - k;
    const uint32_t block_size = cfg.block_size;

    // --- outlier payload (bitmap, indices, values) ---
    std::vector<uint8_t> bitmap((k + 7) / 8, 0);
    std::vector<uint8_t> index_bytes;
    std::vector<uint8_t> value_bytes;
    index_bytes.reserve(static_cast<size_t>(k) * (channel_mode ? 2 : 4));
    double outlier_se = 0.0;
    double outlier_sr = 0.0;
    double outlier_abs = 0.0;
    double outlier_max = 0.0;
    uint32_t f16_outliers = 0;
    uint32_t f32_outliers = 0;
    std::vector<float> row_buf(rows);

    for (uint32_t i = 0; i < k; ++i) {
        const uint32_t idx = indices[i];
        if (channel_mode) {
            push_u16(index_bytes, static_cast<uint16_t>(idx));
            for (size_t r = 0; r < rows; ++r) {
                row_buf[r] = data[r * width + idx];
            }
        } else {
            push_u32(index_bytes, idx);
            row_buf[0] = data[idx];
        }
        const size_t nvals = channel_mode ? rows : 1;
        bool use_f16 = cfg.outlier_precision == KvOutlierPrecision::F16;
        if (use_f16) {
            for (size_t r = 0; r < nvals; ++r) {
                if (!f16_representable(row_buf[r])) {
                    use_f16 = false;
                    break;
                }
            }
        }
        if (use_f16) {
            bitmap[i >> 3] |= static_cast<uint8_t>(1u << (i & 7u));
            ++f16_outliers;
        } else {
            ++f32_outliers;
        }
        for (size_t r = 0; r < nvals; ++r) {
            const float v = row_buf[r];
            float rec = v;
            if (use_f16) {
                const uint16_t h = f32_to_f16(v);
                push_u16(value_bytes, h);
                rec = f16_to_f32(h);
            } else {
                push_f32(value_bytes, v);
            }
            const double d = static_cast<double>(rec) - static_cast<double>(v);
            outlier_se += d * d;
            outlier_sr += static_cast<double>(v) * static_cast<double>(v);
            outlier_abs += std::fabs(d);
            outlier_max = std::max(outlier_max, std::fabs(d));
        }
    }

    // --- dense quantization ---
    std::vector<float> dense;
    dense.reserve(static_cast<size_t>(dense_total));
    {
        DenseCursor cursor(total, static_cast<uint32_t>(width), channel_mode,
                           channel_flag, indices);
        for (uint64_t i = 0; i < dense_total; ++i) {
            const uint64_t pos = cursor.next();
            if (pos >= total) {
                return fail(KvOutlierStatus::MalformedPayload, stats, wire);
            }
            dense.push_back(data[pos]);
        }
    }

    const uint32_t dense_blocks = dense_total == 0
                                      ? 0u
                                      : static_cast<uint32_t>(
                                            (dense_total + block_size - 1) / block_size);
    std::vector<uint8_t> dense_records;
    uint64_t dense_meta_bytes = 0;
    uint64_t dense_payload_bytes = 0;
    uint64_t raw_fallback_bytes = 0;
    double dense_se = 0.0;
    double dense_sr = 0.0;
    double dense_abs = 0.0;
    double dense_max = 0.0;
    uint64_t bits_sum = 0;
    uint8_t bits_min = 0;
    uint8_t bits_max = 0;
    uint32_t raw_blocks = 0;

    for (uint32_t b = 0; b < dense_blocks; ++b) {
        const uint64_t start = static_cast<uint64_t>(b) * block_size;
        const uint32_t count = static_cast<uint32_t>(
            std::min<uint64_t>(block_size, dense_total - start));
        const float * src = dense.data() + start;

        QuantResult chosen;
        bool have = false;
        if (cfg.adaptive_bits) {
            for (uint8_t bits = cfg.min_bits; bits <= cfg.max_bits; ++bits) {
                chosen = quantize_block(src, count, block_size, cfg.rotate, bits);
                have = true;
                if (chosen.rel <= cfg.target_rel_error) break;
            }
        } else {
            chosen = quantize_block(src, count, block_size, cfg.rotate, cfg.base_bits);
            have = true;
        }
        if (!have) {
            return fail(KvOutlierStatus::InvalidConfig, stats, wire);
        }
        const bool over_budget = chosen.rel > cfg.target_rel_error;
        if (over_budget && !cfg.exact_fallback) {
            return fail(KvOutlierStatus::ErrorBudgetUnsatisfiable, stats, wire);
        }
        if (over_budget) {
            ++raw_blocks;
            dense_records.push_back(kMetaRaw);
            dense_meta_bytes += 1;
            raw_fallback_bytes += static_cast<uint64_t>(count) * sizeof(float);
            for (uint32_t i = 0; i < count; ++i) {
                push_f32(dense_records, src[i]);
                const double v = static_cast<double>(src[i]);
                dense_sr += v * v;
            }
            continue;
        }
        dense_records.push_back(chosen.bits);
        push_f32(dense_records, chosen.scale);
        dense_records.insert(dense_records.end(), chosen.packed.begin(), chosen.packed.end());
        dense_meta_bytes += 1 + sizeof(float);
        dense_payload_bytes += chosen.packed.size();
        dense_se += chosen.se;
        dense_sr += chosen.sr;
        dense_abs += chosen.abs_sum;
        dense_max = std::max(dense_max, chosen.max_abs);
        bits_sum += chosen.bits;
        if (bits_min == 0 || chosen.bits < bits_min) bits_min = chosen.bits;
        if (chosen.bits > bits_max) bits_max = chosen.bits;
    }

    // --- assemble ---
    std::vector<uint8_t> payload;
    payload.reserve(bitmap.size() + index_bytes.size() + value_bytes.size() +
                    dense_records.size());
    payload.insert(payload.end(), bitmap.begin(), bitmap.end());
    payload.insert(payload.end(), index_bytes.begin(), index_bytes.end());
    payload.insert(payload.end(), value_bytes.begin(), value_bytes.end());
    payload.insert(payload.end(), dense_records.begin(), dense_records.end());

    if (payload.size() > std::numeric_limits<uint32_t>::max()) {
        return fail(KvOutlierStatus::Overflow, stats, wire);
    }

    std::vector<uint8_t> header(kKvOutlierHeaderBytes, 0);
    std::memcpy(header.data() + kOffMagic, kMagic, 4);
    write_u16(header.data() + kOffVersion, kWireVersion);
    uint8_t flags = 0;
    if (cfg.rotate) flags |= kFlagRotate;
    if (cfg.adaptive_bits) flags |= kFlagAdaptive;
    if (cfg.exact_fallback) flags |= kFlagFallback;
    header[kOffFlags] = flags;
    header[kOffMode] = static_cast<uint8_t>(cfg.select_mode);
    write_u32(header.data() + kOffRows, static_cast<uint32_t>(rows));
    write_u32(header.data() + kOffWidth, static_cast<uint32_t>(width));
    write_u32(header.data() + kOffK, k);
    write_u32(header.data() + kOffBlockSize, block_size);
    header[kOffMinBits] = cfg.min_bits;
    header[kOffMaxBits] = cfg.max_bits;
    header[kOffBaseBits] = cfg.base_bits;
    header[kOffPrecision] = static_cast<uint8_t>(cfg.outlier_precision);
    write_u32(header.data() + kOffDenseBlocks, dense_blocks);
    write_u32(header.data() + kOffPayload, static_cast<uint32_t>(payload.size()));
    write_u32(header.data() + kOffReserved, 0);

    uint64_t checksum = fnv1a64(header.data(), kOffChecksum, kFnvOffsetBasis);
    checksum = fnv1a64(payload.data(), payload.size(), checksum);
    write_u64(header.data() + kOffChecksum, checksum);

    wire.reserve(header.size() + payload.size() + kKvOutlierDigestBytes);
    wire.insert(wire.end(), header.begin(), header.end());
    wire.insert(wire.end(), payload.begin(), payload.end());
    uint8_t digest[32];
    sha256_bytes(wire.data(), wire.size(), digest);
    wire.insert(wire.end(), digest, digest + kKvOutlierDigestBytes);

    if (stats) {
        KvOutlierStats s;
        s.rows = static_cast<uint32_t>(rows);
        s.width = static_cast<uint32_t>(width);
        s.outlier_count = k;
        s.dense_elements = static_cast<uint32_t>(dense_total);
        s.raw_bytes = total * sizeof(float);
        s.wire_bytes = wire.size();
        s.memory_ratio = static_cast<double>(wire.size()) / static_cast<double>(s.raw_bytes);
        s.header_bytes = kKvOutlierHeaderBytes + kKvOutlierDigestBytes;
        s.index_bytes = bitmap.size() + index_bytes.size();
        s.outlier_bytes = value_bytes.size();
        s.dense_meta_bytes = dense_meta_bytes;
        s.dense_payload_bytes = dense_payload_bytes;
        s.raw_fallback_bytes = raw_fallback_bytes;
        s.dense_blocks = dense_blocks;
        s.raw_blocks = raw_blocks;
        s.f16_outliers = f16_outliers;
        s.f32_outliers = f32_outliers;
        s.bits_sum = bits_sum;
        s.bits_min = bits_min;
        s.bits_max = bits_max;
        const double se = outlier_se + dense_se;
        const double sr = outlier_sr + dense_sr;
        s.rel_frobenius_error = std::sqrt(se) / std::max(std::sqrt(sr), kEps);
        s.mae = (outlier_abs + dense_abs) / static_cast<double>(total);
        s.max_abs_error = std::max(outlier_max, dense_max);
        s.status = KvOutlierStatus::Ok;
        *stats = s;
    }
    return KvOutlierStatus::Ok;
}

// -----------------------------------------------------------------------------
// Decode
// -----------------------------------------------------------------------------

KvOutlierStatus kv_outlier_decode_block(const uint8_t * wire, size_t wire_len,
                                        std::vector<float> & out,
                                        size_t & rows, size_t & width,
                                        KvOutlierStats * stats) {
    out.clear();
    rows = 0;
    width = 0;
    if (stats) *stats = KvOutlierStats{};

    auto decode_fail = [&out, stats](KvOutlierStatus status) {
        out.clear();
        if (stats) stats->status = status;
        return status;
    };

    if (wire == nullptr) {
        return decode_fail(KvOutlierStatus::InvalidArgument);
    }
    if (wire_len < kKvOutlierHeaderBytes + kKvOutlierDigestBytes) {
        return decode_fail(KvOutlierStatus::TruncatedWire);
    }
    if (std::memcmp(wire + kOffMagic, kMagic, 4) != 0) {
        return decode_fail(KvOutlierStatus::BadMagic);
    }
    if (read_u16(wire + kOffVersion) != kWireVersion) {
        return decode_fail(KvOutlierStatus::UnsupportedVersion);
    }

    const uint8_t flags = wire[kOffFlags];
    const uint8_t mode_byte = wire[kOffMode];
    if ((flags & ~kKnownFlags) != 0 || mode_byte > 1 ||
        wire[kOffPrecision] > 1 || read_u32(wire + kOffReserved) != 0) {
        return decode_fail(KvOutlierStatus::MalformedPayload);
    }
    const bool rotate = (flags & kFlagRotate) != 0;
    const bool adaptive = (flags & kFlagAdaptive) != 0;
    const bool fallback = (flags & kFlagFallback) != 0;
    const bool channel_mode = mode_byte == 0;

    const uint32_t h_rows = read_u32(wire + kOffRows);
    const uint32_t h_width = read_u32(wire + kOffWidth);
    const uint32_t k = read_u32(wire + kOffK);
    const uint32_t block_size = read_u32(wire + kOffBlockSize);
    const uint8_t min_bits = wire[kOffMinBits];
    const uint8_t max_bits = wire[kOffMaxBits];
    const uint8_t base_bits = wire[kOffBaseBits];
    const uint32_t dense_blocks = read_u32(wire + kOffDenseBlocks);
    const uint32_t payload_bytes = read_u32(wire + kOffPayload);

    if (h_rows == 0 || h_width == 0 ||
        h_rows > kKvOutlierMaxRows || h_width > kKvOutlierMaxWidth) {
        return decode_fail(KvOutlierStatus::MalformedPayload);
    }
    const uint64_t total = static_cast<uint64_t>(h_rows) * static_cast<uint64_t>(h_width);
    if (total > kKvOutlierMaxElements) {
        return decode_fail(KvOutlierStatus::Overflow);
    }
    if (block_size < 1 || block_size > kKvOutlierMaxBlockSize ||
        (rotate && !is_power_of_two(block_size))) {
        return decode_fail(KvOutlierStatus::MalformedPayload);
    }
    if (min_bits < kKvOutlierMinBits || min_bits > kKvOutlierMaxBits ||
        max_bits < min_bits || max_bits > kKvOutlierMaxBits ||
        base_bits < min_bits || base_bits > max_bits) {
        return decode_fail(KvOutlierStatus::MalformedPayload);
    }
    if (channel_mode) {
        if (h_width > kKvOutlierMaxChannelId || k > h_width) {
            return decode_fail(KvOutlierStatus::MalformedPayload);
        }
    } else if (k > total) {
        return decode_fail(KvOutlierStatus::MalformedPayload);
    }
    const uint64_t dense_total =
        channel_mode ? total - static_cast<uint64_t>(k) * h_rows : total - k;
    const uint64_t expect_blocks = dense_total == 0
                                      ? 0
                                      : (dense_total + block_size - 1) / block_size;
    if (dense_blocks != expect_blocks) {
        return decode_fail(KvOutlierStatus::MalformedPayload);
    }
    if (static_cast<uint64_t>(kKvOutlierHeaderBytes) + payload_bytes +
            kKvOutlierDigestBytes != wire_len) {
        return decode_fail(KvOutlierStatus::TruncatedWire);
    }

    // Integrity: checksum then SHA-256.
    uint64_t checksum = fnv1a64(wire, kOffChecksum, kFnvOffsetBasis);
    checksum = fnv1a64(wire + kKvOutlierHeaderBytes, payload_bytes, checksum);
    if (checksum != read_u64(wire + kOffChecksum)) {
        return decode_fail(KvOutlierStatus::ChecksumMismatch);
    }
    uint8_t digest[32];
    sha256_bytes(wire, wire_len - kKvOutlierDigestBytes, digest);
    if (std::memcmp(digest, wire + wire_len - kKvOutlierDigestBytes, 32) != 0) {
        return decode_fail(KvOutlierStatus::DigestMismatch);
    }

    const uint8_t * payload = wire + kKvOutlierHeaderBytes;
    WireReader reader(payload, payload_bytes);

    // Precision bitmap.
    const size_t bitmap_len = (static_cast<size_t>(k) + 7) / 8;
    const uint8_t * bitmap = reader.take(bitmap_len);
    if (!reader.ok()) {
        return decode_fail(KvOutlierStatus::MalformedPayload);
    }
    if ((k & 7u) != 0 && bitmap != nullptr) {
        const uint8_t tail = bitmap[bitmap_len - 1];
        const uint8_t used_mask = static_cast<uint8_t>((1u << (k & 7u)) - 1u);
        if ((tail & static_cast<uint8_t>(~used_mask)) != 0) {
            return decode_fail(KvOutlierStatus::MalformedPayload);
        }
    }
    const bool requested_f16 = wire[kOffPrecision] == 1;
    if (!requested_f16) {
        for (size_t i = 0; i < bitmap_len; ++i) {
            if (bitmap[i] != 0) {
                return decode_fail(KvOutlierStatus::MalformedPayload);
            }
        }
    }

    // Indices.
    std::vector<uint32_t> indices(k);
    for (uint32_t i = 0; i < k; ++i) {
        const uint32_t idx = channel_mode ? reader.u16() : reader.u32();
        if (!reader.ok()) {
            return decode_fail(KvOutlierStatus::MalformedPayload);
        }
        if (channel_mode ? idx >= h_width : idx >= total) {
            return decode_fail(KvOutlierStatus::MalformedPayload);
        }
        if (i > 0 && idx <= indices[i - 1]) {
            return decode_fail(KvOutlierStatus::MalformedPayload);
        }
        indices[i] = idx;
    }

    std::vector<uint8_t> channel_flag;
    if (channel_mode) {
        channel_flag.assign(h_width, 0);
        for (uint32_t idx : indices) channel_flag[idx] = 1;
    }

    const size_t out_total = static_cast<size_t>(total);
    out.assign(out_total, 0.0f);

    // Outlier values (placed directly).
    uint64_t outlier_bytes = 0;
    uint32_t f16_outliers = 0;
    uint32_t f32_outliers = 0;
    for (uint32_t i = 0; i < k; ++i) {
        const bool use_f16 = ((bitmap[i >> 3] >> (i & 7u)) & 1u) != 0;
        if (use_f16) {
            ++f16_outliers;
            outlier_bytes += static_cast<uint64_t>(channel_mode ? h_rows : 1) * 2;
        } else {
            ++f32_outliers;
            outlier_bytes += static_cast<uint64_t>(channel_mode ? h_rows : 1) * 4;
        }
        if (channel_mode) {
            for (uint32_t r = 0; r < h_rows; ++r) {
                float v;
                if (use_f16) {
                    const uint16_t h = reader.u16();
                    v = f16_to_f32(h);
                } else {
                    v = reader.f32();
                }
                if (!reader.ok() || !std::isfinite(v)) {
                    return decode_fail(KvOutlierStatus::MalformedPayload);
                }
                out[static_cast<size_t>(r) * h_width + indices[i]] = v;
            }
        } else {
            float v;
            if (use_f16) {
                const uint16_t h = reader.u16();
                v = f16_to_f32(h);
            } else {
                v = reader.f32();
            }
            if (!reader.ok() || !std::isfinite(v)) {
                return decode_fail(KvOutlierStatus::MalformedPayload);
            }
            out[indices[i]] = v;
        }
    }

    // Dense blocks.
    DenseCursor cursor(total, h_width, channel_mode, channel_flag, indices);
    uint64_t dense_written = 0;
    uint64_t dense_meta_bytes = 0;
    uint64_t dense_payload_bytes = 0;
    uint64_t raw_fallback_bytes = 0;
    uint64_t bits_sum = 0;
    uint8_t bits_min = 0;
    uint8_t bits_max = 0;
    uint32_t raw_blocks = 0;
    for (uint32_t b = 0; b < dense_blocks; ++b) {
        const uint64_t start = static_cast<uint64_t>(b) * block_size;
        const uint32_t count = static_cast<uint32_t>(
            std::min<uint64_t>(block_size, dense_total - start));
        const uint8_t meta = reader.u8();
        if (!reader.ok()) {
            return decode_fail(KvOutlierStatus::MalformedPayload);
        }
        const bool raw = (meta & kMetaRaw) != 0;
        const uint8_t bits = static_cast<uint8_t>(meta & kMetaBitsMask);
        if (raw) {
            if (!fallback) {
                return decode_fail(KvOutlierStatus::MalformedPayload);
            }
            ++raw_blocks;
            dense_meta_bytes += 1;
            raw_fallback_bytes += static_cast<uint64_t>(count) * 4;
            for (uint32_t i = 0; i < count; ++i) {
                const float v = reader.f32();
                if (!reader.ok() || !std::isfinite(v)) {
                    return decode_fail(KvOutlierStatus::MalformedPayload);
                }
                const uint64_t pos = cursor.next();
                if (pos >= total) {
                    return decode_fail(KvOutlierStatus::MalformedPayload);
                }
                cursor.mark_consumed();
                out[pos] = v;
                ++dense_written;
            }
            continue;
        }
        if (bits < min_bits || bits > max_bits) {
            return decode_fail(KvOutlierStatus::MalformedPayload);
        }
        if (!adaptive && bits != base_bits) {
            return decode_fail(KvOutlierStatus::MalformedPayload);
        }
        const float scale = reader.f32();
        if (!reader.ok() || !std::isfinite(scale) || scale < 0.0f) {
            return decode_fail(KvOutlierStatus::MalformedPayload);
        }
        const size_t packed_len = (static_cast<size_t>(block_size) * bits + 7) / 8;
        const uint8_t * packed = reader.take(packed_len);
        if (!reader.ok() || packed == nullptr) {
            return decode_fail(KvOutlierStatus::MalformedPayload);
        }
        dense_meta_bytes += 1 + sizeof(float);
        dense_payload_bytes += packed_len;
        bits_sum += bits;
        if (bits_min == 0 || bits < bits_min) bits_min = bits;
        if (bits > bits_max) bits_max = bits;
        std::vector<uint32_t> codes;
        unpack_codes(packed, block_size, bits, codes);
        const uint32_t qmax = qmax_for(bits);
        std::vector<float> deq(block_size);
        for (uint32_t i = 0; i < block_size; ++i) {
            if (codes[i] > 2u * qmax) {
                return decode_fail(KvOutlierStatus::MalformedPayload);
            }
            if (scale == 0.0f && codes[i] != qmax) {
                return decode_fail(KvOutlierStatus::MalformedPayload);
            }
            deq[i] = static_cast<float>(static_cast<int32_t>(codes[i]) -
                                       static_cast<int32_t>(qmax)) * scale;
        }
        if (rotate) {
            hadamard_inplace(deq.data(), block_size);
        }
        for (uint32_t i = 0; i < count; ++i) {
            const uint64_t pos = cursor.next();
            if (pos >= total) {
                return decode_fail(KvOutlierStatus::MalformedPayload);
            }
            cursor.mark_consumed();
            if (!std::isfinite(deq[i])) {
                return decode_fail(KvOutlierStatus::MalformedPayload);
            }
            out[pos] = deq[i];
            ++dense_written;
        }
    }
    if (dense_written != dense_total || reader.remaining() != 0) {
        return decode_fail(KvOutlierStatus::MalformedPayload);
    }

    rows = h_rows;
    width = h_width;
    if (stats) {
        KvOutlierStats s;
        s.rows = h_rows;
        s.width = h_width;
        s.outlier_count = k;
        s.dense_elements = static_cast<uint32_t>(dense_total);
        s.raw_bytes = total * sizeof(float);
        s.wire_bytes = wire_len;
        s.memory_ratio = static_cast<double>(wire_len) / static_cast<double>(s.raw_bytes);
        s.header_bytes = kKvOutlierHeaderBytes + kKvOutlierDigestBytes;
        s.index_bytes = bitmap_len + static_cast<uint64_t>(k) * (channel_mode ? 2 : 4);
        s.outlier_bytes = outlier_bytes;
        s.dense_meta_bytes = dense_meta_bytes;
        s.dense_payload_bytes = dense_payload_bytes;
        s.raw_fallback_bytes = raw_fallback_bytes;
        s.dense_blocks = dense_blocks;
        s.raw_blocks = raw_blocks;
        s.f16_outliers = f16_outliers;
        s.f32_outliers = f32_outliers;
        s.bits_sum = bits_sum;
        s.bits_min = bits_min;
        s.bits_max = bits_max;
        s.status = KvOutlierStatus::Ok;
        *stats = s;
    }
    return KvOutlierStatus::Ok;
}

} // namespace kvoutlier
} // namespace cyber_llama
