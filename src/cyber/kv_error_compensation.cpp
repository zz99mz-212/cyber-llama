// Clean-room classical error-feedback (sigma-delta-like) KV/weight codec:
// bounded-gain residual carry across blocks, per-block bit width and scale,
// deterministic hash dither, exact integer/lossless fallbacks, a self-
// describing fail-closed wire format (FNV-1a + SHA-256), and streaming
// encode/decode.
//
// Purely classical CPU code on the C++17 standard library. Deterministic:
// identical inputs produce bit-identical wire bytes. No quantum claim.

#include "cyber_llama/kv_error_compensation.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>

namespace cyber_llama {
namespace kvec {

namespace {

// --- wire constants ----------------------------------------------------------

constexpr uint8_t  kMagic[4]      = { 'K', 'V', 'E', 'C' };
constexpr uint16_t kWireVersion   = 1;
constexpr uint8_t  kFlagDither    = 1u << 0;
constexpr uint8_t  kFlagRaw       = 1u << 1;
constexpr uint8_t  kFlagAuto      = 1u << 2;
constexpr uint8_t  kFlagIntFast   = 1u << 3;
constexpr uint8_t  kKnownFlags    = kFlagDither | kFlagRaw | kFlagAuto | kFlagIntFast;
constexpr double   kBoundSlack    = 1e-5;
constexpr double   kStepSafety    = 1.000001;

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

void write_f32(uint8_t * p, float f) {
    uint32_t bits = 0;
    std::memcpy(&bits, &f, sizeof(bits));
    write_u32(p, bits);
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

float read_f32(const uint8_t * p) {
    const uint32_t bits = read_u32(p);
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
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
               (static_cast<uint32_t>(block[4 * i + 3]));
    }
    for (int i = 16; i < 64; ++i) {
        const uint32_t s0 = rotr32(w[i - 15], 7) ^ rotr32(w[i - 15], 18) ^ (w[i - 15] >> 3);
        const uint32_t s1 = rotr32(w[i - 2], 17) ^ rotr32(w[i - 2], 19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }

    uint32_t a = h[0], b = h[1], c = h[2], d = h[3];
    uint32_t e = h[4], f = h[5], g = h[6], hh = h[7];
    for (int i = 0; i < 64; ++i) {
        const uint32_t s1  = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
        const uint32_t ch  = (e & f) ^ (~e & g);
        const uint32_t t1  = hh + s1 + ch + K[i] + w[i];
        const uint32_t s0  = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
        const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        const uint32_t t2  = s0 + maj;
        hh = g;
        g  = f;
        f  = e;
        e  = d + t1;
        d  = c;
        c  = b;
        b  = a;
        a  = t1 + t2;
    }
    h[0] += a;
    h[1] += b;
    h[2] += c;
    h[3] += d;
    h[4] += e;
    h[5] += f;
    h[6] += g;
    h[7] += hh;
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
    const size_t rem = len - i;
    if (rem != 0) {
        std::memcpy(tail, data + i, rem);
    }
    tail[rem] = 0x80u;
    const size_t total = (rem + 1 + 8 <= 64) ? 64 : 128;
    const uint64_t bits = static_cast<uint64_t>(len) * 8u;
    for (size_t j = 0; j < 8; ++j) {
        tail[total - 1 - j] = static_cast<uint8_t>((bits >> (8 * j)) & 0xFFu);
    }
    sha256_compress(h, tail);
    if (total == 128) {
        sha256_compress(h, tail + 64);
    }
    for (size_t j = 0; j < 8; ++j) {
        out[4 * j]     = static_cast<uint8_t>((h[j] >> 24) & 0xFFu);
        out[4 * j + 1] = static_cast<uint8_t>((h[j] >> 16) & 0xFFu);
        out[4 * j + 2] = static_cast<uint8_t>((h[j] >> 8) & 0xFFu);
        out[4 * j + 3] = static_cast<uint8_t>(h[j] & 0xFFu);
    }
}

// --- deterministic hash dither (no RNG state) ---------------------------------

uint64_t splitmix64(uint64_t z) {
    z += 0x9E3779B97F4A7C15ULL;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

// Uniform in [0, 1) derived from (seed, block index, element index).
double hash_unit(uint64_t seed, uint32_t block, uint32_t index) {
    uint64_t z = seed;
    z ^= static_cast<uint64_t>(block) * 0xD1B54A32D192ED03ULL;
    z ^= static_cast<uint64_t>(index) * 0x9E3779B97F4A7C15ULL;
    z = splitmix64(z);
    return static_cast<double>(z >> 11) * (1.0 / 9007199254740992.0);
}

// --- generic helpers ---------------------------------------------------------

bool all_finite(const float * data, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(data[i])) {
            return false;
        }
    }
    return true;
}

int64_t round_clamped(double v, int64_t lo, int64_t hi) {
    if (!(v == v)) { // NaN
        return 0;
    }
    if (v <= static_cast<double>(lo)) {
        return lo;
    }
    if (v >= static_cast<double>(hi)) {
        return hi;
    }
    const double r = (v >= 0.0) ? std::floor(v + 0.5) : std::ceil(v - 0.5);
    int64_t out = static_cast<int64_t>(r);
    if (out < lo) {
        out = lo;
    }
    if (out > hi) {
        out = hi;
    }
    return out;
}

void pack_codes(const uint16_t * codes, size_t n, uint8_t bits,
                std::vector<uint8_t> & out) {
    uint64_t acc = 0;
    int nbits = 0;
    for (size_t i = 0; i < n; ++i) {
        acc |= static_cast<uint64_t>(codes[i]) << nbits;
        nbits += bits;
        while (nbits >= 8) {
            out.push_back(static_cast<uint8_t>(acc & 0xFFu));
            acc >>= 8;
            nbits -= 8;
        }
    }
    if (nbits > 0) {
        out.push_back(static_cast<uint8_t>(acc & 0xFFu));
    }
}

void unpack_codes(const uint8_t * src, size_t src_len, size_t n, uint8_t bits,
                  uint16_t * out) {
    uint64_t acc = 0;
    int nbits = 0;
    size_t pos = 0;
    const uint16_t mask = static_cast<uint16_t>((1u << bits) - 1u);
    for (size_t i = 0; i < n; ++i) {
        while (nbits < bits && pos < src_len) {
            acc |= static_cast<uint64_t>(src[pos++]) << nbits;
            nbits += 8;
        }
        out[i] = static_cast<uint16_t>(acc & mask);
        acc >>= bits;
        nbits -= bits;
    }
}

size_t packed_bytes(uint32_t block_size, uint8_t bits) {
    return (static_cast<size_t>(block_size) * bits + 7) / 8;
}

// --- block quantizer ---------------------------------------------------------

struct SimOut {
    double maxu             = 0.0;
    double max_abs_err      = 0.0;
    double sum_sq_err       = 0.0;
    double sum_abs_err      = 0.0;
    double max_abs_residual = 0.0;
    double sum_err          = 0.0;
    double final_residual   = 0.0;
    std::vector<uint16_t> codes;
};

// Runs one quantization pass over the block. `ef` selects error feedback;
// otherwise this is the direct control quantizer at the same step/bits.
SimOut simulate_block(const float * v, uint32_t count, double step, uint8_t bits,
                      const KvEcConfig & cfg, double prev_residual, bool ef,
                      bool dither_ok, uint32_t block_index) {
    SimOut o;
    o.codes.resize(count);
    const int64_t half = (static_cast<int64_t>(1) << (bits - 1)) - 1;
    const double inv_step = 1.0 / step;
    double e = prev_residual;
    for (uint32_t i = 0; i < count; ++i) {
        const double x = static_cast<double>(v[i]);
        double d = 0.0;
        if (dither_ok) {
            d = (hash_unit(cfg.dither_seed, block_index, i) - 0.5) * 0.5 * step;
        }
        const double u = x + (ef ? static_cast<double>(cfg.gain) * e : 0.0) + d;
        const int64_t code = round_clamped(u * inv_step, -half, half);
        const double q = static_cast<double>(code) * step;
        const double err = u - q;
        e = static_cast<double>(cfg.decay) * err;
        o.codes[i] = static_cast<uint16_t>(code + half);
        o.maxu = std::max(o.maxu, std::fabs(u));
        const double ae = x - q;
        o.max_abs_err = std::max(o.max_abs_err, std::fabs(ae));
        o.sum_sq_err += ae * ae;
        o.sum_abs_err += std::fabs(ae);
        o.sum_err += ae;
        o.max_abs_residual = std::max(o.max_abs_residual, std::fabs(e));
    }
    o.final_residual = e;
    return o;
}

struct BlockResult {
    uint8_t              mode = kKvEcBlockModeEf;
    uint8_t              bits = 8;
    float                step = 1.0f;
    std::vector<uint8_t> packed;
    double               max_abs_err      = 0.0;
    double               sum_sq_err       = 0.0;
    double               sum_abs_err      = 0.0;
    double               max_abs_residual = 0.0;
    double               sum_err          = 0.0;
    double               final_residual   = 0.0;
    bool                 exact            = false;
};

KvEcStatus quantize_block(const float * v, uint32_t count, uint32_t block_size,
                          uint8_t bits, const KvEcConfig & cfg,
                          float prev_residual, uint32_t block_index,
                          BlockResult & out) {
    const int64_t half = (static_cast<int64_t>(1) << (bits - 1)) - 1;
    const double  gain = static_cast<double>(cfg.gain);
    const double  decay = static_cast<double>(cfg.decay);

    double amax = 0.0;
    bool   all_int = true;
    for (uint32_t i = 0; i < count; ++i) {
        const double x = static_cast<double>(v[i]);
        amax = std::max(amax, std::fabs(x));
        if (v[i] != std::trunc(v[i]) || std::fabs(x) > static_cast<double>(half)) {
            all_int = false;
        }
    }

    // Dither is only applied when the residual bound still fits the code range.
    const bool dither_ok = cfg.dither &&
        (static_cast<double>(half) - gain * decay * 0.75) > 1e-3;
    const double dither_f = dither_ok ? 0.75 : 0.5;

    double step = 1.0;
    if (!(cfg.integer_fast_path && all_int) && amax > 0.0) {
        const double denom = std::max(static_cast<double>(half) - gain * decay * dither_f,
                                     0.25);
        step = amax / denom * kStepSafety;
    }
    if (!std::isfinite(step) || step <= 0.0) {
        return KvEcStatus::Overflow;
    }
    float step_f = static_cast<float>(step);
    if (!std::isfinite(step_f) || step_f <= 0.0f) {
        return KvEcStatus::Overflow;
    }

    // Grow the step deterministically until no value clips. With the
    // conservative seed above this loop normally runs zero extra passes.
    for (int it = 0; it < 8; ++it) {
        const SimOut probe = simulate_block(v, count, static_cast<double>(step_f), bits,
                                           cfg, prev_residual, true, dither_ok,
                                           block_index);
        const double limit = static_cast<double>(half) * static_cast<double>(step_f);
        if (probe.maxu <= limit * (1.0 + 1e-6) + 1e-9) {
            break;
        }
        double want = probe.maxu / static_cast<double>(half) * kStepSafety;
        if (!(want > static_cast<double>(step_f))) {
            want = static_cast<double>(step_f) * 1.25;
        }
        const float next = static_cast<float>(want);
        if (!std::isfinite(next)) {
            return KvEcStatus::Overflow;
        }
        step_f = next;
    }

    const double step_d = static_cast<double>(step_f);
    const SimOut ef = simulate_block(v, count, step_d, bits, cfg, prev_residual,
                                     true, dither_ok, block_index);
    const double limit = static_cast<double>(half) * step_d;
    if (ef.maxu > limit * (1.0 + kBoundSlack) + 1e-9) {
        return KvEcStatus::ResidualBoundViolated;
    }

    SimOut chosen = ef;
    uint8_t mode = kKvEcBlockModeEf;
    if (cfg.auto_fallback) {
        const SimOut direct = simulate_block(v, count, step_d, bits, cfg,
                                             prev_residual, false, dither_ok,
                                             block_index);
        // Fall back only when the direct control is clearly better in SSE and
        // no worse in carried (cumulative) error. This keeps the error-
        // feedback default while protecting pathological blocks.
        if (direct.sum_sq_err < ef.sum_sq_err * 0.9 &&
            std::fabs(direct.sum_err) <= std::fabs(ef.sum_err) + 1e-12) {
            chosen = direct;
            mode = kKvEcBlockModeDirect;
        }
    }

    out.mode = mode;
    out.bits = bits;
    out.step = step_f;
    out.max_abs_err = chosen.max_abs_err;
    out.sum_sq_err = chosen.sum_sq_err;
    out.sum_abs_err = chosen.sum_abs_err;
    out.max_abs_residual = chosen.max_abs_residual;
    out.sum_err = chosen.sum_err;
    out.final_residual = chosen.final_residual;
    out.exact = chosen.max_abs_err == 0.0;

    std::vector<uint16_t> full(block_size, static_cast<uint16_t>(half));
    for (uint32_t i = 0; i < count; ++i) {
        full[i] = chosen.codes[i];
    }
    out.packed.clear();
    out.packed.reserve(packed_bytes(block_size, bits));
    pack_codes(full.data(), full.size(), bits, out.packed);
    return KvEcStatus::Ok;
}

// --- relative error helpers --------------------------------------------------

double rel_frobenius(const std::vector<float> & ref, const std::vector<float> & got) {
    if (ref.size() != got.size()) {
        return std::numeric_limits<double>::infinity();
    }
    double se = 0.0;
    double sr = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double d = static_cast<double>(ref[i]) - static_cast<double>(got[i]);
        se += d * d;
        sr += static_cast<double>(ref[i]) * static_cast<double>(ref[i]);
    }
    return std::sqrt(se) / std::max(std::sqrt(sr), 1e-30);
}

KvEcStatus encode_rel_error(const float * data, size_t n, const KvEcConfig & cfg,
                            double & out_rel) {
    std::vector<uint8_t> wire;
    const KvEcStatus s = kv_ec_encode(data, n, cfg, wire, nullptr);
    if (s != KvEcStatus::Ok) {
        out_rel = std::numeric_limits<double>::infinity();
        return s;
    }
    std::vector<float> back;
    const KvEcStatus d = kv_ec_decode(wire.data(), wire.size(), back, nullptr);
    if (d != KvEcStatus::Ok) {
        out_rel = std::numeric_limits<double>::infinity();
        return d;
    }
    out_rel = rel_frobenius(std::vector<float>(data, data + n), back);
    return KvEcStatus::Ok;
}

} // namespace

// -----------------------------------------------------------------------------
// Public surface
// -----------------------------------------------------------------------------

const char * kv_ec_status_reason(KvEcStatus status) {
    switch (status) {
        case KvEcStatus::Ok:                       return "OK";
        case KvEcStatus::EmptyInput:               return "NODATA:empty-input";
        case KvEcStatus::InvalidArgument:          return "NODATA:invalid-argument";
        case KvEcStatus::ShapeMismatch:            return "NODATA:shape-mismatch";
        case KvEcStatus::NonFiniteInput:           return "RED:non-finite-input";
        case KvEcStatus::InvalidConfig:            return "NODATA:invalid-config";
        case KvEcStatus::InvalidBitWidth:          return "NODATA:invalid-bit-width";
        case KvEcStatus::TruncatedWire:            return "NODATA:truncated-wire";
        case KvEcStatus::BadMagic:                 return "RED:bad-magic";
        case KvEcStatus::UnsupportedVersion:       return "RED:unsupported-version";
        case KvEcStatus::ChecksumMismatch:         return "RED:checksum-mismatch";
        case KvEcStatus::DigestMismatch:           return "RED:digest-mismatch";
        case KvEcStatus::MalformedPayload:         return "RED:malformed-payload";
        case KvEcStatus::ResidualBoundViolated:    return "RED:residual-bound-violated";
        case KvEcStatus::NoMoreBlocks:             return "NODATA:no-more-blocks";
        case KvEcStatus::StreamClosed:             return "NODATA:stream-closed";
        case KvEcStatus::Overflow:                 return "NODATA:overflow";
        case KvEcStatus::ErrorBudgetUnsatisfiable: return "NODATA:error-budget-unsatisfiable";
    }
    return "NODATA:unknown-status";
}

bool kv_ec_config_valid(const KvEcConfig & cfg) {
    if (cfg.block_size == 0 || cfg.block_size > kKvEcMaxBlockSize) {
        return false;
    }
    if (cfg.bits < kKvEcMinBits || cfg.bits > kKvEcMaxBits) {
        return false;
    }
    if (!std::isfinite(cfg.gain) || cfg.gain < 0.0f || cfg.gain > 2.0f) {
        return false;
    }
    if (!std::isfinite(cfg.decay) || cfg.decay <= 0.0f || cfg.decay > 1.0f) {
        return false;
    }
    // The residual bound derivation needs the feedback loop contractive.
    if (static_cast<double>(cfg.gain) * static_cast<double>(cfg.decay) > 1.0 + 1e-6) {
        return false;
    }
    return true;
}

size_t kv_ec_block_count(size_t elements, uint32_t block_size) {
    if (block_size == 0) {
        return 0;
    }
    return (elements + block_size - 1) / block_size;
}

float kv_ec_residual_bound(float step, const KvEcConfig & cfg) {
    if (!(step > 0.0f)) {
        return 0.0f;
    }
    const double f = cfg.dither ? 0.75 : 0.5;
    return static_cast<float>(static_cast<double>(cfg.decay) * f *
                              static_cast<double>(step));
}

double kv_ec_cumulative_error_bound(const KvEcConfig & cfg, float step,
                                   size_t elements) {
    if (!(step > 0.0f) || elements == 0 || cfg.gain <= 0.0f) {
        return 0.0;
    }
    const double f = cfg.dither ? 0.75 : 0.5;
    const double d = static_cast<double>(cfg.decay);
    const double s = static_cast<double>(step);
    const double e = d * f * s;
    // |sum| <= e/d + (1-d)*(N-1)*e for gain == 1.
    return f * s + (1.0 - d) * static_cast<double>(elements - 1) * e;
}

void kv_ec_sha256(const uint8_t * data, size_t len, uint8_t out[32]) {
    sha256_bytes(data, len, out);
}

// -----------------------------------------------------------------------------
// Streaming encoder
// -----------------------------------------------------------------------------

KvEcStreamEncoder::KvEcStreamEncoder() = default;

void KvEcStreamEncoder::reset() {
    cfg_ = KvEcConfig{};
    started_ = false;
    finished_ = false;
    partial_ = false;
    residual_ = 0.0f;
    max_step_ = 0.0f;
    blocks_ = 0;
    elements_ = 0;
    min_bits_ = 0;
    max_bits_ = 0;
    ef_blocks_ = 0;
    direct_blocks_ = 0;
    exact_blocks_ = 0;
    max_residual_ = 0.0;
    cumulative_error_ = 0.0;
    payload_.clear();
}

KvEcStatus KvEcStreamEncoder::init(const KvEcConfig & cfg) {
    reset();
    if (!kv_ec_config_valid(cfg)) {
        return KvEcStatus::InvalidConfig;
    }
    cfg_ = cfg;
    started_ = true;
    return KvEcStatus::Ok;
}

KvEcStatus KvEcStreamEncoder::push_block(const float * data, size_t n,
                                         uint8_t bits_override) {
    if (!started_) {
        return KvEcStatus::InvalidArgument;
    }
    if (finished_) {
        return KvEcStatus::StreamClosed;
    }
    if (data == nullptr) {
        return KvEcStatus::InvalidArgument;
    }
    if (n == 0) {
        return KvEcStatus::EmptyInput;
    }
    if (n > cfg_.block_size) {
        return KvEcStatus::ShapeMismatch;
    }
    if (partial_) {
        return KvEcStatus::ShapeMismatch;
    }
    if (n > static_cast<size_t>(std::numeric_limits<uint32_t>::max()) - elements_ ||
        elements_ + n > kKvEcMaxElements) {
        return KvEcStatus::Overflow;
    }
    if (!all_finite(data, n)) {
        return KvEcStatus::NonFiniteInput;
    }
    const uint8_t bits = bits_override == 0 ? cfg_.bits : bits_override;
    if (bits < kKvEcMinBits || bits > kKvEcMaxBits) {
        return KvEcStatus::InvalidBitWidth;
    }

    if (cfg_.lossless_raw) {
        for (size_t i = 0; i < n; ++i) {
            push_f32(payload_, data[i]);
        }
        elements_ += n;
        partial_ = n < cfg_.block_size;
        return KvEcStatus::Ok;
    }

    BlockResult br;
    const KvEcStatus s = quantize_block(data, static_cast<uint32_t>(n),
                                        cfg_.block_size, bits, cfg_, residual_,
                                        blocks_, br);
    if (s != KvEcStatus::Ok) {
        return s;
    }

    payload_.push_back(br.mode);
    payload_.push_back(br.bits);
    push_u16(payload_, 0);
    push_f32(payload_, br.step);
    payload_.insert(payload_.end(), br.packed.begin(), br.packed.end());

    residual_ = static_cast<float>(br.final_residual);
    max_step_ = std::max(max_step_, br.step);
    max_residual_ = std::max(max_residual_, br.max_abs_residual);
    cumulative_error_ += br.sum_err;
    if (br.mode == kKvEcBlockModeEf) {
        ++ef_blocks_;
    } else {
        ++direct_blocks_;
    }
    if (br.exact) {
        ++exact_blocks_;
    }
    min_bits_ = min_bits_ == 0 ? br.bits : std::min(min_bits_, br.bits);
    max_bits_ = std::max(max_bits_, br.bits);
    ++blocks_;
    elements_ += n;
    partial_ = n < cfg_.block_size;
    return KvEcStatus::Ok;
}

KvEcStatus KvEcStreamEncoder::finish(std::vector<uint8_t> & wire,
                                    KvEcStats * stats) {
    wire.clear();
    if (stats != nullptr) {
        *stats = KvEcStats{};
    }
    if (!started_) {
        return KvEcStatus::InvalidArgument;
    }
    if (finished_) {
        return KvEcStatus::StreamClosed;
    }
    if (elements_ == 0) {
        return KvEcStatus::EmptyInput;
    }
    if (payload_.size() > static_cast<size_t>(std::numeric_limits<uint32_t>::max())) {
        return KvEcStatus::Overflow;
    }

    const bool raw = cfg_.lossless_raw;
    uint8_t flags = 0;
    if (cfg_.dither) flags |= kFlagDither;
    if (raw) flags |= kFlagRaw;
    if (cfg_.auto_fallback) flags |= kFlagAuto;
    if (cfg_.integer_fast_path) flags |= kFlagIntFast;

    wire.resize(kKvEcHeaderBytes + payload_.size());
    std::memcpy(wire.data(), kMagic, 4);
    write_u16(wire.data() + 4, kWireVersion);
    wire[6] = flags;
    wire[7] = cfg_.bits;
    write_u32(wire.data() + 8, cfg_.block_size);
    write_u32(wire.data() + 12, raw ? 0u : blocks_);
    write_u32(wire.data() + 16, static_cast<uint32_t>(elements_));
    write_f32(wire.data() + 20, cfg_.gain);
    write_f32(wire.data() + 24, cfg_.decay);
    write_u32(wire.data() + 28, static_cast<uint32_t>(payload_.size()));
    if (!payload_.empty()) {
        std::memcpy(wire.data() + kKvEcHeaderBytes, payload_.data(), payload_.size());
    }
    const uint64_t checksum = fnv1a64(
        fnv1a64(kFnvOffsetBasis, wire.data(), 32), payload_.data(), payload_.size());
    for (int i = 0; i < 8; ++i) {
        wire[32 + i] = static_cast<uint8_t>((checksum >> (8 * i)) & 0xFFu);
    }
    // SHA-256 over header[0..40) || payload. The wire prefix is contiguous
    // only up to byte 40 (the digest slot sits at 40..72), so hash the exact
    // byte sequence as one concatenation.
    uint8_t digest[32];
    {
        std::vector<uint8_t> sha_input;
        sha_input.reserve(40 + payload_.size());
        sha_input.insert(sha_input.end(), wire.begin(), wire.begin() + 40);
        sha_input.insert(sha_input.end(), payload_.begin(), payload_.end());
        sha256_bytes(sha_input.data(), sha_input.size(), digest);
    }
    std::memcpy(wire.data() + 40, digest, 32);

    if (stats != nullptr) {
        stats->elements     = static_cast<uint32_t>(elements_);
        stats->blocks       = raw ? 0u : blocks_;
        stats->bits_used    = cfg_.bits;
        stats->min_block_bits = min_bits_;
        stats->max_block_bits = max_bits_;
        stats->raw          = raw;
        stats->dither       = cfg_.dither;
        stats->ef_blocks    = ef_blocks_;
        stats->direct_blocks = direct_blocks_;
        stats->exact_blocks = exact_blocks_;
        stats->raw_bytes    = static_cast<uint64_t>(elements_) * sizeof(float);
        stats->wire_bytes   = wire.size();
        stats->memory_ratio = stats->raw_bytes == 0
                                  ? 0.0
                                  : static_cast<double>(stats->wire_bytes) /
                                        static_cast<double>(stats->raw_bytes);
        stats->max_abs_residual = max_residual_;
        stats->residual_bound =
            static_cast<double>(max_step_) * static_cast<double>(cfg_.decay) *
            (cfg_.dither ? 0.75 : 0.5);
        stats->residual_bound_satisfied =
            max_residual_ <= stats->residual_bound * (1.0 + kBoundSlack) + 1e-9;
        stats->cumulative_error = cumulative_error_;
        stats->cumulative_error_bound =
            kv_ec_cumulative_error_bound(cfg_, max_step_, elements_);
        stats->status = KvEcStatus::Ok;
    }

    finished_ = true;
    return KvEcStatus::Ok;
}

// -----------------------------------------------------------------------------
// Streaming decoder
// -----------------------------------------------------------------------------

KvEcStreamDecoder::KvEcStreamDecoder() = default;

KvEcStatus KvEcStreamDecoder::init(const uint8_t * wire, size_t wire_len) {
    wire_ = nullptr;
    wire_len_ = 0;
    pos_ = 0;
    blocks_ = 0;
    elements_ = 0;
    emitted_ = 0;
    next_block_ = 0;
    block_size_ = 0;
    bits_ = 0;
    raw_ = false;
    initialized_ = false;
    last_block_bits_ = 0;
    last_block_mode_ = 0;

    if (wire == nullptr) {
        return KvEcStatus::InvalidArgument;
    }
    if (wire_len < kKvEcHeaderBytes) {
        return KvEcStatus::TruncatedWire;
    }
    if (std::memcmp(wire, kMagic, 4) != 0) {
        return KvEcStatus::BadMagic;
    }
    if (read_u16(wire + 4) != kWireVersion) {
        return KvEcStatus::UnsupportedVersion;
    }
    const uint8_t flags = wire[6];
    if ((flags & static_cast<uint8_t>(~kKnownFlags)) != 0) {
        return KvEcStatus::MalformedPayload;
    }
    const uint8_t bits = wire[7];
    if (bits < kKvEcMinBits || bits > kKvEcMaxBits) {
        return KvEcStatus::InvalidBitWidth;
    }
    const uint32_t block_size = read_u32(wire + 8);
    if (block_size == 0 || block_size > kKvEcMaxBlockSize) {
        return KvEcStatus::MalformedPayload;
    }
    const uint32_t nblocks = read_u32(wire + 12);
    const uint32_t elements = read_u32(wire + 16);
    if (elements == 0 || elements > kKvEcMaxElements) {
        return KvEcStatus::MalformedPayload;
    }
    const float gain = read_f32(wire + 20);
    const float decay = read_f32(wire + 24);
    if (!std::isfinite(gain) || gain < 0.0f || gain > 2.0f ||
        !std::isfinite(decay) || decay <= 0.0f || decay > 1.0f) {
        return KvEcStatus::MalformedPayload;
    }
    const uint32_t payload_bytes = read_u32(wire + 28);
    const bool raw = (flags & kFlagRaw) != 0;

    if (raw) {
        if (nblocks != 0) {
            return KvEcStatus::MalformedPayload;
        }
        if (static_cast<uint64_t>(elements) * sizeof(float) != payload_bytes) {
            return KvEcStatus::MalformedPayload;
        }
    } else {
        const uint64_t expected_blocks =
            (static_cast<uint64_t>(elements) + block_size - 1) / block_size;
        if (expected_blocks != nblocks || nblocks == 0) {
            return KvEcStatus::MalformedPayload;
        }
        // Every block record carries at least 8 header bytes.
        if (static_cast<uint64_t>(nblocks) * 8u > payload_bytes) {
            return KvEcStatus::MalformedPayload;
        }
    }

    const size_t available = wire_len - kKvEcHeaderBytes;
    if (available < payload_bytes) {
        return KvEcStatus::TruncatedWire;
    }
    if (available > payload_bytes) {
        return KvEcStatus::MalformedPayload;
    }

    const uint8_t * payload = wire + kKvEcHeaderBytes;
    const uint64_t checksum = fnv1a64(
        fnv1a64(kFnvOffsetBasis, wire, 32), payload, payload_bytes);
    uint64_t stored = 0;
    for (int i = 0; i < 8; ++i) {
        stored |= static_cast<uint64_t>(wire[32 + i]) << (8 * i);
    }
    if (checksum != stored) {
        return KvEcStatus::ChecksumMismatch;
    }

    uint8_t digest[32];
    {
        std::vector<uint8_t> sha_input;
        sha_input.reserve(40 + payload_bytes);
        sha_input.insert(sha_input.end(), wire, wire + 40);
        sha_input.insert(sha_input.end(), payload, payload + payload_bytes);
        sha256_bytes(sha_input.data(), sha_input.size(), digest);
    }
    if (std::memcmp(digest, wire + 40, 32) != 0) {
        return KvEcStatus::DigestMismatch;
    }

    wire_ = wire;
    wire_len_ = wire_len;
    pos_ = kKvEcHeaderBytes;
    blocks_ = nblocks;
    elements_ = elements;
    block_size_ = block_size;
    bits_ = bits;
    raw_ = raw;
    initialized_ = true;
    return KvEcStatus::Ok;
}

bool KvEcStreamDecoder::done() const {
    if (!initialized_) {
        return false;
    }
    return raw_ ? emitted_ == elements_ : next_block_ >= blocks_;
}

KvEcStatus KvEcStreamDecoder::next_block(std::vector<float> & out) {
    out.clear();
    if (!initialized_) {
        return KvEcStatus::InvalidArgument;
    }
    if (raw_) {
        if (emitted_ != 0) {
            return KvEcStatus::NoMoreBlocks;
        }
        out.resize(elements_);
        for (uint32_t i = 0; i < elements_; ++i) {
            const float v = read_f32(wire_ + kKvEcHeaderBytes + 4u * i);
            if (!std::isfinite(v)) {
                out.clear();
                return KvEcStatus::MalformedPayload;
            }
            out[i] = v;
        }
        emitted_ = elements_;
        return KvEcStatus::Ok;
    }
    if (next_block_ >= blocks_) {
        return KvEcStatus::NoMoreBlocks;
    }

    const size_t p = pos_;
    if (p + 8 > wire_len_) {
        return KvEcStatus::MalformedPayload;
    }
    const uint8_t mode = wire_[p];
    const uint8_t bits = wire_[p + 1];
    const uint16_t reserved = read_u16(wire_ + p + 2);
    const float step = read_f32(wire_ + p + 4);
    if (mode != kKvEcBlockModeEf && mode != kKvEcBlockModeDirect) {
        return KvEcStatus::MalformedPayload;
    }
    if (bits < kKvEcMinBits || bits > kKvEcMaxBits || reserved != 0) {
        return KvEcStatus::MalformedPayload;
    }
    if (!std::isfinite(step) || step <= 0.0f) {
        return KvEcStatus::MalformedPayload;
    }
    const size_t bytes = packed_bytes(block_size_, bits);
    if (p + 8 + bytes > wire_len_) {
        return KvEcStatus::MalformedPayload;
    }

    std::vector<uint16_t> codes(block_size_);
    unpack_codes(wire_ + p + 8, bytes, block_size_, bits, codes.data());
    const int64_t half = (static_cast<int64_t>(1) << (bits - 1)) - 1;
    for (uint32_t i = 0; i < block_size_; ++i) {
        if (static_cast<int64_t>(codes[i]) > 2 * half) {
            return KvEcStatus::MalformedPayload;
        }
    }

    const uint32_t remaining = elements_ - emitted_;
    const uint32_t count = std::min(block_size_, remaining);
    out.resize(count);
    for (uint32_t i = 0; i < count; ++i) {
        const int64_t signed_code = static_cast<int64_t>(codes[i]) - half;
        const float v = static_cast<float>(static_cast<double>(signed_code) *
                                           static_cast<double>(step));
        if (!std::isfinite(v)) {
            out.clear();
            return KvEcStatus::MalformedPayload;
        }
        out[i] = v;
    }

    pos_ = p + 8 + bytes;
    emitted_ += count;
    ++next_block_;
    last_block_bits_ = bits;
    last_block_mode_ = mode;
    if (next_block_ == blocks_ && pos_ != wire_len_) {
        out.clear();
        return KvEcStatus::MalformedPayload;
    }
    return KvEcStatus::Ok;
}

// -----------------------------------------------------------------------------
// One-shot API
// -----------------------------------------------------------------------------

KvEcStatus kv_ec_encode(const float * data, size_t n, const KvEcConfig & cfg,
                        std::vector<uint8_t> & wire, KvEcStats * stats) {
    wire.clear();
    if (stats != nullptr) {
        *stats = KvEcStats{};
    }
    if (!kv_ec_config_valid(cfg)) {
        if (stats != nullptr) stats->status = KvEcStatus::InvalidConfig;
        return KvEcStatus::InvalidConfig;
    }
    if (n == 0) {
        if (stats != nullptr) stats->status = KvEcStatus::EmptyInput;
        return KvEcStatus::EmptyInput;
    }
    if (n > kKvEcMaxElements) {
        if (stats != nullptr) stats->status = KvEcStatus::ShapeMismatch;
        return KvEcStatus::ShapeMismatch;
    }
    if (data == nullptr) {
        if (stats != nullptr) stats->status = KvEcStatus::InvalidArgument;
        return KvEcStatus::InvalidArgument;
    }
    if (!all_finite(data, n)) {
        if (stats != nullptr) stats->status = KvEcStatus::NonFiniteInput;
        return KvEcStatus::NonFiniteInput;
    }

    KvEcStreamEncoder enc;
    KvEcStatus s = enc.init(cfg);
    if (s != KvEcStatus::Ok) {
        if (stats != nullptr) stats->status = s;
        return s;
    }
    for (size_t off = 0; off < n; off += cfg.block_size) {
        const size_t count = std::min<size_t>(cfg.block_size, n - off);
        s = enc.push_block(data + off, count);
        if (s != KvEcStatus::Ok) {
            if (stats != nullptr) stats->status = s;
            return s;
        }
    }
    s = enc.finish(wire, stats);
    if (s != KvEcStatus::Ok) {
        if (stats != nullptr) stats->status = s;
        return s;
    }
    if (stats == nullptr) {
        return KvEcStatus::Ok;
    }

    std::vector<float> back;
    s = kv_ec_decode(wire.data(), wire.size(), back, nullptr);
    if (s != KvEcStatus::Ok) {
        stats->status = s;
        return s;
    }
    const std::vector<float> ref(data, data + n);
    stats->rel_frobenius_error = rel_frobenius(ref, back);
    double mae = 0.0;
    double max_ae = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double d = std::fabs(static_cast<double>(ref[i]) -
                                   static_cast<double>(back[i]));
        mae += d;
        max_ae = std::max(max_ae, d);
    }
    stats->mae = mae / static_cast<double>(n);
    stats->max_abs_error = max_ae;

    std::vector<float> naive;
    KvEcStats naive_stats;
    if (kv_ec_naive_quantize(data, n, cfg, naive, &naive_stats) == KvEcStatus::Ok) {
        stats->naive_rel_frobenius_error = rel_frobenius(ref, naive);
    } else {
        stats->naive_rel_frobenius_error =
            std::numeric_limits<double>::quiet_NaN();
    }
    return KvEcStatus::Ok;
}

KvEcStatus kv_ec_decode(const uint8_t * wire, size_t wire_len,
                        std::vector<float> & out, KvEcStats * stats) {
    out.clear();
    if (stats != nullptr) {
        *stats = KvEcStats{};
    }
    KvEcStreamDecoder dec;
    KvEcStatus s = dec.init(wire, wire_len);
    if (s != KvEcStatus::Ok) {
        if (stats != nullptr) stats->status = s;
        return s;
    }
    std::vector<float> block;
    uint8_t min_bits = 0;
    uint8_t max_bits = 0;
    uint32_t ef_blocks = 0;
    uint32_t direct_blocks = 0;
    while (true) {
        s = dec.next_block(block);
        if (s == KvEcStatus::NoMoreBlocks) {
            break;
        }
        if (s != KvEcStatus::Ok) {
            out.clear();
            if (stats != nullptr) stats->status = s;
            return s;
        }
        out.insert(out.end(), block.begin(), block.end());
        const uint8_t b = dec.last_block_bits();
        min_bits = min_bits == 0 ? b : std::min(min_bits, b);
        max_bits = std::max(max_bits, b);
        if (dec.last_block_mode() == kKvEcBlockModeEf) {
            ++ef_blocks;
        } else {
            ++direct_blocks;
        }
    }
    if (stats != nullptr) {
        stats->elements = dec.element_count();
        stats->blocks = dec.block_count();
        stats->bits_used = dec.bits();
        stats->min_block_bits = min_bits;
        stats->max_block_bits = max_bits;
        stats->raw = dec.raw();
        stats->ef_blocks = ef_blocks;
        stats->direct_blocks = direct_blocks;
        stats->raw_bytes = static_cast<uint64_t>(stats->elements) * sizeof(float);
        stats->wire_bytes = wire_len;
        stats->memory_ratio = stats->raw_bytes == 0
                                  ? 0.0
                                  : static_cast<double>(stats->wire_bytes) /
                                        static_cast<double>(stats->raw_bytes);
        stats->status = KvEcStatus::Ok;
    }
    return KvEcStatus::Ok;
}

KvEcStatus kv_ec_naive_quantize(const float * data, size_t n,
                               const KvEcConfig & cfg,
                               std::vector<float> & out,
                               KvEcStats * stats) {
    out.clear();
    if (stats != nullptr) {
        *stats = KvEcStats{};
    }
    KvEcConfig control = cfg;
    control.gain = 0.0f;
    control.auto_fallback = false;
    std::vector<uint8_t> wire;
    const KvEcStatus s = kv_ec_encode(data, n, control, wire, nullptr);
    if (s != KvEcStatus::Ok) {
        if (stats != nullptr) stats->status = s;
        return s;
    }
    return kv_ec_decode(wire.data(), wire.size(), out, stats);
}

KvEcStatus kv_ec_select_bits(const float * data, size_t n,
                             const KvEcConfig & cfg,
                             const uint8_t * ladder, size_t ladder_len,
                             double max_rel_error,
                             uint8_t & bits_out,
                             KvEcStats * stats) {
    bits_out = 0;
    if (stats != nullptr) {
        *stats = KvEcStats{};
    }
    if (!kv_ec_config_valid(cfg) || ladder == nullptr || ladder_len == 0) {
        return KvEcStatus::InvalidConfig;
    }
    if (!std::isfinite(max_rel_error) || max_rel_error < 0.0) {
        return KvEcStatus::InvalidConfig;
    }
    if (data == nullptr) {
        return KvEcStatus::InvalidArgument;
    }
    if (n == 0) {
        return KvEcStatus::EmptyInput;
    }
    if (!all_finite(data, n)) {
        return KvEcStatus::NonFiniteInput;
    }

    bool found = false;
    uint8_t best = 0;
    for (size_t i = 0; i < ladder_len; ++i) {
        const uint8_t b = ladder[i];
        if (b < kKvEcMinBits || b > kKvEcMaxBits) {
            continue;
        }
        if (found && b >= best) {
            continue;
        }
        KvEcConfig trial = cfg;
        trial.bits = b;
        double rel = 0.0;
        if (encode_rel_error(data, n, trial, rel) != KvEcStatus::Ok) {
            continue;
        }
        if (rel <= max_rel_error && (!found || b < best)) {
            best = b;
            found = true;
        }
    }
    if (!found) {
        if (stats != nullptr) {
            stats->status = KvEcStatus::ErrorBudgetUnsatisfiable;
        }
        return KvEcStatus::ErrorBudgetUnsatisfiable;
    }
    KvEcConfig chosen = cfg;
    chosen.bits = best;
    std::vector<uint8_t> wire;
    const KvEcStatus s = kv_ec_encode(data, n, chosen, wire, stats);
    if (s != KvEcStatus::Ok) {
        return s;
    }
    bits_out = best;
    return KvEcStatus::Ok;
}

// -----------------------------------------------------------------------------
// Receipt
// -----------------------------------------------------------------------------

KvEcReceipt kv_ec_receipt(const std::vector<uint8_t> & wire,
                          const KvEcStats & stats) {
    KvEcReceipt r;
    r.elements = stats.elements;
    r.blocks = stats.blocks;
    r.bits_used = stats.bits_used;
    r.ef_blocks = stats.ef_blocks;
    r.direct_blocks = stats.direct_blocks;
    r.exact_blocks = stats.exact_blocks;
    r.raw = stats.raw;
    r.wire_bytes = wire.size();
    r.rel_frobenius_error = stats.rel_frobenius_error;
    r.max_abs_residual = stats.max_abs_residual;
    sha256_bytes(wire.empty() ? nullptr : wire.data(), wire.size(), r.digest);
    return r;
}

std::string kv_ec_digest_hex(const uint8_t digest[32]) {
    static const char * kHex = "0123456789abcdef";
    std::string s;
    s.reserve(64);
    for (int i = 0; i < 32; ++i) {
        s.push_back(kHex[(digest[i] >> 4) & 0x0F]);
        s.push_back(kHex[digest[i] & 0x0F]);
    }
    return s;
}

std::string kv_ec_receipt_canonical(const KvEcReceipt & receipt) {
    char buf[512];
    std::snprintf(
        buf, sizeof(buf),
        "kvec|elements=%u|blocks=%u|bits=%u|ef=%u|direct=%u|exact=%u|raw=%d|"
        "wire=%llu|relfe=%.9g|resmax=%.9g|sha256=%s",
        receipt.elements, receipt.blocks, static_cast<unsigned>(receipt.bits_used),
        receipt.ef_blocks, receipt.direct_blocks, receipt.exact_blocks,
        receipt.raw ? 1 : 0,
        static_cast<unsigned long long>(receipt.wire_bytes),
        receipt.rel_frobenius_error, receipt.max_abs_residual,
        kv_ec_digest_hex(receipt.digest).c_str());
    return std::string(buf);
}

} // namespace kvec
} // namespace cyber_llama
