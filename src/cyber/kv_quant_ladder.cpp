// Clean-room classical KV quantization ladder: normalized Hadamard rotation +
// per-block scalar quantization (symmetric/asymmetric/custom codebook), bit
// packing, self-describing fail-closed wire format, and error accounting.
//
// Purely classical CPU code on the C++17 standard library. Deterministic:
// identical inputs produce bit-identical wire bytes. No quantum claim.

#include "cyber_llama/kv_quant_ladder.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>

namespace cyber_llama {
namespace kvquant {

namespace {

// --- wire constants ----------------------------------------------------------

constexpr uint8_t  kMagic[4]        = { 'K', 'V', 'Q', 'L' };
constexpr uint16_t kWireVersion     = 1;
constexpr uint8_t  kFlagRotated     = 1u << 0;
constexpr uint8_t  kFlagAsymmetric  = 1u << 1;
constexpr uint8_t  kFlagRaw         = 1u << 2;
constexpr uint8_t  kFlagCodebook    = 1u << 3;
constexpr uint8_t  kKnownFlags      = kFlagRotated | kFlagAsymmetric | kFlagRaw | kFlagCodebook;
constexpr uint32_t kMaxBlockSize    = 4096;
constexpr uint8_t  kMinBits         = 2;
constexpr uint8_t  kMaxBits         = 16;
constexpr size_t   kMaxElements     = 64ULL * 1024ULL * 1024ULL; // 64M floats = 256 MiB
constexpr double   kNormEps         = 1e-30;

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

uint64_t wire_checksum(const uint8_t * header32, const std::vector<uint8_t> & payload) {
    uint64_t h = fnv1a64(kFnvOffsetBasis, header32, 32);
    return fnv1a64(h, payload.data(), payload.size());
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

// --- helpers -----------------------------------------------------------------

bool is_pow2(uint32_t v) { return v != 0 && (v & (v - 1u)) == 0; }

bool all_finite(const float * p, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(p[i])) {
            return false;
        }
    }
    return true;
}

size_t packed_bytes(uint32_t block_size, uint8_t bits) {
    return (static_cast<size_t>(block_size) * bits + 7u) / 8u;
}

// In-place normalized fast Walsh-Hadamard transform. Orthogonal (self-inverse).
void fwht_normalized_scalar(std::vector<double> & v) {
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
    for (double & x : v) {
        x *= inv;
    }
}

// Dispatch the unnormalized Walsh-Hadamard butterfly through spectral_kernels
// (AVX2/FMA or scalar oracle selected by kernel), then apply the same
// 1/sqrt(N) normalization as the historical scalar path. Supported block sizes
// are power-of-two 8..4096; anything else (or a rejected transform) uses the
// exact historical double-precision scalar implementation.
void fwht_normalized(std::vector<double> & v,
                     spectral_kernels::Kernel kernel,
                     std::vector<float> & scratch) {
    const size_t n = v.size();
    const bool supported =
        n >= spectral_kernels::kMinFwhtBlock &&
        n <= spectral_kernels::kMaxFwhtBlock &&
        (n & (n - 1u)) == 0u && scratch.size() >= n;
    if (supported) {
        for (size_t i = 0; i < n; ++i) {
            scratch[i] = static_cast<float>(v[i]);
        }
        spectral_kernels::DispatchReceipt receipt;
        const spectral_kernels::SpectralStatus st = spectral_kernels::fwht(
            scratch.data(), scratch.data(), n, static_cast<uint32_t>(n),
            /*normalize=*/false, kernel, &receipt);
        if (st == spectral_kernels::SpectralStatus::Ok) {
            const double inv = 1.0 / std::sqrt(static_cast<double>(n));
            for (size_t i = 0; i < n; ++i) {
                v[i] = static_cast<double>(scratch[i]) * inv;
            }
            return;
        }
    }
    fwht_normalized_scalar(v);
}

// Packs `bits`-wide codes LSB-first.
void pack_codes(std::vector<uint8_t> & out, const std::vector<uint16_t> & codes, uint8_t bits) {
    uint32_t acc = 0;
    int nbits = 0;
    for (uint16_t code : codes) {
        acc |= static_cast<uint32_t>(code) << nbits;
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

bool unpack_codes(const uint8_t * p, size_t len, uint32_t count, uint8_t bits,
                  std::vector<uint16_t> & codes) {
    codes.assign(count, 0);
    uint32_t acc = 0;
    int nbits = 0;
    size_t pos = 0;
    const uint32_t mask = (1u << bits) - 1u;
    for (uint32_t i = 0; i < count; ++i) {
        while (nbits < bits) {
            if (pos >= len) {
                return false;
            }
            acc |= static_cast<uint32_t>(p[pos++]) << nbits;
            nbits += 8;
        }
        codes[i] = static_cast<uint16_t>(acc & mask);
        acc >>= bits;
        nbits -= bits;
    }
    return true;
}

KvQuantStatus validate_config(const KvQuantConfig & cfg) {
    if (cfg.block_size == 0 || cfg.block_size > kMaxBlockSize) {
        return KvQuantStatus::InvalidArgument;
    }
    if (cfg.rotate && !is_pow2(cfg.block_size)) {
        return KvQuantStatus::InvalidArgument;
    }
    if (!cfg.lossless_raw && (cfg.bits < kMinBits || cfg.bits > kMaxBits)) {
        return KvQuantStatus::InvalidBitWidth;
    }
    if (!cfg.codebook.empty()) {
        if (cfg.mode != KvQuantMode::Symmetric) {
            return KvQuantStatus::InvalidArgument;
        }
        const size_t levels = size_t(1) << (cfg.lossless_raw ? kMaxBits : cfg.bits);
        if (cfg.codebook.size() < 2 || cfg.codebook.size() > levels) {
            return KvQuantStatus::InvalidArgument;
        }
        for (float v : cfg.codebook) {
            if (!std::isfinite(v)) {
                return KvQuantStatus::InvalidArgument;
            }
        }
    }
    return KvQuantStatus::Ok;
}

void fill_common_stats(KvQuantStats & st, uint32_t elements, uint32_t blocks,
                       uint8_t bits, bool rotated, bool asymmetric, bool lossless,
                       uint64_t wire_bytes) {
    st.elements = elements;
    st.blocks = blocks;
    st.bits_used = bits;
    st.rotated = rotated;
    st.asymmetric = asymmetric;
    st.lossless = lossless;
    st.raw_bytes = static_cast<uint64_t>(elements) * sizeof(float);
    st.wire_bytes = wire_bytes;
    st.memory_ratio = st.raw_bytes == 0
                          ? 0.0
                          : static_cast<double>(wire_bytes) / static_cast<double>(st.raw_bytes);
}

} // namespace

// -----------------------------------------------------------------------------
// Public surface
// -----------------------------------------------------------------------------

const char * kv_quant_status_reason(KvQuantStatus status) {
    switch (status) {
        case KvQuantStatus::Ok:                       return "OK";
        case KvQuantStatus::InvalidArgument:          return "NODATA:invalid-argument";
        case KvQuantStatus::ShapeMismatch:            return "NODATA:shape-mismatch";
        case KvQuantStatus::NonFiniteInput:           return "NODATA:nonfinite-input";
        case KvQuantStatus::InvalidBitWidth:          return "NODATA:invalid-bit-width";
        case KvQuantStatus::TruncatedWire:            return "NODATA:truncated-wire";
        case KvQuantStatus::BadMagic:                 return "NODATA:bad-magic";
        case KvQuantStatus::UnsupportedVersion:       return "NODATA:unsupported-version";
        case KvQuantStatus::ChecksumMismatch:         return "NODATA:checksum-mismatch";
        case KvQuantStatus::MalformedPayload:         return "NODATA:malformed-payload";
        case KvQuantStatus::ErrorBudgetUnsatisfiable: return "NODATA:error-budget-unsatisfiable";
    }
    return "NODATA:unknown-status";
}

bool kv_quant_config_valid(const KvQuantConfig & cfg) {
    return validate_config(cfg) == KvQuantStatus::Ok;
}

size_t kv_quant_block_count(size_t elements, uint32_t block_size) {
    if (block_size == 0) {
        return 0;
    }
    return (elements + block_size - 1) / block_size;
}

KvQuantStatus kv_quant_encode(const float * data, size_t n, const KvQuantConfig & cfg,
                              std::vector<uint8_t> & wire, KvQuantStats * stats) {
    return kv_quant_encode_with_kernel(data, n, cfg,
                                       spectral_kernels::Kernel::Auto,
                                       wire, stats);
}

KvQuantStatus kv_quant_encode_with_kernel(const float * data, size_t n,
                                          const KvQuantConfig & cfg,
                                          spectral_kernels::Kernel kernel,
                                          std::vector<uint8_t> & wire,
                                          KvQuantStats * stats) {
    if (stats != nullptr) {
        *stats = KvQuantStats{};
    }
    wire.clear();

    const KvQuantStatus cfg_status = validate_config(cfg);
    if (cfg_status != KvQuantStatus::Ok) {
        if (stats != nullptr) stats->status = cfg_status;
        return cfg_status;
    }
    if (n == 0) {
        if (stats != nullptr) stats->status = KvQuantStatus::ShapeMismatch;
        return KvQuantStatus::ShapeMismatch;
    }
    if (n > kMaxElements) {
        if (stats != nullptr) stats->status = KvQuantStatus::ShapeMismatch;
        return KvQuantStatus::ShapeMismatch;
    }
    if (data == nullptr) {
        if (stats != nullptr) stats->status = KvQuantStatus::InvalidArgument;
        return KvQuantStatus::InvalidArgument;
    }
    if (!all_finite(data, n)) {
        if (stats != nullptr) stats->status = KvQuantStatus::NonFiniteInput;
        return KvQuantStatus::NonFiniteInput;
    }

    if (n > static_cast<size_t>(std::numeric_limits<uint32_t>::max())) {
        if (stats != nullptr) stats->status = KvQuantStatus::ShapeMismatch;
        return KvQuantStatus::ShapeMismatch;
    }

    const uint32_t elements  = static_cast<uint32_t>(n);
    const uint32_t bs        = cfg.block_size;
    const uint32_t nblocks   = static_cast<uint32_t>(kv_quant_block_count(n, bs));
    const bool     raw       = cfg.lossless_raw;
    const bool     use_cb    = !raw && !cfg.codebook.empty();
    const bool     asym      = !raw && cfg.mode == KvQuantMode::Asymmetric;

    std::vector<uint8_t> payload;
    payload.reserve(n * sizeof(float));

    double sum_sq_err = 0.0;
    double sum_sq_ref = 0.0;
    double sum_abs_err = 0.0;
    double max_abs_err = 0.0;

    if (raw) {
        for (size_t i = 0; i < n; ++i) {
            push_f32(payload, data[i]);
        }
    } else {
        const uint32_t qmax_sym = (1u << (cfg.bits - 1)) - 1u;
        const uint32_t qmax_asym = (1u << cfg.bits) - 1u;

        if (use_cb) {
            push_u16(payload, static_cast<uint16_t>(cfg.codebook.size()));
            for (float level : cfg.codebook) {
                push_f32(payload, level);
            }
        }

        std::vector<double> block(bs);
        std::vector<double> recon(bs);
        std::vector<float> wht_scratch(bs, 0.0f);
        std::vector<uint16_t> codes(bs);

        for (uint32_t b = 0; b < nblocks; ++b) {
            const size_t base  = static_cast<size_t>(b) * bs;
            const uint32_t cnt = static_cast<uint32_t>(std::min<size_t>(bs, n - base));

            for (uint32_t i = 0; i < bs; ++i) {
                block[i] = i < cnt ? static_cast<double>(data[base + i]) : 0.0;
            }
            if (cfg.rotate) {
                fwht_normalized(block, kernel, wht_scratch);
            }

            // Without a rotation the padding is never reconstructed, so range
            // the block over the real values only. With a rotation the whole
            // padded block participates in the orthogonal transform.
            const uint32_t range_n = cfg.rotate ? bs : cnt;
            double mn = block[0];
            double mx = block[0];
            double maxabs = std::fabs(block[0]);
            for (uint32_t i = 1; i < range_n; ++i) {
                mn = std::min(mn, block[i]);
                mx = std::max(mx, block[i]);
                maxabs = std::max(maxabs, std::fabs(block[i]));
            }

            double scale = 0.0;
            double offset = 0.0;

            if (use_cb) {
                scale = maxabs;
                if (scale > 0.0) {
                    for (uint32_t i = 0; i < bs; ++i) {
                        const double x = block[i] / scale;
                        size_t best = 0;
                        double best_d = std::numeric_limits<double>::infinity();
                        for (size_t k = 0; k < cfg.codebook.size(); ++k) {
                            const double d = std::fabs(x - static_cast<double>(cfg.codebook[k]));
                            if (d < best_d) {
                                best_d = d;
                                best = k;
                            }
                        }
                        codes[i] = static_cast<uint16_t>(best);
                    }
                } else {
                    std::fill(codes.begin(), codes.end(), static_cast<uint16_t>(0));
                }
                push_f32(payload, static_cast<float>(scale));
                for (uint32_t i = 0; i < bs; ++i) {
                    recon[i] = static_cast<double>(cfg.codebook[codes[i]]) * scale;
                }
            } else if (asym) {
                offset = mn;
                scale = (mx - mn) / static_cast<double>(qmax_asym);
                if (scale > 0.0) {
                    for (uint32_t i = 0; i < bs; ++i) {
                        const double q = std::nearbyint((block[i] - offset) / scale);
                        const long clamped = std::max(0L, std::min(static_cast<long>(qmax_asym),
                                                                 static_cast<long>(q)));
                        codes[i] = static_cast<uint16_t>(clamped);
                    }
                } else {
                    std::fill(codes.begin(), codes.end(), static_cast<uint16_t>(0));
                }
                push_f32(payload, static_cast<float>(scale));
                push_f32(payload, static_cast<float>(offset));
                for (uint32_t i = 0; i < bs; ++i) {
                    recon[i] = static_cast<double>(codes[i]) * scale + offset;
                }
            } else {
                scale = maxabs / static_cast<double>(qmax_sym);
                if (scale > 0.0) {
                    for (uint32_t i = 0; i < bs; ++i) {
                        const double q = std::nearbyint(block[i] / scale);
                        const long clamped = std::max(-static_cast<long>(qmax_sym),
                                                      std::min(static_cast<long>(qmax_sym),
                                                               static_cast<long>(q)));
                        codes[i] = static_cast<uint16_t>(clamped + static_cast<long>(qmax_sym));
                    }
                } else {
                    std::fill(codes.begin(), codes.end(),
                              static_cast<uint16_t>(qmax_sym));
                }
                push_f32(payload, static_cast<float>(scale));
                for (uint32_t i = 0; i < bs; ++i) {
                    recon[i] = (static_cast<double>(codes[i]) - static_cast<double>(qmax_sym)) * scale;
                }
            }

            pack_codes(payload, codes, cfg.bits);

            if (cfg.rotate) {
                fwht_normalized(recon, kernel, wht_scratch); // self-inverse
            }
            for (uint32_t i = 0; i < cnt; ++i) {
                const double ref = static_cast<double>(data[base + i]);
                const double err = recon[i] - ref;
                sum_sq_err += err * err;
                sum_sq_ref += ref * ref;
                sum_abs_err += std::fabs(err);
                max_abs_err = std::max(max_abs_err, std::fabs(err));
            }
        }
    }

    // Header.
    wire.assign(kKvQuantHeaderBytes, 0u);
    std::memcpy(wire.data(), kMagic, 4);
    wire[4] = static_cast<uint8_t>(kWireVersion & 0xFFu);
    wire[5] = static_cast<uint8_t>((kWireVersion >> 8) & 0xFFu);
    uint8_t flags = 0;
    if (!raw && cfg.rotate)   flags |= kFlagRotated;
    if (asym)                flags |= kFlagAsymmetric;
    if (raw)                 flags |= kFlagRaw;
    if (use_cb)              flags |= kFlagCodebook;
    wire[6] = flags;
    wire[7] = raw ? 0u : cfg.bits;
    write_u32(wire.data() + 8, bs);
    write_u32(wire.data() + 12, elements);
    write_u32(wire.data() + 16, nblocks);
    write_u32(wire.data() + 20, 0u);
    write_u64(wire.data() + 24, static_cast<uint64_t>(payload.size()));
    write_u64(wire.data() + 32, wire_checksum(wire.data(), payload));
    wire.insert(wire.end(), payload.begin(), payload.end());

    if (stats != nullptr) {
        fill_common_stats(*stats, elements, nblocks, raw ? 0u : cfg.bits,
                          !raw && cfg.rotate, asym, raw,
                          static_cast<uint64_t>(wire.size()));
        if (!raw) {
            stats->rel_frobenius_error =
                std::sqrt(sum_sq_err) / std::max(std::sqrt(sum_sq_ref), kNormEps);
            stats->mae = sum_abs_err / static_cast<double>(n);
            stats->max_abs_error = max_abs_err;
        }
        stats->status = KvQuantStatus::Ok;
    }
    return KvQuantStatus::Ok;
}

KvQuantStatus kv_quant_decode(const uint8_t * wire, size_t wire_len,
                              std::vector<float> & out,
                              KvQuantStats * stats) {
    return kv_quant_decode_with_kernel(wire, wire_len,
                                       spectral_kernels::Kernel::Auto,
                                       out, stats);
}

KvQuantStatus kv_quant_decode_with_kernel(const uint8_t * wire, size_t wire_len,
                                          spectral_kernels::Kernel kernel,
                                          std::vector<float> & out,
                                          KvQuantStats * stats) {
    if (stats != nullptr) {
        *stats = KvQuantStats{};
    }
    out.clear();

    if (wire == nullptr || wire_len < kKvQuantHeaderBytes) {
        if (stats != nullptr) stats->status = KvQuantStatus::TruncatedWire;
        return KvQuantStatus::TruncatedWire;
    }
    if (std::memcmp(wire, kMagic, 4) != 0) {
        if (stats != nullptr) stats->status = KvQuantStatus::BadMagic;
        return KvQuantStatus::BadMagic;
    }
    const uint16_t version = read_u16(wire + 4);
    if (version != kWireVersion) {
        if (stats != nullptr) stats->status = KvQuantStatus::UnsupportedVersion;
        return KvQuantStatus::UnsupportedVersion;
    }
    const uint8_t flags = wire[6];
    if ((flags & static_cast<uint8_t>(~kKnownFlags)) != 0u) {
        if (stats != nullptr) stats->status = KvQuantStatus::MalformedPayload;
        return KvQuantStatus::MalformedPayload;
    }
    const bool raw      = (flags & kFlagRaw) != 0;
    const bool rotated  = (flags & kFlagRotated) != 0;
    const bool asym     = (flags & kFlagAsymmetric) != 0;
    const bool use_cb   = (flags & kFlagCodebook) != 0;
    const uint8_t bits  = wire[7];
    const uint32_t bs   = read_u32(wire + 8);
    const uint32_t elements = read_u32(wire + 12);
    const uint32_t nblocks  = read_u32(wire + 16);
    const uint64_t payload_bytes = read_u64(wire + 24);

    if (bs == 0 || bs > kMaxBlockSize) {
        if (stats != nullptr) stats->status = KvQuantStatus::InvalidArgument;
        return KvQuantStatus::InvalidArgument;
    }
    if (rotated && !is_pow2(bs)) {
        if (stats != nullptr) stats->status = KvQuantStatus::MalformedPayload;
        return KvQuantStatus::MalformedPayload;
    }
    if (elements == 0 || elements > kMaxElements) {
        if (stats != nullptr) stats->status = KvQuantStatus::ShapeMismatch;
        return KvQuantStatus::ShapeMismatch;
    }
    const uint32_t expected_blocks = static_cast<uint32_t>(kv_quant_block_count(elements, bs));
    if (nblocks != expected_blocks) {
        if (stats != nullptr) stats->status = KvQuantStatus::ShapeMismatch;
        return KvQuantStatus::ShapeMismatch;
    }
    const uint64_t available = static_cast<uint64_t>(wire_len - kKvQuantHeaderBytes);
    if (payload_bytes > available) {
        if (stats != nullptr) stats->status = KvQuantStatus::TruncatedWire;
        return KvQuantStatus::TruncatedWire;
    }
    if (payload_bytes != available) {
        if (stats != nullptr) stats->status = KvQuantStatus::MalformedPayload;
        return KvQuantStatus::MalformedPayload;
    }
    const uint8_t * payload = wire + kKvQuantHeaderBytes;
    const uint64_t computed = fnv1a64(fnv1a64(kFnvOffsetBasis, wire, 32), payload, available);
    if (read_u64(wire + 32) != computed) {
        if (stats != nullptr) stats->status = KvQuantStatus::ChecksumMismatch;
        return KvQuantStatus::ChecksumMismatch;
    }

    std::vector<float> result;
    if (raw) {
        if (bits != 0 || use_cb || asym || payload_bytes != static_cast<uint64_t>(elements) * 4u) {
            if (stats != nullptr) stats->status = KvQuantStatus::MalformedPayload;
            return KvQuantStatus::MalformedPayload;
        }
        result.resize(elements);
        for (uint32_t i = 0; i < elements; ++i) {
            const float v = read_f32(payload + static_cast<size_t>(i) * 4u);
            if (!std::isfinite(v)) {
                if (stats != nullptr) stats->status = KvQuantStatus::MalformedPayload;
                return KvQuantStatus::MalformedPayload;
            }
            result[i] = v;
        }
    } else {
        if (bits < kMinBits || bits > kMaxBits) {
            if (stats != nullptr) stats->status = KvQuantStatus::InvalidBitWidth;
            return KvQuantStatus::InvalidBitWidth;
        }
        if (use_cb && asym) {
            if (stats != nullptr) stats->status = KvQuantStatus::MalformedPayload;
            return KvQuantStatus::MalformedPayload;
        }

        size_t pos = 0;
        std::vector<float> codebook;
        if (use_cb) {
            if (available < 2u) {
                if (stats != nullptr) stats->status = KvQuantStatus::TruncatedWire;
                return KvQuantStatus::TruncatedWire;
            }
            const uint16_t count = read_u16(payload);
            pos = 2;
            const size_t max_levels = size_t(1) << bits;
            if (count < 2 || count > max_levels ||
                static_cast<uint64_t>(pos) + static_cast<uint64_t>(count) * 4u > available) {
                if (stats != nullptr) stats->status = KvQuantStatus::MalformedPayload;
                return KvQuantStatus::MalformedPayload;
            }
            codebook.resize(count);
            for (uint16_t i = 0; i < count; ++i) {
                codebook[i] = read_f32(payload + pos);
                pos += 4;
                if (!std::isfinite(codebook[i])) {
                    if (stats != nullptr) stats->status = KvQuantStatus::MalformedPayload;
                    return KvQuantStatus::MalformedPayload;
                }
            }
        }

        const size_t code_bytes = packed_bytes(bs, bits);
        const size_t per_block = 4u + (asym ? 4u : 0u) + code_bytes;
        const uint64_t expected_payload =
            static_cast<uint64_t>(pos) + static_cast<uint64_t>(per_block) * nblocks;
        if (expected_payload != payload_bytes) {
            if (stats != nullptr) stats->status = KvQuantStatus::MalformedPayload;
            return KvQuantStatus::MalformedPayload;
        }

        const uint32_t qmax_sym  = (1u << (bits - 1)) - 1u;
        const uint32_t qmax_asym = (1u << bits) - 1u;

        result.resize(elements);
        std::vector<double> block(bs);
        std::vector<float> wht_scratch(bs, 0.0f);
        std::vector<uint16_t> codes;

        for (uint32_t b = 0; b < nblocks; ++b) {
            const float scale_f = read_f32(payload + pos);
            pos += 4;
            float offset_f = 0.0f;
            if (asym) {
                offset_f = read_f32(payload + pos);
                pos += 4;
            }
            const double scale = static_cast<double>(scale_f);
            const double offset = static_cast<double>(offset_f);
            if (!std::isfinite(scale) || scale < 0.0 || !std::isfinite(offset)) {
                if (stats != nullptr) stats->status = KvQuantStatus::MalformedPayload;
                return KvQuantStatus::MalformedPayload;
            }
            if (!unpack_codes(payload + pos, code_bytes, bs, bits, codes)) {
                if (stats != nullptr) stats->status = KvQuantStatus::TruncatedWire;
                return KvQuantStatus::TruncatedWire;
            }
            pos += code_bytes;

            for (uint32_t i = 0; i < bs; ++i) {
                const uint32_t code = codes[i];
                if (use_cb) {
                    if (code >= codebook.size()) {
                        if (stats != nullptr) stats->status = KvQuantStatus::MalformedPayload;
                        return KvQuantStatus::MalformedPayload;
                    }
                    block[i] = static_cast<double>(codebook[code]) * scale;
                } else if (asym) {
                    if (code > qmax_asym) {
                        if (stats != nullptr) stats->status = KvQuantStatus::MalformedPayload;
                        return KvQuantStatus::MalformedPayload;
                    }
                    block[i] = static_cast<double>(code) * scale + offset;
                } else {
                    if (code > 2u * qmax_sym) {
                        if (stats != nullptr) stats->status = KvQuantStatus::MalformedPayload;
                        return KvQuantStatus::MalformedPayload;
                    }
                    block[i] = (static_cast<double>(code) - static_cast<double>(qmax_sym)) * scale;
                }
            }
            if (rotated) {
                fwht_normalized(block, kernel, wht_scratch);
            }
            const size_t base = static_cast<size_t>(b) * bs;
            const uint32_t cnt = static_cast<uint32_t>(std::min<size_t>(bs, elements - base));
            for (uint32_t i = 0; i < cnt; ++i) {
                const float v = static_cast<float>(block[i]);
                if (!std::isfinite(v)) {
                    if (stats != nullptr) stats->status = KvQuantStatus::MalformedPayload;
                    return KvQuantStatus::MalformedPayload;
                }
                result[base + i] = v;
            }
        }
    }

    out.swap(result);
    if (stats != nullptr) {
        fill_common_stats(*stats, elements, nblocks, raw ? 0u : bits, rotated, asym, raw,
                          static_cast<uint64_t>(wire_len));
        stats->status = KvQuantStatus::Ok;
    }
    return KvQuantStatus::Ok;
}

KvQuantStatus kv_quant_select_bits(const float * data, size_t n,
                                   const KvQuantConfig & cfg,
                                   const uint8_t * ladder, size_t ladder_len,
                                   double max_rel_error,
                                   uint8_t & bits_out,
                                   KvQuantStats * stats) {
    bits_out = 0;
    if (stats != nullptr) {
        *stats = KvQuantStats{};
    }
    if (ladder == nullptr || ladder_len == 0 || !std::isfinite(max_rel_error) ||
        max_rel_error < 0.0) {
        if (stats != nullptr) stats->status = KvQuantStatus::InvalidArgument;
        return KvQuantStatus::InvalidArgument;
    }

    std::vector<uint8_t> candidates(ladder, ladder + ladder_len);
    std::sort(candidates.begin(), candidates.end());
    candidates.erase(std::unique(candidates.begin(), candidates.end()), candidates.end());

    KvQuantConfig c = cfg;
    c.lossless_raw = false;

    for (uint8_t bits : candidates) {
        if (bits < kMinBits || bits > kMaxBits) {
            continue;
        }
        c.bits = bits;
        std::vector<uint8_t> wire;
        KvQuantStats st;
        const KvQuantStatus s = kv_quant_encode(data, n, c, wire, &st);
        if (s != KvQuantStatus::Ok) {
            if (stats != nullptr) *stats = st;
            return s;
        }
        if (st.rel_frobenius_error <= max_rel_error) {
            bits_out = bits;
            if (stats != nullptr) *stats = st;
            return KvQuantStatus::Ok;
        }
    }
    if (stats != nullptr) stats->status = KvQuantStatus::ErrorBudgetUnsatisfiable;
    return KvQuantStatus::ErrorBudgetUnsatisfiable;
}

KvQuantReceipt kv_quant_receipt(const std::vector<uint8_t> & wire,
                                const KvQuantStats & stats) {
    KvQuantReceipt r;
    r.elements = stats.elements;
    r.blocks = stats.blocks;
    r.bits_used = stats.bits_used;
    r.rotated = stats.rotated;
    r.asymmetric = stats.asymmetric;
    r.lossless = stats.lossless;
    r.wire_bytes = stats.wire_bytes;
    r.rel_frobenius_error = stats.rel_frobenius_error;
    sha256_bytes(wire.data(), wire.size(), r.digest);
    return r;
}

std::string kv_quant_digest_hex(const uint8_t digest[32]) {
    static const char * hex = "0123456789abcdef";
    std::string s;
    s.reserve(64);
    for (int i = 0; i < 32; ++i) {
        s.push_back(hex[(digest[i] >> 4) & 0x0Fu]);
        s.push_back(hex[digest[i] & 0x0Fu]);
    }
    return s;
}

std::string kv_quant_receipt_canonical(const KvQuantReceipt & receipt) {
    char buf[256];
    std::snprintf(buf, sizeof(buf),
                  "kvq-receipt/v1|elements=%u|blocks=%u|bits=%u|rot=%d|asym=%d|lossless=%d|"
                  "wire=%llu|relfe=%.9g|sha256=%s",
                  static_cast<unsigned>(receipt.elements),
                  static_cast<unsigned>(receipt.blocks),
                  static_cast<unsigned>(receipt.bits_used),
                  receipt.rotated ? 1 : 0,
                  receipt.asymmetric ? 1 : 0,
                  receipt.lossless ? 1 : 0,
                  static_cast<unsigned long long>(receipt.wire_bytes),
                  receipt.rel_frobenius_error,
                  kv_quant_digest_hex(receipt.digest).c_str());
    return std::string(buf);
}

} // namespace kvquant
} // namespace cyber_llama
