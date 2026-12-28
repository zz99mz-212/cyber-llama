// Clean-room deterministic sequence-predictive KV codec.
//
// Classical CPU code only: causal predictors, Hadamard rotation, symmetric
// block quantization, optional across-head low-rank residuals, keyframe resets
// and exact escapes. See the header for the wire format and the guarantees.
//
// This file is self-contained: it implements its own SHA-256 so the codec has
// no dependency on another module's hash utility.

#include "cyber_llama/kv_delta_codec.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <sstream>
#include <iomanip>
#include <locale>
#include <utility>

namespace cyber_llama {
namespace kvdelta {
namespace {

using u8  = uint8_t;
using u16 = uint16_t;
using u32 = uint32_t;
using u64 = uint64_t;

constexpr u8 kMagic[4] = {'K', 'V', 'D', 'C'};
constexpr u8 kVersion = 1;

// Container flags.
constexpr u8 kFlagRotate        = 1u << 0;
constexpr u8 kFlagAdaptPredict  = 1u << 1;
constexpr u8 kFlagAdaptBits    = 1u << 2;
constexpr u8 kFlagLowRank      = 1u << 3;
constexpr u8 kFlagLossless     = 1u << 4;
constexpr u8 kFlagIntegerExact = 1u << 5;

constexpr u64 kMaxWireBytes = 1ULL << 32; // hard guard, not a target

// -----------------------------------------------------------------------------
// Small endian helpers (explicit, host independent)
// -----------------------------------------------------------------------------

void put_u8(std::vector<u8> & v, u8 x) { v.push_back(x); }

void put_u16(std::vector<u8> & v, u16 x) {
    v.push_back(static_cast<u8>(x & 0xffu));
    v.push_back(static_cast<u8>((x >> 8) & 0xffu));
}

void put_u32(std::vector<u8> & v, u32 x) {
    v.push_back(static_cast<u8>(x & 0xffu));
    v.push_back(static_cast<u8>((x >> 8) & 0xffu));
    v.push_back(static_cast<u8>((x >> 16) & 0xffu));
    v.push_back(static_cast<u8>((x >> 24) & 0xffu));
}

void put_f32(std::vector<u8> & v, float x) {
    u32 bits = 0;
    std::memcpy(&bits, &x, sizeof(bits));
    put_u32(v, bits);
}

bool read_u8(const u8 * p, size_t len, size_t & off, u8 & out) {
    if (off + 1 > len) return false;
    out = p[off++];
    return true;
}

bool read_u16(const u8 * p, size_t len, size_t & off, u16 & out) {
    if (off + 2 > len) return false;
    out = static_cast<u16>(p[off]) | static_cast<u16>(p[off + 1]) << 8;
    off += 2;
    return true;
}

bool read_u32(const u8 * p, size_t len, size_t & off, u32 & out) {
    if (off + 4 > len) return false;
    out = static_cast<u32>(p[off]) | static_cast<u32>(p[off + 1]) << 8 |
          static_cast<u32>(p[off + 2]) << 16 | static_cast<u32>(p[off + 3]) << 24;
    off += 4;
    return true;
}

bool read_f32(const u8 * p, size_t len, size_t & off, float & out) {
    u32 bits = 0;
    if (!read_u32(p, len, off, bits)) return false;
    std::memcpy(&out, &bits, sizeof(out));
    return true;
}

// FNV-1a 32 bit, used for the per-frame checksum.
u32 fnv1a32(const u8 * data, size_t len, u32 seed = 2166136261u) {
    u32 h = seed;
    for (size_t i = 0; i < len; ++i) {
        h ^= static_cast<u32>(data[i]);
        h *= 16777619u;
    }
    return h;
}

// -----------------------------------------------------------------------------
// SHA-256 (self-contained)
// -----------------------------------------------------------------------------

inline u32 rotr(u32 x, unsigned n) { return (x >> n) | (x << (32 - n)); }

void sha256_compress(u32 state[8], const u8 block[64]) {
    static const u32 k[64] = {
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
        0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u};

    u32 w[64];
    for (int i = 0; i < 16; ++i) {
        w[i] = static_cast<u32>(block[4 * i]) << 24 |
               static_cast<u32>(block[4 * i + 1]) << 16 |
               static_cast<u32>(block[4 * i + 2]) << 8 |
               static_cast<u32>(block[4 * i + 3]);
    }
    for (int i = 16; i < 64; ++i) {
        const u32 s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
        const u32 s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }

    u32 a = state[0], b = state[1], c = state[2], d = state[3];
    u32 e = state[4], f = state[5], g = state[6], h = state[7];
    for (int i = 0; i < 64; ++i) {
        const u32 s1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
        const u32 ch = (e & f) ^ (~e & g);
        const u32 t1 = h + s1 + ch + k[i] + w[i];
        const u32 s0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
        const u32 maj = (a & b) ^ (a & c) ^ (b & c);
        const u32 t2 = s0 + maj;
        h = g; g = f; f = e; e = d + t1;
        d = c; c = b; b = a; a = t1 + t2;
    }
    state[0] += a; state[1] += b; state[2] += c; state[3] += d;
    state[4] += e; state[5] += f; state[6] += g; state[7] += h;
}

void sha256(const u8 * data, size_t len, u8 out[32]) {
    u32 state[8] = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
                    0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};
    size_t off = 0;
    for (; off + 64 <= len; off += 64) sha256_compress(state, data + off);

    u8 tail[128] = {};
    const size_t rem = len - off;
    if (rem > 0) std::memcpy(tail, data + off, rem);
    tail[rem] = 0x80;
    const size_t tail_len = (rem + 9 <= 64) ? 64 : 128;
    const u64 bit_len = static_cast<u64>(len) * 8ull;
    for (int i = 0; i < 8; ++i) {
        tail[tail_len - 1 - static_cast<size_t>(i)] = static_cast<u8>((bit_len >> (8 * i)) & 0xffu);
    }
    sha256_compress(state, tail);
    if (tail_len == 128) sha256_compress(state, tail + 64);

    for (int i = 0; i < 8; ++i) {
        out[4 * i]     = static_cast<u8>((state[i] >> 24) & 0xffu);
        out[4 * i + 1] = static_cast<u8>((state[i] >> 16) & 0xffu);
        out[4 * i + 2] = static_cast<u8>((state[i] >> 8) & 0xffu);
        out[4 * i + 3] = static_cast<u8>(state[i] & 0xffu);
    }
}

// -----------------------------------------------------------------------------
// Numeric helpers
// -----------------------------------------------------------------------------

bool is_pow2(u32 x) { return x != 0 && (x & (x - 1)) == 0; }

double mean_square(const std::vector<float> & v) {
    if (v.empty()) return 0.0;
    double s = 0.0;
    for (float x : v) s += static_cast<double>(x) * static_cast<double>(x);
    return s / static_cast<double>(v.size());
}

bool all_finite(const float * p, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(p[i])) return false;
    }
    return true;
}

bool integral_i16(const float * p, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        const float x = p[i];
        if (!std::isfinite(x) || std::floor(x) != x) return false;
        if (x < -32768.0f || x > 32767.0f) return false;
    }
    return true;
}

// In-place normalized Hadamard transform; `v.size()` must be a power of two.
void hadamard(std::vector<float> & v) {
    const size_t n = v.size();
    if (!is_pow2(static_cast<u32>(n))) return;
    for (size_t len = 1; len < n; len <<= 1) {
        for (size_t i = 0; i < n; i += (len << 1)) {
            for (size_t j = 0; j < len; ++j) {
                const float a = v[i + j];
                const float b = v[i + j + len];
                v[i + j] = a + b;
                v[i + j + len] = a - b;
            }
        }
    }
    const float s = 1.0f / std::sqrt(static_cast<float>(n));
    for (float & x : v) x *= s;
}

u32 ceil_div_u32(u32 a, u32 b) { return b == 0 ? 0 : (a + b - 1) / b; }

size_t packed_bytes(u32 count, u8 bits) {
    return (static_cast<size_t>(count) * bits + 7) / 8;
}

// -----------------------------------------------------------------------------
// Block quantization (symmetric, optional rotation)
// -----------------------------------------------------------------------------

struct QuantResult {
    std::vector<u8> bytes;
    std::vector<float> reconstructed;
    double sse = 0.0;
    double max_abs = 0.0;
};

void pack_codes(const std::vector<u32> & codes, u8 bits, std::vector<u8> & out) {
    u32 acc = 0;
    unsigned acc_bits = 0;
    for (u32 c : codes) {
        acc |= (c & ((1u << bits) - 1u)) << acc_bits;
        acc_bits += bits;
        while (acc_bits >= 8) {
            out.push_back(static_cast<u8>(acc & 0xffu));
            acc >>= 8;
            acc_bits -= 8;
        }
    }
    if (acc_bits > 0) out.push_back(static_cast<u8>(acc & 0xffu));
}

bool unpack_codes(const u8 * p, size_t len, size_t & off, u32 count, u8 bits,
                  std::vector<u32> & codes) {
    const size_t need = packed_bytes(count, bits);
    if (off + need > len) return false;
    codes.assign(count, 0);
    u32 acc = 0;
    unsigned acc_bits = 0;
    size_t pos = off;
    const u32 mask = (1u << bits) - 1u;
    for (u32 i = 0; i < count; ++i) {
        while (acc_bits < bits) {
            acc |= static_cast<u32>(p[pos++]) << acc_bits;
            acc_bits += 8;
        }
        codes[i] = acc & mask;
        acc >>= bits;
        acc_bits -= bits;
    }
    off += need;
    return true;
}

bool quantize_blocks(const float * data, u32 n, u32 block_size, u8 bits, bool rotate,
                     QuantResult & out) {
    if (n == 0 || block_size == 0 || bits < kKvDeltaMinBits || bits > kKvDeltaMaxBits) {
        return false;
    }
    if (rotate && !is_pow2(block_size)) return false;

    out = QuantResult{};
    out.reconstructed.assign(n, 0.0f);
    const u32 half = (1u << (bits - 1)) - 1u;
    const u32 blocks = ceil_div_u32(n, block_size);

    for (u32 b = 0; b < blocks; ++b) {
        const u32 base = b * block_size;
        const u32 count = std::min(block_size, n - base);

        std::vector<float> block(block_size, 0.0f);
        for (u32 i = 0; i < count; ++i) block[i] = data[base + i];
        if (rotate) hadamard(block);

        float max_abs = 0.0f;
        for (float x : block) max_abs = std::max(max_abs, std::fabs(x));
        if (!std::isfinite(max_abs)) return false;

        const float scale = max_abs > 0.0f ? max_abs / static_cast<float>(half) : 0.0f;
        put_f32(out.bytes, scale);

        std::vector<u32> codes(block_size, 0);
        for (u32 i = 0; i < block_size; ++i) {
            long q = 0;
            if (scale > 0.0f) {
                const double x = static_cast<double>(block[i]) / static_cast<double>(scale);
                if (x >= static_cast<double>(half)) q = half;
                else if (x <= -static_cast<double>(half)) q = -static_cast<long>(half);
                else q = std::lround(x);
            }
            const long signed_code = std::max<long>(-static_cast<long>(half),
                                                   std::min<long>(static_cast<long>(half), q));
            codes[i] = static_cast<u32>(signed_code + static_cast<long>(half));
        }
        pack_codes(codes, bits, out.bytes);

        std::vector<float> recon(block_size, 0.0f);
        for (u32 i = 0; i < block_size; ++i) {
            const long signed_code = static_cast<long>(codes[i]) - static_cast<long>(half);
            recon[i] = static_cast<float>(signed_code) * scale;
        }
        if (rotate) hadamard(recon);
        for (u32 i = 0; i < count; ++i) {
            out.reconstructed[base + i] = recon[i];
            const double d = static_cast<double>(data[base + i]) - static_cast<double>(recon[i]);
            out.sse += d * d;
            out.max_abs = std::max(out.max_abs, std::fabs(d));
        }
    }
    return true;
}

bool dequantize_blocks(const u8 * p, size_t len, size_t & off, u32 n, u32 block_size,
                       u8 bits, bool rotate, std::vector<float> & out) {
    if (n == 0 || block_size == 0 || bits < kKvDeltaMinBits || bits > kKvDeltaMaxBits) {
        return false;
    }
    if (rotate && !is_pow2(block_size)) return false;
    out.assign(n, 0.0f);
    const u32 half = (1u << (bits - 1)) - 1u;
    const u32 blocks = ceil_div_u32(n, block_size);
    for (u32 b = 0; b < blocks; ++b) {
        const u32 base = b * block_size;
        const u32 count = std::min(block_size, n - base);
        float scale = 0.0f;
        if (!read_f32(p, len, off, scale)) return false;
        if (!std::isfinite(scale) || scale < 0.0f) return false;
        std::vector<u32> codes;
        if (!unpack_codes(p, len, off, block_size, bits, codes)) return false;
        std::vector<float> recon(block_size, 0.0f);
        for (u32 i = 0; i < block_size; ++i) {
            const long signed_code = static_cast<long>(codes[i]) - static_cast<long>(half);
            recon[i] = static_cast<float>(signed_code) * scale;
        }
        if (rotate) hadamard(recon);
        for (u32 i = 0; i < count; ++i) out[base + i] = recon[i];
    }
    return true;
}

// -----------------------------------------------------------------------------
// Predictors
// -----------------------------------------------------------------------------

struct PredictorState {
    std::vector<float> prev1;
    std::vector<float> prev2;
    std::vector<float> ema;
    bool have_prev1 = false;
    bool have_prev2 = false;
    bool have_ema = false;
};

void predict_row(KvDeltaPredictor p, const PredictorState & st, u32 width,
                 float ar1_coeff, std::vector<float> & pred) {
    pred.assign(width, 0.0f);
    switch (p) {
        case KvDeltaPredictor::None:
            break;
        case KvDeltaPredictor::Ema:
            if (st.have_ema) pred = st.ema;
            break;
        case KvDeltaPredictor::Ar1:
            if (st.have_prev1) {
                for (u32 i = 0; i < width; ++i) pred[i] = ar1_coeff * st.prev1[i];
            }
            break;
        case KvDeltaPredictor::LinearExtrapolation:
            if (st.have_prev2) {
                for (u32 i = 0; i < width; ++i) pred[i] = 2.0f * st.prev1[i] - st.prev2[i];
            } else if (st.have_prev1) {
                pred = st.prev1;
            }
            break;
    }
}

void observe_row(const float * row, u32 width, float ema_alpha, PredictorState & st) {
    if (st.have_prev1) {
        st.prev2 = st.prev1;
        st.have_prev2 = true;
    }
    st.prev1.assign(row, row + width);
    st.have_prev1 = true;
    if (!st.have_ema) {
        st.ema.assign(row, row + width);
        st.have_ema = true;
    } else {
        for (u32 i = 0; i < width; ++i) {
            st.ema[i] = ema_alpha * row[i] + (1.0f - ema_alpha) * st.ema[i];
        }
    }
}

void reset_predictor(const float * row, u32 width, PredictorState & st) {
    st.prev1.assign(row, row + width);
    st.prev2.clear();
    st.ema.assign(row, row + width);
    st.have_prev1 = true;
    st.have_prev2 = false;
    st.have_ema = true;
}

u8 choose_bits(double residual_rms, double row_rms, const KvDeltaConfig & cfg) {
    if (!cfg.adaptive_bits) {
        return std::max(cfg.min_bits, std::min(cfg.max_bits, cfg.base_bits));
    }
    if (residual_rms <= 0.0) return cfg.min_bits;
    const double target_abs = std::max(cfg.target_rel_error * std::max(row_rms, 1e-12), 1e-30);
    const double need = std::log2(residual_rms / target_abs);
    int bits = static_cast<int>(std::ceil(need));
    bits = std::max<int>(cfg.min_bits, std::min<int>(cfg.max_bits, bits));
    return static_cast<u8>(bits);
}

// -----------------------------------------------------------------------------
// Optional across-head low-rank residual factors
// -----------------------------------------------------------------------------

void normalize(std::vector<float> & v) {
    double n2 = 0.0;
    for (float x : v) n2 += static_cast<double>(x) * static_cast<double>(x);
    const double n = std::sqrt(n2);
    if (n <= 0.0) return;
    const float inv = static_cast<float>(1.0 / n);
    for (float & x : v) x *= inv;
}

// Greedy deterministic rank-r approximation of M (h x d). Factors satisfy
// U (h x r) * V (r x d) ~= M. Fixed power-iteration count, fixed seeding.
void low_rank_factors(const std::vector<float> & m, u32 h, u32 d, u8 rank,
                      std::vector<float> & u_out, std::vector<float> & v_out) {
    std::vector<double> r(m.begin(), m.end());
    u_out.assign(static_cast<size_t>(h) * rank, 0.0f);
    v_out.assign(static_cast<size_t>(rank) * d, 0.0f);

    for (u8 k = 0; k < rank; ++k) {
        // Seed v with the largest-norm column of the deflated residual.
        u32 best_d = 0;
        double best_norm = -1.0;
        for (u32 j = 0; j < d; ++j) {
            double s = 0.0;
            for (u32 i = 0; i < h; ++i) s += r[static_cast<size_t>(i) * d + j] * r[static_cast<size_t>(i) * d + j];
            if (s > best_norm) { best_norm = s; best_d = j; }
        }
        if (best_norm <= 0.0) break;

        std::vector<float> v(d, 0.0f);
        v[best_d] = 1.0f;
        std::vector<float> u(h, 0.0f);
        for (int iter = 0; iter < 8; ++iter) {
            for (u32 i = 0; i < h; ++i) {
                double s = 0.0;
                for (u32 j = 0; j < d; ++j) s += r[static_cast<size_t>(i) * d + j] * v[j];
                u[i] = static_cast<float>(s);
            }
            normalize(u);
            for (u32 j = 0; j < d; ++j) {
                double s = 0.0;
                for (u32 i = 0; i < h; ++i) s += r[static_cast<size_t>(i) * d + j] * u[i];
                v[j] = static_cast<float>(s);
            }
            normalize(v);
        }
        double sigma = 0.0;
        for (u32 i = 0; i < h; ++i) {
            double s = 0.0;
            for (u32 j = 0; j < d; ++j) s += r[static_cast<size_t>(i) * d + j] * v[j];
            sigma += static_cast<double>(u[i]) * s;
        }
        const float mag = static_cast<float>(std::sqrt(std::fabs(sigma)));
        const float sign = sigma < 0.0 ? -1.0f : 1.0f;
        for (u32 i = 0; i < h; ++i) u_out[static_cast<size_t>(i) * rank + k] = u[i] * mag;
        for (u32 j = 0; j < d; ++j) v_out[static_cast<size_t>(k) * d + j] = sign * mag * v[j];
        // Deflate.
        for (u32 i = 0; i < h; ++i) {
            for (u32 j = 0; j < d; ++j) {
                r[static_cast<size_t>(i) * d + j] -= sigma * static_cast<double>(u[i]) * v[j];
            }
        }
    }
}

void low_rank_reconstruct(const std::vector<float> & u, const std::vector<float> & v,
                          u32 h, u32 d, u8 rank, std::vector<float> & out) {
    out.assign(static_cast<size_t>(h) * d, 0.0f);
    for (u32 i = 0; i < h; ++i) {
        for (u32 j = 0; j < d; ++j) {
            double s = 0.0;
            for (u8 k = 0; k < rank; ++k) {
                s += static_cast<double>(u[static_cast<size_t>(i) * rank + k]) *
                     static_cast<double>(v[static_cast<size_t>(k) * d + j]);
            }
            out[static_cast<size_t>(i) * d + j] = static_cast<float>(s);
        }
    }
}

// -----------------------------------------------------------------------------
// Frame encoding helpers
// -----------------------------------------------------------------------------

struct FrameInfo {
    KvDeltaFrameKind kind = KvDeltaFrameKind::Keyframe;
    KvDeltaPredictor predictor = KvDeltaPredictor::None;
    KvDeltaFrameMode mode = KvDeltaFrameMode::BlockQuant;
    u8 bits = 0;
};

void append_frame(std::vector<u8> & frames, const FrameInfo & info, u32 elements,
                  const std::vector<u8> & payload) {
    std::vector<u8> hdr;
    put_u8(hdr, static_cast<u8>(info.kind));
    put_u8(hdr, static_cast<u8>(info.predictor));
    put_u8(hdr, static_cast<u8>(info.mode));
    put_u8(hdr, info.bits);
    put_u32(hdr, static_cast<u32>(payload.size()));
    put_u32(hdr, elements);
    const u32 sum = fnv1a32(hdr.data(), hdr.size());
    const u32 sum2 = fnv1a32(payload.data(), payload.size(), sum);
    put_u32(hdr, sum2);
    frames.insert(frames.end(), hdr.begin(), hdr.end());
    frames.insert(frames.end(), payload.begin(), payload.end());
}

// Encodes one residual/row vector into a frame payload. Returns the chosen mode
// and the reconstructed vector.
KvDeltaStatus encode_vector(const float * values, u32 n, const KvDeltaConfig & cfg,
                            u8 bits, bool allow_low_rank, u8 low_rank_rank,
                            bool allow_integer_exact,
                            KvDeltaFrameMode & mode_out, std::vector<u8> & payload,
                            std::vector<float> & recon) {
    payload.clear();
    recon.assign(n, 0.0f);

    // Exact integer escape.
    if (allow_integer_exact && cfg.integer_exact && integral_i16(values, n)) {
        mode_out = KvDeltaFrameMode::ExactI16;
        payload.reserve(static_cast<size_t>(n) * 2);
        for (u32 i = 0; i < n; ++i) {
            const int v = static_cast<int>(values[i]);
            put_u16(payload, static_cast<u16>(static_cast<int16_t>(v)));
        }
        recon.assign(values, values + n);
        return KvDeltaStatus::Ok;
    }

    QuantResult q;
    if (!quantize_blocks(values, n, cfg.block_size, bits, cfg.rotate, q)) {
        return KvDeltaStatus::Overflow;
    }
    mode_out = KvDeltaFrameMode::BlockQuant;
    payload = q.bytes;
    recon = q.reconstructed;
    double best_sse = q.sse;

    if (allow_low_rank && low_rank_rank > 0 && cfg.head_dim > 0 &&
        n % cfg.head_dim == 0) {
        const u32 h = n / cfg.head_dim;
        const u32 d = cfg.head_dim;
        const u8 rank = static_cast<u8>(std::min<u32>(low_rank_rank, std::min(h, d)));
        if (rank > 0) {
            std::vector<float> u, v;
            low_rank_factors(std::vector<float>(values, values + n), h, d, rank, u, v);
            QuantResult qu, qv;
            if (quantize_blocks(u.data(), static_cast<u32>(u.size()), cfg.block_size,
                                bits, false, qu) &&
                quantize_blocks(v.data(), static_cast<u32>(v.size()), cfg.block_size,
                                bits, false, qv)) {
                std::vector<float> lr;
                low_rank_reconstruct(qu.reconstructed, qv.reconstructed, h, d, rank, lr);
                double sse = 0.0;
                for (u32 i = 0; i < n; ++i) {
                    const double diff = static_cast<double>(values[i]) - static_cast<double>(lr[i]);
                    sse += diff * diff;
                }
                if (sse < best_sse) {
                    payload.clear();
                    put_u8(payload, rank);
                    put_u8(payload, 0);
                    put_u16(payload, 0);
                    put_u32(payload, ceil_div_u32(static_cast<u32>(u.size()), cfg.block_size));
                    put_u32(payload, ceil_div_u32(static_cast<u32>(v.size()), cfg.block_size));
                    payload.insert(payload.end(), qu.bytes.begin(), qu.bytes.end());
                    payload.insert(payload.end(), qv.bytes.begin(), qv.bytes.end());
                    recon = lr;
                    mode_out = KvDeltaFrameMode::LowRank;
                    best_sse = sse;
                }
            }
        }
    }
    (void)best_sse;
    return KvDeltaStatus::Ok;
}

KvDeltaStatus encode_exact(const float * values, u32 n, KvDeltaFrameMode & mode_out,
                           std::vector<u8> & payload, std::vector<float> & recon) {
    payload.clear();
    if (integral_i16(values, n)) {
        mode_out = KvDeltaFrameMode::ExactI16;
        payload.reserve(static_cast<size_t>(n) * 2);
        for (u32 i = 0; i < n; ++i) put_u16(payload, static_cast<u16>(static_cast<int16_t>(values[i])));
        recon.assign(values, values + n);
        return KvDeltaStatus::Ok;
    }
    mode_out = KvDeltaFrameMode::Raw32;
    payload.reserve(static_cast<size_t>(n) * 4);
    for (u32 i = 0; i < n; ++i) put_f32(payload, values[i]);
    recon.assign(values, values + n);
    return KvDeltaStatus::Ok;
}

double rel_error(const std::vector<float> & ref, const std::vector<float> & got) {
    double se = 0.0, sr = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double d = static_cast<double>(ref[i]) - static_cast<double>(got[i]);
        se += d * d;
        sr += static_cast<double>(ref[i]) * static_cast<double>(ref[i]);
    }
    return std::sqrt(se) / std::max(std::sqrt(sr), 1e-30);
}

bool decode_frame_payload(const FrameInfo & info, const u8 * payload, size_t payload_len,
                          const KvDeltaConfig & cfg, std::vector<float> & values) {
    const u32 n = cfg.row_width;
    switch (info.mode) {
        case KvDeltaFrameMode::BlockQuant: {
            size_t off = 0;
            if (!dequantize_blocks(payload, payload_len, off, n, cfg.block_size, info.bits,
                                   cfg.rotate, values)) {
                return false;
            }
            return off == payload_len;
        }
        case KvDeltaFrameMode::Raw32: {
            if (payload_len != static_cast<size_t>(n) * 4) return false;
            values.assign(n, 0.0f);
            size_t off = 0;
            for (u32 i = 0; i < n; ++i) {
                if (!read_f32(payload, payload_len, off, values[i])) return false;
            }
            return true;
        }
        case KvDeltaFrameMode::ExactI16: {
            if (payload_len != static_cast<size_t>(n) * 2) return false;
            values.assign(n, 0.0f);
            size_t off = 0;
            for (u32 i = 0; i < n; ++i) {
                u16 raw = 0;
                if (!read_u16(payload, payload_len, off, raw)) return false;
                values[i] = static_cast<float>(static_cast<int16_t>(raw));
            }
            return true;
        }
        case KvDeltaFrameMode::LowRank: {
            if (cfg.head_dim == 0 || n % cfg.head_dim != 0) return false;
            size_t off = 0;
            u8 rank = 0, reserved = 0;
            u16 reserved2 = 0;
            u32 u_blocks = 0, v_blocks = 0;
            if (!read_u8(payload, payload_len, off, rank) ||
                !read_u8(payload, payload_len, off, reserved) ||
                !read_u16(payload, payload_len, off, reserved2) ||
                !read_u32(payload, payload_len, off, u_blocks) ||
                !read_u32(payload, payload_len, off, v_blocks)) {
                return false;
            }
            if (rank == 0 || reserved != 0 || reserved2 != 0) return false;
            const u32 h = n / cfg.head_dim;
            const u32 d = cfg.head_dim;
            if (rank > h || rank > d) return false;
            const u32 u_len = h * rank;
            const u32 v_len = static_cast<u32>(rank) * d;
            if (u_blocks != ceil_div_u32(u_len, cfg.block_size) ||
                v_blocks != ceil_div_u32(v_len, cfg.block_size)) {
                return false;
            }
            std::vector<float> u, v;
            if (!dequantize_blocks(payload, payload_len, off, u_len, cfg.block_size,
                                   info.bits, false, u)) {
                return false;
            }
            if (!dequantize_blocks(payload, payload_len, off, v_len, cfg.block_size,
                                   info.bits, false, v)) {
                return false;
            }
            if (off != payload_len) return false;
            low_rank_reconstruct(u, v, h, d, rank, values);
            return true;
        }
    }
    return false;
}

// -----------------------------------------------------------------------------
// Container helpers
// -----------------------------------------------------------------------------

u8 container_flags(const KvDeltaConfig & cfg) {
    u8 f = 0;
    if (cfg.rotate) f |= kFlagRotate;
    if (cfg.adaptive_predictor) f |= kFlagAdaptPredict;
    if (cfg.adaptive_bits) f |= kFlagAdaptBits;
    if (cfg.allow_low_rank && cfg.low_rank > 0) f |= kFlagLowRank;
    if (cfg.lossless_fallback) f |= kFlagLossless;
    if (cfg.integer_exact) f |= kFlagIntegerExact;
    return f;
}

std::vector<u8> build_container(const KvDeltaConfig & cfg, u32 frame_count,
                               const std::vector<u8> & payload) {
    std::vector<u8> out;
    out.reserve(kKvDeltaHeaderBytes + payload.size() + kKvDeltaTrailerBytes);
    out.insert(out.end(), kMagic, kMagic + 4);
    put_u8(out, kVersion);
    put_u8(out, container_flags(cfg));
    put_u8(out, cfg.base_bits);
    put_u8(out, cfg.max_bits);
    put_u32(out, cfg.row_width);
    put_u32(out, frame_count);
    put_u32(out, cfg.block_size);
    put_u16(out, cfg.head_dim);
    put_u8(out, cfg.low_rank);
    put_u8(out, cfg.min_bits);
    put_u32(out, static_cast<u32>(payload.size()));
    put_u32(out, 0);
    put_f32(out, cfg.ema_alpha);
    put_f32(out, cfg.ar1_coeff);
    out.insert(out.end(), payload.begin(), payload.end());
    u8 digest[32];
    sha256(out.data(), out.size(), digest);
    out.insert(out.end(), digest, digest + 32);
    return out;
}

struct ParsedHeader {
    KvDeltaConfig cfg;
    u8 flags = 0;
    u32 frame_count = 0;
    u32 payload_bytes = 0;
};

KvDeltaStatus parse_header(const u8 * wire, size_t len, ParsedHeader & h) {
    if (len < kKvDeltaHeaderBytes + kKvDeltaTrailerBytes) return KvDeltaStatus::TruncatedWire;
    if (std::memcmp(wire, kMagic, 4) != 0) return KvDeltaStatus::BadMagic;
    size_t off = 4;
    u8 version = 0;
    if (!read_u8(wire, len, off, version)) return KvDeltaStatus::TruncatedWire;
    if (version != kVersion) return KvDeltaStatus::UnsupportedVersion;
    if (!read_u8(wire, len, off, h.flags)) return KvDeltaStatus::TruncatedWire;
    if (!read_u8(wire, len, off, h.cfg.base_bits)) return KvDeltaStatus::TruncatedWire;
    if (!read_u8(wire, len, off, h.cfg.max_bits)) return KvDeltaStatus::TruncatedWire;
    if (!read_u32(wire, len, off, h.cfg.row_width)) return KvDeltaStatus::TruncatedWire;
    if (!read_u32(wire, len, off, h.frame_count)) return KvDeltaStatus::TruncatedWire;
    if (!read_u32(wire, len, off, h.cfg.block_size)) return KvDeltaStatus::TruncatedWire;
    if (!read_u16(wire, len, off, h.cfg.head_dim)) return KvDeltaStatus::TruncatedWire;
    u8 low_rank = 0;
    if (!read_u8(wire, len, off, low_rank)) return KvDeltaStatus::TruncatedWire;
    h.cfg.low_rank = low_rank;
    if (!read_u8(wire, len, off, h.cfg.min_bits)) return KvDeltaStatus::TruncatedWire;
    if (!read_u32(wire, len, off, h.payload_bytes)) return KvDeltaStatus::TruncatedWire;
    u32 reserved = 0;
    if (!read_u32(wire, len, off, reserved)) return KvDeltaStatus::TruncatedWire;
    if (reserved != 0) return KvDeltaStatus::MalformedPayload;
    if (!read_f32(wire, len, off, h.cfg.ema_alpha)) return KvDeltaStatus::TruncatedWire;
    if (!read_f32(wire, len, off, h.cfg.ar1_coeff)) return KvDeltaStatus::TruncatedWire;
    h.cfg.rotate = (h.flags & kFlagRotate) != 0;
    h.cfg.adaptive_predictor = (h.flags & kFlagAdaptPredict) != 0;
    h.cfg.adaptive_bits = (h.flags & kFlagAdaptBits) != 0;
    h.cfg.allow_low_rank = (h.flags & kFlagLowRank) != 0;
    h.cfg.lossless_fallback = (h.flags & kFlagLossless) != 0;
    h.cfg.integer_exact = (h.flags & kFlagIntegerExact) != 0;
    h.cfg.keyframe_interval = 0;
    h.cfg.breach_min_rows = 0;
    h.cfg.keyframe_breach_ratio = 1.0;
    h.cfg.target_rel_error = 0.0;
    h.cfg.max_frame_rel_error = 0.0;
    // Decoder only needs the structural fields; validate those.
    if (h.cfg.row_width == 0 || h.cfg.row_width > kKvDeltaMaxRowWidth) {
        return KvDeltaStatus::MalformedPayload;
    }
    if (h.cfg.block_size == 0 || h.cfg.block_size > kKvDeltaMaxBlock) {
        return KvDeltaStatus::MalformedPayload;
    }
    if (h.cfg.min_bits < kKvDeltaMinBits || h.cfg.max_bits > kKvDeltaMaxBits ||
        h.cfg.min_bits > h.cfg.max_bits || h.cfg.base_bits < h.cfg.min_bits ||
        h.cfg.base_bits > h.cfg.max_bits) {
        return KvDeltaStatus::MalformedPayload;
    }
    if (h.cfg.head_dim != 0 && h.cfg.row_width % h.cfg.head_dim != 0) {
        return KvDeltaStatus::MalformedPayload;
    }
    if (h.cfg.low_rank > 0 && (h.cfg.head_dim == 0 || !h.cfg.allow_low_rank)) {
        return KvDeltaStatus::MalformedPayload;
    }
    if (h.cfg.rotate && !is_pow2(h.cfg.block_size)) return KvDeltaStatus::MalformedPayload;
    if (!std::isfinite(h.cfg.ema_alpha) || h.cfg.ema_alpha <= 0.0f ||
        h.cfg.ema_alpha > 1.0f || !std::isfinite(h.cfg.ar1_coeff)) {
        return KvDeltaStatus::MalformedPayload;
    }
    if (h.cfg.low_rank > 0) {
        const u32 heads = h.cfg.head_dim == 0 ? 0 : h.cfg.row_width / h.cfg.head_dim;
        if (h.cfg.low_rank > std::min<u32>(heads, h.cfg.head_dim)) {
            return KvDeltaStatus::MalformedPayload;
        }
    }
    if (static_cast<size_t>(h.payload_bytes) + kKvDeltaHeaderBytes + kKvDeltaTrailerBytes != len) {
        return KvDeltaStatus::TruncatedWire;
    }
    if (h.frame_count > kKvDeltaMaxRows) return KvDeltaStatus::MalformedPayload;
    return KvDeltaStatus::Ok;
}

KvDeltaStatus verify_digest(const u8 * wire, size_t len) {
    if (len < kKvDeltaTrailerBytes) return KvDeltaStatus::TruncatedWire;
    u8 digest[32];
    sha256(wire, len - kKvDeltaTrailerBytes, digest);
    if (std::memcmp(digest, wire + len - kKvDeltaTrailerBytes, 32) != 0) {
        return KvDeltaStatus::DigestMismatch;
    }
    return KvDeltaStatus::Ok;
}

void accumulate_error(const float * ref, const float * got, u32 n,
                      double & sum_sq_ref, double & sum_sq_err,
                      double & sum_abs, double & max_abs) {
    for (u32 i = 0; i < n; ++i) {
        const double r = static_cast<double>(ref[i]);
        const double g = static_cast<double>(got[i]);
        const double d = r - g;
        sum_sq_ref += r * r;
        sum_sq_err += d * d;
        sum_abs += std::fabs(d);
        max_abs = std::max(max_abs, std::fabs(d));
    }
}

double rms_of(const std::vector<float> & v) {
    return std::sqrt(mean_square(v));
}

} // namespace

// =============================================================================
// Public: status / names
// =============================================================================

const char * kv_delta_status_reason(KvDeltaStatus status) {
    switch (status) {
        case KvDeltaStatus::Ok: return "OK";
        case KvDeltaStatus::InvalidArgument: return "NODATA:invalid-argument";
        case KvDeltaStatus::InvalidConfig: return "NODATA:invalid-config";
        case KvDeltaStatus::ShapeMismatch: return "NODATA:shape-mismatch";
        case KvDeltaStatus::NonFiniteInput: return "NODATA:non-finite-input";
        case KvDeltaStatus::Overflow: return "NODATA:overflow";
        case KvDeltaStatus::EmptyInput: return "NODATA:empty-input";
        case KvDeltaStatus::TruncatedWire: return "RED:truncated";
        case KvDeltaStatus::BadMagic: return "RED:bad-magic";
        case KvDeltaStatus::UnsupportedVersion: return "RED:unsupported-version";
        case KvDeltaStatus::ChecksumMismatch: return "RED:checksum-mismatch";
        case KvDeltaStatus::DigestMismatch: return "RED:digest-mismatch";
        case KvDeltaStatus::MalformedPayload: return "RED:malformed-payload";
        case KvDeltaStatus::StreamClosed: return "NODATA:stream-closed";
        case KvDeltaStatus::NoMoreRows: return "NODATA:no-more-rows";
        case KvDeltaStatus::ErrorBudgetUnsatisfiable: return "NODATA:error-budget-unsatisfiable";
    }
    return "NODATA:unknown-status";
}

const char * kv_delta_predictor_name(KvDeltaPredictor predictor) {
    switch (predictor) {
        case KvDeltaPredictor::None: return "none";
        case KvDeltaPredictor::Ema: return "ema";
        case KvDeltaPredictor::Ar1: return "ar1";
        case KvDeltaPredictor::LinearExtrapolation: return "linear";
    }
    return "unknown";
}

// =============================================================================
// Public: config
// =============================================================================

bool kv_delta_config_valid(const KvDeltaConfig & cfg) {
    if (cfg.row_width == 0 || cfg.row_width > kKvDeltaMaxRowWidth) return false;
    if (cfg.block_size == 0 || cfg.block_size > kKvDeltaMaxBlock) return false;
    if (cfg.base_bits < kKvDeltaMinBits || cfg.base_bits > kKvDeltaMaxBits) return false;
    if (cfg.min_bits < kKvDeltaMinBits || cfg.max_bits > kKvDeltaMaxBits) return false;
    if (cfg.min_bits > cfg.base_bits || cfg.base_bits > cfg.max_bits) return false;
    if (cfg.head_dim != 0 && cfg.row_width % cfg.head_dim != 0) return false;
    const u32 heads = cfg.head_dim == 0 ? 0 : cfg.row_width / cfg.head_dim;
    if (cfg.low_rank > 0) {
        if (!cfg.allow_low_rank || cfg.head_dim == 0) return false;
        if (cfg.low_rank > std::min<u32>(heads, cfg.head_dim)) return false;
    }
    if (cfg.rotate && !is_pow2(cfg.block_size)) return false;
    if (!std::isfinite(cfg.target_rel_error) || cfg.target_rel_error < 0.0) return false;
    if (!std::isfinite(cfg.max_frame_rel_error) || cfg.max_frame_rel_error < 0.0) return false;
    if (!std::isfinite(cfg.keyframe_breach_ratio) || cfg.keyframe_breach_ratio <= 0.0) return false;
    if (!std::isfinite(cfg.ema_alpha) || cfg.ema_alpha <= 0.0f || cfg.ema_alpha > 1.0f) return false;
    if (!std::isfinite(cfg.ar1_coeff)) return false;
    return true;
}

// =============================================================================
// Public: receipt
// =============================================================================

std::string kv_delta_digest_hex(const uint8_t digest[32]) {
    static const char * hex = "0123456789abcdef";
    std::string s;
    s.resize(64);
    for (int i = 0; i < 32; ++i) {
        s[2 * i] = hex[(digest[i] >> 4) & 0xf];
        s[2 * i + 1] = hex[digest[i] & 0xf];
    }
    return s;
}

void kv_delta_sha256(const uint8_t * data, size_t len, uint8_t out[32]) {
    sha256(data == nullptr ? reinterpret_cast<const u8 *>("") : data, len, out);
}

KvDeltaReceipt kv_delta_receipt(const std::vector<uint8_t> & wire, const KvDeltaStats & stats) {
    KvDeltaReceipt r;
    r.rows = stats.rows;
    r.keyframes = stats.keyframes;
    r.delta_frames = stats.delta_frames;
    r.wire_bytes = wire.size();
    r.raw_bytes = stats.raw_bytes;
    r.memory_ratio = stats.raw_bytes == 0 ? 1.0
                                        : static_cast<double>(wire.size()) /
                                              static_cast<double>(stats.raw_bytes);
    r.rel_frobenius_error = stats.rel_frobenius_error;
    sha256(wire.data(), wire.size(), r.digest);
    return r;
}

std::string kv_delta_receipt_canonical(const KvDeltaReceipt & receipt) {
    std::ostringstream os;
    os.imbue(std::locale::classic());
    os << "kvdelta rows=" << receipt.rows
       << " keyframes=" << receipt.keyframes
       << " deltas=" << receipt.delta_frames
       << " raw_bytes=" << receipt.raw_bytes
       << " wire_bytes=" << receipt.wire_bytes
       << " ratio=" << std::fixed << std::setprecision(6) << receipt.memory_ratio
       << " rel_err=";
    if (std::isfinite(receipt.rel_frobenius_error)) {
        os << std::fixed << std::setprecision(6) << receipt.rel_frobenius_error;
    } else {
        os << "NODATA:no-reference";
    }
    os << " digest=" << kv_delta_digest_hex(receipt.digest);
    return os.str();
}

// =============================================================================
// Public: streaming encoder
// =============================================================================

struct KvDeltaEncoder::Impl {
    KvDeltaConfig cfg;
    std::vector<u8> frames;
    PredictorState state;
    double energy_sum = 0.0;
    u32 energy_rows = 0;
    u32 rows_since_key = 0;
    u32 rows = 0;
    bool done = false;
    KvDeltaStatus status = KvDeltaStatus::Ok;
    KvDeltaStats stats;
    double sum_sq_ref = 0.0;
    double sum_sq_err = 0.0;
    double sum_abs = 0.0;
    double max_abs = 0.0;

    explicit Impl(const KvDeltaConfig & c) : cfg(c) {}

    void note_bits(u8 bits) {
        if (bits == 0) return;
        stats.bits_sum += bits;
        if (stats.bits_min == 0 || bits < stats.bits_min) stats.bits_min = bits;
        if (bits > stats.bits_max) stats.bits_max = bits;
    }

    void note_frame(const FrameInfo & info) {
        ++stats.rows;
        if (info.kind == KvDeltaFrameKind::Keyframe) {
            ++stats.keyframes;
            ++stats.resets;
        } else {
            ++stats.delta_frames;
        }
        if (info.mode == KvDeltaFrameMode::Raw32) ++stats.raw_frames;
        if (info.mode == KvDeltaFrameMode::ExactI16) ++stats.exact_frames;
        if (info.mode == KvDeltaFrameMode::LowRank) ++stats.lowrank_frames;
        ++stats.predictor_counts[static_cast<size_t>(info.predictor)];
        note_bits(info.bits);
    }

    KvDeltaStatus push(const float * row, size_t width) {
        if (done) return KvDeltaStatus::StreamClosed;
        if (status != KvDeltaStatus::Ok) return status;
        if (row == nullptr) return status = KvDeltaStatus::InvalidArgument;
        if (!kv_delta_config_valid(cfg)) return status = KvDeltaStatus::InvalidConfig;
        if (width != cfg.row_width) return status = KvDeltaStatus::ShapeMismatch;
        if (rows >= kKvDeltaMaxRows) return status = KvDeltaStatus::Overflow;
        if (!all_finite(row, width)) return status = KvDeltaStatus::NonFiniteInput;

        const u32 n = cfg.row_width;
        const float row_rms = std::sqrt([&] {
            double s = 0.0;
            for (u32 i = 0; i < n; ++i) s += static_cast<double>(row[i]) * row[i];
            return s / static_cast<double>(n);
        }());

        std::vector<float> chosen_pred(n, 0.0f);
        KvDeltaPredictor chosen = KvDeltaPredictor::None;
        double chosen_energy = 0.0;
        bool keyframe = (rows == 0);

        if (!keyframe) {
            const KvDeltaPredictor candidates[4] = {
                KvDeltaPredictor::None, KvDeltaPredictor::Ema,
                KvDeltaPredictor::Ar1, KvDeltaPredictor::LinearExtrapolation};
            double best_energy = std::numeric_limits<double>::infinity();
            for (KvDeltaPredictor p : candidates) {
                if (p == KvDeltaPredictor::Ema && !state.have_ema) continue;
                if (p == KvDeltaPredictor::Ar1 && !state.have_prev1) continue;
                if (p == KvDeltaPredictor::LinearExtrapolation && !state.have_prev1) continue;
                std::vector<float> pred;
                predict_row(p, state, n, cfg.ar1_coeff, pred);
                double e = 0.0;
                for (u32 i = 0; i < n; ++i) {
                    const double d = static_cast<double>(row[i]) - static_cast<double>(pred[i]);
                    e += d * d;
                }
                if (e < best_energy) {
                    best_energy = e;
                    chosen = p;
                    chosen_pred = std::move(pred);
                    chosen_energy = e / static_cast<double>(n);
                }
            }
            if (!cfg.adaptive_predictor) {
                chosen = cfg.forced_predictor;
                predict_row(chosen, state, n, cfg.ar1_coeff, chosen_pred);
                chosen_energy = 0.0;
                for (u32 i = 0; i < n; ++i) {
                    const double d = static_cast<double>(row[i]) - static_cast<double>(chosen_pred[i]);
                    chosen_energy += d * d;
                }
                chosen_energy /= static_cast<double>(n);
            }
            const double mean_energy = energy_rows == 0 ? 0.0 : energy_sum / energy_rows;
            if (cfg.keyframe_interval > 0 && rows_since_key >= cfg.keyframe_interval) keyframe = true;
            if (energy_rows >= cfg.breach_min_rows && mean_energy > 0.0 &&
                chosen_energy > cfg.keyframe_breach_ratio * mean_energy) {
                keyframe = true;
            }
        }

        FrameInfo info;
        std::vector<u8> payload;
        std::vector<float> recon(n, 0.0f);
        bool emit_keyframe = keyframe;
        bool exact_keyframe = false;

        if (!emit_keyframe) {
            info.kind = KvDeltaFrameKind::Delta;
            info.predictor = chosen;
            std::vector<float> residual(n, 0.0f);
            for (u32 i = 0; i < n; ++i) residual[i] = row[i] - chosen_pred[i];
            const u8 bits = choose_bits(rms_of(residual), row_rms, cfg);
            KvDeltaFrameMode mode = KvDeltaFrameMode::BlockQuant;
            const bool allow_lr = cfg.allow_low_rank && cfg.low_rank > 0;
            KvDeltaStatus s = encode_vector(residual.data(), n, cfg, bits, allow_lr,
                                            cfg.low_rank, false, mode, payload, recon);
            if (s != KvDeltaStatus::Ok) return status = s;
            const double e = rel_error(residual, recon);
            if (e > cfg.max_frame_rel_error) {
                if (!cfg.lossless_fallback) return status = KvDeltaStatus::ErrorBudgetUnsatisfiable;
                // A raw residual is not bit-exact after pred + residual in
                // floating point, so the exact escape is a full keyframe.
                emit_keyframe = true;
                exact_keyframe = true;
            } else {
                info.mode = mode;
                info.bits = (mode == KvDeltaFrameMode::BlockQuant ||
                             mode == KvDeltaFrameMode::LowRank) ? bits : 0;
                append_frame(frames, info, n, payload);
                for (u32 i = 0; i < n; ++i) recon[i] += chosen_pred[i];
                energy_sum += chosen_energy;
                ++energy_rows;
                ++rows_since_key;
            }
        }

        if (emit_keyframe) {
            info.kind = KvDeltaFrameKind::Keyframe;
            info.predictor = KvDeltaPredictor::None;
            const u8 bits = std::max(cfg.min_bits, std::min(cfg.max_bits, cfg.base_bits));
            KvDeltaFrameMode mode = KvDeltaFrameMode::BlockQuant;
            KvDeltaStatus s = KvDeltaStatus::Ok;
            if (exact_keyframe) {
                s = encode_exact(row, n, mode, payload, recon);
            } else {
                s = encode_vector(row, n, cfg, bits, false, 0, true, mode, payload, recon);
                if (s == KvDeltaStatus::Ok) {
                    const double e = rel_error(std::vector<float>(row, row + n), recon);
                    if (e > cfg.max_frame_rel_error) {
                        if (!cfg.lossless_fallback) {
                            return status = KvDeltaStatus::ErrorBudgetUnsatisfiable;
                        }
                        s = encode_exact(row, n, mode, payload, recon);
                    }
                }
            }
            if (s != KvDeltaStatus::Ok) return status = s;
            info.mode = mode;
            info.bits = (mode == KvDeltaFrameMode::BlockQuant) ? bits : 0;
            append_frame(frames, info, n, payload);
            reset_predictor(recon.data(), n, state);
            energy_sum = 0.0;
            energy_rows = 0;
            rows_since_key = 0;
        }

        observe_row(recon.data(), n, cfg.ema_alpha, state);
        if (info.kind == KvDeltaFrameKind::Keyframe) {
            state.prev2.clear();
            state.have_prev2 = false;
        }
        note_frame(info);
        accumulate_error(row, recon.data(), n, sum_sq_ref, sum_sq_err, sum_abs, max_abs);
        ++rows;
        if (frames.size() > kMaxWireBytes) return status = KvDeltaStatus::Overflow;
        return KvDeltaStatus::Ok;
    }

    KvDeltaStatus finish(std::vector<u8> & wire, KvDeltaStats * out) {
        if (done) return KvDeltaStatus::StreamClosed;
        if (status != KvDeltaStatus::Ok) return status;
        if (rows == 0) return status = KvDeltaStatus::EmptyInput;
        if (frames.size() > static_cast<size_t>(std::numeric_limits<u32>::max())) {
            return status = KvDeltaStatus::Overflow;
        }
        wire = build_container(cfg, rows, frames);
        stats.status = KvDeltaStatus::Ok;
        stats.raw_bytes = static_cast<u64>(rows) * cfg.row_width * sizeof(float);
        stats.wire_bytes = wire.size();
        stats.memory_ratio = stats.raw_bytes == 0 ? 1.0
                                                 : static_cast<double>(stats.wire_bytes) /
                                                       static_cast<double>(stats.raw_bytes);
        stats.rel_frobenius_error = std::sqrt(sum_sq_err) / std::max(std::sqrt(sum_sq_ref), 1e-30);
        stats.mae = static_cast<double>(rows) * cfg.row_width == 0
                        ? 0.0
                        : sum_abs / (static_cast<double>(rows) * cfg.row_width);
        stats.max_abs_error = max_abs;
        if (out != nullptr) *out = stats;
        done = true;
        return KvDeltaStatus::Ok;
    }
};

KvDeltaEncoder::KvDeltaEncoder(const KvDeltaConfig & cfg)
    : impl_(new Impl(cfg)) {}

KvDeltaEncoder::~KvDeltaEncoder() = default;
KvDeltaEncoder::KvDeltaEncoder(KvDeltaEncoder &&) noexcept = default;
KvDeltaEncoder & KvDeltaEncoder::operator=(KvDeltaEncoder &&) noexcept = default;

KvDeltaStatus KvDeltaEncoder::push_row(const float * row, size_t row_width) {
    return impl_->push(row, row_width);
}

KvDeltaStatus KvDeltaEncoder::finish(std::vector<u8> & wire, KvDeltaStats * stats) {
    return impl_->finish(wire, stats);
}

bool KvDeltaEncoder::finished() const { return impl_->done; }

// =============================================================================
// Public: streaming decoder
// =============================================================================

struct KvDeltaDecoder::Impl {
    std::vector<u8> wire;
    ParsedHeader header;
    size_t cursor = 0;
    u32 frames_read = 0;
    bool opened = false;
    bool done = false;
    KvDeltaStatus status = KvDeltaStatus::Ok;
    PredictorState state;
    KvDeltaStats stats;
    double rel_accum = 0.0; // populated only by the batch wrapper

    KvDeltaStatus open(const u8 * data, size_t len) {
        if (opened) return KvDeltaStatus::StreamClosed;
        if (data == nullptr) return status = KvDeltaStatus::InvalidArgument;
        wire.assign(data, data + len);
        KvDeltaStatus s = parse_header(wire.data(), wire.size(), header);
        if (s != KvDeltaStatus::Ok) return status = s;
        s = verify_digest(wire.data(), wire.size());
        if (s != KvDeltaStatus::Ok) return status = s;
        cursor = kKvDeltaHeaderBytes;
        opened = true;
        stats.raw_bytes = 0;
        stats.wire_bytes = wire.size();
        stats.rel_frobenius_error = std::numeric_limits<double>::quiet_NaN();
        stats.mae = std::numeric_limits<double>::quiet_NaN();
        stats.max_abs_error = std::numeric_limits<double>::quiet_NaN();
        return KvDeltaStatus::Ok;
    }

    KvDeltaStatus next(std::vector<float> & row) {
        if (!opened) return KvDeltaStatus::StreamClosed;
        if (status != KvDeltaStatus::Ok) return status;
        if (frames_read >= header.frame_count) {
            if (cursor != wire.size() - kKvDeltaTrailerBytes) {
                return status = KvDeltaStatus::MalformedPayload;
            }
            done = true;
            return KvDeltaStatus::NoMoreRows;
        }
        const u8 * p = wire.data();
        const size_t payload_end = wire.size() - kKvDeltaTrailerBytes;
        if (cursor + kKvDeltaFrameHeaderBytes > payload_end) {
            return status = KvDeltaStatus::TruncatedWire;
        }
        const size_t frame_start = cursor;
        size_t off = cursor;
        FrameInfo info;
        u8 kind = 0, pred = 0, mode = 0, bits = 0;
        u32 payload_len = 0, elements = 0, checksum = 0;
        if (!read_u8(p, payload_end, off, kind) || !read_u8(p, payload_end, off, pred) ||
            !read_u8(p, payload_end, off, mode) || !read_u8(p, payload_end, off, bits) ||
            !read_u32(p, payload_end, off, payload_len) ||
            !read_u32(p, payload_end, off, elements) ||
            !read_u32(p, payload_end, off, checksum)) {
            return status = KvDeltaStatus::TruncatedWire;
        }
        if (kind > 1 || pred > 3 || mode > 3) return status = KvDeltaStatus::MalformedPayload;
        if (elements != header.cfg.row_width) return status = KvDeltaStatus::ShapeMismatch;
        if (payload_len > payload_end - off) return status = KvDeltaStatus::TruncatedWire;
        const u8 * payload = p + off;
        const u32 expect = fnv1a32(payload, payload_len, fnv1a32(p + frame_start, 12));
        if (expect != checksum) return status = KvDeltaStatus::ChecksumMismatch;

        info.kind = static_cast<KvDeltaFrameKind>(kind);
        info.predictor = static_cast<KvDeltaPredictor>(pred);
        info.mode = static_cast<KvDeltaFrameMode>(mode);
        info.bits = bits;

        std::vector<float> values;
        if (!decode_frame_payload(info, payload, payload_len, header.cfg, values)) {
            return status = KvDeltaStatus::MalformedPayload;
        }
        if (!all_finite(values.data(), values.size())) {
            return status = KvDeltaStatus::NonFiniteInput;
        }

        row.assign(header.cfg.row_width, 0.0f);
        if (info.kind == KvDeltaFrameKind::Keyframe) {
            if (info.predictor != KvDeltaPredictor::None) return status = KvDeltaStatus::MalformedPayload;
            row = values;
            // Re-anchor exactly like the encoder: the keyframe is the new
            // history, and the EMA is seeded from it (not blended with the
            // pre-reset state).
            reset_predictor(row.data(), header.cfg.row_width, state);
        } else {
            std::vector<float> pred;
            predict_row(info.predictor, state, header.cfg.row_width, header.cfg.ar1_coeff, pred);
            for (u32 i = 0; i < header.cfg.row_width; ++i) row[i] = pred[i] + values[i];
            if (!all_finite(row.data(), row.size())) return status = KvDeltaStatus::NonFiniteInput;
            observe_row(row.data(), header.cfg.row_width, header.cfg.ema_alpha, state);
        }

        ++frames_read;
        ++stats.rows;
        if (info.kind == KvDeltaFrameKind::Keyframe) ++stats.keyframes;
        else ++stats.delta_frames;
        if (info.mode == KvDeltaFrameMode::Raw32) ++stats.raw_frames;
        if (info.mode == KvDeltaFrameMode::ExactI16) ++stats.exact_frames;
        if (info.mode == KvDeltaFrameMode::LowRank) ++stats.lowrank_frames;
        ++stats.predictor_counts[static_cast<size_t>(info.predictor)];
        if (info.bits > 0) {
            stats.bits_sum += info.bits;
            if (stats.bits_min == 0 || info.bits < stats.bits_min) stats.bits_min = info.bits;
            if (info.bits > stats.bits_max) stats.bits_max = info.bits;
        }
        cursor = off + payload_len;
        if (frames_read >= header.frame_count && cursor != payload_end) {
            return status = KvDeltaStatus::MalformedPayload;
        }
        return KvDeltaStatus::Ok;
    }

    KvDeltaStatus stats_out(KvDeltaStats & out) const {
        out = stats;
        out.status = status;
        out.raw_bytes = static_cast<u64>(stats.rows) * header.cfg.row_width * sizeof(float);
        out.wire_bytes = wire.size();
        out.memory_ratio = out.raw_bytes == 0 ? 1.0
                                             : static_cast<double>(out.wire_bytes) /
                                                   static_cast<double>(out.raw_bytes);
        return status;
    }
};

KvDeltaDecoder::KvDeltaDecoder() : impl_(new Impl()) {}
KvDeltaDecoder::~KvDeltaDecoder() = default;
KvDeltaDecoder::KvDeltaDecoder(KvDeltaDecoder &&) noexcept = default;
KvDeltaDecoder & KvDeltaDecoder::operator=(KvDeltaDecoder &&) noexcept = default;

KvDeltaStatus KvDeltaDecoder::open(const uint8_t * wire, size_t wire_len) {
    return impl_->open(wire, wire_len);
}

KvDeltaStatus KvDeltaDecoder::next_row(std::vector<float> & row) {
    return impl_->next(row);
}

KvDeltaStatus KvDeltaDecoder::stats(KvDeltaStats & out) const {
    return impl_->stats_out(out);
}

bool KvDeltaDecoder::exhausted() const { return impl_->done; }

// =============================================================================
// Public: batch encode / decode
// =============================================================================

KvDeltaStatus kv_delta_encode_sequence(const float * rows, size_t row_count,
                                        size_t row_width,
                                        const KvDeltaConfig & cfg,
                                        std::vector<uint8_t> & wire,
                                        KvDeltaStats * stats) {
    wire.clear();
    if (rows == nullptr || row_count == 0) return KvDeltaStatus::EmptyInput;
    if (row_width != cfg.row_width) return KvDeltaStatus::ShapeMismatch;
    if (!kv_delta_config_valid(cfg)) return KvDeltaStatus::InvalidConfig;
    if (row_count > kKvDeltaMaxRows) return KvDeltaStatus::Overflow;
    if (!all_finite(rows, row_count * row_width)) return KvDeltaStatus::NonFiniteInput;

    KvDeltaEncoder enc(cfg);
    for (size_t r = 0; r < row_count; ++r) {
        const KvDeltaStatus s = enc.push_row(rows + r * row_width, row_width);
        if (s != KvDeltaStatus::Ok) return s;
    }
    return enc.finish(wire, stats);
}

KvDeltaStatus kv_delta_decode_sequence(const uint8_t * wire, size_t wire_len,
                                        std::vector<float> & rows,
                                        size_t & row_count,
                                        KvDeltaStats * stats) {
    rows.clear();
    row_count = 0;
    KvDeltaDecoder dec;
    KvDeltaStatus s = dec.open(wire, wire_len);
    if (s != KvDeltaStatus::Ok) return s;
    std::vector<float> row;
    while (true) {
        s = dec.next_row(row);
        if (s == KvDeltaStatus::NoMoreRows) break;
        if (s != KvDeltaStatus::Ok) return s;
        rows.insert(rows.end(), row.begin(), row.end());
    }
    KvDeltaStats st;
    dec.stats(st);
    row_count = st.rows;
    if (stats != nullptr) *stats = st;
    return KvDeltaStatus::Ok;
}

} // namespace kvdelta
} // namespace cyber_llama
