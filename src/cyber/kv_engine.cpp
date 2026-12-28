// SPDX-License-Identifier: MIT
// Provenance-Declaration: cyber-llama fork addition (commit 128a487c7, module kv_engine; rights MIT-llama-fork; base LICENSE MIT, NOTICE.cyber.md).
// Origin: standard-engineering.
// Clean-room: authored for cyber-llama from published algorithms, standard mathematics, public specifications and concept-level design notes; no third-party or sibling-repository code copied (NOTICE.cyber.md section 2).
// Provenance note: author declaration observed on disk; not an independent legal attestation.
#include "cyber_llama/kv_engine.hpp"

#include "llama-context.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>
#include <utility>
#include <vector>

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#endif

namespace cyber_llama {
namespace kv {

namespace {

// -----------------------------------------------------------------------------
// Little-endian & big-endian serialization helpers
// -----------------------------------------------------------------------------

void put_le16(std::vector<uint8_t> & out, uint16_t v) {
    out.push_back(static_cast<uint8_t>(v & 0xFFu));
    out.push_back(static_cast<uint8_t>((v >> 8) & 0xFFu));
}

void write_le32(uint8_t * dst, uint32_t v) {
    dst[0] = static_cast<uint8_t>(v & 0xFFu);
    dst[1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
    dst[2] = static_cast<uint8_t>((v >> 16) & 0xFFu);
    dst[3] = static_cast<uint8_t>((v >> 24) & 0xFFu);
}

void write_le64(uint8_t * dst, uint64_t v) {
    for (int i = 0; i < 8; ++i) {
        dst[i] = static_cast<uint8_t>((v >> (i * 8)) & 0xFFu);
    }
}

uint16_t read_le16(const uint8_t * src) {
    return static_cast<uint16_t>(
            static_cast<uint16_t>(src[0]) |
            (static_cast<uint16_t>(src[1]) << 8));
}

uint32_t read_le32(const uint8_t * src) {
    return static_cast<uint32_t>(src[0]) |
           (static_cast<uint32_t>(src[1]) << 8) |
           (static_cast<uint32_t>(src[2]) << 16) |
           (static_cast<uint32_t>(src[3]) << 24);
}

uint64_t read_le64(const uint8_t * src) {
    uint64_t v = 0;
    for (int i = 0; i < 8; ++i) {
        v |= static_cast<uint64_t>(src[i]) << (i * 8);
    }
    return v;
}

uint32_t read_be32(const uint8_t * src) {
    return (static_cast<uint32_t>(src[0]) << 24) |
           (static_cast<uint32_t>(src[1]) << 16) |
           (static_cast<uint32_t>(src[2]) << 8) |
           static_cast<uint32_t>(src[3]);
}

void write_be32(uint8_t * dst, uint32_t v) {
    dst[0] = static_cast<uint8_t>((v >> 24) & 0xFFu);
    dst[1] = static_cast<uint8_t>((v >> 16) & 0xFFu);
    dst[2] = static_cast<uint8_t>((v >> 8) & 0xFFu);
    dst[3] = static_cast<uint8_t>(v & 0xFFu);
}

void write_be64(uint8_t * dst, uint64_t v) {
    for (int i = 0; i < 8; ++i) {
        dst[i] = static_cast<uint8_t>((v >> ((7 - i) * 8)) & 0xFFu);
    }
}

// -----------------------------------------------------------------------------
// FIPS 180-4 SHA-256 implementation
// -----------------------------------------------------------------------------

constexpr std::array<uint32_t, 64> kSha256K = {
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

inline uint32_t rotr32(uint32_t x, uint32_t n) {
    return (x >> n) | (x << (32u - n));
}

struct Sha256Ctx {
    uint32_t state[8];
    uint64_t bitlen = 0;
    uint8_t  buf[64];
    size_t   buf_len = 0;

    Sha256Ctx() {
        state[0] = 0x6a09e667u;
        state[1] = 0xbb67ae85u;
        state[2] = 0x3c6ef372u;
        state[3] = 0xa54ff53au;
        state[4] = 0x510e527fu;
        state[5] = 0x9b05688cu;
        state[6] = 0x1f83d9abu;
        state[7] = 0x5be0cd19u;
        std::memset(buf, 0, sizeof(buf));
    }

    void compress(const uint8_t block[64]) {
        uint32_t w[64];
        for (size_t i = 0; i < 16; ++i) {
            w[i] = read_be32(block + i * 4);
        }
        for (size_t i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr32(w[i - 15], 7u) ^ rotr32(w[i - 15], 18u) ^ (w[i - 15] >> 3u);
            const uint32_t s1 = rotr32(w[i - 2], 17u) ^ rotr32(w[i - 2], 19u) ^ (w[i - 2] >> 10u);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }

        uint32_t a = state[0];
        uint32_t b = state[1];
        uint32_t c = state[2];
        uint32_t d = state[3];
        uint32_t e = state[4];
        uint32_t f = state[5];
        uint32_t g = state[6];
        uint32_t h = state[7];

        for (size_t i = 0; i < 64; ++i) {
            const uint32_t s1 = rotr32(e, 6u) ^ rotr32(e, 11u) ^ rotr32(e, 25u);
            const uint32_t ch = (e & f) ^ ((~e) & g);
            const uint32_t t1 = h + s1 + ch + kSha256K[i] + w[i];
            const uint32_t s0 = rotr32(a, 2u) ^ rotr32(a, 13u) ^ rotr32(a, 22u);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t t2 = s0 + maj;

            h = g;
            g = f;
            f = e;
            e = d + t1;
            d = c;
            c = b;
            b = a;
            a = t1 + t2;
        }

        state[0] += a;
        state[1] += b;
        state[2] += c;
        state[3] += d;
        state[4] += e;
        state[5] += f;
        state[6] += g;
        state[7] += h;
    }

    void update(const uint8_t * data, size_t len) {
        if (len == 0 || !data) {
            return;
        }
        bitlen += static_cast<uint64_t>(len) * 8ULL;
        size_t offset = 0;
        if (buf_len > 0) {
            const size_t take = std::min(64u - buf_len, len);
            std::memcpy(buf + buf_len, data, take);
            buf_len += take;
            offset += take;
            if (buf_len == 64u) {
                compress(buf);
                buf_len = 0;
            }
        }
        while (len - offset >= 64u) {
            compress(data + offset);
            offset += 64u;
        }
        const size_t rem = len - offset;
        if (rem > 0) {
            std::memcpy(buf, data + offset, rem);
            buf_len = rem;
        }
    }

    void finalize(uint8_t out[32]) {
        buf[buf_len++] = 0x80u;
        if (buf_len > 56u) {
            while (buf_len < 64u) {
                buf[buf_len++] = 0x00u;
            }
            compress(buf);
            buf_len = 0;
        }
        while (buf_len < 56u) {
            buf[buf_len++] = 0x00u;
        }
        write_be64(buf + 56u, bitlen);
        compress(buf);
        for (size_t i = 0; i < 8; ++i) {
            write_be32(out + i * 4, state[i]);
        }
    }
};

// -----------------------------------------------------------------------------
// Runtime-dispatched zero scan (ADR-0004: no compile-time vector gates)
// -----------------------------------------------------------------------------

bool is_all_zero_scalar(const uint8_t * data, size_t len) {
    for (size_t i = 0; i < len; ++i) {
        if (data[i] != 0u) {
            return false;
        }
    }
    return true;
}

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
__attribute__((noinline, target("avx2,fma")))
bool is_all_zero_avx2(const uint8_t * data, size_t len) {
    size_t i = 0;
    while (i + 32u <= len) {
        const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(data + i));
        if (!_mm256_testz_si256(v, v)) {
            return false;
        }
        i += 32u;
    }
    return is_all_zero_scalar(data + i, len - i);
}
#endif

bool is_all_zero(const uint8_t * data, size_t len) {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    if (len >= 64u && __builtin_cpu_supports("avx2")) {
        return is_all_zero_avx2(data, len);
    }
#endif
    return is_all_zero_scalar(data, len);
}

// -----------------------------------------------------------------------------
// CKV2 block transforms & RLE/LZ77 codec
// -----------------------------------------------------------------------------

constexpr uint8_t kModeRaw             = 0u;
constexpr uint8_t kModeRleLz           = 1u;
constexpr uint8_t kModeTranspose4Delta = 2u;
constexpr uint8_t kModeHaarLifting     = 3u;

constexpr size_t kHashBits     = 12u;
constexpr size_t kHashSize     = static_cast<size_t>(1u) << kHashBits;
constexpr size_t kMaxLitRun    = 64u;
constexpr size_t kMinZeroRun   = 4u;
constexpr size_t kMaxShortZero = 67u;
constexpr size_t kMinRleRun    = 3u;
constexpr size_t kMaxRleRun    = 65u;
constexpr size_t kMinMatch     = 4u;
constexpr size_t kMaxMatch     = 67u;
constexpr size_t kMaxDist      = kCkv2BlockSize;

uint32_t hash4(const uint8_t * p) {
    const uint32_t v = read_le32(p);
    return (v * 2654435761u) >> (32u - static_cast<uint32_t>(kHashBits));
}

void flush_literals(std::vector<uint8_t> & out, const uint8_t * src, size_t start, size_t end) {
    while (start < end) {
        const size_t chunk = std::min(kMaxLitRun, end - start);
        out.push_back(static_cast<uint8_t>(chunk - 1u));
        out.insert(out.end(), src + start, src + start + chunk);
        start += chunk;
    }
}

void encode_rle_lz(
        const uint8_t * data,
        size_t          len,
        std::array<uint32_t, kHashSize> & htab,
        std::vector<uint8_t> & out) {
    out.clear();
    if (len == 0) {
        return;
    }
    if (is_all_zero(data, len) && len >= kMinZeroRun) {
        if (len <= kMaxShortZero) {
            out.push_back(static_cast<uint8_t>(0x40u + (len - kMinZeroRun)));
        } else {
            out.push_back(0x80u);
            put_le16(out, static_cast<uint16_t>(len));
        }
        return;
    }

    htab.fill(std::numeric_limits<uint32_t>::max());

    size_t pos = 0;
    size_t lit_start = 0;
    while (pos < len) {
        if (data[pos] == 0u) {
            size_t run = 1;
            const size_t max_run = std::min(kMaxDist, len - pos);
            while (run < max_run && data[pos + run] == 0u) {
                ++run;
            }
            if (run >= kMinZeroRun) {
                flush_literals(out, data, lit_start, pos);
                if (run <= kMaxShortZero) {
                    out.push_back(static_cast<uint8_t>(0x40u + (run - kMinZeroRun)));
                } else {
                    out.push_back(0x80u);
                    put_le16(out, static_cast<uint16_t>(run));
                }
                pos += run;
                lit_start = pos;
                continue;
            }
        }

        if (pos + kMinRleRun <= len &&
            data[pos] == data[pos + 1] &&
            data[pos] == data[pos + 2]) {
            const uint8_t b = data[pos];
            size_t run = 3;
            const size_t max_run = std::min(kMaxRleRun, len - pos);
            while (run < max_run && data[pos + run] == b) {
                ++run;
            }
            flush_literals(out, data, lit_start, pos);
            out.push_back(static_cast<uint8_t>(0x81u + (run - kMinRleRun)));
            out.push_back(b);
            pos += run;
            lit_start = pos;
            continue;
        }

        if (pos + kMinMatch <= len) {
            const uint32_t h = hash4(data + pos);
            const uint32_t cand = htab[h];
            htab[h] = static_cast<uint32_t>(pos);
            if (cand != std::numeric_limits<uint32_t>::max() &&
                cand < pos &&
                (pos - cand) <= kMaxDist &&
                std::memcmp(data + cand, data + pos, kMinMatch) == 0) {
                size_t mlen = kMinMatch;
                const size_t max_mlen = std::min(kMaxMatch, len - pos);
                while (mlen < max_mlen && data[cand + mlen] == data[pos + mlen]) {
                    ++mlen;
                }
                flush_literals(out, data, lit_start, pos);
                out.push_back(static_cast<uint8_t>(0xC0u + (mlen - kMinMatch)));
                put_le16(out, static_cast<uint16_t>(pos - cand));
                pos += mlen;
                lit_start = pos;
                continue;
            }
        }

        ++pos;
    }

    flush_literals(out, data, lit_start, len);
}

bool decode_rle_lz(
        const uint8_t * src,
        size_t          src_len,
        size_t          expected_raw_len,
        uint8_t       * dst) {
    size_t sp = 0;
    size_t dp = 0;

    while (sp < src_len) {
        const uint8_t ctrl = src[sp++];
        if (ctrl <= 0x3Fu) {
            const size_t lit_len = static_cast<size_t>(ctrl) + 1u;
            if (src_len - sp < lit_len || expected_raw_len - dp < lit_len) {
                return false;
            }
            std::memcpy(dst + dp, src + sp, lit_len);
            sp += lit_len;
            dp += lit_len;
        } else if (ctrl <= 0x7Fu) {
            const size_t zlen = static_cast<size_t>(ctrl - 0x40u) + kMinZeroRun;
            if (expected_raw_len - dp < zlen) {
                return false;
            }
            std::memset(dst + dp, 0, zlen);
            dp += zlen;
        } else if (ctrl == 0x80u) {
            if (src_len - sp < 2u) {
                return false;
            }
            const size_t zlen = static_cast<size_t>(read_le16(src + sp));
            sp += 2u;
            if (zlen == 0u || expected_raw_len - dp < zlen) {
                return false;
            }
            std::memset(dst + dp, 0, zlen);
            dp += zlen;
        } else if (ctrl <= 0xBFu) {
            if (src_len - sp < 1u) {
                return false;
            }
            const size_t rlen = static_cast<size_t>(ctrl - 0x81u) + kMinRleRun;
            const uint8_t b = src[sp++];
            if (expected_raw_len - dp < rlen) {
                return false;
            }
            std::memset(dst + dp, b, rlen);
            dp += rlen;
        } else {
            if (src_len - sp < 2u) {
                return false;
            }
            const size_t mlen = static_cast<size_t>(ctrl - 0xC0u) + kMinMatch;
            const size_t dist = static_cast<size_t>(read_le16(src + sp));
            sp += 2u;
            if (dist == 0u || dist > dp || expected_raw_len - dp < mlen) {
                return false;
            }
            // Byte-by-byte copy handles overlapping matches safely.
            for (size_t i = 0; i < mlen; ++i) {
                dst[dp] = dst[dp - dist];
                ++dp;
            }
        }
    }

    return sp == src_len && dp == expected_raw_len;
}

// Mode 2 forward: 4-lane byte-plane transpose + per-lane mod-256 delta.
void transpose4_delta_forward(const uint8_t * src, size_t len, uint8_t * dst) {
    size_t base[4];
    size_t lane_len[4];
    size_t acc = 0;
    for (size_t l = 0; l < 4; ++l) {
        lane_len[l] = (len + 3u - l) / 4u;
        base[l] = acc;
        acc += lane_len[l];
    }
    for (size_t i = 0; i < len; ++i) {
        dst[base[i & 3u] + (i >> 2u)] = src[i];
    }
    // In-place reverse pass per lane produces exact mod-256 forward delta.
    for (size_t l = 0; l < 4; ++l) {
        const size_t ll = lane_len[l];
        if (ll <= 1u) {
            continue;
        }
        uint8_t * lane = dst + base[l];
        for (size_t j = ll - 1u; j >= 1u; --j) {
            lane[j] = static_cast<uint8_t>(lane[j] - lane[j - 1u]);
        }
    }
}

// Mode 2 inverse: per-lane mod-256 prefix sum + 4-lane untranspose.
void transpose4_delta_inverse(uint8_t * tmp, size_t len, uint8_t * dst) {
    size_t base[4];
    size_t lane_len[4];
    size_t acc = 0;
    for (size_t l = 0; l < 4; ++l) {
        lane_len[l] = (len + 3u - l) / 4u;
        base[l] = acc;
        acc += lane_len[l];
    }
    for (size_t l = 0; l < 4; ++l) {
        const size_t ll = lane_len[l];
        uint8_t * lane = tmp + base[l];
        for (size_t j = 1u; j < ll; ++j) {
            lane[j] = static_cast<uint8_t>(lane[j] + lane[j - 1u]);
        }
    }
    for (size_t i = 0; i < len; ++i) {
        dst[i] = tmp[base[i & 3u] + (i >> 2u)];
    }
}

// Portable exact arithmetic right-shift by 1 on an 8-bit two's-complement byte.
// Deterministic function of d alone, guaranteeing bijection on (Z/256Z)^2.
inline uint8_t arith_shr1_u8(uint8_t d) {
    return static_cast<uint8_t>((d >> 1u) | (d & 0x80u));
}

// Mode 3 forward: exact reversible mod-256 integer S-transform lifting.
// Splits output into low-pass band [0..pairs), high-pass detail band [pairs..2*pairs),
// and preserves any trailing odd byte unchanged at [len - 1].
void haar_lifting_forward(const uint8_t * src, size_t len, uint8_t * dst) {
    const size_t pairs = len / 2u;
    for (size_t i = 0; i < pairs; ++i) {
        const uint8_t a = src[2u * i];
        const uint8_t b = src[2u * i + 1u];
        const uint8_t d = static_cast<uint8_t>(b - a);
        const uint8_t s = static_cast<uint8_t>(a + arith_shr1_u8(d));
        dst[i] = s;
        dst[pairs + i] = d;
    }
    if ((len & 1u) != 0u) {
        dst[len - 1u] = src[len - 1u];
    }
}

// Mode 3 inverse: exact inverse of haar_lifting_forward for all bytes 0..255.
void haar_lifting_inverse(const uint8_t * src, size_t len, uint8_t * dst) {
    const size_t pairs = len / 2u;
    for (size_t i = 0; i < pairs; ++i) {
        const uint8_t s = src[i];
        const uint8_t d = src[pairs + i];
        const uint8_t a = static_cast<uint8_t>(s - arith_shr1_u8(d));
        const uint8_t b = static_cast<uint8_t>(d + a);
        dst[2u * i] = a;
        dst[2u * i + 1u] = b;
    }
    if ((len & 1u) != 0u) {
        dst[len - 1u] = src[len - 1u];
    }
}

// -----------------------------------------------------------------------------
// Softmax helper for KL divergence
// -----------------------------------------------------------------------------

struct SoftmaxStats {
    double  max_val = 0.0;
    double  sum_exp = 0.0;
    double  log_z   = 0.0;
    int32_t n_fin   = 0;
};

int32_t prepare_softmax(const float * logits, int32_t n_vocab, SoftmaxStats & st) {
    double max_v = 0.0;
    int32_t n_fin = 0;
    for (int32_t i = 0; i < n_vocab; ++i) {
        const double v = static_cast<double>(logits[i]);
        if (std::isnan(v) || (std::isinf(v) && v > 0.0)) {
            return -2;
        }
        if (std::isfinite(v)) {
            if (n_fin == 0 || v > max_v) {
                max_v = v;
            }
            ++n_fin;
        }
    }
    if (n_fin == 0) {
        return -3;
    }
    double sum_exp = 0.0;
    for (int32_t i = 0; i < n_vocab; ++i) {
        const double v = static_cast<double>(logits[i]);
        if (!std::isfinite(v)) {
            continue;
        }
        sum_exp += std::exp(v - max_v);
    }
    if (!(sum_exp > 0.0) || !std::isfinite(sum_exp)) {
        return -4;
    }
    st.max_val = max_v;
    st.sum_exp = sum_exp;
    st.log_z = std::log(sum_exp);
    st.n_fin = n_fin;
    return 0;
}

} // namespace

// -----------------------------------------------------------------------------
// 1. SHA-256 public helpers
// -----------------------------------------------------------------------------

void sha256_bytes(const uint8_t * data, size_t len, uint8_t out[32]) {
    Sha256Ctx ctx;
    if (len > 0 && data != nullptr) {
        ctx.update(data, len);
    }
    ctx.finalize(out);
}

std::string sha256_hex_digest(const uint8_t digest[32]) {
    static constexpr char kHex[] = "0123456789abcdef";
    std::string s;
    s.resize(64u);
    for (size_t i = 0; i < 32u; ++i) {
        s[2u * i] = kHex[(digest[i] >> 4u) & 0x0Fu];
        s[2u * i + 1u] = kHex[digest[i] & 0x0Fu];
    }
    return s;
}

std::string sha256_hex(const uint8_t * data, size_t len) {
    uint8_t digest[32];
    sha256_bytes(data, len, digest);
    return sha256_hex_digest(digest);
}

// -----------------------------------------------------------------------------
// 2. CKV2 Adaptive Lossless Block Codec
// -----------------------------------------------------------------------------

int32_t ckv2_compress_bytes(
        const uint8_t        * src,
        size_t                 src_len,
        std::vector<uint8_t> & out_wire,
        uint32_t             * out_codec_flags,
        double               * out_ratio) {
    if (src_len > 0 && src == nullptr) {
        return -1;
    }

    const uint64_t num_blocks64 = (src_len == 0)
            ? 0ULL
            : ((static_cast<uint64_t>(src_len) + kCkv2BlockSize - 1ULL) / kCkv2BlockSize);
    if (num_blocks64 > std::numeric_limits<uint32_t>::max()) {
        return -1;
    }
    const uint32_t num_blocks = static_cast<uint32_t>(num_blocks64);

    try {
        uint8_t raw_sha[32];
        sha256_bytes(src, src_len, raw_sha);

        out_wire.clear();
        out_wire.reserve(kCkv2HeaderBytes + src_len + num_blocks * kCkv2BlockHeaderBytes);
        out_wire.resize(kCkv2HeaderBytes, 0u);

        std::array<uint32_t, kHashSize> htab;
        std::vector<uint8_t> xform_buf(kCkv2BlockSize);
        std::vector<uint8_t> cand_rle;
        std::vector<uint8_t> cand_tr;
        std::vector<uint8_t> cand_haar;
        cand_rle.reserve(kCkv2BlockSize + 128u);
        cand_tr.reserve(kCkv2BlockSize + 128u);
        cand_haar.reserve(kCkv2BlockSize + 128u);

        uint32_t codec_flags = 0u;

        for (size_t offset = 0; offset < src_len; offset += kCkv2BlockSize) {
            const size_t blk_len = std::min(static_cast<size_t>(kCkv2BlockSize), src_len - offset);
            const uint8_t * blk = src + offset;

            // Mode 0: raw baseline.
            uint8_t best_mode = kModeRaw;
            size_t best_len = blk_len;
            const uint8_t * best_data = blk;

            // Mode 1: RLE/LZ77.
            encode_rle_lz(blk, blk_len, htab, cand_rle);
            if (cand_rle.size() < best_len) {
                best_mode = kModeRleLz;
                best_len = cand_rle.size();
                best_data = cand_rle.data();
            }

            // Mode 2: 4-lane transpose + bytewise mod-256 delta + RLE/LZ77.
            transpose4_delta_forward(blk, blk_len, xform_buf.data());
            encode_rle_lz(xform_buf.data(), blk_len, htab, cand_tr);
            if (cand_tr.size() < best_len) {
                best_mode = kModeTranspose4Delta;
                best_len = cand_tr.size();
                best_data = cand_tr.data();
            }

            // Mode 3: exact reversible mod-256 S-transform lifting + RLE/LZ77.
            haar_lifting_forward(blk, blk_len, xform_buf.data());
            encode_rle_lz(xform_buf.data(), blk_len, htab, cand_haar);
            if (cand_haar.size() < best_len) {
                best_mode = kModeHaarLifting;
                best_len = cand_haar.size();
                best_data = cand_haar.data();
            }

            codec_flags |= (1u << best_mode);
            out_wire.push_back(best_mode);
            put_le16(out_wire, static_cast<uint16_t>(blk_len));
            put_le16(out_wire, static_cast<uint16_t>(best_len));
            out_wire.insert(out_wire.end(), best_data, best_data + best_len);
        }

        const uint64_t payload_size = static_cast<uint64_t>(out_wire.size() - kCkv2HeaderBytes);

        // Populate header[0..72).
        std::memcpy(out_wire.data(), kCkv2Magic, 4u);
        write_le32(out_wire.data() + 4u, kCkv2Version);
        write_le32(out_wire.data() + 8u, kCkv2BlockSize);
        write_le32(out_wire.data() + 12u, num_blocks);
        write_le64(out_wire.data() + 16u, static_cast<uint64_t>(src_len));
        write_le64(out_wire.data() + 24u, payload_size);
        write_le32(out_wire.data() + 32u, codec_flags);
        write_le32(out_wire.data() + 36u, 0u);
        std::memcpy(out_wire.data() + kCkv2RawShaOffset, raw_sha, 32u);

        // Compute wire_sha256 over header[0..72) || payload[0..payload_size).
        Sha256Ctx wctx;
        wctx.update(out_wire.data(), kCkv2WireShaOffset);
        if (payload_size > 0) {
            wctx.update(out_wire.data() + kCkv2HeaderBytes, static_cast<size_t>(payload_size));
        }
        uint8_t wire_sha[32];
        wctx.finalize(wire_sha);
        std::memcpy(out_wire.data() + kCkv2WireShaOffset, wire_sha, 32u);

        if (out_codec_flags) {
            *out_codec_flags = codec_flags;
        }
        if (out_ratio) {
            *out_ratio = (src_len == 0 || out_wire.empty())
                    ? 0.0
                    : static_cast<double>(src_len) / static_cast<double>(out_wire.size());
        }
        return 0;
    } catch (...) {
        out_wire.clear();
        return -99;
    }
}

int32_t ckv2_decompress_bytes(
        const uint8_t        * wire,
        size_t                 wire_len,
        std::vector<uint8_t> & out_raw,
        uint32_t             * out_codec_flags) {
    out_raw.clear();
    if (!wire || wire_len < kCkv2HeaderBytes) {
        return -1;
    }
    if (std::memcmp(wire, kCkv2Magic, 4u) != 0) {
        return -2;
    }
    const uint32_t version     = read_le32(wire + 4u);
    const uint32_t block_size  = read_le32(wire + 8u);
    const uint32_t num_blocks  = read_le32(wire + 12u);
    const uint64_t raw_size64  = read_le64(wire + 16u);
    const uint64_t pay_size64  = read_le64(wire + 24u);
    const uint32_t codec_flags = read_le32(wire + 32u);
    const uint32_t reserved    = read_le32(wire + 36u);

    if (version != kCkv2Version || block_size != kCkv2BlockSize || reserved != 0u) {
        return -3;
    }
    if (pay_size64 != static_cast<uint64_t>(wire_len - kCkv2HeaderBytes)) {
        return -4;
    }
    const uint64_t expected_blocks = (raw_size64 == 0ULL)
            ? 0ULL
            : ((raw_size64 + block_size - 1ULL) / block_size);
    if (expected_blocks != static_cast<uint64_t>(num_blocks)) {
        return -4;
    }
    constexpr uint32_t kAllModeFlags =
            kCkv2FlagRaw | kCkv2FlagRleLz | kCkv2FlagTranspose4Delta | kCkv2FlagHaarLifting;
    if ((codec_flags & ~kAllModeFlags) != 0u) {
        return -4;
    }
    if (raw_size64 > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
        return -4;
    }

    // Verify wire_sha256 over header[0..72) || payload before decompressing.
    Sha256Ctx wctx;
    wctx.update(wire, kCkv2WireShaOffset);
    if (pay_size64 > 0ULL) {
        wctx.update(wire + kCkv2HeaderBytes, static_cast<size_t>(pay_size64));
    }
    uint8_t calc_wire_sha[32];
    wctx.finalize(calc_wire_sha);
    if (std::memcmp(calc_wire_sha, wire + kCkv2WireShaOffset, 32u) != 0) {
        return -5;
    }

    try {
        const size_t raw_size = static_cast<size_t>(raw_size64);
        out_raw.resize(raw_size);

        const uint8_t * payload = wire + kCkv2HeaderBytes;
        const size_t payload_size = static_cast<size_t>(pay_size64);
        size_t sp = 0;
        size_t dp = 0;
        uint32_t seen_flags = 0u;
        std::vector<uint8_t> tmp(kCkv2BlockSize);

        for (uint32_t b = 0; b < num_blocks; ++b) {
            if (payload_size - sp < kCkv2BlockHeaderBytes) {
                out_raw.clear();
                return -6;
            }
            const uint8_t  mode    = payload[sp];
            const uint16_t raw_len = read_le16(payload + sp + 1u);
            const uint16_t enc_len = read_le16(payload + sp + 3u);
            sp += kCkv2BlockHeaderBytes;

            if (raw_len == 0u || raw_len > block_size) {
                out_raw.clear();
                return -6;
            }
            if (raw_size - dp < static_cast<size_t>(raw_len)) {
                out_raw.clear();
                return -6;
            }
            if (payload_size - sp < static_cast<size_t>(enc_len)) {
                out_raw.clear();
                return -6;
            }
            const uint8_t * blk_data = payload + sp;
            sp += static_cast<size_t>(enc_len);

            if (mode == kModeRaw) {
                if (enc_len != raw_len) {
                    out_raw.clear();
                    return -6;
                }
                std::memcpy(out_raw.data() + dp, blk_data, raw_len);
            } else if (mode == kModeRleLz) {
                if (!decode_rle_lz(blk_data, enc_len, raw_len, out_raw.data() + dp)) {
                    out_raw.clear();
                    return -6;
                }
            } else if (mode == kModeTranspose4Delta) {
                if (!decode_rle_lz(blk_data, enc_len, raw_len, tmp.data())) {
                    out_raw.clear();
                    return -6;
                }
                transpose4_delta_inverse(tmp.data(), raw_len, out_raw.data() + dp);
            } else if (mode == kModeHaarLifting) {
                if (!decode_rle_lz(blk_data, enc_len, raw_len, tmp.data())) {
                    out_raw.clear();
                    return -6;
                }
                haar_lifting_inverse(tmp.data(), raw_len, out_raw.data() + dp);
            } else {
                out_raw.clear();
                return -6;
            }

            seen_flags |= (1u << mode);
            dp += static_cast<size_t>(raw_len);
        }

        if (sp != payload_size || dp != raw_size || seen_flags != codec_flags) {
            out_raw.clear();
            return -6;
        }

        // Defense-in-depth: verify SHA-256 of reconstructed raw bytes.
        uint8_t calc_raw_sha[32];
        sha256_bytes(out_raw.data(), out_raw.size(), calc_raw_sha);
        if (std::memcmp(calc_raw_sha, wire + kCkv2RawShaOffset, 32u) != 0) {
            out_raw.clear();
            return -7;
        }

        if (out_codec_flags) {
            *out_codec_flags = seen_flags;
        }
        return 0;
    } catch (...) {
        out_raw.clear();
        return -99;
    }
}

int32_t ckv2_compress_snapshot(
        struct llama_context * ctx,
        llama_seq_id           seq_id,
        uint8_t              * dst,
        size_t                 dst_cap,
        size_t               * out_compressed_bytes,
        size_t               * out_raw_bytes,
        double               * out_ratio,
        uint32_t             * out_codec_flags) {
    if (!ctx || (dst == nullptr && dst_cap > 0u)) {
        return -1;
    }
    if (seq_id < 0 || static_cast<uint32_t>(seq_id) >= llama_n_seq_max(ctx)) {
        return -3;
    }

    const size_t est_size = llama_state_seq_get_size(ctx, seq_id);
    if (est_size == 0u) {
        return -3;
    }

    try {
        std::vector<uint8_t> raw(est_size);
        const size_t raw_size = llama_state_seq_get_data(ctx, raw.data(), raw.size(), seq_id);
        if (raw_size == 0u || raw_size > est_size) {
            return -4;
        }
        raw.resize(raw_size);

        std::vector<uint8_t> wire;
        uint32_t codec_flags = 0u;
        double ratio = 0.0;
        const int32_t rc = ckv2_compress_bytes(
                raw.data(), raw.size(), wire, &codec_flags, &ratio);
        if (rc != 0) {
            return rc;
        }

        if (out_compressed_bytes) {
            *out_compressed_bytes = wire.size();
        }
        if (out_raw_bytes) {
            *out_raw_bytes = raw.size();
        }
        if (out_ratio) {
            *out_ratio = ratio;
        }
        if (out_codec_flags) {
            *out_codec_flags = codec_flags;
        }

        // Size-probe contract: dst == nullptr && dst_cap == 0 returns 0 without copy.
        if (dst == nullptr) {
            return 0;
        }
        // Fail-closed: never truncate caller buffer.
        if (dst_cap < wire.size()) {
            return -2;
        }

        std::memcpy(dst, wire.data(), wire.size());
        return 0;
    } catch (...) {
        return -99;
    }
}

int32_t ckv2_restore_snapshot(
        struct llama_context * ctx,
        llama_seq_id           dst_seq_id,
        const uint8_t        * src,
        size_t                 src_bytes) {
    if (!ctx || !src || src_bytes < kCkv2HeaderBytes) {
        return -1;
    }
    if (dst_seq_id < 0 || static_cast<uint32_t>(dst_seq_id) >= llama_n_seq_max(ctx)) {
        return -3;
    }

    std::vector<uint8_t> raw;
    const int32_t rc = ckv2_decompress_bytes(src, src_bytes, raw, nullptr);
    if (rc != 0) {
        return rc;
    }
    if (raw.empty()) {
        return -7;
    }

    // Append-only restore: never removes sequence entries from KV memory.
    const size_t loaded = llama_state_seq_set_data(ctx, raw.data(), raw.size(), dst_seq_id);
    if (loaded == 0u) {
        return -8;
    }
    return 0;
}

// -----------------------------------------------------------------------------
// 3. Content-Addressed KV Prefix Tree
// -----------------------------------------------------------------------------

std::string KvPrefixTree::hash_tokens(const llama_token * tokens, int32_t n_tokens) {
    if (n_tokens < 0 || (n_tokens > 0 && tokens == nullptr)) {
        return std::string();
    }
    // Length-prefixed little-endian serialization avoids ambiguity across lengths.
    std::vector<uint8_t> buf(4u + static_cast<size_t>(n_tokens) * 4u);
    write_le32(buf.data(), static_cast<uint32_t>(n_tokens));
    for (int32_t i = 0; i < n_tokens; ++i) {
        write_le32(buf.data() + 4u + static_cast<size_t>(i) * 4u, static_cast<uint32_t>(tokens[i]));
    }
    return sha256_hex(buf.data(), buf.size());
}

int32_t KvPrefixTree::register_prefix(
        const std::string & prefix_hash,
        uint32_t            token_len,
        llama_seq_id        seq_id) {
    if (prefix_hash.empty() || seq_id < 0) {
        return -1;
    }
    auto it = nodes_.find(prefix_hash);
    if (it == nodes_.end()) {
        PrefixNode node;
        node.prefix_hash = prefix_hash;
        node.token_len = token_len;
        node.seq_id = seq_id;
        node.ref_count = 1u;
        nodes_.emplace(prefix_hash, std::move(node));
    } else {
        it->second.token_len = token_len;
        it->second.seq_id = seq_id;
        if (it->second.ref_count == 0u) {
            it->second.ref_count = 1u;
        }
    }
    return 0;
}

const PrefixNode * KvPrefixTree::find(const std::string & prefix_hash) const {
    auto it = nodes_.find(prefix_hash);
    if (it == nodes_.end()) {
        return nullptr;
    }
    return &it->second;
}

const PrefixNode * KvPrefixTree::lookup(const std::string & prefix_hash) {
    auto it = nodes_.find(prefix_hash);
    if (it == nodes_.end()) {
        ++orphan_misses_;
        return nullptr;
    }
    if (it->second.seq_id >= 0 || !it->second.cold_ckv2_blob.empty()) {
        ++it->second.hits;
        return &it->second;
    }
    ++it->second.misses;
    return nullptr;
}

int32_t KvPrefixTree::fork_or_restore(
        struct llama_context * ctx,
        const std::string    & prefix_hash,
        llama_seq_id           dst_seq,
        llama_pos              p0,
        llama_pos              p1) {
    if (!ctx || prefix_hash.empty()) {
        return -1;
    }
    if (dst_seq < 0) {
        return -2;
    }
    if (p0 < -1 || p1 < -1 || (p0 >= 0 && p1 >= 0 && p1 <= p0)) {
        return -2;
    }
    const uint32_t n_seq_max = llama_n_seq_max(ctx);
    if (static_cast<uint32_t>(dst_seq) >= n_seq_max) {
        return -3;
    }

    auto it = nodes_.find(prefix_hash);
    if (it == nodes_.end()) {
        ++orphan_misses_;
        return -10;
    }
    PrefixNode & node = it->second;

    if (node.seq_id >= 0) {
        if (node.seq_id == dst_seq) {
            return -2;
        }
        if (static_cast<uint32_t>(node.seq_id) >= n_seq_max) {
            return -3;
        }
        llama_memory_t mem = llama_get_memory(ctx);
        if (!mem) {
            return -4;
        }
        // Fail-closed guard: when kv_unified is false, llama_kv_cache::seq_cp() performs
        // a cross-stream copy that asserts on partial ranges (only p0 <= 0 && p1 < 0 is safe).
        if (!ctx->get_cparams().kv_unified && (p0 > 0 || p1 >= 0)) {
            return -5;
        }
        // Append-only zero-copy fork: never removes sequence entries from KV memory.
        llama_memory_seq_cp(mem, node.seq_id, dst_seq, p0, p1);
        ++node.hits;
        ++node.ref_count;
        return 0;
    }

    if (!node.cold_ckv2_blob.empty()) {
        const int32_t rc = ckv2_restore_snapshot(
                ctx, dst_seq, node.cold_ckv2_blob.data(), node.cold_ckv2_blob.size());
        if (rc != 0) {
            return rc;
        }
        node.seq_id = dst_seq;
        ++node.cold_restores;
        ++node.hits;
        ++node.ref_count;
        return 0;
    }

    ++node.misses;
    return -11;
}

int32_t KvPrefixTree::evict_to_cold(
        struct llama_context * ctx,
        const std::string    & prefix_hash) {
    if (!ctx || prefix_hash.empty()) {
        return -1;
    }
    auto it = nodes_.find(prefix_hash);
    if (it == nodes_.end()) {
        ++orphan_misses_;
        return -10;
    }
    PrefixNode & node = it->second;
    if (node.seq_id < 0) {
        return node.cold_ckv2_blob.empty() ? -11 : 0;
    }

    size_t comp_bytes = 0;
    size_t raw_bytes = 0;
    double ratio = 0.0;
    uint32_t flags = 0u;
    int32_t rc = ckv2_compress_snapshot(
            ctx, node.seq_id, nullptr, 0u, &comp_bytes, &raw_bytes, &ratio, &flags);
    if (rc != 0) {
        return rc;
    }

    try {
        std::vector<uint8_t> blob(comp_bytes);
        rc = ckv2_compress_snapshot(
                ctx, node.seq_id, blob.data(), blob.size(), &comp_bytes, &raw_bytes, &ratio, &flags);
        if (rc != 0) {
            return rc;
        }
        blob.resize(comp_bytes);
        node.cold_ckv2_blob = std::move(blob);
        // Append-only: mark hot seq_id invalid without removing KV entries from context.
        node.seq_id = -1;
        return 0;
    } catch (...) {
        return -99;
    }
}

PrefixTreeStats KvPrefixTree::stats() const {
    PrefixTreeStats st;
    st.total_nodes = nodes_.size();
    st.total_misses = orphan_misses_;
    for (const auto & kv_pair : nodes_) {
        const PrefixNode & n = kv_pair.second;
        if (n.seq_id >= 0) {
            ++st.hot_nodes;
        }
        if (!n.cold_ckv2_blob.empty()) {
            ++st.cold_nodes;
            st.cold_bytes += n.cold_ckv2_blob.size();
        }
        st.total_hits += n.hits;
        st.total_misses += n.misses;
        st.cold_restores += n.cold_restores;
    }
    return st;
}

// -----------------------------------------------------------------------------
// 4. StreamingLLM + Anchor Salience Policy
// -----------------------------------------------------------------------------

SaliencePlan KvSaliencePolicy::build_salience_plan(
        uint32_t                          seq_len,
        uint32_t                          k_sink,
        uint32_t                          k_recent,
        const std::vector<SalienceSpan> & anchors) {
    SaliencePlan plan;
    plan.seq_len = seq_len;
    plan.retain_bitmap.assign(seq_len, 0u);

    const uint32_t sink_end = std::min(k_sink, seq_len);
    for (uint32_t i = 0; i < sink_end; ++i) {
        plan.retain_bitmap[i] = 1u;
    }

    for (const SalienceSpan & span : anchors) {
        const uint32_t s = std::min(span.start, seq_len);
        const uint32_t e = std::min(span.end, seq_len);
        for (uint32_t i = s; i < e; ++i) {
            plan.retain_bitmap[i] = 1u;
        }
    }

    const uint32_t recent_count = std::min(k_recent, seq_len);
    const uint32_t recent_start = seq_len - recent_count;
    for (uint32_t i = recent_start; i < seq_len; ++i) {
        plan.retain_bitmap[i] = 1u;
    }

    uint32_t retained = 0;
    for (uint8_t flag : plan.retain_bitmap) {
        if (flag != 0u) {
            ++retained;
        }
    }
    plan.retained_count = retained;
    plan.evictable_count = seq_len - retained;
    plan.retention_ratio = (seq_len == 0u)
            ? 0.0
            : static_cast<double>(retained) / static_cast<double>(seq_len);

    // Independently verify coverage directly against the materialized bitmap.
    plan.all_sinks_retained = true;
    for (uint32_t i = 0; i < sink_end; ++i) {
        if (plan.retain_bitmap[i] == 0u) {
            plan.all_sinks_retained = false;
            break;
        }
    }

    plan.all_anchors_retained = true;
    for (const SalienceSpan & span : anchors) {
        const uint32_t s = std::min(span.start, seq_len);
        const uint32_t e = std::min(span.end, seq_len);
        for (uint32_t i = s; i < e; ++i) {
            if (plan.retain_bitmap[i] == 0u) {
                plan.all_anchors_retained = false;
                break;
            }
        }
        if (!plan.all_anchors_retained) {
            break;
        }
    }

    plan.all_recent_retained = true;
    for (uint32_t i = recent_start; i < seq_len; ++i) {
        if (plan.retain_bitmap[i] == 0u) {
            plan.all_recent_retained = false;
            break;
        }
    }

    return plan;
}

int32_t KvSaliencePolicy::verify_salience_kl_drift(
        const float * logits_full,
        const float * logits_salient,
        int32_t       n_vocab,
        double        kl_budget_nats,
        double      * out_kl) {
    if (!logits_full || !logits_salient || n_vocab <= 0 ||
        !std::isfinite(kl_budget_nats) || kl_budget_nats < 0.0) {
        return -1;
    }

    SoftmaxStats st_p;
    int32_t rc = prepare_softmax(logits_full, n_vocab, st_p);
    if (rc != 0) {
        return rc;
    }
    SoftmaxStats st_q;
    rc = prepare_softmax(logits_salient, n_vocab, st_q);
    if (rc != 0) {
        return rc;
    }

    double kl = 0.0;
    for (int32_t i = 0; i < n_vocab; ++i) {
        const double vp = static_cast<double>(logits_full[i]);
        if (!std::isfinite(vp)) {
            continue;
        }
        const double log_p = (vp - st_p.max_val) - st_p.log_z;
        const double p = std::exp(log_p);
        if (p == 0.0) {
            continue;
        }
        const double vq = static_cast<double>(logits_salient[i]);
        if (!std::isfinite(vq)) {
            // Positive probability mass on a masked logit gives KL = +inf.
            kl = std::numeric_limits<double>::infinity();
            break;
        }
        const double log_q = (vq - st_q.max_val) - st_q.log_z;
        kl += p * (log_p - log_q);
    }

    if (std::isnan(kl)) {
        return -4;
    }
    if (kl < 0.0 && kl > -1e-12) {
        kl = 0.0;
    }
    if (out_kl) {
        *out_kl = kl;
    }
    if (!std::isfinite(kl) || kl > kl_budget_nats) {
        return -5;
    }
    return 0;
}

} // namespace kv
} // namespace cyber_llama
