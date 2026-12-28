// SPDX-License-Identifier: MIT
// Provenance-Declaration: cyber-llama fork addition (commit 128a487c7, module kv_capture_adapter; rights MIT-llama-fork; base LICENSE MIT, NOTICE.cyber.md).
// Origin: standard-engineering (captured-KV layout adapter and container plumbing).
// Clean-room: authored for cyber-llama from published algorithms, standard mathematics, public specifications and concept-level design notes; no third-party or sibling-repository code copied (NOTICE.cyber.md section 2).
// Provenance note: author declaration observed on disk; not an independent legal attestation.
// Clean-room deterministic KV capture layout <-> codec block adapter.
// Classical CPU C++17 only; no quantum, GPU or hardware claim.

#include "cyber_llama/kv_capture_adapter.hpp"

#include "cyber_llama/kv_outlier_codec.hpp"
#include "cyber_llama/kv_quant_ladder.hpp"
#include "cyber_llama/shard_kv.hpp"
#include "cyber_llama/spectral_tensor_kv.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <iomanip>
#include <limits>
#include <locale>
#include <map>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace cyber_llama {
namespace kvadapter {

namespace {

constexpr uint8_t kRoleK = 0;
constexpr uint8_t kRoleV = 1;

constexpr uint8_t kContainerFlagLossless = 1u << 0;
constexpr uint8_t kBlockFlagRawLane   = 1u << 0;
constexpr uint8_t kBlockFlagFallback  = 1u << 1;
constexpr uint8_t kBlockFlagLossless  = 1u << 2;

constexpr char kContainerMagic[4] = { 'K', 'V', 'C', 'A' };
constexpr char kBlockMagic[4]     = { 'K', 'V', 'B', '1' };

constexpr uint64_t kFnvOffsetBasis = 14695981039346656037ULL;
constexpr uint64_t kFnvPrime       = 1099511628211ULL;

// -----------------------------------------------------------------------------
// SHA-256 / FNV-1a 64
// -----------------------------------------------------------------------------

struct Sha256 {
    uint32_t state[8];
    uint64_t total;
    uint8_t  buf[64];
    size_t   buf_len;

    void reset() {
        state[0] = 0x6a09e667u; state[1] = 0xbb67ae85u;
        state[2] = 0x3c6ef372u; state[3] = 0xa54ff53au;
        state[4] = 0x510e527fu; state[5] = 0x9b05688cu;
        state[6] = 0x1f83d9abu; state[7] = 0x5be0cd19u;
        total = 0;
        buf_len = 0;
    }

    static uint32_t rotr(uint32_t x, uint32_t n) {
        return (x >> n) | (x << (32u - n));
    }

    void block(const uint8_t * p) {
        static const uint32_t K[64] = {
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
            0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u,
        };
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = (static_cast<uint32_t>(p[i * 4]) << 24) |
                   (static_cast<uint32_t>(p[i * 4 + 1]) << 16) |
                   (static_cast<uint32_t>(p[i * 4 + 2]) << 8) |
                   static_cast<uint32_t>(p[i * 4 + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = state[0], b = state[1], c = state[2], d = state[3];
        uint32_t e = state[4], f = state[5], g = state[6], hh = state[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            const uint32_t ch = (e & f) ^ ((~e) & g);
            const uint32_t t1 = hh + S1 + ch + K[i] + w[i];
            const uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t t2 = S0 + maj;
            hh = g; g = f; f = e; e = d + t1;
            d = c; c = b; b = a; a = t1 + t2;
        }
        state[0] += a; state[1] += b; state[2] += c; state[3] += d;
        state[4] += e; state[5] += f; state[6] += g; state[7] += hh;
    }

    void update(const uint8_t * data, size_t len) {
        total += static_cast<uint64_t>(len);
        while (len > 0) {
            const size_t take = std::min(len, sizeof(buf) - buf_len);
            if (take > 0) std::memcpy(buf + buf_len, data, take);
            buf_len += take;
            data += take;
            len -= take;
            if (buf_len == sizeof(buf)) {
                block(buf);
                buf_len = 0;
            }
        }
    }

    void final(uint8_t out[32]) {
        const uint64_t bits = total * 8ull;
        const uint8_t one = 0x80u;
        update(&one, 1);
        const uint8_t zero = 0;
        while (buf_len != 56) update(&zero, 1);
        uint8_t len_be[8];
        for (int i = 0; i < 8; ++i) {
            len_be[i] = static_cast<uint8_t>(bits >> (56 - 8 * i));
        }
        update(len_be, 8);
        for (int i = 0; i < 8; ++i) {
            out[i * 4]     = static_cast<uint8_t>(state[i] >> 24);
            out[i * 4 + 1] = static_cast<uint8_t>(state[i] >> 16);
            out[i * 4 + 2] = static_cast<uint8_t>(state[i] >> 8);
            out[i * 4 + 3] = static_cast<uint8_t>(state[i]);
        }
    }
};

void sha256_update_hex(const uint8_t * data, size_t len, uint8_t out[32]) {
    Sha256 s;
    s.reset();
    if (len > 0) s.update(data, len);
    s.final(out);
}

uint64_t fnv1a64_raw(const uint8_t * data, size_t len, uint64_t seed) {
    uint64_t h = seed;
    for (size_t i = 0; i < len; ++i) {
        h ^= static_cast<uint64_t>(data[i]);
        h *= kFnvPrime;
    }
    return h;
}

// -----------------------------------------------------------------------------
// Little-endian scalar helpers
// -----------------------------------------------------------------------------

void put_u16(uint8_t * p, uint16_t v) {
    p[0] = static_cast<uint8_t>(v & 0xffu);
    p[1] = static_cast<uint8_t>((v >> 8) & 0xffu);
}
void put_u32(uint8_t * p, uint32_t v) {
    for (int i = 0; i < 4; ++i) p[i] = static_cast<uint8_t>((v >> (8 * i)) & 0xffu);
}
void put_u64(uint8_t * p, uint64_t v) {
    for (int i = 0; i < 8; ++i) p[i] = static_cast<uint8_t>((v >> (8 * i)) & 0xffu);
}
uint16_t get_u16(const uint8_t * p) {
    return static_cast<uint16_t>(p[0]) | static_cast<uint16_t>(p[1] << 8);
}
uint32_t get_u32(const uint8_t * p) {
    return static_cast<uint32_t>(p[0]) |
           (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) |
           (static_cast<uint32_t>(p[3]) << 24);
}
uint64_t get_u64(const uint8_t * p) {
    uint64_t v = 0;
    for (int i = 0; i < 8; ++i) v |= static_cast<uint64_t>(p[i]) << (8 * i);
    return v;
}

// -----------------------------------------------------------------------------
// IEEE binary32 / binary16 conversion (deterministic round-to-nearest-even)
// -----------------------------------------------------------------------------

float half_to_float(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp = static_cast<uint32_t>((h >> 10) & 0x1fu);
    const uint32_t mant = static_cast<uint32_t>(h & 0x3ffu);
    uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            uint32_t m = mant;
            int e = -14;
            while ((m & 0x400u) == 0u) {
                m <<= 1;
                --e;
            }
            m &= 0x3ffu;
            bits = sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7f800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

bool float_to_half(float f, uint16_t & out) {
    if (!std::isfinite(f)) return false;
    uint32_t x = 0;
    std::memcpy(&x, &f, sizeof(x));
    const uint32_t sign = (x >> 16) & 0x8000u;
    const uint32_t exp_raw = (x >> 23) & 0xffu;
    const uint32_t mant = x & 0x7fffffu;
    if (exp_raw == 0xffu) return false;
    const int32_t exp = static_cast<int32_t>(exp_raw) - 127;
    if (exp > 15) return false;
    if (exp >= -14) {
        uint32_t h_exp = static_cast<uint32_t>(exp + 15);
        const uint32_t rem = mant & 0x1fffu;
        uint32_t q = mant >> 13;
        if (rem > 0x1000u || (rem == 0x1000u && (q & 1u))) ++q;
        if (q == 0x400u) {
            q = 0;
            ++h_exp;
        }
        if (h_exp >= 31u) return false;
        out = static_cast<uint16_t>(sign | (h_exp << 10) | q);
        return true;
    }
    if (exp < -25) {
        out = static_cast<uint16_t>(sign);
        return true;
    }
    const uint32_t m = mant | 0x800000u;
    const int32_t rshift = -exp - 1;
    uint32_t q = 0;
    if (rshift > 0 && rshift < 32) {
        const uint32_t rem_mask = (1u << rshift) - 1u;
        const uint32_t rem = m & rem_mask;
        q = m >> rshift;
        const uint32_t half_bit = 1u << (rshift - 1);
        if (rem > half_bit || (rem == half_bit && (q & 1u))) ++q;
    } else if (rshift == 0) {
        q = m;
    }
    if (q >= 0x400u) {
        out = static_cast<uint16_t>(sign | 0x0400u);
    } else {
        out = static_cast<uint16_t>(sign | (q & 0x3ffu));
    }
    return true;
}

// -----------------------------------------------------------------------------
// Descriptor / layout helpers
// -----------------------------------------------------------------------------

uint32_t elem_size_bytes(KvStorage storage) {
    return storage == KvStorage::F16 ? 2u : 4u;
}

bool validate_layout_internal(const KvLayoutDesc & l, std::string * reason) {
    auto fail = [&](const char * tok) {
        if (reason != nullptr) *reason = tok;
        return false;
    };
    if (l.slots == 0 || l.slots > kMaxSlots) return fail("NODATA:bounds-exceeded");
    if (l.kv_heads == 0 || l.kv_heads > kMaxKvHeads) return fail("NODATA:bounds-exceeded");
    if (l.tokens == 0 || l.tokens > kMaxTokens) return fail("NODATA:bounds-exceeded");
    if (l.head_dim == 0 || l.head_dim > kMaxHeadDim) return fail("NODATA:bounds-exceeded");
    if (l.storage != KvStorage::F32 && l.storage != KvStorage::F16) {
        return fail("NODATA:invalid-descriptor");
    }
    if (l.order != KvOrder::TokenMajor && l.order != KvOrder::HeadMajor) {
        return fail("NODATA:invalid-descriptor");
    }
    if (l.streams != KvStreams::PerSlot && l.streams != KvStreams::SplitStreams) {
        return fail("NODATA:invalid-descriptor");
    }
    const uint64_t width = static_cast<uint64_t>(l.kv_heads) * l.head_dim;
    if (width == 0 || width > kMaxWidth) return fail("NODATA:bounds-exceeded");
    const uint64_t mat_elems = static_cast<uint64_t>(l.tokens) * width;
    if (mat_elems == 0 || mat_elems > kMaxElements) return fail("NODATA:bounds-exceeded");
    if (mat_elems > kMaxElements / 2ull) return fail("NODATA:bounds-exceeded");
    const uint64_t matrices = static_cast<uint64_t>(l.slots) * 2ull;
    if (matrices > kMaxElements || mat_elems > kMaxElements / matrices) {
        return fail("NODATA:bounds-exceeded");
    }
    const uint64_t total_elems = mat_elems * matrices;
    if (total_elems > kMaxElements) return fail("NODATA:bounds-exceeded");
    const uint64_t raw = total_elems * elem_size_bytes(l.storage);
    if (raw > kMaxRawBytes) return fail("NODATA:bounds-exceeded");
    if (reason != nullptr) *reason = "OK";
    return true;
}

uint64_t expected_raw_bytes_internal(const KvLayoutDesc & layout) {
    const uint64_t width = static_cast<uint64_t>(layout.kv_heads) * layout.head_dim;
    const uint64_t total_elems = static_cast<uint64_t>(layout.slots) * 2ull *
                                 static_cast<uint64_t>(layout.tokens) * width;
    return total_elems * elem_size_bytes(layout.storage);
}

uint64_t matrix_base_elements(const KvLayoutDesc & l, uint32_t slot, uint8_t role) {
    const uint64_t width = static_cast<uint64_t>(l.kv_heads) * l.head_dim;
    const uint64_t mat_elems = static_cast<uint64_t>(l.tokens) * width;
    uint64_t index = 0;
    if (l.streams == KvStreams::PerSlot) {
        index = static_cast<uint64_t>(slot) * 2ull + role;
    } else {
        index = static_cast<uint64_t>(role) * l.slots + slot;
    }
    return index * mat_elems;
}

uint64_t within_matrix_element(const KvLayoutDesc & l, uint32_t token,
                               uint32_t head, uint32_t d) {
    const uint64_t width = static_cast<uint64_t>(l.kv_heads) * l.head_dim;
    if (l.order == KvOrder::TokenMajor) {
        return static_cast<uint64_t>(token) * width +
               static_cast<uint64_t>(head) * l.head_dim + d;
    }
    return (static_cast<uint64_t>(head) * l.tokens + token) * l.head_dim + d;
}

uint64_t source_element_offset(const KvLayoutDesc & l, uint32_t slot, uint8_t role,
                               uint32_t token, uint32_t head, uint32_t d) {
    return matrix_base_elements(l, slot, role) +
           within_matrix_element(l, token, head, d);
}

uint64_t source_byte_offset(const KvLayoutDesc & l, uint32_t slot, uint8_t role,
                            uint32_t token_start) {
    const uint64_t elem = elem_size_bytes(l.storage);
    return (matrix_base_elements(l, slot, role) +
            within_matrix_element(l, token_start, 0, 0)) * elem;
}

// -----------------------------------------------------------------------------
// Raw bytes <-> canonical layer extraction / scatter
// -----------------------------------------------------------------------------

bool deserialize_storage(const uint8_t * src, size_t n, KvStorage storage,
                         float * dst, bool * nonfinite) {
    if (nonfinite != nullptr) *nonfinite = false;
    if (storage == KvStorage::F32) {
        for (size_t i = 0; i < n; ++i) {
            const uint32_t bits = get_u32(src + i * 4);
            float f = 0.0f;
            std::memcpy(&f, &bits, sizeof(f));
            if (!std::isfinite(f)) {
                if (nonfinite != nullptr) *nonfinite = true;
                return false;
            }
            dst[i] = f;
        }
        return true;
    }
    for (size_t i = 0; i < n; ++i) {
        const uint16_t h = get_u16(src + i * 2);
        const float f = half_to_float(h);
        if (!std::isfinite(f)) {
            if (nonfinite != nullptr) *nonfinite = true;
            return false;
        }
        dst[i] = f;
    }
    return true;
}

bool serialize_storage(const float * src, size_t n, KvStorage storage,
                       uint8_t * dst, bool * nonfinite) {
    if (nonfinite != nullptr) *nonfinite = false;
    if (storage == KvStorage::F32) {
        for (size_t i = 0; i < n; ++i) {
            if (!std::isfinite(src[i])) {
                if (nonfinite != nullptr) *nonfinite = true;
                return false;
            }
            uint32_t bits = 0;
            std::memcpy(&bits, &src[i], sizeof(bits));
            put_u32(dst + i * 4, bits);
        }
        return true;
    }
    for (size_t i = 0; i < n; ++i) {
        uint16_t h = 0;
        if (!float_to_half(src[i], h)) {
            if (nonfinite != nullptr) *nonfinite = true;
            return false;
        }
        put_u16(dst + i * 2, h);
    }
    return true;
}

bool gather_block_bytes_from_raw(const KvLayoutDesc & l, const uint8_t * raw,
                                 uint32_t slot, uint8_t role, uint32_t token_start,
                                 uint32_t rows, uint8_t * dst) {
    const uint32_t width = static_cast<uint32_t>(
            static_cast<uint64_t>(l.kv_heads) * l.head_dim);
    const uint32_t elem = elem_size_bytes(l.storage);
    for (uint32_t r = 0; r < rows; ++r) {
        const uint32_t token = token_start + r;
        for (uint32_t col = 0; col < width; ++col) {
            const uint32_t head = col / l.head_dim;
            const uint32_t d = col % l.head_dim;
            const uint64_t src_off = source_element_offset(l, slot, role, token, head, d) * elem;
            const uint64_t dst_off = (static_cast<uint64_t>(r) * width + col) * elem;
            std::memcpy(dst + dst_off, raw + src_off, elem);
        }
    }
    return true;
}

bool scatter_block_bytes_to_raw(const KvLayoutDesc & l, uint32_t slot, uint8_t role,
                                uint32_t token_start, uint32_t rows,
                                const uint8_t * canonical, uint8_t * raw) {
    const uint32_t width = static_cast<uint32_t>(
            static_cast<uint64_t>(l.kv_heads) * l.head_dim);
    const uint32_t elem = elem_size_bytes(l.storage);
    for (uint32_t r = 0; r < rows; ++r) {
        const uint32_t token = token_start + r;
        for (uint32_t col = 0; col < width; ++col) {
            const uint32_t head = col / l.head_dim;
            const uint32_t d = col % l.head_dim;
            const uint64_t dst_off = source_element_offset(l, slot, role, token, head, d) * elem;
            const uint64_t src_off = (static_cast<uint64_t>(r) * width + col) * elem;
            std::memcpy(raw + dst_off, canonical + src_off, elem);
        }
    }
    return true;
}

const std::vector<float> & layer_matrix_data(const KvCapture & cap, uint32_t slot,
                                             uint8_t role) {
    return role == kRoleK ? cap.layers[slot].K.data : cap.layers[slot].V.data;
}

std::vector<float> & layer_matrix_data_mut(KvCapture & cap, uint32_t slot, uint8_t role) {
    return role == kRoleK ? cap.layers[slot].K.data : cap.layers[slot].V.data;
}

KvAdapterStatus decode_raw_into_layers(const KvLayoutDesc & l, const uint8_t * raw,
                                       size_t raw_len, std::vector<KvLayer> & layers) {
    if (raw_len != expected_raw_bytes_internal(l) || raw == nullptr) {
        return KvAdapterStatus::TruncatedData;
    }
    const uint32_t width = static_cast<uint32_t>(
            static_cast<uint64_t>(l.kv_heads) * l.head_dim);
    const uint32_t elem = elem_size_bytes(l.storage);
    layers.assign(l.slots, KvLayer{});
    for (uint32_t s = 0; s < l.slots; ++s) {
        layers[s].slot = s;
        for (uint8_t role = 0; role < 2; ++role) {
            KvMatrix & m = role == kRoleK ? layers[s].K : layers[s].V;
            m.rows = l.tokens;
            m.cols = width;
            m.data.resize(static_cast<size_t>(l.tokens) * width);
            std::vector<uint8_t> bytes(static_cast<size_t>(l.tokens) * width * elem);
            gather_block_bytes_from_raw(l, raw, s, role, 0, l.tokens, bytes.data());
            bool nonfinite = false;
            if (!deserialize_storage(bytes.data(), m.data.size(), l.storage,
                                     m.data.data(), &nonfinite)) {
                return nonfinite ? KvAdapterStatus::NonFiniteInput
                                 : KvAdapterStatus::ShapeMismatch;
            }
        }
    }
    return KvAdapterStatus::Ok;
}

// -----------------------------------------------------------------------------
// Minimal JSON object reader for capture_meta.json
// -----------------------------------------------------------------------------

std::string trim_ws(const std::string & s) {
    size_t a = 0;
    size_t b = s.size();
    while (a < b && (s[a] == ' ' || s[a] == '\t' || s[a] == '\r' || s[a] == '\n')) ++a;
    while (b > a && (s[b - 1] == ' ' || s[b - 1] == '\t' || s[b - 1] == '\r' || s[b - 1] == '\n')) --b;
    return s.substr(a, b - a);
}

bool json_parse_string(const std::string & s, size_t & i, std::string & out) {
    if (i >= s.size() || s[i] != '"') return false;
    ++i;
    out.clear();
    while (i < s.size()) {
        const char c = s[i++];
        if (c == '"') return true;
        if (c == '\\') {
            if (i >= s.size()) return false;
            const char e = s[i++];
            switch (e) {
                case '"': out.push_back('"'); break;
                case '\\': out.push_back('\\'); break;
                case '/': out.push_back('/'); break;
                case 'b': out.push_back('\b'); break;
                case 'f': out.push_back('\f'); break;
                case 'n': out.push_back('\n'); break;
                case 'r': out.push_back('\r'); break;
                case 't': out.push_back('\t'); break;
                case 'u': {
                    if (i + 4 > s.size()) return false;
                    uint32_t cp = 0;
                    for (int k = 0; k < 4; ++k) {
                        const char h = s[i++];
                        cp <<= 4;
                        if (h >= '0' && h <= '9') cp |= static_cast<uint32_t>(h - '0');
                        else if (h >= 'a' && h <= 'f') cp |= static_cast<uint32_t>(h - 'a' + 10);
                        else if (h >= 'A' && h <= 'F') cp |= static_cast<uint32_t>(h - 'A' + 10);
                        else return false;
                    }
                    if (cp > 0x7fu) return false;
                    out.push_back(static_cast<char>(cp));
                    break;
                }
                default: return false;
            }
        } else {
            if (static_cast<unsigned char>(c) < 0x20) return false;
            out.push_back(c);
        }
    }
    return false;
}

bool scan_json_value(const std::string & s, size_t & i, std::string & raw) {
    if (i >= s.size()) return false;
    const size_t start = i;
    const char c = s[i];
    if (c == '"') {
        std::string tmp;
        if (!json_parse_string(s, i, tmp)) return false;
        raw = s.substr(start, i - start);
        return true;
    }
    if (c == '{' || c == '[') {
        const char open = c;
        const char close = c == '{' ? '}' : ']';
        int depth = 0;
        bool in_str = false;
        bool esc = false;
        while (i < s.size()) {
            const char x = s[i++];
            if (in_str) {
                if (esc) esc = false;
                else if (x == '\\') esc = true;
                else if (x == '"') in_str = false;
                continue;
            }
            if (x == '"') { in_str = true; continue; }
            if (x == open) ++depth;
            else if (x == close) {
                --depth;
                if (depth == 0) {
                    raw = s.substr(start, i - start);
                    return true;
                }
            }
        }
        return false;
    }
    while (i < s.size() && s[i] != ',' && s[i] != '}' && s[i] != ']' &&
           s[i] != ' ' && s[i] != '\t' && s[i] != '\r' && s[i] != '\n') ++i;
    if (i == start) return false;
    raw = s.substr(start, i - start);
    return true;
}

bool parse_json_object(const std::string & s, std::map<std::string, std::string> & out) {
    out.clear();
    size_t i = 0;
    while (i < s.size() && (s[i] == ' ' || s[i] == '\t' || s[i] == '\r' || s[i] == '\n')) ++i;
    if (i >= s.size() || s[i] != '{') return false;
    ++i;
    while (true) {
        while (i < s.size() && (s[i] == ' ' || s[i] == '\t' || s[i] == '\r' || s[i] == '\n')) ++i;
        if (i >= s.size()) return false;
        if (s[i] == '}') { ++i; break; }
        std::string key;
        if (!json_parse_string(s, i, key)) return false;
        while (i < s.size() && (s[i] == ' ' || s[i] == '\t' || s[i] == '\r' || s[i] == '\n')) ++i;
        if (i >= s.size() || s[i] != ':') return false;
        ++i;
        while (i < s.size() && (s[i] == ' ' || s[i] == '\t' || s[i] == '\r' || s[i] == '\n')) ++i;
        std::string raw;
        if (!scan_json_value(s, i, raw)) return false;
        if (out.count(key) != 0) return false;
        out[key] = raw;
        while (i < s.size() && (s[i] == ' ' || s[i] == '\t' || s[i] == '\r' || s[i] == '\n')) ++i;
        if (i >= s.size()) return false;
        if (s[i] == ',') { ++i; continue; }
        if (s[i] == '}') { ++i; break; }
        return false;
    }
    while (i < s.size() && (s[i] == ' ' || s[i] == '\t' || s[i] == '\r' || s[i] == '\n')) ++i;
    return i == s.size();
}

bool json_string_value(const std::string & raw, std::string & out) {
    size_t i = 0;
    if (raw.size() < 2 || raw.front() != '"') return false;
    if (!json_parse_string(raw, i, out)) return false;
    return i == raw.size();
}

bool parse_u64_strict(const std::string & s, uint64_t & out) {
    if (s.empty()) return false;
    uint64_t v = 0;
    for (char c : s) {
        if (c < '0' || c > '9') return false;
        const uint64_t d = static_cast<uint64_t>(c - '0');
        if (v > (std::numeric_limits<uint64_t>::max() - d) / 10ull) return false;
        v = v * 10ull + d;
    }
    out = v;
    return true;
}

bool parse_u32_strict(const std::string & s, uint32_t & out) {
    uint64_t v = 0;
    if (!parse_u64_strict(s, v)) return false;
    if (v > std::numeric_limits<uint32_t>::max()) return false;
    out = static_cast<uint32_t>(v);
    return true;
}

bool parse_json_u32(const std::map<std::string, std::string> & fields,
                    const char * key, uint32_t & out) {
    auto it = fields.find(key);
    if (it == fields.end()) return false;
    return parse_u32_strict(it->second, out);
}

bool parse_json_u64(const std::map<std::string, std::string> & fields,
                    const char * key, uint64_t & out) {
    auto it = fields.find(key);
    if (it == fields.end()) return false;
    return parse_u64_strict(it->second, out);
}

bool is_hex64(const std::string & s) {
    if (s.size() != 64) return false;
    for (char c : s) {
        if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F'))) {
            return false;
        }
    }
    return true;
}

// -----------------------------------------------------------------------------
// Block planning
// -----------------------------------------------------------------------------

struct BlockPlan {
    uint32_t slot = 0;
    uint8_t  role = 0;
    uint32_t token_start = 0;
    uint32_t rows = 0;
    uint32_t cols = 0;
};

KvAdapterStatus expected_block_count(const KvLayoutDesc & layout,
                                     KvBlockGranularity g, uint64_t & count) {
    uint64_t c = 0;
    if (g == KvBlockGranularity::PerLayerRole) {
        c = static_cast<uint64_t>(layout.slots) * 2ull;
    } else if (g == KvBlockGranularity::PerTokenRow) {
        c = static_cast<uint64_t>(layout.slots) * 2ull * layout.tokens;
    } else {
        return KvAdapterStatus::InvalidConfig;
    }
    if (c == 0 || c > kMaxBlocks) return KvAdapterStatus::BoundsExceeded;
    count = c;
    return KvAdapterStatus::Ok;
}

KvAdapterStatus build_block_plan(const KvLayoutDesc & layout, KvBlockGranularity g,
                                 std::vector<BlockPlan> & plan) {
    uint64_t count = 0;
    const KvAdapterStatus st = expected_block_count(layout, g, count);
    if (st != KvAdapterStatus::Ok) return st;
    const uint32_t width = static_cast<uint32_t>(
            static_cast<uint64_t>(layout.kv_heads) * layout.head_dim);
    plan.clear();
    plan.reserve(static_cast<size_t>(count));
    for (uint32_t s = 0; s < layout.slots; ++s) {
        for (uint8_t role = 0; role < 2; ++role) {
            if (g == KvBlockGranularity::PerLayerRole) {
                plan.push_back(BlockPlan{s, role, 0, layout.tokens, width});
            } else {
                for (uint32_t t = 0; t < layout.tokens; ++t) {
                    plan.push_back(BlockPlan{s, role, t, 1, width});
                }
            }
        }
    }
    return plan.size() == static_cast<size_t>(count)
            ? KvAdapterStatus::Ok : KvAdapterStatus::BoundsExceeded;
}

// -----------------------------------------------------------------------------
// Metrics
// -----------------------------------------------------------------------------

struct MetricSums {
    double err_sq = 0.0;
    double ref_sq = 0.0;
    double abs_sum = 0.0;
    double max_abs = 0.0;
    double rel = 0.0;
    double mae = 0.0;
    bool ok = false;
};

MetricSums compute_metric_sums(const float * ref, const float * got, size_t n) {
    MetricSums m;
    if (ref == nullptr || got == nullptr || n == 0) return m;
    for (size_t i = 0; i < n; ++i) {
        const double r = static_cast<double>(ref[i]);
        const double g = static_cast<double>(got[i]);
        if (!std::isfinite(r) || !std::isfinite(g)) return m;
        const double d = r - g;
        m.err_sq += d * d;
        m.ref_sq += r * r;
        m.abs_sum += std::fabs(d);
        if (std::fabs(d) > m.max_abs) m.max_abs = std::fabs(d);
    }
    if (!std::isfinite(m.err_sq) || !std::isfinite(m.ref_sq)) return m;
    if (m.ref_sq <= 1e-300) {
        m.rel = (m.err_sq <= 1e-300) ? 0.0 : 1.0;
    } else {
        m.rel = std::sqrt(m.err_sq / m.ref_sq);
    }
    m.mae = m.abs_sum / static_cast<double>(n);
    m.ok = std::isfinite(m.rel) && std::isfinite(m.mae) && std::isfinite(m.max_abs);
    return m;
}

// -----------------------------------------------------------------------------
// Codec dispatch
// -----------------------------------------------------------------------------

bool is_pow2_u32(uint32_t v) {
    return v != 0 && (v & (v - 1u)) == 0;
}

KvAdapterStatus codec_encode_block(const KvAdapterConfig & cfg,
                                   const float * data, uint32_t rows, uint32_t cols,
                                   std::vector<uint8_t> & wire,
                                   std::vector<float> & recon) {
    wire.clear();
    recon.clear();
    const size_t n = static_cast<size_t>(rows) * cols;
    if (n == 0) return KvAdapterStatus::ShapeMismatch;

    switch (cfg.codec) {
        case KvCodecId::Astr: {
            astr::AstrConfig ac;
            ac.max_rank = std::min<uint32_t>(cfg.max_rank, astr::kAstrMaxRank);
            ac.min_rank = 0;
            ac.enforce_error_budget = true;
            ac.max_rel_error = cfg.max_rel_error;
            ac.target_ratio = 0.0;
            ac.lossless_fallback = cfg.allow_raw_fallback;
            ac.force_lossless = false;
            ac.lossless_on_outlier_or_high_entropy = true;
            if (!astr::astr_config_valid(ac)) return KvAdapterStatus::CodecEncodeFailed;
            astr::AstrStats st;
            const int32_t rc = astr::astr_kv_compress(
                    data, rows, cols, nullptr, ac, wire, &st);
            if (rc != static_cast<int32_t>(astr::AstrStatus::Ok) || wire.empty()) {
                wire.clear();
                return KvAdapterStatus::CodecEncodeFailed;
            }
            uint32_t ot = 0;
            uint32_t od = 0;
            const int32_t drc = astr::astr_kv_decompress(
                    wire.data(), wire.size(), recon, &ot, &od, nullptr);
            if (drc != static_cast<int32_t>(astr::AstrStatus::Ok) ||
                ot != rows || od != cols || recon.size() != n) {
                wire.clear();
                recon.clear();
                return KvAdapterStatus::CodecEncodeFailed;
            }
            return KvAdapterStatus::Ok;
        }
        case KvCodecId::Shard: {
            shardkv::ShardKvConfig sc;
            sc.max_rank = std::min<uint32_t>(cfg.max_rank, 64u);
            sc.group_size = cfg.quant_block_size;
            sc.target_residual_bits = static_cast<double>(cfg.quant_bits);
            sc.rotate = cfg.rotate && is_pow2_u32(cols);
            sc.allow_lossless_fallback = cfg.allow_raw_fallback;
            sc.force_lossless = false;
            sc.max_rel_error = cfg.max_rel_error;
            sc.max_dim = 1024;
            sc.max_tokens = std::min<uint32_t>(kMaxTokens, 65536u);
            sc.max_elements = 1ull << 20;
            if (!shardkv::shard_kv_config_valid(sc)) return KvAdapterStatus::CodecEncodeFailed;
            shardkv::ShardKvStats st;
            const shardkv::ShardKvStatus rc = shardkv::shard_kv_encode(
                    data, rows, cols, nullptr, sc, wire, &st);
            if (rc != shardkv::ShardKvStatus::Ok || wire.empty()) {
                wire.clear();
                return KvAdapterStatus::CodecEncodeFailed;
            }
            uint32_t ot = 0;
            uint32_t od = 0;
            const shardkv::ShardKvStatus drc = shardkv::shard_kv_decode(
                    wire.data(), wire.size(), recon, &ot, &od, nullptr);
            if (drc != shardkv::ShardKvStatus::Ok ||
                ot != rows || od != cols || recon.size() != n) {
                wire.clear();
                recon.clear();
                return KvAdapterStatus::CodecEncodeFailed;
            }
            return KvAdapterStatus::Ok;
        }
        case KvCodecId::KvQuantLadder: {
            kvquant::KvQuantConfig qc;
            qc.block_size = cfg.quant_block_size;
            qc.bits = cfg.quant_bits;
            qc.mode = kvquant::KvQuantMode::Symmetric;
            qc.rotate = cfg.rotate;
            qc.lossless_raw = false;
            if (!kvquant::kv_quant_config_valid(qc)) return KvAdapterStatus::CodecEncodeFailed;
            kvquant::KvQuantStats st;
            const kvquant::KvQuantStatus rc = kvquant::kv_quant_encode(
                    data, n, qc, wire, &st);
            if (rc != kvquant::KvQuantStatus::Ok || wire.empty()) {
                wire.clear();
                return KvAdapterStatus::CodecEncodeFailed;
            }
            kvquant::KvQuantStats dst;
            const kvquant::KvQuantStatus drc = kvquant::kv_quant_decode(
                    wire.data(), wire.size(), recon, &dst);
            if (drc != kvquant::KvQuantStatus::Ok || recon.size() != n) {
                wire.clear();
                recon.clear();
                return KvAdapterStatus::CodecEncodeFailed;
            }
            return KvAdapterStatus::Ok;
        }
        case KvCodecId::Outlier: {
            kvoutlier::KvOutlierConfig oc;
            oc.block_size = cfg.quant_block_size;
            oc.outlier_k = cfg.outlier_k;
            oc.select_mode = cfg.outlier_channel_mode
                    ? kvoutlier::KvOutlierSelectMode::Channel
                    : kvoutlier::KvOutlierSelectMode::Coordinate;
            oc.outlier_precision = cfg.outlier_f16
                    ? kvoutlier::KvOutlierPrecision::F16
                    : kvoutlier::KvOutlierPrecision::F32;
            oc.base_bits = static_cast<uint8_t>(
                    std::min<uint32_t>(std::max<uint32_t>(cfg.quant_bits, 2u), 8u));
            oc.min_bits = 2;
            oc.max_bits = 8;
            oc.rotate = cfg.rotate;
            oc.adaptive_bits = true;
            oc.target_rel_error = cfg.max_rel_error;
            oc.exact_fallback = cfg.allow_raw_fallback;
            if (!kvoutlier::kv_outlier_config_valid(oc, cols)) {
                return KvAdapterStatus::CodecEncodeFailed;
            }
            kvoutlier::KvOutlierStats st;
            const kvoutlier::KvOutlierStatus rc = kvoutlier::kv_outlier_encode_block(
                    data, rows, cols, oc, wire, &st);
            if (rc != kvoutlier::KvOutlierStatus::Ok || wire.empty()) {
                wire.clear();
                return KvAdapterStatus::CodecEncodeFailed;
            }
            std::vector<float> dec;
            size_t dr = 0;
            size_t dw = 0;
            const kvoutlier::KvOutlierStatus drc = kvoutlier::kv_outlier_decode_block(
                    wire.data(), wire.size(), dec, dr, dw, nullptr);
            if (drc != kvoutlier::KvOutlierStatus::Ok ||
                dr != rows || dw != cols || dec.size() != n) {
                wire.clear();
                recon.clear();
                return KvAdapterStatus::CodecEncodeFailed;
            }
            recon = std::move(dec);
            return KvAdapterStatus::Ok;
        }
        case KvCodecId::Raw:
        default:
            return KvAdapterStatus::InvalidConfig;
    }
}

KvAdapterStatus codec_decode_block(KvCodecId codec, const uint8_t * wire, size_t wire_len,
                                   uint32_t rows, uint32_t cols,
                                   std::vector<float> & out) {
    out.clear();
    const size_t n = static_cast<size_t>(rows) * cols;
    if (wire == nullptr || wire_len == 0 || n == 0) {
        return KvAdapterStatus::CodecDecodeFailed;
    }
    switch (codec) {
        case KvCodecId::Astr: {
            uint32_t ot = 0;
            uint32_t od = 0;
            const int32_t rc = astr::astr_kv_decompress(
                    wire, wire_len, out, &ot, &od, nullptr);
            if (rc != static_cast<int32_t>(astr::AstrStatus::Ok) ||
                ot != rows || od != cols || out.size() != n) {
                out.clear();
                return KvAdapterStatus::CodecDecodeFailed;
            }
            return KvAdapterStatus::Ok;
        }
        case KvCodecId::Shard: {
            uint32_t ot = 0;
            uint32_t od = 0;
            const shardkv::ShardKvStatus rc = shardkv::shard_kv_decode(
                    wire, wire_len, out, &ot, &od, nullptr);
            if (rc != shardkv::ShardKvStatus::Ok ||
                ot != rows || od != cols || out.size() != n) {
                out.clear();
                return KvAdapterStatus::CodecDecodeFailed;
            }
            return KvAdapterStatus::Ok;
        }
        case KvCodecId::KvQuantLadder: {
            const kvquant::KvQuantStatus rc = kvquant::kv_quant_decode(
                    wire, wire_len, out, nullptr);
            if (rc != kvquant::KvQuantStatus::Ok || out.size() != n) {
                out.clear();
                return KvAdapterStatus::CodecDecodeFailed;
            }
            return KvAdapterStatus::Ok;
        }
        case KvCodecId::Outlier: {
            size_t r2 = 0;
            size_t w2 = 0;
            const kvoutlier::KvOutlierStatus rc = kvoutlier::kv_outlier_decode_block(
                    wire, wire_len, out, r2, w2, nullptr);
            if (rc != kvoutlier::KvOutlierStatus::Ok ||
                r2 != rows || w2 != cols || out.size() != n) {
                out.clear();
                return KvAdapterStatus::CodecDecodeFailed;
            }
            return KvAdapterStatus::Ok;
        }
        case KvCodecId::Raw:
        default:
            return KvAdapterStatus::CodecDecodeFailed;
    }
}

// -----------------------------------------------------------------------------
// Container/block header construction and verification helpers
// -----------------------------------------------------------------------------

uint64_t compute_container_checksum(const uint8_t header[kContainerHeaderBytes],
                                    const uint8_t * body, size_t body_len) {
    uint8_t copy[kContainerHeaderBytes];
    std::memcpy(copy, header, kContainerHeaderBytes);
    std::memset(copy + 56, 0, 8);
    std::memset(copy + 64, 0, 32);
    uint64_t h = fnv1a64_raw(copy, kContainerHeaderBytes, kFnvOffsetBasis);
    if (body_len > 0) h = fnv1a64_raw(body, body_len, h);
    return h;
}

void compute_container_sha(const uint8_t header[kContainerHeaderBytes],
                           const uint8_t * body, size_t body_len, uint8_t out[32]) {
    uint8_t copy[kContainerHeaderBytes];
    std::memcpy(copy, header, kContainerHeaderBytes);
    std::memset(copy + 64, 0, 32);
    Sha256 s;
    s.reset();
    s.update(copy, kContainerHeaderBytes);
    if (body_len > 0) s.update(body, body_len);
    s.final(out);
}

std::string hex_lower(const uint8_t * data, size_t len) {
    static const char * hx = "0123456789abcdef";
    std::string s(len * 2, '0');
    for (size_t i = 0; i < len; ++i) {
        s[2 * i]     = hx[(data[i] >> 4) & 0x0fu];
        s[2 * i + 1] = hx[data[i] & 0x0fu];
    }
    return s;
}

std::string json_escape_str(const std::string & in) {
    std::string out;
    out.reserve(in.size() + 8);
    for (unsigned char c : in) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
        }
    }
    return out;
}

std::string jnum(double v, int precision = 17) {
    if (!std::isfinite(v)) return "null";
    std::ostringstream o;
    o.imbue(std::locale::classic());
    o << std::setprecision(precision) << v;
    return o.str();
}

void fill_receipt_common(KvAdapterReceipt & r, const KvAdapterStats & st,
                         const KvLayoutDesc & layout, KvBlockGranularity g,
                         const std::string & label, const KvProvenance & prov,
                         const uint8_t wire_sha[32]) {
    r.label = label;
    r.provenance = prov;
    r.layout = layout;
    r.granularity = g;
    r.lossless = st.lossless;
    r.error_measured = st.error_measured;
    r.blocks = st.blocks;
    r.codec_blocks = st.codec_blocks;
    r.raw_blocks = st.raw_blocks;
    r.fallback_blocks = st.fallback_blocks;
    r.raw_bytes = st.raw_bytes;
    r.wire_bytes = st.wire_bytes;
    r.payload_bytes = st.payload_bytes;
    r.compression_ratio = st.compression_ratio;
    r.rel_frobenius_error = st.rel_frobenius_error;
    r.mae = st.mae;
    r.max_abs_error = st.max_abs_error;
    if (wire_sha != nullptr) std::memcpy(r.wire_sha256, wire_sha, 32);
    else std::memset(r.wire_sha256, 0, 32);
    const std::string canon = kv_adapter_layout_canonical(layout);
    kv_adapter_sha256(reinterpret_cast<const uint8_t *>(canon.data()), canon.size(),
                      r.layout_sha256);
}

KvAdapterStatus fail_with_receipt(KvAdapterStatus st, const std::string & detail,
                                  KvAdapterReceipt * receipt,
                                  const KvLayoutDesc * layout = nullptr,
                                  const std::string & label = "SYNTHETIC",
                                  const KvProvenance * prov = nullptr) {
    if (receipt != nullptr) {
        *receipt = KvAdapterReceipt{};
        receipt->status = st;
        receipt->reason = detail.empty() ? kv_adapter_status_reason(st) : detail;
        receipt->label = label;
        if (prov != nullptr) receipt->provenance = *prov;
        if (layout != nullptr) {
            receipt->layout = *layout;
            const std::string canon = kv_adapter_layout_canonical(*layout);
            kv_adapter_sha256(reinterpret_cast<const uint8_t *>(canon.data()),
                              canon.size(), receipt->layout_sha256);
        }
    }
    return st;
}

} // namespace

// =============================================================================
// Public status / names
// =============================================================================

const char * kv_adapter_status_reason(KvAdapterStatus status) noexcept {
    switch (status) {
        case KvAdapterStatus::Ok:                         return "OK";
        case KvAdapterStatus::InvalidArgument:            return "NODATA:invalid-argument";
        case KvAdapterStatus::InvalidDescriptor:          return "NODATA:invalid-descriptor";
        case KvAdapterStatus::InvalidConfig:              return "NODATA:invalid-config";
        case KvAdapterStatus::ShapeMismatch:              return "NODATA:shape-mismatch";
        case KvAdapterStatus::NonFiniteInput:             return "NODATA:non-finite-input";
        case KvAdapterStatus::BoundsExceeded:             return "NODATA:bounds-exceeded";
        case KvAdapterStatus::OverflowGuard:              return "NODATA:overflow-guard";
        case KvAdapterStatus::CaptureNotObserved:         return "NODATA:capture-not-observed";
        case KvAdapterStatus::MissingDescriptorField:     return "NODATA:missing-descriptor-field";
        case KvAdapterStatus::MalformedDescriptor:        return "NODATA:malformed-descriptor";
        case KvAdapterStatus::ErrorBudgetUnsatisfiable:   return "NODATA:error-budget-unsatisfiable";
        case KvAdapterStatus::CodecEncodeFailed:          return "NODATA:codec-encode-failed";
        case KvAdapterStatus::BadMagic:                   return "RED:bad-magic";
        case KvAdapterStatus::UnsupportedVersion:         return "RED:unsupported-version";
        case KvAdapterStatus::TruncatedData:              return "RED:truncated-data";
        case KvAdapterStatus::TruncatedWire:              return "RED:truncated-wire";
        case KvAdapterStatus::TrailingBytes:              return "RED:trailing-bytes";
        case KvAdapterStatus::ChecksumMismatch:           return "RED:checksum-mismatch";
        case KvAdapterStatus::ShaMismatch:                return "RED:sha-mismatch";
        case KvAdapterStatus::MalformedHeader:            return "RED:malformed-header";
        case KvAdapterStatus::MalformedBlockHeader:       return "RED:malformed-block-header";
        case KvAdapterStatus::MalformedBlockTable:        return "RED:malformed-block-table";
        case KvAdapterStatus::UnknownCodec:               return "RED:unknown-codec";
        case KvAdapterStatus::PayloadSizeMismatch:        return "RED:payload-size-mismatch";
        case KvAdapterStatus::PayloadDigestMismatch:      return "RED:payload-digest-mismatch";
        case KvAdapterStatus::CodecDecodeFailed:          return "RED:codec-decode-failed";
        case KvAdapterStatus::NonFiniteReconstruction:    return "RED:non-finite-reconstruction";
        case KvAdapterStatus::MalformedExtract:           return "RED:malformed-extract";
    }
    return "NODATA:unknown-status";
}

bool kv_adapter_ok(KvAdapterStatus status) noexcept {
    return status == KvAdapterStatus::Ok;
}

const char * kv_adapter_storage_name(KvStorage storage) noexcept {
    switch (storage) {
        case KvStorage::F32: return "f32";
        case KvStorage::F16: return "f16";
    }
    return "invalid";
}

const char * kv_adapter_order_name(KvOrder order) noexcept {
    switch (order) {
        case KvOrder::TokenMajor: return "token_major";
        case KvOrder::HeadMajor:  return "head_major";
    }
    return "invalid";
}

const char * kv_adapter_streams_name(KvStreams streams) noexcept {
    switch (streams) {
        case KvStreams::PerSlot:      return "per_slot";
        case KvStreams::SplitStreams: return "split_streams";
    }
    return "invalid";
}

const char * kv_adapter_codec_name(KvCodecId codec) noexcept {
    switch (codec) {
        case KvCodecId::Raw:           return "raw";
        case KvCodecId::Astr:          return "astr";
        case KvCodecId::Shard:         return "shard";
        case KvCodecId::KvQuantLadder: return "kvquant";
        case KvCodecId::Outlier:       return "outlier";
    }
    return "invalid";
}

const char * kv_adapter_granularity_name(KvBlockGranularity g) noexcept {
    switch (g) {
        case KvBlockGranularity::PerLayerRole: return "per_layer_role";
        case KvBlockGranularity::PerTokenRow:  return "per_token_row";
    }
    return "invalid";
}

// =============================================================================
// Layout descriptor
// =============================================================================

bool kv_adapter_layout_valid(const KvLayoutDesc & layout, std::string * reason) {
    return validate_layout_internal(layout, reason);
}

std::string kv_adapter_layout_canonical(const KvLayoutDesc & layout) {
    std::ostringstream o;
    o.imbue(std::locale::classic());
    o << "kv_layout/v1 slots=" << layout.slots
      << " kv_heads=" << layout.kv_heads
      << " tokens=" << layout.tokens
      << " head_dim=" << layout.head_dim
      << " storage=" << kv_adapter_storage_name(layout.storage)
      << " order=" << kv_adapter_order_name(layout.order)
      << " streams=" << kv_adapter_streams_name(layout.streams);
    return o.str();
}

uint64_t kv_adapter_expected_raw_bytes(const KvLayoutDesc & layout, bool * ok) {
    const bool valid = validate_layout_internal(layout, nullptr);
    if (ok != nullptr) *ok = valid;
    return valid ? expected_raw_bytes_internal(layout) : 0;
}

KvAdapterStatus kv_adapter_parse_layout_descriptor(
        const std::string & text, KvLayoutDesc & out, std::string * reason) {
    out = KvLayoutDesc{};
    std::map<std::string, std::string> kv;
    size_t pos = 0;
    while (pos <= text.size()) {
        size_t nl = text.find('\n', pos);
        if (nl == std::string::npos) nl = text.size();
        std::string line = text.substr(pos, nl - pos);
        pos = nl + 1;
        const size_t cpos = line.find_first_of("#;");
        if (cpos != std::string::npos) line = line.substr(0, cpos);
        line = trim_ws(line);
        if (line.empty()) {
            if (nl == text.size()) break;
            continue;
        }
        const size_t eq = line.find('=');
        if (eq == std::string::npos) {
            if (reason != nullptr) *reason = "NODATA:malformed-descriptor";
            return KvAdapterStatus::MalformedDescriptor;
        }
        const std::string key = trim_ws(line.substr(0, eq));
        const std::string val = trim_ws(line.substr(eq + 1));
        if (key.empty() || val.empty()) {
            if (reason != nullptr) *reason = "NODATA:malformed-descriptor";
            return KvAdapterStatus::MalformedDescriptor;
        }
        if (kv.count(key) != 0) {
            if (reason != nullptr) *reason = "NODATA:malformed-descriptor";
            return KvAdapterStatus::MalformedDescriptor;
        }
        kv[key] = val;
        if (nl == text.size()) break;
    }

    auto require = [&](const char * key, std::string & val) -> KvAdapterStatus {
        auto it = kv.find(key);
        if (it == kv.end()) {
            if (reason != nullptr) *reason = "NODATA:missing-descriptor-field";
            return KvAdapterStatus::MissingDescriptorField;
        }
        val = it->second;
        return KvAdapterStatus::Ok;
    };

    auto known = [&](const std::string & key) {
        static const char * keys[] = {
            "version", "slots", "kv_heads", "tokens", "head_dim",
            "storage", "order", "streams",
        };
        for (const char * k : keys) {
            if (key == k) return true;
        }
        return false;
    };
    for (const auto & entry : kv) {
        if (!known(entry.first)) {
            if (reason != nullptr) *reason = "NODATA:malformed-descriptor";
            return KvAdapterStatus::MalformedDescriptor;
        }
    }

    auto malformed = [&]() {
        if (reason != nullptr) *reason = "NODATA:malformed-descriptor";
        return KvAdapterStatus::MalformedDescriptor;
    };
    std::string v;
    KvAdapterStatus st = require("slots", v);
    if (st != KvAdapterStatus::Ok) return st;
    if (!parse_u32_strict(v, out.slots)) return malformed();
    st = require("kv_heads", v);
    if (st != KvAdapterStatus::Ok) return st;
    if (!parse_u32_strict(v, out.kv_heads)) return malformed();
    st = require("tokens", v);
    if (st != KvAdapterStatus::Ok) return st;
    if (!parse_u32_strict(v, out.tokens)) return malformed();
    st = require("head_dim", v);
    if (st != KvAdapterStatus::Ok) return st;
    if (!parse_u32_strict(v, out.head_dim)) return malformed();
    st = require("storage", v);
    if (st != KvAdapterStatus::Ok) return st;
    {
        std::string low = v;
        std::transform(low.begin(), low.end(), low.begin(),
                       [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
        if (low == "f32") out.storage = KvStorage::F32;
        else if (low == "f16") out.storage = KvStorage::F16;
        else return malformed();
    }
    st = require("order", v);
    if (st != KvAdapterStatus::Ok) return st;
    {
        std::string low = v;
        std::transform(low.begin(), low.end(), low.begin(),
                       [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
        if (low == "token_major") out.order = KvOrder::TokenMajor;
        else if (low == "head_major") out.order = KvOrder::HeadMajor;
        else return malformed();
    }
    st = require("streams", v);
    if (st != KvAdapterStatus::Ok) return st;
    {
        std::string low = v;
        std::transform(low.begin(), low.end(), low.begin(),
                       [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
        if (low == "per_slot") out.streams = KvStreams::PerSlot;
        else if (low == "split_streams") out.streams = KvStreams::SplitStreams;
        else return malformed();
    }
    auto vit = kv.find("version");
    if (vit != kv.end()) {
        uint32_t ver = 0;
        if (!parse_u32_strict(vit->second, ver) || ver != 1) return malformed();
    }
    std::string lreason;
    if (!validate_layout_internal(out, &lreason)) {
        if (reason != nullptr) *reason = lreason;
        return KvAdapterStatus::InvalidDescriptor;
    }
    if (reason != nullptr) *reason = "OK";
    return KvAdapterStatus::Ok;
}

// =============================================================================
// Capture metadata JSON parser
// =============================================================================

KvAdapterStatus kv_adapter_parse_capture_meta(
        const std::string & json, KvMetaInfo & out, std::string * reason) {
    out = KvMetaInfo{};
    std::map<std::string, std::string> top;
    if (!parse_json_object(json, top)) {
        if (reason != nullptr) *reason = "NODATA:malformed-descriptor";
        return KvAdapterStatus::MalformedDescriptor;
    }
    auto get_str = [&](const std::map<std::string, std::string> & f, const char * key,
                       std::string & v, bool required) -> bool {
        auto it = f.find(key);
        if (it == f.end()) return !required;
        if (!json_string_value(it->second, v)) return false;
        return true;
    };
    if (!get_str(top, "status", out.capture_status, true)) {
        if (reason != nullptr) *reason = "NODATA:malformed-descriptor";
        return KvAdapterStatus::MalformedDescriptor;
    }
    get_str(top, "capture_tool", out.provenance.capture_tool, false);
    get_str(top, "model_file_sha256", out.provenance.model_sha256, false);

    auto pit = top.find("parse");
    if (pit == top.end()) {
        if (reason != nullptr) *reason = "NODATA:malformed-descriptor";
        return KvAdapterStatus::MalformedDescriptor;
    }
    std::map<std::string, std::string> pf;
    if (!parse_json_object(pit->second, pf)) {
        if (reason != nullptr) *reason = "NODATA:malformed-descriptor";
        return KvAdapterStatus::MalformedDescriptor;
    }
    if (!get_str(pf, "status", out.parse_status, true)) {
        if (reason != nullptr) *reason = "NODATA:malformed-descriptor";
        return KvAdapterStatus::MalformedDescriptor;
    }
    const bool observed = (out.capture_status == "OBSERVED" && out.parse_status == "OBSERVED");
    std::string extract_sha;
    const bool have_extract_sha = get_str(pf, "extract_sha256", extract_sha, false);
    if (have_extract_sha && is_hex64(extract_sha)) {
        out.provenance.extract_sha256 = extract_sha;
    }
    out.layout.storage = KvStorage::F32;
    out.layout.order = KvOrder::TokenMajor;
    out.layout.streams = KvStreams::PerSlot;
    parse_json_u32(pf, "n_attn_slots", out.layout.slots);
    parse_json_u32(pf, "n_cells", out.layout.tokens);
    parse_json_u32(pf, "n_head_kv", out.layout.kv_heads);
    parse_json_u32(pf, "head_dim", out.layout.head_dim);
    parse_json_u32(pf, "v_trans", out.v_trans);
    uint64_t efb = 0;
    if (parse_json_u64(pf, "extract_file_bytes", efb)) out.extract_file_bytes = efb;

    // Optional nested model metadata (provenance/diagnostics only).
    auto mit = top.find("model");
    if (mit != top.end()) {
        std::map<std::string, std::string> mf;
        if (parse_json_object(mit->second, mf)) {
            parse_json_u32(mf, "n_layer", out.model_n_layer);
            parse_json_u32(mf, "n_embd", out.model_n_embd);
            parse_json_u32(mf, "n_head", out.model_n_head);
            parse_json_u32(mf, "n_head_kv", out.model_n_head_kv);
        }
    }
    auto sit = top.find("state_blob");
    if (sit != top.end()) {
        std::map<std::string, std::string> sf;
        if (parse_json_object(sit->second, sf)) {
            get_str(sf, "sha256", out.provenance.state_blob_sha256, false);
        }
    }
    {
        uint8_t digest[32];
        kv_adapter_sha256(reinterpret_cast<const uint8_t *>(json.data()), json.size(), digest);
        out.provenance.meta_sha256 = hex_lower(digest, 32);
    }
    out.provenance.label = "CAPTURED";

    if (!observed) {
        if (reason != nullptr) *reason = "NODATA:capture-not-observed";
        return KvAdapterStatus::CaptureNotObserved;
    }
    if (!have_extract_sha || !is_hex64(extract_sha)) {
        if (reason != nullptr) *reason = "NODATA:malformed-descriptor";
        return KvAdapterStatus::MalformedDescriptor;
    }
    out.provenance.extract_sha256 = extract_sha;
    if (!validate_layout_internal(out.layout, reason)) {
        return KvAdapterStatus::InvalidDescriptor;
    }
    if (reason != nullptr) *reason = "OK";
    return KvAdapterStatus::Ok;
}

// =============================================================================
// Hash primitives
// =============================================================================

void kv_adapter_sha256(const uint8_t * data, size_t len, uint8_t out[32]) {
    sha256_update_hex(data, len, out);
}

uint64_t kv_adapter_fnv1a64(const uint8_t * data, size_t len) {
    return fnv1a64_raw(data, len, kFnvOffsetBasis);
}

std::string kv_adapter_hex(const uint8_t * data, size_t len) {
    return hex_lower(data, len);
}

// =============================================================================
// Capture validation / raw layout conversion
// =============================================================================

KvAdapterStatus kv_adapter_validate_capture(const KvCapture & capture,
                                            std::string * reason) {
    std::string lr;
    if (!validate_layout_internal(capture.layout, &lr)) {
        if (reason != nullptr) *reason = lr;
        return KvAdapterStatus::InvalidDescriptor;
    }
    const KvLayoutDesc & l = capture.layout;
    const uint32_t width = static_cast<uint32_t>(
            static_cast<uint64_t>(l.kv_heads) * l.head_dim);
    if (capture.layers.size() != l.slots) {
        if (reason != nullptr) *reason = "NODATA:shape-mismatch";
        return KvAdapterStatus::ShapeMismatch;
    }
    for (uint32_t s = 0; s < l.slots; ++s) {
        const KvLayer & ly = capture.layers[s];
        if (ly.slot != s) {
            if (reason != nullptr) *reason = "NODATA:shape-mismatch";
            return KvAdapterStatus::ShapeMismatch;
        }
        for (uint8_t role = 0; role < 2; ++role) {
            const KvMatrix & m = role == kRoleK ? ly.K : ly.V;
            if (m.rows != l.tokens || m.cols != width ||
                m.data.size() != static_cast<size_t>(l.tokens) * width) {
                if (reason != nullptr) *reason = "NODATA:shape-mismatch";
                return KvAdapterStatus::ShapeMismatch;
            }
            for (float v : m.data) {
                if (!std::isfinite(v)) {
                    if (reason != nullptr) *reason = "NODATA:non-finite-input";
                    return KvAdapterStatus::NonFiniteInput;
                }
            }
        }
    }
    if (!capture.raw_bytes.empty()) {
        const uint64_t exp = expected_raw_bytes_internal(l);
        if (capture.raw_bytes.size() != exp) {
            const bool trunc = capture.raw_bytes.size() < exp;
            if (reason != nullptr) {
                *reason = trunc ? "RED:truncated-data" : "RED:trailing-bytes";
            }
            return trunc ? KvAdapterStatus::TruncatedData
                          : KvAdapterStatus::TrailingBytes;
        }
        // Validate raw byte finiteness and consistency with canonical layers.
        std::vector<KvLayer> parsed;
        const KvAdapterStatus st = decode_raw_into_layers(
                l, capture.raw_bytes.data(), capture.raw_bytes.size(), parsed);
        if (st != KvAdapterStatus::Ok) {
            if (reason != nullptr) *reason = kv_adapter_status_reason(st);
            return st;
        }
        for (uint32_t s = 0; s < l.slots; ++s) {
            for (uint8_t role = 0; role < 2; ++role) {
                const KvMatrix & a = role == kRoleK ? capture.layers[s].K
                                                    : capture.layers[s].V;
                const KvMatrix & b = role == kRoleK ? parsed[s].K : parsed[s].V;
                if (a.data.size() != b.data.size() ||
                    std::memcmp(a.data.data(), b.data.data(),
                                a.data.size() * sizeof(float)) != 0) {
                    if (reason != nullptr) *reason = "NODATA:shape-mismatch";
                    return KvAdapterStatus::ShapeMismatch;
                }
            }
        }
    }
    if (reason != nullptr) *reason = "OK";
    return KvAdapterStatus::Ok;
}

KvAdapterStatus kv_adapter_capture_from_raw(
        const KvLayoutDesc & layout, const uint8_t * raw, size_t raw_len,
        KvCapture & out, std::string * reason) {
    out = KvCapture{};
    std::string lr;
    if (!validate_layout_internal(layout, &lr)) {
        if (reason != nullptr) *reason = lr;
        return KvAdapterStatus::InvalidDescriptor;
    }
    const uint64_t exp = expected_raw_bytes_internal(layout);
    if (raw_len < exp) {
        if (reason != nullptr) *reason = "RED:truncated-data";
        return KvAdapterStatus::TruncatedData;
    }
    if (raw_len > exp) {
        if (reason != nullptr) *reason = "RED:trailing-bytes";
        return KvAdapterStatus::TrailingBytes;
    }
    if (raw == nullptr) {
        if (reason != nullptr) *reason = "NODATA:invalid-argument";
        return KvAdapterStatus::InvalidArgument;
    }
    out.layout = layout;
    const KvAdapterStatus st = decode_raw_into_layers(layout, raw, raw_len, out.layers);
    if (st != KvAdapterStatus::Ok) {
        out = KvCapture{};
        if (reason != nullptr) *reason = kv_adapter_status_reason(st);
        return st;
    }
    out.raw_bytes.assign(raw, raw + raw_len);
    if (reason != nullptr) *reason = "OK";
    return KvAdapterStatus::Ok;
}

KvAdapterStatus kv_adapter_capture_to_raw(
        const KvCapture & capture, std::vector<uint8_t> & out_raw, std::string * reason) {
    out_raw.clear();
    const KvAdapterStatus st = kv_adapter_validate_capture(capture, reason);
    if (st != KvAdapterStatus::Ok) return st;
    const KvLayoutDesc & l = capture.layout;
    const uint64_t exp = expected_raw_bytes_internal(l);
    std::vector<uint8_t> raw(static_cast<size_t>(exp), 0);
    const uint32_t width = static_cast<uint32_t>(
            static_cast<uint64_t>(l.kv_heads) * l.head_dim);
    const uint32_t elem = elem_size_bytes(l.storage);
    std::vector<uint8_t> canon(static_cast<size_t>(width) * elem);
    for (uint32_t s = 0; s < l.slots; ++s) {
        for (uint8_t role = 0; role < 2; ++role) {
            const KvMatrix & m = role == kRoleK ? capture.layers[s].K
                                                : capture.layers[s].V;
            for (uint32_t t = 0; t < l.tokens; ++t) {
                const float * row = m.data.data() + static_cast<size_t>(t) * width;
                bool nonfinite = false;
                if (!serialize_storage(row, width, l.storage, canon.data(), &nonfinite)) {
                    if (reason != nullptr) *reason = "NODATA:non-finite-input";
                    return KvAdapterStatus::NonFiniteInput;
                }
                scatter_block_bytes_to_raw(l, s, role, t, 1, canon.data(), raw.data());
            }
        }
    }
    out_raw = std::move(raw);
    if (reason != nullptr) *reason = "OK";
    return KvAdapterStatus::Ok;
}

// =============================================================================
// R214 KVEX extract bundle parser
// =============================================================================

KvAdapterStatus kv_adapter_capture_from_extract(
        const uint8_t * data, size_t len, KvCapture & out,
        KvExtractInfo * info, std::string * reason) {
    out = KvCapture{};
    if (info != nullptr) *info = KvExtractInfo{};
    if (data == nullptr) {
        if (reason != nullptr) *reason = "NODATA:invalid-argument";
        return KvAdapterStatus::InvalidArgument;
    }
    constexpr size_t kHeader = 8 + 7 * 4;
    if (len < kHeader) {
        if (reason != nullptr) *reason = "RED:truncated-data";
        return KvAdapterStatus::TruncatedData;
    }
    static const char magic[8] = { 'K', 'V', 'E', 'X', '0', '0', '0', '1' };
    if (std::memcmp(data, magic, 8) != 0) {
        if (reason != nullptr) *reason = "RED:bad-magic";
        return KvAdapterStatus::BadMagic;
    }
    uint32_t h[7];
    for (int i = 0; i < 7; ++i) h[i] = get_u32(data + 8 + i * 4);
    const uint32_t version = h[0];
    KvLayoutDesc layout;
    layout.slots = h[1];
    layout.tokens = h[2];
    layout.kv_heads = h[3];
    layout.head_dim = h[4];
    const uint32_t v_trans = h[5];
    const uint32_t reserved = h[6];
    if (version != 1) {
        if (reason != nullptr) *reason = "RED:unsupported-version";
        return KvAdapterStatus::UnsupportedVersion;
    }
    if (reserved != 0 || v_trans > 1) {
        if (reason != nullptr) *reason = "RED:malformed-extract";
        return KvAdapterStatus::MalformedExtract;
    }
    layout.storage = KvStorage::F32;
    layout.order = KvOrder::TokenMajor;
    layout.streams = KvStreams::PerSlot;
    std::string lr;
    if (!validate_layout_internal(layout, &lr)) {
        if (reason != nullptr) *reason = "RED:malformed-extract";
        return KvAdapterStatus::MalformedExtract;
    }
    const uint64_t width = static_cast<uint64_t>(layout.kv_heads) * layout.head_dim;
    const uint64_t mat_elems = static_cast<uint64_t>(layout.tokens) * width;
    const uint64_t layer_elems = mat_elems * 2ull;
    const uint64_t layer_bytes = layer_elems * 4ull;
    const uint64_t need_total = kHeader + static_cast<uint64_t>(layout.slots) * 12ull +
                                static_cast<uint64_t>(layout.slots) * layer_bytes;
    if (need_total > len) {
        if (reason != nullptr) *reason = "RED:truncated-data";
        return KvAdapterStatus::TruncatedData;
    }
    if (need_total < len) {
        if (reason != nullptr) *reason = "RED:trailing-bytes";
        return KvAdapterStatus::TrailingBytes;
    }
    out.layout = layout;
    out.layers.assign(layout.slots, KvLayer{});
    size_t off = kHeader;
    for (uint32_t s = 0; s < layout.slots; ++s) {
        if (off + 12 > len) {
            if (reason != nullptr) *reason = "RED:truncated-data";
            return KvAdapterStatus::TruncatedData;
        }
        const uint32_t attn_slot = get_u32(data + off);
        const uint32_t rows = get_u32(data + off + 4);
        const uint32_t cols = get_u32(data + off + 8);
        off += 12;
        if (attn_slot != s || rows != layout.tokens || cols != width) {
            if (reason != nullptr) *reason = "RED:malformed-extract";
            return KvAdapterStatus::MalformedExtract;
        }
        if (layer_bytes > len - off) {
            if (reason != nullptr) *reason = "RED:truncated-data";
            return KvAdapterStatus::TruncatedData;
        }
        KvLayer & ly = out.layers[s];
        ly.slot = s;
        for (uint8_t role = 0; role < 2; ++role) {
            KvMatrix & m = role == kRoleK ? ly.K : ly.V;
            m.rows = rows;
            m.cols = cols;
            m.data.resize(static_cast<size_t>(mat_elems));
            bool nonfinite = false;
            if (!deserialize_storage(data + off, m.data.size(), KvStorage::F32,
                                     m.data.data(), &nonfinite)) {
                if (reason != nullptr) *reason = "NODATA:non-finite-input";
                out = KvCapture{};
                return nonfinite ? KvAdapterStatus::NonFiniteInput
                                 : KvAdapterStatus::MalformedExtract;
            }
            off += static_cast<size_t>(mat_elems) * 4u;
        }
    }
    if (off != len) {
        if (reason != nullptr) *reason = "RED:trailing-bytes";
        return KvAdapterStatus::TrailingBytes;
    }
    if (info != nullptr) {
        info->version = version;
        info->n_slots = layout.slots;
        info->n_cells = layout.tokens;
        info->n_head_kv = layout.kv_heads;
        info->head_dim = layout.head_dim;
        info->v_trans = v_trans;
        info->file_bytes = len;
        kv_adapter_sha256(data, len, info->sha256);
    }
    if (reason != nullptr) *reason = "OK";
    return KvAdapterStatus::Ok;
}

// =============================================================================
// Config validation
// =============================================================================

bool kv_adapter_config_valid(const KvAdapterConfig & cfg, std::string * reason) {
    auto fail = [&](const char * tok) {
        if (reason != nullptr) *reason = tok;
        return false;
    };
    if (cfg.codec != KvCodecId::Raw && cfg.codec != KvCodecId::Astr &&
        cfg.codec != KvCodecId::Shard && cfg.codec != KvCodecId::KvQuantLadder &&
        cfg.codec != KvCodecId::Outlier) {
        return fail("NODATA:invalid-config");
    }
    if (cfg.granularity != KvBlockGranularity::PerLayerRole &&
        cfg.granularity != KvBlockGranularity::PerTokenRow) {
        return fail("NODATA:invalid-config");
    }
    if (!std::isfinite(cfg.max_rel_error) || cfg.max_rel_error < 0.0 ||
        cfg.max_rel_error > 1.0) {
        return fail("NODATA:invalid-config");
    }
    if (cfg.quant_bits < 2 || cfg.quant_bits > 16) return fail("NODATA:invalid-config");
    if (cfg.quant_block_size == 0 || cfg.quant_block_size > 4096) {
        return fail("NODATA:invalid-config");
    }
    if (cfg.rotate && !is_pow2_u32(cfg.quant_block_size)) {
        return fail("NODATA:invalid-config");
    }
    if (cfg.max_rank == 0 || cfg.max_rank > 64) return fail("NODATA:invalid-config");
    if (cfg.outlier_k > 65535) return fail("NODATA:invalid-config");
    if (reason != nullptr) *reason = "OK";
    return true;
}

// =============================================================================
// Encode
// =============================================================================

KvAdapterStatus kv_adapter_encode(
        const KvCapture & capture, const KvAdapterConfig & cfg,
        std::vector<uint8_t> & wire, KvAdapterStats * stats,
        KvAdapterReceipt * receipt, const KvProvenance * provenance) {
    wire.clear();
    if (stats != nullptr) *stats = KvAdapterStats{};
    if (receipt != nullptr) *receipt = KvAdapterReceipt{};
    const KvProvenance prov = provenance != nullptr ? *provenance : KvProvenance{};
    const std::string label = !prov.label.empty() ? prov.label : "SYNTHETIC";

    auto fail = [&](KvAdapterStatus st, const std::string & detail) {
        wire.clear();
        if (stats != nullptr) *stats = KvAdapterStats{};
        return fail_with_receipt(st, detail, receipt, &capture.layout, label, &prov);
    };

    std::string reason;
    if (!kv_adapter_config_valid(cfg, &reason)) {
        return fail(KvAdapterStatus::InvalidConfig, reason);
    }
    KvAdapterStatus st = kv_adapter_validate_capture(capture, &reason);
    if (st != KvAdapterStatus::Ok) return fail(st, reason);

    std::vector<BlockPlan> plan;
    st = build_block_plan(capture.layout, cfg.granularity, plan);
    if (st != KvAdapterStatus::Ok) return fail(st, kv_adapter_status_reason(st));

    const KvLayoutDesc & layout = capture.layout;
    const uint32_t width = static_cast<uint32_t>(
            static_cast<uint64_t>(layout.kv_heads) * layout.head_dim);
    const uint32_t elem = elem_size_bytes(layout.storage);
    const uint64_t raw_total = expected_raw_bytes_internal(layout);

    std::vector<uint8_t> block_table;
    std::vector<uint8_t> payload_stream;
    block_table.reserve(plan.size() * kBlockHeaderBytes);
    payload_stream.reserve(static_cast<size_t>(std::min<uint64_t>(raw_total, kMaxPayloadBytes)));
    KvAdapterStats st_local;
    st_local.encode_side = true;
    st_local.lossless = cfg.lossless;
    st_local.error_measured = true;
    st_local.container_header_bytes = kContainerHeaderBytes;
    st_local.raw_bytes = raw_total;
    st_local.block_stats.reserve(plan.size());

    double total_err_sq = 0.0;
    double total_ref_sq = 0.0;
    double total_abs_sum = 0.0;
    double total_max_abs = 0.0;
    uint64_t total_elems = 0;

    for (const BlockPlan & bp : plan) {
        const KvMatrix & mat = bp.role == kRoleK ? capture.layers[bp.slot].K
                                                 : capture.layers[bp.slot].V;
        const size_t n_el = static_cast<size_t>(bp.rows) * bp.cols;
        const float * block_ptr = mat.data.data() + static_cast<size_t>(bp.token_start) * width;
        std::vector<float> block_floats(block_ptr, block_ptr + n_el);

        // Canonical original raw storage bytes for this block (token row order).
        std::vector<uint8_t> canon_raw(n_el * elem);
        if (!capture.raw_bytes.empty()) {
            gather_block_bytes_from_raw(layout, capture.raw_bytes.data(), bp.slot,
                                        bp.role, bp.token_start, bp.rows,
                                        canon_raw.data());
        } else {
            bool nonfinite = false;
            if (!serialize_storage(block_floats.data(), n_el, layout.storage,
                                   canon_raw.data(), &nonfinite)) {
                return fail(KvAdapterStatus::NonFiniteInput, "NODATA:non-finite-input");
            }
        }

        bool raw_lane = false;
        bool fallback = false;
        bool block_lossless = cfg.lossless;
        KvCodecId used_codec = KvCodecId::Raw;
        std::vector<uint8_t> payload;
        std::vector<float> recon;
        MetricSums ms;

        if (cfg.lossless || cfg.codec == KvCodecId::Raw) {
            raw_lane = true;
            used_codec = KvCodecId::Raw;
            payload = canon_raw;
            recon = block_floats;
            ms = compute_metric_sums(block_floats.data(), recon.data(), n_el);
            if (!ms.ok) return fail(KvAdapterStatus::CodecEncodeFailed, "RED:codec-decode-failed");
        } else {
            std::vector<uint8_t> cwire;
            const KvAdapterStatus est = codec_encode_block(
                    cfg, block_floats.data(), bp.rows, bp.cols, cwire, recon);
            bool accept = (est == KvAdapterStatus::Ok && recon.size() == n_el);
            if (accept) {
                ms = compute_metric_sums(block_floats.data(), recon.data(), n_el);
                if (!ms.ok) accept = false;
            }
            if (accept && cfg.enforce_error_budget && ms.rel > cfg.max_rel_error) {
                accept = false;
            }
            if (!accept) {
                if (!cfg.allow_raw_fallback) {
                    return fail(cfg.enforce_error_budget && est == KvAdapterStatus::Ok
                                        ? KvAdapterStatus::ErrorBudgetUnsatisfiable
                                        : KvAdapterStatus::CodecEncodeFailed,
                                cfg.enforce_error_budget && est == KvAdapterStatus::Ok
                                        ? "NODATA:error-budget-unsatisfiable"
                                        : "NODATA:codec-encode-failed");
                }
                raw_lane = true;
                fallback = true;
                block_lossless = false;
                used_codec = KvCodecId::Raw;
                payload = canon_raw;
                recon = block_floats;
                ms = compute_metric_sums(block_floats.data(), recon.data(), n_el);
                if (!ms.ok) return fail(KvAdapterStatus::CodecEncodeFailed, "RED:codec-decode-failed");
            } else {
                used_codec = cfg.codec;
                payload = std::move(cwire);
            }
        }

        if (used_codec == KvCodecId::Raw && payload.empty()) {
            return fail(KvAdapterStatus::CodecEncodeFailed, "NODATA:codec-encode-failed");
        }

        std::vector<uint8_t> bh(kBlockHeaderBytes, 0);
        std::memcpy(bh.data(), kBlockMagic, 4);
        put_u16(bh.data() + 4, kWireVersion);
        bh[6] = bp.role;
        uint8_t bflags = 0;
        if (raw_lane) bflags |= kBlockFlagRawLane;
        if (fallback) bflags |= kBlockFlagFallback;
        if (block_lossless) bflags |= kBlockFlagLossless;
        bh[7] = bflags;
        put_u32(bh.data() + 8, bp.slot);
        put_u32(bh.data() + 12, bp.token_start);
        put_u32(bh.data() + 16, bp.rows);
        put_u32(bh.data() + 20, bp.cols);
        bh[24] = static_cast<uint8_t>(layout.storage);
        bh[25] = static_cast<uint8_t>(layout.order);
        bh[26] = static_cast<uint8_t>(used_codec);
        const uint64_t raw_off = source_byte_offset(layout, bp.slot, bp.role, bp.token_start);
        put_u64(bh.data() + 32, raw_off);
        put_u64(bh.data() + 40, static_cast<uint64_t>(n_el) * elem);
        put_u64(bh.data() + 48, payload.size());
        uint8_t payload_sha[32];
        uint8_t raw_sha[32];
        kv_adapter_sha256(payload.data(), payload.size(), payload_sha);
        kv_adapter_sha256(canon_raw.data(), canon_raw.size(), raw_sha);
        std::memcpy(bh.data() + 64, payload_sha, 32);
        std::memcpy(bh.data() + 96, raw_sha, 32);

        block_table.insert(block_table.end(), bh.begin(), bh.end());
        payload_stream.insert(payload_stream.end(), payload.begin(), payload.end());

        KvBlockStat bs;
        bs.slot = bp.slot;
        bs.role = bp.role;
        bs.token_start = bp.token_start;
        bs.rows = bp.rows;
        bs.cols = bp.cols;
        bs.codec = used_codec;
        bs.raw_lane = raw_lane;
        bs.fallback = fallback;
        bs.lossless = block_lossless;
        bs.raw_bytes = static_cast<uint64_t>(n_el) * elem;
        bs.payload_bytes = payload.size();
        bs.raw_offset = raw_off;
        bs.rel_frobenius_error = ms.rel;
        bs.mae = ms.mae;
        bs.max_abs_error = ms.max_abs;
        std::memcpy(bs.payload_sha256, payload_sha, 32);
        std::memcpy(bs.raw_block_sha256, raw_sha, 32);
        st_local.block_stats.push_back(bs);

        st_local.blocks++;
        st_local.payload_bytes += payload.size();
        st_local.codec_block_counts[static_cast<size_t>(used_codec)]++;
        if (raw_lane) st_local.raw_blocks++;
        else st_local.codec_blocks++;
        if (fallback) st_local.fallback_blocks++;
        total_err_sq += ms.err_sq;
        total_ref_sq += ms.ref_sq;
        total_abs_sum += ms.abs_sum;
        if (ms.max_abs > total_max_abs) total_max_abs = ms.max_abs;
        total_elems += n_el;
    }

    const uint64_t payload_bytes = st_local.payload_bytes;
    const uint64_t block_headers = static_cast<uint64_t>(plan.size()) * kBlockHeaderBytes;
    if (payload_bytes > kMaxPayloadBytes || block_headers > kMaxPayloadBytes ||
        payload_stream.size() > kMaxPayloadBytes ||
        payload_bytes + block_headers > kMaxPayloadBytes) {
        return fail(KvAdapterStatus::BoundsExceeded, "NODATA:bounds-exceeded");
    }
    std::vector<uint8_t> body;
    body.reserve(block_table.size() + payload_stream.size());
    body.insert(body.end(), block_table.begin(), block_table.end());
    body.insert(body.end(), payload_stream.begin(), payload_stream.end());
    const uint64_t wire_bytes = kContainerHeaderBytes + block_headers + payload_bytes;
    if (wire_bytes > kMaxRawBytes + kMaxPayloadBytes) {
        return fail(KvAdapterStatus::BoundsExceeded, "NODATA:bounds-exceeded");
    }

    std::vector<uint8_t> header(kContainerHeaderBytes, 0);
    std::memcpy(header.data(), kContainerMagic, 4);
    put_u16(header.data() + 4, kWireVersion);
    header[6] = cfg.lossless ? kContainerFlagLossless : 0u;
    header[7] = static_cast<uint8_t>(cfg.granularity);
    put_u32(header.data() + 8, layout.slots);
    put_u32(header.data() + 12, layout.kv_heads);
    put_u32(header.data() + 16, layout.tokens);
    put_u32(header.data() + 20, layout.head_dim);
    header[24] = static_cast<uint8_t>(layout.storage);
    header[25] = static_cast<uint8_t>(layout.order);
    header[26] = static_cast<uint8_t>(layout.streams);
    put_u32(header.data() + 28, static_cast<uint32_t>(plan.size()));
    put_u64(header.data() + 32, raw_total);
    put_u64(header.data() + 40, payload_bytes);
    put_u64(header.data() + 48, wire_bytes);
    const uint64_t checksum = compute_container_checksum(header.data(), body.data(), body.size());
    put_u64(header.data() + 56, checksum);
    uint8_t sha[32];
    compute_container_sha(header.data(), body.data(), body.size(), sha);
    std::memcpy(header.data() + 64, sha, 32);

    wire.reserve(static_cast<size_t>(wire_bytes));
    wire.insert(wire.end(), header.begin(), header.end());
    wire.insert(wire.end(), body.begin(), body.end());

    st_local.wire_bytes = wire.size();
    st_local.block_header_bytes = block_headers;
    st_local.compression_ratio = st_local.wire_bytes > 0
            ? static_cast<double>(st_local.raw_bytes) / static_cast<double>(st_local.wire_bytes)
            : 0.0;
    st_local.rel_frobenius_error = total_ref_sq > 1e-300
            ? std::sqrt(total_err_sq / total_ref_sq)
            : (total_err_sq <= 1e-300 ? 0.0 : 1.0);
    st_local.mae = total_elems > 0 ? total_abs_sum / static_cast<double>(total_elems) : 0.0;
    st_local.max_abs_error = total_max_abs;
    uint8_t wire_sha[32];
    kv_adapter_sha256(wire.data(), wire.size(), wire_sha);
    std::memcpy(st_local.wire_sha256, wire_sha, 32);
    if (stats != nullptr) *stats = st_local;

    if (receipt != nullptr) {
        *receipt = KvAdapterReceipt{};
        receipt->status = KvAdapterStatus::Ok;
        receipt->reason = "OK";
        fill_receipt_common(*receipt, st_local, layout, cfg.granularity, label, prov, wire_sha);
    }
    return KvAdapterStatus::Ok;
}

// =============================================================================
// Decode
// =============================================================================

KvAdapterStatus kv_adapter_decode(
        const uint8_t * wire, size_t wire_len, KvCapture & out,
        KvAdapterStats * stats, KvAdapterReceipt * receipt) {
    out = KvCapture{};
    if (stats != nullptr) *stats = KvAdapterStats{};
    if (receipt != nullptr) *receipt = KvAdapterReceipt{};
    const std::string label = "DECODE";
    const KvProvenance prov;
    auto fail = [&](KvAdapterStatus st, const std::string & detail,
                    const KvLayoutDesc * lay = nullptr) {
        out = KvCapture{};
        if (stats != nullptr) *stats = KvAdapterStats{};
        return fail_with_receipt(st, detail, receipt, lay, label, &prov);
    };

    if (wire == nullptr) {
        return fail(KvAdapterStatus::InvalidArgument, "NODATA:invalid-argument");
    }
    if (wire_len < kContainerHeaderBytes) {
        return fail(KvAdapterStatus::TruncatedWire, "RED:truncated-wire");
    }
    if (std::memcmp(wire, kContainerMagic, 4) != 0) {
        return fail(KvAdapterStatus::BadMagic, "RED:bad-magic");
    }
    const uint16_t version = get_u16(wire + 4);
    if (version != kWireVersion) {
        return fail(KvAdapterStatus::UnsupportedVersion, "RED:unsupported-version");
    }
    const uint64_t header_wire_bytes = get_u64(wire + 48);
    if (wire_len < header_wire_bytes) {
        return fail(KvAdapterStatus::TruncatedWire, "RED:truncated-wire");
    }
    if (wire_len > header_wire_bytes) {
        return fail(KvAdapterStatus::TrailingBytes, "RED:trailing-bytes");
    }
    const uint8_t * body = wire + kContainerHeaderBytes;
    const size_t body_len = wire_len - kContainerHeaderBytes;

    const uint64_t stored_checksum = get_u64(wire + 56);
    const uint64_t want_checksum = compute_container_checksum(wire, body, body_len);
    if (stored_checksum != want_checksum) {
        return fail(KvAdapterStatus::ChecksumMismatch, "RED:checksum-mismatch");
    }
    uint8_t stored_sha[32];
    uint8_t want_sha[32];
    std::memcpy(stored_sha, wire + 64, 32);
    compute_container_sha(wire, body, body_len, want_sha);
    if (std::memcmp(stored_sha, want_sha, 32) != 0) {
        return fail(KvAdapterStatus::ShaMismatch, "RED:sha-mismatch");
    }

    const uint8_t flags = wire[6];
    const uint8_t gran_u8 = wire[7];
    if ((flags & ~kContainerFlagLossless) != 0) {
        return fail(KvAdapterStatus::MalformedHeader, "RED:malformed-header");
    }
    if (gran_u8 != static_cast<uint8_t>(KvBlockGranularity::PerLayerRole) &&
        gran_u8 != static_cast<uint8_t>(KvBlockGranularity::PerTokenRow)) {
        return fail(KvAdapterStatus::MalformedHeader, "RED:malformed-header");
    }
    if (wire[27] != 0) {
        return fail(KvAdapterStatus::MalformedHeader, "RED:malformed-header");
    }
    for (size_t i = 96; i < 128; ++i) {
        if (wire[i] != 0) {
            return fail(KvAdapterStatus::MalformedHeader, "RED:malformed-header");
        }
    }
    KvLayoutDesc layout;
    layout.slots = get_u32(wire + 8);
    layout.kv_heads = get_u32(wire + 12);
    layout.tokens = get_u32(wire + 16);
    layout.head_dim = get_u32(wire + 20);
    layout.storage = static_cast<KvStorage>(wire[24]);
    layout.order = static_cast<KvOrder>(wire[25]);
    layout.streams = static_cast<KvStreams>(wire[26]);
    std::string lr;
    if (!validate_layout_internal(layout, &lr)) {
        return fail(KvAdapterStatus::MalformedHeader, "RED:malformed-header");
    }
    const uint64_t header_raw_bytes = get_u64(wire + 32);
    const uint64_t header_payload_bytes = get_u64(wire + 40);
    const uint64_t exp_raw = expected_raw_bytes_internal(layout);
    if (header_raw_bytes != exp_raw) {
        return fail(KvAdapterStatus::MalformedHeader, "RED:malformed-header", &layout);
    }
    const uint32_t block_count = get_u32(wire + 28);
    const KvBlockGranularity granularity = static_cast<KvBlockGranularity>(gran_u8);
    uint64_t expected_blocks = 0;
    const KvAdapterStatus bc_st = expected_block_count(layout, granularity, expected_blocks);
    if (bc_st != KvAdapterStatus::Ok || block_count != expected_blocks) {
        return fail(KvAdapterStatus::MalformedBlockTable, "RED:malformed-block-table", &layout);
    }
    const uint64_t table_bytes = static_cast<uint64_t>(block_count) * kBlockHeaderBytes;
    if (table_bytes > body_len) {
        return fail(KvAdapterStatus::TruncatedWire, "RED:truncated-wire", &layout);
    }
    std::vector<BlockPlan> plan;
    {
        const KvAdapterStatus pst = build_block_plan(layout, granularity, plan);
        if (pst != KvAdapterStatus::Ok ||
            plan.size() != static_cast<size_t>(block_count)) {
            return fail(KvAdapterStatus::MalformedBlockTable, "RED:malformed-block-table", &layout);
        }
    }

    const uint32_t width = static_cast<uint32_t>(
            static_cast<uint64_t>(layout.kv_heads) * layout.head_dim);
    const uint32_t elem = elem_size_bytes(layout.storage);

    struct ParsedBlock {
        size_t payload_off = 0;
        uint64_t payload_len = 0;
        bool raw_lane = false;
        bool lossless = false;
        KvCodecId codec = KvCodecId::Raw;
        uint8_t payload_sha[32] = {};
        uint8_t raw_block_sha[32] = {};
    };
    std::vector<ParsedBlock> parsed(block_count);
    uint64_t payload_cursor = kContainerHeaderBytes + table_bytes;
    uint64_t payload_sum = 0;
    for (uint32_t i = 0; i < block_count; ++i) {
        const uint8_t * bh = wire + kContainerHeaderBytes + static_cast<size_t>(i) * kBlockHeaderBytes;
        if (std::memcmp(bh, kBlockMagic, 4) != 0 || get_u16(bh + 4) != kWireVersion) {
            return fail(KvAdapterStatus::MalformedBlockHeader,
                        "RED:malformed-block-header", &layout);
        }
        const uint8_t role = bh[6];
        const uint8_t bf = bh[7];
        if (role > 1 || (bf & ~(kBlockFlagRawLane | kBlockFlagFallback | kBlockFlagLossless)) != 0) {
            return fail(KvAdapterStatus::MalformedBlockHeader,
                        "RED:malformed-block-header", &layout);
        }
        if (((bf & kBlockFlagLossless) != 0) && ((bf & kBlockFlagRawLane) == 0)) {
            return fail(KvAdapterStatus::MalformedBlockHeader,
                        "RED:malformed-block-header", &layout);
        }
        const uint32_t slot = get_u32(bh + 8);
        const uint32_t token_start = get_u32(bh + 12);
        const uint32_t rows = get_u32(bh + 16);
        const uint32_t cols = get_u32(bh + 20);
        if (bh[27] != 0 || !(bh[28] == 0 && bh[29] == 0 && bh[30] == 0 && bh[31] == 0)) {
            return fail(KvAdapterStatus::MalformedBlockHeader,
                        "RED:malformed-block-header", &layout);
        }
        for (size_t z = 56; z < 64; ++z) {
            if (bh[z] != 0) {
                return fail(KvAdapterStatus::MalformedBlockHeader,
                            "RED:malformed-block-header", &layout);
            }
        }
        if (bh[24] != static_cast<uint8_t>(layout.storage) ||
            bh[25] != static_cast<uint8_t>(layout.order)) {
            return fail(KvAdapterStatus::MalformedBlockHeader,
                        "RED:malformed-block-header", &layout);
        }
        const uint8_t codec_u8 = bh[26];
        if (codec_u8 > static_cast<uint8_t>(KvCodecId::Outlier)) {
            return fail(KvAdapterStatus::UnknownCodec, "RED:unknown-codec", &layout);
        }
        const KvCodecId codec = static_cast<KvCodecId>(codec_u8);
        const BlockPlan & bp = plan[i];
        const uint64_t raw_off = get_u64(bh + 32);
        const uint64_t raw_b = get_u64(bh + 40);
        const uint64_t pay_b = get_u64(bh + 48);
        if (slot != bp.slot || role != bp.role || token_start != bp.token_start ||
            rows != bp.rows || cols != bp.cols) {
            return fail(KvAdapterStatus::MalformedBlockTable,
                        "RED:malformed-block-table", &layout);
        }
        const uint64_t exp_block_raw = static_cast<uint64_t>(rows) * cols * elem;
        if (raw_b != exp_block_raw) {
            return fail(KvAdapterStatus::PayloadSizeMismatch,
                        "RED:payload-size-mismatch", &layout);
        }
        if (raw_off != source_byte_offset(layout, slot, role, token_start)) {
            return fail(KvAdapterStatus::MalformedBlockHeader,
                        "RED:malformed-block-header", &layout);
        }
        const bool raw_lane = (bf & kBlockFlagRawLane) != 0;
        if (raw_lane) {
            if (codec != KvCodecId::Raw || pay_b != exp_block_raw) {
                return fail(KvAdapterStatus::MalformedBlockHeader,
                            "RED:malformed-block-header", &layout);
            }
        } else if (codec == KvCodecId::Raw) {
            return fail(KvAdapterStatus::MalformedBlockHeader,
                        "RED:malformed-block-header", &layout);
        }
        if (pay_b == 0 || pay_b > kMaxPayloadBytes) {
            return fail(KvAdapterStatus::PayloadSizeMismatch,
                        "RED:payload-size-mismatch", &layout);
        }
        if (payload_cursor > wire_len || pay_b > wire_len - payload_cursor) {
            return fail(KvAdapterStatus::TruncatedWire, "RED:truncated-wire", &layout);
        }
        const uint8_t * payload = wire + payload_cursor;
        uint8_t payload_sha[32];
        kv_adapter_sha256(payload, static_cast<size_t>(pay_b), payload_sha);
        if (std::memcmp(payload_sha, bh + 64, 32) != 0) {
            return fail(KvAdapterStatus::PayloadDigestMismatch,
                        "RED:payload-digest-mismatch", &layout);
        }
        if (raw_lane && std::memcmp(payload_sha, bh + 96, 32) != 0) {
            return fail(KvAdapterStatus::PayloadDigestMismatch,
                        "RED:payload-digest-mismatch", &layout);
        }
        ParsedBlock pb;
        pb.payload_off = static_cast<size_t>(payload_cursor);
        pb.payload_len = pay_b;
        pb.raw_lane = raw_lane;
        pb.lossless = (bf & kBlockFlagLossless) != 0;
        pb.codec = codec;
        std::memcpy(pb.payload_sha, bh + 64, 32);
        std::memcpy(pb.raw_block_sha, bh + 96, 32);
        parsed[i] = pb;
        payload_cursor += pay_b;
        payload_sum += pay_b;
    }
    if (payload_sum != header_payload_bytes ||
        payload_cursor != static_cast<uint64_t>(wire_len)) {
        return fail(KvAdapterStatus::PayloadSizeMismatch,
                    "RED:payload-size-mismatch", &layout);
    }

    KvAdapterStats st_local;
    st_local.encode_side = false;
    st_local.lossless = (flags & kContainerFlagLossless) != 0;
    st_local.error_measured = false;
    st_local.container_header_bytes = kContainerHeaderBytes;
    st_local.block_header_bytes = table_bytes;
    st_local.wire_bytes = wire_len;
    st_local.raw_bytes = exp_raw;
    st_local.payload_bytes = payload_sum;
    st_local.compression_ratio = wire_len > 0
            ? static_cast<double>(exp_raw) / static_cast<double>(wire_len) : 0.0;
    st_local.block_stats.reserve(parsed.size());

    try {
        out.layout = layout;
        out.raw_bytes.assign(static_cast<size_t>(exp_raw), 0);
        out.layers.assign(layout.slots, KvLayer{});
        for (uint32_t s = 0; s < layout.slots; ++s) {
            out.layers[s].slot = s;
            out.layers[s].K.rows = layout.tokens;
            out.layers[s].K.cols = width;
            out.layers[s].K.data.assign(static_cast<size_t>(layout.tokens) * width, 0.0f);
            out.layers[s].V.rows = layout.tokens;
            out.layers[s].V.cols = width;
            out.layers[s].V.data.assign(static_cast<size_t>(layout.tokens) * width, 0.0f);
        }
    } catch (...) {
        return fail(KvAdapterStatus::BoundsExceeded, "NODATA:bounds-exceeded", &layout);
    }

    for (uint32_t i = 0; i < block_count; ++i) {
        const ParsedBlock & pb = parsed[i];
        const BlockPlan & bp = plan[i];
        const uint8_t * payload = wire + pb.payload_off;
        const size_t n_el = static_cast<size_t>(bp.rows) * bp.cols;
        std::vector<float> block_vals;
        std::vector<uint8_t> canon(static_cast<size_t>(n_el) * elem);

        if (pb.raw_lane) {
            std::memcpy(canon.data(), payload, canon.size());
            std::vector<float> tmp(n_el);
            bool nonfinite = false;
            if (!deserialize_storage(canon.data(), n_el, layout.storage,
                                     tmp.data(), &nonfinite)) {
                return fail(nonfinite ? KvAdapterStatus::NonFiniteReconstruction
                                      : KvAdapterStatus::PayloadSizeMismatch,
                            nonfinite ? "RED:non-finite-reconstruction"
                                      : "RED:payload-size-mismatch",
                            &layout);
            }
            block_vals = std::move(tmp);
        } else {
            const KvAdapterStatus dst = codec_decode_block(
                    pb.codec, payload, static_cast<size_t>(pb.payload_len),
                    bp.rows, bp.cols, block_vals);
            if (dst != KvAdapterStatus::Ok) {
                return fail(KvAdapterStatus::CodecDecodeFailed,
                            "RED:codec-decode-failed", &layout);
            }
            bool nonfinite = false;
            if (!serialize_storage(block_vals.data(), n_el, layout.storage,
                                   canon.data(), &nonfinite)) {
                return fail(KvAdapterStatus::NonFiniteReconstruction,
                            "RED:non-finite-reconstruction", &layout);
            }
            if (layout.storage != KvStorage::F32) {
                if (!deserialize_storage(canon.data(), n_el, layout.storage,
                                         block_vals.data(), &nonfinite)) {
                    return fail(KvAdapterStatus::NonFiniteReconstruction,
                                "RED:non-finite-reconstruction", &layout);
                }
            } else {
                for (float v : block_vals) {
                    if (!std::isfinite(v)) {
                        return fail(KvAdapterStatus::NonFiniteReconstruction,
                                    "RED:non-finite-reconstruction", &layout);
                    }
                }
            }
        }

        std::vector<float> & dst_data = layer_matrix_data_mut(out, bp.slot, bp.role);
        std::memcpy(dst_data.data() + static_cast<size_t>(bp.token_start) * width,
                    block_vals.data(), n_el * sizeof(float));
        scatter_block_bytes_to_raw(layout, bp.slot, bp.role, bp.token_start,
                                   bp.rows, canon.data(), out.raw_bytes.data());

        KvBlockStat bs;
        bs.slot = bp.slot;
        bs.role = bp.role;
        bs.token_start = bp.token_start;
        bs.rows = bp.rows;
        bs.cols = bp.cols;
        bs.codec = pb.codec;
        bs.raw_lane = pb.raw_lane;
        bs.fallback = false;
        bs.lossless = pb.lossless;
        bs.raw_bytes = static_cast<uint64_t>(n_el) * elem;
        bs.payload_bytes = pb.payload_len;
        bs.raw_offset = source_byte_offset(layout, bp.slot, bp.role, bp.token_start);
        std::memcpy(bs.payload_sha256, pb.payload_sha, 32);
        std::memcpy(bs.raw_block_sha256, pb.raw_block_sha, 32);
        st_local.block_stats.push_back(bs);
        st_local.blocks++;
        st_local.codec_block_counts[static_cast<size_t>(pb.codec)]++;
        if (pb.raw_lane) st_local.raw_blocks++;
        else st_local.codec_blocks++;
    }
    uint8_t wire_sha[32];
    kv_adapter_sha256(wire, wire_len, wire_sha);
    std::memcpy(st_local.wire_sha256, wire_sha, 32);
    // Preserve the per-block fallback flag as informational decode metadata.
    for (uint32_t i = 0; i < block_count; ++i) {
        const uint8_t * bh = wire + kContainerHeaderBytes +
                             static_cast<size_t>(i) * kBlockHeaderBytes;
        if ((bh[7] & kBlockFlagFallback) != 0) {
            st_local.block_stats[i].fallback = true;
            st_local.fallback_blocks++;
        }
    }
    if (stats != nullptr) *stats = st_local;
    if (receipt != nullptr) {
        *receipt = KvAdapterReceipt{};
        receipt->status = KvAdapterStatus::Ok;
        receipt->reason = "OK";
        fill_receipt_common(*receipt, st_local, layout, granularity, label, prov, wire_sha);
    }
    return KvAdapterStatus::Ok;
}

// =============================================================================
// Metrics comparison
// =============================================================================

KvAdapterStatus kv_adapter_compare(
        const KvCapture & reference, const KvCapture & reconstructed,
        KvReconMetrics & out, std::string * reason) {
    out = KvReconMetrics{};
    std::string r1;
    KvAdapterStatus st = kv_adapter_validate_capture(reference, &r1);
    if (st != KvAdapterStatus::Ok) {
        if (reason != nullptr) *reason = r1;
        return st;
    }
    std::string r2;
    st = kv_adapter_validate_capture(reconstructed, &r2);
    if (st != KvAdapterStatus::Ok) {
        if (reason != nullptr) *reason = r2;
        return st;
    }
    const KvLayoutDesc & a = reference.layout;
    const KvLayoutDesc & b = reconstructed.layout;
    if (a.slots != b.slots || a.kv_heads != b.kv_heads || a.tokens != b.tokens ||
        a.head_dim != b.head_dim) {
        if (reason != nullptr) *reason = "NODATA:shape-mismatch";
        return KvAdapterStatus::ShapeMismatch;
    }
    double err_sq = 0.0;
    double ref_sq = 0.0;
    double abs_sum = 0.0;
    double max_abs = 0.0;
    uint64_t n_total = 0;
    for (uint32_t s = 0; s < a.slots; ++s) {
        for (uint8_t role = 0; role < 2; ++role) {
            const std::vector<float> & va = layer_matrix_data(reference, s, role);
            const std::vector<float> & vb = layer_matrix_data(reconstructed, s, role);
            if (va.size() != vb.size()) {
                if (reason != nullptr) *reason = "NODATA:shape-mismatch";
                return KvAdapterStatus::ShapeMismatch;
            }
            for (size_t i = 0; i < va.size(); ++i) {
                const double r = static_cast<double>(va[i]);
                const double g = static_cast<double>(vb[i]);
                const double d = r - g;
                err_sq += d * d;
                ref_sq += r * r;
                abs_sum += std::fabs(d);
                if (std::fabs(d) > max_abs) max_abs = std::fabs(d);
            }
            n_total += va.size();
        }
    }
    if (n_total == 0 || !std::isfinite(err_sq) || !std::isfinite(ref_sq)) {
        if (reason != nullptr) *reason = "NODATA:invalid-argument";
        return KvAdapterStatus::InvalidArgument;
    }
    out.defined = true;
    out.rel_frobenius = ref_sq > 1e-300
            ? std::sqrt(err_sq / ref_sq)
            : (err_sq <= 1e-300 ? 0.0 : 1.0);
    out.mae = abs_sum / static_cast<double>(n_total);
    out.max_abs_error = max_abs;
    if (reason != nullptr) *reason = "OK";
    return KvAdapterStatus::Ok;
}

// =============================================================================
// Receipts
// =============================================================================

std::string kv_adapter_receipt_canonical(const KvAdapterReceipt & receipt) {
    std::ostringstream o;
    o.imbue(std::locale::classic());
    o << "kv_adapter_receipt/v1"
      << " status=" << (receipt.reason.empty()
                              ? std::string(kv_adapter_status_reason(receipt.status))
                              : receipt.reason)
      << " label=" << (receipt.label.empty() ? std::string("UNLABELED") : receipt.label)
      << " granularity=" << kv_adapter_granularity_name(receipt.granularity)
      << " layout_sha256=" << kv_adapter_hex(receipt.layout_sha256, 32)
      << " wire_sha256=" << kv_adapter_hex(receipt.wire_sha256, 32)
      << " lossless=" << (receipt.lossless ? 1 : 0)
      << " error_measured=" << (receipt.error_measured ? 1 : 0)
      << " blocks=" << receipt.blocks
      << " codec_blocks=" << receipt.codec_blocks
      << " raw_blocks=" << receipt.raw_blocks
      << " fallback_blocks=" << receipt.fallback_blocks
      << " raw_bytes=" << receipt.raw_bytes
      << " wire_bytes=" << receipt.wire_bytes
      << " payload_bytes=" << receipt.payload_bytes
      << " compression_ratio=" << jnum(receipt.compression_ratio)
      << " rel_frobenius=" << jnum(receipt.rel_frobenius_error)
      << " mae=" << jnum(receipt.mae)
      << " max_abs=" << jnum(receipt.max_abs_error)
      << " capture_tool=" << (receipt.provenance.capture_tool.empty()
                                     ? std::string("none")
                                     : receipt.provenance.capture_tool)
      << " model_sha256=" << (receipt.provenance.model_sha256.empty()
                                     ? std::string("none")
                                     : receipt.provenance.model_sha256)
      << " extract_sha256=" << (receipt.provenance.extract_sha256.empty()
                                       ? std::string("none")
                                       : receipt.provenance.extract_sha256)
      << " meta_sha256=" << (receipt.provenance.meta_sha256.empty()
                                    ? std::string("none")
                                    : receipt.provenance.meta_sha256);
    return o.str();
}

std::string kv_adapter_receipt_json(const KvAdapterReceipt & receipt) {
    std::ostringstream o;
    o.imbue(std::locale::classic());
    o << "{";
    o << "\"status\":\"" << json_escape_str(kv_adapter_status_reason(receipt.status)) << "\"";
    o << ",\"reason\":\"" << json_escape_str(receipt.reason.empty()
                    ? std::string(kv_adapter_status_reason(receipt.status))
                    : receipt.reason) << "\"";
    o << ",\"label\":\"" << json_escape_str(receipt.label.empty()
                    ? std::string("UNLABELED") : receipt.label) << "\"";
    o << ",\"granularity\":\"" << kv_adapter_granularity_name(receipt.granularity) << "\"";
    o << ",\"layout\":{"
      << "\"slots\":" << receipt.layout.slots
      << ",\"kv_heads\":" << receipt.layout.kv_heads
      << ",\"tokens\":" << receipt.layout.tokens
      << ",\"head_dim\":" << receipt.layout.head_dim
      << ",\"storage\":\"" << kv_adapter_storage_name(receipt.layout.storage) << "\""
      << ",\"order\":\"" << kv_adapter_order_name(receipt.layout.order) << "\""
      << ",\"streams\":\"" << kv_adapter_streams_name(receipt.layout.streams) << "\""
      << ",\"sha256\":\"" << kv_adapter_hex(receipt.layout_sha256, 32) << "\"}";
    o << ",\"wire_sha256\":\"" << kv_adapter_hex(receipt.wire_sha256, 32) << "\"";
    o << ",\"lossless\":" << (receipt.lossless ? "true" : "false");
    o << ",\"error_measured\":" << (receipt.error_measured ? "true" : "false");
    o << ",\"blocks\":" << receipt.blocks;
    o << ",\"codec_blocks\":" << receipt.codec_blocks;
    o << ",\"raw_blocks\":" << receipt.raw_blocks;
    o << ",\"fallback_blocks\":" << receipt.fallback_blocks;
    o << ",\"raw_bytes\":" << receipt.raw_bytes;
    o << ",\"wire_bytes\":" << receipt.wire_bytes;
    o << ",\"payload_bytes\":" << receipt.payload_bytes;
    o << ",\"compression_ratio\":" << jnum(receipt.compression_ratio);
    o << ",\"rel_frobenius\":" << jnum(receipt.rel_frobenius_error);
    o << ",\"mae\":" << jnum(receipt.mae);
    o << ",\"max_abs_error\":" << jnum(receipt.max_abs_error);
    o << ",\"provenance\":{";
    o << "\"capture_tool\":\"" << json_escape_str(receipt.provenance.capture_tool) << "\"";
    o << ",\"model_sha256\":\"" << json_escape_str(receipt.provenance.model_sha256) << "\"";
    o << ",\"extract_sha256\":\"" << json_escape_str(receipt.provenance.extract_sha256) << "\"";
    o << ",\"meta_sha256\":\"" << json_escape_str(receipt.provenance.meta_sha256) << "\"";
    o << ",\"state_blob_sha256\":\"" << json_escape_str(receipt.provenance.state_blob_sha256) << "\"";
    o << "}";
    o << "}";
    return o.str();
}

} // namespace kvadapter
} // namespace cyber_llama
