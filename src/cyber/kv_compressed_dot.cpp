// SPDX-License-Identifier: MIT
// Provenance-Declaration: cyber-llama fork addition (commit 128a487c7, module kv_compressed_dot; rights MIT-llama-fork; base LICENSE MIT, NOTICE.cyber.md).
// Origin: standard-engineering (direct compressed-KV dot kernel from standard Hadamard/quantization algebra).
// Clean-room: authored for cyber-llama from published algorithms, standard mathematics, public specifications and concept-level design notes; no third-party or sibling-repository code copied (NOTICE.cyber.md section 2).
// Provenance note: author declaration observed on disk; not an independent legal attestation.
// Direct compressed-KV dot / attention-score kernel. See the header for the
// math, the bounds and the determinism contract.
//
// Clean-room C++17, standard library only. Purely classical CPU code.

#include "cyber_llama/kv_compressed_dot.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>

namespace cyber_llama {
namespace kvdot {
namespace {

constexpr double   kDblEps        = 2.2204460492503130808472633361816e-16;
constexpr uint64_t kFnvOffsetBasis = 14695981039346656037ULL;
constexpr uint64_t kFnvPrime       = 1099511628211ULL;
constexpr uint32_t kMaxDirectCodebookLevels = 256;

// --- little-endian readers ---------------------------------------------------

uint16_t read_u16(const uint8_t * p) {
    return static_cast<uint16_t>(p[0]) | static_cast<uint16_t>(p[1] << 8);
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

bool is_pow2(uint32_t v) { return v != 0 && (v & (v - 1)) == 0; }

// --- normalized Hadamard (Walsh-Hadamard) transform --------------------------
//
// H is symmetric and orthogonal: H(H(x)) = x and q . H(c) = H(q) . c.
// Unnormalized butterflies followed by a 1/sqrt(n) scaling.

void fwht_normalized(float * v, uint32_t n) {
    for (uint32_t len = 1; len < n; len <<= 1) {
        for (uint32_t i = 0; i < n; i += len << 1) {
            for (uint32_t j = 0; j < len; ++j) {
                const float a = v[i + j];
                const float b = v[i + j + len];
                v[i + j] = a + b;
                v[i + j + len] = a - b;
            }
        }
    }
    const double inv = 1.0 / std::sqrt(static_cast<double>(n));
    for (uint32_t i = 0; i < n; ++i) {
        v[i] = static_cast<float>(static_cast<double>(v[i]) * inv);
    }
}

// --- packed code reader (LSB-first, KVQL layout) -----------------------------

struct CodeReader {
    const uint8_t * p = nullptr;
    uint32_t len = 0;
    uint8_t bits = 0;
    uint32_t acc = 0;
    int nbits = 0;
    uint32_t pos = 0;

    bool next(uint32_t & code) {
        while (nbits < static_cast<int>(bits)) {
            if (pos >= len) {
                return false;
            }
            acc |= static_cast<uint32_t>(p[pos++]) << nbits;
            nbits += 8;
        }
        code = acc & ((1u << bits) - 1u);
        acc >>= bits;
        nbits -= static_cast<int>(bits);
        return true;
    }
};

// --- SHA-256 (FIPS 180-4), self-contained ------------------------------------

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
        k = g;
        g = f;
        f = e;
        e = d + t1;
        d = c;
        c = b;
        b = a;
        a = t1 + t2;
    }
    h[0] += a; h[1] += b; h[2] += c; h[3] += d;
    h[4] += e; h[5] += f; h[6] += g; h[7] += k;
}

void sha256(const uint8_t * data, size_t len, uint8_t out[32]) {
    uint32_t h[8] = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
                    0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};
    size_t pos = 0;
    while (len - pos >= 64) {
        sha256_compress(h, data + pos);
        pos += 64;
    }
    uint8_t tail[128] = {};
    const size_t rem = len - pos;
    if (rem > 0) {
        std::memcpy(tail, data + pos, rem);
    }
    tail[rem] = 0x80u;
    const size_t tail_len = (rem + 1 + 8 <= 64) ? 64 : 128;
    const uint64_t bit_len = static_cast<uint64_t>(len) * 8u;
    for (int i = 0; i < 8; ++i) {
        tail[tail_len - 1 - static_cast<size_t>(i)] =
            static_cast<uint8_t>((bit_len >> (8 * i)) & 0xFFu);
    }
    for (size_t off = 0; off < tail_len; off += 64) {
        sha256_compress(h, tail + off);
    }
    for (int i = 0; i < 8; ++i) {
        out[4 * i]     = static_cast<uint8_t>((h[i] >> 24) & 0xFFu);
        out[4 * i + 1] = static_cast<uint8_t>((h[i] >> 16) & 0xFFu);
        out[4 * i + 2] = static_cast<uint8_t>((h[i] >> 8) & 0xFFu);
        out[4 * i + 3] = static_cast<uint8_t>(h[i] & 0xFFu);
    }
}

// --- adapter helpers --------------------------------------------------------

double rounding_slack(uint32_t n, double abs_sum, double dot) {
    const double u = kDblEps;
    return 2.0 * (static_cast<double>(n) + 8.0) * u * (abs_sum + std::fabs(dot));
}

bool block_common_valid(const KvCodeBlock & b) {
    if (b.padded == 0 || b.count == 0 || b.count > b.padded || b.active > b.padded) {
        return false;
    }
    if (b.active == 0) {
        return false;
    }
    if (b.codes == nullptr || b.code_bytes == 0) {
        return false;
    }
    if (!std::isfinite(b.scale) || b.scale < 0.0f) {
        return false;
    }
    return true;
}

// Reconstruct one block in the ORIGINAL domain (inverse rotation applied when
// the block is rotated). Used by the reference control and the fallback.
KvDotStatus dequant_block_impl(const KvCodeBlock & b, float * out, uint32_t capacity) {
    if (out == nullptr || capacity < b.count) {
        return KvDotStatus::InvalidArgument;
    }
    if (b.count > b.padded || b.active > b.padded || b.padded == 0) {
        return KvDotStatus::ShapeMismatch;
    }
    if (!std::isfinite(b.scale) || b.scale < 0.0f) {
        return KvDotStatus::InvalidScale;
    }
    if (b.asymmetric && !std::isfinite(b.offset)) {
        return KvDotStatus::InvalidScale;
    }
    if (b.codes == nullptr && b.count > 0) {
        return KvDotStatus::InvalidArgument;
    }

    const uint32_t n = b.padded;
    std::vector<float> scratch;
    float * dst = out;
    if (b.rotated) {
        scratch.assign(n, 0.0f);
        dst = scratch.data();
    }
    const uint32_t recon_n = b.rotated ? n : b.count;

    if (b.bits == 0 && !b.codebook) {
        // raw f32 payload
        if (b.asymmetric) {
            return KvDotStatus::UnsupportedFormat;
        }
        for (uint32_t i = 0; i < b.count; ++i) {
            out[i] = read_f32(b.codes + static_cast<size_t>(i) * 4u);
        }
        return KvDotStatus::Ok;
    }
    if (b.bits == 0 || b.bits > 16) {
        return KvDotStatus::InvalidBitWidth;
    }

    CodeReader reader{b.codes, b.code_bytes, b.bits, 0, 0, 0};
    const double qmax_sym = static_cast<double>((1u << (b.bits - 1)) - 1u);
    for (uint32_t i = 0; i < recon_n; ++i) {
        uint32_t code = 0;
        if (!reader.next(code)) {
            return KvDotStatus::TruncatedWire;
        }
        if (b.codebook) {
            if (b.levels == nullptr || code >= b.level_count) {
                return KvDotStatus::MalformedPayload;
            }
            dst[i] = static_cast<float>(static_cast<double>(b.levels[code]) *
                                        static_cast<double>(b.scale));
        } else if (b.asymmetric) {
            dst[i] = static_cast<float>(static_cast<double>(code) *
                                        static_cast<double>(b.scale) +
                                        static_cast<double>(b.offset));
        } else {
            dst[i] = static_cast<float>((static_cast<double>(code) - qmax_sym) *
                                        static_cast<double>(b.scale));
        }
    }
    if (b.rotated) {
        fwht_normalized(dst, n); // H is self-inverse
        std::memcpy(out, dst, sizeof(float) * b.count);
    }
    return KvDotStatus::Ok;
}

// --- uniform int-code adapter ----------------------------------------------

class UniformAdapter final : public KvDotAdapter {
public:
    const char * name() const override { return "kvql-uniform-int"; }
    KvDotFormat format() const override { return KvDotFormat::KvqlUniform; }

    bool supports(const KvCodeBlock & b) const override {
        if (b.codebook || !block_common_valid(b)) {
            return false;
        }
        if (b.bits < kMinBits || b.bits > kMaxBits) {
            return false;
        }
        if (b.asymmetric && !std::isfinite(b.offset)) {
            return false;
        }
        return true;
    }

    KvDotStatus block_dot(const float * q_rot, const KvCodeBlock & b,
                          double & dot, KvDotErrorBound & bound) const override {
        if (q_rot == nullptr) {
            return KvDotStatus::InvalidArgument;
        }
        if (!supports(b)) {
            return KvDotStatus::UnsupportedFormat;
        }
        CodeReader reader{b.codes, b.code_bytes, b.bits, 0, 0, 0};
        double sum_q = 0.0;
        double sum_qc = 0.0;
        double qnorm1 = 0.0;
        double qnorm2 = 0.0;
        for (uint32_t i = 0; i < b.active; ++i) {
            uint32_t code = 0;
            if (!reader.next(code)) {
                return KvDotStatus::TruncatedWire;
            }
            const double w = static_cast<double>(q_rot[i]);
            sum_q += w;
            sum_qc += w * static_cast<double>(code);
            qnorm1 += std::fabs(w);
            qnorm2 += w * w;
        }
        const double qmax_sym = static_cast<double>((1u << (b.bits - 1)) - 1u);
        if (b.asymmetric) {
            dot = static_cast<double>(b.scale) * sum_qc +
                  static_cast<double>(b.offset) * sum_q;
        } else {
            dot = static_cast<double>(b.scale) * (sum_qc - qmax_sym * sum_q);
        }

        const double eps = 0.5 * static_cast<double>(b.scale);
        const double value_max = b.asymmetric
            ? std::max(std::fabs(static_cast<double>(b.offset)),
                       std::fabs(static_cast<double>(b.offset) +
                                 static_cast<double>((1u << b.bits) - 1u) *
                                 static_cast<double>(b.scale)))
            : qmax_sym * static_cast<double>(b.scale);
        bound.eps_max = eps;
        bound.l1_term = eps * qnorm1;
        bound.l2_term = eps * std::sqrt(static_cast<double>(b.active)) *
                        std::sqrt(qnorm2);
        bound.quant_term = std::min(bound.l1_term, bound.l2_term);
        bound.fp_slack = rounding_slack(b.active, value_max * qnorm1, dot);
        bound.abs_bound = bound.quant_term + bound.fp_slack;
        bound.blocks = 1;
        return KvDotStatus::Ok;
    }

    KvDotStatus block_dequant(const KvCodeBlock & b, float * out,
                              uint32_t capacity) const override {
        return dequant_block_impl(b, out, capacity);
    }
};

// --- codebook adapter -------------------------------------------------------

class CodebookAdapter final : public KvDotAdapter {
public:
    const char * name() const override { return "kvql-codebook"; }
    KvDotFormat format() const override { return KvDotFormat::KvqlCodebook; }

    bool supports(const KvCodeBlock & b) const override {
        if (!b.codebook || !block_common_valid(b)) {
            return false;
        }
        if (b.bits < 1 || b.bits > kMaxBits) {
            return false;
        }
        if (b.levels == nullptr || b.level_count < 2 ||
            b.level_count > kMaxDirectCodebookLevels) {
            return false;
        }
        return true;
    }

    KvDotStatus block_dot(const float * q_rot, const KvCodeBlock & b,
                          double & dot, KvDotErrorBound & bound) const override {
        if (q_rot == nullptr) {
            return KvDotStatus::InvalidArgument;
        }
        if (!supports(b)) {
            return KvDotStatus::UnsupportedFormat;
        }
        // Worst-case nearest-level error: half the largest gap of the level
        // partition, including the [-1, 1] endpoint gaps (x/scale lives there).
        std::vector<float> sorted(b.levels, b.levels + b.level_count);
        std::sort(sorted.begin(), sorted.end());
        double max_gap = 0.0;
        double prev = -1.0;
        for (float level : sorted) {
            const double cur = static_cast<double>(level);
            if (cur < -1.0 || cur > 1.0) {
                return KvDotStatus::MalformedPayload;
            }
            max_gap = std::max(max_gap, cur - prev);
            prev = cur;
        }
        max_gap = std::max(max_gap, 1.0 - prev);

        CodeReader reader{b.codes, b.code_bytes, b.bits, 0, 0, 0};
        double acc = 0.0;
        double abs_sum = 0.0;
        double qnorm1 = 0.0;
        double qnorm2 = 0.0;
        for (uint32_t i = 0; i < b.active; ++i) {
            uint32_t code = 0;
            if (!reader.next(code)) {
                return KvDotStatus::TruncatedWire;
            }
            if (code >= b.level_count) {
                return KvDotStatus::MalformedPayload;
            }
            const double w = static_cast<double>(q_rot[i]);
            const double v = static_cast<double>(b.levels[code]) *
                             static_cast<double>(b.scale);
            acc += w * v;
            abs_sum += std::fabs(w * v);
            qnorm1 += std::fabs(w);
            qnorm2 += w * w;
        }
        dot = acc;
        const double eps = static_cast<double>(b.scale) * 0.5 * max_gap;
        bound.eps_max = eps;
        bound.l1_term = eps * qnorm1;
        bound.l2_term = eps * std::sqrt(static_cast<double>(b.active)) *
                        std::sqrt(qnorm2);
        bound.quant_term = std::min(bound.l1_term, bound.l2_term);
        bound.fp_slack = rounding_slack(b.active, abs_sum, dot);
        bound.abs_bound = bound.quant_term + bound.fp_slack;
        bound.blocks = 1;
        return KvDotStatus::Ok;
    }

    KvDotStatus block_dequant(const KvCodeBlock & b, float * out,
                              uint32_t capacity) const override {
        return dequant_block_impl(b, out, capacity);
    }
};

// --- raw f32 adapter --------------------------------------------------------

class RawAdapter final : public KvDotAdapter {
public:
    const char * name() const override { return "kvql-raw-f32"; }
    KvDotFormat format() const override { return KvDotFormat::RawF32; }

    bool supports(const KvCodeBlock & b) const override {
        return b.bits == 0 && !b.codebook && !b.asymmetric && !b.rotated &&
               b.count > 0 && b.count == b.active && b.codes != nullptr &&
               b.code_bytes >= static_cast<uint64_t>(b.count) * 4u;
    }

    KvDotStatus block_dot(const float * q_rot, const KvCodeBlock & b,
                          double & dot, KvDotErrorBound & bound) const override {
        if (q_rot == nullptr) {
            return KvDotStatus::InvalidArgument;
        }
        if (!supports(b)) {
            return KvDotStatus::UnsupportedFormat;
        }
        double acc = 0.0;
        double abs_sum = 0.0;
        double qnorm1 = 0.0;
        double qnorm2 = 0.0;
        for (uint32_t i = 0; i < b.count; ++i) {
            const double w = static_cast<double>(q_rot[i]);
            const double x = static_cast<double>(read_f32(b.codes + static_cast<size_t>(i) * 4u));
            acc += w * x;
            abs_sum += std::fabs(w * x);
            qnorm1 += std::fabs(w);
            qnorm2 += w * w;
        }
        dot = acc;
        bound.eps_max = 0.0;
        bound.l1_term = 0.0;
        bound.l2_term = 0.0;
        bound.quant_term = 0.0;
        bound.fp_slack = rounding_slack(b.count, abs_sum, dot);
        bound.abs_bound = bound.fp_slack;
        bound.blocks = 1;
        return KvDotStatus::Ok;
    }

    KvDotStatus block_dequant(const KvCodeBlock & b, float * out,
                              uint32_t capacity) const override {
        return dequant_block_impl(b, out, capacity);
    }
};

const UniformAdapter  g_uniform;
const CodebookAdapter g_codebook;
const RawAdapter      g_raw;

// --- KVQL wire parsing ------------------------------------------------------

struct ParsedWire {
    bool raw = false;
    bool rotated = false;
    bool asymmetric = false;
    bool codebook = false;
    uint8_t bits = 0;
    uint32_t block_size = 0;
    uint32_t elements = 0;
    uint32_t blocks = 0;
    const uint8_t * payload = nullptr;
    size_t payload_len = 0;
    std::vector<float> levels;
    size_t pos = 0; // cursor after the optional codebook
};

KvDotStatus parse_wire(const uint8_t * wire, size_t wire_len, bool verify_checksum,
                       ParsedWire & pw) {
    pw = ParsedWire{};
    if (wire == nullptr) {
        return KvDotStatus::InvalidArgument;
    }
    if (wire_len < kKvqlHeaderBytes) {
        return KvDotStatus::TruncatedWire;
    }
    if (std::memcmp(wire, "KVQL", 4) != 0) {
        return KvDotStatus::BadMagic;
    }
    if (read_u16(wire + 4) != 1u) {
        return KvDotStatus::UnsupportedVersion;
    }
    const uint8_t flags = wire[6];
    if ((flags & 0xF0u) != 0u) {
        return KvDotStatus::MalformedPayload;
    }
    pw.raw = (flags & 0x04u) != 0u;
    pw.rotated = (flags & 0x01u) != 0u;
    pw.asymmetric = (flags & 0x02u) != 0u;
    pw.codebook = (flags & 0x08u) != 0u;
    pw.bits = wire[7];
    pw.block_size = read_u32(wire + 8);
    pw.elements = read_u32(wire + 12);
    pw.blocks = read_u32(wire + 16);
    const uint64_t payload_bytes = read_u64(wire + 24);

    if (pw.block_size == 0 || pw.block_size > kMaxBlockSize) {
        return KvDotStatus::InvalidArgument;
    }
    if (pw.rotated && !is_pow2(pw.block_size)) {
        return KvDotStatus::MalformedPayload;
    }
    if (pw.elements == 0 || pw.elements > kMaxElements) {
        return KvDotStatus::ShapeMismatch;
    }
    const uint64_t expected_blocks =
        (static_cast<uint64_t>(pw.elements) + pw.block_size - 1u) / pw.block_size;
    if (pw.blocks != expected_blocks) {
        return KvDotStatus::ShapeMismatch;
    }
    const uint64_t available = static_cast<uint64_t>(wire_len - kKvqlHeaderBytes);
    if (payload_bytes > available) {
        return KvDotStatus::TruncatedWire;
    }
    if (payload_bytes != available) {
        return KvDotStatus::MalformedPayload;
    }
    pw.payload = wire + kKvqlHeaderBytes;
    pw.payload_len = static_cast<size_t>(available);

    if (verify_checksum) {
        uint64_t h = kFnvOffsetBasis;
        for (size_t i = 0; i < 32; ++i) {
            h ^= static_cast<uint64_t>(wire[i]);
            h *= kFnvPrime;
        }
        for (size_t i = 0; i < pw.payload_len; ++i) {
            h ^= static_cast<uint64_t>(pw.payload[i]);
            h *= kFnvPrime;
        }
        if (read_u64(wire + 32) != h) {
            return KvDotStatus::ChecksumMismatch;
        }
    }

    if (pw.raw) {
        if (pw.bits != 0 || pw.codebook || pw.asymmetric ||
            payload_bytes != static_cast<uint64_t>(pw.elements) * 4u) {
            return KvDotStatus::MalformedPayload;
        }
        // The KVQL decoder reads raw values as stored; no inverse rotation.
        pw.rotated = false;
        return KvDotStatus::Ok;
    }

    if (pw.bits < kMinBits || pw.bits > kMaxBits) {
        return KvDotStatus::InvalidBitWidth;
    }
    if (pw.codebook && pw.asymmetric) {
        return KvDotStatus::MalformedPayload;
    }
    if (pw.codebook) {
        if (pw.payload_len < 2u) {
            return KvDotStatus::TruncatedWire;
        }
        const uint16_t count = read_u16(pw.payload);
        const size_t max_levels = size_t(1) << pw.bits;
        if (count < 2 || count > max_levels ||
            static_cast<uint64_t>(2u) + static_cast<uint64_t>(count) * 4u >
                pw.payload_len) {
            return KvDotStatus::MalformedPayload;
        }
        pw.levels.resize(count);
        for (uint16_t i = 0; i < count; ++i) {
            pw.levels[i] = read_f32(pw.payload + 2u + static_cast<size_t>(i) * 4u);
            if (!std::isfinite(pw.levels[i])) {
                return KvDotStatus::MalformedPayload;
            }
        }
        pw.pos = 2u + static_cast<size_t>(count) * 4u;
    }
    return KvDotStatus::Ok;
}

KvDotStatus next_block(const ParsedWire & pw, size_t & pos, uint32_t index,
                       KvCodeBlock & b) {
    b = KvCodeBlock{};
    b.rotated = pw.rotated;
    const uint64_t base = static_cast<uint64_t>(index) * pw.block_size;
    const uint64_t remaining = static_cast<uint64_t>(pw.elements) - base;
    const uint32_t count = static_cast<uint32_t>(
        std::min<uint64_t>(pw.block_size, remaining));

    if (pw.raw) {
        b.count = count;
        b.padded = count;
        b.active = count;
        b.codes = pw.payload + static_cast<size_t>(base) * 4u;
        b.code_bytes = count * 4u;
        b.bits = 0;
        return KvDotStatus::Ok;
    }

    b.count = count;
    b.padded = pw.block_size;
    b.active = pw.rotated ? pw.block_size : count;
    b.bits = pw.bits;
    b.asymmetric = pw.asymmetric;
    b.codebook = pw.codebook;
    b.levels = pw.levels.empty() ? nullptr : pw.levels.data();
    b.level_count = static_cast<uint32_t>(pw.levels.size());

    if (pos + 4u > pw.payload_len) {
        return KvDotStatus::TruncatedWire;
    }
    b.scale = read_f32(pw.payload + pos);
    pos += 4u;
    if (!std::isfinite(b.scale) || b.scale < 0.0f) {
        return KvDotStatus::InvalidScale;
    }
    if (pw.asymmetric) {
        if (pos + 4u > pw.payload_len) {
            return KvDotStatus::TruncatedWire;
        }
        b.offset = read_f32(pw.payload + pos);
        pos += 4u;
        if (!std::isfinite(b.offset)) {
            return KvDotStatus::InvalidScale;
        }
    }
    const uint64_t code_bytes =
        (static_cast<uint64_t>(pw.block_size) * pw.bits + 7u) / 8u;
    if (static_cast<uint64_t>(pos) + code_bytes > pw.payload_len) {
        return KvDotStatus::TruncatedWire;
    }
    b.codes = pw.payload + pos;
    b.code_bytes = static_cast<uint32_t>(code_bytes);
    pos += static_cast<size_t>(code_bytes);
    return KvDotStatus::Ok;
}

// --- shared scoring core ----------------------------------------------------

KvDotStatus dot_with_parsed(const KvQueryPlan & plan, const ParsedWire & pw,
                            const KvDotAdapter & adapter, double & dot,
                            KvDotErrorBound * bound, KvDotStats * stats,
                            const KvDotOptions & options) {
    if (stats != nullptr) {
        *stats = KvDotStats{};
    }
    auto fail = [stats](KvDotStatus st) {
        if (stats != nullptr) {
            stats->status = st;
        }
        return st;
    };

    if (!kv_dot_ok(plan.status)) {
        return fail(plan.status);
    }
    if (plan.dim != pw.elements) {
        return fail(KvDotStatus::ShapeMismatch);
    }
    if (plan.query.size() != plan.dim) {
        return fail(KvDotStatus::ShapeMismatch);
    }
    if (plan.is_rotated != pw.rotated) {
        return fail(KvDotStatus::ShapeMismatch);
    }
    if (pw.rotated && plan.block_size != pw.block_size) {
        return fail(KvDotStatus::ShapeMismatch);
    }
    for (float q : plan.query) {
        if (!std::isfinite(q)) {
            return fail(KvDotStatus::NonFiniteInput);
        }
    }
    const float * q_dot = kv_plan_dot_query(plan);
    if (q_dot == nullptr) {
        return fail(KvDotStatus::InvalidArgument);
    }
    if (pw.raw && !options.allow_raw) {
        return fail(KvDotStatus::UnsupportedFormat);
    }
    if (adapter.format() == KvDotFormat::RawF32 && !pw.raw) {
        return fail(KvDotStatus::UnsupportedFormat);
    }

    double acc = 0.0;
    KvDotErrorBound acc_bound{};
    KvDotStats st{};
    st.rotated = pw.rotated;
    st.elements = pw.elements;
    if (pw.codebook) {
        st.meta_bytes += 2u + 4u * pw.levels.size();
    }

    size_t pos = pw.pos;
    std::vector<float> scratch;
    for (uint32_t index = 0; index < pw.blocks; ++index) {
        KvCodeBlock block;
        const KvDotStatus bst = next_block(pw, pos, index, block);
        if (!kv_dot_ok(bst)) {
            return fail(bst);
        }
        const uint64_t base = static_cast<uint64_t>(index) * pw.block_size;
        const float * qs = q_dot + static_cast<size_t>(base);

        double d = 0.0;
        KvDotErrorBound b{};
        if (adapter.supports(block)) {
            const KvDotStatus dst = adapter.block_dot(qs, block, d, b);
            if (!kv_dot_ok(dst)) {
                return fail(dst);
            }
            ++st.blocks_direct;
            st.code_bytes += block.code_bytes;
            st.meta_bytes += 4u + (block.asymmetric ? 4u : 0u);
            if (!pw.raw) {
                st.int_macs += block.active;
            }
        } else if (options.fallback_to_dequant) {
            scratch.assign(block.count, 0.0f);
            const KvDotStatus dst =
                dequant_block_impl(block, scratch.data(), block.count);
            if (!kv_dot_ok(dst)) {
                return fail(dst);
            }
            double fd = 0.0;
            for (uint32_t i = 0; i < block.count; ++i) {
                fd += static_cast<double>(plan.query[static_cast<size_t>(base) + i]) *
                      static_cast<double>(scratch[i]);
            }
            d = fd;
            b = KvDotErrorBound{}; // the fallback is the dequant reference
            b.blocks = 1;
            ++st.blocks_fallback;
            st.code_bytes += block.code_bytes;
            st.meta_bytes += 4u + (block.asymmetric ? 4u : 0u);
            st.dequant_values += block.count;
        } else {
            return fail(KvDotStatus::UnsupportedFormat);
        }
        acc += d;
        acc_bound.add(b);
        ++st.blocks;
    }
    if (!pw.raw && pos != pw.payload_len) {
        return fail(KvDotStatus::MalformedPayload);
    }

    st.fallback = st.blocks_fallback > 0;
    st.status = KvDotStatus::Ok;
    if (stats != nullptr) {
        *stats = st;
    }
    if (bound != nullptr) {
        *bound = acc_bound;
    }
    dot = acc;
    return KvDotStatus::Ok;
}

} // namespace

// -----------------------------------------------------------------------------
// Public API
// -----------------------------------------------------------------------------

const char * kv_dot_status_reason(KvDotStatus status) {
    switch (status) {
        case KvDotStatus::Ok:                 return "OK";
        case KvDotStatus::InvalidArgument:    return "RED:invalid-argument";
        case KvDotStatus::ShapeMismatch:      return "RED:shape-mismatch";
        case KvDotStatus::NonFiniteInput:     return "RED:non-finite-input";
        case KvDotStatus::UnsupportedFormat:  return "NODATA:unsupported-format";
        case KvDotStatus::TruncatedWire:      return "NODATA:truncated-wire";
        case KvDotStatus::BadMagic:           return "RED:bad-magic";
        case KvDotStatus::UnsupportedVersion: return "RED:unsupported-version";
        case KvDotStatus::ChecksumMismatch:   return "RED:checksum-mismatch";
        case KvDotStatus::MalformedPayload:   return "RED:malformed-payload";
        case KvDotStatus::InvalidBitWidth:    return "RED:invalid-bit-width";
        case KvDotStatus::InvalidScale:       return "RED:invalid-scale";
        case KvDotStatus::AdapterFailure:     return "RED:adapter-failure";
    }
    return "RED:unknown-status";
}

void KvDotErrorBound::add(const KvDotErrorBound & other) {
    abs_bound += other.abs_bound;
    quant_term += other.quant_term;
    l1_term += other.l1_term;
    l2_term += other.l2_term;
    fp_slack += other.fp_slack;
    eps_max = std::max(eps_max, other.eps_max);
    blocks += other.blocks;
}

const KvDotAdapter & kv_dot_adapter_uniform() { return g_uniform; }
const KvDotAdapter & kv_dot_adapter_codebook() { return g_codebook; }
const KvDotAdapter & kv_dot_adapter_raw_f32() { return g_raw; }

const KvDotAdapter * kv_dot_find_adapter(KvDotFormat format) {
    switch (format) {
        case KvDotFormat::KvqlUniform:  return &g_uniform;
        case KvDotFormat::KvqlCodebook: return &g_codebook;
        case KvDotFormat::RawF32:       return &g_raw;
    }
    return nullptr;
}

KvDotStatus kv_dequant_block(const KvCodeBlock & block, float * out,
                             uint32_t capacity) {
    return dequant_block_impl(block, out, capacity);
}

KvDotStatus kv_plan_query(const float * query, uint32_t dim, uint32_t block_size,
                          bool rotate, KvQueryPlan & plan) {
    plan = KvQueryPlan{};
    if (query == nullptr || dim == 0 || dim > kMaxElements) {
        plan.status = KvDotStatus::InvalidArgument;
        return plan.status;
    }
    for (uint32_t i = 0; i < dim; ++i) {
        if (!std::isfinite(query[i])) {
            plan.status = KvDotStatus::NonFiniteInput;
            return plan.status;
        }
    }
    plan.query.assign(query, query + dim);
    plan.dim = dim;
    plan.block_size = block_size;
    plan.is_rotated = rotate;
    if (!rotate) {
        plan.status = KvDotStatus::Ok;
        return plan.status;
    }
    if (block_size == 0 || block_size > kMaxBlockSize || !is_pow2(block_size)) {
        plan.status = KvDotStatus::InvalidArgument;
        return plan.status;
    }
    const uint64_t padded =
        (static_cast<uint64_t>(dim) + block_size - 1u) / block_size * block_size;
    plan.rotated.assign(static_cast<size_t>(padded), 0.0f);
    std::vector<float> scratch(block_size, 0.0f);
    for (uint64_t base = 0; base < padded; base += block_size) {
        std::fill(scratch.begin(), scratch.end(), 0.0f);
        for (uint32_t i = 0; i < block_size && base + i < dim; ++i) {
            scratch[i] = query[base + i];
        }
        fwht_normalized(scratch.data(), block_size);
        for (uint32_t i = 0; i < block_size; ++i) {
            if (!std::isfinite(scratch[i])) {
                plan = KvQueryPlan{};
                plan.status = KvDotStatus::NonFiniteInput;
                return plan.status;
            }
            plan.rotated[static_cast<size_t>(base) + i] = scratch[i];
        }
    }
    plan.status = KvDotStatus::Ok;
    return plan.status;
}

const float * kv_plan_dot_query(const KvQueryPlan & plan) {
    if (!kv_dot_ok(plan.status) || plan.query.empty()) {
        return nullptr;
    }
    return plan.is_rotated ? plan.rotated.data() : plan.query.data();
}

KvDotStatus kv_compressed_dot_with_plan(const KvQueryPlan & plan,
                                       const uint8_t * wire, size_t wire_len,
                                       const KvDotAdapter & adapter,
                                       double & dot,
                                       KvDotErrorBound * bound,
                                       KvDotStats * stats,
                                       const KvDotOptions & options) {
    if (stats != nullptr) {
        *stats = KvDotStats{};
    }
    ParsedWire pw;
    const KvDotStatus pst = parse_wire(wire, wire_len, options.verify_checksum, pw);
    if (!kv_dot_ok(pst)) {
        if (stats != nullptr) {
            stats->status = pst;
        }
        return pst;
    }
    return dot_with_parsed(plan, pw, adapter, dot, bound, stats, options);
}

KvDotStatus kv_compressed_dot(const float * query, uint32_t dim,
                              const uint8_t * wire, size_t wire_len,
                              const KvDotAdapter & adapter,
                              double & dot, KvDotErrorBound * bound,
                              KvDotStats * stats,
                              const KvDotOptions & options) {
    if (stats != nullptr) {
        *stats = KvDotStats{};
    }
    if (query == nullptr || dim == 0) {
        if (stats != nullptr) {
            stats->status = KvDotStatus::InvalidArgument;
        }
        return KvDotStatus::InvalidArgument;
    }
    ParsedWire pw;
    const KvDotStatus pst = parse_wire(wire, wire_len, options.verify_checksum, pw);
    if (!kv_dot_ok(pst)) {
        if (stats != nullptr) {
            stats->status = pst;
        }
        return pst;
    }
    KvQueryPlan plan;
    const KvDotStatus qst = kv_plan_query(query, dim, pw.block_size, pw.rotated, plan);
    if (!kv_dot_ok(qst)) {
        if (stats != nullptr) {
            stats->status = qst;
        }
        return qst;
    }
    return dot_with_parsed(plan, pw, adapter, dot, bound, stats, options);
}

KvDotStatus kv_compressed_dot_auto(const float * query, uint32_t dim,
                                  const uint8_t * wire, size_t wire_len,
                                  double & dot, KvDotErrorBound * bound,
                                  KvDotStats * stats,
                                  const KvDotOptions & options) {
    ParsedWire pw;
    const KvDotStatus pst = parse_wire(wire, wire_len, options.verify_checksum, pw);
    if (!kv_dot_ok(pst)) {
        if (stats != nullptr) {
            *stats = KvDotStats{};
            stats->status = pst;
        }
        return pst;
    }
    const KvDotAdapter * adapter = nullptr;
    if (pw.raw) {
        adapter = kv_dot_find_adapter(KvDotFormat::RawF32);
    } else if (pw.codebook) {
        adapter = kv_dot_find_adapter(KvDotFormat::KvqlCodebook);
    } else {
        adapter = kv_dot_find_adapter(KvDotFormat::KvqlUniform);
    }
    if (adapter == nullptr) {
        if (stats != nullptr) {
            *stats = KvDotStats{};
            stats->status = KvDotStatus::UnsupportedFormat;
        }
        return KvDotStatus::UnsupportedFormat;
    }
    return kv_compressed_dot(query, dim, wire, wire_len, *adapter, dot, bound,
                             stats, options);
}

KvDotStatus kv_dequant_dot_control(const float * query, uint32_t dim,
                                   const uint8_t * wire, size_t wire_len,
                                   double & dot, uint64_t * dequant_values) {
    if (dequant_values != nullptr) {
        *dequant_values = 0;
    }
    if (query == nullptr || dim == 0) {
        return KvDotStatus::InvalidArgument;
    }
    ParsedWire pw;
    const KvDotStatus pst = parse_wire(wire, wire_len, true, pw);
    if (!kv_dot_ok(pst)) {
        return pst;
    }
    if (pw.elements != dim) {
        return KvDotStatus::ShapeMismatch;
    }
    for (uint32_t i = 0; i < dim; ++i) {
        if (!std::isfinite(query[i])) {
            return KvDotStatus::NonFiniteInput;
        }
    }
    double acc = 0.0;
    size_t pos = pw.pos;
    std::vector<float> scratch;
    uint64_t decoded = 0;
    for (uint32_t index = 0; index < pw.blocks; ++index) {
        KvCodeBlock block;
        const KvDotStatus bst = next_block(pw, pos, index, block);
        if (!kv_dot_ok(bst)) {
            return bst;
        }
        scratch.assign(block.count, 0.0f);
        const KvDotStatus dst = dequant_block_impl(block, scratch.data(), block.count);
        if (!kv_dot_ok(dst)) {
            return dst;
        }
        const uint64_t base = static_cast<uint64_t>(index) * pw.block_size;
        for (uint32_t i = 0; i < block.count; ++i) {
            acc += static_cast<double>(query[static_cast<size_t>(base) + i]) *
                   static_cast<double>(scratch[i]);
        }
        decoded += block.count;
    }
    if (!pw.raw && pos != pw.payload_len) {
        return KvDotStatus::MalformedPayload;
    }
    if (dequant_values != nullptr) {
        *dequant_values = decoded;
    }
    dot = acc;
    return KvDotStatus::Ok;
}

// --- receipt ----------------------------------------------------------------

namespace {

void put_hex64(std::string & out, uint64_t v) {
    char buf[17];
    std::snprintf(buf, sizeof(buf), "%016llx",
                  static_cast<unsigned long long>(v));
    out += buf;
}

uint64_t double_bits(double v) {
    uint64_t bits = 0;
    std::memcpy(&bits, &v, sizeof(bits));
    return bits;
}

} // namespace

std::string kv_dot_receipt_canonical(const KvDotReceipt & receipt) {
    std::string out = "kvdot1";
    out += " dim=" + std::to_string(receipt.dim);
    out += " blocks=" + std::to_string(receipt.blocks);
    out += " direct=" + std::to_string(receipt.blocks_direct);
    out += " fallback_blocks=" + std::to_string(receipt.blocks_fallback);
    out += " wire_bytes=" + std::to_string(receipt.wire_bytes);
    out += " code_bytes=" + std::to_string(receipt.code_bytes);
    out += " meta_bytes=" + std::to_string(receipt.meta_bytes);
    out += " int_macs=" + std::to_string(receipt.int_macs);
    out += " dequant_values=" + std::to_string(receipt.dequant_values);
    out += " rotated=";
    out += receipt.rotated ? "1" : "0";
    out += " fallback=";
    out += receipt.fallback ? "1" : "0";
    out += " status=";
    out += std::to_string(static_cast<int32_t>(receipt.status));
    out += " dot=0x";
    put_hex64(out, double_bits(receipt.dot));
    out += " bound=0x";
    put_hex64(out, double_bits(receipt.abs_bound));
    return out;
}

KvDotReceipt kv_dot_receipt(const KvDotStats & stats, double dot, double abs_bound,
                            size_t wire_len) {
    KvDotReceipt r;
    r.dim = stats.elements;
    r.blocks = stats.blocks;
    r.blocks_direct = stats.blocks_direct;
    r.blocks_fallback = stats.blocks_fallback;
    r.wire_bytes = static_cast<uint64_t>(wire_len);
    r.code_bytes = stats.code_bytes;
    r.meta_bytes = stats.meta_bytes;
    r.int_macs = stats.int_macs;
    r.dequant_values = stats.dequant_values;
    r.dot = dot;
    r.abs_bound = abs_bound;
    r.rotated = stats.rotated;
    r.fallback = stats.fallback;
    r.status = stats.status;
    const std::string canonical = kv_dot_receipt_canonical(r);
    sha256(reinterpret_cast<const uint8_t *>(canonical.data()), canonical.size(),
           r.digest);
    return r;
}

std::string kv_dot_digest_hex(const uint8_t digest[32]) {
    static const char * kHex = "0123456789abcdef";
    std::string out;
    out.reserve(64);
    for (int i = 0; i < 32; ++i) {
        out.push_back(kHex[digest[i] >> 4]);
        out.push_back(kHex[digest[i] & 0x0Fu]);
    }
    return out;
}

} // namespace kvdot
} // namespace cyber_llama
