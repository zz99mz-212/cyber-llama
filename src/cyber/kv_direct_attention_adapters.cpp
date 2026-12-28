// Clean-room deterministic direct compressed-KV attention / dot adapters for
// the shipped KVMP (kv_mixed_precision_codec) and KVRE
// (kv_rot_entropy_codec) wires. Classical CPU numerical code only: no quantum
// algorithm, quantum speedup, GPU or accelerator claim is made.

#include "cyber_llama/kv_direct_attention_adapters.hpp"

#include "cyber_llama/kv_mixed_precision_codec.hpp"
#include "cyber_llama/kv_rot_entropy_codec.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <utility>

namespace cyber_llama {
namespace kvdirect {

namespace {

// ---------------------------------------------------------------------------
// Little-endian readers / writers
// ---------------------------------------------------------------------------

uint16_t rd_u16(const uint8_t * p) noexcept {
    return static_cast<uint16_t>(static_cast<uint16_t>(p[0]) |
                                (static_cast<uint16_t>(p[1]) << 8));
}

uint32_t rd_u32(const uint8_t * p) noexcept {
    return static_cast<uint32_t>(p[0]) |
           (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) |
           (static_cast<uint32_t>(p[3]) << 24);
}

uint64_t rd_u64(const uint8_t * p) noexcept {
    uint64_t v = 0;
    for (int i = 0; i < 8; ++i) v |= static_cast<uint64_t>(p[i]) << (8 * i);
    return v;
}

float rd_f32(const uint8_t * p) noexcept {
    const uint32_t bits = rd_u32(p);
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

bool is_pow2(uint32_t v) noexcept { return v != 0 && (v & (v - 1)) == 0; }

// ---------------------------------------------------------------------------
// FNV-1a 64 (incremental)
// ---------------------------------------------------------------------------

constexpr uint64_t kFnvOffset = 0xcbf29ce484222325ULL;
constexpr uint64_t kFnvPrime = 0x00000100000001B3ULL;

uint64_t fnv_update(uint64_t h, const uint8_t * data, size_t len) noexcept {
    for (size_t i = 0; i < len; ++i) {
        h ^= static_cast<uint64_t>(data[i]);
        h *= kFnvPrime;
    }
    return h;
}

// ---------------------------------------------------------------------------
// SHA-256
// ---------------------------------------------------------------------------

constexpr uint32_t kShaK[64] = {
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

inline uint32_t rotr32(uint32_t x, uint32_t n) noexcept {
    return (x >> n) | (x << (32 - n));
}

void sha256_block(uint32_t h[8], const uint8_t block[64]) noexcept {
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
        const uint32_t s1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
        const uint32_t ch = (e & f) ^ (~e & g);
        const uint32_t t1 = hh + s1 + ch + kShaK[i] + w[i];
        const uint32_t s0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
        const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        const uint32_t t2 = s0 + maj;
        hh = g; g = f; f = e; e = d + t1;
        d = c; c = b; b = a; a = t1 + t2;
    }
    h[0] += a; h[1] += b; h[2] += c; h[3] += d;
    h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
}

void sha256_bytes(const uint8_t * data, size_t len, uint8_t out[32]) noexcept {
    uint32_t h[8] = { 0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
                     0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u };
    size_t off = 0;
    while (len - off >= 64) {
        sha256_block(h, data + off);
        off += 64;
    }
    uint8_t tail[128] = {};
    const size_t rem = len - off;
    if (rem != 0) std::memcpy(tail, data + off, rem);
    tail[rem] = 0x80u;
    const size_t blocks = (rem + 9u <= 64u) ? 1u : 2u;
    const uint64_t bitlen = static_cast<uint64_t>(len) * 8ull;
    for (int i = 0; i < 8; ++i) {
        tail[blocks * 64u - 1u - static_cast<size_t>(i)] =
            static_cast<uint8_t>((bitlen >> (8 * i)) & 0xFFu);
    }
    sha256_block(h, tail);
    if (blocks == 2u) sha256_block(h, tail + 64);
    for (int i = 0; i < 8; ++i) {
        out[4 * i]     = static_cast<uint8_t>((h[i] >> 24) & 0xFFu);
        out[4 * i + 1] = static_cast<uint8_t>((h[i] >> 16) & 0xFFu);
        out[4 * i + 2] = static_cast<uint8_t>((h[i] >> 8) & 0xFFu);
        out[4 * i + 3] = static_cast<uint8_t>(h[i] & 0xFFu);
    }
}

std::string hex_bytes(const uint8_t * bytes, size_t len) {
    static const char kHex[] = "0123456789abcdef";
    std::string s;
    s.reserve(len * 2);
    for (size_t i = 0; i < len; ++i) {
        s.push_back(kHex[bytes[i] >> 4]);
        s.push_back(kHex[bytes[i] & 0x0Fu]);
    }
    return s;
}

// ---------------------------------------------------------------------------
// binary16
// ---------------------------------------------------------------------------

double f16_to_double(uint16_t h) noexcept {
    const double sign = (h & 0x8000u) ? -1.0 : 1.0;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x3FFu;
    if (exp == 0u) {
        if (mant == 0u) return sign * 0.0;
        return sign * std::ldexp(static_cast<double>(mant), -24);
    }
    if (exp == 31u) {
        return mant != 0u ? std::numeric_limits<double>::quiet_NaN()
                          : sign * std::numeric_limits<double>::infinity();
    }
    return sign * std::ldexp(static_cast<double>(1024u + mant),
                            static_cast<int>(exp) - 25);
}

float f16_to_float(uint16_t h) noexcept {
    return static_cast<float>(f16_to_double(h));
}

// ---------------------------------------------------------------------------
// Normalized Walsh-Hadamard transform (orthonormal, symmetric, self-inverse)
// ---------------------------------------------------------------------------

void fwht_double(double * v, uint32_t n) noexcept {
    for (uint32_t h = 1; h < n; h <<= 1) {
        for (uint32_t i = 0; i < n; i += (h << 1)) {
            for (uint32_t j = i; j < i + h; ++j) {
                const double a = v[j];
                const double b = v[j + h];
                v[j] = a + b;
                v[j + h] = a - b;
            }
        }
    }
    const double s = 1.0 / std::sqrt(static_cast<double>(n));
    for (uint32_t i = 0; i < n; ++i) v[i] *= s;
}

// ---------------------------------------------------------------------------
// LSB-first bounded bit reader
// ---------------------------------------------------------------------------

struct BitReader {
    const uint8_t * p = nullptr;
    size_t len = 0;
    size_t bitpos = 0;
    bool ok = true;

    BitReader() = default;
    BitReader(const uint8_t * data, size_t n) : p(data), len(n) {}

    uint32_t read_lsb(int width) noexcept {
        uint32_t v = 0;
        for (int i = 0; i < width; ++i) {
            if (bitpos >= len * 8u) { ok = false; return 0; }
            const uint32_t b = (p[bitpos >> 3] >> (bitpos & 7u)) & 1u;
            v |= b << i;
            ++bitpos;
        }
        return v;
    }
    bool finish_zero_pad(size_t & consumed) noexcept {
        if (!ok) return false;
        const size_t used = (bitpos + 7u) / 8u;
        if (used > len) { ok = false; return false; }
        for (size_t bit = bitpos; bit < used * 8u; ++bit) {
            if (((p[bit >> 3] >> (bit & 7u)) & 1u) != 0u) { ok = false; return false; }
        }
        consumed = used;
        return true;
    }
};

bool get_varint(const uint8_t * p, size_t len, size_t & pos, uint32_t & out) {
    uint32_t x = 0;
    int shift = 0;
    for (int i = 0; i < 5; ++i) {
        if (pos >= len) return false;
        const uint8_t b = p[pos++];
        x |= static_cast<uint32_t>(b & 0x7Fu) << shift;
        if ((b & 0x80u) == 0u) {
            if (i > 0 && (b & 0x7Fu) == 0u) return false; // overlong
            out = x;
            return true;
        }
        shift += 7;
    }
    return false;
}

int32_t sign_extend(uint32_t u, uint32_t bits) noexcept {
    const uint32_t sign = 1u << (bits - 1u);
    return static_cast<int32_t>((u ^ sign) - sign);
}

// ---------------------------------------------------------------------------
// Failure helper
// ---------------------------------------------------------------------------

DirectStatus fail_with(DirectStatus status, std::string * reason) {
    if (reason != nullptr) *reason = direct_status_reason(status);
    return status;
}

} // namespace

// ===========================================================================
// Public status / primitives
// ===========================================================================

const char * direct_status_reason(DirectStatus status) noexcept {
    switch (status) {
        case DirectStatus::Ok:                 return "OK";
        case DirectStatus::InvalidArgument:    return "RED:invalid-argument";
        case DirectStatus::EmptyInput:         return "NODATA:empty-input";
        case DirectStatus::ShapeMismatch:      return "NODATA:shape-mismatch";
        case DirectStatus::NonFiniteInput:     return "RED:non-finite-input";
        case DirectStatus::UnsupportedFormat:  return "NODATA:unsupported-format";
        case DirectStatus::UnsupportedFeature: return "NODATA:unsupported-feature";
        case DirectStatus::TooManyQueries:     return "NODATA:too-many-queries";
        case DirectStatus::FallbackRequired:   return "NODATA:fallback-required";
        case DirectStatus::FallbackFailed:     return "RED:fallback-failed";
        case DirectStatus::UnsupportedVersion: return "NODATA:unsupported-version";
        case DirectStatus::TruncatedWire:      return "RED:truncated-wire";
        case DirectStatus::BadMagic:           return "RED:bad-magic";
        case DirectStatus::MalformedHeader:    return "RED:malformed-header";
        case DirectStatus::ChecksumMismatch:   return "RED:checksum-mismatch";
        case DirectStatus::DigestMismatch:     return "RED:digest-mismatch";
        case DirectStatus::MalformedPayload:   return "RED:malformed-payload";
        case DirectStatus::NonCanonical:       return "RED:non-canonical";
        case DirectStatus::GuardViolation:     return "RED:guard-violation";
        case DirectStatus::TrailingBytes:      return "RED:trailing-bytes";
        case DirectStatus::DecodeRange:        return "RED:decode-range";
        case DirectStatus::DecodeOverflow:     return "RED:decode-overflow";
        case DirectStatus::NormalizationError: return "RED:normalization-error";
        case DirectStatus::NonFiniteOutput:    return "RED:non-finite-output";
        case DirectStatus::InternalError:      return "RED:internal-error";
    }
    return "RED:unknown-status";
}

const char * direct_format_name(DirectFormat format) noexcept {
    switch (format) {
        case DirectFormat::Kvmp: return "KVMP";
        case DirectFormat::Kvre: return "KVRE";
    }
    return "UNKNOWN";
}

const char * direct_execution_class() noexcept {
    return "CLASSICAL_CPU_NO_QUANTUM";
}

const char * direct_claim_notice() noexcept {
    return "synthetic-fixtures-only; no model-quality claim; no quantum/GPU claim";
}

uint64_t direct_fnv1a64(const uint8_t * data, size_t len) noexcept {
    return fnv_update(kFnvOffset, data, len);
}

void direct_sha256(const uint8_t * data, size_t len, uint8_t out[32]) noexcept {
    sha256_bytes(data, len, out);
}

std::string direct_sha256_hex(const void * data, size_t len) {
    uint8_t digest[32];
    sha256_bytes(static_cast<const uint8_t *>(data), len, digest);
    return hex_bytes(digest, sizeof(digest));
}

// ===========================================================================
// Query plan
// ===========================================================================

DirectStatus plan_query(const float * query, uint32_t dim, uint32_t block_size,
                        bool rotate, QueryPlan & out) {
    out = QueryPlan{};
    if (query == nullptr || dim == 0) {
        out.status = DirectStatus::EmptyInput;
        return out.status;
    }
    if (static_cast<uint64_t>(dim) > kMaxElements) {
        out.status = DirectStatus::GuardViolation;
        return out.status;
    }
    for (uint32_t i = 0; i < dim; ++i) {
        if (!std::isfinite(query[i])) {
            out.status = DirectStatus::NonFiniteInput;
            return out.status;
        }
    }
    if (block_size == 0) {
        out.status = DirectStatus::InvalidArgument;
        return out.status;
    }
    if (rotate && (block_size < 2 || !is_pow2(block_size))) {
        out.status = DirectStatus::UnsupportedFeature;
        return out.status;
    }
    out.query.assign(query, query + dim);
    out.dim = dim;
    out.block_size = block_size;
    out.blocks = (dim + block_size - 1u) / block_size;
    out.is_rotated = rotate;
    if (rotate) {
        out.rotated.assign(static_cast<size_t>(out.blocks) * block_size, 0.0f);
        for (uint32_t b = 0; b < out.blocks; ++b) {
            const uint32_t base = b * block_size;
            const uint32_t cnt = std::min(block_size, dim - base);
            std::vector<double> tmp(block_size, 0.0);
            for (uint32_t j = 0; j < cnt; ++j) tmp[j] = static_cast<double>(query[base + j]);
            fwht_double(tmp.data(), block_size);
            for (uint32_t j = 0; j < block_size; ++j) {
                out.rotated[static_cast<size_t>(base) + j] = static_cast<float>(tmp[j]);
            }
        }
    }
    out.status = DirectStatus::Ok;
    return out.status;
}

// ===========================================================================
// KVMP read-only parser
// ===========================================================================
//
// Mirrors the validation of kvmp::kv_mp_decode (header, geometry, limits,
// metadata RLE, scales, payload walk, code ranges, zero padding, checksum and
// SHA-256) but keeps factor/code views instead of an f32 output matrix.

DirectStatus parse_kvmp(const uint8_t * wire, size_t wire_len,
                        const ParseOptions & options, KvmpView & out,
                        std::string * reason) {
    out = KvmpView{};
    if (wire == nullptr) return fail_with(DirectStatus::InvalidArgument, reason);
    if (wire_len < kvmp::kKvMpHeaderBytes + kvmp::kKvMpShaBytes) {
        return fail_with(DirectStatus::TruncatedWire, reason);
    }
    const uint64_t max_wire = std::min<uint64_t>(options.max_wire_bytes,
                                                 kvmp::kKvMpHardMaxWireBytes);
    if (static_cast<uint64_t>(wire_len) > max_wire) {
        return fail_with(DirectStatus::GuardViolation, reason);
    }

    const uint8_t * hdr = wire;
    static const uint8_t kMagic[4] = { 'K', 'V', 'M', 'P' };
    if (std::memcmp(hdr, kMagic, 4) != 0) return fail_with(DirectStatus::BadMagic, reason);
    const uint16_t wire_version = rd_u16(hdr + 4);
    if (wire_version != kvmp::kKvMpWireVersion &&
        wire_version != kvmp::kKvMpWireVersionExtended) {
        return fail_with(DirectStatus::UnsupportedVersion, reason);
    }
    const bool v2 = wire_version >= kvmp::kKvMpWireVersionExtended;
    constexpr uint8_t kFlagRotated = 1u << 0;
    constexpr uint8_t kFlagRaw = 1u << 1;
    constexpr uint8_t kFlagRice = 1u << 2;
    constexpr uint8_t kFlagTileBound = 1u << 3;
    constexpr uint8_t kFlagPackedWidths = 1u << 4;
    constexpr uint8_t kFlagScaleElision = 1u << 5;
    constexpr uint8_t kKnownFlags = kFlagRotated | kFlagRaw | kFlagRice | kFlagTileBound;
    constexpr uint8_t kKnownFlagsV2 = kKnownFlags | kFlagPackedWidths | kFlagScaleElision;
    const uint8_t flags = hdr[6];
    if ((flags & static_cast<uint8_t>(~(v2 ? kKnownFlagsV2 : kKnownFlags))) != 0) {
        return fail_with(DirectStatus::MalformedHeader, reason);
    }
    if (hdr[7] != 0) return fail_with(DirectStatus::MalformedHeader, reason);
    const uint16_t tile_size = rd_u16(hdr + 8);
    if (rd_u16(hdr + 10) != kvmp::kKvMpHeaderBytes) {
        return fail_with(DirectStatus::MalformedHeader, reason);
    }
    const uint32_t rows = rd_u32(hdr + 12);
    const uint32_t row_width = rd_u32(hdr + 16);
    const uint32_t tiles_per_row = rd_u32(hdr + 20);
    const uint64_t elements = rd_u64(hdr + 24);
    const uint64_t payload_bytes = rd_u64(hdr + 32);
    const uint64_t meta_bytes = rd_u64(hdr + 40);
    const uint64_t stored_checksum = rd_u64(hdr + 48);
    const uint32_t tiles32 = rd_u32(hdr + 56);
    if (rd_u32(hdr + 60) != 0) return fail_with(DirectStatus::MalformedHeader, reason);

    if (elements == 0) return fail_with(DirectStatus::MalformedHeader, reason);
    if (elements > options.max_elements || elements > kvmp::kKvMpHardMaxElements) {
        return fail_with(DirectStatus::GuardViolation, reason);
    }
    if (rows == 0 || row_width == 0) return fail_with(DirectStatus::ShapeMismatch, reason);
    if (static_cast<uint64_t>(rows) * static_cast<uint64_t>(row_width) != elements) {
        return fail_with(DirectStatus::ShapeMismatch, reason);
    }
    const uint64_t body = static_cast<uint64_t>(kvmp::kKvMpHeaderBytes) + meta_bytes + payload_bytes;
    if (body > kvmp::kKvMpHardMaxWireBytes) return fail_with(DirectStatus::GuardViolation, reason);
    const uint64_t need = body + kvmp::kKvMpShaBytes;
    if (static_cast<uint64_t>(wire_len) < need) return fail_with(DirectStatus::TruncatedWire, reason);
    if (static_cast<uint64_t>(wire_len) > need) return fail_with(DirectStatus::TrailingBytes, reason);

    const uint8_t * meta = wire + kvmp::kKvMpHeaderBytes;
    const uint8_t * payload = meta + meta_bytes;

    if (options.verify_checksum) {
        uint64_t h = fnv_update(kFnvOffset, hdr, 48);
        h = fnv_update(h, hdr + 56, 8);
        h = fnv_update(h, meta, static_cast<size_t>(meta_bytes));
        h = fnv_update(h, payload, static_cast<size_t>(payload_bytes));
        if (h != stored_checksum) return fail_with(DirectStatus::ChecksumMismatch, reason);
    }
    if (options.verify_digest) {
        uint8_t digest[32];
        sha256_bytes(wire, static_cast<size_t>(need) - kvmp::kKvMpShaBytes, digest);
        if (std::memcmp(digest, wire + need - kvmp::kKvMpShaBytes, 32) != 0) {
            return fail_with(DirectStatus::DigestMismatch, reason);
        }
    }

    out.wire = wire;
    out.wire_len = wire_len;
    out.rotated = (flags & kFlagRotated) != 0;
    out.rice_used = (flags & kFlagRice) != 0;
    out.tile_bound_flag = (flags & kFlagTileBound) != 0;
    out.tile_size = tile_size;
    out.rows = rows;
    out.row_width = row_width;
    out.tiles_per_row = tiles_per_row;
    out.elements = elements;
    out.meta_bytes = meta_bytes;
    out.payload_bytes = payload_bytes;

    if ((flags & kFlagRaw) != 0) {
        // The exact raw lane is a v1 construct; a v2 raw lane is non-canonical.
        if (v2) return fail_with(DirectStatus::NonCanonical, reason);
        if ((flags & static_cast<uint8_t>(~kFlagRaw)) != 0) {
            return fail_with(DirectStatus::NonCanonical, reason);
        }
        if (tiles_per_row != 0 || tiles32 != 0 || meta_bytes != 0) {
            return fail_with(DirectStatus::NonCanonical, reason);
        }
        if (payload_bytes != elements * 4ull) {
            return fail_with(DirectStatus::MalformedHeader, reason);
        }
        for (uint64_t i = 0; i < elements; ++i) {
            const float f = rd_f32(payload + 4 * i);
            if (!std::isfinite(f)) return fail_with(DirectStatus::DecodeRange, reason);
        }
        out.raw_lane = true;
        return DirectStatus::Ok;
    }

    if (!is_pow2(tile_size) || tile_size < kvmp::kKvMpMinTileSize ||
        tile_size > kvmp::kKvMpMaxTileSize) {
        return fail_with(DirectStatus::MalformedHeader, reason);
    }
    const uint64_t tpr_expect =
        (static_cast<uint64_t>(row_width) + tile_size - 1) / tile_size;
    if (tiles_per_row != tpr_expect) return fail_with(DirectStatus::MalformedHeader, reason);
    if (rows > kvmp::kKvMpHardMaxTiles / tpr_expect) {
        return fail_with(DirectStatus::GuardViolation, reason);
    }
    const uint64_t tiles = static_cast<uint64_t>(rows) * tpr_expect;
    if (tiles != tiles32) return fail_with(DirectStatus::MalformedHeader, reason);
    if (tiles > kvmp::kKvMpHardMaxTiles) return fail_with(DirectStatus::GuardViolation, reason);
    const bool packed_widths = v2 && (flags & kFlagPackedWidths) != 0;
    const bool scale_elision = v2 && (flags & kFlagScaleElision) != 0;
    if (meta_bytes < 4) return fail_with(DirectStatus::MalformedHeader, reason);
    const uint64_t widths_bytes = rd_u32(meta);
    if (widths_bytes > meta_bytes - 4ull) return fail_with(DirectStatus::MalformedHeader, reason);

    std::vector<uint8_t> level_of(static_cast<size_t>(tiles), 0);
    std::vector<uint8_t> rice_of(static_cast<size_t>(tiles), 0);
    const uint8_t * wb = meta + 4;
    constexpr uint8_t kMaxLevel = 9;
    if (!v2) {
        if (meta_bytes != 4ull + widths_bytes + 2ull * tiles) {
            return fail_with(DirectStatus::MalformedHeader, reason);
        }
        if (widths_bytes > 2ull * tiles) return fail_with(DirectStatus::MalformedHeader, reason);
        const uint64_t min_runs = (tiles + 254ull) / 255ull;
        if (widths_bytes < 2ull * min_runs) {
            return fail_with(DirectStatus::MalformedHeader, reason);
        }
        if (widths_bytes % 2ull != 0) return fail_with(DirectStatus::MalformedHeader, reason);
        uint64_t filled = 0;
        for (size_t p = 0; p < widths_bytes; p += 2) {
            const uint8_t code = wb[p];
            const uint8_t run = wb[p + 1];
            if (run == 0) return fail_with(DirectStatus::NonCanonical, reason);
            if ((code & 0xF0u) != 0) return fail_with(DirectStatus::NonCanonical, reason);
            const uint8_t level = code & 7u;
            const bool rice = (code & 8u) != 0;
            if (level >= kvmp::kKvMpWidthLevels) {
                return fail_with(DirectStatus::NonCanonical, reason);
            }
            if (level == 6 && rice) return fail_with(DirectStatus::NonCanonical, reason);
            if (filled + run > tiles) return fail_with(DirectStatus::MalformedHeader, reason);
            for (uint8_t i = 0; i < run; ++i) {
                level_of[static_cast<size_t>(filled)] = level;
                rice_of[static_cast<size_t>(filled)] = rice ? 1u : 0u;
                ++filled;
            }
        }
        if (filled != tiles) return fail_with(DirectStatus::MalformedHeader, reason);
    } else if (!packed_widths) {
        if (widths_bytes % 2ull != 0) return fail_with(DirectStatus::MalformedHeader, reason);
        const uint64_t min_runs = (tiles + 254ull) / 255ull;
        if (widths_bytes < 2ull * min_runs) {
            return fail_with(DirectStatus::MalformedHeader, reason);
        }
        uint64_t filled = 0;
        uint8_t prev_code = 0xFFu;
        uint8_t prev_run = 0;
        for (size_t p = 0; p < widths_bytes; p += 2) {
            const uint8_t code = wb[p];
            const uint8_t run = wb[p + 1];
            if (run == 0) return fail_with(DirectStatus::NonCanonical, reason);
            if ((code & 0xE0u) != 0) return fail_with(DirectStatus::NonCanonical, reason);
            const uint8_t level = code & 0x0Fu;
            const bool rice = (code & 0x10u) != 0;
            if (level > kMaxLevel) return fail_with(DirectStatus::NonCanonical, reason);
            if (level == 6 && rice) return fail_with(DirectStatus::NonCanonical, reason);
            if (code == prev_code && prev_run != 255) {
                return fail_with(DirectStatus::NonCanonical, reason);
            }
            if (filled + run > tiles) return fail_with(DirectStatus::MalformedHeader, reason);
            for (uint8_t i = 0; i < run; ++i) {
                level_of[static_cast<size_t>(filled)] = level;
                rice_of[static_cast<size_t>(filled)] = rice ? 1u : 0u;
                ++filled;
            }
            prev_code = code;
            prev_run = run;
        }
        if (filled != tiles) return fail_with(DirectStatus::MalformedHeader, reason);
    } else {
        const uint64_t expect = (static_cast<uint64_t>(tiles) * 5ull + 7ull) / 8ull;
        if (widths_bytes != expect) return fail_with(DirectStatus::MalformedHeader, reason);
        uint64_t bitpos = 0;
        for (uint64_t t = 0; t < tiles; ++t) {
            uint32_t code = 0;
            for (uint32_t b = 0; b < 5; ++b, ++bitpos) {
                code |= static_cast<uint32_t>((wb[bitpos >> 3] >> (bitpos & 7u)) & 1u) << b;
            }
            const uint8_t level = code & 0x0Fu;
            const bool rice = (code & 0x10u) != 0;
            if (level > kMaxLevel) return fail_with(DirectStatus::NonCanonical, reason);
            if (level == 6 && rice) return fail_with(DirectStatus::NonCanonical, reason);
            level_of[t] = level;
            rice_of[t] = rice ? 1u : 0u;
        }
        for (; bitpos < widths_bytes * 8ull; ++bitpos) {
            if (((wb[bitpos >> 3] >> (bitpos & 7u)) & 1u) != 0) {
                return fail_with(DirectStatus::NonCanonical, reason);
            }
        }
        // The encoder only picks the packed form when strictly smaller than
        // the canonical RLE form of the same codes.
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
        if (!(widths_bytes < rle_len)) return fail_with(DirectStatus::NonCanonical, reason);
    }

    uint64_t raw_count = 0;
    for (uint64_t t = 0; t < tiles; ++t) raw_count += level_of[static_cast<size_t>(t)] == 6 ? 1u : 0u;
    const uint64_t scale_entries = scale_elision ? tiles - raw_count : tiles;
    if (meta_bytes != 4ull + widths_bytes + 2ull * scale_entries) {
        return fail_with(DirectStatus::MalformedHeader, reason);
    }

    const uint8_t * scales = meta + 4 + widths_bytes;
    std::vector<uint16_t> scale_bits(static_cast<size_t>(tiles), 0);
    uint64_t scale_index = 0;
    for (uint64_t t = 0; t < tiles; ++t) {
        uint16_t s = 0;
        if (!(scale_elision && level_of[static_cast<size_t>(t)] == 6)) {
            s = rd_u16(scales + 2 * scale_index);
            ++scale_index;
        }
        if ((s & 0x8000u) != 0) return fail_with(DirectStatus::NonCanonical, reason);
        if (((s >> 10) & 0x1Fu) == 31u) return fail_with(DirectStatus::MalformedPayload, reason);
        if (level_of[static_cast<size_t>(t)] == 6 && s != 0) {
            return fail_with(DirectStatus::NonCanonical, reason);
        }
        scale_bits[static_cast<size_t>(t)] = s;
    }

    static const uint8_t kBitsByLevel[10] = { 2, 3, 4, 5, 6, 8, 32, 10, 12, 16 };
    out.tile.resize(static_cast<size_t>(tiles));
    size_t off = 0;
    for (uint64_t t = 0; t < tiles; ++t) {
        const uint64_t row = t / tpr_expect;
        const uint32_t ti = static_cast<uint32_t>(t % tpr_expect);
        const uint32_t col = ti * tile_size;
        const uint32_t count = std::min<uint32_t>(tile_size, row_width - col);
        const uint32_t base = static_cast<uint32_t>(row * row_width + col);
        KvmpTileView & tv = out.tile[static_cast<size_t>(t)];
        tv.base = base;
        tv.count = count;
        tv.level = level_of[static_cast<size_t>(t)];
        tv.rice = rice_of[static_cast<size_t>(t)] != 0;
        tv.rotated = (count == tile_size) && out.rotated;
        tv.scale = f16_to_float(scale_bits[static_cast<size_t>(t)]);
        tv.payload_offset = off;

        if (tv.level == 6) {
            tv.raw = true;
            tv.bits = 32;
            if (payload_bytes < off || payload_bytes - off < static_cast<uint64_t>(count) * 4ull) {
                return fail_with(DirectStatus::TruncatedWire, reason);
            }
            for (uint32_t i = 0; i < count; ++i) {
                const float f = rd_f32(payload + off + 4ull * i);
                if (!std::isfinite(f)) return fail_with(DirectStatus::DecodeRange, reason);
            }
            tv.payload_bytes = count * 4u;
            off += static_cast<size_t>(count) * 4u;
            ++out.raw_tiles;
            continue;
        }

        const uint8_t bits = kBitsByLevel[tv.level];
        tv.bits = bits;
        const int32_t qmax = (static_cast<int32_t>(1) << (bits - 1)) - 1;
        const float scale = tv.scale;
        if (!(scale >= 0.0f) || !std::isfinite(scale)) {
            return fail_with(DirectStatus::MalformedPayload, reason);
        }
        tv.codes.resize(count);
        if (!tv.rice) {
            const size_t need_b = (static_cast<size_t>(count) * bits + 7u) / 8u;
            if (payload_bytes < off || payload_bytes - off < need_b) {
                return fail_with(DirectStatus::TruncatedWire, reason);
            }
            BitReader br(payload + off, need_b);
            for (uint32_t i = 0; i < count; ++i) {
                const uint32_t u = br.read_lsb(bits);
                if (!br.ok) return fail_with(DirectStatus::TruncatedWire, reason);
                const int32_t c = sign_extend(u, bits);
                if (c < -qmax || c > qmax) return fail_with(DirectStatus::DecodeRange, reason);
                tv.codes[i] = c;
            }
            size_t consumed = 0;
            if (!br.finish_zero_pad(consumed) || consumed != need_b) {
                return fail_with(DirectStatus::NonCanonical, reason);
            }
            tv.payload_bytes = static_cast<uint32_t>(need_b);
            off += need_b;
        } else {
            if (payload_bytes < off || payload_bytes - off < 1) {
                return fail_with(DirectStatus::TruncatedWire, reason);
            }
            const uint8_t k = payload[off++];
            if (k > bits) return fail_with(DirectStatus::NonCanonical, reason);
            BitReader br(payload + off, static_cast<size_t>(payload_bytes - off));
            const uint32_t max_q = 1u << bits;
            for (uint32_t i = 0; i < count; ++i) {
                uint32_t q = 0;
                for (;;) {
                    const uint32_t b = br.read_lsb(1);
                    if (!br.ok) return fail_with(DirectStatus::TruncatedWire, reason);
                    if (b == 0) break;
                    if (++q > max_q) return fail_with(DirectStatus::GuardViolation, reason);
                }
                uint32_t rem = 0;
                if (k > 0) {
                    rem = br.read_lsb(k);
                    if (!br.ok) return fail_with(DirectStatus::TruncatedWire, reason);
                }
                const uint32_t zz = (q << k) | rem;
                const int32_t c = (zz & 1u) != 0
                        ? -static_cast<int32_t>((zz + 1u) >> 1)
                        : static_cast<int32_t>(zz >> 1);
                if (c < -qmax || c > qmax) return fail_with(DirectStatus::DecodeRange, reason);
                tv.codes[i] = c;
            }
            size_t consumed = 0;
            if (!br.finish_zero_pad(consumed)) {
                return fail_with(DirectStatus::NonCanonical, reason);
            }
            tv.payload_bytes = static_cast<uint32_t>(1u + consumed);
            off += consumed;
            ++out.rice_tiles;
        }
        if (scale == 0.0f) {
            for (uint32_t i = 0; i < count; ++i) {
                if (tv.codes[i] != 0) return fail_with(DirectStatus::MalformedPayload, reason);
            }
        }
    }
    if (off != payload_bytes) return fail_with(DirectStatus::TrailingBytes, reason);
    out.tiles = tiles;
    return DirectStatus::Ok;
}

DirectStatus kvmp_receipt(const KvmpView & view, WireReceipt & out) {
    out = WireReceipt{};
    if (view.wire == nullptr || view.wire_len == 0) return DirectStatus::InvalidArgument;
    out.format = DirectFormat::Kvmp;
    out.wire_bytes = view.wire_len;
    out.elements = view.elements;
    out.rows = view.rows;
    out.cols = view.row_width;
    out.blocks = static_cast<uint32_t>(std::min<uint64_t>(view.tiles, 0xFFFFFFFFull));
    out.raw_tiles_or_rows = view.raw_tiles;
    out.outlier_blocks = 0;
    out.rotated = view.rotated;
    out.raw_lane = view.raw_lane;
    out.wire_sha256 = direct_sha256_hex(view.wire, view.wire_len);
    char buf[512];
    std::snprintf(buf, sizeof(buf),
                  "kvdirect-parse fmt=KVMP rows=%u cols=%u elements=%llu tiles=%llu "
                  "meta=%llu payload=%llu raw_lane=%d rotated=%d rice_tiles=%u raw_tiles=%u sha=%s",
                  view.rows, view.row_width,
                  static_cast<unsigned long long>(view.elements),
                  static_cast<unsigned long long>(view.tiles),
                  static_cast<unsigned long long>(view.meta_bytes),
                  static_cast<unsigned long long>(view.payload_bytes),
                  view.raw_lane ? 1 : 0, view.rotated ? 1 : 0,
                  view.rice_tiles, view.raw_tiles, out.wire_sha256.c_str());
    out.canonical = buf;
    out.receipt_sha256 = direct_sha256_hex(out.canonical.data(), out.canonical.size());
    return DirectStatus::Ok;
}

// ===========================================================================
// KVRE read-only parser
// ===========================================================================
//
// Mirrors kvrotent::kv_rot_decode validation (header, limits, checksum,
// SHA-256, row tags, adaptive maps, scales, outliers, entropy streams, code
// ranges, zero padding and trailing data) while keeping codes and block
// metadata as views.

namespace {

bool kvre_rle_decode(const uint8_t * p, size_t len, size_t & pos, size_t n_codes,
                     std::vector<uint8_t> & codes) {
    uint32_t run_count = 0;
    if (!get_varint(p, len, pos, run_count)) return false;
    if (run_count == 0u || run_count > n_codes) return false;
    codes.clear();
    codes.reserve(n_codes);
    uint64_t total = 0;
    int prev_sym = -1;
    for (uint32_t r = 0; r < run_count; ++r) {
        if (pos >= len) return false;
        const uint8_t sym = p[pos++];
        if (static_cast<int>(sym) == prev_sym) return false;
        uint32_t run_len = 0;
        if (!get_varint(p, len, pos, run_len)) return false;
        if (run_len == 0u) return false;
        if (total + run_len > n_codes) return false;
        codes.insert(codes.end(), run_len, sym);
        total += run_len;
        prev_sym = static_cast<int>(sym);
    }
    return total == n_codes && codes.size() == n_codes;
}

bool kvre_huffman_decode(const uint8_t * p, size_t len, size_t & pos, size_t n_codes,
                         std::vector<uint8_t> & codes) {
    if (pos + 2 > len) return false;
    const uint16_t nsym = rd_u16(p + pos);
    pos += 2;
    if (nsym == 0u || nsym > 256u) return false;
    if (pos + static_cast<size_t>(nsym) * 2u > len) return false;
    uint8_t syms[256];
    uint8_t lens[256];
    uint32_t counts[25] = {};
    for (uint16_t i = 0; i < nsym; ++i) {
        const uint8_t s = p[pos++];
        const uint8_t l = p[pos++];
        if (i > 0 && s <= syms[i - 1]) return false;
        if (l > 24u) return false;
        syms[i] = s;
        lens[i] = l;
        ++counts[l];
    }
    codes.clear();
    if (nsym == 1u) {
        if (lens[0] != 0u) return false;
        if (counts[0] != 1u) return false;
        codes.assign(n_codes, syms[0]);
        return true;
    }
    if (counts[0] != 0u) return false;
    uint64_t kraft = 0;
    for (int l = 1; l <= 24; ++l) {
        if (counts[l] == 0u) continue;
        if (counts[l] > (1u << l)) return false;
        kraft += static_cast<uint64_t>(counts[l]) << (24 - l);
    }
    if (kraft != (1ull << 24)) return false;

    struct SymLen { uint8_t len; uint8_t sym; };
    std::vector<SymLen> ord;
    ord.reserve(nsym);
    for (uint16_t i = 0; i < nsym; ++i) ord.push_back({lens[i], syms[i]});
    std::sort(ord.begin(), ord.end(), [](const SymLen & a, const SymLen & b) {
        if (a.len != b.len) return a.len < b.len;
        return a.sym < b.sym;
    });
    uint32_t firstcode[25] = {};
    uint32_t firstsym[25] = {};
    uint32_t code = 0;
    uint32_t idx = 0;
    for (int l = 1; l <= 24; ++l) {
        code <<= 1;
        firstcode[l] = code;
        firstsym[l] = idx;
        code += counts[l];
        idx += counts[l];
    }

    codes.reserve(n_codes);
    size_t bitpos = 0;
    const size_t avail_bytes = len - pos;
    for (size_t n = 0; n < n_codes; ++n) {
        uint32_t val = 0;
        bool found = false;
        for (int l = 1; l <= 24; ++l) {
            if (bitpos >= avail_bytes * 8u) return false;
            const uint32_t bit = (p[pos + (bitpos >> 3)] >> (bitpos & 7u)) & 1u;
            ++bitpos;
            val = (val << 1) | bit;
            if (counts[l] != 0u && val >= firstcode[l] &&
                (val - firstcode[l]) < counts[l]) {
                const uint32_t index = firstsym[l] + (val - firstcode[l]);
                if (index >= ord.size()) return false;
                codes.push_back(ord[index].sym);
                found = true;
                break;
            }
        }
        if (!found) return false;
    }
    const size_t used = (bitpos + 7u) / 8u;
    if (used > avail_bytes) return false;
    for (size_t bit = bitpos; bit < used * 8u; ++bit) {
        if (((p[pos + (bit >> 3)] >> (bit & 7u)) & 1u) != 0u) return false;
    }
    pos += used;
    return codes.size() == n_codes;
}

bool kvre_parse_entropy_row(const uint8_t * p, size_t len, size_t & pos, size_t n_codes,
                            std::vector<uint8_t> & codes, bool & is_rle, bool & is_huffman) {
    if (pos >= len) return false;
    const uint8_t method = p[pos++];
    if (method == 0u) {
        is_rle = true;
        return kvre_rle_decode(p, len, pos, n_codes, codes);
    }
    if (method == 1u) {
        is_huffman = true;
        return kvre_huffman_decode(p, len, pos, n_codes, codes);
    }
    return false;
}

// Total padded code values retained across all rows are capped here: the
// shipped decoder streams one row at a time, this adapter keeps row views.
constexpr uint64_t kMaxCodedValues = 4ull * kMaxElements;

} // namespace

DirectStatus parse_kvre(const uint8_t * wire, size_t wire_len,
                        const ParseOptions & options, KvreView & out,
                        std::string * reason) {
    out = KvreView{};
    if (wire == nullptr) return fail_with(DirectStatus::InvalidArgument, reason);
    if (wire_len < kvrotent::kKvRotHeaderBytes + kvrotent::kKvRotTrailerBytes) {
        return fail_with(DirectStatus::TruncatedWire, reason);
    }
    static const uint8_t kMagic[4] = { 'K', 'V', 'R', 'E' };
    if (std::memcmp(wire, kMagic, 4) != 0) return fail_with(DirectStatus::BadMagic, reason);
    if (rd_u16(wire + 4) != kvrotent::kKvRotWireVersion) {
        return fail_with(DirectStatus::UnsupportedVersion, reason);
    }
    const uint8_t flags = wire[6];
    const uint8_t bits_field = wire[7];
    constexpr uint8_t kFlagRotate = 1u << 0;
    constexpr uint8_t kFlagAsymmetric = 1u << 1;
    constexpr uint8_t kFlagAdaptive = 1u << 2;
    constexpr uint8_t kFlagLosslessRaw = 1u << 3;
    constexpr uint8_t kFlagEntropy = 1u << 4;
    constexpr uint8_t kFlagOutlier = 1u << 5;
    constexpr uint8_t kFlagScaleLog8 = 1u << 6;
    constexpr uint8_t kFlagRowRaw = 1u << 7;
    constexpr uint8_t kKnownFlags = kFlagRotate | kFlagAsymmetric | kFlagAdaptive |
                                    kFlagLosslessRaw | kFlagEntropy | kFlagOutlier |
                                    kFlagScaleLog8 | kFlagRowRaw;
    if ((flags & static_cast<uint8_t>(~kKnownFlags)) != 0) {
        return fail_with(DirectStatus::MalformedHeader, reason);
    }
    const uint16_t bs = rd_u16(wire + 8);
    const uint16_t width = rd_u16(wire + 10);
    const uint32_t rows = rd_u32(wire + 12);
    const uint32_t total_blocks_hdr = rd_u32(wire + 16);
    const uint32_t payload_bytes = rd_u32(wire + 20);
    if (bs < 1u || bs > kvrotent::kKvRotMaxBlockSize) {
        return fail_with(DirectStatus::MalformedHeader, reason);
    }
    if ((flags & kFlagRotate) != 0 && (bs < 2u || !is_pow2(bs))) {
        return fail_with(DirectStatus::MalformedHeader, reason);
    }
    if (width == 0u) return fail_with(DirectStatus::MalformedHeader, reason);
    if (rows == 0u || rows > kvrotent::kKvRotMaxRows) {
        return fail_with(DirectStatus::MalformedHeader, reason);
    }
    if (width > kvrotent::kKvRotMaxWidth) {
        return fail_with(DirectStatus::GuardViolation, reason);
    }
    const bool adaptive = (flags & kFlagAdaptive) != 0;
    uint8_t fixed_bits = 0;
    uint8_t min_bits = kvrotent::kKvRotMinBits;
    uint8_t max_bits = kvrotent::kKvRotMaxBits;
    if (adaptive) {
        min_bits = bits_field & 0x0Fu;
        max_bits = (bits_field >> 4) & 0x0Fu;
        if (min_bits < kvrotent::kKvRotMinBits || max_bits > kvrotent::kKvRotMaxBits ||
            min_bits > max_bits) {
            return fail_with(DirectStatus::MalformedHeader, reason);
        }
    } else {
        fixed_bits = bits_field & 0x0Fu;
        if ((bits_field >> 4) != 0u || fixed_bits < kvrotent::kKvRotMinBits ||
            fixed_bits > kvrotent::kKvRotMaxBits) {
            return fail_with(DirectStatus::MalformedHeader, reason);
        }
    }
    if ((flags & kFlagScaleLog8) != 0 && (flags & kFlagAsymmetric) != 0) {
        return fail_with(DirectStatus::MalformedHeader, reason);
    }
    const uint64_t bpr64 = (static_cast<uint64_t>(width) + bs - 1u) / bs;
    const uint64_t total_blocks64 = static_cast<uint64_t>(rows) * bpr64;
    if (bpr64 == 0u || bpr64 > 0xFFFFFFFFull || total_blocks64 > 0xFFFFFFFFull ||
        total_blocks64 != total_blocks_hdr) {
        return fail_with(DirectStatus::MalformedHeader, reason);
    }
    const uint64_t elements = static_cast<uint64_t>(rows) * static_cast<uint64_t>(width);
    if (elements > options.max_elements || elements > kvrotent::kKvRotHardMaxElements) {
        return fail_with(DirectStatus::GuardViolation, reason);
    }
    if (total_blocks64 * bs > kMaxCodedValues) {
        return fail_with(DirectStatus::GuardViolation, reason);
    }
    const uint64_t expected_len = static_cast<uint64_t>(kvrotent::kKvRotHeaderBytes) +
                                 payload_bytes + kvrotent::kKvRotTrailerBytes;
    if (static_cast<uint64_t>(wire_len) < expected_len) {
        return fail_with(DirectStatus::TruncatedWire, reason);
    }
    if (static_cast<uint64_t>(wire_len) > expected_len) {
        return fail_with(DirectStatus::TrailingBytes, reason);
    }
    if (static_cast<uint64_t>(wire_len) > options.max_wire_bytes ||
        static_cast<uint64_t>(wire_len) > kvrotent::kKvRotHardMaxWireBytes) {
        return fail_with(DirectStatus::GuardViolation, reason);
    }
    if (options.verify_checksum) {
        uint64_t h = fnv_update(kFnvOffset, wire, 24);
        h = fnv_update(h, wire + kvrotent::kKvRotHeaderBytes, payload_bytes);
        if (h != rd_u64(wire + 24)) return fail_with(DirectStatus::ChecksumMismatch, reason);
    }
    if (options.verify_digest) {
        uint8_t dig[32];
        sha256_bytes(wire, static_cast<size_t>(kvrotent::kKvRotHeaderBytes) + payload_bytes, dig);
        if (std::memcmp(dig, wire + kvrotent::kKvRotHeaderBytes + payload_bytes, 32) != 0) {
            return fail_with(DirectStatus::DigestMismatch, reason);
        }
    }

    out.wire = wire;
    out.wire_len = wire_len;
    out.rotate = (flags & kFlagRotate) != 0;
    out.asymmetric = (flags & kFlagAsymmetric) != 0;
    out.adaptive = adaptive;
    out.lossless_raw = (flags & kFlagLosslessRaw) != 0;
    out.entropy_allowed = (flags & kFlagEntropy) != 0;
    out.outlier_allowed = (flags & kFlagOutlier) != 0;
    out.scale_log8 = (flags & kFlagScaleLog8) != 0;
    out.row_raw_allowed = (flags & kFlagRowRaw) != 0;
    out.min_bits = min_bits;
    out.max_bits = max_bits;
    out.block_size = bs;
    out.width = width;
    out.rows = rows;
    out.blocks_per_row = static_cast<uint32_t>(bpr64);
    out.total_blocks = total_blocks_hdr;
    out.elements = elements;
    out.payload_bytes = payload_bytes;

    const uint8_t * payload = wire + kvrotent::kKvRotHeaderBytes;
    if (out.lossless_raw) {
        if (payload_bytes != elements * 4ull) {
            return fail_with(DirectStatus::MalformedPayload, reason);
        }
        for (uint64_t i = 0; i < elements; ++i) {
            const float f = rd_f32(payload + static_cast<size_t>(i) * 4u);
            if (!std::isfinite(f)) return fail_with(DirectStatus::MalformedPayload, reason);
        }
        return DirectStatus::Ok;
    }

    const uint32_t bpr = static_cast<uint32_t>(bpr64);
    out.row.resize(rows);
    size_t pos = 0;
    auto need = [&](size_t n) -> bool {
        return n <= payload_bytes && pos <= payload_bytes - n;
    };

    for (uint32_t r = 0; r < rows; ++r) {
        if (!need(1)) return fail_with(DirectStatus::MalformedPayload, reason);
        KvreRowView & row = out.row[r];
        row.tag = payload[pos++];
        constexpr uint8_t kRowRaw = 1u << 0;
        constexpr uint8_t kRowEntropy = 1u << 1;
        constexpr uint8_t kRowOutlier = 1u << 2;
        if ((row.tag & static_cast<uint8_t>(~(kRowRaw | kRowEntropy | kRowOutlier))) != 0u) {
            return fail_with(DirectStatus::NonCanonical, reason);
        }
        row.raw = (row.tag & kRowRaw) != 0u;
        row.entropy = (row.tag & kRowEntropy) != 0u;
        row.outlier = (row.tag & kRowOutlier) != 0u;
        row.meta_bytes = 1;
        if (row.raw) {
            if (row.entropy || row.outlier || !out.row_raw_allowed) {
                return fail_with(DirectStatus::MalformedPayload, reason);
            }
            if (!need(static_cast<size_t>(width) * 4u)) {
                return fail_with(DirectStatus::MalformedPayload, reason);
            }
            for (uint32_t j = 0; j < width; ++j) {
                const float f = rd_f32(payload + pos + static_cast<size_t>(j) * 4u);
                if (!std::isfinite(f)) {
                    return fail_with(DirectStatus::MalformedPayload, reason);
                }
            }
            row.raw_offset = pos;
            pos += static_cast<size_t>(width) * 4u;
            ++out.raw_rows;
            continue;
        }
        if (row.entropy && !out.entropy_allowed) {
            return fail_with(DirectStatus::MalformedPayload, reason);
        }
        if (row.outlier && !out.outlier_allowed) {
            return fail_with(DirectStatus::MalformedPayload, reason);
        }
        std::vector<int> bits(bpr, static_cast<int>(fixed_bits));
        if (adaptive) {
            const size_t map_bytes = (static_cast<size_t>(bpr) * 3u + 7u) / 8u;
            if (!need(map_bytes)) return fail_with(DirectStatus::MalformedPayload, reason);
            BitReader mr(payload + pos, map_bytes);
            for (uint32_t bi = 0; bi < bpr; ++bi) {
                const uint32_t v = mr.read_lsb(3);
                if (!mr.ok || v > 6u) return fail_with(DirectStatus::NonCanonical, reason);
                const int b = static_cast<int>(v + 2u);
                if (b < min_bits || b > max_bits) {
                    return fail_with(DirectStatus::NonCanonical, reason);
                }
                bits[bi] = b;
            }
            size_t consumed = 0;
            if (!mr.finish_zero_pad(consumed) || consumed != map_bytes) {
                return fail_with(DirectStatus::NonCanonical, reason);
            }
            pos += map_bytes;
            row.meta_bytes += map_bytes;
        }
        row.block.resize(bpr);
        if (out.scale_log8) {
            if (!need(4u + static_cast<size_t>(bpr))) {
                return fail_with(DirectStatus::MalformedPayload, reason);
            }
            const uint16_t min_h = rd_u16(payload + pos);
            const uint16_t span_h = rd_u16(payload + pos + 2);
            pos += 4;
            if ((min_h & 0x8000u) != 0u || (span_h & 0x8000u) != 0u ||
                (min_h & 0x7C00u) == 0x7C00u || (span_h & 0x7C00u) == 0x7C00u) {
                return fail_with(DirectStatus::MalformedPayload, reason);
            }
            const double min_val = f16_to_double(min_h);
            const double span_val = f16_to_double(span_h);
            if (!std::isfinite(min_val) || !std::isfinite(span_val) ||
                min_val < 0.0 || span_val < 0.0) {
                return fail_with(DirectStatus::MalformedPayload, reason);
            }
            for (uint32_t bi = 0; bi < bpr; ++bi) {
                const uint8_t q = payload[pos + bi];
                if ((span_val == 0.0 || min_val == 0.0) && q != 0u) {
                    return fail_with(DirectStatus::NonCanonical, reason);
                }
                double sc = 0.0;
                if (min_val > 0.0 && span_val > 0.0) {
                    sc = min_val * std::exp2(static_cast<double>(q) * span_val / 255.0);
                } else if (min_val > 0.0) {
                    sc = min_val;
                }
                if (!std::isfinite(sc) || sc < 0.0) {
                    return fail_with(DirectStatus::MalformedPayload, reason);
                }
                row.block[bi].bits = static_cast<uint8_t>(bits[bi]);
                row.block[bi].scale = sc;
                row.block[bi].offset = 0.0;
            }
            pos += bpr;
            row.meta_bytes += 4u + bpr;
        } else {
            const size_t nscales = static_cast<size_t>(bpr) * (out.asymmetric ? 2u : 1u);
            if (!need(nscales * 2u)) return fail_with(DirectStatus::MalformedPayload, reason);
            for (uint32_t bi = 0; bi < bpr; ++bi) {
                const uint16_t h = rd_u16(payload + pos + static_cast<size_t>(bi) * 2u);
                if ((h & 0x8000u) != 0u || (h & 0x7C00u) == 0x7C00u) {
                    return fail_with(DirectStatus::MalformedPayload, reason);
                }
                const double v = f16_to_double(h);
                if (!std::isfinite(v) || v < 0.0) {
                    return fail_with(DirectStatus::MalformedPayload, reason);
                }
                row.block[bi].bits = static_cast<uint8_t>(bits[bi]);
                row.block[bi].scale = v;
            }
            pos += static_cast<size_t>(bpr) * 2u;
            if (out.asymmetric) {
                for (uint32_t bi = 0; bi < bpr; ++bi) {
                    const uint16_t h = rd_u16(payload + pos + static_cast<size_t>(bi) * 2u);
                    if ((h & 0x7C00u) == 0x7C00u) {
                        return fail_with(DirectStatus::MalformedPayload, reason);
                    }
                    const double v = f16_to_double(h);
                    if (!std::isfinite(v)) {
                        return fail_with(DirectStatus::MalformedPayload, reason);
                    }
                    row.block[bi].offset = v;
                }
                pos += static_cast<size_t>(bpr) * 2u;
            }
            row.meta_bytes += nscales * 2u;
        }
        if (row.outlier) {
            const size_t flag_bytes = (static_cast<size_t>(bpr) + 7u) / 8u;
            if (!need(flag_bytes)) return fail_with(DirectStatus::MalformedPayload, reason);
            std::vector<uint8_t> flags(payload + pos, payload + pos + flag_bytes);
            const size_t extra_bits = flag_bytes * 8u - static_cast<size_t>(bpr);
            if (extra_bits > 0u) {
                const uint8_t mask = static_cast<uint8_t>(0xFFu << (8u - extra_bits));
                if ((flags.back() & mask) != 0u) {
                    return fail_with(DirectStatus::NonCanonical, reason);
                }
            }
            pos += flag_bytes;
            row.meta_bytes += flag_bytes;
            uint32_t row_outliers = 0;
            for (uint32_t bi = 0; bi < bpr; ++bi) {
                const bool set = ((flags[bi >> 3] >> (bi & 7u)) & 1u) != 0u;
                if (!set) continue;
                if (bs > 256u) return fail_with(DirectStatus::MalformedPayload, reason);
                if (!need(5)) return fail_with(DirectStatus::MalformedPayload, reason);
                const uint8_t idx = payload[pos++];
                if (idx >= bs) return fail_with(DirectStatus::MalformedPayload, reason);
                const float v = rd_f32(payload + pos);
                pos += 4;
                if (!std::isfinite(v)) return fail_with(DirectStatus::MalformedPayload, reason);
                row.block[bi].outlier_index = static_cast<int32_t>(idx);
                row.block[bi].outlier_value = v;
                ++row_outliers;
            }
            out.outlier_blocks += row_outliers;
            row.meta_bytes += static_cast<uint64_t>(row_outliers) * 5u;
        }

        const size_t n_codes = static_cast<size_t>(bpr) * bs;
        const size_t before = pos;
        if (row.entropy) {
            if (!kvre_parse_entropy_row(payload, payload_bytes, pos, n_codes, row.codes,
                                       row.rle, row.huffman)) {
                return fail_with(DirectStatus::MalformedPayload, reason);
            }
            row.code_bytes = pos - before;
            ++out.entropy_rows;
            if (row.rle) ++out.rle_rows;
            if (row.huffman) ++out.huffman_rows;
        } else {
            uint64_t total_bits = 0;
            for (uint32_t bi = 0; bi < bpr; ++bi) {
                total_bits += static_cast<uint64_t>(bs) * static_cast<uint64_t>(bits[bi]);
            }
            const size_t code_bytes = static_cast<size_t>((total_bits + 7ull) / 8ull);
            if (!need(code_bytes)) return fail_with(DirectStatus::MalformedPayload, reason);
            BitReader br(payload + pos, code_bytes);
            row.codes.reserve(n_codes);
            for (uint32_t bi = 0; bi < bpr; ++bi) {
                const int bcnt = bits[bi];
                const int qmax_sym = (1 << (bcnt - 1)) - 1;
                for (uint32_t j = 0; j < bs; ++j) {
                    const uint32_t c = br.read_lsb(bcnt);
                    if (!br.ok) return fail_with(DirectStatus::MalformedPayload, reason);
                    if (!out.asymmetric) {
                        if (static_cast<int>(c) > 2 * qmax_sym) {
                            return fail_with(DirectStatus::NonCanonical, reason);
                        }
                    }
                    row.codes.push_back(static_cast<uint8_t>(c));
                }
            }
            size_t consumed = 0;
            if (!br.finish_zero_pad(consumed) || consumed != code_bytes) {
                return fail_with(DirectStatus::NonCanonical, reason);
            }
            pos += code_bytes;
            row.code_bytes = code_bytes;
        }
        // Code range / scale-zero validation (mirrors the decoder's
        // reconstruction loop without materializing f32 values).
        for (uint32_t bi = 0; bi < bpr; ++bi) {
            const int bcnt = bits[bi];
            const int qmax_sym = (1 << (bcnt - 1)) - 1;
            const int qmax_asym = (1 << bcnt) - 1;
            const KvreBlockView & bv = row.block[bi];
            for (uint32_t j = 0; j < bs; ++j) {
                const uint8_t c = row.codes[static_cast<size_t>(bi) * bs + j];
                if (out.asymmetric) {
                    if (static_cast<int>(c) > qmax_asym) {
                        return fail_with(DirectStatus::NonCanonical, reason);
                    }
                    if (bv.scale == 0.0 && c != 0u) {
                        return fail_with(DirectStatus::NonCanonical, reason);
                    }
                } else {
                    if (static_cast<int>(c) > 2 * qmax_sym) {
                        return fail_with(DirectStatus::NonCanonical, reason);
                    }
                    const int q = static_cast<int>(c) - qmax_sym;
                    if (bv.scale == 0.0 && q != 0) {
                        return fail_with(DirectStatus::NonCanonical, reason);
                    }
                }
            }
        }
    }
    if (pos != payload_bytes) return fail_with(DirectStatus::TrailingBytes, reason);
    return DirectStatus::Ok;
}

DirectStatus kvre_receipt(const KvreView & view, WireReceipt & out) {
    out = WireReceipt{};
    if (view.wire == nullptr || view.wire_len == 0) return DirectStatus::InvalidArgument;
    out.format = DirectFormat::Kvre;
    out.wire_bytes = view.wire_len;
    out.elements = view.elements;
    out.rows = view.rows;
    out.cols = view.width;
    out.blocks = view.total_blocks;
    out.raw_tiles_or_rows = view.raw_rows;
    out.entropy_rows = view.entropy_rows;
    out.outlier_blocks = view.outlier_blocks;
    out.rotated = view.rotate;
    out.raw_lane = view.lossless_raw;
    out.wire_sha256 = direct_sha256_hex(view.wire, view.wire_len);
    char buf[512];
    std::snprintf(buf, sizeof(buf),
                  "kvdirect-parse fmt=KVRE rows=%u cols=%u elements=%llu blocks=%u "
                  "payload=%llu asym=%d adaptive=%d log8=%d entropy_rows=%u "
                  "outlier_blocks=%u raw_rows=%u lossless=%d rotated=%d sha=%s",
                  view.rows, view.width,
                  static_cast<unsigned long long>(view.elements),
                  view.total_blocks, static_cast<unsigned long long>(view.payload_bytes),
                  view.asymmetric ? 1 : 0, view.adaptive ? 1 : 0,
                  view.scale_log8 ? 1 : 0, view.entropy_rows, view.outlier_blocks,
                  view.raw_rows, view.lossless_raw ? 1 : 0, view.rotate ? 1 : 0,
                  out.wire_sha256.c_str());
    out.canonical = buf;
    out.receipt_sha256 = direct_sha256_hex(out.canonical.data(), out.canonical.size());
    return DirectStatus::Ok;
}

// ===========================================================================
// Scoring helpers
// ===========================================================================

namespace {

constexpr double kDblEps = std::numeric_limits<double>::epsilon();

// Worst-case per-code reconstruction error for a uniform quantizer whose
// fp16-rounded step is `scale` over [-qmax, qmax] (or [0, qmax] plus offset).
double block_eps(double scale, int qmax, double abs_offset) noexcept {
    return scale * (0.5 + static_cast<double>(qmax) / 1024.0) +
           abs_offset / 1024.0 + 1e-300;
}

void l1_l2(const float * q, uint32_t n, double & l1, double & l2) noexcept {
    l1 = 0.0;
    double s2 = 0.0;
    for (uint32_t i = 0; i < n; ++i) {
        const double v = static_cast<double>(q[i]);
        l1 += std::fabs(v);
        s2 += v * v;
    }
    l2 = std::sqrt(s2);
}

void add_block_bound(CodeDotBound & b, double eps, const float * q, uint32_t n) {
    double l1 = 0.0, l2 = 0.0;
    l1_l2(q, n, l1, l2);
    const double l2_scaled = std::sqrt(static_cast<double>(n)) * l2;
    b.l1_term += eps * l1;
    b.l2_term += eps * l2_scaled;
    b.quant_term += eps * std::min(l1, l2_scaled);
    b.eps_max = std::max(b.eps_max, eps);
    ++b.blocks;
}

void close_bound(CodeDotBound & b, double abs_sum, double dot) {
    b.fp_slack = 32.0 * kDblEps * (abs_sum + std::fabs(dot));
    b.abs_bound = b.quant_term + b.fp_slack;
    if (!b.available) {
        b.abs_bound = std::numeric_limits<double>::infinity();
    }
}

void mark_bound_unavailable(CodeDotBound & b, DirectStatus why) {
    if (b.available) {
        b.available = false;
        b.bound_status = why;
    }
}

const uint8_t * kvmp_payload(const KvmpView & view) noexcept {
    return view.wire + kvmp::kKvMpHeaderBytes + view.meta_bytes;
}

const uint8_t * kvre_payload(const KvreView & view) noexcept {
    return view.wire + kvrotent::kKvRotHeaderBytes;
}

} // namespace

void CodeDotBound::add(const CodeDotBound & other) {
    abs_bound += other.abs_bound;
    quant_term += other.quant_term;
    l1_term += other.l1_term;
    l2_term += other.l2_term;
    fp_slack += other.fp_slack;
    eps_max = std::max(eps_max, other.eps_max);
    blocks += other.blocks;
    blocks_exact += other.blocks_exact;
    available = available && other.available;
    if (!other.available && bound_status == DirectStatus::Ok) {
        bound_status = other.bound_status;
    }
}

// ---------------------------------------------------------------------------
// KVMP dot: one query against every tile row
// ---------------------------------------------------------------------------

DirectStatus kvmp_dot(const KvmpView & view, const QueryPlan & plan,
                      std::vector<double> & out, std::vector<CodeDotBound> * bounds,
                      CodeDotStats * stats) {
    out.clear();
    if (bounds != nullptr) bounds->clear();
    if (stats != nullptr) *stats = CodeDotStats{};
    if (view.wire == nullptr) return DirectStatus::InvalidArgument;
    if (plan.status != DirectStatus::Ok) return plan.status;
    if (plan.dim != view.row_width || plan.block_size != view.tile_size) {
        return DirectStatus::ShapeMismatch;
    }
    if (view.rotated && !plan.is_rotated) return DirectStatus::UnsupportedFeature;

    CodeDotStats st;
    out.assign(view.rows, 0.0);
    if (bounds != nullptr) bounds->assign(view.rows, CodeDotBound{});
    const uint8_t * payload = kvmp_payload(view);

    if (view.raw_lane) {
        for (uint32_t r = 0; r < view.rows; ++r) {
            const uint8_t * base = payload + static_cast<uint64_t>(r) * view.row_width * 4ull;
            double dot = 0.0;
            double abs_sum = 0.0;
            for (uint32_t i = 0; i < view.row_width; ++i) {
                const double term = static_cast<double>(plan.query[i]) *
                                    static_cast<double>(rd_f32(base + 4ull * i));
                dot += term;
                abs_sum += std::fabs(term);
            }
            out[r] = dot;
            if (bounds != nullptr) {
                CodeDotBound b;
                b.blocks_exact = 1;
                close_bound(b, abs_sum, dot);
                (*bounds)[r] = b;
            }
            st.unpack_ops += view.row_width;
            st.mul_add_ops += view.row_width;
            st.code_bytes += static_cast<uint64_t>(view.row_width) * 4ull;
        }
        st.blocks_exact += view.rows;
        st.blocks_direct += view.rows;
        if (stats != nullptr) *stats = st;
        return DirectStatus::Ok;
    }

    for (uint32_t r = 0; r < view.rows; ++r) {
        double dot = 0.0;
        double abs_sum = 0.0;
        CodeDotBound b;
        for (uint32_t ti = 0; ti < view.tiles_per_row; ++ti) {
            const KvmpTileView & tv = view.tile[static_cast<size_t>(r) * view.tiles_per_row + ti];
            const uint32_t col = ti * view.tile_size; // within-row column of this tile
            if (tv.raw) {
                const uint8_t * base = payload + tv.payload_offset;
                for (uint32_t i = 0; i < tv.count; ++i) {
                    const double term = static_cast<double>(plan.query[col + i]) *
                                        static_cast<double>(rd_f32(base + 4ull * i));
                    dot += term;
                    abs_sum += std::fabs(term);
                }
                ++b.blocks_exact;
                ++st.blocks_exact;
                st.unpack_ops += tv.count;
                st.mul_add_ops += tv.count;
                st.code_bytes += tv.payload_bytes;
                continue;
            }
            const int qmax = (1 << (tv.bits - 1)) - 1;
            const double eps = block_eps(static_cast<double>(tv.scale), qmax, 0.0);
            const float * q = tv.rotated ? plan.rotated.data() + static_cast<size_t>(ti) * view.tile_size
                                        : plan.query.data() + col;
            double code_dot = 0.0;
            for (uint32_t i = 0; i < tv.count; ++i) {
                code_dot += static_cast<double>(q[i]) * static_cast<double>(tv.codes[i]);
            }
            const double term = static_cast<double>(tv.scale) * code_dot;
            dot += term;
            abs_sum += std::fabs(term);
            add_block_bound(b, eps, q, tv.count);
            st.int_macs += tv.count;
            st.unpack_ops += tv.count;
            st.mul_add_ops += tv.count + 1;
            st.code_bytes += (static_cast<uint64_t>(tv.count) * tv.bits + 7ull) / 8ull;
            st.meta_bytes += 2;
            if (tv.rice) st.meta_bytes += 1;
        }
        close_bound(b, abs_sum, dot);
        out[r] = dot;
        if (bounds != nullptr) (*bounds)[r] = b;
    }
    st.blocks_direct += view.rows * view.tiles_per_row;
    if (stats != nullptr) *stats = st;
    return DirectStatus::Ok;
}

// ---------------------------------------------------------------------------
// KVRE dot: one query against every coded row
// ---------------------------------------------------------------------------

DirectStatus kvre_dot(const KvreView & view, const QueryPlan & plan,
                      std::vector<double> & out, std::vector<CodeDotBound> * bounds,
                      CodeDotStats * stats) {
    out.clear();
    if (bounds != nullptr) bounds->clear();
    if (stats != nullptr) *stats = CodeDotStats{};
    if (view.wire == nullptr) return DirectStatus::InvalidArgument;
    if (plan.status != DirectStatus::Ok) return plan.status;
    if (plan.dim != view.width || plan.block_size != view.block_size) {
        return DirectStatus::ShapeMismatch;
    }
    if (view.rotate && !plan.is_rotated) return DirectStatus::UnsupportedFeature;

    CodeDotStats st;
    out.assign(view.rows, 0.0);
    if (bounds != nullptr) bounds->assign(view.rows, CodeDotBound{});
    const uint8_t * payload = kvre_payload(view);
    const uint32_t bs = view.block_size;
    const uint32_t bpr = view.blocks_per_row;

    if (view.lossless_raw) {
        for (uint32_t r = 0; r < view.rows; ++r) {
            const uint8_t * base = payload + static_cast<uint64_t>(r) * view.width * 4ull;
            double dot = 0.0;
            double abs_sum = 0.0;
            for (uint32_t j = 0; j < view.width; ++j) {
                const double term = static_cast<double>(plan.query[j]) *
                                    static_cast<double>(rd_f32(base + 4ull * j));
                dot += term;
                abs_sum += std::fabs(term);
            }
            out[r] = dot;
            if (bounds != nullptr) {
                CodeDotBound b;
                b.blocks_exact = 1;
                close_bound(b, abs_sum, dot);
                (*bounds)[r] = b;
            }
            st.unpack_ops += view.width;
            st.mul_add_ops += view.width;
            st.code_bytes += static_cast<uint64_t>(view.width) * 4ull;
        }
        if (stats != nullptr) *stats = st;
        return DirectStatus::Ok;
    }

    for (uint32_t r = 0; r < view.rows; ++r) {
        const KvreRowView & row = view.row[r];
        double dot = 0.0;
        double abs_sum = 0.0;
        CodeDotBound b;
        if (row.raw) {
            const uint8_t * base = payload + row.raw_offset;
            for (uint32_t j = 0; j < view.width; ++j) {
                const double term = static_cast<double>(plan.query[j]) *
                                    static_cast<double>(rd_f32(base + 4ull * j));
                dot += term;
                abs_sum += std::fabs(term);
            }
            ++b.blocks_exact;
            st.unpack_ops += view.width;
            st.mul_add_ops += view.width;
            st.code_bytes += static_cast<uint64_t>(view.width) * 4ull;
            ++st.blocks_direct;
        } else {
            for (uint32_t bi = 0; bi < bpr; ++bi) {
                const KvreBlockView & bv = row.block[bi];
                const uint32_t base = bi * bs;
                const uint32_t cnt = base < view.width ? std::min(bs, view.width - base) : 0u;
                const uint32_t n_active = view.rotate ? bs : cnt;
                const float * q = view.rotate ? plan.rotated.data() + base
                                             : plan.query.data() + base;
                const uint8_t * codes = row.codes.data() + static_cast<size_t>(bi) * bs;
                double code_dot = 0.0;
                double qsum = 0.0;
                for (uint32_t j = 0; j < n_active; ++j) {
                    const double qv = static_cast<double>(q[j]);
                    code_dot += qv * static_cast<double>(codes[j]);
                    qsum += qv;
                }
                double contrib = 0.0;
                int qmax = 0;
                if (view.asymmetric) {
                    qmax = (1 << bv.bits) - 1;
                    contrib = bv.scale * code_dot + bv.offset * qsum;
                } else {
                    qmax = (1 << (bv.bits - 1)) - 1;
                    contrib = bv.scale * (code_dot - static_cast<double>(qmax) * qsum);
                }
                if (bv.outlier_index >= 0 &&
                    static_cast<uint32_t>(bv.outlier_index) < n_active) {
                    const uint32_t oi = static_cast<uint32_t>(bv.outlier_index);
                    const double base_coeff = view.asymmetric
                        ? bv.offset + static_cast<double>(codes[oi]) * bv.scale
                        : (static_cast<double>(codes[oi]) - static_cast<double>(qmax)) * bv.scale;
                    const double ov = static_cast<double>(bv.outlier_value);
                    contrib += static_cast<double>(q[oi]) * (ov - base_coeff);
                    b.quant_term += std::fabs(static_cast<double>(q[oi])) *
                                    std::fabs(ov) * 0x1p-24;
                }
                dot += contrib;
                abs_sum += std::fabs(contrib);
                if (view.scale_log8) {
                    mark_bound_unavailable(b, DirectStatus::UnsupportedFeature);
                } else {
                    add_block_bound(b, block_eps(bv.scale, qmax, view.asymmetric ? std::fabs(bv.offset) : 0.0),
                                    q, n_active);
                }
                st.int_macs += n_active;
                st.unpack_ops += n_active;
                st.mul_add_ops += n_active + 2;
                st.meta_bytes += 2;
                if (view.asymmetric) st.meta_bytes += 2;
                if (bv.outlier_index >= 0) st.meta_bytes += 5;
            }
            st.code_bytes += row.code_bytes;
        }
        close_bound(b, abs_sum, dot);
        out[r] = dot;
        if (bounds != nullptr) (*bounds)[r] = b;
    }
    st.blocks_direct += view.rows * bpr;
    if (stats != nullptr) *stats = st;
    return DirectStatus::Ok;
}

// ===========================================================================
// Value accumulation and reconstruction-norm bounds
// ===========================================================================

namespace {

struct ValueBoundInfo {
    bool available = true;
    double max_norm = 0.0;   // max_j (||Vhat_j||_2 + row error bound)
    double max_row_err = 0.0;
};

DirectStatus kvmp_value(const KvmpView & view, const QueryPlan & plan,
                        const double * weights, std::vector<double> & out,
                        CodeDotStats * stats) {
    out.clear();
    if (stats != nullptr) *stats = CodeDotStats{};
    if (view.wire == nullptr) return DirectStatus::InvalidArgument;
    if (plan.status != DirectStatus::Ok) return plan.status;
    if (plan.dim != view.row_width || plan.block_size != view.tile_size) {
        return DirectStatus::ShapeMismatch;
    }
    if (view.rotated && !plan.is_rotated) return DirectStatus::UnsupportedFeature;

    const uint32_t ts = view.tile_size;
    const uint32_t tpr = view.tiles_per_row;
    const uint8_t * payload = kvmp_payload(view);
    out.assign(view.row_width, 0.0);
    std::vector<double> acc(static_cast<size_t>(tpr) * ts, 0.0);
    CodeDotStats st;

    if (view.raw_lane) {
        for (uint32_t r = 0; r < view.rows; ++r) {
            const double w = weights[r];
            const uint8_t * base = payload + static_cast<uint64_t>(r) * view.row_width * 4ull;
            for (uint32_t i = 0; i < view.row_width; ++i) {
                out[i] += w * static_cast<double>(rd_f32(base + 4ull * i));
            }
            st.mul_add_ops += view.row_width;
        }
        if (stats != nullptr) *stats = st;
        return DirectStatus::Ok;
    }

    for (uint32_t r = 0; r < view.rows; ++r) {
        const double w = weights[r];
        for (uint32_t ti = 0; ti < tpr; ++ti) {
            const KvmpTileView & tv = view.tile[static_cast<size_t>(r) * tpr + ti];
            const uint32_t col = ti * ts; // within-row column of this tile
            if (tv.raw) {
                const uint8_t * base = payload + tv.payload_offset;
                for (uint32_t i = 0; i < tv.count; ++i) {
                    out[col + i] += w * static_cast<double>(rd_f32(base + 4ull * i));
                }
                st.mul_add_ops += tv.count;
                continue;
            }
            const double s = static_cast<double>(tv.scale);
            double * a = acc.data() + static_cast<size_t>(ti) * ts;
            for (uint32_t i = 0; i < tv.count; ++i) {
                a[i] += w * s * static_cast<double>(tv.codes[i]);
            }
            st.int_macs += tv.count;
            st.unpack_ops += tv.count;
            st.mul_add_ops += tv.count + 1;
            st.code_bytes += (static_cast<uint64_t>(tv.count) * tv.bits + 7ull) / 8ull;
            st.meta_bytes += 2;
        }
    }
    for (uint32_t ti = 0; ti < tpr; ++ti) {
        const KvmpTileView & tv = view.tile[ti];
        double * a = acc.data() + static_cast<size_t>(ti) * ts;
        if (tv.rotated) fwht_double(a, ts);
        const uint32_t col = ti * ts;
        for (uint32_t i = 0; i < tv.count; ++i) out[col + i] += a[i];
    }
    if (stats != nullptr) *stats = st;
    return DirectStatus::Ok;
}

ValueBoundInfo kvmp_value_bound(const KvmpView & view) {
    ValueBoundInfo info;
    const uint32_t tpr = view.tiles_per_row;
    const uint8_t * payload = kvmp_payload(view);
    for (uint32_t r = 0; r < view.rows; ++r) {
        double err2 = 0.0;
        double norm2 = 0.0;
        if (view.raw_lane) {
            const uint8_t * base = payload + static_cast<uint64_t>(r) * view.row_width * 4ull;
            for (uint32_t i = 0; i < view.row_width; ++i) {
                const double x = static_cast<double>(rd_f32(base + 4ull * i));
                norm2 += x * x;
            }
            info.max_norm = std::max(info.max_norm, std::sqrt(norm2));
            continue;
        }
        for (uint32_t ti = 0; ti < tpr; ++ti) {
            const KvmpTileView & tv = view.tile[static_cast<size_t>(r) * tpr + ti];
            if (tv.raw) {
                const uint8_t * base = payload + tv.payload_offset;
                for (uint32_t i = 0; i < tv.count; ++i) {
                    const double x = static_cast<double>(rd_f32(base + 4ull * i));
                    norm2 += x * x;
                }
                continue;
            }
            const int qmax = (1 << (tv.bits - 1)) - 1;
            const double eps = block_eps(static_cast<double>(tv.scale), qmax, 0.0);
            err2 += static_cast<double>(tv.count) * eps * eps;
            const double s = static_cast<double>(tv.scale);
            for (uint32_t i = 0; i < tv.count; ++i) {
                const double x = s * static_cast<double>(tv.codes[i]);
                norm2 += x * x;
            }
        }
        const double row_err = std::sqrt(err2);
        info.max_row_err = std::max(info.max_row_err, row_err);
        info.max_norm = std::max(info.max_norm, std::sqrt(norm2) + row_err);
    }
    return info;
}

DirectStatus kvre_value(const KvreView & view, const QueryPlan & plan,
                        const double * weights, std::vector<double> & out,
                        CodeDotStats * stats) {
    out.clear();
    if (stats != nullptr) *stats = CodeDotStats{};
    if (view.wire == nullptr) return DirectStatus::InvalidArgument;
    if (plan.status != DirectStatus::Ok) return plan.status;
    if (plan.dim != view.width || plan.block_size != view.block_size) {
        return DirectStatus::ShapeMismatch;
    }
    if (view.rotate && !plan.is_rotated) return DirectStatus::UnsupportedFeature;

    const uint32_t bs = view.block_size;
    const uint32_t bpr = view.blocks_per_row;
    const uint8_t * payload = kvre_payload(view);
    out.assign(view.width, 0.0);
    std::vector<double> acc(static_cast<size_t>(bpr) * bs, 0.0);
    CodeDotStats st;

    if (view.lossless_raw) {
        for (uint32_t r = 0; r < view.rows; ++r) {
            const double w = weights[r];
            const uint8_t * base = payload + static_cast<uint64_t>(r) * view.width * 4ull;
            for (uint32_t j = 0; j < view.width; ++j) {
                out[j] += w * static_cast<double>(rd_f32(base + 4ull * j));
            }
            st.mul_add_ops += view.width;
        }
        if (stats != nullptr) *stats = st;
        return DirectStatus::Ok;
    }

    for (uint32_t r = 0; r < view.rows; ++r) {
        const KvreRowView & row = view.row[r];
        const double w = weights[r];
        if (row.raw) {
            const uint8_t * base = payload + row.raw_offset;
            for (uint32_t j = 0; j < view.width; ++j) {
                out[j] += w * static_cast<double>(rd_f32(base + 4ull * j));
            }
            st.mul_add_ops += view.width;
            continue;
        }
        for (uint32_t bi = 0; bi < bpr; ++bi) {
            const KvreBlockView & bv = row.block[bi];
            const int qmax = view.asymmetric ? (1 << bv.bits) - 1 : (1 << (bv.bits - 1)) - 1;
            const uint8_t * codes = row.codes.data() + static_cast<size_t>(bi) * bs;
            double * a = acc.data() + static_cast<size_t>(bi) * bs;
            for (uint32_t j = 0; j < bs; ++j) {
                double coeff = 0.0;
                if (bv.outlier_index >= 0 && static_cast<uint32_t>(bv.outlier_index) == j) {
                    coeff = static_cast<double>(bv.outlier_value);
                } else if (view.asymmetric) {
                    coeff = bv.offset + static_cast<double>(codes[j]) * bv.scale;
                } else {
                    coeff = (static_cast<double>(codes[j]) - static_cast<double>(qmax)) * bv.scale;
                }
                a[j] += w * coeff;
            }
            st.int_macs += bs;
            st.unpack_ops += bs;
            st.mul_add_ops += bs + 2;
            st.code_bytes += (static_cast<uint64_t>(bs) * bv.bits + 7ull) / 8ull;
            st.meta_bytes += 2;
            if (view.asymmetric) st.meta_bytes += 2;
            if (bv.outlier_index >= 0) st.meta_bytes += 5;
        }
    }
    for (uint32_t bi = 0; bi < bpr; ++bi) {
        const uint32_t base = bi * bs;
        const uint32_t cnt = base < view.width ? std::min(bs, view.width - base) : 0u;
        double * a = acc.data() + static_cast<size_t>(bi) * bs;
        if (view.rotate) fwht_double(a, bs);
        for (uint32_t j = 0; j < cnt; ++j) out[base + j] += a[j];
    }
    if (stats != nullptr) *stats = st;
    return DirectStatus::Ok;
}

ValueBoundInfo kvre_value_bound(const KvreView & view) {
    ValueBoundInfo info;
    const uint32_t bs = view.block_size;
    const uint32_t bpr = view.blocks_per_row;
    const uint8_t * payload = kvre_payload(view);
    for (uint32_t r = 0; r < view.rows; ++r) {
        double err2 = 0.0;
        double norm2 = 0.0;
        if (view.lossless_raw) {
            const uint8_t * base = payload + static_cast<uint64_t>(r) * view.width * 4ull;
            for (uint32_t j = 0; j < view.width; ++j) {
                const double x = static_cast<double>(rd_f32(base + 4ull * j));
                norm2 += x * x;
            }
        } else {
            const KvreRowView & row = view.row[r];
            if (row.raw) {
                const uint8_t * base = payload + row.raw_offset;
                for (uint32_t j = 0; j < view.width; ++j) {
                    const double x = static_cast<double>(rd_f32(base + 4ull * j));
                    norm2 += x * x;
                }
            } else {
                for (uint32_t bi = 0; bi < bpr; ++bi) {
                    const KvreBlockView & bv = row.block[bi];
                    const uint32_t base = bi * bs;
                    const uint32_t cnt = base < view.width ? std::min(bs, view.width - base) : 0u;
                    const uint32_t n_active = view.rotate ? bs : cnt;
                    if (view.scale_log8) {
                        info.available = false;
                    } else {
                        const int qmax = view.asymmetric ? (1 << bv.bits) - 1
                                                         : (1 << (bv.bits - 1)) - 1;
                        const double eps = block_eps(bv.scale, qmax,
                                                     view.asymmetric ? std::fabs(bv.offset) : 0.0);
                        err2 += static_cast<double>(n_active) * eps * eps;
                    }
                    const uint8_t * codes = row.codes.data() + static_cast<size_t>(bi) * bs;
                    for (uint32_t j = 0; j < n_active; ++j) {
                        double coeff = 0.0;
                        if (bv.outlier_index >= 0 &&
                            static_cast<uint32_t>(bv.outlier_index) == j) {
                            coeff = static_cast<double>(bv.outlier_value);
                        } else if (view.asymmetric) {
                            coeff = bv.offset + static_cast<double>(codes[j]) * bv.scale;
                        } else {
                            const int qmax = (1 << (bv.bits - 1)) - 1;
                            coeff = (static_cast<double>(codes[j]) - static_cast<double>(qmax)) * bv.scale;
                        }
                        norm2 += coeff * coeff;
                    }
                }
            }
        }
        const double row_err = std::sqrt(err2);
        info.max_row_err = std::max(info.max_row_err, row_err);
        info.max_norm = std::max(info.max_norm, std::sqrt(norm2) + row_err);
    }
    return info;
}

// ---------------------------------------------------------------------------
// Dense fp32 reference core
// ---------------------------------------------------------------------------

DirectStatus softmax_rows(const std::vector<double> & logits, uint32_t nq,
                          uint32_t nt, std::vector<double> & probs,
                          uint64_t & exp_ops) {
    probs.assign(static_cast<size_t>(nq) * nt, 0.0);
    exp_ops = 0;
    for (uint32_t qi = 0; qi < nq; ++qi) {
        const double * l = logits.data() + static_cast<size_t>(qi) * nt;
        double m = -std::numeric_limits<double>::infinity();
        for (uint32_t t = 0; t < nt; ++t) m = std::max(m, l[t]);
        if (!std::isfinite(m)) return DirectStatus::NonFiniteOutput;
        double sum = 0.0;
        double * p = probs.data() + static_cast<size_t>(qi) * nt;
        for (uint32_t t = 0; t < nt; ++t) {
            const double e = std::exp(l[t] - m);
            ++exp_ops;
            if (!std::isfinite(e) || e < 0.0) return DirectStatus::NonFiniteOutput;
            p[t] = e;
            sum += e;
        }
        if (!(sum > 0.0) || !std::isfinite(sum)) return DirectStatus::NormalizationError;
        const double inv = 1.0 / sum;
        for (uint32_t t = 0; t < nt; ++t) p[t] *= inv;
    }
    return DirectStatus::Ok;
}

DirectStatus dense_attention_core(const float * dense_k, const float * dense_v,
                                  uint32_t tokens, uint32_t dim_k, uint32_t dim_v,
                                  const float * queries, uint32_t num_queries,
                                  double scale, DirectAttentionResult & out) {
    out = DirectAttentionResult{};
    if (dense_k == nullptr || dense_v == nullptr || queries == nullptr) {
        out.status = DirectStatus::InvalidArgument;
        return out.status;
    }
    if (tokens == 0 || dim_k == 0 || dim_v == 0 || num_queries == 0) {
        out.status = DirectStatus::EmptyInput;
        return out.status;
    }
    if (num_queries > kMaxQueries) {
        out.status = DirectStatus::TooManyQueries;
        return out.status;
    }
    if (static_cast<uint64_t>(tokens) * dim_k > kMaxElements ||
        static_cast<uint64_t>(tokens) * dim_v > kMaxElements) {
        out.status = DirectStatus::GuardViolation;
        return out.status;
    }
    for (uint64_t i = 0; i < static_cast<uint64_t>(tokens) * dim_k; ++i) {
        if (!std::isfinite(dense_k[i])) { out.status = DirectStatus::NonFiniteInput; return out.status; }
    }
    for (uint64_t i = 0; i < static_cast<uint64_t>(tokens) * dim_v; ++i) {
        if (!std::isfinite(dense_v[i])) { out.status = DirectStatus::NonFiniteInput; return out.status; }
    }
    for (uint64_t i = 0; i < static_cast<uint64_t>(num_queries) * dim_k; ++i) {
        if (!std::isfinite(queries[i])) { out.status = DirectStatus::NonFiniteInput; return out.status; }
    }
    out.num_queries = num_queries;
    out.tokens = tokens;
    out.dim_k = dim_k;
    out.dim_v = dim_v;
    out.scale = scale;

    out.logits.assign(static_cast<size_t>(num_queries) * tokens, 0.0);
    for (uint32_t qi = 0; qi < num_queries; ++qi) {
        const float * q = queries + static_cast<size_t>(qi) * dim_k;
        for (uint32_t t = 0; t < tokens; ++t) {
            const float * k = dense_k + static_cast<size_t>(t) * dim_k;
            double acc = 0.0;
            for (uint32_t d = 0; d < dim_k; ++d) {
                acc += static_cast<double>(q[d]) * static_cast<double>(k[d]);
            }
            out.logits[static_cast<size_t>(qi) * tokens + t] = scale * acc;
        }
    }
    uint64_t exp_ops = 0;
    const DirectStatus ss = softmax_rows(out.logits, num_queries, tokens, out.probs, exp_ops);
    if (ss != DirectStatus::Ok) { out.status = ss; return ss; }
    out.output.assign(static_cast<size_t>(num_queries) * dim_v, 0.0);
    for (uint32_t qi = 0; qi < num_queries; ++qi) {
        const double * p = out.probs.data() + static_cast<size_t>(qi) * tokens;
        double * o = out.output.data() + static_cast<size_t>(qi) * dim_v;
        for (uint32_t t = 0; t < tokens; ++t) {
            const float * v = dense_v + static_cast<size_t>(t) * dim_v;
            const double w = p[t];
            for (uint32_t d = 0; d < dim_v; ++d) {
                o[d] += w * static_cast<double>(v[d]);
            }
        }
    }
    return DirectStatus::Ok;
}

} // namespace

// ===========================================================================
// Receipt plumbing and decode controls
// ===========================================================================

namespace {

std::string sha_doubles(const std::vector<double> & v) {
    return direct_sha256_hex(v.data(), v.size() * sizeof(double));
}

void fill_result_digests(DirectAttentionResult & out, const float * queries) {
    if (queries != nullptr && out.num_queries > 0 && out.dim_k > 0) {
        out.queries_sha256 = direct_sha256_hex(
            queries, static_cast<size_t>(out.num_queries) * out.dim_k * sizeof(float));
    } else {
        out.queries_sha256 = "none";
    }
    out.logits_sha256 = sha_doubles(out.logits);
    out.probs_sha256 = sha_doubles(out.probs);
    out.output_sha256 = sha_doubles(out.output);
    std::vector<double> b;
    b.insert(b.end(), out.logit_abs_error_bound.begin(), out.logit_abs_error_bound.end());
    b.insert(b.end(), out.prob_l1_error_bound.begin(), out.prob_l1_error_bound.end());
    b.insert(b.end(), out.output_l2_error_bound.begin(), out.output_l2_error_bound.end());
    for (uint8_t a : out.bound_available) b.push_back(a ? 1.0 : 0.0);
    out.bounds_sha256 = sha_doubles(b);
    out.receipt_canonical = attention_receipt_canonical(out);
    out.receipt_sha256 = direct_sha256_hex(out.receipt_canonical.data(),
                                          out.receipt_canonical.size());
}

DirectStatus map_kvmp_status(kvmp::KvMpStatus s) {
    switch (s) {
        case kvmp::KvMpStatus::Ok: return DirectStatus::Ok;
        case kvmp::KvMpStatus::TruncatedWire: return DirectStatus::TruncatedWire;
        case kvmp::KvMpStatus::BadMagic: return DirectStatus::BadMagic;
        case kvmp::KvMpStatus::UnsupportedVersion: return DirectStatus::UnsupportedVersion;
        case kvmp::KvMpStatus::MalformedHeader: return DirectStatus::MalformedHeader;
        case kvmp::KvMpStatus::ChecksumMismatch: return DirectStatus::ChecksumMismatch;
        case kvmp::KvMpStatus::ShaMismatch: return DirectStatus::DigestMismatch;
        case kvmp::KvMpStatus::MalformedPayload: return DirectStatus::MalformedPayload;
        case kvmp::KvMpStatus::NonCanonical: return DirectStatus::NonCanonical;
        case kvmp::KvMpStatus::ExpandedBomb: return DirectStatus::GuardViolation;
        case kvmp::KvMpStatus::GuardViolation: return DirectStatus::GuardViolation;
        case kvmp::KvMpStatus::TrailingBytes: return DirectStatus::TrailingBytes;
        case kvmp::KvMpStatus::DecodeOverflow: return DirectStatus::DecodeOverflow;
        case kvmp::KvMpStatus::DecodeRange: return DirectStatus::DecodeRange;
        default: return DirectStatus::FallbackFailed;
    }
}

DirectStatus map_kvre_status(kvrotent::KvRotStatus s) {
    switch (s) {
        case kvrotent::KvRotStatus::Ok: return DirectStatus::Ok;
        case kvrotent::KvRotStatus::TruncatedWire: return DirectStatus::TruncatedWire;
        case kvrotent::KvRotStatus::BadMagic: return DirectStatus::BadMagic;
        case kvrotent::KvRotStatus::UnsupportedVersion: return DirectStatus::UnsupportedVersion;
        case kvrotent::KvRotStatus::MalformedHeader: return DirectStatus::MalformedHeader;
        case kvrotent::KvRotStatus::ChecksumMismatch: return DirectStatus::ChecksumMismatch;
        case kvrotent::KvRotStatus::DigestMismatch: return DirectStatus::DigestMismatch;
        case kvrotent::KvRotStatus::MalformedPayload: return DirectStatus::MalformedPayload;
        case kvrotent::KvRotStatus::NonCanonical: return DirectStatus::NonCanonical;
        case kvrotent::KvRotStatus::DecodeLimit: return DirectStatus::GuardViolation;
        case kvrotent::KvRotStatus::TrailingData: return DirectStatus::TrailingBytes;
        default: return DirectStatus::FallbackFailed;
    }
}

DirectStatus decode_control_kvmp_impl(const uint8_t * k_wire, size_t k_len,
                                      const uint8_t * v_wire, size_t v_len,
                                      const float * queries, uint32_t num_queries,
                                      const AttentionOptions & options,
                                      const char * mode, bool fallback,
                                      DirectAttentionResult & out) {
    out = DirectAttentionResult{};
    std::vector<float> k_dense;
    std::vector<float> v_dense;
    kvmp::KvMpStats k_stats;
    kvmp::KvMpStats v_stats;
    const kvmp::KvMpStatus k_st = kvmp::kv_mp_decode(k_wire, k_len, k_dense, &k_stats);
    if (k_st != kvmp::KvMpStatus::Ok) {
        out.status = map_kvmp_status(k_st);
        out.reason = kvmp::kv_mp_status_reason(k_st);
        return out.status;
    }
    const kvmp::KvMpStatus v_st = kvmp::kv_mp_decode(v_wire, v_len, v_dense, &v_stats);
    if (v_st != kvmp::KvMpStatus::Ok) {
        out.status = map_kvmp_status(v_st);
        out.reason = kvmp::kv_mp_status_reason(v_st);
        return out.status;
    }
    if (k_stats.rows != v_stats.rows) {
        out.status = DirectStatus::ShapeMismatch;
        return out.status;
    }
    const double scale = options.scale > 0.0
                             ? options.scale
                             : 1.0 / std::sqrt(static_cast<double>(k_stats.row_width));
    const DirectStatus st = dense_attention_core(
        k_dense.data(), v_dense.data(), static_cast<uint32_t>(k_stats.rows),
        static_cast<uint32_t>(k_stats.row_width), static_cast<uint32_t>(v_stats.row_width),
        queries, num_queries, scale, out);
    if (st != DirectStatus::Ok) return st;
    out.computation_mode = mode;
    out.stats.used_decode_fallback = fallback;
    out.stats.k_materialized_values = k_dense.size();
    out.stats.v_materialized_values = v_dense.size();
    out.stats.k_wire_bytes = k_len;
    out.stats.v_wire_bytes = v_len;
    out.k_wire_sha256 = direct_sha256_hex(k_wire, k_len);
    out.v_wire_sha256 = direct_sha256_hex(v_wire, v_len);
    return DirectStatus::Ok;
}

DirectStatus decode_control_kvre_impl(const uint8_t * k_wire, size_t k_len,
                                      const uint8_t * v_wire, size_t v_len,
                                      const float * queries, uint32_t num_queries,
                                      const AttentionOptions & options,
                                      const char * mode, bool fallback,
                                      DirectAttentionResult & out) {
    out = DirectAttentionResult{};
    std::vector<float> k_dense;
    std::vector<float> v_dense;
    uint32_t k_rows = 0, k_cols = 0, v_rows = 0, v_cols = 0;
    kvrotent::KvRotStats k_stats;
    kvrotent::KvRotStats v_stats;
    const kvrotent::KvRotStatus k_st = kvrotent::kv_rot_decode(
        k_wire, k_len, k_dense, &k_rows, &k_cols, &k_stats);
    if (k_st != kvrotent::KvRotStatus::Ok) {
        out.status = map_kvre_status(k_st);
        out.reason = kvrotent::kv_rot_status_reason(k_st);
        return out.status;
    }
    const kvrotent::KvRotStatus v_st = kvrotent::kv_rot_decode(
        v_wire, v_len, v_dense, &v_rows, &v_cols, &v_stats);
    if (v_st != kvrotent::KvRotStatus::Ok) {
        out.status = map_kvre_status(v_st);
        out.reason = kvrotent::kv_rot_status_reason(v_st);
        return out.status;
    }
    if (k_rows != v_rows) {
        out.status = DirectStatus::ShapeMismatch;
        return out.status;
    }
    const double scale = options.scale > 0.0
                             ? options.scale
                             : 1.0 / std::sqrt(static_cast<double>(k_cols));
    const DirectStatus st = dense_attention_core(
        k_dense.data(), v_dense.data(), k_rows, k_cols, v_cols,
        queries, num_queries, scale, out);
    if (st != DirectStatus::Ok) return st;
    out.computation_mode = mode;
    out.stats.used_decode_fallback = fallback;
    out.stats.k_materialized_values = k_dense.size();
    out.stats.v_materialized_values = v_dense.size();
    out.stats.k_wire_bytes = k_len;
    out.stats.v_wire_bytes = v_len;
    out.k_wire_sha256 = direct_sha256_hex(k_wire, k_len);
    out.v_wire_sha256 = direct_sha256_hex(v_wire, v_len);
    return DirectStatus::Ok;
}

bool queries_finite(const float * queries, uint32_t nq, uint32_t dim) {
    for (uint64_t i = 0; i < static_cast<uint64_t>(nq) * dim; ++i) {
        if (!std::isfinite(queries[i])) return false;
    }
    return true;
}

double resolve_scale(double requested, uint32_t dim_k) {
    if (requested > 0.0) return requested;
    return 1.0 / std::sqrt(static_cast<double>(dim_k));
}

} // namespace

// ===========================================================================
// Public entry points
// ===========================================================================

DirectStatus attention_exact(const float * dense_k, const float * dense_v,
                             uint32_t tokens, uint32_t dim_k, uint32_t dim_v,
                             const float * queries, uint32_t num_queries,
                             const AttentionOptions & options,
                             DirectAttentionResult & out) {
    out = DirectAttentionResult{};
    if (dim_k == 0 || dim_v == 0) {
        out.status = DirectStatus::EmptyInput;
        return out.status;
    }
    const double scale = resolve_scale(options.scale, dim_k);
    if (!std::isfinite(scale) || !(scale > 0.0)) {
        out.status = DirectStatus::InvalidArgument;
        return out.status;
    }
    const DirectStatus st = dense_attention_core(
        dense_k, dense_v, tokens, dim_k, dim_v, queries, num_queries, scale, out);
    if (st != DirectStatus::Ok) {
        out.status = st;
        out.reason = direct_status_reason(st);
        return st;
    }
    out.status = DirectStatus::Ok;
    out.computation_mode = "exact";
    out.stats.used_exact_reference = true;
    out.logit_abs_error_bound.assign(num_queries, 0.0);
    out.prob_l1_error_bound.assign(num_queries, 0.0);
    out.output_l2_error_bound.assign(num_queries, 0.0);
    out.bound_available.assign(num_queries, 1u);
    out.k_wire_sha256 = "none";
    out.v_wire_sha256 = "none";
    fill_result_digests(out, queries);
    return DirectStatus::Ok;
}

DirectStatus attention_decode_control_kvmp(
    const uint8_t * k_wire, size_t k_wire_len,
    const uint8_t * v_wire, size_t v_wire_len,
    const float * queries, uint32_t num_queries,
    const AttentionOptions & options, DirectAttentionResult & out) {
    const DirectStatus st = decode_control_kvmp_impl(
        k_wire, k_wire_len, v_wire, v_wire_len, queries, num_queries, options,
        "decode-control-kvmp", false, out);
    if (st == DirectStatus::Ok) {
        out.status = DirectStatus::Ok;
        fill_result_digests(out, queries);
    }
    return st;
}

DirectStatus attention_decode_control_kvre(
    const uint8_t * k_wire, size_t k_wire_len,
    const uint8_t * v_wire, size_t v_wire_len,
    const float * queries, uint32_t num_queries,
    const AttentionOptions & options, DirectAttentionResult & out) {
    const DirectStatus st = decode_control_kvre_impl(
        k_wire, k_wire_len, v_wire, v_wire_len, queries, num_queries, options,
        "decode-control-kvre", false, out);
    if (st == DirectStatus::Ok) {
        out.status = DirectStatus::Ok;
        fill_result_digests(out, queries);
    }
    return st;
}

namespace {

void accumulate_dot_stats(AttentionStats & dst, const CodeDotStats & src, bool is_k) {
    if (is_k) {
        dst.k_code_bytes += src.code_bytes;
        dst.k_meta_bytes += src.meta_bytes;
        dst.k_int_macs += src.int_macs;
        dst.k_unpack_ops += src.unpack_ops;
        dst.k_mul_add_ops += src.mul_add_ops;
        dst.k_materialized_values += src.materialized_values;
        dst.k_blocks += src.blocks_direct;
    } else {
        dst.v_code_bytes += src.code_bytes;
        dst.v_meta_bytes += src.meta_bytes;
        dst.v_int_macs += src.int_macs;
        dst.v_unpack_ops += src.unpack_ops;
        dst.v_mul_add_ops += src.mul_add_ops;
        dst.v_materialized_values += src.materialized_values;
        dst.v_blocks += src.blocks_direct;
    }
}

void fill_bounds_from_wire(DirectAttentionResult & out, uint32_t nq,
                           const std::vector<double> & k_bound_max,
                           const std::vector<uint8_t> & k_bound_ok,
                           const ValueBoundInfo & vb) {
    const double inf = std::numeric_limits<double>::infinity();
    out.logit_abs_error_bound.assign(nq, inf);
    out.prob_l1_error_bound.assign(nq, inf);
    out.output_l2_error_bound.assign(nq, inf);
    out.bound_available.assign(nq, 0u);
    for (uint32_t qi = 0; qi < nq; ++qi) {
        if (k_bound_ok[qi] != 0u) out.logit_abs_error_bound[qi] = k_bound_max[qi];
        if (k_bound_ok[qi] != 0u && vb.available) {
            const double e = k_bound_max[qi];
            const double l1 = e >= 350.0 ? 2.0 : 2.0 * (1.0 - std::exp(-2.0 * e));
            out.prob_l1_error_bound[qi] = l1;
            out.output_l2_error_bound[qi] =
                l1 * vb.max_norm + vb.max_row_err + 1e-12 * (1.0 + vb.max_norm);
            out.bound_available[qi] = 1u;
        }
    }
}

DirectStatus direct_attention_kvmp(const KvmpView & k, const KvmpView & v,
                                   const float * queries, uint32_t num_queries,
                                   const AttentionOptions & options,
                                   DirectAttentionResult & out) {
    out = DirectAttentionResult{};
    if (k.wire == nullptr || v.wire == nullptr || queries == nullptr) {
        out.status = DirectStatus::InvalidArgument;
        return out.status;
    }
    if (num_queries == 0) {
        out.status = DirectStatus::EmptyInput;
        return out.status;
    }
    if (num_queries > kMaxQueries) {
        out.status = DirectStatus::TooManyQueries;
        return out.status;
    }
    if (k.rows != v.rows || k.row_width == 0 || v.row_width == 0) {
        out.status = DirectStatus::ShapeMismatch;
        return out.status;
    }
    const uint32_t dim_k = k.row_width;
    const uint32_t dim_v = v.row_width;
    if (!queries_finite(queries, num_queries, dim_k)) {
        out.status = DirectStatus::NonFiniteInput;
        return out.status;
    }
    const double scale = resolve_scale(options.scale, dim_k);
    if (!std::isfinite(scale) || !(scale > 0.0)) {
        out.status = DirectStatus::InvalidArgument;
        return out.status;
    }

    const bool has_rice = k.rice_used || v.rice_used;
    const bool has_raw = k.raw_lane || v.raw_lane || k.raw_tiles != 0 || v.raw_tiles != 0;
    if ((has_rice && !options.allow_entropy_rows) || (has_raw && !options.allow_raw_rows)) {
        if (!options.fallback_to_decode) {
            out.status = DirectStatus::UnsupportedFeature;
            out.reason = has_rice ? "NODATA:feature-disallowed:rice"
                                  : "NODATA:feature-disallowed:raw";
            return out.status;
        }
        return decode_control_kvmp_impl(k.wire, k.wire_len, v.wire, v.wire_len,
                                        queries, num_queries, options,
                                        "decode-fallback", true, out);
    }

    out.num_queries = num_queries;
    out.tokens = k.rows;
    out.dim_k = dim_k;
    out.dim_v = dim_v;
    out.scale = scale;
    out.computation_mode = "direct-kvmp";
    out.k_wire_sha256 = direct_sha256_hex(k.wire, k.wire_len);
    out.v_wire_sha256 = direct_sha256_hex(v.wire, v.wire_len);
    out.logits.assign(static_cast<size_t>(num_queries) * k.rows, 0.0);
    out.stats.k_wire_bytes = k.wire_len;
    out.stats.v_wire_bytes = v.wire_len;

    std::vector<double> k_bound_max(num_queries, 0.0);
    std::vector<uint8_t> k_bound_ok(num_queries, 1u);
    for (uint32_t qi = 0; qi < num_queries; ++qi) {
        QueryPlan plan;
        const DirectStatus ps = plan_query(queries + static_cast<size_t>(qi) * dim_k,
                                           dim_k, k.tile_size, k.rotated, plan);
        if (ps != DirectStatus::Ok) {
            out.status = ps;
            out.reason = direct_status_reason(ps);
            return ps;
        }
        std::vector<double> dots;
        std::vector<CodeDotBound> bounds;
        CodeDotStats st;
        const DirectStatus ds = kvmp_dot(k, plan, dots, &bounds, &st);
        if (ds != DirectStatus::Ok) {
            out.status = ds;
            out.reason = direct_status_reason(ds);
            return ds;
        }
        for (uint32_t t = 0; t < k.rows; ++t) {
            out.logits[static_cast<size_t>(qi) * k.rows + t] = dots[t] * scale;
            if (bounds[t].available) {
                k_bound_max[qi] = std::max(k_bound_max[qi],
                                           bounds[t].abs_bound * std::fabs(scale));
            } else {
                k_bound_ok[qi] = 0u;
            }
        }
        accumulate_dot_stats(out.stats, st, true);
    }

    uint64_t exp_ops = 0;
    const DirectStatus ss = softmax_rows(out.logits, num_queries, k.rows, out.probs, exp_ops);
    if (ss != DirectStatus::Ok) {
        out.status = ss;
        out.reason = direct_status_reason(ss);
        return ss;
    }
    out.stats.exp_ops = exp_ops;

    const ValueBoundInfo vb = kvmp_value_bound(v);
    out.output.assign(static_cast<size_t>(num_queries) * dim_v, 0.0);
    for (uint32_t qi = 0; qi < num_queries; ++qi) {
        QueryPlan plan;
        const DirectStatus ps = plan_query(queries + static_cast<size_t>(qi) * dim_v,
                                           dim_v, v.tile_size, v.rotated, plan);
        if (ps != DirectStatus::Ok) {
            out.status = ps;
            out.reason = direct_status_reason(ps);
            return ps;
        }
        std::vector<double> o;
        CodeDotStats st;
        const DirectStatus vs = kvmp_value(v, plan,
                                           out.probs.data() + static_cast<size_t>(qi) * k.rows,
                                           o, &st);
        if (vs != DirectStatus::Ok) {
            out.status = vs;
            out.reason = direct_status_reason(vs);
            return vs;
        }
        std::copy(o.begin(), o.end(),
                  out.output.begin() + static_cast<size_t>(qi) * dim_v);
        accumulate_dot_stats(out.stats, st, false);
    }

    fill_bounds_from_wire(out, num_queries, k_bound_max, k_bound_ok, vb);
    if (options.require_rigorous_bounds) {
        for (uint32_t qi = 0; qi < num_queries; ++qi) {
            if (out.bound_available[qi] == 0u) {
                out.status = DirectStatus::UnsupportedFeature;
                out.reason = "NODATA:bound-unavailable";
                return out.status;
            }
        }
    }
    return DirectStatus::Ok;
}

DirectStatus direct_attention_kvre(const KvreView & k, const KvreView & v,
                                   const float * queries, uint32_t num_queries,
                                   const AttentionOptions & options,
                                   DirectAttentionResult & out) {
    out = DirectAttentionResult{};
    if (k.wire == nullptr || v.wire == nullptr || queries == nullptr) {
        out.status = DirectStatus::InvalidArgument;
        return out.status;
    }
    if (num_queries == 0) {
        out.status = DirectStatus::EmptyInput;
        return out.status;
    }
    if (num_queries > kMaxQueries) {
        out.status = DirectStatus::TooManyQueries;
        return out.status;
    }
    if (k.rows != v.rows || k.width == 0 || v.width == 0) {
        out.status = DirectStatus::ShapeMismatch;
        return out.status;
    }
    const uint32_t dim_k = k.width;
    const uint32_t dim_v = v.width;
    if (!queries_finite(queries, num_queries, dim_k)) {
        out.status = DirectStatus::NonFiniteInput;
        return out.status;
    }
    const double scale = resolve_scale(options.scale, dim_k);
    if (!std::isfinite(scale) || !(scale > 0.0)) {
        out.status = DirectStatus::InvalidArgument;
        return out.status;
    }

    const bool has_entropy = k.entropy_rows != 0 || v.entropy_rows != 0;
    const bool has_outlier = k.outlier_blocks != 0 || v.outlier_blocks != 0;
    const bool has_asym = k.asymmetric || v.asymmetric;
    const bool has_log8 = k.scale_log8 || v.scale_log8;
    const bool has_raw = k.raw_rows != 0 || v.raw_rows != 0 || k.lossless_raw || v.lossless_raw;
    const char * denial = nullptr;
    if (has_entropy && !options.allow_entropy_rows) denial = "entropy-rows";
    else if (has_outlier && !options.allow_outliers) denial = "outliers";
    else if (has_asym && !options.allow_asymmetric) denial = "asymmetric";
    else if (has_log8 && !options.allow_log8_scales) denial = "log8-scales";
    else if (has_raw && !options.allow_raw_rows) denial = "raw-rows";
    if (denial != nullptr) {
        if (!options.fallback_to_decode) {
            out.status = DirectStatus::UnsupportedFeature;
            out.reason = std::string("NODATA:feature-disallowed:") + denial;
            return out.status;
        }
        return decode_control_kvre_impl(k.wire, k.wire_len, v.wire, v.wire_len,
                                        queries, num_queries, options,
                                        "decode-fallback", true, out);
    }

    out.num_queries = num_queries;
    out.tokens = k.rows;
    out.dim_k = dim_k;
    out.dim_v = dim_v;
    out.scale = scale;
    out.computation_mode = "direct-kvre";
    out.k_wire_sha256 = direct_sha256_hex(k.wire, k.wire_len);
    out.v_wire_sha256 = direct_sha256_hex(v.wire, v.wire_len);
    out.logits.assign(static_cast<size_t>(num_queries) * k.rows, 0.0);
    out.stats.k_wire_bytes = k.wire_len;
    out.stats.v_wire_bytes = v.wire_len;

    std::vector<double> k_bound_max(num_queries, 0.0);
    std::vector<uint8_t> k_bound_ok(num_queries, 1u);
    for (uint32_t qi = 0; qi < num_queries; ++qi) {
        QueryPlan plan;
        const DirectStatus ps = plan_query(queries + static_cast<size_t>(qi) * dim_k,
                                           dim_k, k.block_size, k.rotate, plan);
        if (ps != DirectStatus::Ok) {
            out.status = ps;
            out.reason = direct_status_reason(ps);
            return ps;
        }
        std::vector<double> dots;
        std::vector<CodeDotBound> bounds;
        CodeDotStats st;
        const DirectStatus ds = kvre_dot(k, plan, dots, &bounds, &st);
        if (ds != DirectStatus::Ok) {
            out.status = ds;
            out.reason = direct_status_reason(ds);
            return ds;
        }
        for (uint32_t t = 0; t < k.rows; ++t) {
            out.logits[static_cast<size_t>(qi) * k.rows + t] = dots[t] * scale;
            if (bounds[t].available) {
                k_bound_max[qi] = std::max(k_bound_max[qi],
                                           bounds[t].abs_bound * std::fabs(scale));
            } else {
                k_bound_ok[qi] = 0u;
            }
        }
        accumulate_dot_stats(out.stats, st, true);
    }

    uint64_t exp_ops = 0;
    const DirectStatus ss = softmax_rows(out.logits, num_queries, k.rows, out.probs, exp_ops);
    if (ss != DirectStatus::Ok) {
        out.status = ss;
        out.reason = direct_status_reason(ss);
        return ss;
    }
    out.stats.exp_ops = exp_ops;

    const ValueBoundInfo vb = kvre_value_bound(v);
    out.output.assign(static_cast<size_t>(num_queries) * dim_v, 0.0);
    for (uint32_t qi = 0; qi < num_queries; ++qi) {
        QueryPlan plan;
        const DirectStatus ps = plan_query(queries + static_cast<size_t>(qi) * dim_v,
                                           dim_v, v.block_size, v.rotate, plan);
        if (ps != DirectStatus::Ok) {
            out.status = ps;
            out.reason = direct_status_reason(ps);
            return ps;
        }
        std::vector<double> o;
        CodeDotStats st;
        const DirectStatus vs = kvre_value(v, plan,
                                           out.probs.data() + static_cast<size_t>(qi) * k.rows,
                                           o, &st);
        if (vs != DirectStatus::Ok) {
            out.status = vs;
            out.reason = direct_status_reason(vs);
            return vs;
        }
        std::copy(o.begin(), o.end(),
                  out.output.begin() + static_cast<size_t>(qi) * dim_v);
        accumulate_dot_stats(out.stats, st, false);
    }

    fill_bounds_from_wire(out, num_queries, k_bound_max, k_bound_ok, vb);
    if (options.require_rigorous_bounds) {
        for (uint32_t qi = 0; qi < num_queries; ++qi) {
            if (out.bound_available[qi] == 0u) {
                out.status = DirectStatus::UnsupportedFeature;
                out.reason = "NODATA:bound-unavailable";
                return out.status;
            }
        }
    }
    return DirectStatus::Ok;
}

} // namespace

DirectStatus attention_kvmp(const KvmpView & k, const KvmpView & v,
                            const float * queries, uint32_t num_queries,
                            const AttentionOptions & options,
                            DirectAttentionResult & out) {
    DirectAttentionResult r;
    const DirectStatus st = direct_attention_kvmp(k, v, queries, num_queries, options, r);
    if (st == DirectStatus::Ok) {
        r.status = DirectStatus::Ok;
        fill_result_digests(r, queries);
    } else if (r.reason.empty()) {
        r.reason = direct_status_reason(st);
    }
    out = std::move(r);
    return st;
}

DirectStatus attention_kvre(const KvreView & k, const KvreView & v,
                            const float * queries, uint32_t num_queries,
                            const AttentionOptions & options,
                            DirectAttentionResult & out) {
    DirectAttentionResult r;
    const DirectStatus st = direct_attention_kvre(k, v, queries, num_queries, options, r);
    if (st == DirectStatus::Ok) {
        r.status = DirectStatus::Ok;
        fill_result_digests(r, queries);
    } else if (r.reason.empty()) {
        r.reason = direct_status_reason(st);
    }
    out = std::move(r);
    return st;
}

// ---------------------------------------------------------------------------
// Receipt
// ---------------------------------------------------------------------------

std::string attention_receipt_canonical(const DirectAttentionResult & r) {
    char buf[4096];
    std::snprintf(buf, sizeof(buf),
                  "kvdirect mode=%s status=%s reason=%s queries=%u tokens=%u "
                  "dim_k=%u dim_v=%u scale=%.9g "
                  "k_sha=%s v_sha=%s q_sha=%s logits_sha=%s probs_sha=%s output_sha=%s bounds_sha=%s "
                  "k_wire=%llu v_wire=%llu k_code=%llu v_code=%llu k_meta=%llu v_meta=%llu "
                  "k_macs=%llu v_macs=%llu k_unpack=%llu v_unpack=%llu k_ma=%llu v_ma=%llu exp=%llu "
                  "k_mat=%llu v_mat=%llu fallback=%d",
                  r.computation_mode.c_str(),
                  direct_status_reason(r.status),
                  r.reason.empty() ? "none" : r.reason.c_str(),
                  r.num_queries, r.tokens, r.dim_k, r.dim_v, r.scale,
                  r.k_wire_sha256.empty() ? "none" : r.k_wire_sha256.c_str(),
                  r.v_wire_sha256.empty() ? "none" : r.v_wire_sha256.c_str(),
                  r.queries_sha256.empty() ? "none" : r.queries_sha256.c_str(),
                  r.logits_sha256.empty() ? "none" : r.logits_sha256.c_str(),
                  r.probs_sha256.empty() ? "none" : r.probs_sha256.c_str(),
                  r.output_sha256.empty() ? "none" : r.output_sha256.c_str(),
                  r.bounds_sha256.empty() ? "none" : r.bounds_sha256.c_str(),
                  static_cast<unsigned long long>(r.stats.k_wire_bytes),
                  static_cast<unsigned long long>(r.stats.v_wire_bytes),
                  static_cast<unsigned long long>(r.stats.k_code_bytes),
                  static_cast<unsigned long long>(r.stats.v_code_bytes),
                  static_cast<unsigned long long>(r.stats.k_meta_bytes),
                  static_cast<unsigned long long>(r.stats.v_meta_bytes),
                  static_cast<unsigned long long>(r.stats.k_int_macs),
                  static_cast<unsigned long long>(r.stats.v_int_macs),
                  static_cast<unsigned long long>(r.stats.k_unpack_ops),
                  static_cast<unsigned long long>(r.stats.v_unpack_ops),
                  static_cast<unsigned long long>(r.stats.k_mul_add_ops),
                  static_cast<unsigned long long>(r.stats.v_mul_add_ops),
                  static_cast<unsigned long long>(r.stats.exp_ops),
                  static_cast<unsigned long long>(r.stats.k_materialized_values),
                  static_cast<unsigned long long>(r.stats.v_materialized_values),
                  r.stats.used_decode_fallback ? 1 : 0);
    std::string s(buf);
    for (char & c : s) {
        if (c == ',') c = '.';
    }
    return s;
}

bool verify_attention_receipt(const DirectAttentionResult & result,
                              const float * queries, uint32_t num_queries) {
    if (queries == nullptr || num_queries != result.num_queries || result.dim_k == 0) {
        return false;
    }
    const std::string qh = direct_sha256_hex(
        queries, static_cast<size_t>(num_queries) * result.dim_k * sizeof(float));
    if (qh != result.queries_sha256) return false;
    if (sha_doubles(result.logits) != result.logits_sha256) return false;
    if (sha_doubles(result.probs) != result.probs_sha256) return false;
    if (sha_doubles(result.output) != result.output_sha256) return false;
    std::vector<double> b;
    b.insert(b.end(), result.logit_abs_error_bound.begin(), result.logit_abs_error_bound.end());
    b.insert(b.end(), result.prob_l1_error_bound.begin(), result.prob_l1_error_bound.end());
    b.insert(b.end(), result.output_l2_error_bound.begin(), result.output_l2_error_bound.end());
    for (uint8_t a : result.bound_available) b.push_back(a ? 1.0 : 0.0);
    if (sha_doubles(b) != result.bounds_sha256) return false;
    const std::string canon = attention_receipt_canonical(result);
    if (canon != result.receipt_canonical) return false;
    return direct_sha256_hex(canon.data(), canon.size()) == result.receipt_sha256;
}

} // namespace kvdirect
} // namespace cyber_llama
