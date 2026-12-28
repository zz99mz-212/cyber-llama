// Clean-room deterministic KV-codec registry, selector and envelope
// prototype (R209). Classical CPU code on the C++17 standard library only.
// No quantum algorithm or speedup is claimed; tests use synthetic codecs.

#include "cyber_llama/kv_codec_registry.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <utility>

namespace cyber_llama {
namespace kvcodec {

namespace {

constexpr uint8_t kEnvelopeMagic[4] = { 'K', 'V', 'C', 'R' };
constexpr uint32_t kMaxIdBytes = 4096;
constexpr uint32_t kMaxConfigBytes = 4096;
constexpr uint64_t kMaxPayloadBytes = 256ULL * 1024ULL * 1024ULL;
constexpr double kErrorEps = 1e-12;

// --- little-endian helpers ---------------------------------------------------

void put_u16(uint8_t * p, uint16_t v) {
    p[0] = static_cast<uint8_t>(v & 0xFFu);
    p[1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
}

void put_u32(uint8_t * p, uint32_t v) {
    p[0] = static_cast<uint8_t>(v & 0xFFu);
    p[1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
    p[2] = static_cast<uint8_t>((v >> 16) & 0xFFu);
    p[3] = static_cast<uint8_t>((v >> 24) & 0xFFu);
}

void put_u64(uint8_t * p, uint64_t v) {
    for (int i = 0; i < 8; ++i) {
        p[i] = static_cast<uint8_t>((v >> (8 * i)) & 0xFFu);
    }
}

uint16_t get_u16(const uint8_t * p) {
    return static_cast<uint16_t>(static_cast<uint16_t>(p[0]) |
                                 (static_cast<uint16_t>(p[1]) << 8));
}

uint32_t get_u32(const uint8_t * p) {
    return static_cast<uint32_t>(p[0]) |
           (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) |
           (static_cast<uint32_t>(p[3]) << 24);
}

uint64_t get_u64(const uint8_t * p) {
    uint64_t v = 0;
    for (int i = 0; i < 8; ++i) {
        v |= static_cast<uint64_t>(p[i]) << (8 * i);
    }
    return v;
}

uint64_t fnv1a_update(uint64_t h, const uint8_t * data, size_t len) {
    for (size_t i = 0; i < len; ++i) {
        h ^= static_cast<uint64_t>(data[i]);
        h *= 1099511628211ULL;
    }
    return h;
}

// --- FIPS 180-4 SHA-256 ------------------------------------------------------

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
    0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
};

inline uint32_t rotr32(uint32_t x, uint32_t n) {
    return (x >> n) | (x << (32u - n));
}

void sha256_compress(uint32_t state[8], const uint8_t block[64]) {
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
    uint32_t a = state[0], b = state[1], c = state[2], d = state[3];
    uint32_t e = state[4], f = state[5], g = state[6], h = state[7];
    for (int i = 0; i < 64; ++i) {
        const uint32_t s1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
        const uint32_t ch = (e & f) ^ (~e & g);
        const uint32_t t1 = h + s1 + ch + kShaK[i] + w[i];
        const uint32_t s0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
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

// --- hashing helpers over multiple segments ---------------------------------

struct Sha256Ctx {
    uint32_t state[8] = { 0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
                          0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u };
    uint8_t buf[64] = {};
    size_t buf_len = 0;
    uint64_t total = 0;

    void update(const uint8_t * data, size_t len) {
        total += len;
        while (len > 0) {
            const size_t take = std::min(len, sizeof(buf) - buf_len);
            if (take > 0) {
                std::memcpy(buf + buf_len, data, take);
                buf_len += take;
                data += take;
                len -= take;
            }
            if (buf_len == sizeof(buf)) {
                sha256_compress(state, buf);
                buf_len = 0;
            }
        }
    }

    void finish(uint8_t out[32]) {
        const uint64_t bits = total * 8ULL;
        buf[buf_len++] = 0x80u;
        if (buf_len > 56) {
            while (buf_len < 64) buf[buf_len++] = 0;
            sha256_compress(state, buf);
            buf_len = 0;
        }
        while (buf_len < 56) buf[buf_len++] = 0;
        for (int i = 0; i < 8; ++i) {
            buf[56 + i] = static_cast<uint8_t>((bits >> (56 - 8 * i)) & 0xFFu);
        }
        sha256_compress(state, buf);
        for (int i = 0; i < 8; ++i) {
            out[4 * i] = static_cast<uint8_t>((state[i] >> 24) & 0xFFu);
            out[4 * i + 1] = static_cast<uint8_t>((state[i] >> 16) & 0xFFu);
            out[4 * i + 2] = static_cast<uint8_t>((state[i] >> 8) & 0xFFu);
            out[4 * i + 3] = static_cast<uint8_t>(state[i] & 0xFFu);
        }
    }
};

// --- descriptor token validation --------------------------------------------

bool valid_token(const std::string & s, size_t max_len) {
    if (s.empty() || s.size() > max_len) return false;
    for (unsigned char c : s) {
        const bool ok = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
                        (c >= '0' && c <= '9') || c == '_' || c == '-' || c == '.' ||
                        c == '+' || c == ':';
        if (!ok) return false;
    }
    return true;
}

std::string format_error(double v) {
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.17g", v);
    return std::string(buf);
}

} // namespace

// -----------------------------------------------------------------------------
// SHA-256 public surface
// -----------------------------------------------------------------------------

void sha256_bytes(const uint8_t * data, size_t len, uint8_t out[32]) {
    Sha256Ctx ctx;
    if (len > 0 && data != nullptr) ctx.update(data, len);
    ctx.finish(out);
}

std::string hex_digest(const uint8_t digest[32]) {
    static const char * hex = "0123456789abcdef";
    std::string s;
    s.resize(64);
    for (int i = 0; i < 32; ++i) {
        s[2 * i] = hex[(digest[i] >> 4) & 0xFu];
        s[2 * i + 1] = hex[digest[i] & 0xFu];
    }
    return s;
}

std::string sha256_hex(const void * data, size_t len) {
    uint8_t digest[32];
    sha256_bytes(static_cast<const uint8_t *>(data), len, digest);
    return hex_digest(digest);
}

std::string sha256_hex(const std::string & bytes) {
    return sha256_hex(bytes.data(), bytes.size());
}

std::string sha256_hex(const std::vector<uint8_t> & bytes) {
    return sha256_hex(bytes.data(), bytes.size());
}

// -----------------------------------------------------------------------------
// Status reasons
// -----------------------------------------------------------------------------

const char * kv_codec_status_reason(KvCodecStatus status) noexcept {
    switch (status) {
        case KvCodecStatus::Ok: return "OK";
        case KvCodecStatus::InvalidArgument: return "RED:invalid-argument";
        case KvCodecStatus::InvalidConfig: return "RED:invalid-config";
        case KvCodecStatus::DuplicateCodec: return "RED:duplicate-codec";
        case KvCodecStatus::NotFound: return "NODATA:codec-not-found";
        case KvCodecStatus::UnsupportedVersion: return "RED:unsupported-version";
        case KvCodecStatus::BadMagic: return "RED:bad-magic";
        case KvCodecStatus::Truncated: return "RED:truncated";
        case KvCodecStatus::MalformedEnvelope: return "RED:malformed-envelope";
        case KvCodecStatus::ChecksumMismatch: return "RED:checksum-mismatch";
        case KvCodecStatus::ShaMismatch: return "RED:sha-mismatch";
        case KvCodecStatus::Tamper: return "RED:tamper";
        case KvCodecStatus::EncodeFailed: return "RED:encode-failed";
        case KvCodecStatus::DecodeFailed: return "RED:decode-failed";
        case KvCodecStatus::InvalidPayload: return "RED:invalid-payload";
        case KvCodecStatus::NonDeterministic: return "NODATA:non-deterministic";
        case KvCodecStatus::ErrorBudgetUnsatisfiable:
            return "NODATA:error-budget-unsatisfiable";
        case KvCodecStatus::BitBudgetUnsatisfiable:
            return "NODATA:bit-budget-unsatisfiable";
        case KvCodecStatus::ByteBudgetUnsatisfiable:
            return "NODATA:byte-budget-unsatisfiable";
        case KvCodecStatus::NoEligibleCodec: return "NODATA:no-eligible-codec";
        case KvCodecStatus::NoFallback: return "NODATA:no-lossless-fallback";
    }
    return "RED:unknown-status";
}

// -----------------------------------------------------------------------------
// Descriptor validation
// -----------------------------------------------------------------------------

KvCodecStatus validate_kv_codec_descriptor(const KvCodecDescriptor & d,
                                           std::string * reason) {
    auto fail = [&](const char * msg) {
        if (reason != nullptr) *reason = msg;
        return KvCodecStatus::InvalidConfig;
    };
    if (!valid_token(d.id, kMaxIdBytes)) return fail("RED:invalid-codec-id");
    if (d.version == 0) return fail("RED:invalid-codec-version");
    if (!valid_token(d.capability, 128)) return fail("RED:invalid-capability");
    if (!std::isfinite(d.max_relative_error_bound) ||
        d.max_relative_error_bound < 0.0 || d.max_relative_error_bound > 1.0) {
        return fail("RED:invalid-error-bound");
    }
    if (!std::isfinite(d.min_quality) || d.min_quality < 0.0 || d.min_quality > 1.0) {
        return fail("RED:invalid-quality-bound");
    }
    if (d.is_lossless && d.max_relative_error_bound != 0.0) {
        return fail("RED:lossless-nonzero-error-bound");
    }
    if (!d.lossless_fallback_id.empty() && !valid_token(d.lossless_fallback_id, kMaxIdBytes)) {
        return fail("RED:invalid-fallback-id");
    }
    if (d.default_config.size() > kMaxConfigBytes) {
        return fail("RED:config-too-long");
    }
    if (reason != nullptr) *reason = "OK";
    return KvCodecStatus::Ok;
}

// -----------------------------------------------------------------------------
// Registry
// -----------------------------------------------------------------------------

KvCodecStatus KvCodecRegistry::register_codec(const KvCodecDescriptor & descriptor,
                                              KvEncodeFn encode, KvDecodeFn decode,
                                              std::string * reason) {
    std::string why;
    const KvCodecStatus v = validate_kv_codec_descriptor(descriptor, &why);
    if (v != KvCodecStatus::Ok) {
        if (reason != nullptr) *reason = why;
        return v;
    }
    if (!encode || !decode) {
        if (reason != nullptr) *reason = "RED:missing-callback";
        return KvCodecStatus::InvalidConfig;
    }
    for (const auto & e : entries_) {
        if (e.descriptor.id == descriptor.id && e.descriptor.version == descriptor.version) {
            if (reason != nullptr) *reason = "RED:duplicate-codec";
            return KvCodecStatus::DuplicateCodec;
        }
    }
    entries_.push_back(KvCodecEntry{ descriptor, std::move(encode), std::move(decode) });
    if (reason != nullptr) *reason = "OK";
    return KvCodecStatus::Ok;
}

const KvCodecEntry * KvCodecRegistry::find(const std::string & id, uint32_t version) const {
    const KvCodecEntry * best = nullptr;
    for (const auto & e : entries_) {
        if (e.descriptor.id != id) continue;
        if (version != 0) {
            if (e.descriptor.version == version) return &e;
        } else if (best == nullptr || e.descriptor.version > best->descriptor.version) {
            best = &e;
        }
    }
    return version == 0 ? best : nullptr;
}

std::vector<KvCodecDescriptor> KvCodecRegistry::list() const {
    std::vector<KvCodecDescriptor> out;
    out.reserve(entries_.size());
    for (const auto & e : entries_) out.push_back(e.descriptor);
    std::sort(out.begin(), out.end(),
              [](const KvCodecDescriptor & a, const KvCodecDescriptor & b) {
                  if (a.id != b.id) return a.id < b.id;
                  return a.version < b.version;
              });
    return out;
}

KvRegistryValidation KvCodecRegistry::validate() const {
    KvRegistryValidation report;
    report.codec_count = entries_.size();
    auto add = [&](KvCodecStatus st, const std::string & text) {
        if (report.status == KvCodecStatus::Ok) {
            report.status = st;
            report.reason = text;
        }
        report.issues.push_back(text);
    };
    for (size_t i = 0; i < entries_.size(); ++i) {
        const auto & e = entries_[i];
        std::string why;
        const KvCodecStatus v = validate_kv_codec_descriptor(e.descriptor, &why);
        if (v != KvCodecStatus::Ok) add(v, "codec '" + e.descriptor.id + "': " + why);
        if (!e.encode || !e.decode) {
            add(KvCodecStatus::InvalidConfig,
                "codec '" + e.descriptor.id + "': missing callback");
        }
        for (size_t j = i + 1; j < entries_.size(); ++j) {
            if (entries_[j].descriptor.id == e.descriptor.id &&
                entries_[j].descriptor.version == e.descriptor.version) {
                add(KvCodecStatus::DuplicateCodec,
                    "duplicate codec '" + e.descriptor.id + "' version " +
                    std::to_string(e.descriptor.version));
            }
        }
        if (!e.descriptor.lossless_fallback_id.empty()) {
            const KvCodecEntry * fb = find(e.descriptor.lossless_fallback_id, 0);
            if (fb == nullptr) {
                add(KvCodecStatus::InvalidConfig,
                    "codec '" + e.descriptor.id + "': fallback '" +
                    e.descriptor.lossless_fallback_id + "' not registered");
            } else if (!fb->descriptor.is_lossless) {
                add(KvCodecStatus::InvalidConfig,
                    "codec '" + e.descriptor.id + "': fallback '" +
                    e.descriptor.lossless_fallback_id + "' is not lossless");
            }
        }
    }
    if (report.status == KvCodecStatus::Ok) report.reason = "OK";
    return report;
}

// -----------------------------------------------------------------------------
// Selection policy
// -----------------------------------------------------------------------------

const char * kv_selection_mode_name(KvSelectionMode mode) noexcept {
    switch (mode) {
        case KvSelectionMode::PerBlock: return "per-block";
        case KvSelectionMode::GlobalUniform: return "global-uniform";
        case KvSelectionMode::FixedCodec: return "fixed-codec";
    }
    return "unknown";
}

KvCodecStatus validate_kv_selection_policy(const KvSelectionPolicy & p,
                                           std::string * reason) {
    auto fail = [&](const char * msg) {
        if (reason != nullptr) *reason = msg;
        return KvCodecStatus::InvalidConfig;
    };
    if (!std::isfinite(p.max_relative_error) || p.max_relative_error < 0.0 ||
        p.max_relative_error > 1.0) {
        return fail("RED:invalid-max-relative-error");
    }
    if (p.mode == KvSelectionMode::FixedCodec && p.fixed_codec_id.empty()) {
        return fail("RED:fixed-codec-id-required");
    }
    if (!p.fixed_codec_id.empty() && !valid_token(p.fixed_codec_id, kMaxIdBytes)) {
        return fail("RED:invalid-fixed-codec-id");
    }
    if (!p.lossless_fallback_id.empty() &&
        !valid_token(p.lossless_fallback_id, kMaxIdBytes)) {
        return fail("RED:invalid-fallback-id");
    }
    if (reason != nullptr) *reason = "OK";
    return KvCodecStatus::Ok;
}

std::string kv_selection_policy_canonical(const KvSelectionPolicy & p) {
    std::string s = "kv_codec_policy;v=1;mode=";
    s += kv_selection_mode_name(p.mode);
    s += ";max_relative_error=" + format_error(p.max_relative_error);
    s += ";bit_budget=" + std::to_string(p.bit_budget);
    s += ";byte_budget_per_block=" + std::to_string(p.byte_budget_per_block);
    s += ";require_lossless_fallback=" + std::string(p.require_lossless_fallback ? "1" : "0");
    s += ";verify_round_trip=" + std::string(p.verify_round_trip ? "1" : "0");
    s += ";fixed_codec=" + p.fixed_codec_id + "@" +
         std::to_string(p.fixed_codec_version);
    s += ";fallback_id=" + p.lossless_fallback_id;
    return s;
}

std::string kv_selection_policy_digest(const KvSelectionPolicy & p) {
    return sha256_hex(kv_selection_policy_canonical(p));
}

// -----------------------------------------------------------------------------
// Envelope build / decode
// -----------------------------------------------------------------------------

namespace {

KvCodecStatus build_envelope(const std::string & id, uint32_t codec_version,
                             const std::string & config, double relative_error,
                             bool lossless, uint64_t raw_size,
                             const std::vector<uint8_t> & payload,
                             std::vector<uint8_t> & out) {
    if (!valid_token(id, kMaxIdBytes)) return KvCodecStatus::InvalidConfig;
    if (codec_version == 0) return KvCodecStatus::InvalidConfig;
    if (config.size() > kMaxConfigBytes) return KvCodecStatus::InvalidConfig;
    if (raw_size == 0) return KvCodecStatus::InvalidPayload;
    if (payload.size() > kMaxPayloadBytes) return KvCodecStatus::InvalidPayload;
    if (!std::isfinite(relative_error) || relative_error < 0.0) {
        return KvCodecStatus::InvalidPayload;
    }
    const uint32_t id_len = static_cast<uint32_t>(id.size());
    const uint32_t cfg_len = static_cast<uint32_t>(config.size());
    const uint64_t payload_len = static_cast<uint64_t>(payload.size());
    const size_t total = kKvEnvelopeHeaderBytes + id.size() + config.size() +
                         payload.size();
    std::vector<uint8_t> bytes;
    bytes.resize(total, 0);
    uint8_t * h = bytes.data();
    std::memcpy(h, kEnvelopeMagic, 4);
    put_u16(h + 4, kKvEnvelopeVersion);
    put_u16(h + 6, lossless ? 1u : 0u);
    put_u32(h + 8, codec_version);
    put_u32(h + 12, id_len);
    put_u32(h + 16, cfg_len);
    put_u32(h + 20, 0);
    put_u64(h + 24, raw_size);
    put_u64(h + 32, payload_len);
    uint64_t err_bits = 0;
    std::memcpy(&err_bits, &relative_error, sizeof(err_bits));
    put_u64(h + 40, err_bits);
    // placeholder checksum at 48..56, sha at 56..88
    uint8_t * body = h + kKvEnvelopeHeaderBytes;
    std::memcpy(body, id.data(), id.size());
    std::memcpy(body + id.size(), config.data(), config.size());
    if (!payload.empty()) {
        std::memcpy(body + id.size() + config.size(), payload.data(), payload.size());
    }
    uint64_t checksum = 1469598103934665603ULL;
    checksum = fnv1a_update(checksum, h, 48);
    checksum = fnv1a_update(checksum, body,
                            id.size() + config.size() + payload.size());
    put_u64(h + 48, checksum);
    uint8_t digest[32];
    Sha256Ctx ctx;
    ctx.update(h, 56);
    ctx.update(body, id.size() + config.size() + payload.size());
    ctx.finish(digest);
    std::memcpy(h + 56, digest, 32);
    out.swap(bytes);
    return KvCodecStatus::Ok;
}

} // namespace

KvCodecStatus encode_kv_envelope(const KvCodecRegistry & registry,
                                 const KvEncodeRequest & request,
                                 std::vector<uint8_t> & envelope_out,
                                 KvEnvelopeInfo * info,
                                 std::string * detail) {
    if (request.codec_id.empty()) {
        if (detail != nullptr) *detail = "empty codec id";
        return KvCodecStatus::InvalidArgument;
    }
    if (request.data == nullptr || request.size == 0) {
        if (detail != nullptr) *detail = "empty input";
        return KvCodecStatus::InvalidArgument;
    }
    const KvCodecEntry * entry = registry.find(request.codec_id, request.codec_version);
    if (entry == nullptr) {
        if (detail != nullptr) *detail = "codec not found";
        return KvCodecStatus::NotFound;
    }
    KvCodecRequest req;
    req.data = request.data;
    req.size = request.size;
    req.config = request.config.empty() ? entry->descriptor.default_config : request.config;
    req.block_index = request.block_index;
    std::vector<uint8_t> payload;
    double err = 0.0;
    std::string det;
    KvCodecStatus st = entry->encode(req, payload, err, det);
    if (st != KvCodecStatus::Ok) {
        if (detail != nullptr) *detail = det.empty() ? kv_codec_status_reason(st) : det;
        return st == KvCodecStatus::Ok ? KvCodecStatus::EncodeFailed : st;
    }
    if (payload.empty()) {
        if (detail != nullptr) *detail = "codec produced empty payload";
        return KvCodecStatus::InvalidPayload;
    }
    if (!std::isfinite(err) || err < 0.0) {
        if (detail != nullptr) *detail = "invalid relative error";
        return KvCodecStatus::InvalidPayload;
    }
    if (entry->descriptor.max_relative_error_bound >= 0.0 &&
        err > entry->descriptor.max_relative_error_bound + kErrorEps) {
        if (detail != nullptr) *detail = "declared error bound exceeded";
        return KvCodecStatus::InvalidPayload;
    }
    if (entry->descriptor.is_lossless && err != 0.0) {
        if (detail != nullptr) *detail = "lossless codec reported nonzero error";
        return KvCodecStatus::InvalidPayload;
    }
    if (entry->descriptor.max_bytes_per_block != 0 &&
        payload.size() > entry->descriptor.max_bytes_per_block) {
        if (detail != nullptr) *detail = "descriptor byte budget exceeded";
        return KvCodecStatus::InvalidPayload;
    }
    std::vector<uint8_t> env;
    const KvCodecStatus bs = build_envelope(entry->descriptor.id,
                                            entry->descriptor.version, req.config,
                                            err, entry->descriptor.is_lossless,
                                            request.size, payload, env);
    if (bs != KvCodecStatus::Ok) {
        if (detail != nullptr) *detail = kv_codec_status_reason(bs);
        return bs;
    }
    envelope_out.swap(env);
    if (info != nullptr) {
        info->codec_id = entry->descriptor.id;
        info->codec_version = entry->descriptor.version;
        info->config = req.config;
        info->relative_error = err;
        info->payload_bytes = payload.size();
        info->lossless = entry->descriptor.is_lossless;
    }
    if (detail != nullptr) *detail = "OK";
    return KvCodecStatus::Ok;
}

KvCodecStatus decode_kv_envelope(const KvCodecRegistry & registry,
                                 const std::vector<uint8_t> & envelope,
                                 std::vector<uint8_t> & output,
                                 KvEnvelopeInfo * info,
                                 std::string * detail) {
    auto fail = [&](KvCodecStatus st, const char * det) {
        if (detail != nullptr) *detail = det;
        return st;
    };
    if (envelope.size() < kKvEnvelopeHeaderBytes) {
        return fail(KvCodecStatus::Truncated, "envelope shorter than header");
    }
    const uint8_t * h = envelope.data();
    if (std::memcmp(h, kEnvelopeMagic, 4) != 0) {
        return fail(KvCodecStatus::BadMagic, "bad envelope magic");
    }
    if (get_u16(h + 4) != kKvEnvelopeVersion) {
        return fail(KvCodecStatus::UnsupportedVersion, "unsupported envelope version");
    }
    const uint16_t flags = get_u16(h + 6);
    if ((flags & ~1u) != 0) {
        return fail(KvCodecStatus::MalformedEnvelope, "unknown flags");
    }
    if (get_u32(h + 20) != 0) {
        return fail(KvCodecStatus::MalformedEnvelope, "reserved field nonzero");
    }
    const uint32_t codec_version = get_u32(h + 8);
    const uint32_t id_len = get_u32(h + 12);
    const uint32_t cfg_len = get_u32(h + 16);
    const uint64_t raw_size = get_u64(h + 24);
    const uint64_t payload_len = get_u64(h + 32);
    if (id_len == 0 || id_len > kMaxIdBytes || cfg_len > kMaxConfigBytes ||
        raw_size == 0 || raw_size > (4ULL * 1024ULL * 1024ULL * 1024ULL) ||
        payload_len == 0 || payload_len > kMaxPayloadBytes) {
        return fail(KvCodecStatus::MalformedEnvelope, "invalid field lengths");
    }
    if (codec_version == 0) {
        return fail(KvCodecStatus::MalformedEnvelope, "invalid codec version");
    }
    const uint64_t body_len = static_cast<uint64_t>(id_len) + cfg_len + payload_len;
    const uint64_t total = static_cast<uint64_t>(kKvEnvelopeHeaderBytes) + body_len;
    if (envelope.size() < total) {
        return fail(KvCodecStatus::Truncated, "envelope truncated");
    }
    if (envelope.size() > total) {
        return fail(KvCodecStatus::MalformedEnvelope, "trailing bytes");
    }
    const uint8_t * body = h + kKvEnvelopeHeaderBytes;
    const std::string id(reinterpret_cast<const char *>(body), id_len);
    if (!valid_token(id, kMaxIdBytes)) {
        return fail(KvCodecStatus::MalformedEnvelope, "invalid codec id");
    }
    const std::string config(reinterpret_cast<const char *>(body + id_len), cfg_len);
    const uint8_t * payload = body + id_len + cfg_len;

    uint64_t checksum = 1469598103934665603ULL;
    checksum = fnv1a_update(checksum, h, 48);
    checksum = fnv1a_update(checksum, body, static_cast<size_t>(body_len));
    if (checksum != get_u64(h + 48)) {
        return fail(KvCodecStatus::ChecksumMismatch, "checksum mismatch");
    }
    uint8_t digest[32];
    Sha256Ctx ctx;
    ctx.update(h, 56);
    ctx.update(body, static_cast<size_t>(body_len));
    ctx.finish(digest);
    if (std::memcmp(digest, h + 56, 32) != 0) {
        return fail(KvCodecStatus::ShaMismatch, "sha256 mismatch");
    }
    uint64_t err_bits = get_u64(h + 40);
    double rel_error = 0.0;
    std::memcpy(&rel_error, &err_bits, sizeof(rel_error));
    if (!std::isfinite(rel_error) || rel_error < 0.0) {
        return fail(KvCodecStatus::MalformedEnvelope, "invalid relative error");
    }
    const bool lossless = (flags & 1u) != 0;

    const KvCodecEntry * entry = registry.find(id, codec_version);
    if (entry == nullptr) {
        return fail(KvCodecStatus::NotFound, "codec not found");
    }
    KvCodecRequest req;
    req.data = nullptr;
    req.size = static_cast<size_t>(raw_size);
    req.config = config;
    req.block_index = 0;
    std::vector<uint8_t> decoded;
    std::string det;
    const std::vector<uint8_t> payload_vec(payload, payload + payload_len);
    const KvCodecStatus st = entry->decode(payload_vec, req, decoded, det);
    if (st != KvCodecStatus::Ok) {
        if (detail != nullptr) *detail = det.empty() ? kv_codec_status_reason(st) : det;
        return st == KvCodecStatus::Ok ? KvCodecStatus::DecodeFailed : st;
    }
    if (decoded.empty() || decoded.size() != raw_size) {
        return fail(KvCodecStatus::DecodeFailed, "raw size mismatch");
    }
    output.swap(decoded);
    if (info != nullptr) {
        info->codec_id = id;
        info->codec_version = codec_version;
        info->config = config;
        info->relative_error = rel_error;
        info->payload_bytes = payload_len;
        info->lossless = lossless;
    }
    if (detail != nullptr) *detail = "OK";
    return KvCodecStatus::Ok;
}

// -----------------------------------------------------------------------------
// Selection internals
// -----------------------------------------------------------------------------

namespace {

struct CodecEval {
    KvSelectionCandidate cand;
    std::vector<uint8_t> payload;
    std::vector<uint8_t> envelope;
    KvEnvelopeInfo info;
    bool eligible = false;
};

std::vector<const KvCodecEntry *> sorted_entries(const KvCodecRegistry & registry) {
    std::vector<const KvCodecEntry *> out;
    const auto descriptors = registry.list();
    out.reserve(descriptors.size());
    for (const auto & d : descriptors) {
        const KvCodecEntry * e = registry.find(d.id, d.version);
        if (e != nullptr) out.push_back(e);
    }
    return out;
}

CodecEval eval_codec(const KvCodecRegistry & registry, const KvCodecEntry & entry,
                     const KvBlockView & block, const KvSelectionPolicy & policy,
                     bool enforce_policy, const std::string & config_override,
                     bool has_config_override) {
    CodecEval ev;
    ev.cand.codec_id = entry.descriptor.id;
    ev.cand.codec_version = entry.descriptor.version;
    auto reject = [&](KvCodecStatus st, const std::string & why) {
        ev.cand.status = st;
        ev.cand.eligible = false;
        ev.cand.reason = why;
        ev.eligible = false;
        return ev;
    };
    if (!entry.descriptor.deterministic) {
        return reject(KvCodecStatus::NonDeterministic, "NODATA:non-deterministic");
    }
    KvCodecRequest req;
    req.data = block.data;
    req.size = block.size;
    req.config = has_config_override
                     ? config_override
                     : (block.config.empty() ? entry.descriptor.default_config
                                             : block.config);
    req.block_index = block.block_index;
    std::vector<uint8_t> payload;
    double err = 0.0;
    std::string det;
    const KvCodecStatus enc = entry.encode(req, payload, err, det);
    if (enc != KvCodecStatus::Ok) {
        const KvCodecStatus st = enc == KvCodecStatus::Ok ? KvCodecStatus::EncodeFailed : enc;
        ev.cand.status = st;
        ev.cand.eligible = false;
        ev.cand.reason = det.empty() ? kv_codec_status_reason(st) : det;
        return ev;
    }
    if (payload.empty()) return reject(KvCodecStatus::InvalidPayload, "RED:invalid-payload");
    if (!std::isfinite(err) || err < 0.0) {
        return reject(KvCodecStatus::InvalidPayload, "RED:invalid-payload");
    }
    if (entry.descriptor.is_lossless && err != 0.0) {
        return reject(KvCodecStatus::InvalidPayload, "RED:lossless-nonzero-error");
    }
    if (err > entry.descriptor.max_relative_error_bound + kErrorEps) {
        return reject(KvCodecStatus::InvalidPayload, "RED:declared-error-bound-exceeded");
    }
    if (entry.descriptor.max_bytes_per_block != 0 &&
        payload.size() > entry.descriptor.max_bytes_per_block) {
        return reject(KvCodecStatus::ByteBudgetUnsatisfiable,
                      "RED:descriptor-byte-budget-exceeded");
    }
    if (enforce_policy) {
        if (err > policy.max_relative_error + kErrorEps) {
            return reject(KvCodecStatus::ErrorBudgetUnsatisfiable,
                          "NODATA:error-budget-unsatisfiable");
        }
        if (policy.bit_budget != 0 &&
            static_cast<uint64_t>(payload.size()) >
                policy.bit_budget / 8ULL) {
            return reject(KvCodecStatus::BitBudgetUnsatisfiable,
                          "NODATA:bit-budget-unsatisfiable");
        }
        if (policy.byte_budget_per_block != 0 &&
            payload.size() > policy.byte_budget_per_block) {
            return reject(KvCodecStatus::ByteBudgetUnsatisfiable,
                          "NODATA:byte-budget-unsatisfiable");
        }
    }
    std::vector<uint8_t> env;
    const KvCodecStatus bs = build_envelope(entry.descriptor.id,
                                            entry.descriptor.version, req.config,
                                            err, entry.descriptor.is_lossless,
                                            block.size, payload, env);
    if (bs != KvCodecStatus::Ok) {
        return reject(bs, kv_codec_status_reason(bs));
    }
    if (policy.verify_round_trip) {
        std::vector<uint8_t> decoded;
        const KvCodecStatus ds = decode_kv_envelope(registry, env, decoded, nullptr,
                                                    nullptr);
        if (ds != KvCodecStatus::Ok) {
            return reject(ds, kv_codec_status_reason(ds));
        }
        if (decoded.size() != block.size) {
            return reject(KvCodecStatus::Tamper, "RED:tamper-size-mismatch");
        }
        if (entry.descriptor.is_lossless &&
            std::memcmp(decoded.data(), block.data, block.size) != 0) {
            return reject(KvCodecStatus::Tamper, "RED:tamper-lossless-mismatch");
        }
    }
    ev.cand.status = KvCodecStatus::Ok;
    ev.cand.eligible = true;
    ev.cand.relative_error = err;
    ev.cand.encoded_bytes = static_cast<uint64_t>(payload.size());
    ev.cand.ratio = static_cast<double>(block.size) /
                    static_cast<double>(payload.size());
    ev.cand.reason = "OK";
    ev.eligible = true;
    ev.payload = std::move(payload);
    ev.envelope = std::move(env);
    ev.info.codec_id = entry.descriptor.id;
    ev.info.codec_version = entry.descriptor.version;
    ev.info.config = req.config;
    ev.info.relative_error = err;
    ev.info.payload_bytes = ev.cand.encoded_bytes;
    ev.info.lossless = entry.descriptor.is_lossless;
    return ev;
}

bool better_candidate(double ratio_a, double err_a, uint64_t bytes_a,
                      const std::string & id_a, uint32_t ver_a,
                      double ratio_b, double err_b, uint64_t bytes_b,
                      const std::string & id_b, uint32_t ver_b) {
    if (ratio_a != ratio_b) return ratio_a > ratio_b;
    if (err_a != err_b) return err_a < err_b;
    if (bytes_a != bytes_b) return bytes_a < bytes_b;
    if (id_a != id_b) return id_a < id_b;
    return ver_a < ver_b;
}

const KvCodecEntry * pick_lossless(const KvCodecRegistry & registry,
                                   const KvSelectionPolicy & policy,
                                   const KvCodecEntry * preferred) {
    if (!policy.lossless_fallback_id.empty()) {
        return registry.find(policy.lossless_fallback_id, 0);
    }
    if (preferred != nullptr && !preferred->descriptor.lossless_fallback_id.empty()) {
        const KvCodecEntry * e = registry.find(preferred->descriptor.lossless_fallback_id, 0);
        if (e != nullptr) return e;
    }
    const auto entries = sorted_entries(registry);
    const KvCodecEntry * best = nullptr;
    for (const KvCodecEntry * e : entries) {
        if (!e->descriptor.is_lossless || !e->descriptor.deterministic) continue;
        if (best == nullptr || e->descriptor.id < best->descriptor.id ||
            (e->descriptor.id == best->descriptor.id &&
             e->descriptor.version > best->descriptor.version)) {
            best = e;
        }
    }
    return best;
}

KvCodecStatus failure_status_from_candidates(const std::vector<KvSelectionCandidate> & c) {
    if (c.empty()) return KvCodecStatus::NoEligibleCodec;
    bool any_error = false, any_bit = false, any_byte = false, any_tamper = false;
    bool has_other = false;
    KvCodecStatus first_other = KvCodecStatus::NoEligibleCodec;
    for (const auto & x : c) {
        if (x.eligible) continue;
        if (x.status == KvCodecStatus::ErrorBudgetUnsatisfiable) any_error = true;
        else if (x.status == KvCodecStatus::BitBudgetUnsatisfiable) any_bit = true;
        else if (x.status == KvCodecStatus::ByteBudgetUnsatisfiable) any_byte = true;
        else if (x.status == KvCodecStatus::Tamper ||
                 x.status == KvCodecStatus::ChecksumMismatch ||
                 x.status == KvCodecStatus::ShaMismatch) any_tamper = true;
        else if (!has_other) {
            has_other = true;
            first_other = x.status;
        }
    }
    if (any_error) return KvCodecStatus::ErrorBudgetUnsatisfiable;
    if (any_bit) return KvCodecStatus::BitBudgetUnsatisfiable;
    if (any_byte) return KvCodecStatus::ByteBudgetUnsatisfiable;
    if (any_tamper) return KvCodecStatus::Tamper;
    if (has_other) return first_other;
    return KvCodecStatus::NoEligibleCodec;
}

std::string candidates_canonical(const std::vector<KvSelectionCandidate> & cands) {
    std::string s = "candidates;v=1";
    for (const auto & c : cands) {
        s += "|";
        s += c.codec_id + "@" + std::to_string(c.codec_version);
        s += ":" + std::to_string(static_cast<int>(c.status));
        s += ":" + std::string(c.eligible ? "1" : "0");
        s += ":" + std::to_string(c.encoded_bytes);
        s += ":" + format_error(c.relative_error);
        s += ":" + format_error(c.ratio);
        s += ":" + c.reason;
    }
    return s;
}

void finalize_block_receipt(const KvSelectionPolicy & policy, const KvBlockView & block,
                            KvBlockSelection & sel) {
    std::string s = "kv_codec_selection;v=1;mode=";
    s += kv_selection_mode_name(policy.mode);
    s += ";policy_sha256=" + kv_selection_policy_digest(policy);
    s += ";block_index=" + std::to_string(block.block_index);
    s += ";block_bytes=" + std::to_string(block.size);
    s += ";block_sha256=" +
         sha256_hex(block.data, block.size);
    s += ";status=" + std::to_string(static_cast<int>(sel.status));
    s += ";reason=" + sel.reason;
    s += ";fallback=" + std::string(sel.fallback_used ? "1" : "0");
    s += ";fallback_reason=" + sel.fallback_reason;
    s += ";codec=" + sel.codec_id;
    s += ";codec_version=" + std::to_string(sel.codec_version);
    s += ";config_sha256=" + sha256_hex(sel.config);
    s += ";encoded_bytes=" + std::to_string(sel.encoded_bytes);
    s += ";relative_error=" + format_error(sel.relative_error);
    s += ";ratio=" + format_error(sel.ratio);
    s += ";lossless=" + std::string(sel.lossless ? "1" : "0");
    s += ";envelope_sha256=" +
         (sel.envelope.empty() ? std::string("NODATA:none") : sha256_hex(sel.envelope));
    s += ";candidates_sha256=" + sha256_hex(candidates_canonical(sel.candidates));
    sel.receipt_canonical = s;
    sel.receipt_sha256 = sha256_hex(s);
}

KvBlockSelection failure_selection(const KvSelectionPolicy & policy,
                                   const KvBlockView & block,
                                   KvCodecStatus st,
                                   const std::vector<KvSelectionCandidate> & cands) {
    KvBlockSelection sel;
    sel.block_index = block.block_index;
    sel.status = st;
    sel.reason = kv_codec_status_reason(st);
    sel.candidates = cands;
    finalize_block_receipt(policy, block, sel);
    return sel;
}

KvBlockSelection fallback_or_failure(const KvCodecRegistry & registry,
                                     const KvSelectionPolicy & policy,
                                     const KvBlockView & block,
                                     KvCodecStatus fail_status,
                                     const std::vector<KvSelectionCandidate> & cands,
                                     const KvCodecEntry * preferred_fallback) {
    if (!policy.require_lossless_fallback) {
        return failure_selection(policy, block, fail_status, cands);
    }
    const KvCodecEntry * fb = pick_lossless(registry, policy, preferred_fallback);
    if (fb == nullptr || !fb->descriptor.is_lossless) {
        KvBlockSelection sel = failure_selection(policy, block, KvCodecStatus::NoFallback,
                                                 cands);
        return sel;
    }
    CodecEval ev = eval_codec(registry, *fb, block, policy, false, std::string(), false);
    if (!ev.eligible) {
        KvBlockSelection sel = failure_selection(policy, block, KvCodecStatus::NoFallback,
                                                 cands);
        return sel;
    }
    KvBlockSelection sel;
    sel.block_index = block.block_index;
    sel.status = KvCodecStatus::Ok;
    sel.reason = "OK:lossless-fallback";
    sel.fallback_reason = kv_codec_status_reason(fail_status);
    sel.codec_id = fb->descriptor.id;
    sel.codec_version = fb->descriptor.version;
    sel.config = ev.info.config;
    sel.relative_error = ev.info.relative_error;
    sel.encoded_bytes = ev.cand.encoded_bytes;
    sel.ratio = ev.cand.ratio;
    sel.lossless = true;
    sel.fallback_used = true;
    sel.envelope = std::move(ev.envelope);
    sel.candidates = cands;
    KvSelectionCandidate fc;
    fc.codec_id = fb->descriptor.id;
    fc.codec_version = fb->descriptor.version;
    fc.status = KvCodecStatus::Ok;
    fc.eligible = true;
    fc.relative_error = ev.cand.relative_error;
    fc.encoded_bytes = ev.cand.encoded_bytes;
    fc.ratio = ev.cand.ratio;
    fc.reason = "OK:lossless-fallback";
    sel.candidates.push_back(fc);
    finalize_block_receipt(policy, block, sel);
    return sel;
}

KvCodecStatus validate_block_input(const KvRegistryValidation & rv,
                                   const KvSelectionPolicy & policy,
                                   const KvBlockView & block,
                                   std::string * detail) {
    if (!rv.ok()) {
        if (detail != nullptr) *detail = rv.reason;
        return KvCodecStatus::InvalidConfig;
    }
    std::string preason;
    const KvCodecStatus pv = validate_kv_selection_policy(policy, &preason);
    if (pv != KvCodecStatus::Ok) {
        if (detail != nullptr) *detail = preason;
        return pv;
    }
    if (block.data == nullptr || block.size == 0) {
        if (detail != nullptr) *detail = "block has no data";
        return KvCodecStatus::InvalidArgument;
    }
    return KvCodecStatus::Ok;
}

} // namespace

// -----------------------------------------------------------------------------
// Single-block selection
// -----------------------------------------------------------------------------

KvBlockSelection select_kv_codec(const KvCodecRegistry & registry,
                                 const KvSelectionPolicy & policy,
                                 const KvBlockView & block) {
    const KvRegistryValidation rv = registry.validate();
    std::string detail;
    const KvCodecStatus iv = validate_block_input(rv, policy, block, &detail);
    if (iv != KvCodecStatus::Ok) {
        if (iv == KvCodecStatus::InvalidArgument) {
            return failure_selection(policy, block, iv, {});
        }
        return failure_selection(policy, block, iv, {});
    }

    const auto entries = sorted_entries(registry);
    std::vector<CodecEval> evals;
    evals.reserve(entries.size());
    for (const KvCodecEntry * e : entries) {
        if (policy.mode == KvSelectionMode::FixedCodec) {
            const KvCodecEntry * target =
                registry.find(policy.fixed_codec_id, policy.fixed_codec_version);
            if (target == nullptr || e != target) continue;
        }
        evals.push_back(eval_codec(registry, *e, block, policy, true, std::string(), false));
    }
    std::vector<KvSelectionCandidate> cands;
    cands.reserve(evals.size());
    for (const auto & ev : evals) cands.push_back(ev.cand);

    if (policy.mode == KvSelectionMode::FixedCodec &&
        registry.find(policy.fixed_codec_id, policy.fixed_codec_version) == nullptr) {
        return failure_selection(policy, block, KvCodecStatus::NotFound, cands);
    }

    const CodecEval * best = nullptr;
    for (const auto & ev : evals) {
        if (!ev.eligible) continue;
        if (best == nullptr ||
            better_candidate(ev.cand.ratio, ev.cand.relative_error,
                             ev.cand.encoded_bytes, ev.cand.codec_id,
                             ev.cand.codec_version,
                             best->cand.ratio, best->cand.relative_error,
                             best->cand.encoded_bytes, best->cand.codec_id,
                             best->cand.codec_version)) {
            best = &ev;
        }
    }
    if (best == nullptr) {
        const KvCodecStatus fs = failure_status_from_candidates(cands);
        const KvCodecEntry * pref = nullptr;
        if (policy.mode == KvSelectionMode::FixedCodec) {
            pref = registry.find(policy.fixed_codec_id, policy.fixed_codec_version);
        }
        return fallback_or_failure(registry, policy, block, fs, cands, pref);
    }
    KvBlockSelection sel;
    sel.block_index = block.block_index;
    sel.status = KvCodecStatus::Ok;
    sel.reason = "OK";
    sel.codec_id = best->cand.codec_id;
    sel.codec_version = best->cand.codec_version;
    sel.config = best->info.config;
    sel.relative_error = best->info.relative_error;
    sel.encoded_bytes = best->cand.encoded_bytes;
    sel.ratio = best->cand.ratio;
    sel.lossless = best->info.lossless;
    sel.envelope = best->envelope;
    sel.candidates = cands;
    finalize_block_receipt(policy, block, sel);
    return sel;
}

// -----------------------------------------------------------------------------
// Multi-block selection (per-block, global-uniform, fixed-codec controls)
// -----------------------------------------------------------------------------

KvSelectionResult select_kv_codecs(const KvCodecRegistry & registry,
                                   const KvSelectionPolicy & policy,
                                   const std::vector<KvBlockView> & blocks) {
    KvSelectionResult result;
    if (blocks.empty()) {
        result.status = KvCodecStatus::InvalidArgument;
        result.reason = kv_codec_status_reason(result.status);
        result.receipt_canonical =
            "kv_codec_selection_batch;v=1;mode=" +
            std::string(kv_selection_mode_name(policy.mode)) +
            ";policy_sha256=" + kv_selection_policy_digest(policy) +
            ";blocks=0;status=" +
            std::to_string(static_cast<int>(result.status)) + ";reason=" + result.reason;
        result.receipt_sha256 = sha256_hex(result.receipt_canonical);
        return result;
    }
    if (policy.mode == KvSelectionMode::PerBlock) {
        result.blocks.reserve(blocks.size());
        bool any_fail = false;
        for (const auto & b : blocks) {
            KvBlockSelection sel = select_kv_codec(registry, policy, b);
            if (sel.status != KvCodecStatus::Ok) {
                any_fail = true;
                if (result.status == KvCodecStatus::Ok) {
                    result.status = sel.status;
                    result.reason = sel.reason;
                }
            }
            result.blocks.push_back(std::move(sel));
        }
        if (!any_fail) {
            result.status = KvCodecStatus::Ok;
            result.reason = "OK";
        }
    } else {
        const KvRegistryValidation rv = registry.validate();
        std::string detail;
        const KvCodecStatus iv =
            validate_block_input(rv, policy, blocks.front(), &detail);
        if (iv != KvCodecStatus::Ok) {
            result.status = iv;
            result.reason = detail.empty() ? kv_codec_status_reason(iv) : detail;
            for (const auto & b : blocks) {
                result.blocks.push_back(failure_selection(policy, b, result.status, {}));
            }
        } else {
            bool all_blocks_valid = true;
            for (const auto & b : blocks) {
                if (b.data == nullptr || b.size == 0) {
                    all_blocks_valid = false;
                    break;
                }
            }
            if (!all_blocks_valid) {
                result.status = KvCodecStatus::InvalidArgument;
                result.reason = kv_codec_status_reason(result.status);
                for (const auto & b : blocks) {
                    result.blocks.push_back(
                        failure_selection(policy, b, result.status, {}));
                }
            } else {
                auto entries = sorted_entries(registry);
                if (policy.mode == KvSelectionMode::FixedCodec) {
                    const KvCodecEntry * target =
                        registry.find(policy.fixed_codec_id, policy.fixed_codec_version);
                    std::vector<const KvCodecEntry *> filtered;
                    if (target != nullptr) filtered.push_back(target);
                    entries.swap(filtered);
                    if (entries.empty()) {
                        result.status = KvCodecStatus::NotFound;
                        result.reason = kv_codec_status_reason(result.status);
                        for (const auto & b : blocks) {
                            result.blocks.push_back(failure_selection(
                                policy, b, result.status, {}));
                        }
                        goto finalize_result;
                    }
                }
                {
                    const size_t ncodecs = entries.size();
                    const size_t nblocks = blocks.size();
                    std::vector<std::vector<CodecEval>> matrix(
                        ncodecs, std::vector<CodecEval>(nblocks));
                    for (size_t ci = 0; ci < ncodecs; ++ci) {
                        for (size_t bi = 0; bi < nblocks; ++bi) {
                            matrix[ci][bi] = eval_codec(registry, *entries[ci],
                                                        blocks[bi], policy, true,
                                                        std::string(), false);
                        }
                    }
                    // Choose one codec across all blocks (uniform aggregate).
                    size_t best_ci = ncodecs;
                    double best_ratio = 0.0;
                    double best_err = 0.0;
                    uint64_t best_bytes = 0;
                    for (size_t ci = 0; ci < ncodecs; ++ci) {
                        bool all_ok = true;
                        double sum_in = 0.0;
                        double sum_out = 0.0;
                        double max_err = 0.0;
                        uint64_t total_bytes = 0;
                        for (size_t bi = 0; bi < nblocks; ++bi) {
                            const CodecEval & ev = matrix[ci][bi];
                            if (!ev.eligible) {
                                all_ok = false;
                                break;
                            }
                            sum_in += static_cast<double>(blocks[bi].size);
                            sum_out += static_cast<double>(ev.cand.encoded_bytes);
                            total_bytes += ev.cand.encoded_bytes;
                            if (ev.cand.relative_error > max_err) {
                                max_err = ev.cand.relative_error;
                            }
                        }
                        if (!all_ok || sum_out <= 0.0) continue;
                        const double ratio = sum_in / sum_out;
                        if (best_ci == ncodecs ||
                            better_candidate(ratio, max_err, total_bytes,
                                             entries[ci]->descriptor.id,
                                             entries[ci]->descriptor.version,
                                             best_ratio, best_err, best_bytes,
                                             entries[best_ci]->descriptor.id,
                                             entries[best_ci]->descriptor.version)) {
                            best_ci = ci;
                            best_ratio = ratio;
                            best_err = max_err;
                            best_bytes = total_bytes;
                        }
                    }

                    if (best_ci == ncodecs) {
                        // Global failure: attempt one uniform lossless fallback.
                        KvCodecStatus fs = KvCodecStatus::NoEligibleCodec;
                        {
                            std::vector<KvSelectionCandidate> allc;
                            for (size_t ci = 0; ci < ncodecs; ++ci) {
                                for (size_t bi = 0; bi < nblocks; ++bi) {
                                    allc.push_back(matrix[ci][bi].cand);
                                }
                            }
                            fs = failure_status_from_candidates(allc);
                        }
                        if (policy.require_lossless_fallback) {
                            const KvCodecEntry * fb =
                                pick_lossless(registry, policy, nullptr);
                            bool fb_ok = fb != nullptr && fb->descriptor.is_lossless;
                            std::vector<CodecEval> fb_evals(nblocks);
                            if (fb_ok) {
                                for (size_t bi = 0; bi < nblocks; ++bi) {
                                    fb_evals[bi] = eval_codec(registry, *fb, blocks[bi],
                                                              policy, false,
                                                              std::string(), false);
                                    if (!fb_evals[bi].eligible) {
                                        fb_ok = false;
                                        break;
                                    }
                                }
                            }
                            if (fb_ok) {
                                for (size_t bi = 0; bi < nblocks; ++bi) {
                                    std::vector<KvSelectionCandidate> bc;
                                    for (size_t ci = 0; ci < ncodecs; ++ci) {
                                        bc.push_back(matrix[ci][bi].cand);
                                    }
                                    KvBlockSelection sel;
                                    sel.block_index = blocks[bi].block_index;
                                    sel.status = KvCodecStatus::Ok;
                                    sel.reason = "OK:lossless-fallback";
                                    sel.fallback_reason =
                                        kv_codec_status_reason(fs);
                                    sel.codec_id = fb->descriptor.id;
                                    sel.codec_version = fb->descriptor.version;
                                    sel.config = fb_evals[bi].info.config;
                                    sel.relative_error =
                                        fb_evals[bi].info.relative_error;
                                    sel.encoded_bytes =
                                        fb_evals[bi].cand.encoded_bytes;
                                    sel.ratio = fb_evals[bi].cand.ratio;
                                    sel.lossless = true;
                                    sel.fallback_used = true;
                                    sel.envelope = fb_evals[bi].envelope;
                                    sel.candidates = bc;
                                    KvSelectionCandidate fc;
                                    fc.codec_id = fb->descriptor.id;
                                    fc.codec_version = fb->descriptor.version;
                                    fc.status = KvCodecStatus::Ok;
                                    fc.eligible = true;
                                    fc.relative_error =
                                        fb_evals[bi].cand.relative_error;
                                    fc.encoded_bytes =
                                        fb_evals[bi].cand.encoded_bytes;
                                    fc.ratio = fb_evals[bi].cand.ratio;
                                    fc.reason = "OK:lossless-fallback";
                                    sel.candidates.push_back(fc);
                                    finalize_block_receipt(policy, blocks[bi], sel);
                                    result.blocks.push_back(std::move(sel));
                                }
                                result.status = KvCodecStatus::Ok;
                                result.reason = "OK:lossless-fallback";
                            } else {
                                result.status = KvCodecStatus::NoFallback;
                                result.reason = kv_codec_status_reason(result.status);
                                for (size_t bi = 0; bi < nblocks; ++bi) {
                                    std::vector<KvSelectionCandidate> bc;
                                    for (size_t ci = 0; ci < ncodecs; ++ci) {
                                        bc.push_back(matrix[ci][bi].cand);
                                    }
                                    result.blocks.push_back(failure_selection(
                                        policy, blocks[bi], result.status, bc));
                                }
                            }
                        } else {
                            result.status = fs;
                            result.reason = kv_codec_status_reason(fs);
                            for (size_t bi = 0; bi < nblocks; ++bi) {
                                std::vector<KvSelectionCandidate> bc;
                                for (size_t ci = 0; ci < ncodecs; ++ci) {
                                    bc.push_back(matrix[ci][bi].cand);
                                }
                                result.blocks.push_back(failure_selection(
                                    policy, blocks[bi], fs, bc));
                            }
                        }
                    } else {
                        result.status = KvCodecStatus::Ok;
                        result.reason = "OK";
                        for (size_t bi = 0; bi < nblocks; ++bi) {
                            std::vector<KvSelectionCandidate> bc;
                            for (size_t ci = 0; ci < ncodecs; ++ci) {
                                bc.push_back(matrix[ci][bi].cand);
                            }
                            const CodecEval & ev = matrix[best_ci][bi];
                            KvBlockSelection sel;
                            sel.block_index = blocks[bi].block_index;
                            sel.status = KvCodecStatus::Ok;
                            sel.reason = "OK";
                            sel.codec_id = ev.info.codec_id;
                            sel.codec_version = ev.info.codec_version;
                            sel.config = ev.info.config;
                            sel.relative_error = ev.info.relative_error;
                            sel.encoded_bytes = ev.cand.encoded_bytes;
                            sel.ratio = ev.cand.ratio;
                            sel.lossless = ev.info.lossless;
                            sel.envelope = ev.envelope;
                            sel.candidates = bc;
                            finalize_block_receipt(policy, blocks[bi], sel);
                            result.blocks.push_back(std::move(sel));
                        }
                    }
                }
            }
        }
    }

finalize_result:
    std::string rs = "kv_codec_selection_batch;v=1;mode=";
    rs += kv_selection_mode_name(policy.mode);
    rs += ";policy_sha256=" + kv_selection_policy_digest(policy);
    rs += ";blocks=" + std::to_string(blocks.size());
    rs += ";status=" + std::to_string(static_cast<int>(result.status));
    rs += ";reason=" + result.reason;
    std::string block_digests;
    for (const auto & b : result.blocks) {
        block_digests += b.receipt_sha256 + "\n";
    }
    rs += ";block_receipts_sha256=" + sha256_hex(block_digests);
    result.receipt_canonical = rs;
    result.receipt_sha256 = sha256_hex(rs);
    return result;
}

} // namespace kvcodec
} // namespace cyber_llama
