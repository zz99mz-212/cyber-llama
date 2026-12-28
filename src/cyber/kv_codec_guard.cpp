// Clean-room deterministic safe envelope / guard / quarantine layer for
// compressed KV codecs (R220). Classical CPU code only; no quantum claims.

#include "cyber_llama/kv_codec_guard.hpp"

#include <cmath>
#include <cstring>
#include <limits>
#include <utility>

namespace cyber_llama {
namespace kvguard {

// -----------------------------------------------------------------------------
// SHA-256 (FIPS 180-4) and FNV-1a 64
// -----------------------------------------------------------------------------

namespace {

inline uint32_t rotr32(uint32_t x, uint32_t n) {
    return (x >> n) | (x << (32u - n));
}

const uint32_t kSha256K[64] = {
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

void sha256_compress(uint32_t state[8], const uint8_t block[64]) {
    uint32_t w[64];
    for (uint32_t i = 0; i < 16; ++i) {
        w[i] = (static_cast<uint32_t>(block[4 * i]) << 24)
             | (static_cast<uint32_t>(block[4 * i + 1]) << 16)
             | (static_cast<uint32_t>(block[4 * i + 2]) << 8)
             |  static_cast<uint32_t>(block[4 * i + 3]);
    }
    for (uint32_t i = 16; i < 64; ++i) {
        const uint32_t s0 = rotr32(w[i - 15], 7) ^ rotr32(w[i - 15], 18) ^ (w[i - 15] >> 3);
        const uint32_t s1 = rotr32(w[i - 2], 17) ^ rotr32(w[i - 2], 19) ^ (w[i - 2] >> 10);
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

    for (uint32_t i = 0; i < 64; ++i) {
        const uint32_t s1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
        const uint32_t ch = (e & f) ^ ((~e) & g);
        const uint32_t t1 = h + s1 + ch + kSha256K[i] + w[i];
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

class Sha256 {
public:
    Sha256() {
        state_[0] = 0x6a09e667u;
        state_[1] = 0xbb67ae85u;
        state_[2] = 0x3c6ef372u;
        state_[3] = 0xa54ff53au;
        state_[4] = 0x510e527fu;
        state_[5] = 0x9b05688cu;
        state_[6] = 0x1f83d9abu;
        state_[7] = 0x5be0cd19u;
    }

    void update(const uint8_t * data, size_t len) {
        if (data == nullptr || len == 0) {
            return;
        }
        total_bytes_ += static_cast<uint64_t>(len);
        size_t i = 0;
        while (i < len) {
            size_t take = len - i;
            const size_t room = 64 - buffer_len_;
            if (take > room) {
                take = room;
            }
            std::memcpy(buffer_ + buffer_len_, data + i, take);
            buffer_len_ += take;
            i += take;
            if (buffer_len_ == 64) {
                sha256_compress(state_, buffer_);
                buffer_len_ = 0;
            }
        }
    }

    void final(uint8_t out[32]) {
        const uint64_t bits = total_bytes_ * 8u;
        uint8_t block[128];
        std::memcpy(block, buffer_, buffer_len_);
        block[buffer_len_] = 0x80u;
        const size_t pad_len = buffer_len_ < 56 ? 64 : 128;
        std::memset(block + buffer_len_ + 1, 0, pad_len - buffer_len_ - 1);
        for (size_t i = 0; i < 8; ++i) {
            block[pad_len - 1 - i] = static_cast<uint8_t>((bits >> (8 * i)) & 0xffu);
        }
        sha256_compress(state_, block);
        if (pad_len == 128) {
            sha256_compress(state_, block + 64);
        }
        for (size_t i = 0; i < 8; ++i) {
            out[4 * i]     = static_cast<uint8_t>((state_[i] >> 24) & 0xffu);
            out[4 * i + 1] = static_cast<uint8_t>((state_[i] >> 16) & 0xffu);
            out[4 * i + 2] = static_cast<uint8_t>((state_[i] >> 8) & 0xffu);
            out[4 * i + 3] = static_cast<uint8_t>(state_[i] & 0xffu);
        }
    }

private:
    uint32_t state_[8];
    uint8_t  buffer_[64];
    size_t   buffer_len_ = 0;
    uint64_t total_bytes_ = 0;
};

uint64_t fnv1a64_update(uint64_t hash, const void * data, size_t len) {
    const uint8_t * bytes = static_cast<const uint8_t *>(data);
    for (size_t i = 0; i < len; ++i) {
        hash ^= static_cast<uint64_t>(bytes[i]);
        hash *= 1099511628211ull;
    }
    return hash;
}

constexpr uint64_t kFnvOffsetBasis = 14695981039346656037ull;

// Little-endian readers/writers.
uint16_t read_u16(const uint8_t * p) {
    return static_cast<uint16_t>(p[0]) | static_cast<uint16_t>(p[1] << 8);
}
uint32_t read_u32(const uint8_t * p) {
    return static_cast<uint32_t>(p[0])
         | (static_cast<uint32_t>(p[1]) << 8)
         | (static_cast<uint32_t>(p[2]) << 16)
         | (static_cast<uint32_t>(p[3]) << 24);
}
uint64_t read_u64(const uint8_t * p) {
    uint64_t v = 0;
    for (uint32_t i = 0; i < 8; ++i) {
        v |= static_cast<uint64_t>(p[i]) << (8 * i);
    }
    return v;
}
void write_u16(uint8_t * p, uint16_t v) {
    p[0] = static_cast<uint8_t>(v & 0xffu);
    p[1] = static_cast<uint8_t>((v >> 8) & 0xffu);
}
void write_u32(uint8_t * p, uint32_t v) {
    for (uint32_t i = 0; i < 4; ++i) {
        p[i] = static_cast<uint8_t>((v >> (8 * i)) & 0xffu);
    }
}
void write_u64(uint8_t * p, uint64_t v) {
    for (uint32_t i = 0; i < 8; ++i) {
        p[i] = static_cast<uint8_t>((v >> (8 * i)) & 0xffu);
    }
}

bool add_overflow(uint64_t a, uint64_t b, uint64_t & out) {
    if (a > std::numeric_limits<uint64_t>::max() - b) {
        return true;
    }
    out = a + b;
    return false;
}

bool mul_overflow(uint64_t a, uint64_t b, uint64_t & out) {
    if (a != 0 && b > std::numeric_limits<uint64_t>::max() / a) {
        return true;
    }
    out = a * b;
    return false;
}

bool constant_time_equal(const uint8_t * a, const uint8_t * b, size_t len) {
    uint8_t diff = 0;
    for (size_t i = 0; i < len; ++i) {
        diff |= static_cast<uint8_t>(a[i] ^ b[i]);
    }
    return diff == 0;
}

double bits_to_double(uint64_t bits) {
    double value = 0.0;
    static_assert(sizeof(value) == sizeof(bits), "double must be 64-bit");
    std::memcpy(&value, &bits, sizeof(value));
    return value;
}

uint64_t double_to_bits(double value) {
    uint64_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    return bits;
}

std::string json_escape(const std::string & value) {
    std::string out;
    out.reserve(value.size() + 8);
    for (const char raw : value) {
        const unsigned char c = static_cast<unsigned char>(raw);
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20u) {
                    static const char hex[] = "0123456789abcdef";
                    out += "\\u00";
                    out += hex[(c >> 4) & 0x0fu];
                    out += hex[c & 0x0fu];
                } else {
                    out += static_cast<char>(c);
                }
                break;
        }
    }
    return out;
}

std::string u64_text(uint64_t value) {
    return std::to_string(value);
}

bool is_ascii_space(unsigned char c) {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\v' || c == '\f';
}

bool valid_component(const std::string & value) {
    if (value.empty() || value.size() > 128) {
        return false;
    }
    for (const char raw : value) {
        const unsigned char c = static_cast<unsigned char>(raw);
        if (c < 0x21u || c == 0x7fu || c == '/' || is_ascii_space(c)) {
            return false;
        }
    }
    return true;
}

bool key_char(unsigned char c) {
    return (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '_' || c == '.' || c == '-';
}

bool canonical_codec_id(const std::string & id) {
    if (id.empty()) {
        return false;
    }
    const unsigned char first = static_cast<unsigned char>(id[0]);
    if (!((first >= 'a' && first <= 'z') || (first >= '0' && first <= '9'))) {
        return false;
    }
    for (const char raw : id) {
        const unsigned char c = static_cast<unsigned char>(raw);
        if (!key_char(c)) {
            return false;
        }
    }
    return true;
}

// Canonical config is "k=v" pairs separated by ';', keys strictly ascending,
// no duplicates, no whitespace/control characters, no '=' inside a value.
bool canonical_config(const std::string & config) {
    if (config.empty()) {
        return true;
    }
    std::string previous_key;
    size_t start = 0;
    while (start <= config.size()) {
        size_t end = config.find(';', start);
        if (end == std::string::npos) {
            end = config.size();
        }
        if (end == start) {
            return false;
        }
        const std::string part = config.substr(start, end - start);
        const size_t eq = part.find('=');
        if (eq == std::string::npos || eq == 0 || eq + 1 >= part.size()) {
            return false;
        }
        if (part.find('=', eq + 1) != std::string::npos) {
            return false;
        }
        const std::string key = part.substr(0, eq);
        const std::string value = part.substr(eq + 1);
        for (const char raw : key) {
            if (!key_char(static_cast<unsigned char>(raw))) {
                return false;
            }
        }
        for (const char raw : value) {
            const unsigned char c = static_cast<unsigned char>(raw);
            if (c < 0x21u || c > 0x7eu || c == ';' || c == '=') {
                return false;
            }
        }
        if (!previous_key.empty() && !(previous_key < key)) {
            return false;
        }
        previous_key = key;
        if (end == config.size()) {
            break;
        }
        start = end + 1;
    }
    return true;
}

bool codec_allowed(const std::vector<std::string> & allowed, const std::string & id) {
    for (const std::string & candidate : allowed) {
        if (candidate == id) {
            return true;
        }
    }
    return false;
}

std::string make_receipt(bool accepted, uint32_t blocks, const std::string & codec,
                         const std::string & config_sha, const std::string & envelope_sha,
                         uint64_t output_bytes, uint64_t owner, uint64_t payload_bytes,
                         const std::string & reason, uint64_t rights,
                         uint64_t session, int32_t status) {
    std::string out;
    out += "{\"accepted\":";
    out += accepted ? "true" : "false";
    out += ",\"blocks\":" + u64_text(blocks);
    out += ",\"codec\":\"" + json_escape(codec) + "\"";
    out += ",\"config_sha256\":\"" + config_sha + "\"";
    out += ",\"envelope_sha256\":\"" + envelope_sha + "\"";
    out += ",\"output_bytes\":" + u64_text(output_bytes);
    out += ",\"owner_tag\":" + u64_text(owner);
    out += ",\"payload_bytes\":" + u64_text(payload_bytes);
    out += ",\"reason\":\"" + json_escape(reason) + "\"";
    out += ",\"rights\":" + u64_text(rights);
    out += ",\"session_id\":" + u64_text(session);
    out += ",\"status\":" + std::to_string(status);
    out += "}";
    return out;
}

} // namespace

void sha256_bytes(const uint8_t * data, size_t len, uint8_t out[32]) {
    Sha256 hasher;
    hasher.update(data, len);
    hasher.final(out);
}

std::string hex_digest(const uint8_t digest[32]) {
    static const char kHex[] = "0123456789abcdef";
    std::string out(64, '0');
    for (size_t i = 0; i < 32; ++i) {
        out[2 * i]     = kHex[(digest[i] >> 4) & 0x0fu];
        out[2 * i + 1] = kHex[digest[i] & 0x0fu];
    }
    return out;
}

std::string sha256_hex(const void * data, size_t len) {
    uint8_t digest[32];
    sha256_bytes(static_cast<const uint8_t *>(data), len, digest);
    return hex_digest(digest);
}

uint64_t fnv1a64(const void * data, size_t len) {
    return fnv1a64_update(kFnvOffsetBasis, data, len);
}

// -----------------------------------------------------------------------------
// Ownership and rights
// -----------------------------------------------------------------------------

std::string OwnerKey::canonical() const {
    return tenant + "/" + session;
}

bool OwnerKey::operator==(const OwnerKey & other) const {
    return tenant == other.tenant && session == other.session;
}

uint64_t owner_tag(const OwnerKey & owner) {
    uint8_t digest[32];
    const std::string canonical = owner.canonical();
    sha256_bytes(reinterpret_cast<const uint8_t *>(canonical.data()), canonical.size(), digest);
    uint64_t tag = 0;
    for (size_t i = 0; i < 8; ++i) {
        tag = (tag << 8) | static_cast<uint64_t>(digest[i]);
    }
    return tag;
}

bool validate_owner_key(const OwnerKey & owner, std::string * reason) {
    if (!valid_component(owner.tenant)) {
        if (reason != nullptr) {
            *reason = "RED:invalid-owner-tenant";
        }
        return false;
    }
    if (!valid_component(owner.session)) {
        if (reason != nullptr) {
            *reason = "RED:invalid-owner-session";
        }
        return false;
    }
    if (reason != nullptr) {
        *reason = "OK";
    }
    return true;
}

const char * right_name(uint64_t right) noexcept {
    switch (right) {
        case kRightRead:   return "read";
        case kRightDecode: return "decode";
        case kRightExport: return "export";
        case kRightTrain:  return "train";
        default:           return "unknown";
    }
}

// -----------------------------------------------------------------------------
// Typed reasons
// -----------------------------------------------------------------------------

const char * guard_code_reason(GuardCode code) noexcept {
    switch (code) {
        case GuardCode::Ok:                  return "OK";
        case GuardCode::InvalidArgument:     return "RED:invalid-argument";
        case GuardCode::BadMagic:            return "RED:bad-magic";
        case GuardCode::UnsupportedVersion:  return "RED:unsupported-version";
        case GuardCode::Truncated:           return "RED:truncated";
        case GuardCode::TrailingBytes:       return "RED:trailing-bytes";
        case GuardCode::LengthMismatch:       return "RED:length-mismatch";
        case GuardCode::EnvelopeTooLarge:    return "RED:envelope-too-large";
        case GuardCode::ChecksumMismatch:    return "RED:checksum-mismatch";
        case GuardCode::ShaMismatch:         return "RED:sha-mismatch";
        case GuardCode::NonCanonical:        return "RED:non-canonical";
        case GuardCode::ConfigInvalid:       return "RED:config-invalid";
        case GuardCode::CodecNotAllowed:     return "RED:codec-not-allowed";
        case GuardCode::UnknownCodec:        return "NODATA:unknown-codec";
        case GuardCode::ExpansionBomb:       return "RED:expansion-bomb";
        case GuardCode::OutputCapExceeded:   return "RED:output-cap-exceeded";
        case GuardCode::OutputDimExceeded:   return "RED:output-dim-exceeded";
        case GuardCode::OutputCountExceeded: return "RED:output-count-exceeded";
        case GuardCode::BlockCountExceeded:  return "RED:block-count-exceeded";
        case GuardCode::AllocationOverflow:  return "RED:allocation-overflow";
        case GuardCode::BlockCountMismatch:  return "RED:block-count-mismatch";
        case GuardCode::BlockLengthInvalid:  return "RED:block-length-invalid";
        case GuardCode::NonFiniteError:      return "RED:non-finite-error";
        case GuardCode::ErrorBoundExceeded:  return "RED:error-bound-exceeded";
        case GuardCode::DimMismatch:         return "RED:dim-mismatch";
        case GuardCode::UnauthorizedSession: return "RED:unauthorized-session";
        case GuardCode::RightsDenied:        return "RED:rights-denied";
        case GuardCode::ReplayDetected:      return "RED:replay-detected";
        case GuardCode::DuplicateEnvelope:   return "RED:duplicate-envelope";
    }
    return "RED:unknown-code";
}

bool guard_ok(GuardCode code) noexcept {
    return code == GuardCode::Ok;
}

bool guard_is_nodata(GuardCode code) noexcept {
    const char * reason = guard_code_reason(code);
    return std::strncmp(reason, "NODATA:", 7) == 0;
}

// -----------------------------------------------------------------------------
// Metrics
// -----------------------------------------------------------------------------

std::string GuardMetrics::canonical() const {
    std::string out;
    out += "{\"accepted\":" + u64_text(accepted);
    out += ",\"duplicate_rejected\":" + u64_text(duplicate_rejected);
    out += ",\"inspected\":" + u64_text(inspected);
    out += ",\"integrity_rejected\":" + u64_text(integrity_rejected);
    out += ",\"quarantined\":" + u64_text(quarantined);
    out += ",\"rejected\":" + u64_text(rejected);
    out += ",\"replay_rejected\":" + u64_text(replay_rejected);
    out += ",\"unauthorized_rejected\":" + u64_text(unauthorized_rejected);
    out += "}";
    return out;
}

std::string GuardMetrics::sha256() const {
    const std::string text = canonical();
    return sha256_hex(text.data(), text.size());
}

// -----------------------------------------------------------------------------
// Guard
// -----------------------------------------------------------------------------

namespace {

constexpr size_t kOffMagic       = 0;
constexpr size_t kOffVersion     = 4;
constexpr size_t kOffFlags       = 6;
constexpr size_t kOffCodecLen    = 8;
constexpr size_t kOffConfigLen   = 12;
constexpr size_t kOffMetaLen     = 16;
constexpr size_t kOffBlockCount  = 20;
constexpr size_t kOffOutputDim   = 24;
constexpr size_t kOffReserved0   = 28;
constexpr size_t kOffPayloadLen  = 32;
constexpr size_t kOffOutputLen   = 40;
constexpr size_t kOffOwnerTag    = 48;
constexpr size_t kOffSessionId   = 56;
constexpr size_t kOffNonce       = 64;
constexpr size_t kOffRights      = 72;
constexpr size_t kOffChecksum    = 80;
constexpr size_t kOffSha         = 88;
constexpr size_t kOffReserved1   = 120;

constexpr uint8_t kMagic[4] = {'K', 'V', 'G', '1'};

bool is_integrity_code(GuardCode code) {
    switch (code) {
        case GuardCode::BadMagic:
        case GuardCode::UnsupportedVersion:
        case GuardCode::Truncated:
        case GuardCode::TrailingBytes:
        case GuardCode::LengthMismatch:
        case GuardCode::EnvelopeTooLarge:
        case GuardCode::ChecksumMismatch:
        case GuardCode::ShaMismatch:
        case GuardCode::NonCanonical:
        case GuardCode::ConfigInvalid:
            return true;
        default:
            return false;
    }
}

} // namespace

KvCodecGuard::KvCodecGuard(GuardPolicy policy) : policy_(std::move(policy)) {}

GuardResult KvCodecGuard::reject(GuardCode code, const uint8_t * data, size_t len,
                                 uint64_t session_id, const std::string & envelope_sha) {
    GuardResult result;
    result.code = code;
    result.reason = guard_code_reason(code);
    result.quarantined = true;
    result.session_id = session_id;
    result.envelope_sha256 = envelope_sha;
    if (result.envelope_sha256.empty() && data != nullptr && len > 0) {
        result.envelope_sha256 = sha256_hex(data, len);
    }

    const std::string config_sha = sha256_hex("", 0);
    result.receipt_canonical = make_receipt(
        false, 0, "", config_sha, result.envelope_sha256, 0, 0, 0,
        result.reason, 0, session_id, static_cast<int32_t>(code));
    result.receipt_sha256 = sha256_hex(result.receipt_canonical.data(),
                                             result.receipt_canonical.size());

    ++metrics_.rejected;
    ++metrics_.quarantined;
    if (is_integrity_code(code)) {
        ++metrics_.integrity_rejected;
    } else if (code == GuardCode::ReplayDetected) {
        ++metrics_.replay_rejected;
    } else if (code == GuardCode::DuplicateEnvelope) {
        ++metrics_.duplicate_rejected;
    } else if (code == GuardCode::UnauthorizedSession || code == GuardCode::RightsDenied) {
        ++metrics_.unauthorized_rejected;
    }

    if (policy_.max_quarantine_entries > 0) {
        while (quarantine_.size() >= policy_.max_quarantine_entries) {
            quarantine_.pop_front();
        }
        QuarantineRecord record;
        record.sequence = ++quarantine_sequence_;
        record.code = code;
        record.reason = result.reason;
        record.envelope_sha256 = result.envelope_sha256;
        record.envelope_bytes = static_cast<uint64_t>(len);
        record.session_id = session_id;
        record.receipt_sha256 = result.receipt_sha256;
        quarantine_.push_back(std::move(record));
    }
    return result;
}

bool KvCodecGuard::ledger_contains(uint64_t session_id, uint64_t nonce,
                                   const std::string & digest, GuardCode * hit) const {
    for (const ReplayEntry & entry : replay_) {
        if (entry.digest == digest && policy_.enforce_duplicate) {
            *hit = GuardCode::DuplicateEnvelope;
            return true;
        }
        if (entry.session_id == session_id && entry.nonce == nonce && policy_.enforce_replay) {
            *hit = GuardCode::ReplayDetected;
            return true;
        }
    }
    return false;
}

void KvCodecGuard::record_replay(uint64_t session_id, uint64_t nonce,
                                 const std::string & digest) {
    if (!policy_.enforce_replay && !policy_.enforce_duplicate) {
        return;
    }
    if (policy_.max_replay_entries == 0) {
        return;
    }
    while (replay_.size() >= policy_.max_replay_entries) {
        replay_.pop_front();
    }
    ReplayEntry entry;
    entry.session_id = session_id;
    entry.nonce = nonce;
    entry.digest = digest;
    replay_.push_back(std::move(entry));
}

void KvCodecGuard::finalize_accept(GuardResult & result) {
    ++metrics_.accepted;
    record_replay(result.session_id, result.nonce, result.envelope_sha256);
    result.receipt_canonical = make_receipt(
        true, result.block_count, result.codec_id, sha256_hex(result.config.data(), result.config.size()),
        result.envelope_sha256, result.output_bytes, result.owner_tag,
        result.payload_bytes, result.reason, result.rights, result.session_id,
        static_cast<int32_t>(GuardCode::Ok));
    result.receipt_sha256 = sha256_hex(result.receipt_canonical.data(),
                                             result.receipt_canonical.size());
}

GuardResult KvCodecGuard::inspect(const std::vector<uint8_t> & envelope,
                                  const GuardContext & context) {
    return inspect(envelope.data(), envelope.size(), context);
}

GuardResult KvCodecGuard::inspect(const uint8_t * data, size_t len,
                                  const GuardContext & context) {
    ++metrics_.inspected;
    const GuardLimits & limits = policy_.limits;

    if (!std::isfinite(limits.max_relative_error) || limits.max_relative_error < 0.0) {
        return reject(GuardCode::InvalidArgument, data, len, context.session_id, "");
    }
    if (data == nullptr && len > 0) {
        return reject(GuardCode::InvalidArgument, nullptr, 0, context.session_id, "");
    }
    if (len == 0) {
        return reject(GuardCode::Truncated, data, len, context.session_id, "");
    }
    if (static_cast<uint64_t>(len) > limits.max_envelope_bytes) {
        return reject(GuardCode::EnvelopeTooLarge, data, len, context.session_id, "");
    }
    if (len < kEnvelopeHeaderBytes) {
        return reject(GuardCode::Truncated, data, len, context.session_id, "");
    }
    if (std::memcmp(data + kOffMagic, kMagic, sizeof(kMagic)) != 0) {
        return reject(GuardCode::BadMagic, data, len, context.session_id, "");
    }
    if (read_u16(data + kOffVersion) != kEnvelopeVersion) {
        return reject(GuardCode::UnsupportedVersion, data, len, context.session_id, "");
    }
    if (read_u16(data + kOffFlags) != 0 || read_u32(data + kOffReserved0) != 0
            || read_u32(data + kOffReserved1) != 0
            || read_u32(data + kOffReserved1 + 4) != 0) {
        return reject(GuardCode::NonCanonical, data, len, context.session_id, "");
    }

    const uint64_t codec_len   = read_u32(data + kOffCodecLen);
    const uint64_t config_len  = read_u32(data + kOffConfigLen);
    const uint64_t meta_len    = read_u32(data + kOffMetaLen);
    const uint64_t block_count = read_u32(data + kOffBlockCount);
    const uint64_t output_dim  = read_u32(data + kOffOutputDim);
    const uint64_t payload_len = read_u64(data + kOffPayloadLen);
    const uint64_t output_len  = read_u64(data + kOffOutputLen);
    const uint64_t wire_owner  = read_u64(data + kOffOwnerTag);
    const uint64_t wire_session = read_u64(data + kOffSessionId);
    const uint64_t wire_nonce  = read_u64(data + kOffNonce);
    const uint64_t wire_rights = read_u64(data + kOffRights);

    if (codec_len == 0 || codec_len > limits.max_codec_id_len) {
        return reject(GuardCode::NonCanonical, data, len, wire_session, "");
    }
    if (config_len > limits.max_config_bytes) {
        return reject(GuardCode::ConfigInvalid, data, len, wire_session, "");
    }
    if (block_count == 0) {
        return reject(GuardCode::BlockCountMismatch, data, len, wire_session, "");
    }
    if (block_count > limits.max_blocks) {
        return reject(GuardCode::BlockCountExceeded, data, len, wire_session, "");
    }
    if (output_dim == 0 || output_dim > limits.max_output_dim) {
        return reject(GuardCode::OutputDimExceeded, data, len, wire_session, "");
    }
    uint64_t expected_meta = 0;
    if (mul_overflow(block_count, static_cast<uint64_t>(kBlockMetaBytes), expected_meta)
            || meta_len != expected_meta) {
        return reject(GuardCode::BlockCountMismatch, data, len, wire_session, "");
    }

    uint64_t sections = 0;
    uint64_t total = 0;
    if (add_overflow(codec_len, config_len, sections)
            || add_overflow(sections, meta_len, sections)
            || add_overflow(sections, payload_len, sections)
            || add_overflow(static_cast<uint64_t>(kEnvelopeHeaderBytes), sections, total)) {
        return reject(GuardCode::AllocationOverflow, data, len, wire_session, "");
    }
    if (total > static_cast<uint64_t>(len)) {
        return reject(GuardCode::Truncated, data, len, wire_session, "");
    }
    if (total < static_cast<uint64_t>(len)) {
        return reject(GuardCode::TrailingBytes, data, len, wire_session, "");
    }

    // Authenticate the header and all declared sections before trusting any
    // length or metadata field. No payload-sized allocation has happened.
    const uint64_t stored_checksum = read_u64(data + kOffChecksum);
    uint64_t computed_checksum = fnv1a64(data, kOffChecksum);
    computed_checksum = fnv1a64_update(computed_checksum, data + kEnvelopeHeaderBytes,
                                      len - kEnvelopeHeaderBytes);
    if (stored_checksum != computed_checksum) {
        return reject(GuardCode::ChecksumMismatch, data, len, wire_session, "");
    }

    Sha256 hasher;
    hasher.update(data, kOffSha);
    hasher.update(data + kEnvelopeHeaderBytes, len - kEnvelopeHeaderBytes);
    uint8_t computed_sha[32];
    hasher.final(computed_sha);
    if (!constant_time_equal(computed_sha, data + kOffSha, sizeof(computed_sha))) {
        return reject(GuardCode::ShaMismatch, data, len, wire_session, "");
    }

    const std::string codec_id(reinterpret_cast<const char *>(data + kEnvelopeHeaderBytes),
                               static_cast<size_t>(codec_len));
    if (!canonical_codec_id(codec_id)) {
        return reject(GuardCode::NonCanonical, data, len, wire_session, "");
    }
    if (policy_.allowed_codecs.empty()) {
        return reject(GuardCode::CodecNotAllowed, data, len, wire_session, "");
    }
    if (!codec_allowed(policy_.allowed_codecs, codec_id)) {
        return reject(GuardCode::UnknownCodec, data, len, wire_session, "");
    }

    const uint8_t * config_ptr = data + kEnvelopeHeaderBytes + static_cast<size_t>(codec_len);
    const std::string config(reinterpret_cast<const char *>(config_ptr),
                             static_cast<size_t>(config_len));
    if (!canonical_config(config)) {
        return reject(GuardCode::ConfigInvalid, data, len, wire_session, "");
    }

    if (output_len > limits.max_output_bytes) {
        return reject(GuardCode::OutputCapExceeded, data, len, wire_session, "");
    }
    if (limits.max_expansion_ratio > 0 && output_len > 0) {
        uint64_t allowed_output = 0;
        if (mul_overflow(payload_len, limits.max_expansion_ratio, allowed_output)
                || payload_len == 0 || output_len > allowed_output) {
            return reject(GuardCode::ExpansionBomb, data, len, wire_session, "");
        }
    }
    uint64_t elements = 0;
    if (mul_overflow(output_dim, block_count, elements)) {
        return reject(GuardCode::AllocationOverflow, data, len, wire_session, "");
    }
    if (elements > limits.max_output_count) {
        return reject(GuardCode::OutputCountExceeded, data, len, wire_session, "");
    }

    const uint8_t * meta_ptr = config_ptr + static_cast<size_t>(config_len);
    const uint8_t * payload_ptr = meta_ptr + static_cast<size_t>(meta_len);

    uint64_t raw_sum = 0;
    uint64_t encoded_sum = 0;
    double max_error = 0.0;
    std::vector<GuardBlock> blocks;
    blocks.reserve(static_cast<size_t>(block_count));

    for (uint64_t i = 0; i < block_count; ++i) {
        const uint8_t * entry = meta_ptr + static_cast<size_t>(i) * kBlockMetaBytes;
        const uint32_t raw_len = read_u32(entry);
        const uint32_t encoded_len = read_u32(entry + 4);
        const uint32_t dim = read_u32(entry + 8);
        const uint32_t reserved = read_u32(entry + 12);
        const uint64_t err_bits = read_u64(entry + 16);

        if (reserved != 0) {
            return reject(GuardCode::NonCanonical, data, len, wire_session, "");
        }
        if (raw_len == 0 || encoded_len == 0) {
            return reject(GuardCode::BlockLengthInvalid, data, len, wire_session, "");
        }
        if (static_cast<uint64_t>(raw_len) > limits.max_output_bytes) {
            return reject(GuardCode::OutputCapExceeded, data, len, wire_session, "");
        }
        if (dim == 0 || static_cast<uint64_t>(dim) > limits.max_output_dim) {
            return reject(GuardCode::OutputDimExceeded, data, len, wire_session, "");
        }
        if (static_cast<uint64_t>(dim) != output_dim) {
            return reject(GuardCode::DimMismatch, data, len, wire_session, "");
        }
        const double relative_error = bits_to_double(err_bits);
        if (!std::isfinite(relative_error)) {
            return reject(GuardCode::NonFiniteError, data, len, wire_session, "");
        }
        if (relative_error < 0.0 || relative_error > limits.max_relative_error) {
            return reject(GuardCode::ErrorBoundExceeded, data, len, wire_session, "");
        }
        if (relative_error > max_error) {
            max_error = relative_error;
        }
        if (add_overflow(raw_sum, raw_len, raw_sum)
                || add_overflow(encoded_sum, encoded_len, encoded_sum)) {
            return reject(GuardCode::AllocationOverflow, data, len, wire_session, "");
        }

        GuardBlock block;
        block.index = static_cast<uint32_t>(i);
        block.raw_len = raw_len;
        block.encoded_len = encoded_len;
        block.dim = dim;
        block.relative_error = relative_error;
        blocks.push_back(std::move(block));
    }

    if (encoded_sum != payload_len) {
        return reject(GuardCode::LengthMismatch, data, len, wire_session, "");
    }
    if (raw_sum != output_len) {
        return reject(GuardCode::LengthMismatch, data, len, wire_session, "");
    }

    if (!validate_owner_key(context.owner, nullptr)) {
        return reject(GuardCode::UnauthorizedSession, data, len, wire_session, "");
    }
    if (policy_.require_owner_match && wire_owner != owner_tag(context.owner)) {
        return reject(GuardCode::UnauthorizedSession, data, len, wire_session, "");
    }
    if (wire_session != context.session_id) {
        return reject(GuardCode::UnauthorizedSession, data, len, wire_session, "");
    }
    if ((wire_rights & ~kRightsKnownMask) != 0) {
        return reject(GuardCode::RightsDenied, data, len, wire_session, "");
    }
    if ((wire_rights & policy_.required_rights) != policy_.required_rights) {
        return reject(GuardCode::RightsDenied, data, len, wire_session, "");
    }
    if ((wire_rights & ~context.granted_rights) != 0
            || (policy_.required_rights & ~context.granted_rights) != 0) {
        return reject(GuardCode::RightsDenied, data, len, wire_session, "");
    }

    const std::string envelope_sha = sha256_hex(data, len);
    GuardCode hit = GuardCode::Ok;
    if (ledger_contains(wire_session, wire_nonce, envelope_sha, &hit)) {
        return reject(hit, data, len, wire_session, envelope_sha);
    }

    GuardResult result;
    result.code = GuardCode::Ok;
    result.reason = "OK";
    result.codec_id = codec_id;
    result.config = config;
    result.block_count = static_cast<uint32_t>(block_count);
    result.output_dim = static_cast<uint32_t>(output_dim);
    result.payload_bytes = payload_len;
    result.output_bytes = output_len;
    result.max_relative_error = max_error;
    result.owner_tag = wire_owner;
    result.session_id = wire_session;
    result.nonce = wire_nonce;
    result.rights = wire_rights;
    result.envelope_sha256 = envelope_sha;

    size_t offset = 0;
    for (GuardBlock & block : blocks) {
        block.payload.assign(payload_ptr + offset,
                             payload_ptr + offset + block.encoded_len);
        block.payload_sha256 = sha256_hex(block.payload.data(), block.payload.size());
        offset += block.encoded_len;
    }
    result.blocks = std::move(blocks);
    finalize_accept(result);
    return result;
}

std::vector<QuarantineRecord> KvCodecGuard::quarantine_records() const {
    return std::vector<QuarantineRecord>(quarantine_.begin(), quarantine_.end());
}

void KvCodecGuard::reset_ledgers() {
    replay_.clear();
    quarantine_.clear();
}

// -----------------------------------------------------------------------------
// Synthetic envelope builder
// -----------------------------------------------------------------------------

GuardCode build_envelope(const EnvelopeSpec & spec, std::vector<uint8_t> & out,
                         std::string * detail) {
    if (spec.blocks.size() > std::numeric_limits<uint32_t>::max()) {
        if (detail != nullptr) {
            *detail = "RED:too-many-blocks";
        }
        return GuardCode::InvalidArgument;
    }

    const std::string & codec_id = spec.codec_id;
    const std::string & config = spec.config;

    if (spec.blocks.size() > std::numeric_limits<size_t>::max() / kBlockMetaBytes) {
        if (detail != nullptr) {
            *detail = "RED:meta-overflow";
        }
        return GuardCode::AllocationOverflow;
    }
    std::vector<uint8_t> meta;
    meta.reserve(spec.blocks.size() * kBlockMetaBytes);
    std::vector<uint8_t> payload;
    uint64_t raw_sum = 0;

    for (const GuardBlockSpec & block : spec.blocks) {
        if (block.payload.size() > std::numeric_limits<uint32_t>::max()) {
            if (detail != nullptr) {
                *detail = "RED:block-too-large";
            }
            return GuardCode::InvalidArgument;
        }
        const uint32_t raw_len = block.wire_raw_len.value_or(
            static_cast<uint32_t>(block.payload.size()));
        const uint32_t encoded_len = block.wire_enc_len.value_or(
            static_cast<uint32_t>(block.payload.size()));
        const uint32_t dim = block.wire_dim.value_or(spec.output_dim);
        uint64_t err_bits = 0;
        if (block.wire_err_bits.has_value()) {
            err_bits = *block.wire_err_bits;
        } else if (block.wire_relative_error.has_value()) {
            err_bits = double_to_bits(*block.wire_relative_error);
        }

        uint8_t entry[kBlockMetaBytes] = {0};
        write_u32(entry, raw_len);
        write_u32(entry + 4, encoded_len);
        write_u32(entry + 8, dim);
        write_u32(entry + 12, 0);
        write_u64(entry + 16, err_bits);
        meta.insert(meta.end(), entry, entry + kBlockMetaBytes);
        payload.insert(payload.end(), block.payload.begin(), block.payload.end());
        if (raw_sum > std::numeric_limits<uint64_t>::max() - raw_len) {
            if (detail != nullptr) {
                *detail = "RED:raw-sum-overflow";
            }
            return GuardCode::AllocationOverflow;
        }
        raw_sum += raw_len;
    }

    const uint32_t codec_len = spec.wire_codec_id_len.value_or(
        static_cast<uint32_t>(codec_id.size()));
    const uint32_t config_len = spec.wire_config_len.value_or(
        static_cast<uint32_t>(config.size()));
    const uint32_t meta_len = spec.wire_meta_len.value_or(
        static_cast<uint32_t>(meta.size()));
    const uint32_t block_count = spec.wire_block_count.value_or(
        static_cast<uint32_t>(spec.blocks.size()));
    const uint32_t output_dim = spec.wire_output_dim.value_or(spec.output_dim);
    const uint64_t payload_len = spec.wire_payload_len.value_or(payload.size());
    const uint64_t output_len = spec.wire_output_len.value_or(raw_sum);
    const uint64_t owner = spec.wire_owner_tag.value_or(spec.owner_tag_value);
    const uint64_t session = spec.wire_session_id.value_or(spec.session_id);
    const uint64_t nonce = spec.wire_nonce.value_or(spec.nonce);
    const uint64_t rights = spec.wire_rights.value_or(spec.rights);
    const uint16_t version = spec.wire_version.value_or(kEnvelopeVersion);
    const uint16_t flags = spec.wire_flags.value_or(0);
    const uint32_t reserved0 = spec.wire_reserved0.value_or(0);
    const uint32_t reserved1 = spec.wire_reserved1.value_or(0);

    uint8_t magic[4] = {'K', 'V', 'G', '1'};
    if (spec.wire_magic.has_value()) {
        magic[0] = 'K';
        magic[1] = 'V';
        magic[2] = 'G';
        magic[3] = '1';
        for (size_t i = 0; i < 4 && i < spec.wire_magic->size(); ++i) {
            magic[i] = static_cast<uint8_t>((*spec.wire_magic)[i]);
        }
    }

    out.assign(kEnvelopeHeaderBytes, 0);
    std::memcpy(out.data() + kOffMagic, magic, sizeof(magic));
    write_u16(out.data() + kOffVersion, version);
    write_u16(out.data() + kOffFlags, flags);
    write_u32(out.data() + kOffCodecLen, codec_len);
    write_u32(out.data() + kOffConfigLen, config_len);
    write_u32(out.data() + kOffMetaLen, meta_len);
    write_u32(out.data() + kOffBlockCount, block_count);
    write_u32(out.data() + kOffOutputDim, output_dim);
    write_u32(out.data() + kOffReserved0, reserved0);
    write_u64(out.data() + kOffPayloadLen, payload_len);
    write_u64(out.data() + kOffOutputLen, output_len);
    write_u64(out.data() + kOffOwnerTag, owner);
    write_u64(out.data() + kOffSessionId, session);
    write_u64(out.data() + kOffNonce, nonce);
    write_u64(out.data() + kOffRights, rights);
    write_u32(out.data() + kOffReserved1, reserved1);

    out.insert(out.end(), codec_id.begin(), codec_id.end());
    out.insert(out.end(), config.begin(), config.end());
    out.insert(out.end(), meta.begin(), meta.end());
    out.insert(out.end(), payload.begin(), payload.end());

    uint64_t checksum = fnv1a64(out.data(), kOffChecksum);
    checksum = fnv1a64_update(checksum, out.data() + kEnvelopeHeaderBytes,
                             out.size() - kEnvelopeHeaderBytes);
    write_u64(out.data() + kOffChecksum, checksum);

    Sha256 hasher;
    hasher.update(out.data(), kOffSha);
    hasher.update(out.data() + kEnvelopeHeaderBytes, out.size() - kEnvelopeHeaderBytes);
    uint8_t digest[32];
    hasher.final(digest);
    std::memcpy(out.data() + kOffSha, digest, sizeof(digest));

    if (detail != nullptr) {
        *detail = "OK";
    }
    return GuardCode::Ok;
}

bool reseal_envelope(std::vector<uint8_t> & envelope) {
    if (envelope.size() < kEnvelopeHeaderBytes) {
        return false;
    }
    const uint64_t codec_len = read_u32(envelope.data() + kOffCodecLen);
    const uint64_t config_len = read_u32(envelope.data() + kOffConfigLen);
    const uint64_t meta_len = read_u32(envelope.data() + kOffMetaLen);
    const uint64_t payload_len = read_u64(envelope.data() + kOffPayloadLen);
    uint64_t sections = 0;
    uint64_t total = 0;
    if (add_overflow(codec_len, config_len, sections)
            || add_overflow(sections, meta_len, sections)
            || add_overflow(sections, payload_len, sections)
            || add_overflow(static_cast<uint64_t>(kEnvelopeHeaderBytes), sections, total)) {
        return false;
    }
    if (total != static_cast<uint64_t>(envelope.size())) {
        return false;
    }

    uint64_t checksum = fnv1a64(envelope.data(), kOffChecksum);
    checksum = fnv1a64_update(checksum, envelope.data() + kEnvelopeHeaderBytes,
                             envelope.size() - kEnvelopeHeaderBytes);
    write_u64(envelope.data() + kOffChecksum, checksum);

    Sha256 hasher;
    hasher.update(envelope.data(), kOffSha);
    hasher.update(envelope.data() + kEnvelopeHeaderBytes,
                  envelope.size() - kEnvelopeHeaderBytes);
    uint8_t digest[32];
    hasher.final(digest);
    std::memcpy(envelope.data() + kOffSha, digest, sizeof(digest));
    return true;
}

} // namespace kvguard
} // namespace cyber_llama
