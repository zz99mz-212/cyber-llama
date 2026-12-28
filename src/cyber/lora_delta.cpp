// Clean-room deterministic CPU LoRA/low-rank weight-delta codec/merge
// prototype (R171). Classical C++17 standard library only; no quantum claim.

#include "cyber_llama/lora_delta.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>
#include <string>
#include <utility>

namespace cyber_llama {
namespace lora_delta {

// ---------------------------------------------------------------------------
// Public claim/status helpers
// ---------------------------------------------------------------------------

const char * execution_class() noexcept {
    return "classical-cpu-deterministic";
}

const char * scope_notice() noexcept {
    return "synthetic prototype; classical CPU arithmetic only; no quantum "
           "mechanism or speedup claim; no external libraries or I/O";
}

const char * status_name(Status status) noexcept {
    switch (status) {
        case Status::Ok: return "ok";
        case Status::NoDataInvalidArgument: return "invalid-argument";
        case Status::NoDataEmpty: return "empty";
        case Status::NoDataNonFinite: return "non-finite";
        case Status::NoDataUnsupportedDtype: return "unsupported-dtype";
        case Status::RedUnauthorized: return "unauthorized";
        case Status::RedShapeMismatch: return "shape-mismatch";
        case Status::RedRankInvalid: return "rank-invalid";
        case Status::RedDimensionInvalid: return "dimension-invalid";
        case Status::RedOverflow: return "overflow";
        case Status::RedTamper: return "tamper";
        case Status::RedTruncated: return "truncated";
        case Status::RedMalformed: return "malformed";
        case Status::RedConflict: return "conflict";
        case Status::RedLimitExceeded: return "limit-exceeded";
        case Status::RedUnsupportedVersion: return "unsupported-version";
    }
    return "invalid-argument";
}

const char * status_token(Status status) noexcept {
    switch (status) {
        case Status::Ok: return "OK";
        case Status::NoDataInvalidArgument: return "NODATA:invalid-argument";
        case Status::NoDataEmpty: return "NODATA:empty";
        case Status::NoDataNonFinite: return "NODATA:non-finite";
        case Status::NoDataUnsupportedDtype: return "NODATA:unsupported-dtype";
        case Status::RedUnauthorized: return "RED:unauthorized";
        case Status::RedShapeMismatch: return "RED:shape-mismatch";
        case Status::RedRankInvalid: return "RED:rank-invalid";
        case Status::RedDimensionInvalid: return "RED:dimension-invalid";
        case Status::RedOverflow: return "RED:overflow";
        case Status::RedTamper: return "RED:tamper";
        case Status::RedTruncated: return "RED:truncated";
        case Status::RedMalformed: return "RED:malformed";
        case Status::RedConflict: return "RED:conflict";
        case Status::RedLimitExceeded: return "RED:limit-exceeded";
        case Status::RedUnsupportedVersion: return "RED:unsupported-version";
    }
    return "NODATA:invalid-argument";
}

bool status_is_ok(Status status) noexcept {
    return status == Status::Ok;
}

bool status_is_nodata(Status status) noexcept {
    switch (status) {
        case Status::NoDataInvalidArgument:
        case Status::NoDataEmpty:
        case Status::NoDataNonFinite:
        case Status::NoDataUnsupportedDtype:
            return true;
        default:
            return false;
    }
}

bool status_is_red(Status status) noexcept {
    return static_cast<int32_t>(status) <= -10;
}

const char * dtype_name(DType dtype) noexcept {
    switch (dtype) {
        case DType::F32: return "f32";
        case DType::F16: return "f16";
    }
    return "unknown";
}

const char * rights_name(Rights rights) noexcept {
    switch (rights) {
        case Rights::UnknownQuarantine: return "unknown-quarantine";
        case Rights::Denied: return "denied";
        case Rights::Allowed: return "allowed";
    }
    return "unknown-quarantine";
}

const char * direction_name(Direction direction) noexcept {
    switch (direction) {
        case Direction::Add: return "add";
        case Direction::Subtract: return "subtract";
    }
    return "invalid";
}

bool scale_from_alpha(double alpha, uint32_t rank, double * out_scale) noexcept {
    if (!std::isfinite(alpha) || rank == 0u || out_scale == nullptr) {
        return false;
    }
    const double scale = alpha / static_cast<double>(rank);
    if (!std::isfinite(scale)) {
        return false;
    }
    *out_scale = scale;
    return true;
}

// ---------------------------------------------------------------------------
// Anonymous helpers
// ---------------------------------------------------------------------------

namespace {

constexpr double kF16MaxFinite = 65504.0;
constexpr double kNan = std::numeric_limits<double>::quiet_NaN();

bool is_printable_ascii(std::string_view value) noexcept {
    for (const char ch : value) {
        const unsigned char u = static_cast<unsigned char>(ch);
        if (u < 0x20u || u > 0x7eu) {
            return false;
        }
    }
    return true;
}

Status check_text(const std::string & value, size_t max_bytes, bool required) {
    if (value.empty()) {
        return required ? Status::NoDataEmpty : Status::Ok;
    }
    if (value.size() > max_bytes) {
        return Status::RedLimitExceeded;
    }
    if (!is_printable_ascii(value)) {
        return Status::NoDataInvalidArgument;
    }
    return Status::Ok;
}

void set_reason(std::string * reason, Status status) {
    if (reason != nullptr) {
        *reason = status_token(status);
    }
}

// --- little-endian helpers --------------------------------------------------

void put_u16_le(uint8_t * p, uint16_t v) {
    p[0] = static_cast<uint8_t>(v & 0xffu);
    p[1] = static_cast<uint8_t>((v >> 8u) & 0xffu);
}

void put_u32_le(uint8_t * p, uint32_t v) {
    for (unsigned i = 0; i < 4; ++i) {
        p[i] = static_cast<uint8_t>((v >> (8u * i)) & 0xffu);
    }
}

void put_u64_le(uint8_t * p, uint64_t v) {
    for (unsigned i = 0; i < 8; ++i) {
        p[i] = static_cast<uint8_t>((v >> (8u * i)) & 0xffu);
    }
}

uint16_t get_u16_le(const uint8_t * p) {
    return static_cast<uint16_t>(p[0]) |
           static_cast<uint16_t>(static_cast<uint16_t>(p[1]) << 8u);
}

uint32_t get_u32_le(const uint8_t * p) {
    return static_cast<uint32_t>(p[0]) |
           (static_cast<uint32_t>(p[1]) << 8u) |
           (static_cast<uint32_t>(p[2]) << 16u) |
           (static_cast<uint32_t>(p[3]) << 24u);
}

uint64_t get_u64_le(const uint8_t * p) {
    uint64_t v = 0;
    for (unsigned i = 0; i < 8; ++i) {
        v |= static_cast<uint64_t>(p[i]) << (8u * i);
    }
    return v;
}

void append_u16(std::vector<uint8_t> & out, uint16_t v) {
    uint8_t b[2];
    put_u16_le(b, v);
    out.insert(out.end(), b, b + 2);
}

void append_u32(std::vector<uint8_t> & out, uint32_t v) {
    uint8_t b[4];
    put_u32_le(b, v);
    out.insert(out.end(), b, b + 4);
}

void append_u64(std::vector<uint8_t> & out, uint64_t v) {
    uint8_t b[8];
    put_u64_le(b, v);
    out.insert(out.end(), b, b + 8);
}

void append_f64(std::vector<uint8_t> & out, double v) {
    uint64_t bits = 0;
    std::memcpy(&bits, &v, sizeof(bits));
    append_u64(out, bits);
}

void append_f32(std::vector<uint8_t> & out, double v) {
    const float f = static_cast<float>(v);
    uint32_t bits = 0;
    std::memcpy(&bits, &f, sizeof(bits));
    append_u32(out, bits);
}

void append_string(std::vector<uint8_t> & out, const std::string & s) {
    append_u32(out, static_cast<uint32_t>(s.size()));
    out.insert(out.end(), s.begin(), s.end());
}

bool take_u16(const std::vector<uint8_t> & buf, size_t & pos, uint16_t & v) {
    if (pos + 2u > buf.size()) {
        return false;
    }
    v = get_u16_le(buf.data() + pos);
    pos += 2u;
    return true;
}

bool take_u32(const std::vector<uint8_t> & buf, size_t & pos, uint32_t & v) {
    if (pos + 4u > buf.size()) {
        return false;
    }
    v = get_u32_le(buf.data() + pos);
    pos += 4u;
    return true;
}

bool take_u64(const std::vector<uint8_t> & buf, size_t & pos, uint64_t & v) {
    if (pos + 8u > buf.size()) {
        return false;
    }
    v = get_u64_le(buf.data() + pos);
    pos += 8u;
    return true;
}

bool take_f64(const std::vector<uint8_t> & buf, size_t & pos, double & v) {
    uint64_t bits = 0;
    if (!take_u64(buf, pos, bits)) {
        return false;
    }
    std::memcpy(&v, &bits, sizeof(v));
    return true;
}

bool take_string(const std::vector<uint8_t> & buf,
                 size_t & pos,
                 size_t max_bytes,
                 std::string & out) {
    uint32_t len = 0;
    if (!take_u32(buf, pos, len)) {
        return false;
    }
    if (static_cast<size_t>(len) > max_bytes) {
        return false;
    }
    if (static_cast<size_t>(len) > buf.size() - pos) {
        return false;
    }
    out.assign(reinterpret_cast<const char *>(buf.data() + pos), len);
    pos += len;
    return true;
}

// --- numeric helpers --------------------------------------------------------

double gamma_n(uint64_t n) noexcept {
    const double eps = std::numeric_limits<double>::epsilon();
    const double x = static_cast<double>(n) * eps;
    if (!(x < 0.5)) {
        return 1.0;
    }
    return x / (1.0 - x);
}

double round_half_away(double x) noexcept {
    if (x >= 0.0) {
        return std::floor(x + 0.5);
    }
    return std::ceil(x - 0.5);
}

bool all_finite(const std::vector<double> & v) noexcept {
    for (const double x : v) {
        if (!std::isfinite(x)) {
            return false;
        }
    }
    return true;
}

uint64_t checked_mul_u64(uint32_t a, uint32_t b, bool * overflow) noexcept {
    const uint64_t r = static_cast<uint64_t>(a) * static_cast<uint64_t>(b);
    if (overflow != nullptr) {
        *overflow = false;
    }
    return r;
}

// --- receipt canonicalization ----------------------------------------------

std::string json_escape(std::string_view value) {
    std::string out;
    out.reserve(value.size() + 8u);
    static const char * kHex = "0123456789abcdef";
    for (const char ch : value) {
        const unsigned char u = static_cast<unsigned char>(ch);
        switch (u) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (u < 0x20u) {
                    out += "\\u00";
                    out.push_back(kHex[(u >> 4u) & 0x0fu]);
                    out.push_back(kHex[u & 0x0fu]);
                } else {
                    out.push_back(static_cast<char>(u));
                }
                break;
        }
    }
    return out;
}

std::string format_double_json(double value) {
    if (!std::isfinite(value)) {
        return "null";
    }
    if (value == 0.0) {
        value = 0.0; // normalize -0.0
    }
    char buf[64];
    const auto res = std::to_chars(buf, buf + sizeof(buf), value,
                                   std::chars_format::general, 17);
    if (res.ec != std::errc()) {
        return "0";
    }
    return std::string(buf, res.ptr);
}

void seal_receipt(Receipt & receipt) {
    receipt.token = status_token(receipt.status);
    receipt.canonical_json = canonical_receipt_json(receipt);
    receipt.digest = compute_receipt_digest(receipt);
}

template <typename ResultT>
ResultT failure_result(const char * operation, Status status) {
    ResultT result;
    result.status = status;
    result.reason = status_token(status);
    result.receipt.operation = operation;
    result.receipt.status = status;
    seal_receipt(result.receipt);
    return result;
}

void fill_descriptor_receipt(Receipt & receipt, const Descriptor & desc) {
    receipt.adapter_id = desc.adapter_id;
    receipt.tensor_name = desc.tensor_name;
    receipt.layer = desc.layer;
    receipt.rows = desc.rows;
    receipt.cols = desc.cols;
    receipt.rank = desc.rank;
    receipt.adapter_version = desc.adapter_version;
    receipt.elements = static_cast<uint64_t>(desc.rows) *
                       static_cast<uint64_t>(desc.cols);
}

// ---------------------------------------------------------------------------
// SHA-256 (FIPS 180-4, self-contained)
// ---------------------------------------------------------------------------

inline uint32_t rotr32(uint32_t x, uint32_t n) noexcept {
    return (x >> n) | (x << (32u - n));
}

void sha256_transform(uint32_t state[8], const uint8_t block[64]) {
    static const uint32_t k[64] = {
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
    for (unsigned i = 0; i < 16; ++i) {
        const uint8_t * p = block + (i * 4u);
        w[i] = (static_cast<uint32_t>(p[0]) << 24u) |
               (static_cast<uint32_t>(p[1]) << 16u) |
               (static_cast<uint32_t>(p[2]) << 8u) |
               static_cast<uint32_t>(p[3]);
    }
    for (unsigned i = 16; i < 64; ++i) {
        const uint32_t s0 = rotr32(w[i - 15], 7u) ^
                            rotr32(w[i - 15], 18u) ^ (w[i - 15] >> 3u);
        const uint32_t s1 = rotr32(w[i - 2], 17u) ^
                            rotr32(w[i - 2], 19u) ^ (w[i - 2] >> 10u);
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

    for (unsigned i = 0; i < 64; ++i) {
        const uint32_t s1 = rotr32(e, 6u) ^ rotr32(e, 11u) ^ rotr32(e, 25u);
        const uint32_t ch = (e & f) ^ ((~e) & g);
        const uint32_t temp1 = h + s1 + ch + k[i] + w[i];
        const uint32_t s0 = rotr32(a, 2u) ^ rotr32(a, 13u) ^ rotr32(a, 22u);
        const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        const uint32_t temp2 = s0 + maj;

        h = g;
        g = f;
        f = e;
        e = d + temp1;
        d = c;
        c = b;
        b = a;
        a = temp1 + temp2;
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

// ---------------------------------------------------------------------------
// Canonical payload / wire helpers
// ---------------------------------------------------------------------------

std::vector<uint8_t> encode_payload(const Descriptor & desc) {
    std::vector<uint8_t> out;
    // Fixed fields first.
    append_u32(out, desc.adapter_version);
    append_u32(out, desc.layer);
    append_u32(out, desc.rows);
    append_u32(out, desc.cols);
    append_u32(out, desc.rank);
    append_u32(out, static_cast<uint32_t>(desc.dtype));
    append_u32(out, static_cast<uint32_t>(desc.rights));
    append_u32(out, static_cast<uint32_t>(desc.priority));
    append_f64(out, desc.alpha);
    append_f64(out, desc.scale);
    append_string(out, desc.adapter_id);
    append_string(out, desc.tensor_name);
    append_string(out, desc.model_id);
    append_string(out, desc.provenance);

    const bool f16 = desc.dtype == DType::F16;
    // B: rows x rank, then A: rank x cols (canonical order).
    for (const double v : desc.b) {
        if (f16) {
            append_u16(out, double_to_f16_bits(v));
        } else {
            append_f32(out, v);
        }
    }
    for (const double v : desc.a) {
        if (f16) {
            append_u16(out, double_to_f16_bits(v));
        } else {
            append_f32(out, v);
        }
    }
    return out;
}

bool append_payload_bytes(const Descriptor & desc,
                          const Limits & limits,
                          std::vector<uint8_t> & payload,
                          Status & status) {
    status = Status::Ok;
    const uint64_t b_count = static_cast<uint64_t>(desc.rows) *
                             static_cast<uint64_t>(desc.rank);
    const uint64_t a_count = static_cast<uint64_t>(desc.rank) *
                             static_cast<uint64_t>(desc.cols);
    const size_t elem_bytes = desc.dtype == DType::F16 ? 2u : 4u;
    const uint64_t names = 16u + desc.adapter_id.size() + desc.tensor_name.size() +
                           desc.model_id.size() + desc.provenance.size();
    // 48 bytes fixed fields before strings.
    const uint64_t total = 48u + names +
                           (b_count + a_count) * static_cast<uint64_t>(elem_bytes);
    if (total > static_cast<uint64_t>(limits.max_serialized_bytes) ||
        total > static_cast<uint64_t>(kHardMaxSerializedBytes)) {
        status = Status::RedLimitExceeded;
        return false;
    }
    payload = encode_payload(desc);
    return true;
}

} // namespace

// ---------------------------------------------------------------------------
// Public digest / CRC / f16 helpers
// ---------------------------------------------------------------------------

void sha256_bytes(const uint8_t * data, size_t size, uint8_t out[32]) {
    uint32_t state[8] = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u,
    };

    const uint8_t * p = data;
    size_t remaining = size;
    while (remaining >= 64u) {
        sha256_transform(state, p);
        p += 64u;
        remaining -= 64u;
    }

    uint8_t tail[128] = {};
    if (remaining > 0u && data != nullptr) {
        // p points at the final partial block within [data, data + size).
        std::memcpy(tail, p, remaining);
    }
    tail[remaining] = 0x80u;
    const size_t tail_blocks = (remaining < 56u) ? 1u : 2u;
    const size_t total_tail = tail_blocks * 64u;
    const uint64_t bit_len = static_cast<uint64_t>(size) * 8u;
    for (unsigned i = 0; i < 8; ++i) {
        tail[total_tail - 8u + i] =
                static_cast<uint8_t>((bit_len >> (56u - 8u * i)) & 0xffu);
    }
    sha256_transform(state, tail);
    if (tail_blocks == 2u) {
        sha256_transform(state, tail + 64u);
    }

    for (unsigned i = 0; i < 8; ++i) {
        out[4u * i + 0u] = static_cast<uint8_t>((state[i] >> 24u) & 0xffu);
        out[4u * i + 1u] = static_cast<uint8_t>((state[i] >> 16u) & 0xffu);
        out[4u * i + 2u] = static_cast<uint8_t>((state[i] >> 8u) & 0xffu);
        out[4u * i + 3u] = static_cast<uint8_t>(state[i] & 0xffu);
    }
}

std::string hex_digest(const uint8_t digest[32]) {
    static const char * kHex = "0123456789abcdef";
    std::string out;
    out.resize(64u);
    for (size_t i = 0; i < 32u; ++i) {
        out[2u * i] = kHex[(digest[i] >> 4u) & 0x0fu];
        out[2u * i + 1u] = kHex[digest[i] & 0x0fu];
    }
    return out;
}

std::string sha256_hex(const uint8_t * data, size_t size) {
    uint8_t digest[32];
    sha256_bytes(data, size, digest);
    return hex_digest(digest);
}

std::string sha256_hex(std::string_view data) {
    return sha256_hex(reinterpret_cast<const uint8_t *>(data.data()), data.size());
}

bool is_sha256_hex(std::string_view value) noexcept {
    if (value.size() != 64u) {
        return false;
    }
    for (const char ch : value) {
        if (!((ch >= '0' && ch <= '9') || (ch >= 'a' && ch <= 'f'))) {
            return false;
        }
    }
    return true;
}

uint32_t crc32_bytes(const uint8_t * data, size_t size) {
    static const std::array<uint32_t, 256u> table = [] {
        std::array<uint32_t, 256u> t{};
        for (uint32_t i = 0; i < 256u; ++i) {
            uint32_t c = i;
            for (unsigned k = 0; k < 8u; ++k) {
                c = (c & 1u) ? (0xedb88320u ^ (c >> 1u)) : (c >> 1u);
            }
            t[i] = c;
        }
        return t;
    }();
    uint32_t crc = 0xffffffffu;
    for (size_t i = 0; i < size; ++i) {
        const uint8_t b = (data != nullptr) ? data[i] : 0u;
        crc = table[(crc ^ b) & 0xffu] ^ (crc >> 8u);
    }
    return ~crc;
}

uint32_t crc32(std::string_view data) {
    return crc32_bytes(reinterpret_cast<const uint8_t *>(data.data()), data.size());
}

uint16_t double_to_f16_bits(double value, bool * overflow) noexcept {
    if (overflow != nullptr) {
        *overflow = false;
    }
    uint64_t u = 0;
    std::memcpy(&u, &value, sizeof(u));
    const uint16_t sign = static_cast<uint16_t>((u >> 63u) & 1u) << 15u;
    const uint64_t abs_bits = u & 0x7fffffffffffffffULL;

    if (abs_bits == 0u) {
        return sign;
    }
    const uint32_t exp_bits = static_cast<uint32_t>((abs_bits >> 52u) & 0x7ffu);
    const uint64_t frac = abs_bits & ((1ULL << 52u) - 1ULL);

    if (exp_bits == 0x7ffu) {
        if (overflow != nullptr) {
            *overflow = true;
        }
        if (frac != 0u) {
            return static_cast<uint16_t>(sign | 0x7e00u);
        }
        return static_cast<uint16_t>(sign | 0x7c00u);
    }

    if (exp_bits == 0u) {
        // Double subnormal is far below half's minimum subnormal.
        return sign;
    }

    const int e = static_cast<int>(exp_bits) - 1023;
    double av = 0.0;
    std::memcpy(&av, &abs_bits, sizeof(av));

    if (e < -14) {
        const double scaled = std::ldexp(av, 24);
        if (scaled >= 1024.0) {
            return static_cast<uint16_t>(sign | 0x0400u);
        }
        const double fl = std::floor(scaled);
        uint32_t q = static_cast<uint32_t>(fl);
        const double rem = scaled - fl;
        if (rem > 0.5 || (rem == 0.5 && (q & 1u) != 0u)) {
            ++q;
        }
        if (q >= 1024u) {
            return static_cast<uint16_t>(sign | 0x0400u);
        }
        return static_cast<uint16_t>(sign | q);
    }

    int half_exp = e + 15;
    if (half_exp >= 31) {
        if (overflow != nullptr) {
            *overflow = true;
        }
        return static_cast<uint16_t>(sign | 0x7c00u);
    }

    const uint64_t full = (1ULL << 52u) | frac;
    uint64_t mant = full >> 42u; // implicit bit + 10 fraction bits
    const uint64_t rem = full & ((1ULL << 42u) - 1ULL);
    const uint64_t half = 1ULL << 41u;
    if (rem > half || (rem == half && (mant & 1ULL) != 0ULL)) {
        ++mant;
    }
    if (mant == (1ULL << 11u)) {
        mant >>= 1u;
        ++half_exp;
        if (half_exp >= 31) {
            if (overflow != nullptr) {
                *overflow = true;
            }
            return static_cast<uint16_t>(sign | 0x7c00u);
        }
    }
    return static_cast<uint16_t>(sign |
                                 static_cast<uint16_t>(half_exp << 10u) |
                                 static_cast<uint16_t>(mant & 0x3ffu));
}

double f16_bits_to_double(uint16_t bits) noexcept {
    const bool sign = ((bits >> 15u) & 1u) != 0u;
    const uint32_t exp = (bits >> 10u) & 0x1fu;
    const uint32_t frac = bits & 0x3ffu;
    double value = 0.0;
    if (exp == 0u) {
        value = std::ldexp(static_cast<double>(frac), -24);
    } else if (exp == 31u) {
        value = (frac == 0u) ? std::numeric_limits<double>::infinity()
                             : kNan;
    } else {
        value = std::ldexp(static_cast<double>(1024u + frac),
                           static_cast<int>(exp) - 25);
    }
    return sign ? -value : value;
}

// ---------------------------------------------------------------------------
// Receipt
// ---------------------------------------------------------------------------

std::string canonical_receipt_json(const Receipt & receipt) {
    std::string out;
    out.reserve(512u + receipt.adapter_id.size() + receipt.tensor_name.size() +
                receipt.payload_sha256.size() + receipt.artifact_sha256.size() +
                receipt.order_sha256.size());
    out += "{\"version\":";
    out += std::to_string(receipt.version);
    out += ",\"operation\":\"";
    out += json_escape(receipt.operation);
    out += "\",\"status\":";
    out += std::to_string(static_cast<int32_t>(receipt.status));
    out += ",\"token\":\"";
    out += json_escape(receipt.token);
    out += "\",\"adapter_id\":\"";
    out += json_escape(receipt.adapter_id);
    out += "\",\"tensor_name\":\"";
    out += json_escape(receipt.tensor_name);
    out += "\",\"layer\":";
    out += std::to_string(receipt.layer);
    out += ",\"rows\":";
    out += std::to_string(receipt.rows);
    out += ",\"cols\":";
    out += std::to_string(receipt.cols);
    out += ",\"rank\":";
    out += std::to_string(receipt.rank);
    out += ",\"adapter_version\":";
    out += std::to_string(receipt.adapter_version);
    out += ",\"adapter_count\":";
    out += std::to_string(receipt.adapter_count);
    out += ",\"quant_bits\":";
    out += std::to_string(receipt.quant_bits);
    out += ",\"elements\":";
    out += std::to_string(receipt.elements);
    out += ",\"payload_sha256\":\"";
    out += json_escape(receipt.payload_sha256);
    out += "\",\"artifact_sha256\":\"";
    out += json_escape(receipt.artifact_sha256);
    out += "\",\"order_sha256\":\"";
    out += json_escape(receipt.order_sha256);
    out += "\",\"max_abs_delta\":";
    out += format_double_json(receipt.max_abs_delta);
    out += ",\"max_abs_error\":";
    out += format_double_json(receipt.max_abs_error);
    out += ",\"error_bound\":";
    out += format_double_json(receipt.error_bound);
    out += "}";
    return out;
}

std::string compute_receipt_digest(const Receipt & receipt) {
    return sha256_hex(canonical_receipt_json(receipt));
}

bool verify_receipt_digest(const Receipt & receipt) noexcept {
    if (!is_sha256_hex(receipt.digest)) {
        return false;
    }
    const std::string canonical = canonical_receipt_json(receipt);
    return receipt.canonical_json == canonical &&
           receipt.digest == sha256_hex(canonical);
}

// ---------------------------------------------------------------------------
// Limits / descriptor validation
// ---------------------------------------------------------------------------

Status validate_limits(const Limits & limits, std::string * reason) {
    auto fail = [&](Status status) {
        set_reason(reason, status);
        return status;
    };

    if (limits.max_rank == 0u || limits.max_rank > kHardMaxRank) {
        return fail(Status::NoDataInvalidArgument);
    }
    if (limits.max_rows == 0u || limits.max_rows > kHardMaxRows) {
        return fail(Status::NoDataInvalidArgument);
    }
    if (limits.max_cols == 0u || limits.max_cols > kHardMaxCols) {
        return fail(Status::NoDataInvalidArgument);
    }
    if (limits.max_matrix_elements == 0u ||
        limits.max_matrix_elements > kHardMaxElements) {
        return fail(Status::NoDataInvalidArgument);
    }
    if (limits.max_serialized_bytes < kHeaderBytes ||
        limits.max_serialized_bytes > kHardMaxSerializedBytes) {
        return fail(Status::NoDataInvalidArgument);
    }
    if (limits.max_id_bytes == 0u || limits.max_id_bytes > kHardMaxStringBytes ||
        limits.max_name_bytes == 0u || limits.max_name_bytes > kHardMaxStringBytes ||
        limits.max_model_id_bytes == 0u ||
        limits.max_model_id_bytes > kHardMaxStringBytes ||
        limits.max_provenance_bytes == 0u ||
        limits.max_provenance_bytes > kHardMaxStringBytes) {
        return fail(Status::NoDataInvalidArgument);
    }
    if (limits.max_merge_adapters == 0u ||
        limits.max_merge_adapters > kHardMaxMergeAdapters) {
        return fail(Status::NoDataInvalidArgument);
    }
    if (!std::isfinite(limits.max_abs_scale) || !(limits.max_abs_scale > 0.0) ||
        limits.max_abs_scale > kHardMaxAbsScale) {
        return fail(Status::NoDataInvalidArgument);
    }
    if (!std::isfinite(limits.max_abs_alpha) || !(limits.max_abs_alpha > 0.0) ||
        limits.max_abs_alpha > kHardMaxAbsAlpha) {
        return fail(Status::NoDataInvalidArgument);
    }
    if (reason != nullptr) {
        *reason = "OK";
    }
    return Status::Ok;
}

Status validate_descriptor(const Descriptor & desc,
                           const Limits & limits,
                           std::string * reason) {
    auto fail = [&](Status status) {
        set_reason(reason, status);
        return status;
    };

    const Status ls = validate_limits(limits, reason);
    if (ls != Status::Ok) {
        return ls;
    }

    Status ts = check_text(desc.adapter_id, limits.max_id_bytes, true);
    if (ts != Status::Ok) {
        return fail(ts);
    }
    ts = check_text(desc.tensor_name, limits.max_name_bytes, true);
    if (ts != Status::Ok) {
        return fail(ts);
    }
    ts = check_text(desc.model_id, limits.max_model_id_bytes, false);
    if (ts != Status::Ok) {
        return fail(ts);
    }
    ts = check_text(desc.provenance, limits.max_provenance_bytes, true);
    if (ts != Status::Ok) {
        return fail(ts);
    }

    if (desc.rows == 0u || desc.cols == 0u) {
        return fail(Status::RedDimensionInvalid);
    }
    if (desc.rows > limits.max_rows || desc.cols > limits.max_cols) {
        return fail(Status::RedLimitExceeded);
    }
    if (desc.rank == 0u || desc.rank > desc.rows || desc.rank > desc.cols) {
        return fail(Status::RedRankInvalid);
    }
    if (desc.rank > limits.max_rank) {
        return fail(Status::RedLimitExceeded);
    }

    switch (desc.dtype) {
        case DType::F32:
        case DType::F16:
            break;
        default:
            return fail(Status::NoDataUnsupportedDtype);
    }
    switch (desc.rights) {
        case Rights::UnknownQuarantine:
        case Rights::Denied:
        case Rights::Allowed:
            break;
        default:
            return fail(Status::NoDataInvalidArgument);
    }

    if (!std::isfinite(desc.alpha) || !std::isfinite(desc.scale)) {
        return fail(Status::NoDataNonFinite);
    }
    if (std::fabs(desc.scale) > limits.max_abs_scale ||
        std::fabs(desc.scale) > kHardMaxAbsScale) {
        return fail(Status::RedOverflow);
    }
    if (std::fabs(desc.alpha) > limits.max_abs_alpha ||
        std::fabs(desc.alpha) > kHardMaxAbsAlpha) {
        return fail(Status::RedOverflow);
    }

    bool overflow = false;
    const uint64_t cells = checked_mul_u64(desc.rows, desc.cols, &overflow);
    const uint64_t b_count = checked_mul_u64(desc.rows, desc.rank, &overflow);
    const uint64_t a_count = checked_mul_u64(desc.rank, desc.cols, &overflow);
    if (cells > limits.max_matrix_elements ||
        b_count > limits.max_matrix_elements ||
        a_count > limits.max_matrix_elements) {
        return fail(Status::RedLimitExceeded);
    }
    if (desc.a.size() != static_cast<size_t>(a_count) ||
        desc.b.size() != static_cast<size_t>(b_count)) {
        return fail(Status::RedShapeMismatch);
    }

    const double dtype_max = (desc.dtype == DType::F16)
                                     ? kF16MaxFinite
                                     : static_cast<double>(
                                               std::numeric_limits<float>::max());
    for (const double v : desc.a) {
        if (!std::isfinite(v)) {
            return fail(Status::NoDataNonFinite);
        }
        if (std::fabs(v) > dtype_max) {
            return fail(Status::RedOverflow);
        }
    }
    for (const double v : desc.b) {
        if (!std::isfinite(v)) {
            return fail(Status::NoDataNonFinite);
        }
        if (std::fabs(v) > dtype_max) {
            return fail(Status::RedOverflow);
        }
    }

    if (reason != nullptr) {
        *reason = "OK";
    }
    return Status::Ok;
}

// ---------------------------------------------------------------------------
// Codec
// ---------------------------------------------------------------------------

EncodeResult serialize_descriptor(const Descriptor & desc,
                                  const Limits & limits) {
    const char * op = "serialize";
    std::string detail;
    Status st = validate_descriptor(desc, limits, &detail);
    if (st != Status::Ok) {
        EncodeResult r = failure_result<EncodeResult>(op, st);
        r.reason = detail.empty() ? status_token(st) : detail;
        return r;
    }
    if (desc.rights != Rights::Allowed) {
        EncodeResult r = failure_result<EncodeResult>(op, Status::RedUnauthorized);
        fill_descriptor_receipt(r.receipt, desc);
        seal_receipt(r.receipt);
        return r;
    }

    std::vector<uint8_t> payload;
    if (!append_payload_bytes(desc, limits, payload, st)) {
        EncodeResult r = failure_result<EncodeResult>(op, st);
        fill_descriptor_receipt(r.receipt, desc);
        seal_receipt(r.receipt);
        return r;
    }
    if (payload.size() + static_cast<size_t>(kHeaderBytes) >
        limits.max_serialized_bytes) {
        EncodeResult r = failure_result<EncodeResult>(op,
                                                       Status::RedLimitExceeded);
        fill_descriptor_receipt(r.receipt, desc);
        seal_receipt(r.receipt);
        return r;
    }

    uint8_t payload_sha_bytes[32];
    sha256_bytes(payload.data(), payload.size(), payload_sha_bytes);
    const std::string payload_sha = hex_digest(payload_sha_bytes);

    std::vector<uint8_t> bytes(static_cast<size_t>(kHeaderBytes) + payload.size(),
                               0u);
    std::memcpy(bytes.data(), kMagic.data(), kMagic.size());
    put_u16_le(bytes.data() + 4, static_cast<uint16_t>(kFormatVersion));
    put_u16_le(bytes.data() + 6, 0u); // flags
    put_u32_le(bytes.data() + 8, kHeaderBytes);
    put_u32_le(bytes.data() + 12, crc32_bytes(payload.data(), payload.size()));
    put_u64_le(bytes.data() + 16, static_cast<uint64_t>(payload.size()));
    std::memcpy(bytes.data() + 24, payload_sha_bytes, 32u);
    // bytes 56..59 header CRC, bytes 60..63 reserved0, bytes 64..79 reserved.
    put_u32_le(bytes.data() + 56, crc32_bytes(bytes.data(), kHeaderBytes));
    std::memcpy(bytes.data() + kHeaderBytes, payload.data(), payload.size());

    const std::string artifact_sha =
            sha256_hex(bytes.data(), bytes.size());

    EncodeResult r;
    r.status = Status::Ok;
    r.reason = "OK";
    r.bytes = std::move(bytes);
    r.payload_sha256 = payload_sha;
    r.artifact_sha256 = artifact_sha;
    r.receipt.operation = op;
    r.receipt.status = Status::Ok;
    fill_descriptor_receipt(r.receipt, desc);
    r.receipt.payload_sha256 = payload_sha;
    r.receipt.artifact_sha256 = artifact_sha;
    r.receipt.max_abs_delta = 0.0;
    r.receipt.error_bound = 0.0;
    seal_receipt(r.receipt);
    return r;
}

DecodeResult deserialize_descriptor(const uint8_t * data,
                                    size_t size,
                                    const Limits & limits) {
    const char * op = "deserialize";
    std::string detail;
    Status st = validate_limits(limits, &detail);
    if (st != Status::Ok) {
        DecodeResult r = failure_result<DecodeResult>(op, st);
        r.reason = detail.empty() ? status_token(st) : detail;
        return r;
    }
    if (size == 0u) {
        return failure_result<DecodeResult>(op, Status::NoDataEmpty);
    }
    if (data == nullptr) {
        return failure_result<DecodeResult>(op, Status::NoDataInvalidArgument);
    }
    if (size < static_cast<size_t>(kHeaderBytes)) {
        return failure_result<DecodeResult>(op, Status::RedTruncated);
    }

    uint8_t header[kHeaderBytes];
    std::memcpy(header, data, kHeaderBytes);

    if (std::memcmp(header, kMagic.data(), kMagic.size()) != 0) {
        return failure_result<DecodeResult>(op, Status::RedMalformed);
    }
    const uint16_t version = get_u16_le(header + 4);
    const uint16_t flags = get_u16_le(header + 6);
    const uint32_t header_bytes = get_u32_le(header + 8);
    const uint32_t payload_crc = get_u32_le(header + 12);
    const uint64_t payload_size = get_u64_le(header + 16);
    uint8_t expected_sha[32];
    std::memcpy(expected_sha, header + 24, 32u);
    const uint32_t header_crc = get_u32_le(header + 56);

    if (version != kFormatVersion) {
        return failure_result<DecodeResult>(op,
                                             Status::RedUnsupportedVersion);
    }
    if (flags != 0u || header_bytes != kHeaderBytes) {
        return failure_result<DecodeResult>(op, Status::RedMalformed);
    }
    for (size_t i = 60u; i < kHeaderBytes; ++i) {
        if (header[i] != 0u) {
            return failure_result<DecodeResult>(op, Status::RedMalformed);
        }
    }
    uint8_t header_for_crc[kHeaderBytes];
    std::memcpy(header_for_crc, header, kHeaderBytes);
    put_u32_le(header_for_crc + 56, 0u);
    if (crc32_bytes(header_for_crc, kHeaderBytes) != header_crc) {
        return failure_result<DecodeResult>(op, Status::RedTamper);
    }

    if (payload_size > static_cast<uint64_t>(limits.max_serialized_bytes) ||
        payload_size > static_cast<uint64_t>(kHardMaxSerializedBytes)) {
        return failure_result<DecodeResult>(op, Status::RedLimitExceeded);
    }
    const uint64_t expected_total =
            static_cast<uint64_t>(kHeaderBytes) + payload_size;
    if (static_cast<uint64_t>(size) < expected_total) {
        return failure_result<DecodeResult>(op, Status::RedTruncated);
    }
    if (static_cast<uint64_t>(size) > expected_total) {
        return failure_result<DecodeResult>(op, Status::RedMalformed);
    }

    const uint8_t * payload_ptr = data + kHeaderBytes;
    if (crc32_bytes(payload_ptr, static_cast<size_t>(payload_size)) !=
        payload_crc) {
        return failure_result<DecodeResult>(op, Status::RedTamper);
    }
    uint8_t got_sha[32];
    sha256_bytes(payload_ptr, static_cast<size_t>(payload_size), got_sha);
    if (std::memcmp(got_sha, expected_sha, 32u) != 0) {
        return failure_result<DecodeResult>(op, Status::RedTamper);
    }

    std::vector<uint8_t> payload(payload_ptr, payload_ptr + payload_size);
    size_t pos = 0;
    uint32_t adapter_version = 0, layer = 0, rows = 0, cols = 0, rank = 0;
    uint32_t dtype_code = 0, rights_code = 0, priority_bits = 0;
    double alpha = 0.0, scale = 0.0;
    if (!take_u32(payload, pos, adapter_version) ||
        !take_u32(payload, pos, layer) ||
        !take_u32(payload, pos, rows) ||
        !take_u32(payload, pos, cols) ||
        !take_u32(payload, pos, rank) ||
        !take_u32(payload, pos, dtype_code) ||
        !take_u32(payload, pos, rights_code) ||
        !take_u32(payload, pos, priority_bits) ||
        !take_f64(payload, pos, alpha) ||
        !take_f64(payload, pos, scale)) {
        return failure_result<DecodeResult>(op, Status::RedMalformed);
    }

    if (dtype_code > 1u) {
        return failure_result<DecodeResult>(op,
                                             Status::NoDataUnsupportedDtype);
    }
    if (rights_code > 2u) {
        return failure_result<DecodeResult>(op, Status::NoDataInvalidArgument);
    }
    const DType dtype = static_cast<DType>(dtype_code);
    const Rights rights = static_cast<Rights>(rights_code);

    std::string adapter_id, tensor_name, model_id, provenance;
    if (!take_string(payload, pos, limits.max_id_bytes, adapter_id) ||
        !take_string(payload, pos, limits.max_name_bytes, tensor_name) ||
        !take_string(payload, pos, limits.max_model_id_bytes, model_id) ||
        !take_string(payload, pos, limits.max_provenance_bytes, provenance)) {
        return failure_result<DecodeResult>(op, Status::RedMalformed);
    }

    bool overflow = false;
    const uint64_t cells = checked_mul_u64(rows, cols, &overflow);
    const uint64_t b_count = checked_mul_u64(rows, rank, &overflow);
    const uint64_t a_count = checked_mul_u64(rank, cols, &overflow);
    if (rows == 0u || cols == 0u) {
        return failure_result<DecodeResult>(op,
                                             Status::RedDimensionInvalid);
    }
    if (rows > limits.max_rows || cols > limits.max_cols ||
        rank > limits.max_rank) {
        return failure_result<DecodeResult>(op, Status::RedLimitExceeded);
    }
    if (rank == 0u || rank > rows || rank > cols) {
        return failure_result<DecodeResult>(op, Status::RedRankInvalid);
    }
    if (cells > limits.max_matrix_elements ||
        b_count > limits.max_matrix_elements ||
        a_count > limits.max_matrix_elements) {
        return failure_result<DecodeResult>(op, Status::RedLimitExceeded);
    }

    const size_t elem_bytes = (dtype == DType::F16) ? 2u : 4u;
    if (b_count > (payload.size() - pos) / elem_bytes ||
        a_count > (payload.size() - pos) / elem_bytes -
                           static_cast<size_t>(b_count)) {
        return failure_result<DecodeResult>(op, Status::RedMalformed);
    }

    std::vector<double> b;
    std::vector<double> a;
    b.reserve(static_cast<size_t>(b_count));
    a.reserve(static_cast<size_t>(a_count));
    for (uint64_t i = 0; i < b_count; ++i) {
        double v = 0.0;
        if (dtype == DType::F16) {
            uint16_t bits = 0;
            if (!take_u16(payload, pos, bits)) {
                return failure_result<DecodeResult>(op, Status::RedMalformed);
            }
            v = f16_bits_to_double(bits);
        } else {
            uint32_t bits = 0;
            if (!take_u32(payload, pos, bits)) {
                return failure_result<DecodeResult>(op, Status::RedMalformed);
            }
            float f = 0.0f;
            std::memcpy(&f, &bits, sizeof(f));
            v = static_cast<double>(f);
        }
        if (!std::isfinite(v)) {
            return failure_result<DecodeResult>(op, Status::NoDataNonFinite);
        }
        b.push_back(v);
    }
    for (uint64_t i = 0; i < a_count; ++i) {
        double v = 0.0;
        if (dtype == DType::F16) {
            uint16_t bits = 0;
            if (!take_u16(payload, pos, bits)) {
                return failure_result<DecodeResult>(op, Status::RedMalformed);
            }
            v = f16_bits_to_double(bits);
        } else {
            uint32_t bits = 0;
            if (!take_u32(payload, pos, bits)) {
                return failure_result<DecodeResult>(op, Status::RedMalformed);
            }
            float f = 0.0f;
            std::memcpy(&f, &bits, sizeof(f));
            v = static_cast<double>(f);
        }
        if (!std::isfinite(v)) {
            return failure_result<DecodeResult>(op, Status::NoDataNonFinite);
        }
        a.push_back(v);
    }
    if (pos != payload.size()) {
        return failure_result<DecodeResult>(op, Status::RedMalformed);
    }

    Descriptor desc;
    desc.adapter_id = std::move(adapter_id);
    desc.adapter_version = adapter_version;
    desc.tensor_name = std::move(tensor_name);
    desc.layer = layer;
    desc.rows = rows;
    desc.cols = cols;
    desc.rank = rank;
    desc.alpha = alpha;
    desc.scale = scale;
    desc.dtype = dtype;
    desc.rights = rights;
    desc.model_id = std::move(model_id);
    desc.provenance = std::move(provenance);
    desc.priority = static_cast<int32_t>(priority_bits);
    desc.a = std::move(a);
    desc.b = std::move(b);

    st = validate_descriptor(desc, limits, &detail);
    if (st != Status::Ok) {
        DecodeResult r = failure_result<DecodeResult>(op, st);
        r.reason = detail.empty() ? status_token(st) : detail;
        return r;
    }
    if (desc.rights != Rights::Allowed) {
        return failure_result<DecodeResult>(op, Status::RedUnauthorized);
    }

    DecodeResult r;
    r.status = Status::Ok;
    r.reason = "OK";
    r.payload_sha256 = hex_digest(got_sha);
    r.artifact_sha256 = sha256_hex(data, size);
    r.descriptor = std::move(desc);
    r.receipt.operation = op;
    r.receipt.status = Status::Ok;
    fill_descriptor_receipt(r.receipt, r.descriptor);
    r.receipt.payload_sha256 = r.payload_sha256;
    r.receipt.artifact_sha256 = r.artifact_sha256;
    seal_receipt(r.receipt);
    return r;
}

DecodeResult deserialize_descriptor(const std::vector<uint8_t> & bytes,
                                    const Limits & limits) {
    if (bytes.empty()) {
        return deserialize_descriptor(nullptr, 0u, limits);
    }
    return deserialize_descriptor(bytes.data(), bytes.size(), limits);
}

// ---------------------------------------------------------------------------
// Delta computation
// ---------------------------------------------------------------------------

namespace {

Status compute_delta_internal(const Descriptor & desc,
                              std::vector<double> & delta,
                              std::vector<double> & elem_bounds,
                              double & max_abs_delta,
                              double & max_delta_bound) {
    const size_t rows = desc.rows;
    const size_t cols = desc.cols;
    const size_t rank = desc.rank;
    const size_t n = rows * cols;
    delta.assign(n, 0.0);
    elem_bounds.assign(n, 0.0);
    max_abs_delta = 0.0;
    max_delta_bound = 0.0;

    const double abs_scale = std::fabs(desc.scale);
    const double g_delta = gamma_n(static_cast<uint64_t>(rank) + 2u);
    for (size_t i = 0; i < rows; ++i) {
        for (size_t j = 0; j < cols; ++j) {
            double sum = 0.0;
            double abs_sum = 0.0;
            for (size_t k = 0; k < rank; ++k) {
                const double bv = desc.b[i * rank + k];
                const double av = desc.a[k * cols + j];
                const double term = bv * av;
                if (!std::isfinite(term)) {
                    return Status::RedOverflow;
                }
                sum += term;
                if (!std::isfinite(sum)) {
                    return Status::RedOverflow;
                }
                abs_sum += std::fabs(term);
                if (!std::isfinite(abs_sum)) {
                    return Status::RedOverflow;
                }
            }
            const double d = desc.scale * sum;
            if (!std::isfinite(d)) {
                return Status::RedOverflow;
            }
            const double bound = g_delta * abs_scale * abs_sum;
            if (!std::isfinite(bound)) {
                return Status::RedOverflow;
            }
            const size_t idx = i * cols + j;
            delta[idx] = d;
            elem_bounds[idx] = bound;
            max_abs_delta = std::max(max_abs_delta, std::fabs(d));
            max_delta_bound = std::max(max_delta_bound, bound);
        }
    }
    if (!std::isfinite(max_abs_delta) || !std::isfinite(max_delta_bound)) {
        return Status::RedOverflow;
    }
    return Status::Ok;
}

std::string compute_payload_sha(const Descriptor & desc) {
    const std::vector<uint8_t> payload = encode_payload(desc);
    return sha256_hex(payload.data(), payload.size());
}

} // namespace

DeltaResult compute_delta(const Descriptor & desc, const Limits & limits) {
    const char * op = "compute-delta";
    std::string detail;
    Status st = validate_descriptor(desc, limits, &detail);
    if (st != Status::Ok) {
        DeltaResult r = failure_result<DeltaResult>(op, st);
        r.reason = detail.empty() ? status_token(st) : detail;
        return r;
    }
    if (desc.rights != Rights::Allowed) {
        DeltaResult r = failure_result<DeltaResult>(op, Status::RedUnauthorized);
        r.rows = desc.rows;
        r.cols = desc.cols;
        r.rank = desc.rank;
        fill_descriptor_receipt(r.receipt, desc);
        seal_receipt(r.receipt);
        return r;
    }

    std::vector<double> elem_bounds;
    DeltaResult r;
    st = compute_delta_internal(desc, r.delta, elem_bounds,
                                r.max_abs_delta, r.max_abs_error_bound);
    if (st != Status::Ok) {
        DeltaResult failed = failure_result<DeltaResult>(op, st);
        failed.rows = desc.rows;
        failed.cols = desc.cols;
        failed.rank = desc.rank;
        fill_descriptor_receipt(failed.receipt, desc);
        seal_receipt(failed.receipt);
        return failed;
    }
    r.status = Status::Ok;
    r.reason = "OK";
    r.rows = desc.rows;
    r.cols = desc.cols;
    r.rank = desc.rank;
    const std::string payload_sha = compute_payload_sha(desc);
    r.receipt.operation = op;
    r.receipt.status = Status::Ok;
    fill_descriptor_receipt(r.receipt, desc);
    r.receipt.payload_sha256 = payload_sha;
    r.receipt.max_abs_delta = r.max_abs_delta;
    r.receipt.error_bound = r.max_abs_error_bound;
    seal_receipt(r.receipt);
    return r;
}

ApplyResult apply_delta(const std::vector<double> & base,
                        const Descriptor & desc,
                        Direction direction,
                        const Limits & limits) {
    const char * op = "apply";
    std::string detail;
    Status st = validate_descriptor(desc, limits, &detail);
    if (st != Status::Ok) {
        ApplyResult r = failure_result<ApplyResult>(op, st);
        r.direction = direction;
        r.reason = detail.empty() ? status_token(st) : detail;
        return r;
    }
    if (desc.rights != Rights::Allowed) {
        ApplyResult r = failure_result<ApplyResult>(op, Status::RedUnauthorized);
        r.direction = direction;
        r.rows = desc.rows;
        r.cols = desc.cols;
        fill_descriptor_receipt(r.receipt, desc);
        seal_receipt(r.receipt);
        return r;
    }

    const size_t n = static_cast<size_t>(desc.rows) * desc.cols;
    if (base.size() != n) {
        ApplyResult r = failure_result<ApplyResult>(op,
                                                     Status::RedShapeMismatch);
        r.direction = direction;
        return r;
    }
    if (!all_finite(base)) {
        ApplyResult r = failure_result<ApplyResult>(op, Status::NoDataNonFinite);
        r.direction = direction;
        return r;
    }

    std::vector<double> delta;
    std::vector<double> elem_bounds;
    double max_abs_delta = 0.0;
    double max_delta_bound = 0.0;
    st = compute_delta_internal(desc, delta, elem_bounds,
                                max_abs_delta, max_delta_bound);
    if (st != Status::Ok) {
        ApplyResult r = failure_result<ApplyResult>(op, st);
        r.direction = direction;
        r.rows = desc.rows;
        r.cols = desc.cols;
        fill_descriptor_receipt(r.receipt, desc);
        seal_receipt(r.receipt);
        return r;
    }

    const double sign = (direction == Direction::Add) ? 1.0 : -1.0;
    const double g_add = gamma_n(1u);
    std::vector<double> out(n, 0.0);
    double op_bound = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double value = base[i] + sign * delta[i];
        if (!std::isfinite(value)) {
            ApplyResult r = failure_result<ApplyResult>(op,
                                                         Status::RedOverflow);
            r.direction = direction;
            return r;
        }
        const double round_bound = g_add *
                                   (std::fabs(base[i]) + std::fabs(delta[i]));
        const double bound = elem_bounds[i] + round_bound;
        if (!std::isfinite(bound)) {
            ApplyResult r = failure_result<ApplyResult>(op,
                                                         Status::RedOverflow);
            r.direction = direction;
            return r;
        }
        out[i] = value;
        op_bound = std::max(op_bound, bound);
    }

    ApplyResult r;
    r.status = Status::Ok;
    r.reason = "OK";
    r.rows = desc.rows;
    r.cols = desc.cols;
    r.direction = direction;
    r.delta = std::move(delta);
    r.weights = std::move(out);
    r.error_bounds.delta_abs_bound = max_delta_bound;
    r.error_bounds.operation_abs_bound = op_bound;
    const std::string payload_sha = compute_payload_sha(desc);
    r.receipt.operation = op;
    r.receipt.status = Status::Ok;
    fill_descriptor_receipt(r.receipt, desc);
    r.receipt.payload_sha256 = payload_sha;
    r.receipt.max_abs_delta = max_abs_delta;
    r.receipt.error_bound = op_bound;
    seal_receipt(r.receipt);
    return r;
}

ApplyResult apply_inverse(const std::vector<double> & weights,
                          const Descriptor & desc,
                          const Limits & limits) {
    return apply_delta(weights, desc, Direction::Subtract, limits);
}

// ---------------------------------------------------------------------------
// Multi-adapter merge
// ---------------------------------------------------------------------------

MergeResult merge_adapters(const std::vector<double> & base,
                           const std::vector<Descriptor> & adapters,
                           const Limits & limits,
                           const MergeOptions & options) {
    const char * op = "merge";
    std::string detail;
    Status st = validate_limits(limits, &detail);
    if (st != Status::Ok) {
        MergeResult r = failure_result<MergeResult>(op, st);
        r.reason = detail.empty() ? status_token(st) : detail;
        return r;
    }
    if (adapters.empty()) {
        return failure_result<MergeResult>(op, Status::NoDataEmpty);
    }
    if (adapters.size() > limits.max_merge_adapters) {
        return failure_result<MergeResult>(op, Status::RedLimitExceeded);
    }

    for (const Descriptor & d : adapters) {
        st = validate_descriptor(d, limits, &detail);
        if (st != Status::Ok) {
            MergeResult r = failure_result<MergeResult>(op, st);
            r.reason = detail.empty() ? status_token(st) : detail;
            return r;
        }
        if (d.rights != Rights::Allowed) {
            return failure_result<MergeResult>(op, Status::RedUnauthorized);
        }
    }

    const Descriptor & first = adapters.front();
    for (size_t i = 1u; i < adapters.size(); ++i) {
        const Descriptor & d = adapters[i];
        if (d.rows != first.rows || d.cols != first.cols ||
            d.layer != first.layer || d.tensor_name != first.tensor_name) {
            return failure_result<MergeResult>(op, Status::RedConflict);
        }
        if (!d.model_id.empty() && !first.model_id.empty() &&
            d.model_id != first.model_id) {
            return failure_result<MergeResult>(op, Status::RedConflict);
        }
    }

    const size_t n = static_cast<size_t>(first.rows) * first.cols;
    if (base.size() != n) {
        return failure_result<MergeResult>(op, Status::RedShapeMismatch);
    }
    if (!all_finite(base)) {
        return failure_result<MergeResult>(op, Status::NoDataNonFinite);
    }

    for (size_t i = 0; i < adapters.size(); ++i) {
        for (size_t j = i + 1u; j < adapters.size(); ++j) {
            if (!adapters[i].adapter_id.empty() &&
                adapters[i].adapter_id == adapters[j].adapter_id &&
                adapters[i].adapter_version == adapters[j].adapter_version) {
                return failure_result<MergeResult>(op, Status::RedConflict);
            }
            if (options.reject_priority_ties &&
                adapters[i].priority == adapters[j].priority) {
                return failure_result<MergeResult>(op, Status::RedConflict);
            }
        }
    }

    std::vector<uint32_t> order(adapters.size());
    std::iota(order.begin(), order.end(), 0u);
    std::stable_sort(order.begin(), order.end(),
                     [&adapters](uint32_t lhs, uint32_t rhs) {
                         return adapters[lhs].priority <
                                adapters[rhs].priority;
                     });

    std::vector<double> accum(n, 0.0);
    std::vector<double> accum_bound(n, 0.0);
    const double g_add = gamma_n(1u);
    std::string order_text = "[";
    std::string payload_concat;
    for (size_t oi = 0; oi < order.size(); ++oi) {
        const uint32_t idx = order[oi];
        if (oi != 0u) {
            order_text += ",";
        }
        order_text += std::to_string(idx);
        payload_concat += compute_payload_sha(adapters[idx]);

        std::vector<double> di;
        std::vector<double> ebi;
        double max_d = 0.0;
        double max_b = 0.0;
        st = compute_delta_internal(adapters[idx], di, ebi, max_d, max_b);
        if (st != Status::Ok) {
            MergeResult r = failure_result<MergeResult>(op, st);
            r.rows = first.rows;
            r.cols = first.cols;
            r.receipt.adapter_count = static_cast<uint32_t>(adapters.size());
            fill_descriptor_receipt(r.receipt, first);
            seal_receipt(r.receipt);
            return r;
        }
        for (size_t e = 0; e < n; ++e) {
            const double next = accum[e] + di[e];
            if (!std::isfinite(next)) {
                return failure_result<MergeResult>(op, Status::RedOverflow);
            }
            const double round_bound = g_add *
                                       (std::fabs(accum[e]) + std::fabs(di[e]));
            const double next_bound = accum_bound[e] + ebi[e] + round_bound;
            if (!std::isfinite(round_bound) ||
                !std::isfinite(next_bound)) {
                return failure_result<MergeResult>(op, Status::RedOverflow);
            }
            accum[e] = next;
            accum_bound[e] = next_bound;
        }
    }
    order_text += "]";

    std::vector<double> out(n, 0.0);
    double max_abs_delta = 0.0;
    double max_op_bound = 0.0;
    for (size_t e = 0; e < n; ++e) {
        const double value = base[e] + accum[e];
        if (!std::isfinite(value)) {
            return failure_result<MergeResult>(op, Status::RedOverflow);
        }
        const double round_bound = g_add *
                                   (std::fabs(base[e]) + std::fabs(accum[e]));
        const double bound = accum_bound[e] + round_bound;
        if (!std::isfinite(round_bound) || !std::isfinite(bound)) {
            return failure_result<MergeResult>(op, Status::RedOverflow);
        }
        out[e] = value;
        max_abs_delta = std::max(max_abs_delta, std::fabs(accum[e]));
        max_op_bound = std::max(max_op_bound, bound);
    }

    MergeResult r;
    r.status = Status::Ok;
    r.reason = "OK";
    r.rows = first.rows;
    r.cols = first.cols;
    r.adapter_count = static_cast<uint32_t>(adapters.size());
    r.applied_order = order;
    r.delta = std::move(accum);
    r.weights = std::move(out);
    r.max_abs_delta = max_abs_delta;
    r.error_bound = max_op_bound;
    r.receipt.operation = op;
    r.receipt.status = Status::Ok;
    fill_descriptor_receipt(r.receipt, first);
    r.receipt.adapter_count = r.adapter_count;
    r.receipt.payload_sha256 = sha256_hex(payload_concat);
    r.receipt.order_sha256 = sha256_hex(order_text);
    r.receipt.max_abs_delta = max_abs_delta;
    r.receipt.error_bound = max_op_bound;
    seal_receipt(r.receipt);
    return r;
}

// ---------------------------------------------------------------------------
// Quantized-dequantized base control
// ---------------------------------------------------------------------------

QuantizedBase quantize_dequantize_base(const std::vector<double> & base,
                                       uint32_t rows,
                                       uint32_t cols,
                                       uint32_t bits,
                                       bool per_row,
                                       const Limits & limits) {
    const char * op = "quantize-dequantize";
    std::string detail;
    Status st = validate_limits(limits, &detail);
    if (st != Status::Ok) {
        QuantizedBase r = failure_result<QuantizedBase>(op, st);
        r.reason = detail.empty() ? status_token(st) : detail;
        return r;
    }
    if (bits != 4u && bits != 8u) {
        return failure_result<QuantizedBase>(op, Status::NoDataInvalidArgument);
    }
    if (rows == 0u || cols == 0u) {
        return failure_result<QuantizedBase>(op, Status::RedDimensionInvalid);
    }
    if (rows > limits.max_rows || cols > limits.max_cols) {
        return failure_result<QuantizedBase>(op, Status::RedLimitExceeded);
    }
    const uint64_t n64 = static_cast<uint64_t>(rows) * cols;
    if (n64 > limits.max_matrix_elements) {
        return failure_result<QuantizedBase>(op, Status::RedLimitExceeded);
    }
    const size_t n = static_cast<size_t>(n64);
    if (base.size() != n) {
        return failure_result<QuantizedBase>(op, Status::RedShapeMismatch);
    }
    if (!all_finite(base)) {
        return failure_result<QuantizedBase>(op, Status::NoDataNonFinite);
    }

    const uint32_t qmax = (1u << (bits - 1u)) - 1u;
    const double eps = std::numeric_limits<double>::epsilon();
    std::vector<double> dq(n, 0.0);
    std::vector<double> scales;
    double max_abs_error = 0.0;
    double max_bound = 0.0;

    auto quantize_range = [&](size_t begin, size_t end, double max_abs) {
        const double scale = (max_abs == 0.0)
                                     ? 0.0
                                     : max_abs / static_cast<double>(qmax);
        scales.push_back(scale);
        double bound = 0.0;
        if (scale != 0.0) {
            bound = scale * 0.5 +
                    32.0 * eps * std::max(1.0, max_abs);
        }
        for (size_t idx = begin; idx < end; ++idx) {
            double out = 0.0;
            if (scale != 0.0) {
                double q = round_half_away(base[idx] / scale);
                if (q > static_cast<double>(qmax)) {
                    q = static_cast<double>(qmax);
                }
                if (q < -static_cast<double>(qmax)) {
                    q = -static_cast<double>(qmax);
                }
                out = q * scale;
            }
            if (!std::isfinite(out) || !std::isfinite(bound)) {
                return Status::RedOverflow;
            }
            dq[idx] = out;
            const double err = std::fabs(out - base[idx]);
            if (!std::isfinite(err)) {
                return Status::RedOverflow;
            }
            max_abs_error = std::max(max_abs_error, err);
            max_bound = std::max(max_bound, bound);
        }
        return Status::Ok;
    };

    if (per_row) {
        scales.reserve(rows);
        for (uint32_t i = 0; i < rows; ++i) {
            const size_t begin = static_cast<size_t>(i) * cols;
            const size_t end = begin + cols;
            double max_abs = 0.0;
            for (size_t idx = begin; idx < end; ++idx) {
                max_abs = std::max(max_abs, std::fabs(base[idx]));
            }
            st = quantize_range(begin, end, max_abs);
            if (st != Status::Ok) {
                return failure_result<QuantizedBase>(op, st);
            }
        }
    } else {
        double max_abs = 0.0;
        for (const double v : base) {
            max_abs = std::max(max_abs, std::fabs(v));
        }
        st = quantize_range(0u, n, max_abs);
        if (st != Status::Ok) {
            return failure_result<QuantizedBase>(op, st);
        }
    }

    QuantizedBase r;
    r.status = Status::Ok;
    r.reason = "OK";
    r.rows = rows;
    r.cols = cols;
    r.bits = bits;
    r.per_row = per_row;
    r.dequantized = std::move(dq);
    r.scales = std::move(scales);
    r.max_abs_error = max_abs_error;
    r.error_bound = max_bound;
    r.receipt.operation = op;
    r.receipt.status = Status::Ok;
    r.receipt.rows = rows;
    r.receipt.cols = cols;
    r.receipt.quant_bits = bits;
    r.receipt.elements = n64;
    r.receipt.max_abs_error = max_abs_error;
    r.receipt.error_bound = max_bound;
    seal_receipt(r.receipt);
    return r;
}

QuantizedComparison compare_merge_quantized_base(
        const std::vector<double> & base,
        const std::vector<Descriptor> & adapters,
        uint32_t bits,
        bool per_row,
        const Limits & limits,
        const MergeOptions & options) {
    const char * op = "compare-quantized-merge";
    const MergeResult exact = merge_adapters(base, adapters, limits, options);
    if (!exact.ok()) {
        return failure_result<QuantizedComparison>(op, exact.status);
    }

    QuantizedBase quant = quantize_dequantize_base(
            base, exact.rows, exact.cols, bits, per_row, limits);
    if (!quant.ok()) {
        return failure_result<QuantizedComparison>(op, quant.status);
    }
    MergeResult qmerge = merge_adapters(quant.dequantized, adapters,
                                        limits, options);
    if (!qmerge.ok()) {
        return failure_result<QuantizedComparison>(op, qmerge.status);
    }

    const uint32_t rows = exact.rows;
    const uint32_t cols = exact.cols;
    const size_t n = static_cast<size_t>(rows) * cols;
    const double g_add = gamma_n(1u);
    double exact_err = 0.0;
    double quant_err = 0.0;
    double q_vs_e = 0.0;
    double delta_pres = 0.0;
    double delta_pres_bound = 0.0;

    for (uint32_t i = 0; i < rows; ++i) {
        for (uint32_t j = 0; j < cols; ++j) {
            const size_t e = static_cast<size_t>(i) * cols + j;
            long double ref = static_cast<long double>(base[e]);
            for (const uint32_t idx : exact.applied_order) {
                const Descriptor & d = adapters[idx];
                const uint32_t r = d.rank;
                long double dot = 0.0L;
                for (uint32_t k = 0; k < r; ++k) {
                    dot += static_cast<long double>(d.b[static_cast<size_t>(i) * r + k]) *
                           static_cast<long double>(d.a[static_cast<size_t>(k) * cols + j]);
                }
                ref += static_cast<long double>(d.scale) * dot;
            }
            const double de = static_cast<double>(
                    std::fabs(static_cast<long double>(exact.weights[e]) - ref));
            const double dq = static_cast<double>(
                    std::fabs(static_cast<long double>(qmerge.weights[e]) - ref));
            const double dx = std::fabs(qmerge.weights[e] - exact.weights[e]);
            if (!std::isfinite(de) || !std::isfinite(dq) ||
                !std::isfinite(dx)) {
                return failure_result<QuantizedComparison>(op,
                                                           Status::RedOverflow);
            }
            const double qw = qmerge.weights[e];
            const double qb = quant.dequantized[e];
            const double ew = exact.weights[e];
            const double bv = base[e];
            const double dq_delta = qw - qb;
            const double exact_delta = ew - bv;
            const double dp = std::fabs(dq_delta - exact_delta);
            const double dp_bound =
                    exact.error_bound + qmerge.error_bound +
                    g_add * ((std::fabs(qw) + std::fabs(qb)) +
                             (std::fabs(ew) + std::fabs(bv))) +
                    g_add * (std::fabs(dq_delta) + std::fabs(exact_delta));
            if (!std::isfinite(dp) || !std::isfinite(dp_bound)) {
                return failure_result<QuantizedComparison>(op,
                                                           Status::RedOverflow);
            }
            exact_err = std::max(exact_err, de);
            quant_err = std::max(quant_err, dq);
            q_vs_e = std::max(q_vs_e, dx);
            delta_pres = std::max(delta_pres, dp);
            delta_pres_bound = std::max(delta_pres_bound, dp_bound);
        }
    }

    QuantizedComparison r;
    r.status = Status::Ok;
    r.reason = "OK";
    r.rows = rows;
    r.cols = cols;
    r.bits = bits;
    r.per_row = per_row;
    r.adapter_count = exact.adapter_count;
    r.applied_order = exact.applied_order;
    r.quantized_base = std::move(quant);
    r.quantized_merge = std::move(qmerge);
    r.base_quantization_max_abs_error = r.quantized_base.max_abs_error;
    r.base_quantization_error_bound = r.quantized_base.error_bound;
    r.exact_merge_max_abs_error = exact_err;
    r.quantized_merge_max_abs_error = quant_err;
    r.quantized_vs_exact_max_abs_error = q_vs_e;
    r.delta_preservation_max_abs_error = delta_pres;
    r.delta_preservation_bound = delta_pres_bound;
    r.quantized_worse_than_exact = quant_err > exact_err;

    r.receipt.operation = op;
    r.receipt.status = Status::Ok;
    r.receipt.rows = rows;
    r.receipt.cols = cols;
    r.receipt.quant_bits = bits;
    r.receipt.elements = n;
    r.receipt.adapter_count = exact.adapter_count;
    r.receipt.tensor_name = exact.receipt.tensor_name;
    r.receipt.layer = exact.receipt.layer;
    r.receipt.rank = exact.receipt.rank;
    r.receipt.adapter_version = exact.receipt.adapter_version;
    r.receipt.adapter_id = exact.receipt.adapter_id;
    r.receipt.payload_sha256 = r.quantized_merge.receipt.payload_sha256;
    r.receipt.artifact_sha256 = std::string{};
    r.receipt.order_sha256 = exact.receipt.order_sha256;
    r.receipt.max_abs_delta = q_vs_e;
    r.receipt.max_abs_error = quant_err;
    r.receipt.error_bound =
            r.quantized_base.error_bound + r.quantized_merge.error_bound;
    if (!std::isfinite(r.receipt.error_bound)) {
        return failure_result<QuantizedComparison>(op, Status::RedOverflow);
    }
    seal_receipt(r.receipt);
    // Keep exact_merge populated in the successful result.
    r.exact_merge = exact;
    return r;
}

} // namespace lora_delta
} // namespace cyber_llama
