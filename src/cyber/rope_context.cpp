#include "cyber_llama/rope_context.hpp"

#include <algorithm>
#include <cerrno>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace cyber_llama {
namespace rope {

namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr double kTwoPi = 2.0 * kPi;

// ---------------------------------------------------------------------------
// Small helpers
// ---------------------------------------------------------------------------

RopeStatus fail(RopeStatus status, std::string * reason) {
    if (reason != nullptr) {
        *reason = rope_status_reason(status);
    }
    return status;
}

const char * jbool(bool value) noexcept { return value ? "true" : "false"; }

std::string format_double(double value) {
    if (value == 0.0) {
        return "0"; // normalizes -0
    }
    char buf[40];
    std::snprintf(buf, sizeof(buf), "%.17g", value);
    return std::string(buf);
}

void append_double_array(std::string * out, const std::vector<double> & values) {
    out->push_back('[');
    for (size_t i = 0; i < values.size(); ++i) {
        if (i != 0) {
            out->push_back(',');
        }
        out->append(format_double(values[i]));
    }
    out->push_back(']');
}

std::string lower_trim(const std::string & text) {
    size_t begin = 0;
    size_t end = text.size();
    while (begin < end && std::isspace(static_cast<unsigned char>(text[begin])) != 0) {
        ++begin;
    }
    while (end > begin && std::isspace(static_cast<unsigned char>(text[end - 1])) != 0) {
        --end;
    }
    std::string out;
    out.reserve(end - begin);
    for (size_t i = begin; i < end; ++i) {
        out.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(text[i]))));
    }
    return out;
}

bool parse_double_strict(const std::string & text, double * out) {
    if (out == nullptr || text.empty()) {
        return false;
    }
    const char * begin = text.c_str();
    char * end = nullptr;
    errno = 0;
    const double value = std::strtod(begin, &end);
    if (end == begin || errno == ERANGE || end == nullptr || *end != '\0') {
        return false;
    }
    if (!std::isfinite(value)) {
        return false;
    }
    *out = value;
    return true;
}

double clamp_double(double value, double low, double high) {
    return std::min(high, std::max(low, value));
}

bool is_sha256_hex(const std::string & text) {
    if (text.size() != 64u) {
        return false;
    }
    for (char c : text) {
        const bool ok = (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
        if (!ok) {
            return false;
        }
    }
    return true;
}

// ---------------------------------------------------------------------------
// SHA-256 (self-contained, deterministic)
// ---------------------------------------------------------------------------

uint32_t rotr32(uint32_t value, uint32_t amount) noexcept {
    return (value >> amount) | (value << (32u - amount));
}

class Sha256 {
public:
    Sha256()
        : h_{0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
             0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u},
          length_(0), block_len_(0) {
        std::memset(block_, 0, sizeof(block_));
    }

    void update(const unsigned char * data, size_t length) {
        length_ += length;
        while (length > 0) {
            const size_t take = std::min(length, sizeof(block_) - block_len_);
            std::memcpy(block_ + block_len_, data, take);
            block_len_ += take;
            data += take;
            length -= take;
            if (block_len_ == sizeof(block_)) {
                compress(block_);
                block_len_ = 0;
            }
        }
    }

    void update(const std::string & text) {
        update(reinterpret_cast<const unsigned char *>(text.data()), text.size());
    }

    std::string hex() {
        const uint64_t bit_length = length_ * 8u;
        const unsigned char marker = 0x80;
        update(&marker, 1);
        const unsigned char zero = 0;
        while (block_len_ != 56u) {
            update(&zero, 1);
        }
        unsigned char length_bytes[8];
        for (int i = 0; i < 8; ++i) {
            length_bytes[i] = static_cast<unsigned char>((bit_length >> (56 - 8 * i)) & 0xffu);
        }
        update(length_bytes, sizeof(length_bytes));
        char out[65];
        for (int i = 0; i < 8; ++i) {
            std::snprintf(out + 8 * i, 9, "%08x", static_cast<unsigned>(h_[i]));
        }
        return std::string(out, 64);
    }

private:
    void compress(const unsigned char * block) {
        static constexpr uint32_t k[64] = {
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
        uint32_t a = h_[0];
        uint32_t b = h_[1];
        uint32_t c = h_[2];
        uint32_t d = h_[3];
        uint32_t e = h_[4];
        uint32_t f = h_[5];
        uint32_t g = h_[6];
        uint32_t hh = h_[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t s1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
            const uint32_t ch = (e & f) ^ (~e & g);
            const uint32_t t1 = hh + s1 + ch + k[i] + w[i];
            const uint32_t s0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t t2 = s0 + maj;
            hh = g;
            g = f;
            f = e;
            e = d + t1;
            d = c;
            c = b;
            b = a;
            a = t1 + t2;
        }
        h_[0] += a;
        h_[1] += b;
        h_[2] += c;
        h_[3] += d;
        h_[4] += e;
        h_[5] += f;
        h_[6] += g;
        h_[7] += hh;
    }

    uint32_t h_[8];
    uint64_t length_;
    size_t block_len_;
    unsigned char block_[64];
};

// Wavelength boundary for YaRN: pair i has wavelength 2*pi*base^(2i/d); the
// boundary where that wavelength equals n_ctx_orig / beta is
// i = d * ln(n_ctx_orig / (beta * 2*pi)) / (2 * ln(base)).
double yarn_corr_dim(uint32_t dim, double n_ctx_orig, double base, double beta) noexcept {
    return static_cast<double>(dim) * std::log(n_ctx_orig / (beta * kTwoPi)) /
           (2.0 * std::log(base));
}

} // namespace

// ---------------------------------------------------------------------------
// Status
// ---------------------------------------------------------------------------

const char * rope_status_name(RopeStatus status) noexcept {
    switch (status) {
    case RopeStatus::Ok:                    return "ok";
    case RopeStatus::InvalidArgument:       return "invalid-argument";
    case RopeStatus::InvalidRopeDim:        return "invalid-rope-dim";
    case RopeStatus::InvalidFreqBase:       return "invalid-freq-base";
    case RopeStatus::InvalidScaling:        return "invalid-scaling";
    case RopeStatus::NonFinite:             return "non-finite";
    case RopeStatus::PositionOutOfBounds:   return "position-out-of-bounds";
    case RopeStatus::UnsupportedScaling:    return "unsupported-scaling";
    case RopeStatus::MissingField:          return "missing-field";
    case RopeStatus::OverContext:           return "over-context";
    case RopeStatus::ExtrapolationExceeded: return "extrapolation-exceeded";
    case RopeStatus::EmptyTable:            return "empty-table";
    case RopeStatus::Tampered:              return "tampered";
    case RopeStatus::InsufficientKvBudget:  return "insufficient-kv-budget";
    case RopeStatus::UnsupportedRopeType:   return "unsupported-rope-type";
    case RopeStatus::RopeDisabled:          return "rope-disabled";
    }
    return "unknown";
}

const char * rope_status_reason(RopeStatus status) noexcept {
    switch (status) {
    case RopeStatus::Ok:                    return "OK";
    case RopeStatus::InvalidArgument:       return "RED:invalid-argument";
    case RopeStatus::InvalidRopeDim:        return "RED:invalid-rope-dim";
    case RopeStatus::InvalidFreqBase:       return "RED:invalid-freq-base";
    case RopeStatus::InvalidScaling:        return "RED:invalid-scaling";
    case RopeStatus::NonFinite:             return "RED:non-finite";
    case RopeStatus::PositionOutOfBounds:   return "RED:position-out-of-bounds";
    case RopeStatus::UnsupportedScaling:    return "NODATA:unsupported-scaling";
    case RopeStatus::MissingField:          return "NODATA:missing-field";
    case RopeStatus::OverContext:           return "RED:over-context";
    case RopeStatus::ExtrapolationExceeded: return "RED:extrapolation-exceeded";
    case RopeStatus::EmptyTable:            return "RED:empty-table";
    case RopeStatus::Tampered:              return "RED:tampered";
    case RopeStatus::InsufficientKvBudget:  return "RED:insufficient-kv-budget";
    case RopeStatus::UnsupportedRopeType:   return "NODATA:unsupported-rope-type";
    case RopeStatus::RopeDisabled:          return "NODATA:rope-disabled";
    }
    return "NODATA:unknown-status";
}

bool rope_status_is_ok(RopeStatus status) noexcept { return status == RopeStatus::Ok; }

bool rope_status_fail_closed(RopeStatus status) noexcept {
    return status != RopeStatus::Ok;
}

// ---------------------------------------------------------------------------
// Policy names
// ---------------------------------------------------------------------------

const char * rope_scaling_kind_name(RopeScalingKind kind) noexcept {
    switch (kind) {
    case RopeScalingKind::None:   return "none";
    case RopeScalingKind::Linear: return "linear";
    case RopeScalingKind::Ntk:    return "ntk";
    case RopeScalingKind::Yarn:   return "yarn";
    }
    return "unknown";
}

const char * rope_layout_name(RopeLayout layout) noexcept {
    switch (layout) {
    case RopeLayout::HalfSplit: return "half-split";
    case RopeLayout::Adjacent:  return "adjacent";
    }
    return "unknown";
}

const char * context_policy_name(ContextPolicy policy) noexcept {
    switch (policy) {
    case ContextPolicy::Reject:             return "reject";
    case ContextPolicy::ClampToNative:      return "clamp-to-native";
    case ContextPolicy::AllowExtrapolation: return "allow-extrapolation";
    }
    return "unknown";
}

// ---------------------------------------------------------------------------
// Descriptor validation
// ---------------------------------------------------------------------------

RopeStatus validate_rope_descriptor(const RopeDescriptor & d, std::string * reason) {
    if (d.rope_dim == 0 || (d.rope_dim % 2u) != 0 || d.rope_dim > kMaxRopeDim) {
        return fail(RopeStatus::InvalidRopeDim, reason);
    }
    if (d.head_dim != 0 && d.rope_dim > d.head_dim) {
        return fail(RopeStatus::InvalidRopeDim, reason);
    }
    if (!std::isfinite(d.freq_base)) {
        return fail(RopeStatus::NonFinite, reason);
    }
    if (!(d.freq_base > 1.0) || d.freq_base > kMaxFreqBase) {
        return fail(RopeStatus::InvalidFreqBase, reason);
    }
    if (d.imrope && d.layout != RopeLayout::Adjacent) {
        return fail(RopeStatus::InvalidArgument, reason);
    }
    if (d.sliding_window && d.sliding_window_size == 0) {
        return fail(RopeStatus::InvalidArgument, reason);
    }
    if (d.sliding_window_size > kMaxContextTokens || d.n_ctx_train > kMaxContextTokens) {
        return fail(RopeStatus::InvalidArgument, reason);
    }
    const RopeScaling & s = d.scaling;
    if (!std::isfinite(s.factor) || s.factor <= 0.0 || s.factor > kMaxScalingFactor) {
        return fail(RopeStatus::InvalidScaling, reason);
    }
    if (!std::isfinite(s.original_max_position) || s.original_max_position < 0.0) {
        return fail(RopeStatus::InvalidScaling, reason);
    }
    if (!std::isfinite(s.beta_fast) || !std::isfinite(s.beta_slow) ||
        s.beta_slow <= 0.0 || s.beta_fast <= s.beta_slow) {
        return fail(RopeStatus::InvalidScaling, reason);
    }
    if (!std::isfinite(s.extrapolation_factor) || s.extrapolation_factor < 0.0 ||
        s.extrapolation_factor > 1.0) {
        return fail(RopeStatus::InvalidScaling, reason);
    }
    if (!std::isfinite(s.attn_factor) || s.attn_factor < 0.0) {
        return fail(RopeStatus::InvalidScaling, reason);
    }
    if (reason != nullptr) {
        *reason = "OK";
    }
    return RopeStatus::Ok;
}

// ---------------------------------------------------------------------------
// Frequencies
// ---------------------------------------------------------------------------

RopeStatus rope_base_inv_freq(const RopeDescriptor & d, std::vector<double> * out,
                              std::string * reason) {
    if (out == nullptr) {
        return fail(RopeStatus::InvalidArgument, reason);
    }
    const RopeStatus status = validate_rope_descriptor(d, reason);
    if (status != RopeStatus::Ok) {
        return status;
    }
    const uint32_t half = d.rope_dim / 2u;
    out->assign(half, 0.0);
    for (uint32_t i = 0; i < half; ++i) {
        const double exponent = -2.0 * static_cast<double>(i) / static_cast<double>(d.rope_dim);
        const double value = std::pow(d.freq_base, exponent);
        if (!std::isfinite(value) || value <= 0.0) {
            return fail(RopeStatus::NonFinite, reason);
        }
        (*out)[i] = value;
    }
    if (reason != nullptr) {
        *reason = "OK";
    }
    return RopeStatus::Ok;
}

double rope_yarn_ramp(double low, double high, uint32_t pair_index) noexcept {
    const double y = (static_cast<double>(pair_index) - low) / std::max(0.001, high - low);
    return 1.0 - std::min(1.0, std::max(0.0, y));
}

double rope_yarn_mscale(const RopeScaling & scaling) noexcept {
    if (scaling.attn_factor > 0.0) {
        return scaling.attn_factor;
    }
    if (scaling.kind == RopeScalingKind::Yarn && scaling.factor > 1.0) {
        return 0.1 * std::log(scaling.factor) + 1.0;
    }
    return 1.0;
}

RopeStatus rope_scaled_inv_freq(const RopeDescriptor & d, std::vector<double> * out,
                                std::string * reason) {
    if (out == nullptr) {
        return fail(RopeStatus::InvalidArgument, reason);
    }
    std::vector<double> native;
    RopeStatus status = rope_base_inv_freq(d, &native, reason);
    if (status != RopeStatus::Ok) {
        return status;
    }
    const uint32_t half = d.rope_dim / 2u;
    out->assign(half, 0.0);
    const RopeScaling & s = d.scaling;
    switch (s.kind) {
    case RopeScalingKind::None:
        *out = native;
        break;
    case RopeScalingKind::Linear:
        for (uint32_t i = 0; i < half; ++i) {
            (*out)[i] = native[i] / s.factor;
        }
        break;
    case RopeScalingKind::Ntk: {
        if (d.rope_dim <= 2u) {
            if (reason != nullptr) {
                *reason = "NODATA:ntk-needs-dim-gt-2";
            }
            return RopeStatus::UnsupportedScaling;
        }
        const double exponent =
            static_cast<double>(d.rope_dim) / static_cast<double>(d.rope_dim - 2u);
        const double scaled_base = d.freq_base * std::pow(s.factor, exponent);
        if (!std::isfinite(scaled_base) || scaled_base <= 1.0) {
            return fail(RopeStatus::NonFinite, reason);
        }
        for (uint32_t i = 0; i < half; ++i) {
            const double power = -2.0 * static_cast<double>(i) / static_cast<double>(d.rope_dim);
            const double value = std::pow(scaled_base, power);
            if (!std::isfinite(value) || value <= 0.0) {
                return fail(RopeStatus::NonFinite, reason);
            }
            (*out)[i] = value;
        }
        break;
    }
    case RopeScalingKind::Yarn: {
        const double n_ctx_orig =
            s.original_max_position > 0.0 ? s.original_max_position
                                         : static_cast<double>(d.n_ctx_train);
        if (!(n_ctx_orig > 0.0) || !std::isfinite(n_ctx_orig)) {
            return fail(RopeStatus::MissingField, reason);
        }
        const double corr_fast = yarn_corr_dim(d.rope_dim, n_ctx_orig, d.freq_base, s.beta_fast);
        const double corr_slow = yarn_corr_dim(d.rope_dim, n_ctx_orig, d.freq_base, s.beta_slow);
        if (!std::isfinite(corr_fast) || !std::isfinite(corr_slow)) {
            return fail(RopeStatus::NonFinite, reason);
        }
        const double top = static_cast<double>(half - 1u);
        const double low = clamp_double(std::floor(corr_fast), 0.0, top);
        const double high = clamp_double(std::ceil(corr_slow), 0.0, top);
        for (uint32_t i = 0; i < half; ++i) {
            const double extrap = native[i];
            const double interp = extrap / s.factor;
            const double mix = rope_yarn_ramp(low, high, i) * s.extrapolation_factor;
            const double value = interp * (1.0 - mix) + extrap * mix;
            if (!std::isfinite(value) || value <= 0.0) {
                return fail(RopeStatus::NonFinite, reason);
            }
            (*out)[i] = value;
        }
        break;
    }
    }
    for (double value : *out) {
        if (!std::isfinite(value) || value <= 0.0) {
            return fail(RopeStatus::NonFinite, reason);
        }
    }
    if (reason != nullptr) {
        *reason = "OK";
    }
    return RopeStatus::Ok;
}

// ---------------------------------------------------------------------------
// cos/sin and pairing
// ---------------------------------------------------------------------------

RopeStatus rope_cos_sin_at(const RopeDescriptor & d, uint32_t position,
                           std::vector<double> * cos_out, std::vector<double> * sin_out,
                           std::string * reason) {
    if (cos_out == nullptr || sin_out == nullptr) {
        return fail(RopeStatus::InvalidArgument, reason);
    }
    if (position >= kMaxContextTokens) {
        return fail(RopeStatus::PositionOutOfBounds, reason);
    }
    std::vector<double> inv;
    RopeStatus status = rope_scaled_inv_freq(d, &inv, reason);
    if (status != RopeStatus::Ok) {
        return status;
    }
    const double mscale = rope_yarn_mscale(d.scaling);
    if (!std::isfinite(mscale) || mscale <= 0.0) {
        return fail(RopeStatus::NonFinite, reason);
    }
    cos_out->assign(inv.size(), 0.0);
    sin_out->assign(inv.size(), 0.0);
    for (size_t i = 0; i < inv.size(); ++i) {
        const double phase = static_cast<double>(position) * inv[i];
        if (!std::isfinite(phase)) {
            return fail(RopeStatus::NonFinite, reason);
        }
        const double c = std::cos(phase);
        const double s = std::sin(phase);
        if (!std::isfinite(c) || !std::isfinite(s)) {
            return fail(RopeStatus::NonFinite, reason);
        }
        (*cos_out)[i] = c * mscale;
        (*sin_out)[i] = s * mscale;
    }
    if (reason != nullptr) {
        *reason = "OK";
    }
    return RopeStatus::Ok;
}

void rope_pair_indices(const RopeDescriptor & d, uint32_t pair_index,
                       uint32_t * i0, uint32_t * i1) noexcept {
    if (i0 == nullptr || i1 == nullptr) {
        return;
    }
    const uint32_t half = d.rope_dim / 2u;
    if (pair_index >= half) {
        *i0 = 0;
        *i1 = 0;
        return;
    }
    if (d.layout == RopeLayout::Adjacent) {
        *i0 = 2u * pair_index;
        *i1 = *i0 + 1u;
    } else {
        *i0 = pair_index;
        *i1 = pair_index + half;
    }
}

RopeDescriptor native_rope_control(const RopeDescriptor & d) noexcept {
    RopeDescriptor control = d;
    control.scaling = RopeScaling{};
    return control;
}

// ---------------------------------------------------------------------------
// Table, canonical JSON, digest and receipt
// ---------------------------------------------------------------------------

std::string rope_sha256_hex(const std::string & data) {
    Sha256 hash;
    hash.update(data);
    return hash.hex();
}

std::string rope_table_canonical_json(const RopeTable & table) {
    std::string json;
    json.reserve(320 + (table.cos.size() + table.sin.size()) * 24u);
    json += "{\"schema\":\"cyber-llama.rope-table.v1\"";
    json += ",\"rope_dim\":";
    json += std::to_string(table.rope_dim);
    json += ",\"half_dim\":";
    json += std::to_string(table.half_dim);
    json += ",\"n_positions\":";
    json += std::to_string(table.n_positions);
    json += ",\"freq_base\":";
    json += format_double(table.freq_base);
    json += ",\"mscale\":";
    json += format_double(table.mscale);
    json += ",\"layout\":\"";
    json += rope_layout_name(table.layout);
    json += "\"";
    json += ",\"imrope\":";
    json += jbool(table.imrope);
    json += ",\"sliding_window\":";
    json += jbool(table.sliding_window);
    json += ",\"swa_window\":";
    json += std::to_string(table.swa_window);
    json += ",\"n_ctx_train\":";
    json += std::to_string(table.n_ctx_train);
    json += ",\"beyond_native\":";
    json += jbool(table.beyond_native);
    json += ",\"policy_note\":\"";
    json += table.policy_note;
    json += "\"";
    json += ",\"inv_freq\":";
    append_double_array(&json, table.inv_freq);
    json += ",\"native_inv_freq\":";
    append_double_array(&json, table.native_inv_freq);
    json += ",\"cos\":";
    append_double_array(&json, table.cos);
    json += ",\"sin\":";
    append_double_array(&json, table.sin);
    json += "}";
    return json;
}

std::string rope_table_sha256(const RopeTable & table) {
    return rope_sha256_hex(rope_table_canonical_json(table));
}

RopeStatus build_rope_table(const RopeDescriptor & d, uint32_t n_positions,
                            RopeTable * out, ContextPolicy policy, std::string * reason) {
    if (out == nullptr) {
        return fail(RopeStatus::InvalidArgument, reason);
    }
    *out = RopeTable{};
    if (n_positions == 0) {
        return fail(RopeStatus::EmptyTable, reason);
    }
    if (n_positions > kMaxContextTokens) {
        return fail(RopeStatus::PositionOutOfBounds, reason);
    }
    RopeStatus status = validate_rope_descriptor(d, reason);
    if (status != RopeStatus::Ok) {
        return status;
    }
    std::vector<double> native;
    std::vector<double> scaled;
    status = rope_base_inv_freq(d, &native, reason);
    if (status != RopeStatus::Ok) {
        return status;
    }
    status = rope_scaled_inv_freq(d, &scaled, reason);
    if (status != RopeStatus::Ok) {
        return status;
    }
    const double mscale = rope_yarn_mscale(d.scaling);
    if (!std::isfinite(mscale) || mscale <= 0.0) {
        return fail(RopeStatus::NonFinite, reason);
    }

    uint32_t effective = n_positions;
    std::string note = "OK";
    if (d.n_ctx_train > 0) {
        double declared = static_cast<double>(d.n_ctx_train) *
                          (d.scaling.kind == RopeScalingKind::None ? 1.0 : d.scaling.factor);
        if (!std::isfinite(declared)) {
            return fail(RopeStatus::NonFinite, reason);
        }
        declared = std::min(declared, static_cast<double>(kMaxContextTokens));
        const uint32_t max_positions =
            std::max(1u, static_cast<uint32_t>(std::ceil(declared)));
        if (n_positions > max_positions) {
            if (policy == ContextPolicy::Reject) {
                return fail(d.scaling.kind == RopeScalingKind::None
                                ? RopeStatus::OverContext
                                : RopeStatus::ExtrapolationExceeded,
                            reason);
            }
            if (policy == ContextPolicy::ClampToNative) {
                effective = std::min(n_positions, d.n_ctx_train);
                note = "OK:clamped";
            } else {
                note = "OK:extrapolated";
            }
        } else if (n_positions > d.n_ctx_train) {
            note = "OK:extrapolated";
        }
    } else {
        note = "NODATA:n_ctx_train-unknown";
    }

    out->rope_dim = d.rope_dim;
    out->half_dim = d.rope_dim / 2u;
    out->n_positions = effective;
    out->freq_base = d.freq_base;
    out->mscale = mscale;
    out->layout = d.layout;
    out->imrope = d.imrope;
    out->sliding_window = d.sliding_window;
    out->swa_window = d.sliding_window_size;
    out->n_ctx_train = d.n_ctx_train;
    out->beyond_native = d.n_ctx_train > 0 && effective > d.n_ctx_train;
    out->policy_note = note;
    out->inv_freq = scaled;
    out->native_inv_freq = native;

    const size_t entries = static_cast<size_t>(effective) * out->half_dim;
    out->cos.assign(entries, 0.0);
    out->sin.assign(entries, 0.0);
    for (uint32_t position = 0; position < effective; ++position) {
        for (uint32_t i = 0; i < out->half_dim; ++i) {
            const double phase = static_cast<double>(position) * scaled[i];
            if (!std::isfinite(phase)) {
                return fail(RopeStatus::NonFinite, reason);
            }
            const double c = std::cos(phase);
            const double s = std::sin(phase);
            if (!std::isfinite(c) || !std::isfinite(s)) {
                return fail(RopeStatus::NonFinite, reason);
            }
            const size_t index = static_cast<size_t>(position) * out->half_dim + i;
            out->cos[index] = c * mscale;
            out->sin[index] = s * mscale;
        }
    }

    out->canonical_json = rope_table_canonical_json(*out);
    out->sha256 = rope_sha256_hex(out->canonical_json);
    if (reason != nullptr) {
        *reason = "OK";
    }
    return RopeStatus::Ok;
}

bool verify_rope_table(const RopeTable & table) {
    if (table.n_positions == 0 || table.half_dim == 0 ||
        table.rope_dim != 2u * table.half_dim) {
        return false;
    }
    if (table.inv_freq.size() != table.half_dim ||
        table.native_inv_freq.size() != table.half_dim) {
        return false;
    }
    const size_t entries = static_cast<size_t>(table.n_positions) * table.half_dim;
    if (table.cos.size() != entries || table.sin.size() != entries) {
        return false;
    }
    if (!std::isfinite(table.mscale) || table.mscale <= 0.0) {
        return false;
    }
    for (double value : table.inv_freq) {
        if (!std::isfinite(value) || value <= 0.0) {
            return false;
        }
    }
    for (double value : table.native_inv_freq) {
        if (!std::isfinite(value) || value <= 0.0) {
            return false;
        }
    }
    const double magnitude = table.mscale * table.mscale;
    const double tolerance = 1e-9 * std::max(1.0, magnitude);
    for (size_t i = 0; i < entries; ++i) {
        const double c = table.cos[i];
        const double s = table.sin[i];
        if (!std::isfinite(c) || !std::isfinite(s)) {
            return false;
        }
        if (std::fabs(c * c + s * s - magnitude) > tolerance) {
            return false;
        }
    }
    if (!is_sha256_hex(table.sha256) || table.canonical_json.empty()) {
        return false;
    }
    if (rope_table_canonical_json(table) != table.canonical_json) {
        return false;
    }
    return rope_sha256_hex(table.canonical_json) == table.sha256;
}

std::string rope_receipt_canonical_json(const RopeReceipt & receipt) {
    std::string json;
    json += "{\"schema\":\"";
    json += receipt.schema;
    json += "\",\"status\":\"";
    json += receipt.status;
    json += "\",\"n_positions\":";
    json += std::to_string(receipt.n_positions);
    json += ",\"half_dim\":";
    json += std::to_string(receipt.half_dim);
    json += ",\"table_sha256\":\"";
    json += receipt.table_sha256;
    json += "\"}";
    return json;
}

RopeReceipt rope_receipt(const RopeTable & table) {
    RopeReceipt receipt;
    receipt.schema = "cyber-llama.rope-receipt.v1";
    receipt.status = table.policy_note;
    receipt.n_positions = table.n_positions;
    receipt.half_dim = table.half_dim;
    receipt.table_sha256 = table.sha256;
    receipt.canonical_json = rope_receipt_canonical_json(receipt);
    receipt.sha256 = rope_sha256_hex(receipt.canonical_json);
    return receipt;
}

bool verify_rope_receipt(const RopeReceipt & receipt) {
    if (receipt.schema != "cyber-llama.rope-receipt.v1") {
        return false;
    }
    if (!is_sha256_hex(receipt.table_sha256) || !is_sha256_hex(receipt.sha256)) {
        return false;
    }
    if (receipt.canonical_json.empty()) {
        return false;
    }
    if (rope_receipt_canonical_json(receipt) != receipt.canonical_json) {
        return false;
    }
    return rope_sha256_hex(receipt.canonical_json) == receipt.sha256;
}

// ---------------------------------------------------------------------------
// Catalog mapping
// ---------------------------------------------------------------------------

RopeStatus parse_scaling_tag(const std::string & tag, RopeScaling * out,
                             std::string * reason) {
    if (out == nullptr) {
        return fail(RopeStatus::InvalidArgument, reason);
    }
    RopeScaling scaling;
    const size_t colon = tag.find(':');
    const std::string name =
        lower_trim(tag.substr(0, colon == std::string::npos ? tag.size() : colon));
    const std::string rest =
        colon == std::string::npos ? std::string() : lower_trim(tag.substr(colon + 1));

    if (name.empty() || name == "none" || name == "disabled") {
        scaling.kind = RopeScalingKind::None;
    } else if (name == "linear") {
        scaling.kind = RopeScalingKind::Linear;
    } else if (name == "ntk" || name == "dynamic" || name == "ntk-aware" ||
               name == "ntk_aware") {
        scaling.kind = RopeScalingKind::Ntk;
    } else if (name == "yarn") {
        scaling.kind = RopeScalingKind::Yarn;
    } else {
        if (reason != nullptr) {
            *reason = "NODATA:unsupported-rope-scaling";
        }
        return RopeStatus::UnsupportedScaling;
    }

    if (!rest.empty()) {
        double bare = 0.0;
        if (parse_double_strict(rest, &bare)) {
            scaling.factor = bare;
        } else {
            size_t start = 0;
            while (start < rest.size()) {
                const size_t comma = rest.find(',', start);
                const size_t end = comma == std::string::npos ? rest.size() : comma;
                const std::string item = lower_trim(rest.substr(start, end - start));
                if (!item.empty()) {
                    const size_t equals = item.find('=');
                    if (equals == std::string::npos) {
                        return fail(RopeStatus::InvalidScaling, reason);
                    }
                    const std::string key = lower_trim(item.substr(0, equals));
                    const std::string value = lower_trim(item.substr(equals + 1));
                    double number = 0.0;
                    if (!parse_double_strict(value, &number)) {
                        return fail(RopeStatus::InvalidScaling, reason);
                    }
                    if (key == "factor") {
                        scaling.factor = number;
                    } else if (key == "original_max_position" ||
                               key == "original_max_seq_len") {
                        scaling.original_max_position = number;
                    } else if (key == "beta_fast") {
                        scaling.beta_fast = number;
                    } else if (key == "beta_slow") {
                        scaling.beta_slow = number;
                    } else if (key == "extrapolation_factor" || key == "ext_factor") {
                        scaling.extrapolation_factor = number;
                    } else if (key == "attn_factor" || key == "mscale") {
                        scaling.attn_factor = number;
                    } else {
                        return fail(RopeStatus::InvalidScaling, reason);
                    }
                }
                start = end + 1;
            }
        }
    }

    RopeDescriptor probe;
    probe.rope_dim = 8;
    probe.freq_base = 10000.0;
    probe.scaling = scaling;
    const RopeStatus status = validate_rope_descriptor(probe, reason);
    if (status != RopeStatus::Ok) {
        return status;
    }
    *out = scaling;
    if (reason != nullptr) {
        *reason = "OK";
    }
    return RopeStatus::Ok;
}

RopeStatus descriptor_from_catalog(const CatalogRopeFields & fields, RopeDescriptor * out,
                                   std::string * reason) {
    if (out == nullptr) {
        return fail(RopeStatus::InvalidArgument, reason);
    }
    RopeDescriptor d;

    uint32_t dim = fields.rope_dim.value_or(0);
    if (dim == 0 && fields.head_dim.has_value()) {
        dim = *fields.head_dim;
    }
    if (dim == 0) {
        return fail(RopeStatus::MissingField, reason);
    }
    d.rope_dim = dim;
    d.head_dim = fields.head_dim.value_or(0);

    if (!fields.rope_freq_base.has_value()) {
        return fail(RopeStatus::MissingField, reason);
    }
    if (!std::isfinite(*fields.rope_freq_base)) {
        return fail(RopeStatus::NonFinite, reason);
    }
    if (!(*fields.rope_freq_base > 0.0)) {
        return fail(RopeStatus::MissingField, reason); // 0 is "unobserved" in the catalog
    }
    d.freq_base = *fields.rope_freq_base;
    d.n_ctx_train = fields.n_ctx.value_or(0);

    const std::string type = fields.rope_type.has_value() ? lower_trim(*fields.rope_type)
                                                         : std::string();
    if (type.empty() || type == "unknown") {
        return fail(RopeStatus::MissingField, reason);
    }
    if (type == "none") {
        return fail(RopeStatus::RopeDisabled, reason);
    }
    if (type == "norm") {
        d.layout = RopeLayout::Adjacent;
    } else if (type == "neox") {
        d.layout = RopeLayout::HalfSplit;
    } else if (type == "imrope") {
        d.layout = RopeLayout::Adjacent;
        d.imrope = true;
    } else if (type == "mrope") {
        return fail(RopeStatus::UnsupportedRopeType, reason);
    } else {
        return fail(RopeStatus::UnsupportedRopeType, reason);
    }

    if (fields.rope_scaling.has_value()) {
        const RopeStatus status = parse_scaling_tag(*fields.rope_scaling, &d.scaling, reason);
        if (status != RopeStatus::Ok) {
            return status;
        }
    }

    if (fields.swa_window.has_value() && *fields.swa_window > 0) {
        d.sliding_window = true;
        d.sliding_window_size = *fields.swa_window;
    }
    if (fields.swa_pattern.has_value() && !fields.swa_pattern->empty()) {
        if (!d.sliding_window) {
            if (reason != nullptr) {
                *reason = "RED:swa-window-missing";
            }
            return RopeStatus::InvalidArgument;
        }
        for (char c : *fields.swa_pattern) {
            if (c != 'T' && c != 't' && c != 'F' && c != 'f') {
                if (reason != nullptr) {
                    *reason = "RED:invalid-swa-pattern";
                }
                return RopeStatus::InvalidArgument;
            }
        }
    }

    const RopeStatus status = validate_rope_descriptor(d, reason);
    if (status != RopeStatus::Ok) {
        return status;
    }
    *out = d;
    if (reason != nullptr) {
        *reason = "OK";
    }
    return RopeStatus::Ok;
}

std::optional<bool> swa_layer_enabled(const std::string & pattern,
                                      uint32_t layer) noexcept {
    if (pattern.empty() || layer >= pattern.size()) {
        return std::nullopt;
    }
    const char c = pattern[layer];
    if (c == 'T' || c == 't') {
        return true;
    }
    if (c == 'F' || c == 'f') {
        return false;
    }
    return std::nullopt;
}

// ---------------------------------------------------------------------------
// Context budget
// ---------------------------------------------------------------------------

ContextBudget compute_context_budget(const ContextBudgetRequest & request) {
    ContextBudget budget;
    budget.n_ctx_native = request.descriptor.n_ctx_train;
    budget.n_ctx_requested = request.n_ctx_requested;
    auto finish = [&budget](RopeStatus status) {
        budget.status = status;
        if (status != RopeStatus::Ok) {
            budget.reason = rope_status_reason(status);
        }
        return budget;
    };

    std::string reason;
    RopeStatus status = validate_rope_descriptor(request.descriptor, &reason);
    if (status != RopeStatus::Ok) {
        return finish(status);
    }
    if (request.n_ctx_requested == 0 || request.n_ctx_requested > kMaxContextTokens) {
        return finish(RopeStatus::InvalidArgument);
    }
    const uint32_t native = request.descriptor.n_ctx_train;
    if (native == 0) {
        return finish(RopeStatus::MissingField);
    }
    const RopeScalingKind kind = request.descriptor.scaling.kind;
    const double factor =
        kind == RopeScalingKind::None ? 1.0 : request.descriptor.scaling.factor;
    double declared = static_cast<double>(native) * factor;
    if (!std::isfinite(declared)) {
        return finish(RopeStatus::NonFinite);
    }
    declared = std::min(declared, static_cast<double>(kMaxContextTokens));
    budget.max_ctx_by_scaling = std::max(1u, static_cast<uint32_t>(std::ceil(declared)));
    budget.over_native = request.n_ctx_requested > native;

    uint32_t admissible = request.n_ctx_requested;
    if (request.n_ctx_requested > budget.max_ctx_by_scaling) {
        switch (request.policy) {
        case ContextPolicy::Reject:
            return finish(kind == RopeScalingKind::None ? RopeStatus::OverContext
                                                        : RopeStatus::ExtrapolationExceeded);
        case ContextPolicy::ClampToNative:
            admissible = std::min(request.n_ctx_requested, native);
            budget.clamped = true;
            break;
        case ContextPolicy::AllowExtrapolation:
            budget.extrapolated = true;
            break;
        }
    }
    if (admissible > native) {
        budget.extrapolated = true;
    }

    const KvGeometry & kv = request.kv;
    if (kv.n_layers > 0 && kv.n_kv_heads > 0 && kv.head_dim > 0 && kv.element_bytes > 0) {
        uint64_t per_token = 2u; // K and V
        const uint64_t parts[4] = {kv.n_layers, kv.n_kv_heads, kv.head_dim, kv.element_bytes};
        for (uint64_t part : parts) {
            if (per_token > std::numeric_limits<uint64_t>::max() / part) {
                return finish(RopeStatus::InvalidArgument);
            }
            per_token *= part;
        }
        budget.kv_note = "OK";
        budget.kv_bytes_per_token = per_token;
        if (request.kv_budget_bytes > 0) {
            uint64_t max_by_kv = request.kv_budget_bytes / per_token;
            max_by_kv = std::min<uint64_t>(max_by_kv, uint64_t{kMaxContextTokens});
            budget.max_ctx_by_kv = static_cast<uint32_t>(max_by_kv);
            if (admissible > budget.max_ctx_by_kv) {
                if (request.policy == ContextPolicy::Reject) {
                    return finish(RopeStatus::InsufficientKvBudget);
                }
                admissible = budget.max_ctx_by_kv;
                budget.kv_budget_limited = true;
            }
        }
    }

    budget.n_ctx_admissible = admissible;
    budget.kv_bytes_used = budget.kv_bytes_per_token * admissible;
    if (admissible == 0) {
        return finish(RopeStatus::InsufficientKvBudget);
    }
    budget.status = RopeStatus::Ok;
    budget.reason = budget.extrapolated ? "OK:extrapolated"
                    : budget.clamped  ? "OK:clamped"
                                      : "OK";
    return budget;
}

// ---------------------------------------------------------------------------
// Extrapolation diagnostics
// ---------------------------------------------------------------------------

RopeStatus diagnose_extrapolation(const RopeDescriptor & d, uint32_t n_ctx,
                                  ExtrapolationDiagnostics * out) {
    if (out == nullptr) {
        return RopeStatus::InvalidArgument;
    }
    *out = ExtrapolationDiagnostics{};
    out->n_ctx = n_ctx;
    out->n_ctx_native = d.n_ctx_train;
    out->declared_factor =
        d.scaling.kind == RopeScalingKind::None ? 1.0 : d.scaling.factor;
    auto finish = [out](RopeStatus status) {
        out->status = status;
        out->reason = rope_status_reason(status);
        out->admissible = status == RopeStatus::Ok;
        return status;
    };

    std::string reason;
    RopeStatus status = validate_rope_descriptor(d, &reason);
    if (status != RopeStatus::Ok) {
        return finish(status);
    }
    if (n_ctx == 0 || n_ctx > kMaxContextTokens) {
        return finish(RopeStatus::PositionOutOfBounds);
    }
    std::vector<double> native;
    std::vector<double> scaled;
    status = rope_base_inv_freq(d, &native, &reason);
    if (status != RopeStatus::Ok) {
        return finish(status);
    }
    status = rope_scaled_inv_freq(d, &scaled, &reason);
    if (status != RopeStatus::Ok) {
        return finish(status);
    }

    const double last_position = static_cast<double>(n_ctx - 1u);
    double worst = -1.0;
    uint32_t worst_pair = 0;
    double relative_bound = 0.0;
    for (uint32_t i = 0; i < native.size(); ++i) {
        const double delta =
            std::remainder((scaled[i] - native[i]) * last_position, kTwoPi);
        const double error = std::fabs(delta);
        if (!std::isfinite(error)) {
            return finish(RopeStatus::NonFinite);
        }
        if (error > worst) {
            worst = error;
            worst_pair = i;
        }
        const double ratio = native[i] / scaled[i];
        if (!std::isfinite(ratio)) {
            return finish(RopeStatus::NonFinite);
        }
        relative_bound = std::max(relative_bound, ratio);
    }
    out->worst_pair = worst_pair;
    out->native_inv_freq_worst = native[worst_pair];
    out->scaled_inv_freq_worst = scaled[worst_pair];
    out->phase_error_rad = worst;
    out->phase_error_ratio = worst / kPi;
    out->relative_position_bound = relative_bound;
    out->within_native = d.n_ctx_train > 0 && n_ctx <= d.n_ctx_train;
    if (d.n_ctx_train > 0) {
        const double max_ctx = std::min(
            static_cast<double>(d.n_ctx_train) * out->declared_factor,
            static_cast<double>(kMaxContextTokens));
        out->within_declared_range = static_cast<double>(n_ctx) <= max_ctx;
    }
    if (d.n_ctx_train == 0) {
        return finish(RopeStatus::MissingField);
    }
    if (n_ctx > d.n_ctx_train && d.scaling.kind == RopeScalingKind::None) {
        return finish(RopeStatus::OverContext);
    }
    if (!out->within_declared_range) {
        return finish(RopeStatus::ExtrapolationExceeded);
    }
    return finish(RopeStatus::Ok);
}

// ---------------------------------------------------------------------------
// Sliding-window attention boundaries
// ---------------------------------------------------------------------------

AttentionWindow compute_attention_window(const RopeDescriptor & d,
                                         uint32_t query_position,
                                         uint32_t n_available_keys,
                                         bool layer_is_swa) noexcept {
    AttentionWindow window;
    window.query_position = query_position;
    window.n_available_keys = n_available_keys;
    if (query_position >= kMaxContextTokens || n_available_keys > kMaxContextTokens) {
        window.valid = false;
        return window;
    }
    const bool swa = d.sliding_window && layer_is_swa;
    if (swa && d.sliding_window_size == 0) {
        window.valid = false;
        return window;
    }
    window.window = swa ? d.sliding_window_size : 0;
    if (n_available_keys == 0) {
        return window;
    }
    window.last_key = n_available_keys - 1u;
    window.first_key = (window.window == 0 || n_available_keys <= window.window)
                           ? 0u
                           : n_available_keys - window.window;
    window.count = n_available_keys - window.first_key;
    return window;
}

} // namespace rope
} // namespace cyber_llama
