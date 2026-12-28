// Deterministic full-weight mobilization / intervention planner prototype.
// Classical CPU bookkeeping over tensor METADATA only: no tensor payload is
// read or written, no file/network/secret access is performed. See
// include/cyber_llama/weight_mobilizer.hpp for the claim boundary.

#include "cyber_llama/weight_mobilizer.hpp"

#include <algorithm>
#include <cstdio>
#include <limits>
#include <map>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace cyber_llama {
namespace mobilize {
namespace {

constexpr uint64_t kU64Max = std::numeric_limits<uint64_t>::max();

uint64_t sat_add(uint64_t a, uint64_t b) noexcept {
    return (a > kU64Max - b) ? kU64Max : a + b;
}

uint64_t sat_mul(uint64_t a, uint64_t b) noexcept {
    if (a == 0 || b == 0) {
        return 0;
    }
    return (a > kU64Max / b) ? kU64Max : a * b;
}

uint64_t sat_sub(uint64_t a, uint64_t b) noexcept {
    return (a > b) ? a - b : 0;
}

// floor(value * num / den) without overflowing value * num.
uint64_t mul_div_floor(uint64_t value, uint32_t num, uint32_t den) noexcept {
    if (den == 0) {
        return kU64Max;
    }
    const uint64_t q = value / den;
    const uint64_t r = value % den;
    return sat_add(sat_mul(q, num), (r * num) / den);
}

// ceil(elems * bits / 8) without overflowing elems * bits.
uint64_t bits_to_bytes(uint64_t elems, uint32_t bits) noexcept {
    const uint64_t whole = elems / 8;
    const uint64_t rem   = elems % 8;
    return sat_add(sat_mul(whole, bits), (rem * bits + 7) / 8);
}

bool valid_name(const std::string & s) noexcept {
    if (s.empty() || s.size() > kMaxNameBytes) {
        return false;
    }
    for (char ch : s) {
        const unsigned char c = static_cast<unsigned char>(ch);
        if (c < 0x20 || c > 0x7e) {
            return false;
        }
    }
    return true;
}

void set_reason(std::string * out, const char * token) {
    if (out != nullptr) {
        *out = token;
    }
}

TensorRole role_for_site(SiteKind site) noexcept {
    switch (site) {
        case SiteKind::AttentionQ:
        case SiteKind::AttentionK:
        case SiteKind::AttentionV:
        case SiteKind::AttentionO:
            return TensorRole::Attention;
        case SiteKind::FfnGate:
        case SiteKind::FfnUp:
        case SiteKind::FfnDown:
            return TensorRole::Ffn;
        case SiteKind::Router:
            return TensorRole::Router;
        case SiteKind::Embedding:
            return TensorRole::Embedding;
        case SiteKind::Output:
            return TensorRole::Output;
        case SiteKind::Norm:
            return TensorRole::Norm;
        case SiteKind::KvCache:
            return TensorRole::Unknown;
    }
    return TensorRole::Unknown;
}

bool singleton_intent(IntentKind kind) noexcept {
    return kind == IntentKind::KvPolicy ||
           kind == IntentKind::QuantizationBudget ||
           kind == IntentKind::EmbeddingBridge;
}

Projection projection_for_site(SiteKind site) noexcept {
    switch (site) {
        case SiteKind::AttentionQ: return Projection::Q;
        case SiteKind::AttentionK: return Projection::K;
        case SiteKind::AttentionV: return Projection::V;
        case SiteKind::AttentionO: return Projection::O;
        case SiteKind::FfnGate:    return Projection::Gate;
        case SiteKind::FfnUp:      return Projection::Up;
        case SiteKind::FfnDown:    return Projection::Down;
        default:                   return Projection::Any;
    }
}

bool projection_matches(SiteKind site, Projection p) noexcept {
    const Projection want = projection_for_site(site);
    if (want == Projection::Any) {
        return true;
    }
    return p == Projection::Any || p == want;
}

bool projection_compatible_with_role(TensorRole role, Projection p) noexcept {
    if (p == Projection::Any) {
        return true;
    }
    if (role == TensorRole::Attention) {
        return p == Projection::Q || p == Projection::K ||
               p == Projection::V || p == Projection::O;
    }
    if (role == TensorRole::Ffn) {
        return p == Projection::Gate || p == Projection::Up || p == Projection::Down;
    }
    return false;
}

// ---------------------------------------------------------------------------
// SHA-256 (FIPS 180-4), self-contained.
// ---------------------------------------------------------------------------

uint32_t rotr32(uint32_t x, uint32_t n) noexcept {
    return (x >> n) | (x << (32 - n));
}

uint32_t load_be32(const uint8_t * p) noexcept {
    return (static_cast<uint32_t>(p[0]) << 24) |
           (static_cast<uint32_t>(p[1]) << 16) |
           (static_cast<uint32_t>(p[2]) << 8) |
           static_cast<uint32_t>(p[3]);
}

void sha256_block(uint32_t h[8], const uint8_t * p) noexcept {
    static const uint32_t k[64] = {
        0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
        0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
        0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
        0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
        0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
        0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
        0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
        0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u,
    };

    uint32_t w[64];
    for (uint32_t i = 0; i < 16; ++i) {
        w[i] = load_be32(p + 4u * i);
    }
    for (uint32_t i = 16; i < 64; ++i) {
        const uint32_t s0 = rotr32(w[i - 15], 7) ^ rotr32(w[i - 15], 18) ^ (w[i - 15] >> 3);
        const uint32_t s1 = rotr32(w[i - 2], 17) ^ rotr32(w[i - 2], 19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }

    uint32_t a = h[0], b = h[1], c = h[2], d = h[3];
    uint32_t e = h[4], f = h[5], g = h[6], hh = h[7];
    for (uint32_t i = 0; i < 64; ++i) {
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
    h[0] += a; h[1] += b; h[2] += c; h[3] += d;
    h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
}

std::string sha256_impl(std::string_view data) {
    uint32_t h[8] = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u,
    };

    const uint64_t bit_len = static_cast<uint64_t>(data.size()) * 8ULL;
    const size_t with_pad = data.size() + 1u + 8u;
    const size_t padded = ((with_pad + 63u) / 64u) * 64u;

    std::vector<uint8_t> msg(padded, 0u);
    for (size_t i = 0; i < data.size(); ++i) {
        msg[i] = static_cast<uint8_t>(data[i]);
    }
    msg[data.size()] = 0x80u;
    for (size_t i = 0; i < 8; ++i) {
        msg[padded - 1u - i] = static_cast<uint8_t>((bit_len >> (8u * i)) & 0xffu);
    }

    for (size_t off = 0; off < padded; off += 64u) {
        sha256_block(h, msg.data() + off);
    }

    static const char * hex = "0123456789abcdef";
    std::string out;
    out.reserve(64);
    for (uint32_t word : h) {
        for (int shift = 28; shift >= 0; shift -= 4) {
            out.push_back(hex[(word >> shift) & 0xfu]);
        }
    }
    return out;
}

// ---------------------------------------------------------------------------
// Canonical JSON helpers.
// ---------------------------------------------------------------------------

void append_json_string(std::string & out, const std::string & s) {
    out.push_back('"');
    for (char ch : s) {
        const unsigned char c = static_cast<unsigned char>(ch);
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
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
                break;
        }
    }
    out.push_back('"');
}

void append_u64(std::string & out, uint64_t v) {
    out += std::to_string(v);
}

void append_i64(std::string & out, int64_t v) {
    out += std::to_string(v);
}

void append_bool(std::string & out, bool v) {
    out += v ? "true" : "false";
}

void append_string_array(std::string & out, const std::vector<std::string> & items) {
    out.push_back('[');
    for (size_t i = 0; i < items.size(); ++i) {
        if (i != 0) {
            out.push_back(',');
        }
        append_json_string(out, items[i]);
    }
    out.push_back(']');
}

} // namespace

// ---------------------------------------------------------------------------
// Public name/token helpers.
// ---------------------------------------------------------------------------

const char * mobilize_status_token(MobilizeStatus status) noexcept {
    switch (status) {
        case MobilizeStatus::Ok:                      return "ok";
        case MobilizeStatus::InvalidArgument:         return "invalid-argument";
        case MobilizeStatus::InvalidDescriptor:       return "invalid-descriptor";
        case MobilizeStatus::DuplicateTensor:         return "duplicate-tensor";
        case MobilizeStatus::ShapeMismatch:           return "shape-mismatch";
        case MobilizeStatus::UnsupportedDtype:        return "unsupported-dtype";
        case MobilizeStatus::UnsupportedQuantization: return "unsupported-quantization";
        case MobilizeStatus::ForbiddenSite:           return "forbidden-site";
        case MobilizeStatus::BudgetExceeded:          return "budget-exceeded";
        case MobilizeStatus::MetadataInsufficient:    return "insufficient-metadata";
        case MobilizeStatus::UnsupportedArchitecture: return "unsupported-architecture";
        case MobilizeStatus::TamperDetected:          return "tamper-detected";
    }
    return "invalid-status";
}

const char * mobilize_status_reason(MobilizeStatus status) noexcept {
    if (status == MobilizeStatus::Ok) {
        return "OK";
    }
    if (status == MobilizeStatus::MetadataInsufficient) {
        return "NODATA:insufficient-metadata";
    }
    switch (status) {
        case MobilizeStatus::InvalidArgument:         return "RED:invalid-argument";
        case MobilizeStatus::InvalidDescriptor:       return "RED:invalid-descriptor";
        case MobilizeStatus::DuplicateTensor:         return "RED:duplicate-tensor";
        case MobilizeStatus::ShapeMismatch:           return "RED:shape-mismatch";
        case MobilizeStatus::UnsupportedDtype:        return "RED:unsupported-dtype";
        case MobilizeStatus::UnsupportedQuantization: return "RED:unsupported-quantization";
        case MobilizeStatus::ForbiddenSite:           return "RED:forbidden-site";
        case MobilizeStatus::BudgetExceeded:          return "RED:budget-exceeded";
        case MobilizeStatus::UnsupportedArchitecture: return "RED:unsupported-architecture";
        case MobilizeStatus::TamperDetected:          return "RED:tamper-detected";
        case MobilizeStatus::Ok:
        case MobilizeStatus::MetadataInsufficient:
            break;
    }
    return "RED:invalid-status";
}

const char * weight_mobilizer_boundary_notice() noexcept {
    return "classical deterministic CPU planner over tensor metadata only; "
           "no quantum computation or quantum speedup; no tensor payload, model "
           "file, secret or user data is read, written or exported";
}

const char * tensor_role_name(TensorRole role) noexcept {
    switch (role) {
        case TensorRole::Attention: return "attention";
        case TensorRole::Ffn:       return "ffn";
        case TensorRole::Norm:      return "norm";
        case TensorRole::Embedding: return "embedding";
        case TensorRole::Output:    return "output";
        case TensorRole::Router:    return "router";
        case TensorRole::Unknown:   return "unknown";
    }
    return "unknown";
}

const char * tensor_dtype_name(TensorDType dtype) noexcept {
    switch (dtype) {
        case TensorDType::F32:     return "F32";
        case TensorDType::F16:     return "F16";
        case TensorDType::BF16:    return "BF16";
        case TensorDType::Q8_0:    return "Q8_0";
        case TensorDType::Q4_0:    return "Q4_0";
        case TensorDType::Q4_K:    return "Q4_K";
        case TensorDType::Q6_K:    return "Q6_K";
        case TensorDType::IQ2_XXS: return "IQ2_XXS";
        case TensorDType::Unknown: return "unknown";
    }
    return "unknown";
}

const char * projection_name(Projection projection) noexcept {
    switch (projection) {
        case Projection::Any:  return "any";
        case Projection::Q:    return "q";
        case Projection::K:    return "k";
        case Projection::V:    return "v";
        case Projection::O:    return "o";
        case Projection::Gate: return "gate";
        case Projection::Up:   return "up";
        case Projection::Down: return "down";
    }
    return "any";
}

const char * arch_kind_name(ArchKind kind) noexcept {
    switch (kind) {
        case ArchKind::Dense:       return "dense";
        case ArchKind::Moe:         return "moe";
        case ArchKind::HybridQuant: return "hybrid-quant";
    }
    return "unknown";
}

const char * site_kind_name(SiteKind site) noexcept {
    switch (site) {
        case SiteKind::AttentionQ: return "attention_q";
        case SiteKind::AttentionK: return "attention_k";
        case SiteKind::AttentionV: return "attention_v";
        case SiteKind::AttentionO: return "attention_o";
        case SiteKind::FfnGate:    return "ffn_gate";
        case SiteKind::FfnUp:      return "ffn_up";
        case SiteKind::FfnDown:    return "ffn_down";
        case SiteKind::Router:     return "router";
        case SiteKind::Embedding:  return "embedding";
        case SiteKind::Output:     return "output";
        case SiteKind::Norm:       return "norm";
        case SiteKind::KvCache:    return "kv_cache";
    }
    return "unknown";
}

const char * intent_kind_name(IntentKind kind) noexcept {
    switch (kind) {
        case IntentKind::Steering:           return "steering";
        case IntentKind::Adapter:            return "adapter";
        case IntentKind::DoLa:               return "dola";
        case IntentKind::Cad:                return "cad";
        case IntentKind::Cfg:                return "cfg";
        case IntentKind::EmbeddingBridge:    return "embedding_bridge";
        case IntentKind::KvPolicy:           return "kv_policy";
        case IntentKind::QuantizationBudget: return "quantization_budget";
    }
    return "unknown";
}

uint32_t tensor_dtype_effective_bits(TensorDType dtype) noexcept {
    switch (dtype) {
        case TensorDType::F32:     return 32;
        case TensorDType::F16:     return 16;
        case TensorDType::BF16:    return 16;
        case TensorDType::Q8_0:    return 9;  // 8-bit + block scale
        case TensorDType::Q4_0:    return 5;  // 4-bit + block scale
        case TensorDType::Q4_K:    return 5;  // 4-bit + super-block scales
        case TensorDType::Q6_K:    return 7;  // 6-bit + super-block scales
        case TensorDType::IQ2_XXS: return 3;  // 2-bit + codebook overhead
        case TensorDType::Unknown: return 0;
    }
    return 0;
}

uint32_t tensor_dtype_block_elems(TensorDType dtype) noexcept {
    switch (dtype) {
        case TensorDType::Q8_0:
        case TensorDType::Q4_0:
            return 32;
        case TensorDType::Q4_K:
        case TensorDType::Q6_K:
        case TensorDType::IQ2_XXS:
            return 256;
        case TensorDType::F32:
        case TensorDType::F16:
        case TensorDType::BF16:
        case TensorDType::Unknown:
            return 0;
    }
    return 0;
}

bool tensor_dtype_is_quantized(TensorDType dtype) noexcept {
    return tensor_dtype_block_elems(dtype) != 0;
}

MobilizationSafety mobilization_safety() noexcept {
    // All-false by construction: this module is metadata bookkeeping only.
    return MobilizationSafety{};
}

// ---------------------------------------------------------------------------
// Validation.
// ---------------------------------------------------------------------------

MobilizeStatus validate_model_descriptor(
        const ModelDescriptor & model, std::string * reason) noexcept {
    if (!valid_name(model.name)) {
        set_reason(reason, "model-name");
        return MobilizeStatus::InvalidArgument;
    }
    if (model.n_layers == 0) {
        set_reason(reason, "n-layers-unknown");
        return MobilizeStatus::MetadataInsufficient;
    }
    if (model.n_layers > kMaxLayers) {
        set_reason(reason, "n-layers-out-of-range");
        return MobilizeStatus::InvalidDescriptor;
    }
    if (model.d_model == 0) {
        set_reason(reason, "d-model-unknown");
        return MobilizeStatus::MetadataInsufficient;
    }
    if (model.d_model < 8 || (model.d_model % 8) != 0) {
        set_reason(reason, "d-model-not-multiple-of-8");
        return MobilizeStatus::InvalidDescriptor;
    }
    if (model.tensors.empty()) {
        set_reason(reason, "no-tensors");
        return MobilizeStatus::MetadataInsufficient;
    }

    std::set<std::string> names;
    bool has_router = false;
    bool has_expert = false;
    bool has_quant = false;
    bool has_plain = false;

    for (const TensorDescriptor & t : model.tensors) {
        if (!valid_name(t.name)) {
            set_reason(reason, "tensor-name");
            return MobilizeStatus::InvalidArgument;
        }
        if (!names.insert(t.name).second) {
            set_reason(reason, "duplicate-tensor-name");
            return MobilizeStatus::DuplicateTensor;
        }
        if (t.layer >= model.n_layers) {
            set_reason(reason, "tensor-layer-out-of-range");
            return MobilizeStatus::InvalidDescriptor;
        }
        if (t.rows == 0 || t.cols == 0) {
            set_reason(reason, "tensor-shape-unknown");
            return MobilizeStatus::MetadataInsufficient;
        }
        if (t.dtype == TensorDType::Unknown) {
            set_reason(reason, "tensor-dtype-unknown");
            return MobilizeStatus::UnsupportedDtype;
        }
        if (t.role == TensorRole::Unknown) {
            set_reason(reason, "tensor-role-unknown");
            return MobilizeStatus::MetadataInsufficient;
        }
        if (!projection_compatible_with_role(t.role, t.projection)) {
            set_reason(reason, "tensor-projection-role-mismatch");
            return MobilizeStatus::InvalidDescriptor;
        }

        const uint32_t block = tensor_dtype_block_elems(t.dtype);
        if (block != 0 && (t.cols % block) != 0) {
            set_reason(reason, "quant-block-misaligned");
            return MobilizeStatus::ShapeMismatch;
        }

        if (t.role == TensorRole::Embedding || t.role == TensorRole::Output) {
            if (model.vocab_size == 0) {
                set_reason(reason, "vocab-size-unknown");
                return MobilizeStatus::MetadataInsufficient;
            }
            if (t.cols != model.d_model || t.rows != model.vocab_size) {
                set_reason(reason, "embedding-output-shape");
                return MobilizeStatus::ShapeMismatch;
            }
        }
        if (t.role == TensorRole::Norm) {
            const bool flat = (t.rows == 1 && t.cols == model.d_model) ||
                              (t.rows == model.d_model && t.cols == 1);
            if (!flat) {
                set_reason(reason, "norm-shape");
                return MobilizeStatus::ShapeMismatch;
            }
        }

        if (t.role == TensorRole::Router) {
            has_router = true;
        }
        if (t.is_moe_expert) {
            has_expert = true;
        }
        if (tensor_dtype_is_quantized(t.dtype)) {
            has_quant = true;
        } else {
            has_plain = true;
        }
    }

    switch (model.kind) {
        case ArchKind::Dense:
            if (has_router || has_expert) {
                set_reason(reason, "dense-descriptor-has-moe-tensors");
                return MobilizeStatus::InvalidDescriptor;
            }
            break;
        case ArchKind::Moe:
            if (!has_router) {
                set_reason(reason, "moe-router-missing");
                return MobilizeStatus::MetadataInsufficient;
            }
            if (!has_expert) {
                set_reason(reason, "moe-expert-missing");
                return MobilizeStatus::MetadataInsufficient;
            }
            break;
        case ArchKind::HybridQuant:
            if (!has_quant || !has_plain) {
                set_reason(reason, "hybrid-quant-mix-unknown");
                return MobilizeStatus::MetadataInsufficient;
            }
            break;
    }

    set_reason(reason, "OK");
    return MobilizeStatus::Ok;
}

MobilizeStatus validate_resource_constraints(
        const ResourceConstraints & c, std::string * reason) noexcept {
    if (c.max_total_bytes == 0) {
        set_reason(reason, "total-budget-unknown");
        return MobilizeStatus::MetadataInsufficient;
    }
    if (c.max_host_bytes == 0) {
        set_reason(reason, "host-budget-unknown");
        return MobilizeStatus::MetadataInsufficient;
    }
    if (c.max_vram_bytes == 0) {
        set_reason(reason, "vram-budget-unknown");
        return MobilizeStatus::MetadataInsufficient;
    }
    if (c.reserve_bytes >= c.max_total_bytes) {
        set_reason(reason, "reserve-exhausts-budget");
        return MobilizeStatus::BudgetExceeded;
    }
    if (c.vram_usable_permille == 0 || c.vram_usable_permille > 1000) {
        set_reason(reason, "vram-fraction-out-of-range");
        return MobilizeStatus::InvalidArgument;
    }

    std::set<int32_t> seen;
    for (TensorDType dtype : c.allowed_dtypes) {
        if (dtype == TensorDType::Unknown) {
            set_reason(reason, "allowed-dtype-unknown");
            return MobilizeStatus::UnsupportedDtype;
        }
        if (!seen.insert(static_cast<int32_t>(dtype)).second) {
            set_reason(reason, "allowed-dtype-duplicate");
            return MobilizeStatus::InvalidArgument;
        }
    }

    set_reason(reason, "OK");
    return MobilizeStatus::Ok;
}

MobilizeStatus validate_intent(
        const InterventionIntent & in, std::string * reason) noexcept {
    if (!valid_name(in.name)) {
        set_reason(reason, "intent-name");
        return MobilizeStatus::InvalidArgument;
    }
    if (in.layer_last < in.layer_first) {
        set_reason(reason, "layer-span-inverted");
        return MobilizeStatus::InvalidArgument;
    }
    // NaN fails the self-comparison; infinities fail the bound.
    if (in.strength != in.strength || in.strength < -kMaxStrength || in.strength > kMaxStrength) {
        set_reason(reason, "strength-out-of-range");
        return MobilizeStatus::InvalidArgument;
    }

    switch (in.kind) {
        case IntentKind::Adapter:
            if (in.rank == 0 || in.rank > kMaxRank) {
                set_reason(reason, "adapter-rank-out-of-range");
                return MobilizeStatus::InvalidArgument;
            }
            if (in.site == SiteKind::KvCache) {
                set_reason(reason, "adapter-kv-site");
                return MobilizeStatus::InvalidArgument;
            }
            break;
        case IntentKind::QuantizationBudget:
            if (in.target_bits != 4 && in.target_bits != 8 && in.target_bits != 16) {
                set_reason(reason, "quant-target-bits");
                return MobilizeStatus::UnsupportedQuantization;
            }
            if (in.site == SiteKind::KvCache) {
                set_reason(reason, "quant-kv-site-use-kv-policy");
                return MobilizeStatus::InvalidArgument;
            }
            break;
        case IntentKind::KvPolicy:
            if (in.kv_bits != 4 && in.kv_bits != 8 && in.kv_bits != 16 && in.kv_bits != 32) {
                set_reason(reason, "kv-bits");
                return MobilizeStatus::UnsupportedQuantization;
            }
            break;
        case IntentKind::EmbeddingBridge:
            if (!valid_name(in.bridge_source) || !valid_name(in.bridge_target) ||
                in.bridge_source == in.bridge_target) {
                set_reason(reason, "bridge-endpoints");
                return MobilizeStatus::InvalidArgument;
            }
            break;
        case IntentKind::Steering:
        case IntentKind::DoLa:
        case IntentKind::Cad:
        case IntentKind::Cfg:
            if (in.site == SiteKind::KvCache) {
                set_reason(reason, "intent-kv-site");
                return MobilizeStatus::InvalidArgument;
            }
            break;
    }

    set_reason(reason, "OK");
    return MobilizeStatus::Ok;
}

// ---------------------------------------------------------------------------
// Planning.
// ---------------------------------------------------------------------------

namespace {

void finalize_plan(MobilizationPlan & plan) {
    plan.canonical_json = canonical_plan_json(plan);
    plan.digest = mobilize_sha256_hex(plan.canonical_json);
}

MobilizationPlan refuse(MobilizationPlan plan, MobilizeStatus status, const std::string & detail) {
    plan.status = status;
    plan.reason = mobilize_status_reason(status);
    if (!detail.empty()) {
        plan.reason += ":";
        plan.reason += detail;
    }
    plan.windows.clear();
    plan.targeted_tensors = 0;
    plan.quantized_tensors = 0;
    plan.weight_bytes = 0;
    plan.intervention_bytes = 0;
    plan.quant_savings_bytes = 0;
    plan.kv_bytes_per_token = 0;
    plan.total_bytes = 0;
    plan.host_bytes = 0;
    plan.vram_bytes = 0;
    plan.usable_budget_bytes = 0;
    plan.within_budget = false;
    finalize_plan(plan);
    return plan;
}

uint64_t intent_tensor_bytes(
        IntentKind kind, const TensorDescriptor & t, const InterventionIntent & in) noexcept {
    switch (kind) {
        case IntentKind::Steering:
            return sat_mul(t.cols, 2u); // one fp16 vector along the output width
        case IntentKind::Adapter:
            return sat_mul(sat_mul(in.rank, sat_add(t.rows, t.cols)), 2u);
        case IntentKind::DoLa:
            return 8u; // two fp32 dynamic offsets per targeted tensor
        case IntentKind::Cad:
        case IntentKind::Cfg:
            return 16u; // four fp32 control coefficients per targeted tensor
        case IntentKind::EmbeddingBridge:
        case IntentKind::KvPolicy:
        case IntentKind::QuantizationBudget:
            return 0u;
    }
    return 0u;
}

const TensorDescriptor * find_tensor(const ModelDescriptor & model, const std::string & name) {
    for (const TensorDescriptor & t : model.tensors) {
        if (t.name == name) {
            return &t;
        }
    }
    return nullptr;
}

} // namespace

MobilizationPlan plan_mobilization(
        const ModelDescriptor & model,
        const ResourceConstraints & constraints,
        const std::vector<InterventionIntent> & intents) {
    MobilizationPlan plan;
    plan.model = model.name;
    plan.arch = model.kind;
    plan.n_layers = model.n_layers;
    plan.d_model = model.d_model;

    std::string detail;
    MobilizeStatus st = validate_model_descriptor(model, &detail);
    if (st != MobilizeStatus::Ok) {
        return refuse(plan, st, detail);
    }
    st = validate_resource_constraints(constraints, &detail);
    if (st != MobilizeStatus::Ok) {
        return refuse(plan, st, detail);
    }
    if (!constraints.allowed_dtypes.empty()) {
        for (const TensorDescriptor & t : model.tensors) {
            if (std::find(constraints.allowed_dtypes.begin(),
                          constraints.allowed_dtypes.end(), t.dtype) ==
                constraints.allowed_dtypes.end()) {
                return refuse(plan, MobilizeStatus::UnsupportedDtype, "dtype-not-allowed");
            }
        }
    }

    // Rights default-deny policy (informational + enforced below).
    if (constraints.allow_embedding_sites) {
        plan.allowed_overrides.push_back("embedding:explicit");
    } else {
        plan.prohibited_sites.push_back("embedding");
    }
    if (constraints.allow_output_sites) {
        plan.allowed_overrides.push_back("output:explicit");
    } else {
        plan.prohibited_sites.push_back("output");
    }
    if (constraints.allow_norm_sites) {
        plan.allowed_overrides.push_back("norm:explicit");
    } else {
        plan.prohibited_sites.push_back("norm");
    }
    std::sort(plan.prohibited_sites.begin(), plan.prohibited_sites.end());
    std::sort(plan.allowed_overrides.begin(), plan.allowed_overrides.end());

    // Basic intent validation + duplicate/singleton rules.
    std::set<std::string> intent_names;
    std::set<int32_t> singleton_seen;
    for (const InterventionIntent & in : intents) {
        st = validate_intent(in, &detail);
        if (st != MobilizeStatus::Ok) {
            return refuse(plan, st, detail);
        }
        if (in.layer_last >= model.n_layers) {
            return refuse(plan, MobilizeStatus::InvalidArgument, "layer-out-of-range");
        }
        if (!intent_names.insert(in.name).second) {
            return refuse(plan, MobilizeStatus::InvalidArgument, "duplicate-intent-name");
        }
        if (singleton_intent(in.kind) &&
            !singleton_seen.insert(static_cast<int32_t>(in.kind)).second) {
            return refuse(plan, MobilizeStatus::InvalidArgument, "duplicate-intent-kind");
        }
    }

    std::vector<SiteWindow> windows;
    std::map<std::string, uint32_t> quant_targets;
    uint64_t intervention_bytes = 0;
    uint64_t kv_bytes = 0;

    for (size_t idx = 0; idx < intents.size(); ++idx) {
        const InterventionIntent & in = intents[idx];

        if (in.kind == IntentKind::KvPolicy) {
            const uint64_t elems = sat_mul(sat_mul(model.n_layers, model.d_model), 2u);
            kv_bytes = bits_to_bytes(elems, in.kv_bits);
            SiteWindow w;
            w.intent_index = static_cast<uint32_t>(idx);
            w.intent = in.kind;
            w.intent_name = in.name;
            w.site = SiteKind::KvCache;
            w.layer_first = 0;
            w.layer_last = model.n_layers - 1;
            w.estimated_bytes = 0;
            windows.push_back(std::move(w));
            continue;
        }

        if (in.kind == IntentKind::EmbeddingBridge) {
            if (!constraints.allow_embedding_sites) {
                return refuse(plan, MobilizeStatus::ForbiddenSite, "embedding");
            }
            const TensorDescriptor * src = find_tensor(model, in.bridge_source);
            const TensorDescriptor * dst = find_tensor(model, in.bridge_target);
            if (src == nullptr || dst == nullptr) {
                return refuse(plan, MobilizeStatus::MetadataInsufficient, "bridge-endpoint-missing");
            }
            if (src->role != TensorRole::Embedding || dst->role != TensorRole::Embedding) {
                return refuse(plan, MobilizeStatus::ShapeMismatch, "bridge-endpoint-role");
            }
            const uint64_t cost = sat_mul(model.d_model, 4u); // two fp16 alignment maps
            SiteWindow w;
            w.intent_index = static_cast<uint32_t>(idx);
            w.intent = in.kind;
            w.intent_name = in.name;
            w.site = SiteKind::Embedding;
            w.layer_first = std::min(src->layer, dst->layer);
            w.layer_last = std::max(src->layer, dst->layer);
            w.tensor_names = {src->name, dst->name};
            std::sort(w.tensor_names.begin(), w.tensor_names.end());
            w.estimated_bytes = cost;
            intervention_bytes = sat_add(intervention_bytes, cost);
            windows.push_back(std::move(w));
            continue;
        }

        const TensorRole role = role_for_site(in.site);
        if (role == TensorRole::Embedding && !constraints.allow_embedding_sites) {
            return refuse(plan, MobilizeStatus::ForbiddenSite, "embedding");
        }
        if (role == TensorRole::Output && !constraints.allow_output_sites) {
            return refuse(plan, MobilizeStatus::ForbiddenSite, "output");
        }
        if (role == TensorRole::Norm && !constraints.allow_norm_sites) {
            return refuse(plan, MobilizeStatus::ForbiddenSite, "norm");
        }
        if (role == TensorRole::Router && model.kind != ArchKind::Moe) {
            return refuse(plan, MobilizeStatus::UnsupportedArchitecture, "router-on-non-moe");
        }

        std::vector<const TensorDescriptor *> matches;
        for (const TensorDescriptor & t : model.tensors) {
            if (t.role == role && t.layer >= in.layer_first && t.layer <= in.layer_last &&
                projection_matches(in.site, t.projection)) {
                matches.push_back(&t);
            }
        }
        std::sort(matches.begin(), matches.end(),
                  [](const TensorDescriptor * a, const TensorDescriptor * b) {
                      return a->name < b->name;
                  });
        if (matches.empty()) {
            return refuse(plan, MobilizeStatus::MetadataInsufficient, "no-tensor-for-site");
        }

        SiteWindow w;
        w.intent_index = static_cast<uint32_t>(idx);
        w.intent = in.kind;
        w.intent_name = in.name;
        w.site = in.site;
        w.layer_first = in.layer_first;
        w.layer_last = in.layer_last;

        for (const TensorDescriptor * t : matches) {
            if (in.kind == IntentKind::Adapter && (in.rank > t->rows || in.rank > t->cols)) {
                return refuse(plan, MobilizeStatus::ShapeMismatch, "adapter-rank-exceeds-tensor");
            }
            if (in.kind == IntentKind::QuantizationBudget) {
                const uint32_t eff = tensor_dtype_effective_bits(t->dtype);
                if (in.target_bits >= eff) {
                    return refuse(plan, MobilizeStatus::UnsupportedQuantization,
                                  "quant-target-not-a-reduction");
                }
                quant_targets[t->name] = in.target_bits;
            }
            const uint64_t cost = intent_tensor_bytes(in.kind, *t, in);
            w.tensor_names.push_back(t->name);
            w.estimated_bytes = sat_add(w.estimated_bytes, cost);
        }

        intervention_bytes = sat_add(intervention_bytes, w.estimated_bytes);
        windows.push_back(std::move(w));
    }

    // Weight envelope at effective bits, honouring quantization targets.
    uint64_t weight_bytes = 0;
    uint64_t quant_savings = 0;
    uint32_t quantized_tensors = 0;
    for (const TensorDescriptor & t : model.tensors) {
        const uint64_t elems = sat_mul(t.rows, t.cols);
        const uint32_t base_bits = tensor_dtype_effective_bits(t.dtype);
        const auto it = quant_targets.find(t.name);
        if (it != quant_targets.end()) {
            const uint64_t base = bits_to_bytes(elems, base_bits);
            const uint64_t proj = bits_to_bytes(elems, it->second);
            weight_bytes = sat_add(weight_bytes, proj);
            quant_savings = sat_add(quant_savings, sat_sub(base, proj));
            ++quantized_tensors;
        } else {
            weight_bytes = sat_add(weight_bytes, bits_to_bytes(elems, base_bits));
        }
    }

    std::set<std::string> targeted;
    for (const SiteWindow & w : windows) {
        for (const std::string & name : w.tensor_names) {
            targeted.insert(name);
        }
    }

    const uint64_t total_bytes = sat_add(sat_add(weight_bytes, intervention_bytes), kv_bytes);
    const uint64_t host_bytes = sat_add(weight_bytes, intervention_bytes);
    const uint64_t vram_bytes = kv_bytes;
    const uint64_t usable_budget = constraints.max_total_bytes - constraints.reserve_bytes;
    const uint64_t usable_vram =
            mul_div_floor(constraints.max_vram_bytes, constraints.vram_usable_permille, 1000u);

    if (total_bytes > usable_budget) {
        return refuse(plan, MobilizeStatus::BudgetExceeded, "total");
    }
    if (host_bytes > constraints.max_host_bytes) {
        return refuse(plan, MobilizeStatus::BudgetExceeded, "host");
    }
    if (vram_bytes > usable_vram) {
        return refuse(plan, MobilizeStatus::BudgetExceeded, "vram");
    }
    if (constraints.max_active_sites != 0 &&
        targeted.size() > static_cast<size_t>(constraints.max_active_sites)) {
        return refuse(plan, MobilizeStatus::BudgetExceeded, "active-sites");
    }

    plan.status = MobilizeStatus::Ok;
    plan.reason = "OK";
    plan.windows = std::move(windows);
    plan.targeted_tensors = static_cast<uint32_t>(targeted.size());
    plan.quantized_tensors = quantized_tensors;
    plan.weight_bytes = weight_bytes;
    plan.intervention_bytes = intervention_bytes;
    plan.quant_savings_bytes = quant_savings;
    plan.kv_bytes_per_token = kv_bytes;
    plan.total_bytes = total_bytes;
    plan.host_bytes = host_bytes;
    plan.vram_bytes = vram_bytes;
    plan.usable_budget_bytes = usable_budget;
    plan.within_budget = true;
    finalize_plan(plan);
    return plan;
}

// ---------------------------------------------------------------------------
// Canonical JSON / digests / receipts.
// ---------------------------------------------------------------------------

std::string canonical_plan_json(const MobilizationPlan & plan) {
    std::string out;
    out += "{\"schema\":\"cyber-llama.weight-mobilizer.v1\"";
    out += ",\"status\":";
    append_i64(out, static_cast<int64_t>(plan.status));
    out += ",\"status_token\":";
    append_json_string(out, mobilize_status_token(plan.status));
    out += ",\"reason\":";
    append_json_string(out, plan.reason);
    out += ",\"model\":";
    append_json_string(out, plan.model);
    out += ",\"arch\":";
    append_json_string(out, arch_kind_name(plan.arch));
    out += ",\"n_layers\":";
    append_u64(out, plan.n_layers);
    out += ",\"d_model\":";
    append_u64(out, plan.d_model);

    out += ",\"prohibited_sites\":";
    append_string_array(out, plan.prohibited_sites);
    out += ",\"allowed_overrides\":";
    append_string_array(out, plan.allowed_overrides);

    out += ",\"windows\":[";
    for (size_t i = 0; i < plan.windows.size(); ++i) {
        const SiteWindow & w = plan.windows[i];
        if (i != 0) {
            out.push_back(',');
        }
        out += "{\"intent_index\":";
        append_u64(out, w.intent_index);
        out += ",\"intent\":";
        append_json_string(out, intent_kind_name(w.intent));
        out += ",\"intent_name\":";
        append_json_string(out, w.intent_name);
        out += ",\"site\":";
        append_json_string(out, site_kind_name(w.site));
        out += ",\"layer_first\":";
        append_u64(out, w.layer_first);
        out += ",\"layer_last\":";
        append_u64(out, w.layer_last);
        out += ",\"estimated_bytes\":";
        append_u64(out, w.estimated_bytes);
        out += ",\"tensor_names\":";
        append_string_array(out, w.tensor_names);
        out.push_back('}');
    }
    out.push_back(']');

    out += ",\"targeted_tensors\":";
    append_u64(out, plan.targeted_tensors);
    out += ",\"quantized_tensors\":";
    append_u64(out, plan.quantized_tensors);
    out += ",\"weight_bytes\":";
    append_u64(out, plan.weight_bytes);
    out += ",\"intervention_bytes\":";
    append_u64(out, plan.intervention_bytes);
    out += ",\"quant_savings_bytes\":";
    append_u64(out, plan.quant_savings_bytes);
    out += ",\"kv_bytes_per_token\":";
    append_u64(out, plan.kv_bytes_per_token);
    out += ",\"total_bytes\":";
    append_u64(out, plan.total_bytes);
    out += ",\"host_bytes\":";
    append_u64(out, plan.host_bytes);
    out += ",\"vram_bytes\":";
    append_u64(out, plan.vram_bytes);
    out += ",\"usable_budget_bytes\":";
    append_u64(out, plan.usable_budget_bytes);
    out += ",\"within_budget\":";
    append_bool(out, plan.within_budget);
    out.push_back('}');
    return out;
}

std::string compute_plan_digest(const MobilizationPlan & plan) {
    return mobilize_sha256_hex(canonical_plan_json(plan));
}

bool verify_plan_digest(const MobilizationPlan & plan) {
    return !plan.digest.empty() && plan.digest == compute_plan_digest(plan);
}

std::string mobilize_sha256_hex(std::string_view data) {
    return sha256_impl(data);
}

MobilizationReceipt make_receipt(const MobilizationPlan & plan) {
    MobilizationReceipt r;
    r.plan_digest = plan.digest;
    r.model = plan.model;
    r.arch = plan.arch;
    r.status = plan.status;
    r.reason = plan.reason;
    r.n_layers = plan.n_layers;
    r.windows = static_cast<uint32_t>(plan.windows.size());
    r.targeted_tensors = plan.targeted_tensors;
    r.total_bytes = plan.total_bytes;
    r.budget_ok = plan.within_budget;
    r.digest = compute_receipt_digest(r);
    return r;
}

std::string canonical_receipt_json(const MobilizationReceipt & r) {
    std::string out;
    out += "{\"schema\":\"cyber-llama.weight-mobilizer.receipt.v1\"";
    out += ",\"plan_digest\":";
    append_json_string(out, r.plan_digest);
    out += ",\"model\":";
    append_json_string(out, r.model);
    out += ",\"arch\":";
    append_json_string(out, arch_kind_name(r.arch));
    out += ",\"status\":";
    append_i64(out, static_cast<int64_t>(r.status));
    out += ",\"status_token\":";
    append_json_string(out, mobilize_status_token(r.status));
    out += ",\"reason\":";
    append_json_string(out, r.reason);
    out += ",\"n_layers\":";
    append_u64(out, r.n_layers);
    out += ",\"windows\":";
    append_u64(out, r.windows);
    out += ",\"targeted_tensors\":";
    append_u64(out, r.targeted_tensors);
    out += ",\"total_bytes\":";
    append_u64(out, r.total_bytes);
    out += ",\"budget_ok\":";
    append_bool(out, r.budget_ok);
    out.push_back('}');
    return out;
}

std::string compute_receipt_digest(const MobilizationReceipt & receipt) {
    return mobilize_sha256_hex(canonical_receipt_json(receipt));
}

bool verify_receipt_digest(const MobilizationReceipt & receipt) {
    return !receipt.digest.empty() && receipt.digest == compute_receipt_digest(receipt);
}

} // namespace mobilize
} // namespace cyber_llama
