#include "cyber_llama/hop_compiler.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <limits>
#include <locale>
#include <sstream>
#include <string>
#include <vector>

namespace cyber_llama {
namespace hop_compiler {

// ---------------------------------------------------------------------------
// Status / names
// ---------------------------------------------------------------------------

const char * status_name(Status status) noexcept {
    switch (status) {
        case Status::Ok: return "Ok";
        case Status::InvalidDescriptor: return "InvalidDescriptor";
        case Status::UnsupportedDescriptor: return "UnsupportedDescriptor";
        case Status::InvalidWindow: return "InvalidWindow";
        case Status::WindowOverlap: return "WindowOverlap";
        case Status::WindowGap: return "WindowGap";
        case Status::MissingKvCapability: return "MissingKvCapability";
        case Status::KvBudgetExceeded: return "KvBudgetExceeded";
        case Status::HybridStateMismatch: return "HybridStateMismatch";
        case Status::InvalidHopBudget: return "InvalidHopBudget";
        case Status::InvalidPolicy: return "InvalidPolicy";
        case Status::ContextBudgetExceeded: return "ContextBudgetExceeded";
    }
    return "Unknown";
}

const char * status_reason(Status status) noexcept {
    switch (status) {
        case Status::Ok: return "OK";
        case Status::InvalidDescriptor: return "RED:invalid-descriptor";
        case Status::UnsupportedDescriptor: return "NODATA:unsupported-descriptor";
        case Status::InvalidWindow: return "RED:invalid-window";
        case Status::WindowOverlap: return "RED:window-overlap";
        case Status::WindowGap: return "RED:window-gap";
        case Status::MissingKvCapability: return "NODATA:missing-kv-capability";
        case Status::KvBudgetExceeded: return "RED:kv-budget-exceeded";
        case Status::HybridStateMismatch: return "RED:hybrid-state-mismatch";
        case Status::InvalidHopBudget: return "RED:invalid-hop-budget";
        case Status::InvalidPolicy: return "RED:invalid-kv-policy";
        case Status::ContextBudgetExceeded: return "RED:context-budget-exceeded";
    }
    return "NODATA:unknown";
}

bool reason_is_nodata(Status status) noexcept {
    if (status == Status::Ok) {
        return false;
    }
    const char * r = status_reason(status);
    return std::strncmp(r, "NODATA:", 7u) == 0;
}

bool reason_is_red(Status status) noexcept {
    if (status == Status::Ok) {
        return false;
    }
    const char * r = status_reason(status);
    return std::strncmp(r, "RED:", 4u) == 0;
}

const char * arch_family_name(ArchFamily family) noexcept {
    switch (family) {
        case ArchFamily::Generic: return "generic";
        case ArchFamily::Dense: return "dense";
        case ArchFamily::Llama: return "llama";
        case ArchFamily::Qwen: return "qwen";
        case ArchFamily::Gemma3: return "gemma3";
        case ArchFamily::Gemma4: return "gemma4";
        case ArchFamily::Lfm2Hybrid: return "lfm2-hybrid";
        case ArchFamily::NemotronHybrid: return "nemotron-hybrid";
        case ArchFamily::SsmHybrid: return "ssm-hybrid";
    }
    return "unknown";
}

namespace {

std::string to_lower_ascii(const std::string & s) {
    std::string out = s;
    for (char & c : out) {
        if (c >= 'A' && c <= 'Z') {
            c = static_cast<char>(c - 'A' + 'a');
        }
    }
    return out;
}

bool contains_tok(const std::string & s, const char * tok) {
    return s.find(tok) != std::string::npos;
}

} // namespace

ArchFamily arch_family_from_name(const std::string & name) noexcept {
    try {
        const std::string s = to_lower_ascii(name);
        if (contains_tok(s, "lfm2")) {
            return ArchFamily::Lfm2Hybrid;
        }
        if (contains_tok(s, "nemotron")) {
            return ArchFamily::NemotronHybrid;
        }
        if (contains_tok(s, "gemma4") || contains_tok(s, "gemma-4")) {
            return ArchFamily::Gemma4;
        }
        if (contains_tok(s, "gemma3") || contains_tok(s, "gemma-3") ||
            contains_tok(s, "gemma")) {
            return ArchFamily::Gemma3;
        }
        if (contains_tok(s, "qwen")) {
            return ArchFamily::Qwen;
        }
        if (contains_tok(s, "llama")) {
            return ArchFamily::Llama;
        }
        if (contains_tok(s, "mamba") || contains_tok(s, "ssm") ||
            contains_tok(s, "rwkv")) {
            return ArchFamily::SsmHybrid;
        }
        if (contains_tok(s, "dense") || contains_tok(s, "mistral") ||
            contains_tok(s, "phi") || contains_tok(s, "granite") ||
            contains_tok(s, "deepseek")) {
            return ArchFamily::Dense;
        }
    } catch (...) {
        return ArchFamily::Generic;
    }
    return ArchFamily::Generic;
}

const char * state_commit_hook_name(StateCommitHook hook) noexcept {
    switch (hook) {
        case StateCommitHook::Unspecified: return "unspecified";
        case StateCommitHook::Absent: return "absent";
        case StateCommitHook::PerPass: return "per-pass";
        case StateCommitHook::FinalPassOnly: return "final-pass-only";
    }
    return "unknown";
}

const char * kv_policy_mode_name(KvPolicyMode mode) noexcept {
    switch (mode) {
        case KvPolicyMode::Auto: return "auto";
        case KvPolicyMode::PreferShared: return "prefer-shared";
        case KvPolicyMode::RequireShared: return "require-shared";
        case KvPolicyMode::PreferGated: return "prefer-gated";
        case KvPolicyMode::RequireGated: return "require-gated";
    }
    return "unknown";
}

const char * kv_policy_kind_name(KvPolicyKind kind) noexcept {
    switch (kind) {
        case KvPolicyKind::Base: return "base";
        case KvPolicyKind::Shared: return "shared";
        case KvPolicyKind::Gated: return "gated";
    }
    return "unknown";
}

// ---------------------------------------------------------------------------
// Self-contained SHA-256
// ---------------------------------------------------------------------------

namespace {

struct Sha256 {
    uint32_t h[8];
    uint8_t block[64];
    size_t block_len = 0;
    uint64_t total_len = 0;

    Sha256() {
        h[0] = 0x6a09e667u; h[1] = 0xbb67ae85u;
        h[2] = 0x3c6ef372u; h[3] = 0xa54ff53au;
        h[4] = 0x510e527fu; h[5] = 0x9b05688cu;
        h[6] = 0x1f83d9abu; h[7] = 0x5be0cd19u;
    }

    static uint32_t rotr(uint32_t x, uint32_t n) {
        return (x >> n) | (x << (32u - n));
    }

    void transform(const uint8_t * p) {
        static const uint32_t k[64] = {
            0x428a2f98u,0x71374491u,0xb5c0fbcfu,0xe9b5dba5u,
            0x3956c25bu,0x59f111f1u,0x923f82a4u,0xab1c5ed5u,
            0xd807aa98u,0x12835b01u,0x243185beu,0x550c7dc3u,
            0x72be5d74u,0x80deb1feu,0x9bdc06a7u,0xc19bf174u,
            0xe49b69c1u,0xefbe4786u,0x0fc19dc6u,0x240ca1ccu,
            0x2de92c6fu,0x4a7484aau,0x5cb0a9dcu,0x76f988dau,
            0x983e5152u,0xa831c66du,0xb00327c8u,0xbf597fc7u,
            0xc6e00bf3u,0xd5a79147u,0x06ca6351u,0x14292967u,
            0x27b70a85u,0x2e1b2138u,0x4d2c6dfcu,0x53380d13u,
            0x650a7354u,0x766a0abbu,0x81c2c92eu,0x92722c85u,
            0xa2bfe8a1u,0xa81a664bu,0xc24b8b70u,0xc76c51a3u,
            0xd192e819u,0xd6990624u,0xf40e3585u,0x106aa070u,
            0x19a4c116u,0x1e376c08u,0x2748774cu,0x34b0bcb5u,
            0x391c0cb3u,0x4ed8aa4au,0x5b9cca4fu,0x682e6ff3u,
            0x748f82eeu,0x78a5636fu,0x84c87814u,0x8cc70208u,
            0x90befffau,0xa4506cebu,0xbef9a3f7u,0xc67178f2u
        };
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = (static_cast<uint32_t>(p[4 * i]) << 24)
                 | (static_cast<uint32_t>(p[4 * i + 1]) << 16)
                 | (static_cast<uint32_t>(p[4 * i + 2]) << 8)
                 | static_cast<uint32_t>(p[4 * i + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^
                                (w[i - 15] >> 3);
            const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^
                                (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = h[0], b = h[1], c = h[2], d = h[3];
        uint32_t e = h[4], f = h[5], g = h[6], hh = h[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            const uint32_t ch = (e & f) ^ ((~e) & g);
            const uint32_t temp1 = hh + S1 + ch + k[i] + w[i];
            const uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t temp2 = S0 + maj;
            hh = g; g = f; f = e; e = d + temp1;
            d = c; c = b; b = a; a = temp1 + temp2;
        }
        h[0] += a; h[1] += b; h[2] += c; h[3] += d;
        h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
    }

    void update(const uint8_t * data, size_t len) {
        total_len += static_cast<uint64_t>(len);
        while (len > 0) {
            const size_t take = std::min<size_t>(64u - block_len, len);
            std::memcpy(block + block_len, data, take);
            block_len += take;
            data += take;
            len -= take;
            if (block_len == 64u) {
                transform(block);
                block_len = 0;
            }
        }
    }

    void update_str(const std::string & s) {
        if (!s.empty()) {
            update(reinterpret_cast<const uint8_t *>(s.data()), s.size());
        }
    }

    std::string final_hex() {
        const uint64_t bit_len = total_len * 8u;
        const uint8_t pad = 0x80u;
        update(&pad, 1u);
        const uint8_t zero = 0u;
        while (block_len != 56u) {
            update(&zero, 1u);
        }
        uint8_t len_be[8];
        for (int i = 0; i < 8; ++i) {
            len_be[7 - i] = static_cast<uint8_t>((bit_len >> (8 * i)) & 0xFFu);
        }
        std::memcpy(block + 56, len_be, 8u);
        transform(block);
        static const char * hex = "0123456789abcdef";
        std::string out(64u, '0');
        for (int i = 0; i < 8; ++i) {
            for (int j = 0; j < 8; ++j) {
                const uint32_t nib = (h[i] >> (28 - 4 * j)) & 0xFu;
                out[static_cast<size_t>(i * 8 + j)] = hex[nib];
            }
        }
        return out;
    }
};

std::string json_escape(const std::string & s) {
    static const char * hex = "0123456789abcdef";
    std::string out;
    out.reserve(s.size() + 8u);
    for (unsigned char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20u) {
                    out += "\\u00";
                    out.push_back(hex[(c >> 4) & 0xFu]);
                    out.push_back(hex[c & 0xFu]);
                } else {
                    out.push_back(static_cast<char>(c));
                }
                break;
        }
    }
    return out;
}

std::string jstr(const std::string & s) {
    return std::string("\"") + json_escape(s) + "\"";
}

const char * jbool(bool b) {
    return b ? "true" : "false";
}

std::string jdouble(double v) {
    if (!std::isfinite(v)) {
        return "null";
    }
    std::ostringstream os;
    os.imbue(std::locale::classic());
    os.precision(17);
    os << v;
    return os.str();
}

uint64_t sat_mul(uint64_t a, uint64_t b) {
    const uint64_t cap = std::numeric_limits<uint64_t>::max() / 4u;
    if (a == 0u || b == 0u) {
        return 0u;
    }
    if (a > cap / b) {
        return cap;
    }
    const uint64_t v = a * b;
    return v > cap ? cap : v;
}

uint64_t sat_add(uint64_t a, uint64_t b) {
    const uint64_t cap = std::numeric_limits<uint64_t>::max() / 4u;
    if (a >= cap || b >= cap - a) {
        return cap;
    }
    return a + b;
}

struct FamilyProfile {
    const char * profile_name;
    uint32_t begin_pct;
    uint32_t end_pct;
    bool implies_hybrid;
    bool implies_ssm;
};

FamilyProfile profile_for(ArchFamily family) {
    switch (family) {
        case ArchFamily::Dense:
            return {"dense-contiguous", 25u, 75u, false, false};
        case ArchFamily::Llama:
            return {"llama-dense-contiguous", 25u, 75u, false, false};
        case ArchFamily::Qwen:
            return {"qwen-dense-moe", 25u, 75u, false, false};
        case ArchFamily::Gemma3:
            return {"gemma3-local-global", 25u, 75u, false, false};
        case ArchFamily::Gemma4:
            return {"gemma4-local-global", 25u, 75u, false, false};
        case ArchFamily::Lfm2Hybrid:
            return {"lfm2-hybrid-stateful", 25u, 75u, true, false};
        case ArchFamily::NemotronHybrid:
            return {"nemotron-hybrid-stateful", 25u, 75u, true, true};
        case ArchFamily::SsmHybrid:
            return {"ssm-hybrid-stateful", 25u, 75u, true, true};
        case ArchFamily::Generic:
        default:
            return {"generic-fallback", 25u, 75u, false, false};
    }
}

struct KvSelection {
    KvPolicyKind kind = KvPolicyKind::Base;
    uint64_t base = 0;
    uint64_t shared = 0;
    uint64_t gated = 0;
    uint64_t total = 0;
    double ratio = 1.0;
    long double ratio_ld = 1.0L;
};

bool select_kv_policy(uint32_t hops,
                      KvPolicyMode mode,
                      uint64_t base,
                      uint64_t gated_per_hop,
                      uint64_t shared_overhead,
                      bool shared_capable,
                      bool gated_capable,
                      double max_ratio,
                      KvSelection & out,
                      Status & err) {
    err = Status::Ok;
    if (base == 0u) {
        err = Status::InvalidDescriptor;
        return false;
    }
    if (hops <= 1u) {
        out = KvSelection();
        out.kind = KvPolicyKind::Base;
        out.base = base;
        out.shared = 0u;
        out.gated = 0u;
        out.total = base;
        out.ratio = 1.0;
        out.ratio_ld = 1.0L;
        return true;
    }

    const uint64_t shared_total = sat_add(base, shared_overhead);
    const long double shared_ratio_ld =
        static_cast<long double>(shared_total) / static_cast<long double>(base);
    const uint64_t gated_extra = sat_mul(gated_per_hop, hops - 1u);
    const uint64_t gated_total = sat_add(base, gated_extra);
    const long double gated_ratio_ld =
        static_cast<long double>(gated_total) / static_cast<long double>(base);
    const long double maxr = static_cast<long double>(max_ratio);

    const bool shared_ok = shared_capable && shared_ratio_ld <= maxr;
    const bool gated_ok = gated_capable && gated_ratio_ld <= maxr;

    auto pick_shared = [&]() -> bool {
        out = KvSelection();
        out.kind = KvPolicyKind::Shared;
        out.base = base;
        out.shared = shared_overhead;
        out.gated = 0u;
        out.total = shared_total;
        out.ratio = static_cast<double>(shared_ratio_ld);
        out.ratio_ld = shared_ratio_ld;
        return true;
    };
    auto pick_gated = [&]() -> bool {
        out = KvSelection();
        out.kind = KvPolicyKind::Gated;
        out.base = base;
        out.shared = 0u;
        out.gated = gated_extra;
        out.total = gated_total;
        out.ratio = static_cast<double>(gated_ratio_ld);
        out.ratio_ld = gated_ratio_ld;
        return true;
    };

    switch (mode) {
        case KvPolicyMode::Auto:
        case KvPolicyMode::PreferShared:
            if (shared_ok) {
                return pick_shared();
            }
            if (gated_ok) {
                return pick_gated();
            }
            err = (shared_capable || gated_capable) ? Status::KvBudgetExceeded
                                                    : Status::MissingKvCapability;
            return false;
        case KvPolicyMode::RequireShared:
            if (!shared_capable) {
                err = Status::MissingKvCapability;
                return false;
            }
            if (shared_ratio_ld > maxr) {
                err = Status::KvBudgetExceeded;
                return false;
            }
            return pick_shared();
        case KvPolicyMode::PreferGated:
            if (gated_ok) {
                return pick_gated();
            }
            if (shared_ok) {
                return pick_shared();
            }
            err = (shared_capable || gated_capable) ? Status::KvBudgetExceeded
                                                    : Status::MissingKvCapability;
            return false;
        case KvPolicyMode::RequireGated:
            if (!gated_capable) {
                err = Status::MissingKvCapability;
                return false;
            }
            if (gated_ratio_ld > maxr) {
                err = Status::KvBudgetExceeded;
                return false;
            }
            return pick_gated();
    }
    err = Status::InvalidPolicy;
    return false;
}

} // namespace

// ---------------------------------------------------------------------------
// SHA-256 public wrappers
// ---------------------------------------------------------------------------

std::string sha256_hex(const void * data, size_t len) {
    Sha256 h;
    if (data != nullptr && len > 0u) {
        h.update(reinterpret_cast<const uint8_t *>(data), len);
    }
    return h.final_hex();
}

std::string sha256_hex(const std::string & text) {
    return sha256_hex(text.data(), text.size());
}

// ---------------------------------------------------------------------------
// Window validation
// ---------------------------------------------------------------------------

Status validate_layer_windows(const std::vector<LayerRange> & windows,
                              uint32_t n_layer) {
    if (windows.empty() || n_layer == 0u) {
        return Status::InvalidWindow;
    }
    std::vector<LayerRange> sorted = windows;
    std::sort(sorted.begin(), sorted.end(),
              [](const LayerRange & a, const LayerRange & b) {
                  if (a.begin != b.begin) {
                      return a.begin < b.begin;
                  }
                  return a.end < b.end;
              });
    for (const LayerRange & w : sorted) {
        if (w.begin >= w.end || w.end > n_layer) {
            return Status::InvalidWindow;
        }
    }
    for (size_t i = 1; i < sorted.size(); ++i) {
        if (sorted[i].begin < sorted[i - 1].end) {
            return Status::WindowOverlap;
        }
        if (sorted[i].begin > sorted[i - 1].end) {
            return Status::WindowGap;
        }
    }
    return Status::Ok;
}

Status validate_hop_windows(const std::vector<LayerWindow> & windows,
                            uint32_t n_layer) {
    if (windows.empty() || n_layer == 0u) {
        return Status::InvalidWindow;
    }
    bool have_prev = false;
    uint32_t prev_end = 0u;
    for (const LayerWindow & w : windows) {
        if (w.first_layer >= w.last_layer_exclusive ||
            w.last_layer_exclusive > n_layer) {
            return Status::InvalidWindow;
        }
        if (w.shared_kv == w.gated_kv) {
            // Exactly one KV action (shared or gated) must be set.
            return Status::InvalidWindow;
        }
        if (have_prev) {
            if (w.first_layer < prev_end) {
                return Status::WindowOverlap;
            }
            if (w.first_layer > prev_end) {
                return Status::WindowGap;
            }
        }
        prev_end = w.last_layer_exclusive;
        have_prev = true;
    }
    return Status::Ok;
}

// ---------------------------------------------------------------------------
// Canonical JSON / receipt verification
// ---------------------------------------------------------------------------

std::string canonical_json_for(const HopPlanReceipt & r) {
    std::string o;
    o.reserve(1024u + r.hops.size() * 256u);

    o += "{\"schema\":\"cyber_llama.hop_compiler.v1\"";
    o += ",\"status\":";
    o += jstr(status_name(r.status));
    o += ",\"reason\":";
    o += jstr(r.reason);

    o += ",\"descriptor\":{\"model_name\":";
    o += jstr(r.model_name);
    o += ",\"family\":";
    o += jstr(arch_family_name(r.family));
    o += ",\"family_tag\":";
    o += jstr(r.family_tag);
    o += ",\"family_name\":";
    o += jstr(r.family_name);
    o += ",\"architecture_profile\":";
    o += jstr(r.architecture_profile);
    o += ",\"generic_fallback\":";
    o += jbool(r.generic_fallback);
    o += ",\"is_ssm\":";
    o += jbool(r.is_ssm);
    o += ",\"is_hybrid\":";
    o += jbool(r.is_hybrid);
    o += ",\"is_moe\":";
    o += jbool(r.is_moe);
    o += ",\"n_layer\":";
    o += std::to_string(r.n_layer);
    o += ",\"n_embd\":";
    o += std::to_string(r.n_embd);
    o += ",\"context_budget\":";
    o += std::to_string(r.context_budget);
    o += ",\"shared_kv_capable\":";
    o += jbool(r.shared_kv_capable);
    o += ",\"gated_kv_capable\":";
    o += jbool(r.gated_kv_capable);
    o += ",\"state_commit_hook\":";
    o += jstr(state_commit_hook_name(r.state_commit_hook));
    o += "}";

    o += ",\"request\":{\"target_hops\":";
    o += std::to_string(r.requested_hops);
    o += ",\"min_hops\":";
    o += std::to_string(r.requested_min_hops);
    o += ",\"max_hops\":";
    o += std::to_string(r.requested_max_hops);
    o += ",\"required_context_tokens\":";
    o += std::to_string(r.required_context_tokens);
    o += ",\"kv_mode\":";
    o += jstr(kv_policy_mode_name(r.requested_kv_mode));
    o += ",\"kv_max_ratio\":";
    o += jdouble(r.requested_kv_max_ratio);
    o += ",\"base_kv_bytes\":";
    o += std::to_string(r.requested_base_kv_bytes);
    o += ",\"gated_kv_bytes_per_hop\":";
    o += std::to_string(r.requested_gated_kv_bytes_per_hop);
    o += ",\"shared_kv_bytes\":";
    o += std::to_string(r.requested_shared_kv_bytes);
    o += ",\"fallback_to_single_hop\":";
    o += jbool(r.fallback_allowed);
    o += "}";

    o += ",\"plan\":{\"core_begin\":";
    o += std::to_string(r.core_begin);
    o += ",\"core_end\":";
    o += std::to_string(r.core_end);
    o += ",\"core_windows\":[";
    for (size_t i = 0; i < r.core_windows.size(); ++i) {
        if (i > 0u) {
            o += ",";
        }
        o += "{\"begin\":";
        o += std::to_string(r.core_windows[i].begin);
        o += ",\"end\":";
        o += std::to_string(r.core_windows[i].end);
        o += "}";
    }
    o += "]";
    o += ",\"hop_count\":";
    o += std::to_string(r.hop_count);
    o += ",\"single_hop_fallback_used\":";
    o += jbool(r.single_hop_fallback_used);
    o += ",\"fallback_reason\":";
    o += jstr(r.fallback_reason);
    o += ",\"state_commit_gated\":";
    o += jbool(r.state_commit_gated);
    o += "}";

    o += ",\"hops\":[";
    for (size_t hi = 0; hi < r.hops.size(); ++hi) {
        const HopPlan & hp = r.hops[hi];
        if (hi > 0u) {
            o += ",";
        }
        o += "{\"hop\":";
        o += std::to_string(hp.hop_index);
        o += ",\"is_final\":";
        o += jbool(hp.is_final);
        o += ",\"terminal\":";
        o += jbool(hp.terminal);
        o += ",\"early_halt_allowed\":";
        o += jbool(hp.early_halt_allowed);
        o += ",\"reads_shadow_state\":";
        o += jbool(hp.reads_shadow_state);
        o += ",\"commits_state\":";
        o += jbool(hp.commits_state);
        o += ",\"layer_evaluations\":";
        o += std::to_string(hp.layer_evaluations);
        o += ",\"windows\":[";
        for (size_t wi = 0; wi < hp.windows.size(); ++wi) {
            const LayerWindow & lw = hp.windows[wi];
            if (wi > 0u) {
                o += ",";
            }
            o += "{\"first_layer\":";
            o += std::to_string(lw.first_layer);
            o += ",\"last_layer_exclusive\":";
            o += std::to_string(lw.last_layer_exclusive);
            o += ",\"shared_kv\":";
            o += jbool(lw.shared_kv);
            o += ",\"gated_kv\":";
            o += jbool(lw.gated_kv);
            o += ",\"contains_ssm_state\":";
            o += jbool(lw.contains_ssm_state);
            o += ",\"reads_shadow_state\":";
            o += jbool(lw.reads_shadow_state);
            o += ",\"commits_state\":";
            o += jbool(lw.commits_state);
            o += "}";
        }
        o += "]}";
    }
    o += "]";

    o += ",\"kv\":{\"policy\":";
    o += jstr(kv_policy_kind_name(r.kv.kind));
    o += ",\"shared_kv\":";
    o += jbool(r.kv.shared_kv);
    o += ",\"gated_kv\":";
    o += jbool(r.kv.gated_kv);
    o += ",\"commit_hook_required\":";
    o += jbool(r.kv.commit_hook_required);
    o += ",\"commit_hook_present\":";
    o += jbool(r.kv.commit_hook_present);
    o += ",\"final_pass_commit_only\":";
    o += jbool(r.kv.final_pass_commit_only);
    o += ",\"base_kv_bytes\":";
    o += std::to_string(r.kv.base_kv_bytes);
    o += ",\"shared_kv_bytes\":";
    o += std::to_string(r.kv.shared_kv_bytes);
    o += ",\"gated_kv_bytes\":";
    o += std::to_string(r.kv.gated_kv_bytes);
    o += ",\"total_kv_bytes\":";
    o += std::to_string(r.kv.total_kv_bytes);
    o += ",\"ratio\":";
    o += jdouble(r.kv.ratio);
    o += ",\"max_ratio\":";
    o += jdouble(r.kv.max_ratio);
    o += ",\"within_budget\":";
    o += jbool(r.kv.within_budget);
    o += "}";

    o += ",\"halt\":{\"min_hops\":";
    o += std::to_string(r.halt.min_hops);
    o += ",\"max_hops\":";
    o += std::to_string(r.halt.max_hops);
    o += ",\"hop_budget\":";
    o += std::to_string(r.halt.hop_budget);
    o += ",\"allow_early_halt\":";
    o += jbool(r.halt.allow_early_halt);
    o += ",\"require_external_verifier\":";
    o += jbool(r.halt.require_external_verifier);
    o += ",\"first_early_halt_after_hop\":";
    o += std::to_string(r.halt.first_early_halt_after_hop);
    o += ",\"residual_threshold\":";
    o += jdouble(r.halt.residual_threshold);
    o += ",\"entropy_threshold\":";
    o += jdouble(r.halt.entropy_threshold);
    o += ",\"margin_threshold\":";
    o += jdouble(r.halt.margin_threshold);
    o += ",\"verifier_threshold\":";
    o += jdouble(r.halt.verifier_threshold);
    o += ",\"default_halt_reason\":";
    o += jstr(r.halt.default_halt_reason);
    o += ",\"early_halt_reason\":";
    o += jstr(r.halt.early_halt_reason);
    o += ",\"verifier_absent_reason\":";
    o += jstr(r.halt.verifier_absent_reason);
    o += "}}";
    return o;
}

bool verify_receipt(const HopPlanReceipt & receipt) {
    if (receipt.digest.size() != 64u) {
        return false;
    }
    if (canonical_json_for(receipt) != receipt.canonical_json) {
        return false;
    }
    return sha256_hex(receipt.canonical_json) == receipt.digest;
}

// ---------------------------------------------------------------------------
// Hop-plan compiler
// ---------------------------------------------------------------------------

HopPlanReceipt compile_hop_plan(const ModelDescriptor & descriptor,
                                const CompileRequest & request) {
    HopPlanReceipt r;

    // Deterministic echo of descriptor/request fields so even failures carry a
    // complete, tamper-evident receipt.
    r.model_name = descriptor.name;
    r.family = descriptor.family;
    r.family_name = arch_family_name(descriptor.family);
    r.family_tag = descriptor.family_tag;
    r.is_ssm = descriptor.is_ssm;
    r.is_hybrid = descriptor.is_hybrid;
    r.is_moe = descriptor.is_moe;
    r.n_layer = descriptor.n_layer;
    r.n_embd = descriptor.n_embd;
    r.context_budget = descriptor.context_budget;
    r.shared_kv_capable = descriptor.shared_kv_capable;
    r.gated_kv_capable = descriptor.gated_kv_capable;
    r.state_commit_hook = descriptor.state_commit_hook;

    r.requested_hops = request.target_hops;
    r.requested_min_hops = request.min_hops;
    r.requested_max_hops = request.max_hops;
    r.required_context_tokens = request.required_context_tokens != 0u
                                    ? request.required_context_tokens
                                    : descriptor.context_budget;
    r.requested_kv_mode = request.kv_mode;
    r.requested_kv_max_ratio = request.kv_max_ratio;
    r.requested_base_kv_bytes = request.base_kv_bytes;
    r.requested_gated_kv_bytes_per_hop = request.gated_kv_bytes_per_hop;
    r.requested_shared_kv_bytes = request.shared_kv_bytes;
    r.fallback_allowed = request.fallback_to_single_hop;

    // Default halt hints copied for both success and failure paths.
    r.halt.residual_threshold = request.halt.residual_threshold;
    r.halt.entropy_threshold = request.halt.entropy_threshold;
    r.halt.margin_threshold = request.halt.margin_threshold;
    r.halt.verifier_threshold = request.halt.verifier_threshold;
    r.halt.require_external_verifier = request.halt.require_external_verifier;

    auto finalize_error = [&](Status s) -> HopPlanReceipt {
        r.status = s;
        r.reason = status_reason(s);
        r.canonical_json = canonical_json_for(r);
        r.digest = sha256_hex(r.canonical_json);
        return r;
    };
    auto finalize_ok = [&]() -> HopPlanReceipt {
        r.status = Status::Ok;
        r.reason = status_reason(Status::Ok);
        r.canonical_json = canonical_json_for(r);
        r.digest = sha256_hex(r.canonical_json);
        return r;
    };

    // 1. Request validation.
    if (request.max_hops < 1u || request.max_hops > kMaxHops ||
        request.min_hops < 1u || request.min_hops > request.max_hops ||
        request.target_hops < request.min_hops ||
        request.target_hops > request.max_hops) {
        return finalize_error(Status::InvalidHopBudget);
    }
    if (!std::isfinite(request.kv_max_ratio) ||
        request.kv_max_ratio < 1.0 ||
        request.kv_max_ratio > kMaxKvRatio) {
        return finalize_error(Status::InvalidPolicy);
    }
    if (static_cast<uint32_t>(request.kv_mode) >
        static_cast<uint32_t>(KvPolicyMode::RequireGated)) {
        return finalize_error(Status::InvalidPolicy);
    }
    auto finite_nonneg = [](double v) {
        return std::isfinite(v) && v >= 0.0;
    };
    if (!finite_nonneg(request.halt.residual_threshold) ||
        !finite_nonneg(request.halt.entropy_threshold) ||
        !finite_nonneg(request.halt.margin_threshold) ||
        !finite_nonneg(request.halt.verifier_threshold)) {
        return finalize_error(Status::InvalidPolicy);
    }

    // 2. Descriptor geometry/enums.
    if (static_cast<uint32_t>(descriptor.family) >
            static_cast<uint32_t>(ArchFamily::SsmHybrid) ||
        static_cast<uint32_t>(descriptor.state_commit_hook) >
            static_cast<uint32_t>(StateCommitHook::FinalPassOnly)) {
        return finalize_error(Status::UnsupportedDescriptor);
    }
    if (descriptor.n_layer == 0u || descriptor.n_embd == 0u ||
        descriptor.context_budget == 0u) {
        return finalize_error(Status::InvalidDescriptor);
    }
    if (descriptor.n_layer > kMaxLayers ||
        descriptor.n_embd > kMaxEmbd ||
        descriptor.context_budget > kMaxContext) {
        return finalize_error(Status::UnsupportedDescriptor);
    }

    // 3. Architecture family resolution with generic unseen fallback.
    ArchFamily family = descriptor.family;
    bool generic_fallback = false;
    if (family == ArchFamily::Generic) {
        ArchFamily from_tag = arch_family_from_name(descriptor.family_tag);
        if (from_tag == ArchFamily::Generic && !descriptor.name.empty()) {
            from_tag = arch_family_from_name(descriptor.name);
        }
        if (from_tag != ArchFamily::Generic) {
            family = from_tag;
        } else {
            generic_fallback = true;
        }
    }
    const FamilyProfile profile = profile_for(family);
    r.family = family;
    r.family_name = arch_family_name(family);
    r.architecture_profile = profile.profile_name;
    r.generic_fallback = generic_fallback;
    if (r.family_tag.empty()) {
        r.family_tag = arch_family_name(family);
    }

    const bool implied_stateful = profile.implies_hybrid || profile.implies_ssm;
    if (implied_stateful && !(descriptor.is_ssm || descriptor.is_hybrid)) {
        // Hybrid/SSM family tag without corresponding state flags.
        return finalize_error(Status::HybridStateMismatch);
    }
    const bool needs_state_gate =
        descriptor.is_ssm || descriptor.is_hybrid || implied_stateful;

    // 4. KV capability / context budget.
    if (!descriptor.shared_kv_capable && !descriptor.gated_kv_capable) {
        return finalize_error(Status::MissingKvCapability);
    }
    if (r.required_context_tokens > descriptor.context_budget) {
        return finalize_error(Status::ContextBudgetExceeded);
    }

    // 5. Loopable windows (explicit validated, or family-profile default core).
    std::vector<LayerRange> windows;
    if (descriptor.loopable_windows.empty()) {
        uint32_t core_begin = 0u;
        uint32_t end = descriptor.n_layer;
        if (descriptor.n_layer >= 4u) {
            core_begin = (descriptor.n_layer * profile.begin_pct) / 100u;
            end = (descriptor.n_layer * profile.end_pct) / 100u;
            if (end <= core_begin) {
                core_begin = 0u;
                end = descriptor.n_layer;
            }
            if (end > descriptor.n_layer) {
                end = descriptor.n_layer;
            }
        }
        if (core_begin >= end) {
            return finalize_error(Status::InvalidWindow);
        }
        windows.push_back({core_begin, end});
    } else {
        const Status ws =
            validate_layer_windows(descriptor.loopable_windows, descriptor.n_layer);
        if (ws != Status::Ok) {
            return finalize_error(ws);
        }
        windows = descriptor.loopable_windows;
        std::sort(windows.begin(), windows.end(),
                  [](const LayerRange & a, const LayerRange & b) {
                      if (a.begin != b.begin) {
                          return a.begin < b.begin;
                      }
                      return a.end < b.end;
                  });
    }
    r.core_windows = windows;
    r.core_begin = windows.front().begin;
    r.core_end = windows.back().end;

    // 6. Synthetic KV byte model.
    uint64_t base = request.base_kv_bytes;
    if (base == 0u) {
        base = sat_mul(sat_mul(descriptor.n_layer, descriptor.n_embd),
                       descriptor.context_budget);
        if (base == 0u) {
            base = 1u;
        }
    }
    uint64_t gated_per_hop = request.gated_kv_bytes_per_hop;
    if (gated_per_hop == 0u) {
        gated_per_hop = base / 8u;
        if (gated_per_hop == 0u) {
            gated_per_hop = 1u;
        }
    }

    // 7. State-commit compatibility and KV policy selection for target hops.
    uint32_t hop_count = request.target_hops;
    KvSelection sel;
    Status failure = Status::Ok;
    const bool hook_ok =
        descriptor.state_commit_hook == StateCommitHook::FinalPassOnly;
    if (needs_state_gate && hop_count > 1u && !hook_ok) {
        failure = Status::HybridStateMismatch;
    } else {
        Status kv_err = Status::Ok;
        if (!select_kv_policy(hop_count, request.kv_mode, base, gated_per_hop,
                              request.shared_kv_bytes,
                              descriptor.shared_kv_capable,
                              descriptor.gated_kv_capable,
                              request.kv_max_ratio, sel, kv_err)) {
            failure = kv_err;
        }
    }

    bool used_fallback = false;
    std::string fallback_reason;
    if (failure != Status::Ok) {
        const bool can_fallback = request.fallback_to_single_hop &&
                                  request.min_hops <= 1u &&
                                  hop_count > 1u;
        if (!can_fallback) {
            return finalize_error(failure);
        }
        used_fallback = true;
        fallback_reason = status_reason(failure);
        hop_count = 1u;
        sel = KvSelection();
        sel.kind = KvPolicyKind::Base;
        sel.base = base;
        sel.shared = 0u;
        sel.gated = 0u;
        sel.total = base;
        sel.ratio = 1.0;
        sel.ratio_ld = 1.0L;
    }
    r.single_hop_fallback_used = used_fallback;
    r.fallback_reason = fallback_reason;

    // 8. KV policy plan.
    r.kv.kind = sel.kind;
    r.kv.shared_kv = (sel.kind == KvPolicyKind::Shared);
    r.kv.gated_kv = (sel.kind == KvPolicyKind::Gated);
    r.kv.commit_hook_required = needs_state_gate && hop_count > 1u;
    r.kv.commit_hook_present = needs_state_gate && hook_ok;
    r.kv.final_pass_commit_only = true;
    r.kv.base_kv_bytes = sel.base;
    r.kv.shared_kv_bytes = sel.shared;
    r.kv.gated_kv_bytes = sel.gated;
    r.kv.total_kv_bytes = sel.total;
    r.kv.ratio = sel.ratio;
    r.kv.max_ratio = request.kv_max_ratio;
    r.kv.within_budget =
        sel.ratio_ld <= static_cast<long double>(request.kv_max_ratio);
    if (!r.kv.within_budget) {
        return finalize_error(Status::KvBudgetExceeded);
    }
    r.state_commit_gated = needs_state_gate && hop_count > 1u;

    // 9. Adaptive halt hints + hop budget.
    const uint32_t effective_min =
        std::min(request.min_hops, hop_count);
    r.halt.min_hops = effective_min;
    r.halt.max_hops = hop_count;
    r.halt.hop_budget = hop_count;
    const bool early_halt =
        request.halt.allow_early_halt && hop_count > effective_min;
    r.halt.allow_early_halt = early_halt;
    r.halt.first_early_halt_after_hop = early_halt ? effective_min : 0u;

    // 10. Per-hop layer-window schedule.
    r.hops.clear();
    r.hops.reserve(hop_count);
    for (uint32_t h = 0u; h < hop_count; ++h) {
        HopPlan hp;
        hp.hop_index = h;
        hp.is_final = (h + 1u == hop_count);
        hp.terminal = hp.is_final;
        hp.early_halt_allowed =
            early_halt && (h + 1u) >= effective_min && !hp.is_final;
        hp.reads_shadow_state = needs_state_gate && !hp.is_final;
        hp.commits_state = hp.is_final;

        uint32_t evals = 0u;
        for (const LayerRange & cw : windows) {
            LayerWindow lw;
            lw.first_layer = cw.begin;
            lw.last_layer_exclusive = cw.end;
            if (sel.kind == KvPolicyKind::Shared) {
                if (h == 0u) {
                    lw.gated_kv = true;
                } else {
                    lw.shared_kv = true;
                }
            } else {
                // Base single-hop and Gated multi-hop both append KV writes.
                lw.gated_kv = true;
            }
            lw.contains_ssm_state = needs_state_gate;
            lw.reads_shadow_state = hp.reads_shadow_state;
            lw.commits_state = hp.commits_state;
            evals += lw.length();
            hp.windows.push_back(lw);
        }
        hp.layer_evaluations = evals;
        const Status ws =
            validate_hop_windows(hp.windows, descriptor.n_layer);
        if (ws != Status::Ok) {
            return finalize_error(ws);
        }
        r.hops.push_back(hp);
    }
    r.hop_count = hop_count;

    return finalize_ok();
}

} // namespace hop_compiler
} // namespace cyber_llama
