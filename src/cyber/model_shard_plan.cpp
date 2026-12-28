// SPDX-License-Identifier: MIT
// Provenance-Declaration: cyber-llama fork addition (commit 128a487c7, module model_shard_plan; rights MIT-llama-fork; base LICENSE MIT, NOTICE.cyber.md).
// Origin: original-invention.
// Clean-room: authored for cyber-llama from published algorithms, standard mathematics, public specifications and concept-level design notes; no third-party or sibling-repository code copied (NOTICE.cyber.md section 2).
// Provenance note: author declaration observed on disk; not an independent legal attestation.
// Clean-room deterministic model shard / offload placement planner prototype.
// Classical CPU scalar arithmetic only; no quantum algorithm or speedup claim.
// All latency/cost figures are estimates from caller-supplied hints.
// See include/cyber_llama/model_shard_plan.hpp for the contract.

#include "cyber_llama/model_shard_plan.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <utility>

namespace cyber_llama {
namespace model_shard_plan {

namespace {

// ---------------------------------------------------------------------------
// Small deterministic helpers
// ---------------------------------------------------------------------------

bool finite_d(double v) noexcept { return std::isfinite(v); }

uint64_t sat_add(uint64_t a, uint64_t b) noexcept {
    if (a > UINT64_MAX - b) return UINT64_MAX;
    return a + b;
}

// Exact bounded add: false on overflow or when the result exceeds kHardMaxBytes.
bool add_bounded(uint64_t & acc, uint64_t v) noexcept {
    if (acc > kHardMaxBytes || v > kHardMaxBytes - acc) return false;
    acc += v;
    return true;
}

bool mul_bounded(uint64_t a, uint64_t b, uint64_t & out) noexcept {
    if (a == 0u || b == 0u) {
        out = 0u;
        return true;
    }
    if (a > UINT64_MAX / b) return false;
    out = a * b;
    return out <= kHardMaxBytes;
}

bool valid_layer_kind(LayerKind kind) noexcept {
    switch (kind) {
    case LayerKind::Embedding:
    case LayerKind::Attention:
    case LayerKind::Ssm:
    case LayerKind::Moe:
    case LayerKind::Dense:
    case LayerKind::Norm:
    case LayerKind::Output:
        return true;
    }
    return false;
}

bool valid_dtype(DType dtype) noexcept {
    switch (dtype) {
    case DType::F32:
    case DType::F16:
    case DType::Bf16:
    case DType::Q8:
    case DType::Q4:
    case DType::Q2:
        return true;
    }
    return false;
}

bool valid_device_kind(DeviceKind kind) noexcept {
    return kind == DeviceKind::Gpu || kind == DeviceKind::Cpu;
}

bool valid_preference(DevicePreference pref) noexcept {
    return pref == DevicePreference::Auto ||
           pref == DevicePreference::ForceCpu ||
           pref == DevicePreference::ForceGpu;
}

// ---------------------------------------------------------------------------
// JSON / number formatting (deterministic, locale-guarded decimal point)
// ---------------------------------------------------------------------------

std::string format_double(double v) {
    if (!finite_d(v)) return "0";
    if (v == 0.0) return "0";
    char buf[64];
    const int n = std::snprintf(buf, sizeof(buf), "%.17g", v);
    if (n <= 0) return "0";
    std::string s(buf, static_cast<size_t>(n));
    for (char & c : s) {
        if (c == ',') c = '.';
    }
    return s;
}

void append_json_string(std::string & out, std::string_view s) {
    out.push_back('"');
    static const char * hex = "0123456789abcdef";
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
                out.push_back(hex[(c >> 4) & 0xfu]);
                out.push_back(hex[c & 0xfu]);
            } else {
                out.push_back(static_cast<char>(c));
            }
            break;
        }
    }
    out.push_back('"');
}

void append_json_bool(std::string & out, bool v) { out += (v ? "true" : "false"); }

void append_json_u64(std::string & out, uint64_t v) {
    out += std::to_string(v);
}

void append_json_double(std::string & out, double v) {
    out += format_double(v);
}

// ---------------------------------------------------------------------------
// Self-contained SHA-256 (FIPS 180-4), lowercase hex
// ---------------------------------------------------------------------------

class Sha256 {
public:
    Sha256() { reset(); }

    void update(const uint8_t * data, size_t len) {
        if (data == nullptr || len == 0u) return;
        total_bytes_ += static_cast<uint64_t>(len);
        size_t offset = 0;
        if (buffer_len_ > 0u) {
            const size_t need = 64u - buffer_len_;
            const size_t take = len < need ? len : need;
            std::memcpy(buffer_ + buffer_len_, data, take);
            buffer_len_ += take;
            offset += take;
            if (buffer_len_ == 64u) {
                transform(buffer_);
                buffer_len_ = 0u;
            }
        }
        while (offset + 64u <= len) {
            transform(data + offset);
            offset += 64u;
        }
        if (offset < len) {
            const size_t rem = len - offset;
            std::memcpy(buffer_, data + offset, rem);
            buffer_len_ = rem;
        }
    }

    std::string hex_digest() {
        const uint64_t total_bits = total_bytes_ * 8u;
        const uint8_t pad = 0x80u;
        update(&pad, 1u);
        const uint8_t zero = 0x00u;
        while (buffer_len_ != 56u) update(&zero, 1u);
        uint8_t len_be[8];
        for (int i = 0; i < 8; ++i) {
            len_be[7 - i] =
                static_cast<uint8_t>((total_bits >> (8 * i)) & 0xffu);
        }
        std::memcpy(buffer_ + 56u, len_be, 8u);
        transform(buffer_);
        buffer_len_ = 0u;
        static const char * hex = "0123456789abcdef";
        std::string out;
        out.reserve(64u);
        for (uint32_t w : state_) {
            for (int shift = 28; shift >= 0; shift -= 4) {
                out.push_back(hex[(w >> shift) & 0xfu]);
            }
        }
        return out;
    }

private:
    static uint32_t rotr(uint32_t x, uint32_t n) noexcept {
        return (x >> n) | (x << (32u - n));
    }

    void reset() {
        state_[0] = 0x6a09e667u;
        state_[1] = 0xbb67ae85u;
        state_[2] = 0x3c6ef372u;
        state_[3] = 0xa54ff53au;
        state_[4] = 0x510e527fu;
        state_[5] = 0x9b05688cu;
        state_[6] = 0x1f83d9abu;
        state_[7] = 0x5be0cd19u;
        total_bytes_ = 0u;
        buffer_len_ = 0u;
        std::memset(buffer_, 0, sizeof(buffer_));
    }

    void transform(const uint8_t block[64]) {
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
        for (int i = 0; i < 16; ++i) {
            w[i] = (static_cast<uint32_t>(block[i * 4 + 0]) << 24) |
                   (static_cast<uint32_t>(block[i * 4 + 1]) << 16) |
                   (static_cast<uint32_t>(block[i * 4 + 2]) << 8) |
                   static_cast<uint32_t>(block[i * 4 + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 =
                rotr(w[i - 15], 7u) ^ rotr(w[i - 15], 18u) ^ (w[i - 15] >> 3u);
            const uint32_t s1 =
                rotr(w[i - 2], 17u) ^ rotr(w[i - 2], 19u) ^ (w[i - 2] >> 10u);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = state_[0];
        uint32_t b = state_[1];
        uint32_t c = state_[2];
        uint32_t d = state_[3];
        uint32_t e = state_[4];
        uint32_t f = state_[5];
        uint32_t g = state_[6];
        uint32_t h = state_[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t s1 = rotr(e, 6u) ^ rotr(e, 11u) ^ rotr(e, 25u);
            const uint32_t ch = (e & f) ^ ((~e) & g);
            const uint32_t temp1 = h + s1 + ch + k[i] + w[i];
            const uint32_t s0 = rotr(a, 2u) ^ rotr(a, 13u) ^ rotr(a, 22u);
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
        state_[0] += a;
        state_[1] += b;
        state_[2] += c;
        state_[3] += d;
        state_[4] += e;
        state_[5] += f;
        state_[6] += g;
        state_[7] += h;
    }

    uint32_t state_[8];
    uint64_t total_bytes_;
    uint8_t buffer_[64];
    size_t buffer_len_;
};

// ---------------------------------------------------------------------------
// Normalized descriptor
// ---------------------------------------------------------------------------

struct DevicePools {
    uint64_t weight_capacity = 0;
    uint64_t kv_capacity = 0;
    uint64_t weight_used = 0;
    uint64_t kv_used = 0;
    uint64_t staging_used = 0;
};

struct NormLayer {
    const LayerSpec * spec = nullptr;
    uint32_t index = 0;
    LayerKind kind = LayerKind::Dense;
    uint64_t weight = 0;      // non-expert weight bytes
    uint64_t kv = 0;
    uint64_t expert_bytes = 0; // per expert
    uint32_t expert_count = 0;
    uint64_t experts_total = 0;
    uint64_t total = 0; // weight + kv + experts
};

struct NormDevice {
    const DeviceSpec * spec = nullptr;
    uint32_t index = 0;
    DevicePools capacity; // weight_capacity / kv_capacity only
};

struct NormInput {
    std::vector<NormDevice> devices;
    std::vector<NormLayer> layers; // sorted by layer_index
    uint64_t total_weight_bytes = 0;
    uint64_t total_kv_bytes = 0;
    uint64_t total_model_bytes = 0;
    uint64_t total_capacity_bytes = 0;
    uint64_t gpu_capacity_bytes = 0;
    uint64_t cpu_capacity_bytes = 0;
};

bool pool_can_charge(const DevicePools & p, uint64_t weight, uint64_t kv,
                     uint64_t staging, uint64_t scratch) noexcept {
    if (weight > p.weight_capacity) return false;
    if (p.weight_used > p.weight_capacity - weight) return false;
    if (kv > 0u) {
        if (p.kv_capacity > 0u) {
            if (p.kv_used > p.kv_capacity) return false;
            if (kv > p.kv_capacity - p.kv_used) return false;
        } else {
            const uint64_t after_weight =
                p.weight_capacity - p.weight_used - weight;
            if (kv > after_weight) return false;
        }
    }
    if (staging > 0u) {
        if (p.staging_used > scratch) return false;
        if (staging > scratch - p.staging_used) return false;
    }
    return true;
}

void pool_charge(DevicePools & p, uint64_t weight, uint64_t kv,
                 uint64_t staging) noexcept {
    p.weight_used += weight;
    if (kv > 0u) {
        if (p.kv_capacity > 0u) {
            p.kv_used += kv;
        } else {
            p.weight_used += kv;
        }
    }
    p.staging_used += staging;
}

Status validate_constraints(const Constraints & c) noexcept {
    // This prototype always co-locates an attention layer with its KV bytes;
    // requesting the opposite is rejected rather than silently ignored.
    if (!c.keep_attention_with_kv) return Status::NoDataInvalidConfig;
    if (!finite_d(c.cpu_compute_factor) || c.cpu_compute_factor <= 0.0) {
        return Status::NoDataInvalidConfig;
    }
    if (!finite_d(c.gpu_compute_factor) || c.gpu_compute_factor <= 0.0) {
        return Status::NoDataInvalidConfig;
    }
    if (c.max_experts_per_device > kHardMaxExpertsPerLayer) {
        return Status::NoDataInvalidConfig;
    }
    if (c.max_layers_per_device > kHardMaxLayers) {
        return Status::NoDataInvalidConfig;
    }
    if (c.max_transfer_bytes > kHardMaxBytes) {
        return Status::NoDataInvalidConfig;
    }
    if (!valid_preference(c.embedding_device) ||
        !valid_preference(c.output_device)) {
        return Status::NoDataInvalidConfig;
    }
    return Status::Ok;
}

// Validate every descriptor and fill the normalized form. Never throws for
// caller-controlled content.
Status normalize(const Input & in, NormInput & ni) {
    Status st = validate_constraints(in.config.constraints);
    if (st != Status::Ok) return st;

    if (in.devices.empty()) return Status::NoDataNoDevice;
    if (in.devices.size() > kHardMaxDevices) return Status::NoDataOversized;

    std::vector<std::string> device_ids;
    device_ids.reserve(in.devices.size());
    for (size_t i = 0; i < in.devices.size(); ++i) {
        const DeviceSpec & d = in.devices[i];
        if (d.id.empty()) return Status::NoDataMissingField;
        if (d.id.size() > kMaxNameBytes) return Status::NoDataOversized;
        if (!valid_device_kind(d.kind)) return Status::NoDataOutOfRange;
        if (d.capacity_bytes == 0u) return Status::NoDataMissingField;
        if (d.capacity_bytes > kHardMaxBytes) return Status::NoDataOversized;
        if (!finite_d(d.bandwidth_gbps) || !finite_d(d.latency_us) ||
            !finite_d(d.cost_per_gb)) {
            return Status::NoDataNonFinite;
        }
        if (d.bandwidth_gbps <= 0.0 || d.latency_us < 0.0 || d.cost_per_gb < 0.0) {
            return Status::NoDataOutOfRange;
        }
        // weight pool = capacity - headroom - scratch - KV reserve must be > 0.
        if (d.headroom_bytes >= d.capacity_bytes) return Status::NoDataOutOfRange;
        const uint64_t after_headroom = d.capacity_bytes - d.headroom_bytes;
        if (d.scratch_bytes >= after_headroom) return Status::NoDataOutOfRange;
        const uint64_t after_scratch = after_headroom - d.scratch_bytes;
        if (d.kv_reserve_bytes >= after_scratch) return Status::NoDataOutOfRange;
        for (const std::string & id : device_ids) {
            if (id == d.id) return Status::NoDataDuplicateId;
        }
        device_ids.push_back(d.id);

        NormDevice nd;
        nd.spec = &d;
        nd.index = static_cast<uint32_t>(i);
        nd.capacity.weight_capacity = after_scratch - d.kv_reserve_bytes;
        nd.capacity.kv_capacity = d.kv_reserve_bytes;
        ni.devices.push_back(nd);
    }

    if (in.layers.empty()) return Status::NoDataEmptyModel;
    if (in.layers.size() > kHardMaxLayers) return Status::NoDataOversized;

    std::vector<uint32_t> seen_indices;
    seen_indices.reserve(in.layers.size());
    ni.layers.reserve(in.layers.size());
    for (const LayerSpec & l : in.layers) {
        if (l.name.empty()) return Status::NoDataMissingField;
        if (l.name.size() > kMaxNameBytes) return Status::NoDataOversized;
        if (l.group.size() > kMaxNameBytes) return Status::NoDataOversized;
        if (!valid_layer_kind(l.kind)) return Status::NoDataOutOfRange;
        if (!valid_dtype(l.dtype)) return Status::NoDataOutOfRange;
        if (l.pinned_device < -1 ||
            l.pinned_device >= static_cast<int32_t>(in.devices.size())) {
            return Status::NoDataOutOfRange;
        }
        for (uint32_t idx : seen_indices) {
            if (idx == l.layer_index) return Status::NoDataDuplicateId;
        }
        seen_indices.push_back(l.layer_index);

        NormLayer nl;
        nl.spec = &l;
        nl.index = l.layer_index;
        nl.kind = l.kind;

        const uint64_t derived_weight = packed_bytes(l.elements, l.dtype);
        if (derived_weight > kHardMaxBytes) return Status::NoDataOversized;
        if (l.weight_bytes > 0u && l.weight_bytes < derived_weight) {
            return Status::NoDataOutOfRange;
        }
        nl.weight = l.weight_bytes > 0u ? l.weight_bytes : derived_weight;

        const uint64_t derived_kv = packed_bytes(l.kv_elements, l.dtype);
        if (derived_kv > kHardMaxBytes) return Status::NoDataOversized;
        if (l.kv_bytes > 0u && l.kv_bytes < derived_kv) {
            return Status::NoDataOutOfRange;
        }
        nl.kv = l.kv_bytes > 0u ? l.kv_bytes : derived_kv;
        if (nl.kv > 0u && l.kind != LayerKind::Attention) {
            return Status::NoDataOutOfRange;
        }

        const uint64_t derived_expert = packed_bytes(l.expert_elements, l.dtype);
        if (derived_expert > kHardMaxBytes) return Status::NoDataOversized;
        if (l.expert_bytes > 0u && l.expert_bytes < derived_expert) {
            return Status::NoDataOutOfRange;
        }
        nl.expert_bytes =
            l.expert_bytes > 0u ? l.expert_bytes : derived_expert;
        nl.expert_count = l.expert_count;
        if (nl.expert_count > kHardMaxExpertsPerLayer) {
            return Status::NoDataOversized;
        }
        if (nl.expert_count > 0u) {
            if (l.kind != LayerKind::Moe) return Status::NoDataOutOfRange;
            if (nl.expert_bytes == 0u) return Status::NoDataMissingField;
            if (!mul_bounded(nl.expert_count, nl.expert_bytes,
                             nl.experts_total)) {
                return Status::NoDataOversized;
            }
        } else if (nl.expert_bytes > 0u) {
            return Status::NoDataOutOfRange;
        }
        if (l.kind == LayerKind::Moe && nl.expert_count == 0u) {
            return Status::NoDataMissingField;
        }

        nl.total = nl.weight;
        if (!add_bounded(nl.total, nl.experts_total)) {
            return Status::NoDataOversized;
        }
        if (!add_bounded(nl.total, nl.kv)) return Status::NoDataOversized;
        if (nl.weight == 0u && nl.experts_total == 0u) {
            return Status::NoDataMissingField;
        }

        ni.total_weight_bytes =
            sat_add(ni.total_weight_bytes,
                    sat_add(nl.weight, nl.experts_total));
        ni.total_kv_bytes = sat_add(ni.total_kv_bytes, nl.kv);
        ni.total_model_bytes = sat_add(ni.total_model_bytes, nl.total);
        ni.layers.push_back(nl);
    }

    for (const NormDevice & d : ni.devices) {
        const uint64_t cap = sat_add(d.capacity.weight_capacity,
                                     d.capacity.kv_capacity);
        ni.total_capacity_bytes = sat_add(ni.total_capacity_bytes, cap);
        if (d.spec->kind == DeviceKind::Gpu) {
            ni.gpu_capacity_bytes = sat_add(ni.gpu_capacity_bytes, cap);
        } else {
            ni.cpu_capacity_bytes = sat_add(ni.cpu_capacity_bytes, cap);
        }
    }
    if (ni.total_model_bytes > ni.total_capacity_bytes) {
        return Status::NoDataInsufficientCapacity;
    }

    std::stable_sort(ni.layers.begin(), ni.layers.end(),
                     [](const NormLayer & a, const NormLayer & b) {
                         return a.index < b.index;
                     });
    return Status::Ok;
}

// ---------------------------------------------------------------------------
// Units (atomic placement groups)
// ---------------------------------------------------------------------------

struct Unit {
    std::vector<size_t> positions; // indices into NormInput::layers
    uint64_t weight = 0;           // non-expert + experts
    uint64_t non_expert = 0;
    uint64_t experts = 0;
    uint64_t kv = 0;
    uint32_t expert_count = 0; // total experts across member MoE layers
    bool single_moe = false;
    bool has_embedding = false;
    bool has_output = false;
    std::string label;
};

std::string group_key_for(const NormLayer & l, const Constraints & c) {
    if (!l.spec->group.empty()) return "g:" + l.spec->group;
    if (c.final_pass_shared_with_output &&
        (l.kind == LayerKind::Output || l.spec->shared_across_final_pass)) {
        return "@final";
    }
    return "l:" + std::to_string(l.index);
}

Status build_units(const NormInput & ni, const Constraints & cons,
                   std::vector<Unit> & units) {
    const size_t n = ni.layers.size();
    std::vector<std::string> keys(n);
    for (size_t i = 0; i < n; ++i) {
        keys[i] = group_key_for(ni.layers[i], cons);
    }
    std::map<std::string, size_t> last_seen;
    for (size_t i = 0; i < n; ++i) {
        const auto it = last_seen.find(keys[i]);
        if (it != last_seen.end() && it->second + 1u != i) {
            // Group members are not consecutive: co-location plus layer
            // contiguity cannot both hold.
            return Status::RedConstraintConflict;
        }
        last_seen[keys[i]] = i;
    }
    size_t i = 0;
    while (i < n) {
        size_t j = i;
        while (j + 1u < n && keys[j + 1u] == keys[i]) ++j;
        Unit u;
        for (size_t k = i; k <= j; ++k) {
            const NormLayer & l = ni.layers[k];
            u.positions.push_back(k);
            u.weight = sat_add(u.weight, sat_add(l.weight, l.experts_total));
            u.non_expert = sat_add(u.non_expert, l.weight);
            u.experts = sat_add(u.experts, l.experts_total);
            u.kv = sat_add(u.kv, l.kv);
            u.expert_count += l.expert_count;
            if (l.kind == LayerKind::Embedding) u.has_embedding = true;
            if (l.kind == LayerKind::Output) u.has_output = true;
        }
        u.single_moe =
            u.positions.size() == 1u &&
            ni.layers[u.positions[0]].kind == LayerKind::Moe;
        u.label = keys[i];
        units.push_back(std::move(u));
        i = j + 1u;
    }
    return Status::Ok;
}

Status resolve_unit_forced(const NormInput & ni, const Unit & u,
                           const Constraints & c, int32_t & out_device,
                           int32_t & out_kind) {
    out_device = -1;
    out_kind = -1;
    int32_t pin = -1;
    for (size_t pos : u.positions) {
        const int32_t p = ni.layers[pos].spec->pinned_device;
        if (p < 0) continue;
        if (pin >= 0 && pin != p) return Status::RedConstraintConflict;
        pin = p;
    }
    int32_t pref_kind = -1;
    auto apply_pref = [&](DevicePreference pref) {
        if (pref == DevicePreference::Auto) return true;
        const int32_t k = (pref == DevicePreference::ForceGpu) ? 0 : 1;
        if (pref_kind >= 0 && pref_kind != k) return false;
        pref_kind = k;
        return true;
    };
    if (u.has_embedding && !apply_pref(c.embedding_device)) {
        return Status::RedConstraintConflict;
    }
    if (u.has_output && !apply_pref(c.output_device)) {
        return Status::RedConstraintConflict;
    }
    if (pin >= 0) {
        if (pref_kind >= 0 && static_cast<int32_t>(ni.devices[static_cast<size_t>(pin)].spec->kind) != pref_kind) {
            return Status::RedConstraintConflict;
        }
        out_device = pin;
        return Status::Ok;
    }
    if (pref_kind >= 0) {
        bool any = false;
        for (const NormDevice & d : ni.devices) {
            if (static_cast<int32_t>(d.spec->kind) == pref_kind) {
                any = true;
                break;
            }
        }
        if (!any) return Status::RedConstraintConflict;
        out_kind = pref_kind;
    }
    return Status::Ok;
}

// ---------------------------------------------------------------------------
// Placement state
// ---------------------------------------------------------------------------

struct PlannerState {
    const NormInput * ni = nullptr;
    const Constraints * cons = nullptr;
    std::vector<DevicePools> pools;
    std::vector<uint32_t> layers_on_device;
    // Layer-contiguity run state per device: 0 = unused, 1 = active, 2 = closed.
    std::vector<uint8_t> dev_state;
    std::vector<uint32_t> order;    // device indices, GPU first
    std::vector<ShardAssignment> assignments;
    std::vector<StreamSegment> streaming;
};

void init_state(const NormInput & ni, const Constraints & cons,
                PlannerState & st) {
    st.ni = &ni;
    st.cons = &cons;
    const size_t n = ni.devices.size();
    st.pools.resize(n);
    st.layers_on_device.assign(n, 0u);
    st.dev_state.assign(n, 0u);
    for (size_t i = 0; i < n; ++i) {
        st.pools[i].weight_capacity = ni.devices[i].capacity.weight_capacity;
        st.pools[i].kv_capacity = ni.devices[i].capacity.kv_capacity;
        st.order.push_back(static_cast<uint32_t>(i));
    }
    std::stable_sort(st.order.begin(), st.order.end(),
                     [&ni](uint32_t a, uint32_t b) {
                         const DeviceSpec & da = *ni.devices[a].spec;
                         const DeviceSpec & db = *ni.devices[b].spec;
                         const int ra = da.kind == DeviceKind::Gpu ? 0 : 1;
                         const int rb = db.kind == DeviceKind::Gpu ? 0 : 1;
                         if (ra != rb) return ra < rb;
                         if (da.tier_priority != db.tier_priority) {
                             return da.tier_priority < db.tier_priority;
                         }
                         return da.id < db.id;
                     });
}

// Mark `d` as used. A device owns at most one contiguous run of layers: using a
// device closes every other active device, and a closed device can never be
// used again (reopening it would make its layer set non-contiguous).
void mark_used(PlannerState & st, uint32_t d) {
    if (st.cons->require_layer_contiguity) {
        for (size_t i = 0; i < st.dev_state.size(); ++i) {
            if (i != d && st.dev_state[i] == 1u) st.dev_state[i] = 2u;
        }
        st.dev_state[d] = 1u;
    }
}

bool can_use(const PlannerState & st, uint32_t d) {
    return !st.cons->require_layer_contiguity || st.dev_state[d] != 2u;
}

std::vector<uint32_t> build_candidates(const PlannerState & st,
                                      int32_t forced_device,
                                      int32_t forced_kind) {
    std::vector<uint32_t> out;
    auto kind_ok = [&st, forced_kind](uint32_t d) {
        return forced_kind < 0 ||
               static_cast<int32_t>(st.ni->devices[d].spec->kind) ==
                   forced_kind;
    };
    if (forced_device >= 0) {
        const uint32_t d = static_cast<uint32_t>(forced_device);
        if (!can_use(st, d)) return out;
        out.push_back(d);
        return out;
    }
    for (uint32_t d : st.order) {
        if (!can_use(st, d)) continue;
        if (!kind_ok(d)) continue;
        out.push_back(d);
    }
    return out;
}

bool fits_whole(const PlannerState & st, const Unit & u, uint32_t d) {
    const DeviceSpec & dev = *st.ni->devices[d].spec;
    if (st.cons->max_layers_per_device > 0u &&
        st.layers_on_device[d] + u.positions.size() >
            st.cons->max_layers_per_device) {
        return false;
    }
    if (st.cons->max_experts_per_device > 0u) {
        for (size_t pos : u.positions) {
            if (st.ni->layers[pos].expert_count >
                st.cons->max_experts_per_device) {
                return false;
            }
        }
    }
    return pool_can_charge(st.pools[d], u.weight, u.kv, 0u,
                           dev.scratch_bytes);
}

void commit_whole(PlannerState & st, const Unit & u, uint32_t device,
                  PlacementAction action, uint32_t storage) {
    const DeviceSpec & es = *st.ni->devices[device].spec;
    const DeviceSpec & ss = *st.ni->devices[storage].spec;
    for (size_t pos : u.positions) {
        const NormLayer & l = st.ni->layers[pos];
        ShardAssignment a;
        a.layer_index = l.index;
        a.layer_name = l.spec->name;
        a.kind = l.kind;
        a.device_index = device;
        a.device_id = es.id;
        a.storage_device_index = storage;
        a.storage_device_id = ss.id;
        a.action = action;
        a.expert_begin = 0u;
        a.expert_end = l.expert_count;
        a.weight_bytes = l.weight + l.experts_total;
        a.kv_bytes = l.kv;
        st.assignments.push_back(std::move(a));

        if (action != PlacementAction::Resident) {
            const double link = std::min(ss.bandwidth_gbps, es.bandwidth_gbps);
            const double transfer_us =
                link > 0.0 ? static_cast<double>(l.weight + l.experts_total) /
                                 (link * 1000.0)
                           : 0.0;
            StreamSegment seg;
            seg.order = static_cast<uint32_t>(st.streaming.size());
            seg.layer_index = l.index;
            seg.storage_device_index = storage;
            seg.execution_device_index = device;
            seg.action = action;
            seg.bytes = l.weight + l.experts_total;
            seg.transfer_us = transfer_us;
            seg.prefetch = !st.streaming.empty();
            st.streaming.push_back(seg);
        }
    }
    if (action == PlacementAction::Resident) {
        pool_charge(st.pools[device], u.weight, u.kv, 0u);
    } else {
        pool_charge(st.pools[storage], u.weight, 0u, 0u);
        pool_charge(st.pools[device], 0u, u.kv, u.weight);
    }
    st.layers_on_device[device] += static_cast<uint32_t>(u.positions.size());
}

struct MoEShard {
    uint32_t device = 0;
    uint32_t begin = 0;
    uint32_t end = 0;
    uint64_t weight = 0;
};

bool plan_moe_split(const PlannerState & st, const Unit & u,
                    const std::vector<uint32_t> & cands,
                    std::vector<MoEShard> & out) {
    const NormLayer & l = st.ni->layers[u.positions[0]];
    // Find the first candidate able to hold the non-expert part + >= 1 expert.
    size_t start = cands.size();
    for (size_t i = 0; i < cands.size(); ++i) {
        const uint32_t d = cands[i];
        if (st.cons->max_layers_per_device > 0u &&
            st.layers_on_device[d] + 1u > st.cons->max_layers_per_device) {
            continue;
        }
        const DevicePools & p = st.pools[d];
        const uint64_t free_w = p.weight_capacity - p.weight_used;
        if (free_w < u.non_expert) continue;
        if (free_w - u.non_expert < l.expert_bytes) continue;
        start = i;
        break;
    }
    if (start == cands.size()) return false;

    uint32_t remaining = l.expert_count;
    uint32_t next = 0;
    bool non_expert_placed = false;
    for (size_t i = start; i < cands.size() && remaining > 0u; ++i) {
        const uint32_t d = cands[i];
        if (st.cons->max_layers_per_device > 0u &&
            st.layers_on_device[d] + 1u > st.cons->max_layers_per_device) {
            continue;
        }
        const DevicePools & p = st.pools[d];
        uint64_t free_w = p.weight_capacity - p.weight_used;
        if (!non_expert_placed) {
            if (free_w < u.non_expert) continue;
            free_w -= u.non_expert;
        }
        uint64_t cap = free_w / l.expert_bytes;
        if (st.cons->max_experts_per_device > 0u) {
            cap = std::min<uint64_t>(cap, st.cons->max_experts_per_device);
        }
        cap = std::min<uint64_t>(cap, remaining);
        if (cap == 0u) continue;
        MoEShard s;
        s.device = d;
        s.begin = next;
        s.end = next + static_cast<uint32_t>(cap);
        s.weight = (non_expert_placed ? 0u : u.non_expert) +
                   cap * l.expert_bytes;
        out.push_back(s);
        next += static_cast<uint32_t>(cap);
        remaining -= static_cast<uint32_t>(cap);
        non_expert_placed = true;
    }
    if (remaining != 0u || out.empty()) {
        out.clear();
        return false;
    }
    return true;
}

void commit_split(PlannerState & st, const Unit & u,
                  const std::vector<MoEShard> & shards) {
    const NormLayer & l = st.ni->layers[u.positions[0]];
    for (const MoEShard & s : shards) {
        const DeviceSpec & ds = *st.ni->devices[s.device].spec;
        ShardAssignment a;
        a.layer_index = l.index;
        a.layer_name = l.spec->name;
        a.kind = l.kind;
        a.device_index = s.device;
        a.device_id = ds.id;
        a.storage_device_index = s.device;
        a.storage_device_id = ds.id;
        a.action = PlacementAction::Resident;
        a.expert_begin = s.begin;
        a.expert_end = s.end;
        a.weight_bytes = s.weight;
        a.kv_bytes = 0u;
        st.assignments.push_back(std::move(a));
        pool_charge(st.pools[s.device], s.weight, 0u, 0u);
        st.layers_on_device[s.device] += 1u;
    }
    for (const MoEShard & s : shards) mark_used(st, s.device);
}

bool try_stage(PlannerState & st, const Unit & u,
               const std::vector<uint32_t> & cands) {
    if (st.cons->max_experts_per_device > 0u) {
        for (size_t pos : u.positions) {
            if (st.ni->layers[pos].expert_count >
                st.cons->max_experts_per_device) {
                return false;
            }
        }
    }
    for (uint32_t exec : cands) {
        const DeviceSpec & es = *st.ni->devices[exec].spec;
        if (es.kind != DeviceKind::Gpu) continue;
        if (st.cons->max_layers_per_device > 0u &&
            st.layers_on_device[exec] + u.positions.size() >
                st.cons->max_layers_per_device) {
            continue;
        }
        if (!pool_can_charge(st.pools[exec], 0u, u.kv, u.weight,
                             es.scratch_bytes)) {
            continue;
        }
        for (uint32_t storage : st.order) {
            const DeviceSpec & ss = *st.ni->devices[storage].spec;
            if (ss.kind != DeviceKind::Cpu) continue;
            if (!pool_can_charge(st.pools[storage], u.weight, 0u, 0u,
                                 ss.scratch_bytes)) {
                continue;
            }
            const PlacementAction action = st.cons->allow_stream
                                               ? PlacementAction::Stream
                                               : PlacementAction::Spill;
            mark_used(st, exec);
            commit_whole(st, u, exec, action, storage);
            return true;
        }
    }
    return false;
}

Status place_units(PlannerState & st, const std::vector<Unit> & units) {
    for (const Unit & u : units) {
        int32_t forced_device = -1;
        int32_t forced_kind = -1;
        Status rs = resolve_unit_forced(*st.ni, u, *st.cons, forced_device,
                                        forced_kind);
        if (rs != Status::Ok) return rs;
        const std::vector<uint32_t> cands =
            build_candidates(st, forced_device, forced_kind);
        if (cands.empty()) return Status::RedConstraintConflict;

        bool placed = false;
        // When GPU execution from host storage is preferred, defer plain CPU
        // residency until staging has been attempted.
        bool has_gpu_candidate = false;
        for (uint32_t d : cands) {
            if (st.ni->devices[d].spec->kind == DeviceKind::Gpu) {
                has_gpu_candidate = true;
                break;
            }
        }
        const bool defer_cpu_resident =
            has_gpu_candidate && st.cons->prefer_gpu_execution &&
            (st.cons->allow_spill || st.cons->allow_stream);
        for (uint32_t d : cands) {
            if (defer_cpu_resident &&
                st.ni->devices[d].spec->kind == DeviceKind::Cpu) {
                continue;
            }
            if (!fits_whole(st, u, d)) continue;
            mark_used(st, d);
            commit_whole(st, u, d, PlacementAction::Resident, d);
            placed = true;
            break;
        }
        if (!placed && u.single_moe && st.cons->allow_moe_expert_split) {
            std::vector<MoEShard> shards;
            if (plan_moe_split(st, u, cands, shards)) {
                commit_split(st, u, shards);
                placed = true;
            }
        }
        if (!placed && st.cons->prefer_gpu_execution &&
            (st.cons->allow_spill || st.cons->allow_stream)) {
            placed = try_stage(st, u, cands);
        }
        if (!placed) {
            for (uint32_t d : cands) {
                if (st.ni->devices[d].spec->kind != DeviceKind::Cpu) continue;
                if (!fits_whole(st, u, d)) continue;
                mark_used(st, d);
                commit_whole(st, u, d, PlacementAction::Resident, d);
                placed = true;
                break;
            }
        }
        if (!placed) {
            const bool cap_blocked =
                u.expert_count > 0u && st.cons->max_experts_per_device > 0u;
            return (forced_device >= 0 || forced_kind >= 0 || cap_blocked)
                       ? Status::RedConstraintConflict
                       : Status::RedPlacementFailed;
        }
    }
    return Status::Ok;
}

// ---------------------------------------------------------------------------
// Metrics
// ---------------------------------------------------------------------------

double bytes_to_us(uint64_t bytes, double bandwidth_gbps) {
    if (bandwidth_gbps <= 0.0) return 0.0;
    return static_cast<double>(bytes) / (bandwidth_gbps * 1000.0);
}

void compute_metrics(Plan & p, PlannerState & st, const NormInput & ni,
                     const Constraints & cons) {
    p.device_loads.clear();
    p.device_loads.resize(ni.devices.size());
    for (size_t d = 0; d < ni.devices.size(); ++d) {
        DeviceLoad dl;
        dl.device_index = static_cast<uint32_t>(d);
        dl.device_id = ni.devices[d].spec->id;
        dl.kind = ni.devices[d].spec->kind;
        dl.weight_capacity_bytes = st.pools[d].weight_capacity;
        dl.kv_capacity_bytes = st.pools[d].kv_capacity;
        dl.weights_used_bytes = st.pools[d].weight_used;
        dl.kv_used_bytes = st.pools[d].kv_used;
        dl.staging_used_bytes = st.pools[d].staging_used;
        p.device_loads[d] = std::move(dl);
    }

    p.resident_bytes = 0u;
    p.spill_bytes = 0u;
    p.stream_bytes = 0u;
    p.initial_load_bytes = 0u;
    p.per_pass_transfer_bytes = 0u;
    p.estimated_transfer_us = 0.0;
    p.estimated_latency_us = 0.0;
    p.estimated_cost = 0.0;

    for (const ShardAssignment & a : st.assignments) {
        DeviceLoad & exec_load = p.device_loads[a.device_index];
        ++exec_load.shard_count;
        switch (a.action) {
        case PlacementAction::Resident:
            ++exec_load.resident_shards;
            p.resident_bytes = sat_add(p.resident_bytes, a.weight_bytes);
            if (exec_load.kind == DeviceKind::Gpu) {
                p.initial_load_bytes =
                    sat_add(p.initial_load_bytes, a.weight_bytes);
            }
            break;
        case PlacementAction::Spill:
            ++exec_load.spill_shards;
            p.spill_bytes = sat_add(p.spill_bytes, a.weight_bytes);
            p.per_pass_transfer_bytes =
                sat_add(p.per_pass_transfer_bytes, a.weight_bytes);
            p.device_loads[a.storage_device_index].staged_storage_bytes =
                sat_add(
                    p.device_loads[a.storage_device_index].staged_storage_bytes,
                    a.weight_bytes);
            break;
        case PlacementAction::Stream:
            ++exec_load.stream_shards;
            p.stream_bytes = sat_add(p.stream_bytes, a.weight_bytes);
            p.per_pass_transfer_bytes =
                sat_add(p.per_pass_transfer_bytes, a.weight_bytes);
            p.device_loads[a.storage_device_index].staged_storage_bytes =
                sat_add(
                    p.device_loads[a.storage_device_index].staged_storage_bytes,
                    a.weight_bytes);
            break;
        }

        const DeviceSpec & es = *ni.devices[a.device_index].spec;
        const double compute_us =
            bytes_to_us(a.weight_bytes, es.bandwidth_gbps) *
            (es.kind == DeviceKind::Gpu ? cons.gpu_compute_factor
                                       : cons.cpu_compute_factor);
        if (a.action == PlacementAction::Resident) {
            p.estimated_latency_us += compute_us + es.latency_us;
            if (es.kind == DeviceKind::Gpu) {
                p.estimated_cost +=
                    static_cast<double>(a.weight_bytes) / 1.0e9 *
                    es.cost_per_gb;
            }
        } else {
            const DeviceSpec & ss = *ni.devices[a.storage_device_index].spec;
            const double link = std::min(ss.bandwidth_gbps, es.bandwidth_gbps);
            const double transfer_us = bytes_to_us(a.weight_bytes, link);
            p.estimated_transfer_us += transfer_us;
            p.estimated_latency_us +=
                (a.action == PlacementAction::Spill
                     ? transfer_us + compute_us
                     : std::max(transfer_us, compute_us)) +
                es.latency_us;
            p.estimated_cost += static_cast<double>(a.weight_bytes) / 1.0e9 *
                                es.cost_per_gb;
        }
    }

    p.shard_count = static_cast<uint32_t>(st.assignments.size());
    p.has_spill = p.spill_bytes > 0u;
    p.has_stream = p.stream_bytes > 0u;
    p.streaming = st.streaming;
    p.assignments = st.assignments;

    p.devices_used = 0u;
    p.gpu_devices_used = 0u;
    p.estimated_vram_bytes = 0u;
    p.estimated_ram_bytes = 0u;
    uint64_t gpu_weight_used = 0u;
    uint64_t gpu_weight_capacity = 0u;
    for (DeviceLoad & dl : p.device_loads) {
        if (dl.shard_count > 0u) {
            ++p.devices_used;
            if (dl.kind == DeviceKind::Gpu) ++p.gpu_devices_used;
        }
        if (dl.weight_capacity_bytes > 0u) {
            dl.utilization = static_cast<double>(dl.weights_used_bytes) /
                             static_cast<double>(dl.weight_capacity_bytes);
        }
        const uint64_t used_with_kv = sat_add(dl.weights_used_bytes,
                                              dl.kv_used_bytes);
        if (dl.kind == DeviceKind::Gpu) {
            p.estimated_vram_bytes = sat_add(
                p.estimated_vram_bytes, sat_add(used_with_kv,
                                                dl.staging_used_bytes));
            gpu_weight_used = sat_add(gpu_weight_used, dl.weights_used_bytes);
            gpu_weight_capacity =
                sat_add(gpu_weight_capacity, dl.weight_capacity_bytes);
        } else {
            p.estimated_ram_bytes =
                sat_add(p.estimated_ram_bytes, used_with_kv);
        }
    }
    p.gpu_weight_utilization =
        gpu_weight_capacity > 0u
            ? static_cast<double>(gpu_weight_used) /
                  static_cast<double>(gpu_weight_capacity)
            : 0.0;

    const uint64_t total_transfer =
        sat_add(p.initial_load_bytes, p.per_pass_transfer_bytes);
    if (cons.max_transfer_bytes > 0u &&
        total_transfer > cons.max_transfer_bytes) {
        p.transfer_budget_limited = true;
        p.status = Status::RedTransferBudgetExceeded;
    }
}

// Verify each layer is fully covered by its shards (expert ranges partition the
// expert space; non-MoE layers appear exactly once).
bool assignments_cover_layers(const Plan & p, const NormInput & ni,
                              std::string * error) {
    std::vector<int32_t> whole_seen(ni.layers.size(), 0);
    std::vector<int64_t> experts_seen(ni.layers.size(), 0);
    for (const ShardAssignment & a : p.assignments) {
        size_t pos = ni.layers.size();
        for (size_t i = 0; i < ni.layers.size(); ++i) {
            if (ni.layers[i].index == a.layer_index) {
                pos = i;
                break;
            }
        }
        if (pos == ni.layers.size()) {
            if (error) *error = "assignment-unknown-layer";
            return false;
        }
        const NormLayer & l = ni.layers[pos];
        if (l.expert_count == 0u) {
            ++whole_seen[pos];
        } else {
            if (a.expert_end <= a.expert_begin) {
                if (error) *error = "expert-range-empty";
                return false;
            }
            experts_seen[pos] +=
                static_cast<int64_t>(a.expert_end - a.expert_begin);
        }
    }
    for (size_t i = 0; i < ni.layers.size(); ++i) {
        if (ni.layers[i].expert_count == 0u) {
            if (whole_seen[i] != 1) {
                if (error) *error = "layer-not-assigned-once";
                return false;
            }
        } else if (experts_seen[i] !=
                   static_cast<int64_t>(ni.layers[i].expert_count)) {
            if (error) *error = "experts-not-covered";
            return false;
        }
    }
    return true;
}

// ---------------------------------------------------------------------------
// Receipt finalization / JSON
// ---------------------------------------------------------------------------

void finalize_plan(Plan & p) {
    p.reason = status_token(p.status);
    p.feasible = status_is_ok(p.status);
    p.plan_sha256 = compute_plan_sha256(p);
}

std::string canonical_input_json(const Input & input,
                                 std::string_view control) {
    const Constraints & c = input.config.constraints;
    std::string s;
    s += "{\"schema\":\"cyber_llama.model_shard_plan.input.v1\",\"control\":";
    append_json_string(s, control);
    s += ",\"config\":{\"seed\":";
    append_json_u64(s, input.config.seed);
    s += ",\"constraints\":{\"keep_attention_with_kv\":";
    append_json_bool(s, c.keep_attention_with_kv);
    s += ",\"embedding_device\":";
    append_json_string(s, device_preference_name(c.embedding_device));
    s += ",\"output_device\":";
    append_json_string(s, device_preference_name(c.output_device));
    s += ",\"final_pass_shared_with_output\":";
    append_json_bool(s, c.final_pass_shared_with_output);
    s += ",\"allow_moe_expert_split\":";
    append_json_bool(s, c.allow_moe_expert_split);
    s += ",\"max_experts_per_device\":";
    append_json_u64(s, c.max_experts_per_device);
    s += ",\"max_layers_per_device\":";
    append_json_u64(s, c.max_layers_per_device);
    s += ",\"require_layer_contiguity\":";
    append_json_bool(s, c.require_layer_contiguity);
    s += ",\"allow_spill\":";
    append_json_bool(s, c.allow_spill);
    s += ",\"allow_stream\":";
    append_json_bool(s, c.allow_stream);
    s += ",\"prefer_gpu_execution\":";
    append_json_bool(s, c.prefer_gpu_execution);
    s += ",\"max_transfer_bytes\":";
    append_json_u64(s, c.max_transfer_bytes);
    s += ",\"cpu_compute_factor\":";
    append_json_double(s, c.cpu_compute_factor);
    s += ",\"gpu_compute_factor\":";
    append_json_double(s, c.gpu_compute_factor);
    s += "}},\"devices\":[";
    for (size_t i = 0; i < input.devices.size(); ++i) {
        const DeviceSpec & d = input.devices[i];
        if (i > 0u) s.push_back(',');
        s += "{\"id\":";
        append_json_string(s, d.id);
        s += ",\"kind\":";
        append_json_string(s, device_kind_name(d.kind));
        s += ",\"capacity_bytes\":";
        append_json_u64(s, d.capacity_bytes);
        s += ",\"headroom_bytes\":";
        append_json_u64(s, d.headroom_bytes);
        s += ",\"kv_reserve_bytes\":";
        append_json_u64(s, d.kv_reserve_bytes);
        s += ",\"scratch_bytes\":";
        append_json_u64(s, d.scratch_bytes);
        s += ",\"bandwidth_gbps\":";
        append_json_double(s, d.bandwidth_gbps);
        s += ",\"latency_us\":";
        append_json_double(s, d.latency_us);
        s += ",\"cost_per_gb\":";
        append_json_double(s, d.cost_per_gb);
        s += ",\"tier_priority\":";
        append_json_u64(s, d.tier_priority);
        s.push_back('}');
    }
    s += "],\"layers\":[";
    for (size_t i = 0; i < input.layers.size(); ++i) {
        const LayerSpec & l = input.layers[i];
        if (i > 0u) s.push_back(',');
        s += "{\"name\":";
        append_json_string(s, l.name);
        s += ",\"layer_index\":";
        append_json_u64(s, l.layer_index);
        s += ",\"kind\":";
        append_json_string(s, layer_kind_name(l.kind));
        s += ",\"dtype\":";
        append_json_string(s, dtype_name(l.dtype));
        s += ",\"elements\":";
        append_json_u64(s, l.elements);
        s += ",\"weight_bytes\":";
        append_json_u64(s, l.weight_bytes);
        s += ",\"kv_elements\":";
        append_json_u64(s, l.kv_elements);
        s += ",\"kv_bytes\":";
        append_json_u64(s, l.kv_bytes);
        s += ",\"expert_count\":";
        append_json_u64(s, l.expert_count);
        s += ",\"expert_elements\":";
        append_json_u64(s, l.expert_elements);
        s += ",\"expert_bytes\":";
        append_json_u64(s, l.expert_bytes);
        s += ",\"group\":";
        append_json_string(s, l.group);
        s += ",\"pinned_device\":";
        s += std::to_string(l.pinned_device);
        s += ",\"shared_across_final_pass\":";
        append_json_bool(s, l.shared_across_final_pass);
        s.push_back('}');
    }
    s += "]}";
    return s;
}

} // namespace

// ---------------------------------------------------------------------------
// Public labels
// ---------------------------------------------------------------------------

const char * execution_class() noexcept { return "classical-cpu-deterministic"; }

const char * scope_note() noexcept {
    return "synthetic clean-room prototype: classical CPU scalar placement "
           "planning with caller-hint latency/cost estimates; no quantum "
           "speedup and no live-model performance claim";
}

const char * status_name(Status status) noexcept {
    switch (status) {
    case Status::Ok: return "ok";
    case Status::RedConstraintConflict: return "red_constraint_conflict";
    case Status::RedTransferBudgetExceeded:
        return "red_transfer_budget_exceeded";
    case Status::RedPlacementFailed: return "red_placement_failed";
    case Status::NoDataEmptyModel: return "nodata_empty_model";
    case Status::NoDataNoDevice: return "nodata_no_device";
    case Status::NoDataInvalidConfig: return "nodata_invalid_config";
    case Status::NoDataMissingField: return "nodata_missing_field";
    case Status::NoDataNonFinite: return "nodata_non_finite";
    case Status::NoDataOutOfRange: return "nodata_out_of_range";
    case Status::NoDataOversized: return "nodata_oversized";
    case Status::NoDataDuplicateId: return "nodata_duplicate_id";
    case Status::NoDataInsufficientCapacity:
        return "nodata_insufficient_capacity";
    }
    return "unknown";
}

const char * status_token(Status status) noexcept {
    switch (status) {
    case Status::Ok: return "OK";
    case Status::RedConstraintConflict: return "RED:constraint-conflict";
    case Status::RedTransferBudgetExceeded:
        return "RED:transfer-budget-exceeded";
    case Status::RedPlacementFailed: return "RED:placement-failed";
    case Status::NoDataEmptyModel: return "NODATA:empty-model";
    case Status::NoDataNoDevice: return "NODATA:no-device";
    case Status::NoDataInvalidConfig: return "NODATA:invalid-config";
    case Status::NoDataMissingField: return "NODATA:missing-field";
    case Status::NoDataNonFinite: return "NODATA:non-finite";
    case Status::NoDataOutOfRange: return "NODATA:out-of-range";
    case Status::NoDataOversized: return "NODATA:oversized";
    case Status::NoDataDuplicateId: return "NODATA:duplicate-id";
    case Status::NoDataInsufficientCapacity:
        return "NODATA:insufficient-capacity";
    }
    return "NODATA:unknown";
}

bool status_is_ok(Status status) noexcept { return status == Status::Ok; }
bool status_is_red(Status status) noexcept {
    return static_cast<int32_t>(status) > 0;
}
bool status_is_nodata(Status status) noexcept {
    return static_cast<int32_t>(status) < 0;
}

const char * device_kind_name(DeviceKind kind) noexcept {
    switch (kind) {
    case DeviceKind::Gpu: return "gpu";
    case DeviceKind::Cpu: return "cpu";
    }
    return "unknown";
}

const char * layer_kind_name(LayerKind kind) noexcept {
    switch (kind) {
    case LayerKind::Embedding: return "embedding";
    case LayerKind::Attention: return "attention";
    case LayerKind::Ssm: return "ssm";
    case LayerKind::Moe: return "moe";
    case LayerKind::Dense: return "dense";
    case LayerKind::Norm: return "norm";
    case LayerKind::Output: return "output";
    }
    return "unknown";
}

const char * dtype_name(DType dtype) noexcept {
    switch (dtype) {
    case DType::F32: return "f32";
    case DType::F16: return "f16";
    case DType::Bf16: return "bf16";
    case DType::Q8: return "q8";
    case DType::Q4: return "q4";
    case DType::Q2: return "q2";
    }
    return "unknown";
}

uint32_t dtype_bits(DType dtype) noexcept {
    switch (dtype) {
    case DType::F32: return 32u;
    case DType::F16: return 16u;
    case DType::Bf16: return 16u;
    case DType::Q8: return 8u;
    case DType::Q4: return 4u;
    case DType::Q2: return 2u;
    }
    return 0u;
}

uint64_t packed_bytes(uint64_t elements, DType dtype) noexcept {
    const uint32_t bits = dtype_bits(dtype);
    if (elements == 0u || bits == 0u) return 0u;
    const uint64_t whole = elements / 8u;
    const uint64_t rem = elements % 8u;
    if (whole > kHardMaxBytes / bits) return kHardMaxBytes + 1u;
    uint64_t out = whole * bits;
    const uint64_t tail = (rem * bits + 7u) / 8u;
    if (out > kHardMaxBytes - tail) return kHardMaxBytes + 1u;
    out += tail;
    return out;
}

const char * device_preference_name(DevicePreference pref) noexcept {
    switch (pref) {
    case DevicePreference::Auto: return "auto";
    case DevicePreference::ForceCpu: return "force-cpu";
    case DevicePreference::ForceGpu: return "force-gpu";
    }
    return "unknown";
}

const char * placement_action_name(PlacementAction action) noexcept {
    switch (action) {
    case PlacementAction::Resident: return "resident";
    case PlacementAction::Spill: return "spill";
    case PlacementAction::Stream: return "stream";
    }
    return "unknown";
}

// ---------------------------------------------------------------------------
// Hashing / verification
// ---------------------------------------------------------------------------

std::string sha256_hex(std::string_view data) {
    Sha256 h;
    h.update(reinterpret_cast<const uint8_t *>(data.data()), data.size());
    return h.hex_digest();
}

std::string compute_input_sha256(const Input & input,
                                 std::string_view control) {
    return sha256_hex(canonical_input_json(input, control));
}

std::string canonical_plan_json(const Plan & p) {
    std::string s;
    s += "{\"schema\":\"cyber_llama.model_shard_plan.plan.v1\",\"synthetic\":";
    append_json_bool(s, p.synthetic);
    s += ",\"execution_class\":";
    append_json_string(s, p.execution_class);
    s += ",\"control\":";
    append_json_string(s, p.control);
    s += ",\"status\":";
    append_json_string(s, status_token(p.status));
    s += ",\"reason\":";
    append_json_string(s, p.reason);
    s += ",\"feasible\":";
    append_json_bool(s, p.feasible);
    s += ",\"counts\":{\"devices\":";
    append_json_u64(s, p.device_count);
    s += ",\"layers\":";
    append_json_u64(s, p.layer_count);
    s += ",\"units\":";
    append_json_u64(s, p.unit_count);
    s += ",\"shards\":";
    append_json_u64(s, p.shard_count);
    s += ",\"devices_used\":";
    append_json_u64(s, p.devices_used);
    s += ",\"gpu_devices_used\":";
    append_json_u64(s, p.gpu_devices_used);
    s += "},\"capacity\":{\"total_weight_bytes\":";
    append_json_u64(s, p.total_weight_bytes);
    s += ",\"total_kv_bytes\":";
    append_json_u64(s, p.total_kv_bytes);
    s += ",\"total_model_bytes\":";
    append_json_u64(s, p.total_model_bytes);
    s += ",\"total_effective_capacity_bytes\":";
    append_json_u64(s, p.total_effective_capacity_bytes);
    s += ",\"gpu_capacity_bytes\":";
    append_json_u64(s, p.gpu_capacity_bytes);
    s += ",\"cpu_capacity_bytes\":";
    append_json_u64(s, p.cpu_capacity_bytes);
    s += "},\"usage\":{\"resident_bytes\":";
    append_json_u64(s, p.resident_bytes);
    s += ",\"spill_bytes\":";
    append_json_u64(s, p.spill_bytes);
    s += ",\"stream_bytes\":";
    append_json_u64(s, p.stream_bytes);
    s += ",\"initial_load_bytes\":";
    append_json_u64(s, p.initial_load_bytes);
    s += ",\"per_pass_transfer_bytes\":";
    append_json_u64(s, p.per_pass_transfer_bytes);
    s += ",\"estimated_vram_bytes\":";
    append_json_u64(s, p.estimated_vram_bytes);
    s += ",\"estimated_ram_bytes\":";
    append_json_u64(s, p.estimated_ram_bytes);
    s += ",\"gpu_weight_utilization\":";
    append_json_double(s, p.gpu_weight_utilization);
    s += "},\"estimates\":{\"transfer_us\":";
    append_json_double(s, p.estimated_transfer_us);
    s += ",\"latency_us\":";
    append_json_double(s, p.estimated_latency_us);
    s += ",\"cost\":";
    append_json_double(s, p.estimated_cost);
    s += "},\"flags\":{\"transfer_budget_limited\":";
    append_json_bool(s, p.transfer_budget_limited);
    s += ",\"has_spill\":";
    append_json_bool(s, p.has_spill);
    s += ",\"has_stream\":";
    append_json_bool(s, p.has_stream);
    s += "},\"devices\":[";
    for (size_t i = 0; i < p.device_loads.size(); ++i) {
        const DeviceLoad & d = p.device_loads[i];
        if (i > 0u) s.push_back(',');
        s += "{\"index\":";
        append_json_u64(s, d.device_index);
        s += ",\"id\":";
        append_json_string(s, d.device_id);
        s += ",\"kind\":";
        append_json_string(s, device_kind_name(d.kind));
        s += ",\"weight_capacity_bytes\":";
        append_json_u64(s, d.weight_capacity_bytes);
        s += ",\"kv_capacity_bytes\":";
        append_json_u64(s, d.kv_capacity_bytes);
        s += ",\"weights_used_bytes\":";
        append_json_u64(s, d.weights_used_bytes);
        s += ",\"kv_used_bytes\":";
        append_json_u64(s, d.kv_used_bytes);
        s += ",\"staging_used_bytes\":";
        append_json_u64(s, d.staging_used_bytes);
        s += ",\"staged_storage_bytes\":";
        append_json_u64(s, d.staged_storage_bytes);
        s += ",\"shard_count\":";
        append_json_u64(s, d.shard_count);
        s += ",\"resident_shards\":";
        append_json_u64(s, d.resident_shards);
        s += ",\"spill_shards\":";
        append_json_u64(s, d.spill_shards);
        s += ",\"stream_shards\":";
        append_json_u64(s, d.stream_shards);
        s += ",\"utilization\":";
        append_json_double(s, d.utilization);
        s.push_back('}');
    }
    s += "],\"assignments\":[";
    for (size_t i = 0; i < p.assignments.size(); ++i) {
        const ShardAssignment & a = p.assignments[i];
        if (i > 0u) s.push_back(',');
        s += "{\"layer_index\":";
        append_json_u64(s, a.layer_index);
        s += ",\"layer\":";
        append_json_string(s, a.layer_name);
        s += ",\"kind\":";
        append_json_string(s, layer_kind_name(a.kind));
        s += ",\"device_index\":";
        append_json_u64(s, a.device_index);
        s += ",\"device_id\":";
        append_json_string(s, a.device_id);
        s += ",\"storage_device_index\":";
        append_json_u64(s, a.storage_device_index);
        s += ",\"storage_device_id\":";
        append_json_string(s, a.storage_device_id);
        s += ",\"action\":";
        append_json_string(s, placement_action_name(a.action));
        s += ",\"expert_begin\":";
        append_json_u64(s, a.expert_begin);
        s += ",\"expert_end\":";
        append_json_u64(s, a.expert_end);
        s += ",\"weight_bytes\":";
        append_json_u64(s, a.weight_bytes);
        s += ",\"kv_bytes\":";
        append_json_u64(s, a.kv_bytes);
        s.push_back('}');
    }
    s += "],\"streaming\":[";
    for (size_t i = 0; i < p.streaming.size(); ++i) {
        const StreamSegment & g = p.streaming[i];
        if (i > 0u) s.push_back(',');
        s += "{\"order\":";
        append_json_u64(s, g.order);
        s += ",\"layer_index\":";
        append_json_u64(s, g.layer_index);
        s += ",\"storage_device_index\":";
        append_json_u64(s, g.storage_device_index);
        s += ",\"execution_device_index\":";
        append_json_u64(s, g.execution_device_index);
        s += ",\"action\":";
        append_json_string(s, placement_action_name(g.action));
        s += ",\"bytes\":";
        append_json_u64(s, g.bytes);
        s += ",\"transfer_us\":";
        append_json_double(s, g.transfer_us);
        s += ",\"prefetch\":";
        append_json_bool(s, g.prefetch);
        s.push_back('}');
    }
    s += "],\"input_sha256\":";
    append_json_string(s, p.input_sha256);
    s += "}";
    return s;
}

std::string compute_plan_sha256(const Plan & p) {
    return sha256_hex(canonical_plan_json(p));
}

bool verify_plan(const Plan & p, std::string * error) {
    auto fail = [error](const char * msg) {
        if (error != nullptr) *error = msg;
        return false;
    };
    if (p.schema_version != kSchemaVersion) return fail("schema-version");
    if (p.plan_sha256.size() != 64u) return fail("plan-digest-missing");
    if (compute_plan_sha256(p) != p.plan_sha256) return fail("plan-digest-tamper");
    if (p.feasible != status_is_ok(p.status)) return fail("status-feasible-mismatch");
    if (p.reason != status_token(p.status)) return fail("reason-status-mismatch");
    if (p.execution_class != execution_class()) return fail("execution-class");
    if (p.control != "planner" && p.control != "all-or-nothing-offload") {
        return fail("control-kind");
    }

    uint64_t shards = 0u;
    uint64_t vram = 0u;
    uint64_t ram = 0u;
    for (const DeviceLoad & d : p.device_loads) {
        if (d.weights_used_bytes > d.weight_capacity_bytes) {
            return fail("load-weight-overflow");
        }
        if (d.kv_capacity_bytes > 0u) {
            if (d.kv_used_bytes > d.kv_capacity_bytes) {
                return fail("load-kv-overflow");
            }
        } else if (d.kv_used_bytes >
                   d.weight_capacity_bytes - d.weights_used_bytes) {
            return fail("load-kv-overflow");
        }
        if (d.shard_count !=
            d.resident_shards + d.spill_shards + d.stream_shards) {
            return fail("load-shard-count");
        }
        const uint64_t used = sat_add(d.weights_used_bytes, d.kv_used_bytes);
        if (d.kind == DeviceKind::Gpu) {
            vram = sat_add(vram, sat_add(used, d.staging_used_bytes));
        } else {
            ram = sat_add(ram, used);
        }
        shards += d.shard_count;
    }
    if (shards != p.shard_count) return fail("shard-total");
    if (vram != p.estimated_vram_bytes) return fail("vram-total");
    if (ram != p.estimated_ram_bytes) return fail("ram-total");
    uint32_t staged_shards = 0u;
    for (const DeviceLoad & d : p.device_loads) {
        staged_shards += d.spill_shards + d.stream_shards;
    }
    if (p.streaming.size() != staged_shards) return fail("stream-segment-count");

    for (const ShardAssignment & a : p.assignments) {
        if (a.device_index >= p.device_loads.size()) {
            return fail("assignment-device");
        }
        if (a.storage_device_index >= p.device_loads.size()) {
            return fail("assignment-storage");
        }
        if (a.device_id != p.device_loads[a.device_index].device_id) {
            return fail("assignment-device-id");
        }
        if (a.storage_device_id !=
            p.device_loads[a.storage_device_index].device_id) {
            return fail("assignment-storage-id");
        }
        if (a.action == PlacementAction::Resident &&
            a.storage_device_index != a.device_index) {
            return fail("resident-storage-mismatch");
        }
        if (a.expert_end < a.expert_begin) return fail("expert-range");
        if (a.weight_bytes == 0u) return fail("empty-shard");
    }
    return true;
}

bool verify_plan(const Plan & p, const Input & input, std::string * error) {
    if (!verify_plan(p, error)) return false;
    if (p.input_sha256 != compute_input_sha256(input, p.control)) {
        if (error != nullptr) *error = "input-digest-mismatch";
        return false;
    }
    return true;
}

// ---------------------------------------------------------------------------
// Planning entry points
// ---------------------------------------------------------------------------

namespace {

void init_plan(Plan & p, const Input & in, std::string_view control) {
    p = Plan();
    p.control = std::string(control);
    p.device_count = static_cast<uint32_t>(in.devices.size());
    p.layer_count = static_cast<uint32_t>(in.layers.size());
    p.input_sha256 = compute_input_sha256(in, control);
}

void fill_totals(Plan & p, const NormInput & ni) {
    p.total_weight_bytes = ni.total_weight_bytes;
    p.total_kv_bytes = ni.total_kv_bytes;
    p.total_model_bytes = ni.total_model_bytes;
    p.total_effective_capacity_bytes = ni.total_capacity_bytes;
    p.gpu_capacity_bytes = ni.gpu_capacity_bytes;
    p.cpu_capacity_bytes = ni.cpu_capacity_bytes;
}

Status place_all_or_nothing(const NormInput & ni, const Constraints & cons,
                            PlannerState & st) {
    Unit u;
    for (size_t i = 0; i < ni.layers.size(); ++i) {
        const NormLayer & l = ni.layers[i];
        u.positions.push_back(i);
        u.weight = sat_add(u.weight, sat_add(l.weight, l.experts_total));
        u.non_expert = sat_add(u.non_expert, l.weight);
        u.experts = sat_add(u.experts, l.experts_total);
        u.kv = sat_add(u.kv, l.kv);
        u.expert_count += l.expert_count;
        if (l.kind == LayerKind::Embedding) u.has_embedding = true;
        if (l.kind == LayerKind::Output) u.has_output = true;
    }
    u.label = "all";

    int32_t pin = -1;
    for (size_t i = 0; i < ni.layers.size(); ++i) {
        const int32_t p = ni.layers[i].spec->pinned_device;
        if (p < 0) continue;
        if (pin >= 0 && pin != p) return Status::RedConstraintConflict;
        pin = p;
    }
    int32_t pref_kind = -1;
    auto apply_pref = [&](DevicePreference pref) {
        if (pref == DevicePreference::Auto) return true;
        const int32_t k = (pref == DevicePreference::ForceGpu) ? 0 : 1;
        if (pref_kind >= 0 && pref_kind != k) return false;
        pref_kind = k;
        return true;
    };
    if (u.has_embedding && !apply_pref(cons.embedding_device)) {
        return Status::RedConstraintConflict;
    }
    if (u.has_output && !apply_pref(cons.output_device)) {
        return Status::RedConstraintConflict;
    }

    std::vector<uint32_t> cands;
    if (pin >= 0) {
        if (pref_kind >= 0 &&
            static_cast<int32_t>(
                ni.devices[static_cast<size_t>(pin)].spec->kind) != pref_kind) {
            return Status::RedConstraintConflict;
        }
        cands.push_back(static_cast<uint32_t>(pin));
    } else {
        for (uint32_t d : st.order) {
            if (pref_kind >= 0 &&
                static_cast<int32_t>(ni.devices[d].spec->kind) != pref_kind) {
                continue;
            }
            cands.push_back(d);
        }
    }
    if (cands.empty()) return Status::RedConstraintConflict;
    for (uint32_t d : cands) {
        if (!fits_whole(st, u, d)) continue;
        mark_used(st, d);
        commit_whole(st, u, d, PlacementAction::Resident, d);
        return Status::Ok;
    }
    return (pin >= 0 || pref_kind >= 0) ? Status::RedConstraintConflict
                                       : Status::NoDataInsufficientCapacity;
}

} // namespace

Plan plan(const Input & input) {
    Plan p;
    init_plan(p, input, "planner");
    NormInput ni;
    Status st = normalize(input, ni);
    if (st != Status::Ok) {
        p.status = st;
        finalize_plan(p);
        return p;
    }
    fill_totals(p, ni);
    std::vector<Unit> units;
    st = build_units(ni, input.config.constraints, units);
    if (st != Status::Ok) {
        p.status = st;
        finalize_plan(p);
        return p;
    }
    p.unit_count = static_cast<uint32_t>(units.size());
    PlannerState state;
    init_state(ni, input.config.constraints, state);
    st = place_units(state, units);
    p.status = st;
    if (st == Status::Ok) {
        compute_metrics(p, state, ni, input.config.constraints);
        std::string integrity_error;
        if (p.status == Status::Ok &&
            !assignments_cover_layers(p, ni, &integrity_error)) {
            p.status = Status::RedPlacementFailed;
        }
        if (p.status == Status::Ok &&
            input.config.constraints.require_layer_contiguity) {
            for (size_t d = 0; d < ni.devices.size(); ++d) {
                std::vector<uint32_t> seen;
                for (const ShardAssignment & a : p.assignments) {
                    if (a.device_index != d) continue;
                    if (std::find(seen.begin(), seen.end(), a.layer_index) ==
                        seen.end()) {
                        seen.push_back(a.layer_index);
                    }
                }
                if (seen.size() > 1u) {
                    std::sort(seen.begin(), seen.end());
                    if (seen.back() - seen.front() + 1u != seen.size()) {
                        p.status = Status::RedPlacementFailed;
                        break;
                    }
                }
            }
        }
    }
    finalize_plan(p);
    return p;
}

Plan plan_all_or_nothing(const Input & input) {
    Plan p;
    init_plan(p, input, "all-or-nothing-offload");
    NormInput ni;
    Status st = normalize(input, ni);
    if (st != Status::Ok) {
        p.status = st;
        finalize_plan(p);
        return p;
    }
    fill_totals(p, ni);
    PlannerState state;
    init_state(ni, input.config.constraints, state);
    st = place_all_or_nothing(ni, input.config.constraints, state);
    p.status = st;
    if (st == Status::Ok) {
        compute_metrics(p, state, ni, input.config.constraints);
        std::string integrity_error;
        if (p.status == Status::Ok &&
            !assignments_cover_layers(p, ni, &integrity_error)) {
            p.status = Status::RedPlacementFailed;
        }
    }
    finalize_plan(p);
    return p;
}

Comparison compare_plans(const Plan & planner, const Plan & control) {
    Comparison c;
    c.planner_feasible = planner.feasible;
    c.control_feasible = control.feasible;
    for (const DeviceLoad & d : planner.device_loads) {
        c.planner_resident_bytes =
            sat_add(c.planner_resident_bytes, d.weights_used_bytes);
        if (d.kind == DeviceKind::Gpu) {
            c.planner_gpu_resident_bytes =
                sat_add(c.planner_gpu_resident_bytes, d.weights_used_bytes);
        }
    }
    for (const DeviceLoad & d : control.device_loads) {
        c.control_resident_bytes =
            sat_add(c.control_resident_bytes, d.weights_used_bytes);
        if (d.kind == DeviceKind::Gpu) {
            c.control_gpu_resident_bytes =
                sat_add(c.control_gpu_resident_bytes, d.weights_used_bytes);
        }
    }
    c.planner_transfer_bytes =
        sat_add(planner.initial_load_bytes, planner.per_pass_transfer_bytes);
    c.control_transfer_bytes =
        sat_add(control.initial_load_bytes, control.per_pass_transfer_bytes);
    c.planner_latency_us = planner.estimated_latency_us;
    c.control_latency_us = control.estimated_latency_us;
    c.vram_delta_bytes =
        static_cast<int64_t>(planner.estimated_vram_bytes) -
        static_cast<int64_t>(control.estimated_vram_bytes);
    if (!c.planner_feasible) {
        c.verdict = "planner-infeasible";
    } else if (!c.control_feasible) {
        c.verdict = "control-infeasible";
    } else {
        if (c.planner_latency_us > 0.0) {
            c.latency_speedup = c.control_latency_us / c.planner_latency_us;
        }
        if (c.planner_latency_us + 1.0e-9 < c.control_latency_us) {
            c.verdict = "planner-faster";
        } else if (c.control_latency_us + 1.0e-9 < c.planner_latency_us) {
            c.verdict = "planner-slower";
        } else {
            c.verdict = "tie";
        }
    }
    return c;
}

} // namespace model_shard_plan
} // namespace cyber_llama
