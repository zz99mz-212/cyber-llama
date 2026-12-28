// SPDX-License-Identifier: MIT
// Provenance-Declaration: cyber-llama fork addition (commit 128a487c7, module full_weight_loop_controller; rights MIT-llama-fork; base LICENSE MIT, NOTICE.cyber.md).
// Origin: original-invention (R408 full-weight multi-hop/loop orchestrator design).
// Clean-room: authored for cyber-llama from published algorithms, standard mathematics, public specifications and concept-level design notes; no third-party or sibling-repository code copied (NOTICE.cyber.md section 2).
// Provenance note: author declaration observed on disk; not an independent legal attestation.
// Clean-room deterministic full-weight multi-hop + loop orchestrator prototype
// (R408, Plan 48 integration). Classical CPU synthetic metadata only: no model
// weights are read, no I/O, no threads, no wall clock, no quantum claim.

#include "cyber_llama/full_weight_loop_controller.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace cyber_llama {
namespace fwlc {

namespace {

constexpr uint64_t kU64Max = std::numeric_limits<uint64_t>::max();

uint64_t sat_add(uint64_t a, uint64_t b) noexcept {
    return (a > kU64Max - b) ? kU64Max : a + b;
}

uint64_t sat_mul(uint64_t a, uint64_t b) noexcept {
    if (a == 0 || b == 0) return 0;
    return (a > kU64Max / b) ? kU64Max : a * b;
}

bool finite(double v) noexcept {
    return std::isfinite(v);
}

bool valid_mode_value(int32_t m) noexcept {
    return m >= static_cast<int32_t>(LoopMode::Banach) &&
           m <= static_cast<int32_t>(LoopMode::Accelerated);
}

bool valid_policy_value(int32_t p) noexcept {
    return p >= static_cast<int32_t>(MobilizationPolicy::OnDemand) &&
           p <= static_cast<int32_t>(MobilizationPolicy::EagerAllResident);
}

double vec_l2(const std::vector<double> & v) noexcept {
    long double acc = 0.0L;
    for (double x : v) {
        const long double d = static_cast<long double>(x);
        acc += d * d;
    }
    return static_cast<double>(std::sqrt(acc));
}

double relative_residual(const std::vector<double> & before,
                         const std::vector<double> & after) noexcept {
    if (before.size() != after.size()) return 1.0e9;
    long double acc = 0.0L;
    for (size_t i = 0; i < before.size(); ++i) {
        const long double d = static_cast<long double>(after[i]) -
                              static_cast<long double>(before[i]);
        acc += d * d;
    }
    const double diff = static_cast<double>(std::sqrt(acc));
    const double scale = std::max(1.0, vec_l2(before));
    return diff / scale;
}

// ---- SHA-256 (FIPS 180-4, self-contained) ---------------------------------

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

    static uint32_t rotr(uint32_t x, uint32_t n) noexcept {
        return (x >> n) | (x << (32u - n));
    }

    void transform(const uint8_t * p) noexcept {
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
            w[i] = (static_cast<uint32_t>(p[4 * i]) << 24) |
                   (static_cast<uint32_t>(p[4 * i + 1]) << 16) |
                   (static_cast<uint32_t>(p[4 * i + 2]) << 8) |
                   static_cast<uint32_t>(p[4 * i + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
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

    void update(const uint8_t * data, size_t len) noexcept {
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

    std::string hex() {
        const uint64_t bit_len = total_len * 8u;
        uint8_t pad = 0x80;
        update(&pad, 1);
        uint8_t zero = 0;
        while (block_len != 56u) {
            update(&zero, 1);
        }
        uint8_t len_be[8];
        for (int i = 0; i < 8; ++i) {
            len_be[i] = static_cast<uint8_t>((bit_len >> (56 - 8 * i)) & 0xffu);
        }
        update(len_be, 8);
        static const char hex_chars[] = "0123456789abcdef";
        std::string out;
        out.resize(64u);
        for (int i = 0; i < 8; ++i) {
            for (int j = 0; j < 4; ++j) {
                const uint8_t byte = static_cast<uint8_t>((h[i] >> (24 - 8 * j)) & 0xffu);
                out[static_cast<size_t>(i * 8 + j * 2)] = hex_chars[byte >> 4];
                out[static_cast<size_t>(i * 8 + j * 2 + 1)] = hex_chars[byte & 0x0fu];
            }
        }
        return out;
    }
};

std::string format_double(double v) {
    if (!std::isfinite(v)) return "null";
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.17g", v);
    return std::string(buf);
}

std::string json_escape(const std::string & s) {
    std::string out;
    out.reserve(s.size() + 8);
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
    return out;
}

void key(std::string & out, const char * k) {
    out.push_back('"');
    out += k;
    out += "\":";
}

void str_field(std::string & out, const char * k, const std::string & v,
               bool & first) {
    if (!first) out.push_back(',');
    first = false;
    key(out, k);
    out.push_back('"');
    out += json_escape(v);
    out.push_back('"');
}

template <typename T>
void int_field(std::string & out, const char * k, T v, bool & first) {
    if (!first) out.push_back(',');
    first = false;
    key(out, k);
    out += std::to_string(static_cast<long long>(v));
}

void bool_field(std::string & out, const char * k, bool v, bool & first) {
    if (!first) out.push_back(',');
    first = false;
    key(out, k);
    out += v ? "true" : "false";
}

void dbl_field(std::string & out, const char * k, double v, bool & first) {
    if (!first) out.push_back(',');
    first = false;
    key(out, k);
    out += format_double(v);
}

void vec_field(std::string & out, const char * k,
               const std::vector<double> & v, bool & first) {
    if (!first) out.push_back(',');
    first = false;
    key(out, k);
    out.push_back('[');
    for (size_t i = 0; i < v.size(); ++i) {
        if (i) out.push_back(',');
        out += format_double(v[i]);
    }
    out.push_back(']');
}

std::string canonical_layer(const LayerSpec & l) {
    std::string out = "{";
    bool first = true;
    int_field(out, "layer", l.layer, first);
    str_field(out, "shard_id", l.shard_id, first);
    int_field(out, "shard_bytes", l.shard_bytes, first);
    bool_field(out, "shard_available", l.shard_available, first);
    bool_field(out, "initially_resident", l.initially_resident, first);
    dbl_field(out, "self_weight", l.self_weight, first);
    dbl_field(out, "neighbor_weight", l.neighbor_weight, first);
    dbl_field(out, "bias", l.bias, first);
    out.push_back('}');
    return out;
}

std::string canonical_hop(const HopSpec & h) {
    std::string out = "{";
    bool first = true;
    int_field(out, "hop_index", h.hop_index, first);
    if (!first) out.push_back(',');
    first = false;
    key(out, "layers");
    out.push_back('[');
    for (size_t i = 0; i < h.layers.size(); ++i) {
        if (i) out.push_back(',');
        out += std::to_string(h.layers[i]);
    }
    out.push_back(']');
    int_field(out, "mode", static_cast<int32_t>(h.mode), first);
    int_field(out, "kv_base_bytes", h.kv_base_bytes, first);
    int_field(out, "kv_extra_bytes", h.kv_extra_bytes, first);
    int_field(out, "kv_shadow_raw_bytes_per_pass",
              h.kv_shadow_raw_bytes_per_pass, first);
    out.push_back('}');
    return out;
}

std::string canonical_config(const Config & c) {
    std::string out = "{";
    bool first = true;
    int_field(out, "policy", static_cast<int32_t>(c.policy), first);
    bool_field(out, "enable_prefetch", c.enable_prefetch, first);
    int_field(out, "prefetch_lookahead", c.prefetch_lookahead, first);
    int_field(out, "vram_budget_bytes", c.vram_budget_bytes, first);
    int_field(out, "max_layer_evals", c.max_layer_evals, first);
    dbl_field(out, "compute_us_per_eval", c.compute_us_per_eval, first);
    dbl_field(out, "transfer_bytes_per_us", c.transfer_bytes_per_us, first);
    dbl_field(out, "transfer_fixed_us", c.transfer_fixed_us, first);
    dbl_field(out, "prefetch_overlap_fraction", c.prefetch_overlap_fraction, first);
    bool_field(out, "kv_enabled", c.kv.enabled, first);
    dbl_field(out, "kv_compression_ratio", c.kv.compression_ratio, first);
    int_field(out, "kv_bits", c.kv.bits, first);
    dbl_field(out, "kv_max_ratio", c.kv.max_ratio, first);
    int_field(out, "halt_min_loop_passes", c.halt.min_loop_passes, first);
    int_field(out, "halt_max_loop_passes", c.halt.max_loop_passes, first);
    dbl_field(out, "halt_residual_threshold", c.halt.residual_threshold, first);
    bool_field(out, "halt_require_convergence", c.halt.require_convergence, first);
    bool_field(out, "halt_require_verifier", c.halt.require_verifier, first);
    dbl_field(out, "halt_verifier_threshold", c.halt.verifier_threshold, first);
    bool_field(out, "halt_allow_early_halt", c.halt.allow_early_halt, first);
    bool_field(out, "commit_final_only", c.commit_final_only, first);
    bool_field(out, "allow_intermediate_commit", c.allow_intermediate_commit, first);
    if (!first) out.push_back(',');
    first = false;
    key(out, "pass_modes");
    out.push_back('[');
    for (size_t i = 0; i < c.pass_modes.size(); ++i) {
        if (i) out.push_back(',');
        out += std::to_string(static_cast<int32_t>(c.pass_modes[i]));
    }
    out.push_back(']');
    str_field(out, "producer_id", c.producer_id, first);
    str_field(out, "verifier_id", c.verifier_id, first);
    int_field(out, "seed", c.seed, first);
    out.push_back('}');
    return out;
}

} // namespace

// -----------------------------------------------------------------------------
// Public tags / names / status tokens
// -----------------------------------------------------------------------------

const char * execution_class() noexcept {
    return "classical-cpu-deterministic-synthetic";
}

const char * scope_note() noexcept {
    return "SYNTHETIC classical CPU full-weight multi-hop/loop prototype; "
           "no real weights/IO/GPU/wall-clock; latency proxy not a measurement; "
           "no quantum claim";
}

const char * boundary_notice() noexcept {
    return "SYNTHETIC-classical-cpu-only:no-quantum:no-live-model-claim";
}

const char * status_reason(Status status) noexcept {
    switch (status) {
        case Status::Ok: return "OK";
        case Status::NoDataInvalidConfig: return "NODATA:invalid-config";
        case Status::NoDataInvalidPlan: return "NODATA:invalid-plan";
        case Status::NoDataMissingShard: return "NODATA:missing-shard";
        case Status::NoDataMissingWeights: return "NODATA:missing-weights";
        case Status::NoDataBudgetExhausted: return "NODATA:budget-exhausted";
        case Status::NoDataVerifierMissing: return "NODATA:verifier-missing";
        case Status::NoDataVerifierUnavailable: return "NODATA:verifier-unavailable";
        case Status::NoDataNotConverged: return "NODATA:not-converged";
        case Status::RedVramBudgetExceeded: return "RED:vram-budget-exceeded";
        case Status::RedKvBudgetExceeded: return "RED:kv-budget-exceeded";
        case Status::RedNonFinite: return "RED:non-finite";
        case Status::RedTamper: return "RED:tamper";
        case Status::RedUnsafeCommit: return "RED:unsafe-commit";
        case Status::RedVerifierNotIndependent: return "RED:verifier-not-independent";
        case Status::RedVerifierInvalidScore: return "RED:verifier-invalid-score";
        case Status::RedVerifierRejected: return "RED:verifier-rejected";
        case Status::RedAdapterMismatch: return "RED:adapter-mismatch";
    }
    return "RED:unknown-status";
}

bool status_ok(Status status) noexcept { return status == Status::Ok; }
bool status_nodata(Status status) noexcept {
    const int32_t v = static_cast<int32_t>(status);
    return v < 0 && v > -10;
}
bool status_red(Status status) noexcept {
    return static_cast<int32_t>(status) <= -10;
}

const char * loop_mode_name(LoopMode mode) noexcept {
    switch (mode) {
        case LoopMode::Banach: return "Banach";
        case LoopMode::Anchored: return "Anchored";
        case LoopMode::Heun: return "Heun";
        case LoopMode::Accelerated: return "Accelerated";
    }
    return "Unknown";
}

uint32_t loop_mode_evals_per_layer(LoopMode mode) noexcept {
    switch (mode) {
        case LoopMode::Banach: return 1u;
        case LoopMode::Anchored: return 1u;
        case LoopMode::Heun: return 2u;
        case LoopMode::Accelerated: return 1u;
    }
    return 1u;
}

const char * mobilization_policy_name(MobilizationPolicy policy) noexcept {
    switch (policy) {
        case MobilizationPolicy::OnDemand: return "on-demand";
        case MobilizationPolicy::EagerAllResident: return "eager-all-resident";
    }
    return "unknown";
}

const char * control_kind_name(ControlKind kind) noexcept {
    switch (kind) {
        case ControlKind::FullController: return "full-controller";
        case ControlKind::NaiveNoMobilization: return "naive-no-mobilization";
        case ControlKind::NoLoop: return "no-loop";
        case ControlKind::SingleHop: return "single-hop";
        case ControlKind::NoPrefetch: return "no-prefetch";
    }
    return "unknown";
}

// -----------------------------------------------------------------------------
// Deterministic helpers
// -----------------------------------------------------------------------------

Config default_config() {
    Config c;
    c.vram_budget_bytes = 64u * 1024u;
    c.max_layer_evals = 512u;
    c.halt.min_loop_passes = 1u;
    c.halt.max_loop_passes = 1u;
    return c;
}

void apply_synthetic_layer(const LayerSpec & layer,
                           const std::vector<double> & in,
                           std::vector<double> & out) {
    const size_t d = in.size();
    out.assign(d, 0.0);
    if (d == 0) return;
    for (size_t i = 0; i < d; ++i) {
        const double neighbor = in[(i + 1u) % d];
        const uint32_t pattern =
            (layer.layer * 7u + static_cast<uint32_t>(i) * 3u) % 5u;
        const double bias_term =
            layer.bias * (static_cast<double>(pattern) - 2.0) * 0.5;
        const double v = layer.self_weight * in[i] +
                         layer.neighbor_weight * neighbor + bias_term;
        out[i] = std::tanh(v);
    }
}

uint64_t compressed_shadow_bytes(uint64_t raw_bytes,
                                 const CompressedKvConfig & kv) noexcept {
    if (!kv.enabled) return raw_bytes;
    if (raw_bytes == 0) return 0;
    const long double scaled =
        static_cast<long double>(raw_bytes) *
        static_cast<long double>(kv.compression_ratio);
    if (!(scaled > 0.0L)) return 0;
    if (scaled >= static_cast<long double>(kHardMaxBytes)) return kHardMaxBytes;
    return static_cast<uint64_t>(std::ceil(scaled));
}

bool validate_config(const Config & config, std::string * reason) noexcept {
    auto fail = [&](const char * tok) {
        if (reason != nullptr) *reason = tok;
        return false;
    };
    if (!config.commit_final_only || config.allow_intermediate_commit) {
        return fail("RED:unsafe-commit");
    }
    if (!valid_policy_value(static_cast<int32_t>(config.policy))) {
        return fail("NODATA:invalid-config");
    }
    if (config.vram_budget_bytes == 0 ||
        config.vram_budget_bytes > kHardMaxBytes) {
        return fail("NODATA:invalid-config");
    }
    if (config.max_layer_evals == 0 ||
        config.max_layer_evals > kHardMaxLayerEvals) {
        return fail("NODATA:invalid-config");
    }
    if (config.prefetch_lookahead > kHardMaxLayers) {
        return fail("NODATA:invalid-config");
    }
    if (!finite(config.compute_us_per_eval) ||
        config.compute_us_per_eval <= 0.0) {
        return fail("NODATA:invalid-config");
    }
    if (!finite(config.transfer_bytes_per_us) ||
        config.transfer_bytes_per_us <= 0.0) {
        return fail("NODATA:invalid-config");
    }
    if (!finite(config.transfer_fixed_us) || config.transfer_fixed_us < 0.0) {
        return fail("NODATA:invalid-config");
    }
    if (!finite(config.prefetch_overlap_fraction) ||
        config.prefetch_overlap_fraction < 0.0 ||
        config.prefetch_overlap_fraction > 1.0) {
        return fail("NODATA:invalid-config");
    }
    if (!finite(config.kv.compression_ratio) ||
        config.kv.compression_ratio <= 0.0 ||
        config.kv.compression_ratio > 1.0) {
        return fail("NODATA:invalid-config");
    }
    if (config.kv.bits != 4u && config.kv.bits != 8u &&
        config.kv.bits != 16u && config.kv.bits != 32u) {
        return fail("NODATA:invalid-config");
    }
    if (!finite(config.kv.max_ratio) || config.kv.max_ratio < 1.0 ||
        config.kv.max_ratio > kHardMaxKvRatio) {
        return fail("NODATA:invalid-config");
    }
    if (config.halt.min_loop_passes == 0u ||
        config.halt.max_loop_passes < config.halt.min_loop_passes ||
        config.halt.max_loop_passes > kHardMaxLoops) {
        return fail("NODATA:invalid-config");
    }
    if (!finite(config.halt.residual_threshold) ||
        config.halt.residual_threshold < 0.0) {
        return fail("NODATA:invalid-config");
    }
    if (!finite(config.halt.verifier_threshold) ||
        config.halt.verifier_threshold < 0.0 ||
        config.halt.verifier_threshold > 1.0) {
        return fail("NODATA:invalid-config");
    }
    if (config.pass_modes.size() > config.halt.max_loop_passes) {
        return fail("NODATA:invalid-config");
    }
    for (LoopMode m : config.pass_modes) {
        if (!valid_mode_value(static_cast<int32_t>(m))) {
            return fail("NODATA:invalid-config");
        }
    }
    if (config.producer_id.empty() || config.verifier_id.empty()) {
        return fail("NODATA:invalid-config");
    }
    if (reason != nullptr) *reason = "OK";
    return true;
}

// -----------------------------------------------------------------------------
// SHA-256 + input/result/receipt digests
// -----------------------------------------------------------------------------

std::string sha256_hex(std::string_view data) {
    Sha256 h;
    h.update(reinterpret_cast<const uint8_t *>(data.data()), data.size());
    return h.hex();
}

std::string sha256_hex(const void * data, size_t len) {
    return sha256_hex(std::string_view(static_cast<const char *>(data), len));
}

std::string compute_input_sha256(const Request & request, const Config & config) {
    std::string out = "FWLC-INPUT-v1\n";
    out += "task=";
    out += json_escape(request.task_id);
    out.push_back('\n');
    out += "model=";
    out += json_escape(request.model.name);
    out.push_back('\n');
    out += "n_layers=" + std::to_string(request.model.n_layers) + "\n";
    out += "dim=" + std::to_string(request.model.dim) + "\n";
    for (const LayerSpec & l : request.model.layers) {
        out += "layer=" + canonical_layer(l) + "\n";
    }
    for (const HopSpec & h : request.hops) {
        out += "hop=" + canonical_hop(h) + "\n";
    }
    out += "initial=";
    for (size_t i = 0; i < request.initial_state.size(); ++i) {
        if (i) out.push_back(',');
        out += format_double(request.initial_state[i]);
    }
    out.push_back('\n');
    out += "target=";
    for (size_t i = 0; i < request.target_state.size(); ++i) {
        if (i) out.push_back(',');
        out += format_double(request.target_state[i]);
    }
    out.push_back('\n');
    if (!request.adapter_bank.empty()) {
        out += "adapter_bank=" + request.adapter_bank.bank_sha256 + "\n";
    }
    out += "config=" + canonical_config(config) + "\n";
    return sha256_hex(out);
}

std::string compute_result_sha256(const RunReceipt & r) {
    std::string out = "{";
    bool first = true;
    int_field(out, "status", static_cast<int32_t>(r.status), first);
    str_field(out, "reason", r.reason, first);
    bool_field(out, "committed", r.committed, first);
    int_field(out, "commit_pass", r.commit_pass, first);
    int_field(out, "post_commit_mutations", r.post_commit_mutations, first);
    int_field(out, "passes_executed", r.passes_executed, first);
    int_field(out, "hops_executed", r.hops_executed, first);
    int_field(out, "layer_evals", r.layer_evals, first);
    int_field(out, "transfers", r.transfers, first);
    int_field(out, "bytes_loaded", r.bytes_loaded, first);
    int_field(out, "prefetch_loads", r.prefetch_loads, first);
    int_field(out, "prefetch_hits", r.prefetch_hits, first);
    int_field(out, "evictions", r.evictions, first);
    int_field(out, "vram_peak_bytes", r.vram_peak_bytes, first);
    bool_field(out, "has_quality", r.has_quality, first);
    dbl_field(out, "quality", r.quality, first);
    dbl_field(out, "latency_proxy_us", r.latency_proxy_us, first);
    dbl_field(out, "halt_residual", r.halt_residual, first);
    bool_field(out, "halt_converged", r.halt_converged, first);
    bool_field(out, "verifier_used", r.verifier_used, first);
    bool_field(out, "verifier_passed", r.verifier_passed, first);
    dbl_field(out, "verifier_score", r.verifier_score, first);
    int_field(out, "kv_looped_bytes", r.kv_looped_bytes, first);
    dbl_field(out, "kv_ratio", r.kv_ratio, first);
    if (r.adapter_enabled) {
        str_field(out, "adapter_status", r.adapter_status, first);
        str_field(out, "adapter_bank_sha256", r.adapter_bank_sha256, first);
        int_field(out, "adapter_passes_applied", r.adapter_passes_applied, first);
        dbl_field(out, "adapter_delta_norm", r.adapter_delta_norm, first);
    }
    if (!first) out.push_back(',');
    first = false;
    key(out, "passes");
    out.push_back('[');
    for (size_t i = 0; i < r.passes.size(); ++i) {
        if (i) out.push_back(',');
        const PassTrace & p = r.passes[i];
        out += "{\"pass\":" + std::to_string(p.pass) +
               ",\"hops\":" + std::to_string(p.hops) +
               ",\"layer_evals\":" + std::to_string(p.layer_evals) +
               ",\"residual\":" + format_double(p.residual) +
               ",\"halted_after\":" + (p.halted_after ? "true" : "false") +
               ",\"halt_reason\":\"" + json_escape(p.halt_reason) + "\"}";
    }
    out.push_back(']');
    vec_field(out, "working_state", r.working_state, first);
    vec_field(out, "final_state", r.final_state, first);
    out.push_back('}');
    return sha256_hex(out);
}

std::string canonical_receipt(const RunReceipt & r) {
    std::string out = "{";
    bool first = true;
    int_field(out, "schema_version", r.schema_version, first);
    bool_field(out, "synthetic", r.synthetic, first);
    str_field(out, "execution_class", r.execution_class, first);
    str_field(out, "boundary_notice", r.boundary_notice, first);
    str_field(out, "task_id", r.task_id, first);
    int_field(out, "policy", static_cast<int32_t>(r.policy), first);
    str_field(out, "policy_name", r.policy_name, first);
    bool_field(out, "prefetch_enabled", r.prefetch_enabled, first);
    int_field(out, "status", static_cast<int32_t>(r.status), first);
    str_field(out, "reason", r.reason, first);
    int_field(out, "seed", r.seed, first);
    int_field(out, "dim", r.dim, first);
    int_field(out, "n_layers", r.n_layers, first);
    int_field(out, "hop_count", r.hop_count, first);
    bool_field(out, "mobilization_used", r.mobilization_used, first);
    bool_field(out, "prefetch_used", r.prefetch_used, first);
    int_field(out, "passes_executed", r.passes_executed, first);
    int_field(out, "hops_executed", r.hops_executed, first);
    int_field(out, "layer_evals", r.layer_evals, first);
    int_field(out, "eval_budget", r.eval_budget, first);
    int_field(out, "vram_budget_bytes", r.vram_budget_bytes, first);
    int_field(out, "vram_peak_bytes", r.vram_peak_bytes, first);
    int_field(out, "resident_peak_shards", r.resident_peak_shards, first);
    int_field(out, "bytes_loaded", r.bytes_loaded, first);
    int_field(out, "transfers", r.transfers, first);
    int_field(out, "prefetch_loads", r.prefetch_loads, first);
    int_field(out, "prefetch_hits", r.prefetch_hits, first);
    int_field(out, "evictions", r.evictions, first);
    bool_field(out, "kv_checked", r.kv_checked, first);
    bool_field(out, "kv_within_budget", r.kv_within_budget, first);
    dbl_field(out, "kv_ratio", r.kv_ratio, first);
    dbl_field(out, "kv_max_ratio", r.kv_max_ratio, first);
    int_field(out, "kv_base_bytes", r.kv_base_bytes, first);
    int_field(out, "kv_extra_bytes", r.kv_extra_bytes, first);
    int_field(out, "kv_shadow_bytes", r.kv_shadow_bytes, first);
    int_field(out, "kv_looped_bytes", r.kv_looped_bytes, first);
    int_field(out, "kv_staged_bytes", r.kv_staged_bytes, first);
    bool_field(out, "halt_used", r.halt_used, first);
    bool_field(out, "halt_converged", r.halt_converged, first);
    dbl_field(out, "halt_residual", r.halt_residual, first);
    str_field(out, "halt_reason", r.halt_reason, first);
    bool_field(out, "verifier_required", r.verifier_required, first);
    bool_field(out, "verifier_used", r.verifier_used, first);
    bool_field(out, "verifier_passed", r.verifier_passed, first);
    bool_field(out, "verifier_independent", r.verifier_independent, first);
    dbl_field(out, "verifier_score", r.verifier_score, first);
    dbl_field(out, "verifier_threshold", r.verifier_threshold, first);
    bool_field(out, "committed", r.committed, first);
    int_field(out, "commit_pass", r.commit_pass, first);
    int_field(out, "post_commit_mutations", r.post_commit_mutations, first);
    bool_field(out, "has_quality", r.has_quality, first);
    dbl_field(out, "quality", r.quality, first);
    dbl_field(out, "compute_proxy_us", r.compute_proxy_us, first);
    dbl_field(out, "transfer_proxy_us", r.transfer_proxy_us, first);
    dbl_field(out, "transfer_overlap_saved_us", r.transfer_overlap_saved_us, first);
    dbl_field(out, "latency_proxy_us", r.latency_proxy_us, first);
    if (!first) out.push_back(',');
    first = false;
    key(out, "passes");
    out.push_back('[');
    for (size_t i = 0; i < r.passes.size(); ++i) {
        if (i) out.push_back(',');
        const PassTrace & p = r.passes[i];
        out += "{\"pass\":" + std::to_string(p.pass) +
               ",\"hops\":" + std::to_string(p.hops) +
               ",\"layer_evals\":" + std::to_string(p.layer_evals) +
               ",\"residual\":" + format_double(p.residual) +
               ",\"halted_after\":" + (p.halted_after ? "true" : "false") +
               ",\"halt_reason\":\"" + json_escape(p.halt_reason) + "\"}";
    }
    out.push_back(']');
    bool_field(out, "has_working_state", r.has_working_state, first);
    vec_field(out, "working_state", r.working_state, first);
    bool_field(out, "has_final_state", r.has_final_state, first);
    vec_field(out, "final_state", r.final_state, first);
    if (r.adapter_enabled) {
        str_field(out, "adapter_status", r.adapter_status, first);
        str_field(out, "adapter_bank_sha256", r.adapter_bank_sha256, first);
        int_field(out, "adapter_passes_applied", r.adapter_passes_applied, first);
        dbl_field(out, "adapter_delta_norm", r.adapter_delta_norm, first);
    }
    str_field(out, "input_sha256", r.input_sha256, first);
    str_field(out, "result_sha256", r.result_sha256, first);
    out.push_back('}');
    return out;
}

bool seal_receipt(RunReceipt & receipt) {
    if (receipt.execution_class != execution_class()) return false;
    if (receipt.boundary_notice != boundary_notice()) return false;
    if (receipt.status != Status::Ok) {
        receipt.committed = false;
        receipt.has_final_state = false;
        receipt.final_state.clear();
        receipt.commit_pass = 0;
    }
    receipt.result_sha256 = compute_result_sha256(receipt);
    receipt.canonical_text = canonical_receipt(receipt);
    receipt.receipt_sha256 = sha256_hex(receipt.canonical_text);
    return true;
}

bool verify_receipt(const RunReceipt & receipt, std::string * error) {
    auto fail = [&](const char * msg) {
        if (error != nullptr) *error = msg;
        return false;
    };
    if (receipt.execution_class != execution_class())
        return fail("RED:wrong-execution-class");
    if (receipt.boundary_notice != boundary_notice())
        return fail("RED:wrong-boundary-notice");
    if (!receipt.synthetic) return fail("RED:not-synthetic");
    if (receipt.canonical_text.empty()) return fail("RED:missing-canonical");
    const std::string expected_result = compute_result_sha256(receipt);
    if (expected_result != receipt.result_sha256)
        return fail("RED:result-sha-mismatch");
    const std::string expected_canonical = canonical_receipt(receipt);
    if (expected_canonical != receipt.canonical_text)
        return fail("RED:canonical-mismatch");
    const std::string expected_sha = sha256_hex(receipt.canonical_text);
    if (expected_sha != receipt.receipt_sha256)
        return fail("RED:receipt-sha-mismatch");
    if (receipt.status != Status::Ok && receipt.committed)
        return fail("RED:failure-marked-committed");
    if (receipt.committed && receipt.post_commit_mutations != 0u)
        return fail("RED:post-commit-mutation");
    if (receipt.committed && receipt.commit_pass + 1u != receipt.passes_executed)
        return fail("RED:commit-not-final-pass");
    if (error != nullptr) *error = "OK";
    return true;
}

bool verify_receipt(const RunReceipt & receipt, const Request & request,
                    const Config & config, std::string * error) {
    if (!verify_receipt(receipt, error)) return false;
    const std::string expected = compute_input_sha256(request, config);
    if (expected != receipt.input_sha256) {
        if (error != nullptr) *error = "RED:input-sha-mismatch";
        return false;
    }
    if (error != nullptr) *error = "OK";
    return true;
}

// -----------------------------------------------------------------------------
// Execution engine
// -----------------------------------------------------------------------------

namespace {

struct CacheShard {
    bool present = false;
    bool resident = false;
    bool prefetched = false;
    uint64_t last_used_step = 0;
    uint64_t layer = 0;
    uint64_t bytes = 0;
};

struct Engine {
    const Request & req;
    const Config & cfg;
    RunReceipt & r;

    std::vector<LayerSpec> specs;
    std::vector<int32_t> layer_to_spec;
    std::vector<CacheShard> cache;
    std::vector<double> state;
    std::vector<std::vector<double>> velocity;
    bool adapter_active_ = false;

    uint64_t used_bytes = 0;
    uint64_t peak_bytes = 0;
    uint32_t resident_count = 0;
    uint32_t resident_peak = 0;
    uint64_t step_counter = 0;

    uint64_t kv_base_total = 0;
    uint64_t kv_extra_total = 0;
    uint64_t kv_shadow_per_pass = 0;

    bool execution_started = false;
    bool pass_stopped = false;

    Engine(const Request & q, const Config & c, RunReceipt & out)
        : req(q), cfg(c), r(out) {}

    Status fail(Status s) {
        r.status = s;
        r.reason = status_reason(s);
        return s;
    }

    void update_peak() {
        if (used_bytes > peak_bytes) peak_bytes = used_bytes;
        if (resident_count > resident_peak) resident_peak = resident_count;
    }

    void charge_transfer(uint64_t bytes, bool prefetched) {
        const double base =
            cfg.transfer_fixed_us +
            static_cast<double>(bytes) / cfg.transfer_bytes_per_us;
        if (prefetched) {
            const double saved = base * cfg.prefetch_overlap_fraction;
            r.transfer_proxy_us += base - saved;
            r.transfer_overlap_saved_us += saved;
        } else {
            r.transfer_proxy_us += base;
        }
    }

    void load_shard(size_t idx, bool prefetch, uint64_t step) {
        CacheShard & s = cache[idx];
        if (!s.present || s.resident) return;
        s.resident = true;
        ++resident_count;
        used_bytes += s.bytes;
        s.last_used_step = step;
        ++r.transfers;
        r.bytes_loaded += s.bytes;
        if (prefetch) {
            s.prefetched = true;
            ++r.prefetch_loads;
            r.prefetch_used = true;
        } else {
            s.prefetched = false;
        }
        r.mobilization_used = true;
        charge_transfer(s.bytes, prefetch);
        update_peak();
    }

    bool evict_one(size_t keep_idx) {
        int32_t best = -1;
        for (size_t i = 0; i < cache.size(); ++i) {
            if (i == keep_idx) continue;
            if (!cache[i].resident) continue;
            if (best < 0) {
                best = static_cast<int32_t>(i);
                continue;
            }
            const CacheShard & a = cache[static_cast<size_t>(best)];
            const CacheShard & b = cache[i];
            // Prefer evicting non-prefetched first, then LRU, then lower layer.
            if (a.prefetched != b.prefetched) {
                if (a.prefetched) best = static_cast<int32_t>(i);
                continue;
            }
            if (b.last_used_step < a.last_used_step) {
                best = static_cast<int32_t>(i);
            } else if (b.last_used_step == a.last_used_step &&
                       b.layer < a.layer) {
                best = static_cast<int32_t>(i);
            }
        }
        if (best < 0) return false;
        CacheShard & v = cache[static_cast<size_t>(best)];
        v.resident = false;
        v.prefetched = false;
        --resident_count;
        used_bytes = (used_bytes >= v.bytes) ? used_bytes - v.bytes : 0;
        ++r.evictions;
        return true;
    }

    Status ensure_resident(size_t idx, uint64_t step) {
        CacheShard & s = cache[idx];
        if (s.resident) {
            if (s.prefetched) {
                s.prefetched = false;
                ++r.prefetch_hits;
            }
            s.last_used_step = step;
            return Status::Ok;
        }
        if (!s.present) return fail(Status::NoDataMissingShard);
        if (!s.present || !specs[idx].shard_available)
            return fail(Status::NoDataMissingWeights);
        if (s.bytes > cfg.vram_budget_bytes)
            return fail(Status::RedVramBudgetExceeded);
        while (used_bytes + s.bytes > cfg.vram_budget_bytes) {
            if (!evict_one(idx)) return fail(Status::RedVramBudgetExceeded);
        }
        load_shard(idx, false, step);
        if (s.resident && s.prefetched) s.prefetched = false;
        return Status::Ok;
    }

    void maybe_prefetch(const std::vector<uint32_t> & flat, size_t pos,
                        uint64_t step) {
        if (cfg.policy != MobilizationPolicy::OnDemand) return;
        if (!cfg.enable_prefetch || cfg.prefetch_lookahead == 0u) return;
        const size_t limit =
            std::min(flat.size(), pos + 1u + static_cast<size_t>(cfg.prefetch_lookahead));
        for (size_t j = pos + 1u; j < limit; ++j) {
            const int32_t si = layer_to_spec[flat[j]];
            if (si < 0) continue;
            const size_t idx = static_cast<size_t>(si);
            CacheShard & sh = cache[idx];
            if (sh.resident || sh.prefetched) continue;
            if (!sh.present || !specs[idx].shard_available) continue;
            if (sh.bytes == 0 || sh.bytes > cfg.vram_budget_bytes) continue;
            if (used_bytes + sh.bytes > cfg.vram_budget_bytes) continue;
            load_shard(idx, true, step);
        }
    }

    Status validate_plan_and_config() {
        if (!cfg.commit_final_only || cfg.allow_intermediate_commit) {
            return fail(Status::RedUnsafeCommit);
        }
        std::string cfg_reason;
        if (!validate_config(cfg, &cfg_reason)) {
            if (cfg_reason == "RED:unsafe-commit") return fail(Status::RedUnsafeCommit);
            return fail(Status::NoDataInvalidConfig);
        }
        const ModelPlan & m = req.model;
        if (m.n_layers == 0u || m.n_layers > kHardMaxLayers ||
            m.dim == 0u || m.dim > kHardMaxDim) {
            return fail(Status::NoDataInvalidPlan);
        }
        if (req.task_id.empty() || req.task_id.size() > 256u) {
            return fail(Status::NoDataInvalidPlan);
        }
        if (req.hops.empty() || req.hops.size() > kHardMaxHops) {
            return fail(Status::NoDataInvalidPlan);
        }
        if (req.initial_state.size() != m.dim) {
            return fail(Status::NoDataInvalidPlan);
        }
        for (double x : req.initial_state) {
            if (!finite(x)) return fail(Status::RedNonFinite);
        }
        if (!req.target_state.empty()) {
            if (req.target_state.size() != m.dim) {
                return fail(Status::NoDataInvalidPlan);
            }
            for (double x : req.target_state) {
                if (!finite(x)) return fail(Status::RedNonFinite);
            }
        }

        // Optional per-loop adapter bank: verify the artifact (checksums and
        // shape) and its geometry before any pass runs. A tampered or
        // mismatched bank is never applied.
        if (!req.adapter_bank.empty()) {
            r.adapter_enabled = true;
            r.adapter_bank_sha256 = req.adapter_bank.bank_sha256;
            const loop_adapter::Report verified =
                    loop_adapter::verify_bank(req.adapter_bank);
            if (!verified.ok()) {
                r.adapter_status = verified.token;
                return verified.status == loop_adapter::Status::Red
                               ? fail(Status::RedTamper)
                               : fail(Status::NoDataInvalidConfig);
            }
            if (req.adapter_bank.hidden_dim != m.dim) {
                r.adapter_status = "RED:adapter-dim-mismatch";
                return fail(Status::RedAdapterMismatch);
            }
            r.adapter_status = "OBSERVED";
            adapter_active_ = true;
        }

        // Layers.
        layer_to_spec.assign(m.n_layers, -1);
        specs = m.layers;
        if (specs.size() > kHardMaxLayers) return fail(Status::NoDataInvalidPlan);
        std::vector<std::string> shard_ids;
        for (size_t i = 0; i < specs.size(); ++i) {
            const LayerSpec & l = specs[i];
            if (l.layer >= m.n_layers) return fail(Status::NoDataInvalidPlan);
            if (layer_to_spec[l.layer] != -1) return fail(Status::NoDataInvalidPlan);
            if (l.shard_bytes == 0u || l.shard_bytes > kHardMaxBytes) {
                return fail(Status::NoDataInvalidPlan);
            }
            if (!finite(l.self_weight) || !finite(l.neighbor_weight) ||
                !finite(l.bias)) {
                return fail(Status::RedNonFinite);
            }
            if (l.shard_id.size() > 256u) return fail(Status::NoDataInvalidPlan);
            if (!l.shard_id.empty()) {
                for (const std::string & id : shard_ids) {
                    if (id == l.shard_id) return fail(Status::NoDataInvalidPlan);
                }
                shard_ids.push_back(l.shard_id);
            }
            layer_to_spec[l.layer] = static_cast<int32_t>(i);
        }

        // Hops: structure, layer/shard availability, KV bounds.
        kv_base_total = 0;
        kv_extra_total = 0;
        uint64_t shadow_raw_per_pass = 0;
        for (size_t h = 0; h < req.hops.size(); ++h) {
            const HopSpec & hop = req.hops[h];
            if (hop.hop_index != static_cast<uint32_t>(h)) {
                return fail(Status::NoDataInvalidPlan);
            }
            if (hop.layers.empty()) return fail(Status::NoDataInvalidPlan);
            if (!valid_mode_value(static_cast<int32_t>(hop.mode))) {
                return fail(Status::NoDataInvalidPlan);
            }
            if (hop.kv_base_bytes == 0u ||
                hop.kv_base_bytes > kHardMaxBytes ||
                hop.kv_extra_bytes > kHardMaxBytes) {
                return fail(Status::NoDataInvalidPlan);
            }
            const uint64_t hop_meta = sat_add(hop.kv_base_bytes, hop.kv_extra_bytes);
            const long double hop_ratio =
                static_cast<long double>(hop_meta) /
                static_cast<long double>(hop.kv_base_bytes);
            if (!(hop_ratio <= static_cast<long double>(cfg.kv.max_ratio)) ||
                hop_meta >= kU64Max) {
                return fail(Status::RedKvBudgetExceeded);
            }
            for (uint32_t li : hop.layers) {
                if (li >= m.n_layers) return fail(Status::NoDataInvalidPlan);
                const int32_t si = layer_to_spec[li];
                if (si < 0) return fail(Status::NoDataMissingShard);
                if (!specs[static_cast<size_t>(si)].shard_available) {
                    return fail(Status::NoDataMissingWeights);
                }
            }
            kv_base_total = sat_add(kv_base_total, hop.kv_base_bytes);
            kv_extra_total = sat_add(kv_extra_total, hop.kv_extra_bytes);
            shadow_raw_per_pass =
                sat_add(shadow_raw_per_pass, hop.kv_shadow_raw_bytes_per_pass);
            if (kv_base_total >= kU64Max || kv_extra_total >= kU64Max ||
                shadow_raw_per_pass >= kU64Max) {
                return fail(Status::RedKvBudgetExceeded);
            }
        }

        kv_shadow_per_pass = compressed_shadow_bytes(shadow_raw_per_pass, cfg.kv);
        const uint32_t extra_passes = cfg.halt.max_loop_passes - 1u;
        const uint64_t shadow_planned =
            sat_mul(kv_shadow_per_pass, static_cast<uint64_t>(extra_passes));
        const uint64_t looped_planned =
            sat_add(sat_add(kv_base_total, kv_extra_total), shadow_planned);
        const long double looped_ratio =
            static_cast<long double>(looped_planned) /
            static_cast<long double>(kv_base_total);
        if (looped_planned >= kU64Max ||
            !(looped_ratio <= static_cast<long double>(cfg.kv.max_ratio))) {
            return fail(Status::RedKvBudgetExceeded);
        }

        r.kv_checked = true;
        r.kv_max_ratio = cfg.kv.max_ratio;
        r.kv_base_bytes = kv_base_total;
        r.kv_extra_bytes = kv_extra_total;
        r.kv_looped_bytes = looped_planned;
        r.kv_shadow_bytes = shadow_planned;
        r.kv_ratio = static_cast<double>(looped_ratio);
        r.kv_within_budget = true;

        // Verifier structural gate.
        if (req.verifier != nullptr &&
            cfg.producer_id == cfg.verifier_id) {
            return fail(Status::RedVerifierNotIndependent);
        }
        if (cfg.halt.require_verifier && req.verifier == nullptr) {
            return fail(Status::NoDataVerifierMissing);
        }
        r.verifier_required = cfg.halt.require_verifier;
        r.verifier_threshold = cfg.halt.verifier_threshold;
        r.verifier_independent = (req.verifier != nullptr &&
                                  cfg.producer_id != cfg.verifier_id);
        return Status::Ok;
    }

    Status init_cache() {
        cache.assign(specs.size(), CacheShard{});
        for (size_t i = 0; i < specs.size(); ++i) {
            cache[i].present = true;
            cache[i].layer = specs[i].layer;
            cache[i].bytes = specs[i].shard_bytes;
            if (specs[i].initially_resident) {
                cache[i].resident = true;
                ++resident_count;
                used_bytes += specs[i].shard_bytes;
                cache[i].last_used_step = 0;
            }
        }
        if (used_bytes > cfg.vram_budget_bytes) {
            return fail(Status::RedVramBudgetExceeded);
        }
        update_peak(); // includes initially resident cache footprint

        if (cfg.policy == MobilizationPolicy::EagerAllResident) {
            std::vector<bool> needed(specs.size(), false);
            for (const HopSpec & hop : req.hops) {
                for (uint32_t li : hop.layers) {
                    const int32_t si = layer_to_spec[li];
                    if (si >= 0) needed[static_cast<size_t>(si)] = true;
                }
            }
            // Check aggregate need first so the refusal is deterministic and does
            // not depend on partial loads.
            uint64_t needed_bytes = 0;
            for (size_t i = 0; i < specs.size(); ++i) {
                if (!needed[i]) continue;
                needed_bytes = sat_add(needed_bytes, specs[i].shard_bytes);
            }
            if (needed_bytes > cfg.vram_budget_bytes) {
                return fail(Status::RedVramBudgetExceeded);
            }
            // Load any needed shard not already resident; no eviction/prefetch.
            for (size_t i = 0; i < specs.size(); ++i) {
                if (!needed[i] || cache[i].resident) continue;
                if (used_bytes + cache[i].bytes > cfg.vram_budget_bytes) {
                    return fail(Status::RedVramBudgetExceeded);
                }
                CacheShard & s = cache[i];
                s.resident = true;
                ++resident_count;
                used_bytes += s.bytes;
                s.last_used_step = 0;
                ++r.transfers;
                r.bytes_loaded += s.bytes;
                charge_transfer(s.bytes, false);
                update_peak();
            }
        }
        return Status::Ok;
    }

    Status run_one_pass(uint32_t p, bool & stopped, PassTrace & trace) {
        const std::vector<LoopMode> & pass_modes = cfg.pass_modes;
        const bool override_mode = !pass_modes.empty() &&
                                   p < pass_modes.size();
        const LoopMode pass_mode = override_mode ? pass_modes[p] : LoopMode::Banach;

        // Flattened layer order for this pass (one entry per layer demand).
        std::vector<uint32_t> flat;
        for (const HopSpec & hop : req.hops) {
            flat.insert(flat.end(), hop.layers.begin(), hop.layers.end());
        }
        const uint64_t pass_start_evals = r.layer_evals;
        const uint32_t hops_before = r.hops_executed;
        const std::vector<double> pass_start_state = state;
        size_t flat_pos = 0;

        for (const HopSpec & hop : req.hops) {
            const LoopMode mode = override_mode ? pass_mode : hop.mode;
            const uint32_t cost = loop_mode_evals_per_layer(mode);
            const size_t hop_slot = static_cast<size_t>(hop.hop_index);
            if (velocity.size() <= hop_slot) velocity.resize(hop_slot + 1u);
            if (velocity[hop_slot].size() != state.size()) {
                velocity[hop_slot].assign(state.size(), 0.0);
            }
            ++r.hops_executed;
            for (uint32_t li : hop.layers) {
                ++step_counter;
                const int32_t si = layer_to_spec[li];
                if (si < 0) return fail(Status::NoDataMissingShard);
                const size_t idx = static_cast<size_t>(si);

                if (cfg.policy == MobilizationPolicy::OnDemand) {
                    maybe_prefetch(flat, flat_pos, step_counter);
                    const Status s = ensure_resident(idx, step_counter);
                    if (s != Status::Ok) return s;
                } else {
                    CacheShard & s = cache[idx];
                    if (!s.resident) {
                        if (!s.present) return fail(Status::NoDataMissingShard);
                        if (!specs[idx].shard_available)
                            return fail(Status::NoDataMissingWeights);
                        return fail(Status::NoDataMissingWeights);
                    }
                    s.last_used_step = step_counter;
                }
                ++flat_pos;

                if (r.layer_evals + cost > cfg.max_layer_evals) {
                    return fail(Status::NoDataBudgetExhausted);
                }

                const LayerSpec & layer = specs[idx];
                std::vector<double> y;
                if (mode == LoopMode::Banach) {
                    apply_synthetic_layer(layer, state, y);
                } else if (mode == LoopMode::Anchored) {
                    std::vector<double> f;
                    apply_synthetic_layer(layer, state, f);
                    y.resize(state.size());
                    for (size_t i = 0; i < state.size(); ++i) {
                        y[i] = 0.75 * f[i] + 0.25 * state[i];
                    }
                } else if (mode == LoopMode::Heun) {
                    std::vector<double> f1;
                    apply_synthetic_layer(layer, state, f1);
                    std::vector<double> mid(state.size());
                    for (size_t i = 0; i < state.size(); ++i) {
                        mid[i] = 0.5 * state[i] + 0.5 * f1[i];
                    }
                    std::vector<double> f2;
                    apply_synthetic_layer(layer, mid, f2);
                    y.resize(state.size());
                    for (size_t i = 0; i < state.size(); ++i) {
                        y[i] = 0.5 * mid[i] + 0.5 * f2[i];
                    }
                } else { // Accelerated
                    std::vector<double> f;
                    apply_synthetic_layer(layer, state, f);
                    std::vector<double> & v = velocity[hop_slot];
                    y.resize(state.size());
                    for (size_t i = 0; i < state.size(); ++i) {
                        v[i] = 0.5 * v[i] + 0.8 * (f[i] - state[i]);
                        y[i] = state[i] + 0.5 * v[i];
                    }
                }
                for (double val : y) {
                    if (!finite(val)) return fail(Status::RedNonFinite);
                }
                r.layer_evals += cost;
                state.swap(y);
            }
        }

        // Optional per-loop adapter bank: one bounded residual application per
        // loop pass, after the pass's layer evaluations and before the
        // convergence residual is measured.
        if (adapter_active_) {
            const uint32_t loop_index = p % req.adapter_bank.n_loops;
            std::vector<double> adapted;
            const loop_adapter::Report applied = loop_adapter::apply_adapter(
                    req.adapter_bank, loop_index, state.data(), state.size(),
                    adapted);
            if (!applied.ok()) {
                r.adapter_status = applied.token;
                return fail(applied.status == loop_adapter::Status::Red
                                    ? Status::RedTamper
                                    : Status::NoDataInvalidConfig);
            }
            double delta_sq = 0.0;
            for (size_t i = 0; i < state.size(); ++i) {
                const double d = adapted[i] - state[i];
                delta_sq += d * d;
            }
            r.adapter_delta_norm += std::sqrt(delta_sq);
            ++r.adapter_passes_applied;
            state.swap(adapted);
        }

        // KV shadow budget for the pass that just completed.
        const uint32_t extra_passes = p; // p extra passes beyond base pass 0
        const uint64_t shadow_used =
            sat_mul(kv_shadow_per_pass, static_cast<uint64_t>(extra_passes));
        const uint64_t looped_used =
            sat_add(sat_add(kv_base_total, kv_extra_total), shadow_used);
        const long double ratio =
            static_cast<long double>(looped_used) /
            static_cast<long double>(kv_base_total);
        r.kv_shadow_bytes = shadow_used;
        r.kv_looped_bytes = looped_used;
        r.kv_ratio = static_cast<double>(ratio);
        if (looped_used >= kU64Max ||
            !(ratio <= static_cast<long double>(cfg.kv.max_ratio))) {
            return fail(Status::RedKvBudgetExceeded);
        }

        r.passes_executed = p + 1u;
        const double residual = relative_residual(pass_start_state, state);
        trace.pass = p;
        trace.hops = r.hops_executed - hops_before;
        trace.layer_evals =
            static_cast<uint32_t>(r.layer_evals - pass_start_evals);
        trace.residual = residual;
        r.halt_residual = residual;

        const bool converged = residual <= cfg.halt.residual_threshold;
        const bool at_max = (p + 1u == cfg.halt.max_loop_passes);
        const bool early = cfg.halt.allow_early_halt && !at_max &&
                           (p + 1u >= cfg.halt.min_loop_passes) && converged;
        if (!early && !at_max) {
            trace.halted_after = false;
            trace.halt_reason = "continue";
            r.passes.push_back(trace);
            return Status::Ok;
        }

        r.halt_used = true;
        if (req.verifier != nullptr) {
            if (cfg.producer_id == cfg.verifier_id) {
                r.verifier_independent = false;
                return fail(Status::RedVerifierNotIndependent);
            }
            r.verifier_independent = true;
            r.verifier_used = true;
            double score = 0.0;
            const int rc = req.verifier(state.data(),
                                        static_cast<int32_t>(state.size()),
                                        residual, &score, req.verifier_ctx);
            if (rc != 0) return fail(Status::NoDataVerifierUnavailable);
            if (!finite(score)) return fail(Status::RedNonFinite);
            if (score < 0.0 || score > 1.0) {
                return fail(Status::RedVerifierInvalidScore);
            }
            r.verifier_score = score;
            if (score < cfg.halt.verifier_threshold) {
                return fail(Status::RedVerifierRejected);
            }
            r.verifier_passed = true;
        } else if (cfg.halt.require_verifier) {
            return fail(Status::NoDataVerifierMissing);
        }

        if (early) {
            r.halt_converged = converged;
            r.halt_reason = "converged";
            trace.halted_after = true;
            trace.halt_reason = r.halt_reason;
            r.passes.push_back(trace);
            stopped = true;
            return Status::Ok;
        }

        // at_max
        r.halt_converged = converged;
        r.halt_reason = converged ? "converged" : "max-passes";
        trace.halted_after = true;
        trace.halt_reason = r.halt_reason;
        r.passes.push_back(trace);
        if (cfg.halt.require_convergence && !converged) {
            return fail(Status::NoDataNotConverged);
        }
        stopped = true;
        return Status::Ok;
    }

    Status execute() {
        Status st = validate_plan_and_config();
        if (st != Status::Ok) return st;
        st = init_cache();
        if (st != Status::Ok) return st;

        state = req.initial_state;
        execution_started = true;
        bool stopped = false;
        for (uint32_t p = 0; p < cfg.halt.max_loop_passes; ++p) {
            PassTrace trace;
            st = run_one_pass(p, stopped, trace);
            if (st != Status::Ok) return st;
            if (stopped) break;
        }
        if (!stopped) return fail(Status::NoDataInvalidPlan);

        // Final-pass-only commit: only now, with every gate passed.
        r.committed = true;
        r.commit_pass = r.passes_executed - 1u;
        r.post_commit_mutations = 0u;
        r.has_final_state = true;
        r.final_state = state;
        r.kv_staged_bytes = kv_base_total;

        if (!req.target_state.empty()) {
            long double err = 0.0L;
            for (size_t i = 0; i < state.size(); ++i) {
                const long double d = static_cast<long double>(state[i]) -
                                      static_cast<long double>(req.target_state[i]);
                err += d * d;
            }
            const double scale = std::max(1.0, vec_l2(req.target_state));
            const double rel =
                static_cast<double>(std::sqrt(err)) / scale;
            r.has_quality = true;
            r.quality = 1.0 / (1.0 + rel);
        }
        r.status = Status::Ok;
        r.reason = "OK";
        return Status::Ok;
    }

    void fill_derived() {
        r.prefetch_enabled =
            (cfg.policy == MobilizationPolicy::OnDemand && cfg.enable_prefetch &&
             cfg.prefetch_lookahead > 0u);
        r.vram_peak_bytes = peak_bytes;
        r.resident_peak_shards = resident_peak;
        r.eval_budget = cfg.max_layer_evals;
        r.vram_budget_bytes = cfg.vram_budget_bytes;
        r.kv_max_ratio = cfg.kv.max_ratio;
        r.compute_proxy_us =
            static_cast<double>(r.layer_evals) * cfg.compute_us_per_eval;
        r.latency_proxy_us = r.compute_proxy_us + r.transfer_proxy_us;
        if (execution_started) {
            r.has_working_state = true;
            r.working_state = state;
        }
        if (r.status != Status::Ok) {
            r.committed = false;
            r.has_final_state = false;
            r.final_state.clear();
            r.commit_pass = 0;
            r.post_commit_mutations = 0;
            r.kv_staged_bytes = 0;
        }
    }
};

RunReceipt make_base_receipt(const Request & req, const Config & cfg) {
    RunReceipt r;
    r.schema_version = kSchemaVersion;
    r.synthetic = true;
    r.execution_class = execution_class();
    r.boundary_notice = boundary_notice();
    r.task_id = req.task_id;
    r.policy = cfg.policy;
    r.policy_name = mobilization_policy_name(cfg.policy);
    r.prefetch_enabled =
        (cfg.policy == MobilizationPolicy::OnDemand && cfg.enable_prefetch &&
         cfg.prefetch_lookahead > 0u);
    r.seed = cfg.seed;
    r.dim = req.model.dim;
    r.n_layers = req.model.n_layers;
    r.hop_count = static_cast<uint32_t>(req.hops.size());
    r.eval_budget = cfg.max_layer_evals;
    r.vram_budget_bytes = cfg.vram_budget_bytes;
    r.verifier_required = cfg.halt.require_verifier;
    r.verifier_threshold = cfg.halt.verifier_threshold;
    r.kv_max_ratio = cfg.kv.max_ratio;
    r.status = Status::NoDataInvalidPlan;
    r.reason = status_reason(Status::NoDataInvalidPlan);
    r.input_sha256 = compute_input_sha256(req, cfg);
    return r;
}

} // namespace

RunReceipt run(const Request & request, const Config & config) {
    RunReceipt r = make_base_receipt(request, config);
    if (!request.expected_input_sha256.empty() &&
        request.expected_input_sha256 != r.input_sha256) {
        r.status = Status::RedTamper;
        r.reason = status_reason(Status::RedTamper);
        seal_receipt(r);
        return r;
    }
    Engine engine(request, config, r);
    const Status st = engine.execute();
    if (st != Status::Ok) {
        r.status = st;
        r.reason = status_reason(st);
    }
    engine.fill_derived();
    seal_receipt(r);
    return r;
}

RunReceipt run_control(const Request & request, const Config & config,
                       ControlKind control) {
    Request req = request;
    Config cfg = config;
    if (control != ControlKind::FullController) {
        req.expected_input_sha256.clear();
    }
    switch (control) {
        case ControlKind::FullController:
            return run(req, cfg);
        case ControlKind::NaiveNoMobilization:
            cfg.policy = MobilizationPolicy::EagerAllResident;
            cfg.enable_prefetch = false;
            cfg.prefetch_lookahead = 0u;
            return run(req, cfg);
        case ControlKind::NoLoop:
            cfg.halt.min_loop_passes = 1u;
            cfg.halt.max_loop_passes = 1u;
            if (cfg.pass_modes.size() > 1u) cfg.pass_modes.resize(1u);
            return run(req, cfg);
        case ControlKind::SingleHop:
            if (!req.hops.empty()) req.hops.resize(1u);
            cfg.halt.min_loop_passes = 1u;
            cfg.halt.max_loop_passes = 1u;
            if (cfg.pass_modes.size() > 1u) cfg.pass_modes.resize(1u);
            return run(req, cfg);
        case ControlKind::NoPrefetch:
            cfg.enable_prefetch = false;
            cfg.prefetch_lookahead = 0u;
            return run(req, cfg);
    }
    return run(request, config);
}

Comparison run_comparison(const Request & request, const Config & config) {
    Comparison cmp;
    cmp.full = run_control(request, config, ControlKind::FullController);
    cmp.naive_no_mobilization =
        run_control(request, config, ControlKind::NaiveNoMobilization);
    cmp.no_loop = run_control(request, config, ControlKind::NoLoop);
    cmp.single_hop = run_control(request, config, ControlKind::SingleHop);
    cmp.no_prefetch = run_control(request, config, ControlKind::NoPrefetch);

    auto qual = [](const RunReceipt & r) {
        return r.has_quality ? r.quality : 0.0;
    };
    cmp.full_quality = qual(cmp.full);
    cmp.naive_quality = qual(cmp.naive_no_mobilization);
    cmp.no_loop_quality = qual(cmp.no_loop);
    cmp.single_hop_quality = qual(cmp.single_hop);
    cmp.full_evals = cmp.full.layer_evals;
    cmp.naive_evals = cmp.naive_no_mobilization.layer_evals;
    cmp.no_loop_evals = cmp.no_loop.layer_evals;
    cmp.single_hop_evals = cmp.single_hop.layer_evals;
    cmp.eval_budget = config.max_layer_evals;
    cmp.vram_budget = config.vram_budget_bytes;
    cmp.full_latency_proxy_us = cmp.full.latency_proxy_us;
    cmp.naive_latency_proxy_us = cmp.naive_no_mobilization.latency_proxy_us;
    cmp.no_loop_latency_proxy_us = cmp.no_loop.latency_proxy_us;
    cmp.single_hop_latency_proxy_us = cmp.single_hop.latency_proxy_us;

    cmp.full_ok = status_ok(cmp.full.status);
    cmp.naive_ok = status_ok(cmp.naive_no_mobilization.status);
    cmp.no_loop_ok = status_ok(cmp.no_loop.status);
    cmp.single_hop_ok = status_ok(cmp.single_hop.status);
    cmp.naive_fit = cmp.naive_ok;

    constexpr double kEps = 1.0e-12;
    cmp.naive_same_quality =
        cmp.full_ok && cmp.naive_ok && cmp.full.has_quality &&
        cmp.naive_no_mobilization.has_quality &&
        std::fabs(cmp.full_quality - cmp.naive_quality) <= kEps;

    if (cmp.full_ok) {
        if (cmp.naive_ok) {
            cmp.vram_peak_saved_vs_naive =
                cmp.full.vram_peak_bytes < cmp.naive_no_mobilization.vram_peak_bytes;
            cmp.latency_saved_vs_naive =
                cmp.full.latency_proxy_us + 1.0e-9 < cmp.naive_latency_proxy_us;
        } else {
            cmp.vram_peak_saved_vs_naive =
                (cmp.naive_no_mobilization.status ==
                 Status::RedVramBudgetExceeded);
        }
    }
    if (cmp.naive_ok && cmp.naive_latency_proxy_us > 0.0 && cmp.full_ok) {
        const double saved =
            (cmp.naive_latency_proxy_us - cmp.full.latency_proxy_us) /
            cmp.naive_latency_proxy_us;
        cmp.latency_saved_fraction_vs_naive = std::max(0.0, saved);
    }

    cmp.full_quality_retained_vs_no_loop =
        cmp.full_ok && cmp.no_loop_ok && cmp.full.has_quality &&
        cmp.no_loop.has_quality && cmp.full_quality + kEps >= cmp.no_loop_quality;
    cmp.full_quality_retained_vs_single_hop =
        cmp.full_ok && cmp.single_hop_ok && cmp.full.has_quality &&
        cmp.single_hop.has_quality &&
        cmp.full_quality + kEps >= cmp.single_hop_quality;
    cmp.quality_delta_vs_no_loop = cmp.full_quality - cmp.no_loop_quality;
    cmp.quality_delta_vs_single_hop = cmp.full_quality - cmp.single_hop_quality;

    // Determinism self-check on the full control.
    const RunReceipt rerun = run_control(request, config, ControlKind::FullController);
    cmp.deterministic_controls =
        (rerun.receipt_sha256 == cmp.full.receipt_sha256) &&
        (rerun.canonical_text == cmp.full.canonical_text);

    if (!cmp.full_ok) {
        cmp.verdict = std::string("FULL-REJECTED:") + cmp.full.reason;
    } else if (!cmp.naive_ok &&
               cmp.naive_no_mobilization.status ==
                   Status::RedVramBudgetExceeded) {
        cmp.verdict = "MOBILIZATION-ENABLES-FIT";
    } else if (cmp.naive_ok && cmp.naive_same_quality &&
               !cmp.vram_peak_saved_vs_naive && !cmp.latency_saved_vs_naive) {
        cmp.verdict = "PARITY";
    } else if (cmp.naive_ok && cmp.naive_same_quality &&
               (cmp.vram_peak_saved_vs_naive || cmp.latency_saved_vs_naive)) {
        cmp.verdict = "PARITY-WITH-SAVINGS";
    } else {
        cmp.verdict = "CONTROLLER-ADVANTAGE";
    }

    const std::string digest_src =
        std::string("FWLC-COMPARE-v1\n") + cmp.full.receipt_sha256 + "\n" +
        cmp.naive_no_mobilization.receipt_sha256 + "\n" +
        cmp.no_loop.receipt_sha256 + "\n" + cmp.single_hop.receipt_sha256 + "\n" +
        cmp.no_prefetch.receipt_sha256 + "\n" + cmp.verdict + "\n";
    cmp.digest = sha256_hex(digest_src);
    return cmp;
}

} // namespace fwlc
} // namespace cyber_llama
