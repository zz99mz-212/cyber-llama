// Clean-room deterministic CPU expert / conditional router prototype (R129).
// Classical CPU scalar arithmetic only; no quantum algorithm or speedup claim.
// See include/cyber_llama/expert_router.hpp for the contract.

#include "cyber_llama/expert_router.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>

namespace cyber_llama {
namespace expert {

namespace {

// ---- self-contained SHA-256 (FIPS 180-4), lowercase hex ---------------------

class Sha256 {
public:
    Sha256() { reset(); }

    void update(const uint8_t * data, size_t len) {
        if (data == nullptr || len == 0u) return;
        total_bytes_ += static_cast<uint64_t>(len);
        size_t offset = 0u;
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

    void final(uint8_t out[32]) {
        const uint64_t bit_len = total_bytes_ * 8u;
        buffer_[buffer_len_++] = 0x80u;
        if (buffer_len_ > 56u) {
            while (buffer_len_ < 64u) buffer_[buffer_len_++] = 0u;
            transform(buffer_);
            buffer_len_ = 0u;
        }
        while (buffer_len_ < 56u) buffer_[buffer_len_++] = 0u;
        uint8_t len_be[8];
        for (size_t i = 0u; i < 8u; ++i) {
            len_be[7u - i] = static_cast<uint8_t>((bit_len >> (8u * i)) & 0xffu);
        }
        std::memcpy(buffer_ + 56u, len_be, 8u);
        transform(buffer_);
        buffer_len_ = 0u;
        for (size_t i = 0u; i < 8u; ++i) {
            out[4u * i] = static_cast<uint8_t>((state_[i] >> 24) & 0xffu);
            out[4u * i + 1u] = static_cast<uint8_t>((state_[i] >> 16) & 0xffu);
            out[4u * i + 2u] = static_cast<uint8_t>((state_[i] >> 8) & 0xffu);
            out[4u * i + 3u] = static_cast<uint8_t>(state_[i] & 0xffu);
        }
    }

private:
    static uint32_t rotr(uint32_t x, uint32_t n) noexcept {
        return (x >> n) | (x << (32u - n));
    }

    void reset() noexcept {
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
        for (size_t i = 0u; i < 16u; ++i) {
            w[i] = (static_cast<uint32_t>(block[4u * i]) << 24) |
                   (static_cast<uint32_t>(block[4u * i + 1u]) << 16) |
                   (static_cast<uint32_t>(block[4u * i + 2u]) << 8) |
                   static_cast<uint32_t>(block[4u * i + 3u]);
        }
        for (size_t i = 16u; i < 64u; ++i) {
            const uint32_t s0 = rotr(w[i - 15u], 7u) ^ rotr(w[i - 15u], 18u) ^
                                (w[i - 15u] >> 3);
            const uint32_t s1 = rotr(w[i - 2u], 17u) ^ rotr(w[i - 2u], 19u) ^
                                (w[i - 2u] >> 10);
            w[i] = w[i - 16u] + s0 + w[i - 7u] + s1;
        }

        uint32_t a = state_[0];
        uint32_t b = state_[1];
        uint32_t c = state_[2];
        uint32_t d = state_[3];
        uint32_t e = state_[4];
        uint32_t f = state_[5];
        uint32_t g = state_[6];
        uint32_t h = state_[7];
        for (size_t i = 0u; i < 64u; ++i) {
            const uint32_t S1 = rotr(e, 6u) ^ rotr(e, 11u) ^ rotr(e, 25u);
            const uint32_t ch = (e & f) ^ ((~e) & g);
            const uint32_t temp1 = h + S1 + ch + k[i] + w[i];
            const uint32_t S0 = rotr(a, 2u) ^ rotr(a, 13u) ^ rotr(a, 22u);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t temp2 = S0 + maj;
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

std::string sha256_bytes(const uint8_t * data, size_t len) {
    Sha256 h;
    h.update(data, len);
    uint8_t out[32];
    h.final(out);
    static const char * kHex = "0123456789abcdef";
    std::string hex;
    hex.resize(64u);
    for (size_t i = 0u; i < 32u; ++i) {
        hex[2u * i] = kHex[(out[i] >> 4) & 0x0fu];
        hex[2u * i + 1u] = kHex[out[i] & 0x0fu];
    }
    return hex;
}

// ---- canonical digest encoding ---------------------------------------------

void append_u8(std::string & b, uint8_t v) {
    b.push_back(static_cast<char>(v));
}

void append_bool(std::string & b, bool v) {
    append_u8(b, v ? 1u : 0u);
}

void append_u32(std::string & b, uint32_t v) {
    for (size_t i = 0u; i < 4u; ++i) {
        b.push_back(static_cast<char>((v >> (8u * i)) & 0xffu));
    }
}

void append_i32(std::string & b, int32_t v) {
    append_u32(b, static_cast<uint32_t>(v));
}

void append_u64(std::string & b, uint64_t v) {
    for (size_t i = 0u; i < 8u; ++i) {
        b.push_back(static_cast<char>((v >> (8u * i)) & 0xffu));
    }
}

void append_double(std::string & b, double v) {
    if (v == 0.0) v = 0.0; // canonicalize -0.0
    uint64_t bits = 0u;
    std::memcpy(&bits, &v, sizeof(bits));
    append_u64(b, bits);
}

void append_string(std::string & b, const std::string & s) {
    append_u64(b, static_cast<uint64_t>(s.size()));
    b.append(s);
}

// Allocation-free finite/non-tiny guard for expert route-key validation.
// Shared with validate_experts(), which is declared noexcept.
bool vector_norm_guard_ok(
        const std::vector<double> & v, double min_norm) noexcept {
    if (v.empty()) return false;
    double max_abs = 0.0;
    for (double x : v) {
        if (!std::isfinite(x)) return false;
        const double ax = std::fabs(x);
        if (ax > max_abs) max_abs = ax;
    }
    if (max_abs == 0.0) return false;
    double sum = 0.0;
    for (double x : v) {
        const double s = x / max_abs;
        sum += s * s;
    }
    if (!std::isfinite(sum) || sum <= 0.0) return false;
    const double sqrt_sum = std::sqrt(sum);
    if (!std::isfinite(sqrt_sum) || sqrt_sum <= 0.0) return false;
    const double norm = max_abs * sqrt_sum;
    if (std::isfinite(norm) && norm <= min_norm) return false;
    return true;
}

std::string hash_query(const std::vector<double> & query) {
    std::string b;
    b.reserve(8u + 8u * query.size());
    append_u64(b, static_cast<uint64_t>(query.size()));
    for (double v : query) append_double(b, v);
    return sha256_hex(std::string_view(b.data(), b.size()));
}

// ---- finite / normalization guards -----------------------------------------

enum class NormStatus : uint8_t {
    Ok = 0,
    NonFinite = 1,
    Zero = 2,
};

// Scaled L2 normalization: avoids overflow/underflow in sum of squares and
// returns a finite unit vector for any finite non-tiny input.
NormStatus normalize_vector(
        const std::vector<double> & v,
        double min_norm,
        std::vector<double> & unit) {
    unit.assign(v.size(), 0.0);
    if (v.empty()) return NormStatus::Zero;
    double max_abs = 0.0;
    for (double x : v) {
        if (!std::isfinite(x)) return NormStatus::NonFinite;
        const double ax = std::fabs(x);
        if (ax > max_abs) max_abs = ax;
    }
    if (max_abs == 0.0) return NormStatus::Zero;
    double sum = 0.0;
    for (double x : v) {
        const double s = x / max_abs;
        sum += s * s;
    }
    if (!std::isfinite(sum) || sum <= 0.0) return NormStatus::NonFinite;
    const double sqrt_sum = std::sqrt(sum);
    if (!std::isfinite(sqrt_sum) || sqrt_sum <= 0.0) return NormStatus::NonFinite;
    const double norm = max_abs * sqrt_sum;
    if (std::isfinite(norm) && norm <= min_norm) return NormStatus::Zero;
    // If max_abs*sqrt_sum overflows, the mathematical norm is huge (never
    // tiny); the unit vector below is still computed safely via scaled ratios.
    for (size_t i = 0u; i < v.size(); ++i) {
        const double u = (v[i] / max_abs) / sqrt_sum;
        if (!std::isfinite(u)) return NormStatus::NonFinite;
        unit[i] = u;
    }
    return NormStatus::Ok;
}

double cosine_unit(const std::vector<double> & a, const std::vector<double> & b) {
    double dot = 0.0;
    const size_t n = std::min(a.size(), b.size());
    for (size_t i = 0u; i < n; ++i) dot += a[i] * b[i];
    if (!std::isfinite(dot)) return 0.0;
    if (dot > 1.0) dot = 1.0;
    if (dot < -1.0) dot = -1.0;
    return dot;
}

bool finite_in_range(double v, double lo, double hi) noexcept {
    return std::isfinite(v) && v >= lo && v <= hi;
}

RouterStatus fail_status(RouterStatus st, std::string * reason) noexcept {
    if (reason != nullptr) *reason = status_reason(st);
    return st;
}

} // namespace

const char * execution_class() noexcept {
    return "classical-cpu-deterministic";
}

const char * claim_notice() noexcept {
    return "CLASSICAL-CPU-DETERMINISTIC deterministic expert routing prototype; "
           "no quantum algorithm and no quantum speedup claim; synthetic tests only.";
}

const char * status_reason(RouterStatus status) noexcept {
    switch (status) {
        case RouterStatus::Ok: return "OK";
        case RouterStatus::InvalidConfig: return "NODATA:invalid-config";
        case RouterStatus::NoExperts: return "NODATA:no-experts";
        case RouterStatus::MalformedExpert: return "NODATA:malformed-expert";
        case RouterStatus::DuplicateExpertId: return "NODATA:duplicate-expert-id";
        case RouterStatus::NonFiniteExpert: return "NODATA:nonfinite-expert";
        case RouterStatus::ZeroNormRouteKey: return "NODATA:zero-norm-route-key";
        case RouterStatus::EmptyInput: return "NODATA:empty-input";
        case RouterStatus::DimensionMismatch: return "NODATA:dimension-mismatch";
        case RouterStatus::NonFiniteInput: return "NODATA:nonfinite-input";
        case RouterStatus::ZeroNormInput: return "NODATA:zero-norm-input";
        case RouterStatus::InsufficientExperts: return "NODATA:insufficient-experts";
        case RouterStatus::InsufficientCapacity: return "NODATA:insufficient-capacity";
        case RouterStatus::DuplicateRequest: return "NODATA:duplicate-request";
        case RouterStatus::UnknownRequest: return "NODATA:unknown-request";
        case RouterStatus::UnknownExpert: return "NODATA:unknown-expert";
        case RouterStatus::InvalidArgument: return "NODATA:invalid-argument";
        case RouterStatus::TamperDetected: return "NODATA:tamper-detected";
    }
    return "NODATA:unknown-router-status";
}

const char * policy_name(Policy policy) noexcept {
    switch (policy) {
        case Policy::Specialized: return "specialized";
        case Policy::Uniform: return "uniform-control";
        case Policy::RoundRobin: return "round-robin-control";
        case Policy::Static: return "static-control";
    }
    return "unknown-policy";
}

const char * overflow_policy_name(OverflowPolicy policy) noexcept {
    switch (policy) {
        case OverflowPolicy::FailClosed: return "fail-closed";
        case OverflowPolicy::Drop: return "drop";
        case OverflowPolicy::Reassign: return "reassign";
    }
    return "unknown-overflow-policy";
}

std::string sha256_hex(std::string_view data) {
    return sha256_bytes(reinterpret_cast<const uint8_t *>(data.data()), data.size());
}

// ---- validation -------------------------------------------------------------

RouterStatus validate_config(const RouterConfig & cfg, std::string * reason) noexcept {
    const uint8_t p = static_cast<uint8_t>(cfg.policy);
    const uint8_t o = static_cast<uint8_t>(cfg.overflow);
    if (p > static_cast<uint8_t>(Policy::Static) ||
        o > static_cast<uint8_t>(OverflowPolicy::Reassign)) {
        return fail_status(RouterStatus::InvalidConfig, reason);
    }
    if (cfg.top_k < 1u || cfg.top_k > kHardMaxTopK) {
        return fail_status(RouterStatus::InvalidConfig, reason);
    }
    if (cfg.min_selected_experts < 1u ||
        cfg.min_selected_experts > cfg.top_k) {
        return fail_status(RouterStatus::InvalidConfig, reason);
    }
    if (!finite_in_range(cfg.gate_weight, 0.0, kHardMaxWeight) ||
        !finite_in_range(cfg.specialization_weight, 0.0, kHardMaxWeight) ||
        !finite_in_range(cfg.load_balance_weight, 0.0, kHardMaxWeight) ||
        !finite_in_range(cfg.cost_weight, 0.0, kHardMaxWeight)) {
        return fail_status(RouterStatus::InvalidConfig, reason);
    }
    if (!finite_in_range(cfg.temperature, 0.0, 1000.0) || cfg.temperature <= 0.0) {
        return fail_status(RouterStatus::InvalidConfig, reason);
    }
    if (!finite_in_range(cfg.specialization_alpha, 0.0, 1.0) ||
        cfg.specialization_alpha <= 0.0) {
        return fail_status(RouterStatus::InvalidConfig, reason);
    }
    if (!finite_in_range(cfg.affinity_alpha, 0.0, 1.0) ||
        cfg.affinity_alpha <= 0.0) {
        return fail_status(RouterStatus::InvalidConfig, reason);
    }
    if (!finite_in_range(cfg.specialization_init, 0.0, 1.0)) {
        return fail_status(RouterStatus::InvalidConfig, reason);
    }
    if (!finite_in_range(cfg.min_norm, 0.0, 1.0) || cfg.min_norm <= 0.0) {
        return fail_status(RouterStatus::InvalidConfig, reason);
    }
    return RouterStatus::Ok;
}

RouterStatus validate_experts(
        const std::vector<ExpertDescriptor> & experts,
        double min_norm,
        std::string * reason) noexcept {
    if (experts.empty()) {
        return fail_status(RouterStatus::NoExperts, reason);
    }
    if (experts.size() > kHardMaxExperts) {
        return fail_status(RouterStatus::MalformedExpert, reason);
    }
    const double guard = (std::isfinite(min_norm) && min_norm > 0.0) ? min_norm : 1e-12;
    const uint32_t common_dim = experts[0].input_dim;
    if (common_dim == 0u || common_dim > kHardMaxInputDim) {
        return fail_status(RouterStatus::MalformedExpert, reason);
    }
    for (size_t i = 0u; i < experts.size(); ++i) {
        const ExpertDescriptor & e = experts[i];
        if (e.id.empty() || e.id.size() > kHardMaxExpertIdLength) {
            return fail_status(RouterStatus::MalformedExpert, reason);
        }
        for (size_t j = 0u; j < i; ++j) {
            if (experts[j].id == e.id) {
                return fail_status(RouterStatus::DuplicateExpertId, reason);
            }
        }
        if (e.input_dim == 0u || e.input_dim > kHardMaxInputDim ||
            e.input_dim != common_dim) {
            return fail_status(RouterStatus::MalformedExpert, reason);
        }
        if (e.output_dim == 0u || e.output_dim > kHardMaxOutputDim) {
            return fail_status(RouterStatus::MalformedExpert, reason);
        }
        if (e.capacity == 0u || e.capacity > kHardMaxCapacity) {
            return fail_status(RouterStatus::MalformedExpert, reason);
        }
        if (!std::isfinite(e.cost)) {
            return fail_status(RouterStatus::NonFiniteExpert, reason);
        }
        if (e.cost <= 0.0 || e.cost > 1.0e6) {
            return fail_status(RouterStatus::MalformedExpert, reason);
        }
        if (e.route_key.size() != static_cast<size_t>(e.input_dim)) {
            return fail_status(RouterStatus::MalformedExpert, reason);
        }
        for (double k : e.route_key) {
            if (!std::isfinite(k)) {
                return fail_status(RouterStatus::NonFiniteExpert, reason);
            }
        }
        if (!vector_norm_guard_ok(e.route_key, guard)) {
            return fail_status(RouterStatus::ZeroNormRouteKey, reason);
        }
    }
    return RouterStatus::Ok;
}

// ---- digests ----------------------------------------------------------------

std::string compute_config_digest(const RouterConfig & cfg) {
    std::string b;
    append_u32(b, kReceiptVersion);
    append_u8(b, static_cast<uint8_t>(cfg.policy));
    append_u8(b, static_cast<uint8_t>(cfg.overflow));
    append_u32(b, cfg.top_k);
    append_u32(b, cfg.min_selected_experts);
    append_bool(b, cfg.require_top_k);
    append_double(b, cfg.gate_weight);
    append_double(b, cfg.specialization_weight);
    append_double(b, cfg.load_balance_weight);
    append_double(b, cfg.cost_weight);
    append_double(b, cfg.temperature);
    append_double(b, cfg.specialization_alpha);
    append_double(b, cfg.affinity_alpha);
    append_double(b, cfg.specialization_init);
    append_double(b, cfg.min_norm);
    return sha256_hex(std::string_view(b.data(), b.size()));
}

std::string compute_experts_digest(const std::vector<ExpertDescriptor> & experts) {
    std::string b;
    append_u32(b, kReceiptVersion);
    append_u64(b, static_cast<uint64_t>(experts.size()));
    for (const ExpertDescriptor & e : experts) {
        append_string(b, e.id);
        append_u32(b, e.input_dim);
        append_u32(b, e.output_dim);
        append_u32(b, e.capacity);
        append_double(b, e.cost);
        append_u64(b, static_cast<uint64_t>(e.route_key.size()));
        for (double k : e.route_key) append_double(b, k);
        append_u32(b, e.static_rank);
        append_bool(b, e.enabled);
    }
    return sha256_hex(std::string_view(b.data(), b.size()));
}

std::string compute_route_digest(const RouteResult & r) {
    std::string b;
    append_u32(b, r.receipt_version);
    append_string(b, r.execution_class);
    append_i32(b, static_cast<int32_t>(r.status));
    append_string(b, r.reason);
    append_u64(b, r.request_id);
    append_u64(b, r.route_index);
    append_u8(b, static_cast<uint8_t>(r.policy));
    append_u8(b, static_cast<uint8_t>(r.overflow));
    append_bool(b, r.query_influenced);
    append_u32(b, r.top_k);
    append_u32(b, r.demand);
    append_u32(b, r.dropped);
    append_u32(b, r.reassigned);
    append_string(b, r.input_sha256);
    append_string(b, r.config_sha256);
    append_string(b, r.experts_sha256);

    append_u64(b, static_cast<uint64_t>(r.candidates.size()));
    for (const CandidateScore & c : r.candidates) {
        append_string(b, c.expert_id);
        append_u32(b, c.expert_index);
        append_u32(b, c.rank);
        append_double(b, c.base_gate);
        append_double(b, c.specialization_bonus);
        append_double(b, c.load_penalty);
        append_double(b, c.cost_penalty);
        append_double(b, c.adjusted_score);
        append_bool(b, c.selected);
        append_bool(b, c.reassigned);
        append_bool(b, c.dropped);
        append_bool(b, c.capacity_blocked);
    }

    append_u64(b, static_cast<uint64_t>(r.assignments.size()));
    for (const ExpertAssignment & a : r.assignments) {
        append_string(b, a.expert_id);
        append_u32(b, a.expert_index);
        append_u32(b, a.units);
        append_u32(b, a.gate_rank);
        append_bool(b, a.reassigned);
        append_double(b, a.gate_score);
        append_double(b, a.adjusted_score);
        append_double(b, a.weight);
        append_u32(b, a.queue_after);
    }
    return sha256_hex(std::string_view(b.data(), b.size()));
}

bool verify_route_digest(const RouteResult & result) {
    if (result.receipt_digest.size() != 64u) return false;
    const std::string expected = compute_route_digest(result);
    if (expected.size() != result.receipt_digest.size()) return false;
    unsigned char diff = 0u;
    for (size_t i = 0u; i < expected.size(); ++i) {
        diff |= static_cast<unsigned char>(
            static_cast<unsigned char>(expected[i]) ^
            static_cast<unsigned char>(result.receipt_digest[i]));
    }
    return diff == 0u;
}

// ---- ExpertRouter -----------------------------------------------------------

ExpertRouter::ExpertRouter(
        std::vector<ExpertDescriptor> experts,
        RouterConfig config)
    : experts_(std::move(experts)), config_(config) {
    states_.resize(experts_.size());
    for (size_t i = 0u; i < experts_.size(); ++i) {
        states_[i].id = experts_[i].id;
        states_[i].capacity = experts_[i].capacity;
        states_[i].specialization_ema = config_.specialization_init;
    }
    pending_.assign(experts_.size(), {});
}

RouterStatus ExpertRouter::configure(
        std::vector<ExpertDescriptor> experts,
        RouterConfig config,
        std::string * reason) {
    RouterStatus st = validate_config(config, reason);
    if (st != RouterStatus::Ok) return st;
    st = validate_experts(experts, config.min_norm, reason);
    if (st != RouterStatus::Ok) return st;

    experts_ = std::move(experts);
    config_ = config;
    reset_state();
    if (reason != nullptr) *reason = status_reason(RouterStatus::Ok);
    return RouterStatus::Ok;
}

RouterStatus ExpertRouter::set_config(
        const RouterConfig & config, std::string * reason) {
    const RouterStatus st = validate_config(config, reason);
    if (st != RouterStatus::Ok) return st;
    // Existing expert route-key validity can change if min_norm moved.
    const RouterStatus est = validate_experts(experts_, config.min_norm, reason);
    if (est != RouterStatus::Ok) return est;
    config_ = config;
    if (reason != nullptr) *reason = status_reason(RouterStatus::Ok);
    return RouterStatus::Ok;
}

RouterStatus ExpertRouter::set_policy(Policy policy, std::string * reason) {
    RouterConfig next = config_;
    next.policy = policy;
    return set_config(next, reason);
}

void ExpertRouter::reset_state() {
    states_.assign(experts_.size(), ExpertState{});
    for (size_t i = 0u; i < experts_.size(); ++i) {
        states_[i].id = experts_[i].id;
        states_[i].capacity = experts_[i].capacity;
        states_[i].specialization_ema = config_.specialization_init;
    }
    pending_.assign(experts_.size(), {});
    successful_routes_ = 0u;
    failed_routes_ = 0u;
}

RouteResult ExpertRouter::route(const RouteRequest & request) {
    RouteResult result;
    result.policy = config_.policy;
    result.overflow = config_.overflow;
    result.top_k = config_.top_k;
    result.demand = request.demand;
    result.request_id = request.request_id;
    result.input_sha256 = hash_query(request.query);
    result.config_sha256 = compute_config_digest(config_);
    result.experts_sha256 = compute_experts_digest(experts_);

    auto fail = [&](RouterStatus st) {
        result.status = st;
        result.reason = status_reason(st);
        result.assignments.clear();
        result.route_index = 0u;
        result.receipt_digest = compute_route_digest(result);
        ++failed_routes_;
        return result;
    };

    RouterStatus st = validate_config(config_, nullptr);
    if (st != RouterStatus::Ok) return fail(st);
    st = validate_experts(experts_, config_.min_norm, nullptr);
    if (st != RouterStatus::Ok) return fail(st);

    if (request.request_id == 0u) {
        return fail(RouterStatus::InvalidArgument);
    }
    if (request.demand == 0u || request.demand > kHardMaxCapacity) {
        return fail(RouterStatus::InvalidArgument);
    }
    if (request.query.empty()) {
        return fail(RouterStatus::EmptyInput);
    }
    if (request.query.size() != static_cast<size_t>(experts_[0].input_dim)) {
        return fail(RouterStatus::DimensionMismatch);
    }

    std::vector<double> unit_query;
    const NormStatus qns =
        normalize_vector(request.query, config_.min_norm, unit_query);
    if (qns == NormStatus::NonFinite) return fail(RouterStatus::NonFiniteInput);
    if (qns == NormStatus::Zero) return fail(RouterStatus::ZeroNormInput);

    // Duplicate pending request ids are rejected before any capacity mutation.
    for (const auto & per_expert : pending_) {
        for (const PendingAssignment & p : per_expert) {
            if (p.request_id == request.request_id) {
                return fail(RouterStatus::DuplicateRequest);
            }
        }
    }

    const size_t n_experts = experts_.size();
    uint64_t total_assigned = 0u;
    for (const ExpertState & s : states_) total_assigned += s.assigned_total;

    // Per-expert validation ensures route keys are valid and normalized.
    std::vector<double> unit_key;
    std::vector<CandidateScore> ranked;
    ranked.reserve(n_experts);
    for (size_t i = 0u; i < n_experts; ++i) {
        const ExpertDescriptor & e = experts_[i];
        if (!e.enabled) continue;

        const NormStatus kns = normalize_vector(e.route_key, config_.min_norm, unit_key);
        if (kns == NormStatus::NonFinite) return fail(RouterStatus::NonFiniteExpert);
        if (kns == NormStatus::Zero) return fail(RouterStatus::ZeroNormRouteKey);

        const ExpertState & es = states_[i];
        const double base = cosine_unit(unit_query, unit_key);

        CandidateScore c;
        c.expert_id = e.id;
        c.expert_index = static_cast<uint32_t>(i);
        c.base_gate = base;

        if (config_.policy == Policy::Specialized) {
            const double occupancy =
                static_cast<double>(es.queued_units) / static_cast<double>(e.capacity);
            const double share =
                total_assigned > 0u
                    ? static_cast<double>(es.assigned_total) /
                          static_cast<double>(total_assigned)
                    : 0.0;
            const double load_penalty =
                config_.load_balance_weight * (0.5 * occupancy + 0.5 * share);
            const double cost_penalty =
                config_.cost_weight * std::log(e.cost);
            const double spec_bonus =
                config_.specialization_weight * (2.0 * es.specialization_ema - 1.0);
            const double adjusted =
                config_.gate_weight * base + spec_bonus - load_penalty - cost_penalty;
            if (!std::isfinite(adjusted) || !std::isfinite(load_penalty) ||
                !std::isfinite(cost_penalty) || !std::isfinite(spec_bonus)) {
                return fail(RouterStatus::NonFiniteInput);
            }
            c.specialization_bonus = spec_bonus;
            c.load_penalty = load_penalty;
            c.cost_penalty = cost_penalty;
            c.adjusted_score = adjusted;
        } else {
            // Matched query-blind controls: base cosine is kept for telemetry,
            // but selection ignores query, history, cost and load terms.
            c.adjusted_score = 0.0;
        }
        ranked.push_back(c);
    }

    if (ranked.size() < static_cast<size_t>(config_.top_k)) {
        result.candidates = ranked;
        return fail(RouterStatus::InsufficientExperts);
    }

    // Deterministic policy ordering.
    if (config_.policy == Policy::Specialized) {
        std::sort(ranked.begin(), ranked.end(),
                  [&](const CandidateScore & a, const CandidateScore & b) {
                      if (a.adjusted_score != b.adjusted_score) {
                          return a.adjusted_score > b.adjusted_score;
                      }
                      if (a.base_gate != b.base_gate) {
                          return a.base_gate > b.base_gate;
                      }
                      const double ca = experts_[a.expert_index].cost;
                      const double cb = experts_[b.expert_index].cost;
                      if (ca != cb) return ca < cb;
                      if (a.expert_id != b.expert_id) return a.expert_id < b.expert_id;
                      return a.expert_index < b.expert_index;
                  });
    } else if (config_.policy == Policy::Static) {
        std::sort(ranked.begin(), ranked.end(),
                  [&](const CandidateScore & a, const CandidateScore & b) {
                      const uint32_t ra = experts_[a.expert_index].static_rank;
                      const uint32_t rb = experts_[b.expert_index].static_rank;
                      if (ra != rb) return ra < rb;
                      if (a.expert_id != b.expert_id) return a.expert_id < b.expert_id;
                      return a.expert_index < b.expert_index;
                  });
    } else if (config_.policy == Policy::Uniform) {
        std::sort(ranked.begin(), ranked.end(),
                  [](const CandidateScore & a, const CandidateScore & b) {
                      return a.expert_index < b.expert_index;
                  });
    } else { // RoundRobin: rotate starting expert by successful route count.
        std::sort(ranked.begin(), ranked.end(),
                  [](const CandidateScore & a, const CandidateScore & b) {
                      return a.expert_index < b.expert_index;
                  });
        const size_t n = ranked.size();
        const size_t start = static_cast<size_t>(successful_routes_ % n);
        if (start != 0u) {
            std::rotate(ranked.begin(), ranked.begin() + start, ranked.end());
        }
    }
    for (size_t r = 0u; r < ranked.size(); ++r) {
        ranked[r].rank = static_cast<uint32_t>(r + 1u);
    }

    // Capacity / overflow selection. No state mutations until commit.
    const uint32_t required =
        config_.require_top_k ? config_.top_k : config_.min_selected_experts;
    std::vector<size_t> chosen;
    std::vector<uint32_t> dropped_experts;
    chosen.reserve(config_.top_k);

    auto available_units = [&](uint32_t expert_index) -> uint32_t {
        const uint32_t queued = states_[expert_index].queued_units;
        const uint32_t cap = experts_[expert_index].capacity;
        return queued >= cap ? 0u : (cap - queued);
    };

    if (config_.overflow == OverflowPolicy::FailClosed) {
        for (uint32_t r = 0u; r < config_.top_k; ++r) {
            const uint32_t ei = ranked[r].expert_index;
            if (available_units(ei) < request.demand) {
                ranked[r].capacity_blocked = true;
                result.candidates = ranked;
                return fail(RouterStatus::InsufficientCapacity);
            }
            chosen.push_back(static_cast<size_t>(r));
        }
    } else if (config_.overflow == OverflowPolicy::Drop) {
        for (uint32_t r = 0u; r < config_.top_k; ++r) {
            const uint32_t ei = ranked[r].expert_index;
            if (available_units(ei) < request.demand) {
                ranked[r].capacity_blocked = true;
                ranked[r].dropped = true;
                dropped_experts.push_back(ei);
            } else {
                chosen.push_back(static_cast<size_t>(r));
            }
        }
        if (chosen.size() < static_cast<size_t>(required)) {
            result.candidates = ranked;
            return fail(RouterStatus::InsufficientCapacity);
        }
    } else { // Reassign
        for (uint32_t r = 0u;
             r < static_cast<uint32_t>(ranked.size()) &&
             chosen.size() < static_cast<size_t>(config_.top_k);
             ++r) {
            const uint32_t ei = ranked[r].expert_index;
            if (available_units(ei) < request.demand) {
                ranked[r].capacity_blocked = true;
                continue;
            }
            if (r >= config_.top_k) ranked[r].reassigned = true;
            chosen.push_back(static_cast<size_t>(r));
        }
        if (chosen.size() < static_cast<size_t>(required)) {
            result.candidates = ranked;
            return fail(RouterStatus::InsufficientCapacity);
        }
    }

    // Gating weights over admitted assignments.
    std::vector<double> weights(chosen.size(), 0.0);
    if (config_.policy == Policy::Specialized) {
        double max_score = -std::numeric_limits<double>::infinity();
        for (size_t ci : chosen) {
            if (ranked[ci].adjusted_score > max_score) {
                max_score = ranked[ci].adjusted_score;
            }
        }
        double sum = 0.0;
        for (size_t j = 0u; j < chosen.size(); ++j) {
            const double x = (ranked[chosen[j]].adjusted_score - max_score) /
                             config_.temperature;
            const double e = x < -700.0 ? 0.0 : std::exp(x);
            weights[j] = e;
            sum += e;
        }
        if (!std::isfinite(sum) || sum <= 0.0) {
            result.candidates = ranked;
            return fail(RouterStatus::NonFiniteInput);
        }
        for (double & w : weights) {
            w /= sum;
            if (!std::isfinite(w)) {
                result.candidates = ranked;
                return fail(RouterStatus::NonFiniteInput);
            }
        }
    } else {
        const double equal = 1.0 / static_cast<double>(chosen.size());
        for (double & w : weights) w = equal;
    }

    // Commit all selected assignments atomically.
    const uint64_t next_route_index = successful_routes_ + 1u;
    uint32_t reassigned_count = 0u;
    result.assignments.clear();
    result.assignments.reserve(chosen.size());
    for (size_t j = 0u; j < chosen.size(); ++j) {
        const size_t ci = chosen[j];
        const CandidateScore & c = ranked[ci];
        ranked[ci].selected = true;
        const uint32_t ei = c.expert_index;
        ExpertState & es = states_[ei];
        es.queued_units += request.demand;
        es.assigned_total += 1u;
        es.last_request_id = request.request_id;
        const double observed_affinity = 0.5 * (c.base_gate + 1.0);
        es.affinity_ema =
            (1.0 - config_.affinity_alpha) * es.affinity_ema +
            config_.affinity_alpha * observed_affinity;
        if (c.reassigned) {
            es.reassigned_total += 1u;
            ++reassigned_count;
        }

        ExpertAssignment a;
        a.expert_id = c.expert_id;
        a.expert_index = ei;
        a.units = request.demand;
        a.gate_rank = c.rank;
        a.reassigned = c.reassigned;
        a.gate_score = c.base_gate;
        a.adjusted_score = c.adjusted_score;
        a.weight = weights[j];
        a.queue_after = es.queued_units;
        result.assignments.push_back(a);

        PendingAssignment pa;
        pa.request_id = request.request_id;
        pa.units = request.demand;
        pending_[ei].push_back(pa);
    }
    for (uint32_t ei : dropped_experts) {
        states_[ei].dropped_total += 1u;
    }

    successful_routes_ = next_route_index;
    result.status = RouterStatus::Ok;
    result.reason = status_reason(RouterStatus::Ok);
    result.route_index = next_route_index;
    result.query_influenced = (config_.policy == Policy::Specialized);
    result.dropped = static_cast<uint32_t>(dropped_experts.size());
    result.reassigned = reassigned_count;
    result.candidates = ranked;
    result.receipt_digest = compute_route_digest(result);
    return result;
}

RouterStatus ExpertRouter::complete(uint64_t request_id) {
    if (request_id == 0u) return RouterStatus::InvalidArgument;
    bool found = false;
    for (size_t ei = 0u; ei < pending_.size(); ++ei) {
        auto & vec = pending_[ei];
        for (auto it = vec.begin(); it != vec.end();) {
            if (it->request_id == request_id) {
                const uint32_t units = it->units;
                ExpertState & es = states_[ei];
                if (es.queued_units >= units) {
                    es.queued_units -= units;
                } else {
                    es.queued_units = 0u;
                }
                es.completed_units += units;
                it = vec.erase(it);
                found = true;
            } else {
                ++it;
            }
        }
    }
    return found ? RouterStatus::Ok : RouterStatus::UnknownRequest;
}

RouterStatus ExpertRouter::observe_outcome_at(uint32_t expert_index, double quality) {
    if (expert_index >= states_.size()) {
        return RouterStatus::UnknownExpert;
    }
    if (!std::isfinite(quality)) {
        return RouterStatus::NonFiniteInput;
    }
    if (quality < 0.0 || quality > 1.0) {
        return RouterStatus::InvalidArgument;
    }
    ExpertState & es = states_[expert_index];
    const double alpha = config_.specialization_alpha;
    double next = (1.0 - alpha) * es.specialization_ema + alpha * quality;
    if (!std::isfinite(next)) next = es.specialization_ema;
    if (next < 0.0) next = 0.0;
    if (next > 1.0) next = 1.0;
    es.specialization_ema = next;
    es.feedback_count += 1u;
    return RouterStatus::Ok;
}

RouterStatus ExpertRouter::observe_outcome(
        const std::string & expert_id, double quality) {
    for (size_t i = 0u; i < experts_.size(); ++i) {
        if (experts_[i].id == expert_id) {
            return observe_outcome_at(static_cast<uint32_t>(i), quality);
        }
    }
    return RouterStatus::UnknownExpert;
}

std::vector<ExpertState> ExpertRouter::expert_states() const {
    return states_;
}

uint32_t ExpertRouter::pending_request_count() const noexcept {
    // Count each request id once at its first expert occurrence. Allocation-free
    // so the noexcept contract is honest.
    uint32_t count = 0u;
    for (size_t ei = 0u; ei < pending_.size(); ++ei) {
        for (const PendingAssignment & p : pending_[ei]) {
            bool seen_earlier = false;
            for (size_t j = 0u; j < ei && !seen_earlier; ++j) {
                for (const PendingAssignment & q : pending_[j]) {
                    if (q.request_id == p.request_id) {
                        seen_earlier = true;
                        break;
                    }
                }
            }
            if (!seen_earlier) ++count;
        }
    }
    return count;
}

uint32_t ExpertRouter::total_queued_units() const noexcept {
    uint64_t total = 0u;
    for (const ExpertState & s : states_) {
        total += s.queued_units;
    }
    if (total > std::numeric_limits<uint32_t>::max()) {
        return std::numeric_limits<uint32_t>::max();
    }
    return static_cast<uint32_t>(total);
}

} // namespace expert
} // namespace cyber_llama
