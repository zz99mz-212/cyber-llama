// Clean-room deterministic activation/head/token/expert pruning prototype
// (R154). Classical CPU scalar logic only; no quantum algorithm, no runtime
// RNG, no wall-clock dependence. See
// include/cyber_llama/activation_pruning.hpp for the contract.

#include "cyber_llama/activation_pruning.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <unordered_set>

namespace cyber_llama {
namespace activation_pruning {

namespace {

inline bool finite(double v) noexcept {
    return std::isfinite(v);
}

// ---- self-contained FIPS 180-4 SHA-256 (clean-room), lowercase hex --------

class Sha256 {
public:
    Sha256() { reset(); }

    void update(const uint8_t * data, size_t len) noexcept {
        if (data == nullptr || len == 0) return;
        total_bytes_ += static_cast<uint64_t>(len);
        size_t offset = 0;
        if (buffer_len_ > 0) {
            const size_t need = 64u - buffer_len_;
            const size_t take = len < need ? len : need;
            std::memcpy(buffer_ + buffer_len_, data, take);
            buffer_len_ += take;
            offset += take;
            if (buffer_len_ == 64u) {
                transform(buffer_);
                buffer_len_ = 0;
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

    void final(uint8_t out[32]) noexcept {
        const uint64_t bit_len = total_bytes_ * 8u;
        buffer_[buffer_len_++] = 0x80u;
        if (buffer_len_ > 56u) {
            while (buffer_len_ < 64u) buffer_[buffer_len_++] = 0u;
            transform(buffer_);
            buffer_len_ = 0u;
        }
        while (buffer_len_ < 56u) buffer_[buffer_len_++] = 0u;
        uint8_t len_be[8];
        for (size_t i = 0; i < 8u; ++i) {
            len_be[7u - i] = static_cast<uint8_t>((bit_len >> (8u * i)) & 0xffu);
        }
        std::memcpy(buffer_ + 56u, len_be, 8u);
        transform(buffer_);
        buffer_len_ = 0;
        for (size_t i = 0; i < 8u; ++i) {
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
        total_bytes_ = 0;
        buffer_len_ = 0;
        std::memset(buffer_, 0, sizeof(buffer_));
    }

    void transform(const uint8_t block[64]) noexcept {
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
        for (size_t i = 0; i < 16u; ++i) {
            w[i] = (static_cast<uint32_t>(block[4u * i]) << 24) |
                   (static_cast<uint32_t>(block[4u * i + 1u]) << 16) |
                   (static_cast<uint32_t>(block[4u * i + 2u]) << 8) |
                   static_cast<uint32_t>(block[4u * i + 3u]);
        }
        for (size_t i = 16u; i < 64u; ++i) {
            const uint32_t s0 = rotr(w[i - 15u], 7u) ^ rotr(w[i - 15u], 18u) ^ (w[i - 15u] >> 3u);
            const uint32_t s1 = rotr(w[i - 2u], 17u) ^ rotr(w[i - 2u], 19u) ^ (w[i - 2u] >> 10u);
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

        for (size_t i = 0; i < 64u; ++i) {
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

std::string sha256_hex(const std::string & text) noexcept {
    Sha256 h;
    h.update(reinterpret_cast<const uint8_t *>(text.data()), text.size());
    uint8_t digest[32];
    h.final(digest);
    static const char kHex[] = "0123456789abcdef";
    std::string out;
    out.resize(64u);
    for (size_t i = 0; i < 32u; ++i) {
        out[2u * i] = kHex[(digest[i] >> 4) & 0x0fu];
        out[2u * i + 1u] = kHex[digest[i] & 0x0fu];
    }
    return out;
}

// ---- canonical encoding helpers (fixed-width hex, endian-independent) ------

void append_u32(std::string & out, uint32_t v) {
    static const char kHex[] = "0123456789abcdef";
    for (int i = 7; i >= 0; --i) {
        out.push_back(kHex[(v >> (4 * i)) & 0x0fu]);
    }
}

void append_u64(std::string & out, uint64_t v) {
    static const char kHex[] = "0123456789abcdef";
    for (int i = 15; i >= 0; --i) {
        out.push_back(kHex[(v >> (4 * i)) & 0x0fu]);
    }
}

void append_double(std::string & out, double v) {
    uint64_t bits = 0;
    std::memcpy(&bits, &v, sizeof(bits));
    append_u64(out, bits);
}

void append_bool(std::string & out, bool v) {
    out.push_back(v ? '1' : '0');
}

void append_string(std::string & out, const std::string & v) {
    append_u64(out, static_cast<uint64_t>(v.size()));
    out.push_back(':');
    out += v;
    out.push_back(';');
}

uint64_t splitmix64(uint64_t x) noexcept {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

uint64_t control_hash(uint64_t seed, Axis axis, uint32_t layer, uint32_t hop,
                      uint32_t index) noexcept {
    uint64_t x = seed;
    x ^= (static_cast<uint64_t>(static_cast<uint8_t>(axis)) + 0x9E3779B97F4A7C15ULL) *
         0xBF58476D1CE4E5B9ULL;
    x ^= (static_cast<uint64_t>(layer) + 0x94D049BB133111EBULL) *
         0xBF58476D1CE4E5B9ULL;
    x ^= static_cast<uint64_t>(hop) + 0x632BE59BD9B4E019ULL;
    x ^= static_cast<uint64_t>(index) + 0xD6E8FEB86659FD93ULL;
    return splitmix64(x);
}

std::string canonical_config(const PruningConfig & cfg) {
    std::string s;
    s.reserve(256u + cfg.budget_schedule.size() * 24u);
    s += "activation_pruning.config.v1|";
    append_u32(s, static_cast<uint32_t>(cfg.policy));
    append_u32(s, cfg.budget);
    append_u32(s, cfg.min_active);
    append_double(s, cfg.min_coverage_ratio);
    append_double(s, cfg.attention_weight);
    append_double(s, cfg.score_weight);
    append_double(s, cfg.variance_weight);
    append_double(s, cfg.entropy_weight);
    append_u64(s, cfg.control_seed);

    std::vector<BudgetScheduleEntry> schedule = cfg.budget_schedule;
    std::sort(schedule.begin(), schedule.end(),
              [](const BudgetScheduleEntry & a, const BudgetScheduleEntry & b) {
                  if (a.layer != b.layer) return a.layer < b.layer;
                  if (a.hop != b.hop) return a.hop < b.hop;
                  return a.budget < b.budget;
              });
    append_u64(s, static_cast<uint64_t>(schedule.size()));
    for (const auto & e : schedule) {
        append_u32(s, e.layer);
        append_u32(s, e.hop);
        append_u32(s, e.budget);
    }
    return s;
}

std::string canonical_input(const PruneRequest & req) {
    std::string s;
    s.reserve(128u + req.items.size() * 96u);
    s += "activation_pruning.input.v1|";
    append_u32(s, static_cast<uint32_t>(req.axis));
    append_u32(s, req.layer);
    append_u32(s, req.hop);
    append_u64(s, static_cast<uint64_t>(req.items.size()));
    for (const auto & it : req.items) {
        append_u32(s, it.index);
        append_double(s, it.score);
        append_double(s, it.variance);
        append_double(s, it.entropy);
        append_double(s, it.attention);
        append_bool(s, it.pinned);
        append_bool(s, it.prior_mask);
        append_u32(s, it.layer);
        append_u32(s, it.hop);
    }
    return s;
}

std::string canonical_mask(const PruneResult & r) {
    std::string s;
    s.reserve(128u + r.mask.size() * 8u);
    s += "activation_pruning.mask.v1|";
    append_u32(s, static_cast<uint32_t>(r.axis));
    append_u32(s, r.layer);
    append_u32(s, r.hop);
    append_u32(s, r.total_count);
    append_u64(s, static_cast<uint64_t>(r.mask.size()));
    for (uint8_t b : r.mask) {
        append_u32(s, static_cast<uint32_t>(b));
    }
    return s;
}

std::string canonical_receipt(const PruneResult & r) {
    std::string s;
    s.reserve(512u + r.selected_indices.size() * 8u);
    s += "activation_pruning.receipt.v1|";
    append_u32(s, r.receipt_version);
    append_string(s, r.execution_class);
    append_u32(s, static_cast<uint32_t>(static_cast<int32_t>(r.status)));
    append_string(s, r.reason);
    append_u32(s, static_cast<uint32_t>(r.policy));
    append_u32(s, static_cast<uint32_t>(r.axis));
    append_u32(s, r.layer);
    append_u32(s, r.hop);
    append_u32(s, r.total_count);
    append_u32(s, r.selectable_count);
    append_u32(s, r.active_count);
    append_u32(s, r.budget);
    append_u32(s, r.min_required);
    append_u32(s, r.pinned_count);
    append_bool(s, r.budget_enforced);
    append_double(s, r.active_fraction);
    append_double(s, r.compute_reduction);
    append_string(s, r.input_sha256);
    append_string(s, r.config_sha256);
    append_string(s, r.mask_sha256);
    append_u64(s, static_cast<uint64_t>(r.selected_indices.size()));
    for (uint32_t idx : r.selected_indices) {
        append_u32(s, idx);
    }
    return s;
}

std::string compute_mask_sha(const PruneResult & r) {
    return sha256_hex(canonical_mask(r));
}

std::string compute_receipt_sha(const PruneResult & r) {
    return sha256_hex(canonical_receipt(r));
}

void finalize_receipt(PruneResult & r) {
    r.mask_sha256 = compute_mask_sha(r);
    r.receipt_sha256 = compute_receipt_sha(r);
}

bool policy_valid(Policy policy) noexcept {
    return static_cast<uint32_t>(policy) <= static_cast<uint32_t>(Policy::DenseControl);
}

bool axis_valid(Axis axis) noexcept {
    return static_cast<uint32_t>(axis) <= static_cast<uint32_t>(Axis::Expert);
}

bool compute_ranking_key(Policy policy, const PruningConfig & cfg,
                         const ActivationItem & item, double * out_key) noexcept {
    double key = 0.0;
    switch (policy) {
        case Policy::TopK:
            key = item.score;
            break;
        case Policy::Magnitude:
            key = std::fabs(item.score);
            break;
        case Policy::Entropy:
            key = item.entropy;
            break;
        case Policy::AttentionSalience: {
            const double positive_score = item.score > 0.0 ? item.score : 0.0;
            const double t_att = cfg.attention_weight * item.attention;
            const double t_score = cfg.score_weight * positive_score;
            const double t_var = cfg.variance_weight * item.variance;
            const double t_ent = cfg.entropy_weight * item.entropy;
            if (!finite(t_att) || !finite(t_score) || !finite(t_var) || !finite(t_ent)) {
                return false;
            }
            key = t_att + t_score + t_var + t_ent;
            if (!finite(key)) return false;
            break;
        }
        default:
            // Controls do not use a salience key.
            key = 0.0;
            break;
    }
    if (!finite(key)) return false;
    *out_key = key;
    return true;
}

struct Candidate {
    uint32_t pos = 0;
    uint32_t index = 0;
    double key = 0.0;
    uint64_t hash = 0;
};

} // namespace

// ---- public descriptive helpers -------------------------------------------

const char * execution_class() noexcept {
    return "classical-cpu-deterministic";
}

const char * claim_notice() noexcept {
    return "synthetic-policy-prototype; classical CPU scalar only; no quantum "
           "speedup claim; no live accuracy or throughput claim";
}

const char * axis_name(Axis axis) noexcept {
    switch (axis) {
        case Axis::Head: return "head";
        case Axis::Token: return "token";
        case Axis::Expert: return "expert";
    }
    return "unknown";
}

const char * policy_name(Policy policy) noexcept {
    switch (policy) {
        case Policy::TopK: return "top-k";
        case Policy::Magnitude: return "magnitude";
        case Policy::Entropy: return "entropy";
        case Policy::AttentionSalience: return "attention-salience";
        case Policy::RandomControl: return "random-control";
        case Policy::DenseControl: return "dense-control";
    }
    return "unknown";
}

bool policy_is_control(Policy policy) noexcept {
    return policy == Policy::RandomControl || policy == Policy::DenseControl;
}

const char * status_name(Status status) noexcept {
    switch (status) {
        case Status::Ok: return "Ok";
        case Status::InvalidConfig: return "InvalidConfig";
        case Status::InvalidArgument: return "InvalidArgument";
        case Status::EmptyGroup: return "EmptyGroup";
        case Status::ShapeMismatch: return "ShapeMismatch";
        case Status::DuplicateIndex: return "DuplicateIndex";
        case Status::NonFinite: return "NonFinite";
        case Status::OutOfRange: return "OutOfRange";
        case Status::ZeroSupport: return "ZeroSupport";
        case Status::ScheduleMissing: return "ScheduleMissing";
        case Status::InconsistentMask: return "InconsistentMask";
        case Status::OverBudget: return "OverBudget";
        case Status::CoverageUnmet: return "CoverageUnmet";
        case Status::TamperDetected: return "TamperDetected";
    }
    return "Unknown";
}

const char * status_reason(Status status) noexcept {
    switch (status) {
        case Status::Ok: return "OK";
        case Status::InvalidConfig: return "NODATA:invalid-config";
        case Status::InvalidArgument: return "NODATA:invalid-argument";
        case Status::EmptyGroup: return "NODATA:empty-group";
        case Status::ShapeMismatch: return "NODATA:shape-mismatch";
        case Status::DuplicateIndex: return "NODATA:duplicate-index";
        case Status::NonFinite: return "NODATA:non-finite";
        case Status::OutOfRange: return "NODATA:out-of-range";
        case Status::ZeroSupport: return "NODATA:zero-support";
        case Status::ScheduleMissing: return "NODATA:schedule-missing";
        case Status::InconsistentMask: return "NODATA:inconsistent-mask";
        case Status::OverBudget: return "RED:over-budget";
        case Status::CoverageUnmet: return "RED:coverage-unmet";
        case Status::TamperDetected: return "RED:tamper";
    }
    return "NODATA:unknown";
}

bool status_is_error(Status status) noexcept {
    return status != Status::Ok;
}

bool reason_is_nodata(Status status) noexcept {
    if (status == Status::Ok) return false;
    return !reason_is_red(status);
}

bool reason_is_red(Status status) noexcept {
    return status == Status::OverBudget || status == Status::CoverageUnmet ||
           status == Status::TamperDetected;
}

// ---- validation / budget resolution ---------------------------------------

Status validate_config(const PruningConfig & cfg, std::string * reason) noexcept {
    auto fail = [&](Status st) -> Status {
        if (reason != nullptr) *reason = status_reason(st);
        return st;
    };

    if (!policy_valid(cfg.policy)) return fail(Status::InvalidConfig);

    if (!finite(cfg.attention_weight) || !finite(cfg.score_weight) ||
        !finite(cfg.variance_weight) || !finite(cfg.entropy_weight) ||
        !finite(cfg.min_coverage_ratio)) {
        return fail(Status::NonFinite);
    }
    if (cfg.attention_weight < 0.0 || cfg.score_weight < 0.0 ||
        cfg.variance_weight < 0.0 || cfg.entropy_weight < 0.0) {
        return fail(Status::OutOfRange);
    }
    const double weight_sum = cfg.attention_weight + cfg.score_weight +
                              cfg.variance_weight + cfg.entropy_weight;
    if (!finite(weight_sum)) return fail(Status::NonFinite);
    if (!(weight_sum > 0.0)) return fail(Status::InvalidConfig);

    if (cfg.min_coverage_ratio < 0.0 || cfg.min_coverage_ratio > 1.0) {
        return fail(Status::OutOfRange);
    }
    if (cfg.min_active > kHardMaxItems) return fail(Status::OutOfRange);

    if (cfg.budget > kHardMaxBudget) return fail(Status::OutOfRange);
    if (cfg.budget_schedule.empty()) {
        if (cfg.policy != Policy::DenseControl && cfg.budget == 0) {
            return fail(Status::InvalidConfig);
        }
    } else {
        if (cfg.budget_schedule.size() > kHardMaxSchedule) {
            return fail(Status::OutOfRange);
        }
        std::vector<uint64_t> keys;
        keys.reserve(cfg.budget_schedule.size());
        for (const auto & e : cfg.budget_schedule) {
            if (e.layer > kHardMaxLayer || e.hop > kHardMaxHop) {
                return fail(Status::OutOfRange);
            }
            if (e.budget == 0) return fail(Status::InvalidConfig);
            if (e.budget > kHardMaxBudget) return fail(Status::OutOfRange);
            keys.push_back((static_cast<uint64_t>(e.layer) << 32) |
                           static_cast<uint64_t>(e.hop));
        }
        std::sort(keys.begin(), keys.end());
        for (size_t i = 1; i < keys.size(); ++i) {
            if (keys[i] == keys[i - 1]) return fail(Status::InvalidConfig);
        }
    }

    if (reason != nullptr) *reason = "OK";
    return Status::Ok;
}

Status resolve_budget(const PruningConfig & cfg, uint32_t layer, uint32_t hop,
                      uint32_t * out_budget, std::string * reason) noexcept {
    auto fail = [&](Status st) -> Status {
        if (reason != nullptr) *reason = status_reason(st);
        return st;
    };
    if (out_budget == nullptr) return fail(Status::InvalidArgument);
    const Status vc = validate_config(cfg, reason);
    if (vc != Status::Ok) return vc;
    if (layer > kHardMaxLayer || hop > kHardMaxHop) return fail(Status::OutOfRange);
    if (cfg.budget_schedule.empty()) {
        *out_budget = cfg.budget;
        if (reason != nullptr) *reason = "OK";
        return Status::Ok;
    }
    for (const auto & e : cfg.budget_schedule) {
        if (e.layer == layer && e.hop == hop) {
            *out_budget = e.budget;
            if (reason != nullptr) *reason = "OK";
            return Status::Ok;
        }
    }
    return fail(Status::ScheduleMissing);
}

Status min_required_active(const PruningConfig & cfg, uint32_t total_count,
                           uint32_t * out_min, std::string * reason) noexcept {
    auto fail = [&](Status st) -> Status {
        if (reason != nullptr) *reason = status_reason(st);
        return st;
    };
    if (out_min == nullptr) return fail(Status::InvalidArgument);
    if (!finite(cfg.min_coverage_ratio)) return fail(Status::NonFinite);
    if (cfg.min_coverage_ratio < 0.0 || cfg.min_coverage_ratio > 1.0) {
        return fail(Status::OutOfRange);
    }
    if (cfg.min_active > kHardMaxItems || total_count > kHardMaxItems) {
        return fail(Status::OutOfRange);
    }
    const double scaled = cfg.min_coverage_ratio * static_cast<double>(total_count);
    if (!finite(scaled)) return fail(Status::NonFinite);
    uint64_t cover = 0;
    if (scaled > 0.0) {
        const double c = std::ceil(scaled);
        if (!finite(c) || c < 0.0 || c > static_cast<double>(kHardMaxItems)) {
            return fail(Status::NonFinite);
        }
        cover = static_cast<uint64_t>(c);
    }
    const uint64_t min_count = std::max<uint64_t>(cfg.min_active, cover);
    if (min_count > total_count) return fail(Status::CoverageUnmet);
    *out_min = static_cast<uint32_t>(min_count);
    if (reason != nullptr) *reason = "OK";
    return Status::Ok;
}

// ---- deterministic core ---------------------------------------------------

PruneResult prune(const PruningConfig & cfg, const PruneRequest & request) noexcept {
    PruneResult r;
    r.receipt_version = kReceiptVersion;
    r.execution_class = execution_class();
    r.policy = cfg.policy;
    r.axis = request.axis;
    r.layer = request.layer;
    r.hop = request.hop;
    r.total_count = request.items.size() <= kHardMaxItems
                        ? static_cast<uint32_t>(request.items.size())
                        : 0u;
    r.config_sha256 = sha256_hex(canonical_config(cfg));
    r.input_sha256 = sha256_hex(canonical_input(request));

    auto fail = [&](Status st) -> PruneResult {
        r.status = st;
        r.reason = status_reason(st);
        r.active_count = 0;
        r.selected_indices.clear();
        r.active_fraction = 0.0;
        r.compute_reduction = 0.0;
        finalize_receipt(r);
        return r;
    };

    const Status vc = validate_config(cfg, nullptr);
    if (vc != Status::Ok) return fail(vc);
    if (!axis_valid(request.axis)) return fail(Status::InvalidArgument);
    if (request.layer > kHardMaxLayer || request.hop > kHardMaxHop) {
        return fail(Status::OutOfRange);
    }
    if (request.items.empty()) return fail(Status::EmptyGroup);
    if (request.items.size() > kHardMaxItems) return fail(Status::OutOfRange);

    std::unordered_set<uint32_t> seen;
    seen.reserve(request.items.size());
    uint32_t selectable = 0;
    uint32_t pinned = 0;
    for (const auto & it : request.items) {
        if (!finite(it.score) || !finite(it.variance) || !finite(it.entropy) ||
            !finite(it.attention)) {
            return fail(Status::NonFinite);
        }
        if (it.variance < 0.0 || it.entropy < 0.0 || it.attention < 0.0) {
            return fail(Status::OutOfRange);
        }
        if (it.index >= kHardMaxIndex) return fail(Status::OutOfRange);
        if (it.layer != request.layer || it.hop != request.hop) {
            return fail(Status::ShapeMismatch);
        }
        if (it.pinned && !it.prior_mask) return fail(Status::InconsistentMask);
        if (!seen.insert(it.index).second) return fail(Status::DuplicateIndex);
        if (it.prior_mask) ++selectable;
        if (it.pinned) ++pinned;
    }

    r.total_count = static_cast<uint32_t>(request.items.size());
    r.selectable_count = selectable;
    r.pinned_count = pinned;
    r.mask.assign(request.items.size(), 0u);

    uint32_t resolved_budget = 0;
    const Status rb = resolve_budget(cfg, request.layer, request.hop,
                                     &resolved_budget, nullptr);
    if (rb != Status::Ok) return fail(rb);
    if (cfg.policy == Policy::DenseControl && resolved_budget == 0) {
        resolved_budget = r.total_count;
    }
    r.budget = resolved_budget;
    r.budget_enforced = cfg.policy != Policy::DenseControl;

    uint32_t min_req = 0;
    const Status mr = min_required_active(cfg, r.total_count, &min_req, nullptr);
    if (mr != Status::Ok) return fail(mr);
    r.min_required = min_req;

    // Typed zero-support guards: no selectable items, or all-zero metadata.
    if (selectable == 0) return fail(Status::ZeroSupport);
    bool any_signal = false;
    for (const auto & it : request.items) {
        if (!it.prior_mask) continue;
        if (it.score != 0.0 || it.variance != 0.0 || it.entropy != 0.0 ||
            it.attention != 0.0) {
            any_signal = true;
            break;
        }
    }
    if (!any_signal) return fail(Status::ZeroSupport);

    if (cfg.policy != Policy::DenseControl) {
        if (pinned > r.budget) return fail(Status::OverBudget);
        if (r.min_required > r.budget) return fail(Status::CoverageUnmet);
        if (r.min_required > selectable) return fail(Status::CoverageUnmet);
    } else {
        if (r.min_required > selectable) return fail(Status::CoverageUnmet);
    }

    const size_t n = request.items.size();
    if (cfg.policy == Policy::DenseControl) {
        for (size_t i = 0; i < n; ++i) {
            if (request.items[i].prior_mask) r.mask[i] = 1u;
        }
    } else {
        const bool use_hash = cfg.policy == Policy::RandomControl;
        std::vector<double> keys(n, 0.0);
        if (!use_hash) {
            double max_key = -std::numeric_limits<double>::infinity();
            for (size_t i = 0; i < n; ++i) {
                const auto & it = request.items[i];
                if (!it.prior_mask) continue;
                double key = 0.0;
                if (!compute_ranking_key(cfg.policy, cfg, it, &key)) {
                    return fail(Status::NonFinite);
                }
                keys[i] = key;
                if (key > max_key) max_key = key;
            }
            // Every ranking policy must have positive support somewhere.
            if (!(max_key > 0.0)) return fail(Status::ZeroSupport);
        }

        std::vector<Candidate> candidates;
        candidates.reserve(selectable > pinned ? selectable - pinned : 0u);
        uint32_t pinned_active = 0;
        for (size_t i = 0; i < n; ++i) {
            const auto & it = request.items[i];
            if (!it.prior_mask) continue;
            if (it.pinned) {
                r.mask[i] = 1u;
                ++pinned_active;
                continue;
            }
            Candidate c;
            c.pos = static_cast<uint32_t>(i);
            c.index = it.index;
            if (use_hash) {
                c.hash = control_hash(cfg.control_seed, request.axis,
                                      request.layer, request.hop, it.index);
            } else {
                c.key = keys[i];
            }
            candidates.push_back(c);
        }

        const uint32_t target = std::min(r.budget, selectable);
        const uint32_t slots = target - pinned_active;

        std::sort(candidates.begin(), candidates.end(),
                  [use_hash](const Candidate & a, const Candidate & b) {
                      if (use_hash) {
                          if (a.hash != b.hash) return a.hash > b.hash;
                      } else {
                          if (a.key > b.key) return true;
                          if (a.key < b.key) return false;
                      }
                      if (a.index != b.index) return a.index < b.index;
                      return a.pos < b.pos;
                  });

        const size_t take = std::min<size_t>(slots, candidates.size());
        for (size_t j = 0; j < take; ++j) {
            r.mask[candidates[j].pos] = 1u;
        }
    }

    r.selected_indices.clear();
    r.selected_indices.reserve(selectable);
    uint32_t active = 0;
    for (size_t i = 0; i < n; ++i) {
        if (r.mask[i] == 1u) {
            ++active;
            r.selected_indices.push_back(request.items[i].index);
        }
    }
    std::sort(r.selected_indices.begin(), r.selected_indices.end());
    r.active_count = active;
    r.active_fraction = r.total_count > 0
                            ? static_cast<double>(active) /
                                  static_cast<double>(r.total_count)
                            : 0.0;
    r.compute_reduction = r.selectable_count > 0
                              ? 1.0 - static_cast<double>(active) /
                                          static_cast<double>(r.selectable_count)
                              : 0.0;
    if (!finite(r.active_fraction) || !finite(r.compute_reduction)) {
        return fail(Status::NonFinite);
    }
    r.status = Status::Ok;
    r.reason = "OK";
    finalize_receipt(r);
    return r;
}

Status verify_result(const PruningConfig & cfg, const PruneRequest & request,
                     const PruneResult & result, std::string * reason) noexcept {
    const PruneResult expected = prune(cfg, request);
    const bool same =
        result.receipt_version == expected.receipt_version &&
        result.execution_class == expected.execution_class &&
        result.status == expected.status &&
        result.reason == expected.reason &&
        result.policy == expected.policy &&
        result.axis == expected.axis &&
        result.layer == expected.layer &&
        result.hop == expected.hop &&
        result.total_count == expected.total_count &&
        result.selectable_count == expected.selectable_count &&
        result.active_count == expected.active_count &&
        result.budget == expected.budget &&
        result.min_required == expected.min_required &&
        result.pinned_count == expected.pinned_count &&
        result.budget_enforced == expected.budget_enforced &&
        result.active_fraction == expected.active_fraction &&
        result.compute_reduction == expected.compute_reduction &&
        result.mask == expected.mask &&
        result.selected_indices == expected.selected_indices &&
        result.input_sha256 == expected.input_sha256 &&
        result.config_sha256 == expected.config_sha256 &&
        result.mask_sha256 == expected.mask_sha256 &&
        result.receipt_sha256 == expected.receipt_sha256;
    if (same) {
        if (reason != nullptr) *reason = "OK";
        return Status::Ok;
    }
    if (reason != nullptr) *reason = status_reason(Status::TamperDetected);
    return Status::TamperDetected;
}

// ---- synthetic retention / matched controls --------------------------------

Status measure_retention(const PruneResult & result,
                         const std::vector<double> & reference_signal,
                         double ops_per_item,
                         RetentionMetrics * out,
                         std::string * reason) noexcept {
    RetentionMetrics m;
    auto fail = [&](Status st) -> Status {
        m.status = st;
        m.reason = status_reason(st);
        if (out != nullptr) *out = m;
        if (reason != nullptr) *reason = m.reason;
        return st;
    };
    if (out == nullptr) {
        if (reason != nullptr) *reason = status_reason(Status::InvalidArgument);
        return Status::InvalidArgument;
    }
    if (result.status != Status::Ok) {
        m.status = result.status;
        m.reason = result.reason;
        m.total_count = result.total_count;
        *out = m;
        if (reason != nullptr) *reason = m.reason;
        return result.status;
    }
    if (!finite(ops_per_item)) return fail(Status::NonFinite);
    if (!(ops_per_item > 0.0)) return fail(Status::OutOfRange);
    if (reference_signal.size() != static_cast<size_t>(result.total_count) ||
        result.mask.size() != static_cast<size_t>(result.total_count)) {
        return fail(Status::ShapeMismatch);
    }

    double signal_total = 0.0;
    double signal_retained = 0.0;
    for (size_t i = 0; i < reference_signal.size(); ++i) {
        const double w = reference_signal[i];
        if (!finite(w)) return fail(Status::NonFinite);
        if (w < 0.0) return fail(Status::OutOfRange);
        if (result.mask[i] > 1u) return fail(Status::TamperDetected);
        const double next_total = signal_total + w;
        if (!finite(next_total)) return fail(Status::NonFinite);
        signal_total = next_total;
        if (result.mask[i] == 1u) {
            const double next_ret = signal_retained + w;
            if (!finite(next_ret)) return fail(Status::NonFinite);
            signal_retained = next_ret;
        }
    }
    if (!(signal_total > 0.0)) return fail(Status::ZeroSupport);

    const double dense_ops =
        static_cast<double>(result.selectable_count) * ops_per_item;
    const double active_ops =
        static_cast<double>(result.active_count) * ops_per_item;
    if (!finite(dense_ops) || !finite(active_ops)) return fail(Status::NonFinite);
    const double proxy = signal_retained / signal_total;
    if (!finite(proxy)) return fail(Status::NonFinite);

    m.status = Status::Ok;
    m.reason = "OK";
    m.total_count = result.total_count;
    m.active_count = result.active_count;
    m.active_fraction = result.active_fraction;
    m.dense_ops = dense_ops;
    m.active_ops = active_ops;
    m.compute_reduction = result.compute_reduction;
    m.signal_total = signal_total;
    m.signal_retained = signal_retained;
    m.accuracy_proxy = proxy;
    *out = m;
    if (reason != nullptr) *reason = "OK";
    return Status::Ok;
}

Status compare_matched_controls(const PruningConfig & cfg,
                                const PruneRequest & request,
                                const std::vector<double> & reference_signal,
                                double ops_per_item,
                                MatchedComparison * out,
                                std::string * reason) noexcept {
    auto fail = [&](Status st, const std::string & why,
                    MatchedComparison * c) -> Status {
        if (c != nullptr) {
            c->status = st;
            c->reason = why;
            if (out != nullptr) *out = *c;
        }
        if (reason != nullptr) *reason = why;
        return st;
    };
    if (out == nullptr) {
        if (reason != nullptr) *reason = status_reason(Status::InvalidArgument);
        return Status::InvalidArgument;
    }

    MatchedComparison c;
    PruningConfig dense_cfg = cfg;
    dense_cfg.policy = Policy::DenseControl;
    PruningConfig uniform_cfg = cfg;
    uniform_cfg.policy = Policy::RandomControl;
    if (uniform_cfg.budget_schedule.empty() && uniform_cfg.budget == 0u) {
        const uint32_t n = request.items.size() <= kHardMaxItems
                               ? static_cast<uint32_t>(request.items.size())
                               : kHardMaxItems;
        uniform_cfg.budget = n > 0u ? n : 1u;
    }

    c.policy_result = prune(cfg, request);
    if (c.policy_result.status != Status::Ok) {
        return fail(c.policy_result.status, c.policy_result.reason, &c);
    }
    c.dense_control = prune(dense_cfg, request);
    if (c.dense_control.status != Status::Ok) {
        return fail(c.dense_control.status, c.dense_control.reason, &c);
    }
    c.uniform_control = prune(uniform_cfg, request);
    if (c.uniform_control.status != Status::Ok) {
        return fail(c.uniform_control.status, c.uniform_control.reason, &c);
    }
    const Status s1 = measure_retention(c.policy_result, reference_signal,
                                        ops_per_item, &c.policy_metrics, nullptr);
    if (s1 != Status::Ok) return fail(s1, status_reason(s1), &c);
    const Status s2 = measure_retention(c.dense_control, reference_signal,
                                        ops_per_item, &c.dense_metrics, nullptr);
    if (s2 != Status::Ok) return fail(s2, status_reason(s2), &c);
    const Status s3 = measure_retention(c.uniform_control, reference_signal,
                                        ops_per_item, &c.uniform_metrics, nullptr);
    if (s3 != Status::Ok) return fail(s3, status_reason(s3), &c);

    c.status = Status::Ok;
    c.reason = "OK";
    *out = c;
    if (reason != nullptr) *reason = "OK";
    return Status::Ok;
}

} // namespace activation_pruning
} // namespace cyber_llama
