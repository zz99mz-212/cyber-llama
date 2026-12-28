// SPDX-License-Identifier: MIT
// Provenance-Declaration: cyber-llama fork addition (commit 128a487c7, module plasma_scheduler; rights MIT-llama-fork; base LICENSE MIT, NOTICE.cyber.md).
// Origin: external-paper-method.
// Clean-room: authored for cyber-llama from published algorithms, standard mathematics, public specifications and concept-level design notes; no third-party or sibling-repository code copied (NOTICE.cyber.md section 2).
// Provenance note: author declaration observed on disk; not an independent legal attestation.
// Classical plasma/kinetic-inspired scheduler prototype.
// Purely classical CPU numerics: no quantum algorithm, no quantum speedup and
// no physical-plasma claim. See plasma_scheduler.hpp for the full boundary.

#include "cyber_llama/plasma_scheduler.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

namespace cyber_llama {
namespace plasma {

namespace {

// -----------------------------------------------------------------------------
// Bounded-field constants
// -----------------------------------------------------------------------------

constexpr double kPriorityBound = 8.0;  // accepted priority range [-8,8]
constexpr double kMaxMomentum   = 4.0;  // phase-space momentum clamp
constexpr double kMaxAging      = 4.0;  // aging cap (priority units)
constexpr double kAgingStep    = 0.75; // priority units per aging_ticks window
constexpr double kEps         = 1e-12;

uint64_t saturating_mul_u64(uint64_t a, uint64_t b) noexcept {
    if (a == 0u || b == 0u) {
        return 0u;
    }
    if (a > std::numeric_limits<uint64_t>::max() / b) {
        return std::numeric_limits<uint64_t>::max();
    }
    return a * b;
}

void set_error(std::string * err, const char * msg) {
    if (err != nullptr) {
        *err = msg;
    }
}

bool config_valid(const PlasmaConfig & c) noexcept {
    const auto finite = [](double v) { return std::isfinite(v); };
    return c.max_slots >= 1u && c.max_slots <= 64u &&
           c.max_queue >= 1u && c.max_queue <= (1u << 20) &&
           c.kv_bytes_per_token >= 1u &&
           finite(c.temperature) && c.temperature > 0.0 && c.temperature <= 1e6 &&
           finite(c.dt) && c.dt > 0.0 && c.dt <= 1.0 &&
           finite(c.damping) && c.damping >= 0.0 && c.damping < 1.0 &&
           finite(c.field_coupling) && c.field_coupling >= 0.0 && c.field_coupling <= 16.0 &&
           finite(c.affinity_weight) && c.affinity_weight >= 0.0 && c.affinity_weight <= 16.0 &&
           c.aging_ticks >= 1u;
}

bool is_quiet_hours(const PlasmaConfig & c, uint32_t local_hour) noexcept {
    const uint32_t h = local_hour % 24u;
    const uint32_t s = c.quiet_start_hour % 24u;
    const uint32_t e = c.quiet_end_hour % 24u;
    if (s == e) {
        return false;
    }
    if (s < e) {
        return h >= s && h < e;
    }
    return h >= s || h < e;
}

uint64_t request_bytes(const PlasmaConfig & c, const PlasmaRequest & r) noexcept {
    const uint64_t tokens = static_cast<uint64_t>(r.prompt_tokens) +
                            static_cast<uint64_t>(r.decode_budget);
    const uint64_t bytes = saturating_mul_u64(c.kv_bytes_per_token, tokens);
    return bytes == 0u ? 1u : bytes;
}

double aging_boost(uint32_t wait_ticks, const PlasmaConfig & c) noexcept {
    const uint32_t steps = wait_ticks / c.aging_ticks;
    return std::min(kMaxAging, kAgingStep * static_cast<double>(steps));
}

double clamp_finite(double v, double lo, double hi) noexcept {
    if (!std::isfinite(v)) {
        return lo;
    }
    return std::min(std::max(v, lo), hi);
}

// Deterministic admission score in priority units. Every term is bounded.
double candidate_score(double priority,
                       double affinity,
                       bool interactive,
                       uint32_t wait_ticks,
                       double local_density,
                       double mean_density,
                       const PlasmaConfig & c) noexcept {
    const double pressure =
        c.field_coupling * std::max(0.0, local_density - mean_density) / (1.0 + c.temperature);
    double score = priority + aging_boost(wait_ticks, c) +
                   c.affinity_weight * affinity + (interactive ? 0.5 : 0.0) - pressure;
    return clamp_finite(score, -1000.0, 1000.0);
}

// -----------------------------------------------------------------------------
// Phase-space field: cloud-in-cell deposit + 1-D Poisson solve
// -----------------------------------------------------------------------------

struct FieldSample {
    double q      = 0.0;
    double weight = 1.0;
};

struct FieldState {
    std::array<double, kPlasmaFieldBins> rho{};
    std::array<double, kPlasmaFieldBins> phi{};
    double mean_density = 0.0;
};

bool solve_field(const std::vector<FieldSample> & samples,
                 const PlasmaConfig & cfg,
                 FieldState * out) {
    FieldState st;
    st.rho.fill(0.0);
    st.phi.fill(0.0);

    const double span = static_cast<double>(kPlasmaFieldBins - 1u);
    for (const FieldSample & s : samples) {
        if (!std::isfinite(s.q) || !std::isfinite(s.weight)) {
            return false;
        }
        const double q   = std::min(std::max(s.q, 0.0), 1.0);
        const double pos = q * span;
        size_t i0 = static_cast<size_t>(std::floor(pos));
        if (i0 >= kPlasmaFieldBins - 1u) {
            i0 = kPlasmaFieldBins - 2u;
        }
        const double frac = pos - static_cast<double>(i0);
        st.rho[i0]     += s.weight * (1.0 - frac);
        st.rho[i0 + 1] += s.weight * frac;
    }

    double sum = 0.0;
    for (double r : st.rho) {
        sum += r;
    }
    st.mean_density = sum / static_cast<double>(kPlasmaFieldBins);

    // Dirichlet Poisson: d2phi/dx2 = -(rho - mean) / T on interior nodes.
    const double dx  = 1.0 / span;
    const double dx2 = dx * dx;
    const double inv_t = 1.0 / std::max(cfg.temperature, kEps);
    const int    n   = static_cast<int>(kPlasmaFieldBins) - 2;

    std::array<double, kPlasmaFieldBins> a{};
    std::array<double, kPlasmaFieldBins> b{};
    std::array<double, kPlasmaFieldBins> c{};
    std::array<double, kPlasmaFieldBins> d{};
    std::array<double, kPlasmaFieldBins> cp{};
    std::array<double, kPlasmaFieldBins> dp{};

    for (int k = 0; k < n; ++k) {
        const size_t i = static_cast<size_t>(k) + 1u;
        a[static_cast<size_t>(k)]  = -1.0;
        b[static_cast<size_t>(k)]  = 2.0;
        c[static_cast<size_t>(k)]  = -1.0;
        d[static_cast<size_t>(k)]  = dx2 * (st.rho[i] - st.mean_density) * inv_t;
    }

    // Thomas algorithm (tridiagonal solve).
    double denom = b[0];
    if (std::fabs(denom) < kEps) {
        return false;
    }
    cp[0] = c[0] / denom;
    dp[0] = d[0] / denom;
    for (int k = 1; k < n; ++k) {
        const size_t kk = static_cast<size_t>(k);
        denom = b[kk] - a[kk] * cp[kk - 1u];
        if (std::fabs(denom) < kEps) {
            return false;
        }
        cp[kk] = c[kk] / denom;
        dp[kk] = (d[kk] - a[kk] * dp[kk - 1u]) / denom;
    }
    st.phi[static_cast<size_t>(n)] = dp[static_cast<size_t>(n - 1)];
    for (int k = n - 2; k >= 0; --k) {
        const size_t kk = static_cast<size_t>(k);
        st.phi[kk + 1u] = dp[kk] - cp[kk] * st.phi[kk + 2u];
    }

    for (double v : st.phi) {
        if (!std::isfinite(v)) {
            return false;
        }
    }
    *out = st;
    return true;
}

double sample_field(const std::array<double, kPlasmaFieldBins> & field, double q) noexcept {
    const double span = static_cast<double>(kPlasmaFieldBins - 1u);
    const double pos  = std::min(std::max(q, 0.0), 1.0) * span;
    size_t i0 = static_cast<size_t>(std::floor(pos));
    if (i0 >= kPlasmaFieldBins - 1u) {
        i0 = kPlasmaFieldBins - 2u;
    }
    const double frac = pos - static_cast<double>(i0);
    return field[i0] * (1.0 - frac) + field[i0 + 1u] * frac;
}

double field_force(const FieldState & st, double q) noexcept {
    const double h    = 1.0 / static_cast<double>(kPlasmaFieldBins - 1u);
    const double span = static_cast<double>(kPlasmaFieldBins - 1u);
    const double pos  = std::min(std::max(q, 0.0), 1.0) * span;
    size_t i0 = static_cast<size_t>(std::floor(pos));
    if (i0 >= kPlasmaFieldBins - 1u) {
        i0 = kPlasmaFieldBins - 2u;
    }
    // Piecewise-linear potential => per-cell constant force (-grad phi).
    const double grad = (st.phi[i0 + 1u] - st.phi[i0]) / h;
    return -grad;
}

// Kick-drift-kick leapfrog with exponential damping. damping == 0 is
// symplectic; damping > 0 is an explicitly dissipative phase-mixing term.
bool advance_particle(PlasmaParticle * part, const FieldState & st, const PlasmaConfig & cfg) {
    const double p_half = part->p + 0.5 * cfg.dt * field_force(st, part->q);
    double q_new = part->q + cfg.dt * p_half;
    if (!std::isfinite(p_half) || !std::isfinite(q_new)) {
        return false;
    }
    q_new = std::min(std::max(q_new, 0.0), 1.0);
    const double p_new = (p_half + 0.5 * cfg.dt * field_force(st, q_new)) *
                         std::exp(-cfg.damping * cfg.dt);
    if (!std::isfinite(p_new)) {
        return false;
    }
    part->q = q_new;
    part->p = std::min(std::max(p_new, -kMaxMomentum), kMaxMomentum);
    part->local_density = sample_field(st.rho, q_new);
    part->potential     = sample_field(st.phi, q_new);
    return true;
}

// -----------------------------------------------------------------------------
// Deterministic candidate grouping with a per-group locality quota
// -----------------------------------------------------------------------------

struct Candidate {
    size_t      index = 0; // index into the caller's array
    std::string prefix;
    int64_t     score_milli = 0;
    uint64_t    seq = 0;
    uint64_t    req_id = 0;
};

int64_t score_to_milli(double score) noexcept {
    const double milli = clamp_finite(score, -1000.0, 1000.0) * 1000.0;
    return static_cast<int64_t>(std::llround(milli));
}

// Orders candidates by prefix group ranking (best score first), and inside a
// group by score desc then sequence. A quota of max(1, max_slots/2) members per
// group per pass keeps a hot prefix group from monopolizing the batch.
std::vector<size_t> group_order(std::vector<Candidate> * cands, uint32_t max_slots) {
    std::vector<Candidate> & c = *cands;
    std::sort(c.begin(), c.end(), [](const Candidate & x, const Candidate & y) {
        if (x.prefix != y.prefix) {
            return x.prefix < y.prefix;
        }
        if (x.score_milli != y.score_milli) {
            return x.score_milli > y.score_milli;
        }
        if (x.seq != y.seq) {
            return x.seq < y.seq;
        }
        return x.req_id < y.req_id;
    });

    struct Group {
        std::string prefix;
        int64_t     best_score = 0;
        uint64_t    min_seq = 0;
        size_t      begin = 0;
        size_t      end = 0;
    };
    std::vector<Group> groups;
    for (size_t i = 0; i < c.size();) {
        size_t j = i + 1u;
        while (j < c.size() && c[j].prefix == c[i].prefix) {
            ++j;
        }
        Group g;
        g.prefix     = c[i].prefix;
        g.best_score = c[i].score_milli;
        g.min_seq    = c[i].seq;
        g.begin      = i;
        g.end        = j;
        for (size_t k = i + 1u; k < j; ++k) {
            g.min_seq = std::min(g.min_seq, c[k].seq);
        }
        groups.push_back(g);
        i = j;
    }

    std::sort(groups.begin(), groups.end(), [](const Group & x, const Group & y) {
        if (x.best_score != y.best_score) {
            return x.best_score > y.best_score;
        }
        if (x.prefix != y.prefix) {
            return x.prefix < y.prefix;
        }
        return x.min_seq < y.min_seq;
    });

    const uint32_t share = std::max(1u, max_slots / 2u);
    std::vector<size_t> cursor(groups.size(), 0u);
    std::vector<size_t> order;
    order.reserve(c.size());
    bool progress = true;
    while (progress) {
        progress = false;
        for (size_t g = 0; g < groups.size(); ++g) {
            uint32_t taken = 0;
            while (taken < share && cursor[g] < groups[g].end - groups[g].begin) {
                const size_t member = groups[g].begin + cursor[g];
                order.push_back(c[member].index);
                ++cursor[g];
                ++taken;
                progress = true;
            }
        }
    }
    return order;
}

// -----------------------------------------------------------------------------
// Self-contained SHA-256 (standard public algorithm) for receipt digests
// -----------------------------------------------------------------------------

class Sha256 {
public:
    Sha256() {
        h_[0] = 0x6a09e667u; h_[1] = 0xbb67ae85u; h_[2] = 0x3c6ef372u; h_[3] = 0xa54ff53au;
        h_[4] = 0x510e527fu; h_[5] = 0x9b05688cu; h_[6] = 0x1f83d9abu; h_[7] = 0x5be0cd19u;
    }

    void update(const void * data, size_t len) {
        const uint8_t * bytes = static_cast<const uint8_t *>(data);
        total_ += static_cast<uint64_t>(len);
        for (size_t i = 0; i < len; ++i) {
            if (buf_len_ == 64u) {
                process(buf_);
                buf_len_ = 0u;
            }
            buf_[buf_len_++] = bytes[i];
        }
    }

    std::string hex_final() {
        const uint64_t bits = total_ * 8u;
        const uint8_t pad = 0x80u;
        update(&pad, 1u);
        const uint8_t zero = 0u;
        while (buf_len_ != 56u) {
            update(&zero, 1u);
        }
        uint8_t lenbuf[8];
        for (size_t i = 0; i < 8u; ++i) {
            lenbuf[i] = static_cast<uint8_t>((bits >> (56u - 8u * i)) & 0xffu);
        }
        update(lenbuf, 8u);
        if (buf_len_ != 0u) {
            // The length field completed the final block; compress it.
            process(buf_);
            buf_len_ = 0u;
        }

        static const char * hex = "0123456789abcdef";
        std::string out;
        out.resize(64u);
        for (size_t i = 0; i < 8u; ++i) {
            for (size_t j = 0; j < 4u; ++j) {
                const uint8_t byte = static_cast<uint8_t>((h_[i] >> (24u - 8u * j)) & 0xffu);
                out[(i * 4u + j) * 2u]      = hex[byte >> 4u];
                out[(i * 4u + j) * 2u + 1u] = hex[byte & 0x0fu];
            }
        }
        return out;
    }

private:
    static uint32_t rotr(uint32_t x, uint32_t n) noexcept {
        return (x >> n) | (x << (32u - n));
    }

    void process(const uint8_t * block) {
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
            w[i] = (static_cast<uint32_t>(block[i * 4u]) << 24u) |
                   (static_cast<uint32_t>(block[i * 4u + 1u]) << 16u) |
                   (static_cast<uint32_t>(block[i * 4u + 2u]) << 8u) |
                    static_cast<uint32_t>(block[i * 4u + 3u]);
        }
        for (size_t i = 16u; i < 64u; ++i) {
            const uint32_t s0 = rotr(w[i - 15u], 7u) ^ rotr(w[i - 15u], 18u) ^ (w[i - 15u] >> 3u);
            const uint32_t s1 = rotr(w[i - 2u], 17u) ^ rotr(w[i - 2u], 19u) ^ (w[i - 2u] >> 10u);
            w[i] = w[i - 16u] + s0 + w[i - 7u] + s1;
        }

        uint32_t a = h_[0], b = h_[1], c = h_[2], d = h_[3];
        uint32_t e = h_[4], f = h_[5], g = h_[6], hh = h_[7];
        for (size_t i = 0; i < 64u; ++i) {
            const uint32_t s1 = rotr(e, 6u) ^ rotr(e, 11u) ^ rotr(e, 25u);
            const uint32_t ch = (e & f) ^ (~e & g);
            const uint32_t t1 = hh + s1 + ch + k[i] + w[i];
            const uint32_t s0 = rotr(a, 2u) ^ rotr(a, 13u) ^ rotr(a, 22u);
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
        h_[0] += a; h_[1] += b; h_[2] += c; h_[3] += d;
        h_[4] += e; h_[5] += f; h_[6] += g; h_[7] += hh;
    }

    uint32_t h_[8]{};
    uint64_t total_ = 0;
    uint8_t  buf_[64]{};
    size_t   buf_len_ = 0;
};

void append_u64(std::string * s, const char * key, uint64_t v) {
    *s += key;
    *s += '=';
    *s += std::to_string(v);
    *s += '|';
}

void append_i64(std::string * s, const char * key, int64_t v) {
    *s += key;
    *s += '=';
    *s += std::to_string(v);
    *s += '|';
}

PlasmaPlan refusal_plan(PlasmaStatus status, uint64_t tick) {
    PlasmaPlan plan;
    plan.status         = status;
    plan.refusal_reason = plasma_status_reason(status);
    plan.tick           = tick;
    plan.receipt_digest = compute_plan_digest(plan);
    return plan;
}

double jain_index(const std::vector<double> & values) noexcept {
    if (values.empty()) {
        return 1.0;
    }
    double sum = 0.0;
    double sum_sq = 0.0;
    for (double v : values) {
        sum += v;
        sum_sq += v * v;
    }
    if (sum_sq <= 0.0) {
        return 1.0;
    }
    return (sum * sum) / (static_cast<double>(values.size()) * sum_sq);
}

} // namespace

// -----------------------------------------------------------------------------
// Public helpers
// -----------------------------------------------------------------------------

const char * plasma_status_reason(PlasmaStatus status) noexcept {
    switch (status) {
        case PlasmaStatus::Ok:                return "OK";
        case PlasmaStatus::InvalidArgument:   return "NODATA:invalid-argument";
        case PlasmaStatus::NonFiniteField:    return "NODATA:nonfinite-field";
        case PlasmaStatus::Overloaded:        return "NODATA:overloaded";
        case PlasmaStatus::InsufficientState: return "NODATA:insufficient-state";
        case PlasmaStatus::QuietHours:        return "NODATA:quiet-hours";
        case PlasmaStatus::CapacityExceeded:  return "NODATA:capacity-exhausted";
        case PlasmaStatus::DuplicateRequest:  return "NODATA:duplicate-request";
        case PlasmaStatus::TamperDetected:    return "NODATA:tamper-detected";
    }
    return "NODATA:unknown-status";
}

const char * plasma_boundary_notice() noexcept {
    return "CLASSICAL-CPU-ONLY: mean-field load model on classical CPU; "
           "no quantum algorithm or quantum speedup is claimed; "
           "'plasma' is a mathematical analogy, not physical plasma.";
}

std::string compute_plan_digest(const PlasmaPlan & plan) {
    std::string canon = "plasma-sched-v1|";
    append_i64(&canon, "status", static_cast<int64_t>(plan.status));
    append_u64(&canon, "tick", plan.tick);
    append_u64(&canon, "slots", plan.effective_slots);
    append_u64(&canon, "reserved", plan.reserved_bytes);
    append_u64(&canon, "queued", plan.queued_count);
    append_u64(&canon, "completed", plan.completed_count);
    append_u64(&canon, "groups", plan.prefix_groups);
    append_u64(&canon, "reuse", plan.prefix_reuse_pairs);
    append_i64(&canon, "energy", plan.phase_energy_micro);
    append_u64(&canon, "batch", static_cast<uint64_t>(plan.batch.size()));
    for (const PlasmaBatchEntry & e : plan.batch) {
        append_u64(&canon, "id", e.req_id);
        append_u64(&canon, "slot", e.slot);
        append_u64(&canon, "pg", e.prefix_group);
        append_i64(&canon, "score", e.score_milli);
    }
    Sha256 sha;
    sha.update(canon.data(), canon.size());
    return sha.hex_final();
}

bool verify_plan_digest(const PlasmaPlan & plan) {
    return !plan.receipt_digest.empty() && plan.receipt_digest == compute_plan_digest(plan);
}

// -----------------------------------------------------------------------------
// PlasmaScheduler
// -----------------------------------------------------------------------------

PlasmaScheduler::PlasmaScheduler(PlasmaConfig cfg)
    : cfg_(cfg) {
    cfg_valid_ = config_valid(cfg_);
}

PlasmaStatus PlasmaScheduler::enqueue(const PlasmaRequest & req, std::string * err) {
    if (!cfg_valid_) {
        set_error(err, plasma_status_reason(PlasmaStatus::InvalidArgument));
        return PlasmaStatus::InvalidArgument;
    }
    if (req.req_id == 0u) {
        set_error(err, plasma_status_reason(PlasmaStatus::InvalidArgument));
        return PlasmaStatus::InvalidArgument;
    }
    if (!std::isfinite(req.priority) || !std::isfinite(req.affinity)) {
        set_error(err, plasma_status_reason(PlasmaStatus::NonFiniteField));
        return PlasmaStatus::NonFiniteField;
    }
    if (req.priority < -kPriorityBound || req.priority > kPriorityBound ||
        req.affinity < 0.0 || req.affinity > 1.0 ||
        req.decode_budget == 0u || req.decoded_tokens > req.decode_budget ||
        req.prefix_hash.size() > 128u) {
        set_error(err, plasma_status_reason(PlasmaStatus::InvalidArgument));
        return PlasmaStatus::InvalidArgument;
    }
    for (const Queued & q : queue_) {
        if (q.req.req_id == req.req_id) {
            set_error(err, plasma_status_reason(PlasmaStatus::DuplicateRequest));
            return PlasmaStatus::DuplicateRequest;
        }
    }
    if (queue_.size() >= cfg_.max_queue) {
        set_error(err, plasma_status_reason(PlasmaStatus::Overloaded));
        return PlasmaStatus::Overloaded;
    }
    Queued q;
    q.req        = req;
    q.seq        = next_seq_++;
    q.wait_ticks = 0u;
    queue_.push_back(q);
    if (err != nullptr) {
        err->clear();
    }
    return PlasmaStatus::Ok;
}

PlasmaPlan PlasmaScheduler::plan_tick(uint32_t local_hour) {
    ++tick_;
    particles_.clear();

    if (!cfg_valid_) {
        return refusal_plan(PlasmaStatus::InvalidArgument, tick_);
    }
    if (is_quiet_hours(cfg_, local_hour) && !cfg_.allow_quiet_hours) {
        return refusal_plan(PlasmaStatus::QuietHours, tick_);
    }
    if (queue_.empty()) {
        return refusal_plan(PlasmaStatus::InsufficientState, tick_);
    }

    for (Queued & q : queue_) {
        ++q.wait_ticks;
    }

    const uint64_t cap = std::min(cfg_.vram_capacity_bytes, cfg_.ram_capacity_bytes);
    if (cap == 0u) {
        return refusal_plan(PlasmaStatus::CapacityExceeded, tick_);
    }

    uint64_t max_bytes = 1u;
    uint64_t min_bytes = std::numeric_limits<uint64_t>::max();
    for (const Queued & q : queue_) {
        const uint64_t bytes = request_bytes(cfg_, q.req);
        max_bytes = std::max(max_bytes, bytes);
        min_bytes = std::min(min_bytes, bytes);
    }
    if (min_bytes == std::numeric_limits<uint64_t>::max()) {
        min_bytes = 1u;
    }

    PlasmaPlan plan;
    plan.tick = tick_;
    plan.effective_slots = static_cast<uint32_t>(
        std::min<uint64_t>(cap / min_bytes, cfg_.max_slots));

    // Build macro-particles and deposit them on the density field.
    std::vector<PlasmaParticle> particles;
    particles.reserve(queue_.size());
    std::vector<FieldSample> samples;
    samples.reserve(queue_.size());
    for (const Queued & q : queue_) {
        PlasmaParticle part;
        part.req_id = q.req.req_id;
        part.q = std::min(std::max(static_cast<double>(request_bytes(cfg_, q.req)) /
                                  static_cast<double>(max_bytes), 0.0), 1.0);
        const double base_p = q.req.priority / kPriorityBound +
                              (q.req.interactive ? 0.25 : 0.0);
        part.p = clamp_finite(base_p, -kMaxMomentum, kMaxMomentum);
        particles.push_back(part);
        samples.push_back({part.q, 0.5 + 0.5 * q.req.affinity});
    }

    FieldState field;
    if (!solve_field(samples, cfg_, &field)) {
        return refusal_plan(PlasmaStatus::NonFiniteField, tick_);
    }
    for (PlasmaParticle & part : particles) {
        if (!advance_particle(&part, field, cfg_)) {
            return refusal_plan(PlasmaStatus::NonFiniteField, tick_);
        }
    }
    particles_ = particles;

    // Score every queued request.
    std::vector<Candidate> cands;
    cands.reserve(queue_.size());
    std::vector<int64_t> score_by_index(queue_.size(), 0);
    double energy = 0.0;
    for (size_t i = 0; i < queue_.size(); ++i) {
        const Queued & q = queue_[i];
        const PlasmaParticle & part = particles[i];
        energy += 0.5 * part.p * part.p + part.potential;
        Candidate c;
        c.index = i;
        c.prefix = q.req.prefix_hash;
        c.score_milli = score_to_milli(candidate_score(
            q.req.priority, q.req.affinity, q.req.interactive, q.wait_ticks,
            part.local_density, field.mean_density, cfg_));
        c.seq = q.seq;
        c.req_id = q.req.req_id;
        score_by_index[i] = c.score_milli;
        cands.push_back(c);
    }
    plan.phase_energy_micro = static_cast<int64_t>(
        std::llround(clamp_finite(energy, -1e12, 1e12) * 1e6));

    const std::vector<size_t> order = group_order(&cands, cfg_.max_slots);

    uint64_t reserved = 0u;
    uint32_t group_ordinal = 0u;
    std::string last_prefix;
    for (size_t k = 0; k < order.size() && plan.batch.size() < cfg_.max_slots; ++k) {
        const size_t idx = order[k];
        const Queued & q = queue_[idx];
        const uint64_t bytes = request_bytes(cfg_, q.req);
        if (bytes > cap - reserved) {
            continue;
        }
        PlasmaBatchEntry entry;
        entry.req_id = q.req.req_id;
        entry.slot = static_cast<uint32_t>(plan.batch.size());
        entry.score_milli = score_by_index[idx];
        if (plan.batch.empty()) {
            group_ordinal = 0u;
        } else if (q.req.prefix_hash != last_prefix) {
            ++group_ordinal;
        } else {
            ++plan.prefix_reuse_pairs;
        }
        entry.prefix_group = group_ordinal;
        last_prefix = q.req.prefix_hash;
        plan.batch.push_back(entry);
        plan.admitted_ids.push_back(entry.req_id);
        reserved += bytes;
    }

    plan.reserved_bytes = reserved;
    plan.queued_count = static_cast<uint32_t>(queue_.size() - plan.batch.size());
    plan.completed_count = completed_;
    plan.prefix_groups = plan.batch.empty() ? 0u : group_ordinal + 1u;

    if (plan.batch.empty()) {
        plan.status = PlasmaStatus::CapacityExceeded;
        plan.refusal_reason = plasma_status_reason(plan.status);
    } else {
        plan.status = PlasmaStatus::Ok;
        plan.refusal_reason.clear();
    }
    plan.receipt_digest = compute_plan_digest(plan);
    return plan;
}

bool PlasmaScheduler::mark_completed(uint64_t req_id) {
    for (size_t i = 0; i < queue_.size(); ++i) {
        if (queue_[i].req.req_id == req_id) {
            queue_.erase(queue_.begin() + static_cast<std::ptrdiff_t>(i));
            ++completed_;
            return true;
        }
    }
    return false;
}

// -----------------------------------------------------------------------------
// Synthetic control comparison
// -----------------------------------------------------------------------------

const char * plasma_policy_name(PlasmaPolicy policy) noexcept {
    switch (policy) {
        case PlasmaPolicy::RoundRobin:     return "round-robin";
        case PlasmaPolicy::StaticPriority: return "static-priority";
        case PlasmaPolicy::PlasmaField:    return "plasma-field";
    }
    return "unknown";
}

PlasmaPolicyStats simulate_plasma_policy(const std::vector<PlasmaWorkloadItem> & workload,
                            const PlasmaConfig & cfg,
                            PlasmaPolicy policy,
                            uint32_t horizon_ticks) {
    PlasmaPolicyStats stats;
    stats.policy = policy;
    if (workload.empty() || horizon_ticks == 0u || !config_valid(cfg)) {
        return stats;
    }

    struct SimItem {
        PlasmaRequest req;
        uint32_t release_tick = 0;
        uint32_t remaining = 0;
        uint32_t wait_ticks = 0;
        bool     started = false;
        bool     done = false;
    };

    std::vector<SimItem> items;
    items.reserve(workload.size());
    for (const PlasmaWorkloadItem & w : workload) {
        SimItem s;
        s.req = w.request;
        s.release_tick = w.release_tick;
        s.remaining = std::max(1u, w.request.decode_budget);
        items.push_back(s);
    }

    std::vector<size_t> active;

    for (uint32_t tick = 0; tick < horizon_ticks; ++tick) {
        std::vector<size_t> pending;
        for (size_t i = 0; i < items.size(); ++i) {
            if (!items[i].started && !items[i].done && items[i].release_tick <= tick) {
                pending.push_back(i);
            }
        }

        const size_t capacity =
            active.size() < cfg.max_slots ? cfg.max_slots - active.size() : 0u;

        std::vector<size_t> order;
        if (!pending.empty() && capacity > 0u) {
            if (policy == PlasmaPolicy::RoundRobin) {
                order = pending; // workload order is arrival order
            } else if (policy == PlasmaPolicy::StaticPriority) {
                order = pending;
                std::sort(order.begin(), order.end(), [&items](size_t x, size_t y) {
                    if (items[x].req.priority != items[y].req.priority) {
                        return items[x].req.priority > items[y].req.priority;
                    }
                    return x < y;
                });
            } else {
                // Plasma field: same deposit/solve/leapfrog/score/grouping core
                // as the live scheduler, driven by synthetic wait ticks.
                uint64_t max_bytes = 1u;
                for (size_t idx : pending) {
                    max_bytes = std::max(max_bytes, request_bytes(cfg, items[idx].req));
                }
                std::vector<PlasmaParticle> parts(pending.size());
                std::vector<FieldSample> samples;
                samples.reserve(pending.size());
                for (size_t k = 0; k < pending.size(); ++k) {
                    const PlasmaRequest & r = items[pending[k]].req;
                    PlasmaParticle part;
                    part.req_id = r.req_id;
                    part.q = std::min(std::max(static_cast<double>(request_bytes(cfg, r)) /
                                              static_cast<double>(max_bytes), 0.0), 1.0);
                    part.p = clamp_finite(r.priority / kPriorityBound +
                                          (r.interactive ? 0.25 : 0.0),
                                          -kMaxMomentum, kMaxMomentum);
                    parts[k] = part;
                    samples.push_back({part.q, 0.5 + 0.5 * r.affinity});
                }
                FieldState field;
                if (!solve_field(samples, cfg, &field)) {
                    order = pending;
                } else {
                    std::vector<Candidate> cands(pending.size());
                    for (size_t k = 0; k < pending.size(); ++k) {
                        PlasmaParticle & part = parts[k];
                        if (!advance_particle(&part, field, cfg)) {
                            part.q = std::min(std::max(part.q, 0.0), 1.0);
                            part.local_density = field.mean_density;
                        }
                        const PlasmaRequest & r = items[pending[k]].req;
                        cands[k].index = k;
                        cands[k].prefix = r.prefix_hash;
                        cands[k].score_milli = score_to_milli(candidate_score(
                            r.priority, r.affinity, r.interactive,
                            items[pending[k]].wait_ticks,
                            part.local_density, field.mean_density, cfg));
                        cands[k].seq = pending[k];
                        cands[k].req_id = r.req_id;
                    }
                    const std::vector<size_t> grouped = group_order(&cands, cfg.max_slots);
                    order.reserve(grouped.size());
                    for (size_t pos : grouped) {
                        order.push_back(pending[pos]);
                    }
                }
            }
        }

        size_t admitted_this_tick = 0;
        bool have_prev_prefix = false;
        std::string prev_prefix;
        for (size_t k = 0; k < order.size() && admitted_this_tick < capacity; ++k) {
            const size_t idx = order[k];
            if (items[idx].started || items[idx].done) {
                continue;
            }
            items[idx].started = true;
            active.push_back(idx);
            ++stats.total_admissions;
            ++admitted_this_tick;
            if (have_prev_prefix && items[idx].req.prefix_hash == prev_prefix) {
                ++stats.prefix_reuse_pairs;
            }
            prev_prefix = items[idx].req.prefix_hash;
            have_prev_prefix = true;
        }

        // Advance every active request by one service unit.
        std::vector<size_t> still_active;
        still_active.reserve(active.size());
        for (size_t idx : active) {
            if (items[idx].remaining > 0u) {
                --items[idx].remaining;
            }
            if (items[idx].remaining == 0u) {
                items[idx].done = true;
            } else {
                still_active.push_back(idx);
            }
        }
        active.swap(still_active);

        for (size_t i = 0; i < items.size(); ++i) {
            if (!items[i].started && !items[i].done && items[i].release_tick <= tick) {
                ++items[i].wait_ticks;
            }
        }
    }

    std::vector<double> waits;
    waits.reserve(items.size());
    uint64_t wait_sum = 0u;
    for (const SimItem & s : items) {
        if (s.done) {
            ++stats.completed;
        }
        if (!s.started) {
            ++stats.starved;
        }
        stats.max_wait_ticks = std::max(stats.max_wait_ticks, s.wait_ticks);
        wait_sum += s.wait_ticks;
        waits.push_back(static_cast<double>(s.wait_ticks) + 1.0);
    }
    stats.mean_wait_ticks = static_cast<double>(wait_sum) / static_cast<double>(items.size());
    stats.jain_fairness = jain_index(waits);
    return stats;
}

} // namespace plasma
} // namespace cyber_llama
