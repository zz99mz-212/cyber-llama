// SPDX-License-Identifier: MIT
// Provenance-Declaration: cyber-llama fork addition (commit 128a487c7, module floquet_scheduler; rights MIT-llama-fork; base LICENSE MIT, NOTICE.cyber.md).
// Origin: external-paper-method.
// Clean-room: authored for cyber-llama from published algorithms, standard mathematics, public specifications and concept-level design notes; no third-party or sibling-repository code copied (NOTICE.cyber.md section 2).
// Provenance note: author declaration observed on disk; not an independent legal attestation.
#include "cyber_llama/floquet_scheduler.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <map>
#include <numeric>
#include <string>
#include <vector>

namespace cyber_llama {
namespace floquet {

namespace {

constexpr double kPi     = 3.14159265358979323846;
constexpr double kTwoPi  = 2.0 * kPi;
constexpr double kGolden = 0.6180339887498949;

template <typename T>
T clamp_val(T v, T lo, T hi) noexcept {
    return v < lo ? lo : (v > hi ? hi : v);
}

// Wraps to [0, 2*pi). A non-finite input is a programming error upstream; the
// bounded step below never produces one, so map it to 0 defensively.
double wrap_2pi(double x) noexcept {
    if (!std::isfinite(x)) {
        return 0.0;
    }
    x = std::fmod(x, kTwoPi);
    if (x < 0.0) {
        x += kTwoPi;
    }
    return (x >= kTwoPi) ? 0.0 : x;
}

// Wraps to (-pi, pi].
double wrap_pi(double x) noexcept {
    if (!std::isfinite(x)) {
        return 0.0;
    }
    x = std::fmod(x + kPi, kTwoPi);
    if (x < 0.0) {
        x += kTwoPi;
    }
    return x - kPi;
}

double drive_phase(uint64_t tick, uint32_t period) noexcept {
    const double p = static_cast<double>(period);
    const double turns = static_cast<double>(tick % period) / p;
    return wrap_2pi(kTwoPi * turns);
}

// Natural frequency of one oscillator: the drive frequency divided by the
// classical subharmonic cadence, scaled by a bounded spread derived from
// priority, affinity and interactive status. Always positive and bounded.
double natural_omega(const FloquetConfig & cfg, const FloquetRequest & req) noexcept {
    const double omega_drive = kTwoPi / static_cast<double>(cfg.period_ticks);
    const double k = static_cast<double>(req.subharmonic);
    const double pn = clamp_val(req.priority / 8.0, -1.0, 1.0);
    const double an = clamp_val(req.affinity, 0.0, 1.0);
    const double spread = 1.0 + 0.15 * pn + 0.08 * an + (req.interactive ? 0.04 : 0.0);
    return (omega_drive / k) * clamp_val(spread, 0.5, 2.0);
}

// Deterministic integer score in micro units. Every term is bounded, so the
// sum is bounded and llround is always finite.
int64_t score_micro(const FloquetConfig & cfg,
                    const FloquetRequest & req,
                    double alignment,
                    uint32_t wait_ticks,
                    bool overdue) noexcept {
    double s = req.priority * 50000.0;                        // +-400k
    s += clamp_val(alignment, -1.0, 1.0) * 200000.0;          // +-200k
    s += clamp_val(req.affinity, 0.0, 1.0) * 100000.0;        // 0..100k
    if (req.interactive) {
        s += 75000.0;
    }
    const uint32_t aging_steps = std::min<uint32_t>(wait_ticks / cfg.aging_ticks, 16u);
    s += static_cast<double>(aging_steps) * 25000.0;          // 0..400k
    if (overdue) {
        s += 1000000.0;                                      // anti-starvation
    }
    return static_cast<int64_t>(std::llround(s));
}

FloquetStatus validate_config(const FloquetConfig & c) noexcept {
    if (c.period_ticks < 1u || c.period_ticks > (1u << 20)) {
        return FloquetStatus::InvalidPeriod;
    }
    if (c.max_slots < 1u || c.max_slots > 64u) {
        return FloquetStatus::InvalidArgument;
    }
    if (c.max_queue < 1u || c.max_queue > (1u << 20)) {
        return FloquetStatus::InvalidArgument;
    }
    if (!std::isfinite(c.dt) || c.dt <= 0.0 || c.dt > 1.0) {
        return FloquetStatus::InvalidArgument;
    }
    if (!std::isfinite(c.drive_coupling) || c.drive_coupling < 0.0 || c.drive_coupling > 8.0) {
        return FloquetStatus::InvalidArgument;
    }
    if (!std::isfinite(c.oscillator_coupling) ||
        c.oscillator_coupling < 0.0 || c.oscillator_coupling > 8.0) {
        return FloquetStatus::InvalidArgument;
    }
    if (c.max_subharmonic < 1u || c.max_subharmonic > 8u) {
        return FloquetStatus::InvalidArgument;
    }
    if (!std::isfinite(c.lock_tolerance) || c.lock_tolerance <= 0.0 || c.lock_tolerance > kPi) {
        return FloquetStatus::InvalidArgument;
    }
    if (!std::isfinite(c.lock_threshold) || c.lock_threshold < 0.0 || c.lock_threshold > 1.0) {
        return FloquetStatus::InvalidArgument;
    }
    if (c.aging_ticks < 1u) {
        return FloquetStatus::InvalidArgument;
    }
    if (c.fairness_cap < 1u || c.fairness_cap > 64u) {
        return FloquetStatus::InvalidArgument;
    }
    if (!std::isfinite(c.stability_limit) || c.stability_limit <= 0.0 ||
        c.stability_limit > 16.0) {
        return FloquetStatus::InvalidArgument;
    }
    return FloquetStatus::Ok;
}

FloquetStatus validate_request(const FloquetConfig & cfg,
                               const FloquetRequest & r) noexcept {
    if (r.req_id == 0u) {
        return FloquetStatus::InvalidArgument;
    }
    if (r.prefix_hash.size() > 128u) {
        return FloquetStatus::InvalidArgument;
    }
    if (r.decode_budget < 1u || r.decoded_tokens > r.decode_budget) {
        return FloquetStatus::InvalidArgument;
    }
    if (!std::isfinite(r.priority) || r.priority < -8.0 || r.priority > 8.0) {
        return FloquetStatus::InvalidArgument;
    }
    if (!std::isfinite(r.affinity) || r.affinity < 0.0 || r.affinity > 1.0) {
        return FloquetStatus::InvalidArgument;
    }
    if (r.subharmonic < 1u || r.subharmonic > cfg.max_subharmonic) {
        return FloquetStatus::InvalidArgument;
    }
    return FloquetStatus::Ok;
}

// ---------------------------------------------------------------------------
// Minimal SHA-256 (FIPS 180-4) for receipt digests. Internal only.
// ---------------------------------------------------------------------------

struct Sha256 {
    uint32_t h[8] = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
                     0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};
    uint8_t  buf[64] = {};
    size_t   buf_len = 0;
    uint64_t total_bytes = 0;

    static uint32_t rotr(uint32_t x, uint32_t n) noexcept {
        return (x >> n) | (x << (32u - n));
    }

    void block(const uint8_t * p) noexcept {
        static const uint32_t k[64] = {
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
            0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u};
        uint32_t w[64];
        for (uint32_t i = 0; i < 16; ++i) {
            w[i] = (static_cast<uint32_t>(p[i * 4u]) << 24u) |
                   (static_cast<uint32_t>(p[i * 4u + 1u]) << 16u) |
                   (static_cast<uint32_t>(p[i * 4u + 2u]) << 8u) |
                   static_cast<uint32_t>(p[i * 4u + 3u]);
        }
        for (uint32_t i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = h[0], b = h[1], c = h[2], d = h[3];
        uint32_t e = h[4], f = h[5], g = h[6], hh = h[7];
        for (uint32_t i = 0; i < 64; ++i) {
            const uint32_t s1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            const uint32_t ch = (e & f) ^ (~e & g);
            const uint32_t t1 = hh + s1 + ch + k[i] + w[i];
            const uint32_t s0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t t2 = s0 + maj;
            hh = g; g = f; f = e; e = d + t1;
            d = c; c = b; b = a; a = t1 + t2;
        }
        h[0] += a; h[1] += b; h[2] += c; h[3] += d;
        h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
    }

    void update(const uint8_t * p, size_t n) noexcept {
        total_bytes += n;
        while (n > 0) {
            const size_t take = std::min(n, sizeof(buf) - buf_len);
            std::memcpy(buf + buf_len, p, take);
            buf_len += take;
            p += take;
            n -= take;
            if (buf_len == sizeof(buf)) {
                block(buf);
                buf_len = 0;
            }
        }
    }

    std::string hex_final() {
        const uint64_t bits = total_bytes * 8u;
        const uint8_t pad_byte = 0x80u;
        update(&pad_byte, 1);
        const uint8_t zero = 0x00u;
        while (buf_len != 56u) {
            update(&zero, 1);
        }
        uint8_t len_be[8];
        for (int i = 0; i < 8; ++i) {
            len_be[i] = static_cast<uint8_t>((bits >> (56 - 8 * i)) & 0xffu);
        }
        update(len_be, 8);
        static const char * digits = "0123456789abcdef";
        std::string out;
        out.reserve(64);
        for (uint32_t word : h) {
            for (int shift = 28; shift >= 0; shift -= 4) {
                out.push_back(digits[(word >> shift) & 0xfu]);
            }
        }
        return out;
    }
};

std::string sha256_hex(const std::string & data) {
    Sha256 s;
    s.update(reinterpret_cast<const uint8_t *>(data.data()), data.size());
    return s.hex_final();
}

std::string hex_u64(uint64_t v) {
    static const char * digits = "0123456789abcdef";
    std::string out(16, '0');
    for (int i = 15; i >= 0; --i) {
        out[static_cast<size_t>(i)] = digits[v & 0xfu];
        v >>= 4;
    }
    return out;
}

uint64_t double_bits(double v) noexcept {
    uint64_t bits = 0;
    std::memcpy(&bits, &v, sizeof(bits));
    return bits;
}

std::string canonical_plan(const FloquetPlan & p) {
    std::string s;
    s.reserve(256 + p.batch.size() * 48 + p.admitted_ids.size() * 12);
    s += "floquet-v1|status=";
    s += std::to_string(static_cast<int32_t>(p.status));
    s += "|tick=";
    s += std::to_string(p.tick);
    s += "|cycle=";
    s += std::to_string(p.drive_cycle);
    s += "|slots=";
    s += std::to_string(p.effective_slots);
    s += "|r=";
    s += hex_u64(double_bits(p.order_parameter));
    s += "|psi=";
    s += hex_u64(double_bits(p.mean_phase));
    s += "|locked=";
    s += std::to_string(p.locked_slots);
    s += "|sub=";
    s += std::to_string(p.subharmonic_locks);
    s += "|degraded=";
    s += (p.degraded ? "1" : "0");
    s += "|queued=";
    s += std::to_string(p.queued_count);
    s += "|done=";
    s += std::to_string(p.completed_count);
    s += "|batch=";
    for (const FloquetBatchEntry & e : p.batch) {
        s += std::to_string(e.req_id);
        s += ':';
        s += std::to_string(e.slot);
        s += ':';
        s += std::to_string(e.prefix_group);
        s += ':';
        s += std::to_string(e.score_micro);
        s += ':';
        s += std::to_string(e.subharmonic);
        s += ':';
        s += (e.cadence_gated ? "1" : "0");
        s += ';';
    }
    s += "|admitted=";
    for (uint64_t id : p.admitted_ids) {
        s += std::to_string(id);
        s += ',';
    }
    return s;
}

// ---------------------------------------------------------------------------
// Synthetic workload simulation.
// ---------------------------------------------------------------------------

struct SimItem {
    FloquetRequest req;
    uint64_t       seq = 0;
    uint64_t       release = 0;
    uint64_t       last_served = 0; // 0 = never; otherwise tick + 1
    uint32_t       remaining = 1;
    bool           started = false;
    uint64_t       wait = 0;
};

PolicyStats finish_stats(SchedPolicy policy,
                         uint32_t completed,
                         uint32_t starved,
                         const std::vector<uint64_t> & waits,
                         uint32_t admissions,
                         uint32_t sub_dispatches,
                         uint32_t degraded_ticks) {
    PolicyStats st;
    st.policy = policy;
    st.completed = completed;
    st.starved = starved;
    st.total_admissions = admissions;
    st.subharmonic_dispatches = sub_dispatches;
    st.degraded_ticks = degraded_ticks;
    for (uint64_t w : waits) {
        st.max_wait_ticks = std::max<uint32_t>(st.max_wait_ticks,
                                               static_cast<uint32_t>(std::min<uint64_t>(
                                                   w, std::numeric_limits<uint32_t>::max())));
    }
    if (!waits.empty()) {
        const double n = static_cast<double>(waits.size());
        double s1 = 0.0;
        double sq = 0.0;
        for (uint64_t w : waits) {
            const double x =
                static_cast<double>(std::min<uint64_t>(
                    w, std::numeric_limits<uint32_t>::max())) + 1.0;
            s1 += x;
            sq += x * x;
        }
        st.mean_wait_ticks = (s1 - n) / n; // x = wait + 1
        st.jain_fairness = (sq > 0.0) ? (s1 * s1) / (n * sq) : 0.0;
    }
    return st;
}

} // namespace

// ---------------------------------------------------------------------------
// Public status helpers.
// ---------------------------------------------------------------------------

const char * floquet_status_reason(FloquetStatus status) noexcept {
    switch (status) {
        case FloquetStatus::Ok:               return "OK";
        case FloquetStatus::InvalidArgument:  return "NODATA:invalid-argument";
        case FloquetStatus::NonFinitePhase:   return "NODATA:non-finite-phase";
        case FloquetStatus::InvalidPeriod:    return "NODATA:invalid-period";
        case FloquetStatus::Overloaded:       return "NODATA:queue-full";
        case FloquetStatus::DuplicateRequest: return "NODATA:duplicate-request";
        case FloquetStatus::TamperDetected:   return "NODATA:receipt-tamper";
    }
    return "NODATA:unknown-status";
}

const char * floquet_boundary_notice() noexcept {
    return "classical CPU phase-locked periodic scheduler; "
           "no time-crystal, quantum, or thermodynamic claim";
}

// ---------------------------------------------------------------------------
// FloquetScheduler.
// ---------------------------------------------------------------------------

FloquetScheduler::FloquetScheduler(FloquetConfig cfg)
    : cfg_(cfg), cfg_status_(validate_config(cfg)) {}

FloquetStatus FloquetScheduler::enqueue(const FloquetRequest & req, std::string * err) {
    const auto fail = [err](FloquetStatus st) {
        if (err != nullptr) {
            *err = floquet_status_reason(st);
        }
        return st;
    };
    if (cfg_status_ != FloquetStatus::Ok) {
        return fail(cfg_status_);
    }
    const FloquetStatus rs = validate_request(cfg_, req);
    if (rs != FloquetStatus::Ok) {
        return fail(rs);
    }
    for (const Queued & q : queue_) {
        if (q.req.req_id == req.req_id) {
            return fail(FloquetStatus::DuplicateRequest);
        }
    }
    if (queue_.size() >= cfg_.max_queue) {
        return fail(FloquetStatus::Overloaded);
    }
    Queued q;
    q.req = req;
    q.seq = next_seq_++;
    // Deterministic low-discrepancy initial phase from the enqueue sequence.
    const double x = static_cast<double>((q.seq + 1u) % 1000003u) * kGolden;
    q.theta = wrap_2pi(kTwoPi * (x - std::floor(x)));
    q.omega = natural_omega(cfg_, req);
    queue_.push_back(q);
    return FloquetStatus::Ok;
}

FloquetPlan FloquetScheduler::plan_tick() {
    FloquetPlan plan;
    plan.tick = tick_;
    plan.queued_count = static_cast<uint32_t>(queue_.size());
    plan.completed_count = completed_;
    if (cfg_status_ != FloquetStatus::Ok) {
        plan.status = cfg_status_;
        plan.refusal_reason = floquet_status_reason(cfg_status_);
        plan.receipt_digest = compute_plan_digest(plan);
        return plan;
    }

    const uint32_t period = cfg_.period_ticks;
    const double phi = drive_phase(tick_, period);
    // Lock diagnostics are taken after the step, so compare against the drive
    // phase of the next tick: a locked oscillator then has a constant error.
    const double phi_next = drive_phase(tick_ + 1u, period);
    plan.drive_cycle = tick_ / period;

    // Order parameter of the incoming field.
    double sx = 0.0;
    double sy = 0.0;
    for (const Queued & q : queue_) {
        sx += std::cos(q.theta);
        sy += std::sin(q.theta);
    }
    double r = queue_.empty() ? 0.0
                             : clamp_val(std::hypot(sx, sy) / static_cast<double>(queue_.size()),
                                         0.0, 1.0);
    double psi = (sx == 0.0 && sy == 0.0) ? 0.0 : wrap_2pi(std::atan2(sy, sx));

    // Advance every oscillator by one bounded classical step.
    for (Queued & q : queue_) {
        if (q.wait_ticks != std::numeric_limits<uint32_t>::max()) {
            ++q.wait_ticks;
        }
        const double k = static_cast<double>(q.req.subharmonic);
        q.omega = natural_omega(cfg_, q.req);
        double dtheta = cfg_.dt * (q.omega
                                   + cfg_.drive_coupling * std::sin(phi - k * q.theta)
                                   + cfg_.oscillator_coupling * r * std::sin(psi - q.theta));
        if (!std::isfinite(dtheta)) {
            plan.status = FloquetStatus::NonFinitePhase;
            plan.refusal_reason = floquet_status_reason(FloquetStatus::NonFinitePhase);
            plan.receipt_digest = compute_plan_digest(plan);
            return plan;
        }
        dtheta = clamp_val(dtheta, -cfg_.stability_limit, cfg_.stability_limit);
        q.theta = wrap_2pi(q.theta + dtheta);
        if (!std::isfinite(q.theta)) {
            plan.status = FloquetStatus::NonFinitePhase;
            plan.refusal_reason = floquet_status_reason(FloquetStatus::NonFinitePhase);
            plan.receipt_digest = compute_plan_digest(plan);
            return plan;
        }
        q.phase_step = dtheta;
        q.lock_error = wrap_pi(k * q.theta - phi_next);
        q.alignment = std::cos(q.lock_error);
        q.locked_ratio =
            (std::fabs(q.lock_error) <= cfg_.lock_tolerance) ? q.req.subharmonic : 0u;
    }

    // Post-step order parameter and lock census.
    sx = 0.0;
    sy = 0.0;
    for (const Queued & q : queue_) {
        sx += std::cos(q.theta);
        sy += std::sin(q.theta);
    }
    r = queue_.empty() ? 0.0
                      : clamp_val(std::hypot(sx, sy) / static_cast<double>(queue_.size()),
                                  0.0, 1.0);
    psi = (sx == 0.0 && sy == 0.0) ? 0.0 : wrap_2pi(std::atan2(sy, sx));
    plan.order_parameter = r;
    plan.mean_phase = psi;
    plan.degraded = (r < cfg_.lock_threshold);
    for (const Queued & q : queue_) {
        if (q.locked_ratio != 0u) {
            ++plan.locked_slots;
            if (q.locked_ratio > 1u) {
                ++plan.subharmonic_locks;
            }
        }
    }

    plan.slots.reserve(queue_.size());
    for (const Queued & q : queue_) {
        FloquetSlot s;
        s.req_id = q.req.req_id;
        s.phase = q.theta;
        s.omega = q.omega;
        s.phase_step = q.phase_step;
        s.lock_error = q.lock_error;
        s.alignment = q.alignment;
        s.subharmonic = q.req.subharmonic;
        s.locked_ratio = q.locked_ratio;
        s.locked = (q.locked_ratio != 0u);
        plan.slots.push_back(s);
    }
    slots_ = plan.slots;

    // Candidate scoring. In degraded mode the field cannot lock, so fall back
    // to fairness-first ordering instead of pretending to phase-schedule.
    struct Cand {
        size_t   idx = 0;
        int64_t  score = 0;
        bool     gated = false;
        bool     bypass = false; // overdue periodic fallback
    };
    std::vector<Cand> cands;
    cands.reserve(queue_.size());
    for (size_t i = 0; i < queue_.size(); ++i) {
        const Queued & q = queue_[i];
        const uint32_t k = q.req.subharmonic;
        // Classical periodic cadence: k == 1 runs every tick; k > 1 is
        // serviced on the single tick aligned with its k*P period.
        const bool cadence_open =
            (k == 1u) ||
            ((tick_ % (static_cast<uint64_t>(k) * period)) == 0u);
        const bool late =
            (k > 1u) &&
            (static_cast<uint64_t>(q.wait_ticks) >= static_cast<uint64_t>(k) * period);
        // The anti-starvation bonus applies only when a periodic window was
        // missed: the request is late and the cadence gate is currently shut.
        const bool bypass = !plan.degraded && !cadence_open && late;
        Cand c;
        c.idx = i;
        c.score = score_micro(cfg_, q.req, q.alignment, q.wait_ticks, bypass);
        c.gated = !plan.degraded && !cadence_open && !late;
        c.bypass = bypass;
        cands.push_back(c);
    }

    if (plan.degraded) {
        std::stable_sort(cands.begin(), cands.end(),
                         [this](const Cand & a, const Cand & b) {
                             const Queued & qa = queue_[a.idx];
                             const Queued & qb = queue_[b.idx];
                             if (qa.wait_ticks != qb.wait_ticks) {
                                 return qa.wait_ticks > qb.wait_ticks;
                             }
                             if (qa.seq != qb.seq) {
                                 return qa.seq < qb.seq;
                             }
                             return qa.req.req_id < qb.req.req_id;
                         });
    } else {
        std::stable_sort(cands.begin(), cands.end(),
                         [this](const Cand & a, const Cand & b) {
                             if (a.score != b.score) {
                                 return a.score > b.score;
                             }
                             const Queued & qa = queue_[a.idx];
                             const Queued & qb = queue_[b.idx];
                             if (qa.req.prefix_hash != qb.req.prefix_hash) {
                                 return qa.req.prefix_hash < qb.req.prefix_hash;
                             }
                             if (qa.seq != qb.seq) {
                                 return qa.seq < qb.seq;
                             }
                             return qa.req.req_id < qb.req.req_id;
                         });
    }

    std::map<std::string, uint32_t> group_counts;
    std::vector<std::string> group_order;
    for (const Cand & c : cands) {
        if (plan.batch.size() >= cfg_.max_slots) {
            break;
        }
        if (c.gated) {
            continue;
        }
        Queued & q = queue_[c.idx];
        uint32_t & used = group_counts[q.req.prefix_hash];
        if (used >= cfg_.fairness_cap) {
            continue;
        }
        ++used;
        uint32_t group = 0;
        bool seen = false;
        for (size_t g = 0; g < group_order.size(); ++g) {
            if (group_order[g] == q.req.prefix_hash) {
                group = static_cast<uint32_t>(g);
                seen = true;
                break;
            }
        }
        if (!seen) {
            group = static_cast<uint32_t>(group_order.size());
            group_order.push_back(q.req.prefix_hash);
        }
        FloquetBatchEntry e;
        e.req_id = q.req.req_id;
        e.slot = static_cast<uint32_t>(plan.batch.size());
        e.prefix_group = group;
        e.score_micro = c.score;
        e.subharmonic = q.req.subharmonic;
        e.cadence_gated = c.bypass;
        plan.batch.push_back(e);
        plan.admitted_ids.push_back(q.req.req_id);
        q.wait_ticks = 0;
    }
    plan.effective_slots = static_cast<uint32_t>(plan.batch.size());

    ++tick_;
    plan.receipt_digest = compute_plan_digest(plan);
    return plan;
}

bool FloquetScheduler::mark_completed(uint64_t req_id) {
    for (auto it = queue_.begin(); it != queue_.end(); ++it) {
        if (it->req.req_id == req_id) {
            queue_.erase(it);
            ++completed_;
            return true;
        }
    }
    return false;
}

std::string compute_plan_digest(const FloquetPlan & plan) {
    return sha256_hex(canonical_plan(plan));
}

bool verify_plan_digest(const FloquetPlan & plan) {
    return !plan.receipt_digest.empty() &&
           plan.receipt_digest == compute_plan_digest(plan);
}

const char * sched_policy_name(SchedPolicy policy) noexcept {
    switch (policy) {
        case SchedPolicy::RoundRobin:     return "round-robin";
        case SchedPolicy::StaticPriority: return "static-priority";
        case SchedPolicy::FloquetPhase:   return "floquet-phase";
    }
    return "unknown-policy";
}

PolicyStats run_synthetic_workload(const std::vector<WorkloadItem> & workload,
                                   SchedPolicy policy,
                                   FloquetConfig cfg,
                                   uint32_t horizon_ticks) {
    std::vector<WorkloadItem> items = workload;
    std::stable_sort(items.begin(), items.end(),
                     [](const WorkloadItem & a, const WorkloadItem & b) {
                         return a.release_tick < b.release_tick;
                     });

    FloquetScheduler scheduler(cfg);
    std::vector<SimItem> active;
    std::vector<uint64_t> waits;
    uint32_t completed = 0;
    uint32_t admissions = 0;
    uint32_t sub_dispatches = 0;
    uint32_t degraded_ticks = 0;
    size_t next = 0;

    const auto record_start = [&waits](SimItem & it, uint64_t tick) {
        if (!it.started) {
            it.started = true;
            it.wait = tick - it.release;
            waits.push_back(it.wait);
        }
    };

    for (uint32_t t = 0; t < horizon_ticks; ++t) {
        while (next < items.size() && items[next].release_tick <= t) {
            if (policy == SchedPolicy::FloquetPhase) {
                const FloquetStatus st = scheduler.enqueue(items[next].request);
                if (st != FloquetStatus::Ok) {
                    ++next;
                    continue;
                }
            }
            SimItem it;
            it.req = items[next].request;
            it.seq = next;
            it.release = items[next].release_tick;
            it.remaining = items[next].request.decode_budget;
            active.push_back(it);
            ++next;
        }

        if (policy == SchedPolicy::FloquetPhase) {
            const FloquetPlan plan = scheduler.plan_tick();
            if (plan.degraded) {
                ++degraded_ticks;
            }
            std::vector<uint64_t> finished;
            for (uint64_t id : plan.admitted_ids) {
                for (SimItem & it : active) {
                    if (it.req.req_id != id) {
                        continue;
                    }
                    ++admissions;
                    if (it.req.subharmonic > 1u) {
                        ++sub_dispatches;
                    }
                    record_start(it, t);
                    if (it.remaining > 0u) {
                        --it.remaining;
                    }
                    if (it.remaining == 0u) {
                        finished.push_back(id);
                    }
                    break;
                }
            }
            for (uint64_t id : finished) {
                scheduler.mark_completed(id);
                ++completed;
                for (auto it = active.begin(); it != active.end(); ++it) {
                    if (it->req.req_id == id) {
                        active.erase(it);
                        break;
                    }
                }
            }
        } else {
            std::vector<size_t> order(active.size());
            std::iota(order.begin(), order.end(), size_t{0});
            if (policy == SchedPolicy::StaticPriority) {
                std::stable_sort(order.begin(), order.end(),
                                 [&active](size_t a, size_t b) {
                                     const double pa = active[a].req.priority;
                                     const double pb = active[b].req.priority;
                                     if (pa != pb) {
                                         return pa > pb;
                                     }
                                     return active[a].seq < active[b].seq;
                                 });
            } else {
                // Rotating round-robin: least recently served first.
                std::stable_sort(order.begin(), order.end(),
                                 [&active](size_t a, size_t b) {
                                     if (active[a].last_served != active[b].last_served) {
                                         return active[a].last_served < active[b].last_served;
                                     }
                                     return active[a].seq < active[b].seq;
                                 });
            }
            const size_t take = std::min<size_t>(cfg.max_slots, order.size());
            std::vector<uint64_t> finished;
            for (size_t j = 0; j < take; ++j) {
                SimItem & it = active[order[j]];
                ++admissions;
                if (it.req.subharmonic > 1u) {
                    ++sub_dispatches;
                }
                record_start(it, t);
                it.last_served = static_cast<uint64_t>(t) + 1u;
                if (it.remaining > 0u) {
                    --it.remaining;
                }
                if (it.remaining == 0u) {
                    finished.push_back(it.req.req_id);
                    ++completed;
                }
            }
            for (uint64_t id : finished) {
                for (auto it = active.begin(); it != active.end(); ++it) {
                    if (it->req.req_id == id) {
                        active.erase(it);
                        break;
                    }
                }
            }
        }
    }

    uint32_t starved = 0;
    for (const SimItem & it : active) {
        if (!it.started) {
            ++starved;
        }
    }
    return finish_stats(policy, completed, starved, waits, admissions,
                        sub_dispatches, degraded_ticks);
}

} // namespace floquet
} // namespace cyber_llama
