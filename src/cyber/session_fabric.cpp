// SPDX-License-Identifier: MIT
// Clean-room cyber-llama session fabric scheduler implementation.
// Deterministic classical CPU C++17: no threads, wall clock, randomness, or
// external model-format headers.
#include "cyber_llama/session_fabric.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <map>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace cyber_llama::session_fabric {

namespace {

// ---------------------------------------------------------------------------
// Self-contained SHA-256 (FIPS 180-4), used for canonical receipts/digests.
// ---------------------------------------------------------------------------

inline uint32_t rotr32(uint32_t x, uint32_t n) noexcept {
    return (x >> n) | (x << (32u - n));
}

std::string sha256_hex(const std::string & data) {
    static constexpr uint32_t k[64] = {
        0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
        0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
        0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
        0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
        0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
        0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
        0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
        0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
    };
    uint32_t h[8] = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u
    };
    std::string msg = data;
    const uint64_t bit_len = static_cast<uint64_t>(msg.size()) * 8ULL;
    msg.push_back(static_cast<char>(0x80));
    while ((msg.size() % 64u) != 56u) {
        msg.push_back(static_cast<char>(0));
    }
    for (int i = 7; i >= 0; --i) {
        msg.push_back(static_cast<char>((bit_len >> (i * 8)) & 0xffu));
    }
    for (size_t off = 0; off < msg.size(); off += 64u) {
        uint32_t w[64];
        for (size_t i = 0; i < 16u; ++i) {
            w[i] = (static_cast<uint32_t>(static_cast<unsigned char>(msg[off + i * 4u])) << 24) |
                   (static_cast<uint32_t>(static_cast<unsigned char>(msg[off + i * 4u + 1u])) << 16) |
                   (static_cast<uint32_t>(static_cast<unsigned char>(msg[off + i * 4u + 2u])) << 8) |
                   static_cast<uint32_t>(static_cast<unsigned char>(msg[off + i * 4u + 3u]));
        }
        for (size_t i = 16u; i < 64u; ++i) {
            const uint32_t s0 = rotr32(w[i - 15u], 7u) ^ rotr32(w[i - 15u], 18u) ^ (w[i - 15u] >> 3u);
            const uint32_t s1 = rotr32(w[i - 2u], 17u) ^ rotr32(w[i - 2u], 19u) ^ (w[i - 2u] >> 10u);
            w[i] = w[i - 16u] + s0 + w[i - 7u] + s1;
        }
        uint32_t a = h[0], b = h[1], c = h[2], d = h[3];
        uint32_t e = h[4], f = h[5], g = h[6], hh = h[7];
        for (size_t i = 0; i < 64u; ++i) {
            const uint32_t S1 = rotr32(e, 6u) ^ rotr32(e, 11u) ^ rotr32(e, 25u);
            const uint32_t ch = (e & f) ^ ((~e) & g);
            const uint32_t temp1 = hh + S1 + ch + k[i] + w[i];
            const uint32_t S0 = rotr32(a, 2u) ^ rotr32(a, 13u) ^ rotr32(a, 22u);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t temp2 = S0 + maj;
            hh = g; g = f; f = e; e = d + temp1;
            d = c; c = b; b = a; a = temp1 + temp2;
        }
        h[0] += a; h[1] += b; h[2] += c; h[3] += d;
        h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
    }
    static const char hex[] = "0123456789abcdef";
    std::string out;
    out.reserve(64u);
    for (int i = 0; i < 8; ++i) {
        for (int shift = 28; shift >= 0; shift -= 4) {
            out.push_back(hex[(h[i] >> shift) & 0xfu]);
        }
    }
    return out;
}

bool is_lower_sha256_hex(const std::string & s) noexcept {
    if (s.size() != 64u) return false;
    for (char c : s) {
        if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) return false;
    }
    return true;
}

struct CanonWriter {
    std::string buf;

    void u8(uint8_t v) { buf.push_back(static_cast<char>(v)); }
    void b(bool v) { u8(v ? 1u : 0u); }
    void u32(uint32_t v) {
        for (int i = 0; i < 4; ++i) buf.push_back(static_cast<char>((v >> (i * 8)) & 0xffu));
    }
    void i32(int32_t v) { u32(static_cast<uint32_t>(v)); }
    void u64(uint64_t v) {
        for (int i = 0; i < 8; ++i) buf.push_back(static_cast<char>((v >> (i * 8)) & 0xffu));
    }
    void str(const std::string & s) {
        u64(static_cast<uint64_t>(s.size()));
        buf.append(s);
    }
};

std::string format_reason(const char * code, const std::string & detail) {
    std::string out(code);
    if (!detail.empty()) {
        out += ":";
        out += detail;
    }
    return out;
}

} // namespace

const char * status_name(Status status) noexcept {
    switch (status) {
        case Status::Ok: return "Ok";
        case Status::InvalidArgument: return "InvalidArgument";
        case Status::Duplicate: return "Duplicate";
        case Status::Overflow: return "Overflow";
        case Status::NotFound: return "NotFound";
        case Status::InvalidState: return "InvalidState";
        case Status::ModelUnknown: return "ModelUnknown";
        case Status::ModelNotResident: return "ModelNotResident";
        case Status::UnknownKv: return "UnknownKv";
        case Status::KvBudgetExceeded: return "KvBudgetExceeded";
        case Status::InvalidTick: return "InvalidTick";
        case Status::InvalidConfig: return "InvalidConfig";
        case Status::ReceiptMissing: return "ReceiptMissing";
        case Status::ReceiptMalformed: return "ReceiptMalformed";
        case Status::ReceiptTampered: return "ReceiptTampered";
    }
    return "Unknown";
}

bool is_terminal_state(SessionState state) noexcept {
    return state == SessionState::Completed || state == SessionState::Cancelled || state == SessionState::Expired;
}

const char * session_state_name(SessionState state) noexcept {
    switch (state) {
        case SessionState::Queued: return "Queued";
        case SessionState::Active: return "Active";
        case SessionState::Prefill: return "Prefill";
        case SessionState::Decoding: return "Decoding";
        case SessionState::Paused: return "Paused";
        case SessionState::Preempted: return "Preempted";
        case SessionState::Completed: return "Completed";
        case SessionState::Cancelled: return "Cancelled";
        case SessionState::Expired: return "Expired";
    }
    return "Unknown";
}

const char * priority_class_name(PriorityClass priority) noexcept {
    switch (priority) {
        case PriorityClass::Interactive: return "Interactive";
        case PriorityClass::Normal: return "Normal";
        case PriorityClass::Background: return "Background";
    }
    return "Unknown";
}

namespace {

uint32_t clamp_u32(uint32_t v, uint32_t lo, uint32_t hi) noexcept {
    if (v < lo) return lo;
    if (v > hi) return hi;
    return v;
}

} // namespace

struct SessionFabricScheduler::Impl {
    struct Session {
        std::string   key;
        std::string   req_id;
        uint64_t      session_id = 0ULL;
        PriorityClass priority = PriorityClass::Normal;
        uint32_t      priority_weight = 1u;
        std::string   tenant;
        std::string   group;
        uint64_t      arrival_seq = 0ULL;
        uint64_t      arrival_tick = 0ULL;
        uint64_t      deadline_ticks = 0ULL;
        uint64_t      max_wait_ticks = 0ULL;
        std::string   prefix_hash;
        std::string   model_id = "default";
        uint32_t      prompt_tokens = 0u;
        uint32_t      prefilled_tokens = 0u;
        uint32_t      decode_budget = 0u;
        uint32_t      decoded_tokens = 0u;
        uint32_t      context_tokens = 0u;
        uint64_t      kv_bytes = 0ULL;
        SessionState  state = SessionState::Queued;
        bool          holds_slot = false;
        bool          resume_pending = false;
        uint64_t      wait_ticks = 0ULL;
        uint64_t      served_tokens = 0ULL;
        uint64_t      admitted_tick = 0ULL;
        uint32_t      preemption_count = 0u;
        uint32_t      reused_tokens = 0u;
    };

    struct Model {
        ModelDescriptor desc{};
        uint64_t prefill_tokens_dispatched = 0ULL;
        uint64_t decode_tokens_dispatched = 0ULL;
        uint64_t preemptions = 0ULL;
        uint64_t refused_nonresident = 0ULL;
    };

    SessionFabricConfig cfg;
    bool config_valid = true;
    std::string config_error;
    std::string config_digest;

    std::map<std::string, Session> sessions;
    std::map<uint64_t, std::string> id_by_num;
    std::map<std::string, Model> models;
    std::map<std::string, uint64_t> prefix_cache_tokens; // model \x1f prefix -> max prefilled

    uint64_t next_arrival_seq = 1ULL;
    uint64_t last_tick = 0ULL;
    bool has_last_tick = false;
    uint64_t tick_cycles = 0ULL;

    // Cumulative counters.
    uint64_t total_enqueued = 0ULL;
    uint64_t total_admitted = 0ULL;
    uint64_t total_completed = 0ULL;
    uint64_t total_prefill_tokens = 0ULL;
    uint64_t total_decode_tokens = 0ULL;
    uint64_t total_prefill_chunks = 0ULL;
    uint64_t total_wait_ticks = 0ULL;
    uint64_t max_wait_ticks_observed = 0ULL;
    uint64_t total_prefix_reuse_hits = 0ULL;
    uint64_t total_prefix_reuse_tokens = 0ULL;
    uint64_t total_preemptions = 0ULL;
    uint64_t total_deadline_expirations = 0ULL;
    uint64_t total_refusals = 0ULL;
    FairShareServed cumulative_served{};

    // Adaptive controller runtime state.
    uint32_t adaptive_chunk = 0u;
    uint32_t adaptive_slots = 0u;
    uint32_t adaptive_adjustments = 0u;
    uint32_t adaptive_high_streak = 0u;
    uint32_t adaptive_headroom_streak = 0u;
    uint64_t adaptive_obs_kv_pressure_bps = 0ULL;
    uint64_t adaptive_obs_queue_wait = 0ULL;
    std::string adaptive_reason = "NODATA:adaptive-disabled";

    static uint32_t class_weight(const SessionFabricConfig & c, PriorityClass p) noexcept {
        switch (p) {
            case PriorityClass::Interactive: return c.interactive_weight;
            case PriorityClass::Normal: return c.normal_weight;
            case PriorityClass::Background: return c.background_weight;
        }
        return c.normal_weight;
    }

    static bool is_active_state(SessionState s) noexcept {
        return s == SessionState::Active || s == SessionState::Prefill || s == SessionState::Decoding;
    }

    static std::string prefix_key(const std::string & model_id, const std::string & prefix_hash) {
        std::string k = model_id;
        k.push_back('\x1f');
        k += prefix_hash;
        return k;
    }

    static std::string session_key(const SessionRequest & r) {
        if (!r.req_id.empty()) return r.req_id;
        if (r.session_id != 0ULL) return "sid:" + std::to_string(r.session_id);
        return std::string();
    }

    static SessionSnapshot snapshot_of(const Session & s) {
        SessionSnapshot snap;
        snap.req_id = s.key;
        snap.session_id = s.session_id;
        snap.priority = s.priority;
        snap.priority_weight = s.priority_weight;
        snap.tenant = s.tenant;
        snap.prefix_hash = s.prefix_hash;
        snap.model_id = s.model_id;
        snap.state = s.state;
        snap.prompt_tokens = s.prompt_tokens;
        snap.prefilled_tokens = s.prefilled_tokens;
        snap.decode_budget = s.decode_budget;
        snap.decoded_tokens = s.decoded_tokens;
        snap.context_tokens = s.context_tokens;
        snap.kv_bytes = s.kv_bytes;
        snap.arrival_seq = s.arrival_seq;
        snap.arrival_tick = s.arrival_tick;
        snap.admitted_tick = s.admitted_tick;
        snap.deadline_ticks = s.deadline_ticks;
        snap.max_wait_ticks = s.max_wait_ticks;
        snap.wait_ticks = s.wait_ticks;
        snap.served_tokens = s.served_tokens;
        snap.preemption_count = s.preemption_count;
        snap.resume_pending = s.resume_pending;
        snap.holds_slot = s.holds_slot;
        return snap;
    }

    static std::string make_config_digest(const SessionFabricConfig & c) {
        CanonWriter w;
        w.str("cyber.session_fabric.config.v1");
        w.u32(c.max_active_sessions);
        w.u32(c.max_prefill_chunks_per_tick);
        w.u32(c.prefill_token_budget);
        w.u32(c.max_prefill_chunk_tokens);
        w.u32(c.decode_token_budget_per_tick);
        w.u64(c.kv_memory_budget_bytes);
        w.u64(c.default_kv_bytes_per_token);
        w.u32(c.max_sessions_per_prefix_group);
        w.u32(c.max_sessions_per_tenant);
        w.u32(c.interactive_weight);
        w.u32(c.normal_weight);
        w.u32(c.background_weight);
        w.u64(c.default_max_wait_ticks);
        w.u32(c.max_priority_weight);
        const AdaptiveConfig & a = c.adaptive;
        w.b(a.enabled);
        w.u32(a.min_prefill_chunk_tokens);
        w.u32(a.max_prefill_chunk_tokens);
        w.u32(a.step_prefill_chunk_tokens);
        w.u32(a.min_active_slots);
        w.u32(a.max_active_slots);
        w.u32(a.step_active_slots);
        w.u32(a.hysteresis_ticks);
        w.u64(a.high_kv_pressure_bps);
        w.u64(a.low_kv_pressure_bps);
        w.u64(a.high_queue_wait_ticks);
        w.u64(a.low_queue_wait_ticks);
        w.u64(a.low_vram_free_bytes);
        w.u64(a.high_vram_free_bytes);
        w.u64(a.high_cost_micros);
        w.u64(a.low_cost_micros);
        return sha256_hex(w.buf);
    }

    void validate_config() {
        config_valid = true;
        config_error.clear();
        const SessionFabricConfig & c = cfg;
        if (c.max_active_sessions == 0u || c.max_active_sessions > 4096u) {
            config_valid = false;
            config_error = "RED:invalid-max-active-sessions";
        } else if (c.max_prefill_chunks_per_tick == 0u || c.max_prefill_chunks_per_tick > 4096u) {
            config_valid = false;
            config_error = "RED:invalid-max-prefill-chunks";
        } else if (c.prefill_token_budget == 0u) {
            config_valid = false;
            config_error = "RED:invalid-prefill-token-budget";
        } else if (c.max_prefill_chunk_tokens == 0u) {
            config_valid = false;
            config_error = "RED:invalid-max-prefill-chunk-tokens";
        } else if (c.interactive_weight == 0u || c.normal_weight == 0u || c.background_weight == 0u) {
            config_valid = false;
            config_error = "RED:invalid-priority-weight";
        } else if (c.default_max_wait_ticks == 0ULL) {
            config_valid = false;
            config_error = "RED:invalid-default-max-wait-ticks";
        } else if (c.max_priority_weight == 0u) {
            config_valid = false;
            config_error = "RED:invalid-max-priority-weight";
        } else if (c.adaptive.enabled) {
            const AdaptiveConfig & a = c.adaptive;
            if (a.min_prefill_chunk_tokens == 0u || a.max_prefill_chunk_tokens < a.min_prefill_chunk_tokens ||
                a.step_prefill_chunk_tokens == 0u) {
                config_valid = false;
                config_error = "RED:invalid-adaptive-chunk-bounds";
            } else if (a.min_active_slots == 0u || a.max_active_slots < a.min_active_slots ||
                       a.step_active_slots == 0u) {
                config_valid = false;
                config_error = "RED:invalid-adaptive-slot-bounds";
            } else if (a.hysteresis_ticks == 0u) {
                config_valid = false;
                config_error = "RED:invalid-adaptive-hysteresis";
            } else if (a.high_kv_pressure_bps > 10000ULL || a.low_kv_pressure_bps > a.high_kv_pressure_bps) {
                config_valid = false;
                config_error = "RED:invalid-adaptive-kv-pressure-bounds";
            } else if (a.high_queue_wait_ticks < a.low_queue_wait_ticks) {
                config_valid = false;
                config_error = "RED:invalid-adaptive-wait-bounds";
            } else if (a.high_vram_free_bytes < a.low_vram_free_bytes) {
                config_valid = false;
                config_error = "RED:invalid-adaptive-vram-bounds";
            } else if (a.high_cost_micros < a.low_cost_micros) {
                config_valid = false;
                config_error = "RED:invalid-adaptive-cost-bounds";
            }
        }
        config_digest = make_config_digest(cfg);
        adaptive_chunk = cfg.max_prefill_chunk_tokens;
        adaptive_slots = cfg.max_active_sessions;
        if (cfg.adaptive.enabled && config_valid) {
            adaptive_chunk = clamp_u32(cfg.max_prefill_chunk_tokens,
                                       cfg.adaptive.min_prefill_chunk_tokens,
                                       cfg.adaptive.max_prefill_chunk_tokens);
            const uint32_t slot_hi = std::min(cfg.adaptive.max_active_slots, cfg.max_active_sessions);
            adaptive_slots = clamp_u32(cfg.max_active_sessions,
                                       std::min(cfg.adaptive.min_active_slots, slot_hi), slot_hi);
        }
    }

    Impl(SessionFabricConfig c) : cfg(std::move(c)) {
        validate_config();
        Model def;
        def.desc.model_id = "default";
        def.desc.resident = true;
        def.desc.weight_bytes = 0ULL;
        def.desc.max_slots = 0u;
        def.desc.kv_memory_budget_bytes = 0ULL;
        def.desc.load_priority = 0u;
        models["default"] = def;
    }

    uint32_t effective_chunk_tokens() const {
        if (cfg.adaptive.enabled && config_valid) {
            return std::min(clamp_u32(adaptive_chunk,
                                      cfg.adaptive.min_prefill_chunk_tokens,
                                      cfg.adaptive.max_prefill_chunk_tokens),
                            cfg.prefill_token_budget);
        }
        return std::min(cfg.max_prefill_chunk_tokens, cfg.prefill_token_budget);
    }

    uint32_t effective_active_slots() const {
        if (cfg.adaptive.enabled && config_valid) {
            const uint32_t slot_hi = std::min(cfg.adaptive.max_active_slots, cfg.max_active_sessions);
            const uint32_t eff = clamp_u32(adaptive_slots,
                                           std::min(cfg.adaptive.min_active_slots, slot_hi), slot_hi);
            return eff;
        }
        return cfg.max_active_sessions;
    }

    uint64_t kv_used() const {
        uint64_t used = 0ULL;
        for (const auto & kv : sessions) {
            if (kv.second.holds_slot) {
                const uint64_t b = kv.second.kv_bytes;
                if (used > std::numeric_limits<uint64_t>::max() - b) return std::numeric_limits<uint64_t>::max();
                used += b;
            }
        }
        return used;
    }

    uint64_t kv_used_model(const std::string & model_id) const {
        uint64_t used = 0ULL;
        for (const auto & kv : sessions) {
            const Session & s = kv.second;
            if (s.holds_slot && s.model_id == model_id) {
                const uint64_t b = s.kv_bytes;
                if (used > std::numeric_limits<uint64_t>::max() - b) return std::numeric_limits<uint64_t>::max();
                used += b;
            }
        }
        return used;
    }

    uint32_t active_total() const {
        uint32_t n = 0u;
        for (const auto & kv : sessions) {
            if (kv.second.holds_slot) ++n;
        }
        return n;
    }

    uint32_t active_model(const std::string & model_id) const {
        uint32_t n = 0u;
        for (const auto & kv : sessions) {
            if (kv.second.holds_slot && kv.second.model_id == model_id) ++n;
        }
        return n;
    }

    uint32_t active_prefix_group(const std::string & model_id, const std::string & prefix_hash) const {
        if (prefix_hash.empty()) return 0u;
        uint32_t n = 0u;
        for (const auto & kv : sessions) {
            const Session & s = kv.second;
            if (s.holds_slot && s.model_id == model_id && s.prefix_hash == prefix_hash) ++n;
        }
        return n;
    }

    uint32_t active_tenant(const std::string & tenant) const {
        if (tenant.empty()) return 0u;
        uint32_t n = 0u;
        for (const auto & kv : sessions) {
            if (kv.second.holds_slot && kv.second.tenant == tenant) ++n;
        }
        return n;
    }

    Session * find_session(const std::string & id) {
        auto it = sessions.find(id);
        if (it != sessions.end()) return &it->second;
        return nullptr;
    }

    const Session * find_session_const(const std::string & id) const {
        auto it = sessions.find(id);
        if (it != sessions.end()) return &it->second;
        return nullptr;
    }

    Session * find_by_num(uint64_t sid) {
        auto it = id_by_num.find(sid);
        if (it == id_by_num.end()) return nullptr;
        auto sit = sessions.find(it->second);
        if (sit == sessions.end()) return nullptr;
        return &sit->second;
    }

    const Session * find_by_num_const(uint64_t sid) const {
        auto it = id_by_num.find(sid);
        if (it == id_by_num.end()) return nullptr;
        auto sit = sessions.find(it->second);
        if (sit == sessions.end()) return nullptr;
        return &sit->second;
    }

    void release_slot(Session & s) {
        s.holds_slot = false;
    }

    // Fair-share ratio numerator/denominator (no floating point).
    void fair_parts(const Session & s, uint64_t tick, uint64_t & num, uint64_t & den) const {
        uint64_t wait = s.wait_ticks;
        if (wait > 1000000000ULL) wait = 1000000000ULL;
        uint64_t age = 0ULL;
        if (s.holds_slot && tick >= s.admitted_tick) {
            age = tick - s.admitted_tick;
            if (age > 1000000000ULL) age = 1000000000ULL;
        }
        // Weighted fair-share with linear aging; denominator grows with
        // cumulative service so every class reaches its weighted share.
        const uint64_t w = static_cast<uint64_t>(s.priority_weight);
        num = w * (1ULL + wait + age);
        den = 1ULL + s.served_tokens;
    }

    static int cmp_ratio(uint64_t anum, uint64_t aden, uint64_t bnum, uint64_t bden) noexcept {
        // Cross multiply with 128-bit to avoid overflow.
        const unsigned __int128 lhs = static_cast<unsigned __int128>(anum) * bden;
        const unsigned __int128 rhs = static_cast<unsigned __int128>(bnum) * aden;
        if (lhs > rhs) return -1; // a has higher score
        if (lhs < rhs) return 1;
        return 0;
    }

    // Returns true if a should be served before b.
    bool fair_better(const Session & a, const Session & b, uint64_t tick) const {
        const bool a_starved = a.wait_ticks >= a.max_wait_ticks;
        const bool b_starved = b.wait_ticks >= b.max_wait_ticks;
        if (a_starved != b_starved) return a_starved;
        if (a_starved && b_starved && a.wait_ticks != b.wait_ticks) return a.wait_ticks > b.wait_ticks;
        uint64_t an = 0, ad = 1, bn = 0, bd = 1;
        fair_parts(a, tick, an, ad);
        fair_parts(b, tick, bn, bd);
        const int r = cmp_ratio(an, ad, bn, bd);
        if (r != 0) return r < 0;
        const uint32_t ar = static_cast<uint32_t>(a.priority);
        const uint32_t br = static_cast<uint32_t>(b.priority);
        if (ar != br) return ar < br;
        if (a.arrival_seq != b.arrival_seq) return a.arrival_seq < b.arrival_seq;
        return a.key < b.key;
    }

    bool admission_better(const Session & a, const Session & b, uint64_t tick,
                          const std::set<std::string> & active_groups,
                          const std::map<std::string, uint32_t> & prefix_demand) const {
        const bool a_starved = a.wait_ticks >= a.max_wait_ticks;
        const bool b_starved = b.wait_ticks >= b.max_wait_ticks;
        if (a_starved != b_starved) return a_starved;
        if (a_starved && b_starved && a.wait_ticks != b.wait_ticks) return a.wait_ticks > b.wait_ticks;
        uint64_t an = 0, ad = 1, bn = 0, bd = 1;
        fair_parts(a, tick, an, ad);
        fair_parts(b, tick, bn, bd);
        const int r = cmp_ratio(an, ad, bn, bd);
        if (r != 0) return r < 0;
        const uint32_t ar = static_cast<uint32_t>(a.priority);
        const uint32_t br = static_cast<uint32_t>(b.priority);
        if (ar != br) return ar < br;
        // Prefix-group affinity: prefer the prefix group with more demand so
        // same-prefix sessions are batched together for KV reuse.
        uint32_t adem = 0u, bdem = 0u;
        if (!a.prefix_hash.empty()) {
            auto it = prefix_demand.find(prefix_key(a.model_id, a.prefix_hash));
            if (it != prefix_demand.end()) adem = it->second;
        }
        if (!b.prefix_hash.empty()) {
            auto it = prefix_demand.find(prefix_key(b.model_id, b.prefix_hash));
            if (it != prefix_demand.end()) bdem = it->second;
        }
        if (adem != bdem) return adem > bdem;
        if (cfg.max_sessions_per_prefix_group > 0u) {
            const bool aa = !a.prefix_hash.empty() &&
                            active_groups.count(prefix_key(a.model_id, a.prefix_hash)) > 0u;
            const bool ba = !b.prefix_hash.empty() &&
                            active_groups.count(prefix_key(b.model_id, b.prefix_hash)) > 0u;
            if (aa != ba) return aa;
        }
        if (a.arrival_seq != b.arrival_seq) return a.arrival_seq < b.arrival_seq;
        return a.key < b.key;
    }

    // Lower value = better preemption victim.
    bool lower_value(const Session & a, const Session & b) const {
        const uint32_t ar = static_cast<uint32_t>(a.priority);
        const uint32_t br = static_cast<uint32_t>(b.priority);
        if (ar != br) return ar > br; // Background(2) is lowest value
        if (a.priority_weight != b.priority_weight) return a.priority_weight < b.priority_weight;
        const uint64_t ap = static_cast<uint64_t>(a.prefilled_tokens) + a.decoded_tokens;
        const uint64_t bp = static_cast<uint64_t>(b.prefilled_tokens) + b.decoded_tokens;
        if (ap != bp) return ap < bp;
        if (a.admitted_tick != b.admitted_tick) return a.admitted_tick > b.admitted_tick;
        return a.key > b.key;
    }

    bool candidate_outranks_victim(const Session & cand, const Session & victim) const {
        const bool starved = cand.wait_ticks >= cand.max_wait_ticks;
        if (starved) return true;
        return static_cast<uint32_t>(cand.priority) < static_cast<uint32_t>(victim.priority);
    }

    void complete_session(Session & s, std::vector<std::string> * completed_ids) {
        s.holds_slot = false;
        s.state = SessionState::Completed;
        s.resume_pending = false;
        ++total_completed;
        if (completed_ids) completed_ids->push_back(s.key);
    }

    void expire_session(Session & s, PlanTickResult & plan) {
        s.holds_slot = false;
        s.state = SessionState::Expired;
        s.resume_pending = false;
        plan.expired_ids.push_back(s.key);
        ++total_deadline_expirations;
        ++plan.deadline_expirations_tick;
    }

    bool fits_now(const Session & cand, uint32_t eff_slots) const {
        if (models.find(cand.model_id) == models.end()) return false;
        const Model & m = models.at(cand.model_id);
        if (!m.desc.resident) return false;
        if (active_total() >= eff_slots) return false;
        if (m.desc.max_slots > 0u && active_model(cand.model_id) >= m.desc.max_slots) return false;
        if (cfg.max_sessions_per_prefix_group > 0u && !cand.prefix_hash.empty() &&
            active_prefix_group(cand.model_id, cand.prefix_hash) >= cfg.max_sessions_per_prefix_group) {
            return false;
        }
        if (cfg.max_sessions_per_tenant > 0u && !cand.tenant.empty() &&
            active_tenant(cand.tenant) >= cfg.max_sessions_per_tenant) {
            return false;
        }
        const uint64_t used = kv_used();
        if (used > cfg.kv_memory_budget_bytes || cand.kv_bytes > cfg.kv_memory_budget_bytes - used) {
            return false;
        }
        if (m.desc.kv_memory_budget_bytes > 0ULL) {
            const uint64_t mused = kv_used_model(cand.model_id);
            if (mused > m.desc.kv_memory_budget_bytes ||
                cand.kv_bytes > m.desc.kv_memory_budget_bytes - mused) {
                return false;
            }
        }
        return true;
    }

    bool candidate_ever_fits(const Session & cand, uint32_t eff_slots) const {
        if (eff_slots == 0u) return false;
        auto mit = models.find(cand.model_id);
        if (mit == models.end() || !mit->second.desc.resident) return false;
        const Model & m = mit->second;
        if (cand.kv_bytes > cfg.kv_memory_budget_bytes) return false;
        if (m.desc.kv_memory_budget_bytes > 0ULL && cand.kv_bytes > m.desc.kv_memory_budget_bytes) return false;
        return true;
    }

    std::string refusal_for_budget(const Session & cand, uint32_t eff_slots) const {
        auto mit = models.find(cand.model_id);
        if (mit == models.end()) return format_reason("NODATA:model-not-registered", cand.model_id);
        const Model & m = mit->second;
        if (!m.desc.resident) return format_reason("NODATA:model-not-resident", cand.model_id);
        if (active_total() >= eff_slots) return "NODATA:slots-exhausted";
        if (m.desc.max_slots > 0u && active_model(cand.model_id) >= m.desc.max_slots) {
            return format_reason("NODATA:model-slots-exhausted", cand.model_id);
        }
        if (cfg.max_sessions_per_prefix_group > 0u && !cand.prefix_hash.empty() &&
            active_prefix_group(cand.model_id, cand.prefix_hash) >= cfg.max_sessions_per_prefix_group) {
            return "NODATA:prefix-group-quota";
        }
        if (cfg.max_sessions_per_tenant > 0u && !cand.tenant.empty() &&
            active_tenant(cand.tenant) >= cfg.max_sessions_per_tenant) {
            return "NODATA:tenant-quota";
        }
        if (cfg.kv_memory_budget_bytes == 0ULL) return "NODATA:kv-budget-zero";
        if (m.desc.kv_memory_budget_bytes > 0ULL && kv_used_model(cand.model_id) >= m.desc.kv_memory_budget_bytes) {
            return format_reason("NODATA:model-kv-budget-exhausted", cand.model_id);
        }
        return "NODATA:kv-budget-exhausted";
    }

    bool victim_helps(const Session & cand, const Session & v, uint32_t eff_slots) const {
        const Model & m = models.at(cand.model_id);
        if (active_total() >= eff_slots) return true;
        if (m.desc.max_slots > 0u && active_model(cand.model_id) >= m.desc.max_slots &&
            v.model_id == cand.model_id) return true;
        if (kv_used() > cfg.kv_memory_budget_bytes ||
            cand.kv_bytes > cfg.kv_memory_budget_bytes - std::min(kv_used(), cfg.kv_memory_budget_bytes)) return true;
        if (m.desc.kv_memory_budget_bytes > 0ULL && v.model_id == cand.model_id &&
            kv_used_model(cand.model_id) + cand.kv_bytes > m.desc.kv_memory_budget_bytes) return true;
        if (cfg.max_sessions_per_prefix_group > 0u && !cand.prefix_hash.empty() &&
            active_prefix_group(cand.model_id, cand.prefix_hash) >= cfg.max_sessions_per_prefix_group &&
            v.model_id == cand.model_id && v.prefix_hash == cand.prefix_hash) return true;
        if (cfg.max_sessions_per_tenant > 0u && !cand.tenant.empty() &&
            active_tenant(cand.tenant) >= cfg.max_sessions_per_tenant && v.tenant == cand.tenant) return true;
        return false;
    }

    void preempt_victim(Session & v, PlanTickResult & plan) {
        v.holds_slot = false;
        v.state = SessionState::Preempted;
        v.resume_pending = false;
        v.wait_ticks = 0ULL;
        v.preemption_count += 1u;
        ++total_preemptions;
        ++plan.preemptions_tick;
        auto mit = models.find(v.model_id);
        if (mit != models.end()) ++mit->second.preemptions;
        plan.preempted_ids.push_back(v.key);
        plan.parked_ids.push_back(v.key);
    }

    void admit_session(Session & s, uint32_t eff_slots, bool came_from_wait, PlanTickResult & plan) {
        (void)eff_slots;
        if (came_from_wait && (s.state == SessionState::Preempted || s.resume_pending)) {
            plan.resumed_ids.push_back(s.key);
        }
        s.resume_pending = false;
        s.holds_slot = true;
        s.admitted_tick = has_last_tick ? last_tick : 0ULL;
        s.wait_ticks = 0ULL;
        // Prefix KV reuse: a previously prefilled prefix can skip tokens.
        if (!s.prefix_hash.empty()) {
            auto pit = prefix_cache_tokens.find(prefix_key(s.model_id, s.prefix_hash));
            if (pit != prefix_cache_tokens.end() && pit->second > 0ULL) {
                const uint32_t cached = static_cast<uint32_t>(
                    std::min<uint64_t>(pit->second, s.prompt_tokens));
                if (cached > s.prefilled_tokens) {
                    const uint32_t delta = cached - s.prefilled_tokens;
                    s.prefilled_tokens = cached;
                    s.reused_tokens += delta;
                    ++total_prefix_reuse_hits;
                    total_prefix_reuse_tokens += delta;
                    ++plan.prefix_reuse_hits_tick;
                    plan.prefix_reuse_tokens_saved_tick += delta;
                }
            }
        }
        if (s.prefilled_tokens < s.prompt_tokens) {
            s.state = SessionState::Prefill;
        } else if (s.decoded_tokens < s.decode_budget) {
            s.state = SessionState::Decoding;
        } else {
            s.state = SessionState::Active;
        }
        ++total_admitted;
        plan.admitted_ids.push_back(s.key);
        // Immediate completion for zero-remaining work.
        if (s.prefilled_tokens >= s.prompt_tokens && s.decoded_tokens >= s.decode_budget) {
            complete_session(s, &plan.completed_ids);
        }
    }

    void note_waiting(Session & s, uint64_t delta) {
        if (delta == 0ULL) return;
        if (s.wait_ticks > std::numeric_limits<uint64_t>::max() - delta) {
            s.wait_ticks = std::numeric_limits<uint64_t>::max();
        } else {
            s.wait_ticks += delta;
        }
    }

    Metrics build_metrics(uint32_t eff_slots) const {
        Metrics m;
        m.ticks = tick_cycles;
        m.kv_budget_bytes = cfg.kv_memory_budget_bytes;
        m.kv_used_bytes = kv_used();
        m.kv_free_bytes = m.kv_used_bytes >= cfg.kv_memory_budget_bytes
                              ? 0ULL
                              : cfg.kv_memory_budget_bytes - m.kv_used_bytes;
        m.active_slots = eff_slots;
        m.prefill_chunk_tokens = effective_chunk_tokens();
        m.total_enqueued = total_enqueued;
        m.total_admitted = total_admitted;
        m.total_completed = total_completed;
        m.total_prefill_tokens = total_prefill_tokens;
        m.total_decode_tokens = total_decode_tokens;
        m.total_prefill_chunks = total_prefill_chunks;
        m.queue_wait_ticks_total = total_wait_ticks;
        m.queue_wait_ticks_max = max_wait_ticks_observed;
        m.prefix_reuse_hits = total_prefix_reuse_hits;
        m.prefix_reuse_tokens_saved = total_prefix_reuse_tokens;
        m.preemptions_total = total_preemptions;
        m.deadline_expirations = total_deadline_expirations;
        m.refusals_total = total_refusals;
        m.fair_share_served = cumulative_served;

        uint64_t current_wait_max = 0ULL;
        std::map<std::string, uint32_t> active_groups;
        for (const auto & kv : sessions) {
            const Session & s = kv.second;
            if (s.state == SessionState::Queued) {
                m.queue_depth += 1u;
                if (s.wait_ticks > current_wait_max) current_wait_max = s.wait_ticks;
            } else if (s.state == SessionState::Preempted) {
                m.preempted_sessions += 1u;
                if (s.wait_ticks > current_wait_max) current_wait_max = s.wait_ticks;
            } else if (s.state == SessionState::Paused) {
                m.paused_sessions += 1u;
            } else if (s.state == SessionState::Completed) {
                m.completed_sessions += 1u;
            } else if (s.state == SessionState::Cancelled) {
                m.cancelled_sessions += 1u;
            } else if (s.state == SessionState::Expired) {
                m.expired_sessions += 1u;
            }
            if (s.holds_slot) {
                m.active_sessions += 1u;
                if (!s.prefix_hash.empty()) {
                    ++active_groups[prefix_key(s.model_id, s.prefix_hash)];
                }
            }
        }
        m.queue_wait_ticks_current_max = current_wait_max;
        m.prefix_groups_active = static_cast<uint32_t>(active_groups.size());
        uint32_t pairs = 0u;
        for (const auto & kv : active_groups) {
            if (kv.second >= 2u) {
                pairs += (kv.second * (kv.second - 1u)) / 2u;
            }
        }
        m.prefix_reuse_pairs_active = pairs;
        if (eff_slots > 0u) {
            const uint64_t bps = (static_cast<uint64_t>(m.active_sessions) * 10000ULL) /
                                 static_cast<uint64_t>(eff_slots);
            m.slot_utilization_bps = static_cast<uint32_t>(std::min<uint64_t>(bps, 10000ULL));
        } else {
            m.slot_utilization_bps = 0u;
        }
        return m;
    }

    std::vector<ModelMetrics> build_model_metrics(uint32_t eff_slots) const {
        std::vector<ModelMetrics> out;
        out.reserve(models.size());
        for (const auto & kv : models) {
            const std::string & mid = kv.first;
            const Model & mod = kv.second;
            ModelMetrics mm;
            mm.model_id = mid;
            mm.resident = mod.desc.resident;
            mm.weight_bytes = mod.desc.weight_bytes;
            mm.max_slots = mod.desc.max_slots;
            mm.kv_memory_budget_bytes = mod.desc.kv_memory_budget_bytes;
            mm.kv_used_bytes = kv_used_model(mid);
            for (const auto & skv : sessions) {
                const Session & s = skv.second;
                if (s.model_id != mid) continue;
                if (s.holds_slot) {
                    mm.active_sessions += 1u;
                }
                if (s.state == SessionState::Queued || s.state == SessionState::Preempted) {
                    ++mm.queued_sessions;
                }
            }
            mm.slots_used = mm.active_sessions;
            if (mod.desc.max_slots > 0u) {
                mm.slots_cap = std::min(mod.desc.max_slots, eff_slots);
            } else {
                mm.slots_cap = eff_slots;
            }
            mm.prefill_tokens_dispatched = mod.prefill_tokens_dispatched;
            mm.decode_tokens_dispatched = mod.decode_tokens_dispatched;
            mm.preemptions = mod.preemptions;
            mm.refused_nonresident = mod.refused_nonresident;
            out.push_back(std::move(mm));
        }
        return out;
    }

    std::vector<ModelLoadHint> build_load_hints() const {
        std::vector<ModelLoadHint> hints;
        for (const auto & kv : models) {
            const std::string & mid = kv.first;
            const Model & mod = kv.second;
            uint32_t queued = 0u;
            uint64_t prefill_need = 0ULL;
            uint64_t decode_need = 0ULL;
            for (const auto & skv : sessions) {
                const Session & s = skv.second;
                if (s.model_id != mid) continue;
                if (s.state != SessionState::Queued && s.state != SessionState::Preempted) continue;
                ++queued;
                if (s.prompt_tokens > s.prefilled_tokens) {
                    prefill_need += static_cast<uint64_t>(s.prompt_tokens - s.prefilled_tokens);
                }
                if (s.decode_budget > s.decoded_tokens) {
                    decode_need += static_cast<uint64_t>(s.decode_budget - s.decoded_tokens);
                }
            }
            if (queued == 0u) continue;
            ModelLoadHint h;
            h.model_id = mid;
            h.queued_sessions = queued;
            h.queued_prefill_tokens = prefill_need;
            h.queued_decode_tokens = decode_need;
            h.recommended_resident = !mod.desc.resident;
            if (!mod.desc.resident) {
                h.reason = format_reason("NODATA:model-not-resident", mid);
            } else {
                h.reason = "model-resident";
            }
            hints.push_back(std::move(h));
        }
        return hints;
    }

    std::vector<ModelResidencyRecommendation> build_recommendations() const {
        std::vector<ModelResidencyRecommendation> recs;
        for (const auto & kv : models) {
            const std::string & mid = kv.first;
            const Model & mod = kv.second;
            if (mod.desc.resident) continue;
            uint32_t queued = 0u;
            for (const auto & skv : sessions) {
                const Session & s = skv.second;
                if (s.model_id == mid &&
                    (s.state == SessionState::Queued || s.state == SessionState::Preempted)) {
                    ++queued;
                }
            }
            if (queued == 0u) continue;
            ModelResidencyRecommendation r;
            r.model_id = mid;
            r.recommended_resident = true;
            r.queued_sessions = queued;
            r.weight_bytes = mod.desc.weight_bytes;
            r.load_priority = mod.desc.load_priority;
            r.reason = format_reason("NODATA:model-not-resident", mid);
            recs.push_back(std::move(r));
        }
        return recs;
    }

    std::string compute_adaptive_digest(const AdaptiveState & a) const {
        CanonWriter w;
        w.str("cyber.session_fabric.adaptive.v1");
        w.str(config_digest);
        w.b(a.enabled);
        w.b(a.telemetry_valid);
        w.u32(a.base_prefill_chunk_tokens);
        w.u32(a.base_active_slots);
        w.u32(a.effective_prefill_chunk_tokens);
        w.u32(a.effective_active_slots);
        w.u32(a.adjustments);
        w.u32(a.high_pressure_streak);
        w.u32(a.headroom_streak);
        w.u64(a.observed_kv_pressure_bps);
        w.u64(a.observed_queue_wait_max);
        w.str(a.reason);
        return sha256_hex(w.buf);
    }

    AdaptiveState build_adaptive_state(bool telemetry_valid) const {
        AdaptiveState a;
        a.enabled = cfg.adaptive.enabled;
        a.telemetry_valid = telemetry_valid;
        a.base_prefill_chunk_tokens = cfg.max_prefill_chunk_tokens;
        a.base_active_slots = cfg.max_active_sessions;
        a.effective_prefill_chunk_tokens = effective_chunk_tokens();
        a.effective_active_slots = effective_active_slots();
        a.adjustments = adaptive_adjustments;
        a.high_pressure_streak = adaptive_high_streak;
        a.headroom_streak = adaptive_headroom_streak;
        a.observed_kv_pressure_bps = adaptive_obs_kv_pressure_bps;
        a.observed_queue_wait_max = adaptive_obs_queue_wait;
        a.reason = adaptive_reason;
        if (!cfg.adaptive.enabled) a.reason = "NODATA:adaptive-disabled";
        a.state_digest = compute_adaptive_digest(a);
        return a;
    }

    void evaluate_adaptive(const PlanTickInput & input, uint32_t pre_slots, bool has_demand) {
        if (!cfg.adaptive.enabled) {
            adaptive_reason = "NODATA:adaptive-disabled";
            adaptive_high_streak = 0u;
            adaptive_headroom_streak = 0u;
            return;
        }
        const AdaptiveConfig & a = cfg.adaptive;
        const uint64_t used = kv_used();
        uint64_t pressure_bps = 0ULL;
        if (cfg.kv_memory_budget_bytes == 0ULL) {
            pressure_bps = used > 0ULL ? 10000ULL : 0ULL;
        } else {
            pressure_bps = (used * 10000ULL) / cfg.kv_memory_budget_bytes;
            if (pressure_bps > 10000ULL) pressure_bps = 10000ULL;
        }
        // Internal queue wait plus optional externally observed telemetry.
        uint64_t wait_max = 0ULL;
        uint32_t queued = 0u;
        for (const auto & kv : sessions) {
            const Session & s = kv.second;
            if (s.state == SessionState::Queued || s.state == SessionState::Preempted) {
                ++queued;
                if (s.wait_ticks > wait_max) wait_max = s.wait_ticks;
            }
        }
        if (input.telemetry.valid && input.telemetry.queue_wait_ticks > wait_max) {
            wait_max = input.telemetry.queue_wait_ticks;
        }
        adaptive_obs_kv_pressure_bps = pressure_bps;
        adaptive_obs_queue_wait = wait_max;
        if (!input.telemetry.valid) {
            adaptive_reason = "NODATA:telemetry-missing";
            adaptive_high_streak = 0u;
            adaptive_headroom_streak = 0u;
            return;
        }
        const bool high_pressure = pressure_bps >= a.high_kv_pressure_bps ||
                                   wait_max >= a.high_queue_wait_ticks ||
                                   queued > pre_slots ||
                                   input.telemetry.vram_free_bytes < a.low_vram_free_bytes ||
                                   input.telemetry.observed_cost_micros > a.high_cost_micros;
        const bool headroom = pressure_bps <= a.low_kv_pressure_bps &&
                              wait_max <= a.low_queue_wait_ticks &&
                              queued <= pre_slots &&
                              input.telemetry.vram_free_bytes >= a.high_vram_free_bytes &&
                              input.telemetry.observed_cost_micros <= a.low_cost_micros;
        if (high_pressure) {
            ++adaptive_high_streak;
            adaptive_headroom_streak = 0u;
            if (adaptive_high_streak >= a.hysteresis_ticks) {
                const uint32_t old_chunk = adaptive_chunk;
                const uint32_t old_slots = adaptive_slots;
                if (adaptive_chunk > a.min_prefill_chunk_tokens) {
                    const uint32_t dec = std::min(a.step_prefill_chunk_tokens,
                                                  adaptive_chunk - a.min_prefill_chunk_tokens);
                    adaptive_chunk -= dec;
                }
                const uint32_t slot_hi = std::min(a.max_active_slots, cfg.max_active_sessions);
                const uint32_t slot_lo = std::min(a.min_active_slots, slot_hi);
                if (adaptive_slots > slot_lo) {
                    const uint32_t dec = std::min(a.step_active_slots, adaptive_slots - slot_lo);
                    adaptive_slots -= dec;
                }
                adaptive_chunk = clamp_u32(adaptive_chunk, a.min_prefill_chunk_tokens, a.max_prefill_chunk_tokens);
                adaptive_slots = clamp_u32(adaptive_slots, slot_lo, slot_hi);
                if (adaptive_chunk != old_chunk || adaptive_slots != old_slots) {
                    ++adaptive_adjustments;
                    adaptive_reason = "adaptive:adjust-down";
                } else {
                    adaptive_reason = "adaptive:at-min-bound";
                }
                adaptive_high_streak = 0u;
            } else {
                adaptive_reason = "adaptive:hysteresis-high";
            }
        } else if (headroom && has_demand) {
            ++adaptive_headroom_streak;
            adaptive_high_streak = 0u;
            if (adaptive_headroom_streak >= a.hysteresis_ticks) {
                const uint32_t old_chunk = adaptive_chunk;
                const uint32_t old_slots = adaptive_slots;
                if (adaptive_chunk < a.max_prefill_chunk_tokens) {
                    const uint32_t inc = std::min(a.step_prefill_chunk_tokens,
                                                  a.max_prefill_chunk_tokens - adaptive_chunk);
                    adaptive_chunk += inc;
                }
                const uint32_t slot_hi = std::min(a.max_active_slots, cfg.max_active_sessions);
                const uint32_t slot_lo = std::min(a.min_active_slots, slot_hi);
                if (adaptive_slots < slot_hi) {
                    const uint32_t inc = std::min(a.step_active_slots, slot_hi - adaptive_slots);
                    adaptive_slots += inc;
                }
                adaptive_chunk = clamp_u32(adaptive_chunk, a.min_prefill_chunk_tokens, a.max_prefill_chunk_tokens);
                adaptive_slots = clamp_u32(adaptive_slots, slot_lo, slot_hi);
                if (adaptive_chunk != old_chunk || adaptive_slots != old_slots) {
                    ++adaptive_adjustments;
                    adaptive_reason = "adaptive:adjust-up";
                } else {
                    adaptive_reason = "adaptive:at-max-bound";
                }
                adaptive_headroom_streak = 0u;
            } else {
                adaptive_reason = "adaptive:hysteresis-headroom";
            }
        } else {
            adaptive_high_streak = 0u;
            adaptive_headroom_streak = 0u;
            adaptive_reason = "adaptive:hold";
        }
    }

    static void serialize_served(CanonWriter & w, const FairShareServed & s) {
        w.u64(s.interactive_tokens);
        w.u64(s.normal_tokens);
        w.u64(s.background_tokens);
        w.u64(s.interactive_prefill);
        w.u64(s.normal_prefill);
        w.u64(s.background_prefill);
        w.u64(s.interactive_decode);
        w.u64(s.normal_decode);
        w.u64(s.background_decode);
        w.u32(s.interactive_events);
        w.u32(s.normal_events);
        w.u32(s.background_events);
    }

    static void serialize_metrics(CanonWriter & w, const Metrics & m) {
        w.u64(m.ticks);
        w.u32(m.queue_depth);
        w.u32(m.active_sessions);
        w.u32(m.paused_sessions);
        w.u32(m.preempted_sessions);
        w.u32(m.completed_sessions);
        w.u32(m.cancelled_sessions);
        w.u32(m.expired_sessions);
        w.u64(m.total_enqueued);
        w.u64(m.total_admitted);
        w.u64(m.total_completed);
        w.u64(m.total_prefill_tokens);
        w.u64(m.total_decode_tokens);
        w.u64(m.total_prefill_chunks);
        w.u64(m.queue_wait_ticks_total);
        w.u64(m.queue_wait_ticks_max);
        w.u64(m.queue_wait_ticks_current_max);
        w.u64(m.kv_used_bytes);
        w.u64(m.kv_free_bytes);
        w.u64(m.kv_budget_bytes);
        w.u32(m.slot_utilization_bps);
        w.u32(m.active_slots);
        w.u32(m.prefill_chunk_tokens);
        w.u64(m.prefix_reuse_hits);
        w.u64(m.prefix_reuse_tokens_saved);
        w.u32(m.prefix_groups_active);
        w.u32(m.prefix_reuse_pairs_active);
        w.u64(m.preemptions_total);
        w.u64(m.deadline_expirations);
        w.u64(m.refusals_total);
        serialize_served(w, m.fair_share_served);
    }

    static std::string compute_receipt(const PlanTickResult & p) {
        CanonWriter w;
        w.str("cyber.session_fabric.receipt.v1");
        w.i32(static_cast<int32_t>(p.status));
        w.str(p.refusal_reason);
        w.b(p.admitted);
        w.u64(p.tick);
        w.u32(p.cycle);
        w.str(p.config_digest);
        w.str(p.state_digest);

        auto put_vec = [&w](const std::vector<std::string> & v) {
            w.u64(static_cast<uint64_t>(v.size()));
            for (const auto & s : v) w.str(s);
        };
        put_vec(p.admitted_ids);
        put_vec(p.resumed_ids);
        put_vec(p.preempted_ids);
        put_vec(p.parked_ids);
        put_vec(p.completed_ids);
        put_vec(p.expired_ids);

        w.u64(static_cast<uint64_t>(p.prefill_chunks.size()));
        for (const auto & c : p.prefill_chunks) {
            w.str(c.req_id);
            w.u64(c.session_id);
            w.str(c.model_id);
            w.str(c.prefix_hash);
            w.u32(c.tokens);
            w.u32(c.start_offset);
            w.u32(c.end_offset);
            w.u32(c.chunk_index);
            w.b(c.prefix_reused);
            w.u32(c.reused_tokens);
        }
        put_vec(p.decode_req_ids);
        w.u64(static_cast<uint64_t>(p.decode_by_model.size()));
        for (const auto & d : p.decode_by_model) {
            w.str(d.model_id);
            w.u32(d.decode_tokens);
            w.u64(static_cast<uint64_t>(d.req_ids.size()));
            for (const auto & r : d.req_ids) w.str(r);
        }
        w.u32(p.prefill_chunks_dispatched);
        w.u32(p.prefill_tokens_total);
        w.u32(p.decode_tokens_total);
        w.str(p.prefill_chunk_req_id);
        w.str(p.prefill_chunk_model_id);
        w.str(p.prefill_chunk_prefix_hash);
        w.u32(p.prefill_chunk_tokens);

        w.u32(p.active_sessions);
        w.u32(p.queue_depth);
        w.u64(p.prefix_reuse_hits_tick);
        w.u64(p.prefix_reuse_tokens_saved_tick);
        w.u32(p.prefix_groups_active);
        w.u64(p.preemptions_tick);
        w.u64(p.deadline_expirations_tick);
        serialize_served(w, p.fair_share_served);
        serialize_metrics(w, p.metrics);

        w.u64(static_cast<uint64_t>(p.models.size()));
        for (const auto & m : p.models) {
            w.str(m.model_id);
            w.b(m.resident);
            w.u64(m.weight_bytes);
            w.u32(m.max_slots);
            w.u64(m.kv_memory_budget_bytes);
            w.u64(m.kv_used_bytes);
            w.u32(m.active_sessions);
            w.u32(m.queued_sessions);
            w.u32(m.slots_used);
            w.u32(m.slots_cap);
            w.u64(m.prefill_tokens_dispatched);
            w.u64(m.decode_tokens_dispatched);
            w.u64(m.preemptions);
            w.u64(m.refused_nonresident);
        }
        w.u64(static_cast<uint64_t>(p.load_hints.size()));
        for (const auto & h : p.load_hints) {
            w.str(h.model_id);
            w.u32(h.queued_sessions);
            w.u64(h.queued_prefill_tokens);
            w.u64(h.queued_decode_tokens);
            w.str(h.reason);
            w.b(h.recommended_resident);
        }
        w.u64(static_cast<uint64_t>(p.residency_recommendations.size()));
        for (const auto & r : p.residency_recommendations) {
            w.str(r.model_id);
            w.b(r.recommended_resident);
            w.u32(r.queued_sessions);
            w.u64(r.weight_bytes);
            w.u32(r.load_priority);
            w.str(r.reason);
        }
        const AdaptiveState & a = p.adaptive;
        w.b(a.enabled);
        w.b(a.telemetry_valid);
        w.u32(a.base_prefill_chunk_tokens);
        w.u32(a.base_active_slots);
        w.u32(a.effective_prefill_chunk_tokens);
        w.u32(a.effective_active_slots);
        w.u32(a.adjustments);
        w.u32(a.high_pressure_streak);
        w.u32(a.headroom_streak);
        w.u64(a.observed_kv_pressure_bps);
        w.u64(a.observed_queue_wait_max);
        w.str(a.reason);
        w.str(a.state_digest);
        return sha256_hex(w.buf);
    }

    void fill_observability(PlanTickResult & plan, uint32_t eff_slots, bool telemetry_valid) {
        plan.active_sessions = active_total();
        uint32_t queued = 0u;
        for (const auto & kv : sessions) {
            if (kv.second.state == SessionState::Queued) ++queued;
        }
        plan.queue_depth = queued;
        plan.metrics = build_metrics(eff_slots);
        plan.prefix_groups_active = plan.metrics.prefix_groups_active;
        plan.models = build_model_metrics(eff_slots);
        plan.load_hints = build_load_hints();
        plan.residency_recommendations = build_recommendations();
        plan.adaptive = build_adaptive_state(telemetry_valid);
        plan.state_digest = state_digest_impl(eff_slots);
    }

    std::string state_digest_impl(uint32_t eff_slots) const {
        CanonWriter w;
        w.str("cyber.session_fabric.state.v1");
        w.str(config_digest);
        w.u64(last_tick);
        w.b(has_last_tick);
        w.u64(tick_cycles);
        w.u64(sessions.size());
        for (const auto & kv : sessions) {
            const Session & s = kv.second;
            w.str(s.key);
            w.u64(s.session_id);
            w.i32(static_cast<int32_t>(s.priority));
            w.u32(s.priority_weight);
            w.str(s.tenant);
            w.str(s.prefix_hash);
            w.str(s.model_id);
            w.i32(static_cast<int32_t>(s.state));
            w.u32(s.prompt_tokens);
            w.u32(s.prefilled_tokens);
            w.u32(s.decode_budget);
            w.u32(s.decoded_tokens);
            w.u64(s.kv_bytes);
            w.b(s.holds_slot);
            w.b(s.resume_pending);
            w.u64(s.wait_ticks);
            w.u64(s.served_tokens);
            w.u32(s.preemption_count);
        }
        w.u64(models.size());
        for (const auto & kv : models) {
            w.str(kv.first);
            w.b(kv.second.desc.resident);
            w.u64(kv.second.desc.weight_bytes);
            w.u32(kv.second.desc.max_slots);
            w.u64(kv.second.desc.kv_memory_budget_bytes);
            w.u64(kv.second.prefill_tokens_dispatched);
            w.u64(kv.second.decode_tokens_dispatched);
            w.u64(kv.second.preemptions);
            w.u64(kv.second.refused_nonresident);
        }
        w.u64(total_enqueued);
        w.u64(total_admitted);
        w.u64(total_completed);
        w.u64(total_prefill_tokens);
        w.u64(total_decode_tokens);
        w.u64(total_prefill_chunks);
        w.u64(total_preemptions);
        w.u64(total_deadline_expirations);
        w.u64(total_prefix_reuse_hits);
        w.u64(total_prefix_reuse_tokens);
        w.u32(adaptive_chunk);
        w.u32(adaptive_slots);
        w.u32(adaptive_adjustments);
        w.u32(eff_slots);
        return sha256_hex(w.buf);
    }
};

SessionFabricScheduler::SessionFabricScheduler(SessionFabricConfig config)
    : impl_(new Impl(std::move(config))) {}

SessionFabricScheduler::~SessionFabricScheduler() = default;
SessionFabricScheduler::SessionFabricScheduler(SessionFabricScheduler &&) noexcept = default;
SessionFabricScheduler & SessionFabricScheduler::operator=(SessionFabricScheduler &&) noexcept = default;

const SessionFabricConfig & SessionFabricScheduler::config() const noexcept {
    return impl_->cfg;
}

std::string SessionFabricScheduler::config_digest() const {
    return impl_->config_digest;
}

Status SessionFabricScheduler::register_model(const ModelDescriptor & descriptor, std::string * reason) {
    if (descriptor.model_id.empty()) {
        if (reason) *reason = "RED:empty-model-id";
        return Status::InvalidArgument;
    }
    if (impl_->models.size() >= 4096u && impl_->models.find(descriptor.model_id) == impl_->models.end()) {
        if (reason) *reason = "RED:model-registry-overflow";
        return Status::Overflow;
    }
    auto it = impl_->models.find(descriptor.model_id);
    if (it == impl_->models.end()) {
        Impl::Model m;
        m.desc = descriptor;
        impl_->models.emplace(descriptor.model_id, m);
    } else {
        it->second.desc = descriptor;
    }
    if (reason) reason->clear();
    return Status::Ok;
}

Status SessionFabricScheduler::set_model_resident(const std::string & model_id, bool resident,
                                                  std::string * reason) {
    auto it = impl_->models.find(model_id);
    if (it == impl_->models.end()) {
        if (reason) *reason = format_reason("NODATA:model-not-registered", model_id);
        return Status::ModelUnknown;
    }
    it->second.desc.resident = resident;
    if (reason) reason->clear();
    return Status::Ok;
}

Status SessionFabricScheduler::enqueue(const SessionRequest & req, std::string * reason) {
    Impl & im = *impl_;
    if (!im.config_valid) {
        if (reason) *reason = im.config_error;
        return Status::InvalidConfig;
    }
    const std::string key = Impl::session_key(req);
    if (key.empty()) {
        if (reason) *reason = "NODATA:missing-session-id";
        return Status::InvalidArgument;
    }
    if (im.sessions.find(key) != im.sessions.end()) {
        if (reason) *reason = "RED:duplicate-req-id";
        return Status::Duplicate;
    }
    if (req.session_id != 0ULL && im.id_by_num.find(req.session_id) != im.id_by_num.end()) {
        if (reason) *reason = "RED:duplicate-session-id";
        return Status::Duplicate;
    }
    if (req.prompt_tokens == 0u && req.decode_budget == 0u) {
        if (reason) *reason = "RED:empty-work";
        return Status::InvalidArgument;
    }
    if (req.prefilled_tokens > req.prompt_tokens) {
        if (reason) *reason = "RED:prefill-overflow";
        return Status::Overflow;
    }
    if (req.decoded_tokens > req.decode_budget) {
        if (reason) *reason = "RED:decode-overflow";
        return Status::Overflow;
    }
    if (static_cast<uint64_t>(req.prompt_tokens) + static_cast<uint64_t>(req.decode_budget) >
        static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
        if (reason) *reason = "RED:token-overflow";
        return Status::Overflow;
    }
    if (req.context_tokens > 0u && req.context_tokens < req.prompt_tokens) {
        if (reason) *reason = "RED:context-too-small";
        return Status::InvalidArgument;
    }
    uint32_t weight = req.priority_weight;
    if (weight == 0u) {
        weight = Impl::class_weight(im.cfg, req.priority);
    } else if (weight > im.cfg.max_priority_weight) {
        if (reason) *reason = "RED:priority-weight-out-of-range";
        return Status::InvalidArgument;
    }
    const uint64_t arrival_tick = req.arrival_tick != 0ULL ? req.arrival_tick : im.last_tick;
    if (req.deadline_ticks != 0ULL && req.deadline_ticks <= arrival_tick) {
        if (reason) *reason = "RED:deadline-not-in-future";
        return Status::InvalidArgument;
    }
    const std::string model_id = req.model_id.empty() ? "default" : req.model_id;
    auto mit = im.models.find(model_id);
    if (mit == im.models.end()) {
        if (reason) *reason = format_reason("NODATA:model-not-registered", model_id);
        return Status::ModelUnknown;
    }
    const uint64_t reserved_tokens = req.context_tokens > 0u
                                         ? static_cast<uint64_t>(req.context_tokens)
                                         : static_cast<uint64_t>(req.prompt_tokens) +
                                               static_cast<uint64_t>(req.decode_budget);
    uint64_t kv_bytes = req.kv_bytes;
    if (kv_bytes == 0ULL) {
        const uint64_t per_token = req.kv_bytes_per_token > 0ULL
                                       ? req.kv_bytes_per_token
                                       : im.cfg.default_kv_bytes_per_token;
        if (per_token == 0ULL) {
            if (reason) *reason = "NODATA:kv-unknown";
            return Status::UnknownKv;
        }
        if (reserved_tokens > 0ULL &&
            per_token > std::numeric_limits<uint64_t>::max() / reserved_tokens) {
            if (reason) *reason = "RED:kv-overflow";
            return Status::Overflow;
        }
        kv_bytes = per_token * reserved_tokens;
    }
    if (kv_bytes == 0ULL) {
        if (reason) *reason = "NODATA:kv-unknown";
        return Status::UnknownKv;
    }
    if (kv_bytes > im.cfg.kv_memory_budget_bytes) {
        if (reason) *reason = "NODATA:kv-budget-exceeded";
        return Status::KvBudgetExceeded;
    }
    const ModelDescriptor & md = mit->second.desc;
    if (md.kv_memory_budget_bytes > 0ULL && kv_bytes > md.kv_memory_budget_bytes) {
        if (reason) *reason = format_reason("NODATA:model-kv-budget-exceeded", model_id);
        return Status::KvBudgetExceeded;
    }
    const uint64_t max_wait = req.max_wait_ticks > 0ULL ? req.max_wait_ticks : im.cfg.default_max_wait_ticks;
    Impl::Session s;
    s.key = key;
    s.req_id = req.req_id;
    s.session_id = req.session_id;
    s.priority = req.priority;
    s.priority_weight = weight;
    s.tenant = req.tenant;
    s.group = req.group;
    s.arrival_seq = req.arrival_seq != 0ULL ? req.arrival_seq : im.next_arrival_seq;
    if (req.arrival_seq >= im.next_arrival_seq) im.next_arrival_seq = req.arrival_seq + 1ULL;
    else if (req.arrival_seq == 0ULL) im.next_arrival_seq += 1ULL;
    s.arrival_tick = arrival_tick;
    s.deadline_ticks = req.deadline_ticks;
    s.max_wait_ticks = max_wait;
    s.prefix_hash = req.prefix_hash;
    s.model_id = model_id;
    s.prompt_tokens = req.prompt_tokens;
    s.prefilled_tokens = req.prefilled_tokens;
    s.decode_budget = req.decode_budget;
    s.decoded_tokens = req.decoded_tokens;
    s.context_tokens = req.context_tokens > 0u
                           ? req.context_tokens
                           : req.prompt_tokens + req.decode_budget;
    s.kv_bytes = kv_bytes;
    s.state = req.paused ? SessionState::Paused : SessionState::Queued;
    im.sessions.emplace(key, std::move(s));
    if (req.session_id != 0ULL) im.id_by_num[req.session_id] = key;
    ++im.total_enqueued;
    if (reason) reason->clear();
    return Status::Ok;
}

Status SessionFabricScheduler::cancel(const std::string & req_id, std::string * reason) {
    Impl::Session * s = impl_->find_session(req_id);
    if (!s) {
        if (reason) *reason = format_reason("NODATA:session-not-found", req_id);
        return Status::NotFound;
    }
    if (is_terminal_state(s->state)) {
        if (reason) *reason = "RED:already-terminal";
        return Status::InvalidState;
    }
    s->holds_slot = false;
    s->state = SessionState::Cancelled;
    s->resume_pending = false;
    if (reason) reason->clear();
    return Status::Ok;
}

Status SessionFabricScheduler::cancel(uint64_t session_id, std::string * reason) {
    Impl::Session * s = impl_->find_by_num(session_id);
    if (!s) {
        if (reason) *reason = "NODATA:session-not-found";
        return Status::NotFound;
    }
    return cancel(s->key, reason);
}

Status SessionFabricScheduler::pause(const std::string & req_id, std::string * reason) {
    Impl::Session * s = impl_->find_session(req_id);
    if (!s) {
        if (reason) *reason = format_reason("NODATA:session-not-found", req_id);
        return Status::NotFound;
    }
    if (!Impl::is_active_state(s->state) || !s->holds_slot) {
        if (reason) *reason = "RED:session-not-active";
        return Status::InvalidState;
    }
    s->holds_slot = false;
    s->state = SessionState::Paused;
    s->resume_pending = false;
    if (reason) reason->clear();
    return Status::Ok;
}

Status SessionFabricScheduler::pause(uint64_t session_id, std::string * reason) {
    Impl::Session * s = impl_->find_by_num(session_id);
    if (!s) {
        if (reason) *reason = "NODATA:session-not-found";
        return Status::NotFound;
    }
    return pause(s->key, reason);
}

Status SessionFabricScheduler::resume(const std::string & req_id, std::string * reason) {
    Impl::Session * s = impl_->find_session(req_id);
    if (!s) {
        if (reason) *reason = format_reason("NODATA:session-not-found", req_id);
        return Status::NotFound;
    }
    if (s->state != SessionState::Paused && s->state != SessionState::Preempted) {
        if (reason) *reason = "RED:session-not-resumable";
        return Status::InvalidState;
    }
    s->state = SessionState::Queued;
    s->resume_pending = true;
    s->holds_slot = false;
    if (reason) reason->clear();
    return Status::Ok;
}

Status SessionFabricScheduler::resume(uint64_t session_id, std::string * reason) {
    Impl::Session * s = impl_->find_by_num(session_id);
    if (!s) {
        if (reason) *reason = "NODATA:session-not-found";
        return Status::NotFound;
    }
    return resume(s->key, reason);
}

Status SessionFabricScheduler::mark_prefill_done(const std::string & req_id, uint32_t tokens,
                                                 std::string * reason) {
    Impl::Session * s = impl_->find_session(req_id);
    if (!s) {
        if (reason) *reason = format_reason("NODATA:session-not-found", req_id);
        return Status::NotFound;
    }
    if (is_terminal_state(s->state)) {
        if (reason) *reason = "RED:already-terminal";
        return Status::InvalidState;
    }
    if (tokens > s->prompt_tokens) {
        if (reason) *reason = "RED:prefill-overflow";
        return Status::Overflow;
    }
    if (tokens < s->prefilled_tokens) {
        if (reason) *reason = "RED:prefill-regression";
        return Status::InvalidArgument;
    }
    s->prefilled_tokens = tokens;
    if (!s->prefix_hash.empty()) {
        auto & cached = impl_->prefix_cache_tokens[Impl::prefix_key(s->model_id, s->prefix_hash)];
        if (static_cast<uint64_t>(tokens) > cached) cached = tokens;
    }
    if (s->prefilled_tokens >= s->prompt_tokens && s->state == SessionState::Prefill) {
        s->state = s->decoded_tokens < s->decode_budget ? SessionState::Decoding : SessionState::Active;
    }
    if (reason) reason->clear();
    return Status::Ok;
}

Status SessionFabricScheduler::mark_prefill_done(uint64_t session_id, uint32_t tokens,
                                                 std::string * reason) {
    Impl::Session * s = impl_->find_by_num(session_id);
    if (!s) {
        if (reason) *reason = "NODATA:session-not-found";
        return Status::NotFound;
    }
    return mark_prefill_done(s->key, tokens, reason);
}

Status SessionFabricScheduler::mark_decode_step(const std::string & req_id, uint32_t tokens,
                                                std::string * reason) {
    Impl::Session * s = impl_->find_session(req_id);
    if (!s) {
        if (reason) *reason = format_reason("NODATA:session-not-found", req_id);
        return Status::NotFound;
    }
    if (is_terminal_state(s->state)) {
        if (reason) *reason = "RED:already-terminal";
        return Status::InvalidState;
    }
    if (tokens == 0u) {
        if (reason) *reason = "RED:zero-decode-step";
        return Status::InvalidArgument;
    }
    if (static_cast<uint64_t>(s->decoded_tokens) + static_cast<uint64_t>(tokens) >
        static_cast<uint64_t>(s->decode_budget)) {
        if (reason) *reason = "RED:decode-overflow";
        return Status::Overflow;
    }
    s->decoded_tokens += tokens;
    if (s->state == SessionState::Decoding && s->decoded_tokens >= s->decode_budget) {
        Impl & im = *impl_;
        im.complete_session(*s, nullptr);
    }
    if (reason) reason->clear();
    return Status::Ok;
}

Status SessionFabricScheduler::mark_decode_step(uint64_t session_id, uint32_t tokens,
                                                std::string * reason) {
    Impl::Session * s = impl_->find_by_num(session_id);
    if (!s) {
        if (reason) *reason = "NODATA:session-not-found";
        return Status::NotFound;
    }
    return mark_decode_step(s->key, tokens, reason);
}

Status SessionFabricScheduler::complete(const std::string & req_id, std::string * reason) {
    Impl::Session * s = impl_->find_session(req_id);
    if (!s) {
        if (reason) *reason = format_reason("NODATA:session-not-found", req_id);
        return Status::NotFound;
    }
    if (is_terminal_state(s->state)) {
        if (reason) *reason = "RED:already-terminal";
        return Status::InvalidState;
    }
    impl_->complete_session(*s, nullptr);
    if (reason) reason->clear();
    return Status::Ok;
}

Status SessionFabricScheduler::complete(uint64_t session_id, std::string * reason) {
    Impl::Session * s = impl_->find_by_num(session_id);
    if (!s) {
        if (reason) *reason = "NODATA:session-not-found";
        return Status::NotFound;
    }
    return complete(s->key, reason);
}

PlanTickResult SessionFabricScheduler::plan_tick(uint64_t tick) {
    PlanTickInput input;
    input.tick = tick;
    return plan_tick(input);
}

PlanTickResult SessionFabricScheduler::plan_tick(const PlanTickInput & input) {
    Impl & im = *impl_;
    PlanTickResult plan;
    plan.tick = input.tick;
    plan.config_digest = im.config_digest;
    plan.cycle = static_cast<uint32_t>(im.tick_cycles);

    // Invalid config / tick fail closed with a signed receipt over the errors.
    if (!im.config_valid) {
        plan.status = Status::InvalidConfig;
        plan.refusal_reason = im.config_error;
        plan.admitted = false;
        plan.adaptive = im.build_adaptive_state(false);
        plan.metrics = im.build_metrics(0u);
        plan.models = im.build_model_metrics(0u);
        plan.state_digest = im.state_digest_impl(0u);
        plan.receipt_sha256 = Impl::compute_receipt(plan);
        return plan;
    }
    if (im.has_last_tick && input.tick <= im.last_tick) {
        plan.status = Status::InvalidTick;
        plan.refusal_reason = "NODATA:tick-not-monotonic";
        plan.admitted = false;
        const uint32_t eff_slots = im.effective_active_slots();
        im.fill_observability(plan, eff_slots, input.telemetry.valid);
        // preserve error status/reason overwritten? fill_observability only sets metrics/adaptive
        plan.status = Status::InvalidTick;
        plan.refusal_reason = "NODATA:tick-not-monotonic";
        plan.cycle = static_cast<uint32_t>(im.tick_cycles);
        plan.receipt_sha256 = Impl::compute_receipt(plan);
        return plan;
    }

    const uint64_t delta = im.has_last_tick ? (input.tick - im.last_tick) : input.tick;
    im.last_tick = input.tick;
    im.has_last_tick = true;
    ++im.tick_cycles;
    plan.cycle = static_cast<uint32_t>(im.tick_cycles);

    // Wait accounting for waiting sessions only (Queued/Preempted).
    for (auto & kv : im.sessions) {
        Impl::Session & s = kv.second;
        if (s.state == SessionState::Queued || s.state == SessionState::Preempted) {
            im.note_waiting(s, delta);
        }
    }

    // 1) Deadline expiration.
    for (auto & kv : im.sessions) {
        Impl::Session & s = kv.second;
        if (!is_terminal_state(s.state) && s.deadline_ticks != 0ULL && input.tick >= s.deadline_ticks) {
            im.expire_session(s, plan);
        }
    }

    // 2) Evict active sessions whose model became non-resident.
    for (auto & kv : im.sessions) {
        Impl::Session & s = kv.second;
        if (s.holds_slot) {
            auto mit = im.models.find(s.model_id);
            if (mit == im.models.end() || !mit->second.desc.resident) {
                im.preempt_victim(s, plan);
            }
        }
    }

    // 3) Adaptive controller (opt-in): evaluate pre-plan pressure.
    uint32_t pre_slots = im.effective_active_slots();
    bool has_demand = false;
    for (const auto & kv : im.sessions) {
        const Impl::Session & s = kv.second;
        if (s.state == SessionState::Queued || s.state == SessionState::Preempted ||
            (s.holds_slot && s.state == SessionState::Prefill && s.prefilled_tokens < s.prompt_tokens)) {
            has_demand = true;
            break;
        }
    }
    im.evaluate_adaptive(input, pre_slots, has_demand);
    const uint32_t eff_slots = im.effective_active_slots();
    const uint32_t eff_chunk = im.effective_chunk_tokens();

    // 4) Admission + preemption loop.
    std::set<std::string> newly_admitted;
    std::set<std::string> active_prefix_tokens;
    for (const auto & kv : im.sessions) {
        if (kv.second.holds_slot && !kv.second.prefix_hash.empty()) {
            active_prefix_tokens.insert(Impl::prefix_key(kv.second.model_id, kv.second.prefix_hash));
        }
    }
    std::vector<Impl::Session *> candidates;
    std::map<std::string, uint32_t> prefix_demand;
    for (auto & kv : im.sessions) {
        Impl::Session & s = kv.second;
        if (s.holds_slot && !s.prefix_hash.empty()) {
            ++prefix_demand[Impl::prefix_key(s.model_id, s.prefix_hash)];
        }
        if (s.state == SessionState::Queued || s.state == SessionState::Preempted) {
            candidates.push_back(&s);
            if (!s.prefix_hash.empty()) {
                ++prefix_demand[Impl::prefix_key(s.model_id, s.prefix_hash)];
            }
        }
    }
    std::sort(candidates.begin(), candidates.end(),
              [&](const Impl::Session * a, const Impl::Session * b) {
                  return im.admission_better(*a, *b, input.tick, active_prefix_tokens, prefix_demand);
              });
    std::string first_refusal;
    for (Impl::Session * cp : candidates) {
        Impl::Session & c = *cp;
        auto mit = im.models.find(c.model_id);
        if (mit == im.models.end()) {
            if (first_refusal.empty()) first_refusal = format_reason("NODATA:model-not-registered", c.model_id);
            continue;
        }
        Impl::Model & cmod = mit->second;
        if (!cmod.desc.resident) {
            ++cmod.refused_nonresident;
            ++im.total_refusals;
            if (first_refusal.empty()) first_refusal = format_reason("NODATA:model-not-resident", c.model_id);
            continue;
        }
        if (!im.candidate_ever_fits(c, eff_slots)) {
            ++im.total_refusals;
            if (first_refusal.empty()) first_refusal = im.refusal_for_budget(c, eff_slots);
            continue;
        }
        if (!im.fits_now(c, eff_slots)) {
            const bool cand_starved = c.wait_ticks >= c.max_wait_ticks;
            // Preempt lowest-value active sessions until candidate fits.
            size_t guard = 0;
            while (!im.fits_now(c, eff_slots) && guard < im.sessions.size() + 1u) {
                ++guard;
                Impl::Session * victim = nullptr;
                for (auto & kv : im.sessions) {
                    Impl::Session & v = kv.second;
                    if (!v.holds_slot) continue;
                    if (newly_admitted.count(v.key) > 0u) continue;
                    if (!im.candidate_outranks_victim(c, v)) continue;
                    if (!im.victim_helps(c, v, eff_slots)) continue;
                    // Do not preempt a session that began this tick with equal/higher
                    // starvation protection unless candidate is starved.
                    if (!cand_starved &&
                        static_cast<uint32_t>(c.priority) >= static_cast<uint32_t>(v.priority) &&
                        v.wait_ticks >= v.max_wait_ticks) {
                        continue;
                    }
                    if (victim == nullptr || im.lower_value(v, *victim)) {
                        victim = &v;
                    }
                }
                if (victim == nullptr) break;
                im.preempt_victim(*victim, plan);
            }
            if (!im.fits_now(c, eff_slots)) {
                ++im.total_refusals;
                if (first_refusal.empty()) first_refusal = im.refusal_for_budget(c, eff_slots);
                continue;
            }
        }
        // Record wait accumulated at admission.
        if (c.wait_ticks > im.max_wait_ticks_observed) im.max_wait_ticks_observed = c.wait_ticks;
        im.total_wait_ticks += c.wait_ticks;
        const bool came_from_wait = c.state == SessionState::Preempted || c.resume_pending;
        im.admit_session(c, eff_slots, came_from_wait, plan);
        newly_admitted.insert(c.key);
        if (!c.prefix_hash.empty() && c.holds_slot) {
            active_prefix_tokens.insert(Impl::prefix_key(c.model_id, c.prefix_hash));
        }
    }

    // 5) Chunked prefill dispatch (multiple micro-chunks per tick).
    std::set<std::string> prefill_completed_this_tick;
    uint32_t remaining_prefill_budget = im.cfg.prefill_token_budget;
    uint32_t chunks_this_tick = 0u;
    while (chunks_this_tick < im.cfg.max_prefill_chunks_per_tick && remaining_prefill_budget > 0u) {
        Impl::Session * best = nullptr;
        for (auto & kv : im.sessions) {
            Impl::Session & s = kv.second;
            if (!s.holds_slot || s.state != SessionState::Prefill) continue;
            if (s.prefilled_tokens >= s.prompt_tokens) continue;
            if (best == nullptr || im.fair_better(s, *best, input.tick)) {
                best = &s;
            }
        }
        if (best == nullptr) break;
        Impl::Session & s = *best;
        const uint32_t remaining = s.prompt_tokens - s.prefilled_tokens;
        const uint32_t alloc = std::min(std::min(remaining, eff_chunk), remaining_prefill_budget);
        if (alloc == 0u) break;
        PrefillChunk chunk;
        chunk.req_id = s.key;
        chunk.session_id = s.session_id;
        chunk.model_id = s.model_id;
        chunk.prefix_hash = s.prefix_hash;
        chunk.tokens = alloc;
        chunk.start_offset = s.prefilled_tokens;
        chunk.end_offset = s.prefilled_tokens + alloc;
        chunk.chunk_index = chunks_this_tick;
        chunk.reused_tokens = s.reused_tokens;
        chunk.prefix_reused = s.reused_tokens > 0u;
        plan.prefill_chunks.push_back(chunk);
        if (chunks_this_tick == 0u) {
            plan.prefill_chunk_req_id = chunk.req_id;
            plan.prefill_chunk_model_id = chunk.model_id;
            plan.prefill_chunk_prefix_hash = chunk.prefix_hash;
            plan.prefill_chunk_tokens = chunk.tokens;
        }
        ++chunks_this_tick;
        remaining_prefill_budget -= alloc;
        plan.prefill_chunks_dispatched = chunks_this_tick;
        plan.prefill_tokens_total += alloc;
        s.prefilled_tokens += alloc;
        s.served_tokens += alloc;
        im.total_prefill_tokens += alloc;
        im.total_prefill_chunks += 1ULL;
        auto mit = im.models.find(s.model_id);
        if (mit != im.models.end()) mit->second.prefill_tokens_dispatched += alloc;
        FairShareServed & fs = plan.fair_share_served;
        FairShareServed & cfs = im.cumulative_served;
        switch (s.priority) {
            case PriorityClass::Interactive:
                fs.interactive_tokens += alloc; fs.interactive_prefill += alloc; ++fs.interactive_events;
                cfs.interactive_tokens += alloc; cfs.interactive_prefill += alloc; ++cfs.interactive_events;
                break;
            case PriorityClass::Normal:
                fs.normal_tokens += alloc; fs.normal_prefill += alloc; ++fs.normal_events;
                cfs.normal_tokens += alloc; cfs.normal_prefill += alloc; ++cfs.normal_events;
                break;
            case PriorityClass::Background:
                fs.background_tokens += alloc; fs.background_prefill += alloc; ++fs.background_events;
                cfs.background_tokens += alloc; cfs.background_prefill += alloc; ++cfs.background_events;
                break;
        }
        if (!s.prefix_hash.empty()) {
            auto & cached = im.prefix_cache_tokens[Impl::prefix_key(s.model_id, s.prefix_hash)];
            if (static_cast<uint64_t>(s.prefilled_tokens) > cached) cached = s.prefilled_tokens;
        }
        if (s.prefilled_tokens >= s.prompt_tokens) {
            prefill_completed_this_tick.insert(s.key);
            if (s.decoded_tokens >= s.decode_budget) {
                im.complete_session(s, &plan.completed_ids);
            } else {
                s.state = SessionState::Decoding;
            }
        }
    }
    plan.prefill_chunks_dispatched = chunks_this_tick;

    // 6) Decode dispatch (active prefilled sessions).
    std::vector<Impl::Session *> decode_candidates;
    for (auto & kv : im.sessions) {
        Impl::Session & s = kv.second;
        if (!s.holds_slot || s.state != SessionState::Decoding) continue;
        if (prefill_completed_this_tick.count(s.key) > 0u) continue;
        if (s.decoded_tokens >= s.decode_budget) continue;
        decode_candidates.push_back(&s);
    }
    std::sort(decode_candidates.begin(), decode_candidates.end(),
              [&](const Impl::Session * a, const Impl::Session * b) {
                  return im.fair_better(*a, *b, input.tick);
              });
    uint32_t decode_remaining_cap = im.cfg.decode_token_budget_per_tick;
    std::map<std::string, std::vector<std::string>> decode_grouped;
    for (Impl::Session * sp : decode_candidates) {
        Impl::Session & s = *sp;
        if (im.cfg.decode_token_budget_per_tick > 0u && decode_remaining_cap == 0u) break;
        const uint32_t tokens = 1u;
        s.decoded_tokens += tokens;
        s.served_tokens += tokens;
        ++im.total_decode_tokens;
        plan.decode_tokens_total += tokens;
        plan.decode_req_ids.push_back(s.key);
        decode_grouped[s.model_id].push_back(s.key);
        auto mit = im.models.find(s.model_id);
        if (mit != im.models.end()) mit->second.decode_tokens_dispatched += tokens;
        FairShareServed & fs = plan.fair_share_served;
        FairShareServed & cfs = im.cumulative_served;
        switch (s.priority) {
            case PriorityClass::Interactive:
                fs.interactive_tokens += tokens; fs.interactive_decode += tokens; ++fs.interactive_events;
                cfs.interactive_tokens += tokens; cfs.interactive_decode += tokens; ++cfs.interactive_events;
                break;
            case PriorityClass::Normal:
                fs.normal_tokens += tokens; fs.normal_decode += tokens; ++fs.normal_events;
                cfs.normal_tokens += tokens; cfs.normal_decode += tokens; ++cfs.normal_events;
                break;
            case PriorityClass::Background:
                fs.background_tokens += tokens; fs.background_decode += tokens; ++fs.background_events;
                cfs.background_tokens += tokens; cfs.background_decode += tokens; ++cfs.background_events;
                break;
        }
        if (im.cfg.decode_token_budget_per_tick > 0u) --decode_remaining_cap;
        if (s.decoded_tokens >= s.decode_budget) {
            im.complete_session(s, &plan.completed_ids);
        }
    }
    plan.decode_by_model.reserve(decode_grouped.size());
    for (auto & kv : decode_grouped) {
        ModelDecodeDispatch d;
        d.model_id = kv.first;
        d.req_ids = std::move(kv.second);
        d.decode_tokens = static_cast<uint32_t>(d.req_ids.size());
        plan.decode_by_model.push_back(std::move(d));
    }

    // 7) Finalize observability + canonical receipt.
    const uint32_t final_slots = im.effective_active_slots();
    im.fill_observability(plan, final_slots, input.telemetry.valid);
    plan.status = Status::Ok;
    plan.admitted = true;
    plan.refusal_reason = first_refusal;
    if (!first_refusal.empty()) {
        // Refusal reason is typed; metrics.refusals_total was incremented.
    }
    plan.receipt_sha256 = Impl::compute_receipt(plan);
    return plan;
}

bool SessionFabricScheduler::pending(const std::string & req_id) const {
    const Impl::Session * s = impl_->find_session_const(req_id);
    if (!s) return false;
    return !is_terminal_state(s->state);
}

bool SessionFabricScheduler::active(const std::string & req_id) const {
    const Impl::Session * s = impl_->find_session_const(req_id);
    if (!s) return false;
    return s->holds_slot && Impl::is_active_state(s->state);
}

bool SessionFabricScheduler::has_session(const std::string & req_id) const {
    return impl_->find_session_const(req_id) != nullptr;
}


bool SessionFabricScheduler::get_session(const std::string & req_id, SessionSnapshot * out,
                                         std::string * reason) const {
    const Impl::Session * s = impl_->find_session_const(req_id);
    if (!s || !out) {
        if (reason) *reason = format_reason("NODATA:session-not-found", req_id);
        return false;
    }
    *out = Impl::snapshot_of(*s);
    if (reason) reason->clear();
    return true;
}

bool SessionFabricScheduler::get_session(uint64_t session_id, SessionSnapshot * out,
                                         std::string * reason) const {
    const Impl::Session * s = impl_->find_by_num_const(session_id);
    if (!s || !out) {
        if (reason) *reason = "NODATA:session-not-found";
        return false;
    }
    *out = Impl::snapshot_of(*s);
    if (reason) reason->clear();
    return true;
}

std::vector<SessionSnapshot> SessionFabricScheduler::sessions() const {
    std::vector<SessionSnapshot> out;
    out.reserve(impl_->sessions.size());
    for (const auto & kv : impl_->sessions) {
        out.push_back(Impl::snapshot_of(kv.second));
    }
    return out;
}

Metrics SessionFabricScheduler::metrics() const {
    return impl_->build_metrics(impl_->effective_active_slots());
}

std::vector<ModelMetrics> SessionFabricScheduler::model_metrics() const {
    return impl_->build_model_metrics(impl_->effective_active_slots());
}

std::vector<ModelLoadHint> SessionFabricScheduler::load_hints() const {
    return impl_->build_load_hints();
}

std::vector<ModelResidencyRecommendation> SessionFabricScheduler::residency_recommendations() const {
    return impl_->build_recommendations();
}

AdaptiveState SessionFabricScheduler::adaptive_state() const {
    return impl_->build_adaptive_state(false);
}

std::string SessionFabricScheduler::state_digest() const {
    return impl_->state_digest_impl(impl_->effective_active_slots());
}

std::string SessionFabricScheduler::diagnostic_dump() const {
    const Impl & im = *impl_;
    std::string out;
    out += "session_fabric config_digest=";
    out += im.config_digest;
    out += " config_valid=";
    out += im.config_valid ? "1" : "0";
    if (!im.config_valid) {
        out += " config_error=";
        out += im.config_error;
    }
    out += " last_tick=";
    out += std::to_string(im.last_tick);
    out += " cycles=";
    out += std::to_string(im.tick_cycles);
    out += " sessions=";
    out += std::to_string(im.sessions.size());
    out += " models=";
    out += std::to_string(im.models.size());
    out += "\n";
    const Metrics m = im.build_metrics(im.effective_active_slots());
    out += "metrics active=" + std::to_string(m.active_sessions) +
           " queued=" + std::to_string(m.queue_depth) +
           " preempted=" + std::to_string(m.preempted_sessions) +
           " kv_used=" + std::to_string(m.kv_used_bytes) +
           " kv_free=" + std::to_string(m.kv_free_bytes) +
           " slot_bps=" + std::to_string(m.slot_utilization_bps) +
           " prefill_ticks=" + std::to_string(m.total_prefill_tokens) +
           " decode_ticks=" + std::to_string(m.total_decode_tokens) +
           " preemptions=" + std::to_string(m.preemptions_total) +
           " expirations=" + std::to_string(m.deadline_expirations) + "\n";
    for (const auto & kv : im.sessions) {
        const Impl::Session & s = kv.second;
        out += "session id=" + s.key +
               " model=" + s.model_id +
               " state=" + session_state_name(s.state) +
               " prio=" + priority_class_name(s.priority) +
               " weight=" + std::to_string(s.priority_weight) +
               " prefill=" + std::to_string(s.prefilled_tokens) + "/" + std::to_string(s.prompt_tokens) +
               " decode=" + std::to_string(s.decoded_tokens) + "/" + std::to_string(s.decode_budget) +
               " kv=" + std::to_string(s.kv_bytes) +
               " wait=" + std::to_string(s.wait_ticks) +
               " preempted=" + std::to_string(s.preemption_count) +
               " slot=" + (s.holds_slot ? "1" : "0") +
               " prefix=" + s.prefix_hash + "\n";
    }
    for (const auto & kv : im.models) {
        out += "model id=" + kv.first +
               " resident=" + (kv.second.desc.resident ? "1" : "0") +
               " weight_bytes=" + std::to_string(kv.second.desc.weight_bytes) +
               " max_slots=" + std::to_string(kv.second.desc.max_slots) +
               " kv_budget=" + std::to_string(kv.second.desc.kv_memory_budget_bytes) + "\n";
    }
    const AdaptiveState a = im.build_adaptive_state(false);
    out += "adaptive enabled=" + std::string(a.enabled ? "1" : "0") +
           " chunk=" + std::to_string(a.effective_prefill_chunk_tokens) +
           " slots=" + std::to_string(a.effective_active_slots) +
           " adjustments=" + std::to_string(a.adjustments) +
           " reason=" + a.reason +
           " state_digest=" + a.state_digest + "\n";
    out += "state_digest=" + im.state_digest_impl(im.effective_active_slots()) + "\n";
    return out;
}

ReceiptVerification SessionFabricScheduler::verify_receipt(const PlanTickResult & plan) {
    ReceiptVerification v;
    if (plan.receipt_sha256.empty()) {
        v.ok = false;
        v.status = Status::ReceiptMissing;
        v.reason = "NODATA:receipt-missing";
        return v;
    }
    if (!is_lower_sha256_hex(plan.receipt_sha256)) {
        v.ok = false;
        v.status = Status::ReceiptMalformed;
        v.reason = "RED:receipt-malformed";
        return v;
    }
    v.expected_sha256 = Impl::compute_receipt(plan);
    if (v.expected_sha256 != plan.receipt_sha256) {
        v.ok = false;
        v.status = Status::ReceiptTampered;
        v.reason = "RED:receipt-tampered";
        return v;
    }
    v.ok = true;
    v.status = Status::Ok;
    v.reason.clear();
    return v;
}

} // namespace cyber_llama::session_fabric
