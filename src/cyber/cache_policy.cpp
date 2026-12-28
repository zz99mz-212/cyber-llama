#include "cyber_llama/cache_policy.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <map>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace cyber_llama {
namespace cache_policy {

// -----------------------------------------------------------------------------
// Self-contained SHA-256 (FIPS 180-4)
// -----------------------------------------------------------------------------

namespace {

constexpr uint32_t kSha256K[64] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u,
};

inline uint32_t rotr32(uint32_t x, uint32_t n) {
    return (x >> n) | (x << (32u - n));
}

void sha256_compress(uint32_t state[8], const uint8_t block[64]) {
    uint32_t w[64];
    for (int i = 0; i < 16; ++i) {
        w[i] = (uint32_t(block[i * 4 + 0]) << 24) |
               (uint32_t(block[i * 4 + 1]) << 16) |
               (uint32_t(block[i * 4 + 2]) << 8) |
               (uint32_t(block[i * 4 + 3]));
    }
    for (int i = 16; i < 64; ++i) {
        const uint32_t s0 = rotr32(w[i - 15], 7) ^ rotr32(w[i - 15], 18) ^ (w[i - 15] >> 3);
        const uint32_t s1 = rotr32(w[i - 2], 17) ^ rotr32(w[i - 2], 19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }

    uint32_t a = state[0], b = state[1], c = state[2], d = state[3];
    uint32_t e = state[4], f = state[5], g = state[6], h = state[7];

    for (int i = 0; i < 64; ++i) {
        const uint32_t s1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
        const uint32_t ch = (e & f) ^ ((~e) & g);
        const uint32_t t1 = h + s1 + ch + kSha256K[i] + w[i];
        const uint32_t s0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
        const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        const uint32_t t2 = s0 + maj;
        h = g; g = f; f = e; e = d + t1;
        d = c; c = b; b = a; a = t1 + t2;
    }

    state[0] += a; state[1] += b; state[2] += c; state[3] += d;
    state[4] += e; state[5] += f; state[6] += g; state[7] += h;
}

// --- small helpers -----------------------------------------------------------

bool finite(double v) {
    return std::isfinite(v);
}

Outcome out(PolicyCode code) {
    return Outcome{code, policy_code_reason(code)};
}

Outcome ok() {
    return out(PolicyCode::Ok);
}

void put_u32(std::vector<uint8_t> & b, uint32_t v) {
    for (int i = 0; i < 4; ++i) b.push_back(static_cast<uint8_t>((v >> (8 * i)) & 0xFFu));
}

void put_u64(std::vector<uint8_t> & b, uint64_t v) {
    for (int i = 0; i < 8; ++i) b.push_back(static_cast<uint8_t>((v >> (8 * i)) & 0xFFu));
}

uint64_t double_bits(double v) {
    uint64_t u = 0;
    std::memcpy(&u, &v, sizeof u);
    return u;
}

void encode_spill(std::vector<uint8_t> & b, const SpillRecord & r) {
    put_u64(b, r.token_id);
    put_u32(b, r.block_id);
    put_u64(b, r.frequency);
    put_u64(b, double_bits(r.attention));
    put_u64(b, double_bits(r.importance));
    put_u64(b, r.bytes);
    const uint8_t flags = static_cast<uint8_t>((r.pinned ? 1u : 0u) |
                                               (r.sink ? 2u : 0u) |
                                               (r.anchor ? 4u : 0u));
    b.push_back(flags);
    put_u64(b, r.evicted_pass);
}

std::string spill_record_sha(const SpillRecord & r) {
    std::vector<uint8_t> b;
    b.reserve(8 + 4 + 8 + 8 + 8 + 8 + 1 + 8);
    encode_spill(b, r);
    return sha256_hex(b.empty() ? nullptr : b.data(), b.size());
}

std::string json_bool(bool v) {
    return v ? "true" : "false";
}

std::string json_double(double v) {
    char buf[64];
    std::snprintf(buf, sizeof buf, "%.17g", v);
    return std::string(buf);
}

void json_string(std::string & o, const std::string & s) {
    o.push_back('"');
    for (unsigned char c : s) {
        switch (c) {
            case '"':  o += "\\\""; break;
            case '\\': o += "\\\\"; break;
            case '\n': o += "\\n"; break;
            case '\r': o += "\\r"; break;
            case '\t': o += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof buf, "\\u%04x", static_cast<unsigned>(c));
                    o += buf;
                } else {
                    o.push_back(static_cast<char>(c));
                }
        }
    }
    o.push_back('"');
}

// --- config / metadata validation -------------------------------------------

Outcome validate_config(const PolicyConfig & c) {
    const int kind = static_cast<int>(c.kind);
    if (kind < static_cast<int>(PolicyKind::Lru) || kind > static_cast<int>(PolicyKind::HybridSalience)) {
        return out(PolicyCode::InvalidArgument);
    }
    if (c.entry_budget == 0 || c.byte_budget == 0) return out(PolicyCode::InvalidArgument);
    if (c.aging_interval == 0 || c.diversity_quota == 0 || c.starvation_rounds == 0) {
        return out(PolicyCode::InvalidArgument);
    }

    const double weights[4] = {c.w_attention, c.w_recency, c.w_frequency, c.w_importance};
    for (double w : weights) {
        if (!finite(w)) return out(PolicyCode::NonFinite);
        if (w < 0.0) return out(PolicyCode::InvalidArgument);
    }
    if (!finite(c.salience_decay)) return out(PolicyCode::NonFinite);
    if (c.salience_decay <= 0.0 || c.salience_decay > 1.0) return out(PolicyCode::InvalidArgument);
    if (!finite(c.hysteresis_margin)) return out(PolicyCode::NonFinite);
    if (c.hysteresis_margin < 0.0) return out(PolicyCode::InvalidArgument);
    if (c.w_attention + c.w_recency + c.w_frequency + c.w_importance <= 0.0) {
        return out(PolicyCode::InvalidArgument);
    }
    return ok();
}

Outcome validate_meta(const TokenMeta & m) {
    if (m.bytes == 0) return out(PolicyCode::InvalidArgument);
    if (!finite(m.attention) || !finite(m.importance)) return out(PolicyCode::NonFinite);
    if (m.attention < 0.0 || m.importance < 0.0 || m.importance > 1.0) {
        return out(PolicyCode::InvalidArgument);
    }
    return ok();
}

// --- internal entry ---------------------------------------------------------

struct Entry {
    TokenMeta meta;
    uint64_t  ordinal           = 0;
    uint32_t  candidate_streak  = 0;
    bool      evict_armed       = false;
    bool      armed_initialized = false;
};

} // namespace

// -----------------------------------------------------------------------------
// Public SHA helpers
// -----------------------------------------------------------------------------

void sha256_bytes(const uint8_t * data, size_t len, uint8_t out[32]) {
    uint32_t state[8] = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u,
    };

    size_t offset = 0;
    while (len - offset >= 64) {
        sha256_compress(state, data + offset);
        offset += 64;
    }

    uint8_t tail[128];
    std::memset(tail, 0, sizeof tail);
    const size_t rem = len - offset;
    if (rem != 0) std::memcpy(tail, data + offset, rem);
    tail[rem] = 0x80;

    const size_t total = (rem + 1 + 8 <= 64) ? 64 : 128;
    const uint64_t bit_len = static_cast<uint64_t>(len) * 8u;
    for (int i = 0; i < 8; ++i) {
        tail[total - 1 - static_cast<size_t>(i)] = static_cast<uint8_t>((bit_len >> (8 * i)) & 0xFFu);
    }

    sha256_compress(state, tail);
    if (total == 128) sha256_compress(state, tail + 64);

    for (int i = 0; i < 8; ++i) {
        out[i * 4 + 0] = static_cast<uint8_t>((state[i] >> 24) & 0xFFu);
        out[i * 4 + 1] = static_cast<uint8_t>((state[i] >> 16) & 0xFFu);
        out[i * 4 + 2] = static_cast<uint8_t>((state[i] >> 8) & 0xFFu);
        out[i * 4 + 3] = static_cast<uint8_t>(state[i] & 0xFFu);
    }
}

std::string hex_digest(const uint8_t digest[32]) {
    static const char kHex[] = "0123456789abcdef";
    std::string s(64, '0');
    for (int i = 0; i < 32; ++i) {
        s[static_cast<size_t>(2 * i)]     = kHex[digest[i] >> 4];
        s[static_cast<size_t>(2 * i + 1)] = kHex[digest[i] & 0x0Fu];
    }
    return s;
}

std::string sha256_hex(const uint8_t * data, size_t len) {
    uint8_t digest[32];
    sha256_bytes(data, len, digest);
    return hex_digest(digest);
}

const char * policy_kind_name(PolicyKind kind) noexcept {
    switch (kind) {
        case PolicyKind::Lru:            return "lru";
        case PolicyKind::Lfu:            return "lfu";
        case PolicyKind::H2o:            return "h2o";
        case PolicyKind::SnapKv:         return "snapkv";
        case PolicyKind::HybridSalience: return "hybrid-salience";
    }
    return "unknown";
}

const char * policy_code_reason(PolicyCode code) noexcept {
    switch (code) {
        case PolicyCode::Ok:              return "OK";
        case PolicyCode::InvalidArgument: return "NODATA:invalid-argument";
        case PolicyCode::NotFound:        return "NODATA:not-found";
        case PolicyCode::NonFinite:       return "NODATA:non-finite";
        case PolicyCode::Duplicate:       return "RED:duplicate";
        case PolicyCode::OverBudget:      return "RED:overbudget";
        case PolicyCode::Tamper:          return "RED:tamper";
        case PolicyCode::Empty:           return "NODATA:empty";
    }
    return "NODATA:unknown";
}

// -----------------------------------------------------------------------------
// Implementation
// -----------------------------------------------------------------------------

struct CachePolicy::Impl {
    PolicyConfig cfg;
    Outcome      cfg_status;
    std::map<uint64_t, Entry>       entries;
    std::map<uint64_t, SpillRecord> spill;
    uint64_t ordinal_counter = 0;
    uint64_t pass_counter    = 0;
    uint64_t evicted_total   = 0;
    uint64_t last_aging_epoch = 0;

    uint64_t resident_bytes() const {
        uint64_t sum = 0;
        for (const auto & kv : entries) sum += kv.second.meta.bytes;
        return sum;
    }

    std::map<uint64_t, double> compute_scores() const;

    // Entries that must never be evicted: pinned/zone-A, sinks, anchors; plus
    // the recent window (H2O/SnapKV) and top-k important set (SnapKV).
    std::set<uint64_t> protected_ids() const;

    void apply_aging(uint64_t tick);

    std::string spill_index_sha() const;
};

std::map<uint64_t, double> CachePolicy::Impl::compute_scores() const {
    std::map<uint64_t, double> scores;

    if (cfg.kind == PolicyKind::HybridSalience) {
        double max_attn = 0.0, max_rec = 0.0, max_freq = 0.0;
        for (const auto & kv : entries) {
            max_attn = std::max(max_attn, kv.second.meta.attention);
            max_rec  = std::max(max_rec, static_cast<double>(kv.second.meta.last_access));
            max_freq = std::max(max_freq, static_cast<double>(kv.second.meta.frequency));
        }
        auto norm = [](double v, double m) { return m > 0.0 ? v / m : 0.0; };
        for (const auto & kv : entries) {
            const TokenMeta & m = kv.second.meta;
            scores[kv.first] = cfg.w_attention * norm(m.attention, max_attn) +
                               cfg.w_recency   * norm(static_cast<double>(m.last_access), max_rec) +
                               cfg.w_frequency * norm(static_cast<double>(m.frequency), max_freq) +
                               cfg.w_importance * m.importance;
        }
        return scores;
    }

    for (const auto & kv : entries) {
        const TokenMeta & m = kv.second.meta;
        double s = 0.0;
        switch (cfg.kind) {
            case PolicyKind::Lru:    s = static_cast<double>(m.last_access); break;
            case PolicyKind::Lfu:    s = static_cast<double>(m.frequency); break;
            case PolicyKind::H2o:    s = m.attention; break;
            case PolicyKind::SnapKv: s = m.attention; break;
            case PolicyKind::HybridSalience: break;
        }
        scores[kv.first] = s;
    }
    return scores;
}

std::set<uint64_t> CachePolicy::Impl::protected_ids() const {
    std::set<uint64_t> prot;

    for (const auto & kv : entries) {
        const TokenMeta & m = kv.second.meta;
        if (m.pinned || m.sink || m.anchor || m.token_id < static_cast<uint64_t>(cfg.sink_tokens)) {
            prot.insert(kv.first);
        }
    }

    if (cfg.kind == PolicyKind::H2o || cfg.kind == PolicyKind::SnapKv) {
        std::vector<uint64_t> ids;
        ids.reserve(entries.size());
        for (const auto & kv : entries) ids.push_back(kv.first);
        std::sort(ids.begin(), ids.end(), [&](uint64_t a, uint64_t b) {
            const TokenMeta & ma = entries.at(a).meta;
            const TokenMeta & mb = entries.at(b).meta;
            if (ma.last_access != mb.last_access) return ma.last_access > mb.last_access;
            return a > b;
        });
        for (size_t i = 0; i < ids.size() && i < cfg.recent_window; ++i) prot.insert(ids[i]);
    }

    if (cfg.kind == PolicyKind::SnapKv) {
        std::vector<uint64_t> ids;
        ids.reserve(entries.size());
        for (const auto & kv : entries) ids.push_back(kv.first);
        std::sort(ids.begin(), ids.end(), [&](uint64_t a, uint64_t b) {
            const TokenMeta & ma = entries.at(a).meta;
            const TokenMeta & mb = entries.at(b).meta;
            if (ma.importance != mb.importance) return ma.importance > mb.importance;
            if (ma.attention != mb.attention) return ma.attention > mb.attention;
            return a > b;
        });
        for (size_t i = 0; i < ids.size() && i < cfg.important_k; ++i) prot.insert(ids[i]);
    }

    return prot;
}

void CachePolicy::Impl::apply_aging(uint64_t tick) {
    const uint64_t interval = cfg.aging_interval;
    if (interval == 0) return;
    const uint64_t epoch = tick / interval;
    if (epoch <= last_aging_epoch) return;
    for (auto & kv : entries) {
        kv.second.meta.frequency /= 2;
        kv.second.meta.attention *= cfg.salience_decay;
    }
    last_aging_epoch = epoch;
}

std::string CachePolicy::Impl::spill_index_sha() const {
    std::vector<uint8_t> all;
    all.reserve(spill.size() * 53);
    for (const auto & kv : spill) encode_spill(all, kv.second);
    return sha256_hex(all.empty() ? nullptr : all.data(), all.size());
}

// --- construction / moves ---------------------------------------------------

CachePolicy::CachePolicy(PolicyConfig config)
    : impl_(std::make_unique<Impl>()) {
    impl_->cfg = config;
    impl_->cfg_status = validate_config(config);
}

CachePolicy::~CachePolicy() = default;
CachePolicy::CachePolicy(CachePolicy && other) noexcept = default;
CachePolicy & CachePolicy::operator=(CachePolicy && other) noexcept = default;

const PolicyConfig & CachePolicy::config() const noexcept {
    return impl_->cfg;
}

Outcome CachePolicy::config_status() const {
    return impl_->cfg_status;
}

// --- mutation ---------------------------------------------------------------

Outcome CachePolicy::insert(const TokenMeta & meta) {
    if (!impl_->cfg_status.ok()) return impl_->cfg_status;
    const Outcome valid = validate_meta(meta);
    if (!valid.ok()) return valid;
    if (impl_->entries.count(meta.token_id) != 0) return out(PolicyCode::Duplicate);

    Entry e;
    e.meta = meta;
    e.ordinal = ++impl_->ordinal_counter;
    impl_->entries.emplace(meta.token_id, e);
    return ok();
}

Outcome CachePolicy::upsert(const TokenMeta & meta) {
    if (!impl_->cfg_status.ok()) return impl_->cfg_status;
    const Outcome valid = validate_meta(meta);
    if (!valid.ok()) return valid;

    auto it = impl_->entries.find(meta.token_id);
    if (it == impl_->entries.end()) return insert(meta);
    it->second.meta = meta;
    return ok();
}

Outcome CachePolicy::touch(uint64_t token_id, uint64_t tick, double attention_delta) {
    if (!impl_->cfg_status.ok()) return impl_->cfg_status;
    if (!finite(attention_delta)) return out(PolicyCode::NonFinite);
    if (attention_delta < 0.0) return out(PolicyCode::InvalidArgument);

    auto it = impl_->entries.find(token_id);
    if (it == impl_->entries.end()) return out(PolicyCode::NotFound);

    TokenMeta & m = it->second.meta;
    const double next_attn = m.attention + attention_delta;
    if (!finite(next_attn)) return out(PolicyCode::NonFinite);
    m.attention = next_attn;
    if (m.frequency != std::numeric_limits<uint64_t>::max()) ++m.frequency;
    m.last_access = std::max(m.last_access, tick);
    return ok();
}

bool CachePolicy::contains(uint64_t token_id) const {
    return impl_->entries.count(token_id) != 0;
}

bool CachePolicy::get(uint64_t token_id, TokenMeta & out_meta) const {
    auto it = impl_->entries.find(token_id);
    if (it == impl_->entries.end()) return false;
    out_meta = it->second.meta;
    return true;
}

size_t CachePolicy::entry_count() const {
    return impl_->entries.size();
}

uint64_t CachePolicy::resident_bytes() const {
    return impl_->resident_bytes();
}

uint64_t CachePolicy::evicted_total() const {
    return impl_->evicted_total;
}

uint64_t CachePolicy::pass_count() const {
    return impl_->pass_counter;
}

Outcome CachePolicy::score_of(uint64_t token_id, double & out_score) const {
    if (!impl_->cfg_status.ok()) return impl_->cfg_status;
    const std::map<uint64_t, double> scores = impl_->compute_scores();
    auto it = scores.find(token_id);
    if (it == scores.end()) return out(PolicyCode::NotFound);
    out_score = it->second;
    return ok();
}

// --- eviction ---------------------------------------------------------------

CachePolicy::EvictionReport CachePolicy::evict(uint64_t tick) {
    EvictionReport rep;

    if (!impl_->cfg_status.ok()) {
        rep.outcome = impl_->cfg_status;
        rep.pass = static_cast<uint32_t>(impl_->pass_counter);
        rep.trace_sha256 = trace_sha256();
        return rep;
    }

    impl_->apply_aging(tick);
    ++impl_->pass_counter;
    rep.pass = static_cast<uint32_t>(impl_->pass_counter);

    const std::map<uint64_t, double> scores = impl_->compute_scores();
    const std::set<uint64_t> prot = impl_->protected_ids();
    const uint64_t total_bytes = impl_->resident_bytes();

    if (impl_->entries.size() <= impl_->cfg.entry_budget && total_bytes <= impl_->cfg.byte_budget) {
        rep.outcome = ok();
        rep.trace_sha256 = trace_sha256();
        return rep;
    }

    uint64_t prot_entries = 0;
    uint64_t prot_bytes = 0;
    for (const auto & kv : impl_->entries) {
        if (prot.count(kv.first) != 0) {
            ++prot_entries;
            prot_bytes += kv.second.meta.bytes;
        }
    }
    rep.protected_retained = static_cast<uint32_t>(
            std::min<uint64_t>(prot_entries, std::numeric_limits<uint32_t>::max()));

    if (prot_entries > impl_->cfg.entry_budget || prot_bytes > impl_->cfg.byte_budget) {
        rep.outcome = out(PolicyCode::OverBudget);
        rep.trace_sha256 = trace_sha256();
        return rep;
    }

    std::vector<uint64_t> candidates;
    candidates.reserve(impl_->entries.size());
    for (const auto & kv : impl_->entries) {
        if (prot.count(kv.first) == 0) candidates.push_back(kv.first);
    }

    // Hysteresis: two-threshold band around the median candidate score. An
    // entry above the band is disarmed (retained); below the band it is armed
    // (evictable); inside the band it keeps its previous state.
    if (!candidates.empty()) {
        std::vector<double> vals;
        vals.reserve(candidates.size());
        for (uint64_t id : candidates) vals.push_back(scores.at(id));
        std::sort(vals.begin(), vals.end());
        const double cut = vals[vals.size() / 2];
        const double margin = impl_->cfg.hysteresis_margin;
        const double high = cut + margin;
        const double low = cut - margin;
        for (uint64_t id : candidates) {
            Entry & e = impl_->entries.at(id);
            const double s = scores.at(id);
            if (!e.armed_initialized) {
                e.evict_armed = (s <= cut);
                e.armed_initialized = true;
            } else if (margin > 0.0) {
                if (s >= high) e.evict_armed = false;
                else if (s <= low) e.evict_armed = true;
            } else {
                e.evict_armed = (s <= cut);
            }
        }
    }

    // Eviction priority: armed first, then ascending score, then older
    // recency, then token_id (total order => deterministic).
    std::sort(candidates.begin(), candidates.end(), [&](uint64_t a, uint64_t b) {
        const Entry & ea = impl_->entries.at(a);
        const Entry & eb = impl_->entries.at(b);
        if (ea.evict_armed != eb.evict_armed) return ea.evict_armed;
        const double sa = scores.at(a);
        const double sb = scores.at(b);
        if (sa != sb) return sa < sb;
        if (ea.meta.last_access != eb.meta.last_access) return ea.meta.last_access < eb.meta.last_access;
        return a < b;
    });

    uint64_t cur_entries = impl_->entries.size();
    uint64_t cur_bytes = total_bytes;
    std::set<uint64_t> chosen;
    std::set<uint64_t> deferred;
    std::map<uint32_t, uint32_t> block_evict;

    auto budget_met = [&]() {
        return cur_entries <= impl_->cfg.entry_budget && cur_bytes <= impl_->cfg.byte_budget;
    };
    auto choose = [&](uint64_t id) {
        const Entry & e = impl_->entries.at(id);
        chosen.insert(id);
        block_evict[e.meta.block_id] += 1;
        --cur_entries;
        cur_bytes -= e.meta.bytes;
    };

    // First pass: honour the diversity quota unless the entry is starving.
    for (uint64_t id : candidates) {
        if (budget_met()) break;
        if (chosen.count(id) != 0) continue;
        const Entry & e = impl_->entries.at(id);
        const bool quota_full = block_evict[e.meta.block_id] >= impl_->cfg.diversity_quota;
        bool other_available = false;
        if (quota_full) {
            for (uint64_t o : candidates) {
                if (chosen.count(o) != 0 || o == id) continue;
                if (block_evict[impl_->entries.at(o).meta.block_id] < impl_->cfg.diversity_quota) {
                    other_available = true;
                    break;
                }
            }
        }
        const bool starved = e.candidate_streak >= impl_->cfg.starvation_rounds;
        if (quota_full && other_available && !starved) {
            deferred.insert(id);
            continue;
        }
        if (quota_full && other_available && starved) ++rep.starvation_forced;
        choose(id);
    }

    // Second pass: if the quota could not satisfy the budget, ignore it.
    if (!budget_met()) {
        for (uint64_t id : candidates) {
            if (budget_met()) break;
            if (chosen.count(id) != 0) continue;
            choose(id);
        }
    }
    rep.diversity_deferred = static_cast<uint32_t>(deferred.size());

    for (uint64_t id : chosen) {
        auto it = impl_->entries.find(id);
        if (it == impl_->entries.end()) continue;
        rep.freed_bytes += it->second.meta.bytes;
        if (impl_->cfg.spill_enabled) {
            SpillRecord r;
            r.token_id     = it->second.meta.token_id;
            r.block_id     = it->second.meta.block_id;
            r.frequency    = it->second.meta.frequency;
            r.attention    = it->second.meta.attention;
            r.importance   = it->second.meta.importance;
            r.bytes        = it->second.meta.bytes;
            r.pinned       = it->second.meta.pinned;
            r.sink         = it->second.meta.sink;
            r.anchor       = it->second.meta.anchor;
            r.evicted_pass = impl_->pass_counter;
            r.sha256       = spill_record_sha(r);
            impl_->spill[r.token_id] = r;
            rep.spilled_ids.push_back(id);
        }
        impl_->entries.erase(it);
        ++impl_->evicted_total;
    }
    rep.evicted = static_cast<uint32_t>(chosen.size());
    rep.evicted_ids.assign(chosen.begin(), chosen.end());
    std::sort(rep.evicted_ids.begin(), rep.evicted_ids.end());
    std::sort(rep.spilled_ids.begin(), rep.spilled_ids.end());

    // Starvation bookkeeping: deferred survivors accumulate one strike.
    for (uint64_t id : deferred) {
        auto it = impl_->entries.find(id);
        if (it != impl_->entries.end() && it->second.candidate_streak < 1000000u) {
            ++it->second.candidate_streak;
        }
    }
    for (uint64_t id : candidates) {
        if (deferred.count(id) != 0 || chosen.count(id) != 0) continue;
        auto it = impl_->entries.find(id);
        if (it != impl_->entries.end()) it->second.candidate_streak = 0;
    }

    rep.outcome = budget_met() ? ok() : out(PolicyCode::OverBudget);
    rep.trace_sha256 = trace_sha256();
    return rep;
}

// --- cold spill / restore ----------------------------------------------------

Outcome CachePolicy::spill_lookup(uint64_t token_id, SpillRecord & out_record) const {
    auto it = impl_->spill.find(token_id);
    if (it == impl_->spill.end()) return out(PolicyCode::NotFound);
    out_record = it->second;
    return ok();
}

size_t CachePolicy::spill_count() const {
    return impl_->spill.size();
}

std::string CachePolicy::spill_index_sha256() const {
    return impl_->spill_index_sha();
}

Outcome CachePolicy::restore(const SpillRecord & record, uint64_t tick) {
    if (!impl_->cfg_status.ok()) return impl_->cfg_status;

    const std::string want = spill_record_sha(record);
    if (record.sha256.size() != want.size()) return out(PolicyCode::Tamper);
    unsigned diff = 0;
    for (size_t i = 0; i < want.size(); ++i) {
        diff |= static_cast<unsigned>(static_cast<unsigned char>(record.sha256[i]) ^
                                      static_cast<unsigned char>(want[i]));
    }
    if (diff != 0) return out(PolicyCode::Tamper);

    TokenMeta m;
    m.token_id    = record.token_id;
    m.block_id    = record.block_id;
    m.frequency   = record.frequency;
    m.attention   = record.attention;
    m.importance  = record.importance;
    m.bytes       = record.bytes;
    m.pinned      = record.pinned;
    m.sink        = record.sink;
    m.anchor      = record.anchor;
    m.last_access = tick;

    const Outcome valid = validate_meta(m);
    if (!valid.ok()) return valid;
    if (impl_->entries.count(record.token_id) != 0) return out(PolicyCode::Duplicate);

    Entry e;
    e.meta = m;
    e.ordinal = ++impl_->ordinal_counter;
    impl_->entries.emplace(record.token_id, e);
    return ok();
}

Outcome CachePolicy::restore(uint64_t token_id, uint64_t tick) {
    auto it = impl_->spill.find(token_id);
    if (it == impl_->spill.end()) return out(PolicyCode::NotFound);
    const SpillRecord record = it->second;
    const Outcome o = restore(record, tick);
    if (o.ok()) impl_->spill.erase(it);
    return o;
}

// --- canonical trace / receipt ----------------------------------------------

std::string CachePolicy::trace_json() const {
    std::map<uint64_t, double> scores;
    if (impl_->cfg_status.ok()) scores = impl_->compute_scores();

    std::string o;
    o += "{\"byte_budget\":";
    o += std::to_string(impl_->cfg.byte_budget);
    o += ",\"entries\":[";
    bool first = true;
    for (const auto & kv : impl_->entries) {
        const Entry & e = kv.second;
        if (!first) o.push_back(',');
        first = false;
        o += "{\"anchor\":";      o += json_bool(e.meta.anchor);
        o += ",\"attention\":";   o += json_double(e.meta.attention);
        o += ",\"block_id\":";    o += std::to_string(e.meta.block_id);
        o += ",\"bytes\":";       o += std::to_string(e.meta.bytes);
        o += ",\"frequency\":";   o += std::to_string(e.meta.frequency);
        o += ",\"importance\":";  o += json_double(e.meta.importance);
        o += ",\"last_access\":"; o += std::to_string(e.meta.last_access);
        o += ",\"pinned\":";      o += json_bool(e.meta.pinned);
        o += ",\"score\":";       o += json_double(scores.count(kv.first) != 0 ? scores.at(kv.first) : 0.0);
        o += ",\"sink\":";        o += json_bool(e.meta.sink);
        o += ",\"token_id\":";    o += std::to_string(e.meta.token_id);
        o.push_back('}');
    }
    o += "],\"entry_budget\":";
    o += std::to_string(impl_->cfg.entry_budget);
    o += ",\"kind\":";
    json_string(o, policy_kind_name(impl_->cfg.kind));
    o += ",\"pass\":";
    o += std::to_string(impl_->pass_counter);
    o += ",\"resident_bytes\":";
    o += std::to_string(impl_->resident_bytes());
    o += ",\"spill_count\":";
    o += std::to_string(impl_->spill.size());
    o.push_back('}');
    return o;
}

std::string CachePolicy::trace_sha256() const {
    const std::string trace = trace_json();
    return sha256_hex(trace.empty() ? nullptr : reinterpret_cast<const uint8_t *>(trace.data()),
                      trace.size());
}

std::string CachePolicy::receipt_json() const {
    std::string o;
    o += "{\"byte_budget\":";
    o += std::to_string(impl_->cfg.byte_budget);
    o += ",\"entry_budget\":";
    o += std::to_string(impl_->cfg.entry_budget);
    o += ",\"evicted_total\":";
    o += std::to_string(impl_->evicted_total);
    o += ",\"kind\":";
    json_string(o, policy_kind_name(impl_->cfg.kind));
    o += ",\"pass\":";
    o += std::to_string(impl_->pass_counter);
    o += ",\"resident_bytes\":";
    o += std::to_string(impl_->resident_bytes());
    o += ",\"resident_entries\":";
    o += std::to_string(impl_->entries.size());
    o += ",\"spill_count\":";
    o += std::to_string(impl_->spill.size());
    o += ",\"spill_index_sha256\":";
    json_string(o, impl_->spill_index_sha());
    o += ",\"trace_sha256\":";
    json_string(o, trace_sha256());
    o.push_back('}');
    return o;
}

void CachePolicy::reset() {
    impl_->entries.clear();
    impl_->spill.clear();
    impl_->ordinal_counter = 0;
    impl_->pass_counter = 0;
    impl_->evicted_total = 0;
    impl_->last_aging_epoch = 0;
}

} // namespace cache_policy
} // namespace cyber_llama
