#include "cyber_llama/load_simulator.hpp"

#include <algorithm>
#include <cinttypes>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <limits>
#include <map>
#include <queue>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace cyber_llama {
namespace load_simulator {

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

void sha256_bytes(const uint8_t * data, size_t len, uint8_t out[32]) {
    uint32_t state[8] = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u,
    };
    const uint8_t * p = (data == nullptr) ? reinterpret_cast<const uint8_t *>("") : data;
    size_t offset = 0;
    while (len - offset >= 64) {
        sha256_compress(state, p + offset);
        offset += 64;
    }
    uint8_t tail[128];
    std::memset(tail, 0, sizeof(tail));
    const size_t rest = len - offset;
    if (rest > 0) std::memcpy(tail, p + offset, rest);
    tail[rest] = 0x80u;
    const size_t total = (rest + 1 + 8 <= 64) ? 64 : 128;
    const uint64_t bits = static_cast<uint64_t>(len) * 8ull;
    for (int i = 0; i < 8; ++i) {
        tail[total - 1 - static_cast<size_t>(i)] = static_cast<uint8_t>((bits >> (8 * i)) & 0xffu);
    }
    sha256_compress(state, tail);
    if (total == 128) sha256_compress(state, tail + 64);

    for (int i = 0; i < 8; ++i) {
        out[i * 4 + 0] = static_cast<uint8_t>((state[i] >> 24) & 0xffu);
        out[i * 4 + 1] = static_cast<uint8_t>((state[i] >> 16) & 0xffu);
        out[i * 4 + 2] = static_cast<uint8_t>((state[i] >> 8) & 0xffu);
        out[i * 4 + 3] = static_cast<uint8_t>(state[i] & 0xffu);
    }
}

std::string hex_digest(const uint8_t digest[32]) {
    static const char * kHex = "0123456789abcdef";
    std::string out(64, '0');
    for (size_t i = 0; i < 32; ++i) {
        out[i * 2 + 0] = kHex[(digest[i] >> 4) & 0x0fu];
        out[i * 2 + 1] = kHex[digest[i] & 0x0fu];
    }
    return out;
}

} // namespace

std::string sha256_hex(const uint8_t * data, size_t len) {
    uint8_t digest[32];
    sha256_bytes(data, len, digest);
    return hex_digest(digest);
}

std::string receipt_sha256(const std::string & receipt_text) {
    return sha256_hex(reinterpret_cast<const uint8_t *>(receipt_text.data()), receipt_text.size());
}

// -----------------------------------------------------------------------------
// Typed outcomes and policy names
// -----------------------------------------------------------------------------

const char * sim_code_reason(SimCode code) noexcept {
    switch (code) {
        case SimCode::Ok:                 return "OK";
        case SimCode::InvalidArgument:    return "NODATA:invalid-argument";
        case SimCode::InvalidConfig:      return "NODATA:invalid-config";
        case SimCode::QueueFull:          return "RED:queue-full";
        case SimCode::VramExceeded:       return "RED:vram-exceeded";
        case SimCode::QuietHours:         return "NODATA:local-model-forbidden-quiet-hours";
        case SimCode::ThermalUnavailable: return "NODATA:thermal-unavailable";
        case SimCode::Cancelled:          return "NODATA:cancelled";
        case SimCode::Overflow:           return "NODATA:overflow";
        case SimCode::NonFinite:          return "NODATA:non-finite";
        case SimCode::DuplicateRequest:   return "NODATA:duplicate-request";
        case SimCode::StepLimit:          return "RED:step-limit";
    }
    return "NODATA:unknown-sim-code";
}

const char * queue_policy_name(QueuePolicy policy) noexcept {
    switch (policy) {
        case QueuePolicy::Fcfs:           return "fcfs";
        case QueuePolicy::StaticPriority: return "static-priority";
        case QueuePolicy::RoundRobin:     return "round-robin";
    }
    return "unknown";
}

const char * batching_mode_name(BatchingMode mode) noexcept {
    switch (mode) {
        case BatchingMode::Static:     return "static";
        case BatchingMode::Continuous: return "continuous";
    }
    return "unknown";
}

// -----------------------------------------------------------------------------
// Configuration / request validation
// -----------------------------------------------------------------------------

namespace {

constexpr uint8_t  kRankArrival   = 0;
constexpr uint8_t  kRankStepEnd   = 1;
constexpr uint8_t  kRankCancel    = 2;
constexpr uint8_t  kRankStepStart = 3;
constexpr uint64_t kNsPerSecond   = 1000000000ull;
constexpr uint64_t kMaxSteps      = 50000000ull;

bool finite_positive(double v) noexcept {
    return std::isfinite(v) && v > 0.0;
}

bool valid_fraction(double v) noexcept {
    return std::isfinite(v) && v >= 0.0 && v <= 1.0;
}

bool valid_unit_positive(double v) noexcept {
    return std::isfinite(v) && v > 0.0 && v <= 1.0;
}

Outcome validate_config(const SimConfig & c) {
    const ModelConfig & m = c.model;
    const ServiceConfig & s = c.service;
    if (!finite_positive(m.prefill_tokens_per_sec)) {
        return Outcome{SimCode::InvalidConfig, "NODATA:invalid-prefill-throughput"};
    }
    if (!finite_positive(m.decode_tokens_per_sec)) {
        return Outcome{SimCode::InvalidConfig, "NODATA:invalid-decode-throughput"};
    }
    if (m.max_batch_tokens == 0u) {
        return Outcome{SimCode::InvalidConfig, "NODATA:invalid-max-batch-tokens"};
    }
    if (m.max_batch_requests == 0u) {
        return Outcome{SimCode::InvalidConfig, "NODATA:invalid-max-batch-requests"};
    }
    if (m.max_prefill_chunk == 0u) {
        return Outcome{SimCode::InvalidConfig, "NODATA:invalid-max-prefill-chunk"};
    }
    if (m.slots == 0u) {
        return Outcome{SimCode::InvalidConfig, "NODATA:invalid-slots"};
    }
    if (m.kv_bytes_per_token == 0u) {
        return Outcome{SimCode::InvalidConfig, "NODATA:invalid-kv-bytes-per-token"};
    }
    if (m.vram_kv_bytes == 0u) {
        return Outcome{SimCode::InvalidConfig, "NODATA:invalid-vram-kv-bytes"};
    }
    if (!valid_fraction(m.prefix_hit_prefill_factor)) {
        return Outcome{SimCode::InvalidConfig, "NODATA:invalid-prefix-hit-factor"};
    }
    if (!valid_unit_positive(s.thermal_factor)) {
        return Outcome{SimCode::InvalidConfig, "NODATA:invalid-thermal-factor"};
    }
    if (s.starvation_threshold_ns == 0u) {
        return Outcome{SimCode::InvalidConfig, "NODATA:invalid-starvation-threshold"};
    }
    if (s.step_ns_floor == 0u) {
        return Outcome{SimCode::InvalidConfig, "NODATA:invalid-step-floor"};
    }
    if (s.max_queue == 0u) {
        return Outcome{SimCode::InvalidConfig, "NODATA:invalid-max-queue"};
    }
    if (c.policy != QueuePolicy::Fcfs && c.policy != QueuePolicy::StaticPriority &&
        c.policy != QueuePolicy::RoundRobin) {
        return Outcome{SimCode::InvalidConfig, "NODATA:invalid-queue-policy"};
    }
    if (c.batching != BatchingMode::Static && c.batching != BatchingMode::Continuous) {
        return Outcome{SimCode::InvalidConfig, "NODATA:invalid-batching-mode"};
    }
    return Outcome{};
}

Outcome validate_requests(const std::vector<Request> & requests) {
    std::set<uint64_t> ids;
    for (const Request & r : requests) {
        if (!ids.insert(r.id).second) {
            return Outcome{SimCode::DuplicateRequest, sim_code_reason(SimCode::DuplicateRequest)};
        }
        if (r.prompt_tokens == 0u && r.output_tokens == 0u) {
            return Outcome{SimCode::InvalidArgument, "NODATA:invalid-request:empty"};
        }
        if (r.cached_prefix_tokens > r.prompt_tokens) {
            return Outcome{SimCode::InvalidArgument, "NODATA:invalid-request:prefix-exceeds-prompt"};
        }
        if (r.cancel_at_ns != 0u && r.cancel_at_ns < r.arrival_ns) {
            return Outcome{SimCode::InvalidArgument, "NODATA:invalid-request:cancel-before-arrival"};
        }
    }
    return Outcome{};
}

bool compute_reserve(const Request & r, uint64_t kv_bytes_per_token, uint64_t & out) noexcept {
    const uint64_t sum = static_cast<uint64_t>(r.prompt_tokens) +
                         static_cast<uint64_t>(r.output_tokens);
    if (sum > std::numeric_limits<uint32_t>::max()) return false;
    if (kv_bytes_per_token != 0u && sum > std::numeric_limits<uint64_t>::max() / kv_bytes_per_token) {
        return false;
    }
    out = sum * kv_bytes_per_token;
    return true;
}

uint64_t sat_add(uint64_t a, uint64_t b) noexcept {
    if (a > std::numeric_limits<uint64_t>::max() - b) return std::numeric_limits<uint64_t>::max();
    return a + b;
}

uint64_t seconds_to_ns(double seconds, uint64_t floor_ns) noexcept {
    if (!std::isfinite(seconds)) {
        return seconds > 0.0 ? std::numeric_limits<uint64_t>::max() : floor_ns;
    }
    if (seconds <= 0.0) return floor_ns;
    const double ns = std::ceil(seconds * 1e9);
    if (!std::isfinite(ns) || ns >= 1.8446744073709552e19) {
        return std::numeric_limits<uint64_t>::max();
    }
    const uint64_t out = static_cast<uint64_t>(ns);
    return out < floor_ns ? floor_ns : out;
}

#if defined(__GNUC__)
__attribute__((format(printf, 1, 2)))
#endif
std::string fmt(const char * format, ...) {
    char buf[768];
    va_list args;
    va_start(args, format);
    const int written = std::vsnprintf(buf, sizeof(buf), format, args);
    va_end(args);
    if (written <= 0) return std::string();
    const size_t len = std::min<size_t>(static_cast<size_t>(written), sizeof(buf) - 1);
    return std::string(buf, len);
}

size_t rank_index(size_t n, double p) noexcept {
    const double rank = std::ceil(p * static_cast<double>(n));
    const size_t idx = rank < 1.0 ? 0u : static_cast<size_t>(rank) - 1u;
    return idx < n ? idx : n - 1u;
}

void fill_percentiles(Percentiles & out, std::vector<double> values) {
    out = Percentiles{};
    if (values.empty()) return;
    std::sort(values.begin(), values.end());
    out.available = true;
    out.samples = values.size();
    double sum = 0.0;
    for (double v : values) sum += v;
    out.mean_ns = sum / static_cast<double>(values.size());
    out.p50_ns = values[rank_index(values.size(), 0.50)];
    out.p95_ns = values[rank_index(values.size(), 0.95)];
    out.p99_ns = values[rank_index(values.size(), 0.99)];
    out.max_ns = values.back();
}

// -----------------------------------------------------------------------------
// Discrete-event engine
// -----------------------------------------------------------------------------

struct Event {
    uint64_t time_ns = 0;
    uint8_t  rank = 0;
    uint64_t seq = 0;
    uint64_t id = 0;
};

struct EventLater {
    bool operator()(const Event & a, const Event & b) const noexcept {
        if (a.time_ns != b.time_ns) return a.time_ns > b.time_ns;
        if (a.rank != b.rank) return a.rank > b.rank;
        if (a.seq != b.seq) return a.seq > b.seq;
        return a.id > b.id;
    }
};

enum class Life : int32_t { Waiting = 0, Running = 1, Done = 2 };

struct ReqState {
    Request     spec;
    size_t      index = 0;
    uint64_t    reserve_bytes = 0;
    Life        life = Life::Waiting;
    SimCode     code = SimCode::Ok;
    std::string reason = "OK";
    uint64_t    admitted_ns = 0;
    uint64_t    admitted_seq = 0;
    uint64_t    first_token_ns = 0;
    uint64_t    completion_ns = 0;
    bool        has_first = false;
    uint64_t    prompt_remaining = 0;
    uint64_t    cached_remaining = 0;
    uint64_t    output_remaining = 0;
    uint64_t    output_generated = 0;
    uint64_t    prefix_hit = 0;
    double      prefill_work = 0.0;
};

struct PlanItem {
    size_t   index = 0;
    uint64_t prompt_tokens = 0;
    uint64_t cached_tokens = 0;
    double   work = 0.0;
    bool     decode = false;
};

struct StepPlan {
    std::vector<PlanItem> items;
    uint64_t duration_ns = 0;
};

struct PriorityAcc {
    uint64_t count = 0;
    uint64_t starved = 0;
    uint64_t max_wait = 0;
    uint64_t sum_wait = 0;
};

class Runner {
public:
    Runner(const SimConfig & cfg, const std::map<uint64_t, uint32_t> & seed_prefix)
        : cfg_(cfg), prefix_cache_(seed_prefix) {}

    SimResult run(const std::vector<Request> & requests);

private:
    SimResult fail(SimCode code, const std::string & reason) const;
    SimResult finalize();
    std::string build_receipt(const SimResult & out) const;

    void handle_arrival(size_t idx);
    void handle_cancel(size_t idx);
    void handle_step_start();
    void handle_step_end();

    void admit_ready();
    void admit(size_t idx);
    void complete(size_t idx, uint64_t at);
    void schedule_step_start();

    size_t running_capacity() const;
    bool has_work() const;
    size_t find_req(uint64_t id) const;

    std::vector<size_t> ordered_waiting() const;
    std::vector<size_t> ordered_running() const;

    StepPlan build_plan() const;
    PlanItem make_prefill(const ReqState & r, uint64_t take) const;
    PlanItem make_decode(const ReqState & r) const;
    void apply_plan(uint64_t end_ns);

    RequestRecord make_record(const ReqState & r) const;

    const SimConfig & cfg_;
    std::map<uint64_t, uint32_t> prefix_cache_;

    std::vector<ReqState> reqs_;
    std::map<uint64_t, size_t> by_id_;
    std::vector<size_t> waiting_;
    std::vector<size_t> running_;

    std::priority_queue<Event, std::vector<Event>, EventLater> events_;
    uint64_t seq_ = 0;
    uint64_t now_ = 0;
    uint64_t admitted_seq_ = 0;
    uint64_t kv_used_ = 0;
    uint64_t kv_peak_ = 0;
    uint32_t peak_running_ = 0;
    uint64_t busy_ns_ = 0;
    uint64_t steps_ = 0;
    bool step_pending_ = false;
    bool step_limit_hit_ = false;
    StepPlan plan_;
    SimInvariants invariants_;
};

size_t Runner::running_capacity() const {
    return std::min<size_t>(static_cast<size_t>(cfg_.model.slots),
                           static_cast<size_t>(cfg_.model.max_batch_requests));
}

bool Runner::has_work() const {
    return !waiting_.empty() || !running_.empty();
}

size_t Runner::find_req(uint64_t id) const {
    const auto it = by_id_.find(id);
    return it == by_id_.end() ? 0u : it->second;
}

std::vector<size_t> Runner::ordered_waiting() const {
    std::vector<size_t> order = waiting_;
    if (cfg_.policy == QueuePolicy::StaticPriority) {
        std::stable_sort(order.begin(), order.end(), [this](size_t a, size_t b) {
            const Request & ra = reqs_[a].spec;
            const Request & rb = reqs_[b].spec;
            if (ra.priority != rb.priority) return ra.priority > rb.priority;
            if (ra.arrival_ns != rb.arrival_ns) return ra.arrival_ns < rb.arrival_ns;
            return ra.id < rb.id;
        });
    } else {
        std::stable_sort(order.begin(), order.end(), [this](size_t a, size_t b) {
            const Request & ra = reqs_[a].spec;
            const Request & rb = reqs_[b].spec;
            if (ra.arrival_ns != rb.arrival_ns) return ra.arrival_ns < rb.arrival_ns;
            return ra.id < rb.id;
        });
    }
    return order;
}

std::vector<size_t> Runner::ordered_running() const {
    std::vector<size_t> order = running_;
    if (cfg_.policy == QueuePolicy::StaticPriority) {
        std::stable_sort(order.begin(), order.end(), [this](size_t a, size_t b) {
            const ReqState & ra = reqs_[a];
            const ReqState & rb = reqs_[b];
            if (ra.spec.priority != rb.spec.priority) return ra.spec.priority > rb.spec.priority;
            return ra.admitted_seq < rb.admitted_seq;
        });
    } else {
        std::stable_sort(order.begin(), order.end(), [this](size_t a, size_t b) {
            return reqs_[a].admitted_seq < reqs_[b].admitted_seq;
        });
    }
    return order;
}

void Runner::schedule_step_start() {
    if (step_pending_ || !has_work()) return;
    events_.push(Event{now_, kRankStepStart, seq_++, 0});
    step_pending_ = true;
}

void Runner::admit_ready() {
    if (cfg_.batching == BatchingMode::Static && !running_.empty()) return;
    const size_t cap = running_capacity();
    if (running_.size() >= cap) return;

    const std::vector<size_t> order = ordered_waiting();
    std::vector<size_t> keep;
    keep.reserve(order.size());
    for (size_t idx : order) {
        if (running_.size() >= cap) {
            keep.push_back(idx);
            continue;
        }
        const ReqState & r = reqs_[idx];
        if (r.reserve_bytes <= cfg_.model.vram_kv_bytes - kv_used_) {
            admit(idx);
        } else {
            keep.push_back(idx);
        }
    }
    waiting_.swap(keep);
}

void Runner::admit(size_t idx) {
    ReqState & r = reqs_[idx];
    r.life = Life::Running;
    r.admitted_ns = now_;
    r.admitted_seq = admitted_seq_++;

    uint64_t hit = r.spec.cached_prefix_tokens;
    if (r.spec.prefix_key != 0u) {
        const auto it = prefix_cache_.find(r.spec.prefix_key);
        if (it != prefix_cache_.end() && it->second > hit) hit = it->second;
    }
    if (hit > r.spec.prompt_tokens) hit = r.spec.prompt_tokens;
    r.prefix_hit = hit;
    r.cached_remaining = hit;

    kv_used_ += r.reserve_bytes;
    if (kv_used_ > kv_peak_) kv_peak_ = kv_used_;
    if (kv_used_ > cfg_.model.vram_kv_bytes) invariants_.kv_within_capacity = false;

    running_.push_back(idx);
    if (running_.size() > peak_running_) {
        peak_running_ = static_cast<uint32_t>(running_.size());
    }
    if (running_.size() > cfg_.model.slots) invariants_.no_slot_over_admission = false;
}

void Runner::complete(size_t idx, uint64_t at) {
    ReqState & r = reqs_[idx];
    if (r.life != Life::Running) return;
    r.life = Life::Done;
    r.code = SimCode::Ok;
    r.reason = "OK";
    r.completion_ns = at;
    kv_used_ -= r.reserve_bytes;

    const auto it = std::find(running_.begin(), running_.end(), idx);
    if (it != running_.end()) running_.erase(it);

    if (r.spec.prefix_key != 0u) {
        uint32_t & slot = prefix_cache_[r.spec.prefix_key];
        if (slot < r.spec.prompt_tokens) slot = r.spec.prompt_tokens;
    }
}

void Runner::handle_arrival(size_t idx) {
    ReqState & r = reqs_[idx];
    if (r.life != Life::Waiting) return;

    if (cfg_.service.quiet_hours && now_ < cfg_.service.quiet_hours_until_ns &&
        !cfg_.service.quiet_hours_override) {
        r.life = Life::Done;
        r.code = SimCode::QuietHours;
        r.reason = sim_code_reason(SimCode::QuietHours);
        r.completion_ns = now_;
        return;
    }
    if (cfg_.service.thermal_deny) {
        r.life = Life::Done;
        r.code = SimCode::ThermalUnavailable;
        r.reason = sim_code_reason(SimCode::ThermalUnavailable);
        r.completion_ns = now_;
        return;
    }
    if (waiting_.size() >= static_cast<size_t>(cfg_.service.max_queue)) {
        r.life = Life::Done;
        r.code = SimCode::QueueFull;
        r.reason = sim_code_reason(SimCode::QueueFull);
        r.completion_ns = now_;
        return;
    }

    waiting_.push_back(idx);
    // Admission happens at the next step start, never here: all arrivals with
    // the same timestamp must be visible to the queue policy before it picks.
    schedule_step_start();
}

void Runner::handle_cancel(size_t idx) {
    ReqState & r = reqs_[idx];
    if (r.life == Life::Done) return;
    if (r.life == Life::Waiting) {
        const auto it = std::find(waiting_.begin(), waiting_.end(), idx);
        if (it != waiting_.end()) waiting_.erase(it);
    } else {
        kv_used_ -= r.reserve_bytes;
        const auto it = std::find(running_.begin(), running_.end(), idx);
        if (it != running_.end()) running_.erase(it);
    }
    r.life = Life::Done;
    r.code = SimCode::Cancelled;
    r.reason = sim_code_reason(SimCode::Cancelled);
    r.completion_ns = now_;
    schedule_step_start();
}

PlanItem Runner::make_prefill(const ReqState & r, uint64_t take) const {
    PlanItem item;
    item.index = r.index;
    item.prompt_tokens = take;
    item.cached_tokens = std::min<uint64_t>(take, r.cached_remaining);
    item.work = static_cast<double>(item.cached_tokens) * cfg_.model.prefix_hit_prefill_factor +
                static_cast<double>(take - item.cached_tokens);
    item.decode = false;
    return item;
}

PlanItem Runner::make_decode(const ReqState & r) const {
    PlanItem item;
    item.index = r.index;
    item.decode = true;
    return item;
}

StepPlan Runner::build_plan() const {
    StepPlan plan;
    const std::vector<size_t> order = ordered_running();
    uint64_t budget = static_cast<uint64_t>(cfg_.model.max_batch_tokens);

    if (!cfg_.model.chunked_prefill) {
        bool prefill_taken = false;
        for (size_t idx : order) {
            const ReqState & r = reqs_[idx];
            if (r.prompt_remaining > 0u && !prefill_taken) {
                plan.items.push_back(make_prefill(r, r.prompt_remaining));
                prefill_taken = true;
            }
        }
        for (size_t idx : order) {
            const ReqState & r = reqs_[idx];
            if (r.prompt_remaining == 0u && r.output_remaining > 0u) {
                plan.items.push_back(make_decode(r));
            }
        }
    } else if (cfg_.policy == QueuePolicy::RoundRobin) {
        for (size_t idx : order) {
            const ReqState & r = reqs_[idx];
            if (r.prompt_remaining == 0u && r.output_remaining > 0u) {
                plan.items.push_back(make_decode(r));
            }
        }
        std::vector<size_t> prefillers;
        for (size_t idx : order) {
            if (reqs_[idx].prompt_remaining > 0u) prefillers.push_back(idx);
        }
        std::vector<uint64_t> take(prefillers.size(), 0u);
        while (budget > 0u) {
            size_t active = 0;
            for (size_t i = 0; i < prefillers.size(); ++i) {
                const ReqState & r = reqs_[prefillers[i]];
                const uint64_t cap = std::min<uint64_t>(r.prompt_remaining, cfg_.model.max_prefill_chunk);
                if (take[i] < cap) ++active;
            }
            if (active == 0) break;
            uint64_t share = budget / active;
            if (share == 0) share = 1;
            bool progressed = false;
            for (size_t i = 0; i < prefillers.size() && budget > 0u; ++i) {
                const ReqState & r = reqs_[prefillers[i]];
                const uint64_t cap = std::min<uint64_t>(r.prompt_remaining, cfg_.model.max_prefill_chunk);
                if (take[i] >= cap) continue;
                const uint64_t add = std::min<uint64_t>(std::min<uint64_t>(share, cap - take[i]), budget);
                if (add == 0) continue;
                take[i] += add;
                budget -= add;
                progressed = true;
            }
            if (!progressed) break;
        }
        for (size_t i = 0; i < prefillers.size(); ++i) {
            if (take[i] > 0u) plan.items.push_back(make_prefill(reqs_[prefillers[i]], take[i]));
        }
    } else {
        for (size_t idx : order) {
            const ReqState & r = reqs_[idx];
            if (r.prompt_remaining > 0u) {
                const uint64_t take = std::min<uint64_t>(
                        std::min<uint64_t>(r.prompt_remaining, cfg_.model.max_prefill_chunk), budget);
                if (take > 0u) {
                    plan.items.push_back(make_prefill(r, take));
                    budget -= take;
                }
            }
        }
        for (size_t idx : order) {
            const ReqState & r = reqs_[idx];
            if (r.prompt_remaining == 0u && r.output_remaining > 0u) {
                plan.items.push_back(make_decode(r));
            }
        }
    }

    if (plan.items.empty()) return plan;

    double prefill_work = 0.0;
    uint64_t decodes = 0;
    for (const PlanItem & item : plan.items) {
        if (item.decode) ++decodes;
        else prefill_work += item.work;
    }
    const double thermal = cfg_.service.thermal_factor;
    const double seconds =
            prefill_work / (cfg_.model.prefill_tokens_per_sec * thermal) +
            static_cast<double>(decodes) / (cfg_.model.decode_tokens_per_sec * thermal);
    plan.duration_ns = seconds_to_ns(seconds, cfg_.service.step_ns_floor);
    return plan;
}

void Runner::handle_step_start() {
    admit_ready();
    if (running_.empty()) {
        step_pending_ = false;
        return;
    }
    plan_ = build_plan();
    if (plan_.items.empty()) {
        step_pending_ = false;
        return;
    }
    const uint64_t end = sat_add(now_, plan_.duration_ns);
    if (end < now_) invariants_.monotonic_time = false;
    events_.push(Event{end, kRankStepEnd, seq_++, 0});
}

void Runner::apply_plan(uint64_t end_ns) {
    std::vector<size_t> finished;
    for (const PlanItem & item : plan_.items) {
        ReqState & r = reqs_[item.index];
        if (r.life != Life::Running) continue; // cancelled mid-flight
        if (item.decode) {
            if (r.output_remaining == 0u) continue;
            --r.output_remaining;
            ++r.output_generated;
            if (r.output_remaining == 0u) finished.push_back(item.index);
        } else {
            r.cached_remaining -= item.cached_tokens;
            r.prompt_remaining -= item.prompt_tokens;
            r.prefill_work += item.work;
            if (r.prompt_remaining == 0u) {
                if (r.output_remaining > 0u) {
                    if (!r.has_first) {
                        r.has_first = true;
                        r.first_token_ns = end_ns;
                    }
                    --r.output_remaining;
                    ++r.output_generated;
                    if (r.output_remaining == 0u) finished.push_back(item.index);
                } else {
                    finished.push_back(item.index);
                }
            }
        }
    }
    busy_ns_ = sat_add(busy_ns_, plan_.duration_ns);
    ++steps_;
    for (size_t idx : finished) complete(idx, end_ns);
    plan_.items.clear();
}

void Runner::handle_step_end() {
    apply_plan(now_);
    step_pending_ = false;
    if (has_work()) schedule_step_start();
}

RequestRecord Runner::make_record(const ReqState & r) const {
    RequestRecord rec;
    rec.id = r.spec.id;
    rec.priority = r.spec.priority;
    rec.code = r.code;
    rec.reason = r.reason;
    rec.prompt_tokens = r.spec.prompt_tokens;
    rec.output_tokens = r.spec.output_tokens;
    rec.output_generated = static_cast<uint32_t>(r.output_generated);
    rec.arrival_ns = r.spec.arrival_ns;
    rec.admitted_ns = r.admitted_ns;
    rec.first_token_ns = r.has_first ? r.first_token_ns : 0u;
    rec.completion_ns = r.completion_ns;
    rec.prefix_hit_tokens = r.prefix_hit;
    rec.prefill_work_tokens = static_cast<uint64_t>(std::llround(r.prefill_work));
    rec.kv_bytes = r.reserve_bytes;

    if (r.admitted_ns != 0u && r.admitted_ns >= r.spec.arrival_ns) {
        rec.wait_ns = r.admitted_ns - r.spec.arrival_ns;
    }
    if (r.has_first && r.first_token_ns >= r.spec.arrival_ns) {
        rec.has_ttft = true;
        rec.ttft_ns = r.first_token_ns - r.spec.arrival_ns;
    }
    if ((r.code == SimCode::Ok || r.code == SimCode::Cancelled) &&
        r.completion_ns >= r.spec.arrival_ns) {
        rec.latency_ns = r.completion_ns - r.spec.arrival_ns;
    }
    if (r.code == SimCode::Ok && r.has_first && r.output_generated >= 2u &&
        r.completion_ns >= r.first_token_ns) {
        rec.has_tpot = true;
        rec.tpot_ns = static_cast<double>(r.completion_ns - r.first_token_ns) /
                      static_cast<double>(r.output_generated - 1u);
    }
    return rec;
}

SimResult Runner::fail(SimCode code, const std::string & reason) const {
    SimResult out;
    out.outcome.code = code;
    out.outcome.reason = reason;
    out.metrics.slots = cfg_.model.slots;
    out.metrics.kv_capacity_bytes = cfg_.model.vram_kv_bytes;
    out.receipt_text = fmt("cyber-llama-load-sim/v%u\noutcome code=%d reason=%s\n",
                           kLoadSimReceiptVersion, static_cast<int>(code), reason.c_str());
    out.receipt_sha256 = receipt_sha256(out.receipt_text);
    return out;
}

SimResult Runner::run(const std::vector<Request> & requests) {
    const Outcome cfg_status = validate_config(cfg_);
    if (!cfg_status.ok()) return fail(cfg_status.code, cfg_status.reason);

    const Outcome req_status = validate_requests(requests);
    if (!req_status.ok()) return fail(req_status.code, req_status.reason);

    reqs_.clear();
    reqs_.resize(requests.size());
    for (size_t i = 0; i < requests.size(); ++i) {
        ReqState & r = reqs_[i];
        r.spec = requests[i];
        r.index = i;
        by_id_[r.spec.id] = i;

        uint64_t reserve = 0;
        if (!compute_reserve(r.spec, cfg_.model.kv_bytes_per_token, reserve)) {
            r.life = Life::Done;
            r.code = SimCode::Overflow;
            r.reason = sim_code_reason(SimCode::Overflow);
            r.completion_ns = r.spec.arrival_ns;
        } else if (reserve > cfg_.model.vram_kv_bytes) {
            r.life = Life::Done;
            r.code = SimCode::VramExceeded;
            r.reason = sim_code_reason(SimCode::VramExceeded);
            r.completion_ns = r.spec.arrival_ns;
        } else {
            r.reserve_bytes = reserve;
            r.prompt_remaining = r.spec.prompt_tokens;
            r.output_remaining = r.spec.output_tokens;
            r.life = Life::Waiting;
        }
    }

    std::vector<size_t> seeds;
    seeds.reserve(reqs_.size());
    for (size_t i = 0; i < reqs_.size(); ++i) {
        if (reqs_[i].life == Life::Waiting) seeds.push_back(i);
    }
    std::sort(seeds.begin(), seeds.end(), [this](size_t a, size_t b) {
        const Request & ra = reqs_[a].spec;
        const Request & rb = reqs_[b].spec;
        if (ra.arrival_ns != rb.arrival_ns) return ra.arrival_ns < rb.arrival_ns;
        return ra.id < rb.id;
    });
    for (size_t idx : seeds) {
        events_.push(Event{reqs_[idx].spec.arrival_ns, kRankArrival, seq_++, reqs_[idx].spec.id});
    }
    for (size_t idx : seeds) {
        if (reqs_[idx].spec.cancel_at_ns != 0u) {
            events_.push(Event{reqs_[idx].spec.cancel_at_ns, kRankCancel, seq_++, reqs_[idx].spec.id});
        }
    }

    while (!events_.empty()) {
        const Event e = events_.top();
        events_.pop();
        if (e.time_ns < now_) invariants_.monotonic_time = false;
        now_ = e.time_ns;
        switch (e.rank) {
            case kRankArrival:   handle_arrival(find_req(e.id)); break;
            case kRankStepEnd:   handle_step_end(); break;
            case kRankCancel:    handle_cancel(find_req(e.id)); break;
            case kRankStepStart: handle_step_start(); break;
            default:             invariants_.monotonic_time = false; break;
        }
        if (steps_ >= kMaxSteps) {
            step_limit_hit_ = true;
            break;
        }
    }

    return finalize();
}

SimResult Runner::finalize() {
    for (ReqState & r : reqs_) {
        if (r.life != Life::Done) {
            r.life = Life::Done;
            r.code = step_limit_hit_ ? SimCode::StepLimit : SimCode::InvalidArgument;
            r.reason = sim_code_reason(r.code);
            r.completion_ns = now_;
            if (!step_limit_hit_) invariants_.requests_accounted = false;
        }
    }

    SimResult out;
    out.metrics.has_requests = !reqs_.empty();
    out.metrics.requests_total = reqs_.size();
    out.metrics.slots = cfg_.model.slots;
    out.metrics.kv_capacity_bytes = cfg_.model.vram_kv_bytes;
    out.metrics.peak_running = peak_running_;
    out.metrics.kv_reserved_peak_bytes = kv_peak_;
    out.metrics.steps = steps_;
    out.metrics.busy_ns = busy_ns_;

    std::vector<double> ttft;
    std::vector<double> tpot;
    std::vector<double> wait;
    std::vector<double> latency;
    std::map<int32_t, PriorityAcc> prio;
    uint64_t first_arrival = std::numeric_limits<uint64_t>::max();
    uint64_t last_done = 0;
    bool any_done = false;

    out.requests.reserve(reqs_.size());
    for (const ReqState & r : reqs_) {
        const RequestRecord rec = make_record(r);
        out.requests.push_back(rec);

        if (r.spec.arrival_ns < first_arrival) first_arrival = r.spec.arrival_ns;

        switch (rec.code) {
            case SimCode::Ok: {
                ++out.metrics.completed;
                out.metrics.prompt_tokens = sat_add(out.metrics.prompt_tokens, rec.prompt_tokens);
                out.metrics.output_tokens = sat_add(out.metrics.output_tokens, rec.output_generated);
                out.metrics.prefill_work_tokens =
                        sat_add(out.metrics.prefill_work_tokens, rec.prefill_work_tokens);
                out.metrics.prefix_hit_tokens =
                        sat_add(out.metrics.prefix_hit_tokens, rec.prefix_hit_tokens);
                if (rec.has_ttft) ttft.push_back(static_cast<double>(rec.ttft_ns));
                if (rec.has_tpot) tpot.push_back(rec.tpot_ns);
                wait.push_back(static_cast<double>(rec.wait_ns));
                latency.push_back(static_cast<double>(rec.latency_ns));
                PriorityAcc & acc = prio[rec.priority];
                ++acc.count;
                acc.sum_wait = sat_add(acc.sum_wait, rec.wait_ns);
                if (rec.wait_ns > acc.max_wait) acc.max_wait = rec.wait_ns;
                if (rec.wait_ns > cfg_.service.starvation_threshold_ns) ++acc.starved;
                break;
            }
            case SimCode::Cancelled:
                ++out.metrics.cancelled;
                break;
            case SimCode::QueueFull:
                ++out.metrics.rejected;
                ++out.metrics.rejected_queue_full;
                break;
            case SimCode::VramExceeded:
                ++out.metrics.rejected;
                ++out.metrics.rejected_vram;
                break;
            case SimCode::QuietHours:
                ++out.metrics.rejected;
                ++out.metrics.rejected_quiet_hours;
                break;
            case SimCode::ThermalUnavailable:
                ++out.metrics.rejected;
                ++out.metrics.rejected_thermal;
                break;
            case SimCode::Overflow:
                ++out.metrics.rejected;
                ++out.metrics.rejected_overflow;
                break;
            default:
                ++out.metrics.rejected;
                break;
        }

        if ((rec.code == SimCode::Ok || rec.code == SimCode::Cancelled) &&
            rec.completion_ns >= rec.arrival_ns) {
            if (rec.completion_ns > last_done) last_done = rec.completion_ns;
            any_done = true;
        }
    }

    if (any_done && first_arrival != std::numeric_limits<uint64_t>::max() &&
        last_done >= first_arrival) {
        out.metrics.makespan_ns = last_done - first_arrival;
    }

    fill_percentiles(out.metrics.ttft_ns, ttft);
    fill_percentiles(out.metrics.tpot_ns, tpot);
    fill_percentiles(out.metrics.wait_ns, wait);
    fill_percentiles(out.metrics.latency_ns, latency);

    for (const auto & entry : prio) {
        PriorityStats ps;
        ps.priority = entry.first;
        ps.requests = entry.second.count;
        ps.starved = entry.second.starved;
        ps.max_wait_ns = entry.second.max_wait;
        ps.mean_wait_ns = entry.second.count == 0u
                ? 0.0
                : static_cast<double>(entry.second.sum_wait) / static_cast<double>(entry.second.count);
        out.metrics.starvation_events = sat_add(out.metrics.starvation_events, ps.starved);
        out.metrics.per_priority.push_back(ps);
    }

    if (out.metrics.completed > 0u && out.metrics.makespan_ns > 0u) {
        const double seconds = static_cast<double>(out.metrics.makespan_ns) /
                               static_cast<double>(kNsPerSecond);
        out.metrics.throughput_available = true;
        out.metrics.output_tokens_per_sec = static_cast<double>(out.metrics.output_tokens) / seconds;
        out.metrics.requests_per_sec = static_cast<double>(out.metrics.completed) / seconds;
        out.metrics.utilization = static_cast<double>(out.metrics.busy_ns) /
                                  static_cast<double>(out.metrics.makespan_ns);
    }

    out.invariants = invariants_;
    if (!out.invariants.ok()) {
        out.outcome = Outcome{SimCode::InvalidArgument, "RED:invariant-violation"};
    } else if (step_limit_hit_) {
        out.outcome = Outcome{SimCode::StepLimit, sim_code_reason(SimCode::StepLimit)};
    }
    out.receipt_text = build_receipt(out);
    out.receipt_sha256 = receipt_sha256(out.receipt_text);
    return out;
}

std::string Runner::build_receipt(const SimResult & out) const {
    std::string r;
    r += fmt("cyber-llama-load-sim/v%u\n", kLoadSimReceiptVersion);
    r += fmt("config policy=%s batching=%s chunked=%d slots=%u max_batch_requests=%u "
             "max_batch_tokens=%u max_prefill_chunk=%u\n",
             queue_policy_name(cfg_.policy), batching_mode_name(cfg_.batching),
             cfg_.model.chunked_prefill ? 1 : 0, cfg_.model.slots,
             cfg_.model.max_batch_requests, cfg_.model.max_batch_tokens,
             cfg_.model.max_prefill_chunk);
    r += fmt("rates prefill_tps=%.6f decode_tps=%.6f thermal=%.6f prefix_hit_factor=%.6f\n",
             cfg_.model.prefill_tokens_per_sec, cfg_.model.decode_tokens_per_sec,
             cfg_.service.thermal_factor, cfg_.model.prefix_hit_prefill_factor);
    r += fmt("memory kv_bytes_per_token=%" PRIu64 " vram_kv_bytes=%" PRIu64 "\n",
             cfg_.model.kv_bytes_per_token, cfg_.model.vram_kv_bytes);
    r += fmt("service quiet_hours=%d quiet_override=%d quiet_until_ns=%" PRIu64
             " thermal_deny=%d max_queue=%u starvation_threshold_ns=%" PRIu64
             " step_ns_floor=%" PRIu64 "\n",
             cfg_.service.quiet_hours ? 1 : 0, cfg_.service.quiet_hours_override ? 1 : 0,
             cfg_.service.quiet_hours_until_ns, cfg_.service.thermal_deny ? 1 : 0,
             cfg_.service.max_queue, cfg_.service.starvation_threshold_ns,
             cfg_.service.step_ns_floor);
    r += fmt("requests n=%zu\n", out.requests.size());

    for (const RequestRecord & rec : out.requests) {
        r += fmt("req id=%" PRIu64 " prio=%d code=%s reason=%s prompt=%u output=%u generated=%u "
                 "arrival=%" PRIu64 " admitted=%" PRIu64 " first=%" PRIu64 " done=%" PRIu64
                 " wait=%" PRIu64 " ttft=%" PRIu64 " latency=%" PRIu64 " prefill_work=%" PRIu64
                 " prefix_hit=%" PRIu64 " kv=%" PRIu64,
                 rec.id, rec.priority, sim_code_reason(rec.code), rec.reason.c_str(),
                 rec.prompt_tokens, rec.output_tokens, rec.output_generated, rec.arrival_ns,
                 rec.admitted_ns, rec.first_token_ns, rec.completion_ns, rec.wait_ns,
                 rec.ttft_ns, rec.latency_ns, rec.prefill_work_tokens, rec.prefix_hit_tokens,
                 rec.kv_bytes);
        if (rec.has_tpot) r += fmt(" tpot=%.6f\n", rec.tpot_ns);
        else r += " tpot=NODATA\n";
    }

    const SimMetrics & m = out.metrics;
    r += fmt("summary total=%" PRIu64 " completed=%" PRIu64 " cancelled=%" PRIu64
             " rejected=%" PRIu64 " queue_full=%" PRIu64 " vram=%" PRIu64 " quiet=%" PRIu64
             " thermal=%" PRIu64 " overflow=%" PRIu64 "\n",
             m.requests_total, m.completed, m.cancelled, m.rejected, m.rejected_queue_full,
             m.rejected_vram, m.rejected_quiet_hours, m.rejected_thermal, m.rejected_overflow);
    r += fmt("work prompt_tokens=%" PRIu64 " output_tokens=%" PRIu64 " prefill_work=%" PRIu64
             " prefix_hit=%" PRIu64 " steps=%" PRIu64 " makespan_ns=%" PRIu64
             " busy_ns=%" PRIu64 "\n",
             m.prompt_tokens, m.output_tokens, m.prefill_work_tokens, m.prefix_hit_tokens,
             m.steps, m.makespan_ns, m.busy_ns);
    r += fmt("capacity slots=%u peak_running=%u kv_peak=%" PRIu64 " kv_capacity=%" PRIu64
             " starvation_events=%" PRIu64 "\n",
             m.slots, m.peak_running, m.kv_reserved_peak_bytes, m.kv_capacity_bytes,
             m.starvation_events);

    const auto metric_line = [&r](const char * name, const Percentiles & p) {
        if (!p.available) {
            r += fmt("metric %s samples=0 NODATA:empty\n", name);
            return;
        }
        r += fmt("metric %s samples=%" PRIu64 " mean=%.6f p50=%.6f p95=%.6f p99=%.6f max=%.6f\n",
                 name, p.samples, p.mean_ns, p.p50_ns, p.p95_ns, p.p99_ns, p.max_ns);
    };
    metric_line("ttft_ns", m.ttft_ns);
    metric_line("tpot_ns", m.tpot_ns);
    metric_line("wait_ns", m.wait_ns);
    metric_line("latency_ns", m.latency_ns);

    if (m.throughput_available) {
        r += fmt("throughput output_tokens_per_sec=%.6f requests_per_sec=%.6f utilization=%.6f\n",
                 m.output_tokens_per_sec, m.requests_per_sec, m.utilization);
    } else {
        r += "throughput NODATA:empty\n";
    }

    for (const PriorityStats & ps : m.per_priority) {
        r += fmt("priority prio=%d requests=%" PRIu64 " starved=%" PRIu64 " max_wait=%" PRIu64
                 " mean_wait=%.6f\n",
                 ps.priority, ps.requests, ps.starved, ps.max_wait_ns, ps.mean_wait_ns);
    }

    r += fmt("invariants bounded_queue=%d no_slot_over_admission=%d kv_within_capacity=%d "
             "monotonic_time=%d requests_accounted=%d\n",
             out.invariants.bounded_queue ? 1 : 0,
             out.invariants.no_slot_over_admission ? 1 : 0,
             out.invariants.kv_within_capacity ? 1 : 0,
             out.invariants.monotonic_time ? 1 : 0,
             out.invariants.requests_accounted ? 1 : 0);
    r += fmt("outcome code=%d reason=%s\n", static_cast<int>(out.outcome.code),
             out.outcome.reason.c_str());
    return r;
}

} // namespace

// -----------------------------------------------------------------------------
// Simulator
// -----------------------------------------------------------------------------

struct Simulator::Impl {
    SimConfig cfg;
    Outcome status;
    std::map<uint64_t, uint32_t> prefix_cache;
};

Simulator::Simulator(SimConfig config) : impl_(new Impl()) {
    impl_->cfg = config;
    impl_->status = validate_config(config);
}

Simulator::~Simulator() = default;
Simulator::Simulator(Simulator && other) noexcept = default;
Simulator & Simulator::operator=(Simulator && other) noexcept = default;

const SimConfig & Simulator::config() const noexcept {
    return impl_->cfg;
}

Outcome Simulator::config_status() const {
    return impl_->status;
}

Outcome Simulator::prime_prefix(uint64_t key, uint32_t tokens) {
    if (tokens == 0u) {
        return Outcome{SimCode::InvalidArgument, "NODATA:invalid-argument:prefix-tokens"};
    }
    uint32_t & slot = impl_->prefix_cache[key];
    if (slot < tokens) slot = tokens;
    return Outcome{};
}

SimResult Simulator::run(const std::vector<Request> & requests) {
    Runner runner(impl_->cfg, impl_->prefix_cache);
    return runner.run(requests);
}

void Simulator::reset() {
    impl_->prefix_cache.clear();
}

} // namespace load_simulator
} // namespace cyber_llama
