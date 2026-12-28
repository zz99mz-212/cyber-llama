// SPDX-License-Identifier: MIT
// Provenance-Declaration: cyber-llama fork addition (commit 128a487c7, module pipeline_parallel; rights MIT-llama-fork; base LICENSE MIT, NOTICE.cyber.md).
// Origin: original-invention.
// Clean-room: authored for cyber-llama from published algorithms, standard mathematics, public specifications and concept-level design notes; no third-party or sibling-repository code copied (NOTICE.cyber.md section 2).
// Provenance note: author declaration observed on disk; not an independent legal attestation.
// Clean-room deterministic pipeline-parallel execution / prefetch planner
// prototype. Classical CPU scalar arithmetic only; no quantum algorithm or
// speedup claim. All durations are estimates from caller-supplied hints.
// See include/cyber_llama/pipeline_parallel.hpp for the contract.

#include "cyber_llama/pipeline_parallel.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <limits>
#include <queue>
#include <tuple>
#include <utility>

namespace cyber_llama {
namespace pipeline_parallel {

namespace {

constexpr uint64_t kUnset = std::numeric_limits<uint64_t>::max();
constexpr uint64_t kPendingSlot = std::numeric_limits<uint64_t>::max();

bool finite_d(double v) noexcept { return std::isfinite(v); }

uint64_t sat_add(uint64_t a, uint64_t b) noexcept {
    if (a > std::numeric_limits<uint64_t>::max() - b) {
        return std::numeric_limits<uint64_t>::max();
    }
    return a + b;
}

uint64_t sat_mul(uint64_t a, uint64_t b) noexcept {
    if (a == 0u || b == 0u) return 0u;
    if (a > std::numeric_limits<uint64_t>::max() / b) {
        return std::numeric_limits<uint64_t>::max();
    }
    return a * b;
}

uint64_t ceil_div(uint64_t a, uint64_t b) noexcept {
    return a / b + (a % b != 0u ? 1u : 0u);
}

// Deterministic double -> non-negative integer conversion (rounded).
uint64_t round_u64(double v) noexcept {
    if (!(v > 0.0)) return 0u; // also rejects NaN
    if (v >= 9.0e18) return std::numeric_limits<uint64_t>::max();
    return static_cast<uint64_t>(v + 0.5);
}

// ---------------------------------------------------------------------------
// JSON formatting (deterministic, locale-guarded decimal point)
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
void append_json_u64(std::string & out, uint64_t v) { out += std::to_string(v); }
void append_json_double(std::string & out, double v) { out += format_double(v); }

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

bool is_hex64(std::string_view s) noexcept {
    if (s.size() != 64u) return false;
    for (char c : s) {
        const bool digit = c >= '0' && c <= '9';
        const bool lower = c >= 'a' && c <= 'f';
        if (!digit && !lower) return false;
    }
    return true;
}

bool valid_mode(Mode mode) noexcept {
    return mode == Mode::OverlapPrefetch || mode == Mode::PipelineNoPrefetch ||
           mode == Mode::Serial;
}

} // namespace

// ---------------------------------------------------------------------------
// Labels / typed tokens
// ---------------------------------------------------------------------------

const char * execution_class() noexcept { return "classical-cpu-deterministic"; }

const char * scope_note() noexcept {
    return "Synthetic prototype: pipeline-parallel prefetch scheduler over "
           "caller-supplied device/stage/microbatch descriptors. Durations are "
           "estimates, not measurements. classical CPU scalar logic only; no "
           "quantum algorithm, quantum speedup or physical-spacetime claim.";
}

const char * status_name(Status status) noexcept {
    switch (status) {
    case Status::Ok: return "ok";
    case Status::RedCycle: return "red-cycle";
    case Status::RedCapacityExceeded: return "red-capacity-exceeded";
    case Status::RedInsufficientBuffers: return "red-insufficient-buffers";
    case Status::RedTimeout: return "red-timeout";
    case Status::RedDeadlock: return "red-deadlock";
    case Status::RedTamper: return "red-tamper";
    case Status::RedInvariant: return "red-invariant";
    case Status::NoDataEmptyDevices: return "nodata-empty-devices";
    case Status::NoDataEmptyStages: return "nodata-empty-stages";
    case Status::NoDataEmptyMicrobatches: return "nodata-empty-microbatches";
    case Status::NoDataInvalidConfig: return "nodata-invalid-config";
    case Status::NoDataMissingField: return "nodata-missing-field";
    case Status::NoDataOutOfRange: return "nodata-out-of-range";
    case Status::NoDataNonFinite: return "nodata-non-finite";
    case Status::NoDataLimitExceeded: return "nodata-limit-exceeded";
    case Status::NoDataDuplicateId: return "nodata-duplicate-id";
    case Status::NoDataCancelled: return "nodata-cancelled";
    }
    return "nodata-invalid-config";
}

const char * status_token(Status status) noexcept {
    switch (status) {
    case Status::Ok: return "OK";
    case Status::RedCycle: return "RED:cycle";
    case Status::RedCapacityExceeded: return "RED:capacity-exceeded";
    case Status::RedInsufficientBuffers: return "RED:insufficient-buffers";
    case Status::RedTimeout: return "RED:timeout";
    case Status::RedDeadlock: return "RED:deadlock";
    case Status::RedTamper: return "RED:tamper";
    case Status::RedInvariant: return "RED:invariant";
    case Status::NoDataEmptyDevices: return "NODATA:empty-devices";
    case Status::NoDataEmptyStages: return "NODATA:empty-stages";
    case Status::NoDataEmptyMicrobatches: return "NODATA:empty-microbatches";
    case Status::NoDataInvalidConfig: return "NODATA:invalid-config";
    case Status::NoDataMissingField: return "NODATA:missing-field";
    case Status::NoDataOutOfRange: return "NODATA:out-of-range";
    case Status::NoDataNonFinite: return "NODATA:non-finite";
    case Status::NoDataLimitExceeded: return "NODATA:limit-exceeded";
    case Status::NoDataDuplicateId: return "NODATA:duplicate-id";
    case Status::NoDataCancelled: return "NODATA:cancelled";
    }
    return "NODATA:invalid-config";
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

const char * mode_name(Mode mode) noexcept {
    switch (mode) {
    case Mode::OverlapPrefetch: return "overlap-prefetch";
    case Mode::PipelineNoPrefetch: return "pipeline-no-prefetch";
    case Mode::Serial: return "serial";
    }
    return "unknown";
}

const char * event_kind_name(EventKind kind) noexcept {
    switch (kind) {
    case EventKind::Transfer: return "transfer";
    case EventKind::Compute: return "compute";
    }
    return "unknown";
}

// ---------------------------------------------------------------------------
// Prepared input
// ---------------------------------------------------------------------------

namespace {

struct Prepared {
    const Input * in = nullptr;
    std::vector<std::vector<uint32_t>> preds;
    std::vector<std::vector<uint32_t>> succs;
    std::vector<uint32_t> topo;
    std::vector<uint64_t> compute_rate; // flops/us per device (>= 1)
    std::vector<uint64_t> bytes_per_us; // bytes/us per device (>= 1)
    std::vector<uint64_t> latency_us;   // per device
    std::vector<uint64_t> transfer_dur; // per stage, summed over preds
    std::vector<uint64_t> in_bytes_max; // per stage
    std::vector<uint64_t> in_bytes_sum; // per stage
};

Status prepare_input(const Input & in, Prepared & p) {
    p.in = &in;
    if (in.devices.empty()) return Status::NoDataEmptyDevices;
    if (in.stages.empty()) return Status::NoDataEmptyStages;
    if (in.microbatches.empty()) return Status::NoDataEmptyMicrobatches;
    if (!valid_mode(in.config.mode)) return Status::NoDataInvalidConfig;

    const uint32_t D = static_cast<uint32_t>(in.devices.size());
    const uint32_t S = static_cast<uint32_t>(in.stages.size());
    const uint32_t M = static_cast<uint32_t>(in.microbatches.size());
    if (D > kHardMaxDevices || S > kHardMaxStages || M > kHardMaxMicrobatches) {
        return Status::NoDataLimitExceeded;
    }
    if (static_cast<uint64_t>(S) * static_cast<uint64_t>(M) >
        kHardMaxStageMicrobatchPairs) {
        return Status::NoDataLimitExceeded;
    }

    for (uint32_t d = 0; d < D; ++d) {
        const DeviceSpec & dev = in.devices[d];
        if (dev.id.empty()) return Status::NoDataMissingField;
        if (dev.id.size() > kMaxNameBytes) return Status::NoDataOutOfRange;
        if (!finite_d(dev.compute_gflops) || !finite_d(dev.bandwidth_gbps) ||
            !finite_d(dev.transfer_latency_us)) {
            return Status::NoDataNonFinite;
        }
        if (!(dev.compute_gflops > 0.0) || !(dev.bandwidth_gbps > 0.0) ||
            dev.transfer_latency_us < 0.0) {
            return Status::NoDataOutOfRange;
        }
        for (uint32_t e = 0; e < d; ++e) {
            if (in.devices[e].id == dev.id) return Status::NoDataDuplicateId;
        }
    }

    for (uint32_t m = 0; m < M; ++m) {
        if (in.microbatches[m].id.size() > kMaxNameBytes) {
            return Status::NoDataOutOfRange;
        }
        if (in.microbatches[m].tokens == 0u) return Status::NoDataOutOfRange;
    }

    p.preds.assign(S, {});
    p.succs.assign(S, {});
    for (uint32_t s = 0; s < S; ++s) {
        const StageSpec & st = in.stages[s];
        if (st.name.size() > kMaxNameBytes) return Status::NoDataOutOfRange;
        if (st.device_index >= D) return Status::NoDataOutOfRange;
        if (st.buffer_slots == 0u || st.buffer_slots > kHardMaxBufferSlots) {
            return Status::NoDataOutOfRange;
        }
        p.preds[s] = st.depends_on;
        for (uint32_t pred : p.preds[s]) {
            if (pred >= S) return Status::NoDataOutOfRange;
        }
        std::sort(p.preds[s].begin(), p.preds[s].end());
        for (size_t i = 1; i < p.preds[s].size(); ++i) {
            if (p.preds[s][i] == p.preds[s][i - 1]) {
                return Status::NoDataInvalidConfig;
            }
        }
        for (uint32_t pred : p.preds[s]) p.succs[pred].push_back(s);
    }

    for (uint32_t s = 0; s < S; ++s) {
        if (in.stages[s].buffer_slots < p.preds[s].size()) {
            return Status::RedInsufficientBuffers;
        }
    }

    // Deterministic topological order (Kahn with a min-heap on stage index).
    std::vector<uint32_t> indeg(S);
    for (uint32_t s = 0; s < S; ++s) {
        indeg[s] = static_cast<uint32_t>(p.preds[s].size());
    }
    std::priority_queue<uint32_t, std::vector<uint32_t>, std::greater<uint32_t>>
        zero;
    for (uint32_t s = 0; s < S; ++s) {
        if (indeg[s] == 0u) zero.push(s);
    }
    p.topo.clear();
    p.topo.reserve(S);
    while (!zero.empty()) {
        const uint32_t u = zero.top();
        zero.pop();
        p.topo.push_back(u);
        for (uint32_t v : p.succs[u]) {
            if (indeg[v] > 0u) --indeg[v];
            if (indeg[v] == 0u) zero.push(v);
        }
    }
    if (p.topo.size() != S) return Status::RedCycle;

    p.compute_rate.assign(D, 1u);
    p.bytes_per_us.assign(D, 1u);
    p.latency_us.assign(D, 0u);
    for (uint32_t d = 0; d < D; ++d) {
        const uint64_t rate = round_u64(in.devices[d].compute_gflops * 1000.0);
        const uint64_t bw = round_u64(in.devices[d].bandwidth_gbps * 1000.0);
        p.compute_rate[d] = rate == 0u ? 1u : rate;
        p.bytes_per_us[d] = bw == 0u ? 1u : bw;
        p.latency_us[d] = round_u64(in.devices[d].transfer_latency_us);
    }

    p.transfer_dur.assign(S, 0u);
    p.in_bytes_max.assign(S, 0u);
    p.in_bytes_sum.assign(S, 0u);
    for (uint32_t s = 0; s < S; ++s) {
        uint64_t dur = 0u;
        uint64_t bytes = 0u;
        uint64_t max_bytes = 0u;
        const uint32_t dst = in.stages[s].device_index;
        for (uint32_t pred : p.preds[s]) {
            const uint32_t src = in.stages[pred].device_index;
            const uint64_t act = in.stages[pred].activation_bytes;
            bytes = sat_add(bytes, act);
            max_bytes = std::max(max_bytes, act);
            if (src != dst) {
                const uint64_t xfer = ceil_div(act, p.bytes_per_us[src]);
                dur = sat_add(dur, sat_add(xfer, p.latency_us[src]));
            }
        }
        p.transfer_dur[s] = dur;
        p.in_bytes_sum[s] = bytes;
        p.in_bytes_max[s] = max_bytes;
    }

    // Memory cap: resident weights + activation buffers per device.
    std::vector<uint64_t> weights(D, 0u);
    std::vector<uint64_t> buffers(D, 0u);
    for (uint32_t s = 0; s < S; ++s) {
        const uint32_t d = in.stages[s].device_index;
        weights[d] = sat_add(weights[d], in.stages[s].weight_bytes);
        const uint64_t slot_bytes =
            sat_mul(in.stages[s].buffer_slots, p.in_bytes_max[s]);
        buffers[d] = sat_add(buffers[d], slot_bytes);
    }
    for (uint32_t d = 0; d < D; ++d) {
        if (sat_add(weights[d], buffers[d]) > in.devices[d].memory_bytes) {
            return Status::RedCapacityExceeded;
        }
    }
    return Status::Ok;
}

uint64_t compute_duration_tokens(const Prepared & p, uint32_t stage,
                                 uint32_t tokens) {
    const uint64_t work =
        sat_mul(p.in->stages[stage].compute_flops_per_token, tokens);
    if (work == 0u) return 0u;
    const uint64_t rate = p.compute_rate[p.in->stages[stage].device_index];
    return ceil_div(work, rate);
}

uint64_t compute_duration(const Prepared & p, uint32_t stage, uint32_t mb) {
    return compute_duration_tokens(p, stage, p.in->microbatches[mb].tokens);
}

uint64_t critical_path_us(const Prepared & p) {
    const uint32_t S = static_cast<uint32_t>(p.in->stages.size());
    uint32_t max_tokens = 1u;
    for (const MicrobatchSpec & mb : p.in->microbatches) {
        max_tokens = std::max(max_tokens, mb.tokens);
    }
    std::vector<uint64_t> cp(S, 0u);
    uint64_t best = 0u;
    for (uint32_t s : p.topo) {
        uint64_t start = 0u;
        for (uint32_t pred : p.preds[s]) {
            const uint32_t src = p.in->stages[pred].device_index;
            const uint32_t dst = p.in->stages[s].device_index;
            uint64_t edge = 0u;
            if (src != dst) {
                edge = sat_add(
                    ceil_div(p.in->stages[pred].activation_bytes,
                             p.bytes_per_us[src]),
                    p.latency_us[src]);
            }
            start = std::max(start, sat_add(cp[pred], edge));
        }
        cp[s] = sat_add(start, compute_duration_tokens(p, s, max_tokens));
        best = std::max(best, cp[s]);
    }
    return best;
}

// ---------------------------------------------------------------------------
// Event helpers
// ---------------------------------------------------------------------------

Event make_event(EventKind kind, uint32_t stage, uint32_t mb, uint32_t src,
                 uint32_t dst, uint32_t slots, uint64_t bytes, uint64_t ready,
                 uint64_t start, uint64_t dur) {
    Event e;
    e.kind = kind;
    e.stage_index = stage;
    e.microbatch_index = mb;
    e.src_device_index = src;
    e.dst_device_index = dst;
    e.buffer_slots = slots;
    e.bytes = bytes;
    e.ready_us = ready;
    e.start_us = start;
    e.duration_us = dur;
    e.end_us = sat_add(start, dur);
    e.stall_us = start >= ready ? start - ready : 0u;
    return e;
}

struct SimOutput {
    Status status = Status::Ok;
    std::vector<Event> events;
};

bool event_less(const Event & a, const Event & b) {
    if (a.start_us != b.start_us) return a.start_us < b.start_us;
    if (a.kind != b.kind) {
        return static_cast<int32_t>(a.kind) < static_cast<int32_t>(b.kind);
    }
    if (a.stage_index != b.stage_index) return a.stage_index < b.stage_index;
    if (a.microbatch_index != b.microbatch_index) {
        return a.microbatch_index < b.microbatch_index;
    }
    return a.seq < b.seq;
}

// ---------------------------------------------------------------------------
// Event-driven pipeline simulation (overlap and no-prefetch modes)
// ---------------------------------------------------------------------------

enum EntryRank : uint32_t {
    kRankCompDone = 0,
    kRankXferDone = 1,
    kRankXferStart = 2,
    kRankCompStart = 3,
};

struct Entry {
    uint64_t time = 0;
    uint32_t rank = 0;
    uint32_t stage = 0;
    uint32_t mb = 0;
};

struct EntryCmp {
    bool operator()(const Entry & a, const Entry & b) const {
        return std::tie(a.time, a.rank, a.stage, a.mb) >
               std::tie(b.time, b.rank, b.stage, b.mb);
    }
};

SimOutput run_pipeline(const Prepared & p, const Input & in, Mode mode,
                       const ScheduleConfig & cfg) {
    SimOutput out;
    if (cfg.cancel_requested) {
        out.status = Status::NoDataCancelled;
        return out;
    }
    const uint32_t S = static_cast<uint32_t>(in.stages.size());
    const uint32_t M = static_cast<uint32_t>(in.microbatches.size());
    const uint32_t D = static_cast<uint32_t>(in.devices.size());
    const size_t N = static_cast<size_t>(S) * M;

    std::vector<uint64_t> c_start(N, kUnset), c_end(N, kUnset),
        t_end(N, kUnset);
    std::vector<uint64_t> c_ready(N, 0u), t_ready(N, 0u);
    std::vector<uint32_t> preds_left(N, 0u);
    std::vector<uint64_t> pred_end(N, 0u);
    std::vector<uint8_t> c_state(N, 0u), t_state(N, 0u); // 0,1 pending,2 sched,3 done

    for (uint32_t s = 0; s < S; ++s) {
        for (uint32_t m = 0; m < M; ++m) {
            preds_left[static_cast<size_t>(s) * M + m] =
                static_cast<uint32_t>(p.preds[s].size());
        }
    }

    std::vector<uint64_t> compute_free(D, 0u), xfer_free(D, 0u);
    // Per-stage buffer release times (sorted; kPendingSlot while reserved).
    std::vector<std::vector<uint64_t>> slot_rel(S);
    for (uint32_t s = 0; s < S; ++s) {
        const uint32_t slots =
            mode == Mode::OverlapPrefetch ? in.stages[s].buffer_slots
                                          : static_cast<uint32_t>(p.preds[s].size());
        slot_rel[s].assign(slots, 0u);
    }

    auto slot_earliest = [&](uint32_t s, uint32_t d, uint64_t now) -> uint64_t {
        if (d == 0u) return now;
        const std::vector<uint64_t> & r = slot_rel[s];
        if (r.size() < d) return now;
        const uint64_t v = r[d - 1];
        return v <= now ? now : v;
    };
    auto slot_allocate = [&](uint32_t s, uint32_t d) {
        if (d == 0u) return;
        std::vector<uint64_t> & r = slot_rel[s];
        r.erase(r.begin(), r.begin() + d);
        for (uint32_t i = 0; i < d; ++i) r.push_back(kPendingSlot);
    };
    auto slot_resolve = [&](uint32_t s, uint32_t d, uint64_t end) {
        if (d == 0u) return;
        std::vector<uint64_t> & r = slot_rel[s];
        for (uint32_t i = 0; i < d; ++i) r.pop_back();
        for (uint32_t i = 0; i < d; ++i) {
            r.insert(std::lower_bound(r.begin(), r.end(), end), end);
        }
    };

    std::priority_queue<Entry, std::vector<Entry>, EntryCmp> pq;

    auto push_compute = [&](uint32_t s, uint32_t m) {
        const size_t idx = static_cast<size_t>(s) * M + m;
        if (c_state[idx] != 0u) return;
        if (!p.preds[s].empty() && t_state[idx] != 3u) return;
        if (m > 0 && c_state[idx - 1] != 3u) return;
        uint64_t ready = in.microbatches[m].release_us;
        if (!p.preds[s].empty()) ready = std::max(ready, t_end[idx]);
        if (m > 0) ready = std::max(ready, c_end[idx - 1]);
        c_ready[idx] = ready;
        c_state[idx] = 1u;
        pq.push(Entry{ready, kRankCompStart, s, m});
    };
    auto push_transfer = [&](uint32_t s, uint32_t m) {
        if (p.preds[s].empty()) return;
        const size_t idx = static_cast<size_t>(s) * M + m;
        if (t_state[idx] != 0u) return;
        if (preds_left[idx] != 0u) return;
        // Bounded lookahead: previous compute must be scheduled so that every
        // buffer occupant has a known release time.
        if (m > 0 && c_state[idx - 1] < 2u) return;
        t_ready[idx] = pred_end[idx];
        t_state[idx] = 1u;
        pq.push(Entry{pred_end[idx], kRankXferStart, s, m});
    };

    for (uint32_t s = 0; s < S; ++s) push_compute(s, 0);

    uint64_t total_tasks = static_cast<uint64_t>(S) * M;
    for (uint32_t s = 0; s < S; ++s) {
        if (!p.preds[s].empty()) total_tasks += M;
    }
    uint64_t done_tasks = 0;
    uint64_t iterations = 0;
    const uint64_t max_iterations = total_tasks * 16u + 4096u;

    while (done_tasks < total_tasks) {
        if (pq.empty()) {
            out.status = Status::RedDeadlock;
            break;
        }
        if (++iterations > max_iterations) {
            out.status = Status::RedDeadlock;
            break;
        }
        const Entry e = pq.top();
        pq.pop();
        if (cfg.max_time_us != 0u && e.time > cfg.max_time_us) {
            out.status = Status::RedTimeout;
            break;
        }
        if (cfg.cancel_after_us != 0u && e.time > cfg.cancel_after_us) {
            out.status = Status::NoDataCancelled;
            break;
        }
        const size_t idx = static_cast<size_t>(e.stage) * M + e.mb;
        const uint32_t dev = in.stages[e.stage].device_index;

        if (e.rank == kRankCompDone) {
            c_state[idx] = 3u;
            ++done_tasks;
            for (uint32_t s2 : p.succs[e.stage]) {
                const size_t i2 = static_cast<size_t>(s2) * M + e.mb;
                if (preds_left[i2] > 0u) --preds_left[i2];
                pred_end[i2] = std::max(pred_end[i2], c_end[idx]);
                if (preds_left[i2] == 0u) push_transfer(s2, e.mb);
            }
            if (e.mb + 1u < M) push_compute(e.stage, e.mb + 1u);
        } else if (e.rank == kRankXferDone) {
            t_state[idx] = 3u;
            ++done_tasks;
            push_compute(e.stage, e.mb);
        } else if (e.rank == kRankXferStart) {
            const uint32_t d = static_cast<uint32_t>(p.preds[e.stage].size());
            const uint64_t slot_t = slot_earliest(e.stage, d, e.time);
            const uint64_t start =
                std::max(std::max(e.time, xfer_free[dev]), slot_t);
            if (start > e.time) {
                pq.push(Entry{start, kRankXferStart, e.stage, e.mb});
                continue;
            }
            slot_allocate(e.stage, d);
            const uint64_t dur = p.transfer_dur[e.stage];
            const uint64_t end = sat_add(e.time, dur);
            xfer_free[dev] = end;
            t_end[idx] = end;
            t_state[idx] = 2u;
            out.events.push_back(make_event(
                EventKind::Transfer, e.stage, e.mb, p.preds[e.stage].front(),
                dev, d, p.in_bytes_sum[e.stage], t_ready[idx], e.time, dur));
            pq.push(Entry{end, kRankXferDone, e.stage, e.mb});
        } else { // kRankCompStart
            const uint64_t start = std::max(e.time, compute_free[dev]);
            if (start > e.time) {
                pq.push(Entry{start, kRankCompStart, e.stage, e.mb});
                continue;
            }
            const uint64_t dur = compute_duration(p, e.stage, e.mb);
            const uint64_t end = sat_add(e.time, dur);
            compute_free[dev] = end;
            c_start[idx] = e.time;
            c_end[idx] = end;
            c_state[idx] = 2u;
            const uint32_t d = static_cast<uint32_t>(p.preds[e.stage].size());
            slot_resolve(e.stage, d, end);
            out.events.push_back(make_event(
                EventKind::Compute, e.stage, e.mb, dev, dev, d, 0u,
                c_ready[idx], e.time, dur));
            pq.push(Entry{end, kRankCompDone, e.stage, e.mb});
            if (e.mb + 1u < M) push_transfer(e.stage, e.mb + 1u);
        }
    }
    return out;
}

// ---------------------------------------------------------------------------
// Serial control: one microbatch at a time, stage by stage
// ---------------------------------------------------------------------------

SimOutput run_serial(const Prepared & p, const Input & in,
                     const ScheduleConfig & cfg) {
    SimOutput out;
    if (cfg.cancel_requested) {
        out.status = Status::NoDataCancelled;
        return out;
    }
    const uint32_t M = static_cast<uint32_t>(in.microbatches.size());
    uint64_t clock = 0u;
    for (uint32_t m = 0; m < M; ++m) {
        clock = std::max(clock, in.microbatches[m].release_us);
        for (uint32_t s : p.topo) {
            const uint32_t dev = in.stages[s].device_index;
            const uint32_t d = static_cast<uint32_t>(p.preds[s].size());
            if (cfg.max_time_us != 0u && clock > cfg.max_time_us) {
                out.status = Status::RedTimeout;
                return out;
            }
            if (cfg.cancel_after_us != 0u && clock > cfg.cancel_after_us) {
                out.status = Status::NoDataCancelled;
                return out;
            }
            if (!p.preds[s].empty()) {
                const uint64_t dur = p.transfer_dur[s];
                out.events.push_back(make_event(
                    EventKind::Transfer, s, m, p.preds[s].front(), dev, d,
                    p.in_bytes_sum[s], clock, clock, dur));
                clock = sat_add(clock, dur);
            }
            if (cfg.max_time_us != 0u && clock > cfg.max_time_us) {
                out.status = Status::RedTimeout;
                return out;
            }
            const uint64_t dur = compute_duration(p, s, m);
            out.events.push_back(make_event(EventKind::Compute, s, m, dev, dev,
                                            d, 0u, clock, clock, dur));
            clock = sat_add(clock, dur);
        }
    }
    return out;
}

// ---------------------------------------------------------------------------
// Finalization: canonical order, prefetch flags, metrics, receipt
// ---------------------------------------------------------------------------

void mark_prefetch(std::vector<Event> & events, uint32_t device_count) {
    std::vector<std::vector<std::pair<uint64_t, uint64_t>>> compute;
    compute.assign(device_count, {});
    for (const Event & e : events) {
        if (e.kind == EventKind::Compute && e.dst_device_index < device_count) {
            compute[e.dst_device_index].push_back({e.start_us, e.end_us});
        }
    }
    for (auto & v : compute) std::sort(v.begin(), v.end());
    for (Event & e : events) {
        e.prefetched = false;
        if (e.kind != EventKind::Transfer || e.end_us <= e.start_us ||
            e.dst_device_index >= device_count) {
            continue;
        }
        const auto & v = compute[e.dst_device_index];
        const auto it = std::lower_bound(
            v.begin(), v.end(), std::make_pair(e.end_us, uint64_t{0}),
            [](const std::pair<uint64_t, uint64_t> & a,
               const std::pair<uint64_t, uint64_t> & b) {
                return a.first < b.first;
            });
        if (it == v.begin()) continue;
        const auto & prev = *(it - 1);
        if (prev.second > e.start_us) e.prefetched = true;
    }
}

Schedule finalize_schedule(const Input & in, const Prepared * prep, Mode mode,
                           SimOutput sim) {
    Schedule sc;
    sc.mode = mode;
    sc.status = sim.status;
    sc.reason = status_token(sim.status);
    sc.feasible = status_is_ok(sim.status);
    sc.input_sha256 = compute_input_sha256(in);
    sc.events = std::move(sim.events);

    std::stable_sort(sc.events.begin(), sc.events.end(), event_less);
    for (size_t i = 0; i < sc.events.size(); ++i) {
        sc.events[i].seq = static_cast<uint32_t>(i);
    }

    const uint32_t D = static_cast<uint32_t>(in.devices.size());
    mark_prefetch(sc.events, D);

    Metrics & mt = sc.metrics;
    mt.stage_count = static_cast<uint32_t>(in.stages.size());
    mt.microbatch_count = static_cast<uint32_t>(in.microbatches.size());
    mt.device_count = D;
    mt.event_count = static_cast<uint32_t>(sc.events.size());
    for (const MicrobatchSpec & mb : in.microbatches) {
        mt.tokens = sat_add(mt.tokens, mb.tokens);
    }

    sc.devices.clear();
    sc.devices.reserve(D);
    for (uint32_t d = 0; d < D; ++d) {
        DeviceMetrics dm;
        dm.device_index = d;
        dm.id = in.devices[d].id;
        dm.kind = in.devices[d].kind;
        sc.devices.push_back(dm);
    }

    for (const Event & e : sc.events) {
        mt.makespan_us = std::max(mt.makespan_us, e.end_us);
        mt.total_stall_us = sat_add(mt.total_stall_us, e.stall_us);
        if (e.kind == EventKind::Compute) {
            mt.total_compute_us = sat_add(mt.total_compute_us, e.duration_us);
            ++mt.compute_events;
            if (e.dst_device_index < D) {
                DeviceMetrics & dm = sc.devices[e.dst_device_index];
                dm.compute_busy_us = sat_add(dm.compute_busy_us, e.duration_us);
                ++dm.compute_events;
            }
        } else {
            mt.total_transfer_us = sat_add(mt.total_transfer_us, e.duration_us);
            ++mt.transfer_events;
            if (e.prefetched) ++mt.prefetch_events;
            if (e.dst_device_index < D) {
                DeviceMetrics & dm = sc.devices[e.dst_device_index];
                dm.transfer_busy_us = sat_add(dm.transfer_busy_us, e.duration_us);
                ++dm.transfer_events;
            }
        }
    }
    const uint64_t device_span = sat_mul(D, mt.makespan_us);
    mt.bubble_us = device_span > mt.total_compute_us
                       ? device_span - mt.total_compute_us
                       : 0u;
    for (DeviceMetrics & dm : sc.devices) {
        dm.idle_us = mt.makespan_us > dm.compute_busy_us
                         ? mt.makespan_us - dm.compute_busy_us
                         : 0u;
    }
    if (mt.makespan_us > 0u) {
        const double span_s = static_cast<double>(mt.makespan_us) / 1.0e6;
        mt.throughput_microbatches_per_s =
            static_cast<double>(mt.microbatch_count) / span_s;
        mt.throughput_tokens_per_s = static_cast<double>(mt.tokens) / span_s;
        if (D > 0u) {
            mt.compute_utilization =
                static_cast<double>(mt.total_compute_us) /
                (static_cast<double>(D) * static_cast<double>(mt.makespan_us));
        }
    }
    if (prep != nullptr) mt.critical_path_us = critical_path_us(*prep);

    sc.schedule_sha256 = compute_schedule_sha256(sc);
    return sc;
}

} // namespace

// ---------------------------------------------------------------------------
// Public scheduling entry points
// ---------------------------------------------------------------------------

Schedule schedule(const Input & input) {
    Prepared p;
    const Status st = prepare_input(input, p);
    if (st != Status::Ok) {
        SimOutput out;
        out.status = st;
        return finalize_schedule(input, nullptr, input.config.mode,
                                 std::move(out));
    }
    SimOutput out;
    if (input.config.mode == Mode::Serial) {
        out = run_serial(p, input, input.config);
    } else {
        out = run_pipeline(p, input, input.config.mode, input.config);
    }
    return finalize_schedule(input, &p, input.config.mode, std::move(out));
}

Comparison compare(const Input & input) {
    Comparison c;
    Input tmp = input;
    tmp.config.mode = Mode::OverlapPrefetch;
    const Schedule overlap = schedule(tmp);
    tmp.config.mode = Mode::PipelineNoPrefetch;
    const Schedule no_prefetch = schedule(tmp);
    tmp.config.mode = Mode::Serial;
    const Schedule serial = schedule(tmp);

    if (!overlap.feasible || !no_prefetch.feasible || !serial.feasible) {
        c.ok = false;
        c.status_token = !overlap.feasible
                             ? overlap.reason
                             : (!no_prefetch.feasible ? no_prefetch.reason
                                                     : serial.reason);
        c.verdict = c.status_token;
        return c;
    }

    c.ok = true;
    c.status_token = "OK";
    c.overlap_makespan_us = overlap.metrics.makespan_us;
    c.no_prefetch_makespan_us = no_prefetch.metrics.makespan_us;
    c.serial_makespan_us = serial.metrics.makespan_us;
    c.overlap_stall_us = overlap.metrics.total_stall_us;
    c.no_prefetch_stall_us = no_prefetch.metrics.total_stall_us;
    c.serial_stall_us = serial.metrics.total_stall_us;
    c.overlap_throughput = overlap.metrics.throughput_microbatches_per_s;
    c.no_prefetch_throughput = no_prefetch.metrics.throughput_microbatches_per_s;
    c.serial_throughput = serial.metrics.throughput_microbatches_per_s;

    const uint64_t o = c.overlap_makespan_us;
    const uint64_t n = c.no_prefetch_makespan_us;
    const uint64_t s = c.serial_makespan_us;
    c.speedup_vs_serial = o > 0u ? static_cast<double>(s) / static_cast<double>(o) : 0.0;
    c.speedup_vs_no_prefetch =
        o > 0u ? static_cast<double>(n) / static_cast<double>(o) : 0.0;
    c.saved_vs_serial_us = s > o ? s - o : 0u;
    c.saved_vs_no_prefetch_us = n > o ? n - o : 0u;

    if (o < n && o < s) {
        c.verdict = "overlap-faster";
    } else if (o < s) {
        c.verdict = "prefetch-neutral";
    } else if (o == s) {
        c.verdict = "no-gain";
    } else {
        c.verdict = "overlap-slower";
    }
    return c;
}

// ---------------------------------------------------------------------------
// Hashing / canonical JSON
// ---------------------------------------------------------------------------

std::string sha256_hex(std::string_view data) {
    Sha256 h;
    h.update(reinterpret_cast<const uint8_t *>(data.data()), data.size());
    return h.hex_digest();
}

std::string canonical_input_json(const Input & input) {
    std::string s;
    s += "{\"schema\":\"cyber_llama.pipeline_parallel.input.v1\",\"config\":{";
    s += "\"mode\":";
    append_json_string(s, mode_name(input.config.mode));
    s += ",\"max_time_us\":";
    append_json_u64(s, input.config.max_time_us);
    s += ",\"cancel_after_us\":";
    append_json_u64(s, input.config.cancel_after_us);
    s += ",\"cancel_requested\":";
    append_json_bool(s, input.config.cancel_requested);
    s += "},\"devices\":[";
    for (size_t i = 0; i < input.devices.size(); ++i) {
        const DeviceSpec & d = input.devices[i];
        if (i > 0u) s.push_back(',');
        s += "{\"index\":";
        append_json_u64(s, i);
        s += ",\"id\":";
        append_json_string(s, d.id);
        s += ",\"kind\":";
        append_json_string(s, device_kind_name(d.kind));
        s += ",\"memory_bytes\":";
        append_json_u64(s, d.memory_bytes);
        s += ",\"compute_gflops\":";
        append_json_double(s, d.compute_gflops);
        s += ",\"bandwidth_gbps\":";
        append_json_double(s, d.bandwidth_gbps);
        s += ",\"transfer_latency_us\":";
        append_json_double(s, d.transfer_latency_us);
        s.push_back('}');
    }
    s += "],\"stages\":[";
    for (size_t i = 0; i < input.stages.size(); ++i) {
        const StageSpec & st = input.stages[i];
        if (i > 0u) s.push_back(',');
        s += "{\"index\":";
        append_json_u64(s, i);
        s += ",\"name\":";
        append_json_string(s, st.name);
        s += ",\"device_index\":";
        append_json_u64(s, st.device_index);
        s += ",\"compute_flops_per_token\":";
        append_json_u64(s, st.compute_flops_per_token);
        s += ",\"weight_bytes\":";
        append_json_u64(s, st.weight_bytes);
        s += ",\"activation_bytes\":";
        append_json_u64(s, st.activation_bytes);
        s += ",\"buffer_slots\":";
        append_json_u64(s, st.buffer_slots);
        s += ",\"depends_on\":[";
        for (size_t k = 0; k < st.depends_on.size(); ++k) {
            if (k > 0u) s.push_back(',');
            append_json_u64(s, st.depends_on[k]);
        }
        s += "]}";
    }
    s += "],\"microbatches\":[";
    for (size_t i = 0; i < input.microbatches.size(); ++i) {
        const MicrobatchSpec & mb = input.microbatches[i];
        if (i > 0u) s.push_back(',');
        s += "{\"index\":";
        append_json_u64(s, i);
        s += ",\"id\":";
        append_json_string(s, mb.id);
        s += ",\"tokens\":";
        append_json_u64(s, mb.tokens);
        s += ",\"release_us\":";
        append_json_u64(s, mb.release_us);
        s.push_back('}');
    }
    s += "]}";
    return s;
}

std::string compute_input_sha256(const Input & input) {
    return sha256_hex(canonical_input_json(input));
}

std::string canonical_schedule_json(const Schedule & sc) {
    std::string s;
    s += "{\"schema\":\"cyber_llama.pipeline_parallel.schedule.v1\",";
    s += "\"synthetic\":";
    append_json_bool(s, sc.synthetic);
    s += ",\"execution_class\":";
    append_json_string(s, sc.execution_class);
    s += ",\"mode\":";
    append_json_string(s, mode_name(sc.mode));
    s += ",\"status\":";
    append_json_string(s, status_token(sc.status));
    s += ",\"reason\":";
    append_json_string(s, sc.reason);
    s += ",\"feasible\":";
    append_json_bool(s, sc.feasible);
    s += ",\"input_sha256\":";
    append_json_string(s, sc.input_sha256);

    const Metrics & m = sc.metrics;
    s += ",\"metrics\":{\"makespan_us\":";
    append_json_u64(s, m.makespan_us);
    s += ",\"total_compute_us\":";
    append_json_u64(s, m.total_compute_us);
    s += ",\"total_transfer_us\":";
    append_json_u64(s, m.total_transfer_us);
    s += ",\"total_stall_us\":";
    append_json_u64(s, m.total_stall_us);
    s += ",\"critical_path_us\":";
    append_json_u64(s, m.critical_path_us);
    s += ",\"bubble_us\":";
    append_json_u64(s, m.bubble_us);
    s += ",\"microbatch_count\":";
    append_json_u64(s, m.microbatch_count);
    s += ",\"stage_count\":";
    append_json_u64(s, m.stage_count);
    s += ",\"device_count\":";
    append_json_u64(s, m.device_count);
    s += ",\"event_count\":";
    append_json_u64(s, m.event_count);
    s += ",\"transfer_events\":";
    append_json_u64(s, m.transfer_events);
    s += ",\"compute_events\":";
    append_json_u64(s, m.compute_events);
    s += ",\"prefetch_events\":";
    append_json_u64(s, m.prefetch_events);
    s += ",\"tokens\":";
    append_json_u64(s, m.tokens);
    s += ",\"throughput_microbatches_per_s\":";
    append_json_double(s, m.throughput_microbatches_per_s);
    s += ",\"throughput_tokens_per_s\":";
    append_json_double(s, m.throughput_tokens_per_s);
    s += ",\"compute_utilization\":";
    append_json_double(s, m.compute_utilization);
    s += "},\"devices\":[";
    for (size_t i = 0; i < sc.devices.size(); ++i) {
        const DeviceMetrics & d = sc.devices[i];
        if (i > 0u) s.push_back(',');
        s += "{\"index\":";
        append_json_u64(s, d.device_index);
        s += ",\"id\":";
        append_json_string(s, d.id);
        s += ",\"kind\":";
        append_json_string(s, device_kind_name(d.kind));
        s += ",\"compute_busy_us\":";
        append_json_u64(s, d.compute_busy_us);
        s += ",\"transfer_busy_us\":";
        append_json_u64(s, d.transfer_busy_us);
        s += ",\"idle_us\":";
        append_json_u64(s, d.idle_us);
        s += ",\"compute_events\":";
        append_json_u64(s, d.compute_events);
        s += ",\"transfer_events\":";
        append_json_u64(s, d.transfer_events);
        s.push_back('}');
    }
    s += "],\"events\":[";
    for (size_t i = 0; i < sc.events.size(); ++i) {
        const Event & e = sc.events[i];
        if (i > 0u) s.push_back(',');
        s += "{\"seq\":";
        append_json_u64(s, e.seq);
        s += ",\"kind\":";
        append_json_string(s, event_kind_name(e.kind));
        s += ",\"stage\":";
        append_json_u64(s, e.stage_index);
        s += ",\"microbatch\":";
        append_json_u64(s, e.microbatch_index);
        s += ",\"src_device\":";
        append_json_u64(s, e.src_device_index);
        s += ",\"dst_device\":";
        append_json_u64(s, e.dst_device_index);
        s += ",\"buffer_slots\":";
        append_json_u64(s, e.buffer_slots);
        s += ",\"bytes\":";
        append_json_u64(s, e.bytes);
        s += ",\"ready_us\":";
        append_json_u64(s, e.ready_us);
        s += ",\"start_us\":";
        append_json_u64(s, e.start_us);
        s += ",\"duration_us\":";
        append_json_u64(s, e.duration_us);
        s += ",\"end_us\":";
        append_json_u64(s, e.end_us);
        s += ",\"stall_us\":";
        append_json_u64(s, e.stall_us);
        s += ",\"prefetched\":";
        append_json_bool(s, e.prefetched);
        s.push_back('}');
    }
    s += "]}";
    return s;
}

std::string compute_schedule_sha256(const Schedule & sc) {
    return sha256_hex(canonical_schedule_json(sc));
}

// ---------------------------------------------------------------------------
// Verification
// ---------------------------------------------------------------------------

namespace {

bool verify_basic(const Schedule & sc, std::string * error) {
    auto fail = [error](const char * msg) {
        if (error != nullptr) *error = msg;
        return false;
    };
    if (sc.schema_version != kSchemaVersion) return fail("schema-version");
    if (sc.execution_class != execution_class()) return fail("execution-class");
    if (!valid_mode(sc.mode)) return fail("mode");
    if (!is_hex64(sc.schedule_sha256)) return fail("schedule-digest-missing");
    if (compute_schedule_sha256(sc) != sc.schedule_sha256) {
        return fail("schedule-digest-tamper");
    }
    if (sc.reason != status_token(sc.status)) return fail("reason-status-mismatch");
    if (sc.feasible != status_is_ok(sc.status)) {
        return fail("status-feasible-mismatch");
    }
    if (!is_hex64(sc.input_sha256)) return fail("input-digest");

    const uint32_t S = sc.metrics.stage_count;
    const uint32_t M = sc.metrics.microbatch_count;
    const uint32_t D = sc.metrics.device_count;
    if (static_cast<uint64_t>(S) * M > kHardMaxStageMicrobatchPairs) {
        return fail("stage-microbatch-limit");
    }
    const size_t N = static_cast<size_t>(S) * M;

    std::vector<uint64_t> xfer_end(N, kUnset), comp_start(N, kUnset),
        comp_end(N, kUnset);
    std::vector<std::vector<std::pair<uint64_t, uint64_t>>> comp_iv(D),
        xfer_iv(D);

    uint32_t seq = 0;
    uint32_t compute_events = 0;
    uint32_t transfer_events = 0;
    uint64_t makespan = 0;
    const Event * prev = nullptr;
    for (const Event & e : sc.events) {
        if (e.seq != seq) return fail("event-seq");
        ++seq;
        if (prev != nullptr && event_less(e, *prev)) {
            return fail("event-order");
        }
        prev = &e;
        if (e.kind != EventKind::Transfer && e.kind != EventKind::Compute) {
            return fail("event-kind");
        }
        if (e.stage_index >= S) return fail("event-stage");
        if (e.microbatch_index >= M) return fail("event-microbatch");
        if (e.src_device_index >= D) return fail("event-src-device");
        if (e.dst_device_index >= D) return fail("event-dst-device");
        if (e.start_us > std::numeric_limits<uint64_t>::max() - e.duration_us) {
            return fail("event-overflow");
        }
        if (e.end_us != e.start_us + e.duration_us) return fail("event-end");
        const uint64_t stall =
            e.start_us >= e.ready_us ? e.start_us - e.ready_us : 0u;
        if (e.stall_us != stall) return fail("event-stall");
        if (e.prefetched && e.kind != EventKind::Transfer) {
            return fail("event-prefetch-kind");
        }
        makespan = std::max(makespan, e.end_us);
        const size_t idx = static_cast<size_t>(e.stage_index) * M +
                           e.microbatch_index;
        if (e.kind == EventKind::Transfer) {
            ++transfer_events;
            if (xfer_end[idx] != kUnset) return fail("duplicate-transfer");
            xfer_end[idx] = e.end_us;
            if (e.dst_device_index < D) {
                xfer_iv[e.dst_device_index].push_back({e.start_us, e.end_us});
            }
        } else {
            ++compute_events;
            if (comp_start[idx] != kUnset) return fail("duplicate-compute");
            comp_start[idx] = e.start_us;
            comp_end[idx] = e.end_us;
            if (e.dst_device_index < D) {
                comp_iv[e.dst_device_index].push_back({e.start_us, e.end_us});
            }
        }
    }
    if (sc.metrics.event_count != sc.events.size()) {
        return fail("metric-event-count");
    }
    if (sc.metrics.compute_events != compute_events) {
        return fail("metric-compute-count");
    }
    if (sc.metrics.transfer_events != transfer_events) {
        return fail("metric-transfer-count");
    }
    if (sc.metrics.makespan_us != makespan) return fail("metric-makespan");

    for (uint32_t s = 0; s < S; ++s) {
        for (uint32_t m = 0; m < M; ++m) {
            const size_t idx = static_cast<size_t>(s) * M + m;
            if (xfer_end[idx] != kUnset && comp_start[idx] != kUnset &&
                xfer_end[idx] > comp_start[idx]) {
                return fail("transfer-after-compute");
            }
            if (comp_start[idx] != kUnset && m > 0 &&
                comp_end[idx - 1] != kUnset &&
                comp_start[idx] < comp_end[idx - 1]) {
                return fail("compute-out-of-order");
            }
        }
    }
    auto check_serial = [&](std::vector<std::pair<uint64_t, uint64_t>> & iv) {
        std::sort(iv.begin(), iv.end());
        for (size_t i = 1; i < iv.size(); ++i) {
            if (iv[i].first < iv[i - 1].second) return false;
        }
        return true;
    };
    for (uint32_t d = 0; d < D; ++d) {
        if (!check_serial(comp_iv[d])) return fail("compute-engine-overlap");
        if (!check_serial(xfer_iv[d])) return fail("transfer-engine-overlap");
    }

    // Device metric consistency.
    std::vector<uint64_t> comp_busy(D, 0u), xfer_busy(D, 0u);
    std::vector<uint32_t> comp_cnt(D, 0u), xfer_cnt(D, 0u);
    for (const Event & e : sc.events) {
        if (e.dst_device_index >= D) continue;
        if (e.kind == EventKind::Compute) {
            comp_busy[e.dst_device_index] = sat_add(
                comp_busy[e.dst_device_index], e.duration_us);
            ++comp_cnt[e.dst_device_index];
        } else {
            xfer_busy[e.dst_device_index] = sat_add(
                xfer_busy[e.dst_device_index], e.duration_us);
            ++xfer_cnt[e.dst_device_index];
        }
    }
    if (sc.devices.size() != D) return fail("device-metric-count");
    for (uint32_t d = 0; d < D; ++d) {
        const DeviceMetrics & dm = sc.devices[d];
        if (dm.device_index != d) return fail("device-metric-index");
        if (dm.compute_busy_us != comp_busy[d]) return fail("device-compute-busy");
        if (dm.transfer_busy_us != xfer_busy[d]) {
            return fail("device-transfer-busy");
        }
        if (dm.compute_events != comp_cnt[d]) return fail("device-compute-count");
        if (dm.transfer_events != xfer_cnt[d]) {
            return fail("device-transfer-count");
        }
        const uint64_t idle =
            makespan > dm.compute_busy_us ? makespan - dm.compute_busy_us : 0u;
        if (dm.idle_us != idle) return fail("device-idle");
    }
    return true;
}

} // namespace

bool verify_schedule(const Schedule & sc, std::string * error) {
    return verify_basic(sc, error);
}

bool verify_schedule(const Schedule & sc, const Input & input,
                     std::string * error) {
    auto fail = [error](const char * msg) {
        if (error != nullptr) *error = msg;
        return false;
    };
    if (!verify_basic(sc, error)) return false;
    if (sc.input_sha256 != compute_input_sha256(input)) {
        return fail("input-binding");
    }
    Prepared p;
    if (prepare_input(input, p) != Status::Ok) return fail("input-invalid");

    const uint32_t S = static_cast<uint32_t>(input.stages.size());
    const uint32_t M = static_cast<uint32_t>(input.microbatches.size());
    uint64_t expected = static_cast<uint64_t>(S) * M;
    for (uint32_t s = 0; s < S; ++s) {
        if (!p.preds[s].empty()) expected += M;
    }
    if (sc.events.size() != expected) return fail("event-count");

    for (const Event & e : sc.events) {
        const uint32_t dev = input.stages[e.stage_index].device_index;
        const uint32_t d = static_cast<uint32_t>(p.preds[e.stage_index].size());
        if (e.dst_device_index != dev) return fail("event-device");
        if (e.buffer_slots != d) return fail("event-buffer-slots");
        if (e.kind == EventKind::Transfer) {
            if (p.preds[e.stage_index].empty()) return fail("transfer-on-source");
            if (e.src_device_index != p.preds[e.stage_index].front()) {
                return fail("transfer-source");
            }
            if (e.bytes != p.in_bytes_sum[e.stage_index]) {
                return fail("transfer-bytes");
            }
            if (e.duration_us != p.transfer_dur[e.stage_index]) {
                return fail("transfer-duration");
            }
        } else {
            if (e.src_device_index != dev) return fail("compute-device");
            if (e.bytes != 0u) return fail("compute-bytes");
            if (e.duration_us != compute_duration(p, e.stage_index,
                                                 e.microbatch_index)) {
                return fail("compute-duration");
            }
        }
    }
    return true;
}

Status verify_schedule_status(const Schedule & sc, const Input * input,
                              std::string * error) {
    auto fail = [error](Status st, const char * msg) {
        if (error != nullptr) *error = msg;
        return st;
    };
    if (!is_hex64(sc.schedule_sha256)) {
        return fail(Status::NoDataMissingField, "schedule-digest-missing");
    }
    if (compute_schedule_sha256(sc) != sc.schedule_sha256) {
        return fail(Status::RedTamper, "schedule-digest-tamper");
    }
    if (input != nullptr &&
        sc.input_sha256 != compute_input_sha256(*input)) {
        return fail(Status::RedTamper, "input-binding");
    }
    bool ok = false;
    if (input == nullptr) {
        ok = verify_schedule(sc, error);
    } else {
        ok = verify_schedule(sc, *input, error);
    }
    if (!ok) return Status::RedInvariant;
    return Status::Ok;
}

} // namespace pipeline_parallel
} // namespace cyber_llama
