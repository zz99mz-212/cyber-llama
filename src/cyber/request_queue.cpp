// Clean-room deterministic request queue / admission / backpressure scheduler
// prototype (R261). Classical CPU only; no threads, wall clock, randomness or
// quantum claim. See include/cyber_llama/request_queue.hpp.

#include "cyber_llama/request_queue.hpp"

#include <algorithm>
#include <cstring>
#include <limits>

namespace cyber_llama {
namespace request_queue {

namespace {

// ---- canonical encoding helpers --------------------------------------------
void append_u32(std::string & out, uint32_t value) {
    for (int shift = 24; shift >= 0; shift -= 8) {
        out.push_back(static_cast<char>((value >> shift) & 0xffu));
    }
}

void append_u64(std::string & out, uint64_t value) {
    for (int shift = 56; shift >= 0; shift -= 8) {
        out.push_back(static_cast<char>((value >> shift) & 0xffu));
    }
}

void append_i32(std::string & out, int32_t value) {
    append_u32(out, static_cast<uint32_t>(value));
}

void append_string(std::string & out, const std::string & value) {
    append_u32(out, static_cast<uint32_t>(value.size()));
    out.append(value);
}

std::string to_hex(const uint8_t * bytes, size_t len) {
    static const char * kHex = "0123456789abcdef";
    std::string out;
    out.resize(len * 2u);
    for (size_t i = 0; i < len; ++i) {
        out[2u * i] = kHex[(bytes[i] >> 4u) & 0x0fu];
        out[2u * i + 1u] = kHex[bytes[i] & 0x0fu];
    }
    return out;
}

std::string sanitize_detail(const std::string & raw) {
    std::string out;
    const size_t limit = raw.size() < kHardMaxDetailLen ? raw.size()
                                                        : kHardMaxDetailLen;
    out.reserve(limit);
    for (char c : raw) {
        if (out.size() >= kHardMaxDetailLen) break;
        const unsigned char u = static_cast<unsigned char>(c);
        const bool keep = (u >= 'a' && u <= 'z') || (u >= 'A' && u <= 'Z') ||
                          (u >= '0' && u <= '9') || u == '-' || u == '_' ||
                          u == '.' || u == ':' || u == '/';
        out.push_back(keep ? c : '_');
    }
    if (out.empty()) out = "unspecified";
    return out;
}

uint64_t sat_mul(uint64_t a, uint64_t b) noexcept {
    if (a == 0u || b == 0u) return 0u;
    if (a > std::numeric_limits<uint64_t>::max() / b) {
        return std::numeric_limits<uint64_t>::max();
    }
    return a * b;
}

uint64_t sat_add(uint64_t a, uint64_t b) noexcept {
    if (a > std::numeric_limits<uint64_t>::max() - b) {
        return std::numeric_limits<uint64_t>::max();
    }
    return a + b;
}

bool is_sha256_char(char c) noexcept {
    return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
}

uint32_t class_index(PriorityClass priority) noexcept {
    const uint32_t raw = static_cast<uint32_t>(priority);
    return raw < kPriorityClassCount ? raw : 0u;
}

uint32_t priority_rank(PriorityClass priority) noexcept {
    switch (priority) {
        case PriorityClass::Interactive: return 3u;
        case PriorityClass::Normal: return 2u;
        case PriorityClass::Batch: return 1u;
    }
    return 0u;
}

bool priority_valid(PriorityClass priority) noexcept {
    return static_cast<uint32_t>(priority) < kPriorityClassCount;
}

bool policy_valid(PolicyMode policy) noexcept {
    switch (policy) {
        case PolicyMode::Guarded:
        case PolicyMode::ControlFcfs:
        case PolicyMode::ControlStaticPriority:
            return true;
    }
    return false;
}

bool stage_valid(Stage stage) noexcept {
    return static_cast<uint32_t>(stage) <=
           static_cast<uint32_t>(Stage::Expired);
}

Status invalid_request_detail(const char * detail) {
    std::string reason(queue_code_reason(QueueCode::InvalidRequest));
    reason += ":";
    reason += detail;
    return Status{QueueCode::InvalidRequest, reason};
}

// ---- self-contained SHA-256 (FIPS 180-4), lowercase hex --------------------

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
        for (size_t i = 0; i < 8u; ++i) {
            len_be[7u - i] = static_cast<uint8_t>((bit_len >> (8u * i)) & 0xffu);
        }
        std::memcpy(buffer_ + 56u, len_be, 8u);
        transform(buffer_);
        buffer_len_ = 0u;
        for (size_t i = 0; i < 8u; ++i) {
            out[4u * i] = static_cast<uint8_t>((state_[i] >> 24u) & 0xffu);
            out[4u * i + 1u] =
                static_cast<uint8_t>((state_[i] >> 16u) & 0xffu);
            out[4u * i + 2u] =
                static_cast<uint8_t>((state_[i] >> 8u) & 0xffu);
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
            0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u};
        uint32_t w[64];
        for (uint32_t i = 0; i < 16u; ++i) {
            w[i] = (static_cast<uint32_t>(block[4u * i]) << 24u) |
                   (static_cast<uint32_t>(block[4u * i + 1u]) << 16u) |
                   (static_cast<uint32_t>(block[4u * i + 2u]) << 8u) |
                   static_cast<uint32_t>(block[4u * i + 3u]);
        }
        for (uint32_t i = 16u; i < 64u; ++i) {
            const uint32_t s0 = rotr(w[i - 15u], 7u) ^
                                rotr(w[i - 15u], 18u) ^
                                (w[i - 15u] >> 3u);
            const uint32_t s1 = rotr(w[i - 2u], 17u) ^
                                rotr(w[i - 2u], 19u) ^
                                (w[i - 2u] >> 10u);
            w[i] = w[i - 16u] + s0 + w[i - 7u] + s1;
        }
        uint32_t a = state_[0], b = state_[1], c = state_[2], d = state_[3];
        uint32_t e = state_[4], f = state_[5], g = state_[6], h = state_[7];
        for (uint32_t i = 0; i < 64u; ++i) {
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

    uint32_t state_[8]{};
    uint64_t total_bytes_ = 0;
    uint8_t buffer_[64]{};
    size_t buffer_len_ = 0;
};

} // namespace

// -----------------------------------------------------------------------------
// Labels and pure helpers
// -----------------------------------------------------------------------------

const char * execution_class() noexcept { return "classical-cpu-deterministic"; }

const char * claim() noexcept {
    return "deterministic classical CPU request queue/admission/backpressure "
           "prototype; synthetic only; no quantum algorithm, device or speedup "
           "claim; no threads, wall clock or randomness";
}

const char * priority_class_name(PriorityClass priority) noexcept {
    switch (priority) {
        case PriorityClass::Interactive: return "interactive";
        case PriorityClass::Normal: return "normal";
        case PriorityClass::Batch: return "batch";
    }
    return "unknown";
}

const char * policy_mode_name(PolicyMode policy) noexcept {
    switch (policy) {
        case PolicyMode::Guarded: return "guarded";
        case PolicyMode::ControlFcfs: return "control_fcfs";
        case PolicyMode::ControlStaticPriority:
            return "control_static_priority";
    }
    return "unknown";
}

const char * stage_name(Stage stage) noexcept {
    switch (stage) {
        case Stage::Queued: return "queued";
        case Stage::Prefill: return "prefill";
        case Stage::Decode: return "decode";
        case Stage::Completed: return "completed";
        case Stage::Cancelled: return "cancelled";
        case Stage::Expired: return "expired";
    }
    return "unknown";
}

bool stage_is_active(Stage stage) noexcept {
    return stage == Stage::Prefill || stage == Stage::Decode;
}

bool stage_is_terminal(Stage stage) noexcept {
    return stage == Stage::Completed || stage == Stage::Cancelled ||
           stage == Stage::Expired;
}

const char * queue_code_reason(QueueCode code) noexcept {
    switch (code) {
        case QueueCode::Ok: return "OK";
        case QueueCode::InvalidConfig: return "NODATA:invalid-config";
        case QueueCode::InvalidRequest: return "RED:invalid-request";
        case QueueCode::InvalidTimestamp: return "NODATA:invalid-timestamp";
        case QueueCode::TimestampRegression:
            return "NODATA:timestamp-regression";
        case QueueCode::QueueFull: return "RED:queue-full";
        case QueueCode::BackpressureSoft:
            return "NODATA:backpressure-soft";
        case QueueCode::BackpressureHard:
            return "RED:backpressure-hard";
        case QueueCode::DuplicateRequest:
            return "NODATA:duplicate-request";
        case QueueCode::NotFound: return "NODATA:request-not-found";
        case QueueCode::WrongStage: return "RED:invalid-stage";
        case QueueCode::DeadlineExpired: return "NODATA:deadline-expired";
        case QueueCode::Cancelled: return "NODATA:cancelled";
        case QueueCode::SlotBudgetExceeded:
            return "RED:slot-budget-exceeded";
        case QueueCode::TokenBudgetExceeded:
            return "RED:token-budget-exceeded";
        case QueueCode::ContextBudgetExceeded:
            return "RED:context-budget-exceeded";
        case QueueCode::MemoryBudgetExceeded:
            return "RED:memory-budget-exceeded";
        case QueueCode::MemoryUnknown: return "NODATA:memory-unknown";
        case QueueCode::Tampered: return "RED:tampered";
        case QueueCode::Overflow: return "RED:overflow";
        case QueueCode::InvalidPolicy: return "NODATA:invalid-policy";
    }
    return "NODATA:unknown-queue-code";
}

const char * backpressure_level_name(BackpressureLevel level) noexcept {
    switch (level) {
        case BackpressureLevel::None: return "none";
        case BackpressureLevel::Soft: return "soft";
        case BackpressureLevel::Hard: return "hard";
    }
    return "unknown";
}

const char * event_kind_name(EventKind kind) noexcept {
    switch (kind) {
        case EventKind::Submit: return "submit";
        case EventKind::SubmitRejected: return "submit_rejected";
        case EventKind::Admit: return "admit";
        case EventKind::AdmitBlocked: return "admit_blocked";
        case EventKind::StageDecode: return "stage_decode";
        case EventKind::Complete: return "complete";
        case EventKind::Cancel: return "cancel";
        case EventKind::AutoCancel: return "auto_cancel";
        case EventKind::DeadlineExpired: return "deadline_expired";
        case EventKind::Schedule: return "schedule";
        case EventKind::OperationRejected: return "operation_rejected";
    }
    return "unknown";
}

// -----------------------------------------------------------------------------
// Config validation, memory budget and canonical config digest
// -----------------------------------------------------------------------------

const char * config_error(const Config & cfg) noexcept {
    if (!policy_valid(cfg.policy)) {
        return "NODATA:invalid-config:policy";
    }
    if (cfg.max_queue < 1u || cfg.max_queue > kHardMaxQueue) {
        return "NODATA:invalid-config:max-queue";
    }
    if (cfg.backpressure_soft_watermark < 1u ||
        cfg.backpressure_soft_watermark > cfg.max_queue) {
        return "NODATA:invalid-config:backpressure-soft-watermark";
    }
    if (cfg.max_active_slots < 1u || cfg.max_active_slots > kHardMaxSlots) {
        return "NODATA:invalid-config:max-active-slots";
    }
    if (cfg.token_budget == 0u || cfg.token_budget > kHardMaxBudgetTokens) {
        return "NODATA:invalid-config:token-budget";
    }
    if (cfg.context_budget_tokens == 0u ||
        cfg.context_budget_tokens > kHardMaxBudgetTokens) {
        return "NODATA:invalid-config:context-budget-tokens";
    }
    if (cfg.memory_free_bytes > kHardMaxMemoryBytes) {
        return "NODATA:invalid-config:memory-free-bytes";
    }
    if (cfg.memory_usable_percent < 1u || cfg.memory_usable_percent > 100u) {
        return "NODATA:invalid-config:memory-usable-percent";
    }
    if (cfg.memory_headroom_bytes > kHardMaxMemoryBytes) {
        return "NODATA:invalid-config:memory-headroom-bytes";
    }
    if (cfg.model_weights_bytes > kHardMaxMemoryBytes) {
        return "NODATA:invalid-config:model-weights-bytes";
    }
    if (cfg.compute_scratch_bytes_per_slot > kHardMaxMemoryBytes) {
        return "NODATA:invalid-config:compute-scratch-bytes-per-slot";
    }
    if (cfg.kv_bytes_per_token == 0u ||
        cfg.kv_bytes_per_token > kHardMaxMemoryBytes) {
        return "NODATA:invalid-config:kv-bytes-per-token";
    }
    if (cfg.class_weight_interactive < 1u ||
        cfg.class_weight_interactive > kHardMaxClassWeight) {
        return "NODATA:invalid-config:class-weight-interactive";
    }
    if (cfg.class_weight_normal < 1u ||
        cfg.class_weight_normal > kHardMaxClassWeight) {
        return "NODATA:invalid-config:class-weight-normal";
    }
    if (cfg.class_weight_batch < 1u ||
        cfg.class_weight_batch > kHardMaxClassWeight) {
        return "NODATA:invalid-config:class-weight-batch";
    }
    if (cfg.aging_interval_ns == 0u ||
        cfg.aging_interval_ns > kHardMaxTimeNs) {
        return "NODATA:invalid-config:aging-interval-ns";
    }
    if (cfg.aging_step < 1u || cfg.aging_step > kHardMaxAgingStep) {
        return "NODATA:invalid-config:aging-step";
    }
    if (cfg.max_aging_boost > kHardMaxAgingBoost) {
        return "NODATA:invalid-config:max-aging-boost";
    }
    if (cfg.starvation_threshold_ns > kHardMaxTimeNs) {
        return "NODATA:invalid-config:starvation-threshold-ns";
    }
    if (cfg.max_history < 1u || cfg.max_history > kHardMaxHistory) {
        return "NODATA:invalid-config:max-history";
    }
    return "OK";
}

bool config_valid(const Config & cfg) noexcept {
    return std::strcmp(config_error(cfg), "OK") == 0;
}

uint32_t priority_class_weight(const Config & cfg,
                               PriorityClass priority) noexcept {
    switch (priority) {
        case PriorityClass::Interactive:
            return cfg.class_weight_interactive;
        case PriorityClass::Normal: return cfg.class_weight_normal;
        case PriorityClass::Batch: return cfg.class_weight_batch;
    }
    return 1u;
}

MemoryBudget compute_memory_budget(const Config & cfg) {
    MemoryBudget out;
    out.free_bytes = cfg.memory_free_bytes;
    out.model_weights_bytes = cfg.model_weights_bytes;
    out.known = cfg.memory_known;
    if (!config_valid(cfg)) {
        out.status = QueueCode::InvalidConfig;
        out.reason = config_error(cfg);
        return out;
    }
    if (!cfg.memory_known) {
        out.status = QueueCode::MemoryUnknown;
        out.reason = queue_code_reason(QueueCode::MemoryUnknown);
        return out;
    }
    const uint64_t free_bytes = cfg.memory_free_bytes;
    const uint64_t percent = cfg.memory_usable_percent;
    const uint64_t by_fraction =
        (free_bytes / 100u) * percent +
        ((free_bytes % 100u) * percent) / 100u;
    const uint64_t by_headroom =
        free_bytes > cfg.memory_headroom_bytes
            ? (free_bytes - cfg.memory_headroom_bytes)
            : 0u;
    const uint64_t usable = std::min(by_fraction, by_headroom);
    const uint64_t for_requests =
        usable > cfg.model_weights_bytes
            ? (usable - cfg.model_weights_bytes)
            : 0u;

    out.usable_by_fraction_bytes = by_fraction;
    out.usable_by_headroom_bytes = by_headroom;
    out.usable_total_bytes = usable;
    out.usable_for_requests_bytes = for_requests;
    out.status = QueueCode::Ok;
    out.reason = "OK";
    return out;
}

std::string config_sha256(const Config & cfg) {
    std::string out;
    append_u32(out, static_cast<uint32_t>(cfg.policy));
    append_u32(out, cfg.max_queue);
    append_u32(out, cfg.backpressure_soft_watermark);
    append_u32(out, cfg.max_active_slots);
    append_u64(out, cfg.token_budget);
    append_u64(out, cfg.context_budget_tokens);
    append_u32(out, cfg.memory_known ? 1u : 0u);
    append_u64(out, cfg.memory_free_bytes);
    append_u32(out, cfg.memory_usable_percent);
    append_u64(out, cfg.memory_headroom_bytes);
    append_u64(out, cfg.model_weights_bytes);
    append_u64(out, cfg.compute_scratch_bytes_per_slot);
    append_u64(out, cfg.kv_bytes_per_token);
    append_u32(out, cfg.class_weight_interactive);
    append_u32(out, cfg.class_weight_normal);
    append_u32(out, cfg.class_weight_batch);
    append_u64(out, cfg.aging_interval_ns);
    append_u32(out, cfg.aging_step);
    append_u32(out, cfg.max_aging_boost);
    append_u64(out, cfg.starvation_threshold_ns);
    append_u32(out, cfg.max_history);
    return sha256_hex(out);
}

// -----------------------------------------------------------------------------
// SHA-256, receipts and chain verification
// -----------------------------------------------------------------------------

std::string sha256_hex(const void * data, size_t len) {
    Sha256 h;
    if (data != nullptr && len > 0u) {
        h.update(static_cast<const uint8_t *>(data), len);
    }
    uint8_t digest[32];
    h.final(digest);
    return to_hex(digest, sizeof(digest));
}

std::string sha256_hex(const std::string & text) {
    return sha256_hex(text.data(), text.size());
}

bool is_sha256_hex(const std::string & text) noexcept {
    if (text.size() != 64u) return false;
    for (char c : text) {
        if (!is_sha256_char(c)) return false;
    }
    return true;
}

std::string request_receipt_sha256(const Receipt & receipt) {
    std::string out;
    append_u32(out, receipt.receipt_version);
    append_u64(out, receipt.seq);
    append_u64(out, receipt.now_ns);
    append_i32(out, static_cast<int32_t>(receipt.kind));
    append_u64(out, receipt.request_id);
    append_u32(out, static_cast<uint32_t>(receipt.stage));
    append_i32(out, static_cast<int32_t>(receipt.code));
    append_string(out, receipt.reason);
    append_u32(out, receipt.queue_depth);
    append_u32(out, receipt.active_slots);
    append_u64(out, receipt.reserved_tokens);
    append_u64(out, receipt.reserved_context_tokens);
    append_u64(out, receipt.reserved_memory_bytes);
    for (uint32_t i = 0; i < kPriorityClassCount; ++i) {
        append_u64(out, receipt.class_admissions[i]);
    }
    append_string(out, receipt.config_sha256);
    append_string(out, receipt.prev_receipt_sha256);
    return sha256_hex(out);
}

bool verify_receipt_sha256(const Receipt & receipt) {
    if (receipt.receipt_version != kReceiptVersion) return false;
    if (!stage_valid(receipt.stage)) return false;
    if (!is_sha256_hex(receipt.config_sha256)) return false;
    if (!is_sha256_hex(receipt.prev_receipt_sha256)) return false;
    if (!is_sha256_hex(receipt.receipt_sha256)) return false;
    return request_receipt_sha256(receipt) == receipt.receipt_sha256;
}

bool verify_receipt_chain(const std::vector<Receipt> & receipts,
                          std::string * error) {
    if (receipts.empty()) {
        if (error) *error = "OK";
        return true;
    }
    const std::string genesis(kGenesisReceiptSha256);
    std::string expected_prev = genesis;
    uint64_t expected_seq = 1u;
    std::string config_sha;
    uint64_t prev_now = 0u;
    for (size_t i = 0; i < receipts.size(); ++i) {
        const Receipt & r = receipts[i];
        if (r.seq != expected_seq) {
            if (error) *error = "RED:receipt-seq-mismatch";
            return false;
        }
        if (r.prev_receipt_sha256 != expected_prev) {
            if (error) *error = "RED:receipt-link-mismatch";
            return false;
        }
        if (i == 0u) {
            config_sha = r.config_sha256;
        } else if (r.config_sha256 != config_sha) {
            if (error) *error = "RED:receipt-config-mismatch";
            return false;
        }
        if (i > 0u && r.now_ns < prev_now) {
            if (error) *error = "RED:receipt-time-regression";
            return false;
        }
        if (!verify_receipt_sha256(r)) {
            if (error) *error = "RED:receipt-hash-mismatch";
            return false;
        }
        expected_prev = r.receipt_sha256;
        prev_now = r.now_ns;
        ++expected_seq;
    }
    if (error) *error = "OK";
    return true;
}

// -----------------------------------------------------------------------------
// Controller
// -----------------------------------------------------------------------------

RequestQueueScheduler::RequestQueueScheduler(Config cfg) : cfg_(cfg) {
    config_valid_ = cyber_llama::request_queue::config_valid(cfg_);
    config_error_ = cyber_llama::request_queue::config_error(cfg_);
    config_sha256_ = cyber_llama::request_queue::config_sha256(cfg_);
}

Status RequestQueueScheduler::common_check(uint64_t now_ns) {
    if (!config_valid_) {
        return Status{QueueCode::InvalidConfig, config_error_};
    }
    if (tampered_) {
        ++metrics_.tamper_ops_rejected;
        return Status{QueueCode::Tampered, queue_code_reason(QueueCode::Tampered)};
    }
    if (now_ns > kHardMaxTimeNs) {
        ++metrics_.timestamp_rejections;
        return Status{QueueCode::InvalidTimestamp,
                      queue_code_reason(QueueCode::InvalidTimestamp)};
    }
    if (now_ns < last_now_ns_) {
        ++metrics_.timestamp_rejections;
        return Status{QueueCode::TimestampRegression,
                      queue_code_reason(QueueCode::TimestampRegression)};
    }
    last_now_ns_ = now_ns;
    return Status{QueueCode::Ok, "OK"};
}

Status RequestQueueScheduler::validate_request(
        const Request & req, uint64_t now_ns,
        uint64_t effective_arrival_ns) const {
    if (!priority_valid(req.priority)) {
        return invalid_request_detail("priority");
    }
    if (effective_arrival_ns > kHardMaxTimeNs ||
        effective_arrival_ns > now_ns) {
        return invalid_request_detail("arrival-ns");
    }
    if (req.prompt_tokens == 0u ||
        req.prompt_tokens > kHardMaxPromptTokens) {
        return invalid_request_detail("prompt-tokens");
    }
    if (req.output_tokens == 0u ||
        req.output_tokens > kHardMaxOutputTokens) {
        return invalid_request_detail("output-tokens");
    }
    if (req.context_tokens > kHardMaxContextTokens) {
        return invalid_request_detail("context-tokens");
    }
    if (req.context_tokens != 0u &&
        req.context_tokens < req.prompt_tokens) {
        return invalid_request_detail("context-below-prompt");
    }
    if (req.shared_prefix_tokens > req.prompt_tokens) {
        return invalid_request_detail("shared-prefix-tokens");
    }
    if (req.memory_bytes > kHardMaxMemoryBytes) {
        return invalid_request_detail("memory-bytes");
    }
    if (req.deadline_ns > kHardMaxTimeNs) {
        return invalid_request_detail("deadline-ns");
    }
    if (req.cancel_at_ns > kHardMaxTimeNs) {
        return invalid_request_detail("cancel-at-ns");
    }
    if (req.deadline_ns != 0u && req.deadline_ns <= now_ns) {
        return Status{QueueCode::DeadlineExpired,
                      queue_code_reason(QueueCode::DeadlineExpired)};
    }
    if (req.cancel_at_ns != 0u && req.cancel_at_ns <= now_ns) {
        return Status{QueueCode::Cancelled,
                      queue_code_reason(QueueCode::Cancelled)};
    }
    return Status{QueueCode::Ok, "OK"};
}

Status RequestQueueScheduler::admission_code_status(QueueCode code) const {
    return Status{code, queue_code_reason(code)};
}

Status RequestQueueScheduler::check_admission(const RequestInfo & info) const {
    if (active_slots_ >= cfg_.max_active_slots) {
        return admission_code_status(QueueCode::SlotBudgetExceeded);
    }
    if (info.tokens_needed > cfg_.token_budget ||
        reserved_tokens_ > cfg_.token_budget - info.tokens_needed) {
        return admission_code_status(QueueCode::TokenBudgetExceeded);
    }
    if (info.context_tokens > cfg_.context_budget_tokens ||
        reserved_context_tokens_ >
            cfg_.context_budget_tokens - info.context_tokens) {
        return admission_code_status(QueueCode::ContextBudgetExceeded);
    }
    const MemoryBudget mb = compute_memory_budget(cfg_);
    if (mb.status != QueueCode::Ok) {
        return Status{mb.status, mb.reason};
    }
    if (info.memory_needed > mb.usable_for_requests_bytes ||
        reserved_memory_bytes_ >
            mb.usable_for_requests_bytes - info.memory_needed) {
        return admission_code_status(QueueCode::MemoryBudgetExceeded);
    }
    return Status{QueueCode::Ok, "OK"};
}

void RequestQueueScheduler::record_admission_failure(QueueCode code,
                                                     bool explicit_attempt) {
    if (explicit_attempt) {
        ++metrics_.admission_rejections;
    } else {
        ++metrics_.admissions_blocked;
    }
    switch (code) {
        case QueueCode::SlotBudgetExceeded:
            ++metrics_.rejected_slots;
            break;
        case QueueCode::TokenBudgetExceeded:
            ++metrics_.rejected_tokens;
            break;
        case QueueCode::ContextBudgetExceeded:
            ++metrics_.rejected_context;
            break;
        case QueueCode::MemoryBudgetExceeded:
            ++metrics_.rejected_memory;
            break;
        case QueueCode::MemoryUnknown:
            ++metrics_.rejected_memory_unknown;
            break;
        default:
            ++metrics_.rejected_other_admission;
            break;
    }
}

void RequestQueueScheduler::trim_history() {
    while (receipts_.size() > cfg_.max_history) {
        history_anchor_seq_ = receipts_.front().seq;
        history_anchor_sha256_ = receipts_.front().receipt_sha256;
        receipts_.erase(receipts_.begin());
        if (!events_.empty()) events_.erase(events_.begin());
        ++history_truncated_;
    }
}

void RequestQueueScheduler::log_event(EventKind kind, uint64_t request_id,
                                      Stage stage, QueueCode code,
                                      const std::string & reason,
                                      uint64_t now_ns) {
    const std::string clean_reason = sanitize_detail(reason);
    const uint64_t seq = ++event_seq_;

    EventRecord er;
    er.event_seq = seq;
    er.now_ns = now_ns;
    er.kind = kind;
    er.request_id = request_id;
    er.stage = stage;
    er.code = code;
    er.reason = clean_reason;
    events_.push_back(er);

    Receipt r;
    r.receipt_version = kReceiptVersion;
    r.seq = seq;
    r.now_ns = now_ns;
    r.kind = kind;
    r.request_id = request_id;
    r.stage = stage;
    r.code = code;
    r.reason = clean_reason;
    r.queue_depth = queued_count_;
    r.active_slots = active_slots_;
    r.reserved_tokens = reserved_tokens_;
    r.reserved_context_tokens = reserved_context_tokens_;
    r.reserved_memory_bytes = reserved_memory_bytes_;
    r.class_admissions = metrics_.class_admissions;
    r.config_sha256 = config_sha256_;
    r.prev_receipt_sha256 = last_receipt_sha256_;
    r.receipt_sha256 = request_receipt_sha256(r);
    receipts_.push_back(r);
    last_receipt_sha256_ = r.receipt_sha256;
    trim_history();
}

BackpressureLevel RequestQueueScheduler::current_backpressure() const noexcept {
    if (!config_valid_) return BackpressureLevel::None;
    if (queued_count_ >= cfg_.max_queue) return BackpressureLevel::Hard;
    if (queued_count_ >= cfg_.backpressure_soft_watermark) {
        return BackpressureLevel::Soft;
    }
    return BackpressureLevel::None;
}

Status RequestQueueScheduler::backpressure_status() const {
    if (!config_valid_) {
        return Status{QueueCode::InvalidConfig, config_error_};
    }
    switch (current_backpressure()) {
        case BackpressureLevel::None:
            return Status{QueueCode::Ok, "OK:backpressure-none"};
        case BackpressureLevel::Soft:
            return Status{QueueCode::BackpressureSoft,
                          queue_code_reason(QueueCode::BackpressureSoft)};
        case BackpressureLevel::Hard:
            return Status{QueueCode::BackpressureHard,
                          queue_code_reason(QueueCode::BackpressureHard)};
    }
    return Status{QueueCode::Ok, "OK:backpressure-none"};
}

bool RequestQueueScheduler::has_request(uint64_t id) const noexcept {
    return requests_.find(id) != requests_.end();
}

const RequestInfo * RequestQueueScheduler::request(uint64_t id) const noexcept {
    const auto it = requests_.find(id);
    return it == requests_.end() ? nullptr : &it->second;
}

SubmitResult RequestQueueScheduler::submit(const Request & req,
                                           uint64_t now_ns) {
    SubmitResult out;
    const Status gate = common_check(now_ns);
    if (!gate.ok()) {
        out.status = gate;
        out.queue_depth = queued_count_;
        out.backpressure = current_backpressure();
        return out;
    }

    auto reject = [&](const Status & st) -> SubmitResult {
        ++metrics_.submissions_rejected;
        switch (st.code) {
            case QueueCode::InvalidRequest:
                ++metrics_.rejected_invalid_request;
                break;
            case QueueCode::QueueFull:
                ++metrics_.rejected_queue_full;
                break;
            case QueueCode::DuplicateRequest:
                ++metrics_.rejected_duplicate;
                break;
            case QueueCode::DeadlineExpired:
                ++metrics_.rejected_deadline;
                break;
            case QueueCode::Cancelled:
                ++metrics_.rejected_cancelled;
                break;
            default:
                ++metrics_.rejected_other;
                break;
        }
        log_event(EventKind::SubmitRejected, req.id, Stage::Queued, st.code,
                  st.reason, now_ns);
        out.status = st;
        out.id = req.id;
        out.queue_depth = queued_count_;
        out.backpressure = current_backpressure();
        return out;
    };

    const uint64_t effective_arrival =
        req.arrival_ns != 0u ? req.arrival_ns : now_ns;
    const Status field_status = validate_request(req, now_ns, effective_arrival);
    if (!field_status.ok()) {
        return reject(field_status);
    }
    if (req.id != 0u && requests_.find(req.id) != requests_.end()) {
        return reject(Status{QueueCode::DuplicateRequest,
                             queue_code_reason(QueueCode::DuplicateRequest)});
    }
    if (queued_count_ >= cfg_.max_queue) {
        return reject(Status{QueueCode::QueueFull,
                             queue_code_reason(QueueCode::QueueFull)});
    }

    uint64_t effective_id = req.id;
    bool assigned_id = false;
    if (effective_id == 0u) {
        while (next_request_id_ != 0u &&
               requests_.find(next_request_id_) != requests_.end()) {
            ++next_request_id_;
        }
        if (next_request_id_ == 0u) {
            return reject(Status{QueueCode::Overflow,
                                 queue_code_reason(QueueCode::Overflow)});
        }
        effective_id = next_request_id_;
        ++next_request_id_; // wraps to 0 => future auto-id rejects Overflow
        assigned_id = true;
    }

    const uint64_t tokens_needed =
        sat_add(req.prompt_tokens, req.output_tokens);
    uint64_t context_effective = req.context_tokens;
    if (context_effective == 0u) {
        context_effective = tokens_needed;
    }
    const uint64_t kv_memory =
        req.memory_bytes != 0u
            ? req.memory_bytes
            : sat_mul(context_effective, cfg_.kv_bytes_per_token);
    const uint64_t memory_needed =
        sat_add(kv_memory, cfg_.compute_scratch_bytes_per_slot);

    RequestInfo info;
    info.id = effective_id;
    info.arrival_ns = effective_arrival;
    info.priority = req.priority;
    info.stage = Stage::Queued;
    info.prompt_tokens = req.prompt_tokens;
    info.output_tokens = req.output_tokens;
    info.context_tokens = static_cast<uint32_t>(context_effective);
    info.tokens_needed = tokens_needed;
    info.memory_bytes = kv_memory;
    info.memory_needed = memory_needed;
    info.deadline_ns = req.deadline_ns;
    info.cancel_at_ns = req.cancel_at_ns;
    info.prefix_key = req.prefix_key;
    info.shared_prefix_tokens = req.shared_prefix_tokens;
    if (req.prefix_key != 0u) {
        for (const auto & kv : requests_) {
            if (kv.second.id != effective_id &&
                kv.second.prefix_key == req.prefix_key) {
                info.prefix_hit = true;
                info.prefix_source_id = kv.second.id;
                break;
            }
        }
    }
    info.last_reason = "OK:queued";

    requests_.emplace(effective_id, info);
    ++queued_count_;
    if (queued_count_ > metrics_.max_queue_depth) {
        metrics_.max_queue_depth = queued_count_;
    }
    ++metrics_.submits_accepted;
    log_event(EventKind::Submit, effective_id, Stage::Queued, QueueCode::Ok,
              "OK:queued", now_ns);

    out.status = Status{QueueCode::Ok, "OK"};
    out.id = effective_id;
    out.queued = true;
    out.assigned_id = assigned_id;
    out.queue_depth = queued_count_;
    out.backpressure = current_backpressure();
    return out;
}

void RequestQueueScheduler::release_active_reservations(
        RequestInfo & info, uint64_t) {
    if (active_slots_ > 0u) --active_slots_;
    if (info.stage == Stage::Prefill) {
        if (prefill_count_ > 0u) --prefill_count_;
    } else if (info.stage == Stage::Decode) {
        if (decode_count_ > 0u) --decode_count_;
    }
    reserved_tokens_ = reserved_tokens_ >= info.reserved_tokens
        ? reserved_tokens_ - info.reserved_tokens
        : 0u;
    reserved_context_tokens_ =
        reserved_context_tokens_ >= info.reserved_context_tokens
            ? reserved_context_tokens_ - info.reserved_context_tokens
            : 0u;
    reserved_memory_bytes_ =
        reserved_memory_bytes_ >= info.reserved_memory_bytes
            ? reserved_memory_bytes_ - info.reserved_memory_bytes
            : 0u;
    metrics_.total_tokens_refunded += info.reserved_tokens;
    metrics_.total_context_tokens_refunded += info.reserved_context_tokens;
    metrics_.total_memory_bytes_refunded += info.reserved_memory_bytes;
    info.reserved_tokens = 0u;
    info.reserved_context_tokens = 0u;
    info.reserved_memory_bytes = 0u;
}

void RequestQueueScheduler::expire_or_cancel_due(uint64_t now_ns,
                                                 ScheduleResult & result) {
    for (auto & kv : requests_) {
        RequestInfo & info = kv.second;
        if (info.stage != Stage::Queued &&
            info.stage != Stage::Prefill &&
            info.stage != Stage::Decode) {
            continue;
        }
        if (info.deadline_ns != 0u && info.deadline_ns <= now_ns) {
            if (info.stage == Stage::Queued) {
                if (queued_count_ > 0u) --queued_count_;
                ++metrics_.deadline_expirations_queued;
            } else {
                release_active_reservations(info, now_ns);
                ++metrics_.deadline_expirations_active;
            }
            info.stage = Stage::Expired;
            info.finished_ns = now_ns;
            info.last_reason = queue_code_reason(QueueCode::DeadlineExpired);
            log_event(EventKind::DeadlineExpired, info.id, Stage::Expired,
                      QueueCode::DeadlineExpired, info.last_reason, now_ns);
            result.expired_ids.push_back(info.id);
            continue;
        }
        if (info.cancel_at_ns != 0u && info.cancel_at_ns <= now_ns) {
            if (info.stage == Stage::Queued) {
                if (queued_count_ > 0u) --queued_count_;
            } else {
                release_active_reservations(info, now_ns);
            }
            ++metrics_.auto_cancellations;
            info.stage = Stage::Cancelled;
            info.finished_ns = now_ns;
            info.last_reason = queue_code_reason(QueueCode::Cancelled);
            log_event(EventKind::AutoCancel, info.id, Stage::Cancelled,
                      QueueCode::Cancelled, info.last_reason, now_ns);
            result.auto_cancelled_ids.push_back(info.id);
        }
    }
}

std::vector<uint64_t> RequestQueueScheduler::ordered_waiting(
        uint64_t now_ns) const {
    std::vector<uint64_t> ids;
    ids.reserve(queued_count_);
    for (const auto & kv : requests_) {
        if (kv.second.stage == Stage::Queued) ids.push_back(kv.first);
    }

    auto wait_of = [&](const RequestInfo & info) -> uint64_t {
        return now_ns >= info.arrival_ns ? (now_ns - info.arrival_ns) : 0u;
    };
    auto age_boost_of = [&](const RequestInfo & info) -> uint64_t {
        if (cfg_.aging_interval_ns == 0u) return 0u;
        const uint64_t steps = wait_of(info) / cfg_.aging_interval_ns;
        const uint64_t boost = sat_mul(steps, cfg_.aging_step);
        return boost > cfg_.max_aging_boost ? cfg_.max_aging_boost : boost;
    };
    auto is_starved = [&](const RequestInfo & info) -> bool {
        return cfg_.starvation_threshold_ns != 0u &&
               wait_of(info) >= cfg_.starvation_threshold_ns;
    };
    auto deadline_before = [](uint64_t da, uint64_t db) -> bool {
        // Non-zero deadline sorts before "no deadline" (0 = infinity).
        if (da == db) return false;
        if (da == 0u) return false;
        if (db == 0u) return true;
        return da < db;
    };

    std::sort(ids.begin(), ids.end(), [&](uint64_t a, uint64_t b) {
        const RequestInfo & ra = requests_.find(a)->second;
        const RequestInfo & rb = requests_.find(b)->second;

        if (cfg_.policy == PolicyMode::ControlFcfs) {
            if (ra.arrival_ns != rb.arrival_ns) {
                return ra.arrival_ns < rb.arrival_ns;
            }
            return ra.id < rb.id;
        }
        if (cfg_.policy == PolicyMode::ControlStaticPriority) {
            const uint32_t rank_a = priority_rank(ra.priority);
            const uint32_t rank_b = priority_rank(rb.priority);
            if (rank_a != rank_b) return rank_a > rank_b;
            if (ra.arrival_ns != rb.arrival_ns) {
                return ra.arrival_ns < rb.arrival_ns;
            }
            return ra.id < rb.id;
        }

        // Guarded: hard aging/starvation override first.
        const bool sa = is_starved(ra);
        const bool sb = is_starved(rb);
        if (sa != sb) return sa;
        if (sa && sb) {
            const uint64_t wa = wait_of(ra);
            const uint64_t wb = wait_of(rb);
            if (wa != wb) return wa > wb;
            if (deadline_before(ra.deadline_ns, rb.deadline_ns)) return true;
            if (deadline_before(rb.deadline_ns, ra.deadline_ns)) return false;
            if (ra.arrival_ns != rb.arrival_ns) {
                return ra.arrival_ns < rb.arrival_ns;
            }
            return ra.id < rb.id;
        }

        // Weighted fair class share: lower served[c]/weight[c] first.
        const uint32_t ca = class_index(ra.priority);
        const uint32_t cb = class_index(rb.priority);
        if (ca != cb) {
            const uint64_t wa = priority_class_weight(cfg_, ra.priority);
            const uint64_t wb = priority_class_weight(cfg_, rb.priority);
            const uint64_t left = sat_mul(class_served_[ca], wb);
            const uint64_t right = sat_mul(class_served_[cb], wa);
            if (left != right) return left < right;
            return ca < cb;
        }

        const uint64_t ba = age_boost_of(ra);
        const uint64_t bb = age_boost_of(rb);
        if (ba != bb) return ba > bb;
        if (deadline_before(ra.deadline_ns, rb.deadline_ns)) return true;
        if (deadline_before(rb.deadline_ns, ra.deadline_ns)) return false;
        if (ra.arrival_ns != rb.arrival_ns) {
            return ra.arrival_ns < rb.arrival_ns;
        }
        return ra.id < rb.id;
    });
    return ids;
}

void RequestQueueScheduler::perform_admission(RequestInfo & info,
                                              uint64_t now_ns,
                                              AdmissionDecision & decision,
                                              bool from_schedule) {
    if (queued_count_ > 0u) --queued_count_;
    info.stage = Stage::Prefill;
    info.admitted_ns = now_ns;
    info.last_reason = "OK:admitted";
    info.reserved_tokens = info.tokens_needed;
    info.reserved_context_tokens = info.context_tokens;
    info.reserved_memory_bytes = info.memory_needed;

    ++active_slots_;
    ++prefill_count_;
    reserved_tokens_ += info.reserved_tokens;
    reserved_context_tokens_ += info.reserved_context_tokens;
    reserved_memory_bytes_ += info.reserved_memory_bytes;

    const uint32_t ci = class_index(info.priority);
    ++class_served_[ci];
    ++metrics_.class_admissions[ci];
    ++metrics_.admissions;
    metrics_.total_tokens_reserved += info.reserved_tokens;
    metrics_.total_context_tokens_reserved += info.reserved_context_tokens;
    metrics_.total_memory_bytes_reserved += info.reserved_memory_bytes;
    if (info.prefix_hit) ++metrics_.prefix_hint_hits;

    const uint64_t wait_ns =
        now_ns >= info.arrival_ns ? (now_ns - info.arrival_ns) : 0u;
    if (from_schedule && cfg_.policy == PolicyMode::Guarded &&
        cfg_.starvation_threshold_ns != 0u &&
        wait_ns >= cfg_.starvation_threshold_ns) {
        ++metrics_.starvation_override_selections;
    }

    if (active_slots_ > metrics_.peak_active_slots) {
        metrics_.peak_active_slots = active_slots_;
    }
    if (reserved_tokens_ > metrics_.peak_reserved_tokens) {
        metrics_.peak_reserved_tokens = reserved_tokens_;
    }
    if (reserved_context_tokens_ >
        metrics_.peak_reserved_context_tokens) {
        metrics_.peak_reserved_context_tokens = reserved_context_tokens_;
    }
    if (reserved_memory_bytes_ > metrics_.peak_reserved_memory_bytes) {
        metrics_.peak_reserved_memory_bytes = reserved_memory_bytes_;
    }

    decision.status = Status{QueueCode::Ok, "OK:admitted"};
    decision.admitted = true;
    decision.request_id = info.id;
    decision.stage = Stage::Prefill;
    decision.tokens_needed = info.reserved_tokens;
    decision.context_tokens_needed = info.reserved_context_tokens;
    decision.memory_bytes_needed = info.reserved_memory_bytes;
    decision.wait_ns = wait_ns;
    decision.prefix_hit = info.prefix_hit;

    log_event(EventKind::Admit, info.id, Stage::Prefill, QueueCode::Ok,
              "OK:admitted", now_ns);
}

AdmissionDecision RequestQueueScheduler::try_admit(uint64_t id,
                                                   uint64_t now_ns) {
    AdmissionDecision decision;
    decision.request_id = id;
    const Status gate = common_check(now_ns);
    if (!gate.ok()) {
        decision.status = gate;
        return decision;
    }
    ++metrics_.admission_attempts;
    auto it = requests_.find(id);
    if (it == requests_.end()) {
        ++metrics_.operation_rejections;
        decision.status = Status{QueueCode::NotFound,
                                 queue_code_reason(QueueCode::NotFound)};
        log_event(EventKind::OperationRejected, id, Stage::Queued,
                  decision.status.code, decision.status.reason, now_ns);
        return decision;
    }
    RequestInfo & info = it->second;
    if (info.stage != Stage::Queued) {
        ++metrics_.operation_rejections;
        decision.status.code = QueueCode::WrongStage;
        decision.status.reason =
            std::string(queue_code_reason(QueueCode::WrongStage)) +
            ":not-queued";
        decision.stage = info.stage;
        log_event(EventKind::OperationRejected, id, info.stage,
                  decision.status.code, decision.status.reason, now_ns);
        return decision;
    }
    if (info.deadline_ns != 0u && info.deadline_ns <= now_ns) {
        ++metrics_.operation_rejections;
        decision.status = Status{QueueCode::DeadlineExpired,
                                 queue_code_reason(QueueCode::DeadlineExpired)};
        log_event(EventKind::AdmitBlocked, id, Stage::Queued,
                  decision.status.code, decision.status.reason, now_ns);
        return decision;
    }
    if (info.cancel_at_ns != 0u && info.cancel_at_ns <= now_ns) {
        ++metrics_.operation_rejections;
        decision.status = Status{QueueCode::Cancelled,
                                 queue_code_reason(QueueCode::Cancelled)};
        log_event(EventKind::AdmitBlocked, id, Stage::Queued,
                  decision.status.code, decision.status.reason, now_ns);
        return decision;
    }
    const Status why = check_admission(info);
    if (!why.ok()) {
        record_admission_failure(why.code, true);
        ++metrics_.operation_rejections;
        decision.status = why;
        decision.stage = Stage::Queued;
        decision.tokens_needed = info.tokens_needed;
        decision.context_tokens_needed = info.context_tokens;
        decision.memory_bytes_needed = info.memory_needed;
        decision.wait_ns =
            now_ns >= info.arrival_ns ? (now_ns - info.arrival_ns) : 0u;
        log_event(EventKind::AdmitBlocked, id, Stage::Queued, why.code,
                  why.reason, now_ns);
        return decision;
    }
    perform_admission(info, now_ns, decision, false);
    return decision;
}

ScheduleResult RequestQueueScheduler::schedule(uint64_t now_ns) {
    ScheduleResult result;
    result.now_ns = now_ns;
    const Status gate = common_check(now_ns);
    if (!gate.ok()) {
        result.status = gate;
        result.queue_depth = queued_count_;
        result.active_slots = active_slots_;
        result.backpressure = current_backpressure();
        return result;
    }
    ++metrics_.schedules;
    result.status = Status{QueueCode::Ok, "OK"};

    expire_or_cancel_due(now_ns, result);

    while (queued_count_ > 0u) {
        if (active_slots_ >= cfg_.max_active_slots) {
            const std::vector<uint64_t> order = ordered_waiting(now_ns);
            const uint64_t rid = order.empty() ? 0u : order.front();
            const Status blocked{
                QueueCode::SlotBudgetExceeded,
                queue_code_reason(QueueCode::SlotBudgetExceeded)};
            result.blocked_status = blocked;
            result.blocked_request_id = rid;
            record_admission_failure(blocked.code, false);
            log_event(EventKind::AdmitBlocked, rid, Stage::Queued,
                      blocked.code, blocked.reason, now_ns);
            break;
        }
        const std::vector<uint64_t> order = ordered_waiting(now_ns);
        if (order.empty()) break;
        bool admitted = false;
        bool have_failure = false;
        Status first_failure;
        uint64_t first_failure_id = 0u;
        for (uint64_t id : order) {
            auto it = requests_.find(id);
            if (it == requests_.end()) continue;
            RequestInfo & info = it->second;
            if (info.stage != Stage::Queued) continue;
            const Status why = check_admission(info);
            if (!why.ok()) {
                if (!have_failure) {
                    have_failure = true;
                    first_failure = why;
                    first_failure_id = id;
                }
                continue;
            }
            AdmissionDecision decision;
            perform_admission(info, now_ns, decision, true);
            result.admissions.push_back(decision);
            admitted = true;
            break;
        }
        if (admitted) continue;
        if (have_failure) {
            result.blocked_status = first_failure;
            result.blocked_request_id = first_failure_id;
            record_admission_failure(first_failure.code, false);
            log_event(EventKind::AdmitBlocked, first_failure_id,
                      Stage::Queued, first_failure.code,
                      first_failure.reason, now_ns);
        }
        break;
    }

    result.queue_depth = queued_count_;
    result.active_slots = active_slots_;
    result.backpressure = current_backpressure();
    if (result.backpressure == BackpressureLevel::Soft) {
        ++metrics_.backpressure_soft_observations;
    } else if (result.backpressure == BackpressureLevel::Hard) {
        ++metrics_.backpressure_hard_observations;
    }
    if (result.blocked_status.ok()) {
        log_event(EventKind::Schedule, 0u, Stage::Queued, QueueCode::Ok, "OK",
                  now_ns);
    } else {
        log_event(EventKind::Schedule, 0u, Stage::Queued,
                  result.blocked_status.code, result.blocked_status.reason,
                  now_ns);
    }
    return result;
}

Status RequestQueueScheduler::finish_prefill(uint64_t id, uint64_t now_ns) {
    const Status gate = common_check(now_ns);
    if (!gate.ok()) return gate;
    auto it = requests_.find(id);
    if (it == requests_.end()) {
        ++metrics_.operation_rejections;
        const Status st{QueueCode::NotFound,
                        queue_code_reason(QueueCode::NotFound)};
        log_event(EventKind::OperationRejected, id, Stage::Queued, st.code,
                  st.reason, now_ns);
        return st;
    }
    RequestInfo & info = it->second;
    if (info.stage != Stage::Prefill) {
        ++metrics_.operation_rejections;
        const Status st{
            QueueCode::WrongStage,
            std::string(queue_code_reason(QueueCode::WrongStage)) +
                ":expected-prefill"};
        log_event(EventKind::OperationRejected, id, info.stage, st.code,
                  st.reason, now_ns);
        return st;
    }
    if (prefill_count_ > 0u) --prefill_count_;
    ++decode_count_;
    info.stage = Stage::Decode;
    info.last_reason = "OK:decode";
    ++metrics_.prefill_transitions;
    log_event(EventKind::StageDecode, id, Stage::Decode, QueueCode::Ok,
              "OK:decode", now_ns);
    return Status{QueueCode::Ok, "OK:decode"};
}

Status RequestQueueScheduler::complete_request(uint64_t id, uint64_t now_ns) {
    const Status gate = common_check(now_ns);
    if (!gate.ok()) return gate;
    auto it = requests_.find(id);
    if (it == requests_.end()) {
        ++metrics_.operation_rejections;
        const Status st{QueueCode::NotFound,
                        queue_code_reason(QueueCode::NotFound)};
        log_event(EventKind::OperationRejected, id, Stage::Queued, st.code,
                  st.reason, now_ns);
        return st;
    }
    RequestInfo & info = it->second;
    if (info.stage != Stage::Prefill && info.stage != Stage::Decode) {
        ++metrics_.operation_rejections;
        const Status st{
            QueueCode::WrongStage,
            std::string(queue_code_reason(QueueCode::WrongStage)) +
                ":expected-active"};
        log_event(EventKind::OperationRejected, id, info.stage, st.code,
                  st.reason, now_ns);
        return st;
    }
    release_active_reservations(info, now_ns);
    info.stage = Stage::Completed;
    info.finished_ns = now_ns;
    info.last_reason = "OK:completed";
    ++metrics_.completions;
    log_event(EventKind::Complete, id, Stage::Completed, QueueCode::Ok,
              "OK:completed", now_ns);
    return Status{QueueCode::Ok, "OK:completed"};
}

Status RequestQueueScheduler::cancel_request(uint64_t id,
                                             const std::string & reason,
                                             uint64_t now_ns) {
    const Status gate = common_check(now_ns);
    if (!gate.ok()) return gate;
    auto it = requests_.find(id);
    if (it == requests_.end()) {
        ++metrics_.operation_rejections;
        const Status st{QueueCode::NotFound,
                        queue_code_reason(QueueCode::NotFound)};
        log_event(EventKind::OperationRejected, id, Stage::Queued, st.code,
                  st.reason, now_ns);
        return st;
    }
    RequestInfo & info = it->second;
    if (stage_is_terminal(info.stage)) {
        ++metrics_.operation_rejections;
        const Status st{
            QueueCode::WrongStage,
            std::string(queue_code_reason(QueueCode::WrongStage)) +
                ":request-already-terminal"};
        log_event(EventKind::OperationRejected, id, info.stage, st.code,
                  st.reason, now_ns);
        return st;
    }
    const std::string clean_reason = sanitize_detail(reason);
    const std::string full_reason = "OK:cancelled:" + clean_reason;
    if (info.stage == Stage::Queued) {
        if (queued_count_ > 0u) --queued_count_;
        ++metrics_.cancellations_queued;
    } else {
        release_active_reservations(info, now_ns);
        ++metrics_.cancellations_active;
    }
    info.stage = Stage::Cancelled;
    info.finished_ns = now_ns;
    info.last_reason = full_reason;
    log_event(EventKind::Cancel, id, Stage::Cancelled, QueueCode::Ok,
              full_reason, now_ns);
    return Status{QueueCode::Ok, full_reason};
}

Status RequestQueueScheduler::latch_tamper_internal(const std::string & detail,
                                                    uint64_t) {
    tampered_ = true;
    tamper_reason_ = sanitize_detail(detail);
    ++metrics_.tamper_detections;
    return Status{QueueCode::Ok, "OK:tamper-latched"};
}

Status RequestQueueScheduler::latch_tamper(const std::string & reason,
                                           uint64_t now_ns) {
    if (!config_valid_) {
        return Status{QueueCode::InvalidConfig, config_error_};
    }
    if (tampered_) {
        ++metrics_.tamper_ops_rejected;
        return Status{QueueCode::Tampered,
                      queue_code_reason(QueueCode::Tampered)};
    }
    if (now_ns > kHardMaxTimeNs) {
        ++metrics_.timestamp_rejections;
        return Status{QueueCode::InvalidTimestamp,
                      queue_code_reason(QueueCode::InvalidTimestamp)};
    }
    if (now_ns < last_now_ns_) {
        ++metrics_.timestamp_rejections;
        return Status{QueueCode::TimestampRegression,
                      queue_code_reason(QueueCode::TimestampRegression)};
    }
    last_now_ns_ = now_ns;
    latch_tamper_internal(reason, now_ns);
    return Status{QueueCode::Ok, "OK:tamper-latched"};
}

Status RequestQueueScheduler::verify_integrity() {
    if (!config_valid_) {
        return Status{QueueCode::InvalidConfig, config_error_};
    }
    if (tampered_) {
        ++metrics_.tamper_ops_rejected;
        return Status{QueueCode::Tampered,
                      queue_code_reason(QueueCode::Tampered)};
    }

    auto fail = [&](const char * detail) -> Status {
        latch_tamper_internal(detail, last_now_ns_);
        return Status{QueueCode::Tampered,
                      queue_code_reason(QueueCode::Tampered)};
    };

    if (config_sha256_ !=
        cyber_llama::request_queue::config_sha256(cfg_)) {
        return fail("config_sha_mismatch");
    }
    if (receipts_.size() != events_.size()) {
        return fail("history_size_mismatch");
    }
    if (history_truncated_ == 0u) {
        if (history_anchor_seq_ != 0u ||
            history_anchor_sha256_ != std::string(kGenesisReceiptSha256)) {
            return fail("history_anchor_mismatch");
        }
    } else {
        if (history_anchor_seq_ != history_truncated_) {
            return fail("history_anchor_seq_mismatch");
        }
        if (!is_sha256_hex(history_anchor_sha256_)) {
            return fail("history_anchor_hash_invalid");
        }
    }
    if (event_seq_ !=
        static_cast<uint64_t>(receipts_.size()) + history_truncated_) {
        return fail("event_seq_mismatch");
    }

    std::string expected_prev =
        history_truncated_ > 0u
            ? history_anchor_sha256_
            : std::string(kGenesisReceiptSha256);
    uint64_t expected_seq = history_truncated_ + 1u;
    uint64_t prev_now = 0u;
    bool have_prev_now = false;
    for (size_t i = 0; i < receipts_.size(); ++i) {
        const Receipt & r = receipts_[i];
        if (r.receipt_version != kReceiptVersion) {
            return fail("receipt_version_mismatch");
        }
        if (r.seq != expected_seq) return fail("receipt_seq_mismatch");
        if (r.config_sha256 != config_sha256_) {
            return fail("receipt_config_mismatch");
        }
        if (r.prev_receipt_sha256 != expected_prev) {
            return fail("receipt_link_mismatch");
        }
        if (!verify_receipt_sha256(r)) {
            return fail("receipt_hash_mismatch");
        }
        if (have_prev_now && r.now_ns < prev_now) {
            return fail("receipt_time_regression");
        }
        const EventRecord & e = events_[i];
        if (e.event_seq != r.seq || e.now_ns != r.now_ns ||
            e.kind != r.kind || e.request_id != r.request_id ||
            e.stage != r.stage || e.code != r.code ||
            e.reason != r.reason) {
            return fail("event_receipt_mismatch");
        }
        expected_prev = r.receipt_sha256;
        prev_now = r.now_ns;
        have_prev_now = true;
        ++expected_seq;
    }
    if (last_receipt_sha256_ != expected_prev) {
        return fail("last_receipt_mismatch");
    }

    uint64_t q = 0u, a = 0u, p = 0u, d = 0u;
    uint64_t rt = 0u, rc = 0u, rm = 0u;
    for (const auto & kv : requests_) {
        const RequestInfo & info = kv.second;
        if (info.id != kv.first) return fail("request_id_mismatch");
        if (info.stage == Stage::Queued) {
            ++q;
            if (info.reserved_tokens != 0u ||
                info.reserved_context_tokens != 0u ||
                info.reserved_memory_bytes != 0u) {
                return fail("queued_reservation_leak");
            }
        } else if (info.stage == Stage::Prefill) {
            ++a;
            ++p;
            rt = sat_add(rt, info.reserved_tokens);
            rc = sat_add(rc, info.reserved_context_tokens);
            rm = sat_add(rm, info.reserved_memory_bytes);
        } else if (info.stage == Stage::Decode) {
            ++a;
            ++d;
            rt = sat_add(rt, info.reserved_tokens);
            rc = sat_add(rc, info.reserved_context_tokens);
            rm = sat_add(rm, info.reserved_memory_bytes);
        } else {
            if (info.reserved_tokens != 0u ||
                info.reserved_context_tokens != 0u ||
                info.reserved_memory_bytes != 0u) {
                return fail("terminal_reservation_leak");
            }
        }
    }
    if (q != queued_count_ || a != active_slots_ || p != prefill_count_ ||
        d != decode_count_) {
        return fail("gauge_mismatch");
    }
    if (rt != reserved_tokens_ || rc != reserved_context_tokens_ ||
        rm != reserved_memory_bytes_) {
        return fail("reservation_mismatch");
    }
    if (queued_count_ > cfg_.max_queue ||
        active_slots_ > cfg_.max_active_slots) {
        return fail("bound_mismatch");
    }
    if (reserved_tokens_ > cfg_.token_budget ||
        reserved_context_tokens_ > cfg_.context_budget_tokens) {
        return fail("budget_mismatch");
    }
    const MemoryBudget mb = compute_memory_budget(cfg_);
    if (mb.status == QueueCode::Ok) {
        if (reserved_memory_bytes_ > mb.usable_for_requests_bytes) {
            return fail("memory_budget_mismatch");
        }
    } else if (mb.status == QueueCode::MemoryUnknown) {
        if (reserved_memory_bytes_ != 0u) {
            return fail("memory_unknown_reservation");
        }
    } else {
        return fail("config_budget_mismatch");
    }
    return Status{QueueCode::Ok, "OK"};
}

} // namespace request_queue
} // namespace cyber_llama
