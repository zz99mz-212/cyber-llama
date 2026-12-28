// SPDX-License-Identifier: MIT
// Provenance-Declaration: cyber-llama fork addition (commit 128a487c7, module draft_speculator; rights MIT-llama-fork; base LICENSE MIT, NOTICE.cyber.md).
// Origin: standard-engineering.
// Clean-room: authored for cyber-llama from published algorithms, standard mathematics, public specifications and concept-level design notes; no third-party or sibling-repository code copied (NOTICE.cyber.md section 2).
// Provenance note: author declaration observed on disk; not an independent legal attestation.
// Deterministic draft-model speculation scheduler prototype (clean-room,
// R182). Classical CPU only; no quantum claim. See the header for the contract.

#include "cyber_llama/draft_speculator.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>
#include <utility>

namespace cyber_llama {
namespace draft_speculator {
namespace {

// ---------------------------------------------------------------------------
// SHA-256 (FIPS 180-4), self-contained
// ---------------------------------------------------------------------------

constexpr uint32_t kSha256K[64] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu,
    0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u, 0xd807aa98u, 0x12835b01u,
    0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u,
    0xc19bf174u, 0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu,
    0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau, 0x983e5152u,
    0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u,
    0x06ca6351u, 0x14292967u, 0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu,
    0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u,
    0xd6990624u, 0xf40e3585u, 0x106aa070u, 0x19a4c116u, 0x1e376c08u,
    0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu,
    0x682e6ff3u, 0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
    0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u,
};

uint32_t rotr32(uint32_t value, int bits) noexcept {
    return (value >> bits) | (value << (32 - bits));
}

void sha256_compress(uint32_t state[8], const uint8_t block[64]) noexcept {
    uint32_t w[64];
    for (int i = 0; i < 16; ++i) {
        const std::size_t base = static_cast<std::size_t>(i) * 4u;
        w[i] = (static_cast<uint32_t>(block[base]) << 24) |
               (static_cast<uint32_t>(block[base + 1u]) << 16) |
               (static_cast<uint32_t>(block[base + 2u]) << 8) |
               static_cast<uint32_t>(block[base + 3u]);
    }
    for (int i = 16; i < 64; ++i) {
        const uint32_t s0 =
            rotr32(w[i - 15], 7) ^ rotr32(w[i - 15], 18) ^ (w[i - 15] >> 3);
        const uint32_t s1 =
            rotr32(w[i - 2], 17) ^ rotr32(w[i - 2], 19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint32_t a = state[0];
    uint32_t b = state[1];
    uint32_t c = state[2];
    uint32_t d = state[3];
    uint32_t e = state[4];
    uint32_t f = state[5];
    uint32_t g = state[6];
    uint32_t h = state[7];
    for (int i = 0; i < 64; ++i) {
        const uint32_t s1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
        const uint32_t ch = (e & f) ^ (~e & g);
        const uint32_t t1 = h + s1 + ch + kSha256K[i] + w[i];
        const uint32_t s0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
        const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        const uint32_t t2 = s0 + maj;
        h = g;
        g = f;
        f = e;
        e = d + t1;
        d = c;
        c = b;
        b = a;
        a = t1 + t2;
    }
    state[0] += a;
    state[1] += b;
    state[2] += c;
    state[3] += d;
    state[4] += e;
    state[5] += f;
    state[6] += g;
    state[7] += h;
}

std::string sha256_impl(std::string_view data) {
    uint32_t state[8] = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
                        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};
    std::size_t offset = 0u;
    while (offset + 64u <= data.size()) {
        sha256_compress(
            state, reinterpret_cast<const uint8_t *>(data.data() + offset));
        offset += 64u;
    }
    std::array<uint8_t, 128> tail{};
    const std::size_t remaining = data.size() - offset;
    if (remaining > 0u) {
        std::memcpy(tail.data(), data.data() + offset, remaining);
    }
    tail[remaining] = 0x80u;
    const std::size_t total = remaining < 56u ? 64u : 128u;
    const uint64_t bits = static_cast<uint64_t>(data.size()) * 8u;
    for (std::size_t i = 0u; i < 8u; ++i) {
        tail[total - 1u - i] = static_cast<uint8_t>(bits >> (8u * i));
    }
    sha256_compress(state, tail.data());
    if (total == 128u) {
        sha256_compress(state, tail.data() + 64u);
    }
    static constexpr char kHex[] = "0123456789abcdef";
    std::string out;
    out.reserve(64u);
    for (uint32_t word : state) {
        for (int shift = 28; shift >= 0; shift -= 4) {
            out.push_back(kHex[(word >> shift) & 0xfu]);
        }
    }
    return out;
}

// ---------------------------------------------------------------------------
// Small helpers
// ---------------------------------------------------------------------------

bool finite_nonnegative(double value) noexcept {
    return std::isfinite(value) && value >= 0.0;
}

uint64_t milli_units(double value) noexcept {
    if (!finite_nonnegative(value)) return 0u;
    const double scaled = value * 1000.0;
    if (scaled >= static_cast<double>(std::numeric_limits<uint64_t>::max())) {
        return std::numeric_limits<uint64_t>::max();
    }
    return static_cast<uint64_t>(std::llround(scaled));
}

void add_saturating(uint64_t * value, uint64_t increment) noexcept {
    const uint64_t limit = std::numeric_limits<uint64_t>::max();
    if (increment > limit - *value) {
        *value = limit;
    } else {
        *value += increment;
    }
}

// True when used + need would exceed a non-zero limit (overflow safe).
bool would_exceed(uint64_t used, uint64_t need, uint64_t limit) noexcept {
    if (limit == 0u) return false;
    return used > limit || need > limit - used;
}

std::string token_list(const std::vector<Token> & tokens) {
    std::string out;
    for (std::size_t i = 0u; i < tokens.size(); ++i) {
        if (i != 0u) out.push_back(',');
        out += std::to_string(tokens[i]);
    }
    return out;
}

std::string status_with_detail(const char * prefix, Status status,
                               std::string_view detail) {
    std::string out(prefix);
    out += status_token(status);
    if (!detail.empty()) {
        out.push_back(':');
        out += detail;
    }
    return out;
}

} // namespace

// ---------------------------------------------------------------------------
// Scope
// ---------------------------------------------------------------------------

const char * execution_class() noexcept { return "classical-cpu-deterministic"; }

const char * scope_note() noexcept {
    return "clean-room speculative-decoding scheduler prototype; synthetic "
           "test fixtures; scalar CPU only; no quantum or physical claim";
}

// ---------------------------------------------------------------------------
// Status
// ---------------------------------------------------------------------------

const char * status_name(Status status) noexcept {
    switch (status) {
        case Status::Ok: return "Ok";
        case Status::OkDraftDisabled: return "OkDraftDisabled";
        case Status::OkNoSpeedup: return "OkNoSpeedup";
        case Status::NoDataAbsent: return "NoDataAbsent";
        case Status::NoDataEmpty: return "NoDataEmpty";
        case Status::NoDataInvalidConfig: return "NoDataInvalidConfig";
        case Status::NoDataInvalidModel: return "NoDataInvalidModel";
        case Status::NoDataBudget: return "NoDataBudget";
        case Status::NoDataTimeout: return "NoDataTimeout";
        case Status::NoDataCancelled: return "NoDataCancelled";
        case Status::NoDataNonFinite: return "NoDataNonFinite";
        case Status::NoDataLimit: return "NoDataLimit";
        case Status::RedMismatch: return "RedMismatch";
        case Status::RedInvariant: return "RedInvariant";
        case Status::RedTamper: return "RedTamper";
        case Status::RedReceipt: return "RedReceipt";
    }
    return "Unknown";
}

const char * status_token(Status status) noexcept {
    switch (status) {
        case Status::Ok: return "OK";
        case Status::OkDraftDisabled: return "OK:draft-disabled";
        case Status::OkNoSpeedup: return "OK:no-speedup";
        case Status::NoDataAbsent: return "NODATA:absent";
        case Status::NoDataEmpty: return "NODATA:empty";
        case Status::NoDataInvalidConfig: return "NODATA:invalid-config";
        case Status::NoDataInvalidModel: return "NODATA:invalid-model";
        case Status::NoDataBudget: return "NODATA:budget";
        case Status::NoDataTimeout: return "NODATA:timeout";
        case Status::NoDataCancelled: return "NODATA:cancelled";
        case Status::NoDataNonFinite: return "NODATA:nonfinite";
        case Status::NoDataLimit: return "NODATA:limit";
        case Status::RedMismatch: return "RED:mismatch";
        case Status::RedInvariant: return "RED:invariant";
        case Status::RedTamper: return "RED:tamper";
        case Status::RedReceipt: return "RED:receipt";
    }
    return "NODATA:unknown";
}

bool status_is_ok(Status status) noexcept { return static_cast<int>(status) >= 0; }

bool status_is_nodata(Status status) noexcept {
    switch (status) {
        case Status::NoDataAbsent:
        case Status::NoDataEmpty:
        case Status::NoDataInvalidConfig:
        case Status::NoDataInvalidModel:
        case Status::NoDataBudget:
        case Status::NoDataTimeout:
        case Status::NoDataCancelled:
        case Status::NoDataNonFinite:
        case Status::NoDataLimit:
            return true;
        default:
            return false;
    }
}

bool status_is_red(Status status) noexcept {
    switch (status) {
        case Status::RedMismatch:
        case Status::RedInvariant:
        case Status::RedTamper:
        case Status::RedReceipt:
            return true;
        default:
            return false;
    }
}

// ---------------------------------------------------------------------------
// Cost / config
// ---------------------------------------------------------------------------

double CostModel::for_draft(std::size_t draft_len) const noexcept {
    const double len = static_cast<double>(draft_len);
    return draft_cost_per_token * len + verify_base_cost +
           verify_cost_per_position * (len + 1.0);
}

double CostModel::for_ar() const noexcept {
    return verify_base_cost + verify_cost_per_position;
}

bool CostModel::is_finite() const noexcept {
    return finite_nonnegative(draft_cost_per_token) &&
           finite_nonnegative(verify_base_cost) &&
           finite_nonnegative(verify_cost_per_position);
}

Status validate_config(const SpeculatorConfig & config, std::string * reason) {
    auto fail = [reason](Status status, const char * detail) {
        if (reason != nullptr) *reason = detail;
        return status;
    };
    if (!config.cost.is_finite()) {
        return fail(Status::NoDataNonFinite, "nonfinite:cost");
    }
    if (!std::isfinite(config.aimd_increase_threshold) ||
        !std::isfinite(config.aimd_decrease_threshold) ||
        !std::isfinite(config.aimd_decrease_factor)) {
        return fail(Status::NoDataNonFinite, "nonfinite:aimd");
    }
    if (config.max_draft_len > kMaxDraftLen) {
        return fail(Status::NoDataInvalidConfig, "invalid-config:max-draft-len");
    }
    if (config.min_draft_len > config.max_draft_len) {
        return fail(Status::NoDataInvalidConfig, "invalid-config:min-gt-max");
    }
    if (config.initial_draft_len < config.min_draft_len ||
        config.initial_draft_len > config.max_draft_len) {
        return fail(Status::NoDataInvalidConfig, "invalid-config:initial");
    }
    if (config.draft_window == 0u || config.draft_window > 4096u) {
        return fail(Status::NoDataInvalidConfig, "invalid-config:window");
    }
    if (config.aimd_increase_threshold < 0.0 ||
        config.aimd_increase_threshold > 1.0 ||
        config.aimd_decrease_threshold < 0.0 ||
        config.aimd_decrease_threshold > 1.0 ||
        config.aimd_increase_threshold < config.aimd_decrease_threshold) {
        return fail(Status::NoDataInvalidConfig, "invalid-config:thresholds");
    }
    if (!(config.aimd_decrease_factor > 0.0 &&
          config.aimd_decrease_factor < 1.0)) {
        return fail(Status::NoDataInvalidConfig, "invalid-config:decrease");
    }
    if (config.mode != AcceptMode::Greedy &&
        config.mode != AcceptMode::Categorical) {
        return fail(Status::NoDataInvalidConfig, "invalid-config:mode");
    }
    if (reason != nullptr) reason->clear();
    return Status::Ok;
}

// ---------------------------------------------------------------------------
// Counters
// ---------------------------------------------------------------------------

double Counters::acceptance_rate() const noexcept {
    const uint64_t total = draft_tokens_accepted + draft_tokens_rejected;
    if (total == 0u) return 0.0;
    return static_cast<double>(draft_tokens_accepted) /
           static_cast<double>(total);
}

// ---------------------------------------------------------------------------
// Token log
// ---------------------------------------------------------------------------

TokenLog::TokenLog(std::size_t max_tokens) noexcept
    : max_tokens_(max_tokens == 0u ? 0u : max_tokens) {}

TokenSpan TokenLog::span() const noexcept {
    return TokenSpan{tokens_.data(), committed_};
}

Token TokenLog::at(std::size_t index) const noexcept {
    if (index >= committed_) return kNoToken;
    return tokens_[index];
}

bool TokenLog::append(Token token) {
    const std::size_t index = committed_ + scratch_used_;
    if (index >= max_tokens_) return false;
    if (index < tokens_.size()) {
        tokens_[index] = token;
    } else {
        tokens_.push_back(token);
    }
    ++scratch_used_;
    return true;
}

bool TokenLog::commit(std::size_t count) noexcept {
    if (count > scratch_used_) return false;
    committed_ += count;
    scratch_used_ -= count;
    return true;
}

void TokenLog::discard_scratch() noexcept { scratch_used_ = 0u; }

bool TokenLog::rollback(const RollbackDescriptor & descriptor) noexcept {
    if (!descriptor.valid()) return false;
    if (descriptor.mark > committed_) return false;
    const std::size_t available =
        (committed_ - descriptor.mark) + scratch_used_;
    if (descriptor.proposed != available) return false;
    if (descriptor.accepted > available) return false;
    const std::size_t keep = descriptor.mark + descriptor.accepted;
    if (keep > tokens_.size()) return false;
    committed_ = keep;
    scratch_used_ = 0u;
    return true;
}

std::string TokenLog::sha256() const {
    std::string bytes;
    bytes.reserve(committed_ * 4u + 8u);
    for (std::size_t i = 0u; i < committed_; ++i) {
        const uint32_t word = static_cast<uint32_t>(tokens_[i]);
        for (int shift = 0; shift < 32; shift += 8) {
            bytes.push_back(static_cast<char>((word >> shift) & 0xffu));
        }
    }
    const uint64_t count = committed_;
    for (int shift = 0; shift < 64; shift += 8) {
        bytes.push_back(static_cast<char>((count >> shift) & 0xffu));
    }
    return sha256_impl(bytes);
}

// ---------------------------------------------------------------------------
// Receipts
// ---------------------------------------------------------------------------

bool is_hex_sha256(std::string_view value) noexcept {
    if (value.size() != kSha256HexBytes) return false;
    for (char c : value) {
        const bool digit = c >= '0' && c <= '9';
        const bool lower = c >= 'a' && c <= 'f';
        if (!digit && !lower) return false;
    }
    return true;
}

std::string sha256_hex(std::string_view data) { return sha256_impl(data); }

std::string receipt_genesis_sha256() {
    return sha256_impl(kReceiptGenesisLabel);
}

std::string canonical_receipt_preimage(const Receipt & receipt) {
    std::string out;
    out += "schema=";
    out += kSchemaId;
    out += "\nseq=";
    out += std::to_string(receipt.seq);
    out += "\nstep=";
    out += std::to_string(receipt.step);
    out += "\ndraft_len=";
    out += std::to_string(receipt.draft_len);
    out += "\nproposed=";
    out += std::to_string(receipt.proposed);
    out += "\naccepted=";
    out += std::to_string(receipt.accepted);
    out += "\nrejected=";
    out += std::to_string(receipt.rejected);
    out += "\ntarget_evals=";
    out += std::to_string(receipt.target_evals);
    out += "\ntarget_positions=";
    out += std::to_string(receipt.target_positions);
    out += "\nemitted=";
    out += token_list(receipt.emitted);
    out += "\nprev=";
    out += receipt.prev_receipt_sha256;
    return out;
}

std::string receipt_json(const Receipt & receipt) {
    std::string out = "{\"schema\":\"";
    out += kSchemaId;
    out += "\",\"seq\":";
    out += std::to_string(receipt.seq);
    out += ",\"step\":";
    out += std::to_string(receipt.step);
    out += ",\"draft_len\":";
    out += std::to_string(receipt.draft_len);
    out += ",\"proposed\":";
    out += std::to_string(receipt.proposed);
    out += ",\"accepted\":";
    out += std::to_string(receipt.accepted);
    out += ",\"rejected\":";
    out += std::to_string(receipt.rejected);
    out += ",\"target_evals\":";
    out += std::to_string(receipt.target_evals);
    out += ",\"target_positions\":";
    out += std::to_string(receipt.target_positions);
    out += ",\"emitted\":[";
    out += token_list(receipt.emitted);
    out += "],\"prev_sha256\":\"";
    out += receipt.prev_receipt_sha256;
    out += "\",\"receipt_sha256\":\"";
    out += receipt.receipt_sha256;
    out += "\"}";
    return out;
}

std::string compute_receipt_sha256(const Receipt & receipt) {
    return sha256_impl(canonical_receipt_preimage(receipt));
}

bool ReceiptVerifyReport::ok() const noexcept { return status_is_ok(status); }
bool ReceiptVerifyReport::red() const noexcept { return status_is_red(status); }
bool ReceiptVerifyReport::nodata() const noexcept {
    return status_is_nodata(status);
}

ReceiptVerifyReport verify_receipt_chain(
    const std::vector<Receipt> & receipts, std::string_view expected_head) {
    ReceiptVerifyReport report;
    if (receipts.empty()) {
        report.status = Status::NoDataEmpty;
        report.reason = "NODATA:empty";
        return report;
    }
    std::string expected_prev = receipt_genesis_sha256();
    for (std::size_t i = 0u; i < receipts.size(); ++i) {
        const Receipt & row = receipts[i];
        if (row.seq != i) {
            report.status = Status::RedReceipt;
            report.reason = "RED:receipt";
            report.detail = "seq:" + std::to_string(i);
            return report;
        }
        if (row.prev_receipt_sha256 != expected_prev) {
            report.status = Status::RedReceipt;
            report.reason = "RED:receipt";
            report.detail = "prev-link:" + std::to_string(i);
            return report;
        }
        if (!is_hex_sha256(row.receipt_sha256) ||
            row.receipt_sha256 != compute_receipt_sha256(row)) {
            report.status = Status::RedTamper;
            report.reason = "RED:tamper";
            report.detail = "digest:" + std::to_string(i);
            return report;
        }
        expected_prev = row.receipt_sha256;
    }
    report.status = Status::Ok;
    report.reason = "OK";
    report.rows = receipts.size();
    report.head_sha256 = expected_prev;
    if (!expected_head.empty() && expected_head != report.head_sha256) {
        report.status = Status::RedReceipt;
        report.reason = "RED:receipt";
        report.detail = "head-mismatch";
    }
    return report;
}

// ---------------------------------------------------------------------------
// Sampler
// ---------------------------------------------------------------------------

SplitMix64Sampler::SplitMix64Sampler(uint64_t seed) noexcept : state_(seed) {}

uint64_t SplitMix64Sampler::next_u64() noexcept {
    uint64_t z = (state_ += 0x9e3779b97f4a7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}

bool SplitMix64Sampler::next_uniform(double * out) {
    if (out == nullptr) return false;
    *out = static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0);
    return true;
}

bool normalize_weights(std::vector<double> * weights) {
    if (weights == nullptr || weights->empty()) return false;
    double sum = 0.0;
    for (double & weight : *weights) {
        if (!std::isfinite(weight) || weight < 0.0) return false;
        sum += weight;
    }
    if (!std::isfinite(sum) || sum <= 0.0) return false;
    for (double & weight : *weights) weight /= sum;
    return true;
}

bool choose_weighted(TokenSampler & sampler,
                     const std::vector<double> & weights, std::size_t * out) {
    if (out == nullptr || weights.empty()) return false;
    double uniform = 0.0;
    if (!sampler.next_uniform(&uniform)) return false;
    if (!std::isfinite(uniform)) return false;
    if (uniform < 0.0) uniform = 0.0;
    if (uniform >= 1.0) uniform = std::nextafter(1.0, 0.0);
    double cumulative = 0.0;
    for (std::size_t i = 0u; i < weights.size(); ++i) {
        if (!std::isfinite(weights[i]) || weights[i] < 0.0) return false;
        cumulative += weights[i];
        if (uniform < cumulative) {
            *out = i;
            return true;
        }
    }
    *out = weights.size() - 1u;
    return true;
}

// ---------------------------------------------------------------------------
// Speculator
// ---------------------------------------------------------------------------

Speculator::Speculator(SpeculatorConfig config)
    : config_(config), draft_len_(config.initial_draft_len) {}

Status Speculator::configure(const SpeculatorConfig & config,
                             std::string * reason) {
    if (counters_.steps != 0u) {
        if (reason != nullptr) *reason = "invalid-config:already-used";
        return Status::NoDataInvalidConfig;
    }
    const Status status = validate_config(config, reason);
    if (!status_is_ok(status)) return status;
    config_ = config;
    draft_len_ = config.initial_draft_len;
    window_.clear();
    window_sum_ = 0u;
    return Status::Ok;
}

std::string Speculator::head_receipt_sha256() const {
    if (receipts_.empty()) return receipt_genesis_sha256();
    return receipts_.back().receipt_sha256;
}

Status Speculator::precheck(const StepInput & input,
                            std::string * reason) const {
    if (input.target == nullptr) {
        if (reason != nullptr) *reason = "absent:target";
        return Status::NoDataAbsent;
    }
    const Status config_status = validate_config(config_, reason);
    if (!status_is_ok(config_status)) return config_status;
    const std::size_t planned = config_.draft_enabled ? draft_len_ : 0u;
    if (planned > 0u && input.draft == nullptr) {
        if (reason != nullptr) *reason = "absent:draft";
        return Status::NoDataAbsent;
    }
    if (config_.mode == AcceptMode::Categorical && input.sampler == nullptr) {
        if (reason != nullptr) *reason = "absent:sampler";
        return Status::NoDataAbsent;
    }
    if (input.cancellation != nullptr && input.cancellation->cancelled) {
        if (reason != nullptr) *reason = "cancelled";
        return Status::NoDataCancelled;
    }
    if (config_.budget.deadline_ticks != 0u &&
        input.now_ticks >= config_.budget.deadline_ticks) {
        if (reason != nullptr) *reason = "timeout";
        return Status::NoDataTimeout;
    }
    if (log_.committed() + planned + 1u > log_.max_tokens()) {
        if (reason != nullptr) *reason = "limit:log";
        return Status::NoDataLimit;
    }
    const Budget & budget = config_.budget;
    if (would_exceed(counters_.steps, 1u, budget.max_steps)) {
        if (reason != nullptr) *reason = "budget:steps";
        return Status::NoDataBudget;
    }
    if (would_exceed(counters_.target_evals, 1u, budget.max_target_evals)) {
        if (reason != nullptr) *reason = "budget:target-evals";
        return Status::NoDataBudget;
    }
    if (would_exceed(counters_.target_positions, planned + 1u,
                     budget.max_target_positions)) {
        if (reason != nullptr) *reason = "budget:target-positions";
        return Status::NoDataBudget;
    }
    if (would_exceed(counters_.draft_tokens_proposed, planned,
                     budget.max_draft_tokens)) {
        if (reason != nullptr) *reason = "budget:draft-tokens";
        return Status::NoDataBudget;
    }
    if (budget.max_cost_milli_units != 0u) {
        const double cost = config_.cost.for_draft(planned);
        if (!std::isfinite(cost)) {
            if (reason != nullptr) *reason = "nonfinite:cost";
            return Status::NoDataNonFinite;
        }
        if (would_exceed(counters_.cost_milli_units, milli_units(cost),
                         budget.max_cost_milli_units)) {
            if (reason != nullptr) *reason = "budget:cost";
            return Status::NoDataBudget;
        }
    }
    if (reason != nullptr) reason->clear();
    return Status::Ok;
}

void Speculator::observe_acceptance(std::size_t accepted,
                                   std::size_t proposed) noexcept {
    if (proposed == 0u) return;
    const uint32_t permille =
        static_cast<uint32_t>((accepted * 1000u) / proposed);
    window_.push_back(permille);
    window_sum_ += permille;
    if (window_.size() < config_.draft_window) return;
    const double mean = static_cast<double>(window_sum_) /
                        (static_cast<double>(window_.size()) * 1000.0);
    if (mean >= config_.aimd_increase_threshold) {
        if (draft_len_ < config_.max_draft_len) ++draft_len_;
        window_.clear();
        window_sum_ = 0u;
    } else if (mean <= config_.aimd_decrease_threshold) {
        std::size_t next = static_cast<std::size_t>(
            std::floor(static_cast<double>(draft_len_) *
                       config_.aimd_decrease_factor));
        if (next >= draft_len_ && draft_len_ > 0u) next = draft_len_ - 1u;
        if (next < config_.min_draft_len) next = config_.min_draft_len;
        if (next > config_.max_draft_len) next = config_.max_draft_len;
        draft_len_ = next;
        window_.clear();
        window_sum_ = 0u;
    } else {
        window_sum_ -= window_.front();
        window_.erase(window_.begin());
    }
}

void Speculator::append_receipt(StepOutput & output, uint64_t target_evals,
                                uint64_t target_positions) {
    Receipt receipt;
    receipt.seq = receipts_.size();
    receipt.step = output.rollback.step;
    receipt.draft_len = static_cast<uint32_t>(output.draft_len);
    receipt.proposed = static_cast<uint32_t>(output.proposed);
    receipt.accepted = static_cast<uint32_t>(output.accepted);
    receipt.rejected = static_cast<uint32_t>(output.rejected);
    receipt.target_evals = target_evals;
    receipt.target_positions = target_positions;
    receipt.emitted = output.emitted;
    receipt.prev_receipt_sha256 = head_receipt_sha256();
    receipt.receipt_sha256 = compute_receipt_sha256(receipt);
    receipts_.push_back(receipt);
    output.receipt = std::move(receipt);
    output.has_receipt = true;
}

StepOutput Speculator::step(const StepInput & input) {
    StepOutput out;
    std::string reason;
    const Status pre = precheck(input, &reason);
    if (!status_is_ok(pre)) {
        out.status = pre;
        out.reason = reason;
        out.budget_exhausted = pre == Status::NoDataBudget;
        out.timed_out = pre == Status::NoDataTimeout;
        out.cancelled = pre == Status::NoDataCancelled;
        return out;
    }

    const std::size_t mark = log_.committed();
    const std::size_t planned = config_.draft_enabled ? draft_len_ : 0u;
    std::vector<Token> draft_tokens;
    bool draft_used = false;

    if (planned > 0u) {
        DraftRequest request;
        request.prefix = log_.span();
        request.max_tokens = planned;
        request.step = counters_.steps;
        DraftResult drafted = input.draft->propose(request);
        if (!status_is_ok(drafted.status)) {
            out.status = drafted.status;
            out.reason = drafted.reason.empty()
                             ? status_with_detail("draft:", drafted.status, {})
                             : drafted.reason;
            return out;
        }
        if (drafted.tokens.size() > planned) {
            out.status = Status::RedInvariant;
            out.reason = "invariant:draft-overrun";
            return out;
        }
        for (Token token : drafted.tokens) {
            if (token == kNoToken) {
                out.status = Status::RedMismatch;
                out.reason = "mismatch:draft-token";
                return out;
            }
        }
        draft_tokens = std::move(drafted.tokens);
        draft_used = !draft_tokens.empty();
    }

    if (input.cancellation != nullptr && input.cancellation->cancelled) {
        out.status = Status::NoDataCancelled;
        out.reason = "cancelled";
        out.cancelled = true;
        return out;
    }

    for (Token token : draft_tokens) {
        if (!log_.append(token)) {
            out.status = Status::NoDataLimit;
            out.reason = "limit:log";
            return out;
        }
    }

    VerifyRequest request;
    request.prefix = TokenSpan{log_.span().data, mark};
    request.draft = TokenSpan{draft_tokens.data(), draft_tokens.size()};
    request.step = counters_.steps;
    VerifyResult verified = input.target->verify(request);

    ++counters_.target_evals;
    add_saturating(&counters_.target_positions,
                   static_cast<uint64_t>(draft_tokens.size()) + 1u);
    const uint64_t round_milli = milli_units(config_.cost.for_draft(
        draft_tokens.size()));
    add_saturating(&counters_.cost_milli_units, round_milli);

    const uint64_t target_evals_delta = 1u;
    const uint64_t target_positions_delta =
        static_cast<uint64_t>(draft_tokens.size()) + 1u;

    if (!status_is_ok(verified.status)) {
        log_.discard_scratch();
        out.status = verified.status;
        out.reason = verified.reason.empty()
                         ? status_with_detail("target:", verified.status, {})
                         : verified.reason;
        return out;
    }

    std::size_t accepted = 0u;
    std::vector<Token> extra;

    if (config_.mode == AcceptMode::Greedy) {
        if (verified.target_tokens.size() != draft_tokens.size() + 1u) {
            log_.discard_scratch();
            out.status = Status::RedMismatch;
            out.reason = "mismatch:target-positions";
            return out;
        }
        for (Token token : verified.target_tokens) {
            if (token == kNoToken) {
                log_.discard_scratch();
                out.status = Status::RedMismatch;
                out.reason = "mismatch:target-token";
                return out;
            }
        }
        while (accepted < draft_tokens.size() &&
               draft_tokens[accepted] == verified.target_tokens[accepted]) {
            ++accepted;
        }
        extra.push_back(verified.target_tokens[accepted]);
    } else {
        if (!input.sampler) {
            log_.discard_scratch();
            out.status = Status::NoDataAbsent;
            out.reason = "absent:sampler";
            return out;
        }
        if (verified.target_probs.size() != draft_tokens.size() + 1u ||
            verified.draft_probs.size() != draft_tokens.size()) {
            log_.discard_scratch();
            out.status = Status::RedMismatch;
            out.reason = "mismatch:distributions";
            return out;
        }
        std::vector<std::vector<double>> target_probs = verified.target_probs;
        std::vector<std::vector<double>> draft_probs = verified.draft_probs;
        for (std::size_t i = 0u; i < target_probs.size(); ++i) {
            if (!normalize_weights(&target_probs[i])) {
                log_.discard_scratch();
                out.status = Status::NoDataNonFinite;
                out.reason = "nonfinite:target-probs";
                return out;
            }
        }
        for (std::size_t i = 0u; i < draft_probs.size(); ++i) {
            if (!normalize_weights(&draft_probs[i])) {
                log_.discard_scratch();
                out.status = Status::NoDataNonFinite;
                out.reason = "nonfinite:draft-probs";
                return out;
            }
        }
        bool rejected = false;
        for (std::size_t i = 0u; i < draft_tokens.size(); ++i) {
            double uniform = 0.0;
            if (!input.sampler->next_uniform(&uniform) ||
                !std::isfinite(uniform) || uniform < 0.0 || uniform >= 1.0) {
                log_.discard_scratch();
                out.status = Status::NoDataInvalidModel;
                out.reason = "invalid-model:sampler";
                return out;
            }
            const Token draft_token = draft_tokens[i];
            const std::size_t index = static_cast<std::size_t>(draft_token);
            const double draft_p = index < draft_probs[i].size()
                                       ? draft_probs[i][index]
                                       : 0.0;
            const double target_p = index < target_probs[i].size()
                                        ? target_probs[i][index]
                                        : 0.0;
            const double ratio = draft_p > 0.0 ? target_p / draft_p : 0.0;
            if (uniform < std::min(1.0, ratio)) {
                ++accepted;
                continue;
            }
            std::vector<double> residual(target_probs[i].size(), 0.0);
            for (std::size_t t = 0u; t < residual.size(); ++t) {
                const double draft_t =
                    t < draft_probs[i].size() ? draft_probs[i][t] : 0.0;
                residual[t] = std::max(0.0, target_probs[i][t] - draft_t);
            }
            if (!normalize_weights(&residual)) {
                log_.discard_scratch();
                out.status = Status::NoDataNonFinite;
                out.reason = "nonfinite:residual";
                return out;
            }
            std::size_t chosen = 0u;
            if (!choose_weighted(*input.sampler, residual, &chosen)) {
                log_.discard_scratch();
                out.status = Status::NoDataInvalidModel;
                out.reason = "invalid-model:sampler";
                return out;
            }
            extra.push_back(static_cast<Token>(chosen));
            rejected = true;
            break;
        }
        if (!rejected) {
            std::size_t chosen = 0u;
            if (!choose_weighted(*input.sampler,
                                 target_probs[draft_tokens.size()],
                                 &chosen)) {
                log_.discard_scratch();
                out.status = Status::NoDataInvalidModel;
                out.reason = "invalid-model:sampler";
                return out;
            }
            extra.push_back(static_cast<Token>(chosen));
        }
    }

    RollbackDescriptor rollback;
    rollback.step = counters_.steps;
    rollback.mark = mark;
    rollback.proposed = draft_tokens.size();
    rollback.accepted = accepted;
    rollback.rejected = draft_tokens.size() - accepted;
    if (!log_.rollback(rollback)) {
        log_.discard_scratch();
        out.status = Status::RedInvariant;
        out.reason = "invariant:rollback";
        return out;
    }
    if (extra.size() != 1u || !log_.append(extra[0]) || !log_.commit(1u)) {
        out.status = Status::RedInvariant;
        out.reason = "invariant:commit";
        return out;
    }

    out.emitted.reserve(log_.committed() - mark);
    for (std::size_t i = mark; i < log_.committed(); ++i) {
        out.emitted.push_back(log_.at(i));
    }
    out.draft_used = draft_used;
    out.draft_len = draft_tokens.size();
    out.proposed = rollback.proposed;
    out.accepted = rollback.accepted;
    out.rejected = rollback.rejected;
    out.rollback = rollback;
    out.status = draft_used ? Status::Ok
                            : (planned == 0u ? Status::OkDraftDisabled
                                             : Status::Ok);

    ++counters_.steps;
    if (draft_used) {
        ++counters_.draft_rounds;
        counters_.draft_tokens_proposed += rollback.proposed;
        counters_.draft_tokens_accepted += rollback.accepted;
        counters_.draft_tokens_rejected += rollback.rejected;
        if (rollback.rejected > 0u) ++counters_.rollbacks;
        observe_acceptance(rollback.accepted, rollback.proposed);
    } else if (planned == 0u) {
        ++counters_.draft_disabled_rounds;
    } else {
        ++counters_.draft_empty_rounds;
    }
    counters_.tokens_emitted += out.emitted.size();

    append_receipt(out, target_evals_delta, target_positions_delta);
    return out;
}

ReceiptVerifyReport Speculator::verify_receipts(
    std::string_view expected_head) const {
    return verify_receipt_chain(receipts_, expected_head);
}

// ---------------------------------------------------------------------------
// Generation runner
// ---------------------------------------------------------------------------

RunResult generate(const RunInput & input, const SpeculatorConfig & config) {
    RunResult result;
    std::string reason;
    const Status config_status = validate_config(config, &reason);
    if (!status_is_ok(config_status)) {
        result.status = config_status;
        result.reason = reason;
        return result;
    }
    if (input.target == nullptr) {
        result.status = Status::NoDataAbsent;
        result.reason = "absent:target";
        return result;
    }
    if (input.max_tokens == 0u) {
        result.status = Status::NoDataInvalidConfig;
        result.reason = "invalid-config:max-tokens";
        return result;
    }

    Speculator speculator(config);
    uint64_t now = input.start_ticks;
    while (speculator.counters().tokens_emitted < input.max_tokens) {
        StepInput step;
        step.draft = input.draft;
        step.target = input.target;
        step.sampler = input.sampler;
        step.cancellation = input.cancellation;
        step.now_ticks = now;
        const StepOutput out = speculator.step(step);
        if (!status_is_ok(out.status)) {
            result.status = out.status;
            result.reason = out.reason;
            break;
        }
        const double cost = config.cost.for_draft(out.draft_used ? out.proposed
                                                                 : 0u);
        uint64_t ticks = static_cast<uint64_t>(std::ceil(cost));
        if (ticks == 0u) ticks = 1u;
        const uint64_t limit = std::numeric_limits<uint64_t>::max();
        now = ticks > limit - now ? limit : now + ticks;
    }

    result.counters = speculator.counters();
    const TokenSpan span = speculator.log().span();
    result.tokens.assign(span.data, span.data + span.size);
    result.steps = speculator.receipts().size();
    result.receipts = speculator.receipts();
    result.head_receipt_sha256 = speculator.head_receipt_sha256();
    result.receipt_chain_ok = speculator.verify_receipts().ok();

    const double tokens = static_cast<double>(result.counters.tokens_emitted);
    const double evals = static_cast<double>(result.counters.target_evals);
    const double positions =
        static_cast<double>(result.counters.target_positions);
    result.target_eval_speedup = evals > 0.0 ? tokens / evals : 0.0;
    result.target_position_ratio = positions > 0.0 ? tokens / positions : 0.0;
    const double modeled_cost =
        static_cast<double>(result.counters.cost_milli_units) / 1000.0;
    const double ar_cost = tokens * config.cost.for_ar();
    result.modeled_cost_speedup =
        modeled_cost > 0.0 ? ar_cost / modeled_cost : 0.0;
    result.speedup_claimed =
        status_is_ok(result.status) && result.target_eval_speedup > 1.0;

    if (status_is_ok(result.status)) {
        if (!config.draft_enabled ||
            (config.initial_draft_len == 0u &&
             result.counters.draft_rounds == 0u)) {
            result.status = Status::OkDraftDisabled;
        } else if (!result.speedup_claimed) {
            result.status = Status::OkNoSpeedup;
        }
    }
    return result;
}

} // namespace draft_speculator
} // namespace cyber_llama
