// R224 clean-room deterministic toy distillation / preference training loop.
// See include/cyber_llama/distill_trainer.hpp for scope, statuses and seams.
// Classical CPU only, C++17 standard library only, synthetic fixtures only.

#include "cyber_llama/distill_trainer.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace cyber_llama {
namespace distill_train {

namespace {

// ---------------------------------------------------------------------------
// Small numeric helpers
// ---------------------------------------------------------------------------

constexpr uint64_t kGolden = 0x9E3779B97F4A7C15ull;

double clamp01(double value) noexcept {
    if (!(value > 0.0)) return 0.0;  // also maps NaN to 0
    if (value > 1.0) return 1.0;
    return value;
}

double sigmoid(double value) noexcept {
    if (value >= 0.0) {
        const double e = std::exp(-value);
        return 1.0 / (1.0 + e);
    }
    const double e = std::exp(value);
    return e / (1.0 + e);
}

double softplus_neg(double value) noexcept {
    // log(1 + exp(value)) computed stably.
    if (value > 0.0) return value + std::log1p(std::exp(-value));
    return std::log1p(std::exp(value));
}

uint64_t splitmix64(uint64_t & state) noexcept {
    state += kGolden;
    uint64_t z = state;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

double uniform01(uint64_t & state) noexcept {
    return static_cast<double>(splitmix64(state) >> 11) *
           (1.0 / 9007199254740992.0);  // 2^-53
}

uint64_t mix_seed(uint64_t seed, uint64_t salt) noexcept {
    uint64_t state = seed ^ (salt * kGolden);
    return splitmix64(state);
}

std::string hex_double(double value) {
    char buffer[64];
    std::snprintf(buffer, sizeof(buffer), "%a", value);
    return std::string(buffer);
}

bool parse_hex_double(std::string_view text, double & out) noexcept {
    if (text.empty()) return false;
    std::string copy(text);
    char * end = nullptr;
    const double value = std::strtod(copy.c_str(), &end);
    if (end == nullptr || end != copy.c_str() + copy.size()) return false;
    if (!std::isfinite(value)) return false;
    out = value;
    return true;
}

std::string hex_vector(const std::vector<double> & values) {
    std::string out;
    for (std::size_t i = 0; i < values.size(); ++i) {
        if (i != 0) out.push_back(' ');
        out += hex_double(values[i]);
    }
    return out;
}

bool parse_hex_vector(std::string_view text, std::vector<double> & out) noexcept {
    out.clear();
    if (text.empty()) return true;
    std::size_t begin = 0;
    while (begin <= text.size()) {
        const std::size_t end = text.find(' ', begin);
        const std::string_view token =
            text.substr(begin, end == std::string_view::npos ? text.size() - begin
                                                            : end - begin);
        double value = 0.0;
        if (!parse_hex_double(token, value)) return false;
        out.push_back(value);
        if (end == std::string_view::npos) break;
        begin = end + 1;
        if (begin == text.size()) return false;  // trailing space is not canonical
    }
    return true;
}

void append_kv(std::string & out, std::string_view key, std::string_view value) {
    out.append(key);
    out.push_back('=');
    out.append(value);
    out.push_back('\n');
}

std::string u32_string(uint32_t value) { return std::to_string(value); }

bool parse_u32(std::string_view text, uint32_t & out) noexcept {
    if (text.empty()) return false;
    uint64_t value = 0;
    for (char c : text) {
        if (c < '0' || c > '9') return false;
        value = value * 10 + static_cast<uint64_t>(c - '0');
        if (value > 0xFFFFFFFFull) return false;
    }
    out = static_cast<uint32_t>(value);
    return true;
}

bool parse_bool(std::string_view text, bool & out) noexcept {
    if (text == "0") { out = false; return true; }
    if (text == "1") { out = true; return true; }
    return false;
}

template <typename Enum>
bool parse_enum_int(std::string_view text, Enum & out, int32_t max_value) noexcept {
    uint32_t value = 0;
    if (!parse_u32(text, value) || value > static_cast<uint32_t>(max_value)) return false;
    out = static_cast<Enum>(static_cast<int32_t>(value));
    return true;
}

// ---------------------------------------------------------------------------
// SHA-256
// ---------------------------------------------------------------------------

const std::array<uint32_t, 64> & sha256_k() {
    static const std::array<uint32_t, 64> table = {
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
        0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u};
    return table;
}

uint32_t rotr(uint32_t value, uint32_t bits) noexcept {
    return (value >> bits) | (value << (32u - bits));
}

}  // namespace

std::string sha256_hex(std::string_view bytes) {
    std::array<uint32_t, 8> h = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u,
                                0xa54ff53au, 0x510e527fu, 0x9b05688cu,
                                0x1f83d9abu, 0x5be0cd19u};
    std::vector<uint8_t> message(bytes.begin(), bytes.end());
    const uint64_t bit_length = static_cast<uint64_t>(bytes.size()) * 8ull;
    message.push_back(0x80u);
    while (message.size() % 64u != 56u) message.push_back(0u);
    for (int shift = 56; shift >= 0; shift -= 8) {
        message.push_back(static_cast<uint8_t>((bit_length >> shift) & 0xFFull));
    }

    const auto & k = sha256_k();
    for (std::size_t offset = 0; offset < message.size(); offset += 64u) {
        std::array<uint32_t, 64> w{};
        for (std::size_t i = 0; i < 16; ++i) {
            const std::size_t j = offset + i * 4u;
            w[i] = (static_cast<uint32_t>(message[j]) << 24) |
                   (static_cast<uint32_t>(message[j + 1]) << 16) |
                   (static_cast<uint32_t>(message[j + 2]) << 8) |
                   static_cast<uint32_t>(message[j + 3]);
        }
        for (std::size_t i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = h[0], b = h[1], c = h[2], d = h[3];
        uint32_t e = h[4], f = h[5], g = h[6], hh = h[7];
        for (std::size_t i = 0; i < 64; ++i) {
            const uint32_t s1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            const uint32_t ch = (e & f) ^ (~e & g);
            const uint32_t temp1 = hh + s1 + ch + k[i] + w[i];
            const uint32_t s0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t temp2 = s0 + maj;
            hh = g; g = f; f = e; e = d + temp1;
            d = c; c = b; b = a; a = temp1 + temp2;
        }
        h[0] += a; h[1] += b; h[2] += c; h[3] += d;
        h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
    }

    static const char * digits = "0123456789abcdef";
    std::string out;
    out.reserve(64);
    for (uint32_t word : h) {
        for (int shift = 28; shift >= 0; shift -= 4) {
            out.push_back(digits[(word >> shift) & 0xFu]);
        }
    }
    return out;
}

bool is_sha256_hex(std::string_view value) noexcept {
    if (value.size() != 64) return false;
    for (char c : value) {
        const bool digit = c >= '0' && c <= '9';
        const bool lower = c >= 'a' && c <= 'f';
        if (!digit && !lower) return false;
    }
    return true;
}

bool finite(double value) noexcept { return std::isfinite(value); }

const char * status_name(Status status) noexcept {
    switch (status) {
        case Status::Ok: return "Ok";
        case Status::NoData: return "NoData";
        case Status::Rejected: return "Rejected";
    }
    return "Unknown";
}

std::string status_token(Status status, const std::string & reason) {
    switch (status) {
        case Status::Ok: return "OBSERVED";
        case Status::NoData: return "NODATA:" + reason;
        case Status::Rejected: return "RED:" + reason;
    }
    return "NODATA:unknown-status";
}

const char * execution_class() noexcept { return "classical-cpu-deterministic"; }

const char * scope_note() noexcept {
    return "SYNTHETIC toy linear/low-rank distillation and preference training "
           "prototype; classical CPU only, no real model training and no "
           "quantum mechanism or speedup claim.";
}

// ---------------------------------------------------------------------------
// Rights
// ---------------------------------------------------------------------------

const char * rights_basis_name(RightsBasis basis) noexcept {
    switch (basis) {
        case RightsBasis::Unknown: return "unknown";
        case RightsBasis::OwnerAuthorized: return "owner-authorized";
        case RightsBasis::Permissive: return "permissive";
        case RightsBasis::Proprietary: return "proprietary";
        case RightsBasis::NoLicense: return "no-license";
        case RightsBasis::PublicDomain: return "public-domain";
        case RightsBasis::OperatorOwned: return "operator-owned";
    }
    return "unknown";
}

bool parse_rights_basis(std::string_view name, RightsBasis & out) noexcept {
    if (name == "unknown") { out = RightsBasis::Unknown; return true; }
    if (name == "owner-authorized") { out = RightsBasis::OwnerAuthorized; return true; }
    if (name == "permissive") { out = RightsBasis::Permissive; return true; }
    if (name == "proprietary") { out = RightsBasis::Proprietary; return true; }
    if (name == "no-license") { out = RightsBasis::NoLicense; return true; }
    if (name == "public-domain") { out = RightsBasis::PublicDomain; return true; }
    if (name == "operator-owned") { out = RightsBasis::OperatorOwned; return true; }
    return false;
}

bool rights_trainable(RightsBasis basis) noexcept {
    switch (basis) {
        case RightsBasis::OwnerAuthorized:
        case RightsBasis::Permissive:
        case RightsBasis::PublicDomain:
        case RightsBasis::OperatorOwned:
            return true;
        case RightsBasis::Unknown:
        case RightsBasis::Proprietary:
        case RightsBasis::NoLicense:
            return false;
    }
    return false;
}

// ---------------------------------------------------------------------------
// Dataset validation and digest
// ---------------------------------------------------------------------------

namespace {

std::string features_key(const std::vector<double> & features) {
    return sha256_hex(hex_vector(features));
}

}  // namespace

std::string dataset_sha256(const Dataset & dataset) {
    std::string canon;
    append_kv(canon, "schema", "cyber-distill-dataset");
    append_kv(canon, "schema_version", u32_string(kSchemaVersion));
    append_kv(canon, "dataset_id", dataset.dataset_id);
    append_kv(canon, "feature_dim", u32_string(dataset.feature_dim));
    append_kv(canon, "num_classes", u32_string(dataset.num_classes));
    append_kv(canon, "example_count", std::to_string(dataset.examples.size()));
    for (const Example & example : dataset.examples) {
        append_kv(canon, "example_id", example.example_id);
        append_kv(canon, "split", example.split);
        append_kv(canon, "features", hex_vector(example.features));
        append_kv(canon, "label", u32_string(example.label));
        append_kv(canon, "chosen_label", u32_string(example.chosen_label));
        append_kv(canon, "rejected_label", u32_string(example.rejected_label));
        append_kv(canon, "rights", rights_basis_name(example.rights));
    }
    return sha256_hex(canon);
}

DatasetReport validate_dataset(const Dataset & dataset) {
    DatasetReport report;
    report.dataset_sha256.clear();

    auto fail = [&report](Status status, const std::string & reason,
                          const std::string & detail) {
        report.status = status;
        report.token = status_token(status, reason);
        report.detail = detail;
        return report;
    };

    if (dataset.feature_dim == 0 || dataset.feature_dim > kMaxFeatureDim) {
        return fail(Status::Rejected, "invalid-feature-dim",
                    "feature_dim outside 1.." + std::to_string(kMaxFeatureDim));
    }
    if (dataset.num_classes < 2 || dataset.num_classes > kMaxClasses) {
        return fail(Status::Rejected, "invalid-num-classes",
                    "num_classes outside 2.." + std::to_string(kMaxClasses));
    }
    if (dataset.examples.empty()) {
        return fail(Status::NoData, "empty-dataset", "no records");
    }
    if (dataset.examples.size() > kMaxExamples) {
        return fail(Status::Rejected, "too-many-examples",
                    "record count exceeds " + std::to_string(kMaxExamples));
    }

    std::map<std::string, std::string> identities;   // id -> split
    std::map<std::string, std::string> feature_keys; // feature digest -> split
    std::size_t train_count = 0;
    std::size_t eval_count = 0;

    for (std::size_t i = 0; i < dataset.examples.size(); ++i) {
        const Example & example = dataset.examples[i];
        const std::string where = "record[" + std::to_string(i) + "]";
        if (example.example_id.empty()) {
            return fail(Status::Rejected, "missing-example-id", where + " has no id");
        }
        if (example.example_id.size() > 256) {
            return fail(Status::Rejected, "example-id-too-long", where);
        }
        if (!identities.emplace(example.example_id, example.split).second) {
            return fail(Status::Rejected, "duplicate-example-id",
                        where + " id=" + example.example_id);
        }
        if (example.split == "train") {
            ++train_count;
        } else if (example.split == "eval") {
            ++eval_count;
        } else {
            return fail(Status::Rejected, "malformed-split",
                        where + " split must be train or eval");
        }
        if (example.features.size() != dataset.feature_dim) {
            return fail(Status::Rejected, "feature-dim-mismatch", where);
        }
        for (double value : example.features) {
            if (!finite(value)) {
                return fail(Status::Rejected, "nonfinite-feature", where);
            }
            if (std::fabs(value) > kMaxAbsFeature) {
                return fail(Status::Rejected, "feature-out-of-range", where);
            }
        }
        if (example.label >= dataset.num_classes ||
            example.chosen_label >= dataset.num_classes ||
            example.rejected_label >= dataset.num_classes) {
            return fail(Status::Rejected, "label-out-of-range", where);
        }
        if (!rights_trainable(example.rights)) {
            return fail(Status::Rejected,
                        std::string("rights-denied:") + rights_basis_name(example.rights),
                        where);
        }
        const std::string key = features_key(example.features);
        const auto inserted = feature_keys.emplace(key, example.split);
        if (!inserted.second && inserted.first->second != example.split) {
            return fail(Status::Rejected, "split-leak",
                        where + " shares features across train/eval");
        }
    }

    if (train_count == 0) {
        return fail(Status::NoData, "no-train-split", "train split is empty");
    }
    if (eval_count == 0) {
        return fail(Status::NoData, "no-eval-split", "eval split is empty");
    }

    report.status = Status::Ok;
    report.token = "OBSERVED";
    report.detail = "dataset accepted";
    report.train_count = train_count;
    report.eval_count = eval_count;
    report.dataset_sha256 = dataset_sha256(dataset);
    return report;
}

// ---------------------------------------------------------------------------
// Configuration
// ---------------------------------------------------------------------------

const char * optimizer_name(OptimizerKind kind) noexcept {
    switch (kind) {
        case OptimizerKind::Sgd: return "sgd";
        case OptimizerKind::AdamW: return "adamw";
    }
    return "unknown";
}

const char * schedule_name(ScheduleKind kind) noexcept {
    switch (kind) {
        case ScheduleKind::Constant: return "constant";
        case ScheduleKind::Cosine: return "cosine";
        case ScheduleKind::WarmupCosine: return "warmup-cosine";
    }
    return "unknown";
}

namespace {

TrainConfig normalized_config(TrainConfig config) {
    if (config.schedule_epochs == 0) config.schedule_epochs = config.epochs;
    if (!config.use_adapter) config.rank = 0;
    return config;
}

}  // namespace

ConfigReport validate_config(const TrainConfig & config) {
    ConfigReport report;
    auto fail = [&report](Status status, const std::string & reason,
                          const std::string & detail) {
        report.status = status;
        report.token = status_token(status, reason);
        report.detail = detail;
        return report;
    };
    auto bad = [&fail](const char * field) {
        return fail(Status::Rejected, std::string("invalid-config:") + field,
                    std::string("invalid value for ") + field);
    };

    if (config.epochs == 0 || config.epochs > kMaxEpochs) return bad("epochs");
    const uint32_t effective_schedule =
        config.schedule_epochs == 0 ? config.epochs : config.schedule_epochs;
    if (effective_schedule == 0 || effective_schedule > kMaxEpochs) return bad("schedule_epochs");
    if (config.stop_after_epoch > kMaxEpochs) return bad("stop_after_epoch");
    if (config.batch_size == 0 || config.batch_size > kMaxExamples) return bad("batch_size");
    if (config.use_adapter) {
        if (config.rank == 0 || config.rank > kMaxRank) return bad("rank");
    }
    if (!config.train_base && !config.use_adapter) {
        return fail(Status::NoData, "no-trainable-parameters",
                    "base and adapter are both frozen");
    }
    if (!finite(config.learning_rate) || config.learning_rate <= 0.0 ||
        config.learning_rate > 1.0e6) {
        return bad("learning_rate");
    }
    if (!finite(config.final_lr_ratio) || config.final_lr_ratio < 0.0 ||
        config.final_lr_ratio > 1.0) {
        return bad("final_lr_ratio");
    }
    if (!finite(config.weight_decay) || config.weight_decay < 0.0 ||
        config.weight_decay > 1.0e6) {
        return bad("weight_decay");
    }
    if (!finite(config.beta1) || config.beta1 < 0.0 || config.beta1 >= 1.0) return bad("beta1");
    if (!finite(config.beta2) || config.beta2 < 0.0 || config.beta2 >= 1.0) return bad("beta2");
    if (!finite(config.epsilon) || config.epsilon <= 0.0) return bad("epsilon");
    if (!finite(config.grad_clip_norm) || config.grad_clip_norm <= 0.0) return bad("grad_clip_norm");
    if (!finite(config.ce_weight) || config.ce_weight < 0.0) return bad("ce_weight");
    if (!finite(config.dpo_weight) || config.dpo_weight < 0.0) return bad("dpo_weight");
    if (config.ce_weight == 0.0 && config.dpo_weight == 0.0) return bad("loss_weights");
    if (!finite(config.dpo_beta) || config.dpo_beta <= 0.0) return bad("dpo_beta");
    if (config.early_stop_patience > kMaxEpochs) return bad("early_stop_patience");
    if (!finite(config.early_stop_min_delta) || config.early_stop_min_delta < 0.0) {
        return bad("early_stop_min_delta");
    }
    if (config.calibration_bins == 0 || config.calibration_bins > kMaxBins) {
        return bad("calibration_bins");
    }

    report.status = Status::Ok;
    report.token = "OBSERVED";
    report.detail = "config accepted";
    return report;
}

std::string config_sha256(const TrainConfig & config) {
    std::string canon;
    append_kv(canon, "schema", "cyber-distill-config");
    append_kv(canon, "seed", u32_string(config.seed));
    append_kv(canon, "epochs", u32_string(config.epochs));
    append_kv(canon, "schedule_epochs", u32_string(config.schedule_epochs));
    append_kv(canon, "stop_after_epoch", u32_string(config.stop_after_epoch));
    append_kv(canon, "batch_size", u32_string(config.batch_size));
    append_kv(canon, "rank", u32_string(config.rank));
    append_kv(canon, "use_adapter", config.use_adapter ? "1" : "0");
    append_kv(canon, "train_base", config.train_base ? "1" : "0");
    append_kv(canon, "optimizer", u32_string(static_cast<uint32_t>(config.optimizer)));
    append_kv(canon, "schedule", u32_string(static_cast<uint32_t>(config.schedule)));
    append_kv(canon, "learning_rate", hex_double(config.learning_rate));
    append_kv(canon, "final_lr_ratio", hex_double(config.final_lr_ratio));
    append_kv(canon, "warmup_steps", u32_string(config.warmup_steps));
    append_kv(canon, "weight_decay", hex_double(config.weight_decay));
    append_kv(canon, "beta1", hex_double(config.beta1));
    append_kv(canon, "beta2", hex_double(config.beta2));
    append_kv(canon, "epsilon", hex_double(config.epsilon));
    append_kv(canon, "grad_clip_norm", hex_double(config.grad_clip_norm));
    append_kv(canon, "ce_weight", hex_double(config.ce_weight));
    append_kv(canon, "dpo_weight", hex_double(config.dpo_weight));
    append_kv(canon, "dpo_beta", hex_double(config.dpo_beta));
    append_kv(canon, "early_stop_patience", u32_string(config.early_stop_patience));
    append_kv(canon, "early_stop_min_delta", hex_double(config.early_stop_min_delta));
    append_kv(canon, "calibration_bins", u32_string(config.calibration_bins));
    return sha256_hex(canon);
}

bool resume_compatible(const TrainConfig & requested,
                       const TrainConfig & checkpointed) noexcept {
    return requested.schedule_epochs == checkpointed.schedule_epochs &&
           requested.batch_size == checkpointed.batch_size &&
           requested.rank == checkpointed.rank &&
           requested.use_adapter == checkpointed.use_adapter &&
           requested.train_base == checkpointed.train_base &&
           requested.optimizer == checkpointed.optimizer &&
           requested.schedule == checkpointed.schedule &&
           requested.learning_rate == checkpointed.learning_rate &&
           requested.final_lr_ratio == checkpointed.final_lr_ratio &&
           requested.warmup_steps == checkpointed.warmup_steps &&
           requested.weight_decay == checkpointed.weight_decay &&
           requested.beta1 == checkpointed.beta1 &&
           requested.beta2 == checkpointed.beta2 &&
           requested.epsilon == checkpointed.epsilon &&
           requested.grad_clip_norm == checkpointed.grad_clip_norm &&
           requested.ce_weight == checkpointed.ce_weight &&
           requested.dpo_weight == checkpointed.dpo_weight &&
           requested.dpo_beta == checkpointed.dpo_beta &&
           requested.early_stop_patience == checkpointed.early_stop_patience &&
           requested.early_stop_min_delta == checkpointed.early_stop_min_delta &&
           requested.calibration_bins == checkpointed.calibration_bins &&
           requested.seed == checkpointed.seed;
}

// ---------------------------------------------------------------------------
// Parameters
// ---------------------------------------------------------------------------

std::size_t parameter_count(const Parameters & parameters) noexcept {
    return parameters.base.size() + parameters.adapter_a.size() +
           parameters.adapter_b.size();
}

bool parameters_valid(const Parameters & parameters) noexcept {
    if (parameters.feature_dim == 0 || parameters.feature_dim > kMaxFeatureDim) return false;
    if (parameters.num_classes < 2 || parameters.num_classes > kMaxClasses) return false;
    if (parameters.rank > kMaxRank) return false;
    const std::size_t expected_base =
        static_cast<std::size_t>(parameters.feature_dim) * parameters.num_classes;
    const std::size_t expected_a =
        static_cast<std::size_t>(parameters.feature_dim) * parameters.rank;
    const std::size_t expected_b =
        static_cast<std::size_t>(parameters.rank) * parameters.num_classes;
    if (parameters.base.size() != expected_base) return false;
    if (parameters.adapter_a.size() != expected_a) return false;
    if (parameters.adapter_b.size() != expected_b) return false;
    auto all_finite = [](const std::vector<double> & values) {
        for (double value : values) {
            if (!std::isfinite(value) || std::fabs(value) > kMaxAbsParameter) return false;
        }
        return true;
    };
    return all_finite(parameters.base) && all_finite(parameters.adapter_a) &&
           all_finite(parameters.adapter_b);
}

std::vector<double> pack_parameters(const Parameters & parameters) {
    std::vector<double> flat;
    flat.reserve(parameter_count(parameters));
    flat.insert(flat.end(), parameters.base.begin(), parameters.base.end());
    flat.insert(flat.end(), parameters.adapter_a.begin(), parameters.adapter_a.end());
    flat.insert(flat.end(), parameters.adapter_b.begin(), parameters.adapter_b.end());
    return flat;
}

Parameters unpack_parameters(const std::vector<double> & flat, uint32_t feature_dim,
                             uint32_t num_classes, uint32_t rank) {
    Parameters parameters;
    parameters.feature_dim = feature_dim;
    parameters.num_classes = num_classes;
    parameters.rank = rank;
    const std::size_t base_size = static_cast<std::size_t>(feature_dim) * num_classes;
    const std::size_t a_size = static_cast<std::size_t>(feature_dim) * rank;
    const std::size_t b_size = static_cast<std::size_t>(rank) * num_classes;
    if (flat.size() != base_size + a_size + b_size) return Parameters{};
    std::size_t cursor = 0;
    parameters.base.assign(flat.begin() + static_cast<std::ptrdiff_t>(cursor),
                           flat.begin() + static_cast<std::ptrdiff_t>(cursor + base_size));
    cursor += base_size;
    parameters.adapter_a.assign(flat.begin() + static_cast<std::ptrdiff_t>(cursor),
                                flat.begin() + static_cast<std::ptrdiff_t>(cursor + a_size));
    cursor += a_size;
    parameters.adapter_b.assign(flat.begin() + static_cast<std::ptrdiff_t>(cursor),
                                flat.begin() + static_cast<std::ptrdiff_t>(cursor + b_size));
    return parameters;
}

Parameters initial_parameters(uint32_t feature_dim, uint32_t num_classes,
                              uint32_t rank, uint32_t seed) {
    Parameters parameters;
    parameters.feature_dim = feature_dim;
    parameters.num_classes = num_classes;
    parameters.rank = rank;
    if (feature_dim == 0 || feature_dim > kMaxFeatureDim) return Parameters{};
    if (num_classes < 2 || num_classes > kMaxClasses) return Parameters{};
    if (rank > kMaxRank) return Parameters{};

    parameters.base.resize(static_cast<std::size_t>(feature_dim) * num_classes);
    parameters.adapter_a.resize(static_cast<std::size_t>(feature_dim) * rank);
    parameters.adapter_b.resize(static_cast<std::size_t>(rank) * num_classes);

    uint64_t state = mix_seed(seed != 0 ? seed : 1u, 0xD15u);
    const double base_scale = 1.0 / std::sqrt(static_cast<double>(feature_dim));
    const double a_scale = 1.0 / std::sqrt(static_cast<double>(feature_dim));
    const double b_scale = 1.0 / std::sqrt(static_cast<double>(rank == 0 ? 1 : rank));
    for (double & value : parameters.base) {
        value = (uniform01(state) * 2.0 - 1.0) * base_scale;
    }
    for (double & value : parameters.adapter_a) {
        value = (uniform01(state) * 2.0 - 1.0) * a_scale;
    }
    for (double & value : parameters.adapter_b) {
        value = (uniform01(state) * 2.0 - 1.0) * b_scale;
    }
    return parameters;
}

std::vector<double> forward_logits(const Parameters & parameters,
                                   const std::vector<double> & features) {
    const std::size_t dim = parameters.feature_dim;
    const std::size_t classes = parameters.num_classes;
    const std::size_t rank = parameters.rank;
    if (features.size() != dim) return {};
    if (parameters.base.size() != dim * classes) return {};
    if (parameters.adapter_a.size() != dim * rank) return {};
    if (parameters.adapter_b.size() != rank * classes) return {};
    for (double value : features) {
        if (!std::isfinite(value)) return {};
    }

    std::vector<double> logits(classes, 0.0);
    for (std::size_t d = 0; d < dim; ++d) {
        const double x = features[d];
        if (x == 0.0) continue;
        for (std::size_t c = 0; c < classes; ++c) {
            logits[c] += x * parameters.base[d * classes + c];
        }
    }
    if (rank != 0) {
        std::vector<double> hidden(rank, 0.0);
        for (std::size_t d = 0; d < dim; ++d) {
            const double x = features[d];
            if (x == 0.0) continue;
            for (std::size_t r = 0; r < rank; ++r) {
                hidden[r] += x * parameters.adapter_a[d * rank + r];
            }
        }
        for (std::size_t r = 0; r < rank; ++r) {
            const double h = hidden[r];
            if (h == 0.0) continue;
            for (std::size_t c = 0; c < classes; ++c) {
                logits[c] += h * parameters.adapter_b[r * classes + c];
            }
        }
    }
    for (double value : logits) {
        if (!std::isfinite(value)) return {};
    }
    return logits;
}

std::string parameters_sha256(const Parameters & parameters) {
    std::string canon;
    append_kv(canon, "schema", "cyber-distill-parameters");
    append_kv(canon, "feature_dim", u32_string(parameters.feature_dim));
    append_kv(canon, "num_classes", u32_string(parameters.num_classes));
    append_kv(canon, "rank", u32_string(parameters.rank));
    append_kv(canon, "base", hex_vector(parameters.base));
    append_kv(canon, "adapter_a", hex_vector(parameters.adapter_a));
    append_kv(canon, "adapter_b", hex_vector(parameters.adapter_b));
    return sha256_hex(canon);
}

bool parameters_equal_exact(const Parameters & a, const Parameters & b) noexcept {
    return a.feature_dim == b.feature_dim && a.num_classes == b.num_classes &&
           a.rank == b.rank && a.base == b.base && a.adapter_a == b.adapter_a &&
           a.adapter_b == b.adapter_b;
}

// ---------------------------------------------------------------------------
// Objective
// ---------------------------------------------------------------------------

namespace {

std::vector<double> softmax_from(const std::vector<double> & logits) {
    std::vector<double> probabilities(logits.size(), 0.0);
    if (logits.empty()) return probabilities;
    double maximum = logits[0];
    for (double value : logits) maximum = std::max(maximum, value);
    double total = 0.0;
    for (std::size_t i = 0; i < logits.size(); ++i) {
        probabilities[i] = std::exp(logits[i] - maximum);
        total += probabilities[i];
    }
    if (!(total > 0.0) || !std::isfinite(total)) {
        for (double & value : probabilities) value = kNoValue;
        return probabilities;
    }
    for (double & value : probabilities) value /= total;
    return probabilities;
}

double log_sum_exp(const std::vector<double> & logits) {
    if (logits.empty()) return kNoValue;
    double maximum = logits[0];
    for (double value : logits) maximum = std::max(maximum, value);
    double total = 0.0;
    for (double value : logits) total += std::exp(value - maximum);
    return maximum + std::log(total);
}

}  // namespace

Objective batch_objective(const Parameters & model, const Parameters & reference,
                          const std::vector<Example> & batch,
                          const TrainConfig & config) {
    Objective out;
    if (batch.empty()) return out;
    if (!parameters_valid(model) || !parameters_valid(reference)) return out;
    if (model.feature_dim != reference.feature_dim ||
        model.num_classes != reference.num_classes || model.rank != reference.rank) {
        return out;
    }
    if (!finite(config.ce_weight) || !finite(config.dpo_weight) ||
        !finite(config.dpo_beta) || config.dpo_beta <= 0.0) {
        return out;
    }
    if (config.ce_weight < 0.0 || config.dpo_weight < 0.0 ||
        (config.ce_weight == 0.0 && config.dpo_weight == 0.0)) {
        return out;
    }

    const std::size_t classes = model.num_classes;
    const std::size_t total = parameter_count(model);
    const std::size_t base_size = model.base.size();
    const std::size_t a_size = model.adapter_a.size();
    std::vector<double> gradient(total, 0.0);

    double ce_sum = 0.0;
    double dpo_sum = 0.0;
    for (const Example & example : batch) {
        if (example.features.size() != model.feature_dim) return Objective{};
        if (example.label >= classes || example.chosen_label >= classes ||
            example.rejected_label >= classes) {
            return Objective{};
        }
        const std::vector<double> logits = forward_logits(model, example.features);
        const std::vector<double> ref_logits = forward_logits(reference, example.features);
        if (logits.size() != classes || ref_logits.size() != classes) return Objective{};

        const std::vector<double> probabilities = softmax_from(logits);
        if (!std::isfinite(probabilities[example.label])) return Objective{};
        const double ce = -std::log(std::max(probabilities[example.label], 1.0e-300));
        ce_sum += ce;

        std::vector<double> dlogits(classes, 0.0);
        for (std::size_t c = 0; c < classes; ++c) {
            dlogits[c] += config.ce_weight *
                          (probabilities[c] - (c == example.label ? 1.0 : 0.0));
        }

        const double lse = log_sum_exp(logits);
        const double ref_lse = log_sum_exp(ref_logits);
        const double margin =
            (logits[example.chosen_label] - logits[example.rejected_label]) -
            (ref_logits[example.chosen_label] - ref_logits[example.rejected_label]);
        // logp differences already cancel the normalisers, but keep them for
        // clarity and numerical symmetry with the reference snapshot.
        (void)lse;
        (void)ref_lse;
        const double z = config.dpo_beta * margin;
        const double dpo = softplus_neg(-z);
        dpo_sum += dpo;
        const double dz = -sigmoid(-z);           // d softplus(-z) / dz
        const double dmargin = config.dpo_beta * dz;
        dlogits[example.chosen_label] += config.dpo_weight * dmargin;
        dlogits[example.rejected_label] -= config.dpo_weight * dmargin;

        // Backprop through logits = x.base + (x.A).B.
        for (std::size_t d = 0; d < model.feature_dim; ++d) {
            const double x = example.features[d];
            if (x == 0.0) continue;
            for (std::size_t c = 0; c < classes; ++c) {
                gradient[d * classes + c] += x * dlogits[c];
            }
        }
        if (model.rank != 0) {
            std::vector<double> hidden(model.rank, 0.0);
            for (std::size_t d = 0; d < model.feature_dim; ++d) {
                const double x = example.features[d];
                if (x == 0.0) continue;
                for (std::size_t r = 0; r < model.rank; ++r) {
                    hidden[r] += x * model.adapter_a[d * model.rank + r];
                }
            }
            std::vector<double> dhidden(model.rank, 0.0);
            for (std::size_t r = 0; r < model.rank; ++r) {
                for (std::size_t c = 0; c < classes; ++c) {
                    gradient[base_size + a_size + r * classes + c] +=
                        hidden[r] * dlogits[c];
                    dhidden[r] += model.adapter_b[r * classes + c] * dlogits[c];
                }
            }
            for (std::size_t d = 0; d < model.feature_dim; ++d) {
                const double x = example.features[d];
                if (x == 0.0) continue;
                for (std::size_t r = 0; r < model.rank; ++r) {
                    gradient[base_size + d * model.rank + r] += x * dhidden[r];
                }
            }
        }
    }

    const double inv = 1.0 / static_cast<double>(batch.size());
    for (double & value : gradient) value *= inv;
    out.ce_loss = ce_sum * inv;
    out.dpo_loss = dpo_sum * inv;
    out.total_loss = config.ce_weight * out.ce_loss + config.dpo_weight * out.dpo_loss;
    out.gradient = std::move(gradient);
    return out;
}

// ---------------------------------------------------------------------------
// Metrics
// ---------------------------------------------------------------------------

Metrics evaluate(const Parameters & model, const Parameters & reference,
                 const Dataset & dataset, const std::string & split,
                 uint32_t bins, double dpo_beta) {
    Metrics metrics;
    if (split != "train" && split != "eval") {
        metrics.reason = "invalid-split";
        return metrics;
    }
    if (bins == 0 || bins > kMaxBins) {
        metrics.reason = "invalid-bins";
        return metrics;
    }
    if (!parameters_valid(model) || !parameters_valid(reference)) {
        metrics.reason = "invalid-parameters";
        return metrics;
    }
    if (!finite(dpo_beta) || dpo_beta <= 0.0) {
        metrics.reason = "invalid-dpo-beta";
        return metrics;
    }

    std::size_t count = 0;
    double ce_sum = 0.0;
    double dpo_sum = 0.0;
    double brier_sum = 0.0;
    double correct_sum = 0.0;
    double preference_sum = 0.0;
    double margin_sum = 0.0;
    std::vector<std::size_t> bin_count(bins, 0);
    std::vector<double> bin_confidence(bins, 0.0);
    std::vector<double> bin_correct(bins, 0.0);

    for (const Example & example : dataset.examples) {
        if (example.split != split) continue;
        const std::vector<double> logits = forward_logits(model, example.features);
        if (logits.size() != model.num_classes) {
            metrics.reason = "nonfinite-logits";
            return metrics;
        }
        const std::vector<double> probabilities = softmax_from(logits);
        if (!std::isfinite(probabilities[example.label])) {
            metrics.reason = "nonfinite-probabilities";
            return metrics;
        }
        const double ce = -std::log(std::max(probabilities[example.label], 1.0e-300));
        ce_sum += ce;

        std::size_t argmax = 0;
        for (std::size_t c = 1; c < probabilities.size(); ++c) {
            if (probabilities[c] > probabilities[argmax]) argmax = c;
        }
        const bool correct = argmax == example.label;
        correct_sum += correct ? 1.0 : 0.0;

        double brier = 0.0;
        for (std::size_t c = 0; c < probabilities.size(); ++c) {
            const double target = c == example.label ? 1.0 : 0.0;
            const double diff = probabilities[c] - target;
            brier += diff * diff;
        }
        brier_sum += brier;

        const double lse = log_sum_exp(logits);
        const double margin =
            (logits[example.chosen_label] - lse) -
            (logits[example.rejected_label] - lse);
        const double z = dpo_beta * margin;
        dpo_sum += softplus_neg(-z);
        preference_sum += margin > 0.0 ? 1.0 : 0.0;
        margin_sum += margin;

        const double confidence = probabilities[argmax];
        std::size_t bin = static_cast<std::size_t>(confidence * bins);
        if (bin >= bins) bin = bins - 1;
        bin_count[bin] += 1;
        bin_confidence[bin] += confidence;
        bin_correct[bin] += correct ? 1.0 : 0.0;
        ++count;
    }

    if (count == 0) {
        metrics.reason = "empty-split";
        return metrics;
    }

    const double inv = 1.0 / static_cast<double>(count);
    metrics.status = Status::Ok;
    metrics.reason = "observed";
    metrics.count = count;
    metrics.loss = ce_sum * inv;
    metrics.nll = metrics.loss;
    metrics.dpo_loss = dpo_sum * inv;
    metrics.accuracy = correct_sum * inv;
    metrics.preference_accuracy = preference_sum * inv;
    metrics.mean_margin = margin_sum * inv;
    metrics.brier = brier_sum * inv;
    double ece = 0.0;
    for (std::size_t b = 0; b < bins; ++b) {
        if (bin_count[b] == 0) continue;
        const double weight = static_cast<double>(bin_count[b]) * inv;
        const double accuracy = bin_correct[b] / static_cast<double>(bin_count[b]);
        const double confidence = bin_confidence[b] / static_cast<double>(bin_count[b]);
        ece += weight * std::fabs(accuracy - confidence);
    }
    metrics.ece = ece;
    return metrics;
}

// ---------------------------------------------------------------------------
// Guard
// ---------------------------------------------------------------------------

const char * guard_action_name(GuardAction action) noexcept {
    switch (action) {
        case GuardAction::Continue: return "continue";
        case GuardAction::EarlyStop: return "early-stop";
        case GuardAction::OverfitStop: return "overfit-guard";
    }
    return "unknown";
}

GuardAction guard_decide(bool train_improved, bool eval_improved,
                         uint32_t stale_epochs, uint32_t patience) noexcept {
    if (eval_improved || stale_epochs < patience) return GuardAction::Continue;
    return train_improved ? GuardAction::OverfitStop : GuardAction::EarlyStop;
}

// ---------------------------------------------------------------------------
// Checkpoint serialisation
// ---------------------------------------------------------------------------

namespace {

void append_config_fields(std::string & out, const TrainConfig & config) {
    append_kv(out, "config.seed", u32_string(config.seed));
    append_kv(out, "config.epochs", u32_string(config.epochs));
    append_kv(out, "config.schedule_epochs", u32_string(config.schedule_epochs));
    append_kv(out, "config.stop_after_epoch", u32_string(config.stop_after_epoch));
    append_kv(out, "config.batch_size", u32_string(config.batch_size));
    append_kv(out, "config.rank", u32_string(config.rank));
    append_kv(out, "config.use_adapter", config.use_adapter ? "1" : "0");
    append_kv(out, "config.train_base", config.train_base ? "1" : "0");
    append_kv(out, "config.optimizer", u32_string(static_cast<uint32_t>(config.optimizer)));
    append_kv(out, "config.schedule", u32_string(static_cast<uint32_t>(config.schedule)));
    append_kv(out, "config.learning_rate", hex_double(config.learning_rate));
    append_kv(out, "config.final_lr_ratio", hex_double(config.final_lr_ratio));
    append_kv(out, "config.warmup_steps", u32_string(config.warmup_steps));
    append_kv(out, "config.weight_decay", hex_double(config.weight_decay));
    append_kv(out, "config.beta1", hex_double(config.beta1));
    append_kv(out, "config.beta2", hex_double(config.beta2));
    append_kv(out, "config.epsilon", hex_double(config.epsilon));
    append_kv(out, "config.grad_clip_norm", hex_double(config.grad_clip_norm));
    append_kv(out, "config.ce_weight", hex_double(config.ce_weight));
    append_kv(out, "config.dpo_weight", hex_double(config.dpo_weight));
    append_kv(out, "config.dpo_beta", hex_double(config.dpo_beta));
    append_kv(out, "config.early_stop_patience", u32_string(config.early_stop_patience));
    append_kv(out, "config.early_stop_min_delta", hex_double(config.early_stop_min_delta));
    append_kv(out, "config.calibration_bins", u32_string(config.calibration_bins));
}

bool parse_config_fields(const std::map<std::string, std::string> & fields,
                         TrainConfig & config) noexcept {
    auto get = [&fields](const std::string & key, const std::string *& out) {
        const auto it = fields.find(key);
        if (it == fields.end()) return false;
        out = &it->second;
        return true;
    };
    const std::string * text = nullptr;
    auto u32 = [&](const char * key, uint32_t & value) {
        return get(key, text) && parse_u32(*text, value);
    };
    auto dbl = [&](const char * key, double & value) {
        return get(key, text) && parse_hex_double(*text, value);
    };
    auto boolean = [&](const char * key, bool & value) {
        return get(key, text) && parse_bool(*text, value);
    };

    if (!u32("config.seed", config.seed)) return false;
    if (!u32("config.epochs", config.epochs)) return false;
    if (!u32("config.schedule_epochs", config.schedule_epochs)) return false;
    if (!u32("config.stop_after_epoch", config.stop_after_epoch)) return false;
    if (!u32("config.batch_size", config.batch_size)) return false;
    if (!u32("config.rank", config.rank)) return false;
    if (!boolean("config.use_adapter", config.use_adapter)) return false;
    if (!boolean("config.train_base", config.train_base)) return false;
    if (!get("config.optimizer", text) ||
        !parse_enum_int(*text, config.optimizer, 1)) return false;
    if (!get("config.schedule", text) ||
        !parse_enum_int(*text, config.schedule, 2)) return false;
    if (!dbl("config.learning_rate", config.learning_rate)) return false;
    if (!dbl("config.final_lr_ratio", config.final_lr_ratio)) return false;
    if (!u32("config.warmup_steps", config.warmup_steps)) return false;
    if (!dbl("config.weight_decay", config.weight_decay)) return false;
    if (!dbl("config.beta1", config.beta1)) return false;
    if (!dbl("config.beta2", config.beta2)) return false;
    if (!dbl("config.epsilon", config.epsilon)) return false;
    if (!dbl("config.grad_clip_norm", config.grad_clip_norm)) return false;
    if (!dbl("config.ce_weight", config.ce_weight)) return false;
    if (!dbl("config.dpo_weight", config.dpo_weight)) return false;
    if (!dbl("config.dpo_beta", config.dpo_beta)) return false;
    if (!u32("config.early_stop_patience", config.early_stop_patience)) return false;
    if (!dbl("config.early_stop_min_delta", config.early_stop_min_delta)) return false;
    if (!u32("config.calibration_bins", config.calibration_bins)) return false;
    return true;
}

void append_parameters(std::string & out, std::string_view prefix,
                       const Parameters & parameters) {
    append_kv(out, std::string(prefix) + ".feature_dim", u32_string(parameters.feature_dim));
    append_kv(out, std::string(prefix) + ".num_classes", u32_string(parameters.num_classes));
    append_kv(out, std::string(prefix) + ".rank", u32_string(parameters.rank));
    append_kv(out, std::string(prefix) + ".base.count",
              std::to_string(parameters.base.size()));
    append_kv(out, std::string(prefix) + ".base", hex_vector(parameters.base));
    append_kv(out, std::string(prefix) + ".adapter_a.count",
              std::to_string(parameters.adapter_a.size()));
    append_kv(out, std::string(prefix) + ".adapter_a", hex_vector(parameters.adapter_a));
    append_kv(out, std::string(prefix) + ".adapter_b.count",
              std::to_string(parameters.adapter_b.size()));
    append_kv(out, std::string(prefix) + ".adapter_b", hex_vector(parameters.adapter_b));
}

bool parse_parameters(const std::map<std::string, std::string> & fields,
                      std::string_view prefix, Parameters & parameters) noexcept {
    const std::string p(prefix);
    auto need = [&fields](const std::string & key, std::string & out) {
        const auto it = fields.find(key);
        if (it == fields.end()) return false;
        out = it->second;
        return true;
    };
    std::string text;
    if (!need(p + ".feature_dim", text) || !parse_u32(text, parameters.feature_dim)) return false;
    if (!need(p + ".num_classes", text) || !parse_u32(text, parameters.num_classes)) return false;
    if (!need(p + ".rank", text) || !parse_u32(text, parameters.rank)) return false;
    uint32_t count = 0;
    if (!need(p + ".base.count", text) || !parse_u32(text, count)) return false;
    if (!need(p + ".base", text) || !parse_hex_vector(text, parameters.base)) return false;
    if (parameters.base.size() != count) return false;
    if (!need(p + ".adapter_a.count", text) || !parse_u32(text, count)) return false;
    if (!need(p + ".adapter_a", text) || !parse_hex_vector(text, parameters.adapter_a)) return false;
    if (parameters.adapter_a.size() != count) return false;
    if (!need(p + ".adapter_b.count", text) || !parse_u32(text, count)) return false;
    if (!need(p + ".adapter_b", text) || !parse_hex_vector(text, parameters.adapter_b)) return false;
    if (parameters.adapter_b.size() != count) return false;
    return true;
}

Checkpoint make_checkpoint(uint32_t epoch, uint32_t step, const TrainConfig & config,
                           const std::string & dataset_digest, const Parameters & model,
                           const Parameters & reference, const std::vector<double> & m,
                           const std::vector<double> & v, double best_eval_loss,
                           uint32_t best_epoch, uint32_t stale_epochs) {
    Checkpoint checkpoint;
    checkpoint.epoch = epoch;
    checkpoint.step = step;
    checkpoint.config = config;
    checkpoint.dataset_sha256 = dataset_digest;
    checkpoint.parameters = model;
    checkpoint.reference = reference;
    checkpoint.adam_m = m;
    checkpoint.adam_v = v;
    checkpoint.best_eval_loss = best_eval_loss;
    checkpoint.best_epoch = best_epoch;
    checkpoint.stale_epochs = stale_epochs;
    checkpoint.weights_sha256 = parameters_sha256(model);
    checkpoint.checkpoint_sha256 = checkpoint_sha256(checkpoint);
    return checkpoint;
}

}  // namespace

std::string checkpoint_body(const Checkpoint & checkpoint) {
    std::string out;
    append_kv(out, "schema", "cyber-distill-checkpoint");
    append_kv(out, "schema_version", u32_string(checkpoint.schema_version));
    append_kv(out, "epoch", u32_string(checkpoint.epoch));
    append_kv(out, "step", u32_string(checkpoint.step));
    append_kv(out, "dataset_sha256", checkpoint.dataset_sha256);
    append_kv(out, "config_sha256", config_sha256(checkpoint.config));
    append_config_fields(out, checkpoint.config);
    append_parameters(out, "parameters", checkpoint.parameters);
    append_parameters(out, "reference", checkpoint.reference);
    append_kv(out, "adam_m.count", std::to_string(checkpoint.adam_m.size()));
    append_kv(out, "adam_m", hex_vector(checkpoint.adam_m));
    append_kv(out, "adam_v.count", std::to_string(checkpoint.adam_v.size()));
    append_kv(out, "adam_v", hex_vector(checkpoint.adam_v));
    append_kv(out, "best_eval_loss", hex_double(checkpoint.best_eval_loss));
    append_kv(out, "best_epoch", u32_string(checkpoint.best_epoch));
    append_kv(out, "stale_epochs", u32_string(checkpoint.stale_epochs));
    append_kv(out, "weights_sha256", checkpoint.weights_sha256);
    return out;
}

std::string checkpoint_sha256(const Checkpoint & checkpoint) {
    return sha256_hex(checkpoint_body(checkpoint));
}

std::string serialize_checkpoint(const Checkpoint & checkpoint) {
    std::string out = checkpoint_body(checkpoint);
    append_kv(out, "checkpoint_sha256", checkpoint_sha256(checkpoint));
    return out;
}

CheckpointReport verify_checkpoint(const Checkpoint & checkpoint) {
    CheckpointReport report;
    auto fail = [&report](Status status, const std::string & reason,
                          const std::string & detail) {
        report.status = status;
        report.token = status_token(status, reason);
        report.detail = detail;
        return report;
    };

    if (checkpoint.schema_version != kSchemaVersion) {
        return fail(Status::Rejected, "checkpoint-malformed", "schema version");
    }
    if (checkpoint.epoch == 0 || checkpoint.epoch > kMaxEpochs) {
        return fail(Status::Rejected, "checkpoint-malformed", "epoch out of range");
    }
    if (checkpoint.step > static_cast<uint32_t>(kMaxEpochs * kMaxExamples)) {
        return fail(Status::Rejected, "checkpoint-malformed", "step out of range");
    }
    if (!parameters_valid(checkpoint.parameters) ||
        !parameters_valid(checkpoint.reference)) {
        return fail(Status::Rejected, "checkpoint-malformed", "invalid parameters");
    }
    if (checkpoint.parameters.feature_dim != checkpoint.reference.feature_dim ||
        checkpoint.parameters.num_classes != checkpoint.reference.num_classes ||
        checkpoint.parameters.rank != checkpoint.reference.rank) {
        return fail(Status::Rejected, "checkpoint-malformed", "reference shape mismatch");
    }
    if (checkpoint.adam_m.size() != parameter_count(checkpoint.parameters) ||
        checkpoint.adam_v.size() != parameter_count(checkpoint.parameters)) {
        return fail(Status::Rejected, "checkpoint-malformed", "optimizer state size");
    }
    for (double value : checkpoint.adam_m) {
        if (!finite(value)) return fail(Status::Rejected, "checkpoint-malformed", "adam_m");
    }
    for (double value : checkpoint.adam_v) {
        if (!finite(value) || value < 0.0) {
            return fail(Status::Rejected, "checkpoint-malformed", "adam_v");
        }
    }
    if (!is_sha256_hex(checkpoint.dataset_sha256)) {
        return fail(Status::Rejected, "checkpoint-malformed", "dataset digest");
    }
    if (!finite(checkpoint.best_eval_loss) || checkpoint.best_epoch == 0 ||
        checkpoint.best_epoch > checkpoint.epoch ||
        checkpoint.stale_epochs > kMaxEpochs) {
        return fail(Status::Rejected, "checkpoint-malformed", "best/guard state");
    }
    const ConfigReport config = validate_config(checkpoint.config);
    if (!config.ok()) {
        return fail(Status::Rejected, "checkpoint-malformed", "invalid config");
    }
    if (checkpoint.weights_sha256 != parameters_sha256(checkpoint.parameters)) {
        return fail(Status::Rejected, "checkpoint-tamper", "weights digest mismatch");
    }
    const std::string expected = checkpoint_sha256(checkpoint);
    if (checkpoint.checkpoint_sha256 != expected) {
        return fail(Status::Rejected, "checkpoint-tamper", "body digest mismatch");
    }

    report.status = Status::Ok;
    report.token = "OBSERVED";
    report.detail = "checkpoint verified";
    report.checkpoint = checkpoint;
    return report;
}

CheckpointReport deserialize_checkpoint(std::string_view text) {
    CheckpointReport report;
    auto fail = [&report](Status status, const std::string & reason,
                          const std::string & detail) {
        report.status = status;
        report.token = status_token(status, reason);
        report.detail = detail;
        return report;
    };

    if (text.empty()) {
        return fail(Status::NoData, "checkpoint-missing", "empty checkpoint text");
    }
    if (text.size() > kMaxCheckpointBytes) {
        return fail(Status::Rejected, "checkpoint-too-large", "size ceiling");
    }
    if (text.back() != '\n') {
        return fail(Status::Rejected, "checkpoint-malformed", "missing trailing newline");
    }

    const std::size_t last_begin = text.rfind('\n', text.size() - 2);
    const std::size_t digest_begin = last_begin == std::string_view::npos ? 0 : last_begin + 1;
    const std::string_view digest_line = text.substr(digest_begin);
    const std::string_view prefix = "checkpoint_sha256=";
    if (digest_line.substr(0, prefix.size()) != prefix) {
        return fail(Status::Rejected, "checkpoint-malformed", "missing digest line");
    }
    const std::string_view provided_raw = digest_line.substr(prefix.size());
    std::string_view provided = provided_raw;
    if (!provided.empty() && provided.back() == '\n') provided.remove_suffix(1);
    if (!is_sha256_hex(provided)) {
        return fail(Status::Rejected, "checkpoint-malformed", "malformed digest");
    }
    const std::string_view body = text.substr(0, digest_begin);
    if (sha256_hex(body) != provided) {
        return fail(Status::Rejected, "checkpoint-tamper", "body digest mismatch");
    }

    std::map<std::string, std::string> fields;
    std::size_t begin = 0;
    while (begin < body.size()) {
        const std::size_t end = body.find('\n', begin);
        const std::string_view line = body.substr(begin, end - begin);
        const std::size_t eq = line.find('=');
        if (eq == std::string_view::npos) {
            return fail(Status::Rejected, "checkpoint-malformed", "line without '='");
        }
        const std::string key(line.substr(0, eq));
        if (key.empty()) {
            return fail(Status::Rejected, "checkpoint-malformed", "empty key");
        }
        if (!fields.emplace(key, std::string(line.substr(eq + 1))).second) {
            return fail(Status::Rejected, "checkpoint-malformed", "duplicate key");
        }
        begin = end + 1;
    }

    auto require = [&fields](const std::string & key, std::string & out) {
        const auto it = fields.find(key);
        if (it == fields.end()) return false;
        out = it->second;
        return true;
    };

    Checkpoint checkpoint;
    std::string text_value;
    if (!require("schema", text_value) || text_value != "cyber-distill-checkpoint") {
        return fail(Status::Rejected, "checkpoint-malformed", "schema");
    }
    if (!require("schema_version", text_value) ||
        !parse_u32(text_value, checkpoint.schema_version)) {
        return fail(Status::Rejected, "checkpoint-malformed", "schema_version");
    }
    if (!require("epoch", text_value) || !parse_u32(text_value, checkpoint.epoch)) {
        return fail(Status::Rejected, "checkpoint-malformed", "epoch");
    }
    if (!require("step", text_value) || !parse_u32(text_value, checkpoint.step)) {
        return fail(Status::Rejected, "checkpoint-malformed", "step");
    }
    if (!require("dataset_sha256", checkpoint.dataset_sha256)) {
        return fail(Status::Rejected, "checkpoint-malformed", "dataset_sha256");
    }
    if (!parse_config_fields(fields, checkpoint.config)) {
        return fail(Status::Rejected, "checkpoint-malformed", "config fields");
    }
    std::string stored_config_sha;
    if (!require("config_sha256", stored_config_sha)) {
        return fail(Status::Rejected, "checkpoint-malformed", "config_sha256");
    }
    if (stored_config_sha != config_sha256(checkpoint.config)) {
        return fail(Status::Rejected, "checkpoint-tamper", "config digest mismatch");
    }
    if (!parse_parameters(fields, "parameters", checkpoint.parameters) ||
        !parse_parameters(fields, "reference", checkpoint.reference)) {
        return fail(Status::Rejected, "checkpoint-malformed", "parameters");
    }
    uint32_t count = 0;
    if (!require("adam_m.count", text_value) || !parse_u32(text_value, count)) {
        return fail(Status::Rejected, "checkpoint-malformed", "adam_m.count");
    }
    if (!require("adam_m", text_value) ||
        !parse_hex_vector(text_value, checkpoint.adam_m) ||
        checkpoint.adam_m.size() != count) {
        return fail(Status::Rejected, "checkpoint-malformed", "adam_m");
    }
    if (!require("adam_v.count", text_value) || !parse_u32(text_value, count)) {
        return fail(Status::Rejected, "checkpoint-malformed", "adam_v.count");
    }
    if (!require("adam_v", text_value) ||
        !parse_hex_vector(text_value, checkpoint.adam_v) ||
        checkpoint.adam_v.size() != count) {
        return fail(Status::Rejected, "checkpoint-malformed", "adam_v");
    }
    if (!require("best_eval_loss", text_value) ||
        !parse_hex_double(text_value, checkpoint.best_eval_loss)) {
        return fail(Status::Rejected, "checkpoint-malformed", "best_eval_loss");
    }
    if (!require("best_epoch", text_value) || !parse_u32(text_value, checkpoint.best_epoch)) {
        return fail(Status::Rejected, "checkpoint-malformed", "best_epoch");
    }
    if (!require("stale_epochs", text_value) ||
        !parse_u32(text_value, checkpoint.stale_epochs)) {
        return fail(Status::Rejected, "checkpoint-malformed", "stale_epochs");
    }
    if (!require("weights_sha256", checkpoint.weights_sha256)) {
        return fail(Status::Rejected, "checkpoint-malformed", "weights_sha256");
    }
    checkpoint.checkpoint_sha256 = std::string(provided);
    return verify_checkpoint(checkpoint);
}

// ---------------------------------------------------------------------------
// Training loop
// ---------------------------------------------------------------------------

namespace {

void shuffle_indices(std::vector<std::size_t> & indices, uint64_t seed, uint32_t epoch) {
    uint64_t state = mix_seed(seed, static_cast<uint64_t>(epoch) + 1u);
    for (std::size_t i = indices.size(); i > 1; --i) {
        const std::size_t j = static_cast<std::size_t>(splitmix64(state) % i);
        std::swap(indices[i - 1], indices[j]);
    }
}

double learning_rate_at(const TrainConfig & config, uint32_t step,
                        uint32_t total_steps) noexcept {
    const double base = config.learning_rate;
    const double minimum = base * config.final_lr_ratio;
    if (config.schedule == ScheduleKind::Constant) return base;

    if (config.schedule == ScheduleKind::WarmupCosine && config.warmup_steps > 0 &&
        step <= config.warmup_steps) {
        return base * static_cast<double>(step) /
               static_cast<double>(config.warmup_steps);
    }
    const uint32_t decay_start =
        config.schedule == ScheduleKind::WarmupCosine ? config.warmup_steps + 1u : 1u;
    if (step <= decay_start) return base;
    const uint32_t span = total_steps > decay_start ? total_steps - decay_start : 1u;
    const double progress =
        clamp01(static_cast<double>(step - decay_start) / static_cast<double>(span));
    const double cosine = 0.5 * (1.0 + std::cos(3.14159265358979323846 * progress));
    return minimum + (base - minimum) * cosine;
}

void optimizer_step(std::vector<double> & parameters, const std::vector<double> & gradient,
                    std::vector<double> & m, std::vector<double> & v,
                    const std::vector<uint8_t> & active, const TrainConfig & config,
                    double learning_rate, uint32_t step) {
    double bias1 = 1.0;
    double bias2 = 1.0;
    if (config.optimizer == OptimizerKind::AdamW) {
        bias1 = 1.0 - std::pow(config.beta1, static_cast<double>(step));
        bias2 = 1.0 - std::pow(config.beta2, static_cast<double>(step));
    }
    for (std::size_t i = 0; i < parameters.size(); ++i) {
        if (!active[i]) continue;
        const double g = gradient[i];
        if (config.optimizer == OptimizerKind::AdamW) {
            m[i] = config.beta1 * m[i] + (1.0 - config.beta1) * g;
            v[i] = config.beta2 * v[i] + (1.0 - config.beta2) * g * g;
            const double mhat = m[i] / bias1;
            const double vhat = v[i] / bias2;
            parameters[i] -=
                learning_rate *
                (mhat / (std::sqrt(vhat) + config.epsilon) + config.weight_decay * parameters[i]);
        } else {
            parameters[i] -=
                learning_rate * (g + config.weight_decay * parameters[i]);
        }
    }
}

double gradient_norm(const std::vector<double> & gradient) noexcept {
    double sum = 0.0;
    for (double value : gradient) sum += value * value;
    return std::sqrt(sum);
}

}  // namespace

TrainResult train(const Dataset & dataset, const TrainConfig & config_in,
                  const Checkpoint * resume) {
    TrainResult result;

    const DatasetReport dataset_report = validate_dataset(dataset);
    if (!dataset_report.ok()) {
        result.status = dataset_report.status;
        result.token = dataset_report.token;
        result.detail = dataset_report.detail;
        return result;
    }
    const TrainConfig config = normalized_config(config_in);
    const ConfigReport config_report = validate_config(config);
    if (!config_report.ok()) {
        result.status = config_report.status;
        result.token = config_report.token;
        result.detail = config_report.detail;
        return result;
    }

    const uint32_t rank = config.use_adapter ? config.rank : 0;
    const uint32_t dim = dataset.feature_dim;
    const uint32_t classes = dataset.num_classes;

    std::vector<std::size_t> train_indices;
    for (std::size_t i = 0; i < dataset.examples.size(); ++i) {
        if (dataset.examples[i].split == "train") train_indices.push_back(i);
    }
    const std::size_t batches_per_epoch =
        (train_indices.size() + config.batch_size - 1) / config.batch_size;
    const uint32_t total_steps =
        static_cast<uint32_t>(config.schedule_epochs * batches_per_epoch);

    Parameters model;
    Parameters reference;
    std::vector<double> adam_m;
    std::vector<double> adam_v;
    uint32_t start_epoch = 1;
    uint32_t step = 0;
    uint32_t best_epoch = 0;
    uint32_t stale_epochs = 0;
    double best_eval = kNoValue;
    double previous_train_loss = kNoValue;

    if (resume != nullptr) {
        const CheckpointReport verified = verify_checkpoint(*resume);
        if (!verified.ok()) {
            result.status = verified.status;
            result.token = verified.token;
            result.detail = verified.detail;
            return result;
        }
        if (resume->dataset_sha256 != dataset_report.dataset_sha256) {
            result.status = Status::Rejected;
            result.token = status_token(Status::Rejected, "resume-dataset-mismatch");
            result.detail = "checkpoint was produced from a different dataset";
            return result;
        }
        if (!resume_compatible(config, resume->config)) {
            result.status = Status::Rejected;
            result.token = status_token(Status::Rejected, "resume-config-mismatch");
            result.detail = "checkpoint hyperparameters differ from requested config";
            return result;
        }
        if (resume->parameters.feature_dim != dim ||
            resume->parameters.num_classes != classes ||
            resume->parameters.rank != rank) {
            result.status = Status::Rejected;
            result.token = status_token(Status::Rejected, "resume-shape-mismatch");
            result.detail = "checkpoint model shape differs from dataset/config";
            return result;
        }
        model = resume->parameters;
        reference = resume->reference;
        adam_m = resume->adam_m;
        adam_v = resume->adam_v;
        step = resume->step;
        start_epoch = resume->epoch + 1;
        best_eval = resume->best_eval_loss;
        best_epoch = resume->best_epoch;
        stale_epochs = resume->stale_epochs;
        // Reconstruct the epoch-boundary train loss so the guard's
        // train-improved classification matches an uninterrupted run.
        const Metrics resumed_train =
            evaluate(model, reference, dataset, "train", config.calibration_bins,
                     config.dpo_beta);
        if (resumed_train.status == Status::Ok) previous_train_loss = resumed_train.loss;
    } else {
        model = initial_parameters(dim, classes, rank, config.seed);
        if (!parameters_valid(model)) {
            result.status = Status::Rejected;
            result.token = status_token(Status::Rejected, "invalid-initial-parameters");
            result.detail = "seeded initialisation failed";
            return result;
        }
        reference = model;
        adam_m.assign(parameter_count(model), 0.0);
        adam_v.assign(parameter_count(model), 0.0);
    }

    const uint32_t target_epoch =
        config.stop_after_epoch != 0 ? std::min(config.epochs, config.stop_after_epoch)
                                     : config.epochs;
    if (start_epoch > target_epoch) {
        result.status = Status::NoData;
        result.token = status_token(Status::NoData, "nothing-to-run");
        result.detail = "checkpoint epoch is already at or beyond the target";
        return result;
    }

    const std::size_t total_parameters = parameter_count(model);
    std::vector<uint8_t> active(total_parameters, 0);
    const std::size_t base_size = model.base.size();
    const std::size_t a_size = model.adapter_a.size();
    for (std::size_t i = 0; i < total_parameters; ++i) {
        const bool is_base = i < base_size;
        const bool is_a = i >= base_size && i < base_size + a_size;
        const bool is_b = i >= base_size + a_size;
        active[i] = ((is_base && config.train_base) || ((is_a || is_b) && rank != 0))
                        ? uint8_t{1}
                        : uint8_t{0};
    }

    std::vector<EpochRecord> history;
    std::string stop_reason = "epoch-budget";
    bool early_stopped = false;
    Checkpoint last_checkpoint;

    for (uint32_t epoch = start_epoch; epoch <= target_epoch; ++epoch) {
        std::vector<std::size_t> order = train_indices;
        shuffle_indices(order, config.seed, epoch);

        double max_grad_norm = 0.0;
        double last_lr = 0.0;
        bool failed = false;
        std::string failure_reason;

        for (std::size_t begin = 0; begin < order.size(); begin += config.batch_size) {
            const std::size_t end = std::min(order.size(), begin + config.batch_size);
            std::vector<Example> batch;
            batch.reserve(end - begin);
            for (std::size_t k = begin; k < end; ++k) batch.push_back(dataset.examples[order[k]]);

            const Objective objective = batch_objective(model, reference, batch, config);
            if (objective.gradient.size() != total_parameters ||
                !finite(objective.total_loss)) {
                failed = true;
                failure_reason = "nonfinite-objective";
                break;
            }
            bool gradient_finite = true;
            for (double value : objective.gradient) {
                if (!std::isfinite(value)) { gradient_finite = false; break; }
            }
            if (!gradient_finite) {
                failed = true;
                failure_reason = "nonfinite-gradient";
                break;
            }
            max_grad_norm = std::max(max_grad_norm, gradient_norm(objective.gradient));
            std::vector<double> gradient = objective.gradient;
            const double norm = gradient_norm(gradient);
            if (norm > config.grad_clip_norm && norm > 0.0) {
                const double scale = config.grad_clip_norm / norm;
                for (double & value : gradient) value *= scale;
            }
            ++step;
            last_lr = learning_rate_at(config, step, total_steps);
            std::vector<double> flat = pack_parameters(model);
            optimizer_step(flat, gradient, adam_m, adam_v, active, config, last_lr, step);
            model = unpack_parameters(flat, dim, classes, rank);
            if (!parameters_valid(model)) {
                failed = true;
                failure_reason = "nonfinite-parameters";
                break;
            }
        }
        if (failed) {
            result.status = Status::Rejected;
            result.token = status_token(Status::Rejected, failure_reason);
            result.detail = "training diverged at epoch " + std::to_string(epoch);
            return result;
        }

        const Metrics train_metrics =
            evaluate(model, reference, dataset, "train", config.calibration_bins, config.dpo_beta);
        const Metrics eval_metrics =
            evaluate(model, reference, dataset, "eval", config.calibration_bins, config.dpo_beta);
        if (train_metrics.status != Status::Ok || eval_metrics.status != Status::Ok) {
            result.status = Status::Rejected;
            result.token = status_token(Status::Rejected, "metrics-unavailable");
            result.detail = "could not evaluate epoch " + std::to_string(epoch);
            return result;
        }

        EpochRecord record;
        record.epoch = epoch;
        record.step = step;
        record.learning_rate = last_lr;
        record.train_loss = train_metrics.loss;
        record.train_dpo_loss = train_metrics.dpo_loss;
        record.train_accuracy = train_metrics.accuracy;
        record.eval_loss = eval_metrics.loss;
        record.eval_accuracy = eval_metrics.accuracy;
        record.eval_ece = eval_metrics.ece;
        record.eval_preference_accuracy = eval_metrics.preference_accuracy;
        record.grad_norm = max_grad_norm;
        history.push_back(record);

        const bool eval_improved =
            finite(eval_metrics.loss) &&
            (!finite(best_eval) || eval_metrics.loss < best_eval - config.early_stop_min_delta);
        const bool train_improved =
            !finite(previous_train_loss) || record.train_loss < previous_train_loss;
        previous_train_loss = record.train_loss;
        if (eval_improved) {
            best_eval = eval_metrics.loss;
            best_epoch = epoch;
            stale_epochs = 0;
        } else {
            ++stale_epochs;
        }

        last_checkpoint =
            make_checkpoint(epoch, step, config, dataset_report.dataset_sha256, model,
                            reference, adam_m, adam_v, best_eval, best_epoch, stale_epochs);

        const GuardAction action = guard_decide(train_improved, eval_improved, stale_epochs,
                                                config.early_stop_patience);
        if (action != GuardAction::Continue) {
            early_stopped = true;
            stop_reason = guard_action_name(action);
            break;
        }
    }

    const Metrics final_eval =
        evaluate(model, reference, dataset, "eval", config.calibration_bins, config.dpo_beta);
    result.status = Status::Ok;
    result.token = "OBSERVED";
    result.detail = early_stopped ? "training stopped by guard" : "training complete";
    result.parameters = model;
    result.final_eval = final_eval;
    result.history = std::move(history);
    result.checkpoint = last_checkpoint;
    result.epochs_completed = last_checkpoint.epoch;
    result.early_stopped = early_stopped;
    result.stop_reason = stop_reason;
    result.best_eval_loss = best_eval;
    result.best_epoch = best_epoch;
    result.parameters_sha256 = parameters_sha256(model);
    return result;
}

}  // namespace distill_train
}  // namespace cyber_llama
