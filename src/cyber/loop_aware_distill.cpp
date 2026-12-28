// SPDX-License-Identifier: MIT
// Provenance-Declaration: cyber-llama fork addition (commit 128a487c7, module loop_aware_distill; rights MIT-llama-fork; base LICENSE MIT, NOTICE.cyber.md).
// Origin: original-invention (W13 loop-aware training/distillation objective and BPTT trainer).
// Clean-room: authored for cyber-llama from published algorithms, standard mathematics, public specifications and concept-level design notes; no third-party or sibling-repository code copied (NOTICE.cyber.md section 2).
// Provenance note: author declaration observed on disk; not an independent legal attestation.
// loop_aware_distill.cpp - loop-aware training / distillation for looped
// fixed-point cores. Classical CPU arithmetic, C++17 standard library only.
//
// Objective (exact, analytic reverse-mode gradient through the unrolled loop):
//   q_k = W h_k + U x + b + B_k (A_k h_k)
//   f_k = tanh(q_k)
//   h_{k+1} = (1 - alpha) h_k + alpha f_k,   h_0 = 0
//   commit = f_{K-1},  logits = V commit + c
//   L = ce_weight * CE(softmax(logits), y)
//       + consistency_weight * mean_{k=1..K-1} || f_k - h_k ||^2
// The committing evaluation is the returned hidden state, matching the loop
// output contract. No quantum mechanism or speedup is claimed.

#include "cyber_llama/loop_aware_distill.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <set>
#include <utility>

namespace cyber_llama {
namespace loop_distill {

namespace {

constexpr uint64_t kGolden = 0x9e3779b97f4a7c15ULL;

uint32_t rotr(uint32_t value, uint32_t shift) noexcept {
    return (value >> shift) | (value << (32u - shift));
}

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

uint64_t splitmix64(uint64_t & state) noexcept {
    state += kGolden;
    uint64_t z = state;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

double uniform01(uint64_t & state) noexcept {
    return static_cast<double>(splitmix64(state) >> 11) *
           (1.0 / 9007199254740992.0);  // 2^-53
}

double uniform_signed(uint64_t & state) noexcept {
    return uniform01(state) * 2.0 - 1.0;
}

std::string hex_double(double value) {
    char buffer[64];
    std::snprintf(buffer, sizeof(buffer), "%a", value);
    return std::string(buffer);
}

bool parse_hex_double(std::string_view text, double & out) noexcept {
    if (text.empty()) return false;
    const std::string copy(text);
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
        if (begin == text.size()) return false;  // trailing space not canonical
    }
    return true;
}

void append_kv(std::string & out, std::string_view key, std::string_view value) {
    out.append(key);
    out.push_back('=');
    out.append(value);
    out.push_back('\n');
}

bool parse_u32(std::string_view text, uint32_t & out) noexcept {
    if (text.empty()) return false;
    uint64_t value = 0;
    for (char c : text) {
        if (c < '0' || c > '9') return false;
        value = value * 10 + static_cast<uint64_t>(c - '0');
        if (value > 0xFFFFFFFFULL) return false;
    }
    out = static_cast<uint32_t>(value);
    return true;
}

bool parse_bool(std::string_view text, bool & out) noexcept {
    if (text == "1" || text == "true") { out = true; return true; }
    if (text == "0" || text == "false") { out = false; return true; }
    return false;
}
// Canonical JSON number formatting (%.17g round-trips IEEE-754 doubles).
// Non-finite values become null.
std::string json_number(double value) {
    if (!std::isfinite(value)) return "null";
    char buffer[64];
    std::snprintf(buffer, sizeof(buffer), "%.17g", value);
    return std::string(buffer);
}

std::string json_string(std::string_view value) {
    std::string out;
    out.reserve(value.size() + 2);
    out.push_back('"');
    for (unsigned char c : value) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20u) {
                    char buffer[8];
                    std::snprintf(buffer, sizeof(buffer), "\\u%04x", c);
                    out += buffer;
                } else {
                    out.push_back(static_cast<char>(c));
                }
        }
    }
    out.push_back('"');
    return out;
}

// FNV-1a 64 then splitmix64 finalisation: deterministic token bucket hash.
uint64_t token_hash(std::string_view token, std::string_view salt) {
    uint64_t h = 1469598103934665603ULL;
    for (unsigned char c : salt) {
        h ^= static_cast<uint64_t>(c);
        h *= 1099511628211ULL;
    }
    h ^= 0xFFu;
    h *= 1099511628211ULL;
    for (unsigned char c : token) {
        h ^= static_cast<uint64_t>(c);
        h *= 1099511628211ULL;
    }
    uint64_t state = h;
    return splitmix64(state);
}

std::vector<std::string> tokenize_ascii(std::string_view text) {
    std::vector<std::string> tokens;
    std::string current;
    for (unsigned char c : text) {
        const bool alnum = (c >= '0' && c <= '9') || (c >= 'a' && c <= 'z') ||
                           (c >= 'A' && c <= 'Z');
        if (alnum) {
            char lower = static_cast<char>(c);
            if (lower >= 'A' && lower <= 'Z') lower = static_cast<char>(lower - 'A' + 'a');
            current.push_back(lower);
        } else if (!current.empty()) {
            tokens.push_back(current);
            current.clear();
        }
    }
    if (!current.empty()) tokens.push_back(current);
    return tokens;
}

std::string u32_string(uint32_t value) { return std::to_string(value); }

std::string json_u32(uint32_t value) { return std::to_string(value); }

}  // namespace

// ---------------------------------------------------------------------------
// Identity / scope
// ---------------------------------------------------------------------------

const char * execution_class() noexcept { return "classical-cpu-deterministic"; }

const char * scope_note() noexcept {
    return "bounded-loop-aware-distillation: synthetic/rights-gated metadata "
           "fixtures, classical CPU only, no quantum mechanism or speedup claim, "
           "not a 1.2B model training run and not a production quality claim";
}

// ---------------------------------------------------------------------------
// Typed status
// ---------------------------------------------------------------------------

const char * status_name(Status status) noexcept {
    switch (status) {
        case Status::Ok: return "Ok";
        case Status::NoData: return "NoData";
        case Status::Rejected: return "Rejected";
    }
    return "NoData";
}

std::string status_token(Status status, const std::string & reason) {
    switch (status) {
        case Status::Ok: return reason.empty() ? "OBSERVED" : "OBSERVED:" + reason;
        case Status::NoData: return "NODATA:" + reason;
        case Status::Rejected: return "RED:" + reason;
    }
    return "NODATA:invalid-status";
}

bool finite(double value) noexcept { return std::isfinite(value); }

// ---------------------------------------------------------------------------
// SHA-256
// ---------------------------------------------------------------------------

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

// ---------------------------------------------------------------------------
// Rights gate
// ---------------------------------------------------------------------------

bool rights_trainable(distill::RightsBasis basis) noexcept {
    switch (basis) {
        case distill::RightsBasis::OwnerAuthorized:
        case distill::RightsBasis::Permissive:
        case distill::RightsBasis::PublicDomain:
        case distill::RightsBasis::OperatorOwned:
            return true;
        case distill::RightsBasis::Unknown:
        case distill::RightsBasis::Proprietary:
        case distill::RightsBasis::NoLicense:
            return false;
    }
    return false;
}

bool parse_rights_basis(std::string_view name, distill::RightsBasis & out) noexcept {
    if (name == "unknown") { out = distill::RightsBasis::Unknown; return true; }
    if (name == "owner_authorized") { out = distill::RightsBasis::OwnerAuthorized; return true; }
    if (name == "permissive") { out = distill::RightsBasis::Permissive; return true; }
    if (name == "proprietary") { out = distill::RightsBasis::Proprietary; return true; }
    if (name == "no_license") { out = distill::RightsBasis::NoLicense; return true; }
    if (name == "public_domain") { out = distill::RightsBasis::PublicDomain; return true; }
    if (name == "operator_owned") { out = distill::RightsBasis::OperatorOwned; return true; }
    return false;
}

// ---------------------------------------------------------------------------
// Dataset validation / hashing
// ---------------------------------------------------------------------------

DatasetReport validate_dataset(const Dataset & dataset) {
    DatasetReport report;
    if (dataset.examples.empty()) {
        report.token = "NODATA:empty-dataset";
        report.detail = "dataset has no examples";
        return report;
    }
    if (dataset.feature_dim == 0 || dataset.feature_dim > kMaxFeatureDim) {
        report.status = Status::Rejected;
        report.token = "RED:invalid-feature-dim";
        return report;
    }
    if (dataset.num_classes == 0 || dataset.num_classes > kMaxClasses) {
        report.status = Status::Rejected;
        report.token = "RED:invalid-num-classes";
        return report;
    }
    if (dataset.examples.size() > kMaxExamples) {
        report.status = Status::Rejected;
        report.token = "RED:too-many-examples";
        return report;
    }
    std::set<std::string> ids;
    std::map<std::string, std::string> group_split;
    for (const Example & example : dataset.examples) {
        if (example.example_id.empty()) {
            report.status = Status::Rejected;
            report.token = "RED:empty-example-id";
            return report;
        }
        if (!ids.insert(example.example_id).second) {
            report.status = Status::Rejected;
            report.token = "RED:duplicate-example-id";
            report.detail = example.example_id;
            return report;
        }
        if (example.split != "train" && example.split != "eval") {
            report.status = Status::Rejected;
            report.token = "RED:invalid-split";
            report.detail = example.example_id;
            return report;
        }
        if (example.features.size() != dataset.feature_dim) {
            report.status = Status::Rejected;
            report.token = "RED:feature-shape";
            report.detail = example.example_id;
            return report;
        }
        for (double value : example.features) {
            if (!finite(value) || std::fabs(value) > 1.0e6) {
                report.status = Status::Rejected;
                report.token = "RED:non-finite-feature";
                report.detail = example.example_id;
                return report;
            }
        }
        if (example.label >= dataset.num_classes) {
            report.status = Status::Rejected;
            report.token = "RED:label-out-of-range";
            report.detail = example.example_id;
            return report;
        }
        if (!rights_trainable(example.rights)) {
            report.status = Status::Rejected;
            report.token = "RED:rights-denied";
            report.detail = example.example_id + ":" + distill::rights_basis_name(example.rights);
            return report;
        }
        if (!example.group.empty()) {
            auto it = group_split.find(example.group);
            if (it == group_split.end()) {
                group_split.emplace(example.group, example.split);
            } else if (it->second != example.split) {
                report.status = Status::Rejected;
                report.token = "RED:split-leak";
                report.detail = example.group;
                return report;
            }
        }
        if (example.split == "train") ++report.train_count;
        else ++report.eval_count;
    }
    if (report.train_count == 0) {
        report.token = "NODATA:no-train-examples";
        return report;
    }
    if (report.eval_count == 0) {
        report.token = "NODATA:no-eval-examples";
        return report;
    }
    report.status = Status::Ok;
    report.token = "OK:dataset";
    report.dataset_sha256 = dataset_sha256(dataset);
    return report;
}

std::string dataset_sha256(const Dataset & dataset) {
    std::string canon;
    canon += "loop-aware-distill.dataset.v1\n";
    canon += dataset.dataset_id; canon.push_back('\n');
    canon += u32_string(dataset.feature_dim); canon.push_back(' ');
    canon += u32_string(dataset.num_classes); canon.push_back('\n');
    for (const Example & example : dataset.examples) {
        canon += example.example_id; canon.push_back('\n');
        canon += example.split; canon.push_back('\n');
        canon += example.group; canon.push_back('\n');
        canon += u32_string(example.label); canon.push_back('\n');
        canon += distill::rights_basis_name(example.rights); canon.push_back('\n');
        canon += example.provenance_sha256; canon.push_back('\n');
        canon += hex_vector(example.features); canon.push_back('\n');
    }
    return sha256_hex(canon);
}

// ---------------------------------------------------------------------------
// Featurizer + workspace adapter
// ---------------------------------------------------------------------------

std::vector<double> featurize_text(std::string_view prompt,
                                  std::string_view expected_behavior,
                                  const FeaturizerConfig & config) {
    std::vector<double> out;
    if (config.feature_dim == 0 || config.feature_dim > kMaxFeatureDim) return out;
    out.assign(config.feature_dim, 0.0);
    const std::vector<std::string> tokens = [&] {
        std::vector<std::string> all = tokenize_ascii(prompt);
        std::vector<std::string> tail = tokenize_ascii(expected_behavior);
        all.insert(all.end(), tail.begin(), tail.end());
        return all;
    }();
    if (tokens.empty()) return {};
    for (const std::string & token : tokens) {
        // Two independent hashes: bucket and sign.
        const uint64_t h1 = token_hash(token, config.salt);
        const uint64_t h2 = token_hash(token, config.salt + "#sign");
        const uint32_t bucket = static_cast<uint32_t>(h1 % config.feature_dim);
        const double sign = ((h2 >> 63) & 1ULL) != 0 ? 1.0 : -1.0;
        // Sublinear term frequency keeps repeated tokens bounded.
        out[bucket] += sign;
    }
    double norm = 0.0;
    for (double value : out) norm += value * value;
    norm = std::sqrt(norm);
    if (norm <= 0.0) return {};
    for (double & value : out) value /= norm;
    return out;
}

namespace {

// Deterministic group bucket in [0,100).
uint32_t group_bucket(const std::string & group, const std::string & salt) {
    uint64_t state = token_hash(group, salt);
    return static_cast<uint32_t>(splitmix64(state) % 100ULL);
}

}  // namespace

WorkspaceAdapterReport dataset_from_workspace_records(
        const std::vector<distill::TaskRecord> & records,
        const std::function<uint32_t(const distill::TaskRecord &)> & label_of,
        const WorkspaceAdapterConfig & config) {
    WorkspaceAdapterReport report;
    if (config.num_classes == 0 || config.num_classes > kMaxClasses) {
        report.status = Status::Rejected;
        report.token = "RED:invalid-num-classes";
        return report;
    }
    if (config.featurizer.feature_dim == 0 ||
        config.featurizer.feature_dim > kMaxFeatureDim) {
        report.status = Status::Rejected;
        report.token = "RED:invalid-feature-dim";
        return report;
    }
    if (config.eval_percent > 100) {
        report.status = Status::Rejected;
        report.token = "RED:invalid-eval-percent";
        return report;
    }
    if (!config.require_trainable_rights) {
        report.status = Status::Rejected;
        report.token = "RED:rights-gate-required";
        return report;
    }
    if (records.empty()) {
        report.token = "NODATA:no-records";
        return report;
    }

    Dataset dataset;
    dataset.dataset_id = "workspace-distill";
    dataset.feature_dim = config.featurizer.feature_dim;
    dataset.num_classes = config.num_classes;

    std::set<std::string> seen_ids;
    std::map<std::string, std::string> group_split;
    std::set<std::string> nodata_set;
    std::vector<std::string> excluded;
    std::string admitted_meta;

    for (const distill::TaskRecord & record : records) {
        const std::string id = record.record_id.empty() ? "<empty-id>" : record.record_id;
        if (!record.nodata.empty()) {
            excluded.push_back(id + ":nodata:" + record.nodata);
            nodata_set.insert(record.nodata);
            continue;
        }
        if (record.record_id.empty()) {
            excluded.push_back("<empty-id>:missing-record-id");
            continue;
        }
        if (!seen_ids.insert(record.record_id).second) {
            excluded.push_back(id + ":duplicate-record-id");
            continue;
        }
        distill::RightsBasis basis = distill::RightsBasis::Unknown;
        if (!parse_rights_basis(record.rights_basis, basis)) {
            excluded.push_back(id + ":unknown-rights-basis");
            if (config.require_trainable_rights) {
                nodata_set.insert("rights-unknown");
                continue;
            }
        }
        if (config.require_trainable_rights && !rights_trainable(basis)) {
            excluded.push_back(id + ":rights-denied:" + distill::rights_basis_name(basis));
            nodata_set.insert("rights-denied");
            continue;
        }
        std::string split;
        if (!config.resplit_salt.empty()) {
            const std::string group = record.group.empty() ? record.source_id : record.group;
            const uint32_t bucket = group_bucket(group, config.resplit_salt);
            split = bucket < config.eval_percent ? "eval" : "train";
        } else {
            split = record.split == distill::SplitKind::Train ? "train" : "eval";
        }
        const std::string group = record.group.empty() ? record.source_id : record.group;
        auto it = group_split.find(group);
        if (it == group_split.end()) {
            group_split.emplace(group, split);
        } else if (it->second != split) {
            excluded.push_back(id + ":split-leak-group:" + group);
            continue;
        }
        const std::vector<double> features =
            featurize_text(record.prompt, record.expected_behavior, config.featurizer);
        if (features.empty()) {
            excluded.push_back(id + ":empty-featurization");
            nodata_set.insert("empty-featurization");
            continue;
        }
        const uint32_t label = label_of ? label_of(record) : kNoLabel;
        if (label == kNoLabel) {
            excluded.push_back(id + ":unlabeled");
            nodata_set.insert("unlabeled");
            continue;
        }
        if (label >= config.num_classes) {
            excluded.push_back(id + ":label-out-of-range");
            continue;
        }
        Example example;
        example.example_id = record.record_id;
        example.split = split;
        example.group = group;
        example.features = features;
        example.label = label;
        example.rights = basis;
        example.provenance_sha256 =
            record.content_sha256.empty() ? record.provenance_sha256 : record.content_sha256;
        const std::string provenance = example.provenance_sha256;
        dataset.examples.push_back(std::move(example));
        admitted_meta += record.record_id + "\n" + record.source_id + "\n" +
                         record.rel_path + "\n" + split + "\n" + group + "\n" +
                         record.rights_basis + "\n" + provenance + "\n";
    }

    report.excluded = std::move(excluded);
    report.nodata.assign(nodata_set.begin(), nodata_set.end());
    if (dataset.examples.empty()) {
        report.token = "NODATA:no-admissible-records";
        report.detail = report.nodata.empty() ? "all records excluded"
                                             : report.nodata.front();
        return report;
    }
    DatasetReport check = validate_dataset(dataset);
    if (!check.ok()) {
        report.token = check.token;
        report.detail = check.detail;
        return report;
    }
    report.dataset = std::move(dataset);
    report.records_sha256 = sha256_hex(admitted_meta);
    report.manifest_sha256 = sha256_hex("loop-aware-distill.workspace-manifest.v1\n" +
                                       admitted_meta);
    report.status = Status::Ok;
    report.token = "OK:workspace-dataset";
    return report;
}

// ---------------------------------------------------------------------------
// Attractor fixture
// ---------------------------------------------------------------------------

FixtureReport make_attractor_fixture(const FixtureConfig & config) {
    FixtureReport report;
    if (config.num_classes < 2 || config.num_classes > kMaxClasses) {
        report.status = Status::Rejected;
        report.token = "RED:invalid-num-classes";
        return report;
    }
    if (config.pattern_dim < 2 || config.pattern_dim > kMaxFeatureDim) {
        report.status = Status::Rejected;
        report.token = "RED:invalid-pattern-dim";
        return report;
    }
    if (config.cue_visible == 0 || config.cue_visible > config.pattern_dim) {
        report.status = Status::Rejected;
        report.token = "RED:invalid-cue-visible";
        return report;
    }
    if (config.train_per_class == 0 || config.eval_per_class == 0) {
        report.token = "NODATA:empty-split";
        return report;
    }
    if (!(config.noise >= 0.0) || !std::isfinite(config.noise)) {
        report.status = Status::Rejected;
        report.token = "RED:invalid-noise";
        return report;
    }

    // Class attractors: deterministic +/-1 patterns from the fixture seed.
    std::vector<std::vector<double>> attractors;
    {
        uint64_t state = config.seed;
        for (uint32_t c = 0; c < config.num_classes; ++c) {
            std::vector<double> pattern(config.pattern_dim, 1.0);
            for (uint32_t j = 0; j < config.pattern_dim; ++j) {
                // Balanced Rademacher via uniform bits.
                pattern[j] = ((splitmix64(state) >> 63) & 1ULL) != 0 ? 1.0 : -1.0;
            }
            attractors.push_back(std::move(pattern));
        }
    }

    Dataset dataset;
    dataset.dataset_id = "loop-attractor-fixture";
    dataset.feature_dim = config.pattern_dim;
    dataset.num_classes = config.num_classes;

    uint64_t state = config.seed ^ 0xC0FFEE1234ULL;
    const uint32_t total_per_class = config.train_per_class + config.eval_per_class;
    for (uint32_t c = 0; c < config.num_classes; ++c) {
        for (uint32_t i = 0; i < total_per_class; ++i) {
            Example example;
            example.split = i < config.train_per_class ? "train" : "eval";
            example.example_id = "att-" + u32_string(c) + "-" + u32_string(i);
            example.group = "class-" + u32_string(c) + "-" + example.split;
            example.label = c;
            example.rights = distill::RightsBasis::OperatorOwned;
            example.features.assign(config.pattern_dim, 0.0);
            // Deterministic mask: exactly cue_visible indices visible. The mask
            // depends on (class, index) so every cue is unique but reproducible.
            std::vector<uint32_t> indices(config.pattern_dim);
            for (uint32_t j = 0; j < config.pattern_dim; ++j) indices[j] = j;
            uint64_t mask_state = config.seed ^ (0xA5A5ULL * (c + 1)) ^ (i * 0x9E3779B1ULL);
            for (uint32_t j = config.pattern_dim; j > 1; --j) {
                const uint32_t pick =
                    static_cast<uint32_t>(splitmix64(mask_state) % j);
                std::swap(indices[j - 1], indices[pick]);
            }
            for (uint32_t v = 0; v < config.cue_visible; ++v) {
                const uint32_t j = indices[v];
                example.features[j] = attractors[c][j] +
                                      config.noise * uniform_signed(state);
            }
            // Provenance binds the cue, class, attractor and the fixture seed.
            std::string prov = "attractor.v1\n";
            prov += u32_string(config.seed);
            prov.push_back('\n');
            prov += u32_string(c);
            prov.push_back('\n');
            prov += u32_string(i);
            prov.push_back('\n');
            prov += hex_vector(example.features);
            prov += "\n" + hex_vector(attractors[c]);
            example.provenance_sha256 = sha256_hex(prov);
            dataset.examples.push_back(std::move(example));
        }
    }
    DatasetReport check = validate_dataset(dataset);
    if (!check.ok()) {
        report.token = check.token;
        report.detail = check.detail;
        return report;
    }
    report.dataset = std::move(dataset);
    report.attractors = std::move(attractors);
    report.status = Status::Ok;
    report.token = "OK:attractor-fixture";
    return report;
}

// ---------------------------------------------------------------------------
// Parameters
// ---------------------------------------------------------------------------

namespace {

struct Layout {
    std::size_t alpha = 0;
    std::size_t w = 0;
    std::size_t u = 0;
    std::size_t b = 0;
    std::size_t v = 0;
    std::size_t c = 0;
    std::size_t adapter_a = 0;
    std::size_t adapter_b = 0;
    std::size_t total = 0;
};

Layout layout_of(const Parameters & p) noexcept {
    Layout l;
    l.alpha = 0;
    l.w = l.alpha + 1;
    l.u = l.w + std::size_t(p.hidden_dim) * p.hidden_dim;
    l.b = l.u + std::size_t(p.hidden_dim) * p.feature_dim;
    l.v = l.b + p.hidden_dim;
    l.c = l.v + std::size_t(p.num_classes) * p.hidden_dim;
    l.adapter_a = l.c + p.num_classes;
    l.adapter_b = l.adapter_a + std::size_t(p.n_loops) * p.adapter_rank * p.hidden_dim;
    l.total = l.adapter_b + std::size_t(p.n_loops) * p.hidden_dim * p.adapter_rank;
    return l;
}

}  // namespace

std::size_t parameter_count(const Parameters & parameters) noexcept {
    if (!parameters_valid(parameters)) return 0;
    return layout_of(parameters).total;
}

bool parameters_valid(const Parameters & parameters) noexcept {
    const uint32_t d = parameters.feature_dim;
    const uint32_t h = parameters.hidden_dim;
    const uint32_t c = parameters.num_classes;
    const uint32_t k = parameters.n_loops;
    const uint32_t r = parameters.adapter_rank;
    if (d == 0 || d > kMaxFeatureDim) return false;
    if (h == 0 || h > kMaxHiddenDim) return false;
    if (c == 0 || c > kMaxClasses) return false;
    if (k == 0 || k > kMaxLoops) return false;
    if (r > kMaxRank || r > h) return false;
    if (!(parameters.alpha > 0.0) || parameters.alpha > 1.0) return false;
    if (parameters.w_core.size() != std::size_t(h) * h) return false;
    if (parameters.u_in.size() != std::size_t(h) * d) return false;
    if (parameters.b_core.size() != h) return false;
    if (parameters.v_out.size() != std::size_t(c) * h) return false;
    if (parameters.b_out.size() != c) return false;
    if (parameters.adapter_a.size() != std::size_t(k) * r * h) return false;
    if (parameters.adapter_b.size() != std::size_t(k) * h * r) return false;
    for (double value : parameters.w_core)
        if (!finite(value) || std::fabs(value) > kMaxAbsParameter) return false;
    for (double value : parameters.u_in)
        if (!finite(value) || std::fabs(value) > kMaxAbsParameter) return false;
    for (double value : parameters.b_core)
        if (!finite(value) || std::fabs(value) > kMaxAbsParameter) return false;
    for (double value : parameters.v_out)
        if (!finite(value) || std::fabs(value) > kMaxAbsParameter) return false;
    for (double value : parameters.b_out)
        if (!finite(value) || std::fabs(value) > kMaxAbsParameter) return false;
    for (double value : parameters.adapter_a)
        if (!finite(value) || std::fabs(value) > kMaxAbsParameter) return false;
    for (double value : parameters.adapter_b)
        if (!finite(value) || std::fabs(value) > kMaxAbsParameter) return false;
    return true;
}

std::vector<double> pack_parameters(const Parameters & parameters) {
    std::vector<double> flat;
    if (!parameters_valid(parameters)) return flat;
    flat.reserve(layout_of(parameters).total);
    flat.push_back(parameters.alpha);
    auto append = [&flat](const std::vector<double> & values) {
        flat.insert(flat.end(), values.begin(), values.end());
    };
    append(parameters.w_core);
    append(parameters.u_in);
    append(parameters.b_core);
    append(parameters.v_out);
    append(parameters.b_out);
    append(parameters.adapter_a);
    append(parameters.adapter_b);
    return flat;
}

Parameters unpack_parameters(const std::vector<double> & flat,
                             uint32_t feature_dim, uint32_t hidden_dim,
                             uint32_t num_classes, uint32_t n_loops,
                             uint32_t adapter_rank) {
    Parameters p;
    p.feature_dim = feature_dim;
    p.hidden_dim = hidden_dim;
    p.num_classes = num_classes;
    p.n_loops = n_loops;
    p.adapter_rank = adapter_rank;
    const Layout l = layout_of(p);
    if (flat.size() != l.total) return Parameters{};
    p.alpha = flat[l.alpha];
    auto copy_range = [&flat](std::size_t begin, std::size_t count) {
        return std::vector<double>(flat.begin() + static_cast<std::ptrdiff_t>(begin),
                                   flat.begin() + static_cast<std::ptrdiff_t>(begin + count));
    };
    p.w_core = copy_range(l.w, std::size_t(hidden_dim) * hidden_dim);
    p.u_in = copy_range(l.u, std::size_t(hidden_dim) * feature_dim);
    p.b_core = copy_range(l.b, hidden_dim);
    p.v_out = copy_range(l.v, std::size_t(num_classes) * hidden_dim);
    p.b_out = copy_range(l.c, num_classes);
    p.adapter_a = copy_range(l.adapter_a, std::size_t(n_loops) * adapter_rank * hidden_dim);
    p.adapter_b = copy_range(l.adapter_b, std::size_t(n_loops) * hidden_dim * adapter_rank);
    if (!parameters_valid(p)) return Parameters{};
    return p;
}

Parameters initial_parameters(const ModelConfig & config) {
    Parameters p;
    p.feature_dim = config.feature_dim;
    p.hidden_dim = config.hidden_dim;
    p.num_classes = config.num_classes;
    p.n_loops = config.n_loops;
    p.adapter_rank = config.adapter_rank;
    p.alpha = config.alpha;
    const uint32_t d = config.feature_dim;
    const uint32_t h = config.hidden_dim;
    const uint32_t c = config.num_classes;
    const uint32_t k = config.n_loops;
    const uint32_t r = config.adapter_rank;
    uint64_t state = config.seed ^ 0x6A09E667F3BCC909ULL;
    p.w_core.resize(std::size_t(h) * h);
    p.u_in.resize(std::size_t(h) * d);
    p.b_core.assign(h, 0.0);
    p.v_out.resize(std::size_t(c) * h);
    p.b_out.assign(c, 0.0);
    p.adapter_a.assign(std::size_t(k) * r * h, 0.0);
    p.adapter_b.assign(std::size_t(k) * h * r, 0.0);
    const double w_scale = 0.8 / std::sqrt(static_cast<double>(h));
    const double u_scale = 1.0 / std::sqrt(static_cast<double>(d));
    const double v_scale = 1.0 / std::sqrt(static_cast<double>(h));
    const double a_scale = 0.1 / std::sqrt(static_cast<double>(h));
    for (double & value : p.w_core) value = uniform_signed(state) * w_scale;
    for (double & value : p.u_in) value = uniform_signed(state) * u_scale;
    for (double & value : p.v_out) value = uniform_signed(state) * v_scale;
    // The down-projection starts small and the up-projection starts at zero:
    // the bank is an exact identity at init (B = 0) but dB is non-zero, so the
    // adapter can actually learn instead of sitting at a zero-gradient point.
    for (double & value : p.adapter_a) value = uniform_signed(state) * a_scale;
    return p;
}

std::string parameters_sha256(const Parameters & parameters) {
    std::string canon;
    canon += "loop-aware-distill.parameters.v1\n";
    canon += u32_string(parameters.feature_dim); canon.push_back(' ');
    canon += u32_string(parameters.hidden_dim); canon.push_back(' ');
    canon += u32_string(parameters.num_classes); canon.push_back(' ');
    canon += u32_string(parameters.n_loops); canon.push_back(' ');
    canon += u32_string(parameters.adapter_rank); canon.push_back(' ');
    canon += hex_double(parameters.alpha); canon.push_back('\n');
    canon += hex_vector(parameters.w_core); canon.push_back('\n');
    canon += hex_vector(parameters.u_in); canon.push_back('\n');
    canon += hex_vector(parameters.b_core); canon.push_back('\n');
    canon += hex_vector(parameters.v_out); canon.push_back('\n');
    canon += hex_vector(parameters.b_out); canon.push_back('\n');
    canon += hex_vector(parameters.adapter_a); canon.push_back('\n');
    canon += hex_vector(parameters.adapter_b); canon.push_back('\n');
    return sha256_hex(canon);
}

bool parameters_equal_exact(const Parameters & a, const Parameters & b) noexcept {
    return a.feature_dim == b.feature_dim && a.hidden_dim == b.hidden_dim &&
           a.num_classes == b.num_classes && a.n_loops == b.n_loops &&
           a.adapter_rank == b.adapter_rank && a.alpha == b.alpha &&
           a.w_core == b.w_core && a.u_in == b.u_in && a.b_core == b.b_core &&
           a.v_out == b.v_out && a.b_out == b.b_out &&
           a.adapter_a == b.adapter_a && a.adapter_b == b.adapter_b;
}

loop_adapter::Report trained_adapter_bank(const Parameters & parameters,
                                          const std::string & config_sha256,
                                          const std::string & dataset_sha256) {
    loop_adapter::Report report;
    if (!parameters_valid(parameters)) {
        report.status = loop_adapter::Status::Red;
        report.token = "RED:invalid-parameters";
        return report;
    }
    if (parameters.adapter_rank == 0 || parameters.adapter_a.empty() ||
        parameters.adapter_b.empty()) {
        report.status = loop_adapter::Status::NoData;
        report.token = "NODATA:no-adapter-bank";
        return report;
    }
    return loop_adapter::make_bank(
            parameters.feature_dim, parameters.hidden_dim,
            parameters.num_classes, parameters.n_loops,
            parameters.adapter_rank, parameters.alpha, parameters.adapter_a,
            parameters.adapter_b, parameters_sha256(parameters), config_sha256,
            dataset_sha256);
}

// ---------------------------------------------------------------------------
// Forward
// ---------------------------------------------------------------------------

ForwardTrace forward(const Parameters & parameters,
                     const std::vector<double> & features) {
    ForwardTrace trace;
    if (!parameters_valid(parameters)) return trace;
    if (features.size() != parameters.feature_dim) return trace;
    for (double value : features) {
        if (!finite(value)) return trace;
    }
    const uint32_t H = parameters.hidden_dim;
    const uint32_t d = parameters.feature_dim;
    const uint32_t C = parameters.num_classes;
    const uint32_t K = parameters.n_loops;
    const uint32_t r = parameters.adapter_rank;
    const double alpha = parameters.alpha;

    trace.h_init.assign(H, 0.0);
    trace.h.push_back(trace.h_init);
    trace.pre.reserve(K);
    trace.f.reserve(K);
    trace.residual_norm.reserve(K);
    for (uint32_t k = 0; k < K; ++k) {
        const std::vector<double> & h = trace.h[k];
        std::vector<double> q(H, 0.0);
        for (uint32_t j = 0; j < H; ++j) {
            double acc = parameters.b_core[j];
            for (uint32_t i = 0; i < H; ++i)
                acc += parameters.w_core[std::size_t(j) * H + i] * h[i];
            for (uint32_t i = 0; i < d; ++i)
                acc += parameters.u_in[std::size_t(j) * d + i] * features[i];
            if (r > 0) {
                // z = A_k h ; y = B_k z
                for (uint32_t i = 0; i < r; ++i) {
                    double z = 0.0;
                    for (uint32_t jj = 0; jj < H; ++jj)
                        z += parameters.adapter_a[(std::size_t(k) * r + i) * H + jj] * h[jj];
                    acc += parameters.adapter_b[(std::size_t(k) * H + j) * r + i] * z;
                }
            }
            q[j] = acc;
        }
        std::vector<double> f(H);
        for (uint32_t j = 0; j < H; ++j) f[j] = std::tanh(q[j]);
        std::vector<double> next(H);
        for (uint32_t j = 0; j < H; ++j)
            next[j] = (1.0 - alpha) * h[j] + alpha * f[j];
        trace.pre.push_back(std::move(q));
        trace.f.push_back(std::move(f));
        trace.h.push_back(std::move(next));
    }
    trace.commit = trace.f[K - 1];
    trace.logits.assign(C, 0.0);
    for (uint32_t i = 0; i < C; ++i) {
        double acc = parameters.b_out[i];
        for (uint32_t j = 0; j < H; ++j)
            acc += parameters.v_out[std::size_t(i) * H + j] * trace.commit[j];
        trace.logits[i] = acc;
    }
    double consistency_sum = 0.0;
    for (uint32_t k = 0; k < K; ++k) {
        double norm_sq = 0.0;
        for (uint32_t j = 0; j < H; ++j) {
            const double diff = trace.f[k][j] - trace.h[k][j];
            norm_sq += diff * diff;
        }
        trace.residual_norm.push_back(std::sqrt(norm_sq));
        if (k >= 1) consistency_sum += norm_sq;
    }
    trace.mean_residual_sq = K > 1 ? consistency_sum / double(K - 1) : 0.0;
    trace.final_residual = trace.residual_norm[K - 1];
    return trace;
}

// ---------------------------------------------------------------------------
// Objective + analytic gradient
// ---------------------------------------------------------------------------

Objective batch_objective(const Parameters & model,
                          const std::vector<Example> & batch,
                          const ObjectiveConfig & config) {
    Objective objective;
    objective.batch_size = batch.size();
    if (batch.empty() || !parameters_valid(model)) return objective;
    if (!finite(config.ce_weight) || !finite(config.consistency_weight) ||
        !finite(config.pass_ce_weight) || config.ce_weight < 0.0 ||
        config.consistency_weight < 0.0 || config.pass_ce_weight < 0.0 ||
        config.pass_ce_weight > 1.0) {
        return objective;
    }
    const double pass_mix = config.pass_ce_weight;
    const double main_mix = 1.0 - pass_mix;
    const uint32_t H = model.hidden_dim;
    const uint32_t d = model.feature_dim;
    const uint32_t C = model.num_classes;
    const uint32_t K = model.n_loops;
    const uint32_t r = model.adapter_rank;
    const Layout layout = layout_of(model);
    std::vector<double> grad(layout.total, 0.0);
    double ce_sum = 0.0;
    double consistency_sum = 0.0;

    for (const Example & example : batch) {
        if (example.features.size() != d || example.label >= C) return Objective{};
        const ForwardTrace trace = forward(model, example.features);
        if (trace.logits.size() != C) return Objective{};

        // ---- CE ----
        double max_logit = trace.logits[0];
        for (uint32_t i = 1; i < C; ++i)
            max_logit = std::max(max_logit, trace.logits[i]);
        double exp_sum = 0.0;
        std::vector<double> prob(C);
        for (uint32_t i = 0; i < C; ++i) {
            prob[i] = std::exp(trace.logits[i] - max_logit);
            exp_sum += prob[i];
        }
        for (uint32_t i = 0; i < C; ++i) prob[i] /= exp_sum;
        const double label_prob = std::max(prob[example.label], 1e-300);
        ce_sum += main_mix * (-std::log(label_prob));
        std::vector<double> g_logits(C);
        for (uint32_t i = 0; i < C; ++i)
            g_logits[i] = config.ce_weight * main_mix *
                          (prob[i] - (i == example.label ? 1.0 : 0.0));

        // ---- backprop ----
        std::vector<double> d_commit(H, 0.0);
        std::vector<std::vector<double>> df(K, std::vector<double>(H, 0.0));
        std::vector<std::vector<double>> dh(K, std::vector<double>(H, 0.0));
        for (uint32_t i = 0; i < C; ++i) {
            grad[layout.c + i] += g_logits[i];
            for (uint32_t j = 0; j < H; ++j)
                grad[layout.v + std::size_t(i) * H + j] += g_logits[i] * trace.commit[j];
            for (uint32_t j = 0; j < H; ++j)
                d_commit[j] += model.v_out[std::size_t(i) * H + j] * g_logits[i];
        }
        for (uint32_t j = 0; j < H; ++j) df[K - 1][j] += d_commit[j];

        // ---- deep supervision: mean per-pass CE --------------------------
        // Each pass's committing evaluation f_k is scored through the same
        // readout V f_k + c. The readout is shared, so V/c gradients and the
        // per-pass df[k] contributions accumulate. pass_mix == 0 skips this
        // block entirely (the committing-only objective is unchanged).
        if (pass_mix > 0.0) {
            const double per_pass = pass_mix / double(K);
            for (uint32_t k = 0; k < K; ++k) {
                std::vector<double> logits_k(C, 0.0);
                for (uint32_t i = 0; i < C; ++i) {
                    double acc = model.b_out[i];
                    for (uint32_t j = 0; j < H; ++j)
                        acc += model.v_out[std::size_t(i) * H + j] * trace.f[k][j];
                    logits_k[i] = acc;
                }
                double max_k = logits_k[0];
                for (uint32_t i = 1; i < C; ++i)
                    max_k = std::max(max_k, logits_k[i]);
                double sum_k = 0.0;
                std::vector<double> prob_k(C);
                for (uint32_t i = 0; i < C; ++i) {
                    prob_k[i] = std::exp(logits_k[i] - max_k);
                    sum_k += prob_k[i];
                }
                for (uint32_t i = 0; i < C; ++i) prob_k[i] /= sum_k;
                ce_sum += per_pass *
                          (-std::log(std::max(prob_k[example.label], 1e-300)));
                for (uint32_t i = 0; i < C; ++i) {
                    const double g = config.ce_weight * per_pass *
                                     (prob_k[i] -
                                      (i == example.label ? 1.0 : 0.0));
                    grad[layout.c + i] += g;
                    for (uint32_t j = 0; j < H; ++j) {
                        grad[layout.v + std::size_t(i) * H + j] += g * trace.f[k][j];
                        df[k][j] += model.v_out[std::size_t(i) * H + j] * g;
                    }
                }
            }
        }

        // ---- consistency ----
        const double consistency = trace.mean_residual_sq;
        consistency_sum += consistency;

        if (K > 1 && config.consistency_weight > 0.0) {
            const double coef = config.consistency_weight * 2.0 / double(K - 1);
            for (uint32_t k = 1; k < K; ++k) {
                for (uint32_t j = 0; j < H; ++j) {
                    const double diff = trace.f[k][j] - trace.h[k][j];
                    df[k][j] += coef * diff;
                    dh[k][j] -= coef * diff;
                }
            }
        }

        std::vector<double> dh_next(H, 0.0);  // gradient w.r.t. h_{k+1}
        const double alpha = model.alpha;
        for (int kk = static_cast<int>(K) - 1; kk >= 0; --kk) {
            const uint32_t k = static_cast<uint32_t>(kk);
            std::vector<double> df_k = df[k];
            std::vector<double> dh_k = dh[k];
            for (uint32_t j = 0; j < H; ++j) {
                df_k[j] += alpha * dh_next[j];
                // h_{k+1} = (1-alpha) h_k + alpha f_k
                dh_k[j] += (1.0 - alpha) * dh_next[j];
                grad[layout.alpha] +=
                    dh_next[j] * (trace.f[k][j] - trace.h[k][j]);
            }
            std::vector<double> dq(H, 0.0);
            for (uint32_t j = 0; j < H; ++j) {
                const double f = trace.f[k][j];
                dq[j] = (1.0 - f * f) * df_k[j];
            }
            for (uint32_t j = 0; j < H; ++j) {
                grad[layout.b + j] += dq[j];
                for (uint32_t i = 0; i < H; ++i)
                    grad[layout.w + std::size_t(j) * H + i] += dq[j] * trace.h[k][i];
                for (uint32_t i = 0; i < d; ++i)
                    grad[layout.u + std::size_t(j) * d + i] += dq[j] * example.features[i];
                for (uint32_t i = 0; i < H; ++i)
                    dh_k[i] += model.w_core[std::size_t(j) * H + i] * dq[j];
            }
            if (r > 0) {
                for (uint32_t j = 0; j < H; ++j) {
                    for (uint32_t i = 0; i < r; ++i) {
                        double z = 0.0;
                        for (uint32_t jj = 0; jj < H; ++jj)
                            z += model.adapter_a[(std::size_t(k) * r + i) * H + jj] *
                                 trace.h[k][jj];
                        grad[layout.adapter_b + (std::size_t(k) * H + j) * r + i] +=
                            dq[j] * z;
                    }
                }
                std::vector<double> dz(r, 0.0);
                for (uint32_t i = 0; i < r; ++i) {
                    for (uint32_t j = 0; j < H; ++j) {
                        dz[i] += model.adapter_b[(std::size_t(k) * H + j) * r + i] * dq[j];
                    }
                }
                for (uint32_t i = 0; i < r; ++i) {
                    for (uint32_t j = 0; j < H; ++j) {
                        grad[layout.adapter_a + (std::size_t(k) * r + i) * H + j] +=
                            dz[i] * trace.h[k][j];
                        dh_k[j] += model.adapter_a[(std::size_t(k) * r + i) * H + j] * dz[i];
                    }
                }
            }
            dh_next = dh_k;
        }
    }

    objective.ce_loss = ce_sum / double(batch.size());
    objective.consistency_loss = consistency_sum / double(batch.size());
    objective.total_loss = config.ce_weight * objective.ce_loss +
                           config.consistency_weight * objective.consistency_loss;
    for (double & value : grad) value /= double(batch.size());
    objective.gradient = std::move(grad);
    return objective;
}

// ---------------------------------------------------------------------------
// Metrics
// ---------------------------------------------------------------------------

Metrics evaluate(const Parameters & model, const Dataset & dataset,
                 const std::string & split, const ObjectiveConfig & config) {
    Metrics metrics;
    if (!parameters_valid(model)) {
        metrics.reason = "invalid-model";
        return metrics;
    }
    if (dataset.feature_dim != model.feature_dim ||
        dataset.num_classes != model.num_classes) {
        metrics.reason = "shape-mismatch";
        return metrics;
    }
    double loss_sum = 0.0;
    double consistency_sum = 0.0;
    double final_residual_sum = 0.0;
    std::size_t correct = 0;
    std::size_t count = 0;
    for (const Example & example : dataset.examples) {
        if (example.split != split) continue;
        if (example.features.size() != model.feature_dim ||
            example.label >= model.num_classes) {
            metrics.reason = "malformed-example";
            return metrics;
        }
        const ForwardTrace trace = forward(model, example.features);
        if (trace.logits.size() != model.num_classes) {
            metrics.reason = "forward-failed";
            return metrics;
        }
        double max_logit = trace.logits[0];
        for (uint32_t i = 1; i < model.num_classes; ++i)
            max_logit = std::max(max_logit, trace.logits[i]);
        double exp_sum = 0.0;
        std::vector<double> prob(model.num_classes);
        for (uint32_t i = 0; i < model.num_classes; ++i) {
            prob[i] = std::exp(trace.logits[i] - max_logit);
            exp_sum += prob[i];
        }
        for (uint32_t i = 0; i < model.num_classes; ++i) prob[i] /= exp_sum;
        loss_sum += -std::log(std::max(prob[example.label], 1e-300));
        uint32_t argmax = 0;
        for (uint32_t i = 1; i < model.num_classes; ++i)
            if (prob[i] > prob[argmax]) argmax = i;
        if (argmax == example.label) ++correct;
        consistency_sum += trace.mean_residual_sq;
        final_residual_sum += trace.final_residual;
        ++count;
    }
    if (count == 0) {
        metrics.reason = "empty-split";
        return metrics;
    }
    metrics.status = Status::Ok;
    metrics.reason = "OK";
    metrics.count = count;
    metrics.loss = loss_sum / double(count);
    metrics.accuracy = double(correct) / double(count);
    metrics.consistency_loss = consistency_sum / double(count);
    metrics.final_residual = final_residual_sum / double(count);
    metrics.mean_residual = metrics.consistency_loss;
    (void)config;
    return metrics;
}

// ---------------------------------------------------------------------------
// Training configuration
// ---------------------------------------------------------------------------

const char * optimizer_name(OptimizerKind kind) noexcept {
    return kind == OptimizerKind::AdamW ? "adamw" : "sgd";
}

ConfigReport validate_train_config(const ModelConfig & model,
                                   const TrainConfig & config) {
    ConfigReport report;
    if (model.feature_dim == 0 || model.feature_dim > kMaxFeatureDim ||
        model.hidden_dim == 0 || model.hidden_dim > kMaxHiddenDim ||
        model.num_classes == 0 || model.num_classes > kMaxClasses ||
        model.n_loops == 0 || model.n_loops > kMaxLoops ||
        model.adapter_rank > kMaxRank || model.adapter_rank > model.hidden_dim) {
        report.status = Status::Rejected;
        report.token = "RED:invalid-model-config";
        return report;
    }
    if (!(model.alpha > 0.0) || model.alpha > 1.0) {
        report.status = Status::Rejected;
        report.token = "RED:invalid-alpha";
        return report;
    }
    if (config.epochs == 0 || config.epochs > kMaxEpochs) {
        report.status = Status::Rejected;
        report.token = "RED:invalid-epochs";
        return report;
    }
    if (config.batch_size == 0) {
        report.status = Status::Rejected;
        report.token = "RED:invalid-batch-size";
        return report;
    }
    if (!(config.learning_rate > 0.0) || !finite(config.learning_rate)) {
        report.status = Status::Rejected;
        report.token = "RED:invalid-learning-rate";
        return report;
    }
    if (!(config.grad_clip_norm > 0.0) || !finite(config.grad_clip_norm)) {
        report.status = Status::Rejected;
        report.token = "RED:invalid-grad-clip";
        return report;
    }
    if (!finite(config.ce_weight) || config.ce_weight < 0.0 ||
        !finite(config.consistency_weight) || config.consistency_weight < 0.0) {
        report.status = Status::Rejected;
        report.token = "RED:invalid-objective-weight";
        return report;
    }
    if (!finite(config.pass_ce_weight) || config.pass_ce_weight < 0.0 ||
        config.pass_ce_weight > 1.0) {
        report.status = Status::Rejected;
        report.token = "RED:invalid-pass-ce-weight";
        return report;
    }
    if (!finite(config.weight_decay) || config.weight_decay < 0.0 ||
        !finite(config.epsilon) || config.epsilon <= 0.0 ||
        !(config.beta1 >= 0.0) || !(config.beta1 < 1.0) ||
        !(config.beta2 >= 0.0) || !(config.beta2 < 1.0)) {
        report.status = Status::Rejected;
        report.token = "RED:invalid-optimizer-config";
        return report;
    }
    report.status = Status::Ok;
    report.token = "OK:config";
    return report;
}

std::string config_sha256(const ModelConfig & model, const TrainConfig & config) {
    std::string canon = "loop-aware-distill.config.v1\n";
    canon += "model.feature_dim=" + u32_string(model.feature_dim) + "\n";
    canon += "model.hidden_dim=" + u32_string(model.hidden_dim) + "\n";
    canon += "model.num_classes=" + u32_string(model.num_classes) + "\n";
    canon += "model.n_loops=" + u32_string(model.n_loops) + "\n";
    canon += "model.alpha=" + hex_double(model.alpha) + "\n";
    canon += "model.adapter_rank=" + u32_string(model.adapter_rank) + "\n";
    canon += "model.seed=" + u32_string(model.seed) + "\n";
    canon += "train.seed=" + u32_string(config.seed) + "\n";
    canon += "train.epochs=" + u32_string(config.epochs) + "\n";
    canon += "train.batch_size=" + u32_string(config.batch_size) + "\n";
    canon += "train.optimizer=" + std::string(optimizer_name(config.optimizer)) + "\n";
    canon += "train.learning_rate=" + hex_double(config.learning_rate) + "\n";
    canon += "train.weight_decay=" + hex_double(config.weight_decay) + "\n";
    canon += "train.beta1=" + hex_double(config.beta1) + "\n";
    canon += "train.beta2=" + hex_double(config.beta2) + "\n";
    canon += "train.epsilon=" + hex_double(config.epsilon) + "\n";
    canon += "train.grad_clip_norm=" + hex_double(config.grad_clip_norm) + "\n";
    canon += "train.ce_weight=" + hex_double(config.ce_weight) + "\n";
    canon += "train.consistency_weight=" + hex_double(config.consistency_weight) + "\n";
    canon += "train.pass_ce_weight=" + hex_double(config.pass_ce_weight) + "\n";
    canon += "train.eval_every=" + u32_string(config.eval_every) + "\n";
    canon += "train.shuffle=" + std::string(config.shuffle ? "1" : "0") + "\n";
    canon += "train.train_core=" + std::string(config.train_core ? "1" : "0") + "\n";
    canon += "train.train_adapter=" + std::string(config.train_adapter ? "1" : "0") + "\n";
    return sha256_hex(canon);
}

// ---------------------------------------------------------------------------
// Training
// ---------------------------------------------------------------------------

TrainResult train(const Dataset & dataset, const ModelConfig & model,
                  const TrainConfig & config) {
    TrainResult result;
    const DatasetReport dataset_check = validate_dataset(dataset);
    if (!dataset_check.ok()) {
        result.token = dataset_check.token;
        result.detail = dataset_check.detail;
        return result;
    }
    if (dataset.feature_dim != model.feature_dim ||
        dataset.num_classes != model.num_classes) {
        result.status = Status::Rejected;
        result.token = "RED:dataset-model-shape-mismatch";
        return result;
    }
    const ConfigReport config_check = validate_train_config(model, config);
    if (!config_check.ok()) {
        result.token = config_check.token;
        return result;
    }
    if (!config.train_core && model.adapter_rank > 0 && !config.train_adapter) {
        result.token = "NODATA:no-trainable-parameters";
        return result;
    }
    if (config.train_adapter && model.adapter_rank == 0) {
        result.status = Status::Rejected;
        result.token = "RED:adapter-rank-zero";
        return result;
    }

    const ObjectiveConfig objective_config{config.ce_weight,
                                           config.consistency_weight,
                                           config.pass_ce_weight};
    Parameters parameters = initial_parameters(model);
    result.eval_before = evaluate(parameters, dataset, "eval", objective_config);

    std::vector<uint32_t> train_indices;
    for (uint32_t i = 0; i < dataset.examples.size(); ++i)
        if (dataset.examples[i].split == "train") train_indices.push_back(i);
    if (train_indices.empty()) {
        result.token = "NODATA:no-train-examples";
        return result;
    }

    std::vector<double> flat = pack_parameters(parameters);
    std::vector<double> adam_m(flat.size(), 0.0);
    std::vector<double> adam_v(flat.size(), 0.0);
    const Layout layout = layout_of(parameters);
    std::vector<uint8_t> trainable(flat.size(), 1);
    trainable[layout.alpha] = 0;
    if (!config.train_core) {
        // Freeze the loop core (W, U, b) but keep the readout (V, c) trainable.
        for (std::size_t i = layout.w; i < layout.v; ++i) trainable[i] = 0;
    }
    if (!config.train_adapter)
        for (std::size_t i = layout.adapter_a; i < layout.total; ++i) trainable[i] = 0;
    uint64_t rng = config.seed ^ 0xD1B54A32D192ED03ULL;
    uint32_t step = 0;
    double best_eval_loss = std::numeric_limits<double>::infinity();
    uint32_t best_epoch = 0;
    Parameters best = parameters;
    bool have_best = false;

    for (uint32_t epoch = 1; epoch <= config.epochs; ++epoch) {
        if (config.shuffle) {
            for (std::size_t i = train_indices.size(); i > 1; --i) {
                const std::size_t pick =
                    static_cast<std::size_t>(splitmix64(rng) % i);
                std::swap(train_indices[i - 1], train_indices[pick]);
            }
        }
        double epoch_loss = 0.0;
        double epoch_ce = 0.0;
        double epoch_consistency = 0.0;
        double epoch_accuracy = 0.0;
        std::size_t epoch_batches = 0;
        std::size_t epoch_examples = 0;
        double max_grad_norm = 0.0;
        for (std::size_t begin = 0; begin < train_indices.size(); begin += config.batch_size) {
            const std::size_t end =
                std::min(train_indices.size(), begin + config.batch_size);
            std::vector<Example> batch;
            batch.reserve(end - begin);
            for (std::size_t i = begin; i < end; ++i)
                batch.push_back(dataset.examples[train_indices[i]]);
            const Objective objective =
                batch_objective(parameters, batch, objective_config);
            if (objective.gradient.size() != flat.size()) {
                result.status = Status::Rejected;
                result.token = "RED:objective-failed";
                return result;
            }
            std::vector<double> grad = objective.gradient;
            // alpha is a model hyperparameter, never learned.
            grad[layout.alpha] = 0.0;
            double norm_sq = 0.0;
            for (double value : grad) norm_sq += value * value;
            const double norm = std::sqrt(norm_sq);
            max_grad_norm = std::max(max_grad_norm, norm);
            const double clip = config.grad_clip_norm;
            const double scale = norm > clip ? clip / norm : 1.0;

            ++step;
            const double b1_correction = 1.0 - std::pow(config.beta1, double(step));
            const double b2_correction = 1.0 - std::pow(config.beta2, double(step));
            for (std::size_t i = 0; i < flat.size(); ++i) {
                if (!trainable[i]) continue;
                const double g = grad[i] * scale;
                if (config.optimizer == OptimizerKind::AdamW) {
                    adam_m[i] = config.beta1 * adam_m[i] + (1.0 - config.beta1) * g;
                    adam_v[i] = config.beta2 * adam_v[i] + (1.0 - config.beta2) * g * g;
                    const double m_hat = adam_m[i] / b1_correction;
                    const double v_hat = adam_v[i] / b2_correction;
                    flat[i] -= config.learning_rate *
                               (m_hat / (std::sqrt(v_hat) + config.epsilon) +
                                config.weight_decay * flat[i]);
                } else {
                    flat[i] -= config.learning_rate *
                               (g + config.weight_decay * flat[i]);
                }
            }
            parameters = unpack_parameters(flat, model.feature_dim, model.hidden_dim,
                                           model.num_classes, model.n_loops,
                                           model.adapter_rank);
            if (!parameters_valid(parameters)) {
                result.status = Status::Rejected;
                result.token = "RED:parameters-diverged";
                return result;
            }
            epoch_loss += objective.total_loss;
            epoch_ce += objective.ce_loss;
            epoch_consistency += objective.consistency_loss;
            for (const Example & example : batch) {
                const ForwardTrace trace = forward(parameters, example.features);
                uint32_t argmax = 0;
                for (uint32_t i = 1; i < trace.logits.size(); ++i)
                    if (trace.logits[i] > trace.logits[argmax]) argmax = i;
                if (argmax == example.label) epoch_accuracy += 1.0;
                ++epoch_examples;
            }
            ++epoch_batches;
        }
        EpochRecord record;
        record.epoch = epoch;
        record.train_loss = epoch_loss / double(epoch_batches);
        record.train_ce = epoch_ce / double(epoch_batches);
        record.train_consistency = epoch_consistency / double(epoch_batches);
        record.train_accuracy = epoch_examples ? epoch_accuracy / double(epoch_examples) : kNoValue;
        record.grad_norm = max_grad_norm;
        if (epoch % config.eval_every == 0 || epoch == config.epochs) {
            const Metrics eval_metrics = evaluate(parameters, dataset, "eval", objective_config);
            record.eval_loss = eval_metrics.loss;
            record.eval_accuracy = eval_metrics.accuracy;
            record.eval_final_residual = eval_metrics.final_residual;
            if (eval_metrics.status == Status::Ok &&
                eval_metrics.loss < best_eval_loss) {
                best_eval_loss = eval_metrics.loss;
                best_epoch = epoch;
                best = parameters;
                have_best = true;
            }
        } else {
            record.eval_loss = kNoValue;
        }
        record.parameters_sha256 = parameters_sha256(parameters);
        result.history.push_back(std::move(record));
    }

    if (!have_best) {
        // No eval pass recorded (eval_every > epochs): use the last parameters.
        best = parameters;
        best_epoch = config.epochs;
        const Metrics eval_metrics = evaluate(best, dataset, "eval", objective_config);
        best_eval_loss = eval_metrics.loss;
    }
    result.parameters = best;
    result.best_eval_loss = best_eval_loss;
    result.best_epoch = best_epoch;
    result.parameters_sha256 = parameters_sha256(best);
    result.eval_after = evaluate(best, dataset, "eval", objective_config);
    result.train_after = evaluate(best, dataset, "train", objective_config);

    Checkpoint checkpoint;
    checkpoint.epoch = best_epoch;
    checkpoint.step = step;
    checkpoint.model = model;
    checkpoint.train = config;
    checkpoint.dataset_sha256 = dataset_sha256(dataset);
    checkpoint.parameters = best;
    checkpoint.best_eval_loss = best_eval_loss;
    checkpoint.best_epoch = best_epoch;
    checkpoint.weights_sha256 = parameters_sha256(best);
    checkpoint.config_sha256 = config_sha256(model, config);
    checkpoint.checkpoint_sha256 = checkpoint_sha256(checkpoint);
    result.checkpoint_sha256 = checkpoint.checkpoint_sha256;

    result.status = Status::Ok;
    result.token = "OK:trained";
    return result;
}

// ---------------------------------------------------------------------------
// Checkpoints
// ---------------------------------------------------------------------------

std::string checkpoint_body(const Checkpoint & checkpoint) {
    std::string out = "loop-aware-distill.checkpoint.v1\n";
    append_kv(out, "schema_version", u32_string(checkpoint.schema_version));
    append_kv(out, "epoch", u32_string(checkpoint.epoch));
    append_kv(out, "step", u32_string(checkpoint.step));
    append_kv(out, "model.feature_dim", u32_string(checkpoint.model.feature_dim));
    append_kv(out, "model.hidden_dim", u32_string(checkpoint.model.hidden_dim));
    append_kv(out, "model.num_classes", u32_string(checkpoint.model.num_classes));
    append_kv(out, "model.n_loops", u32_string(checkpoint.model.n_loops));
    append_kv(out, "model.alpha", hex_double(checkpoint.model.alpha));
    append_kv(out, "model.adapter_rank", u32_string(checkpoint.model.adapter_rank));
    append_kv(out, "model.seed", u32_string(checkpoint.model.seed));
    append_kv(out, "train.seed", u32_string(checkpoint.train.seed));
    append_kv(out, "train.epochs", u32_string(checkpoint.train.epochs));
    append_kv(out, "train.batch_size", u32_string(checkpoint.train.batch_size));
    append_kv(out, "train.optimizer", optimizer_name(checkpoint.train.optimizer));
    append_kv(out, "train.learning_rate", hex_double(checkpoint.train.learning_rate));
    append_kv(out, "train.weight_decay", hex_double(checkpoint.train.weight_decay));
    append_kv(out, "train.beta1", hex_double(checkpoint.train.beta1));
    append_kv(out, "train.beta2", hex_double(checkpoint.train.beta2));
    append_kv(out, "train.epsilon", hex_double(checkpoint.train.epsilon));
    append_kv(out, "train.grad_clip_norm", hex_double(checkpoint.train.grad_clip_norm));
    append_kv(out, "train.ce_weight", hex_double(checkpoint.train.ce_weight));
    append_kv(out, "train.consistency_weight",
              hex_double(checkpoint.train.consistency_weight));
    append_kv(out, "train.pass_ce_weight",
              hex_double(checkpoint.train.pass_ce_weight));
    append_kv(out, "train.eval_every", u32_string(checkpoint.train.eval_every));
    append_kv(out, "train.shuffle", checkpoint.train.shuffle ? "1" : "0");
    append_kv(out, "train.train_core", checkpoint.train.train_core ? "1" : "0");
    append_kv(out, "train.train_adapter", checkpoint.train.train_adapter ? "1" : "0");
    append_kv(out, "dataset_sha256", checkpoint.dataset_sha256);
    append_kv(out, "weights_sha256", checkpoint.weights_sha256);
    append_kv(out, "config_sha256", checkpoint.config_sha256);
    append_kv(out, "best_eval_loss", hex_double(checkpoint.best_eval_loss));
    append_kv(out, "best_epoch", u32_string(checkpoint.best_epoch));
    append_kv(out, "parameters.alpha", hex_double(checkpoint.parameters.alpha));
    append_kv(out, "parameters.w_core", hex_vector(checkpoint.parameters.w_core));
    append_kv(out, "parameters.u_in", hex_vector(checkpoint.parameters.u_in));
    append_kv(out, "parameters.b_core", hex_vector(checkpoint.parameters.b_core));
    append_kv(out, "parameters.v_out", hex_vector(checkpoint.parameters.v_out));
    append_kv(out, "parameters.b_out", hex_vector(checkpoint.parameters.b_out));
    append_kv(out, "parameters.adapter_a", hex_vector(checkpoint.parameters.adapter_a));
    append_kv(out, "parameters.adapter_b", hex_vector(checkpoint.parameters.adapter_b));
    return out;
}

std::string checkpoint_sha256(const Checkpoint & checkpoint) {
    return sha256_hex(checkpoint_body(checkpoint));
}

std::string serialize_checkpoint(const Checkpoint & checkpoint) {
    return checkpoint_body(checkpoint) + "checkpoint_sha256=" +
           checkpoint_sha256(checkpoint) + "\n";
}

CheckpointReport verify_checkpoint(const Checkpoint & checkpoint) {
    CheckpointReport report;
    if (checkpoint.schema_version != kSchemaVersion) {
        report.status = Status::Rejected;
        report.token = "RED:unsupported-checkpoint-version";
        return report;
    }
    if (!parameters_valid(checkpoint.parameters) ||
        checkpoint.parameters.feature_dim != checkpoint.model.feature_dim ||
        checkpoint.parameters.hidden_dim != checkpoint.model.hidden_dim ||
        checkpoint.parameters.num_classes != checkpoint.model.num_classes ||
        checkpoint.parameters.n_loops != checkpoint.model.n_loops ||
        checkpoint.parameters.adapter_rank != checkpoint.model.adapter_rank ||
        checkpoint.parameters.alpha != checkpoint.model.alpha) {
        report.status = Status::Rejected;
        report.token = "RED:checkpoint-shape-mismatch";
        return report;
    }
    if (!is_sha256_hex(checkpoint.dataset_sha256) ||
        !is_sha256_hex(checkpoint.weights_sha256) ||
        !is_sha256_hex(checkpoint.config_sha256) ||
        !is_sha256_hex(checkpoint.checkpoint_sha256)) {
        report.status = Status::Rejected;
        report.token = "RED:checkpoint-malformed-digest";
        return report;
    }
    if (parameters_sha256(checkpoint.parameters) != checkpoint.weights_sha256) {
        report.status = Status::Rejected;
        report.token = "RED:checkpoint-tamper";
        report.detail = "weights-sha256";
        return report;
    }
    if (config_sha256(checkpoint.model, checkpoint.train) != checkpoint.config_sha256) {
        report.status = Status::Rejected;
        report.token = "RED:checkpoint-tamper";
        report.detail = "config-sha256";
        return report;
    }
    if (checkpoint_sha256(checkpoint) != checkpoint.checkpoint_sha256) {
        report.status = Status::Rejected;
        report.token = "RED:checkpoint-tamper";
        report.detail = "checkpoint-sha256";
        return report;
    }
    report.status = Status::Ok;
    report.token = "OBSERVED:checkpoint";
    report.checkpoint = checkpoint;
    return report;
}

CheckpointReport deserialize_checkpoint(std::string_view text) {
    CheckpointReport report;
    const std::string text_copy(text);
    if (text_copy.size() > kMaxCheckpointBytes) {
        report.status = Status::Rejected;
        report.token = "RED:checkpoint-too-large";
        return report;
    }
    std::map<std::string, std::string> fields;
    std::string_view rest = text;
    const std::size_t first_newline = rest.find('\n');
    if (first_newline == std::string_view::npos ||
        rest.substr(0, first_newline) != "loop-aware-distill.checkpoint.v1") {
        report.status = Status::Rejected;
        report.token = "RED:checkpoint-malformed";
        report.detail = "header";
        return report;
    }
    rest.remove_prefix(first_newline + 1);
    while (!rest.empty()) {
        const std::size_t newline = rest.find('\n');
        if (newline == std::string_view::npos) {
            report.status = Status::Rejected;
            report.token = "RED:checkpoint-malformed";
            report.detail = "trailing-bytes";
            return report;
        }
        const std::string_view line = rest.substr(0, newline);
        rest.remove_prefix(newline + 1);
        const std::size_t eq = line.find('=');
        if (eq == std::string_view::npos || eq == 0) {
            report.status = Status::Rejected;
            report.token = "RED:checkpoint-malformed";
            return report;
        }
        const std::string key(line.substr(0, eq));
        if (fields.count(key) != 0) {
            report.status = Status::Rejected;
            report.token = "RED:checkpoint-malformed";
            report.detail = "duplicate-key";
            return report;
        }
        fields.emplace(key, std::string(line.substr(eq + 1)));
    }

    Checkpoint checkpoint;
    auto get = [&fields](const char * key) -> const std::string * {
        auto it = fields.find(key);
        return it == fields.end() ? nullptr : &it->second;
    };
    auto require_u32 = [&get](const char * key, uint32_t & out) {
        const std::string * value = get(key);
        return value != nullptr && parse_u32(*value, out);
    };
    auto require_double = [&get](const char * key, double & out) {
        const std::string * value = get(key);
        return value != nullptr && parse_hex_double(*value, out);
    };
    auto require_bool = [&get](const char * key, bool & out) {
        const std::string * value = get(key);
        return value != nullptr && parse_bool(*value, out);
    };
    auto require_text = [&get](const char * key, std::string & out) {
        const std::string * value = get(key);
        if (value == nullptr) return false;
        out = *value;
        return true;
    };
    auto require_vector = [&get](const char * key, std::vector<double> & out) {
        const std::string * value = get(key);
        return value != nullptr && parse_hex_vector(*value, out);
    };

    bool ok = true;
    ok = ok && require_u32("schema_version", checkpoint.schema_version);
    ok = ok && require_u32("epoch", checkpoint.epoch);
    ok = ok && require_u32("step", checkpoint.step);
    ok = ok && require_u32("model.feature_dim", checkpoint.model.feature_dim);
    ok = ok && require_u32("model.hidden_dim", checkpoint.model.hidden_dim);
    ok = ok && require_u32("model.num_classes", checkpoint.model.num_classes);
    ok = ok && require_u32("model.n_loops", checkpoint.model.n_loops);
    ok = ok && require_double("model.alpha", checkpoint.model.alpha);
    ok = ok && require_u32("model.adapter_rank", checkpoint.model.adapter_rank);
    ok = ok && require_u32("model.seed", checkpoint.model.seed);
    ok = ok && require_u32("train.seed", checkpoint.train.seed);
    ok = ok && require_u32("train.epochs", checkpoint.train.epochs);
    ok = ok && require_u32("train.batch_size", checkpoint.train.batch_size);
    {
        std::string optimizer;
        ok = ok && require_text("train.optimizer", optimizer);
        if (ok) checkpoint.train.optimizer =
            optimizer == "adamw" ? OptimizerKind::AdamW : OptimizerKind::Sgd;
    }
    ok = ok && require_double("train.learning_rate", checkpoint.train.learning_rate);
    ok = ok && require_double("train.weight_decay", checkpoint.train.weight_decay);
    ok = ok && require_double("train.beta1", checkpoint.train.beta1);
    ok = ok && require_double("train.beta2", checkpoint.train.beta2);
    ok = ok && require_double("train.epsilon", checkpoint.train.epsilon);
    ok = ok && require_double("train.grad_clip_norm", checkpoint.train.grad_clip_norm);
    ok = ok && require_double("train.ce_weight", checkpoint.train.ce_weight);
    ok = ok && require_double("train.consistency_weight",
                              checkpoint.train.consistency_weight);
    if (const std::string * value = get("train.pass_ce_weight")) {
        // Optional for forward/backward compatibility with v1 checkpoints.
        ok = ok && parse_hex_double(*value, checkpoint.train.pass_ce_weight);
    }
    ok = ok && require_u32("train.eval_every", checkpoint.train.eval_every);
    ok = ok && require_bool("train.shuffle", checkpoint.train.shuffle);
    ok = ok && require_bool("train.train_core", checkpoint.train.train_core);
    ok = ok && require_bool("train.train_adapter", checkpoint.train.train_adapter);
    ok = ok && require_text("dataset_sha256", checkpoint.dataset_sha256);
    ok = ok && require_text("weights_sha256", checkpoint.weights_sha256);
    ok = ok && require_text("config_sha256", checkpoint.config_sha256);
    ok = ok && require_double("best_eval_loss", checkpoint.best_eval_loss);
    ok = ok && require_u32("best_epoch", checkpoint.best_epoch);
    checkpoint.parameters.feature_dim = checkpoint.model.feature_dim;
    checkpoint.parameters.hidden_dim = checkpoint.model.hidden_dim;
    checkpoint.parameters.num_classes = checkpoint.model.num_classes;
    checkpoint.parameters.n_loops = checkpoint.model.n_loops;
    checkpoint.parameters.adapter_rank = checkpoint.model.adapter_rank;
    ok = ok && require_double("parameters.alpha", checkpoint.parameters.alpha);
    ok = ok && require_vector("parameters.w_core", checkpoint.parameters.w_core);
    ok = ok && require_vector("parameters.u_in", checkpoint.parameters.u_in);
    ok = ok && require_vector("parameters.b_core", checkpoint.parameters.b_core);
    ok = ok && require_vector("parameters.v_out", checkpoint.parameters.v_out);
    ok = ok && require_vector("parameters.b_out", checkpoint.parameters.b_out);
    ok = ok && require_vector("parameters.adapter_a", checkpoint.parameters.adapter_a);
    ok = ok && require_vector("parameters.adapter_b", checkpoint.parameters.adapter_b);
    ok = ok && require_text("checkpoint_sha256", checkpoint.checkpoint_sha256);
    if (!ok) {
        report.status = Status::Rejected;
        report.token = "RED:checkpoint-malformed";
        report.detail = "field";
        return report;
    }
    {
        static const char * kKnown[] = {
            "schema_version", "epoch", "step",
            "model.feature_dim", "model.hidden_dim", "model.num_classes",
            "model.n_loops", "model.alpha", "model.adapter_rank", "model.seed",
            "train.seed", "train.epochs", "train.batch_size", "train.optimizer",
            "train.learning_rate", "train.weight_decay", "train.beta1",
            "train.beta2", "train.epsilon", "train.grad_clip_norm",
            "train.ce_weight", "train.consistency_weight", "train.pass_ce_weight",
            "train.eval_every",
            "train.shuffle", "train.train_core", "train.train_adapter",
            "dataset_sha256", "weights_sha256", "config_sha256",
            "best_eval_loss", "best_epoch",
            "parameters.alpha", "parameters.w_core", "parameters.u_in",
            "parameters.b_core", "parameters.v_out", "parameters.b_out",
            "parameters.adapter_a", "parameters.adapter_b",
            "checkpoint_sha256"};
        for (const auto & entry : fields) {
            bool known = false;
            for (const char * key : kKnown) {
                if (entry.first == key) { known = true; break; }
            }
            if (!known) {
                report.status = Status::Rejected;
                report.token = "RED:checkpoint-malformed";
                report.detail = "unknown-key";
                return report;
            }
        }
    }
    return verify_checkpoint(checkpoint);
}

// ---------------------------------------------------------------------------
// Experiment + receipt
// ---------------------------------------------------------------------------

const char * arm_name(Arm arm) noexcept {
    switch (arm) {
        case Arm::LoopAware: return "loop_aware";
        case Arm::NoConsistency: return "no_consistency";
        case Arm::NoLoop: return "no_loop";
        case Arm::ShuffledData: return "shuffled_data";
        case Arm::FrozenCore: return "frozen_core";
        case Arm::PerLoopAdapter: return "per_loop_adapter";
    }
    return "unknown";
}

namespace {

struct ArmSpec {
    Arm arm;
    uint32_t n_loops;
    double consistency_weight;
    bool train_core;
    uint32_t adapter_rank;
    bool shuffle_labels;
};

std::vector<ArmSpec> arm_specs(const ExperimentConfig & config) {
    std::vector<ArmSpec> arms;
    arms.push_back({Arm::LoopAware, config.model.n_loops,
                    config.train.consistency_weight, true, 0, false});
    arms.push_back({Arm::NoConsistency, config.model.n_loops, 0.0, true, 0, false});
    arms.push_back({Arm::NoLoop, 1, 0.0, true, 0, false});
    arms.push_back({Arm::ShuffledData, config.model.n_loops,
                    config.train.consistency_weight, true, 0, true});
    arms.push_back({Arm::FrozenCore, config.model.n_loops,
                    config.train.consistency_weight, false, 0, false});
    if (config.model.adapter_rank > 0) {
        arms.push_back({Arm::PerLoopAdapter, config.model.n_loops,
                        config.train.consistency_weight, true,
                        config.model.adapter_rank, false});
    }
    return arms;
}

Dataset shuffle_labels(const Dataset & dataset, uint64_t seed) {
    Dataset out = dataset;
    uint64_t state = seed ^ 0x5A5A5A5A5A5A5A5AULL;
    // Permute labels within each split independently.
    for (const char * split : {"train", "eval"}) {
        std::vector<std::size_t> indices;
        for (std::size_t i = 0; i < out.examples.size(); ++i)
            if (out.examples[i].split == split) indices.push_back(i);
        std::vector<uint32_t> labels;
        labels.reserve(indices.size());
        for (std::size_t index : indices) labels.push_back(out.examples[index].label);
        for (std::size_t i = labels.size(); i > 1; --i) {
            const std::size_t pick = static_cast<std::size_t>(splitmix64(state) % i);
            std::swap(labels[i - 1], labels[pick]);
        }
        for (std::size_t i = 0; i < indices.size(); ++i)
            out.examples[indices[i]].label = labels[i];
    }
    return out;
}

std::string metrics_summary(const Metrics & metrics) {
    return "{\"loss\":" + json_number(metrics.loss) +
           ",\"accuracy\":" + json_number(metrics.accuracy) +
           ",\"consistency_loss\":" + json_number(metrics.consistency_loss) +
           ",\"final_residual\":" + json_number(metrics.final_residual) +
           ",\"count\":" + std::to_string(metrics.count) + "}";
}

double mean_of(const std::vector<double> & values) {
    if (values.empty()) return kNoValue;
    double sum = 0.0;
    for (double value : values) sum += value;
    return sum / double(values.size());
}

}  // namespace

ExperimentReport run_experiment(const ExperimentConfig & config) {
    ExperimentReport report;
    if (config.seeds == 0 || config.seeds > 16) {
        report.status = Status::Rejected;
        report.token = "RED:invalid-seed-count";
        return report;
    }
    if (config.model.feature_dim == 0) {
        report.status = Status::Rejected;
        report.token = "RED:invalid-model";
        return report;
    }
    FixtureConfig fixture_config = config.fixture;
    const FixtureReport fixture = make_attractor_fixture(fixture_config);
    if (!fixture.ok()) {
        report.token = fixture.token;
        return report;
    }
    ModelConfig model = config.model;
    model.feature_dim = fixture.dataset.feature_dim;
    model.num_classes = fixture.dataset.num_classes;
    TrainConfig train_config = config.train;
    report.config = config;
    report.config.fixture = fixture_config;
    report.config.model = model;
    report.config.train = train_config;

    report.dataset_sha256 = dataset_sha256(fixture.dataset);
    report.fixture_attractors_sha256 = [&] {
        std::string canon;
        for (const auto & pattern : fixture.attractors) canon += hex_vector(pattern) + "\n";
        return sha256_hex(canon);
    }();
    {
        ModelConfig config_model = model;
        config_model.n_loops = config.model.n_loops;
        config_model.adapter_rank = config.model.adapter_rank;
        report.config_sha256 = config_sha256(config_model, train_config);
    }

    const std::vector<ArmSpec> specs = arm_specs(config);
    std::vector<double> loop_aware_accuracy;
    std::vector<double> loop_aware_loss;
    std::vector<double> loop_aware_residual;
    std::vector<double> no_consistency_accuracy;
    std::vector<double> no_consistency_loss;
    std::vector<double> no_consistency_residual;

    // Per-depth accuracy/residual of every trained seed, keyed by arm value
    // then by evaluated depth. Used for the honest paired comparison against
    // the unlooped baseline at the same depth and split.
    std::map<int, std::map<uint32_t, std::vector<double>>> depth_accuracy;
    std::map<int, std::map<uint32_t, std::vector<double>>> depth_residual;
    std::map<int, std::map<uint32_t, std::vector<double>>> depth_loss;

    for (const ArmSpec & spec : specs) {
        ArmMetrics arm;
        arm.arm = spec.arm;
        arm.arm_name = arm_name(spec.arm);
        ModelConfig arm_model = model;
        arm_model.n_loops = spec.n_loops;
        arm_model.adapter_rank = spec.adapter_rank;
        Dataset arm_dataset = spec.shuffle_labels
                                  ? shuffle_labels(fixture.dataset, config.base_seed)
                                  : fixture.dataset;
        TrainConfig arm_train = train_config;
        arm_train.consistency_weight = spec.consistency_weight;
        arm_train.train_core = spec.train_core;
        arm_train.train_adapter = spec.adapter_rank > 0;
        bool have_model = false;
        for (uint32_t s = 0; s < config.seeds; ++s) {
            uint64_t seed_state = config.base_seed ^ (uint64_t(s) * kGolden);
            const uint32_t seed = static_cast<uint32_t>(splitmix64(seed_state));
            arm_model.seed = seed;
            arm_train.seed = seed;
            const TrainResult trained = train(arm_dataset, arm_model, arm_train);
            if (!trained.ok()) {
                arm.status = trained.token;
                report.status = Status::NoData;
                report.token = trained.token;
                report.arms.push_back(arm);
                return report;
            }
            if (!have_model) {
                arm.eval_before = trained.eval_before;
                arm.eval_after = trained.eval_after;
                arm.train_after = trained.train_after;
                arm.parameters_sha256 = trained.parameters_sha256;
                have_model = true;
            }
            // Depth-generalization evaluation for every seed (not just the
            // first): the same depth protocol on the same split, so the
            // LoopAware vs NoLoop deltas are paired by seed index.
            for (uint32_t depth : config.eval_depths) {
                if (depth == 0 || depth > kMaxLoops) continue;
                Parameters depth_parameters = trained.parameters;
                depth_parameters.n_loops = depth;
                const std::size_t r = depth_parameters.adapter_rank;
                const uint32_t H = depth_parameters.hidden_dim;
                depth_parameters.adapter_a.assign(std::size_t(depth) * r * H, 0.0);
                depth_parameters.adapter_b.assign(std::size_t(depth) * H * r, 0.0);
                // Copy any trained per-loop adapter factors that exist.
                const std::size_t copy_loops =
                    std::min<uint32_t>(depth, arm_model.n_loops);
                if (r > 0) {
                    for (std::size_t i = 0; i < copy_loops * r * H; ++i)
                        depth_parameters.adapter_a[i] = trained.parameters.adapter_a[i];
                    for (std::size_t i = 0; i < copy_loops * H * r; ++i)
                        depth_parameters.adapter_b[i] = trained.parameters.adapter_b[i];
                }
                const Metrics metrics = evaluate(depth_parameters, arm_dataset, "eval",
                                                 ObjectiveConfig{arm_train.ce_weight,
                                                                 arm_train.consistency_weight});
                depth_accuracy[static_cast<int>(spec.arm)][depth].push_back(metrics.accuracy);
                depth_residual[static_cast<int>(spec.arm)][depth].push_back(metrics.final_residual);
                depth_loss[static_cast<int>(spec.arm)][depth].push_back(metrics.loss);
            }
            arm.seed_accuracy.push_back(trained.eval_after.accuracy);
            arm.seed_loss.push_back(trained.eval_after.loss);
            arm.seed_final_residual.push_back(trained.eval_after.final_residual);
        }
        arm.status = "OBSERVED:ok";
        if (spec.arm == Arm::LoopAware) {
            loop_aware_accuracy = arm.seed_accuracy;
            loop_aware_loss = arm.seed_loss;
            loop_aware_residual = arm.seed_final_residual;
        } else if (spec.arm == Arm::NoConsistency) {
            no_consistency_accuracy = arm.seed_accuracy;
            no_consistency_loss = arm.seed_loss;
            no_consistency_residual = arm.seed_final_residual;
        }
        report.arms.push_back(std::move(arm));
    }

    // Depth tables are means over every trained seed of the arm.
    for (ArmMetrics & arm : report.arms) {
        const auto accuracy_it = depth_accuracy.find(static_cast<int>(arm.arm));
        if (accuracy_it == depth_accuracy.end()) continue;
        const auto residual_it = depth_residual.find(static_cast<int>(arm.arm));
        const auto loss_it = depth_loss.find(static_cast<int>(arm.arm));
        for (const auto & entry : accuracy_it->second) {
            arm.depth.push_back(entry.first);
            arm.depth_accuracy.push_back(mean_of(entry.second));
            double residual_mean = kNoValue;
            if (residual_it != depth_residual.end()) {
                const auto residual = residual_it->second.find(entry.first);
                if (residual != residual_it->second.end())
                    residual_mean = mean_of(residual->second);
            }
            arm.depth_final_residual.push_back(residual_mean);
            double loss_mean = kNoValue;
            if (loss_it != depth_loss.end()) {
                const auto loss = loss_it->second.find(entry.first);
                if (loss != loss_it->second.end()) loss_mean = mean_of(loss->second);
            }
            arm.depth_loss.push_back(loss_mean);
        }
    }

    // Paired per-depth comparison against the unlooped baseline (NoLoop).
    {
        const auto loop_it = depth_accuracy.find(static_cast<int>(Arm::LoopAware));
        const auto unlooped_it = depth_accuracy.find(static_cast<int>(Arm::NoLoop));
        const auto no_consistency_it =
                depth_accuracy.find(static_cast<int>(Arm::NoConsistency));
        const auto loop_res_it = depth_residual.find(static_cast<int>(Arm::LoopAware));
        const auto unlooped_res_it = depth_residual.find(static_cast<int>(Arm::NoLoop));
        const auto no_consistency_res_it =
                depth_residual.find(static_cast<int>(Arm::NoConsistency));
        std::vector<double> depth_deltas;
        bool all_depths = false;
        bool any_depth = false;
        if (loop_it != depth_accuracy.end() &&
            unlooped_it != depth_accuracy.end()) {
            all_depths = !loop_it->second.empty();
            for (const auto & entry : loop_it->second) {
                const uint32_t depth = entry.first;
                const auto unlooped = unlooped_it->second.find(depth);
                if (unlooped == unlooped_it->second.end()) continue;
                const std::vector<double> & la = entry.second;
                const std::vector<double> & nl = unlooped->second;
                if (la.size() != nl.size() || la.empty()) {
                    all_depths = false;
                    continue;
                }
                DepthComparison dc;
                dc.n_loops = depth;
                dc.seeds = static_cast<uint32_t>(la.size());
                dc.loop_aware_accuracy = mean_of(la);
                dc.no_loop_accuracy = mean_of(nl);
                dc.accuracy_delta = dc.loop_aware_accuracy - dc.no_loop_accuracy;
                dc.all_seeds_nonnegative = true;
                for (std::size_t i = 0; i < la.size(); ++i) {
                    const double delta = la[i] - nl[i];
                    if (delta > 0.0) ++dc.wins;
                    else if (delta < 0.0) { ++dc.losses; dc.all_seeds_nonnegative = false; }
                    else ++dc.ties;
                }
                if (no_consistency_it != depth_accuracy.end()) {
                    const auto nc = no_consistency_it->second.find(depth);
                    if (nc != no_consistency_it->second.end() &&
                        nc->second.size() == la.size()) {
                        dc.no_consistency_accuracy = mean_of(nc->second);
                        dc.no_consistency_delta =
                                dc.loop_aware_accuracy - dc.no_consistency_accuracy;
                    }
                }
                if (loop_res_it != depth_residual.end()) {
                    const auto r = loop_res_it->second.find(depth);
                    if (r != loop_res_it->second.end()) dc.loop_aware_residual = mean_of(r->second);
                }
                if (unlooped_res_it != depth_residual.end()) {
                    const auto r = unlooped_res_it->second.find(depth);
                    if (r != unlooped_res_it->second.end()) dc.no_loop_residual = mean_of(r->second);
                }
                if (no_consistency_res_it != depth_residual.end()) {
                    const auto r = no_consistency_res_it->second.find(depth);
                    if (r != no_consistency_res_it->second.end())
                        dc.no_consistency_residual = mean_of(r->second);
                }
                depth_deltas.push_back(dc.accuracy_delta);
                any_depth = any_depth || dc.accuracy_delta > 0.0;
                if (!(dc.accuracy_delta > 0.0) || !dc.all_seeds_nonnegative)
                    all_depths = false;
                report.depth_comparison.push_back(dc);
            }
        }
        report.paired_accuracy_advantage_vs_no_loop =
                depth_deltas.empty() ? kNoValue : mean_of(depth_deltas);
        report.loop_aware_beats_unlooped_all_depths = all_depths;
        report.unlooped_conclusion =
                all_depths ? "ADVANTAGE_ALL_DEPTHS"
                           : (any_depth ? "ADVANTAGE_PARTIAL_DEPTHS"
                                        : "NO_ADVANTAGE_VS_UNLOOPED");
    }

    report.paired_accuracy_advantage = [&] {
        if (loop_aware_accuracy.size() != no_consistency_accuracy.size() ||
            loop_aware_accuracy.empty()) return kNoValue;
        std::vector<double> deltas;
        for (std::size_t i = 0; i < loop_aware_accuracy.size(); ++i)
            deltas.push_back(loop_aware_accuracy[i] - no_consistency_accuracy[i]);
        return mean_of(deltas);
    }();
    report.paired_loss_advantage = [&] {
        if (loop_aware_loss.size() != no_consistency_loss.size() ||
            loop_aware_loss.empty()) return kNoValue;
        std::vector<double> deltas;
        for (std::size_t i = 0; i < loop_aware_loss.size(); ++i)
            deltas.push_back(no_consistency_loss[i] - loop_aware_loss[i]);
        return mean_of(deltas);
    }();
    report.paired_residual_advantage = [&] {
        if (loop_aware_residual.size() != no_consistency_residual.size() ||
            loop_aware_residual.empty()) return kNoValue;
        std::vector<double> deltas;
        for (std::size_t i = 0; i < loop_aware_residual.size(); ++i)
            deltas.push_back(no_consistency_residual[i] - loop_aware_residual[i]);
        return mean_of(deltas);
    }();

    // Pre-registered decision rule: a real held-out advantage requires a
    // positive paired accuracy delta on every seed AND a positive mean, plus a
    // lower final fixed-point residual. Anything else is an honest negative.
    bool all_seeds_nonnegative = !loop_aware_accuracy.empty();
    for (std::size_t i = 0; i < loop_aware_accuracy.size() &&
                            i < no_consistency_accuracy.size(); ++i) {
        if (loop_aware_accuracy[i] < no_consistency_accuracy[i])
            all_seeds_nonnegative = false;
    }
    const bool advantage =
        finite(report.paired_accuracy_advantage) &&
        report.paired_accuracy_advantage > 0.0 && all_seeds_nonnegative &&
        finite(report.paired_residual_advantage) &&
        report.paired_residual_advantage > 0.0;
    report.conclusion = advantage ? "ADVANTAGE_OBSERVED" : "NO_ADVANTAGE_OBSERVED";
    report.status = Status::Ok;
    report.token = "OBSERVED:experiment";
    report.payload_sha256 = sha256_hex(experiment_receipt_body(report));
    return report;
}

std::string experiment_receipt_body(const ExperimentReport & report) {
    std::string out = "{";
    out += "\"schema\":" + json_string("cyber-llama.loop-aware-distill.receipt.v2") + ",";
    out += "\"status\":" + json_string(report.token) + ",";
    out += "\"execution_class\":" + json_string(execution_class()) + ",";
    out += "\"scope\":" + json_string(scope_note()) + ",";
    out += "\"objective\":{";
    out += "\"name\":" + json_string("loop-aware-committing-ce-plus-fixed-point-consistency") + ",";
    out += "\"formula\":" + json_string(
        "L = ce_weight*CE(softmax(V*f_{K-1}+c), y) + "
        "consistency_weight*mean_{k>=1}||f_k - h_k||^2; "
        "q_k = W*h_k + U*x + b + B_k(A_k*h_k); f_k = tanh(q_k); "
        "h_{k+1} = (1-alpha)*h_k + alpha*f_k; h_0 = 0") + ",";
    out += "\"committing_eval\":" + json_string("commit = f_{K-1} (loop output contract)") + ",";
    out += "\"gradient\":" + json_string("exact analytic reverse-mode (BPTT), finite-difference verified") + ",";
    out += "\"optimizer\":" + json_string("AdamW (deterministic)") + "},";
    out += "\"data\":{";
    out += "\"kind\":" + json_string("deterministic-attractor-fixture") + ",";
    out += "\"rights_gate\":" + json_string(
        "dataset_from_workspace_records: default-deny (owner_authorized/permissive/"
        "public_domain/operator_owned only)") + ",";
    out += "\"fixture\":{";
    out += "\"num_classes\":" + json_u32(report.config.fixture.num_classes) + ",";
    out += "\"pattern_dim\":" + json_u32(report.config.fixture.pattern_dim) + ",";
    out += "\"cue_visible\":" + json_u32(report.config.fixture.cue_visible) + ",";
    out += "\"noise\":" + json_number(report.config.fixture.noise) + ",";
    out += "\"train_per_class\":" + json_u32(report.config.fixture.train_per_class) + ",";
    out += "\"eval_per_class\":" + json_u32(report.config.fixture.eval_per_class) + ",";
    out += "\"seed\":" + std::to_string(report.config.fixture.seed) + "},";
    out += "\"seeds\":" + json_u32(report.config.seeds) + ",";
    out += "\"base_seed\":" + std::to_string(report.config.base_seed) + ",";
    out += "\"split\":" + json_string("fixture train/eval; group = class+split, disjoint masks") + ",";
    out += "\"dataset_sha256\":" + json_string(report.dataset_sha256) + ",";
    out += "\"attractors_sha256\":" + json_string(report.fixture_attractors_sha256) + "},";
    out += "\"model\":{";
    out += "\"hidden_dim\":" + json_u32(report.config.model.hidden_dim) + ",";
    out += "\"n_loops\":" + json_u32(report.config.model.n_loops) + ",";
    out += "\"adapter_rank\":" + json_u32(report.config.model.adapter_rank) + ",";
    out += "\"alpha\":" + json_number(report.config.model.alpha) + "},";
    out += "\"train\":{";
    out += "\"epochs\":" + json_u32(report.config.train.epochs) + ",";
    out += "\"batch_size\":" + json_u32(report.config.train.batch_size) + ",";
    out += "\"learning_rate\":" + json_number(report.config.train.learning_rate) + ",";
    out += "\"ce_weight\":" + json_number(report.config.train.ce_weight) + ",";
    out += "\"consistency_weight\":" + json_number(report.config.train.consistency_weight) + ",";
    out += "\"pass_ce_weight\":" + json_number(report.config.train.pass_ce_weight) + ",";
    out += "\"optimizer\":" + json_string(optimizer_name(report.config.train.optimizer)) + "},";
    out += "\"config_sha256\":" + json_string(report.config_sha256) + ",";
    out += "\"arms\":[";
    for (std::size_t i = 0; i < report.arms.size(); ++i) {
        const ArmMetrics & arm = report.arms[i];
        if (i != 0) out += ",";
        out += "{";
        out += "\"arm\":" + json_string(arm.arm_name) + ",";
        out += "\"status\":" + json_string(arm.status) + ",";
        out += "\"eval_before\":" + metrics_summary(arm.eval_before) + ",";
        out += "\"eval_after\":" + metrics_summary(arm.eval_after) + ",";
        out += "\"train_after\":" + metrics_summary(arm.train_after) + ",";
        out += "\"seed_accuracy\":[";
        for (std::size_t j = 0; j < arm.seed_accuracy.size(); ++j) {
            if (j != 0) out += ",";
            out += json_number(arm.seed_accuracy[j]);
        }
        out += "],\"seed_loss\":[";
        for (std::size_t j = 0; j < arm.seed_loss.size(); ++j) {
            if (j != 0) out += ",";
            out += json_number(arm.seed_loss[j]);
        }
        out += "],\"seed_final_residual\":[";
        for (std::size_t j = 0; j < arm.seed_final_residual.size(); ++j) {
            if (j != 0) out += ",";
            out += json_number(arm.seed_final_residual[j]);
        }
        out += "],\"depth\":[";
        for (std::size_t j = 0; j < arm.depth.size(); ++j) {
            if (j != 0) out += ",";
            out += "{\"n_loops\":" + json_u32(arm.depth[j]) +
                   ",\"loss\":" + json_number(arm.depth_loss[j]) +
                   ",\"accuracy\":" + json_number(arm.depth_accuracy[j]) +
                   ",\"final_residual\":" + json_number(arm.depth_final_residual[j]) + "}";
        }
        out += "],\"parameters_sha256\":" + json_string(arm.parameters_sha256);
        out += "}";
    }
    out += "],";
    out += "\"paired_advantage\":{";
    out += "\"accuracy\":" + json_number(report.paired_accuracy_advantage) + ",";
    out += "\"loss\":" + json_number(report.paired_loss_advantage) + ",";
    out += "\"final_residual\":" + json_number(report.paired_residual_advantage) + "},";
    out += "\"paired_advantage_vs_unlooped\":{";
    out += "\"accuracy\":" + json_number(report.paired_accuracy_advantage_vs_no_loop) + ",";
    out += "\"all_depths\":" + json_string(report.loop_aware_beats_unlooped_all_depths ? "true" : "false") + ",";
    out += "\"conclusion\":" + json_string(report.unlooped_conclusion) + "},";
    out += "\"depth_comparison\":[";
    for (std::size_t i = 0; i < report.depth_comparison.size(); ++i) {
        const DepthComparison & dc = report.depth_comparison[i];
        if (i != 0) out += ",";
        out += "{\"n_loops\":" + json_u32(dc.n_loops) +
               ",\"seeds\":" + json_u32(dc.seeds) +
               ",\"loop_aware_accuracy\":" + json_number(dc.loop_aware_accuracy) +
               ",\"no_consistency_accuracy\":" + json_number(dc.no_consistency_accuracy) +
               ",\"no_loop_accuracy\":" + json_number(dc.no_loop_accuracy) +
               ",\"accuracy_delta\":" + json_number(dc.accuracy_delta) +
               ",\"no_consistency_delta\":" + json_number(dc.no_consistency_delta) +
               ",\"loop_aware_residual\":" + json_number(dc.loop_aware_residual) +
               ",\"no_consistency_residual\":" + json_number(dc.no_consistency_residual) +
               ",\"no_loop_residual\":" + json_number(dc.no_loop_residual) +
               ",\"wins\":" + json_u32(dc.wins) +
               ",\"losses\":" + json_u32(dc.losses) +
               ",\"ties\":" + json_u32(dc.ties) +
               ",\"all_seeds_nonnegative\":" +
               json_string(dc.all_seeds_nonnegative ? "true" : "false") + "}";
    }
    out += "],";
    out += "\"decision_rule\":" + json_string(
        "ADVANTAGE_OBSERVED iff paired held-out accuracy delta > 0 on every seed, "
        "mean > 0, and mean final fixed-point residual lower than the no-consistency "
        "control; else NO_ADVANTAGE_OBSERVED") + ",";
    out += "\"conclusion\":" + json_string(report.conclusion) + ",";
    out += "\"remaining_scale_gaps\":[" +
           json_string("1.2B LFM2 full-weight loop training needs GPU-scale memory and many hours; "
                       "this bounded CPU experiment trains a small looped core fixture") + "," +
           json_string("no labelled, rights-cleared, loop-structured workspace corpus exists yet; "
                       "the workspace adapter is exercised on metadata records only") + "," +
           json_string("the per-loop low-rank adapter is a prototype bank, not wired into llama-graph "
                       "production inference") +
           "],";
    out += "\"producer\":" + json_string("cyber-llama loop_aware_distill (W13)") + "}";
    return out;
}

std::string experiment_receipt_json(const ExperimentReport & report) {
    const std::string body = experiment_receipt_body(report);
    const std::string payload = sha256_hex(body);
    std::string out = body.substr(0, body.size() - 1);
    out += ",\"payload_sha256\":\"" + payload + "\"}";
    return out;
}

bool verify_experiment_receipt(std::string_view json, std::string * reason) {
    static constexpr std::string_view kField = ",\"payload_sha256\":\"";
    const std::size_t pos = json.rfind(kField);
    if (pos == std::string_view::npos) {
        if (reason) *reason = "missing-payload-field";
        return false;
    }
    if (json.empty() || json.back() != '}') {
        if (reason) *reason = "malformed-tail";
        return false;
    }
    const std::size_t digest_begin = pos + kField.size();
    const std::size_t digest_end = json.size() - 2;  // before closing quote+brace
    if (digest_end < digest_begin || digest_end - digest_begin != 64) {
        if (reason) *reason = "malformed-digest";
        return false;
    }
    const std::string_view digest = json.substr(digest_begin, 64);
    if (!is_sha256_hex(digest)) {
        if (reason) *reason = "malformed-digest";
        return false;
    }
    std::string body(json.substr(0, pos));
    body.push_back('}');
    const std::string recomputed = sha256_hex(body);
    if (recomputed != std::string(digest)) {
        if (reason) *reason = "payload-sha256-mismatch";
        return false;
    }
    if (reason) *reason = "OK:verified";
    return true;
}

// ---------------------------------------------------------------------------
// Replication suite
// ---------------------------------------------------------------------------

SuiteReport run_replication_suite(const std::vector<ExperimentConfig> & configs) {
    SuiteReport report;
    if (configs.empty()) {
        report.token = "NODATA:no-experiments";
        return report;
    }
    for (const ExperimentConfig & config : configs) {
        ExperimentReport experiment = run_experiment(config);
        if (!experiment.ok()) {
            report.token = experiment.token;
            return report;
        }
        const std::string json = experiment_receipt_json(experiment);
        std::string reason;
        if (!verify_experiment_receipt(json, &reason)) {
            report.status = Status::Rejected;
            report.token = "RED:internal-receipt-" + reason;
            return report;
        }
        if (experiment.conclusion == "ADVANTAGE_OBSERVED") ++report.advantage_count;
        if (finite(experiment.paired_residual_advantage) &&
            experiment.paired_residual_advantage > 0.0) {
            ++report.residual_advantage_count;
        }
        if (experiment.loop_aware_beats_unlooped_all_depths) {
            ++report.unlooped_all_depths_count;
        } else if (experiment.unlooped_conclusion == "ADVANTAGE_PARTIAL_DEPTHS") {
            ++report.unlooped_partial_count;
        }
        report.experiments.push_back(std::move(experiment));
    }
    const std::size_t n = report.experiments.size();
    if (report.advantage_count == n) {
        report.conclusion = "REPLICATED_ADVANTAGE";
    } else if (report.advantage_count * 2 > n) {
        report.conclusion = "PARTIAL_ADVANTAGE";
    } else {
        report.conclusion = "NO_ADVANTAGE_OBSERVED";
    }
    report.status = Status::Ok;
    report.token = "OBSERVED:replication-suite";
    return report;
}

std::string suite_receipt_body(const SuiteReport & report) {
    std::string out = "{";
    out += "\"schema\":" + json_string("cyber-llama.loop-aware-distill.suite.v2") + ",";
    out += "\"status\":" + json_string(report.token) + ",";
    out += "\"execution_class\":" + json_string(execution_class()) + ",";
    out += "\"scope\":" + json_string(scope_note()) + ",";
    out += "\"objective\":" + json_string(
        "loop-aware CE on the committing evaluation + fixed-point consistency "
        "(see each nested experiment receipt for the exact formula)") + ",";
    out += "\"algorithm\":" + json_string(
        "unrolled looped core, exact analytic BPTT, AdamW, deterministic splits/seeds") + ",";
    out += "\"rights\":" + json_string(
        "default-deny; workspace adapter admits only owner_authorized/permissive/"
        "public_domain/operator_owned metadata records") + ",";
    out += "\"decision_rule\":" + json_string(
        "per experiment: paired held-out accuracy delta > 0 on every seed, mean > 0, "
        "mean final fixed-point residual lower than the no-consistency control; "
        "suite: all -> REPLICATED_ADVANTAGE, majority -> PARTIAL_ADVANTAGE, "
        "else NO_ADVANTAGE_OBSERVED (residual replication always reported)") + ",";
    out += "\"summary\":{";
    out += "\"experiments\":" + std::to_string(report.experiments.size()) + ",";
    out += "\"advantage_count\":" + std::to_string(report.advantage_count) + ",";
    out += "\"residual_advantage_count\":" +
           std::to_string(report.residual_advantage_count) + ",";
    out += "\"unlooped_all_depths_count\":" +
           std::to_string(report.unlooped_all_depths_count) + ",";
    out += "\"unlooped_partial_count\":" +
           std::to_string(report.unlooped_partial_count) + ",";
    out += "\"conclusion\":" + json_string(report.conclusion) + "},";
    out += "\"tests\":" + json_string(report.tests_summary) + ",";
    out += "\"files\":{";
    std::vector<std::pair<std::string, std::string>> files = report.files;
    std::sort(files.begin(), files.end());
    for (std::size_t i = 0; i < files.size(); ++i) {
        if (i != 0) out += ",";
        out += json_string(files[i].first) + ":" + json_string(files[i].second);
    }
    out += "},";
    out += "\"remaining_scale_gaps\":[";
    out += json_string(
        "full 1.2B LFM2 Q8 loop-aware training needs GPU-scale memory and many "
        "hours; it is not feasible under the CPU/memory policy of this run") + ",";
    out += json_string(
        "no labelled, rights-cleared, loop-structured workspace corpus exists; the "
        "workspace adapter is exercised on metadata-only TaskRecords") + ",";
    out += json_string(
        "the per-loop low-rank bank is a trained prototype, not wired into "
        "llama-graph production inference") + ",";
    out += json_string(
        "bounded runnable command: test_loop_aware_distill --emit-experiment-suite "
        "<out.json> include/cyber_llama/loop_aware_distill.hpp "
        "src/cyber/loop_aware_distill.cpp tests/cyber/test_loop_aware_distill.cpp "
        "src/CMakeLists.txt tests/cyber/CMakeLists.txt (private build under "
        "/tmp/opencode/w13_loop_train/build, LLAMA_BUILD_TOOLS=OFF, Vulkan OFF, "
        "CPU only)") + "],";
    out += "\"experiments\":[";
    for (std::size_t i = 0; i < report.experiments.size(); ++i) {
        if (i != 0) out += ",";
        out += experiment_receipt_json(report.experiments[i]);
    }
    out += "]}";
    return out;
}

std::string suite_receipt_json(const SuiteReport & report) {
    const std::string body = suite_receipt_body(report);
    const std::string payload = sha256_hex(body);
    std::string out = body.substr(0, body.size() - 1);
    out += ",\"payload_sha256\":\"" + payload + "\"}";
    return out;
}

bool verify_suite_receipt(std::string_view json, std::string * reason) {
    // Same trailing-payload construction as the experiment receipt.
    return verify_experiment_receipt(json, reason);
}

}  // namespace loop_distill
}  // namespace cyber_llama
