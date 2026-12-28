// SPDX-License-Identifier: MIT
// Provenance-Declaration: cyber-llama fork addition (commit 128a487c7, module long_context_eval; rights MIT-llama-fork; base LICENSE MIT, NOTICE.cyber.md).
// Origin: standard-engineering (deterministic long-context/retrieval evaluation harness).
// Clean-room: authored for cyber-llama from published algorithms, standard mathematics, public specifications and concept-level design notes; no third-party or sibling-repository code copied (NOTICE.cyber.md section 2).
// Provenance note: author declaration observed on disk; not an independent legal attestation.
#include "cyber_llama/long_context_eval.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <limits>
#include <map>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace cyber_llama {
namespace lce {

const char * execution_class() noexcept {
    return "classical-cpu-deterministic";
}

const char * scope_note() noexcept {
    return "synthetic long-context needle-retrieval proxy for KV compression "
           "policies; classical scalar CPU only; no live model accuracy, "
           "quantum speedup or physical-spacetime claim";
}

const char * module_version() noexcept {
    return "lce-0.1.0-r252";
}

// -----------------------------------------------------------------------------
// Status
// -----------------------------------------------------------------------------

std::string Status::token() const {
    switch (code) {
        case StatusCode::Ok:
            return "OBSERVED";
        case StatusCode::NoData:
            return reason.empty() ? "NODATA:unspecified" : "NODATA:" + reason;
        case StatusCode::Rejected:
            return reason.empty() ? "RED:unspecified" : "RED:" + reason;
    }
    return "RED:unknown-status";
}

Status make_ok() { return Status{StatusCode::Ok, ""}; }
Status make_nodata(const std::string & reason) {
    return Status{StatusCode::NoData, reason};
}
Status make_rejected(const std::string & reason) {
    return Status{StatusCode::Rejected, reason};
}

const char * status_code_name(StatusCode code) noexcept {
    switch (code) {
        case StatusCode::Ok:
            return "OK";
        case StatusCode::NoData:
            return "NODATA";
        case StatusCode::Rejected:
            return "RED";
    }
    return "UNKNOWN";
}

const char * policy_kind_name(PolicyKind kind) noexcept {
    switch (kind) {
        case PolicyKind::LosslessBaseline:
            return "lossless_baseline";
        case PolicyKind::KvCodec:
            return "kv_codec";
        case PolicyKind::ContextTransform:
            return "context_transform";
        case PolicyKind::TruncationControl:
            return "truncation_control";
    }
    return "unknown";
}

const char * truncation_side_name(TruncationSide side) noexcept {
    switch (side) {
        case TruncationSide::KeepPrefix:
            return "keep_prefix";
        case TruncationSide::KeepSuffix:
            return "keep_suffix";
    }
    return "unknown";
}

bool is_control_policy_kind(PolicyKind kind) noexcept {
    return kind == PolicyKind::LosslessBaseline ||
           kind == PolicyKind::TruncationControl;
}

// -----------------------------------------------------------------------------
// SHA-256 (FIPS 180-4, self-contained)
// -----------------------------------------------------------------------------

namespace {

inline uint32_t rotr32(uint32_t x, uint32_t n) {
    return (x >> n) | (x << (32u - n));
}

void sha256_transform(uint32_t state[8], const uint8_t block[64]) {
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
    for (int i = 0; i < 16; ++i) {
        w[i] = (static_cast<uint32_t>(block[4 * i]) << 24) |
               (static_cast<uint32_t>(block[4 * i + 1]) << 16) |
               (static_cast<uint32_t>(block[4 * i + 2]) << 8) |
               static_cast<uint32_t>(block[4 * i + 3]);
    }
    for (int i = 16; i < 64; ++i) {
        const uint32_t s0 = rotr32(w[i - 15], 7) ^ rotr32(w[i - 15], 18) ^
                            (w[i - 15] >> 3);
        const uint32_t s1 = rotr32(w[i - 2], 17) ^ rotr32(w[i - 2], 19) ^
                            (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }

    uint32_t a = state[0], b = state[1], c = state[2], d = state[3];
    uint32_t e = state[4], f = state[5], g = state[6], h = state[7];
    for (int i = 0; i < 64; ++i) {
        const uint32_t S1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
        const uint32_t ch = (e & f) ^ ((~e) & g);
        const uint32_t t1 = h + S1 + ch + k[i] + w[i];
        const uint32_t S0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
        const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        const uint32_t t2 = S0 + maj;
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

std::string hex_from_bytes(const uint8_t * bytes, size_t len) {
    static const char * digits = "0123456789abcdef";
    std::string out;
    out.resize(len * 2);
    for (size_t i = 0; i < len; ++i) {
        out[2 * i] = digits[(bytes[i] >> 4) & 0x0fu];
        out[2 * i + 1] = digits[bytes[i] & 0x0fu];
    }
    return out;
}

std::string json_string(const std::string & s) {
    std::string out;
    out.reserve(s.size() + 2);
    out.push_back('"');
    for (unsigned char ch : s) {
        switch (ch) {
            case '"':
                out += "\\\"";
                break;
            case '\\':
                out += "\\\\";
                break;
            case '\b':
                out += "\\b";
                break;
            case '\f':
                out += "\\f";
                break;
            case '\n':
                out += "\\n";
                break;
            case '\r':
                out += "\\r";
                break;
            case '\t':
                out += "\\t";
                break;
            default:
                if (ch < 0x20u) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x",
                                  static_cast<unsigned>(ch));
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(ch));
                }
                break;
        }
    }
    out.push_back('"');
    return out;
}

std::string json_bool(bool v) { return v ? "true" : "false"; }

std::string json_double(double v) {
    if (!std::isfinite(v)) {
        return "null";
    }
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.17g", v);
    return std::string(buf);
}

std::string json_u64(uint64_t v) {
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%llu",
                  static_cast<unsigned long long>(v));
    return std::string(buf);
}

template <typename T>
std::string json_float_array(const std::vector<T> & v) {
    std::string out = "[";
    for (size_t i = 0; i < v.size(); ++i) {
        if (i > 0) {
            out.push_back(',');
        }
        out += json_double(static_cast<double>(v[i]));
    }
    out.push_back(']');
    return out;
}

std::string json_u32_array(const std::vector<uint32_t> & v) {
    std::string out = "[";
    for (size_t i = 0; i < v.size(); ++i) {
        if (i > 0) {
            out.push_back(',');
        }
        out += std::to_string(v[i]);
    }
    out.push_back(']');
    return out;
}

bool is_finite_float(float v) noexcept { return std::isfinite(v) != 0; }

// -----------------------------------------------------------------------------
// Validation
// -----------------------------------------------------------------------------

bool validate_task_detail(const ContextTask & task, std::string & detail) {
    if (task.task_id.empty()) {
        detail = "missing-task-id";
        return false;
    }
    if (task.provenance.empty()) {
        detail = "missing-provenance";
        return false;
    }
    if (task.fixture_label.empty()) {
        detail = "missing-fixture-label";
        return false;
    }
    if (task.tokens.empty()) {
        detail = "empty-tokens";
        return false;
    }
    if (task.tokens.size() > static_cast<size_t>(
                                  std::numeric_limits<uint32_t>::max())) {
        detail = "too-many-tokens";
        return false;
    }
    if (task.context_length != static_cast<uint32_t>(task.tokens.size())) {
        detail = "context-length-mismatch";
        return false;
    }
    if (!std::isfinite(task.depth) || task.depth < 0.0 || task.depth > 1.0) {
        detail = "invalid-depth";
        return false;
    }
    if (task.needle_token_count > 0) {
        const uint64_t end =
            static_cast<uint64_t>(task.needle_position) +
            static_cast<uint64_t>(task.needle_token_count);
        if (task.needle_position >= task.tokens.size() ||
            end > static_cast<uint64_t>(task.tokens.size())) {
            detail = "needle-range-out-of-bounds";
            return false;
        }
    }
    if (task.query_text.empty()) {
        detail = "empty-query-text";
        return false;
    }
    if (task.query_key.empty()) {
        detail = "empty-query-key";
        return false;
    }
    const size_t key_dim = task.query_key.size();
    if (key_dim > 4096u) {
        detail = "query-key-dim-too-large";
        return false;
    }
    for (float v : task.query_key) {
        if (!is_finite_float(v)) {
            detail = "nonfinite-query-key";
            return false;
        }
    }
    if (task.expected_answer.empty()) {
        detail = "empty-expected-answer";
        return false;
    }
    if (task.answer_token_index >= task.tokens.size()) {
        detail = "answer-token-out-of-bounds";
        return false;
    }
    if (task.evidence_token_indices.empty()) {
        detail = "empty-evidence-indices";
        return false;
    }

    size_t answer_flag_count = 0;
    for (size_t i = 0; i < task.tokens.size(); ++i) {
        const ContextToken & tok = task.tokens[i];
        if (tok.text.empty()) {
            detail = "empty-token-text";
            return false;
        }
        if (tok.key.size() != key_dim) {
            detail = "token-key-dim-mismatch";
            return false;
        }
        if (tok.value.size() != key_dim) {
            detail = "token-value-dim-mismatch";
            return false;
        }
        for (size_t d = 0; d < key_dim; ++d) {
            if (!is_finite_float(tok.key[d])) {
                detail = "nonfinite-token-key";
                return false;
            }
            if (!is_finite_float(tok.value[d])) {
                detail = "nonfinite-token-value";
                return false;
            }
        }
        if (tok.is_answer) {
            ++answer_flag_count;
        }
    }

    uint32_t previous = 0;
    bool have_previous = false;
    bool answer_in_evidence = false;
    for (uint32_t idx : task.evidence_token_indices) {
        if (idx >= task.tokens.size()) {
            detail = "evidence-index-out-of-bounds";
            return false;
        }
        if (have_previous && idx <= previous) {
            detail = "evidence-indices-not-strictly-increasing";
            return false;
        }
        previous = idx;
        have_previous = true;
        if (!task.tokens[idx].is_evidence) {
            detail = "evidence-index-not-flagged";
            return false;
        }
        if (idx == task.answer_token_index) {
            answer_in_evidence = true;
        }
    }
    if (answer_flag_count != 1) {
        detail = "answer-token-count-must-be-one";
        return false;
    }
    if (!task.tokens[task.answer_token_index].is_answer) {
        detail = "answer-token-not-flagged";
        return false;
    }
    if (task.tokens[task.answer_token_index].text != task.expected_answer) {
        detail = "answer-text-mismatch";
        return false;
    }
    if (!answer_in_evidence) {
        detail = "answer-not-in-evidence";
        return false;
    }
    detail.clear();
    return true;
}

// -----------------------------------------------------------------------------
// Deterministic synthetic fixtures
// -----------------------------------------------------------------------------

uint64_t splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

uint64_t mix64(uint64_t x) { return splitmix64(x); }

struct Rng {
    uint64_t state = 0;

    explicit Rng(uint64_t seed) : state(seed) {}

    uint64_t next() {
        state += 0x9e3779b97f4a7c15ULL;
        uint64_t z = state;
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }

    double unit() {
        return static_cast<double>(next() >> 11) * (1.0 / 9007199254740992.0);
    }

    double sym() { return unit() * 2.0 - 1.0; }
};

std::vector<float> direction_vector(Rng & rng, uint32_t dim) {
    std::vector<double> tmp(dim, 0.0);
    double sum_sq = 0.0;
    for (uint32_t d = 0; d < dim; ++d) {
        const double v = rng.sym();
        tmp[d] = v;
        sum_sq += v * v;
    }
    double norm = std::sqrt(sum_sq);
    if (!(norm > 1.0e-12)) {
        for (uint32_t d = 0; d < dim; ++d) {
            tmp[d] = 0.0;
        }
        tmp[0] = 1.0;
        norm = 1.0;
    }
    std::vector<float> out(dim, 0.0f);
    for (uint32_t d = 0; d < dim; ++d) {
        out[d] = static_cast<float>(tmp[d] / norm);
    }
    return out;
}

std::string standard_task_id(uint32_t context_length, double depth,
                             uint32_t entity_id, uint32_t paraphrase_id,
                             uint64_t seed) {
    char dbuf[64];
    std::snprintf(dbuf, sizeof(dbuf), "%.17g", depth);
    char sbuf[32];
    std::snprintf(sbuf, sizeof(sbuf), "%016llx",
                  static_cast<unsigned long long>(seed));
    std::ostringstream os;
    os << "synthetic:L" << context_length << ":D" << dbuf << ":E"
       << entity_id << ":P" << paraphrase_id << ":S" << sbuf;
    return os.str();
}

std::vector<SyntheticTaskSpec> suite_specs(const SyntheticSuiteSpec & spec,
                                           Status & status) {
    std::vector<SyntheticTaskSpec> out;
    if (spec.lengths.empty() || spec.depths.empty() || spec.entities.empty() ||
        spec.paraphrases.empty()) {
        status = make_nodata("empty-suite-dimension");
        return out;
    }
    if (spec.key_dim == 0 || spec.key_dim > 256) {
        status = make_rejected("invalid-suite-spec:key-dim");
        return out;
    }
    std::vector<uint32_t> lengths = spec.lengths;
    std::sort(lengths.begin(), lengths.end());
    lengths.erase(std::unique(lengths.begin(), lengths.end()), lengths.end());
    for (uint32_t len : lengths) {
        if (len < 8 || len > 1048576u) {
            status = make_rejected("invalid-suite-spec:context-length");
            return out;
        }
    }
    std::vector<double> depths = spec.depths;
    std::sort(depths.begin(), depths.end());
    depths.erase(std::unique(depths.begin(), depths.end()), depths.end());
    for (double d : depths) {
        if (!std::isfinite(d) || d < 0.0 || d > 1.0) {
            status = make_rejected("invalid-suite-spec:depth");
            return out;
        }
    }
    std::vector<uint32_t> entities = spec.entities;
    std::sort(entities.begin(), entities.end());
    entities.erase(std::unique(entities.begin(), entities.end()),
                   entities.end());
    std::vector<uint32_t> paraphrases = spec.paraphrases;
    std::sort(paraphrases.begin(), paraphrases.end());
    paraphrases.erase(std::unique(paraphrases.begin(), paraphrases.end()),
                      paraphrases.end());

    const uint64_t product =
        static_cast<uint64_t>(lengths.size()) *
        static_cast<uint64_t>(depths.size()) *
        static_cast<uint64_t>(entities.size()) *
        static_cast<uint64_t>(paraphrases.size());
    if (product > 4096u) {
        status = make_rejected("invalid-suite-spec:too-large");
        return out;
    }
    out.reserve(static_cast<size_t>(product));
    for (uint32_t len : lengths) {
        for (double d : depths) {
            for (uint32_t ent : entities) {
                for (uint32_t para : paraphrases) {
                    SyntheticTaskSpec ts;
                    ts.context_length = len;
                    ts.depth = d;
                    ts.needle_position = -1;
                    ts.entity_id = ent;
                    ts.paraphrase_id = para;
                    ts.seed = spec.seed;
                    ts.key_dim = spec.key_dim;
                    out.push_back(std::move(ts));
                }
            }
        }
    }
    status = make_ok();
    return out;
}

// -----------------------------------------------------------------------------
// Scoring helpers
// -----------------------------------------------------------------------------

struct ScoreResult {
    Status status;
    double evidence_mass = 0.0;
    double answer_probability = 0.0;
    double top1_probability = 0.0;
    double answer_reciprocal_rank = 0.0;
    uint32_t top1_token_index = 0;
    uint32_t evidence_retained = 0;
    double evidence_recall = 0.0;
    bool answer_retained = false;
};

ScoreResult score_rows(const ContextTask & task,
                       const std::vector<uint32_t> & token_indices,
                       const std::vector<float> & keys,
                       const std::vector<bool> & evidence_mask) {
    ScoreResult out;
    const size_t rows = token_indices.size();
    const size_t dim = task.query_key.size();
    if (rows == 0) {
        out.status = make_nodata("no-retained-tokens");
        return out;
    }
    const double inv_sqrt_dim = 1.0 / std::sqrt(static_cast<double>(dim));
    std::vector<double> logits(rows, 0.0);
    double max_logit = -std::numeric_limits<double>::infinity();
    for (size_t r = 0; r < rows; ++r) {
        double dot = 0.0;
        const size_t base = r * dim;
        for (size_t d = 0; d < dim; ++d) {
            dot += static_cast<double>(task.query_key[d]) *
                   static_cast<double>(keys[base + d]);
        }
        const double logit = dot * inv_sqrt_dim;
        if (!std::isfinite(logit)) {
            out.status = make_rejected("nonfinite-retrieval-logit");
            return out;
        }
        logits[r] = logit;
        if (logit > max_logit) {
            max_logit = logit;
        }
    }
    double sum_exp = 0.0;
    std::vector<double> probs(rows, 0.0);
    for (size_t r = 0; r < rows; ++r) {
        const double e = std::exp(logits[r] - max_logit);
        probs[r] = e;
        sum_exp += e;
    }
    if (!(sum_exp > 0.0) || !std::isfinite(sum_exp)) {
        out.status = make_rejected("invalid-softmax-sum");
        return out;
    }
    for (size_t r = 0; r < rows; ++r) {
        probs[r] /= sum_exp;
    }

    auto row_better = [&](size_t a, size_t b) {
        if (probs[a] > probs[b]) {
            return true;
        }
        if (probs[a] < probs[b]) {
            return false;
        }
        return token_indices[a] < token_indices[b];
    };

    size_t top1_row = 0;
    for (size_t r = 1; r < rows; ++r) {
        if (row_better(r, top1_row)) {
            top1_row = r;
        }
    }
    out.top1_probability = probs[top1_row];
    out.top1_token_index = token_indices[top1_row];

    double evidence_mass = 0.0;
    uint32_t evidence_retained = 0;
    bool answer_retained = false;
    size_t answer_row = 0;
    for (size_t r = 0; r < rows; ++r) {
        const uint32_t orig = token_indices[r];
        if (orig < evidence_mask.size() && evidence_mask[orig]) {
            evidence_mass += probs[r];
            ++evidence_retained;
        }
        if (orig == task.answer_token_index) {
            answer_retained = true;
            answer_row = r;
        }
    }
    out.evidence_mass = evidence_mass;
    out.evidence_retained = evidence_retained;
    out.evidence_recall =
        task.evidence_token_indices.empty()
            ? 0.0
            : static_cast<double>(evidence_retained) /
                  static_cast<double>(task.evidence_token_indices.size());
    out.answer_retained = answer_retained;
    if (answer_retained) {
        out.answer_probability = probs[answer_row];
        size_t better_count = 0;
        for (size_t r = 0; r < rows; ++r) {
            if (r == answer_row) {
                continue;
            }
            if (row_better(r, answer_row)) {
                ++better_count;
            }
        }
        const double rank = static_cast<double>(better_count + 1);
        out.answer_reciprocal_rank = 1.0 / rank;
    }
    out.status = make_ok();
    return out;
}

// -----------------------------------------------------------------------------
// Compression validation / policy application
// -----------------------------------------------------------------------------

Status validate_compressed(const ContextTask & task, const KvCache & input,
                           const CompressedContext & cc, bool require_lossless) {
    if (!cc.status.ok()) {
        return cc.status;
    }
    if (cc.token_indices.empty()) {
        return make_nodata("no-retained-tokens");
    }
    if (cc.encoded_bytes == 0) {
        return make_rejected("invalid-encoded-bytes");
    }
    const size_t rows = cc.token_indices.size();
    const size_t key_dim = task.query_key.size();
    const size_t value_dim = key_dim;
    if (key_dim == 0 || input.key_dim != key_dim ||
        input.value_dim != value_dim) {
        return make_rejected("kv-dimension-mismatch");
    }
    if (cc.keys.size() != rows * key_dim) {
        return make_rejected("compressed-key-shape-mismatch");
    }
    if (cc.values.size() != rows * value_dim) {
        return make_rejected("compressed-value-shape-mismatch");
    }
    for (size_t r = 0; r < rows; ++r) {
        const uint32_t idx = cc.token_indices[r];
        if (idx >= input.token_count) {
            return make_rejected("compressed-token-index-out-of-bounds");
        }
        if (r > 0 && idx <= cc.token_indices[r - 1]) {
            return make_rejected("compressed-token-indices-not-strictly-increasing");
        }
    }
    for (float v : cc.keys) {
        if (!is_finite_float(v)) {
            return make_rejected("nonfinite-compressed-key");
        }
    }
    for (float v : cc.values) {
        if (!is_finite_float(v)) {
            return make_rejected("nonfinite-compressed-value");
        }
    }
    if (require_lossless) {
        const uint64_t raw = raw_kv_bytes(task);
        if (rows != input.token_count || cc.encoded_bytes != raw) {
            return make_rejected("lossless-baseline-not-lossless");
        }
        for (size_t r = 0; r < rows; ++r) {
            if (cc.token_indices[r] != static_cast<uint32_t>(r)) {
                return make_rejected("lossless-baseline-not-lossless");
            }
        }
        if (cc.keys.size() != input.keys.size() ||
            cc.values.size() != input.values.size()) {
            return make_rejected("lossless-baseline-not-lossless");
        }
        if (!cc.keys.empty() &&
            std::memcmp(cc.keys.data(), input.keys.data(),
                        input.keys.size() * sizeof(float)) != 0) {
            return make_rejected("lossless-baseline-not-lossless");
        }
        if (!cc.values.empty() &&
            std::memcmp(cc.values.data(), input.values.data(),
                        input.values.size() * sizeof(float)) != 0) {
            return make_rejected("lossless-baseline-not-lossless");
        }
    }
    return make_ok();
}

CompressedContext identity_compressed(const KvCache & kv, uint64_t raw_bytes) {
    CompressedContext cc;
    cc.status = make_ok();
    cc.encoded_bytes = raw_bytes;
    cc.token_indices.resize(kv.token_count);
    for (uint32_t i = 0; i < kv.token_count; ++i) {
        cc.token_indices[i] = i;
    }
    cc.keys = kv.keys;
    cc.values = kv.values;
    return cc;
}

CompressedContext truncate_compressed(const ContextTask & task,
                                      const KvCache & kv, uint64_t keep,
                                      TruncationSide side) {
    CompressedContext cc;
    const uint64_t n = static_cast<uint64_t>(task.tokens.size());
    if (keep > n) {
        keep = n;
    }
    if (keep == 0) {
        cc.status = make_nodata("no-retained-tokens");
        return cc;
    }
    const uint64_t start = (side == TruncationSide::KeepPrefix) ? 0 : (n - keep);
    const uint32_t key_dim = kv.key_dim;
    const uint32_t value_dim = kv.value_dim;
    cc.status = make_ok();
    cc.encoded_bytes = keep * raw_token_bytes(task);
    cc.token_indices.resize(static_cast<size_t>(keep));
    cc.keys.resize(static_cast<size_t>(keep) * key_dim);
    cc.values.resize(static_cast<size_t>(keep) * value_dim);
    for (uint64_t i = 0; i < keep; ++i) {
        const uint32_t src = static_cast<uint32_t>(start + i);
        cc.token_indices[static_cast<size_t>(i)] = src;
        for (uint32_t d = 0; d < key_dim; ++d) {
            cc.keys[static_cast<size_t>(i) * key_dim + d] =
                kv.keys[static_cast<size_t>(src) * key_dim + d];
        }
        for (uint32_t d = 0; d < value_dim; ++d) {
            cc.values[static_cast<size_t>(i) * value_dim + d] =
                kv.values[static_cast<size_t>(src) * value_dim + d];
        }
    }
    return cc;
}

CompressedContext apply_policy(const Policy & policy, const ContextTask & task,
                               const KvCache & kv) {
    try {
        switch (policy.kind) {
            case PolicyKind::LosslessBaseline:
                if (policy.kv_codec) {
                    return policy.kv_codec(kv);
                }
                return identity_compressed(kv, raw_kv_bytes(task));
            case PolicyKind::KvCodec:
                return policy.kv_codec(kv);
            case PolicyKind::ContextTransform:
                return policy.context_transform(task);
            case PolicyKind::TruncationControl:
                return truncate_compressed(task, kv, policy.truncation_keep_tokens,
                                           policy.truncation_side);
        }
    } catch (const std::exception &) {
        CompressedContext cc;
        cc.status = make_rejected("codec-exception");
        return cc;
    } catch (...) {
        CompressedContext cc;
        cc.status = make_rejected("codec-exception-unknown");
        return cc;
    }
    CompressedContext cc;
    cc.status = make_rejected("invalid-policy-kind");
    return cc;
}

// -----------------------------------------------------------------------------
// Canonical JSON
// -----------------------------------------------------------------------------

std::string task_canonical_json_impl(const ContextTask & task) {
    std::ostringstream os;
    os << "{\"task_id\":" << json_string(task.task_id)
       << ",\"provenance\":" << json_string(task.provenance)
       << ",\"fixture_label\":" << json_string(task.fixture_label)
       << ",\"context_length\":" << task.context_length
       << ",\"depth\":" << json_double(task.depth)
       << ",\"needle_position\":" << task.needle_position
       << ",\"needle_token_count\":" << task.needle_token_count
       << ",\"entity_id\":" << task.entity_id
       << ",\"paraphrase_id\":" << task.paraphrase_id
       << ",\"query_text\":" << json_string(task.query_text)
       << ",\"query_key\":" << json_float_array(task.query_key)
       << ",\"expected_answer\":" << json_string(task.expected_answer)
       << ",\"answer_token_index\":" << task.answer_token_index
       << ",\"evidence_token_indices\":"
       << json_u32_array(task.evidence_token_indices)
       << ",\"tokens\":[";
    for (size_t i = 0; i < task.tokens.size(); ++i) {
        const ContextToken & tok = task.tokens[i];
        if (i > 0) {
            os << ",";
        }
        os << "{\"text\":" << json_string(tok.text)
           << ",\"key\":" << json_float_array(tok.key)
           << ",\"value\":" << json_float_array(tok.value)
           << ",\"is_evidence\":" << json_bool(tok.is_evidence)
           << ",\"is_answer\":" << json_bool(tok.is_answer) << "}";
    }
    os << "]}";
    return os.str();
}

std::string tasks_list_canonical_json(const std::vector<ContextTask> & tasks) {
    std::string out = "[";
    for (size_t i = 0; i < tasks.size(); ++i) {
        if (i > 0) {
            out.push_back(',');
        }
        out += task_canonical_json_impl(tasks[i]);
    }
    out.push_back(']');
    return out;
}

void append_policy_aggregate_json(std::ostringstream & os,
                                  const PolicyAggregate & p) {
    os << "{\"policy_id\":" << json_string(p.policy_id)
       << ",\"policy_kind\":"
       << json_string(policy_kind_name(p.policy_kind))
       << ",\"is_control\":" << json_bool(p.is_control)
       << ",\"is_matched_control\":" << json_bool(p.is_matched_control)
       << ",\"matched_policy_id\":" << json_string(p.matched_policy_id)
       << ",\"metrics_defined\":" << json_bool(p.metrics_defined)
       << ",\"tasks_total\":" << p.tasks_total
       << ",\"tasks_defined\":" << p.tasks_defined
       << ",\"tasks_nodata\":" << p.tasks_nodata
       << ",\"tasks_rejected\":" << p.tasks_rejected
       << ",\"retrieval_accuracy\":" << json_double(p.retrieval_accuracy)
       << ",\"evidence_recall\":" << json_double(p.evidence_recall)
       << ",\"evidence_attention_preservation\":"
       << json_double(p.evidence_attention_preservation)
       << ",\"min_evidence_attention_preservation\":"
       << json_double(p.min_evidence_attention_preservation)
       << ",\"answer_reciprocal_rank\":"
       << json_double(p.answer_reciprocal_rank)
       << ",\"mean_retained_fraction\":"
       << json_double(p.mean_retained_fraction)
       << ",\"bytes_defined\":" << json_bool(p.bytes_defined)
       << ",\"total_raw_bytes\":" << json_u64(p.total_raw_bytes)
       << ",\"total_encoded_bytes\":" << json_u64(p.total_encoded_bytes)
       << ",\"overall_compression_ratio\":"
       << json_double(p.overall_compression_ratio)
       << ",\"mean_compression_ratio\":"
       << json_double(p.mean_compression_ratio)
       << ",\"by_depth\":[";
    for (size_t i = 0; i < p.by_depth.size(); ++i) {
        const DepthBucketMetrics & b = p.by_depth[i];
        if (i > 0) {
            os << ",";
        }
        os << "{\"depth\":" << json_double(b.depth)
           << ",\"tasks\":" << b.tasks
           << ",\"retrieval_accuracy\":" << json_double(b.retrieval_accuracy)
           << ",\"evidence_recall\":" << json_double(b.evidence_recall)
           << ",\"evidence_attention_preservation\":"
           << json_double(b.evidence_attention_preservation) << "}";
    }
    os << "],\"by_length\":[";
    for (size_t i = 0; i < p.by_length.size(); ++i) {
        const LengthBucketMetrics & b = p.by_length[i];
        if (i > 0) {
            os << ",";
        }
        os << "{\"context_length\":" << b.context_length
           << ",\"tasks\":" << b.tasks
           << ",\"retrieval_accuracy\":" << json_double(b.retrieval_accuracy)
           << ",\"evidence_recall\":" << json_double(b.evidence_recall)
           << ",\"evidence_attention_preservation\":"
           << json_double(b.evidence_attention_preservation) << "}";
    }
    os << "]}";
}

void append_task_result_json(std::ostringstream & os,
                             const TaskPolicyResult & r) {
    os << "{\"task_id\":" << json_string(r.task_id)
       << ",\"policy_id\":" << json_string(r.policy_id)
       << ",\"policy_kind\":" << json_string(policy_kind_name(r.policy_kind))
       << ",\"is_control\":" << json_bool(r.is_control)
       << ",\"is_matched_control\":" << json_bool(r.is_matched_control)
       << ",\"matched_policy_id\":" << json_string(r.matched_policy_id)
       << ",\"status\":" << json_string(r.status.token())
       << ",\"metrics_defined\":" << json_bool(r.metrics_defined)
       << ",\"bytes_valid\":" << json_bool(r.bytes_valid)
       << ",\"context_length\":" << r.context_length
       << ",\"retained_tokens\":" << r.retained_tokens
       << ",\"raw_bytes\":" << json_u64(r.raw_bytes)
       << ",\"encoded_bytes\":" << json_u64(r.encoded_bytes)
       << ",\"compression_ratio\":" << json_double(r.compression_ratio)
       << ",\"retained_fraction\":" << json_double(r.retained_fraction)
       << ",\"evidence_total\":" << r.evidence_total
       << ",\"evidence_retained\":" << r.evidence_retained
       << ",\"evidence_recall\":" << json_double(r.evidence_recall)
       << ",\"reference_evidence_mass\":"
       << json_double(r.reference_evidence_mass)
       << ",\"reference_evidence_lift\":"
       << json_double(r.reference_evidence_lift)
       << ",\"compressed_evidence_mass\":"
       << json_double(r.compressed_evidence_mass)
       << ",\"evidence_attention_preservation\":"
       << json_double(r.evidence_attention_preservation)
       << ",\"answer_probability\":" << json_double(r.answer_probability)
       << ",\"top1_probability\":" << json_double(r.top1_probability)
       << ",\"answer_reciprocal_rank\":"
       << json_double(r.answer_reciprocal_rank)
       << ",\"answer_token_retained\":" << json_bool(r.answer_token_retained)
       << ",\"answer_extracted\":" << json_bool(r.answer_extracted)
       << ",\"retrieval_correct\":" << json_bool(r.retrieval_correct)
       << ",\"extracted_answer\":" << json_string(r.extracted_answer)
       << ",\"expected_answer\":" << json_string(r.expected_answer)
       << ",\"depth\":" << json_double(r.depth)
       << ",\"entity_id\":" << r.entity_id
       << ",\"paraphrase_id\":" << r.paraphrase_id << "}";
}

void init_base_report(EvalReport & report, const EvalRequest & request) {
    report.module_version = module_version();
    report.execution_class = execution_class();
    report.scope = scope_note();
    report.answer_probability_threshold = request.answer_probability_threshold;
    report.min_reference_evidence_mass = request.min_reference_evidence_mass;
    report.min_reference_evidence_lift = request.min_reference_evidence_lift;
    report.matched_truncation_enabled = request.include_matched_truncation;
    report.matched_truncation_side = request.matched_truncation_side;
    report.tasks_sha256 =
        sha256_hex(tasks_list_canonical_json(request.tasks));
    bool all_synthetic = !request.tasks.empty();
    for (const ContextTask & task : request.tasks) {
        const bool synthetic =
            task.fixture_label.find("SYNTHETIC") != std::string::npos ||
            task.provenance.find("SYNTHETIC") != std::string::npos;
        if (!synthetic) {
            all_synthetic = false;
        }
    }
    report.synthetic = all_synthetic;
    report.provenance_label = all_synthetic ? "SYNTHETIC" : "MIXED";
}

void seal_report(EvalReport & report) {
    report.receipt_json = report_canonical_json(report);
    report.receipt_sha256 = sha256_hex(report.receipt_json);
}

bool valid_truncation_side(TruncationSide side) noexcept {
    return side == TruncationSide::KeepPrefix ||
           side == TruncationSide::KeepSuffix;
}

bool valid_policy_kind(PolicyKind kind) noexcept {
    return kind == PolicyKind::LosslessBaseline || kind == PolicyKind::KvCodec ||
           kind == PolicyKind::ContextTransform ||
           kind == PolicyKind::TruncationControl;
}

} // namespace

// -----------------------------------------------------------------------------
// Public task / synthetic API
// -----------------------------------------------------------------------------

Status validate_task(const ContextTask & task, std::string * detail) {
    std::string local;
    const bool ok = validate_task_detail(task, local);
    if (detail != nullptr) {
        *detail = local;
    }
    if (ok) {
        return make_ok();
    }
    return make_rejected("invalid-task:" + local);
}

TaskResult make_synthetic_task(const SyntheticTaskSpec & spec) {
    TaskResult result;
    if (spec.context_length < 8 || spec.context_length > 1048576u) {
        result.status = make_rejected("invalid-spec:context-length");
        return result;
    }
    if (!std::isfinite(spec.depth) || spec.depth < 0.0 || spec.depth > 1.0) {
        result.status = make_rejected("invalid-spec:depth");
        return result;
    }
    if (spec.key_dim == 0 || spec.key_dim > 256) {
        result.status = make_rejected("invalid-spec:key-dim");
        return result;
    }
    const uint32_t n = spec.context_length;
    if (spec.needle_position >= 0 &&
        static_cast<uint32_t>(spec.needle_position) > n - 3u) {
        result.status = make_rejected("invalid-spec:needle-position");
        return result;
    }

    const uint32_t needle_len = 3u;
    const uint32_t max_start = n - needle_len;
    uint32_t start = 0;
    double task_depth = spec.depth;
    if (spec.needle_position >= 0) {
        start = static_cast<uint32_t>(spec.needle_position);
        task_depth =
            static_cast<double>(start) / static_cast<double>(max_start);
    } else {
        const double scaled = spec.depth * static_cast<double>(max_start);
        int64_t pos = static_cast<int64_t>(std::floor(scaled + 0.5));
        if (pos < 0) {
            pos = 0;
        }
        if (pos > static_cast<int64_t>(max_start)) {
            pos = static_cast<int64_t>(max_start);
        }
        start = static_cast<uint32_t>(pos);
    }
    const double actual_depth = task_depth;

    ContextTask task;
    task.task_id =
        spec.task_id.empty()
            ? standard_task_id(n, actual_depth, spec.entity_id,
                               spec.paraphrase_id, spec.seed)
            : spec.task_id;
    task.provenance = "SYNTHETIC";
    task.fixture_label = "SYNTHETIC";
    task.context_length = n;
    task.depth = actual_depth;
    task.needle_position = start;
    task.needle_token_count = needle_len;
    task.entity_id = spec.entity_id;
    task.paraphrase_id = spec.paraphrase_id;

    const uint32_t dim = spec.key_dim;
    Rng filler_rng(mix64(spec.seed ^ 0x484159535441434BULL));
    task.tokens.resize(n);
    for (uint32_t i = 0; i < n; ++i) {
        ContextToken & tok = task.tokens[i];
        if (i % 8u == 0u) {
            tok.text = "record_" + std::to_string(i);
        } else if (i % 8u == 1u) {
            tok.text = "entity_d" + std::to_string((i / 8u) % 13u);
        } else if (i % 8u == 2u) {
            tok.text = "passcode";
        } else {
            tok.text = "decoy_" + std::to_string(i);
        }
        tok.key.resize(dim);
        tok.value.resize(dim);
        for (uint32_t d = 0; d < dim; ++d) {
            tok.key[d] = static_cast<float>(0.05 * filler_rng.sym());
            tok.value[d] = static_cast<float>(filler_rng.sym());
        }
        tok.is_evidence = false;
        tok.is_answer = false;
    }

    Rng query_rng(mix64(
        mix64(spec.seed ^ 0x5155455259ULL) ^
        mix64(static_cast<uint64_t>(spec.entity_id) + 0x454E54495459ULL)));
    const std::vector<float> q = direction_vector(query_rng, dim);
    task.query_key = q;

    Rng needle_rng(mix64(
        mix64(spec.seed ^ 0x4E4545444C45ULL) ^
        mix64(static_cast<uint64_t>(spec.entity_id) + 0x56414C5545ULL)));
    const std::string entity_text = "entity_" + std::to_string(spec.entity_id);
    const std::string answer_text = "answer_e" + std::to_string(spec.entity_id);

    auto set_needle_token = [&](uint32_t idx, const std::string & text,
                                double amplitude, bool is_evidence,
                                bool is_answer) {
        ContextToken & tok = task.tokens[idx];
        tok.text = text;
        tok.is_evidence = is_evidence;
        tok.is_answer = is_answer;
        for (uint32_t d = 0; d < dim; ++d) {
            const double noise = 0.0005 * needle_rng.sym();
            tok.key[d] =
                static_cast<float>(amplitude * static_cast<double>(q[d]) +
                                   noise);
        }
        for (uint32_t d = 0; d < dim; ++d) {
            tok.value[d] = static_cast<float>(needle_rng.sym());
        }
    };

    set_needle_token(start, entity_text, 4.0, true, false);
    set_needle_token(start + 1u, "passcode", 4.0, true, false);
    set_needle_token(start + 2u, answer_text, 24.0, true, true);

    const char * templates[4] = {
        "what is the passcode for ",
        "retrieve the stored passcode of ",
        "find the secret code belonging to ",
        "which passcode is associated with ",
    };
    task.query_text =
        std::string(templates[spec.paraphrase_id % 4u]) + entity_text;
    task.expected_answer = answer_text;
    task.answer_token_index = start + 2u;
    task.evidence_token_indices = {start, start + 1u, start + 2u};

    std::string detail;
    if (!validate_task_detail(task, detail)) {
        result.status = make_rejected("synthetic-task-invalid:" + detail);
        return result;
    }
    result.status = make_ok();
    result.task = std::move(task);
    return result;
}

SuiteResult make_synthetic_suite(const SyntheticSuiteSpec & spec) {
    SuiteResult result;
    Status spec_status;
    const std::vector<SyntheticTaskSpec> specs = suite_specs(spec, spec_status);
    if (!spec_status.ok()) {
        result.status = spec_status;
        return result;
    }
    result.tasks.reserve(specs.size());
    for (const SyntheticTaskSpec & ts : specs) {
        TaskResult tr = make_synthetic_task(ts);
        if (!tr.status.ok()) {
            result.status = tr.status;
            result.tasks.clear();
            return result;
        }
        result.tasks.push_back(std::move(tr.task));
    }
    result.status = make_ok();
    return result;
}

Status task_to_kv_cache(const ContextTask & task, KvCache & out) {
    std::string detail;
    if (!validate_task_detail(task, detail)) {
        return make_rejected("invalid-task:" + detail);
    }
    const uint32_t n = static_cast<uint32_t>(task.tokens.size());
    const uint32_t dim = static_cast<uint32_t>(task.query_key.size());
    KvCache kv;
    kv.token_count = n;
    kv.key_dim = dim;
    kv.value_dim = dim;
    kv.keys.reserve(static_cast<size_t>(n) * dim);
    kv.values.reserve(static_cast<size_t>(n) * dim);
    for (const ContextToken & tok : task.tokens) {
        kv.keys.insert(kv.keys.end(), tok.key.begin(), tok.key.end());
        kv.values.insert(kv.values.end(), tok.value.begin(), tok.value.end());
    }
    out = std::move(kv);
    return make_ok();
}

uint64_t raw_token_bytes(const ContextTask & task) noexcept {
    const uint64_t key_dim = static_cast<uint64_t>(task.query_key.size());
    return key_dim * 2ULL * static_cast<uint64_t>(sizeof(float));
}

uint64_t raw_kv_bytes(const ContextTask & task) noexcept {
    return static_cast<uint64_t>(task.tokens.size()) * raw_token_bytes(task);
}

Policy make_lossless_policy(const std::string & id) {
    Policy p;
    p.id = id;
    p.kind = PolicyKind::LosslessBaseline;
    return p;
}

Policy make_truncation_policy(const std::string & id, uint32_t keep_tokens,
                              TruncationSide side) {
    Policy p;
    p.id = id;
    p.kind = PolicyKind::TruncationControl;
    p.truncation_keep_tokens = keep_tokens;
    p.truncation_side = side;
    return p;
}

// -----------------------------------------------------------------------------
// Canonical JSON / receipt public API
// -----------------------------------------------------------------------------

std::string sha256_hex(const void * data, size_t len) {
    uint32_t state[8] = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
                         0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};
    const uint8_t * bytes = static_cast<const uint8_t *>(data);
    const size_t full = len / 64;
    for (size_t i = 0; i < full; ++i) {
        sha256_transform(state, bytes + i * 64);
    }
    uint8_t tail[128];
    std::memset(tail, 0, sizeof(tail));
    const size_t rem = len % 64;
    if (rem > 0 && bytes != nullptr) {
        std::memcpy(tail, bytes + full * 64, rem);
    }
    tail[rem] = 0x80u;
    const size_t total_tail = (rem + 1 + 8 <= 64) ? 64 : 128;
    const uint64_t bitlen = static_cast<uint64_t>(len) * 8ull;
    for (int i = 0; i < 8; ++i) {
        tail[total_tail - 1 - static_cast<size_t>(i)] =
            static_cast<uint8_t>((bitlen >> (8 * i)) & 0xffu);
    }
    sha256_transform(state, tail);
    if (total_tail == 128) {
        sha256_transform(state, tail + 64);
    }
    uint8_t digest[32];
    for (int i = 0; i < 8; ++i) {
        digest[4 * i + 0] = static_cast<uint8_t>((state[i] >> 24) & 0xffu);
        digest[4 * i + 1] = static_cast<uint8_t>((state[i] >> 16) & 0xffu);
        digest[4 * i + 2] = static_cast<uint8_t>((state[i] >> 8) & 0xffu);
        digest[4 * i + 3] = static_cast<uint8_t>(state[i] & 0xffu);
    }
    return hex_from_bytes(digest, 32);
}

std::string sha256_hex(const std::string & bytes) {
    return sha256_hex(bytes.data(), bytes.size());
}

std::string task_canonical_json(const ContextTask & task) {
    return task_canonical_json_impl(task);
}

std::string task_sha256(const ContextTask & task) {
    return sha256_hex(task_canonical_json_impl(task));
}

std::string report_canonical_json(const EvalReport & report) {
    std::ostringstream os;
    os << "{\"schema\":\"lce-receipt-v1\""
       << ",\"module_version\":" << json_string(report.module_version)
       << ",\"execution_class\":" << json_string(report.execution_class)
       << ",\"scope\":" << json_string(report.scope)
       << ",\"status\":" << json_string(report.status.token())
       << ",\"provenance_label\":" << json_string(report.provenance_label)
       << ",\"synthetic\":" << json_bool(report.synthetic)
       << ",\"answer_probability_threshold\":"
       << json_double(report.answer_probability_threshold)
       << ",\"min_reference_evidence_mass\":"
       << json_double(report.min_reference_evidence_mass)
       << ",\"min_reference_evidence_lift\":"
       << json_double(report.min_reference_evidence_lift)
       << ",\"matched_truncation_enabled\":"
       << json_bool(report.matched_truncation_enabled)
       << ",\"matched_truncation_side\":"
       << json_string(truncation_side_name(report.matched_truncation_side))
       << ",\"tasks_sha256\":" << json_string(report.tasks_sha256)
       << ",\"policies\":[";
    for (size_t i = 0; i < report.policies.size(); ++i) {
        if (i > 0) {
            os << ",";
        }
        append_policy_aggregate_json(os, report.policies[i]);
    }
    os << "],\"task_results\":[";
    for (size_t i = 0; i < report.task_results.size(); ++i) {
        if (i > 0) {
            os << ",";
        }
        append_task_result_json(os, report.task_results[i]);
    }
    os << "]}";
    return os.str();
}

std::string report_seal_sha256(const EvalReport & report) {
    return sha256_hex(report_canonical_json(report));
}

bool verify_report_seal(const EvalReport & report) {
    if (report.receipt_sha256.empty()) {
        return false;
    }
    const std::string canonical = report_canonical_json(report);
    if (sha256_hex(canonical) != report.receipt_sha256) {
        return false;
    }
    if (!report.receipt_json.empty() && report.receipt_json != canonical) {
        return false;
    }
    return true;
}

// -----------------------------------------------------------------------------
// Evaluation
// -----------------------------------------------------------------------------

namespace {

struct BucketAcc {
    uint32_t tasks = 0;
    double accuracy_sum = 0.0;
    double recall_sum = 0.0;
    double preservation_sum = 0.0;
};

struct AggAcc {
    double accuracy_sum = 0.0;
    double recall_sum = 0.0;
    double preservation_sum = 0.0;
    double rr_sum = 0.0;
    double retained_fraction_sum = 0.0;
    double ratio_sum = 0.0;
    uint32_t ratio_count = 0;
    bool have_min = false;
    double min_preservation = 0.0;
    std::map<double, BucketAcc> depth;
    std::map<uint32_t, BucketAcc> length;
};

void fill_base_row(TaskPolicyResult & row, const ContextTask & task,
                   const std::string & policy_id, PolicyKind kind,
                   bool is_control, bool is_matched_control,
                   const std::string & matched_policy_id) {
    row.task_id = task.task_id;
    row.policy_id = policy_id;
    row.policy_kind = kind;
    row.is_control = is_control;
    row.is_matched_control = is_matched_control;
    row.matched_policy_id = matched_policy_id;
    row.status = make_nodata("uninitialized");
    row.context_length = task.context_length;
    row.raw_bytes = raw_kv_bytes(task);
    row.evidence_total =
        static_cast<uint32_t>(task.evidence_token_indices.size());
    row.expected_answer = task.expected_answer;
    row.depth = task.depth;
    row.entity_id = task.entity_id;
    row.paraphrase_id = task.paraphrase_id;
}

void populate_metrics(TaskPolicyResult & row, const ContextTask & task,
                      const CompressedContext & cc, const ScoreResult & score,
                      const ScoreResult & ref, double ref_lift,
                      double answer_threshold) {
    row.status = make_ok();
    row.bytes_valid = true;
    row.metrics_defined = true;
    row.retained_tokens = static_cast<uint32_t>(cc.token_indices.size());
    row.encoded_bytes = cc.encoded_bytes;
    row.compression_ratio =
        static_cast<double>(row.raw_bytes) / static_cast<double>(row.encoded_bytes);
    row.retained_fraction =
        static_cast<double>(row.retained_tokens) /
        static_cast<double>(row.context_length);
    row.evidence_recall = score.evidence_recall;
    row.evidence_retained = score.evidence_retained;
    row.reference_evidence_mass = ref.evidence_mass;
    row.reference_evidence_lift = ref_lift;
    row.compressed_evidence_mass = score.evidence_mass;
    row.evidence_attention_preservation =
        score.evidence_mass / ref.evidence_mass;
    row.answer_probability = score.answer_probability;
    row.top1_probability = score.top1_probability;
    row.answer_reciprocal_rank = score.answer_reciprocal_rank;
    row.answer_token_retained = score.answer_retained;
    if (score.top1_probability >= answer_threshold) {
        row.answer_extracted = true;
        row.extracted_answer = task.tokens[score.top1_token_index].text;
    } else {
        row.answer_extracted = false;
        row.extracted_answer.clear();
    }
    row.retrieval_correct =
        row.answer_extracted && row.extracted_answer == task.expected_answer;
}

void record_nodata_reason(std::string & first_nodata,
                          const std::string & reason) {
    if (first_nodata.empty()) {
        first_nodata = reason.empty() ? "unspecified" : reason;
    }
}

void record_rejected_reason(std::string & first_rejected,
                            const std::string & reason) {
    if (first_rejected.empty()) {
        first_rejected = reason.empty() ? "unspecified" : reason;
    }
}

} // namespace

EvalReport evaluate_long_context(const EvalRequest & request) {
    EvalReport report;
    init_base_report(report, request);

    // Threshold guards.
    if (!std::isfinite(request.answer_probability_threshold) ||
        request.answer_probability_threshold < 0.0 ||
        request.answer_probability_threshold > 1.0) {
        report.status = make_rejected("invalid-answer-probability-threshold");
        seal_report(report);
        return report;
    }
    if (!std::isfinite(request.min_reference_evidence_mass) ||
        request.min_reference_evidence_mass < 0.0) {
        report.status = make_rejected("invalid-min-reference-evidence-mass");
        seal_report(report);
        return report;
    }
    if (!std::isfinite(request.min_reference_evidence_lift) ||
        request.min_reference_evidence_lift < 0.0) {
        report.status = make_rejected("invalid-min-reference-evidence-lift");
        seal_report(report);
        return report;
    }
    if (!valid_truncation_side(request.matched_truncation_side)) {
        report.status = make_rejected("invalid-matched-truncation-side");
        seal_report(report);
        return report;
    }

    if (request.tasks.empty()) {
        report.status = make_nodata("no-tasks");
        seal_report(report);
        return report;
    }
    if (request.policies.empty()) {
        report.status = make_nodata("no-policies");
        seal_report(report);
        return report;
    }

    // Policy guards.
    bool have_lossless = false;
    for (size_t i = 0; i < request.policies.size(); ++i) {
        const Policy & p = request.policies[i];
        if (p.id.empty()) {
            report.status = make_rejected("policy-id-empty");
            seal_report(report);
            return report;
        }
        if (!valid_policy_kind(p.kind)) {
            report.status = make_rejected("invalid-policy-kind");
            seal_report(report);
            return report;
        }
        if (!valid_truncation_side(p.truncation_side)) {
            report.status = make_rejected("invalid-truncation-side");
            seal_report(report);
            return report;
        }
        if (p.kind == PolicyKind::KvCodec && !p.kv_codec) {
            report.status = make_rejected("missing-kv-codec-callback");
            seal_report(report);
            return report;
        }
        if (p.kind == PolicyKind::ContextTransform && !p.context_transform) {
            report.status = make_rejected("missing-context-transform-callback");
            seal_report(report);
            return report;
        }
        if (p.kind == PolicyKind::LosslessBaseline) {
            have_lossless = true;
            if (p.context_transform) {
                report.status =
                    make_rejected("lossless-baseline-context-transform-not-allowed");
                seal_report(report);
                return report;
            }
        }
        for (size_t j = 0; j < i; ++j) {
            if (request.policies[j].id == p.id) {
                report.status = make_rejected("duplicate-policy-id");
                seal_report(report);
                return report;
            }
        }
    }
    if (!have_lossless) {
        report.status = make_rejected("missing-lossless-baseline");
        seal_report(report);
        return report;
    }

    std::vector<std::string> matched_ids(request.policies.size());
    if (request.include_matched_truncation) {
        for (size_t i = 0; i < request.policies.size(); ++i) {
            const Policy & p = request.policies[i];
            if (is_control_policy_kind(p.kind)) {
                continue;
            }
            const std::string mid = "matched_truncation:" + p.id;
            for (const Policy & other : request.policies) {
                if (other.id == mid) {
                    report.status =
                        make_rejected("matched-control-id-collision");
                    seal_report(report);
                    return report;
                }
            }
            matched_ids[i] = mid;
        }
    }

    // Task guards.
    for (size_t i = 0; i < request.tasks.size(); ++i) {
        std::string detail;
        if (!validate_task_detail(request.tasks[i], detail)) {
            report.status = make_rejected(
                "invalid-task:" + request.tasks[i].task_id + ":" + detail);
            seal_report(report);
            return report;
        }
        for (size_t j = 0; j < i; ++j) {
            if (request.tasks[j].task_id == request.tasks[i].task_id) {
                report.status = make_rejected("duplicate-task-id");
                seal_report(report);
                return report;
            }
        }
    }

    // Aggregate metadata in deterministic order: primary policies first, then
    // matched truncation controls in primary policy order.
    std::vector<PolicyAggregate> aggregates;
    std::map<std::string, size_t> agg_index;
    for (const Policy & p : request.policies) {
        PolicyAggregate agg;
        agg.policy_id = p.id;
        agg.policy_kind = p.kind;
        agg.is_control = is_control_policy_kind(p.kind);
        agg.is_matched_control = false;
        agg_index[p.id] = aggregates.size();
        aggregates.push_back(std::move(agg));
    }
    if (request.include_matched_truncation) {
        for (size_t i = 0; i < request.policies.size(); ++i) {
            if (matched_ids[i].empty()) {
                continue;
            }
            PolicyAggregate agg;
            agg.policy_id = matched_ids[i];
            agg.policy_kind = PolicyKind::TruncationControl;
            agg.is_control = true;
            agg.is_matched_control = true;
            agg.matched_policy_id = request.policies[i].id;
            agg_index[agg.policy_id] = aggregates.size();
            aggregates.push_back(std::move(agg));
        }
    }
    std::vector<AggAcc> agg_acc(aggregates.size());

    std::string first_rejected;
    std::string first_nodata;
    std::vector<TaskPolicyResult> rows;

    for (const ContextTask & task : request.tasks) {
        KvCache kv;
        Status kv_status = task_to_kv_cache(task, kv);
        if (!kv_status.ok()) {
            first_rejected = kv_status.reason;
            // Emit one rejected row per primary policy for visibility.
            for (const Policy & p : request.policies) {
                TaskPolicyResult row;
                fill_base_row(row, task, p.id, p.kind,
                              is_control_policy_kind(p.kind), false, "");
                row.status = kv_status;
                rows.push_back(std::move(row));
            }
            continue;
        }

        std::vector<bool> evidence_mask(task.tokens.size(), false);
        for (uint32_t idx : task.evidence_token_indices) {
            evidence_mask[idx] = true;
        }

        const CompressedContext identity =
            identity_compressed(kv, raw_kv_bytes(task));
        const ScoreResult ref =
            score_rows(task, identity.token_indices, identity.keys,
                       evidence_mask);
        if (!ref.status.ok()) {
            if (ref.status.code == StatusCode::Rejected) {
                record_rejected_reason(first_rejected, ref.status.reason);
            } else {
                record_nodata_reason(first_nodata, ref.status.reason);
            }
            for (const Policy & p : request.policies) {
                TaskPolicyResult row;
                fill_base_row(row, task, p.id, p.kind,
                              is_control_policy_kind(p.kind), false, "");
                row.status = ref.status;
                rows.push_back(std::move(row));
            }
            continue;
        }

        const double uniform_evidence_mass =
            static_cast<double>(task.evidence_token_indices.size()) /
            static_cast<double>(task.tokens.size());
        const double ref_lift =
            uniform_evidence_mass > 0.0
                ? ref.evidence_mass / uniform_evidence_mass
                : 0.0;
        if (ref.evidence_mass < request.min_reference_evidence_mass ||
            ref_lift <= request.min_reference_evidence_lift) {
            const Status nodata = make_nodata("no-evidence-signal");
            record_nodata_reason(first_nodata, nodata.reason);
            for (const Policy & p : request.policies) {
                TaskPolicyResult row;
                fill_base_row(row, task, p.id, p.kind,
                              is_control_policy_kind(p.kind), false, "");
                row.status = nodata;
                rows.push_back(std::move(row));
            }
            continue;
        }

        for (size_t pi = 0; pi < request.policies.size(); ++pi) {
            const Policy & policy = request.policies[pi];
            TaskPolicyResult row;
            fill_base_row(row, task, policy.id, policy.kind,
                          is_control_policy_kind(policy.kind), false, "");

            CompressedContext cc = apply_policy(policy, task, kv);
            Status vstatus;
            if (policy.kind == PolicyKind::LosslessBaseline) {
                if (!cc.status.ok()) {
                    const std::string tail =
                        cc.status.reason.empty()
                            ? std::string(status_code_name(cc.status.code))
                            : cc.status.reason;
                    vstatus = make_rejected("lossless-baseline-failed:" + tail);
                } else {
                    vstatus = validate_compressed(task, kv, cc, true);
                    if (vstatus.code == StatusCode::NoData) {
                        vstatus =
                            make_rejected("lossless-baseline-not-lossless");
                    }
                }
            } else if (!cc.status.ok()) {
                vstatus = cc.status;
            } else {
                vstatus = validate_compressed(task, kv, cc, false);
            }

            if (!vstatus.ok()) {
                row.status = vstatus;
                if (vstatus.code == StatusCode::Rejected) {
                    record_rejected_reason(first_rejected, vstatus.reason);
                } else {
                    record_nodata_reason(first_nodata, vstatus.reason);
                }
                rows.push_back(std::move(row));
                continue;
            }

            const ScoreResult score =
                score_rows(task, cc.token_indices, cc.keys, evidence_mask);
            if (!score.status.ok()) {
                row.status = score.status;
                if (score.status.code == StatusCode::Rejected) {
                    record_rejected_reason(first_rejected, score.status.reason);
                } else {
                    record_nodata_reason(first_nodata, score.status.reason);
                }
                rows.push_back(std::move(row));
                continue;
            }

            populate_metrics(row, task, cc, score, ref, ref_lift,
                             request.answer_probability_threshold);
            rows.push_back(row);

            if (request.include_matched_truncation &&
                !matched_ids[pi].empty()) {
                const uint64_t token_bytes = raw_token_bytes(task);
                const uint64_t keep =
                    token_bytes > 0 ? cc.encoded_bytes / token_bytes : 0;
                TaskPolicyResult mrow;
                fill_base_row(mrow, task, matched_ids[pi],
                              PolicyKind::TruncationControl, true, true,
                              policy.id);
                CompressedContext mcc =
                    truncate_compressed(task, kv, keep,
                                        request.matched_truncation_side);
                Status mstatus;
                if (!mcc.status.ok()) {
                    mstatus = mcc.status;
                } else {
                    mstatus = validate_compressed(task, kv, mcc, false);
                }
                if (!mstatus.ok()) {
                    mrow.status = mstatus;
                    if (mstatus.code == StatusCode::Rejected) {
                        record_rejected_reason(first_rejected,
                                               mstatus.reason);
                    } else {
                        record_nodata_reason(first_nodata, mstatus.reason);
                    }
                    rows.push_back(std::move(mrow));
                    continue;
                }
                const ScoreResult mscore =
                    score_rows(task, mcc.token_indices, mcc.keys,
                               evidence_mask);
                if (!mscore.status.ok()) {
                    mrow.status = mscore.status;
                    if (mscore.status.code == StatusCode::Rejected) {
                        record_rejected_reason(first_rejected,
                                               mscore.status.reason);
                    } else {
                        record_nodata_reason(first_nodata,
                                             mscore.status.reason);
                    }
                    rows.push_back(std::move(mrow));
                    continue;
                }
                populate_metrics(mrow, task, mcc, mscore, ref, ref_lift,
                                 request.answer_probability_threshold);
                rows.push_back(std::move(mrow));
            }
        }
    }

    // Aggregate rows.
    uint64_t total_defined_rows = 0;
    for (const TaskPolicyResult & row : rows) {
        const auto it = agg_index.find(row.policy_id);
        if (it == agg_index.end()) {
            continue;
        }
        const size_t ai = it->second;
        PolicyAggregate & agg = aggregates[ai];
        AggAcc & acc = agg_acc[ai];
        agg.tasks_total += 1;
        if (row.metrics_defined) {
            agg.tasks_defined += 1;
            ++total_defined_rows;
            const double acc_val = row.retrieval_correct ? 1.0 : 0.0;
            acc.accuracy_sum += acc_val;
            acc.recall_sum += row.evidence_recall;
            acc.preservation_sum += row.evidence_attention_preservation;
            acc.rr_sum += row.answer_reciprocal_rank;
            acc.retained_fraction_sum += row.retained_fraction;
            if (!acc.have_min ||
                row.evidence_attention_preservation < acc.min_preservation) {
                acc.min_preservation = row.evidence_attention_preservation;
                acc.have_min = true;
            }
            BucketAcc & db = acc.depth[row.depth];
            db.tasks += 1;
            db.accuracy_sum += acc_val;
            db.recall_sum += row.evidence_recall;
            db.preservation_sum += row.evidence_attention_preservation;
            BucketAcc & lb = acc.length[row.context_length];
            lb.tasks += 1;
            lb.accuracy_sum += acc_val;
            lb.recall_sum += row.evidence_recall;
            lb.preservation_sum += row.evidence_attention_preservation;
        } else if (row.status.code == StatusCode::NoData) {
            agg.tasks_nodata += 1;
        } else if (row.status.code == StatusCode::Rejected) {
            agg.tasks_rejected += 1;
        }
        if (row.bytes_valid) {
            agg.bytes_defined = true;
            agg.total_raw_bytes += row.raw_bytes;
            agg.total_encoded_bytes += row.encoded_bytes;
            acc.ratio_sum += row.compression_ratio;
            acc.ratio_count += 1;
        }
    }

    for (size_t ai = 0; ai < aggregates.size(); ++ai) {
        PolicyAggregate & agg = aggregates[ai];
        const AggAcc & acc = agg_acc[ai];
        if (agg.tasks_defined > 0) {
            agg.metrics_defined = true;
            const double denom = static_cast<double>(agg.tasks_defined);
            agg.retrieval_accuracy = acc.accuracy_sum / denom;
            agg.evidence_recall = acc.recall_sum / denom;
            agg.evidence_attention_preservation =
                acc.preservation_sum / denom;
            agg.min_evidence_attention_preservation = acc.min_preservation;
            agg.answer_reciprocal_rank = acc.rr_sum / denom;
            agg.mean_retained_fraction = acc.retained_fraction_sum / denom;
        }
        if (agg.bytes_defined) {
            agg.overall_compression_ratio =
                agg.total_encoded_bytes > 0
                    ? static_cast<double>(agg.total_raw_bytes) /
                          static_cast<double>(agg.total_encoded_bytes)
                    : 0.0;
            agg.mean_compression_ratio =
                acc.ratio_count > 0
                    ? acc.ratio_sum / static_cast<double>(acc.ratio_count)
                    : 0.0;
        }
        for (const auto & entry : acc.depth) {
            const BucketAcc & b = entry.second;
            if (b.tasks == 0) {
                continue;
            }
            DepthBucketMetrics bm;
            bm.depth = entry.first;
            bm.tasks = b.tasks;
            const double d = static_cast<double>(b.tasks);
            bm.retrieval_accuracy = b.accuracy_sum / d;
            bm.evidence_recall = b.recall_sum / d;
            bm.evidence_attention_preservation = b.preservation_sum / d;
            agg.by_depth.push_back(bm);
        }
        for (const auto & entry : acc.length) {
            const BucketAcc & b = entry.second;
            if (b.tasks == 0) {
                continue;
            }
            LengthBucketMetrics bm;
            bm.context_length = entry.first;
            bm.tasks = b.tasks;
            const double d = static_cast<double>(b.tasks);
            bm.retrieval_accuracy = b.accuracy_sum / d;
            bm.evidence_recall = b.recall_sum / d;
            bm.evidence_attention_preservation = b.preservation_sum / d;
            agg.by_length.push_back(bm);
        }
    }

    report.policies = std::move(aggregates);
    report.task_results = std::move(rows);

    if (!first_rejected.empty()) {
        report.status = make_rejected(first_rejected);
    } else if (total_defined_rows == 0) {
        report.status =
            make_nodata(first_nodata.empty() ? "no-defined-metrics"
                                             : first_nodata);
    } else {
        report.status = make_ok();
    }
    seal_report(report);
    return report;
}

} // namespace lce
} // namespace cyber_llama
