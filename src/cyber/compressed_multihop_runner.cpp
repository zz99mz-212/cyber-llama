// R259 clean-room synthetic compressed multi-hop / nextgen runner prototype.
// Classical CPU only, deterministic, no live model and no quantum claim.

#include "cyber_llama/compressed_multihop_runner.hpp"

#include "cyber_llama/kv_error_compensation.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace cyber_llama {
namespace cmh {

namespace {

constexpr double kNormEps = 1.0e-12;

bool has_component(const std::vector<Component> & list, Component c) {
    return std::find(list.begin(), list.end(), c) != list.end();
}

double clamp01(double v) {
    if (!(v > 0.0)) {
        return 0.0;
    }
    if (v > 1.0) {
        return 1.0;
    }
    return v;
}

bool all_finite(const std::vector<double> & v) {
    for (double x : v) {
        if (!std::isfinite(x)) {
            return false;
        }
    }
    return true;
}

double dot(const std::vector<double> & a, const std::vector<double> & b) {
    const size_t n = std::min(a.size(), b.size());
    double acc = 0.0;
    for (size_t i = 0; i < n; ++i) {
        acc += a[i] * b[i];
    }
    return acc;
}

double l2_norm(const std::vector<double> & v) {
    return std::sqrt(std::max(0.0, dot(v, v)));
}

std::vector<double> normalize(std::vector<double> v) {
    const double n = l2_norm(v);
    if (!(n > kNormEps) || !std::isfinite(n)) {
        std::vector<double> fallback(v.size(), 0.0);
        if (!fallback.empty()) {
            fallback[0] = 1.0;
        }
        return fallback;
    }
    for (double & x : v) {
        x /= n;
    }
    return v;
}

std::vector<double> softmax(const std::vector<double> & scores) {
    std::vector<double> p(scores.size(), 0.0);
    if (scores.empty()) {
        return p;
    }
    double max_score = scores[0];
    for (double s : scores) {
        if (s > max_score) {
            max_score = s;
        }
    }
    double sum = 0.0;
    for (size_t i = 0; i < scores.size(); ++i) {
        p[i] = std::exp(scores[i] - max_score);
        sum += p[i];
    }
    if (!(sum > 0.0) || !std::isfinite(sum)) {
        const double uniform = 1.0 / static_cast<double>(scores.size());
        for (double & x : p) {
            x = uniform;
        }
        return p;
    }
    for (double & x : p) {
        x /= sum;
    }
    return p;
}

double normalized_entropy(const std::vector<double> & p) {
    if (p.size() < 2) {
        return 0.0;
    }
    double h = 0.0;
    for (double x : p) {
        if (x > 0.0) {
            h -= x * std::log(x);
        }
    }
    return clamp01(h / std::log(static_cast<double>(p.size())));
}

double top2_margin(const std::vector<double> & p) {
    double m1 = 0.0;
    double m2 = 0.0;
    for (double x : p) {
        if (x > m1) {
            m2 = m1;
            m1 = x;
        } else if (x > m2) {
            m2 = x;
        }
    }
    return m1 > 0.0 ? (m1 - m2) / m1 : 0.0;
}

uint64_t splitmix64(uint64_t & state) {
    state += 0x9E3779B97F4A7C15ULL;
    uint64_t z = state;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

double unit_from_bits(uint64_t bits) {
    return static_cast<double>(bits >> 11) / 9007199254740992.0; // 2^53
}

std::vector<std::string> task_entity_names(const SyntheticTask & task) {
    std::vector<std::string> names;
    auto add = [&names](const std::string & n) {
        if (n.empty()) {
            return;
        }
        if (std::find(names.begin(), names.end(), n) == names.end()) {
            names.push_back(n);
        }
    };
    add(task.start_entity);
    for (const SyntheticFact & f : task.facts) {
        add(f.subject);
        add(f.object);
    }
    return names;
}

uint32_t entity_index(const std::vector<std::string> & names,
                      const std::string & name) {
    for (size_t i = 0; i < names.size(); ++i) {
        if (names[i] == name) {
            return static_cast<uint32_t>(i);
        }
    }
    return 0;
}

uint32_t decode_entity(const std::vector<double> & latent, uint32_t count,
                       uint32_t dim) {
    uint32_t best = 0;
    double best_score = -std::numeric_limits<double>::infinity();
    for (uint32_t i = 0; i < count; ++i) {
        const double s = dot(latent, entity_vector(i, dim));
        if (s > best_score) {
            best_score = s;
            best = i;
        }
    }
    return best;
}

// ---------------------------------------------------------------------------
// Deterministic JSON rendering for the combined receipt.
// ---------------------------------------------------------------------------

std::string json_escape(const std::string & in) {
    std::string out;
    out.reserve(in.size() + 8);
    static const char * kHex = "0123456789abcdef";
    for (unsigned char c : in) {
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
                    out.push_back(kHex[(c >> 4) & 0xFu]);
                    out.push_back(kHex[c & 0xFu]);
                } else {
                    out.push_back(static_cast<char>(c));
                }
                break;
        }
    }
    return out;
}

std::string jstr(const std::string & s) {
    return std::string("\"") + json_escape(s) + "\"";
}

const char * jbool(bool v) {
    return v ? "true" : "false";
}

std::string jnum(double v) {
    if (!std::isfinite(v)) {
        return "0";
    }
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.17g", v);
    return std::string(buf);
}

std::string ju64(uint64_t v) {
    return std::to_string(v);
}

std::string ji64(int64_t v) {
    return std::to_string(v);
}

std::string jarr_str(const std::vector<std::string> & v) {
    std::string out = "[";
    for (size_t i = 0; i < v.size(); ++i) {
        if (i != 0) {
            out.push_back(',');
        }
        out += jstr(v[i]);
    }
    out.push_back(']');
    return out;
}

std::string jarr_num(const std::vector<double> & v) {
    std::string out = "[";
    for (size_t i = 0; i < v.size(); ++i) {
        if (i != 0) {
            out.push_back(',');
        }
        out += jnum(v[i]);
    }
    out.push_back(']');
    return out;
}

std::string jarr_u32(const std::vector<uint32_t> & v) {
    std::string out = "[";
    for (size_t i = 0; i < v.size(); ++i) {
        if (i != 0) {
            out.push_back(',');
        }
        out += std::to_string(v[i]);
    }
    out.push_back(']');
    return out;
}

// ---------------------------------------------------------------------------
// Executor bookkeeping shared by the multi_hop callback and the receipt.
// ---------------------------------------------------------------------------

struct ExecState {
    const RunnerRequest * request = nullptr;
    const SyntheticTask * task = nullptr;
    std::vector<std::string> names;
    uint32_t entity_count = 0;
    uint32_t planned_hops = 0;

    std::vector<HopKvRecord> records;
    CompressionStats compression;
    std::vector<uint32_t> resolved_entities;
    std::vector<std::string> resolved_names;
    uint64_t compute_units = 0;
    uint32_t compute_hops = 0;

    double last_entropy = 0.0;
    double last_margin = 0.0;
    double last_residual = 0.0;

    working_memory::WorkingMemory working_memory;
    bool wm_enabled = false;
    bool wm_used = false;
    uint64_t wm_bytes = 0;
    double wm_max_rel_error = 0.0;

    Status fail_status = Status::Ok;
    std::string fail_reason;
};

// One synthetic KV block: per token a key vector followed by a value vector.
// Each chain fact is one associative token: key = subject embedding,
// value = object embedding. Multi-hop retrieval is then a genuine repeated
// associative lookup over the carried latent workspace.
struct KvBlock {
    std::vector<float> data;
    uint32_t tokens = 0;
    uint32_t dim = 0;
};

KvBlock build_kv_block(const SyntheticTask & task,
                       const std::vector<std::string> & names,
                       const SyntheticModelConfig & model) {
    KvBlock block;
    block.dim = model.kv_dim;
    const uint32_t capacity = std::max(1u, model.kv_tokens);
    block.tokens = std::min<uint32_t>(
        capacity, static_cast<uint32_t>(task.facts.size()));
    block.data.assign(static_cast<size_t>(block.tokens) * 2u * block.dim, 0.0f);
    for (uint32_t t = 0; t < block.tokens; ++t) {
        const SyntheticFact & fact = task.facts[t];
        const std::vector<double> key = entity_vector(entity_index(names, fact.subject),
                                                     block.dim);
        const std::vector<double> value = entity_vector(entity_index(names, fact.object),
                                                       block.dim);
        const size_t base = static_cast<size_t>(t) * 2u * block.dim;
        for (uint32_t d = 0; d < block.dim; ++d) {
            block.data[base + d] = static_cast<float>(key[d]);
            block.data[base + block.dim + d] = static_cast<float>(value[d]);
        }
    }
    return block;
}

struct Readout {
    std::vector<double> next;
    std::vector<double> probs;
};

Readout attend_readout(const std::vector<double> & query, const KvBlock & block,
                       double scale, double residual_mix, uint32_t layer) {
    Readout out;
    if (block.tokens == 0 || block.dim == 0 ||
        query.size() != static_cast<size_t>(block.dim)) {
        out.next = query;
        return out;
    }
    const double layer_scale = 1.0 + 0.02 * static_cast<double>(layer);
    std::vector<double> scores(block.tokens, 0.0);
    for (uint32_t t = 0; t < block.tokens; ++t) {
        const size_t base = static_cast<size_t>(t) * 2u * block.dim;
        double s = 0.0;
        for (uint32_t d = 0; d < block.dim; ++d) {
            s += query[d] * static_cast<double>(block.data[base + d]);
        }
        scores[t] = s * scale * layer_scale;
    }
    out.probs = softmax(scores);

    std::vector<double> readout(block.dim, 0.0);
    for (uint32_t t = 0; t < block.tokens; ++t) {
        const size_t base = static_cast<size_t>(t) * 2u * block.dim + block.dim;
        for (uint32_t d = 0; d < block.dim; ++d) {
            readout[d] += out.probs[t] * static_cast<double>(block.data[base + d]);
        }
    }
    std::vector<double> next(block.dim, 0.0);
    for (uint32_t d = 0; d < block.dim; ++d) {
        next[d] = (1.0 - residual_mix) * readout[d] + residual_mix * query[d];
    }
    out.next = normalize(std::move(next));
    return out;
}

// ---------------------------------------------------------------------------
// Receipt finalization.
// ---------------------------------------------------------------------------

RunnerReceipt finish(RunnerReceipt receipt) {
    receipt.canonical_json = canonical_json_for(receipt);
    receipt.receipt_sha256 = sha256_hex(receipt.canonical_json);
    return receipt;
}

RunnerReceipt fail_receipt(const RunnerReceipt & base, Status status,
                           const std::string & reason,
                           const std::string & stage) {
    RunnerReceipt r = base;
    if (r.status == Status::Ok) {
        r.status = status;
        r.reason = reason;
        r.failed_stage = stage;
    }
    return finish(std::move(r));
}

void note_failure(ExecState & exec, Status status, const std::string & reason) {
    if (exec.fail_status == Status::Ok) {
        exec.fail_status = status;
        exec.fail_reason = reason;
    }
}

std::string kv_codec_reason(kvec::KvEcStatus status) {
    return std::string(kvec::kv_ec_status_reason(status));
}

// ---------------------------------------------------------------------------
// One full pipeline run.
// ---------------------------------------------------------------------------

} // namespace

const char * execution_class() noexcept {
    return "classical-cpu-deterministic-synthetic";
}

const char * scope_note() noexcept {
    return "SYNTHETIC runner prototype: no live model, no weights, no quantum "
           "mechanism and no quantum speedup; classical deterministic CPU only.";
}

const char * status_name(Status status) noexcept {
    switch (status) {
        case Status::Ok: return "Ok";
        case Status::InvalidRequest: return "InvalidRequest";
        case Status::PlanRejected: return "PlanRejected";
        case Status::ExecutorRejected: return "ExecutorRejected";
        case Status::KvPolicyRejected: return "KvPolicyRejected";
        case Status::KvBudgetExceeded: return "KvBudgetExceeded";
        case Status::KvErrorFloor: return "KvErrorFloor";
        case Status::WorkingMemoryRejected: return "WorkingMemoryRejected";
        case Status::MultiHopFailed: return "MultiHopFailed";
        case Status::HaltRejected: return "HaltRejected";
        case Status::EvidenceRejected: return "EvidenceRejected";
        case Status::MissingComponent: return "MissingComponent";
        case Status::UnhealthyComponent: return "UnhealthyComponent";
        case Status::IntegrityFailed: return "IntegrityFailed";
    }
    return "Unknown";
}

std::string status_token(Status status) {
    switch (status) {
        case Status::Ok: return "OK";
        case Status::InvalidRequest: return "RED:invalid-request";
        case Status::PlanRejected: return "RED:plan-rejected";
        case Status::ExecutorRejected: return "RED:executor-rejected";
        case Status::KvPolicyRejected: return "RED:kv-policy-rejected";
        case Status::KvBudgetExceeded: return "RED:kv-budget-exceeded";
        case Status::KvErrorFloor: return "RED:kv-error-floor";
        case Status::WorkingMemoryRejected: return "RED:working-memory-rejected";
        case Status::MultiHopFailed: return "RED:multi-hop-failed";
        case Status::HaltRejected: return "NODATA:halt-rejected";
        case Status::EvidenceRejected: return "NODATA:evidence-rejected";
        case Status::MissingComponent: return "NODATA:missing-component";
        case Status::UnhealthyComponent: return "RED:unhealthy-component";
        case Status::IntegrityFailed: return "RED:integrity-failed";
    }
    return "RED:unknown-status";
}

const char * component_name(Component component) noexcept {
    switch (component) {
        case Component::HopCompiler: return "hop-compiler";
        case Component::MultiHop: return "multi-hop";
        case Component::KvCodec: return "kv-codec";
        case Component::WorkingMemory: return "working-memory";
        case Component::KnowledgeAdapter: return "knowledge-adapter";
        case Component::AdaptiveHalt: return "adaptive-halt";
    }
    return "unknown";
}

const char * control_mode_name(ControlMode mode) noexcept {
    switch (mode) {
        case ControlMode::Full: return "full";
        case ControlMode::SingleHop: return "single-hop";
        case ControlMode::NoCompression: return "no-compression";
        case ControlMode::StaticHalt: return "static-halt";
    }
    return "unknown";
}

SyntheticTask make_default_synthetic_task() {
    SyntheticTask task;
    task.name = "synthetic-chain-retry";
    task.start_entity = "aurora";
    task.facts = {
        {"aurora", "located-in", "borealis"},
        {"borealis", "capital-of", "cinder"},
        {"cinder", "member-of", "delta"},
    };
    task.question =
        "Where does aurora lead after located-in, capital-of and member-of?";
    task.expected_answer = task.facts.back().object;
    return task;
}

std::vector<double> entity_vector(uint32_t entity_index, uint32_t dim) {
    std::vector<double> v(dim, 0.0);
    if (dim == 0) {
        return v;
    }
    v[entity_index % dim] = 1.0;
    uint64_t state = 0x9E3779B97F4A7C15ULL ^
                     (static_cast<uint64_t>(entity_index) + 1ULL) * 0x100000001B3ULL;
    for (uint32_t i = 0; i < dim; ++i) {
        const double u = unit_from_bits(splitmix64(state));
        v[i] += 0.05 * (2.0 * u - 1.0);
    }
    return normalize(std::move(v));
}

std::vector<double> relation_vector(uint32_t relation_index, uint32_t dim) {
    std::vector<double> v(dim, 0.0);
    if (dim == 0) {
        return v;
    }
    uint64_t state = 0xD1B54A32D192ED03ULL ^
                     (static_cast<uint64_t>(relation_index) + 7ULL) * 0x9E3779B97F4A7C15ULL;
    for (uint32_t i = 0; i < dim; ++i) {
        const double u = unit_from_bits(splitmix64(state));
        v[i] = 2.0 * u - 1.0;
    }
    return normalize(std::move(v));
}

std::string sha256_hex(const std::string & text) {
    return multi_hop::sha256_hex(text);
}

std::string canonical_json_for(const RunnerReceipt & r) {
    std::string out;
    out.reserve(4096);
    out += "{";
    out += "\"synthetic\":" + std::string(jbool(r.synthetic));
    out += ",\"execution_class\":" + jstr(r.execution_class);
    out += ",\"status\":" + jstr(status_name(r.status));
    out += ",\"status_token\":" + jstr(status_token(r.status));
    out += ",\"reason\":" + jstr(r.reason);
    out += ",\"failed_stage\":" + jstr(r.failed_stage);
    out += ",\"control\":" + jstr(r.control_name);

    out += ",\"plan\":{\"status\":" + ji64(static_cast<int64_t>(r.plan_status));
    out += ",\"reason\":" + jstr(r.plan_reason);
    out += ",\"digest\":" + jstr(r.plan_digest);
    out += ",\"hops\":" + ju64(r.planned_hops) + "}";

    out += ",\"multi_hop\":{\"status\":" + ji64(static_cast<int64_t>(r.multi_hop_status));
    out += ",\"reason\":" + jstr(r.multi_hop_reason);
    out += ",\"hops\":" + ju64(r.hops_executed);
    out += ",\"halted_early\":" + std::string(jbool(r.halted_early));
    out += ",\"receipt_sha256\":" + jstr(r.multi_hop_receipt_sha256);
    out += ",\"final_latent\":" + jarr_num(r.final_latent);
    out += ",\"resolved_entities\":" + jarr_u32(r.resolved_entities);
    out += ",\"resolved_names\":" + jarr_str(r.resolved_names);
    out += ",\"resolution_correct\":" + std::string(jbool(r.resolution_correct));
    out += "}";

    out += ",\"quality\":{\"matched\":" + ju64(r.matched_claims);
    out += ",\"total\":" + ju64(r.total_claims);
    out += ",\"expected\":" + ju64(r.expected_claims);
    out += ",\"score\":" + jnum(r.quality_score) + "}";

    out += ",\"compute\":{\"units\":" + ju64(r.compute_units);
    out += ",\"hops\":" + ju64(r.compute_hops) + "}";

    out += ",\"compression\":{\"raw\":" + ju64(r.compression.raw_bytes);
    out += ",\"wire\":" + ju64(r.compression.wire_bytes);
    out += ",\"wm\":" + ju64(r.compression.wm_bytes);
    out += ",\"effective\":" + ju64(r.compression.effective_bytes);
    out += ",\"ratio\":" + jnum(r.compression.ratio);
    out += ",\"max_rel_error\":" + jnum(r.compression.max_rel_error);
    out += ",\"blocks\":" + ju64(r.compression.blocks);
    out += ",\"within_ratio\":" + std::string(jbool(r.compression.within_ratio));
    out += ",\"within_budget\":" + std::string(jbool(r.compression.within_budget));
    out += ",\"within_error_floor\":" + std::string(jbool(r.compression.within_error_floor));
    out += "}";

    out += ",\"kv_records\":[";
    for (size_t i = 0; i < r.kv_records.size(); ++i) {
        const HopKvRecord & k = r.kv_records[i];
        if (i != 0) {
            out.push_back(',');
        }
        out += "{\"hop\":" + ju64(k.hop);
        out += ",\"window\":" + ju64(k.window);
        out += ",\"layers\":" + ju64(k.layers);
        out += ",\"tokens\":" + ju64(k.tokens);
        out += ",\"dim\":" + ju64(k.dim);
        out += ",\"raw\":" + ju64(k.raw_bytes);
        out += ",\"wire\":" + ju64(k.wire_bytes);
        out += ",\"wm\":" + ju64(k.wm_bytes);
        out += ",\"rel_error\":" + jnum(k.rel_error);
        out += ",\"max_abs_error\":" + jnum(k.max_abs_error);
        out += ",\"lossless\":" + std::string(jbool(k.lossless));
        out += ",\"codec_ok\":" + std::string(jbool(k.codec_ok));
        out += ",\"codec_status\":" + jstr(k.codec_status) + "}";
    }
    out += "]";

    out += ",\"working_memory\":{\"used\":" + std::string(jbool(r.working_memory_used));
    out += ",\"bytes\":" + ju64(r.working_memory_bytes);
    out += ",\"max_rel_error\":" + jnum(r.working_memory_max_rel_error) + "}";

    out += ",\"halt\":{\"status\":" + ji64(static_cast<int64_t>(r.halt_status));
    out += ",\"kind\":" + ji64(static_cast<int64_t>(r.halt_kind));
    out += ",\"reason\":" + jstr(r.halt_reason);
    out += ",\"decision_sha256\":" + jstr(r.halt_decision_sha256);
    out += ",\"accepted\":" + std::string(jbool(r.halt_accepted)) + "}";

    out += ",\"knowledge\":{\"query_digest\":" + jstr(r.query_digest);
    out += ",\"routing_digest\":" + jstr(r.routing_digest);
    out += ",\"answer_digest\":" + jstr(r.answer_digest);
    out += ",\"grounded\":" + std::string(jbool(r.grounded));
    out += ",\"overall\":" + jstr(r.answer_overall);
    out += ",\"citations\":" + jarr_str(r.citations);
    out += ",\"nodata\":" + jarr_str(r.nodata);
    out += ",\"conflicts\":" + jarr_str(r.conflicts) + "}";

    out += ",\"answer_text\":" + jstr(r.answer_text);
    out += "}";
    return out;
}

bool verify_receipt(const RunnerReceipt & receipt) {
    if (receipt.receipt_sha256.empty() || receipt.canonical_json.empty()) {
        return false;
    }
    const std::string canonical = canonical_json_for(receipt);
    if (canonical != receipt.canonical_json) {
        return false;
    }
    return sha256_hex(canonical) == receipt.receipt_sha256;
}

RunnerReceipt run_compressed_multihop(const RunnerRequest & request) {
    RunnerReceipt rec;
    rec.synthetic = true;
    rec.execution_class = execution_class();
    rec.control = request.control;
    rec.control_name = control_mode_name(request.control);
    rec.status = Status::Ok;
    rec.reason = "OK";

    // ---- 0. Request validation -------------------------------------------
    if (request.task.facts.empty() || request.task.start_entity.empty() ||
        request.task.question.empty() || request.task.expected_answer.empty()) {
        return fail_receipt(rec, Status::InvalidRequest,
                            "RED:invalid-request:synthetic-task", "validate");
    }
    if (request.model.latent_dim == 0 || request.model.kv_dim == 0 ||
        request.model.kv_tokens == 0 ||
        request.model.kv_dim != request.model.latent_dim) {
        return fail_receipt(rec, Status::InvalidRequest,
                            "RED:invalid-request:model-geometry", "validate");
    }
    if (request.kv.enabled) {
        kvec::KvEcConfig ec;
        ec.block_size = request.kv.block_size;
        ec.bits = request.kv.bits;
        ec.gain = request.kv.gain;
        ec.decay = request.kv.decay;
        ec.dither = request.kv.dither;
        ec.auto_fallback = request.kv.auto_fallback;
        if (!kvec::kv_ec_config_valid(ec)) {
            return fail_receipt(rec, Status::KvPolicyRejected,
                                "RED:kv-policy-invalid:config", "validate");
        }
        if (!std::isfinite(request.kv.max_ratio) ||
            request.kv.max_ratio < 1.0 ||
            request.kv.max_ratio > kHardMaxKvRatio) {
            return fail_receipt(rec, Status::KvPolicyRejected,
                                "RED:kv-policy-invalid:max-ratio", "validate");
        }
        if (!std::isfinite(request.kv.max_relative_error) ||
            request.kv.max_relative_error < 0.0) {
            return fail_receipt(rec, Status::KvPolicyRejected,
                                "RED:kv-policy-invalid:error-floor", "validate");
        }
    }

    // Missing components (typed NODATA, fail closed).
    if (has_component(request.disabled_components, Component::HopCompiler)) {
        return fail_receipt(rec, Status::MissingComponent,
                            "NODATA:missing-component:hop-compiler", "validate");
    }
    if (has_component(request.disabled_components, Component::MultiHop)) {
        return fail_receipt(rec, Status::MissingComponent,
                            "NODATA:missing-component:multi-hop", "validate");
    }
    if (request.kv.enabled &&
        has_component(request.disabled_components, Component::KvCodec)) {
        return fail_receipt(rec, Status::MissingComponent,
                            "NODATA:missing-component:kv-codec", "validate");
    }
    if (request.working_memory.enabled &&
        has_component(request.disabled_components, Component::WorkingMemory)) {
        return fail_receipt(rec, Status::MissingComponent,
                            "NODATA:missing-component:working-memory", "validate");
    }
    if (has_component(request.disabled_components, Component::KnowledgeAdapter)) {
        return fail_receipt(rec, Status::MissingComponent,
                            "NODATA:missing-component:knowledge-adapter", "validate");
    }
    if (request.halt.enabled &&
        has_component(request.disabled_components, Component::AdaptiveHalt)) {
        return fail_receipt(rec, Status::MissingComponent,
                            "NODATA:missing-component:adaptive-halt", "validate");
    }

    // Unhealthy components (typed RED, fail closed before any work).
    for (Component c : request.unhealthy_components) {
        return fail_receipt(rec, Status::UnhealthyComponent,
                            std::string("RED:unhealthy-component:") + component_name(c),
                            "validate");
    }

    const SyntheticTask & task = request.task;
    const SyntheticModelConfig & model = request.model;
    const uint32_t latent_dim = model.latent_dim;

    // ---- 1. Hop compilation ----------------------------------------------
    hop_compiler::ModelDescriptor desc = request.descriptor;
    if (desc.n_layer == 0) {
        desc.n_layer = 8;
    }
    if (desc.n_embd == 0) {
        desc.n_embd = 64;
    }
    if (desc.context_budget == 0) {
        desc.context_budget = 4096;
    }
    desc.shared_kv_capable = true;
    desc.gated_kv_capable = true;
    if (desc.family_tag.empty()) {
        desc.family_tag = "synthetic-toy";
    }

    hop_compiler::CompileRequest creq = request.compile;
    const uint32_t task_hops = std::max(1u, task.expected_hops());
    if (request.control == ControlMode::SingleHop) {
        creq.target_hops = 1;
        creq.min_hops = 1;
        creq.max_hops = 1;
    } else {
        if (creq.min_hops == 0) {
            creq.min_hops = 1;
        }
        if (creq.max_hops == 0) {
            creq.max_hops = task_hops;
        }
        if (creq.max_hops < creq.min_hops) {
            creq.max_hops = creq.min_hops;
        }
        if (creq.max_hops > task_hops && creq.min_hops <= task_hops) {
            creq.max_hops = task_hops;
        }
        if (creq.target_hops == 0) {
            creq.target_hops = task_hops;
        }
        creq.target_hops = std::min(std::max(creq.target_hops, creq.min_hops),
                                    creq.max_hops);
    }
    if (creq.required_context_tokens == 0) {
        creq.required_context_tokens = std::min(desc.context_budget, 512u);
    }
    if (creq.kv_max_ratio < 1.0 || creq.kv_max_ratio > kHardMaxKvRatio) {
        creq.kv_max_ratio = kHardMaxKvRatio;
    }
    const uint64_t raw_per_hop =
        static_cast<uint64_t>(model.kv_tokens) * 2ULL * model.kv_dim * 4ULL;
    if (creq.base_kv_bytes == 0) {
        creq.base_kv_bytes = raw_per_hop * std::max(1u, creq.max_hops);
    }
    if (creq.gated_kv_bytes_per_hop == 0) {
        creq.gated_kv_bytes_per_hop = std::max(1ULL, creq.base_kv_bytes / 16ULL);
    }

    const hop_compiler::HopPlanReceipt plan = hop_compiler::compile_hop_plan(desc, creq);
    rec.plan_status = plan.status;
    rec.plan_reason = plan.reason;
    rec.plan_digest = plan.digest;
    rec.planned_hops = plan.hop_count;
    if (plan.status != hop_compiler::Status::Ok) {
        rec.reason = plan.reason;
        return fail_receipt(rec, Status::PlanRejected, plan.reason, "plan");
    }
    if (plan.hops.empty() || plan.hop_count == 0) {
        return fail_receipt(rec, Status::PlanRejected,
                            "RED:plan-empty", "plan");
    }

    multi_hop::HopSchedule schedule;
    schedule.hops.reserve(plan.hops.size());
    for (const hop_compiler::HopPlan & h : plan.hops) {
        std::vector<multi_hop::LayerWindow> windows;
        windows.reserve(h.windows.size());
        for (const hop_compiler::LayerWindow & w : h.windows) {
            multi_hop::LayerWindow mw;
            mw.first_layer = static_cast<int32_t>(w.first_layer);
            mw.last_layer_exclusive = static_cast<int32_t>(w.last_layer_exclusive);
            mw.shared_kv = w.shared_kv;
            mw.gated_kv = w.gated_kv;
            windows.push_back(mw);
        }
        schedule.hops.push_back(std::move(windows));
    }
    if (schedule.validate() != multi_hop::Status::Ok) {
        return fail_receipt(rec, Status::PlanRejected,
                            "RED:plan-schedule-invalid", "plan");
    }

    const uint32_t planned_hops = std::min<uint32_t>(
        plan.hop_count, static_cast<uint32_t>(schedule.hops.size()));

    // ---- 2. Executor state ------------------------------------------------
    ExecState exec;
    exec.request = &request;
    exec.task = &task;
    exec.names = task_entity_names(task);
    exec.entity_count = static_cast<uint32_t>(exec.names.size());
    exec.planned_hops = planned_hops;

    if (request.working_memory.enabled) {
        working_memory::Config wmcfg = request.working_memory.config;
        wmcfg.dim = latent_dim;
        if (wmcfg.sketch_rank == 0 || wmcfg.sketch_rank > wmcfg.dim) {
            wmcfg.sketch_rank = std::max(1u, wmcfg.dim / 2u);
        }
        const working_memory::StatusInfo init = exec.working_memory.init(wmcfg);
        if (!init.ok()) {
            return fail_receipt(rec, Status::WorkingMemoryRejected,
                                "RED:working-memory:" + init.typed(), "execute");
        }
        exec.wm_enabled = true;
    }

    const std::vector<std::string> start_names = exec.names;
    const uint32_t start_idx = entity_index(start_names, task.start_entity);
    multi_hop::LatentWorkspace input;
    input.data = entity_vector(start_idx, latent_dim);

    const double attention_scale =
        model.attention_scale > 0.0
            ? model.attention_scale
            : 16.0 / std::sqrt(static_cast<double>(std::max(1u, model.kv_dim)));

    multi_hop::HopExecutor executor =
        [&exec, &request, &task, latent_dim, attention_scale](
            const multi_hop::LatentWorkspace & in,
            const std::vector<multi_hop::LayerWindow> & windows,
            int32_t hop_index,
            multi_hop::LatentWorkspace & out,
            double * out_contraction) -> multi_hop::Status {
        if (exec.fail_status != Status::Ok) {
            return multi_hop::Status::ExecutorFailure;
        }
        if (in.data.size() != latent_dim || !in.all_finite()) {
            note_failure(exec, Status::ExecutorRejected,
                         "RED:executor:non-finite-workspace");
            return multi_hop::Status::NonFinite;
        }
        const uint32_t hop = static_cast<uint32_t>(std::max(0, hop_index));
        const uint32_t fact_idx = std::min<uint32_t>(
            hop, static_cast<uint32_t>(task.facts.size() - 1));
        const SyntheticFact & fact = task.facts[fact_idx];

        KvBlock block = build_kv_block(task, exec.names, request.model);
        const size_t n = block.data.size();
        std::vector<float> decoded(n, 0.0f);
        uint64_t wire_bytes = n * sizeof(float);
        double rel_error = 0.0;
        double max_abs_error = 0.0;
        bool lossless = true;
        bool codec_ok = true;
        std::string codec_status = "OK";
        uint32_t blocks = 0;

        if (request.kv.enabled) {
            kvec::KvEcConfig ec;
            ec.block_size = request.kv.block_size;
            ec.bits = request.kv.bits;
            ec.gain = request.kv.gain;
            ec.decay = request.kv.decay;
            ec.dither = request.kv.dither;
            ec.auto_fallback = request.kv.auto_fallback;

            std::vector<uint8_t> wire;
            kvec::KvEcStats stats;
            const kvec::KvEcStatus enc = kvec::kv_ec_encode(
                block.data.data(), n, ec, wire, &stats);
            if (enc != kvec::KvEcStatus::Ok) {
                codec_ok = false;
                codec_status = kv_codec_reason(enc);
                note_failure(exec, Status::ExecutorRejected,
                             "RED:executor:kv-encode:" + codec_status);
                return multi_hop::Status::ExecutorFailure;
            }
            kvec::KvEcStats decode_stats;
            const kvec::KvEcStatus dec = kvec::kv_ec_decode(
                wire.data(), wire.size(), decoded, &decode_stats);
            if (dec != kvec::KvEcStatus::Ok || decoded.size() != n) {
                codec_ok = false;
                codec_status = kv_codec_reason(dec);
                note_failure(exec, Status::ExecutorRejected,
                             "RED:executor:kv-decode:" + codec_status);
                return multi_hop::Status::ExecutorFailure;
            }
            wire_bytes = wire.size();
            rel_error = stats.rel_frobenius_error;
            max_abs_error = stats.max_abs_error;
            lossless = stats.raw;
            blocks = stats.blocks;
            if (!std::isfinite(rel_error) || rel_error > request.kv.max_relative_error) {
                note_failure(exec, Status::KvErrorFloor,
                             "RED:kv-error-floor:" + std::to_string(rel_error) +
                                 ">" + std::to_string(request.kv.max_relative_error));
                return multi_hop::Status::ExecutorFailure;
            }
        } else {
            decoded = block.data;
        }

        // Synthetic layer pass over each compiled window.
        std::vector<double> current = in.data;
        std::vector<double> probs;
        double layers = 0.0;
        for (const multi_hop::LayerWindow & w : windows) {
            const uint32_t first = static_cast<uint32_t>(std::max(0, w.first_layer));
            const uint32_t last = static_cast<uint32_t>(
                std::max(w.first_layer, w.last_layer_exclusive));
            layers += static_cast<double>(last > first ? last - first : 1u);
            const Readout readout = attend_readout(
                current, block, attention_scale, request.model.residual_mix, first);
            current = readout.next;
            probs = readout.probs;
        }
        if (windows.empty()) {
            const Readout readout = attend_readout(
                current, block, attention_scale, request.model.residual_mix, 0);
            current = readout.next;
            probs = readout.probs;
        }
        if (!all_finite(current)) {
            note_failure(exec, Status::ExecutorRejected,
                         "RED:executor:non-finite-readout");
            return multi_hop::Status::NonFinite;
        }

        // Working memory: bounded carry of the latent workspace across hops.
        uint64_t wm_delta = 0;
        if (exec.wm_enabled) {
            const uint64_t before_bytes = exec.working_memory.bytes_used();
            working_memory::StateInput si;
            si.latent.assign(current.begin(), current.end());
            si.key = "hop-" + std::to_string(hop);
            si.summary = fact.relation;
            si.provenance = "synthetic-hop";
            si.salience = 0.5;
            si.stream_tick = hop;
            working_memory::AdmitResult admitted;
            const working_memory::StatusInfo ast =
                exec.working_memory.admit(si, &admitted);
            if (!ast.ok()) {
                note_failure(exec, Status::WorkingMemoryRejected,
                             "RED:working-memory:admit:" + ast.typed());
                return multi_hop::Status::ExecutorFailure;
            }
            working_memory::Query q;
            q.latent.assign(current.begin(), current.end());
            q.top_k = 1;
            q.now_tick = hop;
            q.min_similarity = request.working_memory.min_similarity;
            const working_memory::QueryResult qr = exec.working_memory.query(q);
            if (!qr.status.ok()) {
                note_failure(exec, Status::WorkingMemoryRejected,
                             "RED:working-memory:query:" + qr.status.typed());
                return multi_hop::Status::ExecutorFailure;
            }
            if (!qr.hits.empty() &&
                qr.hits.front().similarity >= request.working_memory.min_similarity) {
                std::vector<double> retrieved(
                    qr.hits.front().reconstruction.begin(),
                    qr.hits.front().reconstruction.end());
                if (retrieved.size() == current.size()) {
                    std::vector<double> blended(current.size(), 0.0);
                    const double bw = clamp01(request.working_memory.blend);
                    for (size_t i = 0; i < current.size(); ++i) {
                        blended[i] = (1.0 - bw) * current[i] + bw * retrieved[i];
                    }
                    current = normalize(std::move(blended));
                    exec.wm_used = true;
                }
            }
            wm_delta = exec.working_memory.bytes_used() - before_bytes;
            exec.wm_bytes = exec.working_memory.bytes_used();
            exec.wm_max_rel_error = std::max(
                exec.wm_max_rel_error, qr.hits.empty()
                                           ? 0.0
                                           : qr.hits.front().relative_recon_error);
        }

        out.data = normalize(current);

        const double pre = in.l2_norm();
        const double post = out.l2_norm();
        if (out_contraction != nullptr) {
            *out_contraction = (pre > 0.0 && std::isfinite(pre) && std::isfinite(post))
                                   ? post / pre
                                   : 1.0;
        }

        HopKvRecord record;
        record.hop = hop;
        record.window = static_cast<uint32_t>(windows.size());
        record.layers = static_cast<uint32_t>(layers);
        record.tokens = block.tokens;
        record.dim = block.dim;
        record.raw_bytes = static_cast<uint64_t>(n) * sizeof(float);
        record.wire_bytes = wire_bytes;
        record.wm_bytes = wm_delta;
        record.rel_error = rel_error;
        record.max_abs_error = max_abs_error;
        record.lossless = lossless;
        record.codec_ok = codec_ok;
        record.codec_status = codec_status;
        exec.records.push_back(record);

        exec.compression.raw_bytes += record.raw_bytes;
        exec.compression.wire_bytes += record.wire_bytes;
        exec.compression.blocks += blocks;
        exec.compression.max_rel_error =
            std::max(exec.compression.max_rel_error, record.rel_error);

        exec.compute_units += record.layers;
        ++exec.compute_hops;
        exec.resolved_entities.push_back(
            decode_entity(out.data, exec.entity_count, latent_dim));
        exec.resolved_names.push_back(
            exec.resolved_entities.back() < exec.names.size()
                ? exec.names[exec.resolved_entities.back()]
                : std::string("unknown-entity"));
        exec.last_entropy = normalized_entropy(probs);
        exec.last_margin = top2_margin(probs);
        std::vector<double> delta(out.data.size(), 0.0);
        for (size_t i = 0; i < delta.size() && i < in.data.size(); ++i) {
            delta[i] = out.data[i] - in.data[i];
        }
        const double delta_norm = std::sqrt(std::max(0.0, dot(delta, delta)));
        exec.last_residual = delta_norm / std::max(1.0, post);
        return multi_hop::Status::Ok;
    };

    multi_hop::MultiHopConfig mcfg;
    mcfg.schedule = schedule;
    mcfg.guards = request.guards;
    mcfg.halt = request.multi_hop_halt;
    mcfg.halt.min_hops = static_cast<int32_t>(planned_hops);
    mcfg.halt.max_hops = static_cast<int32_t>(planned_hops);
    mcfg.kv_budget = request.kv_budget;
    if (mcfg.kv_budget.base_kv_bytes == 0) {
        mcfg.kv_budget.base_kv_bytes = raw_per_hop * std::max(1u, planned_hops);
        mcfg.kv_budget.shared_kv_bytes = 0;
        mcfg.kv_budget.gated_kv_bytes = 0;
    }
    mcfg.kv_max_ratio = kHardMaxKvRatio;

    multi_hop::SignalEvaluator signals =
        [&exec](const multi_hop::LatentWorkspace & before,
                const multi_hop::LatentWorkspace & after,
                int32_t hop_index) -> multi_hop::HaltSignals {
        multi_hop::HaltSignals s = multi_hop::default_signals(before, after, hop_index);
        s.entropy = exec.last_entropy;
        s.margin = exec.last_margin;
        if (hop_index >= 0 &&
            static_cast<size_t>(hop_index) < exec.records.size()) {
            s.verifier = clamp01(1.0 - exec.records[static_cast<size_t>(hop_index)].rel_error);
        }
        return s;
    };

    const multi_hop::MultiHopReceipt mh =
        multi_hop::run_multi_hop(input, mcfg, executor, signals);

    rec.multi_hop_status = mh.status;
    rec.multi_hop_reason = mh.halt_reason;
    rec.hops_executed = static_cast<uint32_t>(std::max(0, mh.hops_executed));
    rec.halted_early = mh.halted_early;
    rec.multi_hop_receipt_sha256 = mh.receipt_sha256;
    rec.final_latent = mh.final_state.data;
    rec.resolved_entities = exec.resolved_entities;
    rec.resolved_names = exec.resolved_names;
    rec.compute_units = exec.compute_units;
    rec.compute_hops = exec.compute_hops;
    rec.kv_records = exec.records;
    rec.working_memory_used = exec.wm_used;
    rec.working_memory_bytes = exec.wm_bytes;
    rec.working_memory_max_rel_error = exec.wm_max_rel_error;

    if (exec.fail_status != Status::Ok) {
        rec.multi_hop_status = multi_hop::Status::ExecutorFailure;
        return fail_receipt(rec, exec.fail_status, exec.fail_reason, "execute");
    }
    if (mh.status != multi_hop::Status::Ok) {
        Status mapped = Status::MultiHopFailed;
        if (mh.status == multi_hop::Status::BudgetRefused) {
            mapped = Status::KvBudgetExceeded;
        } else if (mh.status == multi_hop::Status::NonFinite) {
            mapped = Status::ExecutorRejected;
        }
        return fail_receipt(rec, mapped,
                            "RED:multi-hop:" + std::string(multi_hop::status_reason(mh.status)),
                            "execute");
    }
    if (rec.hops_executed == 0) {
        return fail_receipt(rec, Status::MultiHopFailed,
                            "RED:multi-hop:zero-hops", "execute");
    }

    // ---- 3. KV compression accounting ------------------------------------
    CompressionStats & comp = exec.compression;
    comp.wm_bytes = exec.wm_bytes;
    comp.effective_bytes = comp.wire_bytes + comp.wm_bytes;
    comp.ratio = comp.raw_bytes > 0
                     ? static_cast<double>(comp.effective_bytes) /
                           static_cast<double>(comp.raw_bytes)
                     : 1.0;
    comp.within_ratio = std::isfinite(comp.ratio) &&
                        comp.ratio <= request.kv.max_ratio + 1.0e-12;
    comp.within_budget = request.kv.byte_budget == 0 ||
                         comp.effective_bytes <= request.kv.byte_budget;
    comp.within_error_floor = comp.max_rel_error <= request.kv.max_relative_error;
    rec.compression = comp;
    if (!comp.within_ratio || !comp.within_budget) {
        return fail_receipt(rec, Status::KvBudgetExceeded,
                            "RED:kv-budget-exceeded:ratio=" + jnum(comp.ratio) +
                                ":max=" + jnum(request.kv.max_ratio) +
                                ":bytes=" + ju64(comp.effective_bytes),
                            "kv-accounting");
    }
    if (!comp.within_error_floor) {
        return fail_receipt(rec, Status::KvErrorFloor,
                            "RED:kv-error-floor:" + jnum(comp.max_rel_error),
                            "kv-accounting");
    }

    const uint32_t expected_entity = entity_index(exec.names, task.expected_answer);
    rec.resolution_correct =
        !exec.resolved_entities.empty() &&
        exec.resolved_entities.back() == expected_entity;
    rec.expected_claims = task.expected_hops();

    // ---- 4. Knowledge routing + grounded answer --------------------------
    knowledge::RouteRequest route;
    route.query_text = task.question;
    if (!rec.resolved_names.empty()) {
        route.query_text += " resolved " + rec.resolved_names.back();
    }
    route.config = request.router;
    const SyntheticTask task_copy = task;
    const bool tamper = request.tamper_evidence;
    knowledge::AdapterSpec adapter;
    adapter.kind = knowledge::AdapterKind::Local;
    adapter.name = "synthetic-chain-kg";
    adapter.fn = [task_copy, tamper](const knowledge::AdapterRequest & areq) {
        knowledge::AdapterResult res;
        const size_t limit = std::min<size_t>(
            task_copy.facts.size(),
            areq.max_results == 0 ? task_copy.facts.size() : areq.max_results);
        for (size_t i = 0; i < limit; ++i) {
            const SyntheticFact & f = task_copy.facts[i];
            knowledge::EvidenceCandidate c;
            c.id = "syn-fact-" + std::to_string(i);
            c.source_uri = "kg://synthetic/chain/hop" + std::to_string(i);
            c.title = f.relation;
            c.text = f.subject + " " + f.relation + " " + f.object;
            c.claim_key = "hop" + std::to_string(i);
            c.claim_value = f.object;
            c.source = knowledge::SourceKind::WorkspaceKG;
            c.rights = knowledge::Rights::Permissive;
            c.confidence = 0.9;
            c.verifiable_ground_truth = true;
            c.content_sha256 = knowledge::sha256_hex(c.text);
            if (tamper && i + 1 == task_copy.facts.size()) {
                c.content_sha256 = knowledge::sha256_hex(c.text + " (tampered)");
            }
            res.candidates.push_back(std::move(c));
        }
        return res;
    };
    route.adapters.push_back(std::move(adapter));

    const knowledge::RoutingResult routed = knowledge::route_knowledge(route);
    rec.query_digest = routed.query.digest;
    rec.routing_digest = routed.digest;
    rec.citations = routed.citations;
    rec.nodata = routed.nodata;
    rec.conflicts = routed.conflicts;

    knowledge::AnswerRequest answer_req;
    answer_req.question = task.question;
    for (size_t i = 0; i < exec.resolved_names.size(); ++i) {
        knowledge::ClaimRequest claim;
        claim.claim_key = "hop" + std::to_string(i);
        claim.value = exec.resolved_names[i];
        answer_req.claims.push_back(std::move(claim));
    }
    const knowledge::ComposedAnswer answer =
        knowledge::compose_grounded_answer(answer_req, routed, request.answer);
    rec.answer_digest = answer.digest;
    rec.grounded = answer.grounded;
    rec.answer_overall = knowledge::epistemic_class_name(answer.overall);
    rec.citations = answer.citations;
    for (const knowledge::ComposedClaim & c : answer.claims) {
        if (c.cls == knowledge::EpistemicClass::Fact) {
            ++rec.matched_claims;
        }
    }
    rec.total_claims = static_cast<uint32_t>(answer.claims.size());
    rec.quality_score = rec.expected_claims > 0
                            ? std::min(1.0, static_cast<double>(rec.matched_claims) /
                                                static_cast<double>(rec.expected_claims))
                            : 0.0;

    // ---- 5. Adaptive halt / verifier gate --------------------------------
    if (request.halt.enabled) {
        adaptive_halt::ControllerConfig hc;
        hc.mode = (request.halt.calibrated &&
                   request.control != ControlMode::StaticHalt)
                      ? adaptive_halt::Mode::Calibrated
                      : adaptive_halt::Mode::UncalibratedArgmax;
        hc.min_hops = 1;
        hc.max_hops = std::max(1u, planned_hops);
        hc.target_risk = std::min(0.5, std::max(0.01, request.halt.target_risk));
        hc.min_calibration_samples = 64;
        hc.max_calibration_samples = 256;
        hc.min_accepted_samples = 8;
        hc.min_calibration_coverage = 0.2;

        adaptive_halt::AdaptiveHaltController controller(hc);
        if (hc.mode == adaptive_halt::Mode::Calibrated) {
            // Synthetic calibration fixture: a deterministic confidence sweep
            // with higher-confidence signals labelled correct. Clearly synthetic.
            for (uint32_t i = 0; i < 128; ++i) {
                const double t = static_cast<double>(i) / 127.0;
                adaptive_halt::Signals s;
                s.entropy = 0.90 - 0.75 * t;
                s.margin = 0.10 + 0.85 * t;
                s.flatness = s.entropy;
                s.residual = 0.50 * (1.0 - t) + 0.001;
                s.verifier = t;
                s.verifier_present = true;
                controller.observe_calibration(s, t >= 0.5);
            }
        }

        adaptive_halt::Signals hs;
        hs.entropy = clamp01(exec.last_entropy);
        hs.margin = clamp01(exec.last_margin);
        hs.flatness = hs.entropy;
        hs.residual = std::max(0.0, exec.last_residual);
        hs.verifier = rec.grounded ? 1.0 : 0.0;
        hs.verifier_present = !routed.citations.empty();
        const uint32_t hop = std::max(1u, rec.hops_executed);
        const adaptive_halt::Decision decision = controller.decide(hs, hop);
        rec.halt_status = decision.status;
        rec.halt_kind = decision.kind;
        rec.halt_reason = decision.reason;
        rec.halt_decision_sha256 = decision.receipt_sha256;
        rec.halt_accepted = decision.kind == adaptive_halt::DecisionKind::Halt;
        if (!rec.halt_accepted && request.halt.require_halt) {
            return fail_receipt(rec, Status::HaltRejected,
                                "NODATA:halt:" + decision.reason, "halt");
        }
    } else {
        rec.halt_status = adaptive_halt::Status::Ok;
        rec.halt_kind = adaptive_halt::DecisionKind::Halt;
        rec.halt_reason = "OK:halt-disabled";
        rec.halt_accepted = true;
    }

    // ---- 6. Grounding verdict -------------------------------------------
    if (!answer.grounded) {
        std::string reason = "NODATA:not-grounded";
        if (!answer.nodata.empty()) {
            reason += ":" + answer.nodata.front();
        }
        rec.answer_text.clear();
        return fail_receipt(rec, Status::EvidenceRejected, reason, "knowledge");
    }
    rec.answer_text = answer.text;

    rec.reason = "OK";
    return finish(std::move(rec));
}

// ---------------------------------------------------------------------------
// Matched controls.
// ---------------------------------------------------------------------------

Comparison run_matched_controls(const RunnerRequest & request) {
    Comparison cmp;

    auto run_mode = [&request](ControlMode mode) {
        RunnerRequest r = request;
        r.control = mode;
        if (mode == ControlMode::SingleHop) {
            r.compile.target_hops = 1;
            r.compile.min_hops = 1;
            r.compile.max_hops = 1;
        } else if (mode == ControlMode::NoCompression) {
            r.kv.enabled = false;
            r.working_memory.enabled = false;
        } else if (mode == ControlMode::StaticHalt) {
            r.halt.calibrated = false;
        }
        return run_compressed_multihop(r);
    };

    cmp.full = run_mode(ControlMode::Full);
    cmp.single_hop = run_mode(ControlMode::SingleHop);
    cmp.no_compression = run_mode(ControlMode::NoCompression);
    cmp.static_halt = run_mode(ControlMode::StaticHalt);

    cmp.full_quality = cmp.full.quality_score;
    cmp.single_hop_quality = cmp.single_hop.quality_score;
    cmp.no_compression_quality = cmp.no_compression.quality_score;
    cmp.static_halt_quality = cmp.static_halt.quality_score;

    cmp.full_bytes = cmp.full.compression.effective_bytes;
    cmp.no_compression_bytes = cmp.no_compression.compression.effective_bytes;
    cmp.full_compute = cmp.full.compute_units;
    cmp.no_compression_compute = cmp.no_compression.compute_units;
    cmp.single_hop_compute = cmp.single_hop.compute_units;

    cmp.quality_retained = cmp.full_quality + 1.0e-12 >= cmp.single_hop_quality;
    cmp.byte_savings = cmp.full_bytes < cmp.no_compression_bytes;
    cmp.compute_bounded = cmp.full_compute <= cmp.no_compression_compute;
    cmp.quality_delta_vs_single_hop = cmp.full_quality - cmp.single_hop_quality;
    cmp.byte_savings_ratio =
        cmp.no_compression_bytes > 0
            ? 1.0 - static_cast<double>(cmp.full_bytes) /
                        static_cast<double>(cmp.no_compression_bytes)
            : 0.0;

    const RunnerReceipt full_again = run_mode(ControlMode::Full);
    const RunnerReceipt single_again = run_mode(ControlMode::SingleHop);
    const RunnerReceipt raw_again = run_mode(ControlMode::NoCompression);
    const RunnerReceipt static_again = run_mode(ControlMode::StaticHalt);
    cmp.deterministic_controls =
        full_again.receipt_sha256 == cmp.full.receipt_sha256 &&
        single_again.receipt_sha256 == cmp.single_hop.receipt_sha256 &&
        raw_again.receipt_sha256 == cmp.no_compression.receipt_sha256 &&
        static_again.receipt_sha256 == cmp.static_halt.receipt_sha256;

    cmp.digest = sha256_hex(cmp.full.receipt_sha256 + cmp.single_hop.receipt_sha256 +
                           cmp.no_compression.receipt_sha256 +
                           cmp.static_halt.receipt_sha256);
    return cmp;
}

} // namespace cmh
} // namespace cyber_llama
