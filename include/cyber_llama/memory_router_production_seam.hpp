#pragma once

// -----------------------------------------------------------------------------
// memory_router_production_seam.hpp - P2-MR4 opt-in production adapter seam
// for the memory_chain multi-hop router.
//
// Default OFF / fail-closed:
//   * CYBER_MEMORY_ROUTER_PRODUCTION=1 is the only enabling value. Unset,
//     0/off/false are disabled; any other value is an invalid opt-in and is
//     denied with a typed NODATA status. No router work is executed off-flag.
//   * Explicit SeamConfig::enabled=true is the in-process opt-in used by the
//     trusted benchmark adapter and tests (the server adapter only uses the
//     environment flag).
//
// When enabled, the seam:
//   * validates/normalizes the query schema and records (ids, finite scores,
//     text/query bounds, duplicate ids, budgets, hops);
//   * enforces deterministic resource limits (record count/bytes, router
//     path/beam/DP/expansion caps, estimated working-memory bound) and an
//     optional non-deterministic wall-clock deadline (disabled by default);
//   * calls the unchanged memory_chain::route() exactly once;
//   * maps router status to a typed disposition (Answered / Abstained /
//     Denied / Disabled). Denied paths never carry an answer or hints;
//   * attaches canonical provenance (input/config/limits/router receipt
//     SHA-256s) and a tamper-evident seam receipt over the delivered fields;
//   * optionally appends a bounded, hashes-only audit line to a configured
//     JSONL receipt log (off by default; write failure fails closed).
//
// Classical CPU only; no quantum/physical speedup, no live-model claim.
// This header pulls the existing router implementation into one TU via
// memory_chain_router_single_tu.hpp while build registration is still staged.
// -----------------------------------------------------------------------------

#include "cyber_llama/context_selector.hpp"
#include "cyber_llama/memory_chain_router_single_tu.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <limits>
#include <set>
#include <sstream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace cyber_llama {
namespace memory_router {

inline constexpr uint32_t kSeamVersion = 1u;
inline constexpr const char * kOptInEnv = "CYBER_MEMORY_ROUTER_PRODUCTION";
inline constexpr const char * kReceiptLogEnv = "CYBER_MEMORY_ROUTER_RECEIPT_LOG";

enum class FlagState : uint32_t { Disabled = 0, Enabled = 1, Invalid = 2 };
enum class Disposition : uint32_t {
    Disabled = 0,
    Answered = 1,
    Abstained = 2,
    Denied = 3,
};

inline const char * disposition_name(Disposition d) noexcept {
    switch (d) {
        case Disposition::Disabled: return "disabled";
        case Disposition::Answered: return "answered";
        case Disposition::Abstained: return "abstained";
        case Disposition::Denied: return "denied";
    }
    return "unknown";
}

inline const char * flag_state_name(FlagState s) noexcept {
    switch (s) {
        case FlagState::Disabled: return "disabled";
        case FlagState::Enabled: return "enabled";
        case FlagState::Invalid: return "invalid";
    }
    return "unknown";
}

struct FlagInfo {
    FlagState state = FlagState::Disabled;
    std::string raw;
    std::string reason = "NODATA:production-seam-disabled:flag-unset";
};

inline FlagInfo opt_in_flag_from_env() {
    FlagInfo out;
    const char * raw = std::getenv(kOptInEnv);
    if (raw == nullptr || *raw == '\0') {
        out.state = FlagState::Disabled;
        out.reason = "NODATA:production-seam-disabled:flag-unset";
        return out;
    }
    out.raw = raw;
    const std::string s(raw);
    if (s == "1") {
        out.state = FlagState::Enabled;
        out.reason = "OK:opt-in-enabled";
        return out;
    }
    if (s == "0" || s == "off" || s == "OFF" || s == "false" || s == "FALSE") {
        out.state = FlagState::Disabled;
        out.reason = "NODATA:production-seam-disabled:flag-off";
        return out;
    }
    out.state = FlagState::Invalid;
    out.reason = "NODATA:production-seam-disabled:flag-invalid";
    return out;
}

inline bool opt_in_flag_enabled() {
    return opt_in_flag_from_env().state == FlagState::Enabled;
}

struct SeamLimits {
    uint32_t max_records = 4096u;
    uint64_t max_total_text_bytes = 8ull * 1024ull * 1024ull;
    uint32_t max_record_text_bytes = 256u * 1024u;
    uint32_t max_id_chars = 256u;
    uint32_t max_question_chars = 4096u;
    uint32_t max_request_json_bytes = 16u * 1024u * 1024u;
    uint32_t max_hops = 8u;
    uint64_t max_token_budget = 8192ull;
    uint32_t max_item_budget = 128u;
    uint32_t max_paths = 1024u;
    uint32_t max_gate_paths = 4096u;
    uint32_t max_dp_states = 200000u;
    uint32_t max_beam_width = 32u;
    uint32_t max_expansion_candidates = 16u;
    uint32_t max_expansion_terms = 32u;
    uint32_t max_random_attempts = 256u;
    uint64_t max_estimated_memory_bytes = 64ull * 1024ull * 1024ull;
    uint64_t max_elapsed_us = 0ull; // 0 = deadline disabled (deterministic)
    uint64_t max_persist_bytes = 4ull * 1024ull * 1024ull;
    uint32_t max_persist_line_bytes = 64u * 1024u;
};

struct SeamConfig {
    bool enabled = false;
    FlagState flag_state = FlagState::Disabled;
    std::string flag_raw;
    std::string flag_reason = "NODATA:production-seam-disabled:flag-unset";
    std::string preset_name = "mr3-primary";
    SeamLimits limits;
    memory_chain::Config router;
    std::string receipt_log_path;
    bool persist_receipts = false;
};

struct SeamRequest {
    std::vector<memory_chain::Record> records;
    memory_chain::Query query;
};

struct SeamResult {
    bool ok = false;
    bool verified = false;
    bool denied = false;
    Disposition disposition = Disposition::Disabled;
    std::string status = "NODATA:production-seam-disabled";
    std::string answer;
    std::vector<std::string> selected_ids;
    std::vector<std::string> hints;
    uint64_t tokens = 0;
    uint64_t bytes = 0;
    uint64_t evals = 0;
    uint64_t estimated_memory_bytes = 0;
    uint64_t elapsed_us = 0;
    double elapsed_ms = 0.0;
    bool receipt_persisted = false;
    std::string provenance_json;
    std::string provenance_sha256;
    std::string receipt_sha256;
    memory_chain::RouteResult router;
};

inline memory_chain::Config production_default_router_config(uint32_t hops,
                                                              double penalty = 2.0) {
    memory_chain::Config c;
    c.max_hops = hops;
    c.beam_per_hop = 3;
    c.expansion_candidates = 2;
    c.expansion_max_terms = 6;
    c.expansion_weight = 1.0;
    c.hop_decay = 0.7;
    c.use_hop_expansion = true;
    c.verify_chain = true;
    c.use_structural_selection = true;
    c.use_chain_connectivity = true;
    c.frontier_focus = true;
    c.stale_policy = memory_chain::StalePolicy::ExcludeSuperseded;
    c.selector.relevance_weight = 1.0;
    c.selector.coverage_weight = 2.0;
    c.selector.importance_weight = 0.05;
    c.selector.freshness_weight = 0.0;
    c.selector.redundancy_penalty = 0.5;
    c.selector.near_dup_threshold = 0.95;
    c.graph_candidates = memory_chain::GraphCandidateMode::BfsRelation;
    c.graph_gate = memory_chain::GraphGateMode::EndpointSetDp;
    c.second_verifier = true;
    c.graph_filter_relation = true;
    c.graph_infer_relation = true;
    c.graph_seed_resolution = true;
    c.graph_local_context = false;
    c.graph_abstain_with_hint = true;
    c.graph_beam_width = 8;
    c.graph_max_paths = 128;
    c.graph_gate_max_paths = 128;
    c.graph_min_margin = 2.0;
    c.graph_display_path_bonus = 0.25;
    c.graph_conflict_gate = true;
    c.graph_clean_path = true;
    c.graph_conflict_penalty = penalty;
    c.graph_budget_prune = true;
    c.graph_honor_as_of = true;
    c.graph_parse_as_of = false;
    c.graph_random_attempts = 32;
    c.graph_dp_max_states = 200000;
    return c;
}

inline SeamConfig config_from_env() {
    SeamConfig cfg;
    const FlagInfo f = opt_in_flag_from_env();
    cfg.flag_state = f.state;
    cfg.flag_raw = f.raw;
    cfg.flag_reason = f.reason;
    cfg.enabled = (f.state == FlagState::Enabled);
    cfg.limits = SeamLimits{};
    cfg.preset_name = "mr3-primary";
    cfg.router = production_default_router_config(2);
    const char * log = std::getenv(kReceiptLogEnv);
    if (log != nullptr && *log != '\0') {
        cfg.persist_receipts = true;
        cfg.receipt_log_path = log;
    }
    return cfg;
}

namespace detail {

inline std::string json_quote(std::string_view s) {
    std::string o = "\"";
    for (char c : s) {
        switch (c) {
            case '"': o += "\\\""; break;
            case '\\': o += "\\\\"; break;
            case '\n': o += "\\n"; break;
            case '\r': o += "\\r"; break;
            case '\t': o += "\\t"; break;
            default:
                if (static_cast<unsigned char>(c) < 0x20u) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x",
                                  static_cast<unsigned>(static_cast<unsigned char>(c)));
                    o += buf;
                } else {
                    o.push_back(c);
                }
        }
    }
    o.push_back('"');
    return o;
}

inline std::string num(double v) {
    if (!std::isfinite(v)) return "null";
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.17g", v);
    return std::string(buf);
}

inline std::string num6(double v) {
    if (!std::isfinite(v)) return "null";
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.6f", v);
    return std::string(buf);
}

inline void append_str(std::string & s, std::string_view v) {
    s += std::to_string(v.size());
    s.push_back(':');
    s.append(v.data(), v.size());
    s.push_back(';');
}

inline void append_vec(std::string & s, const std::vector<std::string> & v) {
    s += std::to_string(v.size());
    s.push_back('{');
    for (const std::string & item : v) append_str(s, item);
    s.push_back('}');
    s.push_back(';');
}

inline std::string join_ids(const std::vector<std::string> & ids) {
    std::string out;
    for (size_t i = 0; i < ids.size(); ++i) {
        if (i) out.push_back(',');
        out += ids[i];
    }
    return out;
}

inline bool limits_valid(const SeamLimits & l, std::string & why) {
    if (l.max_records == 0u) { why = "max_records"; return false; }
    if (l.max_total_text_bytes == 0ull) { why = "max_total_text_bytes"; return false; }
    if (l.max_record_text_bytes == 0u) { why = "max_record_text_bytes"; return false; }
    if (l.max_id_chars == 0u) { why = "max_id_chars"; return false; }
    if (l.max_question_chars == 0u) { why = "max_question_chars"; return false; }
    if (l.max_hops == 0u) { why = "max_hops"; return false; }
    if (l.max_token_budget == 0ull) { why = "max_token_budget"; return false; }
    if (l.max_item_budget == 0u) { why = "max_item_budget"; return false; }
    if (l.max_paths == 0u || l.max_gate_paths == 0u || l.max_dp_states == 0u) {
        why = "max_graph_states";
        return false;
    }
    if (l.max_beam_width == 0u || l.max_expansion_candidates == 0u ||
        l.max_expansion_terms == 0u || l.max_random_attempts == 0u) {
        why = "max_graph_terms";
        return false;
    }
    if (l.max_estimated_memory_bytes == 0ull) { why = "max_estimated_memory_bytes"; return false; }
    if (l.max_request_json_bytes == 0u) { why = "max_request_json_bytes"; return false; }
    if (l.max_persist_bytes == 0ull || l.max_persist_line_bytes == 0u) {
        why = "max_persist_bytes";
        return false;
    }
    return true;
}

inline std::string limits_digest(const SeamLimits & l) {
    std::string s = "cyber.memory_router.limits.v1;";
    append_str(s, std::to_string(l.max_records));
    append_str(s, std::to_string(l.max_total_text_bytes));
    append_str(s, std::to_string(l.max_record_text_bytes));
    append_str(s, std::to_string(l.max_id_chars));
    append_str(s, std::to_string(l.max_question_chars));
    append_str(s, std::to_string(l.max_request_json_bytes));
    append_str(s, std::to_string(l.max_hops));
    append_str(s, std::to_string(l.max_token_budget));
    append_str(s, std::to_string(l.max_item_budget));
    append_str(s, std::to_string(l.max_paths));
    append_str(s, std::to_string(l.max_gate_paths));
    append_str(s, std::to_string(l.max_dp_states));
    append_str(s, std::to_string(l.max_beam_width));
    append_str(s, std::to_string(l.max_expansion_candidates));
    append_str(s, std::to_string(l.max_expansion_terms));
    append_str(s, std::to_string(l.max_random_attempts));
    append_str(s, std::to_string(l.max_estimated_memory_bytes));
    append_str(s, std::to_string(l.max_elapsed_us));
    append_str(s, std::to_string(l.max_persist_bytes));
    append_str(s, std::to_string(l.max_persist_line_bytes));
    return context_selector::sha256_hex(s);
}

inline void append_sparse(std::string & s, const memory_chain::SparseVector & v) {
    s += std::to_string(v.size());
    s.push_back('[');
    for (const auto & term : v) {
        s += std::to_string(term.dim);
        s.push_back(',');
        s += num(term.weight);
        s.push_back(';');
    }
    s.push_back(']');
    s.push_back(';');
}

inline std::string router_config_digest(const memory_chain::Config & c) {
    std::string s = "cyber.memory_router.router_config.v1;";
    append_str(s, std::to_string(c.max_hops));
    append_str(s, std::to_string(c.beam_per_hop));
    append_str(s, std::to_string(c.expansion_candidates));
    append_str(s, std::to_string(c.expansion_max_terms));
    append_str(s, num(c.expansion_weight));
    append_str(s, num(c.hop_decay));
    append_str(s, c.use_hop_expansion ? "1" : "0");
    append_str(s, c.verify_chain ? "1" : "0");
    append_str(s, c.use_structural_selection ? "1" : "0");
    append_str(s, c.use_chain_connectivity ? "1" : "0");
    append_str(s, c.frontier_focus ? "1" : "0");
    append_str(s, std::to_string(static_cast<uint32_t>(c.stale_policy)));
    append_str(s, std::to_string(c.selector.token_budget));
    append_str(s, std::to_string(c.selector.item_budget));
    append_str(s, std::to_string(c.selector.bytes_per_token));
    append_str(s, num(c.selector.relevance_weight));
    append_str(s, num(c.selector.coverage_weight));
    append_str(s, num(c.selector.importance_weight));
    append_str(s, num(c.selector.freshness_weight));
    append_str(s, num(c.selector.redundancy_penalty));
    append_str(s, num(c.selector.source_penalty));
    append_str(s, num(c.selector.date_penalty));
    append_str(s, num(c.selector.conflict_penalty));
    append_str(s, num(c.selector.near_dup_threshold));
    append_str(s, std::to_string(c.selector.max_per_source));
    append_str(s, std::to_string(c.selector.date_bucket_seconds));
    append_str(s, c.selector.lazy_greedy ? "1" : "0");
    append_str(s, c.selector.gain_per_token ? "1" : "0");
    append_str(s, c.selector.hard_dedup ? "1" : "0");
    append_str(s, c.selector.drop_conflicting ? "1" : "0");
    append_str(s, c.selector.require_conflict_free ? "1" : "0");
    append_str(s, c.selector.require_embedding ? "1" : "0");
    append_str(s, std::to_string(c.selector.max_candidates));
    append_str(s, std::to_string(c.selector.max_sparse_terms));
    append_str(s, std::to_string(c.selector.max_dim));
    append_str(s, std::to_string(c.selector.random_seed));
    append_str(s, std::to_string(static_cast<uint32_t>(c.graph_candidates)));
    append_str(s, std::to_string(static_cast<uint32_t>(c.graph_gate)));
    append_str(s, c.graph_filter_relation ? "1" : "0");
    append_str(s, c.graph_infer_relation ? "1" : "0");
    append_str(s, c.graph_seed_resolution ? "1" : "0");
    append_str(s, c.graph_local_context ? "1" : "0");
    append_str(s, c.second_verifier ? "1" : "0");
    append_str(s, c.graph_abstain_with_hint ? "1" : "0");
    append_str(s, std::to_string(c.graph_beam_width));
    append_str(s, std::to_string(c.graph_max_paths));
    append_str(s, std::to_string(c.graph_gate_max_paths));
    append_str(s, num(c.graph_min_margin));
    append_str(s, num(c.graph_display_path_bonus));
    append_str(s, c.graph_conflict_gate ? "1" : "0");
    append_str(s, c.graph_clean_path ? "1" : "0");
    append_str(s, num(c.graph_conflict_penalty));
    append_str(s, c.graph_budget_prune ? "1" : "0");
    append_str(s, c.graph_honor_as_of ? "1" : "0");
    append_str(s, c.graph_parse_as_of ? "1" : "0");
    append_str(s, std::to_string(c.graph_random_attempts));
    append_str(s, std::to_string(c.graph_dp_max_states));
    return context_selector::sha256_hex(s);
}

inline std::string records_digest(const std::vector<memory_chain::Record> & recs) {
    std::string s = "cyber.memory_router.records.v1;";
    s += std::to_string(recs.size());
    s.push_back(';');
    for (const auto & r : recs) {
        append_str(s, r.id);
        append_str(s, r.text);
        append_str(s, std::to_string(r.tokens));
        append_sparse(s, r.embedding);
        append_str(s, std::to_string(r.timestamp));
        append_str(s, num(r.importance));
        append_str(s, r.quarantine ? "1" : "0");
    }
    return context_selector::sha256_hex(s);
}

inline std::string query_digest(const memory_chain::Query & q) {
    std::string s = "cyber.memory_router.query.v1;";
    append_str(s, q.id);
    append_str(s, q.seed_entity);
    append_str(s, q.question);
    append_sparse(s, q.embedding);
    append_str(s, std::to_string(q.hops));
    append_str(s, std::to_string(q.token_budget));
    append_str(s, std::to_string(q.item_budget));
    append_str(s, std::to_string(q.as_of));
    return context_selector::sha256_hex(s);
}

inline void deny_result(SeamResult & res, Disposition d, const std::string & status) {
    res.ok = false;
    res.verified = false;
    res.denied = (d == Disposition::Denied);
    res.disposition = d;
    res.status = status;
    res.answer.clear();
    res.selected_ids.clear();
    res.hints.clear();
    res.tokens = 0;
    res.bytes = 0;
    res.evals = 0;
}

inline std::string receipt_preimage(const SeamResult & r) {
    std::string s = "cyber.memory_router.seam_receipt.v1;";
    append_str(s, r.status);
    append_str(s, r.answer);
    append_str(s, r.verified ? "1" : "0");
    append_str(s, disposition_name(r.disposition));
    append_vec(s, r.selected_ids);
    append_vec(s, r.hints);
    append_str(s, std::to_string(r.tokens));
    append_str(s, std::to_string(r.bytes));
    append_str(s, std::to_string(r.evals));
    append_str(s, r.router.receipt_sha256);
    append_str(s, r.provenance_sha256);
    return s;
}

inline std::string compute_receipt(const SeamResult & r) {
    return context_selector::sha256_hex(receipt_preimage(r));
}

inline std::string provenance_json(const SeamConfig & cfg,
                                   const SeamResult & r,
                                   uint32_t n_records,
                                   uint64_t record_bytes,
                                   const std::string & records_sha,
                                   const std::string & query_sha,
                                   const std::string & router_cfg_sha,
                                   const std::string & limits_sha) {
    std::ostringstream o;
    o << "{\"schema\":\"cyber.memory_router.provenance.v1\""
      << ",\"seam_version\":" << kSeamVersion
      << ",\"opt_in\":" << (cfg.enabled ? "true" : "false")
      << ",\"flag_state\":\"" << flag_state_name(cfg.flag_state) << "\""
      << ",\"flag_raw\":" << json_quote(cfg.flag_raw)
      << ",\"preset\":" << json_quote(cfg.preset_name)
      << ",\"records\":" << n_records
      << ",\"record_bytes\":" << record_bytes
      << ",\"records_sha256\":\"" << records_sha << "\""
      << ",\"query_sha256\":\"" << query_sha << "\""
      << ",\"router_config_sha256\":\"" << router_cfg_sha << "\""
      << ",\"limits_sha256\":\"" << limits_sha << "\""
      << ",\"router_status\":" << json_quote(r.router.status)
      << ",\"router_receipt_sha256\":\"" << r.router.receipt_sha256 << "\""
      << ",\"estimated_memory_bytes\":" << r.estimated_memory_bytes
      << "}";
    return o.str();
}

inline bool persist_line(const SeamConfig & cfg, const std::string & line,
                         std::string & err) {
    if (!cfg.persist_receipts || cfg.receipt_log_path.empty()) return true;
    if (line.size() + 1u > cfg.limits.max_persist_line_bytes) {
        err = "NODATA:seam-persist-limit:line";
        return false;
    }
    std::error_code ec;
    uint64_t current = 0;
    if (std::filesystem::exists(cfg.receipt_log_path, ec)) {
        if (ec) {
            err = "NODATA:seam-persist-failed:stat";
            return false;
        }
        current = static_cast<uint64_t>(std::filesystem::file_size(cfg.receipt_log_path, ec));
        if (ec) {
            err = "NODATA:seam-persist-failed:size";
            return false;
        }
    }
    if (current >= cfg.limits.max_persist_bytes ||
        current + static_cast<uint64_t>(line.size()) + 1ull > cfg.limits.max_persist_bytes) {
        err = "NODATA:seam-persist-limit:bytes";
        return false;
    }
    std::ofstream out(cfg.receipt_log_path, std::ios::binary | std::ios::app);
    if (!out) {
        err = "NODATA:seam-persist-failed:open";
        return false;
    }
    out << line << "\n";
    out.flush();
    if (!out.good()) {
        err = "NODATA:seam-persist-failed:write";
        return false;
    }
    return true;
}

inline std::string result_json(const SeamResult & r) {
    std::ostringstream o;
    o << "{\"schema\":\"cyber.memory_router.production_result.v1\""
      << ",\"seam_version\":" << kSeamVersion
      << ",\"ok\":" << (r.ok ? "true" : "false")
      << ",\"verified\":" << (r.verified ? "true" : "false")
      << ",\"denied\":" << (r.denied ? "true" : "false")
      << ",\"disposition\":\"" << disposition_name(r.disposition) << "\""
      << ",\"status\":" << json_quote(r.status)
      << ",\"answer\":" << json_quote(r.answer)
      << ",\"selected_ids\":[";
    for (size_t i = 0; i < r.selected_ids.size(); ++i) {
        if (i) o << ',';
        o << json_quote(r.selected_ids[i]);
    }
    o << "],\"hints\":[";
    for (size_t i = 0; i < r.hints.size(); ++i) {
        if (i) o << ',';
        o << json_quote(r.hints[i]);
    }
    o << "],\"hints_count\":" << r.hints.size()
      << ",\"tokens\":" << r.tokens
      << ",\"bytes\":" << r.bytes
      << ",\"evals\":" << r.evals
      << ",\"estimated_memory_bytes\":" << r.estimated_memory_bytes
      << ",\"elapsed_us\":" << r.elapsed_us
      << ",\"elapsed_ms\":" << num6(r.elapsed_ms)
      << ",\"receipt_persisted\":" << (r.receipt_persisted ? "true" : "false")
      << ",\"provenance\":" << (r.provenance_json.empty() ? std::string("null") : r.provenance_json)
      << ",\"provenance_sha256\":" << json_quote(r.provenance_sha256)
      << ",\"receipt_sha256\":" << json_quote(r.receipt_sha256)
      << ",\"router\":{\"status\":" << json_quote(r.router.status)
      << ",\"verified\":" << (r.router.verified ? "true" : "false")
      << ",\"receipt_sha256\":" << json_quote(r.router.receipt_sha256)
      << ",\"resolved_seed\":" << json_quote(r.router.resolved_seed)
      << ",\"relation_sequence\":" << json_quote(r.router.relation_sequence)
      << ",\"gate_reason\":" << json_quote(r.router.gate_reason)
      << ",\"graph_used\":" << (r.router.graph_used ? "true" : "false")
      << ",\"second_verifier_ok\":" << (r.router.second_verifier_ok ? "true" : "false")
      << ",\"frontier_complete\":" << (r.router.frontier_complete ? "true" : "false")
      << ",\"endpoints\":" << r.router.endpoints
      << ",\"endpoint_margin\":" << num6(r.router.endpoint_margin)
      << ",\"confidence\":" << num6(r.router.confidence)
      << ",\"hops_used\":" << r.router.hops_used
      << ",\"expansions\":" << r.router.expansions
      << ",\"endpoint_dp_used\":" << (r.router.endpoint_dp_used ? "true" : "false")
      << ",\"endpoint_dp_exact\":" << (r.router.endpoint_dp_exact ? "true" : "false")
      << ",\"path_claim_conflict\":" << (r.router.path_claim_conflict ? "true" : "false")
      << "}}";
    return o.str();
}

inline std::string schema_json() {
    return "{"
        "\"schema\":\"cyber.memory_router.query_schema.v1\","
        "\"opt_in_env\":\"CYBER_MEMORY_ROUTER_PRODUCTION\","
        "\"opt_in_value\":\"1\","
        "\"receipt_log_env\":\"CYBER_MEMORY_ROUTER_RECEIPT_LOG\","
        "\"request\":{"
          "\"records\":[{\"id\":\"string\",\"text\":\"string\","
          "\"timestamp\":\"uint64_optional\",\"importance\":\"finite_double_optional\","
          "\"quarantine\":\"bool_optional\"}],"
          "\"query\":{\"id\":\"string\",\"seed_entity\":\"string\","
          "\"question\":\"string\",\"hops\":\"uint32\",\"token_budget\":\"uint64\","
          "\"item_budget\":\"uint32\",\"as_of\":\"uint64_optional\"}"
        "},"
        "\"result\":{\"status\":\"OK|NODATA:*\",\"disposition\":\"answered|abstained|denied|disabled\","
        "\"answer\":\"string\",\"hints\":[\"string\"],\"provenance_sha256\":\"64hex\","
        "\"receipt_sha256\":\"64hex\"},"
        "\"preset\":\"mr3-primary\""
        "}";
}

inline bool normalize_and_validate(const SeamRequest & in, const SeamLimits & lim,
                                   SeamRequest & out, std::string & status,
                                   uint64_t & record_bytes, uint64_t & est_mem) {
    record_bytes = 0;
    est_mem = 0;
    if (in.records.empty()) {
        status = "NODATA:seam-schema:empty-records";
        return false;
    }
    if (in.records.size() > lim.max_records) {
        status = "NODATA:seam-limit:records";
        return false;
    }
    const memory_chain::Query & qin = in.query;
    if (qin.id.empty() || qin.id.size() > lim.max_id_chars) {
        status = "NODATA:seam-schema:query-id";
        return false;
    }
    if (qin.seed_entity.empty() || qin.seed_entity.size() > lim.max_id_chars) {
        status = "NODATA:seam-schema:seed-entity";
        return false;
    }
    if (qin.question.empty() || qin.question.size() > lim.max_question_chars) {
        status = (qin.question.size() > lim.max_question_chars)
                     ? "NODATA:seam-limit:question-bytes"
                     : "NODATA:seam-schema:question";
        return false;
    }
    if (qin.hops == 0u) {
        status = "NODATA:seam-schema:hops";
        return false;
    }
    if (qin.hops > lim.max_hops) {
        status = "NODATA:seam-limit:hops";
        return false;
    }
    if (qin.token_budget == 0ull) {
        status = "NODATA:seam-schema:token-budget";
        return false;
    }
    if (qin.token_budget > lim.max_token_budget) {
        status = "NODATA:seam-limit:token-budget";
        return false;
    }
    if (qin.item_budget == 0u) {
        status = "NODATA:seam-schema:item-budget";
        return false;
    }
    if (qin.item_budget > lim.max_item_budget) {
        status = "NODATA:seam-limit:item-budget";
        return false;
    }
    out = in;
    std::set<std::string> ids;
    for (auto & r : out.records) {
        if (r.id.empty() || r.id.size() > lim.max_id_chars) {
            status = "NODATA:seam-schema:record-id";
            return false;
        }
        if (!ids.insert(r.id).second) {
            status = "NODATA:seam-schema:duplicate-record-id";
            return false;
        }
        if (r.text.size() > lim.max_record_text_bytes) {
            status = "NODATA:seam-limit:record-bytes";
            return false;
        }
        record_bytes += static_cast<uint64_t>(r.text.size());
        if (record_bytes > lim.max_total_text_bytes) {
            status = "NODATA:seam-limit:total-bytes";
            return false;
        }
        if (!std::isfinite(r.importance)) {
            status = "NODATA:seam-schema:importance-nonfinite";
            return false;
        }
        if (r.tokens == 0ull) {
            r.tokens = context_selector::estimate_tokens(r.text, 4);
        }
        if (r.embedding.empty()) {
            r.embedding = memory_chain::features_from_tokens(memory_chain::tokenize(r.text));
        }
    }
    if (out.query.embedding.empty()) {
        std::vector<std::pair<std::string, double>> weighted;
        const std::vector<std::string> toks = memory_chain::tokenize(out.query.question);
        weighted.reserve(toks.size() + 1u);
        for (const std::string & t : toks) weighted.push_back({t, 1.0});
        weighted.push_back({out.query.seed_entity, 2.0});
        out.query.embedding = memory_chain::features_from_weighted(weighted);
    }
    if (out.query.embedding.empty()) {
        status = "NODATA:seam-schema:empty-query-embedding";
        return false;
    }
    return true;
}

inline bool validate_router_config(const memory_chain::Config & c, const SeamLimits & lim,
                                   std::string & status) {
    if (c.max_hops > lim.max_hops) {
        status = "NODATA:seam-limit:router-max-hops";
        return false;
    }
    if (c.beam_per_hop > lim.max_beam_width || c.graph_beam_width > lim.max_beam_width) {
        status = "NODATA:seam-limit:router-beam";
        return false;
    }
    if (c.expansion_candidates > lim.max_expansion_candidates ||
        c.expansion_max_terms > lim.max_expansion_terms) {
        status = "NODATA:seam-limit:router-expansion";
        return false;
    }
    if (c.graph_max_paths > lim.max_paths) {
        status = "NODATA:seam-limit:router-paths";
        return false;
    }
    if (c.graph_gate_max_paths > lim.max_gate_paths) {
        status = "NODATA:seam-limit:router-gate-paths";
        return false;
    }
    if (c.graph_dp_max_states > lim.max_dp_states) {
        status = "NODATA:seam-limit:router-dp-states";
        return false;
    }
    if (c.graph_random_attempts > lim.max_random_attempts) {
        status = "NODATA:seam-limit:router-random-attempts";
        return false;
    }
    if (!std::isfinite(c.expansion_weight) || !std::isfinite(c.hop_decay) ||
        !std::isfinite(c.selector.relevance_weight) ||
        !std::isfinite(c.selector.coverage_weight) ||
        !std::isfinite(c.selector.importance_weight) ||
        !std::isfinite(c.selector.freshness_weight) ||
        !std::isfinite(c.selector.redundancy_penalty) ||
        !std::isfinite(c.selector.near_dup_threshold) ||
        !std::isfinite(c.graph_min_margin) ||
        !std::isfinite(c.graph_display_path_bonus) ||
        !std::isfinite(c.graph_conflict_penalty)) {
        status = "NODATA:seam-schema:router-config-nonfinite";
        return false;
    }
    return true;
}

inline void finalize_provenance_and_receipt(const SeamConfig & cfg, SeamResult & res,
                                            uint32_t n_records, uint64_t record_bytes,
                                            const std::string & records_sha,
                                            const std::string & query_sha,
                                            const std::string & router_cfg_sha,
                                            const std::string & limits_sha) {
    res.provenance_json = provenance_json(cfg, res, n_records, record_bytes,
                                          records_sha, query_sha, router_cfg_sha,
                                          limits_sha);
    res.provenance_sha256 = context_selector::sha256_hex(res.provenance_json);
    res.receipt_sha256 = compute_receipt(res);
}

} // namespace detail

inline SeamResult route_request(const SeamRequest & request, const SeamConfig & cfg) {
    using detail::deny_result;
    const auto t0 = std::chrono::steady_clock::now();
    SeamResult res;
    detail::deny_result(res, Disposition::Disabled, cfg.flag_reason);
    if (!cfg.enabled) {
        detail::finalize_provenance_and_receipt(
            cfg, res, 0, 0, "", "", "", "");
        return res;
    }
    std::string why;
    if (!detail::limits_valid(cfg.limits, why)) {
        detail::deny_result(res, Disposition::Denied,
                            "NODATA:seam-config-invalid:" + why);
        detail::finalize_provenance_and_receipt(
            cfg, res, 0, 0, "", "", "", "");
        return res;
    }
    const std::string limits_sha = detail::limits_digest(cfg.limits);
    const std::string router_cfg_sha = detail::router_config_digest(cfg.router);
    SeamRequest normalized;
    uint64_t record_bytes = 0;
    uint64_t est_mem = 0;
    std::string vstatus;
    const bool schema_ok = detail::normalize_and_validate(
        request, cfg.limits, normalized, vstatus, record_bytes, est_mem);
    const std::string records_sha =
        schema_ok ? detail::records_digest(normalized.records) : std::string();
    const std::string query_sha =
        schema_ok ? detail::query_digest(normalized.query) : std::string();
    if (!schema_ok) {
        if (vstatus.rfind("NODATA:seam-limit:", 0) == 0) {
            detail::deny_result(res, Disposition::Denied, vstatus);
        } else {
            detail::deny_result(res, Disposition::Denied, vstatus);
        }
        detail::finalize_provenance_and_receipt(cfg, res, 0, 0, records_sha,
                                                query_sha, router_cfg_sha, limits_sha);
        return res;
    }
    if (!detail::validate_router_config(cfg.router, cfg.limits, vstatus)) {
        detail::deny_result(res, Disposition::Denied, vstatus);
        detail::finalize_provenance_and_receipt(
            cfg, res, static_cast<uint32_t>(normalized.records.size()), record_bytes,
            records_sha, query_sha, router_cfg_sha, limits_sha);
        return res;
    }
    est_mem = record_bytes + static_cast<uint64_t>(normalized.records.size()) * 512ull +
              static_cast<uint64_t>(normalized.query.question.size()) * 4ull +
              static_cast<uint64_t>(normalized.query.embedding.size()) * 16ull +
              static_cast<uint64_t>(cfg.router.graph_max_paths) * 256ull +
              static_cast<uint64_t>(cfg.router.graph_gate_max_paths) * 256ull +
              static_cast<uint64_t>(cfg.router.graph_dp_max_states) * 24ull + 4096ull;
    res.estimated_memory_bytes = est_mem;
    if (est_mem > cfg.limits.max_estimated_memory_bytes) {
        detail::deny_result(res, Disposition::Denied, "NODATA:seam-limit:memory-estimate");
        detail::finalize_provenance_and_receipt(
            cfg, res, static_cast<uint32_t>(normalized.records.size()), record_bytes,
            records_sha, query_sha, router_cfg_sha, limits_sha);
        return res;
    }

    const memory_chain::RouteResult rr =
        memory_chain::route(normalized.records, normalized.query, cfg.router);
    res.router = rr;
    res.selected_ids = rr.selected_ids;
    res.hints = rr.abstain_hints;
    res.tokens = rr.tokens;
    res.bytes = rr.bytes;
    res.evals = rr.evals;
    if (rr.ok) {
        res.ok = true;
        res.verified = rr.verified;
        res.disposition = Disposition::Answered;
        res.status = rr.status.empty() ? std::string("OK") : rr.status;
        res.answer = rr.answer;
        res.denied = false;
    } else {
        res.ok = false;
        res.verified = false;
        res.denied = false;
        res.disposition = Disposition::Abstained;
        res.status = rr.status.empty() ? std::string("NODATA:router-abstain") : rr.status;
        res.answer.clear();
    }

    const auto t_route = std::chrono::steady_clock::now();
    res.elapsed_us = static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::microseconds>(t_route - t0).count());
    res.elapsed_ms = static_cast<double>(res.elapsed_us) / 1000.0;
    if (cfg.limits.max_elapsed_us > 0ull && res.elapsed_us > cfg.limits.max_elapsed_us) {
        const uint64_t mem = res.estimated_memory_bytes;
        detail::deny_result(res, Disposition::Denied, "NODATA:seam-deadline-exceeded");
        res.estimated_memory_bytes = mem;
        detail::finalize_provenance_and_receipt(
            cfg, res, static_cast<uint32_t>(normalized.records.size()), record_bytes,
            records_sha, query_sha, router_cfg_sha, limits_sha);
        return res;
    }

    detail::finalize_provenance_and_receipt(
        cfg, res, static_cast<uint32_t>(normalized.records.size()), record_bytes,
        records_sha, query_sha, router_cfg_sha, limits_sha);

    if (cfg.persist_receipts) {
        std::string line = detail::result_json(res);
        std::string perr;
        if (!detail::persist_line(cfg, line, perr)) {
            const uint64_t mem = res.estimated_memory_bytes;
            const uint64_t elapsed = res.elapsed_us;
            detail::deny_result(res, Disposition::Denied, perr);
            res.estimated_memory_bytes = mem;
            res.elapsed_us = elapsed;
            res.elapsed_ms = static_cast<double>(elapsed) / 1000.0;
            res.receipt_persisted = false;
            detail::finalize_provenance_and_receipt(
                cfg, res, static_cast<uint32_t>(normalized.records.size()), record_bytes,
                records_sha, query_sha, router_cfg_sha, limits_sha);
            return res;
        }
        res.receipt_persisted = true;
    }
    return res;
}

inline bool verify_receipt(const SeamResult & res) {
    if (res.receipt_sha256.size() != 64u) return false;
    const std::string recomputed = detail::compute_receipt(res);
    return recomputed == res.receipt_sha256;
}

inline bool verify_provenance(const SeamResult & res) {
    if (res.provenance_json.empty() || res.provenance_sha256.size() != 64u) return false;
    return context_selector::sha256_hex(res.provenance_json) == res.provenance_sha256;
}

struct CanaryResult {
    bool ok = false;
    bool disabled_cutwire_ok = false;
    bool enabled_path_ok = false;
    bool receipt_ok = false;
    bool tamper_detected = false;
    std::string status;
    std::string answer;
    std::string receipt_sha256;
    std::string detail;
};

inline CanaryResult run_canary() {
    CanaryResult c;
    SeamRequest req;
    memory_chain::Record r1;
    r1.id = "c1"; r1.text = "FACT E1 includes E2 ."; r1.timestamp = 10; r1.importance = 0.5;
    memory_chain::Record r2;
    r2.id = "c2"; r2.text = "FACT E2 includes E3 ."; r2.timestamp = 10; r2.importance = 0.5;
    req.records = {r1, r2};
    req.query.id = "canary-q";
    req.query.seed_entity = "E1";
    req.query.question = "Starting from E1 follow the includes relation for 2 hops. Which entity is reached?";
    req.query.hops = 2;
    req.query.token_budget = 64;
    req.query.item_budget = 4;

    SeamConfig off;
    off.enabled = false;
    off.flag_state = FlagState::Disabled;
    off.flag_reason = "NODATA:production-seam-disabled:canary-off";
    off.router = production_default_router_config(2);
    const SeamResult r_off = route_request(req, off);
    c.disabled_cutwire_ok = !r_off.ok && r_off.disposition == Disposition::Disabled &&
                            r_off.answer.empty() && r_off.hints.empty() &&
                            r_off.denied == false;

    SeamConfig on;
    on.enabled = true;
    on.flag_state = FlagState::Enabled;
    on.flag_raw = "1";
    on.flag_reason = "OK:opt-in-enabled";
    on.router = production_default_router_config(2);
    const SeamResult r_on = route_request(req, on);
    c.ok = r_on.ok;
    c.status = r_on.status;
    c.answer = r_on.answer;
    c.receipt_sha256 = r_on.receipt_sha256;
    c.enabled_path_ok = r_on.ok && r_on.status == "OK" && !r_on.answer.empty() &&
                        r_on.answer != req.query.seed_entity &&
                        r_on.receipt_sha256.size() == 64u;
    c.receipt_ok = verify_receipt(r_on) && verify_provenance(r_on);
    SeamResult tampered = r_on;
    tampered.answer.push_back('X');
    c.tamper_detected = !verify_receipt(tampered);
    if (!c.disabled_cutwire_ok) c.detail = "cutwire-off-failed";
    else if (!c.enabled_path_ok) c.detail = "enabled-path-failed:" + r_on.status;
    else if (!c.receipt_ok) c.detail = "receipt-verify-failed";
    else if (!c.tamper_detected) c.detail = "tamper-not-detected";
    else c.detail = "OK:canary";
    return c;
}

} // namespace memory_router
} // namespace cyber_llama
