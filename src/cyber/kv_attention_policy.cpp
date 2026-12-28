// SPDX-License-Identifier: MIT
// Provenance-Declaration: cyber-llama fork addition (commit 128a487c7, module kv_attention_policy; rights MIT-llama-fork; base LICENSE MIT, NOTICE.cyber.md).
// Origin: original-invention.
// Clean-room: authored for cyber-llama from published algorithms, standard mathematics, public specifications and concept-level design notes; no third-party or sibling-repository code copied (NOTICE.cyber.md section 2).
// Provenance note: author declaration observed on disk; not an independent legal attestation.
// -----------------------------------------------------------------------------
// R281 attention-aware per-layer / per-head KV codec selection planner.
// Classical deterministic CPU implementation (C++17 standard library plus the
// completed kv_attention_eval evaluator and the KVQL / KVRE / ASTR / SHARD
// codec modules). No quantum algorithm, speedup or hardware claim.
// -----------------------------------------------------------------------------

#include "cyber_llama/kv_attention_policy.hpp"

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

#include "cyber_llama/kv_quant_ladder.hpp"
#include "cyber_llama/kv_rot_entropy_codec.hpp"
#include "cyber_llama/shard_kv.hpp"
#include "cyber_llama/spectral_tensor_kv.hpp"

namespace cyber_llama {
namespace kvap {

namespace {

constexpr const char * kModuleVersion = "R281-kv-attention-policy-v1";
constexpr const char * kExecutionClass = "classical-cpu-deterministic";

// -----------------------------------------------------------------------------
// Small deterministic formatting helpers
// -----------------------------------------------------------------------------

std::string json_escape(const std::string & in) {
    std::string out;
    out.reserve(in.size() + 8);
    for (char ch : in) {
        const unsigned char c = static_cast<unsigned char>(ch);
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", unsigned(c));
                    out += buf;
                } else {
                    out.push_back(ch);
                }
        }
    }
    return out;
}

std::string json_str(const std::string & value) {
    return std::string("\"") + json_escape(value) + "\"";
}

std::string fmt_bool(bool value) { return value ? "true" : "false"; }

std::string fmt_u64(uint64_t value) { return std::to_string(value); }

std::string fmt_u32(uint32_t value) { return std::to_string(value); }

std::string fmt_double(double value) {
    if (std::isnan(value)) {
        return "\"nan\"";
    }
    if (std::isinf(value)) {
        return value > 0.0 ? "\"inf\"" : "\"-inf\"";
    }
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.17g", value);
    return std::string(buf);
}

bool checked_add_u64(uint64_t a, uint64_t b, uint64_t & out) noexcept {
    if (a > std::numeric_limits<uint64_t>::max() - b) {
        return false;
    }
    out = a + b;
    return true;
}

bool finite_nonneg(double value) noexcept {
    return std::isfinite(value) && value >= 0.0;
}

// -----------------------------------------------------------------------------
// Plan sealing / verification internals
// -----------------------------------------------------------------------------

void seal_plan(KvPolicyPlan & plan) {
    plan.plan_canonical_json = kv_policy_plan_canonical_json(plan);
    plan.plan_sha256 = kv_policy_sha256_hex(plan.plan_canonical_json);
    plan.receipt_json = kv_policy_receipt_json(plan);
    plan.receipt_sha256 = kv_policy_sha256_hex(plan.receipt_json);
}

void fail_plan(KvPolicyPlan & plan, KvApStatus status, const std::string & reason,
               const std::string & allocator) {
    plan.status = status;
    plan.status_reason = reason;
    plan.token = kvap_status_token(status, reason);
    plan.allocator = allocator;
}

// -----------------------------------------------------------------------------
// Per-unit feasible candidate sets
// -----------------------------------------------------------------------------

using UnitCandidates = std::vector<KvPolicyCandidateMetrics>;

struct UnitTable {
    KvPolicyUnitId id{};
    uint64_t raw_bytes = 0;
    UnitCandidates candidates; // Pareto-pruned, sorted by bytes asc
};

double candidate_error(const KvPolicyCandidateMetrics & c,
                       const KvPolicyWeights & w) noexcept {
    return kv_policy_candidate_error(c, w);
}

// Sorts by (bytes asc, error asc, codec id asc) then keeps the Pareto envelope
// (strictly decreasing error as bytes grow). Safe for the weighted-sum
// objective used by every allocator.
UnitCandidates prune_unit_candidates(UnitCandidates in,
                                     const KvPolicyWeights & weights,
                                     uint32_t & pruned) {
    std::sort(in.begin(), in.end(),
              [&weights](const KvPolicyCandidateMetrics & a,
                         const KvPolicyCandidateMetrics & b) {
                  if (a.encoded_bytes != b.encoded_bytes) {
                      return a.encoded_bytes < b.encoded_bytes;
                  }
                  const double ea = candidate_error(a, weights);
                  const double eb = candidate_error(b, weights);
                  if (ea != eb) {
                      return ea < eb;
                  }
                  return a.codec_id < b.codec_id;
              });
    UnitCandidates out;
    out.reserve(in.size());
    double best = std::numeric_limits<double>::infinity();
    for (const KvPolicyCandidateMetrics & c : in) {
        const double e = candidate_error(c, weights);
        if (e < best) {
            out.push_back(c);
            best = e;
        } else {
            ++pruned;
        }
    }
    return out;
}

// -----------------------------------------------------------------------------
// Aggregate descriptors
// -----------------------------------------------------------------------------

struct Aggregate {
    double error   = 0.0;
    double kl      = 0.0;
    double out     = 0.0;
    double logits  = 0.0;
    double topk    = 0.0;
    double overlap = 0.0;
};

Aggregate aggregate_of(const std::vector<const KvPolicyCandidateMetrics *> & chosen,
                       const KvPolicyWeights & weights) {
    Aggregate a;
    if (chosen.empty()) {
        return a;
    }
    const double inv = 1.0 / double(chosen.size());
    for (const KvPolicyCandidateMetrics * c : chosen) {
        a.error += candidate_error(*c, weights) * inv;
        a.kl += c->softmax_kl * inv;
        a.out += c->output_relative_error * inv;
        a.logits += c->logits_relative_error * inv;
        a.topk += c->topk_retention * inv;
        a.overlap += c->topk_overlap * inv;
    }
    return a;
}

bool agg_satisfies(const Aggregate & a, const KvPolicyConstraints & cons,
                   double eps) noexcept {
    if (std::isfinite(cons.mean_max_softmax_kl) &&
        a.kl > cons.mean_max_softmax_kl + eps) {
        return false;
    }
    if (std::isfinite(cons.mean_max_output_error) &&
        a.out > cons.mean_max_output_error + eps) {
        return false;
    }
    if (cons.mean_min_topk_retention > 0.0 &&
        a.topk < cons.mean_min_topk_retention - eps) {
        return false;
    }
    return true;
}

// -----------------------------------------------------------------------------
// Exact Pareto-frontier multiple-choice knapsack DP
// -----------------------------------------------------------------------------

struct DpState {
    uint64_t bytes  = 0;
    double   error  = 0.0;
    uint32_t parent = 0;
    uint32_t cand   = 0;
};

bool dp_state_less(const DpState & a, const DpState & b) {
    if (a.bytes != b.bytes) {
        return a.bytes < b.bytes;
    }
    if (a.error != b.error) {
        return a.error < b.error;
    }
    if (a.cand != b.cand) {
        return a.cand < b.cand;
    }
    return a.parent < b.parent;
}

std::vector<DpState> dp_envelope(const std::vector<DpState> & sorted) {
    std::vector<DpState> out;
    out.reserve(sorted.size());
    double best = std::numeric_limits<double>::infinity();
    for (const DpState & s : sorted) {
        if (s.error < best) {
            out.push_back(s);
            best = s.error;
        }
    }
    return out;
}

std::vector<DpState> dp_prune(std::vector<DpState> in, size_t cap) {
    std::sort(in.begin(), in.end(), dp_state_less);
    std::vector<DpState> env = dp_envelope(in);
    if (env.size() <= cap || cap == 0) {
        if (cap == 0) {
            return {};
        }
        return env;
    }
    if (cap == 1) {
        // The envelope's last state has the lowest error.
        return {env.back()};
    }
    std::vector<DpState> thin;
    thin.reserve(cap);
    size_t last_index = std::numeric_limits<size_t>::max();
    for (size_t i = 0; i < cap; ++i) {
        const size_t idx = (i * (env.size() - 1)) / (cap - 1);
        if (idx == last_index) {
            continue;
        }
        last_index = idx;
        thin.push_back(env[idx]);
    }
    return dp_envelope(thin);
}

struct AllocationInput {
    const std::vector<UnitTable> * units = nullptr;
    const std::vector<std::vector<double>> * errors = nullptr; // per unit
    uint64_t budget = 0;
    size_t max_frontier_states = 4096;
};

bool run_exact_dp(const AllocationInput & in, std::vector<uint32_t> & choice,
                  std::string & reason) {
    const std::vector<UnitTable> & units = *in.units;
    const std::vector<std::vector<double>> & errors = *in.errors;
    std::vector<std::vector<DpState>> fronts;
    fronts.reserve(units.size() + 1);
    DpState root;
    fronts.push_back(std::vector<DpState>{root});
    for (size_t u = 0; u < units.size(); ++u) {
        std::vector<DpState> next;
        const std::vector<DpState> & prev = fronts.back();
        const UnitCandidates & cands = units[u].candidates;
        for (size_t pi = 0; pi < prev.size(); ++pi) {
            for (size_t ci = 0; ci < cands.size(); ++ci) {
                uint64_t nb = 0;
                if (!checked_add_u64(prev[pi].bytes, cands[ci].encoded_bytes, nb)) {
                    continue;
                }
                if (nb > in.budget) {
                    continue;
                }
                DpState s;
                s.bytes = nb;
                s.error = prev[pi].error + errors[u][ci];
                s.parent = uint32_t(pi);
                s.cand = uint32_t(ci);
                next.push_back(s);
            }
        }
        next = dp_prune(std::move(next), in.max_frontier_states);
        if (next.empty()) {
            reason = "budget-infeasible";
            return false;
        }
        fronts.push_back(std::move(next));
    }
    const std::vector<DpState> & last = fronts.back();
    size_t best = 0;
    for (size_t i = 1; i < last.size(); ++i) {
        if (last[i].error < last[best].error ||
            (last[i].error == last[best].error && last[i].bytes < last[best].bytes)) {
            best = i;
        }
    }
    choice.assign(units.size(), 0);
    size_t idx = best;
    for (size_t k = units.size(); k > 0; --k) {
        const DpState & s = fronts[k][idx];
        choice[k - 1] = s.cand;
        idx = s.parent;
    }
    return true;
}

// -----------------------------------------------------------------------------
// Greedy / water-filling allocators (deterministic)
// -----------------------------------------------------------------------------

uint64_t used_bytes(const AllocationInput & in,
                    const std::vector<uint32_t> & choice) {
    uint64_t used = 0;
    for (size_t u = 0; u < choice.size(); ++u) {
        used += (*in.units)[u].candidates[choice[u]].encoded_bytes;
    }
    return used;
}

// Upgrades rungs while the budget allows, maximizing error reduction per byte.
void greedy_upgrade(const AllocationInput & in, std::vector<uint32_t> & choice) {
    const std::vector<UnitTable> & units = *in.units;
    const std::vector<std::vector<double>> & errors = *in.errors;
    uint64_t used = used_bytes(in, choice);
    while (true) {
        size_t best_u = units.size();
        double best_ratio = -1.0;
        uint64_t best_db = 0;
        for (size_t u = 0; u < units.size(); ++u) {
            const size_t ci = choice[u];
            if (ci + 1 >= units[u].candidates.size()) {
                continue;
            }
            const uint64_t db =
                units[u].candidates[ci + 1].encoded_bytes -
                units[u].candidates[ci].encoded_bytes;
            if (db == 0 || used + db > in.budget) {
                continue;
            }
            const double de = errors[u][ci] - errors[u][ci + 1];
            if (!(de > 0.0)) {
                continue;
            }
            const double ratio = de / double(db);
            if (ratio > best_ratio ||
                (ratio == best_ratio &&
                 (best_u == units.size() || db < best_db ||
                  (db == best_db && u < best_u)))) {
                best_ratio = ratio;
                best_u = u;
                best_db = db;
            }
        }
        if (best_u == units.size()) {
            break;
        }
        used += best_db;
        choice[best_u] += 1;
    }
}

// Downgrades rungs until the total fits the budget, minimizing error increase
// per byte saved.
void greedy_downgrade(const AllocationInput & in, std::vector<uint32_t> & choice) {
    const std::vector<UnitTable> & units = *in.units;
    const std::vector<std::vector<double>> & errors = *in.errors;
    uint64_t used = used_bytes(in, choice);
    while (used > in.budget) {
        size_t best_u = units.size();
        double best_ratio = std::numeric_limits<double>::infinity();
        uint64_t best_db = 0;
        for (size_t u = 0; u < units.size(); ++u) {
            const size_t ci = choice[u];
            if (ci == 0) {
                continue;
            }
            const uint64_t db =
                units[u].candidates[ci].encoded_bytes -
                units[u].candidates[ci - 1].encoded_bytes;
            if (db == 0) {
                continue;
            }
            const double de = errors[u][ci - 1] - errors[u][ci];
            const double ratio = de / double(db);
            if (ratio < best_ratio ||
                (ratio == best_ratio &&
                 (best_u == units.size() || db < best_db ||
                  (db == best_db && u < best_u)))) {
                best_ratio = ratio;
                best_u = u;
                best_db = db;
            }
        }
        if (best_u == units.size()) {
            break;
        }
        used -= best_db;
        choice[best_u] -= 1;
    }
}

bool run_greedy(const AllocationInput & in, std::vector<uint32_t> & choice,
                std::string & reason) {
    choice.assign(in.units->size(), 0);
    if (used_bytes(in, choice) > in.budget) {
        reason = "budget-infeasible";
        return false;
    }
    greedy_upgrade(in, choice);
    return true;
}

bool run_water_filling(const AllocationInput & in, std::vector<uint32_t> & choice,
                       std::string & reason) {
    const std::vector<UnitTable> & units = *in.units;
    const std::vector<std::vector<double>> & errors = *in.errors;
    choice.assign(units.size(), 0);
    if (used_bytes(in, choice) > in.budget) {
        reason = "budget-infeasible";
        return false;
    }
    // Importance = achievable error spread over the unit's rung ladder.
    std::vector<double> importance(units.size(), 0.0);
    double total = 0.0;
    for (size_t u = 0; u < units.size(); ++u) {
        const double lo = errors[u].front();
        const double hi = errors[u].back();
        const double spread = lo - hi;
        importance[u] = spread > 0.0 && std::isfinite(spread) ? spread : 0.0;
        total += importance[u];
    }
    if (total <= 0.0) {
        for (double & x : importance) {
            x = 1.0;
        }
        total = double(units.size());
    }
    for (size_t u = 0; u < units.size(); ++u) {
        const uint64_t share = uint64_t(
            std::floor(double(in.budget) * (importance[u] / total)));
        size_t pick = 0;
        double best = std::numeric_limits<double>::infinity();
        for (size_t ci = 0; ci < units[u].candidates.size(); ++ci) {
            if (units[u].candidates[ci].encoded_bytes > share) {
                continue;
            }
            if (errors[u][ci] < best) {
                best = errors[u][ci];
                pick = ci;
            }
        }
        choice[u] = uint32_t(pick);
    }
    greedy_downgrade(in, choice);
    greedy_upgrade(in, choice);
    return true;
}

bool run_allocator(const AllocationInput & in, KvPolicyAllocator allocator,
                   std::vector<uint32_t> & choice, std::string & reason) {
    switch (allocator) {
        case KvPolicyAllocator::ExactParetoDp:
            return run_exact_dp(in, choice, reason);
        case KvPolicyAllocator::Greedy:
            return run_greedy(in, choice, reason);
        case KvPolicyAllocator::WaterFilling:
            return run_water_filling(in, choice, reason);
    }
    reason = "unknown-allocator";
    return false;
}

// -----------------------------------------------------------------------------
// Matched attention-blind controls
// -----------------------------------------------------------------------------

struct CommonRung {
    std::string codec_id;
    uint64_t bytes = 0;
    double error = 0.0;
    std::vector<uint32_t> per_unit;
};

std::vector<CommonRung> common_rungs(const std::vector<UnitTable> & units,
                                    const std::vector<std::vector<double>> & errors) {
    std::vector<CommonRung> out;
    if (units.empty()) {
        return out;
    }
    for (size_t ci = 0; ci < units[0].candidates.size(); ++ci) {
        const std::string id = units[0].candidates[ci].codec_id;
        CommonRung rung;
        rung.codec_id = id;
        rung.per_unit.assign(units.size(), 0);
        rung.per_unit[0] = uint32_t(ci);
        bool present = true;
        for (size_t u = 1; u < units.size() && present; ++u) {
            bool found = false;
            for (size_t cj = 0; cj < units[u].candidates.size(); ++cj) {
                if (units[u].candidates[cj].codec_id == id) {
                    rung.per_unit[u] = uint32_t(cj);
                    found = true;
                    break;
                }
            }
            present = found;
        }
        if (!present) {
            continue;
        }
        for (size_t u = 0; u < units.size(); ++u) {
            rung.bytes += units[u].candidates[rung.per_unit[u]].encoded_bytes;
            rung.error += errors[u][rung.per_unit[u]];
        }
        out.push_back(std::move(rung));
    }
    return out;
}

KvPolicyControl control_from_choice(
        const std::string & id,
        const std::vector<UnitTable> & units,
        const std::vector<std::vector<double>> & errors,
        const std::vector<uint32_t> & choice,
        const KvPolicyWeights & weights,
        uint64_t raw_bytes,
        uint64_t budget) {
    KvPolicyControl control;
    control.id = id;
    control.bytes = used_bytes(AllocationInput{&units, &errors, budget, 0}, choice);
    control.under_budget = control.bytes <= budget;
    control.byte_ratio =
        control.bytes > 0 ? double(raw_bytes) / double(control.bytes) : 0.0;
    std::vector<const KvPolicyCandidateMetrics *> chosen;
    chosen.reserve(choice.size());
    for (size_t u = 0; u < choice.size(); ++u) {
        const KvPolicyCandidateMetrics & c = units[u].candidates[choice[u]];
        chosen.push_back(&c);
        control.codec_per_unit.push_back(c.codec_id);
    }
    const Aggregate agg = aggregate_of(chosen, weights);
    control.error = agg.error;
    control.softmax_kl = agg.kl;
    control.output_relative_error = agg.out;
    control.logits_relative_error = agg.logits;
    control.topk_retention = agg.topk;
    control.status = KvApStatus::Ok;
    return control;
}

KvPolicyControl make_uniform_control(
        const std::vector<UnitTable> & units,
        const std::vector<std::vector<double>> & errors,
        const KvPolicyWeights & weights,
        uint64_t raw_bytes,
        uint64_t budget,
        bool best_single) {
    KvPolicyControl control;
    control.id = best_single ? "best-single" : "uniform";
    const std::vector<CommonRung> rungs = common_rungs(units, errors);
    if (rungs.empty()) {
        control.status = KvApStatus::NoData;
        control.status_reason = "no-common-rung";
        return control;
    }
    const CommonRung * pick = nullptr;
    for (const CommonRung & rung : rungs) {
        if (rung.bytes > budget) {
            continue;
        }
        if (pick == nullptr) {
            pick = &rung;
            continue;
        }
        if (best_single) {
            if (rung.error < pick->error ||
                (rung.error == pick->error &&
                 (rung.bytes < pick->bytes ||
                  (rung.bytes == pick->bytes && rung.codec_id < pick->codec_id)))) {
                pick = &rung;
            }
        } else {
            if (rung.bytes > pick->bytes ||
                (rung.bytes == pick->bytes &&
                 (rung.error < pick->error ||
                  (rung.error == pick->error && rung.codec_id < pick->codec_id)))) {
                pick = &rung;
            }
        }
    }
    if (pick == nullptr) {
        // Nothing fits: report the cheapest common rung honestly.
        const CommonRung * cheapest = &rungs.front();
        for (const CommonRung & rung : rungs) {
            if (rung.bytes < cheapest->bytes ||
                (rung.bytes == cheapest->bytes && rung.codec_id < cheapest->codec_id)) {
                cheapest = &rung;
            }
        }
        control = control_from_choice(control.id, units, errors,
                                      cheapest->per_unit, weights, raw_bytes, budget);
        control.status = KvApStatus::NoData;
        control.status_reason = "no-common-rung-fits";
        return control;
    }
    control = control_from_choice(control.id, units, errors, pick->per_unit,
                                  weights, raw_bytes, budget);
    return control;
}

KvPolicyControl make_static_control(
        const std::vector<UnitTable> & units,
        const std::vector<std::vector<double>> & errors,
        const KvPolicyWeights & weights,
        uint64_t raw_bytes,
        uint64_t budget) {
    // Attention-blind equal byte share, then deterministic budget repair.
    std::vector<uint32_t> choice(units.size(), 0);
    const uint64_t share = units.empty() ? 0 : budget / uint64_t(units.size());
    for (size_t u = 0; u < units.size(); ++u) {
        size_t pick = 0;
        double best = std::numeric_limits<double>::infinity();
        for (size_t ci = 0; ci < units[u].candidates.size(); ++ci) {
            if (units[u].candidates[ci].encoded_bytes > share) {
                continue;
            }
            if (errors[u][ci] < best) {
                best = errors[u][ci];
                pick = ci;
            }
        }
        choice[u] = uint32_t(pick);
    }
    AllocationInput in{&units, &errors, budget, 0};
    greedy_downgrade(in, choice);
    greedy_upgrade(in, choice);
    return control_from_choice("static", units, errors, choice, weights,
                               raw_bytes, budget);
}

void fill_dominance(KvPolicyControl & control, uint64_t plan_bytes,
                    double plan_error) {
    const bool control_le = control.bytes <= plan_bytes;
    const bool plan_le = plan_bytes <= control.bytes;
    control.dominates_plan =
        control_le && control.error < plan_error;
    control.dominated_by_plan =
        plan_le && plan_error < control.error;
}

} // namespace

// -----------------------------------------------------------------------------
// Module metadata
// -----------------------------------------------------------------------------

const char * kvap_execution_class() noexcept { return kExecutionClass; }

const char * kvap_scope_note() noexcept {
    return "classical-cpu-deterministic attention-aware KV codec planner; "
           "no-quantum, no hardware claim; synthetic fixtures are proof "
           "obligations, not model-quality claims";
}

const char * kvap_module_version() noexcept { return kModuleVersion; }

// -----------------------------------------------------------------------------
// Status / typed absence
// -----------------------------------------------------------------------------

const char * kvap_status_code_name(KvApStatus code) noexcept {
    switch (code) {
        case KvApStatus::Ok: return "OBSERVED";
        case KvApStatus::NoData: return "NODATA";
        case KvApStatus::Rejected: return "RED";
    }
    return "UNKNOWN";
}

std::string kvap_status_token(KvApStatus code, const std::string & reason) {
    const std::string why = reason.empty() ? std::string("unspecified") : reason;
    switch (code) {
        case KvApStatus::Ok: return "OBSERVED";
        case KvApStatus::NoData: return "NODATA:" + why;
        case KvApStatus::Rejected: return "RED:" + why;
    }
    return "NODATA:unknown-status";
}

// -----------------------------------------------------------------------------
// Unit identity
// -----------------------------------------------------------------------------

bool operator==(const KvPolicyUnitId & a, const KvPolicyUnitId & b) noexcept {
    return a.layer == b.layer && a.head == b.head;
}

bool operator!=(const KvPolicyUnitId & a, const KvPolicyUnitId & b) noexcept {
    return !(a == b);
}

bool operator<(const KvPolicyUnitId & a, const KvPolicyUnitId & b) noexcept {
    if (a.layer != b.layer) {
        return a.layer < b.layer;
    }
    return a.head < b.head;
}

std::string kv_policy_unit_id_string(const KvPolicyUnitId & id) {
    return "L" + std::to_string(id.layer) + ".H" + std::to_string(id.head);
}

// -----------------------------------------------------------------------------
// Weights / candidate error
// -----------------------------------------------------------------------------

bool KvPolicyWeights::valid() const noexcept {
    const double values[4] = {softmax_kl, output_error, logits_error, topk_deficit};
    double sum = 0.0;
    for (double v : values) {
        if (!std::isfinite(v) || v < 0.0) {
            return false;
        }
        sum += v;
    }
    return sum > 0.0;
}

double kv_policy_weight_sum(const KvPolicyWeights & weights) noexcept {
    return weights.softmax_kl + weights.output_error + weights.logits_error +
           weights.topk_deficit;
}

double kv_policy_candidate_error(const KvPolicyCandidateMetrics & candidate,
                                 const KvPolicyWeights & weights) noexcept {
    const double deficit = candidate.topk_retention < 1.0
                               ? 1.0 - candidate.topk_retention
                               : 0.0;
    return weights.softmax_kl * candidate.softmax_kl +
           weights.output_error * candidate.output_relative_error +
           weights.logits_error * candidate.logits_relative_error +
           weights.topk_deficit * deficit;
}

bool kv_policy_candidate_valid(const KvPolicyCandidateMetrics & candidate,
                               const char ** reason) noexcept {
    auto fail = [reason](const char * tag) {
        if (reason != nullptr) {
            *reason = tag;
        }
        return false;
    };
    if (!kvap_ok(candidate.status)) {
        return fail("NODATA:candidate-status");
    }
    if (candidate.encoded_bytes == 0) {
        return fail("NODATA:zero-encoded-bytes");
    }
    if (candidate.raw_bytes == 0) {
        return fail("RED:zero-raw-bytes");
    }
    if (!finite_nonneg(candidate.softmax_kl) ||
        !finite_nonneg(candidate.output_relative_error) ||
        !finite_nonneg(candidate.logits_relative_error) ||
        !finite_nonneg(candidate.topk_overlap) ||
        !finite_nonneg(candidate.topk_retention) ||
        !finite_nonneg(candidate.key_relative_frobenius) ||
        !finite_nonneg(candidate.value_relative_frobenius) ||
        !finite_nonneg(candidate.compression_ratio)) {
        return fail("RED:non-finite-metric");
    }
    if (reason != nullptr) {
        *reason = "OBSERVED";
    }
    return true;
}

// -----------------------------------------------------------------------------
// Budget resolution
// -----------------------------------------------------------------------------

uint64_t kv_policy_resolve_budget(const std::vector<KvPolicyUnitMetrics> & table,
                                 const KvPolicyConstraints & constraints,
                                 std::string * reason) {
    auto fail = [reason](const char * tag) {
        if (reason != nullptr) {
            *reason = tag;
        }
        return uint64_t(0);
    };
    if (constraints.byte_budget > 0) {
        if (reason != nullptr) {
            *reason = "OBSERVED";
        }
        return constraints.byte_budget;
    }
    if (!(std::isfinite(constraints.global_byte_ratio) &&
          constraints.global_byte_ratio > 0.0)) {
        return fail("NODATA:no-budget");
    }
    uint64_t total_raw = 0;
    for (const KvPolicyUnitMetrics & unit : table) {
        uint64_t sum = 0;
        if (!checked_add_u64(total_raw, unit.raw_bytes, sum)) {
            return fail("RED:raw-bytes-overflow");
        }
        total_raw = sum;
    }
    if (total_raw == 0) {
        return fail("NODATA:no-raw-bytes");
    }
    const double budget = std::floor(double(total_raw) / constraints.global_byte_ratio);
    if (!(budget >= 1.0) || budget > double(std::numeric_limits<uint64_t>::max())) {
        return fail("RED:zero-budget");
    }
    if (reason != nullptr) {
        *reason = "OBSERVED";
    }
    return uint64_t(budget);
}

// -----------------------------------------------------------------------------
// Canonical JSON / plan digest
// -----------------------------------------------------------------------------

std::string kv_policy_plan_canonical_json(const KvPolicyPlan & plan) {
    std::string s = "{";
    s += "\"module\":\"R281\"";
    s += ",\"version\":" + json_str(kModuleVersion);
    s += ",\"status\":" + json_str(plan.token);
    s += ",\"allocator\":" + json_str(plan.allocator);
    s += ",\"fixture_label\":" + json_str(plan.fixture_label);
    s += ",\"data_provenance\":" + json_str(plan.data_provenance);
    s += ",\"query_provenance\":" + json_str(plan.query_provenance);
    s += ",\"layers\":" + fmt_u32(plan.layers);
    s += ",\"heads\":" + fmt_u32(plan.heads);
    s += ",\"units\":" + fmt_u32(plan.units);
    s += ",\"raw_bytes\":" + fmt_u64(plan.raw_bytes);
    s += ",\"budget_bytes\":" + fmt_u64(plan.budget_bytes);
    s += ",\"planned_bytes\":" + fmt_u64(plan.planned_bytes);
    s += ",\"byte_ratio\":" + fmt_double(plan.byte_ratio);
    s += ",\"target_ratio\":" + fmt_double(plan.target_ratio);
    s += ",\"budget_satisfied\":" + fmt_bool(plan.budget_satisfied);
    s += ",\"mean_error\":" + fmt_double(plan.mean_error);
    s += ",\"mean_softmax_kl\":" + fmt_double(plan.mean_softmax_kl);
    s += ",\"mean_output_relative_error\":" +
         fmt_double(plan.mean_output_relative_error);
    s += ",\"mean_logits_relative_error\":" +
         fmt_double(plan.mean_logits_relative_error);
    s += ",\"mean_topk_retention\":" + fmt_double(plan.mean_topk_retention);
    s += ",\"mean_topk_overlap\":" + fmt_double(plan.mean_topk_overlap);
    s += ",\"symmetric_table\":" + fmt_bool(plan.symmetric_table);
    s += ",\"degraded_to_uniform\":" + fmt_bool(plan.degraded_to_uniform);
    s += ",\"informative\":" + fmt_bool(plan.informative);
    s += ",\"win_claimed\":" + fmt_bool(plan.win_claimed);
    s += ",\"pinned_lossless_units\":" + fmt_u32(plan.pinned_lossless_units);
    s += ",\"repair_rounds_used\":" + fmt_u32(plan.repair_rounds_used);
    s += ",\"candidates_considered\":" + fmt_u32(plan.candidates_considered);
    s += ",\"candidates_pruned\":" + fmt_u32(plan.candidates_pruned);
    s += ",\"assignments\":[";
    for (size_t i = 0; i < plan.assignments.size(); ++i) {
        const KvPolicyAssignment & a = plan.assignments[i];
        if (i != 0) {
            s += ",";
        }
        s += "{\"unit\":" + json_str(kv_policy_unit_id_string(a.id));
        s += ",\"codec_id\":" + json_str(a.codec_id);
        s += ",\"family\":" + json_str(a.family);
        s += ",\"lossless\":" + fmt_bool(a.lossless);
        s += ",\"pinned_lossless\":" + fmt_bool(a.pinned_lossless);
        s += ",\"encoded_bytes\":" + fmt_u64(a.encoded_bytes);
        s += ",\"raw_bytes\":" + fmt_u64(a.raw_bytes);
        s += ",\"compression_ratio\":" + fmt_double(a.compression_ratio);
        s += ",\"error\":" + fmt_double(a.error);
        s += ",\"softmax_kl\":" + fmt_double(a.softmax_kl);
        s += ",\"output_relative_error\":" +
             fmt_double(a.output_relative_error);
        s += ",\"logits_relative_error\":" +
             fmt_double(a.logits_relative_error);
        s += ",\"topk_retention\":" + fmt_double(a.topk_retention);
        s += "}";
    }
    s += "]";
    s += ",\"controls\":[";
    for (size_t i = 0; i < plan.controls.size(); ++i) {
        const KvPolicyControl & c = plan.controls[i];
        if (i != 0) {
            s += ",";
        }
        s += "{\"id\":" + json_str(c.id);
        s += ",\"status\":" +
             json_str(kvap_status_token(c.status, c.status_reason));
        s += ",\"bytes\":" + fmt_u64(c.bytes);
        s += ",\"byte_ratio\":" + fmt_double(c.byte_ratio);
        s += ",\"under_budget\":" + fmt_bool(c.under_budget);
        s += ",\"error\":" + fmt_double(c.error);
        s += ",\"softmax_kl\":" + fmt_double(c.softmax_kl);
        s += ",\"output_relative_error\":" +
             fmt_double(c.output_relative_error);
        s += ",\"logits_relative_error\":" +
             fmt_double(c.logits_relative_error);
        s += ",\"topk_retention\":" + fmt_double(c.topk_retention);
        s += ",\"dominates_plan\":" + fmt_bool(c.dominates_plan);
        s += ",\"dominated_by_plan\":" + fmt_bool(c.dominated_by_plan);
        s += ",\"codec_per_unit\":[";
        for (size_t u = 0; u < c.codec_per_unit.size(); ++u) {
            if (u != 0) {
                s += ",";
            }
            s += json_str(c.codec_per_unit[u]);
        }
        s += "]}";
    }
    s += "]";
    s += ",\"pareto\":[";
    for (size_t i = 0; i < plan.pareto.size(); ++i) {
        const KvPolicyParetoPoint & p = plan.pareto[i];
        if (i != 0) {
            s += ",";
        }
        s += "{\"id\":" + json_str(p.id);
        s += ",\"error\":" + fmt_double(p.error);
        s += ",\"byte_ratio\":" + fmt_double(p.byte_ratio);
        s += ",\"on_frontier\":" + fmt_bool(p.on_frontier);
        s += "}";
    }
    s += "]";
    s += "}";
    return s;
}

std::string kv_policy_plan_sha256(const KvPolicyPlan & plan) {
    return kv_policy_sha256_hex(kv_policy_plan_canonical_json(plan));
}

std::string kv_policy_receipt_json(const KvPolicyPlan & plan) {
    const std::string canonical = kv_policy_plan_canonical_json(plan);
    return "{\"plan_sha256\":" + json_str(kv_policy_sha256_hex(canonical)) +
           ",\"plan\":" + canonical + "}";
}

std::string kv_policy_receipt_sha256(const KvPolicyPlan & plan) {
    return kv_policy_sha256_hex(kv_policy_receipt_json(plan));
}

bool kv_policy_verify_receipt(const KvPolicyPlan & plan) {
    const std::string canonical = kv_policy_plan_canonical_json(plan);
    if (canonical != plan.plan_canonical_json) {
        return false;
    }
    if (kv_policy_sha256_hex(canonical) != plan.plan_sha256) {
        return false;
    }
    const std::string receipt = kv_policy_receipt_json(plan);
    if (receipt != plan.receipt_json) {
        return false;
    }
    return kv_policy_sha256_hex(receipt) == plan.receipt_sha256;
}

KvApStatus kv_policy_integrity_status(const KvPolicyPlan & plan,
                                     std::string * reason) {
    if (kv_policy_verify_receipt(plan)) {
        if (reason != nullptr) {
            *reason = "OBSERVED";
        }
        return KvApStatus::Ok;
    }
    if (reason != nullptr) {
        *reason = "tampered-receipt";
    }
    return KvApStatus::NoData;
}

// -----------------------------------------------------------------------------
// Pure planner
// -----------------------------------------------------------------------------

KvPolicyPlan kv_policy_plan_units(const std::vector<KvPolicyUnitMetrics> & table,
                                 uint32_t layers,
                                 uint32_t heads,
                                 const KvPolicyConstraints & constraints,
                                 const KvPolicyConfig & config) {
    KvPolicyPlan plan;
    plan.allocator = kv_policy_allocator_name(config.allocator);
    plan.layers = layers;
    plan.heads = heads;
    plan.raw_bytes = 0;
    for (const KvPolicyUnitMetrics & unit : table) {
        uint64_t sum = 0;
        if (!checked_add_u64(plan.raw_bytes, unit.raw_bytes, sum)) {
            fail_plan(plan, KvApStatus::Rejected, "raw-bytes-overflow",
                      plan.allocator);
            seal_plan(plan);
            return plan;
        }
        plan.raw_bytes = sum;
    }
    plan.target_ratio = constraints.global_byte_ratio;

    if (!config.weights.valid()) {
        fail_plan(plan, KvApStatus::Rejected, "invalid-weights", plan.allocator);
        seal_plan(plan);
        return plan;
    }
    if (layers == 0 || heads == 0) {
        fail_plan(plan, KvApStatus::NoData, "no-units", plan.allocator);
        seal_plan(plan);
        return plan;
    }
    if (table.empty()) {
        fail_plan(plan, KvApStatus::NoData, "no-units", plan.allocator);
        seal_plan(plan);
        return plan;
    }
    if (config.max_frontier_states == 0) {
        fail_plan(plan, KvApStatus::Rejected, "invalid-frontier-cap",
                  plan.allocator);
        seal_plan(plan);
        return plan;
    }

    // Unique, complete unit ids.
    std::set<std::pair<uint32_t, uint32_t>> seen;
    for (const KvPolicyUnitMetrics & unit : table) {
        if (unit.id.layer >= layers || unit.id.head >= heads) {
            fail_plan(plan, KvApStatus::Rejected, "unit-out-of-range",
                      plan.allocator);
            seal_plan(plan);
            return plan;
        }
        if (!seen.insert({unit.id.layer, unit.id.head}).second) {
            fail_plan(plan, KvApStatus::Rejected, "duplicate-unit",
                      plan.allocator);
            seal_plan(plan);
            return plan;
        }
    }
    if (seen.size() != size_t(layers) * size_t(heads)) {
        fail_plan(plan, KvApStatus::Rejected, "missing-unit", plan.allocator);
        seal_plan(plan);
        return plan;
    }
    plan.units = uint32_t(table.size());

    std::string budget_reason;
    plan.budget_bytes = kv_policy_resolve_budget(table, constraints, &budget_reason);
    if (plan.budget_bytes == 0) {
        const KvApStatus st =
            budget_reason.rfind("RED", 0) == 0 ? KvApStatus::Rejected
                                              : KvApStatus::NoData;
        std::string reason = budget_reason;
        const size_t colon = reason.find(':');
        if (colon != std::string::npos) {
            reason = reason.substr(colon + 1);
        }
        fail_plan(plan, st, reason, plan.allocator);
        seal_plan(plan);
        return plan;
    }

    std::set<std::pair<uint32_t, uint32_t>> pinned;
    for (const KvPolicyUnitId & id : constraints.pinned_lossless) {
        if (!seen.count({id.layer, id.head})) {
            fail_plan(plan, KvApStatus::Rejected, "unknown-pinned-unit",
                      plan.allocator);
            seal_plan(plan);
            return plan;
        }
        pinned.insert({id.layer, id.head});
    }
    plan.pinned_lossless_units = uint32_t(pinned.size());

    // Build per-unit feasible sets.
    std::vector<UnitTable> units;
    units.reserve(table.size());
    for (const KvPolicyUnitMetrics & unit : table) {
        const bool is_pinned = pinned.count({unit.id.layer, unit.id.head}) != 0;
        UnitCandidates feasible;
        bool saw_lossless = false;
        for (const KvPolicyCandidateMetrics & c : unit.candidates) {
            ++plan.candidates_considered;
            const char * valid_reason = nullptr;
            if (!kv_policy_candidate_valid(c, &valid_reason)) {
                ++plan.candidates_pruned;
                continue;
            }
            if (is_pinned) {
                if (!c.lossless) {
                    continue;
                }
                saw_lossless = true;
            }
            if (c.encoded_bytes < constraints.min_unit_bytes) {
                continue;
            }
            if (c.softmax_kl > constraints.max_softmax_kl) {
                continue;
            }
            if (c.output_relative_error > constraints.max_output_error) {
                continue;
            }
            if (c.topk_retention < constraints.min_topk_retention) {
                continue;
            }
            feasible.push_back(c);
        }
        if (feasible.empty()) {
            const std::string suffix = ":" + kv_policy_unit_id_string(unit.id);
            if (is_pinned && !saw_lossless) {
                fail_plan(plan, KvApStatus::Rejected, "no-lossless-candidate",
                          plan.allocator);
            } else {
                fail_plan(plan, KvApStatus::Rejected,
                          "no-feasible-candidate" + suffix, plan.allocator);
            }
            seal_plan(plan);
            return plan;
        }
        UnitTable ut;
        ut.id = unit.id;
        ut.raw_bytes = unit.raw_bytes;
        ut.candidates = prune_unit_candidates(std::move(feasible), config.weights,
                                              plan.candidates_pruned);
        if (ut.candidates.empty()) {
            fail_plan(plan, KvApStatus::Rejected, "no-feasible-candidate",
                      plan.allocator);
            seal_plan(plan);
            return plan;
        }
        units.push_back(std::move(ut));
    }
    std::sort(units.begin(), units.end(),
              [](const UnitTable & a, const UnitTable & b) { return a.id < b.id; });

    std::vector<std::vector<double>> errors(units.size());
    for (size_t u = 0; u < units.size(); ++u) {
        errors[u].reserve(units[u].candidates.size());
        for (const KvPolicyCandidateMetrics & c : units[u].candidates) {
            errors[u].push_back(candidate_error(c, config.weights));
        }
    }

    // Feasibility of the cheapest rung of every unit.
    uint64_t cheapest = 0;
    for (const UnitTable & unit : units) {
        uint64_t sum = 0;
        if (!checked_add_u64(cheapest, unit.candidates.front().encoded_bytes, sum)) {
            fail_plan(plan, KvApStatus::Rejected, "bytes-overflow",
                      plan.allocator);
            seal_plan(plan);
            return plan;
        }
        cheapest = sum;
    }
    if (cheapest > plan.budget_bytes) {
        fail_plan(plan, KvApStatus::Rejected, "budget-infeasible",
                  plan.allocator);
        seal_plan(plan);
        return plan;
    }

    // Is the metric table unit-symmetric (no differential attention signal)?
    bool symmetric = true;
    for (size_t u = 1; u < units.size() && symmetric; ++u) {
        const UnitCandidates & a = units[u - 1].candidates;
        const UnitCandidates & b = units[u].candidates;
        if (a.size() != b.size()) {
            symmetric = false;
            break;
        }
        for (size_t i = 0; i < a.size(); ++i) {
            if (a[i].codec_id != b[i].codec_id ||
                a[i].encoded_bytes != b[i].encoded_bytes ||
                a[i].softmax_kl != b[i].softmax_kl ||
                a[i].output_relative_error != b[i].output_relative_error ||
                a[i].logits_relative_error != b[i].logits_relative_error ||
                a[i].topk_retention != b[i].topk_retention ||
                a[i].lossless != b[i].lossless) {
                symmetric = false;
                break;
            }
        }
    }
    plan.symmetric_table = symmetric;

    // Allocate with aggregate-cap repair (deterministic weight escalation).
    KvPolicyWeights weights = config.weights;
    std::vector<uint32_t> choice;
    Aggregate agg;
    bool allocated = false;
    for (uint32_t round = 0; round <= config.repair_rounds; ++round) {
        std::vector<std::vector<double>> round_errors(units.size());
        for (size_t u = 0; u < units.size(); ++u) {
            round_errors[u].reserve(units[u].candidates.size());
            for (const KvPolicyCandidateMetrics & c : units[u].candidates) {
                round_errors[u].push_back(candidate_error(c, weights));
            }
        }
        AllocationInput alloc{&units, &round_errors, plan.budget_bytes,
                              config.max_frontier_states};
        std::string reason;
        if (!run_allocator(alloc, config.allocator, choice, reason)) {
            fail_plan(plan, KvApStatus::Rejected, reason, plan.allocator);
            seal_plan(plan);
            return plan;
        }
        std::vector<const KvPolicyCandidateMetrics *> chosen;
        chosen.reserve(choice.size());
        for (size_t u = 0; u < choice.size(); ++u) {
            chosen.push_back(&units[u].candidates[choice[u]]);
        }
        agg = aggregate_of(chosen, weights);
        if (agg_satisfies(agg, constraints, config.epsilon)) {
            allocated = true;
            plan.repair_rounds_used = round;
            break;
        }
        if (round == config.repair_rounds) {
            break;
        }
        if (std::isfinite(constraints.mean_max_softmax_kl) &&
            agg.kl > constraints.mean_max_softmax_kl + config.epsilon) {
            weights.softmax_kl *= 4.0;
        }
        if (std::isfinite(constraints.mean_max_output_error) &&
            agg.out > constraints.mean_max_output_error + config.epsilon) {
            weights.output_error *= 4.0;
        }
        if (constraints.mean_min_topk_retention > 0.0 &&
            agg.topk < constraints.mean_min_topk_retention - config.epsilon) {
            weights.topk_deficit *= 4.0;
        }
        if (!weights.valid()) {
            break;
        }
    }
    if (!allocated) {
        fail_plan(plan, KvApStatus::Rejected, "aggregate-budget-infeasible",
                  plan.allocator);
        seal_plan(plan);
        return plan;
    }
    // Re-score the final assignment with the caller's weights (the repair loop
    // may have escalated them internally).
    {
        std::vector<const KvPolicyCandidateMetrics *> chosen;
        chosen.reserve(choice.size());
        for (size_t u = 0; u < choice.size(); ++u) {
            chosen.push_back(&units[u].candidates[choice[u]]);
        }
        agg = aggregate_of(chosen, config.weights);
    }

    // Honest parity: with no differential signal, reduce exactly to uniform.
    KvPolicyControl uniform = make_uniform_control(units, errors, config.weights,
                                                   plan.raw_bytes, plan.budget_bytes,
                                                   false);
    if (symmetric && config.reduce_symmetric_to_uniform && uniform.status ==
            KvApStatus::Ok && uniform.under_budget &&
        agg_satisfies(Aggregate{uniform.error, uniform.softmax_kl,
                                uniform.output_relative_error,
                                uniform.logits_relative_error,
                                uniform.topk_retention, 0.0},
                      constraints, config.epsilon)) {
        std::vector<uint32_t> uniform_choice(units.size(), 0);
        for (size_t u = 0; u < units.size(); ++u) {
            for (size_t ci = 0; ci < units[u].candidates.size(); ++ci) {
                if (units[u].candidates[ci].codec_id == uniform.codec_per_unit[u]) {
                    uniform_choice[u] = uint32_t(ci);
                    break;
                }
            }
        }
        choice = std::move(uniform_choice);
        std::vector<const KvPolicyCandidateMetrics *> chosen;
        for (size_t u = 0; u < choice.size(); ++u) {
            chosen.push_back(&units[u].candidates[choice[u]]);
        }
        agg = aggregate_of(chosen, config.weights);
        plan.degraded_to_uniform = true;
    }

    // Materialize the assignment.
    std::vector<const KvPolicyCandidateMetrics *> chosen;
    chosen.reserve(choice.size());
    for (size_t u = 0; u < choice.size(); ++u) {
        const KvPolicyCandidateMetrics & c = units[u].candidates[choice[u]];
        chosen.push_back(&c);
        KvPolicyAssignment a;
        a.id = units[u].id;
        a.codec_id = c.codec_id;
        a.family = c.family;
        a.lossless = c.lossless;
        a.pinned_lossless = pinned.count({a.id.layer, a.id.head}) != 0;
        a.encoded_bytes = c.encoded_bytes;
        a.raw_bytes = c.raw_bytes;
        a.compression_ratio = c.compression_ratio;
        a.error = candidate_error(c, config.weights);
        a.softmax_kl = c.softmax_kl;
        a.output_relative_error = c.output_relative_error;
        a.logits_relative_error = c.logits_relative_error;
        a.topk_retention = c.topk_retention;
        plan.assignments.push_back(std::move(a));
        plan.planned_bytes += c.encoded_bytes;
    }
    plan.mean_error = agg.error;
    plan.mean_softmax_kl = agg.kl;
    plan.mean_output_relative_error = agg.out;
    plan.mean_logits_relative_error = agg.logits;
    plan.mean_topk_retention = agg.topk;
    plan.mean_topk_overlap = agg.overlap;
    plan.byte_ratio = plan.planned_bytes > 0
                          ? double(plan.raw_bytes) / double(plan.planned_bytes)
                          : 0.0;
    plan.budget_satisfied = plan.planned_bytes <= plan.budget_bytes;

    // Controls, re-scored with the caller's weights.
    plan.controls.push_back(make_uniform_control(units, errors, config.weights,
                                                 plan.raw_bytes, plan.budget_bytes,
                                                 false));
    plan.controls.push_back(make_static_control(units, errors, config.weights,
                                                plan.raw_bytes, plan.budget_bytes));
    plan.controls.push_back(make_uniform_control(units, errors, config.weights,
                                                 plan.raw_bytes, plan.budget_bytes,
                                                 true));

    bool informative = !plan.degraded_to_uniform && plan.budget_satisfied;
    bool any_control = false;
    for (KvPolicyControl & control : plan.controls) {
        fill_dominance(control, plan.planned_bytes, plan.mean_error);
        if (control.status == KvApStatus::Ok && control.under_budget) {
            any_control = true;
            if (!(plan.mean_error + config.epsilon < control.error)) {
                informative = false;
            }
        }
    }
    if (!any_control) {
        informative = false;
    }
    plan.informative = informative;
    plan.win_claimed = informative;

    // Pareto set over (error, byte ratio) for the plan and the controls.
    plan.pareto.push_back(KvPolicyParetoPoint{"plan", plan.mean_error,
                                             plan.byte_ratio, false});
    for (const KvPolicyControl & control : plan.controls) {
        if (control.status != KvApStatus::Ok) {
            continue;
        }
        plan.pareto.push_back(KvPolicyParetoPoint{control.id, control.error,
                                                 control.byte_ratio, false});
    }
    for (size_t i = 0; i < plan.pareto.size(); ++i) {
        bool dominated = false;
        for (size_t j = 0; j < plan.pareto.size(); ++j) {
            if (i == j) {
                continue;
            }
            const bool le_error = plan.pareto[j].error <= plan.pareto[i].error;
            const bool ge_ratio = plan.pareto[j].byte_ratio >=
                                  plan.pareto[i].byte_ratio;
            const bool strict = plan.pareto[j].error < plan.pareto[i].error ||
                                plan.pareto[j].byte_ratio >
                                    plan.pareto[i].byte_ratio;
            if (le_error && ge_ratio && strict) {
                dominated = true;
                break;
            }
        }
        plan.pareto[i].on_frontier = !dominated;
    }

    plan.status = KvApStatus::Ok;
    plan.status_reason.clear();
    plan.token = "OBSERVED";
    seal_plan(plan);
    return plan;
}

const char * kv_policy_allocator_name(KvPolicyAllocator allocator) noexcept {
    switch (allocator) {
        case KvPolicyAllocator::ExactParetoDp: return "exact-pareto-dp";
        case KvPolicyAllocator::Greedy: return "greedy";
        case KvPolicyAllocator::WaterFilling: return "water-filling";
    }
    return "unknown";
}

std::string kv_policy_sha256_hex(const std::string & bytes) {
    return kvae::sha256_hex(bytes);
}

// -----------------------------------------------------------------------------
// Codec lanes: adapt the completed KVQL / ASTR / SHARD / KVRE modules to the
// R240 AttentionCodecCallback ([tokens][dim] K and V blocks, wire bytes).
// -----------------------------------------------------------------------------

namespace {

enum class LaneKind : uint8_t { Kvql, Astr, Shard, Kvre };

struct LaneInfo {
    LaneKind kind = LaneKind::Kvql;
    uint8_t bits = 0;
    const char * family = "";
};

bool lane_info_for(const std::string & id, LaneInfo & info) {
    if (id == "kvql_rot8") {
        info = LaneInfo{LaneKind::Kvql, 8, "kvql"};
        return true;
    }
    if (id == "kvql_rot4") {
        info = LaneInfo{LaneKind::Kvql, 4, "kvql"};
        return true;
    }
    if (id == "astr_r8") {
        info = LaneInfo{LaneKind::Astr, 8, "astr"};
        return true;
    }
    if (id == "astr_r4") {
        info = LaneInfo{LaneKind::Astr, 4, "astr"};
        return true;
    }
    if (id == "shard_r4") {
        info = LaneInfo{LaneKind::Shard, 4, "shard"};
        return true;
    }
    if (id == "kvre_fixed8") {
        info = LaneInfo{LaneKind::Kvre, 8, "kvre"};
        return true;
    }
    if (id == "kvre_fixed4") {
        info = LaneInfo{LaneKind::Kvre, 4, "kvre"};
        return true;
    }
    return false;
}

uint8_t nominal_bits_for(const std::string & id) {
    if (id == "fp16") {
        return 16;
    }
    if (id == "naive_int8" || id == "rotate_int8" || id == "v_only_int8" ||
        id == "k_only_int8") {
        return 8;
    }
    if (id == "naive_int4" || id == "rotate_int4") {
        return 4;
    }
    if (id == "kvql_sign1_int8") {
        return 2;
    }
    LaneInfo info;
    if (lane_info_for(id, info)) {
        return info.bits;
    }
    return 0; // identity / lossless / unknown
}

bool power_of_two(uint32_t value) noexcept {
    return value != 0 && (value & (value - 1)) == 0;
}

kvae::CodecOutput lane_kvql(const float * k, const float * v, uint32_t t,
                            uint32_t d, uint8_t bits) {
    kvae::CodecOutput out;
    kvquant::KvQuantConfig cfg;
    cfg.block_size = 32;
    cfg.bits = bits;
    cfg.mode = kvquant::KvQuantMode::Symmetric;
    cfg.rotate = true;
    cfg.lossless_raw = false;
    std::vector<uint8_t> wk;
    std::vector<uint8_t> wv;
    if (kvquant::kv_quant_encode(k, size_t(t) * d, cfg, wk) !=
        kvquant::KvQuantStatus::Ok) {
        out.status = kvae::make_nodata("kvql-k-encode");
        return out;
    }
    if (kvquant::kv_quant_encode(v, size_t(t) * d, cfg, wv) !=
        kvquant::KvQuantStatus::Ok) {
        out.status = kvae::make_nodata("kvql-v-encode");
        return out;
    }
    if (kvquant::kv_quant_decode(wk.data(), wk.size(), out.keys) !=
            kvquant::KvQuantStatus::Ok ||
        kvquant::kv_quant_decode(wv.data(), wv.size(), out.values) !=
            kvquant::KvQuantStatus::Ok) {
        out.status = kvae::make_nodata("kvql-decode");
        return out;
    }
    out.encoded_bytes = uint64_t(wk.size()) + uint64_t(wv.size());
    out.status = kvae::make_ok();
    return out;
}

kvae::CodecOutput lane_astr(const float * k, const float * v, uint32_t t,
                            uint32_t d, uint8_t bits) {
    kvae::CodecOutput out;
    astr::AstrConfig cfg;
    cfg.max_rank = 8;
    cfg.min_rank = 0;
    cfg.enforce_error_budget = false;
    cfg.target_ratio = 0.0;
    cfg.lossless_fallback = true;
    cfg.block_sizes = std::vector<uint32_t>{8u, 16u, 32u, 64u};
    cfg.bit_ladder = std::vector<uint8_t>{bits};
    std::vector<uint8_t> wk;
    std::vector<uint8_t> wv;
    if (astr::astr_kv_compress(k, t, d, nullptr, cfg, wk) != 0) {
        out.status = kvae::make_nodata("astr-k-encode");
        return out;
    }
    if (astr::astr_kv_compress(v, t, d, nullptr, cfg, wv) != 0) {
        out.status = kvae::make_nodata("astr-v-encode");
        return out;
    }
    uint32_t ot = 0;
    uint32_t od = 0;
    if (astr::astr_kv_decompress(wk.data(), wk.size(), out.keys, &ot, &od) != 0 ||
        astr::astr_kv_decompress(wv.data(), wv.size(), out.values, &ot, &od) != 0) {
        out.status = kvae::make_nodata("astr-decode");
        return out;
    }
    out.encoded_bytes = uint64_t(wk.size()) + uint64_t(wv.size());
    out.status = kvae::make_ok();
    return out;
}

kvae::CodecOutput lane_shard(const float * k, const float * v, uint32_t t,
                             uint32_t d, uint8_t bits) {
    kvae::CodecOutput out;
    shardkv::ShardKvConfig cfg;
    cfg.max_rank = 8;
    cfg.target_residual_bits = double(bits);
    cfg.rotate = power_of_two(d);
    cfg.allow_lossless_fallback = true;
    cfg.max_rel_error = 0.2;
    std::vector<uint8_t> wk;
    std::vector<uint8_t> wv;
    if (shardkv::shard_kv_encode(k, t, d, nullptr, cfg, wk) !=
        shardkv::ShardKvStatus::Ok) {
        out.status = kvae::make_nodata("shard-k-encode");
        return out;
    }
    if (shardkv::shard_kv_encode(v, t, d, nullptr, cfg, wv) !=
        shardkv::ShardKvStatus::Ok) {
        out.status = kvae::make_nodata("shard-v-encode");
        return out;
    }
    uint32_t ot = 0;
    uint32_t od = 0;
    if (shardkv::shard_kv_decode(wk.data(), wk.size(), out.keys, &ot, &od) !=
            shardkv::ShardKvStatus::Ok ||
        shardkv::shard_kv_decode(wv.data(), wv.size(), out.values, &ot, &od) !=
            shardkv::ShardKvStatus::Ok) {
        out.status = kvae::make_nodata("shard-decode");
        return out;
    }
    out.encoded_bytes = uint64_t(wk.size()) + uint64_t(wv.size());
    out.status = kvae::make_ok();
    return out;
}

kvae::CodecOutput lane_kvre(const float * k, const float * v, uint32_t t,
                            uint32_t d, uint8_t bits) {
    kvae::CodecOutput out;
    kvrotent::KvRotConfig cfg;
    cfg.block_size = 32;
    cfg.quant_mode = kvrotent::KvRotQuantMode::Symmetric;
    cfg.bit_mode = kvrotent::KvRotBitMode::Fixed;
    cfg.bits = bits;
    cfg.rotate = true;
    cfg.scale_format = kvrotent::KvRotScaleFormat::Auto;
    cfg.allow_entropy = true;
    cfg.allow_outlier_split = true;
    cfg.allow_raw_fallback = true;
    std::vector<uint8_t> wk;
    std::vector<uint8_t> wv;
    if (kvrotent::kv_rot_encode(k, t, d, cfg, wk) != kvrotent::KvRotStatus::Ok) {
        out.status = kvae::make_nodata("kvre-k-encode");
        return out;
    }
    if (kvrotent::kv_rot_encode(v, t, d, cfg, wv) != kvrotent::KvRotStatus::Ok) {
        out.status = kvae::make_nodata("kvre-v-encode");
        return out;
    }
    uint32_t orows = 0;
    uint32_t owidth = 0;
    if (kvrotent::kv_rot_decode(wk.data(), wk.size(), out.keys, &orows, &owidth) !=
            kvrotent::KvRotStatus::Ok ||
        kvrotent::kv_rot_decode(wv.data(), wv.size(), out.values, &orows,
                               &owidth) != kvrotent::KvRotStatus::Ok) {
        out.status = kvae::make_nodata("kvre-decode");
        return out;
    }
    out.encoded_bytes = uint64_t(wk.size()) + uint64_t(wv.size());
    out.status = kvae::make_ok();
    return out;
}

kvae::CodecOutput run_lane(const LaneInfo & info, const float * k,
                           const float * v, uint32_t t, uint32_t d) {
    switch (info.kind) {
        case LaneKind::Kvql: return lane_kvql(k, v, t, d, info.bits);
        case LaneKind::Astr: return lane_astr(k, v, t, d, info.bits);
        case LaneKind::Shard: return lane_shard(k, v, t, d, info.bits);
        case LaneKind::Kvre: return lane_kvre(k, v, t, d, info.bits);
    }
    kvae::CodecOutput out;
    out.status = kvae::make_nodata("unknown-lane");
    return out;
}

std::string fixture_label_for(const std::string & data_provenance) {
    if (data_provenance.rfind("OBSERVED", 0) == 0) {
        return kKvApCapturedLabel;
    }
    if (data_provenance.empty() ||
        data_provenance.rfind("SYNTHETIC", 0) == 0) {
        return kKvApSyntheticLabel;
    }
    return "UNLABELED";
}

kvae::AttentionInput extract_head(const kvae::AttentionInput & input,
                                 uint32_t layer, uint32_t head) {
    const kvae::AttentionShape & s = input.shape;
    const size_t block = size_t(s.tokens) * s.dim;
    const size_t base = (size_t(layer) * s.heads + head) * block;
    kvae::AttentionInput sub;
    sub.shape.layers = 1;
    sub.shape.heads = 1;
    sub.shape.tokens = s.tokens;
    sub.shape.dim = s.dim;
    sub.keys.assign(input.keys.begin() + std::ptrdiff_t(base),
                    input.keys.begin() + std::ptrdiff_t(base + block));
    sub.values.assign(input.values.begin() + std::ptrdiff_t(base),
                      input.values.begin() + std::ptrdiff_t(base + block));
    sub.queries = input.queries;
    sub.query_seed = input.query_seed;
    sub.scale = input.scale;
    sub.causal = input.causal;
    sub.data_provenance = input.data_provenance;
    sub.query_provenance = input.query_provenance;
    if (!input.query_positions.empty()) {
        sub.query_positions = input.query_positions;
    }
    if (input.queries > 0) {
        const size_t qblock = size_t(input.queries) * s.dim;
        const size_t qbase = (size_t(layer) * s.heads + head) * qblock;
        sub.query.assign(input.query.begin() + std::ptrdiff_t(qbase),
                         input.query.begin() + std::ptrdiff_t(qbase + qblock));
    }
    return sub;
}

} // namespace

std::vector<std::string> kv_policy_default_codec_ids() {
    return {"identity_fp32", "fp16",        "naive_int8",  "naive_int4",
            "rotate_int8",   "rotate_int4", "v_only_int8", "k_only_int8",
            "kvql_sign1_int8", "kvql_rot8", "kvql_rot4",   "astr_r8",
            "astr_r4",       "shard_r4",   "kvre_fixed8", "kvre_fixed4"};
}

KvApStatus kv_policy_eval_unit(const kvae::AttentionInput & input,
                               uint32_t layer, uint32_t head,
                               const std::vector<std::string> & codec_ids,
                               uint32_t top_k, KvPolicyUnitMetrics & out,
                               std::string * reason) {
    out = KvPolicyUnitMetrics{};
    out.id.layer = layer;
    out.id.head = head;
    auto fail = [&out, reason](KvApStatus status, const std::string & why) {
        out.id = KvPolicyUnitId{out.id.layer, out.id.head};
        if (reason != nullptr) {
            *reason = why;
        }
        return status;
    };
    const kvae::AttentionShape & s = input.shape;
    if (layer >= s.layers || head >= s.heads) {
        return fail(KvApStatus::Rejected, "unit-out-of-range");
    }
    if (input.queries == 0) {
        return fail(KvApStatus::NoData, "unresolved-attention-input");
    }
    std::string detail;
    const kvae::Status valid = kvae::validate_attention_input(input, &detail);
    if (!valid.ok()) {
        return fail(valid.code == kvae::StatusCode::NoData ? KvApStatus::NoData
                                                          : KvApStatus::Rejected,
                    valid.reason);
    }
    if (top_k == 0 || top_k > s.tokens) {
        return fail(KvApStatus::Rejected, "invalid-top-k");
    }

    kvae::AttentionCodecRegistry registry = kvae::make_control_codec_set();
    for (const std::string & id : codec_ids) {
        if (registry.find(id) != nullptr) {
            continue;
        }
        LaneInfo info;
        if (!lane_info_for(id, info)) {
            continue; // unknown id: the evaluator reports it as missing
        }
        kvae::AttentionCodecEntry entry;
        entry.id = id;
        entry.family = info.family;
        entry.description = "R281 adapted KV codec lane";
        entry.lossless_control = false;
        entry.synthetic_baseline = true;
        entry.callback = [info](const float * k, const float * v, uint32_t t,
                                uint32_t d) { return run_lane(info, k, v, t, d); };
        (void)registry.add(entry);
    }

    std::vector<std::string> eval_ids;
    std::set<std::string> id_set;
    for (const std::string & id : codec_ids) {
        if (id_set.insert(id).second) {
            eval_ids.push_back(id);
        }
    }
    // The evaluator's lossless control must be among the requested ids.
    if (id_set.insert("identity_fp32").second) {
        eval_ids.push_back("identity_fp32");
    }

    kvae::AttentionEvalRequest request;
    request.input = extract_head(input, layer, head);
    request.codec_ids = eval_ids;
    request.config.top_k = std::min(top_k, s.tokens);
    request.config.control_id = "identity_fp32";
    request.config.require_lossless_control = true;
    request.config.proxy_logits = 8;
    const kvae::AttentionEvalReport report =
        kvae::evaluate_attention_compression(request, registry);
    if (!report.status.ok()) {
        return fail(report.status.code == kvae::StatusCode::NoData
                        ? KvApStatus::NoData
                        : KvApStatus::Rejected,
                    report.status.reason);
    }

    bool any_observed = false;
    bool identity_requested = id_set.count("identity_fp32") != 0;
    for (const kvae::CodecEvalRow & row : report.rows) {
        if (row.codec_id == "identity_fp32" && !identity_requested) {
            continue; // implicit control, not a caller candidate
        }
        KvPolicyCandidateMetrics c;
        c.codec_id = row.codec_id;
        c.family = row.family;
        c.lossless = row.is_control;
        c.nominal_bits = nominal_bits_for(row.codec_id);
        if (row.status.ok() && row.metrics.defined) {
            c.status = KvApStatus::Ok;
            c.encoded_bytes = row.metrics.encoded_bytes;
            c.raw_bytes = row.metrics.raw_bytes;
            c.compression_ratio = row.metrics.compression_ratio;
            c.softmax_kl = row.metrics.softmax_kl;
            c.output_relative_error = row.metrics.output_relative_error;
            c.logits_relative_error = row.metrics.logits_relative_error;
            c.topk_overlap = row.metrics.topk_overlap;
            c.topk_retention = row.metrics.topk_retention;
            c.key_relative_frobenius = row.metrics.key_relative_frobenius;
            c.value_relative_frobenius = row.metrics.value_relative_frobenius;
            c.metrics_sha256 = row.metrics_sha256;
            any_observed = true;
        } else {
            c.status = row.status.code == kvae::StatusCode::NoData
                           ? KvApStatus::NoData
                           : KvApStatus::Rejected;
            c.status_reason = row.status.reason;
        }
        out.candidates.push_back(std::move(c));
    }
    out.raw_bytes = uint64_t(s.tokens) * uint64_t(s.dim) * 8u;
    if (!any_observed) {
        return fail(KvApStatus::NoData, "no-observed-candidates");
    }
    if (reason != nullptr) {
        *reason = "OBSERVED";
    }
    return KvApStatus::Ok;
}

KvPolicyPlan kv_policy_plan_attention(const KvPolicyAttentionRequest & request) {
    KvPolicyPlan plan;
    plan.allocator = kv_policy_allocator_name(request.config.allocator);
    plan.fixture_label = fixture_label_for(request.input.data_provenance);
    plan.data_provenance = request.input.data_provenance;
    plan.query_provenance = request.input.query_provenance;
    plan.target_ratio = request.constraints.global_byte_ratio;

    kvae::AttentionInput input = request.input;
    const kvae::Status resolved = kvae::resolve_attention_queries(input);
    if (!resolved.ok()) {
        fail_plan(plan, resolved.code == kvae::StatusCode::NoData
                            ? KvApStatus::NoData
                            : KvApStatus::Rejected,
                  resolved.reason, plan.allocator);
        seal_plan(plan);
        return plan;
    }
    std::string detail;
    const kvae::Status validated = kvae::validate_attention_input(input, &detail);
    if (!validated.ok()) {
        fail_plan(plan, validated.code == kvae::StatusCode::NoData
                            ? KvApStatus::NoData
                            : KvApStatus::Rejected,
                  validated.reason, plan.allocator);
        seal_plan(plan);
        return plan;
    }

    std::vector<std::string> ids;
    std::set<std::string> id_set;
    for (const std::string & id : request.codec_ids) {
        if (id_set.insert(id).second) {
            ids.push_back(id);
        }
    }
    if (ids.empty()) {
        ids = kv_policy_default_codec_ids();
    }

    std::vector<KvPolicyUnitMetrics> table;
    table.reserve(size_t(input.shape.layers) * input.shape.heads);
    for (uint32_t layer = 0; layer < input.shape.layers; ++layer) {
        for (uint32_t head = 0; head < input.shape.heads; ++head) {
            KvPolicyUnitMetrics unit;
            std::string reason;
            (void)kv_policy_eval_unit(input, layer, head, ids,
                                      request.config.top_k, unit, &reason);
            table.push_back(std::move(unit));
        }
    }

    plan = kv_policy_plan_units(table, input.shape.layers, input.shape.heads,
                                request.constraints, request.config);
    plan.fixture_label = fixture_label_for(input.data_provenance);
    plan.data_provenance = input.data_provenance;
    plan.query_provenance = input.query_provenance;
    plan.target_ratio = request.constraints.global_byte_ratio;
    seal_plan(plan);
    return plan;
}

} // namespace kvap
} // namespace cyber_llama
