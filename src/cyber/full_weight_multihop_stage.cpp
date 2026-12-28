// SPDX-License-Identifier: MIT
// Provenance-Declaration: cyber-llama fork addition (commit 128a487c7, module full_weight_multihop_stage; rights MIT-llama-fork; base LICENSE MIT, NOTICE.cyber.md).
// Origin: standard-engineering (integration adapter composing completed cyber-llama prototypes).
// Clean-room: authored for cyber-llama from published algorithms, standard mathematics, public specifications and concept-level design notes; no third-party or sibling-repository code copied (NOTICE.cyber.md section 2).
// Provenance note: author declaration observed on disk; not an independent legal attestation.
// full_weight_multihop_stage.cpp - production integration adapter composing
// the full-weight multi-hop/loop controller with hop compilation, shard and
// resource planning, weight mobilization, loop-KV shadow invariants, working
// memory and the native reasoning/verification gate.
//
// Purely CLASSICAL CPU, deterministic C++17. SYNTHETIC fixtures only: no real
// weights are loaded here and no live-model quality claim is made.

#include "cyber_llama/full_weight_multihop_stage.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <utility>

namespace cyber_llama {
namespace fwmh {
namespace {

bool finite(double v) { return std::isfinite(v); }

std::string json_escape(const std::string & value) {
    std::string out;
    out.reserve(value.size() + 8);
    for (unsigned char c : value) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    static const char * hex = "0123456789abcdef";
                    out += "\\u00";
                    out.push_back(hex[(c >> 4) & 0xF]);
                    out.push_back(hex[c & 0xF]);
                } else {
                    out.push_back(static_cast<char>(c));
                }
                break;
        }
    }
    return out;
}

std::string fmt_double(double v) {
    if (!std::isfinite(v)) return "null";
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.17g", v);
    return std::string(buf);
}

struct Canon {
    std::string out;
    bool first = true;

    void key(const char * name) {
        if (!first) out += ",";
        first = false;
        out += "\"";
        out += name;
        out += "\":";
    }
    void str(const char * name, const std::string & value) {
        key(name);
        out += "\"" + json_escape(value) + "\"";
    }
    void i64(const char * name, int64_t value) {
        key(name);
        out += std::to_string(value);
    }
    void u64(const char * name, uint64_t value) {
        key(name);
        out += std::to_string(value);
    }
    void boolean(const char * name, bool value) {
        key(name);
        out += value ? "true" : "false";
    }
    void dbl(const char * name, double value) {
        key(name);
        out += fmt_double(value);
    }
    std::string finish() { return "{" + out + "}"; }
};

void seal(StageOutcome & outcome) {
    outcome.canonical_json = canonical_outcome_json(outcome);
    outcome.digest = sha256_hex(outcome.canonical_json);
}

// ---------------------------------------------------------------------------
// Status mapping from each composed module into the stage vocabulary.
// ---------------------------------------------------------------------------

Status from_hop(hop_compiler::Status status) {
    switch (status) {
        case hop_compiler::Status::KvBudgetExceeded:
            return Status::RedKvBudgetExceeded;
        case hop_compiler::Status::InvalidDescriptor:
        case hop_compiler::Status::InvalidWindow:
        case hop_compiler::Status::WindowOverlap:
        case hop_compiler::Status::WindowGap:
        case hop_compiler::Status::HybridStateMismatch:
        case hop_compiler::Status::InvalidHopBudget:
        case hop_compiler::Status::InvalidPolicy:
            return Status::RedInvalidConfig;
        default:
            return hop_compiler::reason_is_nodata(status)
                           ? Status::NoDataMissingHopPlan
                           : Status::RedInvalidConfig;
    }
}

Status from_fwlc(fwlc::Status status) {
    switch (status) {
        case fwlc::Status::NoDataInvalidConfig:
        case fwlc::Status::NoDataInvalidPlan:
            return Status::NoDataInvalidConfig;
        case fwlc::Status::NoDataMissingShard:
            return Status::NoDataMissingShardPlan;
        case fwlc::Status::NoDataMissingWeights:
            return Status::NoDataMissingWeights;
        case fwlc::Status::NoDataBudgetExhausted:
            return Status::NoDataBudgetExhausted;
        case fwlc::Status::NoDataVerifierMissing:
        case fwlc::Status::NoDataVerifierUnavailable:
            return Status::NoDataMissingVerifier;
        case fwlc::Status::NoDataNotConverged:
            return Status::NoDataNotConverged;
        case fwlc::Status::RedVramBudgetExceeded:
            return Status::RedVramBudgetExceeded;
        case fwlc::Status::RedKvBudgetExceeded:
            return Status::RedKvBudgetExceeded;
        case fwlc::Status::RedNonFinite:
            return Status::RedNonFinite;
        case fwlc::Status::RedTamper:
            return Status::RedTamper;
        case fwlc::Status::RedUnsafeCommit:
            return Status::RedUnsafeCommit;
        case fwlc::Status::RedVerifierNotIndependent:
        case fwlc::Status::RedVerifierInvalidScore:
        case fwlc::Status::RedVerifierRejected:
            return Status::RedVerifierRejected;
        default:
            return fwlc::status_nodata(status) ? Status::NoDataInvalidConfig
                                              : Status::RedInvalidConfig;
    }
}

Status from_shard(model_shard_plan::Status status) {
    if (model_shard_plan::status_is_ok(status)) return Status::Ok;
    if (model_shard_plan::status_is_nodata(status)) {
        return Status::NoDataMissingShardPlan;
    }
    if (status == model_shard_plan::Status::RedTransferBudgetExceeded) {
        return Status::RedBudgetExceeded;
    }
    return Status::RedVramBudgetExceeded;
}

Status from_planner(plan::PlannerStatus status) {
    switch (status) {
        case plan::PlannerStatus::Ok:
            return Status::Ok;
        case plan::PlannerStatus::QuietHours:
            return Status::NoDataQuietHours;
        case plan::PlannerStatus::LoopKvBudgetExceeded:
            return Status::RedKvBudgetExceeded;
        case plan::PlannerStatus::MemoryUnknown:
        case plan::PlannerStatus::InsufficientMemory:
        case plan::PlannerStatus::UnsupportedContext:
            return Status::NoDataMissingResourcePlan;
        default:
            return Status::RedInvalidConfig;
    }
}

Status from_mobilize(mobilize::MobilizeStatus status) {
    switch (status) {
        case mobilize::MobilizeStatus::Ok:
            return Status::Ok;
        case mobilize::MobilizeStatus::MetadataInsufficient:
        case mobilize::MobilizeStatus::UnsupportedArchitecture:
            return Status::NoDataMissingMobilization;
        case mobilize::MobilizeStatus::BudgetExceeded:
            return Status::RedVramBudgetExceeded;
        case mobilize::MobilizeStatus::TamperDetected:
            return Status::RedTamper;
        default:
            return Status::RedInvalidConfig;
    }
}

Status from_loop(loopkv::LoopKvStatus status) {
    switch (status) {
        case loopkv::LoopKvStatus::Ok:
            return Status::Ok;
        case loopkv::LoopKvStatus::MissingRow:
        case loopkv::LoopKvStatus::MissingLoop:
            return Status::NoDataLoopKv;
        case loopkv::LoopKvStatus::OverBudget:
        case loopkv::LoopKvStatus::ErrorBudgetUnsatisfiable:
        case loopkv::LoopKvStatus::CapacityExceeded:
            return Status::RedKvBudgetExceeded;
        case loopkv::LoopKvStatus::NotFinalPass:
        case loopkv::LoopKvStatus::AlreadyCommitted:
            return Status::RedUnsafeCommit;
        case loopkv::LoopKvStatus::NonFiniteInput:
            return Status::RedNonFinite;
        case loopkv::LoopKvStatus::DuplicateRow:
        case loopkv::LoopKvStatus::TruncatedWire:
        case loopkv::LoopKvStatus::BadMagic:
        case loopkv::LoopKvStatus::UnsupportedVersion:
        case loopkv::LoopKvStatus::MalformedHeader:
        case loopkv::LoopKvStatus::ChecksumMismatch:
        case loopkv::LoopKvStatus::ShaMismatch:
        case loopkv::LoopKvStatus::MalformedPayload:
        case loopkv::LoopKvStatus::MetadataMismatch:
        case loopkv::LoopKvStatus::LoopIndexMismatch:
        case loopkv::LoopKvStatus::TamperDetected:
        case loopkv::LoopKvStatus::TrailingBytes:
            return Status::RedTamper;
        default:
            return Status::RedInvalidConfig;
    }
}

Status from_working(working_memory::Status status) {
    switch (status) {
        case working_memory::Status::Ok:
            return Status::Ok;
        case working_memory::Status::NoData:
        case working_memory::Status::Missing:
            return Status::NoDataWorkingMemory;
        case working_memory::Status::NonFinite:
            return Status::RedNonFinite;
        case working_memory::Status::BudgetExceeded:
            return Status::RedBudgetExceeded;
        case working_memory::Status::Tampered:
            return Status::RedTamper;
        default:
            return Status::RedInvalidConfig;
    }
}

} // namespace

// ---------------------------------------------------------------------------
// Metadata
// ---------------------------------------------------------------------------

const char * execution_class() noexcept {
    return "classical-cpu-deterministic-synthetic";
}

const char * scope_note() noexcept {
    return "deterministic C++17 CPU integration of hop/shard/resource/"
           "mobilization/loop-KV/working-memory/reasoning prototypes; "
           "SYNTHETIC fixtures, no live-model quality, no quantum claim";
}

// ---------------------------------------------------------------------------
// Typed status
// ---------------------------------------------------------------------------

const char * status_reason(Status status) noexcept {
    switch (status) {
        case Status::Ok: return "OK";
        case Status::NoDataInvalidConfig: return "NODATA:invalid-config";
        case Status::NoDataMissingHopPlan: return "NODATA:missing-hop-plan";
        case Status::NoDataMissingShardPlan: return "NODATA:missing-shard-plan";
        case Status::NoDataMissingResourcePlan:
            return "NODATA:missing-resource-plan";
        case Status::NoDataMissingMobilization:
            return "NODATA:missing-mobilization";
        case Status::NoDataMissingWeights: return "NODATA:missing-weights";
        case Status::NoDataMissingVerifier: return "NODATA:verifier-missing";
        case Status::NoDataBudgetExhausted: return "NODATA:budget-exhausted";
        case Status::NoDataNotConverged: return "NODATA:not-converged";
        case Status::NoDataReasoningGate: return "NODATA:reasoning-gate";
        case Status::NoDataLoopKv: return "NODATA:loop-kv";
        case Status::NoDataWorkingMemory: return "NODATA:working-memory";
        case Status::NoDataQuietHours:
            return "NODATA:local-model-forbidden-quiet-hours";
        case Status::RedInvalidConfig: return "RED:invalid-config";
        case Status::RedVramBudgetExceeded: return "RED:vram-budget-exceeded";
        case Status::RedKvBudgetExceeded: return "RED:kv-budget-exceeded";
        case Status::RedNonFinite: return "RED:non-finite";
        case Status::RedTamper: return "RED:tamper";
        case Status::RedUnsafeCommit: return "RED:unsafe-commit";
        case Status::RedVerifierRejected: return "RED:verifier-rejected";
        case Status::RedReasoningGate: return "RED:reasoning-gate";
        case Status::RedProducerEqualsJudge: return "RED:producer-equals-judge";
        case Status::RedBudgetExceeded: return "RED:budget-exceeded";
    }
    return "RED:unknown-status";
}

bool status_ok(Status status) noexcept { return status == Status::Ok; }

bool status_nodata(Status status) noexcept {
    if (status == Status::Ok) return false;
    return static_cast<int32_t>(status) > -100;
}

bool status_red(Status status) noexcept {
    return static_cast<int32_t>(status) <= -100;
}

// ---------------------------------------------------------------------------
// Canonical outcome
// ---------------------------------------------------------------------------

std::string canonical_outcome_json(const StageOutcome & o) {
    Canon c;
    c.str("schema", "cyber-llama.fwmh.stage-outcome.v1");
    c.str("execution_class", execution_class());
    c.str("status", status_reason(o.status));
    c.str("reason", o.reason);
    c.boolean("ok", o.ok());

    c.str("producer_plane", o.producer_plane);
    c.str("judge_plane", o.judge_plane);
    c.boolean("producer_differs_from_judge", o.producer_differs_from_judge);
    c.u64("seed", o.seed);

    c.boolean("hop_compiled", o.hop_compiled);
    c.boolean("hop_plan_ok", o.hop_plan_ok);
    c.str("hop_plan_reason", o.hop_plan_reason);
    c.str("hop_plan_digest", o.hop_plan_digest);
    c.u64("hop_count", o.hop_count);
    c.boolean("hop_single_fallback", o.hop_single_fallback);
    c.boolean("multi_hop_validated", o.multi_hop_validated);
    c.str("multi_hop_reason", o.multi_hop_reason);
    c.u64("multi_hop_total_kv", o.multi_hop_total_kv);
    c.dbl("multi_hop_kv_ratio", o.multi_hop_kv_ratio);

    c.boolean("shard_planned", o.shard_planned);
    c.boolean("shard_feasible", o.shard_feasible);
    c.str("shard_plan_reason", o.shard_plan_reason);
    c.str("shard_plan_sha256", o.shard_plan_sha256);
    c.u64("shard_resident_bytes", o.shard_resident_bytes);
    c.u64("shard_spill_bytes", o.shard_spill_bytes);
    c.u64("shard_stream_bytes", o.shard_stream_bytes);

    c.boolean("resource_planned", o.resource_planned);
    c.boolean("resource_admitted", o.resource_admitted);
    c.str("resource_reason", o.resource_reason);
    c.u64("resource_cap", o.resource_cap);
    c.u64("resource_reserved_bytes", o.resource_reserved_bytes);
    c.dbl("resource_kv_ratio", o.resource_kv_ratio);

    c.boolean("mobilization_planned", o.mobilization_planned);
    c.str("mobilization_reason", o.mobilization_reason);
    c.str("mobilization_digest", o.mobilization_digest);
    c.u64("mobilization_total_bytes", o.mobilization_total_bytes);
    c.boolean("mobilization_within_budget", o.mobilization_within_budget);
    c.str("mobilization_policy", o.mobilization_policy);

    c.boolean("controller_ran", o.controller_ran);
    c.str("controller_status", fwlc::status_reason(o.controller.status));
    c.str("controller_receipt_sha256", o.controller.receipt_sha256);
    c.str("controller_result_sha256", o.controller.result_sha256);
    c.u64("controller_passes", o.controller.passes_executed);
    c.u64("controller_layer_evals", o.controller.layer_evals);
    c.dbl("controller_kv_ratio", o.controller.kv_ratio);
    c.boolean("controller_committed", o.controller.committed);
    c.u64("controller_commit_pass", o.controller.commit_pass);
    c.u64("controller_post_commit_mutations",
          o.controller.post_commit_mutations);
    c.boolean("controller_verifier_independent",
              o.controller.verifier_independent);

    c.boolean("has_comparison", o.has_comparison);
    c.str("comparison_verdict", o.comparison_verdict);
    c.str("comparison_digest", o.comparison_digest);
    c.str("control_full_sha256", o.comparison.full.receipt_sha256);
    c.str("control_naive_sha256",
          o.comparison.naive_no_mobilization.receipt_sha256);
    c.str("control_no_loop_sha256", o.comparison.no_loop.receipt_sha256);
    c.str("control_single_hop_sha256", o.comparison.single_hop.receipt_sha256);
    c.str("control_no_prefetch_sha256", o.comparison.no_prefetch.receipt_sha256);
    c.str("control_naive_status",
          fwlc::status_reason(o.comparison.naive_no_mobilization.status));
    c.str("control_no_loop_status",
          fwlc::status_reason(o.comparison.no_loop.status));
    c.str("control_single_hop_status",
          fwlc::status_reason(o.comparison.single_hop.status));
    c.boolean("control_naive_fit", o.comparison.naive_fit);
    c.boolean("control_naive_same_quality", o.comparison.naive_same_quality);
    c.boolean("control_vram_peak_saved_vs_naive",
              o.comparison.vram_peak_saved_vs_naive);
    c.boolean("control_latency_saved_vs_naive",
              o.comparison.latency_saved_vs_naive);
    c.boolean("control_full_quality_retained_vs_no_loop",
              o.comparison.full_quality_retained_vs_no_loop);
    c.boolean("control_full_quality_retained_vs_single_hop",
              o.comparison.full_quality_retained_vs_single_hop);
    c.dbl("control_quality_delta_vs_no_loop",
          o.comparison.quality_delta_vs_no_loop);
    c.dbl("control_quality_delta_vs_single_hop",
          o.comparison.quality_delta_vs_single_hop);
    c.boolean("control_deterministic", o.comparison.deterministic_controls);

    c.boolean("loop_kv_exercised", o.loop_kv_exercised);
    c.str("loop_kv_reason", o.loop_kv_reason);
    c.str("loop_kv_receipt_sha256", o.loop_kv_receipt_sha256);
    c.u64("loop_kv_base_bytes", o.loop_kv_base_bytes);
    c.u64("loop_kv_looped_bytes", o.loop_kv_looped_bytes);
    c.dbl("loop_kv_ratio", o.loop_kv_ratio);
    c.boolean("loop_kv_within_budget", o.loop_kv_within_budget);
    c.boolean("loop_kv_committed", o.loop_kv_committed);
    c.u64("loop_kv_committed_loop", o.loop_kv_committed_loop);

    c.boolean("working_memory_exercised", o.working_memory_exercised);
    c.str("working_memory_reason", o.working_memory_reason);
    c.u64("working_memory_id", o.working_memory_id);
    c.str("working_memory_receipt_sha256", o.working_memory_receipt_sha256);
    c.u64("working_memory_slots", o.working_memory_slots);
    c.dbl("working_memory_recon_error", o.working_memory_recon_error);

    c.boolean("reasoning_gated", o.reasoning_gated);
    c.boolean("reasoning_accepted", o.reasoning_accepted);
    c.boolean("reasoning_verified", o.reasoning_verified);
    c.boolean("reasoning_control", o.reasoning_control);
    c.str("reasoning_reason", o.reasoning_reason);
    c.str("reasoning_route", o.reasoning_route);
    c.str("reasoning_receipt_sha256", o.reasoning_receipt_sha256);
    c.str("reasoning_verifier_sha256", o.reasoning_verifier_sha256);

    c.boolean("final_pass_commit", o.final_pass_commit);
    c.u64("commit_pass", o.commit_pass);
    c.u64("passes_executed", o.passes_executed);
    c.boolean("verifier_independent", o.verifier_independent);
    return c.finish();
}

std::string compute_outcome_digest(const StageOutcome & outcome) {
    return sha256_hex(canonical_outcome_json(outcome));
}

bool verify_stage_outcome(const StageOutcome & outcome, std::string * error) {
    auto reject = [&](const char * why) {
        if (error != nullptr) *error = why;
        return false;
    };
    if (outcome.canonical_json.empty() || outcome.digest.empty()) {
        return reject("RED:tamper:receipt-missing");
    }
    if (outcome.ok() && outcome.reason != "OK") {
        return reject("RED:tamper:status-reason");
    }
    if (!outcome.ok() && outcome.reason == "OK") {
        return reject("RED:tamper:status-reason");
    }
    const std::string canonical = canonical_outcome_json(outcome);
    if (canonical != outcome.canonical_json) {
        return reject("RED:tamper:canonical");
    }
    if (sha256_hex(canonical) != outcome.digest) {
        return reject("RED:tamper:digest");
    }
    if (outcome.controller_ran &&
        !outcome.controller.receipt_sha256.empty() &&
        outcome.controller.receipt_sha256 != "none") {
        std::string fwlc_error;
        if (!fwlc::verify_receipt(outcome.controller, &fwlc_error)) {
            return reject("RED:tamper:controller-receipt");
        }
    }
    if (outcome.has_comparison) {
        if (outcome.comparison.digest.empty()) {
            return reject("RED:tamper:comparison-digest");
        }
        if (outcome.comparison_digest != outcome.comparison.digest) {
            return reject("RED:tamper:comparison-binding");
        }
    }
    if (outcome.loop_kv_exercised &&
        outcome.loop_kv_receipt_sha256 != "none" &&
        outcome.loop_kv_receipt_sha256.empty()) {
        return reject("RED:tamper:loop-kv-receipt");
    }
    if (error != nullptr) *error = "OK";
    return true;
}

std::string sha256_hex(const std::string & text) {
    return fwlc::sha256_hex(text);
}

// ---------------------------------------------------------------------------
// Stage execution
// ---------------------------------------------------------------------------

StageOutcome run_stage(const StageRequest & request, const StageHooks & hooks) {
    StageOutcome out;
    out.producer_plane = request.producer_plane;
    out.judge_plane = request.judge_plane;
    out.seed = request.seed;

    auto finish = [&]() -> StageOutcome {
        out.producer_differs_from_judge =
                !out.producer_plane.empty() &&
                out.producer_plane != out.judge_plane;
        seal(out);
        return out;
    };
    auto fail = [&](Status status, const std::string & why) -> StageOutcome {
        out.status = status;
        out.reason = why.empty() ? std::string(status_reason(status)) : why;
        return finish();
    };

    // Producer != judge is a hard invariant, not a best effort.
    if (request.producer_plane.empty() || request.judge_plane.empty() ||
        request.producer_plane == request.judge_plane) {
        return fail(Status::RedProducerEqualsJudge,
                    "RED:producer-equals-judge");
    }

    // --- 1. hop compiler ---------------------------------------------------
    if (request.compile_hops) {
        const hop_compiler::HopPlanReceipt hop = hop_compiler::compile_hop_plan(
                request.hop_descriptor, request.hop_compile);
        out.hop_compiled = true;
        out.hop_plan_ok = hop.ok();
        out.hop_plan_reason = hop.reason;
        out.hop_plan_digest = hop.digest;
        out.hop_count = hop.hop_count;
        out.hop_single_fallback = hop.single_hop_fallback_used;
        if (hop.ok()) {
            if (!hop_compiler::verify_receipt(hop)) {
                return fail(Status::RedTamper, "RED:tamper:hop-plan");
            }
        } else if (hop.single_hop_fallback_used && !request.require_hop_plan) {
            out.hop_single_fallback = true;
        } else {
            return fail(from_hop(hop.status), hop.reason);
        }
    }

    // --- 2. multi-hop schedule / KV validation ------------------------------
    if (request.validate_multi_hop) {
        const multi_hop::Status schedule_status =
                request.multi_hop_schedule.validate();
        out.multi_hop_reason = multi_hop::status_reason(schedule_status);
        if (schedule_status != multi_hop::Status::Ok) {
            return fail(Status::NoDataMissingHopPlan, out.multi_hop_reason);
        }
        const multi_hop::Status kv_status = multi_hop::check_kv_budget(
                request.multi_hop_kv, request.multi_hop_max_ratio);
        out.multi_hop_total_kv = request.multi_hop_kv.total_kv_bytes();
        out.multi_hop_kv_ratio =
                static_cast<double>(request.multi_hop_kv.ratio());
        if (kv_status != multi_hop::Status::Ok) {
            out.multi_hop_reason = multi_hop::status_reason(kv_status);
            if (kv_status == multi_hop::Status::BudgetRefused) {
                return fail(Status::RedKvBudgetExceeded,
                            "RED:kv-budget-exceeded");
            }
            return fail(Status::RedInvalidConfig, out.multi_hop_reason);
        }
        out.multi_hop_validated = true;
        out.multi_hop_reason = "OK";
    }

    // --- 3. shard placement -------------------------------------------------
    if (request.plan_shards) {
        const model_shard_plan::Plan shard =
                model_shard_plan::plan(request.shard_input);
        out.shard_planned = true;
        out.shard_plan_reason = shard.reason;
        out.shard_plan_sha256 = shard.plan_sha256;
        out.shard_feasible = shard.feasible;
        out.shard_resident_bytes = shard.resident_bytes;
        out.shard_spill_bytes = shard.spill_bytes;
        out.shard_stream_bytes = shard.stream_bytes;
        if (!model_shard_plan::status_is_ok(shard.status)) {
            if (request.require_shard_plan) {
                return fail(from_shard(shard.status), shard.reason);
            }
        } else {
            std::string shard_error;
            if (!model_shard_plan::verify_plan(shard, request.shard_input,
                                              &shard_error)) {
                return fail(Status::RedTamper, "RED:tamper:shard-plan");
            }
            if (!shard.feasible && request.require_shard_plan) {
                return fail(Status::RedVramBudgetExceeded,
                            "RED:shard-plan-infeasible");
            }
        }
    }

    // --- 4. resource admission ---------------------------------------------
    if (request.plan_resources) {
        plan::ResourcePlanner planner(request.planner_config);
        out.resource_planned = true;
        if (!planner.config_valid()) {
            return fail(Status::RedInvalidConfig, "RED:planner-config");
        }
        plan::SlotRequest slot = request.slot;
        if (slot.req_id == 0) slot.req_id = 1;
        std::string submit_error;
        const plan::PlannerStatus submitted = planner.submit(slot, &submit_error);
        if (submitted != plan::PlannerStatus::Ok) {
            return fail(Status::RedInvalidConfig,
                        plan::planner_status_reason(submitted));
        }
        const plan::PlannerDecision decision =
                planner.plan_tick(request.memory, request.kv_shape,
                                  request.local_hour);
        out.resource_admitted = decision.admitted;
        out.resource_reason = decision.reason;
        out.resource_cap = decision.effective_parallel_cap;
        out.resource_reserved_bytes = decision.reserved_total_bytes;
        out.resource_kv_ratio = decision.kv_loop_ratio;
        planner.complete(slot.req_id);
        if (!decision.loop_kv_guard_ok) {
            return fail(Status::RedKvBudgetExceeded, decision.reason);
        }
        if (!decision.admitted) {
            Status mapped = from_planner(decision.status);
            if (mapped == Status::Ok) {
                mapped = Status::NoDataMissingResourcePlan;
            }
            return fail(mapped, decision.reason);
        }
    }

    // --- 5. weight mobilization plan --------------------------------------
    if (request.plan_mobilization) {
        const mobilize::MobilizationPlan plan = mobilize::plan_mobilization(
                request.mobility_model, request.mobility_constraints,
                request.mobility_intents);
        out.mobilization_planned = true;
        out.mobilization_reason = plan.reason;
        out.mobilization_digest = plan.digest;
        out.mobilization_total_bytes = plan.total_bytes;
        out.mobilization_within_budget = plan.within_budget;
        if (plan.status != mobilize::MobilizeStatus::Ok) {
            return fail(from_mobilize(plan.status), plan.reason);
        }
        if (!plan.within_budget) {
            return fail(Status::RedVramBudgetExceeded,
                        "RED:vram-budget-exceeded");
        }
        if (!mobilize::verify_plan_digest(plan)) {
            return fail(Status::RedTamper, "RED:tamper:mobilization-plan");
        }
        const mobilize::MobilizationReceipt receipt =
                mobilize::make_receipt(plan);
        if (!mobilize::verify_receipt_digest(receipt)) {
            return fail(Status::RedTamper,
                        "RED:tamper:mobilization-receipt");
        }
    }

    // --- 6. full-weight loop controller ------------------------------------
    fwlc::Request controller_request = request.controller;
    fwlc::Config controller_config = request.controller_config;
    if (hooks.controller_verifier != nullptr) {
        controller_request.verifier = hooks.controller_verifier;
        controller_request.verifier_ctx = hooks.controller_verifier_ctx;
    }
    if (request.no_mobilization_control) {
        controller_config.policy = fwlc::MobilizationPolicy::EagerAllResident;
    }
    out.mobilization_policy =
            fwlc::mobilization_policy_name(controller_config.policy);
    if (request.require_controller_verifier) {
        controller_config.halt.require_verifier = true;
    }
    {
        std::string config_error;
        if (!fwlc::validate_config(controller_config, &config_error)) {
            return fail(Status::RedInvalidConfig, config_error);
        }
    }
    out.controller_ran = true;    if (request.run_controls) {
        out.comparison = fwlc::run_comparison(controller_request,
                                             controller_config);
        out.has_comparison = true;
        out.comparison_verdict = out.comparison.verdict;
        out.comparison_digest = out.comparison.digest;
        out.controller = out.comparison.full;
    } else {
        out.controller = fwlc::run(controller_request, controller_config);
    }
    if (out.controller.status != fwlc::Status::Ok) {
        return fail(from_fwlc(out.controller.status),
                    fwlc::status_reason(out.controller.status));
    }
    {
        std::string receipt_error;
        if (!fwlc::verify_receipt(out.controller, controller_request,
                                  controller_config, &receipt_error)) {
            return fail(Status::RedTamper,
                        receipt_error.empty() ? "RED:tamper:controller-receipt"
                                              : receipt_error);
        }
    }
    if (request.require_final_pass_commit) {
        if (!out.controller.committed) {
            return fail(Status::RedUnsafeCommit, "RED:unsafe-commit:not-committed");
        }
        if (out.controller.commit_pass + 1u !=
            out.controller.passes_executed) {
            return fail(Status::RedUnsafeCommit,
                        "RED:unsafe-commit:not-final-pass");
        }
        if (out.controller.post_commit_mutations != 0u) {
            return fail(Status::RedUnsafeCommit,
                        "RED:unsafe-commit:post-commit-mutation");
        }
    }
    out.final_pass_commit = out.controller.committed;
    out.commit_pass = out.controller.commit_pass;
    out.passes_executed = out.controller.passes_executed;
    out.verifier_independent = out.controller.verifier_independent;
    if (controller_request.verifier != nullptr &&
        !out.controller.verifier_independent) {
        return fail(Status::RedVerifierRejected,
                    "RED:verifier-not-independent");
    }
    if (out.has_comparison) {
        const fwlc::RunReceipt * controls[] = {
                &out.comparison.naive_no_mobilization,
                &out.comparison.no_loop,
                &out.comparison.single_hop,
                &out.comparison.no_prefetch,
        };
        for (const fwlc::RunReceipt * receipt : controls) {
            std::string control_error;
            if (!fwlc::verify_receipt(*receipt, &control_error)) {
                return fail(Status::RedTamper,
                            "RED:tamper:control-receipt");
            }
        }
    }

    // --- 7. loop KV shadow bus (final-pass-only commit) --------------------
    if (request.exercise_loop_kv) {
        std::string config_reason;
        if (!loopkv::loop_kv_config_valid(request.loop_kv_config,
                                         &config_reason)) {
            return fail(Status::RedInvalidConfig, config_reason);
        }
        loopkv::LoopKvMemoryBus bus;
        loopkv::LoopKvStatus st = bus.configure(request.loop_kv_config);
        out.loop_kv_exercised = true;
        if (st != loopkv::LoopKvStatus::Ok) {
            out.loop_kv_reason = bus.last_status_reason();
            return fail(from_loop(st), out.loop_kv_reason);
        }
        if (request.loop_kv_base_rows.empty()) {
            return fail(Status::NoDataLoopKv, "NODATA:loop-kv-base-absent");
        }
        st = bus.ingest_base(request.loop_kv_base_rows.data(),
                             request.loop_kv_base_rows.size());
        if (st != loopkv::LoopKvStatus::Ok) {
            out.loop_kv_reason = bus.last_status_reason();
            return fail(from_loop(st), out.loop_kv_reason);
        }
        const uint32_t loops = std::max<uint32_t>(1u,
                                                  request.loop_kv_config.n_loops);
        for (uint32_t pass = 1; pass < loops; ++pass) {
            const size_t index = static_cast<size_t>(pass);
            if (index >= request.loop_kv_pass_rows.size() ||
                request.loop_kv_pass_rows[index].empty()) {
                return fail(Status::NoDataLoopKv,
                            "NODATA:loop-kv-pass-absent:" +
                                    std::to_string(pass));
            }
            const std::vector<loopkv::LoopKvRowInput> & rows =
                    request.loop_kv_pass_rows[index];
            st = bus.ingest_loop_pass(rows.data(), rows.size(), pass);
            if (st != loopkv::LoopKvStatus::Ok) {
                out.loop_kv_reason = bus.last_status_reason();
                return fail(from_loop(st), out.loop_kv_reason);
            }
        }
        loopkv::LoopKvStats stats = bus.stats();
        out.loop_kv_base_bytes = stats.kv_bytes_base;
        out.loop_kv_looped_bytes = stats.kv_bytes_looped;
        out.loop_kv_ratio = stats.ratio;
        out.loop_kv_within_budget = stats.within_budget;
        if (!stats.within_budget) {
            return fail(Status::RedKvBudgetExceeded,
                        "RED:kv-budget-exceeded");
        }
        if (loops > 1) {
            st = bus.commit_final_pass(loops - 1u);
            if (st != loopkv::LoopKvStatus::Ok) {
                out.loop_kv_reason = bus.last_status_reason();
                return fail(from_loop(st), out.loop_kv_reason);
            }
        }
        out.loop_kv_committed = bus.is_committed();
        out.loop_kv_committed_loop = bus.committed_loop();
        if (loops > 1 && !out.loop_kv_committed) {
            return fail(Status::RedUnsafeCommit,
                        "RED:unsafe-commit:loop-kv-not-committed");
        }
        std::vector<uint8_t> wire;
        st = bus.serialize(wire);
        if (st != loopkv::LoopKvStatus::Ok) {
            out.loop_kv_reason = bus.last_status_reason();
            return fail(from_loop(st), out.loop_kv_reason);
        }
        const loopkv::LoopKvReceipt receipt = loopkv::loop_kv_receipt(
                wire, bus.stats());
        if (receipt.canonical != loopkv::loop_kv_receipt_canonical(receipt) ||
            receipt.receipt_sha256 != sha256_hex(receipt.canonical)) {
            return fail(Status::RedTamper, "RED:tamper:loop-kv-receipt");
        }
        if (!wire.empty() &&
            receipt.wire_sha256 !=
                    fwlc::sha256_hex(wire.data(), wire.size())) {
            return fail(Status::RedTamper, "RED:tamper:loop-kv-wire");
        }
        out.loop_kv_receipt_sha256 = receipt.receipt_sha256;
        out.loop_kv_reason = "OK";
    }

    // --- 8. working memory carry ------------------------------------------
    if (request.exercise_working_memory) {
        working_memory::WorkingMemory memory;
        working_memory::StatusInfo st = memory.init(
                request.working_memory_config);
        out.working_memory_exercised = true;
        if (!st.ok()) {
            out.working_memory_reason = st.reason;
            return fail(from_working(st.status), st.reason);
        }
        if (request.working_memory_state.latent.empty()) {
            return fail(Status::NoDataWorkingMemory,
                        "NODATA:working-memory-latent-absent");
        }
        working_memory::AdmitResult admitted;
        st = memory.admit(request.working_memory_state, &admitted);
        if (!st.ok()) {
            out.working_memory_reason = st.reason;
            return fail(from_working(st.status), st.reason);
        }
        out.working_memory_id = admitted.id;
        working_memory::Query query;
        query.latent = request.working_memory_state.latent;
        query.top_k = 1;
        const working_memory::QueryResult hits = memory.query(query);
        if (!hits.status.ok() || hits.hits.empty()) {
            out.working_memory_reason = hits.status.reason;
            return fail(Status::NoDataWorkingMemory,
                        hits.status.reason.empty()
                                ? "NODATA:working-memory-query"
                                : hits.status.reason);
        }
        const working_memory::ReconstructResult reconstructed =
                memory.reconstruct(admitted.id);
        if (!reconstructed.status.ok()) {
            out.working_memory_reason = reconstructed.status.reason;
            return fail(from_working(reconstructed.status.status),
                        reconstructed.status.reason);
        }
        out.working_memory_recon_error = reconstructed.relative_recon_error;
        const working_memory::StatusInfo integrity = memory.verify_integrity();
        if (!integrity.ok()) {
            out.working_memory_reason = integrity.reason;
            return fail(from_working(integrity.status), integrity.reason);
        }
        const std::string snapshot = memory.serialize_state();
        working_memory::WorkingMemory restored;
        const working_memory::StatusInfo load =
                restored.deserialize_state(snapshot);
        if (!load.ok() ||
            restored.receipt_sha256() != memory.receipt_sha256()) {
            return fail(Status::RedTamper,
                        "RED:tamper:working-memory-snapshot");
        }
        out.working_memory_receipt_sha256 = memory.receipt_sha256();
        out.working_memory_slots = static_cast<uint32_t>(memory.slot_count());
        out.working_memory_reason = "OK";
    }

    // --- 9. native reasoning / verification gate ---------------------------
    if (request.require_reasoning_gate) {
        server_reasoning::Response reasoned;
        if (hooks.reasoning_runner) {
            reasoned = hooks.reasoning_runner(request.reasoning_request,
                                              request.reasoning_config);
        } else {
            reasoned = server_reasoning::run_request(request.reasoning_request,
                                                     request.reasoning_config);
        }
        out.reasoning_gated = true;
        out.reasoning_control = reasoned.control_arm;
        out.reasoning_reason = reasoned.reason;
        out.reasoning_route = reasoned.mode_name;
        out.reasoning_receipt_sha256 = reasoned.receipt_sha256;
        out.reasoning_verifier_sha256 = reasoned.verifier_sha256;
        std::string verify_error;
        if (!server_reasoning::verify_response_receipt(reasoned,
                                                       &verify_error)) {
            return fail(Status::RedTamper,
                        verify_error.empty()
                                ? "RED:tamper:reasoning-receipt"
                                : verify_error);
        }
        out.reasoning_verified = reasoned.verified;
        if (request.reasoning_is_control) {
            if (!reasoned.control_arm) {
                return fail(Status::RedReasoningGate,
                            "RED:reasoning-gate-not-control");
            }
            out.reasoning_accepted = false;
        } else {
            if (reasoned.control_arm) {
                return fail(Status::RedReasoningGate,
                            "RED:reasoning-gate-control-arm");
            }
            if (!reasoned.accepted_for_server()) {
                return fail(reasoned.is_nodata()
                                    ? Status::NoDataReasoningGate
                                    : Status::RedReasoningGate,
                            reasoned.reason);
            }
            out.reasoning_accepted = true;
        }
    }

    out.status = Status::Ok;
    out.reason = "OK";
    return finish();
}

} // namespace fwmh
} // namespace cyber_llama
