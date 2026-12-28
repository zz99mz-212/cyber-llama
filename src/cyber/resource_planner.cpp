#include "cyber_llama/resource_planner.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>

namespace cyber_llama {
namespace plan {

namespace {

uint64_t sat_mul(uint64_t a, uint64_t b) noexcept {
    if (a == 0u || b == 0u) {
        return 0u;
    }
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

uint32_t round_down_pow2_cap(uint64_t slots, uint32_t max_cap) noexcept {
    const uint64_t bounded = std::min<uint64_t>(slots, static_cast<uint64_t>(max_cap));
    if (bounded >= 8u) return 8u;
    if (bounded >= 4u) return 4u;
    if (bounded >= 2u) return 2u;
    if (bounded >= 1u) return 1u;
    return 0u;
}

bool is_quiet_hour(const PlannerConfig & cfg, uint32_t hour) noexcept {
    const uint32_t h = hour % 24u;
    const uint32_t s = cfg.quiet_start_hour % 24u;
    const uint32_t e = cfg.quiet_end_hour % 24u;
    if (s == e) {
        return false;
    }
    if (s < e) {
        return h >= s && h < e;
    }
    return h >= s || h < e;
}

} // namespace

const char * planner_status_reason(PlannerStatus status) noexcept {
    switch (status) {
        case PlannerStatus::Ok: return "OK";
        case PlannerStatus::InvalidRequest: return "NODATA:invalid-request";
        case PlannerStatus::InvalidConfig: return "NODATA:invalid-config";
        case PlannerStatus::InvalidMemorySnapshot: return "NODATA:invalid-memory-snapshot";
        case PlannerStatus::MemoryUnknown: return "NODATA:memory-unknown";
        case PlannerStatus::InsufficientMemory: return "NODATA:vram-budget-exceeded";
        case PlannerStatus::QuietHours: return "NODATA:local-model-forbidden-quiet-hours";
        case PlannerStatus::LoopKvBudgetExceeded: return "NODATA:loop-kv-budget-exceeded";
        case PlannerStatus::InvalidShape: return "NODATA:invalid-kv-shape";
        case PlannerStatus::DuplicateRequest: return "NODATA:duplicate-request";
        case PlannerStatus::UnsupportedContext: return "NODATA:unsupported-context";
    }
    return "NODATA:unknown-planner-status";
}

PlannerStatus validate_planner_config(const PlannerConfig & cfg, std::string * reason) noexcept {
    auto bad = [&](PlannerStatus st, const char * r) {
        if (reason) *reason = r;
        return st;
    };
    if (cfg.max_parallel_slots < 1u || cfg.max_parallel_slots > 8u) {
        return bad(PlannerStatus::InvalidConfig, "NODATA:invalid-max-parallel-slots");
    }
    if (!std::isfinite(cfg.vram_usable_fraction) ||
        cfg.vram_usable_fraction <= 0.0 || cfg.vram_usable_fraction > 1.0) {
        return bad(PlannerStatus::InvalidConfig, "NODATA:invalid-vram-usable-fraction");
    }
    if (cfg.reference_context_tokens == 0u) {
        return bad(PlannerStatus::InvalidConfig, "NODATA:invalid-reference-context");
    }
    if (cfg.reference_loops < 1u || cfg.reference_loops > 8u) {
        return bad(PlannerStatus::InvalidConfig, "NODATA:invalid-reference-loops");
    }
    if (cfg.quiet_start_hour >= 24u || cfg.quiet_end_hour >= 24u) {
        return bad(PlannerStatus::InvalidConfig, "NODATA:invalid-quiet-hours");
    }
    if (!std::isfinite(cfg.max_loop_kv_ratio) || cfg.max_loop_kv_ratio <= 0.0) {
        return bad(PlannerStatus::InvalidConfig, "NODATA:invalid-max-loop-kv-ratio");
    }
    if (!std::isfinite(cfg.adaptive_ema_alpha) ||
        cfg.adaptive_ema_alpha <= 0.0 || cfg.adaptive_ema_alpha > 1.0) {
        return bad(PlannerStatus::InvalidConfig, "NODATA:invalid-adaptive-ema-alpha");
    }
    if (reason) *reason = "OK";
    return PlannerStatus::Ok;
}

PlannerStatus validate_kv_shape(const KvShape & shape, std::string * reason) noexcept {
    auto bad = [&](const char * r) {
        if (reason) *reason = r;
        return PlannerStatus::InvalidShape;
    };
    if (shape.n_layers == 0u || shape.n_layers > 1024u) {
        return bad("NODATA:invalid-kv-layers");
    }
    if (shape.n_kv_heads == 0u || shape.n_kv_heads > 512u) {
        return bad("NODATA:invalid-kv-heads");
    }
    if (shape.head_dim == 0u || shape.head_dim > 4096u) {
        return bad("NODATA:invalid-kv-head-dim");
    }
    if (shape.kv_element_bits != 4u && shape.kv_element_bits != 8u &&
        shape.kv_element_bits != 16u && shape.kv_element_bits != 32u) {
        return bad("NODATA:invalid-kv-element-bits");
    }
    if (shape.max_context_tokens == 0u) {
        return bad("NODATA:invalid-kv-max-context");
    }
    if (shape.loopable_layers > shape.n_layers) {
        return bad("NODATA:invalid-loopable-layers");
    }
    if (shape.kv_shared_policy == dynarch::KvSharedPolicy::Unknown) {
        return bad("NODATA:invalid-kv-shared-policy");
    }
    if (reason) *reason = "OK";
    return PlannerStatus::Ok;
}

KvShape kv_shape_from_descriptor(
        const dynarch::ArchDescriptor & desc,
        uint32_t kv_element_bits,
        uint32_t context_override) noexcept {
    KvShape s;
    s.n_layers = desc.n_layers;
    s.n_kv_heads = desc.n_kv_heads;
    s.head_dim = (desc.n_heads > 0u) ? (desc.d_model / desc.n_heads) : 0u;
    s.kv_element_bits = kv_element_bits;
    s.max_context_tokens = context_override > 0u ? context_override : desc.context_length;
    uint32_t count = 0u;
    for (const auto & r : desc.loopable_ranges) {
        if (r.end > r.begin) {
            count += r.end - r.begin;
        }
    }
    s.loopable_layers = std::min(count, desc.n_layers);
    s.kv_shared_policy = desc.kv_shared_policy == dynarch::KvSharedPolicy::Unknown
        ? dynarch::KvSharedPolicy::Separate
        : desc.kv_shared_policy;
    s.hop_supported = desc.hop_support;
    return s;
}

KvEstimate compute_kv_estimate(
        const KvShape & shape,
        uint32_t n_loops,
        const PlannerConfig & cfg) {
    KvEstimate e;
    e.loops = n_loops;
    if (validate_planner_config(cfg, nullptr) != PlannerStatus::Ok) {
        e.status = PlannerStatus::InvalidConfig;
        e.reason = planner_status_reason(e.status);
        return e;
    }
    std::string shape_reason;
    if (validate_kv_shape(shape, &shape_reason) != PlannerStatus::Ok) {
        e.status = PlannerStatus::InvalidShape;
        e.reason = shape_reason;
        return e;
    }
    if (n_loops < 1u || n_loops > 8u) {
        e.status = PlannerStatus::InvalidRequest;
        e.reason = "NODATA:invalid-loop-count";
        return e;
    }

    const uint64_t layer_bits = sat_mul(
            sat_mul(sat_mul(2u, shape.n_kv_heads), shape.head_dim),
            shape.kv_element_bits);
    const uint64_t layer_bytes = (layer_bits + 7u) / 8u;
    const uint64_t base = sat_mul(layer_bytes, shape.n_layers);

    uint64_t looped = base;
    if (n_loops > 1u && shape.kv_shared_policy != dynarch::KvSharedPolicy::Shared) {
        const uint32_t loop_layers = shape.loopable_layers > 0u
            ? std::min(shape.loopable_layers, shape.n_layers)
            : shape.n_layers;
        const uint64_t extra = sat_mul(sat_mul(layer_bytes, loop_layers), n_loops - 1u);
        looped = sat_add(base, extra);
    }

    e.base_bytes_per_token = base;
    e.looped_bytes_per_token = looped;
    e.loop_ratio = (base == 0u) ? 1.0
        : static_cast<double>(static_cast<long double>(looped) / static_cast<long double>(base));
    const long double lhs = static_cast<long double>(looped);
    const long double rhs = static_cast<long double>(base) *
            static_cast<long double>(cfg.max_loop_kv_ratio);
    const bool within = (base > 0u) && (lhs <= rhs);
    e.loop_guard_ok = within;
    if (!within) {
        if (!cfg.allow_experimental_loop_kv) {
            e.status = PlannerStatus::LoopKvBudgetExceeded;
            e.reason = planner_status_reason(PlannerStatus::LoopKvBudgetExceeded);
            return e;
        }
        e.experimental_loop_kv = true;
        e.status = PlannerStatus::Ok;
        e.reason = "OK:experimental-loop-kv";
        return e;
    }
    e.status = PlannerStatus::Ok;
    e.reason = "OK";
    return e;
}

MemoryBreakdown compute_usable_memory(
        const MemorySnapshot & mem,
        const PlannerConfig & cfg) {
    MemoryBreakdown mb;
    std::string cfg_reason;
    if (validate_planner_config(cfg, &cfg_reason) != PlannerStatus::Ok) {
        mb.status = PlannerStatus::InvalidConfig;
        mb.reason = cfg_reason;
        return mb;
    }
    if (!mem.known) {
        mb.status = PlannerStatus::MemoryUnknown;
        mb.reason = planner_status_reason(PlannerStatus::MemoryUnknown);
        return mb;
    }
    if (mem.vram_total_bytes > 0u && mem.vram_free_bytes > mem.vram_total_bytes) {
        mb.status = PlannerStatus::InvalidMemorySnapshot;
        mb.reason = planner_status_reason(PlannerStatus::InvalidMemorySnapshot);
        return mb;
    }

    const long double scaled = static_cast<long double>(mem.vram_free_bytes) *
            static_cast<long double>(cfg.vram_usable_fraction);
    const uint64_t by_fraction = (scaled >= static_cast<long double>(mem.vram_free_bytes))
        ? mem.vram_free_bytes
        : static_cast<uint64_t>(scaled);
    const uint64_t by_headroom = (mem.vram_free_bytes > cfg.vram_headroom_bytes)
        ? (mem.vram_free_bytes - cfg.vram_headroom_bytes)
        : 0u;
    const uint64_t usable = std::min(by_fraction, by_headroom);

    mb.usable_by_fraction_bytes = by_fraction;
    mb.usable_by_headroom_bytes = by_headroom;
    mb.usable_vram_bytes = usable;
    mb.weights_bytes = mem.model_weights_bytes;
    mb.scratch_bytes_per_slot = cfg.compute_scratch_bytes_per_slot;
    mb.weights_fit = (usable > mem.model_weights_bytes);
    mb.available_for_kv_bytes = mb.weights_fit ? (usable - mem.model_weights_bytes) : 0u;
    mb.status = PlannerStatus::Ok;
    mb.reason = "OK";
    return mb;
}

ParallelCapEstimate estimate_parallel_cap(
        const PlannerConfig & cfg,
        const MemorySnapshot & mem,
        const KvShape & shape,
        uint32_t reference_context_tokens,
        uint32_t n_loops,
        uint32_t suggested_max_slots) {
    ParallelCapEstimate out;
    std::string reason;
    if (validate_planner_config(cfg, &reason) != PlannerStatus::Ok) {
        out.status = PlannerStatus::InvalidConfig;
        out.reason = reason;
        return out;
    }
    if (validate_kv_shape(shape, &reason) != PlannerStatus::Ok) {
        out.status = PlannerStatus::InvalidShape;
        out.reason = reason;
        return out;
    }
    out.memory = compute_usable_memory(mem, cfg);
    if (out.memory.status != PlannerStatus::Ok) {
        out.status = out.memory.status;
        out.reason = out.memory.reason;
        return out;
    }
    const uint32_t loops = (n_loops == 0u) ? cfg.reference_loops : n_loops;
    out.kv = compute_kv_estimate(shape, loops, cfg);
    if (out.kv.status != PlannerStatus::Ok) {
        out.status = out.kv.status;
        out.reason = out.kv.reason;
        return out;
    }
    const uint32_t ref_ctx = (reference_context_tokens > 0u)
        ? reference_context_tokens : cfg.reference_context_tokens;
    out.slot_cost_bytes = sat_add(
            sat_mul(out.kv.looped_bytes_per_token, ref_ctx),
            cfg.compute_scratch_bytes_per_slot);

    uint32_t max_slots = cfg.max_parallel_slots;
    if (suggested_max_slots > 0u && suggested_max_slots < max_slots) {
        max_slots = suggested_max_slots;
    }
    max_slots = std::min(std::max(max_slots, 1u), 8u);
    out.effective_max_slots = max_slots;

    if (out.slot_cost_bytes == 0u ||
        !out.memory.weights_fit ||
        out.memory.available_for_kv_bytes < out.slot_cost_bytes) {
        out.cap = 0u;
        out.status = PlannerStatus::InsufficientMemory;
        out.reason = planner_status_reason(PlannerStatus::InsufficientMemory);
        return out;
    }
    const uint64_t fit = out.memory.available_for_kv_bytes / out.slot_cost_bytes;
    out.cap = round_down_pow2_cap(fit, max_slots);
    if (out.cap == 0u) {
        out.status = PlannerStatus::InsufficientMemory;
        out.reason = planner_status_reason(PlannerStatus::InsufficientMemory);
        return out;
    }
    out.status = PlannerStatus::Ok;
    out.reason = "OK";
    return out;
}

ResourcePlanner::ResourcePlanner(PlannerConfig cfg)
    : cfg_(cfg) {
    config_valid_ = (validate_planner_config(cfg_, nullptr) == PlannerStatus::Ok);
}

PlannerStatus ResourcePlanner::submit(const SlotRequest & req, std::string * err) {
    auto fail = [&](PlannerStatus st, const char * r) {
        if (err) *err = r;
        return st;
    };
    if (req.req_id == 0u) {
        return fail(PlannerStatus::InvalidRequest, "NODATA:invalid-req-id");
    }
    if (req.context_tokens == 0u) {
        return fail(PlannerStatus::InvalidRequest, "NODATA:invalid-context-tokens");
    }
    if (req.n_loops < 1u || req.n_loops > 8u) {
        return fail(PlannerStatus::InvalidRequest, "NODATA:invalid-loop-count");
    }
    for (const auto & e : entries_) {
        if (e.req.req_id == req.req_id) {
            return fail(PlannerStatus::DuplicateRequest, "NODATA:duplicate-request");
        }
    }
    Entry e;
    e.req = req;
    entries_.push_back(std::move(e));
    if (err) *err = "OK";
    return PlannerStatus::Ok;
}

bool ResourcePlanner::complete(uint64_t req_id) {
    for (size_t i = 0; i < entries_.size(); ++i) {
        if (entries_[i].req.req_id == req_id) {
            entries_.erase(entries_.begin() + static_cast<std::ptrdiff_t>(i));
            telemetry_.active_slots = static_cast<uint32_t>(active_count());
            telemetry_.queued_slots = static_cast<uint32_t>(entries_.size());
            return true;
        }
    }
    return false;
}

bool ResourcePlanner::cancel(uint64_t req_id) {
    return complete(req_id);
}

size_t ResourcePlanner::pending_count() const noexcept {
    return entries_.size();
}

size_t ResourcePlanner::active_count() const noexcept {
    size_t n = 0;
    for (const auto & e : entries_) {
        if (e.active) ++n;
    }
    return n;
}

void ResourcePlanner::reclaim_all(PlannerDecision & d) {
    std::vector<uint64_t> ids;
    uint64_t bytes = 0;
    for (auto & e : entries_) {
        if (e.active) {
            ids.push_back(e.req.req_id);
            bytes = sat_add(bytes, e.reserved_total);
        }
        e.active = false;
        e.reserved_kv = 0;
        e.reserved_scratch = 0;
        e.reserved_total = 0;
    }
    std::sort(ids.begin(), ids.end());
    d.reclaimed_ids = std::move(ids);
    d.reclaimed_bytes = bytes;
    d.slots_reserved = 0;
    d.reserved_kv_bytes = 0;
    d.reserved_scratch_bytes = 0;
    d.reserved_total_bytes = 0;
    d.remaining_kv_budget_bytes = 0;
}

uint32_t ResourcePlanner::effective_max_slots() const noexcept {
    uint32_t m = cfg_.max_parallel_slots;
    if (adaptive_.suggested_parallel_slots > 0u &&
        adaptive_.suggested_parallel_slots < m) {
        m = adaptive_.suggested_parallel_slots;
    }
    return std::min(std::max(m, 1u), 8u);
}

void ResourcePlanner::sanitize_config_after_hook(const PlannerConfig & prev) {
    if (cfg_.max_parallel_slots < 1u || cfg_.max_parallel_slots > 8u) {
        cfg_.max_parallel_slots = prev.max_parallel_slots;
    }
    if (!std::isfinite(cfg_.vram_usable_fraction) ||
        cfg_.vram_usable_fraction <= 0.0 || cfg_.vram_usable_fraction > 1.0) {
        cfg_.vram_usable_fraction = prev.vram_usable_fraction;
    }
    if (cfg_.reference_context_tokens == 0u) {
        cfg_.reference_context_tokens = prev.reference_context_tokens;
    }
    if (cfg_.reference_loops < 1u || cfg_.reference_loops > 8u) {
        cfg_.reference_loops = prev.reference_loops;
    }
    cfg_.quiet_start_hour = cfg_.quiet_start_hour % 24u;
    cfg_.quiet_end_hour = cfg_.quiet_end_hour % 24u;
    if (!std::isfinite(cfg_.max_loop_kv_ratio) || cfg_.max_loop_kv_ratio <= 0.0) {
        cfg_.max_loop_kv_ratio = prev.max_loop_kv_ratio;
    }
    if (!std::isfinite(cfg_.adaptive_ema_alpha) ||
        cfg_.adaptive_ema_alpha <= 0.0 || cfg_.adaptive_ema_alpha > 1.0) {
        cfg_.adaptive_ema_alpha = prev.adaptive_ema_alpha;
    }
    if (adaptive_.suggested_parallel_slots > 8u) {
        adaptive_.suggested_parallel_slots = 8u;
    }
    config_valid_ = (validate_planner_config(cfg_, nullptr) == PlannerStatus::Ok);
}

void ResourcePlanner::record_runtime_sample(const RuntimeSample & sample) {
    ++telemetry_.telemetry_samples;
    const PlannerConfig prev = cfg_;
    if (!sample.known) {
        adaptive_.memory_unknown = true;
    } else {
        const uint64_t denom = sample.usable_vram_bytes > 0u
            ? sample.usable_vram_bytes : sample.vram_free_bytes;
        double fraction = 0.0;
        if (denom > 0u) {
            fraction = static_cast<double>(sample.reserved_bytes) /
                    static_cast<double>(denom);
            fraction = std::min(std::max(fraction, 0.0), 1.0);
        }
        double alpha = cfg_.adaptive_ema_alpha;
        if (!std::isfinite(alpha) || alpha <= 0.0 || alpha > 1.0) {
            alpha = 0.2;
        }
        if (adaptive_.samples == 0u) {
            adaptive_.ema_used_fraction = fraction;
        } else {
            adaptive_.ema_used_fraction =
                    alpha * fraction + (1.0 - alpha) * adaptive_.ema_used_fraction;
        }
        adaptive_.ema_pressure = adaptive_.ema_used_fraction;
        ++adaptive_.samples;
        adaptive_.memory_unknown = false;
    }
    if (hook_) {
        ++adaptive_.hook_invocations;
        hook_(sample, adaptive_, cfg_);
    }
    sanitize_config_after_hook(prev);
}

void ResourcePlanner::set_adaptive_tuning_hook(AdaptiveTuningHook hook) {
    hook_ = std::move(hook);
}

PlannerDecision ResourcePlanner::plan_tick(
        const MemorySnapshot & mem,
        const KvShape & shape,
        uint32_t local_hour) {
    PlannerDecision d;
    ++telemetry_.ticks_planned;
    d.local_hour = local_hour % 24u;
    d.max_parallel_slots = cfg_.max_parallel_slots;
    d.quiet_hours = is_quiet_hour(cfg_, local_hour);
    if (d.quiet_hours) {
        if (cfg_.force_allow_quiet_hours) {
            d.quiet_override_used = true;
            d.override_reason = "OK:sleep-window-override";
        } else if (cfg_.dev_mode) {
            d.quiet_override_used = true;
            d.override_reason = "OK:dev-mode";
        }
    }

    auto record_cap = [&](uint32_t cap) {
        switch (cap) {
            case 8u: ++telemetry_.ticks_cap_8; break;
            case 4u: ++telemetry_.ticks_cap_4; break;
            case 2u: ++telemetry_.ticks_cap_2; break;
            case 1u: ++telemetry_.ticks_cap_1; break;
            case 0u: ++telemetry_.ticks_cap_0; break;
            default: break;
        }
        if (cap != telemetry_.last_cap) {
            ++telemetry_.cap_transitions;
            telemetry_.last_cap = cap;
        }
    };

    auto fill_queued = [&](PlannerDecision & dd) {
        std::vector<uint64_t> q;
        q.reserve(entries_.size());
        for (const auto & e : entries_) {
            q.push_back(e.req.req_id);
        }
        std::sort(q.begin(), q.end());
        dd.queued_ids = std::move(q);
    };

    auto finish_refusal = [&](PlannerDecision & dd, PlannerStatus st,
                              const std::string & reason, uint32_t cap) {
        dd.status = st;
        dd.reason = reason;
        dd.admitted = false;
        dd.effective_parallel_cap = cap;
        reclaim_all(dd);
        fill_queued(dd);
        telemetry_.total_reclaims += dd.reclaimed_ids.size();
        telemetry_.total_reclaimed_bytes = sat_add(
                telemetry_.total_reclaimed_bytes, dd.reclaimed_bytes);
        telemetry_.last_reserved_bytes = 0;
        telemetry_.active_slots = 0;
        telemetry_.queued_slots = static_cast<uint32_t>(entries_.size());
        record_cap(cap);
    };

    if (!config_valid_) {
        ++telemetry_.ticks_refused_invalid;
        finish_refusal(d, PlannerStatus::InvalidConfig,
                       planner_status_reason(PlannerStatus::InvalidConfig), 0u);
        return d;
    }

    // Fail-closed quiet-hours gate precedes every allocation.
    if (d.quiet_hours && !d.quiet_override_used) {
        ++telemetry_.ticks_refused_quiet_hours;
        finish_refusal(d, PlannerStatus::QuietHours,
                       planner_status_reason(PlannerStatus::QuietHours), 0u);
        return d;
    }

    std::string shape_reason;
    if (validate_kv_shape(shape, &shape_reason) != PlannerStatus::Ok) {
        ++telemetry_.ticks_refused_invalid;
        finish_refusal(d, PlannerStatus::InvalidShape, shape_reason, 0u);
        return d;
    }

    const MemoryBreakdown mb = compute_usable_memory(mem, cfg_);
    d.usable_vram_bytes = mb.usable_vram_bytes;
    d.weights_bytes = mb.weights_bytes;
    d.available_for_kv_bytes = mb.available_for_kv_bytes;
    if (mb.status != PlannerStatus::Ok) {
        if (mb.status == PlannerStatus::MemoryUnknown) {
            ++telemetry_.ticks_refused_unknown_memory;
        } else {
            ++telemetry_.ticks_refused_invalid;
        }
        finish_refusal(d, mb.status, mb.reason, 0u);
        return d;
    }

    uint32_t tick_loops = cfg_.reference_loops;
    for (const auto & e : entries_) {
        if (e.req.n_loops > tick_loops) {
            tick_loops = e.req.n_loops;
        }
    }
    const KvEstimate kv = compute_kv_estimate(shape, tick_loops, cfg_);
    d.kv_base_per_token_bytes = kv.base_bytes_per_token;
    d.kv_looped_per_token_bytes = kv.looped_bytes_per_token;
    d.kv_loop_ratio = kv.loop_ratio;
    d.loop_kv_guard_ok = kv.loop_guard_ok;
    d.experimental_loop_kv = kv.experimental_loop_kv;
    telemetry_.max_loop_kv_ratio_seen = std::max(
            telemetry_.max_loop_kv_ratio_seen, kv.loop_ratio);
    if (kv.status != PlannerStatus::Ok) {
        if (kv.status == PlannerStatus::LoopKvBudgetExceeded) {
            ++telemetry_.ticks_refused_loop_kv_guard;
        } else {
            ++telemetry_.ticks_refused_invalid;
        }
        finish_refusal(d, kv.status, kv.reason, 0u);
        return d;
    }

    const uint64_t slot_cost = sat_add(
            sat_mul(kv.looped_bytes_per_token, cfg_.reference_context_tokens),
            cfg_.compute_scratch_bytes_per_slot);
    const uint32_t max_slots = effective_max_slots();
    d.max_parallel_slots = max_slots;
    uint32_t cap = 0u;
    if (slot_cost > 0u && mb.weights_fit &&
        mb.available_for_kv_bytes >= slot_cost) {
        const uint64_t fit = mb.available_for_kv_bytes / slot_cost;
        cap = round_down_pow2_cap(fit, max_slots);
    }
    d.effective_parallel_cap = cap;
    if (cap == 0u) {
        ++telemetry_.ticks_refused_over_budget;
        finish_refusal(d, PlannerStatus::InsufficientMemory,
                       planner_status_reason(PlannerStatus::InsufficientMemory), 0u);
        return d;
    }
    record_cap(cap);

    if (entries_.empty()) {
        d.status = PlannerStatus::Ok;
        d.reason = "OK";
        d.admitted = true;
        d.slots_reserved = 0;
        d.reserved_total_bytes = mb.weights_bytes;
        d.remaining_kv_budget_bytes = mb.available_for_kv_bytes;
        ++telemetry_.ticks_admitted;
        telemetry_.last_reserved_bytes = d.reserved_total_bytes;
        telemetry_.peak_reserved_bytes = std::max(
                telemetry_.peak_reserved_bytes, d.reserved_total_bytes);
        telemetry_.active_slots = 0;
        telemetry_.queued_slots = 0;
        return d;
    }

    // Deterministic prefix-affinity grouping + priority ordering.
    struct GroupInfo {
        std::string prefix;
        size_t count = 0;
        uint32_t max_priority = 0;
        bool has_interactive = false;
        uint64_t min_req_id = std::numeric_limits<uint64_t>::max();
    };
    std::map<std::string, GroupInfo> groups;
    for (const auto & e : entries_) {
        auto & g = groups[e.req.prefix_hash];
        g.prefix = e.req.prefix_hash;
        ++g.count;
        g.max_priority = std::max(g.max_priority, e.req.priority);
        g.has_interactive = g.has_interactive || e.req.interactive;
        g.min_req_id = std::min(g.min_req_id, e.req.req_id);
    }
    std::vector<const GroupInfo *> ordered_groups;
    ordered_groups.reserve(groups.size());
    for (const auto & kvpair : groups) {
        ordered_groups.push_back(&kvpair.second);
    }
    std::sort(ordered_groups.begin(), ordered_groups.end(),
              [](const GroupInfo * a, const GroupInfo * b) {
                  if (a->count != b->count) return a->count > b->count;
                  if (a->max_priority != b->max_priority) return a->max_priority > b->max_priority;
                  if (a->has_interactive != b->has_interactive) return a->has_interactive;
                  if (a->min_req_id != b->min_req_id) return a->min_req_id < b->min_req_id;
                  return a->prefix < b->prefix;
              });

    std::vector<size_t> order;
    order.reserve(entries_.size());
    for (const GroupInfo * g : ordered_groups) {
        std::vector<size_t> idxs;
        for (size_t i = 0; i < entries_.size(); ++i) {
            if (entries_[i].req.prefix_hash == g->prefix) {
                idxs.push_back(i);
            }
        }
        std::sort(idxs.begin(), idxs.end(), [&](size_t a, size_t b) {
            const auto & ra = entries_[a].req;
            const auto & rb = entries_[b].req;
            if (ra.priority != rb.priority) return ra.priority > rb.priority;
            if (ra.interactive != rb.interactive) return ra.interactive;
            return ra.req_id < rb.req_id;
        });
        for (size_t idx : idxs) {
            order.push_back(idx);
        }
    }
    d.chosen_prefix_hash = ordered_groups.empty() ? "" : ordered_groups.front()->prefix;

    struct Selection {
        size_t idx = 0;
        uint64_t kv = 0;
        uint64_t scratch = 0;
        uint64_t total = 0;
    };
    std::vector<Selection> selected;
    std::vector<char> selected_mask(entries_.size(), 0);
    uint64_t used_kv = 0;
    uint64_t used_scratch = 0;
    uint32_t context_skipped = 0;
    const uint64_t available = mb.available_for_kv_bytes;

    for (size_t idx : order) {
        if (selected.size() >= cap) {
            break;
        }
        const SlotRequest & req = entries_[idx].req;
        if (req.context_tokens > shape.max_context_tokens) {
            ++context_skipped;
            continue;
        }
        const KvEstimate rq_kv = compute_kv_estimate(shape, req.n_loops, cfg_);
        if (rq_kv.status != PlannerStatus::Ok) {
            continue;
        }
        const uint64_t cost_kv = sat_mul(rq_kv.looped_bytes_per_token, req.context_tokens);
        const uint64_t cost_scratch = cfg_.compute_scratch_bytes_per_slot;
        const uint64_t cost_total = sat_add(cost_kv, cost_scratch);
        const uint64_t used_total = sat_add(used_kv, used_scratch);
        if (used_total > available) {
            break;
        }
        if (cost_total > available - used_total) {
            continue;
        }
        Selection s;
        s.idx = idx;
        s.kv = cost_kv;
        s.scratch = cost_scratch;
        s.total = cost_total;
        selected.push_back(s);
        selected_mask[idx] = 1;
        used_kv = sat_add(used_kv, cost_kv);
        used_scratch = sat_add(used_scratch, cost_scratch);
    }

    std::vector<uint64_t> admitted_ids;
    std::vector<uint64_t> newly_admitted_ids;
    admitted_ids.reserve(selected.size());
    for (const auto & s : selected) {
        const auto & e = entries_[s.idx];
        admitted_ids.push_back(e.req.req_id);
        if (!e.active) {
            newly_admitted_ids.push_back(e.req.req_id);
        }
    }

    std::vector<uint64_t> reclaimed_ids;
    uint64_t reclaimed_bytes = 0;
    for (size_t i = 0; i < entries_.size(); ++i) {
        if (entries_[i].active && !selected_mask[i]) {
            reclaimed_ids.push_back(entries_[i].req.req_id);
            reclaimed_bytes = sat_add(reclaimed_bytes, entries_[i].reserved_total);
        }
    }
    std::sort(reclaimed_ids.begin(), reclaimed_ids.end());

    std::vector<uint64_t> queued_ids;
    for (size_t i = 0; i < entries_.size(); ++i) {
        if (!selected_mask[i]) {
            queued_ids.push_back(entries_[i].req.req_id);
        }
    }
    std::sort(queued_ids.begin(), queued_ids.end());

    // Commit reservations and active flags.
    std::vector<uint64_t> sel_kv(entries_.size(), 0);
    std::vector<uint64_t> sel_scratch(entries_.size(), 0);
    std::vector<uint64_t> sel_total(entries_.size(), 0);
    for (const auto & s : selected) {
        sel_kv[s.idx] = s.kv;
        sel_scratch[s.idx] = s.scratch;
        sel_total[s.idx] = s.total;
    }
    for (size_t i = 0; i < entries_.size(); ++i) {
        if (selected_mask[i]) {
            entries_[i].active = true;
            entries_[i].reserved_kv = sel_kv[i];
            entries_[i].reserved_scratch = sel_scratch[i];
            entries_[i].reserved_total = sel_total[i];
        } else {
            entries_[i].active = false;
            entries_[i].reserved_kv = 0;
            entries_[i].reserved_scratch = 0;
            entries_[i].reserved_total = 0;
        }
    }

    d.admitted_ids = std::move(admitted_ids);
    d.queued_ids = std::move(queued_ids);
    d.reclaimed_ids = std::move(reclaimed_ids);
    d.newly_admitted_ids = std::move(newly_admitted_ids);
    d.reclaimed_bytes = reclaimed_bytes;
    d.slots_reserved = static_cast<uint32_t>(d.admitted_ids.size());
    d.reserved_kv_bytes = used_kv;
    d.reserved_scratch_bytes = used_scratch;
    d.reserved_total_bytes = sat_add(sat_add(mb.weights_bytes, used_kv), used_scratch);
    d.remaining_kv_budget_bytes = (available >= sat_add(used_kv, used_scratch))
        ? (available - sat_add(used_kv, used_scratch)) : 0u;

    if (!d.admitted_ids.empty()) {
        d.status = PlannerStatus::Ok;
        d.reason = "OK";
        d.admitted = true;
        ++telemetry_.ticks_admitted;
    } else {
        d.admitted = false;
        if (context_skipped == entries_.size()) {
            d.status = PlannerStatus::UnsupportedContext;
            d.reason = planner_status_reason(PlannerStatus::UnsupportedContext);
            ++telemetry_.ticks_refused_invalid;
        } else {
            d.status = PlannerStatus::InsufficientMemory;
            d.reason = planner_status_reason(PlannerStatus::InsufficientMemory);
            ++telemetry_.ticks_refused_over_budget;
        }
    }

    telemetry_.total_admissions += d.newly_admitted_ids.size();
    telemetry_.total_reclaims += d.reclaimed_ids.size();
    telemetry_.total_reclaimed_bytes = sat_add(
            telemetry_.total_reclaimed_bytes, d.reclaimed_bytes);
    telemetry_.peak_reserved_bytes = std::max(
            telemetry_.peak_reserved_bytes, d.reserved_total_bytes);
    telemetry_.last_reserved_bytes = d.reserved_total_bytes;
    telemetry_.active_slots = d.slots_reserved;
    telemetry_.queued_slots = static_cast<uint32_t>(d.queued_ids.size());
    return d;
}

} // namespace plan
} // namespace cyber_llama
