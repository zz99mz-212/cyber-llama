#pragma once

// Clean-room classical-CPU deterministic multi-hop latent controller prototype.
// No quantum/GPU claims: all arithmetic is scalar IEEE-754 double on CPU.

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace cyber_llama {
namespace multi_hop {

// Typed fail-closed status. Stable reason tokens are "NODATA:<reason>".
enum class Status : int32_t {
    Ok                         = 0,
    InvalidArgument            = -1,
    NonFinite                  = -2,
    BudgetRefused              = -3,
    NormGuardViolation         = -4,
    ContractionGuardViolation  = -5,
    LayerWindowInvalid         = -6,
    ExecutorFailure            = -7,
};

const char * status_name(Status status);
const char * status_reason(Status status);

// ---------------------------------------------------------------------------
// 1. Hop schedule + layer windows
// ---------------------------------------------------------------------------

// A layer window [first_layer, last_layer_exclusive) inside one hop.
// A window may reuse shared KV (shared_kv) or append gated KV (gated_kv),
// never both. Layer indices are non-negative.
struct LayerWindow {
    int32_t first_layer          = 0;
    int32_t last_layer_exclusive = 0;
    bool    shared_kv            = false;
    bool    gated_kv             = false;
};

// One stage per hop. hops[h] lists ordered, non-overlapping windows for hop h.
struct HopSchedule {
    std::vector<std::vector<LayerWindow>> hops;
    Status validate() const;
};

// ---------------------------------------------------------------------------
// 2. Shared/gated KV budget metadata (hard ratio cap, default 1.25)
// ---------------------------------------------------------------------------

struct KvBudgetMetadata {
    uint64_t base_kv_bytes   = 0;
    uint64_t shared_kv_bytes = 0;
    uint64_t gated_kv_bytes  = 0;

    // base + shared + gated, or UINT64_MAX on overflow (see check_kv_budget).
    uint64_t total_kv_bytes() const;
    // total/base as long double; 0 when base == 0.
    long double ratio() const;
};

constexpr double kDefaultKvMaxRatio = 1.25;

// Returns:
//   InvalidArgument if base == 0, bytes overflow, or max_ratio is not finite
//                    or < 1.0;
//   BudgetRefused   if total/base > max_ratio (strict, fail-closed);
//   Ok              otherwise.
Status check_kv_budget(const KvBudgetMetadata & budget,
                       double max_ratio = kDefaultKvMaxRatio);

// ---------------------------------------------------------------------------
// 3. Latent workspace carry + per-hop norm/contraction guards
// ---------------------------------------------------------------------------

struct LatentWorkspace {
    std::vector<double> data;

    size_t dim() const { return data.size(); }
    double l2_norm() const;
    bool   all_finite() const;
};

struct GuardConfig {
    bool   enforce_norm        = true;
    double min_norm            = 0.0;
    double max_norm            = 1.0e6;
    bool   enforce_contraction = true;
    double max_contraction     = 1.0;
    double contraction_slack   = 1.0e-6;
};

// Checks finiteness/dim, norm bounds and both empirical (post/pre norm) and
// reported contraction. A negative reported contraction means "not supplied"
// and is ignored; non-finite is NonFinite.
Status check_hop_guards(const LatentWorkspace & prev,
                        const LatentWorkspace & next,
                        double reported_contraction,
                        const GuardConfig & guards,
                        double * out_empirical_contraction);

// ---------------------------------------------------------------------------
// 4. Adaptive halt controller
// ---------------------------------------------------------------------------

// Confidence signals. Producer of a signal is not the judge of it; the
// controller only compares already-produced scalars against configured gates.
struct HaltSignals {
    double residual = 0.0; // <= threshold means converged
    double entropy  = 0.0; // normalized state entropy, <= threshold
    double margin   = 0.0; // decision margin, >= threshold
    double verifier = 0.0; // external verifier score, >= threshold
};

struct HaltConfig {
    int32_t min_hops            = 1;
    int32_t max_hops            = 1;
    double  residual_threshold  = 1.0e-3;
    double  entropy_threshold   = 0.5;
    double  margin_threshold    = 0.5;
    double  verifier_threshold  = 0.5;
};

bool signals_confident(const HaltSignals & signals, const HaltConfig & cfg);
bool should_halt(const HaltSignals & signals, const HaltConfig & cfg, int32_t hops_done);

// Default deterministic signals derived from state only. verifier is left at
// 0.0 (typed absence: no external verifier was produced).
HaltSignals default_signals(const LatentWorkspace & before,
                            const LatentWorkspace & after,
                            int32_t hop_index);

// ---------------------------------------------------------------------------
// 5. Executor seams + controller entry point
// ---------------------------------------------------------------------------

// Applies the given hop's layer windows to `in`, writes `out` and, if non-null,
// writes a reported contraction scalar (negative = unknown).
using HopExecutor = std::function<Status(const LatentWorkspace & in,
                                         const std::vector<LayerWindow> & windows,
                                         int32_t hop_index,
                                         LatentWorkspace & out,
                                         double * out_contraction)>;

using SignalEvaluator = std::function<HaltSignals(const LatentWorkspace & before,
                                                  const LatentWorkspace & after,
                                                  int32_t hop_index)>;

struct MultiHopConfig {
    HopSchedule      schedule;
    GuardConfig      guards;
    HaltConfig       halt;
    KvBudgetMetadata kv_budget;
    double           kv_max_ratio = kDefaultKvMaxRatio;
};

struct HopTelemetry {
    int32_t hop                    = 0;
    double  pre_norm               = 0.0;
    double  post_norm              = 0.0;
    double  empirical_contraction  = 0.0;
    double  reported_contraction   = 0.0;
    double  residual               = 0.0;
    double  entropy                = 0.0;
    double  margin                 = 0.0;
    double  verifier               = 0.0;
    bool    halted_after           = false;
};

struct MultiHopReceipt {
    Status               status              = Status::InvalidArgument;
    int32_t              hops_executed       = 0;
    bool                 halted_early        = false;
    std::string          halt_reason;
    double               final_norm          = 0.0;
    LatentWorkspace      final_state;
    std::vector<HopTelemetry> telemetry;
    std::string          telemetry_sha256;
    std::string          receipt_sha256;
};

// Validates config (including KV budget), input finite, then executes hops
// carrying latent state across hops, enforcing per-hop guards and adaptive
// halting. Returns a receipt with typed status and deterministic SHA-256.
MultiHopReceipt run_multi_hop(const LatentWorkspace & input,
                              const MultiHopConfig & config,
                              const HopExecutor & executor,
                              const SignalEvaluator & signal_evaluator = SignalEvaluator());

// ---------------------------------------------------------------------------
// 6. Self-contained SHA-256 (deterministic receipt/telemetry digests)
// ---------------------------------------------------------------------------

std::string sha256_hex(const void * data, size_t len);
std::string sha256_hex(const std::string & text);

std::string compute_telemetry_sha256(const MultiHopReceipt & receipt);
std::string compute_receipt_sha256(const MultiHopConfig & config,
                                   const LatentWorkspace & input,
                                   const MultiHopReceipt & receipt);

} // namespace multi_hop
} // namespace cyber_llama
