#pragma once

// -----------------------------------------------------------------------------
// Clean-room deterministic CPU expert / conditional router prototype (R129).
//
// CLASSICAL ONLY: no quantum algorithm, no quantum speedup claim, no random
// sampling, no wall-clock dependence and no llama/ggml dependency. This is a
// pure C++17 standard-library policy prototype for MoE / hybrid conditional
// compute. All test fixtures are synthetic; a green unit test is not a live
// model accuracy, throughput or production call-path claim.
//
// What it does:
//   * accepts a hidden/query vector and a list of expert descriptors
//     (id, input/output shape, queue capacity, relative cost, route key,
//     static rank, enabled flag);
//   * validates configuration, descriptors and inputs fail-closed with typed
//     "NODATA:<reason>" statuses on empty, malformed, non-finite, zero-norm,
//     dimension-mismatch, duplicate, and insufficient-capacity/expert cases;
//   * normalizes query and route keys with a scaled L2 norm guard, computes a
//     deterministic cosine gate score, then applies bounded specialization,
//     load-balancing and cost adjustments (Specialized policy);
//   * selects deterministic top-k assignments with FailClosed / Drop /
//     Reassign overflow policies over per-expert bounded queues, and releases
//     reservations via complete(request_id);
//   * tracks per-expert affinity/specialization EMA history updated by
//     routed evidence and observe_outcome() feedback;
//   * provides matched deterministic Uniform, RoundRobin and Static controls
//     over the same descriptors, capacity and overflow machinery;
//   * binds every route result (success or typed refusal) to a canonical
//     SHA-256 receipt digest that can be independently verified / tamper
//     checked.
//
// No global state, no threads, no I/O, no ABI/export changes. Callers own the
// ExpertRouter instance and decide whether to enqueue real expert work.
// -----------------------------------------------------------------------------

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace cyber_llama {
namespace expert {

inline constexpr uint32_t kReceiptVersion = 1u;
inline constexpr uint32_t kHardMaxTopK = 64u;
inline constexpr uint32_t kHardMaxExperts = 1024u;
inline constexpr uint32_t kHardMaxInputDim = 8192u;
inline constexpr uint32_t kHardMaxOutputDim = 1u << 20;
inline constexpr uint32_t kHardMaxCapacity = 1u << 20;
inline constexpr size_t kHardMaxExpertIdLength = 128u;
inline constexpr double kHardMaxWeight = 16.0;

// "classical-cpu-deterministic" (intentionally contains no quantum claim).
const char * execution_class() noexcept;
// Human/audit label with the explicit classical / no-quantum scope statement.
const char * claim_notice() noexcept;

enum class RouterStatus : int32_t {
    Ok = 0,
    InvalidConfig = -1,
    NoExperts = -2,
    MalformedExpert = -3,
    DuplicateExpertId = -4,
    NonFiniteExpert = -5,
    ZeroNormRouteKey = -6,
    EmptyInput = -7,
    DimensionMismatch = -8,
    NonFiniteInput = -9,
    ZeroNormInput = -10,
    InsufficientExperts = -11,
    InsufficientCapacity = -12,
    DuplicateRequest = -13,
    UnknownRequest = -14,
    UnknownExpert = -15,
    InvalidArgument = -16,
    TamperDetected = -17,
};

// Stable human-readable reason: "OK" or "NODATA:<reason>".
const char * status_reason(RouterStatus status) noexcept;

// Routing policy. Specialized is the query-aware learned router; Uniform,
// RoundRobin and Static are matched query-blind deterministic controls.
enum class Policy : uint8_t {
    Specialized = 0,
    Uniform = 1,
    RoundRobin = 2,
    Static = 3,
};

const char * policy_name(Policy policy) noexcept;

// Behaviour when a selected expert lacks queue capacity for request demand.
enum class OverflowPolicy : uint8_t {
    FailClosed = 0, // any top-k overflow rejects the whole route (no mutation)
    Drop = 1,       // drop overflowed top-k assignments; fail if below minimum
    Reassign = 2,   // fill slots from lower-ranked experts with capacity
};

const char * overflow_policy_name(OverflowPolicy policy) noexcept;

struct ExpertDescriptor {
    std::string id;            // non-empty, unique, <= 128 bytes
    uint32_t input_dim = 0;    // > 0; all experts share the same input_dim
    uint32_t output_dim = 0;   // > 0
    uint32_t capacity = 0;     // max resident queue units, [1, 1<<20]
    double cost = 1.0;         // relative compute cost, finite and > 0
    std::vector<double> route_key; // finite, non-zero, size == input_dim
    uint32_t static_rank = 0;  // lower first for the Static control
    bool enabled = true;       // disabled experts are never selectable
};

struct RouterConfig {
    Policy policy = Policy::Specialized;
    OverflowPolicy overflow = OverflowPolicy::FailClosed;

    uint32_t top_k = 1;                     // [1, 64]
    uint32_t min_selected_experts = 1;      // [1, top_k]
    bool require_top_k = false;             // fail unless all top_k are placed

    // Bounded score terms for Specialized routing. Controls ignore them but
    // they are still validated so one malformed config cannot silently pass.
    double gate_weight = 1.0;               // [0, 16]
    double specialization_weight = 0.5;     // [0, 16]
    double load_balance_weight = 0.1;       // [0, 16]
    double cost_weight = 0.0;               // [0, 16]
    double temperature = 1.0;               // (0, 1000]

    double specialization_alpha = 0.2;      // (0, 1]
    double affinity_alpha = 0.2;            // (0, 1]
    double specialization_init = 0.5;       // [0, 1]
    double min_norm = 1e-12;                // (0, 1], normalization guard
};

RouterStatus validate_config(const RouterConfig & cfg, std::string * reason = nullptr) noexcept;

RouterStatus validate_experts(
        const std::vector<ExpertDescriptor> & experts,
        double min_norm = 1e-12,
        std::string * reason = nullptr) noexcept;

struct RouteRequest {
    uint64_t request_id = 1;   // non-zero, unique among pending requests
    std::vector<double> query; // hidden/query vector, size == input_dim
    uint32_t demand = 1;       // units reserved per selected expert, >= 1
};

// One ranked candidate in the gate ordering (all enabled experts).
struct CandidateScore {
    std::string expert_id;
    uint32_t expert_index = 0;
    uint32_t rank = 0;              // 1-based policy ranking
    double base_gate = 0.0;         // cosine similarity in [-1, 1]
    double specialization_bonus = 0.0;
    double load_penalty = 0.0;
    double cost_penalty = 0.0;
    double adjusted_score = 0.0;    // used for Specialized ranking
    bool selected = false;
    bool reassigned = false;        // selected as overflow substitute
    bool dropped = false;           // top-k assignment dropped by Drop policy
    bool capacity_blocked = false;  // lacked capacity during selection
};

struct ExpertAssignment {
    std::string expert_id;
    uint32_t expert_index = 0;
    uint32_t units = 0;         // reserved queue units
    uint32_t gate_rank = 0;     // 1-based candidate rank
    bool reassigned = false;
    double gate_score = 0.0;    // base cosine
    double adjusted_score = 0.0;
    double weight = 0.0;        // normalized gating weight, sum 1 over assignments
    uint32_t queue_after = 0;   // expert queued units after commit
};

struct RouteResult {
    uint32_t receipt_version = kReceiptVersion;
    std::string execution_class = "classical-cpu-deterministic";

    RouterStatus status = RouterStatus::Ok;
    std::string reason = "OK";
    uint64_t request_id = 0;
    uint64_t route_index = 0; // 1-based successful decision index; 0 on refusal

    Policy policy = Policy::Specialized;
    OverflowPolicy overflow = OverflowPolicy::FailClosed;
    bool query_influenced = false;
    uint32_t top_k = 0;
    uint32_t demand = 0;
    uint32_t dropped = 0;
    uint32_t reassigned = 0;

    std::string input_sha256;
    std::string config_sha256;
    std::string experts_sha256;

    std::vector<CandidateScore> candidates;
    std::vector<ExpertAssignment> assignments;
    std::string receipt_digest; // SHA-256 hex over canonical result fields
};

struct ExpertState {
    std::string id;
    uint32_t capacity = 0;
    uint32_t queued_units = 0;
    uint64_t assigned_total = 0;
    uint64_t dropped_total = 0;
    uint64_t reassigned_total = 0;
    uint64_t completed_units = 0;
    uint32_t feedback_count = 0;
    double specialization_ema = 0.5;
    double affinity_ema = 0.0;
    uint64_t last_request_id = 0;
};

// Deterministic router owning expert descriptors, config and bounded queues.
class ExpertRouter {
public:
    ExpertRouter() = default;
    explicit ExpertRouter(
            std::vector<ExpertDescriptor> experts,
            RouterConfig config = RouterConfig{});

    // Validates and replaces descriptors + config. On failure the previous
    // configuration and state are preserved and the status is returned.
    RouterStatus configure(
            std::vector<ExpertDescriptor> experts,
            RouterConfig config,
            std::string * reason = nullptr);

    RouterStatus set_config(const RouterConfig & config, std::string * reason = nullptr);
    RouterStatus set_policy(Policy policy, std::string * reason = nullptr);

    const std::vector<ExpertDescriptor> & experts() const noexcept { return experts_; }
    const RouterConfig & config() const noexcept { return config_; }

    // Routes one query. On any typed refusal the expert queues, load counters
    // and history are unchanged (only the failed-route telemetry counter moves).
    RouteResult route(const RouteRequest & request);

    // Releases queue reservations held by a pending request.
    RouterStatus complete(uint64_t request_id);

    // Updates specialization EMA with a synthetic/observed quality in [0, 1].
    RouterStatus observe_outcome(const std::string & expert_id, double quality);
    RouterStatus observe_outcome_at(uint32_t expert_index, double quality);

    // Clears queues, load counters, history and route counters. Descriptors
    // and config are preserved.
    void reset_state();

    std::vector<ExpertState> expert_states() const;
    uint32_t pending_request_count() const noexcept;
    uint32_t total_queued_units() const noexcept;
    uint64_t successful_routes() const noexcept { return successful_routes_; }
    uint64_t failed_routes() const noexcept { return failed_routes_; }

private:
    struct PendingAssignment {
        uint64_t request_id = 0;
        uint32_t units = 0;
    };

    std::vector<ExpertDescriptor> experts_;
    RouterConfig config_;
    std::vector<ExpertState> states_;
    std::vector<std::vector<PendingAssignment>> pending_;
    uint64_t successful_routes_ = 0;
    uint64_t failed_routes_ = 0;
};

// Canonical SHA-256 digests. Lowercase 64-char hex.
std::string sha256_hex(std::string_view data);
std::string compute_config_digest(const RouterConfig & cfg);
std::string compute_experts_digest(const std::vector<ExpertDescriptor> & experts);
std::string compute_route_digest(const RouteResult & result);
bool verify_route_digest(const RouteResult & result);

} // namespace expert
} // namespace cyber_llama
