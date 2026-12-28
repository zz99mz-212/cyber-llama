#pragma once

// -----------------------------------------------------------------------------
// Clean-room deterministic activation patching / steering / causal-tracing
// experiment specification and executor prototype (cyber-llama, R222).
//
// CLASSICAL CPU ONLY: no GPU, network, filesystem, wall clock, runtime random
// sampling, model weights or llama/ggml dependency. Every pass is a fixed
// number of deterministic arithmetic steps over canonically ordered inputs, so
// the same logical input yields a bit-identical receipt regardless of the order
// in which patch sites are supplied.
//
// What it does
//   1. validates activation tensors, typed patch sites, modes, strengths,
//      bandwidth/sparsity budgets, path graphs and rights context fail-closed
//      with typed "NODATA:<reason>" / "RED:<reason>" statuses;
//   2. resolves box patch sites over the axes layer / head / token / position /
//      feature (any combination, i.e. intersections such as (layer, head));
//   3. executes a patch from a clean run and a corrupted/source run in
//      Overwrite, Mask, Add (blend along source-clean) or Scale mode, bounded by
//      a maximum site count, a maximum number of touched elements and a maximum
//      touched fraction, de-duplicating overlapping writes deterministically;
//   4. measures counterfactual success / no-change metrics against a model
//      interface (outcome recovery, restored outcome, identity with clean or
//      corrupted activations);
//   5. runs matched controls: self-patch (must be an exact identity),
//      random-location patch (same site widths, seeded) and value-shuffled patch
//      (same locations, seeded permutation of the source values);
//   6. ranks causal-tracing paths through a caller-supplied path graph using
//      per-node indirect effects, with deterministic path enumeration, bounded
//      depth/path counts and canonical tie-breaking;
//   7. plans activation steering (Add mode along a normalized direction with a
//      signed magnitude) as an executable patch specification;
//   8. records an append-only audit log and seals a canonical JSON receipt with
//      SHA-256; verify_patch_result re-derives the whole execution and returns
//      TamperDetected on any modification;
//   9. provides a synthetic model interface with a known causal circuit so that
//      attribution/patch behaviour can be verified against ground truth.
//
// Typed status
//   Ok       -> "OBSERVED"
//   NoData   -> "NODATA:<reason>"   (absence: no sites, empty slice, ...)
//   Rejected -> "RED:<reason>"      (malformed, out of range, non-finite,
//                                    rights denied, over budget, tamper)
//
// The synthetic model is a linear readout over named circuit cells, not a
// transformer: it exists to make causal attribution checkable. Test fixtures are
// SYNTHETIC; a green unit test is not a live-model interpretability claim and
// this module is not a production call path by itself. No quantum algorithm or
// quantum speedup is claimed or modelled.
// -----------------------------------------------------------------------------

#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <string_view>
#include <vector>

namespace cyber_llama {
namespace activation_patch {

inline constexpr uint32_t kReceiptVersion = 1u;
inline constexpr uint32_t kHardMaxLayers = 1024u;
inline constexpr uint32_t kHardMaxHeads = 1024u;
inline constexpr uint32_t kHardMaxTokens = 1u << 20;
inline constexpr uint32_t kHardMaxFeatures = 1u << 20;
inline constexpr uint64_t kHardMaxElements = 1ull << 24;
inline constexpr uint32_t kHardMaxSites = 4096u;
inline constexpr size_t kHardMaxPaths = 4096u;
inline constexpr double kMaxStrength = 64.0;
inline constexpr const char * kReceiptSchema =
    "cyber-llama.activation-patch.receipt";
inline constexpr const char * kTraceSchema =
    "cyber-llama.activation-patch.trace";

// "classical-cpu-deterministic" (intentionally contains no quantum claim).
const char * execution_class() noexcept;
// Explicit scope label: synthetic prototype, classical CPU, no-quantum.
const char * scope_note() noexcept;

// -----------------------------------------------------------------------------
// Status
// -----------------------------------------------------------------------------

enum class Status : int32_t {
    Ok = 0,
    NoData = 1,
    InvalidConfig = -1,
    InvalidArgument = -2,
    ShapeMismatch = -3,
    NonFinite = -4,
    OutOfRange = -5,
    EmptySites = -6,
    EmptySite = -7,
    OverlappingSites = -8,
    BandwidthExceeded = -9,
    RightsDenied = -10,
    TamperDetected = -11,
    PathOverflow = -12,
    ModelInvalid = -13,
    ZeroEffect = -14,
    ZeroDirection = -15,
};

const char * status_name(Status status) noexcept;
// Stable typed token: "OBSERVED", "NODATA:<reason>" or "RED:<reason>".
std::string status_token(Status status, const std::string & reason);
bool status_is_error(Status status) noexcept;
bool reason_is_nodata(Status status) noexcept;
bool reason_is_red(Status status) noexcept;

// -----------------------------------------------------------------------------
// Hashing
// -----------------------------------------------------------------------------

// FIPS 180-4 SHA-256, lowercase hex. Deterministic, self-contained.
std::string sha256_hex(std::string_view data);
bool is_sha256_hex(std::string_view hex) noexcept;
// Re-hashes canonical_json and checks the schema marker and digest.
bool verify_receipt(std::string_view canonical_json,
                    std::string_view sha256) noexcept;

// -----------------------------------------------------------------------------
// Activation tensors: row-major [layer][head][token][feature] doubles.
// `positions[token]` is that token's sequence position, so Token sites select
// token indices while Position sites select tokens by position id.
// -----------------------------------------------------------------------------

struct ActivationDims {
    uint32_t layers = 0;
    uint32_t heads = 0;
    uint32_t tokens = 0;
    uint32_t features = 0;
};

bool operator==(const ActivationDims & a, const ActivationDims & b) noexcept;
bool operator!=(const ActivationDims & a, const ActivationDims & b) noexcept;
uint64_t element_count(const ActivationDims & dims) noexcept;

struct ActivationTensor {
    ActivationDims dims;
    std::vector<uint32_t> positions;  // size == dims.tokens
    std::vector<double> values;       // size == element_count(dims)

    uint64_t index(uint32_t layer, uint32_t head, uint32_t token,
                   uint32_t feature) const noexcept;
    double at(uint32_t layer, uint32_t head, uint32_t token,
              uint32_t feature) const noexcept;
    double & at(uint32_t layer, uint32_t head, uint32_t token,
                uint32_t feature) noexcept;
};

// Zeroed tensor with identity positions 0..tokens-1.
ActivationTensor make_tensor(const ActivationDims & dims);
Status validate_tensor(const ActivationTensor & tensor,
                       std::string * reason = nullptr) noexcept;
std::string tensor_sha256(const ActivationTensor & tensor);

// -----------------------------------------------------------------------------
// Typed patch sites: a box over any subset of axes. A site with no axis enabled
// covers the whole tensor. Ranges are half-open [start, stop).
// -----------------------------------------------------------------------------

enum class SiteAxis : uint8_t {
    Layer = 0,
    Head = 1,
    Token = 2,
    Position = 3,
    Feature = 4,
};
const char * site_axis_name(SiteAxis axis) noexcept;

struct AxisRange {
    bool enabled = false;
    uint32_t start = 0;
    uint32_t stop = 0;
};

struct PatchSite {
    AxisRange layer;
    AxisRange head;
    AxisRange token;
    AxisRange position;
    AxisRange feature;
};

AxisRange make_range(uint32_t start, uint32_t stop) noexcept;
PatchSite layer_site(uint32_t start, uint32_t stop) noexcept;
PatchSite head_site(uint32_t start, uint32_t stop) noexcept;
PatchSite token_site(uint32_t start, uint32_t stop) noexcept;
PatchSite position_site(uint32_t start, uint32_t stop) noexcept;
PatchSite feature_site(uint32_t start, uint32_t stop) noexcept;
// Single cell (layer, head, token, feature).
PatchSite cell_site(uint32_t layer, uint32_t head, uint32_t token,
                    uint32_t feature) noexcept;
// Intersection of two boxes (axis-wise; a disabled range in either is ignored).
PatchSite intersect_sites(const PatchSite & a, const PatchSite & b) noexcept;
// True when exactly one axis is enabled; writes that axis to *axis.
bool site_is_single_axis(const PatchSite & site, SiteAxis * axis) noexcept;
// Extent of an axis: a dimension, or (Position) max(positions)+1.
uint32_t axis_extent(SiteAxis axis, const ActivationTensor & tensor) noexcept;

// Resolves a site to ascending flat indices. Returns EmptySite when the box
// matches no element, OutOfRange when a range is malformed or exceeds extent.
Status resolve_site(const ActivationTensor & tensor, const PatchSite & site,
                    std::vector<uint64_t> * out_indices,
                    std::string * reason = nullptr) noexcept;

// -----------------------------------------------------------------------------
// Patch specification / executor configuration
// -----------------------------------------------------------------------------

enum class PatchMode : uint8_t {
    Overwrite = 0,  // out = source
    Mask = 1,       // out = 0
    Add = 2,        // out = clean + strength * (source - clean)
    Scale = 3,      // out = clean * strength
};
const char * patch_mode_name(PatchMode mode) noexcept;
bool patch_mode_uses_source(PatchMode mode) noexcept;
bool patch_mode_uses_strength(PatchMode mode) noexcept;

struct PatchSpec {
    std::vector<PatchSite> sites;
    PatchMode mode = PatchMode::Overwrite;
    // Overwrite/Mask ignore it but it must still be finite.
    double strength = 1.0;
};

struct PatchConfig {
    uint32_t max_sites = kHardMaxSites;
    uint64_t max_elements = kHardMaxElements;
    double max_fraction = 1.0;
    bool allow_overlap = false;
    bool run_controls = true;
    uint64_t control_seed = 0x9E3779B97F4A7C15ull;
};

Status validate_config(const PatchConfig & config,
                       std::string * reason = nullptr) noexcept;
Status validate_spec(const PatchSpec & spec, const PatchConfig & config,
                     std::string * reason = nullptr) noexcept;

// -----------------------------------------------------------------------------
// Rights / audit
// -----------------------------------------------------------------------------

enum class RightsClass : uint8_t {
    Public = 0,
    Internal = 1,
    UnknownQuarantine = 2,
};
const char * rights_class_name(RightsClass cls) noexcept;

struct RightsContext {
    RightsClass material = RightsClass::Internal;
    RightsClass max_export = RightsClass::Internal;
    std::string principal = "anonymous";
    bool audit = true;
};

// Default-deny: UnknownQuarantine is always refused, a material class above
// max_export is refused, and an empty principal is refused.
Status check_rights(const RightsContext & rights,
                    std::string * reason = nullptr) noexcept;

struct AuditEntry {
    std::string operation;
    std::string subject;
    RightsClass rights = RightsClass::Internal;
    std::string outcome;  // "granted" | "denied" | "ok" | "rejected"
    std::string digest;   // sha256 over the entry fields
};
std::string audit_entry_digest(const AuditEntry & entry);
std::string audit_log_sha256(const std::vector<AuditEntry> & entries);

// -----------------------------------------------------------------------------
// Executor result
// -----------------------------------------------------------------------------

struct PatchStats {
    uint32_t site_count = 0;
    uint32_t resolved_sites = 0;
    uint64_t touched_elements = 0;
    uint64_t total_elements = 0;
    double touched_fraction = 0.0;
    uint64_t changed_elements = 0;
    double max_abs_delta = 0.0;
    double l2_delta = 0.0;
    uint32_t layer_count = 0;
    uint32_t head_count = 0;
    uint32_t token_count = 0;
    uint32_t feature_count = 0;
};

struct PatchResult {
    Status status = Status::NoData;
    std::string reason = "not-executed";
    PatchSpec spec;
    ActivationTensor patched;
    PatchStats stats;
    std::vector<AuditEntry> audit;
    std::string clean_sha256;
    std::string source_sha256;
    std::string spec_sha256;
    std::string patched_sha256;
    std::string audit_sha256;
    std::string canonical_json;
    std::string receipt_sha256;
};

// Deterministic executor. Never throws for malformed input: refusals return a
// typed non-Ok result whose patched tensor is the clean run unchanged (no
// partial writes) and whose receipt is still sealed.
PatchResult apply_patch(const ActivationTensor & clean,
                        const ActivationTensor & source, const PatchSpec & spec,
                        const PatchConfig & config = {},
                        const RightsContext & rights = {}) noexcept;

// Full re-derivation verifier: recomputes apply_patch and compares the receipt,
// the patched tensor digest and every stat. Returns TamperDetected with the
// failing field as reason on any mismatch, Ok otherwise.
Status verify_patch_result(const ActivationTensor & clean,
                           const ActivationTensor & source,
                           const PatchSpec & spec, const PatchConfig & config,
                           const RightsContext & rights,
                           const PatchResult & result,
                           std::string * reason = nullptr) noexcept;

// -----------------------------------------------------------------------------
// Model interface + synthetic causal-circuit model
// -----------------------------------------------------------------------------

struct Outcome {
    double score = 0.0;
    int32_t label = 0;
    bool valid = false;
};

class ModelInterface {
public:
    virtual ~ModelInterface() = default;
    virtual Outcome evaluate(const ActivationTensor & activations) const = 0;
};

struct CircuitCell {
    uint32_t layer = 0;
    uint32_t head = 0;
    uint32_t token = 0;
    uint32_t feature = 0;
    double weight = 0.0;
};

struct SyntheticModelConfig {
    ActivationDims dims;
    std::vector<CircuitCell> excitatory;
    std::vector<CircuitCell> inhibitory;
    double bias = 0.0;
    double label_threshold = 0.0;
    int32_t target_label = 1;
};

// score = bias + sum(excitatory w * v) - sum(inhibitory w * v)
// label = score >= threshold ? 1 : 0
class SyntheticCircuitModel final : public ModelInterface {
public:
    explicit SyntheticCircuitModel(SyntheticModelConfig config);
    Outcome evaluate(const ActivationTensor & activations) const override;
    const SyntheticModelConfig & config() const noexcept;
    Status validate(std::string * reason = nullptr) const noexcept;

private:
    SyntheticModelConfig config_;
};

// -----------------------------------------------------------------------------
// Counterfactual metrics + matched controls
// -----------------------------------------------------------------------------

struct PatchMetrics {
    bool valid = false;
    double clean_score = std::numeric_limits<double>::quiet_NaN();
    double corrupted_score = std::numeric_limits<double>::quiet_NaN();
    double patched_score = std::numeric_limits<double>::quiet_NaN();
    int32_t clean_label = 0;
    int32_t corrupted_label = 0;
    int32_t patched_label = 0;
    // (patched - corrupted) / (clean - corrupted); NaN when clean == corrupted.
    double recovery = std::numeric_limits<double>::quiet_NaN();
    bool outcome_restored = false;  // patched label == clean label != corrupted
    bool no_change = false;         // patched score == corrupted score
    bool identical_to_clean = false;
    bool identical_to_corrupted = false;
    uint64_t changed_elements = 0;
    double max_abs_delta = 0.0;
};

struct ControlReport {
    PatchResult result;
    PatchMetrics metrics;
};

struct PatchEvaluation {
    Status status = Status::NoData;
    std::string reason = "not-executed";
    PatchResult patch;
    PatchMetrics metrics;
    ControlReport self_control;      // clean patched with itself
    ControlReport random_control;    // same widths, random location
    ControlReport shuffled_control;  // same location, shuffled source values
};

PatchMetrics measure_patch(const ModelInterface & model,
                           const ActivationTensor & clean,
                           const ActivationTensor & corrupted,
                           const PatchResult & result) noexcept;

// Denoising direction: clean activations are patched into the corrupted run.
// The self control patches the corrupted run with itself (exact identity), the
// random control patches a seeded random location of the same site widths and
// the shuffled control patches the same location with a seeded permutation of
// the clean values.
PatchEvaluation evaluate_patch(const ModelInterface & model,
                               const ActivationTensor & clean,
                               const ActivationTensor & corrupted,
                               const PatchSpec & spec,
                               const PatchConfig & config = {},
                               const RightsContext & rights = {}) noexcept;

// -----------------------------------------------------------------------------
// Steering plan (Add mode along a direction)
// -----------------------------------------------------------------------------

struct SteeringSpec {
    std::vector<PatchSite> sites;
    double magnitude = 1.0;  // signed; added along the unit direction
    bool unit_normalize = true;
};

struct SteeringPlan {
    Status status = Status::NoData;
    std::string reason = "not-planned";
    PatchSpec patch;           // Add mode, strength 1, source = steered run
    ActivationTensor source;   // clean + scale * direction over the sites
    double direction_l2 = 0.0;
    uint64_t touched_elements = 0;
};

// Requires a non-zero direction over the resolved sites. `direction` must have
// the same dims as `clean`.
SteeringPlan plan_steering(const ActivationTensor & clean,
                           const ActivationTensor & direction,
                           const SteeringSpec & steering) noexcept;

// -----------------------------------------------------------------------------
// Causal tracing over a path graph
// -----------------------------------------------------------------------------

struct TraceNode {
    std::string id;
    uint32_t layer = 0;
    uint32_t head = 0;
    bool head_scoped = false;
};

struct TraceEdge {
    size_t from = 0;
    size_t to = 0;
};

struct PathGraph {
    std::vector<TraceNode> nodes;
    std::vector<TraceEdge> edges;
    size_t source = 0;
    size_t sink = 0;
};

struct TraceConfig {
    size_t max_paths = kHardMaxPaths;
    uint32_t max_depth = 64;  // maximum nodes in a path
};

struct TraceNodeEffect {
    size_t node = 0;
    double clean_score = std::numeric_limits<double>::quiet_NaN();
    double corrupted_score = std::numeric_limits<double>::quiet_NaN();
    double patched_score = std::numeric_limits<double>::quiet_NaN();
    double recovery = std::numeric_limits<double>::quiet_NaN();
    bool outcome_restored = false;
    bool no_change = false;
};

struct TracePath {
    std::vector<size_t> nodes;
    std::vector<std::string> node_ids;
    // Sum of interior-node recovery. NaN when any interior node is undefined.
    double score = std::numeric_limits<double>::quiet_NaN();
};

struct TraceReport {
    Status status = Status::NoData;
    std::string reason = "not-traced";
    std::vector<TraceNodeEffect> effects;  // indexed by graph node
    std::vector<TracePath> ranked;         // descending score, canonical ties
    size_t edge_count = 0;
    bool truncated = false;
    std::string canonical_json;
    std::string receipt_sha256;
};

// Validates the graph, patches each node's clean activation into the corrupted
// run (denoising indirect effect), enumerates simple source->sink paths in a
// bounded deterministic DFS and ranks them. A node that resolves to no element
// is a RED:empty-site refusal.
TraceReport trace_paths(const ModelInterface & model,
                        const ActivationTensor & clean,
                        const ActivationTensor & corrupted,
                        const PathGraph & graph,
                        const TraceConfig & config = {},
                        const RightsContext & rights = {}) noexcept;

bool verify_trace_receipt(const TraceReport & report) noexcept;

// -----------------------------------------------------------------------------
// RAII rollback
// -----------------------------------------------------------------------------

// Saves a tensor on construction and restores it on destruction unless commit()
// was called. Move-disabled; non-copyable.
class ScopedTensorRestore {
public:
    explicit ScopedTensorRestore(ActivationTensor & target);
    ~ScopedTensorRestore();
    ScopedTensorRestore(const ScopedTensorRestore &) = delete;
    ScopedTensorRestore & operator=(const ScopedTensorRestore &) = delete;
    void commit() noexcept;
    bool active() const noexcept;

private:
    ActivationTensor & target_;
    ActivationTensor saved_;
    bool committed_ = false;
};

}  // namespace activation_patch
}  // namespace cyber_llama
