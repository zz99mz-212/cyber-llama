#pragma once

// -----------------------------------------------------------------------------
// weight_merge.hpp - deterministic model weight-merge / model-soup engine
// prototype (R174; clean-room C++17).
//
// CLAIM BOUNDARY (read this first):
//   * Classical CPU arithmetic only: no quantum algorithm, no quantum speedup,
//     no GPU kernel, no random sampling and no wall-clock dependence. The one
//     pseudo-random step (DARE masks) is a seeded integer hash, fully
//     reproducible from (seed, tensor name, member ordinal, element index).
//   * This module works on caller-supplied tensor descriptors. A descriptor is
//     METADATA (name, shape, dtype/quant block, declared content hash, rights)
//     plus an OPTIONAL bounded dequantized float64 payload used for prototype
//     arithmetic. No model file, prompt, dataset or credential is read: there
//     is no file, network, environment or secret access in this translation
//     unit.
//   * A green unit test over synthetic fixtures is NOT a claim of production
//     merge quality and NOT a live call path through llama-model-loader. The
//     loader / distillation seam owns applying a MergeReport to real weights,
//     and must exercise it with a receipt before any capability is claimed.
//   * Rights default-deny: UnknownQuarantine material is refused.
//
// Engine contract:
//   1. Validate limits, recipe and model headers (printable unique names,
//      positive geometry, unique model ids, family/architecture agreement,
//      rights, bounded budget).
//   2. Validate every declared content hash against the supplied payload
//      (SHA-256 over canonical little-endian float64), rejecting NaN/Inf and
//      out-of-envelope magnitudes.
//   3. Merge tensor-by-tensor in sorted-name order with a deterministic
//      recipe: uniform soup, weighted soup, TIES-like task vector (magnitude
//      trim + sign election), DARE-like sparse drop/rescale, or SLERP for two.
//   4. Emit merged payloads, per-tensor content hashes and stats (scale,
//      sparsity, sign disagreement), a model digest, a recipe digest and a
//      receipt digest that bind the result for tamper checking.
//   5. Refuse with a typed "NODATA:<reason>" (insufficient metadata or
//      payload) or "RED:<reason>" (invalid, mismatched, non-finite, overflow,
//      tampered, rights-quarantined) status.
//
// Dependencies: C++17 standard library only. Nothing here is exported through
// the locked ABI (cyber_llama_ext.h).
// -----------------------------------------------------------------------------

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace cyber_llama {
namespace merge {

// Hard caps. Callers may tighten them per request via MergeLimits.
inline constexpr uint32_t kMergeReceiptVersion  = 1u;
inline constexpr uint32_t kHardMaxNameBytes     = 256u;
inline constexpr uint32_t kHardMaxRankDims       = 8u;
inline constexpr uint32_t kHardMaxMembers        = 16u;
inline constexpr uint64_t kHardMaxTensorsPerModel = 4096u;
inline constexpr uint64_t kHardMaxElementsPerTensor = 1ull << 24; // 16 Mi
inline constexpr uint64_t kHardMaxTotalElements  = 1ull << 26;    // 64 Mi
inline constexpr uint64_t kHardMaxWorkspaceBytes = 1ull << 31;    // 2 GiB
inline constexpr double   kHardMaxMemberWeight   = 16.0;
inline constexpr double   kHardMaxRescale        = 64.0;
inline constexpr double   kHardMaxAbsValue       = 1.0e9;

// "classical-cpu-deterministic" (contains no quantum claim).
const char * merge_execution_class() noexcept;

// One-line audit notice: classical, synthetic-prototype, no-quantum scope.
const char * weight_merge_boundary_notice() noexcept;

// Self-contained SHA-256 (FIPS 180-4), lowercase hex.
std::string merge_sha256_hex(const void * data, size_t len);
std::string merge_sha256_hex(const std::string & data);

// Canonical content hash of a float64 payload: SHA-256 over a version tag,
// the element count (LE64) and each value as little-endian IEEE-754 bits
// (-0.0 is canonicalized to +0.0). Two equal payloads always hash equal.
std::string tensor_content_sha256(const std::vector<double> & values);

// ---------------------------------------------------------------------------
// Status
// ---------------------------------------------------------------------------

// Negative values are refusals; Ok is 0. Each maps to a stable
// "NODATA:<token>" or "RED:<token>" string for telemetry.
enum class MergeStatus : int32_t {
    Ok                    = 0,
    InvalidArgument       = -1,  // limits/recipe field out of range
    InvalidRecipe         = -2,  // malformed or inconsistent recipe
    InvalidModel          = -3,  // malformed model header / tensor descriptor
    ArchitectureMismatch  = -4,  // family or architecture version differs
    DuplicateModel        = -5,  // the same model id appears twice
    DuplicateTensor       = -6,  // tensor name repeats inside one model
    NameMismatch          = -7,  // tensor name sets differ across members
    MissingTensor         = -8,  // a member lacks a tensor another member has
    ShapeMismatch         = -9,  // tensor shapes/geometry differ
    DtypeMismatch         = -10, // tensor dtypes differ
    QuantMismatch         = -11, // quantization block metadata differs
    UnsupportedDtype      = -12, // unknown dtype
    NonFiniteTensor       = -13, // NaN/Inf in the payload
    Overflow              = -14, // non-finite intermediate or value envelope
    ChecksumMismatch      = -15, // declared content hash != payload hash
    TamperDetected        = -16, // report digest / receipt mismatch
    RightsQuarantined     = -17, // UnknownQuarantine material
    BudgetExceeded        = -18, // element/workspace/name budget exceeded
    MetadataInsufficient  = -19, // typed NODATA: cannot decide
    PayloadMissing        = -20, // typed NODATA: no dequantized payload
    MemberCount           = -21, // too few/many members for the method
    MissingModel          = -22, // recipe references an unknown model
};

// "OK", "NODATA:<token>" or "RED:<token>".
const char * merge_status_reason(MergeStatus status) noexcept;
// Bare lowercase token ("ok", "shape-mismatch", ...).
const char * merge_status_token(MergeStatus status) noexcept;

// ---------------------------------------------------------------------------
// Descriptors
// ---------------------------------------------------------------------------

enum class TensorDType : int32_t {
    F32     = 0,
    F16     = 1,
    BF16    = 2,
    Q8_0    = 3,
    Q4_0    = 4,
    Q4_K    = 5,
    Q6_K    = 6,
    Unknown = 7,
};

// Element bits for a non-quantized dtype; 0 for quantized/unknown dtypes
// (quantized dtypes are described by the block metadata instead).
uint32_t dtype_element_bits(TensorDType dtype) noexcept;
const char * dtype_name(TensorDType dtype) noexcept;

enum class RightsClass : int32_t {
    Owned            = 0,
    Licensed         = 1,
    PublicDomain     = 2,
    UnknownQuarantine = 3,
};

// One tensor of one member model. `values`, when supplied, is the bounded
// dequantized payload; empty means metadata-only (a merge then refuses with
// PayloadMissing). `data_sha256` is the caller-declared content hash and must
// be 64 lowercase hex characters.
struct TensorDesc {
    std::string name;
    std::vector<uint64_t> shape;
    TensorDType dtype = TensorDType::F32;
    uint32_t quant_block_elems = 0;
    uint32_t quant_block_bits  = 0;
    std::string data_sha256;
    std::vector<double> values;
};

struct ModelHeader {
    std::string model_id;
    std::string family;
    uint32_t architecture_version = 1;
    RightsClass rights = RightsClass::Owned;
    std::vector<TensorDesc> tensors;
};

// ---------------------------------------------------------------------------
// Recipe
// ---------------------------------------------------------------------------

enum class MergeMethod : int32_t {
    UniformSoup = 0, // arithmetic mean of members
    WeightedSoup = 1, // weight-normalized mean
    TaskVector = 2,  // base + TIES-like trimmed sign-elected delta
    Dare = 3,        // base + DARE-like sparse drop/rescale delta
    Slerp = 4,       // spherical interpolation of exactly two members
};

struct MemberWeight {
    std::string model_id;
    double weight = 1.0;
    bool base = false; // exactly one base for TaskVector/Dare
};

struct MergeRecipe {
    MergeMethod method = MergeMethod::UniformSoup;
    std::vector<MemberWeight> members;
    double trim_fraction = 0.0; // TaskVector, [0, 0.9]
    double density       = 1.0; // Dare, (0, 1]
    double rescale       = 1.0; // Dare, (0, kHardMaxRescale]
    uint64_t seed        = 0;   // Dare mask seed
    double slerp_t       = 0.5; // Slerp, [0, 1]
};

struct MergeLimits {
    uint64_t max_members            = kHardMaxMembers;
    uint64_t max_tensors_per_model  = kHardMaxTensorsPerModel;
    uint64_t max_elements_per_tensor = kHardMaxElementsPerTensor;
    uint64_t max_total_elements     = kHardMaxTotalElements;
    uint64_t max_workspace_bytes    = kHardMaxWorkspaceBytes;
};

struct MergeRequest {
    std::vector<ModelHeader> models;
    MergeRecipe recipe;
    MergeLimits limits{};
};

// ---------------------------------------------------------------------------
// Result
// ---------------------------------------------------------------------------

struct TensorStats {
    uint64_t elements = 0;
    double min_value = 0.0;
    double max_value = 0.0;
    double mean_abs = 0.0;
    // ||merged|| / mean(||member||); 0 when the denominator is 0.
    double scale = 0.0;
    // Fraction of exactly-zero merged values.
    double sparsity = 0.0;
    // Fraction of elements where non-zero source signs disagree.
    double disagreement = 0.0;
    uint64_t sign_conflicts = 0;
};

struct TensorResult {
    std::string name;
    std::vector<uint64_t> shape;
    TensorDType dtype = TensorDType::F32;
    std::vector<double> values;
    std::string merged_sha256;
    TensorStats stats;
};

struct MergeReport {
    MergeStatus status = MergeStatus::Ok;
    std::string reason; // "OK" / "NODATA:<token>" / "RED:<token>"
    MergeMethod method = MergeMethod::UniformSoup;
    std::string family;
    std::string model_digest;
    std::string recipe_digest;
    std::string receipt_sha256;
    std::vector<TensorResult> tensors; // sorted by name
    uint64_t members_merged = 0;
    uint64_t total_elements = 0;
    uint64_t peak_workspace_bytes = 0;

    bool ok() const noexcept { return status == MergeStatus::Ok; }
};

// Merge all member models of the request. Deterministic: the arithmetic is
// performed in model-id order regardless of declaration order.
MergeReport merge_models(const MergeRequest & request);

// Canonical digests (lowercase SHA-256 hex).
std::string canonical_recipe_digest(const MergeRecipe & recipe);
std::string canonical_model_digest(const MergeReport & report);

// Tamper checks. verify_model_digest also re-hashes every merged payload
// against its stored merged_sha256, so editing a value is detected even
// though the digest itself covers the stored hashes.
bool verify_recipe_digest(const MergeRecipe & recipe, const std::string & digest);
bool verify_model_digest(const MergeReport & report);
bool verify_receipt_digest(const MergeReport & report);

// ---------------------------------------------------------------------------
// Matched controls (synthetic accuracy proxy)
// ---------------------------------------------------------------------------

// Scores are mean cosine similarity against a caller-supplied synthetic
// oracle, in [0, 1] (1 = identical direction). no_merge is the base member
// when the recipe names one, else the first declared model; single_best is the
// highest-weight member (ties: lexicographically smallest model id).
struct ControlScores {
    double merged = 0.0;
    double no_merge = 0.0;
    double single_best = 0.0;
    bool merged_beats_both = false;
    bool synthetic = true;
};

// Evaluate a successful merge against its no-merge and single-best controls.
// Returns all-zero scores when the report is not Ok or the oracle does not
// match the merged tensor names/shapes.
ControlScores evaluate_controls(const MergeRequest & request,
                                const MergeReport & report,
                                const std::vector<TensorDesc> & oracle);

} // namespace merge
} // namespace cyber_llama
