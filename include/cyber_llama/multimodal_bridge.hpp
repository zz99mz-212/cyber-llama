#pragma once

// -----------------------------------------------------------------------------
// Deterministic multimodal projector / bridge prototype (cyber-llama).
//
// Clean-room C++17 policy + math layer for mmproj-style models. It owns:
//   - modality descriptors (image / audio / video) with geometry-derived
//     patch/token counts, merge factor, alignment and merge methods, token cap
//   - projector tensor shape/type metadata for linear and MLP-like projectors
//   - validation against the text model hidden dim / context window
//   - projected token budget, deterministic tile placement and token chunking
//   - rights / policy / signed-command gating (default-deny rights)
//   - deterministic projection math (linear or tanh MLP-like) with finite,
//     norm and scale guards, plus a matched text-only control plan
//   - canonical one-line JSON, self-contained SHA-256 digests and receipts
//
// All vocabularies are fail-closed:
//   OK | NODATA:<reason> | RED:<reason>
// Missing projector and unsupported modality are typed NODATA; invalid shape,
// dimension mismatch, context overrun, tamper, rights/gate denial and norm/scale
// violations are typed RED.
//
// This module performs classical deterministic CPU arithmetic only. It has no
// quantum algorithm, no quantum speedup claim, no physical spacetime claim and
// no llama/ggml/GPU/network dependency (C++17 standard library only).
// -----------------------------------------------------------------------------

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace cyber_llama {
namespace mmbridge {

// -----------------------------------------------------------------------------
// Status / reasons
// -----------------------------------------------------------------------------

enum class MmStatus : int32_t {
    Ok                  = 0,
    InvalidArgument     = -1,
    NonFinite           = -2,
    ShapeMismatch       = -3, // malformed descriptor / tensor / weight shape
    DimensionMismatch   = -4, // encoder / projector / text hidden dim mismatch
    UnsupportedModality = -5, // image/audio/video only
    MissingProjector    = -6, // no projector supplied (NODATA)
    ContextOverrun      = -7, // text + reserve + projected > n_ctx
    TokenBudgetExceeded = -8, // projected tokens exceed a declared cap
    TileBudgetExceeded  = -9, // tile placement exceeds max_tiles
    TamperDetected      = -10, // digest mismatch on spec/weights/plan
    RightsDenied        = -11, // modality right not granted
    GateDenied          = -12, // signed command / policy gate denied
    NormOutOfRange      = -13, // norm or scale guard violated
    UnsupportedProjector = -14, // unknown projector type/arch (NODATA)
};

// Stable reason token: "OK", "NODATA:<token>" or "RED:<token>".
const char * mm_status_reason(MmStatus status) noexcept;

// Execution class tag. Always "classical-cpu-deterministic".
const char * mm_execution_class() noexcept;

// Hard caps. They bound memory and worst-case work; they are not model values.
constexpr uint32_t kMaxMmDim             = 4096;
constexpr uint32_t kMaxMmMlpHidden       = 8192;
constexpr uint32_t kMaxMmPatchCount      = 1u << 20;
constexpr uint32_t kMaxMmProjectTokens   = 65536;
constexpr uint32_t kMaxMmTiles           = 256;
constexpr uint32_t kMaxMmMergeFactor     = 8;
constexpr uint32_t kMaxMmFrames          = 1024;
constexpr uint64_t kMaxMmTensorElements  = 16ull * 1024ull * 1024ull;

// -----------------------------------------------------------------------------
// Vocabulary
// -----------------------------------------------------------------------------

enum class Modality : uint32_t {
    Unknown = 0,
    Image   = 1,
    Audio   = 2,
    Video   = 3,
};

const char * modality_name(Modality modality) noexcept;

enum class AlignmentMethod : uint32_t {
    LinearPatch  = 0, // linear patch projection
    MlpResampler = 1, // MLP-like resampler
    MeanPool     = 2, // mean pooling over patch groups
    SpatialMerge = 3, // 2D spatial merge (or linear merge for audio)
};

const char * alignment_method_name(AlignmentMethod method) noexcept;

enum class MergeMethod : uint32_t {
    Prefix     = 0, // projected tokens prepended to text tokens
    Interleave = 1, // projected tokens interleaved at markers
    Splice     = 2, // projected tokens spliced at a fixed marker
};

const char * merge_method_name(MergeMethod method) noexcept;

enum class ProjectorArchitecture : uint32_t {
    Linear = 0, // y = W1 x + b1
    Mlp    = 1, // h = tanh(W1 x + b1); y = W2 h + b2
};

const char * projector_architecture_name(ProjectorArchitecture arch) noexcept;

enum class ProjectorTensorType : uint32_t {
    F32  = 0,
    F16  = 1,
    BF16 = 2,
    Q8_0 = 3,
};

const char * projector_tensor_type_name(ProjectorTensorType type) noexcept;

// Storage bits per element for a supported type, 0 when unsupported.
uint32_t projector_tensor_bits(ProjectorTensorType type) noexcept;

// -----------------------------------------------------------------------------
// Descriptors
// -----------------------------------------------------------------------------

// Tensor shape/type metadata only; no tensor payload lives here.
// Weight matrices are stored logically as [rows x cols] row-major:
//   Linear: W1 [out_dim x in_dim]
//   Mlp:    W1 [mlp_hidden x in_dim], W2 [out_dim x mlp_hidden]
// `tensor_bytes` (when non-zero) must equal the computed total bytes of weights
// plus biases (if has_bias) at `weight_type`.
struct ProjectorSpec {
    bool present = false;
    ProjectorArchitecture architecture = ProjectorArchitecture::Linear;
    ProjectorTensorType weight_type = ProjectorTensorType::F32;
    uint32_t in_dim = 0;      // encoder embed dim
    uint32_t out_dim = 0;     // text model hidden dim
    uint32_t mlp_hidden = 0;  // > 0 for Mlp; must be 0 for Linear
    bool has_bias = false;
    uint64_t tensor_bytes = 0; // 0 = not provided; otherwise must match
    std::string tensor_sha;    // optional digest of canonical spec (tamper gate)
};

struct ModalityDescriptor {
    Modality modality = Modality::Unknown;

    // Image / video geometry in pixels; audio uses sample_count/stride.
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t patch_size = 0;
    uint32_t frames = 1; // image must be 1; video >= 1; audio must be 1

    // Audio envelope.
    uint32_t sample_count = 0;
    uint32_t audio_frame_stride = 0; // samples per encoder token

    // Raw encoder token count. 0 => derive from geometry/envelope. Non-zero
    // must equal the derived count (a mismatch is RED:shape-mismatch).
    uint32_t patch_count = 0;

    // Encoder output width; must equal projector.in_dim.
    uint32_t embed_dim = 0;

    // Merge factor (>= 1): image/video merges merge_factor^2 patches per token,
    // audio merges merge_factor frames per token.
    uint32_t merge_factor = 1;

    AlignmentMethod alignment = AlignmentMethod::LinearPatch;
    MergeMethod merge = MergeMethod::Prefix;

    // Per-request cap on projected tokens; 0 = no local cap.
    uint32_t token_budget = 0;
};

struct TextModelInfo {
    uint32_t hidden_dim = 0;
    uint32_t n_ctx = 0;
    uint32_t text_tokens = 0;
    uint32_t reserve_tokens = 0; // generation or headroom reserve
};

struct TileConfig {
    uint32_t tile_size = 0;    // 0 => one tile covering the whole frame
    uint32_t tile_overlap = 0; // pixels, must be < tile_size when nonzero
    uint32_t max_tiles = 4;    // total placements (spatial tiles * frames)
};

struct TilePlacement {
    uint32_t index = 0;
    uint32_t frame = 0;
    uint32_t x = 0;
    uint32_t y = 0;
    uint32_t w = 0;
    uint32_t h = 0;
    uint32_t token_offset = 0;
    uint32_t token_count = 0;
};

struct ModalityRights {
    bool allow_image = false;
    bool allow_audio = false;
    bool allow_video = false;
};

bool modality_permitted(const ModalityRights & rights, Modality modality) noexcept;

enum : uint32_t {
    kMmGateModality     = 1u << 0,
    kMmGateRights       = 1u << 1,
    kMmGateProjector    = 1u << 2,
    kMmGateDimension    = 1u << 3,
    kMmGateSignedCommand = 1u << 4,
    kMmGateTokenBudget  = 1u << 5,
    kMmGateContext      = 1u << 6,
    kMmGateTileBudget   = 1u << 7,
};

struct MultimodalPolicy {
    bool require_rights = true;
    bool require_signed_command = false;
    bool signed_command = false;
    // Additional global cap on projected modality tokens; 0 = only descriptor
    // and context caps apply.
    uint32_t max_total_modality_tokens = 0;
};

// -----------------------------------------------------------------------------
// Projector spec helpers
// -----------------------------------------------------------------------------

// Computes total bytes of all tensors (weights + optional biases) at
// spec.weight_type. Returns Ok and writes `out_bytes`, or the typed failure.
MmStatus projector_expected_tensor_bytes(
        const ProjectorSpec & spec,
        uint64_t & out_bytes) noexcept;

// Canonical one-line JSON of structural spec fields (excludes tensor_sha).
std::string projector_spec_canonical_json(const ProjectorSpec & spec);

// SHA-256 of projector_spec_canonical_json(spec), lowercase hex.
std::string projector_spec_sha(const ProjectorSpec & spec);

// Validates structure, caps, expected bytes and (when non-empty) tensor_sha.
// Missing present => MissingProjector; bad arch/type => UnsupportedProjector;
// bad shape/bytes => ShapeMismatch; sha mismatch => TamperDetected.
MmStatus validate_projector_spec(const ProjectorSpec & spec);

// Validates then stamps spec.tensor_sha = projector_spec_sha(spec).
MmStatus bind_projector_spec(ProjectorSpec & spec);

// -----------------------------------------------------------------------------
// Planning
// -----------------------------------------------------------------------------

struct ModalityPlan {
    MmStatus status = MmStatus::InvalidArgument;
    std::string reason;

    bool text_only_control = false;
    bool allowed = false;

    Modality modality = Modality::Unknown;
    AlignmentMethod alignment = AlignmentMethod::LinearPatch;
    MergeMethod merge = MergeMethod::Prefix;

    uint32_t raw_tokens = 0;
    uint32_t merged_tokens = 0;
    uint32_t projected_tokens = 0;
    uint32_t text_tokens = 0;
    uint32_t reserve_tokens = 0;
    uint32_t n_ctx = 0;
    uint32_t context_remaining = 0;
    uint32_t token_budget = 0;
    uint32_t tile_count = 0;
    uint32_t frames = 0;
    uint32_t embed_dim = 0;
    uint32_t hidden_dim = 0;
    uint32_t gate_mask = 0;

    std::string projector_sha;
    std::string plan_sha;
    std::vector<TilePlacement> tiles;
};

// Plans a multimodal insertion. Validation order is deterministic:
// modality -> descriptor geometry/shape -> projector presence/spec ->
// text-model dims -> dimension compatibility -> tamper digests -> gates ->
// merge/token budget -> context -> tile layout.
//
// On failure `out` still carries echoed fields plus status, reason, gate_mask
// and plan_sha; projected_tokens is 0 and allowed is false.
MmStatus plan_multimodal(
        const ModalityDescriptor & desc,
        const ProjectorSpec & projector,
        const TextModelInfo & text,
        const TileConfig & tiles,
        const ModalityRights & rights,
        const MultimodalPolicy & policy,
        ModalityPlan & out,
        const std::string & expected_projector_sha = std::string());

// Matched text-only / no-projector control: validates the same text envelope
// and modality echo, allocates only text+reserve tokens, and never asks for a
// projector or rights.
MmStatus plan_text_only_control(
        const ModalityDescriptor & desc,
        const TextModelInfo & text,
        ModalityPlan & out);

// Canonical one-line JSON of a plan (excludes plan_sha; SHA preimage).
std::string plan_canonical_json(const ModalityPlan & plan);

// SHA-256 of plan_canonical_json(plan), lowercase hex.
std::string mm_plan_sha(const ModalityPlan & plan);

// Recomputes plan_sha. Returns TamperDetected on mismatch.
MmStatus verify_plan(const ModalityPlan & plan);

// -----------------------------------------------------------------------------
// Projection math
// -----------------------------------------------------------------------------

struct ProjectionWeights {
    ProjectorSpec spec;

    // Linear: w1 = out_dim*in_dim; b1 = has_bias ? out_dim : 0.
    // Mlp:    w1 = mlp_hidden*in_dim; w2 = out_dim*mlp_hidden;
    //         b1 = has_bias ? mlp_hidden : 0; b2 = has_bias ? out_dim : 0.
    std::vector<float> w1;
    std::vector<float> b1;
    std::vector<float> w2;
    std::vector<float> b2;

    // Optional integrity digest over spec + raw weight/bias bit patterns.
    std::string sha256;
};

struct ProjectionGuard {
    bool check_norm_scale = true;
    double max_weight_abs = 1e4;
    double max_input_l2_norm = 1e3;
    double max_output_abs = 1e4;
    double max_output_l2_norm = 1e5;
};

struct ProjectionReport {
    MmStatus status = MmStatus::InvalidArgument;
    std::string reason;
    uint32_t n_tokens = 0;
    uint32_t in_dim = 0;
    uint32_t out_dim = 0;
    double input_l2_max = 0.0;
    double output_l2_max = 0.0;
    double output_abs_max = 0.0;
    bool all_finite = false;
    std::string weights_sha;
    std::string output_sha;
};

// SHA-256 over the canonical spec JSON and little-endian float bit patterns.
std::string projection_weights_sha(const ProjectionWeights & weights);

// Validates shapes and finiteness; returns ShapeMismatch for size corruption,
// NonFinite for NaN/Inf, TamperDetected on optional sha256 mismatch.
MmStatus validate_projection_weights(const ProjectionWeights & weights);

// Stamps weights.sha256 after validation.
MmStatus bind_projection_weights(ProjectionWeights & weights);

// SHA-256 over the output token floats (little-endian), lowercase hex.
std::string projection_output_sha(const std::vector<float> & out);

// Deterministic projection of `n_tokens` vectors of width spec.in_dim into
// `out` (n_tokens * spec.out_dim row-major). Linear: y = W1 x + b1.
// MLP-like: h = tanh(W1 x + b1), y = W2 h + b2. On failure `out` is cleared
// and `report` (when provided) records the typed status/reason.
MmStatus project_tokens(
        const ProjectionWeights & weights,
        const float * input,
        uint32_t n_tokens,
        const ProjectionGuard & guard,
        std::vector<float> & out,
        ProjectionReport * report = nullptr);

// -----------------------------------------------------------------------------
// Canonical JSON / receipts
// -----------------------------------------------------------------------------

std::string mm_sha256_hex(const void * data, size_t len);
std::string mm_sha256_hex(const std::string & data);

struct MultimodalReceipt {
    MmStatus status = MmStatus::InvalidArgument;
    std::string reason;
    bool allowed = false;
    bool text_only_control = false;
    Modality modality = Modality::Unknown;
    AlignmentMethod alignment = AlignmentMethod::LinearPatch;
    MergeMethod merge = MergeMethod::Prefix;
    uint32_t raw_tokens = 0;
    uint32_t projected_tokens = 0;
    uint32_t text_tokens = 0;
    uint32_t reserve_tokens = 0;
    uint32_t n_ctx = 0;
    uint32_t context_remaining = 0;
    uint32_t token_budget = 0;
    uint32_t tile_count = 0;
    uint32_t gate_mask = 0;
    std::string projector_sha;
    std::string plan_sha;
    std::string receipt_sha; // SHA-256 of canonical JSON without receipt_sha
};

// Verifies the plan digest, mirrors its fields into a receipt and seals it.
// Returns TamperDetected (and seals a denied receipt) if plan_sha mismatches;
// otherwise returns plan.status.
MmStatus emit_plan_receipt(
        const ModalityPlan & plan,
        MultimodalReceipt & out);

// Canonical one-line receipt JSON including receipt_sha.
std::string receipt_canonical_json(const MultimodalReceipt & receipt);

} // namespace mmbridge
} // namespace cyber_llama
