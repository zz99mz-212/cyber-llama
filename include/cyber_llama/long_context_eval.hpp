// SPDX-License-Identifier: MIT
// Provenance-Declaration: cyber-llama fork addition (commit 128a487c7, module long_context_eval; rights MIT-llama-fork; base LICENSE MIT, NOTICE.cyber.md).
// Origin: standard-engineering (deterministic long-context/retrieval evaluation harness).
// Clean-room: authored for cyber-llama from published algorithms, standard mathematics, public specifications and concept-level design notes; no third-party or sibling-repository code copied (NOTICE.cyber.md section 2).
// Provenance note: author declaration observed on disk; not an independent legal attestation.
#pragma once

// -----------------------------------------------------------------------------
// R252 clean-room deterministic long-context / needle retrieval evaluation
// prototype for KV compression policies.
//
// CLASSICAL scalar CPU only. Standard C++17 library only. No GPU, network,
// wall-clock, quantum, or physical-spacetime claim. Synthetic fixtures are
// explicitly labelled "SYNTHETIC"; their metrics are prototype measurements on
// synthetic data and are NOT live model accuracy.
//
// What this measures:
//   - deterministic needle-in-haystack context retrieval tasks across context
//     lengths, needle depths/positions, entities and query paraphrases,
//   - query/key retrieval scoring (dot product + softmax over retained KV rows),
//   - evidence attention preservation versus the lossless reference and
//     evidence-token recall,
//   - an evidence answer extraction proxy: the top-1 retained token text is
//     compared with the expected answer token when its probability clears the
//     configured threshold,
//   - bytes / compression ratio and matched truncation controls at the same
//     encoded-byte budget.
//
// Policies:
//   - LosslessBaseline: required control. Identity over all tokens and raw KV
//     bytes; an optional kv_codec may be supplied but must reconstruct every
//     row bit-exactly within the raw byte count or the report is RED.
//   - KvCodec: callback receiving the task KV cache (keys + values) and
//     returning compressed rows with original token indices and encoded bytes.
//   - ContextTransform: callback receiving the full ContextTask and returning
//     compressed rows (token eviction/reordering-free selection or key edits).
//   - TruncationControl: built-in prefix/suffix truncation at a token count;
//     its encoded bytes are keep_tokens * raw_token_bytes.
//   - MatchedTruncation: when enabled, each non-control policy gets an implied
//     control retaining floor(encoded_bytes / raw_token_bytes) tokens from the
//     configured side, so codec quality can be compared at a matched budget.
//
// Fail-closed status tokens:
//   Ok       -> "OBSERVED"
//   NoData   -> "NODATA:<reason>"
//   Rejected -> "RED:<reason>"
//
// Determinism contract:
//   - all reductions are double precision in fixed row/dimension order,
//   - attention ties break by ascending original token index,
//   - compressed token_indices must be strictly increasing and unique,
//   - canonical JSON uses fixed key order and "%.17g" doubles,
//   - receipts are SHA-256 sealed over the canonical report JSON and verifiable.
//
// Integration seams:
//   - Wrap an existing KV codec (for example a Plan 50 STR-KV / low-rank /
//     quantizing codec) in Policy::kv_codec: copy incoming rows, run the codec
//     on the key/value tensors, emit surviving original token indices and an
//     honest encoded byte count.
//   - A server/eval harness can feed live prompt-derived KV rows through the
//     same callback seam and replace synthetic fixtures with explicitly
//     provenance-labelled tasks; this prototype never fabricates live results.
// -----------------------------------------------------------------------------

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace cyber_llama {
namespace lce {

// -----------------------------------------------------------------------------
// Module metadata
// -----------------------------------------------------------------------------

const char * execution_class() noexcept;
const char * scope_note() noexcept;
const char * module_version() noexcept;

// -----------------------------------------------------------------------------
// Status / typed absence
// -----------------------------------------------------------------------------

enum class StatusCode : int32_t {
    Ok = 0,
    NoData = 1,
    Rejected = 2,
};

struct Status {
    StatusCode code = StatusCode::Ok;
    std::string reason;

    bool ok() const noexcept { return code == StatusCode::Ok; }
    std::string token() const;
};

Status make_ok();
Status make_nodata(const std::string & reason);
Status make_rejected(const std::string & reason);

const char * status_code_name(StatusCode code) noexcept;

// -----------------------------------------------------------------------------
// Context task
// -----------------------------------------------------------------------------

// Token entries carry text for evidence answer extraction and float32 K/V rows
// for retrieval scoring. key and value must be finite and have the same size.
struct ContextToken {
    std::string text;
    std::vector<float> key;
    std::vector<float> value;
    bool is_evidence = false;
    bool is_answer = false;
};

// A single retrieval task. `context_length` must equal tokens.size().
// `evidence_token_indices` must be non-empty, strictly increasing, in bounds,
// point at tokens flagged is_evidence, and include answer_token_index.
struct ContextTask {
    std::string task_id;
    std::string provenance = "SYNTHETIC";
    std::string fixture_label = "SYNTHETIC";
    uint32_t context_length = 0;
    double depth = 0.0; // [0, 1], metadata for depth buckets
    uint32_t needle_position = 0;
    uint32_t needle_token_count = 0;
    uint32_t entity_id = 0;
    uint32_t paraphrase_id = 0;
    std::vector<ContextToken> tokens;
    std::string query_text;
    std::vector<float> query_key;
    std::string expected_answer;
    uint32_t answer_token_index = 0;
    std::vector<uint32_t> evidence_token_indices;
};

Status validate_task(const ContextTask & task, std::string * detail = nullptr);

// -----------------------------------------------------------------------------
// Deterministic synthetic fixtures (explicitly SYNTHETIC)
// -----------------------------------------------------------------------------

constexpr uint64_t kDefaultSeed = 0x523235324C434531ULL; // "R252LCE1"

struct SyntheticTaskSpec {
    uint32_t context_length = 64; // >= 8, <= 1048576
    double depth = 0.5;           // [0, 1]
    int32_t needle_position = -1; // >= 0 overrides depth-derived position
    uint32_t entity_id = 0;
    uint32_t paraphrase_id = 0;
    uint64_t seed = kDefaultSeed;
    uint32_t key_dim = 8; // 1..256; value dim equals key dim
    std::string task_id;  // empty -> generated deterministic id
};

struct TaskResult {
    Status status;
    ContextTask task;
};

TaskResult make_synthetic_task(const SyntheticTaskSpec & spec);

struct SyntheticSuiteSpec {
    std::vector<uint32_t> lengths = {64};
    std::vector<double> depths = {0.0, 0.5, 1.0};
    std::vector<uint32_t> entities = {0};
    std::vector<uint32_t> paraphrases = {0};
    uint64_t seed = kDefaultSeed;
    uint32_t key_dim = 8;
};

struct SuiteResult {
    Status status;
    std::vector<ContextTask> tasks;
};

// Dimensions are sorted ascending and deduplicated for deterministic order.
SuiteResult make_synthetic_suite(const SyntheticSuiteSpec & spec);

// -----------------------------------------------------------------------------
// KV cache / compression callbacks
// -----------------------------------------------------------------------------

struct KvCache {
    uint32_t token_count = 0;
    uint32_t key_dim = 0;
    uint32_t value_dim = 0;
    std::vector<float> keys;   // row-major [token_count][key_dim]
    std::vector<float> values; // row-major [token_count][value_dim]
};

// Result of a KV codec or compressed context transform. token_indices maps
// each output row back to its original context token index and must be
// strictly increasing. keys/values are row-major [rows][dim].
struct CompressedContext {
    Status status;
    uint64_t encoded_bytes = 0;
    std::vector<uint32_t> token_indices;
    std::vector<float> keys;
    std::vector<float> values;
};

using KvCodecCallback = std::function<CompressedContext(const KvCache &)>;
using ContextTransformCallback =
    std::function<CompressedContext(const ContextTask &)>;

Status task_to_kv_cache(const ContextTask & task, KvCache & out);

uint64_t raw_token_bytes(const ContextTask & task) noexcept;
uint64_t raw_kv_bytes(const ContextTask & task) noexcept;

// -----------------------------------------------------------------------------
// Policies
// -----------------------------------------------------------------------------

enum class PolicyKind : int32_t {
    LosslessBaseline = 0,
    KvCodec = 1,
    ContextTransform = 2,
    TruncationControl = 3,
};

enum class TruncationSide : int32_t {
    KeepPrefix = 0,
    KeepSuffix = 1,
};

const char * policy_kind_name(PolicyKind kind) noexcept;
const char * truncation_side_name(TruncationSide side) noexcept;

bool is_control_policy_kind(PolicyKind kind) noexcept;

struct Policy {
    std::string id;
    PolicyKind kind = PolicyKind::KvCodec;
    KvCodecCallback kv_codec;                   // KvCodec (and optional baseline)
    ContextTransformCallback context_transform; // ContextTransform
    uint32_t truncation_keep_tokens = 0;        // TruncationControl
    TruncationSide truncation_side = TruncationSide::KeepSuffix;
};

Policy make_lossless_policy(const std::string & id = "lossless");
Policy make_truncation_policy(
    const std::string & id, uint32_t keep_tokens,
    TruncationSide side = TruncationSide::KeepSuffix);

// -----------------------------------------------------------------------------
// Request / report
// -----------------------------------------------------------------------------

struct EvalRequest {
    std::vector<ContextTask> tasks;
    std::vector<Policy> policies;

    // Top-1 probability required before the proxy extracts a token as answer.
    double answer_probability_threshold = 0.25;
    // Reference evidence attention must exceed this mass and this lift over the
    // uniform evidence fraction (evidence_count / token_count), else the task
    // has no evidence signal and is typed NODATA:no-evidence-signal.
    double min_reference_evidence_mass = 1.0e-6;
    double min_reference_evidence_lift = 1.0;

    bool include_matched_truncation = true;
    TruncationSide matched_truncation_side = TruncationSide::KeepSuffix;
};

struct TaskPolicyResult {
    std::string task_id;
    std::string policy_id;
    PolicyKind policy_kind = PolicyKind::LosslessBaseline;
    bool is_control = false;
    bool is_matched_control = false;
    std::string matched_policy_id;

    Status status;
    bool metrics_defined = false;
    bool bytes_valid = false;

    uint32_t context_length = 0;
    uint32_t retained_tokens = 0;
    uint64_t raw_bytes = 0;
    uint64_t encoded_bytes = 0;
    double compression_ratio = 0.0;
    double retained_fraction = 0.0;

    uint32_t evidence_total = 0;
    uint32_t evidence_retained = 0;
    double evidence_recall = 0.0;
    double reference_evidence_mass = 0.0;
    double reference_evidence_lift = 0.0;
    double compressed_evidence_mass = 0.0;
    double evidence_attention_preservation = 0.0;

    double answer_probability = 0.0;
    double top1_probability = 0.0;
    double answer_reciprocal_rank = 0.0;
    bool answer_token_retained = false;
    bool answer_extracted = false;
    bool retrieval_correct = false;
    std::string extracted_answer;
    std::string expected_answer;

    double depth = 0.0;
    uint32_t entity_id = 0;
    uint32_t paraphrase_id = 0;
};

struct DepthBucketMetrics {
    double depth = 0.0;
    uint32_t tasks = 0; // metrics-defined tasks in this bucket
    double retrieval_accuracy = 0.0;
    double evidence_recall = 0.0;
    double evidence_attention_preservation = 0.0;
};

struct LengthBucketMetrics {
    uint32_t context_length = 0;
    uint32_t tasks = 0; // metrics-defined tasks in this bucket
    double retrieval_accuracy = 0.0;
    double evidence_recall = 0.0;
    double evidence_attention_preservation = 0.0;
};

struct PolicyAggregate {
    std::string policy_id;
    PolicyKind policy_kind = PolicyKind::LosslessBaseline;
    bool is_control = false;
    bool is_matched_control = false;
    std::string matched_policy_id;

    bool metrics_defined = false;
    uint32_t tasks_total = 0;
    uint32_t tasks_defined = 0;
    uint32_t tasks_nodata = 0;
    uint32_t tasks_rejected = 0;

    double retrieval_accuracy = 0.0;
    double evidence_recall = 0.0;
    double evidence_attention_preservation = 0.0;
    double min_evidence_attention_preservation = 0.0;
    double answer_reciprocal_rank = 0.0;
    double mean_retained_fraction = 0.0;

    bool bytes_defined = false;
    uint64_t total_raw_bytes = 0;
    uint64_t total_encoded_bytes = 0;
    double overall_compression_ratio = 0.0;
    double mean_compression_ratio = 0.0;

    std::vector<DepthBucketMetrics> by_depth;
    std::vector<LengthBucketMetrics> by_length;
};

struct EvalReport {
    Status status;
    std::string module_version;
    std::string execution_class;
    std::string scope;
    std::string provenance_label = "SYNTHETIC";
    bool synthetic = false;

    double answer_probability_threshold = 0.0;
    double min_reference_evidence_mass = 0.0;
    double min_reference_evidence_lift = 0.0;
    bool matched_truncation_enabled = false;
    TruncationSide matched_truncation_side = TruncationSide::KeepSuffix;

    std::string tasks_sha256;
    std::vector<PolicyAggregate> policies;
    std::vector<TaskPolicyResult> task_results;

    std::string receipt_json;
    std::string receipt_sha256;
};

// Structural/input guards and all evaluation failure modes are reported in
// report.status with typed NODATA/RED tokens. A sealed receipt is always set.
EvalReport evaluate_long_context(const EvalRequest & request);

// -----------------------------------------------------------------------------
// Canonical JSON + SHA-256 receipt helpers
// -----------------------------------------------------------------------------

std::string sha256_hex(const void * data, size_t len);
std::string sha256_hex(const std::string & bytes);
std::string task_canonical_json(const ContextTask & task);
std::string task_sha256(const ContextTask & task);
std::string report_canonical_json(const EvalReport & report);
std::string report_seal_sha256(const EvalReport & report);
bool verify_report_seal(const EvalReport & report);

} // namespace lce
} // namespace cyber_llama
