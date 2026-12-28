// SPDX-License-Identifier: MIT
// Provenance-Declaration: cyber-llama fork addition (commit 128a487c7, module kv_attention_eval; rights MIT-llama-fork; base LICENSE MIT, NOTICE.cyber.md).
// Origin: standard-engineering (deterministic attention-output evaluation harness over standard metrics).
// Clean-room: authored for cyber-llama from published algorithms, standard mathematics, public specifications and concept-level design notes; no third-party or sibling-repository code copied (NOTICE.cyber.md section 2).
// Provenance note: author declaration observed on disk; not an independent legal attestation.
#pragma once

// -----------------------------------------------------------------------------
// R240 clean-room deterministic FULL ATTENTION-OUTPUT evaluation harness for KV
// compression.
//
// This module measures what a compressed KV cache does to the attention output,
// not only to K logits:
//   - exact reference and reconstructed softmax probabilities (causal mask),
//   - softmax KL / total variation / Jensen-Shannon divergence,
//   - top-k attention overlap and retention,
//   - entropy shift,
//   - V-weighted attention output relative error and cosine,
//   - downstream proxy-logit relative error and cosine,
//   - K/V tensor reconstruction error, encoded bytes and compression ratio.
//
// CLASSICAL scalar CPU only. C++17 standard library only. No GPU, network,
// wall-clock, quantum, physical-spacetime or live-model-quality claim. Synthetic
// fixtures are explicitly labelled SYNTHETIC. Optional captured KV rows are
// labelled OBSERVED only when a bounded read-only KVEX0001 parse succeeds, and
// NODATA:<reason> otherwise. Raw captured model data is never copied or
// committed by this module.
//
// Fail-closed status tokens:
//   Ok       -> "OBSERVED"
//   NoData   -> "NODATA:<reason>"
//   Rejected -> "RED:<reason>"
//
// Layout contract:
//   keys/values/query are float32 row-major [layer][head][...][dim], where the
//   KV token axis is `shape.tokens` and the query axis is `queries`.
//
// Determinism contract:
//   - all reductions are double precision, in a fixed loop order,
//   - ties in top-k selection break by ascending token index,
//   - canonical JSON uses a fixed key order and "%.17g" doubles,
//   - receipts are SHA-256 sealed over the canonical JSON and can be verified.
// -----------------------------------------------------------------------------

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace cyber_llama {
namespace kvae {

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

// Floor used by KL/JS when a reconstructed probability is exactly zero while
// the reference probability is positive. It is finite by construction; the
// divergence is therefore a bounded, documented estimate, not infinity.
constexpr double kProbabilityFloor = 1.0e-12;

// -----------------------------------------------------------------------------
// Shape and input
// -----------------------------------------------------------------------------

struct AttentionShape {
    uint32_t layers = 0;
    uint32_t heads = 0;
    uint32_t tokens = 0;
    uint32_t dim = 0;

    bool consistent() const noexcept;
    size_t kv_elements() const noexcept; // layers * heads * tokens * dim
};

struct AttentionInput {
    AttentionShape shape;

    // [layer][head][token][dim]
    std::vector<float> keys;
    std::vector<float> values;

    // Queries per layer and head. 0 means "derive one deterministic query at
    // the last token". query/query_positions may be empty and are then derived
    // deterministically from query_seed.
    uint32_t queries = 0;
    std::vector<float> query;              // [layer][head][query][dim]
    std::vector<uint32_t> query_positions; // size queries; each < tokens

    uint64_t query_seed = 0x5232343051564531ULL; // "R240QVE1"
    double scale = 0.0; // 0 -> 1/sqrt(dim)
    bool causal = true;

    std::string data_provenance = "SYNTHETIC";
    std::string query_provenance = "SYNTHETIC";
};

// Fills missing queries/positions deterministically:
//   queries == 0          -> one query per layer/head at position tokens-1,
//   query empty           -> seeded pseudo-random vectors in [-1, 1],
//   positions empty       -> 0..tokens-1 when queries == tokens, otherwise
//                            evenly spread ending at tokens-1.
// Existing non-empty fields are validated, never overwritten.
Status resolve_attention_queries(AttentionInput & input);

// Validates shape, sizes, finiteness, positions and top-k-independent fields.
Status validate_attention_input(const AttentionInput & input,
                                std::string * detail = nullptr);

double attention_scale(const AttentionInput & input) noexcept;

// -----------------------------------------------------------------------------
// Synthetic fixtures (explicitly SYNTHETIC)
// -----------------------------------------------------------------------------

enum class AttentionPattern : int32_t {
    Clustered = 0,
    LowRank = 1,
    Outlier = 2,
    Periodic = 3,
    HighEntropy = 4,
    Needle = 5,
};

const char * attention_pattern_name(AttentionPattern pattern) noexcept;

struct SyntheticAttentionSpec {
    AttentionPattern pattern = AttentionPattern::Clustered;
    uint32_t layers = 2;
    uint32_t heads = 2;
    uint32_t tokens = 16;
    uint32_t queries = 4;
    uint32_t dim = 8;
    uint64_t seed = 0x5232343053564E31ULL; // "R240SN1"
    uint32_t clusters = 4;
    uint32_t low_rank = 2;
    uint32_t needles = 2;
    double noise = 0.02;
    double outlier_scale = 24.0;
    double needle_scale = 20.0;
};

AttentionInput make_synthetic_attention_input(const SyntheticAttentionSpec & spec);

// -----------------------------------------------------------------------------
// Exact attention trace
// -----------------------------------------------------------------------------

struct AttentionQueryTrace {
    uint32_t layer = 0;
    uint32_t head = 0;
    uint32_t query = 0;
    uint32_t position = 0;
    uint32_t visible = 0;
    std::vector<double> probabilities; // size tokens, masked entries are 0
    std::vector<double> output;        // size dim
    double entropy = 0.0;             // natural log
};

struct AttentionTrace {
    AttentionShape shape;
    uint32_t queries = 0;
    double scale = 0.0;
    bool causal = true;
    std::vector<AttentionQueryTrace> rows; // layer-major, head-major, query-major
};

// Exact softmax attention in double precision. The input must already have
// resolved queries (call resolve_attention_queries first).
Status compute_attention_trace(const AttentionInput & input,
                               AttentionTrace & out);

// -----------------------------------------------------------------------------
// Distribution divergence
// -----------------------------------------------------------------------------

struct DistributionDivergence {
    uint32_t top_k = 0;
    double softmax_kl = 0.0;   // KL(ref || rec), nats
    double softmax_tv = 0.0;   // 0.5 * L1
    double softmax_js = 0.0;   // Jensen-Shannon, nats
    double topk_overlap = 0.0; // |topk(ref) & topk(rec)| / k
    double topk_retention = 0.0; // mass_rec(topk(ref)) / mass_ref(topk(ref))
    double entropy_shift = 0.0;  // H(rec) - H(ref)
};

// Normalizes the inputs, requires equal nonzero lengths, finite nonnegative
// entries and 1 <= top_k <= size. Used by the evaluator and by tests.
Status compare_attention_distributions(const std::vector<double> & ref,
                                       const std::vector<double> & rec,
                                       uint32_t top_k,
                                       DistributionDivergence & out);

// -----------------------------------------------------------------------------
// Codec callbacks
// -----------------------------------------------------------------------------

struct CodecOutput {
    Status status;
    uint64_t encoded_bytes = 0;
    std::vector<float> keys;   // [tokens][dim]
    std::vector<float> values; // [tokens][dim]
};

// One callback receives one [tokens][dim] K block and the matching V block.
// Joint codecs may share metadata between K and V; encoded_bytes is the total
// wire size for both.
using AttentionCodecCallback = std::function<CodecOutput(
    const float * keys, const float * values, uint32_t tokens, uint32_t dim)>;

struct AttentionCodecEntry {
    std::string id;
    std::string family;
    std::string description;
    bool lossless_control = false;
    bool synthetic_baseline = true;
    AttentionCodecCallback callback;
};

class AttentionCodecRegistry {
public:
    Status add(const AttentionCodecEntry & entry);
    const AttentionCodecEntry * find(const std::string & id) const;
    const std::vector<AttentionCodecEntry> & entries() const noexcept {
        return entries_;
    }
    size_t size() const noexcept { return entries_.size(); }

private:
    std::vector<AttentionCodecEntry> entries_;
};

// Built-in classical controls/codecs:
//   identity_fp32 (lossless control), fp16, naive_int8, naive_int4,
//   rotate_int8, rotate_int4, v_only_int8, k_only_int8, kvql_sign1_int8.
// ASTR/SHARD/KVQL-family headers can be adapted through the callback type
// without changing this module; see the implementation notes in the .cpp.
AttentionCodecRegistry make_control_codec_set();

CodecOutput codec_identity(const float * keys, const float * values,
                           uint32_t tokens, uint32_t dim);
CodecOutput codec_fp16(const float * keys, const float * values,
                       uint32_t tokens, uint32_t dim);
CodecOutput codec_naive_quant(const float * keys, const float * values,
                             uint32_t tokens, uint32_t dim, uint32_t bits);
CodecOutput codec_rotate_quant(const float * keys, const float * values,
                              uint32_t tokens, uint32_t dim, uint32_t bits);
CodecOutput codec_v_only_quant(const float * keys, const float * values,
                              uint32_t tokens, uint32_t dim, uint32_t bits);
CodecOutput codec_k_only_quant(const float * keys, const float * values,
                              uint32_t tokens, uint32_t dim, uint32_t bits);
CodecOutput codec_kvql_like(const float * keys, const float * values,
                           uint32_t tokens, uint32_t dim);

// -----------------------------------------------------------------------------
// Metrics
// -----------------------------------------------------------------------------

struct AttentionQualityMetrics {
    bool defined = false;
    uint32_t blocks = 0;
    uint32_t queries = 0;
    uint32_t top_k = 0;

    double key_relative_frobenius = 0.0;
    double value_relative_frobenius = 0.0;

    double softmax_kl = 0.0;
    double softmax_tv = 0.0;
    double softmax_js = 0.0;
    double topk_overlap = 0.0;
    double topk_retention = 0.0;
    double entropy_shift = 0.0;

    double output_relative_error = 0.0; // V-weighted attention output
    double output_cosine = 0.0;
    double logits_relative_error = 0.0; // deterministic downstream proxy
    double logits_cosine = 0.0;

    uint64_t raw_bytes = 0;
    uint64_t encoded_bytes = 0;
    double compression_ratio = 0.0;
};

std::string metrics_canonical_json(const AttentionQualityMetrics & metrics);
std::string metrics_sha256(const AttentionQualityMetrics & metrics);

// -----------------------------------------------------------------------------
// Pareto analysis
// -----------------------------------------------------------------------------

enum class ParetoMetric : int32_t {
    OutputRelativeError = 0,
    SoftmaxKl = 1,
    SoftmaxTv = 2,
};

const char * pareto_metric_name(ParetoMetric metric) noexcept;

struct ParetoPoint {
    std::string id;
    double error = 0.0; // lower is better
    double ratio = 0.0; // higher is better
};

struct DominanceRelation {
    std::string dominator;
    std::string dominated;
};

struct ParetoRankEntry {
    std::string id;
    uint32_t error_rank = 0;  // 1-based ordinal by (error asc, ratio desc, id)
    uint32_t pareto_rank = 0; // 1 = nondominated frontier
    bool on_frontier = false;
    uint32_t dominated_by = 0;
};

struct ParetoAnalysis {
    std::vector<std::string> frontier_ids;
    std::vector<DominanceRelation> dominance;
    std::vector<ParetoRankEntry> ranking;
};

ParetoAnalysis analyze_pareto(const std::vector<ParetoPoint> & points);

// -----------------------------------------------------------------------------
// Evaluator
// -----------------------------------------------------------------------------

struct AttentionEvalConfig {
    uint32_t top_k = 4;
    std::string control_id = "identity_fp32";
    bool require_lossless_control = true;
    double control_max_output_error = 1.0e-12;
    double control_max_softmax_kl = 1.0e-12;
    double control_ratio_tolerance = 1.0e-12;
    uint32_t proxy_logits = 8;
    ParetoMetric pareto_metric = ParetoMetric::OutputRelativeError;
};

struct CodecEvalRow {
    std::string codec_id;
    std::string family;
    bool synthetic_baseline = true;
    bool is_control = false;
    Status status;
    AttentionQualityMetrics metrics;
    std::string metrics_sha256;
};

struct AttentionEvalRequest {
    AttentionInput input;
    std::vector<std::string> codec_ids; // empty = every registry entry
    AttentionEvalConfig config;
};

struct AttentionEvalReport {
    Status status;
    std::string execution_class = "classical-cpu-deterministic";
    std::string scope;
    std::string data_provenance = "SYNTHETIC";
    std::string query_provenance = "SYNTHETIC";
    std::string fixture_label = "SYNTHETIC";
    std::string keys_sha256;
    std::string values_sha256;
    std::string queries_sha256;
    std::string control_id;
    bool control_defined = false;
    bool control_matched = false;
    std::vector<CodecEvalRow> rows;
    ParetoAnalysis pareto;
    std::string receipt_json;
    std::string receipt_sha256;
};

AttentionEvalReport evaluate_attention_compression(
        const AttentionEvalRequest & request,
        const AttentionCodecRegistry & registry);

AttentionEvalReport evaluate_attention_fixture(
        const AttentionInput & input,
        const AttentionCodecRegistry & registry,
        const AttentionEvalConfig & config = AttentionEvalConfig{});

// -----------------------------------------------------------------------------
// Canonical JSON + SHA-256 receipt helpers
// -----------------------------------------------------------------------------

std::string sha256_hex(const void * data, size_t len);
std::string sha256_hex(const std::string & bytes);
std::string tensor_sha256(const std::vector<float> & tensor);

std::string report_canonical_json(const AttentionEvalReport & report);
std::string report_seal_sha256(const AttentionEvalReport & report);
bool verify_report_seal(const AttentionEvalReport & report);

// -----------------------------------------------------------------------------
// Bounded read-only captured KV reader (KVEX0001)
// -----------------------------------------------------------------------------
//
// The optional capture bundle produced by the R214 capture tool. This module
// only reads it; it never writes or embeds raw model data.
//
// Layout (little-endian):
//   [0..8)   magic "KVEX0001"
//   [8..36)  7 x u32: version=1, n_slots, n_cells, n_head_kv, head_dim,
//            v_trans, reserved
//   per slot: 3 x u32 attn_slot, rows, cols;
//             K f32 [rows][cols], V f32 [rows][cols]
//   cols must equal n_head_kv * head_dim, and the file must end exactly.
//
// A missing/unreadable file is NODATA:capture-missing-or-unreadable. A present
// but malformed file is RED:<reason>. A successful parse is OBSERVED.

constexpr size_t kCapturedKvHeaderBytes = 8 + 7 * 4;

struct CaptureLimits {
    uint64_t max_file_bytes = 64ull * 1024ull * 1024ull;
    uint32_t max_slots = 256;
    uint32_t max_cells = 1u << 20;
    uint32_t max_cols = 1u << 20;
    uint64_t max_elements = 1ull << 26;
};

struct CapturedKvSlot {
    uint32_t attn_slot = 0;
    uint32_t rows = 0;
    uint32_t cols = 0;
    std::vector<float> keys;   // [rows][cols], token-major
    std::vector<float> values; // [rows][cols], token-major
};

struct CapturedKvBundle {
    uint32_t slots = 0;
    uint32_t cells = 0;
    uint32_t n_head_kv = 0;
    uint32_t head_dim = 0;
    uint32_t v_trans = 0;
    std::vector<CapturedKvSlot> layers;
    std::string source;
    uint64_t file_bytes = 0;
    std::string sha256;
};

struct CapturedKvResult {
    Status status;
    CapturedKvBundle bundle;
};

std::string default_capture_path();

CapturedKvResult parse_captured_kv(const uint8_t * data, size_t len,
                                   const std::string & source,
                                   const CaptureLimits & limits = {});

CapturedKvResult load_captured_kv_file(const std::string & path,
                                      const CaptureLimits & limits = {});

struct CaptureQuerySpec {
    uint32_t queries = 1; // 0 -> 1
    uint64_t seed = 0x5232343051564531ULL;
    bool spread_positions = false; // else every query sits at the last token
};

// Converts one captured slot [rows][head_dim*n_head_kv] (token-major) into the
// [layer=1][head][token][dim] AttentionInput layout. K/V are OBSERVED captured
// data; queries are deterministic SYNTHETIC vectors from the seed.
Status make_capture_attention_input(const CapturedKvBundle & bundle,
                                    uint32_t slot_index,
                                    const CaptureQuerySpec & spec,
                                    AttentionInput & out);

} // namespace kvae
} // namespace cyber_llama
