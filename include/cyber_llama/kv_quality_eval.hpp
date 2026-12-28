#pragma once

// -----------------------------------------------------------------------------
// R188 clean-room deterministic KV-compression quality / Pareto evaluation
// harness prototype.
//
// CLASSICAL scalar CPU only. Standard C++17 library only; no GPU, network,
// wall-clock, quantum or physical-spacetime claim. Synthetic fixtures are
// explicitly labelled "SYNTHETIC"; results from them are NOT evidence of live
// model quality. Optional file/env snapshot readers are bounded and fail closed
// with typed NODATA/RED statuses.
//
// Fail-closed status tokens:
//   Ok       -> "OBSERVED"
//   NoData   -> "NODATA:<reason>"
//   Rejected -> "RED:<reason>"
//
// Evaluator contract:
//   - Keys are a [heads][tokens][dim] float32 tensor; queries are
//     [heads][queries][dim] (the `tokens` field of a query tensor is the number
//     of queries).
//   - A codec callback receives the exact keys tensor and returns a
//     reconstruction tensor, an encoded byte count, and a Status.
//   - A matched lossless control (default id "none") must be present and must
//     reconstruct bit-exactly with raw fp32 bytes (ratio 1.0); otherwise the
//     report fails closed.
//   - Pareto objective: minimise relative Frobenius error and maximise
//     compression ratio (raw fp32 bytes / encoded bytes).
// -----------------------------------------------------------------------------

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace cyber_llama {
namespace kvqe {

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
// KV tensor and synthetic generators
// -----------------------------------------------------------------------------

// Row-major [head][token][dim] float32 tensor. For a query tensor the `tokens`
// field holds the number of queries.
struct KvTensor {
    uint32_t heads = 0;
    uint32_t tokens = 0;
    uint32_t dim = 0;
    std::vector<float> data;

    size_t elements() const noexcept;
    bool shape_consistent() const noexcept;
    float * row(uint32_t head, uint32_t token) noexcept;
    const float * row(uint32_t head, uint32_t token) const noexcept;
};

// Validates shape and finiteness. Empty/shape-inconsistent/nonfinite inputs are
// typed; see the module tests and implementation for exact reason tokens.
Status validate_tensor(const KvTensor & tensor, const std::string & label);
Status validate_queries_keys(const KvTensor & queries, const KvTensor & keys);

enum class KvPattern : int32_t {
    Clustered = 0,
    LowRank = 1,
    Outlier = 2,
    Periodic = 3,
    HighEntropy = 4,
    NeedleInHaystack = 5,
};

const char * pattern_name(KvPattern pattern) noexcept;

struct SyntheticSpec {
    KvPattern pattern = KvPattern::Clustered;
    uint32_t heads = 2;
    uint32_t tokens = 32;
    uint32_t queries = 4;
    uint32_t dim = 16;
    uint64_t seed = 0x5231383853564531ULL; // "R188SVE1"
    uint32_t clusters = 4;
    uint32_t low_rank = 2;
    uint32_t needles = 2;
    double noise = 0.02;
    double outlier_scale = 48.0;
    double needle_scale = 40.0;
};

struct NeedleProbe {
    uint32_t head = 0;
    uint32_t query = 0;
    uint32_t token = 0;
    uint32_t top_k = 1;
};

struct KvFixture {
    KvTensor keys;
    KvTensor queries;
    std::vector<NeedleProbe> needles;
    std::string fixture_label = "SYNTHETIC";
    std::string pattern = "clustered";
};

struct FixtureResult {
    Status status;
    KvFixture fixture;
};

FixtureResult make_synthetic_fixture(const SyntheticSpec & spec);

// -----------------------------------------------------------------------------
// Quality metrics
// -----------------------------------------------------------------------------

struct TensorQuality {
    bool defined = false;
    double relative_frobenius = 0.0;
    double mae = 0.0;
    double cosine_similarity = 0.0;
    double max_abs = 0.0;
};

Status compute_tensor_quality(const KvTensor & ref, const KvTensor & rec,
                              TensorQuality & out);

struct AttentionQuality {
    bool defined = false;
    uint32_t heads = 0;
    uint32_t queries = 0;
    uint32_t tokens = 0;
    uint32_t top_k = 0;
    double logit_mae = 0.0;
    double logit_max_abs = 0.0;
    double logit_rel_frobenius = 0.0;
    double softmax_kl = 0.0; // mean KL(p_ref || p_rec), natural log
    double softmax_js = 0.0; // mean Jensen-Shannon divergence (nats)
    double topk_overlap = 0.0; // mean |topk(ref) & topk(rec)| / k
    double topk_retention = 0.0; // mean mass_rec(topk(ref)) / mass_ref(topk(ref))
};

Status compute_attention_quality(const KvTensor & queries,
                                 const KvTensor & keys_ref,
                                 const KvTensor & keys_rec,
                                 uint32_t top_k,
                                 AttentionQuality & out);

struct NeedleQuality {
    bool defined = false;
    Status status;
    uint32_t total = 0;
    uint32_t hits = 0;
    double recall = 0.0;
    double mean_mass_ratio = 0.0;
};

Status compute_needle_quality(const KvTensor & queries,
                              const KvTensor & keys_ref,
                              const KvTensor & keys_rec,
                              const std::vector<NeedleProbe> & probes,
                              NeedleQuality & out);

// -----------------------------------------------------------------------------
// Codecs / registry
// -----------------------------------------------------------------------------

struct CodecResult {
    Status status;
    uint64_t encoded_bytes = 0;
    KvTensor reconstruction;
};

using CodecCallback = std::function<CodecResult(const KvTensor &)>;

struct CodecEntry {
    std::string id;
    std::string family;
    std::string description;
    bool synthetic_baseline = true;
    bool lossless_control = false;
    CodecCallback callback;
};

class CodecRegistry {
public:
    Status add(const CodecEntry & entry);
    const CodecEntry * find(const std::string & id) const;
    const std::vector<CodecEntry> & entries() const noexcept { return entries_; }
    size_t size() const noexcept { return entries_.size(); }

private:
    std::vector<CodecEntry> entries_;
};

// Built-in classical baselines: none (lossless control), fp16, naive_int8,
// naive_int4, rotate_int8, rotate_int4, mps_rank2, mps_rank4.
CodecRegistry make_baseline_registry();

// Direct codec helpers (also used by the baseline registry).
CodecResult codec_none(const KvTensor & keys);
CodecResult codec_fp16(const KvTensor & keys);
CodecResult codec_naive_quant(const KvTensor & keys, uint32_t bits);
CodecResult codec_rotate_quant(const KvTensor & keys, uint32_t bits);
CodecResult codec_mps_truncation(const KvTensor & keys, uint32_t rank);

// -----------------------------------------------------------------------------
// Pareto analysis
// -----------------------------------------------------------------------------

struct ParetoPoint {
    std::string id;
    double error = 0.0; // relative Frobenius error, lower is better
    double ratio = 0.0; // compression ratio, higher is better
};

struct DominanceRelation {
    std::string dominator;
    std::string dominated;
};

struct ParetoRankEntry {
    std::string id;
    uint32_t error_rank = 0; // 1-based ordinal by (error asc, ratio desc, id)
    uint32_t pareto_rank = 0; // 1 = nondominated frontier
    bool on_frontier = false;
    uint32_t dominated_by = 0;
};

struct ParetoAnalysis {
    std::vector<std::string> frontier_ids; // sorted (error asc, ratio desc, id)
    std::vector<DominanceRelation> dominance;
    std::vector<ParetoRankEntry> ranking; // sorted by error_rank
};

ParetoAnalysis analyze_pareto(const std::vector<ParetoPoint> & points);

// -----------------------------------------------------------------------------
// Evaluator
// -----------------------------------------------------------------------------

struct EvalConfig {
    uint32_t top_k = 4;
    std::string control_id = "none";
    bool require_matched_control = true;
    double control_max_relative_frobenius = 1.0e-12;
    double control_ratio_tolerance = 1.0e-12;
};

struct CodecMetrics {
    TensorQuality tensor;
    AttentionQuality attention;
    NeedleQuality needle;
    uint64_t raw_bytes = 0;
    uint64_t encoded_bytes = 0;
    double compression_ratio = 0.0;
};

struct CodecEvalRow {
    std::string codec_id;
    std::string family;
    bool synthetic_baseline = true;
    bool is_control = false;
    Status status;
    CodecMetrics metrics;
    std::string metrics_sha256;
};

struct EvalRequest {
    KvTensor keys;
    KvTensor queries;
    std::vector<NeedleProbe> needles;
    std::string fixture_label = "SYNTHETIC";
    std::vector<std::string> codec_ids; // empty = every registry entry
    EvalConfig config;
};

struct EvalReport {
    Status status;
    std::string execution_class = "classical-cpu-deterministic";
    std::string scope;
    std::string fixture_label = "SYNTHETIC";
    std::string keys_sha256;
    std::string queries_sha256;
    std::string control_id;
    bool control_defined = false;
    bool control_matched = false;
    std::vector<CodecEvalRow> rows;
    ParetoAnalysis pareto;
    std::string receipt_json;
    std::string receipt_sha256;
};

EvalReport evaluate_kv_compression(const EvalRequest & request,
                                   const CodecRegistry & registry);
EvalReport evaluate_fixture(const KvFixture & fixture,
                            const CodecRegistry & registry,
                            const EvalConfig & config = EvalConfig{});

// Canonical JSON + SHA-256 receipt helpers.
std::string sha256_hex(const std::string & bytes);
std::string sha256_hex(const void * data, size_t len);
std::string tensor_sha256(const KvTensor & tensor);
std::string metrics_canonical_json(const CodecMetrics & metrics);
std::string metrics_sha256(const CodecMetrics & metrics);
std::string report_canonical_json(const EvalReport & report);
std::string report_seal_sha256(const EvalReport & report);
bool verify_report_seal(const EvalReport & report);

// -----------------------------------------------------------------------------
// Bounded snapshot reader (files / env), typed NODATA/RED
// -----------------------------------------------------------------------------
//
// Little-endian binary snapshot format ("KVQN", version 1), 40-byte header:
//   [ 0.. 4) magic "KVQN"
//   [ 4.. 6) version u16 = 1
//   [ 6.. 8) flags u16 = 0
//   [ 8..12) heads u32
//   [12..16) tokens u32
//   [16..20) dim u32
//   [20..24) queries u32
//   [24..32) payload_bytes u64
//   [32..40) checksum u64 = FNV-1a 64 over header[0..32) then payload
//   [40..  ) payload: keys f32 [heads][tokens][dim], then queries f32
//            [heads][queries][dim], both little-endian IEEE-754 bits.

constexpr size_t kSnapshotHeaderBytes = 40;
constexpr size_t kSnapshotMaxFileBytesDefault = 32u * 1024u * 1024u;

struct SnapshotLoadLimits {
    uint64_t max_file_bytes = kSnapshotMaxFileBytesDefault;
    uint32_t max_heads = 256;
    uint32_t max_tokens = 65536;
    uint32_t max_queries = 4096;
    uint32_t max_dim = 4096;
    uint64_t max_elements = 4ull * 1024ull * 1024ull;
};

struct LoadedKvSnapshot {
    KvTensor keys;
    KvTensor queries;
    std::string source;
    uint64_t file_bytes = 0;
    std::string snapshot_sha256;
};

struct SnapshotResult {
    Status status;
    LoadedKvSnapshot snapshot;
};

// Serializes a finite tensor pair in the KVQN v1 format. Fails closed on
// invalid shapes or nonfinite values.
std::vector<uint8_t> serialize_kv_snapshot(const KvTensor & keys,
                                           const KvTensor & queries,
                                           Status * status = nullptr);

SnapshotResult parse_kv_snapshot(const uint8_t * data, size_t len,
                                 const SnapshotLoadLimits & limits = {},
                                 const std::string & source = "memory");

SnapshotResult load_kv_snapshot_file(const std::string & path,
                                     const SnapshotLoadLimits & limits = {});

// Reads the snapshot path named by `env_name`; unset/empty env is
// NODATA:env-missing, not a fallback to synthetic data.
SnapshotResult load_kv_snapshot_from_env(
        const std::string & env_name,
        const SnapshotLoadLimits & limits = {});

} // namespace kvqe
} // namespace cyber_llama
