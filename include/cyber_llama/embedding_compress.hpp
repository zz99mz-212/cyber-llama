// SPDX-License-Identifier: MIT
// Provenance-Declaration: cyber-llama fork addition (commit 128a487c7, module embedding_compress; rights MIT-llama-fork; base LICENSE MIT, NOTICE.cyber.md).
// Origin: standard-engineering.
// Clean-room: authored for cyber-llama from published algorithms, standard mathematics, public specifications and concept-level design notes; no third-party or sibling-repository code copied (NOTICE.cyber.md section 2).
// Provenance note: author declaration observed on disk; not an independent legal attestation.
#pragma once

// -----------------------------------------------------------------------------
// cyber-llama deterministic embedding compression prototype (clean-room, R180).
//
// Standalone C++17 prototype for dimensionality reduction and compression of
// embedding vectors:
//   * seeded Johnson-Lindenstrauss random projection (dense Rademacher or
//     sparse with a fixed number of nonzeros per input coordinate);
//   * PCA / truncated SVD via deterministic bounded Jacobi eigendecomposition
//     of the training covariance;
//   * scalar int8 quantization per reduced dimension and deterministic product
//     quantization (k-means codebooks over subvectors);
//   * fit / transform / compress / decompress / reconstruct with shape,
//     finiteness, null and overflow guards, plus typed NODATA and RED status;
//   * empirical cosine/L2 distortion, epsilon-delta pairwise bounds, a
//     deterministic train/holdout calibration split and a theoretical JL bound;
//   * retrieval preservation benchmark (Recall@k) with matched naive
//     truncation and dense-random-projection controls;
//   * dimension/byte reduction ratios and a checksummed little-endian parameter
//     container (magic, version, CRC32) that rejects tampering/truncation.
//
// All arithmetic is classical scalar CPU logic. There is NO randomness source
// beyond a seeded deterministic PRNG, no wall clock, filesystem, network, GPU,
// llama/ggml header or external dependency. No quantum, plasma or physical
// spacetime claim is made. Test fixtures are SYNTHETIC.
// -----------------------------------------------------------------------------

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace cyber_llama {
namespace embedding_compress {

inline constexpr uint32_t kSchemaVersion = 1u;
inline constexpr uint32_t kHeaderBytes = 72u;
inline constexpr uint64_t kHardMaxElements = 1ull << 24; // count * dim
inline constexpr uint32_t kHardMaxDim = 1024u;
inline constexpr uint32_t kHardMaxPcaDim = 256u;
inline constexpr uint32_t kHardMaxOutDim = 1024u;
inline constexpr uint64_t kHardMaxSamples = 1ull << 18;
inline constexpr uint32_t kHardMaxSweeps = 128u;
inline constexpr uint32_t kHardMaxJlDensity = 8u;
inline constexpr uint32_t kHardMaxPqSubDim = 64u;
inline constexpr uint32_t kHardMaxPqBits = 8u;
inline constexpr uint64_t kHardMaxParamsBytes = 1ull << 26; // 64 MiB

// "classical-cpu-deterministic" (explicitly contains no quantum claim).
const char * execution_class() noexcept;
// Synthetic/prototype scope note; classical-only claim.
const char * scope_note() noexcept;

// ---------------------------------------------------------------------------
// Status / typed tokens
// ---------------------------------------------------------------------------

enum class Status : int32_t {
    Ok = 0,
    // A valid model that misses a pre-registered distortion budget.
    RedBoundMissed = 1,
    // A valid model whose retrieval preservation regressed past the control.
    RedRetrievalDegraded = 2,
    NoDataEmpty = -1,
    NoDataInvalidShape = -2,
    NoDataShapeOverflow = -3,
    NoDataNonFinite = -4,
    NoDataInvalidConfig = -5,
    NoDataNullBuffer = -6,
    NoDataInsufficientSamples = -7,
    NoDataNotFitted = -8,
    NoDataInvalidHeader = -9,
    NoDataChecksumMismatch = -10,
    NoDataTruncated = -11,
    NoDataTrailingData = -12,
    NoDataOverflow = -13,
    NoDataZeroVector = -14,
    // Explicit non-data outcome for a degenerate retrieval fixture (k > db).
    NoDataInvalidMetric = -15,
};

const char * status_name(Status status) noexcept;
// Stable token: "OK", "RED:<reason>" or "NODATA:<reason>".
const char * status_token(Status status) noexcept;
bool status_is_ok(Status status) noexcept;
bool status_is_red(Status status) noexcept;
bool status_is_nodata(Status status) noexcept;

// ---------------------------------------------------------------------------
// Configuration and fitted parameters
// ---------------------------------------------------------------------------

enum class Method : uint16_t {
    JensenLindenstraussDense = 0,
    JensenLindenstraussSparse = 1,
    PcaSvd = 2,
};

enum class QuantMode : uint16_t {
    None = 0,
    Int8PerDim = 1,
    Product = 2,
};

const char * method_name(Method method) noexcept;
const char * quant_name(QuantMode quant) noexcept;

struct Config {
    Method method = Method::PcaSvd;
    uint32_t input_dim = 0;
    uint32_t output_dim = 0;
    QuantMode quant = QuantMode::None;
    uint32_t seed = 0xC0FFEE42u;
    uint32_t jl_density = 3;      // nonzeros per input coordinate (sparse JL)
    uint32_t pca_max_sweeps = 16; // bounded cyclic Jacobi sweeps
    uint32_t pq_sub_dim = 4;      // must divide output_dim for Product
    uint32_t pq_bits = 4;         // 4 or 8 bits per subvector code
    uint32_t pq_iterations = 12;  // bounded Lloyd iterations
    double target_epsilon = 0.25; // squared-distance distortion budget
    double target_delta = 0.05;   // empirical tail probability
};

Status validate_config(const Config & config, std::string * reason = nullptr);

// Fitted model state. `matrix` is row-major output_dim x input_dim for every
// method: y[r] = dot(matrix[r], x - center). `center` is empty for JL methods
// and holds the input mean (input_dim) for PCA.
struct Params {
    Method method = Method::PcaSvd;
    QuantMode quant = QuantMode::None;
    uint32_t input_dim = 0;
    uint32_t output_dim = 0;
    uint32_t seed = 0;
    uint32_t jl_density = 0;
    uint32_t pca_max_sweeps = 0;
    uint32_t pq_sub_dim = 0;
    uint32_t pq_bits = 0;
    uint32_t pq_iterations = 0;
    uint32_t pq_num_subspaces = 0;
    uint32_t pq_codebook_size = 0;
    bool fitted = false;
    std::vector<float> center;
    std::vector<float> matrix;
    std::vector<float> quant_scales;  // output_dim for Int8PerDim
    std::vector<float> pq_codebooks;  // num_subspaces * codebook_size * sub_dim
};

struct Compressor {
    Config config;
    Params params;
};

// Validate a fitted parameter block (shape, finiteness, internal consistency).
Status validate_params(const Params & params, std::string * reason = nullptr);

// Fit a compressor on `count` row-major vectors of `config.input_dim` floats.
// PCA requires at least 2 samples and input_dim <= kHardMaxPcaDim. Product
// quantization requires at least 2^pq_bits training samples.
Status fit(const float * data, size_t count, const Config & config,
           Compressor * out, std::string * reason = nullptr);

// Transform one input vector into `output_dim` reduced floats (no quantization).
Status transform(const Compressor & compressor, const float * input,
                 std::vector<float> * out, std::string * reason = nullptr);

// Quantized reduced vector. `None` fills `values`; `Int8PerDim` fills
// `int8_codes`; `Product` fills `pq_codes` (one byte per subspace).
struct CompressedVector {
    uint32_t input_dim = 0;
    uint32_t output_dim = 0;
    QuantMode quant = QuantMode::None;
    std::vector<float> values;
    std::vector<int8_t> int8_codes;
    std::vector<uint8_t> pq_codes;
};

Status compress(const Compressor & compressor, const float * input,
                CompressedVector * out, std::string * reason = nullptr);

// Decompress to the reduced `output_dim`-dimensional embedding.
Status decompress(const Compressor & compressor,
                  const CompressedVector & compressed, std::vector<float> * out,
                  std::string * reason = nullptr);

// Decompress and map back to the original `input_dim`-dimensional space:
// PCA: x_hat = center + matrix^T y; JL: x_hat = matrix^T y.
Status reconstruct(const Compressor & compressor,
                   const CompressedVector & compressed, std::vector<float> * out,
                   std::string * reason = nullptr);

// ---------------------------------------------------------------------------
// Reduction ratios and distortion / bounds
// ---------------------------------------------------------------------------

struct ReductionReport {
    uint32_t input_dim = 0;
    uint32_t output_dim = 0;
    double dimension_ratio = 0.0;       // input_dim / output_dim
    uint64_t raw_bytes = 0;             // input_dim * 4
    uint64_t reduced_float_bytes = 0;   // output_dim * 4
    uint64_t compressed_bytes = 0;      // per-vector quantized payload
    double compressed_byte_ratio = 0.0; // raw_bytes / compressed_bytes
};

Status reduction_report(const Compressor & compressor, ReductionReport * out,
                        std::string * reason = nullptr);

// Cosine similarity and L2 distance of two finite equal-length vectors.
// Zero norms yield NoDataZeroVector; malformed input fails closed.
Status cosine_similarity(const float * a, const float * b, size_t dim,
                         double * out, std::string * reason = nullptr);
Status l2_distance(const float * a, const float * b, size_t dim, double * out,
                   std::string * reason = nullptr);

struct DistortionStats {
    uint64_t count = 0;
    double mean_cosine = 0.0;
    double min_cosine = 0.0;
    double mean_l2 = 0.0;
    double max_l2 = 0.0;
    double mean_relative_l2 = 0.0;
    double max_abs = 0.0;
};

// Measure input-space distortion by reconstructing compressed embeddings.
Status measure_distortion(const Compressor & compressor, const float * data,
                          size_t count, DistortionStats * out,
                          std::string * reason = nullptr);

struct EmpiricalBound {
    uint64_t pairs = 0;
    double delta = 0.0;
    double empirical_epsilon = 0.0; // (1-delta) quantile of |sq-ratio - 1|
    double max_epsilon = 0.0;
    double within_fraction = 0.0;
    double target_epsilon = 0.0;
    bool passed = false;
};

// Empirical epsilon-delta bound on pairwise squared-distance distortion of
// decompressed reduced embeddings against the original vectors. All pairs for
// count <= 128, deterministic seeded pair sampling (up to 4096 pairs) above.
Status empirical_epsilon_delta(const Compressor & compressor, const float * data,
                               size_t count, double delta, double target_epsilon,
                               EmpiricalBound * out,
                               std::string * reason = nullptr);

// Classical JL sufficient bound eps = sqrt(4 ln(2n/delta) / k).
Status jl_epsilon_bound(uint32_t reduced_dim, uint64_t count, double delta,
                        double * out, std::string * reason = nullptr);

struct CalibrationReport {
    uint64_t total_count = 0;
    uint64_t train_count = 0;
    uint64_t holdout_count = 0;
    double target_epsilon = 0.0;
    double target_delta = 0.0;
    EmpiricalBound bound;
    DistortionStats holdout_distortion;
    bool passed = false;
};

// Deterministic 70/30 train/holdout split, fit on train, evaluate holdout.
// Returns RedBoundMissed when the fitted model misses the target epsilon.
Status calibrate(const float * data, size_t count, const Config & config,
                 Compressor * out, CalibrationReport * report,
                 std::string * reason = nullptr);

// ---------------------------------------------------------------------------
// Retrieval preservation and matched controls
// ---------------------------------------------------------------------------

struct RetrievalReport {
    uint64_t queries = 0;
    uint64_t database = 0;
    uint32_t k = 0;
    double recall_at_k = 0.0;
    double mean_query_cosine_to_true_top1 = 0.0;
};

// Evaluate Recall@k of compressed/decompressed reduced vectors against exact
// full-dimension cosine ranking.
Status evaluate_retrieval(const Compressor & compressor, const float * database,
                          size_t db_count, const float * queries,
                          size_t query_count, uint32_t k, RetrievalReport * out,
                          std::string * reason = nullptr);

struct RetrievalBenchmark {
    uint64_t train_count = 0;
    uint64_t database_count = 0;
    uint64_t query_count = 0;
    uint32_t k = 0;
    uint32_t input_dim = 0;
    uint32_t output_dim = 0;
    double compressed_recall_at_k = 0.0;
    double naive_truncation_recall_at_k = 0.0;
    double random_projection_recall_at_k = 0.0;
    double dimension_ratio = 0.0;
    double compressed_byte_ratio = 0.0;
    bool compressed_beats_or_matches_naive = false;
};

// Fit `config` on `train`, then compare Recall@k on `database`/`queries`
// against (a) naive truncation to the first output_dim coordinates and (b) a
// dense seeded JL random projection of the same output dimension (unquantized).
Status retrieval_benchmark(const float * train, size_t train_count,
                           const float * database, size_t db_count,
                           const float * queries, size_t query_count, uint32_t k,
                           const Config & config, RetrievalBenchmark * out,
                           std::string * reason = nullptr);

// ---------------------------------------------------------------------------
// Parameter serialization / checksum / tamper checks
// ---------------------------------------------------------------------------

// Serialize fitted parameters with header magic "CYEC", version, fixed header
// fields, little-endian float payload and trailing CRC32 checksum.
Status serialize_params(const Compressor & compressor, std::vector<uint8_t> * out,
                        std::string * reason = nullptr);

// Parse and verify serialized parameters. Rejects bad magic/version/header,
// truncation, trailing bytes, checksum mismatch, nonfinite values and
// inconsistent sections. On success the compressor is fitted and ready.
Status deserialize_params(const uint8_t * bytes, size_t size, Compressor * out,
                          std::string * reason = nullptr);

// Trailing-checksum value (CRC32 of payload+header) for an already-serialized
// container, or 0 when `serialized` is malformed/short.
uint32_t serialized_params_checksum(const std::vector<uint8_t> & serialized) noexcept;

} // namespace embedding_compress
} // namespace cyber_llama
