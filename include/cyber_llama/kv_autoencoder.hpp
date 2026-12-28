#pragma once

// Clean-room deterministic tiny autoencoder / bottleneck KV compression
// prototype (R229).  C++17 standard library only, classical CPU numerics.
//
// A KV block is a row-major vector of `dim` floats.  The codec trains a
// bounded autoencoder on training KV blocks:
//
//   linear:       x -> W_e x + b_e -> W_d h + b_d
//   bottleneck:   x -> act(W_e x + b_e) -> W_d h + b_d
//   mlp:          x -> act(W_e1 x + b_e1) -> W_e2 h1 + b_e2
//                    -> act(W_d1 z + b_d1) -> W_d2 h2 + b_d2
//
// `act` is tanh or ReLU, selected by KvAeArchitecture.  For the mlp variant
// `hidden_dim > 0`; for the single-hidden bottleneck `hidden_dim == 0`.
// Training uses deterministic full-batch Adam or SGD (bounded epochs, fixed
// seed, no external RNG).  Trained weights and biases are quantized to
// symmetric signed int8 with per-row weight scales and one bias scale per
// layer, then packed into the serialized model.  Latent axes are permuted by
// decreasing training latent variance before quantization so adaptive latent
// width truncation is meaningful.
//
// Each KV block is encoded as either:
//   * a quantized latent record: int4 or int8 latent codes with a f32 scale,
//     and an adaptive active latent width in [min_width, max_width];
//   * a raw IEEE-754 f32 record (lossless, bit-exact) used for OOD / over-
//     budget blocks when lossless_fallback is enabled.
//
// The encoder tries every allowed (width, bits) pair, evaluates the actual
// decoded reconstruction error, and picks the smallest record that satisfies
// both the per-block relative Frobenius error budget and the optional byte
// budget.  If nothing satisfies the budgets, the exact raw fallback is used
// only when lossless_fallback is true and the raw record itself fits an
// explicit byte budget; otherwise encoding fails closed with a typed RED.
//
// Serialized model and codec wire formats are little-endian, self-describing
// and fail-closed.  Both carry an FNV-1a 64 checksum and a clean-room FIPS
// 180-4 SHA-256 digest covering their payloads.  Decode checks magic, version,
// flags, reserved fields, bounds, overflow, checksums, digests, record shapes,
// codes and decoded finiteness.  Every failure renders as typed
// "NODATA:<reason>" or "RED:<reason>".
//
// Matched classical controls are provided at equal total wire bytes:
//   * affine PCA/SVD with quantized basis and int4/int8 latent codes;
//   * per-block scalar quantization with packed signed codes.
// All fixtures used by the test are synthetic.  This is classical CPU code:
// no quantum algorithm, quantum speedup or hardware claim is made.

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace cyber_llama {
namespace kv_autoencoder {

// -----------------------------------------------------------------------------
// Constants / wire format identifiers
// -----------------------------------------------------------------------------
//
// Model blob magic "KVAM", 128-byte header:
//   [  0..  4) magic
//   [  4..  6) version = 1
//   [  6..  7) architecture (0 linear, 1 tanh, 2 relu)
//   [  7..  8) flags = 0 (reserved)
//   [  8.. 12) dim
//   [ 12.. 16) latent_dim
//   [ 16.. 20) hidden_dim
//   [ 20.. 24) num_layers
//   [ 24.. 32) payload_bytes
//   [ 32.. 36) train_samples
//   [ 36.. 40) train_epochs
//   [ 40.. 44) train_steps
//   [ 44]      train_optimizer (0 SGD, 1 Adam)
//   [ 45]      weight_bits = 8
//   [ 46.. 48) reserved = 0
//   [ 48.. 56) train_seed
//   [ 56.. 60) train_initial_loss (f32 bits)
//   [ 60.. 64) train_final_loss (f32 bits, quantized model loss)
//   [ 64.. 72) checksum FNV-1a 64 over header[0..64) || payload
//   [ 72..104) sha256 over header[0..72) || payload
//   [104..128) reserved = 0
//
// Model payload: layers in order, each:
//   rows u32, cols u32, activation u8, reserved[3]=0,
//   weight_scale f32[rows], weight_q i8[rows*cols],
//   bias_scale f32, bias_q i8[rows]
//
// Codec wire magic "KVAC", 128-byte header:
//   [  0..  4) magic
//   [  4..  6) version = 1
//   [  6..  7) flags: bit0 allow_int4, bit1 allow_int8,
//                    bit2 lossless_fallback; other bits zero
//   [  7..  8) reserved = 0
//   [  8.. 12) dim
//   [ 12.. 16) latent_dim
//   [ 16.. 20) num_blocks
//   [ 20.. 24) min_width
//   [ 24.. 28) max_width (effective, 1..latent_dim)
//   [ 28.. 32) reserved = 0
//   [ 32.. 40) model_bytes
//   [ 40.. 48) records_bytes
//   [ 48.. 56) payload_bytes = model_bytes + records_bytes
//   [ 56.. 64) max_rel_error (f64 bits)
//   [ 64.. 72) max_bytes_per_block (0 = unconstrained)
//   [ 72.. 80) checksum FNV-1a 64 over header[0..72) || payload
//   [ 80..112) sha256 over header[0..80) || payload
//   [112..128) reserved = 0
//
// Record stream (exactly num_blocks records, byte-aligned):
//   quantized record:
//     scale f32 at [0..4), active_width u8 at [4], bits u8 at [5] (4 or 8),
//     then packed signed codes at [6..6+ceil(active_width*bits/8)):
//       int4: two's-complement nibbles, low nibble first, -8 reserved/rejected;
//       int8: two's-complement bytes, -128 reserved/rejected.
//   raw record:
//     zero scale f32 at [0..4), active_width=0 at [4], 0x80 at [5],
//     then dim IEEE-754 f32 little-endian values at [6..6+4*dim).

constexpr uint8_t  kKvAeModelMagic[4]    = {'K', 'V', 'A', 'M'};
constexpr uint8_t  kKvAeWireMagic[4]     = {'K', 'V', 'A', 'C'};
constexpr uint16_t kKvAeVersion          = 1;
constexpr size_t   kKvAeModelHeaderBytes = 128;
constexpr size_t   kKvAeWireHeaderBytes  = 128;
constexpr size_t   kKvAeModelPrefixForChecksum = 64;
constexpr size_t   kKvAeModelPrefixForSha      = 72;
constexpr size_t   kKvAeWirePrefixForChecksum  = 72;
constexpr size_t   kKvAeWirePrefixForSha       = 80;
constexpr size_t   kKvAeRecordPrefixBytes      = 6;
constexpr uint8_t  kKvAeWeightBits             = 8;

constexpr uint32_t kKvAeMaxDim          = 512;
constexpr uint32_t kKvAeMaxLatentDim    = 128;
constexpr uint32_t kKvAeMaxHiddenDim    = 512;
constexpr uint32_t kKvAeMaxLayers       = 4;
constexpr uint32_t kKvAeMaxTrainSamples = 4096;
constexpr uint32_t kKvAeMaxEpochs       = 1000;
constexpr uint32_t kKvAeMaxBlocks       = 65536;
constexpr uint64_t kKvAeMaxElements     = 1ULL << 24; // floats
constexpr uint64_t kKvAeMaxWireBytes    = 1ULL << 30; // 1 GiB

// -----------------------------------------------------------------------------
// Typed status / absence
// -----------------------------------------------------------------------------

enum class KvAeStatus : int32_t {
    Ok                       = 0,
    InvalidArgument          = -1,
    InvalidConfig            = -2,
    ShapeMismatch            = -3,
    EmptyInput               = -4,
    NonFiniteInput           = -5,
    DegenerateTraining       = -6,
    SizeOverflow             = -7,
    ErrorBudgetUnsatisfiable = -8,
    MemoryBudgetExceeded     = -9,
    TruncatedWire            = -10,
    TrailingBytes            = -11,
    BadMagic                 = -12,
    UnsupportedVersion       = -13,
    ChecksumMismatch         = -14,
    DigestMismatch           = -15,
    MalformedPayload         = -16,
    InvalidModel             = -17,
    NonFiniteDecoded         = -18,
};

const char * kv_ae_status_reason(KvAeStatus status) noexcept;

inline bool kv_ae_ok(KvAeStatus status) noexcept {
    return status == KvAeStatus::Ok;
}

// -----------------------------------------------------------------------------
// Model / training
// -----------------------------------------------------------------------------

enum class KvAeArchitecture : uint8_t {
    Linear = 0,
    Tanh   = 1,
    Relu   = 2,
};

enum class KvAeOptimizer : uint8_t {
    Sgd  = 0,
    Adam = 1,
};

constexpr uint8_t kKvAeActivationNone = 0;
constexpr uint8_t kKvAeActivationTanh = 1;
constexpr uint8_t kKvAeActivationRelu = 2;

// One quantized affine layer.  Weight row r is dequantized as
// q[r * cols + c] * weight_scale[r]; bias element r as
// bias_q[r] * bias_scale.  A zero scale is valid only with all-zero q.
struct KvAeLayer {
    uint32_t rows = 0;
    uint32_t cols = 0;
    uint8_t  activation = kKvAeActivationNone;
    std::vector<float>  weight_scale; // rows
    std::vector<int8_t> weight_q;     // rows * cols, row-major
    float               bias_scale = 0.0f;
    std::vector<int8_t> bias_q;       // rows
};

struct KvAeModel {
    KvAeArchitecture architecture = KvAeArchitecture::Tanh;
    uint32_t dim = 0;
    uint32_t latent_dim = 0;
    uint32_t hidden_dim = 0;
    uint32_t train_samples = 0;
    uint32_t train_epochs = 0;
    uint32_t train_steps = 0;
    KvAeOptimizer train_optimizer = KvAeOptimizer::Adam;
    uint64_t train_seed = 0;
    float train_initial_loss = 0.0f;
    float train_final_loss = 0.0f;
    std::vector<KvAeLayer> layers;
};

// Validates architecture, shape chain, layer activations, finite non-negative
// scales, zero-scale/all-zero-q consistency, and q in [-127, 127].
bool kv_ae_model_valid(const KvAeModel & model) noexcept;

struct KvAeTrainConfig {
    KvAeArchitecture architecture = KvAeArchitecture::Tanh;
    uint32_t dim                  = 8;
    uint32_t latent_dim           = 1;
    // 0: single bottleneck (dim->latent->dim with activation on latent).
    // >0: symmetric MLP bottleneck with hidden width hidden_dim.
    uint32_t hidden_dim           = 0;
    uint32_t epochs               = 200;
    double   learning_rate        = 0.02;
    KvAeOptimizer optimizer       = KvAeOptimizer::Adam;
    uint64_t seed                 = 0x9E3779B97F4A7C15ULL;
    uint32_t max_train_blocks     = 1024;
    double   l2                   = 0.0;
};

bool kv_ae_train_config_valid(const KvAeTrainConfig & cfg) noexcept;

struct KvAeTrainStats {
    uint32_t dim = 0;
    uint32_t latent_dim = 0;
    uint32_t hidden_dim = 0;
    uint32_t layers = 0;
    uint32_t samples_available = 0;
    uint32_t samples_used = 0;
    uint32_t epochs = 0;
    uint32_t steps = 0;
    KvAeOptimizer optimizer = KvAeOptimizer::Adam;
    uint64_t parameter_count = 0;
    double initial_loss = 0.0;   // pre-training float model MSE on training rows
    double pre_quant_loss = 0.0; // trained float model MSE
    double final_loss = 0.0;     // quantized serialized model MSE
    KvAeStatus status = KvAeStatus::Ok;
};

// Trains on `n_floats / cfg.dim` row-major training blocks.  Requires
// nonzero `n_floats` divisible by cfg.dim, finite values, and valid config.
// On failure `out` is cleared and stats->status carries the typed error.
KvAeStatus kv_ae_train(const float * train, size_t n_floats,
                       const KvAeTrainConfig & cfg,
                       KvAeModel & out,
                       KvAeTrainStats * stats = nullptr);

// Serialize / deserialize the packed int8 model blob (checksum + SHA-256).
KvAeStatus kv_ae_serialize_model(const KvAeModel & model,
                                 std::vector<uint8_t> & wire);
KvAeStatus kv_ae_deserialize_model(const uint8_t * wire, size_t wire_len,
                                   KvAeModel & out);

// Computes FIPS 180-4 SHA-256 (exposed for receipt / tamper tests).
void kv_ae_sha256(const uint8_t * data, size_t len, uint8_t out[32]);
std::string kv_ae_hex_digest(const uint8_t digest[32]);

// -----------------------------------------------------------------------------
// Codec configuration / encode / decode
// -----------------------------------------------------------------------------

struct KvAeCodecConfig {
    // Per-block relative Frobenius error budget: ||xhat-x||_2 / ||x||_2.
    // Finite and >= 0.  0 permits only exact (raw fallback) records.
    double max_rel_error = 0.02;
    // Optional per-block record byte cap (including the 6-byte record
    // prefix).  0 disables the cap.  Raw fallback must also fit when
    // nonzero, otherwise encoding fails closed with MemoryBudgetExceeded.
    uint64_t max_bytes_per_block = 0;
    // Adaptive active latent width range.  min_width >= 1.  max_width == 0
    // means model.latent_dim; otherwise both must be <= model.latent_dim.
    uint32_t min_width = 1;
    uint32_t max_width = 0;
    bool allow_int4 = true;
    bool allow_int8 = true;
    // Exact bit-preserving raw fallback for OOD / over-budget blocks.
    bool lossless_fallback = true;
};

// Generic validation (width ordering and at least one latent bit mode).
bool kv_ae_codec_config_valid(const KvAeCodecConfig & cfg) noexcept;

struct KvAeStats {
    uint32_t dim = 0;
    uint32_t latent_dim = 0;
    uint32_t blocks = 0;
    uint32_t quantized_blocks = 0;
    uint32_t raw_blocks = 0;
    uint32_t ood_fallback_blocks = 0;
    uint32_t int4_blocks = 0;
    uint32_t int8_blocks = 0;
    uint32_t min_active_width = 0;
    uint32_t max_active_width = 0;
    uint64_t total_active_width = 0;
    double   mean_active_width = 0.0;
    uint64_t raw_bytes = 0;
    uint64_t wire_bytes = 0;
    uint64_t header_bytes = 0;
    uint64_t model_bytes = 0;
    uint64_t records_bytes = 0;
    double   memory_ratio = 1.0;     // wire_bytes / raw_bytes
    double   compression_ratio = 1.0; // raw_bytes / wire_bytes
    double   bits_per_element = 0.0; // wire_bytes * 8 / (blocks * dim)
    double   rel_frobenius_error = 0.0;
    double   max_block_rel_error = 0.0;
    double   mae = 0.0;
    double   max_abs_error = 0.0;
    bool     lossless_fallback_used = false;
    bool     all_blocks_lossless = false;
    KvAeStatus status = KvAeStatus::Ok;
};

struct KvAeDecodeStats {
    uint32_t dim = 0;
    uint32_t latent_dim = 0;
    uint32_t blocks = 0;
    uint32_t quantized_blocks = 0;
    uint32_t raw_blocks = 0;
    uint32_t int4_blocks = 0;
    uint32_t int8_blocks = 0;
    uint32_t min_active_width = 0;
    uint32_t max_active_width = 0;
    uint64_t total_active_width = 0;
    double   mean_active_width = 0.0;
    uint64_t raw_bytes = 0;
    uint64_t wire_bytes = 0;
    uint64_t header_bytes = 0;
    uint64_t model_bytes = 0;
    uint64_t records_bytes = 0;
    double   memory_ratio = 1.0;
    double   compression_ratio = 1.0;
    double   bits_per_element = 0.0;
    KvAeStatus status = KvAeStatus::Ok;
};

// `n_floats` must be nonzero, divisible by model.dim, and within limits.
// On failure `wire` is cleared and stats->status carries the typed error.
KvAeStatus kv_ae_encode(const KvAeModel & model,
                        const float * blocks, size_t n_floats,
                        const KvAeCodecConfig & cfg,
                        std::vector<uint8_t> & wire,
                        KvAeStats * stats = nullptr);

// Decodes a self-contained KVAC wire into `blocks * dim` floats.  On failure
// `out` is cleared and stats->status carries the typed error.
KvAeStatus kv_ae_decode(const uint8_t * wire, size_t wire_len,
                        std::vector<float> & out,
                        KvAeDecodeStats * stats = nullptr);

// -----------------------------------------------------------------------------
// Receipts
// -----------------------------------------------------------------------------

struct KvAeReceipt {
    uint32_t dim = 0;
    uint32_t latent_dim = 0;
    uint32_t architecture = 0;
    uint32_t blocks = 0;
    uint32_t quantized_blocks = 0;
    uint32_t raw_blocks = 0;
    uint32_t ood_fallback_blocks = 0;
    uint64_t raw_bytes = 0;
    uint64_t wire_bytes = 0;
    uint64_t model_bytes = 0;
    uint64_t records_bytes = 0;
    double   rel_frobenius_error = 0.0;
    double   max_block_rel_error = 0.0;
    double   mae = 0.0;
    double   max_abs_error = 0.0;
    double   memory_ratio = 1.0;
    double   compression_ratio = 1.0;
    double   bits_per_element = 0.0;
    uint8_t  model_sha256[32] = {};
    uint8_t  wire_sha256[32] = {};
    KvAeStatus status = KvAeStatus::Ok;
};

// Builds a receipt from the model, full codec wire and encode stats.  The
// wire digest covers the complete wire, including header, model and records.
KvAeReceipt kv_ae_receipt(const KvAeModel & model,
                          const std::vector<uint8_t> & wire,
                          const KvAeStats & stats);

std::string kv_ae_receipt_canonical(const KvAeReceipt & receipt);

// Recomputes model and wire digests and verifies the receipt identity.
bool kv_ae_verify_receipt(const KvAeReceipt & receipt,
                          const std::vector<uint8_t> & wire,
                          const KvAeModel & model) noexcept;

// -----------------------------------------------------------------------------
// Matched classical controls at equal total wire bytes
// -----------------------------------------------------------------------------
//
// Controls are deliberately lean: 128-byte wire header, 4-byte per-block
// scale prefix (no per-block mode header), and either an int8-quantized PCA
// model or no model for scalar quantization.  The caller passes a total byte
// target (typically the autoencoder wire size); each control picks the
// lowest-error fitting configuration whose total bytes are <= the target.
// Reconstructions are computed using the exact quantized representation whose
// bytes are counted.

struct KvAeControlResult {
    double   rel_frobenius_error = 0.0;
    double   max_block_rel_error = 0.0;
    double   mae = 0.0;
    double   max_abs_error = 0.0;
    uint64_t target_wire_bytes = 0;
    uint64_t wire_bytes = 0;
    uint64_t header_bytes = 0;
    uint64_t model_bytes = 0;
    uint64_t records_bytes = 0;
    uint64_t code_bytes = 0;
    uint64_t unused_bytes = 0;
    uint32_t rank = 0;        // PCA rank, or scalar bits per element
    uint8_t  latent_bits = 0; // PCA latent bits (4 or 8), or scalar bits
    double   bits_per_element = 0.0;
    KvAeStatus status = KvAeStatus::Ok;
};

// Deterministic affine PCA/SVD control fit on training rows.  Candidate
// ranks 1..dim and quantized latent bits {4,8} are searched for the lowest
// reconstruction error fitting `target_wire_bytes`.  Model bytes count the
// 128-byte header, 32-byte model header, int8 mean (dim q + f32 scale) and
// int8 basis (rank*dim q + rank f32 scales).
KvAeStatus kv_ae_control_pca(const float * train, size_t n_train,
                             const float * test, size_t n_test,
                             uint32_t dim, uint64_t target_wire_bytes,
                             std::vector<float> & recon,
                             KvAeControlResult * stats = nullptr);

// Per-block symmetric scalar quantization control.  Bits 2..8 are searched
// for the lowest error fitting `target_wire_bytes`; counted bytes are a
// 128-byte header plus per-block (4-byte f32 scale + ceil(dim*bits/8)).
KvAeStatus kv_ae_control_quant(const float * test, size_t n_test,
                               uint32_t dim, uint64_t target_wire_bytes,
                               std::vector<float> & recon,
                               KvAeControlResult * stats = nullptr);

} // namespace kv_autoencoder
} // namespace cyber_llama
