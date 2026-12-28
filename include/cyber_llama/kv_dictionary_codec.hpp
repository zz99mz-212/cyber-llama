#pragma once

// Clean-room deterministic learned-dictionary / sparse-coding KV codec
// (R199 prototype).
//
// A KV cache block (one token row slice for a layer, or a short run of rows)
// is modelled as a sparse linear combination of learned dictionary atoms plus
// a small quantized residual:
//
//     x  ~=  sum_{j in S} c_j * a_{s_j}  +  r
//
// The dictionary is trained per layer/block on training KV blocks by a
// bounded classical pipeline: deterministic SVD atoms of the training
// covariance, deterministic farthest-point k-means centroids, de-duplication,
// optional bounded MOD-style dictionary refinement with sparse OMP codes.
//
// Encoding a block runs deterministic bounded orthogonal matching pursuit
// (OMP), quantizes the selected coefficients (signed fixed point with an
// f16 per-block scale), subtracts the *quantized* atom contribution, and
// quantizes the residual (signed fixed point, f16 scale).  The encoder tries
// a bounded ladder of atom counts and residual bit widths and picks the
// smallest record that meets the per-block relative-Frobenius error budget
// and any configured per-element bit budget.  Out-of-distribution / over-
// budget blocks fall back to an exact raw float32 record (lossless) when
// lossless_fallback is enabled, or fail closed with typed
// ErrorBudgetUnsatisfiable when it is disabled.
//
// This is classical CPU numerical code (C++17 standard library only).  No
// quantum algorithm, quantum speedup, or hardware claim is made.  Every
// fixture in the test is synthetic.  Identical inputs produce bit-identical
// wire bytes and receipts.
//
// Wire formats (little-endian, self-describing, fail-closed).
//
// Dictionary blob ("KVDT"), 96-byte header:
//   [ 0.. 4) magic = "KVDT"
//   [ 4.. 6) version = 1
//   [ 6.. 7) codec = 0 (classical dictionary)
//   [ 7.. 8) flags (bit0 SVD atoms, bit1 k-means atoms, bit2 refined,
//                   bit3 normalized atoms; other bits zero)
//   [ 8..12) dim
//   [12..16) num_atoms (1..32)
//   [16..20) layer_id
//   [20..24) train_max_atoms
//   [24..28) train_max_iterations
//   [28..32) train_seed
//   [32..36) svd_atoms_used
//   [36..40) kmeans_iters_used
//   [40..44) refine_iters_used
//   [44..48) kmeans_atoms_used
//   [48..56) atoms_bytes (num_atoms * dim * 4)
//   [56..64) checksum = FNV-1a 64 over header[0..56) || atoms payload
//   [64..96) sha256   = SHA-256 over header[0..64) || atoms payload
//   payload: atoms_bytes = num_atoms x dim IEEE-754 f32 (row-major atoms)
//
// Codec wire ("KVDC"), 104-byte header:
//   [ 0.. 4) magic = "KVDC"
//   [ 4.. 6) version = 1
//   [ 6.. 7) codec = 0 (classical sparse dictionary)
//   [ 7.. 8) flags = 1 (embedded dictionary blob; only bit0 known)
//   [ 8..12) dim
//   [12..16) num_blocks
//   [16..20) num_atoms
//   [20..24) layer_id
//   [24..28) dictionary_bytes
//   [28..32) block_records_bytes
//   [32..36) payload_bytes = dictionary_bytes + block_records_bytes
//   [36..40) max_rel_error (f32 metadata bits)
//   [40..44) max_sparse_atoms
//   [44]    coefficient_bits
//   [45]    min_residual_bits
//   [46]    max_residual_bits
//   [47]    lossless_fallback (0 or 1)
//   [48..52) max_bits_per_element
//   [52..64) reserved = 0
//   [64..72) checksum = FNV-1a 64 over header[0..64) || payload
//   [72..104) sha256  = SHA-256 over header[0..72) || payload
//   payload:
//     dictionary blob (dictionary_bytes)
//     num_blocks records, each byte-aligned:
//       raw record:
//         u8  header = 0x80
//         dim x f32 (bit-exact little-endian float bits)
//       sparse record:
//         u8  header: bit7=0, bit6=0, bits[5..0]=atom_count (1..num_atoms)
//         u8  bits: low nibble = coefficient_bits, high nibble = residual_bits
//         u16 f16 coefficient_scale
//         u16 f16 residual_scale
//         packed bits, zero-padded to a byte boundary:
//           atom_count x unsigned atom indices (ceil(log2(num_atoms)) bits)
//           atom_count x signed coefficient codes (two's complement)
//           dim x signed residual codes (two's complement)
//
// Decode rejects bad magic/version/codec/flags, non-zero reserved bytes,
// out-of-bounds shapes, overflow, trailing/truncated bytes, checksum or
// SHA-256 mismatch, malformed records, duplicate/out-of-range atom indices,
// invalid bit widths, negative/non-finite scales, and non-finite decoded
// values.  Failures render as typed "NODATA:<reason>" (invalid/absent input)
// or "RED:<reason>" (integrity, overflow, or unsatisfiable-budget).

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace cyber_llama {
namespace kvdict {

constexpr uint8_t  kKvDictMagic[4]        = {'K', 'V', 'D', 'C'};
constexpr uint8_t  kKvDictDictMagic[4]    = {'K', 'V', 'D', 'T'};
constexpr uint16_t kKvDictVersion         = 1;
constexpr uint16_t kKvDictDictVersion     = 1;
constexpr uint8_t  kKvDictCodecClassical  = 0;
constexpr uint8_t  kKvDictDictCodec       = 0;
constexpr size_t   kKvDictHeaderBytes     = 104;
constexpr size_t   kKvDictDictHeaderBytes = 96;

constexpr uint32_t kKvDictMaxAtoms        = 32;
constexpr uint32_t kKvDictMaxDim          = 256;
constexpr uint32_t kKvDictMaxBlocks       = 65536;
constexpr uint64_t kKvDictMaxElements     = 1ULL << 24; // 16,777,216 floats
constexpr uint64_t kKvDictMaxPayloadBytes = 1ULL << 30; // 1 GiB
constexpr uint8_t  kKvDictMinBits         = 2;
constexpr uint8_t  kKvDictMaxBits         = 12;
constexpr uint32_t kKvDictMaxTrainBlocks  = 2048;
constexpr uint32_t kKvDictMaxIterations   = 32;
constexpr uint32_t kKvDictMaxRefineIters  = 16;

// -----------------------------------------------------------------------------
// Status / typed absence
// -----------------------------------------------------------------------------

enum class KvDictStatus : int32_t {
    Ok                       = 0,
    InvalidArgument          = -1,
    ConfigInvalid            = -2,
    InvalidDictionary        = -3,
    ShapeMismatch            = -4,
    NonFiniteInput           = -5,
    DegenerateTraining       = -6,
    SizeOverflow             = -7,
    ErrorBudgetUnsatisfiable = -8,
    TruncatedWire            = -9,
    TrailingBytes            = -10,
    BadMagic                 = -11,
    UnsupportedVersion       = -12,
    ChecksumMismatch         = -13,
    DigestMismatch           = -14,
    MalformedPayload         = -15,
    NonFiniteDecoded         = -16,
};

const char * kv_dict_status_reason(KvDictStatus status) noexcept;

inline bool kv_dict_ok(KvDictStatus status) noexcept {
    return status == KvDictStatus::Ok;
}

// -----------------------------------------------------------------------------
// Self-contained FIPS 180-4 SHA-256 / digest formatting (clean-room)
// -----------------------------------------------------------------------------

void kv_dict_sha256_bytes(const uint8_t * data, size_t len, uint8_t out[32]);
std::string kv_dict_digest_hex(const uint8_t digest[32]);

// -----------------------------------------------------------------------------
// Dictionary training
// -----------------------------------------------------------------------------

struct KvDictTrainConfig {
    // Total atom budget. 1..kKvDictMaxAtoms. Must cover svd_atoms +
    // kmeans_atoms.
    uint32_t max_atoms = 16;
    // Number of deterministic SVD covariance atoms requested (0..max_atoms).
    // Clamped to dim during training.
    uint32_t svd_atoms = 4;
    // Number of deterministic farthest-point k-means centroid atoms requested
    // (0..max_atoms). svd_atoms + kmeans_atoms must be <= max_atoms.
    uint32_t kmeans_atoms = 8;
    // Lloyd k-means iteration cap. 0..kKvDictMaxIterations.
    uint32_t max_iterations = 8;
    // Bounded MOD-style sparse dictionary refinement iterations.
    // 0..kKvDictMaxRefineIters.
    uint32_t refine_iterations = 2;
    // OMP atom cap used when computing training codes for refinement.
    // 1..max_atoms.
    uint32_t max_sparse_atoms = 4;
    // Cap on training rows used (deterministic evenly-spaced subsample).
    // 1..kKvDictMaxTrainBlocks.
    uint32_t max_train_blocks = 512;
    // Deterministic seed recorded in the serialized dictionary (no RNG is
    // used; all initializers are deterministic).
    uint32_t seed = 1;
    // Layer tag preserved in the serialized dictionary and receipts.
    uint32_t layer_id = 0;
    // Atoms with squared norm <= min_atom_energy are discarded.
    // Must be finite and in (0, 1).
    double min_atom_energy = 1e-10;
    // Unit-normalize final atoms.
    bool normalize_atoms = true;
    // Drop near-duplicate atoms (|dot| > 1 - 1e-6).
    bool deduplicate_atoms = true;
};

bool kv_dict_train_config_valid(const KvDictTrainConfig & cfg) noexcept;

struct KvDictDictionary {
    uint32_t dim = 0;
    uint32_t num_atoms = 0;
    uint32_t layer_id = 0;
    uint32_t train_seed = 0;
    uint32_t train_max_atoms = 0;
    uint32_t train_max_iterations = 0;
    uint32_t train_svd_atoms_used = 0;
    uint32_t train_kmeans_atoms_used = 0;
    uint32_t train_kmeans_iters_used = 0;
    uint32_t train_refine_iters_used = 0;
    // num_atoms rows of dim floats, row-major.
    std::vector<float> atoms;
};

// Validates shape, size, finiteness, non-zero atom norms, and that
// atoms.size() == dim * num_atoms.
bool kv_dict_dictionary_valid(const KvDictDictionary & dict) noexcept;

struct KvDictTrainStats {
    uint32_t dim = 0;
    uint32_t samples_used = 0;
    uint32_t atoms = 0;
    uint32_t svd_atoms_used = 0;
    uint32_t kmeans_atoms_used = 0;
    uint32_t kmeans_iterations_used = 0;
    uint32_t refine_iterations_used = 0;
    // Mean relative Frobenius OMP error over the training samples using the
    // final dictionary and cfg.max_sparse_atoms (unquantized coefficients).
    double train_rel_error = 0.0;
    KvDictStatus status = KvDictStatus::Ok;
};

KvDictStatus kv_dict_train_dictionary(const float * train, size_t n_train,
                                      uint32_t dim,
                                      const KvDictTrainConfig & cfg,
                                      KvDictDictionary & out,
                                      KvDictTrainStats * stats = nullptr);

// Serialize / deserialize the KVDT dictionary blob (header + checksum + SHA).
KvDictStatus kv_dict_serialize_dictionary(const KvDictDictionary & dict,
                                          std::vector<uint8_t> & wire);
KvDictStatus kv_dict_deserialize_dictionary(const uint8_t * wire,
                                            size_t wire_len,
                                            KvDictDictionary & out);

// -----------------------------------------------------------------------------
// Codec configuration and stats
// -----------------------------------------------------------------------------

struct KvDictCodecConfig {
    // Maximum OMP iterations / active atoms per block. 1..kKvDictMaxAtoms.
    uint32_t max_sparse_atoms = 8;
    // Signed two's-complement coefficient bit width (2..12).
    uint8_t coefficient_bits = 8;
    // Residual bit-width ladder tried by the adaptive encoder (2..12,
    // min <= max).
    uint8_t min_residual_bits = 2;
    uint8_t max_residual_bits = 4;
    // Per-block relative Frobenius error budget, finite in [0, 1].
    double max_rel_error = 0.05;
    // Exact bit-preserving raw fallback for OOD/over-budget blocks.
    bool lossless_fallback = true;
    // Optional sparse-record bit budget (bits per block element, including
    // the 6-byte sparse prefix, support, coefficients and residual codes;
    // excludes shared dictionary/header). 0 disables the check. 1..64.
    uint32_t max_bits_per_element = 0;
};

bool kv_dict_config_valid(const KvDictCodecConfig & cfg) noexcept;

struct KvDictStats {
    uint32_t dim = 0;
    uint32_t blocks = 0;
    uint32_t num_atoms = 0;
    uint32_t layer_id = 0;
    uint32_t sparse_blocks = 0;
    uint32_t raw_blocks = 0;
    uint32_t ood_fallback_blocks = 0;
    uint32_t max_support_used = 0;
    uint64_t total_support_atoms = 0;
    double mean_support_atoms = 0.0;
    double mean_residual_bits = 0.0;
    uint64_t raw_bytes = 0;
    uint64_t wire_bytes = 0;
    uint64_t dictionary_bytes = 0;
    uint64_t payload_bytes = 0;
    double bits_per_element = 0.0; // wire_bytes * 8 / elements
    double memory_ratio = 1.0;     // wire_bytes / raw_bytes
    double rel_frobenius_error = 0.0; // overall over all blocks
    double max_block_rel_error = 0.0;
    double mae = 0.0;
    double max_abs_error = 0.0;
    bool lossless_fallback_used = false;
    KvDictStatus status = KvDictStatus::Ok;
};

// Encode blocks (num_blocks x dict.dim row-major floats) using dict.
// On failure wire is cleared and stats.status carries the typed error.
KvDictStatus kv_dict_encode(const KvDictDictionary & dict,
                            const float * blocks, size_t num_blocks,
                            const KvDictCodecConfig & cfg,
                            std::vector<uint8_t> & wire,
                            KvDictStats * stats = nullptr);

// Decode a KVDC wire into out (num_blocks * dim floats).
// On failure out is cleared and stats.status carries the typed error.
KvDictStatus kv_dict_decode(const uint8_t * wire, size_t wire_len,
                            std::vector<float> & out,
                            KvDictStats * stats = nullptr);

// -----------------------------------------------------------------------------
// Serialized-parameter receipts / canonical digests
// -----------------------------------------------------------------------------

struct KvDictReceipt {
    uint32_t dim = 0;
    uint32_t blocks = 0;
    uint32_t num_atoms = 0;
    uint32_t layer_id = 0;
    uint32_t svd_atoms_used = 0;
    uint32_t kmeans_atoms_used = 0;
    uint32_t kmeans_iters_used = 0;
    uint32_t refine_iters_used = 0;
    uint32_t train_seed = 0;
    uint32_t sparse_blocks = 0;
    uint32_t raw_blocks = 0;
    uint64_t raw_bytes = 0;
    uint64_t wire_bytes = 0;
    uint64_t dictionary_bytes = 0;
    double bits_per_element = 0.0;
    double rel_frobenius_error = 0.0;
    uint8_t digest[32] = {};            // SHA-256 of the full wire
    uint8_t dictionary_digest[32] = {}; // SHA-256 of the dictionary blob
};

// Computes SHA-256 over the wire and dictionary blob and packages the
// encoding facts plus serialized dictionary parameters into a receipt.
KvDictReceipt kv_dict_receipt(const std::vector<uint8_t> & wire,
                              const KvDictStats & stats);

// Deterministic one-line canonical receipt form.
std::string kv_dict_receipt_canonical(const KvDictReceipt & receipt);

struct KvDictDictionaryReceipt {
    uint32_t dim = 0;
    uint32_t num_atoms = 0;
    uint32_t layer_id = 0;
    uint32_t train_seed = 0;
    uint32_t train_max_atoms = 0;
    uint32_t train_max_iterations = 0;
    uint32_t svd_atoms_used = 0;
    uint32_t kmeans_atoms_used = 0;
    uint32_t kmeans_iters_used = 0;
    uint32_t refine_iters_used = 0;
    uint64_t atoms_bytes = 0;
    uint8_t digest[32] = {}; // SHA-256 of the dictionary blob
};

KvDictDictionaryReceipt kv_dict_dictionary_receipt(
    const std::vector<uint8_t> & wire);
std::string kv_dict_dictionary_receipt_canonical(
    const KvDictDictionaryReceipt & receipt);

} // namespace kvdict
} // namespace cyber_llama
