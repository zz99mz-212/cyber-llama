// SPDX-License-Identifier: MIT
// Provenance-Declaration: cyber-llama fork addition (commit 128a487c7, module str_kv_codec; rights MIT-llama-fork; base LICENSE MIT, NOTICE.cyber.md).
// Origin: original-invention (Plan 50 STR-KV adaptive spectral-tensor residual codec design).
// Clean-room: authored for cyber-llama from published algorithms, standard mathematics, public specifications and concept-level design notes; no third-party or sibling-repository code copied (NOTICE.cyber.md section 2).
// Provenance note: author declaration observed on disk; not an independent legal attestation.
#pragma once

// -----------------------------------------------------------------------------
// STR-KV: Adaptive Spectral-Tensor Residual KV codec (STRK v1) -- codec core.
//
// Clean-room, deterministic, classical CPU numerical codec for KV-cache
// micro-tiles (tokens x head_dim float blocks). This file is the codec-core
// seam of Plan 50 / R64 / R65: it defines the self-describing STRK envelope,
// the spectral front-end, the multi-mode tensor-train (TT) or low-rank matrix
// base with an analytic tail certificate, a residual quantizer reusing the
// completed KVQL / KVMP / KVRE codecs, sparse-outlier and exact-raw exception
// kinds, salience-weighted byte allocation, a bounded drift/upgrade/fallback
// ladder and a canonical receipt.
//
// CLASSICAL ONLY: C++17 standard library numerical linear algebra on the CPU.
// No quantum algorithm, quantum speedup, GPU or hardware claim is made. No
// trained model is involved. Fixtures in the accompanying test are SYNTHETIC
// unless explicitly labelled OBSERVED-CAPTURED; a green unit test is a
// synthetic proof obligation, not a model-quality claim.
//
// Composition (read-only reuse, no semantic change to the components):
//   * spectral_kernels  : FWHT and orthonormal DCT-II primitives.
//   * kv_quant_ladder   : KVQL residual quantization (Hadamard + block scalar).
//   * kv_mixed_precision_codec : KVMP residual alternative.
//   * kv_rot_entropy_codec     : KVRE residual alternative.
//   * kv_tensor_train_codec    : dense TT/matrix reconstruction from cores.
//   * kv_sensitivity_allocator : salience/importance vocabulary (allocation is
//                                re-derived here from exact measured rungs).
//
// Pipeline per block A (tokens x dim, row-major fp32):
//   S0 EXTRACT   bounds, finiteness, overflow guards.
//   S1 SALIENCE  per-token weights (or uniform 1.0), span recorded.
//   S2 SPECTRAL  bounded candidate set: identity control (always), normalized
//                Hadamard along dim, orthonormal DCT-II along tokens,
//                Hadamard x DCT-II, and an optional content-addressed PCA
//                basis supplied by the caller (never embedded in the wire).
//   S3 TT        multi-mode TT-SVD over a documented factor shape, or a 2-D
//                low-rank SVD ("MPS-only" matched control). Per-mode ranks are
//                capped; the analytic tail bound e_tt = sqrt(sum discarded
//                sigma^2) is stored.
//   S4 ALLOCATE  per-block error target from the config / global budget;
//                byte allocation across blocks by deterministic greedy
//                water-filling over exact measured rungs (K/V split, per
//                layer/head salience weights; uniform is the control).
//   S5 RESIDUAL  R = A' - B, quantized by KVQL (default), KVMP or KVRE; the
//                exact dequantized residual Rh is used in the measurement.
//   S6 EXCEPTION if no candidate meets the certificate: sparse-outlier pairs
//                (sorted index/value) or an exact raw block.
//   S7 SEARCH    bounded grid over (transform, base rank, residual codec, bits);
//                every candidate is encoded AND decoded and its error measured
//                exactly; lexicographic tie-break (bytes, rank, bits, tx_id,
//                base_kind, residual_codec, block_kind).
//   S8 ENVELOPE  header + block table + payload + per-block FNV-1a 64 +
//                raw/wire SHA-256 + version.
//   S9 FALLBACK  F0 certified STR-KV -> F1 sparse outlier -> F2 exact raw block
//                -> F4 typed refusal (no silent exceed ever).
//
// Wire format (little-endian, self-describing, fail-closed), 136-byte header:
//   [  0.. 4) magic "STRK"
//   [  4.. 6) version u16 = 1
//   [  6.. 8) header_bytes u16 = 136
//   [  8..12) flags u32 (bit0 PCA basis, bit1 sparse outlier, bit2 lossless
//             mixed, bit3 salience, bit4 uniform control, bit5 allocator
//             non-monotone, bit6 drift alarm/disable, bit7 byte budget used)
//   [ 12..20) raw_bytes u64      = sum over blocks tokens*dim*4
//   [ 20..28) wire_bytes u64     = exact total envelope length (all-in)
//   [ 28..32) block_count u32    <= kStrKvMaxBlockCount
//   [ 32..36) config_digest u32  = first 4 bytes of SHA-256(canonical config)
//   [ 36..40) reserved u32 = 0   (must be zero)
//   [ 40..72) raw_sha256         provenance binding over the raw block bytes
//   [ 72..104) wire_sha256       SHA-256 over header with this field zeroed,
//                               then the block table, then the payload
//   [104..136) basis_sha256      SHA-256 of the PCA basis f32 bytes, or zero
//   [136..   ) block table, kStrKvBlockEntryBytes = 36 per block
//   ...        payload
//
// Block table entry (36 bytes):
//   u16 layer, u16 head, u8 kind (0 K, 1 V), u8 transform (StrKvTransform),
//   u8 rank[4] (rank[0]=r0, rank[1]=r1), u8 bits, u8 block_kind,
//   u32 t0, u32 t_len, u32 payload_off, u32 payload_bytes,
//   u64 payload_fnv1a (FNV-1a 64 over the block payload bytes).
//
// Payload of a raw block (block_kind = Raw, lossless):
//   t_len*dim IEEE-754 binary32 values in original row-major order. dim is
//   inferred as payload_bytes / (4*t_len) and validated.
//
// Payload of a compressed or sparse block (block_kind = Compressed or
// SparseOutlier), 44-byte sub-header followed by sections:
//   u8 sub_version = 1, u8 base_kind, u8 residual_codec, u8 flags,
//   u32 dim, u32 d0, u32 d1, u32 d2,
//   f32 e_tt_rel, f32 residual_rel, f32 measured_rel, f32 cert_rel,
//   u32 residual_wire_bytes, u32 sparse_count,
//   base core f32 values (dense-free TT cores or matrix U*S,V),
//   residual wire bytes (KVQL/KVMP/KVRE),
//   sparse pairs: u32 index (strictly ascending), f32 exact value.
//   flags bit0 = sparse pairs present, bit1 = residual present.
//
// Validation order on decode: length -> magic -> version -> header_bytes ->
// flags/reserved -> block_count/table bounds -> table monotonic offsets and
// exact payload tiling -> per-block FNV -> raw/wire consistency -> wire SHA ->
// per-block structure -> residual decode -> finiteness -> optional raw_sha256
// check when the caller holds the raw trace.
//
// Typed absence: every status renders "OK", "NODATA:<reason>" (absent or
// invalid input/config, unsatisfiable budget) or "RED:<reason>" (integrity,
// overflow, guard, tamper). A failure is never rendered as zero or a pass.
//
// Determinism (INV-KV-13): no RNG, no wall clock, fixed reduction order. Same
// input + config + seed-free ordering => bit-identical wire bytes and decoded
// floats for a fixed build.
// -----------------------------------------------------------------------------

#include <cstddef>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace cyber_llama {
namespace strkv {

// -----------------------------------------------------------------------------
// Constants / limits
// -----------------------------------------------------------------------------

constexpr uint8_t  kStrKvMagic[4]        = {'S', 'T', 'R', 'K'};
constexpr uint16_t kStrKvVersion         = 1;
constexpr uint16_t kStrKvSubVersion      = 1;
constexpr size_t   kStrKvHeaderBytes     = 136;
constexpr size_t   kStrKvBlockEntryBytes = 36;
constexpr size_t   kStrKvSubHeaderBytes  = 44;

constexpr uint32_t kStrKvMaxBlockCount  = 1u << 20;
constexpr uint32_t kStrKvMaxTokens      = 65536u;
constexpr uint32_t kStrKvMaxDim         = 4096u;
constexpr uint32_t kStrKvMaxRank        = 64u;
constexpr uint32_t kStrKvMaxModes       = 3u;
constexpr uint32_t kStrKvMaxSparsePairs = 4096u;
constexpr uint64_t kStrKvMaxElements    = 1ull << 24;   // 16,777,216 floats
constexpr uint64_t kStrKvMaxWireBytes   = 256ull << 20; // 256 MiB

// Documented f32 accumulation allowance added to the composite certificate
// e_tt + ||R_hat||. The analytic tail e_tt is computed in double from the SVD
// spectra, while the stored base cores and the residual wire are f32; a judge
// that recomputes the certificate from the raw trace must apply the same
// allowance. It is part of the reported certificate, never hidden.
// Admission against max_rel_error uses the exact measured error by default
// (StrKvAdmission::Measured); the certificate is the auditable upper bound and
// StrKvAdmission::Certificate selects it as the admission gate instead.
constexpr double kStrKvCertFpAllowance = 1e-5;

// Header field offsets (documentation / adversarial tests).
constexpr size_t kStrKvOffsetMagic        = 0;
constexpr size_t kStrKvOffsetVersion      = 4;
constexpr size_t kStrKvOffsetHeaderBytes  = 6;
constexpr size_t kStrKvOffsetFlags        = 8;
constexpr size_t kStrKvOffsetRawBytes     = 12;
constexpr size_t kStrKvOffsetWireBytes    = 20;
constexpr size_t kStrKvOffsetBlockCount   = 28;
constexpr size_t kStrKvOffsetConfigDigest = 32;
constexpr size_t kStrKvOffsetReserved     = 36;
constexpr size_t kStrKvOffsetRawSha       = 40;
constexpr size_t kStrKvOffsetWireSha      = 72;
constexpr size_t kStrKvOffsetBasisSha     = 104;

// Global envelope flags.
constexpr uint32_t kStrKvFlagPcaBasis        = 1u << 0;
constexpr uint32_t kStrKvFlagSparseOutlier   = 1u << 1;
constexpr uint32_t kStrKvFlagLosslessMixed   = 1u << 2;
constexpr uint32_t kStrKvFlagSalience        = 1u << 3;
constexpr uint32_t kStrKvFlagUniformControl  = 1u << 4;
constexpr uint32_t kStrKvFlagAllocNonMonotone = 1u << 5;
constexpr uint32_t kStrKvFlagDrift           = 1u << 6;
constexpr uint32_t kStrKvFlagByteBudget      = 1u << 7;
constexpr uint32_t kStrKvKnownFlags          = 0xFFu;

// Per-block sub-header flags.
constexpr uint8_t kStrKvSubFlagSparse   = 1u << 0;
constexpr uint8_t kStrKvSubFlagResidual = 1u << 1;
constexpr uint8_t kStrKvKnownSubFlags   = kStrKvSubFlagSparse | kStrKvSubFlagResidual;

// -----------------------------------------------------------------------------
// Typed status / NODATA / RED reasons
// -----------------------------------------------------------------------------

enum class StrKvStatus : int32_t {
    Ok                        = 0,
    InvalidArgument           = -1,
    InvalidConfig             = -2,
    EmptyInput                = -3,
    ShapeMismatch             = -4,
    ShapeOverflow             = -5,
    NonFiniteInput            = -6,
    LimitExceeded             = -7,
    ErrorBudgetUnsatisfiable  = -8,  // NODATA:kv-certificate-unsatisfiable
    ByteBudgetUnsatisfiable   = -9,
    CertificateViolation      = -10,
    NoGain                    = -11, // NODATA:kv-codec-no-gain

    TruncatedWire             = -20,
    BadMagic                  = -21,
    UnsupportedVersion        = -22,
    MalformedHeader           = -23,
    BlockTableInvalid         = -24,
    ChecksumMismatch          = -25,
    ShaMismatch               = -26,
    MalformedPayload          = -27,
    NonCanonical              = -28,
    DecodeNonFinite           = -29,
    DecodeOverflow            = -30,
    BasisAbsent               = -31, // NODATA:kv-basis-absent
    BasisMismatch             = -32,
    TrailingBytes             = -33,
    ResidualInvalid           = -34,
};

const char * str_kv_status_reason(StrKvStatus status) noexcept;
const char * str_kv_status_reason(int32_t rc) noexcept;
inline bool str_kv_ok(StrKvStatus s) noexcept { return s == StrKvStatus::Ok; }

// Execution-class tag and honesty notice.
const char * str_kv_execution_class() noexcept;
const char * str_kv_claim_notice() noexcept;

// -----------------------------------------------------------------------------
// Deterministic hash primitives (wrappers over the completed TT codec)
// -----------------------------------------------------------------------------

uint64_t str_kv_fnv1a64(const uint8_t * data, size_t len) noexcept;
void     str_kv_sha256(const uint8_t * data, size_t len, uint8_t out[32]);
std::string str_kv_sha256_hex(const void * data, size_t len);

// -----------------------------------------------------------------------------
// Enumerations
// -----------------------------------------------------------------------------

enum class StrKvKind : uint8_t {
    Key   = 0,
    Value = 1,
};

const char * str_kv_kind_name(StrKvKind kind) noexcept;

enum class StrKvTransform : uint8_t {
    Identity     = 0, // matched control (always available)
    Hadamard     = 1, // normalized FWHT along dim
    Dct2Tokens   = 2, // orthonormal DCT-II along the token axis
    HadamardDct2 = 3, // DCT-II tokens then Hadamard dim
    PcaBasis     = 4, // caller-supplied orthonormal basis
};

const char * str_kv_transform_name(StrKvTransform tx) noexcept;

enum class StrKvBaseKind : uint8_t {
    None          = 0,
    MatrixLowRank = 1, // 2-D SVD base ("MPS-only" control)
    Tt3D          = 2, // multi-mode TT-SVD base
};

const char * str_kv_base_kind_name(StrKvBaseKind kind) noexcept;

enum class StrKvResidualCodec : uint8_t {
    None = 0,
    Kvql = 1,
    Kvmp = 2,
    Kvre = 3,
};

const char * str_kv_residual_codec_name(StrKvResidualCodec codec) noexcept;

enum class StrKvBlockKind : uint8_t {
    Compressed    = 0,
    SparseOutlier = 1,
    Raw           = 2,
};

const char * str_kv_block_kind_name(StrKvBlockKind kind) noexcept;

enum class StrKvAnchorPolicy : uint8_t {
    ProtectFinal = 0, // final-anchor rows get eps_base/divisor
    Uniform      = 1, // matched control
    Off          = 2, // negative control
};

const char * str_kv_anchor_policy_name(StrKvAnchorPolicy policy) noexcept;

// Which quantity gates candidate admission against max_rel_error.
//   Measured    - the exact encode-decode-measured relative error (default;
//                 Plan 50 §3.4 prunes on `e_meas > eps_block`).
//   Certificate - the conservative analytic upper bound e_tt + ||R_hat||
//                 (Plan 50 §3.5; expected to be loose, kept for audit).
// Either way the invariant e_meas <= cert is checked and stored.
enum class StrKvAdmission : uint8_t {
    Measured    = 0,
    Certificate = 1,
};

// -----------------------------------------------------------------------------
// Configuration
// -----------------------------------------------------------------------------

struct StrKvConfig {
    // ---- spectral front-end -------------------------------------------------
    bool allow_identity      = true; // honest matched control (tie-break wins)
    bool allow_hadamard      = true;
    bool allow_dct_tokens    = true;
    bool allow_combined      = true;
    // Optional PCA basis: dim x dim row-major orthonormal rows. Never stored
    // in the wire; the restore side must supply the identical basis, else
    // decode fails NODATA:kv-basis-absent. Empty disables the PCA candidate.
    std::vector<float> pca_basis;

    // ---- base ---------------------------------------------------------------
    bool allow_tt        = true;
    bool allow_matrix    = true; // 2-D low-rank matched control
    bool allow_zero_base = true; // degenerate TT (B = 0, e_tt = 0): pure residual
    std::vector<uint32_t> tt_rank_ladder     = {1, 2, 4, 8};
    std::vector<uint32_t> matrix_rank_ladder = {1, 2, 4, 8, 16};
    uint32_t max_tt_rank_pairs = 6;
    // Factor shape override for TT (0 = auto: [tokens, f1, f2]). Product must
    // equal tokens*dim when any field is non-zero.
    uint32_t tt_d0 = 0, tt_d1 = 0, tt_d2 = 0;
    uint32_t jacobi_sweeps = 60;
    double   jacobi_tol    = 1e-12;

    // ---- residual quantizer -------------------------------------------------
    std::vector<StrKvResidualCodec> residual_codecs = {StrKvResidualCodec::Kvql};
    std::vector<uint8_t> residual_bit_ladder = {2, 4, 6, 8};
    uint32_t residual_block_size = 32;
    bool     residual_rotate    = true;

    // ---- error / byte budget ------------------------------------------------
    bool   enforce_error_budget = true;
    StrKvAdmission admission   = StrKvAdmission::Measured;
    double max_rel_error        = 0.05; // eps_block, [0, 1]
    double certificate_slack    = 1e-6; // relative fp slack when checking
    double min_ratio            = 1.05; // KG-KV-4 no-gain floor
    uint64_t max_wire_bytes     = 0;    // 0 = kStrKvMaxWireBytes (all-in cap)
    // Global byte budget for the allocator, in sum-of-block-payload bytes
    // (header and block table excluded; use max_wire_bytes for the all-in
    // cap). 0 = per-block independent selection with no global budget.
    uint64_t total_byte_budget   = 0;

    // ---- allocation / salience ---------------------------------------------
    bool   salience_enabled = true;
    double kv_split_k       = 0.6;  // Plan 50 default 60% K / 40% V
    double salience_clip_lo = 0.25;
    double salience_clip_hi = 4.0;

    // ---- exception / fallback ladder ---------------------------------------
    bool     allow_sparse_outlier = true;
    uint32_t sparse_max_pairs     = 16;
    double   outlier_tau          = 0.5; // top-k energy share threshold
    bool     allow_raw_fallback   = true;
    bool     force_lossless       = false;

    // ---- anchor policy ------------------------------------------------------
    StrKvAnchorPolicy anchor_policy = StrKvAnchorPolicy::ProtectFinal;
    double anchor_eps_divisor       = 4.0;

    // ---- drift monitor ------------------------------------------------------
    bool     drift_enabled    = false;
    double   drift_band       = 0.02;
    double   drift_decay      = 0.9;
    uint32_t drift_hysteresis = 2;

    // ---- search bounds ------------------------------------------------------
    uint32_t max_candidates = 4096;
};

bool str_kv_config_valid(const StrKvConfig & cfg, std::string * reason = nullptr);
const char * str_kv_config_reason(const StrKvConfig & cfg) noexcept;

// Canonical one-line config rendering (PCA basis replaced by its SHA-256 hex)
// and the truncated 32-bit digest stored in the envelope.
std::string str_kv_config_canonical(const StrKvConfig & cfg);
uint32_t    str_kv_config_digest(const StrKvConfig & cfg);

// -----------------------------------------------------------------------------
// Block input / decoded output
// -----------------------------------------------------------------------------

struct StrKvBlockView {
    const float * data = nullptr; // tokens*dim row-major
    uint32_t tokens = 0;
    uint32_t dim = 0;
    uint16_t layer = 0;
    uint16_t head = 0;
    StrKvKind kind = StrKvKind::Key;
    uint32_t t0 = 0;
    // Optional per-token salience weights. When null, uniform 1.0 is used.
    const float * salience = nullptr;
    bool final_anchor = false;
};

struct StrKvDecodedBlock {
    uint16_t layer = 0;
    uint16_t head = 0;
    StrKvKind kind = StrKvKind::Key;
    StrKvTransform transform = StrKvTransform::Identity;
    StrKvBlockKind block_kind = StrKvBlockKind::Raw;
    StrKvBaseKind base_kind = StrKvBaseKind::None;
    StrKvResidualCodec residual_codec = StrKvResidualCodec::None;
    uint32_t t0 = 0;
    uint32_t tokens = 0;
    uint32_t dim = 0;
    uint32_t rank0 = 0;
    uint32_t rank1 = 0;
    uint8_t  bits = 0;
    uint32_t sparse_pairs = 0;
    bool     lossless = false;
    bool     error_measured = false; // true only when the encoder recorded it
    double   recorded_rel_error = 0.0;
    double   certified_rel_error = 0.0;
    std::vector<float> data;
};

// -----------------------------------------------------------------------------
// Stats / receipt
// -----------------------------------------------------------------------------

struct StrKvStats {
    StrKvStatus status = StrKvStatus::Ok;

    uint32_t blocks = 0;
    uint32_t compressed_blocks = 0;
    uint32_t sparse_blocks = 0;
    uint32_t raw_blocks = 0;
    uint32_t tt_blocks = 0;
    uint32_t matrix_blocks = 0;
    uint32_t residual_blocks = 0;
    uint32_t kvql_blocks = 0;
    uint32_t kvmp_blocks = 0;
    uint32_t kvre_blocks = 0;
    uint32_t transform_counts[5] = {0, 0, 0, 0, 0};

    uint32_t candidates_evaluated = 0;
    uint32_t certificate_violations = 0;
    uint32_t fallback_no_candidate = 0;
    uint32_t fallback_sparse = 0;
    uint32_t fallback_raw = 0;
    uint32_t fallback_refusal = 0;
    uint32_t drift_alarms = 0;
    uint32_t drift_upgrades = 0;
    uint32_t drift_disabled = 0;
    uint32_t allocator_upgrades = 0;
    bool     allocator_monotone = true;
    bool     salience_used = false;
    bool     uniform_control = false;
    bool     lossless_mixed = false;
    bool     byte_budget_used = false;

    uint64_t elements = 0;
    uint64_t raw_bytes = 0;
    uint64_t header_bytes = kStrKvHeaderBytes;
    uint64_t table_bytes = 0;
    uint64_t payload_bytes = 0;
    uint64_t wire_bytes = 0;
    uint64_t base_bytes = 0;
    uint64_t residual_bytes = 0;
    uint64_t outlier_bytes = 0;
    uint64_t raw_payload_bytes = 0;
    uint64_t sparse_pairs = 0;
    uint64_t budget_bytes = 0;

    double ratio = 1.0;                  // raw_bytes / wire_bytes (all-in)
    double bits_per_element_all_in = 0.0;
    double rel_error_max = 0.0;
    double rel_error_mean = 0.0;
    double cert_max = 0.0;
    double e_tt_max = 0.0;
    double allocator_lambda = 0.0;

    uint8_t rank_max = 0;
    uint8_t bits_max = 0;

    std::string wire_sha256;
    std::string raw_sha256;
};

struct StrKvReceipt {
    uint16_t version = kStrKvVersion;
    uint32_t blocks = 0;
    uint32_t compressed_blocks = 0;
    uint32_t sparse_blocks = 0;
    uint32_t raw_blocks = 0;
    uint64_t raw_bytes = 0;
    uint64_t wire_bytes = 0;
    uint64_t payload_bytes = 0;
    double   ratio = 1.0;
    double   rel_error_max = 0.0;
    double   rel_error_mean = 0.0;
    double   cert_max = 0.0;
    bool     lossless_mixed = false;
    uint32_t certificate_violations = 0;
    std::string wire_sha256;
    std::string canonical;
    std::string receipt_sha256;
};

StrKvReceipt str_kv_receipt(const std::vector<uint8_t> & wire, const StrKvStats & stats);
std::string str_kv_receipt_canonical(const StrKvReceipt & receipt);

// Validates the STRK envelope structure and SHA fields without decoding the
// payload into floats; fills the envelope-level stats fields.
StrKvStatus str_kv_inspect(const uint8_t * wire, size_t wire_len,
                           StrKvStats * stats = nullptr);

// -----------------------------------------------------------------------------
// Encode / decode
// -----------------------------------------------------------------------------

// Encode a set of KV blocks into one STRK envelope. All blocks must be
// non-empty, finite and within the documented bounds. `wire` is replaced on
// success and cleared on failure. `stats` is zeroed on entry; on failure it
// carries the typed `status` plus any diagnostics accumulated before the
// failure (never a silent pass).
StrKvStatus str_kv_encode_blocks(const std::vector<StrKvBlockView> & blocks,
                                 const StrKvConfig & cfg,
                                 std::vector<uint8_t> & wire,
                                 StrKvStats * stats = nullptr);

// Decode a STRK envelope. `cfg` supplies the optional PCA basis (and only that
// decode-relevant field). On failure `out` is cleared and `stats` zeroed.
StrKvStatus str_kv_decode_blocks(const uint8_t * wire, size_t wire_len,
                                 const StrKvConfig & cfg,
                                 std::vector<StrKvDecodedBlock> & out,
                                 StrKvStats * stats = nullptr);

// Recomputes raw_sha256 over `raw_concat` (the raw block bytes in table order)
// and compares it with the envelope field. True only on exact match. This is a
// provenance check available only to a judge that holds the raw trace; it is
// never performed by the lossy restore path.
bool str_kv_verify_raw_provenance(const uint8_t * wire, size_t wire_len,
                                  const float * raw_concat, size_t raw_count);

// -----------------------------------------------------------------------------
// Salience-weighted allocation (exposed for direct unit tests)
// -----------------------------------------------------------------------------

struct StrKvRung {
    uint32_t bytes = 0;
    double   rel_error = 1.0;
};

struct StrKvAllocCell {
    uint16_t layer = 0;
    uint16_t head = 0;
    StrKvKind kind = StrKvKind::Key;
    double salience = 1.0;
    // Ascending bytes; rel_error may be non-monotone (checked, not trusted).
    std::vector<StrKvRung> rungs;
};

struct StrKvAllocConfig {
    // Sum-of-bytes cap. 0 = unconstrained (each cell reaches its best error).
    uint64_t byte_budget = 0;
    double   kv_split_k = 0.6;
    bool     salience_enabled = true;
    double   clip_lo = 0.25;
    double   clip_hi = 4.0;
};

struct StrKvAllocResult {
    bool ok = false;
    bool monotone = true;
    bool uniform_control = false;
    const char * reason = "NODATA:infeasible";
    std::vector<uint32_t> chosen; // per cell, index into rungs
    uint64_t total_bytes = 0;
    uint64_t k_bytes = 0;
    uint64_t v_bytes = 0;
    double weighted_error = 0.0;
    double lambda = 0.0; // marginal weighted gain per byte of the last upgrade
    uint32_t upgrades = 0;
};

StrKvAllocResult str_kv_allocate(const std::vector<StrKvAllocCell> & cells,
                                 const StrKvAllocConfig & cfg);

// -----------------------------------------------------------------------------
// Drift monitor (EMA + control band + hysteresis + deterministic disable)
// -----------------------------------------------------------------------------

struct StrKvDriftKey {
    uint16_t layer = 0;
    uint16_t head = 0;
    StrKvKind kind = StrKvKind::Key;
    bool operator<(const StrKvDriftKey & other) const noexcept;
};

struct StrKvDriftConfig {
    bool     enabled = true;
    double   band = 0.02;
    double   decay = 0.9;
    uint32_t hysteresis = 2;
};

enum class StrKvDriftAction : uint8_t {
    None = 0,
    Upgrade = 1,
    Disable = 2,
};

struct StrKvDriftState {
    double ema = 0.0;
    bool initialized = false;
    uint32_t exceed_count = 0;
    bool upgraded = false;
    bool disabled = false;
};

class StrKvDriftMonitor {
public:
    explicit StrKvDriftMonitor(const StrKvDriftConfig & cfg = StrKvDriftConfig{});
    // Returns Upgrade on the first hysteresis trip and Disable on the second;
    // returns None otherwise (including when already disabled).
    StrKvDriftAction observe(const StrKvDriftKey & key, double rel_error);
    bool disabled(const StrKvDriftKey & key) const;
    StrKvDriftState state(const StrKvDriftKey & key) const;
    uint32_t alarms() const noexcept { return alarms_; }
    uint32_t upgrades() const noexcept { return upgrades_; }
    uint32_t disables() const noexcept { return disables_; }
    const StrKvDriftConfig & config() const noexcept { return cfg_; }
    void reset();

private:
    StrKvDriftConfig cfg_;
    std::map<StrKvDriftKey, StrKvDriftState> states_;
    uint32_t alarms_ = 0;
    uint32_t upgrades_ = 0;
    uint32_t disables_ = 0;
};

// -----------------------------------------------------------------------------
// Attention proxy (synthetic queries; Lemma 4-6 style diagnostics)
// -----------------------------------------------------------------------------

// KL(softmax(z) || softmax(z_hat)) for two equal-length logit vectors, plus the
// derived bound 2*max|dz| (Plan 50 Lemma 5). Returns NODATA:* on invalid input.
struct StrKvAttentionProxy {
    bool   ok = false;
    const char * reason = "OK";
    double kl = 0.0;
    double max_abs_logit_delta = 0.0;
    double kl_bound = 0.0;
    double topk_overlap[3] = {0.0, 0.0, 0.0}; // k = 1, 5, 10
    double cosine = 0.0;
};

StrKvAttentionProxy str_kv_attention_proxy(const float * logits_full,
                                           const float * logits_compressed,
                                           uint32_t n);

} // namespace strkv
} // namespace cyber_llama
