// SPDX-License-Identifier: MIT
// Provenance-Declaration: cyber-llama fork addition (commit 128a487c7, module kv_compressed_dot; rights MIT-llama-fork; base LICENSE MIT, NOTICE.cyber.md).
// Origin: standard-engineering (direct compressed-KV dot kernel from standard Hadamard/quantization algebra).
// Clean-room: authored for cyber-llama from published algorithms, standard mathematics, public specifications and concept-level design notes; no third-party or sibling-repository code copied (NOTICE.cyber.md section 2).
// Provenance note: author declaration observed on disk; not an independent legal attestation.
#pragma once

// Clean-room classical DIRECT dot-product / attention-score kernel over
// compressed KV codes, without fully decompressing a block.
//
// Idea
// ----
// A rotation-based KV codec (the KVQL wire format produced by
// kv_quant_ladder: normalized Hadamard rotation, then per-block symmetric or
// asymmetric scalar quantization) stores codes c approximating H(x) where H is
// an orthonormal, symmetric Hadamard matrix. Decoding a block is H(c) followed
// by scale/offset reconstruction:
//
//     recon_i = scale * (c_i - zero_point)                 (symmetric)
//     recon_i = scale *  c_i + offset                      (asymmetric)
//
// For a query q the score is
//
//     q . recon = q . H(c') = (H q) . c'                   (H symmetric, orthogonal)
//
// so H is applied to the QUERY once (O(n log n) per query, amortized over every
// KV row scored with the same query), and each block costs one O(n) integer
// code dot plus two correction sums. The KV block is never dequantized into
// floats. Decompress-then-dot remains available as the reference control.
//
// Formats / adapters
// ------------------
// `KvDotAdapter` is the format extension seam. Three adapters ship here:
//   * uniform int codes (symmetric and asymmetric, 2..16 bit, int8/int4/...),
//   * codebook codes (nearest level * scale),
//   * raw f32 (lossless baseline, no rotation).
// A caller may pass any adapter; `kv_dot_find_adapter(KvDotFormat)` is the
// built-in registry lookup used by the KVQL wire entry points.
//
// Error bound
// -----------
// Every result carries a worst-case absolute bound on |direct - exact|:
//   quant term: eps * min(||qr||_1, sqrt(active) * ||qr||_2)
//     eps = half the codec step (scale/2 for uniform, scale * half max level
//     gap for codebooks, 0 for raw), qr the (rotated) query slice.
//   plus a deterministic double rounding slack.
// The bound is an upper bound, never a measurement of the true error.
//
// Guards / typed absence
// ----------------------
// Failures are typed: `kv_dot_status_reason()` renders "OK",
// "NODATA:<reason>" for unavailable input, or "RED:<reason>" for invalid,
// tampered or shape-inconsistent input. A malformed wire never silently
// falls back. `KvDotOptions::fallback_to_dequant` only applies when the wire is
// valid but the selected adapter does not support the block format.
//
// Determinism
// -----------
// Pure deterministic CPU code (C++17 standard library only). Doubles are
// accumulated in a fixed order; identical inputs produce bit-identical dot
// values and identical receipt digests. No quantum algorithm, quantum
// speedup, GPU or accelerator claim is made; every test fixture is synthetic.

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace cyber_llama {
namespace kvdot {

// KVQL wire constants mirrored for read-only parsing (see kv_quant_ladder.hpp).
constexpr size_t   kKvqlHeaderBytes = 40;
constexpr uint32_t kMaxBlockSize    = 4096;
constexpr uint32_t kMaxElements     = 64u * 1024u * 1024u;
constexpr uint8_t  kMinBits         = 2;
constexpr uint8_t  kMaxBits         = 16;

// -----------------------------------------------------------------------------
// Status / typed absence
// -----------------------------------------------------------------------------

enum class KvDotStatus : int32_t {
    Ok                = 0,
    InvalidArgument   = -1,
    ShapeMismatch     = -2,
    NonFiniteInput    = -3,
    UnsupportedFormat = -4,
    TruncatedWire     = -5,
    BadMagic          = -6,
    UnsupportedVersion= -7,
    ChecksumMismatch  = -8,
    MalformedPayload  = -9,
    InvalidBitWidth   = -10,
    InvalidScale      = -11,
    AdapterFailure    = -12,
};

const char * kv_dot_status_reason(KvDotStatus status);

inline bool kv_dot_ok(KvDotStatus status) { return status == KvDotStatus::Ok; }

// -----------------------------------------------------------------------------
// Format-agnostic block view
// -----------------------------------------------------------------------------
//
// One compressed block as an adapter sees it. `count` is the number of logical
// values in the block, `padded` the number of packed codes (KVQL always packs
// `block_size` codes), and `active` how many codes contribute to the score
// (padded when the block is rotated, count otherwise: the query tail is zero
// for the unrotated final block).

struct KvCodeBlock {
    const uint8_t * codes        = nullptr;
    uint32_t        code_bytes   = 0;
    uint32_t        count        = 0;
    uint32_t        padded       = 0;
    uint32_t        active       = 0;
    uint8_t         bits         = 0;
    bool            asymmetric   = false;
    bool            codebook     = false;
    bool            rotated      = false; // codes live in the rotated domain
    float           scale        = 0.0f;
    float           offset       = 0.0f;
    const float *   levels       = nullptr;
    uint32_t        level_count  = 0;
};

enum class KvDotFormat : uint8_t {
    KvqlUniform  = 0,
    KvqlCodebook = 1,
    RawF32       = 2,
};

// Worst-case error accounting for one block or a whole score.
struct KvDotErrorBound {
    double   abs_bound     = 0.0; // worst-case |direct - exact|
    double   quant_term    = 0.0; // eps * min(L1, L2)
    double   l1_term       = 0.0; // eps * ||qr||_1
    double   l2_term       = 0.0; // eps * sqrt(active) * ||qr||_2
    double   fp_slack      = 0.0; // double rounding slack
    double   eps_max       = 0.0; // largest per-code reconstruction step
    uint32_t blocks        = 0;

    void add(const KvDotErrorBound & other);
};

// Adapter interface: one compressed format. Implementations must be pure
// functions of the block and the rotated query.
class KvDotAdapter {
public:
    virtual ~KvDotAdapter() = default;
    virtual const char * name() const = 0;
    virtual KvDotFormat format() const = 0;
    virtual bool supports(const KvCodeBlock & block) const = 0;
    // Direct score over codes. `q_rot` has `active` usable entries (block
    // padded). Never writes the dequantized block.
    virtual KvDotStatus block_dot(const float * q_rot, const KvCodeBlock & block,
                                  double & dot, KvDotErrorBound & bound) const = 0;
    // Reference control: reconstruct the block (original domain) into `out`.
    virtual KvDotStatus block_dequant(const KvCodeBlock & block,
                                      float * out, uint32_t capacity) const = 0;
};

const KvDotAdapter & kv_dot_adapter_uniform();
const KvDotAdapter & kv_dot_adapter_codebook();
const KvDotAdapter & kv_dot_adapter_raw_f32();
const KvDotAdapter * kv_dot_find_adapter(KvDotFormat format);

// Generic dequantizer used by the decode fallback (any built-in format).
KvDotStatus kv_dequant_block(const KvCodeBlock & block, float * out, uint32_t capacity);

// -----------------------------------------------------------------------------
// Query plan: rotate the query once, reuse it for every KV row
// -----------------------------------------------------------------------------
//
// `rotated` is H applied to each power-of-two block of the zero-padded query;
// it is empty when `is_rotated == false` (the original query is used directly).
// `query` keeps the original vector for the decode fallback and for bounds.

struct KvQueryPlan {
    std::vector<float> query;
    std::vector<float> rotated;
    uint32_t           dim        = 0;
    uint32_t           block_size = 0;
    bool               is_rotated = false;
    KvDotStatus        status     = KvDotStatus::Ok;
};

KvDotStatus kv_plan_query(const float * query, uint32_t dim, uint32_t block_size,
                          bool rotate, KvQueryPlan & plan);

// Pointer to the vector an adapter should consume for this plan.
const float * kv_plan_dot_query(const KvQueryPlan & plan);

// -----------------------------------------------------------------------------
// Options / stats
// -----------------------------------------------------------------------------

struct KvDotOptions {
    bool verify_checksum     = true;
    bool allow_raw           = true;
    bool fallback_to_dequant = true;
};

struct KvDotStats {
    uint32_t   blocks          = 0;
    uint32_t   blocks_direct   = 0;
    uint32_t   blocks_fallback = 0;
    uint32_t   elements        = 0;
    uint64_t   code_bytes      = 0; // compressed code bytes touched
    uint64_t   meta_bytes      = 0; // scale/offset/level bytes touched
    uint64_t   int_macs        = 0; // code * query multiply-accumulates
    uint64_t   dequant_values  = 0; // floats materialized by the fallback
    bool       rotated         = false;
    bool       fallback        = false;
    KvDotStatus status         = KvDotStatus::Ok;
};

// -----------------------------------------------------------------------------
// Entry points
// -----------------------------------------------------------------------------
//
// `wire` is a KVQL byte string. `dim` must equal the wire element count. The
// query is indexed block-wise exactly like the KV row (block i of the query
// multiplies block i of the codes). `dot` is only written on success.

KvDotStatus kv_compressed_dot(const float * query, uint32_t dim,
                              const uint8_t * wire, size_t wire_len,
                              const KvDotAdapter & adapter,
                              double & dot, KvDotErrorBound * bound = nullptr,
                              KvDotStats * stats = nullptr,
                              const KvDotOptions & options = KvDotOptions{});

// Same, with a pre-rotated query plan (validated against the wire) and with
// the adapter chosen from the wire flags.
KvDotStatus kv_compressed_dot_with_plan(const KvQueryPlan & plan,
                                       const uint8_t * wire, size_t wire_len,
                                       const KvDotAdapter & adapter,
                                       double & dot,
                                       KvDotErrorBound * bound = nullptr,
                                       KvDotStats * stats = nullptr,
                                       const KvDotOptions & options = KvDotOptions{});

KvDotStatus kv_compressed_dot_auto(const float * query, uint32_t dim,
                                  const uint8_t * wire, size_t wire_len,
                                  double & dot,
                                  KvDotErrorBound * bound = nullptr,
                                  KvDotStats * stats = nullptr,
                                  const KvDotOptions & options = KvDotOptions{});

// Reference control: fully dequantize the wire, then dot with the original
// query. `dequant_values` counts the materialized floats.
KvDotStatus kv_dequant_dot_control(const float * query, uint32_t dim,
                                   const uint8_t * wire, size_t wire_len,
                                   double & dot, uint64_t * dequant_values = nullptr);

// -----------------------------------------------------------------------------
// Receipt / digest
// -----------------------------------------------------------------------------
//
// `digest` is SHA-256 over `kv_dot_receipt_canonical`, a fixed-order
// locale-independent record (never over the dot alone).

struct KvDotReceipt {
    uint32_t   dim             = 0;
    uint32_t   blocks          = 0;
    uint32_t   blocks_direct   = 0;
    uint32_t   blocks_fallback = 0;
    uint64_t   wire_bytes      = 0;
    uint64_t   code_bytes      = 0;
    uint64_t   meta_bytes      = 0;
    uint64_t   int_macs        = 0;
    uint64_t   dequant_values  = 0;
    double     dot             = 0.0;
    double     abs_bound       = 0.0;
    bool       rotated         = false;
    bool       fallback        = false;
    KvDotStatus status         = KvDotStatus::Ok;
    uint8_t    digest[32]       = {};
};

KvDotReceipt kv_dot_receipt(const KvDotStats & stats, double dot, double abs_bound,
                            size_t wire_len);
std::string kv_dot_receipt_canonical(const KvDotReceipt & receipt);
std::string kv_dot_digest_hex(const uint8_t digest[32]);

} // namespace kvdot
} // namespace cyber_llama
