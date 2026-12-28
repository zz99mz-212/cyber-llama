#pragma once

// -----------------------------------------------------------------------------
// Clean-room deterministic KV-codec registry, selector and unified benchmark
// prototype (R209).
//
// This is a purely CLASSICAL CPU control/data-path prototype written on the
// C++17 standard library only. No quantum algorithm, quantum speedup or
// hardware claim is made; all test codecs are synthetic.
//
// Layers:
//   1. Codec descriptor: identity/version/capability/streaming/determinism,
//      per-block byte budget, declared quality bounds and lossless fallback.
//   2. Encode/decode callback adapters (std::function based, ABI-free).
//   3. Registry: register / find / list / validate (duplicates, versions,
//      descriptor invariants, fallback references).
//   4. Unified selector: evaluates every registered deterministic codec on a
//      block from its ACTUAL encoded payload size and measured relative error,
//      enforces max relative error / bit budget / byte budget, verifies a
//      self-describing envelope round trip (tamper gate) and falls back to a
//      registered lossless codec when no codec satisfies the policy.
//      Supports per-block auto, global-uniform auto and fixed-codec controls.
//   5. Envelope: magic/version/codec id/config/relative error/FNV-1a checksum
//      / SHA-256, fail-closed decode with typed RED for tamper/truncation.
//   6. Deterministic receipts: canonical text + SHA-256 digest.
//
// Typed reasons follow the repository convention:
//   "OK" | "NODATA:<reason>" | "RED:<reason>".
// -----------------------------------------------------------------------------

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace cyber_llama {
namespace kvcodec {

// -----------------------------------------------------------------------------
// Self-contained FIPS 180-4 SHA-256 (lowercase hex)
// -----------------------------------------------------------------------------

void sha256_bytes(const uint8_t * data, size_t len, uint8_t out[32]);
std::string hex_digest(const uint8_t digest[32]);
std::string sha256_hex(const void * data, size_t len);
std::string sha256_hex(const std::string & bytes);
std::string sha256_hex(const std::vector<uint8_t> & bytes);

// -----------------------------------------------------------------------------
// Status / typed absence
// -----------------------------------------------------------------------------

enum class KvCodecStatus : int32_t {
    Ok = 0,
    InvalidArgument = -1,        // RED:invalid-argument
    InvalidConfig = -2,          // RED:invalid-config
    DuplicateCodec = -3,         // RED:duplicate-codec
    NotFound = -4,               // NODATA:codec-not-found
    UnsupportedVersion = -5,     // RED:unsupported-version
    BadMagic = -6,               // RED:bad-magic
    Truncated = -7,              // RED:truncated
    MalformedEnvelope = -8,      // RED:malformed-envelope
    ChecksumMismatch = -9,       // RED:checksum-mismatch
    ShaMismatch = -10,           // RED:sha-mismatch
    Tamper = -11,                // RED:tamper
    EncodeFailed = -12,          // RED:encode-failed
    DecodeFailed = -13,          // RED:decode-failed
    InvalidPayload = -14,        // RED:invalid-payload
    NonDeterministic = -15,      // NODATA:non-deterministic
    ErrorBudgetUnsatisfiable = -16, // NODATA:error-budget-unsatisfiable
    BitBudgetUnsatisfiable = -17,   // NODATA:bit-budget-unsatisfiable
    ByteBudgetUnsatisfiable = -18,  // NODATA:byte-budget-unsatisfiable
    NoEligibleCodec = -19,       // NODATA:no-eligible-codec
    NoFallback = -20,            // NODATA:no-lossless-fallback
};

const char * kv_codec_status_reason(KvCodecStatus status) noexcept;
inline bool kv_codec_ok(KvCodecStatus status) { return status == KvCodecStatus::Ok; }

// -----------------------------------------------------------------------------
// Codec descriptor and callback adapters
// -----------------------------------------------------------------------------

struct KvCodecDescriptor {
    std::string id;                    // non-empty, no control characters
    uint32_t version = 1;              // >= 1; (id, version) is unique
    std::string capability;            // e.g. "identity", "scalar_quant", ...
    bool streaming = false;            // codec can be streamed incrementally
    bool deterministic = true;         // bit-identical output for identical input
    uint64_t max_bytes_per_block = 0;  // 0 = unspecified; else hard payload cap
    double max_relative_error_bound = 0.0; // declared bound in [0, 1]
    double min_quality = 1.0;          // declared quality floor in [0, 1]
    bool is_lossless = false;          // exact reconstruction
    std::string lossless_fallback_id;  // optional preferred lossless fallback
    std::string default_config;        // used when request.config is empty
};

struct KvCodecRequest {
    const uint8_t * data = nullptr;    // encode: input bytes; decode: nullptr
    size_t size = 0;                   // encode: input bytes; decode: raw size
    std::string config;                // codec-specific deterministic config
    uint32_t block_index = 0;
};

using KvEncodeFn = std::function<KvCodecStatus(
    const KvCodecRequest & request,
    std::vector<uint8_t> & payload,
    double & relative_error,
    std::string & detail)>;

using KvDecodeFn = std::function<KvCodecStatus(
    const std::vector<uint8_t> & payload,
    const KvCodecRequest & request,
    std::vector<uint8_t> & output,
    std::string & detail)>;

struct KvCodecEntry {
    KvCodecDescriptor descriptor;
    KvEncodeFn encode;
    KvDecodeFn decode;
};

// Validates descriptor syntax and invariants. Returns Ok or InvalidConfig.
KvCodecStatus validate_kv_codec_descriptor(const KvCodecDescriptor & descriptor,
                                           std::string * reason = nullptr);

struct KvRegistryValidation {
    KvCodecStatus status = KvCodecStatus::Ok;
    std::string reason = "OK";
    size_t codec_count = 0;
    std::vector<std::string> issues;
    bool ok() const { return status == KvCodecStatus::Ok; }
};

class KvCodecRegistry {
public:
    // Registers a codec. Rejects invalid descriptors, empty callbacks and
    // duplicate (id, version). Same id with a different version is allowed.
    KvCodecStatus register_codec(const KvCodecDescriptor & descriptor,
                                 KvEncodeFn encode, KvDecodeFn decode,
                                 std::string * reason = nullptr);

    // version == 0 selects the highest registered version for `id`.
    const KvCodecEntry * find(const std::string & id, uint32_t version = 0) const;

    // Deterministic order: id lexicographic, then version ascending.
    std::vector<KvCodecDescriptor> list() const;
    size_t size() const { return entries_.size(); }

    // Cross-entry validation: duplicates, version monotonicity, callback
    // presence, descriptor invariants and fallback reference resolution.
    KvRegistryValidation validate() const;

private:
    std::vector<KvCodecEntry> entries_;
};

// -----------------------------------------------------------------------------
// Selection policy and results
// -----------------------------------------------------------------------------

enum class KvSelectionMode : uint8_t {
    PerBlock = 0,       // choose best codec independently per block
    GlobalUniform = 1,  // one codec for all blocks (aggregate ratio)
    FixedCodec = 2,     // matched fixed-codec control (single codec)
};

const char * kv_selection_mode_name(KvSelectionMode mode) noexcept;

struct KvSelectionPolicy {
    KvSelectionMode mode = KvSelectionMode::PerBlock;
    double max_relative_error = 0.01;   // [0, 1] (0 = lossless only)
    uint64_t bit_budget = 0;            // max payload bits per block, 0 = none
    uint64_t byte_budget_per_block = 0; // max payload bytes per block, 0 = none
    bool require_lossless_fallback = true;
    bool verify_round_trip = true;      // envelope encode/decode tamper gate
    std::string fixed_codec_id;         // FixedCodec mode target
    uint32_t fixed_codec_version = 0;   // 0 = highest version of fixed id
    std::string lossless_fallback_id;   // 0/empty = discover lossless codec
};

std::string kv_selection_policy_canonical(const KvSelectionPolicy & policy);
std::string kv_selection_policy_digest(const KvSelectionPolicy & policy);
KvCodecStatus validate_kv_selection_policy(const KvSelectionPolicy & policy,
                                           std::string * reason = nullptr);

struct KvBlockView {
    const uint8_t * data = nullptr;
    size_t size = 0;
    std::string config;      // empty = codec default_config
    uint32_t block_index = 0;
};

struct KvSelectionCandidate {
    std::string codec_id;
    uint32_t codec_version = 0;
    KvCodecStatus status = KvCodecStatus::Ok;
    bool eligible = false;
    double relative_error = 0.0;
    uint64_t encoded_bytes = 0;
    double ratio = 0.0;       // input bytes / encoded bytes
    std::string reason = "OK";
};

struct KvBlockSelection {
    uint32_t block_index = 0;
    KvCodecStatus status = KvCodecStatus::Ok;
    std::string reason = "OK";
    std::string fallback_reason; // typed reason that triggered lossless fallback
    std::string codec_id;
    uint32_t codec_version = 0;
    std::string config;
    double relative_error = 0.0;
    uint64_t encoded_bytes = 0;
    double ratio = 0.0;
    bool lossless = false;
    bool fallback_used = false;
    std::vector<uint8_t> envelope;
    std::vector<KvSelectionCandidate> candidates;
    std::string receipt_canonical;
    std::string receipt_sha256;
};

struct KvSelectionResult {
    KvCodecStatus status = KvCodecStatus::Ok;
    std::string reason = "OK";
    std::vector<KvBlockSelection> blocks;
    std::string receipt_canonical;
    std::string receipt_sha256;
};

// Single-block selection. In GlobalUniform mode behaves like PerBlock.
KvBlockSelection select_kv_codec(const KvCodecRegistry & registry,
                                 const KvSelectionPolicy & policy,
                                 const KvBlockView & block);

// Multi-block selection honoring policy.mode. In GlobalUniform and FixedCodec
// modes every block uses the same chosen codec. Empty block list is invalid.
KvSelectionResult select_kv_codecs(const KvCodecRegistry & registry,
                                   const KvSelectionPolicy & policy,
                                   const std::vector<KvBlockView> & blocks);

// -----------------------------------------------------------------------------
// Self-describing envelope
// -----------------------------------------------------------------------------
//
// Wire format (little-endian, 88-byte header):
//   [ 0.. 4)  magic        = "KVCR"
//   [ 4.. 6)  envelope version = 1
//   [ 6.. 8)  flags        = bit0 lossless codec
//   [ 8..12)  codec_version
//   [12..16)  codec_id_len
//   [16..20)  config_len
//   [20..24)  reserved     = 0
//   [24..32)  raw_size     = uncompressed output bytes
//   [32..40)  payload_len
//   [40..48)  relative_error (IEEE-754 f64 bits)
//   [48..56)  checksum     = FNV-1a 64 over header[0..48) + id + config + payload
//   [56..88)  SHA-256 over header[0..56) + id + config + payload
//   [88..  )  codec id, config, payload
//
// Decode is fail-closed: bad magic/version, truncation, trailing bytes,
// checksum/SHA mismatch, unknown codec and callback failure all return typed
// error reasons and leave the output untouched.

constexpr size_t kKvEnvelopeHeaderBytes = 88;
constexpr uint16_t kKvEnvelopeVersion = 1;

struct KvEncodeRequest {
    std::string codec_id;
    uint32_t codec_version = 0; // 0 = highest registered version
    const uint8_t * data = nullptr;
    size_t size = 0;
    std::string config;         // empty = codec default_config
    uint32_t block_index = 0;
};

struct KvEnvelopeInfo {
    std::string codec_id;
    uint32_t codec_version = 0;
    std::string config;
    double relative_error = 0.0;
    uint64_t payload_bytes = 0;
    bool lossless = false;
};

KvCodecStatus encode_kv_envelope(const KvCodecRegistry & registry,
                                 const KvEncodeRequest & request,
                                 std::vector<uint8_t> & envelope_out,
                                 KvEnvelopeInfo * info = nullptr,
                                 std::string * detail = nullptr);

KvCodecStatus decode_kv_envelope(const KvCodecRegistry & registry,
                                 const std::vector<uint8_t> & envelope,
                                 std::vector<uint8_t> & output,
                                 KvEnvelopeInfo * info = nullptr,
                                 std::string * detail = nullptr);

} // namespace kvcodec
} // namespace cyber_llama
