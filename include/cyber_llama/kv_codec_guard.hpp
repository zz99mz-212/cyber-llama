#pragma once

// -----------------------------------------------------------------------------
// Deterministic safe envelope / guard / quarantine layer for compressed KV
// codecs (clean-room, R220).
//
// This is a purely CLASSICAL CPU data-path validator written on the C++17
// standard library only. No quantum algorithm, quantum speedup or hardware
// claim is made. All codecs and envelopes used by the tests are synthetic.
//
// The guard treats a compressed KV envelope as UNTRUSTED input. It validates,
// in this order, before any payload-sized allocation:
//
//   1. hard envelope byte cap and fixed header presence;
//   2. magic / version / flags / reserved fields (canonical encoding);
//   3. declared section lengths with overflow-checked arithmetic and an exact
//      header + codec id + config + block table + payload total;
//   4. FNV-1a 64 checksum, then SHA-256 over the same authenticated bytes;
//   5. codec-id syntax and allowlist, canonical config key order/uniqueness;
//   6. declared output byte cap, expansion ratio / decompression-bomb cap,
//      output dimension and element-count caps;
//   7. per-block table invariants: non-zero lengths, reserved=0, finite
//      non-negative relative error within the policy bound, dimension match,
//      and exact sums equal to the declared payload/output lengths;
//   8. ownership tag, session id and rights tags (default-deny);
//   9. replay (same session+nonce) and duplicate (same envelope digest)
//      detection through a bounded deterministic ledger.
//
// Any failure is a safe reject: the result carries a typed
// "OK" | "NODATA:<reason>" | "RED:<reason>" reason, no payload is returned,
// the envelope is recorded in the bounded quarantine ledger, and a canonical
// JSON receipt sealed with SHA-256 is emitted. Accepted envelopes are recorded
// in the replay ledger and their blocks are copied only after every check.
//
// Wire format (little-endian, 128-byte header):
//   [  0..  4)  magic        = "KVG1"
//   [  4..  6)  version      = 1
//   [  6..  8)  flags        = 0 (reserved; must be canonical zero)
//   [  8.. 12)  codec_id_len
//   [ 12.. 16)  config_len
//   [ 16.. 20)  block_meta_len
//   [ 20.. 24)  block_count
//   [ 24.. 28)  output_dim
//   [ 28.. 32)  reserved0    = 0
//   [ 32.. 40)  payload_len
//   [ 40.. 48)  output_len   = declared uncompressed bytes
//   [ 48.. 56)  owner_tag
//   [ 56.. 64)  session_id
//   [ 64.. 72)  nonce
//   [ 72.. 80)  rights       (bitmask)
//   [ 80.. 88)  checksum     = FNV-1a 64 over header[0..80) + sections
//   [ 88..120)  sha256       = SHA-256 over header[0..88) + sections + payload
//   [120..128)  reserved1    = 0
//   [128..    )  codec id, config, block table, payload
//
// Block table entry (24 bytes):
//   [0..4) raw_len, [4..8) encoded_len, [8..12) dim,
//   [12..16) reserved=0, [16..24) relative_error (IEEE-754 f64 bits)
// -----------------------------------------------------------------------------

#include <cstddef>
#include <cstdint>
#include <deque>
#include <optional>
#include <string>
#include <vector>

namespace cyber_llama {
namespace kvguard {

// -----------------------------------------------------------------------------
// Self-contained FIPS 180-4 SHA-256 and FNV-1a 64
// -----------------------------------------------------------------------------

void sha256_bytes(const uint8_t * data, size_t len, uint8_t out[32]);
std::string hex_digest(const uint8_t digest[32]);
std::string sha256_hex(const void * data, size_t len);
uint64_t fnv1a64(const void * data, size_t len);

// -----------------------------------------------------------------------------
// Ownership identity and rights tags
// -----------------------------------------------------------------------------

// Canonical form is "<tenant>/<session>". Components are non-empty, at most
// 128 bytes, and contain no '/', control characters or whitespace.
struct OwnerKey {
    std::string tenant;
    std::string session;

    std::string canonical() const;
    bool operator==(const OwnerKey & other) const;
    bool operator!=(const OwnerKey & other) const { return !(*this == other); }
};

// First 8 bytes (big-endian) of SHA-256("<tenant>/<session>").
uint64_t owner_tag(const OwnerKey & owner);
bool validate_owner_key(const OwnerKey & owner, std::string * reason = nullptr);

constexpr uint64_t kRightRead   = 1ull << 0;
constexpr uint64_t kRightDecode = 1ull << 1;
constexpr uint64_t kRightExport = 1ull << 2;
constexpr uint64_t kRightTrain  = 1ull << 3;
constexpr uint64_t kRightsKnownMask =
    kRightRead | kRightDecode | kRightExport | kRightTrain;

const char * right_name(uint64_t right) noexcept;

// -----------------------------------------------------------------------------
// Typed outcomes
// -----------------------------------------------------------------------------

enum class GuardCode : int32_t {
    Ok = 0,
    InvalidArgument = -1,      // RED:invalid-argument
    BadMagic = -2,             // RED:bad-magic
    UnsupportedVersion = -3,   // RED:unsupported-version
    Truncated = -4,            // RED:truncated
    TrailingBytes = -5,        // RED:trailing-bytes
    LengthMismatch = -6,       // RED:length-mismatch
    EnvelopeTooLarge = -7,     // RED:envelope-too-large
    ChecksumMismatch = -8,     // RED:checksum-mismatch
    ShaMismatch = -9,          // RED:sha-mismatch
    NonCanonical = -10,        // RED:non-canonical
    ConfigInvalid = -11,       // RED:config-invalid
    CodecNotAllowed = -12,     // RED:codec-not-allowed
    UnknownCodec = -13,        // NODATA:unknown-codec
    ExpansionBomb = -14,       // RED:expansion-bomb
    OutputCapExceeded = -15,   // RED:output-cap-exceeded
    OutputDimExceeded = -16,   // RED:output-dim-exceeded
    OutputCountExceeded = -17, // RED:output-count-exceeded
    BlockCountExceeded = -18,  // RED:block-count-exceeded
    AllocationOverflow = -19,  // RED:allocation-overflow
    BlockCountMismatch = -20,  // RED:block-count-mismatch
    BlockLengthInvalid = -21,  // RED:block-length-invalid
    NonFiniteError = -22,      // RED:non-finite-error
    ErrorBoundExceeded = -23,  // RED:error-bound-exceeded
    DimMismatch = -24,         // RED:dim-mismatch
    UnauthorizedSession = -25, // RED:unauthorized-session
    RightsDenied = -26,        // RED:rights-denied
    ReplayDetected = -27,      // RED:replay-detected
    DuplicateEnvelope = -28,   // RED:duplicate-envelope
};

const char * guard_code_reason(GuardCode code) noexcept;
bool guard_ok(GuardCode code) noexcept;
bool guard_is_nodata(GuardCode code) noexcept;

// -----------------------------------------------------------------------------
// Policy and context
// -----------------------------------------------------------------------------

struct GuardLimits {
    uint64_t max_envelope_bytes    = 1ull << 20; // 1 MiB wire
    uint64_t max_output_bytes      = 1ull << 22; // 4 MiB declared output
    uint64_t max_expansion_ratio   = 64;          // output / payload, 0 = no ratio
    uint64_t max_output_dim        = 1ull << 16;
    uint64_t max_output_count      = 1ull << 20;  // output_dim * block_count
    uint32_t max_blocks            = 4096;
    uint32_t max_codec_id_len      = 64;
    uint32_t max_config_bytes      = 4096;
    double   max_relative_error    = 0.05;        // per-block bound, [0, 1]
};

struct GuardPolicy {
    GuardLimits limits;
    // Empty allowlist denies every codec (rights/capability default-deny).
    std::vector<std::string> allowed_codecs;
    uint64_t required_rights       = kRightRead | kRightDecode;
    bool     require_owner_match   = true;
    bool     enforce_replay        = true;
    bool     enforce_duplicate     = true;
    size_t   max_replay_entries    = 1024;
    size_t   max_quarantine_entries = 256;
};

struct GuardContext {
    OwnerKey owner;                       // caller's ownership identity
    uint64_t session_id    = 0;           // caller's session
    uint64_t granted_rights = kRightsKnownMask; // rights the caller holds
};

struct GuardBlock {
    uint32_t index          = 0;
    uint32_t raw_len        = 0;
    uint32_t encoded_len    = 0;
    uint32_t dim            = 0;
    double   relative_error = 0.0;
    std::string payload_sha256;
    std::vector<uint8_t> payload; // copied only after the envelope is accepted
};

struct GuardResult {
    GuardCode   code       = GuardCode::Ok;
    std::string reason     = "OK";
    bool        quarantined = false;

    std::string codec_id;
    std::string config;
    uint32_t    block_count = 0;
    uint32_t    output_dim  = 0;
    uint64_t    payload_bytes = 0;
    uint64_t    output_bytes  = 0;
    double      max_relative_error = 0.0;

    uint64_t owner_tag  = 0;
    uint64_t session_id = 0;
    uint64_t nonce      = 0;
    uint64_t rights     = 0;

    std::string envelope_sha256;
    std::vector<GuardBlock> blocks;

    std::string receipt_canonical;
    std::string receipt_sha256;

    bool ok() const noexcept { return code == GuardCode::Ok; }
};

struct QuarantineRecord {
    uint64_t    sequence        = 0;
    GuardCode   code            = GuardCode::Ok;
    std::string reason;
    std::string envelope_sha256;
    uint64_t    envelope_bytes  = 0;
    uint64_t    session_id      = 0;
    std::string receipt_sha256;
};

struct GuardMetrics {
    uint64_t inspected             = 0;
    uint64_t accepted              = 0;
    uint64_t rejected              = 0;
    uint64_t quarantined           = 0;
    uint64_t integrity_rejected    = 0;
    uint64_t replay_rejected       = 0;
    uint64_t duplicate_rejected    = 0;
    uint64_t unauthorized_rejected = 0;

    // Canonical JSON (sorted keys, no whitespace) and its SHA-256.
    std::string canonical() const;
    std::string sha256() const;
};

// -----------------------------------------------------------------------------
// Guard
// -----------------------------------------------------------------------------

class KvCodecGuard {
public:
    explicit KvCodecGuard(GuardPolicy policy = GuardPolicy());

    // Untrusted envelope inspection. Never throws for malformed input and
    // never allocates a payload-sized buffer before all size checks pass.
    GuardResult inspect(const uint8_t * data, size_t len, const GuardContext & context);
    GuardResult inspect(const std::vector<uint8_t> & envelope, const GuardContext & context);

    const GuardPolicy & policy() const { return policy_; }
    const GuardMetrics & metrics() const { return metrics_; }
    std::vector<QuarantineRecord> quarantine_records() const;
    size_t quarantine_size() const { return quarantine_.size(); }
    size_t replay_size() const { return replay_.size(); }

    // Clears the bounded replay/quarantine ledgers (metrics stay cumulative).
    void reset_ledgers();

private:
    struct ReplayEntry {
        uint64_t session_id = 0;
        uint64_t nonce      = 0;
        std::string digest;
    };

    GuardResult reject(GuardCode code, const uint8_t * data, size_t len,
                       uint64_t session_id, const std::string & envelope_sha);
    void finalize_accept(GuardResult & result);
    bool ledger_contains(uint64_t session_id, uint64_t nonce,
                         const std::string & digest, GuardCode * hit) const;
    void record_replay(uint64_t session_id, uint64_t nonce, const std::string & digest);

    GuardPolicy policy_;
    std::deque<ReplayEntry> replay_;
    std::deque<QuarantineRecord> quarantine_;
    uint64_t quarantine_sequence_ = 0;
    GuardMetrics metrics_;
};

// -----------------------------------------------------------------------------
// Synthetic envelope builder (tests / adversarial fixtures)
// -----------------------------------------------------------------------------

constexpr size_t   kEnvelopeHeaderBytes   = 128;
constexpr uint16_t kEnvelopeVersion        = 1;
constexpr size_t   kBlockMetaBytes         = 24;
constexpr size_t   kEnvelopeChecksumOffset = 80;
constexpr size_t   kEnvelopeShaOffset      = 88;

struct GuardBlockSpec {
    std::vector<uint8_t> payload;
    std::optional<uint32_t> wire_raw_len;
    std::optional<uint32_t> wire_enc_len;
    std::optional<uint32_t> wire_dim;
    std::optional<double>   wire_relative_error; // may be NaN for adversarial tests
    std::optional<uint64_t> wire_err_bits;       // wins over wire_relative_error
};

struct EnvelopeSpec {
    std::string codec_id = "identity.v1";
    std::string config;                 // empty or canonical "k=v;k=v"
    uint32_t output_dim = 1;
    uint64_t owner_tag_value = 0;        // written verbatim; tests pass owner_tag(ctx.owner)
    uint64_t session_id = 0;
    uint64_t nonce = 0;
    uint64_t rights = kRightRead | kRightDecode;
    std::vector<GuardBlockSpec> blocks;

    // Adversarial wire overrides: when set, the header declares this value
    // while the physical sections keep their actual bytes.
    std::optional<uint16_t> wire_version;
    std::optional<std::string> wire_magic;
    std::optional<uint16_t> wire_flags;
    std::optional<uint32_t> wire_codec_id_len;
    std::optional<uint32_t> wire_config_len;
    std::optional<uint32_t> wire_meta_len;
    std::optional<uint32_t> wire_block_count;
    std::optional<uint32_t> wire_output_dim;
    std::optional<uint32_t> wire_reserved0;
    std::optional<uint64_t> wire_payload_len;
    std::optional<uint64_t> wire_output_len;
    std::optional<uint64_t> wire_owner_tag;
    std::optional<uint64_t> wire_session_id;
    std::optional<uint64_t> wire_nonce;
    std::optional<uint64_t> wire_rights;
    std::optional<uint32_t> wire_reserved1;
};

// Builds an envelope and seals it (checksum + SHA-256) over the actual
// sections. Adversarial overrides are intentionally not validated here.
GuardCode build_envelope(const EnvelopeSpec & spec, std::vector<uint8_t> & out,
                         std::string * detail = nullptr);

// Recomputes checksum + SHA-256 for an existing structurally-parseable
// envelope after a field mutation. Returns false when the declared lengths do
// not describe the physical buffer.
bool reseal_envelope(std::vector<uint8_t> & envelope);

} // namespace kvguard
} // namespace cyber_llama
