// SPDX-License-Identifier: MIT
// Provenance-Declaration: cyber-llama fork addition (commit 128a487c7, module kv_capture_adapter; rights MIT-llama-fork; base LICENSE MIT, NOTICE.cyber.md).
// Origin: standard-engineering (captured-KV layout adapter and container plumbing).
// Clean-room: authored for cyber-llama from published algorithms, standard mathematics, public specifications and concept-level design notes; no third-party or sibling-repository code copied (NOTICE.cyber.md section 2).
// Provenance note: author declaration observed on disk; not an independent legal attestation.
#pragma once

// Clean-room deterministic adapter between captured KV tensor layouts and the
// completed classical CPU KV codecs (spectral_tensor_kv, shard_kv,
// kv_quant_ladder, kv_outlier_codec) plus an exact raw lossless lane.
//
// This is classical CPU data plumbing. No quantum algorithm, speedup or
// hardware claim is made. The adapter:
//   - describes a KV tensor layout (slots, kv_heads, tokens, head_dim,
//     f32/f16 storage, token-major/head-major element order, K/V stream
//     order), and parses either a synthetic key=value descriptor or the R214
//     capture_meta.json shape;
//   - validates shape, bounds, overflow and finiteness, and extracts canonical
//     token x (kv_heads*head_dim) K/V blocks per slot from raw layout bytes or
//     the R214 KVEX extract bundle;
//   - packs each block into a self-describing container with a required
//     128-byte per-block header followed by the complete codec wire bytes (or
//     an exact raw storage-byte payload for the lossless lane);
//   - decodes the container back into the exact original layout/storage
//     (byte-identical for the raw/lossless lane) with deterministic metrics,
//     compression ratio, typed statuses and SHA-256 bound receipts that never
//     contain raw KV data.
//
// Wire container format (little-endian, fail-closed):
//   container header, 128 bytes
//     [  0..  4) magic          = "KVCA"
//     [  4..  6) version        = 1 (u16)
//     [  6]      flags          = bit0 lossless lane used (bits 1..7 zero)
//     [  7]      granularity    = 0 per-layer-role | 1 per-token-row
//     [  8.. 12) slots
//     [ 12.. 16) kv_heads
//     [ 16.. 20) tokens
//     [ 20.. 24) head_dim
//     [ 24]      storage        = 0 f32 | 1 f16 (little-endian values)
//     [ 25]      order          = 0 token_major | 1 head_major
//     [ 26]      streams        = 0 per_slot (K then V per slot)
//                                 | 1 split_streams (all K then all V)
//     [ 27]      reserved       = 0
//     [ 28.. 32) block_count
//     [ 32.. 40) raw_bytes      = slots*2*tokens*kv_heads*head_dim*elem
//     [ 40.. 48) payload_bytes  = sum of block payload bytes
//     [ 48.. 56) wire_bytes     = total container bytes (128 + blocks*128 + payload)
//     [ 56.. 64) checksum       = FNV-1a 64 over header (checksum+sha zeroed)
//                                 followed by bytes[128..wire_bytes)
//     [ 64.. 96) sha256         = SHA-256 over header (sha field zeroed)
//                                 followed by bytes[128..wire_bytes)
//     [ 96..128) reserved       = 0
//   block header, 128 bytes, in canonical slot/role/token order
//     [  0..  4) magic          = "KVB1"
//     [  4..  6) version        = 1 (u16)
//     [  6]      role           = 0 K | 1 V
//     [  7]      flags          = bit0 raw lane | bit1 fallback | bit2 lossless
//     [  8.. 12) slot
//     [ 12.. 16) token_start
//     [ 16.. 20) rows
//     [ 20.. 24) cols           = kv_heads*head_dim
//     [ 24]      storage        = source/output storage of the block
//     [ 25]      order          = source/output order of the container
//     [ 26]      codec          = 0 raw | 1 astr | 2 shard | 3 kvquant | 4 outlier
//     [ 27]      reserved       = 0
//     [ 28.. 32) reserved       = 0
//     [ 32.. 40) raw_offset     = source byte offset of first block element
//     [ 40.. 48) raw_bytes      = rows*cols*elem
//     [ 48.. 56) payload_bytes  = bytes following this header
//     [ 56.. 64) reserved       = 0
//     [ 64.. 96) payload_sha256 = SHA-256 of the payload bytes
//     [ 96..128) raw_block_sha256 = SHA-256 of canonical original block bytes
//   payload bytes (codec wire bytes, or raw canonical block bytes for raw lane)
//
// Raw layout byte order:
//   Each matrix is tokens rows x width (= kv_heads*head_dim) columns.
//   token_major: element (t,h,d) at t*width + h*head_dim + d.
//   head_major : element (t,h,d) at h*(tokens*head_dim) + t*head_dim + d.
//   per_slot   : matrix order (slot0 K, slot0 V, slot1 K, slot1 V, ...).
//   split      : matrix order (all K slots, then all V slots).
//   Raw lane payloads are canonical row-major token rows (each width wide) in
//   the original storage (f32/f16) little-endian bytes.
//
// Failures are typed: "NODATA:<reason>" for absent/invalid inputs and
// "RED:<reason>" for integrity violations (truncation, magic, version,
// checksum, SHA, malformed headers/payloads, codec decode failures).

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace cyber_llama {
namespace kvadapter {

// Wire/header constants and hard bounds.
constexpr size_t   kContainerHeaderBytes = 128;
constexpr size_t   kBlockHeaderBytes     = 128;
constexpr uint16_t kWireVersion          = 1;
constexpr uint32_t kMaxSlots             = 256;
constexpr uint32_t kMaxKvHeads           = 256;
constexpr uint32_t kMaxTokens            = 65536;
constexpr uint32_t kMaxHeadDim           = 65536;
constexpr uint32_t kMaxWidth             = 1u << 20;
constexpr uint64_t kMaxElements          = 1ull << 26; // 64M floats
constexpr uint64_t kMaxRawBytes          = 1ull << 28; // 256 MiB
constexpr uint32_t kMaxBlocks            = 131072;
constexpr uint64_t kMaxPayloadBytes      = 1ull << 28;

// -----------------------------------------------------------------------------
// Typed status / NODATA / RED reasons
// -----------------------------------------------------------------------------

enum class KvAdapterStatus : int32_t {
    Ok                         = 0,
    // NODATA:<reason> (absent/invalid input, shape or guard)
    InvalidArgument            = -1,
    InvalidDescriptor          = -2,
    InvalidConfig              = -3,
    ShapeMismatch              = -4,
    NonFiniteInput             = -5,
    BoundsExceeded             = -6,
    OverflowGuard              = -7,
    CaptureNotObserved         = -8,
    MissingDescriptorField     = -9,
    MalformedDescriptor        = -10,
    ErrorBudgetUnsatisfiable   = -11,
    CodecEncodeFailed          = -12,
    // RED:<reason> (integrity / malformed / tamper)
    BadMagic                   = -20,
    UnsupportedVersion         = -21,
    TruncatedData              = -22,
    TruncatedWire              = -23,
    TrailingBytes              = -24,
    ChecksumMismatch           = -25,
    ShaMismatch                = -26,
    MalformedHeader            = -27,
    MalformedBlockHeader       = -28,
    MalformedBlockTable        = -29,
    UnknownCodec               = -30,
    PayloadSizeMismatch        = -31,
    PayloadDigestMismatch      = -32,
    CodecDecodeFailed          = -33,
    NonFiniteReconstruction    = -34,
    MalformedExtract           = -35,
};

// "OK", "NODATA:<reason>" or "RED:<reason>".
const char * kv_adapter_status_reason(KvAdapterStatus status) noexcept;
bool kv_adapter_ok(KvAdapterStatus status) noexcept;

// -----------------------------------------------------------------------------
// Layout descriptor
// -----------------------------------------------------------------------------

enum class KvStorage : uint8_t {
    F32 = 0,
    F16 = 1,
};

enum class KvOrder : uint8_t {
    TokenMajor = 0, // [tokens][heads*head_dim]
    HeadMajor  = 1, // [heads][tokens][head_dim]
};

enum class KvStreams : uint8_t {
    PerSlot      = 0, // slot0 K, slot0 V, slot1 K, slot1 V, ...
    SplitStreams = 1, // all K slots, then all V slots
};

struct KvLayoutDesc {
    uint32_t  slots    = 0;
    uint32_t  kv_heads = 0;
    uint32_t  tokens   = 0;
    uint32_t  head_dim = 0;
    KvStorage storage  = KvStorage::F32;
    KvOrder   order    = KvOrder::TokenMajor;
    KvStreams streams  = KvStreams::PerSlot;
};

const char * kv_adapter_storage_name(KvStorage storage) noexcept;
const char * kv_adapter_order_name(KvOrder order) noexcept;
const char * kv_adapter_streams_name(KvStreams streams) noexcept;

// Validates positivity, enum values, width/element/byte bounds and overflow.
bool kv_adapter_layout_valid(const KvLayoutDesc & layout, std::string * reason = nullptr);

// Canonical one-line descriptor; identical inputs serialize identically.
std::string kv_adapter_layout_canonical(const KvLayoutDesc & layout);

// Expected source/layout raw byte count; returns 0 and sets ok=false on invalid.
uint64_t kv_adapter_expected_raw_bytes(const KvLayoutDesc & layout, bool * ok = nullptr);

// Parses a synthetic key=value descriptor (required keys: slots, kv_heads,
// tokens, head_dim, storage, order, streams; optional version=1). Comments
// start with '#' or ';'. Unknown/duplicate keys fail closed.
KvAdapterStatus kv_adapter_parse_layout_descriptor(
        const std::string & text,
        KvLayoutDesc & out,
        std::string * reason = nullptr);

// Provenance metadata carried in receipts (digests only, never raw data).
struct KvProvenance {
    std::string label;              // "SYNTHETIC" | "CAPTURED"
    std::string capture_tool;
    std::string model_sha256;
    std::string extract_sha256;
    std::string meta_sha256;
    std::string state_blob_sha256;
};

struct KvMetaInfo {
    KvLayoutDesc layout;
    KvProvenance provenance;
    std::string  capture_status;    // top-level status token
    std::string  parse_status;      // parse.status token
    uint32_t     v_trans = 0;
    uint64_t     extract_file_bytes = 0;
    uint32_t     model_n_layer = 0;
    uint32_t     model_n_embd  = 0;
    uint32_t     model_n_head  = 0;
    uint32_t     model_n_head_kv = 0;
};

// Parses the R214 capture_meta.json shape with a small fail-closed JSON object
// reader (no external JSON library). Returns CaptureNotObserved when top-level
// status or parse.status is not OBSERVED, while still filling diagnostic fields.
KvAdapterStatus kv_adapter_parse_capture_meta(
        const std::string & json,
        KvMetaInfo & out,
        std::string * reason = nullptr);

// -----------------------------------------------------------------------------
// Hash / receipt primitives
// -----------------------------------------------------------------------------

void kv_adapter_sha256(const uint8_t * data, size_t len, uint8_t out[32]);
uint64_t kv_adapter_fnv1a64(const uint8_t * data, size_t len);
std::string kv_adapter_hex(const uint8_t * data, size_t len);

// -----------------------------------------------------------------------------
// Canonical capture tensors
// -----------------------------------------------------------------------------

struct KvMatrix {
    uint32_t rows = 0;
    uint32_t cols = 0;
    std::vector<float> data; // row-major tokens x width, finite
};

struct KvLayer {
    uint32_t slot = 0;
    KvMatrix K;
    KvMatrix V;
};

struct KvCapture {
    KvLayoutDesc layout;
    std::vector<KvLayer> layers;      // slots in ascending slot order 0..slots-1
    // Optional original/reconstructed raw layout bytes (exact storage/order).
    // Empty for a manually constructed canonical capture.
    std::vector<uint8_t> raw_bytes;
};

// Validates layout + layers (shape, finite) and, when raw_bytes is present,
// its size/finiteness and consistency with the canonical layers.
KvAdapterStatus kv_adapter_validate_capture(
        const KvCapture & capture,
        std::string * reason = nullptr);

// Parses raw layout bytes into canonical token x width K/V layers.
KvAdapterStatus kv_adapter_capture_from_raw(
        const KvLayoutDesc & layout,
        const uint8_t * raw,
        size_t raw_len,
        KvCapture & out,
        std::string * reason = nullptr);

// Serializes canonical layers into raw layout bytes deterministically.
KvAdapterStatus kv_adapter_capture_to_raw(
        const KvCapture & capture,
        std::vector<uint8_t> & out_raw,
        std::string * reason = nullptr);

struct KvExtractInfo {
    uint32_t version   = 0;
    uint32_t n_slots   = 0;
    uint32_t n_cells   = 0;
    uint32_t n_head_kv = 0;
    uint32_t head_dim  = 0;
    uint32_t v_trans   = 0;
    uint64_t file_bytes = 0;
    uint8_t  sha256[32] = {};
};

// Parses the R214 KVEX0001 extract bundle (read-only memory view).
KvAdapterStatus kv_adapter_capture_from_extract(
        const uint8_t * data,
        size_t len,
        KvCapture & out,
        KvExtractInfo * info = nullptr,
        std::string * reason = nullptr);

// -----------------------------------------------------------------------------
// Codec selection / configuration
// -----------------------------------------------------------------------------

enum class KvCodecId : uint8_t {
    Raw            = 0, // exact adapter raw storage-byte lane
    Astr           = 1, // spectral_tensor_kv
    Shard          = 2, // shard_kv
    KvQuantLadder  = 3, // kv_quant_ladder
    Outlier        = 4, // kv_outlier_codec
};

enum class KvBlockGranularity : uint8_t {
    PerLayerRole = 0, // one block per (slot, K/V), rows=tokens
    PerTokenRow  = 1, // one block per (slot, K/V, token), rows=1
};

const char * kv_adapter_codec_name(KvCodecId codec) noexcept;
const char * kv_adapter_granularity_name(KvBlockGranularity g) noexcept;

struct KvAdapterConfig {
    KvCodecId codec = KvCodecId::KvQuantLadder;
    bool lossless = false; // force exact raw lane for every block
    KvBlockGranularity granularity = KvBlockGranularity::PerLayerRole;
    bool allow_raw_fallback = true;
    bool enforce_error_budget = true;
    double max_rel_error = 0.05; // finite in [0, 1]
    bool rotate = true;
    uint8_t quant_bits = 8;         // kv_quant_ladder bits 2..16
    uint32_t quant_block_size = 32; // power of two when rotate is true
    uint32_t max_rank = 8;          // <= 64
    uint32_t outlier_k = 4;
    bool outlier_channel_mode = true;
    bool outlier_f16 = true;        // binary16 outliers (fallback to f32 if needed)
};

bool kv_adapter_config_valid(const KvAdapterConfig & cfg, std::string * reason = nullptr);

// -----------------------------------------------------------------------------
// Stats / metrics / receipts
// -----------------------------------------------------------------------------

struct KvBlockStat {
    uint32_t slot = 0;
    uint8_t  role = 0; // 0 K | 1 V
    uint32_t token_start = 0;
    uint32_t rows = 0;
    uint32_t cols = 0;
    KvCodecId codec = KvCodecId::Raw;
    bool raw_lane = false;
    bool fallback = false;
    bool lossless = false;
    uint64_t raw_bytes = 0;
    uint64_t payload_bytes = 0;
    uint64_t raw_offset = 0;
    double rel_frobenius_error = 0.0;
    double mae = 0.0;
    double max_abs_error = 0.0;
    uint8_t payload_sha256[32] = {};
    uint8_t raw_block_sha256[32] = {};
};

struct KvAdapterStats {
    bool encode_side = false;
    bool lossless = false;
    bool error_measured = false;
    uint32_t blocks = 0;
    uint32_t codec_blocks = 0;
    uint32_t raw_blocks = 0;
    uint32_t fallback_blocks = 0;
    uint32_t codec_block_counts[5] = {0, 0, 0, 0, 0};
    uint64_t raw_bytes = 0;
    uint64_t wire_bytes = 0;
    uint64_t payload_bytes = 0;
    uint64_t block_header_bytes = 0;
    uint64_t container_header_bytes = 0;
    double compression_ratio = 0.0; // raw_bytes / wire_bytes
    double rel_frobenius_error = 0.0;
    double mae = 0.0;
    double max_abs_error = 0.0;
    uint8_t wire_sha256[32] = {};
    std::vector<KvBlockStat> block_stats;
};

struct KvAdapterReceipt {
    KvAdapterStatus status = KvAdapterStatus::InvalidArgument;
    std::string reason; // "OK" | "NODATA:<reason>" | "RED:<reason>"
    std::string label;  // "SYNTHETIC" | "CAPTURED" | "DECODE"
    KvProvenance provenance;
    KvLayoutDesc layout;
    KvBlockGranularity granularity = KvBlockGranularity::PerLayerRole;
    bool lossless = false;
    bool error_measured = false;
    uint32_t blocks = 0;
    uint32_t codec_blocks = 0;
    uint32_t raw_blocks = 0;
    uint32_t fallback_blocks = 0;
    uint64_t raw_bytes = 0;
    uint64_t wire_bytes = 0;
    uint64_t payload_bytes = 0;
    double compression_ratio = 0.0;
    double rel_frobenius_error = 0.0;
    double mae = 0.0;
    double max_abs_error = 0.0;
    uint8_t wire_sha256[32] = {};
    uint8_t layout_sha256[32] = {};
};

// Deterministic one-line / JSON receipts. They contain metadata, digests and
// metrics only; raw KV bytes are never rendered or embedded.
std::string kv_adapter_receipt_canonical(const KvAdapterReceipt & receipt);
std::string kv_adapter_receipt_json(const KvAdapterReceipt & receipt);

struct KvReconMetrics {
    bool defined = false;
    double rel_frobenius = 0.0;
    double mae = 0.0;
    double max_abs_error = 0.0;
};

// Compares two captures with identical layouts/layers elementwise.
KvAdapterStatus kv_adapter_compare(
        const KvCapture & reference,
        const KvCapture & reconstructed,
        KvReconMetrics & out,
        std::string * reason = nullptr);

// -----------------------------------------------------------------------------
// Encode / decode
// -----------------------------------------------------------------------------

// Packs canonical capture into the KVCA container with per-block headers.
KvAdapterStatus kv_adapter_encode(
        const KvCapture & capture,
        const KvAdapterConfig & cfg,
        std::vector<uint8_t> & wire,
        KvAdapterStats * stats = nullptr,
        KvAdapterReceipt * receipt = nullptr,
        const KvProvenance * provenance = nullptr);

// Validates and decodes a KVCA container back into the declared layout/storage.
KvAdapterStatus kv_adapter_decode(
        const uint8_t * wire,
        size_t wire_len,
        KvCapture & out,
        KvAdapterStats * stats = nullptr,
        KvAdapterReceipt * receipt = nullptr);

} // namespace kvadapter
} // namespace cyber_llama
