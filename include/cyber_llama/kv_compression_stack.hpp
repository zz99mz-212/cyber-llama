#pragma once

// -----------------------------------------------------------------------------
// Clean-room composed KV compression stack (R221).
//
// Purely CLASSICAL CPU code (C++17 standard library only). No quantum
// algorithm, quantum speedup or hardware claim is made. All fixtures in the
// accompanying test are SYNTHETIC; measurements are proof obligations, not
// model-quality claims.
//
// The stack composes the completed codecs on disk into one self-describing,
// fail-closed block envelope ("KVST"):
//
//   front stage (optional)   : KVSH head-sharing / SVD low-rank split
//                              (heads > 1 uses shared-basis clustering; a single
//                              block uses a 1-head KVSH basis as its SVD stage)
//   mid stage (optional)     : ASTR-KV, KVQL, KVEC, KVOC outlier split or the
//                              clean-room integer residual quantizer (KQNT)
//   entropy / back stage     : KVEN lossless entropy coding, either directly on
//                              the quantized residual codes (KQNT) or as a
//                              lossless byte-to-int8 wrapper around an inner
//                              codec wire stream
//   envelope                 : KVST header (magic/version/codec metadata/
//                              dimensions/checksum/SHA-256) + ASCII metadata
//                              + payload. Raw IEEE-754 binary32 is the exact
//                              lossless fallback.
//
// Deterministic per-block search: every enabled configuration is actually
// encoded into a complete KVST envelope, decoded again, and measured (actual
// wire bytes including all headers/metadata, actual relative Frobenius error on
// the decoded reconstruction). Feasible candidates satisfy max_rel_error and
// optional max_wire_bytes / min_compression_ratio; the smallest feasible wire
// is selected with deterministic tie-breaks.
//
// Wire format (little-endian, KVST v1), 128-byte header + metadata + payload:
//   [ 0.. 4)   magic "KVST"
//   [ 4.. 6)   version u16 = 1
//   [ 6]       top_codec u8 (StackTopCodec)
//   [ 7]       flags u8 (bit0 lossless, bit1 fallback, bit2 wire entropy wrap,
//                        bit3 head-shared, bit4 outlier-split, bit5 entropy
//                        stage used)
//   [ 8..12)   heads u32
//   [12..16)   tokens u32
//   [16..20)   dim u32
//   [20..24)   metadata_bytes u32
//   [24..32)   raw_bytes u64 (= heads*tokens*dim*4)
//   [32..40)   payload_bytes u64
//   [40..48)   reported_rel_error f64 bits (encode measurement; decode never
//              trusts it for correctness)
//   [48..56)   checksum u64 = FNV-1a64 over integrity bytes (see below)
//   [56..64)   reserved0 u64 = 0
//   [64..96)   sha256 over integrity bytes (see below)
//   [96]       front_stage u8 (StackFrontStage)
//   [97]       mid_stage u8 (StackMidStage)
//   [98]       back_stage u8 (StackBackStage)
//   [99]       bits u8
//   [100..102) rank u16
//   [102..104) block_size u16
//   [104..108) residual_tag u32
//   [108..112) reserved1 u32 = 0
//   [112..120) plan_digest u64 = FNV-1a64(metadata)
//   [120..128) reserved2 u64 = 0
//
// Integrity bytes = header[0..48) || header[56..64) || header[96..128)
//                   || metadata || payload.
// Both the checksum and SHA-256 are computed over exactly those bytes.
//
// metadata is deterministic printable ASCII ("kvstack/v1;plan=...;").
// payload layouts:
//   Raw            : heads*tokens*dim little-endian f32 (bit-exact)
//   Astr/Kvql/Kvec : completed codec wire bytes (ASTR/KVQL/KVEC)
//   Outlier        : completed KVOC wire bytes
//   HeadShare      : completed KVSH wire bytes
//   KvenQuant      : KQNT residual container:
//                      [0..4) "KQNT", [4] bits, [5] kind (0 int8, 1 int4),
//                      [6..8) reserved=0, [8..12) block_size,
//                      [12..16) blocks, [16..20) value_count,
//                      [20..24) scales_bytes, [24..28) kven_bytes,
//                      [28..32) reserved=0, then scales f32[blocks], then
//                      KVEN wire over the quantized codes.
//   Split          : "SPLT" container:
//                      [0..4) "SPLT", [4] front_kind (1 svd, 2 head_share),
//                      [5] lowrank_storage (0 raw KVSH, 1 KVEN-wrapped KVSH),
//                      [6] residual_tag (0 zero, 1 KvenQuant, 2 KVQL, 3 KVEC,
//                          4 ASTR, 5 KVOC, 6 raw f32),
//                      [7] residual_wrapped (0 raw, 1 KVEN-wrapped),
//                      [8..12) lowrank_bytes u32, [12..16) residual_bytes u32,
//                      then lowrank bytes + residual bytes.
// If flags bit2 (wire entropy wrap) is set, payload is a KVEN Int8 wire over
// the inner payload bytes (decoded bytes -> uint8 via value+128).
//
// Typed reasons: "OK" | "NODATA:<reason>" | "RED:<reason>".
//   NODATA: invalid argument/config, empty/shape/non-finite input, budgets.
//   RED   : overflow, truncation, magic/version/codec, malformed header/
//           metadata/payload, checksum/SHA/tamper, decode failure/non-finite.

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace cyber_llama {
namespace kvstack {

constexpr size_t   kStackHeaderBytes   = 128;
constexpr uint16_t kStackWireVersion   = 1;
constexpr size_t   kStackMaxMetaBytes  = 4096;
constexpr uint32_t kStackMaxHeads      = 1024;
constexpr uint32_t kStackMaxTokens     = 4096;
constexpr uint32_t kStackMaxDim        = 4096;
constexpr uint64_t kStackMaxElements   = 1ULL << 24; // 16,777,216 floats
constexpr uint32_t kStackMaxRank       = 1024;
constexpr uint32_t kStackMaxBlockSize  = 4096;
constexpr uint8_t  kStackMagic[4]      = {'K', 'V', 'S', 'T'};

// -----------------------------------------------------------------------------
// Status / typed absence
// -----------------------------------------------------------------------------

enum class StackStatus : int32_t {
    Ok                       = 0,
    InvalidArgument          = -1,
    InvalidConfig            = -2,
    EmptyInput               = -3,
    ShapeMismatch            = -4,
    NonFiniteInput           = -5,
    OverflowLimit            = -6,
    ErrorBudgetUnsatisfiable = -7,
    ByteBudgetUnsatisfiable  = -8,
    TargetRatioUnsatisfiable = -9,
    TruncatedWire            = -10,
    BadMagic                 = -11,
    UnsupportedVersion       = -12,
    UnsupportedCodec         = -13,
    MalformedHeader          = -14,
    MalformedMetadata        = -15,
    PayloadSizeMismatch      = -16,
    TrailingData             = -17,
    ChecksumMismatch         = -18,
    ShaMismatch              = -19,
    MalformedPayload         = -20,
    DecodeFailed             = -21,
    DecodeNonFinite          = -22,
    DimensionMismatch        = -23,
    EncodeFailed             = -24,
};

const char * stack_status_reason(StackStatus status);
inline bool stack_status_ok(StackStatus status) { return status == StackStatus::Ok; }

const char * stack_execution_class();
const char * stack_scope_note();

// -----------------------------------------------------------------------------
// Hash primitives / receipts
// -----------------------------------------------------------------------------

uint64_t stack_fnv1a64(const uint8_t * data, size_t len);
void     stack_sha256(const uint8_t * data, size_t len, uint8_t out[32]);
std::string stack_sha256_hex(const uint8_t * data, size_t len);
std::string stack_digest_hex(const uint8_t digest[32]);

// -----------------------------------------------------------------------------
// Enums / configuration
// -----------------------------------------------------------------------------

enum class StackTopCodec : uint8_t {
    Raw        = 0,
    Astr       = 1,
    Kvql       = 2,
    Kvec       = 3,
    Outlier    = 4,
    HeadShare  = 5,
    KvenQuant  = 6,
    Split      = 7,
};
const char * stack_top_codec_name(StackTopCodec codec);

enum class StackFrontStage : uint8_t {
    None      = 0,
    Svd       = 1,
    HeadShare = 2,
};
const char * stack_front_stage_name(StackFrontStage stage);

enum class StackMidStage : uint8_t {
    None       = 0,
    Astr       = 1,
    Kvql       = 2,
    Kvec       = 3,
    Outlier    = 4,
    KvenQuant  = 5,
};
const char * stack_mid_stage_name(StackMidStage stage);

enum class StackBackStage : uint8_t {
    None         = 0,
    KvenEntropy  = 1,
    WireEntropy  = 2,
    OutlierSplit = 3,
};
const char * stack_back_stage_name(StackBackStage stage);

enum class StackResidualTag : uint8_t {
    Zero        = 0,
    KvenQuant   = 1,
    Kvql        = 2,
    Kvec        = 3,
    Astr        = 4,
    Outlier     = 5,
    RawFloats   = 6,
};
const char * stack_residual_tag_name(StackResidualTag tag);

constexpr uint8_t kStackFlagLossless      = 1u << 0;
constexpr uint8_t kStackFlagFallback      = 1u << 1;
constexpr uint8_t kStackFlagWireEntropy   = 1u << 2;
constexpr uint8_t kStackFlagHeadShared    = 1u << 3;
constexpr uint8_t kStackFlagOutlierSplit  = 1u << 4;
constexpr uint8_t kStackFlagEntropyStage  = 1u << 5;
constexpr uint8_t kStackKnownFlags        =
        kStackFlagLossless | kStackFlagFallback | kStackFlagWireEntropy |
        kStackFlagHeadShared | kStackFlagOutlierSplit | kStackFlagEntropyStage;

struct StackConfig {
    // Quality/byte constraints. max_rel_error == 0 means exact/lossless only.
    double   max_rel_error = 0.05;
    uint64_t max_wire_bytes = 0;          // 0 = disabled
    double   min_compression_ratio = 0.0; // raw/wire; 0 = disabled

    bool lossless_fallback = true;
    bool force_lossless = false;

    // Stage/family toggles (per-block deterministic search).
    bool enable_astr = true;
    bool enable_kvql = true;
    bool enable_kvec = true;
    bool enable_outlier = true;
    bool enable_head_share = true;
    bool enable_kven_quant = true;
    bool enable_split = true;
    bool enable_wire_entropy = true;

    // Search ladders. Values are filtered per codec capabilities.
    std::vector<uint8_t>  bits_ladder = {2u, 4u, 8u};
    std::vector<uint32_t> rank_ladder = {1u, 2u, 3u, 4u, 6u};
    std::vector<uint32_t> block_sizes = {32u, 64u};
    std::vector<uint32_t> entropy_block_sizes = {256u, 4096u};
    std::vector<uint32_t> outlier_k_ladder = {2u, 4u};

    uint32_t max_rank = 8;
    uint32_t max_candidates = 512;
    uint64_t seed = 0x9E3779B97F4A7C15ULL;
};

bool stack_config_valid(const StackConfig & cfg, std::string * reason = nullptr);
std::string stack_config_canonical(const StackConfig & cfg);
uint64_t stack_config_digest(const StackConfig & cfg);

// -----------------------------------------------------------------------------
// Structured statistics / receipts
// -----------------------------------------------------------------------------

struct StackCandidateRecord {
    std::string plan;
    StackTopCodec   top_codec = StackTopCodec::Raw;
    StackFrontStage front_stage = StackFrontStage::None;
    StackMidStage   mid_stage = StackMidStage::None;
    StackBackStage  back_stage = StackBackStage::None;
    bool wire_entropy = false;
    bool lossless = false;
    bool feasible = false;
    std::string status_reason; // "OK" or typed rejection reason
    uint64_t wire_bytes = 0;
    uint64_t payload_bytes = 0;
    double rel_frobenius_error = 0.0;
    double compression_ratio = 0.0;
    uint32_t rank = 0;
    uint8_t bits = 0;
    uint32_t block_size = 0;
    uint32_t residual_tag = 0;
};

struct StackStats {
    uint32_t heads = 0;
    uint32_t tokens = 0;
    uint32_t dim = 0;

    // Actual byte accounting. wire_bytes == envelope_bytes + payload_bytes.
    uint64_t raw_bytes = 0;
    uint64_t wire_bytes = 0;
    uint64_t header_bytes = 0;
    uint64_t metadata_bytes = 0;
    uint64_t envelope_bytes = 0;
    uint64_t container_bytes = 0;
    uint64_t payload_bytes = 0;
    // Stage contribution bytes: front is stored lowrank wire bytes; mid is the
    // mid/residual codec output before entropy wrapping; entropy is the KVEN
    // output size (for outer wire wrap it replaces the mid payload size).
    uint64_t front_stage_bytes = 0;
    uint64_t mid_stage_bytes = 0;
    uint64_t entropy_stage_bytes = 0;

    double compression_ratio = 0.0; // raw_bytes / wire_bytes
    double memory_ratio = 1.0;      // wire_bytes / raw_bytes

    // Measured actual reconstruction quality (compress side); on decode the
    // error fields are zero and error_measured is false.
    double rel_frobenius_error = 0.0;
    double mae = 0.0;
    double max_abs_error = 0.0;
    double front_stage_rel_error = 0.0;
    double mid_stage_rel_error = 0.0;
    double entropy_stage_rel_error = 0.0;
    bool   error_measured = false;

    bool lossless = false;
    bool fallback_used = false;
    bool wire_entropy_wrapped = false;
    bool residual_present = false;
    bool head_shared = false;
    bool outlier_split = false;
    bool entropy_stage_used = false;

    StackTopCodec   top_codec = StackTopCodec::Raw;
    StackFrontStage front_stage = StackFrontStage::None;
    StackMidStage   mid_stage = StackMidStage::None;
    StackBackStage  back_stage = StackBackStage::None;
    uint32_t rank = 0;
    uint8_t  bits = 0;
    uint32_t block_size = 0;
    uint32_t residual_tag = 0;
    std::string plan;
    std::string fallback_reason;
    uint64_t plan_digest = 0;

    uint32_t candidates_evaluated = 0;
    uint32_t candidates_feasible = 0;
    std::vector<StackCandidateRecord> candidates;

    std::string receipt_canonical;
    std::string receipt_sha256;
};

struct StackReceipt {
    bool valid = false;
    StackStatus status = StackStatus::InvalidArgument;
    std::string reason;
    uint32_t heads = 0;
    uint32_t tokens = 0;
    uint32_t dim = 0;
    uint64_t raw_bytes = 0;
    uint64_t payload_bytes = 0;
    uint64_t wire_bytes = 0;
    uint64_t metadata_bytes = 0;
    uint64_t checksum = 0;
    double   reported_rel_error = 0.0;
    uint8_t  flags = 0;
    StackTopCodec   top_codec = StackTopCodec::Raw;
    StackFrontStage front_stage = StackFrontStage::None;
    StackMidStage   mid_stage = StackMidStage::None;
    StackBackStage  back_stage = StackBackStage::None;
    std::string metadata;
    uint8_t digest[32] = {};
    std::string sha256_hex;
};

// Parses and integrity-checks the KVST envelope/header/metadata (not payload
// codec decode). Deterministic.
StackReceipt stack_make_receipt(const uint8_t * wire, size_t wire_len);
std::string stack_receipt_canonical(const StackReceipt & receipt);
bool stack_verify_receipt(const StackReceipt & receipt);

// -----------------------------------------------------------------------------
// Encode / decode
// -----------------------------------------------------------------------------

// Compresses one tokens x dim row-major KV block.
StackStatus kv_stack_compress(const float * block, uint32_t tokens, uint32_t dim,
                              const StackConfig & cfg,
                              std::vector<uint8_t> & out,
                              StackStats * stats = nullptr);

StackStatus kv_stack_decompress(const uint8_t * wire, size_t wire_len,
                                std::vector<float> & out,
                                uint32_t * out_tokens = nullptr,
                                uint32_t * out_dim = nullptr,
                                StackStats * stats = nullptr);

// Multi-head variant: `blocks` is heads contiguous tokens x dim matrices,
// head-major [head][token][dim]. Enables the KVSH head-sharing front/top stage.
StackStatus kv_stack_compress_heads(const float * blocks, uint32_t heads,
                                    uint32_t tokens, uint32_t dim,
                                    const StackConfig & cfg,
                                    std::vector<uint8_t> & out,
                                    StackStats * stats = nullptr);

StackStatus kv_stack_decompress_heads(const uint8_t * wire, size_t wire_len,
                                      std::vector<float> & out,
                                      uint32_t * out_heads = nullptr,
                                      uint32_t * out_tokens = nullptr,
                                      uint32_t * out_dim = nullptr,
                                      StackStats * stats = nullptr);

} // namespace kvstack
} // namespace cyber_llama
