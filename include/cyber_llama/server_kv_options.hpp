#pragma once

// -----------------------------------------------------------------------------
// Clean-room deterministic server / request KV-compression configuration
// parser, bounded validator and legacy-adapter prototype (R257).
//
// Purely CLASSICAL CPU control-plane code written on the C++17 standard
// library only. No codec is executed here, no GPU/Vulkan path is touched and
// no inference/runtime state is mutated. All parsing, validation, canonical
// formatting and SHA-256 receipts are deterministic.
//
// Layers (lowest -> highest precedence):
//   default  <  profile (structured config)  <  env  <  request
//
// Supported codec names:
//   none | lossless | ckv2 | mps | kvec | kvql | astr | shard | lattice |
//   dictionary | pq | tt | autoencoder | mixed | stack | rotentropy | mixedprec
// Aliases:
//   rotentropy = kv-rot-entropy / kv_rot_entropy / kvre (KVRE, R235/R284)
//   mixedprec  = kv-mixed-precision / kv_mixed_precision / kvmp (KVMP, R255/R284)
//
// KVMP v2 typed options (R372; all default-inert v1, only valid with
// codec=mixedprec / its aliases):
//   mixedprec_wire_version=1|2        (alias kvmp_wire_version; 1 default)
//   mixedprec_compact_metadata=bool   (alias kvmp_compact_metadata; needs v2)
//   mixedprec_allow_w10|w12|w16=bool  (aliases kvmp_allow_w10|w12|w16; need v2)
//   mixedprec_allocator=0|1|legacy|greedy|refine|downgrade (alias kvmp_allocator)
// v1 plus any v2-only feature is RED:conflict; invalid versions/allocators are
// RED:out-of-range; non-mixedprec codecs reject non-default KVMP fields.
// Canonical text/digest only adds these lines when non-default.
//
// Typed safety convention:
//   "OK" | "NODATA:<reason>" | "RED:<reason>"
//
// The legacy descriptor mirrors `cyber_llama::horizon::KvCodecPolicyConfig`
// field-for-field for the eight policies with a production call path through
// long_horizon_kv (ckv2-lossless, mps-lowrank, kvec-error-compensated,
// kvql-quant-ladder, astr-spectral-tensor, shard-kv, kv-rot-entropy,
// kv-mixed-precision). It deliberately does not include long_horizon_kv.hpp so
// this prototype stays header-light and can be compiled without the
// ggml/llama include path; the standalone KVRE/KVMP codec headers carry their
// pure C++17 config structs.
// -----------------------------------------------------------------------------

#include "cyber_llama/kv_mixed_precision_codec.hpp"
#include "cyber_llama/kv_rot_entropy_codec.hpp"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace cyber_llama {
namespace serverkv {

constexpr uint32_t kSchemaVersion = 1;

// Bounded server-side ceilings. These are intentionally tighter than or equal
// to the underlying codec hard limits so a request cannot ask for an
// unverifiable or pathological configuration.
constexpr uint32_t kMinBits = 2;
constexpr uint32_t kMaxBits = 16;
constexpr uint32_t kMaxRank = 1024;
constexpr uint32_t kMaxBlockSize = 4096;
constexpr uint32_t kMaxQjlProjections = 256;
constexpr uint32_t kMaxSalienceEntries = 4096;
constexpr uint32_t kMaxStackDepth = 8;
constexpr uint32_t kMaxOptionsPerLayer = 64;
constexpr uint32_t kMaxMinTokensDim = 1048576;
constexpr size_t kMaxConfigTextBytes = 64u * 1024u;
constexpr size_t kMaxOptionValueBytes = 256u;
constexpr double kMinCompressionRatio = 1.0;
constexpr double kMaxCompressionRatio = 1.0e6;
constexpr double kMaxErrorBudget = 0.25;

// KVMP (mixedprec) additive R319 v2 options. Defaults are inert and reproduce
// the legacy v1 wire/config/digest exactly:
//   mixedprec_wire_version   1 (default, legacy v1) or 2 (extended wire)
//   mixedprec_compact_metadata bool; requires wire version 2
//   mixedprec_allow_w10/w12/w16 bool; require wire version 2
//   mixedprec_allocator      0 = legacy greedy (default), 1 = greedy plus
//                            deterministic byte-saving downgrade refinement
// Option-key aliases: kvmp_* and hyphenated forms normalize to the same keys.
// Named allocator values: 0/legacy/greedy; 1/refine/downgrade/greedy-refine/
// downgrade-refine.
constexpr uint32_t kMinMixedprecWireVersion = 1;
constexpr uint32_t kMaxMixedprecWireVersion = 2;
constexpr uint32_t kMaxMixedprecAllocator = 1;
static_assert(kMinMixedprecWireVersion == kvmp::kKvMpWireVersion,
              "KVMP v1 wire version drift");
static_assert(kMaxMixedprecWireVersion == kvmp::kKvMpWireVersionExtended,
              "KVMP v2 wire version drift");

// -----------------------------------------------------------------------------
// Codec identity
// -----------------------------------------------------------------------------

enum class Codec : uint8_t {
    None = 0,
    Lossless,
    Ckv2,
    Mps,
    Kvec,
    Kvql,
    Astr,
    Shard,
    Lattice,
    Dictionary,
    Pq,
    Tt,
    Autoencoder,
    Mixed,
    Stack,
    Rotentropy, // R235/R284 KVRE rotate + scalar quant + entropy
    Mixedprec,  // R255/R284 KVMP mixed-precision tile ladder
};

const char * codec_name(Codec codec) noexcept;
bool parse_codec_name(const std::string & name, Codec & out) noexcept;
bool codec_is_lossless(Codec codec) noexcept;
bool codec_is_lossy(Codec codec) noexcept;
bool codec_in_legacy_policy(Codec codec) noexcept;

// -----------------------------------------------------------------------------
// Typed status / reason
// -----------------------------------------------------------------------------

enum class StatusCode : int32_t {
    Ok = 0,
    InvalidArgument = -1,       // RED:invalid-argument
    UnknownOption = -2,         // NODATA:unknown-option
    UnsupportedCodec = -3,      // NODATA:unsupported-codec
    MissingRequired = -4,       // NODATA:missing-required
    MalformedConfig = -5,       // RED:malformed-config
    DuplicateOption = -6,       // RED:duplicate-option
    InvalidValue = -7,          // RED:invalid-value
    NonFinite = -8,             // RED:non-finite
    OutOfRange = -9,            // RED:out-of-range
    OverBudget = -10,           // RED:over-budget
    Conflict = -11,             // RED:conflict
    UnsupportedCombination = -12, // RED:unsupported-combination
    UnsafeConfig = -13,         // RED:unsafe-config
    SecretDetected = -14,       // RED:secret-detected
    EnvInjection = -15,         // RED:env-injection
    TamperDetected = -16,       // RED:tamper
};

const char * status_reason(StatusCode status) noexcept;

// -----------------------------------------------------------------------------
// Raw sparse option layer (produced by any parser or supplied directly)
// -----------------------------------------------------------------------------

struct RawKvOptions {
    std::optional<std::string> codec;
    std::optional<uint32_t> bits;
    std::optional<uint32_t> rank;
    std::optional<uint32_t> block;
    std::optional<bool> qjl;
    std::optional<uint32_t> qjl_projections;
    std::optional<double> error_budget;
    std::optional<bool> fallback;
    std::optional<bool> pinned;
    std::optional<std::vector<float>> salience;
    std::optional<double> min_compression_ratio;
    std::optional<uint32_t> min_tokens;
    std::optional<uint32_t> min_dim;
    std::optional<bool> rank_adaptive;
    std::optional<std::vector<std::string>> stack;

    // Additive KVMP v2 options (all default unset/inert v1).
    std::optional<uint32_t> mixedprec_wire_version;
    std::optional<bool> mixedprec_compact_metadata;
    std::optional<bool> mixedprec_allow_w10;
    std::optional<bool> mixedprec_allow_w12;
    std::optional<bool> mixedprec_allow_w16;
    std::optional<uint32_t> mixedprec_allocator;

    bool has_any() const noexcept;
};

struct ParseResult {
    StatusCode status = StatusCode::Ok;
    std::string reason = "OK";
    RawKvOptions options;

    bool ok() const noexcept { return status == StatusCode::Ok; }
};

// Typed CLI-style options: "key=value" or "--key=value".
ParseResult parse_typed_options(const std::vector<std::string> & tokens);

// Environment variables with prefix "CYBER_LLAMA_SERVER_KV_". Variables
// outside the prefix are ignored; malformed/injected prefixed names and values
// are rejected with typed RED reasons.
ParseResult parse_env_options(
        const std::vector<std::pair<std::string, std::string>> & env);

// NUL-terminated envp (e.g. ::environ). Unprefixed entries are ignored.
ParseResult parse_envp(const char * const * envp);

// Structured profile config: either flat "key=value" / "key: value" lines
// (blank lines and '#' comments allowed) or a flat JSON object with scalar
// and scalar-array values.
ParseResult parse_structured_config(const std::string & text);

// -----------------------------------------------------------------------------
// Resolved canonical configuration
// -----------------------------------------------------------------------------

struct ResolvedKvConfig {
    Codec codec = Codec::Ckv2;
    uint32_t bits = 0;               // effective; 0 = unused/automatic
    uint32_t rank = 0;               // effective; 0 = unused
    uint32_t block = 0;              // block/group size; 0 = unused/auto
    bool use_qjl = false;
    uint32_t qjl_projections = 0;
    double error_budget = 0.0;       // [0, kMaxErrorBudget]
    bool fallback = false;           // lossless fallback permitted
    bool pinned = true;              // pinned anchors protected
    std::vector<float> salience;      // positive finite weights, empty = off
    double min_compression_ratio = 1.05;
    uint32_t min_tokens = 1;
    uint32_t min_dim = 1;
    bool rank_adaptive = false;
    std::vector<Codec> stack;        // mixed/stack candidate/stage order

    // Additive KVMP v2 fields. Defaults are deliberately v1-inert so existing
    // canonical text and digests are unchanged when these are unset/default.
    uint16_t mixedprec_wire_version = 1;   // 1 = legacy v1, 2 = extended
    bool mixedprec_compact_metadata = false;
    bool mixedprec_allow_w10 = false;
    bool mixedprec_allow_w12 = false;
    bool mixedprec_allow_w16 = false;
    uint8_t mixedprec_allocator = 0;       // 0 = legacy greedy, 1 = refine
};

// Mirrors cyber_llama::horizon::KvCodecPolicyConfig fields for the eight legacy
// policies. For other codecs `supported == false` and `codec` is empty.
// Integration seam: copy these fields into a real KvCodecPolicyConfig (see
// `legacy_descriptor_matches_policy_config_shape` documentation in the R257
// report).
struct LegacyKvPolicyDescriptor {
    bool supported = false;
    std::string codec; // "ckv2-lossless", "mps-lowrank", ...

    // Shared KvCodecPolicyConfig fields.
    double min_compression_ratio = 1.05;
    double max_relative_error = 0.05;
    bool fallback_to_ckv2 = false;
    bool rank_adaptive = false;
    uint32_t min_tokens = 1;
    uint32_t min_dim = 1;
    std::vector<float> salience;

    // mps::MpsKvConfig + rank policy.
    uint32_t mps_max_rank = 8;
    double mps_max_rel_error = 0.05;
    uint32_t mps_power_iters = 24;
    uint64_t mps_seed = 0x9E3779B97F4A7C15ULL;
    bool mps_lossless_fallback = false;
    uint32_t rank_policy_min_rank = 1;
    uint32_t rank_policy_max_rank = 32;
    double rank_policy_max_rel_error = 0.05;
    double rank_policy_max_rank_ratio = 0.5;

    // kvec::KvEcConfig.
    uint32_t kvec_block_size = 32;
    uint8_t kvec_bits = 8;
    bool kvec_streaming = false;

    // kvquant::KvQuantConfig.
    uint32_t kvquant_block_size = 32;
    uint8_t kvquant_bits = 8;
    bool kvquant_rotate = true;

    // astr::AstrConfig.
    uint32_t astr_max_rank = 16;
    uint32_t astr_min_rank = 0;
    double astr_max_rel_error = 0.05;
    bool astr_enforce_error_budget = true;
    bool astr_lossless_fallback = true;
    std::vector<uint32_t> astr_block_sizes{8u, 16u, 32u, 64u};
    std::vector<uint8_t> astr_bit_ladder{0u, 2u, 4u, 6u, 8u};

    // shardkv::ShardKvConfig.
    uint32_t shard_max_rank = 8;
    uint32_t shard_group_size = 32;
    double shard_rank_energy_tail = 0.01;
    double shard_target_residual_bits = 4.0;
    uint8_t shard_min_group_bits = 0;
    uint8_t shard_max_group_bits = 10;
    bool shard_use_qjl = false;
    uint32_t shard_qjl_projections = 0;
    bool shard_allow_lossless_fallback = true;
    double shard_max_rel_error = 0.05;

    // kvrotent::KvRotConfig (R235/R284 KVRE policy arm).
    kvrotent::KvRotConfig kvrot{};

    // kvmp::KvMpConfig (R255/R284 KVMP policy arm).
    kvmp::KvMpConfig kvmp{};
};

// Canonical deterministic text + SHA-256 receipt.
std::string canonical_config_text(const ResolvedKvConfig & config);
std::string sha256_hex(const void * data, size_t len);
std::string sha256_hex(const std::string & bytes);
std::string config_sha256(const ResolvedKvConfig & config);

struct KvOptionsResult {
    StatusCode status = StatusCode::Ok;
    std::string reason = "OK";
    ResolvedKvConfig config;
    std::vector<std::string> applied_sources; // profile, env, request
    std::string canonical;                    // empty on reject
    std::string sha256;                       // empty on reject

    bool ok() const noexcept { return status == StatusCode::Ok; }
};

// Validation + resolution with explicit precedence
// default < profile < env < request. Any pointer may be null.
KvOptionsResult resolve_kv_options(
        const RawKvOptions * profile,
        const RawKvOptions * env,
        const RawKvOptions * request);

// Convenience pipeline: parse structured profile, env and typed request
// options, then resolve. A parse failure is returned as a typed reject with
// canonical/sha empty.
KvOptionsResult parse_and_resolve(
        const std::string & structured_profile,
        const std::vector<std::pair<std::string, std::string>> & env,
        const std::vector<std::string> & request_options);

KvOptionsResult parse_and_resolve_envp(
        const std::string & structured_profile,
        const char * const * envp,
        const std::vector<std::string> & request_options);

// Recomputes canonical text + SHA-256 and compares with the result receipt.
// A non-ok result returns false with its own reason. Any canonical or digest
// mismatch returns false with "RED:tamper".
bool verify_kv_options_receipt(
        const KvOptionsResult & result,
        std::string * reason = nullptr);

// Validates a pre-built resolved config without raw-presence information.
StatusCode validate_resolved_kv_config(
        const ResolvedKvConfig & config,
        std::string * detail = nullptr);

// Returns the legacy-compatible descriptor for the eight production-path
// policies; sets supported=false for prototype/composite codecs.
LegacyKvPolicyDescriptor to_legacy_policy_descriptor(
        const ResolvedKvConfig & config);

// Matched controls for A/B comparisons: default (CKV2 lossless baseline) and
// no-compression (codec=none) with identical pinned/salience/token defaults.
ResolvedKvConfig default_kv_config();
ResolvedKvConfig no_compression_kv_config();

struct MatchedKvControls {
    ResolvedKvConfig default_arm;
    ResolvedKvConfig no_compression_arm;
};
MatchedKvControls make_matched_kv_controls();

} // namespace serverkv
} // namespace cyber_llama
