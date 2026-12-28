// SPDX-License-Identifier: MIT
// Provenance-Declaration: cyber-llama fork addition (commit 128a487c7, module long_horizon_kv; rights MIT-llama-fork; base LICENSE MIT, NOTICE.cyber.md).
// Origin: original-invention.
// Clean-room: authored for cyber-llama from published algorithms, standard mathematics, public specifications and concept-level design notes; no third-party or sibling-repository code copied (NOTICE.cyber.md section 2).
// Provenance note: author declaration observed on disk; not an independent legal attestation.
#pragma once

#include "llama.h"

#include "cyber_llama/kv_engine.hpp"
#include "cyber_llama/kv_error_compensation.hpp"
#include "cyber_llama/kv_quant_ladder.hpp"
#include "cyber_llama/kv_compression_stack.hpp"
#include "cyber_llama/kv_rot_entropy_codec.hpp"
#include "cyber_llama/kv_mixed_precision_codec.hpp"
#include "cyber_llama/mps_kv.hpp"
#include "cyber_llama/shard_kv.hpp"
#include "cyber_llama/spectral_tensor_kv.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace cyber_llama {
namespace horizon {

// -----------------------------------------------------------------------------
// 1. Shadow Speculative State (Append-Only Fork + AIMD Tracking)
// -----------------------------------------------------------------------------
//
// Coordinates a clean committed shadow sequence (`shadow_seq`) with a scratch
// working sequence (`work_seq`) forked zero-copy from `[0, committed_pos)`.
// On partial speculative mismatch, the caller can re-fork `work_seq` from
// `shadow_seq` without truncating KV entries or reprefilling the shared prefix.
struct ShadowSpeculativeState {
    llama_seq_id shadow_seq                = -1;
    llama_seq_id work_seq                  = -1;
    llama_pos    committed_pos             = 0;
    int32_t      adaptive_k                = 1;
    int32_t      max_draft_k               = 6;
    uint64_t     total_drafted             = 0;
    uint64_t     total_accepted            = 0;
    uint64_t     total_emitted             = 0;
    uint64_t     rollbacks                 = 0;
    uint64_t     prefix_reprefills_avoided = 0;
    bool         initialized               = false;
    // Optional content-addressed committed-prefix registration. When a prefix
    // is registered and its token length equals committed_pos, fork_work_from_shadow
    // reuses it through KvPrefixTree instead of the direct fork helper. Without
    // registration behavior is unchanged.
    std::string  committed_prefix_hash;
    uint32_t     committed_prefix_len      = 0;

    // Validates distinct non-negative sequence IDs, non-negative prefix_len,
    // and 1 <= max_draft_k <= 16. Resets all counters on success.
    // Returns 0 on success, negative on invalid arguments.
    int32_t init(
            llama_seq_id shadow_seq_id,
            llama_seq_id work_seq_id,
            llama_pos    prefix_len,
            int32_t      max_draft_k_val = 6);

    // Zero-copy fork of [0, committed_pos) from shadow_seq to work_seq via
    // cyber_llama_fork_shared_prefix() (or KvPrefixTree::fork_or_restore when
    // a matching committed prefix was registered). Append-only: never removes
    // KV entries. Returns 0 on success, negative on invalid state/arguments or
    // fork error.
    int32_t fork_work_from_shadow(struct llama_context * ctx);

    // Registers the committed prefix tokens in the content-addressed prefix
    // tree under shadow_seq. Requires successful init(), tokens != null,
    // n_tokens > 0. Returns 0 on success, negative on invalid arguments.
    int32_t register_committed_prefix(const llama_token * tokens, int32_t n_tokens);

    // Looks up a content-addressed prefix hash and updates hit/miss counters.
    // Returns nullptr when absent or not backed by hot/cold state.
    const kv::PrefixNode * lookup_prefix(const std::string & prefix_hash);

    // Computes hash_tokens(tokens, n_tokens) and performs lookup_prefix().
    const kv::PrefixNode * lookup_committed_prefix(const llama_token * tokens, int32_t n_tokens);

    // Telemetry-friendly snapshot of the integrated prefix tree counters.
    kv::PrefixTreeStats prefix_stats() const;

    // Executes one AIMD-adaptive speculative step on work_seq via
    // cyber_llama_adaptive_speculative_step(), advances committed_pos, and
    // updates drafted/accepted/emitted/rollback/prefix_reprefills_avoided.
    // Returns 0 on success, negative on invalid state/arguments or decode error.
    int32_t step(
            struct llama_context * ctx,
            const llama_token    * history,
            int32_t                n_history,
            llama_token          * out_tokens,
            int32_t              * out_n_emitted);

    // Pure-logic accounting + AIMD update matching beyond_ar:
    //   - acceptance >= 50% (accepted * 2 >= drafted) -> k = min(max_draft_k, k + 1)
    //   - acceptance <  50%                           -> k = max(1, k / 2)
    // When drafted > 0 and accepted < drafted, increments rollbacks and
    // prefix_reprefills_avoided. Safe to call in unit tests without a GPU ctx.
    void record_step_outcome(int32_t drafted, int32_t accepted, int32_t emitted);

private:
    void record_step_outcome_impl(
            int32_t drafted,
            int32_t accepted,
            int32_t emitted,
            bool    apply_aimd);

    kv::KvPrefixTree prefix_tree_;
};

// -----------------------------------------------------------------------------
// 2. Multi-Turn KV Ring (Zone-A + Pinned Anchors + CKV2 Cold Spilling)
// -----------------------------------------------------------------------------

// Codec selection for the long-horizon / CKV2 KV policy seam.
//
// Ckv2Lossless is the default and preserves the pre-existing CKV2 wire/behavior
// byte-for-byte. MpsLowRank opts a ring (or a direct block call) into the
// classical low-rank MPS block codec with an explicit envelope carrying the
// raw payload SHA-256, wire SHA-256, rank, and relative Frobenius error bound.
// Both codecs remain append-only: callers restore by codec recorded per turn.
enum class KvCodecPolicy : uint8_t {
    Ckv2Lossless = 0, // default CKV2 modes 0..3, bit-exact
    MpsLowRank   = 1, // opt-in MPS/TT-SVD envelope + lossless raw fallback
    KvErrorCompensated = 2, // KVEC error-feedback float block codec
    KvQuantLadder      = 3, // KVQL rotated / quantized float block codec
    AstrSpectralTensor = 4, // ASTR-KV adaptive spectral-tensor residual codec
    ShardKv            = 5, // SHARD-KV spectral-Hadamard adaptive residual codec
    ComposedStack      = 6, // R221 KVST composed multi-stage block stack
    KvRotEntropy       = 7, // R235 KVRE rotate + scalar quant + entropy codec
    KvMixedPrecision   = 8, // R255 KVMP mixed-precision tile ladder codec
    AdaptiveAuto       = 9, // R345 bounded per-block encode-decode-measure search
};

// -----------------------------------------------------------------------------
// R345 adaptive auto codec policy: bounded candidate set
// -----------------------------------------------------------------------------
//
// Each bit enables one candidate configuration in the deterministic per-block
// search. The search actually encodes, decodes and measures every evaluated
// candidate; it never trusts a codec's self-reported error. The canonical
// evaluation order is ascending bit index (KVMP8 first, raw last), so a
// `adaptive_max_candidates` cap always truncates the tail of that order.
constexpr uint32_t kAdaptiveCandidateKvmp8 = 1u << 0; // KVMP, ladder <= 8-bit
constexpr uint32_t kAdaptiveCandidateKvmp4 = 1u << 1; // KVMP, ladder <= 4-bit
constexpr uint32_t kAdaptiveCandidateKvre8 = 1u << 2; // KVRE adaptive, max 8-bit
constexpr uint32_t kAdaptiveCandidateKvre4 = 1u << 3; // KVRE adaptive, max 4-bit
constexpr uint32_t kAdaptiveCandidateKvql8 = 1u << 4; // KVQL 8-bit
constexpr uint32_t kAdaptiveCandidateKvql4 = 1u << 5; // KVQL 4-bit
constexpr uint32_t kAdaptiveCandidateAstr  = 1u << 6; // ASTR spectral-tensor
constexpr uint32_t kAdaptiveCandidateShard = 1u << 7; // SHARD spectral-Hadamard
constexpr uint32_t kAdaptiveCandidateCkv2   = 1u << 8; // CKV2 lossless
constexpr uint32_t kAdaptiveCandidateRaw    = 1u << 9; // KVMP exact raw lane
constexpr uint32_t kAdaptiveCandidateDefault =
        kAdaptiveCandidateKvmp8 | kAdaptiveCandidateKvmp4 |
        kAdaptiveCandidateKvre8 | kAdaptiveCandidateKvre4 |
        kAdaptiveCandidateKvql8 | kAdaptiveCandidateKvql4 |
        kAdaptiveCandidateCkv2;
constexpr uint32_t kAdaptiveCandidateAll = 0x3FFu;
constexpr uint32_t kAdaptiveMaxCandidates = 16u;

// Typed fail-closed status; the reason strings are stable "NODATA:<reason>"
// tokens for server/self-check telemetry.
enum class KvCodecStatus : int32_t {
    Ok                  = 0,
    InvalidArgument     = -1,
    UnsupportedConfig   = -2,
    InsufficientSamples = -3,
    NonFiniteInput      = -4,
    ErrorBoundNotMet    = -5,
    RatioNotImproved    = -6,
    MissingTurn         = -7,
    MissingPayload      = -8,
    MalformedWire       = -9,
    TamperDetected      = -10,
    EncodeFailed        = -11,
    RankPolicyNoData   = -12, // exact reason in KvCodecBlockStats::rank_policy_status
    ResidualBoundViolated = -13,
    MetadataMismatch      = -14,
};

const char * kv_codec_status_reason(KvCodecStatus status);
const char * kv_codec_policy_name(KvCodecPolicy policy);

struct KvCodecPolicyConfig {
    KvCodecPolicy     codec                  = KvCodecPolicy::Ckv2Lossless;
    mps::MpsKvConfig  mps{};
    // Lossy MPS selections must achieve at least this raw/wire ratio unless a
    // lossless fallback is explicitly selected. Plan 46/44 minimum is 1.05x.
    double            min_compression_ratio  = 1.05;
    // If true, MPS bound/ratio failures fall back to CKV2 (recorded as a typed
    // fallback status); if false they fail closed and leave the turn hot.
    bool              fallback_to_ckv2       = false;
    uint32_t          min_tokens             = 1;
    uint32_t          min_dim                = 1;
    // Plan 47 L6 opt-in: choose the MPS rank cap / error budget per block from
    // the rank policy (geometry effective dimension when > 0, else the token
    // budget). Default false preserves the fixed cfg.mps behavior exactly.
    bool                          rank_adaptive = false;
    mps::MpsRankPolicyConfig      rank_policy{};
    // Classical error-feedback (KVEC) and quant-ladder (KVQL) selections.
    // Both are float32 row-major token x dim codecs; max_relative_error is the
    // pre-registered Frobenius error budget for lossy payloads.
    kvec::KvEcConfig              kvec{};
    kvquant::KvQuantConfig        kvquant{};
    double                        max_relative_error = 0.05;
    // KVEC: false = one-shot kv_ec_encode, true = KvEcStreamEncoder chunks.
    bool                          kvec_streaming = false;
    // ASTR-KV (spectral-tensor residual; bit ladder/rank/block search) and
    // SHARD-KV (bounded-rank base + group bits/block + optional QJL sketch)
    // configuration. Both consume float32 row-major token x dim blocks and
    // carry self-describing headers; their error budgets are additionally
    // clamped by max_relative_error above, which the seam certifies unweighted.
    astr::AstrConfig              astr{};
    shardkv::ShardKvConfig        shardkv{};
    // R221 composed stack (KVST envelope: front/mid/entropy search with
    // deterministic encode->decode measurement and raw lossless fallback).
    // Its max_rel_error is additionally clamped by max_relative_error above;
    // search byte/candidate budgets and lossless fallback come from this
    // StackConfig. fallback_to_ckv2 remains the explicit outer fallback.
    kvstack::StackConfig          stack{};
    // R235 KVRE rotational-entropy codec (fixed/adaptive bits, block/rotate/
    // entropy/outlier/raw-fallback and encode/decode limits). Its adaptive
    // target_rel_error is clamped by max_relative_error above; fixed mode is
    // certified against max_relative_error at the seam.
    kvrotent::KvRotConfig         kvrot{};
    // R255 KVMP mixed-precision tile codec (per-tile ladder bits, tile block,
    // rotate, Rice entropy, global + per-tile relative/max-abs bounds, raw
    // tile/lane fallback and element/wire limits). Its max_rel_error is
    // clamped by max_relative_error above and the seam geometry rows=tokens,
    // width=dim is carried into the codec row geometry.
    kvmp::KvMpConfig              kvmp{};
    // Optional per-token salience weights shared by ASTR/SHARD. Empty disables
    // weighting; when non-empty it must contain exactly `tokens` finite > 0
    // values (validated at configure time and shape-checked per block).
    std::vector<float>            salience{};
    // ---- R345 adaptive auto policy (KvCodecPolicy::AdaptiveAuto) ----
    // Enabled candidate configurations (see kAdaptiveCandidate* above).
    uint32_t                      adaptive_candidates = kAdaptiveCandidateDefault;
    // Hard cap on candidates evaluated per block (1..kAdaptiveMaxCandidates).
    uint32_t                      adaptive_max_candidates = 8u;
    // Hard raw/wire ratio floor for lossy selections. The effective floor is
    // max(min_compression_ratio, adaptive_min_ratio); lossless selections are
    // exempt, matching every prior arm.
    double                        adaptive_min_ratio = 1.0;
    // Optional soft ratio cap (0 = disabled). Once a candidate reaches it,
    // further byte savings no longer improve the ratio ranking key, so the
    // remaining preference goes to lower error. Must be >= the effective floor.
    double                        adaptive_max_ratio = 0.0;
    // true: among budget-feasible lossy candidates rank by lowest measured
    // error, then highest ratio. false: rank by highest ratio, then error.
    bool                          adaptive_prefer_quality = true;
    // Lossless fallbacks when no candidate is budget-feasible: CKV2 wins when
    // fallback_to_ckv2 is set, else the KVMP exact raw lane when this is set.
    bool                          adaptive_fallback_raw = false;
    // Optional per-block work budget: reject a block whose raw bytes exceed
    // this (0 = disabled), and stop the search once the cumulative wire bytes
    // of evaluated candidates exceed it (0 = disabled; at least one candidate
    // is always evaluated).
    uint64_t                      adaptive_max_block_bytes = 0;
    uint64_t                      adaptive_max_search_bytes = 0;
};

// Validates codec/config bounds. Returns Ok or UnsupportedConfig.
KvCodecStatus validate_kv_codec_policy(const KvCodecPolicyConfig & cfg);

struct KvCodecBlockStats {
    KvCodecPolicy requested_codec = KvCodecPolicy::Ckv2Lossless;
    KvCodecPolicy codec           = KvCodecPolicy::Ckv2Lossless;
    KvCodecStatus status          = KvCodecStatus::Ok;
    bool          fallback_used   = false;
    KvCodecStatus fallback_status = KvCodecStatus::Ok;
    uint32_t      tokens          = 0;
    uint32_t      dim             = 0;
    uint32_t      rank_used       = 0;
    double        rel_frobenius_error = 0.0;
    double        max_rel_error       = 0.0;
    double        compression_ratio   = 1.0;
    size_t        raw_bytes           = 0;
    size_t        wire_bytes          = 0;
    bool          lossless            = true;
    // Plan 47 L6 rank-adaptive bookkeeping; rank_policy_status is Ok and
    // rank_adaptive false on the default fixed-rank path.
    bool                       rank_adaptive      = false;
    uint32_t                   rank_cap           = 0;
    mps::MpsRankPolicyStatus   rank_policy_status = mps::MpsRankPolicyStatus::Ok;
    uint32_t                   blocks             = 0;
    uint8_t                    bits_used          = 0;
    bool                       rotated            = false;
    bool                       residual_bound_satisfied = true;
    double                     max_abs_error        = 0.0;
    double                     max_abs_residual     = 0.0;
    double                     cumulative_error     = 0.0;
    double                     cumulative_error_bound = 0.0;
    // ASTR/SHARD metadata: transform/group block size, QJL projections
    // actually present in the wire, and codec-internal lossless fallback.
    uint32_t                   block_size_used      = 0;
    uint32_t                   qjl_projections       = 0;
    bool                       codec_fallback_used   = false;
    uint8_t                    codec_fallback_reason = 0;
    // R221 KVST composed stack metadata (top/front/mid/back stages, search
    // plan digest, flags) plus deterministic search candidate counters.
    uint8_t                    stack_top_codec       = 0;
    uint8_t                    stack_front_stage     = 0;
    uint8_t                    stack_mid_stage       = 0;
    uint8_t                    stack_back_stage      = 0;
    uint32_t                   stack_residual_tag    = 0;
    uint64_t                   stack_plan_digest     = 0;
    uint32_t                   stack_candidates_evaluated = 0;
    uint32_t                   stack_candidates_feasible  = 0;
    bool                       stack_wire_entropy_wrapped = false;
    bool                       stack_head_shared          = false;
    bool                       stack_outlier_split        = false;
    bool                       stack_entropy_stage_used   = false;
    // KVRE (rotation/entropy/outlier) and KVMP (mixed-precision tile) metadata
    // carried per block/turn so cold restores can prove wire identity.
    uint8_t                    bits_used_min        = 0;
    bool                       entropy_used         = false;
    bool                       outlier_used         = false;
    uint32_t                   outlier_blocks       = 0;
    uint32_t                   entropy_rows         = 0;
    uint32_t                   rle_rows             = 0;
    uint32_t                   huffman_rows         = 0;
    uint32_t                   raw_rows             = 0;
    uint32_t                   rice_tiles           = 0;
    uint32_t                   raw_tiles            = 0;
    uint64_t                   meta_bytes           = 0;
    uint64_t                   payload_bytes        = 0;
    uint32_t                   width_counts[kvmp::kKvMpWidthLevels] = {0, 0, 0, 0, 0, 0, 0};
    // R345 adaptive auto bookkeeping: the chosen candidate's identity, the
    // deterministic plan digest over every evaluated (candidate, status, bytes,
    // error) record, and the bounded-search counters. `codec`/`bits_used`/
    // `wire_bytes`/`rel_frobenius_error` already describe the chosen wire.
    bool                       auto_selected             = false;
    KvCodecPolicy              auto_selected_codec       = KvCodecPolicy::Ckv2Lossless;
    uint8_t                    auto_candidate_index      = 0;
    uint32_t                   auto_candidates_evaluated = 0;
    uint32_t                   auto_candidates_feasible  = 0;
    uint64_t                   auto_plan_digest          = 0;
    size_t                     auto_runner_up_bytes      = 0;
    double                     auto_runner_up_rel_error  = 0.0;
};

// Internal production/self-check seam (no frozen ABI symbol added):
// compresses a tokens x dim row-major little-endian float32 KV block according
// to policy. Ckv2Lossless emits the exact CKV2 wire. MpsLowRank emits a
// SHA-256-enveloped MPS wire after checking the explicit relative error bound
// and minimum compression ratio. On failure out_wire is cleared and stats.status
// carries the typed reason; when fallback_to_ckv2 applies, status is Ok with
// fallback_used=true, codec=Ckv2Lossless and fallback_status set.
KvCodecStatus compress_kv_block_policy(
        const KvCodecPolicyConfig & cfg,
        const uint8_t              * raw,
        size_t                       raw_len,
        uint32_t                     tokens,
        std::vector<uint8_t>       & out_wire,
        KvCodecBlockStats          * out_stats = nullptr);

// Fail-closed restore for either CKV2 (magic "CKV2") or the MPS envelope
// (magic "CMPS"). Verifies wire SHA-256 / CKV2 digests, envelope bounds and
// (for lossless payloads) raw SHA-256; clears out_raw on every failure.
KvCodecStatus restore_kv_block_policy(
        const uint8_t        * wire,
        size_t                 wire_len,
        std::vector<uint8_t> & out_raw,
        KvCodecBlockStats    * out_stats = nullptr);

struct TurnEntry {
    uint32_t             turn_id            = 0;
    uint32_t             token_start        = 0;
    uint32_t             token_len          = 0;
    bool                 pinned             = false;
    bool                 is_cold            = false;
    bool                 salience_protected = false;
    std::vector<uint8_t> cold_ckv2;
    std::string          raw_sha256;
    KvCodecPolicy        cold_codec         = KvCodecPolicy::Ckv2Lossless;
    bool                 cold_lossless      = true;
    uint32_t             cold_rank          = 0;
    uint32_t             cold_tokens        = 0;
    uint32_t             cold_dim           = 0;
    size_t               cold_raw_bytes     = 0;
    double               cold_rel_frobenius_error = 0.0;
    KvCodecStatus        cold_fallback_status = KvCodecStatus::Ok;
    uint32_t             cold_blocks          = 0;
    uint8_t              cold_bits            = 0;
    bool                 cold_rotated         = false;
    bool                 cold_residual_bound_satisfied = true;
    double               cold_error_budget    = 0.0;
    double               cold_max_abs_error   = 0.0;
    double               cold_max_abs_residual = 0.0;
    double               cold_cumulative_error = 0.0;
    double               cold_cumulative_error_bound = 0.0;
    uint32_t             cold_block_size       = 0;
    uint32_t             cold_qjl_projections  = 0;
    bool                 cold_codec_fallback_used = false;
    // R221 KVST composed stack metadata carried per turn for fail-closed
    // header/plan/SHA identity checks at restore.
    uint8_t              cold_stack_top_codec    = 0;
    uint8_t              cold_stack_front_stage  = 0;
    uint8_t              cold_stack_mid_stage    = 0;
    uint8_t              cold_stack_back_stage   = 0;
    uint32_t             cold_stack_residual_tag = 0;
    uint64_t             cold_stack_plan_digest  = 0;
    bool                 cold_stack_wire_entropy = false;
    bool                 cold_stack_head_shared  = false;
    bool                 cold_stack_outlier_split = false;
    bool                 cold_stack_entropy_stage_used = false;
    // Per-turn KVRE/KVMP metadata for fail-closed restore identity checks.
    uint8_t              cold_bits_min        = 0;
    bool                 cold_entropy_used     = false;
    bool                 cold_outlier_used     = false;
    uint32_t             cold_outlier_blocks   = 0;
    uint32_t             cold_entropy_rows     = 0;
    uint32_t             cold_rle_rows         = 0;
    uint32_t             cold_huffman_rows     = 0;
    uint32_t             cold_raw_rows         = 0;
    uint32_t             cold_rice_tiles       = 0;
    uint32_t             cold_raw_tiles        = 0;
    uint64_t             cold_meta_bytes       = 0;
    uint64_t             cold_payload_bytes    = 0;
    uint32_t             cold_width_counts[kvmp::kKvMpWidthLevels] = {0, 0, 0, 0, 0, 0, 0};
    // R345 adaptive auto identity carried per turn: the chosen candidate is
    // `cold_codec`; these fields prove the choice came from the bounded search
    // and must agree with the restored wire metadata.
    bool                 cold_auto_selected        = false;
    KvCodecPolicy        cold_auto_selected_codec  = KvCodecPolicy::Ckv2Lossless;
    uint8_t              cold_auto_candidate_index = 0;
    uint32_t             cold_auto_candidates      = 0;
    uint32_t             cold_auto_feasible        = 0;
    uint64_t             cold_auto_plan_digest     = 0;
};

struct MultiTurnKvStats {
    uint32_t zone_a_tokens     = 0;
    uint32_t hot_tokens        = 0;
    size_t   cold_turns        = 0;
    size_t   pinned_turns      = 0;
    size_t   cold_bytes        = 0;
    size_t   total_turns_seen  = 0;
    bool     zone_a_intact     = false;
    bool     all_pinned_intact = false;
    bool     salience_enabled        = false;
    double   salience_retention_ratio = 0.0;
    size_t   salient_protected_turns = 0;
    KvCodecPolicy codec_policy       = KvCodecPolicy::Ckv2Lossless;
    KvCodecStatus last_codec_status  = KvCodecStatus::Ok;
    size_t   mps_turns               = 0;
    size_t   mps_lossless_turns      = 0;
    size_t   kvec_turns              = 0;
    size_t   kvec_lossless_turns     = 0;
    size_t   kvquant_turns           = 0;
    size_t   kvquant_lossless_turns  = 0;
    size_t   astr_turns              = 0;
    size_t   astr_lossless_turns     = 0;
    size_t   shard_turns             = 0;
    size_t   shard_lossless_turns    = 0;
    size_t   composed_turns          = 0;
    size_t   composed_lossless_turns = 0;
    size_t   composed_fallback_turns = 0;
    size_t   kvrot_turns             = 0;
    size_t   kvrot_lossless_turns    = 0;
    size_t   kvrot_fallback_turns    = 0;
    size_t   kvmp_turns              = 0;
    size_t   kvmp_lossless_turns     = 0;
    size_t   kvmp_fallback_turns     = 0;
    size_t   cold_raw_bytes          = 0;
    double   cold_ratio              = 0.0;
    double   max_rel_frobenius_error = 0.0;
    double   max_abs_error           = 0.0;
    double   max_abs_residual        = 0.0;
    uint32_t max_rank_used           = 0;
    // R345 adaptive auto aggregate counters (chosen codec still increments its
    // own *_turns counter above, so mixing is visible there).
    size_t   auto_turns               = 0;
    size_t   auto_lossless_turns      = 0;
    size_t   auto_fallback_turns      = 0;
    uint64_t auto_candidates_evaluated = 0;
    uint32_t auto_plan_changes       = 0;
};

class MultiTurnKvRing {
public:
    // Initializes the ring with an immovable Zone-A prefix [0, k_zone_a) and
    // a target hot token budget. Clears any previously recorded turns and
    // resets the salience policy to disabled (default behavior).
    int32_t init(uint32_t k_zone_a, uint32_t hot_token_budget);

    // Opt-in: wires KvSaliencePolicy into turn retention/spill priority.
    // Turns whose token span intersects the plan's retained set (attention
    // sinks [0, k_sink), pinned salience anchors [start, end), and recent
    // window [seq_len - k_recent, seq_len)) are protected from cold spilling
    // in addition to explicit pinned turns and Zone-A. Deterministic and
    // disabled by default. Rejects any anchor with start > end.
    int32_t configure_salience(
            uint32_t                          k_sink,
            uint32_t                          k_recent,
            const std::vector<kv::SalienceSpan> & anchors = {});

    // Disables salience protection; spill order returns to plain FIFO among
    // unpinned hot turns.
    void clear_salience();

    bool salience_enabled() const noexcept { return salience_enabled_; }

    // Builds the current KvSaliencePolicy plan over the ring's token span
    // [0, next_token_start_). When salience is disabled returns an all-evictable
    // plan for the same span.
    kv::SaliencePlan build_salience_plan_for_ring() const;

    // Opt-in codec policy selection (default is Ckv2Lossless, so existing
    // rings keep exact CKV2 behavior). Requires init(); rejects invalid MPS
    // configs with NODATA:unsupported-config and leaves the prior policy intact.
    int32_t configure_codec_policy(const KvCodecPolicyConfig & cfg);

    // Restores the default CKV2 lossless policy without touching stored turns.
    void clear_codec_policy();

    const KvCodecPolicyConfig & codec_policy() const noexcept { return codec_policy_; }
    KvCodecStatus last_codec_status() const noexcept { return last_codec_status_; }
    const char * last_codec_reason() const noexcept {
        return kv_codec_status_reason(last_codec_status_);
    }

    // Appends a chronological turn after Zone-A and existing turns.
    // Rejects duplicate turn_id, zero token_len, uninitialized ring, or
    // uint32_t position overflow. Computes raw_sha256 when raw_kv_bytes is
    // non-empty and retains raw bytes in hot storage until spilled to cold.
    int32_t append_turn(
            uint32_t                     turn_id,
            uint32_t                     token_len,
            bool                         pinned,
            const std::vector<uint8_t> & raw_kv_bytes = {});

    // Typed wrapper used by server/self-check adapters: push maps append_turn()
    // failures to stable NODATA statuses and keeps legacy return codes intact.
    KvCodecStatus push_turn_kv(
            uint32_t                     turn_id,
            uint32_t                     token_len,
            bool                         pinned,
            const std::vector<uint8_t> & raw_kv_bytes = {});

    // Compresses oldest unpinned, salience-unprotected hot turns via the
    // active codec policy (default CKV2) until total hot tokens
    // (zone_a_tokens + hot turn tokens) <= hot_token_budget. Zone-A, explicit
    // pinned turns and salience-protected turns are NEVER evicted. Frees hot
    // raw buffers for each spilled turn. Returns the list of turn_ids spilled
    // during this call.
    std::vector<uint32_t> spill_cold_if_needed();

    // Typed variant: same spilling semantics, returns Ok when the budget is met
    // (or no spill was needed) and a stable NODATA status when the selected
    // codec refused to spill (leaving affected turns hot and data intact).
    KvCodecStatus spill_cold_with_status(std::vector<uint32_t> & out_spilled);

    // Restores a turn's raw KV bytes. For cold turns, decompresses cold_ckv2
    // via the per-turn codec (CKV2 by default, or MPS envelope) and verifies
    // integrity (failing closed on any single-bit tamper in either wire bytes
    // or stored hash). For hot turns with retained raw bytes, verifies
    // raw_sha256 before copying out.
    // Returns 0 on success, negative on missing turn, missing payload, or tamper.
    int32_t restore_turn(uint32_t turn_id, std::vector<uint8_t> & out_raw_kv);

    // Typed wrapper for restore_turn with a stable NODATA reason.
    KvCodecStatus restore_turn_status(
            uint32_t               turn_id,
            std::vector<uint8_t> & out_raw_kv);

    // Computes live ring statistics and independently checks Zone-A boundary
    // integrity and pinned-turn residency.
    MultiTurnKvStats stats() const;

    // Non-mutating turn lookup by turn_id. Returns nullptr if not present.
    const TurnEntry * find_turn(uint32_t turn_id) const;

    // Mutable turn lookup by turn_id (primarily for tamper/fault injection).
    TurnEntry * find_turn_mut(uint32_t turn_id);

    const std::vector<TurnEntry> & turns() const noexcept { return turns_; }

private:
    uint32_t                                        k_zone_a_         = 0;
    uint32_t                                        hot_token_budget_ = 0;
    uint32_t                                        next_token_start_ = 0;
    bool                                            initialized_      = false;
    bool                                            salience_enabled_ = false;
    uint32_t                                        salience_k_sink_  = 0;
    uint32_t                                        salience_k_recent_ = 0;
    std::vector<kv::SalienceSpan>                   salience_anchors_;
    std::vector<TurnEntry>                          turns_;
    std::unordered_map<uint32_t, size_t>            turn_index_;
    std::unordered_map<uint32_t, std::vector<uint8_t>> hot_raw_kv_;
    KvCodecPolicyConfig                             codec_policy_{};
    KvCodecStatus                                   last_codec_status_ = KvCodecStatus::Ok;
};

// -----------------------------------------------------------------------------
// 3. Contrastive Dual Slot (Zero-Copy Shared Prefix + P=2 Parallel Decode)
// -----------------------------------------------------------------------------

struct DualSlotStats {
    llama_seq_id seq_grounded      = -1;
    llama_seq_id seq_basin         = -1;
    llama_pos    shared_prefix_len = 0;
    uint64_t     forks_completed   = 0;
    uint64_t     pair_steps        = 0;
    bool         initialized       = false;
};

class ContrastiveDualSlot {
public:
    // Rejects negative sequence IDs, seq_grounded == seq_basin, and negative
    // shared_prefix_len. Resets counters on success.
    int32_t init(
            llama_seq_id seq_grounded,
            llama_seq_id seq_basin,
            llama_pos    shared_prefix_len);

    // Zero-copy fork of [0, shared_prefix_len) from seq_grounded to seq_basin
    // via cyber_llama_fork_shared_prefix(). Append-only: never removes entries.
    int32_t fork_basin_from_grounded(struct llama_context * ctx);

    // Advances both slots in ONE parallel graph dispatch (P=2) via
    // cyber_llama_batched_parallel_decode().
    int32_t step_pair(
            struct llama_context * ctx,
            llama_token            tok_grounded,
            llama_pos              pos_grounded,
            llama_token            tok_basin,
            llama_pos              pos_basin);

    // Delegates contrastive mobilization decoding over the pair's logits to
    // cyber_llama_sample_contrastive_mobilize().
    int32_t sample_contrastive(
            float             * logits_main,
            const float       * logits_basin,
            int32_t             n_vocab,
            const llama_token * banned_tokens,
            int32_t             n_banned,
            double              contrast_lambda,
            double              plausibility_alpha,
            double              kl_budget_nats,
            double            * out_kl_divergence,
            double            * out_entropy_after,
            int32_t           * out_masked_count) const;

    DualSlotStats stats() const noexcept;

private:
    llama_seq_id seq_grounded_      = -1;
    llama_seq_id seq_basin_         = -1;
    llama_pos    shared_prefix_len_ = 0;
    uint64_t     forks_completed_   = 0;
    uint64_t     pair_steps_        = 0;
    bool         initialized_       = false;
};

// -----------------------------------------------------------------------------
// 4. Opt-in MPS/TT-SVD KV Block Bridge (explicit error bound, fail-closed)
// -----------------------------------------------------------------------------
//
// Independent of the bit-exact CKV2 path: CKV2 remains the lossless default.
// This bridge only operates on float token x dim KV blocks and is opt-in either
// by an explicit C++ call or via the CYBER_LLAMA_MPS_KV=1 environment gate.

// Returns true iff CYBER_LLAMA_MPS_KV is one of 1/true/on/yes (case-insensitive).
bool mps_kv_env_enabled();

// Lossy (or lossless-fallback) MPS compression of a tokens x dim row-major
// float block. Validates cfg, enforces the reported relative Frobenius error
// <= cfg.max_rel_error for lossy payloads, and clears out_wire on failure.
// Deterministic for a fixed input and cfg. Returns 0 on success, negative from
// mps::mps_kv_compress() or -3 if the error bound is violated.
int32_t compress_block_mps(
        const float           * block,
        uint32_t                tokens,
        uint32_t                dim,
        const mps::MpsKvConfig & cfg,
        std::vector<uint8_t>   & out_wire,
        mps::MpsKvStats        * out_stats = nullptr);

// Fail-closed MPS decompression with checksum/dimension/finiteness validation.
// Clears out_block on failure (including any single-bit tamper/truncation).
int32_t restore_block_mps(
        const uint8_t      * wire,
        size_t               wire_len,
        std::vector<float> & out_block,
        uint32_t           * out_tokens = nullptr,
        uint32_t           * out_dim = nullptr,
        mps::MpsKvStats    * out_stats = nullptr);

// Small stateful wrapper for config + env-gated opt-in invocation.
class MpsKvBridge {
public:
    explicit MpsKvBridge(mps::MpsKvConfig cfg = {});

    const mps::MpsKvConfig & config() const noexcept { return cfg_; }
    bool env_enabled() const noexcept { return mps_kv_env_enabled(); }

    int32_t compress(
            const float         * block,
            uint32_t              tokens,
            uint32_t              dim,
            std::vector<uint8_t> & out_wire,
            mps::MpsKvStats      * out_stats = nullptr) const;

    int32_t restore(
            const uint8_t      * wire,
            size_t               wire_len,
            std::vector<float> & out_block,
            uint32_t           * out_tokens = nullptr,
            uint32_t           * out_dim = nullptr,
            mps::MpsKvStats    * out_stats = nullptr) const;

    // Returns 1 and leaves out_wire empty when CYBER_LLAMA_MPS_KV is disabled;
    // otherwise returns 0 (success) or negative on validation/codec failure.
    int32_t compress_if_enabled(
            const float         * block,
            uint32_t              tokens,
            uint32_t              dim,
            std::vector<uint8_t> & out_wire,
            mps::MpsKvStats      * out_stats = nullptr) const;

private:
    mps::MpsKvConfig cfg_;
};

} // namespace horizon
} // namespace cyber_llama
