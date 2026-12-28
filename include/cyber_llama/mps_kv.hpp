// SPDX-License-Identifier: MIT
// Provenance-Declaration: cyber-llama fork addition (commit 128a487c7, module mps_kv; rights MIT-llama-fork; base LICENSE MIT, NOTICE.cyber.md).
// Origin: external-paper-method.
// Clean-room: authored for cyber-llama from published algorithms, standard mathematics, public specifications and concept-level design notes; no third-party or sibling-repository code copied (NOTICE.cyber.md section 2).
// Provenance note: author declaration observed on disk; not an independent legal attestation.
#pragma once

// Classical low-rank / tensor-train (MPS) compression for KV-cache blocks.
//
// This is a purely CLASSICAL numerical-linear-algebra codec: a rank-r
// truncated SVD (TT-SVD style) of the token x dim score matrix, computed with
// deterministic seeded deflationary power iteration on the smaller Gram matrix.
// There is no quantum algorithm, no quantum speedup claim, and no external
// dependency: only the C++17 standard library. The module operates on plain
// float matrices (tokens x dim), so it is independent of llama/ggml headers.
//
// Error contract:
//   - ||A - U V||_F / max(||A||_F, 1e-30) is measured on the exact float
//     reconstruction that decompression will produce, so the reported bound is
//     the bound actually enforced.
//   - If the requested rank cannot satisfy max_rel_error, the encoder returns a
//     negative error unless cfg.lossless_fallback is set, in which case it
//     stores a raw (bit-exact) payload. It never silently exceeds the bound.
//
// Wire format (little-endian, self-describing, fail-closed):
//   magic[4] = "MPSK"
//   u16 version = 1
//   u8  codec   = 0 (low-rank) | 1 (raw)
//   u8  reserved = 0
//   u32 tokens
//   u32 dim
//   u32 rank          (0 for raw, 1..min(max_rank, tokens, dim) for low-rank)
//   u32 payload_bytes (exact byte length of the float payload)
//   u64 checksum      (FNV-1a 64 over payload bytes)
//   payload:
//     low-rank: U (tokens x rank, row-major) then V (rank x dim, row-major)
//     raw:      A (tokens x dim, row-major)
//   All float payloads are IEEE-754 binary32 stored little-endian.

#include <cstddef>
#include <cstdint>
#include <vector>

namespace cyber_llama {
namespace mps {

struct MpsKvConfig {
    uint32_t max_rank          = 8;
    double   max_rel_error     = 0.05;
    uint32_t power_iters       = 24;
    uint64_t seed              = 0x9E3779B97F4A7C15ULL;
    bool     lossless_fallback = false;
};

struct MpsKvStats {
    uint32_t rank_used             = 0;
    double   rel_frobenius_error   = 0.0;
    double   compression_ratio     = 1.0; // raw_payload_bytes / wire_bytes
    uint32_t tokens                = 0;
    uint32_t dim                   = 0;
    bool     bound_ok              = false;
    bool     lossless              = false;
};

// Returns true iff max_rank in [1, 1024], max_rel_error is finite and in
// [0, 1], and power_iters is in [1, 1024].
bool mps_kv_config_valid(const MpsKvConfig & cfg);

// -----------------------------------------------------------------------------
// Rank-adaptive policy (Plan 47 L6)
// -----------------------------------------------------------------------------
//
// Chooses the MPS rank cap and error budget from a singular-value spectrum,
// a geometry effective dimension, or a token/dim budget. The policy is
// deliberately bounded: rank <= min(max_rank, max_rank_ratio * min(tokens,dim))
// when a token/dim budget is supplied. Insufficient or degenerate inputs fail
// closed with a typed NODATA:rank-policy-* reason; the default MpsKvConfig path
// is unchanged unless a caller explicitly asks for adaptive selection.

enum class MpsRankPolicyStatus : int32_t {
    Ok                 = 0,
    InvalidArgument    = -1,
    NoSpectrum         = -2, // null/empty spectrum
    Degenerate         = -3, // zero or non-finite energy
    InsufficientTokens = -4, // min(tokens, dim) below min_rank
    RankUnachievable   = -5, // error bound impossible under the rank cap
};

// Stable reason string: "OK" or "NODATA:rank-policy-<reason>".
const char * mps_rank_policy_reason(MpsRankPolicyStatus status);

struct MpsRankPolicyConfig {
    uint32_t min_rank        = 1;
    uint32_t max_rank        = 32;
    double   max_rel_error   = 0.05; // (0, 1]
    double   max_rank_ratio  = 0.5;  // (0, 1]
    // Optional block shape; when both are > 0 the ratio cap applies to
    // min(tokens, dim). Left 0 for shape-agnostic selection.
    uint32_t tokens          = 0;
    uint32_t dim             = 0;
    // Optional geometry effective dimension (> 0 selects the geometry path).
    double   effective_dim   = 0.0;
};

// True iff min_rank <= max_rank <= 1024, max_rel_error in (0,1],
// max_rank_ratio in (0,1], tokens/dim are both zero or both positive, and
// effective_dim is finite and >= 0.
bool mps_rank_policy_config_valid(const MpsRankPolicyConfig & cfg);

struct MpsRankDecision {
    MpsRankPolicyStatus status = MpsRankPolicyStatus::InvalidArgument;
    bool     adaptive              = false;
    bool     error_certified       = false;
    uint32_t rank                  = 0;
    uint32_t rank_cap              = 0;
    uint32_t spectrum_size         = 0;
    double   max_rel_error         = 0.0;
    double   predicted_rel_error   = 1.0;
    double   retained_energy_ratio = 0.0;
};

// Minimal rank achieving sqrt(1 - retained_energy) <= max_rel_error, capped by
// max_rank and max_rank_ratio * min(tokens,dim). Non-ascending spectra are
// sorted descending on a copy; identical inputs are deterministic.
MpsRankDecision mps_choose_rank_from_spectrum(
        const double             * singular_values,
        uint32_t                   count,
        const MpsRankPolicyConfig & cfg);

// Rank = ceil(effective_dim) clamped into [min_rank, cap]. The error budget is
// carried through but cannot be certified without a spectrum
// (error_certified = false).
MpsRankDecision mps_choose_rank_from_effective_dim(
        double                     effective_dim,
        const MpsRankPolicyConfig & cfg);

// Memory-budget selection: rank = clamp(ceil(max_rank_ratio*min(tokens,dim)),
// min_rank, max_rank). Fails with InsufficientTokens when the block is smaller
// than min_rank. The error budget is carried through uncertified.
MpsRankDecision mps_choose_rank_from_tokens(
        uint32_t                   tokens,
        uint32_t                   dim,
        const MpsRankPolicyConfig & cfg);

// Execution-class tag; classical CPU implementation only.
const char * mps_kv_execution_class();

// Compresses a tokens x dim float matrix (row-major) into `out`.
// Fails closed on invalid arguments, non-finite input, excessive size, or
// when the error bound cannot be met without lossless_fallback.
// Returns 0 on success; negative on failure:
//   -1 invalid argument/config
//   -2 non-finite input (NaN/Inf)
//   -3 error bound not met (and lossless_fallback is false)
//   -4 size/encoding failure
// `out` is cleared on failure. `stats` is optional.
int32_t mps_kv_compress(
        const float         * block,
        uint32_t              tokens,
        uint32_t              dim,
        const MpsKvConfig   & cfg,
        std::vector<uint8_t> & out,
        MpsKvStats          * stats);

// Decompresses a wire buffer produced by mps_kv_compress into `out`
// (tokens x dim row-major). `out_tokens`, `out_dim` and `stats` are optional.
// Fails closed on null/bad magic/version/codec, dimension mismatch, payload
// length mismatch, checksum mismatch, or non-finite decoded values.
// Returns 0 on success; negative (-5) on malformed/tampered wire or -1 on
// invalid arguments. `out` is cleared on failure.
int32_t mps_kv_decompress(
        const uint8_t      * wire,
        size_t               wire_len,
        std::vector<float> & out,
        uint32_t           * out_tokens,
        uint32_t           * out_dim,
        MpsKvStats         * stats);

} // namespace mps
} // namespace cyber_llama
