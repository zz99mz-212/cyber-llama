// SPDX-License-Identifier: MIT
// Provenance-Declaration: cyber-llama fork addition (commit 128a487c7, module kv_engine; rights MIT-llama-fork; base LICENSE MIT, NOTICE.cyber.md).
// Origin: standard-engineering.
// Clean-room: authored for cyber-llama from published algorithms, standard mathematics, public specifications and concept-level design notes; no third-party or sibling-repository code copied (NOTICE.cyber.md section 2).
// Provenance note: author declaration observed on disk; not an independent legal attestation.
#pragma once

#include "llama.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace cyber_llama {
namespace kv {

// -----------------------------------------------------------------------------
// 1. Self-contained FIPS 180-4 SHA-256
// -----------------------------------------------------------------------------

// Computes the raw 32-byte SHA-256 digest of [data, data + len).
// When len == 0, data may be nullptr (hashes the empty message per FIPS 180-4).
void sha256_bytes(const uint8_t * data, size_t len, uint8_t out[32]);

// Formats a 32-byte digest as 64 lowercase hexadecimal characters.
std::string sha256_hex_digest(const uint8_t digest[32]);

// Computes the SHA-256 digest of [data, data + len) and returns lowercase hex.
std::string sha256_hex(const uint8_t * data, size_t len);

// -----------------------------------------------------------------------------
// 2. CKV2 Adaptive Lossless Block Codec
// -----------------------------------------------------------------------------
//
// Wire layout (little-endian integers, total header = 104 bytes):
//   [  0..  4)  magic        = "CKV2"
//   [  4..  8)  version      = 2
//   [  8.. 12)  block_size   = 4096
//   [ 12.. 16)  num_blocks   = ceil(raw_size / block_size)
//   [ 16.. 24)  raw_size     = uncompressed byte length
//   [ 24.. 32)  payload_size = encoded payload byte length
//   [ 32.. 36)  codec_flags  = bitwise OR of (1u << mode) actually selected
//   [ 36.. 40)  reserved     = 0
//   [ 40.. 72)  raw_sha256   = SHA-256 of raw uncompressed bytes
//   [ 72..104)  wire_sha256  = SHA-256 of header[0..72) || payload[0..payload_size)
//   [104..   )  payload      = num_blocks consecutive block records:
//                                uint8_t  mode     (0..3)
//                                uint16_t raw_len  (1..4096)
//                                uint16_t enc_len  (encoded bytes following)
//                                uint8_t  data[enc_len]
//
// Block modes:
//   0 (kCkv2FlagRaw)            : raw stored bytes
//   1 (kCkv2FlagRleLz)          : deterministic zero-run + RLE + LZ77
//   2 (kCkv2FlagTranspose4Delta): 4-lane byte-plane transpose + mod-256 delta + RLE/LZ77
//   3 (kCkv2FlagHaarLifting)    : exact reversible mod-256 S-transform lifting + RLE/LZ77

constexpr uint8_t  kCkv2Magic[4]            = {'C', 'K', 'V', '2'};
constexpr uint32_t kCkv2Version             = 2u;
constexpr uint32_t kCkv2BlockSize           = 4096u;
constexpr size_t   kCkv2HeaderPrefixBytes   = 40u;
constexpr size_t   kCkv2RawShaOffset        = 40u;
constexpr size_t   kCkv2WireShaOffset       = 72u;
constexpr size_t   kCkv2HeaderBytes         = 104u;
constexpr size_t   kCkv2BlockHeaderBytes    = 5u;

constexpr uint32_t kCkv2FlagRaw             = 1u << 0;
constexpr uint32_t kCkv2FlagRleLz           = 1u << 1;
constexpr uint32_t kCkv2FlagTranspose4Delta = 1u << 2;
constexpr uint32_t kCkv2FlagHaarLifting     = 1u << 3;

// Compresses raw bytes [src, src + src_len) into a CKV2 wire buffer.
// Selects the strictly smallest output among modes 0..3 for each 4 KiB block.
// Returns 0 on success, negative on invalid arguments or error.
int32_t ckv2_compress_bytes(
        const uint8_t        * src,
        size_t                 src_len,
        std::vector<uint8_t> & out_wire,
        uint32_t             * out_codec_flags = nullptr,
        double               * out_ratio = nullptr);

// Validates magic, version, header fields, bounds, wire_sha256, block encodings,
// exact raw_size, and raw_sha256, failing closed on any single-bit tamper.
// Returns 0 on success, negative on invalid input or integrity failure.
int32_t ckv2_decompress_bytes(
        const uint8_t        * wire,
        size_t                 wire_len,
        std::vector<uint8_t> & out_raw,
        uint32_t             * out_codec_flags = nullptr);

// Captures seq_id via llama_state_seq_get_data() and compresses with CKV2.
//
// Size-probe contract:
//   - dst == nullptr && dst_cap == 0: returns 0 and writes out_* without copying.
//   - dst == nullptr && dst_cap > 0 : returns -1 (invalid arguments).
//   - dst != nullptr && dst_cap < total_bytes: returns -2 (fail-closed; never truncates).
//
// ratio = raw_size / compressed_size (0.0 if empty).
// Returns 0 on success, negative on error.
int32_t ckv2_compress_snapshot(
        struct llama_context * ctx,
        llama_seq_id           seq_id,
        uint8_t              * dst,
        size_t                 dst_cap,
        size_t               * out_compressed_bytes,
        size_t               * out_raw_bytes,
        double               * out_ratio,
        uint32_t             * out_codec_flags);

// Validates a CKV2 wire buffer (magic, version, bounds, wire_sha256, raw_size,
// raw_sha256) and restores into dst_seq_id via llama_state_seq_set_data().
// Append-only: never removes sequence entries from KV memory.
// Returns 0 on success, negative on any tamper or restore failure.
int32_t ckv2_restore_snapshot(
        struct llama_context * ctx,
        llama_seq_id           dst_seq_id,
        const uint8_t        * src,
        size_t                 src_bytes);

// -----------------------------------------------------------------------------
// 3. Content-Addressed KV Prefix Tree
// -----------------------------------------------------------------------------

struct PrefixNode {
    std::string          prefix_hash;
    uint32_t             token_len     = 0;
    llama_seq_id         seq_id        = -1;
    uint32_t             ref_count     = 0;
    std::vector<uint8_t> cold_ckv2_blob;
    uint64_t             hits          = 0;
    uint64_t             misses        = 0;
    uint64_t             cold_restores = 0;
};

struct PrefixTreeStats {
    size_t   total_nodes   = 0;
    size_t   hot_nodes     = 0;
    size_t   cold_nodes    = 0;
    size_t   cold_bytes    = 0;
    uint64_t total_hits    = 0;
    uint64_t total_misses  = 0;
    uint64_t cold_restores = 0;
};

class KvPrefixTree {
public:
    // Computes a length-prefixed SHA-256 hex digest of tokens[0..n_tokens).
    // Returns empty string if n_tokens < 0 or (n_tokens > 0 && tokens == nullptr).
    static std::string hash_tokens(const llama_token * tokens, int32_t n_tokens);

    // Registers or updates a hot prefix entry pointing at seq_id.
    // Returns 0 on success, negative on invalid arguments.
    int32_t register_prefix(
            const std::string & prefix_hash,
            uint32_t            token_len,
            llama_seq_id        seq_id);

    // Non-mutating lookup by content hash. Returns nullptr if not present.
    const PrefixNode * find(const std::string & prefix_hash) const;

    // Looks up prefix_hash and updates hit/miss counters.
    // Returns nullptr if missing or neither hot nor backed by a cold CKV2 blob.
    const PrefixNode * lookup(const std::string & prefix_hash);

    // Hot zero-copy fork via llama_memory_seq_cp() (with kv_unified guard for
    // partial ranges p0 > 0 || p1 >= 0), or cold restore via ckv2_restore_snapshot().
    // Append-only: never removes sequence entries from KV memory.
    // Returns 0 on success, negative on error.
    int32_t fork_or_restore(
            struct llama_context * ctx,
            const std::string    & prefix_hash,
            llama_seq_id           dst_seq,
            llama_pos              p0 = -1,
            llama_pos              p1 = -1);

    // Compresses the hot prefix sequence into node.cold_ckv2_blob and marks
    // node.seq_id = -1. Append-only: never removes sequence entries from KV memory.
    // Returns 0 on success, negative on error.
    int32_t evict_to_cold(
            struct llama_context * ctx,
            const std::string    & prefix_hash);

    PrefixTreeStats stats() const;

private:
    std::unordered_map<std::string, PrefixNode> nodes_;
    uint64_t                                    orphan_misses_ = 0;
};

// -----------------------------------------------------------------------------
// 4. StreamingLLM + Anchor Salience Policy
// -----------------------------------------------------------------------------

struct SalienceSpan {
    uint32_t    start = 0;
    uint32_t    end   = 0;
    std::string label;
};

struct SaliencePlan {
    uint32_t             seq_len              = 0;
    std::vector<uint8_t> retain_bitmap;
    uint32_t             retained_count       = 0;
    uint32_t             evictable_count      = 0;
    double               retention_ratio      = 0.0;
    bool                 all_sinks_retained   = true;
    bool                 all_anchors_retained = true;
    bool                 all_recent_retained  = true;
};

struct KvSaliencePolicy {
    // Retains attention-sink [0, k_sink), all pinned anchor spans [start, end),
    // and recent window [seq_len - k_recent, seq_len).
    // Independently verifies sink/anchor/recent coverage directly from retain_bitmap.
    static SaliencePlan build_salience_plan(
            uint32_t                          seq_len,
            uint32_t                          k_sink,
            uint32_t                          k_recent,
            const std::vector<SalienceSpan> & anchors);

    // Computes KL(P || Q) where P = softmax(logits_full) and Q = softmax(logits_salient)
    // using max-shifted log-sum-exp arithmetic in double precision.
    // Writes *out_kl when non-null (including +inf if P has support where Q is -inf).
    // Returns:
    //    0: valid and kl <= kl_budget_nats
    //   -1: invalid arguments
    //   -2: NaN or +inf in logits
    //   -3: no finite logits
    //   -4: numerical failure
    //   -5: kl exceeds kl_budget_nats (or support mismatch yielding +inf)
    static int32_t verify_salience_kl_drift(
            const float * logits_full,
            const float * logits_salient,
            int32_t       n_vocab,
            double        kl_budget_nats,
            double      * out_kl);
};

inline SaliencePlan build_salience_plan(
        uint32_t                          seq_len,
        uint32_t                          k_sink,
        uint32_t                          k_recent,
        const std::vector<SalienceSpan> & anchors) {
    return KvSaliencePolicy::build_salience_plan(seq_len, k_sink, k_recent, anchors);
}

inline int32_t verify_salience_kl_drift(
        const float * logits_full,
        const float * logits_salient,
        int32_t       n_vocab,
        double        kl_budget_nats,
        double      * out_kl) {
    return KvSaliencePolicy::verify_salience_kl_drift(
            logits_full, logits_salient, n_vocab, kl_budget_nats, out_kl);
}

} // namespace kv
} // namespace cyber_llama
