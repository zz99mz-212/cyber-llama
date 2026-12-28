// SPDX-License-Identifier: MIT
// Provenance-Declaration: cyber-llama fork addition (commit 128a487c7, module long_horizon_kv; rights MIT-llama-fork; base LICENSE MIT, NOTICE.cyber.md).
// Origin: original-invention.
// Clean-room: authored for cyber-llama from published algorithms, standard mathematics, public specifications and concept-level design notes; no third-party or sibling-repository code copied (NOTICE.cyber.md section 2).
// Provenance note: author declaration observed on disk; not an independent legal attestation.
#include "cyber_llama/long_horizon_kv.hpp"

#include "cyber_llama/kv_engine.hpp"
#include "cyber_llama_ext.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace cyber_llama {
namespace horizon {

namespace {

constexpr int32_t kMaxDraftKLimit = 16;

bool turn_overlaps_retained(
        const TurnEntry &      entry,
        const kv::SaliencePlan & plan) {
    if (entry.token_len == 0u || plan.retain_bitmap.empty()) {
        return false;
    }
    const uint64_t start = static_cast<uint64_t>(entry.token_start);
    const uint64_t end = std::min<uint64_t>(
            start + static_cast<uint64_t>(entry.token_len),
            static_cast<uint64_t>(plan.retain_bitmap.size()));
    for (uint64_t i = start; i < end; ++i) {
        if (plan.retain_bitmap[static_cast<size_t>(i)] != 0u) {
            return true;
        }
    }
    return false;
}

} // namespace

// -----------------------------------------------------------------------------
// 0. CKV2/MPS KV Codec Policy Seam (typed fail-closed reasons)
// -----------------------------------------------------------------------------

namespace {

constexpr uint8_t  kMpsEnvMagic[4]        = {'C', 'M', 'P', 'S'};
constexpr uint8_t  kKvecWireMagic[4]      = {'K', 'V', 'E', 'C'};
constexpr uint8_t  kKvqlWireMagic[4]      = {'K', 'V', 'Q', 'L'};
constexpr uint8_t  kAstrWireMagic[4]      = {'A', 'S', 'T', 'R'};
constexpr uint8_t  kShardWireMagic[4]     = {'S', 'H', 'K', 'V'};
constexpr uint8_t  kKvrotWireMagic[4]     = {'K', 'V', 'R', 'E'};
constexpr uint8_t  kKvmpWireMagic[4]      = {'K', 'V', 'M', 'P'};
constexpr uint32_t kMpsEnvVersion         = 1u;
constexpr uint32_t kMpsEnvFlagLossless    = 1u << 0;
constexpr size_t   kMpsEnvHeaderBytes     = 120u;
constexpr size_t   kMpsEnvRawShaOffset    = 56u;
constexpr size_t   kMpsEnvWireShaOffset   = 88u;
constexpr size_t   kMpsEnvWireShaCovered  = 88u;
constexpr uint64_t kMaxKvPolicyBytes      = 1024ull * 1024ull * 1024ull;

uint32_t load_le16(const uint8_t * p) {
    return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8);
}

uint32_t load_le32(const uint8_t * p) {
    return static_cast<uint32_t>(p[0])
         | (static_cast<uint32_t>(p[1]) << 8)
         | (static_cast<uint32_t>(p[2]) << 16)
         | (static_cast<uint32_t>(p[3]) << 24);
}

uint64_t load_le64(const uint8_t * p) {
    uint64_t v = 0;
    for (int i = 0; i < 8; ++i) {
        v |= static_cast<uint64_t>(p[i]) << (8 * i);
    }
    return v;
}

void store_le32(uint8_t * p, uint32_t v) {
    for (int i = 0; i < 4; ++i) {
        p[i] = static_cast<uint8_t>((v >> (8 * i)) & 0xFFu);
    }
}

void store_le64(uint8_t * p, uint64_t v) {
    for (int i = 0; i < 8; ++i) {
        p[i] = static_cast<uint8_t>((v >> (8 * i)) & 0xFFu);
    }
}

uint64_t f64_bits(double v) {
    uint64_t bits = 0;
    std::memcpy(&bits, &v, sizeof(bits));
    return bits;
}

double bits_f64(uint64_t bits) {
    double v = 0.0;
    std::memcpy(&v, &bits, sizeof(v));
    return v;
}

float load_le_f32(const uint8_t * p) {
    const uint32_t bits = load_le32(p);
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

void store_le_f32(uint8_t * p, float f) {
    uint32_t bits = 0;
    std::memcpy(&bits, &f, sizeof(bits));
    store_le32(p, bits);
}

double raw_wire_ratio(size_t raw_bytes, size_t wire_bytes) {
    if (wire_bytes == 0u) {
        return 0.0;
    }
    return static_cast<double>(raw_bytes) / static_cast<double>(wire_bytes);
}

void reset_block_stats(KvCodecBlockStats * stats,
                       KvCodecPolicy requested,
                       KvCodecStatus status = KvCodecStatus::Ok) {
    if (!stats) {
        return;
    }
    *stats = KvCodecBlockStats{};
    stats->requested_codec = requested;
    stats->codec = requested;
    stats->status = status;
}

KvCodecStatus compose_mps_envelope(
        const uint8_t        * raw,
        size_t                 raw_len_in,
        uint32_t               tokens,
        uint32_t               dim,
        const mps::MpsKvConfig & cfg,
        const mps::MpsKvStats  & mps_stats,
        const std::vector<uint8_t> & mps_wire,
        std::vector<uint8_t>       & out_wire) {
    out_wire.clear();
    if (!raw || raw_len_in == 0u || mps_wire.empty() || tokens == 0u || dim == 0u ||
        !mps::mps_kv_config_valid(cfg)) {
        return KvCodecStatus::UnsupportedConfig;
    }
    const uint64_t raw_len = static_cast<uint64_t>(raw_len_in);
    const uint64_t payload_len = static_cast<uint64_t>(mps_wire.size());
    if (raw_len > kMaxKvPolicyBytes || payload_len > kMaxKvPolicyBytes ||
        raw_len != static_cast<uint64_t>(tokens) * static_cast<uint64_t>(dim) * 4ull) {
        return KvCodecStatus::UnsupportedConfig;
    }

    uint8_t raw_sha[32];
    cyber_llama::kv::sha256_bytes(raw, raw_len_in, raw_sha);

    std::vector<uint8_t> header(kMpsEnvHeaderBytes, 0u);
    std::memcpy(header.data(), kMpsEnvMagic, 4u);
    store_le32(header.data() + 4u, kMpsEnvVersion);
    store_le32(header.data() + 8u,
               mps_stats.lossless ? kMpsEnvFlagLossless : 0u);
    store_le32(header.data() + 12u, tokens);
    store_le32(header.data() + 16u, dim);
    store_le32(header.data() + 20u, mps_stats.rank_used);
    store_le64(header.data() + 24u, raw_len);
    store_le64(header.data() + 32u, payload_len);
    store_le64(header.data() + 40u, f64_bits(cfg.max_rel_error));
    store_le64(header.data() + 48u, f64_bits(mps_stats.rel_frobenius_error));
    std::memcpy(header.data() + kMpsEnvRawShaOffset, raw_sha, 32u);

    // Wire digest covers header[0..88) || payload (raw SHA included at [56..88)).
    std::vector<uint8_t> hash_input;
    hash_input.reserve(kMpsEnvWireShaCovered + mps_wire.size());
    hash_input.insert(hash_input.end(), header.begin(),
                      header.begin() + static_cast<std::ptrdiff_t>(kMpsEnvWireShaCovered));
    hash_input.insert(hash_input.end(), mps_wire.begin(), mps_wire.end());
    uint8_t wire_sha[32];
    cyber_llama::kv::sha256_bytes(hash_input.data(), hash_input.size(), wire_sha);
    std::memcpy(header.data() + kMpsEnvWireShaOffset, wire_sha, 32u);

    out_wire.reserve(kMpsEnvHeaderBytes + mps_wire.size());
    out_wire.insert(out_wire.end(), header.begin(), header.end());
    out_wire.insert(out_wire.end(), mps_wire.begin(), mps_wire.end());
    return KvCodecStatus::Ok;
}

KvCodecStatus map_kvec_status(kvec::KvEcStatus status, bool decoding) {
    switch (status) {
        case kvec::KvEcStatus::Ok:                       return KvCodecStatus::Ok;
        case kvec::KvEcStatus::EmptyInput:               return KvCodecStatus::InsufficientSamples;
        case kvec::KvEcStatus::InvalidArgument:          return decoding ? KvCodecStatus::MalformedWire
                                                                      : KvCodecStatus::InvalidArgument;
        case kvec::KvEcStatus::ShapeMismatch:            return decoding ? KvCodecStatus::MalformedWire
                                                                      : KvCodecStatus::UnsupportedConfig;
        case kvec::KvEcStatus::NonFiniteInput:           return KvCodecStatus::NonFiniteInput;
        case kvec::KvEcStatus::InvalidConfig:            return KvCodecStatus::UnsupportedConfig;
        case kvec::KvEcStatus::InvalidBitWidth:          return decoding ? KvCodecStatus::MalformedWire
                                                                      : KvCodecStatus::UnsupportedConfig;
        case kvec::KvEcStatus::TruncatedWire:            return KvCodecStatus::MalformedWire;
        case kvec::KvEcStatus::BadMagic:                 return KvCodecStatus::MalformedWire;
        case kvec::KvEcStatus::UnsupportedVersion:       return KvCodecStatus::MalformedWire;
        case kvec::KvEcStatus::ChecksumMismatch:         return KvCodecStatus::TamperDetected;
        case kvec::KvEcStatus::DigestMismatch:           return KvCodecStatus::TamperDetected;
        case kvec::KvEcStatus::MalformedPayload:         return KvCodecStatus::MalformedWire;
        case kvec::KvEcStatus::ResidualBoundViolated:    return KvCodecStatus::ResidualBoundViolated;
        case kvec::KvEcStatus::NoMoreBlocks:             return KvCodecStatus::MalformedWire;
        case kvec::KvEcStatus::StreamClosed:             return KvCodecStatus::MalformedWire;
        case kvec::KvEcStatus::Overflow:                 return KvCodecStatus::MalformedWire;
        case kvec::KvEcStatus::ErrorBudgetUnsatisfiable: return KvCodecStatus::ErrorBoundNotMet;
    }
    return KvCodecStatus::MalformedWire;
}

KvCodecStatus map_kvquant_status(kvquant::KvQuantStatus status, bool decoding) {
    switch (status) {
        case kvquant::KvQuantStatus::Ok:                       return KvCodecStatus::Ok;
        case kvquant::KvQuantStatus::InvalidArgument:          return decoding ? KvCodecStatus::MalformedWire
                                                                            : KvCodecStatus::InvalidArgument;
        case kvquant::KvQuantStatus::ShapeMismatch:            return decoding ? KvCodecStatus::MalformedWire
                                                                            : KvCodecStatus::UnsupportedConfig;
        case kvquant::KvQuantStatus::NonFiniteInput:           return KvCodecStatus::NonFiniteInput;
        case kvquant::KvQuantStatus::InvalidBitWidth:          return decoding ? KvCodecStatus::MalformedWire
                                                                            : KvCodecStatus::UnsupportedConfig;
        case kvquant::KvQuantStatus::TruncatedWire:            return KvCodecStatus::MalformedWire;
        case kvquant::KvQuantStatus::BadMagic:                 return KvCodecStatus::MalformedWire;
        case kvquant::KvQuantStatus::UnsupportedVersion:       return KvCodecStatus::MalformedWire;
        case kvquant::KvQuantStatus::ChecksumMismatch:         return KvCodecStatus::TamperDetected;
        case kvquant::KvQuantStatus::MalformedPayload:         return KvCodecStatus::MalformedWire;
        case kvquant::KvQuantStatus::ErrorBudgetUnsatisfiable: return KvCodecStatus::ErrorBoundNotMet;
    }
    return KvCodecStatus::MalformedWire;
}

KvCodecStatus map_astr_status(astr::AstrStatus status, bool decoding) {
    switch (status) {
        case astr::AstrStatus::Ok:
            return KvCodecStatus::Ok;
        case astr::AstrStatus::InvalidArgument:
            return decoding ? KvCodecStatus::MalformedWire
                            : KvCodecStatus::InvalidArgument;
        case astr::AstrStatus::InvalidConfig:
            return KvCodecStatus::UnsupportedConfig;
        case astr::AstrStatus::EmptyInput:
            return decoding ? KvCodecStatus::MalformedWire
                            : KvCodecStatus::InsufficientSamples;
        case astr::AstrStatus::ShapeMismatch:
            return decoding ? KvCodecStatus::MalformedWire
                            : KvCodecStatus::UnsupportedConfig;
        case astr::AstrStatus::NonFiniteInput:
            return KvCodecStatus::NonFiniteInput;
        case astr::AstrStatus::InvalidWeights:
            return decoding ? KvCodecStatus::MalformedWire
                            : KvCodecStatus::InvalidArgument;
        case astr::AstrStatus::OverflowLimit:
            return decoding ? KvCodecStatus::MalformedWire
                            : KvCodecStatus::UnsupportedConfig;
        case astr::AstrStatus::ErrorBudgetUnsatisfiable:
        case astr::AstrStatus::TargetRatioUnsatisfiable:
            return KvCodecStatus::ErrorBoundNotMet;
        case astr::AstrStatus::TruncatedWire:
        case astr::AstrStatus::BadMagic:
        case astr::AstrStatus::UnsupportedVersion:
        case astr::AstrStatus::UnsupportedCodec:
        case astr::AstrStatus::MalformedHeader:
        case astr::AstrStatus::PayloadSizeMismatch:
        case astr::AstrStatus::MalformedPayload:
        case astr::AstrStatus::DimensionMismatch:
        case astr::AstrStatus::DecodeOverflow:
            return KvCodecStatus::MalformedWire;
        case astr::AstrStatus::ChecksumMismatch:
        case astr::AstrStatus::ShaMismatch:
        case astr::AstrStatus::DecodeNonFinite:
            return KvCodecStatus::TamperDetected;
    }
    return decoding ? KvCodecStatus::MalformedWire
                    : KvCodecStatus::EncodeFailed;
}

KvCodecStatus map_shard_status(shardkv::ShardKvStatus status, bool decoding) {
    switch (status) {
        case shardkv::ShardKvStatus::Ok:
            return KvCodecStatus::Ok;
        case shardkv::ShardKvStatus::InvalidArgument:
            return decoding ? KvCodecStatus::MalformedWire
                            : KvCodecStatus::InvalidArgument;
        case shardkv::ShardKvStatus::ShapeMismatch:
            return decoding ? KvCodecStatus::MalformedWire
                            : KvCodecStatus::UnsupportedConfig;
        case shardkv::ShardKvStatus::NonFiniteInput:
            return KvCodecStatus::NonFiniteInput;
        case shardkv::ShardKvStatus::InvalidConfig:
            return KvCodecStatus::UnsupportedConfig;
        case shardkv::ShardKvStatus::TruncatedWire:
        case shardkv::ShardKvStatus::BadMagic:
        case shardkv::ShardKvStatus::UnsupportedVersion:
        case shardkv::ShardKvStatus::MalformedPayload:
            return KvCodecStatus::MalformedWire;
        case shardkv::ShardKvStatus::ChecksumMismatch:
            return KvCodecStatus::TamperDetected;
        case shardkv::ShardKvStatus::ErrorBudgetUnsatisfiable:
            return KvCodecStatus::ErrorBoundNotMet;
        case shardkv::ShardKvStatus::OverflowGuard:
        case shardkv::ShardKvStatus::SizeLimitExceeded:
            return decoding ? KvCodecStatus::MalformedWire
                            : KvCodecStatus::UnsupportedConfig;
    }
    return decoding ? KvCodecStatus::MalformedWire
                    : KvCodecStatus::EncodeFailed;
}

KvCodecStatus map_stack_status(kvstack::StackStatus status, bool decoding) {
    switch (status) {
        case kvstack::StackStatus::Ok:
            return KvCodecStatus::Ok;
        case kvstack::StackStatus::InvalidArgument:
            return decoding ? KvCodecStatus::InvalidArgument
                            : KvCodecStatus::InvalidArgument;
        case kvstack::StackStatus::InvalidConfig:
            return KvCodecStatus::UnsupportedConfig;
        case kvstack::StackStatus::EmptyInput:
            return decoding ? KvCodecStatus::MalformedWire
                            : KvCodecStatus::InsufficientSamples;
        case kvstack::StackStatus::ShapeMismatch:
            return decoding ? KvCodecStatus::MalformedWire
                            : KvCodecStatus::UnsupportedConfig;
        case kvstack::StackStatus::NonFiniteInput:
            return KvCodecStatus::NonFiniteInput;
        case kvstack::StackStatus::OverflowLimit:
            return decoding ? KvCodecStatus::MalformedWire
                            : KvCodecStatus::UnsupportedConfig;
        case kvstack::StackStatus::ErrorBudgetUnsatisfiable:
            return KvCodecStatus::ErrorBoundNotMet;
        case kvstack::StackStatus::ByteBudgetUnsatisfiable:
        case kvstack::StackStatus::TargetRatioUnsatisfiable:
            return KvCodecStatus::RatioNotImproved;
        case kvstack::StackStatus::TruncatedWire:
        case kvstack::StackStatus::BadMagic:
        case kvstack::StackStatus::UnsupportedVersion:
        case kvstack::StackStatus::UnsupportedCodec:
        case kvstack::StackStatus::MalformedHeader:
        case kvstack::StackStatus::MalformedMetadata:
        case kvstack::StackStatus::PayloadSizeMismatch:
        case kvstack::StackStatus::TrailingData:
        case kvstack::StackStatus::MalformedPayload:
        case kvstack::StackStatus::DecodeFailed:
        case kvstack::StackStatus::DimensionMismatch:
            return decoding ? KvCodecStatus::MalformedWire
                            : KvCodecStatus::EncodeFailed;
        case kvstack::StackStatus::ChecksumMismatch:
        case kvstack::StackStatus::ShaMismatch:
        case kvstack::StackStatus::DecodeNonFinite:
            return KvCodecStatus::TamperDetected;
        case kvstack::StackStatus::EncodeFailed:
            return KvCodecStatus::EncodeFailed;
    }
    return decoding ? KvCodecStatus::MalformedWire
                    : KvCodecStatus::EncodeFailed;
}

KvCodecStatus map_kvrot_status(kvrotent::KvRotStatus status, bool decoding) {
    switch (status) {
        case kvrotent::KvRotStatus::Ok:
            return KvCodecStatus::Ok;
        case kvrotent::KvRotStatus::InvalidArgument:
            return decoding ? KvCodecStatus::MalformedWire
                            : KvCodecStatus::InvalidArgument;
        case kvrotent::KvRotStatus::InvalidConfig:
            return KvCodecStatus::UnsupportedConfig;
        case kvrotent::KvRotStatus::EmptyInput:
            return decoding ? KvCodecStatus::MalformedWire
                            : KvCodecStatus::InsufficientSamples;
        case kvrotent::KvRotStatus::NonFiniteInput:
            return KvCodecStatus::NonFiniteInput;
        case kvrotent::KvRotStatus::ShapeMismatch:
            return decoding ? KvCodecStatus::MalformedWire
                            : KvCodecStatus::UnsupportedConfig;
        case kvrotent::KvRotStatus::ScaleOverflow:
            return decoding ? KvCodecStatus::MalformedWire
                            : KvCodecStatus::ErrorBoundNotMet;
        case kvrotent::KvRotStatus::ErrorBudgetUnsatisfiable:
            return KvCodecStatus::ErrorBoundNotMet;
        case kvrotent::KvRotStatus::EncodeLimit:
            return decoding ? KvCodecStatus::MalformedWire
                            : KvCodecStatus::UnsupportedConfig;
        case kvrotent::KvRotStatus::TruncatedWire:
        case kvrotent::KvRotStatus::BadMagic:
        case kvrotent::KvRotStatus::UnsupportedVersion:
        case kvrotent::KvRotStatus::MalformedHeader:
        case kvrotent::KvRotStatus::MalformedPayload:
        case kvrotent::KvRotStatus::NonCanonical:
        case kvrotent::KvRotStatus::DecodeLimit:
        case kvrotent::KvRotStatus::TrailingData:
            return KvCodecStatus::MalformedWire;
        case kvrotent::KvRotStatus::ChecksumMismatch:
        case kvrotent::KvRotStatus::DigestMismatch:
            return KvCodecStatus::TamperDetected;
    }
    return decoding ? KvCodecStatus::MalformedWire
                    : KvCodecStatus::EncodeFailed;
}

KvCodecStatus map_kvmp_status(kvmp::KvMpStatus status, bool decoding) {
    switch (status) {
        case kvmp::KvMpStatus::Ok:
            return KvCodecStatus::Ok;
        case kvmp::KvMpStatus::InvalidArgument:
            return decoding ? KvCodecStatus::MalformedWire
                            : KvCodecStatus::InvalidArgument;
        case kvmp::KvMpStatus::InvalidConfig:
            return KvCodecStatus::UnsupportedConfig;
        case kvmp::KvMpStatus::EmptyInput:
            return decoding ? KvCodecStatus::MalformedWire
                            : KvCodecStatus::InsufficientSamples;
        case kvmp::KvMpStatus::NonFiniteInput:
            return KvCodecStatus::NonFiniteInput;
        case kvmp::KvMpStatus::ShapeMismatch:
            return decoding ? KvCodecStatus::MalformedWire
                            : KvCodecStatus::UnsupportedConfig;
        case kvmp::KvMpStatus::ErrorBudgetUnsatisfiable:
            return KvCodecStatus::ErrorBoundNotMet;
        case kvmp::KvMpStatus::EncodeLimit:
            return decoding ? KvCodecStatus::MalformedWire
                            : KvCodecStatus::UnsupportedConfig;
        case kvmp::KvMpStatus::TruncatedWire:
        case kvmp::KvMpStatus::BadMagic:
        case kvmp::KvMpStatus::UnsupportedVersion:
        case kvmp::KvMpStatus::MalformedHeader:
        case kvmp::KvMpStatus::MalformedPayload:
        case kvmp::KvMpStatus::NonCanonical:
        case kvmp::KvMpStatus::ExpandedBomb:
        case kvmp::KvMpStatus::GuardViolation:
        case kvmp::KvMpStatus::TrailingBytes:
        case kvmp::KvMpStatus::DecodeOverflow:
        case kvmp::KvMpStatus::DecodeRange:
            return KvCodecStatus::MalformedWire;
        case kvmp::KvMpStatus::ChecksumMismatch:
        case kvmp::KvMpStatus::ShaMismatch:
            return KvCodecStatus::TamperDetected;
    }
    return decoding ? KvCodecStatus::MalformedWire
                    : KvCodecStatus::EncodeFailed;
}

// KVMP stores per-tile width counts through the shared width ladder. These
// helpers derive deterministic bit metadata for both encode and decode stats.
void kvmp_bit_bounds(const kvmp::KvMpStats & stats,
                     uint8_t & min_bits, uint8_t & max_bits) {
    min_bits = 0u;
    max_bits = 0u;
    for (uint32_t i = 0u; i < kvmp::kKvMpWidthLevels; ++i) {
        if (stats.width_counts[i] == 0u) {
            continue;
        }
        const uint8_t b = kvmp::kv_mp_width_bits(
                static_cast<kvmp::KvMpWidth>(i));
        if (b == 0u) {
            continue;
        }
        if (min_bits == 0u || b < min_bits) {
            min_bits = b;
        }
        if (b > max_bits) {
            max_bits = b;
        }
    }
}

bool kvmp_is_lossless(const kvmp::KvMpStats & stats) {
    if (stats.raw_fallback) {
        return true;
    }
    return stats.tiles > 0u && stats.raw_tiles == stats.tiles;
}

// Walks a validated SHARD-KV payload to recover per-group bit metadata that
// the decode-only stats intentionally leave zeroed. Returns false on any
// structural inconsistency (defense in depth; decode already validated).
bool inspect_shard_wire_bits(
        const uint8_t * wire,
        size_t          wire_len,
        uint32_t        tokens,
        uint32_t        dim,
        uint32_t        rank,
        uint32_t        group_count,
        uint32_t        group_size,
        bool            channel_norm,
        uint32_t &      out_min_bits,
        uint32_t &      out_max_bits) {
    out_min_bits = 0u;
    out_max_bits = 0u;
    if (!wire || wire_len < shardkv::kShardKvHeaderBytes || tokens == 0u ||
        dim == 0u) {
        return false;
    }
    const uint64_t nelem64 = static_cast<uint64_t>(tokens) * dim;
    if (nelem64 > (std::numeric_limits<size_t>::max() / 4u)) {
        return false;
    }
    size_t pos = shardkv::kShardKvHeaderBytes;
    if (channel_norm) {
        const uint64_t need = static_cast<uint64_t>(dim) * 8ull;
        if (need > wire_len - pos) return false;
        pos += static_cast<size_t>(need);
    }
    if (rank > 0u) {
        const uint64_t base_bytes = static_cast<uint64_t>(rank) *
                (static_cast<uint64_t>(tokens) + dim) * 4ull;
        if (base_bytes > wire_len - pos) return false;
        pos += static_cast<size_t>(base_bytes);
    }
    if (group_count == 0u) {
        return true;
    }
    const uint64_t nelem = nelem64;
    uint32_t min_bits = 255u;
    uint32_t max_bits = 0u;
    for (uint32_t g = 0u; g < group_count; ++g) {
        if (pos >= wire_len) return false;
        const uint32_t bits = wire[pos++];
        if (bits > 12u) return false;
        const uint64_t start = static_cast<uint64_t>(g) * group_size;
        if (start >= nelem) return false;
        const uint64_t ng = std::min<uint64_t>(
                group_size, nelem - start);
        if (bits > 0u) {
            if (wire_len - pos < 4u) return false;
            pos += 4u;
            const uint64_t code_bytes = (ng * bits + 7ull) / 8ull;
            if (code_bytes > wire_len - pos) return false;
            pos += static_cast<size_t>(code_bytes);
        }
        min_bits = std::min(min_bits, bits);
        max_bits = std::max(max_bits, bits);
    }
    out_min_bits = (min_bits == 255u) ? 0u : min_bits;
    out_max_bits = max_bits;
    return true;
}

// Parses a little-endian row-major float32 KV block and enforces finite input.
KvCodecStatus prepare_float_block(
        const uint8_t * raw,
        size_t          raw_len,
        uint32_t        tokens,
        uint32_t        min_tokens,
        uint32_t        min_dim,
        std::vector<float> & out_block,
        uint32_t       & out_dim) {
    out_block.clear();
    out_dim = 0u;
    if (tokens == 0u || (raw_len % sizeof(float)) != 0u) {
        return (tokens == 0u) ? KvCodecStatus::InsufficientSamples
                              : KvCodecStatus::UnsupportedConfig;
    }
    const size_t elems = raw_len / sizeof(float);
    if (elems == 0u || (elems % static_cast<size_t>(tokens)) != 0u) {
        return KvCodecStatus::UnsupportedConfig;
    }
    const size_t dim64 = elems / static_cast<size_t>(tokens);
    if (dim64 == 0u || dim64 > std::numeric_limits<uint32_t>::max()) {
        return KvCodecStatus::UnsupportedConfig;
    }
    const uint32_t dim = static_cast<uint32_t>(dim64);
    if (tokens < min_tokens || dim < min_dim) {
        return KvCodecStatus::InsufficientSamples;
    }
    out_block.resize(elems);
    for (size_t i = 0u; i < elems; ++i) {
        const float v = load_le_f32(raw + i * 4u);
        if (!std::isfinite(v)) {
            out_block.clear();
            return KvCodecStatus::NonFiniteInput;
        }
        out_block[i] = v;
    }
    out_dim = dim;
    return KvCodecStatus::Ok;
}

double relative_frobenius_error(
        const std::vector<float> & reference,
        const std::vector<float> & reconstructed) {
    if (reference.size() != reconstructed.size()) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    double err2 = 0.0;
    double ref2 = 0.0;
    for (size_t i = 0u; i < reference.size(); ++i) {
        const double r = static_cast<double>(reference[i]);
        const double q = static_cast<double>(reconstructed[i]);
        const double d = r - q;
        err2 += d * d;
        ref2 += r * r;
    }
    return std::sqrt(err2) / std::max(std::sqrt(ref2), 1e-30);
}

double max_abs_diff(
        const std::vector<float> & reference,
        const std::vector<float> & reconstructed) {
    if (reference.size() != reconstructed.size()) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    double mx = 0.0;
    for (size_t i = 0u; i < reference.size(); ++i) {
        mx = std::max(mx, std::fabs(static_cast<double>(reference[i]) -
                                    static_cast<double>(reconstructed[i])));
    }
    return mx;
}

// -----------------------------------------------------------------------------
// R345 adaptive auto candidate search
// -----------------------------------------------------------------------------

struct AdaptiveCandidateSpec {
    uint32_t      bit;
    KvCodecPolicy codec;
    const char  * name;
};

// Canonical evaluation order: ascending bit index. A candidate cap truncates
// this tail deterministically.
constexpr AdaptiveCandidateSpec kAdaptiveCandidateSpecs[] = {
    { kAdaptiveCandidateKvmp8, KvCodecPolicy::KvMixedPrecision, "kvmp8"  },
    { kAdaptiveCandidateKvmp4, KvCodecPolicy::KvMixedPrecision, "kvmp4"  },
    { kAdaptiveCandidateKvre8, KvCodecPolicy::KvRotEntropy,     "kvre8"  },
    { kAdaptiveCandidateKvre4, KvCodecPolicy::KvRotEntropy,     "kvre4"  },
    { kAdaptiveCandidateKvql8, KvCodecPolicy::KvQuantLadder,    "kvql8"  },
    { kAdaptiveCandidateKvql4, KvCodecPolicy::KvQuantLadder,    "kvql4"  },
    { kAdaptiveCandidateAstr,  KvCodecPolicy::AstrSpectralTensor, "astr" },
    { kAdaptiveCandidateShard, KvCodecPolicy::ShardKv,          "shard"  },
    { kAdaptiveCandidateCkv2,  KvCodecPolicy::Ckv2Lossless,     "ckv2"   },
    { kAdaptiveCandidateRaw,   KvCodecPolicy::KvMixedPrecision, "raw"    },
};

constexpr uint32_t kAdaptiveCandidateSpecCount =
        sizeof(kAdaptiveCandidateSpecs) / sizeof(kAdaptiveCandidateSpecs[0]);

static_assert(kAdaptiveCandidateSpecCount == 10u,
              "adaptive candidate table must cover every mask bit");
static_assert(kAdaptiveCandidateAll ==
                      (1u << kAdaptiveCandidateSpecCount) - 1u,
              "adaptive candidate mask must match the candidate table");

KvCodecPolicyConfig make_adaptive_candidate_config(
        const KvCodecPolicyConfig & base, uint32_t bit) {
    KvCodecPolicyConfig c = base;
    const double budget = base.max_relative_error;
    // The auto arm owns fallback: candidates report their true typed failure
    // instead of nesting a CKV2 fallback inside the search.
    c.fallback_to_ckv2 = false;
    switch (bit) {
        case kAdaptiveCandidateKvmp8:
        case kAdaptiveCandidateKvmp4: {
            c.codec = KvCodecPolicy::KvMixedPrecision;
            const uint8_t max_bits =
                    (bit == kAdaptiveCandidateKvmp8) ? 8u : 4u;
            // The auto arm's contract is "best under the global budget": the
            // global budget governs every lossy candidate, while the per-codec
            // config contributes structural knobs (tiles, rotation, entropy).
            c.kvmp.max_rel_error = budget;
            for (uint32_t i = 0u; i < kvmp::kKvMpWidthLevels; ++i) {
                // The Raw32 level is handled by the raw flags, not the ladder.
                if (i == static_cast<uint32_t>(kvmp::KvMpWidth::Raw32)) {
                    continue;
                }
                if (kvmp::kv_mp_width_bits(static_cast<kvmp::KvMpWidth>(i)) >
                        max_bits) {
                    c.kvmp.allow_bits[i] = false;
                }
            }
            break;
        }
        case kAdaptiveCandidateKvre8:
        case kAdaptiveCandidateKvre4: {
            c.codec = KvCodecPolicy::KvRotEntropy;
            const uint8_t max_bits =
                    (bit == kAdaptiveCandidateKvre8) ? 8u : 4u;
            c.kvrot.bit_mode = kvrotent::KvRotBitMode::Adaptive;
            c.kvrot.max_bits = std::max<uint8_t>(
                    2u, std::min<uint8_t>(c.kvrot.max_bits, max_bits));
            c.kvrot.min_bits =
                    std::min<uint8_t>(c.kvrot.min_bits, c.kvrot.max_bits);
            c.kvrot.target_rel_error = budget;
            break;
        }
        case kAdaptiveCandidateKvql8:
        case kAdaptiveCandidateKvql4:
            c.codec = KvCodecPolicy::KvQuantLadder;
            c.kvquant.bits = (bit == kAdaptiveCandidateKvql8) ? 8u : 4u;
            break;
        case kAdaptiveCandidateAstr:
            c.codec = KvCodecPolicy::AstrSpectralTensor;
            c.astr.enforce_error_budget = true;
            c.astr.max_rel_error = budget;
            break;
        case kAdaptiveCandidateShard:
            c.codec = KvCodecPolicy::ShardKv;
            c.shardkv.max_rel_error = budget;
            break;
        case kAdaptiveCandidateCkv2:
            c.codec = KvCodecPolicy::Ckv2Lossless;
            break;
        case kAdaptiveCandidateRaw:
            c.codec = KvCodecPolicy::KvMixedPrecision;
            for (bool & allowed : c.kvmp.allow_bits) {
                allowed = false;
            }
            c.kvmp.allow_bits[static_cast<uint32_t>(kvmp::KvMpWidth::Raw32)] =
                    true;
            c.kvmp.allow_raw_tiles = true;
            c.kvmp.allow_raw_fallback = true;
            c.kvmp.max_rel_error = std::min(c.kvmp.max_rel_error, budget);
            break;
        default:
            break;
    }
    return c;
}

struct AdaptiveEvalRecord {
    uint32_t      index      = 0;
    uint32_t      bit        = 0;
    KvCodecPolicy codec      = KvCodecPolicy::Ckv2Lossless;
    KvCodecStatus status     = KvCodecStatus::Ok;
    bool          feasible   = false;
    bool          lossless   = false;
    size_t        wire_bytes = 0;
    double        rel_error  = std::numeric_limits<double>::infinity();
    double        max_abs_error = 0.0;
    double        ratio      = 0.0;
};

double adaptive_ratio_key(double ratio, double cap) {
    return (cap > 0.0) ? std::min(ratio, cap) : ratio;
}

// Strict deterministic ordering: preference key first, secondary key second,
// then canonical candidate index. Never depends on hash/iteration order.
bool adaptive_record_better(
        const AdaptiveEvalRecord & a,
        const AdaptiveEvalRecord & b,
        bool prefer_quality,
        double ratio_cap) {
    const double ar = adaptive_ratio_key(a.ratio, ratio_cap);
    const double br = adaptive_ratio_key(b.ratio, ratio_cap);
    if (prefer_quality) {
        if (a.rel_error != b.rel_error) {
            return a.rel_error < b.rel_error;
        }
        if (ar != br) {
            return ar > br;
        }
    } else {
        if (ar != br) {
            return ar > br;
        }
        if (a.rel_error != b.rel_error) {
            return a.rel_error < b.rel_error;
        }
    }
    return a.index < b.index;
}

struct AdaptiveRankSlot {
    bool               has_first  = false;
    bool               has_second = false;
    AdaptiveEvalRecord first{};
    AdaptiveEvalRecord second{};
    std::vector<uint8_t> first_wire;
};

void adaptive_rank_insert(
        AdaptiveRankSlot & slot,
        const AdaptiveEvalRecord & rec,
        const std::vector<uint8_t> & wire,
        bool prefer_quality,
        double ratio_cap) {
    if (!slot.has_first ||
        adaptive_record_better(rec, slot.first, prefer_quality, ratio_cap)) {
        slot.second = slot.first;
        slot.has_second = slot.has_first;
        slot.first = rec;
        slot.first_wire = wire;
        slot.has_first = true;
    } else if (!slot.has_second ||
               adaptive_record_better(rec, slot.second, prefer_quality,
                                      ratio_cap)) {
        slot.second = rec;
        slot.has_second = true;
    }
}

uint64_t adaptive_fnv1a64(const uint8_t * data, size_t len) {
    uint64_t h = 0xCBF29CE484222325ULL;
    for (size_t i = 0u; i < len; ++i) {
        h ^= static_cast<uint64_t>(data[i]);
        h *= 0x100000001B3ULL;
    }
    return h;
}

void adaptive_append_u32(std::vector<uint8_t> & buf, uint32_t v) {
    uint8_t tmp[4];
    store_le32(tmp, v);
    buf.insert(buf.end(), tmp, tmp + 4);
}

void adaptive_append_u64(std::vector<uint8_t> & buf, uint64_t v) {
    uint8_t tmp[8];
    store_le64(tmp, v);
    buf.insert(buf.end(), tmp, tmp + 8);
}

// Canonical plan digest: policy parameters plus every evaluated candidate's
// (index, status, wire bytes, measured error, lossless/feasible flags).
uint64_t adaptive_plan_digest(
        const KvCodecPolicyConfig & cfg,
        const std::vector<AdaptiveEvalRecord> & records) {
    std::vector<uint8_t> buf;
    buf.reserve(96u + records.size() * 32u);
    buf.insert(buf.end(), { 'K', 'A', 'U', 'T' });
    adaptive_append_u32(buf, 1u);
    adaptive_append_u32(buf, cfg.adaptive_candidates);
    adaptive_append_u32(buf, cfg.adaptive_max_candidates);
    adaptive_append_u32(buf, cfg.adaptive_prefer_quality ? 1u : 0u);
    adaptive_append_u32(buf, cfg.fallback_to_ckv2 ? 1u : 0u);
    adaptive_append_u32(buf, cfg.adaptive_fallback_raw ? 1u : 0u);
    adaptive_append_u64(buf, f64_bits(cfg.max_relative_error));
    adaptive_append_u64(buf, f64_bits(cfg.adaptive_min_ratio));
    adaptive_append_u64(buf, f64_bits(cfg.adaptive_max_ratio));
    adaptive_append_u64(buf, cfg.adaptive_max_block_bytes);
    adaptive_append_u64(buf, cfg.adaptive_max_search_bytes);
    for (const AdaptiveEvalRecord & rec : records) {
        adaptive_append_u32(buf, rec.index);
        adaptive_append_u32(buf, rec.bit);
        adaptive_append_u32(buf, static_cast<uint32_t>(rec.status));
        adaptive_append_u32(buf, rec.lossless ? 1u : 0u);
        adaptive_append_u32(buf, rec.feasible ? 1u : 0u);
        adaptive_append_u64(buf, static_cast<uint64_t>(rec.wire_bytes));
        adaptive_append_u64(buf, f64_bits(rec.rel_error));
    }
    return adaptive_fnv1a64(buf.data(), buf.size());
}

bool decoded_bytes_to_floats(
        const std::vector<uint8_t> & decoded,
        std::vector<float> & out) {
    out.clear();
    if ((decoded.size() % sizeof(float)) != 0u) {
        return false;
    }
    out.resize(decoded.size() / sizeof(float));
    for (size_t i = 0u; i < out.size(); ++i) {
        out[i] = load_le_f32(decoded.data() + i * sizeof(float));
        if (!std::isfinite(out[i])) {
            out.clear();
            return false;
        }
    }
    return true;
}

// Bounded deterministic per-block search. Encodes each enabled candidate
// through the concrete policy arm, restores the wire, and measures the actual
// relative Frobenius error against the input before ranking it. The selected
// wire is the plain concrete codec wire (no wrapper), so restore stays the
// existing per-codec fail-closed path.
KvCodecStatus adaptive_auto_compress(
        const KvCodecPolicyConfig & cfg,
        const uint8_t              * raw,
        size_t                       raw_len,
        uint32_t                     tokens,
        std::vector<uint8_t>       & out_wire,
        KvCodecBlockStats          * out_stats) {
    out_wire.clear();
    reset_block_stats(out_stats, KvCodecPolicy::AdaptiveAuto);

    if (cfg.adaptive_max_block_bytes > 0u &&
        static_cast<uint64_t>(raw_len) > cfg.adaptive_max_block_bytes) {
        if (out_stats) out_stats->status = KvCodecStatus::UnsupportedConfig;
        return KvCodecStatus::UnsupportedConfig;
    }

    const double budget = cfg.max_relative_error;
    const double min_ratio =
            std::max(cfg.min_compression_ratio, cfg.adaptive_min_ratio);

    std::vector<float> block;
    uint32_t dim = 0u;
    const KvCodecStatus prep = prepare_float_block(
            raw, raw_len, tokens, cfg.min_tokens, cfg.min_dim, block, dim);
    const bool float_ok = (prep == KvCodecStatus::Ok);

    std::vector<AdaptiveEvalRecord> records;
    records.reserve(kAdaptiveCandidateSpecCount);
    AdaptiveRankSlot lossy_slot;
    AdaptiveRankSlot lossless_slot;
    uint64_t cumulative_wire = 0u;
    uint32_t evaluated = 0u;

    for (const AdaptiveCandidateSpec & spec : kAdaptiveCandidateSpecs) {
        if ((cfg.adaptive_candidates & spec.bit) == 0u) {
            continue;
        }
        if (evaluated >= cfg.adaptive_max_candidates) {
            break;
        }
        AdaptiveEvalRecord rec;
        rec.index = static_cast<uint32_t>(records.size());
        rec.bit = spec.bit;
        rec.codec = spec.codec;

        const KvCodecPolicyConfig cand =
                make_adaptive_candidate_config(cfg, spec.bit);
        std::vector<uint8_t> wire;
        KvCodecBlockStats enc_stats;
        KvCodecStatus st = compress_kv_block_policy(
                cand, raw, raw_len, tokens, wire, &enc_stats);
        if (st == KvCodecStatus::Ok && wire.empty()) {
            st = KvCodecStatus::EncodeFailed;
        }

        bool decoded_ok = false;
        bool lossless = false;
        double err = std::numeric_limits<double>::infinity();
        double max_abs = 0.0;
        std::vector<uint8_t> decoded;
        if (st == KvCodecStatus::Ok) {
            KvCodecBlockStats dec_stats;
            const KvCodecStatus dst = restore_kv_block_policy(
                    wire.data(), wire.size(), decoded, &dec_stats);
            if (dst != KvCodecStatus::Ok || decoded.size() != raw_len) {
                st = (dst != KvCodecStatus::Ok) ? dst
                                                : KvCodecStatus::MalformedWire;
            } else {
                decoded_ok = true;
                lossless = enc_stats.lossless && dec_stats.lossless;
                if (lossless) {
                    lossless = std::memcmp(decoded.data(), raw, raw_len) == 0;
                    if (!lossless) {
                        // A codec that claims lossless but changes bytes is
                        // never selectable.
                        st = KvCodecStatus::MetadataMismatch;
                        decoded_ok = false;
                    }
                    err = 0.0;
                } else {
                    std::vector<float> recon;
                    if (!float_ok ||
                        !decoded_bytes_to_floats(decoded, recon)) {
                        st = float_ok ? KvCodecStatus::MalformedWire
                                      : prep;
                        decoded_ok = false;
                    } else {
                        err = relative_frobenius_error(block, recon);
                        if (!std::isfinite(err)) {
                            st = KvCodecStatus::MalformedWire;
                            decoded_ok = false;
                        } else {
                            max_abs = max_abs_diff(block, recon);
                        }
                    }
                }
            }
        }

        rec.status = st;
        rec.wire_bytes = wire.size();
        rec.rel_error = err;
        rec.max_abs_error = max_abs;
        rec.ratio = raw_wire_ratio(raw_len, wire.size());
        if (decoded_ok && st == KvCodecStatus::Ok) {
            // Record the codec actually on the wire: a candidate whose inner
            // arm produced another codec's wire must be restored and
            // accounted under that real identity.
            rec.codec = enc_stats.codec;
            rec.lossless = lossless;
            rec.feasible = rec.lossless ||
                    (err <= budget + 1e-12 &&
                     rec.ratio + 1e-12 >= min_ratio);
            if (rec.feasible) {
                if (rec.lossless) {
                    adaptive_rank_insert(lossless_slot, rec, wire,
                                         cfg.adaptive_prefer_quality,
                                         cfg.adaptive_max_ratio);
                } else {
                    adaptive_rank_insert(lossy_slot, rec, wire,
                                         cfg.adaptive_prefer_quality,
                                         cfg.adaptive_max_ratio);
                }
            }
        }
        records.push_back(rec);
        ++evaluated;
        cumulative_wire += static_cast<uint64_t>(wire.size());
        if (cfg.adaptive_max_search_bytes > 0u &&
            cumulative_wire > cfg.adaptive_max_search_bytes) {
            break;
        }
    }

    uint32_t feasible = 0u;
    for (const AdaptiveEvalRecord & rec : records) {
        if (rec.feasible) {
            ++feasible;
        }
    }

    // Lossless selection only wins when it also dominates on bytes, or when
    // nothing lossy is feasible: otherwise it would always win on error alone.
    bool pick_lossless = false;
    if (lossless_slot.has_first) {
        pick_lossless = !lossy_slot.has_first ||
                lossless_slot.first.wire_bytes <= lossy_slot.first.wire_bytes;
    } else if (!lossy_slot.has_first) {
        pick_lossless = false;
    }

    const bool have_pick = pick_lossless ? lossless_slot.has_first
                                         : lossy_slot.has_first;
    std::vector<uint8_t> chosen_wire;
    AdaptiveEvalRecord chosen;
    bool fallback_used = false;
    KvCodecStatus fallback_status = KvCodecStatus::Ok;

    if (have_pick) {
        if (pick_lossless) {
            chosen = lossless_slot.first;
            chosen_wire = lossless_slot.first_wire;
        } else {
            chosen = lossy_slot.first;
            chosen_wire = lossy_slot.first_wire;
        }
    } else {
        // Typed failure reason: an achieved-but-rejected error dominates an
        // achieved-but-rejected ratio, which dominates a pure encode failure.
        KvCodecStatus failure = KvCodecStatus::EncodeFailed;
        bool saw_ratio_fail = false;
        for (const AdaptiveEvalRecord & rec : records) {
            if (rec.status != KvCodecStatus::Ok) {
                if (failure == KvCodecStatus::EncodeFailed) {
                    failure = rec.status;
                }
                continue;
            }
            if (!rec.lossless && rec.rel_error > budget + 1e-12) {
                failure = KvCodecStatus::ErrorBoundNotMet;
                break;
            }
            if (!rec.lossless && rec.ratio + 1e-12 < min_ratio) {
                saw_ratio_fail = true;
            }
        }
        if (failure != KvCodecStatus::ErrorBoundNotMet && saw_ratio_fail) {
            failure = KvCodecStatus::RatioNotImproved;
        }

        if (cfg.fallback_to_ckv2) {
            const KvCodecPolicyConfig fb =
                    make_adaptive_candidate_config(cfg, kAdaptiveCandidateCkv2);
            KvCodecBlockStats fb_stats;
            const KvCodecStatus fs = compress_kv_block_policy(
                    fb, raw, raw_len, tokens, chosen_wire, &fb_stats);
            if (fs == KvCodecStatus::Ok && !chosen_wire.empty()) {
                chosen.index = 0u;
                chosen.bit = kAdaptiveCandidateCkv2;
                chosen.codec = KvCodecPolicy::Ckv2Lossless;
                chosen.status = KvCodecStatus::Ok;
                chosen.lossless = true;
                chosen.feasible = false;
                chosen.wire_bytes = chosen_wire.size();
                chosen.rel_error = 0.0;
                chosen.ratio = raw_wire_ratio(raw_len, chosen_wire.size());
                fallback_used = true;
                fallback_status = failure;
            } else {
                failure = KvCodecStatus::EncodeFailed;
            }
        } else if (cfg.adaptive_fallback_raw) {
            const KvCodecPolicyConfig fb =
                    make_adaptive_candidate_config(cfg, kAdaptiveCandidateRaw);
            KvCodecBlockStats fb_stats;
            const KvCodecStatus fs = compress_kv_block_policy(
                    fb, raw, raw_len, tokens, chosen_wire, &fb_stats);
            if (fs == KvCodecStatus::Ok && !chosen_wire.empty()) {
                chosen.index = 0u;
                chosen.bit = kAdaptiveCandidateRaw;
                chosen.codec = KvCodecPolicy::KvMixedPrecision;
                chosen.status = KvCodecStatus::Ok;
                chosen.lossless = true;
                chosen.feasible = false;
                chosen.wire_bytes = chosen_wire.size();
                chosen.rel_error = 0.0;
                chosen.ratio = raw_wire_ratio(raw_len, chosen_wire.size());
                fallback_used = true;
                fallback_status = failure;
            } else {
                failure = KvCodecStatus::EncodeFailed;
            }
        } else {
            if (out_stats) out_stats->status = failure;
            return failure;
        }
        if (!fallback_used) {
            if (out_stats) out_stats->status = failure;
            return failure;
        }
    }

    out_wire = std::move(chosen_wire);

    // Runner-up: best remaining feasible record by the same ordering.
    AdaptiveEvalRecord runner_up;
    bool has_runner_up = false;
    for (const AdaptiveEvalRecord & rec : records) {
        if (!rec.feasible || rec.index == chosen.index) {
            continue;
        }
        if (!has_runner_up ||
            adaptive_record_better(rec, runner_up,
                                   cfg.adaptive_prefer_quality,
                                   cfg.adaptive_max_ratio)) {
            runner_up = rec;
            has_runner_up = true;
        }
    }

    const uint64_t plan_digest = adaptive_plan_digest(cfg, records);
    if (out_stats) {
        KvCodecBlockStats sel;
        // Re-derive the chosen wire's concrete metadata through restore.
        KvCodecBlockStats dec_stats;
        std::vector<uint8_t> verify;
        const KvCodecStatus vst = restore_kv_block_policy(
                out_wire.data(), out_wire.size(), verify, &dec_stats);
        if (vst == KvCodecStatus::Ok) {
            sel = dec_stats;
        }
        sel.codec = chosen.codec;
        sel.requested_codec = KvCodecPolicy::AdaptiveAuto;
        sel.status = KvCodecStatus::Ok;
        sel.lossless = chosen.lossless;
        sel.tokens = dec_stats.tokens;
        sel.dim = dec_stats.dim;
        sel.raw_bytes = raw_len;
        sel.wire_bytes = out_wire.size();
        sel.compression_ratio = raw_wire_ratio(raw_len, out_wire.size());
        sel.rel_frobenius_error = chosen.rel_error;
        sel.max_abs_error = chosen.max_abs_error;
        sel.max_rel_error = budget;
        sel.fallback_used = fallback_used;
        sel.fallback_status = fallback_status;
        sel.auto_selected = true;
        sel.auto_selected_codec = chosen.codec;
        sel.auto_candidate_index = static_cast<uint8_t>(
                std::min<uint32_t>(chosen.index, 255u));
        sel.auto_candidates_evaluated = evaluated;
        sel.auto_candidates_feasible = feasible;
        sel.auto_plan_digest = plan_digest;
        if (has_runner_up) {
            sel.auto_runner_up_bytes = runner_up.wire_bytes;
            sel.auto_runner_up_rel_error = runner_up.rel_error;
        }
        *out_stats = sel;
    }
    return KvCodecStatus::Ok;
}

} // namespace

const char * kv_codec_status_reason(KvCodecStatus status) {
    switch (status) {
        case KvCodecStatus::Ok:                  return "OK";
        case KvCodecStatus::InvalidArgument:     return "NODATA:invalid-argument";
        case KvCodecStatus::UnsupportedConfig:   return "NODATA:unsupported-config";
        case KvCodecStatus::InsufficientSamples: return "NODATA:insufficient-samples";
        case KvCodecStatus::NonFiniteInput:      return "NODATA:non-finite-input";
        case KvCodecStatus::ErrorBoundNotMet:    return "NODATA:mps-error-bound-not-met";
        case KvCodecStatus::RatioNotImproved:    return "NODATA:mps-ratio-not-improved";
        case KvCodecStatus::MissingTurn:         return "NODATA:missing-turn";
        case KvCodecStatus::MissingPayload:      return "NODATA:missing-payload";
        case KvCodecStatus::MalformedWire:       return "NODATA:malformed-wire";
        case KvCodecStatus::TamperDetected:      return "NODATA:tamper-detected";
        case KvCodecStatus::EncodeFailed:        return "NODATA:encode-failed";
        case KvCodecStatus::RankPolicyNoData:    return "NODATA:rank-policy";
        case KvCodecStatus::ResidualBoundViolated: return "NODATA:residual-bound-violated";
        case KvCodecStatus::MetadataMismatch:    return "NODATA:metadata-mismatch";
    }
    return "NODATA:unknown-status";
}

const char * kv_codec_policy_name(KvCodecPolicy policy) {
    switch (policy) {
        case KvCodecPolicy::Ckv2Lossless:       return "ckv2-lossless";
        case KvCodecPolicy::MpsLowRank:         return "mps-lowrank";
        case KvCodecPolicy::KvErrorCompensated: return "kvec-error-compensated";
        case KvCodecPolicy::KvQuantLadder:      return "kvql-quant-ladder";
        case KvCodecPolicy::AstrSpectralTensor: return "astr-spectral-tensor";
        case KvCodecPolicy::ShardKv:            return "shard-kv";
        case KvCodecPolicy::ComposedStack:      return "composed-stack";
        case KvCodecPolicy::KvRotEntropy:       return "kv-rot-entropy";
        case KvCodecPolicy::KvMixedPrecision:   return "kv-mixed-precision";
        case KvCodecPolicy::AdaptiveAuto:       return "kv-adaptive-auto";
    }
    return "unknown-codec-policy";
}

KvCodecStatus validate_kv_codec_policy(const KvCodecPolicyConfig & cfg) {
    if (cfg.codec != KvCodecPolicy::Ckv2Lossless &&
        cfg.codec != KvCodecPolicy::MpsLowRank &&
        cfg.codec != KvCodecPolicy::KvErrorCompensated &&
        cfg.codec != KvCodecPolicy::KvQuantLadder &&
        cfg.codec != KvCodecPolicy::AstrSpectralTensor &&
        cfg.codec != KvCodecPolicy::ShardKv &&
        cfg.codec != KvCodecPolicy::ComposedStack &&
        cfg.codec != KvCodecPolicy::KvRotEntropy &&
        cfg.codec != KvCodecPolicy::KvMixedPrecision &&
        cfg.codec != KvCodecPolicy::AdaptiveAuto) {
        return KvCodecStatus::UnsupportedConfig;
    }
    if (!std::isfinite(cfg.min_compression_ratio) ||
        cfg.min_compression_ratio < 1.0 ||
        cfg.min_compression_ratio > 1.0e6) {
        return KvCodecStatus::UnsupportedConfig;
    }
    if (cfg.min_tokens == 0u || cfg.min_dim == 0u) {
        return KvCodecStatus::UnsupportedConfig;
    }
    if (cfg.codec == KvCodecPolicy::AdaptiveAuto) {
        if (cfg.adaptive_candidates == 0u ||
            (cfg.adaptive_candidates & ~kAdaptiveCandidateAll) != 0u) {
            return KvCodecStatus::UnsupportedConfig;
        }
        if (!std::isfinite(cfg.max_relative_error) ||
            cfg.max_relative_error < 0.0 || cfg.max_relative_error > 1.0) {
            return KvCodecStatus::UnsupportedConfig;
        }
        if (cfg.adaptive_max_candidates == 0u ||
            cfg.adaptive_max_candidates > kAdaptiveMaxCandidates) {
            return KvCodecStatus::UnsupportedConfig;
        }
        if (!std::isfinite(cfg.adaptive_min_ratio) ||
            cfg.adaptive_min_ratio < 1.0 || cfg.adaptive_min_ratio > 1.0e6) {
            return KvCodecStatus::UnsupportedConfig;
        }
        const double ratio_floor =
                std::max(cfg.min_compression_ratio, cfg.adaptive_min_ratio);
        if (!std::isfinite(cfg.adaptive_max_ratio) ||
            cfg.adaptive_max_ratio < 0.0 ||
            cfg.adaptive_max_ratio > 1.0e6 ||
            (cfg.adaptive_max_ratio > 0.0 &&
             cfg.adaptive_max_ratio < ratio_floor)) {
            return KvCodecStatus::UnsupportedConfig;
        }
        if (cfg.adaptive_max_block_bytes > kMaxKvPolicyBytes ||
            cfg.adaptive_max_search_bytes > kMaxKvPolicyBytes) {
            return KvCodecStatus::UnsupportedConfig;
        }
        // Fail closed on any enabled candidate whose own base config is
        // invalid; the search must never discover that at spill time.
        for (const AdaptiveCandidateSpec & spec : kAdaptiveCandidateSpecs) {
            if ((cfg.adaptive_candidates & spec.bit) == 0u) {
                continue;
            }
            if (validate_kv_codec_policy(
                        make_adaptive_candidate_config(cfg, spec.bit)) !=
                    KvCodecStatus::Ok) {
                return KvCodecStatus::UnsupportedConfig;
            }
        }
        if (cfg.adaptive_fallback_raw &&
            validate_kv_codec_policy(make_adaptive_candidate_config(
                    cfg, kAdaptiveCandidateRaw)) != KvCodecStatus::Ok) {
            return KvCodecStatus::UnsupportedConfig;
        }
    }
    if (cfg.codec == KvCodecPolicy::MpsLowRank) {
        if (!mps::mps_kv_config_valid(cfg.mps)) {
            return KvCodecStatus::UnsupportedConfig;
        }
        if (cfg.rank_adaptive && !mps::mps_rank_policy_config_valid(cfg.rank_policy)) {
            return KvCodecStatus::UnsupportedConfig;
        }
    }
    if (cfg.codec == KvCodecPolicy::KvErrorCompensated) {
        if (!kvec::kv_ec_config_valid(cfg.kvec)) {
            return KvCodecStatus::UnsupportedConfig;
        }
        if (!std::isfinite(cfg.max_relative_error) ||
            cfg.max_relative_error < 0.0 || cfg.max_relative_error > 1.0) {
            return KvCodecStatus::UnsupportedConfig;
        }
    }
    if (cfg.codec == KvCodecPolicy::KvQuantLadder) {
        if (!kvquant::kv_quant_config_valid(cfg.kvquant)) {
            return KvCodecStatus::UnsupportedConfig;
        }
        if (!std::isfinite(cfg.max_relative_error) ||
            cfg.max_relative_error < 0.0 || cfg.max_relative_error > 1.0) {
            return KvCodecStatus::UnsupportedConfig;
        }
    }
    if (cfg.codec == KvCodecPolicy::AstrSpectralTensor) {
        if (!astr::astr_config_valid(cfg.astr)) {
            return KvCodecStatus::UnsupportedConfig;
        }
        if (!std::isfinite(cfg.max_relative_error) ||
            cfg.max_relative_error < 0.0 || cfg.max_relative_error > 1.0) {
            return KvCodecStatus::UnsupportedConfig;
        }
    }
    if (cfg.codec == KvCodecPolicy::ShardKv) {
        if (!shardkv::shard_kv_config_valid(cfg.shardkv)) {
            return KvCodecStatus::UnsupportedConfig;
        }
        if (!std::isfinite(cfg.max_relative_error) ||
            cfg.max_relative_error < 0.0 || cfg.max_relative_error > 1.0) {
            return KvCodecStatus::UnsupportedConfig;
        }
    }
    if (cfg.codec == KvCodecPolicy::ComposedStack) {
        std::string why;
        if (!kvstack::stack_config_valid(cfg.stack, &why)) {
            return KvCodecStatus::UnsupportedConfig;
        }
        if (!std::isfinite(cfg.max_relative_error) ||
            cfg.max_relative_error < 0.0 || cfg.max_relative_error > 1.0) {
            return KvCodecStatus::UnsupportedConfig;
        }
        // Cross-check the seam error budget against the stack config so an
        // impossible/NaN pair fails closed at configure time.
        const double budget =
                std::min(cfg.stack.max_rel_error, cfg.max_relative_error);
        if (!std::isfinite(budget) || budget < 0.0 || budget > 1.0) {
            return KvCodecStatus::UnsupportedConfig;
        }
    }
    if (cfg.codec == KvCodecPolicy::KvRotEntropy) {
        if (!kvrotent::kv_rot_config_valid(cfg.kvrot)) {
            return KvCodecStatus::UnsupportedConfig;
        }
        if (!std::isfinite(cfg.max_relative_error) ||
            cfg.max_relative_error < 0.0 || cfg.max_relative_error > 1.0) {
            return KvCodecStatus::UnsupportedConfig;
        }
        const double budget = std::min(cfg.kvrot.target_rel_error,
                                       cfg.max_relative_error);
        if (!std::isfinite(budget) || budget < 0.0 || budget > 1.0) {
            return KvCodecStatus::UnsupportedConfig;
        }
    }
    if (cfg.codec == KvCodecPolicy::KvMixedPrecision) {
        std::string why;
        if (!kvmp::kv_mp_config_valid(cfg.kvmp, &why)) {
            return KvCodecStatus::UnsupportedConfig;
        }
        if (!std::isfinite(cfg.max_relative_error) ||
            cfg.max_relative_error < 0.0 || cfg.max_relative_error > 1.0) {
            return KvCodecStatus::UnsupportedConfig;
        }
        const double budget = std::min(cfg.kvmp.max_rel_error,
                                       cfg.max_relative_error);
        if (!std::isfinite(budget) || budget < 0.0 || budget > 1.0) {
            return KvCodecStatus::UnsupportedConfig;
        }
    }
    if ((cfg.codec == KvCodecPolicy::AstrSpectralTensor ||
         cfg.codec == KvCodecPolicy::ShardKv) && !cfg.salience.empty()) {
        if (cfg.salience.size() > static_cast<size_t>(
                    std::numeric_limits<uint32_t>::max())) {
            return KvCodecStatus::UnsupportedConfig;
        }
        for (float w : cfg.salience) {
            if (!std::isfinite(w) || !(w > 0.0f)) {
                return KvCodecStatus::UnsupportedConfig;
            }
        }
    }
    return KvCodecStatus::Ok;
}

KvCodecStatus compress_kv_block_policy(
        const KvCodecPolicyConfig & cfg,
        const uint8_t              * raw,
        size_t                       raw_len,
        uint32_t                     tokens,
        std::vector<uint8_t>       & out_wire,
        KvCodecBlockStats          * out_stats) {
    out_wire.clear();
    reset_block_stats(out_stats, cfg.codec);

    KvCodecStatus status = validate_kv_codec_policy(cfg);
    if (status != KvCodecStatus::Ok) {
        if (out_stats) out_stats->status = status;
        return status;
    }
    if (!raw || raw_len == 0u) {
        status = KvCodecStatus::InsufficientSamples;
        if (out_stats) out_stats->status = status;
        return status;
    }
    if (raw_len > kMaxKvPolicyBytes) {
        status = KvCodecStatus::UnsupportedConfig;
        if (out_stats) out_stats->status = status;
        return status;
    }

    if (cfg.codec == KvCodecPolicy::Ckv2Lossless) {
        std::vector<uint8_t> wire;
        uint32_t flags = 0u;
        double ratio = 0.0;
        const int32_t rc = cyber_llama::kv::ckv2_compress_bytes(
                raw, raw_len, wire, &flags, &ratio);
        if (rc != 0 || wire.empty()) {
            out_wire.clear();
            status = KvCodecStatus::EncodeFailed;
            if (out_stats) out_stats->status = status;
            return status;
        }
        out_wire.swap(wire);
        if (out_stats) {
            out_stats->status = KvCodecStatus::Ok;
            out_stats->codec = KvCodecPolicy::Ckv2Lossless;
            out_stats->raw_bytes = raw_len;
            out_stats->wire_bytes = out_wire.size();
            out_stats->compression_ratio = raw_wire_ratio(raw_len, out_wire.size());
            out_stats->lossless = true;
        }
        return KvCodecStatus::Ok;
    }

    if (cfg.codec == KvCodecPolicy::AdaptiveAuto) {
        return adaptive_auto_compress(
                cfg, raw, raw_len, tokens, out_wire, out_stats);
    }

    if (cfg.codec == KvCodecPolicy::KvErrorCompensated ||
        cfg.codec == KvCodecPolicy::KvQuantLadder) {
        std::vector<float> block;
        uint32_t dim = 0u;
        const KvCodecStatus prep = prepare_float_block(
                raw, raw_len, tokens, cfg.min_tokens, cfg.min_dim, block, dim);
        if (prep != KvCodecStatus::Ok) {
            if (out_stats) out_stats->status = prep;
            return prep;
        }
        const size_t elems = block.size();
        std::vector<uint8_t> wire;
        KvCodecStatus fail_status = KvCodecStatus::Ok;
        KvCodecBlockStats stats_ok;

        if (cfg.codec == KvCodecPolicy::KvErrorCompensated) {
            kvec::KvEcStats ec_stats{};
            kvec::KvEcStatus ers = kvec::KvEcStatus::Ok;
            if (cfg.kvec_streaming) {
                kvec::KvEcStreamEncoder enc;
                ers = enc.init(cfg.kvec);
                const size_t chunk = std::max<size_t>(1u, cfg.kvec.block_size);
                if (ers == kvec::KvEcStatus::Ok) {
                    for (size_t off = 0u; off < elems; off += chunk) {
                        const size_t n = std::min(chunk, elems - off);
                        ers = enc.push_block(block.data() + off, n);
                        if (ers != kvec::KvEcStatus::Ok) {
                            break;
                        }
                    }
                }
                if (ers == kvec::KvEcStatus::Ok) {
                    ers = enc.finish(wire, &ec_stats);
                }
            } else {
                ers = kvec::kv_ec_encode(
                        block.data(), elems, cfg.kvec, wire, &ec_stats);
            }

            if (ers != kvec::KvEcStatus::Ok) {
                fail_status = map_kvec_status(ers, false);
            } else if (wire.empty()) {
                fail_status = KvCodecStatus::EncodeFailed;
            } else {
                if (cfg.kvec_streaming) {
                    // The streaming finish() path does not compute reference
                    // error stats; measure against a verified decode.
                    std::vector<float> recon;
                    const kvec::KvEcStatus drs = kvec::kv_ec_decode(
                            wire.data(), wire.size(), recon, nullptr);
                    if (drs != kvec::KvEcStatus::Ok || recon.size() != elems) {
                        fail_status = (drs == kvec::KvEcStatus::Ok)
                                ? KvCodecStatus::MalformedWire
                                : map_kvec_status(drs, true);
                    } else {
                        ec_stats.rel_frobenius_error =
                                relative_frobenius_error(block, recon);
                        ec_stats.max_abs_error = max_abs_diff(block, recon);
                    }
                }
                if (fail_status == KvCodecStatus::Ok) {
                    if (!ec_stats.residual_bound_satisfied) {
                        fail_status = KvCodecStatus::ResidualBoundViolated;
                    } else if (!ec_stats.raw) {
                        if (!std::isfinite(ec_stats.rel_frobenius_error) ||
                            ec_stats.rel_frobenius_error >
                                    cfg.max_relative_error + 1e-12) {
                            fail_status = KvCodecStatus::ErrorBoundNotMet;
                        } else if (raw_wire_ratio(raw_len, wire.size()) <
                                   cfg.min_compression_ratio) {
                            fail_status = KvCodecStatus::RatioNotImproved;
                        }
                    }
                }
                if (fail_status == KvCodecStatus::Ok) {
                    stats_ok.codec = KvCodecPolicy::KvErrorCompensated;
                    stats_ok.tokens = tokens;
                    stats_ok.dim = dim;
                    stats_ok.blocks = ec_stats.blocks;
                    stats_ok.bits_used = ec_stats.bits_used;
                    stats_ok.rotated = false;
                    stats_ok.residual_bound_satisfied =
                            ec_stats.residual_bound_satisfied;
                    stats_ok.rel_frobenius_error =
                            ec_stats.rel_frobenius_error;
                    stats_ok.max_rel_error = cfg.max_relative_error;
                    stats_ok.max_abs_error = ec_stats.max_abs_error;
                    stats_ok.max_abs_residual = ec_stats.max_abs_residual;
                    stats_ok.cumulative_error = ec_stats.cumulative_error;
                    stats_ok.cumulative_error_bound =
                            ec_stats.cumulative_error_bound;
                    stats_ok.lossless = ec_stats.raw;
                }
            }
        } else {
            kvquant::KvQuantStats q_stats{};
            const kvquant::KvQuantStatus qrs = kvquant::kv_quant_encode(
                    block.data(), elems, cfg.kvquant, wire, &q_stats);
            if (qrs != kvquant::KvQuantStatus::Ok) {
                fail_status = map_kvquant_status(qrs, false);
            } else if (wire.empty()) {
                fail_status = KvCodecStatus::EncodeFailed;
            } else if (!q_stats.lossless) {
                if (!std::isfinite(q_stats.rel_frobenius_error) ||
                    q_stats.rel_frobenius_error >
                            cfg.max_relative_error + 1e-12) {
                    fail_status = KvCodecStatus::ErrorBoundNotMet;
                } else if (raw_wire_ratio(raw_len, wire.size()) <
                           cfg.min_compression_ratio) {
                    fail_status = KvCodecStatus::RatioNotImproved;
                }
            }
            if (fail_status == KvCodecStatus::Ok) {
                stats_ok.codec = KvCodecPolicy::KvQuantLadder;
                stats_ok.tokens = tokens;
                stats_ok.dim = dim;
                stats_ok.blocks = q_stats.blocks;
                stats_ok.bits_used = q_stats.bits_used;
                stats_ok.rotated = q_stats.rotated;
                stats_ok.residual_bound_satisfied = true;
                stats_ok.rel_frobenius_error = q_stats.rel_frobenius_error;
                stats_ok.max_rel_error = cfg.max_relative_error;
                stats_ok.max_abs_error = q_stats.max_abs_error;
                stats_ok.lossless = q_stats.lossless;
            }
        }

        if (fail_status == KvCodecStatus::Ok) {
            out_wire.swap(wire);
            if (out_stats) {
                *out_stats = stats_ok;
                out_stats->requested_codec = cfg.codec;
                out_stats->status = KvCodecStatus::Ok;
                out_stats->raw_bytes = raw_len;
                out_stats->wire_bytes = out_wire.size();
                out_stats->compression_ratio =
                        raw_wire_ratio(raw_len, out_wire.size());
            }
            return KvCodecStatus::Ok;
        }

        out_wire.clear();
        if (cfg.fallback_to_ckv2) {
            std::vector<uint8_t> ckv_wire;
            uint32_t flags = 0u;
            double ratio = 0.0;
            const int32_t crc = cyber_llama::kv::ckv2_compress_bytes(
                    raw, raw_len, ckv_wire, &flags, &ratio);
            if (crc == 0 && !ckv_wire.empty()) {
                out_wire.swap(ckv_wire);
                if (out_stats) {
                    out_stats->status = KvCodecStatus::Ok;
                    out_stats->codec = KvCodecPolicy::Ckv2Lossless;
                    out_stats->fallback_used = true;
                    out_stats->fallback_status = fail_status;
                    out_stats->tokens = tokens;
                    out_stats->dim = dim;
                    out_stats->raw_bytes = raw_len;
                    out_stats->wire_bytes = out_wire.size();
                    out_stats->compression_ratio =
                            raw_wire_ratio(raw_len, out_wire.size());
                    out_stats->lossless = true;
                }
                return KvCodecStatus::Ok;
            }
            fail_status = KvCodecStatus::EncodeFailed;
        }
        if (out_stats) out_stats->status = fail_status;
        return fail_status;
    }

    if (cfg.codec == KvCodecPolicy::AstrSpectralTensor ||
        cfg.codec == KvCodecPolicy::ShardKv) {
        std::vector<float> block;
        uint32_t dim = 0u;
        const KvCodecStatus prep = prepare_float_block(
                raw, raw_len, tokens, cfg.min_tokens, cfg.min_dim, block, dim);
        if (prep != KvCodecStatus::Ok) {
            if (out_stats) out_stats->status = prep;
            return prep;
        }
        if (!cfg.salience.empty() &&
            cfg.salience.size() != static_cast<size_t>(tokens)) {
            status = KvCodecStatus::InvalidArgument;
            if (out_stats) out_stats->status = status;
            return status;
        }
        const float * weights = cfg.salience.empty() ? nullptr
                                                      : cfg.salience.data();
        const size_t elems = block.size();
        std::vector<uint8_t> wire;
        KvCodecStatus fail_status = KvCodecStatus::Ok;
        KvCodecBlockStats stats_ok;

        if (cfg.codec == KvCodecPolicy::AstrSpectralTensor) {
            astr::AstrConfig acfg = cfg.astr;
            if (acfg.enforce_error_budget) {
                acfg.max_rel_error =
                        std::min(acfg.max_rel_error, cfg.max_relative_error);
            }
            astr::AstrStats astats{};
            const int32_t rc = astr::astr_kv_compress(
                    block.data(), tokens, dim, weights, acfg, wire, &astats);
            if (rc != 0) {
                fail_status = map_astr_status(
                        static_cast<astr::AstrStatus>(rc), false);
            } else if (wire.empty()) {
                fail_status = KvCodecStatus::EncodeFailed;
            } else if (astats.tokens != tokens || astats.dim != dim) {
                fail_status = KvCodecStatus::MetadataMismatch;
            } else if (!astats.lossless) {
                std::vector<float> recon;
                uint32_t rt = 0u;
                uint32_t rd = 0u;
                const int32_t drc = astr::astr_kv_decompress(
                        wire.data(), wire.size(), recon, &rt, &rd, nullptr);
                if (drc != 0 || rt != tokens || rd != dim ||
                    recon.size() != elems) {
                    fail_status = (drc != 0)
                            ? map_astr_status(
                                    static_cast<astr::AstrStatus>(drc), true)
                            : KvCodecStatus::MalformedWire;
                } else {
                    const double seam_err =
                            relative_frobenius_error(block, recon);
                    const double seam_max_abs = max_abs_diff(block, recon);
                    if (!astats.bound_ok ||
                        !std::isfinite(astats.unweighted_rel_frobenius_error) ||
                        !std::isfinite(seam_err) ||
                        seam_err > cfg.max_relative_error + 1e-12) {
                        fail_status = KvCodecStatus::ErrorBoundNotMet;
                    } else if (raw_wire_ratio(raw_len, wire.size()) <
                               cfg.min_compression_ratio) {
                        fail_status = KvCodecStatus::RatioNotImproved;
                    } else {
                        stats_ok.rel_frobenius_error = seam_err;
                        stats_ok.max_abs_error = seam_max_abs;
                    }
                }
            }
            if (fail_status == KvCodecStatus::Ok && astats.lossless &&
                astats.fallback_reason != astr::AstrFallbackReason::None &&
                astats.fallback_reason !=
                        astr::AstrFallbackReason::ForcedLossless &&
                cfg.fallback_to_ckv2) {
                // Explicit CKV2 preference wins over a codec-internal raw
                // fallback, mirroring the MPS arm.
                fail_status = KvCodecStatus::ErrorBoundNotMet;
            }
            if (fail_status == KvCodecStatus::Ok) {
                const uint32_t bsz = astats.block_size;
                uint64_t block_count = 0u;
                if (!astats.lossless && bsz > 0u) {
                    const uint64_t per_row =
                            (static_cast<uint64_t>(dim) + bsz - 1u) / bsz;
                    block_count = static_cast<uint64_t>(tokens) * per_row;
                    if (block_count > std::numeric_limits<uint32_t>::max()) {
                        block_count = std::numeric_limits<uint32_t>::max();
                    }
                }
                stats_ok.codec = KvCodecPolicy::AstrSpectralTensor;
                stats_ok.tokens = tokens;
                stats_ok.dim = dim;
                stats_ok.rank_used = astats.rank_used;
                stats_ok.blocks = static_cast<uint32_t>(block_count);
                stats_ok.block_size_used = bsz;
                stats_ok.bits_used = astats.bits_used;
                stats_ok.rotated = astats.spectral_used;
                stats_ok.residual_bound_satisfied =
                        astats.lossless || astats.bound_ok;
                stats_ok.max_rel_error = cfg.max_relative_error;
                stats_ok.lossless = astats.lossless;
                stats_ok.codec_fallback_used =
                        astats.lossless &&
                        astats.fallback_reason != astr::AstrFallbackReason::None;
                stats_ok.codec_fallback_reason =
                        static_cast<uint8_t>(astats.fallback_reason);
                if (astats.lossless) {
                    stats_ok.rel_frobenius_error = 0.0;
                    stats_ok.max_abs_error = 0.0;
                }
            }
        } else {
            shardkv::ShardKvConfig scfg = cfg.shardkv;
            scfg.max_rel_error =
                    std::min(scfg.max_rel_error, cfg.max_relative_error);
            shardkv::ShardKvStats sstats{};
            const shardkv::ShardKvStatus srs = shardkv::shard_kv_encode(
                    block.data(), tokens, dim, weights, scfg, wire, &sstats);
            if (srs != shardkv::ShardKvStatus::Ok) {
                fail_status = map_shard_status(srs, false);
            } else if (wire.empty()) {
                fail_status = KvCodecStatus::EncodeFailed;
            } else if (sstats.tokens != tokens || sstats.dim != dim) {
                fail_status = KvCodecStatus::MetadataMismatch;
            } else if (!sstats.lossless) {
                if (!std::isfinite(sstats.rel_frobenius_error) ||
                    sstats.rel_frobenius_error >
                            cfg.max_relative_error + 1e-12) {
                    fail_status = KvCodecStatus::ErrorBoundNotMet;
                } else if (raw_wire_ratio(raw_len, wire.size()) <
                           cfg.min_compression_ratio) {
                    fail_status = KvCodecStatus::RatioNotImproved;
                }
            }
            if (fail_status == KvCodecStatus::Ok && sstats.lossless &&
                sstats.fallback_used && cfg.fallback_to_ckv2) {
                fail_status = KvCodecStatus::ErrorBoundNotMet;
            }
            if (fail_status == KvCodecStatus::Ok) {
                stats_ok.codec = KvCodecPolicy::ShardKv;
                stats_ok.tokens = tokens;
                stats_ok.dim = dim;
                stats_ok.rank_used = sstats.rank;
                stats_ok.blocks = sstats.group_count;
                stats_ok.block_size_used = sstats.lossless ? 0u : scfg.group_size;
                stats_ok.bits_used = static_cast<uint8_t>(
                        std::min<uint32_t>(sstats.max_group_bits_used, 255u));
                stats_ok.rotated = sstats.rotated;
                stats_ok.qjl_projections = sstats.qjl_enabled
                        ? scfg.qjl_projections : 0u;
                stats_ok.residual_bound_satisfied = true;
                stats_ok.rel_frobenius_error = sstats.rel_frobenius_error;
                stats_ok.max_rel_error = cfg.max_relative_error;
                stats_ok.max_abs_error = sstats.max_abs_error;
                stats_ok.lossless = sstats.lossless;
                stats_ok.codec_fallback_used =
                        sstats.lossless && sstats.fallback_used;
                stats_ok.codec_fallback_reason =
                        sstats.fallback_used ? 1u : 0u;
            }
        }

        if (fail_status == KvCodecStatus::Ok) {
            out_wire.swap(wire);
            if (out_stats) {
                *out_stats = stats_ok;
                out_stats->requested_codec = cfg.codec;
                out_stats->status = KvCodecStatus::Ok;
                out_stats->raw_bytes = raw_len;
                out_stats->wire_bytes = out_wire.size();
                out_stats->compression_ratio =
                        raw_wire_ratio(raw_len, out_wire.size());
            }
            return KvCodecStatus::Ok;
        }

        out_wire.clear();
        if (cfg.fallback_to_ckv2) {
            std::vector<uint8_t> ckv_wire;
            uint32_t flags = 0u;
            double ratio = 0.0;
            const int32_t crc = cyber_llama::kv::ckv2_compress_bytes(
                    raw, raw_len, ckv_wire, &flags, &ratio);
            if (crc == 0 && !ckv_wire.empty()) {
                out_wire.swap(ckv_wire);
                if (out_stats) {
                    out_stats->status = KvCodecStatus::Ok;
                    out_stats->codec = KvCodecPolicy::Ckv2Lossless;
                    out_stats->fallback_used = true;
                    out_stats->fallback_status = fail_status;
                    out_stats->tokens = tokens;
                    out_stats->dim = dim;
                    out_stats->raw_bytes = raw_len;
                    out_stats->wire_bytes = out_wire.size();
                    out_stats->compression_ratio =
                            raw_wire_ratio(raw_len, out_wire.size());
                    out_stats->lossless = true;
                }
                return KvCodecStatus::Ok;
            }
            fail_status = KvCodecStatus::EncodeFailed;
        }
        if (out_stats) out_stats->status = fail_status;
        return fail_status;
    }

    if (cfg.codec == KvCodecPolicy::ComposedStack) {
        std::vector<float> block;
        uint32_t dim = 0u;
        const KvCodecStatus prep = prepare_float_block(
                raw, raw_len, tokens, cfg.min_tokens, cfg.min_dim, block, dim);
        if (prep != KvCodecStatus::Ok) {
            if (out_stats) out_stats->status = prep;
            return prep;
        }
        kvstack::StackConfig scfg = cfg.stack;
        scfg.max_rel_error =
                std::min(scfg.max_rel_error, cfg.max_relative_error);
        const double effective_budget = scfg.max_rel_error;
        std::vector<uint8_t> wire;
        kvstack::StackStats sstats;
        KvCodecStatus fail_status = KvCodecStatus::Ok;
        const kvstack::StackStatus srs = kvstack::kv_stack_compress(
                block.data(), tokens, dim, scfg, wire, &sstats);
        if (srs != kvstack::StackStatus::Ok) {
            fail_status = map_stack_status(srs, false);
        } else if (wire.empty()) {
            fail_status = KvCodecStatus::EncodeFailed;
        } else if (sstats.heads != 1u || sstats.tokens != tokens ||
                   sstats.dim != dim || sstats.raw_bytes != raw_len ||
                   sstats.wire_bytes != wire.size()) {
            fail_status = KvCodecStatus::MetadataMismatch;
        } else if (!std::isfinite(sstats.rel_frobenius_error) ||
                   sstats.rel_frobenius_error < 0.0) {
            fail_status = KvCodecStatus::MetadataMismatch;
        } else if (!sstats.lossless) {
            if (!sstats.error_measured ||
                sstats.rel_frobenius_error > effective_budget + 1e-12) {
                fail_status = KvCodecStatus::ErrorBoundNotMet;
            } else if (raw_wire_ratio(raw_len, wire.size()) <
                       cfg.min_compression_ratio) {
                fail_status = KvCodecStatus::RatioNotImproved;
            }
        }
        if (fail_status == KvCodecStatus::Ok && sstats.lossless &&
            sstats.fallback_used &&
            sstats.fallback_reason != "forced-lossless" &&
            cfg.fallback_to_ckv2) {
            // Explicit CKV2 preference wins over the stack's raw lossless
            // fallback, mirroring the ASTR/SHARD arms.
            fail_status = KvCodecStatus::ErrorBoundNotMet;
        }
        if (fail_status == KvCodecStatus::Ok) {
            KvCodecBlockStats stats_ok;
            stats_ok.codec = KvCodecPolicy::ComposedStack;
            stats_ok.tokens = tokens;
            stats_ok.dim = dim;
            stats_ok.rank_used = sstats.rank;
            stats_ok.blocks = 0u;
            stats_ok.block_size_used = sstats.block_size;
            stats_ok.bits_used = sstats.bits;
            stats_ok.rotated = false;
            stats_ok.residual_bound_satisfied = true;
            stats_ok.rel_frobenius_error =
                    sstats.lossless ? 0.0 : sstats.rel_frobenius_error;
            stats_ok.max_rel_error = effective_budget;
            stats_ok.max_abs_error =
                    sstats.lossless ? 0.0 : sstats.max_abs_error;
            stats_ok.lossless = sstats.lossless;
            stats_ok.codec_fallback_used = sstats.fallback_used;
            stats_ok.codec_fallback_reason = sstats.fallback_used ? 1u : 0u;
            stats_ok.stack_top_codec = static_cast<uint8_t>(sstats.top_codec);
            stats_ok.stack_front_stage =
                    static_cast<uint8_t>(sstats.front_stage);
            stats_ok.stack_mid_stage = static_cast<uint8_t>(sstats.mid_stage);
            stats_ok.stack_back_stage = static_cast<uint8_t>(sstats.back_stage);
            stats_ok.stack_residual_tag = sstats.residual_tag;
            stats_ok.stack_plan_digest = sstats.plan_digest;
            stats_ok.stack_candidates_evaluated = sstats.candidates_evaluated;
            stats_ok.stack_candidates_feasible = sstats.candidates_feasible;
            stats_ok.stack_wire_entropy_wrapped = sstats.wire_entropy_wrapped;
            stats_ok.stack_head_shared = sstats.head_shared;
            stats_ok.stack_outlier_split = sstats.outlier_split;
            stats_ok.stack_entropy_stage_used = sstats.entropy_stage_used;
            out_wire.swap(wire);
            if (out_stats) {
                *out_stats = stats_ok;
                out_stats->requested_codec = cfg.codec;
                out_stats->status = KvCodecStatus::Ok;
                out_stats->raw_bytes = raw_len;
                out_stats->wire_bytes = out_wire.size();
                out_stats->compression_ratio =
                        raw_wire_ratio(raw_len, out_wire.size());
            }
            return KvCodecStatus::Ok;
        }

        out_wire.clear();
        if (cfg.fallback_to_ckv2) {
            std::vector<uint8_t> ckv_wire;
            uint32_t flags = 0u;
            double ratio = 0.0;
            const int32_t crc = cyber_llama::kv::ckv2_compress_bytes(
                    raw, raw_len, ckv_wire, &flags, &ratio);
            if (crc == 0 && !ckv_wire.empty()) {
                out_wire.swap(ckv_wire);
                if (out_stats) {
                    out_stats->status = KvCodecStatus::Ok;
                    out_stats->codec = KvCodecPolicy::Ckv2Lossless;
                    out_stats->fallback_used = true;
                    out_stats->fallback_status = fail_status;
                    out_stats->tokens = tokens;
                    out_stats->dim = dim;
                    out_stats->raw_bytes = raw_len;
                    out_stats->wire_bytes = out_wire.size();
                    out_stats->compression_ratio =
                            raw_wire_ratio(raw_len, out_wire.size());
                    out_stats->lossless = true;
                }
                return KvCodecStatus::Ok;
            }
            fail_status = KvCodecStatus::EncodeFailed;
        }
        if (out_stats) out_stats->status = fail_status;
        return fail_status;
    }

    if (cfg.codec == KvCodecPolicy::KvRotEntropy) {
        std::vector<float> block;
        uint32_t dim = 0u;
        const KvCodecStatus prep = prepare_float_block(
                raw, raw_len, tokens, cfg.min_tokens, cfg.min_dim, block, dim);
        if (prep != KvCodecStatus::Ok) {
            if (out_stats) out_stats->status = prep;
            return prep;
        }
        kvrotent::KvRotConfig rcfg = cfg.kvrot;
        const bool adaptive =
                rcfg.bit_mode == kvrotent::KvRotBitMode::Adaptive;
        rcfg.target_rel_error =
                std::min(rcfg.target_rel_error, cfg.max_relative_error);
        const double effective_budget =
                adaptive ? rcfg.target_rel_error : cfg.max_relative_error;
        if (!std::isfinite(effective_budget) ||
            effective_budget < 0.0 || effective_budget > 1.0) {
            if (out_stats) out_stats->status = KvCodecStatus::UnsupportedConfig;
            return KvCodecStatus::UnsupportedConfig;
        }
        const size_t elems = block.size();
        std::vector<uint8_t> wire;
        kvrotent::KvRotStats rstats{};
        KvCodecStatus fail_status = KvCodecStatus::Ok;
        double seam_err = 0.0;
        double seam_max_abs = 0.0;
        const kvrotent::KvRotStatus rrs = kvrotent::kv_rot_encode(
                block.data(), tokens, dim, rcfg, wire, &rstats);
        if (rrs != kvrotent::KvRotStatus::Ok) {
            fail_status = map_kvrot_status(rrs, false);
        } else if (wire.empty()) {
            fail_status = KvCodecStatus::EncodeFailed;
        } else if (rstats.rows != tokens || rstats.width != dim ||
                   rstats.raw_bytes != static_cast<uint64_t>(raw_len) ||
                   rstats.wire_bytes != static_cast<uint64_t>(wire.size())) {
            fail_status = KvCodecStatus::MetadataMismatch;
        }
        if (fail_status == KvCodecStatus::Ok && !rstats.lossless) {
            std::vector<float> recon;
            uint32_t orows = 0u;
            uint32_t owidth = 0u;
            kvrotent::KvRotStats dstats{};
            const kvrotent::KvRotStatus drs = kvrotent::kv_rot_decode(
                    wire.data(), wire.size(), recon, &orows, &owidth, &dstats);
            if (drs != kvrotent::KvRotStatus::Ok) {
                fail_status = map_kvrot_status(drs, true);
            } else if (orows != tokens || owidth != dim ||
                       recon.size() != elems ||
                       dstats.rows != tokens || dstats.width != dim ||
                       dstats.total_blocks != rstats.total_blocks ||
                       dstats.lossless != rstats.lossless) {
                fail_status = KvCodecStatus::MalformedWire;
            } else {
                bool finite = true;
                for (float v : recon) {
                    if (!std::isfinite(v)) {
                        finite = false;
                        break;
                    }
                }
                seam_err = relative_frobenius_error(block, recon);
                seam_max_abs = max_abs_diff(block, recon);
                if (!finite ||
                    !std::isfinite(rstats.rel_frobenius_error) ||
                    !std::isfinite(seam_err) ||
                    !std::isfinite(seam_max_abs) ||
                    rstats.rel_frobenius_error > effective_budget + 1e-12 ||
                    seam_err > effective_budget + 1e-12) {
                    fail_status = KvCodecStatus::ErrorBoundNotMet;
                } else if (raw_wire_ratio(raw_len, wire.size()) <
                           cfg.min_compression_ratio) {
                    fail_status = KvCodecStatus::RatioNotImproved;
                }
            }
        }
        if (fail_status == KvCodecStatus::Ok && rstats.lossless &&
            rstats.raw_fallback_used && !cfg.kvrot.lossless_raw &&
            cfg.fallback_to_ckv2) {
            // Explicit CKV2 preference wins over the codec's raw fallback;
            // the caller-selected lossless_raw lane itself is not a fallback.
            fail_status = KvCodecStatus::ErrorBoundNotMet;
        }
        if (fail_status == KvCodecStatus::Ok) {
            KvCodecBlockStats stats_ok;
            stats_ok.codec = KvCodecPolicy::KvRotEntropy;
            stats_ok.tokens = tokens;
            stats_ok.dim = dim;
            stats_ok.rank_used = 0u;
            stats_ok.blocks = rstats.total_blocks;
            stats_ok.block_size_used = rstats.block_size;
            stats_ok.bits_used = static_cast<uint8_t>(
                    std::min<uint32_t>(rstats.bits_used_max, 255u));
            stats_ok.bits_used_min = static_cast<uint8_t>(
                    std::min<uint32_t>(rstats.bits_used_min, 255u));
            stats_ok.rotated = rstats.rotated;
            stats_ok.residual_bound_satisfied = true;
            stats_ok.rel_frobenius_error =
                    rstats.lossless ? 0.0 : seam_err;
            stats_ok.max_rel_error = effective_budget;
            stats_ok.max_abs_error =
                    rstats.lossless ? 0.0 : seam_max_abs;
            stats_ok.lossless = rstats.lossless;
            stats_ok.codec_fallback_used =
                    rstats.lossless && rstats.raw_fallback_used;
            stats_ok.codec_fallback_reason =
                    stats_ok.codec_fallback_used ? 1u : 0u;
            stats_ok.entropy_used = rstats.entropy_used;
            stats_ok.outlier_used = rstats.outlier_used;
            stats_ok.outlier_blocks = rstats.outlier_blocks;
            stats_ok.entropy_rows = rstats.entropy_rows;
            stats_ok.rle_rows = rstats.rle_rows;
            stats_ok.huffman_rows = rstats.huffman_rows;
            stats_ok.raw_rows = rstats.raw_rows;
            stats_ok.meta_bytes = rstats.metadata_bytes;
            stats_ok.payload_bytes = rstats.payload_bytes;
            out_wire.swap(wire);
            if (out_stats) {
                *out_stats = stats_ok;
                out_stats->requested_codec = cfg.codec;
                out_stats->status = KvCodecStatus::Ok;
                out_stats->raw_bytes = raw_len;
                out_stats->wire_bytes = out_wire.size();
                out_stats->compression_ratio =
                        raw_wire_ratio(raw_len, out_wire.size());
            }
            return KvCodecStatus::Ok;
        }

        out_wire.clear();
        if (cfg.fallback_to_ckv2) {
            std::vector<uint8_t> ckv_wire;
            uint32_t flags = 0u;
            double ratio = 0.0;
            const int32_t crc = cyber_llama::kv::ckv2_compress_bytes(
                    raw, raw_len, ckv_wire, &flags, &ratio);
            if (crc == 0 && !ckv_wire.empty()) {
                out_wire.swap(ckv_wire);
                if (out_stats) {
                    out_stats->status = KvCodecStatus::Ok;
                    out_stats->codec = KvCodecPolicy::Ckv2Lossless;
                    out_stats->fallback_used = true;
                    out_stats->fallback_status = fail_status;
                    out_stats->tokens = tokens;
                    out_stats->dim = dim;
                    out_stats->raw_bytes = raw_len;
                    out_stats->wire_bytes = out_wire.size();
                    out_stats->compression_ratio =
                            raw_wire_ratio(raw_len, out_wire.size());
                    out_stats->lossless = true;
                }
                return KvCodecStatus::Ok;
            }
            fail_status = KvCodecStatus::EncodeFailed;
        }
        if (out_stats) out_stats->status = fail_status;
        return fail_status;
    }

    if (cfg.codec == KvCodecPolicy::KvMixedPrecision) {
        std::vector<float> block;
        uint32_t dim = 0u;
        const KvCodecStatus prep = prepare_float_block(
                raw, raw_len, tokens, cfg.min_tokens, cfg.min_dim, block, dim);
        if (prep != KvCodecStatus::Ok) {
            if (out_stats) out_stats->status = prep;
            return prep;
        }
        kvmp::KvMpConfig mcfg = cfg.kvmp;
        // The seam block contract is tokens x dim row-major; map it onto the
        // mixed-precision codec geometry so restore recovers tokens/dim from
        // the validated KVMP header without side metadata.
        mcfg.row_width = dim;
        mcfg.max_rel_error =
                std::min(mcfg.max_rel_error, cfg.max_relative_error);
        const double effective_budget = mcfg.max_rel_error;
        if (!std::isfinite(effective_budget) ||
            effective_budget < 0.0 || effective_budget > 1.0 ||
            !kvmp::kv_mp_config_valid(mcfg)) {
            if (out_stats) out_stats->status = KvCodecStatus::UnsupportedConfig;
            return KvCodecStatus::UnsupportedConfig;
        }
        const size_t elems = block.size();
        std::vector<uint8_t> wire;
        kvmp::KvMpStats mstats{};
        KvCodecStatus fail_status = KvCodecStatus::Ok;
        double seam_err = 0.0;
        double seam_max_abs = 0.0;
        const kvmp::KvMpStatus mrs = kvmp::kv_mp_encode(
                block.data(), elems, mcfg, wire, &mstats);
        if (mrs != kvmp::KvMpStatus::Ok) {
            fail_status = map_kvmp_status(mrs, false);
        } else if (wire.empty()) {
            fail_status = KvCodecStatus::EncodeFailed;
        } else if (mstats.elements != elems ||
                   mstats.raw_bytes != static_cast<uint64_t>(raw_len) ||
                   mstats.wire_bytes != static_cast<uint64_t>(wire.size()) ||
                   mstats.rows != tokens || mstats.row_width != dim) {
            fail_status = KvCodecStatus::MetadataMismatch;
        }
        const bool lossless =
                fail_status == KvCodecStatus::Ok && kvmp_is_lossless(mstats);
        if (fail_status == KvCodecStatus::Ok && !lossless) {
            std::vector<float> recon;
            kvmp::KvMpStats dstats{};
            const kvmp::KvMpStatus drs = kvmp::kv_mp_decode(
                    wire.data(), wire.size(), recon, &dstats);
            if (drs != kvmp::KvMpStatus::Ok) {
                fail_status = map_kvmp_status(drs, true);
            } else if (recon.size() != elems ||
                       dstats.elements != elems || dstats.rows != tokens ||
                       dstats.row_width != dim ||
                       dstats.wire_bytes != wire.size() ||
                       dstats.tiles != mstats.tiles ||
                       dstats.raw_tiles != mstats.raw_tiles ||
                       dstats.rice_tiles != mstats.rice_tiles) {
                fail_status = KvCodecStatus::MalformedWire;
            } else {
                bool metadata_ok = true;
                for (uint32_t i = 0u; i < kvmp::kKvMpWidthLevels; ++i) {
                    if (dstats.width_counts[i] != mstats.width_counts[i]) {
                        metadata_ok = false;
                        break;
                    }
                }
                if (!metadata_ok) {
                    fail_status = KvCodecStatus::MalformedWire;
                } else {
                    bool finite = true;
                    for (float v : recon) {
                        if (!std::isfinite(v)) {
                            finite = false;
                            break;
                        }
                    }
                    seam_err = relative_frobenius_error(block, recon);
                    seam_max_abs = max_abs_diff(block, recon);
                    if (!finite ||
                        !std::isfinite(mstats.rel_frobenius_error) ||
                        !std::isfinite(mstats.max_abs_error) ||
                        !std::isfinite(seam_err) ||
                        !std::isfinite(seam_max_abs) ||
                        mstats.rel_frobenius_error >
                                effective_budget + 1e-12 ||
                        seam_err > effective_budget + 1e-12 ||
                        (mcfg.max_abs_error > 0.0 &&
                         (mstats.max_abs_error > mcfg.max_abs_error + 1e-12 ||
                          seam_max_abs > mcfg.max_abs_error + 1e-12))) {
                        fail_status = KvCodecStatus::ErrorBoundNotMet;
                    } else if (raw_wire_ratio(raw_len, wire.size()) <
                               cfg.min_compression_ratio) {
                        fail_status = KvCodecStatus::RatioNotImproved;
                    }
                }
            }
        }
        if (fail_status == KvCodecStatus::Ok && lossless &&
            mstats.raw_fallback && cfg.fallback_to_ckv2) {
            fail_status = KvCodecStatus::ErrorBoundNotMet;
        }
        if (fail_status == KvCodecStatus::Ok) {
            uint8_t bit_min = 0u;
            uint8_t bit_max = 0u;
            kvmp_bit_bounds(mstats, bit_min, bit_max);
            KvCodecBlockStats stats_ok;
            stats_ok.codec = KvCodecPolicy::KvMixedPrecision;
            stats_ok.tokens = tokens;
            stats_ok.dim = dim;
            stats_ok.rank_used = 0u;
            stats_ok.blocks = static_cast<uint32_t>(
                    std::min<uint64_t>(mstats.tiles,
                                       std::numeric_limits<uint32_t>::max()));
            stats_ok.block_size_used =
                    load_le16(wire.data() + 8u);
            stats_ok.bits_used = bit_max;
            stats_ok.bits_used_min = bit_min;
            stats_ok.rotated = mstats.rotated;
            stats_ok.residual_bound_satisfied = true;
            stats_ok.rel_frobenius_error = lossless ? 0.0 : seam_err;
            stats_ok.max_rel_error = effective_budget;
            stats_ok.max_abs_error =
                    lossless ? 0.0 : seam_max_abs;
            stats_ok.lossless = lossless;
            stats_ok.codec_fallback_used =
                    lossless && mstats.raw_fallback;
            stats_ok.codec_fallback_reason =
                    stats_ok.codec_fallback_used ? 1u : 0u;
            stats_ok.entropy_used = mstats.rice_tiles > 0u;
            stats_ok.rice_tiles = mstats.rice_tiles;
            stats_ok.raw_tiles = mstats.raw_tiles;
            stats_ok.meta_bytes = mstats.meta_bytes;
            stats_ok.payload_bytes = mstats.payload_bytes;
            for (uint32_t i = 0u; i < kvmp::kKvMpWidthLevels; ++i) {
                stats_ok.width_counts[i] = mstats.width_counts[i];
            }
            out_wire.swap(wire);
            if (out_stats) {
                *out_stats = stats_ok;
                out_stats->requested_codec = cfg.codec;
                out_stats->status = KvCodecStatus::Ok;
                out_stats->raw_bytes = raw_len;
                out_stats->wire_bytes = out_wire.size();
                out_stats->compression_ratio =
                        raw_wire_ratio(raw_len, out_wire.size());
            }
            return KvCodecStatus::Ok;
        }

        out_wire.clear();
        if (cfg.fallback_to_ckv2) {
            std::vector<uint8_t> ckv_wire;
            uint32_t flags = 0u;
            double ratio = 0.0;
            const int32_t crc = cyber_llama::kv::ckv2_compress_bytes(
                    raw, raw_len, ckv_wire, &flags, &ratio);
            if (crc == 0 && !ckv_wire.empty()) {
                out_wire.swap(ckv_wire);
                if (out_stats) {
                    out_stats->status = KvCodecStatus::Ok;
                    out_stats->codec = KvCodecPolicy::Ckv2Lossless;
                    out_stats->fallback_used = true;
                    out_stats->fallback_status = fail_status;
                    out_stats->tokens = tokens;
                    out_stats->dim = dim;
                    out_stats->raw_bytes = raw_len;
                    out_stats->wire_bytes = out_wire.size();
                    out_stats->compression_ratio =
                            raw_wire_ratio(raw_len, out_wire.size());
                    out_stats->lossless = true;
                }
                return KvCodecStatus::Ok;
            }
            fail_status = KvCodecStatus::EncodeFailed;
        }
        if (out_stats) out_stats->status = fail_status;
        return fail_status;
    }

    // MPS policy requires a row-major little-endian float32 matrix whose row
    // count is the turn's token_len and whose row width is inferred exactly.
    if (tokens == 0u || (raw_len % sizeof(float)) != 0u) {
        status = (tokens == 0u) ? KvCodecStatus::InsufficientSamples
                                : KvCodecStatus::UnsupportedConfig;
        if (out_stats) out_stats->status = status;
        return status;
    }
    const size_t elems = raw_len / sizeof(float);
    if (elems == 0u || (elems % static_cast<size_t>(tokens)) != 0u) {
        status = KvCodecStatus::UnsupportedConfig;
        if (out_stats) out_stats->status = status;
        return status;
    }
    const size_t dim64 = elems / static_cast<size_t>(tokens);
    if (dim64 == 0u || dim64 > std::numeric_limits<uint32_t>::max()) {
        status = KvCodecStatus::UnsupportedConfig;
        if (out_stats) out_stats->status = status;
        return status;
    }
    const uint32_t dim = static_cast<uint32_t>(dim64);
    if (tokens < cfg.min_tokens || dim < cfg.min_dim) {
        status = KvCodecStatus::InsufficientSamples;
        if (out_stats) out_stats->status = status;
        return status;
    }

    std::vector<float> block(elems);
    for (size_t i = 0u; i < elems; ++i) {
        block[i] = load_le_f32(raw + i * 4u);
        if (!std::isfinite(block[i])) {
            status = KvCodecStatus::NonFiniteInput;
            if (out_stats) out_stats->status = status;
            return status;
        }
    }

    mps::MpsKvConfig effective_mps = cfg.mps;
    KvCodecStatus fail_status = KvCodecStatus::Ok;
    bool rank_policy_failed = false;

    if (cfg.rank_adaptive) {
        mps::MpsRankPolicyConfig pcfg = cfg.rank_policy;
        if (pcfg.tokens == 0u && pcfg.dim == 0u) {
            pcfg.tokens = tokens;
            pcfg.dim = dim;
        }
        const mps::MpsRankDecision decision =
                (pcfg.effective_dim > 0.0)
                ? mps::mps_choose_rank_from_effective_dim(pcfg.effective_dim, pcfg)
                : mps::mps_choose_rank_from_tokens(pcfg.tokens, pcfg.dim, pcfg);
        if (out_stats) {
            out_stats->rank_adaptive = true;
            out_stats->rank_policy_status = decision.status;
            out_stats->rank_cap = decision.rank_cap;
        }
        if (decision.status != mps::MpsRankPolicyStatus::Ok) {
            rank_policy_failed = true;
            fail_status = (decision.status == mps::MpsRankPolicyStatus::InvalidArgument)
                    ? KvCodecStatus::UnsupportedConfig
                    : KvCodecStatus::RankPolicyNoData;
        } else {
            effective_mps.max_rank = std::min(cfg.mps.max_rank, decision.rank);
            effective_mps.max_rel_error =
                    std::min(cfg.mps.max_rel_error, decision.max_rel_error);
            if (!mps::mps_kv_config_valid(effective_mps)) {
                rank_policy_failed = true;
                fail_status = KvCodecStatus::UnsupportedConfig;
            }
        }
    }

    std::vector<uint8_t> mps_wire;
    mps::MpsKvStats mps_stats;
    int32_t mrc = -1;
    if (!rank_policy_failed) {
        mrc = compress_block_mps(
                block.data(), tokens, dim, effective_mps, mps_wire, &mps_stats);
    }

    if (!rank_policy_failed) {
        if (mrc != 0) {
            switch (mrc) {
                case -1: fail_status = KvCodecStatus::UnsupportedConfig; break;
                case -2: fail_status = KvCodecStatus::NonFiniteInput; break;
                case -3: fail_status = KvCodecStatus::ErrorBoundNotMet; break;
                default: fail_status = KvCodecStatus::EncodeFailed; break;
            }
        } else if (mps_wire.empty() || !mps_stats.bound_ok) {
            fail_status = KvCodecStatus::ErrorBoundNotMet;
        } else {
            const size_t env_bytes = kMpsEnvHeaderBytes + mps_wire.size();
            const double env_ratio = raw_wire_ratio(raw_len, env_bytes);
            if (!mps_stats.lossless && env_ratio < cfg.min_compression_ratio) {
                fail_status = KvCodecStatus::RatioNotImproved;
            } else if (mps_stats.lossless && cfg.fallback_to_ckv2) {
                // Explicit CKV2 preference wins over the MPS raw fallback.
                fail_status = KvCodecStatus::ErrorBoundNotMet;
            } else {
                const KvCodecStatus env_status = compose_mps_envelope(
                        raw, raw_len, tokens, dim, effective_mps, mps_stats,
                        mps_wire, out_wire);
                if (env_status == KvCodecStatus::Ok) {
                    if (out_stats) {
                        out_stats->status = KvCodecStatus::Ok;
                        out_stats->codec = KvCodecPolicy::MpsLowRank;
                        out_stats->tokens = tokens;
                        out_stats->dim = dim;
                        out_stats->rank_used = mps_stats.rank_used;
                        out_stats->rel_frobenius_error =
                                mps_stats.rel_frobenius_error;
                        out_stats->max_rel_error = effective_mps.max_rel_error;
                        out_stats->raw_bytes = raw_len;
                        out_stats->wire_bytes = out_wire.size();
                        out_stats->compression_ratio =
                                raw_wire_ratio(raw_len, out_wire.size());
                        out_stats->lossless = mps_stats.lossless;
                    }
                    return KvCodecStatus::Ok;
                }
                fail_status = env_status;
            }
        }
    }

    out_wire.clear();
    if (cfg.fallback_to_ckv2) {
        std::vector<uint8_t> ckv_wire;
        uint32_t flags = 0u;
        double ratio = 0.0;
        const int32_t crc = cyber_llama::kv::ckv2_compress_bytes(
                raw, raw_len, ckv_wire, &flags, &ratio);
        if (crc == 0 && !ckv_wire.empty()) {
            out_wire.swap(ckv_wire);
            if (out_stats) {
                out_stats->status = KvCodecStatus::Ok;
                out_stats->codec = KvCodecPolicy::Ckv2Lossless;
                out_stats->fallback_used = true;
                out_stats->fallback_status = fail_status;
                out_stats->tokens = tokens;
                out_stats->dim = dim;
                out_stats->raw_bytes = raw_len;
                out_stats->wire_bytes = out_wire.size();
                out_stats->compression_ratio =
                        raw_wire_ratio(raw_len, out_wire.size());
                out_stats->lossless = true;
            }
            return KvCodecStatus::Ok;
        }
        fail_status = KvCodecStatus::EncodeFailed;
    }

    if (out_stats) out_stats->status = fail_status;
    return fail_status;
}

KvCodecStatus restore_kv_block_policy(
        const uint8_t        * wire,
        size_t                 wire_len,
        std::vector<uint8_t> & out_raw,
        KvCodecBlockStats    * out_stats) {
    out_raw.clear();
    reset_block_stats(out_stats, KvCodecPolicy::Ckv2Lossless);
    if (!wire || wire_len == 0u) {
        if (out_stats) out_stats->status = KvCodecStatus::MissingPayload;
        return KvCodecStatus::MissingPayload;
    }
    if (wire_len < 4u) {
        if (out_stats) out_stats->status = KvCodecStatus::MalformedWire;
        return KvCodecStatus::MalformedWire;
    }

    if (std::memcmp(wire, cyber_llama::kv::kCkv2Magic, 4u) == 0) {
        std::vector<uint8_t> decoded;
        const int32_t rc = cyber_llama::kv::ckv2_decompress_bytes(
                wire, wire_len, decoded, nullptr);
        if (rc != 0 || decoded.empty()) {
            if (out_stats) out_stats->status = KvCodecStatus::MalformedWire;
            return KvCodecStatus::MalformedWire;
        }
        out_raw.swap(decoded);
        if (out_stats) {
            out_stats->status = KvCodecStatus::Ok;
            out_stats->codec = KvCodecPolicy::Ckv2Lossless;
            out_stats->raw_bytes = out_raw.size();
            out_stats->wire_bytes = wire_len;
            out_stats->compression_ratio =
                    raw_wire_ratio(out_raw.size(), wire_len);
            out_stats->lossless = true;
        }
        return KvCodecStatus::Ok;
    }

    if (std::memcmp(wire, kKvecWireMagic, 4u) == 0) {
        std::vector<float> block;
        kvec::KvEcStats ec_stats{};
        const kvec::KvEcStatus ers =
                kvec::kv_ec_decode(wire, wire_len, block, &ec_stats);
        if (ers != kvec::KvEcStatus::Ok) {
            const KvCodecStatus st = map_kvec_status(ers, true);
            if (out_stats) out_stats->status = st;
            return st;
        }
        if (block.empty() || block.size() != static_cast<size_t>(ec_stats.elements)) {
            if (out_stats) out_stats->status = KvCodecStatus::MalformedWire;
            return KvCodecStatus::MalformedWire;
        }
        for (float v : block) {
            if (!std::isfinite(v)) {
                if (out_stats) out_stats->status = KvCodecStatus::MalformedWire;
                return KvCodecStatus::MalformedWire;
            }
        }
        if (!ec_stats.raw && !ec_stats.residual_bound_satisfied) {
            if (out_stats) out_stats->status = KvCodecStatus::ResidualBoundViolated;
            return KvCodecStatus::ResidualBoundViolated;
        }
        std::vector<uint8_t> decoded(block.size() * sizeof(float));
        for (size_t i = 0u; i < block.size(); ++i) {
            store_le_f32(decoded.data() + i * 4u, block[i]);
        }
        out_raw.swap(decoded);
        if (out_stats) {
            out_stats->status = KvCodecStatus::Ok;
            out_stats->codec = KvCodecPolicy::KvErrorCompensated;
            out_stats->raw_bytes = out_raw.size();
            out_stats->wire_bytes = wire_len;
            out_stats->compression_ratio =
                    raw_wire_ratio(out_raw.size(), wire_len);
            out_stats->lossless = ec_stats.raw;
            out_stats->blocks = ec_stats.blocks;
            out_stats->bits_used = ec_stats.bits_used;
            out_stats->rotated = false;
            out_stats->residual_bound_satisfied =
                    ec_stats.residual_bound_satisfied;
            out_stats->max_abs_residual = ec_stats.max_abs_residual;
            out_stats->cumulative_error = ec_stats.cumulative_error;
            out_stats->cumulative_error_bound =
                    ec_stats.cumulative_error_bound;
        }
        return KvCodecStatus::Ok;
    }

    if (std::memcmp(wire, kKvqlWireMagic, 4u) == 0) {
        std::vector<float> block;
        kvquant::KvQuantStats q_stats{};
        const kvquant::KvQuantStatus qrs =
                kvquant::kv_quant_decode(wire, wire_len, block, &q_stats);
        if (qrs != kvquant::KvQuantStatus::Ok) {
            const KvCodecStatus st = map_kvquant_status(qrs, true);
            if (out_stats) out_stats->status = st;
            return st;
        }
        if (block.empty() || block.size() != static_cast<size_t>(q_stats.elements)) {
            if (out_stats) out_stats->status = KvCodecStatus::MalformedWire;
            return KvCodecStatus::MalformedWire;
        }
        for (float v : block) {
            if (!std::isfinite(v)) {
                if (out_stats) out_stats->status = KvCodecStatus::MalformedWire;
                return KvCodecStatus::MalformedWire;
            }
        }
        std::vector<uint8_t> decoded(block.size() * sizeof(float));
        for (size_t i = 0u; i < block.size(); ++i) {
            store_le_f32(decoded.data() + i * 4u, block[i]);
        }
        out_raw.swap(decoded);
        if (out_stats) {
            out_stats->status = KvCodecStatus::Ok;
            out_stats->codec = KvCodecPolicy::KvQuantLadder;
            out_stats->raw_bytes = out_raw.size();
            out_stats->wire_bytes = wire_len;
            out_stats->compression_ratio =
                    raw_wire_ratio(out_raw.size(), wire_len);
            out_stats->lossless = q_stats.lossless;
            out_stats->blocks = q_stats.blocks;
            out_stats->bits_used = q_stats.bits_used;
            out_stats->rotated = q_stats.rotated;
            out_stats->residual_bound_satisfied = true;
            out_stats->rel_frobenius_error = q_stats.rel_frobenius_error;
            out_stats->max_abs_error = q_stats.max_abs_error;
        }
        return KvCodecStatus::Ok;
    }

    if (std::memcmp(wire, kAstrWireMagic, 4u) == 0) {
        std::vector<float> block;
        astr::AstrStats astats{};
        uint32_t ot = 0u;
        uint32_t od = 0u;
        const int32_t rc = astr::astr_kv_decompress(
                wire, wire_len, block, &ot, &od, &astats);
        if (rc != 0) {
            const KvCodecStatus st = map_astr_status(
                    static_cast<astr::AstrStatus>(rc), true);
            if (out_stats) out_stats->status = st;
            return st;
        }
        if (ot == 0u || od == 0u ||
            block.size() != static_cast<size_t>(ot) * static_cast<size_t>(od) ||
            astats.tokens != ot || astats.dim != od) {
            if (out_stats) out_stats->status = KvCodecStatus::MalformedWire;
            return KvCodecStatus::MalformedWire;
        }
        for (float v : block) {
            if (!std::isfinite(v)) {
                if (out_stats) out_stats->status = KvCodecStatus::MalformedWire;
                return KvCodecStatus::MalformedWire;
            }
        }
        std::vector<uint8_t> decoded(block.size() * sizeof(float));
        for (size_t i = 0u; i < block.size(); ++i) {
            store_le_f32(decoded.data() + i * 4u, block[i]);
        }
        out_raw.swap(decoded);
        if (out_stats) {
            const uint32_t bsz = astats.block_size;
            uint64_t block_count = 0u;
            if (!astats.lossless && bsz > 0u) {
                const uint64_t per_row =
                        (static_cast<uint64_t>(od) + bsz - 1u) / bsz;
                block_count = static_cast<uint64_t>(ot) * per_row;
                if (block_count > std::numeric_limits<uint32_t>::max()) {
                    block_count = std::numeric_limits<uint32_t>::max();
                }
            }
            out_stats->status = KvCodecStatus::Ok;
            out_stats->codec = KvCodecPolicy::AstrSpectralTensor;
            out_stats->tokens = ot;
            out_stats->dim = od;
            out_stats->rank_used = astats.rank_used;
            out_stats->blocks = static_cast<uint32_t>(block_count);
            out_stats->block_size_used = bsz;
            out_stats->bits_used = astats.bits_used;
            out_stats->rotated = astats.spectral_used;
            out_stats->raw_bytes = out_raw.size();
            out_stats->wire_bytes = wire_len;
            out_stats->compression_ratio =
                    raw_wire_ratio(out_raw.size(), wire_len);
            out_stats->lossless = astats.lossless;
            out_stats->residual_bound_satisfied = true;
            out_stats->rel_frobenius_error = 0.0;
            out_stats->max_abs_error = 0.0;
            out_stats->codec_fallback_used =
                    astats.lossless &&
                    astats.fallback_reason != astr::AstrFallbackReason::None;
            out_stats->codec_fallback_reason =
                    static_cast<uint8_t>(astats.fallback_reason);
        }
        return KvCodecStatus::Ok;
    }

    if (std::memcmp(wire, kShardWireMagic, 4u) == 0) {
        std::vector<float> block;
        shardkv::ShardKvStats sstats{};
        uint32_t ot = 0u;
        uint32_t od = 0u;
        const shardkv::ShardKvStatus srs = shardkv::shard_kv_decode(
                wire, wire_len, block, &ot, &od, &sstats);
        if (srs != shardkv::ShardKvStatus::Ok) {
            const KvCodecStatus st = map_shard_status(srs, true);
            if (out_stats) out_stats->status = st;
            return st;
        }
        if (ot == 0u || od == 0u ||
            block.size() != static_cast<size_t>(ot) * static_cast<size_t>(od) ||
            sstats.tokens != ot || sstats.dim != od ||
            wire_len < shardkv::kShardKvHeaderBytes) {
            if (out_stats) out_stats->status = KvCodecStatus::MalformedWire;
            return KvCodecStatus::MalformedWire;
        }
        for (float v : block) {
            if (!std::isfinite(v)) {
                if (out_stats) out_stats->status = KvCodecStatus::MalformedWire;
                return KvCodecStatus::MalformedWire;
            }
        }
        const uint32_t group_size = load_le32(wire + 16u);
        const uint32_t rank = load_le32(wire + 20u);
        const uint32_t qjl_m = load_le32(wire + 24u);
        const uint32_t group_count = load_le32(wire + 28u);
        const uint8_t flags = wire[7u];
        const bool channel_norm = (flags & (1u << 1u)) != 0u;
        uint32_t min_bits = 0u;
        uint32_t max_bits = 0u;
        if (!sstats.lossless &&
            !inspect_shard_wire_bits(wire, wire_len, ot, od, rank,
                                     group_count, group_size, channel_norm,
                                     min_bits, max_bits)) {
            if (out_stats) out_stats->status = KvCodecStatus::MalformedWire;
            return KvCodecStatus::MalformedWire;
        }
        (void)min_bits;
        std::vector<uint8_t> decoded(block.size() * sizeof(float));
        for (size_t i = 0u; i < block.size(); ++i) {
            store_le_f32(decoded.data() + i * 4u, block[i]);
        }
        out_raw.swap(decoded);
        if (out_stats) {
            out_stats->status = KvCodecStatus::Ok;
            out_stats->codec = KvCodecPolicy::ShardKv;
            out_stats->tokens = ot;
            out_stats->dim = od;
            out_stats->rank_used = sstats.rank;
            out_stats->blocks = sstats.group_count;
            out_stats->block_size_used = group_size;
            out_stats->bits_used = static_cast<uint8_t>(
                    std::min<uint32_t>(max_bits, 255u));
            out_stats->rotated = sstats.rotated;
            out_stats->qjl_projections = sstats.qjl_enabled ? qjl_m : 0u;
            out_stats->raw_bytes = out_raw.size();
            out_stats->wire_bytes = wire_len;
            out_stats->compression_ratio =
                    raw_wire_ratio(out_raw.size(), wire_len);
            out_stats->lossless = sstats.lossless;
            out_stats->residual_bound_satisfied = true;
            out_stats->rel_frobenius_error = 0.0;
            out_stats->max_abs_error = 0.0;
            out_stats->codec_fallback_used =
                    sstats.lossless && sstats.fallback_used;
            out_stats->codec_fallback_reason =
                    sstats.fallback_used ? 1u : 0u;
        }
        return KvCodecStatus::Ok;
    }

    if (std::memcmp(wire, kvstack::kStackMagic, 4u) == 0) {
        std::vector<float> block;
        kvstack::StackStats sstats;
        uint32_t ot = 0u;
        uint32_t od = 0u;
        const kvstack::StackStatus srs = kvstack::kv_stack_decompress(
                wire, wire_len, block, &ot, &od, &sstats);
        if (srs != kvstack::StackStatus::Ok) {
            const KvCodecStatus st = map_stack_status(srs, true);
            if (out_stats) out_stats->status = st;
            return st;
        }
        if (ot == 0u || od == 0u || sstats.heads != 1u ||
            sstats.tokens != ot || sstats.dim != od ||
            block.size() != static_cast<size_t>(ot) * static_cast<size_t>(od) ||
            sstats.raw_bytes != block.size() * sizeof(float) ||
            sstats.wire_bytes != wire_len ||
            wire_len < kvstack::kStackHeaderBytes) {
            if (out_stats) out_stats->status = KvCodecStatus::MalformedWire;
            return KvCodecStatus::MalformedWire;
        }
        for (float v : block) {
            if (!std::isfinite(v)) {
                if (out_stats) out_stats->status = KvCodecStatus::MalformedWire;
                return KvCodecStatus::MalformedWire;
            }
        }
        std::vector<uint8_t> decoded(block.size() * sizeof(float));
        for (size_t i = 0u; i < block.size(); ++i) {
            store_le_f32(decoded.data() + i * 4u, block[i]);
        }
        out_raw.swap(decoded);
        if (out_stats) {
            out_stats->status = KvCodecStatus::Ok;
            out_stats->codec = KvCodecPolicy::ComposedStack;
            out_stats->tokens = ot;
            out_stats->dim = od;
            out_stats->rank_used = sstats.rank;
            out_stats->blocks = 0u;
            out_stats->block_size_used = sstats.block_size;
            out_stats->bits_used = sstats.bits;
            out_stats->rotated = false;
            out_stats->qjl_projections = 0u;
            out_stats->raw_bytes = out_raw.size();
            out_stats->wire_bytes = wire_len;
            out_stats->compression_ratio = raw_wire_ratio(out_raw.size(), wire_len);
            out_stats->lossless = sstats.lossless;
            out_stats->residual_bound_satisfied = true;
            out_stats->rel_frobenius_error = 0.0;
            out_stats->max_abs_error = 0.0;
            out_stats->codec_fallback_used = sstats.fallback_used;
            out_stats->codec_fallback_reason = sstats.fallback_used ? 1u : 0u;
            out_stats->stack_top_codec = static_cast<uint8_t>(sstats.top_codec);
            out_stats->stack_front_stage =
                    static_cast<uint8_t>(sstats.front_stage);
            out_stats->stack_mid_stage = static_cast<uint8_t>(sstats.mid_stage);
            out_stats->stack_back_stage = static_cast<uint8_t>(sstats.back_stage);
            out_stats->stack_residual_tag = sstats.residual_tag;
            out_stats->stack_plan_digest = sstats.plan_digest;
            out_stats->stack_candidates_evaluated = 0u;
            out_stats->stack_candidates_feasible = 0u;
            out_stats->stack_wire_entropy_wrapped = sstats.wire_entropy_wrapped;
            out_stats->stack_head_shared = sstats.head_shared;
            out_stats->stack_outlier_split = sstats.outlier_split;
            out_stats->stack_entropy_stage_used = sstats.entropy_stage_used;
        }
        return KvCodecStatus::Ok;
    }

    if (std::memcmp(wire, kKvrotWireMagic, 4u) == 0) {
        std::vector<float> block;
        uint32_t ot = 0u;
        uint32_t ow = 0u;
        kvrotent::KvRotStats rstats{};
        const kvrotent::KvRotStatus rrs = kvrotent::kv_rot_decode(
                wire, wire_len, block, &ot, &ow, &rstats);
        if (rrs != kvrotent::KvRotStatus::Ok) {
            const KvCodecStatus st = map_kvrot_status(rrs, true);
            if (out_stats) out_stats->status = st;
            return st;
        }
        if (ot == 0u || ow == 0u ||
            wire_len < kvrotent::kKvRotHeaderBytes +
                       kvrotent::kKvRotTrailerBytes ||
            block.size() != static_cast<size_t>(ot) *
                                   static_cast<size_t>(ow) ||
            rstats.rows != ot || rstats.width != ow ||
            rstats.wire_bytes != wire_len) {
            if (out_stats) out_stats->status = KvCodecStatus::MalformedWire;
            return KvCodecStatus::MalformedWire;
        }
        for (float v : block) {
            if (!std::isfinite(v)) {
                if (out_stats) out_stats->status = KvCodecStatus::MalformedWire;
                return KvCodecStatus::MalformedWire;
            }
        }
        std::vector<uint8_t> decoded(block.size() * sizeof(float));
        for (size_t i = 0u; i < block.size(); ++i) {
            store_le_f32(decoded.data() + i * 4u, block[i]);
        }
        out_raw.swap(decoded);
        if (out_stats) {
            out_stats->status = KvCodecStatus::Ok;
            out_stats->codec = KvCodecPolicy::KvRotEntropy;
            out_stats->tokens = ot;
            out_stats->dim = ow;
            out_stats->rank_used = 0u;
            out_stats->blocks = rstats.total_blocks;
            out_stats->block_size_used = rstats.block_size;
            out_stats->bits_used = static_cast<uint8_t>(
                    std::min<uint32_t>(rstats.bits_used_max, 255u));
            out_stats->bits_used_min = static_cast<uint8_t>(
                    std::min<uint32_t>(rstats.bits_used_min, 255u));
            out_stats->rotated = rstats.rotated;
            out_stats->raw_bytes = out_raw.size();
            out_stats->wire_bytes = wire_len;
            out_stats->compression_ratio =
                    raw_wire_ratio(out_raw.size(), wire_len);
            out_stats->lossless = rstats.lossless;
            out_stats->residual_bound_satisfied = true;
            out_stats->rel_frobenius_error = 0.0;
            out_stats->max_abs_error = 0.0;
            out_stats->codec_fallback_used =
                    rstats.lossless && rstats.raw_fallback_used;
            out_stats->codec_fallback_reason =
                    out_stats->codec_fallback_used ? 1u : 0u;
            out_stats->entropy_used = rstats.entropy_used;
            out_stats->outlier_used = rstats.outlier_used;
            out_stats->outlier_blocks = rstats.outlier_blocks;
            out_stats->entropy_rows = rstats.entropy_rows;
            out_stats->rle_rows = rstats.rle_rows;
            out_stats->huffman_rows = rstats.huffman_rows;
            out_stats->raw_rows = rstats.raw_rows;
            out_stats->meta_bytes = rstats.metadata_bytes;
            out_stats->payload_bytes = rstats.payload_bytes;
        }
        return KvCodecStatus::Ok;
    }

    if (std::memcmp(wire, kKvmpWireMagic, 4u) == 0) {
        std::vector<float> block;
        kvmp::KvMpStats mstats{};
        const kvmp::KvMpStatus mrs = kvmp::kv_mp_decode(
                wire, wire_len, block, &mstats);
        if (mrs != kvmp::KvMpStatus::Ok) {
            const KvCodecStatus st = map_kvmp_status(mrs, true);
            if (out_stats) out_stats->status = st;
            return st;
        }
        if (mstats.elements == 0u || mstats.rows == 0u ||
            mstats.row_width == 0u ||
            wire_len < kvmp::kKvMpHeaderBytes + kvmp::kKvMpShaBytes ||
            mstats.rows * mstats.row_width != mstats.elements ||
            block.size() != static_cast<size_t>(mstats.elements) ||
            mstats.wire_bytes != wire_len) {
            if (out_stats) out_stats->status = KvCodecStatus::MalformedWire;
            return KvCodecStatus::MalformedWire;
        }
        for (float v : block) {
            if (!std::isfinite(v)) {
                if (out_stats) out_stats->status = KvCodecStatus::MalformedWire;
                return KvCodecStatus::MalformedWire;
            }
        }
        const bool lossless = kvmp_is_lossless(mstats);
        uint8_t bit_min = 0u;
        uint8_t bit_max = 0u;
        kvmp_bit_bounds(mstats, bit_min, bit_max);
        std::vector<uint8_t> decoded(block.size() * sizeof(float));
        for (size_t i = 0u; i < block.size(); ++i) {
            store_le_f32(decoded.data() + i * 4u, block[i]);
        }
        out_raw.swap(decoded);
        if (out_stats) {
            out_stats->status = KvCodecStatus::Ok;
            out_stats->codec = KvCodecPolicy::KvMixedPrecision;
            out_stats->tokens = static_cast<uint32_t>(mstats.rows);
            out_stats->dim = static_cast<uint32_t>(mstats.row_width);
            out_stats->rank_used = 0u;
            out_stats->blocks = static_cast<uint32_t>(
                    std::min<uint64_t>(mstats.tiles,
                                       std::numeric_limits<uint32_t>::max()));
            out_stats->block_size_used = load_le16(wire + 8u);
            out_stats->bits_used = bit_max;
            out_stats->bits_used_min = bit_min;
            out_stats->rotated = mstats.rotated;
            out_stats->raw_bytes = out_raw.size();
            out_stats->wire_bytes = wire_len;
            out_stats->compression_ratio =
                    raw_wire_ratio(out_raw.size(), wire_len);
            out_stats->lossless = lossless;
            out_stats->residual_bound_satisfied = true;
            out_stats->rel_frobenius_error = 0.0;
            out_stats->max_abs_error = 0.0;
            out_stats->codec_fallback_used =
                    lossless && mstats.raw_fallback;
            out_stats->codec_fallback_reason =
                    out_stats->codec_fallback_used ? 1u : 0u;
            out_stats->entropy_used = mstats.rice_tiles > 0u;
            out_stats->rice_tiles = mstats.rice_tiles;
            out_stats->raw_tiles = mstats.raw_tiles;
            out_stats->meta_bytes = mstats.meta_bytes;
            out_stats->payload_bytes = mstats.payload_bytes;
            for (uint32_t i = 0u; i < kvmp::kKvMpWidthLevels; ++i) {
                out_stats->width_counts[i] = mstats.width_counts[i];
            }
        }
        return KvCodecStatus::Ok;
    }

    if (std::memcmp(wire, kMpsEnvMagic, 4u) != 0) {
        if (out_stats) out_stats->status = KvCodecStatus::MalformedWire;
        return KvCodecStatus::MalformedWire;
    }
    if (wire_len < kMpsEnvHeaderBytes) {
        if (out_stats) out_stats->status = KvCodecStatus::MalformedWire;
        return KvCodecStatus::MalformedWire;
    }

    const uint32_t version = load_le32(wire + 4u);
    const uint32_t flags = load_le32(wire + 8u);
    const uint32_t tokens = load_le32(wire + 12u);
    const uint32_t dim = load_le32(wire + 16u);
    const uint32_t rank = load_le32(wire + 20u);
    const uint64_t raw_len = load_le64(wire + 24u);
    const uint64_t payload_len = load_le64(wire + 32u);
    const double max_rel_error = bits_f64(load_le64(wire + 40u));
    const double rel_error = bits_f64(load_le64(wire + 48u));
    const bool lossless = (flags & kMpsEnvFlagLossless) != 0u;

    if (version != kMpsEnvVersion ||
        (flags & ~kMpsEnvFlagLossless) != 0u ||
        tokens == 0u || dim == 0u ||
        raw_len != static_cast<uint64_t>(tokens) * static_cast<uint64_t>(dim) * 4ull ||
        raw_len > kMaxKvPolicyBytes ||
        payload_len == 0u || payload_len > kMaxKvPolicyBytes ||
        payload_len != static_cast<uint64_t>(wire_len - kMpsEnvHeaderBytes) ||
        !std::isfinite(max_rel_error) || max_rel_error < 0.0 || max_rel_error > 1.0 ||
        !std::isfinite(rel_error) || rel_error < 0.0 ||
        (lossless && rank != 0u) ||
        (!lossless && (rank == 0u || rank > std::min(tokens, dim))) ||
        (!lossless && rel_error > max_rel_error)) {
        if (out_stats) out_stats->status = KvCodecStatus::MalformedWire;
        return KvCodecStatus::MalformedWire;
    }

    const uint8_t * payload = wire + kMpsEnvHeaderBytes;
    {
        std::vector<uint8_t> hash_input;
        hash_input.reserve(kMpsEnvWireShaCovered + static_cast<size_t>(payload_len));
        hash_input.insert(hash_input.end(), wire, wire + kMpsEnvWireShaCovered);
        hash_input.insert(hash_input.end(), payload,
                          payload + static_cast<std::ptrdiff_t>(payload_len));
        uint8_t calc[32];
        cyber_llama::kv::sha256_bytes(hash_input.data(), hash_input.size(), calc);
        if (std::memcmp(calc, wire + kMpsEnvWireShaOffset, 32u) != 0) {
            if (out_stats) out_stats->status = KvCodecStatus::TamperDetected;
            return KvCodecStatus::TamperDetected;
        }
    }

    std::vector<float> block;
    uint32_t ot = 0u;
    uint32_t od = 0u;
    mps::MpsKvStats mps_stats;
    const int32_t mrc = restore_block_mps(
            payload, static_cast<size_t>(payload_len),
            block, &ot, &od, &mps_stats);
    if (mrc != 0 || ot != tokens || od != dim ||
        block.size() != static_cast<size_t>(raw_len / 4ull)) {
        if (out_stats) out_stats->status = KvCodecStatus::MalformedWire;
        return KvCodecStatus::MalformedWire;
    }
    if (mps_stats.lossless != lossless ||
        (!lossless && mps_stats.rank_used != rank)) {
        if (out_stats) out_stats->status = KvCodecStatus::MalformedWire;
        return KvCodecStatus::MalformedWire;
    }

    std::vector<uint8_t> decoded(static_cast<size_t>(raw_len));
    for (size_t i = 0u; i < block.size(); ++i) {
        store_le_f32(decoded.data() + i * 4u, block[i]);
    }
    if (lossless) {
        uint8_t calc_raw[32];
        cyber_llama::kv::sha256_bytes(decoded.data(), decoded.size(), calc_raw);
        if (std::memcmp(calc_raw, wire + kMpsEnvRawShaOffset, 32u) != 0) {
            if (out_stats) out_stats->status = KvCodecStatus::TamperDetected;
            return KvCodecStatus::TamperDetected;
        }
    }
    out_raw.swap(decoded);
    if (out_stats) {
        out_stats->status = KvCodecStatus::Ok;
        out_stats->codec = KvCodecPolicy::MpsLowRank;
        out_stats->tokens = tokens;
        out_stats->dim = dim;
        out_stats->rank_used = rank;
        out_stats->rel_frobenius_error = rel_error;
        out_stats->max_rel_error = max_rel_error;
        out_stats->raw_bytes = static_cast<size_t>(raw_len);
        out_stats->wire_bytes = wire_len;
        out_stats->compression_ratio = raw_wire_ratio(
                static_cast<size_t>(raw_len), wire_len);
        out_stats->lossless = lossless;
    }
    return KvCodecStatus::Ok;
}

// -----------------------------------------------------------------------------
// 1. ShadowSpeculativeState
// -----------------------------------------------------------------------------

int32_t ShadowSpeculativeState::init(
        llama_seq_id shadow_seq_id,
        llama_seq_id work_seq_id,
        llama_pos    prefix_len,
        int32_t      max_draft_k_val) {
    if (shadow_seq_id < 0 || work_seq_id < 0 || shadow_seq_id == work_seq_id) {
        return -1;
    }
    if (prefix_len < 0) {
        return -1;
    }
    if (max_draft_k_val < 1 || max_draft_k_val > kMaxDraftKLimit) {
        return -2;
    }

    shadow_seq                = shadow_seq_id;
    work_seq                  = work_seq_id;
    committed_pos             = prefix_len;
    max_draft_k               = max_draft_k_val;
    adaptive_k                = std::min<int32_t>(2, max_draft_k_val);
    total_drafted             = 0;
    total_accepted            = 0;
    total_emitted             = 0;
    rollbacks                 = 0;
    prefix_reprefills_avoided = 0;
    committed_prefix_hash.clear();
    committed_prefix_len      = 0;
    prefix_tree_              = kv::KvPrefixTree{};
    initialized               = true;
    return 0;
}

int32_t ShadowSpeculativeState::register_committed_prefix(
        const llama_token * tokens,
        int32_t             n_tokens) {
    if (!initialized) {
        return -1;
    }
    if (!tokens || n_tokens <= 0) {
        return -2;
    }
    const std::string hash = kv::KvPrefixTree::hash_tokens(tokens, n_tokens);
    if (hash.empty()) {
        return -3;
    }
    const int32_t rc = prefix_tree_.register_prefix(
            hash, static_cast<uint32_t>(n_tokens), shadow_seq);
    if (rc != 0) {
        return rc;
    }
    committed_prefix_hash = hash;
    committed_prefix_len  = static_cast<uint32_t>(n_tokens);
    return 0;
}

const kv::PrefixNode * ShadowSpeculativeState::lookup_prefix(
        const std::string & prefix_hash) {
    return prefix_tree_.lookup(prefix_hash);
}

const kv::PrefixNode * ShadowSpeculativeState::lookup_committed_prefix(
        const llama_token * tokens,
        int32_t             n_tokens) {
    if (!tokens || n_tokens <= 0) {
        return nullptr;
    }
    const std::string hash = kv::KvPrefixTree::hash_tokens(tokens, n_tokens);
    if (hash.empty()) {
        return nullptr;
    }
    return prefix_tree_.lookup(hash);
}

kv::PrefixTreeStats ShadowSpeculativeState::prefix_stats() const {
    return prefix_tree_.stats();
}

int32_t ShadowSpeculativeState::fork_work_from_shadow(struct llama_context * ctx) {
    if (!initialized) {
        return -2;
    }
    if (!ctx) {
        return -1;
    }
    const uint32_t n_seq_max = llama_n_seq_max(ctx);
    if (shadow_seq < 0 || work_seq < 0 ||
        static_cast<uint32_t>(shadow_seq) >= n_seq_max ||
        static_cast<uint32_t>(work_seq) >= n_seq_max) {
        return -3;
    }
    if (committed_pos == 0) {
        // Nothing committed yet; avoid passing an empty [0, 0) range.
        return 0;
    }
    if (!committed_prefix_hash.empty() &&
        committed_prefix_len == static_cast<uint32_t>(committed_pos)) {
        return prefix_tree_.fork_or_restore(
                ctx, committed_prefix_hash, work_seq, 0, committed_pos);
    }
    return cyber_llama_fork_shared_prefix(ctx, shadow_seq, work_seq, 0, committed_pos);
}

int32_t ShadowSpeculativeState::step(
        struct llama_context * ctx,
        const llama_token    * history,
        int32_t                n_history,
        llama_token          * out_tokens,
        int32_t              * out_n_emitted) {
    if (out_n_emitted) {
        *out_n_emitted = 0;
    }
    if (!initialized) {
        return -2;
    }
    if (!ctx || !out_tokens || !out_n_emitted) {
        return -1;
    }
    if (n_history < 0 || (n_history > 0 && !history)) {
        return -1;
    }

    int32_t n_emitted  = 0;
    int32_t n_drafted  = 0;
    int32_t n_accepted = 0;

    const int32_t rc = cyber_llama_adaptive_speculative_step(
            ctx,
            work_seq,
            committed_pos,
            history,
            n_history,
            max_draft_k,
            &adaptive_k,
            out_tokens,
            &n_emitted,
            &n_drafted,
            &n_accepted);
    if (rc != 0) {
        return rc;
    }

    *out_n_emitted = n_emitted;
    // cyber_llama_adaptive_speculative_step already updated adaptive_k via AIMD.
    record_step_outcome_impl(n_drafted, n_accepted, n_emitted, /*apply_aimd=*/false);
    return 0;
}

void ShadowSpeculativeState::record_step_outcome(
        int32_t drafted,
        int32_t accepted,
        int32_t emitted) {
    record_step_outcome_impl(drafted, accepted, emitted, /*apply_aimd=*/true);
}

void ShadowSpeculativeState::record_step_outcome_impl(
        int32_t drafted,
        int32_t accepted,
        int32_t emitted,
        bool    apply_aimd) {
    const int32_t safe_drafted  = std::max<int32_t>(0, drafted);
    const int32_t safe_accepted = std::clamp<int32_t>(accepted, 0, safe_drafted);
    const int32_t safe_emitted  = std::max<int32_t>(0, emitted);

    total_drafted  += static_cast<uint64_t>(safe_drafted);
    total_accepted += static_cast<uint64_t>(safe_accepted);
    total_emitted  += static_cast<uint64_t>(safe_emitted);
    committed_pos  += static_cast<llama_pos>(safe_emitted);

    if (safe_drafted > 0 && safe_accepted < safe_drafted) {
        ++rollbacks;
        ++prefix_reprefills_avoided;
    }

    if (apply_aimd && safe_drafted > 0) {
        const int32_t eff_max = (max_draft_k >= 1) ? max_draft_k : 1;
        const int32_t cur_k   = std::clamp<int32_t>(adaptive_k, 1, eff_max);
        if (static_cast<int64_t>(safe_accepted) * 2 >= static_cast<int64_t>(safe_drafted)) {
            adaptive_k = std::min(eff_max, cur_k + 1);
        } else {
            adaptive_k = std::max(1, cur_k / 2);
        }
    }
}

// -----------------------------------------------------------------------------
// 2. MultiTurnKvRing
// -----------------------------------------------------------------------------

int32_t MultiTurnKvRing::init(uint32_t k_zone_a, uint32_t hot_token_budget) {
    k_zone_a_          = k_zone_a;
    hot_token_budget_  = hot_token_budget;
    next_token_start_  = k_zone_a;
    salience_enabled_  = false;
    salience_k_sink_   = 0;
    salience_k_recent_ = 0;
    salience_anchors_.clear();
    turns_.clear();
    turn_index_.clear();
    hot_raw_kv_.clear();
    codec_policy_      = KvCodecPolicyConfig{};
    last_codec_status_ = KvCodecStatus::Ok;
    initialized_ = true;
    return 0;
}

int32_t MultiTurnKvRing::configure_codec_policy(const KvCodecPolicyConfig & cfg) {
    if (!initialized_) {
        last_codec_status_ = KvCodecStatus::InvalidArgument;
        return -1;
    }
    const KvCodecStatus status = validate_kv_codec_policy(cfg);
    if (status != KvCodecStatus::Ok) {
        last_codec_status_ = status;
        return -2;
    }
    codec_policy_ = cfg;
    last_codec_status_ = KvCodecStatus::Ok;
    return 0;
}

void MultiTurnKvRing::clear_codec_policy() {
    codec_policy_ = KvCodecPolicyConfig{};
    last_codec_status_ = KvCodecStatus::Ok;
}

int32_t MultiTurnKvRing::configure_salience(
        uint32_t                            k_sink,
        uint32_t                            k_recent,
        const std::vector<kv::SalienceSpan> & anchors) {
    if (!initialized_) {
        return -1;
    }
    for (const kv::SalienceSpan & span : anchors) {
        if (span.start > span.end) {
            return -1;
        }
    }
    salience_k_sink_   = k_sink;
    salience_k_recent_ = k_recent;
    salience_anchors_  = anchors;
    salience_enabled_  = true;
    return 0;
}

void MultiTurnKvRing::clear_salience() {
    salience_enabled_  = false;
    salience_k_sink_   = 0;
    salience_k_recent_ = 0;
    salience_anchors_.clear();
    for (TurnEntry & entry : turns_) {
        entry.salience_protected = false;
    }
}

kv::SaliencePlan MultiTurnKvRing::build_salience_plan_for_ring() const {
    if (!initialized_) {
        return kv::SaliencePlan{};
    }
    if (!salience_enabled_) {
        return kv::KvSaliencePolicy::build_salience_plan(next_token_start_, 0u, 0u, {});
    }
    return kv::KvSaliencePolicy::build_salience_plan(
            next_token_start_, salience_k_sink_, salience_k_recent_, salience_anchors_);
}

int32_t MultiTurnKvRing::append_turn(
        uint32_t                     turn_id,
        uint32_t                     token_len,
        bool                         pinned,
        const std::vector<uint8_t> & raw_kv_bytes) {
    if (!initialized_) {
        return -1;
    }
    if (token_len == 0u) {
        return -2;
    }
    if (turn_index_.find(turn_id) != turn_index_.end()) {
        return -3;
    }
    if (token_len > std::numeric_limits<uint32_t>::max() - next_token_start_) {
        return -4;
    }

    TurnEntry entry;
    entry.turn_id     = turn_id;
    entry.token_start = next_token_start_;
    entry.token_len   = token_len;
    entry.pinned      = pinned;
    entry.is_cold     = false;

    if (!raw_kv_bytes.empty()) {
        entry.raw_sha256 = cyber_llama::kv::sha256_hex(raw_kv_bytes.data(), raw_kv_bytes.size());
    }

    const size_t idx = turns_.size();
    turns_.push_back(std::move(entry));
    turn_index_.emplace(turn_id, idx);
    if (!raw_kv_bytes.empty()) {
        hot_raw_kv_.emplace(turn_id, raw_kv_bytes);
    }

    next_token_start_ += token_len;
    return 0;
}

KvCodecStatus MultiTurnKvRing::push_turn_kv(
        uint32_t                     turn_id,
        uint32_t                     token_len,
        bool                         pinned,
        const std::vector<uint8_t> & raw_kv_bytes) {
    const int32_t rc = append_turn(turn_id, token_len, pinned, raw_kv_bytes);
    if (rc == 0) {
        last_codec_status_ = KvCodecStatus::Ok;
        return KvCodecStatus::Ok;
    }
    switch (rc) {
        case -1: last_codec_status_ = KvCodecStatus::InvalidArgument; break;
        case -2: last_codec_status_ = KvCodecStatus::InsufficientSamples; break;
        case -4: last_codec_status_ = KvCodecStatus::UnsupportedConfig; break;
        default: last_codec_status_ = KvCodecStatus::InvalidArgument; break;
    }
    return last_codec_status_;
}

std::vector<uint32_t> MultiTurnKvRing::spill_cold_if_needed() {
    std::vector<uint32_t> spilled;
    (void)spill_cold_with_status(spilled);
    return spilled;
}

KvCodecStatus MultiTurnKvRing::spill_cold_with_status(
        std::vector<uint32_t> & out_spilled) {
    out_spilled.clear();
    last_codec_status_ = KvCodecStatus::Ok;
    if (!initialized_) {
        last_codec_status_ = KvCodecStatus::InvalidArgument;
        return last_codec_status_;
    }

    const KvCodecStatus policy_status = validate_kv_codec_policy(codec_policy_);
    if (policy_status != KvCodecStatus::Ok) {
        last_codec_status_ = policy_status;
        return last_codec_status_;
    }

    kv::SaliencePlan plan;
    if (salience_enabled_) {
        plan = build_salience_plan_for_ring();
        for (TurnEntry & entry : turns_) {
            entry.salience_protected = turn_overlaps_retained(entry, plan);
        }
    } else {
        for (TurnEntry & entry : turns_) {
            entry.salience_protected = false;
        }
    }

    uint64_t hot_tokens = static_cast<uint64_t>(k_zone_a_);
    for (const TurnEntry & entry : turns_) {
        if (!entry.is_cold) {
            hot_tokens += static_cast<uint64_t>(entry.token_len);
        }
    }

    const bool use_policy = (codec_policy_.codec != KvCodecPolicy::Ckv2Lossless);
    const uint64_t budget = static_cast<uint64_t>(hot_token_budget_);
    for (TurnEntry & entry : turns_) {
        if (hot_tokens <= budget) {
            break;
        }
        // Zone-A is never stored in turns_, and pinned anchor turns are never evicted.
        if (entry.pinned || entry.is_cold) {
            continue;
        }
        // Opt-in KvSaliencePolicy protection: skip turns overlapping the
        // deterministic retained set (sink/anchors/recent) before spilling.
        if (entry.salience_protected) {
            continue;
        }

        auto raw_it = hot_raw_kv_.find(entry.turn_id);
        if (!use_policy) {
            // Default CKV2 lossless path is preserved byte-for-byte.
            if (raw_it != hot_raw_kv_.end()) {
                const std::vector<uint8_t> & raw = raw_it->second;
                std::vector<uint8_t> wire;
                const int32_t rc = cyber_llama::kv::ckv2_compress_bytes(
                        raw.data(), raw.size(), wire);
                if (rc != 0) {
                    // Fail closed: do not drop hot data if compression fails.
                    last_codec_status_ = KvCodecStatus::EncodeFailed;
                    break;
                }
                entry.cold_ckv2 = std::move(wire);
                entry.cold_codec = KvCodecPolicy::Ckv2Lossless;
                entry.cold_lossless = true;
                entry.cold_rank = 0u;
                entry.cold_tokens = 0u;
                entry.cold_dim = 0u;
                entry.cold_raw_bytes = raw.size();
                entry.cold_rel_frobenius_error = 0.0;
                entry.cold_fallback_status = KvCodecStatus::Ok;
                entry.cold_blocks = 0u;
                entry.cold_bits = 0u;
                entry.cold_rotated = false;
                entry.cold_residual_bound_satisfied = true;
                entry.cold_error_budget = 0.0;
                entry.cold_max_abs_error = 0.0;
                entry.cold_max_abs_residual = 0.0;
                entry.cold_cumulative_error = 0.0;
                entry.cold_cumulative_error_bound = 0.0;
                entry.cold_block_size = 0u;
                entry.cold_qjl_projections = 0u;
                entry.cold_codec_fallback_used = false;
                hot_raw_kv_.erase(raw_it);
            } else {
                entry.cold_ckv2.clear();
                entry.cold_codec = KvCodecPolicy::Ckv2Lossless;
                entry.cold_lossless = true;
                entry.cold_raw_bytes = 0u;
                entry.cold_blocks = 0u;
                entry.cold_bits = 0u;
                entry.cold_rotated = false;
                entry.cold_residual_bound_satisfied = true;
                entry.cold_error_budget = 0.0;
                entry.cold_max_abs_error = 0.0;
                entry.cold_max_abs_residual = 0.0;
                entry.cold_cumulative_error = 0.0;
                entry.cold_cumulative_error_bound = 0.0;
                entry.cold_block_size = 0u;
                entry.cold_qjl_projections = 0u;
                entry.cold_codec_fallback_used = false;
            }
            entry.is_cold = true;
            hot_tokens -= static_cast<uint64_t>(entry.token_len);
            out_spilled.push_back(entry.turn_id);
            continue;
        }

        // Opt-in codec policies (MPS/KVEC/KVQL): missing/tiny payloads fail
        // closed as typed NODATA and leave the turn hot (no data loss).
        if (raw_it == hot_raw_kv_.end() || raw_it->second.empty()) {
            last_codec_status_ = KvCodecStatus::InsufficientSamples;
            break;
        }
        const std::vector<uint8_t> & raw = raw_it->second;
        std::vector<uint8_t> wire;
        KvCodecBlockStats block_stats;
        const KvCodecStatus enc_status = compress_kv_block_policy(
                codec_policy_, raw.data(), raw.size(), entry.token_len,
                wire, &block_stats);
        if (enc_status != KvCodecStatus::Ok) {
            last_codec_status_ = enc_status;
            break;
        }
        entry.cold_ckv2 = std::move(wire);
        entry.cold_codec = block_stats.codec;
        entry.cold_lossless = block_stats.lossless;
        entry.cold_rank = block_stats.rank_used;
        entry.cold_tokens = block_stats.tokens;
        entry.cold_dim = block_stats.dim;
        entry.cold_raw_bytes = raw.size();
        entry.cold_rel_frobenius_error = block_stats.rel_frobenius_error;
        entry.cold_fallback_status = block_stats.fallback_used
                ? block_stats.fallback_status : KvCodecStatus::Ok;
        entry.cold_blocks = block_stats.blocks;
        entry.cold_bits = block_stats.bits_used;
        entry.cold_rotated = block_stats.rotated;
        entry.cold_residual_bound_satisfied = block_stats.residual_bound_satisfied;
        entry.cold_error_budget = block_stats.max_rel_error;
        entry.cold_max_abs_error = block_stats.max_abs_error;
        entry.cold_max_abs_residual = block_stats.max_abs_residual;
        entry.cold_cumulative_error = block_stats.cumulative_error;
        entry.cold_cumulative_error_bound = block_stats.cumulative_error_bound;
        entry.cold_block_size = block_stats.block_size_used;
        entry.cold_qjl_projections = block_stats.qjl_projections;
        entry.cold_codec_fallback_used = block_stats.codec_fallback_used;
        entry.cold_stack_top_codec = block_stats.stack_top_codec;
        entry.cold_stack_front_stage = block_stats.stack_front_stage;
        entry.cold_stack_mid_stage = block_stats.stack_mid_stage;
        entry.cold_stack_back_stage = block_stats.stack_back_stage;
        entry.cold_stack_residual_tag = block_stats.stack_residual_tag;
        entry.cold_stack_plan_digest = block_stats.stack_plan_digest;
        entry.cold_stack_wire_entropy = block_stats.stack_wire_entropy_wrapped;
        entry.cold_stack_head_shared = block_stats.stack_head_shared;
        entry.cold_stack_outlier_split = block_stats.stack_outlier_split;
        entry.cold_stack_entropy_stage_used = block_stats.stack_entropy_stage_used;
        entry.cold_bits_min = block_stats.bits_used_min;
        entry.cold_entropy_used = block_stats.entropy_used;
        entry.cold_outlier_used = block_stats.outlier_used;
        entry.cold_outlier_blocks = block_stats.outlier_blocks;
        entry.cold_entropy_rows = block_stats.entropy_rows;
        entry.cold_rle_rows = block_stats.rle_rows;
        entry.cold_huffman_rows = block_stats.huffman_rows;
        entry.cold_raw_rows = block_stats.raw_rows;
        entry.cold_rice_tiles = block_stats.rice_tiles;
        entry.cold_raw_tiles = block_stats.raw_tiles;
        entry.cold_meta_bytes = block_stats.meta_bytes;
        entry.cold_payload_bytes = block_stats.payload_bytes;
        for (uint32_t i = 0u; i < kvmp::kKvMpWidthLevels; ++i) {
            entry.cold_width_counts[i] = block_stats.width_counts[i];
        }
        entry.cold_auto_selected = block_stats.auto_selected;
        entry.cold_auto_selected_codec = block_stats.auto_selected_codec;
        entry.cold_auto_candidate_index = block_stats.auto_candidate_index;
        entry.cold_auto_candidates = block_stats.auto_candidates_evaluated;
        entry.cold_auto_feasible = block_stats.auto_candidates_feasible;
        entry.cold_auto_plan_digest = block_stats.auto_plan_digest;
        hot_raw_kv_.erase(raw_it);

        entry.is_cold = true;
        hot_tokens -= static_cast<uint64_t>(entry.token_len);
        out_spilled.push_back(entry.turn_id);
    }

    return last_codec_status_;
}

int32_t MultiTurnKvRing::restore_turn(uint32_t turn_id, std::vector<uint8_t> & out_raw_kv) {
    out_raw_kv.clear();
    if (!initialized_) {
        last_codec_status_ = KvCodecStatus::InvalidArgument;
        return -1;
    }

    const TurnEntry * entry = find_turn(turn_id);
    if (!entry) {
        last_codec_status_ = KvCodecStatus::MissingTurn;
        return -1;
    }

    if (!entry->is_cold) {
        auto raw_it = hot_raw_kv_.find(turn_id);
        if (raw_it == hot_raw_kv_.end()) {
            last_codec_status_ = KvCodecStatus::MissingPayload;
            return -2;
        }
        const std::vector<uint8_t> & raw = raw_it->second;
        if (entry->raw_sha256.empty() ||
            cyber_llama::kv::sha256_hex(raw.data(), raw.size()) != entry->raw_sha256) {
            last_codec_status_ = KvCodecStatus::TamperDetected;
            return -5;
        }
        out_raw_kv = raw;
        last_codec_status_ = KvCodecStatus::Ok;
        return 0;
    }

    if (entry->cold_ckv2.empty()) {
        last_codec_status_ = KvCodecStatus::MissingPayload;
        return -3;
    }

    // R345 adaptive auto identity: the recorded plan metadata must be
    // self-consistent before any wire is trusted. A zero digest/count or a
    // chosen-codec mismatch means the turn metadata was tampered with.
    {
        const bool auto_meta_present =
                entry->cold_auto_candidates != 0u ||
                entry->cold_auto_plan_digest != 0u;
        if (entry->cold_auto_selected != auto_meta_present) {
            last_codec_status_ = KvCodecStatus::MetadataMismatch;
            return -4;
        }
        if (entry->cold_auto_selected) {
            if (entry->cold_auto_selected_codec != entry->cold_codec ||
                entry->cold_auto_candidates == 0u ||
                entry->cold_auto_plan_digest == 0u ||
                entry->cold_auto_candidate_index >=
                        entry->cold_auto_candidates) {
                last_codec_status_ = KvCodecStatus::MetadataMismatch;
                return -4;
            }
        }
    }

    if (entry->cold_codec == KvCodecPolicy::Ckv2Lossless) {
        // Default CKV2 path: exact legacy behavior and return codes.
        std::vector<uint8_t> decoded;
        const int32_t rc = cyber_llama::kv::ckv2_decompress_bytes(
                entry->cold_ckv2.data(), entry->cold_ckv2.size(), decoded);
        if (rc != 0) {
            last_codec_status_ = KvCodecStatus::MalformedWire;
            return -4;
        }
        if (entry->raw_sha256.empty() ||
            cyber_llama::kv::sha256_hex(decoded.data(), decoded.size()) != entry->raw_sha256) {
            last_codec_status_ = KvCodecStatus::TamperDetected;
            return -5;
        }
        out_raw_kv = std::move(decoded);
        last_codec_status_ = KvCodecStatus::Ok;
        return 0;
    }

    std::vector<uint8_t> decoded;
    KvCodecBlockStats block_stats;
    const KvCodecStatus dec_status = restore_kv_block_policy(
            entry->cold_ckv2.data(), entry->cold_ckv2.size(),
            decoded, &block_stats);
    if (dec_status != KvCodecStatus::Ok) {
        last_codec_status_ = dec_status;
        return (dec_status == KvCodecStatus::TamperDetected) ? -5 : -4;
    }
    const bool is_new_codec =
            entry->cold_codec == KvCodecPolicy::KvErrorCompensated ||
            entry->cold_codec == KvCodecPolicy::KvQuantLadder ||
            entry->cold_codec == KvCodecPolicy::AstrSpectralTensor ||
            entry->cold_codec == KvCodecPolicy::ShardKv ||
            entry->cold_codec == KvCodecPolicy::ComposedStack ||
            entry->cold_codec == KvCodecPolicy::KvRotEntropy ||
            entry->cold_codec == KvCodecPolicy::KvMixedPrecision;
    if (is_new_codec) {
        if (block_stats.codec != entry->cold_codec ||
            block_stats.lossless != entry->cold_lossless ||
            (entry->cold_raw_bytes != 0u &&
             decoded.size() != entry->cold_raw_bytes)) {
            last_codec_status_ = (block_stats.codec != entry->cold_codec ||
                                  block_stats.lossless != entry->cold_lossless)
                    ? KvCodecStatus::MetadataMismatch
                    : KvCodecStatus::MalformedWire;
            return -4;
        }
        if ((block_stats.tokens != 0u &&
             block_stats.tokens != entry->cold_tokens) ||
            (block_stats.dim != 0u &&
             block_stats.dim != entry->cold_dim) ||
            block_stats.rank_used != entry->cold_rank ||
            block_stats.blocks != entry->cold_blocks ||
            block_stats.block_size_used != entry->cold_block_size ||
            block_stats.qjl_projections != entry->cold_qjl_projections ||
            block_stats.bits_used != entry->cold_bits ||
            block_stats.rotated != entry->cold_rotated) {
            last_codec_status_ = KvCodecStatus::MetadataMismatch;
            return -4;
        }
        if (entry->cold_codec == KvCodecPolicy::ComposedStack) {
            if (block_stats.stack_top_codec != entry->cold_stack_top_codec ||
                block_stats.stack_front_stage != entry->cold_stack_front_stage ||
                block_stats.stack_mid_stage != entry->cold_stack_mid_stage ||
                block_stats.stack_back_stage != entry->cold_stack_back_stage ||
                block_stats.stack_residual_tag !=
                        entry->cold_stack_residual_tag ||
                block_stats.stack_plan_digest != entry->cold_stack_plan_digest ||
                block_stats.stack_wire_entropy_wrapped !=
                        entry->cold_stack_wire_entropy ||
                block_stats.stack_head_shared != entry->cold_stack_head_shared ||
                block_stats.stack_outlier_split !=
                        entry->cold_stack_outlier_split ||
                block_stats.stack_entropy_stage_used !=
                        entry->cold_stack_entropy_stage_used) {
                last_codec_status_ = KvCodecStatus::MetadataMismatch;
                return -4;
            }
        }
        if (entry->cold_codec == KvCodecPolicy::KvRotEntropy) {
            if (block_stats.bits_used_min != entry->cold_bits_min ||
                block_stats.entropy_used != entry->cold_entropy_used ||
                block_stats.outlier_used != entry->cold_outlier_used ||
                block_stats.outlier_blocks != entry->cold_outlier_blocks ||
                block_stats.entropy_rows != entry->cold_entropy_rows ||
                block_stats.rle_rows != entry->cold_rle_rows ||
                block_stats.huffman_rows != entry->cold_huffman_rows ||
                block_stats.raw_rows != entry->cold_raw_rows ||
                block_stats.meta_bytes != entry->cold_meta_bytes ||
                block_stats.payload_bytes != entry->cold_payload_bytes ||
                block_stats.codec_fallback_used !=
                        entry->cold_codec_fallback_used) {
                last_codec_status_ = KvCodecStatus::MetadataMismatch;
                return -4;
            }
        }
        if (entry->cold_codec == KvCodecPolicy::KvMixedPrecision) {
            if (block_stats.bits_used_min != entry->cold_bits_min ||
                block_stats.rice_tiles != entry->cold_rice_tiles ||
                block_stats.raw_tiles != entry->cold_raw_tiles ||
                block_stats.meta_bytes != entry->cold_meta_bytes ||
                block_stats.payload_bytes != entry->cold_payload_bytes ||
                block_stats.codec_fallback_used !=
                        entry->cold_codec_fallback_used) {
                last_codec_status_ = KvCodecStatus::MetadataMismatch;
                return -4;
            }
            for (uint32_t i = 0u; i < kvmp::kKvMpWidthLevels; ++i) {
                if (block_stats.width_counts[i] != entry->cold_width_counts[i]) {
                    last_codec_status_ = KvCodecStatus::MetadataMismatch;
                    return -4;
                }
            }
        }
        if (!entry->cold_residual_bound_satisfied ||
            !block_stats.residual_bound_satisfied) {
            last_codec_status_ = KvCodecStatus::ResidualBoundViolated;
            return -4;
        }
        if (entry->cold_lossless) {
            if (entry->raw_sha256.empty() ||
                cyber_llama::kv::sha256_hex(decoded.data(), decoded.size()) !=
                        entry->raw_sha256) {
                last_codec_status_ = KvCodecStatus::TamperDetected;
                return -5;
            }
        } else {
            if (!std::isfinite(entry->cold_rel_frobenius_error) ||
                entry->cold_rel_frobenius_error < 0.0 ||
                !std::isfinite(entry->cold_error_budget) ||
                entry->cold_error_budget < 0.0 ||
                entry->cold_rel_frobenius_error >
                        entry->cold_error_budget + 1e-9) {
                last_codec_status_ = KvCodecStatus::MetadataMismatch;
                return -4;
            }
        }
    } else if (!entry->cold_lossless && !block_stats.lossless) {
        if (entry->cold_raw_bytes != 0u &&
            decoded.size() != entry->cold_raw_bytes) {
            last_codec_status_ = KvCodecStatus::MalformedWire;
            return -4;
        }
    } else {
        if (entry->raw_sha256.empty() ||
            cyber_llama::kv::sha256_hex(decoded.data(), decoded.size()) != entry->raw_sha256) {
            last_codec_status_ = KvCodecStatus::TamperDetected;
            return -5;
        }
    }
    out_raw_kv = std::move(decoded);
    last_codec_status_ = KvCodecStatus::Ok;
    return 0;
}

KvCodecStatus MultiTurnKvRing::restore_turn_status(
        uint32_t               turn_id,
        std::vector<uint8_t> & out_raw_kv) {
    const int32_t rc = restore_turn(turn_id, out_raw_kv);
    if (rc == 0) {
        return KvCodecStatus::Ok;
    }
    return last_codec_status_;
}

MultiTurnKvStats MultiTurnKvRing::stats() const {
    MultiTurnKvStats s;
    if (!initialized_) {
        return s;
    }

    s.zone_a_tokens     = k_zone_a_;
    s.hot_tokens        = k_zone_a_;
    s.total_turns_seen  = turns_.size();
    s.zone_a_intact     = true;
    s.all_pinned_intact = true;
    s.salience_enabled  = salience_enabled_;
    s.salience_retention_ratio = 0.0;
    s.salient_protected_turns  = 0;
    s.codec_policy      = codec_policy_.codec;
    s.last_codec_status = last_codec_status_;
    s.mps_turns         = 0;
    s.mps_lossless_turns = 0;
    s.kvec_turns        = 0;
    s.kvec_lossless_turns = 0;
    s.kvquant_turns     = 0;
    s.kvquant_lossless_turns = 0;
    s.astr_turns        = 0;
    s.astr_lossless_turns = 0;
    s.shard_turns       = 0;
    s.shard_lossless_turns = 0;
    s.composed_turns    = 0;
    s.composed_lossless_turns = 0;
    s.composed_fallback_turns = 0;
    s.kvrot_turns       = 0;
    s.kvrot_lossless_turns = 0;
    s.kvrot_fallback_turns = 0;
    s.kvmp_turns        = 0;
    s.kvmp_lossless_turns = 0;
    s.kvmp_fallback_turns = 0;
    s.auto_turns        = 0;
    s.auto_lossless_turns = 0;
    s.auto_fallback_turns = 0;
    s.auto_candidates_evaluated = 0;
    s.auto_plan_changes = 0;
    s.cold_raw_bytes    = 0;
    s.cold_ratio        = 0.0;
    s.max_rel_frobenius_error = 0.0;
    s.max_abs_error     = 0.0;
    s.max_abs_residual  = 0.0;
    s.max_rank_used     = 0;

    kv::SaliencePlan plan;
    if (salience_enabled_) {
        plan = build_salience_plan_for_ring();
        s.salience_retention_ratio = plan.retention_ratio;
    }

    std::vector<uint64_t> auto_digests;

    for (const TurnEntry & entry : turns_) {
        if (entry.token_start < k_zone_a_) {
            s.zone_a_intact = false;
        }
        if (entry.pinned) {
            ++s.pinned_turns;
            if (entry.is_cold) {
                s.all_pinned_intact = false;
            }
        }
        if (salience_enabled_ && turn_overlaps_retained(entry, plan)) {
            ++s.salient_protected_turns;
        }
        if (entry.is_cold) {
            ++s.cold_turns;
            s.cold_bytes += entry.cold_ckv2.size();
            s.cold_raw_bytes += entry.cold_raw_bytes;
            if (entry.cold_codec == KvCodecPolicy::MpsLowRank) {
                ++s.mps_turns;
                if (entry.cold_lossless) {
                    ++s.mps_lossless_turns;
                }
                if (entry.cold_rank > s.max_rank_used) {
                    s.max_rank_used = entry.cold_rank;
                }
                if (entry.cold_rel_frobenius_error > s.max_rel_frobenius_error) {
                    s.max_rel_frobenius_error = entry.cold_rel_frobenius_error;
                }
            } else if (entry.cold_codec == KvCodecPolicy::KvErrorCompensated) {
                ++s.kvec_turns;
                if (entry.cold_lossless) {
                    ++s.kvec_lossless_turns;
                }
                if (entry.cold_rel_frobenius_error > s.max_rel_frobenius_error) {
                    s.max_rel_frobenius_error = entry.cold_rel_frobenius_error;
                }
            } else if (entry.cold_codec == KvCodecPolicy::KvQuantLadder) {
                ++s.kvquant_turns;
                if (entry.cold_lossless) {
                    ++s.kvquant_lossless_turns;
                }
                if (entry.cold_rel_frobenius_error > s.max_rel_frobenius_error) {
                    s.max_rel_frobenius_error = entry.cold_rel_frobenius_error;
                }
            } else if (entry.cold_codec == KvCodecPolicy::AstrSpectralTensor) {
                ++s.astr_turns;
                if (entry.cold_lossless) {
                    ++s.astr_lossless_turns;
                }
                if (entry.cold_rank > s.max_rank_used) {
                    s.max_rank_used = entry.cold_rank;
                }
                if (entry.cold_rel_frobenius_error > s.max_rel_frobenius_error) {
                    s.max_rel_frobenius_error = entry.cold_rel_frobenius_error;
                }
            } else if (entry.cold_codec == KvCodecPolicy::ShardKv) {
                ++s.shard_turns;
                if (entry.cold_lossless) {
                    ++s.shard_lossless_turns;
                }
                if (entry.cold_rank > s.max_rank_used) {
                    s.max_rank_used = entry.cold_rank;
                }
                if (entry.cold_rel_frobenius_error > s.max_rel_frobenius_error) {
                    s.max_rel_frobenius_error = entry.cold_rel_frobenius_error;
                }
            } else if (entry.cold_codec == KvCodecPolicy::ComposedStack) {
                ++s.composed_turns;
                if (entry.cold_lossless) {
                    ++s.composed_lossless_turns;
                }
                if (entry.cold_codec_fallback_used) {
                    ++s.composed_fallback_turns;
                }
                if (entry.cold_rank > s.max_rank_used) {
                    s.max_rank_used = entry.cold_rank;
                }
                if (entry.cold_rel_frobenius_error > s.max_rel_frobenius_error) {
                    s.max_rel_frobenius_error = entry.cold_rel_frobenius_error;
                }
            } else if (entry.cold_codec == KvCodecPolicy::KvRotEntropy) {
                ++s.kvrot_turns;
                if (entry.cold_lossless) {
                    ++s.kvrot_lossless_turns;
                }
                if (entry.cold_codec_fallback_used) {
                    ++s.kvrot_fallback_turns;
                }
                if (entry.cold_rel_frobenius_error > s.max_rel_frobenius_error) {
                    s.max_rel_frobenius_error = entry.cold_rel_frobenius_error;
                }
            } else if (entry.cold_codec == KvCodecPolicy::KvMixedPrecision) {
                ++s.kvmp_turns;
                if (entry.cold_lossless) {
                    ++s.kvmp_lossless_turns;
                }
                if (entry.cold_codec_fallback_used) {
                    ++s.kvmp_fallback_turns;
                }
                if (entry.cold_rel_frobenius_error > s.max_rel_frobenius_error) {
                    s.max_rel_frobenius_error = entry.cold_rel_frobenius_error;
                }
            }
            if (entry.cold_auto_selected) {
                ++s.auto_turns;
                if (entry.cold_lossless) {
                    ++s.auto_lossless_turns;
                }
                if (entry.cold_fallback_status != KvCodecStatus::Ok) {
                    ++s.auto_fallback_turns;
                }
                s.auto_candidates_evaluated += entry.cold_auto_candidates;
                if (entry.cold_auto_plan_digest != 0u &&
                    std::find(auto_digests.begin(), auto_digests.end(),
                              entry.cold_auto_plan_digest) ==
                            auto_digests.end()) {
                    auto_digests.push_back(entry.cold_auto_plan_digest);
                }
            }
            if (entry.cold_codec != KvCodecPolicy::Ckv2Lossless) {
                if (entry.cold_max_abs_error > s.max_abs_error) {
                    s.max_abs_error = entry.cold_max_abs_error;
                }
                if (entry.cold_max_abs_residual > s.max_abs_residual) {
                    s.max_abs_residual = entry.cold_max_abs_residual;
                }
            }
        } else {
            s.hot_tokens += entry.token_len;
        }
    }
    if (s.cold_bytes > 0u) {
        s.cold_ratio = static_cast<double>(s.cold_raw_bytes) /
                       static_cast<double>(s.cold_bytes);
    }
    s.auto_plan_changes = static_cast<uint32_t>(auto_digests.size());

    return s;
}

const TurnEntry * MultiTurnKvRing::find_turn(uint32_t turn_id) const {
    auto it = turn_index_.find(turn_id);
    if (it == turn_index_.end() || it->second >= turns_.size()) {
        return nullptr;
    }
    return &turns_[it->second];
}

TurnEntry * MultiTurnKvRing::find_turn_mut(uint32_t turn_id) {
    auto it = turn_index_.find(turn_id);
    if (it == turn_index_.end() || it->second >= turns_.size()) {
        return nullptr;
    }
    return &turns_[it->second];
}

// -----------------------------------------------------------------------------
// 3. ContrastiveDualSlot
// -----------------------------------------------------------------------------

int32_t ContrastiveDualSlot::init(
        llama_seq_id seq_grounded,
        llama_seq_id seq_basin,
        llama_pos    shared_prefix_len) {
    if (seq_grounded < 0 || seq_basin < 0 || seq_grounded == seq_basin) {
        return -1;
    }
    if (shared_prefix_len < 0) {
        return -2;
    }

    seq_grounded_      = seq_grounded;
    seq_basin_         = seq_basin;
    shared_prefix_len_ = shared_prefix_len;
    forks_completed_   = 0;
    pair_steps_        = 0;
    initialized_       = true;
    return 0;
}

int32_t ContrastiveDualSlot::fork_basin_from_grounded(struct llama_context * ctx) {
    if (!initialized_) {
        return -2;
    }
    if (!ctx) {
        return -1;
    }
    const uint32_t n_seq_max = llama_n_seq_max(ctx);
    if (seq_grounded_ < 0 || seq_basin_ < 0 ||
        static_cast<uint32_t>(seq_grounded_) >= n_seq_max ||
        static_cast<uint32_t>(seq_basin_) >= n_seq_max) {
        return -3;
    }
    if (shared_prefix_len_ == 0) {
        return 0;
    }
    const int32_t rc = cyber_llama_fork_shared_prefix(
            ctx, seq_grounded_, seq_basin_, 0, shared_prefix_len_);
    if (rc == 0) {
        ++forks_completed_;
    }
    return rc;
}

int32_t ContrastiveDualSlot::step_pair(
        struct llama_context * ctx,
        llama_token            tok_grounded,
        llama_pos              pos_grounded,
        llama_token            tok_basin,
        llama_pos              pos_basin) {
    if (!initialized_) {
        return -2;
    }
    if (!ctx) {
        return -1;
    }
    if (tok_grounded < 0 || tok_basin < 0 || pos_grounded < 0 || pos_basin < 0) {
        return -2;
    }

    const llama_seq_id seq_ids[2]   = { seq_grounded_, seq_basin_ };
    const llama_token  tokens[2]    = { tok_grounded, tok_basin };
    const llama_pos    positions[2] = { pos_grounded, pos_basin };

    const int32_t rc = cyber_llama_batched_parallel_decode(ctx, seq_ids, tokens, positions, 2);
    if (rc == 0) {
        ++pair_steps_;
    }
    return rc;
}

int32_t ContrastiveDualSlot::sample_contrastive(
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
        int32_t           * out_masked_count) const {
    if (!initialized_) {
        return -2;
    }
    return cyber_llama_sample_contrastive_mobilize(
            logits_main,
            logits_basin,
            n_vocab,
            banned_tokens,
            n_banned,
            contrast_lambda,
            plausibility_alpha,
            kl_budget_nats,
            out_kl_divergence,
            out_entropy_after,
            out_masked_count);
}

DualSlotStats ContrastiveDualSlot::stats() const noexcept {
    DualSlotStats s;
    s.seq_grounded      = seq_grounded_;
    s.seq_basin         = seq_basin_;
    s.shared_prefix_len = shared_prefix_len_;
    s.forks_completed   = forks_completed_;
    s.pair_steps        = pair_steps_;
    s.initialized       = initialized_;
    return s;
}

// -----------------------------------------------------------------------------
// 4. Opt-in MPS/TT-SVD KV Block Bridge
// -----------------------------------------------------------------------------

bool mps_kv_env_enabled() {
    const char * raw = std::getenv("CYBER_LLAMA_MPS_KV");
    if (!raw || raw[0] == '\0') {
        return false;
    }
    std::string v(raw);
    for (char & c : v) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    return v == "1" || v == "true" || v == "on" || v == "yes";
}

int32_t compress_block_mps(
        const float           * block,
        uint32_t                tokens,
        uint32_t                dim,
        const mps::MpsKvConfig & cfg,
        std::vector<uint8_t>   & out_wire,
        mps::MpsKvStats        * out_stats) {
    if (out_stats) {
        *out_stats = mps::MpsKvStats{};
    }
    out_wire.clear();
    if (!mps::mps_kv_config_valid(cfg)) {
        return -1;
    }
    if (!block || tokens == 0u || dim == 0u) {
        return -1;
    }

    mps::MpsKvStats local;
    const int32_t rc = mps::mps_kv_compress(
            block, tokens, dim, cfg, out_wire, &local);
    if (out_stats) {
        *out_stats = local;
    }
    if (rc != 0) {
        out_wire.clear();
        return rc;
    }
    if (out_wire.empty()) {
        out_wire.clear();
        return -4;
    }
    if (!local.bound_ok) {
        out_wire.clear();
        return -3;
    }
    if (!local.lossless && !(local.rel_frobenius_error <= cfg.max_rel_error)) {
        // Defense in depth: never accept a lossy payload over the explicit bound.
        out_wire.clear();
        return -3;
    }
    return 0;
}

int32_t restore_block_mps(
        const uint8_t      * wire,
        size_t               wire_len,
        std::vector<float> & out_block,
        uint32_t           * out_tokens,
        uint32_t           * out_dim,
        mps::MpsKvStats    * out_stats) {
    if (out_stats) {
        *out_stats = mps::MpsKvStats{};
    }
    out_block.clear();
    if (out_tokens) {
        *out_tokens = 0u;
    }
    if (out_dim) {
        *out_dim = 0u;
    }
    if (!wire || wire_len == 0u) {
        return -1;
    }

    uint32_t tokens = 0u;
    uint32_t dim = 0u;
    mps::MpsKvStats local;
    const int32_t rc = mps::mps_kv_decompress(
            wire, wire_len, out_block, &tokens, &dim, &local);
    if (out_stats) {
        *out_stats = local;
    }
    if (rc != 0) {
        out_block.clear();
        return rc;
    }
    if (tokens == 0u || dim == 0u ||
        out_block.size() != static_cast<size_t>(tokens) * static_cast<size_t>(dim)) {
        out_block.clear();
        return -5;
    }
    for (float f : out_block) {
        if (!std::isfinite(f)) {
            out_block.clear();
            return -5;
        }
    }
    if (out_tokens) {
        *out_tokens = tokens;
    }
    if (out_dim) {
        *out_dim = dim;
    }
    return 0;
}

MpsKvBridge::MpsKvBridge(mps::MpsKvConfig cfg) : cfg_(cfg) {}

int32_t MpsKvBridge::compress(
        const float         * block,
        uint32_t              tokens,
        uint32_t              dim,
        std::vector<uint8_t> & out_wire,
        mps::MpsKvStats      * out_stats) const {
    return compress_block_mps(block, tokens, dim, cfg_, out_wire, out_stats);
}

int32_t MpsKvBridge::restore(
        const uint8_t      * wire,
        size_t               wire_len,
        std::vector<float> & out_block,
        uint32_t           * out_tokens,
        uint32_t           * out_dim,
        mps::MpsKvStats    * out_stats) const {
    return restore_block_mps(wire, wire_len, out_block, out_tokens, out_dim, out_stats);
}

int32_t MpsKvBridge::compress_if_enabled(
        const float         * block,
        uint32_t              tokens,
        uint32_t              dim,
        std::vector<uint8_t> & out_wire,
        mps::MpsKvStats      * out_stats) const {
    out_wire.clear();
    if (out_stats) {
        *out_stats = mps::MpsKvStats{};
    }
    if (!mps_kv_env_enabled()) {
        return 1;
    }
    return compress_block_mps(block, tokens, dim, cfg_, out_wire, out_stats);
}

} // namespace horizon
} // namespace cyber_llama
