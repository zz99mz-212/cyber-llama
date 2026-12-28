// Paged compressed-KV memory hierarchy implementation (clean-room, R266).
//
// Classical CPU only (C++17 standard library + the completed in-tree codec
// modules kv_codec_guard, kv_quant_ladder and shard_kv). No quantum claim.

#include "cyber_llama/kv_paged_compressed.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <iomanip>
#include <limits>
#include <list>
#include <locale>
#include <sstream>
#include <utility>

namespace cyber_llama {
namespace kvpaged {

// -----------------------------------------------------------------------------
// Typed status
// -----------------------------------------------------------------------------

const char * code_reason(Code code) noexcept {
    switch (code) {
        case Code::Ok:                  return "OK";
        case Code::InvalidArgument:     return "RED:invalid-argument";
        case Code::InvalidConfig:       return "RED:invalid-config";
        case Code::NotFound:            return "NODATA:not-found";
        case Code::OwnershipDenied:     return "RED:ownership-denied";
        case Code::RightsDenied:        return "RED:rights-denied";
        case Code::BoundsExceeded:      return "RED:bounds-exceeded";
        case Code::ColdTierFull:        return "RED:cold-tier-full";
        case Code::HotTierFull:         return "RED:hot-tier-full";
        case Code::GuardRejected:       return "RED:guard-rejected";
        case Code::TamperDetected:      return "RED:tamper-detected";
        case Code::ChecksumMismatch:    return "RED:checksum-mismatch";
        case Code::ShaMismatch:         return "RED:sha-mismatch";
        case Code::CodecFailed:         return "RED:codec-failed";
        case Code::ErrorBudgetExceeded: return "RED:error-budget-exceeded";
        case Code::StaleNoRecompute:    return "NODATA:stale-no-recompute";
        case Code::RecomputeFailed:     return "RED:recompute-failed";
        case Code::Pinned:              return "RED:pinned";
        case Code::DuplicatePage:       return "RED:duplicate-page";
        case Code::Closed:              return "RED:closed";
        case Code::EmptyInput:          return "NODATA:empty-input";
    }
    return "RED:unknown-code";
}

bool code_ok(Code code) noexcept { return code == Code::Ok; }

bool code_is_nodata(Code code) noexcept {
    switch (code) {
        case Code::NotFound:
        case Code::StaleNoRecompute:
        case Code::EmptyInput:
            return true;
        default:
            return false;
    }
}

const char * page_codec_name(PageCodec codec) noexcept {
    switch (codec) {
        case PageCodec::RawF32:      return "raw-f32";
        case PageCodec::QuantLadder: return "quant-ladder";
        case PageCodec::ShardKv:     return "shard-kv";
    }
    return "unknown";
}

const char * page_codec_id(PageCodec codec) noexcept {
    switch (codec) {
        case PageCodec::RawF32:      return "raw.f32.v1";
        case PageCodec::QuantLadder: return "kvql.v1";
        case PageCodec::ShardKv:     return "shkv.v1";
    }
    return "unknown.v0";
}

const char * page_state_name(PageState state) noexcept {
    switch (state) {
        case PageState::Valid:    return "valid";
        case PageState::Stale:    return "stale";
        case PageState::Poisoned: return "poisoned";
    }
    return "unknown";
}

const char * execution_class() noexcept { return "classical-cpu"; }

const char * scope_note() noexcept {
    return "synthetic-prototype; classical CPU paging/compression only; "
           "no quantum algorithm or speedup claim";
}

// -----------------------------------------------------------------------------
// PageKey
// -----------------------------------------------------------------------------

std::string PageKey::canonical() const {
    std::string out = tenant;
    out.push_back('#');
    out += std::to_string(page);
    return out;
}

// -----------------------------------------------------------------------------
// Configuration
// -----------------------------------------------------------------------------

kvguard::GuardPolicy default_guard_policy() {
    kvguard::GuardPolicy policy;
    policy.allowed_codecs = {page_codec_id(PageCodec::RawF32),
                             page_codec_id(PageCodec::QuantLadder),
                             page_codec_id(PageCodec::ShardKv)};
    policy.limits.max_relative_error = 0.05;
    policy.required_rights = kvguard::kRightRead | kvguard::kRightDecode;
    policy.require_owner_match = true;
    policy.enforce_replay = true;
    policy.enforce_duplicate = true;
    return policy;
}

namespace {

bool codec_config_valid(const CodecConfig & codec, uint32_t tokens, uint32_t dim,
                        std::string * reason) {
    if (!std::isfinite(codec.max_rel_error) || codec.max_rel_error < 0.0 ||
        codec.max_rel_error > 1.0) {
        if (reason != nullptr) *reason = "rel-error-range";
        return false;
    }
    switch (codec.codec) {
        case PageCodec::RawF32:
            return true;
        case PageCodec::QuantLadder: {
            kvquant::KvQuantConfig q;
            q.block_size = codec.quant_block_size;
            q.bits = codec.quant_bits;
            q.mode = codec.quant_mode;
            q.rotate = codec.quant_rotate;
            q.lossless_raw = codec.force_lossless;
            if (!kvquant::kv_quant_config_valid(q)) {
                if (reason != nullptr) *reason = "quant-config";
                return false;
            }
            return true;
        }
        case PageCodec::ShardKv: {
            shardkv::ShardKvConfig s = codec.shard;
            s.max_rel_error = codec.max_rel_error;
            s.force_lossless = codec.force_lossless;
            if (!shardkv::shard_kv_config_valid(s)) {
                if (reason != nullptr) *reason = "shard-config";
                return false;
            }
            if (tokens > s.max_tokens || dim > s.max_dim ||
                static_cast<uint64_t>(tokens) * dim > s.max_elements) {
                if (reason != nullptr) *reason = "shard-shape";
                return false;
            }
            return true;
        }
    }
    if (reason != nullptr) *reason = "unknown-codec";
    return false;
}

} // namespace

bool config_valid(const Config & cfg, std::string * reason) {
    const uint64_t elements = static_cast<uint64_t>(cfg.tokens_per_page) * cfg.dim;
    if (cfg.tokens_per_page == 0 || cfg.dim == 0) {
        if (reason != nullptr) *reason = "zero-shape";
        return false;
    }
    if (elements == 0 || elements > cfg.max_page_elements ||
        elements > kMaxPageElementsHard) {
        if (reason != nullptr) *reason = "page-elements";
        return false;
    }
    if (cfg.hot_capacity_pages == 0 || cfg.hot_capacity_pages > kMaxHotCapacityPagesHard) {
        if (reason != nullptr) *reason = "hot-capacity";
        return false;
    }
    const uint64_t page_bytes = elements * sizeof(float);
    if (cfg.max_hot_bytes < page_bytes || cfg.max_hot_bytes > kMaxBytesHard) {
        if (reason != nullptr) *reason = "hot-bytes";
        return false;
    }
    if (cfg.max_pages == 0 || cfg.max_pages > kMaxPagesHard) {
        if (reason != nullptr) *reason = "max-pages";
        return false;
    }
    if (cfg.max_cold_bytes == 0 || cfg.max_cold_bytes > kMaxBytesHard) {
        if (reason != nullptr) *reason = "cold-bytes";
        return false;
    }
    if (cfg.max_event_log > kMaxEventLogEntries) {
        if (reason != nullptr) *reason = "event-log";
        return false;
    }
    if (!codec_config_valid(cfg.codec, cfg.tokens_per_page, cfg.dim, reason)) {
        return false;
    }
    const kvguard::GuardPolicy & policy = cfg.guard;
    if ((policy.required_rights & ~kvguard::kRightsKnownMask) != 0) {
        if (reason != nullptr) *reason = "guard-rights";
        return false;
    }
    const uint64_t access_rights = kvguard::kRightRead | kvguard::kRightDecode;
    if ((policy.required_rights & access_rights) != access_rights) {
        if (reason != nullptr) *reason = "guard-required-rights";
        return false;
    }
    bool codec_allowed = false;
    for (const std::string & id : policy.allowed_codecs) {
        if (id == page_codec_id(cfg.codec.codec)) codec_allowed = true;
    }
    if (!codec_allowed) {
        if (reason != nullptr) *reason = "codec-not-allowed";
        return false;
    }
    if (!std::isfinite(policy.limits.max_relative_error) ||
        policy.limits.max_relative_error < cfg.codec.max_rel_error) {
        if (reason != nullptr) *reason = "guard-error-bound";
        return false;
    }
    if (policy.limits.max_output_dim < cfg.dim ||
        policy.limits.max_output_count < cfg.dim ||
        policy.limits.max_output_bytes < page_bytes ||
        policy.limits.max_envelope_bytes < page_bytes ||
        policy.limits.max_blocks < 1) {
        if (reason != nullptr) *reason = "guard-limits";
        return false;
    }
    return true;
}

namespace {

std::string fmt_double(double value) {
    if (!std::isfinite(value)) return "nan";
    std::ostringstream os;
    os.imbue(std::locale::classic());
    os << std::setprecision(17) << value;
    return os.str();
}

} // namespace

std::string config_canonical(const Config & cfg) {
    std::ostringstream os;
    os.imbue(std::locale::classic());
    os << "kvpaged/v1"
       << ";tokens=" << cfg.tokens_per_page
       << ";dim=" << cfg.dim
       << ";hot_pages=" << cfg.hot_capacity_pages
       << ";hot_bytes=" << cfg.max_hot_bytes
       << ";max_pages=" << cfg.max_pages
       << ";cold_bytes=" << cfg.max_cold_bytes
       << ";elements=" << cfg.max_page_elements
       << ";lookahead=" << cfg.lookahead_pages
       << ";stale=" << (cfg.allow_stale_recompute ? 1 : 0)
       << ";verify=" << (cfg.verify_sha_on_fault ? 1 : 0)
       << ";enforce=" << (cfg.enforce_error_budget ? 1 : 0)
       << ";log=" << cfg.max_event_log
       << ";codec=" << page_codec_id(cfg.codec.codec)
       << ";err=" << fmt_double(cfg.codec.max_rel_error)
       << ";lossless=" << (cfg.codec.force_lossless ? 1 : 0)
       << ";fallback=" << (cfg.codec.allow_lossless_fallback ? 1 : 0)
       << ";bits=" << static_cast<unsigned>(cfg.codec.quant_bits)
       << ";block=" << cfg.codec.quant_block_size
       << ";rot=" << (cfg.codec.quant_rotate ? 1 : 0)
       << ";guard_err=" << fmt_double(cfg.guard.limits.max_relative_error)
       << ";guard_rights=" << cfg.guard.required_rights;
    return os.str();
}

// -----------------------------------------------------------------------------
// Small deterministic helpers
// -----------------------------------------------------------------------------

namespace {

constexpr size_t kF32Bytes = sizeof(float);

bool all_finite(const float * data, size_t n) {
    if (data == nullptr) return false;
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(data[i])) return false;
    }
    return true;
}

bool all_finite(const std::vector<float> & values) {
    return all_finite(values.data(), values.size());
}

void append_f32_le(std::vector<uint8_t> & out, float value) {
    uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    out.push_back(static_cast<uint8_t>(bits & 0xffu));
    out.push_back(static_cast<uint8_t>((bits >> 8) & 0xffu));
    out.push_back(static_cast<uint8_t>((bits >> 16) & 0xffu));
    out.push_back(static_cast<uint8_t>((bits >> 24) & 0xffu));
}

float read_f32_le(const uint8_t * data) {
    const uint32_t bits = static_cast<uint32_t>(data[0]) |
                          (static_cast<uint32_t>(data[1]) << 8) |
                          (static_cast<uint32_t>(data[2]) << 16) |
                          (static_cast<uint32_t>(data[3]) << 24);
    float value = 0.0f;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
}

double rel_frobenius(const std::vector<float> & reference,
                     const std::vector<float> & decoded) {
    if (reference.size() != decoded.size() || reference.empty()) {
        return std::numeric_limits<double>::infinity();
    }
    double sum_error = 0.0;
    double sum_ref = 0.0;
    for (size_t i = 0; i < reference.size(); ++i) {
        if (!std::isfinite(decoded[i])) {
            return std::numeric_limits<double>::infinity();
        }
        const double a = static_cast<double>(reference[i]);
        const double b = static_cast<double>(decoded[i]);
        const double d = a - b;
        sum_error += d * d;
        sum_ref += a * a;
    }
    if (sum_ref == 0.0) {
        return sum_error == 0.0 ? 0.0 : std::numeric_limits<double>::infinity();
    }
    return std::sqrt(sum_error / sum_ref);
}

std::string u64_hex(uint64_t value) {
    char buffer[17];
    std::snprintf(buffer, sizeof(buffer), "%016llx",
                  static_cast<unsigned long long>(value));
    return std::string(buffer);
}

uint64_t session_tag(const std::string & session) {
    return kvguard::fnv1a64(session.data(), session.size());
}

Code map_quant_status(kvquant::KvQuantStatus status) {
    switch (status) {
        case kvquant::KvQuantStatus::Ok:                       return Code::Ok;
        case kvquant::KvQuantStatus::InvalidArgument:          return Code::InvalidArgument;
        case kvquant::KvQuantStatus::ShapeMismatch:            return Code::InvalidArgument;
        case kvquant::KvQuantStatus::NonFiniteInput:           return Code::InvalidArgument;
        case kvquant::KvQuantStatus::InvalidBitWidth:          return Code::InvalidConfig;
        case kvquant::KvQuantStatus::TruncatedWire:            return Code::CodecFailed;
        case kvquant::KvQuantStatus::BadMagic:                 return Code::TamperDetected;
        case kvquant::KvQuantStatus::UnsupportedVersion:       return Code::CodecFailed;
        case kvquant::KvQuantStatus::ChecksumMismatch:         return Code::ChecksumMismatch;
        case kvquant::KvQuantStatus::MalformedPayload:         return Code::CodecFailed;
        case kvquant::KvQuantStatus::ErrorBudgetUnsatisfiable: return Code::ErrorBudgetExceeded;
    }
    return Code::CodecFailed;
}

Code map_shard_status(shardkv::ShardKvStatus status) {
    switch (status) {
        case shardkv::ShardKvStatus::Ok:                       return Code::Ok;
        case shardkv::ShardKvStatus::InvalidArgument:          return Code::InvalidArgument;
        case shardkv::ShardKvStatus::ShapeMismatch:            return Code::InvalidArgument;
        case shardkv::ShardKvStatus::NonFiniteInput:           return Code::InvalidArgument;
        case shardkv::ShardKvStatus::InvalidConfig:            return Code::InvalidConfig;
        case shardkv::ShardKvStatus::TruncatedWire:            return Code::CodecFailed;
        case shardkv::ShardKvStatus::BadMagic:                 return Code::TamperDetected;
        case shardkv::ShardKvStatus::UnsupportedVersion:       return Code::CodecFailed;
        case shardkv::ShardKvStatus::ChecksumMismatch:         return Code::ChecksumMismatch;
        case shardkv::ShardKvStatus::MalformedPayload:         return Code::CodecFailed;
        case shardkv::ShardKvStatus::ErrorBudgetUnsatisfiable: return Code::ErrorBudgetExceeded;
        case shardkv::ShardKvStatus::OverflowGuard:            return Code::BoundsExceeded;
        case shardkv::ShardKvStatus::SizeLimitExceeded:        return Code::BoundsExceeded;
    }
    return Code::CodecFailed;
}

std::string page_config_string(PageCodec codec, const CodecConfig & cfg,
                               uint32_t tokens, bool lossless) {
    std::ostringstream os;
    os.imbue(std::locale::classic());
    switch (codec) {
        case PageCodec::RawF32:
            os << "codec=raw;tokens=" << tokens;
            break;
        case PageCodec::QuantLadder:
            os << "bits=" << static_cast<unsigned>(cfg.quant_bits)
               << ";block=" << cfg.quant_block_size
               << ";codec=kvql"
               << ";lossless=" << (lossless ? 1 : 0)
               << ";rot=" << (cfg.quant_rotate ? 1 : 0)
               << ";tokens=" << tokens;
            break;
        case PageCodec::ShardKv:
            os << "codec=shkv;tokens=" << tokens;
            break;
    }
    return os.str();
}

Code encode_codec(const std::vector<float> & values, uint32_t tokens, uint32_t dim,
                  PageCodec codec, const CodecConfig & cfg,
                  std::vector<uint8_t> & wire, PageCodecStats & stats) {
    stats = PageCodecStats();
    stats.codec = codec;
    stats.raw_bytes = values.size() * kF32Bytes;

    switch (codec) {
        case PageCodec::RawF32: {
            wire.clear();
            wire.reserve(values.size() * kF32Bytes);
            for (float value : values) append_f32_le(wire, value);
            stats.lossless = true;
            stats.wire_bytes = wire.size();
            stats.rel_error = 0.0;
            stats.detail = "raw-f32-le";
            return Code::Ok;
        }
        case PageCodec::QuantLadder: {
            kvquant::KvQuantConfig q;
            q.block_size = cfg.quant_block_size;
            q.bits = cfg.quant_bits;
            q.mode = cfg.quant_mode;
            q.rotate = cfg.quant_rotate;
            q.lossless_raw = cfg.force_lossless;
            kvquant::KvQuantStats qs;
            kvquant::KvQuantStatus status =
                kvquant::kv_quant_encode(values.data(), values.size(), q, wire, &qs);
            if (status != kvquant::KvQuantStatus::Ok) {
                return map_quant_status(status);
            }
            const bool budget_miss =
                !cfg.force_lossless &&
                (qs.rel_frobenius_error > cfg.max_rel_error + 1e-12);
            if (budget_miss) {
                if (!cfg.allow_lossless_fallback) {
                    return Code::ErrorBudgetExceeded;
                }
                q.lossless_raw = true;
                status = kvquant::kv_quant_encode(values.data(), values.size(), q, wire, &qs);
                if (status != kvquant::KvQuantStatus::Ok) {
                    return map_quant_status(status);
                }
                stats.fallback_used = true;
            }
            stats.lossless = qs.lossless;
            stats.wire_bytes = qs.wire_bytes;
            stats.rel_error = qs.rel_frobenius_error;
            stats.detail = qs.rotated ? "rotated" : "plain";
            return Code::Ok;
        }
        case PageCodec::ShardKv: {
            shardkv::ShardKvConfig s = cfg.shard;
            s.max_rel_error = cfg.max_rel_error;
            s.force_lossless = cfg.force_lossless;
            shardkv::ShardKvStats ss;
            const shardkv::ShardKvStatus status = shardkv::shard_kv_encode(
                values.data(), tokens, dim, nullptr, s, wire, &ss);
            if (status != shardkv::ShardKvStatus::Ok) {
                return map_shard_status(status);
            }
            if (!cfg.force_lossless && ss.rel_frobenius_error > cfg.max_rel_error + 1e-12) {
                if (!cfg.allow_lossless_fallback) {
                    return Code::ErrorBudgetExceeded;
                }
                s.force_lossless = true;
                const shardkv::ShardKvStatus raw_status = shardkv::shard_kv_encode(
                    values.data(), tokens, dim, nullptr, s, wire, &ss);
                if (raw_status != shardkv::ShardKvStatus::Ok) {
                    return map_shard_status(raw_status);
                }
                stats.fallback_used = true;
            }
            stats.lossless = ss.lossless;
            stats.wire_bytes = ss.wire_bytes;
            stats.rel_error = ss.rel_frobenius_error;
            stats.detail = ss.lossless ? "exact-lane" : "hybrid";
            return Code::Ok;
        }
    }
    return Code::InvalidConfig;
}

Code decode_codec(PageCodec codec, const std::vector<uint8_t> & wire,
                  uint32_t tokens, uint32_t dim, std::vector<float> & out,
                  std::string & detail) {
    const size_t elements = static_cast<size_t>(tokens) * dim;
    out.clear();
    switch (codec) {
        case PageCodec::RawF32: {
            if (wire.size() != elements * kF32Bytes) {
                detail = "raw-length";
                return Code::CodecFailed;
            }
            out.resize(elements);
            for (size_t i = 0; i < elements; ++i) {
                out[i] = read_f32_le(wire.data() + i * kF32Bytes);
            }
            if (!all_finite(out)) {
                detail = "raw-non-finite";
                return Code::CodecFailed;
            }
            return Code::Ok;
        }
        case PageCodec::QuantLadder: {
            kvquant::KvQuantStats qs;
            const kvquant::KvQuantStatus status =
                kvquant::kv_quant_decode(wire.data(), wire.size(), out, &qs);
            if (status != kvquant::KvQuantStatus::Ok) {
                detail = kvquant::kv_quant_status_reason(status);
                return map_quant_status(status);
            }
            if (out.size() != elements) {
                detail = "quant-shape";
                return Code::CodecFailed;
            }
            if (!all_finite(out)) {
                detail = "quant-non-finite";
                return Code::CodecFailed;
            }
            return Code::Ok;
        }
        case PageCodec::ShardKv: {
            shardkv::ShardKvStats ss;
            uint32_t out_tokens = 0;
            uint32_t out_dim = 0;
            const shardkv::ShardKvStatus status = shardkv::shard_kv_decode(
                wire.data(), wire.size(), out, &out_tokens, &out_dim, &ss);
            if (status != shardkv::ShardKvStatus::Ok) {
                detail = shardkv::shard_kv_status_reason(status);
                return map_shard_status(status);
            }
            if (out_tokens != tokens || out_dim != dim || out.size() != elements) {
                detail = "shard-shape";
                return Code::CodecFailed;
            }
            if (!all_finite(out)) {
                detail = "shard-non-finite";
                return Code::CodecFailed;
            }
            return Code::Ok;
        }
    }
    detail = "unknown-codec";
    return Code::InvalidConfig;
}

uint64_t decode_ticks(uint64_t wire_bytes) {
    const uint64_t kib = (wire_bytes + 1023) / 1024;
    return 1 + kib * kModeledDecodeTicksKb;
}

void push_bounded(std::vector<uint64_t> & log, size_t bound, uint64_t value) {
    if (log.size() < bound) log.push_back(value);
}

} // namespace

// -----------------------------------------------------------------------------
// Impl
// -----------------------------------------------------------------------------

struct PagedCompressedKv::Impl {
    struct ColdPage {
        kvguard::OwnerKey owner;
        uint64_t session_tag = 0;
        uint64_t rights = 0;
        uint64_t nonce = 0;
        PageCodec codec = PageCodec::RawF32;
        PageState state = PageState::Valid;
        Code failure_code = Code::Ok;
        bool lossless = false;
        uint32_t tokens = 0;
        uint32_t dim = 0;
        uint64_t generation = 0;
        uint64_t raw_bytes = 0;
        uint64_t envelope_bytes = 0;
        double rel_error = 0.0;
        uint64_t checksum = 0;
        std::string envelope_sha256;
        std::vector<uint8_t> envelope;
    };

    struct HotPage {
        std::vector<float> data;
        uint64_t last_access = 0;
        uint32_t pin_count = 0;
        bool attention_critical = false;
        bool prefetched = false;
        uint64_t generation = 0;
        std::list<PageKey>::iterator lru_it;
    };

    struct BuiltPage {
        Status status;
        ColdPage record;
        std::vector<float> decoded;
    };

    Config cfg;
    bool closed = false;
    RecomputeFn recompute;

    std::map<PageKey, ColdPage> cold;
    std::map<PageKey, HotPage> hot;
    std::list<PageKey> lru; // front = most recently used
    uint64_t clock = 0;
    uint64_t nonce_seq = 0;

    mutable Metrics metrics;
    mutable std::map<std::string, TenantMetrics> tenants;

    kvguard::KvCodecGuard ingest_guard;
    kvguard::KvCodecGuard fault_guard;

    explicit Impl(const Config & config)
        : cfg(config),
          ingest_guard(config.guard),
          fault_guard(make_fault_policy(config.guard)) {}

    static kvguard::GuardPolicy make_fault_policy(kvguard::GuardPolicy policy) {
        // The cold tier is immutable and append-only; replay/duplicate
        // detection belongs to the ingest gate, not to repeated fault-ins of
        // the same stored page.
        policy.enforce_replay = false;
        policy.enforce_duplicate = false;
        return policy;
    }

    // ---- accounting -------------------------------------------------------

    uint64_t hot_bytes_total() const {
        uint64_t total = 0;
        for (const auto & entry : hot) {
            total += entry.second.data.size() * sizeof(float);
        }
        return total;
    }

    uint64_t cold_bytes_total() const {
        uint64_t total = 0;
        for (const auto & entry : cold) total += entry.second.envelope.size();
        return total;
    }

    void refresh_gauges() const {
        uint64_t cold_bytes = 0;
        uint64_t raw_bytes = 0;
        uint64_t pages = 0;
        uint64_t poisoned = 0;
        uint64_t stale = 0;
        for (const auto & entry : cold) {
            const ColdPage & page = entry.second;
            ++pages;
            cold_bytes += page.envelope.size();
            raw_bytes += page.raw_bytes;
            if (page.state == PageState::Poisoned) ++poisoned;
            if (page.state == PageState::Stale) ++stale;
        }
        uint64_t hot_bytes = 0;
        for (const auto & entry : hot) {
            hot_bytes += entry.second.data.size() * sizeof(float);
        }
        metrics.pages_live = pages;
        metrics.pages_poisoned = poisoned;
        metrics.pages_stale = stale;
        metrics.hot_pages = hot.size();
        metrics.hot_bytes = hot_bytes;
        if (hot_bytes > metrics.peak_hot_bytes) metrics.peak_hot_bytes = hot_bytes;
        metrics.cold_wire_bytes = cold_bytes;
        metrics.uncompressed_paging_bytes = raw_bytes;
        metrics.cold_ratio = raw_bytes == 0
                                 ? 0.0
                                 : static_cast<double>(cold_bytes) /
                                       static_cast<double>(raw_bytes);
        metrics.memory_saving = raw_bytes == 0 ? 0.0 : 1.0 - metrics.cold_ratio;

        for (auto & entry : tenants) {
            TenantMetrics & t = entry.second;
            t.pages = 0;
            t.hot_pages = 0;
            t.cold_bytes = 0;
            t.raw_bytes = 0;
        }
        for (const auto & entry : cold) {
            TenantMetrics & t = tenants[entry.first.tenant];
            t.tenant = entry.first.tenant;
            ++t.pages;
            t.cold_bytes += entry.second.envelope.size();
            t.raw_bytes += entry.second.raw_bytes;
        }
        for (const auto & entry : hot) {
            TenantMetrics & t = tenants[entry.first.tenant];
            t.tenant = entry.first.tenant;
            ++t.hot_pages;
        }
    }

    TenantMetrics & tenant(const std::string & name) {
        TenantMetrics & t = tenants[name];
        t.tenant = name;
        return t;
    }

    // ---- access control ---------------------------------------------------

    Status validate_access(const AccessContext & access, const ColdPage * record) const {
        std::string why;
        if (!kvguard::validate_owner_key(access.owner, &why)) {
            return Status{Code::InvalidArgument, std::string("RED:invalid-argument:") + why};
        }
        if ((access.rights & ~kvguard::kRightsKnownMask) != 0) {
            return Status{Code::RightsDenied, "RED:rights-denied:unknown-right"};
        }
        const uint64_t required =
            cfg.guard.required_rights | kvguard::kRightRead | kvguard::kRightDecode;
        if ((access.rights & required) != required) {
            return Status{Code::RightsDenied, "RED:rights-denied:insufficient"};
        }
        if (record != nullptr) {
            if (record->owner.session != access.owner.session) {
                return Status{Code::OwnershipDenied, "RED:ownership-denied:session"};
            }
            if ((record->rights & ~access.rights) != 0) {
                return Status{Code::RightsDenied, "RED:rights-denied:record"};
            }
        }
        return Status{};
    }

    static PageKey key_of(const AccessContext & access, uint64_t page) {
        return PageKey{access.owner.tenant, page};
    }

    // ---- hot tier ---------------------------------------------------------

    bool hot_can_fit(const PageKey & key, uint64_t bytes) const {
        if (hot.find(key) != hot.end()) return true;
        if (bytes > cfg.max_hot_bytes) return false;
        uint64_t pages = hot.size();
        uint64_t total = hot_bytes_total();
        if (pages < cfg.hot_capacity_pages && total + bytes <= cfg.max_hot_bytes) {
            return true;
        }
        for (auto it = lru.rbegin(); it != lru.rend(); ++it) {
            const auto found = hot.find(*it);
            if (found == hot.end()) continue;
            if (found->second.pin_count > 0 || found->second.attention_critical) continue;
            --pages;
            total -= found->second.data.size() * sizeof(float);
            if (pages < cfg.hot_capacity_pages && total + bytes <= cfg.max_hot_bytes) {
                return true;
            }
        }
        return false;
    }

    bool evict_one() {
        auto it = lru.end();
        while (it != lru.begin()) {
            --it;
            auto found = hot.find(*it);
            if (found == hot.end()) {
                lru.erase(it);
                it = lru.end();
                continue;
            }
            if (found->second.pin_count > 0 || found->second.attention_critical) {
                ++metrics.pinned_protections;
                continue;
            }
            if (found->second.prefetched) ++metrics.prefetch_wasted;
            ++metrics.evictions;
            ++tenant(it->tenant).evictions;
            metrics.modeled_ticks += kModeledEvictTicks;
            metrics.modeled_evict_ticks += kModeledEvictTicks;
            lru.erase(found->second.lru_it);
            hot.erase(found);
            return true;
        }
        return false;
    }

    Code insert_hot(const PageKey & key, std::vector<float> data, bool prefetched,
                    uint64_t generation) {
        const uint64_t bytes = data.size() * sizeof(float);
        auto existing = hot.find(key);
        if (existing != hot.end()) {
            existing->second.data = std::move(data);
            existing->second.generation = generation;
            existing->second.last_access = ++clock;
            existing->second.prefetched = prefetched;
            lru.splice(lru.begin(), lru, existing->second.lru_it);
            return Code::Ok;
        }
        while (!hot.empty() &&
               (hot.size() >= cfg.hot_capacity_pages ||
                hot_bytes_total() + bytes > cfg.max_hot_bytes)) {
            if (!evict_one()) return Code::HotTierFull;
        }
        if (hot.size() >= cfg.hot_capacity_pages ||
            hot_bytes_total() + bytes > cfg.max_hot_bytes) {
            return Code::HotTierFull;
        }
        lru.push_front(key);
        HotPage page;
        page.data = std::move(data);
        page.last_access = ++clock;
        page.prefetched = prefetched;
        page.generation = generation;
        page.lru_it = lru.begin();
        hot.emplace(key, std::move(page));
        ++metrics.hot_insertions;
        return Code::Ok;
    }

    void erase_hot(std::map<PageKey, HotPage>::iterator it) {
        lru.erase(it->second.lru_it);
        hot.erase(it);
    }

    // ---- cold record construction ----------------------------------------

    BuiltPage build_record(const kvguard::OwnerKey & owner, uint64_t rights,
                           uint32_t tokens, uint32_t dim,
                           const std::vector<float> & values,
                           uint64_t generation, PageCodec codec) {
        BuiltPage built;
        const uint64_t elements = static_cast<uint64_t>(tokens) * dim;
        if (values.size() != elements || values.empty() || !all_finite(values)) {
            built.status = Status{Code::InvalidArgument, "RED:invalid-argument:values"};
            return built;
        }
        if ((rights & ~kvguard::kRightsKnownMask) != 0) {
            built.status = Status{Code::RightsDenied, "RED:rights-denied:unknown-right"};
            return built;
        }

        std::vector<uint8_t> wire;
        PageCodecStats codec_stats;
        Code code = encode_codec(values, tokens, dim, codec, cfg.codec, wire,
                                 codec_stats);
        if (code != Code::Ok) {
            built.status = Status{code, code_reason(code)};
            return built;
        }

        // Producer != judge: the page manager independently decodes the wire
        // and measures the error instead of trusting the codec's own report.
        std::string detail;
        std::vector<float> decoded;
        code = decode_codec(codec, wire, tokens, dim, decoded, detail);
        if (code != Code::Ok) {
            built.status = Status{code, std::string(code_reason(code)) +
                                          (detail.empty() ? "" : ":" + detail)};
            return built;
        }
        const double measured = rel_frobenius(values, decoded);
        if (!std::isfinite(measured)) {
            built.status = Status{Code::CodecFailed, "RED:codec-failed:error-measure"};
            return built;
        }
        if (cfg.enforce_error_budget && measured > cfg.codec.max_rel_error + 1e-12) {
            built.status = Status{Code::ErrorBudgetExceeded,
                                  "RED:error-budget-exceeded:measured"};
            return built;
        }

        const uint64_t raw_bytes = elements * kF32Bytes;
        const uint64_t tag = session_tag(owner.session);
        const uint64_t nonce = ++nonce_seq;

        kvguard::EnvelopeSpec spec;
        spec.codec_id = page_codec_id(codec);
        spec.config = page_config_string(codec, cfg.codec, tokens,
                                         codec_stats.lossless);
        spec.output_dim = dim;
        spec.owner_tag_value = kvguard::owner_tag(owner);
        spec.session_id = tag;
        spec.nonce = nonce;
        spec.rights = rights;
        kvguard::GuardBlockSpec block;
        block.payload = wire;
        block.wire_raw_len = static_cast<uint32_t>(raw_bytes);
        block.wire_enc_len = static_cast<uint32_t>(wire.size());
        block.wire_dim = dim;
        block.wire_relative_error = measured;
        spec.blocks.push_back(std::move(block));

        std::vector<uint8_t> envelope;
        std::string envelope_detail;
        const kvguard::GuardCode envelope_code =
            kvguard::build_envelope(spec, envelope, &envelope_detail);
        if (envelope_code != kvguard::GuardCode::Ok) {
            built.status = Status{Code::TamperDetected,
                                  std::string("RED:tamper-detected:envelope:") +
                                      kvguard::guard_code_reason(envelope_code)};
            return built;
        }

        kvguard::GuardContext context;
        context.owner = owner;
        context.session_id = tag;
        context.granted_rights = rights;
        const kvguard::GuardResult guarded = ingest_guard.inspect(envelope, context);
        if (!guarded.ok()) {
            Code mapped = Code::GuardRejected;
            switch (guarded.code) {
                case kvguard::GuardCode::UnauthorizedSession:
                    mapped = Code::OwnershipDenied;
                    break;
                case kvguard::GuardCode::RightsDenied:
                    mapped = Code::RightsDenied;
                    break;
                case kvguard::GuardCode::ErrorBoundExceeded:
                    mapped = Code::ErrorBudgetExceeded;
                    break;
                case kvguard::GuardCode::ChecksumMismatch:
                case kvguard::GuardCode::ShaMismatch:
                case kvguard::GuardCode::NonCanonical:
                    mapped = Code::TamperDetected;
                    break;
                default:
                    mapped = Code::GuardRejected;
                    break;
            }
            built.status = Status{mapped, std::string(code_reason(mapped)) +
                                            ":guard:" + guarded.reason};
            return built;
        }

        ColdPage record;
        record.owner = owner;
        record.session_tag = tag;
        record.rights = rights;
        record.nonce = nonce;
        record.codec = codec;
        record.state = PageState::Valid;
        record.failure_code = Code::Ok;
        record.lossless = codec_stats.lossless;
        record.tokens = tokens;
        record.dim = dim;
        record.generation = generation;
        record.raw_bytes = raw_bytes;
        record.envelope_bytes = envelope.size();
        record.rel_error = measured;
        record.checksum = kvguard::fnv1a64(envelope.data(), envelope.size());
        record.envelope_sha256 = kvguard::sha256_hex(envelope.data(), envelope.size());
        record.envelope = std::move(envelope);

        built.record = std::move(record);
        built.decoded = std::move(decoded);
        built.status = Status{};
        return built;
    }

    // ---- fault-in ---------------------------------------------------------

    Code load_cold(const ColdPage & record, std::vector<float> & out,
                   std::string & detail, uint64_t & ticks, bool & tampered) {
        ticks = 0;
        tampered = false;
        if (record.envelope.size() != record.envelope_bytes) {
            detail = "envelope-length";
            tampered = true;
            ticks = kModeledGuardTicks;
            metrics.modeled_guard_ticks += kModeledGuardTicks;
            return Code::TamperDetected;
        }
        const uint64_t checksum =
            kvguard::fnv1a64(record.envelope.data(), record.envelope.size());
        if (checksum != record.checksum) {
            detail = "record-checksum";
            tampered = true;
            ticks = kModeledGuardTicks;
            metrics.modeled_guard_ticks += kModeledGuardTicks;
            return Code::ChecksumMismatch;
        }
        if (cfg.verify_sha_on_fault) {
            const std::string sha =
                kvguard::sha256_hex(record.envelope.data(), record.envelope.size());
            if (sha != record.envelope_sha256) {
                detail = "record-sha";
                tampered = true;
                ticks = kModeledGuardTicks;
                metrics.modeled_guard_ticks += kModeledGuardTicks;
                return Code::ShaMismatch;
            }
        }

        ticks += kModeledGuardTicks;
        metrics.modeled_guard_ticks += kModeledGuardTicks;
        kvguard::GuardContext context;
        context.owner = record.owner;
        context.session_id = record.session_tag;
        context.granted_rights = record.rights;
        const kvguard::GuardResult guarded = fault_guard.inspect(record.envelope, context);
        if (!guarded.ok()) {
            detail = guarded.reason;
            switch (guarded.code) {
                case kvguard::GuardCode::ChecksumMismatch:
                case kvguard::GuardCode::ShaMismatch:
                case kvguard::GuardCode::UnauthorizedSession:
                case kvguard::GuardCode::RightsDenied:
                case kvguard::GuardCode::NonCanonical:
                case kvguard::GuardCode::BadMagic:
                case kvguard::GuardCode::UnsupportedVersion:
                case kvguard::GuardCode::Truncated:
                    tampered = true;
                    return Code::TamperDetected;
                case kvguard::GuardCode::ErrorBoundExceeded:
                    return Code::ErrorBudgetExceeded;
                default:
                    return Code::GuardRejected;
            }
        }
        if (guarded.blocks.size() != 1) {
            detail = "guard-block-count";
            tampered = true;
            return Code::TamperDetected;
        }
        if (guarded.codec_id != page_codec_id(record.codec) ||
            guarded.output_dim != record.dim ||
            guarded.blocks[0].raw_len != record.raw_bytes) {
            detail = "guard-metadata";
            tampered = true;
            return Code::TamperDetected;
        }
        if (cfg.enforce_error_budget &&
            guarded.max_relative_error > cfg.codec.max_rel_error + 1e-12) {
            detail = "guard-error-budget";
            return Code::ErrorBudgetExceeded;
        }

        ticks += decode_ticks(guarded.blocks[0].payload.size());
        metrics.modeled_decode_ticks +=
            decode_ticks(guarded.blocks[0].payload.size());
        return decode_codec(record.codec, guarded.blocks[0].payload, record.tokens,
                            record.dim, out, detail);
    }

    void poison(ColdPage & record, Code code, bool tampered, bool guard_rejected,
                const std::string & tenant_name) {
        record.state = PageState::Poisoned;
        record.failure_code = code;
        ++metrics.decompress_failures;
        if (tampered) ++metrics.tamper_detections;
        if (guard_rejected) ++metrics.guard_rejections;
        ++tenant(tenant_name).errors;
    }

    void erase_hot_for(const PageKey & key) {
        const auto found = hot.find(key);
        if (found != hot.end()) erase_hot(found);
    }

    bool recover(const PageKey & key, ColdPage & record, std::vector<float> & out,
                 GetResult & result) {
        if (!cfg.allow_stale_recompute || !recompute) {
            return false;
        }
        std::vector<float> fresh;
        const Status recomputed = recompute(key, record.tokens, record.dim, fresh);
        const uint64_t elements =
            static_cast<uint64_t>(record.tokens) * record.dim;
        if (!recomputed.ok() || fresh.size() != elements || !all_finite(fresh)) {
            ++metrics.stale_failures;
            ++tenant(key.tenant).errors;
            result.status = Status{Code::RecomputeFailed,
                                   "RED:recompute-failed:callback"};
            return false;
        }
        BuiltPage rebuilt = build_record(record.owner, record.rights, record.tokens,
                                         record.dim, fresh, record.generation + 1,
                                         record.codec);
        if (!rebuilt.status.ok()) {
            ++metrics.stale_failures;
            ++tenant(key.tenant).errors;
            result.status = Status{Code::RecomputeFailed,
                                   std::string("RED:recompute-failed:") +
                                       rebuilt.status.reason};
            return false;
        }
        if (!hot_can_fit(key, rebuilt.decoded.size() * sizeof(float))) {
            result.status = Status{Code::HotTierFull, code_reason(Code::HotTierFull)};
            return false;
        }
        const Code hot_code = insert_hot(key, rebuilt.decoded, false,
                                         rebuilt.record.generation);
        if (hot_code != Code::Ok) {
            result.status = Status{hot_code, code_reason(hot_code)};
            return false;
        }
        record = std::move(rebuilt.record);
        out = std::move(rebuilt.decoded);
        ++metrics.stale_recomputes;
        result.recomputed = true;
        return true;
    }

    // ---- lookup -----------------------------------------------------------

    std::map<PageKey, ColdPage>::iterator find_cold(const AccessContext & access,
                                                    uint64_t page) {
        return cold.find(key_of(access, page));
    }

    std::map<PageKey, ColdPage>::const_iterator find_cold(
        const AccessContext & access, uint64_t page) const {
        return cold.find(key_of(access, page));
    }
};

// -----------------------------------------------------------------------------
// Manager
// -----------------------------------------------------------------------------

PagedCompressedKv::PagedCompressedKv(const Config & cfg)
    : impl_(new Impl(cfg)) {}

PagedCompressedKv::~PagedCompressedKv() = default;

CreateResult PagedCompressedKv::create(const Config & cfg) {
    CreateResult result;
    std::string reason;
    if (!config_valid(cfg, &reason)) {
        result.status = Status{Code::InvalidConfig,
                               std::string("RED:invalid-config") +
                                   (reason.empty() ? "" : ":" + reason)};
        return result;
    }
    result.manager.reset(new PagedCompressedKv(cfg));
    result.status = Status{};
    return result;
}

const Config & PagedCompressedKv::config() const { return impl_->cfg; }

void PagedCompressedKv::set_recompute_fn(RecomputeFn fn) {
    impl_->recompute = std::move(fn);
}

StoreResult PagedCompressedKv::store_page(const AccessContext & access, uint64_t page,
                                          const float * data, bool pin, bool replace) {
    return store_page_with_codec(access, page, data, impl_->cfg.codec.codec, pin,
                                 replace);
}

StoreResult PagedCompressedKv::store_page_with_codec(const AccessContext & access,
                                                     uint64_t page,
                                                     const float * data,
                                                     PageCodec codec, bool pin,
                                                     bool replace) {
    StoreResult result;
    Impl & impl = *impl_;
    const std::string & tenant_name = access.owner.tenant;

    auto reject = [&](Status status) {
        ++impl.metrics.store_rejections;
        ++impl.tenant(tenant_name).errors;
        result.status = std::move(status);
        return result;
    };

    if (impl.closed) return reject(Status{Code::Closed, code_reason(Code::Closed)});
    if (data == nullptr) {
        return reject(Status{Code::InvalidArgument,
                             "RED:invalid-argument:null-data"});
    }
    Status allowed = impl.validate_access(access, nullptr);
    if (!allowed.ok()) return reject(allowed);
    bool codec_allowed = false;
    for (const std::string & id : impl.cfg.guard.allowed_codecs) {
        if (id == page_codec_id(codec)) codec_allowed = true;
    }
    if (!codec_allowed) {
        return reject(Status{Code::GuardRejected,
                             "RED:guard-rejected:codec-not-allowed"});
    }

    const uint32_t tokens = impl.cfg.tokens_per_page;
    const uint32_t dim = impl.cfg.dim;
    const uint64_t elements = static_cast<uint64_t>(tokens) * dim;
    std::vector<float> values(data, data + elements);
    if (!all_finite(values)) {
        return reject(Status{Code::InvalidArgument,
                             "RED:invalid-argument:non-finite"});
    }

    const PageKey key = Impl::key_of(access, page);
    auto existing = impl.cold.find(key);
    if (existing != impl.cold.end()) {
        Status owner_ok = impl.validate_access(access, &existing->second);
        if (!owner_ok.ok()) return reject(owner_ok);
        if (!replace) {
            return reject(Status{Code::DuplicatePage, code_reason(Code::DuplicatePage)});
        }
    }

    const uint64_t generation = existing != impl.cold.end()
                                    ? existing->second.generation + 1
                                    : 1;
    Impl::BuiltPage built = impl.build_record(access.owner, access.rights, tokens, dim,
                                              values, generation, codec);
    if (!built.status.ok()) return reject(built.status);

    const uint64_t old_envelope =
        existing != impl.cold.end() ? existing->second.envelope.size() : 0;
    if (existing == impl.cold.end() && impl.cold.size() >= impl.cfg.max_pages) {
        return reject(Status{Code::BoundsExceeded,
                             "RED:bounds-exceeded:max-pages"});
    }
    if (impl.cold_bytes_total() - old_envelope + built.record.envelope.size() >
        impl.cfg.max_cold_bytes) {
        return reject(Status{Code::ColdTierFull, "RED:cold-tier-full:bytes"});
    }
    if (!impl.hot_can_fit(key, built.decoded.size() * sizeof(float))) {
        return reject(Status{Code::HotTierFull, "RED:hot-tier-full:pinned"});
    }

    if (pin) {
        const auto hot_it = impl.hot.find(key);
        if (hot_it != impl.hot.end() &&
            hot_it->second.pin_count == std::numeric_limits<uint32_t>::max()) {
            return reject(Status{Code::BoundsExceeded,
                                 "RED:bounds-exceeded:pin-count"});
        }
    }
    const Code hot_code = impl.insert_hot(key, built.decoded, false, generation);
    if (hot_code != Code::Ok) {
        return reject(Status{hot_code, code_reason(hot_code)});
    }
    if (pin) {
        ++impl.hot.find(key)->second.pin_count;
    }

    const bool replaced = existing != impl.cold.end();
    if (replaced) {
        existing->second = std::move(built.record);
        ++impl.metrics.replacements;
    } else {
        impl.cold.emplace(key, std::move(built.record));
    }
    ++impl.metrics.stores;

    const Impl::ColdPage & record = impl.cold.find(key)->second;
    result.status = Status{};
    result.replaced = replaced;
    result.codec = record.codec;
    result.lossless = record.lossless;
    result.hot = true;
    result.tokens = record.tokens;
    result.dim = record.dim;
    result.raw_bytes = record.raw_bytes;
    result.wire_bytes = record.envelope_bytes;
    result.envelope_bytes = record.envelope_bytes;
    result.rel_error = record.rel_error;
    result.envelope_sha256 = record.envelope_sha256;
    return result;
}

GetResult PagedCompressedKv::get_page(const AccessContext & access, uint64_t page) {
    GetResult result;
    Impl & impl = *impl_;
    const std::string & tenant_name = access.owner.tenant;
    ++impl.metrics.requests;
    ++impl.tenant(tenant_name).requests;

    if (impl.closed) {
        result.status = Status{Code::Closed, code_reason(Code::Closed)};
        return result;
    }
    Status allowed = impl.validate_access(access, nullptr);
    if (!allowed.ok()) {
        ++impl.tenant(tenant_name).errors;
        result.status = std::move(allowed);
        return result;
    }

    const PageKey key = Impl::key_of(access, page);
    auto it = impl.cold.find(key);
    if (it == impl.cold.end()) {
        ++impl.metrics.misses;
        ++impl.tenant(tenant_name).misses;
        result.status = Status{Code::NotFound, "NODATA:not-found:page"};
        return result;
    }
    Impl::ColdPage & record = it->second;
    allowed = impl.validate_access(access, &record);
    if (!allowed.ok()) {
        ++impl.tenant(tenant_name).errors;
        result.status = std::move(allowed);
        return result;
    }

    auto hot_it = impl.hot.find(key);
    if (hot_it != impl.hot.end()) {
        ++impl.metrics.hits;
        ++impl.tenant(tenant_name).hits;
        hot_it->second.last_access = ++impl.clock;
        impl.lru.splice(impl.lru.begin(), impl.lru, hot_it->second.lru_it);
        const bool was_prefetched = hot_it->second.prefetched;
        if (was_prefetched) {
            ++impl.metrics.prefetch_used;
            hot_it->second.prefetched = false;
        }
        result.status = Status{};
        result.hit = true;
        result.prefetched = was_prefetched;
        result.data = hot_it->second.data;
        result.modeled_ticks = kModeledHitTicks;
        impl.metrics.modeled_ticks += kModeledHitTicks;
        impl.metrics.modeled_critical_ticks += kModeledHitTicks;
        impl.tenant(tenant_name).ticks += kModeledHitTicks;
        return result;
    }

    ++impl.metrics.misses;
    ++impl.tenant(tenant_name).misses;
    ++impl.metrics.faults;
    ++impl.tenant(tenant_name).faults;
    push_bounded(impl.metrics.fault_order, impl.cfg.max_event_log, page);
    result.fault = true;

    if (!impl.hot_can_fit(key, record.raw_bytes)) {
        result.status = Status{Code::HotTierFull, "RED:hot-tier-full:pinned"};
        ++impl.tenant(tenant_name).errors;
        return result;
    }

    uint64_t ticks = kModeledFaultBaseTicks;
    if (record.state == PageState::Stale) {
        result.stale = true;
        if (impl.recover(key, record, result.data, result)) {
            result.status = Status{};
            ++impl.metrics.stale_serves;
        } else if (result.status.ok()) {
            result.status = Status{Code::StaleNoRecompute,
                                   code_reason(Code::StaleNoRecompute)};
        }
    } else if (record.state == PageState::Poisoned) {
        if (!impl.recover(key, record, result.data, result)) {
            if (result.status.ok()) {
                result.status = Status{record.failure_code,
                                       code_reason(record.failure_code)};
            }
        } else {
            result.status = Status{};
        }
    } else {
        std::string detail;
        bool tampered = false;
        uint64_t load_ticks = 0;
        ++impl.metrics.decompress_calls;
        const Code code = impl.load_cold(record, result.data, detail, load_ticks,
                                         tampered);
        ticks += load_ticks;
        if (code == Code::Ok) {
            const Code hot_code = impl.insert_hot(key, result.data, false,
                                                  record.generation);
            if (hot_code != Code::Ok) {
                result.status = Status{hot_code, code_reason(hot_code)};
            } else {
                result.status = Status{};
            }
        } else {
            impl.poison(record, code, tampered, code == Code::GuardRejected,
                        tenant_name);
            if (!impl.recover(key, record, result.data, result)) {
                result.status = Status{code,
                                       std::string(code_reason(code)) +
                                           (detail.empty() ? "" : ":" + detail)};
            } else {
                result.status = Status{};
            }
        }
    }

    if (result.recomputed) {
        ticks += kModeledGuardTicks +
                 decode_ticks(record.envelope.size());
    }
    result.modeled_ticks = ticks;
    impl.metrics.modeled_ticks += ticks;
    impl.metrics.modeled_critical_ticks += ticks;
    impl.tenant(tenant_name).ticks += ticks;
    return result;
}

Status PagedCompressedKv::prefetch_page(const AccessContext & access, uint64_t page) {
    Impl & impl = *impl_;
    const std::string & tenant_name = access.owner.tenant;
    ++impl.metrics.prefetch_requests;

    if (impl.closed) return Status{Code::Closed, code_reason(Code::Closed)};
    Status allowed = impl.validate_access(access, nullptr);
    if (!allowed.ok()) {
        ++impl.tenant(tenant_name).errors;
        return allowed;
    }
    const PageKey key = Impl::key_of(access, page);
    auto it = impl.cold.find(key);
    if (it == impl.cold.end()) {
        return Status{Code::NotFound, "NODATA:not-found:page"};
    }
    Impl::ColdPage & record = it->second;
    allowed = impl.validate_access(access, &record);
    if (!allowed.ok()) {
        ++impl.tenant(tenant_name).errors;
        return allowed;
    }
    if (impl.hot.find(key) != impl.hot.end()) {
        return Status{};
    }
    if (record.state == PageState::Stale) {
        return Status{Code::StaleNoRecompute, "NODATA:stale-no-recompute:prefetch"};
    }
    if (record.state == PageState::Poisoned) {
        return Status{record.failure_code, code_reason(record.failure_code)};
    }
    if (!impl.hot_can_fit(key, record.raw_bytes)) {
        return Status{Code::HotTierFull, "RED:hot-tier-full:pinned"};
    }

    std::vector<float> decoded;
    std::string detail;
    bool tampered = false;
    uint64_t load_ticks = 0;
    ++impl.metrics.decompress_calls;
    const Code code = impl.load_cold(record, decoded, detail, load_ticks, tampered);
    const uint64_t ticks = kModeledFaultBaseTicks + load_ticks;
    impl.metrics.modeled_ticks += ticks;
    if (code != Code::Ok) {
        impl.poison(record, code, tampered, code == Code::GuardRejected, tenant_name);
        return Status{code, std::string(code_reason(code)) +
                               (detail.empty() ? "" : ":" + detail)};
    }
    const Code hot_code = impl.insert_hot(key, decoded, true, record.generation);
    if (hot_code != Code::Ok) {
        return Status{hot_code, code_reason(hot_code)};
    }
    ++impl.metrics.prefetch_fills;
    push_bounded(impl.metrics.prefetch_order, impl.cfg.max_event_log, page);
    return Status{};
}

Status PagedCompressedKv::prefetch_lookahead(const AccessContext & access,
                                             uint64_t from_page, uint32_t count,
                                             uint32_t * out_prefetched) {
    Impl & impl = *impl_;
    if (out_prefetched != nullptr) *out_prefetched = 0;
    Status allowed = impl.validate_access(access, nullptr);
    if (!allowed.ok()) return allowed;
    if (count == 0) count = impl.cfg.lookahead_pages;
    if (count == 0) return Status{};
    if (count > impl.cfg.max_pages) count = impl.cfg.max_pages;

    uint32_t prefetched = 0;
    bool any_found = false;
    for (uint32_t i = 1; i <= count; ++i) {
        if (from_page > std::numeric_limits<uint64_t>::max() - i) break;
        const uint64_t page = from_page + i;
        const PageKey key = Impl::key_of(access, page);
        const auto it = impl.cold.find(key);
        if (it == impl.cold.end()) continue;
        any_found = true;
        const Status status = prefetch_page(access, page);
        if (status.ok()) ++prefetched;
    }
    if (out_prefetched != nullptr) *out_prefetched = prefetched;
    if (!any_found) {
        return Status{Code::NotFound, "NODATA:not-found:lookahead"};
    }
    return Status{};
}

Status PagedCompressedKv::pin_page(const AccessContext & access, uint64_t page) {
    Impl & impl = *impl_;
    if (impl.closed) return Status{Code::Closed, code_reason(Code::Closed)};
    const PageKey key = Impl::key_of(access, page);
    auto cold_it = impl.cold.find(key);
    if (cold_it == impl.cold.end()) {
        return Status{Code::NotFound, "NODATA:not-found:page"};
    }
    Status allowed = impl.validate_access(access, &cold_it->second);
    if (!allowed.ok()) return allowed;
    auto hot_it = impl.hot.find(key);
    if (hot_it == impl.hot.end()) {
        return Status{Code::NotFound, "NODATA:not-found:hot"};
    }
    if (hot_it->second.pin_count == std::numeric_limits<uint32_t>::max()) {
        return Status{Code::BoundsExceeded, "RED:bounds-exceeded:pin-count"};
    }
    ++hot_it->second.pin_count;
    return Status{};
}

Status PagedCompressedKv::unpin_page(const AccessContext & access, uint64_t page) {
    Impl & impl = *impl_;
    if (impl.closed) return Status{Code::Closed, code_reason(Code::Closed)};
    const PageKey key = Impl::key_of(access, page);
    auto cold_it = impl.cold.find(key);
    if (cold_it == impl.cold.end()) {
        return Status{Code::NotFound, "NODATA:not-found:page"};
    }
    Status allowed = impl.validate_access(access, &cold_it->second);
    if (!allowed.ok()) return allowed;
    auto hot_it = impl.hot.find(key);
    if (hot_it == impl.hot.end() || hot_it->second.pin_count == 0) {
        return Status{Code::InvalidArgument, "RED:invalid-argument:not-pinned"};
    }
    --hot_it->second.pin_count;
    return Status{};
}

Status PagedCompressedKv::set_attention_critical(const AccessContext & access,
                                                 uint64_t page, bool critical) {
    Impl & impl = *impl_;
    if (impl.closed) return Status{Code::Closed, code_reason(Code::Closed)};
    const PageKey key = Impl::key_of(access, page);
    auto cold_it = impl.cold.find(key);
    if (cold_it == impl.cold.end()) {
        return Status{Code::NotFound, "NODATA:not-found:page"};
    }
    Status allowed = impl.validate_access(access, &cold_it->second);
    if (!allowed.ok()) return allowed;
    auto hot_it = impl.hot.find(key);
    if (hot_it == impl.hot.end()) {
        return Status{Code::NotFound, "NODATA:not-found:hot"};
    }
    hot_it->second.attention_critical = critical;
    return Status{};
}

Status PagedCompressedKv::evict_page(const AccessContext & access, uint64_t page) {
    Impl & impl = *impl_;
    if (impl.closed) return Status{Code::Closed, code_reason(Code::Closed)};
    const PageKey key = Impl::key_of(access, page);
    auto cold_it = impl.cold.find(key);
    if (cold_it == impl.cold.end()) {
        return Status{Code::NotFound, "NODATA:not-found:page"};
    }
    Status allowed = impl.validate_access(access, &cold_it->second);
    if (!allowed.ok()) return allowed;
    auto hot_it = impl.hot.find(key);
    if (hot_it == impl.hot.end()) {
        return Status{Code::NotFound, "NODATA:not-found:hot"};
    }
    if (hot_it->second.pin_count > 0 || hot_it->second.attention_critical) {
        return Status{Code::Pinned, "RED:pinned"};
    }
    impl.erase_hot(hot_it);
    ++impl.metrics.evictions;
    ++impl.tenant(access.owner.tenant).evictions;
    return Status{};
}

Status PagedCompressedKv::clear_hot() {
    Impl & impl = *impl_;
    if (impl.closed) return Status{Code::Closed, code_reason(Code::Closed)};
    for (auto it = impl.hot.begin(); it != impl.hot.end();) {
        if (it->second.pin_count > 0 || it->second.attention_critical) {
            ++it;
            continue;
        }
        ++impl.metrics.evictions;
        ++impl.tenant(it->first.tenant).evictions;
        impl.lru.erase(it->second.lru_it);
        it = impl.hot.erase(it);
    }
    return Status{};
}

Status PagedCompressedKv::mark_stale(const AccessContext & access, uint64_t page) {
    Impl & impl = *impl_;
    if (impl.closed) return Status{Code::Closed, code_reason(Code::Closed)};
    const PageKey key = Impl::key_of(access, page);
    auto cold_it = impl.cold.find(key);
    if (cold_it == impl.cold.end()) {
        return Status{Code::NotFound, "NODATA:not-found:page"};
    }
    Status allowed = impl.validate_access(access, &cold_it->second);
    if (!allowed.ok()) return allowed;
    auto hot_it = impl.hot.find(key);
    if (hot_it != impl.hot.end()) {
        if (hot_it->second.pin_count > 0 || hot_it->second.attention_critical) {
            return Status{Code::Pinned, "RED:pinned"};
        }
        impl.erase_hot(hot_it);
    }
    cold_it->second.state = PageState::Stale;
    ++impl.metrics.stale_marks;
    return Status{};
}

Status PagedCompressedKv::remove_page(const AccessContext & access, uint64_t page) {
    Impl & impl = *impl_;
    if (impl.closed) return Status{Code::Closed, code_reason(Code::Closed)};
    const PageKey key = Impl::key_of(access, page);
    auto cold_it = impl.cold.find(key);
    if (cold_it == impl.cold.end()) {
        return Status{Code::NotFound, "NODATA:not-found:page"};
    }
    Status allowed = impl.validate_access(access, &cold_it->second);
    if (!allowed.ok()) return allowed;
    auto hot_it = impl.hot.find(key);
    if (hot_it != impl.hot.end()) {
        if (hot_it->second.pin_count > 0 || hot_it->second.attention_critical) {
            return Status{Code::Pinned, "RED:pinned"};
        }
        impl.erase_hot(hot_it);
    }
    impl.cold.erase(cold_it);
    return Status{};
}

bool PagedCompressedKv::contains(const AccessContext & access, uint64_t page) const {
    const Impl & impl = *impl_;
    const auto it = impl.find_cold(access, page);
    if (it == impl.cold.end()) return false;
    return impl.validate_access(access, &it->second).ok();
}

Status PagedCompressedKv::page_info(const AccessContext & access, uint64_t page,
                                    PageInfo & out) const {
    const Impl & impl = *impl_;
    const PageKey key = Impl::key_of(access, page);
    const auto cold_it = impl.cold.find(key);
    if (cold_it == impl.cold.end()) {
        return Status{Code::NotFound, "NODATA:not-found:page"};
    }
    const Impl::ColdPage & record = cold_it->second;
    const Status allowed = impl.validate_access(access, &record);
    if (!allowed.ok()) return allowed;

    out = PageInfo();
    out.key = key;
    out.owner = record.owner;
    out.session_tag = record.session_tag;
    out.rights = record.rights;
    out.codec = record.codec;
    out.state = record.state;
    out.lossless = record.lossless;
    out.tokens = record.tokens;
    out.dim = record.dim;
    out.generation = record.generation;
    out.raw_bytes = record.raw_bytes;
    out.wire_bytes = record.envelope_bytes;
    out.envelope_bytes = record.envelope_bytes;
    out.rel_error = record.rel_error;
    out.checksum = record.checksum;
    out.envelope_sha256 = record.envelope_sha256;
    const auto hot_it = impl.hot.find(key);
    if (hot_it != impl.hot.end()) {
        out.hot = true;
        out.pin_count = hot_it->second.pin_count;
        out.attention_critical = hot_it->second.attention_critical;
    }
    return Status{};
}

std::vector<PageKey> PagedCompressedKv::hot_keys() const {
    std::vector<PageKey> keys;
    keys.reserve(impl_->lru.size());
    for (const PageKey & key : impl_->lru) keys.push_back(key);
    return keys;
}

const Metrics & PagedCompressedKv::metrics() const {
    impl_->refresh_gauges();
    return impl_->metrics;
}

std::map<std::string, TenantMetrics> PagedCompressedKv::tenant_metrics() const {
    impl_->refresh_gauges();
    return impl_->tenants;
}

std::string PagedCompressedKv::canonical_state() const {
    const Impl & impl = *impl_;
    std::ostringstream os;
    os.imbue(std::locale::classic());
    os << "kvpaged-state/v1\n";
    os << "config|" << config_canonical(impl.cfg) << "\n";
    for (const auto & entry : impl.cold) {
        const Impl::ColdPage & page = entry.second;
        os << "page|" << entry.first.canonical()
           << "|owner=" << page.owner.canonical()
           << "|session_tag=" << u64_hex(page.session_tag)
           << "|rights=" << u64_hex(page.rights)
           << "|nonce=" << page.nonce
           << "|codec=" << page_codec_name(page.codec)
           << "|lossless=" << (page.lossless ? 1 : 0)
           << "|state=" << page_state_name(page.state)
           << "|failure=" << code_reason(page.failure_code)
           << "|gen=" << page.generation
           << "|tokens=" << page.tokens
           << "|dim=" << page.dim
           << "|raw=" << page.raw_bytes
           << "|env=" << page.envelope_bytes
           << "|err=" << fmt_double(page.rel_error)
           << "|sha=" << page.envelope_sha256
           << "|checksum=" << u64_hex(page.checksum)
           << "\n";
    }
    for (const PageKey & key : impl.lru) {
        const auto hot_it = impl.hot.find(key);
        if (hot_it == impl.hot.end()) continue;
        os << "hot|" << key.canonical()
           << "|pin=" << hot_it->second.pin_count
           << "|critical=" << (hot_it->second.attention_critical ? 1 : 0)
           << "|prefetched=" << (hot_it->second.prefetched ? 1 : 0)
           << "|gen=" << hot_it->second.generation
           << "|last=" << hot_it->second.last_access
           << "\n";
    }
    return os.str();
}

std::string PagedCompressedKv::state_digest() const {
    const std::string state = canonical_state();
    return kvguard::sha256_hex(state.data(), state.size());
}

Receipt PagedCompressedKv::receipt() const {
    impl_->refresh_gauges();
    const Metrics & m = impl_->metrics;
    const uint64_t errors = m.decompress_failures + m.guard_rejections +
                            m.tamper_detections + m.stale_failures;

    std::vector<uint8_t> fault_bytes;
    fault_bytes.reserve(m.fault_order.size() * 8);
    for (uint64_t value : m.fault_order) {
        for (int i = 0; i < 8; ++i) {
            fault_bytes.push_back(static_cast<uint8_t>((value >> (8 * i)) & 0xffu));
        }
    }
    std::vector<uint8_t> prefetch_bytes;
    prefetch_bytes.reserve(m.prefetch_order.size() * 8);
    for (uint64_t value : m.prefetch_order) {
        for (int i = 0; i < 8; ++i) {
            prefetch_bytes.push_back(static_cast<uint8_t>((value >> (8 * i)) & 0xffu));
        }
    }
    const std::string fault_sha =
        kvguard::sha256_hex(fault_bytes.data(), fault_bytes.size());
    const std::string prefetch_sha =
        kvguard::sha256_hex(prefetch_bytes.data(), prefetch_bytes.size());

    std::ostringstream os;
    os.imbue(std::locale::classic());
    os << "kvpaged-receipt/v1"
       << ";pages=" << m.pages_live
       << ";poisoned=" << m.pages_poisoned
       << ";stale=" << m.pages_stale
       << ";hot_pages=" << m.hot_pages
       << ";hot_bytes=" << m.hot_bytes
       << ";peak_hot_bytes=" << m.peak_hot_bytes
       << ";cold_bytes=" << m.cold_wire_bytes
       << ";raw_bytes=" << m.uncompressed_paging_bytes
       << ";cold_ratio=" << fmt_double(m.cold_ratio)
       << ";memory_saving=" << fmt_double(m.memory_saving)
       << ";requests=" << m.requests
       << ";hits=" << m.hits
       << ";misses=" << m.misses
       << ";faults=" << m.faults
       << ";prefetch_requests=" << m.prefetch_requests
       << ";prefetch_fills=" << m.prefetch_fills
       << ";prefetch_used=" << m.prefetch_used
       << ";prefetch_wasted=" << m.prefetch_wasted
       << ";evictions=" << m.evictions
       << ";hot_insertions=" << m.hot_insertions
       << ";pinned_protections=" << m.pinned_protections
       << ";decompress_calls=" << m.decompress_calls
       << ";decompress_failures=" << m.decompress_failures
       << ";guard_rejections=" << m.guard_rejections
       << ";tamper_detections=" << m.tamper_detections
       << ";stale_marks=" << m.stale_marks
       << ";stale_recomputes=" << m.stale_recomputes
       << ";stale_failures=" << m.stale_failures
       << ";stale_serves=" << m.stale_serves
       << ";stores=" << m.stores
       << ";store_rejections=" << m.store_rejections
       << ";replacements=" << m.replacements
       << ";errors=" << errors
       << ";ticks=" << m.modeled_ticks
       << ";critical_ticks=" << m.modeled_critical_ticks
       << ";guard_ticks=" << m.modeled_guard_ticks
       << ";decode_ticks=" << m.modeled_decode_ticks
       << ";evict_ticks=" << m.modeled_evict_ticks
       << ";faults_sha=" << fault_sha
       << ";prefetch_sha=" << prefetch_sha
       << ";state_sha=" << state_digest();

    Receipt receipt;
    receipt.canonical = os.str();
    receipt.sha256 = kvguard::sha256_hex(receipt.canonical.data(),
                                         receipt.canonical.size());
    return receipt;
}

const std::vector<uint8_t> * PagedCompressedKv::debug_envelope(
    const AccessContext & access, uint64_t page) const {
    const Impl & impl = *impl_;
    const auto it = impl.find_cold(access, page);
    if (it == impl.cold.end()) return nullptr;
    if (!impl.validate_access(access, &it->second).ok()) return nullptr;
    return &it->second.envelope;
}

bool PagedCompressedKv::debug_replace_envelope(const AccessContext & access,
                                               uint64_t page,
                                               std::vector<uint8_t> envelope,
                                               bool update_record_metadata) {
    Impl & impl = *impl_;
    const auto it = impl.find_cold(access, page);
    if (it == impl.cold.end()) return false;
    if (!impl.validate_access(access, &it->second).ok()) return false;
    Impl::ColdPage & record = it->second;
    record.envelope = std::move(envelope);
    if (update_record_metadata) {
        record.envelope_bytes = record.envelope.size();
        record.checksum = kvguard::fnv1a64(record.envelope.data(),
                                           record.envelope.size());
        record.envelope_sha256 = kvguard::sha256_hex(record.envelope.data(),
                                                     record.envelope.size());
    }
    return true;
}

void PagedCompressedKv::close() {
    impl_->closed = true;
    impl_->recompute = nullptr;
}

bool PagedCompressedKv::closed() const { return impl_->closed; }

} // namespace kvpaged
} // namespace cyber_llama
