// Clean-room deterministic loop-indexed compressed KV memory bus (PROTOTYPE).
// Purely classical CPU numerical code; no quantum claim. See the header for the
// model, the hard 1.25x budget, the wire format and the documented seams.

#include "cyber_llama/loop_kv_memory_bus.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <map>
#include <tuple>
#include <utility>

namespace cyber_llama {
namespace loopkv {

namespace {

// -----------------------------------------------------------------------------
// Small deterministic primitives
// -----------------------------------------------------------------------------

void sha256_of(const uint8_t * data, size_t len, uint8_t out[32]) {
    static const uint8_t kEmpty = 0;
    kvrotent::kv_rot_sha256(len == 0 ? &kEmpty : data, len, out);
}

std::string sha256_hex_of(const uint8_t * data, size_t len) {
    uint8_t d[32];
    sha256_of(data, len, d);
    static const char * kHex = "0123456789abcdef";
    std::string s;
    s.reserve(64);
    for (int i = 0; i < 32; ++i) {
        s.push_back(kHex[d[i] >> 4]);
        s.push_back(kHex[d[i] & 0x0F]);
    }
    return s;
}

void put_u16(std::vector<uint8_t> & b, uint16_t v) {
    b.push_back(static_cast<uint8_t>(v & 0xFF));
    b.push_back(static_cast<uint8_t>((v >> 8) & 0xFF));
}

void put_u32(std::vector<uint8_t> & b, uint32_t v) {
    for (int i = 0; i < 4; ++i) b.push_back(static_cast<uint8_t>((v >> (8 * i)) & 0xFF));
}

void put_u64(std::vector<uint8_t> & b, uint64_t v) {
    for (int i = 0; i < 8; ++i) b.push_back(static_cast<uint8_t>((v >> (8 * i)) & 0xFF));
}

void put_f64_bits(std::vector<uint8_t> & b, double v) {
    uint64_t bits = 0;
    static_assert(sizeof(bits) == sizeof(v), "double must be 64-bit");
    std::memcpy(&bits, &v, sizeof(bits));
    put_u64(b, bits);
}

uint16_t read_u16(const uint8_t * p) {
    return static_cast<uint16_t>(p[0]) | static_cast<uint16_t>(p[1]) << 8;
}

uint32_t read_u32(const uint8_t * p) {
    return static_cast<uint32_t>(p[0]) | static_cast<uint32_t>(p[1]) << 8 |
           static_cast<uint32_t>(p[2]) << 16 | static_cast<uint32_t>(p[3]) << 24;
}

uint64_t read_u64(const uint8_t * p) {
    uint64_t v = 0;
    for (int i = 0; i < 8; ++i) v |= static_cast<uint64_t>(p[i]) << (8 * i);
    return v;
}

double read_f64_bits(const uint8_t * p) {
    const uint64_t bits = read_u64(p);
    double v = 0.0;
    std::memcpy(&v, &bits, sizeof(v));
    return v;
}

std::string fmt_double(double v, const char * format) {
    char buf[64];
    std::snprintf(buf, sizeof(buf), format, v);
    return std::string(buf);
}

bool all_finite(const float * v, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(v[i])) return false;
    }
    return true;
}

double rel_row_error(const float * exact, const float * approx, size_t n) {
    double num = 0.0;
    double den = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double d = static_cast<double>(exact[i]) - static_cast<double>(approx[i]);
        num += d * d;
        const double e = static_cast<double>(exact[i]);
        den += e * e;
    }
    if (den > 0.0) return std::sqrt(num / den);
    // All-zero reference: absolute RMS error is the only meaningful scale.
    return n == 0 ? 0.0 : std::sqrt(num / static_cast<double>(n));
}

std::vector<uint8_t> floats_to_bytes(const std::vector<float> & v) {
    std::vector<uint8_t> b(v.size() * sizeof(float));
    if (!v.empty()) std::memcpy(b.data(), v.data(), b.size());
    return b;
}

std::vector<float> bytes_to_floats(const std::vector<uint8_t> & b) {
    std::vector<float> v(b.size() / sizeof(float));
    if (!v.empty()) std::memcpy(v.data(), b.data(), v.size() * sizeof(float));
    return v;
}

// Saturation-free total ordering of a row identity, used for canonical order.
struct IdentityKey {
    uint32_t loop = 0;
    uint32_t hop = 0;
    uint32_t layer = 0;
    uint32_t head = 0;
    uint8_t kind = 0;
    uint32_t token_start = 0;
    uint32_t token_len = 0;

    bool operator<(const IdentityKey & o) const {
        return std::tie(loop, hop, layer, head, kind, token_start, token_len) <
               std::tie(o.loop, o.hop, o.layer, o.head, o.kind, o.token_start, o.token_len);
    }
    bool operator==(const IdentityKey & o) const {
        return std::tie(loop, hop, layer, head, kind, token_start, token_len) ==
               std::tie(o.loop, o.hop, o.layer, o.head, o.kind, o.token_start, o.token_len);
    }
};

IdentityKey identity_key(const LoopKvRowMeta & m) {
    IdentityKey k;
    k.loop = m.loop_index;
    k.hop = m.hop_index;
    k.layer = m.layer;
    k.head = m.head;
    k.kind = static_cast<uint8_t>(m.kind);
    k.token_start = m.token_start;
    k.token_len = m.token_len;
    return k;
}

// Base identity ignores the loop index (the base is shared by every pass).
struct BaseKey {
    uint32_t hop = 0;
    uint32_t layer = 0;
    uint32_t head = 0;
    uint8_t kind = 0;
    uint32_t token_start = 0;
    uint32_t token_len = 0;

    bool operator<(const BaseKey & o) const {
        return std::tie(hop, layer, head, kind, token_start, token_len) <
               std::tie(o.hop, o.layer, o.head, o.kind, o.token_start, o.token_len);
    }
};

BaseKey base_key(const LoopKvRowMeta & m) {
    BaseKey k;
    k.hop = m.hop_index;
    k.layer = m.layer;
    k.head = m.head;
    k.kind = static_cast<uint8_t>(m.kind);
    k.token_start = m.token_start;
    k.token_len = m.token_len;
    return k;
}

uint8_t meta_flags(const LoopKvRowMeta & m) {
    return static_cast<uint8_t>((m.anchor ? 1u : 0u) | (m.pinned ? 2u : 0u) |
                                (m.final_pass ? 4u : 0u));
}

bool is_lossless_storage(LoopKvStorage s) {
    return s == LoopKvStorage::SharedBase || s == LoopKvStorage::ExactDelta ||
           s == LoopKvStorage::ExactRow;
}

bool meta_representable(const LoopKvRowMeta & m) {
    return m.hop_index <= 0xFFFFu && m.layer <= 0xFFFFu && m.head <= 0xFFFFu &&
           m.loop_index <= 0xFFFFu;
}

} // namespace

// -----------------------------------------------------------------------------
// Status / vocabulary
// -----------------------------------------------------------------------------

const char * loop_kv_status_reason(LoopKvStatus status) noexcept {
    switch (status) {
        case LoopKvStatus::Ok: return "OK";
        case LoopKvStatus::InvalidArgument: return "NODATA:kv-invalid-argument";
        case LoopKvStatus::InvalidConfig: return "NODATA:kv-invalid-config";
        case LoopKvStatus::NonFiniteInput: return "NODATA:kv-non-finite";
        case LoopKvStatus::ShapeMismatch: return "NODATA:kv-shape-mismatch";
        case LoopKvStatus::MissingRow: return "NODATA:kv-missing-row";
        case LoopKvStatus::MissingLoop: return "NODATA:kv-missing-loop";
        case LoopKvStatus::DuplicateRow: return "RED:kv-duplicate-row";
        case LoopKvStatus::ErrorBudgetUnsatisfiable: return "RED:kv-error-budget-unsatisfiable";
        case LoopKvStatus::OverBudget: return "RED:kv-budget-exceeded";
        case LoopKvStatus::NotFinalPass: return "RED:kv-not-final-pass";
        case LoopKvStatus::AlreadyCommitted: return "RED:kv-already-committed";
        case LoopKvStatus::CapacityExceeded: return "RED:kv-capacity-exceeded";
        case LoopKvStatus::TruncatedWire: return "RED:kv-truncated-wire";
        case LoopKvStatus::BadMagic: return "RED:kv-bad-magic";
        case LoopKvStatus::UnsupportedVersion: return "RED:kv-unsupported-version";
        case LoopKvStatus::MalformedHeader: return "RED:kv-malformed-header";
        case LoopKvStatus::ChecksumMismatch: return "RED:kv-checksum-mismatch";
        case LoopKvStatus::ShaMismatch: return "RED:kv-sha-mismatch";
        case LoopKvStatus::MalformedPayload: return "RED:kv-malformed-payload";
        case LoopKvStatus::MetadataMismatch: return "RED:kv-metadata-mismatch";
        case LoopKvStatus::LoopIndexMismatch: return "RED:kv-loop-index-mismatch";
        case LoopKvStatus::TamperDetected: return "RED:kv-tamper-detected";
        case LoopKvStatus::TrailingBytes: return "RED:kv-trailing-bytes";
    }
    return "NODATA:kv-unknown-status";
}

const char * loop_kv_codec_name(LoopKvCodec codec) noexcept {
    switch (codec) {
        case LoopKvCodec::Lossless: return "lossless";
        case LoopKvCodec::KvMp: return "KVMP";
        case LoopKvCodec::KvRotEntropy: return "KVRE";
        case LoopKvCodec::KvQuantLadder: return "KVQL";
    }
    return "unknown";
}

bool loop_kv_codec_valid(LoopKvCodec codec) noexcept {
    return codec == LoopKvCodec::Lossless || codec == LoopKvCodec::KvMp ||
           codec == LoopKvCodec::KvRotEntropy || codec == LoopKvCodec::KvQuantLadder;
}

const char * loop_kv_row_kind_name(LoopKvRowKind kind) noexcept {
    return kind == LoopKvRowKind::Key ? "K" : "V";
}

const char * loop_kv_storage_name(LoopKvStorage storage) noexcept {
    switch (storage) {
        case LoopKvStorage::SharedBase: return "shared-base";
        case LoopKvStorage::ExactDelta: return "exact-delta";
        case LoopKvStorage::CompressedDelta: return "compressed-delta";
        case LoopKvStorage::ExactRow: return "exact-row";
    }
    return "unknown";
}

const char * loop_kv_tier_name(LoopKvTier tier) noexcept {
    return tier == LoopKvTier::Hot ? "hot" : "cold";
}

const char * loop_kv_execution_class() noexcept {
    return "CLASSICAL_CPU_NO_QUANTUM";
}

// -----------------------------------------------------------------------------
// Identity
// -----------------------------------------------------------------------------

bool operator==(const LoopKvRowMeta & a, const LoopKvRowMeta & b) noexcept {
    return a.loop_index == b.loop_index && a.hop_index == b.hop_index &&
           a.layer == b.layer && a.head == b.head && a.kind == b.kind &&
           a.anchor == b.anchor && a.pinned == b.pinned && a.final_pass == b.final_pass &&
           a.token_start == b.token_start && a.token_len == b.token_len;
}

bool operator!=(const LoopKvRowMeta & a, const LoopKvRowMeta & b) noexcept { return !(a == b); }

std::string loop_kv_base_identity(const LoopKvRowMeta & meta) {
    char buf[160];
    std::snprintf(buf, sizeof(buf), "H%u.L%u.h%u.%s.T%u+%u", meta.hop_index, meta.layer,
                  meta.head, loop_kv_row_kind_name(meta.kind), meta.token_start,
                  meta.token_len);
    return std::string(buf);
}

std::string loop_kv_row_identity(const LoopKvRowMeta & meta) {
    std::string s = loop_kv_base_identity(meta);
    char buf[32];
    std::snprintf(buf, sizeof(buf), "@P%u%s%s%s", meta.loop_index, meta.anchor ? "A" : "",
                  meta.pinned ? "P" : "", meta.final_pass ? "F" : "");
    s += buf;
    return s;
}

// -----------------------------------------------------------------------------
// Config
// -----------------------------------------------------------------------------

bool loop_kv_config_valid(const LoopKvBusConfig & cfg, std::string * reason) noexcept {
    auto fail = [&](const char * r) {
        if (reason) *reason = r;
        return false;
    };
    if (cfg.head_dim == 0) return fail("NODATA:head-dim-zero");
    if (cfg.n_loops == 0 || cfg.n_loops > 64) return fail("NODATA:n-loops-out-of-range");
    if (cfg.rows_per_pass == 0) return fail("NODATA:rows-per-pass-zero");
    if (!loop_kv_codec_valid(cfg.codec)) return fail("NODATA:invalid-codec");
    if (!std::isfinite(cfg.max_ratio) || cfg.max_ratio <= 0.0 ||
        cfg.max_ratio > kLoopKvMaxRatio) {
        return fail("NODATA:max-ratio-out-of-range");
    }
    if (!std::isfinite(cfg.row_error_budget) || cfg.row_error_budget < 0.0 ||
        cfg.row_error_budget > 1.0) {
        return fail("NODATA:row-error-budget-out-of-range");
    }
    if (cfg.codec == LoopKvCodec::KvMp) {
        std::string r;
        if (!kvmp::kv_mp_config_valid(cfg.kvmp, &r)) {
            if (reason) *reason = "NODATA:kvmp-config:" + r;
            return false;
        }
    } else if (cfg.codec == LoopKvCodec::KvRotEntropy) {
        if (cfg.head_dim > kvrotent::kKvRotMaxWidth) {
            return fail("NODATA:head-dim-exceeds-kvre-width");
        }
        std::string r;
        if (!kvrotent::kv_rot_config_valid(cfg.kvrot, &r)) {
            if (reason) *reason = "NODATA:kvrot-config:" + r;
            return false;
        }
    } else if (cfg.codec == LoopKvCodec::KvQuantLadder) {
        if (!kvquant::kv_quant_config_valid(cfg.kvquant)) {
            return fail("NODATA:kvquant-config");
        }
    }
    if (reason) *reason = "OK";
    return true;
}

// -----------------------------------------------------------------------------
// Impl
// -----------------------------------------------------------------------------

struct StoredRow {
    LoopKvRowMeta        meta;
    LoopKvStorage        storage = LoopKvStorage::ExactRow;
    LoopKvCodec          codec = LoopKvCodec::Lossless;
    LoopKvTier           tier = LoopKvTier::Hot;
    uint32_t             base_row = std::numeric_limits<uint32_t>::max();
    std::vector<uint8_t> payload;
    uint8_t              raw_sha[32] = {};
    uint8_t              payload_sha[32] = {};
    uint64_t             access = 0;
    double               rel_error = 0.0;
    uint8_t              codec_bits = 0;
    bool                 retired = false;

    uint64_t record_bytes() const {
        return static_cast<uint64_t>(payload.size()) + kLoopKvRowRecordOverhead;
    }
};

struct LoopKvMemoryBus::Impl {
    LoopKvBusConfig cfg;

    std::vector<StoredRow> base;
    std::map<BaseKey, size_t> base_index;

    std::vector<StoredRow> loops;
    std::map<BaseKey, std::map<uint32_t, size_t>> loop_index;

    uint64_t seq = 0;
    uint64_t base_bytes = 0;
    uint64_t shadow_bytes = 0;
    uint64_t staged_bytes = 0;
    uint64_t hot_bytes = 0;
    uint64_t cold_bytes = 0;
    uint32_t spill_events = 0;
    uint32_t evicted_rows = 0;

    uint32_t committed_loop = kLoopKvNoLoop;
    bool committed = false;

    LoopKvStatus last = LoopKvStatus::Ok;

    void set(LoopKvStatus s) { last = s; }

    bool configured() const { return cfg.head_dim > 0 && cfg.n_loops > 0 && cfg.rows_per_pass > 0; }

    uint64_t budget_limit() const {
        const long double v = static_cast<long double>(cfg.max_ratio) *
                              static_cast<long double>(base_bytes);
        if (v <= 0.0L) return 0;
        if (v >= static_cast<long double>(std::numeric_limits<uint64_t>::max())) {
            return std::numeric_limits<uint64_t>::max();
        }
        return static_cast<uint64_t>(std::floor(v + 1e-12L));
    }

    bool within_budget(uint64_t prospective_looped) const {
        if (base_bytes == 0) return prospective_looped == 0;
        return static_cast<long double>(prospective_looped) <=
               static_cast<long double>(cfg.max_ratio) * static_cast<long double>(base_bytes);
    }

    uint64_t total_looped() const { return base_bytes + shadow_bytes; }
    uint64_t total_peak() const { return base_bytes + shadow_bytes + staged_bytes; }

    // ---- codec glue ---------------------------------------------------------
    LoopKvStatus encode_delta(LoopKvCodec codec, const std::vector<float> & delta,
                              std::vector<uint8_t> & wire, uint8_t * bits_out) {
        wire.clear();
        if (bits_out) *bits_out = 0;
        switch (codec) {
            case LoopKvCodec::Lossless:
                wire = floats_to_bytes(delta);
                return LoopKvStatus::Ok;
            case LoopKvCodec::KvMp: {
                kvmp::KvMpConfig c = cfg.kvmp;
                c.row_width = static_cast<uint32_t>(delta.size());
                kvmp::KvMpStats st;
                const kvmp::KvMpStatus s =
                        kvmp::kv_mp_encode(delta.data(), delta.size(), c, wire, &st);
                if (bits_out) {
                    uint8_t mx = 0;
                    for (int i = 0; i < static_cast<int>(kvmp::kKvMpWidthLevels); ++i) {
                        if (st.width_counts[i] == 0) continue;
                        const uint8_t b = kvmp::kv_mp_width_bits(static_cast<kvmp::KvMpWidth>(i));
                        if (b > mx && b < 32) mx = b;
                    }
                    *bits_out = mx;
                }
                if (s == kvmp::KvMpStatus::Ok) return LoopKvStatus::Ok;
                if (s == kvmp::KvMpStatus::NonFiniteInput) return LoopKvStatus::NonFiniteInput;
                if (s == kvmp::KvMpStatus::ErrorBudgetUnsatisfiable) {
                    return LoopKvStatus::ErrorBudgetUnsatisfiable;
                }
                return LoopKvStatus::InvalidConfig;
            }
            case LoopKvCodec::KvRotEntropy: {
                kvrotent::KvRotConfig c = cfg.kvrot;
                kvrotent::KvRotStats st;
                const kvrotent::KvRotStatus s = kvrotent::kv_rot_encode(
                        delta.data(), 1, static_cast<uint32_t>(delta.size()), c, wire, &st);
                if (bits_out) *bits_out = static_cast<uint8_t>(st.bits_used_max);
                if (s == kvrotent::KvRotStatus::Ok) return LoopKvStatus::Ok;
                if (s == kvrotent::KvRotStatus::NonFiniteInput) return LoopKvStatus::NonFiniteInput;
                if (s == kvrotent::KvRotStatus::ErrorBudgetUnsatisfiable) {
                    return LoopKvStatus::ErrorBudgetUnsatisfiable;
                }
                return LoopKvStatus::InvalidConfig;
            }
            case LoopKvCodec::KvQuantLadder: {
                kvquant::KvQuantStats st;
                const kvquant::KvQuantStatus s = kvquant::kv_quant_encode(
                        delta.data(), delta.size(), cfg.kvquant, wire, &st);
                if (bits_out) *bits_out = st.bits_used;
                if (s == kvquant::KvQuantStatus::Ok) return LoopKvStatus::Ok;
                if (s == kvquant::KvQuantStatus::NonFiniteInput) return LoopKvStatus::NonFiniteInput;
                if (s == kvquant::KvQuantStatus::ErrorBudgetUnsatisfiable) {
                    return LoopKvStatus::ErrorBudgetUnsatisfiable;
                }
                return LoopKvStatus::InvalidConfig;
            }
        }
        return LoopKvStatus::InvalidConfig;
    }

    LoopKvStatus decode_delta(LoopKvCodec codec, const uint8_t * wire, size_t len,
                              uint32_t count, std::vector<float> & out) const {
        out.clear();
        if (len == 0) return LoopKvStatus::MalformedPayload;
        switch (codec) {
            case LoopKvCodec::Lossless: {
                if (len != static_cast<size_t>(count) * sizeof(float)) {
                    return LoopKvStatus::MalformedPayload;
                }
                out.resize(count);
                std::memcpy(out.data(), wire, len);
                return LoopKvStatus::Ok;
            }
            case LoopKvCodec::KvMp: {
                const kvmp::KvMpStatus s = kvmp::kv_mp_decode(wire, len, out);
                if (s != kvmp::KvMpStatus::Ok) return LoopKvStatus::MalformedPayload;
                break;
            }
            case LoopKvCodec::KvRotEntropy: {
                const kvrotent::KvRotStatus s = kvrotent::kv_rot_decode(wire, len, out);
                if (s != kvrotent::KvRotStatus::Ok) return LoopKvStatus::MalformedPayload;
                break;
            }
            case LoopKvCodec::KvQuantLadder: {
                const kvquant::KvQuantStatus s = kvquant::kv_quant_decode(wire, len, out);
                if (s != kvquant::KvQuantStatus::Ok) return LoopKvStatus::MalformedPayload;
                break;
            }
        }
        if (out.size() != count) return LoopKvStatus::MalformedPayload;
        return LoopKvStatus::Ok;
    }

    // ---- row construction ---------------------------------------------------
    LoopKvStatus make_base_row(const LoopKvRowInput & in, StoredRow & row) {
        row = StoredRow();
        row.meta = in.meta;
        row.storage = LoopKvStorage::ExactRow;
        row.codec = LoopKvCodec::Lossless;
        row.payload = floats_to_bytes(in.data);
        sha256_of(row.payload.data(), row.payload.size(), row.payload_sha);
        sha256_of(row.payload.data(), row.payload.size(), row.raw_sha);
        row.access = ++seq;
        return LoopKvStatus::Ok;
    }

    LoopKvStatus make_loop_row(const LoopKvRowInput & in, StoredRow & row,
                               uint64_t * out_record_bytes) {
        row = StoredRow();
        row.meta = in.meta;
        row.access = ++seq;

        const std::vector<uint8_t> exact = floats_to_bytes(in.data);
        sha256_of(exact.data(), exact.size(), row.raw_sha);

        const bool is_final = in.meta.final_pass || in.meta.loop_index == cfg.n_loops - 1;
        const bool lossless_required = is_final || in.meta.pinned || in.meta.anchor ||
                                       cfg.codec == LoopKvCodec::Lossless;
        const bool share = cfg.share_base;

        const BaseKey bk = base_key(in.meta);
        const auto bit = base_index.find(bk);
        const bool have_base = bit != base_index.end();

        if (!share || !have_base) {
            // Unshared control, or a row the base does not cover: lossless full row.
            row.storage = LoopKvStorage::ExactRow;
            row.codec = LoopKvCodec::Lossless;
            row.payload = exact;
            sha256_of(row.payload.data(), row.payload.size(), row.payload_sha);
            row.rel_error = 0.0;
            if (out_record_bytes) *out_record_bytes = row.record_bytes();
            return LoopKvStatus::Ok;
        }

        const StoredRow & b = base[bit->second];
        const std::vector<float> base_vals = bytes_to_floats(b.payload);
        std::vector<float> delta(in.data.size());
        bool delta_zero = true;
        for (size_t i = 0; i < in.data.size(); ++i) {
            delta[i] = in.data[i] - base_vals[i];
            if (delta[i] != 0.0f) delta_zero = false;
        }
        row.base_row = static_cast<uint32_t>(bit->second);

        if (lossless_required) {
            if (delta_zero) {
                row.storage = LoopKvStorage::SharedBase;
                row.payload.clear();
                sha256_of(row.payload.data(), 0, row.payload_sha);
            } else {
                // A float residual is not reversible for every row: when x and
                // base cancel, fl(base + fl(x - base)) can differ from x by one
                // ulp, so a raw delta would violate the documented lossless
                // guarantee (and fail its own raw-SHA check on restore). Keep
                // the guarantee by certifying the round-trip here and storing
                // the exact row when the residual cannot reproduce it. Payload
                // size is identical (one f32 per element), so this costs no
                // bytes.
                bool delta_exact = true;
                for (size_t i = 0; i < in.data.size(); ++i) {
                    if (base_vals[i] + delta[i] != in.data[i]) {
                        delta_exact = false;
                        break;
                    }
                }
                if (delta_exact) {
                    row.storage = LoopKvStorage::ExactDelta;
                    row.payload = floats_to_bytes(delta);
                } else {
                    row.storage = LoopKvStorage::ExactRow;
                    row.payload = exact;
                }
                sha256_of(row.payload.data(), row.payload.size(), row.payload_sha);
            }
            row.codec = LoopKvCodec::Lossless;
            row.rel_error = 0.0;
            if (out_record_bytes) *out_record_bytes = row.record_bytes();
            return LoopKvStatus::Ok;
        }

        // Shadow pass: compress the residual, then certify the ROW error.
        std::vector<uint8_t> wire;
        uint8_t bits = 0;
        const LoopKvStatus es = encode_delta(cfg.codec, delta, wire, &bits);
        bool certified = false;
        double rel = 1.0;
        if (es == LoopKvStatus::Ok) {
            std::vector<float> d_hat;
            if (decode_delta(cfg.codec, wire.data(), wire.size(),
                             static_cast<uint32_t>(delta.size()), d_hat) == LoopKvStatus::Ok) {
                std::vector<float> approx(in.data.size());
                for (size_t i = 0; i < in.data.size(); ++i) approx[i] = base_vals[i] + d_hat[i];
                rel = rel_row_error(in.data.data(), approx.data(), in.data.size());
                certified = rel <= cfg.row_error_budget;
            }
        }

        if (certified) {
            row.storage = LoopKvStorage::CompressedDelta;
            row.codec = cfg.codec;
            row.codec_bits = bits;
            row.payload = std::move(wire);
            sha256_of(row.payload.data(), row.payload.size(), row.payload_sha);
            row.rel_error = rel;
            if (out_record_bytes) *out_record_bytes = row.record_bytes();
            return LoopKvStatus::Ok;
        }

        // Deterministic fallback: exact residual if the hard budget allows it.
        StoredRow exact_row = row;
        exact_row.storage = LoopKvStorage::ExactDelta;
        exact_row.codec = LoopKvCodec::Lossless;
        exact_row.payload = floats_to_bytes(delta);
        sha256_of(exact_row.payload.data(), exact_row.payload.size(), exact_row.payload_sha);
        exact_row.rel_error = 0.0;
        if (!share || within_budget(total_looped() + exact_row.record_bytes())) {
            row = std::move(exact_row);
            if (out_record_bytes) *out_record_bytes = row.record_bytes();
            return LoopKvStatus::Ok;
        }
        return es == LoopKvStatus::Ok ? LoopKvStatus::ErrorBudgetUnsatisfiable : es;
    }

    // Reconstructs a stored row exactly as restore will, without verification.
    LoopKvStatus reconstruct(const StoredRow & row, std::vector<float> & out) const {
        out.clear();
        const uint32_t width = cfg.head_dim;
        switch (row.storage) {
            case LoopKvStorage::ExactRow:
                if (row.payload.size() != static_cast<size_t>(width) * sizeof(float)) {
                    return LoopKvStatus::MalformedPayload;
                }
                out = bytes_to_floats(row.payload);
                return LoopKvStatus::Ok;
            case LoopKvStorage::SharedBase: {
                if (row.base_row >= base.size()) return LoopKvStatus::MissingRow;
                out = bytes_to_floats(base[row.base_row].payload);
                return LoopKvStatus::Ok;
            }
            case LoopKvStorage::ExactDelta: {
                if (row.base_row >= base.size()) return LoopKvStatus::MissingRow;
                if (row.payload.size() != static_cast<size_t>(width) * sizeof(float)) {
                    return LoopKvStatus::MalformedPayload;
                }
                const std::vector<float> b = bytes_to_floats(base[row.base_row].payload);
                const std::vector<float> d = bytes_to_floats(row.payload);
                out.resize(width);
                for (uint32_t i = 0; i < width; ++i) out[i] = b[i] + d[i];
                return LoopKvStatus::Ok;
            }
            case LoopKvStorage::CompressedDelta: {
                if (row.base_row >= base.size()) return LoopKvStatus::MissingRow;
                std::vector<float> d;
                const LoopKvStatus s = decode_delta(
                        row.codec, row.payload.data(), row.payload.size(), width, d);
                if (s != LoopKvStatus::Ok) return s;
                const std::vector<float> b = bytes_to_floats(base[row.base_row].payload);
                out.resize(width);
                for (uint32_t i = 0; i < width; ++i) out[i] = b[i] + d[i];
                return LoopKvStatus::Ok;
            }
        }
        return LoopKvStatus::MalformedPayload;
    }

    LoopKvStatus verify_stored_row(const StoredRow & row) const {
        uint8_t payload_sha[32];
        sha256_of(row.payload.data(), row.payload.size(), payload_sha);
        if (std::memcmp(payload_sha, row.payload_sha, 32) != 0) {
            return LoopKvStatus::TamperDetected;
        }
        std::vector<float> raw;
        const LoopKvStatus s = reconstruct(row, raw);
        if (s != LoopKvStatus::Ok) return s;
        // Lossy rows intentionally differ from the exact raw row; their error
        // is certified separately. Lossless rows must reproduce it bit-exactly.
        if (!is_lossless_storage(row.storage)) return LoopKvStatus::Ok;
        const std::vector<uint8_t> raw_bytes = floats_to_bytes(raw);
        uint8_t raw_sha[32];
        sha256_of(raw_bytes.data(), raw_bytes.size(), raw_sha);
        if (std::memcmp(raw_sha, row.raw_sha, 32) != 0) return LoopKvStatus::TamperDetected;
        return LoopKvStatus::Ok;
    }

    // ---- lookup -------------------------------------------------------------
    const StoredRow * find_base(const LoopKvRowMeta & meta) const {
        const auto it = base_index.find(base_key(meta));
        if (it == base_index.end()) return nullptr;
        return &base[it->second];
    }

    const StoredRow * find_loop(const LoopKvRowMeta & meta, LoopKvStatus * why) const {
        const auto oit = loop_index.find(base_key(meta));
        if (oit == loop_index.end()) {
            // Distinguish "this pass was never stored" from "row absent".
            bool pass_present = false;
            for (const StoredRow & r : loops) {
                if (!r.retired && r.meta.loop_index == meta.loop_index) {
                    pass_present = true;
                    break;
                }
            }
            if (why) *why = pass_present ? LoopKvStatus::MissingRow : LoopKvStatus::MissingLoop;
            return nullptr;
        }
        const auto iit = oit->second.find(meta.loop_index);
        if (iit == oit->second.end()) {
            if (why) *why = LoopKvStatus::MissingLoop;
            return nullptr;
        }
        const StoredRow & row = loops[iit->second];
        if (row.retired) {
            if (why) *why = LoopKvStatus::MissingRow;
            return nullptr;
        }
        if (row.meta.loop_index != meta.loop_index) {
            if (why) *why = LoopKvStatus::LoopIndexMismatch;
            return nullptr;
        }
        if (row.meta != meta) {
            if (why) *why = LoopKvStatus::MetadataMismatch;
            return nullptr;
        }
        if (why) *why = LoopKvStatus::Ok;
        return &row;
    }

    // ---- tiering ------------------------------------------------------------
    bool protected_row(const StoredRow & r) const {
        return r.meta.pinned || r.meta.anchor || r.meta.final_pass;
    }

    void detach_loop_row(size_t idx) {
        StoredRow & r = loops[idx];
        const auto oit = loop_index.find(base_key(r.meta));
        if (oit != loop_index.end()) {
            oit->second.erase(r.meta.loop_index);
            if (oit->second.empty()) loop_index.erase(oit);
        }
    }

    // ---- canonical row ordering --------------------------------------------
    std::vector<size_t> base_order() const {
        std::vector<size_t> idx(base.size());
        for (size_t i = 0; i < base.size(); ++i) idx[i] = i;
        std::sort(idx.begin(), idx.end(), [&](size_t a, size_t b) {
            return identity_key(base[a].meta) < identity_key(base[b].meta);
        });
        return idx;
    }

    std::vector<size_t> loop_order() const {
        std::vector<size_t> idx;
        idx.reserve(loops.size());
        for (size_t i = 0; i < loops.size(); ++i) {
            if (!loops[i].retired) idx.push_back(i);
        }
        std::sort(idx.begin(), idx.end(), [&](size_t a, size_t b) {
            return identity_key(loops[a].meta) < identity_key(loops[b].meta);
        });
        return idx;
    }

    uint32_t loops_stored() const {
        std::map<uint32_t, bool> seen;
        for (const StoredRow & r : loops) {
            if (!r.retired) seen[r.meta.loop_index] = true;
        }
        return static_cast<uint32_t>(seen.size());
    }
};

// -----------------------------------------------------------------------------
// Bus lifecycle
// -----------------------------------------------------------------------------

LoopKvMemoryBus::LoopKvMemoryBus() : impl_(new Impl()) {}

LoopKvMemoryBus::LoopKvMemoryBus(const LoopKvBusConfig & cfg) : impl_(new Impl()) {
    impl_->cfg = cfg;
}

LoopKvMemoryBus::~LoopKvMemoryBus() = default;
LoopKvMemoryBus::LoopKvMemoryBus(LoopKvMemoryBus &&) noexcept = default;
LoopKvMemoryBus & LoopKvMemoryBus::operator=(LoopKvMemoryBus &&) noexcept = default;

LoopKvStatus LoopKvMemoryBus::configure(const LoopKvBusConfig & cfg) {
    std::string reason;
    if (!loop_kv_config_valid(cfg, &reason)) {
        impl_->set(LoopKvStatus::InvalidConfig);
        return LoopKvStatus::InvalidConfig;
    }
    impl_->cfg = cfg;
    impl_->base.clear();
    impl_->base_index.clear();
    impl_->loops.clear();
    impl_->loop_index.clear();
    impl_->seq = 0;
    impl_->base_bytes = 0;
    impl_->shadow_bytes = 0;
    impl_->staged_bytes = 0;
    impl_->hot_bytes = 0;
    impl_->cold_bytes = 0;
    impl_->spill_events = 0;
    impl_->evicted_rows = 0;
    impl_->committed_loop = kLoopKvNoLoop;
    impl_->committed = false;
    impl_->set(LoopKvStatus::Ok);
    return LoopKvStatus::Ok;
}

const LoopKvBusConfig & LoopKvMemoryBus::config() const { return impl_->cfg; }

void LoopKvMemoryBus::reset() {
    const LoopKvBusConfig keep = impl_->cfg;
    impl_->cfg = keep;
    impl_->base.clear();
    impl_->base_index.clear();
    impl_->loops.clear();
    impl_->loop_index.clear();
    impl_->seq = 0;
    impl_->base_bytes = 0;
    impl_->shadow_bytes = 0;
    impl_->staged_bytes = 0;
    impl_->hot_bytes = 0;
    impl_->cold_bytes = 0;
    impl_->spill_events = 0;
    impl_->evicted_rows = 0;
    impl_->committed_loop = kLoopKvNoLoop;
    impl_->committed = false;
    impl_->set(LoopKvStatus::Ok);
}

// -----------------------------------------------------------------------------
// Ingest
// -----------------------------------------------------------------------------

LoopKvStatus LoopKvMemoryBus::ingest_base_row(const LoopKvRowInput & row) {
    Impl & s = *impl_;
    if (!s.configured()) {
        s.set(LoopKvStatus::InvalidConfig);
        return LoopKvStatus::InvalidConfig;
    }
    if (row.meta.loop_index != 0) {
        s.set(LoopKvStatus::MetadataMismatch);
        return LoopKvStatus::MetadataMismatch;
    }
    if (!meta_representable(row.meta)) {
        s.set(LoopKvStatus::MetadataMismatch);
        return LoopKvStatus::MetadataMismatch;
    }
    if (row.meta.final_pass || row.meta.pinned || row.meta.anchor) {
        // Flags are legal on base rows, but final_pass is a loop-pass concept.
        if (row.meta.final_pass) {
            s.set(LoopKvStatus::MetadataMismatch);
            return LoopKvStatus::MetadataMismatch;
        }
    }
    if (row.data.size() != s.cfg.head_dim) {
        s.set(LoopKvStatus::ShapeMismatch);
        return LoopKvStatus::ShapeMismatch;
    }
    if (!all_finite(row.data.data(), row.data.size())) {
        s.set(LoopKvStatus::NonFiniteInput);
        return LoopKvStatus::NonFiniteInput;
    }
    const BaseKey bk = base_key(row.meta);
    if (s.base_index.count(bk) != 0) {
        s.set(LoopKvStatus::DuplicateRow);
        return LoopKvStatus::DuplicateRow;
    }
    if (s.base.size() >= s.cfg.rows_per_pass) {
        s.set(LoopKvStatus::CapacityExceeded);
        return LoopKvStatus::CapacityExceeded;
    }
    StoredRow stored;
    s.make_base_row(row, stored);
    s.base_index.emplace(bk, s.base.size());
    s.base_bytes += stored.record_bytes();
    s.base.push_back(std::move(stored));
    s.set(LoopKvStatus::Ok);
    return LoopKvStatus::Ok;
}

LoopKvStatus LoopKvMemoryBus::ingest_base(const LoopKvRowInput * rows, size_t n) {
    if (!rows && n != 0) return LoopKvStatus::InvalidArgument;
    for (size_t i = 0; i < n; ++i) {
        const LoopKvStatus st = ingest_base_row(rows[i]);
        if (st != LoopKvStatus::Ok) return st;
    }
    return LoopKvStatus::Ok;
}

LoopKvStatus LoopKvMemoryBus::ingest_loop_row(const LoopKvRowInput & row) {
    Impl & s = *impl_;
    if (!s.configured()) {
        s.set(LoopKvStatus::InvalidConfig);
        return LoopKvStatus::InvalidConfig;
    }
    if (s.cfg.n_loops <= 1) {
        s.set(LoopKvStatus::MissingLoop);
        return LoopKvStatus::MissingLoop;
    }
    if (row.meta.loop_index == 0 || row.meta.loop_index >= s.cfg.n_loops) {
        s.set(LoopKvStatus::MissingLoop);
        return LoopKvStatus::MissingLoop;
    }
    if (!meta_representable(row.meta)) {
        s.set(LoopKvStatus::MetadataMismatch);
        return LoopKvStatus::MetadataMismatch;
    }
    const bool expected_final = row.meta.loop_index == s.cfg.n_loops - 1;
    if (row.meta.final_pass != expected_final) {
        s.set(LoopKvStatus::MetadataMismatch);
        return LoopKvStatus::MetadataMismatch;
    }
    if (s.committed) {
        s.set(LoopKvStatus::AlreadyCommitted);
        return LoopKvStatus::AlreadyCommitted;
    }
    if (s.base.empty()) {
        s.set(LoopKvStatus::MissingRow);
        return LoopKvStatus::MissingRow;
    }
    if (row.data.size() != s.cfg.head_dim) {
        s.set(LoopKvStatus::ShapeMismatch);
        return LoopKvStatus::ShapeMismatch;
    }
    if (!all_finite(row.data.data(), row.data.size())) {
        s.set(LoopKvStatus::NonFiniteInput);
        return LoopKvStatus::NonFiniteInput;
    }
    const BaseKey bk = base_key(row.meta);
    auto oit = s.loop_index.find(bk);
    if (oit != s.loop_index.end() && oit->second.count(row.meta.loop_index) != 0) {
        s.set(LoopKvStatus::DuplicateRow);
        return LoopKvStatus::DuplicateRow;
    }

    StoredRow stored;
    uint64_t rec = 0;
    const LoopKvStatus st = s.make_loop_row(row, stored, &rec);
    if (st != LoopKvStatus::Ok) {
        s.set(st);
        return st;
    }

    const bool is_final = row.meta.loop_index == s.cfg.n_loops - 1;
    if (!is_final) {
        // Hard budget on the steady-state shared footprint (base + shadow).
        if (s.cfg.share_base && !s.within_budget(s.total_looped() + rec)) {
            s.set(LoopKvStatus::OverBudget);
            return LoopKvStatus::OverBudget;
        }
        s.shadow_bytes += rec;
    } else {
        // Staging is transient: it replaces the base at commit. Still bounded
        // to one pass of lossless rows.
        if (s.staged_bytes + rec > s.base_bytes + static_cast<uint64_t>(s.cfg.head_dim) * 4u) {
            s.set(LoopKvStatus::CapacityExceeded);
            return LoopKvStatus::CapacityExceeded;
        }
        s.staged_bytes += rec;
    }
    s.hot_bytes += rec;
    const size_t idx = s.loops.size();
    s.loop_index[bk][row.meta.loop_index] = idx;
    s.loops.push_back(std::move(stored));
    s.set(LoopKvStatus::Ok);
    return LoopKvStatus::Ok;
}

LoopKvStatus LoopKvMemoryBus::ingest_loop_pass(const LoopKvRowInput * rows, size_t n,
                                               uint32_t loop_index) {
    if (!rows && n != 0) return LoopKvStatus::InvalidArgument;
    for (size_t i = 0; i < n; ++i) {
        if (rows[i].meta.loop_index != loop_index) {
            impl_->set(LoopKvStatus::LoopIndexMismatch);
            return LoopKvStatus::LoopIndexMismatch;
        }
        const LoopKvStatus st = ingest_loop_row(rows[i]);
        if (st != LoopKvStatus::Ok) return st;
    }
    return LoopKvStatus::Ok;
}

// -----------------------------------------------------------------------------
// Restore
// -----------------------------------------------------------------------------

LoopKvStatus LoopKvMemoryBus::restore_row(const LoopKvRowMeta & meta,
                                          std::vector<float> & out) const {
    out.clear();
    Impl & s = *impl_;
    const StoredRow * row = nullptr;
    if (meta.loop_index == 0) {
        row = s.find_base(meta);
        if (!row) {
            s.set(LoopKvStatus::MissingRow);
            return LoopKvStatus::MissingRow;
        }
        if (row->meta != meta) {
            s.set(LoopKvStatus::MetadataMismatch);
            return LoopKvStatus::MetadataMismatch;
        }
    } else {
        LoopKvStatus why = LoopKvStatus::Ok;
        row = s.find_loop(meta, &why);
        if (!row) {
            s.set(why);
            return why;
        }
    }

    uint8_t payload_sha[32];
    sha256_of(row->payload.data(), row->payload.size(), payload_sha);
    if (std::memcmp(payload_sha, row->payload_sha, 32) != 0) {
        s.set(LoopKvStatus::TamperDetected);
        return LoopKvStatus::TamperDetected;
    }
    std::vector<float> raw;
    const LoopKvStatus st = s.reconstruct(*row, raw);
    if (st != LoopKvStatus::Ok) {
        s.set(st);
        return st;
    }
    if (is_lossless_storage(row->storage)) {
        const std::vector<uint8_t> raw_bytes = floats_to_bytes(raw);
        uint8_t raw_sha[32];
        sha256_of(raw_bytes.data(), raw_bytes.size(), raw_sha);
        if (std::memcmp(raw_sha, row->raw_sha, 32) != 0) {
            s.set(LoopKvStatus::TamperDetected);
            return LoopKvStatus::TamperDetected;
        }
    }
    out = std::move(raw);
    s.set(LoopKvStatus::Ok);
    return LoopKvStatus::Ok;
}

LoopKvStatus LoopKvMemoryBus::restore_pass(uint32_t loop_index,
                                           std::vector<std::vector<float>> & out) const {
    out.clear();
    Impl & s = *impl_;
    if (loop_index >= s.cfg.n_loops) {
        s.set(LoopKvStatus::MissingLoop);
        return LoopKvStatus::MissingLoop;
    }
    std::vector<StoredRow> ordered;
    if (loop_index == 0) {
        for (size_t i : s.base_order()) ordered.push_back(s.base[i]);
    } else {
        for (size_t i : s.loop_order()) {
            if (s.loops[i].meta.loop_index == loop_index) ordered.push_back(s.loops[i]);
        }
    }
    if (ordered.empty()) {
        s.set(LoopKvStatus::MissingLoop);
        return LoopKvStatus::MissingLoop;
    }
    out.reserve(ordered.size());
    for (const StoredRow & r : ordered) {
        std::vector<float> v;
        const LoopKvStatus st = restore_row(r.meta, v);
        if (st != LoopKvStatus::Ok) {
            out.clear();
            return st;
        }
        out.push_back(std::move(v));
    }
    s.set(LoopKvStatus::Ok);
    return LoopKvStatus::Ok;
}

// -----------------------------------------------------------------------------
// Final-pass-only commit
// -----------------------------------------------------------------------------

LoopKvStatus LoopKvMemoryBus::commit_final_pass(uint32_t loop_index) {
    Impl & s = *impl_;
    if (s.committed) {
        s.set(LoopKvStatus::AlreadyCommitted);
        return LoopKvStatus::AlreadyCommitted;
    }
    if (s.cfg.n_loops <= 1 || loop_index + 1 != s.cfg.n_loops) {
        s.set(LoopKvStatus::NotFinalPass);
        return LoopKvStatus::NotFinalPass;
    }
    std::vector<size_t> staged;
    for (size_t i = 0; i < s.loops.size(); ++i) {
        if (!s.loops[i].retired && s.loops[i].meta.loop_index == loop_index) {
            staged.push_back(i);
        }
    }
    if (staged.empty()) {
        s.set(LoopKvStatus::MissingLoop);
        return LoopKvStatus::MissingLoop;
    }
    if (staged.size() != s.cfg.rows_per_pass) {
        s.set(LoopKvStatus::MissingRow);
        return LoopKvStatus::MissingRow;
    }
    for (size_t i : staged) {
        if (!s.loops[i].meta.final_pass || !is_lossless_storage(s.loops[i].storage)) {
            s.set(LoopKvStatus::NotFinalPass);
            return LoopKvStatus::NotFinalPass;
        }
    }

    // Verify everything before mutating anything (fail closed).
    std::vector<std::vector<float>> exact(staged.size());
    for (size_t k = 0; k < staged.size(); ++k) {
        const LoopKvStatus st = s.verify_stored_row(s.loops[staged[k]]);
        if (st != LoopKvStatus::Ok) {
            s.set(st);
            return st;
        }
        const LoopKvStatus rs = s.reconstruct(s.loops[staged[k]], exact[k]);
        if (rs != LoopKvStatus::Ok) {
            s.set(rs);
            return rs;
        }
    }

    for (size_t k = 0; k < staged.size(); ++k) {
        const StoredRow & src = s.loops[staged[k]];
        const auto bit = s.base_index.find(base_key(src.meta));
        if (bit == s.base_index.end()) {
            s.set(LoopKvStatus::MissingRow);
            return LoopKvStatus::MissingRow;
        }
        StoredRow & dst = s.base[bit->second];
        dst.payload = floats_to_bytes(exact[k]);
        sha256_of(dst.payload.data(), dst.payload.size(), dst.payload_sha);
        sha256_of(dst.payload.data(), dst.payload.size(), dst.raw_sha);
        dst.storage = LoopKvStorage::ExactRow;
        dst.codec = LoopKvCodec::Lossless;
        dst.rel_error = 0.0;
    }

    // Release every shadow/staging row: after commit they are stale.
    for (size_t i = 0; i < s.loops.size(); ++i) {
        if (s.loops[i].retired) continue;
        if (s.loops[i].tier == LoopKvTier::Hot) s.hot_bytes -= s.loops[i].record_bytes();
        else s.cold_bytes -= s.loops[i].record_bytes();
    }
    s.loops.clear();
    s.loop_index.clear();
    s.shadow_bytes = 0;
    s.staged_bytes = 0;
    s.hot_bytes = 0;
    s.cold_bytes = 0;
    s.committed = true;
    s.committed_loop = loop_index;
    s.set(LoopKvStatus::Ok);
    return LoopKvStatus::Ok;
}

bool LoopKvMemoryBus::is_committed() const noexcept { return impl_->committed; }
uint32_t LoopKvMemoryBus::committed_loop() const noexcept { return impl_->committed_loop; }

// -----------------------------------------------------------------------------
// Serialization
// -----------------------------------------------------------------------------

namespace {

void append_row_record(std::vector<uint8_t> & w, const StoredRow & r) {
    put_u16(w, static_cast<uint16_t>(r.meta.loop_index));
    put_u16(w, static_cast<uint16_t>(r.meta.hop_index));
    put_u16(w, static_cast<uint16_t>(r.meta.layer));
    put_u16(w, static_cast<uint16_t>(r.meta.head));
    w.push_back(static_cast<uint8_t>(r.meta.kind));
    w.push_back(meta_flags(r.meta));
    put_u32(w, r.meta.token_start);
    put_u32(w, r.meta.token_len);
    w.push_back(static_cast<uint8_t>(r.storage));
    put_u32(w, static_cast<uint32_t>(r.payload.size()));
    w.insert(w.end(), r.payload.begin(), r.payload.end());
    w.insert(w.end(), r.raw_sha, r.raw_sha + 32);
    w.insert(w.end(), r.payload_sha, r.payload_sha + 32);
}

} // namespace

LoopKvStatus LoopKvMemoryBus::serialize(std::vector<uint8_t> & wire) const {
    wire.clear();
    Impl & s = *impl_;
    if (!s.configured()) {
        s.set(LoopKvStatus::InvalidConfig);
        return LoopKvStatus::InvalidConfig;
    }
    // Verify every row before writing (payload SHA + raw SHA by reconstruction).
    for (const StoredRow & r : s.base) {
        if (!meta_representable(r.meta)) {
            s.set(LoopKvStatus::MetadataMismatch);
            return LoopKvStatus::MetadataMismatch;
        }
        const LoopKvStatus st = s.verify_stored_row(r);
        if (st != LoopKvStatus::Ok) {
            s.set(st);
            return st;
        }
    }
    uint32_t loop_rows = 0;
    for (const StoredRow & r : s.loops) {
        if (r.retired) continue;
        if (!meta_representable(r.meta)) {
            s.set(LoopKvStatus::MetadataMismatch);
            return LoopKvStatus::MetadataMismatch;
        }
        const LoopKvStatus st = s.verify_stored_row(r);
        if (st != LoopKvStatus::Ok) {
            s.set(st);
            return st;
        }
        ++loop_rows;
    }

    std::vector<uint8_t> header;
    header.reserve(kLoopKvHeaderBytes);
    header.push_back('K');
    header.push_back('V');
    header.push_back('M');
    header.push_back('B');
    put_u16(header, kLoopKvWireVersion);
    uint8_t flags = 0;
    if (s.cfg.share_base) flags |= 1u;
    if (s.committed) flags |= 2u;
    header.push_back(flags);
    header.push_back(static_cast<uint8_t>(s.cfg.codec));
    put_u32(header, s.cfg.head_dim);
    put_u32(header, s.cfg.n_loops);
    put_u32(header, s.cfg.rows_per_pass);
    put_u32(header, static_cast<uint32_t>(s.base.size()));
    put_u32(header, loop_rows);
    put_u32(header, s.committed ? s.committed_loop : kLoopKvNoLoop);
    put_u64(header, s.base_bytes);
    put_u64(header, s.shadow_bytes);
    put_u64(header, s.staged_bytes);
    put_f64_bits(header, s.cfg.row_error_budget);
    put_f64_bits(header, s.cfg.max_ratio);

    std::vector<uint8_t> payload;
    for (size_t i : s.base_order()) append_row_record(payload, s.base[i]);
    for (size_t i : s.loop_order()) append_row_record(payload, s.loops[i]);

    wire = std::move(header);
    wire.insert(wire.end(), payload.begin(), payload.end());
    uint8_t trailer[32];
    sha256_of(wire.data(), wire.size(), trailer);
    wire.insert(wire.end(), trailer, trailer + 32);
    s.set(LoopKvStatus::Ok);
    return LoopKvStatus::Ok;
}

LoopKvStatus LoopKvMemoryBus::deserialize(const uint8_t * wire, size_t len,
                                          LoopKvMemoryBus & out) {
    out.reset();
    Impl & s = *out.impl_;
    if (!wire) {
        s.set(LoopKvStatus::InvalidArgument);
        return LoopKvStatus::InvalidArgument;
    }
    if (len < kLoopKvHeaderBytes + kLoopKvTrailerBytes) {
        s.set(LoopKvStatus::TruncatedWire);
        return LoopKvStatus::TruncatedWire;
    }
    if (!(wire[0] == 'K' && wire[1] == 'V' && wire[2] == 'M' && wire[3] == 'B')) {
        s.set(LoopKvStatus::BadMagic);
        return LoopKvStatus::BadMagic;
    }
    const uint16_t version = read_u16(wire + 4);
    if (version != kLoopKvWireVersion) {
        s.set(LoopKvStatus::UnsupportedVersion);
        return LoopKvStatus::UnsupportedVersion;
    }
    uint8_t trailer[32];
    sha256_of(wire, len - kLoopKvTrailerBytes, trailer);
    if (std::memcmp(trailer, wire + len - kLoopKvTrailerBytes, 32) != 0) {
        s.set(LoopKvStatus::ShaMismatch);
        return LoopKvStatus::ShaMismatch;
    }

    const uint8_t flags = wire[6];
    LoopKvBusConfig cfg;
    cfg.head_dim = read_u32(wire + 8);
    cfg.n_loops = read_u32(wire + 12);
    cfg.rows_per_pass = read_u32(wire + 16);
    const uint32_t base_rows = read_u32(wire + 20);
    const uint32_t loop_rows = read_u32(wire + 24);
    const uint32_t committed_loop = read_u32(wire + 28);
    const uint64_t base_bytes = read_u64(wire + 32);
    const uint64_t shadow_bytes = read_u64(wire + 40);
    const uint64_t staged_bytes = read_u64(wire + 48);
    cfg.row_error_budget = read_f64_bits(wire + 56);
    cfg.max_ratio = read_f64_bits(wire + 64);
    cfg.codec = static_cast<LoopKvCodec>(wire[7]);
    cfg.share_base = (flags & 1u) != 0;
    const bool committed = (flags & 2u) != 0;

    std::string reason;
    if (!loop_kv_config_valid(cfg, &reason)) {
        s.set(LoopKvStatus::MalformedHeader);
        return LoopKvStatus::MalformedHeader;
    }
    if (base_rows == 0 || base_rows > cfg.rows_per_pass) {
        s.set(LoopKvStatus::MalformedHeader);
        return LoopKvStatus::MalformedHeader;
    }
    if (committed && (committed_loop + 1 != cfg.n_loops || loop_rows != 0)) {
        s.set(LoopKvStatus::MetadataMismatch);
        return LoopKvStatus::MetadataMismatch;
    }
    if (!committed && committed_loop != kLoopKvNoLoop) {
        s.set(LoopKvStatus::MetadataMismatch);
        return LoopKvStatus::MetadataMismatch;
    }

    s.cfg = cfg;
    s.committed = committed;
    s.committed_loop = committed ? committed_loop : kLoopKvNoLoop;

    size_t pos = kLoopKvHeaderBytes;
    const size_t end = len - kLoopKvTrailerBytes;
    IdentityKey prev{};
    bool have_prev = false;
    uint32_t parsed = 0;

    while (pos < end) {
        const size_t start = pos;
        if (end - pos < 23) {
            s.set(LoopKvStatus::TruncatedWire);
            return LoopKvStatus::TruncatedWire;
        }
        LoopKvRowMeta m;
        m.loop_index = read_u16(wire + pos);
        m.hop_index = read_u16(wire + pos + 2);
        m.layer = read_u16(wire + pos + 4);
        m.head = read_u16(wire + pos + 6);
        m.kind = static_cast<LoopKvRowKind>(wire[pos + 8]);
        const uint8_t mflags = wire[pos + 9];
        m.anchor = (mflags & 1u) != 0;
        m.pinned = (mflags & 2u) != 0;
        m.final_pass = (mflags & 4u) != 0;
        if ((mflags & 0xF8u) != 0 || (wire[pos + 8] > 1)) {
            s.set(LoopKvStatus::MalformedPayload);
            return LoopKvStatus::MalformedPayload;
        }
        m.token_start = read_u32(wire + pos + 10);
        m.token_len = read_u32(wire + pos + 14);
        const LoopKvStorage storage = static_cast<LoopKvStorage>(wire[pos + 18]);
        const uint32_t plen = read_u32(wire + pos + 19);
        pos += 23;
        if (plen > end - pos || end - pos - plen < 64) {
            s.set(LoopKvStatus::TruncatedWire);
            return LoopKvStatus::TruncatedWire;
        }
        const uint8_t * payload = wire + pos;
        pos += plen;
        const uint8_t * raw_sha = wire + pos;
        pos += 32;
        const uint8_t * payload_sha = wire + pos;
        pos += 32;

        if (m.loop_index >= cfg.n_loops) {
            s.set(LoopKvStatus::LoopIndexMismatch);
            return LoopKvStatus::LoopIndexMismatch;
        }
        if ((m.loop_index == cfg.n_loops - 1) != m.final_pass) {
            s.set(LoopKvStatus::MetadataMismatch);
            return LoopKvStatus::MetadataMismatch;
        }
        if (storage > LoopKvStorage::ExactRow) {
            s.set(LoopKvStatus::MalformedPayload);
            return LoopKvStatus::MalformedPayload;
        }
        const IdentityKey key = identity_key(m);
        if (have_prev && !(prev < key)) {
            s.set(LoopKvStatus::MalformedPayload);
            return LoopKvStatus::MalformedPayload;
        }
        prev = key;
        have_prev = true;

        StoredRow row;
        row.meta = m;
        row.storage = storage;
        row.codec = storage == LoopKvStorage::CompressedDelta ? cfg.codec : LoopKvCodec::Lossless;
        row.payload.assign(payload, payload + plen);
        std::memcpy(row.payload_sha, payload_sha, 32);
        std::memcpy(row.raw_sha, raw_sha, 32);
        row.access = ++s.seq;
        row.tier = LoopKvTier::Hot;

        uint8_t check[32];
        sha256_of(row.payload.data(), row.payload.size(), check);
        if (std::memcmp(check, row.payload_sha, 32) != 0) {
            s.set(LoopKvStatus::TamperDetected);
            return LoopKvStatus::TamperDetected;
        }

        if (m.loop_index == 0) {
            if (storage != LoopKvStorage::ExactRow) {
                s.set(LoopKvStatus::MetadataMismatch);
                return LoopKvStatus::MetadataMismatch;
            }
            if (s.base.size() >= cfg.rows_per_pass || s.base_index.count(base_key(m)) != 0) {
                s.set(LoopKvStatus::DuplicateRow);
                return LoopKvStatus::DuplicateRow;
            }
            s.base_index.emplace(base_key(m), s.base.size());
            s.base_bytes += row.record_bytes();
            s.base.push_back(std::move(row));
        } else {
            const auto bit = s.base_index.find(base_key(m));
            if (bit == s.base_index.end()) {
                s.set(LoopKvStatus::MetadataMismatch);
                return LoopKvStatus::MetadataMismatch;
            }
            row.base_row = static_cast<uint32_t>(bit->second);
            const bool is_final = m.loop_index == cfg.n_loops - 1;
            if (is_final && !is_lossless_storage(storage)) {
                s.set(LoopKvStatus::MetadataMismatch);
                return LoopKvStatus::MetadataMismatch;
            }
            if (!is_final) {
                if (cfg.share_base && !s.within_budget(s.total_looped() + row.record_bytes())) {
                    s.set(LoopKvStatus::OverBudget);
                    return LoopKvStatus::OverBudget;
                }
                s.shadow_bytes += row.record_bytes();
            } else {
                s.staged_bytes += row.record_bytes();
            }
            const auto st = s.verify_stored_row(row);
            if (st != LoopKvStatus::Ok) {
                s.set(st);
                return st;
            }
            s.hot_bytes += row.record_bytes();
            const size_t idx = s.loops.size();
            s.loop_index[base_key(m)][m.loop_index] = idx;
            s.loops.push_back(std::move(row));
        }
        if (start == pos) {
            s.set(LoopKvStatus::MalformedPayload);
            return LoopKvStatus::MalformedPayload;
        }
        ++parsed;
    }

    if (pos != end) {
        s.set(LoopKvStatus::TrailingBytes);
        return LoopKvStatus::TrailingBytes;
    }
    if (parsed != static_cast<uint32_t>(s.base.size()) + loop_rows) {
        s.set(LoopKvStatus::MalformedPayload);
        return LoopKvStatus::MalformedPayload;
    }
    if (s.base.size() != base_rows || s.base_bytes != base_bytes ||
        s.shadow_bytes != shadow_bytes || s.staged_bytes != staged_bytes) {
        s.set(LoopKvStatus::MetadataMismatch);
        return LoopKvStatus::MetadataMismatch;
    }
    // Every stored row must verify against its raw SHA.
    for (const StoredRow & r : s.base) {
        const LoopKvStatus st = s.verify_stored_row(r);
        if (st != LoopKvStatus::Ok) {
            s.set(st);
            return st;
        }
    }
    s.set(LoopKvStatus::Ok);
    return LoopKvStatus::Ok;
}

// -----------------------------------------------------------------------------
// Tiering
// -----------------------------------------------------------------------------

LoopKvStatus LoopKvMemoryBus::spill_cold_if_needed(uint32_t * spilled) {
    Impl & s = *impl_;
    if (spilled) *spilled = 0;
    if (s.cfg.hot_budget_bytes == 0) {
        s.set(LoopKvStatus::Ok);
        return LoopKvStatus::Ok;
    }
    uint32_t count = 0;
    while (s.hot_bytes > s.cfg.hot_budget_bytes) {
        size_t victim = s.loops.size();
        bool found = false;
        for (size_t i = 0; i < s.loops.size(); ++i) {
            StoredRow & r = s.loops[i];
            if (r.retired || r.tier != LoopKvTier::Hot || s.protected_row(r)) continue;
            if (!found) {
                victim = i;
                found = true;
                continue;
            }
            const StoredRow & v = s.loops[victim];
            const bool better =
                    r.meta.loop_index > v.meta.loop_index ||
                    (r.meta.loop_index == v.meta.loop_index &&
                     (r.access < v.access ||
                      (r.access == v.access &&
                       loop_kv_row_identity(r.meta) < loop_kv_row_identity(v.meta))));
            if (better) victim = i;
        }
        if (!found) {
            s.set(LoopKvStatus::CapacityExceeded);
            return LoopKvStatus::CapacityExceeded;
        }
        StoredRow & r = s.loops[victim];
        const uint64_t rec = r.record_bytes();
        r.tier = LoopKvTier::Cold;
        s.hot_bytes -= rec;
        s.cold_bytes += rec;
        ++s.spill_events;
        ++count;
    }
    if (spilled) *spilled = count;
    s.set(LoopKvStatus::Ok);
    return LoopKvStatus::Ok;
}

LoopKvStatus LoopKvMemoryBus::evict_cold(uint64_t target_cold_bytes, uint32_t * evicted) {
    Impl & s = *impl_;
    if (evicted) *evicted = 0;
    uint32_t count = 0;
    while (s.cold_bytes > target_cold_bytes) {
        size_t victim = s.loops.size();
        bool found = false;
        for (size_t i = 0; i < s.loops.size(); ++i) {
            StoredRow & r = s.loops[i];
            if (r.retired || r.tier != LoopKvTier::Cold || s.protected_row(r)) continue;
            if (!found) {
                victim = i;
                found = true;
                continue;
            }
            const StoredRow & v = s.loops[victim];
            const bool better =
                    r.access < v.access ||
                    (r.access == v.access &&
                     loop_kv_row_identity(r.meta) < loop_kv_row_identity(v.meta));
            if (better) victim = i;
        }
        if (!found) {
            s.evicted_rows += count;
            if (evicted) *evicted = count;
            s.set(LoopKvStatus::CapacityExceeded);
            return LoopKvStatus::CapacityExceeded;
        }
        StoredRow & r = s.loops[victim];
        s.cold_bytes -= r.record_bytes();
        s.detach_loop_row(victim);
        r.retired = true;
        ++count;
    }
    s.evicted_rows += count;
    if (evicted) *evicted = count;
    s.set(LoopKvStatus::Ok);
    return LoopKvStatus::Ok;
}

LoopKvStatus LoopKvMemoryBus::touch_row(const LoopKvRowMeta & meta) {
    Impl & s = *impl_;
    if (meta.loop_index == 0) {
        const StoredRow * r = s.find_base(meta);
        if (!r) {
            s.set(LoopKvStatus::MissingRow);
            return LoopKvStatus::MissingRow;
        }
        s.set(LoopKvStatus::Ok);
        return LoopKvStatus::Ok;
    }
    LoopKvStatus why = LoopKvStatus::Ok;
    const StoredRow * found = s.find_loop(meta, &why);
    if (!found) {
        s.set(why);
        return why;
    }
    const auto oit = s.loop_index.find(base_key(meta));
    const size_t idx = oit->second[meta.loop_index];
    StoredRow & r = s.loops[idx];
    r.access = ++s.seq;
    if (r.tier == LoopKvTier::Cold) {
        const uint64_t rec = r.record_bytes();
        if (s.cfg.hot_budget_bytes != 0 && s.hot_bytes + rec > s.cfg.hot_budget_bytes) {
            const LoopKvStatus sp = spill_cold_if_needed(nullptr);
            if (sp != LoopKvStatus::Ok) {
                s.set(sp);
                return sp;
            }
        }
        if (s.cfg.hot_budget_bytes != 0 && s.hot_bytes + rec > s.cfg.hot_budget_bytes) {
            s.set(LoopKvStatus::CapacityExceeded);
            return LoopKvStatus::CapacityExceeded;
        }
        r.tier = LoopKvTier::Hot;
        s.cold_bytes -= rec;
        s.hot_bytes += rec;
    }
    s.set(LoopKvStatus::Ok);
    return LoopKvStatus::Ok;
}

// -----------------------------------------------------------------------------
// Stats / receipt
// -----------------------------------------------------------------------------

LoopKvStats LoopKvMemoryBus::stats() const {
    const Impl & s = *impl_;
    LoopKvStats st;
    st.status = s.last;
    st.loops_stored = s.loops_stored();
    st.base_rows = static_cast<uint32_t>(s.base.size());
    st.base_bytes = s.base_bytes;
    st.shadow_bytes = s.shadow_bytes;
    st.staged_bytes = s.staged_bytes;
    st.kv_bytes_base = s.base_bytes;
    st.kv_bytes_looped = s.total_looped();
    st.kv_bytes_staged = s.staged_bytes;
    st.kv_bytes_peak = s.total_peak();
    const long double unshared =
            static_cast<long double>(s.base_bytes) * static_cast<long double>(s.cfg.n_loops);
    st.unshared_control_bytes =
            unshared >= static_cast<long double>(std::numeric_limits<uint64_t>::max())
                    ? std::numeric_limits<uint64_t>::max()
                    : static_cast<uint64_t>(unshared);
    st.kv_bytes_base = s.base_bytes;
    st.ratio = s.base_bytes == 0
                       ? (s.total_looped() == 0 ? 1.0 : std::numeric_limits<double>::infinity())
                       : static_cast<double>(s.total_looped()) / static_cast<double>(s.base_bytes);
    st.max_ratio = s.cfg.max_ratio;
    st.within_budget = s.within_budget(s.total_looped());
    st.row_error_budget = s.cfg.row_error_budget;

    double sum = 0.0;
    uint64_t count = 0;
    for (const StoredRow & r : s.loops) {
        if (r.retired) continue;
        if (r.meta.loop_index == s.cfg.n_loops - 1) {
            ++st.staged_rows;
        } else {
            ++st.shadow_rows;
        }
        switch (r.storage) {
            case LoopKvStorage::SharedBase: ++st.shared_rows; break;
            case LoopKvStorage::ExactDelta: ++st.exact_delta_rows; break;
            case LoopKvStorage::CompressedDelta: ++st.compressed_rows; break;
            case LoopKvStorage::ExactRow: ++st.exact_row_rows; break;
        }
        if (r.storage == LoopKvStorage::CompressedDelta) {
            st.codec_rows[static_cast<int>(r.codec)]++;
        }
        st.max_row_rel_error = std::max(st.max_row_rel_error, r.rel_error);
        sum += r.rel_error;
        ++count;
        if (r.tier == LoopKvTier::Hot) ++st.hot_rows;
        else ++st.cold_rows;
    }
    st.mean_row_rel_error = count == 0 ? 0.0 : sum / static_cast<double>(count);
    st.hot_bytes = s.hot_bytes;
    st.cold_bytes = s.cold_bytes;
    st.spill_events = s.spill_events;
    st.evicted_rows = s.evicted_rows;
    st.committed_loop = s.committed_loop;
    st.committed = s.committed;
    return st;
}

LoopKvStatus LoopKvMemoryBus::last_status() const noexcept { return impl_->last; }
const char * LoopKvMemoryBus::last_status_reason() const noexcept {
    return loop_kv_status_reason(impl_->last);
}

std::string loop_kv_receipt_canonical(const LoopKvReceipt & r) {
    std::string s = "kvmb-receipt/v1";
    s += " loops=" + std::to_string(r.n_loops);
    s += " rows_per_pass=" + std::to_string(r.rows_per_pass);
    s += " head_dim=" + std::to_string(r.head_dim);
    s += " base_rows=" + std::to_string(r.base_rows);
    s += " shadow_rows=" + std::to_string(r.shadow_rows);
    s += " staged_rows=" + std::to_string(r.staged_rows);
    s += " compressed=" + std::to_string(r.compressed_rows);
    s += " exact_delta=" + std::to_string(r.exact_delta_rows);
    s += " shared=" + std::to_string(r.shared_rows);
    s += " exact_row=" + std::to_string(r.exact_row_rows);
    s += " committed_loop=" +
         (r.committed ? std::to_string(r.committed_loop) : std::string("none"));
    s += " base_bytes=" + std::to_string(r.base_bytes);
    s += " shadow_bytes=" + std::to_string(r.shadow_bytes);
    s += " staged_bytes=" + std::to_string(r.staged_bytes);
    s += " kv_bytes_base=" + std::to_string(r.kv_bytes_base);
    s += " kv_bytes_looped=" + std::to_string(r.kv_bytes_looped);
    s += " ratio=" + fmt_double(r.ratio, "%.9f");
    s += " max_ratio=" + fmt_double(r.max_ratio, "%.9f");
    s += " within_budget=" + std::string(r.within_budget ? "1" : "0");
    s += " max_row_rel_error=" + fmt_double(r.max_row_rel_error, "%.9e");
    s += " wire_sha256=" + r.wire_sha256;
    return s;
}

LoopKvReceipt loop_kv_receipt(const std::vector<uint8_t> & wire, const LoopKvStats & stats) {
    LoopKvReceipt r;
    if (wire.size() >= kLoopKvHeaderBytes) {
        r.n_loops = read_u32(wire.data() + 12);
        r.rows_per_pass = read_u32(wire.data() + 16);
        r.head_dim = read_u32(wire.data() + 8);
    }
    r.base_rows = stats.base_rows;
    r.shadow_rows = stats.shadow_rows;
    r.staged_rows = stats.staged_rows;
    r.compressed_rows = stats.compressed_rows;
    r.exact_delta_rows = stats.exact_delta_rows;
    r.shared_rows = stats.shared_rows;
    r.exact_row_rows = stats.exact_row_rows;
    r.committed_loop = stats.committed_loop;
    r.committed = stats.committed;
    r.base_bytes = stats.base_bytes;
    r.shadow_bytes = stats.shadow_bytes;
    r.staged_bytes = stats.staged_bytes;
    r.kv_bytes_base = stats.kv_bytes_base;
    r.kv_bytes_looped = stats.kv_bytes_looped;
    r.ratio = stats.ratio;
    r.max_ratio = stats.max_ratio;
    r.within_budget = stats.within_budget;
    r.max_row_rel_error = stats.max_row_rel_error;
    r.wire_sha256 = wire.empty() ? std::string() : sha256_hex_of(wire.data(), wire.size());
    r.canonical = loop_kv_receipt_canonical(r);
    r.receipt_sha256 = sha256_hex_of(
            reinterpret_cast<const uint8_t *>(r.canonical.data()), r.canonical.size());
    return r;
}

// -----------------------------------------------------------------------------
// Test seams
// -----------------------------------------------------------------------------

bool LoopKvMemoryBus::mutate_row_payload_for_test(const LoopKvRowMeta & meta, size_t offset,
                                                  uint8_t xor_mask) {
    Impl & s = *impl_;
    StoredRow * row = nullptr;
    if (meta.loop_index == 0) {
        const auto it = s.base_index.find(base_key(meta));
        if (it == s.base_index.end()) return false;
        row = &s.base[it->second];
    } else {
        const auto oit = s.loop_index.find(base_key(meta));
        if (oit == s.loop_index.end()) return false;
        const auto iit = oit->second.find(meta.loop_index);
        if (iit == oit->second.end()) return false;
        row = &s.loops[iit->second];
    }
    if (offset >= row->payload.size()) return false;
    row->payload[offset] ^= xor_mask;
    return true;
}

bool LoopKvMemoryBus::mutate_row_loop_index_for_test(const LoopKvRowMeta & meta,
                                                     uint32_t new_loop_index) {
    Impl & s = *impl_;
    if (meta.loop_index == 0) return false;
    const auto oit = s.loop_index.find(base_key(meta));
    if (oit == s.loop_index.end()) return false;
    const auto iit = oit->second.find(meta.loop_index);
    if (iit == oit->second.end()) return false;
    s.loops[iit->second].meta.loop_index = new_loop_index;
    return true;
}

bool LoopKvMemoryBus::mutate_row_layer_for_test(const LoopKvRowMeta & meta,
                                                uint32_t new_layer) {
    Impl & s = *impl_;
    if (meta.loop_index == 0) {
        const auto it = s.base_index.find(base_key(meta));
        if (it == s.base_index.end()) return false;
        s.base[it->second].meta.layer = new_layer;
        return true;
    }
    const auto oit = s.loop_index.find(base_key(meta));
    if (oit == s.loop_index.end()) return false;
    const auto iit = oit->second.find(meta.loop_index);
    if (iit == oit->second.end()) return false;
    s.loops[iit->second].meta.layer = new_layer;
    return true;
}

} // namespace loopkv
} // namespace cyber_llama
