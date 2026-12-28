// Clean-room deterministic calibrated hybrid KV codec (PROTOTYPE, R289).
// Composes the completed kv_rotation_calibrator (transform/scale calibration),
// kv_mixed_precision_codec (KVMP) and kv_rot_entropy_codec (KVRE) plus an
// optional sparse outlier split. Classical CPU code, C++17 standard library
// only. No quantum algorithm, quantum speedup, GPU or accelerator claim.

#include "cyber_llama/kv_calibrated_hybrid.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "cyber_llama/kv_mixed_precision_codec.hpp"
#include "cyber_llama/kv_rot_entropy_codec.hpp"

namespace cyber_llama {
namespace kvch {

namespace {

using kvrot::Transform;
using kvrot::TransformKind;
using kvrot::TransformSpec;

constexpr size_t   kHeader = kKvChHeaderBytes;
constexpr size_t   kTrailer = kKvChTrailerBytes;
constexpr size_t   kTransformMetaFixed = 36;

constexpr uint8_t kFlagRaw            = 1u << 0;
constexpr uint8_t kFlagOuterOutlier   = 1u << 1;
constexpr uint8_t kFlagInnerKvre      = 1u << 2;
constexpr uint8_t kFlagCalibrated     = 1u << 3;
constexpr uint8_t kFlagBuiltinOutlier = 1u << 4;
constexpr uint8_t kFlagKnownMask      = 0x1Fu;

constexpr double kInf = std::numeric_limits<double>::infinity();

bool finite_f(float v) { return std::isfinite(v); }
bool finite_d(double v) { return std::isfinite(v); }
bool pow2(uint32_t v) { return v != 0 && (v & (v - 1u)) == 0; }

// -----------------------------------------------------------------------------
// Little-endian primitives
// -----------------------------------------------------------------------------

void put_u16(std::vector<uint8_t> & b, uint16_t v) {
    b.push_back(static_cast<uint8_t>(v & 0xFFu));
    b.push_back(static_cast<uint8_t>((v >> 8) & 0xFFu));
}
void put_u32(std::vector<uint8_t> & b, uint32_t v) {
    for (int i = 0; i < 4; ++i) b.push_back(static_cast<uint8_t>((v >> (8 * i)) & 0xFFu));
}
void put_u64(std::vector<uint8_t> & b, uint64_t v) {
    for (int i = 0; i < 8; ++i) b.push_back(static_cast<uint8_t>((v >> (8 * i)) & 0xFFu));
}
void put_f32(std::vector<uint8_t> & b, float v) {
    uint32_t bits = 0;
    std::memcpy(&bits, &v, sizeof(bits));
    put_u32(b, bits);
}
void put_f64(std::vector<uint8_t> & b, double v) {
    uint64_t bits = 0;
    std::memcpy(&bits, &v, sizeof(bits));
    put_u64(b, bits);
}

uint16_t get_u16(const uint8_t * p) {
    return static_cast<uint16_t>(static_cast<uint16_t>(p[0]) |
                                (static_cast<uint16_t>(p[1]) << 8));
}
uint32_t get_u32(const uint8_t * p) {
    return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
}
uint64_t get_u64(const uint8_t * p) {
    uint64_t v = 0;
    for (int i = 7; i >= 0; --i) v = (v << 8) | static_cast<uint64_t>(p[i]);
    return v;
}
float get_f32(const uint8_t * p) {
    const uint32_t bits = get_u32(p);
    float v = 0.0f;
    std::memcpy(&v, &bits, sizeof(v));
    return v;
}
double get_f64(const uint8_t * p) {
    const uint64_t bits = get_u64(p);
    double v = 0.0;
    std::memcpy(&v, &bits, sizeof(v));
    return v;
}

// -----------------------------------------------------------------------------
// Canonical text formatting
// -----------------------------------------------------------------------------

std::string fmt_u64(uint64_t v) {
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%llu", static_cast<unsigned long long>(v));
    return std::string(buf);
}
std::string fmt_u32(uint32_t v) {
    char buf[24];
    std::snprintf(buf, sizeof(buf), "%u", v);
    return std::string(buf);
}
std::string fmt_i32(int32_t v) {
    char buf[24];
    std::snprintf(buf, sizeof(buf), "%d", static_cast<int>(v));
    return std::string(buf);
}
std::string fmt_double(double v) {
    char buf[40];
    std::snprintf(buf, sizeof(buf), "%.17g", v);
    return std::string(buf);
}
std::string fmt_hex16(uint64_t v) {
    char buf[24];
    std::snprintf(buf, sizeof(buf), "%016llx", static_cast<unsigned long long>(v));
    return std::string(buf);
}
std::string fmt_bool(bool v) { return v ? "1" : "0"; }

bool parse_u64(const std::string & s, uint64_t & out) {
    if (s.empty()) return false;
    char * end = nullptr;
    errno = 0;
    const unsigned long long v = std::strtoull(s.c_str(), &end, 10);
    if (errno != 0 || end == nullptr || *end != '\0') return false;
    out = static_cast<uint64_t>(v);
    return true;
}
bool parse_u32(const std::string & s, uint32_t & out) {
    uint64_t v = 0;
    if (!parse_u64(s, v) || v > 0xFFFFFFFFull) return false;
    out = static_cast<uint32_t>(v);
    return true;
}
bool parse_u8(const std::string & s, uint8_t & out) {
    uint32_t v = 0;
    if (!parse_u32(s, v) || v > 0xFFu) return false;
    out = static_cast<uint8_t>(v);
    return true;
}
bool parse_double(const std::string & s, double & out) {
    if (s.empty()) return false;
    char * end = nullptr;
    errno = 0;
    const double v = std::strtod(s.c_str(), &end);
    if (errno != 0 || end == nullptr || *end != '\0' || !finite_d(v)) return false;
    out = v;
    return true;
}
bool parse_bool(const std::string & s, bool & out) {
    if (s == "0") { out = false; return true; }
    if (s == "1") { out = true; return true; }
    return false;
}

std::vector<std::string> split_char(const std::string & s, char sep) {
    std::vector<std::string> parts;
    std::string cur;
    for (char c : s) {
        if (c == sep) { parts.push_back(cur); cur.clear(); }
        else cur.push_back(c);
    }
    parts.push_back(cur);
    return parts;
}

// -----------------------------------------------------------------------------
// Status
// -----------------------------------------------------------------------------

bool status_is_nodata(KvChStatus s) {
    return s == KvChStatus::NoCalibration || s == KvChStatus::NoCandidate ||
           s == KvChStatus::BudgetUnsatisfiable || s == KvChStatus::ByteCapUnsatisfiable;
}

const char * default_reason(KvChStatus s) {
    switch (s) {
        case KvChStatus::Ok: return "OK";
        case KvChStatus::NoCalibration: return "no-calibration";
        case KvChStatus::NoCandidate: return "no-candidate";
        case KvChStatus::BudgetUnsatisfiable: return "error-budget-unsatisfiable";
        case KvChStatus::ByteCapUnsatisfiable: return "byte-cap-unsatisfiable";
        case KvChStatus::InvalidArgument: return "invalid-argument";
        case KvChStatus::InvalidConfig: return "invalid-config";
        case KvChStatus::NonFiniteInput: return "non-finite-input";
        case KvChStatus::ShapeMismatch: return "shape-mismatch";
        case KvChStatus::OverflowLimit: return "overflow-limit";
        case KvChStatus::MalformedSerialization: return "malformed-serialization";
        case KvChStatus::UnsupportedVersion: return "unsupported-version";
        case KvChStatus::ChecksumMismatch: return "checksum-mismatch";
        case KvChStatus::DigestMismatch: return "tamper-detected";
        case KvChStatus::TruncatedWire: return "truncated-wire";
        case KvChStatus::TrailingBytes: return "trailing-bytes";
        case KvChStatus::InnerCodecFailure: return "inner-codec-failure";
        case KvChStatus::TransformRestoreFailure: return "transform-restore-failure";
        case KvChStatus::ModelMismatch: return "model-mismatch";
    }
    return "unknown-status";
}

// -----------------------------------------------------------------------------
// Error metrics
// -----------------------------------------------------------------------------

struct ErrorMetrics {
    double rel_frobenius = 0.0;
    double mae = 0.0;
    double max_abs = 0.0;
};

ErrorMetrics measure_error(const float * a, const float * b, size_t n) {
    ErrorMetrics m;
    double num = 0.0;
    double den = 0.0;
    double sum_abs = 0.0;
    double max_abs = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double d = static_cast<double>(a[i]) - static_cast<double>(b[i]);
        const double av = static_cast<double>(a[i]);
        num += d * d;
        den += av * av;
        const double ad = std::fabs(d);
        sum_abs += ad;
        if (ad > max_abs) max_abs = ad;
    }
    if (den > 0.0) {
        m.rel_frobenius = std::sqrt(num / den);
    } else {
        m.rel_frobenius = (num == 0.0) ? 0.0 : 1.0;
    }
    if (n > 0) m.mae = sum_abs / static_cast<double>(n);
    m.max_abs = max_abs;
    return m;
}

// -----------------------------------------------------------------------------
// Geometry / calibration helpers
// -----------------------------------------------------------------------------

uint32_t resolve_dim(uint32_t width, uint32_t requested) {
    if (width == 0) return 0;
    if (requested != 0) {
        if (requested > kKvChMaxDim || width % requested != 0) return 0;
        return requested;
    }
    uint32_t best = 1;
    for (uint32_t d = 1; d <= kKvChMaxDim && d <= width; d <<= 1) {
        if (width % d == 0 && d <= 64) best = d;
    }
    return best;
}

bool all_finite(const float * data, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        if (!finite_f(data[i])) return false;
    }
    return true;
}

// Deterministic cap on calibration blocks handed to the calibrator search.
constexpr uint64_t kMaxCalibBlocks = 4096;

struct CalibView {
    uint32_t dim = 0;
    uint32_t blocks_per_row = 0;
    std::vector<kvrot::CalibrationBlock> blocks;
    std::vector<double> column_rms;
    uint64_t elements = 0;
};

CalibView build_calibration_view(const float * data, uint32_t rows, uint32_t width,
                                 uint32_t dim) {
    CalibView v;
    v.dim = dim;
    if (dim == 0 || width % dim != 0) return v;
    v.blocks_per_row = width / dim;
    const uint64_t total_blocks = static_cast<uint64_t>(rows) * v.blocks_per_row;
    uint64_t stride = 1;
    if (total_blocks > kMaxCalibBlocks) {
        stride = (total_blocks + kMaxCalibBlocks - 1) / kMaxCalibBlocks;
    }
    std::vector<double> acc(dim, 0.0);
    uint64_t used_vectors = 0;
    for (uint32_t r = 0; r < rows; ++r) {
        if (r % stride != 0) continue;
        for (uint32_t b = 0; b < v.blocks_per_row; ++b) {
            kvrot::CalibrationBlock cb;
            cb.layer = 0;
            cb.head = b;
            cb.dim = dim;
            const size_t base = static_cast<size_t>(r) * width + static_cast<size_t>(b) * dim;
            cb.values.assign(data + base, data + base + dim);
            for (uint32_t j = 0; j < dim; ++j) {
                const double x = static_cast<double>(cb.values[j]);
                acc[j] += x * x;
            }
            ++used_vectors;
            v.elements += dim;
            v.blocks.push_back(std::move(cb));
        }
    }
    v.column_rms.assign(dim, 0.0);
    if (used_vectors > 0) {
        for (uint32_t j = 0; j < dim; ++j) {
            v.column_rms[j] = std::sqrt(acc[j] / static_cast<double>(used_vectors));
        }
    }
    return v;
}

// -----------------------------------------------------------------------------
// Transform candidates
// -----------------------------------------------------------------------------

struct TransformChoice {
    TransformSpec spec;
    std::vector<double> scales;
    bool calibrated = false; // selected from data calibration (not a fixed control)
    Transform transform;
};

std::string transform_key(const TransformSpec & spec, const std::vector<double> & scales) {
    std::string k = kvrot::transform_kind_name(spec.kind);
    k += ":" + fmt_u32(spec.dim) + ":" + fmt_u32(spec.block_size) + ":" +
         fmt_u64(spec.seed) + ":" + fmt_double(spec.angle) + ":" + fmt_double(spec.alpha);
    if (!scales.empty()) {
        k += ":s";
        for (double s : scales) k += ":" + fmt_double(s);
    }
    return k;
}

bool add_transform_choice(std::vector<TransformChoice> & out, std::set<std::string> & seen,
                          const TransformSpec & spec, const std::vector<double> & scales,
                          const std::vector<double> & column_rms, bool calibrated) {
    const std::string key = transform_key(spec, scales);
    if (seen.count(key) != 0) return false;
    TransformChoice choice;
    choice.spec = spec;
    choice.scales = scales;
    choice.calibrated = calibrated;
    kvrot::KvRotStatus s;
    if (spec.kind == TransformKind::ChannelScale && scales.empty()) {
        s = kvrot::build_transform(spec, column_rms, choice.transform, nullptr);
        if (s == kvrot::KvRotStatus::Ok) choice.scales = choice.transform.scales;
    } else {
        s = kvrot::restore_transform(spec, scales, choice.transform, nullptr);
    }
    if (s != kvrot::KvRotStatus::Ok) return false;
    seen.insert(key);
    out.push_back(std::move(choice));
    return true;
}

std::vector<TransformChoice> build_transform_choices(const CalibView & view,
                                                     const HybridConfig & cfg,
                                                     kvrot::CalibrationResult * calib_result,
                                                     bool * calib_ok) {
    std::vector<TransformChoice> out;
    std::set<std::string> seen;
    const uint32_t dim = view.dim;
    if (dim == 0) return out;

    if (cfg.include_identity) {
        TransformSpec spec;
        spec.kind = TransformKind::Identity;
        spec.dim = dim;
        add_transform_choice(out, seen, spec, {}, view.column_rms, false);
    }
    if (cfg.include_hadamard && dim >= 2 && pow2(dim)) {
        TransformSpec spec;
        spec.kind = TransformKind::Hadamard;
        spec.dim = dim;
        add_transform_choice(out, seen, spec, {}, view.column_rms, false);
    }
    if (cfg.include_block_hadamard && dim >= 4) {
        uint32_t block = 2;
        while (block * 2 <= dim && block * 2 <= 8) block *= 2;
        if (dim % block == 0 && pow2(block)) {
            TransformSpec spec;
            spec.kind = TransformKind::BlockHadamard;
            spec.dim = dim;
            spec.block_size = block;
            add_transform_choice(out, seen, spec, {}, view.column_rms, false);
        }
    }
    if (cfg.include_random) {
        const uint32_t seeds = std::min<uint32_t>(cfg.random_seeds, 8);
        for (uint32_t i = 0; i < seeds; ++i) {
            TransformSpec spec;
            spec.kind = TransformKind::RandomOrthogonal;
            spec.dim = dim;
            spec.seed = cfg.seed + static_cast<uint64_t>(i) * 0x9E3779B97F4A7C15ull;
            add_transform_choice(out, seen, spec, {}, view.column_rms, false);
        }
    }
    if (cfg.include_channel_scale) {
        TransformSpec spec;
        spec.kind = TransformKind::ChannelScale;
        spec.dim = dim;
        spec.alpha = cfg.channel_alpha;
        add_transform_choice(out, seen, spec, {}, view.column_rms, true);
    }

    *calib_ok = false;
    if (cfg.use_calibrator_search && !view.blocks.empty()) {
        kvrot::CalibrationConfig cc;
        cc.target_bits = cfg.calib_bits;
        cc.quant_block = (cfg.quant_block != 0 && cfg.quant_block <= dim &&
                          dim % cfg.quant_block == 0)
                             ? cfg.quant_block
                             : 0;
        cc.random_seeds = std::min<uint32_t>(cfg.random_seeds, 8);
        cc.seed = cfg.seed;
        cc.control_seed = cfg.control_seed;
        cc.max_elements = cfg.max_elements;
        *calib_result = kvrot::CalibrationResult{};
        const kvrot::KvRotStatus s = kvrot::calibrate(view.blocks, cc, *calib_result);
        if (s == kvrot::KvRotStatus::Ok) {
            *calib_ok = true;
            add_transform_choice(out, seen, calib_result->best.spec,
                                 calib_result->best.scales, view.column_rms, true);
        }
    }
    return out;
}

// -----------------------------------------------------------------------------
// Sparse outlier split
// -----------------------------------------------------------------------------

struct OutlierSet {
    std::vector<uint32_t> indices; // strictly ascending
    std::vector<float> values;
};

OutlierSet select_outliers(const std::vector<float> & y, uint32_t rows, uint32_t width,
                           double sigma, double max_fraction, uint64_t max_total) {
    OutlierSet set;
    if (sigma <= 0.0 || max_fraction <= 0.0 || width == 0 || max_total == 0) return set;
    struct Item {
        float mag;
        uint32_t idx;
    };
    const uint64_t per_row_cap = std::max<uint64_t>(
        1, static_cast<uint64_t>(std::floor(max_fraction * static_cast<double>(width))));
    std::vector<Item> all;
    for (uint32_t r = 0; r < rows; ++r) {
        const size_t base = static_cast<size_t>(r) * width;
        double ss = 0.0;
        for (uint32_t j = 0; j < width; ++j) {
            const double v = static_cast<double>(y[base + j]);
            ss += v * v;
        }
        const double rms = std::sqrt(ss / static_cast<double>(width));
        const double thr = sigma * rms;
        std::vector<Item> row;
        for (uint32_t j = 0; j < width; ++j) {
            const float v = y[base + j];
            const double av = std::fabs(static_cast<double>(v));
            if (finite_f(v) && av > thr) row.push_back({static_cast<float>(av), static_cast<uint32_t>(base + j)});
        }
        std::sort(row.begin(), row.end(), [](const Item & a, const Item & b) {
            if (a.mag != b.mag) return a.mag > b.mag;
            return a.idx < b.idx;
        });
        if (row.size() > per_row_cap) row.resize(static_cast<size_t>(per_row_cap));
        all.insert(all.end(), row.begin(), row.end());
    }
    std::sort(all.begin(), all.end(), [](const Item & a, const Item & b) {
        if (a.mag != b.mag) return a.mag > b.mag;
        return a.idx < b.idx;
    });
    if (all.size() > max_total) all.resize(static_cast<size_t>(max_total));
    std::sort(all.begin(), all.end(), [](const Item & a, const Item & b) {
        return a.idx < b.idx;
    });
    set.indices.reserve(all.size());
    set.values.reserve(all.size());
    for (const Item & it : all) {
        set.indices.push_back(it.idx);
        set.values.push_back(y[it.idx]);
    }
    return set;
}

std::vector<uint8_t> build_outlier_meta(const OutlierSet & set) {
    std::vector<uint8_t> meta;
    put_u32(meta, static_cast<uint32_t>(set.indices.size()));
    uint32_t prev = 0;
    for (size_t i = 0; i < set.indices.size(); ++i) {
        const uint32_t delta = (i == 0) ? set.indices[i] : (set.indices[i] - prev);
        put_u32(meta, delta);
        prev = set.indices[i];
    }
    for (float v : set.values) put_f32(meta, v);
    return meta;
}

// Parses outlier meta; rejects unsorted/duplicate/out-of-range indices.
bool parse_outlier_meta(const uint8_t * p, size_t len, uint64_t elements,
                        uint64_t max_outliers, OutlierSet & out, std::string * why) {
    auto fail = [&](const char * r) { if (why) *why = r; return false; };
    if (len < 4) return fail("outlier-meta-short");
    const uint32_t count = get_u32(p);
    if (count > max_outliers) return fail("outlier-count-limit");
    if (static_cast<uint64_t>(count) > elements) return fail("outlier-count-exceeds-elements");
    const uint64_t expect = 4ull + 8ull * count;
    if (len != expect) return fail("outlier-meta-size");
    out.indices.assign(count, 0);
    out.values.assign(count, 0.0f);
    uint32_t prev = 0;
    for (uint32_t i = 0; i < count; ++i) {
        const uint32_t delta = get_u32(p + 4 + 4 * static_cast<size_t>(i));
        uint64_t idx = 0;
        if (i == 0) {
            idx = delta;
        } else {
            if (delta == 0) return fail("outlier-index-not-increasing");
            idx = static_cast<uint64_t>(prev) + delta;
        }
        if (idx >= elements) return fail("outlier-index-out-of-range");
        out.indices[i] = static_cast<uint32_t>(idx);
        prev = static_cast<uint32_t>(idx);
    }
    for (uint32_t i = 0; i < count; ++i) {
        const float v = get_f32(p + 4 + 4ull * count + 4ull * i);
        if (!finite_f(v)) return fail("outlier-value-non-finite");
        out.values[i] = v;
    }
    return true;
}

// -----------------------------------------------------------------------------
// Transform meta
// -----------------------------------------------------------------------------

std::vector<uint8_t> build_transform_meta(const TransformSpec & spec,
                                         const std::vector<double> & scales,
                                         bool calibrated) {
    std::vector<uint8_t> meta;
    meta.push_back(static_cast<uint8_t>(spec.kind));
    meta.push_back(calibrated ? 1 : 0);
    put_u16(meta, static_cast<uint16_t>(spec.dim));
    put_u16(meta, static_cast<uint16_t>(spec.block_size));
    put_u16(meta, 0);
    put_u64(meta, spec.seed);
    put_f64(meta, spec.angle);
    put_f64(meta, spec.alpha);
    put_u16(meta, static_cast<uint16_t>(scales.size()));
    put_u16(meta, 0);
    for (double s : scales) put_f64(meta, s);
    return meta;
}

bool parse_transform_meta(const uint8_t * p, size_t len, TransformSpec & spec,
                          std::vector<double> & scales, bool & calibrated,
                          std::string * why) {
    auto fail = [&](const char * r) { if (why) *why = r; return false; };
    if (len < kTransformMetaFixed) return fail("transform-meta-short");
    spec = TransformSpec{};
    calibrated = false;
    const uint8_t kind = p[0];
    if (kind > static_cast<uint8_t>(TransformKind::ChannelScale)) return fail("transform-kind");
    spec.kind = static_cast<TransformKind>(kind);
    if (p[1] > 1) return fail("transform-origin");
    calibrated = p[1] == 1;
    spec.dim = get_u16(p + 2);
    spec.block_size = get_u16(p + 4);
    if (get_u16(p + 6) != 0) return fail("transform-reserved");
    spec.seed = get_u64(p + 8);
    spec.angle = get_f64(p + 16);
    spec.alpha = get_f64(p + 24);
    const uint16_t count = get_u16(p + 32);
    if (get_u16(p + 34) != 0) return fail("transform-reserved");
    if (len != kTransformMetaFixed + 8ull * count) return fail("transform-meta-size");
    if (spec.dim == 0 || spec.dim > kKvChMaxDim) return fail("transform-dim");
    if (!finite_d(spec.angle) || !finite_d(spec.alpha)) return fail("transform-parameter");
    if (spec.kind == TransformKind::ChannelScale) {
        if (count != spec.dim) return fail("transform-scales");
    } else if (count != 0) {
        return fail("transform-unexpected-scales");
    }
    scales.assign(count, 0.0);
    for (uint16_t i = 0; i < count; ++i) {
        const double s = get_f64(p + kTransformMetaFixed + 8ull * i);
        if (!finite_d(s) || s <= 0.0 || s < 1e-12) return fail("transform-scale-value");
        scales[i] = s;
    }
    if (spec.kind == TransformKind::BlockHadamard) {
        if (spec.block_size < 2 || !pow2(spec.block_size) ||
            spec.dim % spec.block_size != 0) return fail("transform-block");
    } else if (spec.block_size != 0) {
        return fail("transform-block-unexpected");
    }
    if (spec.kind == TransformKind::Hadamard && !pow2(spec.dim)) return fail("transform-hadamard-dim");
    if (spec.kind == TransformKind::GivensBlocks && spec.dim < 2) return fail("transform-givens-dim");
    return true;
}

// -----------------------------------------------------------------------------
// Codec meta
// -----------------------------------------------------------------------------

struct CodecMeta {
    bool raw = false;
    KvChCodec codec = KvChCodec::Kvmp;
    uint32_t quant_block = 0;
    uint32_t tile_or_block = 0;
    uint8_t bits = 0;
    uint8_t min_bits = 0;
    uint8_t max_bits = 0;
    bool adaptive = false;
    bool entropy = false;
    bool inner_rotate = false;
    bool raw_tiles = false;
    bool builtin_outlier = false;
    bool outer_outlier = false;
    bool raw_fallback = false;
    double outlier_sigma = 0.0;
    double outlier_max_fraction = 0.0;
    double inner_error_bound = 0.0;
    // Inner KVMP v2 config (defaults = legacy v1 wire).
    uint16_t wire_version = 1;
    bool compact_metadata = false;
    bool allow_w10 = false;
    bool allow_w12 = false;
    bool allow_w16 = false;
    uint8_t allocator = 0;
    std::string scale_format;
};

std::string build_codec_meta(const HybridCandidate & c) {
    std::string s;
    auto add = [&](const char * k, const std::string & v) {
        if (!s.empty()) s.push_back(';');
        s += k;
        s.push_back('=');
        s += v;
    };
    if (c.raw) {
        add("codec", "raw");
        add("quant_block", fmt_u32(c.quant_block));
        s.push_back('\n');
        return s;
    }
    add("codec", kv_ch_codec_name(c.codec));
    add("quant_block", fmt_u32(c.quant_block));
    if (c.codec == KvChCodec::Kvmp) {
        add("tile_size", fmt_u32(c.tile_or_block));
        add("rotate", fmt_bool(c.inner_rotate));
        add("entropy", fmt_bool(c.entropy));
        add("raw_tiles", fmt_bool(false));
        add("max_rel_error", fmt_double(c.inner_error_bound));
        // v1 candidates keep their exact legacy key set. Only a non-default
        // v2/extended config appends the additive keys.
        if (c.wire_version != 1 || c.compact_metadata || c.allow_w10 || c.allow_w12 ||
            c.allow_w16 || c.allocator != 0) {
            add("wire_version", fmt_u32(c.wire_version));
            add("compact_metadata", fmt_bool(c.compact_metadata));
            add("allow_w10", fmt_bool(c.allow_w10));
            add("allow_w12", fmt_bool(c.allow_w12));
            add("allow_w16", fmt_bool(c.allow_w16));
            add("allocator", fmt_u32(c.allocator));
        }
    } else {
        add("block_size", fmt_u32(c.tile_or_block));
        add("rotate", fmt_bool(c.inner_rotate));
        add("bits", fmt_u32(c.bits));
        add("min_bits", fmt_u32(c.min_bits));
        add("max_bits", fmt_u32(c.max_bits));
        add("adaptive", fmt_bool(c.adaptive));
        add("entropy", fmt_bool(c.entropy));
        add("builtin_outlier", fmt_bool(c.builtin_outlier));
        add("target_rel_error", fmt_double(c.inner_error_bound));
        add("scale_format", "auto");
    }
    add("outer_outlier", fmt_bool(c.outer_outlier));
    if (c.outer_outlier) {
        add("outlier_sigma", fmt_double(c.outlier_sigma));
        add("outlier_max_fraction", fmt_double(c.outlier_max_fraction));
    }
    // Inner KVMP is encoded with raw_fallback disabled (the hybrid owns the
    // exact raw lane); inner KVRE keeps its per-row raw fallback.
    add("raw_fallback", fmt_bool(c.codec == KvChCodec::Kvre));
    s.push_back('\n');
    return s;
}

bool parse_codec_meta(const std::string & text, CodecMeta & m, std::string * why) {
    auto fail = [&](const char * r) { if (why) *why = r; return false; };
    if (text.empty() || text.back() != '\n') return fail("codec-meta-terminator");
    if (text.find('\n') != text.size() - 1) return fail("codec-meta-embedded-newline");
    if (text.find('\0') != std::string::npos) return fail("codec-meta-nul");
    const std::string body = text.substr(0, text.size() - 1);
    std::map<std::string, std::string> kv;
    for (const std::string & token : split_char(body, ';')) {
        if (token.empty()) return fail("codec-meta-empty-token");
        const size_t eq = token.find('=');
        if (eq == std::string::npos || eq == 0 || eq + 1 > token.size()) return fail("codec-meta-token");
        const std::string key = token.substr(0, eq);
        const std::string val = token.substr(eq + 1);
        if (kv.count(key) != 0) return fail("codec-meta-duplicate-key");
        kv[key] = val;
    }
    auto require = [&](const char * key) -> const std::string * {
        auto it = kv.find(key);
        return it == kv.end() ? nullptr : &it->second;
    };
    const std::string * codec_name = require("codec");
    if (codec_name == nullptr) return fail("codec-meta-missing-codec");
    m = CodecMeta{};
    if (*codec_name == "raw") {
        m.raw = true;
        if (kv.size() != 2) return fail("codec-meta-raw-keys");
        const std::string * qb = require("quant_block");
        if (qb == nullptr || !parse_u32(*qb, m.quant_block)) return fail("codec-meta-quant-block");
        if (m.quant_block != 0) return fail("codec-meta-raw-quant-block");
        return true;
    }
    if (!kv_ch_codec_from_name(*codec_name, m.codec)) return fail("codec-meta-codec");

    const std::string * qb = require("quant_block");
    if (qb == nullptr || !parse_u32(*qb, m.quant_block)) return fail("codec-meta-quant-block");
    const std::string * oo = require("outer_outlier");
    if (oo == nullptr || !parse_bool(*oo, m.outer_outlier)) return fail("codec-meta-outer-outlier");
    const std::string * rf = require("raw_fallback");
    if (rf == nullptr || !parse_bool(*rf, m.raw_fallback)) return fail("codec-meta-raw-fallback");

    if (m.codec == KvChCodec::Kvmp) {
        const std::string * tile = require("tile_size");
        const std::string * rot = require("rotate");
        const std::string * ent = require("entropy");
        const std::string * rt = require("raw_tiles");
        const std::string * mre = require("max_rel_error");
        if (tile == nullptr || !parse_u32(*tile, m.tile_or_block)) return fail("codec-meta-tile");
        if (rot == nullptr || !parse_bool(*rot, m.inner_rotate)) return fail("codec-meta-rotate");
        if (ent == nullptr || !parse_bool(*ent, m.entropy)) return fail("codec-meta-entropy");
        if (rt == nullptr || !parse_bool(*rt, m.raw_tiles)) return fail("codec-meta-raw-tiles");
        if (mre == nullptr || !parse_double(*mre, m.inner_error_bound)) return fail("codec-meta-max-rel-error");
        if (!pow2(m.tile_or_block) || m.tile_or_block < kvmp::kKvMpMinTileSize ||
            m.tile_or_block > kvmp::kKvMpMaxTileSize) return fail("codec-meta-tile-range");
        if (kv.count("wire_version") != 0) {
            const std::string * wv = require("wire_version");
            const std::string * cm = require("compact_metadata");
            const std::string * w10 = require("allow_w10");
            const std::string * w12 = require("allow_w12");
            const std::string * w16 = require("allow_w16");
            const std::string * al = require("allocator");
            uint32_t wv_u = 0, al_u = 0;
            if (wv == nullptr || !parse_u32(*wv, wv_u) || wv_u > 0xFFFFu) {
                return fail("codec-meta-wire-version");
            }
            if (cm == nullptr || !parse_bool(*cm, m.compact_metadata)) {
                return fail("codec-meta-compact-metadata");
            }
            if (w10 == nullptr || !parse_bool(*w10, m.allow_w10)) return fail("codec-meta-allow-w10");
            if (w12 == nullptr || !parse_bool(*w12, m.allow_w12)) return fail("codec-meta-allow-w12");
            if (w16 == nullptr || !parse_bool(*w16, m.allow_w16)) return fail("codec-meta-allow-w16");
            if (al == nullptr || !parse_u32(*al, al_u) || al_u > 0xFFu) {
                return fail("codec-meta-allocator");
            }
            m.wire_version = static_cast<uint16_t>(wv_u);
            m.allocator = static_cast<uint8_t>(al_u);
            if (m.wire_version != kvmp::kKvMpWireVersion &&
                m.wire_version != kvmp::kKvMpWireVersionExtended) {
                return fail("codec-meta-wire-version-value");
            }
            if (m.wire_version > 1 &&
                (m.compact_metadata || m.allow_w10 || m.allow_w12 || m.allow_w16) &&
                m.wire_version != kvmp::kKvMpWireVersionExtended) {
                return fail("codec-meta-wire-version-value");
            }
            if (m.wire_version == kvmp::kKvMpWireVersion &&
                (m.compact_metadata || m.allow_w10 || m.allow_w12 || m.allow_w16)) {
                return fail("codec-meta-v2-feature-on-v1");
            }
            if (m.allocator > 1) return fail("codec-meta-allocator-value");
        }
    } else {
        const std::string * bs = require("block_size");
        const std::string * rot = require("rotate");
        const std::string * bits = require("bits");
        const std::string * mn = require("min_bits");
        const std::string * mx = require("max_bits");
        const std::string * ad = require("adaptive");
        const std::string * ent = require("entropy");
        const std::string * bo = require("builtin_outlier");
        const std::string * tre = require("target_rel_error");
        const std::string * sf = require("scale_format");
        if (bs == nullptr || !parse_u32(*bs, m.tile_or_block)) return fail("codec-meta-block-size");
        if (rot == nullptr || !parse_bool(*rot, m.inner_rotate)) return fail("codec-meta-rotate");
        if (bits == nullptr || !parse_u8(*bits, m.bits)) return fail("codec-meta-bits");
        if (mn == nullptr || !parse_u8(*mn, m.min_bits)) return fail("codec-meta-min-bits");
        if (mx == nullptr || !parse_u8(*mx, m.max_bits)) return fail("codec-meta-max-bits");
        if (ad == nullptr || !parse_bool(*ad, m.adaptive)) return fail("codec-meta-adaptive");
        if (ent == nullptr || !parse_bool(*ent, m.entropy)) return fail("codec-meta-entropy");
        if (bo == nullptr || !parse_bool(*bo, m.builtin_outlier)) return fail("codec-meta-builtin-outlier");
        if (tre == nullptr || !parse_double(*tre, m.inner_error_bound)) return fail("codec-meta-target-rel-error");
        if (sf == nullptr) return fail("codec-meta-scale-format");
        m.scale_format = *sf;
        if (m.scale_format != "auto") return fail("codec-meta-scale-format-value");
        if (m.tile_or_block < 1 || m.tile_or_block > kvrotent::kKvRotMaxBlockSize) return fail("codec-meta-block-range");
        if (m.min_bits < kvrotent::kKvRotMinBits || m.max_bits > kvrotent::kKvRotMaxBits ||
            m.min_bits > m.max_bits) return fail("codec-meta-bit-range");
        if (m.adaptive) {
            if (m.bits != 0) return fail("codec-meta-adaptive-bits");
        } else if (m.bits < kvrotent::kKvRotMinBits || m.bits > kvrotent::kKvRotMaxBits) {
            return fail("codec-meta-fixed-bits");
        }
    }
    if (m.inner_error_bound < 0.0 || m.inner_error_bound > 1.0) return fail("codec-meta-error-bound");

    if (m.outer_outlier) {
        const std::string * sig = require("outlier_sigma");
        const std::string * frac = require("outlier_max_fraction");
        if (sig == nullptr || !parse_double(*sig, m.outlier_sigma) || m.outlier_sigma <= 0.0) {
            return fail("codec-meta-outlier-sigma");
        }
        if (frac == nullptr || !parse_double(*frac, m.outlier_max_fraction) ||
            m.outlier_max_fraction <= 0.0 || m.outlier_max_fraction > 1.0) {
            return fail("codec-meta-outlier-fraction");
        }
    }
    // Exactly the emitted key set: no missing and no unknown keys.
    size_t expected = 0;
    if (m.codec == KvChCodec::Kvmp) {
        expected = 9 + (kv.count("wire_version") != 0 ? 6 : 0) +
                   (m.outer_outlier ? 2 : 0);
    } else {
        expected = 14 + (m.outer_outlier ? 2 : 0);
    }
    if (kv.size() != expected) return fail("codec-meta-key-set");
    return true;
}

// -----------------------------------------------------------------------------
// Wire assembly
// -----------------------------------------------------------------------------

std::vector<uint8_t> assemble_wire(uint8_t flags, uint32_t rows, uint32_t width,
                                   uint32_t quant_block, uint32_t transform_dim,
                                   const std::vector<uint8_t> & tmeta,
                                   const std::string & cmeta,
                                   const std::vector<uint8_t> & ometa,
                                   const std::vector<uint8_t> & payload) {
    std::vector<uint8_t> wire;
    wire.reserve(kHeader + tmeta.size() + cmeta.size() + ometa.size() + payload.size() + kTrailer);
    wire.insert(wire.end(), {'K', 'V', 'C', 'H'});
    put_u16(wire, kKvChWireVersion);
    wire.push_back(flags);
    wire.push_back(0);
    put_u32(wire, rows);
    put_u32(wire, width);
    put_u32(wire, quant_block);
    put_u32(wire, transform_dim);
    put_u64(wire, static_cast<uint64_t>(rows) * width);
    put_u64(wire, tmeta.size());
    put_u64(wire, cmeta.size());
    put_u64(wire, ometa.size());
    put_u64(wire, payload.size());
    wire.insert(wire.end(), tmeta.begin(), tmeta.end());
    wire.insert(wire.end(), cmeta.begin(), cmeta.end());
    wire.insert(wire.end(), ometa.begin(), ometa.end());
    wire.insert(wire.end(), payload.begin(), payload.end());
    return wire;
}

void seal_wire(std::vector<uint8_t> & wire) {
    const uint64_t fnv = kvrot::fnv1a64(wire.data(), wire.size());
    uint8_t digest[32];
    kvrot::sha256(wire.data(), wire.size(), digest);
    put_u64(wire, fnv);
    wire.insert(wire.end(), digest, digest + 32);
}

// -----------------------------------------------------------------------------
// Inner codec dispatch
// -----------------------------------------------------------------------------

KvChStatus map_mp_status(kvmp::KvMpStatus s) {
    switch (s) {
        case kvmp::KvMpStatus::Ok: return KvChStatus::Ok;
        case kvmp::KvMpStatus::ErrorBudgetUnsatisfiable:
        case kvmp::KvMpStatus::EncodeLimit: return KvChStatus::NoCandidate;
        default: return KvChStatus::InnerCodecFailure;
    }
}
KvChStatus map_rot_status(kvrotent::KvRotStatus s) {
    switch (s) {
        case kvrotent::KvRotStatus::Ok: return KvChStatus::Ok;
        case kvrotent::KvRotStatus::ErrorBudgetUnsatisfiable:
        case kvrotent::KvRotStatus::EncodeLimit: return KvChStatus::NoCandidate;
        default: return KvChStatus::InnerCodecFailure;
    }
}

KvChStatus inner_encode(const std::vector<float> & residual, uint32_t rows, uint32_t width,
                        const HybridCandidate & c, std::vector<uint8_t> & payload,
                        std::string * reason) {
    payload.clear();
    if (residual.empty()) {
        if (reason) *reason = "empty-residual";
        return KvChStatus::InvalidArgument;
    }
    if (c.codec == KvChCodec::Kvmp) {
        kvmp::KvMpConfig mc;
        mc.tile_size = c.tile_or_block;
        mc.row_width = width;
        mc.rotate = c.inner_rotate;
        mc.allow_entropy = true;
        mc.allow_raw_tiles = false;
        mc.allow_raw_fallback = false;
        mc.allow_bits[kvmp::kKvMpWidthLevels - 1] = false;
        mc.max_rel_error = c.inner_error_bound;
        mc.max_elements = residual.size();
        mc.max_wire_bytes = kKvChHardMaxWireBytes;
        mc.wire_version = c.wire_version;
        mc.compact_metadata = c.compact_metadata;
        mc.allow_w10 = c.allow_w10;
        mc.allow_w12 = c.allow_w12;
        mc.allow_w16 = c.allow_w16;
        mc.allocator = c.allocator;
        std::string why;
        if (!kvmp::kv_mp_config_valid(mc, &why)) {
            if (reason) *reason = why;
            return KvChStatus::InvalidConfig;
        }
        kvmp::KvMpStats st;
        const kvmp::KvMpStatus s =
            kvmp::kv_mp_encode(residual.data(), residual.size(), mc, payload, &st);
        if (s != kvmp::KvMpStatus::Ok) {
            if (reason) *reason = kvmp::kv_mp_status_reason(s);
            return map_mp_status(s);
        }
        return KvChStatus::Ok;
    }
    kvrotent::KvRotConfig rc;
    rc.block_size = c.tile_or_block;
    rc.quant_mode = kvrotent::KvRotQuantMode::Symmetric;
    rc.bit_mode = c.adaptive ? kvrotent::KvRotBitMode::Adaptive
                             : kvrotent::KvRotBitMode::Fixed;
    rc.bits = c.bits == 0 ? 4 : c.bits;
    rc.min_bits = c.min_bits;
    rc.max_bits = c.max_bits;
    rc.target_rel_error = c.inner_error_bound;
    rc.rotate = c.inner_rotate;
    rc.scale_format = kvrotent::KvRotScaleFormat::Auto;
    rc.allow_entropy = c.entropy;
    rc.allow_outlier_split = c.builtin_outlier;
    rc.allow_raw_fallback = true;
    rc.lossless_raw = false;
    rc.max_rows = rows;
    rc.max_width = width;
    rc.max_elements = residual.size();
    rc.max_wire_bytes = kKvChHardMaxWireBytes;
    std::string why;
    if (!kvrotent::kv_rot_config_valid(rc, &why)) {
        if (reason) *reason = why;
        return KvChStatus::InvalidConfig;
    }
    kvrotent::KvRotStats st;
    const kvrotent::KvRotStatus s =
        kvrotent::kv_rot_encode(residual.data(), rows, width, rc, payload, &st);
    if (s != kvrotent::KvRotStatus::Ok) {
        if (reason) *reason = kvrotent::kv_rot_status_reason(s);
        return map_rot_status(s);
    }
    return KvChStatus::Ok;
}

struct InnerWireInfo {
    uint16_t wire_version = 1;
    bool packed_widths = false;
    bool scale_elision = false;
    uint32_t w10_tiles = 0;
    uint32_t w12_tiles = 0;
    uint32_t w16_tiles = 0;
};

KvChStatus inner_decode(const uint8_t * p, size_t len, uint32_t rows, uint32_t width,
                        KvChCodec codec, std::vector<float> & out, bool & rotated,
                        bool & adaptive, std::string * reason,
                        const DecodeLimits & limits, InnerWireInfo * info) {
    out.clear();
    rotated = false;
    adaptive = false;
    if (info != nullptr) *info = InnerWireInfo{};
    const uint64_t elements = static_cast<uint64_t>(rows) * width;
    if (codec == KvChCodec::Kvmp) {
        kvmp::KvMpStats st;
        const kvmp::KvMpStatus s = kvmp::kv_mp_decode(p, len, out, &st);
        if (s != kvmp::KvMpStatus::Ok) {
            if (reason) *reason = kvmp::kv_mp_status_reason(s);
            return map_mp_status(s);
        }
        if (out.size() != elements || st.elements != elements) {
            if (reason) *reason = "inner-shape-mismatch";
            out.clear();
            return KvChStatus::ShapeMismatch;
        }
        if (st.row_width != 0 && st.row_width != width) {
            if (reason) *reason = "inner-row-width-mismatch";
            out.clear();
            return KvChStatus::ShapeMismatch;
        }
        rotated = st.rotated;
        if (info != nullptr) {
            info->wire_version = st.wire_version;
            info->packed_widths = st.packed_widths;
            info->scale_elision = st.scale_elision;
            info->w10_tiles = st.w10_tiles;
            info->w12_tiles = st.w12_tiles;
            info->w16_tiles = st.w16_tiles;
        }
        return KvChStatus::Ok;
    }
    kvrotent::KvRotLimits rl;
    rl.max_rows = limits.max_rows;
    rl.max_width = limits.max_width;
    rl.max_elements = limits.max_elements;
    rl.max_wire_bytes = std::min<uint64_t>(limits.max_wire_bytes, len);
    uint32_t r = 0;
    uint32_t w = 0;
    kvrotent::KvRotStats st;
    const kvrotent::KvRotStatus s =
        kvrotent::kv_rot_decode(p, len, out, &r, &w, &st, rl);
    if (s != kvrotent::KvRotStatus::Ok) {
        if (reason) *reason = kvrotent::kv_rot_status_reason(s);
        return map_rot_status(s);
    }
    if (r != rows || w != width || out.size() != elements) {
        if (reason) *reason = "inner-shape-mismatch";
        out.clear();
        return KvChStatus::ShapeMismatch;
    }
    rotated = st.rotated;
    adaptive = st.adaptive;
    return KvChStatus::Ok;
}

// -----------------------------------------------------------------------------
// Candidate wire construction from an already-transformed buffer
// -----------------------------------------------------------------------------

KvChStatus encode_from_transformed(const std::vector<float> & y, uint32_t rows,
                                   uint32_t width, HybridCandidate & c,
                                   std::vector<uint8_t> & wire,
                                   std::string * reason) {
    wire.clear();
    const size_t n = y.size();
    if (n != static_cast<size_t>(rows) * width) {
        if (reason) *reason = "transformed-shape";
        return KvChStatus::ShapeMismatch;
    }
    OutlierSet outliers;
    std::vector<float> residual;
    if (c.outer_outlier) {
        outliers = select_outliers(y, rows, width, c.outlier_sigma,
                                   c.outlier_max_fraction, c.outlier_max_total);
        residual = y;
        for (uint32_t idx : outliers.indices) residual[idx] = 0.0f;
    } else {
        residual = y;
    }
    std::vector<uint8_t> payload;
    const KvChStatus s = inner_encode(residual, rows, width, c, payload, reason);
    if (s != KvChStatus::Ok) return s;
    const std::vector<uint8_t> tmeta = build_transform_meta(c.transform, c.scales,
                                                           c.calibrated);
    const std::string cmeta = build_codec_meta(c);
    const std::vector<uint8_t> ometa =
        c.outer_outlier ? build_outlier_meta(outliers) : std::vector<uint8_t>{};
    uint8_t flags = 0;
    if (c.outer_outlier) flags |= kFlagOuterOutlier;
    if (c.codec == KvChCodec::Kvre) flags |= kFlagInnerKvre;
    if (c.calibrated) flags |= kFlagCalibrated;
    if (c.builtin_outlier) flags |= kFlagBuiltinOutlier;
    wire = assemble_wire(flags, rows, width, c.quant_block, c.transform.dim, tmeta,
                         cmeta, ometa, payload);
    seal_wire(wire);
    c.wire_bytes = wire.size();
    c.payload_bytes = payload.size();
    c.outlier_count = outliers.indices.size();
    return KvChStatus::Ok;
}

// Raw lane: exact f32 original values, no transform, no outlier split.
KvChStatus build_raw_wire(const float * data, uint32_t rows, uint32_t width,
                          std::vector<uint8_t> & wire, std::string * reason) {
    wire.clear();
    const size_t n = static_cast<size_t>(rows) * width;
    HybridCandidate c;
    c.raw = true;
    c.quant_block = 0;
    const std::string cmeta = build_codec_meta(c);
    std::vector<uint8_t> payload;
    payload.reserve(n * 4);
    for (size_t i = 0; i < n; ++i) put_f32(payload, data[i]);
    wire = assemble_wire(kFlagRaw, rows, width, 0, 0, {}, cmeta, {}, payload);
    seal_wire(wire);
    if (reason) *reason = "OK";
    return KvChStatus::Ok;
}

// -----------------------------------------------------------------------------
// Decode
// -----------------------------------------------------------------------------

} // namespace

namespace {

void fill_stats(HybridStats & st, uint32_t rows, uint32_t width, uint32_t quant_block,
                uint32_t transform_dim, uint64_t elements, uint64_t wire_bytes,
                uint64_t tmeta, uint64_t cmeta, uint64_t ometa, uint64_t payload,
                uint32_t outliers, const TransformSpec & spec, const CodecMeta & cm,
                bool inner_rotate, bool calibrated) {
    st = HybridStats{};
    st.status = KvChStatus::Ok;
    st.rows = rows;
    st.width = width;
    st.quant_block = quant_block;
    st.transform_dim = transform_dim;
    st.elements = elements;
    st.raw_bytes = elements * 4ull;
    st.wire_bytes = wire_bytes;
    st.transform_meta_bytes = tmeta;
    st.codec_meta_bytes = cmeta;
    st.outlier_meta_bytes = ometa;
    st.payload_bytes = payload;
    st.outliers = outliers;
    st.bits = cm.bits;
    st.transform_kind = spec.kind;
    st.codec = cm.codec;
    st.calibrated = calibrated;
    st.raw_fallback = false;
    st.outer_outlier = cm.outer_outlier;
    st.builtin_outlier = cm.builtin_outlier;
    st.inner_kvre = cm.codec == KvChCodec::Kvre;
    st.inner_rotate = inner_rotate;
    st.inner_wire_version = cm.wire_version;
    st.kvmp_compact_metadata = cm.compact_metadata;
    st.kvmp_allow_w10 = cm.allow_w10;
    st.kvmp_allow_w12 = cm.allow_w12;
    st.kvmp_allow_w16 = cm.allow_w16;
    st.kvmp_allocator = cm.allocator;
    st.memory_ratio = st.raw_bytes == 0 ? 1.0
                                       : static_cast<double>(st.wire_bytes) /
                                             static_cast<double>(st.raw_bytes);
}

} // namespace

KvChStatus kv_ch_decode(const uint8_t * wire, size_t wire_len, std::vector<float> & out,
                        uint32_t * out_rows, uint32_t * out_width, HybridStats * stats,
                        const DecodeLimits & limits) {
    out.clear();
    if (out_rows != nullptr) *out_rows = 0;
    if (out_width != nullptr) *out_width = 0;
    if (stats != nullptr) *stats = HybridStats{};
    auto fail = [&](KvChStatus s, const char * why) -> KvChStatus {
        out.clear();
        if (out_rows != nullptr) *out_rows = 0;
        if (out_width != nullptr) *out_width = 0;
        if (stats != nullptr) {
            *stats = HybridStats{};
            stats->status = s;
            (void)why;
        }
        return s;
    };
    std::string lreason;
    if (!decode_limits_valid(limits, &lreason)) {
        return fail(KvChStatus::InvalidArgument, "invalid-limits");
    }
    if (wire == nullptr) return fail(KvChStatus::InvalidArgument, "null-wire");
    if (wire_len < kHeader + kTrailer) return fail(KvChStatus::TruncatedWire, "short-wire");
    if (wire_len > limits.max_wire_bytes) return fail(KvChStatus::OverflowLimit, "wire-limit");
    if (std::memcmp(wire, "KVCH", 4) != 0) {
        return fail(KvChStatus::MalformedSerialization, "bad-magic");
    }
    if (get_u16(wire + 4) != kKvChWireVersion) {
        return fail(KvChStatus::UnsupportedVersion, "wire-version");
    }
    const uint8_t flags = wire[6];
    if (wire[7] != 0 || (flags & static_cast<uint8_t>(~kFlagKnownMask)) != 0) {
        return fail(KvChStatus::MalformedSerialization, "flags-reserved");
    }
    const bool raw = (flags & kFlagRaw) != 0;
    const uint32_t rows = get_u32(wire + 8);
    const uint32_t width = get_u32(wire + 12);
    const uint32_t quant_block = get_u32(wire + 16);
    const uint32_t transform_dim = get_u32(wire + 20);
    const uint64_t elements = get_u64(wire + 24);
    const uint64_t tm = get_u64(wire + 32);
    const uint64_t cm_bytes = get_u64(wire + 40);
    const uint64_t om = get_u64(wire + 48);
    const uint64_t payload = get_u64(wire + 56);
    if (rows == 0 || width == 0) {
        return fail(KvChStatus::MalformedSerialization, "empty-geometry");
    }
    if (rows > limits.max_rows || width > limits.max_width) {
        return fail(KvChStatus::OverflowLimit, "geometry-limit");
    }
    if (elements != static_cast<uint64_t>(rows) * width) {
        return fail(KvChStatus::MalformedSerialization, "element-count");
    }
    if (elements > limits.max_elements) {
        return fail(KvChStatus::OverflowLimit, "element-limit");
    }
    if (raw) {
        if (tm != 0 || om != 0 || transform_dim != 0 || quant_block != 0) {
            return fail(KvChStatus::MalformedSerialization, "raw-metadata");
        }
    } else if (transform_dim == 0) {
        return fail(KvChStatus::MalformedSerialization, "missing-transform-dim");
    }
    const uint64_t available =
        static_cast<uint64_t>(wire_len) - static_cast<uint64_t>(kHeader) -
        static_cast<uint64_t>(kTrailer);
    uint64_t remaining = available;
    auto consume = [&](uint64_t v) {
        if (v > remaining) return false;
        remaining -= v;
        return true;
    };
    if (!consume(tm) || !consume(cm_bytes) || !consume(om) || !consume(payload)) {
        return fail(KvChStatus::TruncatedWire, "section-overrun");
    }
    if (remaining != 0) return fail(KvChStatus::TrailingBytes, "trailing-bytes");
    const uint64_t fnv_expect = get_u64(wire + wire_len - kTrailer);
    if (kvrot::fnv1a64(wire, wire_len - kTrailer) != fnv_expect) {
        return fail(KvChStatus::ChecksumMismatch, "fnv-mismatch");
    }
    uint8_t digest[32];
    kvrot::sha256(wire, wire_len - kTrailer, digest);
    if (std::memcmp(digest, wire + wire_len - 32, 32) != 0) {
        return fail(KvChStatus::DigestMismatch, "sha-mismatch");
    }
    const uint8_t * tmeta = wire + kHeader;
    const uint8_t * cmeta = tmeta + tm;
    const uint8_t * ometa = cmeta + cm_bytes;
    const uint8_t * payload_p = ometa + om;

    std::string why;
    CodecMeta codec_meta;
    if (!parse_codec_meta(std::string(reinterpret_cast<const char *>(cmeta),
                                     static_cast<size_t>(cm_bytes)),
                          codec_meta, &why)) {
        return fail(KvChStatus::MalformedSerialization, why.c_str());
    }
    if (codec_meta.quant_block != quant_block) {
        return fail(KvChStatus::MalformedSerialization, "quant-block-mismatch");
    }
    if (raw) {
        if (!codec_meta.raw) {
            return fail(KvChStatus::MalformedSerialization, "raw-flag-codec");
        }
        if (flags != kFlagRaw) {
            return fail(KvChStatus::MalformedSerialization, "raw-extra-flags");
        }
        if (payload != elements * 4ull) {
            return fail(KvChStatus::MalformedSerialization, "raw-payload-size");
        }
        std::vector<float> values(static_cast<size_t>(elements));
        for (size_t i = 0; i < values.size(); ++i) {
            values[i] = get_f32(payload_p + 4 * i);
            if (!finite_f(values[i])) {
                return fail(KvChStatus::NonFiniteInput, "raw-non-finite");
            }
        }
        out = std::move(values);
        if (out_rows != nullptr) *out_rows = rows;
        if (out_width != nullptr) *out_width = width;
        if (stats != nullptr) {
            TransformSpec id;
            id.kind = TransformKind::Identity;
            fill_stats(*stats, rows, width, 0, 0, elements, wire_len, 0, cm_bytes, 0,
                       payload, 0, id, codec_meta, false, false);
            stats->raw_fallback = true;
            stats->codec = KvChCodec::Kvmp;
            stats->inner_kvre = false;
        }
        return KvChStatus::Ok;
    }
    if (codec_meta.raw) {
        return fail(KvChStatus::MalformedSerialization, "codec-raw-flag");
    }
    if (((flags & kFlagInnerKvre) != 0) != (codec_meta.codec == KvChCodec::Kvre)) {
        return fail(KvChStatus::MalformedSerialization, "codec-flag-mismatch");
    }
    if (((flags & kFlagBuiltinOutlier) != 0) != codec_meta.builtin_outlier) {
        return fail(KvChStatus::MalformedSerialization, "builtin-outlier-flag");
    }
    if (codec_meta.codec == KvChCodec::Kvmp && codec_meta.builtin_outlier) {
        return fail(KvChStatus::MalformedSerialization, "kvmp-builtin-outlier");
    }
    if (codec_meta.outer_outlier != ((flags & kFlagOuterOutlier) != 0)) {
        return fail(KvChStatus::MalformedSerialization, "outer-outlier-flag");
    }
    if (codec_meta.outer_outlier != (om != 0)) {
        return fail(KvChStatus::MalformedSerialization, "outer-outlier-meta");
    }
    if (quant_block != 0 && width % quant_block != 0) {
        return fail(KvChStatus::MalformedSerialization, "quant-block-width");
    }

    TransformSpec spec;
    std::vector<double> scales;
    if (tm == 0) {
        return fail(KvChStatus::MalformedSerialization, "missing-transform-meta");
    }
    bool calibrated = false;
    if (!parse_transform_meta(tmeta, static_cast<size_t>(tm), spec, scales, calibrated,
                              &why)) {
        return fail(KvChStatus::MalformedSerialization, why.c_str());
    }
    if (spec.dim != transform_dim) {
        return fail(KvChStatus::MalformedSerialization, "transform-dim-mismatch");
    }
    if (width % transform_dim != 0) {
        return fail(KvChStatus::MalformedSerialization, "transform-dim-width");
    }
    if (((flags & kFlagCalibrated) != 0) != calibrated) {
        return fail(KvChStatus::MalformedSerialization, "calibrated-flag");
    }
    if (spec.kind != TransformKind::Identity && codec_meta.inner_rotate) {
        return fail(KvChStatus::MalformedSerialization, "double-rotation");
    }
    Transform transform;
    if (kvrot::restore_transform(spec, scales, transform, &why) !=
        kvrot::KvRotStatus::Ok) {
        return fail(KvChStatus::TransformRestoreFailure, why.c_str());
    }
    double deviation = 0.0;
    if (!kvrot::verify_invertibility(transform, 1e-9, &deviation)) {
        return fail(KvChStatus::TransformRestoreFailure, "transform-not-invertible");
    }

    OutlierSet outliers;
    if (codec_meta.outer_outlier) {
        if (!parse_outlier_meta(ometa, static_cast<size_t>(om), elements,
                                limits.max_outliers, outliers, &why)) {
            return fail(KvChStatus::MalformedSerialization, why.c_str());
        }
    } else if (om != 0) {
        return fail(KvChStatus::MalformedSerialization, "unexpected-outlier-meta");
    }

    std::vector<float> yhat;
    bool rotated = false;
    bool adaptive = false;
    InnerWireInfo inner_info;
    const KvChStatus inner =
        inner_decode(payload_p, static_cast<size_t>(payload), rows, width,
                     codec_meta.codec, yhat, rotated, adaptive, &why, limits,
                     &inner_info);
    if (inner != KvChStatus::Ok) return fail(inner, why.c_str());
    if (rotated != codec_meta.inner_rotate) {
        return fail(KvChStatus::MalformedSerialization, "inner-rotate-mismatch");
    }
    if (codec_meta.codec == KvChCodec::Kvre && adaptive != codec_meta.adaptive) {
        return fail(KvChStatus::MalformedSerialization, "inner-adaptive-mismatch");
    }
    if (codec_meta.codec == KvChCodec::Kvmp) {
        if (inner_info.wire_version != codec_meta.wire_version) {
            return fail(KvChStatus::MalformedSerialization, "kvmp-wire-version-mismatch");
        }
        if ((inner_info.packed_widths || inner_info.scale_elision) &&
            !codec_meta.compact_metadata) {
            return fail(KvChStatus::MalformedSerialization, "kvmp-compact-meta-mismatch");
        }
        if (codec_meta.wire_version >= kvmp::kKvMpWireVersionExtended &&
            inner_info.scale_elision != codec_meta.compact_metadata) {
            return fail(KvChStatus::MalformedSerialization, "kvmp-compact-meta-mismatch");
        }
        if (inner_info.w10_tiles > 0 && !codec_meta.allow_w10) {
            return fail(KvChStatus::MalformedSerialization, "kvmp-w10-not-allowed");
        }
        if (inner_info.w12_tiles > 0 && !codec_meta.allow_w12) {
            return fail(KvChStatus::MalformedSerialization, "kvmp-w12-not-allowed");
        }
        if (inner_info.w16_tiles > 0 && !codec_meta.allow_w16) {
            return fail(KvChStatus::MalformedSerialization, "kvmp-w16-not-allowed");
        }
    }
    for (size_t i = 0; i < outliers.indices.size(); ++i) {
        const uint32_t idx = outliers.indices[i];
        yhat[idx] += outliers.values[i];
        if (!finite_f(yhat[idx])) {
            return fail(KvChStatus::NonFiniteInput, "outlier-sum-non-finite");
        }
    }
    std::vector<float> recon;
    if (spec.kind == TransformKind::Identity) {
        recon = std::move(yhat);
    } else {
        const kvrot::KvRotStatus rs =
            kvrot::apply_inverse(transform, yhat.data(), yhat.size(), recon, &why);
        if (rs != kvrot::KvRotStatus::Ok) {
            return fail(rs == kvrot::KvRotStatus::NonFiniteInput
                            ? KvChStatus::NonFiniteInput
                            : KvChStatus::TransformRestoreFailure,
                        why.c_str());
        }
    }
    for (float v : recon) {
        if (!finite_f(v)) {
            return fail(KvChStatus::NonFiniteInput, "reconstruction-non-finite");
        }
    }
    out = std::move(recon);
    if (out_rows != nullptr) *out_rows = rows;
    if (out_width != nullptr) *out_width = width;
    if (stats != nullptr) {
        fill_stats(*stats, rows, width, quant_block, transform_dim, elements, wire_len,
                   tm, cm_bytes, om, payload,
                   static_cast<uint32_t>(outliers.indices.size()), spec, codec_meta,
                   rotated, calibrated);
    }
    return KvChStatus::Ok;
}

// -----------------------------------------------------------------------------
// Training
// -----------------------------------------------------------------------------

namespace {

std::string candidate_key(const HybridCandidate & c) {
    std::string k = c.raw ? std::string("raw") : std::string(kv_ch_codec_name(c.codec));
    k += ":";
    k += kvrot::transform_kind_name(c.transform.kind);
    k += ":d" + fmt_u32(c.transform.dim);
    k += ":b" + fmt_u32(c.transform.block_size);
    k += ":s" + fmt_u64(c.transform.seed);
    k += ":a" + fmt_double(c.transform.alpha);
    k += ":q" + fmt_u32(c.tile_or_block);
    k += ":bits" + fmt_u32(c.bits);
    k += ":ad" + fmt_bool(c.adaptive);
    k += ":en" + fmt_bool(c.entropy);
    k += ":ir" + fmt_bool(c.inner_rotate);
    k += ":bo" + fmt_bool(c.builtin_outlier);
    k += ":oo" + fmt_bool(c.outer_outlier);
    k += ":sg" + fmt_double(c.outlier_sigma);
    // v1 candidates keep their exact legacy key. Only append when an
    // additive v2 knob is non-default so default selection is unchanged.
    if (c.wire_version != 1 || c.compact_metadata || c.allow_w10 || c.allow_w12 ||
        c.allow_w16 || c.allocator != 0) {
        k += ":wv" + fmt_u32(c.wire_version);
        k += ":cm" + fmt_bool(c.compact_metadata);
        k += ":w10" + fmt_bool(c.allow_w10);
        k += ":w12" + fmt_bool(c.allow_w12);
        k += ":w16" + fmt_bool(c.allow_w16);
        k += ":al" + fmt_u32(c.allocator);
    }
    return k;
}

bool candidate_less(const HybridCandidate & a, const HybridCandidate & b) {
    if (a.wire_bytes != b.wire_bytes) return a.wire_bytes < b.wire_bytes;
    if (a.rel_frobenius != b.rel_frobenius) return a.rel_frobenius < b.rel_frobenius;
    return candidate_key(a) < candidate_key(b);
}

bool candidate_feasible(const HybridCandidate & c) {
    return c.valid && c.meets_budget && c.meets_cap;
}

template <typename Pred>
HybridCandidate pick_candidate(const std::vector<HybridCandidate> & records, Pred pred) {
    HybridCandidate best;
    bool have_feasible = false;
    for (const HybridCandidate & c : records) {
        if (!c.valid || !pred(c)) continue;
        if (candidate_feasible(c)) {
            if (!have_feasible || candidate_less(c, best)) {
                best = c;
                have_feasible = true;
            }
        } else if (!have_feasible) {
            if (!best.valid || c.rel_frobenius < best.rel_frobenius ||
                (c.rel_frobenius == best.rel_frobenius && candidate_less(c, best))) {
                best = c;
            }
        }
    }
    return best;
}

std::vector<HybridCandidate> build_codec_probes(const HybridConfig & cfg,
                                                uint64_t elements) {
    std::vector<HybridCandidate> probes;
    const uint64_t outlier_cap =
        std::min<uint64_t>(cfg.max_outliers, std::max<uint64_t>(1, elements / 8));
    std::vector<double> sigmas = {0.0};
    if (cfg.allow_outlier_split) {
        for (double s : cfg.outlier_sigmas) sigmas.push_back(s);
    }
    auto set_outlier = [&](HybridCandidate & c, double sigma) {
        c.outer_outlier = sigma > 0.0;
        c.outlier_sigma = sigma;
        c.outlier_max_fraction = c.outer_outlier ? cfg.outlier_max_fraction : 0.0;
        c.outlier_max_total = c.outer_outlier ? outlier_cap : 0;
    };
    for (uint32_t tile : cfg.kvmp_tile_sizes) {
        for (double bound : cfg.kvmp_error_bounds) {
            for (double sigma : sigmas) {
                HybridCandidate c;
                c.codec = KvChCodec::Kvmp;
                c.tile_or_block = tile;
                c.inner_error_bound = bound;
                c.entropy = true;
                set_outlier(c, sigma);
                probes.push_back(c);
                if (cfg.allow_kvmp_v2) {
                    HybridCandidate v2 = c;
                    v2.wire_version = kvmp::kKvMpWireVersionExtended;
                    v2.compact_metadata = cfg.kvmp_v2_compact_metadata;
                    v2.allow_w10 = cfg.kvmp_v2_allow_w10;
                    v2.allow_w12 = cfg.kvmp_v2_allow_w12;
                    v2.allow_w16 = cfg.kvmp_v2_allow_w16;
                    v2.allocator = cfg.kvmp_v2_allocator;
                    probes.push_back(v2);
                }
            }
        }
    }
    for (uint32_t block : cfg.kvre_block_sizes) {
        // Explicit uniform-codec control: fixed bits, no entropy, no outlier
        // split, no outer split (matched against the identity transform).
        HybridCandidate c;
        c.codec = KvChCodec::Kvre;
        c.tile_or_block = block;
        c.bits = cfg.kvre_bits.empty() ? 8 : cfg.kvre_bits.back();
        c.min_bits = cfg.kvre_min_bits;
        c.max_bits = cfg.kvre_max_bits;
        c.entropy = false;
        c.builtin_outlier = false;
        c.inner_error_bound = cfg.max_rel_error;
        probes.push_back(c);
    }
    for (uint32_t block : cfg.kvre_block_sizes) {
        for (uint8_t bits : cfg.kvre_bits) {
            for (int builtin = 0; builtin < (cfg.kvre_allow_outlier ? 2 : 1); ++builtin) {
                for (double sigma : sigmas) {
                    HybridCandidate c;
                    c.codec = KvChCodec::Kvre;
                    c.tile_or_block = block;
                    c.bits = bits;
                    c.min_bits = cfg.kvre_min_bits;
                    c.max_bits = cfg.kvre_max_bits;
                    c.entropy = cfg.kvre_allow_entropy;
                    c.builtin_outlier = builtin != 0;
                    c.inner_error_bound = cfg.max_rel_error;
                    set_outlier(c, sigma);
                    probes.push_back(c);
                }
            }
        }
        if (cfg.kvre_adaptive) {
            for (int builtin = 0; builtin < (cfg.kvre_allow_outlier ? 2 : 1); ++builtin) {
                for (double sigma : sigmas) {
                    HybridCandidate c;
                    c.codec = KvChCodec::Kvre;
                    c.tile_or_block = block;
                    c.adaptive = true;
                    c.min_bits = cfg.kvre_min_bits;
                    c.max_bits = cfg.kvre_max_bits;
                    c.entropy = cfg.kvre_allow_entropy;
                    c.builtin_outlier = builtin != 0;
                    c.inner_error_bound = cfg.max_rel_error;
                    set_outlier(c, sigma);
                    probes.push_back(c);
                }
            }
        }
    }
    return probes;
}

std::vector<HybridCandidate> build_pareto(std::vector<HybridCandidate> records) {
    std::vector<HybridCandidate> pareto;
    std::sort(records.begin(), records.end(), candidate_less);
    double best_error = kInf;
    for (const HybridCandidate & c : records) {
        if (!c.valid) continue;
        if (c.rel_frobenius < best_error) {
            pareto.push_back(c);
            best_error = c.rel_frobenius;
            if (pareto.size() >= kKvChMaxPareto) break;
        }
    }
    return pareto;
}

std::string candidate_line(const char * role, const HybridCandidate & c) {
    std::string s = std::string(role) + "=";
    if (!c.valid) return s + "NODATA:no-candidate";
    s += "codec=" + std::string(c.raw ? "raw" : kv_ch_codec_name(c.codec));
    s += ";transform=" + std::string(kvrot::transform_kind_name(c.transform.kind));
    s += ";calibrated=" + fmt_bool(c.calibrated);
    s += ";dim=" + fmt_u32(c.transform.dim);
    s += ";block=" + fmt_u32(c.transform.block_size);
    s += ";seed=" + fmt_u64(c.transform.seed);
    s += ";alpha=" + fmt_double(c.transform.alpha) + ";angle=" + fmt_double(c.transform.angle);
    s += ";scales=" + fmt_u32(static_cast<uint32_t>(c.scales.size()));
    s += ";quant_block=" + fmt_u32(c.quant_block);
    s += ";unit=" + fmt_u32(c.tile_or_block);
    s += ";bits=" + fmt_u32(c.bits);
    s += ";min_bits=" + fmt_u32(c.min_bits) + ";max_bits=" + fmt_u32(c.max_bits);
    s += ";adaptive=" + fmt_bool(c.adaptive) + ";entropy=" + fmt_bool(c.entropy);
    s += ";inner_rotate=" + fmt_bool(c.inner_rotate);
    s += ";builtin_outlier=" + fmt_bool(c.builtin_outlier);
    s += ";outer_outlier=" + fmt_bool(c.outer_outlier);
    s += ";sigma=" + fmt_double(c.outlier_sigma);
    s += ";inner_bound=" + fmt_double(c.inner_error_bound);
    s += ";wire_version=" + fmt_u32(c.wire_version);
    s += ";compact_metadata=" + fmt_bool(c.compact_metadata);
    s += ";allow_w10=" + fmt_bool(c.allow_w10);
    s += ";allow_w12=" + fmt_bool(c.allow_w12);
    s += ";allow_w16=" + fmt_bool(c.allow_w16);
    s += ";allocator=" + fmt_u32(c.allocator);
    s += ";wire=" + fmt_u64(c.wire_bytes) + ";payload=" + fmt_u64(c.payload_bytes);
    s += ";outliers=" + fmt_u64(c.outlier_count);
    s += ";rel=" + fmt_double(c.rel_frobenius) + ";mae=" + fmt_double(c.mae);
    s += ";max=" + fmt_double(c.max_abs_error);
    s += ";budget=" + fmt_bool(c.meets_budget) + ";cap=" + fmt_bool(c.meets_cap);
    return s;
}

std::string model_body(const HybridModel & m) {
    std::string b;
    b += "fmt=kv_calibrated_hybrid\n";
    b += "version=1\n";
    b += "status=" + fmt_i32(static_cast<int32_t>(m.status)) + " reason=" + m.reason +
         " token=" + m.token + "\n";
    b += "rows=" + fmt_u32(m.rows) + " width=" + fmt_u32(m.width) + " dim=" + fmt_u32(m.dim) +
         " elements=" + fmt_u64(m.elements) +
         " calibration_elements=" + fmt_u64(m.calibration_elements) + "\n";
    b += "raw=" + fmt_bool(m.raw) + " candidates=" + fmt_u32(m.candidates_evaluated) +
         " pareto=" + fmt_u32(static_cast<uint32_t>(m.pareto.size())) + "\n";
    b += candidate_line("best", m.best) + "\n";
    b += candidate_line("identity", m.identity_control) + "\n";
    b += candidate_line("uniform", m.uniform_control) + "\n";
    b += candidate_line("calibrated", m.calibrated_control) + "\n";
    for (const HybridCandidate & c : m.pareto) b += candidate_line("pareto_item", c) + "\n";
    return b;
}

void seal_model(HybridModel & m) {
    const std::string body = model_body(m);
    m.checksum = kvrot::fnv1a64(reinterpret_cast<const uint8_t *>(body.data()), body.size());
    const std::string with_checksum = body + "checksum=" + fmt_hex16(m.checksum) + "\n";
    m.digest = kv_ch_sha256_hex(with_checksum.data(), with_checksum.size());
}

} // namespace

KvChStatus kv_ch_train(const float * calibration, uint32_t rows, uint32_t width,
                       const HybridConfig & cfg, HybridModel & out) {
    out = HybridModel{};
    std::string cfg_reason;
    if (!hybrid_config_valid(cfg, &cfg_reason)) {
        out.status = KvChStatus::InvalidConfig;
        out.reason = cfg_reason.empty() ? "invalid-config" : cfg_reason;
        out.token = kv_ch_status_token(out.status, out.reason);
        seal_model(out);
        return out.status;
    }
    if (calibration == nullptr) {
        out.status = KvChStatus::InvalidArgument;
        out.reason = "null-calibration";
        out.token = kv_ch_status_token(out.status, out.reason);
        seal_model(out);
        return out.status;
    }
    if (rows == 0 || width == 0) {
        out.status = KvChStatus::NoCalibration;
        out.reason = "empty-calibration";
        out.token = kv_ch_status_token(out.status, out.reason);
        seal_model(out);
        return out.status;
    }
    const uint64_t elements = static_cast<uint64_t>(rows) * width;
    if (rows > kKvChMaxRows || width > kKvChMaxWidth || elements > cfg.max_elements ||
        elements > kKvChHardMaxElements) {
        out.status = KvChStatus::OverflowLimit;
        out.reason = "calibration-size-limit";
        out.token = kv_ch_status_token(out.status, out.reason);
        seal_model(out);
        return out.status;
    }
    if (!all_finite(calibration, static_cast<size_t>(elements))) {
        out.status = KvChStatus::NonFiniteInput;
        out.reason = "calibration-non-finite";
        out.token = kv_ch_status_token(out.status, out.reason);
        seal_model(out);
        return out.status;
    }
    const uint32_t dim = resolve_dim(width, cfg.transform_dim);
    if (dim == 0) {
        out.status = KvChStatus::InvalidConfig;
        out.reason = "transform-dim-does-not-divide-width";
        out.token = kv_ch_status_token(out.status, out.reason);
        seal_model(out);
        return out.status;
    }
    out.rows = rows;
    out.width = width;
    out.dim = dim;
    out.elements = elements;
    const uint32_t effective_quant_block =
        (cfg.quant_block != 0 && cfg.quant_block <= dim && dim % cfg.quant_block == 0)
            ? cfg.quant_block
            : 0;

    const CalibView view = build_calibration_view(calibration, rows, width, dim);
    out.calibration_elements = view.elements;
    if (view.blocks.empty()) {
        out.status = KvChStatus::NoCalibration;
        out.reason = "no-calibration-blocks";
        out.token = kv_ch_status_token(out.status, out.reason);
        seal_model(out);
        return out.status;
    }

    kvrot::CalibrationResult calib_result;
    bool calib_ok = false;
    const std::vector<TransformChoice> choices =
        build_transform_choices(view, cfg, &calib_result, &calib_ok);
    (void)calib_ok;
    if (choices.empty()) {
        out.status = KvChStatus::NoCandidate;
        out.reason = "no-transform-candidate";
        out.token = kv_ch_status_token(out.status, out.reason);
        seal_model(out);
        return out.status;
    }

    const std::vector<HybridCandidate> probes = build_codec_probes(cfg, elements);
    if (probes.empty()) {
        out.status = KvChStatus::NoCandidate;
        out.reason = "no-codec-candidate";
        out.token = kv_ch_status_token(out.status, out.reason);
        seal_model(out);
        return out.status;
    }

    std::vector<HybridCandidate> records;
    records.reserve(std::min<size_t>(cfg.max_candidates, choices.size() * probes.size() * 2));
    bool capped = false;
    for (const TransformChoice & choice : choices) {
        if (capped) break;
        std::vector<float> y;
        std::string why;
        if (kvrot::apply_forward(choice.transform, calibration,
                                 static_cast<size_t>(elements), y, &why) !=
            kvrot::KvRotStatus::Ok) {
            continue;
        }
        for (const HybridCandidate & probe : probes) {
            if (capped) break;
            std::vector<bool> rotate_options = {false};
            if (choice.spec.kind == TransformKind::Identity && dim >= 2) {
                rotate_options.push_back(true);
            }
            for (bool inner_rotate : rotate_options) {
                HybridCandidate c = probe;
                c.transform = choice.spec;
                c.scales = choice.scales;
                c.quant_block = effective_quant_block;
                c.calibrated = choice.calibrated;
                c.inner_rotate = inner_rotate;
                std::vector<uint8_t> wire;
                if (encode_from_transformed(y, rows, width, c, wire, &why) !=
                    KvChStatus::Ok) {
                    continue;
                }
                std::vector<float> recon;
                if (kv_ch_decode(wire.data(), wire.size(), recon, nullptr, nullptr,
                                 nullptr) != KvChStatus::Ok) {
                    continue;
                }
                const ErrorMetrics em = measure_error(calibration, recon.data(),
                                                      static_cast<size_t>(elements));
                c.rel_frobenius = em.rel_frobenius;
                c.mae = em.mae;
                c.max_abs_error = em.max_abs;
                c.meets_budget = c.rel_frobenius <= cfg.max_rel_error;
                c.meets_cap = c.wire_bytes <= cfg.max_wire_bytes;
                c.valid = true;
                records.push_back(std::move(c));
                if (records.size() >= cfg.max_candidates) capped = true;
            }
        }
    }
    out.candidates_evaluated = static_cast<uint32_t>(records.size());
    if (records.empty()) {
        out.status = KvChStatus::NoCandidate;
        out.reason = "no-candidate-measured";
        out.token = kv_ch_status_token(out.status, out.reason);
        seal_model(out);
        return out.status;
    }

    out.identity_control = pick_candidate(records, [](const HybridCandidate & c) {
        return c.transform.kind == TransformKind::Identity;
    });
    out.uniform_control = pick_candidate(records, [](const HybridCandidate & c) {
        return c.transform.kind == TransformKind::Identity &&
               c.codec == KvChCodec::Kvre && !c.adaptive && !c.entropy &&
               !c.builtin_outlier && !c.outer_outlier && c.inner_rotate;
    });
    out.calibrated_control = pick_candidate(records, [](const HybridCandidate & c) {
        return c.calibrated;
    });
    out.pareto = build_pareto(records);

    HybridCandidate best;
    bool have_best = false;
    for (const HybridCandidate & c : records) {
        if (!candidate_feasible(c)) continue;
        if (!have_best || candidate_less(c, best)) {
            best = c;
            have_best = true;
        }
    }
    if (have_best) {
        out.best = best;
        out.status = KvChStatus::Ok;
        out.reason = "OK";
        out.token = "OK";
        seal_model(out);
        return out.status;
    }

    // No candidate satisfied both budgets.
    bool any_budget = false;
    for (const HybridCandidate & c : records) any_budget = any_budget || c.meets_budget;
    if (cfg.allow_raw_fallback) {
        std::vector<uint8_t> raw_wire;
        if (build_raw_wire(calibration, rows, width, raw_wire, nullptr) == KvChStatus::Ok &&
            raw_wire.size() <= cfg.max_wire_bytes) {
            HybridCandidate raw;
            raw.valid = true;
            raw.raw = true;
            raw.transform.kind = TransformKind::Identity;
            raw.transform.dim = dim;
            raw.wire_bytes = raw_wire.size();
            raw.payload_bytes = elements * 4ull;
            raw.rel_frobenius = 0.0;
            raw.mae = 0.0;
            raw.max_abs_error = 0.0;
            raw.meets_budget = true;
            raw.meets_cap = true;
            out.best = raw;
            out.raw = true;
            out.status = KvChStatus::Ok;
            out.reason = "OK";
            out.token = "OK";
            seal_model(out);
            return out.status;
        }
        out.status = KvChStatus::ByteCapUnsatisfiable;
        out.reason = "raw-lane-over-byte-cap";
        out.token = kv_ch_status_token(out.status, out.reason);
        seal_model(out);
        return out.status;
    }
    out.status = any_budget ? KvChStatus::ByteCapUnsatisfiable
                            : KvChStatus::BudgetUnsatisfiable;
    out.reason = any_budget ? "no-candidate-under-byte-cap"
                            : "no-candidate-under-error-budget";
    out.token = kv_ch_status_token(out.status, out.reason);
    seal_model(out);
    return out.status;
}

std::string kv_ch_model_text(const HybridModel & model) {
    std::string text = model_body(model);
    text += "checksum=" + fmt_hex16(model.checksum) + "\n";
    text += "sha256=" + (model.digest.empty() ? std::string("NODATA:not-sealed")
                                             : model.digest) + "\n";
    return text;
}

// -----------------------------------------------------------------------------
// Public: encode
// -----------------------------------------------------------------------------

namespace {

KvChStatus encode_checked(const float * data, uint32_t rows, uint32_t width,
                          const HybridModel & model, std::vector<uint8_t> & wire,
                          HybridStats * stats, std::string * reason) {
    wire.clear();
    if (stats != nullptr) *stats = HybridStats{};
    if (data == nullptr || rows == 0 || width == 0) {
        if (reason) *reason = "invalid-input";
        return KvChStatus::InvalidArgument;
    }
    if (model.status != KvChStatus::Ok) {
        if (reason) *reason = model.reason;
        return model.status;
    }
    if (width != model.width) {
        if (reason) *reason = "model-width-mismatch";
        return KvChStatus::ModelMismatch;
    }
    const uint64_t elements = static_cast<uint64_t>(rows) * width;
    if (rows > kKvChMaxRows || width > kKvChMaxWidth || elements > kKvChHardMaxElements) {
        if (reason) *reason = "size-limit";
        return KvChStatus::OverflowLimit;
    }
    if (!all_finite(data, static_cast<size_t>(elements))) {
        if (reason) *reason = "non-finite-input";
        return KvChStatus::NonFiniteInput;
    }
    if (model.raw) {
        const KvChStatus s = build_raw_wire(data, rows, width, wire, reason);
        if (s != KvChStatus::Ok) return s;
        if (stats != nullptr) {
            HybridStats st;
            std::vector<float> recon;
            if (kv_ch_decode(wire.data(), wire.size(), recon, nullptr, nullptr, &st) ==
                KvChStatus::Ok) {
                st.error_metrics_valid = true;
                st.rel_frobenius_error = 0.0;
                st.mae = 0.0;
                st.max_abs_error = 0.0;
                *stats = st;
            }
        }
        return KvChStatus::Ok;
    }
    if (model.best.transform.dim == 0 || width % model.best.transform.dim != 0) {
        if (reason) *reason = "model-transform-dim";
        return KvChStatus::ModelMismatch;
    }
    Transform transform;
    if (kvrot::restore_transform(model.best.transform, model.best.scales, transform,
                                 reason) != kvrot::KvRotStatus::Ok) {
        return KvChStatus::TransformRestoreFailure;
    }
    std::vector<float> y;
    if (kvrot::apply_forward(transform, data, static_cast<size_t>(elements), y, reason) !=
        kvrot::KvRotStatus::Ok) {
        return KvChStatus::InnerCodecFailure;
    }
    HybridCandidate c = model.best;
    const KvChStatus s = encode_from_transformed(y, rows, width, c, wire, reason);
    if (s != KvChStatus::Ok) return s;
    if (stats != nullptr) {
        std::vector<float> recon;
        HybridStats st;
        const KvChStatus ds =
            kv_ch_decode(wire.data(), wire.size(), recon, nullptr, nullptr, &st);
        if (ds != KvChStatus::Ok) return ds;
        const ErrorMetrics em =
            measure_error(data, recon.data(), static_cast<size_t>(elements));
        st.error_metrics_valid = true;
        st.rel_frobenius_error = em.rel_frobenius;
        st.mae = em.mae;
        st.max_abs_error = em.max_abs;
        *stats = st;
    }
    return KvChStatus::Ok;
}

} // namespace

KvChStatus kv_ch_encode(const float * data, uint32_t rows, uint32_t width,
                        const HybridModel & model, std::vector<uint8_t> & wire,
                        HybridStats * stats) {
    std::string reason;
    const KvChStatus s = encode_checked(data, rows, width, model, wire, stats, &reason);
    if (s != KvChStatus::Ok && stats != nullptr) stats->status = s;
    return s;
}

KvChStatus kv_ch_encode_auto(const float * data, uint32_t rows, uint32_t width,
                             const float * calibration, uint32_t calib_rows,
                             const HybridConfig & cfg, std::vector<uint8_t> & wire,
                             HybridModel * model, HybridStats * stats) {
    HybridModel m;
    const KvChStatus ts = kv_ch_train(calibration, calib_rows, width, cfg, m);
    if (model != nullptr) *model = m;
    if (ts != KvChStatus::Ok) {
        wire.clear();
        if (stats != nullptr) {
            *stats = HybridStats{};
            stats->status = ts;
        }
        return ts;
    }
    return kv_ch_encode(data, rows, width, m, wire, stats);
}

// -----------------------------------------------------------------------------
// Public: receipt / scope
// -----------------------------------------------------------------------------

std::string kv_ch_receipt_canonical(const HybridReceipt & r) {
    std::string s;
    s += "fmt=kv_hybrid_receipt\n";
    s += "version=" + fmt_u32(r.version) + "\n";
    s += "codec=" + std::string(kv_ch_codec_name(r.codec)) + "\n";
    s += "raw=" + fmt_bool(r.raw) + "\n";
    s += "calibrated=" + fmt_bool(r.calibrated) + "\n";
    s += "outer_outlier=" + fmt_bool(r.outer_outlier) + "\n";
    s += "builtin_outlier=" + fmt_bool(r.builtin_outlier) + "\n";
    s += "rows=" + fmt_u32(r.rows) + " width=" + fmt_u32(r.width) + "\n";
    s += "quant_block=" + fmt_u32(r.quant_block) + " transform_dim=" + fmt_u32(r.transform_dim) +
         " transform_kind=" + fmt_u32(r.transform_kind) + "\n";
    s += "bits=" + fmt_u32(r.bits) + "\n";
    s += "inner_wire_version=" + fmt_u32(r.inner_wire_version) + "\n";
    s += "kvmp_compact_metadata=" + fmt_bool(r.kvmp_compact_metadata) +
         " kvmp_allow_w10=" + fmt_bool(r.kvmp_allow_w10) +
         " kvmp_allow_w12=" + fmt_bool(r.kvmp_allow_w12) +
         " kvmp_allow_w16=" + fmt_bool(r.kvmp_allow_w16) +
         " kvmp_allocator=" + fmt_u32(r.kvmp_allocator) + "\n";
    s += "elements=" + fmt_u64(r.elements) + " raw_bytes=" + fmt_u64(r.raw_bytes) +
         " wire_bytes=" + fmt_u64(r.wire_bytes) + " payload_bytes=" + fmt_u64(r.payload_bytes) +
         " outliers=" + fmt_u64(r.outliers) + "\n";
    s += "error_metrics_valid=" + fmt_bool(r.error_metrics_valid) + "\n";
    s += "rel_frobenius_error=" + fmt_double(r.rel_frobenius_error) + "\n";
    s += "mae=" + fmt_double(r.mae) + "\n";
    s += "max_abs_error=" + fmt_double(r.max_abs_error) + "\n";
    s += "memory_ratio=" + fmt_double(r.memory_ratio) + "\n";
    s += "wire_sha256=" + r.wire_sha256 + "\n";
    return s;
}

HybridReceipt kv_ch_receipt(const std::vector<uint8_t> & wire, const HybridStats & stats) {
    HybridReceipt r;
    r.version = kKvChWireVersion;
    r.codec = stats.codec;
    r.raw = stats.raw_fallback;
    r.calibrated = stats.calibrated;
    r.outer_outlier = stats.outer_outlier;
    r.builtin_outlier = stats.builtin_outlier;
    r.rows = stats.rows;
    r.width = stats.width;
    r.quant_block = stats.quant_block;
    r.transform_dim = stats.transform_dim;
    r.transform_kind = static_cast<uint32_t>(stats.transform_kind);
    r.bits = stats.bits;
    r.elements = stats.elements;
    r.raw_bytes = stats.raw_bytes;
    r.wire_bytes = stats.wire_bytes;
    r.payload_bytes = stats.payload_bytes;
    r.outliers = stats.outliers;
    r.inner_wire_version = stats.inner_wire_version;
    r.kvmp_compact_metadata = stats.kvmp_compact_metadata;
    r.kvmp_allow_w10 = stats.kvmp_allow_w10;
    r.kvmp_allow_w12 = stats.kvmp_allow_w12;
    r.kvmp_allow_w16 = stats.kvmp_allow_w16;
    r.kvmp_allocator = stats.kvmp_allocator;
    r.error_metrics_valid = stats.error_metrics_valid;
    r.rel_frobenius_error = stats.rel_frobenius_error;
    r.mae = stats.mae;
    r.max_abs_error = stats.max_abs_error;
    r.memory_ratio = stats.memory_ratio;
    r.wire_sha256 = wire.empty() ? std::string("NODATA:no-wire")
                                : kv_ch_sha256_hex(wire.data(), wire.size());
    r.canonical = kv_ch_receipt_canonical(r);
    r.receipt_sha256 = kv_ch_sha256_hex(r.canonical.data(), r.canonical.size());
    return r;
}

const char * kv_ch_execution_class() noexcept { return "CLASSICAL_CPU_NO_QUANTUM"; }

const char * kv_ch_scope_note() noexcept {
    return "classical CPU numerical codec; no quantum algorithm, speedup or hardware claim; "
           "synthetic fixtures are proof obligations, not model-quality claims";
}

const char * kv_ch_status_reason(KvChStatus status) noexcept {
    return default_reason(status);
}

std::string kv_ch_status_token(KvChStatus status, const std::string & reason) {
    const std::string r = reason.empty() ? std::string(default_reason(status)) : reason;
    if (status == KvChStatus::Ok) return "OK";
    if (status_is_nodata(status)) return "NODATA:" + r;
    return "RED:" + r;
}

const char * kv_ch_codec_name(KvChCodec codec) noexcept {
    switch (codec) {
        case KvChCodec::Kvmp: return "kvmp";
        case KvChCodec::Kvre: return "kvre";
    }
    return "unknown";
}

bool kv_ch_codec_from_name(const std::string & name, KvChCodec & out) noexcept {
    if (name == "kvmp") { out = KvChCodec::Kvmp; return true; }
    if (name == "kvre") { out = KvChCodec::Kvre; return true; }
    return false;
}

// -----------------------------------------------------------------------------
// Public: hashes
// -----------------------------------------------------------------------------

uint64_t kv_ch_fnv1a64(const uint8_t * data, size_t len) noexcept {
    return kvrot::fnv1a64(data, len);
}

void kv_ch_sha256(const uint8_t * data, size_t len, uint8_t out[32]) noexcept {
    kvrot::sha256(data, len, out);
}

std::string kv_ch_sha256_hex(const void * data, size_t len) {
    const uint8_t * p = static_cast<const uint8_t *>(data);
    uint8_t digest[32];
    kvrot::sha256(p, len, digest);
    return kvrot::digest_hex(digest);
}

// -----------------------------------------------------------------------------
// Public: configuration validation
// -----------------------------------------------------------------------------

bool hybrid_config_valid(const HybridConfig & cfg, std::string * reason) noexcept {
    auto fail = [&](const char * r) { if (reason) *reason = r; return false; };
    if (cfg.transform_dim > kKvChMaxDim) return fail("transform-dim-out-of-range");
    if (cfg.calib_bits < kvrot::kMinBits || cfg.calib_bits > kvrot::kMaxBits) {
        return fail("calib-bits-out-of-range");
    }
    if (cfg.random_seeds > 8) return fail("random-seeds-out-of-range");
    if (!finite_d(cfg.channel_alpha) || cfg.channel_alpha <= 0.0) return fail("channel-alpha");
    if (!finite_d(cfg.max_rel_error) || cfg.max_rel_error < 0.0 || cfg.max_rel_error > 1.0) {
        return fail("max-rel-error-out-of-range");
    }
    if (cfg.max_wire_bytes < kKvChHeaderBytes + kKvChTrailerBytes ||
        cfg.max_wire_bytes > kKvChHardMaxWireBytes) {
        return fail("max-wire-bytes-out-of-range");
    }
    if (cfg.max_elements == 0 || cfg.max_elements > kKvChHardMaxElements) {
        return fail("max-elements-out-of-range");
    }
    if (cfg.max_candidates == 0) return fail("max-candidates");
    for (uint32_t t : cfg.kvmp_tile_sizes) {
        if (!pow2(t) || t < kvmp::kKvMpMinTileSize || t > kvmp::kKvMpMaxTileSize) {
            return fail("kvmp-tile-size");
        }
    }
    for (double e : cfg.kvmp_error_bounds) {
        if (!finite_d(e) || e < 0.0 || e > 1.0) return fail("kvmp-error-bound");
    }
    for (uint32_t b : cfg.kvre_block_sizes) {
        if (b < 1 || b > kvrotent::kKvRotMaxBlockSize) return fail("kvre-block-size");
    }
    for (uint8_t b : cfg.kvre_bits) {
        if (b < kvrotent::kKvRotMinBits || b > kvrotent::kKvRotMaxBits) {
            return fail("kvre-bits");
        }
    }
    if (cfg.kvre_min_bits < kvrotent::kKvRotMinBits ||
        cfg.kvre_max_bits > kvrotent::kKvRotMaxBits ||
        cfg.kvre_min_bits > cfg.kvre_max_bits) {
        return fail("kvre-bit-range");
    }
    if (!finite_d(cfg.outlier_max_fraction) || cfg.outlier_max_fraction <= 0.0 ||
        cfg.outlier_max_fraction > 1.0) {
        return fail("outlier-max-fraction");
    }
    for (double s : cfg.outlier_sigmas) {
        if (!finite_d(s) || s <= 0.0) return fail("outlier-sigma");
    }
    if (cfg.kvmp_v2_allocator > 1) return fail("kvmp-v2-allocator");
    if (cfg.max_outliers == 0 || cfg.max_outliers > kKvChMaxOutliers) {
        return fail("max-outliers");
    }
    if (reason) reason->clear();
    return true;
}

bool decode_limits_valid(const DecodeLimits & limits, std::string * reason) noexcept {
    auto fail = [&](const char * r) { if (reason) *reason = r; return false; };
    if (limits.max_rows == 0 || limits.max_rows > kKvChMaxRows) return fail("max-rows");
    if (limits.max_width == 0 || limits.max_width > kKvChMaxWidth) return fail("max-width");
    if (limits.max_elements == 0 || limits.max_elements > kKvChHardMaxElements) {
        return fail("max-elements");
    }
    if (limits.max_wire_bytes < kKvChHeaderBytes + kKvChTrailerBytes ||
        limits.max_wire_bytes > kKvChHardMaxWireBytes) {
        return fail("max-wire-bytes");
    }
    if (limits.max_outliers == 0 || limits.max_outliers > kKvChMaxOutliers) {
        return fail("max-outliers");
    }
    if (reason) reason->clear();
    return true;
}

} // namespace kvch
} // namespace cyber_llama
