// -----------------------------------------------------------------------------
// R292 deterministic end-to-end attention-aware compressed KV cache runtime.
// Clean-room classical CPU composition (C++17 standard library only).
// No quantum algorithm, quantum speedup, GPU/accelerator or physical-spacetime
// claim. Synthetic fixtures are labeled SYNTHETIC.
// -----------------------------------------------------------------------------

#include "cyber_llama/kv_attention_runtime.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <map>
#include <set>
#include <tuple>
#include <utility>

#include "cyber_llama/kv_mixed_precision_codec.hpp"
#include "cyber_llama/kv_paged_compressed.hpp"
#include "cyber_llama/kv_quant_ladder.hpp"
#include "cyber_llama/kv_rot_entropy_codec.hpp"
#include "cyber_llama/shard_kv.hpp"
#include "cyber_llama/spectral_tensor_kv.hpp"

namespace cyber_llama {
namespace kvrt {

namespace {

constexpr const char * kModuleVersion = "R292-kv-attention-runtime-v1";
constexpr const char * kExecutionClass = "classical-cpu-deterministic";
constexpr const char * kScopeNote =
    "classical-cpu-deterministic attention-aware compressed KV runtime; "
    "SYNTHETIC proof-obligation fixtures; no-quantum, no-gpu, "
    "no-wall-clock, no-model-quality claim";

constexpr double kEps = 1.0e-15;

// Deterministic modeled ticks (mirrors kv_paged_compressed tick constants).
constexpr uint64_t kHitTicks = 1;
constexpr uint64_t kGuardTicks = 8;
constexpr uint64_t kFaultBaseTicks = 12;
constexpr uint64_t kDecodeTicksPerKib = 1;
constexpr uint64_t kEvictTicks = 1;

// -----------------------------------------------------------------------------
// JSON helpers
// -----------------------------------------------------------------------------

std::string json_escape(const std::string & in) {
    std::string out;
    out.reserve(in.size() + 8);
    for (char ch : in) {
        const unsigned char c = static_cast<unsigned char>(ch);
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", unsigned(c));
                    out += buf;
                } else {
                    out.push_back(ch);
                }
        }
    }
    return out;
}

std::string jstr(const std::string & value) {
    return std::string("\"") + json_escape(value) + "\"";
}

std::string jbool(bool value) { return value ? "true" : "false"; }
std::string ju64(uint64_t value) { return std::to_string(value); }
std::string ju32(uint32_t value) { return std::to_string(value); }

std::string jdouble(double value) {
    if (std::isnan(value)) return "\"nan\"";
    if (std::isinf(value)) return value > 0.0 ? "\"inf\"" : "\"-inf\"";
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.17g", value);
    return std::string(buf);
}

bool all_finite(const float * data, size_t n) noexcept {
    if (data == nullptr) return false;
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(data[i])) return false;
    }
    return true;
}

bool all_finite(const std::vector<float> & v) noexcept {
    return all_finite(v.data(), v.size());
}

// -----------------------------------------------------------------------------
// Status helpers
// -----------------------------------------------------------------------------

std::string strip_reason_prefix(const std::string & token_reason) {
    if (token_reason.rfind("NODATA:", 0) == 0) return token_reason.substr(7);
    if (token_reason.rfind("RED:", 0) == 0) return token_reason.substr(4);
    if (token_reason == "OK" || token_reason == "OBSERVED") return std::string();
    return token_reason;
}

Status status_from_token(const std::string & token_reason) {
    if (token_reason == "OK" || token_reason == "OBSERVED" || token_reason.empty()) {
        return make_ok();
    }
    if (token_reason.rfind("NODATA:", 0) == 0) {
        return make_nodata(token_reason.substr(7));
    }
    if (token_reason.rfind("RED:", 0) == 0) {
        return make_rejected(token_reason.substr(4));
    }
    return make_rejected(token_reason);
}

Status status_from_kvap(kvap::KvApStatus code, const std::string & reason) {
    if (code == kvap::KvApStatus::Ok) return make_ok();
    if (code == kvap::KvApStatus::NoData) {
        return make_nodata(reason.empty() ? "unspecified" : reason);
    }
    return make_rejected(reason.empty() ? "unspecified" : reason);
}

// -----------------------------------------------------------------------------
// Codec catalog and adapters
// -----------------------------------------------------------------------------

bool power_of_two(uint32_t value) noexcept {
    return value != 0 && (value & (value - 1)) == 0;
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

void append_u32_le(std::vector<uint8_t> & out, uint32_t value) {
    for (int i = 0; i < 4; ++i) {
        out.push_back(static_cast<uint8_t>((value >> (8 * i)) & 0xffu));
    }
}

uint32_t read_u32_le(const uint8_t * data) {
    return static_cast<uint32_t>(data[0]) |
           (static_cast<uint32_t>(data[1]) << 8) |
           (static_cast<uint32_t>(data[2]) << 16) |
           (static_cast<uint32_t>(data[3]) << 24);
}

double rel_frobenius(const std::vector<float> & ref,
                     const std::vector<float> & got) {
    if (ref.size() != got.size() || ref.empty()) {
        return std::numeric_limits<double>::infinity();
    }
    double err = 0.0;
    double norm = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double a = double(ref[i]);
        const double b = double(got[i]);
        const double d = a - b;
        err += d * d;
        norm += a * a;
    }
    if (norm == 0.0) return err == 0.0 ? 0.0 : std::numeric_limits<double>::infinity();
    return std::sqrt(err / norm);
}

// -----------------------------------------------------------------------------
// KVMP lane mapping (v1 IDs unchanged; v2 IDs opt-in through the extended
// catalog). A lane ID is "kvmp_b<bits>" or "kvmp_b<bits>_v2".
// -----------------------------------------------------------------------------

struct KvMpLane {
    bool recognized = false;
    bool v2 = false;
    uint8_t nominal_bits = 0;
};

bool parse_kvmp_lane(const std::string & id, KvMpLane & lane) {
    lane = KvMpLane{};
    static const std::string prefix = "kvmp_b";
    if (id.rfind(prefix, 0) != 0) return false;
    size_t pos = prefix.size();
    uint32_t bits = 0;
    size_t digits = 0;
    while (pos < id.size() && id[pos] >= '0' && id[pos] <= '9') {
        bits = bits * 10u + uint32_t(id[pos] - '0');
        if (bits > 255u) return false;
        ++pos;
        ++digits;
    }
    if (digits == 0 || bits == 0) return false;
    bool v2 = false;
    if (pos != id.size()) {
        if (id.compare(pos, std::string::npos, "_v2") != 0) return false;
        v2 = true;
    }
    lane.recognized = true;
    lane.v2 = v2;
    lane.nominal_bits = uint8_t(bits);
    return true;
}

// Relative Frobenius error budget for a lane. The v1 values are the exact R292
// mapping; v2 keeps the matched budgets for the mirrored 4/8-bit IDs and adds
// tighter budgets for the extended rungs.
double kvmp_lane_error_budget(uint8_t nominal_bits, bool v2) {
    if (!v2) return nominal_bits >= 8 ? 0.006 : 0.05;
    switch (nominal_bits) {
        case 4: return 0.05;
        case 8: return 0.006;
        case 10: return 0.0025;
        case 12: return 0.001;
        case 16: return 0.0005;
        default: return nominal_bits >= 8 ? 0.006 : 0.05;
    }
}

// A v2 lane accepts the v2 mixed wire, or the canonical v1 exact raw lane
// (raw fallback stays v1 by design). Legacy v1 IDs keep their existing
// permissive behavior: no new version gate is imposed on them.
bool kvmp_lane_wire_version_ok(const uint8_t * wire, size_t wire_len, bool v2) {
    if (!v2) return true;
    if (wire == nullptr || wire_len < 7) return true; // codec reports truncation
    const uint16_t version =
        uint16_t(wire[4]) | (uint16_t(wire[5]) << 8);
    if (version == kvmp::kKvMpWireVersionExtended) return true;
    constexpr uint8_t kRawLaneFlag = 1u << 1;
    return version == kvmp::kKvMpWireVersion && (wire[6] & kRawLaneFlag) != 0;
}

Status encode_matrix_internal(const CodecSpec & spec, const float * data,
                              uint32_t tokens, uint32_t dim,
                              std::vector<uint8_t> & wire,
                              bool * lossless_out = nullptr) {
    wire.clear();
    if (lossless_out != nullptr) *lossless_out = false;
    if (data == nullptr || tokens == 0 || dim == 0) {
        return make_rejected("invalid-argument:matrix-shape");
    }
    const size_t n = size_t(tokens) * size_t(dim);
    if (!all_finite(data, n)) {
        return make_rejected("non-finite-input");
    }
    const std::string & id = spec.id;
    if (id == "identity_fp32") {
        wire.reserve(n * sizeof(float));
        for (size_t i = 0; i < n; ++i) append_f32_le(wire, data[i]);
        if (lossless_out != nullptr) *lossless_out = true;
        return make_ok();
    }
    if (id.rfind("kvql_rot", 0) == 0) {
        kvquant::KvQuantConfig cfg;
        cfg.block_size = 32;
        cfg.bits = spec.nominal_bits;
        cfg.mode = kvquant::KvQuantMode::Symmetric;
        cfg.rotate = true;
        cfg.lossless_raw = false;
        kvquant::KvQuantStats stats;
        const kvquant::KvQuantStatus st =
            kvquant::kv_quant_encode(data, n, cfg, wire, &stats);
        if (st != kvquant::KvQuantStatus::Ok) {
            return status_from_token(kvquant::kv_quant_status_reason(st));
        }
        if (lossless_out != nullptr) *lossless_out = stats.lossless;
        return make_ok();
    }
    if (id.rfind("kvre_fixed", 0) == 0) {
        kvrotent::KvRotConfig cfg;
        uint32_t kbs = 32;
        while (kbs > dim && kbs > 4) kbs /= 2;
        cfg.block_size = kbs;
        cfg.quant_mode = kvrotent::KvRotQuantMode::Symmetric;
        cfg.bit_mode = kvrotent::KvRotBitMode::Fixed;
        cfg.bits = spec.nominal_bits;
        cfg.rotate = true;
        cfg.scale_format = kvrotent::KvRotScaleFormat::Auto;
        cfg.allow_entropy = true;
        cfg.allow_outlier_split = true;
        cfg.allow_raw_fallback = true;
        kvrotent::KvRotStats stats;
        const kvrotent::KvRotStatus st =
            kvrotent::kv_rot_encode(data, tokens, dim, cfg, wire, &stats);
        if (st != kvrotent::KvRotStatus::Ok) {
            return status_from_token(kvrotent::kv_rot_status_reason(st));
        }
        if (lossless_out != nullptr) *lossless_out = stats.lossless;
        return make_ok();
    }
    if (id.rfind("kvmp_b", 0) == 0) {
        KvMpLane lane;
        if (!parse_kvmp_lane(id, lane)) return make_rejected("unknown-codec");
        kvmp::KvMpConfig cfg;
        cfg.tile_size = 32;
        cfg.row_width = 0;
        cfg.rotate = true;
        cfg.allow_entropy = true;
        cfg.allow_raw_tiles = true;
        cfg.allow_raw_fallback = true;
        cfg.max_rel_error = kvmp_lane_error_budget(lane.nominal_bits, lane.v2);
        if (lane.v2) {
            cfg.wire_version = kvmp::kKvMpWireVersionExtended;
            cfg.compact_metadata = true;
            cfg.allocator = 1;
            cfg.allow_w10 = lane.nominal_bits >= 10;
            cfg.allow_w12 = lane.nominal_bits >= 12;
            cfg.allow_w16 = lane.nominal_bits >= 16;
        }
        kvmp::KvMpStats stats;
        const kvmp::KvMpStatus st =
            kvmp::kv_mp_encode(data, n, cfg, wire, &stats);
        if (st != kvmp::KvMpStatus::Ok) {
            return status_from_token(kvmp::kv_mp_status_reason(st));
        }
        if (lane.v2) {
            // Encoder version validation: a v2 lane must emit v2 mixed wire,
            // except for the canonical v1 exact raw lane.
            const bool mixed_v2 =
                stats.wire_version == kvmp::kKvMpWireVersionExtended;
            const bool raw_v1 = stats.raw_fallback &&
                                stats.wire_version == kvmp::kKvMpWireVersion;
            if ((!mixed_v2 && !raw_v1) ||
                !kvmp_lane_wire_version_ok(wire.data(), wire.size(), true)) {
                return make_rejected("codec-version-mismatch");
            }
        }
        if (lossless_out != nullptr) *lossless_out = stats.raw_fallback;
        return make_ok();
    }
    if (id.rfind("astr_r", 0) == 0) {
        astr::AstrConfig cfg;
        cfg.max_rank = 8;
        cfg.min_rank = 0;
        cfg.enforce_error_budget = true;
        cfg.max_rel_error = spec.nominal_bits >= 8 ? 0.01 : 0.08;
        cfg.target_ratio = 0.0;
        cfg.lossless_fallback = true;
        cfg.block_sizes = std::vector<uint32_t>{8u, 16u, 32u, 64u};
        cfg.bit_ladder = std::vector<uint8_t>{spec.nominal_bits};
        astr::AstrStats stats;
        const int32_t rc = astr::astr_kv_compress(
            data, tokens, dim, nullptr, cfg, wire, &stats);
        if (rc != 0) {
            return status_from_token(astr::astr_status_reason(rc));
        }
        if (lossless_out != nullptr) *lossless_out = stats.lossless;
        return make_ok();
    }
    if (id.rfind("shard_r", 0) == 0) {
        shardkv::ShardKvConfig cfg;
        cfg.max_rank = 8;
        cfg.target_residual_bits = double(spec.nominal_bits);
        cfg.rotate = power_of_two(dim);
        cfg.allow_lossless_fallback = true;
        cfg.max_rel_error = spec.nominal_bits >= 8 ? 0.10 : 0.30;
        shardkv::ShardKvStats stats;
        const shardkv::ShardKvStatus st = shardkv::shard_kv_encode(
            data, tokens, dim, nullptr, cfg, wire, &stats);
        if (st != shardkv::ShardKvStatus::Ok) {
            return status_from_token(shardkv::shard_kv_status_reason(st));
        }
        if (lossless_out != nullptr) *lossless_out = stats.lossless;
        return make_ok();
    }
    return make_rejected("unknown-codec");
}

Status decode_matrix_internal(const CodecSpec & spec, const uint8_t * wire,
                              size_t wire_len, uint32_t tokens, uint32_t dim,
                              std::vector<float> & out) {
    out.clear();
    if (wire == nullptr || wire_len == 0 || tokens == 0 || dim == 0) {
        return make_rejected("invalid-argument:wire-shape");
    }
    const size_t n = size_t(tokens) * size_t(dim);
    const std::string & id = spec.id;
    if (id == "identity_fp32") {
        if (wire_len != n * sizeof(float)) {
            return make_rejected("malformed-payload:raw-length");
        }
        out.resize(n);
        for (size_t i = 0; i < n; ++i) {
            out[i] = read_f32_le(wire + i * sizeof(float));
        }
        if (!all_finite(out)) return make_rejected("non-finite-output");
        return make_ok();
    }
    if (id.rfind("kvql_rot", 0) == 0) {
        kvquant::KvQuantStats stats;
        const kvquant::KvQuantStatus st =
            kvquant::kv_quant_decode(wire, wire_len, out, &stats);
        if (st != kvquant::KvQuantStatus::Ok) {
            return status_from_token(kvquant::kv_quant_status_reason(st));
        }
        if (out.size() != n) return make_rejected("shape-mismatch");
        if (!all_finite(out)) return make_rejected("non-finite-output");
        return make_ok();
    }
    if (id.rfind("kvre_fixed", 0) == 0) {
        uint32_t orows = 0;
        uint32_t owidth = 0;
        kvrotent::KvRotStats stats;
        const kvrotent::KvRotStatus st = kvrotent::kv_rot_decode(
            wire, wire_len, out, &orows, &owidth, &stats);
        if (st != kvrotent::KvRotStatus::Ok) {
            return status_from_token(kvrotent::kv_rot_status_reason(st));
        }
        if (orows != tokens || owidth != dim || out.size() != n) {
            return make_rejected("shape-mismatch");
        }
        if (!all_finite(out)) return make_rejected("non-finite-output");
        return make_ok();
    }
    if (id.rfind("kvmp_b", 0) == 0) {
        KvMpLane lane;
        if (!parse_kvmp_lane(id, lane)) return make_rejected("unknown-codec");
        if (!kvmp_lane_wire_version_ok(wire, wire_len, lane.v2)) {
            return make_rejected("codec-version-mismatch");
        }
        kvmp::KvMpStats stats;
        const kvmp::KvMpStatus st =
            kvmp::kv_mp_decode(wire, wire_len, out, &stats);
        if (st != kvmp::KvMpStatus::Ok) {
            return status_from_token(kvmp::kv_mp_status_reason(st));
        }
        if (out.size() != n) return make_rejected("shape-mismatch");
        if (!all_finite(out)) return make_rejected("non-finite-output");
        return make_ok();
    }
    if (id.rfind("astr_r", 0) == 0) {
        uint32_t ot = 0;
        uint32_t od = 0;
        astr::AstrStats stats;
        const int32_t rc = astr::astr_kv_decompress(
            wire, wire_len, out, &ot, &od, &stats);
        if (rc != 0) return status_from_token(astr::astr_status_reason(rc));
        if (ot != tokens || od != dim || out.size() != n) {
            return make_rejected("shape-mismatch");
        }
        if (!all_finite(out)) return make_rejected("non-finite-output");
        return make_ok();
    }
    if (id.rfind("shard_r", 0) == 0) {
        uint32_t ot = 0;
        uint32_t od = 0;
        shardkv::ShardKvStats stats;
        const shardkv::ShardKvStatus st = shardkv::shard_kv_decode(
            wire, wire_len, out, &ot, &od, &stats);
        if (st != shardkv::ShardKvStatus::Ok) {
            return status_from_token(shardkv::shard_kv_status_reason(st));
        }
        if (ot != tokens || od != dim || out.size() != n) {
            return make_rejected("shape-mismatch");
        }
        if (!all_finite(out)) return make_rejected("non-finite-output");
        return make_ok();
    }
    return make_rejected("unknown-codec");
}

std::string fixture_label_for(const std::string & data_provenance) {
    if (data_provenance.rfind("OBSERVED", 0) == 0) return kCapturedLabel;
    if (data_provenance.empty() ||
        data_provenance.rfind("SYNTHETIC", 0) == 0) {
        return kSyntheticLabel;
    }
    return "UNLABELED";
}

kvae::AttentionInput extract_head(const kvae::AttentionInput & input,
                                 uint32_t layer, uint32_t head) {
    const kvae::AttentionShape & s = input.shape;
    const size_t block = size_t(s.tokens) * s.dim;
    const size_t base = (size_t(layer) * s.heads + head) * block;
    kvae::AttentionInput sub;
    sub.shape.layers = 1;
    sub.shape.heads = 1;
    sub.shape.tokens = s.tokens;
    sub.shape.dim = s.dim;
    sub.keys.assign(input.keys.begin() + std::ptrdiff_t(base),
                    input.keys.begin() + std::ptrdiff_t(base + block));
    sub.values.assign(input.values.begin() + std::ptrdiff_t(base),
                      input.values.begin() + std::ptrdiff_t(base + block));
    sub.queries = input.queries;
    sub.query_seed = input.query_seed;
    sub.scale = input.scale;
    sub.causal = input.causal;
    sub.data_provenance = input.data_provenance;
    sub.query_provenance = input.query_provenance;
    if (!input.query_positions.empty()) {
        sub.query_positions = input.query_positions;
    }
    if (input.queries > 0) {
        const size_t qblock = size_t(input.queries) * s.dim;
        const size_t qbase = (size_t(layer) * s.heads + head) * qblock;
        sub.query.assign(input.query.begin() + std::ptrdiff_t(qbase),
                         input.query.begin() + std::ptrdiff_t(qbase + qblock));
    }
    return sub;
}

uint64_t guard_page_overhead_bytes(const std::string & codec_id,
                                    uint32_t page_tokens, uint32_t dim) {
    const uint64_t config_len =
        std::string("codec=").size() + codec_id.size() +
        std::string(";dim=").size() + std::to_string(2u * dim).size() +
        std::string(";tokens=").size() + std::to_string(page_tokens).size();
    return 128u + codec_id.size() + config_len + 24u + 8u;
}

kvae::CodecOutput codec_lane_callback(const std::string & codec_id,
                                      uint32_t page_tokens,
                                      const float * keys,
                                      const float * values,
                                      uint32_t tokens, uint32_t dim) {
    kvae::CodecOutput out;
    const CodecSpec * spec = find_codec(codec_id);
    if (spec == nullptr) {
        out.status = kvae::make_nodata("unknown-codec");
        return out;
    }
    if (page_tokens == 0 || tokens % page_tokens != 0) {
        out.status = kvae::make_nodata("page-shape");
        return out;
    }
    const uint32_t pages = tokens / page_tokens;
    const size_t page_n = size_t(page_tokens) * dim;
    out.keys.reserve(size_t(tokens) * dim);
    out.values.reserve(size_t(tokens) * dim);
    uint64_t wire_bytes = 0;
    for (uint32_t p = 0; p < pages; ++p) {
        const float * kp = keys + size_t(p) * page_n;
        const float * vp = values + size_t(p) * page_n;
        std::vector<uint8_t> wk;
        std::vector<uint8_t> wv;
        Status st = encode_matrix_internal(*spec, kp, page_tokens, dim, wk);
        if (!st.ok()) {
            out.status = st.code == StatusCode::NoData
                             ? kvae::make_nodata(st.reason)
                             : kvae::make_rejected(st.reason);
            return out;
        }
        st = encode_matrix_internal(*spec, vp, page_tokens, dim, wv);
        if (!st.ok()) {
            out.status = st.code == StatusCode::NoData
                             ? kvae::make_nodata(st.reason)
                             : kvae::make_rejected(st.reason);
            return out;
        }
        std::vector<float> kd;
        std::vector<float> vd;
        st = decode_matrix_internal(*spec, wk.data(), wk.size(), page_tokens,
                                    dim, kd);
        if (!st.ok()) {
            out.status = kvae::make_rejected("decode:" + st.reason);
            return out;
        }
        st = decode_matrix_internal(*spec, wv.data(), wv.size(), page_tokens,
                                    dim, vd);
        if (!st.ok()) {
            out.status = kvae::make_rejected("decode:" + st.reason);
            return out;
        }
        out.keys.insert(out.keys.end(), kd.begin(), kd.end());
        out.values.insert(out.values.end(), vd.begin(), vd.end());
        wire_bytes += uint64_t(wk.size()) + uint64_t(wv.size());
    }
    // Exact KVG1 per-page envelope framing so the planner's byte cost is the
    // runtime's sealed cold-storage cost.
    const uint64_t guard_per_page =
        guard_page_overhead_bytes(codec_id, page_tokens, dim);
    out.encoded_bytes = wire_bytes + uint64_t(pages) * guard_per_page;
    out.status = kvae::make_ok();
    return out;
}

// -----------------------------------------------------------------------------
// Config helpers
// -----------------------------------------------------------------------------

bool codec_id_allowed(const RuntimeConfig & cfg, const std::string & id) {
    if (find_codec(id) == nullptr) return false;
    if (cfg.codec_ids.empty()) return true;
    for (const std::string & x : cfg.codec_ids) {
        if (x == id) return true;
    }
    return false;
}

std::string config_codecs_canonical(const RuntimeConfig & cfg) {
    std::vector<std::string> ids = cfg.codec_ids.empty() ? default_codec_ids()
                                                         : cfg.codec_ids;
    std::sort(ids.begin(), ids.end());
    std::string out;
    for (size_t i = 0; i < ids.size(); ++i) {
        if (i) out.push_back(',');
        out += ids[i];
    }
    return out;
}

std::string guard_reason(const kvguard::GuardResult & r) {
    if (!r.reason.empty()) return strip_reason_prefix(r.reason);
    return strip_reason_prefix(kvguard::guard_code_reason(r.code));
}

Status map_guard_failure(const kvguard::GuardResult & r) {
    switch (r.code) {
        case kvguard::GuardCode::ChecksumMismatch:
        case kvguard::GuardCode::ShaMismatch:
        case kvguard::GuardCode::NonCanonical:
        case kvguard::GuardCode::BadMagic:
        case kvguard::GuardCode::UnsupportedVersion:
        case kvguard::GuardCode::Truncated:
        case kvguard::GuardCode::TrailingBytes:
        case kvguard::GuardCode::LengthMismatch:
        case kvguard::GuardCode::EnvelopeTooLarge:
        case kvguard::GuardCode::ConfigInvalid:
        case kvguard::GuardCode::CodecNotAllowed:
            return make_rejected("tamper-detected:" + guard_reason(r));
        case kvguard::GuardCode::UnauthorizedSession:
            return make_rejected("ownership-denied:" + guard_reason(r));
        case kvguard::GuardCode::RightsDenied:
            return make_rejected("rights-denied:" + guard_reason(r));
        case kvguard::GuardCode::ErrorBoundExceeded:
            return make_rejected("error-budget-exceeded");
        case kvguard::GuardCode::UnknownCodec:
            return make_nodata("unknown-codec");
        default:
            return status_from_token(kvguard::guard_code_reason(r.code));
    }
}

bool guard_integrity_code(kvguard::GuardCode code) noexcept {
    switch (code) {
        case kvguard::GuardCode::ChecksumMismatch:
        case kvguard::GuardCode::ShaMismatch:
        case kvguard::GuardCode::NonCanonical:
        case kvguard::GuardCode::BadMagic:
        case kvguard::GuardCode::UnsupportedVersion:
        case kvguard::GuardCode::Truncated:
        case kvguard::GuardCode::TrailingBytes:
        case kvguard::GuardCode::LengthMismatch:
        case kvguard::GuardCode::EnvelopeTooLarge:
        case kvguard::GuardCode::ConfigInvalid:
        case kvguard::GuardCode::CodecNotAllowed:
        case kvguard::GuardCode::UnauthorizedSession:
        case kvguard::GuardCode::RightsDenied:
            return true;
        default:
            return false;
    }
}

// -----------------------------------------------------------------------------
// Planner control helpers
// -----------------------------------------------------------------------------

const kvap::KvPolicyCandidateMetrics * find_candidate(
        const kvap::KvPolicyUnitMetrics & unit, const std::string & id) {
    for (const kvap::KvPolicyCandidateMetrics & c : unit.candidates) {
        if (c.codec_id == id) return &c;
    }
    return nullptr;
}

bool candidate_usable(const kvap::KvPolicyCandidateMetrics & c) {
    const char * reason = nullptr;
    return kvap::kv_policy_candidate_valid(c, &reason);
}

RuntimeControl control_from_candidates(
        const std::string & id,
        const std::vector<kvap::KvPolicyUnitMetrics> & table,
        const std::vector<const kvap::KvPolicyCandidateMetrics *> & chosen,
        const kvap::KvPolicyWeights & weights,
        uint64_t budget) {
    RuntimeControl c;
    c.id = id;
    if (chosen.size() != table.size() || table.empty()) {
        c.status = make_nodata("control-unit-mismatch");
        return c;
    }
    double err = 0.0, kl = 0.0, out = 0.0, topk = 0.0;
    for (size_t i = 0; i < table.size(); ++i) {
        if (chosen[i] == nullptr) {
            c.status = make_nodata("control-missing-candidate");
            return c;
        }
        const kvap::KvPolicyCandidateMetrics & cc = *chosen[i];
        c.bytes += cc.encoded_bytes;
        err += kvap::kv_policy_candidate_error(cc, weights);
        kl += cc.softmax_kl;
        out += cc.output_relative_error;
        topk += cc.topk_retention;
        c.codec_per_unit.push_back(cc.codec_id);
    }
    const double inv = 1.0 / double(table.size());
    c.error = err * inv;
    c.softmax_kl = kl * inv;
    c.output_relative_error = out * inv;
    c.topk_retention = topk * inv;
    c.under_budget = c.bytes <= budget;
    c.status = make_ok();
    return c;
}

void add_family_controls(std::vector<RuntimeControl> & out,
                         const std::vector<kvap::KvPolicyUnitMetrics> & table,
                         const RuntimeConfig & cfg, uint64_t budget) {
    static const char * families[2] = {"kvre", "kvql"};
    const kvap::KvPolicyWeights & weights = cfg.policy.weights;
    for (const char * family : families) {
        std::vector<std::string> ids;
        for (const CodecSpec & spec : codec_catalog()) {
            if (spec.family != family) continue;
            if (!codec_id_allowed(cfg, spec.id)) continue;
            bool present_all = true;
            for (const kvap::KvPolicyUnitMetrics & u : table) {
                const kvap::KvPolicyCandidateMetrics * c =
                    find_candidate(u, spec.id);
                if (c == nullptr || !candidate_usable(*c)) {
                    present_all = false;
                    break;
                }
            }
            if (present_all) ids.push_back(spec.id);
        }
        if (ids.empty()) {
            RuntimeControl c;
            c.id = std::string("uniform-") + family;
            c.status = make_nodata("family-unavailable");
            out.push_back(c);
            RuntimeControl d;
            d.id = std::string("static-") + family;
            d.status = make_nodata("family-unavailable");
            out.push_back(d);
            continue;
        }
        // Uniform: one common family rung, margin-minimizing error under budget.
        const std::string * best_uniform = nullptr;
        double best_u_err = std::numeric_limits<double>::infinity();
        uint64_t best_u_bytes = std::numeric_limits<uint64_t>::max();
        for (const std::string & id : ids) {
            std::vector<const kvap::KvPolicyCandidateMetrics *> chosen;
            uint64_t bytes = 0;
            double err = 0.0;
            for (const kvap::KvPolicyUnitMetrics & u : table) {
                const kvap::KvPolicyCandidateMetrics * c = find_candidate(u, id);
                chosen.push_back(c);
                if (c == nullptr) continue;
                bytes += c->encoded_bytes;
                err += kvap::kv_policy_candidate_error(*c, weights);
            }
            if (chosen.size() != table.size()) continue;
            err /= double(table.size());
            if (bytes > budget) continue;
            if (best_uniform == nullptr || err < best_u_err - kEps ||
                (std::fabs(err - best_u_err) <= kEps &&
                 (bytes < best_u_bytes ||
                  (bytes == best_u_bytes && id < *best_uniform)))) {
                best_uniform = &id;
                best_u_err = err;
                best_u_bytes = bytes;
            }
        }
        if (best_uniform == nullptr) {
            // Cheapest family rung recorded honestly as over-budget/rejected.
            const std::string * cheapest = &ids[0];
            uint64_t cheapest_bytes = std::numeric_limits<uint64_t>::max();
            for (const std::string & id : ids) {
                uint64_t bytes = 0;
                for (const kvap::KvPolicyUnitMetrics & u : table) {
                    const kvap::KvPolicyCandidateMetrics * c = find_candidate(u, id);
                    if (c != nullptr) bytes += c->encoded_bytes;
                }
                if (bytes < cheapest_bytes) {
                    cheapest_bytes = bytes;
                    cheapest = &id;
                }
            }
            std::vector<const kvap::KvPolicyCandidateMetrics *> chosen;
            for (const kvap::KvPolicyUnitMetrics & u : table) {
                chosen.push_back(find_candidate(u, *cheapest));
            }
            RuntimeControl c = control_from_candidates(
                std::string("uniform-") + family, table, chosen, weights, budget);
            c.status = make_rejected("no-common-rung-fits");
            c.under_budget = false;
            out.push_back(c);
        } else {
            std::vector<const kvap::KvPolicyCandidateMetrics *> chosen;
            for (const kvap::KvPolicyUnitMetrics & u : table) {
                chosen.push_back(find_candidate(u, *best_uniform));
            }
            out.push_back(control_from_candidates(
                std::string("uniform-") + family, table, chosen, weights, budget));
        }

        // Static: attention-blind equal byte share within the family.
        const uint64_t share = table.empty() ? 0 : budget / uint64_t(table.size());
        std::vector<const kvap::KvPolicyCandidateMetrics *> chosen;
        bool any_missing = false;
        for (const kvap::KvPolicyUnitMetrics & u : table) {
            const kvap::KvPolicyCandidateMetrics * pick = nullptr;
            double pick_err = std::numeric_limits<double>::infinity();
            const kvap::KvPolicyCandidateMetrics * cheapest = nullptr;
            for (const std::string & id : ids) {
                const kvap::KvPolicyCandidateMetrics * c = find_candidate(u, id);
                if (c == nullptr || !candidate_usable(*c)) continue;
                if (cheapest == nullptr ||
                    c->encoded_bytes < cheapest->encoded_bytes ||
                    (c->encoded_bytes == cheapest->encoded_bytes &&
                     c->codec_id < cheapest->codec_id)) {
                    cheapest = c;
                }
                if (c->encoded_bytes > share) continue;
                const double e = kvap::kv_policy_candidate_error(*c, weights);
                if (pick == nullptr || e < pick_err - kEps ||
                    (std::fabs(e - pick_err) <= kEps &&
                     (c->encoded_bytes < pick->encoded_bytes ||
                      (c->encoded_bytes == pick->encoded_bytes &&
                       c->codec_id < pick->codec_id)))) {
                    pick = c;
                    pick_err = e;
                }
            }
            if (pick == nullptr) pick = cheapest;
            if (pick == nullptr) any_missing = true;
            chosen.push_back(pick);
        }
        RuntimeControl c = control_from_candidates(
            std::string("static-") + family, table, chosen, weights, budget);
        if (any_missing) {
            c.status = make_nodata("family-unavailable");
        } else if (!c.under_budget) {
            c.status = make_rejected("over-budget");
        }
        out.push_back(c);
    }
}

int control_order_index(const std::string & id) {
    if (id == "uniform") return 0;
    if (id == "static") return 1;
    if (id == "best-single") return 2;
    if (id == "uniform-kvre") return 3;
    if (id == "static-kvre") return 4;
    if (id == "uniform-kvql") return 5;
    if (id == "static-kvql") return 6;
    return 99;
}

void sort_controls(std::vector<RuntimeControl> & controls) {
    std::stable_sort(controls.begin(), controls.end(),
                     [](const RuntimeControl & a, const RuntimeControl & b) {
                         const int ia = control_order_index(a.id);
                         const int ib = control_order_index(b.id);
                         if (ia != ib) return ia < ib;
                         return a.id < b.id;
                     });
}

bool unit_in_list(const std::vector<kvap::KvPolicyUnitId> & ids,
                  const kvap::KvPolicyUnitId & id) {
    for (const kvap::KvPolicyUnitId & x : ids) {
        if (x == id) return true;
    }
    return false;
}

std::string plan_receipt_json_for(const RuntimePlan & plan, const std::string & plan_sha) {
    std::string s;
    s += "{\"arch\":\"R292\",\"deletion_free\":";
    s += jbool(plan.deletion_free);
    s += ",\"fixture_label\":" + jstr(plan.fixture_label);
    s += ",\"data_provenance\":" + jstr(plan.data_provenance);
    s += ",\"query_provenance\":" + jstr(plan.query_provenance);
    s += ",\"plan_sha256\":" + jstr(plan_sha);
    s += ",\"planner_plan_sha256\":" + jstr(plan.planner_plan_sha256);
    s += ",\"planner_receipt_sha256\":" + jstr(plan.planner_receipt_sha256);
    s += ",\"status\":" + ju32(uint32_t(plan.status.code));
    s += ",\"reason\":" + jstr(plan.status.reason);
    s += ",\"token\":" + jstr(plan.token);
    s += ",\"layers\":" + ju32(plan.layers);
    s += ",\"heads\":" + ju32(plan.heads);
    s += ",\"units\":" + ju32(plan.units);
    s += ",\"raw_bytes\":" + ju64(plan.raw_bytes);
    s += ",\"budget_bytes\":" + ju64(plan.budget_bytes);
    s += ",\"planned_bytes\":" + ju64(plan.planned_bytes);
    s += ",\"budget_satisfied\":" + jbool(plan.budget_satisfied);
    s += ",\"informative\":" + jbool(plan.informative);
    s += ",\"win_claimed\":" + jbool(plan.win_claimed);
    s += "}";
    return s;
}

void seal_plan(RuntimePlan & plan) {
    plan.token = status_token(plan.status.code, plan.status.reason);
    plan.plan_canonical_json = plan_canonical_json(plan);
    plan.plan_sha256 = sha256_hex(plan.plan_canonical_json);
    plan.receipt_json = plan_receipt_json_for(plan, plan.plan_sha256);
    plan.receipt_sha256 = sha256_hex(plan.receipt_json);
}

std::string strategy_receipt_json_for(const SimulationReport & report,
                                      const std::string & report_sha) {
    std::string s;
    s += "{\"arch\":\"R292-sim\",\"deletion_free\":";
    s += jbool(report.deletion_free);
    s += ",\"fixture_label\":" + jstr(report.fixture_label);
    s += ",\"data_provenance\":" + jstr(report.data_provenance);
    s += ",\"query_provenance\":" + jstr(report.query_provenance);
    s += ",\"report_sha256\":" + jstr(report_sha);
    s += ",\"plan_sha256\":" + jstr(report.plan_sha256);
    s += ",\"plan_receipt_sha256\":" + jstr(report.plan_receipt_sha256);
    s += ",\"status\":" + ju32(uint32_t(report.status.code));
    s += ",\"reason\":" + jstr(report.status.reason);
    s += ",\"token\":" + jstr(report.token);
    s += ",\"raw_bytes\":" + ju64(report.raw_bytes);
    s += ",\"budget_bytes\":" + ju64(report.budget_bytes);
    s += ",\"strategies\":" + ju64(uint64_t(report.strategies.size()));
    s += ",\"win_claimed\":" + jbool(report.attention_aware_win_claimed);
    s += "}";
    return s;
}

void seal_report(SimulationReport & report) {
    report.token = status_token(report.status.code, report.status.reason);
    report.report_canonical_json = report_canonical_json(report);
    report.report_sha256 = sha256_hex(report.report_canonical_json);
    report.receipt_json = strategy_receipt_json_for(report, report.report_sha256);
    report.receipt_sha256 = sha256_hex(report.receipt_json);
}

} // namespace

// -----------------------------------------------------------------------------
// Public metadata / status / catalog
// -----------------------------------------------------------------------------

const char * execution_class() noexcept { return kExecutionClass; }
const char * scope_note() noexcept { return kScopeNote; }
const char * module_version() noexcept { return kModuleVersion; }

std::string status_token(StatusCode code, const std::string & reason) {
    switch (code) {
        case StatusCode::Ok:
            return "OBSERVED";
        case StatusCode::NoData:
            return "NODATA:" + (reason.empty() ? std::string("unspecified") : reason);
        case StatusCode::Rejected:
            return "RED:" + (reason.empty() ? std::string("unspecified") : reason);
    }
    return "RED:unknown-status";
}

Status make_ok() { return Status{StatusCode::Ok, std::string()}; }
Status make_nodata(const std::string & reason) {
    return Status{StatusCode::NoData, reason.empty() ? std::string("unspecified") : reason};
}
Status make_rejected(const std::string & reason) {
    return Status{StatusCode::Rejected, reason.empty() ? std::string("unspecified") : reason};
}

std::string Status::token() const { return status_token(code, reason); }

const char * status_code_name(StatusCode code) noexcept {
    switch (code) {
        case StatusCode::Ok: return "OBSERVED";
        case StatusCode::NoData: return "NODATA";
        case StatusCode::Rejected: return "RED";
    }
    return "RED";
}

const std::vector<CodecSpec> & codec_catalog() {
    static const std::vector<CodecSpec> catalog = {
        {"identity_fp32", "control", 0, true},
        {"kvql_rot8", "kvql", 8, false},
        {"kvql_rot4", "kvql", 4, false},
        {"kvre_fixed8", "kvre", 8, false},
        {"kvre_fixed4", "kvre", 4, false},
        {"kvmp_b8", "kvmp", 8, false},
        {"kvmp_b4", "kvmp", 4, false},
        {"astr_r8", "astr", 8, false},
        {"astr_r4", "astr", 4, false},
        {"shard_r8", "shard", 8, false},
        {"shard_r4", "shard", 4, false},
    };
    return catalog;
}

const std::vector<CodecSpec> & kvmp_v2_codec_catalog() {
    static const std::vector<CodecSpec> catalog = {
        {"kvmp_b4_v2", "kvmp", 4, false},
        {"kvmp_b8_v2", "kvmp", 8, false},
        {"kvmp_b10_v2", "kvmp", 10, false},
        {"kvmp_b12_v2", "kvmp", 12, false},
        {"kvmp_b16_v2", "kvmp", 16, false},
    };
    return catalog;
}

const CodecSpec * find_codec(const std::string & id) {
    for (const CodecSpec & spec : codec_catalog()) {
        if (spec.id == id) return &spec;
    }
    for (const CodecSpec & spec : kvmp_v2_codec_catalog()) {
        if (spec.id == id) return &spec;
    }
    return nullptr;
}

std::vector<std::string> default_codec_ids() {
    std::vector<std::string> ids;
    for (const CodecSpec & spec : codec_catalog()) ids.push_back(spec.id);
    return ids;
}

StatusCode encode_matrix(const std::string & codec_id,
                         const float * data, uint32_t tokens, uint32_t dim,
                         std::vector<uint8_t> & wire,
                         double * rel_error,
                         bool * lossless) {
    const CodecSpec * spec = find_codec(codec_id);
    if (spec == nullptr) return StatusCode::Rejected;
    bool l = false;
    Status st = encode_matrix_internal(*spec, data, tokens, dim, wire, &l);
    if (!st.ok()) return st.code;
    if (lossless != nullptr) *lossless = l;
    if (rel_error != nullptr) {
        std::vector<float> decoded;
        Status ds = decode_matrix_internal(*spec, wire.data(), wire.size(),
                                           tokens, dim, decoded);
        if (!ds.ok()) return ds.code;
        const size_t n = size_t(tokens) * size_t(dim);
        std::vector<float> ref(data, data + n);
        *rel_error = rel_frobenius(ref, decoded);
    }
    return StatusCode::Ok;
}

StatusCode decode_matrix(const std::string & codec_id,
                         const uint8_t * wire, size_t wire_len,
                         uint32_t tokens, uint32_t dim,
                         std::vector<float> & out) {
    const CodecSpec * spec = find_codec(codec_id);
    if (spec == nullptr) return StatusCode::Rejected;
    const Status st = decode_matrix_internal(*spec, wire, wire_len, tokens, dim, out);
    return st.code;
}

// -----------------------------------------------------------------------------
// Config
// -----------------------------------------------------------------------------

StatusCode validate_config(const RuntimeConfig & cfg, std::string * reason) noexcept {
    auto fail = [reason](const char * why) {
        if (reason != nullptr) *reason = why;
        return StatusCode::Rejected;
    };
    if (cfg.tokens_per_page == 0) return fail("page-shape");
    if (cfg.top_k == 0) return fail("invalid-top-k");
    if (cfg.hot_capacity_pages == 0) return fail("hot-capacity");
    if (cfg.max_hot_bytes == 0) return fail("hot-bytes");
    if (cfg.max_pages == 0) return fail("max-pages");
    if (cfg.max_cold_bytes == 0) return fail("cold-bytes");
    if (cfg.max_page_elements == 0) return fail("max-page-elements");
    if (cfg.max_envelope_bytes < 256) return fail("max-envelope-bytes");
    if (!std::isfinite(cfg.max_relative_error) || cfg.max_relative_error < 0.0) {
        return fail("max-relative-error");
    }
    if (!cfg.deletion_free) return fail("deletion-free-required");
    if (!std::isfinite(cfg.policy.epsilon) || cfg.policy.epsilon < 0.0) {
        return fail("invalid-epsilon");
    }
    std::set<std::string> seen;
    for (const std::string & id : cfg.codec_ids) {
        if (find_codec(id) == nullptr) return fail("unknown-codec");
        if (!seen.insert(id).second) return fail("duplicate-codec");
    }
    if (reason != nullptr) *reason = "OK";
    return StatusCode::Ok;
}

std::string config_canonical(const RuntimeConfig & cfg) {
    std::string s;
    s += "kvrt/v1";
    s += ";tokens_per_page=" + ju32(cfg.tokens_per_page);
    s += ";top_k=" + ju32(cfg.top_k);
    s += ";hot_pages=" + ju32(cfg.hot_capacity_pages);
    s += ";hot_bytes=" + ju64(cfg.max_hot_bytes);
    s += ";max_pages=" + ju64(cfg.max_pages);
    s += ";cold_bytes=" + ju64(cfg.max_cold_bytes);
    s += ";max_elements=" + ju64(cfg.max_page_elements);
    s += ";max_envelope=" + ju64(cfg.max_envelope_bytes);
    s += ";lookahead=" + ju32(cfg.lookahead_pages);
    s += ";max_rel_err=" + jdouble(cfg.max_relative_error);
    s += ";deletion_free=" + jbool(cfg.deletion_free);
    s += ";codecs=" + config_codecs_canonical(cfg);
    return s;
}

// -----------------------------------------------------------------------------
// Plan
// -----------------------------------------------------------------------------

RuntimePlan plan_attention(const kvae::AttentionInput & input,
                           const RuntimeConfig & cfg) {
    RuntimePlan plan;
    plan.allocator = kvap::kv_policy_allocator_name(cfg.policy.allocator);
    plan.fixture_label = fixture_label_for(input.data_provenance);
    plan.data_provenance = input.data_provenance;
    plan.query_provenance = input.query_provenance;
    plan.tokens_per_page = cfg.tokens_per_page;
    plan.top_k = cfg.top_k;
    plan.target_ratio = cfg.constraints.global_byte_ratio;
    plan.deletion_free = cfg.deletion_free;

    std::string why;
    if (validate_config(cfg, &why) != StatusCode::Ok) {
        plan.status = make_rejected(why);
        seal_plan(plan);
        return plan;
    }

    kvae::AttentionInput resolved = input;
    const kvae::Status resolved_st = kvae::resolve_attention_queries(resolved);
    if (!resolved_st.ok()) {
        plan.status = status_from_kvap(
            resolved_st.code == kvae::StatusCode::NoData ? kvap::KvApStatus::NoData
                                                         : kvap::KvApStatus::Rejected,
            resolved_st.reason);
        seal_plan(plan);
        return plan;
    }
    std::string detail;
    const kvae::Status validated = kvae::validate_attention_input(resolved, &detail);
    if (!validated.ok()) {
        plan.status = status_from_kvap(
            validated.code == kvae::StatusCode::NoData ? kvap::KvApStatus::NoData
                                                       : kvap::KvApStatus::Rejected,
            validated.reason);
        seal_plan(plan);
        return plan;
    }
    const kvae::AttentionShape & shape = resolved.shape;
    plan.layers = shape.layers;
    plan.heads = shape.heads;
    plan.units = shape.layers * shape.heads;
    plan.fixture_label = fixture_label_for(resolved.data_provenance);
    plan.data_provenance = resolved.data_provenance;
    plan.query_provenance = resolved.query_provenance;

    if (shape.tokens % cfg.tokens_per_page != 0) {
        plan.status = make_rejected("page-shape");
        seal_plan(plan);
        return plan;
    }
    const uint64_t page_elements = uint64_t(cfg.tokens_per_page) * uint64_t(shape.dim) * 2u;
    if (page_elements > cfg.max_page_elements ||
        page_elements > std::numeric_limits<uint32_t>::max() / 4u) {
        plan.status = make_rejected("page-too-large");
        seal_plan(plan);
        return plan;
    }
    for (const kvap::KvPolicyUnitId & id : cfg.attention_critical) {
        if (id.layer >= shape.layers || id.head >= shape.heads) {
            plan.status = make_rejected("unknown-critical-unit");
            seal_plan(plan);
            return plan;
        }
    }

    std::vector<std::string> ids = cfg.codec_ids.empty() ? default_codec_ids()
                                                         : cfg.codec_ids;
    std::set<std::string> requested(ids.begin(), ids.end());

    kvae::AttentionCodecRegistry registry = kvae::make_control_codec_set();
    std::vector<std::string> eval_ids;
    for (const std::string & id : ids) {
        if (id == "identity_fp32") continue;
        const CodecSpec * spec = find_codec(id);
        if (spec == nullptr || spec->family == "control") continue;
        kvae::AttentionCodecEntry entry;
        entry.id = id;
        entry.family = spec->family;
        entry.description = "R292 runtime codec lane";
        entry.lossless_control = false;
        entry.synthetic_baseline = true;
        const uint32_t page_tokens = cfg.tokens_per_page;
        entry.callback = [id, page_tokens](const float * k, const float * v,
                                           uint32_t t, uint32_t d) {
            return codec_lane_callback(id, page_tokens, k, v, t, d);
        };
        (void)registry.add(entry);
        eval_ids.push_back(id);
    }
    eval_ids.push_back("identity_fp32");

    std::vector<kvap::KvPolicyUnitMetrics> table;
    table.reserve(size_t(shape.layers) * shape.heads);
    for (uint32_t layer = 0; layer < shape.layers; ++layer) {
        for (uint32_t head = 0; head < shape.heads; ++head) {
            kvae::AttentionEvalRequest req;
            req.input = extract_head(resolved, layer, head);
            req.codec_ids = eval_ids;
            req.config.top_k = std::min(cfg.top_k, shape.tokens);
            req.config.control_id = "identity_fp32";
            req.config.require_lossless_control = true;
            req.config.proxy_logits = 8;
            const kvae::AttentionEvalReport report =
                kvae::evaluate_attention_compression(req, registry);
            if (!report.status.ok()) {
                plan.status = status_from_kvap(
                    report.status.code == kvae::StatusCode::NoData
                        ? kvap::KvApStatus::NoData
                        : kvap::KvApStatus::Rejected,
                    "unit-eval:" + report.status.reason);
                seal_plan(plan);
                return plan;
            }
            kvap::KvPolicyUnitMetrics unit;
            unit.id = kvap::KvPolicyUnitId{layer, head};
            bool any = false;
            bool raw_set = false;
            for (const kvae::CodecEvalRow & row : report.rows) {
                if (requested.count(row.codec_id) == 0) continue;
                const CodecSpec * spec = find_codec(row.codec_id);
                if (spec == nullptr) continue;
                kvap::KvPolicyCandidateMetrics c;
                c.codec_id = row.codec_id;
                c.family = row.family.empty() ? spec->family : row.family;
                c.nominal_bits = spec->nominal_bits;
                c.lossless = row.is_control || spec->lossless;
                if (row.status.ok() && row.metrics.defined) {
                    c.status = kvap::KvApStatus::Ok;
                    c.encoded_bytes = row.metrics.encoded_bytes;
                    c.raw_bytes = row.metrics.raw_bytes;
                    if (row.codec_id == "identity_fp32") {
                        // Built-in R240 lossless control reports raw codec
                        // bytes; the runtime stores it inside KVG1 pages.
                        const uint64_t pages = shape.tokens / cfg.tokens_per_page;
                        c.encoded_bytes =
                            c.raw_bytes +
                            pages * guard_page_overhead_bytes(
                                        row.codec_id, cfg.tokens_per_page,
                                        shape.dim);
                    }
                    c.compression_ratio =
                        c.encoded_bytes > 0
                            ? double(c.raw_bytes) / double(c.encoded_bytes)
                            : 0.0;
                    c.softmax_kl = row.metrics.softmax_kl;
                    c.output_relative_error = row.metrics.output_relative_error;
                    c.logits_relative_error = row.metrics.logits_relative_error;
                    c.topk_overlap = row.metrics.topk_overlap;
                    c.topk_retention = row.metrics.topk_retention;
                    c.key_relative_frobenius = row.metrics.key_relative_frobenius;
                    c.value_relative_frobenius = row.metrics.value_relative_frobenius;
                    c.metrics_sha256 = row.metrics_sha256;
                    any = true;
                    if (!raw_set && row.metrics.raw_bytes > 0) {
                        unit.raw_bytes = row.metrics.raw_bytes;
                        raw_set = true;
                    }
                } else {
                    c.status = row.status.code == kvae::StatusCode::NoData
                                   ? kvap::KvApStatus::NoData
                                   : kvap::KvApStatus::Rejected;
                    c.status_reason = row.status.reason;
                    if (!raw_set && row.metrics.raw_bytes > 0) {
                        unit.raw_bytes = row.metrics.raw_bytes;
                        raw_set = true;
                    }
                }
                unit.candidates.push_back(std::move(c));
            }
            if (!any) {
                plan.status = make_nodata("no-observed-candidates");
                seal_plan(plan);
                return plan;
            }
            if (unit.raw_bytes == 0) {
                unit.raw_bytes = uint64_t(shape.tokens) * shape.dim * 8u;
            }
            table.push_back(std::move(unit));
        }
    }

    kvap::KvPolicyConfig pcfg = cfg.policy;
    pcfg.top_k = cfg.top_k;
    const kvap::KvPolicyPlan pplan =
        kvap::kv_policy_plan_units(table, shape.layers, shape.heads,
                                   cfg.constraints, pcfg);
    plan.status = status_from_kvap(pplan.status, pplan.status_reason);
    plan.allocator = pplan.allocator;
    plan.raw_bytes = pplan.raw_bytes;
    plan.budget_bytes = pplan.budget_bytes;
    plan.planned_bytes = pplan.planned_bytes;
    plan.byte_ratio = pplan.byte_ratio;
    plan.target_ratio = pplan.target_ratio;
    plan.budget_satisfied = pplan.budget_satisfied;
    plan.symmetric_table = pplan.symmetric_table;
    plan.degraded_to_uniform = pplan.degraded_to_uniform;
    plan.mean_error = pplan.mean_error;
    plan.mean_softmax_kl = pplan.mean_softmax_kl;
    plan.mean_output_relative_error = pplan.mean_output_relative_error;
    plan.mean_topk_retention = pplan.mean_topk_retention;
    plan.planner_plan_sha256 = pplan.plan_sha256;
    plan.planner_receipt_sha256 = pplan.receipt_sha256;
    plan.tokens_per_page = cfg.tokens_per_page;
    plan.top_k = cfg.top_k;

    if (pplan.status != kvap::KvApStatus::Ok) {
        plan.informative = false;
        plan.win_claimed = false;
        seal_plan(plan);
        return plan;
    }

    for (const kvap::KvPolicyAssignment & a : pplan.assignments) {
        RuntimeUnitAssignment r;
        r.id = a.id;
        r.codec_id = a.codec_id;
        r.family = a.family;
        r.lossless = a.lossless;
        r.pinned_lossless = a.pinned_lossless;
        r.attention_critical = unit_in_list(cfg.attention_critical, a.id);
        r.encoded_bytes = a.encoded_bytes;
        r.raw_bytes = a.raw_bytes;
        r.error = a.error;
        r.softmax_kl = a.softmax_kl;
        r.output_relative_error = a.output_relative_error;
        r.topk_retention = a.topk_retention;
        if (r.pinned_lossless) ++plan.pinned_lossless_units;
        if (r.attention_critical) ++plan.attention_critical_units;
        plan.assignments.push_back(std::move(r));
    }

    std::vector<RuntimeControl> controls;
    for (const kvap::KvPolicyControl & c : pplan.controls) {
        RuntimeControl rc;
        rc.id = c.id;
        rc.status = status_from_kvap(c.status, c.status_reason);
        rc.bytes = c.bytes;
        rc.under_budget = c.under_budget;
        rc.error = c.error;
        rc.softmax_kl = c.softmax_kl;
        rc.output_relative_error = c.output_relative_error;
        rc.topk_retention = c.topk_retention;
        rc.codec_per_unit = c.codec_per_unit;
        controls.push_back(std::move(rc));
    }
    add_family_controls(controls, table, cfg, pplan.budget_bytes);
    sort_controls(controls);
    plan.controls = std::move(controls);

    bool informative = pplan.informative && !pplan.degraded_to_uniform;
    for (const RuntimeControl & c : plan.controls) {
        if (!c.status.ok() || !c.under_budget) continue;
        if (!(pplan.mean_error + pcfg.epsilon < c.error)) {
            informative = false;
        }
    }
    if (plan.controls.empty()) informative = false;
    plan.informative = informative;
    plan.win_claimed = informative;
    seal_plan(plan);
    return plan;
}

std::string plan_canonical_json(const RuntimePlan & plan) {
    std::string s;
    s += "{\"arch\":\"R292-kv-attention-runtime\"";
    s += ",\"allocator\":" + jstr(plan.allocator);
    s += ",\"status\":" + ju32(uint32_t(plan.status.code));
    s += ",\"reason\":" + jstr(plan.status.reason);
    s += ",\"token\":" + jstr(status_token(plan.status.code, plan.status.reason));
    s += ",\"fixture_label\":" + jstr(plan.fixture_label);
    s += ",\"data_provenance\":" + jstr(plan.data_provenance);
    s += ",\"query_provenance\":" + jstr(plan.query_provenance);
    s += ",\"layers\":" + ju32(plan.layers);
    s += ",\"heads\":" + ju32(plan.heads);
    s += ",\"units\":" + ju32(plan.units);
    s += ",\"tokens_per_page\":" + ju32(plan.tokens_per_page);
    s += ",\"top_k\":" + ju32(plan.top_k);
    s += ",\"raw_bytes\":" + ju64(plan.raw_bytes);
    s += ",\"budget_bytes\":" + ju64(plan.budget_bytes);
    s += ",\"planned_bytes\":" + ju64(plan.planned_bytes);
    s += ",\"byte_ratio\":" + jdouble(plan.byte_ratio);
    s += ",\"target_ratio\":" + jdouble(plan.target_ratio);
    s += ",\"budget_satisfied\":" + jbool(plan.budget_satisfied);
    s += ",\"symmetric_table\":" + jbool(plan.symmetric_table);
    s += ",\"degraded_to_uniform\":" + jbool(plan.degraded_to_uniform);
    s += ",\"informative\":" + jbool(plan.informative);
    s += ",\"win_claimed\":" + jbool(plan.win_claimed);
    s += ",\"deletion_free\":" + jbool(plan.deletion_free);
    s += ",\"pinned_lossless_units\":" + ju32(plan.pinned_lossless_units);
    s += ",\"attention_critical_units\":" + ju32(plan.attention_critical_units);
    s += ",\"mean_error\":" + jdouble(plan.mean_error);
    s += ",\"mean_softmax_kl\":" + jdouble(plan.mean_softmax_kl);
    s += ",\"mean_output_relative_error\":" + jdouble(plan.mean_output_relative_error);
    s += ",\"mean_topk_retention\":" + jdouble(plan.mean_topk_retention);
    s += ",\"planner_plan_sha256\":" + jstr(plan.planner_plan_sha256);
    s += ",\"planner_receipt_sha256\":" + jstr(plan.planner_receipt_sha256);
    s += ",\"assignments\":[";
    for (size_t i = 0; i < plan.assignments.size(); ++i) {
        const RuntimeUnitAssignment & a = plan.assignments[i];
        if (i) s += ",";
        s += "{\"layer\":" + ju32(a.id.layer);
        s += ",\"head\":" + ju32(a.id.head);
        s += ",\"codec_id\":" + jstr(a.codec_id);
        s += ",\"family\":" + jstr(a.family);
        s += ",\"lossless\":" + jbool(a.lossless);
        s += ",\"pinned_lossless\":" + jbool(a.pinned_lossless);
        s += ",\"attention_critical\":" + jbool(a.attention_critical);
        s += ",\"encoded_bytes\":" + ju64(a.encoded_bytes);
        s += ",\"raw_bytes\":" + ju64(a.raw_bytes);
        s += ",\"error\":" + jdouble(a.error);
        s += ",\"softmax_kl\":" + jdouble(a.softmax_kl);
        s += ",\"output_relative_error\":" + jdouble(a.output_relative_error);
        s += ",\"topk_retention\":" + jdouble(a.topk_retention);
        s += "}";
    }
    s += "],\"controls\":[";
    for (size_t i = 0; i < plan.controls.size(); ++i) {
        const RuntimeControl & c = plan.controls[i];
        if (i) s += ",";
        s += "{\"id\":" + jstr(c.id);
        s += ",\"status\":" + ju32(uint32_t(c.status.code));
        s += ",\"reason\":" + jstr(c.status.reason);
        s += ",\"bytes\":" + ju64(c.bytes);
        s += ",\"under_budget\":" + jbool(c.under_budget);
        s += ",\"error\":" + jdouble(c.error);
        s += ",\"softmax_kl\":" + jdouble(c.softmax_kl);
        s += ",\"output_relative_error\":" + jdouble(c.output_relative_error);
        s += ",\"topk_retention\":" + jdouble(c.topk_retention);
        s += ",\"codec_per_unit\":[";
        for (size_t j = 0; j < c.codec_per_unit.size(); ++j) {
            if (j) s += ",";
            s += jstr(c.codec_per_unit[j]);
        }
        s += "]}";
    }
    s += "]}";
    return s;
}

std::string sha256_hex(const std::string & bytes) {
    return kvae::sha256_hex(bytes);
}

std::string plan_sha256(const RuntimePlan & plan) {
    return sha256_hex(plan_canonical_json(plan));
}

std::string plan_receipt_json(const RuntimePlan & plan) {
    return plan_receipt_json_for(plan, plan_sha256(plan));
}

std::string plan_receipt_sha256(const RuntimePlan & plan) {
    return sha256_hex(plan_receipt_json(plan));
}

bool verify_plan_receipt(const RuntimePlan & plan) {
    const std::string canonical = plan_canonical_json(plan);
    if (canonical != plan.plan_canonical_json) return false;
    if (sha256_hex(canonical) != plan.plan_sha256) return false;
    const std::string receipt = plan_receipt_json_for(plan, plan.plan_sha256);
    if (receipt != plan.receipt_json) return false;
    if (sha256_hex(receipt) != plan.receipt_sha256) return false;
    return true;
}

StatusCode plan_integrity_status(const RuntimePlan & plan, std::string * reason) {
    if (verify_plan_receipt(plan)) {
        if (reason != nullptr) *reason = "OK";
        return StatusCode::Ok;
    }
    if (reason != nullptr) *reason = "tampered-receipt";
    return StatusCode::NoData;
}

// -----------------------------------------------------------------------------
// Runtime cache implementation
// -----------------------------------------------------------------------------

struct AttentionKvRuntime::Impl {
    struct ColdKey {
        std::string tenant;
        std::string session;
        PageKey key;
        bool operator<(const ColdKey & o) const noexcept {
            return std::tie(tenant, session, key) <
                   std::tie(o.tenant, o.session, o.key);
        }
    };

    struct ColdEntry {
        kvguard::OwnerKey owner;
        uint64_t session_tag = 0;
        uint64_t rights = 0;
        PageKey key;
        std::string codec_id;
        bool lossless = false;
        uint32_t tokens = 0;
        uint32_t dim = 0;
        uint64_t raw_bytes = 0;
        uint64_t codec_wire_bytes = 0;
        uint64_t envelope_bytes = 0;
        double rel_error = 0.0;
        uint64_t paged_page_id = 0;
        uint64_t generation = 1;
        uint64_t nonce = 0;
        uint64_t checksum = 0;
        std::string envelope_sha256;
        std::vector<uint8_t> envelope;
        bool pin_requested = false;
        bool critical_requested = false;
        bool prefetched = false;
    };

    RuntimeConfig cfg;
    uint32_t layers = 0;
    uint32_t heads = 0;
    uint32_t tokens = 0;
    uint32_t dim = 0;
    uint32_t tokens_per_page = 0;
    uint32_t pages_per_unit = 0;
    bool is_closed = false;

    std::unique_ptr<kvguard::KvCodecGuard> ingest_guard;
    std::unique_ptr<kvguard::KvCodecGuard> read_guard;
    std::unique_ptr<kvpaged::PagedCompressedKv> paged;

    std::map<ColdKey, ColdEntry> cold;
    mutable RuntimeMetrics metrics;
    mutable std::map<std::string, TenantMetrics> tenants;
    uint64_t cold_envelope_bytes = 0;
    uint64_t nonce_seq = 0;
    uint64_t paged_page_seq = 0;

    Impl() = default;

    static uint64_t session_tag_for(const std::string & session) {
        return kvguard::fnv1a64(session.data(), session.size());
    }

    ColdKey key_of(const AccessContext & access, const PageKey & key) const {
        return ColdKey{access.owner.tenant, access.owner.session, key};
    }

    uint64_t page_elements() const {
        return uint64_t(tokens_per_page) * uint64_t(dim) * 2u;
    }

    Status check_access(const AccessContext & access) const {
        std::string why;
        if (!kvguard::validate_owner_key(access.owner, &why)) {
            return make_rejected("invalid-owner:" + strip_reason_prefix(why));
        }
        if ((access.rights & ~kvguard::kRightsKnownMask) != 0) {
            return make_rejected("rights-denied:unknown-right");
        }
        const uint64_t req = kvguard::kRightRead | kvguard::kRightDecode;
        if ((access.rights & req) != req) {
            return make_rejected("rights-denied:insufficient");
        }
        return make_ok();
    }

    Status check_key(const PageKey & key) const {
        if (key.layer >= layers || key.head >= heads || key.page >= pages_per_unit) {
            return make_rejected("invalid-argument:key-out-of-range");
        }
        return make_ok();
    }

    Status check_entry_access(const ColdEntry & e,
                              const AccessContext & access) const {
        if (!(e.owner == access.owner)) {
            return make_rejected("ownership-denied");
        }
        if ((e.rights & ~access.rights) != 0) {
            return make_rejected("rights-denied:record");
        }
        return make_ok();
    }

    Status map_paged_status(const kvpaged::Status & st) const {
        if (st.ok()) return make_ok();
        return status_from_token(st.reason);
    }

    kvpaged::AccessContext paged_access(const ColdEntry & e) const {
        kvpaged::AccessContext pa;
        pa.owner = e.owner;
        pa.rights = e.rights;
        return pa;
    }

    void touch_tenant_store(const std::string & tenant, bool ok, uint64_t raw,
                            uint64_t envelope) {
        TenantMetrics & t = tenants[tenant];
        t.tenant = tenant;
        if (ok) {
            ++t.stores;
            t.raw_bytes += raw;
            t.compressed_cold_bytes += envelope;
        } else {
            ++t.errors;
        }
    }

    void fail_tamper(const std::string & why, const std::string & tenant,
                     bool guard_rejected) {
        ++metrics.decompress_failures;
        ++metrics.tamper_detections;
        if (guard_rejected) ++metrics.guard_rejections;
        if (!tenant.empty()) ++tenants[tenant].errors;
        (void)why;
    }

    Status split_page_to_keys_values(const std::vector<float> & page,
                                     std::vector<float> & keys,
                                     std::vector<float> & values) const {
        const size_t n = size_t(tokens_per_page) * dim;
        if (page.size() != n * 2u) return make_rejected("internal-page-size");
        keys.resize(n);
        values.resize(n);
        for (uint32_t t = 0; t < tokens_per_page; ++t) {
            const size_t row = size_t(t) * 2u * dim;
            for (uint32_t d = 0; d < dim; ++d) {
                keys[size_t(t) * dim + d] = page[row + d];
                values[size_t(t) * dim + d] = page[row + dim + d];
            }
        }
        return make_ok();
    }

    std::vector<float> assemble_page(const std::vector<float> & keys,
                                     const std::vector<float> & values) const {
        const size_t n = size_t(tokens_per_page) * dim;
        std::vector<float> page(n * 2u, 0.0f);
        for (uint32_t t = 0; t < tokens_per_page; ++t) {
            const size_t row = size_t(t) * 2u * dim;
            for (uint32_t d = 0; d < dim; ++d) {
                page[row + d] = keys[size_t(t) * dim + d];
                page[row + dim + d] = values[size_t(t) * dim + d];
            }
        }
        return page;
    }

    Status paged_store_page(ColdEntry & e, const std::vector<float> & page,
                            bool replace) {
        const kvpaged::AccessContext pa = paged_access(e);
        kvpaged::PageInfo before;
        const kvpaged::Status before_st =
            paged->page_info(pa, e.paged_page_id, before);
        const bool was_pinned = before_st.ok() && before.pin_count > 0;
        const bool was_critical = before_st.ok() && before.attention_critical;
        const kvpaged::StoreResult sr =
            paged->store_page_with_codec(pa, e.paged_page_id, page.data(),
                                         kvpaged::PageCodec::RawF32, false,
                                         replace);
        if (!sr.status.ok()) return map_paged_status(sr.status);
        if (e.critical_requested && !was_critical) {
            const kvpaged::Status cs =
                paged->set_attention_critical(pa, e.paged_page_id, true);
            if (!cs.ok()) return map_paged_status(cs);
            ++metrics.attention_critical_protections;
        }
        if (e.pin_requested && !was_pinned) {
            const kvpaged::Status ps = paged->pin_page(pa, e.paged_page_id);
            if (!ps.ok()) return map_paged_status(ps);
        }
        return make_ok();
    }

    Status warm_entry(const AccessContext & access, ColdEntry & e,
                      std::vector<float> & page_out) {
        (void)access;
        ++metrics.decompress_calls;
        const std::string tenant = e.owner.tenant;
        if (e.envelope.size() != e.envelope_bytes) {
            fail_tamper("record-length", tenant, false);
            return make_rejected("tamper-detected:record-length");
        }
        const uint64_t csum = kvguard::fnv1a64(e.envelope.data(), e.envelope.size());
        if (csum != e.checksum) {
            fail_tamper("record-checksum", tenant, false);
            return make_rejected("tamper-detected:record-checksum");
        }
        const std::string sha = kvguard::sha256_hex(e.envelope.data(), e.envelope.size());
        if (sha != e.envelope_sha256) {
            fail_tamper("record-sha", tenant, false);
            return make_rejected("tamper-detected:record-sha");
        }
        kvguard::GuardContext ctx;
        ctx.owner = e.owner;
        ctx.session_id = e.session_tag;
        ctx.granted_rights = e.rights;
        const kvguard::GuardResult gr = read_guard->inspect(e.envelope, ctx);
        if (!gr.ok()) {
            const bool integ = guard_integrity_code(gr.code);
            fail_tamper(guard_reason(gr), tenant, true);
            if (gr.code == kvguard::GuardCode::ChecksumMismatch ||
                gr.code == kvguard::GuardCode::ShaMismatch ||
                gr.code == kvguard::GuardCode::NonCanonical ||
                gr.code == kvguard::GuardCode::BadMagic ||
                gr.code == kvguard::GuardCode::UnsupportedVersion ||
                gr.code == kvguard::GuardCode::Truncated ||
                gr.code == kvguard::GuardCode::TrailingBytes) {
                return make_rejected("tamper-detected:" + guard_reason(gr));
            }
            if (integ) return make_rejected("guard-rejected:" + guard_reason(gr));
            return map_guard_failure(gr);
        }
        if (gr.codec_id != e.codec_id || gr.block_count != 1 ||
            gr.output_dim != 2u * dim || gr.payload_bytes != gr.blocks[0].encoded_len ||
            gr.output_bytes != e.raw_bytes ||
            gr.blocks[0].raw_len != e.raw_bytes ||
            gr.blocks[0].payload.size() != gr.blocks[0].encoded_len) {
            fail_tamper("guard-metadata", tenant, true);
            return make_rejected("tamper-detected:guard-metadata");
        }
        if (gr.max_relative_error > cfg.max_relative_error + 1e-12) {
            ++metrics.decompress_failures;
            ++tenants[tenant].errors;
            return make_rejected("error-budget-exceeded");
        }
        const std::vector<uint8_t> & payload = gr.blocks[0].payload;
        if (payload.size() < 8) {
            fail_tamper("payload-frame", tenant, true);
            return make_rejected("tamper-detected:payload-frame");
        }
        const uint32_t klen = read_u32_le(payload.data());
        const uint32_t vlen = read_u32_le(payload.data() + 4);
        if (uint64_t(klen) + uint64_t(vlen) + 8u != uint64_t(payload.size()) ||
            klen == 0 || vlen == 0) {
            fail_tamper("payload-frame", tenant, true);
            return make_rejected("tamper-detected:payload-frame");
        }
        const CodecSpec * spec = find_codec(e.codec_id);
        if (spec == nullptr) {
            ++metrics.decompress_failures;
            ++tenants[tenant].errors;
            return make_nodata("unknown-codec");
        }
        std::vector<float> kdec;
        std::vector<float> vdec;
        Status st = decode_matrix_internal(
            *spec, payload.data() + 8, klen, tokens_per_page, dim, kdec);
        if (!st.ok()) {
            ++metrics.decompress_failures;
            ++tenants[tenant].errors;
            return make_rejected("codec-decode-failed:" + st.reason);
        }
        st = decode_matrix_internal(
            *spec, payload.data() + 8 + klen, vlen, tokens_per_page, dim, vdec);
        if (!st.ok()) {
            ++metrics.decompress_failures;
            ++tenants[tenant].errors;
            return make_rejected("codec-decode-failed:" + st.reason);
        }
        page_out = assemble_page(kdec, vdec);
        if (page_out.size() != page_elements() || !all_finite(page_out)) {
            ++metrics.decompress_failures;
            ++tenants[tenant].errors;
            return make_rejected("codec-decode-failed:page-shape");
        }
        const bool paged_has = paged->contains(paged_access(e), e.paged_page_id);
        st = paged_store_page(e, page_out, paged_has);
        if (!st.ok()) {
            ++metrics.decompress_failures;
            ++tenants[tenant].errors;
            return st;
        }
        uint64_t ticks = kGuardTicks + kFaultBaseTicks +
                         1u + ((uint64_t(payload.size()) + 1023u) / 1024u) *
                                  kDecodeTicksPerKib;
        metrics.modeled_ticks += ticks;
        return make_ok();
    }

    void refresh_metrics() const {
        uint64_t raw = 0;
        uint64_t wire = 0;
        uint64_t env = 0;
        for (const auto & kv : cold) {
            raw += kv.second.raw_bytes;
            wire += kv.second.codec_wire_bytes;
            env += kv.second.envelope_bytes;
        }
        const kvpaged::Metrics & pm = paged ? paged->metrics() : kvpaged::Metrics{};
        metrics.pages_live = cold.size();
        metrics.raw_bytes = raw;
        metrics.codec_wire_bytes = wire;
        metrics.compressed_cold_bytes = env;
        metrics.hot_pages = pm.hot_pages;
        metrics.hot_bytes = pm.hot_bytes;
        metrics.peak_hot_bytes = pm.peak_hot_bytes;
        metrics.hot_insertions = pm.hot_insertions;
        metrics.evictions = pm.evictions;
        metrics.pinned_protections = pm.pinned_protections;
        metrics.decoded_backing_bytes = pm.cold_wire_bytes;
        metrics.cold_compression_ratio =
            env > 0 ? double(raw) / double(env) : 0.0;

        for (auto & kv : tenants) {
            TenantMetrics & t = kv.second;
            t.pages = 0;
            t.raw_bytes = 0;
            t.compressed_cold_bytes = 0;
            t.stores = 0;
        }
        for (const auto & kv : cold) {
            TenantMetrics & t = tenants[kv.first.tenant];
            t.tenant = kv.first.tenant;
            ++t.pages;
            t.raw_bytes += kv.second.raw_bytes;
            t.compressed_cold_bytes += kv.second.envelope_bytes;
            ++t.stores;
        }
    }

    std::string metrics_json() const {
        refresh_metrics();
        std::string s;
        s += "{\"stores\":" + ju64(metrics.stores);
        s += ",\"store_rejections\":" + ju64(metrics.store_rejections);
        s += ",\"replacements\":" + ju64(metrics.replacements);
        s += ",\"requests\":" + ju64(metrics.requests);
        s += ",\"hits\":" + ju64(metrics.hits);
        s += ",\"misses\":" + ju64(metrics.misses);
        s += ",\"hot_faults\":" + ju64(metrics.hot_faults);
        s += ",\"evictions\":" + ju64(metrics.evictions);
        s += ",\"pinned_protections\":" + ju64(metrics.pinned_protections);
        s += ",\"attention_critical_protections\":" +
             ju64(metrics.attention_critical_protections);
        s += ",\"decompress_calls\":" + ju64(metrics.decompress_calls);
        s += ",\"decompress_failures\":" + ju64(metrics.decompress_failures);
        s += ",\"guard_rejections\":" + ju64(metrics.guard_rejections);
        s += ",\"tamper_detections\":" + ju64(metrics.tamper_detections);
        s += ",\"prefetch_requests\":" + ju64(metrics.prefetch_requests);
        s += ",\"prefetch_fills\":" + ju64(metrics.prefetch_fills);
        s += ",\"prefetch_used\":" + ju64(metrics.prefetch_used);
        s += ",\"prefetch_wasted\":" + ju64(metrics.prefetch_wasted);
        s += ",\"pages_live\":" + ju64(metrics.pages_live);
        s += ",\"hot_pages\":" + ju64(metrics.hot_pages);
        s += ",\"hot_bytes\":" + ju64(metrics.hot_bytes);
        s += ",\"peak_hot_bytes\":" + ju64(metrics.peak_hot_bytes);
        s += ",\"raw_bytes\":" + ju64(metrics.raw_bytes);
        s += ",\"codec_wire_bytes\":" + ju64(metrics.codec_wire_bytes);
        s += ",\"compressed_cold_bytes\":" + ju64(metrics.compressed_cold_bytes);
        s += ",\"decoded_backing_bytes\":" + ju64(metrics.decoded_backing_bytes);
        s += ",\"cold_compression_ratio\":" + jdouble(metrics.cold_compression_ratio);
        s += ",\"modeled_ticks\":" + ju64(metrics.modeled_ticks);
        s += ",\"deletion_free\":" + jbool(true);
        s += "}";
        return s;
    }
};

AttentionKvRuntime::AttentionKvRuntime() : impl_(new Impl()) {}
AttentionKvRuntime::~AttentionKvRuntime() = default;

CreateResult AttentionKvRuntime::create(const RuntimeConfig & config,
                                        uint32_t layers_in, uint32_t heads_in,
                                        uint32_t tokens_in, uint32_t dim_in) {
    CreateResult res;
    std::string why;
    if (validate_config(config, &why) != StatusCode::Ok) {
        res.status = make_rejected(why);
        return res;
    }
    if (layers_in == 0 || heads_in == 0 || tokens_in == 0 || dim_in == 0) {
        res.status = make_nodata("empty-shape");
        return res;
    }
    if (tokens_in % config.tokens_per_page != 0) {
        res.status = make_rejected("page-shape");
        return res;
    }
    const uint64_t page_elements =
        uint64_t(config.tokens_per_page) * uint64_t(dim_in) * 2u;
    if (page_elements == 0 || page_elements > config.max_page_elements ||
        page_elements > std::numeric_limits<uint32_t>::max() / 4u) {
        res.status = make_rejected("page-too-large");
        return res;
    }
    const uint64_t page_bytes = page_elements * sizeof(float);
    if (page_bytes > config.max_hot_bytes) {
        res.status = make_rejected("hot-bytes-too-small");
        return res;
    }
    const uint64_t paged_env_cap =
        std::max<uint64_t>(config.max_envelope_bytes,
                           page_bytes + 4096u);
    const uint64_t paged_out_cap =
        std::max<uint64_t>(config.max_envelope_bytes, page_bytes);

    std::vector<std::string> allowed;
    for (const CodecSpec & spec : codec_catalog()) {
        if (config.codec_ids.empty() || codec_id_allowed(config, spec.id)) {
            allowed.push_back(spec.id);
        }
    }
    for (const CodecSpec & spec : kvmp_v2_codec_catalog()) {
        if (config.codec_ids.empty() || codec_id_allowed(config, spec.id)) {
            allowed.push_back(spec.id);
        }
    }
    if (allowed.empty()) {
        res.status = make_rejected("unknown-codec");
        return res;
    }

    std::unique_ptr<Impl> impl(new Impl());
    impl->cfg = config;
    impl->layers = layers_in;
    impl->heads = heads_in;
    impl->tokens = tokens_in;
    impl->dim = dim_in;
    impl->tokens_per_page = config.tokens_per_page;
    impl->pages_per_unit = tokens_in / config.tokens_per_page;

    kvguard::GuardPolicy ingest_policy;
    ingest_policy.limits.max_envelope_bytes = paged_env_cap;
    ingest_policy.limits.max_output_bytes = paged_out_cap;
    ingest_policy.limits.max_expansion_ratio = 1024;
    ingest_policy.limits.max_output_dim = std::max<uint64_t>(2u * dim_in, 1u);
    ingest_policy.limits.max_output_count = std::max<uint64_t>(2u * dim_in, 1u);
    ingest_policy.limits.max_blocks = 1;
    ingest_policy.limits.max_relative_error = config.max_relative_error;
    ingest_policy.allowed_codecs = allowed;
    ingest_policy.required_rights = kvguard::kRightRead | kvguard::kRightDecode;
    ingest_policy.require_owner_match = true;
    ingest_policy.enforce_replay = true;
    ingest_policy.enforce_duplicate = true;

    kvguard::GuardPolicy read_policy = ingest_policy;
    read_policy.enforce_replay = false;
    read_policy.enforce_duplicate = false;
    impl->ingest_guard.reset(new kvguard::KvCodecGuard(ingest_policy));
    impl->read_guard.reset(new kvguard::KvCodecGuard(read_policy));

    kvpaged::Config pc;
    pc.tokens_per_page = config.tokens_per_page;
    pc.dim = 2u * dim_in;
    pc.hot_capacity_pages = config.hot_capacity_pages;
    pc.max_hot_bytes = config.max_hot_bytes;
    pc.max_pages = config.max_pages;
    pc.max_cold_bytes = config.max_cold_bytes;
    pc.max_page_elements = static_cast<uint32_t>(std::min<uint64_t>(
        config.max_page_elements, kvpaged::kMaxPageElementsHard));
    pc.lookahead_pages = config.lookahead_pages;
    pc.allow_stale_recompute = false;
    pc.verify_sha_on_fault = true;
    pc.enforce_error_budget = true;
    pc.max_event_log = 256;
    pc.codec.codec = kvpaged::PageCodec::RawF32;
    pc.codec.max_rel_error = 0.0;
    pc.codec.force_lossless = true;
    pc.codec.allow_lossless_fallback = true;
    pc.guard = kvpaged::default_guard_policy();
    pc.guard.allowed_codecs = {
        kvpaged::page_codec_id(kvpaged::PageCodec::RawF32)};
    pc.guard.limits.max_envelope_bytes = paged_env_cap;
    pc.guard.limits.max_output_bytes = paged_out_cap;
    pc.guard.limits.max_output_dim = std::max<uint64_t>(2u * dim_in, 1u);
    pc.guard.limits.max_output_count = std::max<uint64_t>(2u * dim_in, 1u);
    pc.guard.limits.max_relative_error = config.max_relative_error;
    pc.guard.required_rights = kvguard::kRightRead | kvguard::kRightDecode;
    auto paged_created = kvpaged::PagedCompressedKv::create(pc);
    if (!paged_created.status.ok()) {
        const std::string ps = paged_created.status.reason;
        res.status = make_rejected("paged-config:" + strip_reason_prefix(ps));
        return res;
    }
    impl->paged = std::move(paged_created.manager);
    res.runtime.reset(new AttentionKvRuntime());
    res.runtime->impl_ = std::move(impl);
    res.status = make_ok();
    return res;
}

const RuntimeConfig & AttentionKvRuntime::config() const { return impl_->cfg; }
uint32_t AttentionKvRuntime::layers() const { return impl_->layers; }
uint32_t AttentionKvRuntime::heads() const { return impl_->heads; }
uint32_t AttentionKvRuntime::tokens() const { return impl_->tokens; }
uint32_t AttentionKvRuntime::dim() const { return impl_->dim; }
uint32_t AttentionKvRuntime::tokens_per_page() const {
    return impl_->tokens_per_page;
}
uint32_t AttentionKvRuntime::pages_per_unit() const {
    return impl_->pages_per_unit;
}

StoreResult AttentionKvRuntime::store_page(
        const AccessContext & access, const PageKey & key,
        const std::vector<float> & keys, const std::vector<float> & values,
        const std::string & codec_id, bool pin, bool attention_critical,
        bool replace) {
    Impl & im = *impl_;
    StoreResult out;
    auto reject = [&](const Status & st) {
        ++im.metrics.store_rejections;
        if (st.reason.rfind("duplicate", 0) == 0) ++im.metrics.duplicate_rejections;
        ++im.tenants[access.owner.tenant].errors;
        out.status = st;
        return out;
    };
    if (im.is_closed) return reject(make_rejected("closed"));
    Status st = im.check_access(access);
    if (!st.ok()) return reject(st);
    st = im.check_key(key);
    if (!st.ok()) return reject(st);
    if (find_codec(codec_id) == nullptr || !codec_id_allowed(im.cfg, codec_id)) {
        return reject(make_rejected("codec-not-allowed"));
    }
    const size_t n = size_t(im.tokens_per_page) * im.dim;
    if (keys.size() != n || values.size() != n) {
        return reject(make_nodata("invalid-argument:page-values"));
    }
    if (!all_finite(keys) || !all_finite(values)) {
        return reject(make_rejected("non-finite-input"));
    }
    const CodecSpec * spec = find_codec(codec_id);

    std::vector<uint8_t> wk;
    std::vector<uint8_t> wv;
    bool lossless = false;
    st = encode_matrix_internal(*spec, keys.data(), im.tokens_per_page, im.dim,
                                wk, &lossless);
    if (!st.ok()) return reject(st);
    bool vl = false;
    st = encode_matrix_internal(*spec, values.data(), im.tokens_per_page, im.dim,
                                wv, &vl);
    if (!st.ok()) return reject(st);
    std::vector<float> kdec;
    std::vector<float> vdec;
    st = decode_matrix_internal(*spec, wk.data(), wk.size(), im.tokens_per_page,
                                im.dim, kdec);
    if (!st.ok()) return reject(make_rejected("codec-decode-failed:" + st.reason));
    st = decode_matrix_internal(*spec, wv.data(), wv.size(), im.tokens_per_page,
                                im.dim, vdec);
    if (!st.ok()) return reject(make_rejected("codec-decode-failed:" + st.reason));

    std::vector<float> ref;
    ref.reserve(n * 2u);
    ref.insert(ref.end(), keys.begin(), keys.end());
    ref.insert(ref.end(), values.begin(), values.end());
    std::vector<float> got;
    got.reserve(n * 2u);
    got.insert(got.end(), kdec.begin(), kdec.end());
    got.insert(got.end(), vdec.begin(), vdec.end());
    const double rel = rel_frobenius(ref, got);
    if (!std::isfinite(rel)) return reject(make_rejected("codec-failed:error-measure"));
    if (rel > im.cfg.max_relative_error + 1e-12) {
        return reject(make_rejected("error-budget-exceeded"));
    }

    std::vector<uint8_t> payload;
    payload.reserve(8 + wk.size() + wv.size());
    append_u32_le(payload, static_cast<uint32_t>(wk.size()));
    append_u32_le(payload, static_cast<uint32_t>(wv.size()));
    payload.insert(payload.end(), wk.begin(), wk.end());
    payload.insert(payload.end(), wv.begin(), wv.end());

    const Impl::ColdKey ck = im.key_of(access, key);
    auto existing = im.cold.find(ck);
    const bool had_existing = existing != im.cold.end();
    if (had_existing) {
        st = im.check_entry_access(existing->second, access);
        if (!st.ok()) return reject(st);
        if (!replace) return reject(make_rejected("duplicate-page"));
    } else if (im.cold.size() >= im.cfg.max_pages) {
        return reject(make_rejected("bounds-exceeded:max-pages"));
    }

    const uint64_t raw_bytes = uint64_t(n) * 2u * sizeof(float);
    const uint64_t session_tag = Impl::session_tag_for(access.owner.session);
    const uint64_t nonce = ++im.nonce_seq;
    const uint64_t rights = access.rights & kvguard::kRightsKnownMask;

    kvguard::EnvelopeSpec es;
    es.codec_id = codec_id;
    es.config = "codec=" + codec_id + ";dim=" + std::to_string(2u * im.dim) +
                ";tokens=" + std::to_string(im.tokens_per_page);
    es.output_dim = 2u * im.dim;
    es.owner_tag_value = kvguard::owner_tag(access.owner);
    es.session_id = session_tag;
    es.nonce = nonce;
    es.rights = rights;
    kvguard::GuardBlockSpec bs;
    bs.payload = payload;
    bs.wire_raw_len = static_cast<uint32_t>(raw_bytes);
    bs.wire_enc_len = static_cast<uint32_t>(payload.size());
    bs.wire_dim = 2u * im.dim;
    bs.wire_relative_error = rel;
    es.blocks.push_back(std::move(bs));
    std::vector<uint8_t> envelope;
    std::string edetail;
    const kvguard::GuardCode ec = kvguard::build_envelope(es, envelope, &edetail);
    if (ec != kvguard::GuardCode::Ok) {
        return reject(make_rejected("envelope-build:" +
                                    strip_reason_prefix(kvguard::guard_code_reason(ec))));
    }
    if (envelope.size() > im.cfg.max_envelope_bytes) {
        return reject(make_rejected("bounds-exceeded:envelope"));
    }
    kvguard::GuardContext gctx;
    gctx.owner = access.owner;
    gctx.session_id = session_tag;
    gctx.granted_rights = rights;
    const kvguard::GuardResult gir = im.ingest_guard->inspect(envelope, gctx);
    if (!gir.ok()) return reject(map_guard_failure(gir));

    const uint64_t old_env_size = had_existing ? existing->second.envelope_bytes : 0;
    const uint64_t new_total = im.cold_envelope_bytes - old_env_size + envelope.size();
    if (new_total > im.cfg.max_cold_bytes) {
        return reject(make_rejected("cold-tier-full:bytes"));
    }

    Impl::ColdEntry e;
    e.owner = access.owner;
    e.session_tag = session_tag;
    e.rights = rights;
    e.key = key;
    e.codec_id = codec_id;
    e.lossless = lossless || vl;
    e.tokens = im.tokens_per_page;
    e.dim = im.dim;
    e.raw_bytes = raw_bytes;
    e.codec_wire_bytes = uint64_t(wk.size()) + uint64_t(wv.size());
    e.envelope_bytes = envelope.size();
    e.rel_error = rel;
    e.generation = had_existing ? existing->second.generation + 1u : 1u;
    e.paged_page_id = had_existing ? existing->second.paged_page_id
                                   : ++im.paged_page_seq;
    e.nonce = nonce;
    e.checksum = kvguard::fnv1a64(envelope.data(), envelope.size());
    e.envelope_sha256 = kvguard::sha256_hex(envelope.data(), envelope.size());
    e.envelope = std::move(envelope);
    e.pin_requested = (had_existing && existing->second.pin_requested) || pin;
    e.critical_requested =
        (had_existing && existing->second.critical_requested) || attention_critical;
    e.prefetched = false;

    const std::vector<float> page = im.assemble_page(kdec, vdec);
    if (had_existing) {
        const bool paged_has = im.paged->contains(im.paged_access(e), e.paged_page_id);
        if (paged_has) {
            st = im.paged_store_page(e, page, true);
            if (!st.ok()) return reject(st);
        }
        im.cold_envelope_bytes = new_total;
        existing->second = std::move(e);
        ++im.metrics.replacements;
    } else {
        if (e.pin_requested || e.critical_requested) {
            st = im.paged_store_page(e, page, false);
            if (!st.ok()) return reject(st);
        }
        im.cold_envelope_bytes = new_total;
        im.cold.emplace(ck, std::move(e));
    }
    ++im.metrics.stores;
    im.touch_tenant_store(access.owner.tenant, true, raw_bytes, envelope.size());
    const Impl::ColdEntry & stored = im.cold.find(ck)->second;
    out.status = make_ok();
    out.replaced = had_existing;
    out.codec_id = stored.codec_id;
    out.lossless = stored.lossless;
    out.tokens = stored.tokens;
    out.dim = stored.dim;
    out.raw_bytes = stored.raw_bytes;
    out.codec_wire_bytes = stored.codec_wire_bytes;
    out.envelope_bytes = stored.envelope_bytes;
    out.rel_error = stored.rel_error;
    out.envelope_sha256 = stored.envelope_sha256;
    out.paged_page_id = stored.paged_page_id;
    im.refresh_metrics();
    return out;
}

GetResult AttentionKvRuntime::get_page(const AccessContext & access,
                                       const PageKey & key) {
    Impl & im = *impl_;
    GetResult out;
    auto fail = [&](const Status & st) {
        out.status = st;
        return out;
    };
    if (im.is_closed) return fail(make_rejected("closed"));
    Status st = im.check_access(access);
    if (!st.ok()) {
        ++im.tenants[access.owner.tenant].errors;
        return fail(st);
    }
    st = im.check_key(key);
    if (!st.ok()) {
        ++im.tenants[access.owner.tenant].errors;
        return fail(st);
    }
    ++im.metrics.requests;
    ++im.tenants[access.owner.tenant].requests;
    auto it = im.cold.find(im.key_of(access, key));
    if (it == im.cold.end()) {
        ++im.metrics.misses;
        ++im.tenants[access.owner.tenant].misses;
        return fail(make_nodata("not-found:page"));
    }
    Impl::ColdEntry & e = it->second;
    st = im.check_entry_access(e, access);
    if (!st.ok()) {
        ++im.tenants[access.owner.tenant].errors;
        return fail(st);
    }
    const kvpaged::AccessContext pa = im.paged_access(e);
    kvpaged::GetResult gr = im.paged->get_page(pa, e.paged_page_id);
    if (gr.status.ok() && gr.hit) {
        ++im.metrics.hits;
        ++im.tenants[e.owner.tenant].hits;
        const bool was_prefetched = e.prefetched;
        if (was_prefetched) {
            e.prefetched = false;
            ++im.metrics.prefetch_used;
        }
        st = im.split_page_to_keys_values(gr.data, out.keys, out.values);
        if (!st.ok()) return fail(st);
        out.status = make_ok();
        out.hit = true;
        out.prefetched = was_prefetched;
        out.modeled_ticks = kHitTicks;
        out.tokens = im.tokens_per_page;
        out.dim = im.dim;
        im.metrics.modeled_ticks += kHitTicks;
        return out;
    }
    if (!gr.status.ok() &&
        gr.status.code == kvpaged::Code::Closed) {
        return fail(im.map_paged_status(gr.status));
    }
    // Hot miss (first touch or evicted decoded page): decompress authoritative
    // compressed cold record, then reinsert decoded page into the hot tier.
    ++im.metrics.misses;
    ++im.tenants[e.owner.tenant].misses;
    ++im.metrics.hot_faults;
    if (e.prefetched) {
        e.prefetched = false;
        ++im.metrics.prefetch_wasted;
    }
    std::vector<float> page;
    st = im.warm_entry(access, e, page);
    if (!st.ok()) return fail(st);
    ++im.tenants[e.owner.tenant].decompressions;
    st = im.split_page_to_keys_values(page, out.keys, out.values);
    if (!st.ok()) return fail(st);
    out.status = make_ok();
    out.hit = false;
    out.miss = true;
    out.fault = true;
    out.decompressed = true;
    out.tokens = im.tokens_per_page;
    out.dim = im.dim;
    out.modeled_ticks = kGuardTicks + kFaultBaseTicks + 1u;
    return out;
}

Status AttentionKvRuntime::prefetch_page(const AccessContext & access,
                                         const PageKey & key) {
    Impl & im = *impl_;
    if (im.is_closed) return make_rejected("closed");
    Status st = im.check_access(access);
    if (!st.ok()) {
        ++im.tenants[access.owner.tenant].errors;
        return st;
    }
    st = im.check_key(key);
    if (!st.ok()) {
        ++im.tenants[access.owner.tenant].errors;
        return st;
    }
    ++im.metrics.prefetch_requests;
    auto it = im.cold.find(im.key_of(access, key));
    if (it == im.cold.end()) return make_nodata("not-found:page");
    Impl::ColdEntry & e = it->second;
    st = im.check_entry_access(e, access);
    if (!st.ok()) {
        ++im.tenants[access.owner.tenant].errors;
        return st;
    }
    kvpaged::PageInfo info;
    const kvpaged::Status pis = im.paged->page_info(im.paged_access(e),
                                                   e.paged_page_id, info);
    if (pis.ok() && info.hot) return make_ok();
    if (!pis.ok() && pis.code != kvpaged::Code::NotFound) {
        return im.map_paged_status(pis);
    }
    if (e.prefetched) {
        e.prefetched = false;
        ++im.metrics.prefetch_wasted;
    }
    std::vector<float> page;
    st = im.warm_entry(access, e, page);
    if (!st.ok()) return st;
    e.prefetched = true;
    ++im.metrics.prefetch_fills;
    return make_ok();
}

Status AttentionKvRuntime::prefetch_lookahead(const AccessContext & access,
                                              const PageKey & base,
                                              uint32_t count,
                                              uint32_t * out_prefetched) {
    Impl & im = *impl_;
    if (out_prefetched != nullptr) *out_prefetched = 0;
    Status st = im.check_access(access);
    if (!st.ok()) return st;
    st = im.check_key(base);
    if (!st.ok()) return st;
    if (count == 0) count = im.cfg.lookahead_pages;
    if (count == 0) return make_ok();
    uint32_t done = 0;
    bool any_found = false;
    Status last = make_nodata("not-found:lookahead");
    for (uint32_t i = 1; i <= count; ++i) {
        if (base.page + i >= im.pages_per_unit) break;
        PageKey next{base.layer, base.head, base.page + i};
        if (im.cold.find(im.key_of(access, next)) != im.cold.end()) {
            any_found = true;
        }
        st = prefetch_page(access, next);
        if (st.ok()) ++done;
        last = st;
    }
    if (out_prefetched != nullptr) *out_prefetched = done;
    if (!any_found) return make_nodata("not-found:lookahead");
    if (done == 0 && !last.ok()) return last;
    return make_ok();
}

Status AttentionKvRuntime::pin_page(const AccessContext & access,
                                    const PageKey & key) {
    Impl & im = *impl_;
    if (im.is_closed) return make_rejected("closed");
    Status st = im.check_access(access);
    if (!st.ok()) return st;
    st = im.check_key(key);
    if (!st.ok()) return st;
    auto it = im.cold.find(im.key_of(access, key));
    if (it == im.cold.end()) return make_nodata("not-found:page");
    Impl::ColdEntry & e = it->second;
    st = im.check_entry_access(e, access);
    if (!st.ok()) return st;
    if (e.pin_requested) return make_ok();
    e.pin_requested = true;
    kvpaged::PageInfo info;
    const kvpaged::Status pis = im.paged->page_info(im.paged_access(e),
                                                   e.paged_page_id, info);
    if (pis.ok() && info.hot) {
        if (info.pin_count == 0) {
            const kvpaged::Status ps = im.paged->pin_page(im.paged_access(e),
                                                         e.paged_page_id);
            if (!ps.ok()) {
                e.pin_requested = false;
                return im.map_paged_status(ps);
            }
        }
        return make_ok();
    }
    std::vector<float> page;
    st = im.warm_entry(access, e, page);
    if (!st.ok()) {
        e.pin_requested = false;
        return st;
    }
    return make_ok();
}

Status AttentionKvRuntime::unpin_page(const AccessContext & access,
                                      const PageKey & key) {
    Impl & im = *impl_;
    if (im.is_closed) return make_rejected("closed");
    Status st = im.check_access(access);
    if (!st.ok()) return st;
    st = im.check_key(key);
    if (!st.ok()) return st;
    auto it = im.cold.find(im.key_of(access, key));
    if (it == im.cold.end()) return make_nodata("not-found:page");
    Impl::ColdEntry & e = it->second;
    st = im.check_entry_access(e, access);
    if (!st.ok()) return st;
    if (!e.pin_requested) return make_rejected("invalid-argument:not-pinned");
    kvpaged::PageInfo info;
    const kvpaged::Status pis = im.paged->page_info(im.paged_access(e),
                                                   e.paged_page_id, info);
    if (pis.ok() && info.hot && info.pin_count > 0) {
        const kvpaged::Status ps = im.paged->unpin_page(im.paged_access(e),
                                                       e.paged_page_id);
        if (!ps.ok()) return im.map_paged_status(ps);
    }
    e.pin_requested = false;
    return make_ok();
}

Status AttentionKvRuntime::set_attention_critical(const AccessContext & access,
                                                  const PageKey & key,
                                                  bool critical) {
    Impl & im = *impl_;
    if (im.is_closed) return make_rejected("closed");
    Status st = im.check_access(access);
    if (!st.ok()) return st;
    st = im.check_key(key);
    if (!st.ok()) return st;
    auto it = im.cold.find(im.key_of(access, key));
    if (it == im.cold.end()) return make_nodata("not-found:page");
    Impl::ColdEntry & e = it->second;
    st = im.check_entry_access(e, access);
    if (!st.ok()) return st;
    if (!critical) {
        kvpaged::PageInfo info;
        const kvpaged::Status pis = im.paged->page_info(im.paged_access(e),
                                                       e.paged_page_id, info);
        if (pis.ok() && info.hot && info.attention_critical) {
            const kvpaged::Status cs = im.paged->set_attention_critical(
                im.paged_access(e), e.paged_page_id, false);
            if (!cs.ok()) return im.map_paged_status(cs);
        }
        e.critical_requested = false;
        return make_ok();
    }
    if (e.critical_requested) {
        kvpaged::PageInfo info;
        const kvpaged::Status pis = im.paged->page_info(im.paged_access(e),
                                                       e.paged_page_id, info);
        if (pis.ok() && info.hot) return make_ok();
    }
    e.critical_requested = true;
    kvpaged::PageInfo info;
    const kvpaged::Status pis = im.paged->page_info(im.paged_access(e),
                                                   e.paged_page_id, info);
    if (pis.ok() && info.hot) {
        if (!info.attention_critical) {
            const kvpaged::Status cs = im.paged->set_attention_critical(
                im.paged_access(e), e.paged_page_id, true);
            if (!cs.ok()) return im.map_paged_status(cs);
            ++im.metrics.attention_critical_protections;
        }
        return make_ok();
    }
    std::vector<float> page;
    st = im.warm_entry(access, e, page);
    if (!st.ok()) {
        e.critical_requested = false;
        return st;
    }
    return make_ok();
}

Status AttentionKvRuntime::clear_hot() {
    Impl & im = *impl_;
    if (im.is_closed) return make_rejected("closed");
    const kvpaged::Status st = im.paged->clear_hot();
    (void)st;
    return make_ok();
}

void AttentionKvRuntime::close() {
    impl_->is_closed = true;
    if (impl_->paged) impl_->paged->close();
}

bool AttentionKvRuntime::closed() const { return impl_->is_closed; }

bool AttentionKvRuntime::contains(const AccessContext & access,
                                  const PageKey & key) const {
    const Impl & im = *impl_;
    if (!im.check_access(access).ok() || !im.check_key(key).ok()) return false;
    auto it = im.cold.find(im.key_of(access, key));
    if (it == im.cold.end()) return false;
    return im.check_entry_access(it->second, access).ok();
}

Status AttentionKvRuntime::page_info(const AccessContext & access,
                                     const PageKey & key, PageInfo & out) const {
    const Impl & im = *impl_;
    out = PageInfo{};
    if (im.is_closed) return make_rejected("closed");
    Status st = im.check_access(access);
    if (!st.ok()) return st;
    st = im.check_key(key);
    if (!st.ok()) return st;
    auto it = im.cold.find(im.key_of(access, key));
    if (it == im.cold.end()) return make_nodata("not-found:page");
    const Impl::ColdEntry & e = it->second;
    st = im.check_entry_access(e, access);
    if (!st.ok()) return st;
    out.key = e.key;
    out.owner = e.owner;
    out.session_tag = e.session_tag;
    out.rights = e.rights;
    out.codec_id = e.codec_id;
    out.lossless = e.lossless;
    out.pinned = e.pin_requested;
    out.attention_critical = e.critical_requested;
    out.prefetched = e.prefetched;
    out.tokens = e.tokens;
    out.dim = e.dim;
    out.raw_bytes = e.raw_bytes;
    out.codec_wire_bytes = e.codec_wire_bytes;
    out.envelope_bytes = e.envelope_bytes;
    out.rel_error = e.rel_error;
    out.checksum = e.checksum;
    out.envelope_sha256 = e.envelope_sha256;
    out.paged_page_id = e.paged_page_id;
    kvpaged::PageInfo pi;
    const kvpaged::Status ps = im.paged->page_info(im.paged_access(e),
                                                  e.paged_page_id, pi);
    if (ps.ok()) {
        out.hot = pi.hot;
        out.pin_count = pi.pin_count;
        out.attention_critical = pi.attention_critical || e.critical_requested;
        out.pinned = pi.pin_count > 0 || e.pin_requested;
    } else if (ps.code != kvpaged::Code::NotFound) {
        return im.map_paged_status(ps);
    }
    return make_ok();
}

const RuntimeMetrics & AttentionKvRuntime::metrics() const {
    impl_->refresh_metrics();
    return impl_->metrics;
}

std::map<std::string, TenantMetrics> AttentionKvRuntime::tenant_metrics() const {
    impl_->refresh_metrics();
    return impl_->tenants;
}

std::string AttentionKvRuntime::canonical_state() const {
    const Impl & im = *impl_;
    std::string s;
    s += "{\"arch\":\"R292-cache\"";
    s += ",\"config\":" + jstr(config_canonical(im.cfg));
    s += ",\"shape\":{\"layers\":" + ju32(im.layers) +
         ",\"heads\":" + ju32(im.heads) +
         ",\"tokens\":" + ju32(im.tokens) +
         ",\"dim\":" + ju32(im.dim) + "}";
    s += ",\"deletion_free\":" + jbool(true);
    s += ",\"cold\":[";
    bool first = true;
    for (const auto & kv : im.cold) {
        const Impl::ColdEntry & e = kv.second;
        if (!first) s += ",";
        first = false;
        s += "{\"owner\":" + jstr(e.owner.canonical());
        s += ",\"layer\":" + ju32(e.key.layer);
        s += ",\"head\":" + ju32(e.key.head);
        s += ",\"page\":" + ju32(e.key.page);
        s += ",\"codec_id\":" + jstr(e.codec_id);
        s += ",\"lossless\":" + jbool(e.lossless);
        s += ",\"tokens\":" + ju32(e.tokens);
        s += ",\"dim\":" + ju32(e.dim);
        s += ",\"raw_bytes\":" + ju64(e.raw_bytes);
        s += ",\"codec_wire_bytes\":" + ju64(e.codec_wire_bytes);
        s += ",\"envelope_bytes\":" + ju64(e.envelope_bytes);
        s += ",\"rel_error\":" + jdouble(e.rel_error);
        s += ",\"generation\":" + ju64(e.generation);
        s += ",\"paged_page_id\":" + ju64(e.paged_page_id);
        s += ",\"checksum\":" + ju64(e.checksum);
        s += ",\"envelope_sha256\":" + jstr(e.envelope_sha256);
        s += ",\"pin_requested\":" + jbool(e.pin_requested);
        s += ",\"critical_requested\":" + jbool(e.critical_requested);
        s += ",\"prefetched\":" + jbool(e.prefetched);
        s += "}";
    }
    s += "],\"metrics\":" + im.metrics_json();
    s += "}";
    return s;
}

std::string AttentionKvRuntime::state_digest() const {
    return sha256_hex(canonical_state());
}

Receipt AttentionKvRuntime::receipt() const {
    Receipt r;
    const Impl & im = *impl_;
    r.canonical += "{\"arch\":\"R292-cache-receipt\"";
    r.canonical += ",\"state_digest\":" + jstr(state_digest());
    r.canonical += ",\"metrics\":" + im.metrics_json();
    r.canonical += ",\"deletion_free\":" + jbool(true);
    r.canonical += "}";
    r.sha256 = sha256_hex(r.canonical);
    return r;
}

const std::vector<uint8_t> * AttentionKvRuntime::debug_envelope(
        const AccessContext & access, const PageKey & key) const {
    const Impl & im = *impl_;
    if (!im.check_access(access).ok() || !im.check_key(key).ok()) return nullptr;
    auto it = im.cold.find(im.key_of(access, key));
    if (it == im.cold.end()) return nullptr;
    if (!im.check_entry_access(it->second, access).ok()) return nullptr;
    return &it->second.envelope;
}

bool AttentionKvRuntime::debug_replace_envelope(
        const AccessContext & access, const PageKey & key,
        std::vector<uint8_t> envelope, bool update_record_metadata) {
    Impl & im = *impl_;
    if (!im.check_access(access).ok() || !im.check_key(key).ok()) return false;
    auto it = im.cold.find(im.key_of(access, key));
    if (it == im.cold.end()) return false;
    if (!im.check_entry_access(it->second, access).ok()) return false;
    Impl::ColdEntry & e = it->second;
    if (update_record_metadata) {
        im.cold_envelope_bytes -= e.envelope_bytes;
        e.envelope = std::move(envelope);
        e.envelope_bytes = e.envelope.size();
        im.cold_envelope_bytes += e.envelope_bytes;
        e.checksum = kvguard::fnv1a64(e.envelope.data(), e.envelope.size());
        e.envelope_sha256 = kvguard::sha256_hex(e.envelope.data(), e.envelope.size());
    } else {
        e.envelope = std::move(envelope);
    }
    return true;
}

// -----------------------------------------------------------------------------
// Simulation
// -----------------------------------------------------------------------------

namespace {

struct UnitCritical {
    std::vector<kvap::KvPolicyUnitId> ids;
    bool contains(uint32_t l, uint32_t h) const {
        for (const auto & id : ids) {
            if (id.layer == l && id.head == h) return true;
        }
        return false;
    }
};

bool unit_is_critical(const RuntimeConfig & cfg, uint32_t l, uint32_t h) {
    UnitCritical uc;
    uc.ids = cfg.attention_critical;
    return uc.contains(l, h);
}

StrategyMetrics make_strategy_shell(const kvae::AttentionInput & resolved,
                                    const RuntimeConfig & cfg,
                                    const std::string & id,
                                    const std::vector<std::string> & codecs,
                                    uint64_t budget) {
    StrategyMetrics m;
    m.id = id;
    m.fixture_label = fixture_label_for(resolved.data_provenance);
    m.data_provenance = resolved.data_provenance;
    m.query_provenance = resolved.query_provenance;
    m.layers = resolved.shape.layers;
    m.heads = resolved.shape.heads;
    m.units = resolved.shape.layers * resolved.shape.heads;
    m.tokens = resolved.shape.tokens;
    m.dim = resolved.shape.dim;
    m.queries = resolved.queries;
    m.tokens_per_page = cfg.tokens_per_page;
    m.pages_per_unit = resolved.shape.tokens / cfg.tokens_per_page;
    m.raw_bytes = uint64_t(resolved.shape.layers) * resolved.shape.heads *
                  resolved.shape.tokens * resolved.shape.dim * 2u * sizeof(float);
    m.budget_bytes = budget;
    m.codec_per_unit = codecs;
    m.status = make_ok();
    m.token = m.status.token();
    return m;
}

StrategyMetrics simulate_strategy(const kvae::AttentionInput & resolved,
                                  const RuntimeConfig & cfg,
                                  const std::string & id,
                                  const std::vector<std::string> & codecs,
                                  uint64_t budget,
                                  uint64_t planned_bytes,
                                  uint32_t top_k) {
    StrategyMetrics m = make_strategy_shell(resolved, cfg, id, codecs, budget);
    m.planned_unit_bytes = planned_bytes;
    const uint32_t L = resolved.shape.layers;
    const uint32_t H = resolved.shape.heads;
    const uint32_t T = resolved.shape.tokens;
    const uint32_t D = resolved.shape.dim;
    const uint32_t P = cfg.tokens_per_page;
    if (codecs.size() != size_t(L) * H) {
        m.status = make_nodata("strategy-unit-mismatch");
        m.token = m.status.token();
        return m;
    }
    CreateResult cr = AttentionKvRuntime::create(cfg, L, H, T, D);
    if (!cr.status.ok()) {
        m.status = cr.status;
        m.token = m.status.token();
        return m;
    }
    AttentionKvRuntime & rt = *cr.runtime;
    AccessContext access;
    access.owner.tenant = "r292-sim";
    access.owner.session = "s-" + id;
    access.rights = kvguard::kRightRead | kvguard::kRightDecode;
    const size_t page_n = size_t(P) * D;
    for (uint32_t l = 0; l < L && m.status.ok(); ++l) {
        for (uint32_t h = 0; h < H && m.status.ok(); ++h) {
            const std::string & codec = codecs[size_t(l) * H + h];
            const bool critical = unit_is_critical(cfg, l, h);
            for (uint32_t p = 0; p < m.pages_per_unit; ++p) {
                PageKey key{l, h, p};
                std::vector<float> k(page_n);
                std::vector<float> v(page_n);
                const size_t base = (size_t(l) * H + h) * T * D + size_t(p) * P * D;
                for (size_t i = 0; i < page_n; ++i) {
                    k[i] = resolved.keys[base + i];
                    v[i] = resolved.values[base + i];
                }
                StoreResult sr = rt.store_page(access, key, k, v, codec, false,
                                               critical, false);
                if (!sr.status.ok()) {
                    m.status = sr.status;
                    m.token = m.status.token();
                    return m;
                }
                m.codec_wire_bytes += sr.codec_wire_bytes;
                m.cold_stored_bytes += sr.envelope_bytes;
            }
        }
    }
    if (m.cold_stored_bytes > budget) {
        m.status = make_rejected("overbudget");
        m.token = m.status.token();
        m.budget_satisfied = false;
        return m;
    }
    std::vector<float> rec_keys(resolved.keys.size(), 0.0f);
    std::vector<float> rec_values(resolved.values.size(), 0.0f);
    const uint32_t Q = resolved.queries;
    if (resolved.query_positions.size() != Q) {
        m.status = make_nodata("unresolved-query-positions");
        m.token = m.status.token();
        return m;
    }
    for (uint32_t l = 0; l < L && m.status.ok(); ++l) {
        for (uint32_t h = 0; h < H && m.status.ok(); ++h) {
            for (uint32_t qi = 0; qi < Q && m.status.ok(); ++qi) {
                const uint32_t pos = resolved.query_positions[qi];
                const uint32_t pages_visible = pos / P + 1;
                for (uint32_t p = 0; p < pages_visible; ++p) {
                    PageKey key{l, h, p};
                    GetResult gr = rt.get_page(access, key);
                    if (!gr.status.ok()) {
                        m.status = gr.status;
                        m.token = m.status.token();
                        return m;
                    }
                    if (gr.keys.size() != page_n || gr.values.size() != page_n) {
                        m.status = make_rejected("internal-page-shape");
                        m.token = m.status.token();
                        return m;
                    }
                    const size_t base = (size_t(l) * H + h) * T * D + size_t(p) * P * D;
                    for (size_t i = 0; i < page_n; ++i) {
                        rec_keys[base + i] = gr.keys[i];
                        rec_values[base + i] = gr.values[i];
                    }
                    if (cfg.lookahead_pages > 0 && p + 1 < m.pages_per_unit) {
                        PageKey next{l, h, p + 1};
                        (void)rt.prefetch_page(access, next);
                    }
                }
            }
        }
    }
    kvae::AttentionInput rec = resolved;
    rec.keys = rec_keys;
    rec.values = rec_values;
    kvae::AttentionTrace ref_trace;
    kvae::AttentionTrace rec_trace;
    kvae::Status ts = kvae::compute_attention_trace(resolved, ref_trace);
    if (!ts.ok()) {
        m.status = make_nodata("attention-trace:" + ts.reason);
        m.token = m.status.token();
        return m;
    }
    ts = kvae::compute_attention_trace(rec, rec_trace);
    if (!ts.ok()) {
        m.status = make_nodata("attention-trace:" + ts.reason);
        m.token = m.status.token();
        return m;
    }
    if (ref_trace.rows.size() != rec_trace.rows.size()) {
        m.status = make_rejected("attention-trace-mismatch");
        m.token = m.status.token();
        return m;
    }
    const uint32_t k_request = std::min(top_k, T);
    uint32_t compared = 0;
    double sum_kl = 0.0, sum_overlap = 0.0, sum_retention = 0.0;
    double sum_output_rel = 0.0;
    for (size_t r = 0; r < ref_trace.rows.size(); ++r) {
        const kvae::AttentionQueryTrace & a = ref_trace.rows[r];
        const kvae::AttentionQueryTrace & b = rec_trace.rows[r];
        if (a.probabilities.size() != b.probabilities.size() ||
            a.output.size() != b.output.size()) {
            m.status = make_rejected("attention-trace-shape");
            m.token = m.status.token();
            return m;
        }
        if (a.visible > 0 && k_request > 0) {
            kvae::DistributionDivergence div;
            const uint32_t k = std::min(k_request, a.visible);
            kvae::Status ds = kvae::compare_attention_distributions(
                a.probabilities, b.probabilities, k, div);
            if (!ds.ok()) {
                m.status = make_nodata("attention-compare:" + ds.reason);
                m.token = m.status.token();
                return m;
            }
            sum_kl += div.softmax_kl;
            sum_overlap += div.topk_overlap;
            sum_retention += div.topk_retention;
        }
        // Match the R240 evaluator's per-query output relative L2 definition
        // exactly (mean over query rows, 1e-12 ref norm floor).
        double diff2 = 0.0;
        double ref2 = 0.0;
        for (size_t d = 0; d < a.output.size(); ++d) {
            const double ref_v = a.output[d];
            const double diff = b.output[d] - ref_v;
            diff2 += diff * diff;
            ref2 += ref_v * ref_v;
        }
        const double refn = std::sqrt(ref2);
        const double rel = refn <= 1.0e-12 ? std::sqrt(diff2)
                                            : std::sqrt(diff2) / refn;
        sum_output_rel += rel;
        ++compared;
    }
    const double inv_compared = compared > 0 ? 1.0 / double(compared) : 0.0;
    m.mean_softmax_kl = sum_kl * inv_compared;
    m.mean_topk_overlap = sum_overlap * inv_compared;
    m.mean_topk_retention = sum_retention * inv_compared;
    m.v_output_relative_error = sum_output_rel * inv_compared;
    m.key_relative_frobenius = rel_frobenius(resolved.keys, rec_keys);
    m.value_relative_frobenius = rel_frobenius(resolved.values, rec_values);

    const RuntimeMetrics & rm = rt.metrics();
    m.requests = rm.requests;
    m.hits = rm.hits;
    m.misses = rm.misses;
    m.hot_faults = rm.hot_faults;
    m.decompress_calls = rm.decompress_calls;
    m.evictions = rm.evictions;
    m.pinned_protections = rm.pinned_protections;
    m.attention_critical_protections = rm.attention_critical_protections;
    m.prefetch_requests = rm.prefetch_requests;
    m.prefetch_fills = rm.prefetch_fills;
    m.prefetch_used = rm.prefetch_used;
    m.prefetch_wasted = rm.prefetch_wasted;
    m.guard_rejections = rm.guard_rejections;
    m.tamper_detections = rm.tamper_detections;
    m.modeled_ticks = rm.modeled_ticks;
    m.hot_pages_live = rm.hot_pages;
    m.peak_hot_bytes = rm.peak_hot_bytes;
    m.budget_satisfied = m.cold_stored_bytes <= budget;
    m.byte_ratio = m.cold_stored_bytes > 0
                       ? double(m.raw_bytes) / double(m.cold_stored_bytes)
                       : 0.0;
    if (!m.budget_satisfied) {
        m.status = make_rejected("overbudget");
        m.token = m.status.token();
        return m;
    }
    m.status = make_ok();
    m.token = m.status.token();
    return m;
}

} // namespace

SimulationReport simulate_long_context(const kvae::AttentionInput & input,
                                       const RuntimeConfig & config) {
    SimulationReport report;
    report.fixture_label = fixture_label_for(input.data_provenance);
    report.data_provenance = input.data_provenance;
    report.query_provenance = input.query_provenance;
    report.deletion_free = config.deletion_free;

    std::string why;
    if (validate_config(config, &why) != StatusCode::Ok) {
        report.status = make_rejected(why);
        seal_report(report);
        return report;
    }
    kvae::AttentionInput resolved = input;
    const kvae::Status rs = kvae::resolve_attention_queries(resolved);
    if (!rs.ok()) {
        report.status = status_from_kvap(
            rs.code == kvae::StatusCode::NoData ? kvap::KvApStatus::NoData
                                                : kvap::KvApStatus::Rejected,
            "resolve:" + rs.reason);
        seal_report(report);
        return report;
    }
    std::string detail;
    const kvae::Status vs = kvae::validate_attention_input(resolved, &detail);
    if (!vs.ok()) {
        report.status = status_from_kvap(
            vs.code == kvae::StatusCode::NoData ? kvap::KvApStatus::NoData
                                                : kvap::KvApStatus::Rejected,
            "validate:" + vs.reason);
        seal_report(report);
        return report;
    }
    const kvae::AttentionShape & shape = resolved.shape;
    report.layers = shape.layers;
    report.heads = shape.heads;
    report.units = shape.layers * shape.heads;
    report.tokens = shape.tokens;
    report.dim = shape.dim;
    report.queries = resolved.queries;
    report.tokens_per_page = config.tokens_per_page;
    report.pages_per_unit = shape.tokens / config.tokens_per_page;
    report.raw_bytes = uint64_t(shape.layers) * shape.heads * shape.tokens *
                       shape.dim * 2u * sizeof(float);
    report.fixture_label = fixture_label_for(resolved.data_provenance);
    report.data_provenance = resolved.data_provenance;
    report.query_provenance = resolved.query_provenance;

    const RuntimePlan plan = plan_attention(resolved, config);
    report.plan_sha256 = plan.plan_sha256;
    report.plan_receipt_sha256 = plan.receipt_sha256;
    report.budget_bytes = plan.budget_bytes;
    if (!plan.status.ok()) {
        report.status = plan.status;
        seal_report(report);
        return report;
    }
    report.status = make_ok();

    std::vector<std::string> attention_codecs;
    for (const RuntimeUnitAssignment & a : plan.assignments) {
        attention_codecs.push_back(a.codec_id);
    }
    report.strategies.push_back(simulate_strategy(
        resolved, config, "attention-aware", attention_codecs,
        plan.budget_bytes, plan.planned_bytes, config.top_k));

    for (const RuntimeControl & c : plan.controls) {
        if (c.codec_per_unit.size() != size_t(report.units)) {
            StrategyMetrics m = make_strategy_shell(
                resolved, config, c.id, c.codec_per_unit, plan.budget_bytes);
            m.status = c.status.ok() ? make_nodata("control-unit-mismatch") : c.status;
            m.token = m.status.token();
            report.strategies.push_back(m);
            continue;
        }
        if (!c.status.ok()) {
            StrategyMetrics m = make_strategy_shell(
                resolved, config, c.id, c.codec_per_unit, plan.budget_bytes);
            m.status = c.status;
            m.token = m.status.token();
            m.planned_unit_bytes = c.bytes;
            report.strategies.push_back(m);
            continue;
        }
        report.strategies.push_back(simulate_strategy(
            resolved, config, c.id, c.codec_per_unit,
            plan.budget_bytes, c.bytes, config.top_k));
    }

    const StrategyMetrics * aware = nullptr;
    for (const StrategyMetrics & s : report.strategies) {
        if (s.id == "attention-aware") {
            aware = &s;
            break;
        }
    }
    auto find_strategy = [&report](const std::string & id) -> const StrategyMetrics * {
        for (const StrategyMetrics & s : report.strategies) {
            if (s.id == id) return &s;
        }
        return nullptr;
    };
    static const char * control_ids[] = {
        "uniform", "static", "uniform-kvre", "static-kvre",
        "uniform-kvql", "static-kvql"};
    bool all_strict = true;
    bool any_control = false;
    for (const char * cid : control_ids) {
        const StrategyMetrics * cm = find_strategy(cid);
        if (cm == nullptr) continue;
        any_control = true;
        ControlComparison cmp;
        cmp.control_id = cid;
        if (aware != nullptr && aware->status.ok() && aware->budget_satisfied &&
            cm->status.ok() && cm->budget_satisfied) {
            cmp.better_kl = aware->mean_softmax_kl + kEps < cm->mean_softmax_kl;
            cmp.better_output =
                aware->v_output_relative_error <= cm->v_output_relative_error + kEps;
            cmp.better_topk =
                aware->mean_topk_retention + kEps >= cm->mean_topk_retention;
            cmp.strict_win = cmp.better_kl && cmp.better_output &&
                             !plan.degraded_to_uniform && !plan.symmetric_table;
        }
        if (!cmp.strict_win) all_strict = false;
        report.comparisons.push_back(cmp);
    }
    report.attention_aware_win_claimed =
        plan.informative && plan.win_claimed && aware != nullptr &&
        aware->status.ok() && aware->budget_satisfied && any_control && all_strict;
    bool budgets_equal = true;
    for (const StrategyMetrics & s : report.strategies) {
        if (s.budget_bytes != report.budget_bytes) budgets_equal = false;
    }
    report.budget_equal_for_all_strategies = budgets_equal;
    seal_report(report);
    return report;
}

std::string report_canonical_json(const SimulationReport & report) {
    std::string s;
    s += "{\"arch\":\"R292-kv-attention-runtime-sim\"";
    s += ",\"status\":" + ju32(uint32_t(report.status.code));
    s += ",\"reason\":" + jstr(report.status.reason);
    s += ",\"token\":" + jstr(status_token(report.status.code, report.status.reason));
    s += ",\"fixture_label\":" + jstr(report.fixture_label);
    s += ",\"data_provenance\":" + jstr(report.data_provenance);
    s += ",\"query_provenance\":" + jstr(report.query_provenance);
    s += ",\"layers\":" + ju32(report.layers);
    s += ",\"heads\":" + ju32(report.heads);
    s += ",\"units\":" + ju32(report.units);
    s += ",\"tokens\":" + ju32(report.tokens);
    s += ",\"dim\":" + ju32(report.dim);
    s += ",\"queries\":" + ju32(report.queries);
    s += ",\"tokens_per_page\":" + ju32(report.tokens_per_page);
    s += ",\"pages_per_unit\":" + ju32(report.pages_per_unit);
    s += ",\"raw_bytes\":" + ju64(report.raw_bytes);
    s += ",\"budget_bytes\":" + ju64(report.budget_bytes);
    s += ",\"attention_aware_win_claimed\":" +
         jbool(report.attention_aware_win_claimed);
    s += ",\"budget_equal_for_all_strategies\":" +
         jbool(report.budget_equal_for_all_strategies);
    s += ",\"deletion_free\":" + jbool(report.deletion_free);
    s += ",\"plan_sha256\":" + jstr(report.plan_sha256);
    s += ",\"plan_receipt_sha256\":" + jstr(report.plan_receipt_sha256);
    s += ",\"strategies\":[";
    for (size_t i = 0; i < report.strategies.size(); ++i) {
        const StrategyMetrics & m = report.strategies[i];
        if (i) s += ",";
        s += "{\"id\":" + jstr(m.id);
        s += ",\"status\":" + ju32(uint32_t(m.status.code));
        s += ",\"reason\":" + jstr(m.status.reason);
        s += ",\"token\":" + jstr(status_token(m.status.code, m.status.reason));
        s += ",\"fixture_label\":" + jstr(m.fixture_label);
        s += ",\"layers\":" + ju32(m.layers);
        s += ",\"heads\":" + ju32(m.heads);
        s += ",\"units\":" + ju32(m.units);
        s += ",\"tokens\":" + ju32(m.tokens);
        s += ",\"dim\":" + ju32(m.dim);
        s += ",\"queries\":" + ju32(m.queries);
        s += ",\"tokens_per_page\":" + ju32(m.tokens_per_page);
        s += ",\"pages_per_unit\":" + ju32(m.pages_per_unit);
        s += ",\"raw_bytes\":" + ju64(m.raw_bytes);
        s += ",\"budget_bytes\":" + ju64(m.budget_bytes);
        s += ",\"planned_unit_bytes\":" + ju64(m.planned_unit_bytes);
        s += ",\"codec_wire_bytes\":" + ju64(m.codec_wire_bytes);
        s += ",\"cold_stored_bytes\":" + ju64(m.cold_stored_bytes);
        s += ",\"budget_satisfied\":" + jbool(m.budget_satisfied);
        s += ",\"byte_ratio\":" + jdouble(m.byte_ratio);
        s += ",\"mean_softmax_kl\":" + jdouble(m.mean_softmax_kl);
        s += ",\"mean_topk_overlap\":" + jdouble(m.mean_topk_overlap);
        s += ",\"mean_topk_retention\":" + jdouble(m.mean_topk_retention);
        s += ",\"v_output_relative_error\":" + jdouble(m.v_output_relative_error);
        s += ",\"key_relative_frobenius\":" + jdouble(m.key_relative_frobenius);
        s += ",\"value_relative_frobenius\":" + jdouble(m.value_relative_frobenius);
        s += ",\"requests\":" + ju64(m.requests);
        s += ",\"hits\":" + ju64(m.hits);
        s += ",\"misses\":" + ju64(m.misses);
        s += ",\"hot_faults\":" + ju64(m.hot_faults);
        s += ",\"decompress_calls\":" + ju64(m.decompress_calls);
        s += ",\"evictions\":" + ju64(m.evictions);
        s += ",\"pinned_protections\":" + ju64(m.pinned_protections);
        s += ",\"attention_critical_protections\":" +
             ju64(m.attention_critical_protections);
        s += ",\"prefetch_requests\":" + ju64(m.prefetch_requests);
        s += ",\"prefetch_fills\":" + ju64(m.prefetch_fills);
        s += ",\"prefetch_used\":" + ju64(m.prefetch_used);
        s += ",\"prefetch_wasted\":" + ju64(m.prefetch_wasted);
        s += ",\"guard_rejections\":" + ju64(m.guard_rejections);
        s += ",\"tamper_detections\":" + ju64(m.tamper_detections);
        s += ",\"modeled_ticks\":" + ju64(m.modeled_ticks);
        s += ",\"hot_pages_live\":" + ju64(m.hot_pages_live);
        s += ",\"peak_hot_bytes\":" + ju64(m.peak_hot_bytes);
        s += ",\"codec_per_unit\":[";
        for (size_t j = 0; j < m.codec_per_unit.size(); ++j) {
            if (j) s += ",";
            s += jstr(m.codec_per_unit[j]);
        }
        s += "]}";
    }
    s += "],\"comparisons\":[";
    for (size_t i = 0; i < report.comparisons.size(); ++i) {
        const ControlComparison & c = report.comparisons[i];
        if (i) s += ",";
        s += "{\"control_id\":" + jstr(c.control_id);
        s += ",\"better_kl\":" + jbool(c.better_kl);
        s += ",\"better_output\":" + jbool(c.better_output);
        s += ",\"better_topk\":" + jbool(c.better_topk);
        s += ",\"strict_win\":" + jbool(c.strict_win);
        s += "}";
    }
    s += "]}";
    return s;
}

std::string report_sha256(const SimulationReport & report) {
    return sha256_hex(report_canonical_json(report));
}

std::string report_receipt_json(const SimulationReport & report) {
    return strategy_receipt_json_for(report, report_sha256(report));
}

std::string report_receipt_sha256(const SimulationReport & report) {
    return sha256_hex(report_receipt_json(report));
}

bool verify_report_receipt(const SimulationReport & report) {
    const std::string canonical = report_canonical_json(report);
    if (canonical != report.report_canonical_json) return false;
    if (sha256_hex(canonical) != report.report_sha256) return false;
    const std::string receipt =
        strategy_receipt_json_for(report, report.report_sha256);
    if (receipt != report.receipt_json) return false;
    if (sha256_hex(receipt) != report.receipt_sha256) return false;
    return true;
}

StatusCode report_integrity_status(const SimulationReport & report,
                                   std::string * reason) {
    if (verify_report_receipt(report)) {
        if (reason != nullptr) *reason = "OK";
        return StatusCode::Ok;
    }
    if (reason != nullptr) *reason = "tampered-receipt";
    return StatusCode::NoData;
}

} // namespace kvrt
} // namespace cyber_llama
