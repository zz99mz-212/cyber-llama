#include "cyber_llama/kv_cache_seam.hpp"

#include "cyber_llama/kv_mixed_precision_codec.hpp"
#include "cyber_llama/kv_polar_codec.hpp"
#include "cyber_llama/kv_rot_entropy_codec.hpp"
#include "cyber_llama/mps_kv_seam.hpp"
#include "cyber_llama/str_kv_codec.hpp"
#include "ggml.h"

#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace cyber_llama {
namespace kvseam {

namespace {

std::string lower_trim(const char * s) {
    if (!s) return std::string();
    while (*s == ' ' || *s == '\t' || *s == '\n' || *s == '\r') ++s;
    std::string out;
    while (*s) {
        const unsigned char c = static_cast<unsigned char>(*s++);
        if (c == ' ' || c == '\t' || c == '\n' || c == '\r') break;
        out.push_back(static_cast<char>(c >= 'A' && c <= 'Z' ? c - 'A' + 'a' : c));
    }
    return out;
}

bool parse_u32_env(const char * name, uint32_t lo, uint32_t hi,
                   uint32_t & out, std::string & err) {
    const char * v = std::getenv(name);
    if (!v || *v == '\0') return true;
    char * end = nullptr;
    const unsigned long long x = std::strtoull(v, &end, 10);
    if (end == v || (end && *end != '\0') || x < lo || x > hi) {
        err = std::string("NODATA:invalid-config:") + name;
        return false;
    }
    out = static_cast<uint32_t>(x);
    return true;
}

bool parse_bool_env(const char * name, bool & out, std::string & err) {
    const char * v = std::getenv(name);
    if (!v || *v == '\0') return true;
    const std::string s = lower_trim(v);
    if (s == "1" || s == "true" || s == "on" || s == "yes") {
        out = true;
        return true;
    }
    if (s == "0" || s == "false" || s == "off" || s == "no") {
        out = false;
        return true;
    }
    err = std::string("NODATA:invalid-config:") + name;
    return false;
}

bool parse_double_env(const char * name, double lo, double hi, bool lo_inclusive,
                      double & out, std::string & err) {
    const char * v = std::getenv(name);
    if (!v || *v == '\0') return true;
    char * end = nullptr;
    const double x = std::strtod(v, &end);
    if (end == v || (end && *end != '\0') || !std::isfinite(x) ||
        (lo_inclusive ? x < lo : x <= lo) || x >= hi) {
        err = std::string("NODATA:invalid-config:") + name;
        return false;
    }
    out = x;
    return true;
}

bool finite_all(const float * p, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(p[i])) return false;
    }
    return true;
}

double rel_frobenius_error(const float * a, const float * b, size_t n) {
    double num = 0.0;
    double den = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double d = static_cast<double>(a[i]) - static_cast<double>(b[i]);
        num += d * d;
        const double v = static_cast<double>(a[i]);
        den += v * v;
    }
    if (den <= 1e-30) {
        return num <= 1e-30 ? 0.0 : std::sqrt(num);
    }
    return std::sqrt(num / den);
}

bool fits_u16(uint32_t v) { return v <= 0xFFFFu; }

} // namespace

const char * codec_name(Codec c) noexcept {
    switch (c) {
        case Codec::Off:      return "off";
        case Codec::Identity: return "identity";
        case Codec::Strkv:    return "strkv";
        case Codec::Kvmp:     return "kvmp";
        case Codec::Kvre:     return "kvre";
        case Codec::Ptq:      return "ptq";
        case Codec::Mps:      return "mps";
    }
    return "invalid";
}

bool parse_codec(const char * s, Codec & out) noexcept {
    const std::string v = lower_trim(s ? s : "");
    if (v.empty() || v == "off" || v == "0" || v == "none") {
        out = Codec::Off;
        return true;
    }
    if (v == "identity" || v == "id" || v == "raw") {
        out = Codec::Identity;
        return true;
    }
    if (v == "strkv" || v == "str-kv" || v == "str_kv" || v == "strk") {
        out = Codec::Strkv;
        return true;
    }
    if (v == "kvmp" || v == "mixedprec" || v == "mixed-precision") {
        out = Codec::Kvmp;
        return true;
    }
    if (v == "kvre" || v == "rotentropy" || v == "rot-entropy") {
        out = Codec::Kvre;
        return true;
    }
    if (v == "ptq" || v == "polar" || v == "polarturboquant") {
        out = Codec::Ptq;
        return true;
    }
    if (v == "mps" || v == "mps-kv" || v == "mps_kv") {
        out = Codec::Mps;
        return true;
    }
    return false;
}

double effective_max_rel_error(const Config & cfg) noexcept {
    if (cfg.max_rel_error > 0.0 && cfg.max_rel_error < 1.0) {
        return cfg.max_rel_error;
    }
    switch (cfg.codec) {
        case Codec::Strkv: return 0.05;
        case Codec::Kvmp:  return 0.02;
        case Codec::Kvre:  return 0.02;
        case Codec::Ptq:   return 0.02;
        case Codec::Mps:   return 0.05;
        default:           return 0.0;
    }
}

bool config_valid(const Config & cfg, std::string * reason) {
    auto bad = [&](const std::string & r) {
        if (reason) *reason = r;
        return false;
    };
    if (!cfg.parse_error.empty()) return bad(cfg.parse_error);
    if (cfg.max_rel_error < 0.0 || cfg.max_rel_error >= 1.0 ||
        !std::isfinite(cfg.max_rel_error)) {
        return bad("NODATA:invalid-config:max_rel_error");
    }
    if (cfg.resident_block_size < 4 || cfg.resident_block_size > 256) {
        return bad("NODATA:invalid-config:resident_block_size");
    }
    if (cfg.recr_chunk_width < 8 || cfg.recr_chunk_width > 512 ||
        (cfg.recr_chunk_width & (cfg.recr_chunk_width - 1)) != 0) {
        return bad("NODATA:invalid-config:recr_chunk_width");
    }
    switch (cfg.codec) {
        case Codec::Off:
        case Codec::Identity:
            return true;
        case Codec::Strkv:
            if (cfg.strkv_max_candidates < 1 || cfg.strkv_max_candidates > 4096)
                return bad("NODATA:invalid-config:strkv_max_candidates");
            if (cfg.strkv_max_tt_rank_pairs < 1 || cfg.strkv_max_tt_rank_pairs > 6)
                return bad("NODATA:invalid-config:strkv_max_tt_rank_pairs");
            return true;
        case Codec::Kvmp:
            if (cfg.kvmp_tile_size < kvmp::kKvMpMinTileSize ||
                cfg.kvmp_tile_size > kvmp::kKvMpMaxTileSize ||
                (cfg.kvmp_tile_size & (cfg.kvmp_tile_size - 1)) != 0) {
                return bad("NODATA:invalid-config:kvmp_tile_size");
            }
            return true;
        case Codec::Kvre:
            if (cfg.kvre_block_size < 8 || cfg.kvre_block_size > kvrotent::kKvRotMaxBlockSize)
                return bad("NODATA:invalid-config:kvre_block_size");
            if (cfg.kvre_bits < kvrotent::kKvRotMinBits ||
                cfg.kvre_bits > kvrotent::kKvRotMaxBits) {
                return bad("NODATA:invalid-config:kvre_bits");
            }
            return true;
        case Codec::Ptq:
            if (cfg.ptq_block_size < 8 || cfg.ptq_block_size > ptq::kPtqMaxBlockSize)
                return bad("NODATA:invalid-config:ptq_block_size");
            return true;
        case Codec::Mps:
            if (cfg.mps_max_rank < 1 || cfg.mps_max_rank > 64)
                return bad("NODATA:invalid-config:mps_max_rank");
            if (cfg.mps_power_iters < 1 || cfg.mps_power_iters > 256)
                return bad("NODATA:invalid-config:mps_power_iters");
            return true;
    }
    return bad("NODATA:invalid-config:unknown-codec");
}

static bool parse_tuning_env(Config & c, std::string & err) {
    uint32_t kvre_bits = c.kvre_bits;
    if (!parse_bool_env("CYBER_LLAMA_KV_SEAM_STRICT", c.strict, err) ||
        !parse_bool_env("CYBER_LLAMA_KV_SEAM_STRKV_ALLOW_TT", c.strkv_allow_tt, err) ||
        !parse_bool_env("CYBER_LLAMA_KV_SEAM_KVMP_V2", c.kvmp_v2, err) ||
        !parse_bool_env("CYBER_LLAMA_KV_SEAM_KVRE_ADAPTIVE", c.kvre_adaptive, err) ||
        !parse_u32_env("CYBER_LLAMA_KV_SEAM_STRKV_CANDIDATES", 1, 4096, c.strkv_max_candidates, err) ||
        !parse_u32_env("CYBER_LLAMA_KV_SEAM_STRKV_TT_PAIRS", 1, 6, c.strkv_max_tt_rank_pairs, err) ||
        !parse_u32_env("CYBER_LLAMA_KV_SEAM_KVMP_TILE", kvmp::kKvMpMinTileSize, kvmp::kKvMpMaxTileSize, c.kvmp_tile_size, err) ||
        !parse_u32_env("CYBER_LLAMA_KV_SEAM_KVRE_BLOCK", 8, kvrotent::kKvRotMaxBlockSize, c.kvre_block_size, err) ||
        !parse_u32_env("CYBER_LLAMA_KV_SEAM_KVRE_BITS", kvrotent::kKvRotMinBits, kvrotent::kKvRotMaxBits, kvre_bits, err) ||
        !parse_u32_env("CYBER_LLAMA_KV_SEAM_PTQ_BLOCK", 8, ptq::kPtqMaxBlockSize, c.ptq_block_size, err) ||
        !parse_u32_env("CYBER_LLAMA_KV_SEAM_MPS_MAX_RANK", 1, 64, c.mps_max_rank, err) ||
        !parse_u32_env("CYBER_LLAMA_KV_SEAM_MPS_POWER_ITERS", 1, 256, c.mps_power_iters, err)) {
        return false;
    }
    c.kvre_bits = static_cast<uint8_t>(kvre_bits);
    return true;
}

Config recr_config_from_env() {
    Config c;
    std::string err;
    const char * raw = std::getenv("CYBER_LLAMA_KV_RECR_CODEC");
    if (!raw || *raw == '\0') {
        c.codec = Codec::Off;
        return c;
    }
    if (!parse_codec(raw, c.codec)) {
        c.codec = Codec::Off;
        c.parse_error = "NODATA:invalid-config:unknown-recr-codec";
        return c;
    }
    if (c.codec == Codec::Off) {
        return c;
    }
    if (!parse_double_env("CYBER_LLAMA_KV_RECR_MAX_REL_ERROR", 0.0, 1.0, true, c.max_rel_error, err)) {
        c.codec = Codec::Off;
        c.parse_error = err;
        return c;
    }
    uint32_t chunk = c.recr_chunk_width;
    if (!parse_u32_env("CYBER_LLAMA_KV_RECR_CHUNK", 8, 512, chunk, err) ||
        (chunk & (chunk - 1)) != 0) {
        c.codec = Codec::Off;
        c.parse_error = err.empty() ? "NODATA:invalid-config:CYBER_LLAMA_KV_RECR_CHUNK" : err;
        return c;
    }
    c.recr_chunk_width = chunk;
    if (!parse_tuning_env(c, err)) {
        c.codec = Codec::Off;
        c.parse_error = err;
        return c;
    }
    std::string reason;
    if (!config_valid(c, &reason)) {
        c.codec = Codec::Off;
        c.parse_error = reason;
    }
    return c;
}

Config config_from_env() {
    Config c;
    std::string err;
    const char * raw_res = std::getenv("CYBER_LLAMA_KV_RESIDENT_CODEC");
    const bool res_requested = raw_res && *raw_res != '\0';
    if (res_requested) {
        if (!parse_codec(raw_res, c.codec)) {
            c.codec = Codec::Off;
            c.parse_error = "NODATA:invalid-config:unknown-resident-codec";
            return c;
        }
        c.resident = c.codec != Codec::Off;
        if (!c.resident) {
            return c;
        }
    }
    const char * raw = std::getenv("CYBER_LLAMA_KV_SEAM_CODEC");
    if (!res_requested) {
        if (!raw || *raw == '\0') {
            c.codec = Codec::Off;
            return c;
        }
        if (!parse_codec(raw, c.codec)) {
            c.codec = Codec::Off;
            c.parse_error = "NODATA:invalid-config:unknown-codec";
            return c;
        }
        if (c.codec == Codec::Off) {
            return c;
        }
    }
    if (!parse_double_env("CYBER_LLAMA_KV_SEAM_MAX_REL_ERROR", 0.0, 1.0, true, c.max_rel_error, err)) {
        c.codec = Codec::Off;
        c.parse_error = err;
        return c;
    }
    if (!parse_tuning_env(c, err)) {
        c.codec = Codec::Off;
        c.resident = false;
        c.parse_error = err;
        return c;
    }
    if (!parse_u32_env("CYBER_LLAMA_KV_RESIDENT_BLOCK", 4, 256, c.resident_block_size, err)) {
        c.codec = Codec::Off;
        c.resident = false;
        c.parse_error = err;
        return c;
    }
    std::string reason;
    if (!config_valid(c, &reason)) {
        c.codec = Codec::Off;
        c.resident = false;
        c.parse_error = reason;
    }
    return c;
}

Engine::Engine() {
    configure(config_from_env());
}

Engine::Engine(const Config & cfg) {
    configure(cfg);
}

void Engine::configure(const Config & cfg) {
    cfg_ = cfg;
    stats_ = Stats{};
    last_reason_ = "OK";
    std::string reason;
    if (!config_valid(cfg_, &reason)) {
        stats_.enabled = false;
        stats_.codec = Codec::Off;
        stats_.codec_name = "off";
        stats_.status = reason;
        stats_.last_reason = reason;
        last_reason_ = reason;
        cfg_.codec = Codec::Off;
        return;
    }
    stats_.enabled = cfg_.codec != Codec::Off;
    stats_.codec = cfg_.codec;
    stats_.codec_name = codec_name(cfg_.codec);
    stats_.status = stats_.enabled ? "OK" : "OFF";
    stats_.resident = cfg_.resident && stats_.enabled;
}

bool Engine::enabled() const noexcept { return stats_.enabled; }
const Config & Engine::config() const noexcept { return cfg_; }
const Stats & Engine::stats() const noexcept { return stats_; }
const std::string & Engine::last_reason() const noexcept { return last_reason_; }

void Engine::disable(const std::string & reason) {
    stats_.enabled = false;
    stats_.status = reason;
    stats_.last_reason = reason;
    last_reason_ = reason;
    cfg_.codec = Codec::Off;
    cfg_.resident = false;
    stats_.codec = Codec::Off;
    stats_.codec_name = "off";
    stats_.resident = false;
}

void Engine::note_unsupported(const std::string & reason) {
    stats_.last_reason = reason;
    last_reason_ = reason;
}

void Engine::note_nonhost() {
    ++stats_.nonhost_buffer;
    note_unsupported("NODATA:non-host-kv-buffer");
}

void Engine::note_unsupported_type() {
    ++stats_.unsupported_type;
    note_unsupported("NODATA:unsupported-kv-tensor-type");
}

void Engine::note_shape_error() {
    ++stats_.shape_errors;
    note_unsupported("NODATA:kv-seam-shape-mismatch");
}

int32_t Engine::fail(const std::string & reason, bool counted_fallback) {
    stats_.last_reason = reason;
    last_reason_ = reason;
    if (counted_fallback) {
        ++stats_.fallback_calls;
    }
    if (cfg_.strict) {
        return -1;
    }
    return 0;
}

void Engine::resident_note_write(uint64_t cells) {
    ++stats_.resident_write_calls;
    stats_.resident_write_cells += cells;
}

void Engine::resident_note_read(uint64_t rows) {
    ++stats_.resident_read_calls;
    (void) rows;
}

void Engine::resident_note_encode(bool fallback, bool exact_raw, uint64_t cells, double rel) {
    ++stats_.resident_encode_calls;
    if (fallback) ++stats_.resident_fallback_calls;
    if (exact_raw) ++stats_.resident_raw_blocks;
    if (std::isfinite(rel) && rel > stats_.resident_rel_error_max) {
        stats_.resident_rel_error_max = rel;
    }
    (void) cells;
}

void Engine::resident_note_decode(uint64_t rows, uint64_t elements) {
    ++stats_.resident_decode_calls;
    stats_.resident_decode_elements += elements;
    (void) rows;
}

void Engine::resident_note_error(bool nonfinite, const std::string & reason) {
    ++stats_.resident_errors;
    if (nonfinite) ++stats_.resident_nonfinite;
    stats_.last_reason = reason;
    last_reason_ = reason;
    stats_.status = reason;
}

void Engine::resident_set_accounting(uint64_t bytes,
                                     uint64_t stock_bytes,
                                     uint64_t blocks_total,
                                     uint64_t blocks_initialized,
                                     uint64_t raw_blocks) {
    stats_.resident_bytes = bytes;
    stats_.resident_stock_bytes = stock_bytes;
    stats_.resident_blocks_total = blocks_total;
    stats_.resident_blocks_initialized = blocks_initialized;
    stats_.resident_raw_blocks = raw_blocks;
}

namespace {

void raw_store_from_f32(const float * data, size_t n, uint32_t stock_elem_bytes,
                        std::vector<uint8_t> & wire) {
    if (stock_elem_bytes == 2) {
        wire.resize(n * sizeof(ggml_fp16_t));
        ggml_fp32_to_fp16_row(data, reinterpret_cast<ggml_fp16_t *>(wire.data()), (int64_t) n);
    } else {
        wire.resize(n * sizeof(float));
        std::memcpy(wire.data(), data, n * sizeof(float));
    }
}

bool raw_load_to_f32(const uint8_t * wire, size_t wire_size, size_t n,
                     uint32_t stock_elem_bytes, std::vector<float> & out) {
    const size_t want = n * stock_elem_bytes;
    if (wire_size != want) return false;
    out.resize(n);
    if (stock_elem_bytes == 2) {
        ggml_fp16_to_fp32_row(reinterpret_cast<const ggml_fp16_t *>(wire), out.data(), (int64_t) n);
    } else {
        std::memcpy(out.data(), wire, n * sizeof(float));
    }
    return finite_all(out.data(), n);
}

} // namespace

int32_t Engine::encode_block(const float * data,
                             uint32_t rows,
                             uint32_t width,
                             uint16_t layer,
                             uint16_t head_dim,
                             uint16_t n_heads,
                             bool is_value,
                             uint32_t stock_elem_bytes,
                             std::vector<uint8_t> & wire,
                             bool & exact_raw,
                             double & rel_error) {
    exact_raw = false;
    rel_error = 0.0;
    wire.clear();
    if (!stats_.enabled || cfg_.codec == Codec::Off) {
        fail("NODATA:resident-disabled", false);
        return -1;
    }
    if (!data || rows == 0 || width == 0) {
        ++stats_.shape_errors;
        fail("NODATA:kv-seam-invalid-shape", true);
        return -1;
    }
    const uint64_t n64 = static_cast<uint64_t>(rows) * static_cast<uint64_t>(width);
    if (n64 == 0 || n64 > std::numeric_limits<size_t>::max() / sizeof(float)) {
        ++stats_.shape_errors;
        fail("RED:kv-seam-shape-overflow", true);
        return -1;
    }
    const size_t n = static_cast<size_t>(n64);
    if (stock_elem_bytes != 2 && stock_elem_bytes != 4) {
        ++stats_.unsupported_type;
        fail("NODATA:unsupported-kv-element-size", true);
        return -1;
    }
    if (!finite_all(data, n)) {
        ++stats_.nonfinite_input;
        fail("RED:kv-seam-non-finite-input", true);
        return -1;
    }

    auto emit_raw = [&]() -> int32_t {
        if (cfg_.codec != Codec::Identity) ++stats_.fallback_calls;
        raw_store_from_f32(data, n, stock_elem_bytes, wire);
        exact_raw = true;
        std::vector<float> dec;
        if (!raw_load_to_f32(wire.data(), wire.size(), n, stock_elem_bytes, dec)) {
            ++stats_.nonfinite_output;
            return fail("RED:kv-seam-non-finite-raw", true);
        }
        rel_error = cfg_.codec == Codec::Identity ? 0.0 : rel_frobenius_error(data, dec.data(), n);
        {
            std::vector<uint8_t> exact_wire(wire.begin(), wire.end());
            wire.swap(exact_wire);
        }
        return 0;
    };

    if (cfg_.codec == Codec::Identity) {
        return emit_raw();
    }

    const double eff = effective_max_rel_error(cfg_);
    std::string reason = "OK";
    switch (cfg_.codec) {
        case Codec::Strkv: {
            if (width > strkv::kStrKvMaxDim || rows > strkv::kStrKvMaxTokens || !fits_u16(layer)) {
                stats_.shape_errors++;
                fail("NODATA:strkv-shape-limit", true);
                return -1;
            }
            strkv::StrKvConfig sc;
            sc.allow_tt = cfg_.strkv_allow_tt;
            sc.allow_matrix = true;
            sc.allow_zero_base = true;
            sc.max_tt_rank_pairs = cfg_.strkv_max_tt_rank_pairs;
            sc.max_candidates = cfg_.strkv_max_candidates;
            sc.max_rel_error = eff;
            sc.min_ratio = 1.0;
            sc.allow_raw_fallback = false;
            sc.force_lossless = false;
            strkv::StrKvBlockView b;
            b.data = data;
            b.tokens = rows;
            b.dim = width;
            b.layer = layer;
            b.head = 0;
            b.kind = is_value ? strkv::StrKvKind::Value : strkv::StrKvKind::Key;
            b.t0 = 0;
            std::vector<strkv::StrKvBlockView> blocks{b};
            strkv::StrKvStats enc_st;
            const strkv::StrKvStatus es = strkv::str_kv_encode_blocks(blocks, sc, wire, &enc_st);
            if (es != strkv::StrKvStatus::Ok || wire.empty()) {
                reason = strkv::str_kv_status_reason(es);
                if (cfg_.strict) return fail(reason, true);
                return emit_raw();
            }
            break;
        }
        case Codec::Kvmp: {
            kvmp::KvMpConfig kc;
            kc.tile_size = cfg_.kvmp_tile_size;
            kc.row_width = width;
            kc.rotate = true;
            kc.allow_entropy = true;
            kc.allow_raw_tiles = true;
            kc.allow_raw_fallback = false;
            kc.max_rel_error = eff;
            kc.wire_version = cfg_.kvmp_v2 ? kvmp::kKvMpWireVersionExtended : kvmp::kKvMpWireVersion;
            kc.compact_metadata = cfg_.kvmp_v2;
            kc.allocator = cfg_.kvmp_v2 ? 1u : 0u;
            kvmp::KvMpStats enc_st;
            const kvmp::KvMpStatus es = kvmp::kv_mp_encode(data, n, kc, wire, &enc_st);
            if (es != kvmp::KvMpStatus::Ok || wire.empty()) {
                reason = kvmp::kv_mp_status_reason(es);
                if (cfg_.strict) return fail(reason, true);
                return emit_raw();
            }
            break;
        }
        case Codec::Kvre: {
            if (!fits_u16(width)) {
                stats_.shape_errors++;
                fail("NODATA:kvre-shape-limit", true);
                return -1;
            }
            kvrotent::KvRotConfig rc;
            rc.block_size = cfg_.kvre_block_size;
            rc.quant_mode = kvrotent::KvRotQuantMode::Symmetric;
            rc.bit_mode = cfg_.kvre_adaptive ? kvrotent::KvRotBitMode::Adaptive
                                             : kvrotent::KvRotBitMode::Fixed;
            rc.bits = cfg_.kvre_bits;
            rc.min_bits = kvrotent::kKvRotMinBits;
            rc.max_bits = cfg_.kvre_bits;
            rc.target_rel_error = eff;
            rc.rotate = true;
            rc.allow_entropy = true;
            rc.allow_outlier_split = true;
            rc.allow_raw_fallback = false;
            rc.lossless_raw = false;
            kvrotent::KvRotStats enc_st;
            const kvrotent::KvRotStatus es = kvrotent::kv_rot_encode(data, rows, width, rc, wire, &enc_st);
            if (es != kvrotent::KvRotStatus::Ok || wire.empty()) {
                reason = kvrotent::kv_rot_status_reason(es);
                if (cfg_.strict) return fail(reason, true);
                return emit_raw();
            }
            break;
        }
        case Codec::Ptq: {
            if (head_dim == 0 || n_heads == 0 ||
                static_cast<uint32_t>(head_dim) * static_cast<uint32_t>(n_heads) != width ||
                head_dim > ptq::kPtqMaxDim || !fits_u16(layer)) {
                stats_.shape_errors++;
                fail("NODATA:ptq-shape-mismatch", true);
                return -1;
            }
            ptq::PtqConfig pc;
            pc.block_size = cfg_.ptq_block_size;
            pc.dim = head_dim;
            pc.heads = n_heads;
            pc.layer_id = layer;
            pc.head_id = is_value ? 1u : 0u;
            pc.rotation_seed = 0x50545131u ^ (is_value ? 0x9e3779b9u : 0u);
            pc.rotation = ptq::PtqRotation::Auto;
            pc.mode = ptq::PtqQuantMode::Symmetric;
            pc.adaptive = true;
            pc.min_bits = 3;
            pc.max_bits = 6;
            pc.residual_bits = 2;
            pc.max_rel_error = eff;
            pc.enforce_error_budget = true;
            pc.allow_raw_fallback = false;
            ptq::PtqStats enc_st;
            const ptq::PtqStatus es = ptq::ptq_encode(data, n, pc, wire, &enc_st);
            if (es != ptq::PtqStatus::Ok || wire.empty()) {
                reason = ptq::ptq_status_reason(es);
                if (cfg_.strict) return fail(reason, true);
                return emit_raw();
            }
            break;
        }
        case Codec::Mps: {
            mps::MpsKvSeamConfig mc;
            mc.max_rank = cfg_.mps_max_rank;
            mc.power_iters = cfg_.mps_power_iters;
            mc.max_rel_error = eff;
            mc.dim = width;
            mc.lossless_fallback = false;
            mc.fallback_to_ckv2 = cfg_.allow_raw_fallback;
            mps::MpsKvSeamStats ms;
            const int32_t rc = mps::mps_kv_seam_compress_block(
                    data, rows, width, mc, wire, &ms);
            if (rc != 0 || wire.empty()) {
                reason = mps::mps_kv_seam_status_reason(
                        static_cast<mps::MpsKvSeamStatus>(rc));
                if (cfg_.strict) return fail(reason, true);
                return emit_raw();
            }
            break;
        }
        case Codec::Off:
        case Codec::Identity:
            return emit_raw();
    }

    // Verify decode + finiteness + error budget + real byte gain before storing.
    std::vector<float> dec;
    if (decode_block(wire.data(), wire.size(), rows, width, layer, head_dim, n_heads,
                     is_value, stock_elem_bytes, false, dec) != 0 ||
        dec.size() != n) {
        reason = last_reason();
        if (cfg_.strict) return fail(reason, true);
        return emit_raw();
    }
    if (wire.size() >= n * static_cast<size_t>(stock_elem_bytes)) {
        if (cfg_.strict) return fail("NODATA:kv-codec-no-gain-vs-stock", true);
        ++stats_.no_gain_calls;
        return emit_raw();
    }
    const double rel = rel_frobenius_error(data, dec.data(), n);
    if (!std::isfinite(rel) || rel > eff * 1.05 + 1e-6) {
        if (cfg_.strict) return fail("RED:kv-seam-error-budget-exceeded", true);
        return emit_raw();
    }
    exact_raw = false;
    rel_error = rel;
    // Exact-size wire: codec encoders assemble their output through growing
    // vectors, leaving up to ~2x unused tail capacity. In resident mode the
    // stored wire vector is the live memory; keeping geometric slack would
    // double counted and actual resident bytes (P2-KV2 KVRE 0.814 vs ~0.42
    // exact wire). Copy into an exact-size buffer before handing it back.
    {
        std::vector<uint8_t> exact_wire(wire.begin(), wire.end());
        wire.swap(exact_wire);
    }
    return 0;
}

int32_t Engine::decode_block(const uint8_t * wire,
                             size_t wire_size,
                             uint32_t rows,
                             uint32_t width,
                             uint16_t layer,
                             uint16_t head_dim,
                             uint16_t n_heads,
                             bool is_value,
                             uint32_t stock_elem_bytes,
                             bool exact_raw,
                             std::vector<float> & out) {
    out.clear();
    GGML_UNUSED(head_dim);
    GGML_UNUSED(n_heads);
    GGML_UNUSED(is_value);
    if (!wire || rows == 0 || width == 0) {
        return -1;
    }
    const uint64_t n64 = static_cast<uint64_t>(rows) * static_cast<uint64_t>(width);
    if (n64 == 0 || n64 > std::numeric_limits<size_t>::max() / sizeof(float)) {
        return -1;
    }
    const size_t n = static_cast<size_t>(n64);
    if (stock_elem_bytes != 2 && stock_elem_bytes != 4) {
        return -1;
    }
    if (exact_raw) {
        if (!raw_load_to_f32(wire, wire_size, n, stock_elem_bytes, out)) {
            return -1;
        }
        return 0;
    }
    if (!stats_.enabled || cfg_.codec == Codec::Off || cfg_.codec == Codec::Identity) {
        return -1;
    }
    const double eff = effective_max_rel_error(cfg_);
    std::string reason = "OK";
    switch (cfg_.codec) {
        case Codec::Strkv: {
            if (width > strkv::kStrKvMaxDim || rows > strkv::kStrKvMaxTokens || !fits_u16(layer)) {
                return -1;
            }
            strkv::StrKvConfig sc;
            sc.allow_tt = cfg_.strkv_allow_tt;
            sc.allow_matrix = true;
            sc.allow_zero_base = true;
            sc.max_tt_rank_pairs = cfg_.strkv_max_tt_rank_pairs;
            sc.max_candidates = cfg_.strkv_max_candidates;
            sc.max_rel_error = eff;
            sc.min_ratio = 1.0;
            sc.allow_raw_fallback = false;
            sc.force_lossless = false;
            std::vector<strkv::StrKvDecodedBlock> outb;
            strkv::StrKvStats dec_st;
            const strkv::StrKvStatus ds = strkv::str_kv_decode_blocks(wire, wire_size, sc, outb, &dec_st);
            if (ds != strkv::StrKvStatus::Ok || outb.size() != 1 || outb[0].data.size() != n) {
                return -1;
            }
            out = std::move(outb[0].data);
            break;
        }
        case Codec::Kvmp: {
            kvmp::KvMpStats dec_st;
            const kvmp::KvMpStatus ds = kvmp::kv_mp_decode(wire, wire_size, out, &dec_st);
            if (ds != kvmp::KvMpStatus::Ok || out.size() != n) {
                return -1;
            }
            break;
        }
        case Codec::Kvre: {
            uint32_t out_rows = 0, out_width = 0;
            kvrotent::KvRotStats dec_st;
            const kvrotent::KvRotStatus ds = kvrotent::kv_rot_decode(
                    wire, wire_size, out, &out_rows, &out_width, &dec_st);
            if (ds != kvrotent::KvRotStatus::Ok || out.size() != n ||
                out_rows != rows || out_width != width) {
                return -1;
            }
            break;
        }
        case Codec::Ptq: {
            ptq::PtqStats dec_st;
            const ptq::PtqStatus ds = ptq::ptq_decode(wire, wire_size, out, &dec_st);
            if (ds != ptq::PtqStatus::Ok || out.size() != n) {
                return -1;
            }
            break;
        }
        case Codec::Mps: {
            uint32_t out_rows = 0, out_width = 0;
            mps::MpsKvSeamStats ms;
            const int32_t rc = mps::mps_kv_seam_restore_block(
                    wire, wire_size, out, &out_rows, &out_width, &ms);
            if (rc != 0 || out.size() != n ||
                (out_width != 0 && (out_rows != rows || out_width != width))) {
                return -1;
            }
            break;
        }
        case Codec::Off:
        case Codec::Identity:
            return -1;
    }
    if (!finite_all(out.data(), n)) {
        return -1;
    }
    return 0;
}

int32_t Engine::transform(float * data,
                          uint32_t rows,
                          uint32_t width,
                          uint16_t layer,
                          uint16_t head_dim,
                          uint16_t n_heads,
                          bool is_value,
                          uint32_t stock_elem_bytes) {
    if (!stats_.enabled || cfg_.codec == Codec::Off) return 0;
    ++stats_.transform_calls;

    if (!data || rows == 0 || width == 0) {
        stats_.shape_errors++;
        return fail("NODATA:kv-seam-invalid-shape", true);
    }
    const uint64_t n64 = static_cast<uint64_t>(rows) * static_cast<uint64_t>(width);
    if (n64 == 0 || n64 > std::numeric_limits<size_t>::max() / sizeof(float)) {
        stats_.shape_errors++;
        return fail("RED:kv-seam-shape-overflow", true);
    }
    const size_t n = static_cast<size_t>(n64);
    if (stock_elem_bytes != 2 && stock_elem_bytes != 4) {
        stats_.unsupported_type++;
        return fail("NODATA:unsupported-kv-element-size", true);
    }

    stats_.input_cells += rows;
    stats_.raw_bytes += static_cast<uint64_t>(n) * 4u;
    stats_.stock_bytes += static_cast<uint64_t>(n) * stock_elem_bytes;

    if (!finite_all(data, n)) {
        stats_.nonfinite_input++;
        return fail("RED:kv-seam-non-finite-input", true);
    }

    if (cfg_.codec == Codec::Identity) {
        ++stats_.encode_calls;
        ++stats_.decode_calls;
        ++stats_.identity_checks;
        stats_.wire_bytes += static_cast<uint64_t>(n) * stock_elem_bytes;
        stats_.decoded_elements += n;
        stats_.last_rel_error = 0.0;
        return 0;
    }

    std::vector<uint8_t> wire;
    std::vector<float> decoded;
    std::string reason = "OK";
    const double eff = effective_max_rel_error(cfg_);

    switch (cfg_.codec) {
        case Codec::Strkv: {
            if (width > strkv::kStrKvMaxDim || rows > strkv::kStrKvMaxTokens || !fits_u16(layer)) {
                stats_.shape_errors++;
                return fail("NODATA:strkv-shape-limit", true);
            }
            strkv::StrKvConfig sc;
            sc.allow_tt = cfg_.strkv_allow_tt;
            sc.allow_matrix = true;
            sc.allow_zero_base = true;
            sc.max_tt_rank_pairs = cfg_.strkv_max_tt_rank_pairs;
            sc.max_candidates = cfg_.strkv_max_candidates;
            sc.max_rel_error = eff;
            sc.min_ratio = 1.0;
            sc.allow_raw_fallback = cfg_.allow_raw_fallback;
            sc.force_lossless = false;
            strkv::StrKvBlockView b;
            b.data = data;
            b.tokens = rows;
            b.dim = width;
            b.layer = layer;
            b.head = 0;
            b.kind = is_value ? strkv::StrKvKind::Value : strkv::StrKvKind::Key;
            b.t0 = 0;
            std::vector<strkv::StrKvBlockView> blocks{b};
            strkv::StrKvStats enc_st;
            const strkv::StrKvStatus es = strkv::str_kv_encode_blocks(blocks, sc, wire, &enc_st);
            if (es != strkv::StrKvStatus::Ok || wire.empty()) {
                reason = strkv::str_kv_status_reason(es);
                return fail(reason, true);
            }
            ++stats_.encode_calls;
            std::vector<strkv::StrKvDecodedBlock> out;
            strkv::StrKvStats dec_st;
            const strkv::StrKvStatus ds = strkv::str_kv_decode_blocks(wire.data(), wire.size(), sc, out, &dec_st);
            if (ds != strkv::StrKvStatus::Ok || out.size() != 1 || out[0].data.size() != n) {
                reason = strkv::str_kv_status_reason(ds);
                return fail(reason, true);
            }
            ++stats_.decode_calls;
            decoded = std::move(out[0].data);
            break;
        }
        case Codec::Kvmp: {
            kvmp::KvMpConfig kc;
            kc.tile_size = cfg_.kvmp_tile_size;
            kc.row_width = width;
            kc.rotate = true;
            kc.allow_entropy = true;
            kc.allow_raw_tiles = true;
            kc.allow_raw_fallback = cfg_.allow_raw_fallback;
            kc.max_rel_error = eff;
            kc.wire_version = cfg_.kvmp_v2 ? kvmp::kKvMpWireVersionExtended : kvmp::kKvMpWireVersion;
            kc.compact_metadata = cfg_.kvmp_v2;
            kc.allocator = cfg_.kvmp_v2 ? 1u : 0u;
            kvmp::KvMpStats enc_st;
            const kvmp::KvMpStatus es = kvmp::kv_mp_encode(data, n, kc, wire, &enc_st);
            if (es != kvmp::KvMpStatus::Ok || wire.empty()) {
                reason = kvmp::kv_mp_status_reason(es);
                return fail(reason, true);
            }
            ++stats_.encode_calls;
            kvmp::KvMpStats dec_st;
            const kvmp::KvMpStatus ds = kvmp::kv_mp_decode(wire.data(), wire.size(), decoded, &dec_st);
            if (ds != kvmp::KvMpStatus::Ok || decoded.size() != n) {
                reason = kvmp::kv_mp_status_reason(ds);
                return fail(reason, true);
            }
            ++stats_.decode_calls;
            break;
        }
        case Codec::Kvre: {
            if (!fits_u16(width)) {
                stats_.shape_errors++;
                return fail("NODATA:kvre-shape-limit", true);
            }
            kvrotent::KvRotConfig rc;
            rc.block_size = cfg_.kvre_block_size;
            rc.quant_mode = kvrotent::KvRotQuantMode::Symmetric;
            rc.bit_mode = cfg_.kvre_adaptive ? kvrotent::KvRotBitMode::Adaptive
                                             : kvrotent::KvRotBitMode::Fixed;
            rc.bits = cfg_.kvre_bits;
            rc.min_bits = kvrotent::kKvRotMinBits;
            rc.max_bits = cfg_.kvre_bits;
            rc.target_rel_error = eff;
            rc.rotate = true;
            rc.allow_entropy = true;
            rc.allow_outlier_split = true;
            rc.allow_raw_fallback = cfg_.allow_raw_fallback;
            rc.lossless_raw = false;
            kvrotent::KvRotStats enc_st;
            const kvrotent::KvRotStatus es = kvrotent::kv_rot_encode(data, rows, width, rc, wire, &enc_st);
            if (es != kvrotent::KvRotStatus::Ok || wire.empty()) {
                reason = kvrotent::kv_rot_status_reason(es);
                return fail(reason, true);
            }
            ++stats_.encode_calls;
            uint32_t out_rows = 0, out_width = 0;
            kvrotent::KvRotStats dec_st;
            const kvrotent::KvRotStatus ds = kvrotent::kv_rot_decode(
                    wire.data(), wire.size(), decoded, &out_rows, &out_width, &dec_st);
            if (ds != kvrotent::KvRotStatus::Ok || decoded.size() != n ||
                out_rows != rows || out_width != width) {
                reason = kvrotent::kv_rot_status_reason(ds);
                return fail(reason, true);
            }
            ++stats_.decode_calls;
            break;
        }
        case Codec::Ptq: {
            if (head_dim == 0 || n_heads == 0 ||
                static_cast<uint32_t>(head_dim) * static_cast<uint32_t>(n_heads) != width ||
                head_dim > ptq::kPtqMaxDim || !fits_u16(layer)) {
                stats_.shape_errors++;
                return fail("NODATA:ptq-shape-mismatch", true);
            }
            ptq::PtqConfig pc;
            pc.block_size = cfg_.ptq_block_size;
            pc.dim = head_dim;
            pc.heads = n_heads;
            pc.layer_id = layer;
            pc.head_id = is_value ? 1u : 0u;
            pc.rotation_seed = 0x50545131u ^ (is_value ? 0x9e3779b9u : 0u);
            pc.rotation = ptq::PtqRotation::Auto;
            pc.mode = ptq::PtqQuantMode::Symmetric;
            pc.adaptive = true;
            pc.min_bits = 3;
            pc.max_bits = 6;
            pc.residual_bits = 2;
            pc.max_rel_error = eff;
            pc.enforce_error_budget = true;
            pc.allow_raw_fallback = cfg_.allow_raw_fallback;
            ptq::PtqStats enc_st;
            const ptq::PtqStatus es = ptq::ptq_encode(data, n, pc, wire, &enc_st);
            if (es != ptq::PtqStatus::Ok || wire.empty()) {
                reason = ptq::ptq_status_reason(es);
                return fail(reason, true);
            }
            ++stats_.encode_calls;
            ptq::PtqStats dec_st;
            const ptq::PtqStatus ds = ptq::ptq_decode(wire.data(), wire.size(), decoded, &dec_st);
            if (ds != ptq::PtqStatus::Ok || decoded.size() != n) {
                reason = ptq::ptq_status_reason(ds);
                return fail(reason, true);
            }
            ++stats_.decode_calls;
            break;
        }
        case Codec::Mps: {
            mps::MpsKvSeamConfig mc;
            mc.max_rank = cfg_.mps_max_rank;
            mc.power_iters = cfg_.mps_power_iters;
            mc.max_rel_error = eff;
            mc.dim = width;
            mc.lossless_fallback = false;
            mc.fallback_to_ckv2 = cfg_.allow_raw_fallback;
            mps::MpsKvSeamStats ms;
            const int32_t rc = mps::mps_kv_seam_compress_block(
                    data, rows, width, mc, wire, &ms);
            if (rc != 0 || wire.empty()) {
                reason = mps::mps_kv_seam_status_reason(
                        static_cast<mps::MpsKvSeamStatus>(rc));
                return fail(reason, true);
            }
            ++stats_.encode_calls;
            uint32_t out_rows = 0, out_width = 0;
            const int32_t drc = mps::mps_kv_seam_restore_block(
                    wire.data(), wire.size(), decoded, &out_rows, &out_width, &ms);
            if (drc != 0 || decoded.size() != n ||
                (out_width != 0 && (out_rows != rows || out_width != width))) {
                reason = mps::mps_kv_seam_status_reason(
                        static_cast<mps::MpsKvSeamStatus>(drc));
                return fail(reason, true);
            }
            ++stats_.decode_calls;
            break;
        }
        case Codec::Off:
        case Codec::Identity:
            return 0;
    }

    if (!finite_all(decoded.data(), n)) {
        stats_.nonfinite_output++;
        return fail("RED:kv-seam-non-finite-output", true);
    }
    if (wire.size() >= static_cast<size_t>(n) * stock_elem_bytes) {
        ++stats_.no_gain_calls;
        return fail("NODATA:kv-codec-no-gain-vs-stock", false);
    }
    const double rel = rel_frobenius_error(data, decoded.data(), n);
    if (!std::isfinite(rel) || rel > eff * 1.05 + 1e-6) {
        return fail("RED:kv-seam-error-budget-exceeded", true);
    }
    std::memcpy(data, decoded.data(), n * sizeof(float));
    stats_.wire_bytes += wire.size();
    stats_.decoded_elements += n;
    stats_.last_rel_error = rel;
    if (rel > stats_.rel_error_max) stats_.rel_error_max = rel;
    stats_.rel_error_weighted_sum += rel * static_cast<double>(n);
    stats_.rel_error_mean = stats_.decoded_elements > 0
        ? stats_.rel_error_weighted_sum / static_cast<double>(stats_.decoded_elements)
        : 0.0;
    return 0;
}

namespace {

uint64_t recr_fnv1a64(const uint8_t * data, size_t n) {
    uint64_t h = 1469598103934665603ull;
    for (size_t i = 0; i < n; ++i) {
        h ^= static_cast<uint64_t>(data[i]);
        h *= 1099511628211ull;
    }
    return h;
}

void put_u32(std::vector<uint8_t> & b, uint32_t v) {
    for (int i = 0; i < 4; ++i) b.push_back(static_cast<uint8_t>((v >> (8 * i)) & 0xffu));
}

void put_u64(std::vector<uint8_t> & b, uint64_t v) {
    for (int i = 0; i < 8; ++i) b.push_back(static_cast<uint8_t>((v >> (8 * i)) & 0xffu));
}

void put_f32(std::vector<uint8_t> & b, float v) {
    uint32_t u = 0;
    std::memcpy(&u, &v, sizeof(u));
    put_u32(b, u);
}

uint32_t get_u32(const uint8_t * p) {
    uint32_t v = 0;
    for (int i = 0; i < 4; ++i) v |= static_cast<uint32_t>(p[i]) << (8 * i);
    return v;
}

uint64_t get_u64(const uint8_t * p) {
    uint64_t v = 0;
    for (int i = 0; i < 8; ++i) v |= static_cast<uint64_t>(p[i]) << (8 * i);
    return v;
}

} // namespace

int32_t recr_encode_chunk(Engine & eng,
                          const float * data,
                          uint32_t rows,
                          uint32_t width,
                          uint16_t layer,
                          uint32_t stock_elem_bytes,
                          std::vector<uint8_t> & chunk,
                          bool & exact_raw,
                          double & rel_error) {
    chunk.clear();
    exact_raw = false;
    rel_error = 0.0;
    if (!eng.enabled() || eng.config().codec == Codec::Off) return -1;
    if (!data || rows == 0 || width == 0) return -1;
    const uint64_t n64 = static_cast<uint64_t>(rows) * static_cast<uint64_t>(width);
    if (n64 == 0 || n64 > (1ull << 24)) return -1;
    std::vector<uint8_t> wire;
    const int32_t rc = eng.encode_block(data, rows, width, layer,
                                        static_cast<uint16_t>(width), 1u, false,
                                        stock_elem_bytes, wire, exact_raw, rel_error);
    if (rc != 0 || wire.empty()) return -1;
    const uint64_t wire_len = wire.size();
    const uint64_t max_wire = n64 * 8ull + 65536ull;
    if (wire_len > max_wire) return -1;
    std::vector<uint8_t> out;
    out.reserve(kRecrChunkHeaderBytes + wire_len);
    put_u32(out, kRecrChunkMagic);
    put_u32(out, kRecrChunkVersion);
    put_u32(out, static_cast<uint32_t>(eng.config().codec));
    put_u32(out, rows);
    put_u32(out, width);
    put_u32(out, stock_elem_bytes);
    put_u32(out, layer);
    put_u32(out, exact_raw ? 1u : 0u);
    put_f32(out, static_cast<float>(rel_error));
    put_u64(out, wire_len);
    // Digest covers the 44-byte header prefix (through wire_len) + wire bytes.
    std::vector<uint8_t> scratch;
    scratch.reserve(44 + wire.size());
    scratch.insert(scratch.end(), out.begin(), out.end());
    scratch.insert(scratch.end(), wire.begin(), wire.end());
    const uint64_t digest = recr_fnv1a64(scratch.data(), scratch.size());
    put_u64(out, digest);
    out.insert(out.end(), wire.begin(), wire.end());
    chunk.swap(out);
    return 0;
}

int32_t recr_decode_chunk(Engine & eng,
                          const uint8_t * chunk,
                          size_t chunk_size,
                          uint32_t rows,
                          uint32_t width,
                          uint16_t layer,
                          uint32_t stock_elem_bytes,
                          std::vector<float> & out) {
    out.clear();
    if (!chunk || chunk_size < kRecrChunkHeaderBytes || rows == 0 || width == 0) return -1;
    const uint32_t magic = get_u32(chunk + 0);
    const uint32_t ver = get_u32(chunk + 4);
    const uint32_t codec = get_u32(chunk + 8);
    const uint32_t h_rows = get_u32(chunk + 12);
    const uint32_t h_width = get_u32(chunk + 16);
    const uint32_t h_elem = get_u32(chunk + 20);
    const uint32_t h_layer = get_u32(chunk + 24);
    const uint32_t exact_raw = get_u32(chunk + 28);
    const uint64_t wire_len = get_u64(chunk + 36);
    const uint64_t digest = get_u64(chunk + 44);
    if (magic != kRecrChunkMagic || ver != kRecrChunkVersion || exact_raw > 1u) return -1;
    if (h_rows != rows || h_width != width || h_elem != stock_elem_bytes ||
        h_layer != layer || codec != static_cast<uint32_t>(eng.config().codec)) {
        return -1;
    }
    if (stock_elem_bytes != 2 && stock_elem_bytes != 4) return -1;
    const uint64_t n64 = static_cast<uint64_t>(rows) * static_cast<uint64_t>(width);
    if (n64 == 0 || n64 > (1ull << 24)) return -1;
    const uint64_t max_wire = n64 * 8ull + 65536ull;
    if (wire_len == 0 || wire_len > max_wire ||
        chunk_size != kRecrChunkHeaderBytes + static_cast<size_t>(wire_len)) {
        return -1;
    }
    std::vector<uint8_t> scratch;
    scratch.reserve((size_t) (44 + wire_len));
    scratch.insert(scratch.end(), chunk, chunk + 44);
    scratch.insert(scratch.end(), chunk + kRecrChunkHeaderBytes,
                   chunk + kRecrChunkHeaderBytes + (size_t) wire_len);
    if (recr_fnv1a64(scratch.data(), scratch.size()) != digest) return -1;
    const uint8_t * wire = chunk + kRecrChunkHeaderBytes;
    if (exact_raw != 0) {
        // Exact raw fallback is independent of the selected lossy codec; use
        // a fresh engine configured from the same codec config for the
        // exact_raw decode path.
        Engine raw_eng(eng.config());
        if (raw_eng.decode_block(wire, (size_t) wire_len, rows, width, layer,
                                 static_cast<uint16_t>(width), 1u, false,
                                 stock_elem_bytes, true, out) != 0) {
            out.clear();
            return -1;
        }
    } else {
        if (!eng.enabled() || eng.config().codec == Codec::Off ||
            eng.config().codec == Codec::Identity) {
            return -1;
        }
        if (eng.decode_block(wire, (size_t) wire_len, rows, width, layer,
                             static_cast<uint16_t>(width), 1u, false,
                             stock_elem_bytes, false, out) != 0) {
            out.clear();
            return -1;
        }
    }
    if (out.size() != (size_t) n64 || !finite_all(out.data(), out.size())) {
        out.clear();
        return -1;
    }
    return 0;
}

} // namespace kvseam
} // namespace cyber_llama
