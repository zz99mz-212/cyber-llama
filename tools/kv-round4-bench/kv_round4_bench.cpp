// R342 round-4 unified captured-KV codec benchmark.
//
// Compares the newest completed KV codecs against the established
// KVRE / KVQL / KVMP / RVQ / Lloyd-Max / ASTR / SHARD / SPTK baselines on the
// read-only R214 KVEX0001 capture (OBSERVED-CAPTURED) plus one explicit
// SYNTHETIC fixture. Every codec is measured end to end: wire bytes actually
// emitted, compression ratio, relative Frobenius error, MAE, max abs error and
// informational encode/decode timing. No raw KV tensor is serialized into the
// output; only hashes, shapes and aggregate metrics are emitted.
//
// Classical deterministic CPU numerics only (C++17 standard library plus the
// cyber_llama codec modules). No quantum, GPU or live-model-quality claim.
//
// Build (private scratch, single job):
//   g++ -std=c++17 -O2 -Wall -Wextra -Werror -Iinclude
//       tools/kv-round4-bench/kv_round4_bench.cpp
//       src/cyber/kv_quant_ladder.cpp src/cyber/kv_rot_entropy_codec.cpp
//       src/cyber/kv_mixed_precision_codec.cpp src/cyber/kv_rvq_codec.cpp
//       src/cyber/spectral_tensor_kv.cpp src/cyber/spectral_kernels.cpp
//       src/cyber/shard_kv.cpp src/cyber/kv_lloyd_max_codec.cpp
//       src/cyber/sptk_codec.cpp src/cyber/kv_calibrated_hybrid.cpp
//       src/cyber/kv_rotation_calibrator.cpp
//       -o /tmp/opencode/r342/bin/kv_round4_bench

#include "cyber_llama/kv_calibrated_hybrid.hpp"
#include "cyber_llama/kv_lloyd_max_codec.hpp"
#include "cyber_llama/kv_mixed_precision_codec.hpp"
#include "cyber_llama/kv_quant_ladder.hpp"
#include "cyber_llama/kv_rot_entropy_codec.hpp"
#include "cyber_llama/kv_rvq_codec.hpp"
#include "cyber_llama/shard_kv.hpp"
#include "cyber_llama/spectral_tensor_kv.hpp"
#include "cyber_llama/sptk_codec.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <vector>

namespace kvquant  = cyber_llama::kvquant;
namespace kvrotent = cyber_llama::kvrotent;
namespace kvmp     = cyber_llama::kvmp;
namespace kvrvq    = cyber_llama::kvrvq;
namespace astr     = cyber_llama::astr;
namespace shardkv  = cyber_llama::shardkv;
namespace kvlloyd  = cyber_llama::kvlloyd;
namespace sptk     = cyber_llama::sptk;
namespace kvch     = cyber_llama::kvch;
namespace kvrot    = cyber_llama::kvrot;

namespace {

// ---------------------------------------------------------------------------
// small utilities
// ---------------------------------------------------------------------------

std::string json_escape(const std::string & in) {
    std::string out;
    out.reserve(in.size() + 8);
    for (unsigned char ch : in) {
        switch (ch) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n";  break;
            case '\r': out += "\\r";  break;
            case '\t': out += "\\t";  break;
            default:
                if (ch < 0x20u) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(ch));
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(ch));
                }
                break;
        }
    }
    return out;
}

std::string q(const std::string & s) { return "\"" + json_escape(s) + "\""; }

std::string num(double v) {
    if (!std::isfinite(v)) return "null";
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.9g", v);
    return std::string(buf);
}

using Clock = std::chrono::steady_clock;

double ms_since(Clock::time_point t0) {
    const auto dt = Clock::now() - t0;
    return std::chrono::duration<double, std::milli>(dt).count();
}

std::string sha_hex(const void * data, size_t bytes) {
    return kvrotent::kv_rot_sha256_hex(data, bytes);
}

// ---------------------------------------------------------------------------
// block / result model
// ---------------------------------------------------------------------------

struct Block {
    std::string id;
    std::string capture_id;
    std::string suite;
    std::string label;       // OBSERVED-CAPTURED | SYNTHETIC
    std::string provenance;
    uint32_t    rows = 0;
    uint32_t    cols = 0;
    std::vector<float> data; // rows * cols, row-major
};

struct RowResult {
    std::string codec_id;
    std::string family;
    std::string block_id;
    std::string suite;
    std::string status;      // OBSERVED | NODATA:<reason> | RED:<reason>
    uint64_t    raw_bytes = 0;
    uint64_t    wire_bytes = 0;
    double      ratio = 0.0;
    double      rel_frobenius = 0.0;
    double      mae = 0.0;
    double      max_abs_error = 0.0;
    double      encode_ms = 0.0;
    double      decode_ms = 0.0;
    bool        repeat_bit_identical = false;
    std::string wire_sha256;
    std::string detail;

    // calibrated-hybrid controls (only filled for kvch_hybrid)
    bool   has_kvch_controls = false;
    std::string kvch_best_transform;
    std::string kvch_identity_transform;
    std::string kvch_calibrated_transform;
    uint64_t kvch_best_bytes = 0, kvch_identity_bytes = 0;
    uint64_t kvch_uniform_bytes = 0, kvch_calibrated_bytes = 0;
    double kvch_best_rel = 0.0, kvch_identity_rel = 0.0;
    double kvch_uniform_rel = 0.0, kvch_calibrated_rel = 0.0;
    std::string kvch_model_text;
};

struct Metrics {
    double rel_frobenius = 0.0;
    double mae = 0.0;
    double max_abs = 0.0;
};

Metrics compare(const std::vector<float> & orig, const std::vector<float> & dec) {
    Metrics m;
    const size_t n = std::min(orig.size(), dec.size());
    double se = 0.0, sa = 0.0, sum_abs = 0.0, max_abs = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double a = static_cast<double>(orig[i]);
        const double b = static_cast<double>(dec[i]);
        const double d = a - b;
        se += d * d;
        sa += a * a;
        const double ad = std::fabs(d);
        sum_abs += ad;
        if (ad > max_abs) max_abs = ad;
    }
    if (dec.size() != orig.size()) {
        m.rel_frobenius = std::numeric_limits<double>::infinity();
        return m;
    }
    m.rel_frobenius = sa > 0.0 ? std::sqrt(se / sa) : (se > 0.0 ? 1.0 : 0.0);
    m.mae = n ? sum_abs / static_cast<double>(n) : 0.0;
    m.max_abs = max_abs;
    return m;
}

RowResult base_result(const Block & b, const std::string & codec_id,
                      const std::string & family) {
    RowResult r;
    r.codec_id = codec_id;
    r.family = family;
    r.block_id = b.id;
    r.suite = b.suite;
    r.raw_bytes = static_cast<uint64_t>(b.data.size()) * 4u;
    return r;
}

void finish_observed(RowResult & r, const Block & b,
                     const std::vector<uint8_t> & wire,
                     const std::vector<float> & decoded,
                     bool repeat_ok, double enc_ms, double dec_ms) {
    const Metrics m = compare(b.data, decoded);
    r.status = "OBSERVED";
    r.wire_bytes = wire.size();
    r.ratio = wire.empty() ? 0.0 : static_cast<double>(r.raw_bytes) / static_cast<double>(wire.size());
    r.rel_frobenius = m.rel_frobenius;
    r.mae = m.mae;
    r.max_abs_error = m.max_abs;
    r.encode_ms = enc_ms;
    r.decode_ms = dec_ms;
    r.repeat_bit_identical = repeat_ok;
    r.wire_sha256 = wire.empty() ? std::string() : sha_hex(wire.data(), wire.size());
}

// ---------------------------------------------------------------------------
// codecs
// ---------------------------------------------------------------------------

RowResult run_kvql(const Block & b, const std::string & id, uint8_t bits) {
    RowResult r = base_result(b, id, "kv_quant_ladder");
    kvquant::KvQuantConfig cfg;
    cfg.block_size = 32;
    cfg.bits = bits;
    cfg.mode = kvquant::KvQuantMode::Symmetric;
    cfg.rotate = true;
    cfg.lossless_raw = false;
    if (!kvquant::kv_quant_config_valid(cfg)) {
        r.status = "NODATA:invalid-config";
        return r;
    }
    std::vector<uint8_t> wire, wire2;
    std::vector<float> dec;
    const auto t0 = Clock::now();
    auto st = kvquant::kv_quant_encode(b.data.data(), b.data.size(), cfg, wire, nullptr);
    const double enc = ms_since(t0);
    if (!kvquant::kv_quant_ok(st)) {
        r.status = std::string("NODATA:") + kvquant::kv_quant_status_reason(st);
        return r;
    }
    (void)kvquant::kv_quant_encode(b.data.data(), b.data.size(), cfg, wire2, nullptr);
    const auto t1 = Clock::now();
    st = kvquant::kv_quant_decode(wire.data(), wire.size(), dec, nullptr);
    const double decms = ms_since(t1);
    if (!kvquant::kv_quant_ok(st)) {
        r.status = std::string("RED:decode-failed:") + kvquant::kv_quant_status_reason(st);
        return r;
    }
    finish_observed(r, b, wire, dec, wire == wire2, enc, decms);
    return r;
}

RowResult run_kvre(const Block & b, const std::string & id, bool adaptive) {
    RowResult r = base_result(b, id, "kv_rot_entropy_codec");
    kvrotent::KvRotConfig cfg;
    cfg.block_size = 32;
    cfg.quant_mode = kvrotent::KvRotQuantMode::Symmetric;
    cfg.bit_mode = adaptive ? kvrotent::KvRotBitMode::Adaptive
                            : kvrotent::KvRotBitMode::Fixed;
    cfg.bits = 8;
    cfg.min_bits = 2;
    cfg.max_bits = 8;
    cfg.target_rel_error = 0.02;
    cfg.rotate = true;
    cfg.scale_format = kvrotent::KvRotScaleFormat::Auto;
    cfg.allow_entropy = true;
    cfg.allow_outlier_split = true;
    cfg.allow_raw_fallback = true;
    std::string reason;
    if (!kvrotent::kv_rot_config_valid(cfg, &reason)) {
        r.status = "NODATA:invalid-config:" + reason;
        return r;
    }
    std::vector<uint8_t> wire, wire2;
    std::vector<float> dec;
    const auto t0 = Clock::now();
    auto st = kvrotent::kv_rot_encode(b.data.data(), b.rows, b.cols, cfg, wire, nullptr);
    const double enc = ms_since(t0);
    if (!kvrotent::kv_rot_ok(st)) {
        r.status = std::string("NODATA:") + kvrotent::kv_rot_status_reason(st);
        return r;
    }
    (void)kvrotent::kv_rot_encode(b.data.data(), b.rows, b.cols, cfg, wire2, nullptr);
    const auto t1 = Clock::now();
    st = kvrotent::kv_rot_decode(wire.data(), wire.size(), dec, nullptr, nullptr, nullptr);
    const double decms = ms_since(t1);
    if (!kvrotent::kv_rot_ok(st)) {
        r.status = std::string("RED:decode-failed:") + kvrotent::kv_rot_status_reason(st);
        return r;
    }
    finish_observed(r, b, wire, dec, wire == wire2, enc, decms);
    return r;
}

RowResult run_kvmp(const Block & b, const std::string & id, bool optimized) {
    RowResult r = base_result(b, id, "kv_mixed_precision_codec");
    kvmp::KvMpConfig cfg;
    cfg.tile_size = 64;
    cfg.row_width = b.cols;
    cfg.rotate = true;
    cfg.allow_entropy = true;
    cfg.allow_raw_tiles = true;
    cfg.allow_raw_fallback = true;
    cfg.max_rel_error = 0.02;
    cfg.allocator = optimized ? 1 : 0;
    std::string reason;
    if (!kvmp::kv_mp_config_valid(cfg, &reason)) {
        r.status = "NODATA:invalid-config:" + reason;
        return r;
    }
    std::vector<uint8_t> wire, wire2;
    std::vector<float> dec;
    const auto t0 = Clock::now();
    auto st = kvmp::kv_mp_encode(b.data.data(), b.data.size(), cfg, wire, nullptr);
    const double enc = ms_since(t0);
    if (!kvmp::kv_mp_ok(st)) {
        r.status = std::string("NODATA:") + kvmp::kv_mp_status_reason(st);
        return r;
    }
    (void)kvmp::kv_mp_encode(b.data.data(), b.data.size(), cfg, wire2, nullptr);
    const auto t1 = Clock::now();
    st = kvmp::kv_mp_decode(wire.data(), wire.size(), dec, nullptr);
    const double decms = ms_since(t1);
    if (!kvmp::kv_mp_ok(st)) {
        r.status = std::string("RED:decode-failed:") + kvmp::kv_mp_status_reason(st);
        return r;
    }
    finish_observed(r, b, wire, dec, wire == wire2, enc, decms);
    return r;
}

RowResult run_rvq(const Block & b, const std::string & id) {
    RowResult r = base_result(b, id, "kv_rvq_codec");
    kvrvq::KvRvqConfig cfg;
    cfg.row_width = b.cols;
    cfg.sub_dim = 8;
    cfg.subquantizers = 8;
    cfg.stages = 2;
    cfg.bits = 4;
    cfg.max_iters = 6;
    cfg.rotate = true;
    cfg.adaptive_stages = false;
    cfg.exact_fallback = true;
    cfg.max_rel_error = 0.0;
    std::string reason;
    if (!kvrvq::kv_rvq_config_valid(cfg, &reason)) {
        r.status = "NODATA:invalid-config:" + reason;
        return r;
    }
    std::vector<uint8_t> wire, wire2;
    std::vector<float> dec;
    const auto t0 = Clock::now();
    auto st = kvrvq::kv_rvq_encode(b.data.data(), b.data.size(), cfg, wire, nullptr);
    const double enc = ms_since(t0);
    if (!kvrvq::kv_rvq_ok(st)) {
        r.status = std::string("NODATA:") + kvrvq::kv_rvq_status_reason(st);
        return r;
    }
    (void)kvrvq::kv_rvq_encode(b.data.data(), b.data.size(), cfg, wire2, nullptr);
    const auto t1 = Clock::now();
    st = kvrvq::kv_rvq_decode(wire.data(), wire.size(), dec, nullptr);
    const double decms = ms_since(t1);
    if (!kvrvq::kv_rvq_ok(st)) {
        r.status = std::string("RED:decode-failed:") + kvrvq::kv_rvq_status_reason(st);
        return r;
    }
    finish_observed(r, b, wire, dec, wire == wire2, enc, decms);
    return r;
}

RowResult run_astr(const Block & b, const std::string & id) {
    RowResult r = base_result(b, id, "spectral_tensor_kv");
    astr::AstrConfig cfg;
    cfg.max_rank = 16;
    cfg.min_rank = 0;
    cfg.enforce_error_budget = true;
    cfg.max_rel_error = 0.05;
    cfg.lossless_fallback = true;
    if (!astr::astr_config_valid(cfg)) {
        r.status = "NODATA:invalid-config";
        return r;
    }
    std::vector<uint8_t> wire, wire2;
    std::vector<float> dec;
    const auto t0 = Clock::now();
    int32_t rc = astr::astr_kv_compress(b.data.data(), b.rows, b.cols, nullptr, cfg, wire, nullptr);
    const double enc = ms_since(t0);
    if (rc != 0) {
        r.status = std::string("NODATA:") + astr::astr_status_reason(rc);
        return r;
    }
    (void)astr::astr_kv_compress(b.data.data(), b.rows, b.cols, nullptr, cfg, wire2, nullptr);
    const auto t1 = Clock::now();
    rc = astr::astr_kv_decompress(wire.data(), wire.size(), dec, nullptr, nullptr, nullptr);
    const double decms = ms_since(t1);
    if (rc != 0) {
        r.status = std::string("RED:decode-failed:") + astr::astr_status_reason(rc);
        return r;
    }
    finish_observed(r, b, wire, dec, wire == wire2, enc, decms);
    return r;
}

RowResult run_shard(const Block & b, const std::string & id) {
    RowResult r = base_result(b, id, "shard_kv");
    shardkv::ShardKvConfig cfg;
    cfg.max_rank = 8;
    cfg.group_size = 32;
    cfg.target_residual_bits = 4.0;
    cfg.rotate = true;
    cfg.max_rel_error = 0.05;
    cfg.max_dim = std::max<uint32_t>(512, b.cols);
    if (!shardkv::shard_kv_config_valid(cfg)) {
        r.status = "NODATA:invalid-config";
        return r;
    }
    std::vector<uint8_t> wire, wire2;
    std::vector<float> dec;
    shardkv::ShardKvStats st;
    const auto t0 = Clock::now();
    auto sc = shardkv::shard_kv_encode(b.data.data(), b.rows, b.cols, nullptr, cfg, wire, &st);
    const double enc = ms_since(t0);
    if (!shardkv::shard_kv_ok(sc)) {
        r.status = std::string("NODATA:") + shardkv::shard_kv_status_reason(sc);
        return r;
    }
    (void)shardkv::shard_kv_encode(b.data.data(), b.rows, b.cols, nullptr, cfg, wire2, nullptr);
    const auto t1 = Clock::now();
    sc = shardkv::shard_kv_decode(wire.data(), wire.size(), dec, nullptr, nullptr, nullptr);
    const double decms = ms_since(t1);
    if (!shardkv::shard_kv_ok(sc)) {
        r.status = std::string("RED:decode-failed:") + shardkv::shard_kv_status_reason(sc);
        return r;
    }
    finish_observed(r, b, wire, dec, wire == wire2, enc, decms);
    return r;
}

RowResult run_lloyd(const Block & b, const std::string & id) {
    RowResult r = base_result(b, id, "kv_lloyd_max_codec");
    kvlloyd::LloydConfig cfg;
    cfg.row_width = b.cols;
    cfg.levels = 256;
    cfg.max_iters = 16;
    cfg.init = kvlloyd::LloydInit::Gaussian;
    cfg.scope = kvlloyd::LloydScope::Shared;
    cfg.rotate = false;
    cfg.exact_fallback = true;
    cfg.max_rel_error = 0.0;
    std::string reason;
    if (!kvlloyd::lloyd_config_valid(cfg, &reason)) {
        r.status = "NODATA:invalid-config:" + reason;
        return r;
    }
    std::vector<uint8_t> wire, wire2;
    std::vector<float> dec;
    const auto t0 = Clock::now();
    auto st = kvlloyd::lloyd_encode(b.data.data(), b.data.size(), cfg, wire, nullptr);
    const double enc = ms_since(t0);
    if (!kvlloyd::lloyd_ok(st)) {
        r.status = std::string("NODATA:") + kvlloyd::lloyd_status_reason(st);
        return r;
    }
    (void)kvlloyd::lloyd_encode(b.data.data(), b.data.size(), cfg, wire2, nullptr);
    const auto t1 = Clock::now();
    st = kvlloyd::lloyd_decode(wire.data(), wire.size(), dec, nullptr);
    const double decms = ms_since(t1);
    if (!kvlloyd::lloyd_ok(st)) {
        r.status = std::string("RED:decode-failed:") + kvlloyd::lloyd_status_reason(st);
        return r;
    }
    finish_observed(r, b, wire, dec, wire == wire2, enc, decms);
    return r;
}

RowResult run_sptk(const Block & b, const std::string & id) {
    RowResult r = base_result(b, id, "sptk_codec");
    sptk::SptkConfig cfg;
    cfg.transform = sptk::SptkTransform::Hadamard2D;
    cfg.lattice = sptk::SptkLattice::E8;
    cfg.base_rank = 2;
    cfg.group_size = 32;
    cfg.avg_bits = 4;
    cfg.max_rel_error = 0.05;
    cfg.lossless_fallback = true;
    std::string reason;
    if (!sptk::sptk_config_valid(cfg, &reason)) {
        r.status = "NODATA:invalid-config:" + reason;
        return r;
    }
    std::vector<uint8_t> wire, wire2;
    std::vector<float> dec;
    sptk::SptkStats st;
    const auto t0 = Clock::now();
    auto sc = sptk::sptk_encode(b.data.data(), b.rows, b.cols, cfg, wire, &st);
    const double enc = ms_since(t0);
    if (!sptk::sptk_ok(sc)) {
        r.status = std::string("NODATA:") + sptk::sptk_status_reason(sc);
        return r;
    }
    (void)sptk::sptk_encode(b.data.data(), b.rows, b.cols, cfg, wire2, nullptr);
    const auto t1 = Clock::now();
    sc = sptk::sptk_decode(wire.data(), wire.size(), dec, nullptr);
    const double decms = ms_since(t1);
    if (!sptk::sptk_ok(sc)) {
        r.status = std::string("RED:decode-failed:") + sptk::sptk_status_reason(sc);
        return r;
    }
    finish_observed(r, b, wire, dec, wire == wire2, enc, decms);
    if (st.lossless) r.detail = "sptk raw exact fallback (lossless)";
    return r;
}

RowResult run_kvch(const Block & b, const std::string & id) {
    RowResult r = base_result(b, id, "kv_calibrated_hybrid");
    kvch::HybridConfig cfg;
    cfg.transform_dim = std::min<uint32_t>(64, b.cols);
    cfg.quant_block = 32;
    cfg.calib_bits = 4;
    cfg.use_calibrator_search = true;
    cfg.include_identity = true;
    cfg.include_hadamard = true;
    cfg.include_block_hadamard = true;
    cfg.include_random = true;
    cfg.include_channel_scale = true;
    cfg.random_seeds = 1;
    // Bounded inner grid so the benchmark stays a single-job, small run.
    cfg.kvmp_tile_sizes = {64};
    cfg.kvmp_error_bounds = {0.02};
    cfg.kvre_block_sizes = {32};
    cfg.kvre_bits = {8};
    cfg.kvre_adaptive = false;
    cfg.allow_outlier_split = true;
    cfg.outlier_sigmas = {4.0};
    cfg.max_rel_error = 0.02;
    std::string reason;
    if (!kvch::hybrid_config_valid(cfg, &reason)) {
        r.status = "NODATA:invalid-config:" + reason;
        return r;
    }
    kvch::HybridModel model;
    const auto t0 = Clock::now();
    auto st = kvch::kv_ch_train(b.data.data(), b.rows, b.cols, cfg, model);
    const double enc = ms_since(t0);
    if (!kvch::kv_ch_ok(st)) {
        r.status = std::string("NODATA:") + kvch::kv_ch_status_reason(st);
        return r;
    }
    std::vector<uint8_t> wire, wire2;
    std::vector<float> dec;
    kvch::HybridStats stats;
    st = kvch::kv_ch_encode(b.data.data(), b.rows, b.cols, model, wire, &stats);
    if (!kvch::kv_ch_ok(st)) {
        r.status = std::string("NODATA:") + kvch::kv_ch_status_reason(st);
        return r;
    }
    (void)kvch::kv_ch_encode(b.data.data(), b.rows, b.cols, model, wire2, nullptr);
    const auto t1 = Clock::now();
    st = kvch::kv_ch_decode(wire.data(), wire.size(), dec, nullptr, nullptr, nullptr, kvch::DecodeLimits{});
    const double decms = ms_since(t1);
    if (!kvch::kv_ch_ok(st)) {
        r.status = std::string("RED:decode-failed:") + kvch::kv_ch_status_reason(st);
        return r;
    }
    finish_observed(r, b, wire, dec, wire == wire2, enc, decms);
    r.has_kvch_controls = true;
    r.kvch_best_transform = kvrot::transform_kind_name(model.best.transform.kind);
    r.kvch_identity_transform = kvrot::transform_kind_name(model.identity_control.transform.kind);
    r.kvch_calibrated_transform = kvrot::transform_kind_name(model.calibrated_control.transform.kind);
    r.kvch_best_bytes = model.best.wire_bytes;
    r.kvch_identity_bytes = model.identity_control.wire_bytes;
    r.kvch_uniform_bytes = model.uniform_control.wire_bytes;
    r.kvch_calibrated_bytes = model.calibrated_control.wire_bytes;
    r.kvch_best_rel = model.best.rel_frobenius;
    r.kvch_identity_rel = model.identity_control.rel_frobenius;
    r.kvch_uniform_rel = model.uniform_control.rel_frobenius;
    r.kvch_calibrated_rel = model.calibrated_control.rel_frobenius;
    r.kvch_model_text = kvch::kv_ch_model_text(model);
    return r;
}

struct CodecSpec {
    std::string id;
    std::string family;
    std::string config;
};

const std::vector<CodecSpec> & registry() {
    static const std::vector<CodecSpec> reg = {
        {"kvql_8b", "kv_quant_ladder", "block=32 bits=8 symmetric rotate=1"},
        {"kvql_4b", "kv_quant_ladder", "block=32 bits=4 symmetric rotate=1"},
        {"kvre_8b", "kv_rot_entropy_codec", "block=32 fixed bits=8 symmetric rotate=1 entropy=1 outlier=1"},
        {"kvre_adaptive", "kv_rot_entropy_codec", "block=32 adaptive 2..8 target_rel=0.02 rotate=1"},
        {"kvmp_default", "kv_mixed_precision_codec", "tile=64 rotate=1 max_rel=0.02 allocator=0"},
        {"kvmp_opt", "kv_mixed_precision_codec", "tile=64 rotate=1 max_rel=0.02 allocator=1 (downgrade refinement)"},
        {"rvq_2s_4b", "kv_rvq_codec", "sub_dim=8 subquantizers=8 stages=2 bits=4 rotate=1 iters=6"},
        {"astr_r16", "spectral_tensor_kv", "max_rank=16 min_rank=0 max_rel=0.05 lossless_fallback=1"},
        {"shard_r8", "shard_kv", "max_rank=8 group=32 residual_bits=4 rotate=1 max_rel=0.05"},
        {"lloyd_8b_shared", "kv_lloyd_max_codec", "levels=256 shared gaussian init iters=16 rotate=0"},
        {"sptk_e8_4b", "sptk_codec", "hadamard2d e8 base_rank=2 group=32 avg_bits=4 max_rel=0.05"},
        {"kvch_hybrid", "kv_calibrated_hybrid", "transform_dim=min(64,W) calib_bits=4 kvmp{64,0.02} kvre{32,8} outlier_sigma=4 budget=0.02"},
    };
    return reg;
}

RowResult run_codec(const Block & b, const CodecSpec & spec) {
    if (spec.id == "kvql_8b") return run_kvql(b, spec.id, 8);
    if (spec.id == "kvql_4b") return run_kvql(b, spec.id, 4);
    if (spec.id == "kvre_8b") return run_kvre(b, spec.id, false);
    if (spec.id == "kvre_adaptive") return run_kvre(b, spec.id, true);
    if (spec.id == "kvmp_default") return run_kvmp(b, spec.id, false);
    if (spec.id == "kvmp_opt") return run_kvmp(b, spec.id, true);
    if (spec.id == "rvq_2s_4b") return run_rvq(b, spec.id);
    if (spec.id == "astr_r16") return run_astr(b, spec.id);
    if (spec.id == "shard_r8") return run_shard(b, spec.id);
    if (spec.id == "lloyd_8b_shared") return run_lloyd(b, spec.id);
    if (spec.id == "sptk_e8_4b") return run_sptk(b, spec.id);
    if (spec.id == "kvch_hybrid") return run_kvch(b, spec.id);
    RowResult r = base_result(b, spec.id, spec.family);
    r.status = "NODATA:unknown-codec-id";
    return r;
}

// ---------------------------------------------------------------------------
// KVEX0001 capture parsing (read-only, bounded)
// ---------------------------------------------------------------------------

struct CaptureSlot {
    uint32_t attn_slot = 0;
    uint32_t rows = 0;
    uint32_t cols = 0;
    std::vector<float> keys;
    std::vector<float> values;
};

struct Capture {
    std::string status = "NODATA:capture-missing-or-unreadable";
    std::string path;
    uint64_t file_bytes = 0;
    std::string sha256;
    uint32_t slots = 0, cells = 0, n_head_kv = 0, head_dim = 0, v_trans = 0;
    std::vector<CaptureSlot> layers;
};

uint32_t rd_u32(const uint8_t * p) {
    return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
}

Capture load_capture(const std::string & path) {
    Capture cap;
    cap.path = path;
    std::ifstream f(path, std::ios::binary);
    if (!f) return cap;
    std::vector<uint8_t> bytes((std::istreambuf_iterator<char>(f)),
                               std::istreambuf_iterator<char>());
    cap.file_bytes = bytes.size();
    if (bytes.size() < 8 + 7 * 4 || std::memcmp(bytes.data(), "KVEX0001", 8) != 0) {
        cap.status = "RED:capture-bad-magic-or-truncated";
        return cap;
    }
    cap.sha256 = sha_hex(bytes.data(), bytes.size());
    const uint8_t * p = bytes.data() + 8;
    const uint32_t version = rd_u32(p);
    cap.slots = rd_u32(p + 4);
    cap.cells = rd_u32(p + 8);
    cap.n_head_kv = rd_u32(p + 12);
    cap.head_dim = rd_u32(p + 16);
    cap.v_trans = rd_u32(p + 20);
    const uint32_t reserved = rd_u32(p + 24);
    if (version != 1 || reserved != 0 || cap.slots == 0 || cap.slots > 256 ||
        cap.cells == 0 || cap.cells > (1u << 20) || cap.n_head_kv == 0 ||
        cap.head_dim == 0) {
        cap.status = "RED:capture-header-invalid";
        return cap;
    }
    size_t off = 8 + 7 * 4;
    const uint64_t cols64 = static_cast<uint64_t>(cap.n_head_kv) * cap.head_dim;
    for (uint32_t s = 0; s < cap.slots; ++s) {
        if (off + 12 > bytes.size()) { cap.status = "RED:capture-truncated-slot-header"; return cap; }
        CaptureSlot sl;
        sl.attn_slot = rd_u32(bytes.data() + off);
        sl.rows = rd_u32(bytes.data() + off + 4);
        sl.cols = rd_u32(bytes.data() + off + 8);
        off += 12;
        if (sl.cols != cols64 || sl.rows != cap.cells) {
            cap.status = "RED:capture-slot-shape-mismatch";
            return cap;
        }
        const uint64_t elems = static_cast<uint64_t>(sl.rows) * sl.cols;
        const uint64_t need = elems * 4ull * 2ull;
        if (off + need > bytes.size()) { cap.status = "RED:capture-truncated-slot-data"; return cap; }
        sl.keys.resize(elems);
        sl.values.resize(elems);
        std::memcpy(sl.keys.data(), bytes.data() + off, elems * 4ull);
        off += elems * 4ull;
        std::memcpy(sl.values.data(), bytes.data() + off, elems * 4ull);
        off += elems * 4ull;
        cap.layers.push_back(std::move(sl));
    }
    if (off != bytes.size()) {
        cap.status = "RED:capture-trailing-bytes";
        return cap;
    }
    cap.status = "OBSERVED";
    return cap;
}

// ---------------------------------------------------------------------------
// fixtures
// ---------------------------------------------------------------------------

std::vector<float> capture_slice(const CaptureSlot & sl, const std::vector<float> & src,
                                 uint32_t token) {
    std::vector<float> row(sl.cols);
    std::memcpy(row.data(), src.data() + static_cast<size_t>(token) * sl.cols,
                static_cast<size_t>(sl.cols) * 4u);
    return row;
}

void add_captured_blocks(const Capture & cap, std::vector<Block> & blocks,
                         const std::string & capture_id,
                         const std::string & suite_suffix,
                         uint32_t max_slots, bool include_pooled) {
    if (cap.status != "OBSERVED") return;
    const std::string provenance =
        "OBSERVED:captured-KV:capture=" + capture_id +
        ":extract_sha256=" + cap.sha256 +
        ":slots=" + std::to_string(cap.slots) + ":cells=" + std::to_string(cap.cells);
    uint32_t used = 0;
    for (const CaptureSlot & sl : cap.layers) {
        if (max_slots != 0 && used >= max_slots) break;
        ++used;
        for (int role = 0; role < 2; ++role) {
            const std::vector<float> & src = role == 0 ? sl.keys : sl.values;
            const char * rname = role == 0 ? "K" : "V";
            const std::string pre = "slot" + std::to_string(sl.attn_slot) + "_" + rname;
            // flat token rows: first, middle, last
            const uint32_t idx[3] = {0, sl.rows / 2, sl.rows - 1};
            for (uint32_t t : idx) {
                Block b;
                b.id = capture_id + "_" + pre + "_t" +
                       (t < 10 ? "00" : t < 100 ? "0" : "") + std::to_string(t);
                b.capture_id = capture_id;
                b.suite = "flat-token-row" + suite_suffix;
                b.label = "OBSERVED-CAPTURED";
                b.provenance = provenance;
                b.rows = 1;
                b.cols = sl.cols;
                b.data = capture_slice(sl, src, t);
                blocks.push_back(std::move(b));
            }
            // full layer-role matrix
            Block m;
            m.id = capture_id + "_" + pre + "_matrix";
            m.capture_id = capture_id;
            m.suite = "layer-matrix" + suite_suffix;
            m.label = "OBSERVED-CAPTURED";
            m.provenance = provenance;
            m.rows = sl.rows;
            m.cols = sl.cols;
            m.data = src;
            blocks.push_back(std::move(m));
        }
    }
    if (!include_pooled) return;
    // pooled: stack every slot's rows for one role into a single matrix
    for (int role = 0; role < 2; ++role) {
        Block pooled;
        pooled.id = capture_id + std::string("_pooled_") + (role == 0 ? "K" : "V");
        pooled.capture_id = capture_id;
        pooled.suite = "pooled-matrix" + suite_suffix;
        pooled.label = "OBSERVED-CAPTURED";
        pooled.provenance = provenance;
        pooled.cols = cap.layers.front().cols;
        for (const CaptureSlot & sl : cap.layers) {
            const std::vector<float> & src = role == 0 ? sl.keys : sl.values;
            pooled.data.insert(pooled.data.end(), src.begin(), src.end());
            pooled.rows += sl.rows;
        }
        blocks.push_back(std::move(pooled));
    }
}

void add_synthetic_block(std::vector<Block> & blocks) {
    // Deterministic seeded mixture: dense gaussian-ish + two heavy channels +
    // a low-rank trend. Proof obligation only, never a model-quality claim.
    uint64_t state = 0x5233343253564E31ULL; // "R342SVN1"
    auto next = [&state]() {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        return state;
    };
    Block b;
    b.id = "syn_8x64_mixture";
    b.capture_id = "synthetic";
    b.suite = "synthetic";
    b.label = "SYNTHETIC";
    b.provenance = "SYNTHETIC:seeded-xorshift64:seed=0x5233343253564E31";
    b.rows = 8;
    b.cols = 64;
    b.data.resize(static_cast<size_t>(b.rows) * b.cols);
    for (uint32_t r = 0; r < b.rows; ++r) {
        for (uint32_t c = 0; c < b.cols; ++c) {
            const double u = static_cast<double>(next() >> 11) /
                             static_cast<double>(1ull << 53);
            double v = (u - 0.5) * 2.0;
            if (c == 3 || c == 41) v *= 8.0;            // heavy channels
            v += 0.35 * std::sin(0.23 * static_cast<double>(r * b.cols + c));
            b.data[static_cast<size_t>(r) * b.cols + c] = static_cast<float>(v);
        }
    }
    blocks.push_back(std::move(b));
}

// ---------------------------------------------------------------------------
// per-suite Pareto aggregation
// ---------------------------------------------------------------------------

struct Agg {
    uint64_t blocks = 0;
    uint64_t observed = 0;
    uint64_t total_raw = 0;
    uint64_t total_wire = 0;
    double sum_rel = 0.0;
    double sum_mae = 0.0;
    double max_max_abs = 0.0;
    double ratio = 0.0;
    double mean_rel = 0.0;
    double mean_mae = 0.0;
    std::vector<std::string> dominates;
    std::vector<std::string> dominated_by;
    bool frontier = false;
};

void build_frontiers(const std::vector<RowResult> & results,
                     std::map<std::string, std::map<std::string, Agg>> & out) {
    for (const RowResult & r : results) {
        Agg & a = out[r.suite][r.codec_id];
        a.blocks += 1;
        if (r.status != "OBSERVED") continue;
        a.observed += 1;
        a.total_raw += r.raw_bytes;
        a.total_wire += r.wire_bytes;
        a.sum_rel += r.rel_frobenius;
        a.sum_mae += r.mae;
        a.max_max_abs = std::max(a.max_max_abs, r.max_abs_error);
    }
    for (auto & suite : out) {
        for (auto & kv : suite.second) {
            Agg & a = kv.second;
            if (a.observed == 0) continue;
            a.ratio = a.total_wire ? static_cast<double>(a.total_raw) / static_cast<double>(a.total_wire) : 0.0;
            a.mean_rel = a.sum_rel / static_cast<double>(a.observed);
            a.mean_mae = a.sum_mae / static_cast<double>(a.observed);
        }
        for (auto & ka : suite.second) {
            if (ka.second.observed == 0) continue;
            for (auto & kb : suite.second) {
                if (&ka == &kb || kb.second.observed == 0) continue;
                const bool ge_ratio = ka.second.ratio >= kb.second.ratio;
                const bool le_err = ka.second.mean_rel <= kb.second.mean_rel;
                const bool strict = ka.second.ratio > kb.second.ratio ||
                                    ka.second.mean_rel < kb.second.mean_rel;
                if (ge_ratio && le_err && strict) {
                    ka.second.dominates.push_back(kb.first);
                    kb.second.dominated_by.push_back(ka.first);
                }
            }
        }
        for (auto & kv : suite.second)
            kv.second.frontier = kv.second.observed > 0 && kv.second.dominated_by.empty();
    }
}

// ---------------------------------------------------------------------------
// JSON emit
// ---------------------------------------------------------------------------

void emit_block_json(std::ostringstream & o, const Block & b) {
    o << "{\"id\":" << q(b.id) << ",\"capture\":" << q(b.capture_id)
      << ",\"suite\":" << q(b.suite)
      << ",\"label\":" << q(b.label) << ",\"provenance\":" << q(b.provenance)
      << ",\"rows\":" << b.rows << ",\"cols\":" << b.cols
      << ",\"elements\":" << b.data.size()
      << ",\"data_sha256\":" << q(sha_hex(b.data.data(), b.data.size() * 4u)) << "}";
}

void emit_result_json(std::ostringstream & o, const RowResult & r) {
    o << "{\"codec_id\":" << q(r.codec_id) << ",\"family\":" << q(r.family)
      << ",\"block_id\":" << q(r.block_id) << ",\"suite\":" << q(r.suite)
      << ",\"status\":" << q(r.status)
      << ",\"raw_bytes\":" << r.raw_bytes << ",\"wire_bytes\":" << r.wire_bytes
      << ",\"compression_ratio\":" << num(r.ratio)
      << ",\"rel_frobenius_error\":" << num(r.rel_frobenius)
      << ",\"mae\":" << num(r.mae) << ",\"max_abs_error\":" << num(r.max_abs_error)
      << ",\"encode_ms\":" << num(r.encode_ms) << ",\"decode_ms\":" << num(r.decode_ms)
      << ",\"timing_informational\":{\"threshold_used\":false,\"informational_only\":true}"
      << ",\"repeat_bit_identical\":" << (r.repeat_bit_identical ? "true" : "false")
      << ",\"wire_sha256\":" << (r.wire_sha256.empty() ? std::string("null") : q(r.wire_sha256))
      << ",\"detail\":" << (r.detail.empty() ? std::string("null") : q(r.detail));
    if (r.has_kvch_controls) {
        o << ",\"kvch_controls\":{\"best_transform\":" << q(r.kvch_best_transform)
          << ",\"identity_transform\":" << q(r.kvch_identity_transform)
          << ",\"calibrated_transform\":" << q(r.kvch_calibrated_transform)
          << ",\"best_bytes\":" << r.kvch_best_bytes
          << ",\"identity_bytes\":" << r.kvch_identity_bytes
          << ",\"uniform_bytes\":" << r.kvch_uniform_bytes
          << ",\"calibrated_bytes\":" << r.kvch_calibrated_bytes
          << ",\"best_rel\":" << num(r.kvch_best_rel)
          << ",\"identity_rel\":" << num(r.kvch_identity_rel)
          << ",\"uniform_rel\":" << num(r.kvch_uniform_rel)
          << ",\"calibrated_rel\":" << num(r.kvch_calibrated_rel)
          << ",\"model_text\":" << q(r.kvch_model_text) << "}";
    }
    o << "}";
}

} // namespace

int main(int argc, char ** argv) {
    std::string capture_path = "/tmp/opencode/r214/capture/kv_extract.bin";
    std::string out_path = "/tmp/opencode/r342/out/raw_summary.json";
    std::vector<std::string> extra_paths;
    uint32_t max_extra_slots = 1;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--capture" && i + 1 < argc) {
            capture_path = argv[++i];
        } else if (a == "--extra-capture" && i + 1 < argc) {
            extra_paths.push_back(argv[++i]);
        } else if (a == "--max-extra-slots" && i + 1 < argc) {
            max_extra_slots = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
        } else if (a == "--out" && i + 1 < argc) {
            out_path = argv[++i];
        } else {
            std::fprintf(stderr, "NODATA:invalid-arg:%s\n", a.c_str());
            return 3;
        }
    }

    const Capture cap = load_capture(capture_path);

    std::vector<Block> blocks;
    add_captured_blocks(cap, blocks, "r214", "", 0, true);

    struct ExtraCapture {
        std::string id;
        Capture cap;
        std::string disposition; // OBSERVED | NODATA:<reason>
    };
    std::vector<ExtraCapture> extras;
    for (const std::string & ep : extra_paths) {
        // capture id = parent directory name (or file stem)
        std::string id = ep;
        const size_t slash = id.find_last_of('/');
        if (slash != std::string::npos) {
            id = id.substr(0, slash);
            const size_t slash2 = id.find_last_of('/');
            if (slash2 != std::string::npos) id = id.substr(slash2 + 1);
        }
        ExtraCapture ex;
        ex.id = id;
        ex.cap = load_capture(ep);
        if (ex.cap.status != "OBSERVED") {
            ex.disposition = ex.cap.status;
        } else if (!cap.sha256.empty() && ex.cap.sha256 == cap.sha256) {
            ex.disposition = "NODATA:duplicate-of-primary-capture";
        } else {
            ex.disposition = "OBSERVED";
            add_captured_blocks(ex.cap, blocks, id, "@" + id, max_extra_slots, false);
        }
        extras.push_back(std::move(ex));
    }
    add_synthetic_block(blocks);

    std::vector<RowResult> results;
    results.reserve(blocks.size() * registry().size());
    for (const Block & b : blocks)
        for (const CodecSpec & spec : registry())
            results.push_back(run_codec(b, spec));

    std::map<std::string, std::map<std::string, Agg>> frontiers;
    build_frontiers(results, frontiers);

    // KVCH calibrated-vs-control summary (captured + synthetic observed rows).
    uint64_t kvch_rows = 0, kvch_best_lt_identity = 0, kvch_best_eq_identity = 0;
    uint64_t kvch_best_lt_calibrated = 0, kvch_identity_best = 0;
    uint64_t kvch_best_lt_uniform = 0;
    for (const RowResult & r : results) {
        if (!r.has_kvch_controls || r.status != "OBSERVED") continue;
        ++kvch_rows;
        if (r.kvch_best_bytes < r.kvch_identity_bytes) ++kvch_best_lt_identity;
        if (r.kvch_best_bytes == r.kvch_identity_bytes) ++kvch_best_eq_identity;
        if (r.kvch_best_bytes < r.kvch_calibrated_bytes) ++kvch_best_lt_calibrated;
        if (r.kvch_best_bytes < r.kvch_uniform_bytes) ++kvch_best_lt_uniform;
        if (r.kvch_best_transform == "Identity") ++kvch_identity_best;
    }

    // KVMP default vs allocator-refined summary on matched blocks.
    struct Pair { double ratio = 0.0; double rel = 0.0; uint64_t n = 0; };
    std::map<std::string, std::map<std::string, Pair>> kvmp_pair;
    for (const RowResult & r : results) {
        if (r.status != "OBSERVED") continue;
        if (r.codec_id != "kvmp_default" && r.codec_id != "kvmp_opt") continue;
        Pair & p = kvmp_pair[r.suite][r.codec_id];
        p.ratio += r.ratio;
        p.rel += r.rel_frobenius;
        p.n += 1;
    }
    auto pair_mean_ratio = [](const Pair & p) {
        return p.n ? p.ratio / static_cast<double>(p.n) : 0.0;
    };
    auto pair_mean_rel = [](const Pair & p) {
        return p.n ? p.rel / static_cast<double>(p.n) : 0.0;
    };

    uint64_t observed = 0, nodata = 0, red = 0;
    for (const RowResult & r : results) {
        if (r.status == "OBSERVED") ++observed;
        else if (r.status.rfind("NODATA:", 0) == 0) ++nodata;
        else ++red;
    }

    std::ostringstream o;
    o << "{\n";
    o << "  \"tool\": \"kv_round4_bench/r342\",\n";
    o << "  \"execution_class\": \"classical-cpu-deterministic\",\n";
    o << "  \"labels\": {\"observed\":\"OBSERVED\",\"observed_captured\":\"OBSERVED-CAPTURED\","
         "\"synthetic\":\"SYNTHETIC\",\"missing\":\"NODATA:<reason>\",\"rejected\":\"RED:<reason>\"},\n";
    auto capture_json = [](const Capture & c) {
        std::ostringstream s;
        s << "{\"status\":" << q(c.status) << ",\"path\":" << q(c.path)
          << ",\"file_bytes\":" << c.file_bytes
          << ",\"sha256\":" << (c.sha256.empty() ? std::string("null") : q(c.sha256))
          << ",\"slots\":" << c.slots << ",\"cells\":" << c.cells
          << ",\"n_head_kv\":" << c.n_head_kv << ",\"head_dim\":" << c.head_dim
          << ",\"v_trans\":" << c.v_trans << "}";
        return s.str();
    };
    o << "  \"capture\": " << capture_json(cap) << ",\n";
    o << "  \"extra_captures\": [";
    for (size_t i = 0; i < extras.size(); ++i) {
        if (i) o << ",";
        o << "{\"id\":" << q(extras[i].id) << ",\"disposition\":" << q(extras[i].disposition)
          << ",\"max_slots\":" << max_extra_slots << ",\"capture\":" << capture_json(extras[i].cap) << "}";
    }
    o << "],\n";
    o << "  \"registry\": [";
    for (size_t i = 0; i < registry().size(); ++i) {
        if (i) o << ",";
        o << "{\"id\":" << q(registry()[i].id) << ",\"family\":" << q(registry()[i].family)
          << ",\"config\":" << q(registry()[i].config) << "}";
    }
    o << "],\n";
    o << "  \"blocks\": [";
    for (size_t i = 0; i < blocks.size(); ++i) {
        if (i) o << ",";
        emit_block_json(o, blocks[i]);
    }
    o << "],\n";
    o << "  \"results\": [";
    for (size_t i = 0; i < results.size(); ++i) {
        if (i) o << ",";
        emit_result_json(o, results[i]);
    }
    o << "],\n";
    o << "  \"suite_frontiers\": [";
    bool first_suite = true;
    for (const auto & suite : frontiers) {
        if (!first_suite) o << ",";
        first_suite = false;
        o << "{\"suite\":" << q(suite.first)
          << ",\"method\":\"aggregate-total-wire-bytes-vs-mean-rel-frobenius\""
          << ",\"rows\":[";
        bool first = true;
        for (const auto & kv : suite.second) {
            const Agg & a = kv.second;
            if (!first) o << ",";
            first = false;
            o << "{\"codec_id\":" << q(kv.first) << ",\"blocks\":" << a.blocks
              << ",\"observed\":" << a.observed
              << ",\"total_raw_bytes\":" << a.total_raw
              << ",\"total_wire_bytes\":" << a.total_wire
              << ",\"compression_ratio\":" << num(a.ratio)
              << ",\"mean_rel_frobenius\":" << num(a.mean_rel)
              << ",\"mean_mae\":" << num(a.mean_mae)
              << ",\"max_max_abs_error\":" << num(a.max_max_abs)
              << ",\"pareto_frontier\":" << (a.frontier ? "true" : "false")
              << ",\"dominates\":[";
            for (size_t i = 0; i < a.dominates.size(); ++i) {
                if (i) o << ",";
                o << q(a.dominates[i]);
            }
            o << "],\"dominated_by\":[";
            for (size_t i = 0; i < a.dominated_by.size(); ++i) {
                if (i) o << ",";
                o << q(a.dominated_by[i]);
            }
            o << "]}";
        }
        o << "]}";
    }
    o << "],\n";
    // Matched-error bands: at a common error ceiling, which codec keeps the
    // most bytes? Aggregates use the same per-suite points as the frontiers.
    o << "  \"matched_error_bands\": [";
    bool first_band = true;
    for (const auto & suite : frontiers) {
        for (double band : {0.005, 0.01, 0.02, 0.05, 0.1}) {
            std::vector<std::pair<std::string, const Agg *>> in_band;
            for (const auto & kv : suite.second) {
                if (kv.second.observed > 0 && kv.second.mean_rel <= band)
                    in_band.emplace_back(kv.first, &kv.second);
            }
            if (in_band.empty()) continue;
            std::sort(in_band.begin(), in_band.end(), [](const auto & a, const auto & b) {
                if (a.second->ratio != b.second->ratio) return a.second->ratio > b.second->ratio;
                return a.first < b.first;
            });
            if (!first_band) o << ",";
            first_band = false;
            o << "{\"suite\":" << q(suite.first) << ",\"max_mean_rel_frobenius\":" << num(band)
              << ",\"codecs\":[";
            for (size_t i = 0; i < in_band.size(); ++i) {
                if (i) o << ",";
                o << "{\"codec_id\":" << q(in_band[i].first)
                  << ",\"compression_ratio\":" << num(in_band[i].second->ratio)
                  << ",\"mean_rel_frobenius\":" << num(in_band[i].second->mean_rel) << "}";
            }
            o << "]}";
        }
    }
    o << "],\n";
    o << "  \"kvch_control_summary\": {\"observed_rows\":" << kvch_rows
      << ",\"best_strictly_smaller_than_identity\":" << kvch_best_lt_identity
      << ",\"best_equal_to_identity\":" << kvch_best_eq_identity
      << ",\"best_strictly_smaller_than_calibrated_control\":" << kvch_best_lt_calibrated
      << ",\"best_strictly_smaller_than_uniform_control\":" << kvch_best_lt_uniform
      << ",\"identity_is_best\":" << kvch_identity_best
      << ",\"note\":\"controls are the trainer's identity/uniform/calibrated candidates on the same block; a tie is honest parity\"},\n";
    o << "  \"kvmp_config_summary\": {\"comparison\":\"allocator=0 (default) vs allocator=1 (downgrade refinement)\",";
    o << "\"per_suite\":[";
    bool first_pair = true;
    for (const auto & kv : kvmp_pair) {
        if (!first_pair) o << ",";
        first_pair = false;
        const Pair & pd = kv.second.at("kvmp_default");
        const Pair & po = kv.second.at("kvmp_opt");
        o << "{\"suite\":" << q(kv.first)
          << ",\"default\":{\"rows\":" << pd.n << ",\"mean_ratio\":" << num(pair_mean_ratio(pd))
          << ",\"mean_rel_frobenius\":" << num(pair_mean_rel(pd)) << "}"
          << ",\"opt\":{\"rows\":" << po.n << ",\"mean_ratio\":" << num(pair_mean_ratio(po))
          << ",\"mean_rel_frobenius\":" << num(pair_mean_rel(po)) << "}"
          << ",\"delta\":{\"mean_ratio\":" << num(pair_mean_ratio(po) - pair_mean_ratio(pd))
          << ",\"mean_rel_frobenius\":" << num(pair_mean_rel(po) - pair_mean_rel(pd)) << "}}";
    }
    o << "]},\n";
    o << "  \"summary\": {\"blocks\":" << blocks.size()
      << ",\"codecs\":" << registry().size()
      << ",\"result_rows\":" << results.size()
      << ",\"observed\":" << observed << ",\"nodata\":" << nodata << ",\"red\":" << red
      << ",\"timing_threshold_used\":false},\n";
    o << "  \"remaining_limits\": ["
      << q("Captured KV is one R214 local model capture (LFM2.5-1.2B-Instruct Q8_0, arch lfm2; 6 attention slots, 22 cells, 8 KV heads x 64 dim). No live-model perplexity or generation quality is claimed.")
      << "," << q("Codec configurations are fixed single points per family; they are matched on the same blocks but are not an exhaustive hyperparameter search.")
      << "," << q("SPTK's spectral preconditioner requires power-of-two rows and cols, so the 22-token captured matrices take its exact raw fallback; the 8x64 synthetic fixture is the compressed-shape comparison.")
      << "," << q("Lloyd-Max stores a codebook per wire; on flat token rows the codebook dominates, so ratio can be below 1. That is reported, not hidden.")
      << "," << q("Timing is informational only (steady_clock, single process, shared host); no performance threshold is used.")
      << "," << q("Classical CPU numerics only; no quantum, GPU or production-performance claim. No commits; shared build untouched.")
      << "]\n";
    o << "}\n";

    std::ofstream out(out_path, std::ios::binary | std::ios::trunc);
    if (!out) {
        std::fprintf(stderr, "RED:cannot-write-output:%s\n", out_path.c_str());
        return 1;
    }
    out << o.str();
    if (!out) {
        std::fprintf(stderr, "RED:write-failed:%s\n", out_path.c_str());
        return 1;
    }
    std::printf("BLOCKS=%zu CODECS=%zu ROWS=%zu OBSERVED=%llu NODATA=%llu RED=%llu CAPTURE=%s\n",
                blocks.size(), registry().size(), results.size(),
                static_cast<unsigned long long>(observed),
                static_cast<unsigned long long>(nodata),
                static_cast<unsigned long long>(red), cap.status.c_str());
    return 0;
}
